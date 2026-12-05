//! Signed `P × M` lanes added and subtracted in place, 64 at a time.
//!
//! A lane is a magnitude `M` (one byte of a [`U8x64`]) and a polarity bit `P`
//! (one bit of a `u64`), under the DR512 law: `P=0, M=0` is never touched,
//! `P=0, M>0` is `-M`, `P=1` is `+M` (so `P=1, M=0` is the touched `+0`).
//!
//! - [`add_pm`]: sign-magnitude addition. Same polarity adds the magnitudes;
//!   opposite polarity takes the difference and the larger one's polarity. A
//!   zero result is `+0` when either input was touched, and stays never
//!   touched when neither was.
//! - [`neg_pm`]: flips the polarity on lanes with a magnitude,
//!   `P_¬b = P_b ⊕ (M_b ≠ 0)`, so the never-touched code and `+0` are fixed
//!   points and `-0` is never produced.
//! - [`sub_pm`]: `add_pm(a, neg_pm(b))`. There is no separate subtractor.
//! - [`lift_odd`], [`lift_even`], [`lift_xor`]: the polarity laws that turn
//!   any native U8 kernel into a `P × M` operation (see there).
//! - [`mul_pm`]: magnitudes multiply on the existing `u16` widening path,
//!   polarities combine as `¬(P_a ⊕ P_b)`. Never touched absorbs (see there).
//! - [`div_pm`]: Codec8's u8 division contract (`Rounding::div_round`) on the
//!   magnitudes, the same polarity rule, division by `+0` in its own mask.
//!
//! **The carry contract.** A lane whose exact result is outside ±255 is a
//! carry lane. Its byte is saturated and is not the result. [`PmSum`] does
//! not hand its lanes out as a plain [`Pm`]: [`PmSum::lane`] reports a carry
//! lane as [`PmLane::Escaped`], and the raw bytes come only from
//! [`PmSum::into_saturated_parts`], whose name says what they are. The caller
//! applies the exact value of each carry lane through a wider path.
//!
//! **Never touched is an identity here, and NaN after decoding.**
//! `add_pm(never_touched, x)` is `x`, but [`Codec9::decode`] turns never
//! touched into `NaN`, which absorbs: `decode(add_pm(⊥, +5))` is `5` while
//! `decode(⊥) + decode(+5)` is `NaN`. Add in the lanes, then decode.
//!
//! [`Codec9::decode`]: crate::hpc::codec9::Codec9::decode
//!
//! Proven in `tests/add_pm.rs` (every 512 × 512 codeword pair against an
//! `i32` oracle, for both operations) on the AVX-512, AVX2, AVX, x86-64-v2,
//! NEON and wasm32 realizations. Experimental, see [`super`].
use crate::simd::U8x64;

/// 64 `P × M` lanes.
#[derive(Clone, Copy, Debug)]
pub struct Pm {
    /// Magnitude per lane.
    pub mag: U8x64,
    /// Polarity per lane; with a zero magnitude, the presence bit.
    pub pos: u64,
}

// Compared by bytes, not derived: not every realization's `U8x64` is
// `PartialEq` (the `nightly-simd` one is not).
impl PartialEq for Pm {
    fn eq(&self, other: &Self) -> bool {
        self.pos == other.pos && self.mag.to_array() == other.mag.to_array()
    }
}

impl Pm {
    /// Every lane never touched.
    pub fn untouched() -> Self {
        Pm {
            mag: U8x64::splat(0),
            pos: 0,
        }
    }
}

/// Lanes that hold a value: `P=1`, or `M != 0`.
#[inline(always)]
pub fn touched(x: Pm) -> u64 {
    x.pos | !x.mag.cmpeq_mask(U8x64::splat(0))
}

/// One lane of a [`PmSum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmLane {
    /// Neither input touched this lane.
    NeverTouched,
    /// The exact result, in `-255..=255`.
    Exact(i16),
    /// The exact result is outside ±255; the lane holds no value.
    Escaped,
}

/// The result of [`add_pm`] or [`sub_pm`]: 64 lanes and the carry mask.
#[must_use = "carry lanes hold no value; read them through `lane` or handle `carry`"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmSum {
    lanes: Pm,
    carry: u64,
}

impl PmSum {
    /// Lanes whose exact result is outside ±255.
    pub fn carry(&self) -> u64 {
        self.carry
    }

    /// Lane `i` (`i < 64`).
    pub fn lane(&self, i: usize) -> PmLane {
        assert!(i < 64, "lane {i} out of range");
        if self.carry >> i & 1 == 1 {
            return PmLane::Escaped;
        }
        let m = i16::from(self.lanes.mag.to_array()[i]);
        match (self.lanes.pos >> i & 1 == 1, m) {
            (false, 0) => PmLane::NeverTouched,
            (false, m) => PmLane::Exact(-m),
            (true, m) => PmLane::Exact(m),
        }
    }

    /// The lanes as a [`Pm`], when no lane carried.
    pub fn exact(&self) -> Option<Pm> {
        (self.carry == 0).then_some(self.lanes)
    }

    /// The raw lanes and the carry mask. On a carry lane the byte is
    /// saturated at 255 with the inputs' polarity: it is not the result, and
    /// the caller must replace it with the exact value.
    pub fn into_saturated_parts(self) -> (Pm, u64) {
        (self.lanes, self.carry)
    }
}

/// `a ⊕ b` lane-wise. See the module doc for the carry contract.
#[inline(always)]
pub fn add_pm(a: Pm, b: Pm) -> PmSum {
    let zero = U8x64::splat(0);
    let (ta, tb) = (touched(a), touched(b));
    let same = !(a.pos ^ b.pos);
    // same polarity: saturating sum; carry where M_a > 255 - M_b
    let sum = a.mag.saturating_add(b.mag);
    let room = U8x64::splat(255).saturating_sub(b.mag);
    let carry = same & ta & tb & a.mag.cmpgt_mask(room);
    // opposite polarity: |M_a - M_b|, polarity of the larger magnitude
    let hi = a.mag.simd_max(b.mag);
    let lo = a.mag.simd_min(b.mag);
    let diff = hi.saturating_sub(lo);
    let a_larger = a.mag.cmpgt_mask(b.mag);
    let p_opp = (a_larger & a.pos) | (!a_larger & b.pos);
    let mag = U8x64::mask_blend(same, diff, sum);
    let pos = (same & a.pos) | (!same & p_opp);
    // A zero result is +0 when either input was touched. The never-touched
    // code is a zero magnitude, so `untouched ⊕ x = x` needs no blend; only
    // this normalization reads presence.
    let pos = pos | (mag.cmpeq_mask(zero) & (ta | tb));
    PmSum {
        lanes: Pm { mag, pos },
        carry,
    }
}

/// `-b` lane-wise: polarity flipped where the magnitude is non-zero.
#[inline(always)]
pub fn neg_pm(b: Pm) -> Pm {
    let nonzero = !b.mag.cmpeq_mask(U8x64::splat(0));
    Pm {
        mag: b.mag,
        pos: b.pos ^ nonzero,
    }
}

/// `a ⊖ b` lane-wise: `add_pm(a, neg_pm(b))`.
#[inline(always)]
pub fn sub_pm(a: Pm, b: Pm) -> PmSum {
    add_pm(a, neg_pm(b))
}

// ── Polarity laws ──────────────────────────────────────────────────────
// A P × M operation is a native U8 kernel on the magnitudes plus one of
// these laws on the polarity plane. The kernel computes magnitudes only and
// never sees a sign; the law decides polarity, presence and the zero code.
// `add_pm` is the additive law; the three below cover the rest.

/// The odd law: a sign-preserving unary kernel. `mag` is the kernel's output
/// for `x.mag` (a table lookup, a shift, a scaling). Polarity is kept, a
/// never-touched lane stays never touched whatever the kernel wrote, and a
/// touched lane whose magnitude became 0 is `+0`. This is the presence rule
/// of [`lut9`], for any U8 kernel.
///
/// [`lut9`]: crate::simd::lut9
///
/// ```
/// use ndarray::hpc::abakus::pm::{lift_odd, Pm};
/// use ndarray::simd::U8x64;
/// let mut m = [0u8; 64];
/// (m[0], m[1]) = (7, 1); // -7, -1; lane 2 never touched
/// let x = Pm { mag: U8x64::from_array(m), pos: 0 };
/// let half = U8x64::from_array(m.map(|v| v / 2)); // any U8 kernel
/// let r = lift_odd(x, half);
/// assert_eq!((r.mag.to_array()[0], r.pos & 1), (3, 0), "-7 / 2 = -3, toward zero");
/// assert_eq!(r.pos >> 1 & 1, 1, "-1 / 2 = +0, never -0");
/// assert_eq!(r.pos >> 2 & 1, 0, "never touched stays never touched");
/// ```
#[inline(always)]
pub fn lift_odd(x: Pm, mag: U8x64) -> Pm {
    let t = touched(x);
    let mag = U8x64::mask_blend(t, U8x64::splat(0), mag);
    Pm {
        mag,
        pos: x.pos | (t & mag.cmpeq_mask(U8x64::splat(0))),
    }
}

/// The even law: a unary kernel whose result does not depend on the sign
/// (`|x|`, `x²` within 255). Every touched lane is non-negative; a
/// never-touched lane stays never touched.
///
/// ```
/// use ndarray::hpc::abakus::pm::{lift_even, Pm};
/// use ndarray::simd::U8x64;
/// let x = Pm { mag: U8x64::splat(9), pos: 0 }; // -9 everywhere
/// let r = lift_even(x, x.mag); // |x|
/// assert_eq!((r.mag.to_array()[0], r.pos), (9, u64::MAX));
/// ```
#[inline(always)]
pub fn lift_even(x: Pm, mag: U8x64) -> Pm {
    let t = touched(x);
    Pm {
        mag: U8x64::mask_blend(t, U8x64::splat(0), mag),
        pos: t,
    }
}

/// The xor law: a binary kernel that multiplies or divides magnitudes. The
/// kernel's exact result is `hi * 256 + lo` per lane. Polarity is
/// `¬(P_a ⊕ P_b)` where both inputs are touched; never touched absorbs (the
/// result lane is never touched when either input is); a zero result of
/// touched inputs is `+0`; a result above 255 is a carry lane, saturated in
/// the [`Pm`] view and exact in the byte planes. [`mul_pm`] and [`div_pm`]
/// are this law over the U16 multiply and the Codec8 division.
///
/// Precondition: the kernel's result is 0 on every lane where either input
/// is never touched. Every multiplicative kernel has it, because the
/// never-touched code is a zero magnitude and `f(0, y) = f(x, 0) = 0`
/// (division writes 0 for a zero divisor). It is checked in debug builds.
#[inline(always)]
pub fn lift_xor(a: Pm, b: Pm, lo: U8x64, hi: U8x64) -> PmProduct {
    let zero = U8x64::splat(0);
    let both = touched(a) & touched(b);
    debug_assert_eq!(
        !both & !(lo.cmpeq_mask(zero) & hi.cmpeq_mask(zero)),
        0,
        "lift_xor: the kernel wrote a non-zero result on a never-touched lane"
    );
    let carry = !hi.cmpeq_mask(zero) & both;
    let mag = U8x64::mask_blend(carry, lo, U8x64::splat(255));
    let pos = both & (!(a.pos ^ b.pos) | mag.cmpeq_mask(zero));
    PmProduct {
        lanes: Pm { mag, pos },
        carry,
        lo,
        hi,
    }
}

/// One lane of a [`PmProduct`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmWide {
    /// At least one input was never touched.
    NeverTouched,
    /// The exact product, in `-65_025..=65_025`.
    Exact(i32),
}

/// The result of [`mul_pm`]: 64 lanes, the carry mask, and the exact product.
///
/// The product of two magnitudes is at most `255 * 255 = 65_025`, so it is
/// always exact as two byte planes (`lo`, `hi`): no lane is lost. Lanes whose
/// product is above 255 are carry lanes; as in [`PmSum`], their byte in the
/// [`Pm`] view is saturated and is not the result.
#[must_use = "carry lanes hold no lane value; read them through `wide` or `into_byte_planes`"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmProduct {
    lanes: Pm,
    carry: u64,
    lo: U8x64,
    hi: U8x64,
}

impl PmProduct {
    /// Lanes whose exact product is outside ±255.
    pub fn carry(&self) -> u64 {
        self.carry
    }

    /// Lane `i` (`i < 64`) as a lane value; a carry lane is [`PmLane::Escaped`].
    pub fn lane(&self, i: usize) -> PmLane {
        assert!(i < 64, "lane {i} out of range");
        if self.carry >> i & 1 == 1 {
            return PmLane::Escaped;
        }
        let m = i16::from(self.lanes.mag.to_array()[i]);
        match (self.lanes.pos >> i & 1 == 1, m) {
            (false, 0) => PmLane::NeverTouched,
            (false, m) => PmLane::Exact(-m),
            (true, m) => PmLane::Exact(m),
        }
    }

    /// Lane `i` (`i < 64`) as the exact product, carry lanes included.
    pub fn wide(&self, i: usize) -> PmWide {
        assert!(i < 64, "lane {i} out of range");
        let m = i32::from(self.hi.to_array()[i]) << 8 | i32::from(self.lo.to_array()[i]);
        match (self.lanes.pos >> i & 1 == 1, m) {
            (false, 0) => PmWide::NeverTouched,
            (false, m) => PmWide::Exact(-m),
            (true, m) => PmWide::Exact(m),
        }
    }

    /// The lanes as a [`Pm`], when no lane carried.
    pub fn exact(&self) -> Option<Pm> {
        (self.carry == 0).then_some(self.lanes)
    }

    /// The exact product as byte planes: magnitude `hi * 256 + lo` and the
    /// polarity word, which follows the DR512 law at 16-bit width (`P=0` with
    /// a zero magnitude is never touched). `hi` is non-zero exactly on the
    /// carry lanes.
    pub fn into_byte_planes(self) -> (U8x64, U8x64, u64) {
        (self.lo, self.hi, self.lanes.pos)
    }

    /// The raw lanes and the carry mask. On a carry lane the byte is
    /// saturated at 255: it is not the result.
    pub fn into_saturated_parts(self) -> (Pm, u64) {
        (self.lanes, self.carry)
    }
}

/// `a ⊗ b` lane-wise: the magnitudes multiply, the polarities combine as
/// `¬(P_a ⊕ P_b)`.
///
/// **Never touched absorbs here**, unlike [`add_pm`], where it is the
/// identity: a lane where either input was never touched is never touched.
/// The never-touched code is a zero magnitude, so its product is already
/// zero; only the polarity needs the presence of both inputs. With absorption,
/// `add_pm` over `mul_pm` sums the products of the lanes where both sides hold
/// a value, and a lane missing on one side contributes nothing.
///
/// A touched zero product is `+0`, so `+0 ⊗ -5` is `+0`, never the
/// never-touched code.
///
/// The magnitudes are widened to `u16` and multiplied there; `255 * 255`
/// fits, so the product is exact on every lane. See [`PmProduct`] for the
/// carry lanes.
///
/// ```
/// use ndarray::hpc::abakus::pm::{mul_pm, Pm, PmLane, PmWide};
/// use ndarray::simd::U8x64;
/// let mut a = [0u8; 64];
/// let mut b = [0u8; 64];
/// (a[0], b[0]) = (5, 7); // -5 * +7
/// (a[1], b[1]) = (0, 9); // +0 * -9
/// (a[2], b[2]) = (200, 3); // +200 * +3
/// let a = Pm { mag: U8x64::from_array(a), pos: 0b110 };
/// let b = Pm { mag: U8x64::from_array(b), pos: 0b101 };
/// let p = mul_pm(a, b);
/// assert_eq!(p.lane(0), PmLane::Exact(-35));
/// assert_eq!(p.lane(1), PmLane::Exact(0), "a touched zero product is +0");
/// assert_eq!(p.lane(2), PmLane::Escaped);
/// assert_eq!(p.wide(2), PmWide::Exact(600));
/// assert_eq!(p.lane(3), PmLane::NeverTouched, "never touched absorbs");
/// assert_eq!(p.carry(), 0b100);
/// ```
#[inline(always)]
pub fn mul_pm(a: Pm, b: Pm) -> PmProduct {
    use crate::simd::U16x32;
    let p_lo = U16x32::from_u8x64_lo(a.mag).mullo(U16x32::from_u8x64_lo(b.mag));
    let p_hi = U16x32::from_u8x64_hi(a.mag).mullo(U16x32::from_u8x64_hi(b.mag));
    // Bytes 0..32 of each plane come from `p_lo`, bytes 32..64 from `p_hi`.
    // Each 16-bit lane is below 256 after the shifts, so nothing saturates.
    let hi = p_lo.shr(8).pack_saturate_u8(p_hi.shr(8));
    let lo = p_lo.shl(8).shr(8).pack_saturate_u8(p_hi.shl(8).shr(8));
    lift_xor(a, b, lo, hi)
}

/// The result of [`div_pm`]: the exact quotient as a [`PmProduct`] (16-bit
/// magnitude in two byte planes, carry where it is above 255) and the lanes
/// that divided a touched value by `+0`.
#[must_use = "lanes in `by_zero` hold no value"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmQuotient {
    q: PmProduct,
    by_zero: u64,
}

impl PmQuotient {
    /// Lanes where a touched dividend was divided by `+0`. They hold no value:
    /// their bytes are `+0` and are not the result. Never the never-touched
    /// code: a refused division is not an absent input.
    pub fn by_zero(&self) -> u64 {
        self.by_zero
    }

    /// Lanes whose exact quotient magnitude is above 255.
    pub fn carry(&self) -> u64 {
        self.q.carry
    }

    /// Lane `i` (`i < 64`); a carry or division-by-zero lane is [`PmLane::Escaped`].
    pub fn lane(&self, i: usize) -> PmLane {
        if self.by_zero >> i & 1 == 1 {
            return PmLane::Escaped;
        }
        self.q.lane(i)
    }

    /// Lane `i` (`i < 64`) as the exact quotient; `None` on a division-by-zero lane.
    pub fn wide(&self, i: usize) -> Option<PmWide> {
        (self.by_zero >> i & 1 == 0).then(|| self.q.wide(i))
    }

    /// The quotient's byte planes `(lo, hi, pos)` and the division-by-zero mask.
    pub fn into_byte_planes(self) -> (U8x64, U8x64, u64, u64) {
        let (lo, hi, pos) = self.q.into_byte_planes();
        (lo, hi, pos, self.by_zero)
    }
}

/// `(a · k) ⊘ b` lane-wise, rounded by `R`: the u8 division contract of
/// [`Rounding::div_round`] on the magnitudes, polarity `¬(P_a ⊕ P_b)`.
///
/// The quotient magnitude is `R::div_round(M_a · k, M_b)`, exactly the
/// integer division Codec8 uses for [`encode_ratio`]: `k = 1` is the integer
/// quotient, `k = 255` the unit ratio `round(255 · M_a / M_b)`. `k` is the
/// declared numerator scale; it must be in `1..=257` so that every quotient
/// fits 16 bits. For calibrated inputs `s_a · M_a` and `s_b · M_b` the result
/// is at scale `s_a / (s_b · k)`; choosing that scale is the caller's
/// contract, not this function's.
///
/// - Rounding on the magnitude: [`TiesAway`] and [`TiesEven`] are symmetric
///   about zero, so they equal rounding of the signed quotient. [`Floor`] on
///   the magnitude is truncation toward zero of the signed quotient
///   (`-7 ⊘ 2 = -3`), not its floor.
/// - Never touched absorbs, as in [`mul_pm`], and takes precedence over a
///   zero divisor.
/// - A touched dividend over `+0` is reported in [`PmQuotient::by_zero`].
/// - A zero quotient of touched inputs is `+0`.
///
/// There is no vector integer division in the facade, so the magnitudes are
/// divided per position with `R::div_round`, as [`encode_ratio`] does.
///
/// [`Rounding::div_round`]: crate::hpc::codec8::Rounding::div_round
/// [`encode_ratio`]: crate::hpc::codec8::Codec8::encode_ratio
/// [`TiesAway`]: crate::hpc::codec8::TiesAway
/// [`TiesEven`]: crate::hpc::codec8::TiesEven
/// [`Floor`]: crate::hpc::codec8::Floor
///
/// ```
/// use ndarray::hpc::abakus::pm::{div_pm, Pm, PmLane, PmWide};
/// use ndarray::hpc::codec8::{Floor, TiesEven};
/// use ndarray::simd::U8x64;
/// let mut a = [0u8; 64];
/// let mut b = [0u8; 64];
/// (a[0], b[0]) = (7, 2); // -7 / +2
/// (a[1], b[1]) = (9, 0); // +9 / +0
/// let a = Pm { mag: U8x64::from_array(a), pos: 0b10 };
/// let b = Pm { mag: U8x64::from_array(b), pos: 0b11 };
/// assert_eq!(div_pm::<TiesEven>(a, b, 1).lane(0), PmLane::Exact(-4), "-3.5 to even");
/// assert_eq!(div_pm::<Floor>(a, b, 1).lane(0), PmLane::Exact(-3), "toward zero");
/// let q = div_pm::<TiesEven>(a, b, 255);
/// assert_eq!(q.wide(0), Some(PmWide::Exact(-892)), "-7 * 255 / 2 = -892.5, to even");
/// assert_eq!(q.by_zero(), 0b10);
/// assert_eq!(q.lane(2), PmLane::NeverTouched);
/// ```
pub fn div_pm<R: crate::hpc::codec8::Rounding>(a: Pm, b: Pm, k: u16) -> PmQuotient {
    assert!((1..=257).contains(&k), "div_pm: k = {k} is outside 1..=257");
    let by_zero = touched(a) & touched(b) & b.mag.cmpeq_mask(U8x64::splat(0));
    let (am, bm) = (a.mag.to_array(), b.mag.to_array());
    let q: [u16; 64] = core::array::from_fn(|i| match bm[i] {
        0 => 0,
        d => R::div_round(u128::from(am[i]) * u128::from(k), u128::from(d)) as u16,
    });
    let lo = U8x64::from_array(q.map(|v| v as u8));
    let hi = U8x64::from_array(q.map(|v| (v >> 8) as u8));
    // A refused lane has a zero quotient, so `lift_xor` writes it as +0.
    PmQuotient {
        q: lift_xor(a, b, lo, hi),
        by_zero,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Never touched is the identity of `add_pm`, and NaN once decoded: the
    /// order "add, then decode" is not the order "decode, then add".
    #[test]
    fn never_touched_is_an_identity_before_decode_and_nan_after() {
        use crate::hpc::codec8::TiesEven;
        use crate::hpc::codec9::{Codec9Runtime, EpiLane9};
        let c = Codec9Runtime::<TiesEven>::new(1.0).unwrap();
        let five = c.encode_touched(5.0).unwrap();
        let sum = add_pm(block(&[None]), block(&[Some(5)]));
        assert_eq!(sum.lane(0), PmLane::Exact(5));
        let (s, _) = sum.into_saturated_parts();
        let lane = EpiLane9::from_codeword(u16::from(s.mag.to_array()[0]) | (u16::from(s.pos & 1 == 1) << 8)).unwrap();
        assert_eq!(c.decode(lane), 5.0, "add, then decode");
        assert_eq!(lane, five);
        let decoded_first = c.decode(EpiLane9::NEVER_TOUCHED) + c.decode(five);
        assert!(decoded_first.is_nan(), "decode, then add");
    }

    fn block(vals: &[Option<i16>]) -> Pm {
        let mut mag = [0u8; 64];
        let mut pos = 0u64;
        for (i, v) in vals.iter().enumerate() {
            if let Some(v) = *v {
                mag[i] = v.unsigned_abs() as u8;
                pos |= u64::from(v >= 0) << i;
            }
        }
        Pm {
            mag: U8x64::from_array(mag),
            pos,
        }
    }

    #[test]
    fn lane_reports_never_touched_exact_and_escaped() {
        let a = block(&[None, Some(-5), Some(200), Some(0)]);
        let b = block(&[None, Some(5), Some(100), Some(0)]);
        let s = add_pm(a, b);
        assert_eq!(s.lane(0), PmLane::NeverTouched);
        assert_eq!(s.lane(1), PmLane::Exact(0), "-5 + +5 = +0");
        assert_eq!(s.lane(2), PmLane::Escaped, "300 has no lane value");
        assert_eq!(s.lane(3), PmLane::Exact(0), "+0 + +0 = +0");
        assert_eq!(s.carry(), 1 << 2);
        assert_eq!(s.exact(), None, "a carried sum is not exact");
        let (raw, carry) = s.into_saturated_parts();
        assert_eq!((raw.mag.to_array()[2], carry), (255, 1 << 2));
    }

    #[test]
    fn exact_is_some_without_carry() {
        let a = block(&[Some(10), Some(-20)]);
        let s = sub_pm(a, a);
        let e = s.exact().expect("no carry");
        assert_eq!(touched(e), 0b11, "x - x is a touched +0");
        assert_eq!(e.pos & 0b11, 0b11);
    }
}
