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
//!   any native U8 kernel into a `P × M` operation (see there). `lift_odd` is
//!   sign-preserving: the result keeps the input's polarity. `lift_even` is
//!   nonnegative-valued: every touched result is `+M`. `lift_xor` takes
//!   `¬(P_a ⊕ P_b)` and absorbs never touched.
//! - [`mul_pm`]: magnitudes multiply on the existing `u16` widening path,
//!   polarities combine as `¬(P_a ⊕ P_b)`. Never touched absorbs (see there).
//! - [`div_pm`]: Codec8's u8 division contract (`Rounding::div_round`) on the
//!   magnitudes, the same polarity rule, division by `+0` in its own mask;
//!   [`div_const_pm`] is the same contract for one divisor without a division.
//! - Order: [`cmp_pm`] (IEEE-like, never touched unordered), [`min_pm`],
//!   [`max_pm`], [`clamp_pm`].
//! - Unary: [`abs_pm`], [`relu_pm`], [`square_pm`], [`shr_pm`].
//! - [`avg_pm`], [`rem_pm`], [`sum_pm`].
//! - Rounding modes are Codec8's ([`Rounding`](crate::hpc::codec8::Rounding)):
//!   on an unsigned magnitude `Floor` rounds down, which on the signed value
//!   is truncation toward zero (`-7 / 2 = -3`, not `-4`); a zero result is `+0`.
//! - [`PmMac`] / [`PmMacWide`]: element-wise multiply-accumulate, exact, with
//!   never touched absorbing in the product and the identity in the sum.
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
/// ```
/// use ndarray::hpc::abakus::pm::{lift_xor, Pm, PmWide};
/// use ndarray::simd::U8x64;
/// // A kernel with an exact 16-bit result per lane: here 2 * m_a * m_b,
/// // which is 0 wherever either magnitude is 0 (the precondition).
/// let a = Pm { mag: U8x64::splat(200), pos: 0 }; // -200
/// let b = Pm { mag: U8x64::splat(1), pos: u64::MAX }; // +1
/// let r = lift_xor(a, b, U8x64::splat(144), U8x64::splat(1)); // 400 = 256 + 144
/// assert_eq!(r.wide(0), PmWide::Exact(-400));
/// assert_eq!(r.carry(), u64::MAX);
/// ```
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

/// One lane of a [`PmProduct`] or [`PmQuotient`], read exactly.
///
/// ```
/// use ndarray::hpc::abakus::pm::{mul_pm, Pm, PmWide};
/// use ndarray::simd::U8x64;
/// let x = Pm { mag: U8x64::splat(255), pos: 0 }; // -255
/// assert_eq!(mul_pm(x, x).wide(0), PmWide::Exact(65_025));
/// assert_eq!(mul_pm(x, Pm::untouched()).wide(0), PmWide::NeverTouched);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmWide {
    /// At least one input was never touched.
    NeverTouched,
    /// The exact result, in `-65_535..=65_535`: a product is within
    /// `±65_025`, a [`div_pm`] quotient with `k > 255` can reach `±65_535`.
    Exact(i32),
}

/// The result of [`mul_pm`]: 64 lanes, the carry mask, and the exact product.
///
/// ```
/// use ndarray::hpc::abakus::pm::{mul_pm, Pm, PmLane};
/// use ndarray::simd::U8x64;
/// let a = Pm { mag: U8x64::splat(20), pos: u64::MAX }; // +20
/// let b = Pm { mag: U8x64::splat(30), pos: 0 }; // -30
/// let p = mul_pm(a, b); // -600 does not fit a lane
/// assert_eq!(p.carry(), u64::MAX);
/// assert_eq!(p.lane(0), PmLane::Escaped);
/// assert_eq!(p.exact(), None);
/// let (lo, hi, pos) = p.into_byte_planes(); // 600 = 2 * 256 + 88, negative
/// assert_eq!((hi.to_array()[0], lo.to_array()[0], pos & 1), (2, 88, 0));
/// ```
///
/// The product of two magnitudes is at most `255 * 255 = 65_025`, so it is
/// always exact as two byte planes (`lo`, `hi`): no lane is lost. Lanes whose
/// product is above 255 are carry lanes; as in [`PmSum`], their byte in the
/// [`Pm`] view is saturated and is not the result.
#[must_use = "carry lanes hold no lane value; read them through `wide` or `into_byte_planes`"]
#[derive(Clone, Copy, Debug)]
pub struct PmProduct {
    lanes: Pm,
    carry: u64,
    lo: U8x64,
    hi: U8x64,
}

// Compared by bytes for the same reason as `Pm`: the `nightly-simd` `U8x64`
// is not `PartialEq`.
impl PartialEq for PmProduct {
    fn eq(&self, other: &Self) -> bool {
        self.lanes == other.lanes
            && self.carry == other.carry
            && self.lo.to_array() == other.lo.to_array()
            && self.hi.to_array() == other.hi.to_array()
    }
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
///
/// ```
/// use ndarray::hpc::abakus::pm::{div_pm, Pm, PmLane};
/// use ndarray::hpc::codec8::Floor;
/// use ndarray::simd::U8x64;
/// let a = Pm { mag: U8x64::splat(9), pos: u64::MAX }; // +9
/// let zero = Pm { mag: U8x64::splat(0), pos: u64::MAX }; // +0
/// let q = div_pm::<Floor>(a, zero, 1);
/// assert_eq!(q.by_zero(), u64::MAX, "a refusal, not an absent input");
/// assert_eq!(q.wide(0), None);
/// assert_eq!(q.lane(0), PmLane::Escaped);
/// ```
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
    let zero = U8x64::splat(0);
    let d_zero = b.mag.cmpeq_mask(zero);
    let by_zero = touched(a) & touched(b) & d_zero;
    let q = if k == 1 {
        (divrem_table(mode::<R>(), a.mag, b.mag).0, zero)
    } else {
        divrem(mode::<R>(), a.mag, b.mag, k).0
    };
    // Every zero divisor (a refusal or never touched) gets a zero quotient,
    // so `lift_xor` writes a refused lane as +0 and absorbs an absent one.
    let lo = U8x64::mask_blend(d_zero, q.0, zero);
    let hi = U8x64::mask_blend(d_zero, q.1, zero);
    PmQuotient {
        q: lift_xor(a, b, lo, hi),
        by_zero,
    }
}

/// `⌈2^16 / d⌉` for every divisor `d` in `2..=255`, low byte; 0 for `d <= 1`.
const MAGIC_LO: [u8; 256] = magic_table(0);
/// High byte of the same magic.
const MAGIC_HI: [u8; 256] = magic_table(8);

const fn magic_table(shift: u32) -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut d = 2;
    while d < 256 {
        t[d] = ((65_536u32.div_ceil(d as u32)) >> shift) as u8;
        d += 1;
    }
    t
}

/// Lane-wise `m_a / m_d` for 64 `u8` magnitudes, each with its own divisor:
/// the quotient rounded by `mode`, and the floor remainder (meaningful only
/// for `TowardZero`).
///
/// The magic `⌈2^16 / d⌉` of every lane is one table read at the position
/// the divisor already holds ([`crate::simd::lut_u8`], the facet-stride
/// lookup: no byte is moved to find it), then the same `mul_high` and
/// remainder as [`PmDivisor`]. `d = 1` is the dividend itself; `d = 0` reads
/// magic 0, quotient 0, and is left to the caller.
#[inline(always)]
fn divrem_table(m: Mode, a: U8x64, d: U8x64) -> (U8x64, U8x64) {
    use crate::simd::{lut_u8, U16x32};
    let darr = d.to_array();
    let (mut lo, mut hi) = ([0u8; 64], [0u8; 64]);
    lut_u8(&darr, &MAGIC_LO, &mut lo);
    lut_u8(&darr, &MAGIC_HI, &mut hi);
    let (lo, hi) = (U8x64::from_array(lo), U8x64::from_array(hi));
    // The two bytes do not overlap, so the saturating add is exact.
    let magic = |f: fn(U8x64) -> U16x32| f(lo).saturating_add(f(hi).shl(8));
    let one = d.cmpeq_mask(U8x64::splat(1));
    magic_divrem(m, a, d, magic(U16x32::from_u8x64_lo), magic(U16x32::from_u8x64_hi), one)
}

/// The shared body of [`PmDivisor::div`] and [`divrem_table`]: the quotient
/// `mul_high(m_a, magic)` (exact for every `u8` dividend and `2 <= d <= 255`,
/// the dividend itself on the lanes in `one`), the remainder
/// `m_a - q·d`, and the rounding the remainder decides.
#[inline(always)]
fn magic_divrem(
    m: Mode, a: U8x64, d: U8x64, magic_lo: crate::simd::U16x32, magic_hi: crate::simd::U16x32, one: u64,
) -> (U8x64, U8x64) {
    use crate::simd::U16x32;
    let q = U16x32::from_u8x64_lo(a)
        .mul_high(magic_lo)
        .pack_saturate_u8(U16x32::from_u8x64_hi(a).mul_high(magic_hi));
    let q = U8x64::mask_blend(one, q, a);
    let qd = U16x32::from_u8x64_lo(q)
        .mullo(U16x32::from_u8x64_lo(d))
        .pack_saturate_u8(U16x32::from_u8x64_hi(q).mullo(U16x32::from_u8x64_hi(d)));
    let r = a.saturating_sub(qd);
    let d_minus_r = d.saturating_sub(r);
    (round_up(m, q, r.cmpeq_mask(d_minus_r), r.cmpgt_mask(d_minus_r)), r)
}

/// Lane-wise `m_a · k / m_d` for 64 magnitudes: the quotient rounded by
/// `mode` as `(lo, hi)` byte planes, and the floor remainder (meaningful only
/// for `TowardZero`, where the quotient is the floor). A zero divisor is read
/// as 1; the caller masks those lanes.
///
/// The floor quotient is the floor of an `f32` division. It is
/// exact here: the numerator is at most `255 · 257 = 65 535` and the divisor
/// at most 255, both exact in `f32`; a non-integer quotient is at least
/// `1 / 255` from the next integer, and half an ulp below `2^16` is
/// `1 / 512`. The remainder `n - q·d` and the rounding stay in `f32`, where
/// every value is a small integer and so exact; the `u32` lanes are read in
/// place from the `u16` lanes by the same reinterpret as [`PmMac`], and only
/// shifted and added there (the one integer surface every backend has).
#[inline(always)]
fn divrem(m: Mode, a: U8x64, d: U8x64, k: u16) -> ((U8x64, U8x64), U8x64) {
    use crate::simd::{ReinterpretBits as RB, U16x32, U32x16};
    let d = U8x64::mask_blend(d.cmpeq_mask(U8x64::splat(0)), d, U8x64::splat(1));
    let s16 = U32x16::splat(16);
    // One `u32` lane of `n / d`: (rounded quotient, floor remainder).
    let lane = |n: U32x16, d: U32x16| -> (U32x16, U32x16) {
        use crate::simd::F32x16;
        let (nf, df) = (n.reinterpret_as_i32x16(RB).cast_f32(), d.reinterpret_as_i32x16(RB).cast_f32());
        let q = (nf / df).floor();
        // `q · d <= n <= 65 535` is exact in `f32`, so the remainder is too.
        let r = nf - q * df;
        // `2r - d` is in -255..=508. Shifted by 512 or 511 and scaled by
        // 2^-9 (exact), its floor is 1 when 2r >= d, resp. 2r > d.
        let x = r + r - df;
        let s9 = F32x16::splat(1.0 / 512.0);
        let ge = ((x + F32x16::splat(512.0)) * s9).floor();
        let gt = ((x + F32x16::splat(511.0)) * s9).floor();
        let up = match m {
            Mode::Away => ge,
            Mode::Even => {
                let odd = q - F32x16::splat(2.0) * (q * F32x16::splat(0.5)).floor();
                gt + (ge - gt) * odd
            }
            Mode::TowardZero => F32x16::splat(0.0),
        };
        let u = |v: F32x16| v.cast_i32().reinterpret_as_u32x16(RB);
        (u(q + up), u(r))
    };
    // One half of the register: 32 `u16` lanes, read as even and odd `u32`
    // halves and put back in the same halves.
    let half = |a: U16x32, d: U16x32| -> (U16x32, U16x32) {
        let (n, d) = (a.mullo(U16x32::splat(k)).reinterpret_as_u32x16(RB), d.reinterpret_as_u32x16(RB));
        let (qe, re) = lane((n << s16) >> s16, (d << s16) >> s16);
        let (qo, ro) = lane(n >> s16, d >> s16);
        ((qe + (qo << s16)).reinterpret_as_u16x32(RB), (re + (ro << s16)).reinterpret_as_u16x32(RB))
    };
    let (q_lo, r_lo) = half(U16x32::from_u8x64_lo(a), U16x32::from_u8x64_lo(d));
    let (q_hi, r_hi) = half(U16x32::from_u8x64_hi(a), U16x32::from_u8x64_hi(d));
    // As in `mul_pm`: bytes 0..32 from the low half, 32..64 from the high.
    let lo = q_lo.shl(8).shr(8).pack_saturate_u8(q_hi.shl(8).shr(8));
    let hi = q_lo.shr(8).pack_saturate_u8(q_hi.shr(8));
    ((lo, hi), r_lo.pack_saturate_u8(r_hi))
}

// ── Rounding, read from Codec8's own contract ────────────────────────────

/// The three nearest/truncating modes of [`Rounding`], as seen on a
/// magnitude. Read from `R::div_round` itself, so a mode here is exactly the
/// mode Codec8 means: no second rounding vocabulary.
///
/// [`Rounding`]: crate::hpc::codec8::Rounding
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// `TiesAway`: a half goes up in magnitude.
    Away,
    /// `TiesEven`: a half goes to the even magnitude.
    Even,
    /// `Floor`: on a magnitude, truncation toward zero.
    TowardZero,
}

#[inline(always)]
fn mode<R: crate::hpc::codec8::Rounding>() -> Mode {
    match (R::div_round(1, 2), R::div_round(3, 2)) {
        (1, _) => Mode::Away,
        (0, 2) => Mode::Even,
        _ => Mode::TowardZero,
    }
}

/// `floor + 1` on the lanes where the dropped part rounds the magnitude up.
/// `half` marks an exact half, `over` a dropped part above one half; `floor`
/// must be below 255 wherever either mask is set.
#[inline(always)]
fn round_up(m: Mode, floor: U8x64, half: u64, over: u64) -> U8x64 {
    let up = match m {
        Mode::Away => half | over,
        Mode::Even => over | (half & !(floor & U8x64::splat(1)).cmpeq_mask(U8x64::splat(0))),
        Mode::TowardZero => 0,
    };
    U8x64::mask_blend(up, floor, floor.saturating_add(U8x64::splat(1)))
}

/// Lane-wise select: `b` where `m` is set, else `a`.
#[inline(always)]
fn select(m: u64, a: Pm, b: Pm) -> Pm {
    Pm {
        mag: U8x64::mask_blend(m, a.mag, b.mag),
        pos: (a.pos & !m) | (b.pos & m),
    }
}

// ── The order law ─────────────────────────────────────────────────────────

/// The result of [`cmp_pm`]: one lane mask per relation.
///
/// ```
/// use ndarray::hpc::abakus::pm::{cmp_pm, Pm};
/// use ndarray::simd::U8x64;
/// let a = Pm { mag: U8x64::splat(5), pos: 0 }; // -5
/// let o = cmp_pm(a, Pm::untouched());
/// assert_eq!((o.lt(), o.eq(), o.gt(), o.comparable()), (0, 0, 0, 0), "unordered");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmOrder {
    lt: u64,
    eq: u64,
    gt: u64,
    comparable: u64,
}

impl PmOrder {
    /// Lanes with `a < b`.
    pub fn lt(&self) -> u64 {
        self.lt
    }
    /// Lanes with `a <= b`.
    pub fn le(&self) -> u64 {
        self.lt | self.eq
    }
    /// Lanes with `a == b`.
    pub fn eq(&self) -> u64 {
        self.eq
    }
    /// Lanes with `a >= b`.
    pub fn ge(&self) -> u64 {
        self.gt | self.eq
    }
    /// Lanes with `a > b`.
    pub fn gt(&self) -> u64 {
        self.gt
    }
    /// Lanes where both inputs hold a value. Elsewhere every relation is
    /// false, as for an IEEE NaN.
    pub fn comparable(&self) -> u64 {
        self.comparable
    }
}

/// Compares `a` and `b` lane-wise as signed values.
///
/// A lane is a sign-magnitude number, like an IEEE float: among positive
/// values the larger magnitude is larger, among negative values the larger
/// magnitude is *smaller*, and every negative value is below `+0`. Comparing
/// the raw codewords as unsigned numbers would order the negatives backwards.
/// There is no `-0` value (that code is never touched), so `+0` is the only
/// zero. A never-touched lane is unordered: `lt`, `eq` and `gt` are all
/// false there, and [`PmOrder::comparable`] says which lanes were compared.
///
/// ```
/// use ndarray::hpc::abakus::pm::{cmp_pm, Pm};
/// use ndarray::simd::U8x64;
/// let mut a = [0u8; 64];
/// let mut b = [0u8; 64];
/// (a[0], b[0]) = (9, 3); // -9 vs -3: the larger magnitude is smaller
/// (a[1], b[1]) = (0, 200); // +0 vs -200
/// // lane 2: never touched vs never touched
/// let a = Pm { mag: U8x64::from_array(a), pos: 0b010 };
/// let b = Pm { mag: U8x64::from_array(b), pos: 0b000 };
/// let o = cmp_pm(a, b);
/// assert_eq!(o.lt() & 0b111, 0b001);
/// assert_eq!(o.gt() & 0b111, 0b010);
/// assert_eq!(o.comparable() & 0b111, 0b011);
/// ```
#[inline(always)]
pub fn cmp_pm(a: Pm, b: Pm) -> PmOrder {
    let both = touched(a) & touched(b);
    let (mgt, mlt) = (a.mag.cmpgt_mask(b.mag), b.mag.cmpgt_mask(a.mag));
    let (pa, pb) = (a.pos, b.pos);
    // With both inputs touched, P = 0 means strictly negative.
    PmOrder {
        lt: both & ((!pa & pb) | (pa & pb & mlt) | (!pa & !pb & mgt)),
        gt: both & ((pa & !pb) | (pa & pb & mgt) | (!pa & !pb & mlt)),
        eq: both & !(pa ^ pb) & a.mag.cmpeq_mask(b.mag),
        comparable: both,
    }
}

/// The larger of `a` and `b` lane-wise. Never touched is ignored, as IEEE
/// `maximumNumber` ignores a NaN: one value against never touched gives that
/// value; two never-touched inputs give never touched.
///
/// ```
/// use ndarray::hpc::abakus::pm::{max_pm, min_pm, Pm};
/// use ndarray::simd::U8x64;
/// let a = Pm { mag: U8x64::splat(9), pos: 0 }; // -9
/// let b = Pm { mag: U8x64::splat(3), pos: 0 }; // -3
/// assert_eq!(max_pm(a, b).mag.to_array()[0], 3);
/// assert_eq!(min_pm(a, b).mag.to_array()[0], 9);
/// ```
#[inline(always)]
pub fn max_pm(a: Pm, b: Pm) -> Pm {
    select(cmp_pm(a, b).lt | (!touched(a) & touched(b)), a, b)
}

/// The smaller of `a` and `b` lane-wise; never touched is ignored as in
/// [`max_pm`].
#[inline(always)]
pub fn min_pm(a: Pm, b: Pm) -> Pm {
    select(cmp_pm(a, b).gt | (!touched(a) & touched(b)), a, b)
}

/// `x` clamped to `lo..=hi` lane-wise: `min_pm(max_pm(x, lo), hi)`. A lane
/// where `x` is never touched stays never touched (a bound is not a value
/// for `x`). With `lo > hi` the result is `hi`.
///
/// ```
/// use ndarray::hpc::abakus::pm::{clamp_pm, Pm};
/// use ndarray::simd::U8x64;
/// let x = Pm { mag: U8x64::splat(200), pos: 0 }; // -200
/// let lo = Pm { mag: U8x64::splat(128), pos: 0 }; // -128
/// let hi = Pm { mag: U8x64::splat(127), pos: u64::MAX }; // +127
/// assert_eq!(clamp_pm(x, lo, hi).mag.to_array()[0], 128);
/// ```
#[inline(always)]
pub fn clamp_pm(x: Pm, lo: Pm, hi: Pm) -> Pm {
    let r = min_pm(max_pm(x, lo), hi);
    let t = touched(x);
    Pm {
        mag: U8x64::mask_blend(t, U8x64::splat(0), r.mag),
        pos: r.pos & t,
    }
}

// ── Unary operations ──────────────────────────────────────────────────────

/// `|x|` lane-wise: the even law over the identity kernel.
#[inline(always)]
pub fn abs_pm(x: Pm) -> Pm {
    lift_even(x, x.mag)
}

/// `max(x, +0)` lane-wise: a negative lane becomes `+0`; never touched stays
/// never touched.
#[inline(always)]
pub fn relu_pm(x: Pm) -> Pm {
    lift_odd(x, U8x64::mask_blend(x.pos, U8x64::splat(0), x.mag))
}

/// `x²` lane-wise: [`mul_pm`]`(x, x)`, exact up to 65 025.
#[inline(always)]
pub fn square_pm(x: Pm) -> PmProduct {
    mul_pm(x, x)
}

/// `x / 2^s` lane-wise, `s` in `0..=8`, rounded by `R` on the magnitude
/// (Codec8's modes: [`TiesAway`], [`TiesEven`], [`Floor`] = truncation
/// toward zero). A result of zero is `+0`, so `-1 / 2` is `+0` under
/// `TiesEven` and `Floor` and `-1` under `TiesAway`.
///
/// [`TiesAway`]: crate::hpc::codec8::TiesAway
/// [`TiesEven`]: crate::hpc::codec8::TiesEven
/// [`Floor`]: crate::hpc::codec8::Floor
///
/// ```
/// use ndarray::hpc::abakus::pm::{shr_pm, Pm};
/// use ndarray::hpc::codec8::{Floor, TiesAway, TiesEven};
/// use ndarray::simd::U8x64;
/// let x = Pm { mag: U8x64::splat(5), pos: 0 }; // -5, / 2 = -2.5
/// assert_eq!(shr_pm::<TiesAway>(x, 1).mag.to_array()[0], 3);
/// assert_eq!(shr_pm::<TiesEven>(x, 1).mag.to_array()[0], 2);
/// assert_eq!(shr_pm::<Floor>(x, 1).mag.to_array()[0], 2);
/// ```
#[inline(always)]
pub fn shr_pm<R: crate::hpc::codec8::Rounding>(x: Pm, s: u32) -> Pm {
    assert!(s <= 8, "shr_pm: shift {s} is above 8");
    if s == 0 {
        return lift_odd(x, x.mag);
    }
    let zero = U8x64::splat(0);
    let floor = if s == 8 {
        zero
    } else {
        // 16-bit shift, then drop the bits that crossed in from the next byte.
        x.mag.shr_epi16(s) & U8x64::splat(0xFF >> s)
    };
    let rem = x.mag & U8x64::splat(((1u16 << s) - 1) as u8);
    let half = U8x64::splat(1 << (s - 1));
    let mag = round_up(mode::<R>(), floor, rem.cmpeq_mask(half), rem.cmpgt_mask(half));
    lift_odd(x, mag)
}

// ── Binary operations ─────────────────────────────────────────────────────

/// `(a + b) / 2` lane-wise, rounded by `R` on the magnitude. The exact mean
/// is at most 255 in magnitude, so it never carries. Never touched absorbs
/// (a mean needs both values); a zero result is `+0`, so `mean(-1, +0)` =
/// `-0.5` is `-1` under `TiesAway` and `+0` under `TiesEven` and `Floor`.
///
/// The magnitude comes from `pairwise_avg` (`⌈(m_a + m_b) / 2⌉`) on the
/// same-polarity lanes and from `pairwise_avg(|m_a - m_b|, 0)` on the others.
///
/// ```
/// use ndarray::hpc::abakus::pm::{avg_pm, Pm};
/// use ndarray::hpc::codec8::{TiesAway, TiesEven};
/// use ndarray::simd::U8x64;
/// let a = Pm { mag: U8x64::splat(1), pos: 0 }; // -1
/// let b = Pm { mag: U8x64::splat(0), pos: u64::MAX }; // +0
/// assert_eq!((avg_pm::<TiesAway>(a, b).mag.to_array()[0], avg_pm::<TiesAway>(a, b).pos & 1), (1, 0));
/// assert_eq!((avg_pm::<TiesEven>(a, b).mag.to_array()[0], avg_pm::<TiesEven>(a, b).pos & 1), (0, 1));
/// ```
#[inline(always)]
pub fn avg_pm<R: crate::hpc::codec8::Rounding>(a: Pm, b: Pm) -> Pm {
    let (zero, one) = (U8x64::splat(0), U8x64::splat(1));
    let both = touched(a) & touched(b);
    let same = !(a.pos ^ b.pos);
    let d = a.mag.simd_max(b.mag).saturating_sub(a.mag.simd_min(b.mag));
    let ceil = U8x64::mask_blend(same, d.pairwise_avg(zero), a.mag.pairwise_avg(b.mag));
    let odd = U8x64::mask_blend(same, d & one, (a.mag ^ b.mag) & one);
    let floor = ceil.saturating_sub(odd);
    let mag = round_up(mode::<R>(), floor, !odd.cmpeq_mask(zero), 0);
    let mag = U8x64::mask_blend(both, zero, mag);
    let a_larger = a.mag.cmpgt_mask(b.mag);
    let p_opp = (a_larger & a.pos) | (!a_larger & b.pos);
    let pos = (same & a.pos) | (!same & p_opp);
    Pm {
        mag,
        pos: both & (pos | mag.cmpeq_mask(zero)),
    }
}

/// `a rem b` lane-wise, truncating: the remainder takes the dividend's
/// polarity, as Rust's `%` on integers (`-7 rem 2 = -1`, `7 rem -2 = +1`).
/// Never touched absorbs; a touched dividend over `+0` is reported in
/// [`PmQuotient::by_zero`]; a zero remainder is `+0`. The remainder is below
/// the divisor, so it never carries.
///
/// There is no vector integer division in the facade, so the magnitudes are
/// divided per position.
///
/// ```
/// use ndarray::hpc::abakus::pm::{rem_pm, Pm, PmLane};
/// use ndarray::simd::U8x64;
/// let a = Pm { mag: U8x64::splat(7), pos: 0 }; // -7
/// let b = Pm { mag: U8x64::splat(2), pos: u64::MAX }; // +2
/// assert_eq!(rem_pm(a, b).lane(0), PmLane::Exact(-1));
/// ```
pub fn rem_pm(a: Pm, b: Pm) -> PmQuotient {
    let zero = U8x64::splat(0);
    let both = touched(a) & touched(b);
    let by_zero = both & b.mag.cmpeq_mask(zero);
    // A zero divisor reads magic 0, so its quotient is 0 and its remainder
    // would be the dividend: masked to 0.
    let (_, r) = divrem_table(Mode::TowardZero, a.mag, b.mag);
    let r = U8x64::mask_blend(b.mag.cmpeq_mask(zero), r, zero);
    let pos = both & (a.pos | r.cmpeq_mask(zero));
    PmQuotient {
        q: PmProduct {
            lanes: Pm { mag: r, pos },
            carry: 0,
            lo: r,
            hi: zero,
        },
        by_zero,
    }
}

/// `a ⊘ d` lane-wise for one constant divisor `±d_mag`, rounded by `R`:
/// the same contract as [`div_pm`] with `k = 1`, computed without a
/// division. The quotient is `mul_high(m_a, ⌈2^16 / d⌉)`, exact for every
/// u8 dividend and `2 <= d <= 255`; the remainder `m_a - q·d` then decides
/// the half. `(0, positive)` divides by `+0`: every touched lane is in
/// [`PmQuotient::by_zero`]. `(0, negative)` is the never-touched code and
/// absorbs, as in [`div_pm`].
///
/// ```
/// use ndarray::hpc::abakus::pm::{div_const_pm, Pm, PmLane};
/// use ndarray::hpc::codec8::TiesEven;
/// use ndarray::simd::U8x64;
/// let a = Pm { mag: U8x64::splat(7), pos: 0 }; // -7
/// assert_eq!(div_const_pm::<TiesEven>(a, 2, true).lane(0), PmLane::Exact(-4), "-3.5 to even");
/// ```
pub fn div_const_pm<R: crate::hpc::codec8::Rounding>(a: Pm, d_mag: u8, d_positive: bool) -> PmQuotient {
    PmDivisor::<R>::new(d_mag, d_positive).div(a)
}

/// The signed sum of the touched lanes of `x`, exact; `None` when no lane is
/// touched. Positive and negative magnitudes are summed apart with
/// `sum_bytes_u64` and subtracted once.
///
/// ```
/// use ndarray::hpc::abakus::pm::{sum_pm, Pm};
/// use ndarray::simd::U8x64;
/// let x = Pm { mag: U8x64::splat(255), pos: u64::MAX >> 1 }; // 63 × +255, 1 × -255
/// assert_eq!(sum_pm(x), Some(62 * 255));
/// assert_eq!(sum_pm(Pm::untouched()), None);
/// ```
#[inline(always)]
pub fn sum_pm(x: Pm) -> Option<i32> {
    if touched(x) == 0 {
        return None;
    }
    let zero = U8x64::splat(0);
    let pos = U8x64::mask_blend(x.pos, zero, x.mag).sum_bytes_u64();
    let neg = U8x64::mask_blend(!x.pos, zero, x.mag).sum_bytes_u64();
    Some(pos as i32 - neg as i32)
}

// ── Multiply-accumulate ───────────────────────────────────────────────────

/// Products one stripe of a [`PmMac`] holds with no check:
/// `⌊(2³² − 1) / 65 025⌋`. A fold of at most this many [`PmMac::add_mul`]
/// steps cannot overflow, so it runs without a width test per step.
pub const MAC_STEPS: u32 = 66_051;

/// Byte position, within each group of four lanes, of the lane that stripe
/// `k` holds. The stripes come from reading the same register as `u16` and
/// then `u32` lanes, whose low half is the lower-addressed lane only on a
/// little-endian target.
const STRIPE_BYTE: [usize; 4] = if cfg!(target_endian = "little") {
    [0, 2, 1, 3]
} else {
    [3, 1, 2, 0]
};

/// The four `u32` stripes of 64 `u8 × u8` products, without materializing
/// byte planes: the magnitudes are read as `u16` lanes, the even and odd
/// bytes multiply in place (`mullo`, exact up to 65 025), and each `u16`
/// product is read as the low or high half of a `u32` lane.
#[inline(always)]
fn stripes(a: U8x64, b: U8x64) -> [crate::simd::U32x16; 4] {
    use crate::simd::{ReinterpretBits, U32x16};
    let (a, b) = (a.reinterpret_as_u16x32(ReinterpretBits), b.reinterpret_as_u16x32(ReinterpretBits));
    let even = a.shl(8).shr(8).mullo(b.shl(8).shr(8));
    let odd = a.shr(8).mullo(b.shr(8));
    let (e, o) = (even.reinterpret_as_u32x16(ReinterpretBits), odd.reinterpret_as_u32x16(ReinterpretBits));
    let s = U32x16::splat(16);
    [(e << s) >> s, e >> s, (o << s) >> s, o >> s]
}

/// An element-wise multiply-accumulate over [`Pm`] blocks:
/// `acc[i] += a[i] · b[i]`, exact, for up to [`MAC_STEPS`] steps.
///
/// The polarity is routed before the multiply, where the masks are native:
/// the magnitude of `a` is split into the lanes whose product is positive
/// and the lanes whose product is negative, and each half accumulates into
/// unsigned `u32` stripes. The signed result is `positive − negative`,
/// formed in `i64` only in [`PmMac::finish`], so cancellation is exact
/// however large either side grew.
///
/// Absence: a product with a never-touched operand is never touched (the
/// xor law), and contributes nothing: never touched is the identity of the
/// accumulation (the additive law). A lane is touched in the result when at
/// least one of its products was; a touched lane that sums to zero is `+0`.
///
/// Scale: every product accumulated must have the same scale
/// `s_a · s_b`. [`PmMac::new`] records it; [`PmMac::add_mul_scaled`] and
/// [`PmMac::merge`] check it. Plain [`PmMac::add_mul`] trusts the caller.
///
/// ```
/// use ndarray::hpc::abakus::pm::{PmMac, Pm};
/// use ndarray::simd::U8x64;
/// let a = Pm { mag: U8x64::splat(255), pos: u64::MAX }; // +255
/// let b = Pm { mag: U8x64::splat(255), pos: 0 }; // -255
/// let acc = PmMac::new(1.0).add_mul(a, b).add_mul(a, a); // -65 025 + 65 025
/// let sum = acc.finish();
/// assert_eq!(sum.lane(0), Some(0), "a touched zero is +0, not absent");
/// assert_eq!(PmMac::new(1.0).finish().lane(0), None, "nothing accumulated");
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PmMac {
    pos: [crate::simd::U32x16; 4],
    neg: [crate::simd::U32x16; 4],
    touched: u64,
    steps: u32,
    scale: f32,
}

impl PmMac {
    /// An empty accumulator for products at scale `scale` (`s_a · s_b`).
    ///
    /// # Panics
    /// When `scale` is not positive and finite.
    pub fn new(scale: f32) -> Self {
        assert!(scale.is_finite() && scale > 0.0, "PmMac: scale {scale} is not positive and finite");
        let z = crate::simd::U32x16::splat(0);
        PmMac {
            pos: [z; 4],
            neg: [z; 4],
            touched: 0,
            steps: 0,
            scale,
        }
    }

    /// The product scale this accumulator was built for.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Steps accumulated so far; at most [`MAC_STEPS`].
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// `acc[i] += a[i] · b[i]`. No width check: the caller keeps the fold
    /// within [`MAC_STEPS`] (checked in debug builds).
    #[inline(always)]
    pub fn add_mul(mut self, a: Pm, b: Pm) -> Self {
        debug_assert!(self.steps < MAC_STEPS, "PmMac: more than MAC_STEPS steps");
        let zero = U8x64::splat(0);
        let both = touched(a) & touched(b);
        let negative = both & (a.pos ^ b.pos);
        let (pa, na) = (U8x64::mask_blend(both & !negative, zero, a.mag), U8x64::mask_blend(negative, zero, a.mag));
        let (p, n) = (stripes(pa, b.mag), stripes(na, b.mag));
        for k in 0..4 {
            self.pos[k] = self.pos[k] + p[k];
            self.neg[k] = self.neg[k] + n[k];
        }
        self.touched |= both;
        self.steps += 1;
        self
    }

    /// [`PmMac::add_mul`] after checking that the operands' scales give this
    /// accumulator's product scale.
    ///
    /// # Panics
    /// When `s_a · s_b` differs from [`PmMac::scale`].
    #[inline(always)]
    pub fn add_mul_scaled(self, a: Pm, s_a: f32, b: Pm, s_b: f32) -> Self {
        assert_eq!(
            (s_a * s_b).to_bits(),
            self.scale.to_bits(),
            "PmMac: product scale {} differs from {}",
            s_a * s_b,
            self.scale
        );
        self.add_mul(a, b)
    }

    /// Folds `a[k] · b[k]` for every `k` into the accumulator. The bound is
    /// checked once for the whole fold, never per step.
    ///
    /// # Panics
    /// When the slices differ in length, or the fold would pass [`MAC_STEPS`].
    pub fn fold(self, a: &[Pm], b: &[Pm]) -> Self {
        assert_eq!(a.len(), b.len(), "PmMac::fold: {} and {} blocks", a.len(), b.len());
        assert!(
            a.len() as u64 + u64::from(self.steps) <= u64::from(MAC_STEPS),
            "PmMac::fold: {} steps would pass MAC_STEPS; use PmMacWide",
            a.len()
        );
        a.iter()
            .zip(b)
            .fold(self, |acc, (&x, &y)| acc.add_mul(x, y))
    }

    /// Merges two accumulators for the same product scale.
    ///
    /// # Panics
    /// When the scales differ, or the merged steps would pass [`MAC_STEPS`].
    pub fn merge(mut self, other: Self) -> Self {
        assert_eq!(self.scale.to_bits(), other.scale.to_bits(), "PmMac::merge: scales differ");
        assert!(self.steps + other.steps <= MAC_STEPS, "PmMac::merge: steps would pass MAC_STEPS");
        for k in 0..4 {
            self.pos[k] = self.pos[k] + other.pos[k];
            self.neg[k] = self.neg[k] + other.neg[k];
        }
        self.touched |= other.touched;
        self.steps += other.steps;
        self
    }

    /// The exact signed sums, per lane.
    pub fn finish(self) -> PmMacSum {
        let mut values = [0i64; 64];
        for k in 0..4 {
            let (p, n) = (self.pos[k].to_array(), self.neg[k].to_array());
            for j in 0..16 {
                values[4 * j + STRIPE_BYTE[k]] = i64::from(p[j]) - i64::from(n[j]);
            }
        }
        PmMacSum {
            values,
            touched: self.touched,
            scale: self.scale,
        }
    }
}

/// The exact result of a [`PmMac`] or [`PmMacWide`] fold.
///
/// ```
/// use ndarray::hpc::abakus::pm::{PmMac, Pm};
/// use ndarray::simd::U8x64;
/// let x = Pm { mag: U8x64::splat(3), pos: u64::MAX >> 1 }; // 63 × +3, 1 × -3
/// let sum = PmMac::new(0.5).add_mul(x, x).finish(); // 9 per lane
/// assert_eq!(sum.total(), Some(64 * 9));
/// assert_eq!(sum.scale(), 0.5);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmMacSum {
    values: [i64; 64],
    touched: u64,
    scale: f32,
}

impl PmMacSum {
    /// Lane `i` (`i < 64`): `None` when no product in it was touched.
    pub fn lane(&self, i: usize) -> Option<i64> {
        assert!(i < 64, "lane {i} out of range");
        (self.touched >> i & 1 == 1).then_some(self.values[i])
    }

    /// Lanes that received at least one touched product.
    pub fn touched(&self) -> u64 {
        self.touched
    }

    /// The horizontal sum over the touched lanes (a dot product over the
    /// fold), `None` when no lane is touched.
    pub fn total(&self) -> Option<i64> {
        (self.touched != 0).then(|| self.values.iter().sum())
    }

    /// The product scale `s_a · s_b`: a lane's value is `lane · scale`.
    pub fn scale(&self) -> f32 {
        self.scale
    }
}

/// [`PmMac`] for folds with no proven length: it flushes the `u32` stripes
/// into `i64` lanes once every [`MAC_STEPS`] steps. The check is one counter
/// compare per step and the flush is cold; a fold that is known to fit
/// [`MAC_STEPS`] uses [`PmMac`] and pays neither.
///
/// ```
/// use ndarray::hpc::abakus::pm::{PmMacWide, Pm, MAC_STEPS};
/// use ndarray::simd::U8x64;
/// let x = Pm { mag: U8x64::splat(255), pos: u64::MAX };
/// let mut acc = PmMacWide::new(1.0);
/// for _ in 0..MAC_STEPS + 1 {
///     acc = acc.add_mul(x, x);
/// }
/// let want = i64::from(MAC_STEPS + 1) * 65_025;
/// assert_eq!(acc.finish().lane(0), Some(want), "past u32::MAX, still exact");
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PmMacWide {
    flushed: [i64; 64],
    touched: u64,
    cur: PmMac,
}

impl PmMacWide {
    /// An empty accumulator for products at scale `scale`.
    pub fn new(scale: f32) -> Self {
        PmMacWide {
            flushed: [0; 64],
            touched: 0,
            cur: PmMac::new(scale),
        }
    }

    /// `acc[i] += a[i] · b[i]`, with no bound on the number of steps.
    #[inline(always)]
    pub fn add_mul(mut self, a: Pm, b: Pm) -> Self {
        if self.cur.steps == MAC_STEPS {
            self = self.flush();
        }
        self.cur = self.cur.add_mul(a, b);
        self
    }

    #[cold]
    fn flush(mut self) -> Self {
        let s = self.cur.finish();
        for (f, v) in self.flushed.iter_mut().zip(s.values) {
            *f += v;
        }
        self.touched |= s.touched;
        self.cur = PmMac::new(self.cur.scale);
        self
    }

    /// The exact signed sums, per lane.
    pub fn finish(self) -> PmMacSum {
        let s = self.flush();
        PmMacSum {
            values: s.flushed,
            touched: s.touched,
            scale: s.cur.scale,
        }
    }
}

// ── A prepared constant divisor ───────────────────────────────────────────

/// One constant divisor, prepared once: the reciprocal multiplier
/// `⌈2¹⁶ / d⌉` and the splatted divisor are computed at construction (cold),
/// so [`PmDivisor::div`] is multiplies and compares only. Same contract as
/// [`div_const_pm`], which prepares and divides in one call.
///
/// Measured (`examples/add_pm`): preparing once is no faster than
/// [`div_const_pm`] with a divisor known only at run time (the setup is one
/// integer division and a few splats per call). What is faster, about 2×, is
/// a divisor known at compile time, which the compiler folds into either form.
///
/// ```
/// use ndarray::hpc::abakus::pm::{PmDivisor, Pm, PmLane};
/// use ndarray::hpc::codec8::TiesEven;
/// use ndarray::simd::U8x64;
/// let by_minus_seven = PmDivisor::<TiesEven>::new(7, false);
/// let a = Pm { mag: U8x64::splat(25), pos: u64::MAX }; // +25 / -7 = -3.57
/// assert_eq!(by_minus_seven.div(a).lane(0), PmLane::Exact(-4));
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PmDivisor<R> {
    d_mag: u8,
    d_positive: bool,
    magic: crate::simd::U16x32,
    d8: U8x64,
    rounding: core::marker::PhantomData<R>,
}

impl<R: crate::hpc::codec8::Rounding> PmDivisor<R> {
    /// Prepares division by `±d_mag` (`d_positive` is the polarity bit).
    /// `(0, true)` is `+0`; `(0, false)` is the never-touched code.
    pub fn new(d_mag: u8, d_positive: bool) -> Self {
        use crate::simd::U16x32;
        let magic = if d_mag >= 2 {
            65_536u32.div_ceil(u32::from(d_mag)) as u16
        } else {
            0
        };
        PmDivisor {
            d_mag,
            d_positive,
            magic: U16x32::splat(magic),
            d8: U8x64::splat(d_mag),
            rounding: core::marker::PhantomData,
        }
    }

    /// `a ⊘ d` lane-wise, rounded by `R`.
    #[inline(always)]
    pub fn div(&self, a: Pm) -> PmQuotient {
        use crate::simd::U16x32;
        let zero = U8x64::splat(0);
        let b = Pm {
            mag: self.d8,
            pos: if self.d_positive { u64::MAX } else { 0 },
        };
        if self.d_mag == 0 {
            return PmQuotient {
                q: lift_xor(a, b, zero, zero),
                by_zero: if self.d_positive { touched(a) } else { 0 },
            };
        }
        let mag = if self.d_mag == 1 {
            a.mag
        } else {
            magic_divrem(mode::<R>(), a.mag, self.d8, self.magic, self.magic, 0).0
        };
        PmQuotient {
            q: lift_xor(a, b, mag, zero),
            by_zero: 0,
        }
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
