//! Canonical DR512 numerical Codec9, reusing Codec8's compile-time calibration
//! and nearest-rounding types without borrowing Codec8's storage or NaN policy.
//!
//! One u8 magnitude plus ONE epistemic presence/polarity bit per lane:
//!
//! | P | Magnitude | Meaning |
//! |---|-----------|---------|
//! | 0 | 0         | -0 = NaN = epistemically NEVER TOUCHED |
//! | 0 | 1..=255   | negative -1..=-255 |
//! | 1 | 0         | valid +0 |
//! | 1 | 1..=255   | positive +1..=+255 |
//!
//! 512 codewords, 511 numeric values, 1 never-touched sentinel. A value
//! quantized from -0.4 to zero **must** emit +0, never the -0 sentinel.
//! A WHERE(P=0 AND magnitude=0) is sufficient; do not allocate a second mask.
//! Epistemic presence is NOT a source-write or alpha-claim authorization.
//!
//! Storage, polarity, Sym and NaN policy are intentionally NOT configurable.
//! An Asym mode, a separate sign/validity plane, or an optional NaN policy
//! would violate this contract. The only knobs are the nearest rounding mode
//! (always a type parameter) and the scale.
//!
//! The scale comes in two forms that share one encoder, so equal scales give
//! byte-identical codewords:
//!
//! - [`Codec9`]: the scale is a compile-time [`Calibration`]. Use it where a
//!   table over codewords (`lut9`, a `LUT[a, b]`) must stay valid for every
//!   value ever encoded with it.
//! - [`Codec9Runtime`]: the scale is a value checked once at construction.
//!   Use it where the scale is learned or calibrated from data, for example a
//!   training loop that re-encodes features as its scale moves. It adds the
//!   batch forms [`Codec9Runtime::encode_touched_batch`] and
//!   [`Codec9Runtime::decode_batch`], which write and read the magnitude
//!   lane plus the one-bit presence plane (64 lanes per `u64`).
//!
//! A table built under one scale is not valid under another; a consumer that
//! changes the scale rebuilds its tables.
//!
//! ```
//! use ndarray::hpc::codec8::{Calibration, TiesEven};
//! use ndarray::hpc::codec9::{Codec9, EpiLane9};
//! struct Unit;
//! impl Calibration for Unit {
//!     const SCALE: f32 = 1.0;
//!     const ZERO_POINT: i32 = 0;
//! }
//! type Q = Codec9<TiesEven, Unit>;
//! assert_eq!(Q::encode_touched(-0.4).unwrap().codeword(), 0x100);
//! assert_eq!(EpiLane9::NEVER_TOUCHED.codeword(), 0);
//! ```

use core::marker::PhantomData;

use super::codec8::{Calibration, Rounding, TiesAway, TiesEven};

/// Restricts DR512 quantization to nearest rounding, never Floor.
/// Floor would turn -0.4 into -1 rather than the required +0.
pub trait NearestRounding9: Rounding {}

impl NearestRounding9 for TiesEven {}
impl NearestRounding9 for TiesAway {}

/// One of the canonical 512 DR512 codewords.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpiLane9 {
    magnitude: u8,
    positive: bool,
}

impl EpiLane9 {
    /// The unique -0 codeword, meaning epistemically never touched.
    pub const NEVER_TOUCHED: Self = Self {
        magnitude: 0,
        positive: false,
    };

    /// Returns the canonical codeword, with presence in bit 8.
    #[must_use]
    pub const fn codeword(self) -> u16 {
        (self.magnitude as u16) | ((self.positive as u16) << 8)
    }

    /// Reads one 9-bit codeword, refusing values beyond 511.
    #[must_use]
    pub const fn from_codeword(code: u16) -> Option<Self> {
        if code > 511 {
            None
        } else {
            Some(Self {
                magnitude: code as u8,
                positive: code & 0x100 != 0,
            })
        }
    }

    /// Evaluates WHERE(P=0 AND M=0), without creating another bitmap.
    #[must_use]
    pub const fn never_touched(self) -> bool {
        !self.positive && self.magnitude == 0
    }

    /// Returns a signed numeric value, or None only for untouched -0.
    #[must_use]
    pub const fn value(self) -> Option<i16> {
        if self.never_touched() {
            None
        } else if self.positive {
            Some(self.magnitude as i16)
        } else {
            Some(-(self.magnitude as i16))
        }
    }

    /// Returns the stored unsigned magnitude.
    #[must_use]
    pub const fn magnitude(self) -> u8 {
        self.magnitude
    }

    /// Returns the canonical epistemic presence/polarity bit.
    #[must_use]
    pub const fn presence(self) -> bool {
        self.positive
    }
}

/// A finite-value-only encoder never invents "never touched".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec9Error {
    /// An explicitly touched NaN or infinity is not a numeric value.
    NonFinite,
    /// A runtime scale that is zero, negative, NaN or infinite.
    InvalidScale,
    /// Batch slices whose lengths do not describe the same lanes.
    LengthMismatch,
    /// A checked encode whose quantized value lies outside `i64`.
    OutOfRange,
}

/// A touched value from a checked encode: a lane when its quantized
/// magnitude fits 255, or its exact quantized value when it does not.
///
/// [`Codec9::encode_touched`] saturates at magnitude 255; the checked form
/// hands the value back instead, so a wide path (an exact escape) can carry
/// it, the way `abakus::pm` hands back a carry lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantized9 {
    /// The lane, identical to what [`Codec9::encode_touched`] returns.
    Lane(EpiLane9),
    /// The exact quantized value, `|v| > 255`.
    Wide(i64),
}

/// A finite, non-negative `f32` as `m · 2^e`, with `m < 2^24`.
#[inline(always)]
fn significand_exponent(x: f32) -> (u32, i32) {
    let bits = x.to_bits() & 0x7FFF_FFFF;
    let (frac, biased) = (bits & 0x7F_FFFF, (bits >> 23) as i32);
    if biased == 0 {
        (frac, -149) // subnormal (or zero)
    } else {
        (frac | 0x80_0000, biased - 150)
    }
}

/// `|value| / scale` rounded ONCE, by `R`, from the exact quotient.
///
/// `R::round(value / scale)` rounds twice: the f32 division rounds the
/// quotient to 24 bits, then `R` rounds that to an integer. The first
/// rounding can land a quotient that is not a half exactly on one (measured:
/// a binary16 weight over its f32 per-channel scale is -328.500008 exactly,
/// the f32 quotient is -328.5, and ties-to-even then gives -328 instead of
/// -329), or move it across a half. Here both operands become integers,
/// `|value| = a · 2^p` and `scale = b · 2^q`, and `R::div_round` rounds
/// `a · 2^(p-q) / b` exactly, the integer rounder `abakus::pm` already uses.
///
/// Saturates at `u128::MAX` for a quotient of 2^76 or more: no caller can
/// hold it, and both callers only compare it against 255 or 2^63.
/// `scale` must be finite and positive and `value` finite.
#[inline(always)]
fn quotient_magnitude<R: NearestRounding9>(value: f32, scale: f32) -> u128 {
    let ((a, p), (b, q)) = (significand_exponent(value), significand_exponent(scale));
    if a == 0 {
        return 0;
    }
    let shift = p - q;
    if shift >= 0 {
        // a < 2^24 and b >= 1: past a shift of 100 the quotient is above 2^76.
        if shift > 100 {
            return u128::MAX;
        }
        R::div_round(u128::from(a) << shift, u128::from(b))
    } else {
        // The quotient is below 2^24 / 2^-shift; past 103 it is below 2^-79,
        // never a half (a half needs 2a = b · 2^-shift, so -shift <= 25), so 0.
        if -shift > 103 {
            return 0;
        }
        R::div_round(u128::from(a), u128::from(b) << -shift)
    }
}

/// The one checked encoder both scale forms call.
#[inline(always)]
fn encode_checked_with_scale<R: NearestRounding9>(value: f32, scale: f32) -> Result<Quantized9, Codec9Error> {
    if !value.is_finite() {
        return Err(Codec9Error::NonFinite);
    }
    let magnitude = quotient_magnitude::<R>(value, scale);
    if magnitude <= 255 {
        return encode_with_scale::<R>(value, scale).map(Quantized9::Lane);
    }
    // Both rounding modes are symmetric, so the sign applies after rounding.
    // i64 holds [-2^63, 2^63): magnitude 2^63 only as a negative value.
    let negative = value.is_sign_negative();
    match (i64::try_from(magnitude), negative) {
        (Ok(m), false) => Ok(Quantized9::Wide(m)),
        (Ok(m), true) => Ok(Quantized9::Wide(-m)),
        (Err(_), true) if magnitude == 1u128 << 63 => Ok(Quantized9::Wide(i64::MIN)),
        _ => Err(Codec9Error::OutOfRange),
    }
}

/// The one encoder both scale forms call.
#[inline(always)]
fn encode_with_scale<R: NearestRounding9>(value: f32, scale: f32) -> Result<EpiLane9, Codec9Error> {
    if !value.is_finite() {
        return Err(Codec9Error::NonFinite);
    }
    let magnitude = quotient_magnitude::<R>(value, scale).min(255) as u8;
    Ok(EpiLane9 {
        magnitude,
        // A touched value that rounds to zero is +0, whatever its sign.
        positive: !value.is_sign_negative() || magnitude == 0,
    })
}

/// The one decoder both scale forms call.
#[inline(always)]
fn decode_with_scale(lane: EpiLane9, scale: f32) -> f32 {
    match lane.value() {
        None => f32::NAN,
        Some(v) => f32::from(v) * scale,
    }
}

/// Compile-time-calibrated canonical DR512 numeric codec.
///
/// Reuses Codec8's `Rounding` and `Calibration` traits. Neither the
/// bit meaning nor storage/NaN policy can be selected or adapted.
/// The calibration must have positive finite SCALE and ZERO_POINT=0.
///
/// ```compile_fail
/// use ndarray::hpc::codec8::{Calibration, Floor};
/// use ndarray::hpc::codec9::Codec9;
/// struct Unit;
/// impl Calibration for Unit {
///     const SCALE: f32 = 1.0;
///     const ZERO_POINT: i32 = 0;
/// }
/// let _ = Codec9::<Floor, Unit>::encode_touched(-0.4);
/// ```
pub struct Codec9<R: NearestRounding9, C: Calibration>(PhantomData<(R, C)>);

impl<R: NearestRounding9, C: Calibration> Codec9<R, C> {
    #[inline(always)]
    fn assert_calibration() {
        const {
            assert!(C::SCALE > 0.0 && C::SCALE < f32::INFINITY, "Codec9 scale must be finite and positive");
            assert!(C::ZERO_POINT == 0, "Codec9 requires Sym with ZERO_POINT=0");
        }
    }

    /// Encodes a TOUCHED finite value. Any rounded zero is canonical +0,
    /// regardless of input sign; -0/NaN is never manufactured by rounding.
    /// Finite out-of-range values saturate at magnitude 255.
    pub fn encode_touched(value: f32) -> Result<EpiLane9, Codec9Error> {
        Self::assert_calibration();
        encode_with_scale::<R>(value, C::SCALE)
    }

    /// Encodes a touched finite value without saturating: a lane when the
    /// quantized magnitude fits 255 (the same lane as
    /// [`Self::encode_touched`]), otherwise the exact quantized value.
    /// Refuses a value whose quantized form lies outside `i64`.
    pub fn encode_touched_checked(value: f32) -> Result<Quantized9, Codec9Error> {
        Self::assert_calibration();
        encode_checked_with_scale::<R>(value, C::SCALE)
    }

    /// Decodes -0 into a floating NaN and all other codes using calibration.
    /// This is an explicit numeric view, not a permission or NULL decision.
    #[must_use]
    pub fn decode(lane: EpiLane9) -> f32 {
        Self::assert_calibration();
        decode_with_scale(lane, C::SCALE)
    }
}

/// DR512 Codec9 with a scale chosen at run time.
///
/// Same storage, polarity, Sym and NaN contract as [`Codec9`], and the same
/// encoder: for a scale equal to a [`Calibration`]'s `SCALE` the codewords are
/// identical. The scale must be positive and finite; there is no zero point.
///
/// ```
/// use ndarray::hpc::codec8::TiesEven;
/// use ndarray::hpc::codec9::Codec9Runtime;
/// let c = Codec9Runtime::<TiesEven>::new(0.5).unwrap();
/// assert_eq!(c.encode_touched(-0.2).unwrap().codeword(), 0x100); // touched zero is +0
/// let (mut m, mut p) = ([0u8; 2], [0u64; 1]);
/// c.encode_touched_batch(&[1.0, -1.0], &mut m, &mut p).unwrap();
/// assert_eq!((m, p[0]), ([2, 2], 0b01));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Codec9Runtime<R: NearestRounding9> {
    scale: f32,
    _rounding: PhantomData<R>,
}

impl<R: NearestRounding9> Codec9Runtime<R> {
    /// Checks the scale once; every later call relies on it.
    pub fn new(scale: f32) -> Result<Self, Codec9Error> {
        if scale > 0.0 && scale < f32::INFINITY {
            Ok(Self {
                scale,
                _rounding: PhantomData,
            })
        } else {
            Err(Codec9Error::InvalidScale)
        }
    }

    /// The scale this codec encodes with.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Encodes one touched finite value; see [`Codec9::encode_touched`].
    pub fn encode_touched(&self, value: f32) -> Result<EpiLane9, Codec9Error> {
        encode_with_scale::<R>(value, self.scale)
    }

    /// Encodes one touched finite value without saturating; see
    /// [`Codec9::encode_touched_checked`].
    pub fn encode_touched_checked(&self, value: f32) -> Result<Quantized9, Codec9Error> {
        encode_checked_with_scale::<R>(value, self.scale)
    }

    /// Decodes one lane; never-touched becomes NaN.
    #[must_use]
    pub fn decode(&self, lane: EpiLane9) -> f32 {
        decode_with_scale(lane, self.scale)
    }

    /// Encodes `values` as touched lanes: `magnitudes[i]` and bit `i % 64` of
    /// `presence[i / 64]`.
    ///
    /// `magnitudes` must have `values.len()` entries and `presence` exactly
    /// `values.len().div_ceil(64)` words. Presence bits past the last value
    /// are cleared: those lanes do not exist, so they read as never touched.
    /// Every value is checked before anything is written, so a non-finite
    /// value leaves both outputs unchanged.
    pub fn encode_touched_batch(
        &self, values: &[f32], magnitudes: &mut [u8], presence: &mut [u64],
    ) -> Result<(), Codec9Error> {
        if magnitudes.len() != values.len() || presence.len() != values.len().div_ceil(64) {
            return Err(Codec9Error::LengthMismatch);
        }
        if !values.iter().all(|v| v.is_finite()) {
            return Err(Codec9Error::NonFinite);
        }
        for (w, word) in presence.iter_mut().enumerate() {
            let lanes = (values.len() - 64 * w).min(64);
            let mut bits = 0u64;
            for k in 0..lanes {
                let i = 64 * w + k;
                let lane = encode_with_scale::<R>(values[i], self.scale)?;
                magnitudes[i] = lane.magnitude;
                bits |= u64::from(lane.positive) << k;
            }
            *word = bits;
        }
        Ok(())
    }

    /// Decodes a magnitude lane and its presence plane into `out`;
    /// never-touched lanes (P=0, M=0) become NaN.
    ///
    /// `out` must have `magnitudes.len()` entries and `presence` exactly
    /// `magnitudes.len().div_ceil(64)` words.
    pub fn decode_batch(&self, magnitudes: &[u8], presence: &[u64], out: &mut [f32]) -> Result<(), Codec9Error> {
        if out.len() != magnitudes.len() || presence.len() != magnitudes.len().div_ceil(64) {
            return Err(Codec9Error::LengthMismatch);
        }
        for (i, (&m, o)) in magnitudes.iter().zip(out.iter_mut()).enumerate() {
            let positive = presence[i / 64] >> (i % 64) & 1 == 1;
            *o = decode_with_scale(EpiLane9 { magnitude: m, positive }, self.scale);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Unit;
    impl Calibration for Unit {
        const SCALE: f32 = 1.0;
        const ZERO_POINT: i32 = 0;
    }
    type Even = Codec9<TiesEven, Unit>;
    type Away = Codec9<TiesAway, Unit>;

    /// Within ±255 the checked encoder returns exactly the lane the
    /// saturating one does, the -0.49999 → +0 rule included.
    #[test]
    fn checked_encode_matches_encode_touched_within_range() {
        let mut v = -255.4f32;
        while v <= 255.4 {
            assert_eq!(Even::encode_touched_checked(v), Even::encode_touched(v).map(Quantized9::Lane), "{v}");
            assert_eq!(Away::encode_touched_checked(v), Away::encode_touched(v).map(Quantized9::Lane), "{v}");
            v += 0.1;
        }
        let zero = Even::encode_touched_checked(-0.499_99).unwrap();
        assert_eq!(zero, Quantized9::Lane(EpiLane9::from_codeword(0x100).unwrap()), "-0.49999 is +0");
    }

    /// Past ±255 it hands back the exact quantized value where the saturating
    /// encoder clamps; outside i64 it refuses.
    #[test]
    fn checked_encode_escapes_instead_of_saturating() {
        assert_eq!(Even::encode_touched(300.0).unwrap().value(), Some(255), "saturates");
        assert_eq!(Even::encode_touched_checked(300.0), Ok(Quantized9::Wide(300)));
        assert_eq!(Even::encode_touched_checked(-256.0), Ok(Quantized9::Wide(-256)));
        assert_eq!(Even::encode_touched_checked(255.5), Ok(Quantized9::Wide(256)), "ties even");
        assert_eq!(Even::encode_touched_checked(-9_223_372_036_854_775_808.0), Ok(Quantized9::Wide(i64::MIN)));
        assert_eq!(Even::encode_touched_checked(9_223_372_036_854_775_808.0), Err(Codec9Error::OutOfRange));
        assert_eq!(Even::encode_touched_checked(1e30), Err(Codec9Error::OutOfRange));
        assert_eq!(Even::encode_touched_checked(f32::NAN), Err(Codec9Error::NonFinite));
        let rt = Codec9Runtime::<TiesEven>::new(0.5).unwrap();
        assert_eq!(rt.encode_touched_checked(200.0), Ok(Quantized9::Wide(400)));
        assert_eq!(rt.encode_touched_checked(-0.2), Ok(Quantized9::Lane(EpiLane9::from_codeword(0x100).unwrap())));
    }

    #[test]
    fn all_512_codewords_are_unique_and_absence_is_exactly_zero_and_zero() {
        let mut absent = 0usize;
        for code in 0..512u16 {
            let lane = EpiLane9::from_codeword(code).unwrap();
            assert_eq!(lane.codeword(), code);
            if lane.never_touched() {
                absent += 1;
                assert_eq!(code, 0);
                assert!(Even::decode(lane).is_nan());
            } else {
                let expected = if code < 256 {
                    -(code as i16)
                } else {
                    (code - 256) as i16
                };
                assert_eq!(lane.value(), Some(expected));
                assert_eq!(Even::decode(lane), expected as f32);
            }
        }
        assert_eq!(absent, 1);
        assert_eq!(EpiLane9::from_codeword(512), None);
    }

    #[test]
    fn negative_ceiling_zero_never_fabricates_epistemic_absence() {
        for v in [-0.0, -0.00001, -0.4, -0.49999, -0.5, 0.0, 0.4] {
            let code = Even::encode_touched(v).unwrap();
            assert_eq!(code.codeword(), 0x100, "touched {v} must be valid +0");
            assert!(!code.never_touched());
        }
        assert_eq!(Away::encode_touched(-0.4).unwrap().codeword(), 0x100);
        assert_eq!(Away::encode_touched(-0.5).unwrap().codeword(), 0x001);
        assert_eq!(Even::encode_touched(-0.50001).unwrap().codeword(), 0x001);
        assert_eq!(Even::encode_touched(-1.0).unwrap().codeword(), 0x001);
        assert_eq!(Even::encode_touched(0.0).unwrap().codeword(), 0x100);
        assert_eq!(Even::encode_touched(255.0).unwrap().codeword(), 0x1ff);
        assert_eq!(Even::encode_touched(-255.0).unwrap().codeword(), 0x0ff);
        assert_eq!(Even::encode_touched(1000.0).unwrap().codeword(), 0x1ff);
        assert_eq!(Even::encode_touched(-1000.0).unwrap().codeword(), 0x0ff);
    }

    #[test]
    fn only_explicitly_unvisited_lanes_get_the_sentinel() {
        assert_eq!(EpiLane9::NEVER_TOUCHED.codeword(), 0);
        for value in -255..=255 {
            let encoded = Even::encode_touched(value as f32).unwrap();
            assert!(!encoded.never_touched());
            assert_eq!(encoded.value(), Some(value));
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(Even::encode_touched(invalid), Err(Codec9Error::NonFinite));
        }
    }

    struct Tenth;
    impl Calibration for Tenth {
        const SCALE: f32 = 0.1;
        const ZERO_POINT: i32 = 0;
    }

    fn probe_values() -> Vec<f32> {
        let mut v: Vec<f32> = (-3000..=3000).map(|i| i as f32 * 0.0137).collect();
        v.extend([0.0, -0.0, -0.04, -0.05, -0.050001, 0.05, 1e-30, -1e-30, 25.5, -25.5, 1e9, -1e9]);
        v
    }

    #[test]
    fn runtime_scale_gives_the_same_codewords_as_the_compile_time_codec() {
        let even = Codec9Runtime::<TiesEven>::new(0.1).unwrap();
        let away = Codec9Runtime::<TiesAway>::new(0.1).unwrap();
        for v in probe_values() {
            assert_eq!(even.encode_touched(v), Codec9::<TiesEven, Tenth>::encode_touched(v), "{v}");
            assert_eq!(away.encode_touched(v), Codec9::<TiesAway, Tenth>::encode_touched(v), "{v}");
        }
        for code in 0..512u16 {
            let lane = EpiLane9::from_codeword(code).unwrap();
            let (rt, ct) = (even.decode(lane), Codec9::<TiesEven, Tenth>::decode(lane));
            assert!(rt.to_bits() == ct.to_bits() || (rt.is_nan() && ct.is_nan()), "{code}");
        }
    }

    #[test]
    fn runtime_scale_keeps_the_touched_zero_rule() {
        let c = Codec9Runtime::<TiesEven>::new(0.5).unwrap();
        for v in [-0.0, -0.1, -0.249, -0.25] {
            assert_eq!(c.encode_touched(v).unwrap().codeword(), 0x100, "{v}");
        }
        assert_eq!(c.encode_touched(-0.2501).unwrap().codeword(), 0x001);
        assert_eq!(c.encode_touched(f32::NAN), Err(Codec9Error::NonFinite));
    }

    #[test]
    fn runtime_scale_refuses_an_unusable_scale() {
        for s in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(Codec9Runtime::<TiesEven>::new(s).err(), Some(Codec9Error::InvalidScale), "{s}");
        }
        assert!(Codec9Runtime::<TiesEven>::new(f32::MIN_POSITIVE).is_ok());
    }

    #[test]
    fn a_different_scale_gives_different_codewords() {
        // Can-fire half: the scale is used, not ignored.
        let a = Codec9Runtime::<TiesEven>::new(0.1).unwrap();
        let b = Codec9Runtime::<TiesEven>::new(0.2).unwrap();
        assert_ne!(a.encode_touched(1.0), b.encode_touched(1.0));
    }

    #[test]
    fn batch_encode_matches_per_value_encode_and_writes_the_presence_plane() {
        let c = Codec9Runtime::<TiesEven>::new(0.0137).unwrap();
        let values = probe_values();
        let n = values.len();
        let mut mags = vec![0xAAu8; n];
        let mut pres = vec![u64::MAX; n.div_ceil(64)];
        c.encode_touched_batch(&values, &mut mags, &mut pres)
            .unwrap();
        let mut positives = 0;
        for (i, &v) in values.iter().enumerate() {
            let one = c.encode_touched(v).unwrap();
            let bit = pres[i / 64] >> (i % 64) & 1 == 1;
            assert_eq!((mags[i], bit), (one.magnitude(), one.presence()), "lane {i} value {v}");
            positives += bit as usize;
        }
        // Anti-vacuity: both polarities occur, and no touched lane is the sentinel.
        assert!(positives > 0 && positives < n);
        assert!((0..n).all(|i| mags[i] != 0 || pres[i / 64] >> (i % 64) & 1 == 1));
        // Bits past the last lane are cleared: those lanes were never touched.
        let tail = n % 64;
        if tail != 0 {
            assert_eq!(pres[n / 64] >> tail, 0);
        }
    }

    #[test]
    fn batch_round_trip_decodes_the_same_floats() {
        let c = Codec9Runtime::<TiesAway>::new(0.25).unwrap();
        let values: Vec<f32> = (-600..600).map(|i| i as f32 * 0.11).collect();
        let n = values.len();
        let (mut mags, mut pres) = (vec![0u8; n], vec![0u64; n.div_ceil(64)]);
        c.encode_touched_batch(&values, &mut mags, &mut pres)
            .unwrap();
        let mut out = vec![0f32; n];
        c.decode_batch(&mags, &pres, &mut out).unwrap();
        for i in 0..n {
            assert_eq!(out[i], c.decode(c.encode_touched(values[i]).unwrap()), "lane {i}");
        }
    }

    #[test]
    fn batch_decode_turns_never_touched_lanes_into_nan() {
        let c = Codec9Runtime::<TiesEven>::new(1.0).unwrap();
        let mags = [0u8, 0, 7, 7];
        let pres = [0b0110u64];
        let mut out = [0f32; 4];
        c.decode_batch(&mags, &pres, &mut out).unwrap();
        assert!(out[0].is_nan());
        assert_eq!(&out[1..], &[0.0, 7.0, -7.0]);
    }

    #[test]
    fn batch_encode_refuses_non_finite_input_and_bad_lengths() {
        let c = Codec9Runtime::<TiesEven>::new(1.0).unwrap();
        let (mut m, mut p) = ([0u8; 3], [0u64; 1]);
        assert_eq!(c.encode_touched_batch(&[1.0, f32::INFINITY, 2.0], &mut m, &mut p), Err(Codec9Error::NonFinite));
        assert_eq!((m, p), ([0u8; 3], [0u64; 1]), "a refused batch must not write");
        assert_eq!(c.encode_touched_batch(&[1.0; 3], &mut [0u8; 2], &mut p), Err(Codec9Error::LengthMismatch));
        assert_eq!(c.encode_touched_batch(&[1.0; 65], &mut [0u8; 65], &mut p), Err(Codec9Error::LengthMismatch));
        let mut out = [0f32; 3];
        assert_eq!(c.decode_batch(&m, &[], &mut out), Err(Codec9Error::LengthMismatch));
    }

    /// The case that was measured: a binary16 weight (op 143 of the face
    /// detector) over its f32 per-channel scale max|w|/511. The exact quotient
    /// is -328.500008..., the f32 quotient is -328.5, and the old encoder
    /// rounded that manufactured tie to -328. One rounding gives -329.
    #[test]
    fn a_quotient_just_past_a_half_is_not_rounded_as_a_tie() {
        let w = f32::from_bits(0xbd7d_2000); // -0.061798095703125
        let s = f32::from_bits(0x3945_42a1); // 0.00018812205...
        assert_eq!(w / s, -328.5, "can-fire: the f32 division manufactures the tie");
        assert_eq!((w / s).round_ties_even(), -328.0, "the old double rounding");
        let even = Codec9Runtime::<TiesEven>::new(s).unwrap();
        let away = Codec9Runtime::<TiesAway>::new(s).unwrap();
        assert_eq!(even.encode_touched_checked(w), Ok(Quantized9::Wide(-329)));
        assert_eq!(away.encode_touched_checked(w), Ok(Quantized9::Wide(-329)));
        // An exact tie still follows the rounding mode: 0.75 / 0.5 = 1.5 and
        // -328.5 * 0.25 / 0.25 = -328.5, both exact.
        let half = Codec9Runtime::<TiesEven>::new(0.5).unwrap();
        assert_eq!(half.encode_touched(0.75).unwrap().value(), Some(2), "1.5 ties to even");
        let quarter = Codec9Runtime::<TiesEven>::new(0.25).unwrap();
        assert_eq!(quarter.encode_touched_checked(-82.125), Ok(Quantized9::Wide(-328)), "-328.5 ties to even");
        let quarter_away = Codec9Runtime::<TiesAway>::new(0.25).unwrap();
        assert_eq!(quarter_away.encode_touched_checked(-82.125), Ok(Quantized9::Wide(-329)), "-328.5 ties away");
    }

    /// The exact quotient `value / scale` of two f32 as a reduced pair of
    /// integers `(num, den)` scaled by a power of two, rounded by the
    /// reference rule for nearest, ties as `away` says. Independent of the
    /// encoder: it compares `2 * num` with `(2k + 1) * den` directly.
    fn reference_round(value: f32, scale: f32, away: bool) -> i128 {
        fn parts(x: f32) -> (i128, i32) {
            let bits = x.to_bits() & 0x7FFF_FFFF;
            let (frac, e) = (i128::from(bits & 0x7F_FFFF), (bits >> 23) as i32);
            if e == 0 {
                (frac, -149)
            } else {
                (frac | 0x80_0000, e - 150)
            }
        }
        let ((a, p), (b, q)) = (parts(value), parts(scale));
        // value / scale = a * 2^(p - q) / b; keep both sides integral.
        let (num, den) = if p >= q { (a << (p - q), b) } else { (a, b << (q - p)) };
        let k = num / den; // floor of the magnitude
        let twice_rem = 2 * (num - k * den);
        let m = match twice_rem.cmp(&den) {
            core::cmp::Ordering::Less => k,
            core::cmp::Ordering::Greater => k + 1,
            core::cmp::Ordering::Equal if away => k + 1,
            core::cmp::Ordering::Equal => k + (k & 1),
        };
        if value.is_sign_negative() {
            -m
        } else {
            m
        }
    }

    /// Near-ties built on purpose: f32((k + 1/2) * s) lands within an ulp of a
    /// half on either side, or exactly on it. Every one must round as the
    /// exact quotient says. Can-fire: the f32 division disagrees on some.
    #[test]
    fn checked_encode_rounds_the_exact_quotient_once() {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (mut cases, mut exact_ties, mut f32_wrong) = (0usize, 0usize, 0usize);
        for _ in 0..200_000 {
            let r = next();
            let scale = f32::from_bits(0x3000_0000 + (r as u32 & 0x0FFF_FFFF)); // ~1e-10 .. ~1e-1
            let k = (r >> 32) as i64 % 4096 - 2048;
            let value = ((k as f64 + 0.5) * f64::from(scale)) as f32;
            if !value.is_finite() || scale <= 0.0 {
                continue;
            }
            cases += 1;
            for away in [false, true] {
                let want = reference_round(value, scale, away);
                let got = if away {
                    Codec9Runtime::<TiesAway>::new(scale)
                        .unwrap()
                        .encode_touched_checked(value)
                } else {
                    Codec9Runtime::<TiesEven>::new(scale)
                        .unwrap()
                        .encode_touched_checked(value)
                };
                let got = match got.unwrap() {
                    Quantized9::Lane(l) => i128::from(l.value().unwrap()),
                    Quantized9::Wide(w) => i128::from(w),
                };
                assert_eq!(got, want, "{value:e} / {scale:e} away={away}");
                let old = if away {
                    (value / scale).round()
                } else {
                    (value / scale).round_ties_even()
                };
                f32_wrong += usize::from(old as i128 != want);
            }
            // The reference saw an exact half when (2k+1) * scale is exact in f32.
            exact_ties += usize::from(f64::from(value) == (k as f64 + 0.5) * f64::from(scale));
        }
        assert!(cases > 190_000, "{cases}");
        assert!(exact_ties > 0, "the corpus holds exact ties too: {exact_ties}");
        assert!(f32_wrong > 0, "can-fire: the old f32 quotient disagrees somewhere ({f32_wrong})");
    }

    #[test]
    fn decode_and_reencode_touched_values_preserve_the_entire_numeric_domain() {
        for code in 1..512u16 {
            let lane = EpiLane9::from_codeword(code).unwrap();
            assert_eq!(Even::encode_touched(Even::decode(lane)).unwrap(), lane);
        }
    }
}
