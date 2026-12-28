//! Compile-time-configured 9-bit floating-point family (FPU9) inspired by IEEE P3109.
//!
//! This module is a numerical contract only. It is separate from `codec9`, which
//! is a calibrated linear signed-magnitude codec with epistemic presence, and from
//! any SIMD or NPU execution backend.
//!
//! # Example
//!
//! ```
//! use ndarray::hpc::fpu9::{bridge_from_codec9, K9P4, K9P9, Saturation};
//!
//! let one = K9P4::from_f32(1.0, Saturation::Finite);
//! assert_eq!(one.bits(), 0x80);
//! // Codec9 code 0x080 at scale 1/128 is negative -1.0 (P=0, M=128), and TOUCHED.
//! let b = bridge_from_codec9(0x080).unwrap();
//! assert!(b.present()); // touchedness is true even though Codec9's P bit is 0
//! assert_eq!(b.value().to_f32(), -1.0);
//! assert!(K9P9::from_bits(0x100).unwrap().is_nan());
//! ```
//!
//! # Pinned sources and scope labels
//!
//! - IEEE P3109 draft D1 (July 2026), sections 3.1, 4.7.2–4.7.6 and A.5, read from
//!   the mirror in `JeffreySarnoff/SmallFloats.jl` at commit
//!   `7f864f08dbe8a31de60d0b4e9a1d826871186bd2` (`docs/other/IEEE_D1.md`).
//! - FLoPS Lean formalization, `rutgers-apl/FLoPS` at commit
//!   `95081ac643663da507115abe23ebd5701433587f` (`Flops/P3109/Defs.lean`).
//! - Graphcore reference decoder/rounder `graphcore-research/gfloat` at commit
//!   `ee3b1aa3643c88d8d712df235ee6371122d0dd73` (`formats.py`, `decode.py`,
//!   `round.py`). Reference implementation behavior is tested separately from
//!   the D1 rules below.
//!
//! Per P3109 D1 section 3.1, signed formats require `0 < P < K` and unsigned
//! formats require `0 < P <= K`. This type is signed (`K = 9`), so `P = 1..=8`
//! are P3109 parameter tuples. [`K9P9`] (`P = 9`, exponent field width 0) is an
//! **FPU9 extension**, not a standard signed P3109 format and not Microsoft's
//! proprietary FP9. Its convention is exponent bias `B = 0` and a single uniform
//! step `2^-7 = 1/128`: codes `0x001..=0x0ff` decode to `m / 128`, `0x000` to
//! `+0`, `0x100` to NaN, and `0x101..=0x1ff` to `-m / 128`. Numerically this
//! finite datum grid coincides with [`K9P8`] at the same code points; the format
//! contracts (zero versus one exponent bits) differ. The `B = 0` convention also
//! matches `gfloat`'s `floor(2^(K-P-1))` decoder if fed `(k=9, p=9)`.
//!
//! Like P3109, FPU9 has one zero (`0x000`), no negative zero, and one NaN code
//! (`0x100`). The Extended domain places `+inf` at `0x0ff` and `-inf` at `0x1ff`;
//! the Finite domain keeps those as finite values and maps non-finite or
//! overflowing results according to the explicit saturation policy.

use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
/// Cross-precision conversions, numerical comparison, and arithmetic kernels.
///
/// Submodules extend [`Fpu9`] without touching Codec9 or the core format engine.
///
/// # Example
///
/// ```
/// use ndarray::hpc::fpu9::{ops::convert::convert, K9P4, K9P9, Saturation};
///
/// let wide: K9P4 = K9P4::from_f32(-1.5, Saturation::Finite);
/// let narrow: K9P9 = convert(wide, Saturation::Finite);
/// assert_eq!(narrow.to_f64(), -1.5);
/// ```
pub mod ops;

pub use super::codec8::{TiesAway, TiesEven};
use super::codec9::EpiLane9;

/// Rounding algorithms supported by the FPU9 projection specification.
///
/// Variants follow P3109 D1 section 4.7.4. Stochastic rounding is intentionally
/// omitted until a reproducible random-bit source contract is specified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_ne!(RoundMode::TowardZero, RoundMode::NearestTiesToEven);
/// ```
pub enum RoundMode {
    /// Toward zero (`TowardZero`).
    TowardZero,
    /// Toward positive infinity (`TowardPositive`).
    TowardPositive,
    /// Toward negative infinity (`TowardNegative`).
    TowardNegative,
    /// Nearest, ties to even (`NearestTiesToEven`).
    NearestTiesToEven,
    /// Nearest, ties away from zero (`NearestTiesToAway`).
    NearestTiesToAway,
    /// Round to odd (`ToOdd`), using D1's `P = 1` `CodeIsEven` rule.
    ToOdd,
}

/// Compile-time rounding marker for [`Fpu9`].
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(TiesEven::MODE, RoundMode::NearestTiesToEven);
/// ```
pub trait Round {
    /// The rounding mode selected at monomorphization.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::fpu9::{Round, RoundMode, TiesEven};
    /// assert_eq!(TiesEven::MODE, RoundMode::NearestTiesToEven);
    /// ```
    const MODE: RoundMode;
}

impl Round for TiesEven {
    const MODE: RoundMode = RoundMode::NearestTiesToEven;
}
impl Round for TiesAway {
    const MODE: RoundMode = RoundMode::NearestTiesToAway;
}

/// Marker for `TowardZero`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(TowardZero::MODE, RoundMode::TowardZero);
/// ```
pub struct TowardZero;
/// Marker for `TowardPositive`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(TowardPositive::MODE, RoundMode::TowardPositive);
/// ```
pub struct TowardPositive;
/// Marker for `TowardNegative`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(TowardNegative::MODE, RoundMode::TowardNegative);
/// ```
pub struct TowardNegative;
/// Marker for `ToOdd`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(ToOdd::MODE, RoundMode::ToOdd);
/// ```
pub struct ToOdd;

impl Round for TowardZero {
    const MODE: RoundMode = RoundMode::TowardZero;
}
impl Round for TowardPositive {
    const MODE: RoundMode = RoundMode::TowardPositive;
}
impl Round for TowardNegative {
    const MODE: RoundMode = RoundMode::TowardNegative;
}
impl Round for ToOdd {
    const MODE: RoundMode = RoundMode::ToOdd;
}

/// Saturation half of the P3109 projection specification `rho`.
///
/// Rounding to precision always runs before saturation (D1 section 4.7.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_ne!(Saturation::None, Saturation::Finite);
/// assert_ne!(Saturation::Finite, Saturation::Propagate);
/// ```
pub enum Saturation {
    /// `SatNone`: overflow follows the rounding direction, then infinity in an
    /// Extended domain or NaN in a Finite domain.
    None,
    /// `SatFinite`: clamp rounded results and infinities to the finite bounds.
    Finite,
    /// `SatPropagate`: preserve infinities when the domain is Extended, and
    /// clamp finite overflow (and infinities in a Finite domain) to finite bounds.
    Propagate,
}

/// Compile-time domain marker for [`Fpu9`].
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert!(Extended::EXTENDED);
/// assert!(!Finite::EXTENDED);
/// ```
pub trait Domain {
    /// Whether infinities are part of the datum set.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::fpu9::{Domain, Extended, Finite};
    /// assert!(Extended::EXTENDED);
    /// assert!(!Finite::EXTENDED);
    /// ```
    const EXTENDED: bool;
}

/// Finite-only domain (no infinity code points).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// let _: Finite = Default::default();
/// assert!(!Finite::EXTENDED);
/// ```
pub struct Finite;
/// Extended domain (`+inf` and `-inf` code points present).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// let _: Extended = Default::default();
/// assert!(Extended::EXTENDED);
/// ```
pub struct Extended;

impl Domain for Finite {
    const EXTENDED: bool = false;
}
impl Domain for Extended {
    const EXTENDED: bool = true;
}

/// Floating-point datum classification, mirroring P3109 group-M classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(K9P9::from_bits(0x100).unwrap().class(), Fpu9Class::Nan);
/// ```
pub enum Fpu9Class {
    /// The unique positive zero code `0x000`.
    Zero,
    /// Nonzero datum with raw exponent field `E_biased = 0`.
    ///
    /// For the `P = 9` extension `E_biased` is always zero, so all nonzero finite
    /// values classify here (their encoding is one uniform `1/128` grid).
    Subnormal,
    /// Datum with a nonzero raw exponent field.
    Normal,
    /// Positive or negative infinity (Extended domain only).
    Infinite,
    /// The unique NaN code `0x100`.
    Nan,
}

/// A 9-bit floating-point codeword with compile-time precision, domain and rounding.
///
/// `P` is precision including the implicit leading significand bit:
/// `FRACTION_BITS = P - 1` and `EXPONENT_BITS = 9 - P`. Valid range is `1..=9`;
/// `P = 9` is the documented FPU9 extension. The stored Rust value keeps the code
/// in a `u16`; packed carriers store `value.bits()` (`0..=511`) and restore them
/// with [`Self::from_bits`].
///
/// ```
/// use ndarray::hpc::fpu9::{K9P4, K9P9, Saturation};
///
/// let x = K9P4::from_f32(1.0, Saturation::Finite);
/// assert_eq!(x.bits(), 0x80); // signed P3109: 1.0 at 2^(K-2) = 128
/// assert_eq!(x.to_f32(), 1.0);
/// assert_eq!(K9P9::from_bits(0x100).unwrap().to_f32().is_nan(), true);
/// assert!(K9P9::from_bits(0x200).is_none());
/// ```
///
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// let _ = Fpu9::<0>::from_bits(0);
/// ```
///
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// let _ = Fpu9::<10>::from_bits(0);
/// ```
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// let _ = Fpu9::<0>::from_bits_masked(0);
/// ```
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// let _ = Fpu9::<10>::from_bits_masked(0);
/// ```
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// assert!(Fpu9::<0>::ZERO.is_zero());
/// ```
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// assert!(Fpu9::<10>::ZERO.is_zero());
/// ```
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// let _ = Fpu9::<10>::default();
/// ```
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// let _ = Fpu9::<0>::default();
/// ```
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// let _ = Fpu9::<0>::max_finite_value();
/// ```
/// ```compile_fail
/// use ndarray::hpc::fpu9::Fpu9;
/// let _ = Fpu9::<10>::max_finite_value();
/// ```
pub struct Fpu9<const P: u8, D: Domain = Finite, R: Round = TiesEven> {
    code: u16,
    _params: PhantomData<(D, R)>,
}

/// Precision-1 signed 9-bit format (`1` sign, `8` exponent, `0` explicit fraction).
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(K9P1::from_f32(1.0, Saturation::Finite).bits(), 128);
/// ```
pub type K9P1 = Fpu9<1>;
/// Precision-3 signed 9-bit format (`1` sign, `6` exponent, `2` fraction).
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(K9P3::from_f32(1.0, Saturation::Finite).bits(), 128);
/// ```
pub type K9P3 = Fpu9<3>;
/// Precision-4 signed 9-bit format (`1` sign, `5` exponent, `3` fraction).
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(K9P4::from_f32(1.0, Saturation::Finite).bits(), 128);
/// ```
pub type K9P4 = Fpu9<4>;
/// Precision-5 signed 9-bit format (`1` sign, `4` exponent, `4` fraction).
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(K9P5::from_f32(1.0, Saturation::Finite).bits(), 128);
/// ```
pub type K9P5 = Fpu9<5>;
/// Precision-7 signed 9-bit format (`1` sign, `2` exponent, `6` fraction).
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(K9P7::from_f32(1.0, Saturation::Finite).bits(), 128);
/// ```
pub type K9P7 = Fpu9<7>;
/// Precision-8 signed 9-bit format (`1` sign, `1` exponent, `7` fraction).
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(K9P8::from_f32(1.0, Saturation::Finite).bits(), 128);
/// ```
pub type K9P8 = Fpu9<8>;
/// Precision-9 signed 9-bit **FPU9 extension** (`1` sign, `0` exponent, `8` fraction).
/// ```
/// use ndarray::hpc::fpu9::*;
/// assert_eq!(K9P9::from_f32(1.0, Saturation::Finite).bits(), 128);
/// ```
pub type K9P9 = Fpu9<9>;

impl<const P: u8, D: Domain, R: Round> Copy for Fpu9<P, D, R> {}
impl<const P: u8, D: Domain, R: Round> Clone for Fpu9<P, D, R> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<const P: u8, D: Domain, R: Round> fmt::Debug for Fpu9<P, D, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fpu9")
            .field("p", &P)
            .field("bits", &format_args!("{:#05x}", self.code))
            .field("value", &self.to_f64())
            .finish()
    }
}
impl<const P: u8, D: Domain, R: Round> PartialEq for Fpu9<P, D, R> {
    fn eq(&self, other: &Self) -> bool {
        self.code == other.code
    }
}
impl<const P: u8, D: Domain, R: Round> Eq for Fpu9<P, D, R> {}
impl<const P: u8, D: Domain, R: Round> Default for Fpu9<P, D, R> {
    fn default() -> Self {
        Self::ZERO
    }
}
impl<const P: u8, D: Domain, R: Round> From<Fpu9<P, D, R>> for f64 {
    fn from(value: Fpu9<P, D, R>) -> f64 {
        value.to_f64()
    }
}
impl<const P: u8, D: Domain, R: Round> From<Fpu9<P, D, R>> for f32 {
    fn from(value: Fpu9<P, D, R>) -> f32 {
        value.to_f32()
    }
}

impl<const P: u8, D: Domain, R: Round> Fpu9<P, D, R> {
    /// Bit width of the format.
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P4::WIDTH, 9);
    /// ```
    pub const WIDTH: u8 = 9;
    /// Sign field width.
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P4::SIGN_BITS, 1);
    /// ```
    pub const SIGN_BITS: u8 = 1;
    /// Trailing significand (explicit fraction) field width `P - 1`.
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P4::FRACTION_BITS, 3);
    /// ```
    pub const FRACTION_BITS: u8 = P - 1;
    /// Exponent field width `9 - P`.
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P4::EXPONENT_BITS, 5);
    /// ```
    pub const EXPONENT_BITS: u8 = 9 - P;
    /// Precision `P`.
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P4::PRECISION, 4);
    /// ```
    pub const PRECISION: u8 = P;
    /// Exponent bias `2^(8-P)` for standard signed `P = 1..=8`, and `0` for `P = 9`.
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!((K9P4::BIAS, K9P9::BIAS), (16, 0));
    /// ```
    pub const BIAS: i32 = if P < 9 { 1i32 << (8 - P) } else { 0 };
    /// Canonical NaN code point.
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_bits(K9P9::NAN_CODE).unwrap().to_f64().is_nan(), true);
    /// ```
    pub const NAN_CODE: u16 = 0x100;
    /// Positive zero code point.
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_bits(K9P9::ZERO_CODE).unwrap().bits(), 0);
    /// ```
    pub const ZERO_CODE: u16 = 0x000;
    /// Positive infinity code point (valid in `D = Extended`).
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// let t = Fpu9::<4, Extended>::from_bits(Fpu9::<4, Extended>::POS_INF_CODE).unwrap();
    /// assert!(t.is_infinite());
    /// ```
    pub const POS_INF_CODE: u16 = 0x0ff;
    /// Negative infinity code point (valid in `D = Extended`).
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// let t = Fpu9::<4, Extended>::from_bits(Fpu9::<4, Extended>::NEG_INF_CODE).unwrap();
    /// assert!(t.is_infinite() && t.to_f64().is_sign_negative());
    /// ```
    pub const NEG_INF_CODE: u16 = 0x1ff;
    /// Code point of the largest positive finite datum (`0x0fe` Extended, `0x0ff` Finite).
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(Fpu9::<4, Finite>::MAX_FINITE_CODE, 0x0ff);
    /// assert_eq!(Fpu9::<4, Extended>::MAX_FINITE_CODE, 0x0fe);
    /// ```
    pub const MAX_FINITE_CODE: u16 = if D::EXTENDED { 0x0fe } else { 0x0ff };

    /// The unique `+0` value.
    ///
    /// ```
    /// use ndarray::hpc::fpu9::K9P9;
    /// assert_eq!(K9P9::ZERO.bits(), 0);
    /// ```
    pub const ZERO: Self = Self::validated_zero();

    const fn validated_zero() -> Self {
        const { Self::assert_valid() };
        Self {
            code: 0,
            _params: PhantomData,
        }
    }

    #[inline(always)]
    const fn assert_valid() {
        assert!(P >= 1 && P <= 9, "Fpu9 precision P must be in 1..=9");
    }

    /// Constructs a value from a 9-bit code point, refusing `code > 511`.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_bits(0x180).unwrap().bits(), 0x180);
    /// assert!(K9P9::from_bits(0x200).is_none());
    /// ```
    pub fn from_bits(code: u16) -> Option<Self> {
        const { Self::assert_valid() };
        (code <= 0x1ff).then(|| Self {
            code,
            _params: PhantomData,
        })
    }

    /// Constructs from the low 9 bits by masking; the caller's packed carrier
    /// contract is responsible for not treating high bits as additional codes.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_bits_masked(0x380).bits(), 0x180);
    /// ```
    pub const fn from_bits_masked(code: u16) -> Self {
        const { Self::assert_valid() };
        Self {
            code: code & 0x1ff,
            _params: PhantomData,
        }
    }

    /// Returns the 9-bit code point (`0..=511`).
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_bits(0x0ff).unwrap().bits(), 0x0ff);
    /// ```
    pub const fn bits(self) -> u16 {
        self.code
    }

    /// Decodes to `f64` exactly. NaN is canonical positive quiet NaN.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_bits(0x100 ^ 0x80).unwrap().to_f64(), -1.0);
    /// ```
    pub fn to_f64(self) -> f64 {
        const { Self::assert_valid() };
        if self.is_nan() {
            return f64::from_bits(0x7ff8_0000_0000_0000);
        }
        if self.is_infinite() {
            return if self.is_sign_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        let mag = Self::decode_magnitude_of(self.code & 0xff);
        if self.is_sign_negative() {
            -mag
        } else {
            mag
        }
    }

    /// Decodes to `f32` exactly (all FPU9 magnitudes fit `f32` precision and range).
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P4::from_bits(0x80).unwrap().to_f32(), 1.0);
    /// ```
    pub fn to_f32(self) -> f32 {
        self.to_f64() as f32
    }

    /// Classifies the datum using its code fields.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P4::from_bits(1).unwrap().class(), Fpu9Class::Subnormal);
    /// ```
    pub fn class(self) -> Fpu9Class {
        const { Self::assert_valid() };
        if self.is_nan() {
            Fpu9Class::Nan
        } else if self.is_infinite() {
            Fpu9Class::Infinite
        } else {
            let eb = (self.code & 0xff) >> Self::FRACTION_BITS;
            if eb == 0 {
                if self.code & 0xff == 0 {
                    Fpu9Class::Zero
                } else {
                    Fpu9Class::Subnormal
                }
            } else {
                Fpu9Class::Normal
            }
        }
    }

    /// Whether the code is the canonical NaN (`0x100`).
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert!(K9P9::from_bits(0x100).unwrap().is_nan());
    /// assert!(!K9P9::ZERO.is_nan());
    /// ```
    pub const fn is_nan(self) -> bool {
        self.code == Self::NAN_CODE
    }

    /// Whether the code is `+inf` or `-inf` (never true in the Finite domain).
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert!(Fpu9::<4, Extended>::from_bits(0x0ff).unwrap().is_infinite());
    /// ```
    pub const fn is_infinite(self) -> bool {
        D::EXTENDED && (self.code == Self::POS_INF_CODE || self.code == Self::NEG_INF_CODE)
    }

    /// Whether the code encodes a finite datum (false for NaN and infinities).
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert!(K9P4::ZERO.is_finite());
    /// assert!(!K9P4::from_bits(0x100).unwrap().is_finite());
    /// ```
    pub const fn is_finite(self) -> bool {
        !self.is_nan() && !self.is_infinite()
    }

    /// Whether the code is the unique `+0`.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert!(K9P9::ZERO.is_zero());
    /// ```
    pub const fn is_zero(self) -> bool {
        self.code == 0
    }

    /// Whether the raw sign bit is set. The NaN code `0x100` also has its raw
    /// sign bit set; use [`Self::is_nan`] to distinguish it from negatives.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert!(K9P9::from_bits(0x180).unwrap().is_sign_negative());
    /// ```
    pub const fn is_sign_negative(self) -> bool {
        self.code & 0x100 != 0
    }

    /// Returns the value with its numeric sign removed, keeping NaN as NaN.
    ///
    /// Because FPU9's sole NaN code is `0x100`, clearing the sign bit alone would
    /// turn NaN into `+0`; that trap is handled explicitly.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_bits(0x180).unwrap().abs().bits(), 0x80);
    /// ```
    pub const fn abs(self) -> Self {
        if self.is_nan() {
            self
        } else {
            Self {
                code: self.code & 0xff,
                _params: PhantomData,
            }
        }
    }

    /// Negates a value under P3109 single-NaN / single-zero semantics.
    ///
    /// This is deliberately NOT `bits ^ 0x100`: XOR alone would turn `+0`
    /// (`0x000`) into NaN (`0x100`) and NaN back into `+0`.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_bits(0x080).unwrap().neg().bits(), 0x180);
    /// assert_eq!(K9P9::ZERO.neg().bits(), 0);
    /// ```
    pub const fn neg(self) -> Self {
        if self.is_nan() || self.is_zero() {
            self
        } else {
            Self {
                code: self.code ^ 0x100,
                _params: PhantomData,
            }
        }
    }

    /// Projects an `f64` into this format using `R` and explicit `sat`.
    ///
    /// NaN maps to `0x100`. Every finite result that rounds to zero maps to
    /// `0x000` (never `0x100`). Rounding precedes saturation (D1 sections
    /// 4.7.3–4.7.6). The input is decomposed into an exact integer times a power
    /// of two, so ties and half-minimum-subnormal cases do not depend on an
    /// intermediate floating-point rounding.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::from_f64(-0.5, Saturation::Finite).bits(), 0x140);
    /// ```
    pub fn from_f64(value: f64, sat: Saturation) -> Self {
        const { Self::assert_valid() };
        let bits = value.to_bits();
        let negative = bits >> 63 != 0;
        let exp_field = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let code = if exp_field == 0x7ff {
            if frac != 0 {
                Self::NAN_CODE
            } else {
                Self::project_infinity(negative, sat)
            }
        } else if exp_field == 0 && frac == 0 {
            0
        } else {
            let (mant, e2) = if exp_field == 0 {
                (frac, -1074i32)
            } else {
                (frac | (1u64 << 52), exp_field - 1075)
            };
            Self::project_finite(negative, mant, e2, sat)
        };
        Self {
            code,
            _params: PhantomData,
        }
    }

    /// Projects an `f32` into this format exactly as `from_f64(f64::from(value))`.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P4::from_f32(1.0, Saturation::Finite).bits(), 0x80);
    /// ```
    pub fn from_f32(value: f32, sat: Saturation) -> Self {
        Self::from_f64(f64::from(value), sat)
    }

    /// Largest finite value `M_hi`.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// assert_eq!(K9P9::max_finite_value(), 255.0 / 128.0);
    /// ```
    pub fn max_finite_value() -> f64 {
        const { Self::assert_valid() };
        Self::decode_magnitude_of(Self::MAX_FINITE_CODE & 0xff)
    }

    #[inline(always)]
    fn decode_magnitude_of(m: u16) -> f64 {
        let t = (P - 1) as i32;
        let eb = m >> (P - 1);
        let frac = m & ((1u16 << (P - 1)) - 1);
        let (sig, exp2) = if eb == 0 {
            (u64::from(frac), 2 - i32::from(P) - Self::BIAS)
        } else {
            ((1u64 << t) | u64::from(frac), i32::from(eb) - Self::BIAS - t)
        };
        (sig as f64) * 2f64.powi(exp2)
    }

    #[inline]
    fn finite_code_with_sign(mag_code: u16, negative: bool) -> u16 {
        (mag_code & 0xff) | if negative && mag_code != 0 { 0x100 } else { 0 }
    }

    #[inline]
    fn overflow_code(negative: bool, rounded_finite: bool, sat: Saturation) -> u16 {
        let max_code = Self::finite_code_with_sign(Self::MAX_FINITE_CODE, negative);
        match sat {
            Saturation::Finite => max_code,
            Saturation::Propagate => {
                if rounded_finite || !D::EXTENDED {
                    max_code
                } else if negative {
                    Self::NEG_INF_CODE
                } else {
                    Self::POS_INF_CODE
                }
            }
            Saturation::None => {
                let clamps = match (negative, R::MODE) {
                    (false, RoundMode::TowardZero | RoundMode::TowardNegative) => true,
                    (true, RoundMode::TowardZero | RoundMode::TowardPositive) => true,
                    _ => false,
                };
                if rounded_finite && clamps {
                    max_code
                } else if D::EXTENDED {
                    if negative {
                        Self::NEG_INF_CODE
                    } else {
                        Self::POS_INF_CODE
                    }
                } else {
                    Self::NAN_CODE
                }
            }
        }
    }

    #[inline]
    fn project_infinity(negative: bool, sat: Saturation) -> u16 {
        Self::overflow_code(negative, false, sat)
    }

    fn project_finite(negative: bool, mant: u64, e2: i32, sat: Saturation) -> u16 {
        let p = i32::from(P);
        let floor_log2 = (63 - mant.leading_zeros() as i32) + e2;
        let e_min = 1 - Self::BIAS;
        let q_exp = floor_log2.max(e_min) - p + 1;
        let shift = e2 - q_exp;

        // S_tilde = mant * 2^shift; round its magnitude to an integer S per R.
        let (q, relation, nonzero) = if shift >= 0 {
            if shift > 60 {
                return Self::overflow_code(negative, true, sat);
            }
            let Some(scaled) = (mant as u128).checked_shl(shift as u32) else {
                return Self::overflow_code(negative, true, sat);
            };
            (scaled, Ordering::Less, false)
        } else {
            let k = (-shift) as u32;
            if k < 128 {
                let d = 1u128 << k;
                let n = mant as u128;
                let r = n % d;
                (n / d, r.cmp(&(d - r)), r != 0)
            } else {
                // n < 2^53 and d >= 2^128, so 0 < S_tilde < 1/2 for sure.
                (0u128, Ordering::Less, true)
            }
        };

        let code_is_even = if P > 1 {
            q & 1 == 0
        } else {
            q == 0 || (q_exp + Self::BIAS) & 1 == 0
        };
        let away = match R::MODE {
            RoundMode::TowardZero => false,
            RoundMode::TowardPositive => !negative && nonzero,
            RoundMode::TowardNegative => negative && nonzero,
            RoundMode::NearestTiesToAway => relation != Ordering::Less,
            RoundMode::NearestTiesToEven => {
                relation == Ordering::Greater || (relation == Ordering::Equal && !code_is_even)
            }
            RoundMode::ToOdd => nonzero && code_is_even,
        };
        let s = q + u128::from(away);
        if s >= (1u128 << 40) {
            return Self::overflow_code(negative, true, sat);
        }
        let z = (s as f64) * 2f64.powi(q_exp);
        if z > Self::max_finite_value() {
            Self::overflow_code(negative, true, sat)
        } else {
            let mag_code = Self::encode_finite_magnitude(z);
            Self::finite_code_with_sign(mag_code, negative)
        }
    }

    #[inline]
    fn encode_finite_magnitude(z: f64) -> u16 {
        if z == 0.0 {
            return 0;
        }
        let exp_field = ((z.to_bits() >> 52) & 0x7ff) as i32;
        let e = (exp_field - 1023).max(1 - Self::BIAS);
        let eb = e + Self::BIAS;
        // z is already a datum, so this product is an exact small integer.
        let s = (z * 2f64.powi(-e) * 2f64.powi(i32::from(P) - 1)) as u16;
        let t = s & ((1u16 << (P - 1)) - 1);
        if u32::from(s) < (1u32 << (P - 1)) {
            t
        } else {
            t + ((eb as u16) << (P - 1))
        }
    }
}

/// Codec9 calibration scale at which each unit is `1/128`, matching `Fpu9<9>` `m/128`.
/// ```
/// use ndarray::hpc::fpu9::*;
/// use ndarray::hpc::codec9::Codec9Runtime;
/// use ndarray::hpc::codec8::TiesEven as C9TiesEven;
/// let c = Codec9Runtime::<C9TiesEven>::new(CODEC9_K9P9_SCALE).unwrap();
/// assert_eq!(c.scale(), 0.0078125);
/// ```
pub const CODEC9_K9P9_SCALE: f32 = 1.0 / 128.0;

/// A Codec9 bridge result carrying numerical code and epistemic presence separately.
///
/// `present` is part of the contract, not an optimization hint: FPU9's NaN code
/// cannot by itself distinguish a Codec9 never-touched lane from a touched NaN
/// that some other producer placed into an FPU9 population.
#[derive(Clone, Copy, Debug, PartialEq)]
/// ```
/// use ndarray::hpc::fpu9::*;
/// let b = bridge_from_codec9(0x100).unwrap(); // Codec9 touched +0
/// assert!(b.present() && b.value().is_zero());
/// ```
pub struct K9P9BridgeLane {
    value: K9P9,
    present: bool,
}

impl K9P9BridgeLane {
    /// Numerical FPU9 code (`Codec9 code ^ 0x100`).
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// let b = bridge_from_codec9(0x080).unwrap(); // negative -1.0 at scale 1/128
    /// assert_eq!(b.value().bits(), 0x180);
    /// ```
    pub const fn value(self) -> K9P9 {
        self.value
    }

    /// Epistemic presence plane (`false` iff the source was Codec9 never-touched).
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// use ndarray::hpc::codec9::EpiLane9;
    /// let lane = EpiLane9::from_codeword(0x080).unwrap(); // P=0, M=128
    /// assert!(!lane.presence()); // Codec9 P bit is polarity: 0 for negative
    /// let b = bridge_from_codec9(0x080).unwrap();
    /// assert!(b.present()); // touchedness is true for this negative lane
    /// ```
    pub const fn present(self) -> bool {
        self.present
    }

    /// Decomposes into `(Fpu9 value, presence bit)`.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::*;
    /// let (v, present) = bridge_from_codec9(0x080).unwrap().into_parts();
    /// assert!(present);
    /// assert_eq!(v.to_f32(), -1.0);
    /// ```
    pub const fn into_parts(self) -> (K9P9, bool) {
        (self.value, self.present)
    }
}

/// Bridges a validated Codec9 codeword into the `K9P9` (`m/128`) numeric view
/// while keeping epistemic presence in a separate plane.
///
/// The numerical map is `code ^ 0x100`: Codec9 `0x000` (never touched) maps to
/// FPU9 `0x100` (NaN) with `present = false`, and Codec9 `0x100` (touched `+0`)
/// maps to FPU9 `0x000` with `present = true`. Returns `None` only when
/// `code > 511`.
#[must_use]
/// ```
/// use ndarray::hpc::fpu9::*;
/// // Codec9 -128 (code 0x080, scale 1/128) decodes to -1.0 and is touched.
/// let b = bridge_from_codec9(0x080).unwrap();
/// assert!(b.present() && b.value().to_f32() == -1.0);
/// assert_eq!(bridge_from_codec9(0x000).unwrap().present(), false); // only never touched
/// ```
pub fn bridge_from_codec9(code: u16) -> Option<K9P9BridgeLane> {
    let lane = EpiLane9::from_codeword(code)?;
    let present = !lane.never_touched();
    Some(K9P9BridgeLane {
        value: K9P9::from_bits(code ^ 0x100)?,
        present,
    })
}

/// Converts a `K9P9` numeric value plus an external presence plane back to Codec9.
///
/// Explicit refusals (returning `None`, never silently inventing a population):
/// - `present = false` with any code other than FPU9 NaN (`0x100`), because
///   dropping a numeric value would falsify presence;
/// - `present = true` with FPU9 NaN, because a present numeric lane must not
///   silently become Codec9's never-touched sentinel. If a consumer wants to
///   treat NaN as missing, it must do so in its own explicit policy layer.
#[must_use]
/// ```
/// use ndarray::hpc::fpu9::*;
/// let neg = K9P9::from_bits(0x180).unwrap(); // Fpu9 -1.0 -> Codec9 0x080 (-1.0)
/// assert_eq!(bridge_to_codec9(neg, true).unwrap().codeword(), 0x080);
/// assert!(bridge_to_codec9(K9P9::from_bits(0x100).unwrap(), true).is_none());
/// ```
pub fn bridge_to_codec9(value: K9P9, present: bool) -> Option<EpiLane9> {
    if present {
        if value.is_nan() {
            return None;
        }
        EpiLane9::from_codeword(value.bits() ^ 0x100)
    } else if value.bits() == K9P9::NAN_CODE {
        Some(EpiLane9::NEVER_TOUCHED)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hpc::codec8::TiesEven as Codec9Rounding;
    use crate::hpc::codec9::Codec9Runtime;

    fn fnv1a_format<const P: u8, D: Domain>() -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for code in 0..=511u16 {
            let v = Fpu9::<P, D>::from_bits(code).unwrap().to_f64();
            let bits = if v.is_nan() {
                0x7ff8_0000_0000_0000u64
            } else {
                v.to_bits()
            };
            for shift in (0..64).step_by(8) {
                h ^= (bits >> shift) & 0xff;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        h
    }

    #[test]
    fn derived_constants_and_named_aliases_match_the_brief() {
        assert_eq!((K9P1::FRACTION_BITS, K9P1::EXPONENT_BITS, K9P1::BIAS), (0, 8, 128));
        assert_eq!((Fpu9::<3>::FRACTION_BITS, Fpu9::<3>::EXPONENT_BITS, Fpu9::<3>::BIAS), (2, 6, 32));
        assert_eq!((K9P4::FRACTION_BITS, K9P4::EXPONENT_BITS, K9P4::BIAS), (3, 5, 16));
        assert_eq!((K9P5::FRACTION_BITS, K9P5::EXPONENT_BITS, K9P5::BIAS), (4, 4, 8));
        assert_eq!((K9P7::FRACTION_BITS, K9P7::EXPONENT_BITS, K9P7::BIAS), (6, 2, 2));
        assert_eq!((K9P8::FRACTION_BITS, K9P8::EXPONENT_BITS, K9P8::BIAS), (7, 1, 1));
        assert_eq!((K9P9::FRACTION_BITS, K9P9::EXPONENT_BITS, K9P9::BIAS), (8, 0, 0));
        assert_eq!(Fpu9::<2>::EXPONENT_BITS, 7);
        assert_eq!(Fpu9::<6>::EXPONENT_BITS, 3);
        assert_eq!(Fpu9::<8>::EXPONENT_BITS, 1);
    }

    #[test]
    fn exhaustive_decode_matches_pinned_gfloat_all_18_format_domains() {
        // Generated with Python + graphcore-research/gfloat@ee3b1aa3643c88d8d712df235ee6371122d0dd73
        // (`format_info_p3109(9, p, Signed, domain)` and `decode_float`), hashing the
        // canonical IEEE f64 bytes of all 512 decodes (NaN canonicalized to 0x7ff8...).
        macro_rules! check {
            ($p:literal, $d:ty, $expected:expr) => {
                assert_eq!(fnv1a_format::<$p, $d>(), $expected, "gfloat digest P={} {}", $p, stringify!($d));
            };
        }
        check!(1, Finite, 0x32e1_b31f_2e0a_8a30u64);
        check!(1, Extended, 0x55fd_9690_30c3_6d50u64);
        check!(2, Finite, 0x0fe6_9b9a_a602_c610u64);
        check!(2, Extended, 0xebe7_bf73_c03f_1510u64);
        check!(3, Finite, 0x0cb8_4288_68fc_e0e0u64);
        check!(3, Extended, 0x09a2_d11c_c9e6_c400u64);
        check!(4, Finite, 0x1a6d_a4b2_b319_ae80u64);
        check!(4, Extended, 0x619a_dc3b_9654_e390u64);
        check!(5, Finite, 0x9a86_e179_582c_4630u64);
        check!(5, Extended, 0xaca7_ffd6_2d03_9e8cu64);
        check!(6, Finite, 0x56f7_b374_0047_c8d0u64);
        check!(6, Extended, 0x33f0_f2df_3b68_168cu64);
        check!(7, Finite, 0xf800_0c79_16b3_8e30u64);
        check!(7, Extended, 0xab35_85d3_ca73_280cu64);
        check!(8, Finite, 0xc917_1d98_8058_b730u64);
        check!(8, Extended, 0x024f_1c45_0646_9c50u64);
        check!(9, Finite, 0xc917_1d98_8058_b730u64);
        check!(9, Extended, 0x024f_1c45_0646_9c50u64);
    }

    #[test]
    fn all_512_codes_roundtrip_exactly_and_neg_abs_preserve_specials() {
        fn check_fmt<const P: u8, D: Domain>() {
            for c in 0..=511u16 {
                let x = Fpu9::<P, D>::from_bits(c).unwrap();
                if x.is_nan() {
                    assert_eq!(x.class(), Fpu9Class::Nan);
                    assert!(x.to_f64().is_nan());
                    assert!(x.abs().is_nan());
                    assert!(x.neg().is_nan());
                    for sat in [Saturation::None, Saturation::Finite, Saturation::Propagate] {
                        assert_eq!(Fpu9::<P, D>::from_f64(f64::NAN, sat).bits(), 0x100);
                    }
                } else if x.is_infinite() {
                    assert_eq!(x.class(), Fpu9Class::Infinite);
                    assert!(x.to_f64().is_infinite());
                    assert_eq!(Fpu9::<P, D>::from_f32(x.to_f32(), Saturation::None), x);
                } else {
                    assert!(x.is_finite());
                    assert_eq!(x.to_f64() as f32 as f64, x.to_f64());
                    for sat in [Saturation::None, Saturation::Finite, Saturation::Propagate] {
                        assert_eq!(Fpu9::<P, D>::from_f32(x.to_f32(), sat), x, "roundtrip c={c}");
                        assert_eq!(Fpu9::<P, D>::from_f64(x.to_f64(), sat), x);
                    }
                    assert_eq!(x.neg().neg(), x);
                    if !x.is_zero() {
                        assert_eq!(x.neg().bits(), c ^ 0x100);
                    }
                }
            }
            assert!(Fpu9::<P, D>::from_bits(512).is_none());
            assert!(Fpu9::<P, D>::from_bits(u16::MAX).is_none());
        }
        macro_rules! all {
            ($($p:literal),*) => {$(
                check_fmt::<$p, Finite>();
                check_fmt::<$p, Extended>();
            )*};
        }
        all!(1, 2, 3, 4, 5, 6, 7, 8, 9);
        assert_eq!(K9P9::ZERO.neg().bits(), 0);
        // Negative control for the naive negation XOR: XOR turns +0 into NaN.
        assert_eq!(K9P9::ZERO.bits() ^ 0x100, K9P9::NAN_CODE);
    }

    fn next_up(x: f64) -> f64 {
        if x == 0.0 {
            f64::from_bits(1)
        } else {
            f64::from_bits(x.to_bits() + 1)
        }
    }

    fn next_down(x: f64) -> f64 {
        f64::from_bits(x.to_bits() - 1)
    }

    fn raw_magnitude_of<const P: u8>(bias: i32, m: u16) -> f64 {
        let t = (P - 1) as i32;
        let eb = m >> (P - 1);
        let frac = m & ((1u16 << (P - 1)) - 1);
        let (sig, exp2) = if eb == 0 {
            (u64::from(frac), 2 - i32::from(P) - bias)
        } else {
            ((1u64 << t) | u64::from(frac), i32::from(eb) - bias - t)
        };
        (sig as f64) * 2f64.powi(exp2)
    }

    struct BracketOracle {
        candidates: Vec<(f64, Option<u16>)>, // sorted precision-grid values; None = reserved/outside finite code
        max_code: u16,
        extended: bool,
        bias: i32,
        precision: u8,
    }

    impl BracketOracle {
        fn sig_is_even(&self, v: f64) -> bool {
            if v == 0.0 {
                return true;
            }
            let a = v.abs();
            let e_floor = (a.to_bits() >> 52 & 0x7ff) as i32 - 1023;
            let e = e_floor.max(1 - self.bias);
            if self.precision == 1 {
                (e + self.bias) & 1 == 0
            } else {
                let s = (a * 2f64.powi(i32::from(self.precision) - 1 - e)) as u64;
                s & 1 == 0
            }
        }

        fn saturate_overflow(&self, negative: bool, rounded_finite: bool, mode: RoundMode, sat: Saturation) -> u16 {
            let max_c = (self.max_code & 0xff) | if negative { 0x100 } else { 0 };
            match sat {
                Saturation::Finite => max_c,
                Saturation::Propagate => {
                    if rounded_finite || !self.extended {
                        max_c
                    } else if negative {
                        0x1ff
                    } else {
                        0x0ff
                    }
                }
                Saturation::None => {
                    let clamp = matches!(
                        (negative, mode),
                        (false, RoundMode::TowardZero | RoundMode::TowardNegative)
                            | (true, RoundMode::TowardZero | RoundMode::TowardPositive)
                    );
                    if rounded_finite && clamp {
                        max_c
                    } else if self.extended {
                        if negative {
                            0x1ff
                        } else {
                            0x0ff
                        }
                    } else {
                        0x100
                    }
                }
            }
        }

        fn project(&self, x: f64, mode: RoundMode, sat: Saturation) -> u16 {
            if x.is_nan() {
                return 0x100;
            }
            if x.is_infinite() {
                return self.saturate_overflow(x.is_sign_negative(), false, mode, sat);
            }
            if x == 0.0 {
                return 0;
            }
            let candidates = &self.candidates;
            let top = candidates.last().unwrap().0;

            let chosen: (f64, Option<u16>) = if x < -top || x > top {
                return self.saturate_overflow(x.is_sign_negative(), true, mode, sat);
            } else {
                let i = candidates.partition_point(|c| c.0 < x);
                if candidates[i].0 == x {
                    candidates[i]
                } else {
                    let down = candidates[i - 1];
                    let up = candidates[i];
                    match mode {
                        RoundMode::TowardZero => {
                            if x > 0.0 {
                                down
                            } else {
                                up
                            }
                        }
                        RoundMode::TowardPositive => up,
                        RoundMode::TowardNegative => down,
                        RoundMode::NearestTiesToEven | RoundMode::NearestTiesToAway => {
                            let dl = x - down.0;
                            let du = up.0 - x;
                            if dl < du {
                                down
                            } else if du < dl {
                                up
                            } else if mode == RoundMode::NearestTiesToAway {
                                if x > 0.0 {
                                    up
                                } else {
                                    down
                                }
                            } else if self.sig_is_even(down.0) {
                                down
                            } else {
                                up
                            }
                        }
                        RoundMode::ToOdd => {
                            if !self.sig_is_even(down.0) {
                                down
                            } else {
                                up
                            }
                        }
                    }
                }
            };
            match chosen.1 {
                Some(code) => code,
                None => self.saturate_overflow(chosen.0.is_sign_negative(), true, mode, sat),
            }
        }
    }

    fn boundary_corpus(entries: &[(f64, u16)]) -> Vec<f64> {
        let mut out = vec![0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1e300, -1e300, 1e-300, -1e-300];
        let pos: Vec<f64> = entries
            .iter()
            .filter_map(|e| (e.0 > 0.0).then_some(e.0))
            .collect();
        for w in pos.windows(2) {
            let a = w[0];
            let b = w[1];
            let m = (a + b) * 0.5;
            for x in [m, next_up(m), next_down(m)] {
                out.push(x);
                out.push(-x);
            }
        }
        let min_pos = pos[0];
        for scale in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0] {
            let v = min_pos * scale;
            out.push(v);
            out.push(-v);
            out.push(next_up(v));
            out.push(next_down(v));
        }
        for e in -140..=135 {
            let p = 2f64.powi(e);
            for x in [p * 0.5, p, p * 1.5] {
                out.push(x);
                out.push(-x);
            }
        }
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..256 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let exp = 1000 + ((state >> 52) % 76) as u64; // finite f64 exponents around and inside FPU9 range
            let bits = (state & 0x800f_ffff_ffff_ffff) | (exp << 52);
            let v = f64::from_bits(bits);
            if v.is_finite() {
                out.push(v);
            }
        }
        out
    }

    fn run_projection_suite<const P: u8, D: Domain, R: Round>() {
        let mut entries: Vec<(f64, u16)> = (0..=511u16)
            .filter_map(|c| {
                let v = Fpu9::<P, D>::from_bits(c).unwrap();
                v.is_finite().then(|| (v.to_f64(), c))
            })
            .collect();
        entries.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        entries.dedup_by(|a, b| a.0 == b.0);
        // Raw magnitude grid for m = 0..=255 (the un-reserved exponent/fraction
        // values), marking codes that are not finite in this domain as None.
        let mut candidates: Vec<(f64, Option<u16>)> = Vec::new();
        for m in 0..=255u16 {
            let v = raw_magnitude_of::<P>(Fpu9::<P, D>::BIAS, m);
            let pos_c = m;
            let pos_opt = Fpu9::<P, D>::from_bits(pos_c)
                .unwrap()
                .is_finite()
                .then_some(pos_c);
            candidates.push((v, pos_opt));
            if m > 0 {
                let neg_c = m | 0x100;
                let neg_opt = Fpu9::<P, D>::from_bits(neg_c)
                    .unwrap()
                    .is_finite()
                    .then_some(neg_c);
                candidates.push((-v, neg_opt));
            }
        }
        let top_raw = raw_magnitude_of::<P>(Fpu9::<P, D>::BIAS, 255);
        let top_next = 2f64.powi((top_raw.log2() as i32) + 1);
        candidates.push((top_next, None));
        candidates.push((-top_next, None));
        candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let oracle = BracketOracle {
            candidates,
            max_code: Fpu9::<P, D>::MAX_FINITE_CODE,
            extended: D::EXTENDED,
            bias: Fpu9::<P, D>::BIAS,
            precision: P,
        };
        let corpus = boundary_corpus(&entries);
        for &x in &corpus {
            for sat in [Saturation::None, Saturation::Finite, Saturation::Propagate] {
                let got = Fpu9::<P, D, R>::from_f64(x, sat).bits();
                let want = oracle.project(x, R::MODE, sat);
                assert_eq!(got, want, "P={P} ext={} mode={:?} sat={sat:?} x={x:?}", D::EXTENDED, R::MODE);
            }
        }
    }

    #[test]
    fn projection_rounding_and_saturation_match_independent_bracket_oracle() {
        macro_rules! modes {
            ($p:literal, $d:ty) => {
                run_projection_suite::<$p, $d, TiesEven>();
                run_projection_suite::<$p, $d, TiesAway>();
                run_projection_suite::<$p, $d, TowardZero>();
                run_projection_suite::<$p, $d, TowardPositive>();
                run_projection_suite::<$p, $d, TowardNegative>();
                run_projection_suite::<$p, $d, ToOdd>();
            };
        }
        macro_rules! fmts {
            ($($p:literal),*) => {$(
                modes!($p, Finite);
                modes!($p, Extended);
            )*};
        }
        fmts!(1, 2, 3, 4, 5, 6, 7, 8, 9);
    }

    #[test]
    fn explicit_halfway_and_saturation_anchor_cases() {
        // K9P4: bias 16, fraction 3, min subnormal = 2^(2-4-16) = 2^-18.
        let min_sub = 2f64.powi(-18);
        assert_eq!(K9P4::from_bits(1).unwrap().to_f64(), min_sub);
        // Exact half of the smallest subnormal rounds to zero under ties-even (D1 NOTE 2).
        assert_eq!(K9P4::from_f64(min_sub * 0.5, Saturation::None).bits(), 0);
        assert_eq!(K9P4::from_f64(min_sub * 0.5, Saturation::Finite).bits(), 0);
        assert_eq!(K9P4::from_f64(-min_sub * 0.5, Saturation::Finite).bits(), 0); // never 0x100
        assert_eq!(K9P4::from_f64(next_up(min_sub * 0.5), Saturation::None).bits(), 1);
        // Negative zero and values rounded to zero all produce +0, never 0x100.
        assert_eq!(K9P4::from_f64(-0.0, Saturation::Finite).bits(), 0);
        assert_eq!(K9P4::from_f32(-1e-20, Saturation::Finite).bits(), 0);

        // K9P4 Finite max = 61440, next precision binade point = 65536, tie = 63488.
        let max_f = K9P4::max_finite_value();
        assert_eq!(max_f, 61_440.0);
        let overflow_tie = (max_f + 65_536.0) * 0.5;
        assert_eq!(overflow_tie, 63_488.0);
        // D1 NOTE 1: between M_hi and the tie, ties-even projects to M_hi even under SatNone.
        assert_eq!(K9P4::from_f64(next_down(overflow_tie), Saturation::None).bits(), K9P4::MAX_FINITE_CODE);
        // Exact tie: candidate max has odd trailing significand? Verify via oracle already;
        // above-tie under SatNone Finite maps to NaN, SatFinite clamps, Extended gives +inf.
        let above = next_up(overflow_tie);
        let tie_or_inf = K9P4::from_f64(above, Saturation::None);
        assert!(tie_or_inf.is_nan(), "Finite SatNone nearest above tie -> NaN, got {tie_or_inf:?}");
        assert_eq!(K9P4::from_f64(1e30, Saturation::Finite).bits(), K9P4::MAX_FINITE_CODE);
        assert_eq!(Fpu9::<4, Extended>::from_f64(1e30, Saturation::None).bits(), 0x0ff);
        assert_eq!(Fpu9::<4, Extended>::from_f64(f64::INFINITY, Saturation::Propagate).bits(), 0x0ff);
        assert_eq!(
            Fpu9::<4, Extended>::from_f64(f64::INFINITY, Saturation::Finite).bits(),
            Fpu9::<4, Extended>::MAX_FINITE_CODE
        );

        // K9P9 explicit fixed-step anchor cases.
        assert_eq!(K9P9::from_f64(1.0 / 128.0 * 2.5, Saturation::None).bits(), 2);
        assert_eq!(K9P9::from_f64(-1.0, Saturation::None).bits(), 0x180);
        assert_eq!(K9P9::from_f64(255.0 / 128.0, Saturation::None).bits(), 0x0ff);
        assert_eq!(K9P9::from_f64(255.0 / 128.0, Saturation::Finite), K9P9::from_bits(0x0ff).unwrap());
        assert!(K9P9::from_f64(10.0, Saturation::None).is_nan());
        assert_eq!(K9P9::from_f64(10.0, Saturation::Finite).bits(), 0x0ff);
        assert_eq!(Fpu9::<9, Extended>::from_f64(10.0, Saturation::None).bits(), 0x0ff);
        assert_eq!(Fpu9::<9, Extended>::from_f64(10.0, Saturation::None).to_f64(), f64::INFINITY);
    }

    #[test]
    fn k9p9_codec9_bridge_is_exact_on_all_512_codes_and_keeps_presence_separate() {
        let codec = Codec9Runtime::<Codec9Rounding>::new(CODEC9_K9P9_SCALE).unwrap();
        let mut untouched_count = 0;
        let mut identity_mismatches = 0;

        for code in 0..=511u16 {
            let lane = EpiLane9::from_codeword(code).unwrap();
            let bridged = bridge_from_codec9(code).unwrap();
            let (fval, present) = bridged.into_parts();
            assert_eq!(present, !lane.never_touched());
            if lane.never_touched() {
                untouched_count += 1;
                assert_eq!(code, 0);
                assert_eq!(fval.bits(), 0x100);
                assert!(fval.is_nan());
                assert!(codec.decode(lane).is_nan());
            } else {
                let expected = codec.decode(lane);
                assert_eq!(fval.to_f32().to_bits(), expected.to_bits(), "numeric mismatch code={code:#x}");
                assert!(fval.is_finite());
            }
            assert_eq!(bridge_to_codec9(fval, present), Some(lane), "roundtrip {code:#x}");

            // Negative control: skipping the polarity/presence XOR matches nothing.
            let naive = K9P9::from_bits(code).unwrap();
            let c_val = codec.decode(lane);
            let same = (c_val.is_nan() && naive.is_nan()) || c_val.to_bits() == naive.to_f32().to_bits();
            if !same {
                identity_mismatches += 1;
            }
        }
        assert_eq!(untouched_count, 1);
        assert_eq!(identity_mismatches, 512, "identity (non-XOR) mapping must be falsified on every code");

        // Touched zero from a negative small input stays touched +0 across the bridge.
        let touched_zero = codec.encode_touched(-0.002).unwrap();
        assert_eq!(touched_zero.codeword(), 0x100);
        let bz = bridge_from_codec9(touched_zero.codeword()).unwrap();
        assert!(bz.present() && bz.value().is_zero());
        assert_eq!(bridge_to_codec9(bz.value(), bz.present()).unwrap(), touched_zero);

        // Explicit refusal witnesses: never silently convert NaN <-> presence.
        let nan = K9P9::from_bits(0x100).unwrap();
        assert!(bridge_to_codec9(nan, true).is_none(), "present NaN must not become never-touched");
        assert!(
            bridge_to_codec9(K9P9::from_bits(1).unwrap(), false).is_none(),
            "finite value cannot be marked untouched"
        );
        assert_eq!(bridge_to_codec9(nan, false), Some(EpiLane9::NEVER_TOUCHED));
        assert!(bridge_from_codec9(512).is_none());
    }
}
