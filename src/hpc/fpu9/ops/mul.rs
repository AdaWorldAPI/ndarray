//! Fast integer-dyadic multiplication for [`Fpu9`].
//!
//! Multiplication borrows three rules from Codec9/Abakus without importing
//! Codec9's epistemic presence into numerical arithmetic:
//!
//! 1. Exact integer significands times powers of two (`split_f32` style): finite
//!    operands are decomposed to `(S_a, E_a)` and `(S_b, E_b)`; their product
//!    mantissa is the exact integer `S_a * S_b` (at most `511 * 511 = 261_121`),
//!    and rounding happens **once** inside `project_finite`.
//! 2. `Vorzeichen` (sign) is kept outside the magnitude kernel. On `Fpu9`, bit 8
//!    is a **negative** sign bit (`1` = negative), so finite product sign is
//!    plain XOR of sign bits. This is intentionally NOT Abakus `Pm` polarity,
//!    where `P = 1` means positive and multiply polarity is `NOT(XOR)`.
//! 3. Zero and NaN discipline: NaN propagates to canonical `0x100`; any zero
//!    factor on a finite result yields canonical `+0` (`0x000`), never negative
//!    zero and never `0x100`; `inf * 0` is NaN per IEEE/P3109, while
//!    `inf * finite-nonzero` projects signed infinity via `Saturation`.

use core::ops::Mul;

use crate::hpc::fpu9::{Domain, Fpu9, Round, Saturation};

use super::dyadic_parts;

/// Multiplies `a * b` with default D1 saturation `Saturation::None`.
///
/// Equivalent to `mul_with(a, b, Saturation::None)` and `a * b` (via [`Mul`]).
/// Uses integer mantissa product and exact single rounding — no floating-point
/// arithmetic or `powi` in the multiplication step itself.
#[must_use]
/// ```
/// use ndarray::hpc::fpu9::{ops::mul::mul, K9P9, Saturation};
///
/// let a = K9P9::from_f32(1.0, Saturation::Finite);
/// let b = K9P9::from_f32(0.5, Saturation::Finite);
/// assert_eq!(mul(a, b).to_f64(), 0.5);
/// ```
pub fn mul<const P: u8, D: Domain, R: Round>(
    a: Fpu9<P, D, R>,
    b: Fpu9<P, D, R>,
) -> Fpu9<P, D, R> {
    mul_with(a, b, Saturation::None)
}

/// Multiplies `a * b` under explicit saturation policy `sat`.
///
/// Special-case rules (evaluated before the integer magnitude kernel):
/// - NaN on either side -> `0x100`.
/// - `inf * 0` -> `0x100`; `inf * nonzero` (or `inf * inf`) -> signed infinity
///   projected by target domain and `sat` via `project_infinity`.
/// - Any finite zero operand -> canonical `+0` (`0x000`).
/// - Otherwise sign is `a.is_sign_negative() ^ b.is_sign_negative()` and the
///   magnitude is rounded exactly once from `S_a * S_b` and `E_a + E_b`.
#[must_use]
/// ```
/// use ndarray::hpc::fpu9::{ops::mul::mul_with, K9P9, Saturation};
///
/// let neg_one = K9P9::from_f32(-1.0, Saturation::Finite);
/// let half = K9P9::from_f32(0.5, Saturation::Finite);
/// assert_eq!(mul_with(neg_one, half, Saturation::Finite).to_f64(), -0.5);
/// ```
pub fn mul_with<const P: u8, D: Domain, R: Round>(
    a: Fpu9<P, D, R>,
    b: Fpu9<P, D, R>,
    sat: Saturation,
) -> Fpu9<P, D, R> {
    let code = if a.is_nan() || b.is_nan() {
        Fpu9::<P, D, R>::NAN_CODE
    } else if a.is_infinite() || b.is_infinite() {
        if a.is_zero() || b.is_zero() {
            Fpu9::<P, D, R>::NAN_CODE
        } else {
            let negative = a.is_sign_negative() ^ b.is_sign_negative();
            Fpu9::<P, D, R>::project_infinity(negative, sat)
        }
    } else if a.is_zero() || b.is_zero() {
        0
    } else {
        let negative = a.is_sign_negative() ^ b.is_sign_negative();
        let (sa, ea) = dyadic_parts(a.bits() & 0xff, P, Fpu9::<P, D, R>::BIAS);
        let (sb, eb) = dyadic_parts(b.bits() & 0xff, P, Fpu9::<P, D, R>::BIAS);
        Fpu9::<P, D, R>::project_finite(negative, sa * sb, ea + eb, sat)
    };
    Fpu9::<P, D, R>::from_bits_masked(code)
}

impl<const P: u8, D: Domain, R: Round> Fpu9<P, D, R> {
    /// Multiplies `self * rhs` under explicit saturation policy `sat`.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::fpu9::{K9P9, Saturation};
    /// let x = K9P9::from_f32(0.5, Saturation::Finite);
    /// let y = x.mul_sat(x, Saturation::Finite);
    /// assert_eq!(y.to_f64(), 0.25);
    /// ```
    #[must_use]
    pub fn mul_sat(self, rhs: Self, sat: Saturation) -> Self {
        mul_with(self, rhs, sat)
    }
}

impl<const P: u8, D: Domain, R: Round> Mul for Fpu9<P, D, R> {
    type Output = Self;

    /// D1 projection with default `Saturation::None`.
    fn mul(self, rhs: Self) -> Self::Output {
        mul(self, rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hpc::fpu9::{
        Extended, Finite, TiesAway, TiesEven, ToOdd, TowardNegative, TowardPositive, TowardZero,
    };

    fn exhaustive_pairs<const P: u8, D: Domain, R: Round>() {
        let vals: Vec<_> = (0u16..512)
            .map(Fpu9::<P, D, R>::from_bits_masked)
            .collect();
        for sat in [Saturation::None, Saturation::Finite, Saturation::Propagate] {
            for a in &vals {
                for b in &vals {
                    let got = mul_with(*a, *b, sat);
                    // Independent exact oracle: two <=9-bit significands multiply
                    // to <=18 significant bits, and the Fpu9 exponent range stays
                    // far inside f64 (>= 2^-254 and <= 2^254), so this f64 product
                    // is the EXACT real product for finite operands.
                    let exact_product = a.to_f64() * b.to_f64();
                    let want = Fpu9::<P, D, R>::from_f64(exact_product, sat);
                    assert_eq!(
                        got.bits(),
                        want.bits(),
                        "mul mismatch P={P} ext={} mode={:?} sat={sat:?} a={:#x} b={:#x} got={:#x} want={:#x}",
                        D::EXTENDED,
                        R::MODE,
                        a.bits(),
                        b.bits(),
                        got.bits(),
                        want.bits()
                    );
                }
            }
        }
    }

    macro_rules! all_precisions {
        ($d:ty, $r:ty) => {
            exhaustive_pairs::<1, $d, $r>();
            exhaustive_pairs::<2, $d, $r>();
            exhaustive_pairs::<3, $d, $r>();
            exhaustive_pairs::<4, $d, $r>();
            exhaustive_pairs::<5, $d, $r>();
            exhaustive_pairs::<6, $d, $r>();
            exhaustive_pairs::<7, $d, $r>();
            exhaustive_pairs::<8, $d, $r>();
            exhaustive_pairs::<9, $d, $r>();
        };
    }

    #[test]
    fn exhaustive_all_precisions_domains_saturations_ties_even() {
        all_precisions!(Finite, TiesEven);
        all_precisions!(Extended, TiesEven);
    }

    #[test]
    fn exhaustive_non_default_rounding_modes_selected_precisions() {
        macro_rules! run_mode {
            ($r:ty) => {
                exhaustive_pairs::<1, Finite, $r>();
                exhaustive_pairs::<4, Finite, $r>();
                exhaustive_pairs::<4, Extended, $r>();
                exhaustive_pairs::<9, Finite, $r>();
                exhaustive_pairs::<9, Extended, $r>();
            };
        }
        run_mode!(TiesAway);
        run_mode!(TowardZero);
        run_mode!(TowardPositive);
        run_mode!(TowardNegative);
        run_mode!(ToOdd);
    }

    #[test]
    fn k9p9_fixed_point_div_round_semantics() {
        // Codec9-style integer quotient rounding on ma*mb / 128 (TiesEven).
        for ma in 0u32..=255 {
            for mb in 0u32..=255 {
                let a = Fpu9::<9>::from_bits_masked(ma as u16);
                let b = Fpu9::<9>::from_bits_masked(mb as u16);
                let num = ma * mb;
                let q = num / 128;
                let r = num % 128;
                // Exact quotient rounding, tie to even quotient (never 2*r overflow).
                let rounded = if r > 128 - r || (r == 128 - r && q % 2 == 1) {
                    q + 1
                } else {
                    q
                };
                // Use Finite saturation so overflow clamps instead of NaN.
                let got = mul_with(a, b, Saturation::Finite);
                let expected_mag = rounded.min(255) as u16;
                assert_eq!(got.bits(), expected_mag);
            }
        }
    }

    #[test]
    fn vorzeichen_nan_zero_and_tie_anchors() {
        type K9 = Fpu9<9>;
        let one = K9::from_f32(1.0, Saturation::Finite);
        let half = K9::from_f32(0.5, Saturation::Finite);
        let neg_one = one.neg();
        let neg_half = half.neg();

        // Vorzeichen: Fpu9 bit8 = negative -> sign XOR. (-1)*(-0.5) = +0.5.
        assert_eq!(mul_with(neg_one, neg_half, Saturation::Finite).bits(), half.bits());
        let p = mul_with(neg_one, half, Saturation::Finite);
        assert_eq!(p.to_f64(), -0.5);
        assert!(p.is_sign_negative() && !p.is_nan());

        // Negative control: Abakus's NOT(XOR) applied directly to Fpu9 negative-sign
        // bits b1 = 1, b2 = 1 predicts negative (NOT(XOR) = 1), falsified by +0.5.
        let not_xor_neg_sign = (!(neg_one.is_sign_negative() ^ neg_half.is_sign_negative())) as u8 & 1;
        assert_eq!(not_xor_neg_sign, 1); // predicts negative, falsified by +0.5 result

        // Rounding ties on K9P9 grid: (3/128)*(64/128) = 1.5 * (1/128) -> m=2 ties-even.
        let m3 = K9::from_bits_masked(3);
        let m64 = K9::from_bits_masked(64);
        assert_eq!(mul_with(m3, m64, Saturation::Finite).bits(), 2);
        // (5/128)*(64/128) = 2.5 * (1/128) -> ties-even gives 2, ties-away gives 3.
        let m5 = K9::from_bits_masked(5);
        let even_res = mul_with::<9, Finite, TiesEven>(m5, m64, Saturation::Finite);
        let m5a = Fpu9::<9, Finite, TiesAway>::from_bits_masked(5);
        let m64a = Fpu9::<9, Finite, TiesAway>::from_bits_masked(64);
        let away_res = mul_with::<9, Finite, TiesAway>(m5a, m64a, Saturation::Finite);
        assert_eq!((even_res.bits(), away_res.bits()), (2, 3));

        // Underflow of a negative tiny product yields canonical +0 (0x000, NOT NaN 0x100).
        let tiny_neg = K9::from_bits_masked(0x101); // -1/128
        let tiny_pos = K9::from_bits_masked(1); // +1/128
        let under = mul_with(tiny_neg, tiny_pos, Saturation::Finite);
        assert_eq!(under.bits(), 0);
        assert!(!under.is_nan());

        // NaN propagation and inf*0 -> NaN, inf*nonzero -> signed inf in Extended+None.
        type E9 = Fpu9<9, Extended>;
        let nan = E9::from_bits_masked(0x100);
        let inf = E9::from_bits_masked(0x0ff);
        let ninf = E9::from_bits_masked(0x1ff);
        assert!(mul_with(nan, one_or_ext(), Saturation::None).is_nan());
        assert!(mul_with(inf, E9::ZERO, Saturation::None).is_nan());
        assert_eq!(mul_with(ninf, E9::from_f32(0.5, Saturation::Finite), Saturation::None).bits(), E9::NEG_INF_CODE);
    }

    fn one_or_ext() -> Fpu9<9, Extended> {
        Fpu9::<9, Extended>::from_f32(1.0, Saturation::Finite)
    }
}
