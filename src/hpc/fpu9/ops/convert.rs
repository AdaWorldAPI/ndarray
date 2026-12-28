//! Cross-precision and cross-domain conversion between [`Fpu9`] formats.

use crate::hpc::fpu9::{Domain, Fpu9, Round, Saturation};

use super::dyadic_parts;

/// Converts `src` into target format `Fpu9<PD, DD, RD>` with saturation `sat`.
///
/// - NaN always maps to the target NaN (`0x100`), never to a finite value or zero.
/// - Infinities follow target projection via [`Saturation`] (identical to
///   `Fpu9::<PD, DD, RD>::from_f64(src.to_f64(), sat)`).
/// - Finite non-zero values are decomposed into exact integer `S` and binary
///   exponent `E2` and rounded **once** by target rounding mode `RD` and
///   saturation `sat`. A result that rounds to zero is canonical `+0` (`0x000`).
///
/// Equivalence with `Fpu9::<PD, DD, RD>::from_f64(src.to_f64(), sat)` is exact
/// (no double rounding), because every finite `Fpu9` value has at most 9
/// significant bits and is represented exactly by `to_f64`.
#[must_use]
/// ```
/// use ndarray::hpc::fpu9::{ops::convert::convert, K9P4, K9P9, Saturation};
///
/// let src: K9P9 = K9P9::from_f32(1.5, Saturation::Finite);
/// let dst: K9P4 = convert(src, Saturation::Finite);
/// assert_eq!(dst.to_f64(), 1.5);
/// ```
pub fn convert<
    const PD: u8,
    DD: Domain,
    RD: Round,
    const PS: u8,
    DS: Domain,
    RS: Round,
>(
    src: Fpu9<PS, DS, RS>,
    sat: Saturation,
) -> Fpu9<PD, DD, RD> {
    let code = if src.is_nan() {
        Fpu9::<PD, DD, RD>::NAN_CODE
    } else if src.is_infinite() {
        Fpu9::<PD, DD, RD>::project_infinity(src.is_sign_negative(), sat)
    } else if src.is_zero() {
        0
    } else {
        let (s, e2) = dyadic_parts(src.bits() & 0xff, PS, Fpu9::<PS, DS, RS>::BIAS);
        Fpu9::<PD, DD, RD>::project_finite(src.is_sign_negative(), s, e2, sat)
    };
    Fpu9::<PD, DD, RD>::from_bits_masked(code)
}

impl<const PS: u8, DS: Domain, RS: Round> Fpu9<PS, DS, RS> {
    /// Converts `self` into `Fpu9<PD, DD, RD>` under `sat`.
    ///
    /// Equivalent to free function [`convert`] and to
    /// `Fpu9::<PD, DD, RD>::from_f64(self.to_f64(), sat)`.
    #[must_use]
    /// ```
    /// use ndarray::hpc::fpu9::{Extended, Fpu9, K9P4, Saturation};
    ///
    /// let src: K9P4 = K9P4::from_f32(-1.0, Saturation::Finite);
    /// let dst: Fpu9<4, Extended> = src.convert_to(Saturation::Finite);
    /// assert_eq!(dst.to_f64(), -1.0);
    /// ```
    pub fn convert_to<const PD: u8, DD: Domain, RD: Round>(
        self,
        sat: Saturation,
    ) -> Fpu9<PD, DD, RD> {
        convert(self, sat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hpc::fpu9::{
        Extended, Finite, TiesAway, TiesEven, ToOdd, TowardNegative, TowardPositive, TowardZero,
    };

    fn check_pair<const PS: u8, const PD: u8, DS: Domain, DD: Domain, RD: Round>() {
        let sats = [Saturation::None, Saturation::Finite, Saturation::Propagate];
        for sat in sats {
            for bits in 0u16..512 {
                let src = Fpu9::<PS, DS, TiesEven>::from_bits_masked(bits);
                // `src` carries RS = TiesEven; convert uses PS/DS from src.
                let got: Fpu9<PD, DD, RD> = convert(src, sat);
                let want: Fpu9<PD, DD, RD> = Fpu9::<PD, DD, RD>::from_f64(src.to_f64(), sat);
                assert_eq!(
                    got.bits(),
                    want.bits(),
                    "convert mismatch PS={PS} PD={PD} src={bits:#x} sat={sat:?}"
                );
                if src.is_nan() {
                    assert!(got.is_nan());
                }
                if got.is_finite() && !got.is_zero() {
                    // Finite non-zero conversion result must carry source sign.
                    assert_eq!(got.is_sign_negative(), src.is_sign_negative());
                }
            }
        }
    }

    macro_rules! for_pd {
        ($ps:literal, $ds:ty, $dd:ty, $rd:ty) => {
            check_pair::<$ps, 1, $ds, $dd, $rd>();
            check_pair::<$ps, 2, $ds, $dd, $rd>();
            check_pair::<$ps, 3, $ds, $dd, $rd>();
            check_pair::<$ps, 4, $ds, $dd, $rd>();
            check_pair::<$ps, 5, $ds, $dd, $rd>();
            check_pair::<$ps, 6, $ds, $dd, $rd>();
            check_pair::<$ps, 7, $ds, $dd, $rd>();
            check_pair::<$ps, 8, $ds, $dd, $rd>();
            check_pair::<$ps, 9, $ds, $dd, $rd>();
        };
    }

    macro_rules! for_all_p {
        ($ds:ty, $dd:ty, $rd:ty) => {
            for_pd!(1, $ds, $dd, $rd);
            for_pd!(2, $ds, $dd, $rd);
            for_pd!(3, $ds, $dd, $rd);
            for_pd!(4, $ds, $dd, $rd);
            for_pd!(5, $ds, $dd, $rd);
            for_pd!(6, $ds, $dd, $rd);
            for_pd!(7, $ds, $dd, $rd);
            for_pd!(8, $ds, $dd, $rd);
            for_pd!(9, $ds, $dd, $rd);
        };
    }

    #[test]
    fn exhaustive_against_exact_f64_projection() {
        // All source/target domains and all 81 precision pairs for TiesEven.
        for_all_p!(Finite, Finite, TiesEven);
        for_all_p!(Finite, Extended, TiesEven);
        for_all_p!(Extended, Finite, TiesEven);
        for_all_p!(Extended, Extended, TiesEven);
        // All six rounding modes on same-domain conversions.
        for_all_p!(Finite, Finite, TiesAway);
        for_all_p!(Extended, Extended, TiesAway);
        for_all_p!(Finite, Finite, TowardZero);
        for_all_p!(Extended, Extended, TowardZero);
        for_all_p!(Finite, Finite, TowardPositive);
        for_all_p!(Extended, Extended, TowardPositive);
        for_all_p!(Finite, Finite, TowardNegative);
        for_all_p!(Extended, Extended, TowardNegative);
        for_all_p!(Finite, Finite, ToOdd);
        for_all_p!(Extended, Extended, ToOdd);
    }

    #[test]
    fn anchors_and_method_agree() {
        let nan_src: Fpu9<9> = Fpu9::from_bits_masked(0x100);
        let dst: Fpu9<4, Finite, TiesEven> = convert(nan_src, Saturation::Finite);
        assert!(dst.is_nan());
        let tiny: Fpu9<9> = Fpu9::from_f64(-0.001, Saturation::Finite);
        let neg: Fpu9<4, Finite, TiesEven> = convert(tiny, Saturation::Finite);
        assert!(neg.is_zero() && neg.bits() == 0);
        let one: Fpu9<9> = Fpu9::from_bits_masked(128);
        let via_method: Fpu9<4> = one.convert_to(Saturation::Finite);
        assert_eq!(via_method.bits(), 0x80);
    }
}
