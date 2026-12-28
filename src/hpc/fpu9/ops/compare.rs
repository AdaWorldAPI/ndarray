//! Numerical comparison for [`Fpu9`].
//!
//! [`Fpu9`]'s derived `PartialEq` compares raw 9-bit codes, so two `0x100` NaN
//! values compare bit-equal. [`partial_cmp`] implements IEEE numerical order
//! instead (`None` if either operand is NaN), and [`total_cmp`] provides a
//! deterministic total order for sorting with NaN strictly last.

use core::cmp::Ordering;

use crate::hpc::fpu9::{Domain, Fpu9, Round};

#[inline(always)]
fn order_key(bits: u16) -> i32 {
    // Magnitude codes 0..=255 increase monotonically for non-NaN encodings;
    // negating the magnitude code gives a strictly increasing integer key
    // across negative values (0x1ff -> -255 up to 0x101 -> -1), then +0 -> 0.
    let mag = i32::from(bits & 0xff);
    if bits & 0x100 != 0 { -mag } else { mag }
}

/// IEEE-style partial numerical comparison: returns `None` if either input is NaN.
///
/// Unlike derived `PartialEq` on `Fpu9` (which compares code bits), this function
/// treats NaN as unordered. FPU9 has a single zero (`+0`), so equal values always
/// share the same code.
#[must_use]
/// ```
/// use core::cmp::Ordering;
/// use ndarray::hpc::fpu9::{ops::compare::partial_cmp, K9P9, Saturation};
///
/// let nan = K9P9::from_bits_masked(0x100);
/// let neg = K9P9::from_f32(-1.0, Saturation::Finite);
/// assert_eq!(partial_cmp(nan, neg), None);
/// assert_eq!(partial_cmp(neg, K9P9::ZERO), Some(Ordering::Less));
/// ```
pub fn partial_cmp<const P: u8, D: Domain, R: Round>(
    a: Fpu9<P, D, R>,
    b: Fpu9<P, D, R>,
) -> Option<Ordering> {
    if a.is_nan() || b.is_nan() {
        None
    } else {
        Some(order_key(a.bits()).cmp(&order_key(b.bits())))
    }
}

/// Deterministic total order for sorting: numerical order, with NaN strictly
/// greater than `+inf` (and equal to NaN).
///
/// This is a collection/sorting order only — it does not make NaN numerically
/// equal to anything (`partial_cmp(nan, nan)` remains `None`).
#[must_use]
/// ```
/// use core::cmp::Ordering;
/// use ndarray::hpc::fpu9::{ops::compare::total_cmp, K9P9};
///
/// let nan = K9P9::from_bits_masked(0x100);
/// assert_eq!(total_cmp(K9P9::ZERO, nan), Ordering::Less);
/// assert_eq!(total_cmp(nan, nan), Ordering::Equal);
/// ```
pub fn total_cmp<const P: u8, D: Domain, R: Round>(
    a: Fpu9<P, D, R>,
    b: Fpu9<P, D, R>,
) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => order_key(a.bits()).cmp(&order_key(b.bits())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hpc::fpu9::{Extended, Finite};

    fn exhaustive_for<const P: u8, D: Domain>() {
        let vals: Vec<_> = (0u16..512)
            .map(Fpu9::<P, D>::from_bits_masked)
            .collect();
        for a in &vals {
            for b in &vals {
                assert_eq!(
                    partial_cmp(*a, *b),
                    a.to_f64().partial_cmp(&b.to_f64()),
                    "partial_cmp mismatch"
                );
            }
        }
        // Total order sanity: antisymmetry and transitivity on sorted vector.
        let mut sorted = vals.clone();
        sorted.sort_by(|a, b| total_cmp(*a, *b));
        assert!(sorted[..511].windows(2).all(|w| total_cmp(w[0], w[1]) != Ordering::Greater));
        assert!(sorted[511].is_nan());
    }

    #[test]
    fn exhaustive_all_precisions() {
        macro_rules! run {
            ($p:literal) => {
                exhaustive_for::<$p, Finite>();
                exhaustive_for::<$p, Extended>();
            };
        }
        run!(1);
        run!(2);
        run!(3);
        run!(4);
        run!(5);
        run!(6);
        run!(7);
        run!(8);
        run!(9);
    }
}
