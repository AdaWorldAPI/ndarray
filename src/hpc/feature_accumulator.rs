//! Sparse-feature accumulator over `i16` columns, with exact delta updates.
//!
//! A weight table holds one column of `dim` `i16` values per feature, stored
//! row-major: feature `f` occupies `weights[f * dim .. (f + 1) * dim]`. The
//! accumulator for a set of active features is
//!
//! ```text
//! acc = bias + Σ weights[f]     for every f in the active multiset
//! ```
//!
//! computed lane-wise with wrapping `i16` arithmetic.
//!
//! When the active set changes by a few features, the accumulator does not
//! need to be rebuilt: subtract the columns of the removed features and add
//! the columns of the added ones. Wrapping `i16` addition is a group (every
//! element has an inverse and the order of operations does not matter), so
//! the delta-updated accumulator equals a full refresh **exactly**, bit for
//! bit, even when intermediate sums overflow. The tests pin that property.
//!
//! The active set is a multiset: a feature listed twice contributes its
//! column twice, and removing it once removes one copy.
//!
//! Both functions work in place on caller-owned slices: the weight table and
//! the bias are borrowed, never copied, and every column is read through
//! [`I16x32`] loads straight from the table. Lanes are combined with
//! `I16x32::add` / `I16x32::sub`, which every SIMD backend provides with
//! wrapping semantics.
//!
//! `dim` must be a multiple of 32, the lane count of [`I16x32`].

use crate::simd::I16x32;

/// Number of `i16` lanes processed per step.
pub const ACCUMULATOR_LANES: usize = 32;

/// Why an accumulator call refused to run. Nothing is written when an error
/// is returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumulatorError {
    /// The accumulator width is zero or not a multiple of
    /// [`ACCUMULATOR_LANES`].
    Width {
        /// The width that was given.
        dim: usize,
    },
    /// The bias does not have the accumulator's width.
    BiasLength {
        /// Accumulator width.
        dim: usize,
        /// Bias length.
        bias: usize,
    },
    /// The weight table is not a whole number of `dim`-wide columns.
    WeightsLength {
        /// Accumulator width.
        dim: usize,
        /// Weight table length.
        weights: usize,
    },
    /// A feature index has no column in the weight table.
    FeatureOutOfRange {
        /// The offending index.
        feature: u32,
        /// Number of columns in the table.
        features: usize,
    },
}

/// Checks the shapes and every feature index, returning the column count.
fn check(dim: usize, weights: &[i16], lists: &[&[u32]]) -> Result<usize, AccumulatorError> {
    if dim == 0 || dim % ACCUMULATOR_LANES != 0 {
        return Err(AccumulatorError::Width { dim });
    }
    if weights.len() % dim != 0 {
        return Err(AccumulatorError::WeightsLength {
            dim,
            weights: weights.len(),
        });
    }
    let features = weights.len() / dim;
    for list in lists {
        if let Some(&feature) = list.iter().find(|&&f| f as usize >= features) {
            return Err(AccumulatorError::FeatureOutOfRange { feature, features });
        }
    }
    Ok(features)
}

/// Adds (`sign = Add`) or subtracts one weight column into `acc`.
#[derive(Clone, Copy)]
enum Sign {
    Add,
    Sub,
}

fn apply_column(acc: &mut [i16], weights: &[i16], feature: u32, sign: Sign) {
    let dim = acc.len();
    let column = &weights[feature as usize * dim..(feature as usize + 1) * dim];
    for (a, w) in acc
        .chunks_exact_mut(ACCUMULATOR_LANES)
        .zip(column.chunks_exact(ACCUMULATOR_LANES))
    {
        let lhs = I16x32::from_slice(a);
        let rhs = I16x32::from_slice(w);
        let out = match sign {
            Sign::Add => lhs.add(rhs),
            Sign::Sub => lhs.sub(rhs),
        };
        out.copy_to_slice(a);
    }
}

/// Rebuilds `out` from scratch: `out = bias + Σ weights[f]` over `active`.
///
/// `out.len()` is the accumulator width `dim`. `active` is a multiset of
/// feature indices; order does not affect the result.
///
/// # Errors
///
/// Returns an [`AccumulatorError`] and leaves `out` untouched if the width is
/// not a positive multiple of 32, the bias or weight table has the wrong
/// length, or a feature index has no column.
///
/// # Example
///
/// ```
/// use ndarray::hpc::feature_accumulator::feature_refresh_i16;
///
/// let dim = 32;
/// let bias = vec![1i16; dim];
/// // Two features: column 0 is all 10, column 1 is all -3.
/// let mut weights = vec![10i16; dim];
/// weights.extend(std::iter::repeat(-3i16).take(dim));
///
/// let mut acc = vec![0i16; dim];
/// feature_refresh_i16(&mut acc, &bias, &weights, &[0, 1]).unwrap();
/// assert!(acc.iter().all(|&v| v == 1 + 10 - 3));
/// ```
pub fn feature_refresh_i16(
    out: &mut [i16], bias: &[i16], weights: &[i16], active: &[u32],
) -> Result<(), AccumulatorError> {
    let dim = out.len();
    check(dim, weights, &[active])?;
    if bias.len() != dim {
        return Err(AccumulatorError::BiasLength { dim, bias: bias.len() });
    }
    out.copy_from_slice(bias);
    for &f in active {
        apply_column(out, weights, f, Sign::Add);
    }
    Ok(())
}

/// Updates `acc` in place by removing the columns in `removed` and adding the
/// columns in `added`.
///
/// If `acc` was built by [`feature_refresh_i16`] over a multiset `S`, and
/// `removed` is contained in `S`, the result equals
/// `feature_refresh_i16` over `S − removed + added`, exactly. If `removed`
/// names a feature that was not active, its column is still subtracted; the
/// accumulator then describes a multiset with a negative count for that
/// feature, and only a later re-add restores the refresh equality.
///
/// # Errors
///
/// Returns an [`AccumulatorError`] and leaves `acc` untouched if the width is
/// not a positive multiple of 32, the weight table has the wrong length, or a
/// feature index has no column.
///
/// # Example
///
/// ```
/// use ndarray::hpc::feature_accumulator::{feature_delta_i16, feature_refresh_i16};
///
/// let dim = 32;
/// let bias = vec![0i16; dim];
/// let weights: Vec<i16> = (0..4 * dim as i16).collect(); // 4 features
///
/// let mut acc = vec![0i16; dim];
/// feature_refresh_i16(&mut acc, &bias, &weights, &[0, 2]).unwrap();
/// feature_delta_i16(&mut acc, &weights, &[2], &[3]).unwrap();
///
/// let mut fresh = vec![0i16; dim];
/// feature_refresh_i16(&mut fresh, &bias, &weights, &[0, 3]).unwrap();
/// assert_eq!(acc, fresh);
/// ```
pub fn feature_delta_i16(
    acc: &mut [i16], weights: &[i16], removed: &[u32], added: &[u32],
) -> Result<(), AccumulatorError> {
    check(acc.len(), weights, &[removed, added])?;
    for &f in removed {
        apply_column(acc, weights, f, Sign::Sub);
    }
    for &f in added {
        apply_column(acc, weights, f, Sign::Add);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic 64-bit LCG so the fixtures are reproducible.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn i16_in(&mut self, lo: i16, hi: i16) -> i16 {
            let span = (hi as i32 - lo as i32 + 1) as u64;
            (lo as i32 + (self.next() % span) as i32) as i16
        }
    }

    /// Scalar reference: the definition, lane by lane, in wrapping i16.
    fn reference(dim: usize, bias: &[i16], weights: &[i16], active: &[u32]) -> Vec<i16> {
        let mut acc = bias.to_vec();
        for &f in active {
            for (a, w) in acc
                .iter_mut()
                .zip(&weights[f as usize * dim..(f as usize + 1) * dim])
            {
                *a = a.wrapping_add(*w);
            }
        }
        acc
    }

    fn table(rng: &mut Lcg, dim: usize, features: usize, lo: i16, hi: i16) -> (Vec<i16>, Vec<i16>) {
        let bias = (0..dim).map(|_| rng.i16_in(lo, hi)).collect();
        let weights = (0..dim * features).map(|_| rng.i16_in(lo, hi)).collect();
        (bias, weights)
    }

    #[test]
    fn refresh_matches_the_scalar_definition() {
        let mut rng = Lcg(1);
        for &dim in &[32usize, 64, 256] {
            let (bias, weights) = table(&mut rng, dim, 40, -200, 200);
            let active: Vec<u32> = (0..12).map(|_| (rng.next() % 40) as u32).collect();
            let mut acc = vec![0i16; dim];
            feature_refresh_i16(&mut acc, &bias, &weights, &active).unwrap();
            assert_eq!(acc, reference(dim, &bias, &weights, &active), "dim {dim}");
        }
    }

    #[test]
    fn delta_equals_refresh_across_a_walk_of_changes() {
        let mut rng = Lcg(7);
        let dim = 128;
        let (bias, weights) = table(&mut rng, dim, 64, i16::MIN, i16::MAX);
        let mut active: Vec<u32> = (0..20).map(|_| (rng.next() % 64) as u32).collect();
        let mut acc = vec![0i16; dim];
        feature_refresh_i16(&mut acc, &bias, &weights, &active).unwrap();
        for step in 0..200 {
            let k = (rng.next() % 3) as usize;
            let removed: Vec<u32> = (0..k.min(active.len()))
                .map(|_| active.swap_remove((rng.next() as usize) % active.len()))
                .collect();
            let added: Vec<u32> = (0..(rng.next() % 3))
                .map(|_| (rng.next() % 64) as u32)
                .collect();
            active.extend(&added);
            feature_delta_i16(&mut acc, &weights, &removed, &added).unwrap();
            let mut fresh = vec![0i16; dim];
            feature_refresh_i16(&mut fresh, &bias, &weights, &active).unwrap();
            assert_eq!(acc, fresh, "step {step}");
        }
    }

    #[test]
    fn delta_is_exact_when_sums_overflow() {
        let dim = 32;
        let bias = vec![i16::MAX - 5; dim];
        let weights = vec![30_000i16; dim * 3];
        let active = [0u32, 1, 2];
        // Anti-vacuity: the true integer sum does not fit in i16, so the
        // fixture really exercises wraparound.
        let true_sum = (i16::MAX as i32 - 5) + 3 * 30_000;
        assert!(true_sum > i16::MAX as i32);

        let mut acc = vec![0i16; dim];
        feature_refresh_i16(&mut acc, &bias, &weights, &active).unwrap();
        assert!(acc.iter().all(|&v| v == true_sum as i16), "refresh must wrap like i16");

        feature_delta_i16(&mut acc, &weights, &[1, 2], &[]).unwrap();
        let mut fresh = vec![0i16; dim];
        feature_refresh_i16(&mut fresh, &bias, &weights, &[0]).unwrap();
        assert_eq!(acc, fresh);
    }

    #[test]
    fn order_of_features_does_not_matter() {
        let mut rng = Lcg(3);
        let dim = 64;
        let (bias, weights) = table(&mut rng, dim, 16, i16::MIN, i16::MAX);
        let active = [5u32, 0, 9, 9, 15, 2];
        let mut reversed = active;
        reversed.reverse();
        let (mut a, mut b) = (vec![0i16; dim], vec![0i16; dim]);
        feature_refresh_i16(&mut a, &bias, &weights, &active).unwrap();
        feature_refresh_i16(&mut b, &bias, &weights, &reversed).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn a_repeated_feature_counts_twice_and_one_removal_removes_one_copy() {
        let dim = 32;
        let bias = vec![0i16; dim];
        let weights: Vec<i16> = (0..dim as i16 * 2).collect();
        let mut acc = vec![0i16; dim];
        feature_refresh_i16(&mut acc, &bias, &weights, &[1, 1]).unwrap();
        assert_eq!(acc, reference(dim, &bias, &weights, &[1, 1]));
        assert_ne!(acc, reference(dim, &bias, &weights, &[1]), "a duplicate must not collapse");
        feature_delta_i16(&mut acc, &weights, &[1], &[]).unwrap();
        assert_eq!(acc, reference(dim, &bias, &weights, &[1]));
    }

    #[test]
    fn removing_and_re_adding_a_feature_is_a_no_op() {
        let mut rng = Lcg(11);
        let dim = 96;
        let (bias, weights) = table(&mut rng, dim, 8, i16::MIN, i16::MAX);
        let mut acc = vec![0i16; dim];
        feature_refresh_i16(&mut acc, &bias, &weights, &[2, 4]).unwrap();
        let before = acc.clone();
        feature_delta_i16(&mut acc, &weights, &[4], &[4]).unwrap();
        assert_eq!(acc, before);
    }

    #[test]
    fn bad_shapes_are_refused_and_nothing_is_written() {
        let weights = vec![1i16; 64];
        let bias = vec![0i16; 32];
        let mut acc = vec![7i16; 32];

        let mut odd = vec![7i16; 33];
        assert_eq!(feature_refresh_i16(&mut odd, &bias, &weights, &[0]), Err(AccumulatorError::Width { dim: 33 }));
        assert!(odd.iter().all(|&v| v == 7));

        let mut empty: Vec<i16> = Vec::new();
        assert_eq!(feature_delta_i16(&mut empty, &weights, &[], &[]), Err(AccumulatorError::Width { dim: 0 }));

        assert_eq!(
            feature_refresh_i16(&mut acc, &bias[..16], &weights, &[0]),
            Err(AccumulatorError::BiasLength { dim: 32, bias: 16 })
        );
        assert_eq!(
            feature_delta_i16(&mut acc, &weights[..40], &[], &[0]),
            Err(AccumulatorError::WeightsLength { dim: 32, weights: 40 })
        );
        assert_eq!(
            feature_delta_i16(&mut acc, &weights, &[0], &[2]),
            Err(AccumulatorError::FeatureOutOfRange {
                feature: 2,
                features: 2
            })
        );
        assert!(acc.iter().all(|&v| v == 7), "a refused call must not write");
    }
}
