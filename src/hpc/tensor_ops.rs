//! Operations that move elements or pick them, for any `Copy` element: tile,
//! triangle, block and depth, gather and scatter, one-hot, and the searches
//! `arg_extreme`, `nonzero`, `compress` and the running sum.
//!
//! Whatever can be a view is one (a repetition is a broadcast, a rearrangement a
//! permutation), and the elements are written once, into the result.

use crate::hpc::reduce::broadcast_shape;
use crate::{Array2, ArrayD, ArrayView1, ArrayViewD, Axis, IxDyn, Slice, Zip};
use core::ops::Add;

/// Why the operands of one of these operations do not fit.
///
/// # Example
///
/// ```
/// use ndarray::arr1;
/// use ndarray::simd::{tile, TensorOpError};
///
/// let x = arr1(&[1, 2]).into_dyn();
/// assert_eq!(tile(x.view(), &[2, 2]), Err(TensorOpError::Rank));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorOpError {
    /// A rank, or a number of entries that has to equal one.
    Rank,
    /// Two lengths that have to agree, or one that has to be a multiple.
    Length,
    /// An index outside `-n..n`.
    Index(i64),
}

use TensorOpError as E;

/// An index that may count from the end.
#[inline]
fn wrap(i: i64, n: usize) -> Result<usize, E> {
    let at = if i < 0 { i + n as i64 } else { i };
    usize::try_from(at)
        .ok()
        .filter(|&at| at < n)
        .ok_or(E::Index(i))
}

/// `f(a, b)` for every pair of elements, `a` and `b` broadcast against each
/// other; [`TensorOpError::Length`] if they do not fit.
///
/// # Example
///
/// ```
/// use ndarray::{arr1, arr2};
/// use ndarray::simd::zip_broadcast;
///
/// let (a, b) = (arr2(&[[7i64], [-7]]).into_dyn(), arr1(&[3i64, 4]).into_dyn());
/// assert_eq!(zip_broadcast(a.view(), b.view(), i64::rem_euclid), Ok(arr2(&[[1, 3], [2, 1]]).into_dyn()));
/// ```
pub fn zip_broadcast<A: Copy, B: Copy, C>(
    a: ArrayViewD<'_, A>, b: ArrayViewD<'_, B>, f: impl Fn(A, B) -> C,
) -> Result<ArrayD<C>, E> {
    let shape = IxDyn(&broadcast_shape(a.shape(), b.shape()).ok_or(E::Length)?);
    let (a, b) = (a.broadcast(shape.clone()), b.broadcast(shape));
    let (a, b) = (a.ok_or(E::Length)?, b.ok_or(E::Length)?);
    Ok(Zip::from(&a).and(&b).map_collect(|&a, &b| f(a, b)))
}

/// `x` repeated `reps[d]` times along each axis.
///
/// # Example
///
/// ```
/// use ndarray::arr2;
/// use ndarray::simd::tile;
///
/// let x = arr2(&[[1, 2]]).into_dyn();
/// assert_eq!(tile(x.view(), &[2, 2]), Ok(arr2(&[[1, 2, 1, 2], [1, 2, 1, 2]]).into_dyn()));
/// ```
pub fn tile<T: Copy>(x: ArrayViewD<'_, T>, reps: &[usize]) -> Result<ArrayD<T>, E> {
    if reps.len() != x.ndim() {
        return Err(E::Rank);
    }
    // [d0, d1] -> [1, d0, 1, d1] -> broadcast [r0, d0, r1, d1] -> [r0 d0, r1 d1].
    let mut v = x.view();
    let mut wide = Vec::with_capacity(2 * reps.len());
    for (d, &r) in reps.iter().enumerate() {
        v.insert_axis_inplace(Axis(2 * d));
        wide.extend([r, x.shape()[d]]);
    }
    let shape: Vec<usize> = reps.iter().zip(x.shape()).map(|(r, n)| r * n).collect();
    let v = v.broadcast(IxDyn(&wide)).expect("axes of length 1");
    Ok(ArrayD::from_shape_vec(IxDyn(&shape), v.iter().copied().collect()).expect("as many elements"))
}

/// The part of the last two axes on and above the `k`-th diagonal (`upper`), or
/// on and below it, with `zero` elsewhere.
///
/// # Example
///
/// ```
/// use ndarray::arr2;
/// use ndarray::simd::triangle;
///
/// let x = arr2(&[[1, 2, 3], [4, 5, 6]]).into_dyn();
/// assert_eq!(triangle(x.view(), 1, true, 0), Ok(arr2(&[[0, 2, 3], [0, 0, 6]]).into_dyn()));
/// ```
pub fn triangle<T: Copy>(x: ArrayViewD<'_, T>, k: i64, upper: bool, zero: T) -> Result<ArrayD<T>, E> {
    let Some(rows) = x.ndim().checked_sub(2) else {
        return Err(E::Rank);
    };
    let mut out = x.to_owned();
    for (i, mut row) in out.axis_iter_mut(Axis(rows)).enumerate() {
        let n = row.shape()[rows] as i64;
        let from = (i as i64)
            .saturating_add(k)
            .saturating_add(i64::from(!upper))
            .clamp(0, n) as usize;
        let cut = if upper {
            Slice::from(..from)
        } else {
            Slice::from(from..)
        };
        row.slice_axis_mut(Axis(rows), cut).fill(zero);
    }
    Ok(out)
}

/// An `[n, c, h, w]` array with `b * b` channels turned into a `b x b` block of
/// pixels. `dcr`: the block index is the outer part of the channel, else the
/// inner one.
///
/// # Example
///
/// ```
/// use ndarray::{Array, arr2};
/// use ndarray::simd::depth_to_space;
///
/// let x = Array::from_iter(0..4).into_shape_with_order((1, 4, 1, 1)).unwrap().into_dyn();
/// let y = depth_to_space(x.view(), 2, true).unwrap();
/// assert_eq!(y.into_shape_with_order((2, 2)).unwrap(), arr2(&[[0, 1], [2, 3]]));
/// ```
pub fn depth_to_space<T: Copy>(x: ArrayViewD<'_, T>, b: usize, dcr: bool) -> Result<ArrayD<T>, E> {
    let &[n, c, h, w] = x.shape() else {
        return Err(E::Rank);
    };
    if b == 0 || !c.is_multiple_of(b * b) {
        return Err(E::Length);
    }
    let c = c / (b * b);
    let (split, order) = if dcr {
        ([n, b, b, c, h, w], [0, 3, 4, 1, 5, 2])
    } else {
        ([n, c, b, b, h, w], [0, 1, 4, 2, 5, 3])
    };
    rearrange(x, &split, &order, &[n, c, h * b, w * b])
}

/// The inverse of [`depth_to_space`] with `dcr`.
///
/// # Example
///
/// ```
/// use ndarray::Array;
/// use ndarray::simd::{depth_to_space, space_to_depth};
///
/// let x = Array::from_iter(0..48).into_shape_with_order((1, 3, 4, 4)).unwrap().into_dyn();
/// let y = space_to_depth(x.view(), 2).unwrap();
/// assert_eq!(y.shape(), [1, 12, 2, 2]);
/// assert_eq!(depth_to_space(y.view(), 2, true), Ok(x));
/// ```
pub fn space_to_depth<T: Copy>(x: ArrayViewD<'_, T>, b: usize) -> Result<ArrayD<T>, E> {
    let &[n, c, h, w] = x.shape() else {
        return Err(E::Rank);
    };
    if b == 0 || !h.is_multiple_of(b) || !w.is_multiple_of(b) {
        return Err(E::Length);
    }
    let (h, w) = (h / b, w / b);
    rearrange(x, &[n, c, h, b, w, b], &[0, 3, 5, 1, 2, 4], &[n, c * b * b, h, w])
}

fn rearrange<T: Copy>(x: ArrayViewD<'_, T>, split: &[usize], order: &[usize], to: &[usize]) -> Result<ArrayD<T>, E> {
    let x = x.to_shape(IxDyn(split)).map_err(|_| E::Length)?;
    let v = x.view().permuted_axes(IxDyn(order));
    Ok(ArrayD::from_shape_vec(IxDyn(to), v.iter().copied().collect()).expect("as many elements"))
}

/// Slices of `x` picked by index tuples: the last axis of `at` holds an index
/// into the axes of `x` after the first `batch` ones, which both share.
///
/// # Example
///
/// ```
/// use ndarray::{arr1, arr2};
/// use ndarray::simd::gather_nd;
///
/// let x = arr2(&[[1, 2], [3, 4]]).into_dyn();
/// let at = arr2(&[[0, 1], [-1, 0]]).into_dyn();
/// assert_eq!(gather_nd(x.view(), at.view(), 0), Ok(arr1(&[2, 3]).into_dyn()));
/// ```
pub fn gather_nd<T: Copy>(x: ArrayViewD<'_, T>, at: ArrayViewD<'_, i64>, batch: usize) -> Result<ArrayD<T>, E> {
    let depth = *at.shape().last().ok_or(E::Rank)?;
    if batch >= at.ndim() || batch + depth > x.ndim() {
        return Err(E::Rank);
    }
    if x.shape()[..batch] != at.shape()[..batch] {
        return Err(E::Length);
    }
    let shape = [&at.shape()[..at.ndim() - 1], &x.shape()[batch + depth..]].concat();
    let mut out = Vec::with_capacity(shape.iter().product());
    let per_batch: usize = at.shape()[batch..at.ndim() - 1].iter().product();
    for (i, tuple) in at.lanes(Axis(at.ndim() - 1)).into_iter().enumerate() {
        let mut batch_index = i / per_batch;
        let mut v = x.view();
        for d in (0..batch).rev() {
            let n = x.shape()[d];
            v.index_axis_inplace(Axis(d), batch_index % n);
            batch_index /= n;
        }
        for &i in tuple {
            let n = v.shape()[0];
            v.index_axis_inplace(Axis(0), wrap(i, n)?);
        }
        out.extend(v.iter().copied());
    }
    ArrayD::from_shape_vec(IxDyn(&shape), out).map_err(|_| E::Length)
}

/// `x` with `updates` combined into it by `f(old, new)`: every update goes to its
/// own position, except that its coordinate along `axis` is the entry of `at`.
///
/// # Example
///
/// ```
/// use ndarray::arr1;
/// use ndarray::simd::scatter_elements;
///
/// let (x, at, up) = (arr1(&[1, 2, 3]).into_dyn(), arr1(&[2, 0, 2]).into_dyn(), arr1(&[10, 20, 30]).into_dyn());
/// let y = scatter_elements(x.view(), at.view(), up.view(), 0, |old, new| old + new);
/// assert_eq!(y, Ok(arr1(&[21, 2, 43]).into_dyn()));
/// ```
pub fn scatter_elements<T: Copy>(
    x: ArrayViewD<'_, T>, at: ArrayViewD<'_, i64>, updates: ArrayViewD<'_, T>, axis: usize, f: impl Fn(T, T) -> T,
) -> Result<ArrayD<T>, E> {
    if at.ndim() != x.ndim() || axis >= x.ndim() {
        return Err(E::Rank);
    }
    let fits = (0..x.ndim()).all(|d| d == axis || at.shape()[d] <= x.shape()[d]);
    if at.shape() != updates.shape() || !fits {
        return Err(E::Length);
    }
    let mut out = x.to_owned();
    let mut target = out.view_mut();
    for d in (0..x.ndim()).filter(|&d| d != axis) {
        target.slice_axis_inplace(Axis(d), Slice::from(..at.shape()[d]));
    }
    let (n, mut bad) = (x.shape()[axis], None);
    let lanes = Zip::from(target.lanes_mut(Axis(axis)));
    lanes
        .and(at.lanes(Axis(axis)))
        .and(updates.lanes(Axis(axis)))
        .for_each(|mut out, at, up| {
            for (&i, &u) in at.iter().zip(up) {
                match wrap(i, n) {
                    Ok(i) => out[i] = f(out[i], u),
                    Err(e) => bad = Some(e),
                }
            }
        });
    bad.map_or(Ok(out), Err)
}

/// `x` with slices of `updates` combined into it by `f(old, new)`: the last axis
/// of `at` holds an index into the first axes of `x`.
///
/// # Example
///
/// ```
/// use ndarray::arr2;
/// use ndarray::simd::scatter_nd;
///
/// let x = arr2(&[[1, 2], [3, 4]]).into_dyn();
/// let (at, up) = (arr2(&[[1]]).into_dyn(), arr2(&[[7, 8]]).into_dyn());
/// assert_eq!(scatter_nd(x.view(), at.view(), up.view(), |_, new| new), Ok(arr2(&[[1, 2], [7, 8]]).into_dyn()));
/// ```
pub fn scatter_nd<T: Copy>(
    x: ArrayViewD<'_, T>, at: ArrayViewD<'_, i64>, updates: ArrayViewD<'_, T>, f: impl Fn(T, T) -> T,
) -> Result<ArrayD<T>, E> {
    let depth = *at.shape().last().ok_or(E::Rank)?;
    if depth > x.ndim() {
        return Err(E::Rank);
    }
    let picks = &at.shape()[..at.ndim() - 1];
    if updates.shape() != [picks, &x.shape()[depth..]].concat() {
        return Err(E::Length);
    }
    let mut out = x.to_owned();
    let mut news = updates.iter();
    for tuple in at.lanes(Axis(at.ndim() - 1)) {
        let mut v = out.view_mut();
        for &i in tuple {
            let n = v.shape()[0];
            v.index_axis_inplace(Axis(0), wrap(i, n)?);
        }
        for (old, &new) in v.iter_mut().zip(news.by_ref()) {
            *old = f(*old, new);
        }
    }
    Ok(out)
}

/// A new axis of length `depth` at position `axis` that is `on` at the index and
/// `off` elsewhere; an index outside `-depth..depth` gives only `off`.
///
/// # Example
///
/// ```
/// use ndarray::{arr1, arr2};
/// use ndarray::simd::one_hot;
///
/// let at = arr1(&[1, -1, 9]).into_dyn();
/// assert_eq!(one_hot(at.view(), 3, 1, 1, 0), Ok(arr2(&[[0, 1, 0], [0, 0, 1], [0, 0, 0]]).into_dyn()));
/// ```
pub fn one_hot<T: Copy>(at: ArrayViewD<'_, i64>, depth: usize, axis: usize, on: T, off: T) -> Result<ArrayD<T>, E> {
    if axis > at.ndim() {
        return Err(E::Rank);
    }
    let mut shape = at.shape().to_vec();
    shape.insert(axis, depth);
    let mut out = ArrayD::from_elem(IxDyn(&shape), off);
    Zip::from(out.lanes_mut(Axis(axis)))
        .and(&at)
        .for_each(|mut lane, &i| {
            if let Ok(i) = wrap(i, depth) {
                lane[i] = on;
            }
        });
    Ok(out)
}

/// The indices at which `x` is true, one column each, in row-major order.
///
/// # Example
///
/// ```
/// use ndarray::arr2;
/// use ndarray::simd::nonzero;
///
/// let x = arr2(&[[3, 0], [0, 5]]).into_dyn();
/// assert_eq!(nonzero(x.view(), |&v| v != 0), arr2(&[[0, 1], [0, 1]]));
/// ```
pub fn nonzero<T>(x: ArrayViewD<'_, T>, is: impl Fn(&T) -> bool) -> Array2<i64> {
    let mut at = Vec::new();
    let mut n = 0;
    for (i, _) in x.indexed_iter().filter(|(_, v)| is(v)) {
        at.extend((0..x.ndim()).map(|d| i[d] as i64));
        n += 1;
    }
    Array2::from_shape_fn((x.ndim(), n), |(d, k)| at[k * x.ndim() + d])
}

/// The slices of `x` along `axis` whose entry in `keep` is true. A shorter
/// `keep` drops the rest.
///
/// # Example
///
/// ```
/// use ndarray::{arr1, arr2};
/// use ndarray::simd::compress;
///
/// let x = arr2(&[[1, 2, 3], [4, 5, 6]]).into_dyn();
/// let y = compress(x.view(), arr1(&[true, false, true]).view(), 1);
/// assert_eq!(y, Ok(arr2(&[[1, 3], [4, 6]]).into_dyn()));
/// ```
pub fn compress<T: Copy>(x: ArrayViewD<'_, T>, keep: ArrayView1<'_, bool>, axis: usize) -> Result<ArrayD<T>, E> {
    if axis >= x.ndim() {
        return Err(E::Rank);
    }
    if keep.len() > x.shape()[axis] {
        return Err(E::Length);
    }
    let at: Vec<usize> = keep
        .iter()
        .enumerate()
        .filter(|(_, &k)| k)
        .map(|(i, _)| i)
        .collect();
    Ok(x.select(Axis(axis), &at))
}

/// The index of the largest (`max`) or smallest element along `axis`, which stays
/// with length 1. Among equals the first, or the `last`. A NaN is the answer
/// wherever one stands.
///
/// # Example
///
/// ```
/// use ndarray::arr2;
/// use ndarray::simd::arg_extreme;
///
/// let x = arr2(&[[1.0f32, 7.0, 7.0]]).into_dyn();
/// assert_eq!(arg_extreme(x.view(), 1, true, false), Ok(arr2(&[[1]]).into_dyn()));
/// assert_eq!(arg_extreme(x.view(), 1, true, true), Ok(arr2(&[[2]]).into_dyn()));
/// ```
pub fn arg_extreme<T: Copy + PartialOrd>(
    x: ArrayViewD<'_, T>, axis: usize, max: bool, last: bool,
) -> Result<ArrayD<i64>, E> {
    if axis >= x.ndim() {
        return Err(E::Rank);
    }
    if x.shape()[axis] == 0 {
        return Err(E::Length);
    }
    let y = x.map_axis(Axis(axis), |lane| {
        let (mut at, mut best) = (0, lane[0]);
        for (i, &v) in lane.iter().enumerate().skip(1) {
            #[allow(clippy::eq_op)]
            let (nan, had) = (v != v, best != best);
            let better = if max { v > best } else { v < best };
            if nan && (!had || last) || !had && (better || last && v == best) {
                (at, best) = (i, v);
            }
        }
        at as i64
    });
    Ok(y.insert_axis(Axis(axis)))
}

/// Running sums along `axis`, computed in `W` (a wider type) and narrowed once
/// each. `exclusive` leaves out the element itself, `reverse` runs from the end.
///
/// # Example
///
/// ```
/// use ndarray::arr1;
/// use ndarray::simd::running_sum;
///
/// let x = arr1(&[1.0f32, 2.0, 3.0]).into_dyn();
/// let y = running_sum(x.view(), 0, true, false, f64::from, |v| v as f32);
/// assert_eq!(y, Ok(arr1(&[0.0, 1.0, 3.0]).into_dyn()));
/// ```
pub fn running_sum<T: Copy, W: Copy + Default + Add<Output = W>>(
    x: ArrayViewD<'_, T>, axis: usize, exclusive: bool, reverse: bool, widen: impl Fn(T) -> W, narrow: impl Fn(W) -> T,
) -> Result<ArrayD<T>, E> {
    if axis >= x.ndim() {
        return Err(E::Rank);
    }
    let mut out = x.to_owned();
    for mut lane in out.lanes_mut(Axis(axis)) {
        if reverse {
            lane.invert_axis(Axis(0));
        }
        let mut sum = W::default();
        for v in lane {
            let next = sum + widen(*v);
            *v = narrow(if exclusive { sum } else { next });
            sum = next;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arr1, arr2, Array};

    fn count(shape: &[usize]) -> ArrayD<i64> {
        Array::from_iter(0..shape.iter().product::<usize>() as i64)
            .into_shape_with_order(IxDyn(shape))
            .unwrap()
    }

    #[test]
    fn tile_repeats_every_axis() {
        let x = count(&[2, 1, 3]);
        let y = tile(x.view().permuted_axes(IxDyn(&[2, 1, 0])), &[2, 3, 2]).unwrap();
        assert_eq!(y.shape(), [6, 3, 4]);
        for (i, &v) in y.indexed_iter() {
            assert_eq!(v, x[[i[2] % 2, 0, i[0] % 3]]);
        }
        assert_eq!(tile(x.view(), &[1, 0, 1]).unwrap().shape(), [2, 0, 3]);
    }

    #[test]
    fn triangle_at_every_diagonal() {
        let x = count(&[2, 4, 3]) + 1;
        for k in [-9, -2, -1, 0, 1, 2, 9, i64::MAX, i64::MIN] {
            for upper in [true, false] {
                for (i, &v) in triangle(x.view(), k, upper, 0).unwrap().indexed_iter() {
                    let d = i[2] as i64 - i[1] as i64;
                    let keep = if upper { d >= k } else { d <= k };
                    assert_eq!(v, if keep { x[&i] } else { 0 }, "{k} {upper} {i:?}");
                }
            }
        }
        assert_eq!(triangle(count(&[3]).view(), 0, true, 0), Err(E::Rank));
    }

    #[test]
    fn depth_and_space() {
        let x = count(&[2, 8, 2, 3]);
        let (d, c) = (depth_to_space(x.view(), 2, true).unwrap(), depth_to_space(x.view(), 2, false).unwrap());
        for (i, &v) in d.indexed_iter() {
            let block = i[2] % 2 * 2 + i[3] % 2;
            assert_eq!(v, x[[i[0], block * 2 + i[1], i[2] / 2, i[3] / 2]]);
            assert_eq!(c[&i], x[[i[0], i[1] * 4 + block, i[2] / 2, i[3] / 2]]);
        }
        assert_eq!(depth_to_space(x.view(), 3, true), Err(E::Length));
        assert_eq!(space_to_depth(x.view(), 2), Err(E::Length));
    }

    #[test]
    fn gather_nd_with_batches() {
        let x = count(&[2, 3, 4]);
        let at = arr2(&[[2], [-3]]).into_dyn();
        let y = gather_nd(x.view(), at.view(), 1).unwrap();
        assert_eq!(y, arr2(&[[8, 9, 10, 11], [12, 13, 14, 15]]).into_dyn());
        assert_eq!(gather_nd(x.view(), at.view(), 0).unwrap_err(), E::Index(2));
        let at = arr2(&[[1, 2, 3], [0, 0, 0]]).into_dyn();
        assert_eq!(gather_nd(x.view(), at.view(), 0).unwrap(), arr1(&[23, 0]).into_dyn());
    }

    #[test]
    fn scatters_check_their_indices() {
        let x = count(&[3, 3]);
        let (at, up) = (arr2(&[[0, -1]]).into_dyn(), arr2(&[[100, 200]]).into_dyn());
        let y = scatter_elements(x.view(), at.view(), up.view(), 0, |_, new| new).unwrap();
        assert_eq!(y, arr2(&[[100, 1, 2], [3, 4, 5], [6, 200, 8]]).into_dyn());
        let y = scatter_elements(x.view(), at.view(), up.view(), 1, i64::max).unwrap();
        assert_eq!(y, arr2(&[[100, 1, 200], [3, 4, 5], [6, 7, 8]]).into_dyn());
        let bad = arr2(&[[0, 3]]).into_dyn();
        assert_eq!(scatter_elements(x.view(), bad.view(), up.view(), 0, |_, n| n), Err(E::Index(3)));
        assert_eq!(scatter_nd(x.view(), bad.view(), arr1(&[1]).into_dyn().view(), |_, n| n), Err(E::Index(3)));
        assert_eq!(scatter_nd(x.view(), at.view(), up.view(), |_, n| n), Err(E::Length));
    }

    #[test]
    fn arg_extreme_ties_and_nan() {
        let f = f32::NAN;
        let arg = |xs: &[f32], max, last| arg_extreme(arr1(xs).into_dyn().view(), 0, max, last).unwrap()[[0]];
        assert_eq!([arg(&[2.0, 1.0, 1.0, 2.0], false, false), arg(&[2.0, 1.0, 1.0, 2.0], false, true)], [1, 2]);
        assert_eq!([arg(&[2.0, f, 3.0, f], true, false), arg(&[2.0, f, 3.0, f], true, true)], [1, 3]);
        assert_eq!(arg_extreme(count(&[2, 0]).view(), 1, true, false), Err(E::Length));
    }

    #[test]
    fn running_sum_in_four_ways() {
        let x = count(&[2, 3]);
        let run = |e, r| running_sum(x.view(), 1, e, r, |v| v, |v| v).unwrap();
        assert_eq!(run(false, false), arr2(&[[0, 1, 3], [3, 7, 12]]).into_dyn());
        assert_eq!(run(true, false), arr2(&[[0, 0, 1], [0, 3, 7]]).into_dyn());
        assert_eq!(run(false, true), arr2(&[[3, 3, 2], [12, 9, 5]]).into_dyn());
        assert_eq!(run(true, true), arr2(&[[3, 2, 0], [9, 5, 0]]).into_dyn());
    }

    #[test]
    fn picks() {
        let x = count(&[2, 3]);
        assert_eq!(nonzero(x.view(), |v| v % 2 == 1), arr2(&[[0, 1, 1], [1, 0, 2]]));
        assert_eq!(nonzero(x.view(), |_| false).shape(), [2, 0]);
        assert_eq!(compress(x.view(), arr1(&[false, true]).view(), 1).unwrap(), arr2(&[[1], [4]]).into_dyn());
        let y = one_hot(arr1(&[0i64, -4]).into_dyn().view(), 3, 0, 5, 6).unwrap();
        assert_eq!(y, arr2(&[[5, 6], [6, 6], [6, 6]]).into_dyn());
    }
}
