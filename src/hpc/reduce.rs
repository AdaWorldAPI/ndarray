//! Reductions over any set of axes: [`ReduceFn`] over BF16, F16 and f32.
//!
//! Every output is one fold over its elements where they lie. Nothing is copied
//! or allocated besides the result, and a chain of [`UnaryFn`] in front of the
//! fold (`x -> f(x) -> sum`) stays in the same register: no rounding to the
//! element type in between, one at the end.
//!
//! - **BF16 and F16** fold in f32 lanes. A product of two of them is exact there,
//!   so a sum of squares rounds only in its additions. Every 64 steps the lanes
//!   are added to an f64 total, so the error does not grow with the length: at
//!   most `2^-18` of the sum of the magnitudes. Where f32 overflows or
//!   underflows, the output is folded again in f64.
//! - **f32** folds in f64 lanes.
//!
//! The result does not depend on the layout or the CPU: how elements are grouped
//! follows from the shape and the axes alone.

use crate::hpc::unary::{exp, Lane, LaneElement, UnaryFn};
use crate::simd::{F32x16, F64x8};
use crate::{ArrayD, ArrayView1, ArrayViewD, Axis, IxDyn};

/// What a reduction computes.
///
/// # Example
///
/// ```
/// use ndarray::arr2;
/// use ndarray::simd::ReduceFn;
///
/// let x = arr2(&[[3.0f32, 4.0], [6.0, 8.0]]).into_dyn();
/// // The reduced axis stays, with length 1.
/// assert_eq!(ReduceFn::L2.apply(&[], x.view(), &[1]), arr2(&[[5.0f32], [10.0]]).into_dyn());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceFn {
    /// `Σ x`.
    Sum,
    /// `Σ x / n`; NaN over nothing.
    Mean,
    /// `Σ x^2`.
    SumSquare,
    /// `Σ |x|`.
    L1,
    /// `sqrt(Σ x^2)`.
    L2,
    /// `ln Σ x`.
    LogSum,
    /// `ln Σ e^x`, without overflow.
    LogSumExp,
    /// `Π x`.
    Prod,
    /// The largest; `-inf` over nothing, NaN if one is there.
    Max,
    /// The smallest; `+inf` over nothing, NaN if one is there.
    Min,
}

/// Steps before the lanes are added to the f64 total.
const FLUSH: usize = 64;

impl ReduceFn {
    /// Reduce over `axes`, each element taken through `map` first. The result has
    /// the rank of `x`, with length 1 along `axes`.
    ///
    /// # Panics
    ///
    /// Panics if an axis is out of range.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::arr1;
    /// use ndarray::hpc::quantized::BF16;
    /// use ndarray::simd::{ReduceFn, UnaryFn};
    ///
    /// // 3 * (1/3) with one rounding; BF16(1/3) * 3 would be 0.99609375.
    /// let x = arr1(&[3.0f32; 3]).mapv(BF16::from_f32_rounded).into_dyn();
    /// let y = ReduceFn::Sum.apply(&[UnaryFn::Reciprocal], x.view(), &[0]);
    /// assert_eq!(y[[0]].to_f32(), 1.0);
    /// ```
    pub fn apply<T: LaneElement>(self, map: &[UnaryFn], x: ArrayViewD<'_, T>, axes: &[usize]) -> ArrayD<T> {
        self.apply_wide(map, x, axes).mapv(T::nearest)
    }

    /// The same fold across several arrays instead of along one: element `i` of
    /// the result reduces element `i` of every operand. The operands broadcast
    /// against each other; `None` if they do not, or if there is none.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::{arr0, arr1};
    /// use ndarray::simd::ReduceFn;
    ///
    /// let (a, b) = (arr1(&[1.0f32, 5.0]).into_dyn(), arr0(3.0f32).into_dyn());
    /// assert_eq!(ReduceFn::Max.across(&[a.view(), b.view()]), Some(arr1(&[3.0, 5.0]).into_dyn()));
    /// ```
    pub fn across<T: LaneElement>(self, xs: &[ArrayViewD<'_, T>]) -> Option<ArrayD<T>> {
        if xs.is_empty() {
            return None;
        }
        let shape = xs
            .iter()
            .try_fold(Vec::new(), |s, x| broadcast_shape(&s, x.shape()))?;
        // A scalar is one lane of length 1.
        let lanes = if shape.is_empty() { vec![1] } else { shape.clone() };
        let views: Vec<_> = xs
            .iter()
            .map(|x| x.broadcast(IxDyn(&lanes)))
            .collect::<Option<_>>()?;
        let mut out = ArrayD::from_elem(IxDyn(&lanes), T::ZERO);
        let last = Axis(lanes.len() - 1);
        let mut rows: Vec<_> = views.iter().map(|v| v.lanes(last).into_iter()).collect();
        let mut row = Vec::with_capacity(rows.len());
        for mut out in out.lanes_mut(last) {
            row.clear();
            row.extend(rows.iter_mut().map(|r| r.next().expect("as many rows")));
            for at in (0..out.len()).step_by(16) {
                let len = (out.len() - at).min(16);
                let y = self.across_block(&row, at, len);
                for (o, y) in out.iter_mut().skip(at).zip(&y[..len]) {
                    *o = *y;
                }
            }
        }
        Some(
            out.into_shape_with_order(IxDyn(&shape))
                .expect("the same elements"),
        )
    }

    /// Elements `at..at + len` of every operand in `row`, folded lane by lane.
    #[inline(always)]
    fn across_block<T: LaneElement>(self, row: &[ArrayView1<'_, T>], at: usize, len: usize) -> [T; 16] {
        let mut top = [0.0; 16];
        if self == Self::LogSumExp {
            top = Self::Max
                .across_fold::<T, F32x16>(row, at, len, &top)
                .lanes();
        }
        let finish = |total: [f64; 16]| {
            core::array::from_fn(|i| match top[i].is_finite() {
                true => T::nearest(self.finish(total[i], top[i], row.len())),
                false => T::nearest(top[i]),
            })
        };
        // One element gains nothing from f32 lanes, so it is folded in f64.
        if T::HALF && len > 1 {
            let acc = self.across_fold::<T, F32x16>(row, at, len, &top);
            let total = acc.lanes();
            if total[..len].iter().all(|&v| self.trusts(v)) {
                return match self {
                    Self::Mean | Self::L2 | Self::LogSum | Self::LogSumExp => finish(total),
                    _ => T::store(acc),
                };
            }
        }
        finish(
            self.across_fold::<T, [F64x8; 2]>(row, at, len, &top)
                .lanes(),
        )
    }

    #[inline(always)]
    fn across_fold<T: LaneElement, R: Block>(
        self, row: &[ArrayView1<'_, T>], at: usize, len: usize, top: &[f64; 16],
    ) -> R {
        let top = R::from_lanes(top);
        row.iter().fold(R::splat(self.start()), |acc, x| {
            let v = R::widen(T::load(&read(x.slice(crate::s![at..at + len]))));
            self.step(acc, self.element_by(v, top), 16)
        })
    }

    /// The same before the rounding to `T`.
    pub(crate) fn apply_wide<T: LaneElement>(
        self, map: &[UnaryFn], x: ArrayViewD<'_, T>, axes: &[usize],
    ) -> ArrayD<f64> {
        let shape: Vec<usize> = (0..x.ndim())
            .map(|d| if axes.contains(&d) { 1 } else { x.shape()[d] })
            .collect();
        assert!(axes.iter().all(|&a| a < x.ndim()), "axes {axes:?} of a rank {} array", x.ndim());
        let n: usize = (0..x.ndim())
            .filter(|d| axes.contains(d))
            .map(|d| x.shape()[d])
            .product();
        let mut out = Vec::with_capacity(shape.iter().product());
        // Kept axes first, reduced ones last.
        let order: Vec<usize> = (0..x.ndim())
            .filter(|d| !axes.contains(d))
            .chain((0..x.ndim()).filter(|d| axes.contains(d)))
            .collect();
        let kept = (0..x.ndim()).filter(|d| !axes.contains(d)).count();
        let last_is_kept = x.ndim() > 0 && !axes.contains(&(x.ndim() - 1));
        let x = x.permuted_axes(IxDyn(&order));
        let outer = if last_is_kept { kept - 1 } else { kept };
        let mut index = vec![0; outer];
        if out.capacity() > 0 {
            loop {
                let mut sub = x.view();
                for &i in &index {
                    sub.index_axis_inplace(Axis(0), i);
                }
                if last_is_kept {
                    self.columns(map, sub, n, &mut out);
                } else {
                    out.push(self.row(map, sub, n));
                }
                // The next index, last axis fastest.
                let Some(d) = (0..outer).rev().find(|&d| index[d] + 1 < x.shape()[d]) else {
                    break;
                };
                index[d] += 1;
                index[d + 1..].fill(0);
            }
        }
        ArrayD::from_shape_vec(IxDyn(&shape), out).expect("one value per kept index")
    }

    /// One output: a fold over all of `x`, 16 elements per step in index order.
    fn row<T: LaneElement>(self, map: &[UnaryFn], x: ArrayViewD<'_, T>, n: usize) -> f64 {
        let top = if self == Self::LogSumExp {
            Self::Max.row(map, x.view(), n)
        } else {
            0.0
        };
        if !top.is_finite() {
            return top;
        }
        if T::HALF {
            let total = self.fold_row::<T, F32x16>(map, x.view(), top);
            if self.trusts(total) {
                return self.finish(total, top, n);
            }
        }
        self.finish(self.fold_row::<T, [F64x8; 2]>(map, x, top), top, n)
    }

    #[inline(always)]
    fn fold_row<T: LaneElement, R: Block>(self, map: &[UnaryFn], x: ArrayViewD<'_, T>, top: f64) -> f64 {
        let mut total = self.start();
        let mut acc = R::splat(self.start());
        let mut steps = 0;
        let mut step = |b: &[T; 16], len: usize| {
            let v = R::map(map, R::widen(T::load(b)));
            acc = self.step(acc, self.element(v, top), len);
            steps += 1;
            if steps % FLUSH == 0 {
                total = acc.lanes().iter().fold(total, |t, &v| self.merge(t, v));
                acc = R::splat(self.start());
            }
        };
        if let Some(x) = x.as_slice() {
            let (blocks, rest) = x.as_chunks::<16>();
            for b in blocks {
                step(b, 16);
            }
            if !rest.is_empty() {
                let mut b = [T::ZERO; 16];
                b[..rest.len()].copy_from_slice(rest);
                step(&b, rest.len());
            }
        } else {
            let (mut b, mut len) = ([T::ZERO; 16], 0);
            for &v in x {
                b[len] = v;
                len += 1;
                if len == 16 {
                    step(&b, 16);
                    len = 0;
                }
            }
            if len > 0 {
                step(&b, len);
            }
        }
        acc.lanes().iter().fold(total, |t, &v| self.merge(t, v))
    }

    /// One output per element of the first axis, which is the innermost axis of
    /// the array: 16 folds side by side, so memory is still read in order.
    fn columns<T: LaneElement>(self, map: &[UnaryFn], x: ArrayViewD<'_, T>, n: usize, out: &mut Vec<f64>) {
        let width = x.shape()[0];
        for at in (0..width).step_by(16) {
            let len = (width - at).min(16);
            let tile = x.slice_axis(Axis(0), crate::Slice::from(at..at + len));
            let mut top = [0.0; 16];
            if self == Self::LogSumExp {
                top = Self::Max.fold_columns::<T, [F64x8; 2]>(map, tile.view(), &top);
            }
            let mut total = [0.0; 16];
            let mut done = false;
            if T::HALF {
                total = self.fold_columns::<T, F32x16>(map, tile.view(), &top);
                done = total[..len].iter().all(|&v| self.trusts(v));
            }
            if !done {
                total = self.fold_columns::<T, [F64x8; 2]>(map, tile, &top);
            }
            out.extend((0..len).map(|i| match top[i].is_finite() {
                true => self.finish(total[i], top[i], n),
                false => top[i],
            }));
        }
    }

    #[inline(always)]
    fn fold_columns<T: LaneElement, R: Block>(
        self, map: &[UnaryFn], x: ArrayViewD<'_, T>, top: &[f64; 16],
    ) -> [f64; 16] {
        let mut total = [self.start(); 16];
        let mut acc = R::splat(self.start());
        let top = R::from_lanes(top);
        let mut flush = |acc: &mut R| {
            for (t, v) in total.iter_mut().zip(acc.lanes()) {
                *t = self.merge(*t, v);
            }
            *acc = R::splat(self.start());
        };
        for (steps, column) in x.lanes(Axis(0)).into_iter().enumerate() {
            let v = R::map(map, R::widen(T::load(&read(column))));
            acc = self.step(acc, self.element_by(v, top), 16);
            if steps % FLUSH == FLUSH - 1 {
                flush(&mut acc);
            }
        }
        flush(&mut acc);
        total
    }

    fn start(self) -> f64 {
        match self {
            Self::Prod => 1.0,
            Self::Max => f64::NEG_INFINITY,
            Self::Min => f64::INFINITY,
            _ => 0.0,
        }
    }

    #[inline(always)]
    fn element<R: Block>(self, v: R, top: f64) -> R {
        if self == Self::LogSumExp {
            v.exp_below(R::splat(top))
        } else {
            v
        }
    }

    #[inline(always)]
    fn element_by<R: Block>(self, v: R, top: R) -> R {
        if self == Self::LogSumExp {
            v.exp_below(top)
        } else {
            v
        }
    }

    /// `acc` with the first `len` lanes of `v` folded in.
    #[inline(always)]
    fn step<R: Block>(self, acc: R, v: R, len: usize) -> R {
        let next = acc.fold(self, v);
        if len == 16 {
            return next;
        }
        let (next, acc) = (next.lanes(), acc.lanes());
        R::from_lanes(&core::array::from_fn(|i| if i < len { next[i] } else { acc[i] }))
    }

    /// Two partial results into one.
    #[inline(always)]
    fn merge(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Prod => a * b,
            Self::Max if a > b || a.is_nan() => a,
            Self::Min if a < b || a.is_nan() => a,
            Self::Max | Self::Min => b,
            _ => a + b,
        }
    }

    /// Is a total folded in f32 free of overflow and underflow?
    fn trusts(self, total: f64) -> bool {
        match self {
            Self::Max | Self::Min | Self::LogSumExp => true,
            Self::Sum | Self::Mean | Self::L1 | Self::LogSum => total.is_finite(),
            // Lost bits of a tiny square or product.
            _ => total.is_finite() && total.abs() > 1.0e-30,
        }
    }

    fn finish(self, total: f64, top: f64, n: usize) -> f64 {
        match self {
            Self::Mean => total / n as f64,
            Self::L2 => total.sqrt(),
            Self::LogSum => total.ln(),
            Self::LogSumExp => top + total.ln(),
            _ => total,
        }
    }
}

/// The shape two shapes broadcast to.
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = long.to_vec();
    for (o, &s) in out[long.len() - short.len()..].iter_mut().zip(short) {
        match (*o, s) {
            (x, y) if x == y || y == 1 => {}
            (1, y) => *o = y,
            _ => return None,
        }
    }
    Some(out)
}

/// 16 elements of one lane, padded with zeros.
#[inline(always)]
fn read<T: LaneElement>(x: ArrayView1<'_, T>) -> [T; 16] {
    let mut b = [T::ZERO; 16];
    match x.as_slice() {
        Some(x) => b[..x.len()].copy_from_slice(x),
        None => b.iter_mut().zip(x).for_each(|(b, &v)| *b = v),
    }
    b
}

/// 16 lanes a fold runs on: one `F32x16`, or two `F64x8`.
trait Block: Copy {
    fn widen(v: F32x16) -> Self;
    fn splat(v: f64) -> Self;
    fn lanes(self) -> [f64; 16];
    fn from_lanes(v: &[f64; 16]) -> Self;
    fn map(chain: &[UnaryFn], v: Self) -> Self;
    fn fold(self, f: ReduceFn, v: Self) -> Self;
    /// `e^(self - top)`.
    fn exp_below(self, top: Self) -> Self;
}

impl Block for F32x16 {
    #[inline(always)]
    fn widen(v: F32x16) -> Self {
        v
    }
    #[inline(always)]
    fn splat(v: f64) -> Self {
        F32x16::splat(v as f32)
    }
    #[inline(always)]
    fn lanes(self) -> [f64; 16] {
        self.to_array().map(f64::from)
    }
    #[inline(always)]
    fn from_lanes(v: &[f64; 16]) -> Self {
        F32x16::from_array(v.map(|v| v as f32))
    }
    #[inline(always)]
    fn map(chain: &[UnaryFn], v: Self) -> Self {
        UnaryFn::through(chain, v)
    }
    #[inline(always)]
    fn fold(self, f: ReduceFn, v: Self) -> Self {
        fold(f, self, v)
    }
    #[inline(always)]
    fn exp_below(self, top: Self) -> Self {
        exp(self - top, Self::splat(0.0))
    }
}

impl Block for [F64x8; 2] {
    #[inline(always)]
    fn widen(v: F32x16) -> Self {
        let v = v.to_array();
        [0, 8].map(|at| F64x8::from_array(core::array::from_fn(|i| f64::from(v[at + i]))))
    }
    #[inline(always)]
    fn splat(v: f64) -> Self {
        [F64x8::splat(v); 2]
    }
    #[inline(always)]
    fn lanes(self) -> [f64; 16] {
        let [a, b] = self.map(F64x8::to_array);
        core::array::from_fn(|i| if i < 8 { a[i] } else { b[i - 8] })
    }
    #[inline(always)]
    fn from_lanes(v: &[f64; 16]) -> Self {
        [0, 8].map(|at| F64x8::from_slice(&v[at..at + 8]))
    }
    #[inline(always)]
    fn map(chain: &[UnaryFn], v: Self) -> Self {
        v.map(|v| UnaryFn::through(chain, v))
    }
    #[inline(always)]
    fn fold(self, f: ReduceFn, v: Self) -> Self {
        [fold(f, self[0], v[0]), fold(f, self[1], v[1])]
    }
    #[inline(always)]
    fn exp_below(self, top: Self) -> Self {
        [0, 1].map(|i| exp(self[i] - top[i], F64x8::splat(0.0)))
    }
}

#[inline(always)]
fn fold<V: Lane>(f: ReduceFn, acc: V, v: V) -> V {
    match f {
        ReduceFn::Sum | ReduceFn::Mean | ReduceFn::LogSum | ReduceFn::LogSumExp => acc + v,
        ReduceFn::SumSquare | ReduceFn::L2 => v.mul_add(v, acc),
        ReduceFn::L1 => acc + v.abs(),
        ReduceFn::Prod => acc * v,
        // NaN wins: where `v` is one, take it; where `acc` is one, keep it.
        ReduceFn::Max => acc.or_nan(v.or_nan(acc.lt(v, v, acc))),
        ReduceFn::Min => acc.or_nan(v.or_nan(v.lt(acc, v, acc))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hpc::quantized::{BF16, F16};
    use crate::{arr1, arr2, s};
    use ReduceFn::*;

    const ALL: [ReduceFn; 10] = [Sum, Mean, SumSquare, L1, L2, LogSum, LogSumExp, Prod, Max, Min];

    fn noise(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as f32 / 16_777_216.0 * 4.0 - 1.0
    }

    /// The definition, one f64 step per element.
    fn plain(f: ReduceFn, xs: &[f64]) -> f64 {
        let n = xs.len() as f64;
        let sum = |g: fn(f64) -> f64| xs.iter().map(|&v| g(v)).sum::<f64>();
        match f {
            Sum => sum(|v| v),
            Mean => sum(|v| v) / n,
            SumSquare => sum(|v| v * v),
            L1 => sum(f64::abs),
            L2 => sum(|v| v * v).sqrt(),
            LogSum => sum(|v| v).ln(),
            LogSumExp => sum(f64::exp).ln(),
            Prod => xs.iter().product(),
            Max => xs.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
            Min => xs.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        }
    }

    fn against_the_definition<T: LaneElement>(from: fn(f32) -> T, to: fn(T) -> f32, step: f64) {
        let mut seed = 7;
        for (shape, stride) in [([7, 33, 19], 1), ([40, 3, 65], 1), ([9, 34, 40], 2)] {
            let x = ArrayD::from_shape_simple_fn(IxDyn(&shape), || from(noise(&mut seed)));
            let x = x.slice(s![.., ..;stride, ..;-stride]).into_dyn();
            for bits in 0..8usize {
                let axes: Vec<usize> = (0..3).filter(|d| bits >> d & 1 == 1).collect();
                for f in ALL {
                    let y = f.apply(&[], x.view(), &axes);
                    for (i, &got) in y.indexed_iter() {
                        let mut group = x.view();
                        for d in 0..3 {
                            if !axes.contains(&d) {
                                group.slice_axis_inplace(Axis(d), (i[d]..i[d] + 1).into());
                            }
                        }
                        let xs: Vec<f64> = group.iter().map(|&v| f64::from(to(v))).collect();
                        let want = plain(f, &xs);
                        let got = f64::from(to(got));
                        let size = if matches!(f, Sum | Mean) {
                            plain(L1, &xs) / if f == Mean { xs.len() as f64 } else { 1.0 }
                        } else {
                            want.abs()
                        };
                        let off = (got - want).abs();
                        let ok = got.is_nan() && want.is_nan()
                            || got == f64::from(to(T::nearest(want)))
                            || off <= step * want.abs() + 4.0e-6 * size + 6.0e-8;
                        assert!(ok, "{f:?} over {axes:?} of {shape:?} at {i:?}: {got}, not {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn f32_reductions() {
        against_the_definition::<f32>(|v| v, |v| v, 6.0e-8);
    }

    #[test]
    fn bf16_reductions() {
        against_the_definition(BF16::from_f32_rounded, BF16::to_f32, 1.0 / 256.0);
    }

    #[test]
    fn f16_reductions() {
        against_the_definition(F16::from_f32_rounded, F16::to_f32, 1.0 / 2048.0);
    }

    /// Squares and sums that leave the f32 range come back in f64.
    #[test]
    fn bf16_overflow_is_folded_again() {
        let one = |f: ReduceFn, xs: &[f32], axes| {
            let x = arr2(&[[xs[0]], [xs[1]]])
                .mapv(BF16::from_f32_rounded)
                .into_dyn();
            f.apply(&[], x.view(), axes)[[0, 0]].to_f32()
        };
        let near = |a: f32, b: f32| (a / b - 1.0).abs() < 0.01;
        for axes in [&[0][..], &[0, 1]] {
            assert!(near(one(L2, &[3.0e30, 4.0e30], axes), 5.0e30));
            assert!(near(one(L2, &[3.0e-30, 4.0e-30], axes), 5.0e-30));
            assert!(near(one(Mean, &[3.0e38, 3.0e38], axes), 3.0e38));
        }
    }

    #[test]
    fn specials_and_nothing() {
        let r = |f: ReduceFn, xs: &[f32]| f.apply(&[], arr1(xs).into_dyn().view(), &[0])[[0]];
        assert!(r(Max, &[1.0, f32::NAN, 2.0]).is_nan() && r(Min, &[f32::NAN, 2.0]).is_nan());
        assert_eq!(r(LogSumExp, &[1000.0, 1000.0]), 1000.0 + core::f32::consts::LN_2);
        assert_eq!(r(LogSumExp, &[f32::NEG_INFINITY; 3]), f32::NEG_INFINITY);
        assert_eq!((r(Sum, &[]), r(Prod, &[]), r(L2, &[])), (0.0, 1.0, 0.0));
        assert_eq!(
            (r(Max, &[]), r(LogSumExp, &[]), r(LogSum, &[])),
            (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY)
        );
        assert!(r(Mean, &[]).is_nan());
        assert_eq!(
            Sum.apply(&[], ArrayD::<f32>::zeros(IxDyn(&[0, 3])).view(), &[1])
                .shape(),
            [0, 1]
        );
        let scalar = ArrayD::from_elem(IxDyn(&[]), 3.0f32);
        assert_eq!(SumSquare.apply(&[], scalar.view(), &[]), ArrayD::from_elem(IxDyn(&[]), 9.0));
    }

    /// The same shape and axes give the same bits in any layout.
    #[test]
    fn layout_does_not_matter() {
        let mut seed = 3;
        let x = crate::Array2::from_shape_simple_fn((70, 41), || noise(&mut seed));
        let mut f_order = crate::Array2::zeros(crate::ShapeBuilder::f((70, 41)));
        f_order.assign(&x);
        for f in ALL {
            for axes in [&[0][..], &[1], &[0, 1]] {
                let (a, b) = (f.apply(&[], x.view().into_dyn(), axes), f.apply(&[], f_order.view().into_dyn(), axes));
                assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()), "{f:?} {axes:?}");
            }
        }
    }

    #[test]
    fn across_broadcasts_and_reduces() {
        let mut seed = 11;
        let mut array = |shape: &[usize]| ArrayD::from_shape_simple_fn(IxDyn(shape), || noise(&mut seed));
        let (a, b, c) = (array(&[4, 1, 21]), array(&[3, 1]), array(&[]));
        for f in ALL {
            let y = f.across(&[a.view(), b.view(), c.view()]).unwrap();
            assert_eq!(y.shape(), [4, 3, 21]);
            for (i, &got) in y.indexed_iter() {
                let want = plain(f, &[a[[i[0], 0, i[2]]], b[[i[1], 0]], c[[]]].map(f64::from)) as f32;
                // `top + ln Σ e^(x - top)` rounds differently from `ln Σ e^x`.
                let off = if f == LogSumExp { 3.0e-7 } else { 0.0 };
                assert!((got - want).abs() <= off || got.is_nan() && want.is_nan(), "{f:?}: {got}, not {want}");
            }
        }
        assert_eq!(Mean.across(&[c.view(), c.view()]).unwrap()[[]], c[[]]);
        assert_eq!(Sum.across(&[a.view(), array(&[2, 21]).view(), array(&[3, 1]).view()]), None);
        assert_eq!(Sum.across::<f32>(&[]), None);
        let nan = ArrayD::from_elem(IxDyn(&[2]), f32::NAN);
        assert!(Max
            .across(&[nan.view(), c.view()])
            .unwrap()
            .iter()
            .all(|v| v.is_nan()));
    }

    /// `across` gives what `apply` gives over a stacked axis, where f32 lanes
    /// overflow or underflow too, for a scalar as for a block.
    #[test]
    fn across_equals_apply_at_the_ends_of_the_range() {
        fn check<T: LaneElement>(from: fn(f32) -> T, to: fn(T) -> f32, pairs: &[(f32, f32)]) {
            for shape in [&[][..], &[1], &[21]] {
                for f in ALL {
                    // The lanes of one block hold different pairs.
                    let one = |first: bool| {
                        let mut next = pairs.iter().cycle();
                        ArrayD::from_shape_simple_fn(IxDyn(shape), || {
                            let &(a, b) = next.next().unwrap();
                            from(if first { a } else { b })
                        })
                    };
                    let (a, b) = (one(true), one(false));
                    let y = f.across(&[a.view(), b.view()]).unwrap();
                    assert_eq!(y.shape(), shape);
                    for ((&a, &b), &y) in a.iter().zip(&b).zip(&y) {
                        let (a, b, y) = (to(a), to(b), to(y));
                        let x = arr1(&[from(a), from(b)]).into_dyn();
                        let want = to(f.apply(&[], x.view(), &[0])[[0]]);
                        assert!(y == want || y.is_nan() && want.is_nan(), "{f:?} of {a}, {b}: {y}, not {want}");
                    }
                }
            }
        }
        let pairs = [
            (0.0, 0.0),
            (3.0e30, 4.0e30),
            (3.0e-30, 4.0e-30),
            (3.0e38, 3.0e38),
            (1000.0, 1000.0),
            (f32::NEG_INFINITY, f32::NEG_INFINITY),
            (f32::INFINITY, 1.0),
            (f32::NAN, 1.0),
            (-2.0, 5.0),
        ];
        for one in pairs {
            check(BF16::from_f32_rounded, BF16::to_f32, &[one]);
        }
        check(BF16::from_f32_rounded, BF16::to_f32, &pairs);
        check(F16::from_f32_rounded, F16::to_f32, &pairs);
        check(|v| v, |v| v, &pairs);

        let bf = |v: f32| ArrayD::from_elem(IxDyn(&[2]), BF16::from_f32_rounded(v));
        let near = |f: ReduceFn, a: f32, b: f32, want: f32| {
            let y = f.across(&[bf(a).view(), bf(b).view()]).unwrap()[[0]].to_f32();
            assert!((y / want - 1.0).abs() < 0.01, "{f:?} of {a}, {b}: {y}, not {want}");
        };
        near(LogSumExp, 0.0, 0.0, core::f32::consts::LN_2);
        near(L2, 3.0e30, 4.0e30, 5.0e30);
        near(Mean, 3.0e38, 3.0e38, 3.0e38);
    }

    /// f32 would lose the 1.
    #[test]
    fn across_folds_one_element_in_f64() {
        for shape in [&[][..], &[1]] {
            let x = [16_777_216.0f32, 1.0, -16_777_216.0]
                .map(|v| ArrayD::from_elem(IxDyn(shape), BF16::from_f32_rounded(v)));
            let y = Sum.across(&[x[0].view(), x[1].view(), x[2].view()]);
            assert_eq!(y, Some(ArrayD::from_elem(IxDyn(shape), BF16::from_f32_rounded(1.0))));
        }
    }

    #[test]
    fn a_map_runs_before_the_fold() {
        let x = crate::Array1::linspace(-2.0f32..=2.0, 100).into_dyn();
        let g = [UnaryFn::Elu { alpha: 1.0 }, UnaryFn::Gelu];
        let mut y = x.clone();
        UnaryFn::apply_chain(&g, x.view(), y.view_mut());
        let (one, two) = (L2.apply(&g, x.view(), &[0])[[0]], L2.apply(&[], y.view(), &[0])[[0]]);
        assert!((one - two).abs() < 1.0e-5);
    }
}
