//! f32 matrix product that keeps every product bit: [`gemm_f32_wide`].
//!
//! `backend::gemm_f32` and [`crate::simd::matmul_f32_batched`] accumulate in
//! f32, so they round at each of the `k` steps. Here the running sum is f64 and
//! the result is narrowed to f32 once, at the end.
//!
//! The product of two f32 values has at most 48 significant bits and an
//! exponent within f64's normal range, so it is **exact** in f64. Two things follow:
//!
//! - Only the additions round, at f64 precision, in ascending `k`.
//! - `fma(a, b, acc)` and `acc + a * b` are the same number, so the result does
//!   not depend on whether the target has a fused instruction. It is
//!   bit-identical on every backend (NaN payloads aside).
//!
//! Operands are strided views: a transpose is `.t()`, a broadcast bias is
//! `.broadcast(..)` (stride 0), and neither copies. The only scratch is a fixed
//! stack panel; the kernel allocates nothing.

use crate::simd::{mul_add_f64, F64x8, PREFERRED_F64_LANES};
use crate::{s, ArrayView1, ArrayView2, ArrayView3, ArrayViewMut2, ArrayViewMut3, Axis};

/// Registers per row of the kernel. Three where an [`F64x8`] is one register,
/// one where it is several, so the sums stay in registers. These constants
/// change speed only: every element runs the same operations in any layout.
const W: usize = if PREFERRED_F64_LANES >= 8 { 3 } else { 1 };
/// Columns per panel.
const NR: usize = 8 * W;
/// Rows held in registers together.
const MR: usize = if PREFERRED_F64_LANES >= 8 { 8 } else { 6 };
/// Depth of one packed panel, so that it stays in the first-level cache.
const KC: usize = 128;
/// Rows accumulated against one packing of a panel; a multiple of `MR`.
const MC: usize = 96;
/// The kernel's working memory. On a 64-byte boundary, so that no register
/// load spans two cache lines (measured: up to twice as slow when they do).
#[repr(C, align(64))]
pub(crate) struct Scratch {
    /// Widened columns of `b`: `panel[p][j]`.
    panel: [[f64; NR]; KC],
    /// Running sums: `acc[i][j]`.
    acc: [[f64; NR]; MC],
    /// Widened rows of `a`.
    rows: [[f64; KC]; MR],
}

impl Scratch {
    pub(crate) const fn new() -> Self {
        Self {
            panel: [[0.0; NR]; KC],
            acc: [[0.0; NR]; MC],
            rows: [[0.0; KC]; MR],
        }
    }
}

/// What the kernel reads and writes: f32, or f64 for an intermediate result.
pub(crate) trait Element: Copy + Default {
    /// The same value in f64.
    fn wide(self) -> f64;
    /// The nearest value of this type.
    fn narrow(v: f64) -> Self;
}

impl Element for f32 {
    #[inline(always)]
    fn wide(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn narrow(v: f64) -> Self {
        v as f32
    }
}

impl Element for f64 {
    #[inline(always)]
    fn wide(self) -> f64 {
        self
    }
    #[inline(always)]
    fn narrow(v: f64) -> Self {
        v
    }
}

/// `out = alpha * (a · b) + beta * c`, all f32, with exact products.
///
/// Element `(i, j)` is computed as `s = Σ_p a[i,p] * b[p,j]` in f64 over
/// ascending `p`, then `fma(alpha, s, beta * c[i,j])`, then one narrowing to
/// f32. `beta * c[i,j]` is exact in f64, and `+0.0` where `c` is not read.
///
/// `c` is not read when it is `None` or when `beta == 0`. `alpha == 0` does not
/// skip the product, so NaN and infinity in `a` or `b` still propagate. With
/// `k == 0` the sum is `+0.0`.
///
/// # Panics
///
/// Panics unless `a` is `(m, k)`, `b` is `(k, n)`, and `out` and `c` are `(m, n)`.
///
/// # Example
///
/// ```
/// use ndarray::{arr1, arr2, Array2};
/// use ndarray::simd::gemm_f32_wide;
///
/// let a = arr2(&[[1.0f32, 2.0], [3.0, 4.0]]);
/// let w = arr2(&[[1.0f32, 0.0], [0.0, 1.0], [1.0, 1.0]]);
/// let bias = arr1(&[10.0f32, 20.0, 30.0]);
/// let mut out = Array2::<f32>::zeros((2, 3));
/// // A transposed weight and a broadcast bias, both without a copy.
/// let c = bias.broadcast((2, 3)).unwrap();
/// gemm_f32_wide(1.0, a.view(), w.t(), 1.0, Some(c), out.view_mut());
/// assert_eq!(out, arr2(&[[11.0f32, 22.0, 33.0], [13.0, 24.0, 37.0]]));
/// ```
pub fn gemm_f32_wide(
    alpha: f32, a: ArrayView2<'_, f32>, b: ArrayView2<'_, f32>, beta: f32, c: Option<ArrayView2<'_, f32>>,
    out: ArrayViewMut2<'_, f32>,
) {
    let (m, k) = a.dim();
    let (kb, n) = b.dim();
    assert_eq!(k, kb, "a is {m}x{k} but b is {kb}x{n}");
    assert_eq!(out.dim(), (m, n), "out has the wrong shape");
    let c = c.filter(|_| beta != 0.0);
    if let Some(c) = &c {
        assert_eq!(c.dim(), (m, n), "c has the wrong shape");
    }
    product(f64::from(alpha), a, b, f64::from(beta), c, out, &mut Scratch::new());
}

/// `out[i] = lhs[i] · rhs[i]` over a leading batch axis, with the arithmetic of
/// [`gemm_f32_wide`]: shapes `[b, m, k] × [b, k, n] → [b, m, n]`. A `rhs` with
/// batch size 1 is shared by every `lhs[i]`.
///
/// # Panics
///
/// Panics if the shapes do not fit together as above.
///
/// # Example
///
/// ```
/// use ndarray::{arr3, Array3};
/// use ndarray::simd::matmul_f32_batched_wide;
///
/// let a = arr3(&[[[1.0f32, 2.0]], [[3.0, 4.0]]]);
/// let shared = arr3(&[[[1.0f32, 0.0], [1.0, 1.0]]]);
/// let mut out = Array3::<f32>::zeros((2, 1, 2));
/// matmul_f32_batched_wide(a.view(), shared.view(), out.view_mut());
/// assert_eq!(out, arr3(&[[[3.0f32, 2.0]], [[7.0, 4.0]]]));
/// ```
pub fn matmul_f32_batched_wide(lhs: ArrayView3<'_, f32>, rhs: ArrayView3<'_, f32>, mut out: ArrayViewMut3<'_, f32>) {
    let ((b, m, k), (rb, kr, n)) = (lhs.dim(), rhs.dim());
    assert_eq!(k, kr, "lhs is {m}x{k} but rhs is {kr}x{n}");
    assert!(rb == b || rb == 1, "batch sizes {b} and {rb} do not agree");
    assert_eq!(out.dim(), (b, m, n), "out has the wrong shape");
    let mut scratch = Scratch::new();
    for i in 0..b {
        let r = rhs.index_axis(Axis(0), if rb == 1 { 0 } else { i });
        product(1.0, lhs.index_axis(Axis(0), i), r, 0.0, None, out.index_axis_mut(Axis(0), i), &mut scratch);
    }
}

/// The product itself, on checked shapes.
pub(crate) fn product<A: Element, B: Element, O: Element>(
    alpha: f64, a: ArrayView2<'_, A>, b: ArrayView2<'_, B>, beta: f64, c: Option<ArrayView2<'_, f32>>,
    mut out: ArrayViewMut2<'_, O>, scratch: &mut Scratch,
) {
    let ((m, k), n) = (a.dim(), b.ncols());
    let Scratch { panel, acc, rows } = scratch;
    for j0 in (0..n).step_by(NR) {
        let jb = NR.min(n - j0);
        for i0 in (0..m).step_by(MC) {
            let ib = MC.min(m - i0);
            acc[..ib].fill([0.0; NR]);
            for p0 in (0..k).step_by(KC) {
                let pb = KC.min(k - p0);
                pack(&b, p0, j0, jb, &mut panel[..pb]);
                let (panel, acc) = (&panel[..pb], &mut acc[..ib]);
                match jb.div_ceil(8) {
                    1 => tile::<A, 1>(&a, i0, p0, panel, acc, rows),
                    2 => tile::<A, 2>(&a, i0, p0, panel, acc, rows),
                    _ => tile::<A, W>(&a, i0, p0, panel, acc, rows),
                }
            }
            for (i, row) in acc[..ib].iter().enumerate() {
                let mut dst = out.slice_mut(s![i0 + i, j0..j0 + jb]);
                match &c {
                    Some(c) => {
                        let c = c.slice(s![i0 + i, j0..j0 + jb]);
                        for ((d, &s), &c) in dst.iter_mut().zip(row).zip(c) {
                            *d = O::narrow(mul_add_f64(alpha, s, beta * f64::from(c)));
                        }
                    }
                    None => {
                        for (d, &s) in dst.iter_mut().zip(row) {
                            *d = O::narrow(alpha * s + 0.0);
                        }
                    }
                }
            }
        }
    }
}

/// Widen `b[p0.., j0..j0 + jb]` into the panel, along whichever direction of
/// `b` is contiguous. Lanes past `jb` are left as they were; their sums are
/// never read.
#[inline(always)]
fn pack<T: Element>(b: &ArrayView2<'_, T>, p0: usize, j0: usize, jb: usize, panel: &mut [[f64; NR]]) {
    if jb == NR && b.strides()[1] == 1 {
        for (p, dst) in panel.iter_mut().enumerate() {
            widen(b.row(p0 + p), j0, dst);
        }
        return;
    }
    for j in 0..jb {
        let col = b.column(j0 + j);
        match col.as_slice() {
            Some(col) => {
                for (dst, &v) in panel.iter_mut().zip(&col[p0..]) {
                    dst[j] = v.wide();
                }
            }
            None => {
                for (p, dst) in panel.iter_mut().enumerate() {
                    dst[j] = col[p0 + p].wide();
                }
            }
        }
    }
}

/// `dst[t] = src[at + t]`, widened (exact).
#[inline(always)]
fn widen<T: Element>(src: ArrayView1<'_, T>, at: usize, dst: &mut [f64]) {
    match src.as_slice() {
        Some(src) => {
            for (d, &v) in dst.iter_mut().zip(&src[at..]) {
                *d = v.wide();
            }
        }
        None => {
            for (t, d) in dst.iter_mut().enumerate() {
                *d = src[at + t].wide();
            }
        }
    }
}

/// Add one panel's products to `acc`, for its first `8 * V` columns.
#[inline(always)]
fn tile<T: Element, const V: usize>(
    a: &ArrayView2<'_, T>, i0: usize, p0: usize, panel: &[[f64; NR]], acc: &mut [[f64; NR]], rows: &mut [[f64; KC]; MR],
) {
    let mut i = 0;
    while i + MR <= acc.len() {
        accumulate::<T, V, MR>(a, i0 + i, p0, panel, &mut acc[i..], rows);
        i += MR;
    }
    while i + 2 <= acc.len() {
        accumulate::<T, V, 2>(a, i0 + i, p0, panel, &mut acc[i..], rows);
        i += 2;
    }
    if i < acc.len() {
        accumulate::<T, V, 1>(a, i0 + i, p0, panel, &mut acc[i..], rows);
    }
}

/// `acc[r] += Σ_p a[i + r, p0 + p] * panel[p]` for `R` rows.
#[inline(always)]
fn accumulate<T: Element, const V: usize, const R: usize>(
    a: &ArrayView2<'_, T>, i: usize, p0: usize, panel: &[[f64; NR]], acc: &mut [[f64; NR]], rows: &mut [[f64; KC]; MR],
) {
    // Widened once, ahead of the loop, so each step broadcasts from memory.
    for (r, dst) in rows[..R].iter_mut().enumerate() {
        widen(a.row(i + r), p0, &mut dst[..panel.len()]);
    }
    let rows = rows.first_chunk().expect("R <= MR");
    let acc = acc.first_chunk_mut().expect("R rows are left");
    kernel::<V, R>(rows, panel, acc);
}

/// `acc[r] += Σ_p rows[r][p] * panel[p]`, the sums staying in registers for the
/// whole panel. All f64, and compiled once for every element type.
#[inline(never)]
fn kernel<const V: usize, const R: usize>(rows: &[[f64; KC]; R], panel: &[[f64; NR]], acc: &mut [[f64; NR]; R]) {
    let mut sum: [[F64x8; V]; R] =
        core::array::from_fn(|r| core::array::from_fn(|v| F64x8::from_slice(&acc[r][8 * v..])));
    for (p, col) in panel.iter().enumerate().take(KC) {
        let vb: [F64x8; V] = core::array::from_fn(|v| F64x8::from_slice(&col[8 * v..]));
        for (sum, row) in sum.iter_mut().zip(rows) {
            let va = F64x8::splat(row[p]);
            for (s, &vb) in sum.iter_mut().zip(&vb) {
                *s = va.mul_add(vb, *s);
            }
        }
    }
    for (sum, dst) in sum.iter().zip(acc) {
        for (v, s) in sum.iter().enumerate() {
            s.copy_to_slice(&mut dst[8 * v..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Array2, Array3};

    /// f32 with a full mantissa and a spread of exponents.
    fn rnd(seed: u64) -> f32 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let sign = ((z >> 63) as u32) << 31;
        let exp = (117 + (z >> 32) as u32 % 20) << 23;
        f32::from_bits(sign | exp | (z as u32 & 0x007F_FFFF))
    }

    fn mat(m: usize, n: usize, stream: u64) -> Array2<f32> {
        Array2::from_shape_fn((m, n), |(i, j)| rnd(stream ^ (i * 100_003 + j) as u64))
    }

    /// The documented sequence, unfused and scalar.
    fn reference(
        alpha: f32, a: ArrayView2<'_, f32>, b: ArrayView2<'_, f32>, beta: f32, c: Option<ArrayView2<'_, f32>>,
    ) -> Array2<f32> {
        Array2::from_shape_fn((a.nrows(), b.ncols()), |(i, j)| {
            let mut s = 0.0f64;
            for p in 0..a.ncols() {
                s += f64::from(a[(i, p)]) * f64::from(b[(p, j)]);
            }
            let t = c.map_or(0.0, |c| f64::from(beta) * f64::from(c[(i, j)]));
            f64::from(alpha).mul_add(s, t) as f32
        })
    }

    fn bits(x: &Array2<f32>) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn every_layout_equals_the_scalar_reference_bit_for_bit() {
        let shapes = [
            (1, 1, 1),
            (1, 8, 300),
            (5, 7, 3),
            (6, 8, 256),
            (7, 9, 257),
            (13, 17, 31),
            (97, 10, 40),
            (100, 23, 520),
            (203, 101, 90),
        ];
        for (m, n, k) in shapes {
            let (a, b) = (mat(m, k, 1), mat(k, n, 2));
            let (at, bt) = (mat(k, m, 3), mat(n, k, 4));
            let c = mat(m, n, 5);
            for (a, b) in [(a.view(), b.view()), (at.t(), b.view()), (a.view(), bt.t()), (at.t(), bt.t())] {
                for (alpha, beta, c) in [(1.0, 1.0, None), (1.0, 1.0, Some(c.view())), (0.3, -0.7, Some(c.view()))] {
                    let mut out = Array2::from_elem((m, n), f32::NAN);
                    gemm_f32_wide(alpha, a, b, beta, c, out.view_mut());
                    assert_eq!(bits(&out), bits(&reference(alpha, a, b, beta, c)), "{m}x{n}x{k}");
                }
            }
        }
    }

    #[test]
    fn strided_and_broadcast_operands_are_read_in_place() {
        let (a, b) = (mat(18, 40, 6), mat(20, 22, 7));
        let (a, b) = (a.slice(s![..;2, ..;-2]), b.slice(s![.., ..;2]));
        let bias = mat(1, 11, 8);
        let c = bias.broadcast((9, 11)).unwrap();
        let mut whole = Array2::zeros((9, 22));
        gemm_f32_wide(1.0, a, b, 1.0, Some(c), whole.slice_mut(s![.., ..;2]));
        let got = whole.slice(s![.., ..;2]).to_owned();
        assert_eq!(bits(&got), bits(&reference(1.0, a, b, 1.0, Some(c))));
        assert!(whole.slice(s![.., 1..;2]).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn batches_equal_their_single_products_bit_for_bit() {
        let make = |b, m, n, stream: u64| {
            Array3::from_shape_fn((b, m, n), |(i, j, l)| rnd(stream ^ (i * 7_000_003 + j * 10_007 + l) as u64))
        };
        for (b, m, k, n) in [(5, 40, 130, 70), (1, 203, 90, 100), (12, 3, 4, 5)] {
            let lhs = make(b, m, k, 9);
            for rhs in [make(b, k, n, 10), make(1, k, n, 11)] {
                let mut out = Array3::from_elem((b, m, n), f32::NAN);
                matmul_f32_batched_wide(lhs.view(), rhs.view(), out.view_mut());
                for i in 0..b {
                    let r = rhs.index_axis(Axis(0), i % rhs.dim().0);
                    let want = reference(1.0, lhs.index_axis(Axis(0), i), r, 0.0, None);
                    assert_eq!(bits(&out.index_axis(Axis(0), i).to_owned()), bits(&want));
                }
            }
        }
    }

    /// 1e8 + 1 is not an f32, so an f32 running sum loses the ones.
    #[test]
    fn small_terms_survive_cancellation() {
        let a = Array2::from_shape_vec((1, 4), vec![1e8f32, 1.0, 1.0, -1e8]).unwrap();
        let mut out = Array2::zeros((1, 1));
        gemm_f32_wide(1.0, a.view(), Array2::ones((4, 1)).view(), 0.0, None, out.view_mut());
        assert_eq!(out[(0, 0)], 2.0);
        assert_eq!(a.iter().sum::<f32>(), 0.0);
    }

    #[test]
    fn edges() {
        let nan = Array2::from_elem((2, 3), f32::NAN);
        let mut out = nan.clone();
        // k == 0: only the bias term; beta == 0: c is not read.
        let (a, b) = (Array2::zeros((2, 0)), Array2::zeros((0, 3)));
        gemm_f32_wide(1.0, a.view(), b.view(), 2.0, Some(Array2::ones((2, 3)).view()), out.view_mut());
        assert!(out.iter().all(|&v| v == 2.0));
        gemm_f32_wide(1.0, a.view(), b.view(), 0.0, Some(nan.view()), out.view_mut());
        assert!(out.iter().all(|&v| v.to_bits() == 0));
        // A zero sum stays +0.0 under a negative alpha, as `fma(alpha, s, 0.0)` gives.
        gemm_f32_wide(-1.0, a.view(), b.view(), 1.0, None, out.view_mut());
        assert!(out.iter().all(|&v| v.to_bits() == 0));
        // alpha == 0 still propagates a NaN operand.
        let one = Array2::ones((3, 3));
        gemm_f32_wide(0.0, nan.view(), one.view(), 0.0, None, out.view_mut());
        assert!(out.iter().all(|v| v.is_nan()));
    }

    #[test]
    #[should_panic(expected = "a is 2x3 but b is 4x2")]
    fn mismatched_inner_dimension_panics() {
        let (a, b) = (Array2::zeros((2, 3)), Array2::zeros((4, 2)));
        gemm_f32_wide(1.0, a.view(), b.view(), 0.0, None, Array2::zeros((2, 2)).view_mut());
    }
}
