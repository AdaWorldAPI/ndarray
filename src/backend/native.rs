//! SIMD dispatch, fixed at compile time.
//!
//! `TIER` is a constant chosen from the build's target features; there is
//! no runtime CPU detection here.
//! Every function is one line: `dispatch!(name(args) -> ret);`
//! Adding a new function = adding one line. That's it.
//!
//! Tiers: AVX-512 → AVX2+FMA → Scalar

#![allow(clippy::too_many_arguments)]

// ─── Tier: fixed at compile time ───────────────────────────────────

// A build constructs exactly one variant, so without `dead_code` allowance the
// `-D warnings` build fails on i686 with `variants Avx512 and Avx2 are
// never constructed`.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq)]
enum Tier {
    Avx512,
    Avx2,
    Scalar,
}

/// The GEMM tier this build targets, fixed at compile time: the AVX-512
/// kernels exist in builds that target AVX-512F, the AVX2 kernels in builds
/// that target AVX2 + FMA, and everything else runs the scalar loops.
const TIER: Tier = if cfg!(all(target_arch = "x86_64", target_feature = "avx512f")) {
    Tier::Avx512
} else if cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")) {
    Tier::Avx2
} else {
    Tier::Scalar
};

#[inline(always)]
fn tier() -> Tier {
    TIER
}

// ─── Runtime GEMM tile constants ───────────────────────────────────

/// SGEMM register-block width (NR), selected by tier:
/// AVX-512 = 16, AVX2 = 8, Scalar = 4.
pub fn sgemm_nr() -> usize {
    match tier() {
        Tier::Avx512 => 16,
        Tier::Avx2 => 8,
        Tier::Scalar => 4,
    }
}

/// SGEMM register-block height (MR), selected by tier.
pub fn sgemm_mr() -> usize {
    match tier() {
        Tier::Avx512 => 6,
        Tier::Avx2 => 6,
        Tier::Scalar => 4,
    }
}

/// DGEMM register-block width (NR), selected by tier.
pub fn dgemm_nr() -> usize {
    match tier() {
        Tier::Avx512 => 8,
        Tier::Avx2 => 4,
        Tier::Scalar => 4,
    }
}

/// DGEMM register-block height (MR), selected by tier.
pub fn dgemm_mr() -> usize {
    match tier() {
        Tier::Avx512 => 6,
        Tier::Avx2 => 6,
        Tier::Scalar => 4,
    }
}

// ─── The macro: one line per function ──────────────────────────────

/// Dispatch macro: generates a `pub fn` that matches on tier().
///
/// Three tiers: AVX-512 (unsafe), AVX2 (safe wrappers), Scalar (safe).
/// The `{ avx512_path, avx2_path, scalar_path }` form lets you specify
/// custom paths per tier.
macro_rules! dispatch {
    // All three tiers have the function, with return type
    (
        $(#[$meta:meta])*
        $name:ident( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty
    ) => {
        $(#[$meta])*
        #[inline]
        pub fn $name( $($arg : $ty),* ) -> $ret {
            match tier() {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: tier() verified AVX-512F support
                Tier::Avx512 => unsafe { super::kernels_avx512::$name($($arg),*) },
                #[cfg(not(target_arch = "x86_64"))]
                Tier::Avx512 => unreachable!(),
                Tier::Avx2 => avx2::$name($($arg),*),
                Tier::Scalar => scalar::$name($($arg),*),
            }
        }
    };
    // All three tiers, no return type
    (
        $(#[$meta:meta])*
        $name:ident( $($arg:ident : $ty:ty),* $(,)? )
    ) => {
        $(#[$meta])*
        #[inline]
        pub fn $name( $($arg : $ty),* ) {
            match tier() {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: tier() verified AVX-512F support
                Tier::Avx512 => unsafe { super::kernels_avx512::$name($($arg),*) },
                #[cfg(not(target_arch = "x86_64"))]
                Tier::Avx512 => unreachable!(),
                Tier::Avx2 => avx2::$name($($arg),*),
                Tier::Scalar => scalar::$name($($arg),*),
            }
        }
    };
    // Custom paths per tier, with return type
    (
        $(#[$meta:meta])*
        $name:ident( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty
        { $a512:expr, $a2:expr, $sc:expr }
    ) => {
        $(#[$meta])*
        #[inline]
        pub fn $name( $($arg : $ty),* ) -> $ret {
            match tier() {
                // SAFETY: tier() verified AVX-512F support
                Tier::Avx512 => unsafe { $a512($($arg),*) },
                Tier::Avx2   => $a2($($arg),*),
                Tier::Scalar => $sc($($arg),*),
            }
        }
    };
    // Custom paths, no return type
    (
        $(#[$meta:meta])*
        $name:ident( $($arg:ident : $ty:ty),* $(,)? )
        { $a512:expr, $a2:expr, $sc:expr }
    ) => {
        $(#[$meta])*
        #[inline]
        pub fn $name( $($arg : $ty),* ) {
            match tier() {
                // SAFETY: tier() verified AVX-512F support
                Tier::Avx512 => unsafe { $a512($($arg),*) },
                Tier::Avx2   => $a2($($arg),*),
                Tier::Scalar => $sc($($arg),*),
            }
        }
    };
}

// ─── BLAS-1 dispatch ──────────────────────────────────────────────

dispatch!(
    /// Dot product: result = sum(x\[i\] * y\[i\]) (f32).
    dot_f32(x: &[f32], y: &[f32]) -> f32);
dispatch!(
    /// Dot product: result = sum(x\[i\] * y\[i\]) (f64).
    dot_f64(x: &[f64], y: &[f64]) -> f64);
dispatch!(
    /// AXPY: y = alpha * x + y (f32).
    axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]));
dispatch!(
    /// AXPY: y = alpha * x + y (f64).
    axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]));

dispatch!(
    /// Scale: x = alpha * x (f32).
    scal_f32(alpha: f32, x: &mut [f32]));
dispatch!(
    /// Scale: x = alpha * x (f64).
    scal_f64(alpha: f64, x: &mut [f64]));
dispatch!(
    /// L2 norm: sqrt(sum(x\[i\]^2)) (f32).
    nrm2_f32(x: &[f32]) -> f32);
dispatch!(
    /// L2 norm: sqrt(sum(x\[i\]^2)) (f64).
    nrm2_f64(x: &[f64]) -> f64);
dispatch!(
    /// L1 norm: sum(|x\[i\]|) (f32).
    asum_f32(x: &[f32]) -> f32);
dispatch!(
    /// L1 norm: sum(|x\[i\]|) (f64).
    asum_f64(x: &[f64]) -> f64);

// ─── GEMM dispatch ───────────────────────────────────────────────

/// GEMM: C = alpha * A * B + beta * C (f32, row-major).
///
/// Delegates to the `matrixmultiply` crate (8×8 AVX2+FMA Goto BLAS kernel).
/// This is the same engine used by ndarray's `Array::dot()` and nalgebra.
///
/// The custom AVX-512 kernels in `kernels_avx512` are retained for
/// non-GEMM paths (Hamming, bitwise) where matrixmultiply has no equivalent.
pub fn gemm_f32(
    m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize, beta: f32, c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    // SAFETY: pointers derived from valid slices with correct strides.
    // Row-major: row stride = lda/ldb/ldc, col stride = 1.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a.as_ptr(),
            lda as isize,
            1,
            b.as_ptr(),
            ldb as isize,
            1,
            beta,
            c.as_mut_ptr(),
            ldc as isize,
            1,
        );
    }
}

/// GEMM: C = alpha * A * B + beta * C (f64, row-major).
///
/// Engine: the crate-native `simd_ops::gemm_f64_tiled` (F64x8-vectorized,
/// unfused reference tier — entirely in-crate Rust, no external matmul
/// engine for f64; `gemm_f32` below still delegates to `matrixmultiply`).
/// The unfused tier is chosen deliberately: it is bit-identical to the
/// certification reference on every backend AND has no dependence on the
/// `fma` target feature (the fused tier's scalar polyfill can lower to a
/// libm `fma()` call on baseline x86-64 builds that don't inherit this
/// repo's `.cargo` target-cpu pin). Consumers that pin an FMA-capable
/// target and want the fused tier call `ndarray::simd::gemm_f64_tiled_fma`
/// directly. Swapped from `matrixmultiply::dgemm` — results agree to BLAS
/// tolerance (last-ulp accumulation-order differences), not bit-for-bit.
///
/// # Panics
///
/// Unlike the previous `matrixmultiply` wrapper (which accepted `lda < k`
/// silently and was UB on short slices), this entry inherits the tiled
/// kernel's checked preconditions: panics if `lda < k`, `ldb < n`,
/// `ldc < n`, or a slice is shorter than `(rows − 1)·ld + cols` — matching
/// the CBLAS backends, which reject `lda < max(1, k)` via `xerbla`.
pub fn gemm_f64(
    m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64],
    ldc: usize,
) {
    crate::simd_ops::gemm_f64_tiled(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

// ─── GEMV dispatch ───────────────────────────────────────────────
//
// GEMV (`y = alpha·A·x + beta·y`, row-major) is a stack of row dot
// products: `y[i] = alpha · dot(A[i, ·], x) + beta · y[i]`. On the
// SIMD tiers we route each row through the already-dispatched,
// parity-tested `dot_f32` / `dot_f64` (FMA + two-accumulator reduce)
// instead of the scalar 1-wide fold. Each A row is contiguous in
// row-major (col stride = 1), so the contiguous `dot_*` loads apply
// directly; only the leading `n` of each `lda`-wide row are columns.
//
// The Scalar tier keeps calling `scalar::gemv_*` verbatim so a
// scalar-only build stays byte-identical to the prior reference. The
// AVX2/AVX-512 tiers carry the same 1-2 ULP reduction-order drift the
// rest of this module's SIMD BLAS-1 kernels already document (see the
// `nrm2` note above and the ULP-tolerant `td_t6_*` parity tests) —
// well within the BLAS tolerance GEMV consumers use.

/// GEMV: y = alpha * A * x + beta * y (f32, row-major).
///
/// SIMD tiers compute each row via [`dot_f32`]; the scalar tier uses
/// the byte-stable `scalar::gemv_f32` reference.
pub fn gemv_f32(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], beta: f32, y: &mut [f32]) {
    if m == 0 {
        return; // no rows ⇒ no-op; must not slice `x[..n]` (scalar ref returns too)
    }
    match tier() {
        Tier::Scalar => scalar::gemv_f32(m, n, alpha, a, lda, x, beta, y),
        // Avx512 + Avx2: per-row SIMD dot product. `dot_f32` itself
        // dispatches to the active tier's kernel and is parity-tested.
        _ => {
            let xn = &x[..n];
            for i in 0..m {
                let row = &a[i * lda..i * lda + n];
                let sum = dot_f32(row, xn);
                y[i] = alpha * sum + beta * y[i];
            }
        }
    }
}

/// GEMV: y = alpha * A * x + beta * y (f64, row-major).
///
/// SIMD tiers compute each row via [`dot_f64`]; the scalar tier uses
/// the byte-stable `scalar::gemv_f64` reference.
pub fn gemv_f64(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
    if m == 0 {
        return; // no rows ⇒ no-op; must not slice `x[..n]` (scalar ref returns too)
    }
    match tier() {
        Tier::Scalar => scalar::gemv_f64(m, n, alpha, a, lda, x, beta, y),
        _ => {
            let xn = &x[..n];
            for i in 0..m {
                let row = &a[i * lda..i * lda + n];
                let sum = dot_f64(row, xn);
                y[i] = alpha * sum + beta * y[i];
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Scalar fallback implementations
// ═══════════════════════════════════════════════════════════════════

mod scalar {
    #![allow(clippy::too_many_arguments)]

    pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        let mut sum = 0.0f32;
        let mut i = 0;
        while i + 4 <= n {
            sum += x[i] * y[i] + x[i + 1] * y[i + 1] + x[i + 2] * y[i + 2] + x[i + 3] * y[i + 3];
            i += 4;
        }
        while i < n {
            sum += x[i] * y[i];
            i += 1;
        }
        sum
    }

    pub fn dot_f64(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len().min(y.len());
        let mut sum = 0.0f64;
        let mut i = 0;
        while i + 4 <= n {
            sum += x[i] * y[i] + x[i + 1] * y[i + 1] + x[i + 2] * y[i + 2] + x[i + 3] * y[i + 3];
            i += 4;
        }
        while i < n {
            sum += x[i] * y[i];
            i += 1;
        }
        sum
    }

    pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        for i in 0..n {
            y[i] += alpha * x[i];
        }
    }

    pub fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
        let n = x.len().min(y.len());
        for i in 0..n {
            y[i] += alpha * x[i];
        }
    }

    pub fn scal_f32(alpha: f32, x: &mut [f32]) {
        for v in x.iter_mut() {
            *v *= alpha;
        }
    }

    pub fn scal_f64(alpha: f64, x: &mut [f64]) {
        for v in x.iter_mut() {
            *v *= alpha;
        }
    }

    pub fn nrm2_f32(x: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        for &v in x {
            sum += v * v;
        }
        sum.sqrt()
    }

    pub fn nrm2_f64(x: &[f64]) -> f64 {
        let mut sum = 0.0f64;
        for &v in x {
            sum += v * v;
        }
        sum.sqrt()
    }

    pub fn asum_f32(x: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        for &v in x {
            sum += v.abs();
        }
        sum
    }

    pub fn asum_f64(x: &[f64]) -> f64 {
        let mut sum = 0.0f64;
        for &v in x {
            sum += v.abs();
        }
        sum
    }

    /// Tiled GEMM: C = alpha * A * B + beta * C (scalar reference)
    #[allow(dead_code)]
    pub fn gemm_f32_tiled(
        m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize, beta: f32,
        c: &mut [f32], ldc: usize,
    ) {
        const TILE: usize = 64;

        if beta == 0.0 {
            for i in 0..m {
                for j in 0..n {
                    c[i * ldc + j] = 0.0;
                }
            }
        } else if beta != 1.0 {
            for i in 0..m {
                for j in 0..n {
                    c[i * ldc + j] *= beta;
                }
            }
        }

        let mut kk = 0;
        while kk < k {
            let kb = TILE.min(k - kk);
            let mut ii = 0;
            while ii < m {
                let ib = TILE.min(m - ii);
                let mut jj = 0;
                while jj < n {
                    let jb = TILE.min(n - jj);
                    for i in 0..ib {
                        for p in 0..kb {
                            let a_val = alpha * a[(ii + i) * lda + (kk + p)];
                            for j in 0..jb {
                                c[(ii + i) * ldc + (jj + j)] += a_val * b[(kk + p) * ldb + (jj + j)];
                            }
                        }
                    }
                    jj += jb;
                }
                ii += ib;
            }
            kk += kb;
        }
    }

    // The f64 sibling (`gemm_f64_tiled`) graduated to `src/simd_ops.rs`,
    // public as `ndarray::simd::gemm_f64_tiled` — same tiled algorithm,
    // innermost loop F64x8-vectorized, with a documented bit-exactness
    // contract (unfused mul+add; bit-identical to this scalar shape).

    pub fn gemv_f32(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], beta: f32, y: &mut [f32]) {
        for i in 0..m {
            let mut sum = 0.0f32;
            for j in 0..n {
                sum += a[i * lda + j] * x[j];
            }
            y[i] = alpha * sum + beta * y[i];
        }
    }

    pub fn gemv_f64(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
        for i in 0..m {
            let mut sum = 0.0f64;
            for j in 0..n {
                sum += a[i * lda + j] * x[j];
            }
            y[i] = alpha * sum + beta * y[i];
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// AVX2+FMA implementations
// ═══════════════════════════════════════════════════════════════════

mod avx2 {
    pub fn dot_f32(x: &[f32], y: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() already verified AVX2+FMA support before calling
            unsafe { dot_f32_avx2(x, y) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::dot_f32(x, y)
        }
    }

    pub fn dot_f64(x: &[f64], y: &[f64]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() already verified AVX2+FMA support before calling
            unsafe { dot_f64_avx2(x, y) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::dot_f64(x, y)
        }
    }

    pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() already verified AVX2+FMA support before calling
            unsafe { axpy_f32_avx2(alpha, x, y) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::axpy_f32(alpha, x, y)
        }
    }

    pub fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() already verified AVX2+FMA support before calling
            unsafe { axpy_f64_avx2(alpha, x, y) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::axpy_f64(alpha, x, y)
        }
    }

    pub fn scal_f32(alpha: f32, x: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() already verified AVX2 support before calling.
            unsafe { scal_f32_avx2(alpha, x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::scal_f32(alpha, x);
        }
    }
    pub fn scal_f64(alpha: f64, x: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() already verified AVX2 support before calling.
            unsafe { scal_f64_avx2(alpha, x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::scal_f64(alpha, x);
        }
    }
    pub fn nrm2_f32(x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() verified AVX2+FMA.
            unsafe { nrm2_f32_avx2(x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::nrm2_f32(x)
        }
    }
    pub fn nrm2_f64(x: &[f64]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() verified AVX2+FMA.
            unsafe { nrm2_f64_avx2(x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::nrm2_f64(x)
        }
    }
    pub fn asum_f32(x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() verified AVX2.
            unsafe { asum_f32_avx2(x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::asum_f32(x)
        }
    }
    pub fn asum_f64(x: &[f64]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: tier() verified AVX2.
            unsafe { asum_f64_avx2(x) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            super::scalar::asum_f64(x)
        }
    }

    // ── AVX2 intrinsic implementations ─────────────────────────────

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_f32_avx2(x: &[f32], y: &[f32]) -> f32 {
        use core::arch::x86_64::*;
        let n = x.len().min(y.len());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            let x0 = _mm256_loadu_ps(x.as_ptr().add(i));
            let y0 = _mm256_loadu_ps(y.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(x0, y0, acc0);
            let x1 = _mm256_loadu_ps(x.as_ptr().add(i + 8));
            let y1 = _mm256_loadu_ps(y.as_ptr().add(i + 8));
            acc1 = _mm256_fmadd_ps(x1, y1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(i));
            let yv = _mm256_loadu_ps(y.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(xv, yv, acc0);
            i += 8;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        let hi = _mm256_extractf128_ps(acc0, 1);
        let lo = _mm256_castps256_ps128(acc0);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let result = _mm_add_ss(sums, shuf2);
        let mut total = _mm_cvtss_f32(result);
        while i < n {
            total += x[i] * y[i];
            i += 1;
        }
        total
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_f64_avx2(x: &[f64], y: &[f64]) -> f64 {
        use core::arch::x86_64::*;
        let n = x.len().min(y.len());
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= n {
            let x0 = _mm256_loadu_pd(x.as_ptr().add(i));
            let y0 = _mm256_loadu_pd(y.as_ptr().add(i));
            acc0 = _mm256_fmadd_pd(x0, y0, acc0);
            let x1 = _mm256_loadu_pd(x.as_ptr().add(i + 4));
            let y1 = _mm256_loadu_pd(y.as_ptr().add(i + 4));
            acc1 = _mm256_fmadd_pd(x1, y1, acc1);
            i += 8;
        }
        while i + 4 <= n {
            let xv = _mm256_loadu_pd(x.as_ptr().add(i));
            let yv = _mm256_loadu_pd(y.as_ptr().add(i));
            acc0 = _mm256_fmadd_pd(xv, yv, acc0);
            i += 4;
        }
        acc0 = _mm256_add_pd(acc0, acc1);
        let hi = _mm256_extractf128_pd(acc0, 1);
        let lo = _mm256_castpd256_pd128(acc0);
        let sum128 = _mm_add_pd(lo, hi);
        let hi64 = _mm_unpackhi_pd(sum128, sum128);
        let result = _mm_add_sd(sum128, hi64);
        let mut total = _mm_cvtsd_f64(result);
        while i < n {
            total += x[i] * y[i];
            i += 1;
        }
        total
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
        use core::arch::x86_64::*;
        let n = x.len().min(y.len());
        let alpha_v = _mm256_set1_ps(alpha);
        let mut i = 0;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(i));
            let yv = _mm256_loadu_ps(y.as_ptr().add(i));
            let result = _mm256_fmadd_ps(alpha_v, xv, yv);
            _mm256_storeu_ps(y.as_mut_ptr().add(i), result);
            i += 8;
        }
        while i < n {
            y[i] += alpha * x[i];
            i += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn axpy_f64_avx2(alpha: f64, x: &[f64], y: &mut [f64]) {
        use core::arch::x86_64::*;
        let n = x.len().min(y.len());
        let alpha_v = _mm256_set1_pd(alpha);
        let mut i = 0;
        while i + 4 <= n {
            let xv = _mm256_loadu_pd(x.as_ptr().add(i));
            let yv = _mm256_loadu_pd(y.as_ptr().add(i));
            let result = _mm256_fmadd_pd(alpha_v, xv, yv);
            _mm256_storeu_pd(y.as_mut_ptr().add(i), result);
            i += 4;
        }
        while i < n {
            y[i] += alpha * x[i];
            i += 1;
        }
    }

    // ── scal: x[i] *= alpha ────────────────────────────────────────

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn scal_f32_avx2(alpha: f32, x: &mut [f32]) {
        use core::arch::x86_64::*;
        let n = x.len();
        let valpha = _mm256_set1_ps(alpha);
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(v, valpha));
            i += 8;
        }
        while i < n {
            x[i] *= alpha;
            i += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn scal_f64_avx2(alpha: f64, x: &mut [f64]) {
        use core::arch::x86_64::*;
        let n = x.len();
        let valpha = _mm256_set1_pd(alpha);
        let mut i = 0;
        while i + 4 <= n {
            let v = _mm256_loadu_pd(x.as_ptr().add(i));
            _mm256_storeu_pd(x.as_mut_ptr().add(i), _mm256_mul_pd(v, valpha));
            i += 4;
        }
        while i < n {
            x[i] *= alpha;
            i += 1;
        }
    }

    // ── nrm2: sqrt(Σ x[i]²) ────────────────────────────────────────
    //
    // Two-accumulator unroll + FMA for the squared sum, scalar sqrt at
    // the end. SIMD horizontal reduce ordering differs from the strict
    // left-fold the scalar reference uses, so the ULP error can drift
    // by 1-2 ULP on long vectors — same tolerance the existing
    // `dot_f32_avx2` carries, accepted in BLAS-1.

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn nrm2_f32_avx2(x: &[f32]) -> f32 {
        use core::arch::x86_64::*;
        let n = x.len();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            let v0 = _mm256_loadu_ps(x.as_ptr().add(i));
            let v1 = _mm256_loadu_ps(x.as_ptr().add(i + 8));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            i += 16;
        }
        while i + 8 <= n {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            acc0 = _mm256_fmadd_ps(v, v, acc0);
            i += 8;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        let hi = _mm256_extractf128_ps(acc0, 1);
        let lo = _mm256_castps256_ps128(acc0);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let result = _mm_add_ss(sums, shuf2);
        let mut total = _mm_cvtss_f32(result);
        while i < n {
            total += x[i] * x[i];
            i += 1;
        }
        total.sqrt()
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn nrm2_f64_avx2(x: &[f64]) -> f64 {
        use core::arch::x86_64::*;
        let n = x.len();
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= n {
            let v0 = _mm256_loadu_pd(x.as_ptr().add(i));
            let v1 = _mm256_loadu_pd(x.as_ptr().add(i + 4));
            acc0 = _mm256_fmadd_pd(v0, v0, acc0);
            acc1 = _mm256_fmadd_pd(v1, v1, acc1);
            i += 8;
        }
        while i + 4 <= n {
            let v = _mm256_loadu_pd(x.as_ptr().add(i));
            acc0 = _mm256_fmadd_pd(v, v, acc0);
            i += 4;
        }
        acc0 = _mm256_add_pd(acc0, acc1);
        let hi = _mm256_extractf128_pd(acc0, 1);
        let lo = _mm256_castpd256_pd128(acc0);
        let sum128 = _mm_add_pd(lo, hi);
        let shuf = _mm_unpackhi_pd(sum128, sum128);
        let result = _mm_add_sd(sum128, shuf);
        let mut total = _mm_cvtsd_f64(result);
        while i < n {
            total += x[i] * x[i];
            i += 1;
        }
        total.sqrt()
    }

    // ── asum: Σ |x[i]| ─────────────────────────────────────────────
    //
    // Abs via AND with sign-bit-cleared mask (one AVX instruction —
    // VANDPS), horizontal sum at the end. Same ordering caveat as
    // nrm2.

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn asum_f32_avx2(x: &[f32]) -> f32 {
        use core::arch::x86_64::*;
        let n = x.len();
        // Sign-bit-cleared mask: 0x7FFFFFFF in every lane.
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFi32));
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            let v0 = _mm256_and_ps(_mm256_loadu_ps(x.as_ptr().add(i)), abs_mask);
            let v1 = _mm256_and_ps(_mm256_loadu_ps(x.as_ptr().add(i + 8)), abs_mask);
            acc0 = _mm256_add_ps(acc0, v0);
            acc1 = _mm256_add_ps(acc1, v1);
            i += 16;
        }
        while i + 8 <= n {
            let v = _mm256_and_ps(_mm256_loadu_ps(x.as_ptr().add(i)), abs_mask);
            acc0 = _mm256_add_ps(acc0, v);
            i += 8;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        let hi = _mm256_extractf128_ps(acc0, 1);
        let lo = _mm256_castps256_ps128(acc0);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let result = _mm_add_ss(sums, shuf2);
        let mut total = _mm_cvtss_f32(result);
        while i < n {
            total += x[i].abs();
            i += 1;
        }
        total
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn asum_f64_avx2(x: &[f64]) -> f64 {
        use core::arch::x86_64::*;
        let n = x.len();
        let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFFi64));
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0;
        while i + 8 <= n {
            let v0 = _mm256_and_pd(_mm256_loadu_pd(x.as_ptr().add(i)), abs_mask);
            let v1 = _mm256_and_pd(_mm256_loadu_pd(x.as_ptr().add(i + 4)), abs_mask);
            acc0 = _mm256_add_pd(acc0, v0);
            acc1 = _mm256_add_pd(acc1, v1);
            i += 8;
        }
        while i + 4 <= n {
            let v = _mm256_and_pd(_mm256_loadu_pd(x.as_ptr().add(i)), abs_mask);
            acc0 = _mm256_add_pd(acc0, v);
            i += 4;
        }
        acc0 = _mm256_add_pd(acc0, acc1);
        let hi = _mm256_extractf128_pd(acc0, 1);
        let lo = _mm256_castpd256_pd128(acc0);
        let sum128 = _mm_add_pd(lo, hi);
        let shuf = _mm_unpackhi_pd(sum128, sum128);
        let result = _mm_add_sd(sum128, shuf);
        let mut total = _mm_cvtsd_f64(result);
        while i < n {
            total += x[i].abs();
            i += 1;
        }
        total
    }
}

// ═══════════════════════════════════════════════════════════════════
// Tests — use public dispatch functions directly
// ═══════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    /// `gemm_f32` is matrixmultiply's runtime-selected kernel. Measured with
    /// `examples/float_accum_probe.rs` on this fixture: the FMA kernels
    /// (AVX-512, FMA+AVX2, NEON) give one set of bits, the non-FMA kernels
    /// (AVX, SSE2 fallback) another. The order over `k` is the same in all
    /// five; only fused versus separate rounding differs. Pinned so a
    /// matrixmultiply change to either class fails here.
    #[test]
    fn gemm_f32_bits_fall_in_the_fma_or_non_fma_class() {
        const FMA_CLASS: u64 = 0x5bac_d082_3f5d_cadd;
        const NON_FMA_CLASS: u64 = 0x632f_cf6d_b284_df8e;
        let f = |i: usize, j: usize| {
            (((i as u64 * 2_654_435_761 + j as u64 * 40_503) % 100_003) as f32 / 100_003.0 - 0.5) * 3.7
        };
        // Miri interprets every step, so it runs a small product and compares it
        // with a plain sum. The pinned bits belong to the full size only.
        let (m, k, n) = if cfg!(miri) { (9, 33, 10) } else { (64, 1024, 48) };
        let a: Vec<f32> = (0..m * k).map(|x| f(x / k, x % k)).collect();
        let b: Vec<f32> = (0..k * n).map(|x| f(x % n + 7, x / n)).collect();
        let mut c = vec![0.0f32; m * n];
        gemm_f32(m, n, k, 1.0, &a, k, &b, n, 0.0, &mut c, n);
        if cfg!(miri) {
            for (x, v) in c.iter().enumerate() {
                let want: f64 = (0..k)
                    .map(|l| f64::from(a[x / n * k + l]) * f64::from(b[l * n + x % n]))
                    .sum();
                assert!((f64::from(*v) - want).abs() < 1e-3, "element {x}: {v} against {want}");
            }
            return;
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for v in &c {
            for byte in v.to_bits().to_le_bytes() {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        // `gemm_f32` calls the external `matrixmultiply` crate, which selects
        // its kernel from the running CPU, not from this build's target
        // features, so the expected class comes from the CPU snapshot.
        #[cfg(target_arch = "x86_64")]
        let fma = crate::simd_caps::simd_caps().fma && crate::simd_caps::simd_caps().avx2;
        #[cfg(target_arch = "aarch64")]
        let fma = true;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        return;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            let want = if fma { FMA_CLASS } else { NON_FMA_CLASS };
            assert_eq!(h, want, "gemm_f32 bits moved (fma kernel: {fma}); re-measure with float_accum_probe");
        }
    }

    #[test]
    fn test_dot_f32() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let y = vec![5.0f32, 6.0, 7.0, 8.0];
        let result = dot_f32(&x, &y);
        assert!((result - 70.0).abs() < 1e-5);
    }

    #[test]
    fn test_dot_f64() {
        let x = vec![1.0f64, 2.0, 3.0, 4.0];
        let y = vec![5.0f64, 6.0, 7.0, 8.0];
        let result = dot_f64(&x, &y);
        assert!((result - 70.0).abs() < 1e-10);
    }

    #[test]
    fn test_axpy_f32() {
        let x = vec![1.0f32, 2.0, 3.0];
        let mut y = vec![4.0f32, 5.0, 6.0];
        axpy_f32(2.0, &x, &mut y);
        assert_eq!(y, vec![6.0, 9.0, 12.0]);
    }

    #[test]
    fn test_scal_f32() {
        let mut x = vec![1.0f32, 2.0, 3.0];
        scal_f32(3.0, &mut x);
        assert_eq!(x, vec![3.0, 6.0, 9.0]);
    }

    #[test]
    fn test_nrm2_f64() {
        let x = vec![3.0f64, 4.0];
        let result = nrm2_f64(&x);
        assert!((result - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_asum_f32() {
        let x = vec![-1.0f32, 2.0, -3.0];
        let result = asum_f32(&x);
        assert!((result - 6.0).abs() < 1e-5);
    }

    #[test]
    fn test_gemm_f32() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = vec![0.0f32; 4];
        gemm_f32(2, 2, 3, 1.0, &a, 3, &b, 2, 0.0, &mut c, 2);
        assert!((c[0] - 58.0).abs() < 1e-5);
        assert!((c[1] - 64.0).abs() < 1e-5);
        assert!((c[2] - 139.0).abs() < 1e-5);
        assert!((c[3] - 154.0).abs() < 1e-5);
    }

    #[test]
    fn test_gemv_f32() {
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let x = vec![5.0f32, 6.0];
        let mut y = vec![0.0f32; 2];
        gemv_f32(2, 2, 1.0, &a, 2, &x, 0.0, &mut y);
        assert!((y[0] - 17.0).abs() < 1e-5);
        assert!((y[1] - 39.0).abs() < 1e-5);
    }

    #[test]
    fn test_sgemm_nr_runtime() {
        let nr = sgemm_nr();
        // Should be one of the valid tier values
        assert!(nr == 4 || nr == 8 || nr == 16);
    }

    // ── TD-T6: parity sweep for the new AVX2 BLAS-1 kernels ────────
    //
    // The shim → real-intrinsic switch flipped scal/nrm2/asum from
    // scalar-fallthrough to AVX2 chunked + scalar-tail kernels. Each
    // new kernel: verify byte-equal (or ULP-tight for nrm2 which
    // includes a sqrt and a different sum order) against the scalar
    // reference across shapes that exercise the chunk-of-16, chunk-
    // of-8, and scalar-tail code paths.

    fn ref_scal(alpha: f32, x: &[f32]) -> Vec<f32> {
        x.iter().map(|&v| v * alpha).collect()
    }
    fn ref_nrm2(x: &[f32]) -> f32 {
        x.iter().map(|&v| v * v).sum::<f32>().sqrt()
    }
    fn ref_asum(x: &[f32]) -> f32 {
        x.iter().map(|&v| v.abs()).sum()
    }

    #[test]
    fn td_t6_scal_f32_parity() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 64, 100] {
            let alpha = 1.5f32;
            let init: Vec<f32> = (0..n).map(|i| (i as f32 * 0.5) - 1.0).collect();
            let expected = ref_scal(alpha, &init);
            let mut got = init.clone();
            scal_f32(alpha, &mut got);
            for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(g.to_bits(), e.to_bits(), "scal_f32 n={n} i={i}: got {g} want {e}");
            }
        }
    }

    #[test]
    fn td_t6_nrm2_f32_parity() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 64, 100] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3) - 0.5).collect();
            let expected = ref_nrm2(&x);
            let got = nrm2_f32(&x);
            // ULP tolerance because SIMD reduce order differs from
            // strict left-fold; nrm2 also includes the final sqrt.
            let abs_err = (got - expected).abs();
            let rel_tol = expected.abs() * 1e-5 + 1e-6;
            assert!(abs_err <= rel_tol, "nrm2_f32 n={n}: got {got} want {expected} (err {abs_err})");
        }
    }

    #[test]
    fn td_t6_asum_f32_parity() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 64, 100] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3) - 0.5).collect();
            let expected = ref_asum(&x);
            let got = asum_f32(&x);
            let abs_err = (got - expected).abs();
            let rel_tol = expected.abs() * 1e-5 + 1e-6;
            assert!(abs_err <= rel_tol, "asum_f32 n={n}: got {got} want {expected} (err {abs_err})");
        }
    }
}
