//! AVX2 SIMD primitives (256-bit): f32x8, f64x4, u8x32.
//!
//! Same API surface as simd.rs (AVX-512) but with half-width vectors.
//! Selected at compile time via `--features avx2 --no-default-features`.
//!
//! Targets: Intel Meteor Lake (U9 185H), Alder Lake, AMD Zen 2+, etc.
//! These CPUs have AVX2 + AVX-VNNI (256-bit) but no AVX-512.

use crate::simd_avx512::{f32x8, f64x4, F32Mask8, F64Mask4};

// AVX2-native I8x32 / I16x16 live in simd_avx512.rs (256-bit __m256i types).
// Re-export so consumers see a unified `crate::simd_avx2::I8x32` symbol.
pub use crate::simd_avx512::{i16x16, i8x32, I16x16, I8x32};

// ============================================================================
// AVX2 lane counts (half of AVX-512)
// ============================================================================

pub const F32_LANES: usize = 8;
pub const F64_LANES: usize = 4;
pub const U8_LANES: usize = 32;

// ============================================================================
// GEMM microkernel tile sizes for AVX2
// ============================================================================

/// GEMM microkernel: 6 rows x 8 columns (f32x8).
pub const SGEMM_MR: usize = 6;
pub const SGEMM_NR: usize = 8;

/// DGEMM microkernel: 4 rows x 4 columns (f64x4).
pub const DGEMM_MR: usize = 4;
pub const DGEMM_NR: usize = 4;

// ============================================================================
// Cache blocking parameters (same cache hierarchy, smaller tiles)
// ============================================================================

pub const L1_BLOCK: usize = 8192;
pub const L2_BLOCK: usize = 65536;
pub const L3_BLOCK: usize = 2_097_152;

pub const SGEMM_KC: usize = 256;
pub const SGEMM_MC: usize = 128;
pub const SGEMM_NC: usize = 2048;

pub const DGEMM_KC: usize = 256;
pub const DGEMM_MC: usize = 96;
pub const DGEMM_NC: usize = 1024;

// ============================================================================
// SIMD dot product (AVX2: f32x8, 4x unrolled)
// ============================================================================

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let len = a.len();
    let chunks = len / F32_LANES;

    let mut acc0 = f32x8::splat(0.0);
    let mut acc1 = f32x8::splat(0.0);
    let mut acc2 = f32x8::splat(0.0);
    let mut acc3 = f32x8::splat(0.0);

    let full_iters = chunks / 4;
    for i in 0..full_iters {
        let base = i * 4 * F32_LANES;
        acc0 += f32x8::from_slice(&a[base..]) * f32x8::from_slice(&b[base..]);
        acc1 += f32x8::from_slice(&a[base + F32_LANES..]) * f32x8::from_slice(&b[base + F32_LANES..]);
        acc2 += f32x8::from_slice(&a[base + 2 * F32_LANES..]) * f32x8::from_slice(&b[base + 2 * F32_LANES..]);
        acc3 += f32x8::from_slice(&a[base + 3 * F32_LANES..]) * f32x8::from_slice(&b[base + 3 * F32_LANES..]);
    }

    for i in (full_iters * 4)..chunks {
        let base = i * F32_LANES;
        acc0 += f32x8::from_slice(&a[base..]) * f32x8::from_slice(&b[base..]);
    }

    let mut sum = (acc0 + acc1 + acc2 + acc3).reduce_sum();
    for i in (chunks * F32_LANES)..len {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let len = a.len();
    let chunks = len / F64_LANES;

    let mut acc0 = f64x4::splat(0.0);
    let mut acc1 = f64x4::splat(0.0);
    let mut acc2 = f64x4::splat(0.0);
    let mut acc3 = f64x4::splat(0.0);

    let full_iters = chunks / 4;
    for i in 0..full_iters {
        let base = i * 4 * F64_LANES;
        acc0 += f64x4::from_slice(&a[base..]) * f64x4::from_slice(&b[base..]);
        acc1 += f64x4::from_slice(&a[base + F64_LANES..]) * f64x4::from_slice(&b[base + F64_LANES..]);
        acc2 += f64x4::from_slice(&a[base + 2 * F64_LANES..]) * f64x4::from_slice(&b[base + 2 * F64_LANES..]);
        acc3 += f64x4::from_slice(&a[base + 3 * F64_LANES..]) * f64x4::from_slice(&b[base + 3 * F64_LANES..]);
    }

    for i in (full_iters * 4)..chunks {
        let base = i * F64_LANES;
        acc0 += f64x4::from_slice(&a[base..]) * f64x4::from_slice(&b[base..]);
    }

    let mut sum = (acc0 + acc1 + acc2 + acc3).reduce_sum();
    for i in (chunks * F64_LANES)..len {
        sum += a[i] * b[i];
    }
    sum
}

// ============================================================================
// SIMD axpy, scal, asum, nrm2 (AVX2)
// ============================================================================

#[inline]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    let len = x.len();
    let chunks = len / F32_LANES;
    let alpha_v = f32x8::splat(alpha);

    for i in 0..chunks {
        let base = i * F32_LANES;
        let xv = f32x8::from_slice(&x[base..]);
        let mut yv = f32x8::from_slice(&y[base..]);
        yv += alpha_v * xv;
        yv.copy_to_slice(&mut y[base..base + F32_LANES]);
    }
    for i in (chunks * F32_LANES)..len {
        y[i] += alpha * x[i];
    }
}

#[inline]
pub fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len());
    let len = x.len();
    let chunks = len / F64_LANES;
    let alpha_v = f64x4::splat(alpha);

    for i in 0..chunks {
        let base = i * F64_LANES;
        let xv = f64x4::from_slice(&x[base..]);
        let mut yv = f64x4::from_slice(&y[base..]);
        yv += alpha_v * xv;
        yv.copy_to_slice(&mut y[base..base + F64_LANES]);
    }
    for i in (chunks * F64_LANES)..len {
        y[i] += alpha * x[i];
    }
}

#[inline]
pub fn scal_f32(alpha: f32, x: &mut [f32]) {
    let len = x.len();
    let chunks = len / F32_LANES;
    let alpha_v = f32x8::splat(alpha);

    for i in 0..chunks {
        let base = i * F32_LANES;
        let xv = f32x8::from_slice(&x[base..]);
        (alpha_v * xv).copy_to_slice(&mut x[base..base + F32_LANES]);
    }
    for v in x[chunks * F32_LANES..].iter_mut() {
        *v *= alpha;
    }
}

#[inline]
pub fn scal_f64(alpha: f64, x: &mut [f64]) {
    let len = x.len();
    let chunks = len / F64_LANES;
    let alpha_v = f64x4::splat(alpha);

    for i in 0..chunks {
        let base = i * F64_LANES;
        let xv = f64x4::from_slice(&x[base..]);
        (alpha_v * xv).copy_to_slice(&mut x[base..base + F64_LANES]);
    }
    for v in x[chunks * F64_LANES..].iter_mut() {
        *v *= alpha;
    }
}

#[inline]
pub fn asum_f32(x: &[f32]) -> f32 {
    let len = x.len();
    let chunks = len / F32_LANES;
    let mut acc = f32x8::splat(0.0);

    for i in 0..chunks {
        let base = i * F32_LANES;
        acc += f32x8::from_slice(&x[base..]).abs();
    }

    let mut sum = acc.reduce_sum();
    for &v in &x[chunks * F32_LANES..] {
        sum += v.abs();
    }
    sum
}

#[inline]
pub fn asum_f64(x: &[f64]) -> f64 {
    let len = x.len();
    let chunks = len / F64_LANES;
    let mut acc = f64x4::splat(0.0);

    for i in 0..chunks {
        let base = i * F64_LANES;
        acc += f64x4::from_slice(&x[base..]).abs();
    }

    let mut sum = acc.reduce_sum();
    for &v in &x[chunks * F64_LANES..] {
        sum += v.abs();
    }
    sum
}

#[inline]
pub fn nrm2_f32(x: &[f32]) -> f32 {
    let len = x.len();
    let chunks = len / F32_LANES;
    let mut acc = f32x8::splat(0.0);

    for i in 0..chunks {
        let base = i * F32_LANES;
        let xv = f32x8::from_slice(&x[base..]);
        acc += xv * xv;
    }

    let mut sum = acc.reduce_sum();
    for &v in &x[chunks * F32_LANES..] {
        sum += v * v;
    }
    sum.sqrt()
}

#[inline]
pub fn nrm2_f64(x: &[f64]) -> f64 {
    let len = x.len();
    let chunks = len / F64_LANES;
    let mut acc = f64x4::splat(0.0);

    for i in 0..chunks {
        let base = i * F64_LANES;
        let xv = f64x4::from_slice(&x[base..]);
        acc += xv * xv;
    }

    let mut sum = acc.reduce_sum();
    for &v in &x[chunks * F64_LANES..] {
        sum += v * v;
    }
    sum.sqrt()
}

// ============================================================================
// Hamming distance (portable — no VPOPCNTDQ on AVX2 hardware)
// ============================================================================

/// Hamming distance between two byte arrays (number of differing bits).
///
/// Uses scalar POPCNT on u64 chunks (~4x faster than byte-by-byte).
/// AVX2 hardware lacks VPOPCNTDQ, so this is the fast path.
#[inline]
pub fn hamming_distance(a: &[u8], b: &[u8]) -> u64 {
    assert_eq!(a.len(), b.len());
    let len = a.len();
    let u64_chunks = len / 8;
    let mut sum: u64 = 0;

    for i in 0..u64_chunks {
        let base = i * 8;
        let a_u64 = u64::from_le_bytes([
            a[base],
            a[base + 1],
            a[base + 2],
            a[base + 3],
            a[base + 4],
            a[base + 5],
            a[base + 6],
            a[base + 7],
        ]);
        let b_u64 = u64::from_le_bytes([
            b[base],
            b[base + 1],
            b[base + 2],
            b[base + 3],
            b[base + 4],
            b[base + 5],
            b[base + 6],
            b[base + 7],
        ]);
        sum += (a_u64 ^ b_u64).count_ones() as u64;
    }

    for i in (u64_chunks * 8)..len {
        sum += (a[i] ^ b[i]).count_ones() as u64;
    }

    sum
}

/// Batch Hamming distance: compute distances from `query` to each row in `database`.
#[inline]
pub fn hamming_batch(query: &[u8], database: &[u8], num_rows: usize, row_bytes: usize) -> Vec<u64> {
    assert_eq!(query.len(), row_bytes);
    assert_eq!(database.len(), num_rows * row_bytes);

    let mut distances = vec![0u64; num_rows];

    let full = num_rows / 4;
    for i in 0..full {
        let base = i * 4;
        distances[base] = hamming_distance(query, &database[base * row_bytes..(base + 1) * row_bytes]);
        distances[base + 1] = hamming_distance(query, &database[(base + 1) * row_bytes..(base + 2) * row_bytes]);
        distances[base + 2] = hamming_distance(query, &database[(base + 2) * row_bytes..(base + 3) * row_bytes]);
        distances[base + 3] = hamming_distance(query, &database[(base + 3) * row_bytes..(base + 4) * row_bytes]);
    }
    for i in (full * 4)..num_rows {
        distances[i] = hamming_distance(query, &database[i * row_bytes..(i + 1) * row_bytes]);
    }

    distances
}

/// Top-k nearest neighbors by Hamming distance.
pub fn hamming_top_k(
    query: &[u8], database: &[u8], num_rows: usize, row_bytes: usize, k: usize,
) -> (Vec<usize>, Vec<u64>) {
    let distances = hamming_batch(query, database, num_rows, row_bytes);
    let k = k.min(num_rows);

    let mut indices: Vec<usize> = (0..num_rows).collect();
    indices.select_nth_unstable_by_key(k.saturating_sub(1), |&i| distances[i]);
    indices.truncate(k);
    indices.sort_unstable_by_key(|&i| distances[i]);

    let top_distances: Vec<u64> = indices.iter().map(|&i| distances[i]).collect();
    (indices, top_distances)
}

// On the AVX-without-AVX2 arm these two come from `simd_avx.rs` (same
// signatures, SSSE3 realization); the AVX2 versions below are gated out.
#[cfg(all(target_feature = "avx", not(target_feature = "avx2")))]
pub use crate::simd_avx::{dot_i8, popcount};

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
/// AVX2 popcount using Harley-Seal vpshufb nibble lookup.
pub fn popcount(a: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        unsafe {
            let len = a.len();
            let chunks = len / 32;
            let low_mask = _mm256_set1_epi8(0x0f);
            let lookup = _mm256_setr_epi8(
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            );
            let mut total = _mm256_setzero_si256();
            let blocks = chunks / 8;
            for block in 0..blocks {
                let mut local = _mm256_setzero_si256();
                for i in 0..8 {
                    let idx = (block * 8 + i) * 32;
                    let v = _mm256_loadu_si256(a[idx..].as_ptr() as *const __m256i);
                    let lo = _mm256_and_si256(v, low_mask);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
                    let cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
                    local = _mm256_add_epi8(local, cnt);
                }
                total = _mm256_add_epi64(total, _mm256_sad_epu8(local, _mm256_setzero_si256()));
            }
            if blocks * 8 < chunks {
                let mut local = _mm256_setzero_si256();
                for i in blocks * 8..chunks {
                    let idx = i * 32;
                    let v = _mm256_loadu_si256(a[idx..].as_ptr() as *const __m256i);
                    let lo = _mm256_and_si256(v, low_mask);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
                    let cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
                    local = _mm256_add_epi8(local, cnt);
                }
                total = _mm256_add_epi64(total, _mm256_sad_epu8(local, _mm256_setzero_si256()));
            }
            let arr: [i64; 4] = std::mem::transmute(total);
            let mut sum: u64 = arr.iter().map(|&v| v as u64).sum();
            for &byte in &a[chunks * 32..] {
                sum += byte.count_ones() as u64;
            }
            sum
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        a.iter().map(|&b| b.count_ones() as u64).sum()
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
/// Signed int8 dot product: the bytes of `a` and `b` are read as `i8`, and
/// the exact sum of products over the first `min(a.len(), b.len())` bytes is
/// returned.
///
/// Each 32-byte chunk is sign-extended to i16 (`vpmovsxbw`) and multiplied
/// pairwise into i32 (`vpmaddwd`), which is exact for every i8 pair. The i32
/// lanes are folded into an i64 every `DOT_I8_FOLD` chunks, so no input
/// length can wrap them. (The earlier `vpmaddubsw` form saturated i16 at
/// `a = b = 127`, and read `b` past its end when `b` was the shorter slice.)
pub fn dot_i8(a: &[u8], b: &[u8]) -> i64 {
    use core::arch::x86_64::*;
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    let mut total = 0i64;
    for (ba, bb) in a.chunks(32 * DOT_I8_FOLD).zip(b.chunks(32 * DOT_I8_FOLD)) {
        let (ca, cb) = (ba.chunks_exact(32), bb.chunks_exact(32));
        let (ta, tb) = (ca.remainder(), cb.remainder());
        // SAFETY: AVX2 is compiled in (this fn is gated off the
        // AVX-without-AVX2 arm). Every chunk is exactly 32 bytes, so each
        // 32-byte `loadu` is in bounds; `loadu` needs no alignment.
        let lanes = unsafe {
            let mut acc = _mm256_setzero_si256();
            for (xa, xb) in ca.zip(cb) {
                let av = _mm256_loadu_si256(xa.as_ptr() as *const __m256i);
                let bv = _mm256_loadu_si256(xb.as_ptr() as *const __m256i);
                let lo = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(av)),
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(bv)),
                );
                let hi = _mm256_madd_epi16(
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(av)),
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(bv)),
                );
                acc = _mm256_add_epi32(acc, _mm256_add_epi32(lo, hi));
            }
            let mut v = [0i32; 8];
            _mm256_storeu_si256(v.as_mut_ptr() as *mut __m256i, acc);
            v
        };
        total += lanes.iter().map(|&v| v as i64).sum::<i64>();
        total += ta
            .iter()
            .zip(tb)
            .map(|(&x, &y)| (x as i8 as i64) * (y as i8 as i64))
            .sum::<i64>();
    }
    total
}

/// Chunks between i32 → i64 folds in [`dot_i8`]. One chunk adds at most four
/// products of magnitude `128 * 128` to an i32 lane (65_536), so 16_384 chunks
/// stay below `2^30`.
pub(crate) const DOT_I8_FOLD: usize = 16_384;

// ============================================================================
// GEMM — AVX2 fallback (delegates to scalar for now)
// ============================================================================

/// AVX2 blocked SGEMM fallback — delegates to scalar implementation.
///
/// A dedicated AVX2 microkernel (MR=6, NR=8 with ymm registers) could be
/// added later. For now, the scalar path with LLVM auto-vectorization is
/// sufficient as the AVX2 fallback tier.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_blocked(
    m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize, c: &mut [f32], ldc: usize,
) {
    // Scalar fallback: row-by-row dot products
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * lda + p] * b[p * ldb + j];
            }
            c[i * ldc + j] += alpha * sum;
        }
    }
}

/// AVX2 blocked DGEMM fallback — delegates to scalar implementation.
#[allow(clippy::too_many_arguments)]
pub fn dgemm_blocked(
    m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, c: &mut [f64], ldc: usize,
) {
    // Scalar fallback: row-by-row dot products
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for p in 0..k {
                sum += a[i * lda + p] * b[p * ldb + j];
            }
            c[i * ldc + j] += alpha * sum;
        }
    }
}

// ============================================================================
// AVX2 512-bit types: composed from 2× 256-bit halves
//
// Same API as simd_avx512::F32x16 etc. but backed by [F32x8; 2].
// Consumer sees crate::simd::F32x16 — simd.rs picks avx512 or avx2 via LazyLock.
// ============================================================================

use core::fmt;
use core::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign, Mul, MulAssign,
    Neg, Not, Shl, Shr, Sub, SubAssign,
};

/// 16×f32 via 2× AVX2 F32x8 (__m256). Same API as simd_avx512::F32x16.
#[derive(Copy, Clone)]
#[repr(align(64))]
pub struct F32x16(pub f32x8, pub f32x8);

impl F32x16 {
    pub const LANES: usize = 16;
    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        Self(f32x8::splat(v), f32x8::splat(v))
    }
    #[inline(always)]
    pub fn from_slice(s: &[f32]) -> Self {
        assert!(s.len() >= 16);
        Self(f32x8::from_slice(&s[..8]), f32x8::from_slice(&s[8..16]))
    }
    #[inline(always)]
    pub fn from_array(a: [f32; 16]) -> Self {
        Self(f32x8::from_array(a[..8].try_into().unwrap()), f32x8::from_array(a[8..].try_into().unwrap()))
    }
    #[inline(always)]
    pub fn to_array(self) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        out[..8].copy_from_slice(&self.0.to_array());
        out[8..].copy_from_slice(&self.1.to_array());
        out
    }
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [f32]) {
        assert!(s.len() >= 16);
        self.0.copy_to_slice(&mut s[..8]);
        self.1.copy_to_slice(&mut s[8..16]);
    }
    #[inline(always)]
    pub fn reduce_sum(self) -> f32 {
        self.0.reduce_sum() + self.1.reduce_sum()
    }
    #[inline(always)]
    pub fn reduce_min(self) -> f32 {
        self.0.reduce_min().min(self.1.reduce_min())
    }
    #[inline(always)]
    pub fn reduce_max(self) -> f32 {
        self.0.reduce_max().max(self.1.reduce_max())
    }
    #[inline(always)]
    pub fn abs(self) -> Self {
        Self(self.0.abs(), self.1.abs())
    }
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        Self(self.0.sqrt(), self.1.sqrt())
    }
    #[inline(always)]
    pub fn round(self) -> Self {
        Self(self.0.round(), self.1.round())
    }
    #[inline(always)]
    pub fn floor(self) -> Self {
        Self(self.0.floor(), self.1.floor())
    }
    #[inline(always)]
    /// Fused multiply-add, single rounding: `_mm256_fmadd_ps` on each half
    /// with FMA3, the exact scalar FMA per lane without it.
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        Self(self.0.mul_add(b.0, c.0), self.1.mul_add(b.1, c.1))
    }
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(self.0.simd_min(other.0), self.1.simd_min(other.1))
    }
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(self.0.simd_max(other.0), self.1.simd_max(other.1))
    }
    #[inline(always)]
    pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
        self.simd_max(lo).simd_min(hi)
    }
    #[inline(always)]
    pub fn simd_lt(self, other: Self) -> F32Mask16 {
        F32Mask16::from_halves(self.0.simd_lt(other.0), self.1.simd_lt(other.1))
    }
    #[inline(always)]
    pub fn simd_le(self, other: Self) -> F32Mask16 {
        F32Mask16::from_halves(self.0.simd_le(other.0), self.1.simd_le(other.1))
    }
    #[inline(always)]
    pub fn simd_gt(self, other: Self) -> F32Mask16 {
        other.simd_lt(self)
    }
    #[inline(always)]
    pub fn simd_ge(self, other: Self) -> F32Mask16 {
        other.simd_le(self)
    }
    #[inline(always)]
    pub fn simd_eq(self, other: Self) -> F32Mask16 {
        F32Mask16::from_halves(self.0.simd_eq(other.0), self.1.simd_eq(other.1))
    }
    #[inline(always)]
    pub fn simd_ne(self, other: Self) -> F32Mask16 {
        F32Mask16::from_halves(self.0.simd_ne(other.0), self.1.simd_ne(other.1))
    }
    /// Gather 16 f32 values at `base_ptr.offset(indices[i])` — the same
    /// signature and contract as the AVX-512 backend's `_mm512_i32gather_ps`
    /// form: indices are SIGNED element offsets, so a negative index reads
    /// an element before `base_ptr`. (A first cut cast each index to `usize`
    /// and used `add`, which turned `-1` into a huge positive offset —
    /// undefined behaviour on this backend for an index the other backends
    /// accept; CodeRabbit on PR #306.)
    ///
    /// # Safety
    /// For every `i in 0..16`, `base_ptr.offset(indices[i] as isize)` must
    /// lie inside one allocation together with `base_ptr`, be 4-byte
    /// aligned, and point at an initialised, readable `f32`.
    #[inline(always)]
    pub unsafe fn gather(indices: I32x16, base_ptr: *const f32) -> Self {
        let idx = indices.0;
        let mut o = [0.0f32; 16];
        for i in 0..16 {
            // SAFETY: the caller's contract above — each signed offset stays
            // inside `base_ptr`'s allocation and points at a readable `f32`.
            o[i] = unsafe { *base_ptr.offset(idx[i] as isize) };
        }
        Self::from_array(o)
    }
    #[inline(always)]
    pub fn to_bits(self) -> U32x16 {
        let a = self.to_array();
        let mut o = [0u32; 16];
        for i in 0..16 {
            o[i] = a[i].to_bits();
        }
        U32x16(o)
    }
    #[inline(always)]
    pub fn from_bits(bits: U32x16) -> Self {
        let mut o = [0.0f32; 16];
        for i in 0..16 {
            o[i] = f32::from_bits(bits.0[i]);
        }
        Self::from_array(o)
    }
    #[inline(always)]
    pub fn cast_i32(self) -> I32x16 {
        let a = self.to_array();
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = a[i] as i32;
        }
        I32x16(o)
    }
}

impl F32x16 {
    /// Lane set iff the lane is NaN.
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// let mut a = [0.0f32; 16];
    /// a[1] = f32::NAN;
    /// a[15] = f32::NAN;
    /// assert_eq!(F32x16::from_array(a).is_nan().to_bitmask(), 0b1000_0000_0000_0010);
    /// ```
    #[inline(always)]
    pub fn is_nan(self) -> F32Mask16 {
        F32Mask16::from_halves(self.0.is_nan(), self.1.is_nan())
    }
    /// Lane set iff the lane is neither NaN nor ±Inf.
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// let mut a = [0.0f32; 16];
    /// a[0] = f32::NAN;
    /// a[9] = f32::INFINITY;
    /// assert_eq!(F32x16::from_array(a).is_finite().to_bitmask(), 0b1111_1101_1111_1110);
    /// ```
    #[inline(always)]
    pub fn is_finite(self) -> F32Mask16 {
        F32Mask16::from_halves(self.0.is_finite(), self.1.is_finite())
    }
    /// Lane set iff the lane is +Inf or −Inf.
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// let mut a = [0.0f32; 16];
    /// a[0] = f32::NAN;
    /// a[9] = f32::NEG_INFINITY;
    /// a[3] = f32::INFINITY;
    /// assert_eq!(F32x16::from_array(a).is_infinite().to_bitmask(), 0b0000_0010_0000_1000);
    /// ```
    #[inline(always)]
    pub fn is_infinite(self) -> F32Mask16 {
        F32Mask16::from_halves(self.0.is_infinite(), self.1.is_infinite())
    }
    /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and ±0).
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// assert_eq!(F32x16::splat(3.0).copysign(F32x16::splat(-0.0)).to_array(), [-3.0; 16]);
    /// ```
    #[inline(always)]
    pub fn copysign(self, sign: Self) -> Self {
        Self(self.0.copysign(sign.0), self.1.copysign(sign.1))
    }
    /// Exactly `1.0 / self` (IEEE division, correctly rounded).
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// assert_eq!(F32x16::splat(4.0).recip().to_array(), [0.25; 16]);
    /// ```
    #[inline(always)]
    pub fn recip(self) -> Self {
        Self(self.0.recip(), self.1.recip())
    }
}

impl Add for F32x16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}
impl Sub for F32x16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0, self.1 - rhs.1)
    }
}
impl Mul for F32x16 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0, self.1 * rhs.1)
    }
}
impl Div for F32x16 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0, self.1 / rhs.1)
    }
}
impl AddAssign for F32x16 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl SubAssign for F32x16 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl MulAssign for F32x16 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl DivAssign for F32x16 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}
impl Neg for F32x16 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let a = self.to_array();
        let mut o = [0.0f32; 16];
        for i in 0..16 {
            o[i] = -a[i];
        }
        Self::from_array(o)
    }
}
impl fmt::Debug for F32x16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F32x16({:?})", self.to_array())
    }
}
impl PartialEq for F32x16 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}
impl Default for F32x16 {
    fn default() -> Self {
        Self::splat(0.0)
    }
}

/// F32x16 compare result on AVX2: a packed bitmask, bit `i` = lane `i` (the
/// public representation is unchanged). Compares are computed per 256-bit
/// half with `vcmpp*` and packed with `vmovmskp*` ([`F32Mask16::from_halves`]);
/// `select` re-expands each half with `F32Mask8::from_bitmask` and blends with
/// `vblendvp*`, so no step loops over lanes.
#[derive(Copy, Clone, Debug)]
pub struct F32Mask16(pub u16);
impl F32Mask16 {
    /// The mask as a packed bitmask, LSB-first (bit `i` = lane `i`).
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// let m = F32x16::splat(1.0).simd_lt(F32x16::splat(2.0));
    /// assert_eq!(m.to_bitmask(), u16::MAX);
    /// ```
    #[inline(always)]
    pub fn to_bitmask(self) -> u16 {
        self.0
    }
    /// Packs the lane masks of the two 256-bit halves (crate-internal).
    #[inline(always)]
    pub(crate) fn from_halves(lo: F32Mask8, hi: F32Mask8) -> Self {
        Self(u16::from(lo.to_bitmask()) | (u16::from(hi.to_bitmask()) << 8))
    }
    /// Lane-wise `if mask { true_val } else { false_val }`: each half's bits
    /// are expanded to a lane mask and blended with `vblendvp*`.
    #[inline(always)]
    pub fn select(self, true_val: F32x16, false_val: F32x16) -> F32x16 {
        F32x16(
            F32Mask8::from_bitmask(self.0 as u8).select(true_val.0, false_val.0),
            F32Mask8::from_bitmask((self.0 >> 8) as u8).select(true_val.1, false_val.1),
        )
    }
}
impl_bitmask_mask_api!(F32Mask16, u16, 16, F32x16);

/// 8×f64 via 2× AVX2 F64x4 (__m256d). Same API as simd_avx512::F64x8.
#[derive(Copy, Clone)]
#[repr(align(64))]
pub struct F64x8(pub f64x4, pub f64x4);

impl F64x8 {
    pub const LANES: usize = 8;
    #[inline(always)]
    pub fn splat(v: f64) -> Self {
        Self(f64x4::splat(v), f64x4::splat(v))
    }
    #[inline(always)]
    pub fn from_slice(s: &[f64]) -> Self {
        assert!(s.len() >= 8);
        Self(f64x4::from_slice(&s[..4]), f64x4::from_slice(&s[4..8]))
    }
    #[inline(always)]
    pub fn from_array(a: [f64; 8]) -> Self {
        Self(f64x4::from_array(a[..4].try_into().unwrap()), f64x4::from_array(a[4..].try_into().unwrap()))
    }
    #[inline(always)]
    pub fn to_array(self) -> [f64; 8] {
        let mut out = [0.0f64; 8];
        out[..4].copy_from_slice(&self.0.to_array());
        out[4..].copy_from_slice(&self.1.to_array());
        out
    }
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [f64]) {
        assert!(s.len() >= 8);
        self.0.copy_to_slice(&mut s[..4]);
        self.1.copy_to_slice(&mut s[4..8]);
    }
    #[inline(always)]
    pub fn reduce_sum(self) -> f64 {
        self.0.reduce_sum() + self.1.reduce_sum()
    }
    #[inline(always)]
    pub fn reduce_min(self) -> f64 {
        // A fold over the fixed-size lane array (the `simd_ops` shape). LLVM
        // lowers it to a short `vminsd` chain; measured 2.15 ns against
        // 4.03 ns for a hand-written NaN-ignoring `vminpd`/`vblendvpd` tree
        // (knowledge doc, wide/pulp comparison § 7).
        let a = self.to_array();
        a.iter().copied().fold(f64::INFINITY, f64::min)
    }
    #[inline(always)]
    pub fn reduce_max(self) -> f64 {
        let a = self.to_array();
        a.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }
    #[inline(always)]
    pub fn abs(self) -> Self {
        Self(self.0.abs(), self.1.abs())
    }
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        Self(self.0.sqrt(), self.1.sqrt())
    }
    #[inline(always)]
    pub fn round(self) -> Self {
        Self(self.0.round(), self.1.round())
    }
    #[inline(always)]
    pub fn floor(self) -> Self {
        Self(self.0.floor(), self.1.floor())
    }
    #[inline(always)]
    /// Fused multiply-add, single rounding: `_mm256_fmadd_pd` on each half
    /// with FMA3, the exact scalar FMA per lane without it.
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        Self(self.0.mul_add(b.0, c.0), self.1.mul_add(b.1, c.1))
    }
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(self.0.simd_min(other.0), self.1.simd_min(other.1))
    }
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(self.0.simd_max(other.0), self.1.simd_max(other.1))
    }
    #[inline(always)]
    pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
        self.simd_max(lo).simd_min(hi)
    }
    #[inline(always)]
    pub fn simd_ge(self, other: Self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.simd_ge(other.0), self.1.simd_ge(other.1))
    }
    #[inline(always)]
    pub fn simd_le(self, other: Self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.simd_le(other.0), self.1.simd_le(other.1))
    }
    /// Lane-wise `==` — ordered: false if either lane is NaN; `+0.0 == -0.0` (AVX-512 `_CMP_EQ_OQ`).
    #[inline(always)]
    pub fn simd_eq(self, other: Self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.simd_eq(other.0), self.1.simd_eq(other.1))
    }
    /// Lane-wise `!=` — unordered: true if either lane is NaN (AVX-512 `_CMP_NEQ_UQ`).
    #[inline(always)]
    pub fn simd_ne(self, other: Self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.simd_ne(other.0), self.1.simd_ne(other.1))
    }
    /// Lane-wise `<` — ordered: false if either lane is NaN (AVX-512 `_CMP_LT_OS`).
    #[inline(always)]
    pub fn simd_lt(self, other: Self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.simd_lt(other.0), self.1.simd_lt(other.1))
    }
    /// Lane-wise `>` — ordered: false if either lane is NaN (AVX-512 `other.simd_lt(self)`).
    #[inline(always)]
    pub fn simd_gt(self, other: Self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.simd_gt(other.0), self.1.simd_gt(other.1))
    }
    #[inline(always)]
    pub fn to_bits(self) -> U64x8 {
        let a = self.to_array();
        let mut o = [0u64; 8];
        for i in 0..8 {
            o[i] = a[i].to_bits();
        }
        U64x8(o)
    }
    #[inline(always)]
    pub fn from_bits(bits: U64x8) -> Self {
        let mut o = [0.0f64; 8];
        for i in 0..8 {
            o[i] = f64::from_bits(bits.0[i]);
        }
        Self::from_array(o)
    }
}

impl F64x8 {
    /// Lane set iff the lane is NaN.
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// let m = F64x8::from_array([0.0, f64::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN]).is_nan();
    /// assert_eq!(m.to_bitmask(), 0b1000_0010);
    /// ```
    #[inline(always)]
    pub fn is_nan(self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.is_nan(), self.1.is_nan())
    }
    /// Lane set iff the lane is neither NaN nor ±Inf.
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// let m = F64x8::from_array([0.0, f64::NAN, f64::INFINITY, 2.0, 3.0, f64::NEG_INFINITY, 5.0, 6.0]).is_finite();
    /// assert_eq!(m.to_bitmask(), 0b1101_1001);
    /// ```
    #[inline(always)]
    pub fn is_finite(self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.is_finite(), self.1.is_finite())
    }
    /// Lane set iff the lane is +Inf or −Inf.
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// let m = F64x8::from_array([0.0, f64::NAN, f64::INFINITY, 2.0, 3.0, f64::NEG_INFINITY, 5.0, 6.0]).is_infinite();
    /// assert_eq!(m.to_bitmask(), 0b0010_0100);
    /// ```
    #[inline(always)]
    pub fn is_infinite(self) -> F64Mask8 {
        F64Mask8::from_halves(self.0.is_infinite(), self.1.is_infinite())
    }
    /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and ±0).
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// assert_eq!(F64x8::splat(3.0).copysign(F64x8::splat(-0.0)).to_array(), [-3.0; 8]);
    /// ```
    #[inline(always)]
    pub fn copysign(self, sign: Self) -> Self {
        Self(self.0.copysign(sign.0), self.1.copysign(sign.1))
    }
    /// Exactly `1.0 / self` (IEEE division, correctly rounded).
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// assert_eq!(F64x8::splat(4.0).recip().to_array(), [0.25; 8]);
    /// ```
    #[inline(always)]
    pub fn recip(self) -> Self {
        Self(self.0.recip(), self.1.recip())
    }
}

impl Add for F64x8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}
impl Sub for F64x8 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0, self.1 - rhs.1)
    }
}
impl Mul for F64x8 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0, self.1 * rhs.1)
    }
}
impl Div for F64x8 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0, self.1 / rhs.1)
    }
}
impl AddAssign for F64x8 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl SubAssign for F64x8 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl MulAssign for F64x8 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl DivAssign for F64x8 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}
impl Neg for F64x8 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let a = self.to_array();
        let mut o = [0.0f64; 8];
        for i in 0..8 {
            o[i] = -a[i];
        }
        Self::from_array(o)
    }
}
impl fmt::Debug for F64x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F64x8({:?})", self.to_array())
    }
}
impl PartialEq for F64x8 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}
impl Default for F64x8 {
    fn default() -> Self {
        Self::splat(0.0)
    }
}

/// F64x8 compare result on AVX2: a packed bitmask, bit `i` = lane `i` (the
/// public representation is unchanged). Compares are computed per 256-bit
/// half with `vcmpp*` and packed with `vmovmskp*` ([`F64Mask8::from_halves`]);
/// `select` re-expands each half with `F64Mask4::from_bitmask` and blends with
/// `vblendvp*`, so no step loops over lanes.
#[derive(Copy, Clone, Debug)]
pub struct F64Mask8(pub u8);
impl F64Mask8 {
    /// The mask as a packed bitmask, LSB-first (bit `i` = lane `i`).
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// let m = F64x8::splat(1.0).simd_lt(F64x8::splat(2.0));
    /// assert_eq!(m.to_bitmask(), u8::MAX);
    /// ```
    #[inline(always)]
    pub fn to_bitmask(self) -> u8 {
        self.0
    }
    /// Packs the lane masks of the two 256-bit halves (crate-internal).
    #[inline(always)]
    pub(crate) fn from_halves(lo: F64Mask4, hi: F64Mask4) -> Self {
        Self(lo.to_bitmask() | (hi.to_bitmask() << 4))
    }
    /// Lane-wise `if mask { true_val } else { false_val }`: each half's bits
    /// are expanded to a lane mask and blended with `vblendvp*`.
    #[inline(always)]
    pub fn select(self, true_val: F64x8, false_val: F64x8) -> F64x8 {
        F64x8(
            F64Mask4::from_bitmask(self.0 & 0xF).select(true_val.0, false_val.0),
            F64Mask4::from_bitmask(self.0 >> 4).select(true_val.1, false_val.1),
        )
    }
}
impl_bitmask_mask_api!(F64Mask8, u8, 8, F64x8);

// ── Integer types: array-backed, use scalar ops (no AVX2 integer 512-bit) ──

macro_rules! avx2_int_type {
    ($name:ident, $elem:ty, $lanes:expr, $zero:expr) => {
        #[derive(Copy, Clone)]
        #[repr(align(64))]
        pub struct $name(pub [$elem; $lanes]);

        impl Default for $name {
            #[inline(always)]
            fn default() -> Self {
                Self([$zero; $lanes])
            }
        }
        impl $name {
            pub const LANES: usize = $lanes;
            #[inline(always)]
            pub fn splat(v: $elem) -> Self {
                Self([v; $lanes])
            }
            #[inline(always)]
            pub fn from_slice(s: &[$elem]) -> Self {
                assert!(s.len() >= $lanes);
                let mut a = [$zero; $lanes];
                a.copy_from_slice(&s[..$lanes]);
                Self(a)
            }
            #[inline(always)]
            pub fn from_array(a: [$elem; $lanes]) -> Self {
                Self(a)
            }
            #[inline(always)]
            pub fn to_array(self) -> [$elem; $lanes] {
                self.0
            }
            #[inline(always)]
            pub fn copy_to_slice(self, s: &mut [$elem]) {
                assert!(s.len() >= $lanes);
                s[..$lanes].copy_from_slice(&self.0);
            }
            #[inline(always)]
            pub fn reduce_sum(self) -> $elem {
                let mut s: $elem = $zero;
                for i in 0..$lanes {
                    s = s.wrapping_add(self.0[i]);
                }
                s
            }
        }
        impl Add for $name {
            type Output = Self;
            #[inline(always)]
            fn add(self, r: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i].wrapping_add(r.0[i]);
                }
                Self(o)
            }
        }
        impl Sub for $name {
            type Output = Self;
            #[inline(always)]
            fn sub(self, r: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i].wrapping_sub(r.0[i]);
                }
                Self(o)
            }
        }
        impl BitAnd for $name {
            type Output = Self;
            #[inline(always)]
            fn bitand(self, r: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i] & r.0[i];
                }
                Self(o)
            }
        }
        impl BitOr for $name {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, r: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i] | r.0[i];
                }
                Self(o)
            }
        }
        impl BitXor for $name {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, r: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i] ^ r.0[i];
                }
                Self(o)
            }
        }
        impl BitAndAssign for $name {
            #[inline(always)]
            fn bitand_assign(&mut self, r: Self) {
                for i in 0..$lanes {
                    self.0[i] &= r.0[i];
                }
            }
        }
        impl BitOrAssign for $name {
            #[inline(always)]
            fn bitor_assign(&mut self, r: Self) {
                for i in 0..$lanes {
                    self.0[i] |= r.0[i];
                }
            }
        }
        impl BitXorAssign for $name {
            #[inline(always)]
            fn bitxor_assign(&mut self, r: Self) {
                for i in 0..$lanes {
                    self.0[i] ^= r.0[i];
                }
            }
        }
        impl Not for $name {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = !self.0[i];
                }
                Self(o)
            }
        }
        impl AddAssign for $name {
            #[inline(always)]
            fn add_assign(&mut self, r: Self) {
                for i in 0..$lanes {
                    self.0[i] = self.0[i].wrapping_add(r.0[i]);
                }
            }
        }
        impl SubAssign for $name {
            #[inline(always)]
            fn sub_assign(&mut self, r: Self) {
                for i in 0..$lanes {
                    self.0[i] = self.0[i].wrapping_sub(r.0[i]);
                }
            }
        }
        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, concat!(stringify!($name), "({:?})"), &self.0[..])
            }
        }
        impl PartialEq for $name {
            fn eq(&self, other: &Self) -> bool {
                self.0 == other.0
            }
        }
    };
}

avx2_int_type!(U8x64, u8, 64, 0u8);
avx2_int_type!(I8x64, i8, 64, 0i8);
avx2_int_type!(I16x32, i16, 32, 0i16);

impl I16x32 {
    /// High half of the lane-wise widened product: lane `i` =
    /// `(self[i] as i32 * rhs[i] as i32) >> 16`, as `i16`.
    ///
    /// Realized with `pmulh*` (`_mm256_mulhi_epi16` per 256-bit half on AVX2,
    /// `_mm_mulhi_epi16` per 128-bit quarter on the AVX-without-AVX2 arm).
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::I16x32;
    /// let r = I16x32::splat(-32768).mul_high(I16x32::splat(2)).to_array();
    /// assert_eq!(r, [-1; 32]);
    /// ```
    #[inline(always)]
    pub fn mul_high(self, rhs: Self) -> Self {
        let mut o = [0 as i16; 32];
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled at compile time on this arm; `self.0`, `rhs.0` and `o`
            // are 32-element i16 arrays (64 bytes), so the two 32-byte unaligned
            // loads/stores at register offsets 0 and 1 stay in bounds; loadu/storeu need no alignment.
            unsafe {
                let a = self.0.as_ptr().cast::<core::arch::x86_64::__m256i>();
                let b = rhs.0.as_ptr().cast::<core::arch::x86_64::__m256i>();
                let p = o.as_mut_ptr().cast::<core::arch::x86_64::__m256i>();
                for k in 0..2 {
                    let r = core::arch::x86_64::_mm256_mulhi_epi16(
                        core::arch::x86_64::_mm256_loadu_si256(a.add(k)),
                        core::arch::x86_64::_mm256_loadu_si256(b.add(k)),
                    );
                    core::arch::x86_64::_mm256_storeu_si256(p.add(k), r);
                }
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is baseline on x86_64; the arrays are 64 bytes, so the four 16-byte
            // unaligned loads/stores at register offsets 0..4 stay in bounds.
            unsafe {
                let a = self.0.as_ptr().cast::<core::arch::x86_64::__m128i>();
                let b = rhs.0.as_ptr().cast::<core::arch::x86_64::__m128i>();
                let p = o.as_mut_ptr().cast::<core::arch::x86_64::__m128i>();
                for k in 0..4 {
                    let r = core::arch::x86_64::_mm_mulhi_epi16(
                        core::arch::x86_64::_mm_loadu_si128(a.add(k)),
                        core::arch::x86_64::_mm_loadu_si128(b.add(k)),
                    );
                    core::arch::x86_64::_mm_storeu_si128(p.add(k), r);
                }
            }
        }
        Self(o)
    }
}

// AVX2 widen, compiled only with AVX2 enabled; the AVX-without-AVX2 arm realizes
// it in `simd_avx.rs`, and builds without AVX take the scalar backend.
#[cfg(target_feature = "avx2")]
impl I16x32 {
    /// Bytes 0..32 of `v`, sign-extended to `i16`: lane `i` is `v[i] as i16`. The signed
    /// counterpart of `U16x32::from_u8x64_lo`; every `i8`, `-128` included, keeps its value.
    ///
    /// ```
    /// use ndarray::simd::{I16x32, I8x64};
    /// let mut a = [0i8; 64];
    /// a[..4].copy_from_slice(&[i8::MIN, -1, 0, i8::MAX]);
    /// a[32..36].copy_from_slice(&[-2, 5, -128, 127]);
    /// let v = I8x64::from_array(a);
    /// assert_eq!(I16x32::from_i8x64_lo(v).to_array()[..4], [-128, -1, 0, 127]);
    /// assert_eq!(I16x32::from_i8x64_hi(v).to_array()[..4], [-2, 5, -128, 127]);
    /// ```
    #[inline(always)]
    pub fn from_i8x64_lo(v: I8x64) -> Self {
        Self::sign_extend_i8(&v.0.as_chunks::<32>().0[0])
    }

    /// Bytes 32..64 of `v`, sign-extended to `i16`: lane `i` is `v[32 + i] as i16`. See
    /// [`Self::from_i8x64_lo`].
    #[inline(always)]
    pub fn from_i8x64_hi(v: I8x64) -> Self {
        Self::sign_extend_i8(&v.0.as_chunks::<32>().0[1])
    }

    /// The 32 bytes of `bytes`, sign-extended to `i16` with `vpmovsxbw` (16 bytes per
    /// 256-bit result).
    #[inline(always)]
    fn sign_extend_i8(bytes: &[i8; 32]) -> Self {
        let mut out = [0i16; 32];
        // SAFETY: `avx2` is compiled in (this impl's cfg), so the CPU has it. The loads
        // read the two 16-byte halves of the 32-byte `bytes`; the stores write the two
        // 32-byte halves of the 64-byte `out`.
        unsafe {
            let p = bytes.as_ptr() as *const __m128i;
            let o = out.as_mut_ptr() as *mut __m256i;
            for h in 0..2 {
                _mm256_storeu_si256(o.add(h), _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(h))));
            }
        }
        Self(out)
    }
}

// I8x64 / I16x32: AVX2 scalar polyfill — methods matching the AVX-512BW API
impl I8x64 {
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0i8; 64])
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        let mut o = [0i8; 64];
        for i in 0..64 {
            o[i] = self.0[i].wrapping_add(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        let mut o = [0i8; 64];
        for i in 0..64 {
            o[i] = self.0[i].wrapping_sub(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        let mut o = [0i8; 64];
        for i in 0..64 {
            o[i] = self.0[i].min(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        let mut o = [0i8; 64];
        for i in 0..64 {
            o[i] = self.0[i].max(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u64 {
        let mut m: u64 = 0;
        for i in 0..64 {
            if self.0[i] > other.0[i] {
                m |= 1u64 << i;
            }
        }
        m
    }
}

impl I16x32 {
    /// Narrow two 32×i16 vectors to one 64×i8 vector with signed saturation: lanes 0..32
    /// come from `self`, lanes 32..64 from `hi`, each clamped to `-128..=127`.
    ///
    /// ```
    /// use ndarray::simd::I16x32;
    /// let mut a = [0i16; 32];
    /// a[..8].copy_from_slice(&[i16::MIN, -129, -128, -1, 1, 127, 128, i16::MAX]);
    /// let v = I16x32::from_array(a).narrow_saturating_i8(I16x32::splat(-300)).to_array();
    /// assert_eq!(v[..8], [-128, -128, -128, -1, 1, 127, 127, 127]);
    /// assert!(v[32..].iter().all(|&x| x == -128));
    /// ```
    #[inline(always)]
    pub fn narrow_saturating_i8(self, hi: Self) -> I8x64 {
        use core::arch::x86_64::*;
        let mut out = [0i8; 64];
        // SAFETY: SSE2 baseline. The loads read 16-byte quarters of the two 64-byte arrays and
        // the stores write 16-byte quarters of the 64-byte `out`.
        unsafe {
            let o = out.as_mut_ptr() as *mut __m128i;
            for (h, src) in [&self.0, &hi.0].into_iter().enumerate() {
                let p = src.as_ptr() as *const __m128i;
                _mm_storeu_si128(o.add(2 * h), _mm_packs_epi16(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1))));
                _mm_storeu_si128(
                    o.add(2 * h + 1),
                    _mm_packs_epi16(_mm_loadu_si128(p.add(2)), _mm_loadu_si128(p.add(3))),
                );
            }
        }
        I8x64(out)
    }

    /// Narrow two 32×i16 vectors to one 64×u8 vector with saturation: lanes 0..32 come
    /// from `self`, lanes 32..64 from `hi`, each clamped to `0..=255`.
    ///
    /// ```
    /// use ndarray::simd::I16x32;
    /// let mut a = [0i16; 32];
    /// a[..8].copy_from_slice(&[i16::MIN, -1, 0, 1, 254, 255, 256, i16::MAX]);
    /// let v = I16x32::from_array(a).narrow_saturating_u8(I16x32::splat(300)).to_array();
    /// assert_eq!(v[..8], [0, 0, 0, 1, 254, 255, 255, 255]);
    /// assert!(v[32..].iter().all(|&x| x == 255));
    /// ```
    #[inline(always)]
    pub fn narrow_saturating_u8(self, hi: Self) -> U8x64 {
        use core::arch::x86_64::*;
        let mut out = [0u8; 64];
        // SAFETY: as in `narrow_saturating_i8`; `packuswb` saturates signed i16 to 0..=255.
        unsafe {
            let o = out.as_mut_ptr() as *mut __m128i;
            for (h, src) in [&self.0, &hi.0].into_iter().enumerate() {
                let p = src.as_ptr() as *const __m128i;
                _mm_storeu_si128(o.add(2 * h), _mm_packus_epi16(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1))));
                _mm_storeu_si128(
                    o.add(2 * h + 1),
                    _mm_packus_epi16(_mm_loadu_si128(p.add(2)), _mm_loadu_si128(p.add(3))),
                );
            }
        }
        U8x64(out)
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self([0i16; 32])
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        let mut o = [0i16; 32];
        for i in 0..32 {
            o[i] = self.0[i].wrapping_add(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        let mut o = [0i16; 32];
        for i in 0..32 {
            o[i] = self.0[i].wrapping_sub(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        let mut o = [0i16; 32];
        for i in 0..32 {
            o[i] = self.0[i].min(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        let mut o = [0i16; 32];
        for i in 0..32 {
            o[i] = self.0[i].max(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u32 {
        let mut m: u32 = 0;
        for i in 0..32 {
            if self.0[i] > other.0[i] {
                m |= 1u32 << i;
            }
        }
        m
    }
}

// ── U8x64 byte-level operations (scalar fallback for AVX2 tier) ──────────
// These match the AVX-512 U8x64 methods in simd_avx512.rs.
impl U8x64 {
    /// Byte-wise equality mask: bit i set if self\[i\] == other\[i\].
    ///
    /// Composed from two native AVX2 `U8x32::cmpeq_mask` calls (lanes
    /// 0..32 in the low half, 32..64 in the high half) instead of a
    /// 64-iteration scalar loop — AVX2's natural byte width is 32, not 64
    /// (see the `U8x32` module doc above), and `U8x32` already carries the
    /// `_mm256_cmpeq_epi8` + `_mm256_movemask_epi8` realization.
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u64 {
        let lo = U8x32::from_slice(&self.0[..32]).cmpeq_mask(U8x32::from_slice(&other.0[..32]));
        let hi = U8x32::from_slice(&self.0[32..]).cmpeq_mask(U8x32::from_slice(&other.0[32..]));
        (lo as u64) | ((hi as u64) << 32)
    }

    /// Shift right each 16-bit lane by imm bits (operates on pairs of u8 as u16).
    #[inline(always)]
    pub fn shr_epi16(self, imm: u32) -> Self {
        let mut out = [0u8; 64];
        for i in (0..64).step_by(2) {
            let val = u16::from_le_bytes([self.0[i], self.0[i + 1]]);
            let shifted = val >> imm;
            let bytes = shifted.to_le_bytes();
            out[i] = bytes[0];
            out[i + 1] = bytes[1];
        }
        Self(out)
    }

    /// Saturating unsigned subtraction: max(a - b, 0) per byte.
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        U8x32::from_slice(&self.0[..32])
            .saturating_sub(U8x32::from_slice(&other.0[..32]))
            .copy_to_slice(&mut out[..32]);
        U8x32::from_slice(&self.0[32..])
            .saturating_sub(U8x32::from_slice(&other.0[32..]))
            .copy_to_slice(&mut out[32..]);
        Self(out)
    }

    // ── Tier 1+2: seismon rasterizer primitives (AVX2 scalar fallbacks) ──

    #[inline(always)]
    pub fn pairwise_avg(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = ((self.0[i] as u16 + other.0[i] as u16 + 1) >> 1) as u8;
        }
        Self(out)
    }
    /// Byte-wise UNSIGNED greater-than mask: bit i set if self\[i\] > other\[i\].
    ///
    /// Composed from two native AVX2 `U8x32::cmpgt_mask` calls, which
    /// already carry the sign-bias XOR trick AVX2 needs to get an unsigned
    /// compare out of the signed-only `_mm256_cmpgt_epi8` (see that
    /// method's doc comment). Do not replace this with a signed compare —
    /// unsigned ordering is the entire reason the bias exists.
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u64 {
        let lo = U8x32::from_slice(&self.0[..32]).cmpgt_mask(U8x32::from_slice(&other.0[..32]));
        let hi = U8x32::from_slice(&self.0[32..]).cmpgt_mask(U8x32::from_slice(&other.0[32..]));
        (lo as u64) | ((hi as u64) << 32)
    }
    #[inline(always)]
    pub fn mask_blend(mask: u64, a: Self, b: Self) -> Self {
        let mut out = [0u8; 64];
        let lo = U8x32::bits_to_msb_bytes(mask as u32);
        let hi = U8x32::bits_to_msb_bytes((mask >> 32) as u32);
        U8x32::mask_blend(lo, U8x32::from_slice(&b.0[..32]), U8x32::from_slice(&a.0[..32]))
            .copy_to_slice(&mut out[..32]);
        U8x32::mask_blend(hi, U8x32::from_slice(&b.0[32..]), U8x32::from_slice(&a.0[32..]))
            .copy_to_slice(&mut out[32..]);
        Self(out)
    }
    #[inline(always)]
    pub fn shl_epi16(self, imm: u32) -> Self {
        let mut out = [0u8; 64];
        for i in (0..64).step_by(2) {
            let v = u16::from_le_bytes([self.0[i], self.0[i + 1]]);
            let s = if imm < 16 { v << imm } else { 0 };
            let b = s.to_le_bytes();
            out[i] = b[0];
            out[i + 1] = b[1];
        }
        Self(out)
    }
    #[inline(always)]
    pub unsafe fn mask_store(self, ptr: *mut u8, mask: u64) {
        for i in 0..64 {
            if mask & (1 << i) != 0 {
                *ptr.add(i) = self.0[i];
            }
        }
    }
    #[inline(always)]
    pub fn saturating_add(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        U8x32::from_slice(&self.0[..32])
            .saturating_add(U8x32::from_slice(&other.0[..32]))
            .copy_to_slice(&mut out[..32]);
        U8x32::from_slice(&self.0[32..])
            .saturating_add(U8x32::from_slice(&other.0[32..]))
            .copy_to_slice(&mut out[32..]);
        Self(out)
    }
    #[inline(always)]
    pub fn permute_bytes(self, idx: Self) -> Self {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = self.0[(idx.0[i] & 63) as usize];
        }
        Self(out)
    }
    #[inline(always)]
    pub fn movemask(self) -> u64 {
        let mut m: u64 = 0;
        for i in 0..64 {
            if self.0[i] & 0x80 != 0 {
                m |= 1 << i;
            }
        }
        m
    }

    /// Interleave low bytes within each 128-bit lane.
    #[inline(always)]
    pub fn unpack_lo_epi8(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        // Operates per 16-byte lane (4 lanes in 512-bit)
        for lane in 0..4 {
            let base = lane * 16;
            for i in 0..8 {
                out[base + i * 2] = self.0[base + i];
                out[base + i * 2 + 1] = other.0[base + i];
            }
        }
        Self(out)
    }

    /// Interleave high bytes within each 128-bit lane.
    #[inline(always)]
    pub fn unpack_hi_epi8(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        for lane in 0..4 {
            let base = lane * 16;
            for i in 0..8 {
                out[base + i * 2] = self.0[base + 8 + i];
                out[base + i * 2 + 1] = other.0[base + 8 + i];
            }
        }
        Self(out)
    }

    /// Reduce min/max (not in macro).
    #[inline(always)]
    pub fn reduce_min(self) -> u8 {
        *self.0.iter().min().unwrap()
    }
    #[inline(always)]
    pub fn reduce_max(self) -> u8 {
        *self.0.iter().max().unwrap()
    }
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        let mut o = [0u8; 64];
        for i in 0..64 {
            o[i] = self.0[i].min(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        let mut o = [0u8; 64];
        for i in 0..64 {
            o[i] = self.0[i].max(other.0[i]);
        }
        Self(o)
    }

    /// Byte-wise shuffle: use `self` as a LUT, `idx` selects bytes within each 16-byte lane.
    #[inline(always)]
    pub fn shuffle_bytes(self, idx: Self) -> Self {
        let mut out = [0u8; 64];
        for lane in 0..4 {
            let b = lane * 16;
            for i in 0..16 {
                out[b + i] = self.0[b + (idx.0[b + i] & 0x0F) as usize];
            }
        }
        Self(out)
    }

    /// Sum all 64 bytes into a single `u64` without wrapping.
    #[inline(always)]
    pub fn sum_bytes_u64(self) -> u64 {
        self.0.iter().map(|&b| b as u64).sum()
    }

    /// Build a nibble-popcount lookup table (replicated across 4 x 16-byte lanes).
    #[inline(always)]
    pub fn nibble_popcount_lut() -> Self {
        let lane: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
        let mut arr = [0u8; 64];
        for l in 0..4 {
            arr[l * 16..(l + 1) * 16].copy_from_slice(&lane);
        }
        Self(arr)
    }
}

avx2_int_type!(I32x16, i32, 16, 0i32);
avx2_int_type!(I64x8, i64, 8, 0i64);
avx2_int_type!(U16x32, u16, 32, 0u16);
avx2_int_type!(U32x16, u32, 16, 0u32);
avx2_int_type!(U64x8, u64, 8, 0u64);

impl U16x32 {
    /// High half of the lane-wise widened product: lane `i` =
    /// `(self[i] as u32 * rhs[i] as u32) >> 16`, as `u16`.
    ///
    /// Realized with `pmulh*` (`_mm256_mulhi_epu16` per 256-bit half on AVX2,
    /// `_mm_mulhi_epu16` per 128-bit quarter on the AVX-without-AVX2 arm).
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let r = U16x32::splat(0x8000).mul_high(U16x32::splat(4)).to_array();
    /// assert_eq!(r, [2; 32]);
    /// ```
    #[inline(always)]
    pub fn mul_high(self, rhs: Self) -> Self {
        let mut o = [0 as u16; 32];
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled at compile time on this arm; `self.0`, `rhs.0` and `o`
            // are 32-element u16 arrays (64 bytes), so the two 32-byte unaligned
            // loads/stores at register offsets 0 and 1 stay in bounds; loadu/storeu need no alignment.
            unsafe {
                let a = self.0.as_ptr().cast::<core::arch::x86_64::__m256i>();
                let b = rhs.0.as_ptr().cast::<core::arch::x86_64::__m256i>();
                let p = o.as_mut_ptr().cast::<core::arch::x86_64::__m256i>();
                for k in 0..2 {
                    let r = core::arch::x86_64::_mm256_mulhi_epu16(
                        core::arch::x86_64::_mm256_loadu_si256(a.add(k)),
                        core::arch::x86_64::_mm256_loadu_si256(b.add(k)),
                    );
                    core::arch::x86_64::_mm256_storeu_si256(p.add(k), r);
                }
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is baseline on x86_64; the arrays are 64 bytes, so the four 16-byte
            // unaligned loads/stores at register offsets 0..4 stay in bounds.
            unsafe {
                let a = self.0.as_ptr().cast::<core::arch::x86_64::__m128i>();
                let b = rhs.0.as_ptr().cast::<core::arch::x86_64::__m128i>();
                let p = o.as_mut_ptr().cast::<core::arch::x86_64::__m128i>();
                for k in 0..4 {
                    let r = core::arch::x86_64::_mm_mulhi_epu16(
                        core::arch::x86_64::_mm_loadu_si128(a.add(k)),
                        core::arch::x86_64::_mm_loadu_si128(b.add(k)),
                    );
                    core::arch::x86_64::_mm_storeu_si128(p.add(k), r);
                }
            }
        }
        Self(o)
    }
}

impl U32x16 {
    /// Full 64-bit product of the even `u32` lanes: lane `k` (0..8) =
    /// `(self[2k] as u64) * (rhs[2k] as u64)`. Odd lanes are ignored.
    ///
    /// Realized with `pmuludq` (`_mm256_mul_epu32` per 256-bit half on AVX2,
    /// `_mm_mul_epu32` per 128-bit quarter on the AVX-without-AVX2 arm).
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::U32x16;
    /// let a = U32x16::splat(u32::MAX);
    /// let w = a.mul_widen_even(a).to_array();
    /// assert_eq!(w, [u64::from(u32::MAX) * u64::from(u32::MAX); 8]);
    /// ```
    #[inline(always)]
    pub fn mul_widen_even(self, rhs: Self) -> U64x8 {
        let mut o = [0u64; 8];
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: AVX2 is enabled at compile time on this arm; inputs are 64-byte arrays and
            // `o` is 64 bytes, so the two 32-byte unaligned loads/stores at register offsets 0
            // and 1 stay in bounds. Register k yields u64 lanes 4k..4k+4.
            unsafe {
                let a = self.0.as_ptr().cast::<core::arch::x86_64::__m256i>();
                let b = rhs.0.as_ptr().cast::<core::arch::x86_64::__m256i>();
                let p = o.as_mut_ptr().cast::<core::arch::x86_64::__m256i>();
                for k in 0..2 {
                    let r = core::arch::x86_64::_mm256_mul_epu32(
                        core::arch::x86_64::_mm256_loadu_si256(a.add(k)),
                        core::arch::x86_64::_mm256_loadu_si256(b.add(k)),
                    );
                    core::arch::x86_64::_mm256_storeu_si256(p.add(k), r);
                }
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            // SAFETY: SSE2 is baseline on x86_64; inputs and `o` are 64 bytes, so the four
            // 16-byte unaligned loads/stores at register offsets 0..4 stay in bounds.
            // Register k yields u64 lanes 2k..2k+2.
            unsafe {
                let a = self.0.as_ptr().cast::<core::arch::x86_64::__m128i>();
                let b = rhs.0.as_ptr().cast::<core::arch::x86_64::__m128i>();
                let p = o.as_mut_ptr().cast::<core::arch::x86_64::__m128i>();
                for k in 0..4 {
                    let r = core::arch::x86_64::_mm_mul_epu32(
                        core::arch::x86_64::_mm_loadu_si128(a.add(k)),
                        core::arch::x86_64::_mm_loadu_si128(b.add(k)),
                    );
                    core::arch::x86_64::_mm_storeu_si128(p.add(k), r);
                }
            }
        }
        U64x8(o)
    }
}

/// u64 ARX rotate — the BLAKE2b / argon2 lane, and the mask family's
/// word rotate.
///
/// **Measured not to vectorize from scalar source**: the codegen oracle
/// (`.claude/knowledge/simd-codegen-oracle/`) tried three spellings
/// (`u64::rotate_right`, an explicit shift-or with a runtime amount, and the
/// same with BLAKE2b's constants 32/24/16/63) and every one came back
/// 0 packed, one `rorq`/`rolq` per lane — re-confirmed 2026-09-14 on the
/// shipped method itself (`rotate_left_lib_u64x8`: 0 packed / 8 `rolq`).
/// LLVM declines the 64-bit *operation*, not the rotate *idiom*.
///
/// So this is the one place in the AVX2 backend where the array polyfill's
/// lane loop is replaced by an intrinsic realization: AVX2 has no packed
/// 64-bit rotate, but it has uniform-count packed 64-bit shifts, so a rotate
/// is `vpsllq` + `vpsrlq` + `vpor` per 256-bit half — the same lowering LLVM
/// applies on its own to the u32 lane's `rotate_left(12)`. The native
/// `VPROLVQ`/`VPRORVQ` single-instruction form lives on `simd_avx512`'s
/// `U64x8`. Bit-exact with `u64::rotate_left` for every `n` (the count is
/// reduced mod 64 and the zero case returned early, so no shift ever reaches
/// 64). See `.claude/knowledge/crypto-lane-status.md`.
impl U64x8 {
    /// The two 256-bit halves of the 64-byte-aligned array, loaded once.
    #[inline(always)]
    fn avx2_halves(self) -> (__m256i, __m256i) {
        // SAFETY: this file is the AVX2 backend. `simd.rs` selects it whenever
        // `avx512f` is not compiled in: a `.cargo/config-v3.toml` build, or the
        // default `target-cpu=native` on a host without AVX-512. That choice
        // is not enforced by the arm's cfg —
        // a build whose RUSTFLAGS replaced the config compiles this arm too
        // and is "not a supported execution target for it (it would SIGILL)",
        // as `simd.rs`'s arm note says. So the obligation is the CALLER's:
        // AVX2 must be present at run time on any host this arm runs on
        // (the same footing the native `U16x16` below already stands on). The
        // memory half is proven here: the array is `#[repr(align(64))]` and
        // 64 bytes long, so both 32-byte loads are in bounds (`loadu` needs
        // no alignment regardless).
        unsafe {
            let p = self.0.as_ptr() as *const __m256i;
            (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)))
        }
    }

    /// Store two 256-bit halves back into a fresh `[u64; 8]` (8-byte aligned
    /// local; the `#[repr(align(64))]` lives on the wrapper it is moved into,
    /// which is why the stores below are `storeu`, never `store`).
    #[inline(always)]
    fn from_avx2_halves(lo: __m256i, hi: __m256i) -> Self {
        let mut o = [0u64; 8];
        // SAFETY: see `avx2_halves`; two 32-byte stores into a 64-byte array.
        unsafe {
            let p = o.as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(p, lo);
            _mm256_storeu_si256(p.add(1), hi);
        }
        Self(o)
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// `(x << n) | (x >> (64 - n))` per 64-bit lane on one 256-bit half,
    /// with `1 <= n <= 63` guaranteed by the callers. `_mm256_sll_epi64` /
    /// `_mm256_srl_epi64` take the count from the low 64 bits of an xmm
    /// (uniform across lanes), which is exactly a runtime-variable rotate.
    #[inline(always)]
    fn rotl_half(v: __m256i, n: u32) -> __m256i {
        debug_assert!((1..=63).contains(&n));
        // SAFETY: AVX2 (see `avx2_halves`). Shift counts are in `1..=63`, so
        // neither packed shift is by 64 or more (which would zero the lane
        // and break the rotate identity).
        unsafe {
            let l = _mm256_sll_epi64(v, _mm_cvtsi32_si128(n as i32));
            let r = _mm256_srl_epi64(v, _mm_cvtsi32_si128((64 - n) as i32));
            _mm256_or_si256(l, r)
        }
    }

    /// Lane-wise left-rotate by `n` bits. `n` is taken mod 64.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        let n = n % 64;
        if n == 0 {
            return self;
        }
        let (lo, hi) = self.avx2_halves();
        Self::from_avx2_halves(Self::rotl_half(lo, n), Self::rotl_half(hi, n))
    }

    /// Lane-wise right-rotate by `n` bits — BLAKE2b's direction.
    /// `rotr(n) == rotl(64 - n)` exactly; kept distinct because BLAKE2b and
    /// argon2 are specified in terms of right rotation.
    #[inline(always)]
    pub fn rotate_right(self, n: u32) -> Self {
        let n = n % 64;
        if n == 0 {
            return self;
        }
        let (lo, hi) = self.avx2_halves();
        Self::from_avx2_halves(Self::rotl_half(lo, 64 - n), Self::rotl_half(hi, 64 - n))
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Lane-wise `lo32(self) × lo32(rhs)` as an exact `u64` — the widening
    /// 32×32→64 multiply (`VPMULUDQ`, one per 256-bit half). The high 32
    /// bits of every input lane are ignored; the product cannot overflow.
    /// argon2's BlaMka multiply; see the AVX-512 backend for the contract.
    #[inline(always)]
    pub fn mul_lo32(self, rhs: Self) -> Self {
        let (a_lo, a_hi) = self.avx2_halves();
        let (b_lo, b_hi) = rhs.avx2_halves();
        // SAFETY: same obligation as `avx2_halves` — AVX2 is present on any
        // host this arm runs on; `_mm256_mul_epu32` operates on register
        // values only.
        unsafe { Self::from_avx2_halves(_mm256_mul_epu32(a_lo, b_lo), _mm256_mul_epu32(a_hi, b_hi)) }
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// 8×8 transpose of `u64` words across eight registers:
    /// `out[i]` lane `j` == `rows[j]` lane `i`.
    ///
    /// This is a *physical* cross-lane move, for the case where a lane-wise
    /// consumer genuinely needs the other orientation (argon2's row pass →
    /// column pass: a column `G` reads words that live in eight different
    /// lanes). Where a consumer can read the other orientation by index
    /// instead, prefer that; this is the materialization step, not the model.
    ///
    /// Four 4×4 `unpack` + `vperm2i128` blocks, 8 shuffles each.
    #[inline(always)]
    pub fn transpose8(rows: [Self; 8]) -> [Self; 8] {
        // Four 4×4 blocks. Block (bi, bj) is input rows 4bi.. , 256-bit half bj;
        // it lands transposed in output rows 4bj.. , half bi. The off-diagonal
        // blocks swapping places is only a choice of destination, not a move.
        let halves = rows.map(|v| v.avx2_halves());
        // Every (row, half) slot is overwritten below; `halves` only seeds the array.
        let mut out = halves;
        for bi in 0..2 {
            for bj in 0..2 {
                let h = |k: usize| {
                    if bj == 0 {
                        halves[4 * bi + k].0
                    } else {
                        halves[4 * bi + k].1
                    }
                };
                // SAFETY: as `avx2_halves` — AVX2 present on any host this arm
                // runs on; register ops only.
                let c = unsafe {
                    let t0 = _mm256_unpacklo_epi64(h(0), h(1));
                    let t1 = _mm256_unpackhi_epi64(h(0), h(1));
                    let t2 = _mm256_unpacklo_epi64(h(2), h(3));
                    let t3 = _mm256_unpackhi_epi64(h(2), h(3));
                    [
                        _mm256_permute2x128_si256::<0x20>(t0, t2),
                        _mm256_permute2x128_si256::<0x20>(t1, t3),
                        _mm256_permute2x128_si256::<0x31>(t0, t2),
                        _mm256_permute2x128_si256::<0x31>(t1, t3),
                    ]
                };
                for k in 0..4 {
                    if bi == 0 {
                        out[4 * bj + k].0 = c[k];
                    } else {
                        out[4 * bj + k].1 = c[k];
                    }
                }
            }
        }
        out.map(|(lo, hi)| Self::from_avx2_halves(lo, hi))
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
/// Lane-wise variable shifts for the mask family's word ops (the Morton hex
/// neighbour shift composes `and`/`shl`/`or` over `U64x8`). Same signature as
/// the AVX-512 / NEON / WASM / scalar backends: the count is a per-lane
/// vector, so a uniform shift is `x << U64x8::splat(n)`. Counts of 64 or more
/// are not a portable contract — this backend zeroes the lane (`VPSLLVQ` /
/// `VPSRLVQ` semantics) while the scalar backend's `<<` would overflow — so
/// callers keep every count below 64, as the mask ops do.
///
/// ```
/// use ndarray::simd::U64x8;
/// let x = U64x8::splat(1);
/// let counts = U64x8::from_array([0, 1, 2, 3, 4, 5, 6, 63]);
/// let left = x << counts;
/// assert_eq!(left.to_array(), [1, 2, 4, 8, 16, 32, 64, 1 << 63]);
/// let right = left >> counts;
/// assert_eq!(right.to_array(), [1; 8]);
/// ```
impl Shl<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        debug_assert!(rhs.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        let (lo, hi) = self.avx2_halves();
        let (clo, chi) = rhs.avx2_halves();
        // SAFETY: same obligation as `avx2_halves` — AVX2 must be present at
        // run time, the caller's obligation, not a compile-time guarantee; `_mm256_sllv_epi64`
        // is an AVX2 instruction operating on the register values only.
        unsafe { Self::from_avx2_halves(_mm256_sllv_epi64(lo, clo), _mm256_sllv_epi64(hi, chi)) }
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
/// Lane-wise variable right shift; see the `Shl<Self>` impl above for the
/// count contract and a worked example (the two are inverses below 64).
impl Shr<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        debug_assert!(rhs.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        let (lo, hi) = self.avx2_halves();
        let (clo, chi) = rhs.avx2_halves();
        // SAFETY: as for `shl` — AVX2 present by the arm's contract;
        // `_mm256_srlv_epi64` touches registers only.
        unsafe { Self::from_avx2_halves(_mm256_srlv_epi64(lo, clo), _mm256_srlv_epi64(hi, chi)) }
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl U32x16 {
    /// The two 256-bit halves of the 64-byte array; see `U64x8::avx2_halves`
    /// for the run-time AVX2 obligation and why both loads are in bounds.
    #[inline(always)]
    fn avx2_halves(self) -> (__m256i, __m256i) {
        // SAFETY: as for `U64x8::avx2_halves`: 64-byte array, two 32-byte
        // unaligned loads, AVX2 present by this arm's contract.
        unsafe {
            let p = self.0.as_ptr() as *const __m256i;
            (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)))
        }
    }

    /// Store two 256-bit halves into a fresh `[u32; 16]`.
    #[inline(always)]
    fn from_avx2_halves(lo: __m256i, hi: __m256i) -> Self {
        let mut o = [0u32; 16];
        // SAFETY: see `avx2_halves`; two 32-byte stores into a 64-byte array.
        unsafe {
            let p = o.as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(p, lo);
            _mm256_storeu_si256(p.add(1), hi);
        }
        Self(o)
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
/// Lane-wise variable left shift (`VPSLLVD` per 256-bit half). Counts stay
/// below 32 by the callers' contract, as on every other arm.
///
/// ```
/// use ndarray::simd::U32x16;
/// let x = U32x16::splat(1);
/// let n = U32x16::from_array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 23, 31]);
/// let left = x << n;
/// assert_eq!(left.to_array()[14], 1 << 23);
/// assert_eq!((left >> n).to_array(), [1; 16]);
/// ```
impl Shl<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        debug_assert!(rhs.to_array().iter().all(|&n| n < 32), "U32x16 shift counts are a caller contract: < 32");
        let (lo, hi) = self.avx2_halves();
        let (clo, chi) = rhs.avx2_halves();
        // SAFETY: AVX2 present by the arm's contract; register-only ops.
        unsafe { Self::from_avx2_halves(_mm256_sllv_epi32(lo, clo), _mm256_sllv_epi32(hi, chi)) }
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
/// Lane-wise variable right shift (`VPSRLVD`); see `Shl<Self>` above.
impl Shr<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        debug_assert!(rhs.to_array().iter().all(|&n| n < 32), "U32x16 shift counts are a caller contract: < 32");
        let (lo, hi) = self.avx2_halves();
        let (clo, chi) = rhs.avx2_halves();
        // SAFETY: as for `shl`.
        unsafe { Self::from_avx2_halves(_mm256_srlv_epi32(lo, clo), _mm256_srlv_epi32(hi, chi)) }
    }
}

/// BLAKE3 `hash_many` shuffle surface — the transpose network's four unpacks
/// and two half-concatenations, at DEGREE 16.
///
/// **Why these live on `U32x16` and not on a half-width type.** BLAKE3's
/// AVX2 backend is DEGREE 8 over `__m256i`. Two of those fit in one
/// `U32x16`, and every operation in `hash_many` is either lane-wise
/// (add / xor / rotate) or confined *within* a 128- or 256-bit lane — which
/// is exactly what the methods below preserve. The two 8-lane groups
/// therefore never interact, and the algorithm runs on both at once as
/// DEGREE 16 with no cross-talk. A `U32x8` is neither needed nor wanted
/// (operator ruling, 2026-07-28: a half-width type standing in for the lane
/// the substrate actually uses is an absolute no-go).
///
/// Semantics are x86's, applied to **each 256-bit half independently**:
/// `interleave_*_u32` / `interleave_*_u64` reproduce
/// `_mm256_unpack{lo,hi}_epi{32,64}` within each 128-bit quad, and
/// `concat_{lo,hi}_halves` reproduce
/// `_mm256_permute2x128_si256(_, _, 0x20 / 0x31)` within each 256-bit half.
/// The per-lane structure is load-bearing: BLAKE3's transpose is defined in
/// terms of it, so a "helpful" whole-vector interleave would compute a
/// different permutation and produce wrong hashes with no compile error.
///
/// Every body is a plain index loop. The codegen oracle
/// (`.claude/knowledge/simd-codegen-oracle/`) measured this exact shape:
/// fixed two-source permutations written as index loops compile to real
/// packed shuffles, and a transpose composed from them emits
/// `vpunpcklqdq` / `vpermq` / `vinserti128`. No `unsafe`, no `core::arch`,
/// no intrinsic override earned. See
/// `.claude/knowledge/blake3-on-ndarray-simd.md`.
impl U32x16 {
    /// `_mm256_unpacklo_epi32` per 256-bit half: within each 128-bit quad,
    /// interleave the low two `u32` of each operand.
    #[inline(always)]
    pub fn interleave_lo_u32(self, other: Self) -> Self {
        let (a, b) = (self.to_array(), other.to_array());
        let mut o = [0u32; 16];
        for q in 0..4 {
            let i = 4 * q;
            o[i] = a[i];
            o[i + 1] = b[i];
            o[i + 2] = a[i + 1];
            o[i + 3] = b[i + 1];
        }
        Self::from_array(o)
    }

    /// `_mm256_unpackhi_epi32` per 256-bit half: within each 128-bit quad,
    /// interleave the high two `u32` of each operand.
    #[inline(always)]
    pub fn interleave_hi_u32(self, other: Self) -> Self {
        let (a, b) = (self.to_array(), other.to_array());
        let mut o = [0u32; 16];
        for q in 0..4 {
            let i = 4 * q;
            o[i] = a[i + 2];
            o[i + 1] = b[i + 2];
            o[i + 2] = a[i + 3];
            o[i + 3] = b[i + 3];
        }
        Self::from_array(o)
    }

    /// `_mm256_unpacklo_epi64` per 256-bit half: within each 128-bit quad,
    /// the low `u64` of each operand.
    #[inline(always)]
    pub fn interleave_lo_u64(self, other: Self) -> Self {
        let (a, b) = (self.to_array(), other.to_array());
        let mut o = [0u32; 16];
        for q in 0..4 {
            let i = 4 * q;
            o[i] = a[i];
            o[i + 1] = a[i + 1];
            o[i + 2] = b[i];
            o[i + 3] = b[i + 1];
        }
        Self::from_array(o)
    }

    /// `_mm256_unpackhi_epi64` per 256-bit half: within each 128-bit quad,
    /// the high `u64` of each operand.
    #[inline(always)]
    pub fn interleave_hi_u64(self, other: Self) -> Self {
        let (a, b) = (self.to_array(), other.to_array());
        let mut o = [0u32; 16];
        for q in 0..4 {
            let i = 4 * q;
            o[i] = a[i + 2];
            o[i + 1] = a[i + 3];
            o[i + 2] = b[i + 2];
            o[i + 3] = b[i + 3];
        }
        Self::from_array(o)
    }

    /// `_mm256_permute2x128_si256(a, b, 0x20)` per 256-bit half: the low
    /// 128-bit lane of each operand, concatenated.
    ///
    /// Only the two immediates BLAKE3's transpose uses are exposed, as named
    /// methods rather than a generic `const IMM` permute: the remaining
    /// immediates would have no caller and no parity test.
    #[inline(always)]
    pub fn concat_lo_halves(self, other: Self) -> Self {
        let (a, b) = (self.to_array(), other.to_array());
        let mut o = [0u32; 16];
        for h in 0..2 {
            let i = 8 * h;
            o[i..i + 4].copy_from_slice(&a[i..i + 4]);
            o[i + 4..i + 8].copy_from_slice(&b[i..i + 4]);
        }
        Self::from_array(o)
    }

    /// `_mm256_permute2x128_si256(a, b, 0x31)` per 256-bit half: the high
    /// 128-bit lane of each operand, concatenated.
    #[inline(always)]
    pub fn concat_hi_halves(self, other: Self) -> Self {
        let (a, b) = (self.to_array(), other.to_array());
        let mut o = [0u32; 16];
        for h in 0..2 {
            let i = 8 * h;
            o[i..i + 4].copy_from_slice(&a[i + 4..i + 8]);
            o[i + 4..i + 8].copy_from_slice(&b[i + 4..i + 8]);
        }
        Self::from_array(o)
    }

    /// One butterfly exchange at block granularity `G` elements — the general
    /// form of the whole unpack / lane-exchange family, parameterized by
    /// granularity instead of one method per width.
    ///
    /// `G = 1` is the 32-bit unpack, `G = 2` the 64-bit unpack, `G = 4` the
    /// 128-bit lane exchange, and `G = 8` the 256-bit half exchange that a
    /// 512-bit lane additionally needs and for which no AVX2 intrinsic exists.
    /// `G` is a const parameter, so every shuffle pattern is compile-time
    /// constant — the same property a hand-written intrinsic has, and the
    /// precondition for LLVM to select a shuffle rather than an indexed copy.
    ///
    /// Four stages over this (`G` = 1, 2, 4, 8, pairing row `r` with `r | G`)
    /// compose a complete 16x16 transpose. Measured as
    /// `transpose_16x16_composed`: **79 packed / 0 scalar-lane-arith**, 19 of
    /// them real shuffles. The same transpose written as one monolithic index
    /// loop measures **0 packed** — 1088 bytes of stack and a 256-iteration
    /// scalar copy. The spelling is the entire difference. See
    /// `.claude/knowledge/blake3-on-ndarray-simd.md`.
    ///
    /// No intrinsic override is earned: the generic form does not fail.
    #[inline(always)]
    pub fn exchange<const G: usize>(self, other: Self) -> (Self, Self) {
        let (l, h) = (self.to_array(), other.to_array());
        let mut nl = [0u32; 16];
        let mut nh = [0u32; 16];
        for c in 0..16 {
            nl[c] = if c & G == 0 { l[c] } else { h[c ^ G] };
            nh[c] = if c & G != 0 { h[c] } else { l[c ^ G] };
        }
        (Self::from_array(nl), Self::from_array(nh))
    }
}

impl U32x16 {
    /// Lane-wise left-rotate by `n` bits — the ARX rotate (matches
    /// `u32::rotate_left`), completing `Add` + `BitXor` for ChaCha20/BLAKE.
    /// This arm's `U32x16` is the `[u32; 16]` polyfill (native `2× __m256i` is
    /// the deferred TD-SIMD-3 lowering), so the rotate is a per-lane
    /// `u32::rotate_left` loop — bit-identical to the scalar tier and to the
    /// native `VPROLVD` path, the shared parity reference.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        let mut out = [0u32; 16];
        for i in 0..16 {
            out[i] = self.0[i].rotate_left(n);
        }
        Self(out)
    }

    /// Lane-wise equality as a packed 16-bit bitmask.
    ///
    /// Bit `i` of the result is set iff `self.lane(i) == other.lane(i)`. Bit
    /// order is **LSB-first**: lane `0` occupies bit `0`. Same convention as
    /// [`I32x16::cmpge_zero_mask`] and [`I32x16::gt_bitmask`].
    ///
    /// Edge cases: equality is exact bitwise comparison over the full 32-bit
    /// range, so `u32::MAX` and `0` behave like any other value — no
    /// saturation, wrapping, or signedness question arises.
    ///
    /// Plain index loop over the array polyfill; see [`I32x16::gt_bitmask`]
    /// for why no intrinsic override is earned.
    #[inline(always)]
    pub fn eq_bitmask(self, other: Self) -> u16 {
        let mut mask = 0u16;
        for i in 0..16 {
            if self.0[i] == other.0[i] {
                mask |= 1 << i;
            }
        }
        mask
    }
}

// 256-bit int lanes — scalar polyfills filling the gap surfaced by the
// 2026-05-20 matrix audit. None of these had wrappers anywhere except
// for `U32x8` / `U64x4` in `simd_nightly`. Adding `U16x16`, `U32x8`,
// `U64x4`, `I32x8`, `I64x4` here mirrors the existing 512-bit polyfill
// pattern (`[$elem; $lanes]` storage, align 64). Native AVX2 `__m256i`
// upgrades for these are TD-SIMD-3 (the same fold-into-real-SIMD task
// already tracked for the 512-bit polyfills above).
// ── U16x16 — native AVX2 `__m256i` (16 × u16) ───────────────────────────────
// TD-T22 / TD-SIMD-3 lowering: previously `avx2_int_type!(U16x16, ...)` — a
// scalar `[u16; 16]` polyfill. Now a real `__m256i` wrapper so the PQ4-ADC
// FastScan u16 accumulate (turbovec's AVX2 search kernel) runs on hardware.
// Method set mirrors the native `U16x32` in `simd_avx512.rs:1200`, narrowed to
// 256-bit `_mm256_*_epi16`. A 256-bit register is valid on both AVX2 and
// AVX-512 hosts, so both `simd.rs` dispatch arms re-export this one native type
// (replacing the scalar polyfill that the v4 arm pulled via `simd_avx512`).
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U16x16(pub __m256i);

impl U16x16 {
    pub const LANES: usize = 16;

    #[inline(always)]
    pub fn splat(v: u16) -> Self {
        Self(unsafe { _mm256_set1_epi16(v as i16) })
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { _mm256_setzero_si256() })
    }

    #[inline(always)]
    pub fn from_slice(s: &[u16]) -> Self {
        assert!(s.len() >= 16);
        // SAFETY: 16 × u16 = 32 bytes = one __m256i. Unaligned load.
        Self(unsafe { _mm256_loadu_si256(s.as_ptr() as *const __m256i) })
    }

    #[inline(always)]
    pub fn from_array(arr: [u16; 16]) -> Self {
        Self(unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [u16; 16] {
        let mut arr = [0u16; 16];
        // SAFETY: store 32 bytes into 16 × u16.
        unsafe { _mm256_storeu_si256(arr.as_mut_ptr() as *mut __m256i, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u16]) {
        assert!(s.len() >= 16);
        unsafe { _mm256_storeu_si256(s.as_mut_ptr() as *mut __m256i, self.0) };
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Logical right shift each 16-bit lane by `imm` (matches `U16x32::shr`).
    #[inline(always)]
    pub fn shr(self, imm: u32) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`); `_mm256_srl_epi16` takes a runtime lane count
        // from the low 64 bits of an xmm, so every shift amount works (the
        // earlier `match {1,2,4,8}` returned zero for all other amounts).
        Self(unsafe { _mm256_srl_epi16(self.0, _mm_cvtsi32_si128(imm as i32)) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Logical left shift each 16-bit lane by `imm` (matches `U16x32::shl`).
    #[inline(always)]
    pub fn shl(self, imm: u32) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`); `_mm256_sll_epi16` takes a runtime lane count
        // (same fix as `shr` — the `match {1,2,4,8}` zeroed all other amounts).
        Self(unsafe { _mm256_sll_epi16(self.0, _mm_cvtsi32_si128(imm as i32)) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Multiply, keep low 16 bits (wrapping) — `_mm256_mullo_epi16`.
    #[inline(always)]
    pub fn mullo(self, other: Self) -> Self {
        Self(unsafe { _mm256_mullo_epi16(self.0, other.0) })
    }

    /// Horizontal sum of all 16 lanes (widened to u32, no wrap).
    #[inline(always)]
    pub fn reduce_sum(self) -> u32 {
        self.to_array().iter().map(|&v| v as u32).sum()
    }

    // ── FastScan flush-epilogue helpers (PQ4-ADC u16→f32 cross-lane combine) ──

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Cross-128-bit-lane permute (`_mm256_permute2x128_si256`). `IMM` selects
    /// which 128-bit halves of `self`/`other` land in each output half. Used
    /// (with `IMM=0x21`) by the FastScan SUB-trick to bring the two blocks'
    /// partial sums into add-alignment.
    #[inline(always)]
    pub fn permute2x128<const IMM: i32>(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_permute2x128_si256::<IMM>(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Blend 32-bit dwords from `self`/`other` per the `IMM` mask
    /// (`_mm256_blend_epi32`). Companion to `permute2x128` in the FastScan
    /// lane combine (with `IMM=0xF0`).
    #[inline(always)]
    pub fn blend_epi32<const IMM: i32>(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_blend_epi32::<IMM>(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Zero-extend the low 8 × u16 lanes to f32 (`_mm256_cvtepu16_epi32` then
    /// `_mm256_cvtepi32_ps`). The PQ4-ADC accumulators are ≤ `FLUSH_EVERY·127`
    /// so they fit exactly in f32; this is the lossless u16→f32 step before the
    /// per-query `scale·partial` FMA.
    #[inline(always)]
    pub fn to_f32x8_lo(self) -> crate::simd_avx512::F32x8 {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        crate::simd_avx512::F32x8(unsafe { _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(self.0))) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Zero-extend the high 8 × u16 lanes to f32 (sibling of `to_f32x8_lo`).
    #[inline(always)]
    pub fn to_f32x8_hi(self) -> crate::simd_avx512::F32x8 {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        crate::simd_avx512::F32x8(unsafe {
            _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(self.0)))
        })
    }
}

impl Default for U16x16 {
    #[inline(always)]
    fn default() -> Self {
        Self::zero()
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl Add for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_add_epi16(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl Sub for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_sub_epi16(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl Mul for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_mullo_epi16(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl AddAssign for U16x16 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_add_epi16(self.0, rhs.0) };
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl SubAssign for U16x16 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_sub_epi16(self.0, rhs.0) };
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl BitAnd for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_and_si256(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl BitOr for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_or_si256(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl BitXor for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_xor_si256(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl BitAndAssign for U16x16 {
    #[inline(always)]
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_and_si256(self.0, rhs.0) };
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl BitOrAssign for U16x16 {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_or_si256(self.0, rhs.0) };
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl BitXorAssign for U16x16 {
    #[inline(always)]
    fn bitxor_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_xor_si256(self.0, rhs.0) };
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl Not for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        Self(unsafe { _mm256_xor_si256(self.0, _mm256_set1_epi16(-1)) })
    }
}
impl fmt::Debug for U16x16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U16x16({:?})", self.to_array())
    }
}
impl PartialEq for U16x16 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

avx2_int_type!(U32x8, u32, 8, 0u32);
avx2_int_type!(U64x4, u64, 4, 0u64);
avx2_int_type!(I32x8, i32, 8, 0i32);
avx2_int_type!(I64x4, i64, 4, 0i64);

// ── U32x8 shuffle + rotate surface — the BLAKE3 `rust_avx2.rs` port ─────────
//
// BLAKE3's pure-Rust AVX2 backend is `hash_many` at DEGREE = 8, so it is
// `U32x8`-shaped, not `U32x16`-shaped. It needs exactly six operations beyond
// what `avx2_int_type!` generates: a lane rotate, the 32- and 64-bit unpacks,
// and the two 128-bit half-concatenations its transpose network uses.
//
// **Every body here is a plain scalar index loop, deliberately.** The codegen
// oracle (`.claude/knowledge/simd-codegen-oracle/`) measured this exact shape:
// a fixed two-source permutation written as an index loop compiles to a real
// packed shuffle (`vpermd` + `vpblendd`), and a transpose composed from such
// primitives emits `vpunpcklqdq` / `vpermq` / `vinserti128` — the same
// instruction family the hand-written intrinsics use. No `unsafe`, no
// `core::arch`, no intrinsic override earned. See
// `.claude/knowledge/blake3-on-ndarray-simd.md`.
//
// Semantics match x86 EXACTLY, including its per-128-bit-lane behaviour —
// the transpose network depends on it, so an "obvious" whole-vector
// interleave would silently produce a different permutation. Each method
// names the intrinsic it reproduces, and `simd.rs` carries parity tests that
// assert the correspondence against the real intrinsic.
impl U32x8 {
    /// Lane-wise `u32::rotate_left(n)`.
    ///
    /// BLAKE3 specifies RIGHT rotations; express `rotr(n)` as
    /// `rotate_left(32 - n)` — exact, since rotation is modular.
    ///
    /// Note for porters: upstream's `rot16`/`rot8` deliberately use the
    /// `srli | slli` shift-or form rather than `_mm256_shuffle_epi8`, citing
    /// LLVM bug 44379 and a measured preference on recent x86. A scalar
    /// `rotate_left` loop may instead fold to `vpshufb` for byte-granular
    /// amounts. That is a codegen difference from upstream, not a semantic
    /// one — the values are identical either way — but it is the reason the
    /// port needs a throughput comparison and not only a parity test.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        let mut out = [0u32; 8];
        for i in 0..8 {
            out[i] = self.0[i].rotate_left(n);
        }
        Self(out)
    }

    /// `_mm256_unpacklo_epi32` — interleave the LOW two `u32` of each
    /// 128-bit half: `[a0,b0,a1,b1, a4,b4,a5,b5]`.
    #[inline(always)]
    pub fn interleave_lo_u32(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[0], b[0], a[1], b[1], a[4], b[4], a[5], b[5]])
    }

    /// `_mm256_unpackhi_epi32` — interleave the HIGH two `u32` of each
    /// 128-bit half: `[a2,b2,a3,b3, a6,b6,a7,b7]`.
    #[inline(always)]
    pub fn interleave_hi_u32(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[2], b[2], a[3], b[3], a[6], b[6], a[7], b[7]])
    }

    /// `_mm256_unpacklo_epi64` — interleave the LOW `u64` of each 128-bit
    /// half: `[a0,a1,b0,b1, a4,a5,b4,b5]`.
    #[inline(always)]
    pub fn interleave_lo_u64(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[0], a[1], b[0], b[1], a[4], a[5], b[4], b[5]])
    }

    /// `_mm256_unpackhi_epi64` — interleave the HIGH `u64` of each 128-bit
    /// half: `[a2,a3,b2,b3, a6,a7,b6,b7]`.
    #[inline(always)]
    pub fn interleave_hi_u64(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[2], a[3], b[2], b[3], a[6], a[7], b[6], b[7]])
    }

    /// `_mm256_permute2x128_si256(a, b, 0x20)` — the two LOW 128-bit halves
    /// concatenated: `[a0,a1,a2,a3, b0,b1,b2,b3]`.
    ///
    /// Only the two immediates BLAKE3's transpose uses (`0x20`, `0x31`) are
    /// exposed, as named methods rather than a generic `const IMM` permute.
    /// A full 2x128 permute is a much larger surface whose remaining
    /// immediates have no caller and no parity test; these two are each one
    /// line and fully verified.
    #[inline(always)]
    pub fn concat_lo_halves(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]])
    }

    /// `_mm256_permute2x128_si256(a, b, 0x31)` — the two HIGH 128-bit halves
    /// concatenated: `[a4,a5,a6,a7, b4,b5,b6,b7]`.
    #[inline(always)]
    pub fn concat_hi_halves(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[4], a[5], a[6], a[7], b[4], b[5], b[6], b[7]])
    }
}

// ── W1a SIMD primitives — AVX2 polyfill backend ──────────────────────────────
//
// The AVX2 backend uses scalar-storage polyfills for the integer types.
// For each W1a primitive we add impl blocks to the relevant polyfill types.

// ── W1a-#1: I8x16 / batch_packed_i4_16 (AVX2 polyfill) ─────────────────────
// I8x16 is defined in simd_avx512.rs and re-exported on x86_64 (both v3/v4).
// The batch function and gather/prefetch live in simd_avx512.rs for x86_64.
// No additional type definitions needed in this file.

// ── W1a-#2: I8x32::saturating_abs (AVX2 scalar polyfill) ───────────────────
// The AVX2 tier uses the scalar polyfill I8x32 from simd_avx512.rs (backed by
// __m256i on AVX2).  saturating_abs is already added to I8x32 in simd_avx512.rs.

// ── W1a-#3: U16x8 / palette_lookup_u8x8 (AVX2 polyfill) ────────────────────
// U16x8 is defined in simd_avx512.rs (scalar polyfill) for x86_64.

// ── W1a-#5: U64x4::popcnt (AVX2 scalar polyfill) ────────────────────────────
impl U64x4 {
    /// Lane-wise population count.  Each `u64` lane → the count of set bits
    /// (0..=64) returned in the same lane position.
    ///
    /// On the AVX2 polyfill backend this is a scalar fused loop using
    /// `u64::count_ones`.  On AVX-512 with `avx512vpopcntdq` available a
    /// separate `U64x8` method uses the hardware instruction.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = U64x4::from_array([u64::MAX, 0, 1, !1]);
    /// let p = v.popcnt();
    /// assert_eq!(p.to_array(), [64, 0, 1, 63]);
    /// ```
    #[inline(always)]
    pub fn popcnt(self) -> Self {
        let mut out = [0u64; 4];
        for i in 0..4 {
            out[i] = self.0[i].count_ones() as u64;
        }
        Self(out)
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl U64x8 {
    /// Lane `j` gains the sum of the bytes `a[i]`, `i` in `8j..8j+8`, whose bit
    /// in `keep` is set: `vpsadbw` against zero on the kept bytes, accumulated
    /// per lane with no horizontal reduction. Exact; each call adds at most
    /// `8 * 255 = 2_040` to a lane, so the wrapping `u64` lanes hold more than
    /// 9 * 10^15 calls. Reduce once at the end (`to_array`, `reduce_sum`).
    ///
    /// A masked byte sum is what a power-of-two anchor needs: with
    /// `|b| = low7 + 128 * bit7`, `a * |b| = a * low7 + 128 * (sum of a where bit 7
    /// of b is set)`, so the anchor term is this word with `keep = sign & bit7`.
    ///
    /// ```
    /// use ndarray::simd::{U64x8, U8x64};
    /// let a = U8x64::splat(255);
    /// // Lane 0 keeps bytes 0 and 7, lane 1 keeps byte 8, the rest keep nothing.
    /// let got = U64x8::splat(0).sum8_u8_add_masked(a, 0b1_1000_0001).to_array();
    /// assert_eq!(got, [510, 255, 0, 0, 0, 0, 0, 0]);
    /// ```
    #[inline(always)]
    pub fn sum8_u8_add_masked(self, a: U8x64, keep: u64) -> Self {
        let mut out = self.0;
        // SAFETY: AVX2 is a run-time precondition of this arm (see `U64x8::avx2_halves`); every
        // load and store is a 32-byte unaligned access inside a 64-byte array; the mask is
        // built in registers as in `I32x16::dot4_u8_i8_add_masked`: qword `k` of half `h`
        // takes mask byte `4h + k` (variable shift), copies it into its eight bytes
        // (`* 0x0101_0101`, then shift by 32), and testing bit `i % 8` against `BIT_IN_BYTE`
        // gives 0xFF exactly where bit `i` of `keep` is set. Half `h` covers bytes
        // `32h..32h+32`, i.e. lanes `4h..4h+4`, which is what `sad_epu8` produces.
        unsafe {
            let bit = _mm256_set1_epi64x(crate::simd_masking_ops::BIT_IN_BYTE as i64);
            let keep_v = _mm256_set1_epi64x(keep as i64);
            let byte = _mm256_set1_epi64x(0xFF);
            let rep = _mm256_set1_epi64x(0x0101_0101);
            let zero = _mm256_setzero_si256();
            let pa = a.0.as_ptr() as *const __m256i;
            let po = out.as_mut_ptr() as *mut __m256i;
            for h in 0..2 {
                let shifts = if h == 0 {
                    _mm256_setr_epi64x(0, 8, 16, 24)
                } else {
                    _mm256_setr_epi64x(32, 40, 48, 56)
                };
                let mb = _mm256_mul_epu32(_mm256_and_si256(_mm256_srlv_epi64(keep_v, shifts), byte), rep);
                let spread = _mm256_or_si256(mb, _mm256_slli_epi64(mb, 32));
                let m = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit);
                let kept = _mm256_and_si256(_mm256_loadu_si256(pa.add(h)), m);
                let acc = _mm256_add_epi64(_mm256_loadu_si256(po.add(h)), _mm256_sad_epu8(kept, zero));
                _mm256_storeu_si256(po.add(h), acc);
            }
        }
        Self(out)
    }
}

// ── W1a-#5: U64x8::popcnt / xor_popcount (AVX2 scalar polyfill) ─────────────
// The avx2_int_type! macro generated U64x8 as a scalar polyfill in this file.
// We add popcnt + xor_popcount to match the API surface of the AVX-512 backend.
impl U64x8 {
    /// Lane-wise population count (scalar polyfill — same API as AVX-512 backend).
    ///
    /// On the AVX2 polyfill backend this is a scalar fused loop.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = U64x8::splat(u64::MAX);
    /// assert!(v.popcnt().to_array().iter().all(|&x| x == 64));
    /// ```
    #[inline(always)]
    pub fn popcnt(self) -> Self {
        let mut out = [0u64; 8];
        for i in 0..8 {
            out[i] = self.0[i].count_ones() as u64;
        }
        Self(out)
    }

    /// XOR two vectors lane-wise, popcount each lane, then sum across all 8 lanes.
    ///
    /// Scalar polyfill — same semantics as the AVX-512 backend.
    ///
    /// # Example
    /// ```rust,ignore
    /// let a = U64x8::splat(u64::MAX);
    /// let b = U64x8::splat(0);
    /// assert_eq!(a.xor_popcount(b), 512); // 64 bits × 8 lanes
    /// ```
    #[inline(always)]
    pub fn xor_popcount(self, other: Self) -> u64 {
        let mut sum = 0u64;
        for i in 0..8 {
            sum += (self.0[i] ^ other.0[i]).count_ones() as u64;
        }
        sum
    }

    /// Lane-wise equality comparison. Returns an 8-bit mask: bit `i` is set
    /// iff `self[i] == other[i]`. Same 8-lanes-in-8-bits contract as the
    /// AVX-512 `U64x8::cmpeq_mask` (`simd_avx512.rs`) — one bit per lane;
    /// bits at or above 8 simply do not exist in the `u8` return type.
    ///
    /// **This is the scalar polyfill, not a missed vectorization** — as the
    /// file's own note just above this `impl` block says: "The
    /// `avx2_int_type!` macro generated `U64x8` as a scalar polyfill in
    /// this file." AVX2 has no packed unsigned 64-bit ordered compare worth
    /// wiring at this width, unlike the `rotate_left`/`rotate_right`/`Shl`/
    /// `Shr` impls further up this file, which DO reach for real `__m256i`
    /// halves via `avx2_halves()` — because AVX2 has packed 64-bit
    /// *shifts*, just not a packed 64-bit *unsigned compare*.
    ///
    /// Composed as four 2-lane groups (`p in 0..4`, lanes `2p`/`2p+1`)
    /// rather than a flat 8-iteration loop — deliberate: storage flat,
    /// composition 2×4. Every non-avx512 backend realizes `U64x8` as four
    /// `U64x2` pairs (`simd_neon.rs`/`simd_wasm.rs`:
    /// `pub struct U64x8(pub [U64x2; 4])`); walking the same four pairs
    /// here keeps this arm's shape identical to theirs even though this
    /// file's own storage is a flat `[u64; 8]`. Do not "simplify" this into
    /// a single `for i in 0..8` loop.
    ///
    /// # Example
    /// ```rust,ignore
    /// let a = U64x8::from_array([1, 2, 3, 4, 5, 6, 7, 8]);
    /// let b = U64x8::from_array([1, 0, 3, 0, 5, 0, 7, 0]);
    /// assert_eq!(a.cmpeq_mask(b), 0b0101_0101);
    /// ```
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u8 {
        let mut mask: u8 = 0;
        for p in 0..4 {
            if self.0[2 * p] == other.0[2 * p] {
                mask |= 1 << (2 * p);
            }
            if self.0[2 * p + 1] == other.0[2 * p + 1] {
                mask |= 1 << (2 * p + 1);
            }
        }
        mask
    }

    /// Lane-wise **unsigned** greater-than comparison. Returns an 8-bit
    /// mask: bit `i` is set iff `self[i] > other[i]`. Symmetric to
    /// `cmpeq_mask` above — same 8-bits-only footprint, same 2×4 grouping,
    /// same "bits at or above 8 do not exist" contract.
    ///
    /// Plain `>` on Rust's `u64` is *already* the unsigned ordering. Unlike
    /// this file's own `U8x32::cmpgt_mask` (signed-only `_mm256_cmpgt_epi8`,
    /// biased into an unsigned answer via a sign-flip XOR) there is no
    /// sign-bias trick to apply here — this arm is the scalar polyfill (see
    /// `cmpeq_mask` above), so there is no signed intrinsic to bias in the
    /// first place.
    ///
    /// # Example
    /// ```rust,ignore
    /// let a = U64x8::from_array([1, 2, 3, 4, 5, 6, 7, 8]);
    /// let b = U64x8::from_array([0, 2, 0, 4, 0, 6, 0, 8]);
    /// assert_eq!(a.cmpgt_mask(b), 0b0101_0101);
    /// ```
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u8 {
        let mut mask: u8 = 0;
        for p in 0..4 {
            if self.0[2 * p] > other.0[2 * p] {
                mask |= 1 << (2 * p);
            }
            if self.0[2 * p + 1] > other.0[2 * p + 1] {
                mask |= 1 << (2 * p + 1);
            }
        }
        mask
    }
}

// Extra methods for U16x32 (widen/narrow, shift, multiply) — AVX2 scalar fallback.
impl U16x32 {
    #[inline(always)]
    pub fn from_u8x64_lo(v: U8x64) -> Self {
        let mut out = [0u16; 32];
        for i in 0..32 {
            out[i] = v.0[i] as u16;
        }
        Self(out)
    }
    #[inline(always)]
    pub fn from_u8x64_hi(v: U8x64) -> Self {
        let mut out = [0u16; 32];
        for i in 0..32 {
            out[i] = v.0[32 + i] as u16;
        }
        Self(out)
    }
    #[inline(always)]
    pub fn pack_saturate_u8(self, other: Self) -> U8x64 {
        let mut out = [0u8; 64];
        for i in 0..32 {
            out[i] = self.0[i].min(255) as u8;
        }
        for i in 0..32 {
            out[32 + i] = other.0[i].min(255) as u8;
        }
        U8x64(out)
    }
    #[inline(always)]
    pub fn shr(self, imm: u32) -> Self {
        let mut out = [0u16; 32];
        for i in 0..32 {
            out[i] = if imm < 16 { self.0[i] >> imm } else { 0 };
        }
        Self(out)
    }
    #[inline(always)]
    pub fn shl(self, imm: u32) -> Self {
        let mut out = [0u16; 32];
        for i in 0..32 {
            out[i] = if imm < 16 { self.0[i] << imm } else { 0 };
        }
        Self(out)
    }
    #[inline(always)]
    pub fn mullo(self, other: Self) -> Self {
        let mut out = [0u16; 32];
        for i in 0..32 {
            out[i] = self.0[i].wrapping_mul(other.0[i]);
        }
        Self(out)
    }
}

impl U16x32 {
    /// All 32 lanes zero.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// assert_eq!(U16x32::zero().to_array(), [0u16; 32]);
    /// ```
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0u16; 32])
    }
}

/// The parts of the `U16x32` surface that need AVX2 integer instructions,
/// realized as two 256-bit halves (lanes 0..16 and 16..32). The
/// AVX-without-AVX2 arm supplies the same methods in `simd_avx.rs`.
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl U16x32 {
    /// The two 256-bit halves of the 64-byte array, loaded once.
    #[inline(always)]
    fn avx2_halves(self) -> (__m256i, __m256i) {
        // SAFETY: AVX2 must be present at run time on any host this arm runs
        // on (same footing as `U64x8::avx2_halves`). The array is 64 bytes, so
        // both 32-byte unaligned loads are in bounds.
        unsafe {
            let p = self.0.as_ptr() as *const __m256i;
            (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)))
        }
    }

    /// Store two 256-bit halves into a fresh `[u16; 32]`.
    #[inline(always)]
    fn from_avx2_halves(lo: __m256i, hi: __m256i) -> Self {
        let mut o = [0u16; 32];
        // SAFETY: see `avx2_halves`; two 32-byte stores into a 64-byte array.
        unsafe {
            let p = o.as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(p, lo);
            _mm256_storeu_si256(p.add(1), hi);
        }
        Self(o)
    }

    /// One bit per u16 lane of a 256-bit compare result (all-ones or zero per
    /// lane), lane 0 in bit 0. The pack folds each lane to one byte in lane
    /// order because both inputs are 128-bit halves of the same register.
    #[inline(always)]
    fn lane_bits16(v: __m256i) -> u32 {
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe {
            let packed = _mm_packs_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            _mm_movemask_epi8(packed) as u32 & 0xFFFF
        }
    }

    /// Unsigned minimum of the eight u16 lanes of one 128-bit register.
    #[inline(always)]
    fn min_of_8(v: __m128i) -> u16 {
        // SAFETY: SSE4.1 is implied by AVX2 (see `avx2_halves`).
        unsafe { (_mm_cvtsi128_si32(_mm_minpos_epu16(v)) & 0xFFFF) as u16 }
    }

    /// Per-lane unsigned minimum.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16));
    /// let b = U16x32::splat(10);
    /// assert_eq!(a.simd_min(b).to_array()[20], 10);
    /// ```
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        let (a0, a1) = self.avx2_halves();
        let (b0, b1) = other.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe { Self::from_avx2_halves(_mm256_min_epu16(a0, b0), _mm256_min_epu16(a1, b1)) }
    }

    /// Per-lane unsigned maximum.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16));
    /// assert_eq!(a.simd_max(U16x32::splat(10)).to_array()[3], 10);
    /// ```
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        let (a0, a1) = self.avx2_halves();
        let (b0, b1) = other.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe { Self::from_avx2_halves(_mm256_max_epu16(a0, b0), _mm256_max_epu16(a1, b1)) }
    }

    /// Per-lane addition clamped at `u16::MAX`.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let s = U16x32::splat(u16::MAX - 1).saturating_add(U16x32::splat(5));
    /// assert_eq!(s.to_array(), [u16::MAX; 32]);
    /// ```
    #[inline(always)]
    pub fn saturating_add(self, other: Self) -> Self {
        let (a0, a1) = self.avx2_halves();
        let (b0, b1) = other.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe { Self::from_avx2_halves(_mm256_adds_epu16(a0, b0), _mm256_adds_epu16(a1, b1)) }
    }

    /// Per-lane subtraction clamped at 0.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let s = U16x32::splat(3).saturating_sub(U16x32::splat(5));
    /// assert_eq!(s.to_array(), [0u16; 32]);
    /// ```
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        let (a0, a1) = self.avx2_halves();
        let (b0, b1) = other.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe { Self::from_avx2_halves(_mm256_subs_epu16(a0, b0), _mm256_subs_epu16(a1, b1)) }
    }

    /// Per-lane equality as a bitmask: bit `i` is set iff lane `i` is equal.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16));
    /// assert_eq!(a.cmpeq_mask(U16x32::splat(5)), 1 << 5);
    /// ```
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u32 {
        let (a0, a1) = self.avx2_halves();
        let (b0, b1) = other.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe { Self::lane_bits16(_mm256_cmpeq_epi16(a0, b0)) | (Self::lane_bits16(_mm256_cmpeq_epi16(a1, b1)) << 16) }
    }

    /// Per-lane unsigned `self > other` as a bitmask, lane `i` in bit `i`.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16));
    /// assert_eq!(a.cmpgt_mask(U16x32::splat(29)), (1 << 30) | (1 << 31));
    /// assert_eq!(U16x32::splat(u16::MAX).cmpgt_mask(U16x32::splat(1)), u32::MAX);
    /// ```
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u32 {
        let (a0, a1) = self.avx2_halves();
        let (b0, b1) = other.avx2_halves();
        // `a > b` unsigned is `max(a, b) == a` and `a != b`; no signed compare.
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe {
            let gt0 = _mm256_andnot_si256(_mm256_cmpeq_epi16(a0, b0), _mm256_cmpeq_epi16(_mm256_max_epu16(a0, b0), a0));
            let gt1 = _mm256_andnot_si256(_mm256_cmpeq_epi16(a1, b1), _mm256_cmpeq_epi16(_mm256_max_epu16(a1, b1), a1));
            Self::lane_bits16(gt0) | (Self::lane_bits16(gt1) << 16)
        }
    }

    /// Smallest lane.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| 100 - i as u16));
    /// assert_eq!(a.reduce_min(), 69);
    /// ```
    #[inline(always)]
    pub fn reduce_min(self) -> u16 {
        let (a0, a1) = self.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe {
            let m = _mm256_min_epu16(a0, a1);
            Self::min_of_8(_mm_min_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m)))
        }
    }

    /// Largest lane.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16 * 3));
    /// assert_eq!(a.reduce_max(), 93);
    /// ```
    #[inline(always)]
    pub fn reduce_max(self) -> u16 {
        let (a0, a1) = self.avx2_halves();
        // max(x) == !min(!x); the complement keeps `minpos` as the one fold.
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe {
            let ones = _mm_set1_epi32(-1);
            let m = _mm256_max_epu16(a0, a1);
            let m = _mm_max_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
            !Self::min_of_8(_mm_xor_si128(m, ones))
        }
    }

    /// Lanes 0..16 converted to `f32`. Every `u16` is exact in `f32`.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16 * 1000));
    /// assert_eq!(a.to_f32x16_lo().to_array()[15], 15_000.0);
    /// ```
    #[inline(always)]
    pub fn to_f32x16_lo(self) -> F32x16 {
        let (lo, _) = self.avx2_halves();
        Self::half_to_f32x16(lo)
    }

    /// Lanes 16..32 converted to `f32`. Every `u16` is exact in `f32`.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16 * 1000));
    /// assert_eq!(a.to_f32x16_hi().to_array()[0], 16_000.0);
    /// ```
    #[inline(always)]
    pub fn to_f32x16_hi(self) -> F32x16 {
        let (_, hi) = self.avx2_halves();
        Self::half_to_f32x16(hi)
    }

    #[inline(always)]
    fn half_to_f32x16(v: __m256i) -> F32x16 {
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe {
            let a = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)));
            let b = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(v)));
            F32x16(crate::simd_avx512::F32x8(a), crate::simd_avx512::F32x8(b))
        }
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl U8x64 {
    /// Looks up every byte in a 256-entry `u16` table: lane `i` of the result
    /// is `table.entries()[self[i]]`.
    ///
    /// Returns the 32 values for bytes 0..32 and the 32 values for bytes
    /// 32..64, the same split as `U16x32::from_u8x64_lo` / `from_u8x64_hi`.
    ///
    /// Eight `vpgatherdd` read the table at the positions the bytes hold.
    /// Each 16 bytes are gathered as two groups, bytes 0..4 and 8..12, then
    /// 4..8 and 12..16, so `vpackusdw`, which interleaves its inputs per
    /// 128-bit lane, writes the 16 values in byte order.
    ///
    /// ```
    /// use ndarray::simd::{LookupU16, U8x64};
    /// static T: LookupU16 = LookupU16::new([7; 256]);
    /// let (lo, hi) = U8x64::splat(3).lookup_u16(&T);
    /// assert_eq!((lo.to_array(), hi.to_array()), ([7; 32], [7; 32]));
    /// ```
    #[inline(always)]
    pub fn lookup_u16(self, table: &crate::simd_stride::LookupU16) -> (U16x32, U16x32) {
        let mut out = [0u16; 64];
        // SAFETY: AVX2 is a run-time precondition of this arm (see `U64x8::avx2_halves`).
        // Every 4-byte source read lies inside the 64-byte `self.0` (offsets 0..=60);
        // every 32-byte store lies inside the 128-byte `out`. Every gather index is a
        // zero-extended byte, so each 4-byte table read at `base + 2 * index` ends at or
        // before byte 514 of the table, which `LookupU16` pads to 516 bytes.
        unsafe {
            let base = table.gather_base().cast();
            let low_half = _mm256_set1_epi32(0xFFFF);
            let src = self.0.as_ptr();
            let indices = |at: usize| _mm_cvtepu8_epi32(_mm_cvtsi32_si128(src.add(at).cast::<i32>().read_unaligned()));
            let gather = |a: usize, b: usize| {
                let idx = _mm256_set_m128i(indices(b), indices(a));
                _mm256_and_si256(_mm256_i32gather_epi32::<2>(base, idx), low_half)
            };
            for step in 0..4 {
                let at = step * 16;
                let words = _mm256_packus_epi32(gather(at, at + 8), gather(at + 4, at + 12));
                _mm256_storeu_si256(out.as_mut_ptr().add(at).cast(), words);
            }
        }
        (U16x32::from_slice(&out[..32]), U16x32::from_slice(&out[32..]))
    }

    /// Looks up every byte in a 256-entry byte table: lane `i` of the result
    /// is `table.entries()[self[i]]`.
    ///
    /// Eight `vpgatherdd` read the table at the positions the bytes hold.
    /// Each 16 bytes are gathered as two groups, bytes 0..4 and 8..12, then
    /// 4..8 and 12..16, so `vpackusdw` writes the 16 values in byte order;
    /// `vpackuswb` then narrows them, and the low 8 bytes of each 128-bit
    /// half are stored.
    ///
    /// ```
    /// use ndarray::simd::{LookupU8, U8x64};
    /// static T: LookupU8 = LookupU8::new([7; 256]);
    /// assert_eq!(U8x64::splat(3).lookup_u8(&T).to_array(), [7; 64]);
    /// ```
    #[inline(always)]
    pub fn lookup_u8(self, table: &crate::simd_stride::LookupU8) -> Self {
        let mut out = [0u8; 64];
        // SAFETY: AVX2 is a run-time precondition of this arm (see `U64x8::avx2_halves`).
        // Every 4-byte source read lies inside the 64-byte `self.0` (offsets 0..=60);
        // every 8-byte store lies inside the 64-byte `out`. Every gather index is a
        // zero-extended byte, so each 4-byte table read at `base + index` ends at or
        // before byte 258 of the table, which `LookupU8` pads to 259 bytes.
        unsafe {
            let base = table.gather_base().cast();
            let low_byte = _mm256_set1_epi32(0xFF);
            let src = self.0.as_ptr();
            let indices = |at: usize| _mm_cvtepu8_epi32(_mm_cvtsi32_si128(src.add(at).cast::<i32>().read_unaligned()));
            let gather = |a: usize, b: usize| {
                let idx = _mm256_set_m128i(indices(b), indices(a));
                _mm256_and_si256(_mm256_i32gather_epi32::<1>(base, idx), low_byte)
            };
            for step in 0..4 {
                let at = step * 16;
                let words = _mm256_packus_epi32(gather(at, at + 8), gather(at + 4, at + 12));
                let bytes = _mm256_packus_epi16(words, words);
                _mm_storel_epi64(out.as_mut_ptr().add(at).cast(), _mm256_castsi256_si128(bytes));
                _mm_storel_epi64(out.as_mut_ptr().add(at + 8).cast(), _mm256_extracti128_si256::<1>(bytes));
            }
        }
        Self(out)
    }

    /// The low four bits of every byte, `x & 0x0F`.
    ///
    /// ```
    /// use ndarray::simd::U8x64;
    /// assert_eq!(U8x64::splat(0xA7).low_nibbles().to_array(), [0x07; 64]);
    /// ```
    #[inline(always)]
    pub fn low_nibbles(self) -> Self {
        let mut out = [0u8; 64];
        // SAFETY: AVX2 is a run-time precondition of this arm (see `U64x8::avx2_halves`); two
        // 32-byte unaligned loads and stores inside the 64-byte arrays.
        unsafe {
            let m = _mm256_set1_epi8(0x0F);
            let (src, dst) = (self.0.as_ptr() as *const __m256i, out.as_mut_ptr() as *mut __m256i);
            for h in 0..2 {
                _mm256_storeu_si256(dst.add(h), _mm256_and_si256(_mm256_loadu_si256(src.add(h)), m));
            }
        }
        Self(out)
    }

    /// The high four bits of every byte, moved down: `x >> 4`.
    ///
    /// ```
    /// use ndarray::simd::U8x64;
    /// assert_eq!(U8x64::splat(0xA7).high_nibbles().to_array(), [0x0A; 64]);
    /// ```
    #[inline(always)]
    pub fn high_nibbles(self) -> Self {
        let mut out = [0u8; 64];
        // SAFETY: as in `low_nibbles`. The mask clears the bits the 16-bit shift pulls in.
        unsafe {
            let m = _mm256_set1_epi8(0x0F);
            let (src, dst) = (self.0.as_ptr() as *const __m256i, out.as_mut_ptr() as *mut __m256i);
            for h in 0..2 {
                let v = _mm256_srli_epi16(_mm256_loadu_si256(src.add(h)), 4);
                _mm256_storeu_si256(dst.add(h), _mm256_and_si256(v, m));
            }
        }
        Self(out)
    }
}

/// One 256-bit step of [`I32x16::dot4_u8_i8_add`]: `acc` plus, per i32 lane,
/// the sum of the four products of unsigned bytes of `a` and signed bytes of
/// `b`. With `avxvnni` compiled in this is one `vpdpbusd ymm`; without it,
/// even and odd bytes are widened into separate 16-bit lanes (zero-extended
/// for `a`, sign-extended for `b`) so `vpmaddwd` sums exact products into the
/// i32 lanes (even lanes give bytes 4j and 4j+2, odd lanes 4j+1 and 4j+3).
/// Both are exact for every `u8` and `i8`; only the final addition wraps.
/// `low` is `_mm256_set1_epi16(0x00FF)`, unused on the VNNI arm.
///
/// # Safety
/// Register-only; needs the AVX2 (and, on the VNNI arm, the `avxvnni`) this
/// file is compiled with.
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
#[inline(always)]
unsafe fn dot4_u8_i8_ymm(acc: __m256i, a: __m256i, b: __m256i, low: __m256i) -> __m256i {
    #[cfg(target_feature = "avxvnni")]
    {
        let _ = low;
        _mm256_dpbusd_avx_epi32(acc, a, b)
    }
    #[cfg(not(target_feature = "avxvnni"))]
    {
        let b_even = _mm256_srai_epi16(_mm256_slli_epi16(b, 8), 8);
        let even = _mm256_madd_epi16(_mm256_and_si256(a, low), b_even);
        let odd = _mm256_madd_epi16(_mm256_srli_epi16(a, 8), _mm256_srai_epi16(b, 8));
        _mm256_add_epi32(acc, _mm256_add_epi32(even, odd))
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl I32x16 {
    /// Adds four-byte dot products to each 32-bit lane: lane `j` gains
    /// `a[4j]*b[4j] + a[4j+1]*b[4j+1] + a[4j+2]*b[4j+2] + a[4j+3]*b[4j+3]`,
    /// with each `u8` of `a` multiplied by the signed `i8` of `b` at the same
    /// position. The four products are exact; only the final addition to the
    /// accumulator wraps on `i32` overflow, as with AVX-512 VNNI `vpdpbusd`.
    ///
    /// No intermediate saturates. Two products can reach `2 * 255 * 127`,
    /// which does not fit `i16`, so an emulation through the saturating
    /// `vpmaddubsw` would be wrong; every realization widens to 16 bits first.
    ///
    /// ```
    /// use ndarray::simd::{I32x16, I8x64, U8x64};
    /// let a = U8x64::splat(255);
    /// let b = I8x64::splat(127);
    /// // 4 * 255 * 127 = 129_540 per lane, past what a 16-bit pair sum can hold.
    /// assert_eq!(I32x16::splat(1).dot4_u8_i8_add(a, b).to_array(), [129_541; 16]);
    /// ```
    #[inline(always)]
    pub fn dot4_u8_i8_add(self, a: U8x64, b: I8x64) -> Self {
        let mut out = self.0;
        // SAFETY: AVX2 is a run-time precondition of this arm (see `U64x8::avx2_halves`); every
        // load and store is a 32-byte unaligned access inside a 64-byte array. Even and odd bytes are widened into
        // separate 16-bit lanes (zero-extended for `a`, sign-extended for `b`), so the 16-bit
        // multiply-add sums exact products into i32 lanes: the even lanes give bytes 4j and
        // 4j+2, the odd lanes 4j+1 and 4j+3.
        unsafe {
            let low = _mm256_set1_epi16(0x00FF);
            let (pa, pb) = (a.0.as_ptr() as *const __m256i, b.0.as_ptr() as *const __m256i);
            let po = out.as_mut_ptr() as *mut __m256i;
            for h in 0..2 {
                let (av, bv) = (_mm256_loadu_si256(pa.add(h)), _mm256_loadu_si256(pb.add(h)));
                let acc = dot4_u8_i8_ymm(_mm256_loadu_si256(po.add(h)), av, bv, low);
                _mm256_storeu_si256(po.add(h), acc);
            }
        }
        Self(out)
    }

    /// [`Self::dot4_u8_i8_add`] with the bytes of `a` whose bit in `keep` is 0
    /// replaced by 0: lane `j` gains the sum of `a[i]*b[i]` over the bytes
    /// `i` in `4j..4j+4` with bit `i` of `keep` set. Exact for every `u8` and
    /// every `i8`, `-128` included; only the final addition to the accumulator
    /// wraps on `i32` overflow.
    ///
    /// Two calls over the same bytes give a 9-bit sign-magnitude dot product
    /// (magnitude in `a`, positive plane in `keep`) without widening the
    /// operands: `pos.dot4_u8_i8_add_masked(m, plane, w) - neg.dot4_u8_i8_add_masked(m, !plane, w)`.
    /// Each accumulator moves by at most `4 * 255 * 128 = 130_560` per call, so
    /// it holds 16_448 calls before it can wrap.
    ///
    /// ```
    /// use ndarray::simd::{I32x16, I8x64, U8x64};
    /// let a = U8x64::splat(255);
    /// let b = I8x64::splat(-128);
    /// // Lane 0 keeps bytes 0 and 3, every other lane keeps nothing.
    /// let got = I32x16::splat(0).dot4_u8_i8_add_masked(a, 0b1001, b).to_array();
    /// assert_eq!(got[0], -2 * 255 * 128);
    /// assert_eq!(got[1..], [0; 15]);
    /// ```
    #[inline(always)]
    pub fn dot4_u8_i8_add_masked(self, a: U8x64, keep: u64, b: I8x64) -> Self {
        let mut out = self.0;
        // SAFETY: AVX2 is a run-time precondition of this arm (see `U64x8::avx2_halves`); every
        // load and store is a 32-byte unaligned access inside a 64-byte array; the mask is
        // built in registers. Qword `k` of half `h` takes mask byte `4h + k` (variable shift),
        // copies it into its four low bytes (`* 0x0101_0101`, in range because the byte is
        // below 256) and its four high bytes (shift by 32); testing bit `i % 8` against
        // `BIT_IN_BYTE` then gives 0xFF exactly where bit `i` of `keep` is set. The rest is
        // `dot4_u8_i8_add`.
        unsafe {
            let low = _mm256_set1_epi16(0x00FF);
            let bit = _mm256_set1_epi64x(crate::simd_masking_ops::BIT_IN_BYTE as i64);
            let keep_v = _mm256_set1_epi64x(keep as i64);
            let byte = _mm256_set1_epi64x(0xFF);
            let rep = _mm256_set1_epi64x(0x0101_0101);
            let (pa, pb) = (a.0.as_ptr() as *const __m256i, b.0.as_ptr() as *const __m256i);
            let po = out.as_mut_ptr() as *mut __m256i;
            for h in 0..2 {
                let shifts = if h == 0 {
                    _mm256_setr_epi64x(0, 8, 16, 24)
                } else {
                    _mm256_setr_epi64x(32, 40, 48, 56)
                };
                let mb = _mm256_mul_epu32(_mm256_and_si256(_mm256_srlv_epi64(keep_v, shifts), byte), rep);
                let spread = _mm256_or_si256(mb, _mm256_slli_epi64(mb, 32));
                let m = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit);
                let av = _mm256_and_si256(_mm256_loadu_si256(pa.add(h)), m);
                let bv = _mm256_loadu_si256(pb.add(h));
                let acc = dot4_u8_i8_ymm(_mm256_loadu_si256(po.add(h)), av, bv, low);
                _mm256_storeu_si256(po.add(h), acc);
            }
        }
        Self(out)
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl I32x16 {
    /// Store two 256-bit halves back into a fresh array (see `avx2_halves`).
    #[inline(always)]
    fn from_avx2_halves(lo: __m256i, hi: __m256i) -> Self {
        let mut o = [0i32; 16];
        // SAFETY: two 32-byte `storeu` stores into the 64-byte local array; no alignment needed.
        unsafe {
            let p = o.as_mut_ptr() as *mut __m256i;
            _mm256_storeu_si256(p, lo);
            _mm256_storeu_si256(p.add(1), hi);
        }
        Self(o)
    }

    /// `SaturatingRoundingDoublingHighMul` on one 256-bit half (exactness argument: see
    /// [`Self::saturating_rounding_doubling_high_mul`]).
    #[inline(always)]
    fn srdhm_half(a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: AVX2 is a run-time precondition of this arm (see `avx2_halves`); register-only.
        unsafe {
            let nudge = _mm256_set1_epi64x(1 << 30);
            let even = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epi32(a, b), nudge), 31);
            let odd = _mm256_slli_epi64(
                _mm256_add_epi64(_mm256_mul_epi32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32)), nudge),
                1,
            );
            let r = _mm256_blend_epi32::<0xAA>(even, odd);
            let min = _mm256_set1_epi32(i32::MIN);
            let ovf = _mm256_and_si256(_mm256_cmpeq_epi32(a, min), _mm256_cmpeq_epi32(b, min));
            _mm256_blendv_epi8(r, _mm256_set1_epi32(i32::MAX), ovf)
        }
    }

    /// `RoundingDivideByPOT` on one 256-bit half, per-lane exponent.
    #[inline(always)]
    fn rdpot_half(x: __m256i, e: __m256i) -> __m256i {
        // SAFETY: AVX2 run-time precondition (see `avx2_halves`); register-only. `vpsllvd` /
        // `vpsravd` define all counts, so an out-of-contract exponent is unspecified, not UB.
        unsafe {
            let one = _mm256_set1_epi32(1);
            let mask = _mm256_sub_epi32(_mm256_sllv_epi32(one, e), one);
            let rem = _mm256_and_si256(x, mask);
            let thr = _mm256_add_epi32(_mm256_srli_epi32(mask, 1), _mm256_srli_epi32(x, 31));
            let q = _mm256_srav_epi32(x, e);
            // `cmpgt` lanes are -1 where rem > thr, so subtracting adds 1 there.
            _mm256_sub_epi32(q, _mm256_cmpgt_epi32(rem, thr))
        }
    }

    /// Saturating rounding doubling high multiply (gemmlowp / TFLM
    /// `SaturatingRoundingDoublingHighMul<i32>`): per lane, `round(a * b / 2^31)`
    /// with the half-way case rounded toward `+inf`, i.e. the C++ definition
    /// `((a*b + nudge) / 2^31)` with `nudge = 1<<30` (product `>= 0`) or `1 - (1<<30)`
    /// (product `< 0`) and **truncating** division. `i32::MIN * i32::MIN` saturates to
    /// `i32::MAX`.
    ///
    /// ```
    /// use ndarray::simd::I32x16;
    /// let a = I32x16::from_array([3, -3, -1, 1, 0, i32::MIN, i32::MAX, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    /// let r = a.saturating_rounding_doubling_high_mul(I32x16::splat(1 << 30)).to_array();
    /// // 1.5 -> 2, -1.5 -> -1 (tie toward +inf), -0.5 -> 0, 0.5 -> 1.
    /// assert_eq!(r[..7], [2, -1, 0, 1, 0, -1_073_741_824, 1_073_741_824]);
    /// let m = I32x16::splat(i32::MIN).saturating_rounding_doubling_high_mul(I32x16::splat(i32::MIN));
    /// assert!(m.to_array().iter().all(|&x| x == i32::MAX));
    /// ```
    #[inline(always)]
    pub fn saturating_rounding_doubling_high_mul(self, b: Self) -> Self {
        // Exact for both product signs: C++ truncating division after the sign-dependent nudge
        // equals the flooring shift of `a*b + 2^30` (taking bits 31..=62 as the i32), computed
        // with `vpmuldq` on even lanes and on odd lanes after a 32-bit shift down; `MIN*MIN`
        // (2^31, not representable) is blended to `MAX`.
        let (alo, ahi) = self.avx2_halves();
        let (blo, bhi) = b.avx2_halves();
        Self::from_avx2_halves(Self::srdhm_half(alo, blo), Self::srdhm_half(ahi, bhi))
    }

    /// Rounding arithmetic right shift (gemmlowp / TFLM `RoundingDivideByPOT`) with a
    /// per-lane exponent: `x / 2^e` rounded to nearest, **ties away from zero**.
    /// `exponent` lanes must be in `0..=31`; other values are a contract violation
    /// (the result is unspecified, but no undefined behaviour).
    ///
    /// ```
    /// use ndarray::simd::I32x16;
    /// let x = I32x16::from_array([5, -5, 3, -3, 2, -2, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0]);
    /// let r = x.rounding_divide_by_pot(I32x16::splat(1)).to_array();
    /// assert_eq!(r[..8], [3, -3, 2, -2, 1, -1, 1, -1]); // negative ties go away from zero
    /// let e = I32x16::from_array([0, 1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 31]);
    /// let r = I32x16::splat(-10).rounding_divide_by_pot(e).to_array();
    /// assert_eq!(r[..6], [-10, -5, -3, -1, -1, 0]);
    /// assert_eq!(r[15], 0);
    /// let m = I32x16::splat(i32::MIN).rounding_divide_by_pot(I32x16::splat(31)).to_array();
    /// assert_eq!(m[0], -1);
    /// ```
    #[inline(always)]
    pub fn rounding_divide_by_pot(self, exponent: Self) -> Self {
        let (xlo, xhi) = self.avx2_halves();
        let (elo, ehi) = exponent.avx2_halves();
        Self::from_avx2_halves(Self::rdpot_half(xlo, elo), Self::rdpot_half(xhi, ehi))
    }

    /// Per-lane fixed-point requantization (gemmlowp / TFLM `MultiplyByQuantizedMultiplier`,
    /// double rounding): with `left = max(shift, 0)`, `right = max(-shift, 0)`,
    /// `rounding_divide_by_pot(srdhm(x << left, multiplier), right)`.
    ///
    /// Contract: `multiplier >= 0`, `-31 <= shift <= 30`, and `x << left` must not
    /// overflow (TFLM asserts; this wraps).
    ///
    /// ```
    /// use ndarray::simd::I32x16;
    /// let x = I32x16::from_array([100, -100, 7, -7, 7, -7, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    /// let s = I32x16::from_array([0, 0, 0, 0, -1, -1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    /// let r = x.multiply_by_quantized_multiplier(I32x16::splat(1 << 30), s).to_array();
    /// assert_eq!(r[..7], [50, -50, 4, -3, 2, -2, 6]);
    /// ```
    #[inline(always)]
    pub fn multiply_by_quantized_multiplier(self, multiplier: Self, shift: Self) -> Self {
        let (xlo, xhi) = self.avx2_halves();
        let (mlo, mhi) = multiplier.avx2_halves();
        let (slo, shi) = shift.avx2_halves();
        // SAFETY: AVX2 run-time precondition (see `avx2_halves`); register-only (`vpsllvd` wraps,
        // like the scalar `wrapping_mul(1 << left)`).
        unsafe {
            let zero = _mm256_setzero_si256();
            let part = |x: __m256i, m: __m256i, s: __m256i| {
                let left = _mm256_max_epi32(s, zero);
                let right = _mm256_max_epi32(_mm256_sub_epi32(zero, s), zero);
                Self::rdpot_half(Self::srdhm_half(_mm256_sllv_epi32(x, left), m), right)
            };
            Self::from_avx2_halves(part(xlo, mlo, slo), part(xhi, mhi, shi))
        }
    }
}

impl I32x16 {
    /// Narrow two 16×i32 vectors to one 32×i16 vector with signed saturation: lanes 0..16
    /// come from `self`, lanes 16..32 from `hi`, each clamped to `i16::MIN..=i16::MAX`.
    ///
    /// ```
    /// use ndarray::simd::I32x16;
    /// let lo = I32x16::from_array([i32::MIN, -32769, -32768, -1, 0, 1, 32767, 32768, i32::MAX, 5, -5, 7, -7, 9, -9, 0]);
    /// let hi = I32x16::splat(70_000);
    /// let v = lo.narrow_saturating_i16(hi).to_array();
    /// assert_eq!(v[..9], [-32768, -32768, -32768, -1, 0, 1, 32767, 32767, 32767]);
    /// assert!(v[16..].iter().all(|&x| x == 32767));
    /// ```
    #[inline(always)]
    pub fn narrow_saturating_i16(self, hi: Self) -> I16x32 {
        use core::arch::x86_64::*;
        let mut out = [0i16; 32];
        // SAFETY: SSE2 is part of the x86_64 baseline. The loads read 16-byte quarters of the
        // two 64-byte arrays (k < 4) and the stores write 16-byte quarters of the 64-byte `out`.
        unsafe {
            let o = out.as_mut_ptr() as *mut __m128i;
            for (h, src) in [&self.0, &hi.0].into_iter().enumerate() {
                let p = src.as_ptr() as *const __m128i;
                _mm_storeu_si128(o.add(2 * h), _mm_packs_epi32(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1))));
                _mm_storeu_si128(
                    o.add(2 * h + 1),
                    _mm_packs_epi32(_mm_loadu_si128(p.add(2)), _mm_loadu_si128(p.add(3))),
                );
            }
        }
        I16x32(out)
    }

    /// The two 256-bit halves of the 64-byte-aligned array, loaded once.
    #[inline(always)]
    fn avx2_halves(self) -> (__m256i, __m256i) {
        // SAFETY: AVX2 is a run-time precondition of this arm, the caller's
        // obligation (see `U64x8::avx2_halves`); the array is 64 bytes, both loads in bounds.
        unsafe {
            let p = self.0.as_ptr() as *const __m256i;
            (_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)))
        }
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Horizontal signed minimum. `iter().min()` measured fully scalar on
    /// the codegen oracle (17 `cmpl` on GPRs, 0 packed), so this is a
    /// `vpminsd` tree: 16 → 8 → 4 → 2 → 1 lanes. Exact — min is order-free.
    #[inline(always)]
    pub fn reduce_min(self) -> i32 {
        let (lo, hi) = self.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); pure register ops.
        unsafe {
            let m8 = _mm256_min_epi32(lo, hi);
            let m4 = _mm_min_epi32(_mm256_castsi256_si128(m8), _mm256_extracti128_si256(m8, 1));
            let m2 = _mm_min_epi32(m4, _mm_shuffle_epi32(m4, 0b01_00_11_10));
            let m1 = _mm_min_epi32(m2, _mm_shuffle_epi32(m2, 0b00_00_00_01));
            _mm_cvtsi128_si32(m1)
        }
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Horizontal signed maximum — the `vpmaxsd` twin of [`Self::reduce_min`].
    #[inline(always)]
    pub fn reduce_max(self) -> i32 {
        let (lo, hi) = self.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); pure register ops.
        unsafe {
            let m8 = _mm256_max_epi32(lo, hi);
            let m4 = _mm_max_epi32(_mm256_castsi256_si128(m8), _mm256_extracti128_si256(m8, 1));
            let m2 = _mm_max_epi32(m4, _mm_shuffle_epi32(m4, 0b01_00_11_10));
            let m1 = _mm_max_epi32(m2, _mm_shuffle_epi32(m2, 0b00_00_00_01));
            _mm_cvtsi128_si32(m1)
        }
    }
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = self.0[i].min(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = self.0[i].max(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn cast_f32(self) -> F32x16 {
        // SAFETY: AVX2 is compiled in for this backend; the two unaligned
        // 256-bit loads read lanes 0..8 and 8..16 of the 16-lane array.
        // `vcvtdq2ps` rounds to nearest like `as f32`, so the result is the
        // same as the scalar cast for every `i32`.
        unsafe {
            let p = self.0.as_ptr() as *const __m256i;
            F32x16(
                crate::simd_avx512::F32x8(_mm256_cvtepi32_ps(_mm256_loadu_si256(p))),
                crate::simd_avx512::F32x8(_mm256_cvtepi32_ps(_mm256_loadu_si256(p.add(1)))),
            )
        }
    }
    #[inline(always)]
    pub fn abs(self) -> Self {
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = self.0[i].abs();
        }
        Self(o)
    }

    /// Load 16 × i16, sign-extend to 16 × i32.
    #[inline(always)]
    pub fn from_i16_slice(s: &[i16]) -> Self {
        assert!(s.len() >= 16);
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = s[i] as i32;
        }
        Self(o)
    }

    /// Narrow 16 × i32 to 16 × i16 (truncation).
    #[inline(always)]
    pub fn to_i16_array(self) -> [i16; 16] {
        let mut o = [0i16; 16];
        for i in 0..16 {
            o[i] = self.0[i] as i16;
        }
        o
    }

    /// Mask: bit i set where lane i >= 0 (LSB-first, lane 0 = bit 0).
    ///
    /// `>= 0` is "sign bit clear", so this is the complement of the packed
    /// sign-bit extraction `vmovmskps` performs on each 256-bit half. The
    /// scalar-loop spelling measured MIXED on the codegen oracle (LLVM
    /// vectorized lanes 1..=12 and peeled lanes 0 and 13..=15 into scalar
    /// `shll`/`orl` bit assembly); this is the clean two-`vmovmskps` form.
    #[inline(always)]
    pub fn cmpge_zero_mask(self) -> u16 {
        let (lo, hi) = self.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); the casts reinterpret bits only.
        let neg = unsafe {
            (_mm256_movemask_ps(_mm256_castsi256_ps(lo)) as u32)
                | ((_mm256_movemask_ps(_mm256_castsi256_ps(hi)) as u32) << 8)
        };
        !(neg as u16)
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Lane-wise **signed** greater-than as a packed 16-bit bitmask.
    ///
    /// Bit `i` of the result is set iff `self.lane(i) > other.lane(i)` under
    /// two's-complement signed ordering. Bit order is **LSB-first**: lane `0`
    /// occupies bit `0`. Same convention as [`Self::cmpge_zero_mask`].
    ///
    /// Edge cases (all exact; no saturation, wrapping, or clamping):
    /// * `i32::MIN` as the threshold is set for every lane strictly greater
    ///   than it, and clear for lanes equal to `i32::MIN`.
    /// * `i32::MAX` as the threshold yields `0` — no `i32` exceeds it.
    /// * Comparison is signed, *not* bit-pattern: `-1 > 0` is `false`.
    ///
    /// `vpcmpgtd` per 256-bit half, then `vmovmskps` on the all-ones/all-zeros
    /// lanes — bit `i` of each 8-bit movemask is lane `i`'s sign bit, so the
    /// two halves concatenate LSB-first with no reordering.
    ///
    /// The earlier index-loop spelling measured MIXED on the codegen oracle
    /// (`gt_bitmask_i32x16`, 2026-09-14: 23 packed but lanes 0 and 13..=15
    /// peeled off into scalar compares and `shll`/`orl` assembly) — the doc
    /// comment that stood here claimed a clean packed lowering, which the
    /// measurement did not bear out. Hence the intrinsic realization.
    #[inline(always)]
    pub fn gt_bitmask(self, other: Self) -> u16 {
        let (a_lo, a_hi) = self.avx2_halves();
        let (b_lo, b_hi) = other.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); pure register ops.
        unsafe {
            let lo = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a_lo, b_lo))) as u32;
            let hi = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a_hi, b_hi))) as u32;
            (lo | (hi << 8)) as u16
        }
    }

    /// Per-lane select by a 16-bit mask: lane `i` of the result is `b`'s lane
    /// `i` when bit `i` of `mask` is set (LSB-first, lane 0 is bit 0), and
    /// `a`'s lane `i` otherwise. The chosen lane is copied bit for bit.
    ///
    /// Same argument order as `U8x64::mask_blend`. The mask is the form
    /// [`Self::gt_bitmask`] returns, so `mask_blend(a.gt_bitmask(b), a, b)`
    /// is the lane-wise signed minimum.
    ///
    /// ```
    /// use ndarray::simd::I32x16;
    /// let a = I32x16::splat(1);
    /// let b = I32x16::splat(-7);
    /// let r = I32x16::mask_blend(0b1000_0000_0000_0101, a, b).to_array();
    /// assert_eq!(r, [-7, 1, -7, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -7]);
    /// ```
    ///
    /// Each 256-bit half turns its 8 mask bits into all-ones lanes (broadcast,
    /// AND with one bit per lane, compare) and selects with `vpblendvb`.
    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn mask_blend(mask: u16, a: Self, b: Self) -> Self {
        let (a_lo, a_hi) = a.avx2_halves();
        let (b_lo, b_hi) = b.avx2_halves();
        // SAFETY: AVX2 (see `avx2_halves`); register-only ops.
        unsafe {
            let bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let m_lo = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((mask & 0xFF) as i32), bit), bit);
            let m_hi = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((mask >> 8) as i32), bit), bit);
            Self::from_avx2_halves(_mm256_blendv_epi8(a_lo, b_lo, m_lo), _mm256_blendv_epi8(a_hi, b_hi, m_hi))
        }
    }
}
impl Mul for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = self.0[i].wrapping_mul(r.0[i]);
        }
        Self(o)
    }
}
impl MulAssign for I32x16 {
    #[inline(always)]
    fn mul_assign(&mut self, r: Self) {
        *self = *self * r;
    }
}
impl Neg for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = -self.0[i];
        }
        Self(o)
    }
}

impl I64x8 {
    #[inline(always)]
    pub fn reduce_min(self) -> i64 {
        *self.0.iter().min().unwrap()
    }
    #[inline(always)]
    pub fn reduce_max(self) -> i64 {
        *self.0.iter().max().unwrap()
    }
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        let mut o = [0i64; 8];
        for i in 0..8 {
            o[i] = self.0[i].min(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        let mut o = [0i64; 8];
        for i in 0..8 {
            o[i] = self.0[i].max(other.0[i]);
        }
        Self(o)
    }
}

// ═══════════════════════════════════════════════════════════════════
// U8x32 — native AVX2 byte vector (one __m256i = 32 bytes).
//
// The AVX2-tier "byte width" for the polyfill. AVX-512's U8x64 lives in
// simd_avx512.rs and maps to one __m512i; on AVX2 the equivalent 64-byte
// shape (the U8x64 macro above) is implemented as a scalar [u8; 64]
// fallback because AVX2's natural byte width is 32, not 64. Consumers
// that want REAL AVX2 SIMD speedup over scalar should chunk their data
// in 32-byte windows and use U8x32.
//
// Requires AVX2 at run time. This arm is compiled into every x86_64 build
// (see `simd.rs`), so the obligation is the caller's. Calling these methods on a baseline
// x86_64 build (no AVX2) would SIGILL — same constraint as the rest of
// the file's `_mm256_*` users (e.g. the AVX2 popcount at line ~357).
// ═══════════════════════════════════════════════════════════════════

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// 32-byte unsigned-integer SIMD vector mapping to one AVX2 `__m256i`.
///
/// API mirrors `simd_avx512::U8x64` so consumer code can pick the natural
/// byte width for its loop (32 on AVX2, 64 on AVX-512) and rely on the
/// same method set. The polyfill in `simd.rs` re-exports both.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U8x32(pub __m256i);

#[cfg(target_arch = "x86_64")]
impl U8x32 {
    /// Number of u8 lanes (32 = one AVX2 ymm register).
    pub const LANES: usize = 32;

    // ── Constructors ────────────────────────────────────────────────

    /// Broadcast a single byte to all 32 lanes.
    #[inline(always)]
    pub fn splat(v: u8) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, see
        // `U64x8::avx2_halves`); `_mm256_set1_epi8` needs AVX, which AVX2 implies.
        Self(unsafe { _mm256_set1_epi8(v as i8) })
    }

    /// Unaligned load 32 bytes from a slice. Panics if `s.len() < 32`.
    #[inline(always)]
    pub fn from_slice(s: &[u8]) -> Self {
        assert!(s.len() >= 32, "U8x32::from_slice needs ≥32 bytes");
        // SAFETY: bounds checked above; loadu allows unaligned src.
        Self(unsafe { _mm256_loadu_si256(s.as_ptr() as *const __m256i) })
    }

    /// Unaligned load 32 bytes from a raw pointer — NO bounds check. The
    /// zero-overhead hot-loop load: `from_slice`'s `assert!` plus the caller's
    /// slice-index bounds check both vanish, which in a tight scan (one load per
    /// code/LUT group — e.g. a 4-bit-PQ ADC FastScan inner loop) is a measurable
    /// tax vs a bare `_mm256_loadu_si256`. Use only where the index is already
    /// proven in range.
    ///
    /// # Safety
    /// `ptr` must point to at least 32 readable bytes.
    #[inline(always)]
    pub unsafe fn from_ptr(ptr: *const u8) -> Self {
        Self(_mm256_loadu_si256(ptr as *const __m256i))
    }

    /// Load 32 bytes from a fixed-size array.
    #[inline(always)]
    pub fn from_array(arr: [u8; 32]) -> Self {
        // SAFETY: `arr` is exactly 32 bytes contiguous; loadu allows any align.
        Self(unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) })
    }

    /// Store all 32 bytes to a `[u8; 32]` array.
    #[inline(always)]
    pub fn to_array(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        // SAFETY: `out` is exactly 32 bytes contiguous; storeu allows any align.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, self.0) };
        out
    }

    /// Copy all 32 bytes into a mutable slice. Panics if `s.len() < 32`.
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u8]) {
        assert!(s.len() >= 32, "U8x32::copy_to_slice needs ≥32 bytes");
        // SAFETY: bounds checked above; storeu allows unaligned dst.
        unsafe { _mm256_storeu_si256(s.as_mut_ptr() as *mut __m256i, self.0) };
    }

    // ── Reductions ──────────────────────────────────────────────────

    /// Sum of all 32 bytes, modulo 2^8. Wraps on overflow.
    #[inline(always)]
    pub fn reduce_sum(self) -> u8 {
        let arr = self.to_array();
        arr.iter().fold(0u8, |acc, &b| acc.wrapping_add(b))
    }

    /// Unsigned minimum across all 32 lanes.
    #[inline(always)]
    pub fn reduce_min(self) -> u8 {
        let arr = self.to_array();
        *arr.iter().min().unwrap()
    }

    /// Unsigned maximum across all 32 lanes.
    #[inline(always)]
    pub fn reduce_max(self) -> u8 {
        let arr = self.to_array();
        *arr.iter().max().unwrap()
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Sum-of-absolute-differences against zero ⇒ horizontal byte sum
    /// folded into the low 64 bits of each 128-bit lane, then combined.
    /// Returns the total as u64 (does NOT wrap at 2^8). Useful for
    /// counting set bits in popcount-style masks.
    #[inline(always)]
    pub fn sum_bytes_u64(self) -> u64 {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        let sums = unsafe { _mm256_sad_epu8(self.0, _mm256_setzero_si256()) };
        // sad_epu8 places 4 partial sums (one per 64-bit lane) in u16 slots.
        // Pull them out and add manually — small N, scalar is fine.
        let mut tmp = [0u64; 4];
        unsafe { _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, sums) };
        tmp[0] + tmp[1] + tmp[2] + tmp[3]
    }

    // ── Min / max (lane-wise) ───────────────────────────────────────

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Lane-wise unsigned min.
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_min_epu8(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Lane-wise unsigned max.
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_max_epu8(self.0, other.0) })
    }

    // ── Comparison → bitmask ────────────────────────────────────────

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Per-lane equality. Returns a 32-bit mask: bit `i` set iff
    /// `self[i] == other[i]`. (Matches the shape of `U8x64::cmpeq_mask`
    /// at the natural AVX2 width.)
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u32 {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        let eq = unsafe { _mm256_cmpeq_epi8(self.0, other.0) };
        // movemask_epi8 extracts the MSB of each byte. After cmpeq, each
        // lane is 0xFF (match) or 0x00 (mismatch); MSB matches what we want.
        unsafe { _mm256_movemask_epi8(eq) as u32 }
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Per-lane unsigned greater-than. Returns a 32-bit mask.
    /// AVX2 only has signed `_mm256_cmpgt_epi8`, so we XOR both
    /// operands with `0x80` to convert unsigned ↔ signed (preserves
    /// ordering for unsigned compare).
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u32 {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        unsafe {
            let bias = _mm256_set1_epi8(i8::MIN); // 0x80
            let a_s = _mm256_xor_si256(self.0, bias);
            let b_s = _mm256_xor_si256(other.0, bias);
            let gt = _mm256_cmpgt_epi8(a_s, b_s);
            _mm256_movemask_epi8(gt) as u32
        }
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Extract MSB of each lane as a 32-bit mask (matches
    /// `U8x64::movemask` at AVX2 width).
    #[inline(always)]
    pub fn movemask(self) -> u32 {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        unsafe { _mm256_movemask_epi8(self.0) as u32 }
    }

    // ── Saturating arithmetic ────────────────────────────────────────

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Per-lane saturating unsigned add: `min(a + b, 255)`.
    #[inline(always)]
    pub fn saturating_add(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_adds_epu8(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Per-lane saturating unsigned sub: `max(a - b, 0)`.
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_subs_epu8(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Per-lane unsigned rounded average: `(a + b + 1) >> 1`.
    #[inline(always)]
    pub fn pairwise_avg(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_avg_epu8(self.0, other.0) })
    }

    // ── 16-bit-lane shifts (used by nibble pack/unpack) ─────────────

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Right shift each 16-bit lane by `imm` bits. (AVX2 has no native
    /// 8-bit shift; 16-bit shift + mask is the standard idiom.)
    #[inline(always)]
    pub fn shr_epi16(self, imm: u32) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`). `imm` is an arbitrary count; we use the
        // vector-count form to avoid the const-generic constraint.
        Self(unsafe { _mm256_srl_epi16(self.0, _mm_cvtsi32_si128(imm as i32)) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Left shift each 16-bit lane by `imm` bits.
    #[inline(always)]
    pub fn shl_epi16(self, imm: u32) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`). Vector-count form (see shr_epi16).
        Self(unsafe { _mm256_sll_epi16(self.0, _mm_cvtsi32_si128(imm as i32)) })
    }

    // ── Lane shuffles ───────────────────────────────────────────────

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Within-128-bit-lane byte shuffle. `idx[i]` (0..16) selects the
    /// source byte within the SAME 128-bit half; high-bit set in
    /// `idx[i]` zeroes the output lane. Matches `_mm256_shuffle_epi8`.
    /// (Cross-lane permute is NOT available in pure AVX2 — use
    /// `permute_bytes` for that, which falls back to scalar.)
    #[inline(always)]
    pub fn shuffle_bytes(self, idx: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_shuffle_epi8(self.0, idx.0) })
    }

    /// Cross-lane byte permute (full 32-byte). AVX2 has no native
    /// cross-lane byte permute, so this falls back to scalar — same
    /// shape as `simd_avx512::U8x64::permute_bytes` does on
    /// AVX-512F-without-VBMI hosts.
    ///
    /// `idx[i]` selects the source byte at position `idx[i] & 0x1F`.
    #[inline(always)]
    pub fn permute_bytes(self, idx: Self) -> Self {
        let src = self.to_array();
        let idx_arr = idx.to_array();
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = src[(idx_arr[i] & 0x1F) as usize];
        }
        Self::from_array(out)
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Interleave low 8 bytes of each 128-bit half (`_mm256_unpacklo_epi8`).
    /// Output: `[a0,b0, a1,b1, ..., a7,b7]` within each 128-bit half.
    #[inline(always)]
    pub fn unpack_lo_epi8(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_unpacklo_epi8(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Interleave high 8 bytes of each 128-bit half (`_mm256_unpackhi_epi8`).
    #[inline(always)]
    pub fn unpack_hi_epi8(self, other: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_unpackhi_epi8(self.0, other.0) })
    }

    // ── Conditional move via bit mask ───────────────────────────────

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Select `a` where mask bit is set, else `b`. The mask is a
    /// `U8x32` whose lane MSB acts as the boolean (matches
    /// `_mm256_blendv_epi8` semantics — different from the
    /// 64-bit-bitmask shape of `U8x64::mask_blend`).
    #[inline(always)]
    pub fn mask_blend(mask: Self, a: Self, b: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_blendv_epi8(b.0, a.0, mask.0) })
    }

    // ── Pre-computed LUT used by nibble popcount ───────────────────

    /// Returns a `U8x32` populated with the nibble-popcount lookup
    /// table replicated across both 128-bit halves. `shuffle_bytes`
    /// with this LUT computes `popcount(nibble)` for 32 bytes in
    /// parallel.
    #[inline(always)]
    pub fn nibble_popcount_lut() -> Self {
        // Index i ∈ [0,15] → number of set bits in i.
        Self::from_array([
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        ])
    }

    /// Reinterpret the 32 bytes as 16 × u16 (zero-cost bitcast — same `__m256i`).
    /// The PQ4-ADC FastScan accumulates `shuffle_bytes` LUT results (u8 lanes,
    /// each ≤ 127) into a `U16x16` accumulator via `_mm256_add_epi16`; this is
    /// the bridge from the gather result to the 16-bit accumulator.
    #[inline(always)]
    pub fn as_u16x16(self) -> U16x16 {
        U16x16(self.0)
    }
}

#[cfg(target_arch = "x86_64")]
impl U8x32 {
    /// Expand 32 mask bits into a 32-byte blend mask: byte `i` has its MSB
    /// set iff bit `i` of `bits` is set (other bits of the byte are zero).
    ///
    /// SWAR in general-purpose registers, 8 lanes per `u64`, no shuffle and
    /// no table: multiplying the byte by `0x0101..01` replicates it into all
    /// eight bytes, `& 0x8040_2010_0804_0201` keeps bit `j` in byte `j`, so
    /// each byte is 0 or a single power of two (<= 0x80). Adding `0x7F` to
    /// each byte then carries into the MSB exactly when the byte is nonzero,
    /// with no carry crossing a byte boundary; OR-ing the original back in
    /// and masking with `0x80..80` leaves the MSB set iff the byte was nonzero.
    #[inline(always)]
    fn bits_to_msb_bytes(bits: u32) -> Self {
        let mut arr = [0u8; 32];
        for q in 0..4usize {
            let byte = u64::from((bits >> (8 * q)) & 0xFF);
            let spread = byte.wrapping_mul(0x0101_0101_0101_0101) & 0x8040_2010_0804_0201;
            let msb = (spread.wrapping_add(0x7F7F_7F7F_7F7F_7F7F) | spread) & 0x8080_8080_8080_8080;
            arr[8 * q..8 * q + 8].copy_from_slice(&msb.to_le_bytes());
        }
        Self::from_array(arr)
    }
}

// Bitwise + arithmetic operator impls so consumers can use natural
// `a + b`, `a & b`, etc. without method chaining. Match the U8x64 shape.

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
#[cfg(target_arch = "x86_64")]
impl core::ops::BitAnd for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_and_si256(self.0, rhs.0) })
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
#[cfg(target_arch = "x86_64")]
impl core::ops::BitOr for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_or_si256(self.0, rhs.0) })
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
#[cfg(target_arch = "x86_64")]
impl core::ops::BitXor for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`).
        Self(unsafe { _mm256_xor_si256(self.0, rhs.0) })
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
#[cfg(target_arch = "x86_64")]
impl core::ops::Add for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`). WRAPS — use saturating_add for clamp.
        Self(unsafe { _mm256_add_epi8(self.0, rhs.0) })
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
#[cfg(target_arch = "x86_64")]
impl core::ops::Sub for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        // SAFETY: AVX2 must be present at run time (caller obligation, not a
        // compile-time guarantee; see `U64x8::avx2_halves`). WRAPS — use saturating_sub for clamp.
        Self(unsafe { _mm256_sub_epi8(self.0, rhs.0) })
    }
}

#[cfg(target_arch = "x86_64")]
impl core::fmt::Debug for U8x32 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "U8x32({:?})", self.to_array())
    }
}

#[cfg(target_arch = "x86_64")]
impl Default for U8x32 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0)
    }
}

// ═══════════════════════════════════════════════════════════════════
// U8x32 tests
// ═══════════════════════════════════════════════════════════════════

// Off the x86-64-v2 arm: these call AVX2 intrinsics directly, and a v2 build
// (SSE4.2, no AVX) routes `crate::simd` to the scalar realization instead.
#[cfg(all(test, target_arch = "x86_64", target_feature = "avx"))]
mod u8x32_tests {
    use super::U8x32;

    #[test]
    fn splat_and_to_array() {
        let v = U8x32::splat(42);
        assert_eq!(v.to_array(), [42u8; 32]);
    }

    #[test]
    fn from_array_roundtrip() {
        let arr: [u8; 32] = core::array::from_fn(|i| i as u8);
        let v = U8x32::from_array(arr);
        assert_eq!(v.to_array(), arr);
    }

    #[test]
    fn from_slice_to_slice() {
        let src: Vec<u8> = (0..40).map(|i| i as u8).collect();
        let v = U8x32::from_slice(&src);
        let mut dst = vec![0u8; 32];
        v.copy_to_slice(&mut dst);
        assert_eq!(&dst[..], &src[..32]);
    }

    #[test]
    fn reduce_sum_wraps() {
        // 32 × 8 = 256 → wraps to 0 in u8.
        let v = U8x32::splat(8);
        assert_eq!(v.reduce_sum(), 0);
    }

    #[test]
    fn sum_bytes_u64_does_not_wrap() {
        // 32 × 100 = 3200 — beyond u8, but sum_bytes_u64 returns full u64.
        let v = U8x32::splat(100);
        assert_eq!(v.sum_bytes_u64(), 3200);
    }

    #[test]
    fn reduce_min_max() {
        let arr: [u8; 32] = core::array::from_fn(|i| (i * 7 + 3) as u8);
        let v = U8x32::from_array(arr);
        assert_eq!(v.reduce_min(), *arr.iter().min().unwrap());
        assert_eq!(v.reduce_max(), *arr.iter().max().unwrap());
    }

    #[test]
    fn simd_min_max_unsigned() {
        let a = U8x32::from_array(core::array::from_fn(|i| i as u8));
        let b = U8x32::from_array(core::array::from_fn(|i| (31 - i) as u8));
        let lo = a.simd_min(b).to_array();
        let hi = a.simd_max(b).to_array();
        for i in 0..32 {
            assert_eq!(lo[i], (i as u8).min((31 - i) as u8));
            assert_eq!(hi[i], (i as u8).max((31 - i) as u8));
        }
    }

    #[test]
    fn cmpeq_mask_matches_scalar() {
        let a: [u8; 32] = core::array::from_fn(|i| (i & 7) as u8);
        let b: [u8; 32] = core::array::from_fn(|i| (i & 6) as u8);
        let va = U8x32::from_array(a);
        let vb = U8x32::from_array(b);
        let m = va.cmpeq_mask(vb);
        for i in 0..32 {
            let bit = (m >> i) & 1 == 1;
            assert_eq!(bit, a[i] == b[i], "lane {} disagrees", i);
        }
    }

    #[test]
    fn cmpgt_mask_matches_scalar_unsigned() {
        // High bytes (>= 128) must compare as unsigned, NOT signed.
        let a: [u8; 32] = core::array::from_fn(|i| (i * 9) as u8);
        let b: [u8; 32] = core::array::from_fn(|i| (200u8.wrapping_sub(i as u8)) as u8);
        let va = U8x32::from_array(a);
        let vb = U8x32::from_array(b);
        let m = va.cmpgt_mask(vb);
        for i in 0..32 {
            let bit = (m >> i) & 1 == 1;
            assert_eq!(bit, a[i] > b[i], "lane {} disagrees (a={} b={})", i, a[i], b[i]);
        }
    }

    #[test]
    fn saturating_add_clamps() {
        let a = U8x32::splat(200);
        let b = U8x32::splat(100);
        assert_eq!(a.saturating_add(b).to_array(), [255u8; 32]);
    }

    #[test]
    fn saturating_sub_clamps() {
        let a = U8x32::splat(10);
        let b = U8x32::splat(50);
        assert_eq!(a.saturating_sub(b).to_array(), [0u8; 32]);
    }

    #[test]
    fn pairwise_avg_rounds_up() {
        let a = U8x32::splat(7);
        let b = U8x32::splat(8);
        // (7 + 8 + 1) >> 1 = 8
        assert_eq!(a.pairwise_avg(b).to_array(), [8u8; 32]);
    }

    #[test]
    fn shr_epi16_extracts_nibble() {
        // Pack 0xAB in low byte of each 16-bit pair, shift right 4 → 0x0A.
        let mut arr = [0u8; 32];
        for i in (0..32).step_by(2) {
            arr[i] = 0xAB;
        }
        let shifted = U8x32::from_array(arr).shr_epi16(4).to_array();
        for i in (0..32).step_by(2) {
            assert_eq!(shifted[i], 0x0A);
            assert_eq!(shifted[i + 1], 0x00);
        }
    }

    #[test]
    fn permute_bytes_reverse() {
        let src: [u8; 32] = core::array::from_fn(|i| i as u8);
        let idx: [u8; 32] = core::array::from_fn(|i| (31 - i) as u8);
        let out = U8x32::from_array(src)
            .permute_bytes(U8x32::from_array(idx))
            .to_array();
        for i in 0..32 {
            assert_eq!(out[i], src[31 - i]);
        }
    }

    #[test]
    fn mask_blend_selects_per_msb() {
        let a = U8x32::splat(0xAA);
        let b = U8x32::splat(0x55);
        // Mask with MSB set on every other lane → selects a/b alternating.
        let mask_arr: [u8; 32] = core::array::from_fn(|i| if i % 2 == 0 { 0x80 } else { 0x00 });
        let mask = U8x32::from_array(mask_arr);
        let out = U8x32::mask_blend(mask, a, b).to_array();
        for i in 0..32 {
            assert_eq!(out[i], if i % 2 == 0 { 0xAA } else { 0x55 });
        }
    }

    #[test]
    fn nibble_popcount_lut_via_shuffle() {
        let lut = U8x32::nibble_popcount_lut();
        // For each possible nibble value 0..15, shuffle should produce
        // its popcount.
        let idx: [u8; 32] = core::array::from_fn(|i| (i & 0x0F) as u8);
        let counts = lut.shuffle_bytes(U8x32::from_array(idx)).to_array();
        for i in 0..32 {
            let n = (i & 0x0F) as u32;
            assert_eq!(counts[i] as u32, n.count_ones(), "lane {}", i);
        }
    }
}

/// Lowercase aliases (std::simd convention).
#[allow(non_camel_case_types)]
pub type f32x16 = F32x16;
#[allow(non_camel_case_types)]
pub type f64x8 = F64x8;
#[allow(non_camel_case_types)]
pub type u8x64 = U8x64;
#[cfg(target_arch = "x86_64")]
#[allow(non_camel_case_types)]
pub type u8x32 = U8x32;
#[allow(non_camel_case_types)]
pub type i32x16 = I32x16;
#[allow(non_camel_case_types)]
pub type i64x8 = I64x8;
#[allow(non_camel_case_types)]
pub type u32x16 = U32x16;
#[allow(non_camel_case_types)]
pub type u64x8 = U64x8;
#[allow(non_camel_case_types)]
pub type i8x64 = I8x64;
#[allow(non_camel_case_types)]
pub type i16x32 = I16x32;

// Lowercase aliases for the 256-bit polyfills added in the 2026-05-20
// missing-lanes sweep.
#[allow(non_camel_case_types)]
pub type u16x16 = U16x16;
#[allow(non_camel_case_types)]
pub type u32x8 = U32x8;
#[allow(non_camel_case_types)]
pub type u64x4 = U64x4;
#[allow(non_camel_case_types)]
pub type i32x8 = I32x8;
#[allow(non_camel_case_types)]
pub type i64x4 = I64x4;

// Off the x86-64-v2 arm: these call AVX2 intrinsics directly, and a v2 build
// (SSE4.2, no AVX) routes `crate::simd` to the scalar realization instead.
#[cfg(all(test, target_feature = "avx"))]
mod tests {
    use super::*;

    /// Fails if either variable shift disagrees with the scalar `<<` / `>>`
    /// on any lane for any count in 0..64 (a swapped intrinsic, a halves
    /// mix-up, or a count applied to the wrong lane all show here).
    #[test]
    fn u64x8_variable_shifts_match_scalar_per_lane() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut fired = 0usize;
        for round in 0..256 {
            let vals: [u64; 8] = core::array::from_fn(|_| next());
            // per-lane counts, deliberately NOT uniform, all below 64
            let cnts: [u64; 8] = core::array::from_fn(|i| (round as u64 * 7 + i as u64 * 11) % 64);
            let v = U64x8::from_array(vals);
            let c = U64x8::from_array(cnts);
            let l = (v << c).to_array();
            let r = (v >> c).to_array();
            for i in 0..8 {
                assert_eq!(l[i], vals[i] << cnts[i], "shl lane {i} count {}", cnts[i]);
                assert_eq!(r[i], vals[i] >> cnts[i], "shr lane {i} count {}", cnts[i]);
                if cnts[i] != 0 && (l[i] != vals[i] || r[i] != vals[i]) {
                    fired += 1;
                }
            }
        }
        // anti-vacuity: the shifts actually moved bits on most lanes
        assert!(fired > 256 * 8 / 2, "shifts did nothing on {fired} lanes");
    }

    /// `U8x64::cmpeq_mask`/`cmpgt_mask` are composed from two `U8x32`
    /// halves; this is the scalar oracle that composition must match
    /// bit-for-bit, over many random 64-byte pairs. Written here rather
    /// than imported so the reference is never the function under test.
    #[test]
    fn u8x64_cmpeq_and_cmpgt_mask_match_scalar_oracle() {
        // Same xorshift64 construction as `u64x8_variable_shifts_match_scalar_per_lane`
        // above, seeded differently, narrowed to a byte per draw.
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u8 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 56) as u8
        };

        let mut saw_mixed_eq = false;
        let mut saw_mixed_gt = false;

        for _ in 0..512 {
            let a: [u8; 64] = core::array::from_fn(|_| next_u8());
            let b: [u8; 64] = core::array::from_fn(|_| next_u8());

            let mut eq_expected = 0u64;
            let mut gt_expected = 0u64;
            for i in 0..64 {
                if a[i] == b[i] {
                    eq_expected |= 1u64 << i;
                }
                if a[i] > b[i] {
                    gt_expected |= 1u64 << i;
                }
            }

            let eq_actual = U8x64::from_array(a).cmpeq_mask(U8x64::from_array(b));
            let gt_actual = U8x64::from_array(a).cmpgt_mask(U8x64::from_array(b));
            assert_eq!(eq_actual, eq_expected, "cmpeq_mask mismatch for a={a:?} b={b:?}");
            assert_eq!(gt_actual, gt_expected, "cmpgt_mask mismatch for a={a:?} b={b:?}");

            if eq_actual != 0 && eq_actual != u64::MAX {
                saw_mixed_eq = true;
            }
            if gt_actual != 0 && gt_actual != u64::MAX {
                saw_mixed_gt = true;
            }
        }

        // Anti-vacuity: an always-zero or always-ones implementation must
        // not be able to pass just because it happens to agree with the
        // oracle on the all-zero/all-ones edge case alone.
        assert!(saw_mixed_eq, "512 random draws never produced a mixed cmpeq_mask result");
        assert!(saw_mixed_gt, "512 random draws never produced a mixed cmpgt_mask result");
    }

    /// AVX2 only has a SIGNED byte compare; `U8x32::cmpgt_mask` (which
    /// `U8x64::cmpgt_mask` composes) must bias both operands by 0x80 to
    /// recover UNSIGNED ordering. Exercise the sign boundary in EACH
    /// 32-lane half, since a wrong bias would only show up as a flipped
    /// bit, never as a panic or a type error.
    #[test]
    fn u8x64_cmpgt_mask_respects_unsigned_ordering_at_the_sign_boundary() {
        let mut a = [0u8; 64];
        let mut b = [0u8; 64];

        for base in [0usize, 32] {
            a[base] = 0x7F;
            b[base] = 0x80; // 0x7F > 0x80 is FALSE unsigned; TRUE if signed
            a[base + 1] = 0x80;
            b[base + 1] = 0x7F; // 0x80 > 0x7F is TRUE unsigned; FALSE if signed
            a[base + 2] = 0xFF;
            b[base + 2] = 0x00; // TRUE either way — sanity anchor
            a[base + 3] = 0x00;
            b[base + 3] = 0xFF; // FALSE either way — sanity anchor
            a[base + 4] = 0x80;
            b[base + 4] = 0x80; // equal — never > regardless of signedness
            a[base + 5] = 0xFF;
            b[base + 5] = 0xFF; // equal
        }

        let m = U8x64::from_array(a).cmpgt_mask(U8x64::from_array(b));

        for base in [0usize, 32] {
            assert!(m & (1u64 << (base + 1)) != 0, "0x80 > 0x7F must be TRUE at lane {}", base + 1);
            assert!(m & (1u64 << base) == 0, "0x7F > 0x80 must be FALSE at lane {base}");
        }

        // Full-lane cross-check: Rust's native `u8: PartialOrd` is already
        // an unsigned compare, so it doubles as the oracle for every lane,
        // not just the six named above.
        let mut expected = 0u64;
        for i in 0..64 {
            if a[i] > b[i] {
                expected |= 1u64 << i;
            }
        }
        assert_eq!(m, expected);
    }

    /// A single differing lane at each half's edges (0, 31, 32, 63) must
    /// set EXACTLY that one bit. 31/32 straddle the lo/hi `U8x32` split;
    /// a wrong half chosen, or a `<< 32` applied to the wrong operand,
    /// shows up here as a bit landing at the wrong position rather than
    /// as a compile error.
    #[test]
    fn u8x64_cmpeq_and_cmpgt_mask_isolate_lane_position() {
        for lane in [0usize, 31, 32, 63] {
            // cmpeq_mask: every lane differs except `lane`, which matches.
            let mut a = [1u8; 64];
            let mut b = [2u8; 64];
            a[lane] = 9;
            b[lane] = 9;
            let m = U8x64::from_array(a).cmpeq_mask(U8x64::from_array(b));
            assert_eq!(m, 1u64 << lane, "cmpeq_mask lane {lane}: expected exactly bit {lane} set");

            // cmpgt_mask: every lane is equal except `lane`, where a > b.
            let mut a2 = [7u8; 64];
            let mut b2 = [7u8; 64];
            a2[lane] = 200;
            b2[lane] = 50;
            let m2 = U8x64::from_array(a2).cmpgt_mask(U8x64::from_array(b2));
            assert_eq!(m2, 1u64 << lane, "cmpgt_mask lane {lane}: expected exactly bit {lane} set");
        }
    }

    #[test]
    fn test_dot_f32() {
        let a: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..100).map(|i| (i * 2) as f32).collect();
        let result = dot_f32(&a, &b);
        let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((result - expected).abs() < 1.0, "dot_f32: {} vs {}", result, expected);
    }

    #[test]
    fn test_dot_f64() {
        let a: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let b: Vec<f64> = (0..100).map(|i| (i * 2) as f64).collect();
        let result = dot_f64(&a, &b);
        let expected: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((result - expected).abs() < 1e-6);
    }

    #[test]
    fn test_axpy_f32() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut y = vec![10.0f32, 20.0, 30.0, 40.0];
        axpy_f32(2.0, &x, &mut y);
        assert_eq!(y, vec![12.0, 24.0, 36.0, 48.0]);
    }

    #[test]
    fn test_scal_f32() {
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
        scal_f32(3.0, &mut x);
        assert_eq!(x, vec![3.0, 6.0, 9.0, 12.0]);
    }

    #[test]
    fn test_asum_f32() {
        let x = vec![-1.0f32, 2.0, -3.0, 4.0];
        assert_eq!(asum_f32(&x), 10.0);
    }

    #[test]
    fn test_nrm2_f32() {
        let x = vec![3.0f32, 4.0];
        assert!((nrm2_f32(&x) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_hamming_distance_identical() {
        let a = vec![0xFFu8; 2048];
        let b = vec![0xFFu8; 2048];
        assert_eq!(hamming_distance(&a, &b), 0);
    }

    #[test]
    fn test_hamming_distance_all_different() {
        let a = vec![0x00u8; 64];
        let b = vec![0xFFu8; 64];
        assert_eq!(hamming_distance(&a, &b), 512);
    }

    #[test]
    fn test_hamming_distance_2kb() {
        let a: Vec<u8> = (0..2048).map(|i| (i % 256) as u8).collect();
        let b: Vec<u8> = (0..2048).map(|i| ((i + 1) % 256) as u8).collect();
        let dist = hamming_distance(&a, &b);
        let expected: u64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x ^ y).count_ones() as u64)
            .sum();
        assert_eq!(dist, expected);
    }

    #[test]
    fn test_hamming_batch() {
        let query = vec![0xAAu8; 16];
        let mut database = vec![0u8; 16 * 4];
        database[0..16].fill(0xAA);
        database[16..32].fill(0x55);
        database[32..40].fill(0xAA);
        database[40..48].fill(0x55);
        database[48..64].fill(0xAA);
        database[48] = 0x55;

        let distances = hamming_batch(&query, &database, 4, 16);
        assert_eq!(distances[0], 0);
        assert_eq!(distances[1], 128);
        assert_eq!(distances[2], 64);
        assert_eq!(distances[3], 8);
    }
}

// ════════════════════════════════════════════════════════════════════════════
// F16 IEEE 754 Precision Toolkit — AVX2-accelerated (F16C: 8 lanes per cycle)
//
// ⚠️  NOT FOR GGUF CALIBRATION — see simd_avx512.rs BF16 pipeline for that.
// This is for: sensor data, audio samples, ARM↔x86 interchange, memory savings.
//
// ┌─────────────────────────────────────────────────────────────────────────┐
// │ IEEE 754 binary16: 1 sign + 5 exponent (bias 15) + 10 mantissa        │
// │ Range: ±65504    Precision: 3.31 decimal digits    Subnormal: ±5.96e-8 │
// │                                                                         │
// │ f16→f32: ALWAYS EXACT (lossless widening, zero error)                   │
// │ f32→f16: LOSSY (23-bit → 10-bit mantissa = 13 bits lost)               │
// │          Max RNE error: ±0.5 ULP of f16 result (≈0.05% relative)       │
// └─────────────────────────────────────────────────────────────────────────┘
//
// Hardware: F16C (VCVTPH2PS / VCVTPS2PH) available on Haswell+ (2013).
//           AVX2 path uses __m128i → __m256 (8 lanes per instruction).
//           AVX-512F path (16 lanes) lives in simd_avx512.rs.
//
// Tricks implemented:
//   1. Double-f16 (Error-Free Split) — ~20-bit effective precision in 2×u16
//   2. Kahan-compensated f16 accumulation — eliminates cumulative error
//   3. Exponent-aligned scaling — optimal mantissa utilization in known ranges
//
// All scalar paths use the IEEE 754 functions from simd_avx512.rs.
// AVX2 batch paths use F16C hardware (8 lanes) with scalar tail.
// ════════════════════════════════════════════════════════════════════════════

// Re-use the exact IEEE 754 scalar functions from simd_avx512
pub use crate::simd_avx512::{
    f16_to_f32_batch_ieee754, f16_to_f32_ieee754, f32_to_f16_batch_ieee754_rne, f32_to_f16_ieee754_rne,
};

// ── Trick 1: Double-f16 (Error-Free Split) ──────────────────────────────
//
// Problem: f32→f16 loses 13 mantissa bits (23→10).
// Solution: store value as TWO f16 values: hi (main) + lo (residual).
//
// Encode:
//   hi = rne(value)                     // best f16 approximation
//   residual = value - f16_to_f32(hi)   // exact error (computed in f32)
//   lo = rne(residual)                  // error captured as second f16
//
// Decode:
//   value ≈ f16_to_f32(hi) + f16_to_f32(lo)   // both conversions exact
//
// Effective precision: ~20 mantissa bits (10 + ~10 from residual).
// Storage: 4 bytes (same as f32) but split across two u16 values.
// Use case: codebook centroids where f16 is too imprecise but f32 wastes RAM.
//
// Error analysis:
//   hi captures the value with ≤0.5 ULP_f16 error
//   lo captures the residual with ≤0.5 ULP_f16(residual) error
//   Total error: ≤0.5 ULP_f16(residual) ≈ 2^{-21} × |value|
//   vs single f16: ≤0.5 ULP_f16 ≈ 2^{-11} × |value|
//   → ~1000× better precision for same 4 bytes

/// Encode f32 as Double-f16 pair (hi, lo) with ~20-bit effective precision.
///
/// Both `hi` and `lo` are standard IEEE 754 f16 values (stored as u16).
/// Decode: `f16_to_f32(hi) + f16_to_f32(lo)` (both additions are exact).
///
/// # Precision
/// - Single f16: 10 mantissa bits → 3.31 decimal digits
/// - Double-f16: ~20 mantissa bits → 6.02 decimal digits
/// - f32:         23 mantissa bits → 7.22 decimal digits
#[inline]
pub fn f16_double_encode(value: f32) -> (u16, u16) {
    let hi = f32_to_f16_ieee754_rne(value);
    let hi_f32 = f16_to_f32_ieee754(hi); // exact (lossless widening)
    let residual = value - hi_f32; // exact (f32 subtraction)
    let lo = f32_to_f16_ieee754_rne(residual);
    (hi, lo)
}

/// Decode Double-f16 pair back to f32. Both f16→f32 conversions are exact.
#[inline]
pub fn f16_double_decode(hi: u16, lo: u16) -> f32 {
    f16_to_f32_ieee754(hi) + f16_to_f32_ieee754(lo)
}

/// Batch encode: f32 slice → Double-f16 (separate hi/lo arrays).
///
/// AVX2 acceleration via F16C for the f32→f16 conversions.
pub fn f16_double_encode_batch(input: &[f32], output_hi: &mut [u16], output_lo: &mut [u16]) {
    let n = input.len().min(output_hi.len()).min(output_lo.len());

    // Step 1: encode hi values (AVX2 F16C batch)
    f32_to_f16_batch_ieee754_rne(input, &mut output_hi[..n]);

    // Step 2: compute residuals and encode lo values
    let mut residuals = vec![0.0f32; n];
    f16_to_f32_batch_ieee754(&output_hi[..n], &mut residuals);
    for i in 0..n {
        residuals[i] = input[i] - residuals[i];
    }
    f32_to_f16_batch_ieee754_rne(&residuals, &mut output_lo[..n]);
}

/// Batch decode: Double-f16 → f32. Uses AVX2 F16C + f32x8 addition.
pub fn f16_double_decode_batch(hi: &[u16], lo: &[u16], output: &mut [f32]) {
    let n = hi.len().min(lo.len()).min(output.len());

    f16_to_f32_batch_ieee754(&hi[..n], &mut output[..n]);

    let mut lo_f32 = vec![0.0f32; n];
    f16_to_f32_batch_ieee754(&lo[..n], &mut lo_f32);

    // AVX2-accelerated f32 addition (8 lanes per cycle)
    let chunks = n / F32_LANES;
    for c in 0..chunks {
        let base = c * F32_LANES;
        let out_v = f32x8::from_slice(&output[base..]);
        let lo_v = f32x8::from_slice(&lo_f32[base..]);
        (out_v + lo_v).copy_to_slice(&mut output[base..base + F32_LANES]);
    }
    for i in (chunks * F32_LANES)..n {
        output[i] += lo_f32[i];
    }
}

// ── Trick 2: Kahan-compensated f16 accumulation ─────────────────────────
//
// Problem: summing many f16 values in f32 accumulates rounding error.
//   Naive sum of 10K × 0.1: error ≈ 0.05
//   Kahan sum of 10K × 0.1: error ≈ 0.0 (bounded by 2ε, independent of N)
//
// Precision: O(ε) total error instead of O(N·ε).
// Cost: ~2 extra f32 additions per element (negligible vs f16→f32).

/// Kahan-compensated sum of f16 values. Returns f32 with near-zero cumulative error.
///
/// Each f16→f32 conversion is exact (lossless widening).
/// Kahan algorithm tracks rounding error of each f32 addition.
///
/// # Error bound
/// - Naive sum of N values: error ≤ N × ε (ε ≈ 1.19e-7)
/// - Kahan sum of N values: error ≤ 2ε (independent of N!)
pub fn f16_kahan_sum(input: &[u16]) -> f32 {
    let mut f32_buf = vec![0.0f32; input.len()];
    f16_to_f32_batch_ieee754(input, &mut f32_buf);

    let mut sum = 0.0f32;
    let mut compensation = 0.0f32;
    for &v in &f32_buf {
        let y = v - compensation;
        let t = sum + y;
        compensation = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Kahan-compensated dot product of two f16 vectors.
///
/// AVX2-accelerated: F16C for f16→f32, f32x8 multiply, Kahan accumulate.
pub fn f16_kahan_dot(a: &[u16], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut a_f32 = vec![0.0f32; n];
    let mut b_f32 = vec![0.0f32; n];
    f16_to_f32_batch_ieee754(&a[..n], &mut a_f32);
    f16_to_f32_batch_ieee754(&b[..n], &mut b_f32);

    let mut sum = 0.0f32;
    let mut compensation = 0.0f32;

    // AVX2: multiply 8-wide, reduce_sum, Kahan-accumulate partial sums
    let chunks = n / F32_LANES;
    for c in 0..chunks {
        let base = c * F32_LANES;
        let av = f32x8::from_slice(&a_f32[base..]);
        let bv = f32x8::from_slice(&b_f32[base..]);
        let prod_sum = (av * bv).reduce_sum();
        let y = prod_sum - compensation;
        let t = sum + y;
        compensation = (t - sum) - y;
        sum = t;
    }
    for i in (chunks * F32_LANES)..n {
        let prod = a_f32[i] * b_f32[i];
        let y = prod - compensation;
        let t = sum + y;
        compensation = (t - sum) - y;
        sum = t;
    }
    sum
}

// ── Trick 3: Exponent-aligned scaling ───────────────────────────────────
//
// Problem: f16 has 10 mantissa bits. Narrow-range values waste exponent bits.
//   Values in [0.001, 0.005]: only 3-4 mantissa bits significant → ~8 levels
//   After scale to [0.5, 2.0]: all 10 mantissa bits → ~1024 levels
//
// Precision improvement: up to ~128× for narrow-range data.
// Use case: codebook centroids, sensor readings, normalized weights.

/// Pre-computed scaling context for exponent-aligned f16 encoding.
///
/// Analyzes the input range, computes scale that maps |max| → 1.0,
/// then uses that scale for all encode/decode operations.
///
/// # NOT a SIMD type
///
/// This is a *scaling utility* — it normalizes value ranges before
/// f32 → f16 conversion so the dynamic range maps cleanly into f16's
/// `[-65504, 65504]` window. The SIMD f16 wrapper is `simd_half::F16x16`
/// (also a scalar polyfill on stable — see TD-SIMD-8 in
/// `.claude/knowledge/simd-dispatch-architecture.md`). Earlier versions
/// of the architecture doc's parity matrix mistakenly listed
/// `F16Scaler` in the `F16x16` row's AVX2 column; the two are
/// unrelated.
#[derive(Debug, Clone, Copy)]
pub struct F16Scaler {
    /// Multiply by this before f32→f16 (shifts into sweet spot)
    pub scale: f32,
    /// Multiply by this after f16→f32 (restores original range)
    pub inv_scale: f32,
}

impl F16Scaler {
    /// Create from known value range [min_val, max_val].
    pub fn from_range(min_val: f32, max_val: f32) -> Self {
        assert!(min_val < max_val, "min must be less than max");
        let abs_max = min_val.abs().max(max_val.abs());
        if abs_max < f32::EPSILON {
            return Self {
                scale: 1.0,
                inv_scale: 1.0,
            };
        }
        let scale = 1.0 / abs_max;
        Self {
            scale,
            inv_scale: abs_max,
        }
    }

    /// Create by scanning data for min/max.
    pub fn from_data(data: &[f32]) -> Self {
        if data.is_empty() {
            return Self {
                scale: 1.0,
                inv_scale: 1.0,
            };
        }
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &v in data {
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
        }
        Self::from_range(min, max)
    }

    #[inline]
    pub fn encode(&self, value: f32) -> u16 {
        f32_to_f16_ieee754_rne(value * self.scale)
    }

    #[inline]
    pub fn decode(&self, bits: u16) -> f32 {
        f16_to_f32_ieee754(bits) * self.inv_scale
    }

    /// Batch encode with AVX2: f32x8 scale multiply → F16C convert.
    pub fn encode_batch(&self, input: &[f32], output: &mut [u16]) {
        let n = input.len().min(output.len());
        let mut scaled = vec![0.0f32; n];
        let scale_v = f32x8::splat(self.scale);
        let chunks = n / F32_LANES;
        for c in 0..chunks {
            let base = c * F32_LANES;
            let v = f32x8::from_slice(&input[base..]);
            (v * scale_v).copy_to_slice(&mut scaled[base..base + F32_LANES]);
        }
        for i in (chunks * F32_LANES)..n {
            scaled[i] = input[i] * self.scale;
        }
        f32_to_f16_batch_ieee754_rne(&scaled, &mut output[..n]);
    }

    /// Batch decode with AVX2: F16C convert → f32x8 inv_scale multiply.
    pub fn decode_batch(&self, input: &[u16], output: &mut [f32]) {
        let n = input.len().min(output.len());
        f16_to_f32_batch_ieee754(&input[..n], &mut output[..n]);
        let inv_v = f32x8::splat(self.inv_scale);
        let chunks = n / F32_LANES;
        for c in 0..chunks {
            let base = c * F32_LANES;
            let v = f32x8::from_slice(&output[base..]);
            (v * inv_v).copy_to_slice(&mut output[base..base + F32_LANES]);
        }
        for i in (chunks * F32_LANES)..n {
            output[i] *= self.inv_scale;
        }
    }
}

// Off the x86-64-v2 arm: these call AVX2 intrinsics directly, and a v2 build
// (SSE4.2, no AVX) routes `crate::simd` to the scalar realization instead.
#[cfg(all(test, target_feature = "avx"))]
mod f16_precision_tests {
    use super::*;

    #[test]
    fn double_f16_better_than_single() {
        let value = std::f32::consts::PI;
        let single = f32_to_f16_ieee754_rne(value);
        let single_err = (value - f16_to_f32_ieee754(single)).abs();

        let (hi, lo) = f16_double_encode(value);
        let double_err = (value - f16_double_decode(hi, lo)).abs();

        assert!(
            double_err < single_err,
            "double should be better: single={:.8} double={:.8}",
            single_err,
            double_err
        );
        assert!(
            double_err < single_err / 100.0,
            "double should be >100× better: ratio={:.0}",
            single_err / double_err
        );
    }

    #[test]
    fn double_f16_batch_roundtrip() {
        let input: Vec<f32> = (0..100).map(|i| (i as f32 - 50.0) * 0.037).collect();
        let mut hi = vec![0u16; 100];
        let mut lo = vec![0u16; 100];
        f16_double_encode_batch(&input, &mut hi, &mut lo);

        let mut decoded = vec![0.0f32; 100];
        f16_double_decode_batch(&hi, &lo, &mut decoded);

        for i in 0..100 {
            let err = (input[i] - decoded[i]).abs();
            let tol = input[i].abs() * 1e-4 + 1e-7;
            assert!(err < tol, "at {}: {} → {} err={}", i, input[i], decoded[i], err);
        }
    }

    #[test]
    fn kahan_sum_consistent() {
        let val_f16 = f32_to_f16_ieee754_rne(0.1);
        let input = vec![val_f16; 10_000];
        let kahan = f16_kahan_sum(&input);
        let expected = 10_000.0 * f16_to_f32_ieee754(val_f16);
        let err = (kahan - expected).abs();
        assert!(err < 0.01, "kahan error too large: {} (expected {})", err, expected);
    }

    #[test]
    fn kahan_dot_vs_f64_reference() {
        let a: Vec<u16> = (0..64)
            .map(|i| f32_to_f16_ieee754_rne(i as f32 * 0.1))
            .collect();
        let b: Vec<u16> = (0..64)
            .map(|i| f32_to_f16_ieee754_rne(1.0 - i as f32 * 0.01))
            .collect();
        let dot = f16_kahan_dot(&a, &b);
        let mut ref_sum = 0.0f64;
        for i in 0..64 {
            ref_sum += f16_to_f32_ieee754(a[i]) as f64 * f16_to_f32_ieee754(b[i]) as f64;
        }
        assert!((dot as f64 - ref_sum).abs() < 0.01, "got={} expected={}", dot, ref_sum);
    }

    #[test]
    fn scaler_improves_small_values() {
        let data: Vec<f32> = (0..100).map(|i| 0.001 + (i as f32) * 0.00004).collect();

        let no_scale: Vec<u16> = data.iter().map(|&v| f32_to_f16_ieee754_rne(v)).collect();
        let no_scale_err: f64 = data
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f64 - f16_to_f32_ieee754(no_scale[i]) as f64).powi(2))
            .sum();

        let scaler = F16Scaler::from_data(&data);
        let mut scaled = vec![0u16; 100];
        scaler.encode_batch(&data, &mut scaled);
        let mut back = vec![0.0f32; 100];
        scaler.decode_batch(&scaled, &mut back);
        let scaled_err: f64 = data
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f64 - back[i] as f64).powi(2))
            .sum();

        assert!(
            scaled_err < no_scale_err,
            "scaling should help: unscaled={:.2e} scaled={:.2e}",
            no_scale_err,
            scaled_err
        );
    }

    #[test]
    fn scaler_roundtrip_batch() {
        let data: Vec<f32> = (0..50).map(|i| (i as f32 - 25.0) * 0.004).collect();
        let scaler = F16Scaler::from_data(&data);
        let mut enc = vec![0u16; 50];
        scaler.encode_batch(&data, &mut enc);
        let mut dec = vec![0.0f32; 50];
        scaler.decode_batch(&enc, &mut dec);
        for i in 0..50 {
            let err = (data[i] - dec[i]).abs();
            assert!(err < data[i].abs() * 0.01 + 1e-6, "at {}: {} → {} err={}", i, data[i], dec[i], err);
        }
    }
}

// ── W1a-#9: U64x8 / U32x16 :: andnot + ternlog (portable backend) ───────────
//
// Masked projection, never traversal. The geometry is fixed and identical on
// every architecture, so these are whole-register operations composed from the
// `BitAnd` / `BitOr` / `Not` this type already carries — there is no lane
// index anywhere below. LLVM lowers the same source to `vpand`/`vpandn` on
// ymm (v3), `vandq_u64`/`vbicq_u64` on NEON, and `v128_and`/`v128_andnot` on
// wasm; the `repr(align(64))` backing is what earns the aligned moves.
//
// `IMM` is a const generic, so each `if IMM & bit` folds at compile time and
// only the minterms the truth table names survive. `AND3` (0x80) reduces to
// two ANDs of the whole register.

impl U64x8 {
    /// Set difference: `self & !other`.
    ///
    /// **Argument order differs from the raw Intel intrinsic.**
    /// `_mm*_andnot_si*(a, b)` computes `!a & b`; this computes
    /// `self & !other` — "self minus other". Every backend, same direction.
    ///
    /// Total function: no saturation, no overflow, no UB. `x.andnot(x)` is
    /// zero; `x.andnot(U64x8::splat(0))` is `x`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::U64x8;
    /// let a = U64x8::splat(0b1100);
    /// let b = U64x8::splat(0b1010);
    /// assert_eq!(a.andnot(b).to_array()[0], 0b0100); // a & !b
    /// ```
    #[inline(always)]
    pub fn andnot(self, other: Self) -> Self {
        self & !other
    }

    /// Any 3-input boolean function of `self`, `b` and `c`, selected by the
    /// const truth-table immediate `IMM`.
    ///
    /// Per bit position: `index = (self << 2) | (b << 1) | c`, result bit =
    /// `(IMM >> index) & 1` — Intel's VPTERNLOG convention, matched exactly by
    /// every backend. `IMM` is `i32` to mirror the intrinsic's signature; only
    /// `0..=255` is legal, enforced at compile time on the AVX-512 backend by
    /// the intrinsic's own static assert. Within that domain: total function,
    /// no lane interaction.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::{ternlog, U64x8};
    /// let (a, b, c) = (U64x8::splat(0b1100), U64x8::splat(0b1010), U64x8::splat(0b1001));
    /// let maj = a.ternlog::<{ ternlog::MAJ3 }>(b, c); // two-of-three majority
    /// assert_eq!(maj.to_array()[0], 0b1000);
    /// ```
    #[inline(always)]
    pub fn ternlog<const IMM: i32>(self, b: Self, c: Self) -> Self {
        const { assert!(IMM >= 0 && IMM <= 255, "ternlog IMM is an 8-bit truth table") }
        // GENERATED lowering (tools/gen_ternlog_bodies.py): Shannon-expand on `c`
        // into two 2-input tables; <= 8 ops for any table in this vocabulary
        // (and-not is `x & !y`, two ops), folded at compile time.
        let t0: u8 = ((IMM & 1) | ((IMM >> 1) & 2) | ((IMM >> 2) & 4) | ((IMM >> 3) & 8)) as u8;
        let t1: u8 = (((IMM >> 1) & 1) | ((IMM >> 2) & 2) | ((IMM >> 3) & 4) | ((IMM >> 4) & 8)) as u8;
        if t0 == t1 {
            ternlog_two_input_u64x8(t0, self, b)
        } else if t0 == 0 {
            c & ternlog_two_input_u64x8(t1, self, b)
        } else if t1 == 0 {
            ternlog_two_input_u64x8(t0, self, b) & !c
        } else if t1 == (t0 ^ 0xF) {
            c ^ ternlog_two_input_u64x8(t0, self, b)
        } else if t0 == 0xF {
            !c | ternlog_two_input_u64x8(t1, self, b)
        } else if t1 == 0xF {
            c | ternlog_two_input_u64x8(t0, self, b)
        } else {
            (ternlog_two_input_u64x8(t0, self, b) & !c) | (ternlog_two_input_u64x8(t1, self, b) & c)
        }
    }
}

impl U32x16 {
    /// Set difference: `self & !other`. See [`U64x8::andnot`].
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::U32x16;
    /// let a = U32x16::splat(0b1100);
    /// let b = U32x16::splat(0b1010);
    /// assert_eq!(a.andnot(b).to_array()[0], 0b0100); // a & !b
    /// ```
    #[inline(always)]
    pub fn andnot(self, other: Self) -> Self {
        self & !other
    }

    /// Any 3-input boolean function, 32-bit lanes. See [`U64x8::ternlog`].
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::{ternlog, U32x16};
    /// let (a, b, c) = (U32x16::splat(0b1100), U32x16::splat(0b1010), U32x16::splat(0b1001));
    /// let maj = a.ternlog::<{ ternlog::MAJ3 }>(b, c); // two-of-three majority
    /// assert_eq!(maj.to_array()[0], 0b1000);
    /// ```
    #[inline(always)]
    pub fn ternlog<const IMM: i32>(self, b: Self, c: Self) -> Self {
        const { assert!(IMM >= 0 && IMM <= 255, "ternlog IMM is an 8-bit truth table") }
        // GENERATED lowering (tools/gen_ternlog_bodies.py): Shannon-expand on `c`
        // into two 2-input tables; <= 8 ops for any table in this vocabulary
        // (and-not is `x & !y`, two ops), folded at compile time.
        let t0: u8 = ((IMM & 1) | ((IMM >> 1) & 2) | ((IMM >> 2) & 4) | ((IMM >> 3) & 8)) as u8;
        let t1: u8 = (((IMM >> 1) & 1) | ((IMM >> 2) & 2) | ((IMM >> 3) & 4) | ((IMM >> 4) & 8)) as u8;
        if t0 == t1 {
            ternlog_two_input_u32x16(t0, self, b)
        } else if t0 == 0 {
            c & ternlog_two_input_u32x16(t1, self, b)
        } else if t1 == 0 {
            ternlog_two_input_u32x16(t0, self, b) & !c
        } else if t1 == (t0 ^ 0xF) {
            c ^ ternlog_two_input_u32x16(t0, self, b)
        } else if t0 == 0xF {
            !c | ternlog_two_input_u32x16(t1, self, b)
        } else if t1 == 0xF {
            c | ternlog_two_input_u32x16(t0, self, b)
        } else {
            (ternlog_two_input_u32x16(t0, self, b) & !c) | (ternlog_two_input_u32x16(t1, self, b) & c)
        }
    }
}

// GEN-TERNLOG-BEGIN (tools/gen_ternlog_bodies.py — regenerate, do not hand-edit)
/// GENERATED by `tools/gen_ternlog_bodies.py` — a 2-input Boolean function
/// by its 4-bit table (bit `k` = value at index `(a << 1) | b`), at most
/// two operations. `#[inline]` (not `always`): the 256-table test would
/// otherwise carry every arm's temporaries in one debug frame.
#[inline]
fn ternlog_two_input_u64x8(t: u8, a: U64x8, b: U64x8) -> U64x8 {
    match t & 0xF {
        0x0 => U64x8::splat(0),
        0x1 => !(a | b),
        0x2 => !a & b,
        0x3 => !a,
        0x4 => a & !b,
        0x5 => !b,
        0x6 => a ^ b,
        0x7 => !(a & b),
        0x8 => a & b,
        0x9 => !(a ^ b),
        0xa => b,
        0xb => !a | b,
        0xc => a,
        0xd => a | !b,
        0xe => a | b,
        _ => U64x8::splat(!0),
    }
}

/// GENERATED by `tools/gen_ternlog_bodies.py` — a 2-input Boolean function
/// by its 4-bit table (bit `k` = value at index `(a << 1) | b`), at most
/// two operations. `#[inline]` (not `always`): the 256-table test would
/// otherwise carry every arm's temporaries in one debug frame.
#[inline]
fn ternlog_two_input_u32x16(t: u8, a: U32x16, b: U32x16) -> U32x16 {
    match t & 0xF {
        0x0 => U32x16::splat(0),
        0x1 => !(a | b),
        0x2 => !a & b,
        0x3 => !a,
        0x4 => a & !b,
        0x5 => !b,
        0x6 => a ^ b,
        0x7 => !(a & b),
        0x8 => a & b,
        0x9 => !(a ^ b),
        0xa => b,
        0xb => !a | b,
        0xc => a,
        0xd => a | !b,
        0xe => a | b,
        _ => U32x16::splat(!0),
    }
}
// GEN-TERNLOG-END
