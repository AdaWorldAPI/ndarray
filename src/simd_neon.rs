//! AArch64 NEON SIMD — tiered implementations for Pi Zero 2W / Pi 3 / Pi 4 / Pi 5.
//!
//! Same trick as simd_amx.rs: inline asm on stable Rust 1.94, no nightly needed.
//! Detection via `is_aarch64_feature_detected!()` (stable since 1.61).
//!
//! # Tiers (runtime-detected, LazyLock frozen)
//!
//! | Tier | CPU | Features | Key win |
//! |------|-----|----------|---------|
//! | Baseline | A53 (Pi Zero 2W, Pi 3) | NEON 128-bit | vcntq_u8 popcount |
//! | Fast | A72 (Pi 4) | NEON + crypto | 2× pipeline, AES-NI |
//! | DotProd | A76 (Pi 5) | NEON + dotprod + fp16 | vdotq, FCVTL f16↔f32 |
//!
//! # f16 Trick (like AMX .byte trick)
//!
//! `f16` type is nightly-only in Rust. But NEON fp16 instructions work on stable
//! via inline asm with `u16` as carrier type:
//!   - Detection: `crate::simd_caps::simd_caps().fp16` — stable
//!   - Execution: `asm!("fcvtl v0.4s, v0.4h")` — stable inline asm
//!   - Type: `u16` (not `f16`) — stable
//!
//! Same pattern as simd_amx.rs (AMX via .byte encoding) and simd_avx512.rs
//! (BF16 via u16 + bit shift fallback).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

// ═══════════════════════════════════════════════════════════════════════════
// Tier 1: NEON Baseline (ALL aarch64 — Pi Zero 2W, Pi 3, Pi 4, Pi 5)
// ═══════════════════════════════════════════════════════════════════════════

/// 4×f32 dot product via NEON FMA (vfmaq_f32).
/// Available on ALL aarch64 CPUs. This is the bread-and-butter kernel.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn dot_f32x4_neon(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let va = vld1q_f32(a.as_ptr());
    let vb = vld1q_f32(b.as_ptr());
    let prod = vmulq_f32(va, vb);
    // Horizontal sum: pairwise add twice
    let sum2 = vpaddq_f32(prod, prod); // [a+b, c+d, a+b, c+d]
    vgetq_lane_f32(vpaddq_f32(sum2, sum2), 0)
}

/// 4×f32 FMA accumulate: acc += a * b (vfmaq_f32).
/// The core of every codebook gather loop.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn fma_f32x4_neon(acc: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
    vfmaq_f32(acc, a, b)
}

/// Horizontal sum of float32x4_t → f32.
/// Uses vpaddq (pairwise add) — works on ALL aarch64 (no vaddvq needed).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn hsum_f32x4(v: float32x4_t) -> f32 {
    let pair = vpaddq_f32(v, v);
    vgetq_lane_f32(vpaddq_f32(pair, pair), 0)
}

/// Byte-level popcount via vcntq_u8 — NEON has this natively!
/// 16 bytes → 16 popcounts in one instruction. Faster than any x86 without VPOPCNTDQ.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn popcount_u8x16(data: uint8x16_t) -> uint8x16_t {
    vcntq_u8(data)
}

/// Hamming distance of two 16-byte chunks.
/// XOR + popcount + horizontal sum. The core of Fingerprint<256> distance.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn hamming_u8x16(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    let va = vld1q_u8(a.as_ptr());
    let vb = vld1q_u8(b.as_ptr());
    let xored = veorq_u8(va, vb);
    let counts = vcntq_u8(xored);
    // Widen and sum: u8→u16→u32→u64→scalar
    let sum16 = vpaddlq_u8(counts); // 8×u16
    let sum32 = vpaddlq_u16(sum16); // 4×u32
    let sum64 = vpaddlq_u32(sum32); // 2×u64
    vgetq_lane_u64(sum64, 0) as u32 + vgetq_lane_u64(sum64, 1) as u32
}

/// Base17 L1 distance: |a\[i\] - b\[i\]| summed over 17 i16 elements.
/// Processes 8 elements per NEON instruction (int16x8_t), tail scalar.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn base17_l1_neon(a: &[i16; 17], b: &[i16; 17]) -> i32 {
    // First 8 elements
    let va0 = vld1q_s16(a.as_ptr());
    let vb0 = vld1q_s16(b.as_ptr());
    let diff0 = vabdq_s16(va0, vb0); // absolute difference per lane
    let sum0 = vpaddlq_s16(diff0); // widen to i32, pairwise add → 4×i32

    // Next 8 elements
    let va1 = vld1q_s16(a[8..].as_ptr());
    let vb1 = vld1q_s16(b[8..].as_ptr());
    let diff1 = vabdq_s16(va1, vb1);
    let sum1 = vpaddlq_s16(diff1);

    // Combine
    let total = vaddq_s32(sum0, sum1);
    let pair = vpaddq_s32(total, total);
    let result = vgetq_lane_s32(vpaddq_s32(pair, pair), 0);

    // Tail: element 16
    result + (a[16] as i32 - b[16] as i32).unsigned_abs() as i32
}

/// Codebook gather: accumulate N centroids (each 4-wide) into one vector.
/// This is O(N) with NEON FMA — the core of ada-brain inference.
#[cfg(target_arch = "aarch64")]
pub unsafe fn codebook_gather_f32x4_neon(
    centroids: &[f32],  // flat array: N_centroids × dim, row-major
    indices: &[u8],     // which centroids to gather
    dim: usize,         // must be multiple of 4
    output: &mut [f32], // dim elements, accumulated
) {
    debug_assert!(dim % 4 == 0);
    debug_assert!(output.len() >= dim);

    // Zero accumulator
    let chunks = dim / 4;
    for c in 0..chunks {
        let mut acc = vdupq_n_f32(0.0);
        for &idx in indices {
            let offset = idx as usize * dim + c * 4;
            let centroid = vld1q_f32(centroids[offset..].as_ptr());
            acc = vaddq_f32(acc, centroid);
        }
        vst1q_f32(output[c * 4..].as_mut_ptr(), acc);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tier 2: A72 Fast (Pi 4) — same instructions, but notes on dual-pipeline
// ═══════════════════════════════════════════════════════════════════════════

// A72 has 2 NEON pipelines vs A53's 1. Same instructions, double throughput.
// Optimization: unroll loops 2× to saturate both pipelines.

/// Codebook gather with 2× unroll for A72 dual-pipeline saturation.
/// Processes 2 index lookups per iteration to keep both NEON pipes fed.
#[cfg(target_arch = "aarch64")]
pub unsafe fn codebook_gather_f32x4_a72(centroids: &[f32], indices: &[u8], dim: usize, output: &mut [f32]) {
    debug_assert!(dim % 4 == 0);
    debug_assert!(output.len() >= dim);

    let chunks = dim / 4;
    let pairs = indices.len() / 2;
    let remainder = indices.len() % 2;

    for c in 0..chunks {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);

        // Process pairs — 2 loads per iteration saturates A72 dual NEON pipes
        for p in 0..pairs {
            let idx0 = indices[p * 2] as usize;
            let idx1 = indices[p * 2 + 1] as usize;
            let c0 = vld1q_f32(centroids[idx0 * dim + c * 4..].as_ptr());
            let c1 = vld1q_f32(centroids[idx1 * dim + c * 4..].as_ptr());
            acc0 = vaddq_f32(acc0, c0);
            acc1 = vaddq_f32(acc1, c1);
        }

        let mut acc = vaddq_f32(acc0, acc1);

        // Handle odd remainder
        if remainder == 1 {
            let idx = indices[pairs * 2] as usize;
            let cv = vld1q_f32(centroids[idx * dim + c * 4..].as_ptr());
            acc = vaddq_f32(acc, cv);
        }

        vst1q_f32(output[c * 4..].as_mut_ptr(), acc);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tier 3: A76 DotProd + FP16 (Pi 5, Orange Pi 5)
// ═══════════════════════════════════════════════════════════════════════════

/// int8 dot product of two 16-lane chunks → i32.
///
/// Stable-Rust widening path: `vmull_s8` (8×(i8·i8)→i16 per half) then
/// `vpaddlq_s16` (pairwise widen i16→i32) and a horizontal `vaddvq_s32`.
/// Bit-identical result to the ARMv8.2 `SDOT` instruction, but compiles on
/// stable (the `vdotq_s32` intrinsic is nightly-only, issue #117224) and runs
/// on **all** aarch64 — no `dotprod` feature required. Max |product| = 16384,
/// pairwise sums stay well inside i32, so no overflow for any i8 input.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn dot_i8x16_neon(a: &[i8; 16], b: &[i8; 16]) -> i32 {
    let va = vld1q_s8(a.as_ptr());
    let vb = vld1q_s8(b.as_ptr());
    // 8×i16 products for the low and high halves.
    let plo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
    let phi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
    // Widen i16→i32 (pairwise) so the accumulation never overflows, then reduce.
    vaddvq_s32(vaddq_s32(vpaddlq_s16(plo), vpaddlq_s16(phi)))
}

/// Quantized codebook gather: element-wise widen-accumulate the selected i8
/// centroids into an i32 output of length `dim` (`dim` a multiple of 16).
///
/// The i32 counterpart of [`codebook_gather_f32x4_neon`]: for each output lane
/// `k`, `output_i32[k] = Σ_idx centroids_i8[idx*dim + k]`, widened i8→i32 via
/// `vmovl_s8` + `vaddw_s16`. Stable on all aarch64 (no `dotprod` intrinsic).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn codebook_gather_i8_dotprod(
    centroids_i8: &[i8], // quantized centroids: N × dim (i8)
    indices: &[u8],
    dim: usize,             // must be multiple of 16
    output_i32: &mut [i32], // accumulated i32 (dequantize later)
) {
    debug_assert!(dim % 16 == 0);
    debug_assert!(output_i32.len() >= dim);
    let chunks = dim / 16;

    for c in 0..chunks {
        // Four i32x4 accumulators cover the 16 i8 lanes of this chunk.
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);

        for &idx in indices {
            let base = idx as usize * dim + c * 16;
            let v = vld1q_s8(centroids_i8[base..].as_ptr()); // 16 i8
            let lo = vmovl_s8(vget_low_s8(v)); // lanes 0..8  → i16
            let hi = vmovl_s8(vget_high_s8(v)); // lanes 8..16 → i16
            acc0 = vaddw_s16(acc0, vget_low_s16(lo));
            acc1 = vaddw_s16(acc1, vget_high_s16(lo));
            acc2 = vaddw_s16(acc2, vget_low_s16(hi));
            acc3 = vaddw_s16(acc3, vget_high_s16(hi));
        }

        vst1q_s32(output_i32[c * 16..].as_mut_ptr(), acc0);
        vst1q_s32(output_i32[c * 16 + 4..].as_mut_ptr(), acc1);
        vst1q_s32(output_i32[c * 16 + 8..].as_mut_ptr(), acc2);
        vst1q_s32(output_i32[c * 16 + 12..].as_mut_ptr(), acc3);
    }
}

// ── FP16 via inline ASM (stable Rust 1.94, same trick as simd_amx.rs) ────
//
// The f16 TYPE is nightly-only. But the INSTRUCTIONS are stable via asm!().
// We use u16 as carrier and emit FCVTL/FCVTN directly.

/// Convert 4× f16 (as u16) → 4× f32 via NEON FCVTL.
/// ONE instruction, ONE cycle. Requires ARMv8.2+ fp16 (Pi 5).
///
/// Equivalent to: `vcvt_f32_f16(vreinterpret_f16_u16(input))`
/// but works on stable Rust without the f16 type.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn f16x4_to_f32x4(input: &[u16; 4]) -> [f32; 4] {
    let mut output = [0.0f32; 4];
    core::arch::asm!(
        "ldr d0, [{src}]",         // load 4× u16 (64 bits) into v0.4h
        "fcvtl v0.4s, v0.4h",     // convert 4× f16 → 4× f32
        "str q0, [{dst}]",         // store 4× f32 (128 bits)
        src = in(reg) input.as_ptr(),
        dst = in(reg) output.as_mut_ptr(),
        out("v0") _,
        options(nostack),
    );
    output
}

/// Convert 8× f16 (as u16) → 8× f32 via two FCVTL instructions.
/// Pi 5 (A76) can dual-issue these.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn f16x8_to_f32x8(input: &[u16; 8]) -> [f32; 8] {
    let mut output = [0.0f32; 8];
    core::arch::asm!(
        "ldr q0, [{src}]",         // load 8× u16 (128 bits) into v0.8h
        "fcvtl v1.4s, v0.4h",     // lower 4× f16 → 4× f32
        "fcvtl2 v2.4s, v0.8h",    // upper 4× f16 → 4× f32
        "stp q1, q2, [{dst}]",    // store 8× f32 (256 bits)
        src = in(reg) input.as_ptr(),
        dst = in(reg) output.as_mut_ptr(),
        out("v0") _,
        out("v1") _,
        out("v2") _,
        options(nostack),
    );
    output
}

/// Convert 4× f32 → 4× f16 (as u16) via NEON FCVTN.
/// ONE instruction. Lossy (f32 mantissa truncated to f16 precision).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn f32x4_to_f16x4(input: &[f32; 4]) -> [u16; 4] {
    let mut output = [0u16; 4];
    core::arch::asm!(
        "ldr q0, [{src}]",         // load 4× f32 (128 bits) into v0.4s
        "fcvtn v0.4h, v0.4s",     // convert 4× f32 → 4× f16
        "str d0, [{dst}]",         // store 4× u16 (64 bits)
        src = in(reg) input.as_ptr(),
        dst = in(reg) output.as_mut_ptr(),
        out("v0") _,
        options(nostack),
    );
    output
}

/// Convert 8× f32 → 8× f16 (as u16) via FCVTN + FCVTN2.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn f32x8_to_f16x8(input: &[f32; 8]) -> [u16; 8] {
    let mut output = [0u16; 8];
    core::arch::asm!(
        "ldp q0, q1, [{src}]",     // load 8× f32 (256 bits)
        "fcvtn v2.4h, v0.4s",      // lower 4× f32 → lower 4× f16
        "fcvtn2 v2.8h, v1.4s",     // upper 4× f32 → upper 4× f16
        "str q2, [{dst}]",          // store 8× u16 (128 bits)
        src = in(reg) input.as_ptr(),
        dst = in(reg) output.as_mut_ptr(),
        out("v0") _,
        out("v1") _,
        out("v2") _,
        options(nostack),
    );
    output
}

/// Scalar f16→f32 fallback (bit shift, like BF16 but with proper exponent).
/// Works on ALL platforms. Used when fp16 feature not detected.
#[inline(always)]
pub fn f16_to_f32_scalar(bits: u16) -> f32 {
    // IEEE 754 half-precision: 1 sign + 5 exp + 10 mantissa
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    if exp == 0 {
        // Subnormal or zero
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            // Subnormal: denormalize to f32
            let mut m = mant;
            let mut e: i32 = 1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            let f32_exp = (127 - 15 + e) as u32;
            f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13))
        }
    } else if exp == 31 {
        // Inf or NaN
        let f32_mant = mant << 13;
        f32::from_bits((sign << 31) | (0xFF << 23) | f32_mant)
    } else {
        // Normal: rebias exponent (15 → 127)
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    }
}

/// Scalar f32→f16 (truncation, like BF16 scalar path).
#[inline(always)]
pub fn f32_to_f16_scalar(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 31) & 1;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;

    if exp == 0xFF {
        // Inf/NaN
        let h_mant = if mant != 0 { (mant >> 13) | 1 } else { 0 };
        return ((sign << 15) | (0x1F << 10) | h_mant) as u16;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow → Inf
        ((sign << 15) | (0x1F << 10)) as u16
    } else if unbiased < -14 {
        // Underflow → zero (no subnormal handling for speed)
        (sign << 15) as u16
    } else {
        let h_exp = (unbiased + 15) as u32;
        let h_mant = mant >> 13;
        ((sign << 15) | (h_exp << 10) | h_mant) as u16
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Batch conversion with runtime tier detection
// ═══════════════════════════════════════════════════════════════════════════

/// Batch f16→f32: runtime detects fp16 feature, falls back to scalar.
/// On Pi 5: FCVTL path (1 instruction per 4 elements).
/// On Pi 3/4: scalar bit-shift (still fast, ~2ns per element).
pub fn f16_to_f32_batch(input: &[u16], output: &mut [f32]) {
    let n = input.len().min(output.len());

    #[cfg(target_arch = "aarch64")]
    {
        if crate::simd_caps::simd_caps().fp16 {
            // Pi 5 path: FCVTL (4× f16 → 4× f32 per instruction)
            let chunks = n / 4;
            for c in 0..chunks {
                let src: &[u16; 4] = input[c * 4..c * 4 + 4].try_into().unwrap();
                let dst = unsafe { f16x4_to_f32x4(src) };
                output[c * 4..c * 4 + 4].copy_from_slice(&dst);
            }
            // Scalar tail
            for i in (chunks * 4)..n {
                output[i] = f16_to_f32_scalar(input[i]);
            }
            return;
        }
    }

    // Fallback: scalar (Pi 3/4, x86, wasm, etc.)
    for i in 0..n {
        output[i] = f16_to_f32_scalar(input[i]);
    }
}

/// Batch f32→f16: runtime detects fp16 feature, falls back to scalar.
pub fn f32_to_f16_batch(input: &[f32], output: &mut [u16]) {
    let n = input.len().min(output.len());

    #[cfg(target_arch = "aarch64")]
    {
        if crate::simd_caps::simd_caps().fp16 {
            let chunks = n / 4;
            for c in 0..chunks {
                let src: &[f32; 4] = input[c * 4..c * 4 + 4].try_into().unwrap();
                let dst = unsafe { f32x4_to_f16x4(src) };
                output[c * 4..c * 4 + 4].copy_from_slice(&dst);
            }
            for i in (chunks * 4)..n {
                output[i] = f32_to_f16_scalar(input[i]);
            }
            return;
        }
    }

    for i in 0..n {
        output[i] = f32_to_f16_scalar(input[i]);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// NEON-backed F32x16 / F64x8 — paired loads, NOT scalar fallback
// ═══════════════════════════════════════════════════════════════════════════
//
// Burn parity item 9 (verified 2026-04-30, agent A7): on aarch64, `F32x16`
// previously dispatched to `simd::scalar` mod (element-wise [f32;16] loop).
// This module provides a real NEON implementation backed by 4× `float32x4_t`
// for `F32x16` and 4× `float64x2_t` for `F64x8`. Hot-path ops (add, sub, mul,
// div, mul_add via `vfmaq_f32`/`vfmaq_f64`, splat, vld1q_*, vst1q_*) compile
// to a single NEON instruction per pair. `simd.rs` re-exports these for
// `target_arch = "aarch64"` ahead of the scalar fallback module.
//
// API matches `simd_avx2::F32x16` (the "dual-tuple" pattern). Methods that
// don't have a direct NEON counterpart (comparisons, reduce_min/max,
// to_bits/from_bits, cast_i32) round-trip through `to_array` — same shape
// as the AVX2 polyfill, so consumer code on aarch64 gets the same
// correctness with vectorized arithmetic kernels.

#[cfg(target_arch = "aarch64")]
pub mod aarch64_simd {
    use super::*;
    use core::fmt;
    use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

    // Three integer types are NATIVE here, defined at the top of this file
    // as `[U32x4; 4]` / `[I32x4; 4]` / `[U64x2; 4]` register fan-outs
    // (mirroring `simd_wasm::wasm32_simd`): `U32x16` carries the ARX
    // vocabulary (Add/BitXor/rotate_left) the ChaCha20 lane needs, and
    // `U64x8` / `I32x16` carry the mask family (bulk algebra + ternlog, the
    // signed-compare→bitmask family) since the 2026-09-13 five-flavour audit
    // — before it, both resolved to the scalar backend on aarch64. The long
    // tail of integer lanes (I8x64, U16x32, …) still comes from the scalar
    // fallback in simd.rs; none of it is on the f32 BLAS-1 / VML path this
    // module accelerates.
    pub use super::{I32x16, U32x16, U64x8};

    /// 16×f32 backed by 4× NEON `float32x4_t` registers (paired loads).
    #[derive(Copy, Clone)]
    #[repr(align(64))]
    pub struct F32x16(pub [float32x4_t; 4]);

    impl F32x16 {
        pub const LANES: usize = 16;

        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            unsafe {
                let s = vdupq_n_f32(v);
                Self([s, s, s, s])
            }
        }

        #[inline(always)]
        pub fn from_slice(s: &[f32]) -> Self {
            assert!(s.len() >= 16);
            unsafe {
                let p = s.as_ptr();
                Self([vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))])
            }
        }

        #[inline(always)]
        pub fn from_array(a: [f32; 16]) -> Self {
            Self::from_slice(&a)
        }

        #[inline(always)]
        pub fn to_array(self) -> [f32; 16] {
            let mut out = [0.0f32; 16];
            self.copy_to_slice(&mut out);
            out
        }

        #[inline(always)]
        pub fn copy_to_slice(self, s: &mut [f32]) {
            assert!(s.len() >= 16);
            unsafe {
                let p = s.as_mut_ptr();
                vst1q_f32(p, self.0[0]);
                vst1q_f32(p.add(4), self.0[1]);
                vst1q_f32(p.add(8), self.0[2]);
                vst1q_f32(p.add(12), self.0[3]);
            }
        }

        #[inline(always)]
        pub fn reduce_sum(self) -> f32 {
            unsafe {
                let s01 = vaddq_f32(self.0[0], self.0[1]);
                let s23 = vaddq_f32(self.0[2], self.0[3]);
                vaddvq_f32(vaddq_f32(s01, s23))
            }
        }

        #[inline(always)]
        pub fn reduce_min(self) -> f32 {
            self.to_array()
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min)
        }

        #[inline(always)]
        pub fn reduce_max(self) -> f32 {
            self.to_array()
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            unsafe { Self([vabsq_f32(self.0[0]), vabsq_f32(self.0[1]), vabsq_f32(self.0[2]), vabsq_f32(self.0[3])]) }
        }

        #[inline(always)]
        pub fn sqrt(self) -> Self {
            unsafe {
                Self([vsqrtq_f32(self.0[0]), vsqrtq_f32(self.0[1]), vsqrtq_f32(self.0[2]), vsqrtq_f32(self.0[3])])
            }
        }

        #[inline(always)]
        pub fn round(self) -> Self {
            unsafe {
                Self([vrndnq_f32(self.0[0]), vrndnq_f32(self.0[1]), vrndnq_f32(self.0[2]), vrndnq_f32(self.0[3])])
            }
        }

        #[inline(always)]
        pub fn floor(self) -> Self {
            unsafe {
                Self([vrndmq_f32(self.0[0]), vrndmq_f32(self.0[1]), vrndmq_f32(self.0[2]), vrndmq_f32(self.0[3])])
            }
        }

        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            unsafe {
                Self([
                    vfmaq_f32(c.0[0], self.0[0], b.0[0]),
                    vfmaq_f32(c.0[1], self.0[1], b.0[1]),
                    vfmaq_f32(c.0[2], self.0[2], b.0[2]),
                    vfmaq_f32(c.0[3], self.0[3], b.0[3]),
                ])
            }
        }

        #[inline(always)]
        pub fn simd_min(self, other: Self) -> Self {
            unsafe {
                Self([
                    vminq_f32(self.0[0], other.0[0]),
                    vminq_f32(self.0[1], other.0[1]),
                    vminq_f32(self.0[2], other.0[2]),
                    vminq_f32(self.0[3], other.0[3]),
                ])
            }
        }

        #[inline(always)]
        pub fn simd_max(self, other: Self) -> Self {
            unsafe {
                Self([
                    vmaxq_f32(self.0[0], other.0[0]),
                    vmaxq_f32(self.0[1], other.0[1]),
                    vmaxq_f32(self.0[2], other.0[2]),
                    vmaxq_f32(self.0[3], other.0[3]),
                ])
            }
        }

        #[inline(always)]
        pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
            self.simd_max(lo).simd_min(hi)
        }

        #[inline(always)]
        pub fn simd_lt(self, other: Self) -> F32Mask16 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u16 = 0;
            for i in 0..16 {
                if a[i] < b[i] {
                    bits |= 1 << i;
                }
            }
            F32Mask16(bits)
        }
        #[inline(always)]
        pub fn simd_le(self, other: Self) -> F32Mask16 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u16 = 0;
            for i in 0..16 {
                if a[i] <= b[i] {
                    bits |= 1 << i;
                }
            }
            F32Mask16(bits)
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
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u16 = 0;
            for i in 0..16 {
                if a[i] == b[i] {
                    bits |= 1 << i;
                }
            }
            F32Mask16(bits)
        }
        #[inline(always)]
        pub fn simd_ne(self, other: Self) -> F32Mask16 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u16 = 0;
            for i in 0..16 {
                if a[i] != b[i] {
                    bits |= 1 << i;
                }
            }
            F32Mask16(bits)
        }

        #[inline(always)]
        pub fn to_bits(self) -> U32x16 {
            let a = self.to_array();
            let mut o = [0u32; 16];
            for i in 0..16 {
                o[i] = a[i].to_bits();
            }
            U32x16::from_array(o)
        }
        #[inline(always)]
        pub fn from_bits(bits: U32x16) -> Self {
            let b = bits.to_array();
            let mut o = [0.0f32; 16];
            for i in 0..16 {
                o[i] = f32::from_bits(b[i]);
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
            I32x16::from_array(o)
        }
    }

    impl F32x16 {
        /// Lane-wise NaN test: bit `i` of the mask is set iff lane `i` is NaN.
        ///
        /// Realized as `self.simd_ne(self)` (unordered `!=`, true only for NaN).
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// let mut a = [1.0f32; 16];
        /// a[1] = f32::NAN;
        /// assert_eq!(F32x16::from_array(a).is_nan().to_bitmask(), 0b10);
        /// ```
        #[inline(always)]
        pub fn is_nan(self) -> F32Mask16 {
            self.simd_ne(self)
        }

        /// Lane-wise finite test: bit `i` is set iff lane `i` is neither NaN nor +/-Inf.
        ///
        /// Realized as `self.abs().simd_lt(splat(INFINITY))` (ordered `<`).
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// let mut a = [1.0f32; 16];
        /// a[0] = f32::INFINITY;
        /// a[1] = f32::NAN;
        /// assert_eq!(F32x16::from_array(a).is_finite().to_bitmask(), 0xFFFFu16 & !0b11);
        /// ```
        #[inline(always)]
        pub fn is_finite(self) -> F32Mask16 {
            self.abs().simd_lt(Self::splat(f32::INFINITY))
        }

        /// Lane-wise infinity test: bit `i` is set iff lane `i` is +Inf or -Inf.
        ///
        /// Realized as `self.abs().simd_eq(splat(INFINITY))`.
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// let mut a = [1.0f32; 16];
        /// a[0] = f32::INFINITY;
        /// a[2] = f32::NEG_INFINITY;
        /// a[3] = f32::NAN;
        /// assert_eq!(F32x16::from_array(a).is_infinite().to_bitmask(), 0b101);
        /// ```
        #[inline(always)]
        pub fn is_infinite(self) -> F32Mask16 {
            self.abs().simd_eq(Self::splat(f32::INFINITY))
        }

        /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and +/-0).
        ///
        /// One `vbslq_f32` bit-select per 128-bit register with the sign-bit mask.
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// let r = F32x16::splat(3.0).copysign(F32x16::splat(-0.0));
        /// assert_eq!(r.to_array(), [-3.0f32; 16]);
        /// ```
        #[inline(always)]
        pub fn copysign(self, sign: Self) -> Self {
            // SAFETY: NEON is baseline on aarch64; register-only bit-select, no memory access.
            unsafe {
                let m = vdupq_n_u32(0x8000_0000);
                Self([
                    vbslq_f32(m, sign.0[0], self.0[0]),
                    vbslq_f32(m, sign.0[1], self.0[1]),
                    vbslq_f32(m, sign.0[2], self.0[2]),
                    vbslq_f32(m, sign.0[3], self.0[3]),
                ])
            }
        }

        /// Reciprocal: exactly `1.0 / self` (IEEE division, correctly rounded).
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// assert_eq!(F32x16::splat(4.0).recip().to_array(), [0.25f32; 16]);
        /// ```
        #[inline(always)]
        pub fn recip(self) -> Self {
            Self::splat(1.0) / self
        }
    }

    impl Add for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            unsafe {
                Self([
                    vaddq_f32(self.0[0], rhs.0[0]),
                    vaddq_f32(self.0[1], rhs.0[1]),
                    vaddq_f32(self.0[2], rhs.0[2]),
                    vaddq_f32(self.0[3], rhs.0[3]),
                ])
            }
        }
    }
    impl Sub for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            unsafe {
                Self([
                    vsubq_f32(self.0[0], rhs.0[0]),
                    vsubq_f32(self.0[1], rhs.0[1]),
                    vsubq_f32(self.0[2], rhs.0[2]),
                    vsubq_f32(self.0[3], rhs.0[3]),
                ])
            }
        }
    }
    impl Mul for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            unsafe {
                Self([
                    vmulq_f32(self.0[0], rhs.0[0]),
                    vmulq_f32(self.0[1], rhs.0[1]),
                    vmulq_f32(self.0[2], rhs.0[2]),
                    vmulq_f32(self.0[3], rhs.0[3]),
                ])
            }
        }
    }
    impl Div for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn div(self, rhs: Self) -> Self {
            unsafe {
                Self([
                    vdivq_f32(self.0[0], rhs.0[0]),
                    vdivq_f32(self.0[1], rhs.0[1]),
                    vdivq_f32(self.0[2], rhs.0[2]),
                    vdivq_f32(self.0[3], rhs.0[3]),
                ])
            }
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
            unsafe { Self([vnegq_f32(self.0[0]), vnegq_f32(self.0[1]), vnegq_f32(self.0[2]), vnegq_f32(self.0[3])]) }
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

    #[derive(Copy, Clone, Debug)]
    pub struct F32Mask16(pub u16);
    impl_bitmask_mask_api!(F32Mask16, u16, 16, F32x16);
    impl F32Mask16 {
        /// The mask as a packed 16-bit bitmask, LSB-first (bit `i` = lane `i`).
        /// The one representation-independent reading of a compare result: every
        /// backend stores its mask differently (`__mmask16`, `u16`,
        /// `core::simd::Mask`), so callers combine and inspect masks through this
        /// rather than the tuple field (the `aabb` broadphase read `.0` directly
        /// and did not compile on the portable backend — fixed 2026-09-14).
        ///
        /// # Examples
        /// Bit `i` is lane `i`: with lanes 0 and 15 below the threshold the
        /// `simd_lt` mask reads `0b1000_0000_0000_0001`.
        /// ```rust,ignore
        /// let mut a = [10.0f32; 16];
        /// a[0] = -1.0;
        /// a[15] = -1.0;
        /// let m = F32x16::from_array(a).simd_lt(F32x16::splat(0.0));
        /// assert_eq!(m.to_bitmask(), 0b1000_0000_0000_0001);
        /// ```
        #[inline(always)]
        pub fn to_bitmask(self) -> u16 {
            self.0
        }
        #[inline(always)]
        pub fn select(self, true_val: F32x16, false_val: F32x16) -> F32x16 {
            let t = true_val.to_array();
            let f = false_val.to_array();
            let mut o = [0.0f32; 16];
            for i in 0..16 {
                o[i] = if (self.0 >> i) & 1 == 1 { t[i] } else { f[i] };
            }
            F32x16::from_array(o)
        }
    }

    /// 8×f64 backed by 4× NEON `float64x2_t` registers (paired loads).
    #[derive(Copy, Clone)]
    #[repr(align(64))]
    pub struct F64x8(pub [float64x2_t; 4]);

    impl F64x8 {
        pub const LANES: usize = 8;

        #[inline(always)]
        pub fn splat(v: f64) -> Self {
            unsafe {
                let s = vdupq_n_f64(v);
                Self([s, s, s, s])
            }
        }

        #[inline(always)]
        pub fn from_slice(s: &[f64]) -> Self {
            assert!(s.len() >= 8);
            unsafe {
                let p = s.as_ptr();
                Self([vld1q_f64(p), vld1q_f64(p.add(2)), vld1q_f64(p.add(4)), vld1q_f64(p.add(6))])
            }
        }

        #[inline(always)]
        pub fn from_array(a: [f64; 8]) -> Self {
            Self::from_slice(&a)
        }

        #[inline(always)]
        pub fn to_array(self) -> [f64; 8] {
            let mut out = [0.0f64; 8];
            self.copy_to_slice(&mut out);
            out
        }

        #[inline(always)]
        pub fn copy_to_slice(self, s: &mut [f64]) {
            assert!(s.len() >= 8);
            unsafe {
                let p = s.as_mut_ptr();
                vst1q_f64(p, self.0[0]);
                vst1q_f64(p.add(2), self.0[1]);
                vst1q_f64(p.add(4), self.0[2]);
                vst1q_f64(p.add(6), self.0[3]);
            }
        }

        #[inline(always)]
        pub fn reduce_sum(self) -> f64 {
            unsafe {
                let s01 = vaddq_f64(self.0[0], self.0[1]);
                let s23 = vaddq_f64(self.0[2], self.0[3]);
                vaddvq_f64(vaddq_f64(s01, s23))
            }
        }

        #[inline(always)]
        pub fn reduce_min(self) -> f64 {
            self.to_array()
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
        }

        #[inline(always)]
        pub fn reduce_max(self) -> f64 {
            self.to_array()
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        }

        #[inline(always)]
        pub fn abs(self) -> Self {
            unsafe { Self([vabsq_f64(self.0[0]), vabsq_f64(self.0[1]), vabsq_f64(self.0[2]), vabsq_f64(self.0[3])]) }
        }

        #[inline(always)]
        pub fn sqrt(self) -> Self {
            unsafe {
                Self([vsqrtq_f64(self.0[0]), vsqrtq_f64(self.0[1]), vsqrtq_f64(self.0[2]), vsqrtq_f64(self.0[3])])
            }
        }

        #[inline(always)]
        pub fn round(self) -> Self {
            unsafe {
                Self([vrndnq_f64(self.0[0]), vrndnq_f64(self.0[1]), vrndnq_f64(self.0[2]), vrndnq_f64(self.0[3])])
            }
        }

        #[inline(always)]
        pub fn floor(self) -> Self {
            unsafe {
                Self([vrndmq_f64(self.0[0]), vrndmq_f64(self.0[1]), vrndmq_f64(self.0[2]), vrndmq_f64(self.0[3])])
            }
        }

        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            unsafe {
                Self([
                    vfmaq_f64(c.0[0], self.0[0], b.0[0]),
                    vfmaq_f64(c.0[1], self.0[1], b.0[1]),
                    vfmaq_f64(c.0[2], self.0[2], b.0[2]),
                    vfmaq_f64(c.0[3], self.0[3], b.0[3]),
                ])
            }
        }

        #[inline(always)]
        pub fn simd_min(self, other: Self) -> Self {
            unsafe {
                Self([
                    vminq_f64(self.0[0], other.0[0]),
                    vminq_f64(self.0[1], other.0[1]),
                    vminq_f64(self.0[2], other.0[2]),
                    vminq_f64(self.0[3], other.0[3]),
                ])
            }
        }

        #[inline(always)]
        pub fn simd_max(self, other: Self) -> Self {
            unsafe {
                Self([
                    vmaxq_f64(self.0[0], other.0[0]),
                    vmaxq_f64(self.0[1], other.0[1]),
                    vmaxq_f64(self.0[2], other.0[2]),
                    vmaxq_f64(self.0[3], other.0[3]),
                ])
            }
        }

        #[inline(always)]
        pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
            self.simd_max(lo).simd_min(hi)
        }

        #[inline(always)]
        pub fn simd_ge(self, other: Self) -> F64Mask8 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u8 = 0;
            for i in 0..8 {
                if a[i] >= b[i] {
                    bits |= 1 << i;
                }
            }
            F64Mask8(bits)
        }
        #[inline(always)]
        pub fn simd_le(self, other: Self) -> F64Mask8 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u8 = 0;
            for i in 0..8 {
                if a[i] <= b[i] {
                    bits |= 1 << i;
                }
            }
            F64Mask8(bits)
        }
        /// Lane-wise `==` — ordered: false if either lane is NaN; `+0.0 == -0.0` (AVX-512 `_CMP_EQ_OQ`).
        #[inline(always)]
        pub fn simd_eq(self, other: Self) -> F64Mask8 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u8 = 0;
            for i in 0..8 {
                if a[i] == b[i] {
                    bits |= 1 << i;
                }
            }
            F64Mask8(bits)
        }
        /// Lane-wise `!=` — unordered: true if either lane is NaN (AVX-512 `_CMP_NEQ_UQ`).
        #[inline(always)]
        pub fn simd_ne(self, other: Self) -> F64Mask8 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u8 = 0;
            for i in 0..8 {
                if a[i] != b[i] {
                    bits |= 1 << i;
                }
            }
            F64Mask8(bits)
        }
        /// Lane-wise `<` — ordered: false if either lane is NaN (AVX-512 `_CMP_LT_OS`).
        #[inline(always)]
        pub fn simd_lt(self, other: Self) -> F64Mask8 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u8 = 0;
            for i in 0..8 {
                if a[i] < b[i] {
                    bits |= 1 << i;
                }
            }
            F64Mask8(bits)
        }
        /// Lane-wise `>` — ordered: false if either lane is NaN (AVX-512 `other.simd_lt(self)`).
        #[inline(always)]
        pub fn simd_gt(self, other: Self) -> F64Mask8 {
            let a = self.to_array();
            let b = other.to_array();
            let mut bits: u8 = 0;
            for i in 0..8 {
                if a[i] > b[i] {
                    bits |= 1 << i;
                }
            }
            F64Mask8(bits)
        }

        #[inline(always)]
        pub fn to_bits(self) -> U64x8 {
            let a = self.to_array();
            let mut o = [0u64; 8];
            for i in 0..8 {
                o[i] = a[i].to_bits();
            }
            U64x8::from_array(o)
        }
        #[inline(always)]
        pub fn from_bits(bits: U64x8) -> Self {
            let b = bits.to_array();
            let mut o = [0.0f64; 8];
            for i in 0..8 {
                o[i] = f64::from_bits(b[i]);
            }
            Self::from_array(o)
        }
    }

    impl F64x8 {
        /// Lane-wise NaN test: bit `i` of the mask is set iff lane `i` is NaN.
        ///
        /// Realized as `self.simd_ne(self)` (unordered `!=`, true only for NaN).
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// let mut a = [1.0f64; 8];
        /// a[1] = f64::NAN;
        /// assert_eq!(F64x8::from_array(a).is_nan().to_bitmask(), 0b10);
        /// ```
        #[inline(always)]
        pub fn is_nan(self) -> F64Mask8 {
            self.simd_ne(self)
        }

        /// Lane-wise finite test: bit `i` is set iff lane `i` is neither NaN nor +/-Inf.
        ///
        /// Realized as `self.abs().simd_lt(splat(INFINITY))` (ordered `<`).
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// let mut a = [1.0f64; 8];
        /// a[0] = f64::INFINITY;
        /// a[1] = f64::NAN;
        /// assert_eq!(F64x8::from_array(a).is_finite().to_bitmask(), 0xFFu8 & !0b11);
        /// ```
        #[inline(always)]
        pub fn is_finite(self) -> F64Mask8 {
            self.abs().simd_lt(Self::splat(f64::INFINITY))
        }

        /// Lane-wise infinity test: bit `i` is set iff lane `i` is +Inf or -Inf.
        ///
        /// Realized as `self.abs().simd_eq(splat(INFINITY))`.
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// let mut a = [1.0f64; 8];
        /// a[0] = f64::INFINITY;
        /// a[2] = f64::NEG_INFINITY;
        /// a[3] = f64::NAN;
        /// assert_eq!(F64x8::from_array(a).is_infinite().to_bitmask(), 0b101);
        /// ```
        #[inline(always)]
        pub fn is_infinite(self) -> F64Mask8 {
            self.abs().simd_eq(Self::splat(f64::INFINITY))
        }

        /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and +/-0).
        ///
        /// One `vbslq_f64` bit-select per 128-bit register with the sign-bit mask.
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// let r = F64x8::splat(3.0).copysign(F64x8::splat(-0.0));
        /// assert_eq!(r.to_array(), [-3.0f64; 8]);
        /// ```
        #[inline(always)]
        pub fn copysign(self, sign: Self) -> Self {
            // SAFETY: NEON is baseline on aarch64; register-only bit-select, no memory access.
            unsafe {
                let m = vdupq_n_u64(0x8000_0000_0000_0000);
                Self([
                    vbslq_f64(m, sign.0[0], self.0[0]),
                    vbslq_f64(m, sign.0[1], self.0[1]),
                    vbslq_f64(m, sign.0[2], self.0[2]),
                    vbslq_f64(m, sign.0[3], self.0[3]),
                ])
            }
        }

        /// Reciprocal: exactly `1.0 / self` (IEEE division, correctly rounded).
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// assert_eq!(F64x8::splat(4.0).recip().to_array(), [0.25f64; 8]);
        /// ```
        #[inline(always)]
        pub fn recip(self) -> Self {
            Self::splat(1.0) / self
        }
    }

    impl Add for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn add(self, rhs: Self) -> Self {
            unsafe {
                Self([
                    vaddq_f64(self.0[0], rhs.0[0]),
                    vaddq_f64(self.0[1], rhs.0[1]),
                    vaddq_f64(self.0[2], rhs.0[2]),
                    vaddq_f64(self.0[3], rhs.0[3]),
                ])
            }
        }
    }
    impl Sub for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self {
            unsafe {
                Self([
                    vsubq_f64(self.0[0], rhs.0[0]),
                    vsubq_f64(self.0[1], rhs.0[1]),
                    vsubq_f64(self.0[2], rhs.0[2]),
                    vsubq_f64(self.0[3], rhs.0[3]),
                ])
            }
        }
    }
    impl Mul for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, rhs: Self) -> Self {
            unsafe {
                Self([
                    vmulq_f64(self.0[0], rhs.0[0]),
                    vmulq_f64(self.0[1], rhs.0[1]),
                    vmulq_f64(self.0[2], rhs.0[2]),
                    vmulq_f64(self.0[3], rhs.0[3]),
                ])
            }
        }
    }
    impl Div for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn div(self, rhs: Self) -> Self {
            unsafe {
                Self([
                    vdivq_f64(self.0[0], rhs.0[0]),
                    vdivq_f64(self.0[1], rhs.0[1]),
                    vdivq_f64(self.0[2], rhs.0[2]),
                    vdivq_f64(self.0[3], rhs.0[3]),
                ])
            }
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
            unsafe { Self([vnegq_f64(self.0[0]), vnegq_f64(self.0[1]), vnegq_f64(self.0[2]), vnegq_f64(self.0[3])]) }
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

    #[derive(Copy, Clone, Debug)]
    pub struct F64Mask8(pub u8);
    impl_bitmask_mask_api!(F64Mask8, u8, 8, F64x8);
    impl F64Mask8 {
        /// Lane `i` of the comparison is bit `i` of the result.
        #[inline(always)]
        pub fn to_bitmask(self) -> u8 {
            self.0
        }
        #[inline(always)]
        pub fn select(self, true_val: F64x8, false_val: F64x8) -> F64x8 {
            let t = true_val.to_array();
            let f = false_val.to_array();
            let mut o = [0.0f64; 8];
            for i in 0..8 {
                o[i] = if (self.0 >> i) & 1 == 1 { t[i] } else { f[i] };
            }
            F64x8::from_array(o)
        }
    }

    // Lowercase aliases (consumer-API parity)
    #[allow(non_camel_case_types)]
    pub type f32x16 = F32x16;
    #[allow(non_camel_case_types)]
    pub type f64x8 = F64x8;
}

#[cfg(all(target_arch = "aarch64", test))]
mod neon_pair_tests {
    use super::aarch64_simd::*;

    #[test]
    fn f32x16_neon_load_add_store() {
        let a: [f32; 16] = core::array::from_fn(|i| i as f32);
        let b: [f32; 16] = core::array::from_fn(|i| (i * 10) as f32);
        let va = F32x16::from_slice(&a);
        let vb = F32x16::from_slice(&b);
        let vc = va + vb;
        let mut out = [0.0f32; 16];
        vc.copy_to_slice(&mut out);
        for i in 0..16 {
            assert_eq!(out[i], (i + i * 10) as f32);
        }
    }

    #[test]
    fn f32x16_neon_mul_add() {
        let a = F32x16::splat(2.0);
        let b = F32x16::splat(3.0);
        let c = F32x16::splat(1.0);
        let r = a.mul_add(b, c).to_array();
        for &v in &r {
            assert_eq!(v, 7.0);
        }
    }

    #[test]
    fn f32x16_neon_reduce_sum() {
        let v = F32x16::from_array(core::array::from_fn(|i| (i + 1) as f32));
        // sum 1..=16 = 136
        assert_eq!(v.reduce_sum(), 136.0);
    }

    #[test]
    fn f64x8_neon_load_add_store() {
        let a: [f64; 8] = core::array::from_fn(|i| i as f64);
        let b: [f64; 8] = core::array::from_fn(|i| (i * 10) as f64);
        let va = F64x8::from_slice(&a);
        let vb = F64x8::from_slice(&b);
        let vc = va + vb;
        let mut out = [0.0f64; 8];
        vc.copy_to_slice(&mut out);
        for i in 0..8 {
            assert_eq!(out[i], (i + i * 10) as f64);
        }
    }

    #[test]
    fn f64x8_neon_mul_add_reduce() {
        let a = F64x8::splat(2.0);
        let b = F64x8::splat(3.0);
        let c = F64x8::splat(1.0);
        let r = a.mul_add(b, c);
        // 8 lanes × 7.0 = 56.0
        assert_eq!(r.reduce_sum(), 56.0);
    }
}

// I8/I16 SIMD vector types — NEON 128-bit native + scalar polyfills.
//
// Native 128-bit shapes:
//   • I8x16  ← int8x16_t   (vaddq_s8 / vminq_s8 / vcgtq_s8 …)
//   • I16x8  ← int16x8_t   (vaddq_s16 / vcgtq_s16 …)
//
// Polyfills (scalar arrays) for cross-tier API parity:
//   • I8x32  = [i8; 32]
//   • I8x64  = [i8; 64]
//   • I16x16 = [i16; 16]
//   • I16x32 = [i16; 32]
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I8x16(pub int8x16_t);

#[cfg(target_arch = "aarch64")]
impl I8x16 {
    pub const LANES: usize = 16;

    #[inline(always)]
    pub fn splat(v: i8) -> Self {
        Self(unsafe { vdupq_n_s8(v) })
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { vdupq_n_s8(0) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[i8]) -> Self {
        assert!(s.len() >= 16);
        Self(unsafe { vld1q_s8(s.as_ptr()) })
    }

    #[inline(always)]
    pub fn from_array(arr: [i8; 16]) -> Self {
        Self(unsafe { vld1q_s8(arr.as_ptr()) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [i8; 16] {
        let mut arr = [0i8; 16];
        unsafe { vst1q_s8(arr.as_mut_ptr(), self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i8]) {
        assert!(s.len() >= 16);
        unsafe { vst1q_s8(s.as_mut_ptr(), self.0) };
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { vaddq_s8(self.0, other.0) })
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { vsubq_s8(self.0, other.0) })
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { vminq_s8(self.0, other.0) })
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { vmaxq_s8(self.0, other.0) })
    }

    /// Compare-greater-than: returns 16-bit mask. Bit i set where self\[i\] > other\[i\].
    ///
    /// Register-level compare: it takes a second register, so it is binary in form.
    /// The masking-ops predicates call register compares like this one with a
    /// broadcast constant; lane-vs-lane predicates (G7) stay deliberately absent at
    /// the slice/IR layer, see `.claude/knowledge/masking-ops-state.md` § G7. This
    /// method is not that gap. The same operation exists on every backend at its
    /// native widths (`I8x64::cmp_gt` etc.); an `I8x16` alias is not to be added to
    /// other arms without a caller.
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u16 {
        let mut arr = [0u8; 16];
        // SAFETY: NEON is baseline on aarch64, so the intrinsics are available;
        // `arr` is a local 16-byte array, so the 16-byte store is in bounds;
        // `vcgtq_s8` lanes are 0x00/0xFF.
        unsafe {
            let cmp = vcgtq_s8(self.0, other.0); // uint8x16_t, 0xFF where true
            vst1q_u8(arr.as_mut_ptr(), cmp);
            let mut m: u16 = 0;
            for i in 0..16 {
                if arr[i] != 0 {
                    m |= 1u16 << i;
                }
            }
            m
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl core::fmt::Debug for I8x16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "I8x16({:?})", self.to_array())
    }
}
#[cfg(target_arch = "aarch64")]
impl PartialEq for I8x16 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I16x8(pub int16x8_t);

#[cfg(target_arch = "aarch64")]
impl I16x8 {
    pub const LANES: usize = 8;

    #[inline(always)]
    pub fn splat(v: i16) -> Self {
        Self(unsafe { vdupq_n_s16(v) })
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { vdupq_n_s16(0) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[i16]) -> Self {
        assert!(s.len() >= 8);
        Self(unsafe { vld1q_s16(s.as_ptr()) })
    }

    #[inline(always)]
    pub fn from_array(arr: [i16; 8]) -> Self {
        Self(unsafe { vld1q_s16(arr.as_ptr()) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [i16; 8] {
        let mut arr = [0i16; 8];
        unsafe { vst1q_s16(arr.as_mut_ptr(), self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i16]) {
        assert!(s.len() >= 8);
        unsafe { vst1q_s16(s.as_mut_ptr(), self.0) };
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { vaddq_s16(self.0, other.0) })
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { vsubq_s16(self.0, other.0) })
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { vminq_s16(self.0, other.0) })
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { vmaxq_s16(self.0, other.0) })
    }

    /// Compare-greater-than: returns 8-bit mask. Bit i set where self\[i\] > other\[i\].
    ///
    /// Register-level compare: it takes a second register, so it is binary in form.
    /// The masking-ops predicates call register compares like this one with a
    /// broadcast constant; lane-vs-lane predicates (G7) stay deliberately absent at
    /// the slice/IR layer, see `.claude/knowledge/masking-ops-state.md` § G7. This
    /// method is not that gap. The same operation exists on every backend at its
    /// native widths (`I8x64::cmp_gt` etc.); an `I8x16` alias is not to be added to
    /// other arms without a caller.
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u8 {
        let mut arr = [0u16; 8];
        // SAFETY: NEON is baseline on aarch64, so the intrinsics are available;
        // `arr` is a local 16-byte array, so the 16-byte store is in bounds;
        // `vcgtq_s16` lanes are 0x0000/0xFFFF.
        unsafe {
            let cmp = vcgtq_s16(self.0, other.0); // uint16x8_t, 0xFFFF where true
            vst1q_u16(arr.as_mut_ptr(), cmp);
            let mut m: u8 = 0;
            for i in 0..8 {
                if arr[i] != 0 {
                    m |= 1u8 << i;
                }
            }
            m
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl core::fmt::Debug for I16x8 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "I16x8({:?})", self.to_array())
    }
}
#[cfg(target_arch = "aarch64")]
impl PartialEq for I16x8 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// W3-B: NEON integer wrapper types (item 8 of burn parity list)
// ─ U8x16, U16x8, U32x4, U64x2, I32x4, I64x2 ─
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U8x16(pub uint8x16_t);

#[cfg(target_arch = "aarch64")]
impl U8x16 {
    pub const LANES: usize = 16;
    #[inline(always)]
    pub fn splat(v: u8) -> Self {
        Self(unsafe { vdupq_n_u8(v) })
    }
    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { vdupq_n_u8(0) })
    }
    #[inline(always)]
    pub fn from_slice(s: &[u8]) -> Self {
        assert!(s.len() >= 16);
        Self(unsafe { vld1q_u8(s.as_ptr()) })
    }
    #[inline(always)]
    pub fn from_array(arr: [u8; 16]) -> Self {
        Self(unsafe { vld1q_u8(arr.as_ptr()) })
    }
    #[inline(always)]
    pub fn to_array(self) -> [u8; 16] {
        let mut arr = [0u8; 16];
        unsafe { vst1q_u8(arr.as_mut_ptr(), self.0) };
        arr
    }
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u8]) {
        assert!(s.len() >= 16);
        unsafe { vst1q_u8(s.as_mut_ptr(), self.0) };
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { vaddq_u8(self.0, other.0) })
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { vsubq_u8(self.0, other.0) })
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { vminq_u8(self.0, other.0) })
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { vmaxq_u8(self.0, other.0) })
    }
}

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U16x8(pub uint16x8_t);

#[cfg(target_arch = "aarch64")]
impl U16x8 {
    pub const LANES: usize = 8;
    #[inline(always)]
    pub fn splat(v: u16) -> Self {
        Self(unsafe { vdupq_n_u16(v) })
    }
    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { vdupq_n_u16(0) })
    }
    #[inline(always)]
    pub fn from_slice(s: &[u16]) -> Self {
        assert!(s.len() >= 8);
        Self(unsafe { vld1q_u16(s.as_ptr()) })
    }
    #[inline(always)]
    pub fn from_array(arr: [u16; 8]) -> Self {
        Self(unsafe { vld1q_u16(arr.as_ptr()) })
    }
    #[inline(always)]
    pub fn to_array(self) -> [u16; 8] {
        let mut arr = [0u16; 8];
        unsafe { vst1q_u16(arr.as_mut_ptr(), self.0) };
        arr
    }
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u16]) {
        assert!(s.len() >= 8);
        unsafe { vst1q_u16(s.as_mut_ptr(), self.0) };
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { vaddq_u16(self.0, other.0) })
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { vsubq_u16(self.0, other.0) })
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { vminq_u16(self.0, other.0) })
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { vmaxq_u16(self.0, other.0) })
    }
}

// Lowercase alias (consumer-API parity — `simd.rs` re-exports `u16x8`).
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type u16x8 = U16x8;

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U32x4(pub uint32x4_t);

#[cfg(target_arch = "aarch64")]
impl U32x4 {
    pub const LANES: usize = 4;
    #[inline(always)]
    pub fn splat(v: u32) -> Self {
        Self(unsafe { vdupq_n_u32(v) })
    }
    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { vdupq_n_u32(0) })
    }
    #[inline(always)]
    pub fn from_slice(s: &[u32]) -> Self {
        assert!(s.len() >= 4);
        Self(unsafe { vld1q_u32(s.as_ptr()) })
    }
    #[inline(always)]
    pub fn from_array(arr: [u32; 4]) -> Self {
        Self(unsafe { vld1q_u32(arr.as_ptr()) })
    }
    #[inline(always)]
    pub fn to_array(self) -> [u32; 4] {
        let mut arr = [0u32; 4];
        unsafe { vst1q_u32(arr.as_mut_ptr(), self.0) };
        arr
    }
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u32]) {
        assert!(s.len() >= 4);
        unsafe { vst1q_u32(s.as_mut_ptr(), self.0) };
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { vaddq_u32(self.0, other.0) })
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { vsubq_u32(self.0, other.0) })
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { vminq_u32(self.0, other.0) })
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { vmaxq_u32(self.0, other.0) })
    }
    /// Lane-wise XOR — the ARX `⊕` (`veorq_u32`).
    #[inline(always)]
    pub fn bitxor(self, other: Self) -> Self {
        Self(unsafe { veorq_u32(self.0, other.0) })
    }
    /// Lane-wise left-rotate by `n` bits — the ARX rotate (matches
    /// `u32::rotate_left`). NEON has no rotate op, so this is the shift-or via
    /// the variable-count `vshlq_u32` (a signed per-lane count: `+n` shifts
    /// left by `n`, `n-32 < 0` shifts logical-right by `32-n`). The `n % 32 == 0`
    /// early-return avoids the ambiguous full-width shift. Rotate amount is a
    /// public ARX constant.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        let n = n % 32;
        if n == 0 {
            return self;
        }
        unsafe {
            let l = vshlq_u32(self.0, vdupq_n_s32(n as i32));
            let r = vshlq_u32(self.0, vdupq_n_s32(n as i32 - 32));
            Self(vorrq_u32(l, r))
        }
    }
}

/// 16×u32 as `[U32x4; 4]` — the NEON-native 16-wide ARX lane (ChaCha20 /
/// BLAKE). `U32x4` is the dispatched native unit (`uint32x4_t`); `U32x16` fans
/// each op over the 4 sub-lanes. Consumer API (`Add` / `BitXor` / `rotate_left`)
/// matches `simd_avx512::U32x16` exactly, so the ChaCha20 backend compiles
/// unchanged on every tier (the wasm arm uses the identical `[U32x4; 4]` shape).
#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(align(64))]
pub struct U32x16(pub [U32x4; 4]);

#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
impl U32x16 {
    pub const LANES: usize = 16;

    #[inline(always)]
    pub fn splat(v: u32) -> Self {
        Self([U32x4::splat(v); 4])
    }

    #[inline(always)]
    pub fn from_array(a: [u32; 16]) -> Self {
        Self([
            U32x4::from_array([a[0], a[1], a[2], a[3]]),
            U32x4::from_array([a[4], a[5], a[6], a[7]]),
            U32x4::from_array([a[8], a[9], a[10], a[11]]),
            U32x4::from_array([a[12], a[13], a[14], a[15]]),
        ])
    }

    #[inline(always)]
    pub fn to_array(self) -> [u32; 16] {
        let mut o = [0u32; 16];
        for i in 0..4 {
            o[i * 4..i * 4 + 4].copy_from_slice(&self.0[i].to_array());
        }
        o
    }

    /// Wrapping horizontal sum (`vaddvq_u32` per quad) — the same method the
    /// AVX2 / AVX-512 / scalar `U32x16` carry; it was missing on this backend
    /// until the codegen witness (`examples/ternlog_codegen_probe.rs`) failed
    /// to compile for aarch64 on 2026-09-14.
    ///
    /// # Examples
    /// ```rust,ignore
    /// let v = U32x16::from_array(core::array::from_fn(|i| i as u32)); // 0..16
    /// assert_eq!(v.reduce_sum(), 120);
    /// assert_eq!(U32x16::splat(u32::MAX).reduce_sum(), u32::MAX.wrapping_mul(16));
    /// ```
    #[inline(always)]
    pub fn reduce_sum(self) -> u32 {
        // SAFETY: NEON baseline; register reductions on four owned quads.
        let q: [u32; 4] = unsafe {
            [vaddvq_u32(self.0[0].0), vaddvq_u32(self.0[1].0), vaddvq_u32(self.0[2].0), vaddvq_u32(self.0[3].0)]
        };
        q[0].wrapping_add(q[1])
            .wrapping_add(q[2])
            .wrapping_add(q[3])
    }

    /// Lane-wise left-rotate by `n` bits (ARX rotate), fanned over 4 lanes.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        Self([
            self.0[0].rotate_left(n),
            self.0[1].rotate_left(n),
            self.0[2].rotate_left(n),
            self.0[3].rotate_left(n),
        ])
    }

    /// Lane-wise equality as a packed 16-bit bitmask.
    ///
    /// Bit `i` of the result is set iff `self.lane(i) == other.lane(i)`. Bit
    /// order is **LSB-first**: lane `0` occupies bit `0`. Same convention as
    /// `I32x16::cmpge_zero_mask` / `I32x16::gt_bitmask` (the native NEON
    /// `I32x16` in this file, since the five-flavour audit of #306).
    ///
    /// Edge cases: equality is exact bitwise comparison over the full 32-bit
    /// range, so `u32::MAX` and `0` behave like any other value — no
    /// saturation, wrapping, or signedness question arises.
    ///
    /// Plain index loop over the `[U32x4; 4]` fan-out. The codegen oracle
    /// (`.claude/knowledge/simd-codegen-oracle/`) measured that LLVM lowers
    /// compare-and-pack-to-bitmask shapes of this form to packed compares plus
    /// a narrowing extraction (`CMEQ` + `SHRN`-class on NEON), so no `unsafe`
    /// and no `core::arch` intrinsic override is earned here.
    #[inline(always)]
    pub fn eq_bitmask(self, other: Self) -> u16 {
        let (a, b) = (self.to_array(), other.to_array());
        let mut mask = 0u16;
        for i in 0..16 {
            if a[i] == b[i] {
                mask |= 1 << i;
            }
        }
        mask
    }
}

#[cfg(target_arch = "aarch64")]
impl U32x16 {
    /// Widening multiply of the even `u32` lanes: output lane `k` (0..8) is
    /// `(self[2k] as u64) * (rhs[2k] as u64)`, the exact 64-bit product. Odd
    /// input lanes are ignored.
    ///
    /// Per 128-bit register: reinterpret as `u64x2`, narrow with `vmovn_u64`
    /// (keeps the low `u32` of each `u64`, i.e. the even lanes), then
    /// `vmull_u32` widens the multiply.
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
        #[inline(always)]
        fn quad(a: U32x4, b: U32x4) -> U64x2 {
            // SAFETY: NEON is baseline on aarch64; register-only narrowing
            // and widening multiply, no memory access.
            U64x2(unsafe { vmull_u32(vmovn_u64(vreinterpretq_u64_u32(a.0)), vmovn_u64(vreinterpretq_u64_u32(b.0))) })
        }
        U64x8([
            quad(self.0[0], rhs.0[0]),
            quad(self.0[1], rhs.0[1]),
            quad(self.0[2], rhs.0[2]),
            quad(self.0[3], rhs.0[3]),
        ])
    }
}

/// Lane-wise wrapping difference (`vsubq_u32`).
#[cfg(target_arch = "aarch64")]
impl core::ops::Sub for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        Self([self.0[0].sub(r.0[0]), self.0[1].sub(r.0[1]), self.0[2].sub(r.0[2]), self.0[3].sub(r.0[3])])
    }
}

#[cfg(target_arch = "aarch64")]
impl core::ops::Add for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        Self([self.0[0].add(r.0[0]), self.0[1].add(r.0[1]), self.0[2].add(r.0[2]), self.0[3].add(r.0[3])])
    }
}

#[cfg(target_arch = "aarch64")]
impl U32x16 {
    /// Set difference: `self & !other`, lane-wise. Same direction as every
    /// other backend (`simd_avx512::U32x16::andnot` is the reference doc).
    ///
    /// Elementwise over the fanned array — the codegen shape this file's own
    /// oracle blessed: LLVM vectorizes the loop over the aligned array, no
    /// intrinsic override earned.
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
        let (a, b) = (self.to_array(), other.to_array());
        let mut o = [0u32; 16];
        for i in 0..16 {
            o[i] = a[i] & !b[i];
        }
        Self::from_array(o)
    }

    /// Any 3-input boolean function of `self`, `b` and `c`, selected by the
    /// const truth-table immediate `IMM` — Intel's VPTERNLOG convention,
    /// matched exactly by every backend. Named immediates:
    /// `crate::simd::ternlog`. Only `0..=255` is legal, enforced at compile
    /// time on every backend.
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
        // GENERATED lowering (tools/gen_ternlog_bodies.py), per 128-bit quad (NEON).
        Self(core::array::from_fn(|p| {
            let (x, y, z) = (self.0[p].0, b.0[p].0, c.0[p].0);
            let t0: u8 = ((IMM & 1) | ((IMM >> 1) & 2) | ((IMM >> 2) & 4) | ((IMM >> 3) & 8)) as u8;
            let t1: u8 = (((IMM >> 1) & 1) | ((IMM >> 2) & 2) | ((IMM >> 3) & 4) | ((IMM >> 4) & 8)) as u8;
            // SAFETY: NEON is a baseline feature of every aarch64 target this module compiles
            // for; these are pure register operations on values already in `uint32x4_t`.
            U32x4(unsafe {
                if t0 == t1 {
                    ternlog_two_input_u32x4(t0, x, y)
                } else if t0 == 0 {
                    vandq_u32(z, ternlog_two_input_u32x4(t1, x, y))
                } else if t1 == 0 {
                    vbicq_u32(ternlog_two_input_u32x4(t0, x, y), z)
                } else if t1 == (t0 ^ 0xF) {
                    veorq_u32(z, ternlog_two_input_u32x4(t0, x, y))
                } else if t0 == 0xF {
                    vorrq_u32(vmvnq_u32(z), ternlog_two_input_u32x4(t1, x, y))
                } else if t1 == 0xF {
                    vorrq_u32(z, ternlog_two_input_u32x4(t0, x, y))
                } else {
                    vorrq_u32(
                        vbicq_u32(ternlog_two_input_u32x4(t0, x, y), z),
                        vandq_u32(ternlog_two_input_u32x4(t1, x, y), z),
                    )
                }
            })
        }))
    }
}

#[cfg(target_arch = "aarch64")]
impl core::ops::BitXor for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, r: Self) -> Self {
        Self([
            self.0[0].bitxor(r.0[0]),
            self.0[1].bitxor(r.0[1]),
            self.0[2].bitxor(r.0[2]),
            self.0[3].bitxor(r.0[3]),
        ])
    }
}

#[cfg(target_arch = "aarch64")]
impl core::fmt::Debug for U32x16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "U32x16({:?})", self.to_array())
    }
}

#[cfg(target_arch = "aarch64")]
impl PartialEq for U32x16 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type u32x16 = U32x16;
/// Lowercase alias of the native NEON [`I32x16`] (travels with the type).
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type i32x16 = I32x16;
/// Lowercase alias of the native NEON [`U64x8`] (travels with the type).
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type u64x8 = U64x8;

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U64x2(pub uint64x2_t);

#[cfg(target_arch = "aarch64")]
impl U64x2 {
    pub const LANES: usize = 2;
    #[inline(always)]
    pub fn splat(v: u64) -> Self {
        Self(unsafe { vdupq_n_u64(v) })
    }
    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { vdupq_n_u64(0) })
    }
    #[inline(always)]
    pub fn from_slice(s: &[u64]) -> Self {
        assert!(s.len() >= 2);
        Self(unsafe { vld1q_u64(s.as_ptr()) })
    }
    #[inline(always)]
    pub fn from_array(arr: [u64; 2]) -> Self {
        Self(unsafe { vld1q_u64(arr.as_ptr()) })
    }
    #[inline(always)]
    pub fn to_array(self) -> [u64; 2] {
        let mut arr = [0u64; 2];
        unsafe { vst1q_u64(arr.as_mut_ptr(), self.0) };
        arr
    }
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u64]) {
        assert!(s.len() >= 2);
        unsafe { vst1q_u64(s.as_mut_ptr(), self.0) };
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { vaddq_u64(self.0, other.0) })
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { vsubq_u64(self.0, other.0) })
    }
    // NEON has no vminq_u64 / vmaxq_u64 — scalar fallback
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        let a = self.to_array();
        let b = other.to_array();
        Self::from_array([a[0].min(b[0]), a[1].min(b[1])])
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        let a = self.to_array();
        let b = other.to_array();
        Self::from_array([a[0].max(b[0]), a[1].max(b[1])])
    }

    /// Lane-wise equality as a packed bitmask; bit `i` set iff
    /// `self.lane(i) == other.lane(i)`. Only bits `0..2` are meaningful —
    /// the upper 6 bits of the returned `u8` are always zero, which
    /// `U64x8::cmpeq_mask` below relies on when it OR-shifts four of these
    /// 2-lane results into one 8-bit result (a nonzero bit above position 1
    /// here would corrupt a neighbouring group).
    ///
    /// `vceqq_u64` (`CMEQ`) produces an all-ones (`u64::MAX`) or all-zero
    /// lane per comparison; each lane is extracted with `vgetq_lane_u64`
    /// and folded to its own bit. This file's other movemask-style
    /// reduction (`quad_mask4`, used by `I32x16::{cmpge_zero_mask,
    /// gt_bitmask}` further down) packs a `uint32x4_t` compare via a
    /// weighted AND + `vaddvq_u32`, but its weights `[1, 2, 4, 8]` are
    /// baked in for four 32-bit lanes -> four bits; reusing it here would
    /// need reinterpreting this `uint64x2_t` as `uint32x4_t` (each 64-bit
    /// lane becomes two identical 32-bit halves — the same reinterpret
    /// `U64x8`'s `PartialEq::eq` impl already relies on) plus a
    /// *different*, zero-padded weight set so the duplicate halves aren't
    /// double-counted. That is a second, less obviously correct convention
    /// just to save two scalar lane reads, so direct extraction is used
    /// instead — simpler and unambiguously correct for only two lanes.
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u8 {
        // SAFETY: NEON baseline; pure register compare plus two in-register
        // lane reads (`vgetq_lane_u64` reads a lane already held in a NEON
        // register — no memory access).
        unsafe {
            let cmp = vceqq_u64(self.0, other.0);
            (vgetq_lane_u64(cmp, 0) & 1) as u8 | (((vgetq_lane_u64(cmp, 1) & 1) as u8) << 1)
        }
    }

    /// Lane-wise **unsigned** greater-than as a packed bitmask; bit `i` set
    /// iff `self.lane(i) > other.lane(i)` under unsigned ordering. Same bit
    /// convention and upper-bits-zero guarantee as `cmpeq_mask` above.
    ///
    /// `vcgtq_u64` maps to `CMHI` ("compare higher", the unsigned form) on
    /// aarch64 — a genuine hardware unsigned 64-bit compare, so unlike a
    /// backend with only a signed 64-bit compare (which must XOR the sign
    /// bit of both operands first to fake an unsigned ordering), no bias
    /// correction is needed on this arm.
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u8 {
        // SAFETY: NEON baseline; pure register compare plus two in-register
        // lane reads.
        unsafe {
            let cmp = vcgtq_u64(self.0, other.0);
            (vgetq_lane_u64(cmp, 0) & 1) as u8 | (((vgetq_lane_u64(cmp, 1) & 1) as u8) << 1)
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I32x4(pub int32x4_t);

#[cfg(target_arch = "aarch64")]
impl I32x4 {
    pub const LANES: usize = 4;
    #[inline(always)]
    pub fn splat(v: i32) -> Self {
        Self(unsafe { vdupq_n_s32(v) })
    }
    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { vdupq_n_s32(0) })
    }
    #[inline(always)]
    pub fn from_slice(s: &[i32]) -> Self {
        assert!(s.len() >= 4);
        Self(unsafe { vld1q_s32(s.as_ptr()) })
    }
    #[inline(always)]
    pub fn from_array(arr: [i32; 4]) -> Self {
        Self(unsafe { vld1q_s32(arr.as_ptr()) })
    }
    #[inline(always)]
    pub fn to_array(self) -> [i32; 4] {
        let mut arr = [0i32; 4];
        unsafe { vst1q_s32(arr.as_mut_ptr(), self.0) };
        arr
    }
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i32]) {
        assert!(s.len() >= 4);
        unsafe { vst1q_s32(s.as_mut_ptr(), self.0) };
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { vaddq_s32(self.0, other.0) })
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { vsubq_s32(self.0, other.0) })
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { vminq_s32(self.0, other.0) })
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { vmaxq_s32(self.0, other.0) })
    }
}

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I64x2(pub int64x2_t);

#[cfg(target_arch = "aarch64")]
impl I64x2 {
    pub const LANES: usize = 2;
    #[inline(always)]
    pub fn splat(v: i64) -> Self {
        Self(unsafe { vdupq_n_s64(v) })
    }
    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { vdupq_n_s64(0) })
    }
    #[inline(always)]
    pub fn from_slice(s: &[i64]) -> Self {
        assert!(s.len() >= 2);
        Self(unsafe { vld1q_s64(s.as_ptr()) })
    }
    #[inline(always)]
    pub fn from_array(arr: [i64; 2]) -> Self {
        Self(unsafe { vld1q_s64(arr.as_ptr()) })
    }
    #[inline(always)]
    pub fn to_array(self) -> [i64; 2] {
        let mut arr = [0i64; 2];
        unsafe { vst1q_s64(arr.as_mut_ptr(), self.0) };
        arr
    }
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i64]) {
        assert!(s.len() >= 2);
        unsafe { vst1q_s64(s.as_mut_ptr(), self.0) };
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { vaddq_s64(self.0, other.0) })
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { vsubq_s64(self.0, other.0) })
    }
    // NEON has no vminq_s64 / vmaxq_s64 — scalar fallback
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        let a = self.to_array();
        let b = other.to_array();
        Self::from_array([a[0].min(b[0]), a[1].min(b[1])])
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        let a = self.to_array();
        let b = other.to_array();
        Self::from_array([a[0].max(b[0]), a[1].max(b[1])])
    }
}

// ── Polyfills for wider lanes (scalar arrays) ─────────────────────────────

#[allow(unused_macros)]
macro_rules! neon_int_polyfill {
    ($name:ident, $elem:ty, $lanes:expr, $zero:expr, $mask:ty) => {
        #[derive(Copy, Clone)]
        #[repr(align(64))]
        pub struct $name(pub [$elem; $lanes]);

        impl $name {
            pub const LANES: usize = $lanes;
            #[inline(always)]
            pub fn splat(v: $elem) -> Self {
                Self([v; $lanes])
            }
            #[inline(always)]
            pub fn zero() -> Self {
                Self([$zero; $lanes])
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
            pub fn add(self, other: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i].wrapping_add(other.0[i]);
                }
                Self(o)
            }
            #[inline(always)]
            pub fn sub(self, other: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i].wrapping_sub(other.0[i]);
                }
                Self(o)
            }
            #[inline(always)]
            pub fn min(self, other: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i].min(other.0[i]);
                }
                Self(o)
            }
            #[inline(always)]
            pub fn max(self, other: Self) -> Self {
                let mut o = [$zero; $lanes];
                for i in 0..$lanes {
                    o[i] = self.0[i].max(other.0[i]);
                }
                Self(o)
            }
            #[inline(always)]
            pub fn cmp_gt(self, other: Self) -> $mask {
                let mut m: $mask = 0;
                for i in 0..$lanes {
                    if self.0[i] > other.0[i] {
                        m |= (1 as $mask) << i;
                    }
                }
                m
            }
        }
        impl core::fmt::Debug for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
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

#[cfg(target_arch = "aarch64")]
neon_int_polyfill!(I8x32, i8, 32, 0i8, u32);
#[cfg(target_arch = "aarch64")]
neon_int_polyfill!(I8x64, i8, 64, 0i8, u64);
#[cfg(target_arch = "aarch64")]
neon_int_polyfill!(I16x16, i16, 16, 0i16, u16);
#[cfg(target_arch = "aarch64")]
neon_int_polyfill!(I16x32, i16, 32, 0i16, u32);

#[cfg(target_arch = "aarch64")]
impl I16x32 {
    /// High 16 bits of the 32-bit signed product, per lane:
    /// `((self[i] as i32 * rhs[i] as i32) >> 16) as i16`.
    ///
    /// Per 128-bit register: `vmull_s16` / `vmull_high_s16` widen to i32
    /// products, `vshrn_n_s32::<16>` / `vshrn_high_n_s32::<16>` narrow the
    /// high halves back (narrowing moves, no shuffle).
    ///
    /// ```
    /// use ndarray::simd::I16x32;
    /// assert_eq!(I16x32::splat(-32768).mul_high(I16x32::splat(2)).to_array(), [-1; 32]);
    /// ```
    #[inline(always)]
    pub fn mul_high(self, rhs: Self) -> Self {
        let mut o = [0i16; 32];
        // SAFETY: NEON is baseline on aarch64. Each register k reads/writes
        // lanes 8k..8k+8 of 32-lane arrays (k < 4), so every access is in
        // bounds; vld1q/vst1q need no alignment.
        unsafe {
            for k in 0..4 {
                let a = vld1q_s16(self.0.as_ptr().add(8 * k));
                let b = vld1q_s16(rhs.0.as_ptr().add(8 * k));
                let lo = vmull_s16(vget_low_s16(a), vget_low_s16(b));
                let hi = vmull_high_s16(a, b);
                vst1q_s16(o.as_mut_ptr().add(8 * k), vshrn_high_n_s32::<16>(vshrn_n_s32::<16>(lo), hi));
            }
        }
        Self(o)
    }
}

#[cfg(target_arch = "aarch64")]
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

    /// The 32 bytes of `bytes`, sign-extended to `i16` (`sxtl` / `sxtl2`).
    #[inline(always)]
    fn sign_extend_i8(bytes: &[i8; 32]) -> Self {
        let mut out = [0i16; 32];
        for q in 0..2 {
            // SAFETY: NEON baseline. The load reads 16 bytes at `bytes[16q..]` (q < 2, 32 bytes);
            // the stores write 8 lanes each at `out[16q..]` and `out[16q + 8..]`.
            unsafe {
                let b = vld1q_s8(bytes.as_ptr().add(16 * q));
                vst1q_s16(out.as_mut_ptr().add(16 * q), vmovl_s8(vget_low_s8(b)));
                vst1q_s16(out.as_mut_ptr().add(16 * q + 8), vmovl_high_s8(b));
            }
        }
        Self(out)
    }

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
        let mut out = [0i8; 64];
        for (h, src) in [&self.0, &hi.0].into_iter().enumerate() {
            for j in 0..2 {
                // SAFETY: NEON baseline (`sqxtn` ×2). The loads read 8 i16 at `src[16j..16j + 16]`
                // (j < 2, 32 lanes); the store writes 16 bytes at `out[32h + 16j..]` (h, j < 2).
                unsafe {
                    let lo = vld1q_s16(src.as_ptr().add(16 * j));
                    let hi = vld1q_s16(src.as_ptr().add(16 * j + 8));
                    vst1q_s8(out.as_mut_ptr().add(32 * h + 16 * j), vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
                }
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
    pub fn narrow_saturating_u8(self, hi: Self) -> crate::simd::U8x64 {
        let mut out = [0u8; 64];
        for (h, src) in [&self.0, &hi.0].into_iter().enumerate() {
            for j in 0..2 {
                // SAFETY: as in `narrow_saturating_i8`; `sqxtun` saturates signed i16 to 0..=255.
                unsafe {
                    let lo = vld1q_s16(src.as_ptr().add(16 * j));
                    let hi = vld1q_s16(src.as_ptr().add(16 * j + 8));
                    vst1q_u8(out.as_mut_ptr().add(32 * h + 16 * j), vcombine_u8(vqmovun_s16(lo), vqmovun_s16(hi)));
                }
            }
        }
        crate::simd::U8x64::from_array(out)
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type i8x16 = I8x16;
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type u8x16 = U8x16;
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type i16x8 = I16x8;
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type i8x32 = I8x32;
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type i8x64 = I8x64;
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type i16x16 = I16x16;
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type i16x32 = I16x32;

// ============================================================================
// W1a SIMD primitives — NEON backend
// ============================================================================

// ── W1a-#1: I8x16::from_i4_packed_u64 + lane_i8 (NEON) ──────────────────────

#[cfg(target_arch = "aarch64")]
impl I8x16 {
    /// Unpack 16 signed i4 nibbles from a `u64` into 16 sign-extended `i8` lanes.
    ///
    /// Nibble layout: `lane[i] = sign_extend_i4((packed >> (4*i)) & 0xf)`.
    /// Values `0x0..=0x7` → `0..=7`; values `0x8..=0xf` → `-8..=-1`.
    ///
    /// On NEON this is implemented as a scalar loop (the shift+mask approach
    /// with `vshl_n_s8` would require byte-level load + nibble split across
    /// two registers, but the scalar approach is simpler and correct).
    ///
    /// # Example
    /// ```rust,ignore
    /// let neg = I8x16::from_i4_packed_u64(0xffff_ffff_ffff_ffff);
    /// assert_eq!(neg.lane_i8::<0>(), -1);
    /// ```
    #[inline(always)]
    pub fn from_i4_packed_u64(packed: u64) -> Self {
        let mut lanes = [0i8; 16];
        for i in 0..16 {
            let nibble = ((packed >> (4 * i)) & 0xf) as i8;
            lanes[i] = if nibble > 7 { nibble - 16 } else { nibble };
        }
        // SAFETY: vld1q_s8 loads 16 bytes from a valid aligned stack array.
        Self(unsafe { core::arch::aarch64::vld1q_s8(lanes.as_ptr()) })
    }

    /// Extract lane `N` as an `i8`.
    ///
    /// `N` must be in `0..16`.
    #[inline(always)]
    pub fn lane_i8<const N: usize>(self) -> i8 {
        self.to_array()[N]
    }

    // ── W1a-#2: saturating_abs (NEON) ────────────────────────────────────────

    /// Lane-wise saturating absolute value.
    ///
    /// `saturating_abs(i8::MIN) == i8::MAX` (127).  Uses NEON `vqabsq_s8`
    /// which is hardware-saturating (the `q` suffix denotes saturating
    /// semantics), unlike `vabsq_s8` which wraps.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = I8x16::splat(i8::MIN);
    /// assert!(v.saturating_abs().to_array().iter().all(|&x| x == i8::MAX));
    /// ```
    #[inline(always)]
    pub fn saturating_abs(self) -> Self {
        // SAFETY: vqabsq_s8 is available on all aarch64 targets; it is a
        // saturating absolute value — `vqabsq_s8(int8x16_t(-128))` returns 127.
        Self(unsafe { core::arch::aarch64::vqabsq_s8(self.0) })
    }
}

// ── W1a-#2: I8x32::saturating_abs (NEON polyfill) ─────────────────────────────

/// `I8x32` on NEON is a scalar polyfill (neon_int_polyfill! array).
/// We add saturating_abs via the scalar path as there is no 256-bit NEON reg.
#[cfg(target_arch = "aarch64")]
impl I8x32 {
    /// Lane-wise saturating absolute value (scalar polyfill on NEON).
    ///
    /// `saturating_abs(i8::MIN) == i8::MAX`.  All 32 lanes processed via
    /// `i8::saturating_abs` in a fused loop.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = I8x32::splat(i8::MIN);
    /// assert!(v.saturating_abs().to_array().iter().all(|&x| x == i8::MAX));
    /// ```
    #[inline(always)]
    pub fn saturating_abs(self) -> Self {
        let mut o = [0i8; 32];
        for i in 0..32 {
            o[i] = self.0[i].saturating_abs();
        }
        Self(o)
    }
}

// ── W1a-#3: U16x8::gather_u16 + palette_lookup_u8x8 (NEON) ──────────────────

#[cfg(target_arch = "aarch64")]
impl U16x8 {
    /// Gather 8 `u16` values from `table` at the indices in `self`.
    ///
    /// NEON has no native gather instruction; this is a scalar loop over
    /// 8 lanes which is still significantly faster than a cache-miss-bound
    /// random-access loop in typical use because 8 sequential indirections
    /// fit in NEON register pressure.
    ///
    /// In debug builds panics if any index `>= table.len()`.  In release
    /// builds falls back to `table.get(i).copied().unwrap_or(0)`.
    ///
    /// # Example
    /// ```rust,ignore
    /// let table = [10u16, 20, 30, 40, 50, 60, 70, 80];
    /// let idx = U16x8::from_array([0, 2, 4, 6, 1, 3, 5, 7]);
    /// let result = U16x8::gather_u16(idx, &table);
    /// assert_eq!(result.to_array(), [10, 30, 50, 70, 20, 40, 60, 80]);
    /// ```
    #[inline(always)]
    pub fn gather_u16(indices: U16x8, table: &[u16]) -> Self {
        let idx = indices.to_array();
        #[cfg(debug_assertions)]
        for &i in &idx {
            assert!((i as usize) < table.len(), "gather_u16: index {} out of bounds (len={})", i, table.len());
        }
        let mut out = [0u16; 8];
        for k in 0..8 {
            out[k] = table.get(idx[k] as usize).copied().unwrap_or(0);
        }
        Self::from_array(out)
    }

    /// Extract lane `k` as a `u16`.
    #[inline(always)]
    pub fn lane(self, k: usize) -> u16 {
        self.to_array()[k]
    }
}

// ── W1a-#3: U8x8 + palette_lookup_u8x8 (NEON) ───────────────────────────────

/// 8-lane `u8` vector for the NEON backend (scalar-storage polyfill).
/// Used as the return type of `palette_lookup_u8x8`.
#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone, PartialEq)]
#[repr(align(8))]
pub struct U8x8(pub [u8; 8]);

#[cfg(target_arch = "aarch64")]
impl U8x8 {
    pub const LANES: usize = 8;

    /// Broadcast a single `u8` to all 8 lanes.
    #[inline(always)]
    pub fn splat(v: u8) -> Self {
        Self([v; 8])
    }

    /// Load from a fixed-size array.
    #[inline(always)]
    pub fn from_array(arr: [u8; 8]) -> Self {
        Self(arr)
    }

    /// Extract all 8 lanes as an array.
    #[inline(always)]
    pub fn to_array(self) -> [u8; 8] {
        self.0
    }
}

#[cfg(target_arch = "aarch64")]
impl core::fmt::Debug for U8x8 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "U8x8({:?})", &self.0[..])
    }
}

/// Look up 8 bytes from a `u8` LUT by `u16` indices (NEON backend).
///
/// Scalar loop over 8 lanes (NEON has no native gather).
///
/// Bounds: panics in debug if any index `>= lut.len()`; returns 0 safely in
/// release for out-of-range indices.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn palette_lookup_u8x8(idx_v: U16x8, lut: &[u8]) -> U8x8 {
    let idx = idx_v.to_array();
    #[cfg(debug_assertions)]
    for &i in &idx {
        assert!((i as usize) < lut.len(), "palette_lookup_u8x8: index {} OOB (len={})", i, lut.len());
    }
    let mut out = [0u8; 8];
    for k in 0..8 {
        out[k] = lut.get(idx[k] as usize).copied().unwrap_or(0);
    }
    U8x8(out)
}

// ── W1a-#4: prefetch_read_t0/t1/t2 (NEON / aarch64) ──────────────────────────

/// Hint that `ptr` will be read soon; load into L1 (T0) cache.
///
/// On aarch64 emits `prfm pldl1keep, [ptr]` via inline asm.  `ptr` may be
/// invalid (unmapped): the PRFM instruction is a hint that the CPU can silently
/// drop per the ARM architecture reference.  No assertion is made.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn prefetch_read_t0(ptr: *const u8) {
    // SAFETY: PRFM is a hint instruction; an invalid ptr simply makes the
    // prefetch a no-op.  The pointer is never dereferenced.
    // UNVERIFIED: inline asm syntax for `prfm` on Rust stable 1.94 aarch64 —
    // believed correct per ARM ISA but not verified against an aarch64 builder.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly),
        );
    }
}

/// Hint to load into L2 (T1) cache on aarch64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn prefetch_read_t1(ptr: *const u8) {
    // SAFETY: same as prefetch_read_t0 — PRFM hint, no fault on invalid ptr.
    // UNVERIFIED: pldl2keep is the correct ARM PRFM operand for L2 hint.
    unsafe {
        core::arch::asm!(
            "prfm pldl2keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly),
        );
    }
}

/// Hint to load into L3 (T2) cache on aarch64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn prefetch_read_t2(ptr: *const u8) {
    // SAFETY: same as prefetch_read_t0 — PRFM hint, no fault on invalid ptr.
    // UNVERIFIED: pldl3keep is the correct ARM PRFM operand for L3 hint.
    unsafe {
        core::arch::asm!(
            "prfm pldl3keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly),
        );
    }
}

// ── W1a-#5: U64x8 / U64x4 popcnt (NEON) ──────────────────────────────────────
// The NEON aarch64_simd::U64x8 is actually re-exported from simd_scalar.rs
// (see `pub use crate::simd::scalar::{…U64x8}`).  popcnt / xor_popcount are
// added to the scalar U64x8 in simd_scalar.rs and are thereby visible through
// both x86_64 and aarch64 dispatch paths.
//
// U64x4 on the NEON backend is also the scalar polyfill (neon_int_polyfill!).
// Its popcnt is also in simd_scalar.rs for the same reason.

// ── W1a-#1: batch_packed_i4_16 (NEON backend) ────────────────────────────────

/// Closure-parameterised batch over packed i4 data (NEON backend).
///
/// See the x86_64 version in `simd_avx512.rs` for full documentation.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn batch_packed_i4_16<E, F>(packed: &[u64], aux: &[i8], out: &mut [E], f: F)
where
    F: Fn(I8x16, i8) -> E + Sync + Send,
    E: Copy,
{
    assert_eq!(packed.len(), aux.len(), "batch_packed_i4_16: packed and aux must be same length");
    let n = packed.len().min(out.len());
    for i in 0..n {
        let lanes = I8x16::from_i4_packed_u64(packed[i]);
        out[i] = f(lanes, aux[i]);
    }
}

// ── Aliases ──────────────────────────────────────────────────────────────────
#[cfg(target_arch = "aarch64")]
#[allow(non_camel_case_types)]
pub type u8x8 = U8x8;

// ═══════════════════════════════════════════════════════════════════════════
// Tests (run on x86 as compile-check, actual NEON tests need aarch64)
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_scalar_roundtrip() {
        let values: &[f32] = &[0.0, 1.0, -1.0, 0.5, 65504.0, -0.00006103515625];
        for &v in values {
            let h = f32_to_f16_scalar(v);
            let back = f16_to_f32_scalar(h);
            let err = (v - back).abs() / v.abs().max(1e-10);
            assert!(err < 0.01 || v == 0.0, "f16 roundtrip failed for {}: got {}, err={:.4}", v, back, err);
        }
    }

    #[test]
    fn f16_scalar_special_values() {
        // Zero
        assert_eq!(f16_to_f32_scalar(0x0000), 0.0);
        // Negative zero
        assert_eq!(f16_to_f32_scalar(0x8000), -0.0);
        // Inf
        assert!(f16_to_f32_scalar(0x7C00).is_infinite());
        // NaN
        assert!(f16_to_f32_scalar(0x7C01).is_nan());
        // One
        let one = f32_to_f16_scalar(1.0);
        assert_eq!(one, 0x3C00);
    }

    #[test]
    fn f16_batch_matches_scalar() {
        let input: Vec<u16> = (0..100)
            .map(|i| f32_to_f16_scalar(i as f32 * 0.1 - 5.0))
            .collect();
        let mut batch_out = vec![0.0f32; 100];
        f16_to_f32_batch(&input, &mut batch_out);

        for (i, &h) in input.iter().enumerate() {
            let scalar = f16_to_f32_scalar(h);
            assert_eq!(
                batch_out[i], scalar,
                "batch/scalar mismatch at {}: batch={} scalar={}",
                i, batch_out[i], scalar
            );
        }
    }

    #[test]
    fn f32_to_f16_batch_roundtrip() {
        let input: Vec<f32> = (0..50).map(|i| i as f32 * 0.5 - 12.5).collect();
        let mut f16_out = vec![0u16; 50];
        let mut f32_back = vec![0.0f32; 50];

        f32_to_f16_batch(&input, &mut f16_out);
        f16_to_f32_batch(&f16_out, &mut f32_back);

        for i in 0..50 {
            let err = (input[i] - f32_back[i]).abs();
            // f16 has ~3 decimal digits of precision
            assert!(
                err < 0.1 || input[i].abs() < 0.001,
                "roundtrip error at {}: {} → {} → {}, err={}",
                i,
                input[i],
                f16_out[i],
                f32_back[i],
                err
            );
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Native U64x8 / I32x16 — the two lane types the mask family rides
// (2026-09-13, PR #306 five-flavour audit)
// ═══════════════════════════════════════════════════════════════════════════
//
// `simd_masking_ops` builds every bulk mask op (`mask_and/or/xor/andnot`,
// `mask_ternlog`) on `U64x8` and the whole signed-compare family
// (`gt/lt/ge/le_i32_to_mask`) on `I32x16::gt_bitmask`. Until this section
// both types were re-exported from the SCALAR backend on aarch64, so the mask
// lane ran per-element loops on ARM while only the `U32x16` paths reached
// NEON. Same fan-out shape as `U32x16`: four 128-bit quads, every op applied
// per quad with the NEON intrinsic, ONE narrow `unsafe` per method at the
// intrinsic boundary (the cfg-selected backend file is the capability proof;
// no `#[target_feature]` — operator ruling). Surface = the scalar backend's
// `impl_int_type!` set plus its `U64x8` / `I32x16` extras, signature for
// signature, so nothing that compiled against the scalar re-export changes.

/// 8×u64 backed by 4× NEON `uint64x2_t` (`[U64x2; 4]`). The packed-mask word
/// lane: `& | ^ !`, `andnot`, `ternlog`, rotates, `popcnt`.
#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(align(64))]
pub struct U64x8(pub [U64x2; 4]);

#[cfg(target_arch = "aarch64")]
impl Default for U64x8 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0)
    }
}

#[cfg(target_arch = "aarch64")]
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
    pub fn sum8_u8_add_masked(self, a: crate::simd::U8x64, keep: u64) -> Self {
        let spread = crate::simd_masking_ops::mask_byte_spread(keep);
        let a = a.to_array();
        let mut out = self.0;
        for (q, lane) in out.iter_mut().enumerate() {
            // SAFETY: NEON baseline. Each load touches 16 bytes at offset 16*q of a 64-byte
            // array (`spread` is `[u64; 8]`, 64 bytes), q < 4. Byte `i` of `spread` repeats
            // mask byte `i / 8`; `vtst` against `BIT_IN_BYTE` gives 0xFF exactly where bit `i`
            // of `keep` is set. The three pairwise widening adds sum bytes 0..8 and 8..16 of
            // the quarter into the two `u64` lanes `2q`, `2q + 1`.
            unsafe {
                let bit = vreinterpretq_u8_u64(vdupq_n_u64(crate::simd_masking_ops::BIT_IN_BYTE));
                let m = vtstq_u8(vld1q_u8((spread.as_ptr() as *const u8).add(16 * q)), bit);
                let kept = vandq_u8(vld1q_u8(a.as_ptr().add(16 * q)), m);
                let sums = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(kept)));
                *lane = U64x2(vaddq_u64(lane.0, sums));
            }
        }
        Self(out)
    }
}

#[cfg(target_arch = "aarch64")]
impl U64x8 {
    pub const LANES: usize = 8;

    /// Broadcast `v` to all 8 lanes (`vdupq_n_u64` ×4).
    #[inline(always)]
    pub fn splat(v: u64) -> Self {
        Self([U64x2::splat(v); 4])
    }

    /// All-zero lanes.
    #[inline(always)]
    pub fn zero() -> Self {
        Self::splat(0)
    }

    /// Load the first 8 elements of `s` (`vld1q_u64` ×4). Panics if `s.len() < 8`.
    #[inline(always)]
    pub fn from_slice(s: &[u64]) -> Self {
        assert!(s.len() >= 8);
        Self([
            U64x2::from_slice(&s[0..2]),
            U64x2::from_slice(&s[2..4]),
            U64x2::from_slice(&s[4..6]),
            U64x2::from_slice(&s[6..8]),
        ])
    }

    /// Load from an array (`vld1q_u64` ×4).
    #[inline(always)]
    pub fn from_array(arr: [u64; 8]) -> Self {
        Self::from_slice(&arr)
    }

    /// Store to an array (`vst1q_u64` ×4).
    #[inline(always)]
    pub fn to_array(self) -> [u64; 8] {
        let mut arr = [0u64; 8];
        self.copy_to_slice(&mut arr);
        arr
    }

    /// Store the 8 lanes into the front of `s` (`vst1q_u64` ×4). Panics if `s.len() < 8`.
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u64]) {
        assert!(s.len() >= 8);
        self.0[0].copy_to_slice(&mut s[0..2]);
        self.0[1].copy_to_slice(&mut s[2..4]);
        self.0[2].copy_to_slice(&mut s[4..6]);
        self.0[3].copy_to_slice(&mut s[6..8]);
    }

    /// Wrapping horizontal sum of all 8 lanes (`vaddvq_u64` per quad).
    #[inline(always)]
    pub fn reduce_sum(self) -> u64 {
        // SAFETY: NEON baseline; register reductions on values already in uint64x2_t.
        let q: [u64; 4] = unsafe {
            [vaddvq_u64(self.0[0].0), vaddvq_u64(self.0[1].0), vaddvq_u64(self.0[2].0), vaddvq_u64(self.0[3].0)]
        };
        q[0].wrapping_add(q[1])
            .wrapping_add(q[2])
            .wrapping_add(q[3])
    }

    /// Lane-wise left-rotate by `n` bits. `n` is taken mod 64. Two `vshlq_u64`
    /// (a negative shift count is a right shift on NEON) and one `vorrq_u64`
    /// per quad.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        let n = n % 64;
        if n == 0 {
            return self;
        }
        // SAFETY: NEON baseline; pure register ops on uint64x2_t.
        Self(core::array::from_fn(|p| unsafe {
            let l = vshlq_u64(self.0[p].0, vdupq_n_s64(n as i64));
            let r = vshlq_u64(self.0[p].0, vdupq_n_s64(n as i64 - 64));
            U64x2(vorrq_u64(l, r))
        }))
    }

    /// Lane-wise right-rotate by `n` bits — BLAKE2b's direction.
    /// `rotr(n) == rotl(64 - n)` exactly.
    #[inline(always)]
    pub fn rotate_right(self, n: u32) -> Self {
        let n = n % 64;
        if n == 0 {
            return self;
        }
        self.rotate_left(64 - n)
    }

    /// Lane-wise `lo32(self) × lo32(rhs)` as an exact `u64` — the widening
    /// 32×32→64 multiply. Per quad: `vmovn_u64` keeps the low 32 bits of each
    /// lane, then `vmull_u32` (`UMULL`) widens the product back to 64 bits.
    /// The high 32 bits of every input lane are ignored; the product cannot
    /// overflow. argon2's BlaMka multiply — written explicitly because LLVM
    /// left the portable form as scalar `madd` inside BlaMka's add chain on
    /// aarch64.
    #[inline(always)]
    pub fn mul_lo32(self, rhs: Self) -> Self {
        // SAFETY: NEON baseline; pure register ops on uint64x2_t / uint32x2_t.
        Self(core::array::from_fn(|p| unsafe { U64x2(vmull_u32(vmovn_u64(self.0[p].0), vmovn_u64(rhs.0[p].0))) }))
    }

    /// 8×8 transpose of `u64` words across eight registers:
    /// `out[i]` lane `j` == `rows[j]` lane `i`.
    ///
    /// This is a *physical* cross-lane move, for the case where a lane-wise
    /// consumer genuinely needs the other orientation (argon2's row pass →
    /// column pass: a column `G` reads words that live in eight different
    /// lanes). Where a consumer can read the other orientation by index
    /// instead, prefer that; this is the materialization step, not the model.
    ///
    /// 32 `vtrn1q`/`vtrn2q`, one per output pair.
    #[inline(always)]
    pub fn transpose8(rows: [Self; 8]) -> [Self; 8] {
        // Each register is four `U64x2` pairs, so the 8×8 is a 4×4 grid of
        // 2×2 blocks. Block (bi, bj) = pair bj of rows 2bi, 2bi+1; transposed
        // with `vtrn1q`/`vtrn2q`, it becomes pair bi of rows 2bj, 2bj+1. Moving
        // whole blocks is only a choice of destination.
        core::array::from_fn(|i| {
            let (bj, odd) = (i / 2, i % 2 == 1);
            Self(core::array::from_fn(|bi| {
                let (x, y) = (rows[2 * bi].0[bj].0, rows[2 * bi + 1].0[bj].0);
                // SAFETY: NEON baseline; pure register ops on uint64x2_t.
                U64x2(unsafe {
                    if odd {
                        vtrn2q_u64(x, y)
                    } else {
                        vtrn1q_u64(x, y)
                    }
                })
            }))
        })
    }

    /// Lane-wise population count: `vcntq_u8` on the bytes, then the
    /// `vpaddlq_u8 → vpaddlq_u16 → vpaddlq_u32` widening-add ladder back to
    /// one count per u64 lane (0..=64).
    #[inline(always)]
    pub fn popcnt(self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| unsafe {
            let bytes = vcntq_u8(vreinterpretq_u8_u64(self.0[p].0));
            U64x2(vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(bytes))))
        }))
    }

    /// XOR two vectors lane-wise, popcount each lane, sum all 8 lanes — the
    /// Hamming distance of 512 bits.
    #[inline(always)]
    pub fn xor_popcount(self, other: Self) -> u64 {
        (self ^ other).popcnt().reduce_sum()
    }

    /// Set difference: `self & !other` (`vbicq_u64` — note the intrinsic's
    /// operand order IS `a & !b`, unlike Intel's `andnot`). Same direction as
    /// every other backend.
    #[inline(always)]
    pub fn andnot(self, other: Self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| U64x2(unsafe { vbicq_u64(self.0[p].0, other.0[p].0) })))
    }

    /// Any 3-input boolean function of `self`, `b` and `c`, selected by the
    /// const truth-table immediate `IMM` — Intel's VPTERNLOG convention
    /// (`index = (self << 2) | (b << 1) | c`, result bit = `(IMM >> index) & 1`),
    /// matched exactly by every backend. Only `0..=255` is legal (compile-time
    /// assert). Named immediates: `crate::simd::ternlog`. The body is
    /// generated (`tools/gen_ternlog_bodies.py`): a Shannon-expanded ladder in
    /// `vandq/vorrq/veorq/vbicq_u64` per quad.
    #[inline(always)]
    pub fn ternlog<const IMM: i32>(self, b: Self, c: Self) -> Self {
        const { assert!(IMM >= 0 && IMM <= 255, "ternlog IMM is an 8-bit truth table") }
        // GENERATED lowering (tools/gen_ternlog_bodies.py), per 128-bit quad (NEON).
        Self(core::array::from_fn(|p| {
            let (x, y, z) = (self.0[p].0, b.0[p].0, c.0[p].0);
            let t0: u8 = ((IMM & 1) | ((IMM >> 1) & 2) | ((IMM >> 2) & 4) | ((IMM >> 3) & 8)) as u8;
            let t1: u8 = (((IMM >> 1) & 1) | ((IMM >> 2) & 2) | ((IMM >> 3) & 4) | ((IMM >> 4) & 8)) as u8;
            // SAFETY: NEON is a baseline feature of every aarch64 target this module compiles
            // for; these are pure register operations on values already in `uint64x2_t`.
            U64x2(unsafe {
                if t0 == t1 {
                    ternlog_two_input_u64x2(t0, x, y)
                } else if t0 == 0 {
                    vandq_u64(z, ternlog_two_input_u64x2(t1, x, y))
                } else if t1 == 0 {
                    vbicq_u64(ternlog_two_input_u64x2(t0, x, y), z)
                } else if t1 == (t0 ^ 0xF) {
                    veorq_u64(z, ternlog_two_input_u64x2(t0, x, y))
                } else if t0 == 0xF {
                    vorrq_u64(veorq_u64(z, vdupq_n_u64(!0)), ternlog_two_input_u64x2(t1, x, y))
                } else if t1 == 0xF {
                    vorrq_u64(z, ternlog_two_input_u64x2(t0, x, y))
                } else {
                    vorrq_u64(
                        vbicq_u64(ternlog_two_input_u64x2(t0, x, y), z),
                        vandq_u64(ternlog_two_input_u64x2(t1, x, y), z),
                    )
                }
            })
        }))
    }

    /// Lane-wise equality as a packed 8-bit bitmask, bit `i` set iff
    /// `self.lane(i) == other.lane(i)` (LSB-first — lane `0` is bit `0` —
    /// same convention as `U32x16::eq_bitmask` / `I32x16::gt_bitmask`
    /// elsewhere in this file, and matching the scalar backend's
    /// `U64x8::cmpeq_mask` oracle bit-for-bit).
    ///
    /// Composed from four `U64x2::cmpeq_mask` calls, one per fanned-out
    /// register: group `p` (lanes `2p` and `2p+1`) occupies bits `2p..2p+2`
    /// of the result. `U64x8` is four independent `uint64x2_t` registers
    /// with no single 8-lane NEON compare to reduce in one step, so this
    /// composes four already-correct 2-lane masks rather than reinventing
    /// the reduction at 8-lane width; `U64x2::cmpeq_mask`'s own doc comment
    /// is what guarantees its upper 6 bits are zero, which is what makes
    /// this OR-shift safe against corrupting a neighbouring group.
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u8 {
        let mut m = 0u8;
        for p in 0..4 {
            m |= self.0[p].cmpeq_mask(other.0[p]) << (2 * p);
        }
        m
    }

    /// Lane-wise **unsigned** greater-than as a packed 8-bit bitmask. Same
    /// group-of-2 composition and bit convention as `cmpeq_mask` above.
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u8 {
        let mut m = 0u8;
        for p in 0..4 {
            m |= self.0[p].cmpgt_mask(other.0[p]) << (2 * p);
        }
        m
    }
}

#[cfg(target_arch = "aarch64")]
impl core::ops::Add for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        Self(core::array::from_fn(|p| self.0[p].add(r.0[p])))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::Sub for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        Self(core::array::from_fn(|p| self.0[p].sub(r.0[p])))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::AddAssign for U64x8 {
    #[inline(always)]
    fn add_assign(&mut self, r: Self) {
        *self = *self + r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::SubAssign for U64x8 {
    #[inline(always)]
    fn sub_assign(&mut self, r: Self) {
        *self = *self - r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitAnd for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, r: Self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| U64x2(unsafe { vandq_u64(self.0[p].0, r.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitOr for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, r: Self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| U64x2(unsafe { vorrq_u64(self.0[p].0, r.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitXor for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, r: Self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| U64x2(unsafe { veorq_u64(self.0[p].0, r.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitAndAssign for U64x8 {
    #[inline(always)]
    fn bitand_assign(&mut self, r: Self) {
        *self = *self & r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitOrAssign for U64x8 {
    #[inline(always)]
    fn bitor_assign(&mut self, r: Self) {
        *self = *self | r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitXorAssign for U64x8 {
    #[inline(always)]
    fn bitxor_assign(&mut self, r: Self) {
        *self = *self ^ r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::Not for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        // SAFETY: NEON baseline; `vmvnq_u32` on the same 128 bits reinterpreted.
        Self(core::array::from_fn(|p| {
            U64x2(unsafe { vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(self.0[p].0))) })
        }))
    }
}
/// Lane-wise `self << rhs` for `U32x16` (per-lane counts below 32).
#[cfg(target_arch = "aarch64")]
impl core::ops::Shl<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, r: Self) -> Self {
        debug_assert!(r.to_array().iter().all(|&n| n < 32), "U32x16 shift counts are a caller contract: < 32");
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| U32x4(unsafe { vshlq_u32(self.0[p].0, vreinterpretq_s32_u32(r.0[p].0)) })))
    }
}
/// Lane-wise `self >> rhs` for `U32x16` (`vshlq_u32` with negated counts).
#[cfg(target_arch = "aarch64")]
impl core::ops::Shr<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, r: Self) -> Self {
        debug_assert!(r.to_array().iter().all(|&n| n < 32), "U32x16 shift counts are a caller contract: < 32");
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| {
            U32x4(unsafe { vshlq_u32(self.0[p].0, vnegq_s32(vreinterpretq_s32_u32(r.0[p].0))) })
        }))
    }
}
/// Lane-wise `self << rhs` (per-lane counts; a count of 64 or more yields 0,
/// which is what the shift instruction does — the scalar backend's `<<`
/// panics there in debug builds, so callers already stay inside `0..64`).
#[cfg(target_arch = "aarch64")]
impl core::ops::Shl<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, r: Self) -> Self {
        debug_assert!(r.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| U64x2(unsafe { vshlq_u64(self.0[p].0, vreinterpretq_s64_u64(r.0[p].0)) })))
    }
}
/// Lane-wise `self >> rhs` (`vshlq_u64` with negated counts).
#[cfg(target_arch = "aarch64")]
impl core::ops::Shr<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, r: Self) -> Self {
        debug_assert!(r.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| {
            U64x2(unsafe { vshlq_u64(self.0[p].0, vnegq_s64(vreinterpretq_s64_u64(r.0[p].0))) })
        }))
    }
}
#[cfg(target_arch = "aarch64")]
impl PartialEq for U64x8 {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        // SAFETY: NEON baseline; `vceqq_u64` then an all-lanes check via the u32 min.
        (0..4).all(|p| unsafe { vminvq_u32(vreinterpretq_u32_u64(vceqq_u64(self.0[p].0, other.0[p].0))) == u32::MAX })
    }
}
#[cfg(target_arch = "aarch64")]
impl core::fmt::Debug for U64x8 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "U64x8({:?})", self.to_array())
    }
}

/// 16×i32 backed by 4× NEON `int32x4_t` (`[I32x4; 4]`). The signed-compare
/// lane: `gt_bitmask` / `cmpge_zero_mask` are `vcgtq_s32` / `vcgezq_s32` with a
/// vector bit-pack (no per-lane loop).
#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(align(64))]
pub struct I32x16(pub [I32x4; 4]);

#[cfg(target_arch = "aarch64")]
impl Default for I32x16 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0)
    }
}

/// Pack a per-lane all-ones/all-zeros `uint32x4_t` compare result into a 4-bit
/// mask, bit `i` = lane `i`: AND with `[1, 2, 4, 8]`, horizontal add.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn quad_mask4(cmp: uint32x4_t) -> u16 {
    const WEIGHTS: [u32; 4] = [1, 2, 4, 8];
    // SAFETY: NEON baseline. The one memory access is `vld1q_u32` of
    // `WEIGHTS`, a `const [u32; 4]` — 16 readable, 4-byte-aligned bytes, which
    // is all `vld1q_u32` requires; the rest is register-only.
    unsafe { vaddvq_u32(vandq_u32(cmp, vld1q_u32(WEIGHTS.as_ptr()))) as u16 }
}

/// gemmlowp NEON `RoundingDivideByPOT` on one quad, per-lane exponent: a rounding right shift
/// (`srshl` by `-e`, ties up) preceded by a `-1` fix-up on negative lanes (`x & -e` has its sign
/// bit set iff `x < 0 && e > 0`), which turns ties-up into ties-away-from-zero. Equals the scalar
/// `(x >> e) + (rem > thr)`: with `x = k*2^e + rem`, the fixed-up form is
/// `k + [rem - 1 + 2^(e-1) >= 2^e]` for `x < 0` and `k + [rem + 2^(e-1) >= 2^e]` otherwise.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn rdpot_quad(x: int32x4_t, e: int32x4_t) -> int32x4_t {
    // SAFETY: NEON baseline; pure register ops (`srshl` defines every shift count).
    unsafe {
        let neg = vnegq_s32(e);
        let fixup = vshrq_n_s32::<31>(vandq_s32(x, neg));
        vrshlq_s32(vqaddq_s32(x, fixup), neg)
    }
}

#[cfg(target_arch = "aarch64")]
impl I32x16 {
    pub const LANES: usize = 16;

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
    pub fn dot4_u8_i8_add(self, a: crate::simd::U8x64, b: crate::simd::I8x64) -> Self {
        let (a, b) = (a.to_array(), b.to_array());
        let mut out = self.0;
        for (q, quad) in out.iter_mut().enumerate() {
            // SAFETY: NEON baseline. The two loads read 16 bytes at offset 16*q of 64-byte
            // arrays, q < 4; the rest is register-only. Bytes are widened to 16 bits
            // (zero-extended for `a`, sign-extended for `b`), multiplied exactly into i32,
            // and pairwise-added twice so lane j holds the sum of bytes 4j..4j+4.
            unsafe {
                let av = vld1q_u8(a.as_ptr().add(16 * q));
                let bv = vld1q_s8(b.as_ptr().add(16 * q));
                let a_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(av)));
                let a_hi = vreinterpretq_s16_u16(vmovl_high_u8(av));
                let (b_lo, b_hi) = (vmovl_s8(vget_low_s8(bv)), vmovl_high_s8(bv));
                let p01 = vpaddq_s32(vmull_s16(vget_low_s16(a_lo), vget_low_s16(b_lo)), vmull_high_s16(a_lo, b_lo));
                let p23 = vpaddq_s32(vmull_s16(vget_low_s16(a_hi), vget_low_s16(b_hi)), vmull_high_s16(a_hi, b_hi));
                quad.0 = vaddq_s32(quad.0, vpaddq_s32(p01, p23));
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
    pub fn dot4_u8_i8_add_masked(self, a: crate::simd::U8x64, keep: u64, b: crate::simd::I8x64) -> Self {
        let spread = crate::simd_masking_ops::mask_byte_spread(keep);
        let mut kept = a.to_array();
        for q in 0..4 {
            // SAFETY: NEON baseline. Each load and store touches 16 bytes at offset 16*q of
            // a 64-byte array (`spread` is `[u64; 8]`, 64 bytes), q < 4. Byte `i` of `spread`
            // repeats mask byte `i / 8`; `vtst` against `BIT_IN_BYTE` gives 0xFF exactly
            // where bit `i` of `keep` is set.
            unsafe {
                let bit = vreinterpretq_u8_u64(vdupq_n_u64(crate::simd_masking_ops::BIT_IN_BYTE));
                let m = vtstq_u8(vld1q_u8((spread.as_ptr() as *const u8).add(16 * q)), bit);
                let p = kept.as_mut_ptr().add(16 * q);
                vst1q_u8(p, vandq_u8(vld1q_u8(p), m));
            }
        }
        self.dot4_u8_i8_add(crate::simd::U8x64::from_array(kept), b)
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
        // SAFETY: NEON baseline; pure register ops. `sqrdmulh` is exactly this operation
        // (round-half-up of `2ab / 2^32`, `MIN*MIN` saturating to `MAX`).
        Self(core::array::from_fn(|p| I32x4(unsafe { vqrdmulhq_s32(self.0[p].0, b.0[p].0) })))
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
        Self(core::array::from_fn(|p| I32x4(rdpot_quad(self.0[p].0, exponent.0[p].0))))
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
        Self(core::array::from_fn(|p| {
            // SAFETY: NEON baseline; pure register ops (`sshl` by a non-negative count wraps,
            // like the scalar `wrapping_mul(1 << left)`).
            I32x4(unsafe {
                let zero = vdupq_n_s32(0);
                let s = shift.0[p].0;
                let left = vmaxq_s32(s, zero);
                let right = vmaxq_s32(vnegq_s32(s), zero);
                let xs = vshlq_s32(self.0[p].0, left);
                rdpot_quad(vqrdmulhq_s32(xs, multiplier.0[p].0), right)
            })
        }))
    }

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
        let q = [self.0[0].0, self.0[1].0, self.0[2].0, self.0[3].0, hi.0[0].0, hi.0[1].0, hi.0[2].0, hi.0[3].0];
        let mut out = [0i16; 32];
        for k in 0..4 {
            // SAFETY: NEON baseline (`sqxtn` ×2); the store writes 8 i16 at `out[8k..8k + 8]`,
            // in bounds for k < 4.
            unsafe {
                vst1q_s16(out.as_mut_ptr().add(8 * k), vcombine_s16(vqmovn_s32(q[2 * k]), vqmovn_s32(q[2 * k + 1])))
            };
        }
        I16x32(out)
    }

    /// Broadcast (`vdupq_n_s32` ×4).
    #[inline(always)]
    pub fn splat(v: i32) -> Self {
        Self([I32x4::splat(v); 4])
    }

    /// All-zero lanes.
    #[inline(always)]
    pub fn zero() -> Self {
        Self::splat(0)
    }

    /// Load the first 16 elements of `s` (`vld1q_s32` ×4). Panics if `s.len() < 16`.
    #[inline(always)]
    pub fn from_slice(s: &[i32]) -> Self {
        assert!(s.len() >= 16);
        Self([
            I32x4::from_slice(&s[0..4]),
            I32x4::from_slice(&s[4..8]),
            I32x4::from_slice(&s[8..12]),
            I32x4::from_slice(&s[12..16]),
        ])
    }

    /// Load from an array (`vld1q_s32` ×4).
    #[inline(always)]
    pub fn from_array(arr: [i32; 16]) -> Self {
        Self::from_slice(&arr)
    }

    /// Store to an array (`vst1q_s32` ×4).
    #[inline(always)]
    pub fn to_array(self) -> [i32; 16] {
        let mut arr = [0i32; 16];
        self.copy_to_slice(&mut arr);
        arr
    }

    /// Store the 16 lanes into the front of `s`. Panics if `s.len() < 16`.
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i32]) {
        assert!(s.len() >= 16);
        self.0[0].copy_to_slice(&mut s[0..4]);
        self.0[1].copy_to_slice(&mut s[4..8]);
        self.0[2].copy_to_slice(&mut s[8..12]);
        self.0[3].copy_to_slice(&mut s[12..16]);
    }

    /// Wrapping horizontal sum (`vaddvq_s32` per quad).
    #[inline(always)]
    pub fn reduce_sum(self) -> i32 {
        // SAFETY: NEON baseline; register reductions.
        let q: [i32; 4] = unsafe {
            [vaddvq_s32(self.0[0].0), vaddvq_s32(self.0[1].0), vaddvq_s32(self.0[2].0), vaddvq_s32(self.0[3].0)]
        };
        q[0].wrapping_add(q[1])
            .wrapping_add(q[2])
            .wrapping_add(q[3])
    }

    /// Minimum over all 16 lanes (`vminq_s32` tree, then `vminvq_s32`).
    #[inline(always)]
    pub fn reduce_min(self) -> i32 {
        // SAFETY: NEON baseline; pure register ops.
        unsafe {
            let m = vminq_s32(vminq_s32(self.0[0].0, self.0[1].0), vminq_s32(self.0[2].0, self.0[3].0));
            vminvq_s32(m)
        }
    }

    /// Maximum over all 16 lanes (`vmaxq_s32` tree, then `vmaxvq_s32`).
    #[inline(always)]
    pub fn reduce_max(self) -> i32 {
        // SAFETY: NEON baseline; pure register ops.
        unsafe {
            let m = vmaxq_s32(vmaxq_s32(self.0[0].0, self.0[1].0), vmaxq_s32(self.0[2].0, self.0[3].0));
            vmaxvq_s32(m)
        }
    }

    /// Lane-wise minimum (`vminq_s32`).
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(core::array::from_fn(|p| self.0[p].min(other.0[p])))
    }

    /// Lane-wise maximum (`vmaxq_s32`).
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(core::array::from_fn(|p| self.0[p].max(other.0[p])))
    }

    /// Lane-wise `i32 → f32` (`vcvtq_f32_s32` per quad) into the NEON `F32x16`.
    #[inline(always)]
    pub fn cast_f32(self) -> aarch64_simd::F32x16 {
        // SAFETY: NEON baseline; pure register ops.
        aarch64_simd::F32x16(core::array::from_fn(|p| unsafe { vcvtq_f32_s32(self.0[p].0) }))
    }

    /// Lane-wise absolute value (`vabsq_s32`; `i32::MIN` wraps to itself, the
    /// release-mode behaviour of the scalar backend).
    #[inline(always)]
    pub fn abs(self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| I32x4(unsafe { vabsq_s32(self.0[p].0) })))
    }

    /// Sign-extend the first 16 `i16` of `s` (`vld1_s16` + `vmovl_s16` per quad).
    /// Panics if `s.len() < 16`.
    #[inline(always)]
    pub fn from_i16_slice(s: &[i16]) -> Self {
        assert!(s.len() >= 16);
        // SAFETY: NEON baseline; `vld1_s16` reads 4 elements at an in-bounds
        // offset (length asserted above).
        Self(core::array::from_fn(|p| I32x4(unsafe { vmovl_s16(vld1_s16(s.as_ptr().add(4 * p))) })))
    }

    /// Truncate each lane to `i16` (`vmovn_s32` per quad; low 16 bits, like `as i16`).
    #[inline(always)]
    pub fn to_i16_array(self) -> [i16; 16] {
        let mut o = [0i16; 16];
        for p in 0..4 {
            // SAFETY: NEON baseline; store of 4 i16 at an in-bounds offset.
            unsafe { vst1_s16(o.as_mut_ptr().add(4 * p), vmovn_s32(self.0[p].0)) };
        }
        o
    }

    /// Bit `i` set iff lane `i >= 0` (`vcgezq_s32` + vector pack), LSB-first.
    #[inline(always)]
    pub fn cmpge_zero_mask(self) -> u16 {
        let mut m = 0u16;
        for p in 0..4 {
            // SAFETY: NEON baseline; pure register ops.
            m |= quad_mask4(unsafe { vcgezq_s32(self.0[p].0) }) << (4 * p);
        }
        m
    }

    /// Lane-wise **signed** greater-than as a packed 16-bit bitmask
    /// (`vcgtq_s32` + vector pack). Bit `i` set iff `self.lane(i) > other.lane(i)`,
    /// LSB-first; exact at `i32::MIN` / `i32::MAX`; signed, never bit-pattern.
    /// Agrees bit-for-bit with the scalar correctness anchor.
    #[inline(always)]
    pub fn gt_bitmask(self, other: Self) -> u16 {
        let mut m = 0u16;
        for p in 0..4 {
            // SAFETY: NEON baseline; pure register ops.
            m |= quad_mask4(unsafe { vcgtq_s32(self.0[p].0, other.0[p].0) }) << (4 * p);
        }
        m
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
    /// Each quad turns its 4 mask bits into all-ones lanes (`vtstq_s32`) and
    /// selects with `vbslq_s32`.
    #[inline(always)]
    pub fn mask_blend(mask: u16, a: Self, b: Self) -> Self {
        const BIT: [i32; 4] = [1, 2, 4, 8];
        Self(core::array::from_fn(|p| {
            // SAFETY: NEON baseline; `BIT` holds 4 i32, the load is in bounds;
            // the rest are register ops.
            I32x4(unsafe {
                let nib = vdupq_n_s32(((mask >> (4 * p)) & 0xF) as i32);
                vbslq_s32(vtstq_s32(nib, vld1q_s32(BIT.as_ptr())), b.0[p].0, a.0[p].0)
            })
        }))
    }
}

#[cfg(target_arch = "aarch64")]
impl core::ops::Add for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, r: Self) -> Self {
        Self(core::array::from_fn(|p| self.0[p].add(r.0[p])))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::Sub for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, r: Self) -> Self {
        Self(core::array::from_fn(|p| self.0[p].sub(r.0[p])))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::AddAssign for I32x16 {
    #[inline(always)]
    fn add_assign(&mut self, r: Self) {
        *self = *self + r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::SubAssign for I32x16 {
    #[inline(always)]
    fn sub_assign(&mut self, r: Self) {
        *self = *self - r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::Mul for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, r: Self) -> Self {
        // SAFETY: NEON baseline; `vmulq_s32` wraps, matching `wrapping_mul`.
        Self(core::array::from_fn(|p| I32x4(unsafe { vmulq_s32(self.0[p].0, r.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::MulAssign for I32x16 {
    #[inline(always)]
    fn mul_assign(&mut self, r: Self) {
        *self = *self * r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::Neg for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        // SAFETY: NEON baseline; `vnegq_s32` wraps at i32::MIN (release semantics).
        Self(core::array::from_fn(|p| I32x4(unsafe { vnegq_s32(self.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitAnd for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, r: Self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| I32x4(unsafe { vandq_s32(self.0[p].0, r.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitOr for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, r: Self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| I32x4(unsafe { vorrq_s32(self.0[p].0, r.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitXor for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, r: Self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| I32x4(unsafe { veorq_s32(self.0[p].0, r.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitAndAssign for I32x16 {
    #[inline(always)]
    fn bitand_assign(&mut self, r: Self) {
        *self = *self & r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitOrAssign for I32x16 {
    #[inline(always)]
    fn bitor_assign(&mut self, r: Self) {
        *self = *self | r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::BitXorAssign for I32x16 {
    #[inline(always)]
    fn bitxor_assign(&mut self, r: Self) {
        *self = *self ^ r;
    }
}
#[cfg(target_arch = "aarch64")]
impl core::ops::Not for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        // SAFETY: NEON baseline; pure register ops.
        Self(core::array::from_fn(|p| I32x4(unsafe { vmvnq_s32(self.0[p].0) })))
    }
}
#[cfg(target_arch = "aarch64")]
impl PartialEq for I32x16 {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        // SAFETY: NEON baseline; `vceqq_s32` then an all-lanes check.
        (0..4).all(|p| unsafe { vminvq_u32(vceqq_s32(self.0[p].0, other.0[p].0)) == u32::MAX })
    }
}
#[cfg(target_arch = "aarch64")]
impl core::fmt::Debug for I32x16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "I32x16({:?})", self.to_array())
    }
}

// GEN-TERNLOG-BEGIN (tools/gen_ternlog_bodies.py — regenerate, do not hand-edit)
/// GENERATED by `tools/gen_ternlog_bodies.py` — a 2-input Boolean function
/// by its 4-bit table (bit `k` = value at index `(a << 1) | b`), at most
/// two operations. `#[inline]` (not `always`): the 256-table test would
/// otherwise carry every arm's temporaries in one debug frame.
#[cfg(target_arch = "aarch64")]
#[inline]
fn ternlog_two_input_u32x4(t: u8, a: uint32x4_t, b: uint32x4_t) -> uint32x4_t {
    // SAFETY: NEON is a baseline feature of every aarch64 target this module compiles
    // for; these are pure register operations on values already in `uint32x4_t`.
    unsafe {
        match t & 0xF {
            0x0 => vdupq_n_u32(0),
            0x1 => vmvnq_u32(vorrq_u32(a, b)),
            0x2 => vandq_u32(vmvnq_u32(a), b),
            0x3 => vmvnq_u32(a),
            0x4 => vbicq_u32(a, b),
            0x5 => vmvnq_u32(b),
            0x6 => veorq_u32(a, b),
            0x7 => vmvnq_u32(vandq_u32(a, b)),
            0x8 => vandq_u32(a, b),
            0x9 => vmvnq_u32(veorq_u32(a, b)),
            0xa => b,
            0xb => vorrq_u32(vmvnq_u32(a), b),
            0xc => a,
            0xd => vorrq_u32(a, vmvnq_u32(b)),
            0xe => vorrq_u32(a, b),
            _ => vdupq_n_u32(!0),
        }
    }
}

/// GENERATED by `tools/gen_ternlog_bodies.py` — a 2-input Boolean function
/// by its 4-bit table (bit `k` = value at index `(a << 1) | b`), at most
/// two operations. `#[inline]` (not `always`): the 256-table test would
/// otherwise carry every arm's temporaries in one debug frame.
#[cfg(target_arch = "aarch64")]
#[inline]
fn ternlog_two_input_u64x2(t: u8, a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    // SAFETY: NEON is a baseline feature of every aarch64 target this module compiles
    // for; these are pure register operations on values already in `uint64x2_t`.
    unsafe {
        match t & 0xF {
            0x0 => vdupq_n_u64(0),
            0x1 => veorq_u64(vorrq_u64(a, b), vdupq_n_u64(!0)),
            0x2 => vandq_u64(veorq_u64(a, vdupq_n_u64(!0)), b),
            0x3 => veorq_u64(a, vdupq_n_u64(!0)),
            0x4 => vbicq_u64(a, b),
            0x5 => veorq_u64(b, vdupq_n_u64(!0)),
            0x6 => veorq_u64(a, b),
            0x7 => veorq_u64(vandq_u64(a, b), vdupq_n_u64(!0)),
            0x8 => vandq_u64(a, b),
            0x9 => veorq_u64(veorq_u64(a, b), vdupq_n_u64(!0)),
            0xa => b,
            0xb => vorrq_u64(veorq_u64(a, vdupq_n_u64(!0)), b),
            0xc => a,
            0xd => vorrq_u64(a, veorq_u64(b, vdupq_n_u64(!0))),
            0xe => vorrq_u64(a, b),
            _ => vdupq_n_u64(!0),
        }
    }
}
// GEN-TERNLOG-END
