//! SIMD polyfill — `crate::simd::F32x16` dispatches via `LazyLock<Tier>`.
//!
//! Same pattern as `backend/native.rs`: detect once, dispatch forever.
//! AVX-512 → AVX2 → Scalar. Consumer writes `crate::simd::F32x16`. Period.
//!
//! When `std::simd` stabilizes: swap this file. Zero consumer changes.
//!
//! The `Tier` above is runtime detection. The SIMD *types* are chosen at
//! compile time, one realization per build, from the target features:
//!
//! * x86_64 `avx512f`: `simd_avx512.rs`.
//! * x86_64 `avx2`, no `avx512f`: `simd_avx2.rs`. This arm is also what a
//!   baseline x86-64 build compiles, and `cpu_guard` refuses to start such a
//!   build on a CPU without AVX2.
//! * x86_64 `avx`, no `avx2`: `simd_avx.rs` (`.cargo/config-avx.toml`).
//! * x86_64 `sse4.2`, no `avx` (x86-64-v2, `.cargo/config-v2.toml`):
//!   `simd_scalar.rs`. The AVX2/AVX-512 types wrap 256/512-bit registers, so
//!   this arm uses plain arrays that LLVM compiles to SSE.
//! * aarch64: NEON; wasm32 with `simd128`: `simd_wasm.rs`; any other target:
//!   `simd_scalar.rs`. The `nightly-simd` feature replaces all of these with
//!   `core::simd` for validation only.
//!
//! The module `crate::simd_avx2` stays public on every x86_64 build,
//! including v2. Calling it directly on a CPU without AVX2 faults with
//! SIGILL, and on the v2 arm no startup check catches it. Use the types
//! re-exported from `crate::simd`.

#[cfg(feature = "std")]
use std::sync::LazyLock;

// On i686 / wasm32 / etc. only the `Scalar` variant is constructed —
// `detect_tier()`'s feature-detection blocks are `target_arch = "x86_64"`
// or `"aarch64"` gated, both false on i686. Without `dead_code` allowance
// the `-D warnings` build fails with `variants ... are never constructed`.
// Note: this `Tier` enum is *runtime* dispatch only. On `wasm32 +
// target_feature = "simd128"` the SIMD *types* are NOT scalar — they come
// from the compile-time `simd_wasm::wasm32_simd` v128 backend (re-exported
// below); `detect_tier()` simply has no wasm arm, so the runtime tier stays
// `Scalar`.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(u8)]
enum Tier {
    Avx512 = 1,
    Avx2 = 2,
    /// ARM NEON 128-bit + dotprod (Pi 5 / A76+). 4× int8 throughput.
    NeonDotProd = 3,
    /// ARM NEON 128-bit baseline (Pi 3/4 / A53/A72). Pure float SIMD.
    Neon = 4,
    Scalar = 5,
}

impl Tier {
    /// Inverse of `as u8` — used by the no_std `critical_section`
    /// polyfill below so we can stash a `Tier` into an `AtomicU8`.
    #[allow(dead_code)]
    #[inline(always)]
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Tier::Avx512,
            2 => Tier::Avx2,
            3 => Tier::NeonDotProd,
            4 => Tier::Neon,
            _ => Tier::Scalar,
        }
    }
}

/// Detect the best SIMD tier the current CPU supports.
///
/// Pulled out of the original `LazyLock::new` closure so it can be
/// reused by both the `std` and `no_std` cache implementations below.
#[allow(dead_code)]
fn detect_tier() -> Tier {
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx512f") {
            return Tier::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return Tier::Avx2;
        }
    }
    #[cfg(all(feature = "std", target_arch = "aarch64"))]
    {
        // NEON is mandatory on aarch64 — always available.
        // dotprod (ARMv8.2+) distinguishes Pi 5 from Pi 3/4.
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Tier::NeonDotProd;
        }
        return Tier::Neon;
    }
    #[cfg(all(not(feature = "std"), target_arch = "aarch64"))]
    {
        // No runtime feature detection available without std — fall back
        // to whatever the compile-time target features advertise.
        #[cfg(target_feature = "dotprod")]
        return Tier::NeonDotProd;
        #[cfg(not(target_feature = "dotprod"))]
        return Tier::Neon;
    }
    #[cfg(all(not(feature = "std"), target_arch = "x86_64"))]
    {
        // No `is_x86_feature_detected!` without std — pick the highest
        // tier whose features were enabled at compile time.
        #[cfg(target_feature = "avx512f")]
        return Tier::Avx512;
        #[cfg(all(not(target_feature = "avx512f"), target_feature = "avx2"))]
        return Tier::Avx2;
    }
    #[allow(unreachable_code)]
    Tier::Scalar
}

// ── std path: original `LazyLock`-backed cache ───────────────────────
#[cfg(feature = "std")]
static TIER: LazyLock<Tier> = LazyLock::new(detect_tier);

#[cfg(feature = "std")]
#[inline(always)]
#[allow(dead_code)]
fn tier() -> Tier {
    *TIER
}

// ── no_std path: portable-atomic + critical-section polyfill ────────
#[cfg(all(not(feature = "std"), feature = "portable-atomic-critical-section"))]
use portable_atomic::{AtomicU8, Ordering};

#[cfg(all(not(feature = "std"), feature = "portable-atomic-critical-section"))]
static TIER_INIT: AtomicU8 = AtomicU8::new(0);

#[cfg(all(not(feature = "std"), feature = "portable-atomic-critical-section"))]
#[inline]
#[allow(dead_code)]
fn tier() -> Tier {
    let cached = TIER_INIT.load(Ordering::Relaxed);
    if cached != 0 {
        return Tier::from_u8(cached);
    }
    critical_section::with(|_| {
        let detected = detect_tier();
        TIER_INIT.store(detected as u8, Ordering::Relaxed);
        detected
    })
}

// ── no_std path with no polyfill: compile-time fallback ──────────────
#[cfg(all(not(feature = "std"), not(feature = "portable-atomic-critical-section")))]
#[inline(always)]
#[allow(dead_code)]
fn tier() -> Tier {
    detect_tier()
}

// BF16 tier detection happens inline in bf16_to_f32_batch() via
// is_x86_feature_detected!("avx512bf16") — no LazyLock needed.
// The check is cheap (reads a cached cpuid result) and the batch
// function uses as_chunks::<16>() + as_chunks::<8>() for SIMD widths.

// ============================================================================
// Preferred SIMD lane widths — compile-time constants for array_windows
// ============================================================================
//
// Consumer code uses these to select array_windows size at compile time:
//
//   for window in data.array_windows::<{crate::simd::PREFERRED_F64_LANES}>() {
//       let v = F64x8::from_array(*window);   // AVX-512: native 8-wide
//       // or
//       let v = F64x4::from_array(*window);   // AVX2: native 4-wide
//   }
//
// generic_const_exprs is nightly, so consumers must #[cfg] branch on window size.
// These constants document the preferred width per tier.

/// Preferred f64 SIMD width (elements per register).
/// AVX-512: 8 lanes (__m512d). AVX2: 4 lanes (__m256d). NEON: 2 lanes (float64x2_t).
#[cfg(target_feature = "avx512f")]
pub const PREFERRED_F64_LANES: usize = 8;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
pub const PREFERRED_F64_LANES: usize = 4;
#[cfg(target_arch = "aarch64")]
pub const PREFERRED_F64_LANES: usize = 2; // NEON: float64x2_t = 2 × f64
#[cfg(target_arch = "wasm32")]
pub const PREFERRED_F64_LANES: usize = 2; // WASM SIMD128: f64x2 = 2 × f64
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")))]
pub const PREFERRED_F64_LANES: usize = 4; // scalar fallback: same as AVX2 shape

/// Preferred f32 SIMD width.
/// AVX-512: 16 lanes (__m512). AVX2: 8 lanes (__m256). NEON: 4 lanes (float32x4_t).
#[cfg(target_feature = "avx512f")]
pub const PREFERRED_F32_LANES: usize = 16;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
pub const PREFERRED_F32_LANES: usize = 8;
#[cfg(target_arch = "aarch64")]
pub const PREFERRED_F32_LANES: usize = 4; // NEON: float32x4_t = 4 × f32
#[cfg(target_arch = "wasm32")]
pub const PREFERRED_F32_LANES: usize = 4; // WASM SIMD128: f32x4 = 4 × f32
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")))]
pub const PREFERRED_F32_LANES: usize = 8;

/// Preferred u64 SIMD width.
/// AVX-512: 8 lanes. AVX2: 4 lanes. NEON: 2 lanes (uint64x2_t).
#[cfg(target_feature = "avx512f")]
pub const PREFERRED_U64_LANES: usize = 8;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
pub const PREFERRED_U64_LANES: usize = 4;
#[cfg(target_arch = "aarch64")]
pub const PREFERRED_U64_LANES: usize = 2; // NEON: uint64x2_t
#[cfg(target_arch = "wasm32")]
pub const PREFERRED_U64_LANES: usize = 2; // WASM SIMD128: i64x2 = 2 × u64
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")))]
pub const PREFERRED_U64_LANES: usize = 4;

/// Preferred i16 SIMD width (for Base17 L1 on i16\[17\]).
/// AVX-512: 32 lanes (__m512i via epi16). AVX2: 16 lanes (__m256i).
/// NEON: 8 lanes (int16x8_t). Base17 has 17 dims — NEON needs 3 loads
/// (8+8+1), A72 dual pipeline hides latency on the third.
#[cfg(target_feature = "avx512f")]
pub const PREFERRED_I16_LANES: usize = 32;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
pub const PREFERRED_I16_LANES: usize = 16;
#[cfg(target_arch = "aarch64")]
pub const PREFERRED_I16_LANES: usize = 8; // NEON: int16x8_t
#[cfg(target_arch = "wasm32")]
pub const PREFERRED_I16_LANES: usize = 8; // WASM SIMD128: i16x8 = 8 × i16
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "wasm32")))]
pub const PREFERRED_I16_LANES: usize = 16;

// ============================================================================
// x86_64: re-export based on tier
// ============================================================================

// Compile-time SIMD dispatch via target_feature. The cargo config
// chosen at build (.cargo/config.toml = v3 default / config-avx512.toml
// = v4 / config-native.toml = native) sets the `target_feature` flags
// that select exactly one arm below.
//   * v3 / GitHub-CI default → `target_feature = "avx2"` only →
//     simd_avx2 backend (F32x16 = two-half (f32x8, f32x8), int wrappers
//     are scalar polyfills via the `avx2_int_type!` macro).
//   * AVX without AVX2 (`.cargo/config-avx.toml`, or native on a Sandy
//     Bridge-class host) → the SAME types and exports as the AVX2 arm, but
//     every method that would need AVX2 is realized in `simd_avx.rs` (two
//     SSE halves / AVX1 forms); `simd_avx2.rs` and `simd_avx512.rs` gate
//     those methods on `not(all(avx, not(avx2)))`.
//   * v4 (or native on AVX-512 host) → `target_feature = "avx512f"` →
//     simd_avx512 backend with native __m512 / __m512d / __m512i.
//   * aarch64 → simd_neon backend.
//   * everything else (wasm32, riscv, etc.) → scalar fallback.

// Nightly-simd dispatch — when `feature = "nightly-simd"` is on, the
// `crate::simd_nightly` portable backend (wrapping `core::simd::*`)
// REPLACES the intrinsics arms below. This is a compile-time-dispatch
// choice: opt in via `cargo +nightly --features nightly-simd ...` and
// the same `use crate::simd::F32x16` call sites become miri-runnable.
// No target_arch constraint — `core::simd` is portable, so this arm
// is the one true backend on wasm32 / riscv / aarch64 / x86_64 alike
// as soon as `nightly-simd` is on.
#[cfg(feature = "nightly-simd")]
pub use crate::simd_nightly::{
    batch_packed_i4_16, f32x16, f32x8, f64x4, f64x8, i16x16, i16x32, i32x16, i32x8, i64x4, i64x8, i8x16, i8x32, i8x64,
    palette_lookup_u8x8, prefetch_read_t0, prefetch_read_t1, prefetch_read_t2, u16x16, u16x32, u16x8, u32x16, u32x8,
    u64x4, u64x8, u8x16, u8x32, u8x64, u8x8, BF16x16, BF16x8, F16x16, F32Mask16, F32Mask8, F32x16, F32x8, F64Mask4,
    F64Mask8, F64x4, F64x8, I16x16, I16x32, I32x16, I32x8, I64x4, I64x8, I8x16, I8x32, I8x64, U16x16, U16x32, U16x8,
    U32x16, U32x8, U64x4, U64x8, U8x16, U8x32, U8x64, U8x8,
};

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "nightly-simd")))]
pub use crate::simd_avx512::{
    batch_packed_i4_16,
    f32x16,
    f32x8,
    f64x4,
    f64x8,
    i16x16,
    i16x32,
    i32x16,
    i32x8,
    i64x4,
    i64x8,
    i8x16,
    i8x32,
    i8x64,
    palette_lookup_u8x8,
    prefetch_read_t0,
    prefetch_read_t1,
    prefetch_read_t2,
    u16x16,
    u16x8,
    u32x16,
    u32x8,
    u64x4,
    u64x8,
    u8x16,
    u8x64,
    u8x8,
    F32Mask16,
    // 256-bit lane masks (vector masks on every x86 arm)
    F32Mask8,
    // 512-bit (native AVX-512, __m512/__m512d/__m512i)
    F32x16,
    // 256-bit (AVX2, __m256/__m256d/__m256i)
    F32x8,
    F64Mask4,
    F64Mask8,
    F64x4,
    F64x8,
    I16x16,
    I16x32,
    I32x16,
    // 256-bit int polyfills surfaced 2026-05-20 (re-exported from
    // `simd_avx2` via `simd_avx512`'s re-export at line ~2260).
    I32x8,
    I64x4,
    I64x8,
    I8x16,
    I8x32,
    I8x64,
    U16x16,
    U16x32,
    U16x8,
    U32x16,
    U32x8,
    U64x4,
    U64x8,
    U8x16,
    U8x64,
    U8x8,
};

// BF16 types + batch conversion (always available — scalar fallback built in)
#[cfg(target_arch = "x86_64")]
pub use crate::simd_avx512::{bf16_to_f32_batch, bf16_to_f32_scalar, f32_to_bf16_batch, f32_to_bf16_scalar};

// BF16 RNE (round-to-nearest-even) path — pure AVX-512-F, byte-exact vs
// hardware `_mm512_cvtneps_pbh` on Sapphire Rapids+ (verified on 1M inputs
// in ndarray::simd_avx512::tests). Consumer code should call
// `f32_to_bf16_batch_rne` in hot loops (500-20000× faster than the scalar
// path via AMX / AVX-512 tiles); `f32_to_bf16_scalar_rne` is exposed only
// as a unit-test reference implementation and MUST NOT be called in hot
// loops per the workspace-wide "never scalar ever" rule for F32→BF16.
// See lance-graph/CLAUDE.md § Certification Process.
#[cfg(target_arch = "x86_64")]
pub use crate::simd_avx512::{f32_to_bf16_batch_rne, f32_to_bf16_scalar_rne};
// BF16 SIMD types only available when avx512bf16 is enabled at compile time
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bf16", not(feature = "nightly-simd")))]
pub use crate::simd_avx512::{BF16x16, BF16x8};

// AVX2 arm — selected whenever `avx512f` is not compiled in (a
// `.cargo/config-v3.toml` build, or the default `target-cpu=native` on a host
// without AVX-512). The
// predicate is `not(avx512f)` rather than `avx2 + not(avx512f)` so that
// an x86-64 baseline build (e.g. a `RUSTFLAGS` env that REPLACES the
// `.cargo/config.toml` target-cpu pin) still has a matching arm and
// COMPILES: the struct-field types (`__m256` / `__m256i`) are core::arch
// declarations that need no target feature at the type level.
//
// CORRECTED 2026-09-14: an earlier version of this comment claimed the
// inner intrinsics in `simd_avx2.rs` carry per-function
// `#[target_feature(enable = "avx,avx2,fma")]`. They do not, and by
// standing rule they must not — every `simd_{isa}.rs` file is one
// backend for one compile-time target, so a per-function feature gate is
// a second, contradictory selection mechanism. The intrinsic calls in
// `simd_avx2.rs` sit inside narrow `unsafe` blocks whose SAFETY
// precondition is AVX2 at run time, a caller obligation (the default
// `target-cpu=native` names no tier); a baseline build compiles this arm but is not a supported
// execution target for it (it would SIGILL on the first `vp*` — the
// PR #170 failure mode the config pin exists to prevent).
#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx512f"),
    not(all(target_feature = "sse4.2", not(target_feature = "avx"))),
    not(feature = "nightly-simd")
))]
pub use crate::simd_avx512::{
    batch_packed_i4_16, f32x8, f64x4, i16x16, i8x16, i8x32, palette_lookup_u8x8, prefetch_read_t0, prefetch_read_t1,
    prefetch_read_t2, u16x8, u8x16, u8x8, F32Mask8, F32x8, F64Mask4, F64x4, I16x16, I8x16, I8x32, U16x8, U8x16, U8x8,
};

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx512f"),
    not(all(target_feature = "sse4.2", not(target_feature = "avx"))),
    not(feature = "nightly-simd")
))]
pub use crate::simd_avx2::{
    f32x16, f64x8, i16x32, i32x16, i32x8, i64x4, i64x8, i8x64, u16x16, u32x16, u32x8, u64x4, u64x8, u8x64, F32Mask16,
    F32x16, F64Mask8, F64x8, I16x32, I32x16, I32x8, I64x4, I64x8, I8x64, U16x16, U16x32, U32x16, U32x8, U64x4, U64x8,
    U8x64,
};

// U8x32 — native AVX2 byte width (one __m256i = 32 bytes). Available on
// both AVX-512 and AVX2 builds: it's the natural width for byte-level
// AVX2 ops, and on AVX-512 builds it's the half-register companion to
// U8x64. Lives in simd_avx2.rs (single source of truth) and is re-exported
// from both tier branches.
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "sse4.2", not(target_feature = "avx"))),
    not(feature = "nightly-simd")
))]
pub use crate::simd_avx2::{u8x32, U8x32};

// ============================================================================
// Non-x86: scalar fallback types with identical API
// ============================================================================

// Scalar backend lives in its own file (`src/simd_scalar.rs`), declared
// here with `#[path]` so the internal module name stays `scalar` and
// the existing `pub use scalar::{...}` re-exports below don't need to
// change. Extracted from this file in Phase 4 of the integration plan
// (1271 LoC of macro expansions out of the dispatcher).
#[cfg(all(
    any(
        not(target_arch = "x86_64"),
        all(target_feature = "sse4.2", not(target_feature = "avx"))
    ),
    not(feature = "nightly-simd")
))]
#[path = "simd_scalar.rs"]
pub(crate) mod scalar;

// aarch64: F32x16/F64x8 come from the real NEON paired-load implementation
// in simd_neon::aarch64_simd (verified 2026-04-30, agent A7 — burn parity item 9).
// Integer + 256-bit float types still come from the scalar fallback; they're
// not on the critical path for f32 BLAS-1 / VML kernels.
#[cfg(all(target_arch = "aarch64", not(feature = "nightly-simd")))]
pub use crate::simd_neon::aarch64_simd::{f32x16, f64x8, F32Mask16, F32x16, F64Mask8, F64x8};
// W1a NEON-native types + free functions
#[cfg(all(target_arch = "aarch64", not(feature = "nightly-simd")))]
pub use crate::simd_neon::{
    batch_packed_i4_16, i8x16, i8x32, palette_lookup_u8x8, prefetch_read_t0, prefetch_read_t1, prefetch_read_t2, u8x16,
    u8x8, I8x16, I8x32, U8x16, U8x8,
};
// The 64×8 and 32×16 signed rungs of the ladder (64×8, 32×16, 16×32). `simd_neon.rs` has
// carried them since #337 but no arm re-exported them, so aarch64 had neither type.
#[cfg(all(target_arch = "aarch64", not(feature = "nightly-simd")))]
pub use crate::simd_neon::{i16x32, i8x64, I16x32, I8x64};
// U16x8 on aarch64 comes from simd_neon (backed by uint16x8_t)
#[cfg(all(target_arch = "aarch64", not(feature = "nightly-simd")))]
pub use crate::simd_neon::{u16x8, U16x8};
// U32x16 (native `[U32x4; 4]`) — the ARX lane the ChaCha20 backend rides. Comes
// from simd_neon, not the scalar fallback, so it carries Add/BitXor/rotate_left.
#[cfg(all(target_arch = "aarch64", not(feature = "nightly-simd")))]
pub use crate::simd_neon::{u32x16, U32x16};
// U64x8 + I32x16 — native `[uint64x2_t; 4]` / `[int32x4_t; 4]` fan-outs since
// 2026-09-13 (the five-flavour audit of #306: every bulk mask op and the whole
// signed-compare family ride these two types, and both used to resolve to the
// scalar backend here — the polyfill law wants a peer realisation per backend).
// The lowercase aliases travel WITH the types: `i32x16`/`u64x8` must name the
// same nominal type as `I32x16`/`U64x8` on every arm, so they come from the
// arm that owns the type (an alias left on the scalar list would silently
// split the facade into two types on this arch — product-engineer, PR #306).
#[cfg(all(target_arch = "aarch64", not(feature = "nightly-simd")))]
pub use crate::simd_neon::{i32x16, u64x8, I32x16, U64x8};
#[cfg(all(target_arch = "aarch64", not(feature = "nightly-simd")))]
pub use scalar::{
    f32x8, f64x4, i32x8, i64x4, i64x8, u16x16, u32x8, u64x4, u8x64, F32Mask8, F32x8, F64Mask4, F64x4, I32x8, I64x4,
    I64x8, U16x16, U16x32, U32x8, U64x4, U8x64,
};

// wasm32 + simd128: the native v128 float hot path (F32x16 / F64x8 + masks)
// and native I8x16 come from `simd_wasm::wasm32_simd`; the long-tail integer
// and 256-bit-shaped types come from the scalar fallback. Same split
// `simd_neon` uses on aarch64 (native float kernels, scalar for the rest).
// The `wasm32_simd` module only exists under `target_feature = "simd128"`,
// so this arm is gated identically.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "nightly-simd")))]
pub use crate::simd_wasm::wasm32_simd::{
    f32x16, f64x8, i32x16, i8x16, u32x16, u64x8, u8x16, F32Mask16, F32x16, F64Mask8, F64x8, I32x16, I8x16, U32x16,
    U64x8, U8x16,
};
// `u32x16`/`U32x16`, `i32x16`/`I32x16` and `u64x8`/`U64x8` come from the
// native `wasm32_simd` arm above (the lowercase alias travels with its type —
// see the aarch64 note), so they are dropped from this scalar list.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(feature = "nightly-simd")))]
pub use scalar::{
    batch_packed_i4_16, f32x8, f64x4, i16x16, i16x32, i32x8, i64x4, i64x8, i8x32, i8x64, palette_lookup_u8x8,
    prefetch_read_t0, prefetch_read_t1, prefetch_read_t2, u16x16, u16x8, u32x8, u64x4, u8x64, u8x8, F32Mask8, F32x8,
    F64Mask4, F64x4, I16x16, I16x32, I32x8, I64x4, I64x8, I8x32, I8x64, U16x16, U16x32, U16x8, U32x8, U64x4, U8x64,
    U8x8,
};

// Other non-x86 targets — wasm32 without simd128, riscv, etc.: full scalar
// fallback. Excludes the wasm32+simd128 case handled by the native arm above.
#[cfg(all(
    any(
        all(
            not(target_arch = "x86_64"),
            not(target_arch = "aarch64"),
            not(all(target_arch = "wasm32", target_feature = "simd128"))
        ),
        // x86-64-v2 (SSE4.2, no AVX): `simd_avx2.rs`/`simd_avx512.rs` types wrap
        // 256/512-bit registers, so this arm takes the scalar realization, which
        // LLVM vectorizes to SSE. Plan: `.claude/plans/simd-sse-v2-tier-v1.md`.
        all(target_arch = "x86_64", all(target_feature = "sse4.2", not(target_feature = "avx")))
    ),
    not(feature = "nightly-simd")
))]
pub use scalar::{
    batch_packed_i4_16, f32x16, f32x8, f64x4, f64x8, i16x16, i16x32, i32x16, i32x8, i64x4, i64x8, i8x16, i8x32, i8x64,
    palette_lookup_u8x8, prefetch_read_t0, prefetch_read_t1, prefetch_read_t2, u16x16, u16x8, u32x16, u32x8, u64x4,
    u64x8, u8x16, u8x64, u8x8, F32Mask16, F32Mask8, F32x16, F32x8, F64Mask4, F64Mask8, F64x4, F64x8, I16x16, I16x32,
    I32x16, I32x8, I64x4, I64x8, I8x16, I8x32, I8x64, U16x16, U16x32, U16x8, U32x16, U32x8, U64x4, U64x8, U8x16, U8x64,
    U8x8,
};

// Scalar BF16 conversion — always available on all platforms
#[cfg(not(target_arch = "x86_64"))]
pub fn bf16_to_f32_scalar(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
#[cfg(not(target_arch = "x86_64"))]
pub fn f32_to_bf16_scalar(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}
#[cfg(not(target_arch = "x86_64"))]
pub fn bf16_to_f32_batch(input: &[u16], output: &mut [f32]) {
    for (i, &b) in input.iter().enumerate() {
        if i < output.len() {
            output[i] = bf16_to_f32_scalar(b);
        }
    }
}
#[cfg(not(target_arch = "x86_64"))]
pub fn f32_to_bf16_batch(input: &[f32], output: &mut [u16]) {
    for (i, &v) in input.iter().enumerate() {
        if i < output.len() {
            output[i] = f32_to_bf16_scalar(v);
        }
    }
}

// ============================================================================
// SIMD math functions — ndarray additions (not in std::simd)
// ============================================================================

/// Fast exp(x) for F32x16 — Cephes minimax polynomial after range reduction.
///
/// Within 1 ULP of the correctly rounded result for normal results
/// (measured on 4 M points over [-87, 88.5]). Uses the standard
/// range-reduction approach: exp(x) = 2^n * exp(r) where r = x - n*ln(2).
///
/// Domain: inputs from ln(f32::MAX) up return +Inf, and inputs are clamped
/// to [-110, ln(f32::MAX)] before reduction, so -Inf and anything below
/// about -103.9 return +0.0 and the range in between returns subnormals.
/// The clamp also keeps `n` far from `i32` overflow in `pow2n_from_int`.
///
/// NaN handling: `simd_clamp` is `max(lo).min(hi)`, and `_mm512_max_ps` /
/// `_mm512_min_ps` return the SECOND operand when the first is NaN (per
/// Intel SDM § MAXPS/MINPS). That would silently clamp NaN inputs to `lo`
/// (-87.336) producing `exp(-87.336) ≈ 1.4e-38` — a finite tiny value
/// masquerading as valid output. Caught by codex review on PR #142.
///
/// Fix: capture NaN lanes via `x.simd_ne(x)` (NaN ≠ itself per IEEE 754)
/// before the clamp, then mask-select NaN back into those lanes after
/// the polynomial. NaN lanes propagate as NaN; finite lanes are unchanged.
#[inline(always)]
#[allow(dead_code)]
pub fn simd_exp_f32(x: F32x16) -> F32x16 {
    let inv_ln2 = F32x16::splat(1.0 / core::f32::consts::LN_2);
    let one = F32x16::splat(1.0);

    // NaN-preservation mask: bit set wherever x is NaN. IEEE 754: NaN ≠ NaN.
    // Captured BEFORE the clamp because simd_clamp destroys NaN lanes.
    let nan_mask = x.simd_ne(x);

    // At the upper clamp the true result already exceeds f32::MAX, so the
    // final product overflows to +Inf for every input from there up. Below
    // -110 the result rounds to +0.0 anyway, so clamping there only keeps
    // `n` in range.
    let x = x.simd_clamp(F32x16::splat(-110.0_f32), F32x16::splat(OVERFLOW_X));

    // Range reduction: n = round(x / ln2), r = x - n * ln2, with ln2 split
    // Cody-Waite style. LN2_HI has 9 significant bits, so n * LN2_HI is exact
    // for |n| < 2^15 and x - n * LN2_HI is exact by Sterbenz's lemma. A
    // single-constant `x - n * ln2` rounds n * ln2 at |x| ~ 90, where one ulp
    // is ~7.6e-6: that error was larger than the polynomial's.
    //
    // Plain `*` and `+`: unfused ops round identically on every backend (the
    // same rule as `gemm_f64_tiled` in `simd_ops`), and the split above makes
    // the fused form unnecessary for accuracy. (`mul_add` is fused on every
    // backend too, wasm included, but costs an emulation there.)
    // floor(t + 0.5), not round(): `round` breaks ties to even on AVX-512,
    // NEON and wasm but away from zero on AVX2, scalar and nightly, so a tie
    // would pick a different n per backend. floor is the same everywhere.
    let n = (x * inv_ln2 + F32x16::splat(0.5)).floor();
    let r = x - n * F32x16::splat(LN2_HI);
    let r = r - n * F32x16::splat(LN2_LO);

    // Polynomial: exp(r) ≈ 1 + r + r²·P(r) on |r| ≤ ln2/2, with P the Cephes
    // `expf` minimax of degree 5. The degree-5 Taylor series used before was
    // 39 ULP off at |r| = ln2/2 (its r⁶/720 term is ~2.4e-6 relative).
    let p = F32x16::splat(EXP_P[0]);
    let p = p * r + F32x16::splat(EXP_P[1]);
    let p = p * r + F32x16::splat(EXP_P[2]);
    let p = p * r + F32x16::splat(EXP_P[3]);
    let p = p * r + F32x16::splat(EXP_P[4]);
    let p = p * r + F32x16::splat(EXP_P[5]);
    let poly = (p * (r * r) + r) + one;

    // Reconstruct: exp(x) = 2^n * poly. 2^n is only a normal f32 for n in
    // [-126, 127], but n reaches 128 near the overflow edge and about -159
    // at the lower clamp. Those lanes scale by 2^(n-1) then 2, or by
    // 2^(n+64) then 2^-64, so the top results are not halved and the bottom
    // ones land on the right subnormal instead of the 2^-126 floor.
    let high = n.simd_gt(F32x16::splat(127.0));
    let low = n.simd_lt(F32x16::splat(-126.0));
    let n = high.select(n - one, low.select(n + F32x16::splat(64.0), n));
    let result = poly * pow2n_from_int(n);
    let result = high.select(result * F32x16::splat(2.0), result);
    let result = low.select(result * F32x16::splat(TWO_POW_NEG_64), result);

    // Restore NaN in lanes where the input was NaN (clamp had destroyed them).
    nan_mask.select(F32x16::splat(f32::NAN), result)
}

/// Cephes `expf` coefficients, highest degree first: `exp(r) ≈ 1 + r + r²·P(r)`.
const EXP_P: [f32; 6] = [
    1.987_569_150_0e-4, 1.398_199_950_7e-3, 8.333_451_907_3e-3, 4.166_579_589_4e-2, 1.666_666_545_9e-1,
    5.000_000_120_1e-1,
];

/// f32 just above ln(f32::MAX): `exp` of it overflows to +inf.
const OVERFLOW_X: f32 = 88.722_84;
/// High part of ln 2 (Cephes): 355/512, 9 significant bits.
const LN2_HI: f32 = 0.693_359_4;
/// ln 2 - LN2_HI.
const LN2_LO: f32 = -2.121_944_4e-4;
/// 2^-64, exact in f32.
const TWO_POW_NEG_64: f32 = 5.421_011e-20;

/// Compute 2^n where n is an integer stored as f32.
///
/// Uses the IEEE 754 trick: set the exponent field directly.
///
/// The `ni` is clamped to [-126, 127] before adding the 127 bias so that
/// `(ni + 127) as u32` stays in [1, 254] (valid normal-number exponent
/// field). Without this clamp, an `Inf` input from `simd_exp_f32` would
/// saturate to `i32::MAX`, then `+ 127` would panic in debug or wrap in
/// release, producing a garbage IEEE bit pattern (was: silent ~0.5 result).
/// Caller `simd_exp_f32` already pre-clamps the domain so this is defense
/// in depth.
#[inline(always)]
#[allow(dead_code)]
fn pow2n_from_int(n: F32x16) -> F32x16 {
    // `n` is integral (it comes from `round`), so after the clamp
    // `2^23 + 127 + n` is an exact f32 whose mantissa field holds the biased
    // exponent `k = n + 127` in [1, 254] and whose exponent field is
    // 0x4B00_0000. Shifting the bits left by 23 pushes 0x4B00_0000 out of the
    // word and moves `k` into the exponent field: the bits of 2^n. No lane
    // leaves its register.
    let biased = n.simd_clamp(F32x16::splat(-126.0), F32x16::splat(127.0)) + F32x16::splat(8_388_608.0 + 127.0);
    F32x16::from_bits(biased.to_bits() << U32x16::splat(23))
}

/// Fast natural log for F32x16.
#[inline(always)]
#[allow(dead_code)]
pub fn simd_ln_f32(x: F32x16) -> F32x16 {
    let arr = x.to_array();
    let mut out = [0.0f32; 16];
    for i in 0..16 {
        out[i] = arr[i].ln();
    }
    F32x16::from_array(out)
}

// ============================================================================
// Cognitive shader foundation re-exports
// ============================================================================

// HPC re-exports — only available when the hpc module is compiled.
// Without `hpc-extras`, consumers still get the SIMD polyfill types above
// (F32x16, I8x32, etc.) but NOT the domain-specific functions below.

/// Truth-table immediates for `U64x8::ternlog` / `U32x16::ternlog`.
///
/// A ternlog immediate IS the truth table of a 3-input boolean function: for
/// each bit position, `index = (a << 2) | (b << 1) | c`, and the result bit is
/// `(IMM >> index) & 1`. Intel's VPTERNLOG convention, reproduced exactly by
/// every backend in this crate.
///
/// Lives on the facade — NOT in a backend — so `ndarray::simd::ternlog::AND3`
/// resolves on every dispatch arm (a backend-resident module is compiled out
/// whenever another backend is selected, which is exactly what happened to
/// this module's first home in the scalar backend).
pub mod ternlog {
    /// `a & b & c` — stack three prerequisite masks.
    pub const AND3: i32 = 0x80;
    /// `a & b & !c` — stack two prerequisites, exclude a third.
    pub const AND2_ANDNOT: i32 = 0x40;
    /// `a & !b & !c` — one base mask, two exclusions.
    pub const AND_ANDNOT2: i32 = 0x10;
    /// `(a | b) & c` — either of two prerequisites, gated by a third.
    pub const OR2_AND: i32 = 0xA8;
    /// `a ^ b ^ c` — three-way parity.
    pub const XOR3: i32 = 0x96;
    /// `(a & b) | (a & c) | (b & c)` — two-of-three majority.
    pub const MAJ3: i32 = 0xE8;
    /// `a & b` — two-input AND, `c` ignored.
    pub const AND2: i32 = 0xC0;
    /// `a | b | c` — union of three masks.
    pub const OR3: i32 = 0xFE;
    /// `(a ^ b) & c` — the bits where `a` and `b` DIFFER, restricted to the
    /// care set `c`; zero iff `a` matches `b` under care. The care-masked
    /// (ternary) match kernel: `ternary_match_*_to_mask` tests this for zero.
    pub const XOR_AND: i32 = 0x28;
    /// `(a & b) | c` — two prerequisites, or an override. The immediate the
    /// `lance-graph-duckmask` flagship `(A & B) | C` lowers to.
    pub const AND2_OR: i32 = 0xEA;
}

pub use crate::hpc::bitwise::{hamming_distance_raw, hamming_distance_within, popcount_raw};
pub use crate::hpc::bnn_cross_plane::CollapseGate;
pub use crate::hpc::fft::{wht_f32, wht_f32_new};
pub use crate::hpc::fingerprint::{
    vector_config, Fingerprint, Fingerprint1K, Fingerprint2K, Fingerprint64K, VectorConfig, VectorWidth,
};
pub use crate::hpc::phase::{phase_lut_4096, radians_from_turns, turns_from_radians, PhaseLut, PhaseStep};
pub use crate::hpc::statistics::{moments_u32, MomentsU32};
// Checked i64 arithmetic (ONNX int64 Add/Sub/Mul/Div and Range), surfaced so
// consumers name it through the facade, never through `hpc`. Plain re-exports:
// same functions, same refusal policy.
///
/// ```
/// use ndarray::simd::{checked_binary_i64, I64ArithError, I64Op};
/// let mut out = [0i64; 2];
/// checked_binary_i64(I64Op::Mul, &[4, 3], &[2], &mut out).unwrap();
/// assert_eq!(out, [8, 6]);
/// assert!(matches!(
///     checked_binary_i64(I64Op::Mul, &[i64::MAX, 1], &[2], &mut out),
///     Err(I64ArithError::Overflow { .. })
/// ));
/// ```
pub use crate::hpc::checked_i64::{checked_binary_i64, checked_i64, range_i64, range_len_i64, I64ArithError, I64Op};
// Element-wise f32 math (VML), activations and the batched f32 matmul,
// surfaced so consumers stay on the one `ndarray::simd::*` import path.
// Plain re-exports of the `hpc` items: same functions, same behaviour.
pub use crate::hpc::activations::{log_softmax_axis_f32, log_softmax_f32, sigmoid_f32, softmax_axis_f32, softmax_f32};
pub use crate::hpc::vml::{
    vsabs, vsadd, vsceil, vscos, vsdiv, vserf, vsexp, vsfloor, vsln, vsmul, vsneg, vspow, vsround, vssin, vssqrt,
    vstanh, vstrunc,
};
// `hpc::amx_matmul` is `#[cfg(target_arch = "x86_64")]`; the re-export uses
// the same gate. `matmul_f32` itself is not re-exported: under
// `runtime-dispatch` that name is the `simd_runtime` trampoline.
#[cfg(target_arch = "x86_64")]
pub use crate::hpc::amx_matmul::{matmul_f32_batched, MatmulError};

// PR-X1 — SoA carrier + const-size slice helpers, dispatched from their
// respective `simd_{type}.rs` modules. The W1a consumer contract forbids
// reaching past `crate::simd::*` into the implementation modules directly.
//
// `array_chunks` (non-overlapping) and `array_windows` (overlapping) are
// the stable-Rust foundation primitives for SIMD-staged kernels — together
// with `add_mul_f32` / `add_mul_f64` below, they reach within a few %
// of a Cranelift-JIT'd inner loop on the BLAS-graph GEMM path and are
// the reason the JIT-native option was deemed unnecessary. See the
// "Foundation primitives — do not remove" notice in `src/simd_ops.rs`.
pub use crate::simd_ops::{array_chunks, array_chunks_checked, array_windows, array_windows_checked};
// Crate-native tiled f64 GEMM (`C := α·A·B + β·C`) with a bit-exactness
// contract: unfused mul+add in ascending-k order per element → bit-identical
// on every backend (AVX-512/AVX2/NEON/WASM/scalar) and, at α=1 β=0,
// bit-identical to the naive triple-loop reference. This is the in-crate
// ground-truth GEMM for probes/certification AND the engine behind
// `backend::native::gemm_f64` (own Rust in the f64 BLAS path; the f32
// sibling still delegates to the external `matrixmultiply` crate).
// `gemm_f64_tiled_fma` is the fast fused tier (same tiling/order, one
// rounding per step) for consumers on FMA-pinned targets — not the
// backend engine, because its scalar polyfill can lower to libm `fma()`
// on baseline builds. Both kernels are alloc-free, but `pub mod
// simd`/`simd_ops` are std-gated in lib.rs, so they are reachable only
// in `std` builds today.
pub use crate::simd_ops::{gemm_f64_tiled, gemm_f64_tiled_fma};
pub use crate::simd_soa::MultiLaneColumn;

pub use crate::hpc::quantized::{
    dequantize_i2_to_f32, dequantize_i4_to_f32, dequantize_i8_to_f32, quantize_f32_to_i2, quantize_f32_to_i4,
    quantize_f32_to_i8, QuantParams,
};

// Half-precision SIMD vectors (BF16x16, F16x16) — portable scalar impl, always
// available. Note: when `target_feature = "avx512bf16"` is active a separate
// hardware-native `BF16x16` is also exported above from `simd_avx512`; in that
// case we only re-export F16x16 + slice ops to avoid name collisions.
//
// On all other targets (including avx512f-without-bf16, NEON, scalar) the
// portable `simd_half::BF16x16` is the canonical 16-lane BF16 vector.

// Always re-export the slice-level ops (no naming conflict).
#[cfg(feature = "std")]
pub use crate::simd_half::{
    add_bf16_inplace, add_f16_inplace, cast_bf16_to_f32_batch, cast_f16_to_f32_batch, cast_f32_to_bf16_batch,
    cast_f32_to_f16_batch, mul_bf16_inplace, mul_f16_inplace,
};

// The portable `simd_half::F16x16` yields the name to a backend that owns it:
// the `nightly-simd` arm above re-exports its own `F16x16`, so under that
// feature this re-export was a second definition (E0252 — one of the 25
// nightly-rot errors fixed 2026-09-14). Same rule as `BF16x16` below.
#[cfg(all(feature = "std", not(feature = "nightly-simd")))]
pub use crate::simd_half::F16x16;

// Re-export portable BF16x16 only when neither hardware-native variant owns the
// name (`simd_avx512::BF16x16` under avx512bf16; `simd_nightly::BF16x16` under
// `nightly-simd`).
#[cfg(all(
    feature = "std",
    not(feature = "nightly-simd"),
    not(all(target_arch = "x86_64", target_feature = "avx512bf16"))
))]
pub use crate::simd_half::BF16x16;

// K-means + L2 distance

pub use crate::hpc::cam_pq::{kmeans, squared_l2};
// Real BLAS Level 3 GEMM (and its siblings syrk/symm/trmm/trsm) surfaced here so a
// consumer reaches the native-SIMD-dispatching matmul through the canonical
// `ndarray::simd::*` import instead of dipping into `crate::hpc::blas_level3` directly
// (the W1a consumer invariant — "all SIMD from `ndarray::simd`").
pub use crate::hpc::blas_level2::Uplo;
pub use crate::hpc::blas_level3::{BlasLevel3, Side};

// SIMD cosine

pub use crate::hpc::heel_f64x8::cosine_f32_to_f64_simd;

// The Belichtungsmesser — banded multi-resolution cascade search
// (`Cascade::expose(distance) → Band`, `recalibrate(ShiftAlert)`,
// `PackedDatabase`, `adaptive_resolution`). Trampolined as a whole module so
// consumers under the "all SIMD from `ndarray::simd`" invariant reach the
// exposure-meter surface as `ndarray::simd::cascade::*` without dipping into
// `crate::hpc` directly. Module alias, not an item list — new cascade items
// arrive here without a re-export edit. Same `std` gate as this module.
pub use crate::hpc::cascade;

// Dispatched integer matmul — the polyfill entry for batched int8 scoring.
// `matmul_i8_to_i32` runtime-selects AMX `TDPBUSD` tiles (byte-asm, 16384
// MAC/instr, Sapphire Rapids+) → AVX-512 VPDPBUSD → AVX-VNNI → scalar, and
// is bit-identical across tiers. Surfaced here so a consumer reaches the
// whole AMX ladder through the canonical `ndarray::simd::*` import (W1a)
// without dipping into `crate::hpc::amx_matmul` directly. `amx_available()`
// exposes the runtime tier check for reporting.
// AMX is x86_64-only (the `amx_matmul` / `simd_amx` modules are
// `#[cfg(target_arch = "x86_64")]`), so these re-exports are arch-gated.
// Off x86 the cross-platform entry points are `backend::gemm_i8` /
// `backend::gemm_bf16` (portable scalar / NEON / wasm-SIMD paths).
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub use crate::hpc::amx_matmul::{amx_available, matmul_i8_to_i32};
// Runtime-dispatch trampolines (`simd_runtime`, feature = "runtime-dispatch")
// surfaced through the canonical `ndarray::simd::*` namespace — the W1a
// consumer invariant is "all SIMD from `ndarray::simd`", so consumers that
// were importing `ndarray::simd_runtime::{matmul_*, gemm_u8_i8, ...}`
// directly (e.g. the tesseract-rs recognizer's int8 GEMM) can now stay on
// the one polyfill import path. These are thin `#[inline(always)]` aliases
// of the SAME underlying tier ladders (`hpc::amx_matmul`, `simd_int_ops`),
// so switching import paths is bit-identical by construction.
#[cfg(feature = "runtime-dispatch")]
pub use crate::simd_runtime::{gemm_u8_i8, matmul_bf16_to_f32, matmul_f32, vnni_dot_u8_i8};
// `matmul_i8_to_i32` already has its canonical `simd::` name on
// x86_64 + std (the `hpc::amx_matmul` re-export above — the identical
// function `simd_runtime::matmul_i8_to_i32` wraps). Off x86_64 the name
// only exists via the runtime-dispatch trampoline, re-exported here so the
// import path is arch-uniform; the cfg keeps the two aliases from
// colliding when both features hold on x86_64.
#[cfg(all(feature = "runtime-dispatch", not(target_arch = "x86_64")))]
pub use crate::simd_runtime::matmul_i8_to_i32;
// Tile-dispatching sibling of the polyfill `bf16_tile_gemm_16x16` below:
// AMX TDPBF16PS → AVX-512 VDPBF16PS → the same FMA polyfill kernel, selected
// at runtime. Same W1a rationale as `matmul_i8_to_i32` — consumers reach the
// tile ladder through `ndarray::simd::*`; the `_amx` suffix keeps the
// pure-polyfill kernel and the tile-dispatching wrapper distinguishable at
// the call site. `bf16_tile_gemm_16x16_packed` + `PackedBf16B` hoist the
// VNNI pack (and its allocation) out of hot loops — `PackedBf16B::vnni_index`
// additionally supports staging B directly in VNNI layout (zero pack cost).
// `bf16_tile_gemm_tier()` names the tier that will run, for Gotcha-9-style
// run reports.
// The INT8 (`u8 x i8 -> i32`, AMX TDPBUSD) twins: `PackedI8B` hoists the
// VNNI pack out of hot loops and the strided entry reads A at its own pitch.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub use crate::hpc::bf16_tile_gemm::{
    bf16_tile_gemm_16x16 as bf16_tile_gemm_16x16_amx, bf16_tile_gemm_16x16_packed, bf16_tile_gemm_16x16_packed_strided,
    bf16_tile_gemm_tier, PackedBf16B,
};
// The INT8 (`u8 x i8 -> i32`, AMX TDPBUSD) twins of the BF16 packed entries:
// `PackedI8B` hoists the VNNI pack out of hot loops, the strided entries read A
// at its own pitch. Re-exported from the AMX backend (`simd_amx`), which faces
// the kernels in `hpc::int8_tile_gemm`; consumers never import `hpc` directly.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub use crate::simd_amx::{
    int8_gemm_packed_strided, int8_tile_gemm_16x16_packed, int8_tile_gemm_16x16_packed_strided, int8_tile_gemm_tier,
    PackedI8B,
};
// CPU-generation detection (cached): SPR / EMR / GNR / Sierra Forest. Lets a
// consumer report which silicon a run landed on and distinguish "no AMX
// silicon" from "AMX present but not OS-enabled" — both surface via `amx_report`.
#[cfg(target_arch = "x86_64")]
pub use crate::simd_amx::{amx_report, cpu_model, CpuModel};
// The tier-agnostic tile gate and the per-tier silicon bits: precondition #1
// and #2 of every op in `hpc::amx_ops`, reachable through the facade so a
// consumer under the "all SIMD from `ndarray::simd`" rule can state them.
#[cfg(target_arch = "x86_64")]
pub use crate::hpc::amx_ops::{amx_features, AmxFeatures};
#[cfg(target_arch = "x86_64")]
pub use crate::simd_amx::amx_tile_available;

// Packed-bitmask predicates + mask algebra + masked reductions — the
// columnar-selection lane, owned by `simd_masking_ops.rs` (the ergonomic
// masking layer: slice/tail/in-place composition over the lane-level
// `U32x16::eq_bitmask` / `I32x16::gt_bitmask` / `U64x8::ternlog` methods,
// never an ISA). Surfaced here because the W1a invariant is "all SIMD from
// `ndarray::simd`": a consumer that reached into `ndarray::simd_masking_ops`
// directly (or worse, wrote its own compare-and-pack loop) would be a
// polyfill bypass. Bit order is normative and identical across all of them —
// element `i` at bit `i % 64` of word `i / 64`, trailing bits zero. See
// `src/simd_masking_ops.rs` for the full statement.
#[cfg(feature = "std")]
pub use crate::simd_masking_ops::{
    // 2026-09-13: the closed comparison family + complement/xor/any/all + care-masked
    // register match + masked min/max + blend (lance-graph-duckmask, lgj-abi D-MRL-1a).
    // 2026-09-16: the u8 compare-to-mask family — one 64-lane `U8x64` chunk is
    // exactly one whole 64-bit mask word, so these pack without a shift (N2/G1
    // of the DuckDB->V3 translation matrix).
    // 2026-09-16: the ordered u64 family (N3/G2). The width where the packing
    // is NOT free — `U64x8` is 8 lanes, so eight groups share a word and each
    // lands at its own byte.
    blend_f32,
    blend_f32_scalar,
    blend_i32,
    blend_i32_scalar,
    blend_i64,
    blend_i64_scalar,
    // 2026-11-12: the position-form folds (D-DR-SELECT-K-SV): a borrowed
    // `&[u32]` selection read as a bag, for selections sparse against the lane.
    count_gt_i32_at,
    // 2026-11-13: the bag count over a row mask (D-VAS-R12, gate A).
    count_set_at,
    eq_f32_pair_to_mask,
    eq_f32_to_mask,
    eq_f64_to_mask,
    eq_i32_pair_to_mask,
    eq_i32_to_mask,
    eq_i32_to_mask_under,
    eq_i64_pair_to_mask,
    eq_i64_to_mask,
    eq_u32_strided_to_mask,
    eq_u32_to_mask,
    eq_u32_to_mask_under,
    eq_u32_via_to_mask,
    eq_u64_to_mask,
    eq_u8_to_mask,
    fold_bounded_cross_power_sums_tiles,
    fold_bounded_power_sums_tiles,
    ge_f32_pair_to_mask,
    ge_f32_to_mask,
    ge_f64_to_mask,
    ge_i32_pair_to_mask,
    ge_i32_to_mask,
    ge_i32_to_mask_under,
    ge_i64_pair_to_mask,
    ge_i64_to_mask,
    ge_u64_to_mask,
    ge_u8_to_mask,
    gt_f32_pair_to_mask,
    gt_f32_to_mask,
    gt_f64_to_mask,
    gt_i32_pair_to_mask,
    gt_i32_to_mask,
    gt_i32_to_mask_under,
    gt_i64_pair_to_mask,
    gt_i64_to_mask,
    gt_u64_to_mask,
    gt_u8_to_mask,
    le_f32_pair_to_mask,
    le_f32_to_mask,
    le_f64_to_mask,
    le_i32_pair_to_mask,
    le_i32_to_mask,
    le_i32_to_mask_under,
    le_i64_pair_to_mask,
    le_i64_to_mask,
    le_u64_to_mask,
    le_u8_to_mask,
    lt_f32_pair_to_mask,
    lt_f32_to_mask,
    lt_f64_to_mask,
    lt_i32_pair_to_mask,
    lt_i32_to_mask,
    lt_i32_to_mask_under,
    lt_i64_pair_to_mask,
    lt_i64_to_mask,
    lt_u64_to_mask,
    lt_u8_to_mask,
    mask_all,
    mask_and,
    mask_and_assign,
    mask_andnot,
    mask_andnot_assign,
    mask_any,
    mask_gather_u32,
    mask_gather_u32_under,
    mask_not,
    mask_not_assign,
    mask_not_under,
    mask_or,
    mask_or_assign,
    mask_scatter_or_u16,
    mask_scatter_or_u32,
    mask_set_range,
    mask_shift_morton,
    mask_ternlog,
    mask_ternlog_any,
    mask_ternlog_assign,
    mask_ternlog_popcount,
    mask_xor,
    mask_xor_assign,
    masked_argmax_i32,
    masked_argmin_i32,
    masked_argminmax_i32,
    masked_code_counts_u8,
    masked_first_row_of_code_u8,
    masked_group_bounded_cross_power_sums_u8,
    masked_group_bounded_cross_power_sums_u8_pair,
    masked_group_bounded_cross_power_sums_u8_via,
    masked_group_bounded_power_sums_u8,
    masked_group_bounded_power_sums_u8_pair,
    masked_group_bounded_power_sums_u8_via,
    masked_group_count_u32,
    masked_group_count_u32_pair,
    masked_group_count_u32_via,
    masked_group_cross_power_sums_i32,
    masked_group_cross_power_sums_i32_pair,
    masked_group_cross_power_sums_i32_via,
    masked_group_max_i32,
    masked_group_max_i32_pair,
    masked_group_max_i32_via,
    masked_group_min_i32,
    masked_group_min_i32_pair,
    masked_group_min_i32_via,
    masked_group_power_sums_i32,
    masked_group_power_sums_i32_pair,
    masked_group_power_sums_i32_via,
    masked_group_sum_i32,
    masked_group_sum_i32_pair,
    masked_group_sum_i32_via,
    masked_group_sum_sym_i32,
    masked_group_sum_sym_i32_pair,
    masked_group_sum_sym_i32_via,
    masked_key_run_count_u32,
    masked_max_i32,
    masked_min_i32,
    masked_strided_group_sum,
    masked_sum_i32,
    masked_sum_wrapping_add_i32,
    nan_where_clear_f32,
    nan_where_clear_f64,
    ne_f32_to_mask,
    ne_f64_to_mask,
    ne_i32_to_mask,
    ne_i32_to_mask_under,
    ne_i64_to_mask,
    ne_u32_to_mask,
    ne_u32_to_mask_under,
    ne_u64_to_mask,
    ne_u8_to_mask,
    not_nan_f32_to_mask,
    not_nan_f64_to_mask,
    presence_nan_mismatches_f32,
    presence_nan_mismatches_f64,
    sum_i32_at,
    ternary_match_strided16_to_mask,
    ternary_match_strided_to_mask,
    ternary_match_u32_to_mask,
    ternary_match_u32_to_mask_under,
    ternary_match_u64_to_mask,
    ternary_match_u64_to_mask_under,
    widen_bounded_cross_power_sums,
    widen_bounded_power_sums,
    BoundedFoldError,
    CrossPowerSums,
    KeyRunCarry,
    MortonDir,
    PowerSums,
    BOUNDED_TILE_ROWS,
    SYM_EMPTY_I64,
};
// Binary positional adders over 64 one-bit lanes (the #389/#391 `carry_save3`
// and `flip` laws).
/// `(position, value)` of a coordinate fold such as [`masked_argmin_i32`].
pub use crate::simd_masking_ops::ArgI32;
pub use crate::simd_masking_ops::{code_power_sums_u8, CodePowerSums};
pub use crate::simd_masking_ops::{full_add_mask, half_add_mask};
#[cfg(feature = "std")]
pub use crate::simd_stride::{lut9, lut_u8, FACET_BYTES};
// The popcount that closes the loop on the masks above: `mask_count` in ABI
// terms. Already public at `ndarray::bitwise::popcount_batch_u64`; re-exported
// here so a mask producer and its reducer share one import path (the sibling
// `popcount_raw` / `hamming_distance_raw` re-export is just above).
pub use crate::bitwise::popcount_batch_u64;

// Elementwise slice ops — polyfill-dispatched (F32x16/F64x8 chunks + scalar tail).
#[cfg(feature = "std")]
pub use crate::simd_ops::{
    add_f32, add_f32_inplace, add_f64, add_f64_inplace, add_mul_f32, add_mul_f64, add_scalar_f32, bf16_tile_gemm_16x16,
    div_f32, div_f32_inplace, mul_add_f32, mul_add_f64, mul_f32, mul_f32_inplace, mul_f64, scale_f32,
    scale_f32_inplace, sub_f32, sub_f32_inplace,
};

// Fixed-point requantization, bit-exact to TFLite-micro / gemmlowp (double rounding,
// TFLM's default build). The `I32x16` methods `saturating_rounding_doubling_high_mul`,
// `rounding_divide_by_pot` and `multiply_by_quantized_multiplier` are the vector form.
pub use crate::simd_fixedpoint::{
    multiply_by_quantized_multiplier_i32, multiply_by_quantized_multiplier_i64,
    multiply_by_quantized_multiplier_single_rounding_i32, requantize_i32_to_i8, rounding_divide_by_pot_i32, srdhm_i16,
    srdhm_i32,
};
#[cfg(feature = "std")]
pub use crate::simd_fixedpoint::{quantize_multiplier, quantize_multiplier_single_rounding};

// ChaCha20 keystream is NO LONGER an `ndarray::simd` surface: the AdaWorldAPI
// `chacha20` fork (`vendor/chacha20/`) carries the accelerated backend, riding
// the `U32x16` ARX lane above, and is `[patch]`ed transitively under the
// `encryption` AEAD. RustCrypto owns the cipher; ndarray exposes only the lane.

// ============================================================================
// Named bit reinterpret between U8x64 and I8x64
// ============================================================================

/// Intent marker for a bit-level reinterpret between [`U8x64`] and [`I8x64`].
///
/// FACET STRIDE rule 3 forbids mixing `u8` and `i8` (no `as i8` on unsigned
/// data, no signed compare on unsigned bytes). The one sanctioned crossing is
/// a reinterpret of the bit pattern, and it must be visible at the call site:
/// the marker has to be passed by name, so a reader always sees
/// `reinterpret_as_i8(ReinterpretBits)` and never an implicit cast.
///
/// The value is not converted. `0x80` becomes `-128`, `0xFF` becomes `-1`;
/// nothing saturates or wraps, because no arithmetic happens. Arithmetic on
/// the reinterpreted lanes still follows the type it now has.
///
/// ```
/// use ndarray::simd::{ReinterpretBits, U8x64};
/// let v = U8x64::splat(0xFF).reinterpret_as_i8(ReinterpretBits);
/// assert_eq!(v.to_array(), [-1i8; 64]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReinterpretBits;

impl U8x64 {
    /// Reinterpret the 64 byte lanes as `i8`, bit for bit. See [`ReinterpretBits`].
    #[inline(always)]
    pub fn reinterpret_as_i8(self, _intent: ReinterpretBits) -> I8x64 {
        // SAFETY: `[u8; 64]` and `[i8; 64]` have the same size and alignment,
        // and every bit pattern is a valid value of both.
        I8x64::from_array(unsafe { core::mem::transmute::<[u8; 64], [i8; 64]>(self.to_array()) })
    }
}

impl I8x64 {
    /// Reinterpret the 64 byte lanes as `u8`, bit for bit. See [`ReinterpretBits`].
    #[inline(always)]
    pub fn reinterpret_as_u8(self, _intent: ReinterpretBits) -> U8x64 {
        // SAFETY: as in `U8x64::reinterpret_as_i8`.
        U8x64::from_array(unsafe { core::mem::transmute::<[i8; 64], [u8; 64]>(self.to_array()) })
    }
}

// ============================================================================
// Named same-width bit reinterprets between unsigned lane widths
// ============================================================================
//
// The same 512 bits read at another lane width, nothing converted. Lane `j`
// of the wider view holds lanes `2j` and `2j + 1` of the narrower one, in the
// target's byte order: on a little-endian target lane `2j` is the low half.
// A caller that reads halves back with shifts (`v.shl(8).shr(8)`, `v.shr(8)`)
// gets the even and odd narrow lanes as wide lanes: widening by position,
// without a convert instruction and without moving a byte.

impl U8x64 {
    /// Reinterpret the 64 byte lanes as 32 `u16` lanes, bit for bit, in the
    /// target's byte order. See [`ReinterpretBits`].
    ///
    /// ```
    /// use ndarray::simd::{ReinterpretBits, U8x64};
    /// let w = U8x64::splat(0x01).reinterpret_as_u16x32(ReinterpretBits);
    /// assert_eq!(w.to_array(), [0x0101u16; 32]);
    /// ```
    #[inline(always)]
    pub fn reinterpret_as_u16x32(self, _intent: ReinterpretBits) -> U16x32 {
        // SAFETY: `[u8; 64]` and `[u16; 32]` have the same size, and every
        // bit pattern is a valid value of both.
        U16x32::from_array(unsafe { core::mem::transmute::<[u8; 64], [u16; 32]>(self.to_array()) })
    }
}

impl U16x32 {
    /// Reinterpret the 32 `u16` lanes as 16 `u32` lanes, bit for bit, in the
    /// target's byte order. See [`ReinterpretBits`].
    ///
    /// ```
    /// use ndarray::simd::{ReinterpretBits, U16x32};
    /// let w = U16x32::splat(0x0001).reinterpret_as_u32x16(ReinterpretBits);
    /// assert_eq!(w.to_array(), [0x0001_0001u32; 16]);
    /// ```
    #[inline(always)]
    pub fn reinterpret_as_u32x16(self, _intent: ReinterpretBits) -> U32x16 {
        // SAFETY: `[u16; 32]` and `[u32; 16]` have the same size, and every
        // bit pattern is a valid value of both.
        U32x16::from_array(unsafe { core::mem::transmute::<[u16; 32], [u32; 16]>(self.to_array()) })
    }
}

impl U32x16 {
    /// Reinterpret the 16 `u32` lanes as `i32`, bit for bit. See
    /// [`ReinterpretBits`]; `0x8000_0000` becomes `i32::MIN`.
    ///
    /// ```
    /// use ndarray::simd::{ReinterpretBits, U32x16};
    /// let v = U32x16::splat(u32::MAX).reinterpret_as_i32x16(ReinterpretBits);
    /// assert_eq!(v.to_array(), [-1i32; 16]);
    /// ```
    #[inline(always)]
    pub fn reinterpret_as_i32x16(self, _intent: ReinterpretBits) -> I32x16 {
        // SAFETY: `[u32; 16]` and `[i32; 16]` have the same size, and every
        // bit pattern is a valid value of both.
        I32x16::from_array(unsafe { core::mem::transmute::<[u32; 16], [i32; 16]>(self.to_array()) })
    }

    /// Reinterpret the 16 `u32` lanes as 32 `u16` lanes, bit for bit, in the
    /// target's byte order: the inverse of [`U16x32::reinterpret_as_u32x16`].
    /// See [`ReinterpretBits`].
    ///
    /// ```
    /// use ndarray::simd::{ReinterpretBits, U32x16};
    /// let w = U32x16::splat(0x0001_0001).reinterpret_as_u16x32(ReinterpretBits);
    /// assert_eq!(w.to_array(), [1u16; 32]);
    /// ```
    #[inline(always)]
    pub fn reinterpret_as_u16x32(self, _intent: ReinterpretBits) -> U16x32 {
        // SAFETY: `[u32; 16]` and `[u16; 32]` have the same size, and every
        // bit pattern is a valid value of both.
        U16x32::from_array(unsafe { core::mem::transmute::<[u32; 16], [u16; 32]>(self.to_array()) })
    }
}

impl I32x16 {
    /// Reinterpret the 16 `i32` lanes as `u32`, bit for bit: the inverse of
    /// [`U32x16::reinterpret_as_i32x16`]. See [`ReinterpretBits`]; `-1`
    /// becomes `u32::MAX`.
    ///
    /// ```
    /// use ndarray::simd::{I32x16, ReinterpretBits};
    /// let v = I32x16::splat(-1).reinterpret_as_u32x16(ReinterpretBits);
    /// assert_eq!(v.to_array(), [u32::MAX; 16]);
    /// ```
    #[inline(always)]
    pub fn reinterpret_as_u32x16(self, _intent: ReinterpretBits) -> U32x16 {
        // SAFETY: `[i32; 16]` and `[u32; 16]` have the same size, and every
        // bit pattern is a valid value of both.
        U32x16::from_array(unsafe { core::mem::transmute::<[i32; 16], [u32; 16]>(self.to_array()) })
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32x16_splat_reduce_sum() {
        let v = F32x16::splat(3.0);
        assert!((v.reduce_sum() - 48.0).abs() < 1e-6);
    }

    #[test]
    fn f32x16_from_array_roundtrip() {
        let data: [f32; 16] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
        let v = F32x16::from_array(data);
        assert_eq!(v.to_array(), data);
    }

    /// ARX triple parity: `U32x16`'s `Add` / `BitXor` / `rotate_left` must be
    /// bit-identical to per-lane `u32` semantics — the ChaCha20/BLAKE primitive
    /// set. Runs on whichever tier this build compiled (`super::*` re-exports the
    /// dispatched `U32x16`), so it gates avx512 / avx2 / neon / wasm / scalar
    /// alike. `rotate_left` is the newly-added op; add/xor are locked with it so
    /// the whole quarter-round vocabulary is proven together.
    #[test]
    fn u32x16_arx_ops_match_scalar() {
        let a_arr: [u32; 16] = [
            0x0000_0000, 0xFFFF_FFFF, 0x0000_0001, 0x8000_0000, 0x1234_5678, 0x9ABC_DEF0, 0xDEAD_BEEF, 0xCAFE_BABE,
            0x0F0F_0F0F, 0xF0F0_F0F0, 0x5555_5555, 0xAAAA_AAAA, 0x0000_00FF, 0xFF00_0000, 0x0101_0101, 0x8080_8080,
        ];
        let b_arr: [u32; 16] = [
            0x9E37_79B9, 0x1111_1111, 0xDEAD_C0DE, 0x0BAD_F00D, 0x7FFF_FFFF, 0x0000_0000, 0xFFFF_FFFF, 0x1357_9BDF,
            0x2468_ACE0, 0xFEDC_BA98, 0x0000_0010, 0x0000_001F, 0xABCD_EF01, 0x1020_4080, 0x0F0F_F0F0, 0xC0DE_CAFE,
        ];
        let a = U32x16::from_array(a_arr);
        let b = U32x16::from_array(b_arr);

        let add = (a + b).to_array();
        let xor = (a ^ b).to_array();
        for i in 0..16 {
            assert_eq!(add[i], a_arr[i].wrapping_add(b_arr[i]), "lane {i} add");
            assert_eq!(xor[i], a_arr[i] ^ b_arr[i], "lane {i} xor");
        }

        // The ARX rotate — ChaCha20 uses 16/12/8/7; edges included.
        for n in [0u32, 1, 7, 8, 12, 16, 24, 31] {
            let got = a.rotate_left(n).to_array();
            for i in 0..16 {
                assert_eq!(got[i], a_arr[i].rotate_left(n), "lane {i} rotate_left({n})");
            }
        }
    }

    /// The u64 ARX rotate — `U64x8::rotate_left` / `rotate_right`, the lane
    /// BLAKE2b (and therefore argon2) needs.
    ///
    /// Runs on whichever tier this build compiled, so it gates the native
    /// AVX-512 `VPROLVQ`/`VPRORVQ` override and the portable scalar arms
    /// against the *same* reference — per-lane `u64::rotate_left`. That
    /// matters more here than for the u32 lane, because unlike every other
    /// lane-wise op in this crate the two implementations are genuinely
    /// different code, not one source form compiled twice.
    ///
    /// Covers BLAKE2b's own amounts (32/24/16/63) plus the edges, and asserts
    /// `rotr(n) == rotl(64 - n)` for each — the identity the two methods'
    /// equivalence rests on.
    #[test]
    fn u64x8_arx_rotate_matches_scalar() {
        use super::U64x8;

        let a_arr: [u64; 8] = [
            0x0123_4567_89AB_CDEF, 0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_0000_0001, 0x8000_0000_0000_0000,
            0xDEAD_BEEF_CAFE_BABE, 0x0000_0000_FFFF_FFFF, 0xAAAA_AAAA_5555_5555, 0x0F0F_0F0F_F0F0_F0F0,
        ];
        let a = U64x8::from_array(a_arr);

        // BLAKE2b uses 32/24/16/63; 0 and 63 are the edges, and 64 must wrap
        // to the identity rather than shifting by the full width (UB on u64).
        // 65/127/128/191 pin the documented mod-64 contract: an implementation
        // that only special-cased the width would pass at 64 and fail here.
        // The per-lane oracle is std's own `u64::rotate_left`, which is
        // specified to take its count mod 64, so this asserts agreement with
        // the language rather than with our own restatement of the rule.
        for n in [0u32, 1, 7, 16, 24, 31, 32, 63, 64, 65, 127, 128, 191] {
            let l = a.rotate_left(n).to_array();
            let r = a.rotate_right(n).to_array();
            for i in 0..8 {
                assert_eq!(l[i], a_arr[i].rotate_left(n), "lane {i} rotate_left({n})");
                assert_eq!(r[i], a_arr[i].rotate_right(n), "lane {i} rotate_right({n})");
            }
            // rotr(n) == rotl(64 - n): the identity the pair rests on.
            let back = a.rotate_left((64 - (n % 64)) % 64).to_array();
            assert_eq!(r, back, "rotate_right({n}) != rotate_left(64 - {n})");
        }

        // Round-trip: rotating out and back is the identity for every amount.
        for n in [1u32, 16, 24, 32, 63] {
            assert_eq!(
                a.rotate_left(n).rotate_right(n).to_array(),
                a_arr,
                "rotate_left({n}) then rotate_right({n}) is not the identity"
            );
        }
    }

    /// `U64x8::mul_lo32` against its scalar definition, on whichever tier this
    /// build compiled (AVX-512 `VPMULUDQ`, the AVX2 halves, or scalar).
    ///
    /// Every operand lane carries non-zero HIGH 32 bits, and every lane is
    /// chosen so a full 64-bit multiply (`VPMULLQ`, or a plain `*`) gives a
    /// DIFFERENT answer — asserted below, so the fixture cannot silently lose
    /// that property. Five lanes also produce products wider than 32 bits, so
    /// a multiply that truncates to 32 bits (`VPMULLD`) fails too.
    ///
    /// The second half checks the consumer shape: argon2's BlaMka
    /// `a + b + 2·lo32(a)·lo32(b)` built from `mul_lo32` against the RFC 9106
    /// definition (`fBlaMka`) computed in scalar `u64` wrapping arithmetic.
    #[test]
    fn u64x8_mul_lo32_matches_scalar() {
        use super::U64x8;

        let a_arr: [u64; 8] = [
            0xFFFF_FFFF_FFFF_FFFF, 0xDEAD_BEEF_0000_0000, 0x0000_0001_0000_0001, 0x1234_5678_9ABC_DEF0,
            0x8000_0000_8000_0000, 0xFFFF_FFFF_0000_0001, 0x0123_4567_89AB_CDEF, 0xAAAA_AAAA_5555_5555,
        ];
        let b_arr: [u64; 8] = [
            0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF, 0x0FED_CBA9_8765_4321,
            0x8000_0001_8000_0000, 0x7777_7777_C0DE_CAFE, 0xFEDC_BA98_7654_3210, 0x5555_5555_AAAA_AAAA,
        ];
        let (a, b) = (U64x8::from_array(a_arr), U64x8::from_array(b_arr));

        let got = a.mul_lo32(b).to_array();
        for i in 0..8 {
            let want = (a_arr[i] & 0xFFFF_FFFF) * (b_arr[i] & 0xFFFF_FFFF);
            assert_eq!(got[i], want, "lane {i}: mul_lo32");
            assert_ne!(
                want,
                a_arr[i].wrapping_mul(b_arr[i]),
                "fixture lane {i} no longer distinguishes mul_lo32 from a full 64-bit multiply"
            );
        }
        // mul_lo32 is commutative; a backend that read one operand's high
        // half by mistake would break this before it broke `want`.
        assert_eq!(b.mul_lo32(a).to_array(), got, "mul_lo32 is not commutative");

        // BlaMka, RFC 9106 §3.5: fBlaMka(x, y) = x + y + 2 * trunc(x) * trunc(y).
        let m = a.mul_lo32(b);
        let blamka = (a + b + m + m).to_array();
        for i in 0..8 {
            let t = (a_arr[i] & 0xFFFF_FFFF) * (b_arr[i] & 0xFFFF_FFFF);
            let want = a_arr[i]
                .wrapping_add(b_arr[i])
                .wrapping_add(t.wrapping_mul(2));
            assert_eq!(blamka[i], want, "lane {i}: BlaMka");
        }
    }

    /// `U64x8::transpose8` against its definition, `out[i][j] == rows[j][i]`.
    ///
    /// Every one of the 64 input words is distinct (row·100 + lane), so a
    /// transpose that drops, duplicates or misroutes any word fails, and the
    /// fixture is asserted not to be symmetric, so an identity "transpose"
    /// fails too. Transposing twice must return the input.
    /// Every `i8` value through `I8x16`/`I8x32::saturating_abs` as the facade
    /// resolves them on this build: on x86 the SSSE3 intrinsic (v3, v4,
    /// native) or its scalar fallback (a baseline build, e.g. CI's `tests/*`
    /// jobs, whose RUSTFLAGS drop `target-cpu`); on the x86-64-v2 arm, NEON
    /// and wasm, that arm's own type. Lives here, not in `simd_avx512.rs`,
    /// whose test modules are `avx512f`-only.
    #[test]
    fn saturating_abs_is_exact_for_all_256_i8_values() {
        let all: [i8; 256] = core::array::from_fn(|i| i as u8 as i8);
        for c in all.chunks_exact(16) {
            let v: [i8; 16] = c.try_into().unwrap();
            assert_eq!(I8x16::from_array(v).saturating_abs().to_array(), v.map(i8::saturating_abs));
        }
        for c in all.chunks_exact(32) {
            let v: [i8; 32] = c.try_into().unwrap();
            assert_eq!(I8x32::from_array(v).saturating_abs().to_array(), v.map(i8::saturating_abs));
        }
    }

    /// The x86 256-bit integer methods that had no test on any stable arm,
    /// each checked lane-by-lane against a scalar reference on asymmetric
    /// data. They run on the AVX2, AVX-512 and AVX-without-AVX2 realizations;
    /// a swapped operand, swapped 128-bit halves or a wrong intrinsic fails.
    #[cfg(all(
        feature = "std",
        target_arch = "x86_64",
        not(all(target_feature = "sse4.2", not(target_feature = "avx")))
    ))]
    #[test]
    fn x86_256bit_integer_methods_match_scalar() {
        use crate::simd_avx2::{U16x16, U8x32};
        use crate::simd_avx512::{I16x16, I8x32};

        let a16: [u16; 16] = core::array::from_fn(|i| (i as u16).wrapping_mul(4_001).wrapping_add(7));
        let b16: [u16; 16] = core::array::from_fn(|i| (i as u16).wrapping_mul(331).wrapping_add(60_013));
        let (va, vb) = (U16x16::from_array(a16), U16x16::from_array(b16));
        let want: [u16; 16] = core::array::from_fn(|i| a16[i].wrapping_mul(b16[i]));
        assert_eq!(va.mullo(vb).to_array(), want, "U16x16::mullo");

        // Bit i of IMM takes dword i (u16 lanes 2i, 2i+1) from `other`.
        const IMM: i32 = 0b1010_0110;
        let want: [u16; 16] = core::array::from_fn(|i| if IMM >> (i / 2) & 1 == 1 { b16[i] } else { a16[i] });
        assert_eq!(va.blend_epi32::<IMM>(vb).to_array(), want, "U16x16::blend_epi32");

        let table: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(3).wrapping_add(1));
        let idx: [u8; 32] = core::array::from_fn(|i| match i % 5 {
            0 => 0x80 | i as u8, // high bit set: zero
            _ => (i as u8).wrapping_mul(7) & 0x0f,
        });
        let want: [u8; 32] = core::array::from_fn(|j| {
            if idx[j] & 0x80 != 0 {
                0
            } else {
                table[(j / 16) * 16 + (idx[j] & 0x0f) as usize]
            }
        });
        let got = U8x32::from_array(table)
            .shuffle_bytes(U8x32::from_array(idx))
            .to_array();
        assert_eq!(got, want, "U8x32::shuffle_bytes");

        let x8: [i8; 32] = core::array::from_fn(|i| (i as i8).wrapping_mul(37).wrapping_sub(60));
        let y8: [i8; 32] = core::array::from_fn(|i| (i as i8).wrapping_mul(-23).wrapping_add(5));
        let want = (0..32).fold(0u32, |m, i| m | ((x8[i] > y8[i]) as u32) << i);
        assert!(want != 0 && want != u32::MAX, "fixture must mix both outcomes");
        assert_eq!(I8x32::from_array(x8).cmp_gt(I8x32::from_array(y8)), want, "I8x32::cmp_gt");

        let x16: [i16; 16] = core::array::from_fn(|i| (i as i16) * 2_111 - 15_000);
        let y16: [i16; 16] = core::array::from_fn(|i| if i < 8 { 1_000 - (i as i16) * 900 } else { -4_000 });
        let want = (0..16).fold(0u16, |m, i| m | ((x16[i] > y16[i]) as u16) << i);
        assert!(want & 0xff != want >> 8, "halves must differ so a half swap shows");
        assert_eq!(I16x16::from_array(x16).cmp_gt(I16x16::from_array(y16)), want, "I16x16::cmp_gt");
    }

    /// `simd_avx2::dot_i8` is an exact signed dot product of the first
    /// `min(a.len(), b.len())` bytes, read as `i8`. Three failure modes are
    /// pinned: the old `maddubs` form saturated i16 at `a = b = 127`
    /// (`255 * 127 * 2 > i16::MAX` after the `^ 0x80` bias), an unfolded i32
    /// accumulator wraps on long inputs, and a shorter `b` was read past its
    /// end. On the AVX-without-AVX2 arm the same name is `simd_avx::dot_i8`.
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "sse4.2", not(target_feature = "avx")))
    ))]
    #[test]
    fn simd_avx2_dot_i8_is_exact() {
        use crate::simd_avx2::dot_i8 as dot;
        let reference = |a: &[u8], b: &[u8]| -> i64 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| (x as i8 as i64) * (y as i8 as i64))
                .sum()
        };
        for &(x, y) in &[(127u8, 127u8), (0x80, 0x80), (127, 0x80), (0x80, 127), (0xff, 1)] {
            for len in [0, 1, 15, 16, 17, 31, 32, 33, 64, 100] {
                let (a, b) = (vec![x; len], vec![y; len]);
                assert_eq!(dot(&a, &b), reference(&a, &b), "x={x:#x} y={y:#x} len={len}");
            }
        }
        let a: Vec<u8> = (0..1000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let b: Vec<u8> = (0..1000u32)
            .map(|i| (i.wrapping_mul(40_503) >> 5) as u8)
            .collect();
        assert_eq!(dot(&a, &b), reference(&a, &b));
        assert_eq!(dot(&a[..999], &b), reference(&a[..999], &b[..999]));
        assert_eq!(dot(&a, &b[..40]), reference(&a[..40], &b[..40]));
        // 1.5 Mi products of 16_384 sum to ~2.6e10, past i32::MAX.
        let n = 3 << 19;
        let big = vec![0x80u8; n];
        assert!(16_384 * n as i64 > i32::MAX as i64);
        assert_eq!(dot(&big, &big), 16_384 * n as i64);
    }

    /// `F32x8::mul_add` is FUSED on every arm: one rounding, not two. With
    /// `x = 1 + 2^-12`, `x * x = 1 + 2^-11 + 2^-24` exactly; rounded to f32
    /// that is `1 + 2^-11` (a tie, to even), so an unfused `x * x - (1 + 2^-11)`
    /// gives 0 while the fused form keeps the `2^-24`. On the AVX-without-FMA
    /// arm this runs the per-lane fallback, and under `qemu -cpu SandyBridge`
    /// an ungated FMA3 instruction would fault instead.
    #[test]
    fn f32x8_mul_add_is_fused() {
        let x = 1.0f32 + f32::EPSILON * 2048.0; // 1 + 2^-12
        let c = -(1.0f32 + f32::EPSILON * 4096.0); // -(1 + 2^-11)
        assert_eq!(x * x + c, 0.0, "fixture must separate fused from unfused");
        let got = F32x8::splat(x).mul_add(F32x8::splat(x), F32x8::splat(c));
        assert_eq!(got.to_array(), [f32::EPSILON / 2.0; 8]); // 2^-24
        let lanes = F32x8::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let r = lanes
            .mul_add(F32x8::splat(2.0), F32x8::splat(0.5))
            .to_array();
        assert_eq!(r, [2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5, 16.5]);
    }

    #[test]
    fn u64x8_transpose8_matches_the_index_map() {
        use super::U64x8;

        let rows_arr: [[u64; 8]; 8] = core::array::from_fn(|r| core::array::from_fn(|c| (r * 100 + c) as u64));
        assert!(
            (0..8).any(|r| (0..8).any(|c| rows_arr[r][c] != rows_arr[c][r])),
            "fixture is symmetric, so identity would pass"
        );
        let rows = rows_arr.map(U64x8::from_array);

        let out = U64x8::transpose8(rows).map(|v| v.to_array());
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(out[i][j], rows_arr[j][i], "out[{i}] lane {j}");
            }
        }
        let back = U64x8::transpose8(U64x8::transpose8(rows)).map(|v| v.to_array());
        assert_eq!(back, rows_arr, "transpose is not an involution");
    }

    /// The BLAKE3 shuffle surface on `U32x16`, checked against the REAL x86
    /// intrinsics it reproduces — applied to each 256-bit half.
    ///
    /// `U32x16` holds two `__m256i` worth of lanes, and BLAKE3's `hash_many`
    /// is either lane-wise or confined within a 128-/256-bit lane, so the two
    /// 8-lane groups run independently in one vector at DEGREE 16. This test
    /// proves that equivalence rather than assuming it: each half of the
    /// `U32x16` result must equal the corresponding 256-bit intrinsic applied
    /// to that half's inputs.
    ///
    /// Load-bearing because the bodies are index loops. Nothing about them is
    /// self-evidently `_mm256_unpacklo_epi32`, and a subtly-wrong interleave
    /// yields wrong hashes, not a compile error.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn u32x16_blake3_shuffles_match_x86_intrinsics_per_half() {
        use core::arch::x86_64::*;

        // Distinct value per lane, so any misplaced lane is visible.
        let a_arr: [u32; 16] = core::array::from_fn(|i| 0x1000_0000 | (i as u32) << 8 | i as u32);
        let b_arr: [u32; 16] = core::array::from_fn(|i| 0x2000_0000 | (i as u32) << 8 | i as u32);
        let (a, b) = (U32x16::from_array(a_arr), U32x16::from_array(b_arr));

        // SAFETY: guarded by `target_feature = "avx2"` on this test.
        unsafe {
            let load = |src: &[u32; 16], half: usize| _mm256_loadu_si256(src.as_ptr().add(half * 8) as *const __m256i);
            let read = |v: __m256i| -> [u32; 8] {
                let mut out = [0u32; 8];
                _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, v);
                out
            };
            // Assert `got`'s two halves against the 256-bit intrinsic applied
            // to each half's own inputs.
            let check = |got: U32x16, want: fn(__m256i, __m256i) -> __m256i, name: &str| {
                let g = got.to_array();
                for half in 0..2 {
                    let expect = read(want(load(&a_arr, half), load(&b_arr, half)));
                    assert_eq!(&g[half * 8..half * 8 + 8], &expect[..], "{name}, half {half}");
                }
            };

            check(a.interleave_lo_u32(b), |x, y| _mm256_unpacklo_epi32(x, y), "interleave_lo_u32");
            check(a.interleave_hi_u32(b), |x, y| _mm256_unpackhi_epi32(x, y), "interleave_hi_u32");
            check(a.interleave_lo_u64(b), |x, y| _mm256_unpacklo_epi64(x, y), "interleave_lo_u64");
            check(a.interleave_hi_u64(b), |x, y| _mm256_unpackhi_epi64(x, y), "interleave_hi_u64");
            check(a.concat_lo_halves(b), |x, y| _mm256_permute2x128_si256(x, y, 0x20), "concat_lo_halves");
            check(a.concat_hi_halves(b), |x, y| _mm256_permute2x128_si256(x, y, 0x31), "concat_hi_halves");

            // BLAKE3 rotates RIGHT by 16/12/8/7 -> rotl(32 - n). Assert against
            // upstream's exact `srli | slli` form, not a reformulation of ours.
            // Unrolled because the shift intrinsics take const immediates --
            // which also mirrors upstream's four separate rot fns one-to-one.
            let rot = |got: U32x16, want: fn(__m256i) -> __m256i, name: &str| {
                let g = got.to_array();
                for half in 0..2 {
                    let expect = read(want(load(&a_arr, half)));
                    assert_eq!(&g[half * 8..half * 8 + 8], &expect[..], "{name}, half {half}");
                }
            };
            rot(a.rotate_left(16), |x| _mm256_or_si256(_mm256_srli_epi32(x, 16), _mm256_slli_epi32(x, 16)), "rot16");
            rot(a.rotate_left(20), |x| _mm256_or_si256(_mm256_srli_epi32(x, 12), _mm256_slli_epi32(x, 20)), "rot12");
            rot(a.rotate_left(24), |x| _mm256_or_si256(_mm256_srli_epi32(x, 8), _mm256_slli_epi32(x, 24)), "rot8");
            rot(a.rotate_left(25), |x| _mm256_or_si256(_mm256_srli_epi32(x, 7), _mm256_slli_epi32(x, 25)), "rot7");
        }
    }

    /// The same six methods pinned lane-by-lane with no intrinsics, so every
    /// backend — scalar / avx512 / neon / wasm / nightly — is held to the
    /// identical permutation on machines where the x86 oracle cannot run.
    #[test]
    fn u32x16_blake3_shuffles_are_lane_exact() {
        let a: [u32; 16] = core::array::from_fn(|i| 10 + i as u32);
        let b: [u32; 16] = core::array::from_fn(|i| 30 + i as u32);
        let (va, vb) = (U32x16::from_array(a), U32x16::from_array(b));

        // Per 128-bit quad q: lanes 4q..4q+4, independently in each quad.
        assert_eq!(
            va.interleave_lo_u32(vb).to_array(),
            [10, 30, 11, 31, 14, 34, 15, 35, 18, 38, 19, 39, 22, 42, 23, 43]
        );
        assert_eq!(
            va.interleave_hi_u32(vb).to_array(),
            [12, 32, 13, 33, 16, 36, 17, 37, 20, 40, 21, 41, 24, 44, 25, 45]
        );
        assert_eq!(
            va.interleave_lo_u64(vb).to_array(),
            [10, 11, 30, 31, 14, 15, 34, 35, 18, 19, 38, 39, 22, 23, 42, 43]
        );
        assert_eq!(
            va.interleave_hi_u64(vb).to_array(),
            [12, 13, 32, 33, 16, 17, 36, 37, 20, 21, 40, 41, 24, 25, 44, 45]
        );
        // Per 256-bit half h: lanes 8h..8h+8.
        assert_eq!(
            va.concat_lo_halves(vb).to_array(),
            [10, 11, 12, 13, 30, 31, 32, 33, 18, 19, 20, 21, 38, 39, 40, 41]
        );
        assert_eq!(
            va.concat_hi_halves(vb).to_array(),
            [14, 15, 16, 17, 34, 35, 36, 37, 22, 23, 24, 25, 42, 43, 44, 45]
        );
    }

    /// `exchange::<G>` composes a complete 16x16 transpose over four stages.
    ///
    /// This is the control the codegen oracle's driver applies to
    /// `transpose_16x16_composed`, brought into the test suite so the library
    /// method is checked and not merely its probe-local twin. A packed-but-
    /// wrong shuffle network would pass a codegen histogram and fail here.
    ///
    /// Note the semantics differ from `interleave_*` / `concat_*` above: those
    /// mirror x86's per-128-bit-lane `unpack`, whereas `exchange` pairs lane
    /// `c` with lane `c ^ G` across the whole vector. They are different
    /// permutations and neither substitutes for the other.
    #[test]
    fn u32x16_exchange_stages_compose_a_transpose() {
        fn stage<const G: usize>(m: &mut [U32x16; 16]) {
            for r in 0..16 {
                if r & G == 0 {
                    let (lo, hi) = m[r].exchange::<G>(m[r | G]);
                    m[r] = lo;
                    m[r | G] = hi;
                }
            }
        }

        // Row r, lane c = r*16 + c. A transpose must yield row r, lane c = c*16 + r.
        let mut m: [U32x16; 16] =
            core::array::from_fn(|r| U32x16::from_array(core::array::from_fn(|c| (r * 16 + c) as u32)));

        stage::<1>(&mut m);
        stage::<2>(&mut m);
        stage::<4>(&mut m);
        stage::<8>(&mut m);

        for (r, row) in m.iter().enumerate() {
            let want: [u32; 16] = core::array::from_fn(|c| (c * 16 + r) as u32);
            assert_eq!(row.to_array(), want, "row {r} after four exchange stages");
        }
    }

    /// Each granularity in isolation, pinned lane-by-lane, so a backend that
    /// gets one stage wrong is not masked by the composition above.
    #[test]
    fn u32x16_exchange_is_lane_exact_per_granularity() {
        let a: [u32; 16] = core::array::from_fn(|i| 10 + i as u32);
        let b: [u32; 16] = core::array::from_fn(|i| 30 + i as u32);
        let (va, vb) = (U32x16::from_array(a), U32x16::from_array(b));

        // lo[c] = a[c] when c & G == 0 else b[c ^ G]
        // hi[c] = b[c] when c & G != 0 else a[c ^ G]
        for g in [1usize, 2, 4, 8] {
            let (lo, hi) = match g {
                1 => va.exchange::<1>(vb),
                2 => va.exchange::<2>(vb),
                4 => va.exchange::<4>(vb),
                _ => va.exchange::<8>(vb),
            };
            let want_lo: [u32; 16] = core::array::from_fn(|c| if c & g == 0 { a[c] } else { b[c ^ g] });
            let want_hi: [u32; 16] = core::array::from_fn(|c| if c & g != 0 { b[c] } else { a[c ^ g] });
            assert_eq!(lo.to_array(), want_lo, "exchange::<{g}> lo");
            assert_eq!(hi.to_array(), want_hi, "exchange::<{g}> hi");
        }
    }

    /// `U32x8`'s shuffle + rotate surface, checked against the REAL x86
    /// intrinsics it claims to reproduce.
    ///
    /// This is the load-bearing test for the BLAKE3 `rust_avx2.rs` port. Those
    /// six methods have plain index-loop bodies, so nothing about them is
    /// self-evidently equal to `_mm256_unpacklo_epi32` and friends — and the
    /// per-128-bit-lane semantics are exactly the kind of thing an "obvious"
    /// whole-vector implementation gets wrong while still looking reasonable.
    /// A transpose built on a subtly-wrong interleave produces wrong hashes,
    /// not a compile error.
    ///
    /// Gated on `target_feature = "avx2"` because it calls the intrinsics
    /// directly as the oracle. The methods themselves are backend-agnostic;
    /// `u32x8_shuffle_surface_is_lane_exact` below covers them everywhere.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn u32x8_shuffles_match_x86_intrinsics() {
        use super::U32x8;
        use core::arch::x86_64::*;

        // Distinct values in every lane, so any misplaced lane is visible.
        let a_arr: [u32; 8] = [
            0x1000_0000, 0x1100_0001, 0x1200_0002, 0x1300_0003, 0x1400_0004, 0x1500_0005, 0x1600_0006, 0x1700_0007,
        ];
        let b_arr: [u32; 8] = [
            0x2000_0000, 0x2100_0001, 0x2200_0002, 0x2300_0003, 0x2400_0004, 0x2500_0005, 0x2600_0006, 0x2700_0007,
        ];
        let (a, b) = (U32x8::from_array(a_arr), U32x8::from_array(b_arr));

        // SAFETY: guarded by `target_feature = "avx2"` on this test.
        unsafe {
            let va = _mm256_loadu_si256(a_arr.as_ptr() as *const __m256i);
            let vb = _mm256_loadu_si256(b_arr.as_ptr() as *const __m256i);
            let read = |v: __m256i| -> [u32; 8] {
                let mut out = [0u32; 8];
                _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, v);
                out
            };

            assert_eq!(
                a.interleave_lo_u32(b).to_array(),
                read(_mm256_unpacklo_epi32(va, vb)),
                "interleave_lo_u32 != _mm256_unpacklo_epi32"
            );
            assert_eq!(
                a.interleave_hi_u32(b).to_array(),
                read(_mm256_unpackhi_epi32(va, vb)),
                "interleave_hi_u32 != _mm256_unpackhi_epi32"
            );
            assert_eq!(
                a.interleave_lo_u64(b).to_array(),
                read(_mm256_unpacklo_epi64(va, vb)),
                "interleave_lo_u64 != _mm256_unpacklo_epi64"
            );
            assert_eq!(
                a.interleave_hi_u64(b).to_array(),
                read(_mm256_unpackhi_epi64(va, vb)),
                "interleave_hi_u64 != _mm256_unpackhi_epi64"
            );
            assert_eq!(
                a.concat_lo_halves(b).to_array(),
                read(_mm256_permute2x128_si256(va, vb, 0x20)),
                "concat_lo_halves != _mm256_permute2x128_si256(_, _, 0x20)"
            );
            assert_eq!(
                a.concat_hi_halves(b).to_array(),
                read(_mm256_permute2x128_si256(va, vb, 0x31)),
                "concat_hi_halves != _mm256_permute2x128_si256(_, _, 0x31)"
            );

            // BLAKE3 rotates RIGHT by 16/12/8/7, expressed as rotl(32 - n).
            // Upstream implements each as `srli | slli`; assert against that
            // exact form, not against a reformulation of our own. Written out
            // four times rather than looped because the shift intrinsics take
            // const immediates -- which also makes this mirror upstream's four
            // separate `rot16` / `rot12` / `rot8` / `rot7` functions one-to-one.
            assert_eq!(
                a.rotate_left(16).to_array(),
                read(_mm256_or_si256(_mm256_srli_epi32(va, 16), _mm256_slli_epi32(va, 16))),
                "rotate_left(16) != upstream rot16"
            );
            assert_eq!(
                a.rotate_left(20).to_array(),
                read(_mm256_or_si256(_mm256_srli_epi32(va, 12), _mm256_slli_epi32(va, 20))),
                "rotate_left(20) != upstream rot12"
            );
            assert_eq!(
                a.rotate_left(24).to_array(),
                read(_mm256_or_si256(_mm256_srli_epi32(va, 8), _mm256_slli_epi32(va, 24))),
                "rotate_left(24) != upstream rot8"
            );
            assert_eq!(
                a.rotate_left(25).to_array(),
                read(_mm256_or_si256(_mm256_srli_epi32(va, 7), _mm256_slli_epi32(va, 25))),
                "rotate_left(25) != upstream rot7"
            );
        }
    }

    /// The same six methods, asserted lane-by-lane against their documented
    /// index formulas — on EVERY backend, with no intrinsics involved.
    ///
    /// The intrinsic test above can only run where AVX2 exists. This one
    /// pins the contract on scalar / avx512 / any future arm, so a backend
    /// cannot quietly diverge on a machine where the oracle is unavailable.
    #[test]
    fn u32x8_shuffle_surface_is_lane_exact() {
        use super::U32x8;

        let a: [u32; 8] = [10, 11, 12, 13, 14, 15, 16, 17];
        let b: [u32; 8] = [20, 21, 22, 23, 24, 25, 26, 27];
        let (va, vb) = (U32x8::from_array(a), U32x8::from_array(b));

        assert_eq!(va.interleave_lo_u32(vb).to_array(), [10, 20, 11, 21, 14, 24, 15, 25]);
        assert_eq!(va.interleave_hi_u32(vb).to_array(), [12, 22, 13, 23, 16, 26, 17, 27]);
        assert_eq!(va.interleave_lo_u64(vb).to_array(), [10, 11, 20, 21, 14, 15, 24, 25]);
        assert_eq!(va.interleave_hi_u64(vb).to_array(), [12, 13, 22, 23, 16, 17, 26, 27]);
        assert_eq!(va.concat_lo_halves(vb).to_array(), [10, 11, 12, 13, 20, 21, 22, 23]);
        assert_eq!(va.concat_hi_halves(vb).to_array(), [14, 15, 16, 17, 24, 25, 26, 27]);

        for n in [0u32, 1, 7, 16, 20, 24, 25, 31] {
            let got = va.rotate_left(n).to_array();
            for i in 0..8 {
                assert_eq!(got[i], a[i].rotate_left(n), "lane {i} rotate_left({n})");
            }
        }
    }

    #[test]
    fn f32x16_add_sub_mul_div() {
        let a = F32x16::splat(6.0);
        let b = F32x16::splat(2.0);
        assert!(((a + b).reduce_sum() - 128.0).abs() < 1e-4);
        assert!(((a - b).reduce_sum() - 64.0).abs() < 1e-4);
        assert!(((a * b).reduce_sum() - 192.0).abs() < 1e-4);
        assert!(((a / b).reduce_sum() - 48.0).abs() < 1e-4);
    }

    #[test]
    fn f32x16_mul_add_fma() {
        let a = F32x16::splat(2.0);
        let b = F32x16::splat(3.0);
        let c = F32x16::splat(1.0);
        let r = a.mul_add(b, c);
        assert!((r.reduce_sum() - 112.0).abs() < 1e-4);
    }

    #[test]
    fn f32x16_mask_select() {
        let a =
            F32x16::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
        let threshold = F32x16::splat(8.5);
        let mask = a.simd_lt(threshold);
        let result = mask.select(F32x16::splat(1.0), F32x16::splat(0.0));
        assert!((result.reduce_sum() - 8.0).abs() < 1e-6);
    }

    #[test]
    fn f64x8_splat_reduce_sum() {
        let v = F64x8::splat(3.0);
        assert!((v.reduce_sum() - 24.0).abs() < 1e-10);
    }

    #[test]
    fn f64x8_from_array_roundtrip() {
        let data: [f64; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let v = F64x8::from_array(data);
        assert_eq!(v.to_array(), data);
    }

    #[test]
    fn f64x8_mul_add() {
        let a = F64x8::splat(2.0);
        let b = F64x8::splat(3.0);
        let c = F64x8::splat(1.0);
        let r = a.mul_add(b, c);
        assert!((r.reduce_sum() - 56.0).abs() < 1e-10);
    }

    #[test]
    fn f32x16_abs_neg() {
        let a = F32x16::splat(-5.0);
        assert!((a.abs().reduce_sum() - 80.0).abs() < 1e-4);
        let b = F32x16::splat(3.0);
        assert!(((-b).reduce_sum() - (-48.0)).abs() < 1e-4);
    }

    #[test]
    fn f32x16_from_slice_to_slice() {
        let data: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let v = F32x16::from_slice(&data);
        let mut out = vec![0.0f32; 20];
        v.copy_to_slice(&mut out);
        assert_eq!(&out[..16], &data[..16]);
    }

    #[test]
    fn u32x16_variable_shifts_match_per_lane_shifts() {
        // Distinct value and count per lane, every count 0..32 used, so a
        // backend that shifted by lane 0's count or a uniform count fails.
        for base in 0..2u32 {
            let a: [u32; 16] = core::array::from_fn(|i| 0x9E37_79B9u32.rotate_left(i as u32 * 5 + base));
            let n: [u32; 16] = core::array::from_fn(|i| (i as u32 * 7 + base * 16) % 32);
            let (va, vn) = (U32x16::from_array(a), U32x16::from_array(n));
            let l = (va << vn).to_array();
            let r = (va >> vn).to_array();
            for i in 0..16 {
                assert_eq!(l[i], a[i] << n[i], "shl lane {i}");
                assert_eq!(r[i], a[i] >> n[i], "shr lane {i}");
            }
        }
    }

    #[test]
    fn pow2n_from_int_is_exactly_two_to_the_clamped_n() {
        // Every integral n in [-200, 200] (so both clamp ends are crossed),
        // checked bit for bit against the scalar exponent-field rule.
        let ns: Vec<f32> = (-200..=200).map(|n| n as f32).collect();
        for chunk in ns.chunks(16) {
            let mut lanes = [0.0f32; 16];
            lanes[..chunk.len()].copy_from_slice(chunk);
            let got = pow2n_from_int(F32x16::from_array(lanes)).to_array();
            for (&n, &g) in lanes.iter().zip(&got) {
                let k = ((n as i32).clamp(-126, 127) + 127) as u32;
                assert_eq!(g.to_bits(), k << 23, "n={n}");
            }
        }
        assert_eq!(pow2n_from_int(F32x16::splat(0.0)).to_array(), [1.0; 16]);
        assert_eq!(pow2n_from_int(F32x16::splat(-126.0)).to_array(), [f32::MIN_POSITIVE; 16]);
    }

    #[test]
    fn simd_exp_f32_basic() {
        let zero = F32x16::splat(0.0);
        let result = simd_exp_f32(zero);
        assert!((result.reduce_sum() / 16.0 - 1.0).abs() < 1e-4);
    }

    #[test]
    fn simd_exp_f32_handles_positive_infinity() {
        // Once returned ~0.5 (i32 overflow in pow2n_from_int), then a
        // finite 1.7e38 from the clamp. IEEE exp(+Inf) is +Inf.
        let inf = F32x16::splat(f32::INFINITY);
        let result = simd_exp_f32(inf);
        let arr = result.to_array();
        for &v in &arr {
            assert_eq!(v, f32::INFINITY, "exp(+Inf) must be +Inf, got {}", v);
        }
    }

    #[test]
    fn simd_exp_f32_handles_negative_infinity() {
        // IEEE exp(-Inf) is +0.0 (it used to be ~1.2e-38 from the clamp).
        let neg_inf = F32x16::splat(f32::NEG_INFINITY);
        let result = simd_exp_f32(neg_inf);
        let arr = result.to_array();
        for &v in &arr {
            assert_eq!(v.to_bits(), 0.0f32.to_bits(), "exp(-Inf) must be +0.0, got {}", v);
        }
    }

    #[test]
    fn simd_exp_f32_propagates_nan() {
        // simd_clamp is max(lo).min(hi); _mm512_max_ps returns the SECOND
        // operand on NaN, so without the nan_mask save/restore, NaN would
        // be silently clamped to -87.336 → exp ≈ 1.4e-38 (a tiny finite
        // value pretending to be valid). With the mask, NaN propagates.
        // Per codex review on PR #142.
        let nan = F32x16::splat(f32::NAN);
        let result = simd_exp_f32(nan);
        let arr = result.to_array();
        for &v in &arr {
            assert!(v.is_nan(), "exp(NaN) must propagate NaN, got {}", v);
        }
    }

    #[test]
    fn simd_exp_f32_propagates_nan_per_lane() {
        // Mixed input: lanes 0,4,8,12 are NaN; rest are 0.0. Verify that
        // NaN propagates only in those lanes; the others compute exp(0)=1.
        let mut data = [0.0f32; 16];
        for i in (0..16).step_by(4) {
            data[i] = f32::NAN;
        }
        let result = simd_exp_f32(F32x16::from_array(data));
        let arr = result.to_array();
        for (i, &v) in arr.iter().enumerate() {
            if i % 4 == 0 {
                assert!(v.is_nan(), "lane {} should be NaN, got {}", i, v);
            } else {
                assert!((v - 1.0).abs() < 1e-4, "lane {} should be exp(0)=1, got {}", i, v);
            }
        }
    }

    #[test]
    fn simd_exp_f32_handles_large_positive() {
        // Without the clamp, x = 200 produced n = 288, ni + 127 = 415 which
        // is still in u32 range so didn't panic, but the resulting bits were
        // outside valid f32 exponent range, producing garbage that masqueraded
        // as a "valid" answer.
        // IEEE: exp(200) overflows to +Inf.
        let big = F32x16::splat(200.0);
        let result = simd_exp_f32(big);
        let arr = result.to_array();
        for &v in &arr {
            assert_eq!(v, f32::INFINITY, "exp(200) must overflow to +Inf, got {}", v);
        }
    }

    /// The exact op sequence of `simd_exp_f32`, one lane, in plain scalar
    /// f32. Scalar `*`, `+` and `floor` round identically on every target,
    /// so a vector kernel that matches this bit for bit gives the same bits
    /// on every backend, wasm included.
    fn exp_reference_lane(x: f32) -> f32 {
        if x.is_nan() {
            return f32::NAN;
        }
        let xc = x.max(-110.0).min(super::OVERFLOW_X);
        let n = (xc * (1.0 / core::f32::consts::LN_2) + 0.5).floor();
        let r = xc - n * super::LN2_HI;
        let r = r - n * super::LN2_LO;
        let p = super::EXP_P
            .iter()
            .skip(1)
            .fold(super::EXP_P[0], |p, &c| p * r + c);
        let poly = (p * (r * r) + r) + 1.0;
        let (n, post) = if n > 127.0 {
            (n - 1.0, 2.0)
        } else if n < -126.0 {
            (n + 64.0, super::TWO_POW_NEG_64)
        } else {
            (n, 1.0)
        };
        let scale = f32::from_bits((((n as i32).clamp(-126, 127) + 127) as u32) << 23);
        poly * scale * post
    }

    /// FAILS IF: `simd_exp_f32` uses a fused or tie-dependent operation, so
    /// its bits could differ between backends.
    #[test]
    fn simd_exp_f32_matches_the_unfused_scalar_sequence_bit_for_bit() {
        let mut xs: Vec<f32> = (0..=20_000).map(|i| -110.0 + i as f32 * 0.01).collect();
        // ties of x/ln2 + 0.5, the overflow edge, specials
        xs.extend((-150..=128).map(|k| (k as f32 + 0.5) * core::f32::consts::LN_2));
        xs.extend([f32::INFINITY, f32::NEG_INFINITY, super::OVERFLOW_X, 88.72, -103.9, 0.0, -0.0, f32::MIN_POSITIVE]);
        while xs.len() % 16 != 0 {
            xs.push(1.0);
        }
        for chunk in xs.chunks_exact(16) {
            let got = simd_exp_f32(F32x16::from_slice(chunk)).to_array();
            for (&x, g) in chunk.iter().zip(got) {
                let want = exp_reference_lane(x);
                assert_eq!(g.to_bits(), want.to_bits(), "exp({x}): got {g:e}, want {want:e}");
            }
        }
    }

    /// FAILS IF: the polynomial is too short. Measured against a correctly
    /// rounded reference (`exp` in `f64`, rounded once) over the normal-result
    /// range, the worst case sits at reduced argument |r| = ln2/2.
    #[test]
    fn simd_exp_f32_is_within_2_ulp_of_the_correctly_rounded_result() {
        fn key(x: f32) -> i64 {
            let i = x.to_bits() as i32;
            if i < 0 {
                -((i & i32::MAX) as i64) - 1
            } else {
                i as i64
            }
        }
        let n = 1 << 16;
        let xs: Vec<f32> = (0..n)
            .map(|i| -87.0 + 175.5 * (i as f32 / n as f32))
            .collect();
        let mut worst = (0i64, 0.0f32);
        for chunk in xs.chunks_exact(16) {
            let got = simd_exp_f32(F32x16::from_slice(chunk)).to_array();
            for (&x, g) in chunk.iter().zip(got) {
                let want = (x as f64).exp() as f32;
                let u = (key(g) - key(want)).abs();
                if u > worst.0 {
                    worst = (u, x);
                }
            }
        }
        assert!(worst.0 <= 2, "exp: {} ulp at x = {}", worst.0, worst.1);
    }

    // ── W1a-#9 parity: U64x8/U32x16 andnot + ternlog ────────────────────────
    //
    // The backends are compile-time exclusive, so "all three agree" is proven
    // by asserting the ACTIVE backend against an independent scalar reference
    // computed inline here, then running this suite under each cargo config
    // (.cargo/config.toml = AVX2, config-avx512.toml = AVX-512, and the
    // aarch64/wasm configs, which resolve U64x8 to the scalar backend).
    // The reference below is written from the Intel truth-table definition,
    // NOT by calling the primitive it checks.

    /// SplitMix64 — fixed seed, deterministic corpus (no dev-dependency).
    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Independent reference: bit i of the result is `(imm >> idx) & 1` where
    /// `idx = (a_i << 2) | (b_i << 1) | c_i`. Computed bit-by-bit on purpose —
    /// deliberately NOT the same shape as the implementation.
    fn ref_ternlog_u64(a: u64, b: u64, c: u64, imm: i32) -> u64 {
        let mut out = 0u64;
        for bit in 0..64 {
            let ab = (a >> bit) & 1;
            let bb = (b >> bit) & 1;
            let cb = (c >> bit) & 1;
            let idx = (ab << 2) | (bb << 1) | cb;
            if (imm as u64 >> idx) & 1 == 1 {
                out |= 1u64 << bit;
            }
        }
        out
    }

    /// Corpus: edge cases first, then a fixed-seed random tail. 8 lanes each.
    fn corpus_u64(n: usize) -> Vec<[u64; 8]> {
        let mut v: Vec<[u64; 8]> = vec![
            [0u64; 8],
            [u64::MAX; 8],
            [0x5555_5555_5555_5555; 8],
            [0xAAAA_AAAA_AAAA_AAAA; 8],
            [1, 0, u64::MAX, 0x8000_0000_0000_0000, 0xFFFF_FFFF, 0, 1 << 63, 7],
        ];
        let mut st = 0x0DDB_1A5E_5EED_1234u64;
        while v.len() < n {
            let mut lanes = [0u64; 8];
            for l in lanes.iter_mut() {
                *l = splitmix64(&mut st);
            }
            v.push(lanes);
        }
        v
    }

    /// G1 — `andnot` is set difference in the documented direction, and it is
    /// NOT the raw intrinsic's `!a & b`. The anti-half is the asymmetry
    /// assertion: a constant-zero or argument-swapped implementation fails.
    #[test]
    fn w1a9_andnot_is_self_minus_other_u64x8() {
        let corpus = corpus_u64(40);
        let mut asymmetric_seen = 0usize;
        for w in corpus.windows(2) {
            let (a, b) = (w[0], w[1]);
            let got = U64x8::from_array(a).andnot(U64x8::from_array(b)).to_array();
            for i in 0..8 {
                assert_eq!(got[i], a[i] & !b[i], "andnot lane {i}: {a:?} \\ {b:?}");
            }
            // Direction check: `self & !other` differs from `!self & other`
            // whenever the two masks are not equal-and-symmetric.
            let swapped: Vec<u64> = (0..8).map(|i| !a[i] & b[i]).collect();
            if (0..8).any(|i| got[i] != swapped[i]) {
                asymmetric_seen += 1;
            }
        }
        // Anti-vacuity: the direction must actually be observable on this
        // corpus, or the test above proves nothing about argument order.
        assert!(
            asymmetric_seen * 3 > corpus.len(),
            "andnot direction is unobservable on this corpus ({asymmetric_seen} asymmetric)"
        );
        // Identities.
        let x = U64x8::from_array(corpus[4]);
        assert!(x.andnot(x).to_array().iter().all(|&v| v == 0));
        assert_eq!(x.andnot(U64x8::splat(0)).to_array(), corpus[4]);
    }

    /// G2 — `ternlog` matches the independent truth-table reference for ALL
    /// 256 immediates over the whole corpus. Any collapsed arm, wrong index
    /// order, or dropped term fails.
    #[test]
    fn w1a9_ternlog_matches_truth_table_reference_all_256_imms() {
        let corpus = corpus_u64(24);
        // A hand-written subset of immediates is not enough — sweep all 256
        // via a macro-expanded const, since IMM is a const generic.
        macro_rules! sweep {
            ($($imm:literal),* $(,)?) => {$({
                for w in corpus.windows(3) {
                    let (a, b, c) = (w[0], w[1], w[2]);
                    let got = U64x8::from_array(a)
                        .ternlog::<$imm>(U64x8::from_array(b), U64x8::from_array(c))
                        .to_array();
                    for i in 0..8 {
                        assert_eq!(
                            got[i],
                            ref_ternlog_u64(a[i], b[i], c[i], $imm),
                            "ternlog imm={} lane={}", $imm, i
                        );
                    }
                }
            })*};
        }
        // All 256 truth tables.
        sweep!(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
            29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
            56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82,
            83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
            108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128,
            129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149,
            150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170,
            171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
            192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212,
            213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233,
            234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254,
            255
        );
    }

    /// The `I32x16` compare-to-bitmask and horizontal min/max methods at
    /// LANE EXTREMES. On the AVX2 backend these are two-half intrinsic
    /// realizations (PR #306, measured on the codegen oracle), and the two
    /// ways such a body goes wrong — the halves concatenated in the wrong
    /// order, or a reduction tree that drops a lane — are both invisible to a
    /// splat-only test. So: every lane distinct, the signed extremes placed at
    /// lane 0 / 7 / 8 / 15 (both edges of both halves), and the mask compared
    /// bit-for-bit against the scalar definition, LSB-first.
    #[test]
    fn i32x16_compare_bitmasks_and_reductions_at_lane_extremes() {
        use crate::simd::I32x16;
        // Lanes 0/7/8/15 carry the extremes; the rest are distinct, mixed-sign.
        let mut a = [0i32; 16];
        for (i, v) in a.iter_mut().enumerate() {
            *v = (i as i32 - 8) * 1_000_003;
        }
        a[0] = i32::MIN;
        a[7] = i32::MAX;
        a[8] = -1;
        a[15] = 0;
        let mut b = a;
        b.rotate_left(3); // same values, different lanes -> nontrivial gt pattern
        let (va, vb) = (I32x16::from_array(a), I32x16::from_array(b));

        let want_gt = (0..16).fold(0u16, |m, i| m | (((a[i] > b[i]) as u16) << i));
        let want_ge0 = (0..16).fold(0u16, |m, i| m | (((a[i] >= 0) as u16) << i));
        assert_eq!(va.gt_bitmask(vb), want_gt, "gt_bitmask lane order / sign");
        assert_eq!(vb.gt_bitmask(va), (0..16).fold(0u16, |m, i| m | (((b[i] > a[i]) as u16) << i)));
        assert_eq!(va.cmpge_zero_mask(), want_ge0, "cmpge_zero_mask");
        // Anti-vacuity: the patterns must exercise both halves and both edges.
        assert_ne!(want_gt & 0x00FF, 0);
        assert_ne!(want_gt & 0xFF00, 0);
        assert_ne!(want_gt, 0xFFFF);
        assert_eq!(want_ge0 & 1, 0, "lane 0 is i32::MIN, must be clear");
        assert_ne!(want_ge0 & (1 << 15), 0, "lane 15 is 0, must be set");
        assert_ne!(want_ge0 & (1 << 7), 0, "lane 7 is i32::MAX, must be set");
        assert_eq!(want_ge0 & (1 << 8), 0, "lane 8 is -1, must be clear");

        // Reductions: the extreme must be found wherever it sits, so walk it
        // through every lane position (a tree that drops a lane fails here).
        for pos in 0..16 {
            let mut m = a;
            m.swap(0, pos); // move i32::MIN to `pos`
            let mut x = a;
            x.swap(7, pos); // move i32::MAX to `pos`
            assert_eq!(I32x16::from_array(m).reduce_min(), i32::MIN, "reduce_min with MIN at lane {pos}");
            assert_eq!(I32x16::from_array(x).reduce_max(), i32::MAX, "reduce_max with MAX at lane {pos}");
        }
        assert_eq!(va.reduce_min(), *a.iter().min().unwrap());
        assert_eq!(va.reduce_max(), *a.iter().max().unwrap());
    }

    /// The same exhaustive sweep on the `U32x16` lane. On x86 this is a
    /// DISTINCT body from the `U64x8` one (a second generated ladder and a
    /// second two-input helper on the v3 arm; `_mm512_ternarylogic_epi32` vs
    /// `_epi64` on v4), so the `U64x8` sweep above proves nothing about it —
    /// before this test, x86 covered the `U32x16` body at two immediates.
    #[test]
    fn w1a9_u32x16_ternlog_matches_truth_table_reference_all_256_imms() {
        let mut st = 0x5EED_0F32_5EED_0F32_u64;
        let mut corpus: Vec<[u32; 16]> = Vec::with_capacity(24);
        corpus.push([0xF0F0_F0F0; 16]);
        corpus.push([0xCCCC_CCCC; 16]);
        corpus.push([0xAAAA_AAAA; 16]);
        for _ in 0..21 {
            let mut a = [0u32; 16];
            for lane in a.iter_mut() {
                *lane = splitmix64(&mut st) as u32;
            }
            corpus.push(a);
        }
        macro_rules! sweep {
            ($($imm:literal),* $(,)?) => {$({
                for w in corpus.windows(3) {
                    let (a, b, c) = (w[0], w[1], w[2]);
                    let got = U32x16::from_array(a)
                        .ternlog::<$imm>(U32x16::from_array(b), U32x16::from_array(c))
                        .to_array();
                    for i in 0..16 {
                        let want = ref_ternlog_u64(a[i] as u64, b[i] as u64, c[i] as u64, $imm) as u32;
                        assert_eq!(got[i], want, "u32 ternlog imm={} lane={}", $imm, i);
                    }
                }
            })*};
        }
        sweep!(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
            29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
            56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82,
            83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107,
            108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128,
            129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149,
            150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170,
            171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
            192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212,
            213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233,
            234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254,
            255
        );
    }

    /// G3 — the named truth-table constants mean what their docs say, and each
    /// one is distinguishable from the others on real input (anti-vacuity: a
    /// table of aliases would pass a weaker test).
    #[test]
    fn w1a9_named_immediates_have_their_documented_meaning() {
        use super::ternlog;
        let a = U64x8::from_array([0xF0F0_F0F0_F0F0_F0F0; 8]);
        let b = U64x8::from_array([0xCCCC_CCCC_CCCC_CCCC; 8]);
        let c = U64x8::from_array([0xAAAA_AAAA_AAAA_AAAA; 8]);
        let (av, bv, cv) = (0xF0F0_F0F0_F0F0_F0F0u64, 0xCCCC_CCCC_CCCC_CCCCu64, 0xAAAA_AAAA_AAAA_AAAAu64);

        let and3 = a.ternlog::<{ ternlog::AND3 }>(b, c).to_array()[0];
        assert_eq!(and3, av & bv & cv, "AND3");
        let and2_andnot = a.ternlog::<{ ternlog::AND2_ANDNOT }>(b, c).to_array()[0];
        assert_eq!(and2_andnot, av & bv & !cv, "AND2_ANDNOT");
        let and_andnot2 = a.ternlog::<{ ternlog::AND_ANDNOT2 }>(b, c).to_array()[0];
        assert_eq!(and_andnot2, av & !bv & !cv, "AND_ANDNOT2");
        let or2_and = a.ternlog::<{ ternlog::OR2_AND }>(b, c).to_array()[0];
        assert_eq!(or2_and, (av | bv) & cv, "OR2_AND");
        let xor3 = a.ternlog::<{ ternlog::XOR3 }>(b, c).to_array()[0];
        assert_eq!(xor3, av ^ bv ^ cv, "XOR3");
        let maj3 = a.ternlog::<{ ternlog::MAJ3 }>(b, c).to_array()[0];
        assert_eq!(maj3, (av & bv) | (av & cv) | (bv & cv), "MAJ3");
        let and2 = a.ternlog::<{ ternlog::AND2 }>(b, c).to_array()[0];
        assert_eq!(and2, av & bv, "AND2 (c ignored)");
        let or3 = a.ternlog::<{ ternlog::OR3 }>(b, c).to_array()[0];
        assert_eq!(or3, av | bv | cv, "OR3");

        // Anti-vacuity: all eight are pairwise distinct on this input, so the
        // assertions above cannot be passing by aliasing.
        let all = [and3, and2_andnot, and_andnot2, or2_and, xor3, maj3, and2, or3];
        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(all[i], all[j], "named immediates {i} and {j} alias");
            }
        }
    }

    /// G4 — `ternlog::<0xC0>` (AND2, c ignored) equals plain `BitAnd`, and
    /// `ternlog` composed with `andnot` agrees with the two-step form. This is
    /// the bridge assertion: the new three-input primitive must not disagree
    /// with the operators already shipping on these types.
    #[test]
    fn w1a9_ternlog_agrees_with_existing_operators() {
        let corpus = corpus_u64(30);
        for w in corpus.windows(3) {
            let (a, b, c) = (U64x8::from_array(w[0]), U64x8::from_array(w[1]), U64x8::from_array(w[2]));
            assert_eq!(a.ternlog::<0xC0>(b, c).to_array(), (a & b).to_array(), "AND2 vs BitAnd");
            assert_eq!(a.ternlog::<0xFE>(b, c).to_array(), (a | b | c).to_array(), "OR3 vs BitOr");
            assert_eq!(a.ternlog::<0x96>(b, c).to_array(), (a ^ b ^ c).to_array(), "XOR3 vs BitXor");
            // Three-layer stack: (a & b) \ c, one instruction vs two steps.
            assert_eq!(
                a.ternlog::<0x40>(b, c).to_array(),
                (a & b).andnot(c).to_array(),
                "AND2_ANDNOT vs (a & b).andnot(c)"
            );
        }
    }

    /// G5 — the 32-bit-lane sibling carries the same semantics.
    #[test]
    fn w1a9_u32x16_andnot_and_ternlog() {
        let mut st = 0xC0FF_EE00_1234_5678u64;
        for _ in 0..40 {
            let mut a = [0u32; 16];
            let mut b = [0u32; 16];
            let mut c = [0u32; 16];
            for i in 0..16 {
                a[i] = splitmix64(&mut st) as u32;
                b[i] = splitmix64(&mut st) as u32;
                c[i] = splitmix64(&mut st) as u32;
            }
            let got = U32x16::from_array(a)
                .andnot(U32x16::from_array(b))
                .to_array();
            for i in 0..16 {
                assert_eq!(got[i], a[i] & !b[i], "u32 andnot lane {i}");
            }
            let t = U32x16::from_array(a)
                .ternlog::<0x40>(U32x16::from_array(b), U32x16::from_array(c))
                .to_array();
            for i in 0..16 {
                assert_eq!(t[i], a[i] & b[i] & !c[i], "u32 ternlog lane {i}");
            }
        }
    }
}

/// Parity of the `U16x32` surface against a plain-array reference, run on
/// whichever backend this build selected (AVX-512, AVX2, AVX, scalar, NEON,
/// wasm or nightly). The corpus mixes a fixed-seed generator with the edge
/// values a u16 lane can hit: 0, 1, 255, 256, 0x7FFF, 0x8000, 0xFFFF.
#[cfg(test)]
mod u16x32_facade_parity {
    use super::{F32x16, U16x32, U8x64};

    const EDGES: [u16; 7] = [0, 1, 255, 256, 0x7FFF, 0x8000, 0xFFFF];

    fn corpus() -> Vec<[u16; 32]> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 48) as u16
        };
        let mut out: Vec<[u16; 32]> = (0..64).map(|_| core::array::from_fn(|_| next())).collect();
        for &e in &EDGES {
            out.push([e; 32]);
        }
        out.push(core::array::from_fn(|i| EDGES[i % EDGES.len()]));
        out.push(core::array::from_fn(|i| EDGES[(i * 3 + 1) % EDGES.len()]));
        out
    }

    fn v(a: [u16; 32]) -> U16x32 {
        U16x32::from_array(a)
    }

    #[test]
    fn elementwise_ops_match_reference() {
        let c = corpus();
        let mut checked = 0;
        for a in &c {
            for b in &c {
                let (x, y) = (v(*a), v(*b));
                let r = |f: fn(u16, u16) -> u16| -> [u16; 32] { core::array::from_fn(|i| f(a[i], b[i])) };
                assert_eq!(x.simd_min(y).to_array(), r(u16::min), "simd_min {a:?} {b:?}");
                assert_eq!(x.simd_max(y).to_array(), r(u16::max), "simd_max");
                assert_eq!(x.saturating_add(y).to_array(), r(u16::saturating_add), "saturating_add");
                assert_eq!(x.saturating_sub(y).to_array(), r(u16::saturating_sub), "saturating_sub");
                assert_eq!(x.mullo(y).to_array(), r(u16::wrapping_mul), "mullo");
                assert_eq!((x + y).to_array(), r(u16::wrapping_add), "add");
                assert_eq!((x - y).to_array(), r(u16::wrapping_sub), "sub");
                let eq = (0..32).fold(0u32, |m, i| m | (((a[i] == b[i]) as u32) << i));
                let gt = (0..32).fold(0u32, |m, i| m | (((a[i] > b[i]) as u32) << i));
                assert_eq!(x.cmpeq_mask(y), eq, "cmpeq_mask {a:?} {b:?}");
                assert_eq!(x.cmpgt_mask(y), gt, "cmpgt_mask {a:?} {b:?}");
                checked += 1;
            }
        }
        assert!(checked > 5000, "corpus too small: {checked}");
    }

    #[test]
    fn reductions_and_conversions_match_reference() {
        for a in corpus() {
            let x = v(a);
            assert_eq!(x.reduce_min(), *a.iter().min().unwrap(), "reduce_min {a:?}");
            assert_eq!(x.reduce_max(), *a.iter().max().unwrap(), "reduce_max {a:?}");
            assert_eq!(x.reduce_sum(), a.iter().fold(0u16, |s, &l| s.wrapping_add(l)), "reduce_sum {a:?}");
            let lo: [f32; 16] = core::array::from_fn(|i| a[i] as f32);
            let hi: [f32; 16] = core::array::from_fn(|i| a[16 + i] as f32);
            assert_eq!(x.to_f32x16_lo().to_array(), lo, "to_f32x16_lo {a:?}");
            assert_eq!(x.to_f32x16_hi().to_array(), hi, "to_f32x16_hi {a:?}");
            for s in [0u32, 1, 7, 8, 15, 16, 31] {
                let shl: [u16; 32] = core::array::from_fn(|i| if s < 16 { a[i] << s } else { 0 });
                let shr: [u16; 32] = core::array::from_fn(|i| if s < 16 { a[i] >> s } else { 0 });
                assert_eq!(x.shl(s).to_array(), shl, "shl {s}");
                assert_eq!(x.shr(s).to_array(), shr, "shr {s}");
            }
        }
        assert_eq!(U16x32::zero().to_array(), [0u16; 32]);
        let _: F32x16 = U16x32::zero().to_f32x16_lo();
    }

    #[test]
    fn widening_and_narrowing_match_reference() {
        let bytes: [u8; 64] = core::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(200));
        let b = U8x64::from_array(bytes);
        let lo: [u16; 32] = core::array::from_fn(|i| bytes[i] as u16);
        let hi: [u16; 32] = core::array::from_fn(|i| bytes[32 + i] as u16);
        assert_eq!(U16x32::from_u8x64_lo(b).to_array(), lo);
        assert_eq!(U16x32::from_u8x64_hi(b).to_array(), hi);
        for a in corpus() {
            let other: [u16; 32] = core::array::from_fn(|i| a[31 - i]);
            let want: [u8; 64] = core::array::from_fn(|i| {
                if i < 32 {
                    a[i].min(255) as u8
                } else {
                    other[i - 32].min(255) as u8
                }
            });
            assert_eq!(v(a).pack_saturate_u8(v(other)).to_array(), want, "pack_saturate_u8 {a:?}");
        }
    }

    #[test]
    fn bitwise_ops_match_reference() {
        let c = corpus();
        for a in &c {
            for b in c.iter().take(8) {
                let (x, y) = (v(*a), v(*b));
                let r = |f: fn(u16, u16) -> u16| -> [u16; 32] { core::array::from_fn(|i| f(a[i], b[i])) };
                assert_eq!((x & y).to_array(), r(|p, q| p & q));
                assert_eq!((x | y).to_array(), r(|p, q| p | q));
                assert_eq!((x ^ y).to_array(), r(|p, q| p ^ q));
                let mut z = x;
                z -= y;
                assert_eq!(z.to_array(), r(u16::wrapping_sub));
            }
            assert_eq!((!v(*a)).to_array(), a.map(|l| !l));
        }
        assert_eq!(U16x32::default().to_array(), [0u16; 32]);
    }
}

/// Parity of `I32x16::dot4_u8_i8_add` and the `U8x64` nibble split against a
/// plain-array reference, on whichever backend this build selected. The
/// corpus mixes a fixed-seed generator with the byte extremes (`0`, `255`,
/// `-128`, `127`) and accumulators at `i32::MIN` / `i32::MAX`, where only the
/// final addition may wrap.
#[cfg(test)]
mod dot4_nibble_facade_parity {
    use super::{I32x16, I8x64, U8x64};

    fn next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    fn bytes() -> Vec<[u8; 64]> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut out: Vec<[u8; 64]> = (0..48)
            .map(|_| core::array::from_fn(|_| next(&mut s) as u8))
            .collect();
        for e in [0u8, 1, 0x0F, 0x10, 0x7F, 0x80, 0xF0, 0xFF] {
            out.push([e; 64]);
        }
        out.push(core::array::from_fn(|i| [0u8, 255, 128, 127][i % 4]));
        out
    }

    fn signed() -> Vec<[i8; 64]> {
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        let mut out: Vec<[i8; 64]> = (0..48)
            .map(|_| core::array::from_fn(|_| i8::from_ne_bytes([next(&mut s) as u8])))
            .collect();
        for e in [0i8, 1, -1, 127, -128] {
            out.push([e; 64]);
        }
        out.push(core::array::from_fn(|i| [-128i8, 127, -1, 0][i % 4]));
        out
    }

    fn reference(acc: [i32; 16], a: &[u8; 64], b: &[i8; 64]) -> [i32; 16] {
        core::array::from_fn(|j| {
            let sum: i32 = (4 * j..4 * j + 4)
                .map(|i| i32::from(a[i]) * i32::from(b[i]))
                .sum();
            acc[j].wrapping_add(sum)
        })
    }

    #[test]
    fn dot4_matches_reference() {
        let (us, is) = (bytes(), signed());
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut checked = 0;
        for a in &us {
            for b in &is {
                let rand: [i32; 16] = core::array::from_fn(|_| next(&mut s) as i32);
                for acc in [[0i32; 16], [i32::MAX; 16], [i32::MIN; 16], rand] {
                    let got = I32x16::from_array(acc)
                        .dot4_u8_i8_add(U8x64::from_array(*a), I8x64::from_array(*b))
                        .to_array();
                    assert_eq!(got, reference(acc, a, b), "acc {acc:?}\na {a:?}\nb {b:?}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 10_000, "corpus too small: {checked}");
    }

    /// A pair of `255 * 127` products is 64_770, which a saturating 16-bit
    /// pair sum (`vpmaddubsw`) would clamp to 32_767. These lanes would expose
    /// such an emulation in either sign.
    #[test]
    fn dot4_does_not_saturate_pair_sums() {
        let acc = I32x16::splat(0);
        let a = U8x64::splat(255);
        assert_eq!(acc.dot4_u8_i8_add(a, I8x64::splat(127)).to_array(), [4 * 255 * 127; 16]);
        assert_eq!(acc.dot4_u8_i8_add(a, I8x64::splat(-128)).to_array(), [-4 * 255 * 128; 16]);
    }

    /// Lane `j` must read bytes `4j..4j+4` and nothing else: a single nonzero
    /// byte moves exactly one lane.
    #[test]
    fn dot4_keeps_bytes_in_their_lane() {
        for i in 0..64 {
            let mut a = [0u8; 64];
            a[i] = 3;
            let got = I32x16::splat(0)
                .dot4_u8_i8_add(U8x64::from_array(a), I8x64::splat(-5))
                .to_array();
            let want: [i32; 16] = core::array::from_fn(|j| if j == i / 4 { -15 } else { 0 });
            assert_eq!(got, want, "byte {i}");
        }
    }

    fn masked_reference(acc: [i32; 16], a: &[u8; 64], keep: u64, b: &[i8; 64]) -> [i32; 16] {
        let kept: [u8; 64] = core::array::from_fn(|i| if keep >> i & 1 == 1 { a[i] } else { 0 });
        reference(acc, &kept, b)
    }

    #[test]
    fn dot4_masked_matches_reference() {
        let (us, is) = (bytes(), signed());
        let mut s = 0x6A09_E667_F3BC_C908u64;
        let mut checked = 0;
        for a in &us {
            for b in &is {
                let rand = next(&mut s) << 32 | next(&mut s) << 1 | (next(&mut s) & 1);
                for keep in [0, u64::MAX, 0xAAAA_AAAA_AAAA_AAAA, 0x8000_0000_0000_0001, rand] {
                    let acc: [i32; 16] = core::array::from_fn(|_| next(&mut s) as i32);
                    let got = I32x16::from_array(acc)
                        .dot4_u8_i8_add_masked(U8x64::from_array(*a), keep, I8x64::from_array(*b))
                        .to_array();
                    assert_eq!(got, masked_reference(acc, a, keep, b), "keep {keep:#x}\na {a:?}\nb {b:?}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 10_000, "corpus too small: {checked}");
    }

    /// Bit `i` of `keep` must gate byte `i` and nothing else.
    #[test]
    fn dot4_masked_gates_each_byte_by_its_own_bit() {
        let a = U8x64::splat(7);
        for i in 0..64 {
            let got = I32x16::splat(0)
                .dot4_u8_i8_add_masked(a, 1 << i, I8x64::splat(-3))
                .to_array();
            let want: [i32; 16] = core::array::from_fn(|j| if j == i / 4 { -21 } else { 0 });
            assert_eq!(got, want, "bit {i}");
            let all_but = I32x16::splat(0)
                .dot4_u8_i8_add_masked(a, !(1 << i), I8x64::splat(-3))
                .to_array();
            let want: [i32; 16] = core::array::from_fn(|j| if j == i / 4 { -63 } else { -84 });
            assert_eq!(all_but, want, "all but bit {i}");
        }
    }

    /// Every 9-bit sign-magnitude value (all 256 magnitudes in both polarities,
    /// so 512 codewords including the never-touched `P=0, M=0` and the touched
    /// `+0`) times every weight edge, through the two-accumulator form, against
    /// an independent `i64` oracle.
    #[test]
    fn sm9_pos_minus_neg_is_exact_for_every_codeword() {
        for w in [-128i8, -127, -1, 0, 1, 127] {
            for positive in [false, true] {
                for chunk in 0..4u32 {
                    let mags: [u8; 64] = core::array::from_fn(|i| (64 * chunk + i as u32) as u8);
                    let plane = if positive { u64::MAX } else { 0 };
                    let (m, wv) = (U8x64::from_array(mags), I8x64::splat(w));
                    let pos = I32x16::splat(0)
                        .dot4_u8_i8_add_masked(m, plane, wv)
                        .to_array();
                    let neg = I32x16::splat(0)
                        .dot4_u8_i8_add_masked(m, !plane, wv)
                        .to_array();
                    for j in 0..16 {
                        let want: i64 = (4 * j..4 * j + 4)
                            .map(|i| {
                                let v = i64::from(mags[i]);
                                (if positive { v } else { -v }) * i64::from(w)
                            })
                            .sum();
                        assert_eq!(i64::from(pos[j]) - i64::from(neg[j]), want, "w {w} positive {positive} lane {j}");
                    }
                }
            }
        }
    }

    fn sum8_reference(acc: [u64; 8], a: &[u8; 64], keep: u64) -> [u64; 8] {
        core::array::from_fn(|j| {
            (8 * j..8 * j + 8).fold(acc[j], |s, i| {
                if keep >> i & 1 == 1 {
                    s.wrapping_add(u64::from(a[i]))
                } else {
                    s
                }
            })
        })
    }

    #[test]
    fn sum8_masked_matches_reference() {
        use super::U64x8;
        let mut s = 0xBB67_AE85_84CA_A73Bu64;
        let mut checked = 0;
        for a in &bytes() {
            for _ in 0..8 {
                let rand = next(&mut s) << 32 | next(&mut s) << 1 | (next(&mut s) & 1);
                for keep in [0, u64::MAX, 0xAAAA_AAAA_AAAA_AAAA, 0x8000_0000_0000_0001, rand] {
                    let rand_acc: [u64; 8] = core::array::from_fn(|_| next(&mut s) << 31 ^ next(&mut s));
                    for acc in [[0u64; 8], [u64::MAX; 8], rand_acc] {
                        let got = U64x8::from_array(acc)
                            .sum8_u8_add_masked(U8x64::from_array(*a), keep)
                            .to_array();
                        assert_eq!(got, sum8_reference(acc, a, keep), "keep {keep:#x} acc {acc:?}\na {a:?}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 5_000, "corpus too small: {checked}");
    }

    /// Bit `i` of `keep` must gate byte `i` into lane `i / 8` and nothing else.
    #[test]
    fn sum8_masked_gates_each_byte_by_its_own_bit() {
        use super::U64x8;
        let a = U8x64::splat(7);
        for i in 0..64 {
            let one = U64x8::splat(0).sum8_u8_add_masked(a, 1 << i).to_array();
            let want: [u64; 8] = core::array::from_fn(|j| if j == i / 8 { 7 } else { 0 });
            assert_eq!(one, want, "bit {i}");
            let all_but = U64x8::splat(0).sum8_u8_add_masked(a, !(1 << i)).to_array();
            let want: [u64; 8] = core::array::from_fn(|j| if j == i / 8 { 49 } else { 56 });
            assert_eq!(all_but, want, "all but bit {i}");
        }
    }

    /// With every byte kept, the eight lanes add up to `U8x64::sum_bytes_u64`,
    /// and repeated calls accumulate per lane without a reduction.
    #[test]
    fn sum8_masked_all_kept_agrees_with_sum_bytes() {
        use super::U64x8;
        for a in &bytes() {
            let v = U8x64::from_array(*a);
            let lanes = U64x8::splat(0).sum8_u8_add_masked(v, u64::MAX).to_array();
            assert_eq!(lanes.iter().sum::<u64>(), v.sum_bytes_u64());
        }
        let (a, mut acc) = (U8x64::splat(255), U64x8::splat(0));
        for _ in 0..1000 {
            acc = acc.sum8_u8_add_masked(a, u64::MAX);
        }
        assert_eq!(acc.to_array(), [1000 * 8 * 255; 8]);
    }

    /// The doc promise: 16_448 worst-case calls fit an `i32` accumulator.
    #[test]
    fn dot4_masked_worst_case_holds_16448_calls() {
        let (a, b) = (U8x64::splat(255), I8x64::splat(-128));
        let mut acc = I32x16::splat(0);
        for _ in 0..16_448 {
            acc = acc.dot4_u8_i8_add_masked(a, u64::MAX, b);
        }
        assert_eq!(acc.to_array(), [(-16_448i64 * 130_560) as i32; 16]);
        assert!(-16_448i64 * 130_560 >= i64::from(i32::MIN));
        assert!(-16_449i64 * 130_560 < i64::from(i32::MIN));
    }

    #[test]
    fn nibbles_match_reference() {
        for a in bytes() {
            let x = U8x64::from_array(a);
            assert_eq!(x.low_nibbles().to_array(), a.map(|v| v & 0x0F), "low_nibbles {a:?}");
            assert_eq!(x.high_nibbles().to_array(), a.map(|v| v >> 4), "high_nibbles {a:?}");
        }
        let every: [u8; 64] = core::array::from_fn(|i| (i as u8).wrapping_mul(4).wrapping_add(3));
        for v in [every, every.map(|x| !x)] {
            let x = U8x64::from_array(v);
            assert_eq!(x.high_nibbles().to_array(), v.map(|b| b >> 4));
            assert_eq!(x.low_nibbles().to_array(), v.map(|b| b & 0x0F));
        }
    }
}

#[cfg(test)]
mod reinterpret_bits_parity {
    use super::{I32x16, I8x64, ReinterpretBits, U8x64};

    fn all_bytes(offset: u8) -> [u8; 64] {
        core::array::from_fn(|i| (i as u8).wrapping_mul(4).wrapping_add(offset))
    }

    #[test]
    fn every_byte_value_keeps_its_bit_pattern() {
        // 4 x 64 lanes cover all 256 byte values once.
        for offset in 0..4u8 {
            let bytes = all_bytes(offset);
            let signed = U8x64::from_array(bytes)
                .reinterpret_as_i8(ReinterpretBits)
                .to_array();
            for (u, s) in bytes.iter().zip(signed) {
                assert_eq!(s.to_ne_bytes()[0], *u, "byte {u:#04x} changed its bits");
            }
        }
    }

    #[test]
    fn high_bytes_become_negative_and_do_not_saturate() {
        let v = U8x64::from_array(core::array::from_fn(|i| [0x7F, 0x80, 0xFF, 0x00][i % 4]));
        let s = v.reinterpret_as_i8(ReinterpretBits).to_array();
        assert_eq!(&s[..4], &[127, -128, -1, 0]);
    }

    #[test]
    fn round_trip_is_the_identity() {
        for offset in 0..4u8 {
            let bytes = all_bytes(offset);
            let back = U8x64::from_array(bytes)
                .reinterpret_as_i8(ReinterpretBits)
                .reinterpret_as_u8(ReinterpretBits)
                .to_array();
            assert_eq!(back, bytes);
            let signed = I8x64::from_array(bytes.map(|b| i8::from_ne_bytes([b])));
            assert_eq!(signed.reinterpret_as_u8(ReinterpretBits).to_array(), bytes);
        }
    }

    #[test]
    fn feeds_the_signed_operand_of_the_byte_dot() {
        // The consumer it was asked for: B's `top` byte (0x80) used as the i8
        // operand contributes -128 per product, not +128 and not a clamp.
        let a = U8x64::splat(1);
        let top = U8x64::splat(0x80).reinterpret_as_i8(ReinterpretBits);
        let r = I32x16::splat(0).dot4_u8_i8_add(a, top).to_array();
        assert_eq!(r, [-512; 16]);
    }
}

#[cfg(test)]
mod checked_i64_facade {
    // Imported through the facade path, so a missing re-export fails to build.
    use super::{checked_binary_i64, checked_i64, I64ArithError, I64Op};

    #[test]
    fn the_facade_word_multiplies_and_refuses_overflow() {
        let mut out = [0i64; 3];
        checked_binary_i64(I64Op::Mul, &[4, 1, 1], &[1, 1, 1], &mut out).unwrap();
        assert_eq!(out, [4, 1, 1]);
        assert_eq!(
            checked_binary_i64(I64Op::Mul, &[i64::MAX, 2, 3], &[2], &mut out),
            Err(I64ArithError::Overflow {
                op: I64Op::Mul,
                position: 0,
                lhs: i64::MAX,
                rhs: 2
            })
        );
        assert_eq!(out, [4, 1, 1], "nothing is written on refusal");
        assert_eq!(checked_i64(I64Op::Mul, -3, 7), Ok(-21));
    }
}
