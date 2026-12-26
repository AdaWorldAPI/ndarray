//! WebAssembly SIMD128 backend — real `core::arch::wasm32` intrinsics.
//!
//! Mirrors the API of `simd_avx512` / `simd_avx2` / `simd_neon::aarch64_simd`
//! so consumer code reading `use crate::simd::F32x16` compiles and runs
//! uniformly on `wasm32` once the `simd128` target feature is enabled.
//!
//! # Dispatch
//!
//! `src/simd.rs` re-exports the native v128-backed hot-path types
//! (`F32x16` / `F64x8` + masks, `I8x16`) from `wasm32_simd` for
//! `target_arch = "wasm32"` **and** `target_feature = "simd128"`, and pulls
//! the long-tail integer / 256-bit-shaped types from the scalar fallback —
//! exactly the split `simd_neon` uses on aarch64 (native float kernels,
//! scalar for the rest). Without `simd128` (or on any other non-x86 / non-arm
//! target) the full scalar fallback is used and this module compiles empty.
//!
//! Build with simd128 enabled:
//! ```text
//! RUSTFLAGS='-C target-feature=+simd128' cargo build --target wasm32-unknown-unknown
//! # or: cargo build --target wasm32-unknown-unknown --config .cargo/config-wasm.toml
//! ```
//!
//! # Register model
//!
//! WASM SIMD128 has one 128-bit register type, `v128`, reinterpreted per op:
//!   * `f32x4` — 4 × f32   * `f64x2` — 2 × f64
//!   * `i8x16` — 16 × i8   * `i16x8` — 8 × i16
//!   * `i32x4` — 4 × i32   * `i64x2` — 2 × i64
//!
//! The 512-bit-shaped public types compose from four v128 registers, the
//! same 4-register pattern `simd_neon::aarch64_simd` uses on NEON:
//!   * `F32x16` = `[v128; 4]` (f32x4 interpretation)
//!   * `F64x8`  = `[v128; 4]` (f64x2 interpretation)
//!
//! # Semantic notes (cross-backend parity)
//!
//! * **FMA.** Base simd128 has no fused multiply-add, and `relaxed-simd`'s
//!   `relaxed_madd` may or may not fuse depending on the engine. `mul_add` is
//!   therefore emulated and rounds once, like the other backends:
//!   - `F32x16`: each lane is computed in f64, where `a * b` is exact, and the
//!     sum `a * b + c` is rounded to odd (two-sum error term, then one ulp
//!     toward it when the f64 sum is inexact and even). Rounding that to f32
//!     gives the correctly rounded f32 result (Boldo & Melquiond, "Emulation of
//!     FMA and correctly rounded sums: proved algorithms using rounding to odd",
//!     IEEE TC 2008), including for subnormal results.
//!   - `F64x8`: Dekker's exact product, two-sum with `c`, a rounded-to-odd sum
//!     of the two error terms, then one rounding (the same paper's emulated
//!     FMA). It needs no overflow or underflow in the split, so it runs only on
//!     lanes with `2^-460 <= |a|, |b| <= 2^460` and `|c| <= 2^960`. A lane whose
//!     `a` or `b` is a zero, an infinity or NaN has an exact product, so
//!     `a * b + c` rounds once and is used instead, still in the vector. A v128
//!     pair with any other lane is computed lane by lane with the integer FMA
//!     in `simd_fma.rs` (no libm call, so no run-time CPU dispatch).
//!
//!     Inside the bounds the result is proven correctly rounded:
//!     `.claude/knowledge/wasm-fma-proof-obligations.md`. The bounds are
//!     sufficient, not tight. Dekker's product needs only `e_a + e_b >= -970`
//!     (the guard gives `-920`). Given the bounds on `a` and `b`, a finite `c`
//!     cannot make `c + a * b` overflow, so `|c| <= 2^960` serves only to
//!     exclude infinite and NaN `c`, which the two-sum would turn into NaN.
//!     Measured with the guard removed, against a hardware FMA: the emulation
//!     first fails for products near `2^-1000` (operands near `2^-497`) and
//!     for products above `f64::MAX`. That is evidence about where the
//!     algorithm breaks, not a reason to widen the guard.
//!     Measured on V8 (node 22): ~6-9 ns per element on the vector path, ~50-75
//!     ns on the lane path, ~1 ns for an unfused multiply-add.
//! * **reduce_sum.** Uses a balanced tree reduction (pairwise v128 adds)
//!   rather than the scalar fallback's sequential left-fold, so the result
//!   can differ in the last ULP — the same reduction-order tolerance the
//!   AVX/NEON backends already carry.
//! * **round().** Uses `f32x4_nearest` / `f64x2_nearest` (round-half-to-even),
//!   identical to NEON's `vrndnq_*` and AVX-512 `roundscale`. The scalar,
//!   AVX2 and nightly backends use `round_ties_even` for the same result
//!   (they used `f32::round`, which breaks ties away from zero, until
//!   `vsround_breaks_ties_to_even_in_the_simd_body` caught it).
//! * **min/max NaN.** `f32x4_min` / `f32x4_max` follow IEEE minimum/maximum
//!   (NaN-propagating). The scalar fallback's `f32::min` returns the non-NaN
//!   operand. `simd_exp_f32` in `simd.rs` saves/restores NaN lanes around the
//!   clamp precisely because every SIMD backend treats NaN in min/max
//!   differently, so this divergence is already absorbed upstream.
//!
//! Reference for the intrinsic set: macerator's wasm32 backend
//! (wingertge/macerator) and the WebAssembly fixed-width SIMD proposal.

// Everything below is gated on BOTH the wasm32 architecture and the simd128
// target feature. When simd128 is off, the module is empty and the scalar
// fallback in `simd_scalar.rs` covers `wasm32` (see `simd.rs` dispatch).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm32_simd {
    use core::arch::wasm32::*;
    use core::fmt;
    use core::ops::{Add, AddAssign, BitXor, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

    // Long-tail integer types come from the scalar fallback — they are not on
    // the perf-critical f32/byte path this module accelerates, and reusing the
    // scalar types keeps the `to_bits` / `from_bits` / `cast_i32` return types
    // identical to every other backend (same choice `simd_neon` makes).
    // `U32x16` is the exception: it carries the ARX vocabulary (Add/BitXor/
    // rotate_left) the ChaCha20 lane needs, so it is native here (`[U32x4; 4]`,
    // NEON-style) rather than the scalar fallback — see below.

    // ════════════════════════════════════════════════════════════════════
    // F32x16 — 16 × f32 backed by 4 × v128 (f32x4 interpretation)
    // ════════════════════════════════════════════════════════════════════

    /// 16×f32 backed by 4× WASM `v128` registers (f32x4 interpretation).
    #[derive(Copy, Clone)]
    #[repr(align(64))]
    pub struct F32x16(pub [v128; 4]);

    impl F32x16 {
        pub const LANES: usize = 16;

        #[inline(always)]
        pub fn splat(v: f32) -> Self {
            let s = f32x4_splat(v);
            Self([s, s, s, s])
        }

        #[inline(always)]
        pub fn from_slice(s: &[f32]) -> Self {
            assert!(s.len() >= 16);
            // SAFETY: length checked >= 16; wasm v128 loads are alignment-free
            // and read 16 bytes (4 × f32) per load at offsets 0,4,8,12.
            unsafe {
                let p = s.as_ptr();
                Self([
                    v128_load(p as *const v128),
                    v128_load(p.add(4) as *const v128),
                    v128_load(p.add(8) as *const v128),
                    v128_load(p.add(12) as *const v128),
                ])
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
            // SAFETY: length checked >= 16; each store writes 16 bytes.
            unsafe {
                let p = s.as_mut_ptr();
                v128_store(p as *mut v128, self.0[0]);
                v128_store(p.add(4) as *mut v128, self.0[1]);
                v128_store(p.add(8) as *mut v128, self.0[2]);
                v128_store(p.add(12) as *mut v128, self.0[3]);
            }
        }

        #[inline(always)]
        pub fn reduce_sum(self) -> f32 {
            let s = f32x4_add(f32x4_add(self.0[0], self.0[1]), f32x4_add(self.0[2], self.0[3]));
            f32x4_extract_lane::<0>(s)
                + f32x4_extract_lane::<1>(s)
                + f32x4_extract_lane::<2>(s)
                + f32x4_extract_lane::<3>(s)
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
            Self([f32x4_abs(self.0[0]), f32x4_abs(self.0[1]), f32x4_abs(self.0[2]), f32x4_abs(self.0[3])])
        }

        #[inline(always)]
        pub fn sqrt(self) -> Self {
            Self([f32x4_sqrt(self.0[0]), f32x4_sqrt(self.0[1]), f32x4_sqrt(self.0[2]), f32x4_sqrt(self.0[3])])
        }

        /// Round to nearest, ties to even (`f32x4_nearest`) — matches NEON `vrndnq_f32`.
        #[inline(always)]
        pub fn round(self) -> Self {
            Self([
                f32x4_nearest(self.0[0]),
                f32x4_nearest(self.0[1]),
                f32x4_nearest(self.0[2]),
                f32x4_nearest(self.0[3]),
            ])
        }

        #[inline(always)]
        pub fn floor(self) -> Self {
            Self([f32x4_floor(self.0[0]), f32x4_floor(self.0[1]), f32x4_floor(self.0[2]), f32x4_floor(self.0[3])])
        }

        /// Fused multiply-add, rounded once (see the module notes on FMA).
        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            #[inline]
            fn madd(a: v128, b: v128, c: v128) -> v128 {
                // Lanes 2..4 moved down so `promote_low` reaches them.
                let up = |v: v128| i64x2_shuffle::<1, 1>(v, v);
                let lo =
                    fma_f32_in_f64(f64x2_promote_low_f32x4(a), f64x2_promote_low_f32x4(b), f64x2_promote_low_f32x4(c));
                let hi = fma_f32_in_f64(
                    f64x2_promote_low_f32x4(up(a)),
                    f64x2_promote_low_f32x4(up(b)),
                    f64x2_promote_low_f32x4(up(c)),
                );
                i64x2_shuffle::<0, 2>(f32x4_demote_f64x2_zero(lo), f32x4_demote_f64x2_zero(hi))
            }
            Self([
                madd(self.0[0], b.0[0], c.0[0]),
                madd(self.0[1], b.0[1], c.0[1]),
                madd(self.0[2], b.0[2], c.0[2]),
                madd(self.0[3], b.0[3], c.0[3]),
            ])
        }

        #[inline(always)]
        pub fn simd_min(self, other: Self) -> Self {
            Self([
                f32x4_min(self.0[0], other.0[0]),
                f32x4_min(self.0[1], other.0[1]),
                f32x4_min(self.0[2], other.0[2]),
                f32x4_min(self.0[3], other.0[3]),
            ])
        }

        #[inline(always)]
        pub fn simd_max(self, other: Self) -> Self {
            Self([
                f32x4_max(self.0[0], other.0[0]),
                f32x4_max(self.0[1], other.0[1]),
                f32x4_max(self.0[2], other.0[2]),
                f32x4_max(self.0[3], other.0[3]),
            ])
        }

        #[inline(always)]
        pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
            self.simd_max(lo).simd_min(hi)
        }

        // Comparisons return a 16-bit mask (bit i set where the predicate holds).
        // Each f32x4 compare yields all-ones lanes; `i32x4_bitmask` extracts the
        // 4 sign bits, which are packed into the 16-bit result 4 lanes at a time.
        #[inline(always)]
        fn cmp_mask(a: [v128; 4], b: [v128; 4], op: fn(v128, v128) -> v128) -> F32Mask16 {
            let mut bits: u16 = 0;
            for k in 0..4 {
                bits |= (i32x4_bitmask(op(a[k], b[k])) as u16) << (4 * k);
            }
            F32Mask16(bits)
        }

        #[inline(always)]
        pub fn simd_lt(self, other: Self) -> F32Mask16 {
            Self::cmp_mask(self.0, other.0, f32x4_lt)
        }
        #[inline(always)]
        pub fn simd_le(self, other: Self) -> F32Mask16 {
            Self::cmp_mask(self.0, other.0, f32x4_le)
        }
        #[inline(always)]
        pub fn simd_gt(self, other: Self) -> F32Mask16 {
            Self::cmp_mask(self.0, other.0, f32x4_gt)
        }
        #[inline(always)]
        pub fn simd_ge(self, other: Self) -> F32Mask16 {
            Self::cmp_mask(self.0, other.0, f32x4_ge)
        }
        #[inline(always)]
        pub fn simd_eq(self, other: Self) -> F32Mask16 {
            Self::cmp_mask(self.0, other.0, f32x4_eq)
        }
        #[inline(always)]
        pub fn simd_ne(self, other: Self) -> F32Mask16 {
            Self::cmp_mask(self.0, other.0, f32x4_ne)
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
        /// Lane mask: set iff the lane is NaN (`self != self`, unordered).
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// let m = F32x16::from_array([0.0, f32::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]).is_nan();
        /// assert_eq!(m.to_bitmask(), 0b10);
        /// ```
        #[inline(always)]
        pub fn is_nan(self) -> F32Mask16 {
            self.simd_ne(self)
        }

        /// Lane mask: set iff the lane is neither NaN nor infinite.
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// let m = F32x16::from_array([0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).is_finite();
        /// assert_eq!(m.to_bitmask(), 0b1111_1111_1111_0001);
        /// ```
        #[inline(always)]
        pub fn is_finite(self) -> F32Mask16 {
            self.abs().simd_lt(Self::splat(f32::INFINITY))
        }

        /// Lane mask: set iff the lane is +Inf or -Inf.
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// let m = F32x16::from_array([0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).is_infinite();
        /// assert_eq!(m.to_bitmask(), 0b1100);
        /// ```
        #[inline(always)]
        pub fn is_infinite(self) -> F32Mask16 {
            self.abs().simd_eq(Self::splat(f32::INFINITY))
        }

        /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and ±0).
        ///
        /// One `v128_bitselect` per register.
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// assert_eq!(F32x16::splat(3.0).copysign(F32x16::splat(-0.0)).to_array(), [-3.0; 16]);
        /// ```
        #[inline(always)]
        pub fn copysign(self, sign: Self) -> Self {
            let m = u32x4_splat(0x8000_0000);
            Self([
                v128_bitselect(sign.0[0], self.0[0], m),
                v128_bitselect(sign.0[1], self.0[1], m),
                v128_bitselect(sign.0[2], self.0[2], m),
                v128_bitselect(sign.0[3], self.0[3], m),
            ])
        }

        /// Exactly `1.0 / self` (IEEE division, correctly rounded).
        ///
        /// ```
        /// use ndarray::simd::F32x16;
        /// assert_eq!(F32x16::splat(4.0).recip().to_array(), [0.25; 16]);
        /// ```
        #[inline(always)]
        pub fn recip(self) -> Self {
            Self::splat(1.0) / self
        }
    }

    impl Add for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn add(self, r: Self) -> Self {
            Self([
                f32x4_add(self.0[0], r.0[0]),
                f32x4_add(self.0[1], r.0[1]),
                f32x4_add(self.0[2], r.0[2]),
                f32x4_add(self.0[3], r.0[3]),
            ])
        }
    }
    impl Sub for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, r: Self) -> Self {
            Self([
                f32x4_sub(self.0[0], r.0[0]),
                f32x4_sub(self.0[1], r.0[1]),
                f32x4_sub(self.0[2], r.0[2]),
                f32x4_sub(self.0[3], r.0[3]),
            ])
        }
    }
    impl Mul for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, r: Self) -> Self {
            Self([
                f32x4_mul(self.0[0], r.0[0]),
                f32x4_mul(self.0[1], r.0[1]),
                f32x4_mul(self.0[2], r.0[2]),
                f32x4_mul(self.0[3], r.0[3]),
            ])
        }
    }
    impl Div for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn div(self, r: Self) -> Self {
            Self([
                f32x4_div(self.0[0], r.0[0]),
                f32x4_div(self.0[1], r.0[1]),
                f32x4_div(self.0[2], r.0[2]),
                f32x4_div(self.0[3], r.0[3]),
            ])
        }
    }
    impl AddAssign for F32x16 {
        #[inline(always)]
        fn add_assign(&mut self, r: Self) {
            *self = *self + r;
        }
    }
    impl SubAssign for F32x16 {
        #[inline(always)]
        fn sub_assign(&mut self, r: Self) {
            *self = *self - r;
        }
    }
    impl MulAssign for F32x16 {
        #[inline(always)]
        fn mul_assign(&mut self, r: Self) {
            *self = *self * r;
        }
    }
    impl DivAssign for F32x16 {
        #[inline(always)]
        fn div_assign(&mut self, r: Self) {
            *self = *self / r;
        }
    }
    impl Neg for F32x16 {
        type Output = Self;
        #[inline(always)]
        fn neg(self) -> Self {
            Self([f32x4_neg(self.0[0]), f32x4_neg(self.0[1]), f32x4_neg(self.0[2]), f32x4_neg(self.0[3])])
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

    /// 16-lane comparison mask for `F32x16` (one bit per lane).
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

    // ════════════════════════════════════════════════════════════════════
    // F64x8 — 8 × f64 backed by 4 × v128 (f64x2 interpretation)
    // ════════════════════════════════════════════════════════════════════

    /// 8×f64 backed by 4× WASM `v128` registers (f64x2 interpretation).
    #[derive(Copy, Clone)]
    #[repr(align(64))]
    pub struct F64x8(pub [v128; 4]);

    impl F64x8 {
        pub const LANES: usize = 8;

        #[inline(always)]
        pub fn splat(v: f64) -> Self {
            let s = f64x2_splat(v);
            Self([s, s, s, s])
        }

        #[inline(always)]
        pub fn from_slice(s: &[f64]) -> Self {
            assert!(s.len() >= 8);
            // SAFETY: length checked >= 8; each load reads 2 × f64 at offsets 0,2,4,6.
            unsafe {
                let p = s.as_ptr();
                Self([
                    v128_load(p as *const v128),
                    v128_load(p.add(2) as *const v128),
                    v128_load(p.add(4) as *const v128),
                    v128_load(p.add(6) as *const v128),
                ])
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
            // SAFETY: length checked >= 8; each store writes 2 × f64.
            unsafe {
                let p = s.as_mut_ptr();
                v128_store(p as *mut v128, self.0[0]);
                v128_store(p.add(2) as *mut v128, self.0[1]);
                v128_store(p.add(4) as *mut v128, self.0[2]);
                v128_store(p.add(6) as *mut v128, self.0[3]);
            }
        }

        #[inline(always)]
        pub fn reduce_sum(self) -> f64 {
            let s = f64x2_add(f64x2_add(self.0[0], self.0[1]), f64x2_add(self.0[2], self.0[3]));
            f64x2_extract_lane::<0>(s) + f64x2_extract_lane::<1>(s)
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
            Self([f64x2_abs(self.0[0]), f64x2_abs(self.0[1]), f64x2_abs(self.0[2]), f64x2_abs(self.0[3])])
        }

        #[inline(always)]
        pub fn sqrt(self) -> Self {
            Self([f64x2_sqrt(self.0[0]), f64x2_sqrt(self.0[1]), f64x2_sqrt(self.0[2]), f64x2_sqrt(self.0[3])])
        }

        #[inline(always)]
        pub fn round(self) -> Self {
            Self([
                f64x2_nearest(self.0[0]),
                f64x2_nearest(self.0[1]),
                f64x2_nearest(self.0[2]),
                f64x2_nearest(self.0[3]),
            ])
        }

        #[inline(always)]
        pub fn floor(self) -> Self {
            Self([f64x2_floor(self.0[0]), f64x2_floor(self.0[1]), f64x2_floor(self.0[2]), f64x2_floor(self.0[3])])
        }

        /// Fused multiply-add, rounded once (see the module notes on FMA).
        #[inline(always)]
        pub fn mul_add(self, b: Self, c: Self) -> Self {
            // Not inlined: the emulation is long, and a polynomial copied it into
            // every step (rustc needed 8.9 GB for the kernels of `hpc::unary`).
            #[inline(never)]
            fn madd(a: v128, b: v128, c: v128) -> v128 {
                let in_range = |x: v128, lo: f64, hi: f64| {
                    let m = f64x2_abs(x);
                    v128_and(f64x2_ge(m, f64x2_splat(lo)), f64x2_le(m, f64x2_splat(hi)))
                };
                let ok = v128_and(
                    v128_and(in_range(a, TWO_M460, TWO_460), in_range(b, TWO_M460, TWO_460)),
                    f64x2_le(f64x2_abs(c), f64x2_splat(TWO_960)),
                );
                if i64x2_all_true(ok) {
                    return fma_f64_emulated(a, b, c);
                }
                // A lane whose `a` or `b` is a zero, an infinity or NaN has an
                // exact product (a signed zero, an infinity or NaN), so
                // `a * b + c` rounds once: the IEEE result, and the same identity
                // `simd_fma::fma_f64` starts with. Such pairs stay in the vector.
                let ordinary = |x: v128| {
                    v128_and(f64x2_lt(f64x2_abs(x), f64x2_splat(f64::INFINITY)), f64x2_ne(x, f64x2_splat(0.0)))
                };
                let exact_product = v128_not(v128_and(ordinary(a), ordinary(b)));
                if i64x2_all_true(v128_or(ok, exact_product)) {
                    return v128_bitselect(fma_f64_emulated(a, b, c), f64x2_add(f64x2_mul(a, b), c), ok);
                }
                let lane = |i: usize| match i {
                    0 => crate::simd_fma::fma_f64(
                        f64x2_extract_lane::<0>(a),
                        f64x2_extract_lane::<0>(b),
                        f64x2_extract_lane::<0>(c),
                    ),
                    _ => crate::simd_fma::fma_f64(
                        f64x2_extract_lane::<1>(a),
                        f64x2_extract_lane::<1>(b),
                        f64x2_extract_lane::<1>(c),
                    ),
                };
                f64x2(lane(0), lane(1))
            }
            Self([
                madd(self.0[0], b.0[0], c.0[0]),
                madd(self.0[1], b.0[1], c.0[1]),
                madd(self.0[2], b.0[2], c.0[2]),
                madd(self.0[3], b.0[3], c.0[3]),
            ])
        }

        #[inline(always)]
        pub fn simd_min(self, other: Self) -> Self {
            Self([
                f64x2_min(self.0[0], other.0[0]),
                f64x2_min(self.0[1], other.0[1]),
                f64x2_min(self.0[2], other.0[2]),
                f64x2_min(self.0[3], other.0[3]),
            ])
        }

        #[inline(always)]
        pub fn simd_max(self, other: Self) -> Self {
            Self([
                f64x2_max(self.0[0], other.0[0]),
                f64x2_max(self.0[1], other.0[1]),
                f64x2_max(self.0[2], other.0[2]),
                f64x2_max(self.0[3], other.0[3]),
            ])
        }

        #[inline(always)]
        pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
            self.simd_max(lo).simd_min(hi)
        }

        // Each f64x2 compare yields 2 lanes; `i64x2_bitmask` extracts the 2 sign
        // bits, packed into the 8-bit result 2 lanes at a time.
        #[inline(always)]
        fn cmp_mask(a: [v128; 4], b: [v128; 4], op: fn(v128, v128) -> v128) -> F64Mask8 {
            let mut bits: u8 = 0;
            for k in 0..4 {
                bits |= (i64x2_bitmask(op(a[k], b[k])) as u8) << (2 * k);
            }
            F64Mask8(bits)
        }

        #[inline(always)]
        pub fn simd_lt(self, other: Self) -> F64Mask8 {
            Self::cmp_mask(self.0, other.0, f64x2_lt)
        }
        #[inline(always)]
        pub fn simd_le(self, other: Self) -> F64Mask8 {
            Self::cmp_mask(self.0, other.0, f64x2_le)
        }
        #[inline(always)]
        pub fn simd_gt(self, other: Self) -> F64Mask8 {
            Self::cmp_mask(self.0, other.0, f64x2_gt)
        }
        #[inline(always)]
        pub fn simd_ge(self, other: Self) -> F64Mask8 {
            Self::cmp_mask(self.0, other.0, f64x2_ge)
        }
        #[inline(always)]
        pub fn simd_eq(self, other: Self) -> F64Mask8 {
            Self::cmp_mask(self.0, other.0, f64x2_eq)
        }
        #[inline(always)]
        pub fn simd_ne(self, other: Self) -> F64Mask8 {
            Self::cmp_mask(self.0, other.0, f64x2_ne)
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
        /// Lane mask: set iff the lane is NaN (`self != self`, unordered).
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// let m = F64x8::from_array([0.0, f64::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).is_nan();
        /// assert_eq!(m.to_bitmask(), 0b10);
        /// ```
        #[inline(always)]
        pub fn is_nan(self) -> F64Mask8 {
            self.simd_ne(self)
        }

        /// Lane mask: set iff the lane is neither NaN nor infinite.
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// let m = F64x8::from_array([0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0, 2.0, 3.0, 4.0]).is_finite();
        /// assert_eq!(m.to_bitmask(), 0b1111_0001);
        /// ```
        #[inline(always)]
        pub fn is_finite(self) -> F64Mask8 {
            self.abs().simd_lt(Self::splat(f64::INFINITY))
        }

        /// Lane mask: set iff the lane is +Inf or -Inf.
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// let m = F64x8::from_array([0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0, 2.0, 3.0, 4.0]).is_infinite();
        /// assert_eq!(m.to_bitmask(), 0b1100);
        /// ```
        #[inline(always)]
        pub fn is_infinite(self) -> F64Mask8 {
            self.abs().simd_eq(Self::splat(f64::INFINITY))
        }

        /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and ±0).
        ///
        /// One `v128_bitselect` per register.
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// assert_eq!(F64x8::splat(3.0).copysign(F64x8::splat(-0.0)).to_array(), [-3.0; 8]);
        /// ```
        #[inline(always)]
        pub fn copysign(self, sign: Self) -> Self {
            let m = u64x2_splat(0x8000_0000_0000_0000);
            Self([
                v128_bitselect(sign.0[0], self.0[0], m),
                v128_bitselect(sign.0[1], self.0[1], m),
                v128_bitselect(sign.0[2], self.0[2], m),
                v128_bitselect(sign.0[3], self.0[3], m),
            ])
        }

        /// Exactly `1.0 / self` (IEEE division, correctly rounded).
        ///
        /// ```
        /// use ndarray::simd::F64x8;
        /// assert_eq!(F64x8::splat(4.0).recip().to_array(), [0.25; 8]);
        /// ```
        #[inline(always)]
        pub fn recip(self) -> Self {
            Self::splat(1.0) / self
        }
    }

    impl Add for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn add(self, r: Self) -> Self {
            Self([
                f64x2_add(self.0[0], r.0[0]),
                f64x2_add(self.0[1], r.0[1]),
                f64x2_add(self.0[2], r.0[2]),
                f64x2_add(self.0[3], r.0[3]),
            ])
        }
    }
    impl Sub for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, r: Self) -> Self {
            Self([
                f64x2_sub(self.0[0], r.0[0]),
                f64x2_sub(self.0[1], r.0[1]),
                f64x2_sub(self.0[2], r.0[2]),
                f64x2_sub(self.0[3], r.0[3]),
            ])
        }
    }
    impl Mul for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, r: Self) -> Self {
            Self([
                f64x2_mul(self.0[0], r.0[0]),
                f64x2_mul(self.0[1], r.0[1]),
                f64x2_mul(self.0[2], r.0[2]),
                f64x2_mul(self.0[3], r.0[3]),
            ])
        }
    }
    impl Div for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn div(self, r: Self) -> Self {
            Self([
                f64x2_div(self.0[0], r.0[0]),
                f64x2_div(self.0[1], r.0[1]),
                f64x2_div(self.0[2], r.0[2]),
                f64x2_div(self.0[3], r.0[3]),
            ])
        }
    }
    impl AddAssign for F64x8 {
        #[inline(always)]
        fn add_assign(&mut self, r: Self) {
            *self = *self + r;
        }
    }
    impl SubAssign for F64x8 {
        #[inline(always)]
        fn sub_assign(&mut self, r: Self) {
            *self = *self - r;
        }
    }
    impl MulAssign for F64x8 {
        #[inline(always)]
        fn mul_assign(&mut self, r: Self) {
            *self = *self * r;
        }
    }
    impl DivAssign for F64x8 {
        #[inline(always)]
        fn div_assign(&mut self, r: Self) {
            *self = *self / r;
        }
    }
    impl Neg for F64x8 {
        type Output = Self;
        #[inline(always)]
        fn neg(self) -> Self {
            Self([f64x2_neg(self.0[0]), f64x2_neg(self.0[1]), f64x2_neg(self.0[2]), f64x2_neg(self.0[3])])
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

    /// 8-lane comparison mask for `F64x8` (one bit per lane).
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

    // ════════════════════════════════════════════════════════════════════
    // I8x16 — 16 × i8 backed by one v128 (native byte lane)
    // ════════════════════════════════════════════════════════════════════

    /// 16×i8 backed by one WASM `v128` register.
    ///
    /// Exposes the union of the scalar and NEON `I8x16` method sets so consumer
    /// code is portable across every backend: arithmetic (`add`/`sub`),
    /// `min`/`max`, `cmp_gt`, plus the W1a primitives `from_i4_packed_u64`,
    /// `lane_i8`, and `saturating_abs`.
    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub struct I8x16(pub v128);

    impl I8x16 {
        pub const LANES: usize = 16;

        #[inline(always)]
        pub fn splat(v: i8) -> Self {
            Self(i8x16_splat(v))
        }

        #[inline(always)]
        pub fn zero() -> Self {
            Self(i8x16_splat(0))
        }

        #[inline(always)]
        pub fn from_slice(s: &[i8]) -> Self {
            assert!(s.len() >= 16);
            // SAFETY: length checked >= 16; one 16-byte load.
            Self(unsafe { v128_load(s.as_ptr() as *const v128) })
        }

        #[inline(always)]
        pub fn from_array(arr: [i8; 16]) -> Self {
            // SAFETY: a [i8; 16] is exactly 16 bytes; load reads all of it.
            Self(unsafe { v128_load(arr.as_ptr() as *const v128) })
        }

        #[inline(always)]
        pub fn to_array(self) -> [i8; 16] {
            let mut arr = [0i8; 16];
            // SAFETY: store writes exactly 16 bytes into the 16-byte array.
            unsafe { v128_store(arr.as_mut_ptr() as *mut v128, self.0) };
            arr
        }

        #[inline(always)]
        pub fn copy_to_slice(self, s: &mut [i8]) {
            assert!(s.len() >= 16);
            // SAFETY: length checked >= 16; one 16-byte store.
            unsafe { v128_store(s.as_mut_ptr() as *mut v128, self.0) };
        }

        /// Lane-wise **wrapping** add (`i8x16_add`): `i8::MAX + 1 == i8::MIN`.
        /// Never saturates — matches NEON `vaddq_s8` and the scalar backend.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::I8x16;
        /// let r = I8x16::splat(i8::MAX).add(I8x16::splat(1));
        /// assert_eq!(r.to_array(), [i8::MIN; 16]);
        /// ```
        #[inline(always)]
        pub fn add(self, other: Self) -> Self {
            Self(i8x16_add(self.0, other.0))
        }
        /// Lane-wise **wrapping** subtract (`i8x16_sub`): `i8::MIN - 1 == i8::MAX`.
        /// Never saturates — matches NEON `vsubq_s8` and the scalar backend.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::I8x16;
        /// let r = I8x16::splat(i8::MIN).sub(I8x16::splat(1));
        /// assert_eq!(r.to_array(), [i8::MAX; 16]);
        /// ```
        #[inline(always)]
        pub fn sub(self, other: Self) -> Self {
            Self(i8x16_sub(self.0, other.0))
        }

        /// Lane-wise signed minimum.
        #[inline(always)]
        pub fn min(self, other: Self) -> Self {
            // where self > other → other, else self
            Self(v128_bitselect(other.0, self.0, i8x16_gt(self.0, other.0)))
        }
        /// Lane-wise signed maximum.
        #[inline(always)]
        pub fn max(self, other: Self) -> Self {
            // where self > other → self, else other
            Self(v128_bitselect(self.0, other.0, i8x16_gt(self.0, other.0)))
        }

        /// Compare-greater-than: returns a 16-bit mask. Bit i set where self\[i\] > other\[i\].
        ///
        /// Register-level compare: it takes a second register, so it is binary in form.
        /// The masking-ops predicates call register compares like this one with a
        /// broadcast constant; lane-vs-lane predicates (G7) stay deliberately absent at the
        /// slice/IR layer, see `.claude/knowledge/masking-ops-state.md` § G7. This method is
        /// not that gap. The same operation exists on every backend at its native widths
        /// (`I8x64::cmp_gt` etc.); an `I8x16` alias is not to be added to other arms
        /// without a caller.
        #[inline(always)]
        pub fn cmp_gt(self, other: Self) -> u16 {
            i8x16_bitmask(i8x16_gt(self.0, other.0))
        }

        /// Unpack 16 signed i4 nibbles from a `u64` into 16 sign-extended `i8` lanes.
        ///
        /// `lane[i] = sign_extend_i4((packed >> (4*i)) & 0xf)`. Values `0x0..=0x7`
        /// map to `0..=7`; `0x8..=0xf` map to `-8..=-1`. Matches the scalar /
        /// AVX-512 `from_i4_packed_u64` byte-for-byte.
        #[inline(always)]
        pub fn from_i4_packed_u64(packed: u64) -> Self {
            let mut lanes = [0i8; 16];
            for i in 0..16 {
                let nibble = ((packed >> (4 * i)) & 0xf) as i8;
                lanes[i] = if nibble > 7 { nibble - 16 } else { nibble };
            }
            Self::from_array(lanes)
        }

        /// Extract lane `N` as an `i8`. `N` must be in `0..16`.
        #[inline(always)]
        pub fn lane_i8<const N: usize>(self) -> i8 {
            i8x16_extract_lane::<N>(self.0)
        }

        /// Lane-wise saturating absolute value. `saturating_abs(i8::MIN) == i8::MAX`.
        ///
        /// `i8x16_abs` leaves `i8::MIN` as `0x80` (the `-128` bit pattern); the
        /// unsigned clamp pulls only that lane down to `0x7f` (127), leaving every
        /// other lane (where `abs(x) < 0x80`) unchanged — the same VPABSB+VPMINUB
        /// mechanic the AVX-512 backend uses.
        #[inline(always)]
        pub fn saturating_abs(self) -> Self {
            let raw = i8x16_abs(self.0);
            let max = i8x16_splat(0x7f);
            // u8x16_gt(raw, 0x7f) is true only for the 0x80 lane → select 0x7f there.
            Self(v128_bitselect(max, raw, u8x16_gt(raw, max)))
        }
    }

    impl fmt::Debug for I8x16 {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "I8x16({:?})", self.to_array())
        }
    }
    impl PartialEq for I8x16 {
        fn eq(&self, other: &Self) -> bool {
            self.to_array() == other.to_array()
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // U8x16 — 16 × u8 backed by one v128 (native byte lane)
    // ════════════════════════════════════════════════════════════════════

    /// 16×u8 backed by one WASM `v128` register.
    ///
    /// Mirrors the NEON `U8x16` surface exactly: `splat`/`zero`, slice and
    /// array load/store, **wrapping** `add`/`sub`, and unsigned `min`/`max`.
    /// The value intrinsics are safe under `simd128`; only the pointer
    /// load/store need `unsafe`.
    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub struct U8x16(pub v128);

    impl U8x16 {
        pub const LANES: usize = 16;

        /// Broadcast `v` to all 16 lanes.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// assert_eq!(U8x16::splat(7).to_array(), [7u8; 16]);
        /// ```
        #[inline(always)]
        pub fn splat(v: u8) -> Self {
            Self(u8x16_splat(v))
        }

        /// All lanes zero.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// assert_eq!(U8x16::zero().to_array(), [0u8; 16]);
        /// ```
        #[inline(always)]
        pub fn zero() -> Self {
            Self(u8x16_splat(0))
        }

        /// Load the first 16 elements of `s`. Panics if `s.len() < 16`.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// let data: Vec<u8> = (0..20).collect();
        /// assert_eq!(U8x16::from_slice(&data).to_array()[15], 15);
        /// ```
        #[inline(always)]
        pub fn from_slice(s: &[u8]) -> Self {
            assert!(s.len() >= 16);
            // SAFETY: length checked >= 16, so the 16-byte unaligned load
            // (`v128_load` has no alignment requirement) stays in bounds.
            Self(unsafe { v128_load(s.as_ptr() as *const v128) })
        }

        /// Build from a `[u8; 16]`.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// let a = [3u8; 16];
        /// assert_eq!(U8x16::from_array(a).to_array(), a);
        /// ```
        #[inline(always)]
        pub fn from_array(arr: [u8; 16]) -> Self {
            // SAFETY: a [u8; 16] is exactly 16 bytes; the unaligned load reads
            // all of it and nothing beyond.
            Self(unsafe { v128_load(arr.as_ptr() as *const v128) })
        }

        /// Copy the 16 lanes out to an array.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// assert_eq!(U8x16::splat(9).to_array(), [9u8; 16]);
        /// ```
        #[inline(always)]
        pub fn to_array(self) -> [u8; 16] {
            let mut arr = [0u8; 16];
            // SAFETY: the unaligned store writes exactly 16 bytes into the
            // 16-byte array.
            unsafe { v128_store(arr.as_mut_ptr() as *mut v128, self.0) };
            arr
        }

        /// Store the 16 lanes into the first 16 elements of `s`. Panics if
        /// `s.len() < 16`.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// let mut out = [0u8; 20];
        /// U8x16::splat(4).copy_to_slice(&mut out);
        /// assert_eq!(&out[..16], &[4u8; 16]);
        /// assert_eq!(&out[16..], &[0u8; 4]);
        /// ```
        #[inline(always)]
        pub fn copy_to_slice(self, s: &mut [u8]) {
            assert!(s.len() >= 16);
            // SAFETY: length checked >= 16, so the 16-byte unaligned store
            // stays in bounds.
            unsafe { v128_store(s.as_mut_ptr() as *mut v128, self.0) };
        }

        /// Lane-wise **wrapping** add (`u8x16_add`): `255 + 1 == 0`.
        /// Never saturates — matches NEON `vaddq_u8`.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// let r = U8x16::splat(255).add(U8x16::splat(1));
        /// assert_eq!(r.to_array(), [0u8; 16]);
        /// ```
        #[inline(always)]
        pub fn add(self, other: Self) -> Self {
            Self(u8x16_add(self.0, other.0))
        }

        /// Lane-wise **wrapping** subtract (`u8x16_sub`): `0 - 1 == 255`.
        /// Never saturates — matches NEON `vsubq_u8`.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// let r = U8x16::zero().sub(U8x16::splat(1));
        /// assert_eq!(r.to_array(), [255u8; 16]);
        /// ```
        #[inline(always)]
        pub fn sub(self, other: Self) -> Self {
            Self(u8x16_sub(self.0, other.0))
        }

        /// Lane-wise unsigned minimum (`u8x16_min`).
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// let r = U8x16::splat(200).min(U8x16::splat(10));
        /// assert_eq!(r.to_array(), [10u8; 16]);
        /// ```
        #[inline(always)]
        pub fn min(self, other: Self) -> Self {
            Self(u8x16_min(self.0, other.0))
        }

        /// Lane-wise unsigned maximum (`u8x16_max`). Unsigned: `200 > 10`.
        ///
        /// # Examples
        /// ```rust,ignore
        /// use ndarray::simd::U8x16;
        /// let r = U8x16::splat(200).max(U8x16::splat(10));
        /// assert_eq!(r.to_array(), [200u8; 16]);
        /// ```
        #[inline(always)]
        pub fn max(self, other: Self) -> Self {
            Self(u8x16_max(self.0, other.0))
        }
    }

    impl fmt::Debug for U8x16 {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "U8x16({:?})", self.to_array())
        }
    }
    impl PartialEq for U8x16 {
        fn eq(&self, other: &Self) -> bool {
            self.to_array() == other.to_array()
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // U32x4 / U32x16 — u32 ARX lanes (ChaCha20 / BLAKE), NEON-style.
    //
    // `U32x4` is the dispatched native unit (one `v128`, u32x4 interpretation);
    // `U32x16` is the 16-wide polyfill `[U32x4; 4]`, fanning each op over the 4
    // sub-lanes — the same composition `simd_neon` uses (`[U32x4; 4]`, where
    // NEON's U32x4 wraps `uint32x4_t`). `U32x16`'s consumer API (`Add` /
    // `BitXor` / `rotate_left`) mirrors `simd_avx512::U32x16` exactly, so one
    // source (the ChaCha20 backend) compiles unchanged on every tier. The u32
    // ARX ops are all safe wasm intrinsics; only the v128 load/store are unsafe.
    // ════════════════════════════════════════════════════════════════════

    /// 4×u32 in one WASM `v128` (u32x4 interpretation) — the native ARX unit.
    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub struct U32x4(pub v128);

    impl U32x4 {
        pub const LANES: usize = 4;

        #[inline(always)]
        pub fn splat(v: u32) -> Self {
            Self(u32x4_splat(v))
        }

        #[inline(always)]
        pub fn from_array(a: [u32; 4]) -> Self {
            // SAFETY: a `[u32; 4]` is exactly 16 bytes; one unaligned v128 load.
            Self(unsafe { v128_load(a.as_ptr() as *const v128) })
        }

        #[inline(always)]
        pub fn to_array(self) -> [u32; 4] {
            let mut a = [0u32; 4];
            // SAFETY: store writes exactly 16 bytes into the 16-byte array.
            unsafe { v128_store(a.as_mut_ptr() as *mut v128, self.0) };
            a
        }

        #[inline(always)]
        pub fn add(self, o: Self) -> Self {
            Self(u32x4_add(self.0, o.0))
        }

        #[inline(always)]
        pub fn bitxor(self, o: Self) -> Self {
            Self(v128_xor(self.0, o.0))
        }

        /// Lane-wise left-rotate by `n` bits — the ARX rotate (matches
        /// `u32::rotate_left`). wasm has no rotate op, so this is the shift-or
        /// with the `n % 32 == 0` guard (`u32x4_shr` by 32 would over-shift);
        /// `u32x4_shl`/`u32x4_shr` already mask the count to `& 31`, so
        /// non-zero `n` is exact. Rotate amount is a public ARX constant.
        #[inline(always)]
        pub fn rotate_left(self, n: u32) -> Self {
            let n = n % 32;
            if n == 0 {
                return self;
            }
            Self(v128_or(u32x4_shl(self.0, n), u32x4_shr(self.0, 32 - n)))
        }
    }

    /// 16×u32 as `[U32x4; 4]` — the NEON-style 16-wide polyfill. Consumer API
    /// (`Add` / `BitXor` / `rotate_left`) matches `simd_avx512::U32x16`.
    #[derive(Copy, Clone)]
    #[repr(align(64))]
    pub struct U32x16(pub [U32x4; 4]);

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
        /// Set difference: `self & !other`, lane-wise — one `v128.andnot` per
        /// 128-bit part (the wasm intrinsic's argument order already matches
        /// this crate's direction). Reference doc: `simd_avx512::U32x16::andnot`.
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
            Self([
                U32x4(v128_andnot(self.0[0].0, other.0[0].0)),
                U32x4(v128_andnot(self.0[1].0, other.0[1].0)),
                U32x4(v128_andnot(self.0[2].0, other.0[2].0)),
                U32x4(v128_andnot(self.0[3].0, other.0[3].0)),
            ])
        }

        /// Any 3-input boolean function of `self`, `b` and `c` — Intel's
        /// VPTERNLOG convention, matched exactly by every backend. Named
        /// immediates: `crate::simd::ternlog`. Only `0..=255` is legal,
        /// enforced at compile time on every backend. Composed per 128-bit
        /// part from `v128` bit ops; the minterm branches fold at compile
        /// time, so only the truth table's terms survive.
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
            // GENERATED lowering (tools/gen_ternlog_bodies.py), per 128-bit quad.
            Self(core::array::from_fn(|p| {
                let (x, y, z) = (self.0[p].0, b.0[p].0, c.0[p].0);
                let t0: u8 = ((IMM & 1) | ((IMM >> 1) & 2) | ((IMM >> 2) & 4) | ((IMM >> 3) & 8)) as u8;
                let t1: u8 = (((IMM >> 1) & 1) | ((IMM >> 2) & 2) | ((IMM >> 3) & 4) | ((IMM >> 4) & 8)) as u8;
                U32x4({
                    if t0 == t1 {
                        ternlog_two_input_v128(t0, x, y)
                    } else if t0 == 0 {
                        v128_and(z, ternlog_two_input_v128(t1, x, y))
                    } else if t1 == 0 {
                        v128_andnot(ternlog_two_input_v128(t0, x, y), z)
                    } else if t1 == (t0 ^ 0xF) {
                        v128_xor(z, ternlog_two_input_v128(t0, x, y))
                    } else if t0 == 0xF {
                        v128_or(v128_not(z), ternlog_two_input_v128(t1, x, y))
                    } else if t1 == 0xF {
                        v128_or(z, ternlog_two_input_v128(t0, x, y))
                    } else {
                        v128_or(
                            v128_andnot(ternlog_two_input_v128(t0, x, y), z),
                            v128_and(ternlog_two_input_v128(t1, x, y), z),
                        )
                    }
                })
            }))
        }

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

        /// Wrapping horizontal sum (`u32x4_add` tree, four extracts) — the
        /// same method the AVX2 / AVX-512 / scalar `U32x16` carry; missing on
        /// this backend until the aarch64 codegen witness exposed the gap on
        /// 2026-09-14 (the wasm twin was closed in the same pass).
        ///
        /// # Examples
        /// ```rust,ignore
        /// let v = U32x16::from_array(core::array::from_fn(|i| i as u32)); // 0..16
        /// assert_eq!(v.reduce_sum(), 120);
        /// assert_eq!(U32x16::splat(u32::MAX).reduce_sum(), u32::MAX.wrapping_mul(16));
        /// ```
        #[inline(always)]
        pub fn reduce_sum(self) -> u32 {
            let t = u32x4_add(u32x4_add(self.0[0].0, self.0[1].0), u32x4_add(self.0[2].0, self.0[3].0));
            u32x4_extract_lane::<0>(t)
                .wrapping_add(u32x4_extract_lane::<1>(t))
                .wrapping_add(u32x4_extract_lane::<2>(t))
                .wrapping_add(u32x4_extract_lane::<3>(t))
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
        /// Bit `i` of the result is set iff `self.lane(i) == other.lane(i)`.
        /// Bit order is **LSB-first**: lane `0` occupies bit `0`. Same
        /// convention as the native wasm `I32x16::cmpge_zero_mask` /
        /// `I32x16::gt_bitmask` below.
        ///
        /// Edge cases: equality is exact bitwise comparison over the full
        /// 32-bit range, so `u32::MAX` and `0` behave like any other value —
        /// no saturation, wrapping, or signedness question arises.
        ///
        /// Plain index loop over the `[U32x4; 4]` fan-out; LLVM lowers this
        /// shape to `i32x4.eq` plus a narrowing extraction under `simd128`.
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

    impl U32x16 {
        /// Full 64-bit product of the EVEN u32 lanes: lane `k` (0..8) of the
        /// result is `(self[2k] as u64) * (rhs[2k] as u64)`; odd lanes are
        /// ignored. Exact, never wraps (`(2^32 - 1)^2 < 2^64`).
        ///
        /// Per `v128`: the high 32 bits of each u64 are cleared (leaving the even
        /// u32 lane zero-extended), then one `i64x2.mul` — both factors are
        /// below 2^32, so the wrapping 64-bit product is the exact u64 product.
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
            let low32 = u64x2_splat(0xFFFF_FFFF);
            U64x8(core::array::from_fn(|k| {
                let a = v128_and(self.0[k].0, low32);
                let b = v128_and(rhs.0[k].0, low32);
                U64x2(i64x2_mul(a, b))
            }))
        }
    }

    /// Lane-wise wrapping difference (`i32x4.sub`).
    impl core::ops::Sub for U32x16 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, r: Self) -> Self {
            Self([0, 1, 2, 3].map(|i| U32x4(u32x4_sub(self.0[i].0, r.0[i].0))))
        }
    }

    impl Add for U32x16 {
        type Output = Self;
        #[inline(always)]
        fn add(self, r: Self) -> Self {
            Self([self.0[0].add(r.0[0]), self.0[1].add(r.0[1]), self.0[2].add(r.0[2]), self.0[3].add(r.0[3])])
        }
    }

    impl BitXor for U32x16 {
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

    impl fmt::Debug for U32x16 {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "U32x16({:?})", self.to_array())
        }
    }

    impl PartialEq for U32x16 {
        fn eq(&self, other: &Self) -> bool {
            self.to_array() == other.to_array()
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // Lowercase aliases (consumer-API parity with the other backends)
    // ════════════════════════════════════════════════════════════════════

    #[allow(non_camel_case_types)]
    pub type f32x16 = F32x16;
    #[allow(non_camel_case_types)]
    pub type f64x8 = F64x8;
    #[allow(non_camel_case_types)]
    pub type i8x16 = I8x16;
    #[allow(non_camel_case_types)]
    pub type u8x16 = U8x16;
    #[allow(non_camel_case_types)]
    pub type u32x16 = U32x16;
    /// Lowercase alias of the native wasm [`I32x16`] (travels with the type).
    #[allow(non_camel_case_types)]
    pub type i32x16 = I32x16;
    /// Lowercase alias of the native wasm [`U64x8`] (travels with the type).
    #[allow(non_camel_case_types)]
    pub type u64x8 = U64x8;

    // ════════════════════════════════════════════════════════════════════
    // Free hot-kernel functions — v128 counterparts to the NEON kernels in
    // `simd_neon.rs` (dot / Hamming / Base17 / codebook gather).
    // ════════════════════════════════════════════════════════════════════

    /// 4×f32 dot product via v128 multiply + horizontal sum.
    #[inline(always)]
    pub fn dot_f32x4_wasm(a: &[f32; 4], b: &[f32; 4]) -> f32 {
        // SAFETY: both arrays are exactly 16 bytes.
        let (va, vb) = unsafe { (v128_load(a.as_ptr() as *const v128), v128_load(b.as_ptr() as *const v128)) };
        let p = f32x4_mul(va, vb);
        f32x4_extract_lane::<0>(p)
            + f32x4_extract_lane::<1>(p)
            + f32x4_extract_lane::<2>(p)
            + f32x4_extract_lane::<3>(p)
    }

    /// Per-byte population count of a 16-byte register (`i8x16_popcnt`).
    #[inline(always)]
    pub fn popcount_u8x16_wasm(data: v128) -> v128 {
        i8x16_popcnt(data)
    }

    /// Horizontal sum of the 16 unsigned bytes of a v128 into a `u32`.
    #[inline(always)]
    fn hsum_u8x16(v: v128) -> u32 {
        let mut tmp = [0u8; 16];
        // SAFETY: 16-byte store into a 16-byte array.
        unsafe { v128_store(tmp.as_mut_ptr() as *mut v128, v) };
        tmp.iter().map(|&b| b as u32).sum()
    }

    /// Hamming distance of two 16-byte chunks: XOR → popcount → horizontal sum.
    #[inline(always)]
    pub fn hamming_u8x16_wasm(a: &[u8; 16], b: &[u8; 16]) -> u32 {
        // SAFETY: both arrays are exactly 16 bytes.
        let (va, vb) = unsafe { (v128_load(a.as_ptr() as *const v128), v128_load(b.as_ptr() as *const v128)) };
        hsum_u8x16(i8x16_popcnt(v128_xor(va, vb)))
    }

    /// Hamming distance of two 64-byte fingerprints via 4 × v128 XOR+popcount.
    ///
    /// This is the `Fingerprint<256>` / 512-bit-plane distance hot path: four
    /// 16-byte lanes XOR'd, popcounted (`i8x16_popcnt`), and reduced.
    #[inline(always)]
    pub fn hamming_u8x64_wasm(a: &[u8; 64], b: &[u8; 64]) -> u32 {
        let mut total = 0u32;
        for k in 0..4 {
            // SAFETY: offset 16*k stays within the 64-byte arrays for k in 0..4.
            let (va, vb) = unsafe {
                (v128_load(a.as_ptr().add(16 * k) as *const v128), v128_load(b.as_ptr().add(16 * k) as *const v128))
            };
            total += hsum_u8x16(i8x16_popcnt(v128_xor(va, vb)));
        }
        total
    }

    /// Base17 L1 distance: `Σ |a[i] - b[i]|` over 17 `i16` elements.
    ///
    /// Each 8-wide block is sign-extended `i16 → i32`
    /// (`i32x4_extend_{low,high}_i16x8`) **before** the subtract, so
    /// `|a[i] - b[i]|` is computed entirely in i32 and never wraps — bit-exact
    /// against the scalar reference for the full i16 input range (the 17th
    /// element is handled scalar). Differencing in i16 first (as NEON's
    /// `vabdq_s16` does) would wrap when `|a-b| > i16::MAX`; this path is the
    /// stricter i32-domain form, so it matches the scalar reference even on
    /// pathological large-magnitude inputs.
    #[inline(always)]
    pub fn base17_l1_wasm(a: &[i16; 17], b: &[i16; 17]) -> i32 {
        #[inline(always)]
        fn abs_diff_block(a: *const i16, b: *const i16) -> i32 {
            // SAFETY: caller guarantees 8 readable i16 (16 bytes) at each ptr.
            let (va, vb) = unsafe { (v128_load(a as *const v128), v128_load(b as *const v128)) };
            // Sign-extend the low and high 4×i16 halves to 4×i32, difference and
            // abs in i32 (max |a-b| = 65535 fits i32 — no overflow for any i16).
            let dlo = i32x4_sub(i32x4_extend_low_i16x8(va), i32x4_extend_low_i16x8(vb));
            let dhi = i32x4_sub(i32x4_extend_high_i16x8(va), i32x4_extend_high_i16x8(vb));
            let s = i32x4_add(i32x4_abs(dlo), i32x4_abs(dhi));
            i32x4_extract_lane::<0>(s)
                + i32x4_extract_lane::<1>(s)
                + i32x4_extract_lane::<2>(s)
                + i32x4_extract_lane::<3>(s)
        }
        // SAFETY: a/b have 17 elements; the two blocks read indices 0..8 and 8..16.
        let lo = abs_diff_block(a.as_ptr(), b.as_ptr());
        let hi = unsafe { abs_diff_block(a.as_ptr().add(8), b.as_ptr().add(8)) };
        lo + hi + (a[16] as i32 - b[16] as i32).abs()
    }

    /// Codebook gather: accumulate `indices.len()` centroids (each `dim`-wide,
    /// `dim` a multiple of 4) into `output` via v128 adds. v128 counterpart to
    /// `codebook_gather_f32x4_neon`.
    #[inline(always)]
    pub fn codebook_gather_f32x4_wasm(centroids: &[f32], indices: &[u8], dim: usize, output: &mut [f32]) {
        debug_assert!(dim % 4 == 0);
        debug_assert!(output.len() >= dim);
        let chunks = dim / 4;
        for c in 0..chunks {
            let mut acc = f32x4_splat(0.0);
            for &idx in indices {
                let off = idx as usize * dim + c * 4;
                // SAFETY: caller guarantees `idx*dim + dim <= centroids.len()`.
                let v = unsafe { v128_load(centroids.as_ptr().add(off) as *const v128) };
                acc = f32x4_add(acc, v);
            }
            // SAFETY: c*4 + 4 <= dim <= output.len().
            unsafe { v128_store(output.as_mut_ptr().add(c * 4) as *mut v128, acc) };
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // INT8 dot / GEMM — i8×i8→i32 via i16-widen + i32-pairwise-reduce.
    //
    // wasm32 SIMD128 has no VNNI-style unsigned×signed dot-product
    // instruction (no `VPDPBUSD` analogue — see `hpc::amx_matmul`'s AMX /
    // AVX-512-VNNI / AVX-VNNI tiers on x86_64, which all shift i8 → u8 to
    // feed exactly such an instruction), so this is the wasm32+simd128
    // tier of `matmul_i8_to_i32`'s dispatch ladder: signed i8×i8 products
    // widen to i16 via `i16x8_extmul_{low,high}_i8x16` (both operands are
    // read as SIGNED `i8x16` — confirmed against the `core::arch::wasm32`
    // source, which implements these via a sign-extending
    // `simd_cast::<i8x8, i16x8>`, distinct from the separate `_u8x16`
    // unsigned entry points), then each i16x8 half reduces to i32x4 via
    // `i32x4_extadd_pairwise_i16x8` (signed adjacent-pair sum).
    // ════════════════════════════════════════════════════════════════════

    /// i8×i8→i32 dot product over the first `k` elements of `a`/`b`.
    ///
    /// **Exactness.** `i8::MIN * i8::MIN = (-128) * (-128) = 16384` is the
    /// largest possible `|product|`; it fits `i16` (max `32767`) with
    /// headroom, so `i16x8_extmul_{low,high}_i8x16` never overflows. The
    /// pairwise sum of two such products maxes at `32768`, still well
    /// inside `i32`, so `i32x4_extadd_pairwise_i16x8` never overflows
    /// either. Accumulating the per-chunk `i32x4` partials (`i32x4_add`)
    /// and horizontal-reducing at the end is therefore bit-identical, for
    /// any `k`, to the plain scalar reference `Σ a[i] as i32 * b[i] as
    /// i32` — up to the same `i32`-accumulator overflow ceiling the
    /// scalar form already has (roughly `k > i32::MAX / 16384 ≈
    /// 131_072`, unreachable for any realistic GEMM dimension).
    ///
    /// **No sign-shift bias trick needed.** Unlike the AMX / AVX-512-VNNI
    /// / AVX-VNNI tiers in `hpc::amx_matmul::matmul_i8_to_i32` (which
    /// shift i8 → u8 by `+128` to feed an unsigned×signed instruction,
    /// then subtract `128 · colsum(B)` to undo the bias), signed×signed
    /// multiply is native to this i16-widening path, so no bias
    /// correction is required here.
    ///
    /// `a` and `b` must have length `>= k`; only the first `k` elements
    /// of each are read. The tail (`k % 16 != 0`) is a plain scalar
    /// accumulation over the remaining `< 16` elements, using the same
    /// `i32` accumulation as the SIMD path.
    #[inline(always)]
    pub fn dot_i8_to_i32_wasm(a: &[i8], b: &[i8], k: usize) -> i32 {
        debug_assert!(a.len() >= k && b.len() >= k);
        let chunks = k / 16;
        let tail = k % 16;

        let mut acc = i32x4_splat(0);
        for c in 0..chunks {
            let off = c * 16;
            // SAFETY: `off + 16 <= chunks * 16 <= k <= a.len()` (and
            // likewise for `b`), so both loads read exactly 16 in-bounds
            // bytes.
            let (va, vb) = unsafe {
                (v128_load(a.as_ptr().add(off) as *const v128), v128_load(b.as_ptr().add(off) as *const v128))
            };
            let lo = i32x4_extadd_pairwise_i16x8(i16x8_extmul_low_i8x16(va, vb));
            let hi = i32x4_extadd_pairwise_i16x8(i16x8_extmul_high_i8x16(va, vb));
            acc = i32x4_add(acc, i32x4_add(lo, hi));
        }

        let mut sum = i32x4_extract_lane::<0>(acc)
            + i32x4_extract_lane::<1>(acc)
            + i32x4_extract_lane::<2>(acc)
            + i32x4_extract_lane::<3>(acc);

        for t in 0..tail {
            let idx = chunks * 16 + t;
            sum += a[idx] as i32 * b[idx] as i32;
        }
        sum
    }

    /// i8×i8 → i32 GEMM: `c[i*n+j] = Σ_p a[i*k+p] * b[p*n+j]`.
    ///
    /// Row-major `a` (M×K), row-major `b` (K×N), row-major `c` (M×N,
    /// fully OVERWRITTEN — not accumulated). `b`'s "columns" are strided
    /// (stride `n`) in its row-major layout, which the contiguous v128
    /// loads in [`dot_i8_to_i32_wasm`] can't walk directly, so this
    /// transposes `b` into an `n × k` column-major scratch buffer ONCE (a
    /// plain `O(k·n)` data reshuffle — not a change to the dot-product
    /// kernel's intrinsic sequence itself) and then calls
    /// `dot_i8_to_i32_wasm` once per output cell, matching row-major `a`
    /// against the now-contiguous transposed column of `b`.
    ///
    /// Bit-identical to the plain scalar `i8×i8→i32` triple-loop
    /// reference for any `m`/`n`/`k` (integer addition is associative /
    /// commutative, so summing the `k` products in a different order —
    /// per-cell dot product here vs. the scalar reference's `ikj`
    /// accumulation order — cannot change the exact result, only the
    /// memory-access pattern).
    #[inline(always)]
    pub fn matmul_i8_to_i32_wasm(a: &[i8], b: &[i8], c: &mut [i32], m: usize, n: usize, k: usize) {
        debug_assert!(a.len() >= m * k);
        debug_assert!(b.len() >= k * n);
        debug_assert!(c.len() >= m * n);

        let mut b_t = vec![0i8; n * k];
        for p in 0..k {
            for j in 0..n {
                b_t[j * k + p] = b[p * n + j];
            }
        }
        for i in 0..m {
            let a_row = &a[i * k..i * k + k];
            for j in 0..n {
                let b_col = &b_t[j * k..j * k + k];
                c[i * n + j] = dot_i8_to_i32_wasm(a_row, b_col, k);
            }
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // BF16 batch conversion — v128-accelerated (shift, no hardware BF16).
    // ════════════════════════════════════════════════════════════════════

    /// Batch BF16 (`u16` bits) → f32: `f32::from_bits((bits as u32) << 16)`,
    /// 4 lanes at a time via `i32x4` widening + shift. Tail is scalar.
    #[inline(always)]
    pub fn bf16_to_f32_batch_wasm(input: &[u16], output: &mut [f32]) {
        let n = input.len().min(output.len());
        let chunks = n / 4;
        for c in 0..chunks {
            let base = c * 4;
            // Widen 4 × u16 → 4 × u32, shift left 16, reinterpret as f32.
            let widened = i32x4(
                (input[base] as i32) << 16,
                (input[base + 1] as i32) << 16,
                (input[base + 2] as i32) << 16,
                (input[base + 3] as i32) << 16,
            );
            // SAFETY: writes 4 × f32 (16 bytes) at base; base+4 <= n <= output.len().
            unsafe { v128_store(output.as_mut_ptr().add(base) as *mut v128, widened) };
        }
        for i in (chunks * 4)..n {
            output[i] = f32::from_bits((input[i] as u32) << 16);
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // Tests — run under a wasm runtime (e.g. node) with simd128 enabled.
    // ════════════════════════════════════════════════════════════════════

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn f32x16_load_add_store() {
            let a: [f32; 16] = core::array::from_fn(|i| i as f32);
            let b: [f32; 16] = core::array::from_fn(|i| (i * 10) as f32);
            let c = F32x16::from_slice(&a) + F32x16::from_slice(&b);
            let out = c.to_array();
            for i in 0..16 {
                assert_eq!(out[i], (i + i * 10) as f32);
            }
        }

        #[test]
        fn f32x16_reduce_sum() {
            let v = F32x16::from_array(core::array::from_fn(|i| (i + 1) as f32));
            assert_eq!(v.reduce_sum(), 136.0); // 1..=16
        }

        #[test]
        fn f32x16_mul_add() {
            let r = F32x16::splat(2.0).mul_add(F32x16::splat(3.0), F32x16::splat(1.0));
            assert!((r.reduce_sum() - 112.0).abs() < 1e-4);
        }

        #[test]
        fn f32x16_mask_select() {
            let a = F32x16::from_array(core::array::from_fn(|i| (i + 1) as f32));
            let mask = a.simd_lt(F32x16::splat(8.5));
            let r = mask.select(F32x16::splat(1.0), F32x16::splat(0.0));
            assert!((r.reduce_sum() - 8.0).abs() < 1e-6);
        }

        #[test]
        fn f64x8_mul_add_reduce() {
            let r = F64x8::splat(2.0).mul_add(F64x8::splat(3.0), F64x8::splat(1.0));
            assert_eq!(r.reduce_sum(), 56.0);
        }

        #[test]
        fn i8x16_saturating_abs_min() {
            let r = I8x16::splat(i8::MIN).saturating_abs().to_array();
            assert!(r.iter().all(|&x| x == i8::MAX));
        }

        #[test]
        fn i8x16_from_i4_packed() {
            assert!(I8x16::from_i4_packed_u64(0)
                .to_array()
                .iter()
                .all(|&x| x == 0));
            assert!(I8x16::from_i4_packed_u64(u64::MAX)
                .to_array()
                .iter()
                .all(|&x| x == -1));
        }

        #[test]
        fn hamming_kernels() {
            let a = [0xFFu8; 64];
            let b = [0x00u8; 64];
            assert_eq!(hamming_u8x64_wasm(&a, &b), 512);
            let a16 = [0xFFu8; 16];
            let b16 = [0x0Fu8; 16];
            assert_eq!(hamming_u8x16_wasm(&a16, &b16), 64);
        }

        #[test]
        fn base17_l1_matches_scalar() {
            let a: [i16; 17] = core::array::from_fn(|i| i as i16);
            let b: [i16; 17] = core::array::from_fn(|i| (16 - i) as i16);
            let want: i32 = (0..17).map(|i| (a[i] as i32 - b[i] as i32).abs()).sum();
            assert_eq!(base17_l1_wasm(&a, &b), want);
        }

        #[test]
        fn base17_l1_no_i16_overflow() {
            // Large opposite-sign deltas: |a-b| = 60000 > i16::MAX. The i32-domain
            // path must not wrap (an i16-domain abs-diff would).
            let a: [i16; 17] = core::array::from_fn(|i| if i % 2 == 0 { 30000 } else { -30000 });
            let b: [i16; 17] = core::array::from_fn(|i| if i % 2 == 0 { -30000 } else { 30000 });
            let want: i32 = (0..17).map(|i| (a[i] as i32 - b[i] as i32).abs()).sum();
            assert_eq!(base17_l1_wasm(&a, &b), want);
            assert_eq!(want, 17 * 60000);
        }

        // ── SplitMix64 — deterministic PRNG shared by the INT8 GEMM parity
        // tests below (self-contained, no external dep). ──────────────────
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn next_i8(&mut self) -> i8 {
                (self.next_u64() & 0xFF) as u8 as i8
            }
        }

        /// Direct parity test of the dot-product primitive (not routed
        /// through the GEMM/transpose wrapper) across `k` values that hit:
        /// zero, sub-chunk, exactly one chunk, multiple chunks, and
        /// multiple chunks plus a tail.
        #[test]
        fn dot_i8_to_i32_wasm_matches_scalar_various_k() {
            for &k in &[0usize, 1, 3, 15, 16, 17, 31, 32, 33, 100] {
                let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0 ^ (k as u64));
                let a: Vec<i8> = (0..k).map(|_| rng.next_i8()).collect();
                let b: Vec<i8> = (0..k).map(|_| rng.next_i8()).collect();
                let expected: i32 = (0..k).map(|i| a[i] as i32 * b[i] as i32).sum();
                assert_eq!(dot_i8_to_i32_wasm(&a, &b, k), expected, "mismatch at k={k}");
            }
        }

        /// W1a-mandatory parity test: `matmul_i8_to_i32_wasm` (the wasm32
        /// SIMD128 arm feeding `matmul_i8_to_i32`'s dispatch ladder) vs a
        /// scalar `i8×i8→i32` GEMM reference, across several shapes
        /// including K not a multiple of 16. The scalar reference here
        /// replicates `hpc::amx_matmul::matmul_i8_to_i32`'s tier-4 scalar
        /// fallback verbatim (that module is `#[cfg(target_arch =
        /// "x86_64")]`-gated and therefore unreachable from a wasm32 test
        /// binary, so the reference is inlined rather than called into —
        /// same math: `c[i,j] = Σ_p a[i,p] as i32 * b[p,j] as i32`, plain
        /// `i32` accumulation, no sign-shift bias).
        #[test]
        fn wasm_matmul_i8_matches_scalar() {
            fn scalar_reference(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> Vec<i32> {
                let mut c = vec![0i32; m * n];
                for i in 0..m {
                    for p in 0..k {
                        let av = a[i * k + p] as i32;
                        for j in 0..n {
                            c[i * n + j] += av * b[p * n + j] as i32;
                        }
                    }
                }
                c
            }

            // Shapes deliberately include: exact multiples of 16, K not a
            // multiple of 16 (tail exercised), K < 16 (tail-only, zero
            // full chunks), and non-square M/N so row/col mixups show up.
            let shapes: &[(usize, usize, usize)] =
                &[(1, 1, 1), (4, 3, 5), (2, 2, 16), (3, 5, 17), (8, 4, 31), (5, 6, 64), (7, 1, 33), (1, 9, 100)];

            let mut rng = SplitMix64(0xC0FF_EE12_3456_78);
            for &(m, n, k) in shapes {
                let mut a: Vec<i8> = (0..m * k).map(|_| rng.next_i8()).collect();
                let mut b: Vec<i8> = (0..k * n).map(|_| rng.next_i8()).collect();
                // Force the i8::MIN/i8::MAX extremes in explicitly: the
                // exactness argument in `dot_i8_to_i32_wasm`'s doc comment
                // hinges on i8::MIN * i8::MIN being the largest-magnitude
                // product, so it must appear in the corpus rather than
                // rely on the PRNG landing on it.
                if !a.is_empty() {
                    a[0] = i8::MIN;
                }
                if !b.is_empty() {
                    b[0] = i8::MIN;
                }
                if a.len() > 1 {
                    a[1] = i8::MAX;
                }
                if b.len() > 1 {
                    b[1] = i8::MAX;
                }

                let expected = scalar_reference(&a, &b, m, n, k);
                let mut actual = vec![0i32; m * n];
                matmul_i8_to_i32_wasm(&a, &b, &mut actual, m, n, k);

                assert_eq!(actual, expected, "mismatch at shape m={m} n={n} k={k}");
            }
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // Native U64x8 / I32x16 — the two lane types the mask family rides
    // (2026-09-13, PR #306 five-flavour audit)
    // ════════════════════════════════════════════════════════════════════
    //
    // `simd_masking_ops` builds every bulk mask op on `U64x8` and the whole
    // signed-compare family on `I32x16::gt_bitmask`; until this section both
    // came from the SCALAR backend on wasm32, so the mask lane ran per-element
    // loops while only the `U32x16` paths reached v128. Same `[quad; 4]`
    // fan-out as `U32x16`; every op is the simd128 instruction per quad. The
    // simd128 intrinsics are safe on the pinned toolchain — no `unsafe` here;
    // quads are built with the `u64x2(..)` / `i32x4(..)` constructors and
    // read back with `*_extract_lane`, so no raw-pointer loads either.
    // Surface = the scalar backend's `impl_int_type!` set plus its `U64x8` /
    // `I32x16` extras, signature for signature.

    /// 2×u64 in one `v128`.
    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub struct U64x2(pub v128);

    /// 4×i32 in one `v128`.
    #[derive(Copy, Clone)]
    #[repr(transparent)]
    pub struct I32x4(pub v128);

    /// 8×u64 backed by 4× `v128` (`[U64x2; 4]`). The packed-mask word lane.
    #[derive(Copy, Clone)]
    #[repr(align(64))]
    pub struct U64x8(pub [U64x2; 4]);

    impl Default for U64x8 {
        #[inline(always)]
        fn default() -> Self {
            Self::splat(0)
        }
    }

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
            let bit = u64x2_splat(crate::simd_masking_ops::BIT_IN_BYTE);
            let low32 = u64x2_splat(0xFFFF_FFFF);
            let mut out = self.0;
            for (q, lane) in out.iter_mut().enumerate() {
                // SAFETY: simd128 is compiled in on this arm. Each load touches 16 bytes at
                // offset 16*q of a 64-byte array, q < 4; `v128_load` needs no alignment. Byte `i`
                // of `spread` repeats mask byte `i / 8`, so testing bit `i % 8` against
                // `BIT_IN_BYTE` gives 0xFF exactly where bit `i` of `keep` is set.
                let kept = unsafe {
                    let m = i8x16_eq(v128_and(v128_load((spread.as_ptr() as *const v128).add(q)), bit), bit);
                    v128_and(v128_load((a.as_ptr() as *const v128).add(q)), m)
                };
                // Bytes to u16 pairs to u32 quads; each u64 lane then holds two u32 sums,
                // added by masking and shifting (no shuffle).
                let s32 = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(kept));
                let s64 = i64x2_add(v128_and(s32, low32), u64x2_shr(s32, 32));
                *lane = U64x2(i64x2_add(lane.0, s64));
            }
            Self(out)
        }
    }

    impl U64x8 {
        pub const LANES: usize = 8;

        /// Broadcast (`u64x2_splat` ×4).
        #[inline(always)]
        pub fn splat(v: u64) -> Self {
            Self([U64x2(u64x2_splat(v)); 4])
        }

        /// All-zero lanes.
        #[inline(always)]
        pub fn zero() -> Self {
            Self::splat(0)
        }

        /// Load the first 8 elements of `s`. Panics if `s.len() < 8`.
        #[inline(always)]
        pub fn from_slice(s: &[u64]) -> Self {
            assert!(s.len() >= 8);
            Self([
                U64x2(u64x2(s[0], s[1])),
                U64x2(u64x2(s[2], s[3])),
                U64x2(u64x2(s[4], s[5])),
                U64x2(u64x2(s[6], s[7])),
            ])
        }

        #[inline(always)]
        pub fn from_array(a: [u64; 8]) -> Self {
            Self::from_slice(&a)
        }

        #[inline(always)]
        pub fn to_array(self) -> [u64; 8] {
            let mut o = [0u64; 8];
            self.copy_to_slice(&mut o);
            o
        }

        /// Store the 8 lanes into the front of `s`. Panics if `s.len() < 8`.
        #[inline(always)]
        pub fn copy_to_slice(self, s: &mut [u64]) {
            assert!(s.len() >= 8);
            for p in 0..4 {
                s[2 * p] = u64x2_extract_lane::<0>(self.0[p].0);
                s[2 * p + 1] = u64x2_extract_lane::<1>(self.0[p].0);
            }
        }

        /// Wrapping horizontal sum: `i64x2_add` tree, two lane extracts.
        #[inline(always)]
        pub fn reduce_sum(self) -> u64 {
            let t = i64x2_add(i64x2_add(self.0[0].0, self.0[1].0), i64x2_add(self.0[2].0, self.0[3].0));
            u64x2_extract_lane::<0>(t).wrapping_add(u64x2_extract_lane::<1>(t))
        }

        /// Lane-wise left-rotate by `n` bits, `n` mod 64 (`i64x2_shl` | `u64x2_shr`).
        #[inline(always)]
        pub fn rotate_left(self, n: u32) -> Self {
            let n = n % 64;
            if n == 0 {
                return self;
            }
            Self(core::array::from_fn(|p| U64x2(v128_or(i64x2_shl(self.0[p].0, n), u64x2_shr(self.0[p].0, 64 - n)))))
        }

        /// Lane-wise right-rotate — `rotr(n) == rotl(64 - n)` exactly.
        #[inline(always)]
        pub fn rotate_right(self, n: u32) -> Self {
            let n = n % 64;
            if n == 0 {
                return self;
            }
            self.rotate_left(64 - n)
        }

        /// Lane-wise `lo32(self) × lo32(rhs)` as an exact `u64` — the
        /// widening 32×32→64 multiply. Per `v128`: the low 32 bits of the two
        /// u64 lanes are u32 lanes 0 and 2 (little-endian), gathered into
        /// lanes 0 and 1 by `i32x4_shuffle::<0, 2, 0, 2>`, then
        /// `u64x2_extmul_low_u32x4` widens their product. The high 32 bits
        /// of every input lane are ignored; the product cannot overflow.
        /// argon2's BlaMka multiply.
        #[inline(always)]
        pub fn mul_lo32(self, rhs: Self) -> Self {
            Self(core::array::from_fn(|p| {
                let a = i32x4_shuffle::<0, 2, 0, 2>(self.0[p].0, self.0[p].0);
                let b = i32x4_shuffle::<0, 2, 0, 2>(rhs.0[p].0, rhs.0[p].0);
                U64x2(u64x2_extmul_low_u32x4(a, b))
            }))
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
        /// 32 `i64x2.shuffle`s, one per output pair.
        #[inline(always)]
        pub fn transpose8(rows: [Self; 8]) -> [Self; 8] {
            // Four `U64x2` pairs per register: a 4×4 grid of 2×2 blocks. Block
            // (bi, bj) = pair bj of rows 2bi, 2bi+1 -> pair bi of rows 2bj, 2bj+1.
            core::array::from_fn(|i| {
                let (bj, odd) = (i / 2, i % 2 == 1);
                Self(core::array::from_fn(|bi| {
                    let (x, y) = (rows[2 * bi].0[bj].0, rows[2 * bi + 1].0[bj].0);
                    U64x2(if odd {
                        i64x2_shuffle::<1, 3>(x, y)
                    } else {
                        i64x2_shuffle::<0, 2>(x, y)
                    })
                }))
            })
        }

        /// Lane-wise population count: `i8x16_popcnt`, then the pairwise
        /// widening adds up to 32-bit halves, then the two halves of each u64
        /// summed (`u64x2_shr` 32 + masked add).
        #[inline(always)]
        pub fn popcnt(self) -> Self {
            Self(core::array::from_fn(|p| {
                let bytes = i8x16_popcnt(self.0[p].0);
                let halves = u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(bytes));
                let lo = v128_and(halves, u64x2_splat(0xFFFF_FFFF));
                U64x2(i64x2_add(lo, u64x2_shr(halves, 32)))
            }))
        }

        /// XOR lane-wise, popcount, sum all 8 lanes — the 512-bit Hamming distance.
        #[inline(always)]
        pub fn xor_popcount(self, other: Self) -> u64 {
            (self ^ other).popcnt().reduce_sum()
        }

        /// Set difference: `self & !other` — `v128_andnot(a, b)` IS `a & !b`
        /// (unlike Intel's `andnot`). Same direction as every backend.
        #[inline(always)]
        pub fn andnot(self, other: Self) -> Self {
            Self(core::array::from_fn(|p| U64x2(v128_andnot(self.0[p].0, other.0[p].0))))
        }

        /// Any 3-input boolean function of `self`, `b` and `c`, selected by the
        /// const truth-table immediate `IMM` — Intel's VPTERNLOG convention
        /// (`index = (self << 2) | (b << 1) | c`, result bit = `(IMM >> index) & 1`),
        /// matched exactly by every backend. Only `0..=255` is legal
        /// (compile-time assert). Named immediates: `crate::simd::ternlog`.
        /// The body is generated (`tools/gen_ternlog_bodies.py`): a
        /// Shannon-expanded ladder in `v128_and/or/xor/andnot` per quad.
        #[inline(always)]
        pub fn ternlog<const IMM: i32>(self, b: Self, c: Self) -> Self {
            const { assert!(IMM >= 0 && IMM <= 255, "ternlog IMM is an 8-bit truth table") }
            // GENERATED lowering (tools/gen_ternlog_bodies.py), per 128-bit quad.
            Self(core::array::from_fn(|p| {
                let (x, y, z) = (self.0[p].0, b.0[p].0, c.0[p].0);
                let t0: u8 = ((IMM & 1) | ((IMM >> 1) & 2) | ((IMM >> 2) & 4) | ((IMM >> 3) & 8)) as u8;
                let t1: u8 = (((IMM >> 1) & 1) | ((IMM >> 2) & 2) | ((IMM >> 3) & 4) | ((IMM >> 4) & 8)) as u8;
                U64x2({
                    if t0 == t1 {
                        ternlog_two_input_v128(t0, x, y)
                    } else if t0 == 0 {
                        v128_and(z, ternlog_two_input_v128(t1, x, y))
                    } else if t1 == 0 {
                        v128_andnot(ternlog_two_input_v128(t0, x, y), z)
                    } else if t1 == (t0 ^ 0xF) {
                        v128_xor(z, ternlog_two_input_v128(t0, x, y))
                    } else if t0 == 0xF {
                        v128_or(v128_not(z), ternlog_two_input_v128(t1, x, y))
                    } else if t1 == 0xF {
                        v128_or(z, ternlog_two_input_v128(t0, x, y))
                    } else {
                        v128_or(
                            v128_andnot(ternlog_two_input_v128(t0, x, y), z),
                            v128_and(ternlog_two_input_v128(t1, x, y), z),
                        )
                    }
                })
            }))
        }

        /// Per-lane equality as a packed 8-bit bitmask: bit `i` set iff
        /// `self[i] == other[i]`. Bits at or above 8 are always zero — the
        /// `u8` return type has room for exactly 8, and there are only 8
        /// lanes.
        ///
        /// `u64x2_eq` needs no sign bias: bit equality is sign-agnostic, and
        /// wasm SIMD128 reflects that directly — it ships `u64x2_eq` as a
        /// plain `pub use i64x2_eq as u64x2_eq` alias, because there is no
        /// separate unsigned/signed equality instruction to begin with.
        /// Each compare yields an all-ones/all-zeros lane; `i64x2_bitmask`
        /// extracts the 2 per-quad bits directly — the same reduction
        /// `F64x8::cmp_mask` above already uses to fold 4× `v128` compare
        /// results into one packed mask.
        #[inline(always)]
        pub fn cmpeq_mask(self, other: Self) -> u8 {
            let mut bits: u8 = 0;
            for p in 0..4 {
                bits |= (i64x2_bitmask(u64x2_eq(self.0[p].0, other.0[p].0)) as u8) << (2 * p);
            }
            bits
        }

        /// Per-lane **unsigned** greater-than as a packed 8-bit bitmask:
        /// bit `i` set iff `self[i] > other[i]`. Bits at or above 8 are
        /// always zero.
        ///
        /// wasm SIMD128 has no unsigned ordered 64-bit compare — only the
        /// signed `i64x2_lt`/`i64x2_gt`/`i64x2_le`/`i64x2_ge` family, which
        /// stdarch documents as treating the operands "as if they were two
        /// vectors of 2 sixty-four-bit signed integers". So both operands
        /// are XORed with the sign bit (`0x8000_0000_0000_0000`) before the
        /// signed compare — an order-preserving bijection from unsigned to
        /// signed ordering. Same trick, same reasoning, as
        /// `U8x32::cmpgt_mask` in `simd_avx2.rs`, which documents and uses
        /// it at byte width: "AVX2 only has signed `_mm256_cmpgt_epi8`, so
        /// we XOR both operands with `0x80` to convert unsigned ↔ signed
        /// (preserves ordering for unsigned compare)."
        #[inline(always)]
        pub fn cmpgt_mask(self, other: Self) -> u8 {
            let bias = u64x2_splat(0x8000_0000_0000_0000);
            let mut bits: u8 = 0;
            for p in 0..4 {
                let a_s = v128_xor(self.0[p].0, bias);
                let b_s = v128_xor(other.0[p].0, bias);
                bits |= (i64x2_bitmask(i64x2_gt(a_s, b_s)) as u8) << (2 * p);
            }
            bits
        }
    }

    impl Add for U64x8 {
        type Output = Self;
        #[inline(always)]
        fn add(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| U64x2(i64x2_add(self.0[p].0, r.0[p].0))))
        }
    }
    impl Sub for U64x8 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| U64x2(i64x2_sub(self.0[p].0, r.0[p].0))))
        }
    }
    impl AddAssign for U64x8 {
        #[inline(always)]
        fn add_assign(&mut self, r: Self) {
            *self = *self + r;
        }
    }
    impl SubAssign for U64x8 {
        #[inline(always)]
        fn sub_assign(&mut self, r: Self) {
            *self = *self - r;
        }
    }
    impl core::ops::BitAnd for U64x8 {
        type Output = Self;
        #[inline(always)]
        fn bitand(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| U64x2(v128_and(self.0[p].0, r.0[p].0))))
        }
    }
    impl core::ops::BitOr for U64x8 {
        type Output = Self;
        #[inline(always)]
        fn bitor(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| U64x2(v128_or(self.0[p].0, r.0[p].0))))
        }
    }
    impl BitXor for U64x8 {
        type Output = Self;
        #[inline(always)]
        fn bitxor(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| U64x2(v128_xor(self.0[p].0, r.0[p].0))))
        }
    }
    impl core::ops::BitAndAssign for U64x8 {
        #[inline(always)]
        fn bitand_assign(&mut self, r: Self) {
            *self = *self & r;
        }
    }
    impl core::ops::BitOrAssign for U64x8 {
        #[inline(always)]
        fn bitor_assign(&mut self, r: Self) {
            *self = *self | r;
        }
    }
    impl core::ops::BitXorAssign for U64x8 {
        #[inline(always)]
        fn bitxor_assign(&mut self, r: Self) {
            *self = *self ^ r;
        }
    }
    impl core::ops::Not for U64x8 {
        type Output = Self;
        #[inline(always)]
        fn not(self) -> Self {
            Self(core::array::from_fn(|p| U64x2(v128_not(self.0[p].0))))
        }
    }
    /// Lane-wise `U32x16 << rhs` with per-lane counts below 32. simd128 has
    /// only a uniform shift, so this goes through lane extracts like `U64x8`.
    impl core::ops::Shl<Self> for U32x16 {
        type Output = Self;
        #[inline(always)]
        fn shl(self, r: Self) -> Self {
            debug_assert!(r.to_array().iter().all(|&n| n < 32), "U32x16 shift counts are a caller contract: < 32");
            let (a, n) = (self.to_array(), r.to_array());
            Self::from_array(core::array::from_fn(|i| a[i].wrapping_shl(n[i])))
        }
    }
    /// Lane-wise `U32x16 >> rhs` with per-lane counts (see `Shl`).
    impl core::ops::Shr<Self> for U32x16 {
        type Output = Self;
        #[inline(always)]
        fn shr(self, r: Self) -> Self {
            debug_assert!(r.to_array().iter().all(|&n| n < 32), "U32x16 shift counts are a caller contract: < 32");
            let (a, n) = (self.to_array(), r.to_array());
            Self::from_array(core::array::from_fn(|i| a[i].wrapping_shr(n[i])))
        }
    }
    /// Lane-wise `self << rhs` with PER-LANE counts. simd128 has only a uniform
    /// shift, so this one operator goes through lane extracts; the scalar
    /// backend's `<<` panics on a count of 64 or more in debug builds, so
    /// callers already stay inside `0..64`.
    impl core::ops::Shl<Self> for U64x8 {
        type Output = Self;
        #[inline(always)]
        fn shl(self, r: Self) -> Self {
            debug_assert!(r.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
            let (a, n) = (self.to_array(), r.to_array());
            Self::from_array(core::array::from_fn(|i| a[i].wrapping_shl(n[i] as u32)))
        }
    }
    /// Lane-wise `self >> rhs` with per-lane counts (see `Shl`).
    impl core::ops::Shr<Self> for U64x8 {
        type Output = Self;
        #[inline(always)]
        fn shr(self, r: Self) -> Self {
            debug_assert!(r.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
            let (a, n) = (self.to_array(), r.to_array());
            Self::from_array(core::array::from_fn(|i| a[i].wrapping_shr(n[i] as u32)))
        }
    }
    impl PartialEq for U64x8 {
        #[inline(always)]
        fn eq(&self, other: &Self) -> bool {
            (0..4).all(|p| i64x2_all_true(i64x2_eq(self.0[p].0, other.0[p].0)))
        }
    }
    impl fmt::Debug for U64x8 {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "U64x8({:?})", self.to_array())
        }
    }

    /// 16×i32 backed by 4× `v128` (`[I32x4; 4]`). The signed-compare lane:
    /// `gt_bitmask` / `cmpge_zero_mask` are `i32x4_gt` / `i32x4_ge` +
    /// `i32x4_bitmask` (no per-lane loop).
    #[derive(Copy, Clone)]
    #[repr(align(64))]
    pub struct I32x16(pub [I32x4; 4]);

    impl Default for I32x16 {
        #[inline(always)]
        fn default() -> Self {
            Self::splat(0)
        }
    }

    // The 32×i16 and 64×8 rungs come from the scalar backend on this arm (see `simd.rs`); their
    // narrows and widens are realized here with simd128 and gated off in `simd_scalar.rs`.
    impl crate::simd::I16x32 {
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
        pub fn from_i8x64_lo(v: crate::simd::I8x64) -> Self {
            Self::sign_extend_i8(&v.0.as_chunks::<32>().0[0])
        }

        /// Bytes 32..64 of `v`, sign-extended to `i16`: lane `i` is `v[32 + i] as i16`. See
        /// [`Self::from_i8x64_lo`].
        #[inline(always)]
        pub fn from_i8x64_hi(v: crate::simd::I8x64) -> Self {
            Self::sign_extend_i8(&v.0.as_chunks::<32>().0[1])
        }

        /// The 32 bytes of `bytes`, sign-extended to `i16` (`i16x8_extend_{low,high}_i8x16`).
        #[inline(always)]
        fn sign_extend_i8(bytes: &[i8; 32]) -> Self {
            let mut out = [0i16; 32];
            for q in 0..2 {
                // SAFETY: the load reads 16 bytes at `bytes[16q..]` (q < 2, 32 bytes); the
                // stores write 8 lanes each at `out[16q..]` and `out[16q + 8..]`. No alignment needed.
                unsafe {
                    let b = v128_load(bytes.as_ptr().add(16 * q) as *const v128);
                    v128_store(out.as_mut_ptr().add(16 * q) as *mut v128, i16x8_extend_low_i8x16(b));
                    v128_store(out.as_mut_ptr().add(16 * q + 8) as *mut v128, i16x8_extend_high_i8x16(b));
                }
            }
            Self::from_array(out)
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
        pub fn narrow_saturating_i8(self, hi: Self) -> crate::simd::I8x64 {
            let mut out = [0i8; 64];
            for (h, src) in [&self.0, &hi.0].into_iter().enumerate() {
                for j in 0..2 {
                    // SAFETY: the loads read 16 bytes at `src[16j..16j + 16]` (j < 2, 32 lanes);
                    // the store writes 16 bytes at `out[32h + 16j..]` (h, j < 2). No alignment needed.
                    unsafe {
                        let lo = v128_load(src.as_ptr().add(16 * j) as *const v128);
                        let hi = v128_load(src.as_ptr().add(16 * j + 8) as *const v128);
                        v128_store(out.as_mut_ptr().add(32 * h + 16 * j) as *mut v128, i8x16_narrow_i16x8(lo, hi));
                    }
                }
            }
            crate::simd::I8x64::from_array(out)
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
                    // SAFETY: as in `narrow_saturating_i8`; `u8x16_narrow_i16x8` saturates signed
                    // i16 to 0..=255.
                    unsafe {
                        let lo = v128_load(src.as_ptr().add(16 * j) as *const v128);
                        let hi = v128_load(src.as_ptr().add(16 * j + 8) as *const v128);
                        v128_store(out.as_mut_ptr().add(32 * h + 16 * j) as *mut v128, u8x16_narrow_i16x8(lo, hi));
                    }
                }
            }
            crate::simd::U8x64::from_array(out)
        }
    }

    /// `2^-460`, `2^460`, `2^960`: the range in which [`fma_f64_emulated`] is exact.
    const TWO_M460: f64 = f64::from_bits((1023 - 460) << 52);
    const TWO_460: f64 = f64::from_bits((1023 + 460) << 52);
    const TWO_960: f64 = f64::from_bits((1023 + 960) << 52);

    /// Two-sum: `s + e == x + y` exactly, `s = RN(x + y)`, for finite operands.
    #[inline(always)]
    fn two_sum(x: v128, y: v128) -> (v128, v128) {
        let s = f64x2_add(x, y);
        let yy = f64x2_sub(s, x);
        let e = f64x2_add(f64x2_sub(x, f64x2_sub(s, yy)), f64x2_sub(y, yy));
        (s, e)
    }

    /// Round-to-odd of `x + y`: `RN(x + y)`, moved one ulp toward the exact sum
    /// when it is inexact and its last mantissa bit is even. Lanes whose sum is
    /// not finite pass through unchanged.
    #[inline(always)]
    fn add_round_to_odd(x: v128, y: v128) -> v128 {
        let (s, e) = two_sum(x, y);
        let inexact = f64x2_ne(e, f64x2_splat(0.0));
        let finite = f64x2_lt(f64x2_abs(s), f64x2_splat(f64::INFINITY));
        let even = i64x2_eq(v128_and(s, i64x2_splat(1)), i64x2_splat(0));
        // -1 when `e` and `s` differ in sign (the exact sum is smaller in
        // magnitude), +1 otherwise; added to the bits it steps the magnitude.
        let step = v128_or(i64x2_shr(v128_xor(s, e), 63), i64x2_splat(1));
        i64x2_add(s, v128_and(step, v128_and(v128_and(inexact, finite), even)))
    }

    /// `a * b + c` for f32 lanes promoted to f64: the product is exact in f64,
    /// and the sum rounded to odd leaves the single rounding to f32 correct.
    #[inline(always)]
    fn fma_f32_in_f64(a: v128, b: v128, c: v128) -> v128 {
        add_round_to_odd(f64x2_mul(a, b), c)
    }

    /// Emulated f64 FMA (Boldo & Melquiond 2008): `ph + pl == a * b` (Dekker),
    /// `th + tl == c + ph` (two-sum), then `RN(th + RO(tl + pl))`. Exact for the
    /// operand range checked by `F64x8::mul_add`.
    #[inline(always)]
    fn fma_f64_emulated(a: v128, b: v128, c: v128) -> v128 {
        let split = |x: v128| {
            let t = f64x2_mul(f64x2_splat(134_217_729.0), x); // 2^27 + 1
            let hi = f64x2_sub(t, f64x2_sub(t, x));
            (hi, f64x2_sub(x, hi))
        };
        let (ah, al) = split(a);
        let (bh, bl) = split(b);
        let ph = f64x2_mul(a, b);
        let pl = f64x2_add(
            f64x2_add(f64x2_add(f64x2_sub(f64x2_mul(ah, bh), ph), f64x2_mul(ah, bl)), f64x2_mul(al, bh)),
            f64x2_mul(al, bl),
        );
        let (th, tl) = two_sum(c, ph);
        f64x2_add(th, add_round_to_odd(tl, pl))
    }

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
                // SAFETY: simd128 is compiled in on this arm. The two loads read 16 bytes at
                // offset 16*q of 64-byte arrays, q < 4; `v128_load` needs no alignment. Even
                // and odd bytes are widened into separate 16-bit lanes (zero-extended for
                // `a`, sign-extended for `b`), so `i32x4_dot_i16x8` sums exact products: the
                // even lanes give bytes 4j and 4j+2, the odd lanes 4j+1 and 4j+3.
                let (av, bv) = unsafe {
                    (v128_load(a.as_ptr().add(16 * q) as *const v128), v128_load(b.as_ptr().add(16 * q) as *const v128))
                };
                let even = i32x4_dot_i16x8(v128_and(av, u16x8_splat(0x00FF)), i16x8_shr(i16x8_shl(bv, 8), 8));
                let odd = i32x4_dot_i16x8(u16x8_shr(av, 8), i16x8_shr(bv, 8));
                quad.0 = i32x4_add(quad.0, i32x4_add(even, odd));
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
            let bit = u64x2_splat(crate::simd_masking_ops::BIT_IN_BYTE);
            for q in 0..4 {
                // SAFETY: simd128 is compiled in on this arm. Each load and store touches 16 bytes
                // at offset 16*q of a 64-byte array (`spread` is `[u64; 8]`), q < 4; `v128_load`
                // needs no alignment. Byte `i` of `spread` repeats mask byte `i / 8`, so testing
                // bit `i % 8` against `BIT_IN_BYTE` gives 0xFF exactly where bit `i` of `keep` is set.
                unsafe {
                    let m = i8x16_eq(v128_and(v128_load((spread.as_ptr() as *const v128).add(q)), bit), bit);
                    let p = (kept.as_mut_ptr() as *mut v128).add(q);
                    v128_store(p, v128_and(v128_load(p), m));
                }
            }
            self.dot4_u8_i8_add(crate::simd::U8x64::from_array(kept), b)
        }

        /// Per-lane `SaturatingRoundingDoublingHighMul` (gemmlowp / NEON `VQRDMULH`):
        /// `round(2*a*b / 2^32)`, ties toward +inf, `MIN * MIN` saturating to `MAX`.
        ///
        /// ```
        /// use ndarray::simd::I32x16;
        /// let a = I32x16::from_array([i32::MIN, 1 << 15, -(1 << 15), 3 << 15, 0, 1, -1, 7, 7, 7, 7, 7, 7, 7, 7, 7]);
        /// let b = I32x16::from_array([i32::MIN, 1 << 15, 1 << 15, 1 << 15, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
        /// let v = a.saturating_rounding_doubling_high_mul(b).to_array();
        /// assert_eq!(v[..7], [i32::MAX, 1, 0, 2, 0, 0, 0]);
        /// ```
        #[inline(always)]
        pub fn saturating_rounding_doubling_high_mul(self, b: Self) -> Self {
            let (x, y) = (self.to_array(), b.to_array());
            Self::from_array(core::array::from_fn(|i| crate::simd_fixedpoint::srdhm_i32(x[i], y[i])))
        }

        /// Per-lane rounding arithmetic right shift (ties away from zero) by a
        /// per-lane `exponent` in `0..=31`. Out-of-range exponents are a contract
        /// violation (`debug_assert` in the scalar reference; never UB).
        ///
        /// ```
        /// use ndarray::simd::I32x16;
        /// let x = I32x16::from_array([1, -1, 3, -3, 1 << 30, -(1 << 30), 5, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        /// let e = I32x16::from_array([1, 1, 1, 1, 31, 31, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        /// assert_eq!(x.rounding_divide_by_pot(e).to_array()[..7], [1, -1, 2, -2, 1, -1, 5]);
        /// ```
        #[inline(always)]
        pub fn rounding_divide_by_pot(self, exponent: Self) -> Self {
            let (x, e) = (self.to_array(), exponent.to_array());
            Self::from_array(core::array::from_fn(|i| crate::simd_fixedpoint::rounding_divide_by_pot_i32(x[i], e[i])))
        }

        /// Per-lane TFLM `MultiplyByQuantizedMultiplier` (double rounding) with
        /// per-lane `multiplier` (Q31, `>= 0`) and `shift` (`-31..=30`). `x << shift`
        /// must not overflow (it wraps).
        ///
        /// ```
        /// use ndarray::simd::I32x16;
        /// let x = I32x16::splat(1000);
        /// let m = I32x16::splat(1 << 30);
        /// let s = I32x16::from_array([1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        /// assert_eq!(x.multiply_by_quantized_multiplier(m, s).to_array()[..3], [1000, 250, 500]);
        /// ```
        #[inline(always)]
        pub fn multiply_by_quantized_multiplier(self, multiplier: Self, shift: Self) -> Self {
            let (x, m, s) = (self.to_array(), multiplier.to_array(), shift.to_array());
            Self::from_array(core::array::from_fn(|i| {
                crate::simd_fixedpoint::multiply_by_quantized_multiplier_i32(x[i], m[i], s[i])
            }))
        }

        /// Broadcast (`i32x4_splat` ×4).
        #[inline(always)]
        pub fn splat(v: i32) -> Self {
            Self([I32x4(i32x4_splat(v)); 4])
        }

        /// All-zero lanes.
        #[inline(always)]
        pub fn zero() -> Self {
            Self::splat(0)
        }

        /// Load the first 16 elements of `s`. Panics if `s.len() < 16`.
        #[inline(always)]
        pub fn from_slice(s: &[i32]) -> Self {
            assert!(s.len() >= 16);
            Self(core::array::from_fn(|p| I32x4(i32x4(s[4 * p], s[4 * p + 1], s[4 * p + 2], s[4 * p + 3]))))
        }

        #[inline(always)]
        pub fn from_array(a: [i32; 16]) -> Self {
            Self::from_slice(&a)
        }

        #[inline(always)]
        pub fn to_array(self) -> [i32; 16] {
            let mut o = [0i32; 16];
            self.copy_to_slice(&mut o);
            o
        }

        /// Store the 16 lanes into the front of `s`. Panics if `s.len() < 16`.
        #[inline(always)]
        pub fn copy_to_slice(self, s: &mut [i32]) {
            assert!(s.len() >= 16);
            for p in 0..4 {
                let q = self.0[p].0;
                s[4 * p] = i32x4_extract_lane::<0>(q);
                s[4 * p + 1] = i32x4_extract_lane::<1>(q);
                s[4 * p + 2] = i32x4_extract_lane::<2>(q);
                s[4 * p + 3] = i32x4_extract_lane::<3>(q);
            }
        }

        /// Wrapping horizontal sum (`i32x4_add` tree, four extracts).
        #[inline(always)]
        pub fn reduce_sum(self) -> i32 {
            let t = i32x4_add(i32x4_add(self.0[0].0, self.0[1].0), i32x4_add(self.0[2].0, self.0[3].0));
            i32x4_extract_lane::<0>(t)
                .wrapping_add(i32x4_extract_lane::<1>(t))
                .wrapping_add(i32x4_extract_lane::<2>(t))
                .wrapping_add(i32x4_extract_lane::<3>(t))
        }

        /// Minimum over all 16 lanes (`i32x4_min` tree, four extracts).
        #[inline(always)]
        pub fn reduce_min(self) -> i32 {
            let t = i32x4_min(i32x4_min(self.0[0].0, self.0[1].0), i32x4_min(self.0[2].0, self.0[3].0));
            i32x4_extract_lane::<0>(t)
                .min(i32x4_extract_lane::<1>(t))
                .min(i32x4_extract_lane::<2>(t))
                .min(i32x4_extract_lane::<3>(t))
        }

        /// Maximum over all 16 lanes (`i32x4_max` tree, four extracts).
        #[inline(always)]
        pub fn reduce_max(self) -> i32 {
            let t = i32x4_max(i32x4_max(self.0[0].0, self.0[1].0), i32x4_max(self.0[2].0, self.0[3].0));
            i32x4_extract_lane::<0>(t)
                .max(i32x4_extract_lane::<1>(t))
                .max(i32x4_extract_lane::<2>(t))
                .max(i32x4_extract_lane::<3>(t))
        }

        /// Lane-wise minimum (`i32x4_min`).
        #[inline(always)]
        pub fn simd_min(self, other: Self) -> Self {
            Self(core::array::from_fn(|p| I32x4(i32x4_min(self.0[p].0, other.0[p].0))))
        }

        /// Lane-wise maximum (`i32x4_max`).
        #[inline(always)]
        pub fn simd_max(self, other: Self) -> Self {
            Self(core::array::from_fn(|p| I32x4(i32x4_max(self.0[p].0, other.0[p].0))))
        }

        /// Lane-wise `i32 → f32` (`f32x4_convert_i32x4` per quad).
        #[inline(always)]
        pub fn cast_f32(self) -> F32x16 {
            F32x16(core::array::from_fn(|p| f32x4_convert_i32x4(self.0[p].0)))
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
        pub fn narrow_saturating_i16(self, hi: Self) -> crate::simd::I16x32 {
            let q = [self.0[0].0, self.0[1].0, self.0[2].0, self.0[3].0, hi.0[0].0, hi.0[1].0, hi.0[2].0, hi.0[3].0];
            let mut out = [0i16; 32];
            for k in 0..4 {
                let v = i16x8_narrow_i32x4(q[2 * k], q[2 * k + 1]);
                // SAFETY: the store writes 16 bytes at `out[8k..8k + 8]`, in bounds for k < 4;
                // `v128_store` has no alignment requirement.
                unsafe { v128_store(out.as_mut_ptr().add(8 * k) as *mut v128, v) };
            }
            crate::simd::I16x32::from_array(out)
        }

        /// Lane-wise absolute value (`i32x4_abs`; `i32::MIN` wraps to itself,
        /// the release-mode behaviour of the scalar backend).
        #[inline(always)]
        pub fn abs(self) -> Self {
            Self(core::array::from_fn(|p| I32x4(i32x4_abs(self.0[p].0))))
        }

        /// Sign-extend the first 16 `i16` of `s` (`i32x4_extend_low/high_i16x8`
        /// over two `i16x8` quads). Panics if `s.len() < 16`.
        #[inline(always)]
        pub fn from_i16_slice(s: &[i16]) -> Self {
            assert!(s.len() >= 16);
            let lo = i16x8(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
            let hi = i16x8(s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]);
            Self([
                I32x4(i32x4_extend_low_i16x8(lo)),
                I32x4(i32x4_extend_high_i16x8(lo)),
                I32x4(i32x4_extend_low_i16x8(hi)),
                I32x4(i32x4_extend_high_i16x8(hi)),
            ])
        }

        /// Truncate each lane to `i16` (low 16 bits, like `as i16` — NOT the
        /// saturating `i16x8_narrow_i32x4`, which would change values).
        #[inline(always)]
        pub fn to_i16_array(self) -> [i16; 16] {
            let a = self.to_array();
            core::array::from_fn(|i| a[i] as i16)
        }

        /// Bit `i` set iff lane `i >= 0` (`i32x4_ge` vs zero + `i32x4_bitmask`), LSB-first.
        #[inline(always)]
        pub fn cmpge_zero_mask(self) -> u16 {
            let z = i32x4_splat(0);
            let mut m = 0u16;
            for p in 0..4 {
                m |= (i32x4_bitmask(i32x4_ge(self.0[p].0, z)) as u16) << (4 * p);
            }
            m
        }

        /// Lane-wise **signed** greater-than as a packed 16-bit bitmask
        /// (`i32x4_gt` + `i32x4_bitmask`). Bit `i` set iff
        /// `self.lane(i) > other.lane(i)`, LSB-first; exact at `i32::MIN` /
        /// `i32::MAX`; signed, never bit-pattern. Agrees bit-for-bit with the
        /// scalar correctness anchor.
        #[inline(always)]
        pub fn gt_bitmask(self, other: Self) -> u16 {
            let mut m = 0u16;
            for p in 0..4 {
                m |= (i32x4_bitmask(i32x4_gt(self.0[p].0, other.0[p].0)) as u16) << (4 * p);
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
        /// Each quad turns its 4 mask bits into all-ones lanes and selects with
        /// `v128_bitselect`.
        #[inline(always)]
        pub fn mask_blend(mask: u16, a: Self, b: Self) -> Self {
            let bit = i32x4(1, 2, 4, 8);
            Self(core::array::from_fn(|p| {
                let nib = i32x4_splat(((mask >> (4 * p)) & 0xF) as i32);
                I32x4(v128_bitselect(b.0[p].0, a.0[p].0, i32x4_eq(v128_and(nib, bit), bit)))
            }))
        }
    }

    impl Add for I32x16 {
        type Output = Self;
        #[inline(always)]
        fn add(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| I32x4(i32x4_add(self.0[p].0, r.0[p].0))))
        }
    }
    impl Sub for I32x16 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| I32x4(i32x4_sub(self.0[p].0, r.0[p].0))))
        }
    }
    impl AddAssign for I32x16 {
        #[inline(always)]
        fn add_assign(&mut self, r: Self) {
            *self = *self + r;
        }
    }
    impl SubAssign for I32x16 {
        #[inline(always)]
        fn sub_assign(&mut self, r: Self) {
            *self = *self - r;
        }
    }
    impl Mul for I32x16 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| I32x4(i32x4_mul(self.0[p].0, r.0[p].0))))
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
            Self(core::array::from_fn(|p| I32x4(i32x4_neg(self.0[p].0))))
        }
    }
    impl core::ops::BitAnd for I32x16 {
        type Output = Self;
        #[inline(always)]
        fn bitand(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| I32x4(v128_and(self.0[p].0, r.0[p].0))))
        }
    }
    impl core::ops::BitOr for I32x16 {
        type Output = Self;
        #[inline(always)]
        fn bitor(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| I32x4(v128_or(self.0[p].0, r.0[p].0))))
        }
    }
    impl BitXor for I32x16 {
        type Output = Self;
        #[inline(always)]
        fn bitxor(self, r: Self) -> Self {
            Self(core::array::from_fn(|p| I32x4(v128_xor(self.0[p].0, r.0[p].0))))
        }
    }
    impl core::ops::BitAndAssign for I32x16 {
        #[inline(always)]
        fn bitand_assign(&mut self, r: Self) {
            *self = *self & r;
        }
    }
    impl core::ops::BitOrAssign for I32x16 {
        #[inline(always)]
        fn bitor_assign(&mut self, r: Self) {
            *self = *self | r;
        }
    }
    impl core::ops::BitXorAssign for I32x16 {
        #[inline(always)]
        fn bitxor_assign(&mut self, r: Self) {
            *self = *self ^ r;
        }
    }
    impl core::ops::Not for I32x16 {
        type Output = Self;
        #[inline(always)]
        fn not(self) -> Self {
            Self(core::array::from_fn(|p| I32x4(v128_not(self.0[p].0))))
        }
    }
    impl PartialEq for I32x16 {
        #[inline(always)]
        fn eq(&self, other: &Self) -> bool {
            (0..4).all(|p| i32x4_all_true(i32x4_eq(self.0[p].0, other.0[p].0)))
        }
    }
    impl fmt::Debug for I32x16 {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "I32x16({:?})", self.to_array())
        }
    }

    // GEN-TERNLOG-BEGIN (tools/gen_ternlog_bodies.py — regenerate, do not hand-edit)
    /// GENERATED by `tools/gen_ternlog_bodies.py` — a 2-input Boolean function
    /// by its 4-bit table (bit `k` = value at index `(a << 1) | b`), at most
    /// two operations. `#[inline]` (not `always`): the 256-table test would
    /// otherwise carry every arm's temporaries in one debug frame.
    #[inline]
    fn ternlog_two_input_v128(t: u8, a: v128, b: v128) -> v128 {
        match t & 0xF {
            0x0 => u32x4_splat(0),
            0x1 => v128_not(v128_or(a, b)),
            0x2 => v128_and(v128_not(a), b),
            0x3 => v128_not(a),
            0x4 => v128_andnot(a, b),
            0x5 => v128_not(b),
            0x6 => v128_xor(a, b),
            0x7 => v128_not(v128_and(a, b)),
            0x8 => v128_and(a, b),
            0x9 => v128_not(v128_xor(a, b)),
            0xa => b,
            0xb => v128_or(v128_not(a), b),
            0xc => a,
            0xd => v128_or(a, v128_not(b)),
            0xe => v128_or(a, b),
            _ => u32x4_splat(!0),
        }
    }
    // GEN-TERNLOG-END
}
