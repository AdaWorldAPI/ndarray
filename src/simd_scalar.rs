//! Pure-Rust scalar fallback backend for `crate::simd::*`.
//!
//! Selected by `src/simd.rs` dispatch on non-x86_64 / non-aarch64
//! targets (wasm32, riscv, thumbv6m, etc.) when `feature =
//! "nightly-simd"` is OFF. Mirrors the API of `simd_avx512`,
//! `simd_avx2`, and `simd_neon::aarch64_simd` so consumer code reading
//! `use crate::simd::F32x16` compiles and runs uniformly across all
//! supported targets.
//!
//! Storage is plain `[$elem; $lanes]` arrays aligned to 64 bytes; the
//! arithmetic is loop-unrolled scalar Rust. No SIMD intrinsics — the
//! point is a correct fallback, not performance.
//!
//! The file was extracted from `simd.rs` in Phase 4 of the integration
//! plan in `.claude/knowledge/simd-dispatch-architecture.md` (split out
//! 1271 inline lines so the dispatcher reads as a re-export catalog
//! rather than 1.6k LoC of macro expansions).

use core::fmt;
use core::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign, Mul, MulAssign,
    Neg, Not, Shl, Shr, Sub, SubAssign,
};

// ── Macros for scalar fallback boilerplate ────────────────────────

macro_rules! impl_float_type {
    ($name:ident, $elem:ty, $lanes:expr, $mask:ident, $mask_prim:ty) => {
        #[derive(Copy, Clone)]
        #[repr(align(64))]
        pub struct $name(pub [$elem; $lanes]);

        impl Default for $name {
            #[inline(always)]
            fn default() -> Self {
                Self([0.0; $lanes])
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
                let mut arr = [0.0 as $elem; $lanes];
                arr.copy_from_slice(&s[..$lanes]);
                Self(arr)
            }

            #[inline(always)]
            pub fn from_array(arr: [$elem; $lanes]) -> Self {
                Self(arr)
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
                self.0.iter().sum()
            }

            #[inline(always)]
            pub fn reduce_min(self) -> $elem {
                self.0.iter().copied().fold(<$elem>::INFINITY, <$elem>::min)
            }

            #[inline(always)]
            pub fn reduce_max(self) -> $elem {
                self.0
                    .iter()
                    .copied()
                    .fold(<$elem>::NEG_INFINITY, <$elem>::max)
            }

            #[inline(always)]
            pub fn simd_min(self, other: Self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i].min(other.0[i]);
                }
                Self(out)
            }

            #[inline(always)]
            pub fn simd_max(self, other: Self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i].max(other.0[i]);
                }
                Self(out)
            }

            #[inline(always)]
            pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
                self.simd_max(lo).simd_min(hi)
            }

            #[inline(always)]
            pub fn mul_add(self, b: Self, c: Self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = crate::simd_fma::ExactFma::exact_fma(self.0[i], b.0[i], c.0[i]);
                }
                Self(out)
            }

            #[inline(always)]
            pub fn sqrt(self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i].sqrt();
                }
                Self(out)
            }

            #[inline(always)]
            pub fn round(self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    // Ties to even, like the SIMD backends; `round` breaks
                    // ties away from zero.
                    out[i] = self.0[i].round_ties_even();
                }
                Self(out)
            }

            #[inline(always)]
            pub fn floor(self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i].floor();
                }
                Self(out)
            }

            #[inline(always)]
            pub fn abs(self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i].abs();
                }
                Self(out)
            }

            #[doc = concat!("Lane mask: bit `i` set iff lane `i` is NaN.\n\n```\nuse ndarray::simd::", stringify!($name), ";\nlet mut a = [1.0; ", stringify!($lanes), "];\na[1] = f64::NAN as _;\nlet m = ", stringify!($name), "::from_array(a).is_nan();\nassert_eq!(m.to_bitmask(), 0b10);\n```")]
            #[inline(always)]
            pub fn is_nan(self) -> $mask {
                let mut bits: $mask_prim = 0;
                for i in 0..$lanes {
                    if self.0[i].is_nan() {
                        bits |= 1 << i;
                    }
                }
                $mask(bits)
            }

            #[doc = concat!("Lane mask: bit `i` set iff lane `i` is neither NaN nor infinite.\n\n```\nuse ndarray::simd::", stringify!($name), ";\nlet mut a = [1.0; ", stringify!($lanes), "];\na[0] = f64::INFINITY as _;\nlet m = ", stringify!($name), "::from_array(a).is_finite();\nassert_eq!(m.to_bitmask() & 1, 0);\nassert_eq!((m.to_bitmask() >> 1) & 1, 1);\n```")]
            #[inline(always)]
            pub fn is_finite(self) -> $mask {
                let mut bits: $mask_prim = 0;
                for i in 0..$lanes {
                    if self.0[i].is_finite() {
                        bits |= 1 << i;
                    }
                }
                $mask(bits)
            }

            #[doc = concat!("Lane mask: bit `i` set iff lane `i` is +Inf or -Inf.\n\n```\nuse ndarray::simd::", stringify!($name), ";\nlet mut a = [1.0; ", stringify!($lanes), "];\na[0] = f64::NEG_INFINITY as _;\nlet m = ", stringify!($name), "::from_array(a).is_infinite();\nassert_eq!(m.to_bitmask(), 0b1);\n```")]
            #[inline(always)]
            pub fn is_infinite(self) -> $mask {
                let mut bits: $mask_prim = 0;
                for i in 0..$lanes {
                    if self.0[i].is_infinite() {
                        bits |= 1 << i;
                    }
                }
                $mask(bits)
            }

            #[doc = concat!("Magnitude of `self`, sign bit of `sign` (bit-exact, also for NaN and zeros).\n\n```\nuse ndarray::simd::", stringify!($name), ";\nlet r = ", stringify!($name), "::splat(3.0).copysign(", stringify!($name), "::splat(-0.0));\nassert_eq!(r.to_array(), [-3.0; ", stringify!($lanes), "]);\n```")]
            #[inline(always)]
            pub fn copysign(self, sign: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i].copysign(sign.0[i])))
            }

            #[doc = concat!("Exactly `1.0 / self` per lane (IEEE division).\n\n```\nuse ndarray::simd::", stringify!($name), ";\nlet r = ", stringify!($name), "::splat(4.0).recip();\nassert_eq!(r.to_array(), [0.25; ", stringify!($lanes), "]);\n```")]
            #[inline(always)]
            pub fn recip(self) -> Self {
                Self(core::array::from_fn(|i| 1.0 / self.0[i]))
            }


            #[inline(always)]
            pub fn simd_lt(self, other: Self) -> $mask {
                let mut bits: $mask_prim = 0;
                for i in 0..$lanes {
                    if self.0[i] < other.0[i] {
                        bits |= 1 << i;
                    }
                }
                $mask(bits)
            }

            #[inline(always)]
            pub fn simd_le(self, other: Self) -> $mask {
                let mut bits: $mask_prim = 0;
                for i in 0..$lanes {
                    if self.0[i] <= other.0[i] {
                        bits |= 1 << i;
                    }
                }
                $mask(bits)
            }

            #[inline(always)]
            pub fn simd_gt(self, other: Self) -> $mask {
                other.simd_lt(self)
            }

            #[inline(always)]
            pub fn simd_ge(self, other: Self) -> $mask {
                other.simd_le(self)
            }

            #[inline(always)]
            pub fn simd_eq(self, other: Self) -> $mask {
                let mut bits: $mask_prim = 0;
                for i in 0..$lanes {
                    if self.0[i] == other.0[i] {
                        bits |= 1 << i;
                    }
                }
                $mask(bits)
            }

            #[inline(always)]
            pub fn simd_ne(self, other: Self) -> $mask {
                let mut bits: $mask_prim = 0;
                for i in 0..$lanes {
                    if self.0[i] != other.0[i] {
                        bits |= 1 << i;
                    }
                }
                $mask(bits)
            }
        }

        impl Add for $name {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i] + rhs.0[i];
                }
                Self(out)
            }
        }
        impl Sub for $name {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i] - rhs.0[i];
                }
                Self(out)
            }
        }
        impl Mul for $name {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i] * rhs.0[i];
                }
                Self(out)
            }
        }
        impl Div for $name {
            type Output = Self;
            #[inline(always)]
            fn div(self, rhs: Self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i] / rhs.0[i];
                }
                Self(out)
            }
        }
        impl AddAssign for $name {
            #[inline(always)]
            fn add_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] += rhs.0[i];
                }
            }
        }
        impl SubAssign for $name {
            #[inline(always)]
            fn sub_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] -= rhs.0[i];
                }
            }
        }
        impl MulAssign for $name {
            #[inline(always)]
            fn mul_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] *= rhs.0[i];
                }
            }
        }
        impl DivAssign for $name {
            #[inline(always)]
            fn div_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] /= rhs.0[i];
                }
            }
        }
        impl Neg for $name {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = -self.0[i];
                }
                Self(out)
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

        // Mask type
        #[derive(Copy, Clone, Debug)]
        pub struct $mask(pub $mask_prim);

        impl $mask {
            #[inline(always)]
            pub fn select(self, true_val: $name, false_val: $name) -> $name {
                let mut out = [0.0 as $elem; $lanes];
                for i in 0..$lanes {
                    out[i] = if (self.0 >> i) & 1 == 1 {
                        true_val.0[i]
                    } else {
                        false_val.0[i]
                    };
                }
                $name(out)
            }
        }
    };
}

macro_rules! impl_int_type {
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
                let mut arr = [$zero; $lanes];
                arr.copy_from_slice(&s[..$lanes]);
                Self(arr)
            }

            #[inline(always)]
            pub fn from_array(arr: [$elem; $lanes]) -> Self {
                Self(arr)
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
            fn add(self, rhs: Self) -> Self {
                let mut out = [$zero; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i].wrapping_add(rhs.0[i]);
                }
                Self(out)
            }
        }
        impl Sub for $name {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                let mut out = [$zero; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i].wrapping_sub(rhs.0[i]);
                }
                Self(out)
            }
        }
        impl AddAssign for $name {
            #[inline(always)]
            fn add_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] = self.0[i].wrapping_add(rhs.0[i]);
                }
            }
        }
        impl SubAssign for $name {
            #[inline(always)]
            fn sub_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] = self.0[i].wrapping_sub(rhs.0[i]);
                }
            }
        }
        impl BitAnd for $name {
            type Output = Self;
            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self {
                let mut out = [$zero; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i] & rhs.0[i];
                }
                Self(out)
            }
        }
        impl BitOr for $name {
            type Output = Self;
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self {
                let mut out = [$zero; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i] | rhs.0[i];
                }
                Self(out)
            }
        }
        impl BitXor for $name {
            type Output = Self;
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self {
                let mut out = [$zero; $lanes];
                for i in 0..$lanes {
                    out[i] = self.0[i] ^ rhs.0[i];
                }
                Self(out)
            }
        }
        impl BitAndAssign for $name {
            #[inline(always)]
            fn bitand_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] &= rhs.0[i];
                }
            }
        }
        impl BitOrAssign for $name {
            #[inline(always)]
            fn bitor_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] |= rhs.0[i];
                }
            }
        }
        impl BitXorAssign for $name {
            #[inline(always)]
            fn bitxor_assign(&mut self, rhs: Self) {
                for i in 0..$lanes {
                    self.0[i] ^= rhs.0[i];
                }
            }
        }
        impl Not for $name {
            type Output = Self;
            #[inline(always)]
            fn not(self) -> Self {
                let mut out = [$zero; $lanes];
                for i in 0..$lanes {
                    out[i] = !self.0[i];
                }
                Self(out)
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

// ── Instantiate all 11 types ─────────────────────────────────────

// 512-bit float types
impl_float_type!(F32x16, f32, 16, F32Mask16, u16);
impl_float_type!(F64x8, f64, 8, F64Mask8, u8);

// 256-bit AVX2 float types
// The macro `impl_float_type!` already emits `pub struct $mask(pub $mask_prim);`,
// so calling it with `F32Mask8` / `F64Mask4` defines those mask structs
// (named `F32Mask8Scalar` / `F64Mask4Scalar` until the 256-bit masks were
// exported on every arm, plan simd-fruits-integration-v1 F1). The previous explicit re-declaration was a duplicate that
// tripped E0428 + 6× E0119 on i686-unknown-linux-gnu (where this scalar
// module compiles — `#[cfg(not(target_arch = "x86_64"))]`).
impl_float_type!(F32x8, f32, 8, F32Mask8, u8);
impl_float_type!(F64x4, f64, 4, F64Mask4, u8);

// Shared mask API (from_bitmask / any / all / none / & | ^ !) on every mask.
impl_bitmask_mask_api!(F32Mask16, u16, 16, F32x16);
impl_bitmask_mask_api!(F64Mask8, u8, 8, F64x8);
impl_bitmask_mask_api!(F32Mask8, u8, 8, F32x8);
impl_bitmask_mask_api!(F64Mask4, u8, 4, F64x4);

impl F32Mask8 {
    /// Lane `i` of the comparison is bit `i` of the result.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert_eq!(F32x8::splat(1.0).simd_lt(F32x8::splat(2.0)).to_bitmask(), 0xFF);
    /// ```
    #[inline(always)]
    pub fn to_bitmask(self) -> u8 {
        self.0
    }
}

impl F64Mask4 {
    /// Lane `i` of the comparison is bit `i` of the result.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::splat(1.0).simd_lt(F64x4::splat(2.0)).to_bitmask(), 0xF);
    /// ```
    #[inline(always)]
    pub fn to_bitmask(self) -> u8 {
        self.0
    }
}

// 512-bit integer types
impl_int_type!(U8x64, u8, 64, 0u8);
impl_int_type!(I32x16, i32, 16, 0i32);
impl_int_type!(I64x8, i64, 8, 0i64);
impl_int_type!(U16x32, u16, 32, 0u16);
impl_int_type!(U32x16, u32, 16, 0u32);
impl_int_type!(U64x8, u64, 8, 0u64);

impl U32x16 {
    /// Full 64-bit product of the even `u32` lanes: lane `k` (0..8) is
    /// `self[2k] * rhs[2k]` widened to `u64`. Odd lanes are ignored. Exact.
    /// Mirrors `pmuludq` (`_mm*_mul_epu32`).
    ///
    /// ```
    /// use ndarray::simd::U32x16;
    /// let a = U32x16::splat(u32::MAX);
    /// let w = a.mul_widen_even(a).to_array();
    /// assert_eq!(w, [u64::from(u32::MAX) * u64::from(u32::MAX); 8]);
    /// ```
    #[inline(always)]
    pub fn mul_widen_even(self, rhs: Self) -> U64x8 {
        U64x8(core::array::from_fn(|k| u64::from(self.0[2 * k]) * u64::from(rhs.0[2 * k])))
    }
}

impl U16x32 {
    /// High 16 bits of the unsigned 32-bit product, per lane:
    /// `((a * b) >> 16) as u16`. Mirrors `pmulhuw` (`_mm*_mulhi_epu16`).
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let r = U16x32::splat(0x8000).mul_high(U16x32::splat(4)).to_array();
    /// assert_eq!(r, [2u16; 32]);
    /// ```
    #[inline(always)]
    pub fn mul_high(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| ((u32::from(self.0[i]) * u32::from(rhs.0[i])) >> 16) as u16))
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
    pub fn sum8_u8_add_masked(self, a: U8x64, keep: u64) -> Self {
        let (a, mut o) = (a.to_array(), self.to_array());
        for (j, lane) in o.iter_mut().enumerate() {
            for (i, &x) in a.iter().enumerate().skip(8 * j).take(8) {
                if keep >> i & 1 == 1 {
                    *lane = lane.wrapping_add(u64::from(x));
                }
            }
        }
        Self::from_array(o)
    }
}

/// u64 ARX rotate — the BLAKE2b / argon2 lane.
///
/// Scalar per-lane loops, and **measured not to vectorize**: the codegen
/// oracle tried three spellings (`u64::rotate_right`, an explicit shift-or
/// with a runtime amount, and the same with BLAKE2b's constants 32/24/16/63)
/// and every one came back 0 packed, one `rorq` per lane. LLVM declines the
/// 64-bit *operation*, not the rotate *idiom* — it folded two of the probes
/// into byte-identical code.
///
/// So unlike every other lane-wise op in this crate, the scalar spec is NOT
/// the implementation here. The native `VPROLVQ`/`VPRORVQ` override lives on
/// `simd_avx512`'s `U64x8`, which is a real `__m512i`; these arms are the
/// correct-but-unvectorized fallback, and that is a known cost rather than an
/// oversight. See `.claude/knowledge/crypto-lane-status.md`.
impl U64x8 {
    /// Lane-wise left-rotate by `n` bits. `n` is taken mod 64.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        let n = n % 64;
        if n == 0 {
            return self;
        }
        let a = self.to_array();
        let mut o = [0u64; 8];
        for i in 0..8 {
            o[i] = a[i].rotate_left(n);
        }
        Self::from_array(o)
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
        let a = self.to_array();
        let mut o = [0u64; 8];
        for i in 0..8 {
            o[i] = a[i].rotate_right(n);
        }
        Self::from_array(o)
    }

    /// Lane-wise `lo32(self) × lo32(rhs)` as an exact `u64` — the widening
    /// 32×32→64 multiply. The high 32 bits of every input lane are ignored;
    /// the product cannot overflow, since `(2³²−1)² < 2⁶⁴`. argon2's BlaMka
    /// multiply. This loop is the reference the native arms are tested
    /// against.
    #[inline(always)]
    pub fn mul_lo32(self, rhs: Self) -> Self {
        let (a, b) = (self.to_array(), rhs.to_array());
        let mut o = [0u64; 8];
        for i in 0..8 {
            o[i] = (a[i] as u32 as u64) * (b[i] as u32 as u64);
        }
        Self::from_array(o)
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
    /// The index map itself; the reference the native arms are tested against.
    #[inline(always)]
    pub fn transpose8(rows: [Self; 8]) -> [Self; 8] {
        let a = rows.map(|v| v.to_array());
        core::array::from_fn(|i| Self::from_array(core::array::from_fn(|j| a[j][i])))
    }
}

// I8/I16 SIMD types (scalar fallback)
impl_int_type!(I8x64, i8, 64, 0i8);
impl_int_type!(I8x32, i8, 32, 0i8);
impl_int_type!(I16x32, i16, 32, 0i16);

impl I16x32 {
    /// High 16 bits of the signed 32-bit product, per lane:
    /// `((a * b) >> 16) as i16` (arithmetic shift). Mirrors `pmulhw`
    /// (`_mm*_mulhi_epi16`).
    ///
    /// ```
    /// use ndarray::simd::I16x32;
    /// let r = I16x32::splat(-32768).mul_high(I16x32::splat(2)).to_array();
    /// assert_eq!(r, [-1i16; 32]);
    /// ```
    #[inline(always)]
    pub fn mul_high(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| ((i32::from(self.0[i]) * i32::from(rhs.0[i])) >> 16) as i16))
    }
}
impl_int_type!(I16x16, i16, 16, 0i16);

// 256-bit int lanes — scalar polyfills filling the gap surfaced by the
// 2026-05-20 matrix audit. Mirror the additions in `src/simd_avx2.rs`
// (via the `avx2_int_type!` macro) so consumers on every backend reach
// the same type names through `crate::simd::*`.
impl_int_type!(U16x16, u16, 16, 0u16);
impl_int_type!(U32x8, u32, 8, 0u32);
impl_int_type!(U64x4, u64, 4, 0u64);
impl_int_type!(I32x8, i32, 8, 0i32);
impl_int_type!(I64x4, i64, 4, 0i64);

// ── U32x8 shuffle + rotate surface — scalar mirror of `simd_avx2.rs` ────────
//
// Same six methods, same semantics, same doc contract. The AVX2 arm's bodies
// are ALSO plain index loops (see the long comment there and
// `.claude/knowledge/blake3-on-ndarray-simd.md`), so this is not a "fallback"
// that behaves differently — the two arms are the same source shape, and the
// parity tests in `simd.rs` bind them to the real x86 intrinsics on the one
// backend where those exist.
//
// Semantics are x86's, INCLUDING the per-128-bit-lane split, on every
// backend. That is not an x86 leak: BLAKE3's transpose network is defined in
// terms of it, so a backend that "helpfully" used whole-vector interleave
// would compute a different permutation and produce wrong hashes.
impl U32x8 {
    /// Lane-wise `u32::rotate_left(n)`. See the AVX2 arm for the
    /// `rotr(n) == rotate_left(32 - n)` note.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        let mut out = [0u32; 8];
        for i in 0..8 {
            out[i] = self.0[i].rotate_left(n);
        }
        Self(out)
    }

    /// `_mm256_unpacklo_epi32`: `[a0,b0,a1,b1, a4,b4,a5,b5]`.
    #[inline(always)]
    pub fn interleave_lo_u32(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[0], b[0], a[1], b[1], a[4], b[4], a[5], b[5]])
    }

    /// `_mm256_unpackhi_epi32`: `[a2,b2,a3,b3, a6,b6,a7,b7]`.
    #[inline(always)]
    pub fn interleave_hi_u32(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[2], b[2], a[3], b[3], a[6], b[6], a[7], b[7]])
    }

    /// `_mm256_unpacklo_epi64`: `[a0,a1,b0,b1, a4,a5,b4,b5]`.
    #[inline(always)]
    pub fn interleave_lo_u64(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[0], a[1], b[0], b[1], a[4], a[5], b[4], b[5]])
    }

    /// `_mm256_unpackhi_epi64`: `[a2,a3,b2,b3, a6,a7,b6,b7]`.
    #[inline(always)]
    pub fn interleave_hi_u64(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[2], a[3], b[2], b[3], a[6], a[7], b[6], b[7]])
    }

    /// `_mm256_permute2x128_si256(a, b, 0x20)`: `[a0..a3, b0..b3]`.
    #[inline(always)]
    pub fn concat_lo_halves(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]])
    }

    /// `_mm256_permute2x128_si256(a, b, 0x31)`: `[a4..a7, b4..b7]`.
    #[inline(always)]
    pub fn concat_hi_halves(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Self([a[4], a[5], a[6], a[7], b[4], b[5], b[6], b[7]])
    }
}

// I8x64 / I8x32 / I16x32 / I16x16 — AVX-512BW-style methods (scalar shape)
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
impl I8x32 {
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0i8; 32])
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        let mut o = [0i8; 32];
        for i in 0..32 {
            o[i] = self.0[i].wrapping_add(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        let mut o = [0i8; 32];
        for i in 0..32 {
            o[i] = self.0[i].wrapping_sub(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        let mut o = [0i8; 32];
        for i in 0..32 {
            o[i] = self.0[i].min(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        let mut o = [0i8; 32];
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
// The wasm simd128 arm takes these types from this file and realizes their narrows and
// widens in `simd_wasm.rs`.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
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
        Self(core::array::from_fn(|i| i16::from(v.0[i])))
    }

    /// Bytes 32..64 of `v`, sign-extended to `i16`: lane `i` is `v[32 + i] as i16`. See
    /// [`Self::from_i8x64_lo`].
    #[inline(always)]
    pub fn from_i8x64_hi(v: I8x64) -> Self {
        Self(core::array::from_fn(|i| i16::from(v.0[32 + i])))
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
        I8x64(core::array::from_fn(|i| {
            let v = if i < 32 { self.0[i] } else { hi.0[i - 32] };
            v.clamp(-128, 127) as i8
        }))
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
        U8x64(core::array::from_fn(|i| {
            let v = if i < 32 { self.0[i] } else { hi.0[i - 32] };
            v.clamp(0, 255) as u8
        }))
    }
}

impl I16x32 {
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
impl I16x16 {
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0i16; 16])
    }
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        let mut o = [0i16; 16];
        for i in 0..16 {
            o[i] = self.0[i].wrapping_add(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        let mut o = [0i16; 16];
        for i in 0..16 {
            o[i] = self.0[i].wrapping_sub(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        let mut o = [0i16; 16];
        for i in 0..16 {
            o[i] = self.0[i].min(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        let mut o = [0i16; 16];
        for i in 0..16 {
            o[i] = self.0[i].max(other.0[i]);
        }
        Self(o)
    }
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u16 {
        let mut m: u16 = 0;
        for i in 0..16 {
            if self.0[i] > other.0[i] {
                m |= 1u16 << i;
            }
        }
        m
    }
}

// Extra methods for U16x32 (widen/narrow, shift, multiply)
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

    /// Per-lane unsigned minimum.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16));
    /// assert_eq!(a.simd_min(U16x32::splat(10)).to_array()[20], 10);
    /// ```
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].min(other.0[i])))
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
        Self(core::array::from_fn(|i| self.0[i].max(other.0[i])))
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
        Self(core::array::from_fn(|i| self.0[i].saturating_add(other.0[i])))
    }

    /// Per-lane subtraction clamped at 0.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// assert_eq!(U16x32::splat(3).saturating_sub(U16x32::splat(5)).to_array(), [0u16; 32]);
    /// ```
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].saturating_sub(other.0[i])))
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
        (0..32).fold(0u32, |m, i| m | (((self.0[i] == other.0[i]) as u32) << i))
    }

    /// Per-lane unsigned `self > other` as a bitmask, lane `i` in bit `i`.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16));
    /// assert_eq!(a.cmpgt_mask(U16x32::splat(29)), (1 << 30) | (1 << 31));
    /// ```
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u32 {
        (0..32).fold(0u32, |m, i| m | (((self.0[i] > other.0[i]) as u32) << i))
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
        self.0.iter().copied().fold(u16::MAX, u16::min)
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
        self.0.iter().copied().fold(0, u16::max)
    }

    /// Lanes 0..16 converted to `f32`. Every `u16` is exact in `f32`.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16 * 1000));
    /// assert_eq!(a.to_f32x16_lo().to_array()[15], 15_000.0);
    /// ```
    // Returns the facade's `F32x16`, not this file's: on aarch64 and wasm this
    // `U16x32` is the facade type but `F32x16` is the native NEON/wasm one.
    #[inline(always)]
    pub fn to_f32x16_lo(self) -> crate::simd::F32x16 {
        crate::simd::F32x16::from_array(core::array::from_fn(|i| self.0[i] as f32))
    }

    /// Lanes 16..32 converted to `f32`. Every `u16` is exact in `f32`.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let a = U16x32::from_array(core::array::from_fn(|i| i as u16 * 1000));
    /// assert_eq!(a.to_f32x16_hi().to_array()[0], 16_000.0);
    /// ```
    #[inline(always)]
    pub fn to_f32x16_hi(self) -> crate::simd::F32x16 {
        crate::simd::F32x16::from_array(core::array::from_fn(|i| self.0[16 + i] as f32))
    }
}

// Extra methods for I32x16 that float types have via the macro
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
        let (a, b) = (a.to_array(), b.to_array());
        let mut acc = self.to_array();
        for (j, lane) in acc.iter_mut().enumerate() {
            let sum: i32 = (4 * j..4 * j + 4)
                .map(|i| i32::from(a[i]) * i32::from(b[i]))
                .sum();
            *lane = lane.wrapping_add(sum);
        }
        Self::from_array(acc)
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
        let a = a.to_array();
        self.dot4_u8_i8_add(U8x64::from_array(core::array::from_fn(|i| if keep >> i & 1 == 1 { a[i] } else { 0 })), b)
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
        I16x32(core::array::from_fn(|i| {
            let v = if i < 16 { self.0[i] } else { hi.0[i - 16] };
            v.clamp(i16::MIN as i32, i16::MAX as i32) as i16
        }))
    }

    #[inline(always)]
    pub fn reduce_min(self) -> i32 {
        *self.0.iter().min().unwrap_or(&0)
    }
    #[inline(always)]
    pub fn reduce_max(self) -> i32 {
        *self.0.iter().max().unwrap_or(&0)
    }
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        let mut out = [0i32; 16];
        for i in 0..16 {
            out[i] = self.0[i].min(other.0[i]);
        }
        Self(out)
    }
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        let mut out = [0i32; 16];
        for i in 0..16 {
            out[i] = self.0[i].max(other.0[i]);
        }
        Self(out)
    }
    #[inline(always)]
    pub fn cast_f32(self) -> F32x16 {
        let mut out = [0.0f32; 16];
        for i in 0..16 {
            out[i] = self.0[i] as f32;
        }
        F32x16(out)
    }
    #[inline(always)]
    pub fn abs(self) -> Self {
        let mut out = [0i32; 16];
        for i in 0..16 {
            out[i] = self.0[i].abs();
        }
        Self(out)
    }
    #[inline(always)]
    pub fn from_i16_slice(s: &[i16]) -> Self {
        assert!(s.len() >= 16);
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = s[i] as i32;
        }
        Self(o)
    }
    #[inline(always)]
    pub fn to_i16_array(self) -> [i16; 16] {
        let mut o = [0i16; 16];
        for i in 0..16 {
            o[i] = self.0[i] as i16;
        }
        o
    }
    #[inline(always)]
    pub fn cmpge_zero_mask(self) -> u16 {
        let mut mask = 0u16;
        for i in 0..16 {
            if self.0[i] >= 0 {
                mask |= 1 << i;
            }
        }
        mask
    }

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
    /// This is the **scalar correctness anchor** for the primitive: the
    /// AVX-512 arm (`VPCMPGTD` → `__mmask16`) and the AVX2 / NEON / wasm
    /// index-loop arms are all required to agree with this body bit-for-bit.
    #[inline(always)]
    pub fn gt_bitmask(self, other: Self) -> u16 {
        let mut mask = 0u16;
        for i in 0..16 {
            if self.0[i] > other.0[i] {
                mask |= 1 << i;
            }
        }
        mask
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
    /// This is the scalar reference every other backend must match.
    #[inline(always)]
    pub fn mask_blend(mask: u16, a: Self, b: Self) -> Self {
        let mut o = [0i32; 16];
        for i in 0..16 {
            o[i] = if mask & (1 << i) != 0 { b.0[i] } else { a.0[i] };
        }
        Self(o)
    }
}

impl Mul for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let mut out = [0i32; 16];
        for i in 0..16 {
            out[i] = self.0[i].wrapping_mul(rhs.0[i]);
        }
        Self(out)
    }
}
impl MulAssign for I32x16 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl Neg for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let mut out = [0i32; 16];
        for i in 0..16 {
            out[i] = -self.0[i];
        }
        Self(out)
    }
}

// x86-shared API on the mask: `to_bitmask` exists on every x86 arm (and NEON);
// the x86-64-v2 arm takes this realization, so it needs it too. Only on
// `F32Mask16`; `F64Mask8` below carries it on every arm since the NaN/presence
// bijection (`not_nan_f64_to_mask`) reads it.
impl F32Mask16 {
    /// Lane `i` of the comparison is bit `i` of the result.
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// let mut a = [1.0f32; 16];
    /// a[0] = -1.0;
    /// a[15] = -1.0;
    /// let m = F32x16::from_array(a).simd_lt(F32x16::splat(0.0));
    /// assert_eq!(m.to_bitmask(), 0b1000_0000_0000_0001);
    /// ```
    #[inline(always)]
    pub fn to_bitmask(self) -> u16 {
        self.0
    }
}

impl F64Mask8 {
    /// Lane `i` of the comparison is bit `i` of the result.
    #[inline(always)]
    pub fn to_bitmask(self) -> u8 {
        self.0
    }
}

// Extra for F32x16: to_bits/from_bits/cast_i32
impl F32x16 {
    /// Gather 16 `f32` values from `base_ptr` at the signed element offsets in
    /// `indices` — the same signature and contract as the AVX-512 backend's
    /// `_mm512_i32gather_ps` form and the AVX2 polyfill. Offsets are signed:
    /// a negative index reads an element before `base_ptr`.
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
        Self(o)
    }

    #[inline(always)]
    pub fn to_bits(self) -> U32x16 {
        let mut out = [0u32; 16];
        for i in 0..16 {
            out[i] = self.0[i].to_bits();
        }
        U32x16(out)
    }
    #[inline(always)]
    pub fn from_bits(bits: U32x16) -> Self {
        let mut out = [0.0f32; 16];
        for i in 0..16 {
            out[i] = f32::from_bits(bits.0[i]);
        }
        Self(out)
    }
    #[inline(always)]
    pub fn cast_i32(self) -> I32x16 {
        let mut out = [0i32; 16];
        for i in 0..16 {
            out[i] = self.0[i] as i32;
        }
        I32x16(out)
    }
}

// Extra for F64x8: to_bits/from_bits
impl F64x8 {
    #[inline(always)]
    pub fn to_bits(self) -> U64x8 {
        let mut out = [0u64; 8];
        for i in 0..8 {
            out[i] = self.0[i].to_bits();
        }
        U64x8(out)
    }
    #[inline(always)]
    pub fn from_bits(bits: U64x8) -> Self {
        let mut out = [0.0f64; 8];
        for i in 0..8 {
            out[i] = f64::from_bits(bits.0[i]);
        }
        Self(out)
    }
}

// Extra for the 256-bit float types: to_bits/from_bits (same API as the x86 arms).
impl F32x8 {
    /// The raw IEEE-754 bits of each lane.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert_eq!(F32x8::splat(1.0).to_bits().to_array(), [0x3F80_0000; 8]);
    /// ```
    #[inline(always)]
    pub fn to_bits(self) -> U32x8 {
        U32x8(self.0.map(f32::to_bits))
    }
    /// Reinterprets raw IEEE-754 bits as lanes (inverse of `to_bits`).
    ///
    /// ```
    /// use ndarray::simd::{F32x8, U32x8};
    /// assert_eq!(F32x8::from_bits(U32x8::splat(0x4000_0000)).to_array(), [2.0; 8]);
    /// ```
    #[inline(always)]
    pub fn from_bits(bits: U32x8) -> Self {
        Self(bits.0.map(f32::from_bits))
    }
}

impl F64x4 {
    /// The raw IEEE-754 bits of each lane.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::splat(1.0).to_bits().to_array(), [0x3FF0_0000_0000_0000; 4]);
    /// ```
    #[inline(always)]
    pub fn to_bits(self) -> U64x4 {
        U64x4(self.0.map(f64::to_bits))
    }
    /// Reinterprets raw IEEE-754 bits as lanes (inverse of `to_bits`).
    ///
    /// ```
    /// use ndarray::simd::{F64x4, U64x4};
    /// assert_eq!(F64x4::from_bits(U64x4::splat(0x4000_0000_0000_0000)).to_array(), [2.0; 4]);
    /// ```
    #[inline(always)]
    pub fn from_bits(bits: U64x4) -> Self {
        Self(bits.0.map(f64::from_bits))
    }
}

// Extra for I64x8
impl I64x8 {
    #[inline(always)]
    pub fn reduce_min(self) -> i64 {
        *self.0.iter().min().unwrap_or(&0)
    }
    #[inline(always)]
    pub fn reduce_max(self) -> i64 {
        *self.0.iter().max().unwrap_or(&0)
    }
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        let mut out = [0i64; 8];
        for i in 0..8 {
            out[i] = self.0[i].min(other.0[i]);
        }
        Self(out)
    }
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        let mut out = [0i64; 8];
        for i in 0..8 {
            out[i] = self.0[i].max(other.0[i]);
        }
        Self(out)
    }
    #[inline(always)]
    pub fn abs(self) -> Self {
        let mut out = [0i64; 8];
        for i in 0..8 {
            out[i] = self.0[i].abs();
        }
        Self(out)
    }
}

impl Mul for I64x8 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let mut out = [0i64; 8];
        for i in 0..8 {
            out[i] = self.0[i].wrapping_mul(rhs.0[i]);
        }
        Self(out)
    }
}
impl MulAssign for I64x8 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl Neg for I64x8 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let mut out = [0i64; 8];
        for i in 0..8 {
            out[i] = -self.0[i];
        }
        Self(out)
    }
}

// Shift operators for U32x16
impl Shr<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        let mut out = [0u32; 16];
        for i in 0..16 {
            out[i] = self.0[i] >> rhs.0[i];
        }
        Self(out)
    }
}
impl Shl<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        let mut out = [0u32; 16];
        for i in 0..16 {
            out[i] = self.0[i] << rhs.0[i];
        }
        Self(out)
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
    /// `u32::rotate_left`). The completeness tier: a full, correct
    /// implementation held to the same bar as the SIMD tiers, and the bit-exact
    /// reference they are parity-checked against. Delegates to `u32::rotate_left`
    /// per lane (`rotate_left(0)` and `rotate_left(32)` both no-op, matching std).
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
    /// This is the **scalar correctness anchor** for the primitive: the
    /// AVX-512 arm (`VPCMPEQD` → `__mmask16`) and the AVX2 / NEON / wasm
    /// index-loop arms are all required to agree with this body bit-for-bit.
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

// Shift operators for U64x8
impl Shr<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        debug_assert!(rhs.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        let mut out = [0u64; 8];
        for i in 0..8 {
            out[i] = self.0[i] >> rhs.0[i];
        }
        Self(out)
    }
}
impl Shl<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        debug_assert!(rhs.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        let mut out = [0u64; 8];
        for i in 0..8 {
            out[i] = self.0[i] << rhs.0[i];
        }
        Self(out)
    }
}

// Mul for U8x64 (wrapping)
impl Mul for U8x64 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = self.0[i].wrapping_mul(rhs.0[i]);
        }
        Self(out)
    }
}
impl MulAssign for U8x64 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

// U8x64 extra methods — byte-level operations for palette codec, nibble, byte scan
impl U8x64 {
    /// Looks up every byte in a 256-entry `u16` table: lane `i` of the result
    /// is `table.entries()[self[i]]`.
    ///
    /// Returns the 32 values for bytes 0..32 and the 32 values for bytes
    /// 32..64, the same split as `U16x32::from_u8x64_lo` / `from_u8x64_hi`.
    ///
    /// ```
    /// use ndarray::simd::{LookupU16, U8x64};
    /// static T: LookupU16 = LookupU16::new([7; 256]);
    /// let (lo, hi) = U8x64::splat(3).lookup_u16(&T);
    /// assert_eq!((lo.to_array(), hi.to_array()), ([7; 32], [7; 32]));
    /// ```
    #[inline(always)]
    pub fn lookup_u16(self, table: &crate::simd_stride::LookupU16) -> (U16x32, U16x32) {
        let e = table.entries();
        let read = |at: usize| U16x32(core::array::from_fn(|i| e[usize::from(self.0[at + i])]));
        (read(0), read(32))
    }

    /// Looks up every byte in a 256-entry byte table: lane `i` of the result
    /// is `table.entries()[self[i]]`.
    ///
    /// ```
    /// use ndarray::simd::{LookupU8, U8x64};
    /// static T: LookupU8 = LookupU8::new([7; 256]);
    /// assert_eq!(U8x64::splat(3).lookup_u8(&T).to_array(), [7; 64]);
    /// ```
    #[inline(always)]
    pub fn lookup_u8(self, table: &crate::simd_stride::LookupU8) -> Self {
        let e = table.entries();
        Self(core::array::from_fn(|i| e[usize::from(self.0[i])]))
    }

    /// The low four bits of every byte, `x & 0x0F`.
    ///
    /// ```
    /// use ndarray::simd::U8x64;
    /// assert_eq!(U8x64::splat(0xA7).low_nibbles().to_array(), [0x07; 64]);
    /// ```
    #[inline(always)]
    pub fn low_nibbles(self) -> Self {
        Self(self.0.map(|x| x & 0x0F))
    }

    /// The high four bits of every byte, moved down: `x >> 4`.
    ///
    /// ```
    /// use ndarray::simd::U8x64;
    /// assert_eq!(U8x64::splat(0xA7).high_nibbles().to_array(), [0x0A; 64]);
    /// ```
    #[inline(always)]
    pub fn high_nibbles(self) -> Self {
        Self(self.0.map(|x| x >> 4))
    }

    #[inline(always)]
    pub fn reduce_min(self) -> u8 {
        *self.0.iter().min().unwrap_or(&0)
    }
    #[inline(always)]
    pub fn reduce_max(self) -> u8 {
        *self.0.iter().max().unwrap_or(&0)
    }
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = self.0[i].min(other.0[i]);
        }
        Self(out)
    }
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = self.0[i].max(other.0[i]);
        }
        Self(out)
    }
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u64 {
        let mut mask = 0u64;
        for i in 0..64 {
            if self.0[i] == other.0[i] {
                mask |= 1u64 << i;
            }
        }
        mask
    }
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
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = self.0[i].saturating_sub(other.0[i]);
        }
        Self(out)
    }
    // ── Tier 1: seismon rasterizer primitives (scalar fallbacks) ──
    #[inline(always)]
    pub fn pairwise_avg(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = ((self.0[i] as u16 + other.0[i] as u16 + 1) >> 1) as u8;
        }
        Self(out)
    }
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u64 {
        let mut m: u64 = 0;
        for i in 0..64 {
            if self.0[i] > other.0[i] {
                m |= 1 << i;
            }
        }
        m
    }
    #[inline(always)]
    pub fn mask_blend(mask: u64, a: Self, b: Self) -> Self {
        let mut out = [0u8; 64];
        for i in 0..64 {
            out[i] = if mask & (1 << i) != 0 { b.0[i] } else { a.0[i] };
        }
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
    // ── Tier 2: sprite blit + palette remap (scalar fallbacks) ──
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
        for i in 0..64 {
            out[i] = self.0[i].saturating_add(other.0[i]);
        }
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
    #[inline(always)]
    pub fn unpack_lo_epi8(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        for lane in 0..4 {
            let b = lane * 16;
            for i in 0..8 {
                out[b + i * 2] = self.0[b + i];
                out[b + i * 2 + 1] = other.0[b + i];
            }
        }
        Self(out)
    }
    #[inline(always)]
    pub fn unpack_hi_epi8(self, other: Self) -> Self {
        let mut out = [0u8; 64];
        for lane in 0..4 {
            let b = lane * 16;
            for i in 0..8 {
                out[b + i * 2] = self.0[b + 8 + i];
                out[b + i * 2 + 1] = other.0[b + 8 + i];
            }
        }
        Self(out)
    }
    /// Byte-wise shuffle: use `self` as a LUT, `idx` selects bytes within each 128-bit (16-byte) lane.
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

// Mul for U32x16
impl Mul for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let mut out = [0u32; 16];
        for i in 0..16 {
            out[i] = self.0[i].wrapping_mul(rhs.0[i]);
        }
        Self(out)
    }
}

// ============================================================================
// W1a SIMD primitives — scalar backend
// ============================================================================
//
// The scalar backend is the correctness anchor for all W1a primitives.
// All implementations here are pure safe Rust with no intrinsics.

// ── W1a-#1: I8x16 + lane_i8 + from_i4_packed_u64 (scalar) ──────────────────

/// 16-lane `i8` vector — scalar fallback for non-NEON, non-x86_64 targets.
///
/// On x86_64 this type comes from `simd_avx512.rs`; on aarch64 from
/// `simd_neon.rs`.  This scalar version covers wasm32, riscv, and any other
/// target that falls through to the scalar dispatch arm.
#[derive(Copy, Clone, PartialEq)]
#[repr(align(16))]
pub struct I8x16(pub [i8; 16]);

impl I8x16 {
    pub const LANES: usize = 16;

    /// Broadcast a single `i8` value to all 16 lanes.
    #[inline(always)]
    pub fn splat(v: i8) -> Self {
        Self([v; 16])
    }

    /// Load from a slice (at least 16 elements required).
    #[inline(always)]
    pub fn from_slice(s: &[i8]) -> Self {
        assert!(s.len() >= 16);
        let mut a = [0i8; 16];
        a.copy_from_slice(&s[..16]);
        Self(a)
    }

    /// Load from a fixed-size array.
    #[inline(always)]
    pub fn from_array(arr: [i8; 16]) -> Self {
        Self(arr)
    }

    /// Extract all 16 lanes as an array.
    #[inline(always)]
    pub fn to_array(self) -> [i8; 16] {
        self.0
    }

    /// Copy lanes into a slice (must have at least 16 elements).
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i8]) {
        assert!(s.len() >= 16);
        s[..16].copy_from_slice(&self.0);
    }

    /// Unpack 16 signed i4 nibbles from a `u64` into 16 sign-extended `i8` lanes.
    ///
    /// Nibble layout: `lane[i] = sign_extend_i4((packed >> (4*i)) & 0xf)`.
    /// Values `0x0..=0x7` → `0..=7`; values `0x8..=0xf` → `-8..=-1`.
    ///
    /// Edge cases:
    /// - `from_i4_packed_u64(0)` → all lanes `0`.
    /// - All nibbles `0xf` → all lanes `-1`.
    /// - Nibble `0x8` → lane value `-8` (minimum i4 value).
    ///
    /// # Example
    /// ```rust,ignore
    /// let z = I8x16::from_i4_packed_u64(0);
    /// assert!(z.to_array().iter().all(|&x| x == 0));
    /// let neg = I8x16::from_i4_packed_u64(u64::MAX);
    /// assert!(neg.to_array().iter().all(|&x| x == -1));
    /// ```
    #[inline(always)]
    pub fn from_i4_packed_u64(packed: u64) -> Self {
        let mut lanes = [0i8; 16];
        for i in 0..16 {
            let nibble = ((packed >> (4 * i)) & 0xf) as i8;
            lanes[i] = if nibble > 7 { nibble - 16 } else { nibble };
        }
        Self(lanes)
    }

    /// Extract lane `N` as an `i8`.  `N` must be in `0..16`.
    #[inline(always)]
    pub fn lane_i8<const N: usize>(self) -> i8 {
        self.0[N]
    }

    /// Lane-wise saturating absolute value.
    ///
    /// `saturating_abs(i8::MIN) == i8::MAX` (127).  Uses `i8::saturating_abs`.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = I8x16::splat(i8::MIN);
    /// assert!(v.saturating_abs().to_array().iter().all(|&x| x == i8::MAX));
    /// ```
    #[inline(always)]
    pub fn saturating_abs(self) -> Self {
        let mut o = [0i8; 16];
        for i in 0..16 {
            o[i] = self.0[i].saturating_abs();
        }
        Self(o)
    }

    /// All lanes zero.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// assert_eq!(I8x16::zero().to_array(), [0; 16]);
    /// ```
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0; 16])
    }

    /// Lane-wise wrapping addition (overflow wraps, matching NEON `vaddq_s8`).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let r = I8x16::splat(i8::MAX).add(I8x16::splat(1));
    /// assert!(r.to_array().iter().all(|&x| x == i8::MIN));
    /// ```
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        let mut o = [0 as i8; 16];
        for i in 0..16 {
            o[i] = self.0[i].wrapping_add(other.0[i]);
        }
        Self(o)
    }

    /// Lane-wise wrapping subtraction (overflow wraps, matching NEON `vsubq_s8`).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let r = I8x16::splat(i8::MIN).sub(I8x16::splat(1));
    /// assert!(r.to_array().iter().all(|&x| x == i8::MAX));
    /// ```
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        let mut o = [0 as i8; 16];
        for i in 0..16 {
            o[i] = self.0[i].wrapping_sub(other.0[i]);
        }
        Self(o)
    }

    /// Lane-wise minimum.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let r = I8x16::splat(i8::MIN).min(I8x16::splat(i8::MAX));
    /// assert!(r.to_array().iter().all(|&x| x == i8::MIN));
    /// ```
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        let mut o = [0 as i8; 16];
        for i in 0..16 {
            o[i] = if self.0[i] < other.0[i] { self.0[i] } else { other.0[i] };
        }
        Self(o)
    }

    /// Lane-wise maximum.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let r = I8x16::splat(i8::MIN).max(I8x16::splat(i8::MAX));
    /// assert!(r.to_array().iter().all(|&x| x == i8::MAX));
    /// ```
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        let mut o = [0 as i8; 16];
        for i in 0..16 {
            o[i] = if self.0[i] > other.0[i] { self.0[i] } else { other.0[i] };
        }
        Self(o)
    }
}

impl core::fmt::Debug for I8x16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "I8x16({:?})", &self.0[..])
    }
}

/// 16-lane `u8` vector — scalar fallback for non-NEON, non-x86_64 targets.
///
/// Mirrors the NEON `U8x16` surface (`simd_neon.rs`); pure safe Rust.
#[derive(Copy, Clone, PartialEq)]
#[repr(align(16))]
pub struct U8x16(pub [u8; 16]);

impl U8x16 {
    pub const LANES: usize = 16;

    /// Broadcast a single `u8` value to all 16 lanes.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// assert_eq!(U8x16::splat(7).to_array(), [7u8; 16]);
    /// ```
    #[inline(always)]
    pub fn splat(v: u8) -> Self {
        Self([v; 16])
    }

    /// Load from a slice (at least 16 elements required; first 16 used).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let src: Vec<u8> = (0..20).collect();
    /// assert_eq!(U8x16::from_slice(&src).to_array()[15], 15);
    /// ```
    #[inline(always)]
    pub fn from_slice(s: &[u8]) -> Self {
        assert!(s.len() >= 16);
        let mut a = [0u8; 16];
        a.copy_from_slice(&s[..16]);
        Self(a)
    }

    /// Load from a fixed-size array.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// assert_eq!(U8x16::from_array([3u8; 16]).to_array(), [3u8; 16]);
    /// ```
    #[inline(always)]
    pub fn from_array(arr: [u8; 16]) -> Self {
        Self(arr)
    }

    /// Extract all 16 lanes as an array.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// assert_eq!(U8x16::splat(1).to_array(), [1u8; 16]);
    /// ```
    #[inline(always)]
    pub fn to_array(self) -> [u8; 16] {
        self.0
    }

    /// Copy lanes into a slice (must have at least 16 elements).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let mut out = [0u8; 16];
    /// U8x16::splat(9).copy_to_slice(&mut out);
    /// assert_eq!(out, [9u8; 16]);
    /// ```
    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u8]) {
        assert!(s.len() >= 16);
        s[..16].copy_from_slice(&self.0);
    }

    /// All lanes zero.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// assert_eq!(U8x16::zero().to_array(), [0; 16]);
    /// ```
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0; 16])
    }

    /// Lane-wise wrapping addition (overflow wraps, matching NEON `vaddq_u8`).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let r = U8x16::splat(u8::MAX).add(U8x16::splat(1));
    /// assert!(r.to_array().iter().all(|&x| x == u8::MIN));
    /// ```
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        let mut o = [0 as u8; 16];
        for i in 0..16 {
            o[i] = self.0[i].wrapping_add(other.0[i]);
        }
        Self(o)
    }

    /// Lane-wise wrapping subtraction (overflow wraps, matching NEON `vsubq_u8`).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let r = U8x16::splat(u8::MIN).sub(U8x16::splat(1));
    /// assert!(r.to_array().iter().all(|&x| x == u8::MAX));
    /// ```
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        let mut o = [0 as u8; 16];
        for i in 0..16 {
            o[i] = self.0[i].wrapping_sub(other.0[i]);
        }
        Self(o)
    }

    /// Lane-wise minimum.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let r = U8x16::splat(u8::MIN).min(U8x16::splat(u8::MAX));
    /// assert!(r.to_array().iter().all(|&x| x == u8::MIN));
    /// ```
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        let mut o = [0 as u8; 16];
        for i in 0..16 {
            o[i] = if self.0[i] < other.0[i] { self.0[i] } else { other.0[i] };
        }
        Self(o)
    }

    /// Lane-wise maximum.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::{I8x16, U8x16};
    /// let r = U8x16::splat(u8::MIN).max(U8x16::splat(u8::MAX));
    /// assert!(r.to_array().iter().all(|&x| x == u8::MAX));
    /// ```
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        let mut o = [0 as u8; 16];
        for i in 0..16 {
            o[i] = if self.0[i] > other.0[i] { self.0[i] } else { other.0[i] };
        }
        Self(o)
    }
}

impl core::fmt::Debug for U8x16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U8x16({:?})", &self.0[..])
    }
}

// ── W1a-#2: I8x32::saturating_abs (scalar) ───────────────────────────────────

impl I8x32 {
    /// Lane-wise saturating absolute value.
    ///
    /// `saturating_abs(i8::MIN) == i8::MAX`.  All 32 lanes via `i8::saturating_abs`.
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

// ── W1a-#3: U16x8 / U8x8 / palette_lookup_u8x8 (scalar) ─────────────────────

/// 8-lane `u16` vector — scalar fallback.
///
/// On aarch64 this type is backed by `uint16x8_t`; on x86_64 it is a scalar-
/// storage polyfill in `simd_avx512.rs`.  This version covers all other targets.
#[derive(Copy, Clone, PartialEq)]
#[repr(align(16))]
pub struct U16x8(pub [u16; 8]);

impl U16x8 {
    pub const LANES: usize = 8;

    /// Broadcast a single `u16` to all 8 lanes.
    #[inline(always)]
    pub fn splat(v: u16) -> Self {
        Self([v; 8])
    }

    /// Load from a slice (at least 8 elements required).
    #[inline(always)]
    pub fn from_slice(s: &[u16]) -> Self {
        assert!(s.len() >= 8);
        let mut a = [0u16; 8];
        a.copy_from_slice(&s[..8]);
        Self(a)
    }

    /// Load from a fixed-size array.
    #[inline(always)]
    pub fn from_array(arr: [u16; 8]) -> Self {
        Self(arr)
    }

    /// Extract all 8 lanes as an array.
    #[inline(always)]
    pub fn to_array(self) -> [u16; 8] {
        self.0
    }

    /// Gather 8 `u16` values from `table` at the indices in `self`.
    ///
    /// In debug panics if any index `>= table.len()`.  In release, OOB
    /// indices return 0 safely.
    ///
    /// # Example
    /// ```rust,ignore
    /// let table = [10u16, 20, 30, 40, 50, 60, 70, 80];
    /// let idx = U16x8::from_array([0, 2, 4, 6, 1, 3, 5, 7]);
    /// let r = U16x8::gather_u16(idx, &table);
    /// assert_eq!(r.to_array(), [10, 30, 50, 70, 20, 40, 60, 80]);
    /// ```
    #[inline(always)]
    pub fn gather_u16(indices: U16x8, table: &[u16]) -> Self {
        let idx = indices.to_array();
        #[cfg(debug_assertions)]
        for &i in &idx {
            assert!((i as usize) < table.len(), "gather_u16: index {} OOB (len={})", i, table.len());
        }
        let mut out = [0u16; 8];
        for k in 0..8 {
            out[k] = table.get(idx[k] as usize).copied().unwrap_or(0);
        }
        Self(out)
    }

    /// Extract lane `k` as a `u16`.
    #[inline(always)]
    pub fn lane(self, k: usize) -> u16 {
        self.0[k]
    }
}

impl fmt::Debug for U16x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U16x8({:?})", &self.0[..])
    }
}

/// 8-lane `u8` vector — scalar fallback.  Used as the return type of
/// `palette_lookup_u8x8`.
#[derive(Copy, Clone, PartialEq)]
#[repr(align(8))]
pub struct U8x8(pub [u8; 8]);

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

impl fmt::Debug for U8x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U8x8({:?})", &self.0[..])
    }
}

/// Look up 8 bytes from a `u8` LUT by `u16` indices (scalar fallback).
///
/// Panics in debug on OOB; returns 0 safely in release.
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

// ── W1a-#4: prefetch_read_t0/t1/t2 (scalar / other arch) ────────────────────

/// Hint that `ptr` will be read soon (scalar / unknown-arch no-op).
///
/// On `x86_64` the real implementation in `simd_avx512.rs` emits `PREFETCHT0`.
/// On `aarch64` the real implementation in `simd_neon.rs` emits `prfm`.
/// On all other targets (wasm, riscv, …) this is a deliberate no-op because
/// the prefetch contract is a hint — silent no-op is correct per the spec.
///
/// `ptr` may be invalid; it is never dereferenced.
#[inline(always)]
pub fn prefetch_read_t0(_ptr: *const u8) {
    // no-op on unknown/scalar targets
}

/// Hint to load into L2 (T1) cache (scalar / unknown-arch no-op).
#[inline(always)]
pub fn prefetch_read_t1(_ptr: *const u8) {
    // no-op on unknown/scalar targets
}

/// Hint to load into L3 (T2) cache (scalar / unknown-arch no-op).
#[inline(always)]
pub fn prefetch_read_t2(_ptr: *const u8) {
    // no-op on unknown/scalar targets
}

// ── W1a-#5: U64x8::popcnt / xor_popcount + U64x4::popcnt (scalar) ───────────

impl U64x8 {
    /// Lane-wise population count (scalar).  Each lane → set-bit count (0..=64).
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = U64x8::splat(u64::MAX);
    /// assert!(v.popcnt().to_array().iter().all(|&x| x == 64));
    /// let z = U64x8::splat(0);
    /// assert!(z.popcnt().to_array().iter().all(|&x| x == 0));
    /// ```
    #[inline(always)]
    pub fn popcnt(self) -> Self {
        let mut out = [0u64; 8];
        for i in 0..8 {
            out[i] = self.0[i].count_ones() as u64;
        }
        Self(out)
    }

    /// XOR two vectors lane-wise, popcount each lane, sum all 8 lanes.
    ///
    /// # Example
    /// ```rust,ignore
    /// let a = U64x8::splat(u64::MAX);
    /// let b = U64x8::splat(0);
    /// assert_eq!(a.xor_popcount(b), 512); // 64 bits × 8 lanes
    /// assert_eq!(a.xor_popcount(a), 0);   // same inputs → Hamming distance 0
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
    /// iff `self[i] == other[i]`. `U64x8` has exactly 8 lanes, so the mask
    /// is `u8` — one bit per lane, and nothing above bit 7: bits at or above
    /// 8 simply do not exist in the return type (contrast
    /// `U8x64::cmpeq_mask` above, whose 64 lanes need a `u64` mask).
    ///
    /// Composed as four 2-lane groups (`p in 0..4`, lanes `2p`/`2p+1`)
    /// rather than a flat 8-iteration loop — deliberate: storage flat,
    /// composition 2×4. Every non-avx512 backend realizes `U64x8` as four
    /// `U64x2` pairs (`simd_neon.rs`/`simd_wasm.rs`:
    /// `pub struct U64x8(pub [U64x2; 4])`); walking the same four pairs here
    /// keeps this arm's shape identical to theirs even though this file's
    /// own storage is a flat `[u64; 8]` (see `impl_int_type!` above). Do not
    /// "simplify" this into a single `for i in 0..8` loop.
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
    /// Plain `>` on Rust's `u64` is *already* the unsigned ordering, so
    /// unlike wasm's `i64x2_gt` (signed-only) or an AVX2 byte-width compare
    /// (`_mm256_cmpgt_epi8`, also signed-only, needing a sign-bias XOR to
    /// become unsigned), no sign-bias trick is needed at this lane width.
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

impl U64x4 {
    /// Lane-wise population count (scalar).  Each lane → set-bit count (0..=64).
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = U64x4::from_array([u64::MAX, 0, 1, !1]);
    /// assert_eq!(v.popcnt().to_array(), [64, 0, 1, 63]);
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

// ── W1a-#1: batch_packed_i4_16 (scalar backend) ──────────────────────────────

/// Closure-parameterised batch over packed i4 data (scalar backend).
///
/// Iterates `min(packed.len(), aux.len(), out.len())` times.  Each iteration
/// unpacks `packed[i]` into an `I8x16` (16 sign-extended nibbles) and passes
/// it together with `aux[i]` to `f`, storing the result in `out[i]`.
///
/// Panics if `packed.len() != aux.len()`.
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

// ── Lowercase aliases ─────────────────────────────────────────────────────────
#[allow(non_camel_case_types)]
pub type i8x16 = I8x16;
#[allow(non_camel_case_types)]
pub type u8x16 = U8x16;
#[allow(non_camel_case_types)]
pub type u16x8 = U16x8;
#[allow(non_camel_case_types)]
pub type u8x8 = U8x8;

// Lowercase aliases
#[allow(non_camel_case_types)]
pub type f32x16 = F32x16;
#[allow(non_camel_case_types)]
pub type f64x8 = F64x8;
#[allow(non_camel_case_types)]
pub type u8x64 = U8x64;
#[allow(non_camel_case_types)]
pub type i32x16 = I32x16;
#[allow(non_camel_case_types)]
pub type i64x8 = I64x8;
#[allow(non_camel_case_types)]
pub type u32x16 = U32x16;
#[allow(non_camel_case_types)]
pub type u64x8 = U64x8;
#[allow(non_camel_case_types)]
pub type f32x8 = F32x8;
#[allow(non_camel_case_types)]
pub type f64x4 = F64x4;
#[allow(non_camel_case_types)]
pub type i8x64 = I8x64;
#[allow(non_camel_case_types)]
pub type i8x32 = I8x32;
#[allow(non_camel_case_types)]
pub type i16x32 = I16x32;
#[allow(non_camel_case_types)]
pub type i16x16 = I16x16;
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
    /// `0..=255` is legal, enforced at compile time on EVERY backend (here by
    /// an inline const assert, on AVX-512 by the intrinsic's own static
    /// assert). Named immediates live in `crate::simd::ternlog`. Within that
    /// domain: total function, no lane interaction.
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
