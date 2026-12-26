//! AVX-512 SIMD compatibility layer — stable Rust std::arch wrappers.
//!
//! Drop-in replacement for `std::simd` portable_simd types. Provides the same
//! API surface (methods, operators, type names) backed by `std::arch::x86_64`
//! intrinsics. All intrinsics used here are stable on Rust 1.89+.
//!
//! # Types
//!
//! | Compat type | portable_simd equiv | Backing type | Width |
//! |-------------|--------------------|--------------| ------|
//! | `F32x16`    | `f32x16`           | `__m512`     | 512b  |
//! | `F64x8`     | `f64x8`            | `__m512d`    | 512b  |
//! | `U8x64`     | `u8x64`            | `__m512i`    | 512b  |
//! | `I32x16`    | `i32x16`           | `__m512i`    | 512b  |
//! | `I64x8`     | `i64x8`            | `__m512i`    | 512b  |
//! | `U32x16`    | `u32x16`           | `__m512i`    | 512b  |
//! | `U64x8`     | `u64x8`            | `__m512i`    | 512b  |
//!
//! # Migration guide
//!
//! ```rust,ignore
//! // Before (nightly):
//! use std::simd::f32x16;
//! use std::simd::num::SimdFloat;
//!
//! // After (stable 1.93):
//! use crate::simd::f32x16;
//! // No trait imports needed — all methods are inherent.
//! ```

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use core::fmt;
use core::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign, Mul, MulAssign,
    Neg, Not, Shl, Shr, Sub, SubAssign,
};

// ============================================================================
// Operator macros — reduce boilerplate for the 7 wrapper types
// ============================================================================

macro_rules! impl_bin_op {
    ($ty:ident, $trait:ident, $method:ident, $intr:path) => {
        impl $trait for $ty {
            type Output = Self;
            #[inline(always)]
            fn $method(self, rhs: Self) -> Self {
                Self(unsafe { $intr(self.0, rhs.0) })
            }
        }
    };
}

macro_rules! impl_assign_op {
    ($ty:ident, $trait:ident, $method:ident, $intr:path) => {
        impl $trait for $ty {
            #[inline(always)]
            fn $method(&mut self, rhs: Self) {
                self.0 = unsafe { $intr(self.0, rhs.0) };
            }
        }
    };
}

// ============================================================================
// F32x16 — 16 × f32 in one AVX-512 register (__m512)
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct F32x16(pub __m512);

impl Default for F32x16 {
    #[inline(always)]
    fn default() -> Self {
        Self(unsafe { _mm512_setzero_ps() })
    }
}

impl F32x16 {
    pub const LANES: usize = 16;

    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        Self(unsafe { _mm512_set1_ps(v) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[f32]) -> Self {
        assert!(s.len() >= 16);
        Self(unsafe { _mm512_loadu_ps(s.as_ptr()) })
    }

    #[inline(always)]
    pub fn from_array(arr: [f32; 16]) -> Self {
        Self(unsafe { _mm512_loadu_ps(arr.as_ptr()) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [f32; 16] {
        let mut arr = [0.0f32; 16];
        unsafe { _mm512_storeu_ps(arr.as_mut_ptr(), self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [f32]) {
        assert!(s.len() >= 16);
        unsafe { _mm512_storeu_ps(s.as_mut_ptr(), self.0) };
    }

    // --- Reductions ---

    #[inline(always)]
    pub fn reduce_sum(self) -> f32 {
        unsafe { _mm512_reduce_add_ps(self.0) }
    }

    #[inline(always)]
    pub fn reduce_min(self) -> f32 {
        unsafe { _mm512_reduce_min_ps(self.0) }
    }

    #[inline(always)]
    pub fn reduce_max(self) -> f32 {
        unsafe { _mm512_reduce_max_ps(self.0) }
    }

    // --- Element-wise min/max/clamp ---

    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(unsafe { _mm512_min_ps(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(unsafe { _mm512_max_ps(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
        self.simd_max(lo).simd_min(hi)
    }

    // --- Math (StdFloat equivalents) ---

    #[inline(always)]
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        Self(unsafe { _mm512_fmadd_ps(self.0, b.0, c.0) })
    }

    #[inline(always)]
    pub fn sqrt(self) -> Self {
        Self(unsafe { _mm512_sqrt_ps(self.0) })
    }

    /// Round to nearest integer (ties to even).
    #[inline(always)]
    pub fn round(self) -> Self {
        // IMM8: bits[1:0]=0 (nearest), bit[3]=1 (suppress exceptions) = 0x08
        Self(unsafe { _mm512_roundscale_ps::<0x08>(self.0) })
    }

    /// Floor (round toward negative infinity).
    #[inline(always)]
    pub fn floor(self) -> Self {
        // IMM8: bits[1:0]=1 (floor), bit[3]=1 (suppress exceptions) = 0x09
        Self(unsafe { _mm512_roundscale_ps::<0x09>(self.0) })
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        unsafe {
            let mask = _mm512_set1_epi32(0x7FFF_FFFFi32);
            Self(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(self.0), mask)))
        }
    }

    // --- Bit reinterpretation ---

    #[inline(always)]
    pub fn to_bits(self) -> U32x16 {
        U32x16(unsafe { _mm512_castps_si512(self.0) })
    }

    #[inline(always)]
    pub fn from_bits(bits: U32x16) -> Self {
        Self(unsafe { _mm512_castsi512_ps(bits.0) })
    }

    // --- Type casts ---

    /// Truncating cast f32→i32 (equivalent to `portable_simd .cast::<i32>()`).
    #[inline(always)]
    pub fn cast_i32(self) -> I32x16 {
        I32x16(unsafe { _mm512_cvttps_epi32(self.0) })
    }

    // --- Comparisons (return typed masks) ---

    #[inline(always)]
    pub fn simd_eq(self, other: Self) -> F32Mask16 {
        F32Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_ne(self, other: Self) -> F32Mask16 {
        F32Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_lt(self, other: Self) -> F32Mask16 {
        F32Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_LT_OS>(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_le(self, other: Self) -> F32Mask16 {
        F32Mask16(unsafe { _mm512_cmp_ps_mask::<_CMP_LE_OS>(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_gt(self, other: Self) -> F32Mask16 {
        // GT(a, b) = LT(b, a)
        other.simd_lt(self)
    }

    #[inline(always)]
    pub fn simd_ge(self, other: Self) -> F32Mask16 {
        // GE(a, b) = LE(b, a)
        other.simd_le(self)
    }

    /// Gather 16 f32 values from `base_ptr` using 16 i32 indices.
    ///
    /// Equivalent to `_mm512_i32gather_ps::<4>(indices, base_ptr)`:
    /// each lane loads `base_ptr[indices[lane]]`.
    ///
    /// # Safety
    /// Caller must ensure all indices are valid offsets into the memory at `base_ptr`.
    #[inline(always)]
    pub unsafe fn gather(indices: I32x16, base_ptr: *const f32) -> Self {
        Self(_mm512_i32gather_ps::<4>(indices.0, base_ptr))
    }
}

impl F32x16 {
    /// Lane-wise NaN test: a lane is set iff it is NaN (`x != x`, unordered).
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// let mut a = [1.0; 16];
    /// a[1] = f32::NAN;
    /// assert_eq!(F32x16::from_array(a).is_nan().to_bitmask(), 0b10);
    /// ```
    #[inline(always)]
    pub fn is_nan(self) -> F32Mask16 {
        self.simd_ne(self)
    }

    /// Lane-wise finite test: set iff the lane is neither NaN nor +-Inf
    /// (`|x| < INFINITY`, ordered, so false for NaN).
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// let mut a = [1.0; 16];
    /// a[0] = f32::INFINITY;
    /// a[1] = f32::NAN;
    /// assert_eq!(F32x16::from_array(a).is_finite().to_bitmask(), 0b1111_1111_1111_1100);
    /// ```
    #[inline(always)]
    pub fn is_finite(self) -> F32Mask16 {
        self.abs().simd_lt(F32x16::splat(f32::INFINITY))
    }

    /// Lane-wise infinity test: set iff the lane is +Inf or -Inf.
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// let mut a = [1.0; 16];
    /// a[0] = f32::INFINITY;
    /// a[1] = f32::NEG_INFINITY;
    /// a[2] = f32::NAN;
    /// assert_eq!(F32x16::from_array(a).is_infinite().to_bitmask(), 0b011);
    /// ```
    #[inline(always)]
    pub fn is_infinite(self) -> F32Mask16 {
        self.abs().simd_eq(F32x16::splat(f32::INFINITY))
    }

    /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and +-0).
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// assert_eq!(F32x16::splat(3.0).copysign(F32x16::splat(-0.0)).to_array(), [-3.0; 16]);
    /// ```
    #[inline(always)]
    pub fn copysign(self, sign: Self) -> Self {
        // SAFETY: AVX-512F register-only ops. Imm 0xD8 = `c ? b : a` per bit.
        unsafe {
            let a = _mm512_castps_si512(self.0);
            let b = _mm512_castps_si512(sign.0);
            let c = _mm512_set1_epi32(i32::MIN);
            Self(_mm512_castsi512_ps(_mm512_ternarylogic_epi32::<0xD8>(a, b, c)))
        }
    }

    /// Exact reciprocal: `1.0 / self` (IEEE division, correctly rounded).
    ///
    /// ```
    /// use ndarray::simd::F32x16;
    /// assert_eq!(F32x16::splat(4.0).recip().to_array(), [0.25; 16]);
    /// ```
    #[inline(always)]
    pub fn recip(self) -> Self {
        F32x16::splat(1.0) / self
    }
}

impl_bin_op!(F32x16, Add, add, _mm512_add_ps);
impl_bin_op!(F32x16, Sub, sub, _mm512_sub_ps);
impl_bin_op!(F32x16, Mul, mul, _mm512_mul_ps);
impl_bin_op!(F32x16, Div, div, _mm512_div_ps);
impl_assign_op!(F32x16, AddAssign, add_assign, _mm512_add_ps);
impl_assign_op!(F32x16, SubAssign, sub_assign, _mm512_sub_ps);
impl_assign_op!(F32x16, MulAssign, mul_assign, _mm512_mul_ps);
impl_assign_op!(F32x16, DivAssign, div_assign, _mm512_div_ps);

impl Neg for F32x16 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        unsafe {
            let sign = _mm512_set1_epi32(i32::MIN); // 0x80000000
            Self(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(self.0), sign)))
        }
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

// ============================================================================
// F32Mask16 — 16-bit mask from f32 comparisons
// ============================================================================

#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct F32Mask16(pub __mmask16);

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
    /// `simd_lt` mask reads `0b1000_0000_0000_0001`. `ignore`d rather than
    /// `no_run` because this type exists only under a compile-time `avx512f`
    /// (v4 / native builds); a v3 doctest build cannot see it.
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
    /// Select: for each lane, if mask bit is 1 → true_val, else false_val.
    #[inline(always)]
    pub fn select(self, true_val: F32x16, false_val: F32x16) -> F32x16 {
        // _mm512_mask_blend_ps(k, a, b): if k[i] then b[i] else a[i]
        F32x16(unsafe { _mm512_mask_blend_ps(self.0, false_val.0, true_val.0) })
    }
}

// ============================================================================
// F64x8 — 8 × f64 in one AVX-512 register (__m512d)
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct F64x8(pub __m512d);

impl Default for F64x8 {
    #[inline(always)]
    fn default() -> Self {
        Self(unsafe { _mm512_setzero_pd() })
    }
}

impl F64x8 {
    pub const LANES: usize = 8;

    #[inline(always)]
    pub fn splat(v: f64) -> Self {
        Self(unsafe { _mm512_set1_pd(v) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[f64]) -> Self {
        assert!(s.len() >= 8);
        Self(unsafe { _mm512_loadu_pd(s.as_ptr()) })
    }

    #[inline(always)]
    pub fn from_array(arr: [f64; 8]) -> Self {
        Self(unsafe { _mm512_loadu_pd(arr.as_ptr()) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [f64; 8] {
        let mut arr = [0.0f64; 8];
        unsafe { _mm512_storeu_pd(arr.as_mut_ptr(), self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [f64]) {
        assert!(s.len() >= 8);
        unsafe { _mm512_storeu_pd(s.as_mut_ptr(), self.0) };
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> f64 {
        unsafe { _mm512_reduce_add_pd(self.0) }
    }

    #[inline(always)]
    pub fn reduce_min(self) -> f64 {
        unsafe { _mm512_reduce_min_pd(self.0) }
    }

    #[inline(always)]
    pub fn reduce_max(self) -> f64 {
        unsafe { _mm512_reduce_max_pd(self.0) }
    }

    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(unsafe { _mm512_min_pd(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(unsafe { _mm512_max_pd(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
        self.simd_max(lo).simd_min(hi)
    }

    #[inline(always)]
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        Self(unsafe { _mm512_fmadd_pd(self.0, b.0, c.0) })
    }

    #[inline(always)]
    pub fn sqrt(self) -> Self {
        Self(unsafe { _mm512_sqrt_pd(self.0) })
    }

    #[inline(always)]
    pub fn round(self) -> Self {
        Self(unsafe { _mm512_roundscale_pd::<0x08>(self.0) })
    }

    #[inline(always)]
    pub fn floor(self) -> Self {
        Self(unsafe { _mm512_roundscale_pd::<0x09>(self.0) })
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        unsafe {
            let mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFFi64);
            Self(_mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(self.0), mask)))
        }
    }

    #[inline(always)]
    pub fn to_bits(self) -> U64x8 {
        U64x8(unsafe { _mm512_castpd_si512(self.0) })
    }

    #[inline(always)]
    pub fn from_bits(bits: U64x8) -> Self {
        Self(unsafe { _mm512_castsi512_pd(bits.0) })
    }

    // --- Comparisons ---

    #[inline(always)]
    pub fn simd_eq(self, other: Self) -> F64Mask8 {
        F64Mask8(unsafe { _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_ne(self, other: Self) -> F64Mask8 {
        F64Mask8(unsafe { _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_lt(self, other: Self) -> F64Mask8 {
        F64Mask8(unsafe { _mm512_cmp_pd_mask::<_CMP_LT_OS>(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_le(self, other: Self) -> F64Mask8 {
        F64Mask8(unsafe { _mm512_cmp_pd_mask::<_CMP_LE_OS>(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_gt(self, other: Self) -> F64Mask8 {
        other.simd_lt(self)
    }

    #[inline(always)]
    pub fn simd_ge(self, other: Self) -> F64Mask8 {
        other.simd_le(self)
    }
}

impl F64x8 {
    /// Lane-wise NaN test: a lane is set iff it is NaN (`x != x`, unordered).
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// let mut a = [1.0; 8];
    /// a[1] = f64::NAN;
    /// assert_eq!(F64x8::from_array(a).is_nan().to_bitmask(), 0b10);
    /// ```
    #[inline(always)]
    pub fn is_nan(self) -> F64Mask8 {
        self.simd_ne(self)
    }

    /// Lane-wise finite test: set iff the lane is neither NaN nor +-Inf
    /// (`|x| < INFINITY`, ordered, so false for NaN).
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// let mut a = [1.0; 8];
    /// a[0] = f64::INFINITY;
    /// a[1] = f64::NAN;
    /// assert_eq!(F64x8::from_array(a).is_finite().to_bitmask(), 0b1111_1100);
    /// ```
    #[inline(always)]
    pub fn is_finite(self) -> F64Mask8 {
        self.abs().simd_lt(F64x8::splat(f64::INFINITY))
    }

    /// Lane-wise infinity test: set iff the lane is +Inf or -Inf.
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// let mut a = [1.0; 8];
    /// a[0] = f64::INFINITY;
    /// a[1] = f64::NEG_INFINITY;
    /// a[2] = f64::NAN;
    /// assert_eq!(F64x8::from_array(a).is_infinite().to_bitmask(), 0b011);
    /// ```
    #[inline(always)]
    pub fn is_infinite(self) -> F64Mask8 {
        self.abs().simd_eq(F64x8::splat(f64::INFINITY))
    }

    /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and +-0).
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// assert_eq!(F64x8::splat(3.0).copysign(F64x8::splat(-0.0)).to_array(), [-3.0; 8]);
    /// ```
    #[inline(always)]
    pub fn copysign(self, sign: Self) -> Self {
        // SAFETY: AVX-512F register-only ops. Imm 0xD8 = `c ? b : a` per bit.
        unsafe {
            let a = _mm512_castpd_si512(self.0);
            let b = _mm512_castpd_si512(sign.0);
            let c = _mm512_set1_epi64(i64::MIN);
            Self(_mm512_castsi512_pd(_mm512_ternarylogic_epi64::<0xD8>(a, b, c)))
        }
    }

    /// Exact reciprocal: `1.0 / self` (IEEE division, correctly rounded).
    ///
    /// ```
    /// use ndarray::simd::F64x8;
    /// assert_eq!(F64x8::splat(4.0).recip().to_array(), [0.25; 8]);
    /// ```
    #[inline(always)]
    pub fn recip(self) -> Self {
        F64x8::splat(1.0) / self
    }
}

impl_bin_op!(F64x8, Add, add, _mm512_add_pd);
impl_bin_op!(F64x8, Sub, sub, _mm512_sub_pd);
impl_bin_op!(F64x8, Mul, mul, _mm512_mul_pd);
impl_bin_op!(F64x8, Div, div, _mm512_div_pd);
impl_assign_op!(F64x8, AddAssign, add_assign, _mm512_add_pd);
impl_assign_op!(F64x8, SubAssign, sub_assign, _mm512_sub_pd);
impl_assign_op!(F64x8, MulAssign, mul_assign, _mm512_mul_pd);
impl_assign_op!(F64x8, DivAssign, div_assign, _mm512_div_pd);

impl Neg for F64x8 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        unsafe {
            let sign = _mm512_set1_epi64(i64::MIN); // 0x8000000000000000
            Self(_mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(self.0), sign)))
        }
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

// ============================================================================
// F64Mask8 — 8-bit mask from f64 comparisons
// ============================================================================

#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct F64Mask8(pub __mmask8);

impl_bitmask_mask_api!(F64Mask8, u8, 8, F64x8);

impl F64Mask8 {
    /// Lane `i` of the comparison is bit `i` of the result.
    #[inline(always)]
    pub fn to_bitmask(self) -> u8 {
        self.0
    }
    #[inline(always)]
    pub fn select(self, true_val: F64x8, false_val: F64x8) -> F64x8 {
        F64x8(unsafe { _mm512_mask_blend_pd(self.0, false_val.0, true_val.0) })
    }
}

// ============================================================================
// U8x64 — 64 × u8 in one AVX-512 register (__m512i)
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U8x64(pub __m512i);

impl U8x64 {
    /// Looks up every byte in a 256-entry `u16` table: lane `i` of the result
    /// is `table.entries()[self[i]]`.
    ///
    /// Returns the 32 values for bytes 0..32 and the 32 values for bytes
    /// 32..64, the same split as [`U16x32::from_u8x64_lo`] and
    /// [`U16x32::from_u8x64_hi`].
    ///
    /// The lookup does not leave the register: four `vpgatherdd` read the
    /// table at the positions the bytes hold, and `vpmovdw` keeps the low
    /// half of each 4-byte read.
    ///
    /// ```
    /// use ndarray::simd::{LookupU16, U8x64};
    /// static T: LookupU16 = LookupU16::new([7; 256]);
    /// let (lo, hi) = U8x64::splat(3).lookup_u16(&T);
    /// assert_eq!((lo.to_array(), hi.to_array()), ([7; 32], [7; 32]));
    /// ```
    #[inline(always)]
    pub fn lookup_u16(self, table: &crate::simd_stride::LookupU16) -> (U16x32, U16x32) {
        // SAFETY: avx512f is compiled in on this arm. Every index is a
        // zero-extended byte (0..=255), so each 4-byte read at
        // `base + 2 * index` ends at or before byte 514 of the table, which
        // `LookupU16` pads to 516 bytes; `gather_base` is derived from the
        // whole table.
        unsafe {
            let base = table.gather_base().cast();
            let words = |q: __m128i| _mm512_cvtepi32_epi16(_mm512_i32gather_epi32::<2>(_mm512_cvtepu8_epi32(q), base));
            let join = |a: __m128i, b: __m128i| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(words(a)), words(b));
            (
                U16x32(join(_mm512_castsi512_si128(self.0), _mm512_extracti32x4_epi32::<1>(self.0))),
                U16x32(join(_mm512_extracti32x4_epi32::<2>(self.0), _mm512_extracti32x4_epi32::<3>(self.0))),
            )
        }
    }

    /// Looks up every byte in a 256-entry byte table: lane `i` of the result
    /// is `table.entries()[self[i]]`.
    ///
    /// The lookup does not leave the register: four `vpgatherdd` read the
    /// table at the positions the bytes hold, and `vpmovdb` keeps the low byte
    /// of each 4-byte read.
    ///
    /// ```
    /// use ndarray::simd::{LookupU8, U8x64};
    /// static T: LookupU8 = LookupU8::new([7; 256]);
    /// assert_eq!(U8x64::splat(3).lookup_u8(&T).to_array(), [7; 64]);
    /// ```
    #[inline(always)]
    pub fn lookup_u8(self, table: &crate::simd_stride::LookupU8) -> Self {
        // SAFETY: avx512f is compiled in on this arm. Every index is a
        // zero-extended byte (0..=255), so each 4-byte read at `base + index`
        // ends at or before byte 258 of the table, which `LookupU8` pads to
        // 259 bytes; `gather_base` is derived from the whole table.
        unsafe {
            let base = table.gather_base().cast();
            let bytes = |q: __m128i| _mm512_cvtepi32_epi8(_mm512_i32gather_epi32::<1>(_mm512_cvtepu8_epi32(q), base));
            let join =
                |a: __m128i, b: __m128i| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(bytes(a)), bytes(b));
            let lo = join(_mm512_castsi512_si128(self.0), _mm512_extracti32x4_epi32::<1>(self.0));
            let hi = join(_mm512_extracti32x4_epi32::<2>(self.0), _mm512_extracti32x4_epi32::<3>(self.0));
            Self(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi))
        }
    }

    /// The low four bits of every byte, `x & 0x0F`.
    ///
    /// ```
    /// use ndarray::simd::U8x64;
    /// assert_eq!(U8x64::splat(0xA7).low_nibbles().to_array(), [0x07; 64]);
    /// ```
    #[inline(always)]
    pub fn low_nibbles(self) -> Self {
        // SAFETY: avx512f is compiled in on this arm; register-only.
        Self(unsafe { _mm512_and_si512(self.0, _mm512_set1_epi8(0x0F)) })
    }

    /// The high four bits of every byte, moved down: `x >> 4`.
    ///
    /// ```
    /// use ndarray::simd::U8x64;
    /// assert_eq!(U8x64::splat(0xA7).high_nibbles().to_array(), [0x0A; 64]);
    /// ```
    #[inline(always)]
    pub fn high_nibbles(self) -> Self {
        // GF(2) affine map whose matrix rows send input bits 4..7 to output bits 0..3 and
        // clear the rest: one instruction instead of a 16-bit shift and a mask.
        #[cfg(target_feature = "gfni")]
        // SAFETY: gfni and avx512f are compiled in on this arm; register-only.
        let v = unsafe { _mm512_gf2p8affine_epi64_epi8(self.0, _mm512_set1_epi64(0x1020_4080_0000_0000), 0) };
        #[cfg(not(target_feature = "gfni"))]
        // SAFETY: avx512f + avx512bw are compiled in on this arm (the file relies on BW for its
        // byte/word ops); register-only. The mask clears the bits the 16-bit shift pulls in.
        let v = unsafe { _mm512_and_si512(_mm512_srli_epi16(self.0, 4), _mm512_set1_epi8(0x0F)) };
        Self(v)
    }

    pub const LANES: usize = 64;

    #[inline(always)]
    pub fn splat(v: u8) -> Self {
        Self(unsafe { _mm512_set1_epi8(v as i8) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[u8]) -> Self {
        assert!(s.len() >= 64);
        Self(unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn from_array(arr: [u8; 64]) -> Self {
        Self(unsafe { _mm512_loadu_si512(arr.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [u8; 64] {
        let mut arr = [0u8; 64];
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr() as *mut _, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u8]) {
        assert!(s.len() >= 64);
        unsafe { _mm512_storeu_si512(s.as_mut_ptr() as *mut _, self.0) };
    }

    /// Wrapping sum of all 64 bytes → u8 (matches portable_simd semantics).
    #[inline(always)]
    pub fn reduce_sum(self) -> u8 {
        unsafe {
            // SAD against zero sums groups of 8 bytes → 8 × u64
            let sad = _mm512_sad_epu8(self.0, _mm512_setzero_si512());
            _mm512_reduce_add_epi64(sad) as u8
        }
    }

    /// Minimum of all 64 bytes.
    #[inline(always)]
    pub fn reduce_min(self) -> u8 {
        // Tree reduction: 512→256→128→scalar
        let arr = self.to_array();
        let mut m = arr[0];
        for &val in arr.iter().skip(1) {
            if val < m {
                m = val;
            }
        }
        m
    }

    /// Maximum of all 64 bytes.
    #[inline(always)]
    pub fn reduce_max(self) -> u8 {
        let arr = self.to_array();
        let mut m = arr[0];
        for &val in arr.iter().skip(1) {
            if val > m {
                m = val;
            }
        }
        m
    }

    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(unsafe { _mm512_min_epu8(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(unsafe { _mm512_max_epu8(self.0, other.0) })
    }

    // ── Byte-level operations for palette codec, nibble, byte scan ──────
    // Reference: Pumpkin/Minecraft-derived modules (palette_codec.rs,
    // nibble.rs, byte_scan.rs) use these for 4-bit packing and scanning.

    /// Byte-wise equality comparison. Returns 64-bit mask: bit i set if a\[i\] == b\[i\].
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u64 {
        unsafe { _mm512_cmpeq_epi8_mask(self.0, other.0) }
    }

    /// Shift right each 16-bit lane by immediate bits (for nibble extraction).
    /// Note: operates on 16-bit lanes, not 8-bit — matches _mm512_srli_epi16.
    #[inline(always)]
    pub fn shr_epi16(self, imm: u32) -> Self {
        // _mm512_srli_epi16 shifts each 16-bit lane right
        // Use match for const immediate (intrinsic requires const)
        Self(unsafe {
            match imm {
                1 => _mm512_srli_epi16(self.0, 1),
                2 => _mm512_srli_epi16(self.0, 2),
                3 => _mm512_srli_epi16(self.0, 3),
                4 => _mm512_srli_epi16(self.0, 4),
                5 => _mm512_srli_epi16(self.0, 5),
                6 => _mm512_srli_epi16(self.0, 6),
                7 => _mm512_srli_epi16(self.0, 7),
                8 => _mm512_srli_epi16(self.0, 8),
                _ => _mm512_setzero_si512(),
            }
        })
    }

    /// Saturating unsigned subtraction: max(a - b, 0) per byte.
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        Self(unsafe { _mm512_subs_epu8(self.0, other.0) })
    }

    // ── Tier 1: seismon rasterizer primitives ─────────────────────────

    /// Pairwise unsigned byte average: (a\[i\] + b\[i\] + 1) >> 1 per byte.
    /// Core op for 4×4 mipmap downsample (vpavgb + horizontal pair = 2 ops).
    #[inline(always)]
    pub fn pairwise_avg(self, other: Self) -> Self {
        // SAFETY: AVX-512BW instruction, operates on all 64 bytes.
        Self(unsafe { _mm512_avg_epu8(self.0, other.0) })
    }

    /// Byte-wise unsigned greater-than comparison. Returns 64-bit mask:
    /// bit i set if self\[i\] > other\[i\]. Symmetric to `cmpeq_mask`.
    /// Used for threshold density fields, depth/Z-test, hit-tests.
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u64 {
        // SAFETY: AVX-512BW instruction. Unsigned compare via _epu8.
        unsafe { _mm512_cmpgt_epu8_mask(self.0, other.0) }
    }

    /// Masked blend: for each bit in `mask`, select from `b` if set, else `a`.
    /// Sprite alpha blit: write atlas pixel where mask bit set, keep framebuffer otherwise.
    #[inline(always)]
    pub fn mask_blend(mask: u64, a: Self, b: Self) -> Self {
        // SAFETY: AVX-512BW instruction. mask selects between a and b per byte.
        Self(unsafe { _mm512_mask_blend_epi8(mask, a.0, b.0) })
    }

    /// Shift left each 16-bit lane by immediate bits (nibble write: place high nibble).
    /// Completes the nibble shift pair with `shr_epi16`.
    #[inline(always)]
    pub fn shl_epi16(self, imm: u32) -> Self {
        Self(unsafe {
            match imm {
                1 => _mm512_slli_epi16(self.0, 1),
                2 => _mm512_slli_epi16(self.0, 2),
                3 => _mm512_slli_epi16(self.0, 3),
                4 => _mm512_slli_epi16(self.0, 4),
                5 => _mm512_slli_epi16(self.0, 5),
                6 => _mm512_slli_epi16(self.0, 6),
                7 => _mm512_slli_epi16(self.0, 7),
                8 => _mm512_slli_epi16(self.0, 8),
                _ => _mm512_setzero_si512(),
            }
        })
    }

    // ── Tier 2: sprite blit + palette LUT + cross-lane shuffle ────────

    /// Masked store: write only bytes where mask bit is set.
    /// Partial-tile writes at framebuffer edges without scalar fallback.
    ///
    /// # Safety
    /// `ptr` must point to at least 64 writable bytes (may be unaligned).
    #[inline(always)]
    pub unsafe fn mask_store(self, ptr: *mut u8, mask: u64) {
        // SAFETY: AVX-512BW masked store. Caller guarantees ptr validity.
        _mm512_mask_storeu_epi8(ptr as *mut i8, mask, self.0);
    }

    /// Saturating unsigned addition: min(a + b, 255) per byte.
    /// Additive blend without overflow wrap. Symmetric to `saturating_sub`.
    #[inline(always)]
    pub fn saturating_add(self, other: Self) -> Self {
        // SAFETY: AVX-512BW instruction.
        Self(unsafe { _mm512_adds_epu8(self.0, other.0) })
    }

    /// Cross-lane byte permute: rearrange all 64 bytes by index vector.
    /// `idx[i]` selects which byte of `self` appears at position `i & 63`.
    /// Unlike `shuffle_bytes` (within-lane), this crosses 128-bit lane boundaries.
    /// Needed for sprite atlas reorder and palette remap > 16 entries.
    ///
    /// Dispatch (one LazyLock check via `simd_caps()`):
    /// - VBMI present (Ice Lake+, Tiger Lake+, Sapphire Rapids+, Zen 4): hardware
    ///   `_mm512_permutexvar_epi8` — one instruction.
    /// - AVX-512F without VBMI (Skylake-X, Cascade Lake, Ice Lake-SP): scalar
    ///   permute via stack. Slower but does not SIGILL.
    #[inline]
    pub fn permute_bytes(self, idx: Self) -> Self {
        if crate::hpc::simd_caps::simd_caps().avx512vbmi {
            // SAFETY: avx512vbmi was verified by simd_caps() at startup
            // (one LazyLock detect for the whole process).
            unsafe { Self(permute_bytes_vbmi(self.0, idx.0)) }
        } else {
            // AVX-512F-only fallback: scalar permute via stack arrays.
            // Same shape as the AVX2-tier fallback in simd_avx2.rs:1435.
            let src = self.to_array();
            let idx_arr = idx.to_array();
            let mut out = [0u8; 64];
            for i in 0..64 {
                out[i] = src[(idx_arr[i] & 63) as usize];
            }
            Self::from_array(out)
        }
    }

    /// Extract sign bits of all 64 bytes as a 64-bit mask.
    /// Bit i is set if byte i has its MSB (bit 7) set.
    /// Useful for empty-tile skip ("any pixel non-zero in this 64-pixel row").
    #[inline(always)]
    pub fn movemask(self) -> u64 {
        // SAFETY: AVX-512BW. Compare each byte > 0x7F is equivalent to MSB set.
        // Using cmpgt with 0x7F splat: set bit if byte > 127 (i.e. MSB = 1).
        unsafe { _mm512_movepi8_mask(self.0) }
    }

    /// Interleave low bytes: [a0,b0,a1,b1,...] from lower halves.
    #[inline(always)]
    pub fn unpack_lo_epi8(self, other: Self) -> Self {
        Self(unsafe { _mm512_unpacklo_epi8(self.0, other.0) })
    }

    /// Interleave high bytes: [a8,b8,a9,b9,...] from upper halves.
    #[inline(always)]
    pub fn unpack_hi_epi8(self, other: Self) -> Self {
        Self(unsafe { _mm512_unpackhi_epi8(self.0, other.0) })
    }

    /// Byte-wise shuffle: use `self` as a LUT, `idx` selects bytes within each 128-bit lane.
    /// Equivalent to `_mm512_shuffle_epi8(self.0, idx.0)`.
    #[inline(always)]
    pub fn shuffle_bytes(self, idx: Self) -> Self {
        Self(unsafe { _mm512_shuffle_epi8(self.0, idx.0) })
    }

    /// Sum all 64 bytes into a single `u64` without wrapping.
    ///
    /// Uses `_mm512_sad_epu8` (groups of 8 bytes → u64 lanes) then horizontal add.
    /// Range: 0..=64*255 = 16_320, always fits in u64.
    #[inline(always)]
    pub fn sum_bytes_u64(self) -> u64 {
        unsafe {
            let sad = _mm512_sad_epu8(self.0, _mm512_setzero_si512());
            _mm512_reduce_add_epi64(sad) as u64
        }
    }

    /// Build a nibble-popcount lookup table (replicated across all 4 × 128-bit lanes).
    ///
    /// Entry `i` = popcount of `i` for i in 0..16. Used with `shuffle_bytes` for
    /// SIMD popcount via the Mula nibble-LUT algorithm.
    #[inline(always)]
    pub fn nibble_popcount_lut() -> Self {
        // 0x04030302_03020201_03020201_02010100 replicated ×4
        Self(unsafe {
            _mm512_set4_epi32(
                0x04030302_u32 as i32, 0x03020201_u32 as i32, 0x03020201_u32 as i32, 0x02010100_u32 as i32,
            )
        })
    }
}

/// AVX-512VBMI cross-lane byte permute. Inner unsafe leaf — `#[target_feature]`
/// is required by Rust to call the VBMI intrinsic from a function not compiled
/// with VBMI globally. Caller (`U8x64::permute_bytes`) gates this behind
/// `simd_caps().avx512vbmi` so the SIGILL on Skylake-X / Cascade Lake / Ice
/// Lake-SP is impossible by construction.
///
/// SAFETY: caller must verify `simd_caps().avx512vbmi == true` before calling.
#[inline]
#[target_feature(enable = "avx512vbmi")]
unsafe fn permute_bytes_vbmi(v: __m512i, idx: __m512i) -> __m512i {
    _mm512_permutexvar_epi8(idx, v)
}

// u8 add/sub use AVX-512BW instructions
impl_bin_op!(U8x64, Add, add, _mm512_add_epi8);
impl_bin_op!(U8x64, Sub, sub, _mm512_sub_epi8);
impl_assign_op!(U8x64, AddAssign, add_assign, _mm512_add_epi8);
impl_assign_op!(U8x64, SubAssign, sub_assign, _mm512_sub_epi8);

// u8 multiply — no single instruction; widen to u16, multiply, truncate back.
impl Mul for U8x64 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        unsafe {
            // Split into lower/upper 32-byte halves
            let a_lo = _mm512_castsi512_si256(self.0);
            let a_hi = _mm512_extracti64x4_epi64::<1>(self.0);
            let b_lo = _mm512_castsi512_si256(rhs.0);
            let b_hi = _mm512_extracti64x4_epi64::<1>(rhs.0);

            // Zero-extend u8→u16 (256→512 bits, 32 elements each)
            let a16_lo = _mm512_cvtepu8_epi16(a_lo);
            let a16_hi = _mm512_cvtepu8_epi16(a_hi);
            let b16_lo = _mm512_cvtepu8_epi16(b_lo);
            let b16_hi = _mm512_cvtepu8_epi16(b_hi);

            // Multiply as u16 (wrapping at 16-bit)
            let prod_lo = _mm512_mullo_epi16(a16_lo, b16_lo);
            let prod_hi = _mm512_mullo_epi16(a16_hi, b16_hi);

            // Truncate u16→u8 (keep low byte)
            let packed_lo = _mm512_cvtepi16_epi8(prod_lo);
            let packed_hi = _mm512_cvtepi16_epi8(prod_hi);

            Self(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(packed_lo), packed_hi))
        }
    }
}

impl MulAssign for U8x64 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

// Bitwise ops for u8
impl_bin_op!(U8x64, BitAnd, bitand, _mm512_and_si512);
impl_bin_op!(U8x64, BitXor, bitxor, _mm512_xor_si512);
impl_bin_op!(U8x64, BitOr, bitor, _mm512_or_si512);
impl_assign_op!(U8x64, BitAndAssign, bitand_assign, _mm512_and_si512);
impl_assign_op!(U8x64, BitXorAssign, bitxor_assign, _mm512_xor_si512);
impl_assign_op!(U8x64, BitOrAssign, bitor_assign, _mm512_or_si512);

impl Not for U8x64 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        unsafe {
            let all_ones = _mm512_set1_epi8(-1);
            Self(_mm512_xor_si512(self.0, all_ones))
        }
    }
}

impl fmt::Debug for U8x64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U8x64({:?})", &self.to_array()[..])
    }
}

impl PartialEq for U8x64 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// I32x16 — 16 × i32 in one AVX-512 register (__m512i)
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I32x16(pub __m512i);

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
        #[cfg(target_feature = "avx512vnni")]
        // SAFETY: avx512vnni is compiled in on this arm; register-only.
        let acc = unsafe { _mm512_dpbusd_epi32(self.0, a.0, b.0) };
        #[cfg(not(target_feature = "avx512vnni"))]
        // SAFETY: avx512f + avx512bw are compiled in on this arm (the file relies on BW for its
        // byte/word ops); register-only. Even and odd bytes are widened into
        // separate 16-bit lanes (zero-extended for `a`, sign-extended for `b`), so the 16-bit
        // multiply-add sums exact products into i32 lanes: the even lanes give bytes 4j and
        // 4j+2, the odd lanes 4j+1 and 4j+3.
        let acc = unsafe {
            let a_even = _mm512_and_si512(a.0, _mm512_set1_epi16(0x00FF));
            let a_odd = _mm512_srli_epi16(a.0, 8);
            let b_even = _mm512_srai_epi16(_mm512_slli_epi16(b.0, 8), 8);
            let b_odd = _mm512_srai_epi16(b.0, 8);
            let sum = _mm512_add_epi32(_mm512_madd_epi16(a_even, b_even), _mm512_madd_epi16(a_odd, b_odd));
            _mm512_add_epi32(self.0, sum)
        };
        Self(acc)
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
        // SAFETY: avx512bw is compiled in on this arm; register-only.
        self.dot4_u8_i8_add(U8x64(unsafe { _mm512_maskz_mov_epi8(keep, a.0) }), b)
    }

    pub const LANES: usize = 16;

    #[inline(always)]
    pub fn splat(v: i32) -> Self {
        Self(unsafe { _mm512_set1_epi32(v) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[i32]) -> Self {
        assert!(s.len() >= 16);
        Self(unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn from_array(arr: [i32; 16]) -> Self {
        Self(unsafe { _mm512_loadu_si512(arr.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [i32; 16] {
        let mut arr = [0i32; 16];
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr() as *mut _, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i32]) {
        assert!(s.len() >= 16);
        unsafe { _mm512_storeu_si512(s.as_mut_ptr() as *mut _, self.0) };
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> i32 {
        unsafe { _mm512_reduce_add_epi32(self.0) }
    }

    #[inline(always)]
    pub fn reduce_min(self) -> i32 {
        unsafe { _mm512_reduce_min_epi32(self.0) }
    }

    #[inline(always)]
    pub fn reduce_max(self) -> i32 {
        unsafe { _mm512_reduce_max_epi32(self.0) }
    }

    // ── Base17 i16[17] operations: load-widen, abs, narrow ──────────────
    // Used by bgz17_bridge.rs for L1 distance, weighted L1, sign agreement, xor_bind.

    /// Load 16 × i16 from slice, sign-extend to 16 × i32.
    /// This is the first step of every Base17 kernel: i16 → i32 to avoid overflow.
    #[inline(always)]
    pub fn from_i16_slice(s: &[i16]) -> Self {
        assert!(s.len() >= 16);
        Self(unsafe { _mm512_cvtepi16_epi32(_mm256_loadu_si256(s.as_ptr() as *const __m256i)) })
    }

    /// Absolute value per lane.
    #[inline(always)]
    pub fn abs(self) -> Self {
        Self(unsafe { _mm512_abs_epi32(self.0) })
    }

    /// Narrow 16 × i32 back to 16 × i16 (truncation, no saturation).
    #[inline(always)]
    pub fn to_i16_array(self) -> [i16; 16] {
        unsafe {
            let packed = _mm512_cvtepi32_epi16(self.0);
            let mut arr = [0i16; 16];
            _mm256_storeu_si256(arr.as_mut_ptr() as *mut __m256i, packed);
            arr
        }
    }

    /// Compare >= 0: returns 16-bit mask. Bit i set where lane i >= 0.
    #[inline(always)]
    pub fn cmpge_zero_mask(self) -> u16 {
        unsafe { _mm512_cmpge_epi32_mask(self.0, _mm512_setzero_si512()) }
    }

    /// Lane-wise **signed** greater-than as a packed 16-bit bitmask.
    ///
    /// Bit `i` of the result is set iff `self.lane(i) > other.lane(i)` under
    /// two's-complement signed ordering. Bit order is **LSB-first**: lane `0`
    /// occupies bit `0`. Sibling of [`Self::cmpge_zero_mask`], which uses the
    /// same convention.
    ///
    /// Edge cases (all exact, no saturation or clamping anywhere):
    /// * `i32::MIN > i32::MIN` → `false`; nothing is greater than `i32::MIN`
    ///   except strictly larger values, so `x.gt_bitmask(splat(i32::MIN))` is
    ///   set for every lane except those equal to `i32::MIN`.
    /// * `i32::MAX` as the threshold yields `0` — no `i32` exceeds it.
    /// * Negative operands compare as signed, *not* as bit patterns:
    ///   `-1 > 0` is `false` even though `0xFFFF_FFFF > 0` unsigned.
    ///
    /// AVX-512 lowers this to a single `VPCMPGTD` into a `__mmask16`, which
    /// *is* a `u16` — the packed bitmask is the hardware's native result, so
    /// there is no extraction step to elide.
    #[inline(always)]
    pub fn gt_bitmask(self, other: Self) -> u16 {
        // SAFETY: `Self` wraps a native `__m512i` and this impl block is
        // compiled only under the `avx512f` dispatch arm, the same guarantee
        // every other method on this type relies on.
        unsafe { _mm512_cmpgt_epi32_mask(self.0, other.0) }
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
    #[inline(always)]
    pub fn mask_blend(mask: u16, a: Self, b: Self) -> Self {
        // SAFETY: AVX-512F is compiled in on this arm; register-only op.
        Self(unsafe { _mm512_mask_blend_epi32(mask, a.0, b.0) })
    }

    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(unsafe { _mm512_min_epi32(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(unsafe { _mm512_max_epi32(self.0, other.0) })
    }

    /// Cast i32→f32 (equivalent to `portable_simd .cast::<f32>()`).
    #[inline(always)]
    pub fn cast_f32(self) -> F32x16 {
        F32x16(unsafe { _mm512_cvtepi32_ps(self.0) })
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
        // SAFETY: avx512f is compiled in on this arm; register-only ops (`vpmovsdw` ×2, then
        // the high half inserted into the upper 256 bits).
        I16x32(unsafe {
            _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm512_cvtsepi32_epi16(self.0)),
                _mm512_cvtsepi32_epi16(hi.0),
            )
        })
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
        // SAFETY: avx512f is compiled in on this arm; register-only ops. The exact result is
        // `bits 31..=62 of (a*b + 2^30)` as an i32 for both product signs (C++ truncating
        // division after the sign-dependent nudge equals a flooring shift by `+2^30`), taken from
        // `vpmuldq` on the even lanes directly and on the odd lanes after a 32-bit shift down;
        // only `MIN*MIN` (result 2^31) does not fit and is blended to `MAX`.
        Self(unsafe {
            let nudge = _mm512_set1_epi64(1 << 30);
            let even = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epi32(self.0, b.0), nudge), 31);
            let odd = _mm512_slli_epi64(
                _mm512_add_epi64(_mm512_mul_epi32(_mm512_srli_epi64(self.0, 32), _mm512_srli_epi64(b.0, 32)), nudge),
                1,
            );
            let r = _mm512_mask_blend_epi32(0xAAAA, even, odd);
            let min = _mm512_set1_epi32(i32::MIN);
            let ovf = _mm512_cmpeq_epi32_mask(self.0, min) & _mm512_cmpeq_epi32_mask(b.0, min);
            _mm512_mask_blend_epi32(ovf, r, _mm512_set1_epi32(i32::MAX))
        })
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
        // SAFETY: avx512f is compiled in on this arm; register-only ops. `vpsllvd`/`vpsravd`
        // define every shift count (counts above 31 give 0 / the sign), so a contract-violating
        // exponent yields an unspecified value, never UB.
        Self(unsafe {
            let one = _mm512_set1_epi32(1);
            let mask = _mm512_sub_epi32(_mm512_sllv_epi32(one, exponent.0), one);
            let rem = _mm512_and_si512(self.0, mask);
            let thr = _mm512_add_epi32(_mm512_srli_epi32(mask, 1), _mm512_srli_epi32(self.0, 31));
            let q = _mm512_srav_epi32(self.0, exponent.0);
            let up = _mm512_cmpgt_epi32_mask(rem, thr);
            _mm512_mask_add_epi32(q, up, q, one)
        })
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
        // SAFETY: avx512f is compiled in on this arm; register-only ops (`vpsllvd` wraps, like
        // the scalar `wrapping_mul(1 << left)`).
        let (xs, right) = unsafe {
            let zero = _mm512_setzero_si512();
            let left = _mm512_max_epi32(shift.0, zero);
            let right = _mm512_max_epi32(_mm512_sub_epi32(zero, shift.0), zero);
            (_mm512_sllv_epi32(self.0, left), right)
        };
        Self(xs)
            .saturating_rounding_doubling_high_mul(multiplier)
            .rounding_divide_by_pot(Self(right))
    }
}

impl_bin_op!(I32x16, Add, add, _mm512_add_epi32);
impl_bin_op!(I32x16, Sub, sub, _mm512_sub_epi32);
impl_assign_op!(I32x16, AddAssign, add_assign, _mm512_add_epi32);
impl_assign_op!(I32x16, SubAssign, sub_assign, _mm512_sub_epi32);

// i32 multiply: _mm512_mullo_epi32 (AVX-512F)
impl_bin_op!(I32x16, Mul, mul, _mm512_mullo_epi32);
impl_assign_op!(I32x16, MulAssign, mul_assign, _mm512_mullo_epi32);

// i32 divide: no SIMD instruction — array fallback
impl Div for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let a = self.to_array();
        let b = rhs.to_array();
        let mut c = [0i32; 16];
        for i in 0..16 {
            c[i] = a[i] / b[i];
        }
        Self::from_array(c)
    }
}

impl DivAssign for I32x16 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

// Bitwise
impl_bin_op!(I32x16, BitAnd, bitand, _mm512_and_si512);
impl_bin_op!(I32x16, BitXor, bitxor, _mm512_xor_si512);
impl_bin_op!(I32x16, BitOr, bitor, _mm512_or_si512);
impl_assign_op!(I32x16, BitAndAssign, bitand_assign, _mm512_and_si512);
impl_assign_op!(I32x16, BitXorAssign, bitxor_assign, _mm512_xor_si512);
impl_assign_op!(I32x16, BitOrAssign, bitor_assign, _mm512_or_si512);

impl Not for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        unsafe {
            let all_ones = _mm512_set1_epi32(-1);
            Self(_mm512_xor_si512(self.0, all_ones))
        }
    }
}

impl Neg for I32x16 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        unsafe { Self(_mm512_sub_epi32(_mm512_setzero_si512(), self.0)) }
    }
}

impl fmt::Debug for I32x16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "I32x16({:?})", self.to_array())
    }
}

impl PartialEq for I32x16 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// I64x8 — 8 × i64 in one AVX-512 register (__m512i)
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I64x8(pub __m512i);

impl I64x8 {
    pub const LANES: usize = 8;

    #[inline(always)]
    pub fn splat(v: i64) -> Self {
        Self(unsafe { _mm512_set1_epi64(v) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[i64]) -> Self {
        assert!(s.len() >= 8);
        Self(unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn from_array(arr: [i64; 8]) -> Self {
        Self(unsafe { _mm512_loadu_si512(arr.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [i64; 8] {
        let mut arr = [0i64; 8];
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr() as *mut _, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i64]) {
        assert!(s.len() >= 8);
        unsafe { _mm512_storeu_si512(s.as_mut_ptr() as *mut _, self.0) };
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> i64 {
        unsafe { _mm512_reduce_add_epi64(self.0) }
    }

    #[inline(always)]
    pub fn reduce_min(self) -> i64 {
        unsafe { _mm512_reduce_min_epi64(self.0) }
    }

    #[inline(always)]
    pub fn reduce_max(self) -> i64 {
        unsafe { _mm512_reduce_max_epi64(self.0) }
    }

    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(unsafe { _mm512_min_epi64(self.0, other.0) })
    }

    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(unsafe { _mm512_max_epi64(self.0, other.0) })
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        Self(unsafe { _mm512_abs_epi64(self.0) })
    }
}

impl_bin_op!(I64x8, Add, add, _mm512_add_epi64);
impl_bin_op!(I64x8, Sub, sub, _mm512_sub_epi64);
impl_assign_op!(I64x8, AddAssign, add_assign, _mm512_add_epi64);
impl_assign_op!(I64x8, SubAssign, sub_assign, _mm512_sub_epi64);

// i64 multiply: _mm512_mullo_epi64 (AVX-512DQ — available on all server CPUs)
impl Mul for I64x8 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        // Fallback: array-based multiply (AVX-512DQ _mm512_mullo_epi64 may
        // not be available on all targets)
        let a = self.to_array();
        let b = rhs.to_array();
        let mut c = [0i64; 8];
        for i in 0..8 {
            c[i] = a[i].wrapping_mul(b[i]);
        }
        Self::from_array(c)
    }
}

impl MulAssign for I64x8 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

// i64 divide: no SIMD instruction — array fallback
impl Div for I64x8 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let a = self.to_array();
        let b = rhs.to_array();
        let mut c = [0i64; 8];
        for i in 0..8 {
            c[i] = a[i] / b[i];
        }
        Self::from_array(c)
    }
}

impl DivAssign for I64x8 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

// Bitwise
impl_bin_op!(I64x8, BitAnd, bitand, _mm512_and_si512);
impl_bin_op!(I64x8, BitXor, bitxor, _mm512_xor_si512);
impl_bin_op!(I64x8, BitOr, bitor, _mm512_or_si512);
impl_assign_op!(I64x8, BitAndAssign, bitand_assign, _mm512_and_si512);
impl_assign_op!(I64x8, BitXorAssign, bitxor_assign, _mm512_xor_si512);
impl_assign_op!(I64x8, BitOrAssign, bitor_assign, _mm512_or_si512);

impl Not for I64x8 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        unsafe {
            let all_ones = _mm512_set1_epi64(-1);
            Self(_mm512_xor_si512(self.0, all_ones))
        }
    }
}

impl Neg for I64x8 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        unsafe { Self(_mm512_sub_epi64(_mm512_setzero_si512(), self.0)) }
    }
}

impl fmt::Debug for I64x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "I64x8({:?})", self.to_array())
    }
}

impl PartialEq for I64x8 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// U16x32 — 32 × u16 in one AVX-512 register (__m512i)
// Weighted blends, 16-bit accumulation, palette LUT with wider indices.
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U16x32(pub __m512i);

impl U16x32 {
    pub const LANES: usize = 32;

    #[inline(always)]
    pub fn splat(v: u16) -> Self {
        // SAFETY: AVX-512 set1 for 16-bit.
        Self(unsafe { _mm512_set1_epi16(v as i16) })
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { _mm512_setzero_si512() })
    }

    #[inline(always)]
    pub fn from_slice(s: &[u16]) -> Self {
        assert!(s.len() >= 32);
        // SAFETY: 32 × u16 = 64 bytes = one __m512i. Unaligned load.
        Self(unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn from_array(arr: [u16; 32]) -> Self {
        // SAFETY: same layout guarantee.
        Self(unsafe { _mm512_loadu_si512(arr.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [u16; 32] {
        let mut arr = [0u16; 32];
        // SAFETY: store 64 bytes into 32 × u16.
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr() as *mut _, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u16]) {
        assert!(s.len() >= 32);
        unsafe { _mm512_storeu_si512(s.as_mut_ptr() as *mut _, self.0) };
    }

    /// Widen lower 32 bytes of a U8x64 to 32 × u16 (zero-extend).
    #[inline(always)]
    pub fn from_u8x64_lo(v: U8x64) -> Self {
        // SAFETY: _mm512_cvtepu8_epi16 takes __m256i (lower half of __m512i).
        Self(unsafe {
            let lo = _mm512_castsi512_si256(v.0);
            _mm512_cvtepu8_epi16(lo)
        })
    }

    /// Widen upper 32 bytes of a U8x64 to 32 × u16 (zero-extend).
    #[inline(always)]
    pub fn from_u8x64_hi(v: U8x64) -> Self {
        // SAFETY: extract high 256 bits, then widen.
        Self(unsafe {
            let hi = _mm512_extracti64x4_epi64(v.0, 1);
            _mm512_cvtepu8_epi16(hi)
        })
    }

    /// Each lane clamped to 255 and narrowed to `u8`: bytes 0..32 come from
    /// `self`, bytes 32..64 from `other`, both in lane order.
    #[inline(always)]
    pub fn pack_saturate_u8(self, other: Self) -> U8x64 {
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only ops.
        // `cvtusepi16_epi8` narrows with unsigned saturation and keeps lane
        // order, unlike `packus_epi16`, which saturates as signed and
        // interleaves its two inputs per 128-bit lane.
        U8x64(unsafe {
            let lo = _mm512_cvtusepi16_epi8(self.0);
            let hi = _mm512_cvtusepi16_epi8(other.0);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        })
    }

    /// Shift right each 16-bit lane by immediate.
    #[inline(always)]
    pub fn shr(self, imm: u32) -> Self {
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only ops. A count of
        // 16 or more gives 0, which is what `srl_epi16` does with it.
        Self(unsafe { _mm512_srl_epi16(self.0, _mm_cvtsi64_si128(imm as i64)) })
    }

    /// Shift left each 16-bit lane by immediate.
    #[inline(always)]
    pub fn shl(self, imm: u32) -> Self {
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only ops. A count of
        // 16 or more gives 0, which is what `sll_epi16` does with it.
        Self(unsafe { _mm512_sll_epi16(self.0, _mm_cvtsi64_si128(imm as i64)) })
    }

    /// Multiply and keep low 16 bits (wrapping).
    #[inline(always)]
    pub fn mullo(self, other: Self) -> Self {
        // SAFETY: AVX-512BW multiply low 16.
        Self(unsafe { _mm512_mullo_epi16(self.0, other.0) })
    }

    /// Wrapping horizontal sum of all 32 lanes (the result wraps modulo
    /// 2^16, as every other backend's `U16x32::reduce_sum` does).
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// assert_eq!(U16x32::splat(3).reduce_sum(), 96);
    /// assert_eq!(U16x32::splat(u16::MAX).reduce_sum(), u16::MAX.wrapping_mul(32));
    /// ```
    #[inline(always)]
    pub fn reduce_sum(self) -> u16 {
        // SAFETY: AVX-512F/BW are present whenever this type is the exported
        // `U16x32` (the `avx512f` arm); register-only ops.
        unsafe {
            let lo = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(self.0));
            let hi = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(self.0));
            _mm512_reduce_add_epi32(_mm512_add_epi32(lo, hi)) as u16
        }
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
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only op.
        Self(unsafe { _mm512_min_epu16(self.0, other.0) })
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
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only op.
        Self(unsafe { _mm512_max_epu16(self.0, other.0) })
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
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only op.
        Self(unsafe { _mm512_adds_epu16(self.0, other.0) })
    }

    /// Per-lane subtraction clamped at 0.
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// assert_eq!(U16x32::splat(3).saturating_sub(U16x32::splat(5)).to_array(), [0u16; 32]);
    /// ```
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only op.
        Self(unsafe { _mm512_subs_epu16(self.0, other.0) })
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
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only op.
        unsafe { _mm512_cmpeq_epu16_mask(self.0, other.0) }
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
        // SAFETY: AVX-512BW (see `reduce_sum`); register-only op.
        unsafe { _mm512_cmpgt_epu16_mask(self.0, other.0) }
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
        // SAFETY: AVX-512BW (see `reduce_sum`); SSE4.1 is implied. Register-only ops.
        unsafe {
            let m = _mm256_min_epu16(_mm512_castsi512_si256(self.0), _mm512_extracti64x4_epi64::<1>(self.0));
            let m = _mm_min_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
            (_mm_cvtsi128_si32(_mm_minpos_epu16(m)) & 0xFFFF) as u16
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
        // max(x) == !min(!x).
        // SAFETY: AVX-512BW (see `reduce_sum`); SSE4.1 is implied. Register-only ops.
        unsafe {
            let m = _mm256_max_epu16(_mm512_castsi512_si256(self.0), _mm512_extracti64x4_epi64::<1>(self.0));
            let m = _mm_max_epu16(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
            !((_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(m, _mm_set1_epi32(-1)))) & 0xFFFF) as u16)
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
        // SAFETY: AVX-512F/BW (see `reduce_sum`); register-only ops.
        F32x16(unsafe { _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(self.0))) })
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
        // SAFETY: AVX-512F/BW (see `reduce_sum`); register-only ops.
        F32x16(unsafe { _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(self.0))) })
    }
}

impl U16x32 {
    /// Per-lane high half of the unsigned 16x16 product: `((a * b) >> 16) as u16` (`vpmulhuw`).
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::U16x32;
    /// let r = U16x32::splat(0x8000).mul_high(U16x32::splat(4)).to_array();
    /// assert_eq!(r, [2u16; 32]);
    /// ```
    #[inline(always)]
    pub fn mul_high(self, rhs: Self) -> Self {
        // SAFETY: avx512bw/avx512f is compiled in on this arm; register-only.
        Self(unsafe { _mm512_mulhi_epu16(self.0, rhs.0) })
    }
}

impl Default for U16x32 {
    #[inline(always)]
    fn default() -> Self {
        Self::zero()
    }
}

macro_rules! u16x32_bitop {
    ($tr:ident, $f:ident, $atr:ident, $af:ident, $intr:ident) => {
        impl $tr for U16x32 {
            type Output = Self;
            #[inline(always)]
            fn $f(self, rhs: Self) -> Self {
                // SAFETY: AVX-512F (see `U16x32::reduce_sum`); register-only op.
                Self(unsafe { $intr(self.0, rhs.0) })
            }
        }
        impl $atr for U16x32 {
            #[inline(always)]
            fn $af(&mut self, rhs: Self) {
                *self = $tr::$f(*self, rhs);
            }
        }
    };
}
u16x32_bitop!(BitAnd, bitand, BitAndAssign, bitand_assign, _mm512_and_si512);
u16x32_bitop!(BitOr, bitor, BitOrAssign, bitor_assign, _mm512_or_si512);
u16x32_bitop!(BitXor, bitxor, BitXorAssign, bitxor_assign, _mm512_xor_si512);

impl Not for U16x32 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        // SAFETY: AVX-512F (see `U16x32::reduce_sum`); register-only op.
        Self(unsafe { _mm512_xor_si512(self.0, _mm512_set1_epi32(-1)) })
    }
}

impl SubAssign for U16x32 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        // SAFETY: AVX-512BW (see `U16x32::reduce_sum`); register-only op.
        self.0 = unsafe { _mm512_sub_epi16(self.0, rhs.0) };
    }
}

impl Add for U16x32 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(unsafe { _mm512_add_epi16(self.0, rhs.0) })
    }
}
impl Sub for U16x32 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(unsafe { _mm512_sub_epi16(self.0, rhs.0) })
    }
}
impl AddAssign for U16x32 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm512_add_epi16(self.0, rhs.0) };
    }
}

impl fmt::Debug for U16x32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U16x32({:?})", self.to_array())
    }
}

impl PartialEq for U16x32 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// F32x8 fused multiply-add (256-bit __m256). `self.mul_add(a, b) = self*a + b`
// in a single rounding step via `_mm256_fmadd_ps` (FMA3). The 8-wide companion
// to the existing `F32x16::mul_add`; consumed by the PQ4-ADC FastScan flush
// (turbovec's AVX2 kernel) where the per-query `fa = v_scale*partial + fa`
// reduction needs an 8-wide FMA.
impl F32x8 {
    /// Fused multiply-add: `self * a + b`, single rounding (`_mm256_fmadd_ps`).
    ///
    /// # Examples
    /// ```ignore
    /// let a = F32x8::splat(0.5);
    /// let b = F32x8::splat(2.0);
    /// let c = F32x8::splat(1.0);
    /// assert_eq!(a.mul_add(b, c).to_array(), [2.0; 8]); // 0.5*2.0 + 1.0
    /// ```
    #[inline(always)]
    pub fn mul_add(self, a: Self, b: Self) -> Self {
        #[cfg(target_feature = "fma")]
        {
            // SAFETY: `_mm256_fmadd_ps` needs FMA3, which `cfg(target_feature
            // = "fma")` proves is enabled for this whole build, so every CPU
            // the binary may run on has it (`cpu_guard` checks at startup).
            Self(unsafe { _mm256_fmadd_ps(self.0, a.0, b.0) })
        }
        // AVX without FMA (the `simd_avx.rs` arm, e.g. Sandy Bridge): the exact
        // scalar FMA per lane (`simd_fma`), same single rounding as the FMA3 form.
        #[cfg(not(target_feature = "fma"))]
        {
            use crate::simd_fma::ExactFma;
            let (x, y, z) = (self.to_array(), a.to_array(), b.to_array());
            Self::from_array(core::array::from_fn(|i| x[i].exact_fma(y[i], z[i])))
        }
    }

    /// Lane-wise `self > other` as an 8-bit mask: bit `i` set iff
    /// `self[i] > other[i]` (ordered, non-signaling). `_mm256_cmp_ps::<_CMP_GT_OQ>`
    /// + `_mm256_movemask_ps`. The FastScan heap threshold-prune uses it to skip
    /// an 8-lane score chunk that holds no candidate above the current heap-min
    /// in a single instruction — the SIMD early-out the scalar `>hmin` scan loses.
    ///
    /// # Examples
    /// ```ignore
    /// let a = F32x8::from_array([3.0, 0.0, 5.0, 0.0, 3.0, 0.0, 5.0, 0.0]);
    /// let b = F32x8::splat(1.0);
    /// // lanes 0,2,4,6 are > 1.0 ⇒ bits 0,2,4,6 set = 0b0101_0101 = 0x55.
    /// assert_eq!(a.cmp_gt_mask(b), 0x55);
    /// ```
    #[inline(always)]
    pub fn cmp_gt_mask(self, other: Self) -> u32 {
        // SAFETY: AVX `vcmpps` + `vmovmskps`; available wherever this 256-bit
        // float type is (x86-64-v2+).
        unsafe { _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(self.0, other.0)) as u32 }
    }
}

// ============================================================================
// U32x16 — 16 × u32 in one AVX-512 register (__m512i)
// Used primarily for bit manipulation in transcendental functions (vml.rs).
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U32x16(pub __m512i);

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
    /// Full 64-bit product of the even u32 lanes (odd lanes ignored): lane k = `a[2k] * b[2k]` (`vpmuludq`).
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
        // SAFETY: avx512bw/avx512f is compiled in on this arm; register-only.
        U64x8(unsafe { _mm512_mul_epu32(self.0, rhs.0) })
    }
}

impl U32x16 {
    pub const LANES: usize = 16;

    #[inline(always)]
    pub fn splat(v: u32) -> Self {
        Self(unsafe { _mm512_set1_epi32(v as i32) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[u32]) -> Self {
        assert!(s.len() >= 16);
        Self(unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn from_array(arr: [u32; 16]) -> Self {
        Self(unsafe { _mm512_loadu_si512(arr.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [u32; 16] {
        let mut arr = [0u32; 16];
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr() as *mut _, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u32]) {
        assert!(s.len() >= 16);
        unsafe { _mm512_storeu_si512(s.as_mut_ptr() as *mut _, self.0) };
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> u32 {
        unsafe { _mm512_reduce_add_epi32(self.0) as u32 }
    }

    /// Lane-wise equality as a packed 16-bit bitmask.
    ///
    /// Bit `i` of the result is set iff `self.lane(i) == other.lane(i)`. Bit
    /// order is **LSB-first**: lane `0` occupies bit `0`. Same convention as
    /// [`I32x16::cmpge_zero_mask`] and [`I32x16::gt_bitmask`].
    ///
    /// Edge cases: equality is exact bitwise comparison over the full 32-bit
    /// range, so `u32::MAX` and `0` behave like any other value and there is
    /// no saturation, wrapping, or signedness question to resolve — an `i32`
    /// lane pattern compares identically if reinterpreted.
    ///
    /// AVX-512 lowers this to a single `VPCMPEQD` into a `__mmask16`, which
    /// *is* a `u16` — the packed bitmask is the hardware's native result.
    #[inline(always)]
    pub fn eq_bitmask(self, other: Self) -> u16 {
        // SAFETY: `Self` wraps a native `__m512i` and this impl block is
        // compiled only under the `avx512f` dispatch arm, the same guarantee
        // every other method on this type relies on.
        unsafe { _mm512_cmpeq_epu32_mask(self.0, other.0) }
    }

    /// Lane-wise left-rotate by `n` bits — the ARX rotate (matches
    /// `u32::rotate_left`), the third ChaCha20/BLAKE-family primitive alongside
    /// `Add` + `BitXor`. Single `VPROLVD` (AVX-512F variable rotate). The rotate
    /// amount in ARX ciphers is a public constant, never secret, so a runtime
    /// `n` carries no timing concern; LLVM folds a constant `n` to the immediate
    /// `VPROLD` form.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        // SAFETY: `_mm512_rolv_epi32` is AVX-512F; this whole module is gated to
        // an AVX-512F build. Reads only `self`, returns an owned register.
        Self(unsafe { _mm512_rolv_epi32(self.0, _mm512_set1_epi32(n as i32)) })
    }
}

impl_bin_op!(U32x16, Add, add, _mm512_add_epi32);
impl_bin_op!(U32x16, Sub, sub, _mm512_sub_epi32);
impl_bin_op!(U32x16, Mul, mul, _mm512_mullo_epi32);
impl_assign_op!(U32x16, AddAssign, add_assign, _mm512_add_epi32);

// Bitwise
impl_bin_op!(U32x16, BitAnd, bitand, _mm512_and_si512);
impl_bin_op!(U32x16, BitXor, bitxor, _mm512_xor_si512);
impl_bin_op!(U32x16, BitOr, bitor, _mm512_or_si512);

impl Not for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        unsafe {
            let all_ones = _mm512_set1_epi32(-1);
            Self(_mm512_xor_si512(self.0, all_ones))
        }
    }
}

// Shift operators for U32x16 (per-element variable shift)
impl Shr<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        Self(unsafe { _mm512_srlv_epi32(self.0, rhs.0) })
    }
}

impl Shl<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        Self(unsafe { _mm512_sllv_epi32(self.0, rhs.0) })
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

// ============================================================================
// U64x8 — 8 × u64 in one AVX-512 register (__m512i)
// Used primarily for bit manipulation in transcendental functions and HDC.
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct U64x8(pub __m512i);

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
        // SAFETY: avx512bw is compiled in on this arm; register-only.
        Self(unsafe {
            let kept = _mm512_maskz_mov_epi8(keep, a.0);
            _mm512_add_epi64(self.0, _mm512_sad_epu8(kept, _mm512_setzero_si512()))
        })
    }
}

impl U64x8 {
    pub const LANES: usize = 8;

    /// Lane-wise left-rotate by `n` bits — the u64 ARX rotate.
    ///
    /// **This is the crate's one earned intrinsic override.** The codegen
    /// oracle measured that a scalar u64 rotate loop does NOT vectorize, on
    /// three independent spellings: `u64::rotate_right(n)`, an explicit
    /// `(x >> n) | (x << (64 - n))` with a runtime amount, and the same with
    /// BLAKE2b's compile-time constants 32/24/16/63. All three came back
    /// 0 packed / one scalar `rorq` per lane — and LLVM folded two of the
    /// probes into byte-identical code, proving it declines the 64-bit
    /// *operation* rather than the rotate *idiom*. Contrast the u32 lane,
    /// where hand-written intrinsics LOSE to the optimizer
    /// (`.claude/knowledge/td-t22-asm-investigation.md`).
    ///
    /// `n` is taken mod 64; `n == 0` returns `self` unchanged, because
    /// `x >> 64` is UB on `u64` and `VPROLVQ`'s own count is taken mod 64.
    ///
    /// See `.claude/knowledge/crypto-lane-status.md` — BLAKE2b needs this,
    /// and argon2 needs BLAKE2b.
    #[inline(always)]
    pub fn rotate_left(self, n: u32) -> Self {
        let n = n % 64;
        if n == 0 {
            return self;
        }
        // SAFETY: `Self` is a native `__m512i`; this arm is compiled only
        // under the avx512f dispatch, the same guarantee every other method
        // on this type relies on.
        Self(unsafe { _mm512_rolv_epi64(self.0, _mm512_set1_epi64(n as i64)) })
    }

    /// Lane-wise right-rotate by `n` bits — BLAKE2b's rotation direction.
    ///
    /// `rotr(n) == rotl(64 - n)` exactly, since rotation is modular; this is
    /// a distinct method rather than a caller-side subtraction because
    /// BLAKE2b/argon2 are specified in terms of right rotation, and
    /// `VPRORVQ` is a single instruction in its own right.
    #[inline(always)]
    pub fn rotate_right(self, n: u32) -> Self {
        let n = n % 64;
        if n == 0 {
            return self;
        }
        // SAFETY: as `rotate_left` above.
        Self(unsafe { _mm512_rorv_epi64(self.0, _mm512_set1_epi64(n as i64)) })
    }

    /// Lane-wise `lo32(self) × lo32(rhs)` as an exact `u64` — the widening
    /// 32×32→64 multiply (`VPMULUDQ`). The high 32 bits of every input lane
    /// are ignored; the product cannot overflow, since `(2³²−1)² < 2⁶⁴`.
    ///
    /// This is the multiply in argon2's BlaMka G function,
    /// `a + b + 2·lo32(a)·lo32(b)`, and the limb multiply of radix-2²⁶
    /// Poly1305 and curve25519 field arithmetic.
    ///
    /// Written as the intrinsic rather than portable source on this tier: in
    /// BlaMka's add chain LLVM lowered the portable `(a as u32 as u64) *
    /// (b as u32 as u64)` to `VPMULLQ` (the full 64-bit multiply) instead of
    /// `VPMULUDQ` on x86-64-v4, although both operands are provably
    /// zero-extended.
    #[inline(always)]
    pub fn mul_lo32(self, rhs: Self) -> Self {
        // SAFETY: `Self` is a native `__m512i`; this arm is compiled only
        // under the avx512f dispatch. `_mm512_mul_epu32` reads the low 32 bits
        // of each 64-bit lane and writes the full 64-bit product.
        Self(unsafe { _mm512_mul_epu32(self.0, rhs.0) })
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
    /// 24 shuffles: 8 unpacks, then two rounds of 8 `vshufi64x2`.
    #[inline(always)]
    pub fn transpose8(rows: [Self; 8]) -> [Self; 8] {
        // SAFETY: `Self` is a native `__m512i` and this arm is compiled only
        // under the avx512f dispatch; every intrinsic below is a register op.
        unsafe {
            let r = rows.map(|v| v.0);
            // Stage 1: interleave lane pairs. t[2p] = (r[2p]_2k, r[2p+1]_2k) in
            // 128-bit chunk k; t[2p+1] the same for the odd lanes.
            let t = [
                _mm512_unpacklo_epi64(r[0], r[1]),
                _mm512_unpackhi_epi64(r[0], r[1]),
                _mm512_unpacklo_epi64(r[2], r[3]),
                _mm512_unpackhi_epi64(r[2], r[3]),
                _mm512_unpacklo_epi64(r[4], r[5]),
                _mm512_unpackhi_epi64(r[4], r[5]),
                _mm512_unpacklo_epi64(r[6], r[7]),
                _mm512_unpackhi_epi64(r[6], r[7]),
            ];
            // Stage 2: gather 128-bit chunks {0,1} and {2,3} of row pairs.
            let s = [
                _mm512_shuffle_i64x2::<0x44>(t[0], t[2]),
                _mm512_shuffle_i64x2::<0xEE>(t[0], t[2]),
                _mm512_shuffle_i64x2::<0x44>(t[4], t[6]),
                _mm512_shuffle_i64x2::<0xEE>(t[4], t[6]),
                _mm512_shuffle_i64x2::<0x44>(t[1], t[3]),
                _mm512_shuffle_i64x2::<0xEE>(t[1], t[3]),
                _mm512_shuffle_i64x2::<0x44>(t[5], t[7]),
                _mm512_shuffle_i64x2::<0xEE>(t[5], t[7]),
            ];
            // Stage 3: pick chunk k of all four row pairs -> column 2k / 2k+1.
            [
                Self(_mm512_shuffle_i64x2::<0x88>(s[0], s[2])),
                Self(_mm512_shuffle_i64x2::<0x88>(s[4], s[6])),
                Self(_mm512_shuffle_i64x2::<0xDD>(s[0], s[2])),
                Self(_mm512_shuffle_i64x2::<0xDD>(s[4], s[6])),
                Self(_mm512_shuffle_i64x2::<0x88>(s[1], s[3])),
                Self(_mm512_shuffle_i64x2::<0x88>(s[5], s[7])),
                Self(_mm512_shuffle_i64x2::<0xDD>(s[1], s[3])),
                Self(_mm512_shuffle_i64x2::<0xDD>(s[5], s[7])),
            ]
        }
    }

    #[inline(always)]
    pub fn splat(v: u64) -> Self {
        Self(unsafe { _mm512_set1_epi64(v as i64) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[u64]) -> Self {
        assert!(s.len() >= 8);
        Self(unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn from_array(arr: [u64; 8]) -> Self {
        Self(unsafe { _mm512_loadu_si512(arr.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [u64; 8] {
        let mut arr = [0u64; 8];
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr() as *mut _, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [u64]) {
        assert!(s.len() >= 8);
        unsafe { _mm512_storeu_si512(s.as_mut_ptr() as *mut _, self.0) };
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> u64 {
        unsafe { _mm512_reduce_add_epi64(self.0) as u64 }
    }

    /// Lane-wise equality comparison. Returns an 8-bit mask: bit `i` is set
    /// iff `self[i] == other[i]`.
    ///
    /// The mask is `u8`, not `u64`, because `U64x8` has exactly 8 lanes — one
    /// bit per lane (contrast `U8x64::cmpeq_mask` above, whose 64 lanes need
    /// a `u64` mask). Equality has no sign, so — unlike `cmpgt_mask` below —
    /// there is no unsigned/signed instruction choice to make here.
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u8 {
        // SAFETY: `Self` is a native `__m512i`; this arm is compiled only
        // under the avx512f dispatch, the same guarantee every other method
        // on this type relies on. `_mm512_cmpeq_epu64_mask` needs only
        // avx512f (not avx512bw/vl) for its 512-bit form.
        unsafe { _mm512_cmpeq_epu64_mask(self.0, other.0) }
    }

    /// Lane-wise **unsigned** greater-than comparison. Returns an 8-bit mask:
    /// bit `i` is set iff `self[i] > other[i]`, treating each full 64-bit
    /// lane as unsigned. Symmetric to `cmpeq_mask` above.
    ///
    /// This calls `_mm512_cmpgt_epu64_mask` (`epu64` — unsigned), never the
    /// signed `_mm512_cmpgt_epi64_mask` (`epi64`). A `u64` with the top bit
    /// set (`>= 1 << 63`) is *negative* under a signed 64-bit compare, so an
    /// `epi64` instruction would invert the answer for exactly that half of
    /// the `u64` domain. `U64x8` stores unsigned lanes by construction, so
    /// the unsigned comparison is the only one that matches the type.
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u8 {
        // SAFETY: as `cmpeq_mask` above — avx512f-only dispatch, stable
        // intrinsic. Unsigned compare via `_epu64`, never `_epi64`.
        unsafe { _mm512_cmpgt_epu64_mask(self.0, other.0) }
    }
}

impl_bin_op!(U64x8, Add, add, _mm512_add_epi64);
impl_bin_op!(U64x8, Sub, sub, _mm512_sub_epi64);
impl_assign_op!(U64x8, AddAssign, add_assign, _mm512_add_epi64);

// Bitwise
impl_bin_op!(U64x8, BitAnd, bitand, _mm512_and_si512);
impl_bin_op!(U64x8, BitXor, bitxor, _mm512_xor_si512);
impl_bin_op!(U64x8, BitOr, bitor, _mm512_or_si512);
impl_assign_op!(U64x8, BitAndAssign, bitand_assign, _mm512_and_si512);
impl_assign_op!(U64x8, BitXorAssign, bitxor_assign, _mm512_xor_si512);
impl_assign_op!(U64x8, BitOrAssign, bitor_assign, _mm512_or_si512);

impl Not for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        unsafe {
            let all_ones = _mm512_set1_epi64(-1);
            Self(_mm512_xor_si512(self.0, all_ones))
        }
    }
}

// Shift operators for U64x8 (per-element variable shift)
impl Shr<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        debug_assert!(rhs.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        Self(unsafe { _mm512_srlv_epi64(self.0, rhs.0) })
    }
}

impl Shl<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        debug_assert!(rhs.to_array().iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        Self(unsafe { _mm512_sllv_epi64(self.0, rhs.0) })
    }
}

impl fmt::Debug for U64x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "U64x8({:?})", self.to_array())
    }
}

impl PartialEq for U64x8 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// I8x64 — 64 × i8 in one AVX-512 register (__m512i)
// AVX-512BW: byte-level add/sub/min/max, 64-bit cmpgt mask.
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I8x64(pub __m512i);

impl I8x64 {
    pub const LANES: usize = 64;

    #[inline(always)]
    pub fn splat(v: i8) -> Self {
        Self(unsafe { _mm512_set1_epi8(v) })
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { _mm512_setzero_si512() })
    }

    #[inline(always)]
    pub fn from_slice(s: &[i8]) -> Self {
        assert!(s.len() >= 64);
        Self(unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn from_array(arr: [i8; 64]) -> Self {
        Self(unsafe { _mm512_loadu_si512(arr.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [i8; 64] {
        let mut arr = [0i8; 64];
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr() as *mut _, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i8]) {
        assert!(s.len() >= 64);
        unsafe { _mm512_storeu_si512(s.as_mut_ptr() as *mut _, self.0) };
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { _mm512_add_epi8(self.0, other.0) })
    }

    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { _mm512_sub_epi8(self.0, other.0) })
    }

    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { _mm512_min_epi8(self.0, other.0) })
    }

    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { _mm512_max_epi8(self.0, other.0) })
    }

    /// Compare-greater-than: returns 64-bit mask. Bit i set where self\[i\] > other\[i\].
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u64 {
        unsafe { _mm512_cmpgt_epi8_mask(self.0, other.0) }
    }
}

impl_bin_op!(I8x64, Add, add, _mm512_add_epi8);
impl_bin_op!(I8x64, Sub, sub, _mm512_sub_epi8);
impl_assign_op!(I8x64, AddAssign, add_assign, _mm512_add_epi8);
impl_assign_op!(I8x64, SubAssign, sub_assign, _mm512_sub_epi8);

impl fmt::Debug for I8x64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "I8x64({:?})", &self.to_array()[..])
    }
}
impl PartialEq for I8x64 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// I8x32 — 32 × i8 in one AVX2 register (__m256i)
// Lives here so consumers get unified import paths across tiers.
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I8x32(pub __m256i);

impl I8x32 {
    pub const LANES: usize = 32;

    #[inline(always)]
    pub fn splat(v: i8) -> Self {
        Self(unsafe { _mm256_set1_epi8(v) })
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { _mm256_setzero_si256() })
    }

    #[inline(always)]
    pub fn from_slice(s: &[i8]) -> Self {
        assert!(s.len() >= 32);
        Self(unsafe { _mm256_loadu_si256(s.as_ptr() as *const __m256i) })
    }

    #[inline(always)]
    pub fn from_array(arr: [i8; 32]) -> Self {
        Self(unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [i8; 32] {
        let mut arr = [0i8; 32];
        unsafe { _mm256_storeu_si256(arr.as_mut_ptr() as *mut __m256i, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i8]) {
        assert!(s.len() >= 32);
        unsafe { _mm256_storeu_si256(s.as_mut_ptr() as *mut __m256i, self.0) };
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { _mm256_add_epi8(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { _mm256_sub_epi8(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { _mm256_min_epi8(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { _mm256_max_epi8(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Compare-greater-than: returns 32-bit mask via packed-byte movemask.
    /// Bit i set where self\[i\] > other\[i\].
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u32 {
        unsafe { _mm256_movemask_epi8(_mm256_cmpgt_epi8(self.0, other.0)) as u32 }
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl Add for I8x32 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_add_epi8(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl Sub for I8x32 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_sub_epi8(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl AddAssign for I8x32 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_add_epi8(self.0, rhs.0) };
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl SubAssign for I8x32 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_sub_epi8(self.0, rhs.0) };
    }
}
impl fmt::Debug for I8x32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "I8x32({:?})", &self.to_array()[..])
    }
}
impl PartialEq for I8x32 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// I16x32 — 32 × i16 in one AVX-512 register (__m512i)
// AVX-512BW: 16-bit add/sub/min/max, 32-bit cmpgt mask.
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I16x32(pub __m512i);

impl I16x32 {
    pub const LANES: usize = 32;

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
        // SAFETY: AVX-512BW `vpmovsxbw` on the low 256 bits, as in `U16x32::from_u8x64_lo`.
        Self(unsafe { _mm512_cvtepi8_epi16(_mm512_castsi512_si256(v.0)) })
    }

    /// Bytes 32..64 of `v`, sign-extended to `i16`: lane `i` is `v[32 + i] as i16`. See
    /// [`Self::from_i8x64_lo`].
    #[inline(always)]
    pub fn from_i8x64_hi(v: I8x64) -> Self {
        // SAFETY: AVX-512BW; extract the high 256 bits, then `vpmovsxbw`.
        Self(unsafe { _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(v.0, 1)) })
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
        // SAFETY: avx512f + avx512bw are compiled in on this arm (the file already relies on
        // BW for its byte/word ops); register-only ops (`vpmovswb` ×2, then the insert).
        I8x64(unsafe {
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm512_cvtsepi16_epi8(self.0)), _mm512_cvtsepi16_epi8(hi.0))
        })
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
        // SAFETY: as in `narrow_saturating_i8`. `vpmovuswb` reads its lanes as unsigned, so
        // negative lanes are raised to 0 first.
        U8x64(unsafe {
            let z = _mm512_setzero_si512();
            let lo = _mm512_cvtusepi16_epi8(_mm512_max_epi16(self.0, z));
            let hi = _mm512_cvtusepi16_epi8(_mm512_max_epi16(hi.0, z));
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        })
    }

    #[inline(always)]
    pub fn splat(v: i16) -> Self {
        Self(unsafe { _mm512_set1_epi16(v) })
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { _mm512_setzero_si512() })
    }

    #[inline(always)]
    pub fn from_slice(s: &[i16]) -> Self {
        assert!(s.len() >= 32);
        Self(unsafe { _mm512_loadu_si512(s.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn from_array(arr: [i16; 32]) -> Self {
        Self(unsafe { _mm512_loadu_si512(arr.as_ptr() as *const _) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [i16; 32] {
        let mut arr = [0i16; 32];
        unsafe { _mm512_storeu_si512(arr.as_mut_ptr() as *mut _, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i16]) {
        assert!(s.len() >= 32);
        unsafe { _mm512_storeu_si512(s.as_mut_ptr() as *mut _, self.0) };
    }

    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { _mm512_add_epi16(self.0, other.0) })
    }

    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { _mm512_sub_epi16(self.0, other.0) })
    }

    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { _mm512_min_epi16(self.0, other.0) })
    }

    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { _mm512_max_epi16(self.0, other.0) })
    }

    /// Compare-greater-than: returns 32-bit mask. Bit i set where self\[i\] > other\[i\].
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u32 {
        unsafe { _mm512_cmpgt_epi16_mask(self.0, other.0) }
    }
}

impl I16x32 {
    /// Per-lane high half of the signed 16x16 product: `((a * b) >> 16) as i16` (arithmetic shift, `vpmulhw`).
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::simd::I16x32;
    /// let r = I16x32::splat(-32768).mul_high(I16x32::splat(2)).to_array();
    /// assert_eq!(r, [-1i16; 32]);
    /// ```
    #[inline(always)]
    pub fn mul_high(self, rhs: Self) -> Self {
        // SAFETY: avx512bw/avx512f is compiled in on this arm; register-only.
        Self(unsafe { _mm512_mulhi_epi16(self.0, rhs.0) })
    }
}

impl_bin_op!(I16x32, Add, add, _mm512_add_epi16);
impl_bin_op!(I16x32, Sub, sub, _mm512_sub_epi16);
impl_assign_op!(I16x32, AddAssign, add_assign, _mm512_add_epi16);
impl_assign_op!(I16x32, SubAssign, sub_assign, _mm512_sub_epi16);

impl fmt::Debug for I16x32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "I16x32({:?})", &self.to_array()[..])
    }
}
impl PartialEq for I16x32 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// I16x16 — 16 × i16 in one AVX2 register (__m256i)
// Lives here so consumers get unified import paths.
// ============================================================================

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I16x16(pub __m256i);

impl I16x16 {
    pub const LANES: usize = 16;

    #[inline(always)]
    pub fn splat(v: i16) -> Self {
        Self(unsafe { _mm256_set1_epi16(v) })
    }

    #[inline(always)]
    pub fn zero() -> Self {
        Self(unsafe { _mm256_setzero_si256() })
    }

    #[inline(always)]
    pub fn from_slice(s: &[i16]) -> Self {
        assert!(s.len() >= 16);
        Self(unsafe { _mm256_loadu_si256(s.as_ptr() as *const __m256i) })
    }

    #[inline(always)]
    pub fn from_array(arr: [i16; 16]) -> Self {
        Self(unsafe { _mm256_loadu_si256(arr.as_ptr() as *const __m256i) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [i16; 16] {
        let mut arr = [0i16; 16];
        unsafe { _mm256_storeu_si256(arr.as_mut_ptr() as *mut __m256i, self.0) };
        arr
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [i16]) {
        assert!(s.len() >= 16);
        unsafe { _mm256_storeu_si256(s.as_mut_ptr() as *mut __m256i, self.0) };
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(unsafe { _mm256_add_epi16(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(unsafe { _mm256_sub_epi16(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(unsafe { _mm256_min_epi16(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(unsafe { _mm256_max_epi16(self.0, other.0) })
    }

    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Compare-greater-than: returns 16-bit mask via packed-word movemask.
    /// Bit i set where self\[i\] > other\[i\].
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u16 {
        unsafe {
            // _mm256_cmpgt_epi16 produces 16-bit lanes of all-ones / all-zeros.
            // Pack to bytes (signed sat), then use movemask_epi8 — needs a
            // permute to undo the per-128-bit packing that packs_epi16 does.
            let cmp = _mm256_cmpgt_epi16(self.0, other.0);
            let packed = _mm256_packs_epi16(cmp, _mm256_setzero_si256());
            let perm = _mm256_permute4x64_epi64(packed, 0b0000_1000);
            let mask32 = _mm256_movemask_epi8(perm) as u32;
            (mask32 & 0xFFFF) as u16
        }
    }
}

#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl Add for I16x16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_add_epi16(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl Sub for I16x16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_sub_epi16(self.0, rhs.0) })
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl AddAssign for I16x16 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_add_epi16(self.0, rhs.0) };
    }
}
#[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
impl SubAssign for I16x16 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_sub_epi16(self.0, rhs.0) };
    }
}
impl fmt::Debug for I16x16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "I16x16({:?})", &self.to_array()[..])
    }
}
impl PartialEq for I16x16 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// AVX2 wrapper types — 256-bit (F32x8, F64x4)
// ============================================================================
// Same pattern as AVX-512 wrappers above. Used by simd_avx2.rs when
// compiling with --features avx2 --no-default-features.
// All intrinsics are stable std::arch::x86_64 (avx/avx2).

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct F32x8(pub __m256);

impl F32x8 {
    pub const LANES: usize = 8;

    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        Self(unsafe { _mm256_set1_ps(v) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[f32]) -> Self {
        assert!(s.len() >= 8);
        Self(unsafe { _mm256_loadu_ps(s.as_ptr()) })
    }

    #[inline(always)]
    pub fn from_array(a: [f32; 8]) -> Self {
        Self(unsafe { _mm256_loadu_ps(a.as_ptr()) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), self.0) };
        out
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [f32]) {
        assert!(s.len() >= 8);
        unsafe { _mm256_storeu_ps(s.as_mut_ptr(), self.0) };
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> f32 {
        unsafe {
            // Extract upper 128 and add to lower 128
            let hi = _mm256_extractf128_ps(self.0, 1);
            let lo = _mm256_castps256_ps128(self.0);
            let sum128 = _mm_add_ps(lo, hi);
            // Horizontal reduce 4 floats
            let hi64 = _mm_movehl_ps(sum128, sum128);
            let sum64 = _mm_add_ps(sum128, hi64);
            let hi32 = _mm_shuffle_ps(sum64, sum64, 0x55);
            let sum32 = _mm_add_ss(sum64, hi32);
            _mm_cvtss_f32(sum32)
        }
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        // Clear sign bit: AND with 0x7FFFFFFF
        unsafe {
            let mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFi32));
            Self(_mm256_and_ps(self.0, mask))
        }
    }

    /// Smallest lane, with the semantics of
    /// `iter().fold(f32::INFINITY, f32::min)`: NaN lanes are ignored and an
    /// all-NaN vector gives `f32::INFINITY`. Tree of NaN-ignoring `vminps`.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let v = F32x8::from_array([f32::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    /// assert_eq!(v.reduce_min(), 1.0);
    /// assert_eq!(F32x8::splat(f32::NAN).reduce_min(), f32::INFINITY);
    /// ```
    #[inline(always)]
    pub fn reduce_min(self) -> f32 {
        // SAFETY: AVX/SSE3/SSE4.1 register-only ops (x86 arms with AVX only).
        unsafe {
            #[inline(always)]
            unsafe fn nan_min(a: __m128, b: __m128) -> __m128 {
                _mm_blendv_ps(_mm_min_ps(a, b), a, _mm_cmpunord_ps(b, b))
            }
            let m4 = nan_min(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps(self.0, 1));
            let m2 = nan_min(m4, _mm_movehl_ps(m4, m4));
            let r = _mm_cvtss_f32(nan_min(m2, _mm_movehdup_ps(m2)));
            if r.is_nan() {
                f32::INFINITY
            } else {
                r
            }
        }
    }

    /// Largest lane, with the semantics of
    /// `iter().fold(f32::NEG_INFINITY, f32::max)`: NaN lanes are ignored and an
    /// all-NaN vector gives `f32::NEG_INFINITY`. Tree of NaN-ignoring `vmaxps`.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let v = F32x8::from_array([f32::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    /// assert_eq!(v.reduce_max(), 7.0);
    /// assert_eq!(F32x8::splat(f32::NAN).reduce_max(), f32::NEG_INFINITY);
    /// ```
    #[inline(always)]
    pub fn reduce_max(self) -> f32 {
        // SAFETY: AVX/SSE3/SSE4.1 register-only ops (x86 arms with AVX only).
        unsafe {
            #[inline(always)]
            unsafe fn nan_max(a: __m128, b: __m128) -> __m128 {
                _mm_blendv_ps(_mm_max_ps(a, b), a, _mm_cmpunord_ps(b, b))
            }
            let m4 = nan_max(_mm256_castps256_ps128(self.0), _mm256_extractf128_ps(self.0, 1));
            let m2 = nan_max(m4, _mm_movehl_ps(m4, m4));
            let r = _mm_cvtss_f32(nan_max(m2, _mm_movehdup_ps(m2)));
            if r.is_nan() {
                f32::NEG_INFINITY
            } else {
                r
            }
        }
    }

    /// Lane-wise minimum with `f32::min` NaN semantics: if exactly one lane is
    /// NaN the other lane is returned (NaN only if both are). Realized as
    /// `vminps` plus one unordered compare and one `vblendvps` that picks
    /// `self` where `other` is NaN (`vminps` alone would return `other`).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let a = F32x8::from_array([f32::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    /// let r = a.simd_min(F32x8::splat(1.0)).to_array();
    /// assert_eq!(r[0], 1.0); // NaN lane ignored, like f32::min
    /// ```
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        // SAFETY: AVX register-only ops (this type is only compiled into x86
        // arms with AVX).
        unsafe {
            let m = _mm256_min_ps(self.0, other.0);
            let other_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(other.0, other.0);
            Self(_mm256_blendv_ps(m, self.0, other_nan))
        }
    }

    /// Lane-wise maximum with `f32::max` NaN semantics: if exactly one lane is
    /// NaN the other lane is returned (NaN only if both are). Realized as
    /// `vmaxps` plus one unordered compare and one `vblendvps` that picks
    /// `self` where `other` is NaN (`vmaxps` alone would return `other`).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let a = F32x8::from_array([f32::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    /// let r = a.simd_max(F32x8::splat(1.0)).to_array();
    /// assert_eq!(r[0], 1.0); // NaN lane ignored, like f32::max
    /// ```
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        // SAFETY: AVX register-only ops (this type is only compiled into x86
        // arms with AVX).
        unsafe {
            let m = _mm256_max_ps(self.0, other.0);
            let other_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(other.0, other.0);
            Self(_mm256_blendv_ps(m, self.0, other_nan))
        }
    }

    /// `self.simd_max(lo).simd_min(hi)`.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let c = F32x8::splat(5.0).simd_clamp(F32x8::splat(0.0), F32x8::splat(1.0));
    /// assert_eq!(c.to_array(), [1.0; 8]);
    /// ```
    #[inline(always)]
    pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
        self.simd_max(lo).simd_min(hi)
    }

    /// Lane-wise square root, `vsqrtps` (correctly rounded).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert_eq!(F32x8::splat(9.0).sqrt().to_array(), [3.0; 8]);
    /// ```
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        // SAFETY: AVX register-only op.
        Self(unsafe { _mm256_sqrt_ps(self.0) })
    }

    /// Round to nearest, ties to even (`vroundps` imm 0x08, like the AVX-512
    /// `roundscale` and the NEON/wasm nearest).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let r = F32x8::from_array([0.5, 1.5, 2.5, -0.5, -1.5, 2.4, 2.6, -2.6]).round();
    /// assert_eq!(r.to_array(), [0.0, 2.0, 2.0, -0.0, -2.0, 2.0, 3.0, -3.0]);
    /// ```
    #[inline(always)]
    pub fn round(self) -> Self {
        // SAFETY: AVX register-only op.
        Self(unsafe { _mm256_round_ps::<0x08>(self.0) })
    }

    /// Round toward negative infinity (`vroundps` imm 0x09).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert_eq!(F32x8::splat(-1.5).floor().to_array(), [-2.0; 8]);
    /// ```
    #[inline(always)]
    pub fn floor(self) -> Self {
        // SAFETY: AVX register-only op.
        Self(unsafe { _mm256_round_ps::<0x09>(self.0) })
    }

    /// The raw IEEE-754 bits of each lane.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert_eq!(F32x8::splat(1.0).to_bits().to_array(), [0x3F80_0000; 8]);
    /// ```
    #[inline(always)]
    pub fn to_bits(self) -> U32x8 {
        let mut out = [0u32; 8];
        // SAFETY: `out` is 32 writable bytes; `storeu` has no alignment need.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), _mm256_castps_si256(self.0)) };
        U32x8::from_array(out)
    }

    /// Reinterprets raw IEEE-754 bits as lanes (inverse of `to_bits`).
    ///
    /// ```
    /// use ndarray::simd::{F32x8, U32x8};
    /// assert_eq!(F32x8::from_bits(U32x8::splat(0x4000_0000)).to_array(), [2.0; 8]);
    /// ```
    #[inline(always)]
    pub fn from_bits(bits: U32x8) -> Self {
        let a = bits.to_array();
        // SAFETY: `a` is 32 readable bytes; `loadu` has no alignment need.
        Self(unsafe { _mm256_castsi256_ps(_mm256_loadu_si256(a.as_ptr().cast::<__m256i>())) })
    }

    /// Lane-wise `==` (ordered: NaN compares unequal).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert!(F32x8::splat(1.0).simd_eq(F32x8::splat(1.0)).all());
    /// assert!(F32x8::splat(f32::NAN).simd_eq(F32x8::splat(f32::NAN)).none());
    /// ```
    #[inline(always)]
    pub fn simd_eq(self, other: Self) -> F32Mask8 {
        // SAFETY: AVX register-only op.
        F32Mask8(unsafe { _mm256_cmp_ps::<_CMP_EQ_OQ>(self.0, other.0) })
    }

    /// Lane-wise `!=` (unordered: a NaN lane compares unequal).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert!(F32x8::splat(f32::NAN).simd_ne(F32x8::splat(f32::NAN)).all());
    /// ```
    #[inline(always)]
    pub fn simd_ne(self, other: Self) -> F32Mask8 {
        // SAFETY: AVX register-only op.
        F32Mask8(unsafe { _mm256_cmp_ps::<_CMP_NEQ_UQ>(self.0, other.0) })
    }

    /// Lane-wise `<` (ordered: false on NaN).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let m = F32x8::from_array([0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0]).simd_lt(F32x8::splat(1.0));
    /// assert_eq!(m.to_bitmask(), 0b0101_0101);
    /// ```
    #[inline(always)]
    pub fn simd_lt(self, other: Self) -> F32Mask8 {
        // SAFETY: AVX register-only op.
        F32Mask8(unsafe { _mm256_cmp_ps::<_CMP_LT_OS>(self.0, other.0) })
    }

    /// Lane-wise `<=` (ordered: false on NaN).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert!(F32x8::splat(1.0).simd_le(F32x8::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn simd_le(self, other: Self) -> F32Mask8 {
        // SAFETY: AVX register-only op.
        F32Mask8(unsafe { _mm256_cmp_ps::<_CMP_LE_OS>(self.0, other.0) })
    }

    /// Lane-wise `>` (ordered: false on NaN).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert!(F32x8::splat(2.0).simd_gt(F32x8::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn simd_gt(self, other: Self) -> F32Mask8 {
        other.simd_lt(self)
    }

    /// Lane-wise `>=` (ordered: false on NaN).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert!(F32x8::splat(1.0).simd_ge(F32x8::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn simd_ge(self, other: Self) -> F32Mask8 {
        other.simd_le(self)
    }
}

impl F32x8 {
    /// Lane-wise NaN test: a lane is set iff it is NaN (`x != x`, unordered).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let mut a = [1.0; 8];
    /// a[1] = f32::NAN;
    /// assert_eq!(F32x8::from_array(a).is_nan().to_bitmask(), 0b10);
    /// ```
    #[inline(always)]
    pub fn is_nan(self) -> F32Mask8 {
        self.simd_ne(self)
    }

    /// Lane-wise finite test: set iff the lane is neither NaN nor +-Inf
    /// (`|x| < INFINITY`, ordered, so false for NaN).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let mut a = [1.0; 8];
    /// a[0] = f32::INFINITY;
    /// a[1] = f32::NAN;
    /// assert_eq!(F32x8::from_array(a).is_finite().to_bitmask(), 0b1111_1100);
    /// ```
    #[inline(always)]
    pub fn is_finite(self) -> F32Mask8 {
        self.abs().simd_lt(F32x8::splat(f32::INFINITY))
    }

    /// Lane-wise infinity test: set iff the lane is +Inf or -Inf.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let mut a = [1.0; 8];
    /// a[0] = f32::INFINITY;
    /// a[1] = f32::NEG_INFINITY;
    /// a[2] = f32::NAN;
    /// assert_eq!(F32x8::from_array(a).is_infinite().to_bitmask(), 0b011);
    /// ```
    #[inline(always)]
    pub fn is_infinite(self) -> F32Mask8 {
        self.abs().simd_eq(F32x8::splat(f32::INFINITY))
    }

    /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and +-0).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert_eq!(F32x8::splat(3.0).copysign(F32x8::splat(-0.0)).to_array(), [-3.0; 8]);
    /// ```
    #[inline(always)]
    pub fn copysign(self, sign: Self) -> Self {
        // SAFETY: AVX register-only ops.
        unsafe {
            let m = _mm256_set1_ps(-0.0);
            Self(_mm256_or_ps(_mm256_andnot_ps(m, self.0), _mm256_and_ps(m, sign.0)))
        }
    }

    /// Exact reciprocal: `1.0 / self` (IEEE division, correctly rounded).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert_eq!(F32x8::splat(4.0).recip().to_array(), [0.25; 8]);
    /// ```
    #[inline(always)]
    pub fn recip(self) -> Self {
        F32x8::splat(1.0) / self
    }
}

impl Add for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_add_ps(self.0, rhs.0) })
    }
}

impl AddAssign for F32x8 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_add_ps(self.0, rhs.0) };
    }
}

impl Mul for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_mul_ps(self.0, rhs.0) })
    }
}

impl MulAssign for F32x8 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_mul_ps(self.0, rhs.0) };
    }
}

impl Sub for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_sub_ps(self.0, rhs.0) })
    }
}

impl SubAssign for F32x8 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_sub_ps(self.0, rhs.0) };
    }
}

impl Div for F32x8 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_div_ps(self.0, rhs.0) })
    }
}

impl DivAssign for F32x8 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_div_ps(self.0, rhs.0) };
    }
}

impl fmt::Debug for F32x8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F32x8({:?})", self.to_array())
    }
}

impl PartialEq for F32x8 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// --- F64x4 (AVX2: 4 × f64) ---

#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct F64x4(pub __m256d);

impl F64x4 {
    pub const LANES: usize = 4;

    #[inline(always)]
    pub fn splat(v: f64) -> Self {
        Self(unsafe { _mm256_set1_pd(v) })
    }

    #[inline(always)]
    pub fn from_slice(s: &[f64]) -> Self {
        assert!(s.len() >= 4);
        Self(unsafe { _mm256_loadu_pd(s.as_ptr()) })
    }

    #[inline(always)]
    pub fn from_array(a: [f64; 4]) -> Self {
        Self(unsafe { _mm256_loadu_pd(a.as_ptr()) })
    }

    #[inline(always)]
    pub fn to_array(self) -> [f64; 4] {
        let mut out = [0.0f64; 4];
        unsafe { _mm256_storeu_pd(out.as_mut_ptr(), self.0) };
        out
    }

    #[inline(always)]
    pub fn copy_to_slice(self, s: &mut [f64]) {
        assert!(s.len() >= 4);
        unsafe { _mm256_storeu_pd(s.as_mut_ptr(), self.0) };
    }

    #[inline(always)]
    pub fn reduce_sum(self) -> f64 {
        unsafe {
            let hi = _mm256_extractf128_pd(self.0, 1);
            let lo = _mm256_castpd256_pd128(self.0);
            let sum128 = _mm_add_pd(lo, hi);
            let hi64 = _mm_unpackhi_pd(sum128, sum128);
            let sum64 = _mm_add_sd(sum128, hi64);
            _mm_cvtsd_f64(sum64)
        }
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        unsafe {
            let mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFFi64));
            Self(_mm256_and_pd(self.0, mask))
        }
    }

    /// Fused multiply-add: `self * b + c`, single rounding (`_mm256_fmadd_pd`).
    #[inline(always)]
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        #[cfg(target_feature = "fma")]
        {
            // SAFETY: `_mm256_fmadd_pd` needs FMA3, which `cfg(target_feature
            // = "fma")` proves is enabled for this whole build.
            Self(unsafe { _mm256_fmadd_pd(self.0, b.0, c.0) })
        }
        // AVX without FMA: the exact scalar FMA per lane, one rounding.
        #[cfg(not(target_feature = "fma"))]
        {
            use crate::simd_fma::ExactFma;
            let (x, y, z) = (self.to_array(), b.to_array(), c.to_array());
            Self::from_array(core::array::from_fn(|i| x[i].exact_fma(y[i], z[i])))
        }
    }

    /// Smallest lane, with the semantics of
    /// `iter().fold(f64::INFINITY, f64::min)`: NaN lanes are ignored and an
    /// all-NaN vector gives `f64::INFINITY`. Tree of NaN-ignoring `vminpd`.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let v = F64x4::from_array([f64::NAN, 1.0, 2.0, 3.0]);
    /// assert_eq!(v.reduce_min(), 1.0);
    /// assert_eq!(F64x4::splat(f64::NAN).reduce_min(), f64::INFINITY);
    /// ```
    #[inline(always)]
    pub fn reduce_min(self) -> f64 {
        // SAFETY: AVX/SSE4.1 register-only ops (x86 arms with AVX only).
        unsafe {
            #[inline(always)]
            unsafe fn nan_min(a: __m128d, b: __m128d) -> __m128d {
                _mm_blendv_pd(_mm_min_pd(a, b), a, _mm_cmpunord_pd(b, b))
            }
            let m2 = nan_min(_mm256_castpd256_pd128(self.0), _mm256_extractf128_pd(self.0, 1));
            let r = _mm_cvtsd_f64(nan_min(m2, _mm_unpackhi_pd(m2, m2)));
            if r.is_nan() {
                f64::INFINITY
            } else {
                r
            }
        }
    }

    /// Largest lane, with the semantics of
    /// `iter().fold(f64::NEG_INFINITY, f64::max)`: NaN lanes are ignored and an
    /// all-NaN vector gives `f64::NEG_INFINITY`. Tree of NaN-ignoring `vmaxpd`.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let v = F64x4::from_array([f64::NAN, 1.0, 2.0, 3.0]);
    /// assert_eq!(v.reduce_max(), 3.0);
    /// assert_eq!(F64x4::splat(f64::NAN).reduce_max(), f64::NEG_INFINITY);
    /// ```
    #[inline(always)]
    pub fn reduce_max(self) -> f64 {
        // SAFETY: AVX/SSE4.1 register-only ops (x86 arms with AVX only).
        unsafe {
            #[inline(always)]
            unsafe fn nan_max(a: __m128d, b: __m128d) -> __m128d {
                _mm_blendv_pd(_mm_max_pd(a, b), a, _mm_cmpunord_pd(b, b))
            }
            let m2 = nan_max(_mm256_castpd256_pd128(self.0), _mm256_extractf128_pd(self.0, 1));
            let r = _mm_cvtsd_f64(nan_max(m2, _mm_unpackhi_pd(m2, m2)));
            if r.is_nan() {
                f64::NEG_INFINITY
            } else {
                r
            }
        }
    }

    /// Lane-wise minimum with `f64::min` NaN semantics: if exactly one lane is
    /// NaN the other lane is returned (NaN only if both are). Realized as
    /// `vminpd` plus one unordered compare and one `vblendvpd` that picks
    /// `self` where `other` is NaN (`vminpd` alone would return `other`).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let a = F64x4::from_array([f64::NAN, 1.0, 2.0, 3.0]);
    /// let r = a.simd_min(F64x4::splat(1.0)).to_array();
    /// assert_eq!(r[0], 1.0); // NaN lane ignored, like f64::min
    /// ```
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        // SAFETY: AVX register-only ops (this type is only compiled into x86
        // arms with AVX).
        unsafe {
            let m = _mm256_min_pd(self.0, other.0);
            let other_nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(other.0, other.0);
            Self(_mm256_blendv_pd(m, self.0, other_nan))
        }
    }

    /// Lane-wise maximum with `f64::max` NaN semantics: if exactly one lane is
    /// NaN the other lane is returned (NaN only if both are). Realized as
    /// `vmaxpd` plus one unordered compare and one `vblendvpd` that picks
    /// `self` where `other` is NaN (`vmaxpd` alone would return `other`).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let a = F64x4::from_array([f64::NAN, 1.0, 2.0, 3.0]);
    /// let r = a.simd_max(F64x4::splat(1.0)).to_array();
    /// assert_eq!(r[0], 1.0); // NaN lane ignored, like f64::max
    /// ```
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        // SAFETY: AVX register-only ops (this type is only compiled into x86
        // arms with AVX).
        unsafe {
            let m = _mm256_max_pd(self.0, other.0);
            let other_nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(other.0, other.0);
            Self(_mm256_blendv_pd(m, self.0, other_nan))
        }
    }

    /// `self.simd_max(lo).simd_min(hi)`.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let c = F64x4::splat(-5.0).simd_clamp(F64x4::splat(0.0), F64x4::splat(1.0));
    /// assert_eq!(c.to_array(), [0.0; 4]);
    /// ```
    #[inline(always)]
    pub fn simd_clamp(self, lo: Self, hi: Self) -> Self {
        self.simd_max(lo).simd_min(hi)
    }

    /// Lane-wise square root, `vsqrtpd` (correctly rounded).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::splat(16.0).sqrt().to_array(), [4.0; 4]);
    /// ```
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        // SAFETY: AVX register-only op.
        Self(unsafe { _mm256_sqrt_pd(self.0) })
    }

    /// Round to nearest, ties to even (`vroundpd` imm 0x08).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::from_array([0.5, 1.5, 2.5, -2.5]).round().to_array(), [0.0, 2.0, 2.0, -2.0]);
    /// ```
    #[inline(always)]
    pub fn round(self) -> Self {
        // SAFETY: AVX register-only op.
        Self(unsafe { _mm256_round_pd::<0x08>(self.0) })
    }

    /// Round toward negative infinity (`vroundpd` imm 0x09).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::splat(2.7).floor().to_array(), [2.0; 4]);
    /// ```
    #[inline(always)]
    pub fn floor(self) -> Self {
        // SAFETY: AVX register-only op.
        Self(unsafe { _mm256_round_pd::<0x09>(self.0) })
    }

    /// The raw IEEE-754 bits of each lane.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::splat(1.0).to_bits().to_array(), [0x3FF0_0000_0000_0000; 4]);
    /// ```
    #[inline(always)]
    pub fn to_bits(self) -> U64x4 {
        let mut out = [0u64; 4];
        // SAFETY: `out` is 32 writable bytes; `storeu` has no alignment need.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), _mm256_castpd_si256(self.0)) };
        U64x4::from_array(out)
    }

    /// Reinterprets raw IEEE-754 bits as lanes (inverse of `to_bits`).
    ///
    /// ```
    /// use ndarray::simd::{F64x4, U64x4};
    /// assert_eq!(F64x4::from_bits(U64x4::splat(0x4000_0000_0000_0000)).to_array(), [2.0; 4]);
    /// ```
    #[inline(always)]
    pub fn from_bits(bits: U64x4) -> Self {
        let a = bits.to_array();
        // SAFETY: `a` is 32 readable bytes; `loadu` has no alignment need.
        Self(unsafe { _mm256_castsi256_pd(_mm256_loadu_si256(a.as_ptr().cast::<__m256i>())) })
    }

    /// Lane-wise `==` (ordered: NaN compares unequal).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert!(F64x4::splat(1.0).simd_eq(F64x4::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn simd_eq(self, other: Self) -> F64Mask4 {
        // SAFETY: AVX register-only op.
        F64Mask4(unsafe { _mm256_cmp_pd::<_CMP_EQ_OQ>(self.0, other.0) })
    }

    /// Lane-wise `!=` (unordered: a NaN lane compares unequal).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert!(F64x4::splat(f64::NAN).simd_ne(F64x4::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn simd_ne(self, other: Self) -> F64Mask4 {
        // SAFETY: AVX register-only op.
        F64Mask4(unsafe { _mm256_cmp_pd::<_CMP_NEQ_UQ>(self.0, other.0) })
    }

    /// Lane-wise `<` (ordered: false on NaN).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let m = F64x4::from_array([0.0, 2.0, 0.0, f64::NAN]).simd_lt(F64x4::splat(1.0));
    /// assert_eq!(m.to_bitmask(), 0b0101);
    /// ```
    #[inline(always)]
    pub fn simd_lt(self, other: Self) -> F64Mask4 {
        // SAFETY: AVX register-only op.
        F64Mask4(unsafe { _mm256_cmp_pd::<_CMP_LT_OS>(self.0, other.0) })
    }

    /// Lane-wise `<=` (ordered: false on NaN).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert!(F64x4::splat(1.0).simd_le(F64x4::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn simd_le(self, other: Self) -> F64Mask4 {
        // SAFETY: AVX register-only op.
        F64Mask4(unsafe { _mm256_cmp_pd::<_CMP_LE_OS>(self.0, other.0) })
    }

    /// Lane-wise `>` (ordered: false on NaN).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert!(F64x4::splat(2.0).simd_gt(F64x4::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn simd_gt(self, other: Self) -> F64Mask4 {
        other.simd_lt(self)
    }

    /// Lane-wise `>=` (ordered: false on NaN).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert!(F64x4::splat(1.0).simd_ge(F64x4::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn simd_ge(self, other: Self) -> F64Mask4 {
        other.simd_le(self)
    }
}

impl F64x4 {
    /// Lane-wise NaN test: a lane is set iff it is NaN (`x != x`, unordered).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let mut a = [1.0; 4];
    /// a[1] = f64::NAN;
    /// assert_eq!(F64x4::from_array(a).is_nan().to_bitmask(), 0b10);
    /// ```
    #[inline(always)]
    pub fn is_nan(self) -> F64Mask4 {
        self.simd_ne(self)
    }

    /// Lane-wise finite test: set iff the lane is neither NaN nor +-Inf
    /// (`|x| < INFINITY`, ordered, so false for NaN).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let mut a = [1.0; 4];
    /// a[0] = f64::INFINITY;
    /// a[1] = f64::NAN;
    /// assert_eq!(F64x4::from_array(a).is_finite().to_bitmask(), 0b1100);
    /// ```
    #[inline(always)]
    pub fn is_finite(self) -> F64Mask4 {
        self.abs().simd_lt(F64x4::splat(f64::INFINITY))
    }

    /// Lane-wise infinity test: set iff the lane is +Inf or -Inf.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let mut a = [1.0; 4];
    /// a[0] = f64::INFINITY;
    /// a[1] = f64::NEG_INFINITY;
    /// a[2] = f64::NAN;
    /// assert_eq!(F64x4::from_array(a).is_infinite().to_bitmask(), 0b011);
    /// ```
    #[inline(always)]
    pub fn is_infinite(self) -> F64Mask4 {
        self.abs().simd_eq(F64x4::splat(f64::INFINITY))
    }

    /// Magnitude bits of `self`, sign bit of `sign` (bit-exact, also for NaN and +-0).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::splat(3.0).copysign(F64x4::splat(-0.0)).to_array(), [-3.0; 4]);
    /// ```
    #[inline(always)]
    pub fn copysign(self, sign: Self) -> Self {
        // SAFETY: AVX register-only ops.
        unsafe {
            let m = _mm256_set1_pd(-0.0);
            Self(_mm256_or_pd(_mm256_andnot_pd(m, self.0), _mm256_and_pd(m, sign.0)))
        }
    }

    /// Exact reciprocal: `1.0 / self` (IEEE division, correctly rounded).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::splat(4.0).recip().to_array(), [0.25; 4]);
    /// ```
    #[inline(always)]
    pub fn recip(self) -> Self {
        F64x4::splat(1.0) / self
    }
}

impl Add for F64x4 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_add_pd(self.0, rhs.0) })
    }
}

impl AddAssign for F64x4 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_add_pd(self.0, rhs.0) };
    }
}

impl Mul for F64x4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_mul_pd(self.0, rhs.0) })
    }
}

impl MulAssign for F64x4 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_mul_pd(self.0, rhs.0) };
    }
}

impl Sub for F64x4 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_sub_pd(self.0, rhs.0) })
    }
}

impl SubAssign for F64x4 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_sub_pd(self.0, rhs.0) };
    }
}

impl Div for F64x4 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(unsafe { _mm256_div_pd(self.0, rhs.0) })
    }
}

impl DivAssign for F64x4 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        self.0 = unsafe { _mm256_div_pd(self.0, rhs.0) };
    }
}

impl fmt::Debug for F64x4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F64x4({:?})", self.to_array())
    }
}

impl PartialEq for F64x4 {
    fn eq(&self, other: &Self) -> bool {
        self.to_array() == other.to_array()
    }
}

// ============================================================================
// F32Mask8 / F64Mask4 — 256-bit compare results as full-width lane masks
// ============================================================================
//
// Every lane is all-ones (true) or all-zeros (false), the natural output of
// `vcmpps`/`vcmppd`. `select` is then one `vblendv`, `to_bitmask` one
// `vmovmsk`, and the AND/OR/XOR are one float-domain logic op each. All of
// these are AVX1, so the same code serves the AVX-512, AVX2 and AVX arms
// (on AVX-512VL LLVM may keep the result in a k-register). The AVX2
// `F32Mask16`/`F64Mask8` are pairs of these.

/// Lane mask produced by `F32x8` comparisons (one all-ones/all-zeros lane per `f32`).
///
/// ```
/// use ndarray::simd::F32x8;
/// let x = F32x8::from_array([1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0]);
/// let small = x.simd_lt(F32x8::splat(4.5));
/// assert_eq!(small.to_bitmask(), 0b0101_0101);
/// assert_eq!(small.select(x, F32x8::splat(0.0)).reduce_sum(), 10.0);
/// ```
#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct F32Mask8(pub(crate) __m256);

impl F32Mask8 {
    /// Bit `i` is lane `i` (`vmovmskps`).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert_eq!(F32x8::splat(1.0).simd_lt(F32x8::splat(2.0)).to_bitmask(), 0xFF);
    /// ```
    #[inline(always)]
    pub fn to_bitmask(self) -> u8 {
        // SAFETY: AVX register-only op; the result has only the low 8 bits set.
        unsafe { _mm256_movemask_ps(self.0) as u8 }
    }

    /// Lane `i` is set iff bit `i` of `bits` is set.
    ///
    /// Each bit is ANDed into the exponent field of its lane (bit `i` →
    /// `2^i << 23`), so a set bit leaves a normal, non-zero float and a clear
    /// bit leaves `+0.0`; `vcmpps NEQ 0` turns that into the lane mask. No
    /// shuffle, no table, and nothing denormal (so DAZ cannot flip a lane).
    ///
    /// ```
    /// use ndarray::simd::{F32Mask8, F32x8};
    /// let m = F32Mask8::from_bitmask(0b1000_0001);
    /// assert_eq!(m.to_bitmask(), 0b1000_0001);
    /// let v = m.select(F32x8::splat(1.0), F32x8::splat(0.0)).to_array();
    /// assert_eq!(v, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    /// ```
    #[inline(always)]
    pub fn from_bitmask(bits: u8) -> Self {
        // SAFETY: AVX register-only ops.
        unsafe {
            let broadcast = _mm256_castsi256_ps(_mm256_set1_epi32(i32::from(bits) << 23));
            let lane_bit = _mm256_castsi256_ps(_mm256_setr_epi32(
                1 << 23,
                2 << 23,
                4 << 23,
                8 << 23,
                16 << 23,
                32 << 23,
                64 << 23,
                128 << 23,
            ));
            Self(_mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_and_ps(broadcast, lane_bit), _mm256_setzero_ps()))
        }
    }

    /// Lane-wise `if mask { true_val } else { false_val }` (`vblendvps`).
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// let m = F32x8::splat(1.0).simd_lt(F32x8::splat(2.0));
    /// assert_eq!(m.select(F32x8::splat(3.0), F32x8::splat(4.0)).to_array(), [3.0; 8]);
    /// ```
    #[inline(always)]
    pub fn select(self, true_val: F32x8, false_val: F32x8) -> F32x8 {
        // SAFETY: AVX register-only op.
        F32x8(unsafe { _mm256_blendv_ps(false_val.0, true_val.0, self.0) })
    }

    /// `true` if at least one lane is set.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert!(F32x8::splat(1.0).simd_lt(F32x8::splat(2.0)).any());
    /// ```
    #[inline(always)]
    pub fn any(self) -> bool {
        self.to_bitmask() != 0
    }

    /// `true` if every lane is set.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert!(F32x8::splat(1.0).simd_le(F32x8::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn all(self) -> bool {
        self.to_bitmask() == 0xFF
    }

    /// `true` if no lane is set — the early-exit test of a masked loop.
    ///
    /// ```
    /// use ndarray::simd::F32x8;
    /// assert!(F32x8::splat(3.0).simd_lt(F32x8::splat(2.0)).none());
    /// ```
    #[inline(always)]
    pub fn none(self) -> bool {
        self.to_bitmask() == 0
    }
}

/// Lane mask produced by `F64x4` comparisons (one all-ones/all-zeros lane per `f64`).
///
/// ```
/// use ndarray::simd::F64x4;
/// let x = F64x4::from_array([1.0, 5.0, 2.0, 6.0]);
/// let m = x.simd_lt(F64x4::splat(4.5));
/// assert_eq!(m.to_bitmask(), 0b0101);
/// assert_eq!(m.select(x, F64x4::splat(0.0)).reduce_sum(), 3.0);
/// ```
#[derive(Copy, Clone, Debug)]
#[repr(transparent)]
pub struct F64Mask4(pub(crate) __m256d);

impl F64Mask4 {
    /// Bit `i` is lane `i` (`vmovmskpd`).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert_eq!(F64x4::splat(1.0).simd_lt(F64x4::splat(2.0)).to_bitmask(), 0xF);
    /// ```
    #[inline(always)]
    pub fn to_bitmask(self) -> u8 {
        // SAFETY: AVX register-only op; the result has only the low 4 bits set.
        unsafe { _mm256_movemask_pd(self.0) as u8 }
    }

    /// Lane `i` is set iff bit `i` of `bits` is set; bits 4..8 are ignored.
    /// Same construction as `F32Mask8::from_bitmask` (bit `i` → `2^i << 52`).
    ///
    /// ```
    /// use ndarray::simd::{F64Mask4, F64x4};
    /// let m = F64Mask4::from_bitmask(0b1001);
    /// assert_eq!(m.to_bitmask(), 0b1001);
    /// assert_eq!(m.select(F64x4::splat(1.0), F64x4::splat(0.0)).to_array(), [1.0, 0.0, 0.0, 1.0]);
    /// ```
    #[inline(always)]
    pub fn from_bitmask(bits: u8) -> Self {
        // SAFETY: AVX register-only ops.
        unsafe {
            let broadcast = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::from(bits) << 52));
            let lane_bit = _mm256_castsi256_pd(_mm256_setr_epi64x(1 << 52, 2 << 52, 4 << 52, 8 << 52));
            Self(_mm256_cmp_pd::<_CMP_NEQ_UQ>(_mm256_and_pd(broadcast, lane_bit), _mm256_setzero_pd()))
        }
    }

    /// Lane-wise `if mask { true_val } else { false_val }` (`vblendvpd`).
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// let m = F64x4::splat(1.0).simd_lt(F64x4::splat(2.0));
    /// assert_eq!(m.select(F64x4::splat(3.0), F64x4::splat(4.0)).to_array(), [3.0; 4]);
    /// ```
    #[inline(always)]
    pub fn select(self, true_val: F64x4, false_val: F64x4) -> F64x4 {
        // SAFETY: AVX register-only op.
        F64x4(unsafe { _mm256_blendv_pd(false_val.0, true_val.0, self.0) })
    }

    /// `true` if at least one lane is set.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert!(F64x4::splat(1.0).simd_lt(F64x4::splat(2.0)).any());
    /// ```
    #[inline(always)]
    pub fn any(self) -> bool {
        self.to_bitmask() != 0
    }

    /// `true` if every lane is set.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert!(F64x4::splat(1.0).simd_le(F64x4::splat(1.0)).all());
    /// ```
    #[inline(always)]
    pub fn all(self) -> bool {
        self.to_bitmask() == 0xF
    }

    /// `true` if no lane is set.
    ///
    /// ```
    /// use ndarray::simd::F64x4;
    /// assert!(F64x4::splat(3.0).simd_lt(F64x4::splat(2.0)).none());
    /// ```
    #[inline(always)]
    pub fn none(self) -> bool {
        self.to_bitmask() == 0
    }
}

macro_rules! impl_vector_mask_logic {
    ($mask:ident, $and:ident, $or:ident, $xor:ident, $ones:expr) => {
        impl BitAnd for $mask {
            type Output = Self;
            /// Lane-wise AND.
            #[inline(always)]
            fn bitand(self, rhs: Self) -> Self {
                // SAFETY: AVX register-only op.
                Self(unsafe { $and(self.0, rhs.0) })
            }
        }
        impl BitOr for $mask {
            type Output = Self;
            /// Lane-wise OR.
            #[inline(always)]
            fn bitor(self, rhs: Self) -> Self {
                // SAFETY: AVX register-only op.
                Self(unsafe { $or(self.0, rhs.0) })
            }
        }
        impl BitXor for $mask {
            type Output = Self;
            /// Lane-wise XOR.
            #[inline(always)]
            fn bitxor(self, rhs: Self) -> Self {
                // SAFETY: AVX register-only op.
                Self(unsafe { $xor(self.0, rhs.0) })
            }
        }
        impl Not for $mask {
            type Output = Self;
            /// Lane-wise NOT (XOR with all-ones).
            #[inline(always)]
            fn not(self) -> Self {
                // SAFETY: AVX register-only ops.
                Self(unsafe { $xor(self.0, $ones) })
            }
        }
    };
}
impl_vector_mask_logic!(
    F32Mask8,
    _mm256_and_ps,
    _mm256_or_ps,
    _mm256_xor_ps,
    _mm256_castsi256_ps(_mm256_set1_epi32(-1))
);
impl_vector_mask_logic!(
    F64Mask4,
    _mm256_and_pd,
    _mm256_or_pd,
    _mm256_xor_pd,
    _mm256_castsi256_pd(_mm256_set1_epi64x(-1))
);

// ============================================================================
// Type aliases — lowercase names matching portable_simd convention
// ============================================================================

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

// AVX2 aliases (256-bit)
#[allow(non_camel_case_types)]
pub type f32x8 = F32x8;
#[allow(non_camel_case_types)]
pub type f64x4 = F64x4;

// I8/I16 SIMD aliases
#[allow(non_camel_case_types)]
pub type i8x64 = I8x64;
#[allow(non_camel_case_types)]
pub type i8x32 = I8x32;
#[allow(non_camel_case_types)]
pub type i16x32 = I16x32;
#[allow(non_camel_case_types)]
pub type i16x16 = I16x16;

// 256-bit int lanes — added 2026-05-20 missing-lanes sweep. These types
// don't have native `__m256i` wrappers in this module yet; re-exported
// from `simd_avx2.rs` (where they live as scalar-storage polyfills via
// the `avx2_int_type!` macro) so the v4 dispatch arm in `simd.rs` can
// surface them through `crate::simd::*` with the same names the v3 arm
// uses. Native AVX2 `__m256i` upgrades for these are TD-SIMD-3.
pub use crate::simd_avx2::{i32x8, i64x4, u16x16, u32x8, u64x4, I32x8, I64x4, U16x16, U32x8, U64x4};

// ============================================================================
// W1a SIMD primitives — AVX-512 backend
// ============================================================================
//
// Five new primitives per `.claude/knowledge/vertical-simd-consumer-contract.md`.
// These live in the AVX-512 backend file and are the "real-intrinsic" tier where
// applicable.  When AVX-512 doesn't provide a narrower type natively (I8x16,
// U16x8, U8x8), we define minimal scalar-storage wrappers so the cross-arch API
// is uniform.
//
// Types NEW to this backend (polyfill wrappers):
//   I8x16  — 16 × i8, scalar storage (no native __m128i wrapping is necessary
//             to match the API; AVX-512 native I8x64 is wider and the consumer
//             only needs the 16-lane primitive here).
//   U16x8  — 8 × u16, scalar storage polyfill.
//   U8x8   — 8 × u8, scalar storage polyfill.

// ─── I8x16 (scalar-storage polyfill for the AVX-512 backend) ─────────────────

/// 16-lane `i8` vector.  On the AVX-512 backend this is a scalar-storage
/// polyfill (no native 128-bit intrinsic wrapper is needed for the W1a API
/// surface); on NEON it is backed by `int8x16_t`.
///
/// Edge cases and lane layout are identical across backends; only performance
/// differs.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone, PartialEq)]
#[repr(align(16))]
pub struct I8x16(pub [i8; 16]);

#[cfg(target_arch = "x86_64")]
impl I8x16 {
    pub const LANES: usize = 16;

    /// Broadcast a single `i8` value to all 16 lanes.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = I8x16::splat(3);
    /// assert!(v.to_array().iter().all(|&x| x == 3));
    /// ```
    #[inline(always)]
    pub fn splat(v: i8) -> Self {
        Self([v; 16])
    }

    /// Load 16 lanes from a slice (at least 16 elements required).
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

    /// All 16 lanes set to `0`.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::I8x16;
    /// assert_eq!(I8x16::zero().to_array(), [0i8; 16]);
    /// ```
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0i8; 16])
    }

    /// Lane-wise **wrapping** addition (matches NEON `vaddq_s8`).
    ///
    /// Overflow wraps: `i8::MAX + 1 == i8::MIN`. Not saturating.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::I8x16;
    /// let r = I8x16::splat(i8::MAX).add(I8x16::splat(1));
    /// assert_eq!(r.to_array(), [i8::MIN; 16]);
    /// ```
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].wrapping_add(other.0[i])))
    }

    /// Lane-wise **wrapping** subtraction (matches NEON `vsubq_s8`).
    ///
    /// Overflow wraps: `i8::MIN - 1 == i8::MAX`. Not saturating.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::I8x16;
    /// let r = I8x16::splat(i8::MIN).sub(I8x16::splat(1));
    /// assert_eq!(r.to_array(), [i8::MAX; 16]);
    /// ```
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].wrapping_sub(other.0[i])))
    }

    /// Lane-wise signed minimum (matches NEON `vminq_s8`).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::I8x16;
    /// let r = I8x16::splat(-5).min(I8x16::splat(3));
    /// assert_eq!(r.to_array(), [-5i8; 16]);
    /// ```
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].min(other.0[i])))
    }

    /// Lane-wise signed maximum (matches NEON `vmaxq_s8`).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::I8x16;
    /// let r = I8x16::splat(-5).max(I8x16::splat(3));
    /// assert_eq!(r.to_array(), [3i8; 16]);
    /// ```
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].max(other.0[i])))
    }

    // ── W1a-#1: from_i4_packed_u64 + lane_i8 ────────────────────────────────

    /// Unpack 16 signed i4 nibbles from a `u64` into 16 sign-extended `i8` lanes.
    ///
    /// Nibble layout: `lane[i] = sign_extend_i4((packed >> (4*i)) & 0xf)`.
    /// Values `0x0..=0x7` map to `0..=7`; values `0x8..=0xf` map to `-8..=-1`.
    ///
    /// On the x86_64 backend this is a scalar polyfill (no AVX-512 intrinsic path
    /// here since the spec shows multiple equivalent approaches and the NEON
    /// path is the primary SIMD path for narrow unpacking).
    ///
    /// # Example
    /// ```rust,ignore
    /// // All nibbles == 0x0 → all lanes == 0
    /// let z = I8x16::from_i4_packed_u64(0);
    /// assert_eq!(z.lane_i8::<0>(), 0);
    /// // Nibble 0xf → -1
    /// let neg = I8x16::from_i4_packed_u64(0xffff_ffff_ffff_ffff);
    /// assert_eq!(neg.lane_i8::<0>(), -1);
    /// // Nibble 0x8 → -8
    /// let min4 = I8x16::from_i4_packed_u64(0x8888_8888_8888_8888);
    /// assert_eq!(min4.lane_i8::<0>(), -8);
    /// ```
    #[inline(always)]
    pub fn from_i4_packed_u64(packed: u64) -> Self {
        let mut lanes = [0i8; 16];
        for i in 0..16 {
            let nibble = ((packed >> (4 * i)) & 0xf) as i8;
            // Sign-extend: if bit 3 is set the value is negative
            lanes[i] = if nibble > 7 { nibble - 16 } else { nibble };
        }
        Self(lanes)
    }

    /// Extract lane `N` as an `i8` (const-generic, checked at compile time).
    ///
    /// `N` must be in `0..16`; this is enforced by the array index.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = I8x16::from_array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16i8]);
    /// assert_eq!(v.lane_i8::<0>(), 1);
    /// assert_eq!(v.lane_i8::<15>(), 16);
    /// ```
    #[inline(always)]
    pub fn lane_i8<const N: usize>(self) -> i8 {
        self.0[N]
    }

    // ── W1a-#2: saturating_abs ────────────────────────────────────────────────

    /// Lane-wise saturating absolute value.
    ///
    /// `saturating_abs(i8::MIN) == i8::MAX` (127), unlike the hardware VPABSB
    /// which returns `i8::MIN` (−128) for the minimum value because +128 does
    /// not fit in `i8`.  On AVX-512 this is corrected with `_mm512_min_epu8`
    /// (VPMINUB) per the VPABSB correction in the consumer contract.  This
    /// x86_64 polyfill delegates to `i8::saturating_abs` on the scalar path.
    ///
    /// All lanes are independently saturated.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = I8x16::splat(i8::MIN);
    /// assert!(v.saturating_abs().to_array().iter().all(|&x| x == i8::MAX));
    /// ```
    #[inline(always)]
    pub fn saturating_abs(self) -> Self {
        // SSSE3 (`_mm_abs_epi8`) is not in the x86_64 baseline, and this file
        // compiles for every x86_64 build. With SSSE3 compiled in (the default
        // `target-cpu=native` on any host since 2006, `config-v3`, `config-v4`)
        // the intrinsic path runs; otherwise the scalar loop does, so no build
        // of this method can SIGILL. Both give identical results.
        #[cfg(target_feature = "ssse3")]
        {
            // SAFETY: SSSE3 is enabled at compile time (`cfg` above), so the
            // whole build already assumes it; `_mm_min_epu8` is SSE2, which is
            // baseline. The unaligned load/store match the `[i8; 16]` storage.
            // VPABSB returns 0x80 for `i8::MIN` (the bit pattern of +128,
            // which does not fit in i8); VPMINUB then clamps 0x80 (= 128
            // unsigned) down to 0x7f (= 127 = `i8::MAX`), producing the
            // saturating result bare VPABSB cannot — per the consumer
            // contract's VPABSB correction.
            use core::arch::x86_64::*;
            unsafe {
                let v = _mm_loadu_si128(self.0.as_ptr() as *const __m128i);
                let clamped = _mm_min_epu8(_mm_abs_epi8(v), _mm_set1_epi8(0x7f_u8 as i8));
                let mut o = [0i8; 16];
                _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, clamped);
                Self(o)
            }
        }
        #[cfg(not(target_feature = "ssse3"))]
        {
            Self(core::array::from_fn(|i| self.0[i].saturating_abs()))
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl core::fmt::Debug for I8x16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "I8x16({:?})", &self.0[..])
    }
}

// ─── U8x16 (scalar-storage polyfill for the AVX-512 backend) ─────────────────

/// 16-lane `u8` vector.  On the AVX-512 backend this is a scalar-storage
/// polyfill; on NEON it is backed by `uint8x16_t`.
///
/// Edge cases and lane layout are identical across backends; only performance
/// differs.  `add`/`sub` wrap on overflow, `min`/`max` are unsigned.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone, PartialEq)]
#[repr(align(16))]
pub struct U8x16(pub [u8; 16]);

#[cfg(target_arch = "x86_64")]
impl U8x16 {
    pub const LANES: usize = 16;

    /// Broadcast a single `u8` value to all 16 lanes.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::U8x16;
    /// let v = U8x16::splat(3);
    /// assert!(v.to_array().iter().all(|&x| x == 3));
    /// ```
    #[inline(always)]
    pub fn splat(v: u8) -> Self {
        Self([v; 16])
    }

    /// All 16 lanes set to `0`.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::U8x16;
    /// assert_eq!(U8x16::zero().to_array(), [0u8; 16]);
    /// ```
    #[inline(always)]
    pub fn zero() -> Self {
        Self([0u8; 16])
    }

    /// Load 16 lanes from the first 16 elements of a slice (at least 16
    /// elements required; panics otherwise).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::U8x16;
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
    /// use ndarray::simd::U8x16;
    /// let a = [7u8; 16];
    /// assert_eq!(U8x16::from_array(a).to_array(), a);
    /// ```
    #[inline(always)]
    pub fn from_array(arr: [u8; 16]) -> Self {
        Self(arr)
    }

    /// Extract all 16 lanes as an array.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::U8x16;
    /// assert_eq!(U8x16::splat(9).to_array(), [9u8; 16]);
    /// ```
    #[inline(always)]
    pub fn to_array(self) -> [u8; 16] {
        self.0
    }

    /// Copy lanes into the first 16 elements of a slice (at least 16
    /// elements required; panics otherwise).
    ///
    /// # Example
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
        s[..16].copy_from_slice(&self.0);
    }

    /// Lane-wise **wrapping** addition (matches NEON `vaddq_u8`).
    ///
    /// Overflow wraps: `255 + 1 == 0`. Not saturating.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::U8x16;
    /// let r = U8x16::splat(255).add(U8x16::splat(1));
    /// assert_eq!(r.to_array(), [0u8; 16]);
    /// ```
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].wrapping_add(other.0[i])))
    }

    /// Lane-wise **wrapping** subtraction (matches NEON `vsubq_u8`).
    ///
    /// Underflow wraps: `0 - 1 == 255`. Not saturating.
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::U8x16;
    /// let r = U8x16::zero().sub(U8x16::splat(1));
    /// assert_eq!(r.to_array(), [255u8; 16]);
    /// ```
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].wrapping_sub(other.0[i])))
    }

    /// Lane-wise unsigned minimum (matches NEON `vminq_u8`).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::U8x16;
    /// let r = U8x16::splat(200).min(U8x16::splat(3));
    /// assert_eq!(r.to_array(), [3u8; 16]);
    /// ```
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].min(other.0[i])))
    }

    /// Lane-wise unsigned maximum (matches NEON `vmaxq_u8`).
    ///
    /// # Example
    /// ```rust,ignore
    /// use ndarray::simd::U8x16;
    /// let r = U8x16::splat(200).max(U8x16::splat(3));
    /// assert_eq!(r.to_array(), [200u8; 16]);
    /// ```
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i].max(other.0[i])))
    }
}

#[cfg(target_arch = "x86_64")]
impl core::fmt::Debug for U8x16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "U8x16({:?})", &self.0[..])
    }
}

// ─── U8x8 (scalar-storage polyfill for AVX-512 backend) ──────────────────────

/// 8-lane `u8` vector.  Scalar-storage polyfill used by `palette_lookup_u8x8`.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone, PartialEq)]
#[repr(align(8))]
pub struct U8x8(pub [u8; 8]);

#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
impl core::fmt::Debug for U8x8 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "U8x8({:?})", &self.0[..])
    }
}

// ─── U16x8 (scalar-storage polyfill for AVX-512 backend) ─────────────────────

/// 8-lane `u16` vector.  On the NEON backend this is backed by `uint16x8_t`; on
/// x86_64 (both AVX-512 and AVX2) it is a scalar-storage polyfill with the same
/// API.
///
/// The W1a gather primitive is defined as a method on this type.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone, PartialEq)]
#[repr(align(16))]
pub struct U16x8(pub [u16; 8]);

#[cfg(target_arch = "x86_64")]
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

    // ── W1a-#3: gather_u16 ───────────────────────────────────────────────────

    /// Gather 8 `u16` values from `table` at the indices given by `self`.
    ///
    /// In debug builds, panics if any index is `>= table.len()`.
    /// In release builds, falls through to a scalar loop using `get()` so
    /// out-of-range indices return `0` safely instead of reading past the
    /// slice end.
    ///
    /// On x86_64 this is a scalar-loop polyfill (real AVX2 gather via
    /// `_mm256_i32gather_epi32` + downcast is tracked as a follow-up
    /// optimisation; the scalar path is the correctness anchor per the
    /// contract).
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
        // Bounds validation: debug panics, release falls back to safe get()
        #[cfg(debug_assertions)]
        for &i in &idx {
            assert!(
                (i as usize) < table.len(),
                "gather_u16: index {} out of bounds (table.len() = {})",
                i,
                table.len()
            );
        }
        let mut out = [0u16; 8];
        for k in 0..8 {
            // SAFETY: in debug we already panicked above; in release `get`
            // returns None for OOB and we fall back to 0.
            out[k] = table.get(idx[k] as usize).copied().unwrap_or(0);
        }
        Self(out)
    }

    /// Extract lane `k` as a `u16` (for use in gather loops).
    #[inline(always)]
    pub fn lane(self, k: usize) -> u16 {
        self.0[k]
    }
}

#[cfg(target_arch = "x86_64")]
impl core::fmt::Debug for U16x8 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "U16x8({:?})", &self.0[..])
    }
}

// ─── W1a-#3: palette_lookup_u8x8 (AVX-512 backend) ───────────────────────────

/// Look up 8 bytes from a `u8` LUT by `u16` indices.
///
/// Convenience wrapper over `U16x8::gather_u16`: widens each index to u16,
/// reads the byte at that position in `lut`, and returns an 8-lane `U8x8`.
///
/// Bounds: panics in debug if any index `>= lut.len()`; returns 0 safely in
/// release for out-of-range indices.
///
/// # Example
/// ```rust,ignore
/// let lut: Vec<u8> = (0..256).map(|x| x as u8).collect();
/// let idx = U16x8::from_array([0, 1, 127, 128, 254, 255, 10, 20]);
/// let result = palette_lookup_u8x8(idx, &lut);
/// assert_eq!(result.to_array(), [0, 1, 127, 128, 254, 255, 10, 20]);
/// ```
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn palette_lookup_u8x8(idx_v: U16x8, lut: &[u8]) -> U8x8 {
    let idx = idx_v.to_array();
    #[cfg(debug_assertions)]
    for &i in &idx {
        assert!((i as usize) < lut.len(), "palette_lookup_u8x8: index {} OOB (lut.len() = {})", i, lut.len());
    }
    let mut out = [0u8; 8];
    for k in 0..8 {
        out[k] = lut.get(idx[k] as usize).copied().unwrap_or(0);
    }
    U8x8(out)
}

// ─── W1a-#2: I8x32::saturating_abs (AVX-512 backend) ─────────────────────────
//
// The AVX-512 I8x32 type lives in this file (backed by `__m256i`).
// We add saturating_abs using the VPABSB correction from the spec:
//   1. _mm256_abs_epi8  (VPABSB on AVX2) gives raw abs; returns 0x80 for 0x80.
//   2. _mm256_min_epu8  (VPMINUB) clamps 0x80 → 0x7f.

impl I8x32 {
    #[cfg(not(all(target_feature = "avx", not(target_feature = "avx2"))))]
    /// Lane-wise saturating absolute value.
    ///
    /// `saturating_abs(i8::MIN) == i8::MAX` (127).  Uses the VPABSB +
    /// VPMINUB correction because VPABSB alone returns `i8::MIN` for the
    /// minimum lane value (the bit-pattern of +128 does not fit in `i8`).
    ///
    /// All 32 lanes are independently saturated.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = I8x32::splat(i8::MIN);
    /// assert!(v.saturating_abs().to_array().iter().all(|&x| x == i8::MAX));
    /// let v2 = I8x32::from_array([-1i8; 32]);
    /// assert!(v2.saturating_abs().to_array().iter().all(|&x| x == 1));
    /// ```
    #[inline(always)]
    pub fn saturating_abs(self) -> Self {
        // SAFETY: _mm256_abs_epi8 (VPABSB) and _mm256_min_epu8 are AVX2
        // intrinsics. There is no `#[target_feature]` annotation on any caller
        // (an earlier version of this comment claimed one), and this file
        // compiles for every x86_64 build, so AVX2 at run time is the caller's
        // obligation — the same footing as every other `I8x32` method, which
        // all use `_mm256_*` (see `U64x8::avx2_halves` in simd_avx2.rs). The
        // raw_abs result for 0x80 is 0x80 (bit-pattern +128); VPMINUB then
        // clamps it to 0x7f.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let raw_abs = core::arch::x86_64::_mm256_abs_epi8(self.0);
            // VPMINUB: unsigned-byte minimum. 0x80 unsigned = 128 > 0x7f = 127
            // so min(0x80, 0x7f) = 0x7f.  All values < 0x80 pass through.
            let clamped =
                core::arch::x86_64::_mm256_min_epu8(raw_abs, core::arch::x86_64::_mm256_set1_epi8(0x7f_u8 as i8));
            I8x32(clamped)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            // Scalar fallback (unreachable in practice for AVX-512 builds)
            let mut o = [0i8; 32];
            let arr = self.to_array();
            for i in 0..32 {
                o[i] = arr[i].saturating_abs();
            }
            I8x32::from_array(o)
        }
    }
}

// ─── W1a-#5: U64x8::popcnt / xor_popcount (AVX-512 backend) ──────────────────

impl U64x8 {
    /// Lane-wise population count (number of set bits) for each of the 8
    /// `u64` lanes.  Each result lane holds a value in `0..=64`.
    ///
    /// On AVX-512 with `avx512vpopcntdq` the native `_mm512_popcnt_epi64`
    /// instruction is used.  Without that extension (or when compiling for
    /// the scalar polyfill path) a Mula-style byte-LUT via VPSHUFB is used,
    /// or the scalar `u64::count_ones` fused loop.
    ///
    /// # Example
    /// ```rust,ignore
    /// let v = U64x8::splat(u64::MAX);  // all bits set → 64 per lane
    /// let p = v.popcnt();
    /// assert!(p.to_array().iter().all(|&x| x == 64));
    /// let z = U64x8::splat(0);
    /// assert!(z.popcnt().to_array().iter().all(|&x| x == 0));
    /// ```
    #[inline(always)]
    pub fn popcnt(self) -> Self {
        // UNVERIFIED: _mm512_popcnt_epi64 requires `avx512vpopcntdq`; the
        // cfg guard below selects it only when that feature is enabled at
        // compile time.  On Sapphire Rapids + Zen4 it should be available.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512vpopcntdq"))]
        {
            // SAFETY: avx512vpopcntdq is enabled at compile time (cfg guard).
            // _mm512_popcnt_epi64 is a stable intrinsic from std::arch::x86_64.
            // UNVERIFIED: exact Rust stable version this intrinsic landed in —
            // believed to be 1.72 but not confirmed against 1.94.
            unsafe {
                let result = core::arch::x86_64::_mm512_popcnt_epi64(self.0);
                U64x8(result)
            }
        }
        // Scalar fallback for AVX-512F builds without VPOPCNTDQ.
        // The Mula-algorithm via VPSHUFB + VPSADBW would be faster but
        // requires avx512bw which may not be present alongside avx512f.
        // Scalar u64::count_ones is ~4 cycles per lane on modern CPUs and
        // is the safe correctness anchor (TD follow-up: add avx512bw guard).
        // UNVERIFIED: whether avx512bw is guaranteed to co-exist with avx512f
        // on the production deployment targets; leaving as scalar until confirmed.
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512vpopcntdq")))]
        {
            let arr = self.to_array();
            let mut out = [0u64; 8];
            for i in 0..8 {
                out[i] = arr[i].count_ones() as u64;
            }
            U64x8::from_array(out)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            // Scalar fallback (unreachable in practice for this backend file).
            let arr = self.to_array();
            let mut out = [0u64; 8];
            for i in 0..8 {
                out[i] = arr[i].count_ones() as u64;
            }
            U64x8::from_array(out)
        }
    }

    /// XOR two vectors lane-wise, popcount each lane, then sum across all 8
    /// lanes.  Optimised for Hamming-distance reductions.
    ///
    /// Equivalent to `(self ^ other).popcnt().reduce_sum()` but avoids a
    /// store/reload cycle when all 8 popcounts are needed only as a sum.
    ///
    /// # Example
    /// ```rust,ignore
    /// let a = U64x8::splat(u64::MAX);
    /// let b = U64x8::splat(0);
    /// // All bits different → 64 set bits per lane × 8 lanes = 512
    /// assert_eq!(a.xor_popcount(b), 512);
    /// let same = U64x8::splat(0xdead_beef_cafe_babe);
    /// assert_eq!(same.xor_popcount(same), 0);
    /// ```
    #[inline(always)]
    pub fn xor_popcount(self, other: Self) -> u64 {
        // XOR first, then popcount + horizontal sum.
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: BitXor on U64x8 uses _mm512_xor_si512; popcnt uses the
            // avx512 path above.  reduce_sum uses _mm512_reduce_add_epi64.
            let xored = self ^ other;
            xored.popcnt().reduce_sum()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let a = self.to_array();
            let b = other.to_array();
            let mut sum = 0u64;
            for i in 0..8 {
                sum += (a[i] ^ b[i]).count_ones() as u64;
            }
            sum
        }
    }
}

// ─── W1a-#5: U64x4::popcnt (AVX-512 backend via simd_avx2 polyfill) ──────────
//
// U64x4 lives in simd_avx2.rs as a scalar-storage polyfill (avx2_int_type!).
// The AVX-512 backend re-exports it from simd_avx2.rs (see the re-export at
// line ~2265: `pub use crate::simd_avx2::{…U64x4…}`).
// We add popcnt to U64x4 via an impl block in simd_avx2.rs (see that file).

// ─── W1a-#4: prefetch_read_t0/t1/t2 (x86_64) ────────────────────────────────

/// Hint that the cache line containing `ptr` will be read soon; load into L1
/// (T0) data cache.
///
/// `ptr` is allowed to be invalid (null, unmapped).  On x86_64 an invalid
/// address in `PREFETCHT0` is silently dropped by the hardware; no fault is
/// raised.  Do NOT `assert!` or dereference `ptr` in this function.
///
/// # Example
/// ```rust,ignore
/// let data = vec![0u8; 4096];
/// unsafe { prefetch_read_t0(data.as_ptr()); }
/// ```
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn prefetch_read_t0(ptr: *const u8) {
    // SAFETY: _MM_HINT_T0 prefetch on x86_64 is a hint-only instruction;
    // it does NOT fault on invalid addresses per Intel SDM § PREFETCHT0.
    // The pointer is never dereferenced.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
    }
}

/// Hint to load into L2 (T1) cache.  Same invalid-pointer semantics as
/// `prefetch_read_t0`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn prefetch_read_t1(ptr: *const u8) {
    // SAFETY: same as prefetch_read_t0 — hint-only, no fault on invalid ptr.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(ptr as *const i8);
    }
}

/// Hint to load into L3 (T2) cache.  Same invalid-pointer semantics as
/// `prefetch_read_t0`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn prefetch_read_t2(ptr: *const u8) {
    // SAFETY: same as prefetch_read_t0 — hint-only, no fault on invalid ptr.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T2 }>(ptr as *const i8);
    }
}

// ─── W1a-#1: batch_packed_i4_16 (x86_64 backend) ─────────────────────────────

/// Closure-parameterised batch over packed i4 data.
///
/// Iterates `min(packed.len(), aux.len())` times.  Each iteration unpacks
/// `packed[i]` into an `I8x16` (16 sign-extended nibbles) and passes it
/// together with `aux[i]` to the closure `f`, storing the result in `out[i]`.
///
/// Tail handling: if `out.len() < packed.len()` only `out.len()` iterations
/// run (no out-of-bounds write).
///
/// Bounds: panics if `packed.len() != aux.len()`.  An empty slice is valid.
///
/// # Example
/// ```rust,ignore
/// let packed = vec![0u64; 4];
/// let aux    = vec![0i8; 4];
/// let mut out = vec![0i8; 4];
/// batch_packed_i4_16(&packed, &aux, &mut out, |lanes, a| {
///     lanes.lane_i8::<0>().wrapping_add(a)
/// });
/// assert!(out.iter().all(|&v| v == 0));
/// ```
#[cfg(target_arch = "x86_64")]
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

// ─── Aliases ──────────────────────────────────────────────────────────────────
#[cfg(target_arch = "x86_64")]
#[allow(non_camel_case_types)]
pub type i8x16 = I8x16;
#[cfg(target_arch = "x86_64")]
#[allow(non_camel_case_types)]
pub type u8x16 = U8x16;
#[cfg(target_arch = "x86_64")]
#[allow(non_camel_case_types)]
pub type u16x8 = U16x8;
#[cfg(target_arch = "x86_64")]
#[allow(non_camel_case_types)]
pub type u8x8 = U8x8;

// ============================================================================
// BF16 conversion wrappers — AVX-512 BF16 hardware instructions
// ============================================================================
//
// Reference: https://doc.rust-lang.org/beta/src/core/stdarch/crates/core_arch/src/x86/avx512bf16.rs.html
//
// Hardware instructions (requires avx512bf16 + avx512vl):
//   _mm512_cvtpbh_ps:  16 BF16 → 16 f32   (__m256bh → __m512)
//   _mm256_cvtpbh_ps:   8 BF16 →  8 f32   (__m128bh → __m256)
//   _mm_cvtpbh_ps:      4 BF16 →  4 f32   (__m128bh → __m128)
//   _mm_cvtsbh_ss:      1 BF16 →  1 f32   (scalar)
//
//   _mm512_cvtneps_pbh: 16 f32 → 16 BF16  (__m512 → __m256bh)
//   _mm256_cvtneps_pbh:  8 f32 →  8 BF16  (__m256 → __m128bh)
//   _mm_cvtness_sbh:     1 f32 →  1 BF16  (scalar)
//
// These are NOT available on all AVX-512 CPUs — requires the BF16 extension.
// The scalar fallback (shift left 16) works everywhere.

/// BF16x16: 16 BF16 values packed in __m256bh. Converts to/from F32x16.
///
/// Primary use: bulk BF16→f32 hydration from GGUF source files.
/// One `vcvtneebf162ps` instruction converts 16 BF16 → 16 f32.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct BF16x16(pub __m256bh);

#[cfg(target_arch = "x86_64")]
impl BF16x16 {
    pub const LANES: usize = 16;

    /// Load 16 BF16 values from a u16 slice.
    ///
    /// SAFETY: Requires avx512bf16 at call site.
    /// Caller must ensure slice has >= 16 elements.
    #[inline]
    #[target_feature(enable = "avx512bf16")]
    pub unsafe fn from_u16_slice(s: &[u16]) -> Self {
        assert!(s.len() >= 16);
        // __m256bh is 256 bits = 16 × u16. Load as __m256i then transmute.
        let raw = _mm256_loadu_si256(s.as_ptr() as *const __m256i);
        Self(core::mem::transmute(raw))
    }

    /// Convert 16 BF16 → 16 f32 via hardware instruction.
    ///
    /// SAFETY: Requires avx512bf16 + avx512f at call site.
    /// Uses `vcvtneebf162ps` — one instruction, one cycle.
    #[inline]
    #[target_feature(enable = "avx512bf16,avx512f")]
    pub unsafe fn to_f32x16(self) -> F32x16 {
        F32x16(_mm512_cvtpbh_ps(self.0))
    }
}

/// BF16x8: 8 BF16 values packed in __m128bh. Converts to/from F32x8.
#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct BF16x8(pub __m128bh);

#[cfg(target_arch = "x86_64")]
impl BF16x8 {
    pub const LANES: usize = 8;

    /// Load 8 BF16 values from a u16 slice.
    #[inline]
    #[target_feature(enable = "avx512bf16")]
    pub unsafe fn from_u16_slice(s: &[u16]) -> Self {
        assert!(s.len() >= 8);
        let raw = _mm_loadu_si128(s.as_ptr() as *const __m128i);
        Self(core::mem::transmute(raw))
    }

    /// Convert 8 BF16 → 8 f32 via hardware instruction.
    #[inline]
    #[target_feature(enable = "avx512bf16,avx512vl")]
    pub unsafe fn to_f32x8(self) -> F32x8 {
        F32x8(_mm256_cvtpbh_ps(self.0))
    }
}

/// F32x16 → BF16x16 conversion (16 f32 → 16 BF16).
#[cfg(target_arch = "x86_64")]
impl F32x16 {
    /// Convert 16 f32 → 16 BF16 via hardware instruction.
    #[inline]
    #[target_feature(enable = "avx512bf16,avx512f")]
    pub unsafe fn to_bf16x16(self) -> BF16x16 {
        BF16x16(_mm512_cvtneps_pbh(self.0))
    }
}

/// F32x8 → BF16x8 conversion (8 f32 → 8 BF16).
#[cfg(target_arch = "x86_64")]
impl F32x8 {
    /// Convert 8 f32 → 8 BF16 via hardware instruction.
    #[inline]
    #[target_feature(enable = "avx512bf16,avx512vl")]
    pub unsafe fn to_bf16x8(self) -> BF16x8 {
        BF16x8(_mm256_cvtneps_pbh(self.0))
    }
}

// ── Scalar BF16 conversion (always available, no target_feature needed) ──

/// Scalar BF16 → f32: bit shift, one instruction, lossless.
/// Works on ALL platforms — this is the fallback when avx512bf16 is not available.
#[inline]
pub fn bf16_to_f32_scalar(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Scalar f32 → BF16: truncate mantissa (lossy, 1 ULP).
#[inline]
pub fn f32_to_bf16_scalar(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// Batch BF16 → f32 conversion: runtime feature detection + `as_chunks::<N>()`.
///
/// Uses stable Rust 1.94 `slice::as_chunks` for SIMD batch widths:
///   1. Runtime detect avx512bf16 + avx512vl
///   2. Process 16-wide chunks via `_mm512_cvtpbh_ps`
///   3. Process 8-wide remainder via `_mm256_cvtpbh_ps`
///   4. Finish scalar tail via bit shift
///
/// No LazyLock, no nightly. Just `as_chunks::<16>()` + `as_chunks::<8>()`.
pub fn bf16_to_f32_batch(input: &[u16], output: &mut [f32]) {
    assert!(output.len() >= input.len(), "output must be >= input length");

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd_caps::simd_caps().avx512bf16 && cfg!(target_feature = "avx512vl") {
            // SAFETY: feature detection confirmed avx512bf16 + avx512vl
            unsafe {
                convert_bf16_to_f32_avx512bf16(input, output);
            }
            return;
        }
        // Middle tier: pure AVX-512F bit-shift (Skylake-X, Cascade Lake,
        // Ice Lake-SP — all AVX-512F CPUs without the bf16 extension).
        // BF16 → f32 is lossless: BF16 IS the upper 16 bits of f32, so
        // `(bf16_u16 as u32) << 16` reinterpreted as f32 IS the exact
        // value. Vectorized: one _mm512_cvtepu16_epi32 zero-extends 16
        // u16 → 16 u32, one _mm512_slli_epi32::<16> shifts each lane left
        // by 16, _mm512_castsi512_ps reinterprets the i32 bit pattern as
        // f32. Three AVX-512F instructions per 16-lane chunk vs 16
        // scalar shifts in the fallback below.
        if cfg!(target_feature = "avx512f") {
            // SAFETY: the build targets AVX-512F (compile-time dispatch).
            unsafe {
                convert_bf16_to_f32_avx512f(input, output);
            }
            return;
        }
    }

    // Scalar fallback (all platforms, all CPUs)
    for (src, dst) in input.iter().copied().zip(output.iter_mut()) {
        *dst = bf16_to_f32_scalar(src);
    }
}

/// Pure-AVX-512F BF16 → f32 conversion. Bit-exact against
/// `bf16_to_f32_scalar` on every input — BF16 is `f32_bits >> 16`, so
/// the inverse `(bf16 as u32) << 16` reconstructed as f32 is exact.
///
/// 16-lane main loop via `_mm512_cvtepu16_epi32` (zero-extend) +
/// `_mm512_slli_epi32::<16>` (shift up) + `_mm512_castsi512_ps`
/// (bit-cast). Scalar tail for the last `n % 16` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn convert_bf16_to_f32_avx512f(input: &[u16], output: &mut [f32]) {
    let n = input.len();
    let mut i = 0usize;

    // Main 16-wide loop.
    while i + 16 <= n {
        let raw256 = _mm256_loadu_si256(input.as_ptr().add(i) as *const __m256i);
        let extended = _mm512_cvtepu16_epi32(raw256);
        let shifted = _mm512_slli_epi32::<16>(extended);
        let as_f32 = _mm512_castsi512_ps(shifted);
        _mm512_storeu_ps(output.as_mut_ptr().add(i), as_f32);
        i += 16;
    }

    // Scalar tail (0..15 remaining lanes).
    while i < n {
        *output.get_unchecked_mut(i) = bf16_to_f32_scalar(*input.get_unchecked(i));
        i += 1;
    }
}

/// Batch f32 → BF16 conversion: same pattern.
pub fn f32_to_bf16_batch(input: &[f32], output: &mut [u16]) {
    assert!(output.len() >= input.len(), "output must be >= input length");

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if crate::simd_caps::simd_caps().avx512bf16 && cfg!(target_feature = "avx512vl") {
            unsafe {
                convert_f32_to_bf16_avx512bf16(input, output);
            }
            return;
        }
    }

    for (src, dst) in input.iter().copied().zip(output.iter_mut()) {
        *dst = f32_to_bf16_scalar(src);
    }
}

/// AVX-512 BF16 path: as_chunks::<16>() → as_chunks::<8>() → scalar tail.
///
/// Reference: https://doc.rust-lang.org/beta/src/core/stdarch/crates/core_arch/src/x86/avx512bf16.rs.html
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bf16,avx512vl")]
unsafe fn convert_bf16_to_f32_avx512bf16(input: &[u16], output: &mut [f32]) {
    // 16-wide chunks
    let (chunks16, rem16) = input.as_chunks::<16>();
    let (out16, out_rem16) = output[..input.len()].as_chunks_mut::<16>();

    for (src, dst) in chunks16.iter().zip(out16.iter_mut()) {
        // SAFETY: [u16; 16] = 256 bits = __m256bh
        let v_bf16: __m256bh = core::mem::transmute(*src);
        let v_f32: __m512 = _mm512_cvtpbh_ps(v_bf16);
        *dst = core::mem::transmute(v_f32);
    }

    // 8-wide remainder chunks
    let (chunks8, rem8) = rem16.as_chunks::<8>();
    let (out8, out_rem8) = out_rem16.as_chunks_mut::<8>();

    for (src, dst) in chunks8.iter().zip(out8.iter_mut()) {
        let v_bf16: __m128bh = core::mem::transmute(*src);
        let v_f32: __m256 = _mm256_cvtpbh_ps(v_bf16);
        *dst = core::mem::transmute(v_f32);
    }

    // Scalar tail (0-7 remaining values)
    for (src, dst) in rem8.iter().copied().zip(out_rem8.iter_mut()) {
        *dst = f32::from_bits((src as u32) << 16);
    }
}

/// AVX-512 BF16 path for f32 → BF16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bf16,avx512vl")]
unsafe fn convert_f32_to_bf16_avx512bf16(input: &[f32], output: &mut [u16]) {
    let (chunks16, rem16) = input.as_chunks::<16>();
    let (out16, out_rem16) = output[..input.len()].as_chunks_mut::<16>();

    for (src, dst) in chunks16.iter().zip(out16.iter_mut()) {
        let v_f32: __m512 = core::mem::transmute(*src);
        let v_bf16: __m256bh = _mm512_cvtneps_pbh(v_f32);
        *dst = core::mem::transmute(v_bf16);
    }

    // Scalar remainder (f32→BF16 has no 8-wide instruction worth using)
    for (src, dst) in rem16.iter().copied().zip(out_rem16.iter_mut()) {
        *dst = (src.to_bits() >> 16) as u16;
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Pure AVX-512-F round-to-nearest-even F32 → BF16
//
// Matches `_mm512_cvtneps_pbh` bit-exact on every input (incl. NaN/Inf/denorm)
// while requiring only the AVX-512-F baseline (Skylake-X+). This is the
// certification-harness path: deterministic across CPU vendors/generations.
//
// Algorithm (per Intel SDM VCVTNEPS2BF16 pseudocode):
//   if f32 is NaN:
//       bf16 = (f32_bits >> 16) | 0x0040   // force QNaN bit
//   else:
//       lsb   = (f32_bits >> 16) & 1
//       biased = f32_bits + 0x7FFF + lsb    // RNE via bias
//       bf16   = (biased >> 16) as u16
//
// Adding 0x7FFF when the preserved-LSB is 0, or 0x8000 when the preserved-LSB
// is 1, correctly resolves ties-to-even without an explicit sticky/round
// classification.  The NaN path is separate because the bias can carry out of
// the exponent and turn a NaN into ±Inf or a normal.
// ════════════════════════════════════════════════════════════════════════════

/// Scalar reference for RNE F32 → BF16 (matches `_mm512_cvtneps_pbh` bit-exact).
///
/// Kept distinct from `f32_to_bf16_scalar` (which is truncation-only and is a
/// *legacy* primitive left in place for its existing call sites).
///
/// Follows the Intel SDM `VCVTNEPS2BF16` pseudocode:
///   - NaN inputs produce a QNaN with forced quiet bit,
///   - subnormal inputs flush to ±0 (DAZ-style),
///   - Inf / zero / normal inputs round-to-nearest-even via the classic
///     `+0x7FFF + LSB` bias trick.
#[inline]
pub fn f32_to_bf16_scalar_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = bits & 0x7F80_0000;
    let mant = bits & 0x007F_FFFF;
    if exp == 0x7F80_0000 && mant != 0 {
        // NaN: preserve sign + forced-quiet payload
        return ((bits >> 16) as u16) | 0x0040;
    }
    if exp == 0 && mant != 0 {
        // Subnormal → flush to ±0 preserving the sign bit.
        return ((bits >> 16) as u16) & 0x8000;
    }
    let lsb = (bits >> 16) & 1;
    let biased = bits.wrapping_add(0x7FFF).wrapping_add(lsb);
    (biased >> 16) as u16
}

/// Pure AVX-512-F RNE conversion of 16 F32 lanes → 16 BF16 lanes (packed u16).
///
/// Output is byte-identical to `_mm512_cvtneps_pbh` for every possible F32
/// input, without requiring AVX-512-BF16 hardware.  Requires only the
/// skylake-x AVX-512-F baseline.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
pub unsafe fn f32_to_bf16_x16_rne(lane: __m512) -> __m256i {
    // SAFETY: caller guarantees AVX-512-F is enabled; every intrinsic below is
    // part of the AVX-512-F baseline and operates purely on register state.
    let bits = _mm512_castps_si512(lane);

    // lsb = (bits >> 16) & 1  — top-of-BF16 mantissa bit, used for ties-to-even
    let shifted = _mm512_srli_epi32::<16>(bits);
    let one = _mm512_set1_epi32(1);
    let lsb = _mm512_and_si512(shifted, one);

    // bias = 0x7FFF + lsb ; biased = bits + bias
    let bias = _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7FFF));
    let biased = _mm512_add_epi32(bits, bias);
    let normal_out = _mm512_srli_epi32::<16>(biased);

    // Subnormal flush: for (exp==0 && mant!=0) lanes output = sign bit only.
    // sign_only = (bits >> 16) & 0x8000  — but we already have `shifted`.
    let sign_only = _mm512_and_si512(shifted, _mm512_set1_epi32(0x0000_8000));

    // NaN lanes: produce (bits >> 16) | 0x40 (forced quiet bit, SDM spec).
    let nan_out = _mm512_or_si512(shifted, _mm512_set1_epi32(0x0040));

    // Classify lanes via the absolute value of the integer encoding.
    // abs_bits < 0x0080_0000                      → subnormal *or* +0
    // abs_bits == 0                               → ±0 (handled by normal path)
    // abs_bits > 0x7F80_0000                      → NaN (Inf is ==, handled by normal path)
    let abs_bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
    let exp_bound = _mm512_set1_epi32(0x0080_0000);
    let is_sub_or_zero: __mmask16 = _mm512_cmplt_epu32_mask(abs_bits, exp_bound);
    let is_nonzero: __mmask16 = _mm512_cmpgt_epu32_mask(abs_bits, _mm512_setzero_si512());
    let is_subnormal: __mmask16 = is_sub_or_zero & is_nonzero;

    let is_nan: __mmask16 = _mm512_cmpgt_epu32_mask(abs_bits, _mm512_set1_epi32(0x7F80_0000u32 as i32));

    // Blend order:
    //   1. start from the normal RNE result,
    //   2. overwrite subnormal lanes with the sign-only zero,
    //   3. overwrite NaN lanes with the quieted payload.
    let with_subnormal = _mm512_mask_blend_epi32(is_subnormal, normal_out, sign_only);
    let merged = _mm512_mask_blend_epi32(is_nan, with_subnormal, nan_out);

    // Pack 16 × i32 low-halves into 16 × i16.  `_mm512_cvtepi32_epi16` is
    // plain truncation to the low 16 bits of each lane — exactly what we want
    // since the high 16 bits of every lane in `merged` are already zero.
    _mm512_cvtepi32_epi16(merged)
}

/// Deterministic batch F32 → BF16 using only AVX-512-F.  Output is
/// byte-identical to `_mm512_cvtneps_pbh` on any machine with AVX-512-F.
pub fn f32_to_bf16_batch_rne(input: &[f32], output: &mut [u16]) {
    assert!(output.len() >= input.len(), "output must be >= input length");

    #[cfg(target_arch = "x86_64")]
    {
        // Compile-time dispatch: the AVX-512F kernel exists only in builds
        // that target AVX-512F; any lower target takes the scalar loop.
        if cfg!(target_feature = "avx512f") {
            // SAFETY: the build targets AVX-512F.
            unsafe {
                convert_f32_to_bf16_avx512f_rne(input, output);
            }
            return;
        }
    }

    for (src, dst) in input.iter().copied().zip(output.iter_mut()) {
        *dst = f32_to_bf16_scalar_rne(src);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn convert_f32_to_bf16_avx512f_rne(input: &[f32], output: &mut [u16]) {
    // SAFETY: caller guarantees AVX-512-F is enabled.  The 16-wide loop uses
    // `_mm512_loadu_ps`/`_mm256_storeu_si256` on slice pointers of sufficient
    // length; the tail uses `_mm512_maskz_loadu_ps` + `_mm512_mask_cvtepi32_storeu_epi16`
    // with a mask that is zero for lanes beyond the slice end.
    let n = input.len();
    let mut i = 0usize;

    // Main 16-wide loop.
    while i + 16 <= n {
        let v = _mm512_loadu_ps(input.as_ptr().add(i));
        let packed = f32_to_bf16_x16_rne(v);
        _mm256_storeu_si256(output.as_mut_ptr().add(i) as *mut __m256i, packed);
        i += 16;
    }

    // Masked tail (0..15 lanes).
    let rem = n - i;
    if rem > 0 {
        let mask: __mmask16 = ((1u32 << rem) - 1) as __mmask16;
        // SAFETY: `maskz_loadu` only touches lanes where the mask bit is set.
        let v = _mm512_maskz_loadu_ps(mask, input.as_ptr().add(i));

        // Run the full RNE pipeline (same as `f32_to_bf16_x16_rne`) so the
        // tail has identical semantics to the main loop, then use
        // `_mm512_mask_cvtepi32_storeu_epi16` for a direct 16-bit masked store.
        let bits = _mm512_castps_si512(v);
        let shifted = _mm512_srli_epi32::<16>(bits);
        let lsb = _mm512_and_si512(shifted, _mm512_set1_epi32(1));
        let bias = _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7FFF));
        let biased = _mm512_add_epi32(bits, bias);
        let normal_out = _mm512_srli_epi32::<16>(biased);
        let sign_only = _mm512_and_si512(shifted, _mm512_set1_epi32(0x0000_8000));
        let nan_out = _mm512_or_si512(shifted, _mm512_set1_epi32(0x0040));

        let abs_bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
        let exp_bound = _mm512_set1_epi32(0x0080_0000);
        let is_sub_or_zero: __mmask16 = _mm512_cmplt_epu32_mask(abs_bits, exp_bound);
        let is_nonzero: __mmask16 = _mm512_cmpgt_epu32_mask(abs_bits, _mm512_setzero_si512());
        let is_subnormal: __mmask16 = is_sub_or_zero & is_nonzero;
        let is_nan: __mmask16 = _mm512_cmpgt_epu32_mask(abs_bits, _mm512_set1_epi32(0x7F80_0000u32 as i32));

        let with_subnormal = _mm512_mask_blend_epi32(is_subnormal, normal_out, sign_only);
        let merged = _mm512_mask_blend_epi32(is_nan, with_subnormal, nan_out);

        // SAFETY: masked store — only lanes [0, rem) are touched.
        _mm512_mask_cvtepi32_storeu_epi16(output.as_mut_ptr().add(i) as *mut _, mask, merged);
    }
}

#[cfg(all(test, target_feature = "avx512f"))]
mod bf16_tests {
    use super::*;

    #[test]
    fn scalar_roundtrip() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, -0.5, 100.0, 0.001, -0.001] {
            let bf16 = f32_to_bf16_scalar(v);
            let back = bf16_to_f32_scalar(bf16);
            let err = (v - back).abs() / v.abs().max(1e-6);
            assert!(err < 0.02, "roundtrip error for {}: {} → {} → {}, err={:.4}", v, v, bf16, back, err);
        }
    }

    #[test]
    fn batch_conversion_matches_scalar() {
        let input: Vec<u16> = (0..100)
            .map(|i| f32_to_bf16_scalar(i as f32 * 0.1 - 5.0))
            .collect();
        let mut batch_output = vec![0.0f32; 100];
        bf16_to_f32_batch(&input, &mut batch_output);

        for (i, &bf16) in input.iter().enumerate() {
            let scalar = bf16_to_f32_scalar(bf16);
            assert_eq!(batch_output[i], scalar, "mismatch at index {}", i);
        }
    }

    #[test]
    fn batch_f32_to_bf16() {
        let input: Vec<f32> = (0..50).map(|i| i as f32 * 0.3 - 7.5).collect();
        let mut output = vec![0u16; 50];
        f32_to_bf16_batch(&input, &mut output);

        for (i, &v) in input.iter().enumerate() {
            let expected = f32_to_bf16_scalar(v);
            // Allow ±1 ULP: hardware uses round-to-nearest-even, scalar uses truncation
            let diff = (output[i] as i32 - expected as i32).unsigned_abs();
            assert!(diff <= 1, "mismatch at index {}: {} → {} vs {}, diff={}", i, v, output[i], expected, diff);
        }
    }

    /// Direct test for the AVX-512F bit-shift BF16 → f32 arm, exercising
    /// the path the dispatcher would skip when avx512bf16 is available.
    /// Verifies bit-exact parity against the scalar reference across a
    /// pathological corpus (subnormal, NaN, Inf, sign ±0, every exponent
    /// boundary) and a 16-aligned-plus-tail length.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn batch_bf16_to_f32_avx512f_matches_scalar() {
        if !cfg!(target_feature = "avx512f") {
            eprintln!("avx512f not detected on this host; skipping");
            return;
        }
        // Build a corpus: every bf16 value of interest. The dispatcher's
        // 16-wide loop is what matters most; pick a non-aligned total so
        // we also exercise the scalar tail.
        let mut input: Vec<u16> = Vec::new();
        // Sign × exponent × representative mantissa sweep
        for sign in [0u16, 0x8000] {
            for exp in 0..256u16 {
                for &mant in &[0u16, 1, 0x40, 0x7F] {
                    input.push(sign | (exp << 7) | mant);
                }
            }
        }
        // Add 5 bytes of tail to land on a non-16-aligned length.
        input.extend_from_slice(&[0x3F80, 0xBF80, 0x4000, 0xC000, 0x7F80]);

        let mut output = vec![0.0f32; input.len()];
        // SAFETY: avx512f confirmed above.
        unsafe { convert_bf16_to_f32_avx512f(&input, &mut output) };

        for (i, &bf16) in input.iter().enumerate() {
            let expected = bf16_to_f32_scalar(bf16);
            // BF16 → f32 is lossless: bits must be byte-equal (incl. NaN
            // payloads).
            assert_eq!(
                output[i].to_bits(),
                expected.to_bits(),
                "mismatch at index {} (bf16=0x{:04x}): got {} (0x{:08x}) vs {} (0x{:08x})",
                i,
                bf16,
                output[i],
                output[i].to_bits(),
                expected,
                expected.to_bits()
            );
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // RNE certification tests — byte-equality with `_mm512_cvtneps_pbh`.
    // ─────────────────────────────────────────────────────────────────────

    /// Build the systematic corpus of F32 inputs whose correctness is
    /// critical for BF16 round-trip.  The caller concatenates this with a
    /// pseudo-random stream.
    fn rne_systematic_corpus() -> Vec<f32> {
        let mut out: Vec<f32> = Vec::new();

        // ±0
        out.push(0.0);
        out.push(-0.0);

        // ±Inf
        out.push(f32::INFINITY);
        out.push(f32::NEG_INFINITY);

        // Every kind of canonical/non-canonical NaN we can think of.
        for bits in [
            0x7FC0_0000u32, // canonical qNaN
            0xFFC0_0000,    // -qNaN
            0x7FC0_0001,    // qNaN with payload
            0x7FBF_FFFF,    // sNaN with max payload below quiet bit
            0x7F80_0001,    // smallest sNaN
            0xFF80_0001,    // -sNaN smallest
            0x7FFF_FFFF,    // qNaN, all-ones payload
            0x7FDE_AD00,    // arbitrary qNaN payload
        ] {
            out.push(f32::from_bits(bits));
        }

        // Subnormals: all f32 subnormals collapse to ±0 in BF16 because their
        // magnitude is far below the BF16 smallest normal (2^-126 vs 2^-126
        // w/ 7-bit mantissa).  Hit a bunch anyway.
        for bits in [
            0x0000_0001u32, // smallest positive subnormal
            0x007F_FFFF,    // largest positive subnormal
            0x0040_0000,    // mid-range subnormal
            0x8000_0001,    // negative subnormal
            0x807F_FFFF,
        ] {
            out.push(f32::from_bits(bits));
        }

        // Normals across the exponent range.
        for exp_byte in [1u32, 50, 126, 127, 128, 200, 254] {
            for mant in [
                0x0000_00u32, 0x400000,  // halfway-below-LSB for even mantissa
                0x7FFFFF,  // top of mantissa (rounding into next exponent)
                0x0080_00, // round bit alone
                0x00_FFFF, // sticky bits only
                0x01_8000, // round + tie, LSB=1 → round up
                0x00_8001, // round + sticky → round up
            ] {
                let bits = (exp_byte << 23) | mant;
                out.push(f32::from_bits(bits));
                out.push(f32::from_bits(bits | 0x8000_0000)); // negative
            }
        }

        // Deterministic halfway cases around a variety of BF16 boundaries.
        // bit 15 set, bits 14..0 clear → exact halfway. LSB of preserved
        // mantissa must dictate the direction.
        for exp_byte in [100u32, 127, 150] {
            for lsb_bit in 0..7u32 {
                let mant_hi = 1u32 << (16 + lsb_bit); // varies kept-LSB
                let bits = (exp_byte << 23) | mant_hi | 0x0000_8000;
                out.push(f32::from_bits(bits));
            }
        }

        // Near-max finite (rounds up to Inf under RNE).
        out.push(f32::from_bits(0x7F7F_FFFF));
        out.push(f32::from_bits(0xFF7F_FFFF));

        out
    }

    /// Tiny xorshift PRNG — fixed seed for reproducibility.
    fn rne_random_corpus(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Lower 32 bits reinterpreted as f32 — covers every code point.
            out.push(f32::from_bits(state as u32));
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f32_to_bf16_rne_byte_equality() {
        if !cfg!(target_feature = "avx512f") {
            eprintln!("skipping: avx512f not available");
            return;
        }

        let mut corpus = rne_systematic_corpus();
        corpus.extend(rne_random_corpus(1_000_000, 0xD1CE_F00D_0BADu64));

        // Pad to multiple of 16 with zeros so we can run the 16-wide routine
        // end-to-end without worrying about masked tails in this test.
        while corpus.len() % 16 != 0 {
            corpus.push(0.0);
        }

        // Run the AVX-512-F RNE routine.
        let mut rne_out: Vec<u16> = vec![0; corpus.len()];
        unsafe {
            // SAFETY: avx512f confirmed by feature detection.
            let n = corpus.len();
            let mut i = 0;
            while i < n {
                let v = _mm512_loadu_ps(corpus.as_ptr().add(i));
                let packed = f32_to_bf16_x16_rne(v);
                _mm256_storeu_si256(rne_out.as_mut_ptr().add(i) as *mut __m256i, packed);
                i += 16;
            }
        }

        // Reference: hardware `_mm512_cvtneps_pbh` if available.
        if crate::simd_caps::simd_caps().avx512bf16 && cfg!(target_feature = "avx512vl") {
            let mut hw_out: Vec<u16> = vec![0; corpus.len()];
            unsafe {
                // SAFETY: feature detection confirmed avx512bf16 + avx512vl.
                convert_f32_to_bf16_avx512bf16(&corpus, &mut hw_out);
            }
            let mut mismatches = 0usize;
            for (idx, (&r, &h)) in rne_out.iter().zip(hw_out.iter()).enumerate() {
                if r != h {
                    if mismatches < 8 {
                        eprintln!(
                            "mismatch idx={idx} input=0x{:08X} rne=0x{:04X} hw=0x{:04X}",
                            corpus[idx].to_bits(),
                            r,
                            h
                        );
                    }
                    mismatches += 1;
                }
            }
            assert_eq!(
                mismatches,
                0,
                "byte-equality with _mm512_cvtneps_pbh failed on {} / {} inputs",
                mismatches,
                corpus.len()
            );
        } else {
            // Fallback: hand-picked reference table so the test still runs.
            //
            // Each (input_bits, expected_bf16_bits) entry was produced by
            // walking the Intel SDM VCVTNEPS2BF16 pseudocode by hand.  Do not
            // regenerate these — they are the published oracle.
            let reference: &[(u32, u16)] = &[
                (0x0000_0000, 0x0000), // +0
                (0x8000_0000, 0x8000), // -0
                (0x3F80_0000, 0x3F80), // 1.0
                (0xBF80_0000, 0xBF80), // -1.0
                (0x7F80_0000, 0x7F80), // +Inf
                (0xFF80_0000, 0xFF80), // -Inf
                (0x7FC0_0000, 0x7FC0), // canonical qNaN
                (0x7F80_0001, 0x7FC0), // sNaN → qNaN
                (0x7FBF_FFFF, 0x7FFF), // sNaN payload → QNaN'd
                // Halfway, LSB=0 → round down (stay even).
                // f32 bits = 0x3F80_8000  (1 + 2^-8).  Kept LSB = 0, ties.
                (0x3F80_8000, 0x3F80),
                // Halfway, LSB=1 → round up (to even).
                // f32 bits = 0x3F81_8000  (1.0078125 exactly). Kept LSB = 1.
                (0x3F81_8000, 0x3F82),
                // Round bit + sticky → unambiguous round up.
                (0x3F80_8001, 0x3F81),
                // Max finite rounds up to +Inf.
                (0x7F7F_FFFF, 0x7F80),
                (0xFF7F_FFFF, 0xFF80),
                // Positive subnormal rounds toward 0 (stays 0 in BF16).
                (0x0000_0001, 0x0000),
            ];

            for &(in_bits, expected) in reference {
                let v = f32::from_bits(in_bits);
                let got = f32_to_bf16_scalar_rne(v);
                assert_eq!(
                    got, expected,
                    "scalar RNE mismatch for 0x{in_bits:08X}: got=0x{got:04X} want=0x{expected:04X}"
                );
            }

            // And run the SIMD path on a padded batch of those same inputs
            // so the routine's SIMD code path is actually exercised.
            let mut batch: Vec<f32> = reference.iter().map(|&(b, _)| f32::from_bits(b)).collect();
            while batch.len() % 16 != 0 {
                batch.push(0.0);
            }
            let mut simd_out = vec![0u16; batch.len()];
            unsafe {
                // SAFETY: avx512f confirmed above.
                let v = _mm512_loadu_ps(batch.as_ptr());
                let packed = f32_to_bf16_x16_rne(v);
                _mm256_storeu_si256(simd_out.as_mut_ptr() as *mut __m256i, packed);
            }
            for (i, &(in_bits, expected)) in reference.iter().enumerate() {
                assert_eq!(
                    simd_out[i], expected,
                    "SIMD RNE mismatch for 0x{in_bits:08X}: got=0x{:04X} want=0x{expected:04X}",
                    simd_out[i],
                );
            }
        }
    }

    /// Ties-to-even certification: for every exponent, construct a pair
    /// (LSB=0 halfway, LSB=1 halfway) and verify both the scalar and SIMD
    /// paths produce an even-LSB result.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f32_to_bf16_rne_ties_to_even() {
        if !cfg!(target_feature = "avx512f") {
            eprintln!("skipping: avx512f not available");
            return;
        }

        let mut cases: Vec<f32> = Vec::new();
        // exp_byte in [1, 254] skipping 0 (subnormal) and 255 (NaN/Inf).
        for exp_byte in 1u32..=254 {
            // LSB=0 halfway: mant = 0b...0_1000_0000_0000_0000
            // → f32 bits low 16 = 0x8000, kept-LSB bit (bit 16) = 0.
            let lsb0 = (exp_byte << 23) | 0x0000_8000;
            cases.push(f32::from_bits(lsb0));
            // LSB=1 halfway: mant = 0b...1_1000_0000_0000_0000
            let lsb1 = (exp_byte << 23) | 0x0001_8000;
            cases.push(f32::from_bits(lsb1));
        }
        while cases.len() % 16 != 0 {
            cases.push(0.0);
        }

        let mut out = vec![0u16; cases.len()];
        unsafe {
            // SAFETY: avx512f confirmed above.
            let n = cases.len();
            let mut i = 0;
            while i < n {
                let v = _mm512_loadu_ps(cases.as_ptr().add(i));
                let packed = f32_to_bf16_x16_rne(v);
                _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, packed);
                i += 16;
            }
        }

        for (idx, (&v, &got)) in cases.iter().zip(out.iter()).enumerate() {
            // Skip the padding zeros.
            if v == 0.0 && idx >= 2 * (254 - 1 + 1) {
                continue;
            }
            let bf16_mant_lsb = got & 0x0001;
            assert_eq!(
                bf16_mant_lsb,
                0,
                "round-to-even failed for input idx={idx} bits=0x{:08X}: bf16=0x{got:04X}",
                v.to_bits()
            );

            // Also cross-check with the scalar reference.
            let scalar = f32_to_bf16_scalar_rne(v);
            assert_eq!(got, scalar, "SIMD vs scalar RNE disagree for 0x{:08X}", v.to_bits());
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f32_to_bf16_batch_rne_end_to_end() {
        if !cfg!(target_feature = "avx512f") {
            eprintln!("skipping: avx512f not available");
            return;
        }

        // Sizes chosen to exercise 0, partial, full, and partial-tail paths.
        for &len in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 128, 129, 1024, 1025] {
            let mut rng_state = 0xABAD_1DEAu64 ^ (len as u64).wrapping_mul(0x9E37_79B9);
            let mut input = Vec::with_capacity(len);
            for _ in 0..len {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                input.push(f32::from_bits(rng_state as u32));
            }
            let mut batch_out = vec![0u16; len];
            f32_to_bf16_batch_rne(&input, &mut batch_out);

            for (i, &v) in input.iter().enumerate() {
                let expected = f32_to_bf16_scalar_rne(v);
                assert_eq!(batch_out[i], expected, "batch RNE mismatch len={len} idx={i} bits=0x{:08X}", v.to_bits());
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// F16 (IEEE 754 Half-Precision) — via F16C instructions (stable since Rust 1.68)
//
// ⚠️  THIS IS NOT FOR GGUF/MODEL WEIGHT CALIBRATION ⚠️
//
// This f16 is for: sensor data, audio, ARM interchange, memory-efficient storage.
// For GGUF model weights → use the BF16 pipeline above (bf16_to_f32_batch etc.)
//
// ┌─────────┬──────┬──────────┬──────────┬────────────┬─────────────────┐
// │ Format  │ Bits │ Exponent │ Mantissa │ Range      │ Use case        │
// ├─────────┼──────┼──────────┼──────────┼────────────┼─────────────────┤
// │ BF16    │  16  │ 8 (b127) │ 7 bits   │ ±3.4e38   │ GGUF weights    │
// │ F16     │  16  │ 5 (b15)  │ 10 bits  │ ±65504    │ Sensors, audio  │
// │ F32     │  32  │ 8 (b127) │ 23 bits  │ ±3.4e38   │ Compute         │
// └─────────┴──────┴──────────┴──────────┴────────────┴─────────────────┘
//
// f32→f16 narrowing: 23-bit mantissa → 10-bit = 13 bits lost.
// Max RNE error: ±0.5 ULP of f16 result (≈ 0.05% relative).
//
// IEEE 754 binary16: 1 sign + 5 exponent + 10 mantissa
// Range: ±65504, precision: ~3.3 decimal digits
// Subnormals: ±5.96×10⁻⁸ minimum positive
//
// Hardware instructions (F16C, stable target_feature):
//   _mm256_cvtph_ps:  8× f16(u16) → 8× f32  (VCVTPH2PS ymm, xmm)
//   _mm512_cvtph_ps: 16× f16(u16) → 16× f32 (VCVTPH2PS zmm, ymm) [AVX-512F]
//   _mm256_cvtps_ph:  8× f32 → 8× f16(u16)  (VCVTPS2PH xmm, ymm, imm8)
//   _mm512_cvtps_ph: 16× f32 → 16× f16(u16) (VCVTPS2PH ymm, zmm, imm8) [AVX-512F]
//
// imm8 for rounding:
//   0x00 = Round to nearest even (IEEE default)
//   0x01 = Round toward negative infinity
//   0x02 = Round toward positive infinity
//   0x03 = Round toward zero (truncate)
//   0x04 = Use MXCSR rounding mode
//
// NOTE: F16C is available on Haswell+ (2013), essentially all modern x86_64.
// AVX-512 F16C (zmm-width) requires AVX-512F.
// ════════════════════════════════════════════════════════════════════════════

/// IEEE 754 f16 → f32 scalar conversion (exact, lossless).
///
/// binary16: 1 sign | 5 exponent (bias 15) | 10 mantissa
/// binary32: 1 sign | 8 exponent (bias 127) | 23 mantissa
///
/// Conversion is exact: every f16 value has an exact f32 representation.
/// Zero additional error — this is a widening cast.
pub fn f16_to_f32_ieee754(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            // ±0.0
            f32::from_bits(sign << 31)
        } else {
            // Subnormal: (−1)^sign × 2^(−14) × 0.mantissa
            // Normalize: find leading 1 in mantissa, adjust exponent
            let mut m = mant;
            let mut e: i32 = 1 - 15; // subnormal effective exponent = 1 - bias
                                     // Shift mantissa left until the implicit 1 is in bit 10
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF; // remove the implicit 1
            let f32_exp = ((e + 127) as i32) as u32; // rebias to f32
            f32::from_bits((sign << 31) | (f32_exp << 23) | (m << 13))
        }
    } else if exp == 31 {
        // Inf or NaN — preserve NaN payload
        let f32_mant = mant << 13; // widen 10-bit → 23-bit mantissa
        f32::from_bits((sign << 31) | (0xFF << 23) | f32_mant)
    } else {
        // Normal: rebias exponent (bias 15 → bias 127) = exp + 112
        let f32_exp = exp + 112; // avoids u32 underflow vs (exp - 15 + 127)
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    }
}

/// IEEE 754 f32 → f16 scalar with Round-to-Nearest-Even (RNE).
///
/// Matches hardware VCVTPS2PH with imm8=0x00 bit-exact.
/// Handles: normals, subnormals, overflow→Inf, NaN preservation.
///
/// Precision: 10 mantissa bits → 3.31 decimal digits.
/// Any f32 value outside [−65504, +65504] overflows to ±Inf.
pub fn f32_to_f16_ieee754_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 31) & 1;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;

    if exp == 255 {
        // Inf or NaN
        if mant == 0 {
            // Inf
            ((sign << 15) | (0x1F << 10)) as u16
        } else {
            // NaN: preserve as much payload as possible
            // Quiet NaN bit (bit 22 in f32 → bit 9 in f16)
            let h_mant = (mant >> 13) & 0x3FF;
            // Ensure at least one mantissa bit set (to stay NaN)
            let h_mant = if h_mant == 0 { 0x200 } else { h_mant }; // set quiet bit
            ((sign << 15) | (0x1F << 10) | h_mant) as u16
        }
    } else if exp == 0 && mant == 0 {
        // ±0.0
        (sign << 15) as u16
    } else {
        // Normal or subnormal f32 → f16
        let unbiased = exp - 127; // true exponent

        if unbiased > 15 {
            // Overflow → ±Inf
            ((sign << 15) | (0x1F << 10)) as u16
        } else if unbiased < -24 {
            // Too small even for f16 subnormal → ±0
            (sign << 15) as u16
        } else if unbiased < -14 {
            // f16 subnormal range: exponent would be 0, mantissa encodes value
            // f16_value = (−1)^s × 2^(−14) × 0.mant
            // shift = how many extra bits to shift right (−14 − unbiased)
            let shift = (-14 - unbiased) as u32;
            // Add implicit 1 to f32 mantissa, then shift right
            let full_mant = mant | 0x800000; // 24 bits with implicit 1
                                             // We need to map 24-bit mantissa to 10-bit with proper shift
            let total_shift = 13 + shift; // 13 to go from 23→10, plus extra for subnormal

            // Round-to-nearest-even
            let truncated = full_mant >> total_shift;
            let remainder = full_mant & ((1 << total_shift) - 1);
            let halfway = 1 << (total_shift - 1);

            let rounded = if remainder > halfway {
                truncated + 1
            } else if remainder == halfway {
                // Ties to even: round up if truncated is odd
                if truncated & 1 != 0 {
                    truncated + 1
                } else {
                    truncated
                }
            } else {
                truncated
            };

            let h_mant = rounded & 0x3FF;
            // If rounding overflowed into exponent range, it becomes a normal
            let h_exp = if rounded > 0x3FF { 1u32 } else { 0u32 };
            ((sign << 15) | (h_exp << 10) | h_mant) as u16
        } else {
            // Normal f16 range
            let h_exp = (unbiased + 15) as u32; // rebias: +15
                                                // Round mantissa from 23 bits to 10 bits using RNE
            let truncated = mant >> 13;
            let remainder = mant & 0x1FFF; // lower 13 bits
            let halfway = 0x1000; // 2^12

            let rounded = if remainder > halfway {
                truncated + 1
            } else if remainder == halfway {
                if truncated & 1 != 0 {
                    truncated + 1
                } else {
                    truncated
                }
            } else {
                truncated
            };

            // Check if rounding overflowed mantissa (10 bits → 11 bits)
            if rounded > 0x3FF {
                // Carry into exponent
                let h_exp = h_exp + 1;
                if h_exp >= 31 {
                    // Overflow to Inf
                    ((sign << 15) | (0x1F << 10)) as u16
                } else {
                    ((sign << 15) | (h_exp << 10)) as u16 // mantissa = 0 after carry
                }
            } else {
                ((sign << 15) | (h_exp << 10) | rounded) as u16
            }
        }
    }
}

/// Batch f16 → f32 via AVX-512 VCVTPH2PS (16 lanes) with F16C fallback (8 lanes).
///
/// Detection: avx512f → 16-wide | f16c → 8-wide | scalar fallback
/// Conversion is exact (lossless widening).
pub fn f16_to_f32_batch_ieee754(input: &[u16], output: &mut [f32]) {
    let n = input.len().min(output.len());

    #[cfg(target_arch = "x86_64")]
    {
        // Tier 1: AVX-512F (16 lanes per instruction)
        if cfg!(target_feature = "avx512f") && crate::simd_caps::simd_caps().f16c {
            let chunks16 = n / 16;
            for c in 0..chunks16 {
                unsafe {
                    // SAFETY: avx512f + f16c verified above.
                    let src = _mm256_loadu_si256(input[c * 16..].as_ptr() as *const __m256i);
                    let dst = _mm512_cvtph_ps(src);
                    _mm512_storeu_ps(output[c * 16..].as_mut_ptr(), dst);
                }
            }
            // Scalar tail
            for i in (chunks16 * 16)..n {
                output[i] = f16_to_f32_ieee754(input[i]);
            }
            return;
        }
        // Tier 2: F16C (8 lanes per instruction, Haswell+)
        if crate::simd_caps::simd_caps().f16c {
            let chunks8 = n / 8;
            for c in 0..chunks8 {
                unsafe {
                    // SAFETY: f16c verified above.
                    let src = _mm_loadu_si128(input[c * 8..].as_ptr() as *const __m128i);
                    let dst = _mm256_cvtph_ps(src);
                    _mm256_storeu_ps(output[c * 8..].as_mut_ptr(), dst);
                }
            }
            for i in (chunks8 * 8)..n {
                output[i] = f16_to_f32_ieee754(input[i]);
            }
            return;
        }
    }

    // Scalar fallback (exact)
    for i in 0..n {
        output[i] = f16_to_f32_ieee754(input[i]);
    }
}

/// Batch f32 → f16 via AVX-512 VCVTPS2PH (16 lanes) with RNE rounding.
///
/// imm8 = 0x00: Round-to-Nearest-Even (IEEE 754 default).
/// Matches hardware behavior bit-exact.
pub fn f32_to_f16_batch_ieee754_rne(input: &[f32], output: &mut [u16]) {
    let n = input.len().min(output.len());

    #[cfg(target_arch = "x86_64")]
    {
        // Tier 1: AVX-512F (16 lanes, RNE via imm8=0)
        if cfg!(target_feature = "avx512f") && crate::simd_caps::simd_caps().f16c {
            let chunks16 = n / 16;
            for c in 0..chunks16 {
                unsafe {
                    // SAFETY: avx512f + f16c verified above.
                    let src = _mm512_loadu_ps(input[c * 16..].as_ptr());
                    // imm8=0x00: _MM_FROUND_TO_NEAREST_INT (RNE)
                    let dst: __m256i = _mm512_cvtps_ph::<0x00>(src);
                    _mm256_storeu_si256(output[c * 16..].as_mut_ptr() as *mut __m256i, dst);
                }
            }
            for i in (chunks16 * 16)..n {
                output[i] = f32_to_f16_ieee754_rne(input[i]);
            }
            return;
        }
        // Tier 2: F16C (8 lanes, RNE)
        if crate::simd_caps::simd_caps().f16c {
            let chunks8 = n / 8;
            for c in 0..chunks8 {
                unsafe {
                    // SAFETY: f16c verified above.
                    let src = _mm256_loadu_ps(input[c * 8..].as_ptr());
                    let dst: __m128i = _mm256_cvtps_ph::<0x00>(src);
                    _mm_storeu_si128(output[c * 8..].as_mut_ptr() as *mut __m128i, dst);
                }
            }
            for i in (chunks8 * 8)..n {
                output[i] = f32_to_f16_ieee754_rne(input[i]);
            }
            return;
        }
    }

    // Scalar RNE fallback
    for i in 0..n {
        output[i] = f32_to_f16_ieee754_rne(input[i]);
    }
}

#[cfg(all(test, target_feature = "avx512f"))]
mod f16_tests {
    use super::*;

    #[test]
    fn f16_ieee754_exact_values() {
        // IEEE 754 binary16 exact test vectors
        assert_eq!(f16_to_f32_ieee754(0x0000), 0.0); // +0
        assert_eq!(f16_to_f32_ieee754(0x8000), -0.0); // −0
        assert_eq!(f16_to_f32_ieee754(0x3C00), 1.0); // 1.0
        assert_eq!(f16_to_f32_ieee754(0xBC00), -1.0); // −1.0
        assert_eq!(f16_to_f32_ieee754(0x4000), 2.0); // 2.0
        assert_eq!(f16_to_f32_ieee754(0x3800), 0.5); // 0.5
        assert_eq!(f16_to_f32_ieee754(0x7BFF), 65504.0); // max normal
        assert!(f16_to_f32_ieee754(0x7C00).is_infinite()); // +Inf
        assert!(f16_to_f32_ieee754(0xFC00).is_infinite()); // −Inf
        assert!(f16_to_f32_ieee754(0x7C01).is_nan()); // NaN
                                                      // Smallest positive subnormal: 2^(−24) ≈ 5.96e-8
        let smallest_sub = f16_to_f32_ieee754(0x0001);
        assert!((smallest_sub - 5.960464e-8).abs() < 1e-14);
    }

    #[test]
    fn f16_rne_roundtrip_normals() {
        // Every f16 normal → f32 → f16 must be identity
        for exp in 1u16..31 {
            for mant in (0u16..1024).step_by(17) {
                let h = (exp << 10) | mant;
                let f = f16_to_f32_ieee754(h);
                let back = f32_to_f16_ieee754_rne(f);
                assert_eq!(h, back, "roundtrip failed: 0x{:04X} → {} → 0x{:04X}", h, f, back);
            }
        }
    }

    #[test]
    fn f16_exact_representable_values() {
        // Values that are exactly representable in f16 must roundtrip perfectly
        let exact_values: &[f32] = &[
            0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 0.25, 0.125, 65504.0, -65504.0,       // max f16
            0.000061035156, // smallest normal f16 (2^-14)
        ];
        for &v in exact_values {
            let h = f32_to_f16_ieee754_rne(v);
            let back = f16_to_f32_ieee754(h);
            assert_eq!(v, back, "exact value roundtrip failed: {} → 0x{:04X} → {}", v, h, back);
        }
    }

    #[test]
    fn f16_overflow_to_inf() {
        let big = 100000.0f32;
        assert_eq!(f32_to_f16_ieee754_rne(big), 0x7C00); // +Inf
        assert_eq!(f32_to_f16_ieee754_rne(-big), 0xFC00); // −Inf
    }

    #[test]
    fn f16_batch_matches_scalar() {
        let input: Vec<u16> = (0..200)
            .map(|i| {
                let v = (i as f32 - 100.0) * 0.5;
                f32_to_f16_ieee754_rne(v)
            })
            .collect();
        let mut batch_out = vec![0.0f32; 200];
        f16_to_f32_batch_ieee754(&input, &mut batch_out);

        for (i, &h) in input.iter().enumerate() {
            let scalar = f16_to_f32_ieee754(h);
            assert_eq!(
                batch_out[i].to_bits(),
                scalar.to_bits(),
                "batch/scalar mismatch at {}: batch=0x{:08X} scalar=0x{:08X}",
                i,
                batch_out[i].to_bits(),
                scalar.to_bits()
            );
        }
    }

    #[test]
    fn f32_to_f16_batch_rne_matches_scalar() {
        let input: Vec<f32> = (0..200).map(|i| (i as f32 - 100.0) * 0.37).collect();
        let mut batch_out = vec![0u16; 200];
        f32_to_f16_batch_ieee754_rne(&input, &mut batch_out);

        for (i, &v) in input.iter().enumerate() {
            let scalar = f32_to_f16_ieee754_rne(v);
            assert_eq!(
                batch_out[i], scalar,
                "f32→f16 batch/scalar mismatch at {}: input={} batch=0x{:04X} scalar=0x{:04X}",
                i, v, batch_out[i], scalar
            );
        }
    }
}

#[cfg(all(test, target_feature = "avx512f"))]
mod u8x64_rasterizer_tests {
    use super::U8x64;

    #[test]
    fn pairwise_avg_basic() {
        let a = U8x64::splat(10);
        let b = U8x64::splat(20);
        let avg = a.pairwise_avg(b);
        let mut out = [0u8; 64];
        avg.copy_to_slice(&mut out);
        // (10 + 20 + 1) >> 1 = 15
        assert!(out.iter().all(|&v| v == 15));
    }

    #[test]
    fn pairwise_avg_rounding() {
        let a = U8x64::splat(1);
        let b = U8x64::splat(2);
        let avg = a.pairwise_avg(b);
        let mut out = [0u8; 64];
        avg.copy_to_slice(&mut out);
        // (1 + 2 + 1) >> 1 = 2  (rounds up)
        assert!(out.iter().all(|&v| v == 2));
    }

    #[test]
    fn cmpgt_mask_basic() {
        let a = U8x64::splat(10);
        let b = U8x64::splat(5);
        assert_eq!(a.cmpgt_mask(b), u64::MAX); // all greater
        assert_eq!(b.cmpgt_mask(a), 0); // none greater
        assert_eq!(a.cmpgt_mask(a), 0); // equal = not greater
    }

    #[test]
    fn mask_blend_selects_correctly() {
        let a = U8x64::splat(10);
        let b = U8x64::splat(20);
        // mask = 0: all from a
        let r0 = U8x64::mask_blend(0, a, b);
        let mut out = [0u8; 64];
        r0.copy_to_slice(&mut out);
        assert!(out.iter().all(|&v| v == 10));
        // mask = all 1s: all from b
        let r1 = U8x64::mask_blend(u64::MAX, a, b);
        r1.copy_to_slice(&mut out);
        assert!(out.iter().all(|&v| v == 20));
        // mask = bit 0 only: first byte from b, rest from a
        let r2 = U8x64::mask_blend(1, a, b);
        r2.copy_to_slice(&mut out);
        assert_eq!(out[0], 20);
        assert_eq!(out[1], 10);
    }

    #[test]
    fn shl_epi16_shift_4() {
        let mut data = [0u8; 64];
        data[0] = 0x0F;
        data[1] = 0x00; // u16 = 0x000F
        let v = U8x64::from_slice(&data);
        let shifted = v.shl_epi16(4);
        let mut out = [0u8; 64];
        shifted.copy_to_slice(&mut out);
        let result = u16::from_le_bytes([out[0], out[1]]);
        assert_eq!(result, 0x00F0);
    }

    #[test]
    fn saturating_add_clamps_at_255() {
        let a = U8x64::splat(200);
        let b = U8x64::splat(100);
        let sum = a.saturating_add(b);
        let mut out = [0u8; 64];
        sum.copy_to_slice(&mut out);
        assert!(out.iter().all(|&v| v == 255));
    }

    #[test]
    fn saturating_add_no_overflow() {
        let a = U8x64::splat(10);
        let b = U8x64::splat(20);
        let sum = a.saturating_add(b);
        let mut out = [0u8; 64];
        sum.copy_to_slice(&mut out);
        assert!(out.iter().all(|&v| v == 30));
    }

    #[test]
    fn permute_bytes_identity() {
        let mut data = [0u8; 64];
        for i in 0..64 {
            data[i] = i as u8;
        }
        let v = U8x64::from_slice(&data);
        // Identity permutation
        let mut idx = [0u8; 64];
        for i in 0..64 {
            idx[i] = i as u8;
        }
        let perm = v.permute_bytes(U8x64::from_slice(&idx));
        let mut out = [0u8; 64];
        perm.copy_to_slice(&mut out);
        assert_eq!(out, data);
    }

    #[test]
    fn permute_bytes_reverse() {
        let mut data = [0u8; 64];
        for i in 0..64 {
            data[i] = i as u8;
        }
        let v = U8x64::from_slice(&data);
        // Reverse permutation
        let mut idx = [0u8; 64];
        for i in 0..64 {
            idx[i] = (63 - i) as u8;
        }
        let perm = v.permute_bytes(U8x64::from_slice(&idx));
        let mut out = [0u8; 64];
        perm.copy_to_slice(&mut out);
        for i in 0..64 {
            assert_eq!(out[i], (63 - i) as u8);
        }
    }
}

#[cfg(all(test, target_feature = "avx512f"))]
mod tier3_tests {
    use super::{U16x32, U8x64};

    #[test]
    fn movemask_all_zero() {
        let v = U8x64::splat(0);
        assert_eq!(v.movemask(), 0);
    }

    #[test]
    fn movemask_all_high() {
        let v = U8x64::splat(0xFF);
        assert_eq!(v.movemask(), u64::MAX);
    }

    #[test]
    fn movemask_selective() {
        let mut data = [0u8; 64];
        data[0] = 0x80; // MSB set → bit 0
        data[3] = 0xFF; // MSB set → bit 3
        data[63] = 0x80; // MSB set → bit 63
        let v = U8x64::from_slice(&data);
        let mask = v.movemask();
        assert!(mask & 1 != 0);
        assert!(mask & (1 << 3) != 0);
        assert!(mask & (1 << 63) != 0);
        assert!(mask & (1 << 1) == 0);
    }

    #[test]
    fn u16x32_splat_and_roundtrip() {
        let v = U16x32::splat(1234);
        let arr = v.to_array();
        assert!(arr.iter().all(|&x| x == 1234));
    }

    #[test]
    fn u16x32_add() {
        let a = U16x32::splat(100);
        let b = U16x32::splat(200);
        let c = a + b;
        assert!(c.to_array().iter().all(|&x| x == 300));
    }

    #[test]
    fn u16x32_from_u8x64_lo() {
        let mut data = [0u8; 64];
        for i in 0..32 {
            data[i] = (i + 1) as u8;
        }
        let v = U8x64::from_slice(&data);
        let wide = U16x32::from_u8x64_lo(v);
        let arr = wide.to_array();
        for i in 0..32 {
            assert_eq!(arr[i], (i + 1) as u16);
        }
    }

    #[test]
    fn u16x32_from_u8x64_hi() {
        let mut data = [0u8; 64];
        for i in 32..64 {
            data[i] = i as u8;
        }
        let v = U8x64::from_slice(&data);
        let wide = U16x32::from_u8x64_hi(v);
        let arr = wide.to_array();
        for i in 0..32 {
            assert_eq!(arr[i], (32 + i) as u16);
        }
    }

    #[test]
    fn u16x32_pack_saturate_u8_contains_both() {
        let a = U16x32::splat(42);
        let b = U16x32::splat(200);
        let packed = a.pack_saturate_u8(b);
        let mut out = [0u8; 64];
        packed.copy_to_slice(&mut out);
        let count_42 = out.iter().filter(|&&v| v == 42).count();
        let count_200 = out.iter().filter(|&&v| v == 200).count();
        assert_eq!(count_42, 32, "should have 32 bytes of 42");
        assert_eq!(count_200, 32, "should have 32 bytes of 200");
    }

    #[test]
    fn u16x32_pack_saturate_clamps() {
        let v = U16x32::splat(1000); // > 255
        let packed = v.pack_saturate_u8(U16x32::zero());
        let mut out = [0u8; 64];
        packed.copy_to_slice(&mut out);
        let count_255 = out.iter().filter(|&&v| v == 255).count();
        let count_0 = out.iter().filter(|&&v| v == 0).count();
        assert_eq!(count_255, 32, "1000 clamps to 255");
        assert_eq!(count_0, 32, "zero stays 0");
    }

    #[test]
    fn u16x32_mullo() {
        let a = U16x32::splat(100);
        let b = U16x32::splat(3);
        let c = a.mullo(b);
        assert!(c.to_array().iter().all(|&x| x == 300));
    }

    #[test]
    fn u16x32_shr_shl_roundtrip() {
        let v = U16x32::splat(0x00F0);
        let shifted_right = v.shr(4);
        assert!(shifted_right.to_array().iter().all(|&x| x == 0x000F));
        let shifted_back = shifted_right.shl(4);
        assert!(shifted_back.to_array().iter().all(|&x| x == 0x00F0));
    }

    #[test]
    fn u16x32_reduce_sum() {
        let v = U16x32::splat(10);
        assert_eq!(v.reduce_sum(), 320); // 32 × 10
    }
}

// ────────────────────────────────────────────────────────────────────────
// I8/I16 SIMD tests — verify add/sub/min/max/cmp_gt against scalar
//
// On hosts without target_feature avx512f at compile time, the types in
// crate::simd come from `simd_avx2.rs` (scalar arrays for I8x64/I16x32) and
// `simd_avx512.rs` (AVX2 intrinsics for I8x32/I16x16). These tests exercise
// whichever path the linker selected.
// ────────────────────────────────────────────────────────────────────────

#[cfg(all(test, target_feature = "avx512f"))]
mod int_simd_tests {
    use crate::simd::{I16x16, I16x32, I8x16, I8x32, I8x64, U16x8, U64x8};

    #[test]
    fn i8x64_add_pair_to_constant() {
        // [1..=64] + [64..=1] = [65; 64]
        let mut a = [0i8; 64];
        let mut b = [0i8; 64];
        for i in 0..64 {
            a[i] = (i + 1) as i8;
            b[i] = (64 - i) as i8;
        }
        let va = I8x64::from_slice(&a);
        let vb = I8x64::from_slice(&b);
        let vc = va.add(vb);
        let mut out = [0i8; 64];
        vc.copy_to_slice(&mut out);
        for i in 0..64 {
            assert_eq!(out[i], 65, "i8x64 add lane {} = {}", i, out[i]);
        }
    }

    #[test]
    fn i8x64_sub_min_max_boundary() {
        // Boundary values: -128 (i8::MIN) and 127 (i8::MAX).
        let a = I8x64::splat(127);
        let b = I8x64::splat(-128);
        let mx = a.max(b);
        assert!(mx.to_array().iter().all(|&v| v == 127));
        let mn = a.min(b);
        assert!(mn.to_array().iter().all(|&v| v == -128));
        let zero = a.sub(I8x64::splat(127));
        assert!(zero.to_array().iter().all(|&v| v == 0));
    }

    #[test]
    fn i8x64_cmp_gt_bitmask() {
        let mut a = [0i8; 64];
        for i in 0..64 {
            a[i] = (i as i32 - 32) as i8;
        }
        let va = I8x64::from_slice(&a);
        let vb = I8x64::splat(0);
        let mask = va.cmp_gt(vb);
        let mut expected: u64 = 0;
        for i in 0..64 {
            if a[i] > 0 {
                expected |= 1u64 << i;
            }
        }
        assert_eq!(mask, expected, "i8x64 cmp_gt mask");
    }

    #[test]
    fn i8x32_add_round_trip() {
        let mut a = [0i8; 32];
        let mut b = [0i8; 32];
        for i in 0..32 {
            a[i] = (i + 1) as i8;
            b[i] = (32 - i) as i8;
        }
        let va = I8x32::from_slice(&a);
        let vb = I8x32::from_slice(&b);
        let vc = va.add(vb);
        let out = vc.to_array();
        for i in 0..32 {
            assert_eq!(out[i], 33, "i8x32 add lane {} = {}", i, out[i]);
        }
    }

    #[test]
    fn i8x32_cmp_gt_bitmask() {
        let mut a = [0i8; 32];
        for i in 0..32 {
            a[i] = (i as i32 - 16) as i8;
        }
        let va = I8x32::from_slice(&a);
        let vb = I8x32::splat(0);
        let mask = va.cmp_gt(vb);
        let mut expected: u32 = 0;
        for i in 0..32 {
            if a[i] > 0 {
                expected |= 1u32 << i;
            }
        }
        assert_eq!(mask, expected, "i8x32 cmp_gt mask");
    }

    #[test]
    fn i16x32_add_and_boundary() {
        let a = I16x32::splat(i16::MAX);
        let b = I16x32::splat(1);
        let c = a.add(b);
        // i16::MAX + 1 wraps to i16::MIN under wrapping add.
        assert!(c.to_array().iter().all(|&v| v == i16::MIN));

        let zero = I16x32::splat(0);
        let bigneg = I16x32::splat(i16::MIN);
        let mx = a.max(bigneg);
        assert!(mx.to_array().iter().all(|&v| v == i16::MAX));
        let mn = a.min(zero);
        assert!(mn.to_array().iter().all(|&v| v == 0));
    }

    #[test]
    fn i16x32_cmp_gt_bitmask() {
        let mut a = [0i16; 32];
        for i in 0..32 {
            a[i] = (i as i16) - 16;
        }
        let va = I16x32::from_slice(&a);
        let vb = I16x32::splat(0);
        let mask = va.cmp_gt(vb);
        let mut expected: u32 = 0;
        for i in 0..32 {
            if a[i] > 0 {
                expected |= 1u32 << i;
            }
        }
        assert_eq!(mask, expected);
    }

    #[test]
    fn i16x16_add_round_trip_and_min() {
        let a = I16x16::from_array([-100, -50, 0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200]);
        let b = I16x16::splat(10);
        let c = a.add(b);
        let exp: [i16; 16] = [-90, -40, 10, 60, 110, 210, 310, 410, 510, 610, 710, 810, 910, 1010, 1110, 1210];
        assert_eq!(c.to_array(), exp);

        let mn = a.min(I16x16::splat(0));
        let exp_min: [i16; 16] = [-100, -50, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(mn.to_array(), exp_min);
    }

    #[test]
    fn i16x16_cmp_gt_bitmask() {
        let mut a = [0i16; 16];
        for i in 0..16 {
            a[i] = (i as i16) - 8;
        }
        let va = I16x16::from_slice(&a);
        let vb = I16x16::splat(0);
        let mask = va.cmp_gt(vb);
        let mut expected: u16 = 0;
        for i in 0..16 {
            if a[i] > 0 {
                expected |= 1u16 << i;
            }
        }
        assert_eq!(mask, expected, "i16x16 cmp_gt mask");
    }

    #[test]
    fn lane_constants_match_widths() {
        assert_eq!(I8x64::LANES, 64);
        assert_eq!(I8x32::LANES, 32);
        assert_eq!(I16x32::LANES, 32);
        assert_eq!(I16x16::LANES, 16);
    }

    // ── W1a primitive tests (binding per the consumer contract) ──────────────

    /// Binding: `saturating_abs(i8::MIN) == i8::MAX` for every lane (the VPABSB
    /// correction — bare VPABSB would return i8::MIN).
    #[test]
    fn w1a_saturating_abs_i8x16_min_saturates_to_max() {
        let r = I8x16::splat(i8::MIN).saturating_abs().to_array();
        assert!(r.iter().all(|&x| x == i8::MAX), "got {r:?}");
    }

    #[test]
    fn w1a_saturating_abs_i8x16_matches_scalar_reference() {
        let corpus: [i8; 16] = [i8::MIN, -128, -127, -1, 0, 1, 7, 8, 64, 126, i8::MAX, -64, -2, 2, 100, -100];
        let got = I8x16::from_array(corpus).saturating_abs().to_array();
        let mut want = [0i8; 16];
        for i in 0..16 {
            want[i] = corpus[i].saturating_abs();
        }
        assert_eq!(got, want);
    }

    #[test]
    fn w1a_saturating_abs_i8x32_min_saturates_to_max() {
        let r = I8x32::splat(i8::MIN).saturating_abs().to_array();
        assert!(r.iter().all(|&x| x == i8::MAX), "got {r:?}");
    }

    #[test]
    fn w1a_from_i4_packed_u64_sign_extends() {
        // 0x0 → 0, 0xf → -1, 0x8 → -8, 0x7 → 7
        assert_eq!(I8x16::from_i4_packed_u64(0).lane_i8::<0>(), 0);
        assert_eq!(I8x16::from_i4_packed_u64(u64::MAX).lane_i8::<0>(), -1);
        assert_eq!(I8x16::from_i4_packed_u64(0x8888_8888_8888_8888).lane_i8::<3>(), -8);
        assert_eq!(I8x16::from_i4_packed_u64(0x7777_7777_7777_7777).lane_i8::<5>(), 7);
        // Mixed: low nibble 0x3 → 3, next nibble 0xC → -4.
        let mixed = I8x16::from_i4_packed_u64(0xC3);
        assert_eq!(mixed.lane_i8::<0>(), 3);
        assert_eq!(mixed.lane_i8::<1>(), -4);
    }

    #[test]
    fn w1a_u64x8_popcnt_and_xor_popcount() {
        let ones = U64x8::splat(u64::MAX);
        assert!(ones.popcnt().to_array().iter().all(|&x| x == 64));
        assert!(U64x8::splat(0).popcnt().to_array().iter().all(|&x| x == 0));
        // Hamming: all-bits-different → 64 × 8 = 512; same → 0.
        assert_eq!(U64x8::splat(u64::MAX).xor_popcount(U64x8::splat(0)), 512);
        let v = U64x8::splat(0xdead_beef_cafe_babe);
        assert_eq!(v.xor_popcount(v), 0);
    }

    #[test]
    fn w1a_gather_u16_in_bounds() {
        let table = [10u16, 20, 30, 40, 50, 60, 70, 80];
        let idx = U16x8::from_array([0, 2, 4, 6, 1, 3, 5, 7]);
        let got = U16x8::gather_u16(idx, &table).to_array();
        assert_eq!(got, [10, 30, 50, 70, 20, 40, 60, 80]);
    }
}

// ── W1a-#9: U64x8 / U32x16 :: andnot + ternlog (AVX-512 backend) ────────────
//
// The masking primitives, native. `andnot` is VPANDNQ/VPANDND; `ternlog` is
// VPTERNLOGQ/VPTERNLOGD — ONE instruction for ANY three-input boolean function
// of three 512-bit registers, selected by an 8-bit immediate that IS the
// function's truth table. Stacking three prerequisite masks therefore costs a
// single instruction, independent of how many bits are set.

impl U64x8 {
    /// Set difference: `self & !other`, lane-wise (VPANDNQ).
    ///
    /// **Argument order differs from the raw Intel intrinsic.**
    /// `_mm512_andnot_si512(a, b)` computes `!a & b`; this method computes
    /// `self & !other` — "self minus other" — so the arguments are swapped at
    /// the call below. Every backend implements this same direction.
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
        // SAFETY: this module is only reachable under `target_feature =
        // "avx512f"`, so the intrinsic's required feature is enabled at
        // compile time. Arguments are swapped because `_mm512_andnot_si512`
        // computes `!a & b` and this method's contract is `self & !other`.
        U64x8(unsafe { _mm512_andnot_si512(other.0, self.0) })
    }

    /// Any 3-input boolean function of `self`, `b` and `c`, selected by the
    /// const truth-table immediate `IMM` — a single VPTERNLOGQ.
    ///
    /// Per bit position: `index = (self << 2) | (b << 1) | c`, result bit =
    /// `(IMM >> index) & 1`. Named immediates live in `crate::simd::ternlog`
    /// (`AND3`, `AND2_ANDNOT`, `OR2_AND`, `MAJ3`, …).
    ///
    /// `IMM` is `i32` to match the intrinsic's signature; only `0..=255` is
    /// legal, and the intrinsic's own `static_assert_uimm_bits!` rejects
    /// anything wider **at compile time**. Within that domain this is a total
    /// function: no saturation, no overflow, no UB, no lane interaction.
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
        // SAFETY: avx512f is enabled at compile time (see `andnot`). IMM is a
        // compile-time constant validated by the intrinsic's own static assert.
        U64x8(unsafe { _mm512_ternarylogic_epi64::<IMM>(self.0, b.0, c.0) })
    }
}

impl U32x16 {
    /// Set difference: `self & !other`, lane-wise (VPANDND). See
    /// [`U64x8::andnot`] for the argument-order note.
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
        // SAFETY: avx512f enabled at compile time; arguments swapped so this
        // computes `self & !other`, not the intrinsic's `!a & b`.
        U32x16(unsafe { _mm512_andnot_si512(other.0, self.0) })
    }

    /// Any 3-input boolean function, 32-bit lanes — a single VPTERNLOGD.
    /// See [`U64x8::ternlog`] for the truth-table convention and IMM domain.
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
        // SAFETY: avx512f enabled at compile time; IMM validated by the
        // intrinsic's own static assert.
        U32x16(unsafe { _mm512_ternarylogic_epi32::<IMM>(self.0, b.0, c.0) })
    }
}
