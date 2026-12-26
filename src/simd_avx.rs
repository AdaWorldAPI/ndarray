//! AVX-without-AVX2 realization (Sandy Bridge / Ivy Bridge, AMD Bulldozer to
//! Jaguar, VMs that hide AVX2). Plan: `.claude/plans/simd-avx1-backend-v1.md`.
//!
//! Compiled only on `all(target_feature = "avx", not(target_feature = "avx2"))`
//! (`target-cpu=native` on such a CPU, or `.cargo/config-avx.toml`). It is not a
//! second set of types: `simd.rs` exports the same types on this arm as on the
//! AVX2 arm. What differs is the realization of the methods that would need
//! AVX2. `simd_avx2.rs` and `simd_avx512.rs` gate exactly those methods with
//! `cfg(not(<this arm>))`, and this file supplies them with the same signatures
//! and the same results, built from:
//!
//! * two 128-bit SSE2/SSSE3/SSE4.1 halves for 256-bit integer arithmetic, and
//! * AVX1's float-domain forms where they are bit-exact (`and`/`or`/`xor` via
//!   `_ps`, `permute2f128`, `blend_ps`, 64-bit unpacks via `_pd`).
//!
//! Selection is compile-time only; nothing here checks the CPU at run time.
//!
//! # Safety footing (every `unsafe` block below)
//!
//! On this arm `avx` is a compiled-in target feature, and rustc's feature
//! implications make `sse2`, `ssse3`, `sse4.1` and `sse4.2` compiled in with it.
//! `cpu_guard` refuses to start a binary whose compiled-in features the CPU
//! lacks, so every intrinsic used here is supported at run time. Each block
//! states anything beyond that (memory bounds, shift-count ranges).

use core::arch::x86_64::*;
use core::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Mul, Not, Shl, Shr, Sub, SubAssign,
};

use crate::simd_avx2::{F32x16, I16x32, I32x16, I8x64, U16x16, U16x32, U32x16, U64x8, U8x32, U8x64};
use crate::simd_avx512::{F32x8, I16x16, I8x32};

// ---------------------------------------------------------------------------
// 256 ⇄ 2 × 128
// ---------------------------------------------------------------------------

/// Low and high 128-bit halves of a 256-bit integer register.
#[inline(always)]
fn split(v: __m256i) -> (__m128i, __m128i) {
    // SAFETY: AVX is compiled in (module docs); register-only ops.
    unsafe { (_mm256_castsi256_si128(v), _mm256_extractf128_si256::<1>(v)) }
}

/// Inverse of [`split`].
#[inline(always)]
fn join(lo: __m128i, hi: __m128i) -> __m256i {
    // SAFETY: AVX is compiled in (module docs); register-only op.
    unsafe { _mm256_set_m128i(hi, lo) }
}

/// Applies a 128-bit binary op to both halves of two 256-bit registers.
macro_rules! halves2 {
    ($op:ident, $a:expr, $b:expr) => {{
        let (al, ah) = split($a);
        let (bl, bh) = split($b);
        // SAFETY: the SSE op is compiled in on this arm (module docs);
        // register-only op.
        unsafe { join($op(al, bl), $op(ah, bh)) }
    }};
}

/// Applies an AVX1 float-domain bitwise op to two 256-bit integer registers.
/// Bit-exact: `and`/`or`/`xor` do not look at the bits as floats.
macro_rules! bits_ps {
    ($op:ident, $a:expr, $b:expr) => {{
        // SAFETY: AVX is compiled in (module docs); casts and a bitwise op on
        // registers only.
        unsafe { _mm256_castps_si256($op(_mm256_castsi256_ps($a), _mm256_castsi256_ps($b))) }
    }};
}

/// `movemask_epi8` over a 256-bit register: low half → bits 0..16, high half →
/// bits 16..32, the same order `_mm256_movemask_epi8` produces.
#[inline(always)]
fn movemask_epi8_256(v: __m256i) -> u32 {
    let (lo, hi) = split(v);
    // SAFETY: SSE2 is compiled in (module docs); register-only op.
    unsafe { (_mm_movemask_epi8(lo) as u32 & 0xFFFF) | ((_mm_movemask_epi8(hi) as u32) << 16) }
}

// ---------------------------------------------------------------------------
// Free functions (re-exported from `simd_avx2` on this arm)
// ---------------------------------------------------------------------------

/// Popcount of a byte slice: SSSE3 `pshufb` nibble lookup over 16-byte chunks,
/// `psadbw` to fold. Same result as the AVX2 realization.
pub fn popcount(a: &[u8]) -> u64 {
    let chunks = a.len() / 16;
    // SAFETY: SSE2/SSSE3 are compiled in (module docs). Every load reads the
    // 16 bytes at `i * 16` with `i < chunks = len / 16`, so it is in bounds;
    // `loadu` needs no alignment.
    let mut sum = unsafe {
        let low_mask = _mm_set1_epi8(0x0f);
        let lookup = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
        let mut total = _mm_setzero_si128();
        let mut i = 0;
        while i < chunks {
            // Byte counters reach at most 8 per chunk; 31 chunks stay below
            // 256, so fold before they could wrap.
            let end = (i + 31).min(chunks);
            let mut local = _mm_setzero_si128();
            while i < end {
                let v = _mm_loadu_si128(a.as_ptr().add(i * 16) as *const __m128i);
                let lo = _mm_and_si128(v, low_mask);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), low_mask);
                let cnt = _mm_add_epi8(_mm_shuffle_epi8(lookup, lo), _mm_shuffle_epi8(lookup, hi));
                local = _mm_add_epi8(local, cnt);
                i += 1;
            }
            total = _mm_add_epi64(total, _mm_sad_epu8(local, _mm_setzero_si128()));
        }
        let mut lanes = [0u64; 2];
        _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, total);
        lanes[0] + lanes[1]
    };
    for &byte in &a[chunks * 16..] {
        sum += byte.count_ones() as u64;
    }
    sum
}

/// Signed int8 dot product, `Σ a[i] as i8 × b[i] as i8`, exact, over the first
/// `min(a.len(), b.len())` bytes. SSE4.1 `pmovsxbw` sign-extends each 16-byte
/// chunk to i16 and SSE2 `pmaddwd` multiplies pairwise into i32, exact for
/// every i8 pair; the i32 lanes are folded into an i64 every
/// `crate::simd_avx2::DOT_I8_FOLD` chunks, so no length can wrap them.
pub fn dot_i8(a: &[u8], b: &[u8]) -> i64 {
    let len = a.len().min(b.len());
    let (a, b) = (&a[..len], &b[..len]);
    let fold = crate::simd_avx2::DOT_I8_FOLD;
    let mut total = 0i64;
    for (ba, bb) in a.chunks(16 * fold).zip(b.chunks(16 * fold)) {
        let (ca, cb) = (ba.chunks_exact(16), bb.chunks_exact(16));
        let (ta, tb) = (ca.remainder(), cb.remainder());
        // SAFETY: SSE2/SSE4.1 are compiled in (module docs). Every chunk is
        // exactly 16 bytes, so each 16-byte `loadu` is in bounds; `loadu`
        // needs no alignment.
        let lanes = unsafe {
            let mut acc = _mm_setzero_si128();
            for (xa, xb) in ca.zip(cb) {
                let av = _mm_loadu_si128(xa.as_ptr() as *const __m128i);
                let bv = _mm_loadu_si128(xb.as_ptr() as *const __m128i);
                let lo = _mm_madd_epi16(_mm_cvtepi8_epi16(av), _mm_cvtepi8_epi16(bv));
                let hi = _mm_madd_epi16(
                    _mm_cvtepi8_epi16(_mm_srli_si128::<8>(av)),
                    _mm_cvtepi8_epi16(_mm_srli_si128::<8>(bv)),
                );
                acc = _mm_add_epi32(acc, _mm_add_epi32(lo, hi));
            }
            let mut v = [0i32; 4];
            _mm_storeu_si128(v.as_mut_ptr() as *mut __m128i, acc);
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

// ---------------------------------------------------------------------------
// U64x8 (array-backed; only these methods need AVX2 on the AVX2 arm)
// ---------------------------------------------------------------------------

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
        let spread = crate::simd_masking_ops::mask_byte_spread(keep);
        let mut out = self.0;
        // SAFETY: SSE2 is compiled in (module docs); every load and store is a 16-byte
        // unaligned access inside a 64-byte array. Byte `i` of `spread` repeats mask byte
        // `i / 8`, so testing bit `i % 8` against `BIT_IN_BYTE` gives 0xFF exactly where bit
        // `i` of `keep` is set. Quarter `q` covers bytes `16q..16q+16`, i.e. lanes `2q, 2q+1`,
        // which is what `sad_epu8` produces.
        unsafe {
            let bit = _mm_set1_epi64x(crate::simd_masking_ops::BIT_IN_BYTE as i64);
            let zero = _mm_setzero_si128();
            let (ps, pa) = (spread.as_ptr() as *const __m128i, a.0.as_ptr() as *const __m128i);
            let po = out.as_mut_ptr() as *mut __m128i;
            for q in 0..4 {
                let m = _mm_cmpeq_epi8(_mm_and_si128(_mm_loadu_si128(ps.add(q)), bit), bit);
                let kept = _mm_and_si128(_mm_loadu_si128(pa.add(q)), m);
                _mm_storeu_si128(po.add(q), _mm_add_epi64(_mm_loadu_si128(po.add(q)), _mm_sad_epu8(kept, zero)));
            }
        }
        Self(out)
    }
}

impl U64x8 {
    /// `(x << n) | (x >> (64 - n))` per 64-bit lane of one 256-bit half, with
    /// `1 <= n <= 63` guaranteed by the callers (see the AVX2 realization).
    #[inline(always)]
    pub(crate) fn rotl_half(v: __m256i, n: u32) -> __m256i {
        debug_assert!((1..=63).contains(&n));
        let (lo, hi) = split(v);
        // SAFETY: SSE2 is compiled in (module docs). Counts are in `1..=63`,
        // so neither shift is by 64 or more.
        unsafe {
            let l = _mm_cvtsi32_si128(n as i32);
            let r = _mm_cvtsi32_si128((64 - n) as i32);
            join(
                _mm_or_si128(_mm_sll_epi64(lo, l), _mm_srl_epi64(lo, r)),
                _mm_or_si128(_mm_sll_epi64(hi, l), _mm_srl_epi64(hi, r)),
            )
        }
    }

    /// Lane-wise `lo32(self) × lo32(rhs)` as an exact `u64` (`pmuludq`, four
    /// per vector). The high 32 bits of every input lane are ignored.
    #[inline(always)]
    pub fn mul_lo32(self, rhs: Self) -> Self {
        let mut o = [0u64; 8];
        // SAFETY: SSE2 is compiled in (module docs). `self.0`, `rhs.0` and `o`
        // are `[u64; 8]` (64 bytes); the four 16-byte loads and stores at byte
        // offsets 0, 16, 32, 48 are in bounds.
        unsafe {
            for k in 0..4 {
                let a = _mm_loadu_si128(self.0.as_ptr().add(2 * k) as *const __m128i);
                let b = _mm_loadu_si128(rhs.0.as_ptr().add(2 * k) as *const __m128i);
                _mm_storeu_si128(o.as_mut_ptr().add(2 * k) as *mut __m128i, _mm_mul_epu32(a, b));
            }
        }
        Self(o)
    }

    /// 8×8 transpose of `u64` words across eight registers:
    /// `out[i]` lane `j` == `rows[j]` lane `i`. AVX1 forms of the AVX2
    /// realization: `unpack{lo,hi}_pd` and `permute2f128`, which move the same
    /// 64-bit words without inspecting them.
    #[inline(always)]
    pub fn transpose8(rows: [Self; 8]) -> [Self; 8] {
        let load = |v: &Self, half: usize| -> __m256d {
            // SAFETY: AVX is compiled in (module docs); `v.0` is `[u64; 8]`
            // (64 bytes), so the 32-byte load at byte offset 0 or 32 is in
            // bounds; `loadu` needs no alignment.
            unsafe { _mm256_loadu_pd(v.0.as_ptr().add(4 * half) as *const f64) }
        };
        let mut out = [Self([0u64; 8]); 8];
        for bi in 0..2 {
            for bj in 0..2 {
                let h = |k: usize| load(&rows[4 * bi + k], bj);
                // SAFETY: AVX is compiled in (module docs); register-only ops.
                let c = unsafe {
                    let t0 = _mm256_unpacklo_pd(h(0), h(1));
                    let t1 = _mm256_unpackhi_pd(h(0), h(1));
                    let t2 = _mm256_unpacklo_pd(h(2), h(3));
                    let t3 = _mm256_unpackhi_pd(h(2), h(3));
                    [
                        _mm256_permute2f128_pd::<0x20>(t0, t2),
                        _mm256_permute2f128_pd::<0x20>(t1, t3),
                        _mm256_permute2f128_pd::<0x31>(t0, t2),
                        _mm256_permute2f128_pd::<0x31>(t1, t3),
                    ]
                };
                for (k, v) in c.into_iter().enumerate() {
                    // SAFETY: AVX is compiled in (module docs); `out[..].0` is
                    // `[u64; 8]`, so the 32-byte store at byte offset 0 or 32
                    // is in bounds.
                    unsafe { _mm256_storeu_pd(out[4 * bj + k].0.as_mut_ptr().add(4 * bi) as *mut f64, v) };
                }
            }
        }
        out
    }
}

/// Lane-wise variable left shift. Counts of 64 or more zero the lane, as
/// `VPSLLVQ` does on the AVX2 arm; callers keep counts below 64 (see the AVX2
/// realization for the contract). No SSE/AVX1 form exists, so this is per lane.
impl Shl<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        debug_assert!(rhs.0.iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        Self(core::array::from_fn(|i| if rhs.0[i] < 64 { self.0[i] << rhs.0[i] } else { 0 }))
    }
}

/// Lane-wise variable right shift; see the `Shl<Self>` impl above.
impl Shr<Self> for U64x8 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        debug_assert!(rhs.0.iter().all(|&n| n < 64), "U64x8 shift counts are a caller contract: < 64");
        Self(core::array::from_fn(|i| if rhs.0[i] < 64 { self.0[i] >> rhs.0[i] } else { 0 }))
    }
}

/// Lane-wise variable left shift. Counts of 32 or more zero the lane, as
/// `VPSLLVD` does on the AVX2 arm. No SSE/AVX1 form exists, so this is per
/// lane, like `U64x8`'s above.
impl Shl<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shl(self, rhs: Self) -> Self {
        debug_assert!(rhs.0.iter().all(|&n| n < 32), "U32x16 shift counts are a caller contract: < 32");
        Self(core::array::from_fn(|i| if rhs.0[i] < 32 { self.0[i] << rhs.0[i] } else { 0 }))
    }
}

/// Lane-wise variable right shift; see the `Shl<Self>` impl above.
impl Shr<Self> for U32x16 {
    type Output = Self;
    #[inline(always)]
    fn shr(self, rhs: Self) -> Self {
        debug_assert!(rhs.0.iter().all(|&n| n < 32), "U32x16 shift counts are a caller contract: < 32");
        Self(core::array::from_fn(|i| if rhs.0[i] < 32 { self.0[i] >> rhs.0[i] } else { 0 }))
    }
}

// ---------------------------------------------------------------------------
// U8x64 (array-backed)
// ---------------------------------------------------------------------------

impl U8x64 {
    /// Looks up every byte in a 256-entry `u16` table: lane `i` of the result
    /// is `table.entries()[self[i]]`.
    ///
    /// Returns the 32 values for bytes 0..32 and the 32 values for bytes
    /// 32..64, the same split as `U16x32::from_u8x64_lo` / `from_u8x64_hi`.
    ///
    /// AVX without AVX2 has no gather instruction, so each lane reads the
    /// table at the position its byte holds.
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
    /// AVX without AVX2 has no gather instruction, so each lane reads the
    /// table at the position its byte holds.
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
        let mut out = [0u8; 64];
        // SAFETY: SSE2 is compiled in (module docs); four 16-byte unaligned loads and stores
        // inside the 64-byte arrays.
        unsafe {
            let m = _mm_set1_epi8(0x0F);
            let (src, dst) = (self.0.as_ptr() as *const __m128i, out.as_mut_ptr() as *mut __m128i);
            for q in 0..4 {
                _mm_storeu_si128(dst.add(q), _mm_and_si128(_mm_loadu_si128(src.add(q)), m));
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
            let m = _mm_set1_epi8(0x0F);
            let (src, dst) = (self.0.as_ptr() as *const __m128i, out.as_mut_ptr() as *mut __m128i);
            for q in 0..4 {
                _mm_storeu_si128(dst.add(q), _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128(src.add(q)), 4), m));
            }
        }
        Self(out)
    }
}

// ---------------------------------------------------------------------------
// I16x32 (array-backed): the signed byte widen
// ---------------------------------------------------------------------------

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

    /// The 32 bytes of `bytes`, sign-extended to `i16` with SSE4.1 `pmovsxbw`, 8 bytes per
    /// 128-bit result.
    #[inline(always)]
    fn sign_extend_i8(bytes: &[i8; 32]) -> Self {
        let mut out = [0i16; 32];
        // SAFETY: SSE4.1 is compiled in (module docs). Each load reads 8 bytes at
        // `bytes[8q..]` (q < 4, 32 bytes); each store writes 8 lanes at `out[8q..]`.
        unsafe {
            let p = bytes.as_ptr();
            let o = out.as_mut_ptr() as *mut __m128i;
            for q in 0..4 {
                let b = _mm_loadl_epi64(p.add(8 * q) as *const __m128i);
                _mm_storeu_si128(o.add(q), _mm_cvtepi8_epi16(b));
            }
        }
        Self(out)
    }
}

// ---------------------------------------------------------------------------
// I32x16 (array-backed)
// ---------------------------------------------------------------------------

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
        // SAFETY: SSE2 is compiled in (module docs); every load and store is a 16-byte
        // unaligned access inside a 64-byte array. Even and odd bytes are widened into
        // separate 16-bit lanes (zero-extended for `a`, sign-extended for `b`), so the 16-bit
        // multiply-add sums exact products into i32 lanes: the even lanes give bytes 4j and
        // 4j+2, the odd lanes 4j+1 and 4j+3.
        unsafe {
            let low = _mm_set1_epi16(0x00FF);
            let (pa, pb) = (a.0.as_ptr() as *const __m128i, b.0.as_ptr() as *const __m128i);
            let po = out.as_mut_ptr() as *mut __m128i;
            for q in 0..4 {
                let (av, bv) = (_mm_loadu_si128(pa.add(q)), _mm_loadu_si128(pb.add(q)));
                let even = _mm_madd_epi16(_mm_and_si128(av, low), _mm_srai_epi16(_mm_slli_epi16(bv, 8), 8));
                let odd = _mm_madd_epi16(_mm_srli_epi16(av, 8), _mm_srai_epi16(bv, 8));
                let acc = _mm_add_epi32(_mm_loadu_si128(po.add(q)), _mm_add_epi32(even, odd));
                _mm_storeu_si128(po.add(q), acc);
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
        let spread = crate::simd_masking_ops::mask_byte_spread(keep);
        let mut kept = a.to_array();
        // SAFETY: SSE2 is compiled in (module docs); every load and store is a 16-byte
        // unaligned access inside a 64-byte array. Byte `i` of `spread` repeats mask byte
        // `i / 8`, so testing bit `i % 8` against `BIT_IN_BYTE` gives 0xFF exactly where
        // bit `i` of `keep` is set.
        unsafe {
            let bit = _mm_set1_epi64x(crate::simd_masking_ops::BIT_IN_BYTE as i64);
            let (ps, pk) = (spread.as_ptr() as *const __m128i, kept.as_mut_ptr() as *mut __m128i);
            for q in 0..4 {
                let m = _mm_cmpeq_epi8(_mm_and_si128(_mm_loadu_si128(ps.add(q)), bit), bit);
                _mm_storeu_si128(pk.add(q), _mm_and_si128(_mm_loadu_si128(pk.add(q)), m));
            }
        }
        self.dot4_u8_i8_add(U8x64::from_array(kept), b)
    }
}

impl I32x16 {
    /// `SaturatingRoundingDoublingHighMul` per lane (TFLM `fixedpoint.h`).
    /// AVX without AVX2 has no 256-bit integer multiply, so this arm goes
    /// lane by lane through [`crate::simd_fixedpoint::srdhm_i32`].
    #[inline]
    pub fn saturating_rounding_doubling_high_mul(self, b: Self) -> Self {
        let (a, b) = (self.to_array(), b.to_array());
        Self::from_array(core::array::from_fn(|i| crate::simd_fixedpoint::srdhm_i32(a[i], b[i])))
    }

    /// `RoundingDivideByPOT` per lane, per-lane exponent in `0..=31`.
    #[inline]
    pub fn rounding_divide_by_pot(self, exponent: Self) -> Self {
        let (x, e) = (self.to_array(), exponent.to_array());
        Self::from_array(core::array::from_fn(|i| crate::simd_fixedpoint::rounding_divide_by_pot_i32(x[i], e[i])))
    }

    /// `MultiplyByQuantizedMultiplier` (double rounding) per lane, with
    /// per-lane multiplier and shift.
    #[inline]
    pub fn multiply_by_quantized_multiplier(self, multiplier: Self, shift: Self) -> Self {
        let (x, m, s) = (self.to_array(), multiplier.to_array(), shift.to_array());
        Self::from_array(core::array::from_fn(|i| {
            crate::simd_fixedpoint::multiply_by_quantized_multiplier_i32(x[i], m[i], s[i])
        }))
    }

    /// Four 128-bit quarters of the 16 lanes.
    #[inline(always)]
    fn quarters(self) -> [__m128i; 4] {
        // SAFETY: SSE2 is compiled in (module docs); `self.0` is `[i32; 16]`
        // (64 bytes), so the 16-byte loads at byte offsets 0, 16, 32, 48 are in
        // bounds; `loadu` needs no alignment.
        core::array::from_fn(|k| unsafe { _mm_loadu_si128(self.0.as_ptr().add(4 * k) as *const __m128i) })
    }

    /// Horizontal signed minimum (`pminsd` tree, SSE4.1). Exact.
    #[inline(always)]
    pub fn reduce_min(self) -> i32 {
        let [a, b, c, d] = self.quarters();
        // SAFETY: SSE2/SSE4.1 are compiled in (module docs); register-only ops.
        unsafe {
            let m4 = _mm_min_epi32(_mm_min_epi32(a, b), _mm_min_epi32(c, d));
            let m2 = _mm_min_epi32(m4, _mm_shuffle_epi32::<0b01_00_11_10>(m4));
            let m1 = _mm_min_epi32(m2, _mm_shuffle_epi32::<0b00_00_00_01>(m2));
            _mm_cvtsi128_si32(m1)
        }
    }

    /// Horizontal signed maximum, the `pmaxsd` twin of [`Self::reduce_min`].
    #[inline(always)]
    pub fn reduce_max(self) -> i32 {
        let [a, b, c, d] = self.quarters();
        // SAFETY: SSE2/SSE4.1 are compiled in (module docs); register-only ops.
        unsafe {
            let m4 = _mm_max_epi32(_mm_max_epi32(a, b), _mm_max_epi32(c, d));
            let m2 = _mm_max_epi32(m4, _mm_shuffle_epi32::<0b01_00_11_10>(m4));
            let m1 = _mm_max_epi32(m2, _mm_shuffle_epi32::<0b00_00_00_01>(m2));
            _mm_cvtsi128_si32(m1)
        }
    }

    /// Lane-wise signed greater-than as a 16-bit mask, LSB-first (lane 0 is
    /// bit 0). Same contract as the AVX2 realization.
    #[inline(always)]
    pub fn gt_bitmask(self, other: Self) -> u16 {
        let a = self.quarters();
        let b = other.quarters();
        let mut m = 0u32;
        for k in 0..4 {
            // SAFETY: SSE/SSE2 are compiled in (module docs); register-only ops.
            let q = unsafe { _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(a[k], b[k]))) as u32 };
            m |= q << (4 * k);
        }
        m as u16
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
    /// Each 128-bit quarter turns its 4 mask bits into all-ones lanes and
    /// selects with `pblendvb` (SSE4.1).
    #[inline(always)]
    pub fn mask_blend(mask: u16, a: Self, b: Self) -> Self {
        let (qa, qb) = (a.quarters(), b.quarters());
        let mut o = [0i32; 16];
        for k in 0..4 {
            // SAFETY: SSE2/SSE4.1 are compiled in (module docs); the 16-byte
            // store at lane offset `4 * k` is inside the 64-byte array.
            unsafe {
                let bit = _mm_setr_epi32(1, 2, 4, 8);
                let nib = _mm_set1_epi32(((mask >> (4 * k)) & 0xF) as i32);
                let m = _mm_cmpeq_epi32(_mm_and_si128(nib, bit), bit);
                _mm_storeu_si128(o.as_mut_ptr().add(4 * k) as *mut __m128i, _mm_blendv_epi8(qa[k], qb[k], m));
            }
        }
        Self(o)
    }
}

// ---------------------------------------------------------------------------
// U16x16 (native __m256i)
// ---------------------------------------------------------------------------

impl U16x16 {
    /// Logical right shift of each 16-bit lane by `imm` (any count; 16 or more
    /// gives 0, as on the AVX2 arm).
    #[inline(always)]
    pub fn shr(self, imm: u32) -> Self {
        let (lo, hi) = split(self.0);
        // SAFETY: SSE2 is compiled in (module docs); register-only ops.
        unsafe {
            let c = _mm_cvtsi32_si128(imm as i32);
            Self(join(_mm_srl_epi16(lo, c), _mm_srl_epi16(hi, c)))
        }
    }

    /// Logical left shift of each 16-bit lane by `imm` (any count).
    #[inline(always)]
    pub fn shl(self, imm: u32) -> Self {
        let (lo, hi) = split(self.0);
        // SAFETY: SSE2 is compiled in (module docs); register-only ops.
        unsafe {
            let c = _mm_cvtsi32_si128(imm as i32);
            Self(join(_mm_sll_epi16(lo, c), _mm_sll_epi16(hi, c)))
        }
    }

    /// Multiply, keep the low 16 bits (wrapping).
    #[inline(always)]
    pub fn mullo(self, other: Self) -> Self {
        Self(halves2!(_mm_mullo_epi16, self.0, other.0))
    }

    /// Cross-128-bit-lane permute; `IMM` has `_mm256_permute2x128_si256`'s
    /// meaning. AVX1's `permute2f128` moves the same 128-bit halves.
    #[inline(always)]
    pub fn permute2x128<const IMM: i32>(self, other: Self) -> Self {
        // SAFETY: AVX is compiled in (module docs); register-only op.
        Self(unsafe { _mm256_permute2f128_si256::<IMM>(self.0, other.0) })
    }

    /// Blend 32-bit dwords from `self`/`other` per `IMM`
    /// (`_mm256_blend_epi32`'s meaning; bit `i` set takes dword `i` from
    /// `other`). AVX1's `blend_ps` selects the same dwords.
    #[inline(always)]
    pub fn blend_epi32<const IMM: i32>(self, other: Self) -> Self {
        // SAFETY: AVX is compiled in (module docs); casts and a blend on
        // registers only.
        Self(unsafe {
            _mm256_castps_si256(_mm256_blend_ps::<IMM>(_mm256_castsi256_ps(self.0), _mm256_castsi256_ps(other.0)))
        })
    }

    /// Zero-extend the low 8 × u16 lanes to f32.
    #[inline(always)]
    pub fn to_f32x8_lo(self) -> F32x8 {
        F32x8(widen_u16_to_f32(split(self.0).0))
    }

    /// Zero-extend the high 8 × u16 lanes to f32.
    #[inline(always)]
    pub fn to_f32x8_hi(self) -> F32x8 {
        F32x8(widen_u16_to_f32(split(self.0).1))
    }
}

/// 8 × u16 (one xmm) → 8 × f32 (one ymm), exact.
#[inline(always)]
fn widen_u16_to_f32(v: __m128i) -> __m256 {
    // SAFETY: SSE2/SSE4.1 and AVX are compiled in (module docs); register-only
    // ops. `pmovzxwd` widens the low four lanes; the byte shift moves the high
    // four into place first.
    unsafe {
        let lo = _mm_cvtepu16_epi32(v);
        let hi = _mm_cvtepu16_epi32(_mm_srli_si128::<8>(v));
        _mm256_cvtepi32_ps(join(lo, hi))
    }
}

impl Add for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(halves2!(_mm_add_epi16, self.0, rhs.0))
    }
}
impl Sub for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(halves2!(_mm_sub_epi16, self.0, rhs.0))
    }
}
impl Mul for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mullo(rhs)
    }
}
impl AddAssign for U16x16 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl SubAssign for U16x16 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl BitAnd for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        Self(bits_ps!(_mm256_and_ps, self.0, rhs.0))
    }
}
impl BitOr for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(bits_ps!(_mm256_or_ps, self.0, rhs.0))
    }
}
impl BitXor for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(bits_ps!(_mm256_xor_ps, self.0, rhs.0))
    }
}
impl BitAndAssign for U16x16 {
    #[inline(always)]
    fn bitand_assign(&mut self, rhs: Self) {
        *self = *self & rhs;
    }
}
impl BitOrAssign for U16x16 {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}
impl BitXorAssign for U16x16 {
    #[inline(always)]
    fn bitxor_assign(&mut self, rhs: Self) {
        *self = *self ^ rhs;
    }
}
impl Not for U16x16 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self {
        // SAFETY: AVX is compiled in (module docs); register-only op.
        let ones = unsafe { _mm256_set1_epi16(-1) };
        Self(bits_ps!(_mm256_xor_ps, self.0, ones))
    }
}

// ---------------------------------------------------------------------------
// U8x32 (native __m256i)
// ---------------------------------------------------------------------------

impl U8x32 {
    /// Horizontal byte sum as u64 (does not wrap at 2^8).
    #[inline(always)]
    pub fn sum_bytes_u64(self) -> u64 {
        let (lo, hi) = split(self.0);
        let mut t = [0u64; 4];
        // SAFETY: SSE2 is compiled in (module docs); `t` is `[u64; 4]`
        // (32 bytes), so the two 16-byte stores at byte offsets 0 and 16 are
        // in bounds.
        unsafe {
            let z = _mm_setzero_si128();
            _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, _mm_sad_epu8(lo, z));
            _mm_storeu_si128(t.as_mut_ptr().add(2) as *mut __m128i, _mm_sad_epu8(hi, z));
        }
        t[0] + t[1] + t[2] + t[3]
    }

    /// Lane-wise unsigned min.
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        Self(halves2!(_mm_min_epu8, self.0, other.0))
    }

    /// Lane-wise unsigned max.
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        Self(halves2!(_mm_max_epu8, self.0, other.0))
    }

    /// Per-lane equality as a 32-bit mask (bit `i` set iff `self[i] == other[i]`).
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u32 {
        movemask_epi8_256(halves2!(_mm_cmpeq_epi8, self.0, other.0))
    }

    /// Per-lane unsigned greater-than as a 32-bit mask (signed compare after
    /// flipping the sign bit of both operands, as on the AVX2 arm).
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u32 {
        // SAFETY: AVX is compiled in (module docs); register-only op.
        let bias = unsafe { _mm256_set1_epi8(i8::MIN) };
        let a = bits_ps!(_mm256_xor_ps, self.0, bias);
        let b = bits_ps!(_mm256_xor_ps, other.0, bias);
        movemask_epi8_256(halves2!(_mm_cmpgt_epi8, a, b))
    }

    /// MSB of each lane as a 32-bit mask.
    #[inline(always)]
    pub fn movemask(self) -> u32 {
        movemask_epi8_256(self.0)
    }

    /// Per-lane saturating unsigned add.
    #[inline(always)]
    pub fn saturating_add(self, other: Self) -> Self {
        Self(halves2!(_mm_adds_epu8, self.0, other.0))
    }

    /// Per-lane saturating unsigned sub.
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        Self(halves2!(_mm_subs_epu8, self.0, other.0))
    }

    /// Per-lane unsigned rounded average, `(a + b + 1) >> 1`.
    #[inline(always)]
    pub fn pairwise_avg(self, other: Self) -> Self {
        Self(halves2!(_mm_avg_epu8, self.0, other.0))
    }

    /// Right shift each 16-bit lane by `imm` bits (any count).
    #[inline(always)]
    pub fn shr_epi16(self, imm: u32) -> Self {
        let (lo, hi) = split(self.0);
        // SAFETY: SSE2 is compiled in (module docs); register-only ops.
        unsafe {
            let c = _mm_cvtsi32_si128(imm as i32);
            Self(join(_mm_srl_epi16(lo, c), _mm_srl_epi16(hi, c)))
        }
    }

    /// Left shift each 16-bit lane by `imm` bits (any count).
    #[inline(always)]
    pub fn shl_epi16(self, imm: u32) -> Self {
        let (lo, hi) = split(self.0);
        // SAFETY: SSE2 is compiled in (module docs); register-only ops.
        unsafe {
            let c = _mm_cvtsi32_si128(imm as i32);
            Self(join(_mm_sll_epi16(lo, c), _mm_sll_epi16(hi, c)))
        }
    }

    /// Within-128-bit-lane byte shuffle with `_mm256_shuffle_epi8`'s meaning:
    /// `pshufb` on each half is exactly that.
    #[inline(always)]
    pub fn shuffle_bytes(self, idx: Self) -> Self {
        Self(halves2!(_mm_shuffle_epi8, self.0, idx.0))
    }

    /// Interleave the low 8 bytes of each 128-bit half.
    #[inline(always)]
    pub fn unpack_lo_epi8(self, other: Self) -> Self {
        Self(halves2!(_mm_unpacklo_epi8, self.0, other.0))
    }

    /// Interleave the high 8 bytes of each 128-bit half.
    #[inline(always)]
    pub fn unpack_hi_epi8(self, other: Self) -> Self {
        Self(halves2!(_mm_unpackhi_epi8, self.0, other.0))
    }

    /// Select `a` where the mask lane's MSB is set, else `b`.
    #[inline(always)]
    pub fn mask_blend(mask: Self, a: Self, b: Self) -> Self {
        let (ml, mh) = split(mask.0);
        let (al, ah) = split(a.0);
        let (bl, bh) = split(b.0);
        // SAFETY: SSE4.1 is compiled in (module docs); register-only ops.
        Self(unsafe { join(_mm_blendv_epi8(bl, al, ml), _mm_blendv_epi8(bh, ah, mh)) })
    }
}

impl BitAnd for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self {
        Self(bits_ps!(_mm256_and_ps, self.0, rhs.0))
    }
}
impl BitOr for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(bits_ps!(_mm256_or_ps, self.0, rhs.0))
    }
}
impl BitXor for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self {
        Self(bits_ps!(_mm256_xor_ps, self.0, rhs.0))
    }
}
/// Wrapping add (use `saturating_add` to clamp).
impl Add for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(halves2!(_mm_add_epi8, self.0, rhs.0))
    }
}
/// Wrapping sub (use `saturating_sub` to clamp).
impl Sub for U8x32 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(halves2!(_mm_sub_epi8, self.0, rhs.0))
    }
}

// ---------------------------------------------------------------------------
// I8x32 / I16x16 (native __m256i, defined in simd_avx512.rs)
// ---------------------------------------------------------------------------

impl I8x32 {
    /// Wrapping lane-wise add.
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(halves2!(_mm_add_epi8, self.0, other.0))
    }

    /// Wrapping lane-wise sub.
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(halves2!(_mm_sub_epi8, self.0, other.0))
    }

    /// Lane-wise signed min (SSE4.1).
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(halves2!(_mm_min_epi8, self.0, other.0))
    }

    /// Lane-wise signed max (SSE4.1).
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(halves2!(_mm_max_epi8, self.0, other.0))
    }

    /// Lane-wise signed `self > other` as a 32-bit mask (lane 0 is bit 0).
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u32 {
        movemask_epi8_256(halves2!(_mm_cmpgt_epi8, self.0, other.0))
    }

    /// Lane-wise `|x|` clamped to `i8::MAX` (`i8::MIN` → `i8::MAX`), via
    /// SSSE3 `pabsb` then an unsigned min with `0x7f`.
    #[inline(always)]
    pub fn saturating_abs(self) -> Self {
        let (lo, hi) = split(self.0);
        // SAFETY: SSE2/SSSE3 are compiled in (module docs); register-only ops.
        unsafe {
            let cap = _mm_set1_epi8(0x7f);
            Self(join(_mm_min_epu8(_mm_abs_epi8(lo), cap), _mm_min_epu8(_mm_abs_epi8(hi), cap)))
        }
    }
}

impl Add for I8x32 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        I8x32::add(self, rhs)
    }
}
impl Sub for I8x32 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        I8x32::sub(self, rhs)
    }
}
impl AddAssign for I8x32 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = I8x32::add(*self, rhs);
    }
}
impl SubAssign for I8x32 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = I8x32::sub(*self, rhs);
    }
}

impl I16x16 {
    /// Wrapping lane-wise add.
    #[inline(always)]
    pub fn add(self, other: Self) -> Self {
        Self(halves2!(_mm_add_epi16, self.0, other.0))
    }

    /// Wrapping lane-wise sub.
    #[inline(always)]
    pub fn sub(self, other: Self) -> Self {
        Self(halves2!(_mm_sub_epi16, self.0, other.0))
    }

    /// Lane-wise signed min.
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        Self(halves2!(_mm_min_epi16, self.0, other.0))
    }

    /// Lane-wise signed max.
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        Self(halves2!(_mm_max_epi16, self.0, other.0))
    }

    /// Lane-wise signed `self > other` as a 16-bit mask (lane 0 is bit 0).
    #[inline(always)]
    pub fn cmp_gt(self, other: Self) -> u16 {
        let (al, ah) = split(self.0);
        let (bl, bh) = split(other.0);
        // SAFETY: SSE2 is compiled in (module docs); register-only ops.
        // `packs` narrows each all-ones/all-zeros 16-bit lane to one byte,
        // low half's lanes first, so the byte mask is the lane mask in order.
        unsafe {
            let packed = _mm_packs_epi16(_mm_cmpgt_epi16(al, bl), _mm_cmpgt_epi16(ah, bh));
            _mm_movemask_epi8(packed) as u16
        }
    }
}

impl Add for I16x16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        I16x16::add(self, rhs)
    }
}
impl Sub for I16x16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        I16x16::sub(self, rhs)
    }
}
impl AddAssign for I16x16 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = I16x16::add(*self, rhs);
    }
}
impl SubAssign for I16x16 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = I16x16::sub(*self, rhs);
    }
}

// ---------------------------------------------------------------------------
// U16x32 (64-byte array) — the AVX2-gated methods, as four 128-bit quarters
// ---------------------------------------------------------------------------

impl U16x32 {
    /// The four 128-bit quarters of the 64-byte array (lanes 0..8, 8..16,
    /// 16..24, 24..32).
    #[inline(always)]
    fn quarters(self) -> [__m128i; 4] {
        // SAFETY: SSE2 is compiled in (module docs). The array is 64 bytes, so
        // four 16-byte unaligned loads are in bounds.
        unsafe {
            let p = self.0.as_ptr() as *const __m128i;
            [_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)), _mm_loadu_si128(p.add(2)), _mm_loadu_si128(p.add(3))]
        }
    }

    #[inline(always)]
    fn from_quarters(q: [__m128i; 4]) -> Self {
        let mut o = [0u16; 32];
        // SAFETY: four 16-byte stores into a 64-byte array.
        unsafe {
            let p = o.as_mut_ptr() as *mut __m128i;
            _mm_storeu_si128(p, q[0]);
            _mm_storeu_si128(p.add(1), q[1]);
            _mm_storeu_si128(p.add(2), q[2]);
            _mm_storeu_si128(p.add(3), q[3]);
        }
        Self(o)
    }

    #[inline(always)]
    fn zip(self, other: Self, f: impl Fn(__m128i, __m128i) -> __m128i) -> Self {
        let a = self.quarters();
        let b = other.quarters();
        Self::from_quarters([f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])])
    }

    /// One bit per lane for two adjacent quarters of compare results.
    #[inline(always)]
    fn bits16(lo: __m128i, hi: __m128i) -> u32 {
        // SAFETY: SSE2 is compiled in (module docs); register-only ops.
        unsafe { _mm_movemask_epi8(_mm_packs_epi16(lo, hi)) as u32 & 0xFFFF }
    }

    #[inline(always)]
    fn mask(self, other: Self, f: impl Fn(__m128i, __m128i) -> __m128i) -> u32 {
        let a = self.quarters();
        let b = other.quarters();
        Self::bits16(f(a[0], b[0]), f(a[1], b[1])) | (Self::bits16(f(a[2], b[2]), f(a[3], b[3])) << 16)
    }

    /// Per-lane unsigned minimum.
    #[inline(always)]
    pub fn simd_min(self, other: Self) -> Self {
        // SAFETY: SSE4.1 is compiled in (module docs); register-only op.
        self.zip(other, |a, b| unsafe { _mm_min_epu16(a, b) })
    }

    /// Per-lane unsigned maximum.
    #[inline(always)]
    pub fn simd_max(self, other: Self) -> Self {
        // SAFETY: SSE4.1 is compiled in (module docs); register-only op.
        self.zip(other, |a, b| unsafe { _mm_max_epu16(a, b) })
    }

    /// Per-lane addition clamped at `u16::MAX`.
    #[inline(always)]
    pub fn saturating_add(self, other: Self) -> Self {
        // SAFETY: SSE2 is compiled in (module docs); register-only op.
        self.zip(other, |a, b| unsafe { _mm_adds_epu16(a, b) })
    }

    /// Per-lane subtraction clamped at 0.
    #[inline(always)]
    pub fn saturating_sub(self, other: Self) -> Self {
        // SAFETY: SSE2 is compiled in (module docs); register-only op.
        self.zip(other, |a, b| unsafe { _mm_subs_epu16(a, b) })
    }

    /// Per-lane equality as a bitmask, lane `i` in bit `i`.
    #[inline(always)]
    pub fn cmpeq_mask(self, other: Self) -> u32 {
        // SAFETY: SSE2 is compiled in (module docs); register-only op.
        self.mask(other, |a, b| unsafe { _mm_cmpeq_epi16(a, b) })
    }

    /// Per-lane unsigned `self > other` as a bitmask, lane `i` in bit `i`.
    #[inline(always)]
    pub fn cmpgt_mask(self, other: Self) -> u32 {
        // `a > b` unsigned is `max(a, b) == a` and `a != b`.
        // SAFETY: SSE4.1 is compiled in (module docs); register-only ops.
        self.mask(other, |a, b| unsafe {
            _mm_andnot_si128(_mm_cmpeq_epi16(a, b), _mm_cmpeq_epi16(_mm_max_epu16(a, b), a))
        })
    }

    /// Smallest lane.
    #[inline(always)]
    pub fn reduce_min(self) -> u16 {
        let q = self.quarters();
        // SAFETY: SSE4.1 is compiled in (module docs); register-only ops.
        unsafe {
            let m = _mm_min_epu16(_mm_min_epu16(q[0], q[1]), _mm_min_epu16(q[2], q[3]));
            (_mm_cvtsi128_si32(_mm_minpos_epu16(m)) & 0xFFFF) as u16
        }
    }

    /// Largest lane.
    #[inline(always)]
    pub fn reduce_max(self) -> u16 {
        let q = self.quarters();
        // max(x) == !min(!x).
        // SAFETY: SSE4.1 is compiled in (module docs); register-only ops.
        unsafe {
            let m = _mm_max_epu16(_mm_max_epu16(q[0], q[1]), _mm_max_epu16(q[2], q[3]));
            let inv = _mm_xor_si128(m, _mm_set1_epi32(-1));
            !((_mm_cvtsi128_si32(_mm_minpos_epu16(inv)) & 0xFFFF) as u16)
        }
    }

    /// Lanes 0..16 converted to `f32`.
    #[inline(always)]
    pub fn to_f32x16_lo(self) -> F32x16 {
        let q = self.quarters();
        Self::quarters_to_f32x16(q[0], q[1])
    }

    /// Lanes 16..32 converted to `f32`.
    #[inline(always)]
    pub fn to_f32x16_hi(self) -> F32x16 {
        let q = self.quarters();
        Self::quarters_to_f32x16(q[2], q[3])
    }

    #[inline(always)]
    fn quarters_to_f32x16(a: __m128i, b: __m128i) -> F32x16 {
        // SAFETY: SSE4.1 and AVX are compiled in (module docs); register-only
        // ops. `cvtepu16_epi32` widens the low four lanes; the high four are
        // brought down by a whole-register 8-byte shift, which moves no byte
        // within a lane.
        unsafe {
            let f = |v: __m128i| -> __m256 {
                let lo = _mm_cvtepi32_ps(_mm_cvtepu16_epi32(v));
                let hi = _mm_cvtepi32_ps(_mm_cvtepu16_epi32(_mm_srli_si128::<8>(v)));
                _mm256_set_m128(hi, lo)
            };
            F32x16(F32x8(f(a)), F32x8(f(b)))
        }
    }
}
