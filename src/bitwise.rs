//! Bitwise operations: Hamming distance, popcount, batch operations.
//!
//! SIMD-accelerated via runtime CPU detection.

use crate::imp_prelude::*;

/// Bitwise distance operations on u8 arrays.
///
/// # Example
///
/// ```
/// use ndarray::prelude::*;
/// use ndarray::hpc::bitwise::BitwiseOps;
///
/// let a = array![0xFFu8, 0x00];
/// let b = array![0x0Fu8, 0xF0];
/// assert_eq!(a.hamming_distance(&b), 8);
/// ```
pub trait BitwiseOps {
    /// Hamming distance: number of differing bits.
    fn hamming_distance(&self, other: &Self) -> u64;

    /// Population count: total number of 1-bits.
    fn popcount(&self) -> u64;

    /// Batch Hamming distance: treats self and other as concatenated vectors
    /// of `vec_len` bytes each, computes Hamming distance for each pair.
    fn hamming_distance_batch(&self, other: &Self, vec_len: usize, count: usize) -> Vec<u64>;

    /// Query-vs-database batch: compute Hamming distance between `self` (query)
    /// and each row of `database` (flat contiguous slice of `n_candidates * vec_len` bytes).
    ///
    /// This is the hot-path for cascade search — zero allocation, SIMD-accelerated.
    fn hamming_query_batch(&self, database: &[u8], vec_len: usize) -> Vec<u64>;

    /// Hamming top-k: find the k nearest vectors by Hamming distance.
    ///
    /// `candidates` is a flat u8 slice of `n_candidates * vec_len` bytes.
    /// Returns `(indices, distances)` sorted by distance ascending.
    fn hamming_top_k(&self, candidates: &[u8], vec_len: usize, k: usize) -> (Vec<usize>, Vec<u64>);
}

fn popcount_scalar(data: &[u8]) -> u64 {
    let mut count = 0u64;
    for &byte in data {
        count += byte.count_ones() as u64;
    }
    count
}

/// Byte-wise reference — the test oracle for every tier.
#[cfg(test)]
fn hamming_scalar(a: &[u8], b: &[u8]) -> u64 {
    let n = a.len().min(b.len());
    let mut count = 0u64;
    for i in 0..n {
        count += (a[i] ^ b[i]).count_ones() as u64;
    }
    count
}

/// Hamming distance through the `U64x8` polyfill — every backend, no
/// runtime gate. 64-byte chunks are read as eight `u64` words, XORed and
/// counted with [`U64x8::popcnt`](crate::simd::U64x8::popcnt), which each
/// realization lowers natively: VPOPCNTQ when `avx512vpopcntdq` is compiled
/// in, `vcntq_u8` on NEON, `i8x16_popcnt` on wasm simd128, a per-lane
/// `count_ones` on the AVX2 and scalar builds. Lane totals stay in the
/// accumulator and are reduced once at the end.
///
/// Byte order of the word load does not matter: popcount of an XOR is
/// invariant under any permutation of the bits, so `from_le_bytes` is used
/// only because it is a plain load on every target this crate supports.
///
/// Measures the common prefix when the lengths differ, like `hamming_scalar`.
fn hamming_u64x8(a: &[u8], b: &[u8]) -> u64 {
    use crate::simd::U64x8;

    let n = a.len().min(b.len());
    let (ca, ta) = a[..n].as_chunks::<64>();
    let (cb, tb) = b[..n].as_chunks::<64>();
    let words = |c: &[u8; 64]| -> [u64; 8] {
        core::array::from_fn(|i| u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap()))
    };
    let mut acc = U64x8::splat(0);
    for (x, y) in ca.iter().zip(cb) {
        acc += (U64x8::from_array(words(x)) ^ U64x8::from_array(words(y))).popcnt();
    }
    let tail: u64 = ta
        .iter()
        .zip(tb)
        .map(|(x, y)| u64::from((x ^ y).count_ones()))
        .sum();
    acc.reduce_sum() + tail
}

/// AVX-512 BW hamming using 512-bit vpshufb — 64 bytes per iteration.
/// Works on any CPU with avx512bw (no VPOPCNTDQ required).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn hamming_avx512bw(a: &[u8], b: &[u8]) -> u64 {
    use crate::simd::U8x64;

    let n = a.len().min(b.len());
    let mut total = 0u64;

    // vpshufb LUT: popcount of each nibble (replicated across 64B)
    let lookup = U8x64::nibble_popcount_lut();
    let low_mask = U8x64::splat(0x0f);
    let mut acc = U8x64::splat(0);
    let mut i = 0;
    let mut inner_count = 0u32;

    while i + 64 <= n {
        let va = U8x64::from_slice(&a[i..]);
        let vb = U8x64::from_slice(&b[i..]);
        let xor = va ^ vb;

        let lo = xor & low_mask;
        let hi = xor.shr_epi16(4) & low_mask;
        let popcnt_lo = lookup.shuffle_bytes(lo);
        let popcnt_hi = lookup.shuffle_bytes(hi);
        acc += popcnt_lo + popcnt_hi;

        i += 64;
        inner_count += 1;
        // Flush u8 accumulators before overflow (max 255/8 ≈ 31 iterations)
        if inner_count >= 30 {
            total += acc.sum_bytes_u64();
            acc = U8x64::splat(0);
            inner_count = 0;
        }
    }

    if inner_count > 0 {
        total += acc.sum_bytes_u64();
    }

    // Remainder
    while i < n {
        total += (a[i] ^ b[i]).count_ones() as u64;
        i += 1;
    }
    total
}

/// AVX-512 BW popcount using 512-bit vpshufb — 64 bytes per iteration.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn popcount_avx512bw(a: &[u8]) -> u64 {
    use crate::simd::U8x64;

    let n = a.len();
    let mut total = 0u64;

    let lookup = U8x64::nibble_popcount_lut();
    let low_mask = U8x64::splat(0x0f);
    let mut acc = U8x64::splat(0);
    let mut i = 0;
    let mut inner_count = 0u32;

    while i + 64 <= n {
        let va = U8x64::from_slice(&a[i..]);
        let lo = va & low_mask;
        let hi = va.shr_epi16(4) & low_mask;
        let popcnt_lo = lookup.shuffle_bytes(lo);
        let popcnt_hi = lookup.shuffle_bytes(hi);
        acc += popcnt_lo + popcnt_hi;

        i += 64;
        inner_count += 1;
        if inner_count >= 30 {
            total += acc.sum_bytes_u64();
            acc = U8x64::splat(0);
            inner_count = 0;
        }
    }

    if inner_count > 0 {
        total += acc.sum_bytes_u64();
    }

    while i < n {
        total += a[i].count_ones() as u64;
        i += 1;
    }
    total
}

/// Hamming distance on raw slices — dispatches to VPOPCNTDQ → AVX-512BW → the `U64x8` polyfill.
///
/// Public API for callers that operate on raw `&[u8]` without ndarray arrays.
pub fn hamming_distance_raw(a: &[u8], b: &[u8]) -> u64 {
    dispatch_hamming(a, b)
}

/// Bytes per early-exit block in [`hamming_distance_within`]. Each block is
/// counted by the same runtime-dispatched kernel [`hamming_distance_raw`]
/// uses, so the per-block work keeps the best available lowering; 256 bytes
/// is 2048 bits, four full 512-bit chunks per block.
const HAMMING_WITHIN_BLOCK: usize = 256;

/// Hamming distance with an early exit: `Some(d)` if the distance `d` is at
/// most `max`, `None` otherwise.
///
/// Exact, not approximate: the running total only grows, so once it exceeds
/// `max` the final distance must too, and the remaining bytes are skipped.
/// The check happens after every `HAMMING_WITHIN_BLOCK`-byte block, so a
/// reject costs at most one block beyond the point where the budget ran out.
/// Like [`hamming_distance_raw`], unequal lengths measure the common prefix.
///
/// # Example
///
/// ```
/// use ndarray::bitwise::hamming_distance_within;
///
/// let a = [0xFFu8; 512];
/// let b = [0x00u8; 512];
/// assert_eq!(hamming_distance_within(&a, &b, 4096), Some(4096));
/// assert_eq!(hamming_distance_within(&a, &b, 4095), None);
/// ```
pub fn hamming_distance_within(a: &[u8], b: &[u8], max: u64) -> Option<u64> {
    let n = a.len().min(b.len());
    let mut total = 0u64;
    for (x, y) in a[..n]
        .chunks(HAMMING_WITHIN_BLOCK)
        .zip(b[..n].chunks(HAMMING_WITHIN_BLOCK))
    {
        total += dispatch_hamming(x, y);
        if total > max {
            return None;
        }
    }
    Some(total)
}

/// Population count on raw slice.
pub fn popcount_raw(a: &[u8]) -> u64 {
    dispatch_popcount(a)
}

/// Query-vs-database batch Hamming on raw slices — zero allocation.
///
/// `database` is `num_rows * row_bytes` contiguous bytes.
/// Returns a Vec of `num_rows` Hamming distances.
pub fn hamming_batch_raw(query: &[u8], database: &[u8], num_rows: usize, row_bytes: usize) -> Vec<u64> {
    dispatch_hamming_batch(query, database, num_rows, row_bytes)
}

/// Top-k nearest neighbors by Hamming distance on raw slices.
///
/// Returns (indices, distances) of the k closest rows in the database.
/// Uses `select_nth_unstable` for O(n) partial sort instead of O(n log n).
pub fn hamming_top_k_raw(
    query: &[u8], database: &[u8], num_rows: usize, row_bytes: usize, k: usize,
) -> (Vec<usize>, Vec<u64>) {
    let distances = dispatch_hamming_batch(query, database, num_rows, row_bytes);
    let k = k.min(num_rows);
    if k == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut indexed: Vec<(usize, u64)> = distances.into_iter().enumerate().collect();
    indexed.select_nth_unstable_by_key(k.saturating_sub(1), |&(_, d)| d);
    indexed.truncate(k);
    indexed.sort_unstable_by_key(|&(_, d)| d);
    let indices = indexed.iter().map(|&(i, _)| i).collect();
    let dists = indexed.iter().map(|&(_, d)| d).collect();
    (indices, dists)
}

fn dispatch_hamming(a: &[u8], b: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // Compile-time dispatch: the build's target features pick the kernel.
        if cfg!(all(target_feature = "avx512vpopcntdq", target_feature = "avx512bw")) {
            // SAFETY: the build targets VPOPCNTDQ + BW
            return unsafe { crate::backend::kernels_avx512::hamming_distance(a, b) };
        }
        if cfg!(target_feature = "avx512bw") {
            // SAFETY: the build targets AVX-512 BW — uses 512-bit vpshufb (64B/iter)
            return unsafe { hamming_avx512bw(a, b) };
        }
    }
    hamming_u64x8(a, b)
}

fn dispatch_popcount(a: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // Compile-time dispatch: the build's target features pick the kernel.
        if cfg!(target_feature = "avx512vpopcntdq") {
            // SAFETY: the build targets VPOPCNTDQ
            return unsafe { crate::backend::kernels_avx512::popcount(a) };
        }
        if cfg!(target_feature = "avx512bw") {
            // SAFETY: the build targets AVX-512 BW — uses 512-bit vpshufb
            return unsafe { popcount_avx512bw(a) };
        }
    }
    popcount_scalar(a)
}

fn dispatch_hamming_batch(query: &[u8], database: &[u8], num_rows: usize, row_bytes: usize) -> Vec<u64> {
    #[cfg(target_arch = "x86_64")]
    {
        if cfg!(all(target_feature = "avx512vpopcntdq", target_feature = "avx512bw")) {
            // SAFETY: the build targets VPOPCNTDQ + BW
            return unsafe { crate::backend::kernels_avx512::hamming_batch(query, database, num_rows, row_bytes) };
        }
    }
    // Fallback: per-row dispatch (will pick avx512bw or avx2 per row)
    (0..num_rows)
        .map(|i| {
            let start = i * row_bytes;
            dispatch_hamming(query, &database[start..start + row_bytes])
        })
        .collect()
}

/// Count set bits across an array of u64 words.
/// More efficient than reinterpreting as bytes — works on native u64s directly.
///
/// Runs through the `U64x8` polyfill: eight words per step, counted with
/// [`U64x8::popcnt`](crate::simd::U64x8::popcnt) (VPOPCNTQ / `vcntq_u8` /
/// `i8x16_popcnt` / per-lane `count_ones`, whichever the build realizes),
/// lane totals reduced once at the end. A lane can hold at most
/// `64 * words.len() / 8` — no overflow for any slice that fits in memory.
pub fn popcount_batch_u64(words: &[u64]) -> u64 {
    use crate::simd::U64x8;

    let (chunks, tail) = words.as_chunks::<{ U64x8::LANES }>();
    let mut acc = U64x8::splat(0);
    for c in chunks {
        acc += U64x8::from_array(*c).popcnt();
    }
    acc.reduce_sum() + tail.iter().map(|w| u64::from(w.count_ones())).sum::<u64>()
}

/// Per-word popcount: returns count of set bits in each u64.
pub fn popcount_per_word(words: &[u64]) -> Vec<u32> {
    words.iter().map(|w| w.count_ones()).collect()
}

/// Batch AND + popcount: for each word, compute (word & mask).count_ones().
/// Used for "count blocks matching a property mask in each palette group."
pub fn masked_popcount_batch(words: &[u64], mask: u64) -> Vec<u32> {
    words.iter().map(|w| (w & mask).count_ones()).collect()
}

/// Total masked popcount across all words.
pub fn masked_popcount_total(words: &[u64], mask: u64) -> u64 {
    words.iter().map(|w| (w & mask).count_ones() as u64).sum()
}

impl<S> BitwiseOps for ArrayBase<S, Ix1>
where
    S: Data<Elem = u8>,
{
    fn hamming_distance(&self, other: &Self) -> u64 {
        if let (Some(a), Some(b)) = (self.as_slice(), other.as_slice()) {
            dispatch_hamming(a, b)
        } else {
            let n = self.len().min(other.len());
            let mut count = 0u64;
            for i in 0..n {
                count += (self[i] ^ other[i]).count_ones() as u64;
            }
            count
        }
    }

    fn popcount(&self) -> u64 {
        if let Some(s) = self.as_slice() {
            dispatch_popcount(s)
        } else {
            self.iter().map(|&b| b.count_ones() as u64).sum()
        }
    }

    fn hamming_distance_batch(&self, other: &Self, vec_len: usize, count: usize) -> Vec<u64> {
        let a_data = self.as_slice().expect("self must be contiguous");
        let b_data = other.as_slice().expect("other must be contiguous");
        // Pairwise: compute hamming(a[i], b[i]) for i in 0..count
        let mut results = Vec::with_capacity(count);
        for i in 0..count {
            let a_start = i * vec_len;
            let b_start = i * vec_len;
            let a_end = (a_start + vec_len).min(a_data.len());
            let b_end = (b_start + vec_len).min(b_data.len());
            results.push(dispatch_hamming(&a_data[a_start..a_end], &b_data[b_start..b_end]));
        }
        results
    }

    fn hamming_query_batch(&self, database: &[u8], vec_len: usize) -> Vec<u64> {
        let query = self.as_slice().expect("query must be contiguous");
        let n_candidates = database.len() / vec_len;
        dispatch_hamming_batch(query, database, n_candidates, vec_len)
    }

    fn hamming_top_k(&self, candidates: &[u8], vec_len: usize, k: usize) -> (Vec<usize>, Vec<u64>) {
        let query = self.as_slice().expect("query must be contiguous");
        let n_candidates = candidates.len() / vec_len;
        let distances = dispatch_hamming_batch(query, candidates, n_candidates, vec_len);

        let k = k.min(n_candidates);
        let mut indexed: Vec<(usize, u64)> = distances.into_iter().enumerate().collect();
        indexed.select_nth_unstable_by_key(k.saturating_sub(1), |&(_, d)| d);
        indexed.truncate(k);
        indexed.sort_unstable_by_key(|&(_, d)| d);
        let indices = indexed.iter().map(|&(i, _)| i).collect();
        let dists = indexed.iter().map(|&(_, d)| d).collect();
        (indices, dists)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    #[test]
    fn test_hamming_distance() {
        let a = array![0xFFu8, 0x00];
        let b = array![0x0Fu8, 0xF0];
        // 0xFF ^ 0x0F = 0xF0 (4 bits), 0x00 ^ 0xF0 = 0xF0 (4 bits)
        assert_eq!(a.hamming_distance(&b), 8);
    }

    #[test]
    fn test_popcount() {
        let a = array![0xFFu8, 0x0F]; // 8 + 4 = 12
        assert_eq!(a.popcount(), 12);
    }

    #[test]
    fn test_hamming_batch() {
        let a = array![0xFFu8, 0x00, 0xAAu8, 0x55];
        let b = array![0x00u8, 0xFF, 0x55u8, 0xAA];
        let dists = a.hamming_distance_batch(&b, 2, 2);
        assert_eq!(dists.len(), 2);
        assert_eq!(dists[0], 16); // all bits differ
        assert_eq!(dists[1], 16);
    }

    #[test]
    fn test_hamming_top_k() {
        let query = array![0xFFu8, 0xFF];
        let candidates: Vec<u8> = vec![
            0xFF, 0xFF, // dist 0
            0x00, 0x00, // dist 16
            0xFF, 0x00, // dist 8
        ];
        let (indices, dists) = query.hamming_top_k(&candidates, 2, 2);
        assert_eq!(indices, vec![0, 2]);
        assert_eq!(dists, vec![0, 8]);
    }

    #[test]
    fn test_hamming_query_batch() {
        let query = crate::Array1::from_vec(vec![0xAAu8; 16]);
        let mut database = vec![0u8; 16 * 4];
        database[..16].fill(0xAA); // row 0: identical → 0
        database[16..32].fill(0x55); // row 1: all diff → 128
        database[32..48].fill(0xAA); // row 2: identical → 0
        database[48..64].fill(0x00); // row 3: half diff → 64
        let dists = query.hamming_query_batch(&database, 16);
        assert_eq!(dists.len(), 4);
        assert_eq!(dists[0], 0);
        assert_eq!(dists[1], 128);
        assert_eq!(dists[2], 0);
        assert_eq!(dists[3], 64);
    }

    #[test]
    fn test_raw_slice_apis() {
        let a = vec![0xFFu8; 64];
        let b = vec![0x0Fu8; 64];
        assert_eq!(super::hamming_distance_raw(&a, &b), 64 * 4); // 4 bits diff per byte
        assert_eq!(super::popcount_raw(&a), 64 * 8);

        let query = vec![0xAAu8; 32];
        let mut db = vec![0xAAu8; 32 * 3];
        db[32] = 0x55; // row 1: 1 byte diff → 8
        let dists = super::hamming_batch_raw(&query, &db, 3, 32);
        assert_eq!(dists[0], 0);
        assert_eq!(dists[1], 8);
        assert_eq!(dists[2], 0);
    }

    // ── Per-tier hamming correctness tests ──────────────────────────
    //
    // These call each kernel directly, bypassing dispatch, to verify
    // all 4 tiers produce identical results.

    /// Generate deterministic pseudo-random test data.
    fn test_data(n: usize, seed: u8) -> Vec<u8> {
        (0..n)
            .map(|i| {
                ((i as u8)
                    .wrapping_mul(7)
                    .wrapping_add(seed)
                    .wrapping_mul(13))
                    ^ (i as u8)
            })
            .collect()
    }

    /// Scalar reference — always correct, used to verify SIMD tiers.
    fn reference_hamming(a: &[u8], b: &[u8]) -> u64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x ^ y).count_ones() as u64)
            .sum()
    }

    fn reference_popcount(a: &[u8]) -> u64 {
        a.iter().map(|&x| x.count_ones() as u64).sum()
    }

    #[test]
    fn test_tier_scalar_hamming() {
        for &n in &[0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 255, 1024, 8192] {
            let a = test_data(n, 0xAA);
            let b = test_data(n, 0x55);
            let expected = reference_hamming(&a, &b);
            let got = hamming_scalar(&a, &b);
            assert_eq!(got, expected, "scalar hamming failed at n={}", n);
        }
    }

    #[test]
    fn test_tier_scalar_popcount() {
        for &n in &[0, 1, 7, 64, 128, 1024, 8192] {
            let a = test_data(n, 0xBB);
            let expected = reference_popcount(&a);
            let got = popcount_scalar(&a);
            assert_eq!(got, expected, "scalar popcount failed at n={}", n);
        }
    }

    #[test]
    fn test_tier_u64x8_hamming() {
        for &n in &[0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 1024, 4096, 8192] {
            let a = test_data(n, 0xAA);
            let b = test_data(n, 0x55);
            let expected = reference_hamming(&a, &b);
            let got = hamming_u64x8(&a, &b);
            assert_eq!(got, expected, "U64x8 hamming failed at n={}", n);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_tier_avx512bw_hamming() {
        if !cfg!(target_feature = "avx512bw") {
            eprintln!("SKIP: AVX-512 BW not available");
            return;
        }
        for &n in &[0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 1024, 4096, 8192, 65536] {
            let a = test_data(n, 0xAA);
            let b = test_data(n, 0x55);
            let expected = reference_hamming(&a, &b);
            let got = unsafe { hamming_avx512bw(&a, &b) };
            assert_eq!(got, expected, "AVX-512 BW hamming failed at n={}", n);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_tier_avx512bw_popcount() {
        if !cfg!(target_feature = "avx512bw") {
            eprintln!("SKIP: AVX-512 BW not available");
            return;
        }
        for &n in &[0, 1, 7, 63, 64, 65, 128, 1024, 8192, 65536] {
            let a = test_data(n, 0xCC);
            let expected = reference_popcount(&a);
            let got = unsafe { popcount_avx512bw(&a) };
            assert_eq!(got, expected, "AVX-512 BW popcount failed at n={}", n);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_tier_vpopcntdq_hamming() {
        if !(cfg!(target_feature = "avx512vpopcntdq") && cfg!(target_feature = "avx512bw")) {
            eprintln!("SKIP: VPOPCNTDQ not available");
            return;
        }
        for &n in &[0, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 1024, 4096, 8192, 65536] {
            let a = test_data(n, 0xAA);
            let b = test_data(n, 0x55);
            let expected = reference_hamming(&a, &b);
            let got = unsafe { crate::backend::kernels_avx512::hamming_distance(&a, &b) };
            assert_eq!(got, expected, "VPOPCNTDQ hamming failed at n={}", n);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_tier_vpopcntdq_popcount() {
        if !cfg!(target_feature = "avx512vpopcntdq") {
            eprintln!("SKIP: VPOPCNTDQ not available");
            return;
        }
        for &n in &[0, 1, 7, 63, 64, 65, 128, 1024, 8192, 65536] {
            let a = test_data(n, 0xDD);
            let expected = reference_popcount(&a);
            let got = unsafe { crate::backend::kernels_avx512::popcount(&a) };
            assert_eq!(got, expected, "VPOPCNTDQ popcount failed at n={}", n);
        }
    }

    /// Cross-tier consistency: all available tiers must produce identical results.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_all_tiers_agree() {
        let sizes = [0, 1, 3, 7, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 512, 1024, 2048, 4096, 8192];

        for &n in &sizes {
            let a = test_data(n, 0x42);
            let b = test_data(n, 0x99);
            let scalar = hamming_scalar(&a, &b);

            let poly = hamming_u64x8(&a, &b);
            assert_eq!(scalar, poly, "scalar≠u64x8 at n={}: {} vs {}", n, scalar, poly);
            if cfg!(target_feature = "avx512bw") {
                let bw = unsafe { hamming_avx512bw(&a, &b) };
                assert_eq!(scalar, bw, "scalar≠avx512bw at n={}: {} vs {}", n, scalar, bw);
            }
            if cfg!(target_feature = "avx512vpopcntdq") && cfg!(target_feature = "avx512bw") {
                let vpc = unsafe { crate::backend::kernels_avx512::hamming_distance(&a, &b) };
                assert_eq!(scalar, vpc, "scalar≠vpopcntdq at n={}: {} vs {}", n, scalar, vpc);
            }
        }
    }

    /// Cross-tier consistency for popcount.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_all_tiers_agree_popcount() {
        let sizes = [0, 1, 7, 15, 32, 63, 64, 65, 128, 256, 1024, 8192];

        for &n in &sizes {
            let a = test_data(n, 0x77);
            let scalar = popcount_scalar(&a);

            if cfg!(target_feature = "avx512bw") {
                let bw = unsafe { popcount_avx512bw(&a) };
                assert_eq!(scalar, bw, "popcount scalar≠avx512bw at n={}: {} vs {}", n, scalar, bw);
            }
            if cfg!(target_feature = "avx512vpopcntdq") {
                let vpc = unsafe { crate::backend::kernels_avx512::popcount(&a) };
                assert_eq!(scalar, vpc, "popcount scalar≠vpopcntdq at n={}: {} vs {}", n, scalar, vpc);
            }
        }
    }

    /// Stress test: large data at all boundaries (catches accumulator overflow bugs).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_large_hamming_all_tiers() {
        // 64KB = fingerprint size. All bits different → max hamming.
        let n = 65536;
        let a = vec![0xAAu8; n];
        let b = vec![0x55u8; n]; // XOR = 0xFF → 8 bits per byte
        let expected = n as u64 * 8;

        assert_eq!(hamming_scalar(&a, &b), expected, "scalar large");

        assert_eq!(hamming_u64x8(&a, &b), expected, "u64x8 large");
        if cfg!(target_feature = "avx512bw") {
            assert_eq!(unsafe { hamming_avx512bw(&a, &b) }, expected, "avx512bw large");
        }
        if cfg!(target_feature = "avx512vpopcntdq") && cfg!(target_feature = "avx512bw") {
            assert_eq!(
                unsafe { crate::backend::kernels_avx512::hamming_distance(&a, &b) },
                expected,
                "vpopcntdq large"
            );
        }
    }

    /// `popcount_batch_u64` against a per-word reference: every tail length
    /// (0..=17 covers "no full U64x8 chunk", "exactly one" and "one plus a
    /// tail"), a large all-ones input (lane accumulators must not truncate),
    /// and a slice that starts one word in (no alignment assumption).
    #[test]
    fn test_popcount_batch_u64_matches_reference() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let words: Vec<u64> = (0..1031)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            })
            .collect();
        let reference = |w: &[u64]| w.iter().map(|x| u64::from(x.count_ones())).sum::<u64>();
        for n in (0..=17).chain([64, 65, 1000, 1031]) {
            assert_eq!(super::popcount_batch_u64(&words[..n]), reference(&words[..n]), "n={n}");
        }
        assert_eq!(super::popcount_batch_u64(&words[1..]), reference(&words[1..]), "offset slice");
        let ones = vec![u64::MAX; 100_003];
        assert_eq!(super::popcount_batch_u64(&ones), 100_003 * 64, "all ones");
    }

    /// The polyfill Hamming path against the byte-wise reference: every
    /// length across the 64-byte chunk boundary, an unaligned start, and
    /// unequal lengths (distance over the common prefix, like `hamming_scalar`).
    #[test]
    fn test_hamming_u64x8_matches_reference() {
        for n in (0..=130).chain([255, 256, 1024, 4095, 8192, 65536]) {
            let a = test_data(n, 0x42);
            let b = test_data(n, 0x99);
            assert_eq!(hamming_u64x8(&a, &b), reference_hamming(&a, &b), "n={n}");
        }
        let a = test_data(1000, 0x13);
        let b = test_data(1000, 0x37);
        assert_eq!(hamming_u64x8(&a[1..], &b[3..]), hamming_scalar(&a[1..], &b[3..]), "unaligned");
        assert_eq!(hamming_u64x8(&a[..700], &b), hamming_scalar(&a[..700], &b), "unequal lengths");
        let x = vec![0xAAu8; 65536];
        let y = vec![0x55u8; 65536];
        assert_eq!(hamming_u64x8(&x, &y), 65536 * 8, "max distance");
    }

    /// `hamming_distance_within` is exact: `Some(d)` iff the true distance
    /// `d <= max`, otherwise `None` — at every length (block boundaries at
    /// multiples of 256 bytes), at `max` exactly on, one below and one above
    /// the true distance, and at the extremes 0 and `u64::MAX`.
    #[test]
    fn test_hamming_distance_within_is_exact() {
        for n in [0usize, 1, 63, 64, 255, 256, 257, 511, 512, 1000, 2048, 8192] {
            let a = test_data(n, 0x42);
            let b = test_data(n, 0x99);
            let d = reference_hamming(&a, &b);
            assert_eq!(hamming_distance_within(&a, &b, d), Some(d), "max == d, n={n}");
            assert_eq!(hamming_distance_within(&a, &b, d + 1), Some(d), "max > d, n={n}");
            assert_eq!(hamming_distance_within(&a, &b, u64::MAX), Some(d), "max = MAX, n={n}");
            if d > 0 {
                assert_eq!(hamming_distance_within(&a, &b, d - 1), None, "max == d-1, n={n}");
                assert_eq!(hamming_distance_within(&a, &b, 0), None, "max = 0, n={n}");
            }
        }
        let a = test_data(1000, 0x13);
        let b = test_data(700, 0x37);
        let d = hamming_scalar(&a, &b);
        assert_eq!(hamming_distance_within(&a, &b, d), Some(d), "unequal lengths");
        assert_eq!(hamming_distance_within(&a, &b, d - 1), None, "unequal lengths, below");
    }

    /// The early exit must actually fire: when the first block alone exceeds
    /// `max`, the answer must not depend on the bytes after it. Poisoning the
    /// tail cannot be observed through the return value, so the check is that
    /// a `max` below the FIRST block's distance returns `None` even though the
    /// remaining blocks are identical (distance 0 there).
    #[test]
    fn test_hamming_distance_within_rejects_on_the_first_block() {
        let mut a = vec![0u8; 4096];
        let b = vec![0u8; 4096];
        a[..HAMMING_WITHIN_BLOCK].fill(0xFF);
        let first = (HAMMING_WITHIN_BLOCK * 8) as u64;
        assert_eq!(hamming_distance_within(&a, &b, first), Some(first));
        assert_eq!(hamming_distance_within(&a, &b, first - 1), None);
    }

    #[test]
    fn test_popcount_batch_u64() {
        let words = [0xFFFFFFFFFFFFFFFFu64, 0, 0x0F0F0F0F0F0F0F0F];
        // per-word contributions: 64 + 0 + 32
        assert_eq!(super::popcount_batch_u64(&words), 96);
    }

    #[test]
    fn test_popcount_per_word() {
        let words = [0xFFu64, 0xFFFF, 0];
        let counts = super::popcount_per_word(&words);
        assert_eq!(counts, vec![8, 16, 0]);
    }

    #[test]
    fn test_masked_popcount() {
        let words = [0xFFu64, 0xFF00, 0xFFFF];
        let mask = 0xFF;
        assert_eq!(super::masked_popcount_batch(&words, mask), vec![8, 0, 8]);
        assert_eq!(super::masked_popcount_total(&words, mask), 16);
    }

    /// Edge: identical vectors → distance 0 at all tiers.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_identical_all_tiers() {
        for &n in &[0, 1, 64, 128, 8192] {
            let a = test_data(n, 0xEE);
            let b = a.clone();

            assert_eq!(hamming_scalar(&a, &b), 0, "scalar identical n={}", n);
            assert_eq!(hamming_u64x8(&a, &b), 0, "u64x8 identical n={}", n);
            if cfg!(target_feature = "avx512bw") {
                assert_eq!(unsafe { hamming_avx512bw(&a, &b) }, 0, "bw identical n={}", n);
            }
            if cfg!(target_feature = "avx512vpopcntdq") && cfg!(target_feature = "avx512bw") {
                assert_eq!(
                    unsafe { crate::backend::kernels_avx512::hamming_distance(&a, &b) },
                    0,
                    "vpc identical n={}",
                    n
                );
            }
        }
    }
}
