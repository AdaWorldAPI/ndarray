//! FACET STRIDE patterns: byte work that reads positions where they sit.
//!
//! `'{0}..{15}' -f $128.split()`: a 128-bit value IS sixteen u8 positions,
//! and the load that brought it in already reads all sixteen. Nothing here
//! moves a byte to read it: no shuffle, no permute, no table lookup
//! assembled from shuffles and masks (CLAUDE.md, FACET STRIDE).
//!
//! This module holds the reusable forms of that shape: [`lut_u8`] for a
//! plain byte table over slices, [`LookupU16`] and [`LookupU8`] for
//! byte-indexed tables read without leaving the register
//! ([`crate::simd::U8x64::lookup_u16`], [`crate::simd::U8x64::lookup_u8`]),
//! and [`lut9`] for an odd function over a canonical DR512
//! lane (u8 magnitude plus ONE presence/polarity plane: P=0,M=0 is "never
//! touched", not a second sign), so callers do not
//! rebuild them. Like [`crate::simd_masking_ops`] it names no ISA and owns
//! no backend; it is slice ergonomics over the position view.

/// Bytes per facet: one 128-bit value read as sixteen u8 positions.
pub const FACET_BYTES: usize = 16;

/// Maps every byte through a 256-entry table: `out[i] = table[values[i]]`.
///
/// Each run of [`FACET_BYTES`] values is one 128-bit facet; every position
/// addresses the table directly, so the lookup costs one table read per
/// byte and no byte is moved to compute it. This is the shape to reach for
/// instead of a byte shuffle used as a lookup.
///
/// `out` may be longer than `values`; bytes past `values.len()` are left
/// untouched.
///
/// # Panics
///
/// When `out` is shorter than `values`.
///
/// # Examples
///
/// ```
/// use ndarray::simd::lut_u8;
///
/// let mut table = [0u8; 256];
/// for (i, t) in table.iter_mut().enumerate() {
///     *t = (255 - i) as u8;
/// }
/// let mut out = [0u8; 3];
/// lut_u8(&[0, 1, 255], &table, &mut out);
/// assert_eq!(out, [255, 254, 0]);
/// ```
pub fn lut_u8(values: &[u8], table: &[u8; 256], out: &mut [u8]) {
    let n = values.len();
    assert!(out.len() >= n, "lut_u8: out holds {} bytes, need {n}", out.len());
    let (facets, tail) = values.as_chunks::<FACET_BYTES>();
    let (out_facets, out_tail) = out[..n].as_chunks_mut::<FACET_BYTES>();
    for (positions, o) in facets.iter().zip(out_facets) {
        // Write each position straight into the borrowed facet. `[T; N]::map`
        // builds a new array and copies it in; it is not `#[inline]`, so
        // when codegen-unit partitioning outlines it, that array is
        // materialized on the stack.
        for (&v, d) in positions.iter().zip(o.iter_mut()) {
            *d = table[usize::from(v)];
        }
    }
    for (&v, o) in tail.iter().zip(out_tail) {
        *o = table[usize::from(v)];
    }
}

/// A 256-entry `u16` table read by [`U8x64::lookup_u16`]: one entry per byte
/// value.
///
/// The lookup reads every table entry with a 4-byte load at `2 * index`, so
/// the table carries two zero entries after the 256 real ones. Entry 255's
/// load then ends inside the table, and the extra two bytes are discarded.
/// Build tables with [`LookupU16::new`] in a `static`, so every lookup reads
/// the same memory.
///
/// [`U8x64::lookup_u16`]: crate::simd::U8x64::lookup_u16
///
/// # Examples
///
/// ```
/// use ndarray::simd::{LookupU16, U8x64};
///
/// static SQUARES: LookupU16 = LookupU16::new({
///     let mut t = [0u16; 256];
///     let mut i = 0;
///     while i < 256 {
///         t[i] = (i * i) as u16;
///         i += 1;
///     }
///     t
/// });
///
/// let (lo, hi) = U8x64::splat(200).lookup_u16(&SQUARES);
/// assert_eq!(lo.to_array(), [40_000; 32]);
/// assert_eq!(hi.to_array(), [40_000; 32]);
/// ```
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub struct LookupU16 {
    entries: [u16; 256],
    // Keeps the 4-byte read of entry 255 inside the table; never read as a value.
    pad: [u16; 2],
}

impl LookupU16 {
    /// Wraps `entries`, where `entries[b]` is the value looked up for byte `b`.
    ///
    /// ```
    /// use ndarray::simd::LookupU16;
    ///
    /// let mut entries = [0u16; 256];
    /// entries[10] = 1000;
    /// let table = LookupU16::new(entries);
    /// assert_eq!(table.entries()[10], 1000);
    /// ```
    pub const fn new(entries: [u16; 256]) -> Self {
        Self { entries, pad: [0; 2] }
    }

    /// The 256 values, indexed by byte.
    ///
    /// ```
    /// use ndarray::simd::LookupU16;
    ///
    /// let table = LookupU16::new(core::array::from_fn(|b| b as u16 * 3));
    /// assert_eq!(table.entries()[255], 765);
    /// assert_eq!(table.entries().len(), 256);
    /// ```
    pub fn entries(&self) -> &[u16; 256] {
        &self.entries
    }

    /// Base address for the backends' 4-byte gathers: entry `b` starts at
    /// byte `2 * b`. Derived from the whole table, not from `entries`, so
    /// the read of entry 255 may extend into the padding.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn gather_base(&self) -> *const u8 {
        (self as *const Self).cast()
    }
}

/// A 256-entry byte table read by [`U8x64::lookup_u8`]: one entry per byte
/// value.
///
/// x86 has no byte gather: the narrowest gather reads 4 bytes per lane. The
/// lookup therefore reads every entry with a 4-byte load at `index` and keeps
/// the low byte, so the table carries three zero bytes after the 256 real
/// ones. Entry 255's load then ends inside the table. Build tables with
/// [`LookupU8::new`] in a `static`, so a lookup reads the table where it sits
/// and nothing is copied per call.
///
/// [`U8x64::lookup_u8`]: crate::simd::U8x64::lookup_u8
///
/// # Examples
///
/// ```
/// use ndarray::simd::{LookupU8, U8x64};
///
/// static HALVES: LookupU8 = LookupU8::new({
///     let mut t = [0u8; 256];
///     let mut i = 0;
///     while i < 256 {
///         t[i] = (i / 2) as u8;
///         i += 1;
///     }
///     t
/// });
///
/// assert_eq!(U8x64::splat(201).lookup_u8(&HALVES).to_array(), [100; 64]);
/// ```
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub struct LookupU8 {
    entries: [u8; 256],
    // Keeps the 4-byte read of entry 255 inside the table; never read as a value.
    pad: [u8; 3],
}

impl LookupU8 {
    /// Wraps `entries`, where `entries[b]` is the value looked up for byte `b`.
    ///
    /// ```
    /// use ndarray::simd::LookupU8;
    ///
    /// let mut entries = [0u8; 256];
    /// entries[10] = 99;
    /// let table = LookupU8::new(entries);
    /// assert_eq!(table.entries()[10], 99);
    /// ```
    pub const fn new(entries: [u8; 256]) -> Self {
        Self { entries, pad: [0; 3] }
    }

    /// The 256 values, indexed by byte.
    ///
    /// ```
    /// use ndarray::simd::LookupU8;
    ///
    /// let table = LookupU8::new(core::array::from_fn(|b| (255 - b) as u8));
    /// assert_eq!(table.entries()[255], 0);
    /// assert_eq!(table.entries().len(), 256);
    /// ```
    pub fn entries(&self) -> &[u8; 256] {
        &self.entries
    }

    /// Base address for the backends' 4-byte gathers: entry `b` starts at
    /// byte `b`. Derived from the whole table, not from `entries`, so the
    /// read of entry 255 may extend into the padding.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn gather_base(&self) -> *const u8 {
        (self as *const Self).cast()
    }
}

/// A table [`lut9`] accepts: a [`LookupU8`], read where it sits, or a plain
/// `[u8; 256]`, copied once per call into a [`LookupU8`] on the stack.
///
/// The trait is sealed; it exists so existing callers that pass
/// `&[u8; 256]` keep compiling while a `static` [`LookupU8`] avoids the
/// per-call copy.
pub trait Lut9Table: sealed::Sealed {
    #[doc(hidden)]
    fn with_lookup<R>(&self, f: impl FnOnce(&LookupU8) -> R) -> R;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::LookupU8 {}
    impl Sealed for [u8; 256] {}
}

impl Lut9Table for LookupU8 {
    fn with_lookup<R>(&self, f: impl FnOnce(&LookupU8) -> R) -> R {
        f(self)
    }
}

impl Lut9Table for [u8; 256] {
    fn with_lookup<R>(&self, f: impl FnOnce(&LookupU8) -> R) -> R {
        f(&LookupU8::new(*self))
    }
}

// ────────────────────────────────────────────────────────────────────────
// Canonical DR512: P=0,M=0 is -0/NaN/NEVER TOUCHED.
// P=0,M>0 is negative; P=1,M=0 is valid +0; P=1,M>0 is positive.
// ONE presence/polarity plane. No second sign or missing-value plane.
// Negative nonzero that rounds to zero becomes valid +0, never NaN.
// ────────────────────────────────────────────────────────────────────────

/// Odd-function LUT for canonical DR512 epistemic presence × magnitude.
///
/// On entry, P=0,M=0 denotes never touched/NaN and stays unchanged.
/// For a touched numeric input, a rounded output of zero is always valid +0
/// (P=1,M=0), including input -0.4 quantized to zero. Never infer
/// authorization or alpha-claim from these bits.
///
/// The table maps the magnitude only; the polarity plane passes through. It
/// is either a plain `[u8; 256]`, copied once per call into a [`LookupU8`],
/// or a [`LookupU8`] (best in a `static`), read where it sits.
///
/// # Panics
/// If the table's entry 0 is not 0, or input/output slices are too short.
///
/// # Examples
/// ```
/// use ndarray::simd::{lut9, LookupU8};
/// let table: [u8; 256] = core::array::from_fn(|m| (m / 2) as u8);
/// let magnitudes = [10u8, 10, 1, 0]; // +10,-10,-1,+0
/// let presences = [0b1001u64]; // bit 1 means positive
/// let mut output = [0u8; 4];
/// let mut out_presences = [0u64; 1];
/// lut9(&magnitudes, &presences, &table, &mut output, &mut out_presences);
/// assert_eq!(output, [5, 5, 0, 0]);
/// assert_eq!(out_presences[0], 0b1101); // -1 rounded to valid +0
///
/// // The same table, padded once and read without a per-call copy.
/// let padded = LookupU8::new(table);
/// lut9(&magnitudes, &presences, &padded, &mut output, &mut out_presences);
/// assert_eq!((output, out_presences[0]), ([5, 5, 0, 0], 0b1101));
/// ```
pub fn lut9<T: Lut9Table>(
    magnitudes: &[u8], presences: &[u64], table: &T, out_magnitudes: &mut [u8], out_presences: &mut [u64],
) {
    table.with_lookup(|table| lut9_with(magnitudes, presences, table, out_magnitudes, out_presences));
}

fn lut9_with(
    magnitudes: &[u8], presences: &[u64], table: &LookupU8, out_magnitudes: &mut [u8], out_presences: &mut [u64],
) {
    use crate::simd::U8x64;
    let n = magnitudes.len();
    let words = n.div_ceil(64);
    assert_eq!(table.entries()[0], 0, "lut9: an odd function maps 0 to 0, so table[0] must be 0");
    assert!(out_magnitudes.len() >= n, "lut9: out_magnitudes holds {} rows, need {n}", out_magnitudes.len());
    assert!(presences.len() >= words, "lut9: presences holds {} words, need {words}", presences.len());
    assert!(
        out_presences.len() >= words,
        "lut9: out_presences holds {} words, need {words}",
        out_presences.len()
    );
    let zero = U8x64::splat(0);
    let (in_chunks, tail) = magnitudes.as_chunks::<64>();
    let (out_chunks, out_tail) = out_magnitudes[..n].as_chunks_mut::<64>();
    for (w, (chunk, out)) in in_chunks.iter().zip(out_chunks).enumerate() {
        let m = U8x64::from_array(*chunk);
        let r = m.lookup_u8(table);
        r.copy_to_slice(out);
        // Only a nonzero input that rounded to zero is canonicalized.
        // Pre-existing P=0,M=0 (never touched) must remain P=0.
        out_presences[w] = presences[w] | (r.cmpeq_mask(zero) & !m.cmpeq_mask(zero));
    }
    let mut w = in_chunks.len();
    if !tail.is_empty() {
        let mut padded = [0u8; 64];
        padded[..tail.len()].copy_from_slice(tail);
        let m = U8x64::from_array(padded);
        let r = m.lookup_u8(table);
        out_tail.copy_from_slice(&r.to_array()[..tail.len()]);
        out_presences[w] =
            (presences[w] | (r.cmpeq_mask(zero) & !m.cmpeq_mask(zero))) & crate::simd_masking_ops::live64(tail.len());
        w += 1;
    }
    for p in &mut out_presences[w..] {
        *p = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── lut9 (SM9 odd table) ──────────────────────────────────────────────────────────

    fn lut9_reference(mags: &[u8], presences: &[u64], table: &[u8; 256]) -> (Vec<u8>, Vec<u64>) {
        let out: Vec<u8> = mags.iter().map(|&m| table[m as usize]).collect();
        let mut out_presences = vec![0u64; mags.len().div_ceil(64)];
        for (i, &o) in out.iter().enumerate() {
            let positive = (presences[i / 64] >> (i % 64)) & 1 == 1;
            if positive || (o == 0 && mags[i] != 0) {
                out_presences[i / 64] |= 1 << (i % 64);
            }
        }
        (out, out_presences)
    }

    fn lut9_xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// FAILS IF: a quarter of the table is picked by the wrong magnitude bits,
    /// a sign bit survives on a zero result, the final partial chunk writes
    /// rows past the end, or bits/words past the last row are left set.
    #[test]
    fn lut9_matches_the_table_at_every_lane_and_length() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        // Random table with table[0] = 0 and some zero entries elsewhere, so
        // the sign-clearing rule is exercised away from magnitude 0 as well.
        let mut table = [0u8; 256];
        for t in table.iter_mut().skip(1) {
            let r = lut9_xorshift(&mut s) as u8;
            *t = if r.is_multiple_of(7) { 0 } else { r };
        }
        for &n in &[0usize, 1, 63, 64, 65, 127, 128, 129, 255, 256, 300, 1024 + 17] {
            for shift in [0usize, 1, 37, 101] {
                // Every magnitude appears at every lane position across shifts.
                let mags: Vec<u8> = (0..n).map(|i| ((i * 37 + shift) % 256) as u8).collect();
                let words = n.div_ceil(64);
                let mut presences: Vec<u64> = (0..words).map(|_| lut9_xorshift(&mut s)).collect();
                // Junk sign bits past the last row must not leak into the output.
                if let Some(last) = presences.last_mut() {
                    *last |= !crate::simd_masking_ops::live64(n - (words - 1) * 64);
                }
                let (want, want_presences) = lut9_reference(&mags, &presences, &table);
                let mut out = vec![0xAAu8; n + 5];
                let mut out_presences = vec![u64::MAX; words + 2];
                lut9(&mags, &presences, &table, &mut out, &mut out_presences);
                assert_eq!(&out[..n], &want[..], "n={n} shift={shift}");
                assert!(out[n..].iter().all(|&b| b == 0xAA), "rows past the end written, n={n}");
                assert_eq!(&out_presences[..words], &want_presences[..], "n={n} shift={shift}");
                assert!(out_presences[words..].iter().all(|&w| w == 0), "surplus words, n={n}");
            }
        }
    }

    /// Negative rounding to zero must not create a fictitious -0/NaN.
    #[test]
    fn lut9_never_fabricates_epistemic_absence() {
        let table: [u8; 256] = core::array::from_fn(|m| (m / 4) as u8);
        // -0 untouched, -3 touched, -4 touched, +3, +200, +0.
        let mags = [0u8, 3, 4, 3, 200, 0];
        let presences = [0b111000u64];
        let mut out = [0u8; 6];
        let mut out_presences = [u64::MAX; 1];
        lut9(&mags, &presences, &table, &mut out, &mut out_presences);
        assert_eq!(out, [0, 0, 1, 0, 50, 0]);
        assert_eq!(out_presences[0], 0b111010);
    }

    #[test]
    #[should_panic(expected = "table[0] must be 0")]
    fn lut9_refuses_a_table_that_moves_zero() {
        let mut table = [0u8; 256];
        table[0] = 1;
        lut9(&[0], &[0], &table, &mut [0], &mut [0]);
    }

    #[test]
    #[should_panic(expected = "presences holds 1 words, need 2")]
    fn lut9_refuses_a_short_presence_plane() {
        let table = [0u8; 256];
        lut9(&[0; 65], &[0], &table, &mut [0; 65], &mut [0; 2]);
    }

    fn table() -> [u8; 256] {
        // A non-monotone, non-affine table, so a position read at the wrong
        // index cannot land on the right value by accident.
        core::array::from_fn(|i| (i.wrapping_mul(73) ^ 0x5A) as u8)
    }

    #[test]
    fn lut_u8_matches_a_per_byte_lookup_at_every_length() {
        let t = table();
        for n in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 300] {
            let values: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            let mut out = vec![0xC3u8; n + 5];
            lut_u8(&values, &t, &mut out);
            for i in 0..n {
                assert_eq!(out[i], t[usize::from(values[i])], "n={n} i={i}");
            }
            assert!(out[n..].iter().all(|&b| b == 0xC3), "n={n}: wrote past values.len()");
        }
    }

    #[test]
    fn lut_u8_reads_every_table_entry() {
        let t = table();
        let values: Vec<u8> = (0..=255).collect();
        let mut out = vec![0u8; 256];
        lut_u8(&values, &t, &mut out);
        assert_eq!(out[..], t[..]);
    }

    /// Distinct, non-monotone entries: a wrong index or a byte read from
    /// the wrong half of a 4-byte gather gives a different value.
    static SCRAMBLED: LookupU16 = LookupU16::new({
        let mut t = [0u16; 256];
        let mut i = 0;
        while i < 256 {
            t[i] = ((i as u16).wrapping_mul(40_503) ^ 0xA5C3) | 1;
            i += 1;
        }
        t
    });

    #[test]
    fn lookup_u16_reads_every_byte_value_at_every_lane() {
        use crate::simd::U8x64;
        let e = SCRAMBLED.entries();
        // Four rotations put every byte value 0..=255 at every one of the 64 lanes.
        for shift in 0..256usize {
            let bytes: [u8; 64] = core::array::from_fn(|i| ((i * 4 + shift) % 256) as u8);
            let (lo, hi) = U8x64::from_array(bytes).lookup_u16(&SCRAMBLED);
            let want = |at: usize| -> [u16; 32] { core::array::from_fn(|i| e[usize::from(bytes[at + i])]) };
            assert_eq!(lo.to_array(), want(0), "shift {shift}: bytes 0..32");
            assert_eq!(hi.to_array(), want(32), "shift {shift}: bytes 32..64");
        }
    }

    #[test]
    fn lookup_u16_index_255_is_the_last_entry_not_the_padding() {
        use crate::simd::U8x64;
        let mut entries = [0u16; 256];
        entries[255] = 0xBEEF;
        entries[254] = 0x1234;
        assert_ne!(entries[255], entries[254], "the fixture must tell 255 from its neighbour");
        let t = LookupU16::new(entries);
        let (lo, hi) = U8x64::splat(255).lookup_u16(&t);
        assert_eq!(lo.to_array(), [0xBEEF; 32]);
        assert_eq!(hi.to_array(), [0xBEEF; 32]);
    }

    // Every entry distinct from its neighbours, so an off-by-one read shows.
    static SCRAMBLED_U8: LookupU8 = LookupU8::new({
        let mut t = [0u8; 256];
        let mut i = 0;
        while i < 256 {
            t[i] = (i * 167 + 13) as u8;
            i += 1;
        }
        t
    });

    #[test]
    fn lookup_u8_reads_every_byte_value_at_every_lane() {
        use crate::simd::U8x64;
        let e = SCRAMBLED_U8.entries();
        // Four rotations put every byte value 0..=255 at every one of the 64 lanes.
        for shift in 0..256usize {
            let bytes: [u8; 64] = core::array::from_fn(|i| ((i * 4 + shift) % 256) as u8);
            let got = U8x64::from_array(bytes).lookup_u8(&SCRAMBLED_U8).to_array();
            let want: [u8; 64] = core::array::from_fn(|i| e[usize::from(bytes[i])]);
            assert_eq!(got, want, "shift {shift}");
        }
    }

    #[test]
    fn lookup_u8_index_255_is_the_last_entry_not_the_padding() {
        use crate::simd::U8x64;
        let mut entries = [0u8; 256];
        entries[255] = 0xEF;
        entries[254] = 0x12;
        let t = LookupU8::new(entries);
        assert_eq!(U8x64::splat(255).lookup_u8(&t).to_array(), [0xEF; 64]);
    }

    #[test]
    fn lut9_gives_the_same_answer_for_a_padded_and_a_plain_table() {
        let plain: [u8; 256] = core::array::from_fn(|m| (m * 7 / 9) as u8);
        let padded = LookupU8::new(plain);
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        for n in [0usize, 1, 63, 64, 65, 200, 1000] {
            let mags: Vec<u8> = (0..n)
                .map(|_| (lut9_xorshift(&mut s) & 0xFF) as u8)
                .collect();
            let pres: Vec<u64> = (0..n.div_ceil(64)).map(|_| lut9_xorshift(&mut s)).collect();
            let (mut a, mut ap) = (vec![0u8; n], vec![0u64; n.div_ceil(64)]);
            let (mut b, mut bp) = (vec![0u8; n], vec![0u64; n.div_ceil(64)]);
            lut9(&mags, &pres, &plain, &mut a, &mut ap);
            lut9(&mags, &pres, &padded, &mut b, &mut bp);
            assert_eq!((&a, &ap), (&b, &bp), "n = {n}");
            assert_eq!((a, ap), lut9_reference(&mags, &pres, &plain), "n = {n}");
        }
    }

    #[test]
    #[should_panic(expected = "table[0] must be 0")]
    fn lut9_refuses_a_padded_table_that_moves_zero() {
        let mut entries = [0u8; 256];
        entries[0] = 1;
        lut9(&[0u8; 4], &[0u64], &LookupU8::new(entries), &mut [0u8; 4], &mut [0u64]);
    }

    #[test]
    #[should_panic(expected = "lut_u8: out holds")]
    fn lut_u8_rejects_a_short_output() {
        lut_u8(&[1, 2, 3], &table(), &mut [0u8; 2]);
    }
}
