//! PRESENCE STRIDE patterns: a lane read together with the presence bits that
//! qualify it, one AND in the same pass, no position list.
//!
//! `"{lo}..{hi}" -f $lane.split().and::mask($lane.presence)`: the rows
//! `lo..hi` of a lane, read where they sit, kept only where the lane's presence
//! plane has a bit. The presence plane is stored beside the lane it qualifies
//! (one `u64` per 64 rows, LSB-first, tail bits zero), or as a bit inside the
//! record itself, so applying it costs one AND per mask word. A selection is
//! never turned into a `u32` position per row: a bit plane is `n / 8` bytes
//! whatever the selectivity and stays beside the data, where a position list
//! grows with the selection and leaves L1.
//!
//! This module holds the reusable forms of that shape, so callers do not
//! rebuild them:
//!
//! - [`eq_u32_strided_to_mask_under`], [`ternary_match_strided_to_mask_under`]
//!   and [`ternary_match_strided16_to_mask_under`]: the gated twins of the
//!   strided record readers. A record is read only inside a 64-row word whose
//!   presence word is nonzero, so the cost follows the live words of the
//!   plane, as it already does for the contiguous `*_to_mask_under` family.
//!   The ungated strided readers read every record and leave the gate to a
//!   later AND, which makes a sparse plane cost as much as a full one.
//! - [`presence_in_record`]: puts a presence bit stored INSIDE the record into
//!   a 16-byte ternary pattern, so one strided pass tests the field and its
//!   presence together. The presence byte rides in the cache line the field
//!   read already loads.
//! - [`live_tiles`]: the tiles of a plane that hold any set bit. Over a
//!   presence plane it is the set of tiles worth visiting on read. Over a
//!   CHANGE plane it is a writer's write set. A row has changed when its
//!   value changed OR its presence changed: presence XOR alone misses a
//!   present row whose value changed. A tile whose last present row was
//!   cleared has changed too and must
//!   still be written, with its all-zero presence, or a restore that keeps
//!   the last written entry would keep its old values. Never use the
//!   presence plane alone as a write set.
//!
//! Like [`crate::simd_masking_ops`] and [`crate::simd_stride`], this module
//! names no ISA and owns no backend: every compare is delegated to the
//! existing strided readers, which are themselves the polyfill's. It
//! allocates nothing and copies no record.
//!
//! # Where it sits
//!
//! The pattern is the read and write shape shared by three consumers in
//! `lance-graph`, which import it from `ndarray::simd`:
//!
//! - **Quack** lowers a filter whose column has a validity plane so that every
//!   predicate runs under that plane (`Filter::Plane`, `Filter::sql_where`).
//! - **mask-risc** executes it: `MaskOp::Pred { under: Some(plane) }`, over a
//!   contiguous lane or a `LaneRef::Strided` record view.
//! - **DR** (`lance-graph-dt64`) borrows each lane together with its presence
//!   plane under one check (`LaneBinding::borrow_all_present`), and lands
//!   every changed tile's values and presence in one advance; [`live_tiles`]
//!   over the change plane is that advance's write set.
//!
//! A plane that is polarity rather than presence (a Codec9 lane: `P = 0`
//! with a nonzero magnitude is a present negative value) is never a gate on
//! its own; present there is `P ∨ M ≠ 0`.
//!
//! # Examples
//!
//! ```
//! use ndarray::simd::{eq_u32_strided_to_mask_under, live_tiles, presence_in_record, ternary_match_strided16_to_mask};
//!
//! // Four 32-byte records: a u32 field at +0, a presence flag (bit 3 of byte 12).
//! let mut rows = vec![0u8; 4 * 32];
//! for (i, f) in [7u32, 7, 9, 7].iter().enumerate() {
//!     rows[i * 32..i * 32 + 4].copy_from_slice(&f.to_le_bytes());
//! }
//! rows[12] |= 1 << 3; // record 0 present
//! rows[32 * 3 + 12] |= 1 << 3; // record 3 present
//!
//! // Presence as a separate plane, applied while reading.
//! let plane = [0b1001u64];
//! let mut kept = [0u64; 1];
//! eq_u32_strided_to_mask_under(&rows, 0, 32, 4, 7, &plane, &mut kept);
//! assert_eq!(kept[0], 0b1001);
//!
//! // Presence inside the record: one pass tests the field and the flag.
//! let mut pattern = [0u8; 16];
//! let mut care = [0u8; 16];
//! pattern[..4].copy_from_slice(&7u32.to_le_bytes());
//! care[..4].fill(0xFF);
//! let (pattern, care) = presence_in_record(pattern, care, 12, 3);
//! let mut one_pass = [0u64; 1];
//! ternary_match_strided16_to_mask(&rows, 0, 32, 4, &pattern, &care, &mut one_pass);
//! assert_eq!(one_pass, kept);
//!
//! // The plane's live 64-row tiles: the tiles worth visiting on read.
//! assert_eq!(live_tiles(&[0, 5, 0, 0], 1).collect::<Vec<_>>(), [1]);
//! ```

use crate::simd_masking_ops::{eq_u32_strided_to_mask, ternary_match_strided16_to_mask, ternary_match_strided_to_mask};

/// Rows per mask word.
const WORD_ROWS: usize = 64;

/// Asserts that every record's `width`-byte field lies inside `bytes`, with
/// overflow-checked offset arithmetic, exactly as the ungated readers do. The
/// gated readers check up front, so a record in a dead word is held to the
/// same bounds as one that is read.
fn assert_records_in_bounds(
    name: &str, bytes: &[u8], first_offset: usize, stride_bytes: usize, count: usize, width: usize,
) {
    if count == 0 {
        return;
    }
    let last_end = (count - 1)
        .checked_mul(stride_bytes)
        .and_then(|o| o.checked_add(first_offset))
        .and_then(|o| o.checked_add(width))
        .unwrap_or_else(|| panic!("{name}: offset arithmetic overflow"));
    assert!(last_end <= bytes.len(), "{name}: last element ends at {last_end} > bytes.len() {}", bytes.len());
}

/// The survivor-word skip over record views: `out[w] = under[w] & read(w)`,
/// where `read(start, rows, word)` fills one mask word from `rows` records
/// beginning at record `start`, and is called only when `under[w] != 0`.
#[inline(always)]
fn strided_under(
    name: &str, count: usize, under: &[u64], out_words: &mut [u64], mut read: impl FnMut(usize, usize, &mut [u64]),
) {
    let words = count.div_ceil(WORD_ROWS);
    assert!(out_words.len() >= words, "{name}: out_words.len()={} < required {words}", out_words.len());
    assert!(under.len() >= words, "{name}: under.len()={} < required {words}", under.len());
    for w in out_words[words..].iter_mut() {
        *w = 0;
    }
    for w in 0..words {
        let gate = under[w];
        if gate == 0 {
            out_words[w] = 0;
            continue;
        }
        let start = w * WORD_ROWS;
        let rows = (count - start).min(WORD_ROWS);
        read(start, rows, &mut out_words[w..w + 1]);
        out_words[w] &= gate;
    }
}

/// [`eq_u32_strided_to_mask`] under a presence plane: `out[w] = under[w] &
/// (field_i == needle)[w]`, where field `i` is the little-endian `u32` at
/// `first_offset + i * stride_bytes`.
///
/// Records are read only inside 64-row words where `under` has a bit, so the
/// read cost follows the plane's live words. The result equals the ungated
/// reader followed by an AND with `under`. As in the contiguous
/// `*_to_mask_under` family, a gate with phantom bits past `count` is
/// harmless: the predicate's bits past `count` are zero. `out_words` is fully
/// overwritten; surplus words are written `0`.
///
/// # Panics
///
/// If `out_words` or `under` is shorter than `count.div_ceil(64)`, or if any
/// record's four bytes, read or skipped, fall outside `bytes`.
///
/// # Examples
///
/// ```
/// use ndarray::simd::eq_u32_strided_to_mask_under;
///
/// let mut rows = vec![0u8; 48]; // three 16-byte records, classid at +0
/// for (i, c) in [7u32, 7, 7].iter().enumerate() {
///     rows[i * 16..i * 16 + 4].copy_from_slice(&c.to_le_bytes());
/// }
/// let mut words = [0u64; 1];
/// eq_u32_strided_to_mask_under(&rows, 0, 16, 3, 7, &[0b110], &mut words);
/// assert_eq!(words[0], 0b110); // record 0 is not present
/// ```
#[inline]
pub fn eq_u32_strided_to_mask_under(
    bytes: &[u8], first_offset: usize, stride_bytes: usize, count: usize, needle: u32, under: &[u64],
    out_words: &mut [u64],
) {
    const NAME: &str = "eq_u32_strided_to_mask_under";
    assert_records_in_bounds(NAME, bytes, first_offset, stride_bytes, count, 4);
    strided_under(NAME, count, under, out_words, |start, rows, word| {
        eq_u32_strided_to_mask(bytes, first_offset + start * stride_bytes, stride_bytes, rows, needle, word)
    });
}

/// [`ternary_match_strided_to_mask`] under a presence plane: the 12-byte
/// ternary match `((field_i[k] ^ pattern[k]) & care[k]) == 0` for every
/// `k < 12`, read only inside live words of `under`, then ANDed with it.
/// Contract as in [`eq_u32_strided_to_mask_under`].
///
/// # Panics
///
/// If `out_words` or `under` is shorter than `count.div_ceil(64)`, or if any
/// record's twelve bytes fall outside `bytes`.
///
/// # Examples
///
/// ```
/// use ndarray::simd::ternary_match_strided_to_mask_under;
///
/// let mut bytes = vec![0u8; 32];
/// bytes[0] = 0xAA; // record 0's first byte
/// bytes[16] = 0xAA; // record 1's first byte
/// let (mut pattern, mut care) = ([0u8; 12], [0u8; 12]);
/// pattern[0] = 0xAA;
/// care[0] = 0xFF;
/// let mut words = [0u64; 1];
/// ternary_match_strided_to_mask_under(&bytes, 0, 16, 2, &pattern, &care, &[0b10], &mut words);
/// assert_eq!(words[0], 0b10);
/// ```
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ternary_match_strided_to_mask_under(
    bytes: &[u8], first_offset: usize, stride_bytes: usize, count: usize, pattern: &[u8; 12], care: &[u8; 12],
    under: &[u64], out_words: &mut [u64],
) {
    const NAME: &str = "ternary_match_strided_to_mask_under";
    assert_records_in_bounds(NAME, bytes, first_offset, stride_bytes, count, 12);
    strided_under(NAME, count, under, out_words, |start, rows, word| {
        ternary_match_strided_to_mask(
            bytes,
            first_offset + start * stride_bytes,
            stride_bytes,
            rows,
            pattern,
            care,
            word,
        )
    });
}

/// [`ternary_match_strided16_to_mask`] under a presence plane: the 16-byte
/// ternary match, read only inside live words of `under`, then ANDed with it.
/// Contract as in [`eq_u32_strided_to_mask_under`].
///
/// # Panics
///
/// If `out_words` or `under` is shorter than `count.div_ceil(64)`, or if any
/// record's sixteen bytes fall outside `bytes`.
///
/// # Examples
///
/// ```
/// use ndarray::simd::ternary_match_strided16_to_mask_under;
///
/// let mut bytes = vec![0u8; 32];
/// bytes[15] = 0xAA;
/// bytes[31] = 0xAA;
/// let (mut pattern, mut care) = ([0u8; 16], [0u8; 16]);
/// pattern[15] = 0xAA;
/// care[15] = 0xFF;
/// let mut words = [0u64; 1];
/// ternary_match_strided16_to_mask_under(&bytes, 0, 16, 2, &pattern, &care, &[0b01], &mut words);
/// assert_eq!(words[0], 0b01);
/// ```
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn ternary_match_strided16_to_mask_under(
    bytes: &[u8], first_offset: usize, stride_bytes: usize, count: usize, pattern: &[u8; 16], care: &[u8; 16],
    under: &[u64], out_words: &mut [u64],
) {
    const NAME: &str = "ternary_match_strided16_to_mask_under";
    assert_records_in_bounds(NAME, bytes, first_offset, stride_bytes, count, 16);
    strided_under(NAME, count, under, out_words, |start, rows, word| {
        ternary_match_strided16_to_mask(
            bytes,
            first_offset + start * stride_bytes,
            stride_bytes,
            rows,
            pattern,
            care,
            word,
        )
    });
}

/// Adds a presence bit stored inside the record to a 16-byte ternary
/// pattern: bit `bit` of byte `byte` must be set. The returned pair is the
/// input with that one bit added to both `pattern` and `care`, so a single
/// [`ternary_match_strided16_to_mask`] over the record tests the field and its
/// presence together, with no separate plane.
///
/// # Panics
///
/// If `byte >= 16` or `bit >= 8`.
///
/// # Examples
///
/// ```
/// use ndarray::simd::presence_in_record;
///
/// let (pattern, care) = presence_in_record([0u8; 16], [0u8; 16], 12, 3);
/// assert_eq!((pattern[12], care[12]), (0b1000, 0b1000));
/// ```
#[must_use]
pub const fn presence_in_record(
    mut pattern: [u8; 16], mut care: [u8; 16], byte: usize, bit: u8,
) -> ([u8; 16], [u8; 16]) {
    assert!(byte < 16, "presence_in_record: byte must be below 16");
    assert!(bit < 8, "presence_in_record: bit must be below 8");
    pattern[byte] |= 1 << bit;
    care[byte] |= 1 << bit;
    (pattern, care)
}

/// The indexes of the tiles of `presence` that hold at least one live row, in
/// ascending order. A tile is `tile_words` consecutive mask words (`1` for a
/// 64-row DR64 tile, `4` for a 256-row DR256 tile); a last partial tile
/// counts as one tile. Lazy: nothing is collected.
///
/// # Panics
///
/// If `tile_words == 0`.
///
/// # Examples
///
/// ```
/// use ndarray::simd::live_tiles;
///
/// let plane = [0u64, 0, 0, 0, 0, 1 << 9, 0, 0];
/// assert_eq!(live_tiles(&plane, 4).collect::<Vec<_>>(), [1]); // DR256 tile 1
/// assert_eq!(live_tiles(&plane, 1).collect::<Vec<_>>(), [5]); // DR64 tile 5
/// ```
pub fn live_tiles(presence: &[u64], tile_words: usize) -> impl Iterator<Item = usize> + '_ {
    assert!(tile_words > 0, "live_tiles: tile_words must be nonzero");
    presence
        .chunks(tile_words)
        .enumerate()
        .filter(|(_, tile)| tile.iter().any(|&w| w != 0))
        .map(|(t, _)| t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd_masking_ops::mask_and;

    /// A deterministic record buffer: `n` records of `stride` bytes, a u32
    /// field at +0 in `0..16`, everything else filler.
    fn records(n: usize, stride: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut b = vec![0u8; n * stride];
        for (i, x) in b.iter_mut().enumerate() {
            *x = next() as u8 ^ i as u8;
        }
        for i in 0..n {
            let f = (next() % 16) as u32;
            b[i * stride..i * stride + 4].copy_from_slice(&f.to_le_bytes());
        }
        b
    }

    /// A gate with every density the skip has to handle: dead words, full
    /// words, a single bit, and phantom bits past `n`.
    fn gates(n: usize) -> Vec<Vec<u64>> {
        let w = n.div_ceil(64);
        vec![
            vec![0; w],
            vec![u64::MAX; w],
            (0..w)
                .map(|i| if i % 3 == 0 { 0 } else { 0x8000_0000_0000_0001 })
                .collect(),
            (0..w as u64)
                .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .collect(),
        ]
    }

    /// FAILS IF: a gated reader differs from its ungated twin ANDed with the
    /// gate, for any stride, row count (including partial last words) or gate
    /// density.
    #[test]
    fn gated_readers_equal_ungated_then_and() {
        for &(n, stride) in &[(0usize, 16usize), (1, 16), (63, 16), (64, 32), (65, 4), (200, 512), (1000, 24)] {
            let b = records(n, stride.max(16), n as u64 + 1);
            let stride = stride.max(16);
            let words = n.div_ceil(64);
            let mut p12 = [0u8; 12];
            let mut c12 = [0u8; 12];
            p12[0] = 3;
            c12[0] = 0x0F;
            let mut p16 = [0u8; 16];
            let mut c16 = [0u8; 16];
            p16[0] = 5;
            c16[0] = 0x0F;
            for g in gates(n) {
                let (mut full, mut want, mut got) = (vec![0; words], vec![0; words], vec![0; words]);
                eq_u32_strided_to_mask(&b, 0, stride, n, 5, &mut full);
                mask_and(&full, &g, &mut want);
                eq_u32_strided_to_mask_under(&b, 0, stride, n, 5, &g, &mut got);
                assert_eq!(got, want, "eq n={n} stride={stride}");

                ternary_match_strided_to_mask(&b, 0, stride, n, &p12, &c12, &mut full);
                mask_and(&full, &g, &mut want);
                ternary_match_strided_to_mask_under(&b, 0, stride, n, &p12, &c12, &g, &mut got);
                assert_eq!(got, want, "tm12 n={n} stride={stride}");

                ternary_match_strided16_to_mask(&b, 0, stride, n, &p16, &c16, &mut full);
                mask_and(&full, &g, &mut want);
                ternary_match_strided16_to_mask_under(&b, 0, stride, n, &p16, &c16, &g, &mut got);
                assert_eq!(got, want, "tm16 n={n} stride={stride}");
            }
        }
    }

    /// FAILS IF: a dead gate word still reads its records. A buffer whose
    /// second word of records lies past `bytes` would panic in the ungated
    /// reader; the bounds check still covers it, so the test reads through a
    /// counting closure instead.
    #[test]
    fn dead_words_are_not_read() {
        let n = 64 * 5;
        let mut reads = 0;
        let mut out = vec![0u64; 5];
        strided_under("t", n, &[0, 1, 0, 0, 1], &mut out, |_, _, w| {
            reads += 1;
            w[0] = u64::MAX;
        });
        assert_eq!(reads, 2);
        assert_eq!(out, [0, 1, 0, 0, 1]);
    }

    /// FAILS IF: surplus output words are not cleared, as the ungated readers
    /// clear them.
    #[test]
    fn surplus_words_are_written_zero() {
        let b = records(10, 16, 9);
        let mut out = vec![u64::MAX; 3];
        eq_u32_strided_to_mask_under(&b, 0, 16, 10, 99, &[u64::MAX], &mut out);
        assert_eq!(out, [0, 0, 0]);
    }

    /// FAILS IF: a record past `bytes` is accepted because its word is dead.
    #[test]
    #[should_panic(expected = "eq_u32_strided_to_mask_under: last element ends")]
    fn bounds_cover_dead_words() {
        let b = vec![0u8; 16 * 65];
        let mut out = vec![0u64; 2];
        eq_u32_strided_to_mask_under(&b, 0, 16, 66, 0, &[1, 0], &mut out);
    }

    /// FAILS IF: presence inside the record, tested in one 16-byte pass,
    /// differs from the field match ANDed with a plane built from the same
    /// flag bit, or if the flag at the wrong bit agrees with it.
    #[test]
    fn presence_in_record_equals_plane_and_field() {
        let n = 1000;
        let stride = 64;
        let mut b = records(n, stride, 3);
        let mut plane = vec![0u64; n.div_ceil(64)];
        for i in 0..n {
            if (i * 7919) % 5 < 2 {
                b[i * stride + 12] |= 1 << 3;
            } else {
                b[i * stride + 12] &= !(1 << 3);
            }
            if b[i * stride + 12] & (1 << 3) != 0 {
                plane[i / 64] |= 1 << (i % 64);
            }
        }
        let mut pattern = [0u8; 16];
        let mut care = [0u8; 16];
        pattern[..4].copy_from_slice(&7u32.to_le_bytes());
        care[..4].fill(0xFF);
        let (p, c) = presence_in_record(pattern, care, 12, 3);
        let words = n.div_ceil(64);
        let (mut one_pass, mut gated) = (vec![0; words], vec![0; words]);
        ternary_match_strided16_to_mask(&b, 0, stride, n, &p, &c, &mut one_pass);
        eq_u32_strided_to_mask_under(&b, 0, stride, n, 7, &plane, &mut gated);
        assert_eq!(one_pass, gated);
        assert!(gated.iter().any(|&w| w != 0), "the fixture selects something");

        let (wp, wc) = presence_in_record(pattern, care, 12, 4);
        let mut wrong = vec![0; words];
        ternary_match_strided16_to_mask(&b, 0, stride, n, &wp, &wc, &mut wrong);
        assert_ne!(wrong, gated, "a flag at the wrong bit must not agree");
    }

    /// FAILS IF: `presence_in_record` accepts a byte or bit outside the
    /// 16-byte register.
    #[test]
    #[should_panic(expected = "byte must be below 16")]
    fn presence_in_record_refuses_byte_16() {
        let _ = presence_in_record([0; 16], [0; 16], 16, 0);
    }

    /// FAILS IF: `live_tiles` misses a tile with one live bit, lists a dead
    /// tile, or drops a last partial tile.
    #[test]
    fn live_tiles_lists_exactly_the_tiles_with_a_live_bit() {
        let plane = [0u64, 0, 1, 0, 0, 0, 0, 0, 0, 1 << 63];
        assert_eq!(live_tiles(&plane, 1).collect::<Vec<_>>(), [2, 9]);
        assert_eq!(live_tiles(&plane, 4).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(live_tiles(&[0, 0], 4).count(), 0);
        assert_eq!(live_tiles(&[], 1).count(), 0);
    }
}
