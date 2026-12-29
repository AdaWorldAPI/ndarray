//! 4-bit weights in blocks: [`Blocks4`], unpacked by row or multiplied in place.
//!
//! A weight is `scale * (code - zero_point)` with one scale and one zero point
//! per block of a row, and a byte holds two codes, the earlier one low.
//!
//! The products never unpack the matrix. 64 bytes are 128 codes, read as 16
//! lanes of eight: code `j` of a lane is `(lane >> 4 * j) & 15`, so one load
//! brings all of them and nothing moves. Blocks are at least 16 codes, so no
//! lane belongs to two blocks, and scale and zero point are applied per lane.
//!
//! Lanes are summed in a fixed order with one rounding per step
//! ([`F32x16::mul_add`]), so the result is the same on every backend
//! (`crates/simd-masking-parity`, `0x17xx`).

use crate::simd::{F32x16, I32x16, I8x64, ReinterpretBits, U32x16, U8x64};
use crate::{ArrayView2, ArrayViewMut2};

/// Codes in 64 bytes.
const CHUNK: usize = 128;
/// Codes in one 32-bit lane.
const LANE: usize = 8;
/// Rows of `a` multiplied together.
const TILE: usize = 8;
/// Bytes of codes that stay in the first-level cache while `a` goes over them.
const CACHED: usize = 16 * 1024;

/// A buffer of another size than the shape asks for, or a block size that is
/// not a power of two from 16.
///
/// ```
/// use ndarray::simd::Blocks4;
/// let e = Blocks4::padded(1, 16, 16, &[0; 7], &[1.0], None).unwrap_err();
/// assert_eq!((e.what, e.expected, e.got), ("4-bit codes", 8, 7));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blocks4Error {
    /// The buffer or parameter.
    pub what: &'static str,
    /// Its size for this shape.
    pub expected: usize,
    /// The size given.
    pub got: usize,
}

/// A matrix of 4-bit codes in blocks of `block` along each row.
///
/// ```
/// use ndarray::simd::Blocks4;
/// // Two rows of 16 codes: 0, 1, 2, .. and 15, 15, 15, ..
/// let mut codes = [0xFFu8; 16];
/// codes[..8].copy_from_slice(&[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]);
/// let w = Blocks4::padded(2, 16, 16, &codes, &[1.0, 0.5], None).unwrap();
/// let mut row = [0.0; 16];
/// w.unpack_row(0, &mut row);
/// assert_eq!(row[..4], [-8.0, -7.0, -6.0, -5.0]); // the zero point is 8
/// w.unpack_row(1, &mut row);
/// assert_eq!(row, [3.5; 16]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Blocks4<'a> {
    rows: usize,
    cols: usize,
    block: usize,
    /// Codes from one row to the next.
    row_codes: usize,
    /// Zero points from one row to the next.
    row_zeros: usize,
    codes: &'a [u8],
    scales: &'a [f32],
    zeros: Option<&'a [u8]>,
    /// The zero point where `zeros` is absent.
    zero: u8,
}

#[inline(always)]
fn nibble(bytes: &[u8], i: usize) -> u8 {
    (bytes[i / 2] >> (4 * (i % 2))) & 15
}

fn exact(what: &'static str, got: usize, expected: usize) -> Result<(), Blocks4Error> {
    if got == expected {
        Ok(())
    } else {
        Err(Blocks4Error { what, expected, got })
    }
}

/// Blocks in a row, if the size of a block is one there is.
fn blocks(cols: usize, block: usize) -> Result<usize, Blocks4Error> {
    if block < 16 || !block.is_power_of_two() {
        let expected = block.max(16).checked_next_power_of_two();
        exact("block size", block, expected.unwrap_or(16))?;
    }
    Ok(cols.div_ceil(block))
}

impl<'a> Blocks4<'a> {
    /// Every row starts on a byte, its last block is filled up to `block`
    /// codes, and so are the zero points of a row up to a byte. An absent zero
    /// point is 8. This is the layout the products take.
    ///
    /// ```
    /// use ndarray::simd::Blocks4;
    /// // Two columns fill a block of 16 codes; the zero point is 1.
    /// let w = Blocks4::padded(1, 2, 16, &[0x53, 0, 0, 0, 0, 0, 0, 0], &[0.5], Some(&[1])).unwrap();
    /// let mut row = [0.0; 2];
    /// w.unpack_row(0, &mut row);
    /// assert_eq!(row, [1.0, 2.0]);
    /// ```
    pub fn padded(
        rows: usize, cols: usize, block: usize, codes: &'a [u8], scales: &'a [f32], zeros: Option<&'a [u8]>,
    ) -> Result<Self, Blocks4Error> {
        let blocks = blocks(cols, block)?;
        let (row_codes, row_zeros) = (blocks.saturating_mul(block), blocks.next_multiple_of(2));
        let w = Self {
            rows,
            cols,
            block,
            row_codes,
            row_zeros,
            codes,
            scales,
            zeros,
            zero: 8,
        };
        w.checked(rows.saturating_mul(row_codes) / 2, rows.saturating_mul(row_zeros) / 2)
    }

    /// Codes and zero points follow each other without padding, so a row may
    /// start within a byte. An absent zero point is 0.
    ///
    /// ```
    /// use ndarray::simd::Blocks4;
    /// // Rows of three codes: 1, 2, 3 and 4, 5, 6.
    /// let w = Blocks4::packed(2, 3, 16, &[0x21, 0x43, 0x65], &[1.0, 2.0], None).unwrap();
    /// let mut row = [0.0; 3];
    /// w.unpack_row(1, &mut row);
    /// assert_eq!(row, [8.0, 10.0, 12.0]);
    /// ```
    pub fn packed(
        rows: usize, cols: usize, block: usize, codes: &'a [u8], scales: &'a [f32], zeros: Option<&'a [u8]>,
    ) -> Result<Self, Blocks4Error> {
        let blocks = blocks(cols, block)?;
        let w = Self {
            rows,
            cols,
            block,
            row_codes: cols,
            row_zeros: blocks,
            codes,
            scales,
            zeros,
            zero: 0,
        };
        w.checked(rows.saturating_mul(cols).div_ceil(2), rows.saturating_mul(blocks).div_ceil(2))
    }

    /// A size that does not fit a `usize` is saturated, and no slice is that
    /// long.
    fn checked(self, codes: usize, zeros: usize) -> Result<Self, Blocks4Error> {
        exact("4-bit codes", self.codes.len(), codes)?;
        exact("scales", self.scales.len(), self.rows.saturating_mul(self.cols.div_ceil(self.block)))?;
        if let Some(z) = self.zeros {
            exact("4-bit zero points", z.len(), zeros)?;
        }
        Ok(self)
    }

    /// Rows and columns.
    ///
    /// ```
    /// use ndarray::simd::Blocks4;
    /// let w = Blocks4::packed(2, 3, 16, &[0; 3], &[1.0; 2], None).unwrap();
    /// assert_eq!(w.dim(), (2, 3));
    /// ```
    pub fn dim(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn zero_point(&self, row: usize, block: usize) -> u8 {
        self.zeros
            .map_or(self.zero, |z| nibble(z, row * self.row_zeros + block))
    }

    /// Row `row` as f32, each weight rounded once. Examples are at
    /// [`Blocks4::padded`] and [`Blocks4::packed`].
    ///
    /// # Panics
    ///
    /// Panics if there is no such row or `out` is not one row long.
    pub fn unpack_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows, "row {row} of {}", self.rows);
        assert_eq!(out.len(), self.cols, "one value per column");
        let blocks = self.cols.div_ceil(self.block);
        for (b, out) in out.chunks_mut(self.block).enumerate() {
            let (scale, zero) = (self.scales[row * blocks + b], f32::from(self.zero_point(row, b)));
            let value: [f32; 16] = std::array::from_fn(|q| scale * (q as f32 - zero));
            let at = row * self.row_codes + b * self.block;
            for (i, o) in out.iter_mut().enumerate() {
                *o = value[usize::from(nibble(self.codes, at + i))];
            }
        }
    }
}

/// The code of each lane that starts at bit `at`.
#[inline(always)]
fn nibbles(words: U32x16, at: U32x16) -> F32x16 {
    let code = (words >> at).reinterpret_as_i32x16(ReinterpretBits);
    (code & I32x16::splat(15)).cast_f32()
}

/// Rows of `a`, laid out so that a register of it meets a register of codes.
trait Operand {
    /// What one chunk of one row is multiplied by.
    type Chunk: Copy;
    fn chunk(row: &[f32], block: usize) -> Self::Chunk;
    /// Per lane of eight codes, the sum of `a * (code - zero)` for each row.
    fn lanes<const T: usize>(codes: &[u8; CHUNK / 2], zero: F32x16, a: [&Self::Chunk; T]) -> [F32x16; T];
}

/// f32 as it is: `chunk[j][lane]` is the factor of code `j` of a lane.
struct Exact;

impl Operand for Exact {
    type Chunk = [[f32; 16]; LANE];

    fn chunk(row: &[f32], _: usize) -> Self::Chunk {
        std::array::from_fn(|j| std::array::from_fn(|l| row.get(l * LANE + j).copied().unwrap_or(0.0)))
    }

    #[inline(always)]
    fn lanes<const T: usize>(codes: &[u8; CHUNK / 2], zero: F32x16, a: [&Self::Chunk; T]) -> [F32x16; T] {
        let bytes = codes.as_chunks::<4>().0;
        let words = U32x16::from_array(std::array::from_fn(|l| u32::from_le_bytes(bytes[l])));
        let mut sums = [F32x16::splat(0.0); T];
        for j in 0..LANE {
            let weight = nibbles(words, U32x16::splat(4 * j as u32)) - zero;
            for (sum, a) in sums.iter_mut().zip(a) {
                *sum = weight.mul_add(F32x16::from_array(a[j]), *sum);
            }
        }
        sums
    }
}

/// `a` rounded to 8 bits, symmetric, with one scale per block.
struct Rounded;

/// The even and the odd codes of the chunk's lanes, their sum, and the scale.
#[derive(Clone, Copy)]
struct Bytes {
    even: [i8; 64],
    odd: [i8; 64],
    sum: [f32; 16],
    scale: [f32; 16],
}

impl Operand for Rounded {
    type Chunk = Bytes;

    fn chunk(row: &[f32], block: usize) -> Bytes {
        let mut q = [0i8; CHUNK];
        let mut scale = [0.0; 16];
        let block = block.min(CHUNK);
        for (b, part) in row.chunks(block).enumerate() {
            let most = part.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // `max` drops a NaN, and a code cannot hold one; the scale can.
            let nan = part.iter().any(|v| v.is_nan());
            let step = if nan { f32::NAN } else { most / 127.0 };
            if step > 0.0 {
                for (q, v) in q[b * block..].iter_mut().zip(part) {
                    *q = (v / step).round() as i8;
                }
            }
            scale[b * block / LANE..(b + 1) * block / LANE].fill(step);
        }
        let sum = |l: usize| q[l * LANE..][..LANE].iter().map(|&q| f32::from(q)).sum();
        Bytes {
            even: std::array::from_fn(|i| q[2 * i]),
            odd: std::array::from_fn(|i| q[2 * i + 1]),
            sum: std::array::from_fn(sum),
            scale,
        }
    }

    #[inline(always)]
    fn lanes<const T: usize>(codes: &[u8; CHUNK / 2], zero: F32x16, a: [&Self::Chunk; T]) -> [F32x16; T] {
        let codes = U8x64::from_array(*codes);
        let (low, high) = (codes.low_nibbles(), codes.high_nibbles());
        a.map(|a| {
            let sum = I32x16::splat(0)
                .dot4_u8_i8_add(low, I8x64::from_array(a.even))
                .dot4_u8_i8_add(high, I8x64::from_array(a.odd));
            // Whole numbers below 2^15, so both steps are exact.
            (sum.cast_f32() - zero * F32x16::from_array(a.sum)) * F32x16::from_array(a.scale)
        })
    }
}

/// Scale and zero point of each lane of chunk `c`; `L` lanes share a block.
#[inline(always)]
fn lane_blocks<const L: usize>(scales: &[f32], zeros: Option<&[u8]>, zero: F32x16, c: usize) -> (F32x16, F32x16) {
    let blocks = 16 / L;
    let first = c * blocks;
    let mut last = [0.0; 16];
    let scales = match scales.get(first..first + blocks) {
        Some(all) => all,
        None => {
            let some = &scales[first..];
            last[..some.len()].copy_from_slice(some);
            &last[..blocks]
        }
    };
    let scale = F32x16::from_array(std::array::from_fn(|l| scales[l / L]));
    let Some(zeros) = zeros else {
        return (scale, zero);
    };
    // The chunk's zero points are one word, read in place like the codes.
    let bytes = &zeros[first / 2..];
    let word = match bytes.first_chunk::<4>() {
        Some(word) => u32::from_le_bytes(*word),
        None => bytes.iter().rev().fold(0, |w, b| w << 8 | u32::from(*b)),
    };
    let at = U32x16::from_array(std::array::from_fn(|l| 4 * (first % 2 + l / L) as u32));
    (scale, nibbles(U32x16::splat(word), at))
}

/// `y[t] = sum over the chunks of a row` for `T` rows of `a`.
#[inline]
fn row_products<O: Operand, const T: usize, const L: usize>(
    w: &Blocks4<'_>, row: usize, a: [&[O::Chunk]; T],
) -> [f32; T] {
    let blocks = w.cols.div_ceil(w.block);
    let codes = &w.codes[row * w.row_codes / 2..][..w.row_codes / 2];
    let scales = &w.scales[row * blocks..][..blocks];
    let zeros = w
        .zeros
        .map(|z| &z[row * w.row_zeros / 2..][..w.row_zeros / 2]);
    let zero = F32x16::splat(f32::from(w.zero));
    let chunks_per_block = (w.block / CHUNK).max(1);
    let mut last = [0u8; CHUNK / 2];
    let mut y = [F32x16::splat(0.0); T];
    // A block larger than a chunk may end in chunks without a column.
    for c in 0..a[0].len() {
        let codes = match codes[c * CHUNK / 2..].first_chunk() {
            Some(codes) => codes,
            None => {
                let some = &codes[c * CHUNK / 2..];
                last[..some.len()].copy_from_slice(some);
                &last
            }
        };
        let (scale, zero) = lane_blocks::<L>(scales, zeros, zero, c / chunks_per_block);
        let sums = O::lanes::<T>(codes, zero, std::array::from_fn(|t| &a[t][c]));
        for t in 0..T {
            y[t] = sums[t].mul_add(scale, y[t]);
        }
    }
    // The same pairs on every backend.
    std::array::from_fn(|t| {
        let mut v = y[t].to_array();
        for half in [8, 4, 2, 1] {
            for i in 0..half {
                v[i] += v[i + half];
            }
        }
        v[0]
    })
}

fn product<O: Operand>(a: ArrayView2<'_, f32>, w: &Blocks4<'_>, mut out: ArrayViewMut2<'_, f32>) {
    let (m, k) = a.dim();
    assert_eq!(k, w.cols, "a has {k} columns, the weights {}", w.cols);
    assert_eq!(out.dim(), (m, w.rows), "out has the wrong shape");
    let padded = w.row_codes.is_multiple_of(w.block) && (w.zeros.is_none() || w.row_zeros.is_multiple_of(2));
    assert!(padded, "the rows of the weights are not padded");
    if m == 0 || k == 0 || w.rows == 0 {
        out.fill(0.0);
        return;
    }
    let mut row = vec![0.0; k];
    let mut chunks = Vec::with_capacity(m * k.div_ceil(CHUNK));
    for a in a.rows() {
        row.iter_mut().zip(a).for_each(|(r, a)| *r = *a);
        chunks.extend(row.chunks(CHUNK).map(|part| O::chunk(part, w.block)));
    }
    let per_row = k.div_ceil(CHUNK);
    let a = |i: usize| &chunks[i * per_row..][..per_row];
    let one = match w.block {
        16 => row_products::<O, 1, 2>,
        32 => row_products::<O, 1, 4>,
        64 => row_products::<O, 1, 8>,
        _ => row_products::<O, 1, 16>,
    };
    let tile = match w.block {
        16 => row_products::<O, TILE, 2>,
        32 => row_products::<O, TILE, 4>,
        64 => row_products::<O, TILE, 8>,
        _ => row_products::<O, TILE, 16>,
    };
    let cached = (CACHED / (w.row_codes / 2)).max(1);
    for r0 in (0..w.rows).step_by(cached) {
        let rows = r0..(r0 + cached).min(w.rows);
        let tiles = m / TILE * TILE;
        for i in (0..tiles).step_by(TILE) {
            for r in rows.clone() {
                let y = tile(w, r, std::array::from_fn(|t| a(i + t)));
                (0..TILE).for_each(|t| out[[i + t, r]] = y[t]);
            }
        }
        for i in tiles..m {
            for r in rows.clone() {
                out[[i, r]] = one(w, r, [a(i)])[0];
            }
        }
    }
}

/// `out[i, r] = sum over k of a[i, k] * w[r, k]`, everything in f32.
///
/// The factors `code - zero_point` are exact; each step rounds once. No memory
/// is taken but for `a` in another order.
///
/// The scale is applied to the sum of eight products, so `a` near the largest
/// f32 overflows even where a tiny scale would have brought the result back.
///
/// # Panics
///
/// Panics if the shapes do not fit or `w` is not laid out as by
/// [`Blocks4::padded`].
///
/// ```
/// use ndarray::{arr2, Array2};
/// use ndarray::simd::{matmul_blocks4_f32, Blocks4};
/// let codes = [0x99u8; 16]; // every weight is scale * (9 - 8)
/// let w = Blocks4::padded(2, 16, 16, &codes, &[1.0, 0.5], None).unwrap();
/// let a = Array2::from_shape_fn((1, 16), |(_, k)| k as f32);
/// let mut y = Array2::zeros((1, 2));
/// matmul_blocks4_f32(a.view(), &w, y.view_mut());
/// assert_eq!(y, arr2(&[[120.0, 60.0]]));
/// ```
pub fn matmul_blocks4_f32(a: ArrayView2<'_, f32>, w: &Blocks4<'_>, out: ArrayViewMut2<'_, f32>) {
    product::<Exact>(a, w, out);
}

/// [`matmul_blocks4_f32`] with `a` rounded to 8 bits first, symmetric around 0
/// and with one scale per block (per 128 columns in longer blocks), so that the
/// sums within a block are whole
/// numbers ([`I32x16::dot4_u8_i8_add`]). Faster where that is one instruction,
/// and off by up to `0.5 / 127` of a block's largest `|a|` per factor. (Not in
/// blocks whose largest `|a|` is under about `1e-36`: there the scale itself
/// is subnormal.) A NaN in a block makes the rows that meet it NaN.
///
/// # Panics
///
/// Panics if the shapes do not fit or `w` is not laid out as by
/// [`Blocks4::padded`].
///
/// ```
/// use ndarray::{arr2, Array2};
/// use ndarray::simd::{matmul_blocks4_i8, Blocks4};
/// let codes = [0x99u8; 8];
/// let w = Blocks4::padded(1, 16, 16, &codes, &[1.0], None).unwrap();
/// let a = Array2::from_elem((1, 16), 127.0);
/// let mut y = Array2::zeros((1, 1));
/// matmul_blocks4_i8(a.view(), &w, y.view_mut());
/// assert_eq!(y, arr2(&[[2032.0]]));
/// ```
pub fn matmul_blocks4_i8(a: ArrayView2<'_, f32>, w: &Blocks4<'_>, out: ArrayViewMut2<'_, f32>) {
    product::<Rounded>(a, w, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Array2;

    struct Weights {
        codes: Vec<u8>,
        zeros: Vec<u8>,
        scales: Vec<f32>,
    }

    /// Something of every value, with no period that fits a register.
    fn some(i: usize) -> u8 {
        ((i * 7 + i / 5 + 3) % 16) as u8
    }

    /// Two codes to a byte, the earlier one low.
    fn pack(codes: impl Iterator<Item = u8>) -> Vec<u8> {
        let codes: Vec<u8> = codes.collect();
        codes
            .chunks(2)
            .map(|c| c[0] | c.get(1).map_or(0, |h| h << 4))
            .collect()
    }

    fn weights(rows: usize, row_codes: usize, blocks: usize, row_zeros: usize) -> Weights {
        Weights {
            codes: pack((0..rows * row_codes).map(some)),
            zeros: pack((0..rows * row_zeros).map(|i| some(i + 11))),
            scales: (0..rows * blocks)
                .map(|i| [0.5, 2.0, -1.0, 0.25, 4.0][i % 5])
                .collect(),
        }
    }

    /// Every block size, columns that end within a lane, a block and a chunk,
    /// and rows of `a` that fill tiles and do not.
    fn each_shape(mut check: impl FnMut(usize, usize, &Blocks4<'_>)) {
        for block in [16, 32, 64, 128, 256] {
            for cols in [1, 16, 37, 128, 133, 300] {
                let blocks = usize::div_ceil(cols, block);
                let zeros = blocks.next_multiple_of(2);
                let w = weights(9, blocks * block, blocks, zeros);
                for given in [true, false] {
                    let z = given.then_some(&w.zeros[..]);
                    let b = Blocks4::padded(9, cols, block, &w.codes, &w.scales, z).unwrap();
                    for m in [1, 8, 10] {
                        check(m, cols, &b);
                    }
                }
            }
        }
    }

    fn reference(a: &Array2<f32>, w: &Blocks4<'_>) -> Array2<f64> {
        let mut rows = Array2::<f32>::zeros(w.dim());
        for (r, mut row) in rows.rows_mut().into_iter().enumerate() {
            w.unpack_row(r, row.as_slice_mut().unwrap());
        }
        // Not `dot`: these tests are also built with `blas` and no library.
        Array2::from_shape_fn((a.nrows(), rows.nrows()), |(i, r)| {
            let pairs = a.row(i).into_iter().zip(rows.row(r));
            pairs.map(|(a, w)| f64::from(*a) * f64::from(*w)).sum()
        })
    }

    /// Whole numbers and powers of two, so that every sum is exact.
    #[test]
    fn both_products_are_the_sum_of_their_definition() {
        each_shape(|m, k, w| {
            let mut y = Array2::zeros((m, w.dim().0));
            let a = Array2::from_shape_fn((m, k), |(i, k)| ((i * 5 + k * 3) % 13) as f32 - 6.0);
            matmul_blocks4_f32(a.view(), w, y.view_mut());
            assert_eq!(y.mapv(f64::from), reference(&a, w), "{m} {k} {w:?}");
            // One value of 127 in each block makes the scale of `a` 1.
            let a = Array2::from_shape_fn((m, k), |(i, k)| if k % 16 == 0 { 127.0 } else { (i + k) as f32 % 9.0 });
            matmul_blocks4_i8(a.view(), w, y.view_mut());
            assert_eq!(y.mapv(f64::from), reference(&a, w), "i8 {m} {k} {w:?}");
        });
    }

    #[test]
    fn rounding_stays_within_its_bound() {
        each_shape(|m, k, w| {
            let a = Array2::from_shape_fn((m, k), |(i, k)| ((i * 31 + k * 17) as f32).sin());
            let (want, mut y) = (reference(&a, w), Array2::zeros((m, w.dim().0)));
            // |code - zero| <= 15 and |scale| <= 4, and |a| <= 1.
            let most = 60.0 * k as f64;
            for (rounded, step) in [(false, 1e-6), (true, 0.5 / 127.0)] {
                if rounded {
                    matmul_blocks4_i8(a.view(), w, y.view_mut());
                } else {
                    matmul_blocks4_f32(a.view(), w, y.view_mut());
                }
                for (y, want) in y.iter().zip(&want) {
                    assert!((f64::from(*y) - want).abs() <= step * most, "{y} for {want}, i8 {rounded}");
                }
            }
        });
    }

    #[test]
    fn rows_without_padding_start_within_a_byte() {
        let (rows, cols, block) = (5, 37, 16);
        let w = weights(rows, cols, 3, 3);
        let (code, zero) = (|r, c| some(r * cols + c), |r, c| some(r * 3 + c / block + 11));
        for given in [true, false] {
            let z = given.then_some(&w.zeros[..]);
            let b = Blocks4::packed(rows, cols, block, &w.codes, &w.scales, z).unwrap();
            for r in 0..rows {
                let mut row = vec![0.0; cols];
                b.unpack_row(r, &mut row);
                for (c, v) in row.iter().enumerate() {
                    let z = if given { zero(r, c) } else { 0 };
                    let want = f32::from(code(r, c)) - f32::from(z);
                    assert_eq!(*v, want * w.scales[r * 3 + c / block], "{r} {c} {given}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "not padded")]
    fn a_product_wants_padded_rows() {
        let w = weights(2, 20, 2, 2);
        let b = Blocks4::packed(2, 20, 16, &w.codes, &w.scales, None).unwrap();
        matmul_blocks4_f32(Array2::zeros((1, 20)).view(), &b, Array2::zeros((1, 2)).view_mut());
    }

    /// Codes in place, but three zero points a row: the second row's start
    /// within a byte.
    #[test]
    #[should_panic(expected = "not padded")]
    fn a_product_wants_padded_zero_points() {
        let w = weights(2, 48, 3, 3);
        let b = Blocks4::packed(2, 48, 16, &w.codes, &w.scales, Some(&w.zeros)).unwrap();
        matmul_blocks4_f32(Array2::zeros((1, 48)).view(), &b, Array2::zeros((1, 2)).view_mut());
    }

    /// Without zero points those rows are laid out alike.
    #[test]
    fn whole_blocks_without_zero_points_need_no_padding() {
        let w = weights(2, 48, 3, 3);
        let b = Blocks4::packed(2, 48, 16, &w.codes, &w.scales, None).unwrap();
        let a = Array2::from_shape_fn((1, 48), |(_, k)| (k % 7) as f32);
        let mut y = Array2::zeros((1, 2));
        matmul_blocks4_f32(a.view(), &b, y.view_mut());
        assert_eq!(y.mapv(f64::from), reference(&a, &b));
    }

    #[test]
    fn nan_stays_nan() {
        let w = Blocks4::padded(1, 32, 16, &[0x99; 16], &[1.0; 2], None).unwrap();
        let mut y = Array2::zeros((2, 1));
        let mut a = Array2::from_elem((2, 32), 127.0);
        a[[1, 20]] = f32::NAN;
        for product in [matmul_blocks4_f32, matmul_blocks4_i8] {
            product(a.view(), &w, y.view_mut());
            assert_eq!(y[[0, 0]], 32.0 * 127.0);
            assert!(y[[1, 0]].is_nan());
        }
    }

    #[test]
    fn a_shape_past_usize_is_refused() {
        for rows in [1 << (usize::BITS - 1), usize::MAX] {
            assert!(Blocks4::padded(rows, 32, 16, &[], &[], None).is_err());
            assert!(Blocks4::packed(rows, 32, 16, &[], &[], None).is_err());
        }
        assert!(Blocks4::padded(1, usize::MAX, 16, &[], &[], None).is_err());
    }

    #[test]
    fn a_buffer_of_another_size_is_refused() {
        let (c, s, z) = ([0u8; 32], [0f32; 4], [0u8; 2]);
        let what = |r: Result<Blocks4<'_>, Blocks4Error>| r.err().map(|e| (e.what, e.expected, e.got));
        assert_eq!(what(Blocks4::padded(2, 20, 16, &c, &s, Some(&z))), None);
        assert_eq!(what(Blocks4::padded(2, 20, 16, &c[1..], &s, None)), Some(("4-bit codes", 32, 31)));
        assert_eq!(what(Blocks4::padded(2, 20, 16, &c, &s[1..], None)), Some(("scales", 4, 3)));
        assert_eq!(what(Blocks4::padded(2, 20, 16, &c, &s, Some(&z[1..]))), Some(("4-bit zero points", 2, 1)));
        assert_eq!(what(Blocks4::packed(2, 20, 16, &c[..20], &s, Some(&z))), None);
        assert_eq!(what(Blocks4::packed(2, 20, 16, &c, &s, None)), Some(("4-bit codes", 20, 32)));
        for block in [0, 8, 24] {
            assert_eq!(what(Blocks4::padded(2, 20, block, &c, &s, None)).unwrap().0, "block size");
        }
    }
}
