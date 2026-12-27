//! Exact unsigned folds whose accumulator width is chosen once, from a bound
//! that is known before the fold (DYNAMIC-CARRY-01). Lab code.
use ndarray::simd::{U16x32, U32x16, U64x8, U8x64};

/// An upper bound of a fold of non-negative products, never below the truth.
/// `None` where even `u128` does not hold it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bound(pub Option<u128>);

impl Bound {
    /// `Σ m_i a_i b_i <= (Σ m_i) · max a · max b`. `total` is the sum of the
    /// multiplicities, not the number of different positions.
    pub fn products(total: u64, a_max: u64, b_max: u64) -> Self {
        let ab = u128::from(a_max) * u128::from(b_max);
        Self(ab.checked_mul(u128::from(total)))
    }

    /// `Σ_p a_p b_p <= (Σ a)(Σ b)` for non-negative `a`, `b`. For the row counts
    /// of two relations the factors are their lengths: nothing is scanned.
    pub fn sums(a_sum: u64, b_sum: u64) -> Self {
        Self(Some(u128::from(a_sum) * u128::from(b_sum)))
    }

    /// Does an accumulator of `bits` hold every partial sum?
    pub fn fits(self, bits: u32) -> bool {
        self.0.is_some_and(|b| bits >= 128 || b >> bits == 0)
    }
}

/// `max` of a column and the change counter it was taken at.
#[derive(Clone, Copy, Debug)]
pub struct Certificate {
    pub max: u64,
    pub generation: u64,
}

/// A column that counts its changes.
pub struct Column {
    values: Vec<u64>,
    generation: u64,
}

impl Column {
    pub fn new(values: Vec<u64>) -> Self {
        Self { values, generation: 0 }
    }
    pub fn values(&self) -> &[u64] {
        &self.values
    }
    pub fn certify(&self) -> Certificate {
        Certificate {
            max: self.values.iter().copied().max().unwrap_or(0),
            generation: self.generation,
        }
    }
    pub fn set(&mut self, at: usize, v: u64) {
        self.values[at] = v;
        self.generation += 1;
    }
    /// The bound, unless the column changed since.
    pub fn check(&self, c: Certificate) -> Option<u64> {
        (c.generation == self.generation).then_some(c.max)
    }
}

/// Steps a `u32` lane holds when each adds two products of bytes.
pub const STEPS_U8: usize = (u32::MAX / (2 * 255 * 255)) as usize;
/// Steps a `u32` lane holds when each adds one 16-bit half.
pub const STEPS_U16: usize = (u32::MAX / 65_535) as usize;

fn total32(v: U32x16) -> u64 {
    v.to_array().iter().map(|&v| u64::from(v)).sum()
}

/// `U32x16` has `+` on every backend but `+=` only on x86.
fn add(a: U32x16, b: U32x16) -> U32x16 {
    a + b
}

/// Both 16-bit halves of every `u32` lane, added.
#[inline(always)]
fn pairs(v: U16x32) -> U32x16 {
    use ndarray::simd::ReinterpretBits;
    let v = v.reinterpret_as_u32x16(ReinterpretBits);
    let s = U32x16::splat(16);
    ((v << s) >> s) + (v >> s)
}

/// `Σ a b` over bytes: products in `u16`, partial sums in `u32`, widened every
/// `steps` blocks. Exact for `steps <= STEPS_U8`, whatever the length.
#[inline(always)]
pub fn dot_u8_every(a: &[u8], b: &[u8], steps: usize) -> u64 {
    assert_eq!(a.len(), b.len());
    let ((a, ra), (b, rb)) = (a.as_chunks::<64>(), b.as_chunks::<64>());
    let mut total: u64 = ra
        .iter()
        .zip(rb)
        .map(|(&a, &b)| u64::from(a) * u64::from(b))
        .sum();
    for (a, b) in a.chunks(steps).zip(b.chunks(steps)) {
        let (mut lo, mut hi) = (U32x16::splat(0), U32x16::splat(0));
        for (a, b) in a.iter().zip(b) {
            let (a, b) = (U8x64::from_array(*a), U8x64::from_array(*b));
            lo = add(lo, pairs(U16x32::from_u8x64_lo(a).mullo(U16x32::from_u8x64_lo(b))));
            hi = add(hi, pairs(U16x32::from_u8x64_hi(a).mullo(U16x32::from_u8x64_hi(b))));
        }
        total += total32(lo) + total32(hi);
    }
    total
}

pub fn dot_u8(a: &[u8], b: &[u8]) -> u64 {
    dot_u8_every(a, b, STEPS_U8)
}

/// `Σ a b` over `u16`: the low and the high half of each product are summed
/// apart in `u32` lanes, so no lane is wider than the operands' product.
#[inline(always)]
pub fn dot_u16_every(a: &[u16], b: &[u16], steps: usize) -> u64 {
    assert_eq!(a.len(), b.len());
    let ((a, ra), (b, rb)) = (a.as_chunks::<32>(), b.as_chunks::<32>());
    let mut total: u64 = ra
        .iter()
        .zip(rb)
        .map(|(&a, &b)| u64::from(a) * u64::from(b))
        .sum();
    // Two halves per lane and step.
    for (a, b) in a.chunks(steps / 2).zip(b.chunks(steps / 2)) {
        let (mut lo, mut hi) = (U32x16::splat(0), U32x16::splat(0));
        for (a, b) in a.iter().zip(b) {
            let (a, b) = (U16x32::from_array(*a), U16x32::from_array(*b));
            lo = add(lo, pairs(a.mullo(b)));
            hi = add(hi, pairs(a.mul_high(b)));
        }
        total += total32(lo) + (total32(hi) << 16);
    }
    total
}

pub fn dot_u16(a: &[u16], b: &[u16]) -> u64 {
    dot_u16_every(a, b, STEPS_U16)
}

/// `Σ a b` over `u64` lanes that hold less than `2^32`, where the caller has
/// proved that the total fits `u64`. No check inside.
#[inline(always)]
pub fn dot_proven(a: &[u64], b: &[u64]) -> u64 {
    assert_eq!(a.len(), b.len());
    let ((a, ra), (b, rb)) = (a.as_chunks::<32>(), b.as_chunks::<32>());
    let mut acc = [U64x8::splat(0); 4];
    for (a, b) in a.iter().zip(b) {
        for (k, acc) in acc.iter_mut().enumerate() {
            let at = 8 * k..8 * k + 8;
            *acc += U64x8::from_slice(&a[at.clone()]).mul_lo32(U64x8::from_slice(&b[at]));
        }
    }
    let rest: u64 = ra
        .iter()
        .zip(rb)
        .map(|(&a, &b)| a.wrapping_mul(b))
        .fold(0, u64::wrapping_add);
    (acc[0] + acc[1] + acc[2] + acc[3])
        .reduce_sum()
        .wrapping_add(rest)
}

/// Without a bound: the same fold, which also ORs its operands. High bits that
/// no lane had prove the result afterwards; otherwise the tile is folded again
/// in `u128`. Nothing is lost: the operands are still there.
#[inline(always)]
pub fn dot_detect(a: &[u64], b: &[u64]) -> Option<u128> {
    /// Values per tile: `2^12` products below `2^52` stay below `2^64`.
    const TILE: usize = 1 << 12;
    let mut total = 0u128;
    for (a, b) in a.chunks(TILE).zip(b.chunks(TILE)) {
        let ((a8, ra), (b8, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
        let z = U64x8::splat(0);
        let (mut acc, mut oa, mut ob) = (z, z, z);
        for (a, b) in a8.iter().zip(b8) {
            let (a, b) = (U64x8::from_array(*a), U64x8::from_array(*b));
            acc += a.mul_lo32(b);
            oa |= a;
            ob |= b;
        }
        let or = |v: U64x8, r: &[u64]| v.to_array().iter().chain(r).fold(0, |a, b| a | b);
        if or(oa, ra) >> 26 == 0 && or(ob, rb) >> 26 == 0 {
            let rest: u64 = ra.iter().zip(rb).map(|(a, b)| a * b).sum();
            total = total.checked_add(u128::from(acc.reduce_sum() + rest))?;
        } else {
            total = total.checked_add(dot_u128(a, b)?)?;
        }
    }
    Some(total)
}

/// The baseline of `Cube::join_size`: every product and the sum in 128 bits,
/// checked.
#[inline(always)]
pub fn dot_u128(a: &[u64], b: &[u64]) -> Option<u128> {
    a.iter()
        .zip(b)
        .try_fold(0u128, |acc, (&a, &b)| acc.checked_add(u128::from(a) * u128::from(b)))
}

/// The same with `i128`, as written there.
#[inline(always)]
pub fn dot_i128(a: &[i64], b: &[i64]) -> Option<i128> {
    a.iter()
        .zip(b)
        .try_fold(0i128, |acc, (&x, &y)| acc.checked_add(i128::from(x).checked_mul(i128::from(y))?))
}

/// `y[j] += x · m[j]`, one hop of a weighted propagation.
macro_rules! hop {
    ($name:ident, $t:ty) => {
        /// `y = Mᵀ x` for an `n × n` matrix of multiplicities; the caller has
        /// proved that every `y[j]` fits.
        #[inline(never)]
        pub fn $name(x: &[$t], m: &[u8], y: &mut [$t]) {
            y.fill(0 as $t);
            for (&x, row) in x.iter().zip(m.chunks_exact(y.len())) {
                if x != 0 as $t {
                    for (y, &m) in y.iter_mut().zip(row) {
                        *y += x * m as $t;
                    }
                }
            }
        }
    };
}
hop!(hop_u16, u16);
hop!(hop_u32, u32);
hop!(hop_u64, u64);
hop!(hop_u128, u128);
hop!(hop_f32, f32);
hop!(hop_f64, f64);

/// The checked form: `None` when a sum passes `u64`.
#[inline(never)]
pub fn hop_checked(x: &[u64], m: &[u8], y: &mut [u64]) -> Option<()> {
    y.fill(0);
    let mut ok = true;
    for (&x, row) in x.iter().zip(m.chunks_exact(y.len())) {
        if x != 0 {
            for (y, &m) in y.iter_mut().zip(row) {
                let (p, a) = x.overflowing_mul(u64::from(m));
                let (s, b) = y.overflowing_add(p);
                *y = s;
                ok &= !(a | b);
            }
        }
    }
    ok.then_some(())
}

/// Multiplicities as bit planes over 64-value groups: plane `k` holds bit `k`
/// (the layout of lance-graph's `CountPlanes`), and beside each plane one bit
/// per group that has any bit in it.
pub struct Planes {
    pub planes: Vec<Vec<u64>>,
    pub used: Vec<Vec<u64>>,
}

impl Planes {
    pub fn new(m: &[u32]) -> Self {
        let bits = m.iter().map(|m| 32 - m.leading_zeros()).max().unwrap_or(0);
        let planes: Vec<Vec<u64>> = (0..bits)
            .map(|k| {
                m.chunks(64)
                    .map(|g| {
                        g.iter()
                            .enumerate()
                            .fold(0, |w, (i, m)| w | u64::from(m >> k & 1) << i)
                    })
                    .collect()
            })
            .collect();
        let used = planes
            .iter()
            .map(|p: &Vec<u64>| {
                p.chunks(64)
                    .map(|g| {
                        g.iter()
                            .enumerate()
                            .fold(0, |w, (i, v)| w | u64::from(*v != 0) << i)
                    })
                    .collect()
            })
            .collect();
        Self { planes, used }
    }

    /// `Σ m[i]` over the mask: `Σ_k 2^k popcount(plane_k ∧ mask)`.
    pub fn sum(&self, mask: &[u64]) -> u64 {
        self.planes
            .iter()
            .enumerate()
            .map(|(k, p)| and_count(p, mask) << k)
            .sum()
    }

    /// The same, reading only groups that have a bit.
    pub fn sum_used(&self, mask: &[u64]) -> u64 {
        let one = |(k, (p, used)): (usize, (&Vec<u64>, &Vec<u64>))| {
            let mut n = 0u64;
            for (g, &u) in used.iter().enumerate() {
                let mut u = u;
                while u != 0 {
                    let w = 64 * g + u.trailing_zeros() as usize;
                    n += u64::from((p[w] & mask[w]).count_ones());
                    u &= u - 1;
                }
            }
            n << k
        };
        self.planes
            .iter()
            .zip(&self.used)
            .enumerate()
            .map(one)
            .sum()
    }
}

fn and_count(a: &[u64], b: &[u64]) -> u64 {
    let ((a, ra), (b, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut n = U64x8::splat(0);
    for (a, b) in a.iter().zip(b) {
        n += (U64x8::from_array(*a) & U64x8::from_array(*b)).popcnt();
    }
    n.reduce_sum()
        + ra.iter()
            .zip(rb)
            .map(|(a, b)| u64::from((a & b).count_ones()))
            .sum::<u64>()
}

/// `Σ m[i]` over a mask, dense in byte lanes.
pub fn masked_sum_u8(m: &[u8], mask: &[u64]) -> u64 {
    let zero = U8x64::splat(0);
    let sum = |m: [u8; 64], w| U8x64::mask_blend(w, zero, U8x64::from_array(m)).sum_bytes_u64();
    let (blocks, rest) = m.as_chunks::<64>();
    let full: u64 = blocks.iter().zip(mask).map(|(m, &w)| sum(*m, w)).sum();
    if rest.is_empty() {
        return full;
    }
    let mut last = [0; 64];
    last[..rest.len()].copy_from_slice(rest);
    full + sum(last, mask[blocks.len()])
}

/// A bit matrix as disjoint rectangles: rows with the same columns together.
/// `(rows, columns)` as lists; the last field of each is a bit row.
pub struct Rectangles {
    pub parts: Vec<(Vec<u32>, Vec<u64>)>,
}

impl Rectangles {
    pub fn discover(rows: &[Vec<u64>]) -> Self {
        let mut order: Vec<u32> = (0..rows.len() as u32).collect();
        order.sort_unstable_by(|&a, &b| rows[a as usize].cmp(&rows[b as usize]));
        let mut parts: Vec<(Vec<u32>, Vec<u64>)> = vec![];
        for r in order {
            let bits = &rows[r as usize];
            match parts.last_mut() {
                Some((rs, b)) if b == bits => rs.push(r),
                _ => parts.push((vec![r], bits.clone())),
            }
        }
        Self { parts }
    }

    /// `Σ_{(i,j) ∈ R} a_i b_j = Σ_k (Σ_{A_k} a)(Σ_{B_k} b)`.
    pub fn fold(&self, a: &[u8], b: &[u8]) -> u128 {
        self.parts
            .iter()
            .map(|(rs, cols)| {
                let left: u64 = rs.iter().map(|&r| u64::from(a[r as usize])).sum();
                u128::from(left) * u128::from(masked_sum_u8(b, cols))
            })
            .sum()
    }
}

/// `Σ_i a_i Σ_{j ∈ N(i)} b_j`: one narrow sum per row, one product per row.
pub fn fold_rows(rows: &[Vec<u64>], a: &[u8], b: &[u8]) -> u128 {
    let row = |(r, &a): (&Vec<u64>, &u8)| u64::from(a) * masked_sum_u8(b, r);
    rows.iter().zip(a).map(row).map(u128::from).sum()
}

/// Every pair visited, the sum in 64 bits.
pub fn fold_pairs(rows: &[Vec<u64>], a: &[u8], b: &[u8]) -> u128 {
    let mut t = 0u64;
    for (r, &a) in rows.iter().zip(a) {
        for (w, &bits) in r.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                t += u64::from(a) * u64::from(b[64 * w + bits.trailing_zeros() as usize]);
                bits &= bits - 1;
            }
        }
    }
    u128::from(t)
}

/// Is `Π f >= limit`? Answered without the product, whatever its size.
pub fn product_at_least(factors: &[u64], limit: u128) -> bool {
    if factors.contains(&0) {
        return limit == 0;
    }
    let mut p = 1u128;
    for &f in factors {
        match p.checked_mul(u128::from(f)) {
            Some(v) => p = v,
            None => return true,
        }
    }
    p >= limit
}

/// `Π f` in base `2^32` limbs, lowest first.
pub fn product_limbs(factors: &[u32]) -> Vec<u32> {
    let mut n = vec![1u32];
    for &f in factors {
        let mut carry = 0u64;
        for l in &mut n {
            carry += u64::from(*l) * u64::from(f);
            *l = carry as u32;
            carry >>= 32;
        }
        if carry != 0 {
            n.push(carry as u32);
        }
    }
    n
}
