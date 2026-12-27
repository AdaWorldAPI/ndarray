//! Exact decimals as sign, byte planes and one scale per column
//! (DYNAMIC-CARRY-02). Lab code.
//!
//! `value = ± M · 10^-scale`, `M = Σ_k plane_k · 256^k`. Polarity and presence
//! follow the P×M law of `abakus::pm`: `P = 0, M = 0` is SQL NULL, `P = 1,
//! M = 0` is zero. A plane that would be all zero is not there.
//!
//! PostgreSQL's `NumericSumAccum` (`numeric.c`) adds base-10,000 digits into
//! `int32`, positive and negative values apart, and carries once in 9,999
//! values. The folds here do the same with base 256 and a column at a time;
//! the decimal point is not touched until a number is printed.
use ndarray::simd::{I32x16, ReinterpretBits, U16x32, U32x16, U8x64};

/// A natural number, base `2^32`, lowest limb first, no leading zero limb.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Big(Vec<u32>);

impl Big {
    /// `self += v · 256^bytes`.
    pub fn add_shifted(&mut self, v: u64, bytes: usize) {
        let (limb, bits) = (bytes / 4, 8 * (bytes % 4));
        let mut carry = 0u64;
        let mut rest = u128::from(v) << bits;
        let mut at = limb;
        while rest != 0 || carry != 0 {
            if self.0.len() <= at {
                self.0.resize(at + 1, 0);
            }
            carry += u64::from(self.0[at]) + (rest as u32 as u64);
            self.0[at] = carry as u32;
            carry >>= 32;
            rest >>= 32;
            at += 1;
        }
    }
    /// `self = self · f + a`.
    fn mul_add(&mut self, f: u32, a: u32) {
        let mut carry = u64::from(a);
        for l in &mut self.0 {
            carry += u64::from(*l) * u64::from(f);
            *l = carry as u32;
            carry >>= 32;
        }
        if carry != 0 {
            self.0.push(carry as u32);
        }
    }
    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
    /// `|self - other|` and whether `self < other`.
    fn diff(mut self, mut other: Self) -> (Self, bool) {
        self.trim();
        other.trim();
        let less =
            (self.0.len(), self.0.iter().rev().collect::<Vec<_>>()) < (other.0.len(), other.0.iter().rev().collect());
        let (mut a, b) = if less { (other, self) } else { (self, other) };
        let mut borrow = 0i64;
        for (i, l) in a.0.iter_mut().enumerate() {
            let d = i64::from(*l) - i64::from(b.0.get(i).copied().unwrap_or(0)) + borrow;
            *l = d as u32;
            borrow = d >> 32;
        }
        a.trim();
        (a, less)
    }
    fn digits(mut self) -> String {
        let mut parts = vec![];
        self.trim();
        while !self.0.is_empty() {
            let mut rem = 0u64;
            for l in self.0.iter_mut().rev() {
                rem = rem << 32 | u64::from(*l);
                *l = (rem / 1_000_000_000) as u32;
                rem %= 1_000_000_000;
            }
            parts.push(rem);
            self.trim();
        }
        let mut s = parts.pop().map_or(String::from("0"), |p| p.to_string());
        parts.iter().rev().for_each(|p| s += &format!("{p:09}"));
        s
    }
}

/// An exact sum, split by sign until it is read. `None` of anything: NULL.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sum {
    pub pos: Big,
    pub neg: Big,
    pub scale: usize,
    /// Fraction digits to print, at most `scale`: PostgreSQL's `dscale`, the
    /// largest among the rows that were summed, not of the column.
    pub shown: usize,
    pub touched: bool,
}

impl Sum {
    /// As PostgreSQL prints it: all fraction digits of the scale, no `-0`.
    pub fn text(&self) -> Option<String> {
        if !self.touched {
            return None;
        }
        let (n, less) = self.pos.clone().diff(self.neg.clone());
        let mut s = n.digits();
        if self.scale > 0 {
            if s.len() <= self.scale {
                s = "0".repeat(self.scale + 1 - s.len()) + &s;
            }
            s.insert(s.len() - self.scale, '.');
        }
        // Every summed value is a multiple of 10^(scale - shown).
        s.truncate(s.len() - (self.scale - self.shown) - usize::from(self.scale > 0 && self.shown == 0));
        Some(if less { format!("-{s}") } else { s })
    }
}

/// A column of decimals with one scale.
#[derive(Clone, Debug, Default)]
pub struct Decimals {
    pub planes: Vec<Vec<u8>>,
    /// Polarity; with a zero magnitude, presence.
    pub pos: Vec<u64>,
    /// The scale of the coefficients, one for all.
    pub scale: usize,
    /// Fraction digits each value was written with. Empty: `scale` for all, as
    /// in a `numeric(p, s)` column.
    pub shown: Vec<u16>,
    rows: usize,
}

impl Decimals {
    /// Exact, from text. `None` for a value that is not a finite decimal: NaN
    /// and infinity have no coefficient. Nor for more than 65,535 fraction digits.
    pub fn parse(texts: &[Option<&str>]) -> Option<Self> {
        let scale = |t: &str| t.split_once('.').map_or(0, |(_, f)| f.len());
        let scale = texts.iter().flatten().map(|t| scale(t)).max().unwrap_or(0);
        let mut out = Self {
            planes: vec![],
            pos: vec![0; texts.len().div_ceil(64)],
            scale,
            shown: vec![0; texts.len()],
            rows: texts.len(),
        };
        for (i, t) in texts.iter().enumerate() {
            let Some(t) = t else { continue };
            let (neg, t) = t.strip_prefix('-').map_or((false, *t), |t| (true, t));
            let (int, frac) = t.split_once('.').unwrap_or((t, ""));
            if int.is_empty() && frac.is_empty() {
                return None;
            }
            out.shown[i] = u16::try_from(frac.len()).ok()?;
            let mut m = Big::default();
            for d in int.bytes().chain(frac.bytes()) {
                m.mul_add(10, u32::from(d.is_ascii_digit().then(|| d - b'0')?));
            }
            (frac.len()..scale).for_each(|_| m.mul_add(10, 0));
            m.trim();
            let bytes: Vec<u8> = m.0.iter().flat_map(|l| l.to_le_bytes()).collect();
            let used = bytes.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1);
            if !neg || used == 0 {
                out.pos[i / 64] |= 1 << (i % 64);
            }
            while out.planes.len() < used {
                out.planes.push(vec![0; texts.len()]);
            }
            bytes[..used]
                .iter()
                .zip(&mut out.planes)
                .for_each(|(b, p)| p[i] = *b);
        }
        Some(out)
    }

    /// From coefficients of at most 64 bits.
    pub fn of(v: &[i64], scale: usize) -> Self {
        let max = v.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        let planes = (0..(64 - max.leading_zeros()).div_ceil(8))
            .map(|k| {
                v.iter()
                    .map(|v| (v.unsigned_abs() >> (8 * k)) as u8)
                    .collect()
            })
            .collect();
        let pos = v
            .chunks(64)
            .map(|g| {
                g.iter()
                    .enumerate()
                    .fold(0, |w, (i, v)| w | u64::from(*v >= 0) << i)
            })
            .collect();
        Self {
            planes,
            pos,
            scale,
            shown: vec![],
            rows: v.len(),
        }
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    /// One bit per value that is not NULL.
    pub fn present(&self) -> Vec<u64> {
        let mut p = self.pos.clone();
        for plane in &self.planes {
            for (w, g) in p.iter_mut().zip(plane.chunks(64)) {
                *w |= g
                    .iter()
                    .enumerate()
                    .fold(0, |w, (i, b)| w | u64::from(*b != 0) << i);
            }
        }
        p
    }

    fn shown(&self, i: usize) -> usize {
        self.shown.get(i).map_or(self.scale, |&d| usize::from(d))
    }

    /// `SUM(x)` over the rows in `mask`.
    pub fn sum(&self, mask: &[u64]) -> Sum {
        let mut out = Sum {
            scale: self.scale,
            shown: most(&self.present(), mask, self.scale, self.shown.is_empty(), |i| self.shown(i)),
            touched: any(&self.present(), mask),
            ..Sum::default()
        };
        for (k, p) in self.planes.iter().enumerate() {
            let (all, neg) = plane_sum(p, &self.pos, mask);
            out.pos.add_shifted(all - neg, k);
            out.neg.add_shifted(neg, k);
        }
        out
    }

    /// `SUM(x · y)`; with `y` the multiplicities of the rows, a bag's `SUM(x)`.
    pub fn sum_product(&self, other: &Self, mask: &[u64]) -> Sum {
        let present: Vec<u64> = self
            .present()
            .iter()
            .zip(other.present())
            .map(|(a, b)| a & b)
            .collect();
        let mut out = Sum {
            scale: self.scale + other.scale,
            shown: most(
                &present,
                mask,
                self.scale + other.scale,
                self.shown.is_empty() && other.shown.is_empty(),
                |i| self.shown(i) + other.shown(i),
            ),
            touched: any(&present, mask),
            ..Sum::default()
        };
        // A NULL has no bit in any plane, so it adds 0 to every dot.
        let neg: Vec<u64> = self
            .pos
            .iter()
            .zip(&other.pos)
            .map(|(a, b)| a ^ b)
            .collect();
        for (j, a) in self.planes.iter().enumerate() {
            for (k, b) in other.planes.iter().enumerate() {
                let (all, neg) = plane_dot(a, b, &neg, mask);
                out.pos.add_shifted(all - neg, j + k);
                out.neg.add_shifted(neg, j + k);
            }
        }
        out
    }
}

/// The largest `shown` of the rows in both masks.
fn most(a: &[u64], b: &[u64], scale: usize, same: bool, shown: impl Fn(usize) -> usize) -> usize {
    if same {
        return scale;
    }
    let mut most = 0;
    for (w, (a, b)) in a.iter().zip(b).enumerate() {
        let mut m = a & b;
        while m != 0 {
            most = most.max(shown(64 * w + m.trailing_zeros() as usize));
            m &= m - 1;
        }
    }
    most
}

fn any(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b).any(|(a, b)| a & b != 0)
}

fn block(x: &[u8], i: usize) -> U8x64 {
    let x = &x[64 * i..];
    U8x64::from_array(
        x.first_chunk()
            .copied()
            .unwrap_or_else(|| core::array::from_fn(|i| x.get(i).copied().unwrap_or(0))),
    )
}

/// The sum of a plane's bytes under a mask, and of those not marked positive.
#[inline(never)]
pub fn plane_sum(x: &[u8], pos: &[u64], mask: &[u64]) -> (u64, u64) {
    let z = U8x64::splat(0);
    let (mut all, mut neg) = (0, 0);
    for (i, (&p, &m)) in pos.iter().zip(mask).enumerate() {
        let x = block(x, i);
        all += U8x64::mask_blend(m, z, x).sum_bytes_u64();
        neg += U8x64::mask_blend(m & !p, z, x).sum_bytes_u64();
    }
    (all, neg)
}

/// `Σ a b` under a mask, and the part whose bit in `neg` is set. Products in
/// `u16`, sums in `u32`, widened once in `STEPS_U8` blocks.
#[inline(never)]
pub fn plane_dot(a: &[u8], b: &[u8], neg: &[u64], mask: &[u64]) -> (u64, u64) {
    const STEPS: usize = super::kernels::STEPS_U8;
    let z = U8x64::splat(0);
    let mut out = [0u64; 2];
    for at in (0..mask.len()).step_by(STEPS) {
        let mut acc = [U32x16::splat(0); 4];
        for i in at..(at + STEPS).min(mask.len()) {
            let (x, y) = (block(a, i), block(b, i));
            for (k, m) in [mask[i], mask[i] & neg[i]].into_iter().enumerate() {
                let x = U8x64::mask_blend(m, z, x);
                acc[2 * k] = add(acc[2 * k], pairs(U16x32::from_u8x64_lo(x).mullo(U16x32::from_u8x64_lo(y))));
                acc[2 * k + 1] = add(acc[2 * k + 1], pairs(U16x32::from_u8x64_hi(x).mullo(U16x32::from_u8x64_hi(y))));
            }
        }
        for (k, v) in acc.iter().enumerate() {
            out[k / 2] += v.to_array().iter().map(|&v| u64::from(v)).sum::<u64>();
        }
    }
    (out[0], out[1])
}

/// `U32x16` has `+` on every backend but `+=` only on x86.
fn add(a: U32x16, b: U32x16) -> U32x16 {
    a + b
}

#[inline(always)]
fn pairs(v: U16x32) -> U32x16 {
    let v = v.reinterpret_as_u32x16(ReinterpretBits);
    let s = U32x16::splat(16);
    ((v << s) >> s) + (v >> s)
}

/// Additions of 24-bit magnitudes that 8 bits of headroom allow in `u32`...
pub const STEPS_M24: usize = 256;
/// ...and in `i32`, where one of them is the sign.
pub const STEPS_I24: usize = 128;

/// `Σ v` for `|v| < 2^24` held in `i32` lanes: signed partial sums.
#[inline(never)]
pub fn sum_i24(v: &[i32], steps: usize) -> i64 {
    let (b, rest) = v.as_chunks::<16>();
    let mut t: i64 = rest.iter().map(|&v| i64::from(v)).sum();
    for b in b.chunks(steps) {
        let s = b
            .iter()
            .fold(I32x16::splat(0), |s, b| s + I32x16::from_array(*b));
        t += s.to_array().iter().map(|&v| i64::from(v)).sum::<i64>();
    }
    t
}

/// `Σ ± m` for 24-bit magnitudes in `u32` lanes and a polarity plane, positive
/// and negative apart, as `NumericSumAccum` keeps them.
#[inline(never)]
pub fn sum_m24(m: &[u32], pos: &[u64], steps: usize) -> i64 {
    let (b, rest) = m.as_chunks::<16>();
    let bit = |i: usize| pos[i / 64] >> (i % 64) & 1 == 1;
    let at = 16 * b.len();
    let mut t: i64 = rest
        .iter()
        .enumerate()
        .map(|(i, &m)| if bit(at + i) { i64::from(m) } else { -i64::from(m) })
        .sum();
    let z = I32x16::splat(0);
    for (g, b) in b.chunks(steps).enumerate() {
        let (mut p, mut n) = (z, z);
        for (i, b) in b.iter().enumerate() {
            let i = g * steps + i;
            let (w, v) = ((pos[i / 4] >> (i % 4 * 16)) as u16, I32x16::from_array(b.map(|v| v as i32)));
            p += I32x16::mask_blend(w, z, v);
            n += I32x16::mask_blend(!w, z, v);
        }
        // The lanes are unsigned here.
        let sum = |v: I32x16| {
            v.to_array()
                .iter()
                .map(|&v| i64::from(v as u32))
                .sum::<i64>()
        };
        t += sum(p) - sum(n);
    }
    t
}

/// `Σ v` under a mask for any `i32`: the two 16-bit halves of `v + 2^31` are
/// summed apart in `u32` lanes, so no bound on the values is needed.
#[inline(never)]
pub fn sum_i32(v: &[i32], mask: &[u64]) -> i64 {
    let (b, rest) = v.as_chunks::<64>();
    let (z, top) = (I32x16::splat(0), I32x16::splat(i32::MIN));
    let (mut lo_t, mut hi_t, mut n) = (0u64, 0u64, 0i64);
    for (b, mask) in b
        .chunks(super::kernels::STEPS_U16 / 4)
        .zip(mask.chunks(super::kernels::STEPS_U16 / 4))
    {
        let (mut lo, mut hi) = (U32x16::splat(0), U32x16::splat(0));
        for (b, &m) in b.iter().zip(mask) {
            if m == 0 {
                continue;
            }
            n += i64::from(m.count_ones());
            for (k, q) in b.as_chunks::<16>().0.iter().enumerate() {
                let q = I32x16::mask_blend((m >> (16 * k)) as u16, z, I32x16::from_array(*q) ^ top);
                let q = U32x16::from_array(q.to_array().map(|v| v as u32));
                lo = add(lo, (q << U32x16::splat(16)) >> U32x16::splat(16));
                hi = add(hi, q >> U32x16::splat(16));
            }
        }
        let sum = |v: U32x16| v.to_array().iter().map(|&v| u64::from(v)).sum::<u64>();
        lo_t += sum(lo);
        hi_t += sum(hi);
    }
    let at = b.len();
    let tail: i64 = rest
        .iter()
        .enumerate()
        .filter(|(i, _)| mask[at] >> i & 1 == 1)
        .map(|(_, &v)| i64::from(v))
        .sum();
    ((hi_t << 16).wrapping_add(lo_t) as i64)
        .wrapping_sub(n.wrapping_mul(1 << 31))
        .wrapping_add(tail)
}

/// PostgreSQL's accumulator for values of one weight and scale: base-10,000
/// digits into `i32`, by sign, one carry pass in 9,999 values.
pub struct NumericSumAccum {
    pos: Vec<i32>,
    neg: Vec<i32>,
    uncarried: u32,
}

impl NumericSumAccum {
    pub fn new(digits: usize) -> Self {
        // Room for the sum of 2^40 values.
        Self {
            pos: vec![0; digits + 4],
            neg: vec![0; digits + 4],
            uncarried: 0,
        }
    }
    /// `digits` highest first.
    #[inline(never)]
    pub fn add(&mut self, neg: bool, digits: &[i16]) {
        if self.uncarried == 9_999 {
            self.carry();
        }
        let acc = if neg { &mut self.neg } else { &mut self.pos };
        let at = acc.len() - digits.len();
        for (a, &d) in acc[at..].iter_mut().zip(digits) {
            *a += i32::from(d);
        }
        self.uncarried += 1;
    }
    fn carry(&mut self) {
        for acc in [&mut self.pos, &mut self.neg] {
            let mut c = 0;
            for d in acc.iter_mut().rev() {
                *d += c;
                c = *d / 10_000;
                *d -= c * 10_000;
            }
        }
        self.uncarried = 0;
    }
    pub fn finish(mut self) -> i128 {
        self.carry();
        let read = |v: &[i32]| v.iter().fold(0i128, |a, &d| a * 10_000 + i128::from(d));
        read(&self.pos) - read(&self.neg)
    }
}
