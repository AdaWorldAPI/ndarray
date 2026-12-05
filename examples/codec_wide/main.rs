//! D-CODEC-WIDE-0 (EXO-537), Gate 2: the exact product of two Codec10 /
//! Codec11 magnitudes, split planes against native `u16` lanes.
//!
//! A magnitude is `A = a + 256·h`: a `u8` low byte and a high part `h`
//! (`0..=1` for Codec10, `0..=3` for Codec11). Polarity is the existing
//! P plane and plays no part in the magnitude product (it is `¬(P_a ⊕ P_b)`
//! in every layout), so this probe times magnitudes only.
//!
//! - SPLIT: `a` in a `U8x64`, `h` as one (Codec10) or two (Codec11) `u64`
//!   bitplanes. Crosswise: `A·B = a·b + 256·(a·k + b·h) + 65536·h·k`. The
//!   `a·b` term is the `u8 × u8` product (`mullo` on `u16` lanes); `a·k` and
//!   `b·h` are masked selections of low bytes (shifted for the `2·h1` digit);
//!   `h·k` is an AND of masks.
//! - NATIVE: the full magnitude in `u16` lanes (two `U16x32` per 64 lanes);
//!   `mullo` and `mul_high` give the low and high 16 bits.
//! - DECODE+NATIVE: SPLIT inputs widened to `u16` lanes first, then NATIVE.
//!
//! Every arm writes the exact product as four `u32` stripes and is compared
//! against a `u64` oracle over every magnitude pair (512² for Codec10,
//! 1024² for Codec11) before any time is printed. Lab probe, no library API.
//!
//!   cargo run --release --example codec_wide --features std
#![allow(clippy::needless_range_loop)]
// `+=` is not implemented for U32x16 on every backend; `a = a + b` is.
#![allow(clippy::assign_op_pattern)]

use std::hint::black_box;
use std::time::Instant;

use ndarray::simd::{ReinterpretBits as RB, U16x32, U32x16, U8x64};

/// Byte position, within each group of four lanes, of the lane stripe `k`
/// holds after the `u8 → u16 → u32` reinterprets (see `abakus::pm::PmMac`).
const STRIPE_BYTE: [usize; 4] = if cfg!(target_endian = "little") {
    [0, 2, 1, 3]
} else {
    [3, 1, 2, 0]
};

/// One `u8` operand split into four `u32` stripes in `STRIPE_BYTE` order.
#[inline(always)]
fn stripes1(x: U8x64) -> [U32x16; 4] {
    let x = x.reinterpret_as_u16x32(RB);
    let (e, o) = (x.shl(8).shr(8).reinterpret_as_u32x16(RB), x.shr(8).reinterpret_as_u32x16(RB));
    let s = U32x16::splat(16);
    [(e << s) >> s, e >> s, (o << s) >> s, o >> s]
}

/// The `u8 × u8` product in four `u32` stripes.
#[inline(always)]
fn stripes2(a: U8x64, b: U8x64) -> [U32x16; 4] {
    let (a, b) = (a.reinterpret_as_u16x32(RB), b.reinterpret_as_u16x32(RB));
    let even = a.shl(8).shr(8).mullo(b.shl(8).shr(8));
    let odd = a.shr(8).mullo(b.shr(8));
    let (e, o) = (even.reinterpret_as_u32x16(RB), odd.reinterpret_as_u32x16(RB));
    let s = U32x16::splat(16);
    [(e << s) >> s, e >> s, (o << s) >> s, o >> s]
}

/// A Codec10/11 magnitude block in split planes: `a + 256·(h[0] + 2·h[1])`.
#[derive(Clone, Copy)]
struct Split<const H: usize> {
    lo: U8x64,
    h: [u64; H],
}

/// Byte plane of a mask: 1 where set.
#[inline(always)]
fn ones(m: u64) -> U8x64 {
    U8x64::mask_blend(m, U8x64::splat(0), U8x64::splat(1))
}

/// SPLIT: crosswise product, exact, in `STRIPE_BYTE` stripes.
#[inline(always)]
fn mul_split<const H: usize>(x: Split<H>, y: Split<H>) -> [U32x16; 4] {
    let zero = U8x64::splat(0);
    let mut p = stripes2(x.lo, y.lo);
    // 256·(a·k + b·h): digit d of `k` (weight 2^d) selects `a`, and so on.
    for d in 0..H {
        let ak = stripes1(U8x64::mask_blend(y.h[d], zero, x.lo));
        let bh = stripes1(U8x64::mask_blend(x.h[d], zero, y.lo));
        let sh = U32x16::splat(8 + d as u32);
        for s in 0..4 {
            p[s] = p[s] + (ak[s] << sh) + (bh[s] << sh);
        }
    }
    // 65536·h·k = Σ 2^(16+i+j) · (h_i AND k_j).
    for i in 0..H {
        for j in 0..H {
            let hk = stripes1(ones(x.h[i] & y.h[j]));
            let sh = U32x16::splat(16 + (i + j) as u32);
            for s in 0..4 {
                p[s] = p[s] + (hk[s] << sh);
            }
        }
    }
    p
}

/// A magnitude block as `u16` lanes: lanes 0..32 and 32..64.
#[derive(Clone, Copy)]
struct Native {
    lo: U16x32,
    hi: U16x32,
}

/// NATIVE: `mullo` + `mul_high`, joined into `u32` by reinterpreting both as
/// `u32` lanes. Stripes: [lanes 0..32 even, 0..32 odd, 32..64 even, odd].
#[inline(always)]
fn mul_native(x: Native, y: Native) -> [U32x16; 4] {
    let s = U32x16::splat(16);
    let half = |a: U16x32, b: U16x32| {
        let (l, h) = (a.mullo(b).reinterpret_as_u32x16(RB), a.mul_high(b).reinterpret_as_u32x16(RB));
        ((l << s) >> s) + ((h << s) >> s << s) // even lanes: low halves
    };
    let half_odd = |a: U16x32, b: U16x32| {
        let (l, h) = (a.mullo(b).reinterpret_as_u32x16(RB), a.mul_high(b).reinterpret_as_u32x16(RB));
        (l >> s) + (h >> s << s) // odd lanes: high halves
    };
    [half(x.lo, y.lo), half_odd(x.lo, y.lo), half(x.hi, y.hi), half_odd(x.hi, y.hi)]
}

/// Split planes widened to `u16` lanes.
#[inline(always)]
fn decode<const H: usize>(x: Split<H>) -> Native {
    let mut hb = U8x64::splat(0);
    for d in 0..H {
        hb = hb.saturating_add(U8x64::mask_blend(x.h[d], U8x64::splat(0), U8x64::splat(1 << d)));
    }
    let w = |f: fn(U8x64) -> U16x32| f(x.lo).saturating_add(f(hb).shl(8));
    Native {
        lo: w(U16x32::from_u8x64_lo),
        hi: w(U16x32::from_u8x64_hi),
    }
}

/// Lane order of `mul_split`'s stripes.
fn unstripe_split(p: [U32x16; 4]) -> [u64; 64] {
    let mut out = [0u64; 64];
    for k in 0..4 {
        let v = p[k].to_array();
        for j in 0..16 {
            out[4 * j + STRIPE_BYTE[k]] = u64::from(v[j]);
        }
    }
    out
}

/// Lane order of `mul_native`'s stripes (u16 lane `2j` is the low half of
/// `u32` lane `j` on a little-endian target).
fn unstripe_native(p: [U32x16; 4]) -> [u64; 64] {
    let le = cfg!(target_endian = "little");
    let mut out = [0u64; 64];
    for (k, base, odd) in [(0, 0, false), (1, 0, true), (2, 32, false), (3, 32, true)] {
        let v = p[k].to_array();
        for j in 0..16 {
            let lane = base + 2 * j + usize::from(odd == le);
            out[lane] = u64::from(v[j]);
        }
    }
    out
}

/// Every pair of magnitudes in `0..max`, 64 per block, as split planes.
/// Both operands as split planes, and their magnitudes for the oracle.
type Blocks<const H: usize> = (Vec<Split<H>>, Vec<Split<H>>, Vec<[u32; 64]>, Vec<[u32; 64]>);

fn blocks<const H: usize>(max: u32) -> Blocks<H> {
    let (mut xs, mut ys, mut xa, mut ya) = (vec![], vec![], vec![], vec![]);
    let pairs: Vec<(u32, u32)> = (0..max)
        .flat_map(|a| (0..max).map(move |b| (a, b)))
        .collect();
    for chunk in pairs.chunks(64) {
        let (mut x, mut y) = ([0u32; 64], [0u32; 64]);
        for (i, &(a, b)) in chunk.iter().enumerate() {
            (x[i], y[i]) = (a, b);
        }
        let split = |v: &[u32; 64]| {
            let mut h = [0u64; H];
            for i in 0..64 {
                for d in 0..H {
                    h[d] |= u64::from(v[i] >> (8 + d) & 1) << i;
                }
            }
            Split {
                lo: U8x64::from_array(v.map(|m| m as u8)),
                h,
            }
        };
        xs.push(split(&x));
        ys.push(split(&y));
        xa.push(x);
        ya.push(y);
    }
    (xs, ys, xa, ya)
}

/// Best-of-50 time per arm, the arms interleaved: each sample runs every
/// arm once, starting from a different arm each time, so cache, clock and
/// thermal drift do not favour whichever arm happens to run first.
fn time_interleaved(n: usize, arms: &mut [(&str, &mut dyn FnMut() -> u32)]) {
    let k = arms.len();
    let mut best = vec![f64::MAX; k];
    for sample in 0..50 {
        for j in 0..k {
            let a = (sample + j) % k;
            let t = Instant::now();
            black_box((arms[a].1)());
            best[a] = best[a].min(t.elapsed().as_nanos() as f64 / n as f64);
        }
    }
    for (a, (label, _)) in arms.iter().enumerate() {
        println!("{label:<52} {:>8.2} ns per 64 lanes", best[a]);
    }
}

/// Folds four stripes into one `u32`, so no arm's work is dead.
#[inline(always)]
fn sink(p: [U32x16; 4]) -> U32x16 {
    p[0] + p[1] + p[2] + p[3]
}

fn run<const H: usize>(name: &str, max: u32) {
    let (xs, ys, xa, ya) = blocks::<H>(max);
    let (nx, ny): (Vec<Native>, Vec<Native>) =
        (xs.iter().map(|&x| decode(x)).collect(), ys.iter().map(|&y| decode(y)).collect());
    for b in 0..xs.len() {
        let want: [u64; 64] = core::array::from_fn(|i| u64::from(xa[b][i]) * u64::from(ya[b][i]));
        assert_eq!(
            unstripe_split(mul_split(xs[b], ys[b])),
            want,
            "{name}: SPLIT disagrees with the oracle at block {b}"
        );
        assert_eq!(
            unstripe_native(mul_native(nx[b], ny[b])),
            want,
            "{name}: NATIVE disagrees with the oracle at block {b}"
        );
    }
    println!(
        "{name}: every pair of magnitudes in 0..{max} exact on both arms ({} pairs)",
        u64::from(max) * u64::from(max)
    );
    // Time over the first 1024 blocks (L2-resident).
    let n = xs.len().min(1024);
    // The slices are opaque to the optimizer once; the elements are read
    // as plain loads (a `black_box` per element would force a 128-byte
    // `Native` through memory and time the harness, not the product).
    let (xs, ys, nx, ny) = black_box((&xs[..n], &ys[..n], &nx[..n], &ny[..n]));
    let red = |acc: U32x16| acc.to_array().iter().fold(0u32, |a, &v| a ^ v);
    let mut split = || {
        let mut acc = U32x16::splat(0);
        for (x, y) in xs.iter().zip(ys) {
            acc = acc + sink(mul_split(*x, *y));
        }
        red(acc)
    };
    let mut native = || {
        let mut acc = U32x16::splat(0);
        for (x, y) in nx.iter().zip(ny) {
            acc = acc + sink(mul_native(*x, *y));
        }
        red(acc)
    };
    let mut decoded = || {
        let mut acc = U32x16::splat(0);
        for (x, y) in xs.iter().zip(ys) {
            acc = acc + sink(mul_native(decode(*x), decode(*y)));
        }
        red(acc)
    };
    let (l1, l2, l3) = (
        format!("{name} SPLIT crosswise"),
        format!("{name} NATIVE u16 (inputs already u16)"),
        format!("{name} DECODE split -> u16, then NATIVE"),
    );
    time_interleaved(n, &mut [(&l1, &mut split), (&l2, &mut native), (&l3, &mut decoded)]);
}

fn main() {
    // The runtime feature report exists only on x86; other targets skip it.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    println!(
        "# avx2={} avx512f={} avx512bw={} (runtime)",
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx512bw")
    );
    println!(
        "# bytes per 64 lanes incl. P: split Codec10 {} / Codec11 {}, native u16 {}",
        64 + 8 + 8,
        64 + 16 + 8,
        128 + 8
    );
    run::<1>("Codec10", 512);
    run::<2>("Codec11", 1024);
}
