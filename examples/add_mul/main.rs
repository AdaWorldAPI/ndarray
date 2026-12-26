//! D-CODEC9-ADD-MUL: element-wise exact multiply-accumulate over `P × M`
//! lanes, `acc[i] += a[i] · b[i]`, four ways, per 64-lane step.
//!
//! - A: signed `I32` accumulation (sign applied as `(x ^ m) - m`, wrapping;
//!   exact while every partial sum fits i32, 33 025 steps worst case).
//! - B: `abakus::pm::PmMac`: positive and negative unsigned `u32` stripes,
//!   polarity routed in the U8 domain (66 051 steps).
//! - C: `u32` magnitude × polarity: a running sign-magnitude accumulator
//!   (add when the signs agree, subtract and maybe flip when they differ).
//! - D: Abakus positional tallies: `mul_pm`'s byte planes summed into `u16`
//!   tallies per sign, flushed into `u32` every 257 steps.
//! - E: decode to `i64` per lane, scalar.
//! - A4, B4: A and B over four interleaved chains (step i feeds chain i % 4),
//!   combined at the end: throughput instead of one chain's latency.
//!
//! Every arm must equal an independent scalar oracle before its time is
//! printed. Lab probe: nothing here is library API except arm B.
//!
//!   cargo run --release --example add_mul --features std
#![allow(clippy::needless_range_loop)]
// `+=` is not implemented for U16x32 / U32x16 on every backend; `a = a + b` is.
#![allow(clippy::assign_op_pattern)]

use std::hint::black_box;
use std::time::Instant;

use ndarray::hpc::abakus::pm::{mul_pm, touched, Pm, PmMac};
use ndarray::simd::{ReinterpretBits, U16x32, U32x16, U8x64};

const LE: bool = cfg!(target_endian = "little");
const STRIPE_BYTE: [usize; 4] = if LE { [0, 2, 1, 3] } else { [3, 1, 2, 0] };

fn stripes(a: U8x64, b: U8x64) -> [U32x16; 4] {
    let (a, b) = (a.reinterpret_as_u16x32(ReinterpretBits), b.reinterpret_as_u16x32(ReinterpretBits));
    let even = a.shl(8).shr(8).mullo(b.shl(8).shr(8));
    let odd = a.shr(8).mullo(b.shr(8));
    let (e, o) = (even.reinterpret_as_u32x16(ReinterpretBits), odd.reinterpret_as_u32x16(ReinterpretBits));
    let s = U32x16::splat(16);
    [(e << s) >> s, e >> s, (o << s) >> s, o >> s]
}

/// The same striping for one u8 operand alone (a sign-byte plane).
fn stripes1(x: U8x64) -> [U32x16; 4] {
    stripes(x, U8x64::splat(1))
}

// ── A: signed I32 ────────────────────────────────────────────────────────
fn arm_a(a: &[Pm], b: &[Pm]) -> ([i64; 64], u64) {
    let z = U32x16::splat(0);
    let mut acc = [z; 4];
    let mut t = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        let both = touched(x) & touched(y);
        let neg = both & (x.pos ^ y.pos);
        let p = stripes(x.mag, y.mag);
        // 0 or 1 per stripe lane, then 0 or all ones
        let sign = stripes1(U8x64::mask_blend(neg, U8x64::splat(0), U8x64::splat(1)));
        for k in 0..4 {
            let m = z - sign[k];
            acc[k] = acc[k] + ((p[k] ^ m) - m);
        }
        t |= both;
    }
    let mut v = [0i64; 64];
    for k in 0..4 {
        let s = acc[k].reinterpret_as_i32x16(ReinterpretBits).to_array();
        for j in 0..16 {
            v[4 * j + STRIPE_BYTE[k]] = i64::from(s[j]);
        }
    }
    (v, t)
}

// ── B: the library ───────────────────────────────────────────────────────
fn arm_b(a: &[Pm], b: &[Pm]) -> ([i64; 64], u64) {
    let s = PmMac::new(1.0).fold(a, b).finish();
    let mut v = [0i64; 64];
    for i in 0..64 {
        v[i] = s.lane(i).unwrap_or(0);
    }
    (v, s.touched())
}

// ── A4 / B4: four independent chains, interleaved ───────────────────────
// Step i feeds chain i % 4, so consecutive steps carry no dependency; the
// chains are combined once at the end. Same result as A and B, but the
// timing measures throughput rather than one chain's latency.
fn arm_a4(a: &[Pm], b: &[Pm]) -> ([i64; 64], u64) {
    let z = U32x16::splat(0);
    let mut acc = [[z; 4]; 4];
    let mut t = 0u64;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let both = touched(x) & touched(y);
        let neg = both & (x.pos ^ y.pos);
        let p = stripes(x.mag, y.mag);
        let sign = stripes1(U8x64::mask_blend(neg, U8x64::splat(0), U8x64::splat(1)));
        let c = &mut acc[i % 4];
        for k in 0..4 {
            let m = z - sign[k];
            c[k] = c[k] + ((p[k] ^ m) - m);
        }
        t |= both;
    }
    let mut v = [0i64; 64];
    for k in 0..4 {
        let s = (acc[0][k] + acc[1][k] + acc[2][k] + acc[3][k])
            .reinterpret_as_i32x16(ReinterpretBits)
            .to_array();
        for j in 0..16 {
            v[4 * j + STRIPE_BYTE[k]] = i64::from(s[j]);
        }
    }
    (v, t)
}

fn arm_b4(a: &[Pm], b: &[Pm]) -> ([i64; 64], u64) {
    let mut acc = [PmMac::new(1.0); 4];
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        acc[i % 4] = acc[i % 4].add_mul(x, y);
    }
    let s = acc[0].merge(acc[1]).merge(acc[2]).merge(acc[3]).finish();
    let mut v = [0i64; 64];
    for i in 0..64 {
        v[i] = s.lane(i).unwrap_or(0);
    }
    (v, s.touched())
}

// ── C: u32 magnitude × polarity, running ────────────────────────────────
fn arm_c(a: &[Pm], b: &[Pm]) -> ([i64; 64], u64) {
    let z = U32x16::splat(0);
    let one = U32x16::splat(1);
    let mut mag = [z; 4];
    let mut neg = [z; 4]; // 0 or all ones: the accumulator's sign
    let mut t = 0u64;
    let sh = U32x16::splat(31);
    for (&x, &y) in a.iter().zip(b) {
        let both = touched(x) & touched(y);
        let pn = stripes1(U8x64::mask_blend(both & (x.pos ^ y.pos), U8x64::splat(0), U8x64::splat(1)));
        let p = stripes(x.mag, y.mag);
        for k in 0..4 {
            let pneg = z - pn[k];
            let same = !(pneg ^ neg[k]);
            let d = mag[k] - p[k]; // borrow sets bit 31 while both < 2^31
            let p_bigger = z - (d >> sh);
            let opp_mag = (d & !p_bigger) | ((p[k] - mag[k]) & p_bigger);
            let opp_neg = (neg[k] & !p_bigger) | (pneg & p_bigger);
            mag[k] = ((mag[k] + p[k]) & same) | (opp_mag & !same);
            neg[k] = (neg[k] & same) | (opp_neg & !same);
            let _ = one;
        }
        t |= both;
    }
    let mut v = [0i64; 64];
    for k in 0..4 {
        let (m, n) = (mag[k].to_array(), neg[k].to_array());
        for j in 0..16 {
            let m = i64::from(m[j]);
            v[4 * j + STRIPE_BYTE[k]] = if n[j] != 0 { -m } else { m };
        }
    }
    (v, t)
}

// ── D: Abakus positional byte-plane tallies ─────────────────────────────
fn arm_d(a: &[Pm], b: &[Pm]) -> ([i64; 64], u64) {
    let z16 = U16x32::splat(0);
    let mut wide = [0i64; 64];
    // [sign][plane lo/hi][even/odd]
    let mut tal = [[[z16; 2]; 2]; 2];
    let mut steps = 0;
    let mut t = 0u64;
    let flush = |tal: &mut [[[U16x32; 2]; 2]; 2], wide: &mut [i64; 64]| {
        for (sgn, w) in [(0usize, 1i64), (1, -1)] {
            for (plane, f) in [(0usize, 1i64), (1, 256)] {
                for par in 0..2 {
                    let arr = tal[sgn][plane][par].to_array();
                    for m in 0..32 {
                        // u16 lane m of the even/odd view holds byte 2m+par (LE)
                        let byte = if LE { 2 * m + par } else { 2 * m + 1 - par };
                        wide[byte] += w * f * i64::from(arr[m]);
                    }
                    tal[sgn][plane][par] = U16x32::splat(0);
                }
            }
        }
    };
    for (&x, &y) in a.iter().zip(b) {
        let (lo, hi, pos) = mul_pm(x, y).into_byte_planes();
        let both = touched(x) & touched(y);
        for (sgn, mask) in [(0usize, both & pos), (1, both & !pos)] {
            for (plane, v) in [(0usize, lo), (1, hi)] {
                let r = U8x64::mask_blend(mask, U8x64::splat(0), v).reinterpret_as_u16x32(ReinterpretBits);
                tal[sgn][plane][0] = tal[sgn][plane][0] + r.shl(8).shr(8);
                tal[sgn][plane][1] = tal[sgn][plane][1] + r.shr(8);
            }
        }
        t |= both;
        steps += 1;
        if steps == 257 {
            flush(&mut tal, &mut wide);
            steps = 0;
        }
    }
    flush(&mut tal, &mut wide);
    (wide, t)
}

// ── E: decode, scalar ───────────────────────────────────────────────────
fn decode(m: u8, p: bool) -> Option<i64> {
    match (p, m) {
        (false, 0) => None,
        (false, m) => Some(-i64::from(m)),
        (true, m) => Some(i64::from(m)),
    }
}

fn arm_e(a: &[Pm], b: &[Pm]) -> ([i64; 64], u64) {
    let mut v = [0i64; 64];
    let mut t = 0u64;
    for (&x, &y) in a.iter().zip(b) {
        let (xm, ym) = (x.mag.to_array(), y.mag.to_array());
        for i in 0..64 {
            if let (Some(p), Some(q)) = (decode(xm[i], x.pos >> i & 1 == 1), decode(ym[i], y.pos >> i & 1 == 1)) {
                v[i] += p * q;
                t |= 1 << i;
            }
        }
    }
    (v, t)
}

fn blocks(n: usize, seed: u64, untouched_pct: u64) -> Vec<Pm> {
    let mut s = seed;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    (0..n)
        .map(|_| {
            let mut mag = [0u8; 64];
            let mut pos = 0u64;
            for i in 0..64 {
                let r = next();
                if r % 100 >= untouched_pct {
                    mag[i] = (r >> 8) as u8;
                    pos |= ((r >> 20) & 1) << i;
                    if mag[i] == 0 {
                        pos |= 1 << i; // a touched zero is +0
                    }
                }
            }
            Pm {
                mag: U8x64::from_array(mag),
                pos,
            }
        })
        .collect()
}

type Arm = fn(&[Pm], &[Pm]) -> ([i64; 64], u64);

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("release build only");
        return;
    }
    // The backend is chosen by `ndarray::simd`'s compile-time dispatch; report
    // what it selected, never probe the CPU here.
    println!(
        "# simd dispatch: {} f32 lanes, {} u64 lanes",
        ndarray::simd::PREFERRED_F32_LANES,
        ndarray::simd::PREFERRED_U64_LANES
    );
    // 4096 steps: below A's 33 025-step i32 bound, so every arm is exact.
    let n = 4096;
    for untouched in [0u64, 50] {
        let (a, b) = (blocks(n, 0x1234_5678, untouched), blocks(n, 0x8765_4321, untouched));
        let want = arm_e(&a, &b);
        let arms: [(&str, Arm); 7] = [
            ("A signed i32", arm_a),
            ("A4 signed i32, 4 independent chains", arm_a4),
            ("B PmMac (pos/neg u32)", arm_b),
            ("B4 PmMac, 4 independent chains + merge", arm_b4),
            ("C u32 magnitude x polarity", arm_c),
            ("D positional byte-plane tallies", arm_d),
            ("E decode, scalar i64", arm_e),
        ];
        println!("## {untouched}% never touched, {n} steps of 64 lanes, uniform magnitudes 0..255");
        for (name, f) in arms {
            assert_eq!(f(&a, &b), want, "{name} is not exact");
            let mut best = f64::MAX;
            for _ in 0..30 {
                let t = Instant::now();
                black_box(f(black_box(&a), black_box(&b)));
                best = best.min(t.elapsed().as_nanos() as f64 / n as f64);
            }
            println!("{name}: {best:.2} ns per step (best of 30), exact");
        }
    }
    // 256-lane dot products: each row is 4 blocks (256 lanes), folded by an
    // arm and summed over its 64 lanes, so a row costs 4 steps plus the arm's
    // fixed finish. The long chain above hides that fixed cost; here it shows.
    let rows = n / 4;
    let (a, b) = (blocks(n, 0x1234_5678, 0), blocks(n, 0x8765_4321, 0));
    let (ra, rb) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    let dot = |f: Arm, x: &[Pm], y: &[Pm]| -> Option<i64> {
        let (v, t) = f(x, y);
        (t != 0).then(|| v.iter().sum())
    };
    let dot_b = |x: &[Pm], y: &[Pm]| PmMac::new(1.0).fold(x, y).finish().total();
    let want: Vec<Option<i64>> = ra.iter().zip(rb).map(|(x, y)| dot(arm_e, x, y)).collect();
    let got_b: Vec<Option<i64>> = ra.iter().zip(rb).map(|(x, y)| dot_b(x, y)).collect();
    assert_eq!(got_b, want, "B PmMacSum::total is not exact on 256-lane dots");
    println!("## 256-lane dot products: {rows} rows of 4 blocks, uniform magnitudes 0..255");
    let arms: [(&str, Arm); 5] = [
        ("A signed i32", arm_a),
        ("B PmMac (pos/neg u32)", arm_b),
        ("C u32 magnitude x polarity", arm_c),
        ("D positional byte-plane tallies", arm_d),
        ("E decode, scalar i64", arm_e),
    ];
    for (name, f) in arms {
        let got: Vec<Option<i64>> = ra.iter().zip(rb).map(|(x, y)| dot(f, x, y)).collect();
        assert_eq!(got, want, "{name} is not exact on 256-lane dots");
        let mut best = f64::MAX;
        for _ in 0..30 {
            let t = Instant::now();
            for (x, y) in black_box(ra).iter().zip(black_box(rb)) {
                black_box(dot(f, x, y));
            }
            best = best.min(t.elapsed().as_nanos() as f64 / rows as f64);
        }
        println!("{name}: {best:.2} ns per 256-lane dot (best of 30), exact");
    }
    let mut best = f64::MAX;
    for _ in 0..30 {
        let t = Instant::now();
        for (x, y) in black_box(ra).iter().zip(black_box(rb)) {
            black_box(dot_b(x, y));
        }
        best = best.min(t.elapsed().as_nanos() as f64 / rows as f64);
    }
    println!("B PmMacSum::total (library dot): {best:.2} ns per 256-lane dot (best of 30), exact");
}
