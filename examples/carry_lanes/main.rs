//! What a carry plane beside a narrower lane buys and costs, for 16-bit floats
//! (`hpc::abakus::carry`) and for `i64` as f64 plus 10 bits (here only: it does
//! not pay, see `.claude/knowledge/carry-lanes-probe.md`).
//! `carry_lanes [weights.f32 ...]`, raw little-endian f32 files.
use ndarray::hpc::abakus::carry::{load, store};
use ndarray::hpc::quantized::{BF16, F16};
use ndarray::simd::{F32x16, F64x8, I64x8, LaneElement};
use std::hint::black_box;
use std::time::Instant;

/// 8 `i64` as `f + c`, with `f` the nearest f64.
#[derive(Clone, Copy, Debug)]
struct F64Carry {
    /// The nearest f64.
    f: F64x8,
    /// The rest, an integer in `-512..=512`; 0 for every value up to `2^53`.
    c: F64x8,
}

impl F64Carry {
    /// Split 8 integers.
    #[inline(always)]
    fn load(v: &[i64; 8]) -> Self {
        // 1024 h + l with 0 <= l < 1024: h has 54 bits, sign included.
        let h = F64x8::from_array(v.map(|v| (v >> 10) as f64));
        let l = F64x8::from_array(v.map(|v| (v & 1023) as f64));
        let (f, c) = two_sum(h * F64x8::splat(1024.0), l);
        Self { f, c }
    }

    /// The product of integers that are exact in f64 (up to `2^53`).
    #[inline(always)]
    fn product(a: F64x8, b: F64x8) -> Self {
        let f = a * b;
        Self {
            f,
            c: a.mul_add(b, F64x8::splat(0.0) - f),
        }
    }

    /// The integers, and whether all are inside `i64`.
    #[inline(always)]
    fn store(self) -> ([i64; 8], bool) {
        let end = F64x8::splat(9_223_372_036_854_775_808.0);
        let zero = F64x8::splat(0.0);
        // At f = 2^63 a negative rest is still inside, at -2^63 a positive one.
        let high =
            self.f.simd_gt(end).to_bitmask() | self.f.simd_eq(end).to_bitmask() & !self.c.simd_lt(zero).to_bitmask();
        let low = self.f.simd_lt(zero - end).to_bitmask()
            | self.f.simd_eq(zero - end).to_bitmask() & self.c.simd_lt(zero).to_bitmask();
        // f / 1024 has no fraction beyond 2^62, where c can be non-zero.
        let (h, c) = ((self.f * F64x8::splat(1.0 / 1024.0)).floor(), self.c);
        let l = (self.f - h * F64x8::splat(1024.0) + c).to_array();
        let h = h.to_array();
        let v = core::array::from_fn(|i| ((h[i] as i64) << 10).wrapping_add(l[i] as i64));
        (v, high | low == 0)
    }
}

/// `a + b` and its rounding error.
#[inline(always)]
fn two_sum(a: F64x8, b: F64x8) -> (F64x8, F64x8) {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (self.unit() * core::f64::consts::TAU).cos()
    }
}

/// ns per element, median of 41 runs, each of at least 0.2 ms.
fn time(n: usize, mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    f();
    let reps = (200_000 / t.elapsed().as_nanos().max(1) as usize).max(1);
    let mut all: Vec<f64> = (0..41)
        .map(|_| {
            let t = Instant::now();
            (0..reps).for_each(|_| f());
            t.elapsed().as_nanos() as f64 / (reps * n) as f64
        })
        .collect();
    all.sort_by(f64::total_cmp);
    all[20]
}

fn encode(x: &[f32]) -> (Vec<BF16>, Vec<F16>, Vec<u16>, Vec<u16>) {
    let (mut b, mut h, mut m, mut w) = (vec![], vec![], vec![], vec![]);
    for v in x.as_chunks::<16>().0 {
        let v = F32x16::from_array(*v);
        b.extend(BF16::store(v));
        h.extend(F16::store(v));
        let (e, wide) = store(v);
        m.extend(e);
        w.push(wide);
    }
    (b, h, m, w)
}

fn accuracy(name: &str, x: &[f32]) {
    let x: Vec<f32> = x.iter().copied().filter(|v| v.abs() < 1.0e30).collect();
    let x = &x[..x.len() / 16 * 16];
    let (b, h, m, w) = encode(x);
    let bf: Vec<f32> = b.iter().map(|v| v.to_f32()).collect();
    let hf: Vec<f32> = h.iter().map(|v| v.to_f32()).collect();
    let mf: Vec<f32> = m
        .as_chunks::<16>()
        .0
        .iter()
        .zip(&w)
        .flat_map(|(m, &w)| load(m, w).to_array())
        .collect();
    let set: u32 = w.iter().map(|w| w.count_ones()).sum();
    let words = w.chunks(4).filter(|w| w.iter().any(|&w| w != 0)).count();
    println!(
        "{name}: {} values, carry {:.4} % of values, {:.2} % of 64-bit words",
        x.len(),
        100.0 * f64::from(set) / x.len() as f64,
        100.0 * words as f64 / w.len().div_ceil(4) as f64
    );
    for (name, y) in [("BF16", &bf), ("F16", &hf), ("mixed", &mf)] {
        let rel = |(&x, &y): (&f32, &f32)| {
            if x == y {
                0.0
            } else {
                ((y as f64 - x as f64) / x as f64).abs()
            }
        };
        let max = x.iter().zip(y).map(rel).fold(0.0, f64::max);
        let rms = (x.iter().zip(y).map(rel).map(|e| e * e).sum::<f64>() / x.len() as f64).sqrt();
        println!("  {name:6} relative error: rms {rms:.2e}, max {max:.2e}");
    }
}

/// Error of dot products over 4096 values against f64, as a share of the sum
/// of the magnitudes: root mean square over all rows.
fn dot_error(name: &str, x: &[f32]) {
    const N: usize = 4096;
    let x: Vec<f32> = x.iter().copied().filter(|v| v.abs() < 1.0e30).collect();
    let mut r = Rng(3);
    let y: Vec<f64> = (0..N).map(|_| f64::from(r.normal() as f32)).collect();
    let (mut e, mut rows) = ([0.0; 3], 0.0);
    for x in x.as_chunks::<N>().0 {
        let (b, h, m, w) = encode(x);
        let mut d = [0.0; 3];
        let mut size = 0.0;
        for i in 0..N {
            let m = load(m[i / 16 * 16..][..16].try_into().unwrap(), w[i / 16]).to_array()[i % 16];
            for (d, v) in d.iter_mut().zip([b[i].to_f32(), h[i].to_f32(), m]) {
                *d += (f64::from(v) - f64::from(x[i])) * y[i];
            }
            size += (f64::from(x[i]) * y[i]).abs();
        }
        rows += 1.0;
        e.iter_mut()
            .zip(d)
            .for_each(|(e, d)| *e += (d / size).powi(2));
    }
    let [b, h, m] = e.map(|e: f64| (e / rows).sqrt());
    println!("{name}: dot error, BF16 {b:.2e}  F16 {h:.2e}  mixed {m:.2e}");
}

#[inline(always)]
fn dot(n: usize, y: &[f32], load: impl Fn(usize) -> F32x16) -> f32 {
    let mut acc = [F32x16::splat(0.0); 4];
    let y = y.as_chunks::<16>().0;
    for i in 0..n / 16 {
        acc[i % 4] = load(i).mul_add(F32x16::from_array(y[i]), acc[i % 4]);
    }
    (acc[0] + acc[1] + acc[2] + acc[3]).reduce_sum()
}

fn dots() {
    const N: usize = 4096;
    let mut r = Rng(9);
    let y: Vec<f32> = (0..N).map(|_| r.normal() as f32).collect();
    println!("dot of {N} values with f32, ns per value");
    for density in [0.0, 0.0003, 0.002, 0.05, 1.0] {
        let x: Vec<f32> = (0..N)
            .map(|_| (r.normal() * 0.05 + 0.3) as f32 * if r.unit() < density { 1.0e-6 } else { 1.0 })
            .collect();
        let (b, h, m, w) = encode(&x);
        let (b, h, m) = (b.as_chunks::<16>().0, h.as_chunks::<16>().0, m.as_chunks::<16>().0);
        let x = x.as_chunks::<16>().0;
        let tf = time(N, || {
            black_box(dot(N, &y, |i| F32x16::from_array(black_box(x)[i])));
        });
        let tb = time(N, || {
            black_box(dot(N, &y, |i| BF16::load(&black_box(b)[i])));
        });
        let th = time(N, || {
            black_box(dot(N, &y, |i| F16::load(&black_box(h)[i])));
        });
        let tm = time(N, || {
            black_box(dot(N, &y, |i| load(&black_box(m)[i], black_box(&w)[i])));
        });
        let set: u32 = w.iter().map(|w| w.count_ones()).sum();
        println!(
            "  carry {:7.3} %: f32 {tf:.4}  BF16 {tb:.4}  F16 {th:.4}  mixed {tm:.4}",
            100.0 * f64::from(set) / N as f64
        );
    }
}

fn integers() {
    const N: usize = 4096;
    let mut r = Rng(5);
    let v: Vec<i64> = (0..N).map(|_| r.next() as i64).collect();
    let truth: i128 = v.iter().map(|&v| i128::from(v)).sum();
    let v = v.as_chunks::<8>().0;
    for b in v {
        assert_eq!(F64Carry::load(b).store(), (*b, true));
    }
    let lanes: Vec<F64Carry> = v.iter().map(F64Carry::load).collect();

    // Exact sum of f64 + carry lanes.
    let carried = |lanes: &[F64Carry]| {
        let z = F64x8::splat(0.0);
        let (mut s, mut c) = (z, z);
        for l in lanes {
            let (t, e) = two_sum(s, l.f);
            s = t;
            c = c + e + l.c;
        }
        let (s, c) = (s.to_array(), c.to_array());
        (0..8).map(|i| s[i] as i128 + c[i] as i128).sum::<i128>()
    };
    // Exact sum of integer lanes: the wrapping sum, and the high halves apart.
    let halves = |v: &[[i64; 8]]| {
        let (mut lo, mut hi) = (I64x8::splat(0), I64x8::splat(0));
        for b in v {
            lo += I64x8::from_array(b.map(|v| v & 0xffff_ffff));
            hi += I64x8::from_array(b.map(|v| v >> 32));
        }
        (i128::from(hi.reduce_sum()) << 32) + i128::from(lo.reduce_sum())
    };
    assert_eq!((carried(&lanes), halves(v)), (truth, truth));

    let t = [
        (
            "i64 sum, wraps",
            time(N, || {
                let mut s = I64x8::splat(0);
                black_box(v).iter().for_each(|b| s += I64x8::from_array(*b));
                black_box(s.reduce_sum());
            }),
        ),
        (
            "i64 sum in two halves, exact",
            time(N, || {
                black_box(halves(black_box(v)));
            }),
        ),
        (
            "f64 + carry sum, lanes ready, exact",
            time(N, || {
                black_box(carried(black_box(&lanes)));
            }),
        ),
        (
            "i64 -> f64 + carry",
            time(N, || {
                for b in black_box(v) {
                    black_box(F64Carry::load(b));
                }
            }),
        ),
        (
            "f64 + carry -> i64",
            time(N, || {
                for l in black_box(&lanes) {
                    black_box(l.store());
                }
            }),
        ),
    ];
    println!("{N} i64 over the full range, ns per value");
    t.iter().for_each(|(n, t)| println!("  {n:37} {t:.4}"));

    // Products of 40-bit factors: a quarter of a bit from the end of i64 and beyond.
    let mut f = |_| (r.next() >> 32) as i64 - (1 << 31);
    let a: Vec<i64> = (0..N).map(&mut f).collect();
    let b: Vec<i64> = (0..N).map(&mut f).collect();
    let (a, b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
    let float = |v: &[[i64; 8]]| -> Vec<F64x8> {
        v.iter()
            .map(|b| F64x8::from_array(b.map(|v| v as f64)))
            .collect()
    };
    let (af, bf) = (float(a), float(b));
    let product = F64Carry::product;
    for i in 0..a.len() {
        let want = core::array::from_fn(|k| a[i][k] * b[i][k]);
        assert_eq!(product(af[i], bf[i]).store(), (want, true));
    }
    let t = [
        (
            "i64 checked_mul, scalar",
            time(N, || {
                let mut ok = true;
                for (a, b) in black_box(a).iter().zip(black_box(b)) {
                    let mut y = [0; 8];
                    for k in 0..8 {
                        let p = a[k].checked_mul(b[k]);
                        ok &= p.is_some();
                        y[k] = p.unwrap_or(0);
                    }
                    black_box(y);
                }
                black_box(ok);
            }),
        ),
        (
            "I64x8 product, wraps",
            time(N, || {
                for (a, b) in black_box(a).iter().zip(black_box(b)) {
                    black_box(I64x8::from_array(*a) * I64x8::from_array(*b));
                }
            }),
        ),
        (
            "f64 + carry product, lanes ready",
            time(N, || {
                for (&a, &b) in black_box(&af).iter().zip(black_box(&bf)) {
                    black_box(product(a, b));
                }
            }),
        ),
        (
            "f64 + carry product, i64 in and out",
            time(N, || {
                for (a, b) in black_box(a).iter().zip(black_box(b)) {
                    let f = |v: &[i64; 8]| F64x8::from_array(v.map(|v| v as f64));
                    black_box(product(f(a), f(b)).store());
                }
            }),
        ),
    ];
    for (a, b, inside) in [
        (1i64 << 40, 1i64 << 22, true),
        (1 << 40, 1 << 23, false),
        (-1 << 40, 1 << 23, true),
        (-1 << 50, (1 << 13) + 1, false),
    ] {
        let f = |v: i64| F64x8::splat(v as f64);
        assert_eq!(product(f(a), f(b)).store().1, inside, "{a} * {b}");
    }
    println!("{N} products of 32-bit values in i64, ns per value");
    t.iter().for_each(|(n, t)| println!("  {n:37} {t:.4}"));
}

fn main() {
    println!("avx512f={} avx2={}", cfg!(target_feature = "avx512f"), cfg!(target_feature = "avx2"));
    let mut r = Rng(1);
    let n = 1 << 20;
    let v: Vec<f32> = (0..n).map(|_| (r.normal() * 0.02) as f32).collect();
    accuracy("normal, sigma 0.02", &v);
    let v: Vec<f32> = (0..n).map(|_| (-20.0 * r.unit()).exp() as f32).collect();
    accuracy("probabilities, e^-20 to 1", &v);
    let v: Vec<f32> = (0..n)
        .map(|_| ((r.unit() - 0.5) * 40.0).exp2() as f32)
        .collect();
    accuracy("2^-20 to 2^20, log-uniform", &v);
    for file in std::env::args().skip(1) {
        let raw = std::fs::read(&file).expect("a weight file");
        let v: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let name = file.rsplit('/').next().unwrap();
        accuracy(name, &v);
        dot_error(name, &v);
    }
    let v: Vec<f32> = (0..n)
        .map(|_| (r.normal() * 100.0) as f32 * if r.unit() < 0.002 { 1000.0 } else { 1.0 })
        .collect();
    accuracy("activations, 0.2 % of them 1000 times larger", &v);
    dot_error("  the same", &v);
    dots();
    integers();
}
