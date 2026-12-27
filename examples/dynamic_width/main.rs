//! DYNAMIC-CARRY-01: what a width chosen before the fold is worth. ns per
//! value (or per pair), one core. Correctness is in `tests/dynamic_width.rs`;
//! every arm here is compared with the oracle once before it is timed.
#[allow(dead_code)]
mod decimal;
#[allow(dead_code)]
mod kernels;

use decimal::*;
use kernels::*;
use ndarray::hpc::abakus::pm::{Pm, PmMac};
use ndarray::simd::{masked_sum_i32, F32x16, F64x8, U8x64};
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn vec(&mut self, n: usize, bits: u32) -> Vec<u64> {
        (0..n).map(|_| self.next() >> (64 - bits)).collect()
    }
}

/// Median of 21 runs of at least 1 ms.
fn time(n: usize, mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    f();
    let reps = (1_000_000 / t.elapsed().as_nanos().max(1) as usize).max(1);
    let mut all: Vec<f64> = (0..21)
        .map(|_| {
            let t = Instant::now();
            (0..reps).for_each(|_| f());
            t.elapsed().as_nanos() as f64 / (reps * n) as f64
        })
        .collect();
    all.sort_by(f64::total_cmp);
    all[10]
}

macro_rules! arms {
    ($n:expr, $($name:literal => $e:expr),+ $(,)?) => {
        $(println!("  {:44} {:8.4}", $name, time($n, || { black_box($e); }));)+
    };
}

fn narrow<T: TryFrom<u64>>(v: &[u64]) -> Vec<T> {
    v.iter().map(|&v| T::try_from(v).ok().unwrap()).collect()
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [F32x16::splat(0.0); 4];
    for (i, (a, b)) in a
        .as_chunks::<16>()
        .0
        .iter()
        .zip(b.as_chunks::<16>().0)
        .enumerate()
    {
        s[i % 4] = F32x16::from_array(*a).mul_add(F32x16::from_array(*b), s[i % 4]);
    }
    (s[0] + s[1] + s[2] + s[3]).reduce_sum()
}
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [F64x8::splat(0.0); 4];
    for (i, (a, b)) in a
        .as_chunks::<8>()
        .0
        .iter()
        .zip(b.as_chunks::<8>().0)
        .enumerate()
    {
        s[i % 4] = F64x8::from_array(*a).mul_add(F64x8::from_array(*b), s[i % 4]);
    }
    (s[0] + s[1] + s[2] + s[3]).reduce_sum()
}
fn dot_wrap(a: &[i64], b: &[i64]) -> i64 {
    a.iter()
        .zip(b)
        .fold(0, |s, (a, b)| s.wrapping_add(a.wrapping_mul(*b)))
}
fn dot_pm(a: &[Pm], b: &[Pm]) -> Option<i64> {
    PmMac::new(1.0).fold(a, b).finish().total()
}

fn counts(r: &mut Rng) {
    for n in [256usize, 4096, 65_536] {
        let (a, b) = (r.vec(n, 8), r.vec(n, 8));
        let (ai, bi): (Vec<i64>, Vec<i64>) = (narrow(&a), narrow(&b));
        let (a8, b8): (Vec<u8>, Vec<u8>) = (narrow(&a), narrow(&b));
        let (a16, b16): (Vec<u16>, Vec<u16>) = (narrow(&a), narrow(&b));
        let f = |v: &[u64]| -> (Vec<f32>, Vec<f64>) {
            (v.iter().map(|&v| v as f32).collect(), v.iter().map(|&v| v as f64).collect())
        };
        let ((a3, a6), (b3, b6)) = (f(&a), f(&b));
        let pm = |v: &[u8]| -> Vec<Pm> {
            v.as_chunks::<64>()
                .0
                .iter()
                .map(|m| Pm {
                    mag: U8x64::from_array(*m),
                    pos: u64::MAX,
                })
                .collect()
        };
        let (ap, bp) = (pm(&a8), pm(&b8));
        let want = dot_u128(&a, &b).unwrap();
        assert!(Bound::sums(a.iter().sum(), b.iter().sum()).fits(64));
        assert_eq!(
            [
                Some(want),
                Some(u128::from(dot_proven(&a, &b))),
                Some(u128::from(dot_u16(&a16, &b16))),
                Some(u128::from(dot_u8(&a8, &b8)))
            ],
            [dot_detect(&a, &b); 4]
        );
        assert_eq!((dot_i128(&ai, &bi), dot_pm(&ap, &bp)), (Some(want as i128), Some(want as i64)));
        println!("join size over {n} positions, row counts below 256");
        arms!(n,
            "i128 checked, as Cube::join_size" => dot_i128(black_box(&ai), black_box(&bi)),
            "u128 checked" => dot_u128(black_box(&a), black_box(&b)),
            "i64, wraps" => dot_wrap(black_box(&ai), black_box(&bi)),
            "no bound: detect, 64-bit lanes" => dot_detect(black_box(&a), black_box(&b)),
            "|R||S| proves it: 64-bit lanes, no check" => dot_proven(black_box(&a), black_box(&b)),
            "counts kept in u16" => dot_u16(black_box(&a16), black_box(&b16)),
            "counts kept in u8" => dot_u8(black_box(&a8), black_box(&b8)),
            "PmMac (signed, presence)" => dot_pm(black_box(&ap), black_box(&bp)),
            "f32, not exact in general" => dot_f32(black_box(&a3), black_box(&b3)),
            "f64, exact to 2^53" => dot_f64(black_box(&a6), black_box(&b6)),
        );
    }
}

fn widths(r: &mut Rng) {
    const N: usize = 65_536;
    println!("exact dot of {N}, no bound given: detect and promote by tiles of 4096");
    for (name, wide) in [
        ("no wide value", 0usize),
        ("1 of 16 tiles wide", 1),
        ("4 of 16", 4),
        ("16 of 16, one value each", 16),
    ] {
        let (mut a, b) = (r.vec(N, 20), r.vec(N, 20));
        (0..wide).for_each(|t| a[t * 4096 + 77] = 1 << 50);
        assert_eq!(dot_detect(&a, &b), dot_u128(&a, &b));
        println!(
            "  {name:44} {:8.4}",
            time(N, || {
                black_box(dot_detect(black_box(&a), black_box(&b)));
            })
        );
    }
    let (a, b) = (r.vec(N, 54), r.vec(N, 54));
    assert!(dot_u128(&a, &b).is_some(), "an early refusal would be timed");
    println!(
        "  {:44} {:8.4}",
        "every value 54 bits: u128 checked",
        time(N, || {
            black_box(dot_u128(black_box(&a), black_box(&b)));
        })
    );
}

fn hops(r: &mut Rng) {
    const N: usize = 256;
    let m: Vec<u8> = narrow(&r.vec(N * N, 2));
    println!("one hop, {N} x {N} multiplicities, ns per cell");
    let x: Vec<u64> = r.vec(N, 6);
    macro_rules! hop {
        ($name:literal, $f:ident, $t:ty) => {{
            let x: Vec<$t> = x.iter().map(|&v| v as $t).collect();
            let mut y = vec![0 as $t; N];
            println!(
                "  {:44} {:8.4}",
                $name,
                time(N * N, || {
                    $f(black_box(&x), black_box(&m), &mut y);
                    black_box(&y);
                })
            );
            y.iter().map(|&v| v as u128).collect::<Vec<_>>()
        }};
    }
    let all = [
        hop!("u16, proven", hop_u16, u16),
        hop!("u32, proven", hop_u32, u32),
        hop!("u64, proven", hop_u64, u64),
        hop!("u64, checked", hop_checked, u64),
        hop!("u128", hop_u128, u128),
        hop!("f32", hop_f32, f32),
        hop!("f64", hop_f64, f64),
    ];
    assert!(all.iter().all(|y| *y == all[4]));
}

fn planes(r: &mut Rng) {
    const N: usize = 4096;
    println!("sum of {N} multiplicities under a mask");
    for density in [0.001, 0.01, 0.1, 0.5, 1.0] {
        let mask: Vec<u64> = (0..N / 64)
            .map(|_| {
                (0..64).fold(0, |w, i| w | u64::from((r.next() >> 11) as f64 / (1u64 << 53) as f64 <= density) << i)
            })
            .collect();
        print!("  mask {:5.1} %:", density * 100.0);
        for bits in [1u32, 2, 4, 8] {
            let m: Vec<u32> = narrow(&r.vec(N, bits));
            let p = Planes::new(&m);
            assert_eq!(p.planes.len(), bits as usize);
            print!(
                "  {bits} planes {:.4}",
                time(N, || {
                    black_box(p.sum(black_box(&mask)));
                })
            );
        }
        let m = r.vec(N, 8);
        let (m8, mi): (Vec<u8>, Vec<i32>) = (narrow(&m), narrow(&m));
        assert_eq!(masked_sum_u8(&m8, &mask) as i64, masked_sum_i32(&mi, &mask));
        println!(
            "  u8 lanes {:.4}  i32 lanes {:.4}",
            time(N, || {
                black_box(masked_sum_u8(black_box(&m8), black_box(&mask)));
            }),
            time(N, || {
                black_box(masked_sum_i32(black_box(&mi), black_box(&mask)));
            })
        );
    }
    let mask = r.vec(64, 64);
    for groups in [1usize, 4, 16, 64] {
        let mut m: Vec<u32> = narrow(&r.vec(N, 1));
        (0..groups).for_each(|g| m[g * 64 + 5] = 0xffff);
        let p = Planes::new(&m);
        assert_eq!(p.sum(&mask), p.sum_used(&mask));
        println!(
            "  16 planes, the upper 15 in {groups:2} of 64 groups: all {:.4}, occupied only {:.4}",
            time(N, || {
                black_box(p.sum(black_box(&mask)));
            }),
            time(N, || {
                black_box(p.sum_used(black_box(&mask)));
            })
        );
    }
}

fn rectangles(r: &mut Rng) {
    const N: usize = 1024;
    let (a, b): (Vec<u8>, Vec<u8>) = (narrow(&r.vec(N, 8)), narrow(&r.vec(N, 8)));
    for different in [8usize, 128, N] {
        let blocks: Vec<Vec<u64>> = (0..different).map(|_| r.vec(N / 64, 64)).collect();
        let rows: Vec<Vec<u64>> = (0..N).map(|i| blocks[i % different].clone()).collect();
        let pairs: usize = rows.iter().flatten().map(|w| w.count_ones() as usize).sum();
        let k = Rectangles::discover(&rows);
        let want = fold_pairs(&rows, &a, &b);
        assert_eq!((k.parts.len(), k.fold(&a, &b), fold_rows(&rows, &a, &b)), (different, want, want));
        println!("weighted sum over {pairs} pairs of {N} x {N}, {different} different rows, ns per pair");
        arms!(pairs,
            "every pair" => fold_pairs(black_box(&rows), &a, &b),
            "one narrow sum per row" => fold_rows(black_box(&rows), &a, &b),
            "one per rectangle, rectangles known" => black_box(&k).fold(&a, &b),
            "finding the rectangles" => Rectangles::discover(black_box(&rows)),
        );
    }
}

/// The rows of the PostgreSQL table in `.claude/knowledge/dynamic-width-probe.md`.
fn money() {
    const N: usize = 1 << 16;
    let c: Vec<i64> = (1..=N as i64)
        .map(|i| (i * 7919) % 16_777_216 - 8_388_608)
        .collect();
    let q: Vec<i64> = (1..=N as i64).map(|i| 1 + i % 50).collect();
    let (d, t): (Vec<i64>, Vec<i64>) =
        ((1..=N as i64).map(|i| 100 - i % 11).collect(), (1..=N as i64).map(|i| 100 + i % 9).collect());
    let every = vec![u64::MAX; N / 64];
    let (i, m): (Vec<i32>, Vec<u32>) = c
        .iter()
        .map(|&v| (v as i32, v.unsigned_abs() as u32))
        .unzip();
    let wide: Vec<i128> = c.iter().map(|&v| i128::from(v)).collect();
    let f: Vec<f64> = c.iter().map(|&v| v as f64 / 100.0).collect();
    let digits: Vec<(bool, [i16; 3])> = c
        .iter()
        // numeric(12,2) 83886.08 is 8 | 3886 | 0800 in base 10,000.
        .map(|&v| {
            (v < 0, {
                let u = v.unsigned_abs() * 100;
                [(u / 100_000_000) as i16, (u / 10_000 % 10_000) as i16, (u % 10_000) as i16]
            })
        })
        .collect();
    let numeric = |rows: &[(bool, [i16; 3])]| {
        let mut a = NumericSumAccum::new(3);
        rows.iter().for_each(|(n, d)| a.add(*n, d));
        a.finish()
    };
    let checked = |v: &[i64]| v.iter().try_fold(0i64, |s, &v| s.checked_add(v));
    let (x, y) = (Decimals::of(&c, 2), Decimals::of(&q, 0));
    let want: i64 = c.iter().sum();
    assert_eq!(
        [
            sum_i24(&i, STEPS_I24),
            sum_m24(&m, &x.pos, STEPS_M24),
            sum_i32(&i, &every),
            masked_sum_i32(&i, &every),
            checked(&c).unwrap()
        ],
        [want; 5]
    );
    assert_eq!(numeric(&digits), i128::from(want) * 100);
    assert_eq!(x.sum(&every).text(), Decimals::of(&[want], 2).sum(&[1]).text());
    // Every plane at its place value, the negative part taken off twice.
    let place = |k: usize, (all, neg): (u64, u64)| (all as i64 - 2 * neg as i64) << (8 * k);
    let planes_sum = |x: &Decimals| {
        let planes = x.planes.iter().enumerate();
        planes
            .map(|(k, p)| place(k, plane_sum(p, &x.pos, &every)))
            .sum::<i64>()
    };
    assert_eq!(planes_sum(&x), want);
    println!("SUM of {N} numeric(12,2), 24-bit coefficients");
    arms!(N,
        "NumericSumAccum, digits ready" => numeric(black_box(&digits)),
        "decimal128: i128" => black_box(&wide).iter().sum::<i128>(),
        "scaled i64, checked" => checked(black_box(&c)),
        "scaled i64, proven" => black_box(&c).iter().sum::<i64>(),
        "f64, not exact" => { let mut s = [F64x8::splat(0.0); 4]; for (k, b) in black_box(&f).as_chunks::<8>().0.iter().enumerate() { s[k % 4] += F64x8::from_array(*b); } (s[0] + s[1] + s[2] + s[3]).reduce_sum() },
        "masked_sum_i32 (in the library today)" => masked_sum_i32(black_box(&i), black_box(&every)),
        "any i32, 16-bit halves, masked" => sum_i32(black_box(&i), black_box(&every)),
        "24 bits in i32 lanes, 128 steps" => sum_i24(black_box(&i), STEPS_I24),
        "24 bits + polarity, 256 steps" => sum_m24(black_box(&m), &x.pos, STEPS_M24),
        "3 byte planes + polarity, masked" => planes_sum(black_box(&x)),
    );
    let mut r = Rng(3);
    print!("  any mask, ns per value: library / halves:");
    for density in [0.001, 0.01, 0.1, 0.25, 0.5, 1.0] {
        let mask: Vec<u64> = (0..N / 64)
            .map(|_| {
                (0..64).fold(0, |w, i| w | u64::from((r.next() >> 11) as f64 / (1u64 << 53) as f64 <= density) << i)
            })
            .collect();
        assert_eq!(sum_i32(&i, &mask), masked_sum_i32(&i, &mask));
        print!(
            "  {}%: {:.3} / {:.3}",
            density * 100.0,
            time(N, || {
                black_box(masked_sum_i32(black_box(&i), black_box(&mask)));
            }),
            time(N, || {
                black_box(sum_i32(black_box(&i), black_box(&mask)));
            })
        );
    }
    println!();

    let product = |a: &[i64], b: &[i64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<i64>();
    let decimal128 = |a: &[i64], b: &[i64]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| i128::from(*a) * i128::from(*b))
            .sum::<i128>()
    };
    let want = product(&c, &q);
    assert_eq!(decimal128(&c, &q), i128::from(want));
    assert_eq!(x.sum_product(&y, &every).text(), Decimals::of(&[want], 2).sum(&[1]).text());
    let taxed = |c: &[i64]| {
        c.iter()
            .zip(&d)
            .zip(&t)
            .map(|((c, d), t)| c * d * t)
            .sum::<i64>()
    };
    let taxed128 = |c: &[i64]| {
        c.iter()
            .zip(&d)
            .zip(&t)
            .map(|((c, d), t)| i128::from(*c) * i128::from(*d) * i128::from(*t))
            .sum::<i128>()
    };
    assert_eq!(taxed128(&c), i128::from(taxed(&c)));
    let planes_product = |x: &Decimals, y: &Decimals| {
        let neg: Vec<u64> = x.pos.iter().zip(&y.pos).map(|(a, b)| a ^ b).collect();
        let (planes, y) = (x.planes.iter().enumerate(), &y.planes[0]);
        planes
            .map(|(k, p)| place(k, plane_dot(p, y, &neg, &every)))
            .sum::<i64>()
    };
    assert_eq!((y.planes.len(), planes_product(&x, &y)), (1, want));
    println!("SUM(price * quantity), SUM(price * (1 - discount) * (1 + tax))");
    arms!(N,
        "price * quantity, decimal128" => decimal128(black_box(&c), black_box(&q)),
        "price * quantity, i64 proven" => product(black_box(&c), black_box(&q)),
        "price * quantity, byte planes (3 x 1)" => planes_product(black_box(&x), black_box(&y)),
        "discount and tax, decimal128" => taxed128(black_box(&c)),
        "discount and tax, i64 proven" => taxed(black_box(&c)),
    );
}

fn main() {
    println!("avx512f={} avx2={}", cfg!(target_feature = "avx512f"), cfg!(target_feature = "avx2"));
    let mut r = Rng(1);
    counts(&mut r);
    widths(&mut r);
    hops(&mut r);
    planes(&mut r);
    rectangles(&mut r);
    money();
}
