#![cfg(feature = "std")]
//! DYNAMIC-CARRY-01: the folds of `examples/dynamic_width/kernels.rs` against a
//! `u128` oracle that visits every contribution, and the mistakes that oracle
//! has to catch: each `assert_ne!` is a disabled mechanism.

#[path = "../examples/dynamic_width/kernels.rs"]
#[allow(dead_code)]
mod kernels;

use kernels::*;
use ndarray::hpc::abakus::pm::{Pm, PmMac, PmMacWide};
use ndarray::simd::U8x64;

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

fn dot(a: &[u64], b: &[u64]) -> u128 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| u128::from(a) * u128::from(b))
        .sum()
}
fn narrow<T: TryFrom<u64>>(v: &[u64]) -> Vec<T> {
    v.iter().map(|&v| T::try_from(v).ok().unwrap()).collect()
}
fn set(mask: &mut [u64], i: usize) {
    mask[i / 64] |= 1 << (i % 64);
}

/// Every width, at lengths around the register and tile sizes.
#[test]
fn every_width_is_exact() {
    let mut r = Rng(1);
    for n in [0, 1, 7, 8, 31, 32, 33, 63, 64, 65, 200, 4095, 4096, 4097, 9000] {
        let (a, b) = (r.vec(n, 8), r.vec(n, 8));
        assert_eq!(u128::from(dot_u8(&narrow(&a), &narrow(&b))), dot(&a, &b));
        let (a, b) = (r.vec(n, 16), r.vec(n, 16));
        assert_eq!(u128::from(dot_u16(&narrow(&a), &narrow(&b))), dot(&a, &b));
        for bits in [8, 24, 26, 27, 32, 40, 58] {
            let (a, b) = (r.vec(n, bits), r.vec(n, bits));
            let want = dot(&a, &b);
            assert_eq!((dot_detect(&a, &b), dot_u128(&a, &b)), (Some(want), Some(want)), "{n} of {bits} bits");
            let bound = Bound::products(n as u64, (1 << bits) - 1, (1 << bits) - 1);
            assert!(bound.0.is_none_or(|b| want <= b));
            if bits <= 32 && bound.fits(64) {
                assert_eq!(u128::from(dot_proven(&a, &b)), want, "{n} of {bits} bits");
            }
        }
    }
}

/// The widening interval is as long as it can be: one block more wraps.
#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn deferred_widening_ends_where_the_bound_says() {
    let n = STEPS_U8 + 1;
    let full = vec![255u8; 64 * n];
    let want = 65_025 * 64 * n as u64;
    assert_eq!(dot_u8_every(&full, &full, STEPS_U8), want);
    assert_ne!(dot_u8_every(&full, &full, n), want, "an omitted widening");
    let n = STEPS_U16 / 2 + 1;
    // Low halves of 65 535, the largest a half can be.
    let (full, one) = (vec![u16::MAX; 32 * n], vec![1u16; 32 * n]);
    let want = 65_535 * 32 * n as u64;
    assert_eq!(dot_u16(&full, &one), want);
    assert_ne!(dot_u16_every(&full, &one, 2 * n + 2), want, "an omitted widening");
}

/// A. `[1, 1, 3]` and `{1, 3}`; D. one address, more repeats than `u32` holds.
#[test]
fn multiplicity_is_not_support() {
    let value = [0u64, 5, 7, 11];
    let bag = [0u64, 2, 0, 1];
    let support = bag.map(|m| u64::from(m != 0));
    assert_eq!(dot(&bag, &value), 21);
    assert_eq!(dot_detect(&bag, &value), Some(21));
    assert_ne!(dot_detect(&support, &value), Some(21), "support in place of the bag");

    let (bag, value) = ([0u64, 1 << 33], [9u64, 255]);
    let by_support = Bound::products(1, u64::from(bag[1] != 0), 255);
    let by_bag = Bound::products(bag.iter().sum(), 1, 255);
    let want = dot(&bag, &value);
    assert!(by_support.fits(8) && !by_bag.fits(32) && by_bag.fits(64));
    assert_eq!(dot_detect(&bag, &value), Some(want));
    assert_ne!(u128::from(want as u32), want, "the width of the support bound");
}

/// B. Never touched, `+0`, and a cancelled sum are three inputs and two answers.
#[test]
fn untouched_is_not_cancelled() {
    let lane = |mag: u8, pos: bool| Pm {
        mag: U8x64::splat(mag),
        pos: if pos { u64::MAX } else { 0 },
    };
    let one = lane(1, true);
    let sum = |xs: &[Pm]| {
        xs.iter()
            .fold(PmMac::new(1.0), |acc, &x| acc.add_mul(x, one))
            .finish()
            .lane(0)
    };
    assert_eq!(sum(&[]), None);
    assert_eq!(sum(&[Pm::untouched()]), None);
    assert_eq!(sum(&[lane(0, true)]), Some(0));
    assert_eq!(sum(&[lane(255, true), lane(255, false)]), Some(0));
}

/// C. The end fits a byte, the way there passes 32 bits.
#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn a_narrow_end_after_a_wide_way() {
    let (x, minus) = (
        Pm {
            mag: U8x64::splat(255),
            pos: u64::MAX,
        },
        Pm {
            mag: U8x64::splat(255),
            pos: 0,
        },
    );
    let three = Pm {
        mag: U8x64::splat(3),
        pos: u64::MAX,
    };
    let one = Pm {
        mag: U8x64::splat(1),
        pos: u64::MAX,
    };
    let mut acc = PmMacWide::new(1.0);
    const N: u32 = 70_000;
    let (mut now, mut peak) = (0i64, 0i64);
    for s in [x, minus] {
        for _ in 0..N {
            acc = acc.add_mul(x, s);
            now += if s.pos == 0 { -65_025 } else { 65_025 };
            peak = peak.max(now);
        }
    }
    assert!(peak > i64::from(u32::MAX));
    assert_eq!(acc.add_mul(three, one).finish().lane(9), Some(3));
}

/// E and F. `65536^2` passes `u32`, `65536^4` passes `u64`.
#[test]
fn cartesian_counts_past_the_machine() {
    let n = 65_536u64;
    let two = Bound::sums(n, n);
    assert_eq!(two.0, Some(4_294_967_296));
    assert!(!two.fits(32) && two.fits(64));
    let four = [n as u32; 4];
    assert_eq!(product_limbs(&four), [0, 0, 1]);
    assert_eq!(product_limbs(&[n as u32; 8]), [0, 0, 0, 0, 1], "2^128, past u128");
    assert_ne!(n.wrapping_pow(4), 1, "u64 wraps");
    assert_eq!(n.checked_pow(4), None);
    assert!(product_at_least(&[n; 4], 1 << 64) && !product_at_least(&[n; 4], (1 << 64) + 1));
    assert!(product_at_least(&[n; 9], u128::MAX), "answered without the number");
    assert!(!product_at_least(&[n, 0, n], 1) && product_at_least(&[n, 0, n], 0));
    assert_eq!(Bound::products(u64::MAX, u64::MAX, u64::MAX).0, None, "the bound itself overflows");
    assert!(!Bound(None).fits(128));
}

/// G. A certificate taken before a change is not accepted, and using it anyway
/// is wrong.
#[test]
fn a_stale_certificate() {
    let mut c = Column::new(vec![200; 100]);
    let cert = c.certify();
    assert_eq!(c.check(cert), Some(200));
    c.set(99, 1 << 40);
    assert_eq!(c.check(cert), None);
    let want = dot(c.values(), c.values());
    assert_eq!(dot_detect(c.values(), c.values()), Some(want));
    assert_ne!(u128::from(dot_proven(c.values(), c.values())), want, "the stale width");
    assert_eq!(c.check(c.certify()), Some(1 << 40));
}

/// H. Only the last value of the last register of a tile, or of the tail, is wide.
#[test]
fn promotion_in_the_last_lane() {
    for n in [4096, 4096 + 8, 4096 + 13, 8192] {
        for at in [n - 1, 4095] {
            let mut a = vec![3u64; n];
            let b = vec![5u64; n];
            a[at] = 1 << 26;
            assert_eq!(dot_detect(&a, &b), Some(dot(&a, &b)), "{n} {at}");
            a[at] = 1 << 50;
            assert_eq!(dot_detect(&a, &b), Some(dot(&a, &b)), "{n} {at}");
        }
    }
}

/// I. Windows that overlap contribute once per window.
#[test]
fn overlapping_windows() {
    let v: Vec<u32> = (1..=200).collect();
    let windows: Vec<(usize, usize)> = (0..20).map(|w| (w * 7, w * 7 + 50)).collect();
    let want: u64 = windows
        .iter()
        .flat_map(|&(a, b)| &v[a..b])
        .map(|&v| u64::from(v))
        .sum();
    let mut bag = vec![0u64; v.len()];
    windows
        .iter()
        .for_each(|&(a, b)| bag[a..b].iter_mut().for_each(|m| *m += 1));
    let wide: Vec<u64> = v.iter().map(|&v| u64::from(v)).collect();
    assert_eq!(dot_proven(&bag, &wide), want);
    let support: Vec<u64> = bag.iter().map(|&m| m.min(1)).collect();
    assert_ne!(dot_proven(&support, &wide), want, "the union of the windows");
}

/// J. The magnitude of the smallest integer is one more than the largest.
#[test]
fn the_smallest_integer() {
    let x = [i64::MIN, i64::MAX, -1, i64::MIN];
    let part = |neg: bool| -> Vec<u64> {
        x.iter()
            .map(|v| if (*v < 0) == neg { v.unsigned_abs() } else { 0 })
            .collect()
    };
    let ones = [1u64; 4];
    let (p, n) = (dot_detect(&part(false), &ones).unwrap(), dot_detect(&part(true), &ones).unwrap());
    let want: i128 = x.iter().map(|&v| i128::from(v)).sum();
    assert_eq!(p as i128 - n as i128, want);
    assert_ne!(i128::from(x.iter().fold(0i64, |a, &v| a.wrapping_add(v))), want, "64 bits wrap");
    let b = [i64::MIN, i64::MAX];
    assert_eq!(dot_i128(&b, &b), Some((1 << 126) + i128::from(i64::MAX) * i128::from(i64::MAX)));
    assert_eq!(dot_i128(&[i64::MIN; 2], &[i64::MIN; 2]), None, "2^127");
}

/// K. Rectangles, and the edge that breaks one.
#[test]
fn factorized_folds() {
    let mut r = Rng(4);
    const N: usize = 256;
    let (a, b): (Vec<u8>, Vec<u8>) = (narrow(&r.vec(N, 8)), narrow(&r.vec(N, 8)));
    let blocks: Vec<Vec<u64>> = (0..5).map(|_| r.vec(N / 64, 64)).collect();
    let mut rows: Vec<Vec<u64>> = (0..N).map(|i| blocks[i * 7 % 5].clone()).collect();
    let old = Rectangles::discover(&rows);
    assert_eq!(old.parts.len(), 5);
    let all = |rows: &[Vec<u64>]| {
        (fold_pairs(rows, &a, &b), fold_rows(rows, &a, &b), Rectangles::discover(rows).fold(&a, &b))
    };
    let want = fold_pairs(&rows, &a, &b);
    assert_eq!(all(&rows), (want, want, want));

    let (i, j) = (0..N * N)
        .map(|k| (k / N, k % N))
        .find(|&(i, j)| a[i] > 0 && b[j] > 0)
        .unwrap();
    rows[i][j / 64] ^= 1 << (j % 64);
    let want = fold_pairs(&rows, &a, &b);
    assert_eq!(all(&rows), (want, want, want));
    assert_eq!(Rectangles::discover(&rows).parts.len(), 6);
    assert_ne!(old.fold(&a, &b), want, "the rectangles of before the change");

    // A complete relation without a few pairs, by exclusion.
    let holes = [(3usize, 200usize), (70, 9), (255, 255)];
    let mut rows = vec![vec![u64::MAX; N / 64]; N];
    holes
        .iter()
        .for_each(|&(i, j)| rows[i][j / 64] ^= 1 << (j % 64));
    let sum = |v: &[u8]| v.iter().map(|&v| u128::from(v)).sum::<u128>();
    let out: u128 = holes
        .iter()
        .map(|&(i, j)| u128::from(a[i]) * u128::from(b[j]))
        .sum();
    assert_eq!(sum(&a) * sum(&b) - out, fold_pairs(&rows, &a, &b));
}

/// Bit planes: a missing plane is a zero, a dropped one is an error.
#[test]
fn high_planes_are_absent_until_needed() {
    let mut r = Rng(6);
    for (top, planes) in [(0, 0), (1, 1), (2, 2), (255, 8), (256, 9), (70_000, 17)] {
        let mut m: Vec<u32> = (0..64 * 130)
            .map(|_| (r.next() % 2) as u32 * top.min(1))
            .collect();
        m[8000] = top;
        let p = Planes::new(&m);
        assert_eq!(p.planes.len(), planes);
        let mut mask: Vec<u64> = r.vec(130, 64);
        set(&mut mask, 8000);
        let want: u64 = (0..m.len())
            .filter(|i| mask[i / 64] >> (i % 64) & 1 == 1)
            .map(|i| u64::from(m[i]))
            .sum();
        assert_eq!((p.sum(&mask), p.sum_used(&mask)), (want, want));
        if planes > 1 {
            let mut cut = Planes::new(&m);
            cut.planes.pop();
            assert_ne!(cut.sum(&mask), want, "a dropped high plane");
        }
    }
}

/// Weighted paths: every hop in the narrowest width its bound allows.
#[test]
fn hops_grow_only_as_wide_as_their_bound() {
    let mut r = Rng(8);
    const N: usize = 64;
    let m: Vec<u8> = narrow(&r.vec(N * N, 2));
    let mut want = vec![1u128; N];
    let mut now = want.clone();
    let mut bits = vec![];
    for _ in 0..16 {
        let max = u64::try_from(*now.iter().max().unwrap()).ok();
        let bound = max.map_or(Bound(None), |m| Bound::products(N as u64, m, 3));
        let width = [16, 32, 64, 128]
            .into_iter()
            .find(|&w| bound.fits(w))
            .unwrap_or(128);
        let x = now.clone();
        macro_rules! run {
            ($f:ident, $t:ty) => {{
                let x: Vec<$t> = x.iter().map(|&v| v as $t).collect();
                let mut y = vec![0 as $t; N];
                $f(&x, &m, &mut y);
                now = y.iter().map(|&v| v as u128).collect();
            }};
        }
        match width {
            16 => run!(hop_u16, u16),
            32 => run!(hop_u32, u32),
            64 => run!(hop_u64, u64),
            _ => run!(hop_u128, u128),
        }
        want = (0..N)
            .map(|j| (0..N).map(|i| want[i] * u128::from(m[i * N + j])).sum())
            .collect();
        assert_eq!(now, want);
        bits.push(width);
    }
    assert!(bits.is_sorted() && [16, 32, 64, 128].iter().all(|w| bits.contains(w)), "{bits:?}");
    let x = vec![1u64 << 62; N];
    assert_eq!(hop_checked(&x, &m, &mut vec![0; N]), None);
}

/// A wide tile may fill the total exactly; the next narrow tile must not wrap it.
#[test]
fn a_full_total_refuses_a_narrow_tile() {
    let (mut a, mut b) = (vec![0; 4097], vec![0; 4097]);
    (a[0], b[0], a[1], b[1]) = (u64::MAX, u64::MAX, u64::MAX, 2);
    assert_eq!(dot_detect(&a, &b), Some(u128::MAX));
    (a[4096], b[4096]) = (1, 1);
    assert_eq!(dot_detect(&a, &b), None);
}

/// The last block may be partial, and mask bits past the end count nothing.
#[test]
fn a_masked_byte_sum_reads_the_partial_block() {
    for n in [1usize, 63, 64, 65, 127, 130] {
        let m: Vec<u8> = (0..n).map(|i| i as u8 + 1).collect();
        let want: u64 = m.iter().map(|&v| u64::from(v)).sum();
        assert_eq!(masked_sum_u8(&m, &vec![u64::MAX; n.div_ceil(64)]), want, "{n}");
    }
}
