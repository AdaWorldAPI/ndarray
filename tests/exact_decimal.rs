#![cfg(feature = "std")]
//! DYNAMIC-CARRY-02: `examples/dynamic_width/decimal.rs` against PostgreSQL's
//! NUMERIC, digit for digit (`tests/data/pg_numeric.tsv`, written by
//! `examples/dynamic_width/pg_numeric.sql`). Each `assert_ne!` is a disabled
//! mechanism.

#[path = "../examples/dynamic_width/decimal.rs"]
#[allow(dead_code)]
mod decimal;
#[path = "../examples/dynamic_width/kernels.rs"]
#[allow(dead_code)]
mod kernels;

use decimal::*;

const POSTGRES: &str = include_str!("data/pg_numeric.tsv");

fn column(t: &str) -> Vec<Option<&str>> {
    t.split(' ').map(|t| (t != "\\N").then_some(t)).collect()
}
fn mask(t: &str) -> Vec<u64> {
    let bit = |g: &[u8]| {
        g.iter()
            .enumerate()
            .fold(0, |w, (i, b)| w | u64::from(*b == b'1') << i)
    };
    t.as_bytes().chunks(64).map(bit).collect()
}
fn every(n: usize) -> Vec<u64> {
    (0..n.div_ceil(64))
        .map(|i| {
            if n - 64 * i >= 64 {
                u64::MAX
            } else {
                (1 << (n % 64)) - 1
            }
        })
        .collect()
}

/// `SUM(x)`, `SUM(x * y)` and a sum over a joined bag: NULL, scale, sign and
/// up to some 55 digits as PostgreSQL prints them.
#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn as_postgresql_prints_it() {
    let (mut null, mut zero, mut widest, mut wrong) = (0, 0, 0, [0; 3]);
    let mut kinds = [0; 3];
    for line in POSTGRES.lines().filter(|l| !l.starts_with("long")) {
        let f: Vec<&str> = line.split('|').collect();
        let want = (f[4] != "\\N").then(|| f[4].to_string());
        let x = Decimals::parse(&column(f[1])).unwrap();
        let m = mask(f[3]);
        let kind = ["sum", "product", "bag"]
            .iter()
            .position(|k| *k == f[0])
            .unwrap();
        kinds[kind] += 1;
        let got = if kind == 0 {
            x.sum(&m)
        } else {
            let y = Decimals::parse(&column(f[2])).unwrap();
            // Rows with no copy are not in the bag.
            let copies = y.planes.first().cloned().unwrap_or(vec![0; 64 * m.len()]);
            let bag: Vec<u64> = copies
                .chunks(64)
                .map(|g| {
                    g.iter()
                        .enumerate()
                        .fold(0, |w, (i, &k)| w | u64::from(k != 0) << i)
                })
                .collect();
            let sum = x.sum_product(&y, if kind == 2 { &bag } else { &m });
            if kind == 2 {
                wrong[2] += usize::from(x.sum(&bag).text() != want);
            }
            sum
        };
        assert_eq!(got.text(), want, "{line}");
        null += usize::from(want.is_none());
        zero += usize::from(
            want.as_ref()
                .is_some_and(|w| w.trim_matches(['0', '.']).is_empty()),
        );
        widest = widest.max(want.map_or(0, |w| w.len()));
        // Without its highest plane, and with NULL and zero as one state.
        if kind == 0 && x.planes.len() > 1 {
            let mut cut = x.clone();
            cut.planes.pop();
            wrong[0] += usize::from(cut.sum(&m).text() != got.text());
        }
        if kind == 0 {
            let mut zeros = x.clone();
            zeros
                .pos
                .iter_mut()
                .zip(x.present())
                .for_each(|(p, there)| *p |= !there);
            wrong[1] += usize::from(!got.touched && zeros.sum(&m).touched);
        }
    }
    assert!(
        kinds.iter().all(|&k| k > 80) && null > 2 && zero > 0 && widest > 40,
        "{kinds:?} {null} {zero} {widest}"
    );
    assert!(
        wrong[0] > 40 && wrong[1] > 0 && wrong[2] > 40,
        "disabled mechanisms that no case notices: {wrong:?}"
    );
}

/// Past one interval between carries of either machine.
#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn long_columns() {
    let mut cases = 0;
    for line in POSTGRES.lines().filter(|l| l.starts_with("long")) {
        let f: Vec<&str> = line.split('|').collect();
        let n: usize = f[1].parse().unwrap();
        let v: Vec<i64> = (1..=n as i64)
            .map(|i| (i * 7919) % 16_777_216 - 8_388_608)
            .collect();
        let x = Decimals::of(&v, 2);
        assert_eq!(x.sum(&every(n)).text().as_deref(), Some(f[4]));
        let mut acc = NumericSumAccum::new(2);
        for v in &v {
            let m = v.unsigned_abs();
            acc.add(*v < 0, &[(m / 10_000) as i16, (m % 10_000) as i16]);
        }
        let want: i64 = v.iter().sum();
        assert_eq!(acc.finish(), i128::from(want));
        let i: Vec<i32> = v.iter().map(|&v| v as i32).collect();
        let m: Vec<u32> = v.iter().map(|&v| v.unsigned_abs() as u32).collect();
        assert_eq!([sum_i24(&i, STEPS_I24), sum_m24(&m, &x.pos, STEPS_M24), sum_i32(&i, &every(n))], [want; 3]);
        cases += 1;
    }
    assert_eq!(cases, 5);
}

/// 256 additions of 24 bits fit 32, 257 do not; 128 with a sign.
#[test]
fn eight_bits_of_headroom() {
    let full = (1u32 << 24) - 1;
    let n = 16 * (STEPS_M24 + 1);
    let want = i64::from(full) * n as i64;
    let (m, i) = (vec![full; n], vec![full as i32; n]);
    let pos = vec![u64::MAX; n.div_ceil(64)];
    assert_eq!([sum_m24(&m, &pos, STEPS_M24), sum_i24(&i, STEPS_I24)], [want; 2]);
    assert_eq!(sum_m24(&m, &vec![0; pos.len()], STEPS_M24), -want);
    assert_ne!(sum_m24(&m, &pos, STEPS_M24 + 1), want, "one addition too many");
    assert_ne!(sum_i24(&i, STEPS_I24 + 1), want, "one addition too many");
}

/// Every `i32`, no bound: the ends of the range, all lengths, any mask, and past
/// the interval of the halves.
#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn any_i32_under_a_mask() {
    let mut x = 88172645463325252u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for n in (0..200).chain([64 * 16_383, 64 * 16_384 + 5]) {
        let edge = [i32::MIN, i32::MAX, -1, 0, 1];
        let v: Vec<i32> = (0..n)
            .map(|i| {
                if n > 200 {
                    edge[i % 2]
                } else {
                    let r = next();
                    if r % 3 == 0 {
                        edge[(r >> 8) as usize % 5]
                    } else {
                        (r >> 32) as i32
                    }
                }
            })
            .collect();
        let m: Vec<u64> = every(n)
            .iter()
            .map(|m| if n > 200 { m & 0x5555_5555_5555_5557 } else { m & next() })
            .collect();
        let want: i64 = (0..n)
            .filter(|i| m[i / 64] >> (i % 64) & 1 == 1)
            .map(|i| i64::from(v[i]))
            .sum();
        assert_eq!(sum_i32(&v, &m), want, "{n}");
        assert_eq!(ndarray::simd::masked_sum_i32(&v, &m), want);
    }
}

#[test]
fn what_is_not_a_decimal() {
    for t in ["NaN", "Infinity", "-Infinity", "1e5", "0x1", "1.2.3"] {
        assert!(Decimals::parse(&[Some("1.0"), Some(t)]).is_none(), "{t}");
    }
    let sum = |t: &[Option<&str>]| Decimals::parse(t).unwrap().sum(&[u64::MAX]).text();
    assert_eq!(sum(&[None, None]), None);
    assert_eq!(sum(&[Some("-0.00")]).as_deref(), Some("0.00"));
    assert_eq!(sum(&[Some("1.5"), Some("-1.50")]).as_deref(), Some("0.00"));
    assert_eq!(sum(&[Some("-0.05"), None, Some("0")]).as_deref(), Some("-0.05"));
}

/// More than 255 fraction digits keep their value; text without a digit is none.
#[test]
fn long_fractions_and_text_without_digits() {
    let tiny = format!("0.{}1", "0".repeat(255));
    let sum = Decimals::parse(&[Some(&tiny)]).unwrap().sum(&[1]);
    assert_eq!(sum.text().as_deref(), Some(tiny.as_str()));
    for t in ["", "-", ".", "-."] {
        assert!(Decimals::parse(&[Some(t)]).is_none(), "{t:?}");
    }
    assert!(Decimals::parse(&[Some(".5"), Some("1.")]).is_some());
}

/// A column of zeros has no plane, but it has rows.
#[test]
fn a_column_without_planes_has_a_length() {
    assert_eq!(Decimals::parse(&[Some("0"), None]).unwrap().len(), 2);
    assert_eq!(Decimals::of(&[0, 0, 0], 0).len(), 3);
}
