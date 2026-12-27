#![cfg(feature = "std")]
//! Exactness of `abakus::pm::mul_pm` over every pair of DR512 codewords,
//! against an independent `i32` oracle with `Option` for never touched.

use ndarray::hpc::abakus::pm::{mul_pm, touched, Pm, PmLane, PmWide};
use ndarray::simd::U8x64;

/// Codeword `c` in 0..512: magnitude `c & 255`, presence bit 8.
fn value(c: u16) -> Option<i32> {
    let m = i32::from(c & 0xff);
    match (c >> 8 & 1 == 1, m) {
        (false, 0) => None,
        (false, m) => Some(-m),
        (true, m) => Some(m),
    }
}

fn block_of(codes: &[u16]) -> Pm {
    let mut mag = [0u8; 64];
    let mut pos = 0u64;
    for (i, &c) in codes.iter().enumerate() {
        mag[i] = (c & 0xff) as u8;
        pos |= u64::from(c >> 8 & 1) << i;
    }
    Pm {
        mag: U8x64::from_array(mag),
        pos,
    }
}

fn all_pairs() -> impl Iterator<Item = Vec<(u16, u16)>> {
    let pairs: Vec<(u16, u16)> = (0..512u16)
        .flat_map(|a| (0..512u16).map(move |b| (a, b)))
        .collect();
    pairs
        .chunks(64)
        .map(<[_]>::to_vec)
        .collect::<Vec<_>>()
        .into_iter()
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn every_codeword_pair_matches_the_i32_oracle() {
    let (mut checked, mut carried, mut plus_zero_from_negative) = (0usize, 0usize, 0usize);
    for codes in all_pairs() {
        let a = block_of(&codes.iter().map(|p| p.0).collect::<Vec<_>>());
        let b = block_of(&codes.iter().map(|p| p.1).collect::<Vec<_>>());
        let p = mul_pm(a, b);
        let (lo, hi, pos) = p.into_byte_planes();
        let (lo, hi) = (lo.to_array(), hi.to_array());
        for (i, &(ca, cb)) in codes.iter().enumerate() {
            let want = value(ca).zip(value(cb)).map(|(x, y)| x * y);
            checked += 1;
            // the exact product, carry lanes included
            assert_eq!(p.wide(i), want.map_or(PmWide::NeverTouched, PmWide::Exact), "codes {ca:#x} {cb:#x}");
            let m = i32::from(hi[i]) << 8 | i32::from(lo[i]);
            assert_eq!(want.map(i32::unsigned_abs), (pos >> i & 1 == 1 || m != 0).then_some(m as u32));
            // the carry contract
            let over = want.is_some_and(|v| v.abs() > 255);
            assert_eq!(p.carry() >> i & 1 == 1, over, "carry, codes {ca:#x} {cb:#x}");
            assert_eq!(hi[i] != 0, over, "hi plane is non-zero exactly on carry lanes");
            let lane = p.lane(i);
            match want {
                None => assert_eq!(lane, PmLane::NeverTouched),
                Some(_) if over => {
                    carried += 1;
                    assert_eq!(lane, PmLane::Escaped);
                }
                Some(v) => assert_eq!(lane, PmLane::Exact(v as i16)),
            }
            // a touched zero product is +0, whichever polarity the inputs had
            if want == Some(0) {
                assert_eq!(pos >> i & 1, 1, "codes {ca:#x} {cb:#x}: 0 product must be +0");
                if value(ca).is_some_and(|x| x < 0) || value(cb).is_some_and(|y| y < 0) {
                    plus_zero_from_negative += 1;
                }
            }
        }
    }
    assert_eq!(checked, 512 * 512);
    // |x·y| > 255 over touched non-zero magnitudes, four polarity combinations
    let expect: usize = (1..=255i32)
        .flat_map(|x| (1..=255i32).map(move |y| usize::from(x * y > 255)))
        .sum::<usize>()
        * 4;
    assert_eq!(carried, expect, "carry count");
    assert!(plus_zero_from_negative > 0, "fixture exercises -x · 0");
}

#[test]
fn never_touched_absorbs_and_zero_is_plus() {
    let a = block_of(&[0x000, 0x100, 0x005, 0x105, 0x0ff, 0x1ff]); // ⊥, +0, -5, +5, -255, +255
    let b = block_of(&[0x105, 0x005, 0x000, 0x005, 0x0ff, 0x0ff]); // +5, -5, ⊥, -5, -255, -255
    let p = mul_pm(a, b);
    assert_eq!(p.lane(0), PmLane::NeverTouched, "⊥ · +5");
    assert_eq!(p.lane(1), PmLane::Exact(0), "+0 · -5 = +0");
    assert_eq!(p.lane(2), PmLane::NeverTouched, "-5 · ⊥");
    assert_eq!(p.lane(3), PmLane::Exact(-25));
    assert_eq!(p.wide(4), PmWide::Exact(65_025), "-255 · -255");
    assert_eq!(p.wide(5), PmWide::Exact(-65_025), "+255 · -255");
    assert_eq!(p.carry(), 0b110000);
    assert_eq!(p.exact(), None);
    let (raw, carry) = p.into_saturated_parts();
    assert_eq!((raw.mag.to_array()[4], carry & 1 << 4), (255, 1 << 4), "a carry lane saturates");
    assert_eq!(touched(raw) & 0b111111, 0b111010);
}

#[test]
fn exact_is_some_without_carry() {
    let a = block_of(&[0x10f, 0x003]); // +15, -3
    let p = mul_pm(a, a);
    let e = p.exact().expect("15·15 = 225 does not carry");
    assert_eq!(e.mag.to_array()[..2], [225, 9]);
    assert_eq!(e.pos & 0b11, 0b11, "x · x is positive");
}

// ── div_pm: Codec8's u8 division contract × the xor law ──────────────────

use ndarray::hpc::abakus::pm::{div_pm, lift_even, lift_odd};
use ndarray::hpc::codec8::{Floor, Rounding, TiesAway, TiesEven};

/// Independent oracle: the signed rational `x * k / y` in f64 (exact here:
/// |x * k| <= 65_535 and ties at .5 are representable), rounded with the
/// signed rule the contract claims: ties away, ties to even, or truncation
/// toward zero for `Floor`.
fn div_oracle(x: i32, y: i32, k: i32, mode: u8) -> i64 {
    let v = f64::from(x * k) / f64::from(y);
    (match mode {
        0 => v.round(),
        1 => v.round_ties_even(),
        _ => v.trunc(),
    }) as i64
}

fn check_div<R: Rounding>(mode: u8, k: u16) -> (usize, usize) {
    let (mut by_zero, mut carried) = (0, 0);
    for codes in all_pairs() {
        let a = block_of(&codes.iter().map(|p| p.0).collect::<Vec<_>>());
        let b = block_of(&codes.iter().map(|p| p.1).collect::<Vec<_>>());
        let q = div_pm::<R>(a, b, k);
        for (i, &(ca, cb)) in codes.iter().enumerate() {
            let ctx = format!("mode {mode} k {k} codes {ca:#x} {cb:#x}");
            match (value(ca), value(cb)) {
                (None, _) | (_, None) => {
                    assert_eq!(q.lane(i), PmLane::NeverTouched, "{ctx}: absorbs");
                    assert_eq!(q.by_zero() >> i & 1, 0, "{ctx}");
                }
                (Some(_), Some(0)) => {
                    by_zero += 1;
                    assert_eq!(q.by_zero() >> i & 1, 1, "{ctx}: by zero");
                    assert_eq!(q.wide(i), None, "{ctx}");
                    assert_eq!(q.lane(i), PmLane::Escaped, "{ctx}");
                    let (_, _, pos, _) = q.into_byte_planes();
                    assert_eq!(pos >> i & 1, 1, "{ctx}: a refused lane is never the never-touched code");
                }
                (Some(x), Some(y)) => {
                    let want = div_oracle(x, y, i32::from(k), mode);
                    assert_eq!(q.wide(i), Some(PmWide::Exact(want as i32)), "{ctx}");
                    let over = want.abs() > 255;
                    carried += usize::from(over);
                    assert_eq!(q.carry() >> i & 1 == 1, over, "{ctx}: carry");
                    if want == 0 {
                        let (_, _, pos, _) = q.into_byte_planes();
                        assert_eq!(pos >> i & 1, 1, "{ctx}: zero quotient is +0");
                    }
                }
            }
        }
    }
    (by_zero, carried)
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn div_matches_the_signed_oracle_for_every_rounding_and_scale() {
    for k in [1u16, 255, 257] {
        let r = [check_div::<TiesAway>(0, k), check_div::<TiesEven>(1, k), check_div::<Floor>(2, k)];
        for (by_zero, carried) in r {
            assert_eq!(by_zero, 511, "every touched dividend over +0");
            assert_eq!(carried == 0, k == 1, "k = 1 never carries; k = 255/257 does");
        }
    }
}

#[test]
fn floor_truncates_toward_zero_and_ties_differ() {
    let a = block_of(&[0x007, 0x107, 0x005]); // -7, +7, -5
    let b = block_of(&[0x102, 0x102, 0x102]); // +2
    assert_eq!(div_pm::<Floor>(a, b, 1).lane(0), PmLane::Exact(-3));
    assert_eq!(div_pm::<TiesAway>(a, b, 1).lane(0), PmLane::Exact(-4));
    assert_eq!(div_pm::<TiesEven>(a, b, 1).lane(2), PmLane::Exact(-2), "-2.5 to even");
    assert_eq!(div_pm::<TiesAway>(a, b, 1).lane(2), PmLane::Exact(-3));
}

// ── the unary laws, over arbitrary U8 kernels ─────────────────────────────

fn unary_block(codes: &[u16]) -> Pm {
    block_of(codes)
}

#[test]
fn odd_law_matches_lut9_for_any_odd_table() {
    // a few deterministic tables with table[0] = 0
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..8 {
        let mut table = [0u8; 256];
        for t in table.iter_mut().skip(1) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *t = ((s % 4) as u8).wrapping_mul((s >> 8) as u8) % 7; // many zeros
        }
        for chunk in (0..512u16).collect::<Vec<_>>().chunks(64) {
            let x = unary_block(chunk);
            let mut mags = x.mag.to_array();
            let mut out = [0u8; 64];
            let mut out_p = [0u64; 1];
            ndarray::simd::lut9(&mags, &[x.pos], &table, &mut out, &mut out_p);
            for m in &mut mags {
                *m = table[usize::from(*m)];
            }
            let r = lift_odd(x, U8x64::from_array(mags));
            assert_eq!((r.mag.to_array(), r.pos), (out, out_p[0]), "lift_odd == lut9");
        }
    }
}

#[test]
fn odd_law_over_a_shift_is_truncating_halving() {
    for chunk in (0..512u16).collect::<Vec<_>>().chunks(64) {
        let x = unary_block(chunk);
        // a kernel that maps 0 to non-zero must not fabricate a value on ⊥
        let k = U8x64::from_array(x.mag.to_array().map(|m| (m >> 1) | u8::from(m == 0)));
        let half = U8x64::from_array(x.mag.to_array().map(|m| m >> 1));
        let r = lift_odd(x, half);
        let r1 = lift_odd(x, k);
        for (i, &c) in chunk.iter().enumerate() {
            let got = decode(r, i);
            assert_eq!(got, value(c).map(|v| v / 2), "code {c:#x}"); // i32 `/` truncates
            if value(c).is_none() {
                assert_eq!(decode(r1, i), None, "⊥ stays ⊥ whatever the kernel writes");
            }
        }
    }
}

#[test]
fn even_law_is_non_negative_on_touched_lanes() {
    for chunk in (0..512u16).collect::<Vec<_>>().chunks(64) {
        let x = unary_block(chunk);
        let r = lift_even(x, x.mag);
        for (i, &c) in chunk.iter().enumerate() {
            assert_eq!(decode(r, i), value(c).map(i32::abs), "code {c:#x}");
        }
    }
}

fn decode(x: Pm, i: usize) -> Option<i32> {
    value(u16::from(x.mag.to_array()[i]) | u16::from(x.pos >> i & 1 == 1) << 8)
}

// ── order, unary, avg, rem, constant division, sum ────────────────────────

use ndarray::hpc::abakus::pm::{
    abs_pm, avg_pm, clamp_pm, cmp_pm, div_const_pm, max_pm, min_pm, relu_pm, rem_pm, shr_pm, square_pm, sum_pm,
};

/// Rounds an exact rational (here a dyadic or small quotient, exact in f64)
/// with the signed rule each Codec8 mode stands for.
fn round_signed(v: f64, mode: u8) -> i32 {
    (match mode {
        0 => v.round(),
        1 => v.round_ties_even(),
        _ => v.trunc(),
    }) as i32
}

fn pairs_blocks() -> impl Iterator<Item = (Pm, Pm, Vec<(u16, u16)>)> {
    all_pairs().map(|c| {
        let a = block_of(&c.iter().map(|p| p.0).collect::<Vec<_>>());
        let b = block_of(&c.iter().map(|p| p.1).collect::<Vec<_>>());
        (a, b, c)
    })
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn cmp_is_the_signed_order_and_never_touched_is_unordered() {
    let mut neg_order_checked = 0;
    for (a, b, codes) in pairs_blocks() {
        let o = cmp_pm(a, b);
        for (i, &(ca, cb)) in codes.iter().enumerate() {
            let bit = |m: u64| m >> i & 1 == 1;
            let (want_lt, want_eq, want_gt) = match (value(ca), value(cb)) {
                (Some(x), Some(y)) => {
                    if x < 0 && y < 0 && x != y {
                        neg_order_checked += 1;
                    }
                    (x < y, x == y, x > y)
                }
                _ => (false, false, false),
            };
            let ctx = format!("{ca:#x} vs {cb:#x}");
            assert_eq!((bit(o.lt()), bit(o.eq()), bit(o.gt())), (want_lt, want_eq, want_gt), "{ctx}");
            assert_eq!(bit(o.le()), want_lt || want_eq, "{ctx}");
            assert_eq!(bit(o.ge()), want_gt || want_eq, "{ctx}");
            assert_eq!(bit(o.comparable()), value(ca).is_some() && value(cb).is_some(), "{ctx}");
        }
    }
    assert!(neg_order_checked > 0, "fixture exercises negative pairs");
}

#[test]
fn min_max_ignore_never_touched_like_ieee_minimum_number() {
    for (a, b, codes) in pairs_blocks() {
        let (lo, hi) = (min_pm(a, b), max_pm(a, b));
        for (i, &(ca, cb)) in codes.iter().enumerate() {
            let (x, y) = (value(ca), value(cb));
            let (wmin, wmax) = match (x, y) {
                (Some(x), Some(y)) => (Some(x.min(y)), Some(x.max(y))),
                (Some(v), None) | (None, Some(v)) => (Some(v), Some(v)),
                (None, None) => (None, None),
            };
            assert_eq!((decode(lo, i), decode(hi, i)), (wmin, wmax), "{ca:#x} {cb:#x}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn clamp_keeps_never_touched_and_bounds_values() {
    let grid: Vec<u16> = (0..512u16).step_by(17).collect();
    for &cl in &grid {
        for &ch in &grid {
            for chunk in (0..512u16).collect::<Vec<_>>().chunks(64) {
                let x = block_of(chunk);
                let lo = block_of(&vec![cl; chunk.len()]);
                let hi = block_of(&vec![ch; chunk.len()]);
                let r = clamp_pm(x, lo, hi);
                for (i, &c) in chunk.iter().enumerate() {
                    let want = value(c).map(|v| {
                        let v = value(cl).map_or(v, |l| v.max(l));
                        value(ch).map_or(v, |h| v.min(h))
                    });
                    assert_eq!(decode(r, i), want, "x {c:#x} lo {cl:#x} hi {ch:#x}");
                }
            }
        }
    }
}

#[test]
fn abs_relu_square_over_every_codeword() {
    for chunk in (0..512u16).collect::<Vec<_>>().chunks(64) {
        let x = block_of(chunk);
        let (ab, re, sq) = (abs_pm(x), relu_pm(x), square_pm(x));
        for (i, &c) in chunk.iter().enumerate() {
            assert_eq!(decode(ab, i), value(c).map(i32::abs), "abs {c:#x}");
            assert_eq!(decode(re, i), value(c).map(|v| v.max(0)), "relu {c:#x}");
            let want = value(c).map_or(PmWide::NeverTouched, |v| PmWide::Exact(v * v));
            assert_eq!(sq.wide(i), want, "square {c:#x}");
        }
    }
}

fn check_shr<R: Rounding>(mode: u8) {
    for s in 0..=8u32 {
        for chunk in (0..512u16).collect::<Vec<_>>().chunks(64) {
            let r = shr_pm::<R>(block_of(chunk), s);
            for (i, &c) in chunk.iter().enumerate() {
                let want = value(c).map(|v| round_signed(f64::from(v) / f64::from(1u32 << s), mode));
                assert_eq!(decode(r, i), want, "mode {mode} s {s} code {c:#x}");
            }
        }
    }
}

#[test]
fn shr_rounds_by_the_codec8_mode_for_every_shift() {
    check_shr::<TiesAway>(0);
    check_shr::<TiesEven>(1);
    check_shr::<Floor>(2);
}

fn check_avg<R: Rounding>(mode: u8) -> usize {
    let mut halves_to_zero = 0;
    for (a, b, codes) in pairs_blocks() {
        let r = avg_pm::<R>(a, b);
        for (i, &(ca, cb)) in codes.iter().enumerate() {
            let want = value(ca)
                .zip(value(cb))
                .map(|(x, y)| round_signed(f64::from(x + y) / 2.0, mode));
            if value(ca).zip(value(cb)).is_some_and(|(x, y)| x + y == -1) {
                halves_to_zero += usize::from(want == Some(0));
            }
            assert_eq!(decode(r, i), want, "mode {mode} {ca:#x} {cb:#x}");
        }
    }
    halves_to_zero
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn avg_rounds_by_the_codec8_mode_and_never_carries() {
    assert_eq!(check_avg::<TiesAway>(0), 0, "-0.5 goes to -1 under TiesAway");
    assert!(check_avg::<TiesEven>(1) > 0, "-0.5 goes to +0 under TiesEven");
    assert!(check_avg::<Floor>(2) > 0, "-0.5 goes to +0 under Floor");
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn rem_is_truncating_with_the_dividends_sign() {
    for (a, b, codes) in pairs_blocks() {
        let r = rem_pm(a, b);
        for (i, &(ca, cb)) in codes.iter().enumerate() {
            match (value(ca), value(cb)) {
                (Some(_), Some(0)) => assert_eq!(r.by_zero() >> i & 1, 1),
                (x, y) => {
                    let want = x.zip(y).map(|(x, y)| x % y);
                    assert_eq!(r.by_zero() >> i & 1, 0);
                    assert_eq!(r.wide(i), Some(want.map_or(PmWide::NeverTouched, PmWide::Exact)), "{ca:#x} % {cb:#x}");
                }
            }
        }
    }
}

fn check_div_const<R: Rounding>() {
    for d in 0..=255u8 {
        for positive in [false, true] {
            for chunk in (0..512u16).collect::<Vec<_>>().chunks(64) {
                let a = block_of(chunk);
                let b = Pm {
                    mag: U8x64::splat(d),
                    pos: if positive { u64::MAX } else { 0 },
                };
                let (got, want) = (div_const_pm::<R>(a, d, positive), div_pm::<R>(a, b, 1));
                assert_eq!(got.by_zero(), want.by_zero(), "d {d} {positive}");
                for (i, c) in chunk.iter().enumerate() {
                    assert_eq!(got.wide(i), want.wide(i), "d {d} {positive} code {c:#x}");
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn div_const_equals_div_pm_for_every_divisor_and_mode() {
    check_div_const::<TiesAway>();
    check_div_const::<TiesEven>();
    check_div_const::<Floor>();
}

#[test]
fn sum_matches_the_i32_sum() {
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    for _ in 0..2000 {
        let codes: Vec<u16> = (0..64)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 512) as u16
            })
            .collect();
        let x = block_of(&codes);
        let vals: Vec<i32> = codes.iter().filter_map(|&c| value(c)).collect();
        let want = (!vals.is_empty()).then(|| vals.iter().sum::<i32>());
        assert_eq!(sum_pm(x), want);
    }
    let all = block_of(&[0x1ff; 64]);
    assert_eq!(sum_pm(all), Some(64 * 255), "no u8 wrap");
}
