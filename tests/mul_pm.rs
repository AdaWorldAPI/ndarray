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
