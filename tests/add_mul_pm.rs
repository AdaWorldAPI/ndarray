#![cfg(feature = "std")]
//! Exactness of `abakus::pm::{PmMac, PmMacWide, PmDivisor}` against an
//! independent `i128` oracle with `Option` for never touched.

use ndarray::hpc::abakus::pm::{div_pm, Pm, PmDivisor, PmMac, PmMacWide, MAC_STEPS};
use ndarray::hpc::codec8::{Floor, TiesAway, TiesEven};
use ndarray::simd::U8x64;

fn value(c: u16) -> Option<i128> {
    let m = i128::from(c & 0xff);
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

fn splat(code: u16) -> Pm {
    block_of(&[code; 64])
}

/// Every codeword pair, each lane accumulating a different 4096-pair
/// sequence: lane i of block k holds pair 64k + i.
#[test]
fn every_codeword_pair_accumulates_exactly_in_every_lane() {
    let pairs: Vec<(u16, u16)> = (0..512u16)
        .flat_map(|a| (0..512u16).map(move |b| (a, b)))
        .collect();
    let mut acc = PmMac::new(1.0);
    let mut want: [Option<i128>; 64] = [None; 64];
    // Miri interprets every step: every 7th block, so all codes still occur
    let step = if cfg!(miri) { 7 } else { 1 };
    for chunk in pairs.chunks(64).step_by(step) {
        let a = block_of(&chunk.iter().map(|p| p.0).collect::<Vec<_>>());
        let b = block_of(&chunk.iter().map(|p| p.1).collect::<Vec<_>>());
        acc = acc.add_mul(a, b);
        for (i, &(ca, cb)) in chunk.iter().enumerate() {
            if let (Some(x), Some(y)) = (value(ca), value(cb)) {
                want[i] = Some(want[i].unwrap_or(0) + x * y);
            }
        }
    }
    assert_eq!(acc.steps(), if cfg!(miri) { 586 } else { 4096 });
    let sum = acc.finish();
    for (i, w) in want.iter().enumerate() {
        assert_eq!(sum.lane(i).map(i128::from), *w, "lane {i}");
    }
    let total: i128 = want.iter().flatten().sum();
    assert_eq!(sum.total().map(i128::from), Some(total));
}

/// The stripes map to the right lanes: one distinct product per lane.
#[test]
fn each_lane_gets_its_own_product() {
    let codes: Vec<u16> = (0..64).map(|i| 0x100 | (i as u16 + 1)).collect(); // +1..+64
    let x = block_of(&codes);
    let sum = PmMac::new(1.0).add_mul(x, splat(0x100 | 3)).finish(); // × +3
    for i in 0..64 {
        assert_eq!(sum.lane(i), Some(3 * (i as i64 + 1)), "lane {i}");
    }
}

#[test]
fn untouched_and_zero_are_different() {
    // lane 0: ⊥ · +5 only; lane 1: +0 · -5; lane 2: -5 · +0; lane 3: nothing
    let a = block_of(&[0x000, 0x100, 0x005, 0x000]);
    let b = block_of(&[0x105, 0x005, 0x100, 0x000]);
    let s = PmMac::new(1.0).add_mul(a, b).finish();
    assert_eq!(s.lane(0), None, "never touched absorbs the product");
    assert_eq!(s.lane(1), Some(0), "+0 · -5 is a touched +0");
    assert_eq!(s.lane(2), Some(0));
    assert_eq!(s.lane(3), None);
    // identity in the sum: a later touched product is not disturbed
    let s = PmMac::new(1.0)
        .add_mul(a, b)
        .add_mul(splat(0x107), splat(0x007))
        .finish();
    assert_eq!(s.lane(0), Some(-49), "⊥ contributed nothing, not a zero that was touched");
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn the_bound_holds_exactly_at_mac_steps() {
    let x = splat(0x1ff); // +255
    let full = PmMac::new(1.0).fold(&vec![x; MAC_STEPS as usize], &vec![x; MAC_STEPS as usize]);
    assert_eq!(full.steps(), MAC_STEPS);
    let want = i64::from(MAC_STEPS) * 65_025;
    assert!(want <= i64::from(u32::MAX) && want + 65_025 > i64::from(u32::MAX), "MAC_STEPS is the tight bound");
    assert_eq!(full.finish().lane(0), Some(want));
}

#[test]
#[should_panic(expected = "use PmMacWide")]
fn a_fold_past_the_bound_is_refused_up_front() {
    let x = splat(0x1ff);
    let n = MAC_STEPS as usize + 1;
    let _ = PmMac::new(1.0).fold(&vec![x; n], &vec![x; n]);
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn cancellation_after_passing_i32_is_exact() {
    // The positive side alone passes i32::MAX, inside the proven bound:
    // 33 026 + 33 025 = MAC_STEPS steps.
    let (p, n) = (splat(0x1ff), splat(0x0ff)); // +255, -255
    assert!(33_026i64 * 65_025 > i64::from(i32::MAX));
    assert_eq!(33_026 + 33_025, MAC_STEPS);
    let mut acc = PmMac::new(1.0);
    for _ in 0..33_026 {
        acc = acc.add_mul(p, p);
    }
    for _ in 0..33_025 {
        acc = acc.add_mul(p, n);
    }
    assert_eq!(acc.finish().lane(7), Some(65_025), "exact after the positive side passed i32::MAX");
    // the same steps with equal counts cancel to a touched +0
    let mut acc = PmMac::new(1.0);
    for _ in 0..33_025 {
        acc = acc.add_mul(p, p).add_mul(n, p);
    }
    assert_eq!(acc.finish().lane(7), Some(0));
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn wide_accumulation_cancels_past_u32() {
    let (p, n) = (splat(0x1ff), splat(0x0ff));
    let k = MAC_STEPS as usize + 10;
    let mut acc = PmMacWide::new(1.0);
    for _ in 0..k {
        acc = acc.add_mul(p, p);
    }
    for _ in 0..k - 1 {
        acc = acc.add_mul(p, n);
    }
    assert_eq!(acc.finish().lane(63), Some(65_025), "one product left after 2·(MAC_STEPS+10) steps");
}

#[test]
fn merge_equals_sequential_and_scales_must_match() {
    let (a, b) = (splat(0x123), splat(0x045));
    let seq = PmMac::new(0.25).add_mul(a, b).add_mul(b, a).finish();
    let merged = PmMac::new(0.25)
        .add_mul(a, b)
        .merge(PmMac::new(0.25).add_mul(b, a))
        .finish();
    assert_eq!(seq, merged);
    let ok = PmMac::new(0.25).add_mul_scaled(a, 0.5, b, 0.5).finish();
    assert_eq!(ok.lane(0), PmMac::new(0.25).add_mul(a, b).finish().lane(0));
}

#[test]
#[should_panic(expected = "scales differ")]
fn merge_refuses_different_scales() {
    let _ = PmMac::new(0.25).merge(PmMac::new(0.5));
}

#[test]
#[should_panic(expected = "product scale")]
fn add_mul_scaled_refuses_an_incompatible_scale() {
    let _ = PmMac::new(0.25).add_mul_scaled(splat(0x101), 0.5, splat(0x101), 1.0);
}

#[test]
fn a_prepared_divisor_equals_div_pm_on_every_codeword() {
    for d in [0u8, 1, 2, 3, 7, 10, 127, 128, 200, 255] {
        for positive in [false, true] {
            let away = PmDivisor::<TiesAway>::new(d, positive);
            let even = PmDivisor::<TiesEven>::new(d, positive);
            let floor = PmDivisor::<Floor>::new(d, positive);
            let b = Pm {
                mag: U8x64::splat(d),
                pos: if positive { u64::MAX } else { 0 },
            };
            for chunk in (0..512u16).collect::<Vec<_>>().chunks(64) {
                let a = block_of(chunk);
                for (got, want) in [
                    (away.div(a), div_pm::<TiesAway>(a, b, 1)),
                    (even.div(a), div_pm::<TiesEven>(a, b, 1)),
                    (floor.div(a), div_pm::<Floor>(a, b, 1)),
                ] {
                    assert_eq!(got.by_zero(), want.by_zero(), "d {d} {positive}");
                    for i in 0..chunk.len() {
                        assert_eq!(got.wide(i), want.wide(i), "d {d} {positive} lane {i}");
                    }
                }
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore = "more than 10 minutes under miri")]
fn wide_accumulation_holds_a_one_sided_sum_past_u32() {
    // Without the flush the u32 stripe would wrap and nothing would cancel it.
    let p = splat(0x1ff);
    let k = MAC_STEPS as usize + 1;
    let mut acc = PmMacWide::new(1.0);
    for _ in 0..k {
        acc = acc.add_mul(p, p);
    }
    let want = k as i64 * 65_025;
    assert!(want > i64::from(u32::MAX));
    assert_eq!(acc.finish().lane(0), Some(want));
}
