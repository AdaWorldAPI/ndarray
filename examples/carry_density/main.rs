//! D-CODEC9-CARRY-DENSITY: where does sparse carry escalation stop paying
//! against a dense widened accumulator, for an element-wise exact sum fold
//! `acc[i] += x[i]` over `P × M` lanes?
//!
//! - SPARSE: keep the accumulator in `u8` lanes (`add_pm`). A lane that
//!   carries spills its exact value into an `i32` side array and restarts at
//!   +0; only the lanes in the carry mask are visited, so the escape costs
//!   per carried lane, and nothing when the mask is empty.
//! - DENSE: `PmMac` with `b = +1`, the equal-semantics widened baseline:
//!   every step routes the magnitudes into positive and negative `u32`
//!   stripes, whatever the data.
//!
//! The data is generated per target lane-carry probability `p` by simulating
//! the sparse rule, so each lane carries with probability about `p` per step
//! (a lane at +0 cannot carry, so the realized rate is printed beside it).
//! One input lane in 16 is never touched, to exercise the identity, and
//! lane 63 is never touched at all, so the result's touched mask matters.
//!
//! Both arms must equal an independent `i64` oracle (values and touched
//! mask) before a time is printed. Lab probe, no library API.
//!
//!   cargo run --release --example carry_density --features std
use std::hint::black_box;
use std::time::Instant;

use ndarray::hpc::abakus::pm::{add_pm, touched, Pm, PmMac};
use ndarray::simd::U8x64;

const STEPS: usize = 4096;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in `lo..=hi`.
    fn range(&mut self, lo: u32, hi: u32) -> u32 {
        lo + (self.next() % u64::from(hi - lo + 1)) as u32
    }
    fn chance(&mut self, p: f64) -> bool {
        ((self.next() >> 11) as f64 / (1u64 << 53) as f64) < p
    }
}

/// `STEPS` blocks whose lanes, folded by the sparse rule, carry with
/// probability about `p` per step.
fn generate(p: f64, seed: u64) -> Vec<Pm> {
    let mut rng = Rng(seed);
    let mut state = [0i32; 64]; // the sparse accumulator's lane value
    (0..STEPS)
        .map(|_| {
            let (mut mag, mut pos) = ([0u8; 64], 0u64);
            for i in 0..64 {
                // Lane 63 is never touched over the whole fold, so the result
                // has a lane whose absence the arms must keep.
                if i == 63 || rng.range(0, 15) == 0 {
                    continue; // never touched: mag 0, pos 0
                }
                let s = state[i];
                let (negative, m) = if s != 0 && rng.chance(p) {
                    // Same polarity as the lane, past 255 in magnitude.
                    (s < 0, rng.range(256 - s.unsigned_abs(), 255))
                } else {
                    let negative = rng.next() & 1 == 1;
                    let same = (negative && s < 0) || (!negative && s >= 0);
                    let room = if same { 255 - s.unsigned_abs() } else { 255 };
                    (negative, rng.range(0, room))
                };
                mag[i] = m as u8;
                pos |= u64::from(!negative) << i;
                let v = if negative { -(m as i32) } else { m as i32 };
                state[i] = if (s + v).abs() > 255 { 0 } else { s + v };
            }
            Pm {
                mag: U8x64::from_array(mag),
                pos,
            }
        })
        .collect()
}

/// Per-lane exact sum and touched mask, in `i64`, decoded one value at a time.
fn oracle(xs: &[Pm]) -> ([i64; 64], u64) {
    let (mut sum, mut t) = ([0i64; 64], 0u64);
    for x in xs {
        let m = x.mag.to_array();
        for i in 0..64 {
            let positive = x.pos >> i & 1 == 1;
            if m[i] == 0 && !positive {
                continue;
            }
            sum[i] += if positive { i64::from(m[i]) } else { -i64::from(m[i]) };
            t |= 1 << i;
        }
    }
    (sum, t)
}

fn signed(x: Pm, i: usize, m: &[u8; 64]) -> i32 {
    if x.pos >> i & 1 == 1 {
        i32::from(m[i])
    } else {
        -i32::from(m[i])
    }
}

/// Spill the carried lanes of `acc ⊕ x` into `wide` and restart them at +0.
#[cold]
#[inline(never)]
fn escape(wide: &mut [i32; 64], acc: Pm, x: Pm, carry: u64, lanes: Pm) -> Pm {
    let (am, xm) = (acc.mag.to_array(), x.mag.to_array());
    let mut c = carry;
    while c != 0 {
        let i = c.trailing_zeros() as usize;
        wide[i] += signed(acc, i, &am) + signed(x, i, &xm);
        c &= c - 1;
    }
    Pm {
        mag: U8x64::mask_blend(carry, lanes.mag, U8x64::splat(0)),
        pos: lanes.pos | carry,
    }
}

/// SPARSE: `u8` lanes, escape per carried lane. Returns the per-lane sums,
/// the touched mask and the number of carried lane-steps.
#[inline(never)]
fn sparse(xs: &[Pm]) -> ([i64; 64], u64, u64) {
    let mut acc = Pm::untouched();
    let mut wide = [0i32; 64];
    let mut carried = 0u64;
    for &x in xs {
        let (lanes, carry) = add_pm(acc, x).into_saturated_parts();
        acc = if carry == 0 {
            lanes
        } else {
            carried += u64::from(carry.count_ones());
            escape(&mut wide, acc, x, carry, lanes)
        };
    }
    let m = acc.mag.to_array();
    let sum = core::array::from_fn(|i| i64::from(wide[i]) + i64::from(signed(acc, i, &m)));
    (sum, touched(acc), carried)
}

/// DENSE: `PmMac` with `b = +1`.
#[inline(never)]
fn dense(xs: &[Pm]) -> ([i64; 64], u64) {
    let one = Pm {
        mag: U8x64::splat(1),
        pos: u64::MAX,
    };
    let mut mac = PmMac::new(1.0);
    for &x in xs {
        mac = mac.add_mul(x, one);
    }
    let s = mac.finish();
    (core::array::from_fn(|i| s.lane(i).unwrap_or(0)), s.touched())
}

fn time(f: impl Fn() -> u64) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..30 {
        let t = Instant::now();
        black_box(f());
        best = best.min(t.elapsed().as_nanos() as f64 / STEPS as f64);
    }
    best
}

fn main() {
    // The runtime feature report exists only on x86; other targets skip it.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    println!(
        "# avx2={} avx512f={} avx512bw={} (runtime); {} steps of 64 lanes",
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("avx512f"),
        std::arch::is_x86_feature_detected!("avx512bw"),
        STEPS
    );
    println!("target p    lane-carry rate  steps with a carry   sparse ns/64   dense ns/64   sparse/dense");
    for (k, p) in [0.0, 1.0 / 4096.0, 1.0 / 1024.0, 1.0 / 256.0, 1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0]
        .into_iter()
        .enumerate()
    {
        let xs = generate(p, 0x9E37_79B9_7F4A_7C15 ^ k as u64);
        let (want, want_t) = oracle(&xs);
        let (s, s_t, carried) = sparse(&xs);
        assert_eq!((s, s_t), (want, want_t), "sparse disagrees with the oracle at p = {p}");
        assert_eq!(dense(&xs), (want, want_t), "dense disagrees with the oracle at p = {p}");
        let mut steps_with_carry = 0;
        let mut acc = Pm::untouched();
        for &x in &xs {
            let (lanes, carry) = add_pm(acc, x).into_saturated_parts();
            steps_with_carry += usize::from(carry != 0);
            acc = Pm {
                mag: U8x64::mask_blend(carry, lanes.mag, U8x64::splat(0)),
                pos: lanes.pos | carry,
            };
        }
        let ts = time(|| sparse(black_box(&xs)).2);
        let td = time(|| dense(black_box(&xs)).1);
        println!(
            "{:<11.6} {:<16.6} {:<20.4} {:>12.2} {:>13.2} {:>14.2}",
            p,
            carried as f64 / (64 * STEPS) as f64,
            steps_with_carry as f64 / STEPS as f64,
            ts,
            td,
            ts / td
        );
    }
}
