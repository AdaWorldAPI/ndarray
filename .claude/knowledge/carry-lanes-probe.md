# D-CARRY-LANES: a carry plane beside a narrower lane

READ BY: savant-architect, vector-synthesis, simd-savant, whoever stores weights
or activations in 16 bits, or wants i64 in f64 lanes.

Code: `src/hpc/abakus/carry.rs` (`Mixed16`, experimental). Probe:
`examples/carry_lanes/`; its arguments are raw little-endian f32 files.

```sh
cargo run --release --example carry_lanes --features std -- weights.f32
```

## Question

The Codec9 carry says that a lane is wider than its byte. Does the same idea pay
(1) for 16-bit floats, F16 where the value fits and BF16 where it does not, and
(2) for i64 in f64 lanes, where 10 bits per lane are missing?

## 1. F16 or BF16 per element: kept

The carry is set on both sides of the F16 range: from 65 520 up, and below
`2^-16`, where the steps of BF16 are the finer ones. In the weights of three
trained networks 0.011 to 0.026 % of the elements need it (0.7 to 1.7 % of the
64-bit words), nearly all of them tiny.

Error of a dot product over 4096 values, as a share of the sum of the
magnitudes:

| data | BF16 | F16 | mixed |
| --- | --- | --- | --- |
| trained weights, three networks | 4.0e-5 to 4.2e-5 | 4.8e-6 to 5.2e-6 | same as F16 |
| activations, 0.2 % of them 1000 times larger | 5.4e-4 | NaN | 5.3e-4 |

Each element is as close to its source as the nearer of the two formats, over
the whole f32 range, so the range need not be known in advance.

> Corrected 2026-12-27: this said that a mixed lane is never better than the
> better of the two. That holds per element, not for a sum. For
> `[2^-10 + 2^-20, 2^-26]` in units of `2^-26` the sum is 65 601; mixed gives
> 65 601, F16 65 600, BF16 65 537 (`a_sum_can_beat_both_formats`). On the data
> above no such gain was visible.

Time of that dot product with f32, one core, AVX-512, ns per value: BF16 0.08 to
0.10, F16 0.20 to 0.22, mixed 0.22 to 0.24 (0.28 to 0.29 where every element
carries). One bit in 17 of memory. A block whose carry is 0 takes the F16 path.

Side finding, fixed in `F16::load`: it multiplied f32 subnormals. A block with
F16 subnormals took up to 4.6 ns per value, now 0.21 for any input.

## 2. i64 as f64 plus 10 bits: exact, not worth it

With `f` rounded down the rest is in `0..1024`, exactly 10 bits. Rounding to
nearest avoids a correction step, but its rest is in `-512..=512`, 1025 values.
The probe times the second form, the faster one.

ns per value, one core, AVX-512:

| operation | time |
| --- | --- |
| sum in `I64x8`, wraps | 0.05 |
| sum in `I64x8`, high and low halves apart, exact | 0.09 |
| sum in f64 + carry, exact | 0.30 to 0.32 |
| product with `checked_mul`, scalar | 0.50 to 0.54 |
| product in `I64x8`, wraps | 0.24 to 0.25 |
| product in f64 + carry, exact, data already in f64 | 0.18 |
| the same with i64 in and out | 3.4 to 3.6 |

- A sum never needs it: two integer halves are exact and 3 times faster.
- A product wins only while the data stays in f64 lanes. The way back to i64
  alone takes 3 ns. No code in this repository keeps i64 in f64 lanes.

REVISIT WHEN a chain of i64 products runs in f64 lanes and leaves them once.

## Not covered

Timings on AVX2 and NEON; activations of a real network; GEMM over mixed lanes.
