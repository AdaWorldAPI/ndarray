# D-DYNAMIC-WIDTH: exact folds at the width they need

READ BY: savant-architect, simd-savant, whoever counts, sums or multiplies
integers or money, or proposes an adaptive integer type.

DYNAMIC-CARRY-01 and -02 (operator, 2026-12-27), the source and execution part.
Lab: `examples/dynamic_width/` (`kernels.rs`, `decimal.rs`), tests
`tests/dynamic_width.rs` and `tests/exact_decimal.rs`. No library change.

```sh
cargo test --features std --test dynamic_width --test exact_decimal
cargo run --release --example dynamic_width --features std
```

Machine for all times: one core, AVX-512 host; "AVX2" is the same host built with
`.cargo/config-v3.toml`. ns per value unless stated. The 22 tests pass on
AVX-512, AVX2 and NEON (under qemu, so no times there). Wasm was not run.

## Verdict

- **Exact arithmetic reaches float speed when the values are STORED narrow.**
  A dot product of bytes is exact at 0.036 to 0.057, f32 0.034 to 0.11, f64 0.11
  to 0.22. A sum of 24-bit money is exact at 0.05, f64 0.10. The gain is mostly
  the memory width, not the carry handling.
- **A bound known in advance removes the checks, for free.** But only a loop
  that is a real share of the work profits: see "Withdrawn", join size.
- **Nothing here needs a new numeric type.** Deferred widening is `PmMac`'s and
  PostgreSQL's method; virtual high words already exist in lance-graph.

## Already there (source census)

| idea of the brief | where | state |
| --- | --- | --- |
| deferred widening with a proven interval | `abakus::pm::PmMac`, `MAC_STEPS` = 66 051; `PmMacWide` | implemented |
| the same for grouped `Σx, Σx²` of bytes | `masked_group_bounded_power_sums_u8`, tiles of 65 536 rows | implemented |
| high words absent until needed, with carry and borrow | lance-graph `cube/counts.rs` `CountPlanes`: multiplicities as bit planes | implemented |
| a Cartesian count without its tuples | lance-graph `Cube::join_size`: `Σ_p left(p) · right(p)`, checked `i128` | implemented |
| support, witnesses and multiplicity kept apart | lance-graph `quack-mult-lab` `ThreeAnswers` | implemented (lab) |
| counting a bag of positions | lance-graph `r2il::binding::run_bag`; only a test calls it (main `4806f71dc`) | disconnected |
| exact decimals: scale per slice, width, witness | lance-graph `exact-decimal-probe` (D-AED-1..5) | lab; arithmetic wider than 9 bits was open |
| sparse carry escalation | closure matrix §14, #450 | rejected: 2.9 to 3.5 times slower at zero carries. Not repeated |

## Bounds used

- Bag: `Σ m a b <= (Σ m) · max a · max b`. The sum of the multiplicities, not the
  number of positions: one address can be repeated `2^33` times.
- Row counts: `Σ_p a_p b_p <= (Σ a)(Σ b) = |R| · |S|`. Both lengths are known; no
  scan.
- Steps before widening, per `u32` lane: two byte products 33 025; two 16-bit
  halves 32 768; 24-bit magnitudes 256; signed 24 bits in `i32` 128. The tests
  show that one step more is wrong, for bytes, halves and 24 bits.
- No bound: OR the operands into the fold. If no lane had a high bit, the result
  is proven afterwards; otherwise the tile is folded again in 128 bits
  (`dot_detect`). A bound taken from a column counts its changes (`Column`).

## 01: counts

Dot product of two count vectors, all values below 256:

| arm | 256 | 4 096 | 65 536 | AVX2, 65 536 |
| --- | --- | --- | --- | --- |
| `i128` checked, as in `join_size` | 0.50-0.54 | 0.67-0.71 | 0.70-0.77 | 0.72 |
| `i64`, wraps | 0.18 | 0.20 | 0.25 | 0.32 |
| no bound, detect | 0.13 | 0.15-0.17 | 0.19-0.21 | 0.36 |
| proven, `u64` lanes | 0.11-0.12 | 0.13-0.15 | 0.18-0.19 | 0.21 |
| stored as `u16` | 0.07-0.08 | 0.05 | 0.06 | 0.08 |
| stored as `u8` | 0.06 | 0.04 | 0.04 | 0.06 |
| `PmMac` | 0.30 | 0.10-0.12 | 0.10 | 0.36 |
| f32 (not exact in general) | 0.10 | 0.03-0.04 | 0.10 | 0.12 |
| f64 (exact to `2^53`) | 0.11-0.12 | 0.21 | 0.20 | 0.24 |

- **Detect and promote**, tiles of 4 096: 0.16 with nothing wide, 0.19 to 0.21
  with 1 tile in 16, 0.32 with 4, 0.68 to 0.72 with all. Always 128 bits: 0.52 to
  0.56. The crossover is near 11 of 16 tiles (interpolated).
- **One hop of weighted paths**, per cell: u16 0.035, u32 0.07 (f32 0.06), u64
  0.17 (f64 0.15), u64 checked 0.72, u128 0.8. Choosing the width once per hop
  keeps the early hops at u16 and u32.
- **Multiplicities under a mask**, 4 096 values: a bit plane costs 0.002, so 8
  planes 0.013 to 0.015, bytes 0.028, i32 0.027 to 0.18. Bit planes win up to
  about 16 bits (8 planes half of bytes; 16 planes 0.026).
- **An occupancy word per plane** pays only when under about 3 of 64 groups are
  occupied: 0.019 against 0.026 at 1, 0.029 against 0.024 at 4, 0.22 at 64. A
  whole absent plane is the better grain.
- **Factorization**, 1 024 x 1 024 at half density, per pair: every pair 0.67 to
  0.95, one narrow sum per row 0.055, per rectangle 0.001 with 8 different rows.
  Finding the rectangles costs 0.06 to 0.18, as much as one fold by rows or
  more: it pays from the second use on, and never when all rows differ.

## 02: money

`NumericSumAccum` (PostgreSQL 17 `numeric.c`, read in full): base-10,000 digits
added into `int32`, positive and negative values in two arrays, one carry pass
every 9,999 values, a reserved top digit. The same three ideas as `PmMac`:
split by sign, headroom, deferred carry. The differences:

- It adds one value at a time; the number of digits varies per value.
- Base 10,000 is needed for printing, not for adding. A column with one decimal
  scale is an integer column; base 256 planes add with the same method and the
  decimal point appears only in the printed number.
- `SUM` of nothing is NULL and of zeros is 0: P×M's untouched and touched `+0`.

`SUM(numeric(12,2))`, coefficients of 24 bits, 65 536 values:

| arm | AVX-512 | AVX2 |
| --- | --- | --- |
| `NumericSumAccum` ported, digits ready | 3.3 | 7.1 |
| decimal128 (`i128`) | 0.44 | 0.56 |
| scaled `i64`, checked | 0.33-0.35 | 0.68 |
| scaled `i64`, proven | 0.11 | 0.14 |
| f64 (not exact) | 0.10 | 0.14 |
| `masked_sum_i32`, in the library today | 0.17-0.18 | 0.28 |
| any `i32` in two 16-bit halves, masked | 0.08 | 0.30 |
| **24 bits in `i32` lanes, widened every 128** | **0.05** | **0.07** |
| 24 bits and polarity, widened every 256 | 0.08-0.09 | 0.34 |
| 3 byte planes and polarity, masked | 0.18-0.20 | 2.3 |

| product | AVX-512 | AVX2 |
| --- | --- | --- |
| `price * quantity`: decimal128 | 0.63-0.65 | 0.95 |
| scaled `i64`, proven | 0.20-0.30 | 0.45 |
| byte planes, 3 x 1 | 0.30 | 1.6 |
| `price * (1-discount) * (1+tax)`: decimal128 | 1.44-1.47 | 2.4 |
| scaled `i64`, proven | 0.35-0.38 | 0.93 |

PostgreSQL 16.16 itself, 1,000,000 rows, one process, no JIT, per row, median of
5: `count(x)` 94, `sum(x)` 142, `sum(x*q)` 208, `sum(x*(1-d)*(1+t))` 409,
`sum(float8)` 64. That is a whole executor against bare loops, so not a ratio of
arithmetic; the ported accumulator is the fair partner (3.3).

- **24 bits with 8 bits of headroom work**, best as signed `i32`: a separate
  polarity costs more and buys only the longer interval. Polarity pays where
  NULL has to be told from zero or where the operation multiplies.
- **Byte planes** are the slowest money form and the most general: any number of
  digits (tested to 55 characters), any missing plane is free. On AVX2 the mask
  selection is emulated and they lose by far.
- **Correctness**: 281 `SUM(x)`, `SUM(x*y)` and joined-bag sums and 5 long
  columns equal PostgreSQL's text exactly, with NULL, cancellation, mixed scales
  and up to 55 characters.
- **Found by the comparison**: for untyped `numeric` the printed scale is the
  largest among the rows that were SUMMED, not of the column. It has to be kept
  per value (`shown`); a `numeric(p, s)` column has one scale and needs nothing.
- Refused: NaN and infinity (no coefficient). Not done: `AVG` and division, whose
  number of digits is a rule of its own.

## Withdrawn

- *A proven width makes `join_size` faster.* True for its last loop (138 to 48 ns
  at 256 positions), not for the call: that loop is 146 of 1,161 ns with 256 rows
  a side, 138 of 6,878 with 4 096, 138 of 100,629 with 65 536. The time is in
  counting the rows.
- *Hierarchical occupancy helps integer planes.* Only when almost nothing is set.
- *Separate polarity makes sums cheaper.* Two's complement with headroom is.
- *Mixed16 is never better than the better format.* False for sums; see
  `carry-lanes-probe.md`.

## Smallest useful change (proposal, not made)

`masked_sum_i32` in two 16-bit halves: exact for every `i32` and mask, and 2.3
times faster on AVX-512 from about 25 % selected on (0.076 against 0.15 to 0.18).
At 1 % it is slower (0.04 against 0.03) and on AVX2 it gains nothing, so it would
be the dense branch of the AVX-512 build only. Its consumer is mask-risc's
`MaskedSumI32`, the sum D-AED uses for decimals.

If D-AED needs more, the next step is a lane that LENDS `u8`, `u16` or 24-bit
values: the width of the memory is where the factor of 2 to 5 is.

Follow-up (2026-12-27): built in the library in another form, two values to a
64-bit lane, because the halves above made short slices and sparse masks slower.

## Per question of the brief

| | answer |
| --- | --- |
| adaptive storage | yes, the main gain; needs lent narrow lanes |
| adaptive execution | yes, chosen once per fold, hop or tile, never per value |
| adaptive accumulation | yes, already in `PmMac`; 24 bits in `i32` is the cheapest |
| adaptive observation | useful past 64 bits: compare without the number, print from limbs |
| factorized arithmetic | yes, from the second use of the rectangles on |
| sparse Cartesian exactness | yes, by row counts and the bag bound; support alone is wrong |

## Open

- `U32x16` has no `+=`, `|=` or `&` on NEON and wasm; the probe uses `+` and
  shifts instead.
- Times on NEON and wasm; histograms; distributions with heavy tails beyond the
  promoted tiles; incremental upkeep of rectangles and bounds.
- Whether a join's row counting itself can run on narrow counters.
- The literature part of the brief belongs to the research stream.
