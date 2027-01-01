## 2026-12-29 — FEAT: `hpc::audio::fargan`, Opus's neural speech renderer (branch claude/fargan)

Twenty features per 10 ms in, 16 kHz speech out. Reads Opus's weight file; the weights are not in the repository.
- Against Opus 02ba31e (AVX2, approximate reciprocal replaced by a division), each frame started from Opus's state: 8 bits 46.5 and 45.6 dB, 3,565 of 3,602 frames equal within 1e-6; 32 bits 66.6 and 67.0 dB. Against Opus as shipped 25.6 dB; its own scalar and AVX2 paths differ by 27.3 dB.
- 92 to 109 us per 10 ms frame on an AVX-512 host, one thread (Opus 54 on the same host), no allocation. Arm (emulated) and wasm differ from x86 by at most 8e-8 with 8-bit weights.
- Default pitch limit of 252 samples: lowered voices rang in 41 of 240 cases with Opus's range, in 0 with the limit.
- Unit tests use drawn weights within +-64 (Opus's AVX2 path adds pairs of products in 16 bits) and a fixture that Opus's C code made from them.
- Left out: a Codec9 path. It was as accurate as 8 bits and took twice the time (EXO-677).
- OPEN: `matmul_vec` for the four small `f32` layers rounds in another order than Opus; probably why 1 % of the frames differ (not isolated).

## 2027-01-01: a cello in `hpc::audio::bowed`

DECISION (operator: "oder du fügst ein Cello Modell in ndarray hinzu"). Branch
`claude/admiring-carson-q6gba7`, for strada-rs, whose third voice went down to 55 Hz on a
violin and only scratched.
- `ViolinPreset::cello()` plus the fields `tuning`, `size`, `weight`, `dull`, `shared`. For the
  violins they say what was fixed before; their output is unchanged bit for bit (hash over
  4.5 s of golden, earthy and golden_earth).
- MEASURED, string losses, 8 pitches, 0.8 to 2 times the flowing force: one slip a period in 17
  of 32 cases with the violin's losses, in 28 of 32 with `dull: 3`.
- MEASURED, open strings on the same bridge (`shared`) and a bridge that gives way 3.5 times
  more: 25 of 27 clean, before 23. Notes that an open string knows swing more (C3 0.7 to
  1.4 dB, G3 0.4 to 1.2, D4 0.4 to 1.1) and G3 rings 8 dB louder 0.3 s after the bow.
- The preset also has a little more grain (0.12, violin 0.10), for a stroke that is felt: 20 of 27
  clean within 10 %, the rest mostly a few small extra slips. At 0.14 it was 17.
- OPEN: body scaled by rule, not fitted to an instrument. `Player` and `Phrase` know only the violin.

## 2027-01-01: the body of a bowed string in blocks, as power sums

DECISION (operator: "try the power sums block version for the body"). `hpc/audio/bowed/body.rs`.
- A resonance left alone for n samples answers `c p^n x`. 32 samples are one product of a fixed
  matrix with the state, and the 32 pushes go in with another. Through 12 Chebyshev points a polynomial meets
  every `p^n` (modes up to 7 kHz), so the matrices have 12 rows. What the bridge feels of
  pushes within the block is one series for the whole body.
- It does not need the delay of the string, as was thought: the answer within a block is exact.
- MEASURED, wasm simd128 in node, one string, us per ms of sound: violin 59.8 to 35.8, cello 61.6
  to 41.4. Without all but one of nine lanes of the body it was 31.3 and 37.5, so little of it is left.
- MEASURED against samples in `f64`: at the bridge -113 dB or better, at the ears -74 or better (the
  turning of the resonances is straight within a millisecond).
- Blocks of 16 and 64 samples: 41.8 and 35.2 us for the violin.
- OPEN: now the string itself is the larger part, in `f64` and sample by sample.

## 2027-01-01: the body of a bowed string in `F32x16`

DECISION (operator: "It doesn't make sense to use F64 when you can't afford the cross product").
Branch `claude/admiring-carson-q6gba7`, for strada-rs, whose page plays three strings in wasm.
- The 131 resonances run in `F32x16` instead of `F64x8`. String, friction and filters stay `f64`.
- A low resonance has coefficients close to -2 and 1, so their distances from -2 and 1 are
  stored. Test: every resonance, struck once, stays within 1e-3 of its `f64` twin for 24,000 steps.
- MEASURED, strada-web in node (wasm simd128, one thread), times real time: the last act 1.24 to
  2.33, three strings 4.3 to 6.1. Output of 8 s at 196 Hz: difference 88 dB below the sound, same
  number of slips (1,623).
- Dead states are set to 0 every time the body turns: subnormals made a silent string many times slower.
- Output is no longer bit for bit the one before.
- REJECTED, calculated for a 270 Hz resonance: BF16 and 8-bit coefficients, 20 cents off and a
  rounding error as loud as the sound.

## 2026-12-29 — FEAT: `Blocks4`, products with 4-bit weights read in place

Branch `claude/awesome-planck-vmbcp5`. For ONNX `MatMulNBits` (lance-graph-onnx re-exports it).
- `matmul_blocks4_f32` keeps `a` in f32; `matmul_blocks4_i8` rounds it to 8 bits per block and sums with `dot4_u8_i8_add`. The matrix is never unpacked: a 64-byte load is 16 lanes of eight codes, read by shift and mask, no shuffle.
- ns per weight, AVX-512 VNNI, one core, best of 9 (`examples/blocks4_bench`), f32 / i8 / unpacking for `gemm_f32_wide`: one row of `a` 0.09 / 0.06 / 1.98, 16 rows 0.035 / 0.029 / 0.153, 64 rows 0.036 / 0.029 / 0.057.
- Parity `0x1700`: one digest over both products, every block size, partial lanes, blocks and tiles; the same on AVX-512, AVX2, AVX, v2, NEON, wasm and wasm scalar. Nightly not run here.
- Lanes are f32, so a sum rounds per step; `gemm_f32_wide` sums in f64. A 28-layer decoder differs from ONNX Runtime by at most 7e-5 on logits up to 22.
- OPEN: one thread.

## 2026-12-27 — RESEARCH: exact folds at the width they need (DYNAMIC-CARRY-01, -02)

Branch `ccr-a86d1f2f-015t11`, probe only: `examples/dynamic_width/`, `.claude/knowledge/dynamic-width-probe.md`.
- Exact sums and dots reach f32/f64 speed when the values are stored narrow: bytes 0.04 ns per value, 24-bit money 0.05 (f64 0.10, decimal128 0.44, PostgreSQL's accumulator ported 3.3; AVX-512).
- 281 decimal results equal PostgreSQL's NUMERIC text exactly.
- REJECTED, measured: a proven width in lance-graph's `join_size` (the loop is 0.1 to 13 % of the call); occupancy words over integer planes; separate polarity for sums.
- PROPOSED: the dense branch of `masked_sum_i32` in two 16-bit halves, 2.3 times faster on AVX-512, no gain on AVX2.

## 2026-12-27 — FEAT: `abakus::carry::Mixed16`, F16 or BF16 per element with one carry bit; PERF: `F16::load`

Branch `ccr-a86d1f2f-015t11`. Operator's idea from 2026-12-26. Measurements: `.claude/knowledge/carry-lanes-probe.md`.
- A mixed lane is as accurate as F16 where the values fit (8 times BF16 on weights) and as BF16 where they do not (F16 gives NaN there), measured on dot products. (Corrected the same day: a sum can beat both.) 0.23 ns per value in a dot product, F16 0.21, BF16 0.09.
- `F16::load` no longer multiplies f32 subnormals: 0.21 ns per value for any input, before up to 4.6.
- REJECTED, measured: i64 as f64 plus 10 carry bits. Exact, but a sum in two integer halves is 3 times faster, and the way back to i64 costs more than the product saves. The code stays in `examples/carry_lanes`.

## 2026-12-27: masked_sum_i32 adds dense words two values to a 64-bit lane (AVX-512)

DECISION (operator: "Both"): the dense words of `masked_sum_i32` go through
`PairSums` where AVX-512 is on. Same result for every `i32` and mask.

- Two values biased to unsigned share a 64-bit lane. One sum adds whole lanes
  (may wrap), one adds the high values; the low sum follows modulo 2^64. No
  interval to watch, one shift per 16 values.
- Per value, 65,536 values, before / after: 10 % 0.082 / 0.069, 20 % 0.152 /
  0.074, 50 % 0.156 / 0.070, 100 % 0.156 / 0.070. At 0.1 and 1 % unchanged.
- The switch from walking to summing is at 8 set bits per word there (16 before).
- REJECTED: two 16-bit halves in 32-bit lanes (the probe's form). Widening them
  at the end made slices up to 256 values and sparse masks slower.
- REJECTED on AVX2: the pair form was mostly slower (0.18 against 0.15 at 20 %),
  so every other backend keeps the old loop. Both are tested on every backend.

## 2026-12-26 — FEAT: `UnaryFn`, `ReduceFn`, `tensor_ops`: the ONNX element-wise, reduction and shape algebra

Branch `ccr-a86d1f2f-015t11`. Maths here, ONNX names and defaults in lance-graph-onnx. Operator rules: BF16/F16 are the main target and have to be bit-exact; f64 is not a run-time format; no materialized f32 copy (folding); reuse what exists.
- `hpc::unary`: 27 functions, one generic kernel over a register. BF16/F16 are read 16 at a time in place, evaluated in `F32x16`, rounded once. Only a block next to a rounding tie (BF16: about 1 element in 4,000) is evaluated again in `F64x8`. All 65,536 inputs of both types are correctly rounded for every function (exhaustive test). f32: within 6 ULP.
- AVX-512, one core, ns per element, BF16: simple functions 0.27, `Elu` 0.6, `Gelu` 1.7. `std` f64 `sinh`: 12.
- `hpc::reduce`: one fold per output, any axes, optional `UnaryFn` chain in front in the same register. A BF16 or F16 square is exact in f32; lanes are flushed to f64 every 64 steps; overflow and underflow fold again in f64. BF16 sum 0.30 ns per element.
- `hpc::tensor_ops`: tile, triangle, depth/space, gather/scatter, one-hot, nonzero, compress, arg_extreme, running_sum, zip_broadcast.
- Added for it: `U32x16` subtraction on NEON and wasm, `F64x8::from_bits` on nightly. The wasm f64 `mul_add` emulation is a call now, not inlined: rustc needed over 8.9 GB for the kernels, 2.4 GB after. Each function has one block loop per element type.
- Parity `0xE00`: one digest over every function, all BF16 and F16 values and 65,536 f32 values; the same on AVX-512, AVX2, AVX, v2, NEON, wasm, wasm scalar and nightly.
- `Shrink` and `ThresholdedRelu` give 0 for NaN, as ONNX defines them (found by the ONNX Runtime comparison in lance-graph).
- REJECTED: f64 lanes for everything (first draft; twice the registers for bits BF16 drops). Batch F16 casts per block: they save and restore MXCSR per call, 3x slower than converting in lanes.
- NOT REUSED: `linalg::activations_ext` GELU/Mish (its `erf` is off by up to 1.5e-7), `loss::log_sum_exp_row` (f32 rounding per step). `PowerSums`/ANOVA are integer; `ReduceFn` is the float counterpart of the same fold.
- NEXT: a mixed 16-bit lane in `hpc::abakus`: F16 where the value fits, BF16 where it overflows, one carry bit per lane saying which (the Codec9 carry, for the width of the exponent).
  Operator, same day: the same carry for i64 in f64 lanes. An f64 holds 53 bits and an i64 needs 63 plus the sign, so 10 carry bits per lane catch what overflows. Both are one design: a lane, and the carry that says how it is wider.

## 2026-12-26 — FEAT: `range_i32_via_to_mask`, an ordered predicate through an index lane

`index[i] < table.len() && lo <= table[index[i]] <= hi`, packed as a mask: the ordered sibling of `eq_u32_via_to_mask`. One inclusive range is every ordered comparison with a constant, so there is one word instead of five. An index that names no entry is in no range, so the complement is not "outside the range". Scalar for the same reason as its sibling (the address is data). Full overwrite, tail and surplus cleared.

Consumer: lance-graph Cypher, a `WHERE` on a node reached by a hop (D-CDF-3A). Today only equality can be read through a foreign key there.

Tests: row-at-a-time reference at 7 lengths and 8 ranges with a third of the indices out of range; empty table; short buffer. Parity `0xD41`.

## 2026-12-26 — PERF: `gemm_f32_wide` tuned, plus `matmul_f32_batched_wide` (after #469)

Branch `ccr-a86d1f2f-015t11`. Results are unchanged bit for bit; no threads, no heap.
- Working memory sits on a 64-byte boundary. Off it, every AVX-512 load spans two cache lines: up to 2x slower, depending on where the stack happened to be. It is also cleared once per call instead of once per panel.
- AVX-512 kernel 8 rows x 24 columns (was 6 x 16), panel depth 128 (was 256), narrower kernels for the last 8 or 16 columns.
- Against the f32 `matmul_f32_batched`, one core, AVX-512 (`examples/gemm_f32_wide_bench`): 1.3-1.6x on transformer-sized products, 0.4-1.1x on one row, 2-3x on attention-head products (32 to 64 wide). Peak f64 is about half of peak f32 on one core, so large products stay above 1x.
- REJECTED, measured: Rayon (operator: it defers folding; removed before the PR). `F64x8::from_array` / `[f32; 8]` chunks in place of slices: 2.2x instead of 1.4x. Larger blocks (KC 192/256, MC 512): no gain.
- OPEN: ONNX `MatMul` stays on the f32 product. On MiniLM, batch 8, the exact one costs 17-29 % of the whole model; folding the element-wise chains around it has to pay for that first.

## 2026-12-26 — FEAT: `simd::gemm_f32_wide`, the f32 matrix product with exact products

Branch `ccr-a86d1f2f-015t11`. For ONNX `Gemm` in lance-graph (maths here, ONNX names and rules there). Operator rule: keep all mantissa bits, `add_mul` instead of round trips, no `to_array`/heap where a strided read does.
- An f32 x f32 product is exact in f64, so only the f64 additions round and the result is narrowed once. Fused and unfused steps give the same number: bit-identical on every backend. Transposes and a broadcast bias are strided views; scratch is on the stack.
- ns per multiply-add against `matmul_f32_batched` (`examples/gemm_f32_wide_bench`, shared VM, two runs): AVX-512 1.1-2.3x, AVX2 0.9-3.3x. 2x is the lane-count floor when compute-bound. The first version was 1.5-4.2x: widening and broadcasting `a` inside the kernel loop was the cost, not the f64 sums.
- Disables red: narrowing the sum to f32 each step; reading `c` at `beta == 0`; ignoring the panel offset in the column path.
- Not changed: `backend::gemm_f32` and `matmul_f32_batched` still round in f32 at every step.
- FINDING, half precision: `simd_half::{BF16x16,F16x16}::fma` narrows after every step. 4096 ones sum to 256 (BF16) and 2048 (F16). Per element 0.21 / 4.87 ns, against 0.13 / 0.12 ns for `cast_*_to_f32_batch` + `add_mul_f32`. `to_f32x16` returns `[f32; 16]`, not a register. An F16 product is always exact in f32; a BF16 product is unless it leaves f32's exponent range. OPEN: `add_mul` for BF16/F16 into an f32 accumulator, widening in register.

## 2026-12-17 — FEAT: PRESENCE STRIDE patterns (`simd_presence`, EXO-489 DTR-CC-040)

Branch `claude/presence-stride-1797537000`. Operator ask: make "lane read with the presence plane that qualifies it, one AND in the same pass, no position list" a canonical pattern beside `simd_stride`, consumed by lance-graph's Quack, mask-risc and DR (`borrow_all_present`, `advance_lanes`), within lance-graph #2160 / #2332 / #2345.
- New `src/simd_presence.rs`, re-exported through `ndarray::simd`: `eq_u32_strided_to_mask_under`, `ternary_match_strided_to_mask_under`, `ternary_match_strided16_to_mask_under` (the gated twins the strided readers lacked; lance-graph capstone point 4), `presence_in_record` (a flag inside the record folded into a 16-byte ternary pattern) and `live_tiles` (live DR64/DR256 tiles of a plane, lazy).
- No new kernel: each live 64-row word delegates to the existing ungated strided reader for that word, then ANDs the gate; dead words are skipped. No ISA, no allocation. Bounds are checked up front for every record, read or skipped.
- Tests 7/7 (gated == ungated AND gate over strides 16..512, partial words, four gate densities; dead words not read; surplus words zeroed; bounds cover dead words; presence-in-record == field AND plane, wrong bit disagrees; live_tiles exact); doctests 6/6; clippy -D warnings; facet-stride guard clean. Disable: drop the final `&= gate` → 3 tests red.
- Motivation, measured in lance-graph scratch witness W-STR (64 Ki 512-byte records): strided read + gate costs 10–13 ns/row at 1 %, 50 % and 99 % presence alike, because the ungated reader reads every record; presence inside the record cost nothing extra. Not yet measured: the gated readers' timing.

## 2026-12-15 — PERF: Codec9 exact quotient, u64 integer branch (after #458, #459)

Branch `claude/codec9-u64-quotient-*` (operator ask; the commit missed #459's merge by six minutes).
- Past the f64 shortcut (|q| >= 2^27), `quantize_exact` uses `NearestRounding9::div_round_u64` when the exponent shift is 0..=40 (`mv << shift` fits u64), and `div_round` on u128 only beyond. Results bit-identical to #458 on 1 Mi values in [2^27, 2^40).
- Measured, encoder integer branch, 1 Mi values with |q| in [2^27, 2^40), 4 interleaved rounds against #458's build: 17.7–19.0 → 15.4–17.5 ns/value (mean 18.3 → 16.5). A bare u64 copy of the branch runs 11–13; the rest is the encoder's fixed cost (the f64 attempt, the call). Typical data never reaches the branch: 0 of 1 Mi values in [-1, 1) at scale 1/255.
- No exact half reaches either integer branch: a tie needs `ms * (2k + 1) = mv * 2^(shift + 1)`, so shift <= 22, and then |q| <= 2^23 < 2^27. `div_round_u64`'s tie rule is therefore guarded directly (`div_round_u64_is_div_round`: 200 000 random operands, constructed halves, extremes, both modes); `wide_quotients_round_exactly_on_both_integer_branches` covers 100 000 quotients 2^27..2^61 on both branches.
- Red checks: truncating in the u64 branch → the wide test and #458's `encode_is_the_nearest_integer_to_the_exact_quotient` red; TiesEven ties-down in `div_round_u64` → `div_round_u64_is_div_round` red (encoder tests stay green, as the bound says they must).

## 2026-12-15 — TESTS: two independent guards on the exact Codec9 quotient (after #458)

Branch `claude/codec9-exact-quotient` (#459). It first carried its own fix (an all-integer `div_round` quotient, 12.6 vs 7.8 ns/value); #458 landed the same fix with an f64 fast path below 2^27, so #459 now keeps #458's encoder unchanged and adds only tests.
- `a_quotient_just_past_a_half_is_not_rounded_as_a_tie`: the measured weight `0xbd7d2000` over `0x394542a1` encodes to -329 in both tie modes; exact ties (-82.125 / 0.25 = -328.5) still follow TiesEven / TiesAway.
- `checked_encode_rounds_the_exact_quotient_once`: 200 000 constructed near-ties f32((k + 1/2) * s), exact ties included, against an independent exact-rational reference (`2 * num` vs `(2k + 1) * den`); can-fire asserted (the f32 quotient disagrees on part of the corpus). Red on the old f32 encoder, green on #458's.
- Also restores the `ADD_MUL` entry heading below, which the #458 entry's edit dropped.

## 2026-12-15 — FIX: Codec9 encode rounds the exact quotient once (no f32 double rounding)

Branch `claude/codec9-exact-single-rounding`. Found in lance-graph's face-bundle probes (EXO-631): `encode_with_scale` / `encode_checked_with_scale` computed `R::round(value / scale)` in f32, i.e. two roundings. An f32 quotient can land exactly on a half the true quotient is not on: a real weight (MediaPipe detector op 143, out 25, in 72, scale max|w|/511) has exact quotient -328.500008 and f32 quotient -328.5, so `TiesEven` gave -328 instead of -329; at W10 that moved 1754–3906 accumulators in one channel.
- Fix: `quantize_exact::<R>` rounds the exact rational once. Below 2^27 the f64 quotient (`NearestRounding9::round_f64`, new trait method; the trait is sealed via `Rounding`) provably decides the same integer (doc comment carries the bound); past 2^27 the exact integer path `Rounding::div_round` on the f32 mantissas runs. Both encoders (lane, checked) and the batch form go through it. Behaviour is unchanged except where the old result was a double-rounding error.
- Tests (codec9 lib 17/17; add_pm 12, mul_pm 11, add_mul_pm 17; doctests; clippy -D warnings): the real-weight regression; 200 000 random pairs (both tie rules, quotients to 2^40) checked by an independent integer nearest-test; constructed false ties past 2^27. Before the fix the regression and the sweep fail. Disables: floor instead of `div_round` on the exact path → red; f64 path for every quotient → red (constructed ties); exact path everywhere → green (the paths agree).
- Not changed: Codec8 encodes the same way (`value / scale` in f32 then round); same hazard, out of scope here.

## 2026-12-05 — RESULT: ADD_MUL (EXO-535, after #445)

Element-wise exact MAC: `abakus::pm::{PmMac, PmMacWide, PmMacSum, MAC_STEPS}`, plus `PmDivisor`. The
widening is three same-width reinterprets in src/simd.rs (ReinterpretBits pattern, no backend file);
products read as u16 then u32 lanes, no convert/shuffle/byte planes. Strategy probe examples/add_mul:
A signed i32 6.2–6.4 / 16–21 ns per step (v4/v3), B PmMac 6.6–6.9 / 20–22, C sign-magnitude u32
12.7 / 72–84, D positional tallies 10.7 / 28–30, E scalar 43 / 570–610; all exact. B kept: 2× bound,
i64 cancellation, no sign mask. PmDivisor (cold reciprocal) measured no faster than a run-time
divisor; the 2× is compile-time folding. tests/add_mul_pm.rs 12/12 on every arm (wasm: 3
should_panic ignored); disables F1–F8 red (F5 needed a one-sided test).

## 2026-12-05 — RESULT: EXO-537 Gate 0 + Gate 2 (Codec10/11 exact product)

Branch `claude/codec-wide-probe`, probe `examples/codec_wide`, note `.claude/knowledge/codec-wide-gate0-gate2.md`.
- Gate 0: the asymmetric ranges lose NEG closure and the never-touched code. The symmetric ranges keep the polarity laws (`lift_odd` / `lift_even` / `lift_xor`, additive, order), but not the width-dependent contracts: `PmProduct` holds an exact product in two bytes, and 511 × 511 needs 18 bits, so the product, sum and MAC carriers need wider forms. The choice is the operator's.
- Gate 2: the split crosswise product is exact on every pair of magnitudes in 0..=511 (Codec10) and 0..=1023 (Codec11), i.e. the symmetric ranges; the asymmetric endpoints +512 / +1024 are not tested but 2.0–5.6× native `u16` on AVX-512 and 5.5–18× on AVX2 (arms interleaved per sample). REFUSED as the compute form; it stays open as a storage form if bandwidth-bound (80/88 B vs 136 B), unmeasured.
- Disables W1–W5 are red.

## 2026-12-05 — RESULT: carry-density sweep (EXO-535 §11 item 5)

Branch `claude/codec9-carry-density`, probe `examples/carry_density`.
- Sparse carry escalation (`add_pm` lanes, escape per carried lane) never beats the dense `PmMac` fold. The gap is 2.8–3.5× at zero carries and 6–10× at a 46 % lane-carry rate, on AVX-512 and AVX2.
- The sparse arm is REFUSED for sum folds. Use `PmMac` / `PmMacWide`.
- Disables C1–C4 are red. Detail: closure matrix §14.

## 2026-12-05 — RESULT: vector div_pm / rem_pm (EXO-535 §11 item 2)

Branch `claude/codec9-vector-div`.
- k = 1 and `rem_pm` read each lane's `⌈2^16/d⌉` with `lut_u8`, one table read per position (simd_stride), and share `PmDivisor`'s `mul_high` body.
- k > 1 uses an exact f32 floor quotient.
- AVX2 `I32x16::cast_f32` is vectorized.
- 17/17 on all eight realizations. 13 disables red; one disable was green, its mask could never fire, so the mask was removed.
- div: 558–630 → 74–81 ns/64 (AVX-512), 551–569 → 71.5 (AVX2). rem: 164 → 112 (AVX-512), 130–157 → 57.5 (AVX2).
- The f32 path is faster on AVX-512 (rem 38–41) but regresses rem on AVX2 (168), so the table is kept for k = 1. Detail: closure matrix §13.

## 2026-12-05 — RESULT: D-CODEC9-CLOSURE-0 second pass, the order law and the rest of P × M

`cmp_pm` (sign-magnitude order like IEEE: negatives reversed; never touched unordered), `min_pm`/
`max_pm` (never touched ignored, maximumNumber), `clamp_pm`, `abs_pm`, `relu_pm`, `square_pm`,
`shr_pm::<R>`, `avg_pm::<R>`, `rem_pm`, `div_const_pm::<R>`, `sum_pm`. Rounding mode read from Codec8's
`div_round`; zero result always +0. tests/mul_pm.rs 17/17 on v4, v3, avx, v2, aarch64-qemu, wasm,
wasm-scalar; disables E1–E10 red. Defect caught by the div_const vs div_pm cross-check: divisor
(0, negative) is never touched, not +0. Remaining gap: u16→i32 widening for element-wise MAC.

## 2026-12-05 — RESULT: D-CODEC9-CLOSURE-0 (EXO-535), polarity laws + mul_pm + div_pm

Branch `claude/codec9-closure-mul-pm`. Doc `.claude/knowledge/codec9-closure-matrix.md`.
DECISION: P × M arithmetic is a native U8 kernel on the magnitudes plus one polarity law
(`abakus::pm`): additive (`add_pm`, existing), odd (`lift_odd` = LUT9's presence rule for any
kernel), even (`lift_even`), xor (`lift_xor`; never touched absorbs, zero → +0, >255 carry with the
exact 16-bit result in two byte planes). `mul_pm` = xor over U16 widen+mullo; `div_pm<R>` = xor over
Codec8's `Rounding::div_round` (k = 1..=257 numerator scale; by-zero mask; Floor on a magnitude is
truncation toward zero). No new SIMD primitive. tests/mul_pm.rs 8/8 on v4, v3, avx, v2, aarch64-qemu;
disables D1–D8 red. mul_pm 12.6–14.8 ns/64 (v4), 12.0–17.2 (v3); div_pm 551–630 (per-lane u128 div).
REFUSED: P×M weight form for the NNUE affine layers (EXO-536 data: all i8 weights in ±127, activations
0..127, u8×i8 already exact); P×M for the HalfKA FT (|w| to 1294); a `Pm32` on `U8x32` (x86-only);
byte-move ops as arithmetic. Verified: lance-graph-turbovec bridge does not resolve against
turbovec@4be433d (`ndarray-simd` feature gone) — #1847 W5, lance-graph's.
Loose ends: order law (cmp/min/max/clamp); u16→i32 widening word for element-wise MAC; vector div for
k = 1 (mul_high + remainder); avg_pm; B-scan → ReinterpretBits (U6); carry-density sweep.
Agent runs: Haiku substrate-mapper ×2 (SIMD type surface, u9/u64x64 examples): 4 items re-read
(`from_u8x64_lo/hi`, `pack_saturate_u8`, `mullo` lines; `lut9` simd_stride.rs:87), 0 wrong.
Haiku harvest-scout ×2 (add_mul/dot/div; turbovec in LG+ndarray): 3 items re-read (simd_runtime
add_mul f32/f64 only; bridge Cargo.toml:31; lib.rs:116-117), 0 wrong; both CAPPED, not used for absence.
Sonnet drafter ×1 (closure-matrix doc): reviewed before commit.

## 2026-11-17 — RESULT: Mandelbrot AVX-512 gap closed without a library change

Inner loops of ndarray and wide8 are instruction-identical on v4 (llvm-objdump). The 9% gap was the bench
arm's per-lane saturating `f64 as u32` (≈40 scalar insns per block). Replaced by exact `(count + 2^52)
.to_bits()` + `as_chunks_mut::<8>()` — existing facade methods only. v4, 1 thread: ndarray 149–154 ms vs
wide8 152–157, pulp 155–156 (was 168–175). v3 still behind (bitmask pack/expand around select, unchanged).

## 2026-11-17 — FIXED: AVX2 F64x8::reduce_min/max regression (restore master's array fold)

Operator hint: the simd_ops shapes (add_mul, as_chunks) are the way. Master's reduce body was already that
shape (iterator fold over the fixed lane array); restored it. Probe: 4.03 → 2.0 ns, 27 → 21 insns, same as
before PR #435; fingerprint and IEEE digest unchanged; lane_masks NaN-compat tests 9/9 on v3 and avx; lib
2692 (v3); guard clean. WORKING RULE: write ops as fixed-size-array expressions and read the disassembly
first; intrinsics only where the compiler demonstrably did not vectorize.

## 2026-11-17 — RESULT: PR #435 before/after per method, llvm-objdump + timing (doc § 7)

v4: 30/30 probe symbols disassemble identically before/after — the PR changed no AVX-512 code; timing noise
on this host is ±20% (controls). v3: LLVM had ALREADY vectorized master's lane loops (simd_le = 9 insns, 0
scalar FP); sqrt/round/floor/abs/saturating are byte-identical before/after; compares are now 3 insns longer
(vpxor + 2× vpcmpgtq via to_bitmask). REGRESSION (mine): AVX2 `F64x8::reduce_min/max` 2.15 → 4.03 ns (1.9×
slower; NaN-ignoring blend tree vs LLVM's vminsd chain). Real AVX2 gains: `U8x64::mask_blend` 10.0×
(377 → 30 insns, 65 branches → 0), `F32x16` compare+select 2.4× (80 → 26), `F32x16::reduce_min/max` 1.6×.
First harness was wrong (0.3 ns: out-pointer calls optimized away) — fixed with black_box on every output.
OPEN, operator decision: restore master's bodies where the PR is neutral or worse (the f64 reductions for
certain) — master's bodies are lane loops, which FACET STRIDE R2 forbids as a shape, so rule and measurement
disagree here.

## 2026-11-17 — RESULT: Mandelbrot wide / pulp / ndarray, v4 and v3 (doc § 6 of simd-crate-comparison-wide-pulp)

Single-thread medians, ms (3200², median of 15): v4 — wide8 156, pulp 155, ndarray 170, wide(f64x4) 231,
autovect 355, scalar 639. v3 — wide8 152, pulp 160 (runs AVX-512 by runtime dispatch), ndarray 199 (229
before PR #435), wide 214. P1, P2, P4 hold. P3 FAILED (kill condition): pre-PR ndarray was 1.4×, not ≥ 2×,
behind — LLVM had already vectorized most of the scalar compare loop. F1/F2 gain on v3: 13%.
Remaining gaps, read from the hot-loop disassembly: v3 = pack/expand of the public bitmask around `select`
(cost of keeping `F64Mask8(pub u8)`); v4 = lane-by-lane f64→u32 count conversion in the bench arm, since the
facade has no vector F64x8→integer conversion (not measured in isolation). The fork did not compile as
merged (pulp 0.23 unpublished; wide/pulp renames) — fixed in mandelbrot-simd `ccf4b81`.

## 2026-11-17 — IEEE bit-exact gate in CI: parity group 26 `check_ieee_bit_exact` + `IEEE_GOLDEN`

`crates/simd-masking-parity` gains one check group, so every existing realization row of
`.github/workflows/simd-matrix.yaml` runs it (no new job). Per lane vs the scalar IEEE op: + - * /, sqrt,
single-rounded mul_add, round (ties-even), floor, abs, copysign, recip, six compares, is_nan/is_finite/
is_infinite, simd_min/max, on F32x16, F64x8, F32x8, F64x4 (600 rounds each: specials + random bit patterns
incl. subnormals/NaN/Inf), plus slice add_mul_f32/f64 at 10 remainder lengths. All results fold into an
FNV-1a digest that must equal `IEEE_GOLDEN = 0xEE52_C9E7_819D_32C3`.
Measured: identical digest printed on native v4, pinned v3, avx-qemu, v2-qemu, neon-qemu and nightly;
wasm, wasm-scalar, wasm-relaxed return rc=0 (they compare against the same constant). Disable run: F32x16::
recip → vrcp14 gives code 0xC00A (exit 1). Not pinned, by IEEE or by pre-existing behaviour (documented in
the group's comment): NaN sign/payload (canonicalized); min/max of +0 vs -0; min/max with a NaN operand on
the 512-bit types (AVX-512 = raw vminps, others ignore NaN — master behaviour, untouched); reductions
(summation order). The parity crate has 4 pre-existing clippy hits (same count before this change; not CI-
gated); none in the new section.

## 2026-11-17 — LEARNED from the reference code (operator pointed at BF16x16, F16/F32 + add_mul, as_chunks)

Read-only study; nothing in these files was changed. I had mislabelled them as "debt" (plan F8, now withdrawn).
- `BF16x16` (simd_avx512.rs): bf16 is a STORAGE format. Widening bf16→f32 is lossless (a shift); the one
  lossy step, f32→bf16, has exactly one definition (Intel SDM RNE) and the AVX-512-F software path is
  certified byte-identical to `_mm512_cvtneps_pbh` on every input, so every CPU gives the same bits. The
  older truncating `f32_to_bf16_scalar` was LEFT IN PLACE for its callers; the new rule got a new name.
- `add_mul_f32/f64` (simd_ops.rs, simd_runtime/add_mul.rs): compute stays in the wide format; each lane is
  ONE IEEE rounding (hardware FMA, or the exact software FMA of simd_fma where there is none), and the tail
  uses the same single-rounded op, so body and tail and every arm agree bit for bit. No narrowing between ops.
- `as_chunks::<N>()` (simd_soa.rs, hpc/renderer.rs, hpc/statistics.rs): a chunk is a `&[T; N]` — a pointer
  cast, no copy, no index arithmetic — handed to `from_array(*chunk)`; the remainder is a separate slice.
Pattern: widen once at the edge, compute exactly in the wide type, narrow once at the other edge with one
certified rounding; a software fallback is only acceptable if it is bit-identical to the hardware form and a
test proves it; existing behaviour is never altered — a new semantics gets a new name.
Checked this branch's additions against it: all are bit-exact and arm-identical by test. One thing to know,
not changed: on AVX2 a compare result is packed to the public bitmask and re-expanded by `select` (lossless,
but a pack/expand per use) — that is the cost of keeping `F64Mask8(pub u8)` unchanged.

## 2026-11-17 — RULE (operator): every facade method is IEEE bit-exact, identical on every CPU; no round trips

"Every method MUST be ieee bit exact. Any round trip must be prevented by all means. Mantissa bit must be
preserved." Applied: `recip_approx` removed from all arms (it returned arm-dependent bits). Audit of the
rest of this branch's additions: compares/masks, copysign, recip, sqrt, round, floor, mul_add (FMA3, or the
exact scalar FMA on AVX-without-FMA), mul_widen_even/mul_high (integer exact), load/store_partial (bit
copies) — all bit-exact and arm-identical by the parity tests. Pre-existing (master, untouched): AVX-512
F32x16/F64x8 simd_min/max use raw vminps (NaN → second operand) while AVX2/scalar use f32::min; nightly
reduce_* all-NaN → NaN. Plan F12 (fast/exact split) rejected.

## 2026-11-17 — CORRECTION: simd-fruits breaking changes reverted (operator: "absolutely unacceptable")

Two breaks had shipped on PR #435 and are removed:
1. AVX2 `F32Mask16(pub u16)` / `F64Mask8(pub u8)` had become private lane-mask pairs → restored byte-for-
   byte (struct lines identical to master); `hpc/splat3d/raster.rs` reverted to master. The speedup stays:
   compares = per-half `vcmpp*` packed with `vmovmskp*` (`from_halves`), `select` = `from_bitmask` +
   `vblendvp*`; operators/any/all/none come from `impl_bitmask_mask_api!` (additive).
2. AVX2 `simd_min/max` had switched to vminps NaN rule → restored `f32::min` semantics: `F32x8/F64x4`
   simd_min/max = `vminp*` + `cmpunord(other)` blend of `self`; reduce_* = NaN-ignoring tree, all-NaN →
   ±INFINITY (= master's `fold(INFINITY, f32::min)`).
Evidence: every `pub fn/struct/type/use/mod/const` line of master exists unchanged on the branch (14 files,
0 missing); new compat tests `nan_min_max_reduce_*` in tests/simd_lane_masks.rs (disable run: drop the NaN
blend → both red); lib 2743 (v4) / 2692 (v3); all 5 parity test files on v4, v3, avx, v2, aarch64-qemu,
nightly; masking-parity 6 arms PASS; clippy/guard/gen-check/no-std clean. Nightly backend left exactly as
on master (its all-NaN reduce returns NaN — pre-existing, test exempts only that case on nightly).
RULE (recorded in plan F2): this plan is additions-only — no existing public field, signature or result
changes. Residual, not a break: new inherent methods (e.g. `is_nan`, `any`) take precedence over a
downstream trait method of the same name on these types.

## 2026-11-17 — LANDED: simd-fruits F4 (masked tail load/store) — P0 F1/F2 + P1 F4–F7 complete

`load_partial(&[T])` / `store_partial(&mut [T])` on F32x16, F64x8, F32x8, F64x4, U8x64, I32x16, U32x16
(src/simd_partial.rs, one Sonnet worker). AVX-512: maskz_loadu / mask_storeu with k = low-n bits (BW for
U8x64); AVX 256-bit floats: vmaskmovps/pd; everything else: one memcpy into a zeroed buffer + full load.
tests/simd_partial.rs 3/3 on v4, v3, avx, v2, aarch64-qemu, nightly (every tail length 0..=LANES+1,
store writes nothing outside the window). Disable run (mask16 enables lane n) → SIGSEGV on the empty-
slice case: with the correct mask the dangling pointer of an empty slice is never dereferenced — direct
evidence that masked-off lanes are not accessed (the fault-safety property). Sonnet card: 1 run, 0 defects.
Local gate list now also: `cargo test --no-run --no-default-features` (RUSTFLAGS=-Dwarnings) and
`python3 tools/gen_ternlog_bodies.py --check`.

## 2026-11-17 — LANDED: simd-fruits F7 + CI fix (AVX2 U8x64 burn-down; D-ADD-PM loose end closed)

AVX2 `U8x64::saturating_add/sub` are two `U8x32` vpaddusb/vpsubusb halves; `mask_blend(u64)` expands
the bits to MSB byte masks with a SWAR multiply (bits*0x0101.. & 0x8040201008040201, +0x7F | ., &0x80..)
— no shuffle, no table — then two vpblendvb. Measured D-ADD-PM, pinned v3, best of 50, same host:
add_pm 285.6 → 48.6 ns / 64 lanes (5.9×), sub_pm 289.6 → 52.1 ns; decode path 133–135 ns both runs, so
add_pm on AVX2 now beats decode 2.7× (was 0.47×). tests/simd_u8x64_blend.rs 3/3 + add_pm 11/11 on v4,
v3, avx, v2. Sonnet card: 1 run, 0 defects.
CI fix in the same commit (red since F1 on PR #435, caught by CI, not by my local gates): (1) no-std
builds left `impl_bitmask_mask_api` unused under -D warnings → module gated on `std`, lint allowed;
(2) appended code after `// GEN-TERNLOG-END` in simd_avx2.rs = generator drift → moved above BEGIN.
LESSON: add `cargo check --no-default-features` and `python3 tools/gen_ternlog_bodies.py --check` to
the local gate list for any simd_*.rs change.

## 2026-11-17 — LANDED: simd-fruits F6 (widening / high-half multiply)

`U32x16::mul_widen_even -> U64x8` (vpmuludq; AVX2 2×256 / AVX 4×128 SSE2; NEON vmovn+vmull;
wasm and-mask + i64x2_mul; nightly transmute+mask), `U16x32::mul_high` / `I16x32::mul_high`
(vpmulhuw/vpmulhw; NEON I16x32 vmull+vshrn written by orchestrator). tests/simd_widen_mul.rs
3/3 on v4, v3, avx, v2, aarch64-qemu, nightly; disable (AVX2 epu16→epi16) red. IFMA mul52 deferred
(plan note). Sonnet card: 5 runs, 0 code defects; 1 brief defect (mine): NEON I16x32 is a NEON
polyfill, not scalar — orchestrator added it.

## 2026-11-17 — LANDED: simd-fruits F1+F2+F3 and F5 (branch claude/practical-newton-u8lir8, PR #435)

- F1+F2+F3 (orchestrator-written): full F32x8/F64x4 API with F32Mask8/F64Mask4 lane masks on every
  stable arm; AVX2 F32Mask16/F64Mask8 are now pairs of lane masks, so the F32x16/F64x8 scalar
  compare/select/min/max/sqrt/round/floor loops are gone; every mask gets from_bitmask/any/all/none
  and & | ^ !. AVX2 simd_min/max NaN rule now matches AVX-512 (vminps).
- F5 (Sonnet-drafted, one worker per backend file): is_nan/is_finite/is_infinite/copysign/recip/
  recip_approx on F32x16/F64x8/F32x8/F64x4. Measured recip_approx worst relative error (f32 sweep):
  AVX-512 3.96e-5 (vrcp14), AVX2/AVX 2.99e-4 (vrcpps), exact arms 4.3e-8.
- Evidence: tests/simd_lane_masks.rs 7/7 and tests/simd_float_classify.rs 3/3 on native(v4), v3, avx,
  v2, aarch64-qemu and nightly-simd; disable runs red (AVX2 to_bitmask shift; copysign imm 0xE4);
  lib 2743 (v4) / 2692 (v3) passed; masking-parity all 6 arms PASS; clippy/fmt/guard clean.

Sonnet card log (F5 wave): 5 runs (avx512, avx2, scalar, neon, wasm), all code compiled first try on
every arm and passed parity; items wrong: 0 code, 1 report claim (scalar worker said F32Mask16/
F64Mask8 have no to_bitmask — they do, simd_scalar.rs:1433), doctests in scalar+neon read mask `.0`
(representation-dependent) — orchestrator switched 9 to to_bitmask(). Nightly backend F5 + the
missing F64x4::from_bits added by the orchestrator.

## 2026-11-17 — PLAN: `.claude/plans/simd-fruits-integration-v1.md` (wide/pulp ideas ranked by signal, AVX-512 first)

P0 = F1 finish `F32x8`/`F64x4` (compares, min/max, mul_add) on every stable arm (also
removes the AVX2 `F64x8` scalar compares) · F2 masks that match each tier (vector on
AVX2, kmask on AVX-512) · F3 mask any/all/none. P1 = F4 masked tails, F5 float classification
and recip, F6 widening/high multiply, F7 AVX2 integer burn-down (U8x64 first, D-ADD-PM
witness). P2 = F8 bf16 debt, F9 FP16 probe, F10 kernel-level `with_tier` dispatch. Open:
the F2 mask field becoming private, the F10 scope, and cargo permission for the witnesses.

## 2026-11-17 — INVENTORY: ndarray::simd vs wide 1.7.1 vs pulp 0.23 (doc: `.claude/knowledge/simd-crate-comparison-wide-pulp-2026-11-17.md`)

Feature matrix, 10 tech-debt items, an ideas-to-steal table. Headline debt, read
from source: AVX2 `F64x8::simd_le` and `F64Mask8::select` are scalar loops
(`simd_avx2.rs:982`, `:1153`). The root cause is the one-shape `u8` mask. pulp makes the
mask an associated type that differs per tier (vector on V3, `b8` on V4); wide makes it
the vector type. `F64x4` has no compares on any stable arm, and `F64Mask4` exists
only in `simd_nightly/masks.rs:148`, so the backends offer different APIs.

Mandelbrot bench prepared on `AdaWorldAPI/mandelbrot-simd` branch
`claude/practical-newton-u8lir8` (local, uncommitted: stable toolchain, `ndarray` and
`wide8` arms, pulp `x86-v4`, in-process timer). NOT RUN: `cargo build` there was denied
by the permission classifier. Predictions P1–P4 are pre-registered in the doc.

Haiku card log (substrate-mapper, 6 units; orchestrator re-ran counts):
| unit | runs | checked | wrong | missed |
|---|---|---|---|---|
| wide traits | 1 | trait/method counts read via its own map | 0 | 0 |
| wide per-type | 1 | brief pattern missed `pub(crate)`; card self-corrected the pattern; hand-tallied table not used | 0 | 0 |
| pulp core | 1 | 2 items Read (`first_true_m64s` :819, `select_u64s` :1447) | 1 (trait line 607 vs 608) | 0 |
| pulp backends | 1 | 4 counts re-run (v1 109, v3 215, v4 370, aarch64 138) | 0 | 0 |
| ndarray facade | 2 (1st BRIEF-INCOMPLETE) | 22 structs, 291 fns re-run | 0 | 0 |
| ndarray extras | 2 (1st BRIEF-INCOMPLETE) | 5 counts re-run | 0 | 0 |
Two briefs came back BRIEF-INCOMPLETE because they gave no caller space. The next brief must state `caller space: none` explicitly.

Loose ends: run the bench (needs permission), objdump get_count per arm per tier,
then decide on TD 1–3 (tier-native mask + F64x4 compares).

## 2026-11-15 — RESULT: D-ADD-PM, Codec9 `P × M` lanes added in place

`examples/add_pm/` + `tests/add_pm.rs`; doc `.claude/knowledge/add-pm-probe.md`.
Sign-magnitude addition of DR512 lanes on the `U8x64` facade, no decode:
untouched is the identity (no blend needed: the never-touched code is a zero
magnitude), a touched zero is +0, same-polarity sums past 255 return in a
carry mask. All 512 × 512 pairs exact against an i32 oracle (65,280 = 2 × 32,640 carry
pairs), bit-identical to the decode path, associative off the carry lanes,
and a carry-escaped fold is exact. Disables D1–D4 each red. Cost per 64
lanes: AVX-512 11.9 ns vs 89.7 ns decode; AVX2 285 ns vs 134 ns, because the
AVX2 `U8x64` `mask_blend` / `saturating_add` / `saturating_sub` are scalar
loops (facet-stride burn-down). Verdict ADOPT-LAB; nothing added to `codec9`
or the facade. Loose ends: the AVX2 burn-down, the lance-graph end-to-end
fold, subtraction.

## 2026-11-14 — RESULT: bit-plane and Abakus refresh (pre-registered below)

Six refresh variants interleaved per sample (rotated order), median of 31 x
2,000, three runs per tier. AVX-512 run 2 was disturbed (half and full rows
inflated in every column); runs 1 and 3 quoted. ns per tile:

| tier | tile | set bits | walk x1 (I32x16) | planes U64x8 | Abakus U64x8 |
|---|---|---|---|---|---|
| AVX-512 | empty | 0 | 36.2 to 36.6 | 2,110 to 2,130 | 2,118 to 2,513 |
| | 1/64 | 54 | 70.0 to 72.2 | 2,064 to 2,110 | 2,119 to 2,421 |
| | 1/2 | 2,027 | 1,584 to 1,624 | 2,127 to 2,187 | 2,177 to 2,775 |
| | 3/4 | 3,138 | 2,294 to 2,309 | 2,091 to 2,107 | 2,119 to 2,474 |
| | full | 4,096 | 2,780 to 3,262 | 2,115 to 2,521 | 2,485 to 2,605 |
| AVX2 | 1/2 | 2,027 | 1,694 to 2,568 | 6,135 to 8,454 | 4,693 to 6,271 |
| | full | 4,096 | 3,286 to 3,401 | 6,088 to 6,542 | 4,678 to 4,954 |

- R1 exact: holds. Every single cell, empty, full, 200 random tiles, the
  extreme uniform weights incl. negative and -1. Disables, each red: sign
  plane added instead of subtracted (1 test), Abakus drops the sixteens
  column (2), Abakus keeps the carry in its own column (2), planes skip the
  upper 8 lanes (1).
- R2 density-independent within 10%: holds on AVX-512 (empty 2,110 to 2,130,
  full 2,115 to 2,521 incl. the disturbed run) and AVX2.
- R3 planes below 1,000 ns at half density: FAILED, kill hit. Planes are
  2,127 to 2,187 ns, slower than the walk (0.74x to 0.85x).
- R4 planes lose at 1/64: holds, by about 30x.
- R5 Abakus no faster than planes on AVX-512: holds (0.79x to 1.00x).
- R6 Abakus faster than planes on AVX2: holds, 1.30x to 1.46x, every density.

Crossover on AVX-512: planes beat the walk from about 3/4 density
(3/4: 1.10x; full: 1.29x to 1.31x in the undisturbed runs). On AVX2 the walk
wins at every density (planes 0.01x to 0.55x of the walk's speed).

Why the planes cost what they cost (arithmetic, not measured per port): the
work is fixed at 16 planes x 64 words x 2 vectors = 2,048 `U64x8`
and+popcnt+add per refresh, i.e. all 4,096 cells x 16 lanes x 16 bits are
touched whether set or not; the walk touches one 32-byte row per SET bit.
The planes only pay off where most cells are set.

Decision: keep both in the lab as measured alternatives. The walk stays the
reference refresh below about 3/4 density; on AVX-512 a dense tile could
switch to planes, which is a measured dispatch, not a replacement. The
Abakus counter is the better form wherever the vector popcount is emulated.

## 2026-11-14 — PRE-REGISTRATION: D-U64X64-NNUE-1, bit-plane refresh (per-bit addressing)

Instead of walking set bits and gathering weight rows, transpose the weights
into bit planes: `plane[b][k][j]` is a `u64` whose bit `r` is bit `b` of
`w[k][r][j]` (two's complement `i16`, `b < 16`). Then
`h[j] = bias[j] + Σ_{b<15} 2^b·n[b][j] − 2^15·n[15][j]`, with
`n[b][j] = Σ_k popcount(tile[k] & plane[b][k][j])`. The tile bit is read in
place as the address; no row is gathered. Planes are 131,072 B, the same
bytes as the weights, transposed once per weight set (not timed).

Routes, both over `U64x8` (8 output lanes `j` per vector), no zero-word skip,
so the cost is independent of density:
- G-P1 `nnue_refresh_planes`: `n += popcnt(splat(tile[k]) & plane)`.
- G-P2 `nnue_refresh_abakus`: the Abakus column counter. Masks are added
  into carry-save columns ones/twos/fours/eights/sixteens with the full-adder
  law (`ternlog` 0x96 sum, 0xE8 carry: the carry moves to the adjacent
  column), Harley-Seal over groups of 16 words; one popcount per column
  at the end instead of one per word.

Predictions:
- R1 exact: both equal the per-cell oracle on every corpus (incl. weights
  with the sign bit set, i.e. negative weights).
- R2 G-P1 time is density-independent within 10% (empty vs full).
- R3 AVX-512 (vpopcntdq): G-P1 half tile below 1,000 ns, faster than the
  gather walk x1 (1,560 ns). Kill: G-P1 slower than x1 at half density.
- R4 crossover: G-P1 loses to x1 at density 1/64 (54 set bits, ~60 ns).
- R5 AVX-512: G-P2 no faster than G-P1 (vpopcntq is one instruction, so
  saving popcounts buys nothing).
- R6 AVX2 tier (config-v3, `U64x8::popcnt` is 8 scalar `count_ones`): G-P2
  faster than G-P1. Kill: G-P2 slower than G-P1 on AVX2.

## 2026-11-14 — RESULT: multi-accumulator refresh (pre-registered below) — hypothesis FALSIFIED

Same bench, four refresh variants interleaved per sample with a rotated
order, AVX-512, three runs (ns per tile, median of 31 x 2,000):

| tile | set bits | x1 | x2 | x4 |
|---|---|---|---|---|
| empty | 0 | 18.3 to 19.1 | 49.8 to 64.9 | 66.1 to 68.5 |
| 1/2 | 2,027 | 1,559 to 1,562 | 1,616 to 1,620 | 2,510 to 2,512 |
| full | 4,096 | 2,785 to 2,804 | 3,077 to 3,098 | 4,773 to 4,813 |

- Q1 exact: holds (both variants against the per-cell oracle on every corpus;
  disable "simd2 drops the second accumulator" turns 2 tests red; the
  single-cell tiles never reach the second accumulator).
- Q2 x2 at least 1.3x faster: FAILED, and the kill is hit: x2 is 0.96x of x1
  on the half tile, 0.90x on the full tile. The refresh is not latency-bound
  on the add chain.
- Q3 x4 at most 1.15x faster than x2: holds trivially; x4 is 0.64x of x2.
- Q4 empty tile within 5 ns: FAILED, +31 to +46 ns for x2.

Disassembly (objdump): the x1 inner loop is six instructions per set bit
(`tzcnt`, `shl`, `vpmovsxwd` from memory, `vpaddd`, `blsr`, `jne`); the value
carried between iterations is the bit mask through `blsr`, not only the sum.
x2 is 70 instructions with an extra branch per bit pair; x4 is 85 with its
accumulator array spilled (`vmovdqa` to and from the stack, `push`/`pop`).
What does bound x1 (the widening load's port, or one mispredicted branch at
each word end) is NOT measured; no hardware counters on this host.

Kept in the lab as a recorded negative result; x1 stays the reference.

## 2026-11-14 — PRE-REGISTRATION: D-U64X64-NNUE-1 follow-up, multi-accumulator refresh

Hypothesis: refresh (about 0.77 ns per set bit, one `vpaddd` chain on one
`I32x16`) is latency-bound on that chain, not bound by loads or by the bit
walk. Variants, same weights and tile, sums added at the end:
- `nnue_refresh_simd2`: two `I32x16` accumulators; consecutive set bits of a
  word alternate between them.
- `nnue_refresh_simd4`: four accumulators, same rule.

Predictions (AVX-512, half-full tile, 2,027 set bits; baseline I32x16 1,555 ns):
- Q1 exact: both equal the per-cell oracle on every corpus route G uses.
- Q2 two accumulators: 1.3x to 2x faster than one. Kill (hypothesis wrong):
  below 1.15x.
- Q3 four accumulators: no more than 1.15x faster than two (the add chain is
  no longer the limit at two; loads of a 32-byte row per bit take over).
- Q4 empty tile: no slower than one accumulator by more than 5 ns (the extra
  setup is three zero vectors and two adds).

## 2026-11-14 — RESULT: D-U64X64-NNUE-1 (pre-registered below)

Lab route G, `examples/u64x64/nnue.rs`; tests `tests/u64x64_nnue.rs` (10);
bench `cargo run --release --example u64x64_nnue --features std`. Tier read
from the binary: avx512f=true, avx512bw=true, avx512vpopcntdq=true. Units:
ns per tile or per update, median of 31 samples x 2,000 calls.

| prediction | result |
|---|---|
| P1 exact on 4,096 single cells, empty, full, 200 random tiles | holds, all four routes against the per-cell `i64` oracle |
| P2 1,000 mixed updates match a refresh; undo returns the start | holds; 300+ updates turned cells on and off together |
| P3 no allocation in refresh or update | holds (per-thread counter, shown live) |
| P4 1-bit update ≥100x cheaper than a half-tile refresh | MISSED: 58x (26.6 ns vs 1,555 ns). The update scans all 64 words; that floor is about 18 to 23 ns, the cost of refreshing an empty tile |
| P4 8-bit update ≥20x; kill below 5x | holds: 37x scattered, 48x in one word |
| P5 `I32x16` refresh ≥2x scalar on a half tile; kill if slower | MISSED, kill not hit: 1.06x. LLVM compiles the scalar 16-lane add to the same `vpmovsxwd` + `vpaddd` (objdump), so both routes are SIMD on AVX-512 |
| P6 a tile is a set; a bag with a repeated edge differs | holds (pinned counterexample) |

Refresh cost scales with set bits: 17.7 ns empty, 58.7 ns at 54 bits, 1,555 ns
at 2,027, 2,684 ns full (about 0.6 to 0.8 ns per set bit, one dependent add
per bit on one accumulator). Update, half-full tile: 1 bit 26.6 ns, 8 bits
42.6 ns scattered / 32.4 ns in one word, 64 bits 123.3 ns scattered / 54.3 ns
in one word; one cell toggled repeatedly 28.7 ns.

Resident: weights 131,072 B (4,096 x 16 i16; fits L2, not L1), tile 512 B,
accumulator 64 B; scratch 0 B.

Disable runs, all red: update forgets removals (3 tests), refresh skips bit 63
(7), SIMD refresh drops the bias (5), row-order check removed (1), `i16::MIN`
admitted (1), update ignores word 0 (3).

Not measured: AVX2, NEON, wasm and scalar tiers; two-accumulator refresh (the
per-bit cost looks latency-bound); a source with real FK fan-out.

Haiku run: substrate-mapper over `examples/u64x64/` (11 files read in full). 2 items checked against source (`route_b.rs:387-389` text; `fixture.rs:360` `Weights`), 0 wrong; it self-corrected 2 of its own lines. Not relied on for any conclusion: the lab was also read directly.

Side finding: `masked_group_count_u32` counts into the caller's `i64` with
`wrapping_add(1)`. Exact within one call (a wrap needs 2^63 rows) but a
caller that accumulates across calls inherits silent wrapping.

## 2026-11-14 — PRE-REGISTRATION: D-U64X64-NNUE-1, an NNUE-style accumulator over a bound 64×64 Boolean tile

Question: can a source-issued `BitTile` (`[u64; 64]`, 512 B, 4,096 cells,
word `k` = category, bit `r` = row; `examples/u64x64/fixture.rs`) drive an
exact, incrementally updatable weighted accumulator
`h[j] = bias[j] + Σ_{(k,r) set} w[k][r][j]`, `j < 16`?

Kinds kept apart: a bit is presence (set semantics, no sign, no count); a
weight is a signed `i16`; the accumulator is `i32`. Bound: `|bias| <= 2^15`
and `|w| <= 2^15 - 1`, so `|h| < 2^15 + 4096·2^15 = 2^27 + 2^15`; no `i32`
overflow is possible, enforced by the weight constructor, not by wrapping.

Routes (lab route G, `examples/u64x64/nnue.rs`; no public type, no `src/` edit):
- G-A oracle (test file only): every one of the 4,096 cells read with
  `(word >> r) & 1`, sums in `i64`.
- G-B refresh: walk set bits (`trailing_zeros`), scalar `i32` adds.
- G-C update: `d = old ^ new`, `on = d & new`, `off = d & old`; add `on`
  rows, subtract `off` rows.
- G-D refresh and update with `I32x16::from_i16_slice` + `Add`/`Sub`
  (existing facade, no new primitive).
- Bound entry points take `fixture::Bound`; an update additionally refuses two
  frames from different sources, shapes or row orders. Versions may differ:
  an update is between versions.

Predictions and kill conditions:
- P1 exact: G-B, G-C, G-D equal G-A on every single-cell tile (4,096), empty,
  full, and 200 random tiles at densities 1/64, 1/4, 1/2, 3/4. Kill: any
  mismatch.
- P2 update chains: 1,000 random toggles applied incrementally equal a fresh
  refresh after every step; toggling back to the start returns the start
  accumulator exactly. Kill: any mismatch.
- P3 no allocation inside refresh or update (counting allocator). Kill: any.
- P4 cost: refresh scales with set bits, update with changed bits. On a
  half-full tile, a 1-bit update is at least 100× cheaper than a refresh and
  an 8-bit update at least 20×. Kill: update not at least 5× cheaper than
  refresh at 8 changed bits.
- P5 G-D refresh at least 2× faster than G-B on a half-full tile (AVX-512).
  Kill: G-D slower than G-B.
- P6 multiplicity: a Boolean tile cannot carry repeated edges; a bag of
  duplicate (k, r) edges gives `Σ c·w`, which the tile path does not equal.
  This is a counterexample to pin, not a defect to fix.

## 2026-11-14 — RESULT: power sums and extrema of a `u8` lane from per-code counts (pre-registered below)

Functions: `masked_code_counts_u8`, `code_power_sums_u8` (`CodePowerSums`), `masked_first_row_of_code_u8`.

| prediction | result |
|---|---|
| P1 exact on every single-bin table (256 codes x counts 1, 2, 65,536, 2^40) | holds |
| P1b random tables against `Σ counts[u]·u^k` | holds, 200 tables |
| P2 against sums taken directly from the selected rows | holds, 300 populations, lengths 0 to 70,001, three mask kinds, three value kinds |
| P3 against `masked_group_bounded_power_sums_u8` + `widen_bounded_power_sums` | holds, tiles of 1, 64, 4,096 and 65,536 rows incl. all-255 |
| P4 counts of pieces add | holds, 200,000 rows in 3 pieces |
| P5 not slower than the bounded register fold, one group, dense | holds: 25 to 27 µs against 173 to 175 µs per 65,536 rows |
| P6 chain under 2 µs | holds: 376 to 382 ns |

Timing, AVX-512 host, release, one group, 65,536 rows, minimum of 7 rounds of 200 calls, three runs, µs per tile:

| mask | counts + chain | existing `u8` register fold | existing wide `i32` fold |
|---|---|---|---|
| dense | 25.4 to 27.1 | 173.3 to 174.8 | 72.8 to 76.7 |
| half | 31.2 to 31.6 | 82.2 to 84.9 | 43.8 to 45.6 |
| 1 in 64 | 2.35 to 2.55 | 2.48 to 2.58 | 2.80 to 2.81 |

Chain alone: 376 to 382 ns. Row of the minimum (`masked_first_row_of_code_u8`): 15 to 25 ns dense and half, 130 to 135 ns at 1 in 64.

Reading the numbers:
- The register fold's 174 µs is its ONE-group case: every row reads and rewrites the same three words, a store-to-load chain. Its own board entry measured 1.095 ns per row with 16 groups (about 72 µs per tile). The comparison here is the single-population case only, as pre-registered.
- The count step is the whole cost (the chain is under 2% of it). It does no multiplication and returns `Σx³`, `Σx⁴`, min and max as well.
- At 1 in 64 the three routes are equal; nothing is gained on sparse masks.
- The group count at which 256 counters per group lose to a 16-byte register was not measured.

Tests: `tests/code_power_sums_u8.rs`, 10 tests, drafted by a Sonnet worker and run unchanged. Parity rows `0x8d0`, `0x8e0`, `0x8f0`; arms green: native (AVX-512), v3, avx-qemu, v2-qemu, neon-qemu, wasm, wasm-scalar, nightly.

Disable runs, anchor asserted, exit 101 each (10 of 10): chain link `t3 += t1`; `Σx³` coefficient; `Σx⁴` coefficient; bin 0 included in the chain; tail bound; dense path reads the wrong byte; flush overwrites; max taken from the front; row finder without the mask; row finder without the padding clip. One patch first failed its anchor after `cargo fmt` reflowed the line; it was re-anchored and re-run.

Not done: no grouped form; no caller in mask-risc or JC yet; `Σxy` is not covered; only the AVX-512 arm was timed.

## 2026-11-14 — PRE-REGISTRATION: power sums and extrema of a `u8` lane from per-code counts by neighbour addition

Written before any code or measurement of this slice.

**Claim under test.** For a masked `u8` lane, `n`, `Σx`, `Σx²`, `Σx³`, `Σx⁴`, min and max can be obtained from ONE per-row step that only counts (`counts[code] += 1`) followed by a fixed chain of additions over the 256 bins, with no per-row multiplication and no `i32` lane.

**Mechanism.** Walk the bins from 255 down to 1 with a chain of accumulators, each adding its neighbour: `t1 += c[v]; t2 += t1; t3 += t2; t4 += t3; t5 += t4`. At the end `t2..t5` are `B_k = Σ_u C(u+k−1, k)·c[u]` for `k = 1..4`. Then `S1 = B1`, `S2 = 2·B2 − S1`, `S3 = 6·B3 − 3·S2 − 2·S1`, `S4 = 24·B4 − 6·S3 − 11·S2 − 6·S1`. Min and max are the first and last non-empty bin.

**Why it should be exact.** The map counts -> sums is linear. If the chain gives `c·u^k` for every histogram with one non-empty bin `u`, it is right for every histogram, provided nothing overflows. Accumulators are `u128`: the largest, `B_4`, is below `C(259,4)·2^64 < 2^92`.

**Predictions (each can fail).**
- P1 exactness on a basis: for every code `u` in 0..=255 and counts 1 and 2^40, the chain returns exactly `c·u^k`, `k = 1..4`, min = max = `u`.
- P2 against rows: on random masked populations the result equals sums computed directly from the selected rows in `u128`.
- P3 against the existing fold: `n`, `Σx`, `Σx²` equal `widen_bounded_power_sums(masked_group_bounded_power_sums_u8(..))` with all keys 0, on tiles up to 65,536 rows.
- P4 additivity: counts of pieces add, and the sums from the added counts equal the sums of the whole.
- P5 cost, one group, 65,536 rows, AVX-512 host, release, µs per tile: the count step plus the chain is not slower than the existing bounded register fold on a dense mask.
- P6 the chain itself (256 bins, 5 accumulators) costs under 2 µs.

**Kill conditions.**
- Any mismatch in P1 to P4: the routine is wrong; nothing ships.
- P5 fails: the route is reported as slower for one group and is not offered as a replacement; higher powers remain its only justification.
- P6 fails: reported with the number.

**Known limit, stated now.** One histogram is 256 counters per GROUP. For many groups the existing 16-byte register per group is smaller. This slice claims the single-population case only; the group count at which the register wins is not predicted and will be reported if measured.

## 2026-11-14 — coordinate folds: lane-candidate kernel replaced; the regression was loop shape, not the select

- `llvm-objdump` on non-inlined probes of three kernels (merged, lane-candidate, blend+reduce). The lane-candidate and first blend+reduce versions copied each 16-lane group by value (`let lanes = if .. { *lanes } ..`): the group went through the stack (`vmovdqa64 [rsp+..]`), the candidate was compared from memory, and LLVM vectorized the four-groups-per-word bookkeeping into stack stores and reloads. The merged loop compares in place (`vpcmpgtd k0, zmm1, [rax]`).
- Final kernel: the merged loop unchanged, group borrowed; an improving group is resolved by `mask_blend` to the worst value + `reduce_min`/`reduce_max` + one compare for the lowest lane. No lane candidates, no group ordinal lane, no segments.
- Interleaved A/B, AVX-512, release, 65,536 rows, min of rounds, ns/elem, merged -> final: random dense argmin 0.163 -> 0.113, fused 0.190 -> 0.184; few-distinct dense argmin 0.163 -> 0.113; descending dense argmin 1.664 -> 0.550, fused 1.685 -> 0.551; ascending dense fused 1.802 -> 0.555; 1-in-64 argmin 0.041 -> 0.049, fused 0.051..0.055 -> 0.057.
- For comparison the lane-candidate kernel (by-value shape) measured: random dense argmin 0.195, fused 0.286; descending dense 0.375 / 0.274. A lane-candidate kernel with the borrowed shape was NOT built or measured; it may be faster on monotone lanes.
- The earlier "fused random dense 0.522" was noise; three interleaved rounds gave 0.286.
- Parity arms green on the final kernel: native (AVX-512), v3, avx-qemu, neon-qemu, wasm, nightly. Disable runs, anchors asserted, exit 101: lowest-lane pick, filler value, blend operands, group base, AVX-512 blend operand order (5 of 5).
- Lesson for this file's other folds: a by-value copy of a chunk before a wrapper compare can cost more than the step it feeds. Read the disassembly before attributing a regression to an instruction choice.

## 2026-11-14 — `I32x16::mask_blend` on every backend; coordinate folds hold lane candidates

- Added `I32x16::mask_blend(mask: u16, a, b)` (bit set: lane from `b`). Realizations: AVX-512 `vpblendmd`; AVX2 two halves, bit-to-lane mask + `vpblendvb`; AVX without AVX2 four quarters + `pblendvb`; NEON `vtstq_s32` + `vbslq_s32`; wasm `v128_bitselect`; `core::simd` `Mask::select`; scalar loop.
- `masked_arg{min,max,minmax}_i32` now keep 16 lane candidates (value + group ordinal as `i32`) and select into them. Lanes, the row-by-row sparse path and pieces of `ARG_FOLD_SEGMENT_ROWS` (2^30 rows) are combined by the merge law.
- Measured, AVX-512, release, 65,536 rows, ns/elem, argmin: descending dense 1.741 -> 0.382; random dense 0.167 -> 0.202; random 1-in-64 0.068 -> 0.039. Fused min+max: ascending dense 1.789 -> 0.371; random dense 0.196 -> 0.29..0.52 (slower; two sides now each pay a compare against a vector held in memory on some runs).
- Parity: row `0x8c0` added; arms run and green: native (AVX-512), v3 (AVX2), avx-qemu, v2-qemu, neon-qemu, wasm, wasm-scalar. Not run: nightly-simd.
- Disable runs (anchor asserted, exit 101 each): mask dropped, group ordinal not selected, blend operands swapped, tie between lanes reversed, piece base dropped, strict compare relaxed. `ARG_FOLD_SPARSE_WORD` 4 -> 64 stays green (cost knob).
- Loose ends: `cargo clippy --all-targets` fails on `examples/u64x64/*` (not touched here); fused random-dense cost; no codegen witness for the AVX2 `mask_blend`.
- Sonnet drafted `tests/i32x16_mask_blend.rs` (10 tests); ran unchanged, 10 of 10 green.

## 2026-11-14 — masked i32 coordinate folds (`masked_argmin_i32`, `masked_argmax_i32`, `masked_argminmax_i32`)

- **What:** position and value of the extreme `i32` over a row mask, in `src/simd_masking_ops.rs`. Lowest position on ties. One `I32x16::gt_bitmask` per 16-lane group against a held scalar candidate; only an improving group is read lane by lane; a mask word with at most 4 selected rows is read row by row. No allocation, no index vector, no new wrapper method.
- **Merge law:** better value wins, then lower position. Tested for segment splits merged in three orders.
- **Tests:** `tests/masked_argminmax_i32.rs` (17, independent scalar oracle), 3 rows in `crates/simd-masking-parity` (codes 0x890, 0x8a0, 0x8b0). Native parity arm run on an AVX-512 host only; the other arms were NOT run.
- **Disable runs:** 5 of 5 red (tie comparison, tail lanes, mask on the max side, packed-path base, sparse-path base). `ARG_FOLD_SPARSE_WORD` 4 -> 64 stays green: it is a cost knob, both paths agree.
- **Measured (AVX-512, release, ns per element, 65,536 rows):** dense random 0.167 against 0.823 for `masked_min_i32`; half mask 0.168 against 0.507; 1-in-64 mask 0.068 against 0.046; descending lane 1.741 against 0.762. Upstream `argminmax` 0.7.1 (unmasked) 0.084 on the dense lane.
- **Loose ends:** (1) a lane that keeps improving in row order costs a scalar read per selected row; an `I32x16` select by bitmask on every backend would remove it. (2) Narrowing an improving group by repeated packed compares was tried and measured slower on every shape; removed. (3) `i32` only. (4) `masked_min_i32` / `masked_max_i32` are still the scalar bit walk; on dense masks the coordinate fold is the faster way to get the value.
- **Haiku run log:**

| card | runs | items checked | wrong | missed |
|---|---|---|---|---|
| substrate-mapper | 1 (this repo) | the function inventory against a direct search | 0 | searched `src/*.rs` only, so `src/hpc/reductions.rs::argmax_f32` and `hpc/statistics.rs` were missed; reported "0 files read in full" for a 10k-line file |

## 2026-11-10 — D-U64X64-LLVM-1: Haiku run log (routes A/A0/C/D)

| card | runs | items checked | wrong | missed |
|---|---|---|---|---|
| census-counter | 1 | 6 symbols x 4 counts, all re-checked against `scripts/u64x64-inspect.sh` | 0 | 0 |
| guarded-executor | 1 | 9 `bench llc` runs + 3 decision files; v4 decision re-run, identical | 0 | 0 |
| substrate-mapper | 1 | 3 citations + 1 absence read at source | 1 line off by one (attribute line) | 0 |

The census card wrote six scratch disassembly files it was not asked for; harmless,
noted.
Second wave: guarded-executor ran the 27-run B/E bench matrix and 9 decisions;
all nine decision files re-generated byte-identical by the orchestrator. Miss:
its report rewrote two verdict suffixes and noted a record line echoing a
literal exit code; the files themselves were untouched. Counted as one
reporting-fidelity miss. Results: plan `u64x64-llvm-probe-v1.md` §10.
Third wave (2026-11-11, after the Codex fixes): guarded-executor re-ran all 27 benches
and 9 decisions; all 27 files present and fresh, decisions regenerated byte-identical.
Miss: its report said 18 bench commands instead of 27 (reporting count only).
Results: plan §12.
Fourth wave (2026-11-11, route F): guarded-executor ran 54 benches (two sets) + 18 decisions; COUNT line
matched (54/18) and all 18 decisions regenerated byte-identical. No miss this wave.
Note: the earlier route-F bench run was cut by a container restart, its files superseded. Results: plan §15.

## 2026-10-27 — ███ FACET STRIDE ███ ruled P0; guard wired

- **Rule (operator, verbatim shape):** `'{0}..{15}' -f $128.split()`. A 128-bit value is sixteen u8 positions; one mov reads them all; nothing moves to read one. Full text: `CLAUDE.md` § FACET STRIDE (top of file).
  1. Never compute with byte shuffles (`shuffle_bytes`, `permute_bytes`, `*_shuffle_epi8`, `permutexvar_epi8`, `swizzle_dyn`, `vqtbl*`): no lookups or folds assembled from shuffles + masks. A shuffle is only a genuine byte move that one mov-cast cannot do.
  2. Scalar loops only in `simd_scalar.rs`. Forbidden in AVX2/AVX-512/AVX/NEON/wasm/AMX/nightly backends when a split exists (AVX2: 2 x U8x32).
  3. u8 has no sign: never mix u8 and i8.
- **Precedent:** `ternary_match_strided16_to_mask` (`src/simd_masking_ops.rs`) — 16-byte registers loaded with plain moves, every byte position read in place.
- **How it was found:** PR #382 `lut9` (then named `odd_lut_u8`) went through four-permute lookup (5.6x slower than a scalar loop on AVX-512 without VBMI), then a 16-row in-lane `vpshufb` + mask fold (`U8x64::lut256`, faster on this host but the forbidden shape, and its nightly arm did not compile: `Mask::select` needs the `Select` trait). Both are replaced by the facet-stride form.
- **Guard:** `.claude/hooks/facet-stride-guard.sh`, PostToolUse on Edit|Write|MultiEdit (`.claude/settings.json`). Checks added lines: R1 shuffle-as-compute, R2 scalar loop in a non-scalar backend, R3 u8/i8 mix. Exit 2 blocks. Waiver: `// facet-stride: ok <reason>` (a reason is required). Also `--diff <rev>` and `--all`.
- **Guard verified both ways:** fires on the `lut256` diff (R1 x4, R2 x3, R3 x3) and on probe lines for each rule (hook exit 2); silent on clean added lines (exit 0); honours a waiver with a reason, rejects one without.
- **Baseline audit (not clean, burn-down list):** first pass 248 hits; after the guard learned test modules (incl. multi-line `cfg(all(test, ..))` and `mod *tests`), shuffle-wrapper definitions, typed R3 (cast to i8 inside a U8 type, to u8 inside an I8 type, or a u8<->i8 line) and the exclusions: **166** — R1 7 (nibble-table popcount: `bitwise.rs` x4, `simd_avx.rs`, `simd_avx2.rs` x2), R2 157 (`simd_avx2.rs` 81, mostly the array-backed AVX2 types; NEON 26; nightly `exotic_methods` 16; AVX-512 12; wasm 10; other nightly 12), R3 2 (u8 `splat` -> `set1_epi8(v as i8)`, AVX2 and AVX-512). Mapped by 10 Haiku `substrate-mapper` chunks (A-J, <= 30 hits each); 4 reported stale line numbers (the baseline predated the `lut256` removal) and located hits by text. Spot-checked J against source: correct.
- **Exclusions** (`.claude/hooks/facet-stride-exclude.txt`): `src/hpc/perm.rs` (Perm64 permutation map), `vendor/chacha20/*` (cipher rotate-by-8/16 via fixed byte rotation), `examples/ternlog_popcnt_gap_probe.rs` (measures the anti-pattern on purpose).
- **lance-graph** (`--root`): 10 hits, all R1 nibble-table popcount (`holograph/src/hamming.rs` x2, `blasgraph/ndarray_bridge.rs` x8), also raw intrinsics outside `ndarray::simd`. R3 candidates (29 by the broad pattern) were all signed-to-signed and drop out under the typed rule. No crypto shuffles found there. List: `.claude/knowledge/facet-stride-audit-lance-graph-2026-10-27.txt`.
- **Open:** the polyfill `shuffle_bytes` disagrees across backends when an index has bit 7 set (AVX-512/nightly zero the byte, scalar and AVX2-array read the low nibble), and AVX2 `U8x64::shuffle_bytes` / `permute_bytes` are scalar loops. Haiku sweeps of scalar loops, u8/i8 mixing and shuffle call sites are in flight; findings land here after the orchestrator reads them.

## 2026-10-27 — NaN / presence bijection + SQL NULL=NaN predicates

- **Decision (operator):** on a float lane, presence IS NaN, held as a bijection: `presence bit i == 0 ⇔ values[i] is NaN` (predicate `x != x`, never a bit pattern, so wasm NaN canonicalization cannot break it). Missing and arithmetic NaN are deliberately merged. Integer lanes keep the presence plane as the only carrier. Supersedes the premise audit's Q1/Q2 split for float lanes (`.claude/plans/nan-exclusion-mindmap-scratch.md`).
- **Shipped (`simd_masking_ops.rs`, re-exported from `ndarray::simd`):** `not_nan_{f64,f32}_to_mask` (lane → mask, ordered `simd_eq` against itself), `nan_where_clear_{f64,f32}` (mask → lane, NaN under clear bits, cost ∝ clear bits), `presence_nan_mismatches_{f64,f32}` (witness, `popcount(presence XOR derived)` over live rows, no allocation), `{lt,le,gt,ge,eq,ne}_{f64,f32}_to_mask` (SQL TRUE plane: a NaN row never matches, `<>` included; a NaN threshold matches nothing), `mask_not_under(pred, presence)` = `presence & !pred` (SQL NOT, the FALSE plane). `F64Mask8::to_bitmask` added on AVX-512, AVX2/AVX, NEON, wasm and scalar (nightly had it).
- **Finding from the unit test:** `presence` for NOT must be the PREDICATE's presence (AND of its operands'), empty for a NULL literal. With the column's plane, `NOT (x > NULL)` reported every present row FALSE. Documented on `mask_not_under`.
- **Parity:** groups `0x13xx` (bijection: both directions, witness, round trip) and `0x139xx–0x13Cxx` (6 ops × 9 thresholds × 12 lengths, f64 and f32, plus the FALSE plane) against a bit-pattern reference (NaN by exponent/mantissa, order by sign-magnitude key, `-0 == +0`); no float compare in the reference. Arms green: native AVX-512, v3 AVX2, wasm, wasm-scalar, wasm-relaxed, neon-qemu, avx-qemu, v2-qemu, nightly.
- **Disable runs (each restored), all red:** f64 packer tail mask dropped (0x1301); `x == x` replaced by `x < inf` (0x1304); `nan_where_clear` skips the partial chunk (0x1322); witness counts dead bits (0x1341); SQL NULL-row gate dropped (0x13915, `<>`); NULL-literal threshold not refused (0x13905); NOT as a bare complement (0x13b00).
- **Not done:** the masked float fold (`n, mean, M2`, fixed order) and bit-identical float output across backends; three-valued AND/OR of two nullable predicates (TRUE/FALSE planes combine as `Ta & Tb` / `Fa | Fb` and dually; no primitive needed beyond mask_and/or, but no test either); GROUP BY over float keys (NaN != NaN, key on presence).

## 2026-10-27 — wasm `mul_add` certification audit (#378): relaxed-SIMD, proof obligations, X11

- **Relaxed SIMD, tested:** no source path selects on `relaxed-simd` (only the `simd_wasm.rs` module note mentions it). The parity wasm built with `+simd128` and with `+simd128,+relaxed-simd` has a byte-identical code section (621,383 bytes); only the `name` and `target_features` custom sections differ. Byte scan of the code section for relaxed-SIMD opcodes (`0xFD`, sub-opcode `0x100..0x113`): 0 hits; a control calling `f64x2_relaxed_madd` scans to 1 hit. The relaxed build passes under node 22. New arm `scripts/masking-parity.sh wasm-relaxed` and a CI step in `realization/wasm + scalar × wasm32`, as a guard against a relaxed path appearing later. What it establishes: the shipped arithmetic is the same under both flags for this compiler; it does not test an engine executing relaxed instructions, since none are emitted.
- **Proof obligations:** `.claude/knowledge/wasm-fma-proof-obligations.md` separates PROVEN (F32 path end to end; F64 no-overflow, Dekker condition `e_a + e_b >= -970` vs the guard's `-920`, TwoSum, the `tl != 0 ⇒ |th| >= 2^-922` lemma, round-to-odd through the midpoint argument incl. subnormal `v`, near-zero cancellation, the exact-product repair, bit-select, mixed pairs) from CITED (Veltkamp split, Dekker product, Knuth TwoSum), TESTED (compiler output per realization; the integer fallback `simd_fma::fma_f64` against the oracle) and OPEN (no mechanized proof). The earlier "~37 binades of margin per operand" is a measurement of where the unguarded algorithm breaks, not part of the proof; the proven margin is 50 binades of product exponent. Guard unchanged.
- **Bit-select audit:** masks are full 64-bit lanes from `f64x2` compares; both candidates are lane-wise; wasm has no FP exceptions, so discarded-lane NaNs cannot reach a kept lane. No code change.
- **X11 rewritten** in `coresearch-2026-10-11-simd-fleet.md`: current status first. The superseded wording, kept here as history: "`F32x16::mul_add` is not bit-identical across realizations: wasm without `relaxed-simd` is mul-then-add, with it the host chooses; x86 fuses. lance-graph D-WFL-DET must exclude it".
- **lance-graph (untouched):** D-WFL-DET (replay determinism) may rely on a verified single-rounding `mul_add` across realizations. D-OIF-4 defines its kernel as multiply then add and must not silently become a fused FMA. Different source-level semantics; neither changes.
- **Haiku:** `census-counter` ×1 (cross-lane ops in the FMA kernels and dispatchers of `simd_wasm.rs`). Re-ran 2 of its counts (F64 dispatcher `extract_lane` = 6; kernels, any cross-lane op = 0): 0 wrong.

## 2026-10-27 — wasm `mul_add`: certified domain, exact-product repair, the open item closed

- **Closes:** the 2026-10-11 open item "`mul_add` not bit-identical across realizations (wasm)" and coresearch row X11. Both were written before PR #374 (merged 2026-10-24, merge a78de7b). #374 made wasm `F32x16::mul_add` and `F64x8::mul_add` round once. No blackboard entry recorded it.
- **Fast domains:**
  - `F32x16`: no guard. Every f32 input is in domain. The product of two f32 is exact in f64, and the f64 sum is rounded to odd before the single rounding to f32 (Boldo & Melquiond, IEEE TC 2008). The f64 sum cannot overflow for f32 operands.
  - `F64x8` vector path: Dekker product + two-sum + round-to-odd, only when 2^-460 <= |a|,|b| <= 2^460 and |c| <= 2^960. Decided per v128 pair (2 lanes).
- **Change (path B, new local repair):** a lane whose a or b is a zero, an infinity or NaN has an exact product, so `a * b + c` rounds once. Such pairs now stay in the vector (per-lane select). This is the identity `simd_fma::fma_f64` starts with. Other pairs go lane by lane to the integer FMA `simd_fma::fma_f64` (path C, exact, no libm).
- **Guard margin, measured here:** scalar copy of the emulation vs hardware FMA on the x86 host, 200,000 samples per point.
  - Failures start at products near 2^-1000 (operands near 2^-497).
  - None for |c| up to f64::MAX, given the a,b bounds.
  - All fail at a ~ 2^1000 (the split overflows).
  - So the bounds have ~37 binades of margin per operand. The c bound is not needed for exactness; it excludes infinite/NaN c.
- **Independent reference:** the parity crate's 4608-bit integer oracle `oracle_fma`. It shares no arithmetic with any backend and calls no `mul_add`. It is itself checked against hardware FMA in `oracle_matches_hardware_fma`.
- **Gap found:** the 0x11xx group reached the F64 lane fallback only through random bit patterns. Widening the lower bound to 2^-600 stayed green.
- **Tests added:** round 5 (`edge_lanes_f64`) puts lanes on both sides of every bound, |c| == 2^960, mixed pairs, products below the subnormal range and above f64::MAX, and zeros/infinities/NaN in a or b against every kind of c. New anti-vacuity codes:
  - 0x11F2: >= 256 lanes where the unguarded emulation (a scalar copy) is wrong.
  - 0x11F3: >= 256 vector-path pairs.
  - 0x11F4: >= 256 mixed pairs.
  - 0x11F5: >= 128 repaired pairs.
- **Disable runs on the wasm arm (each restored), red:**
  - guard removed (0x1159)
  - lower bound 2^-520 (0x116c, the new edge round)
  - a,b upper bound 2^530 (0x115a)
  - per-pair `all_true` -> `any_true` (0x115c)
  - f32 round-to-odd dropped (0x112e)
  - round-to-odd step always up (0x112d)
  - f64 round-to-odd dropped (0x1150)
  - repair returns `c` (0x116e)
  - repair drops `c` (0x116e)
  - tiny a treated as exact product (0x1161)
  - large or non-finite c treated as exact product (0x116e)
- **Disable runs, green, explained:**
  - lower bound 2^-500: inside the measured margin, within ~3 binades of the onset.
  - c bound 2^1023: no counterexample exists given the a,b bounds.
  - Three narrowing disables of the repair predicate (zero not counted, both operands required, only a checked) stay green. The narrowed lanes fall back to the exact integer FMA. These are performance regressions, not correctness errors.
- **Performance on V8** (node 22, wasm32+simd128, best of 7, noise about +-30%):
  - F64 vector path ~6.1-6.3 ns/element against ~1.1 ns unfused mul+add. Lane fallback ~50-58 ns/element.
  - F32 ~3.1 ns against ~0.33 ns.
  - Exact zeros before the repair: 10% zeros in a -> 19% of pairs on the lane path, ~9-13 ns/element. 50% zeros (ReLU-like) -> 75% of pairs, ~28-33 ns/element.
  - After the repair: ~7.0 and ~9.3 ns/element. The in-domain path is unchanged.
  - Random bit patterns: 95.8% of pairs out of domain.
- **Arms green after the change:** wasm, wasm-scalar, native (x86 AVX-512 host, hardware FMA), and `scripts/wasm-parity.sh`. Parity crate clippy `-D warnings` clean.
- **Not claimed:**
  - NaN payload bits (any NaN matches any NaN).
  - `reduce_sum`: a separate contract, not FMA. Summation order differs per backend; last-ulp differences are documented.
  - Exhaustive coverage of the f32/f64 input space. Fixtures are random and adversarial only.
- **Open:**
  - The wasm build of ndarray emits 3 dead-code warnings from `cpu_guard.rs` (`guard_before_main`, `guard_is_in_main_executable`, `contains`). Pre-existing and unrelated. No CI row runs clippy on wasm32.
  - The narrowing direction of the repair predicate has no automated check. Correctness cannot see it; only the bench does.
- **Haiku:** `harvest-scout` ×1 (`F64x8`/`F32x16` `mul_add` call sites, 141 hits). Checked: `heel_f64x8.rs:73`, `signature_pde.rs:143` read in place; counts re-run for `heel_f64x8.rs` (8), `signature_pde.rs` (4), `reductions.rs` (5). 0 wrong, misses not measured.

## 2026-10-14 — Haiku cards for supervised harvest and mapping

- Five Haiku cards added (`harvest-scout`, `census-counter`, `quote-harvester`, `substrate-mapper`, `spec-editor`); rules in `.claude/rules/agent-model-tiers.md`, CLAUDE.md Agent Protocol item 7. No `guarded-executor`: only the orchestrator compiles here.
- First run in this repo: a `harvest-scout` over `CLAUDE.md` and `.claude/**/*.md` for `haiku` reported 2 hits; an independent grep found the same 2; 0 wrong, 0 missed (~434k subagent tokens, mostly loaded context).

## 2026-10-13 — `cargo-careful` red since #355: the libc probe was ASan's `malloc`

- **Cause:** `cpu_guard::tests::an_address_in_libc_is_not_in_the_main_executable` used `malloc` as its libc address. CI's `cargo-careful` job runs `-Zcareful-sanitizer` (AddressSanitizer), which interposes `malloc` with an interceptor linked into the executable, so the address really is in the main image there. Red on every master merge from #355 (where the test landed) through #361; green at #354.
- **Change:** the test probes glibc's `gnu_get_libc_version`, which no sanitizer replaces. The guard itself is unchanged.
- **Measured here:** scratch crate with `-Zsanitizer=address`: `malloc` in main image `true`, `gnu_get_libc_version` `false`, own function `true` (plain build: false/false/true). `cargo +nightly careful test -Zcareful-sanitizer`: new test passes; with `malloc` restored it fails at `cpu_guard.rs:712`, as in CI. Plain build: 14/14 `cpu_guard` tests.

## 2026-10-13 — CI compiles both production tiers: x86-64-v4 and Sapphire Rapids

- **Change:** `tier4-avx512-check` in `ci.yaml` is now a two-entry matrix, `x86-64-v4` (`.cargo/config-v4.toml`) and `sapphirerapids` (`.cargo/config-avx512.toml`). Each entry runs both `cargo check` feature sets and the asm-only codegen witness. Neither is executed: GitHub's runners are mostly v3. `config-avx512.toml` gains `-Dwarnings`, matching `config-v4.toml`, so both entries gate warnings and the witness script (which word-splits `CARGO_ARGS`) needs no extra quoted `--config`. The job sets `CARGO_PROFILE_{DEV,TEST}_DEBUG=0`: with `--target`, build scripts take the profile's debug level.
- **Why:** production runs on x86-64-v4 or better, and Railway hosts are Sapphire Rapids, Emerald Rapids or newer (maintainer). lance-graph's canonical deploy file now builds `sapphirerapids`, so the VNNI/BF16/FP16 code paths must at least compile in CI.
- **Measured here (Cascade Lake host, which lacks BF16/FP16 so nothing was run):** `cargo check` at `sapphirerapids` with `-Dwarnings` passes for `approx,serde,rayon` and `+hpc-extras`; the rustc call for ndarray carries `-Ctarget-cpu=native`, then `-Ctarget-cpu=sapphirerapids` (the later one wins), then `-Dwarnings`; the codegen witness passes (1, 1 and 6 `vpternlog`).
- **Open:** the global `RUSTFLAGS` crypto cfgs (dalek, poly1305) are dropped by this job's `env -u RUSTFLAGS`, as before; unchanged here.

## 2026-10-13 — build-time warning for target features `cpu_guard` cannot check

- **Change:** new `build.rs` + `src/cpu_guard_drift.rs` (shared by `build.rs` and the tests via `include!`). On x86_64 the build script reads `CARGO_CFG_TARGET_FEATURE` and the guard's `"name" =>` rows and prints `cargo:warning=` for every enabled feature without a row. Without a row the guard never compares that feature with the running CPU, so the binary passes the guard and can still SIGILL; a toolchain bump that lets LLVM enable a newer feature is the usual cause.
- **Exclusions:** the x86_64 baseline (`sse`, `sse2`, `x87`) and non-CPU target features. `crt-static` (static C runtime, on by default for musl) was the one non-CPU feature in the default x86_64 sets; measured `rustc --print cfg` for gnu, musl, msvc and darwin (codex P2).
- **Tests:** the parser reads exactly the 54 guard rows; a missing row is reported (`avx10.1`); table + baseline report nothing; musl's default set reports nothing while a real missing row beside `crt-static` still does (red before the exclusion).
- **Limits:** cargo hides build-script warnings from git dependencies, so a consumer pulling ndarray by git URL sees nothing; path dependencies (the sibling layout) do show it. Stable rustc hides unstable features (amx, avx10), which are therefore never enabled or reported.

## 2026-10-12 — `mask_gather_chain_u32` withdrawn: rejected design, moved to backup

- **Removed:** `mask_gather_chain_u32`, `mask_gather_chain_u32_under`, `ChainHop`, `ChainTest`, their tests and the parity case 0xD02/0xD03 (shipped in #358). The exact state is kept on branch `backup/session-011BMJ-2026-10-12`.
- **Why it is wrong, not merely slow:** it treated a hop as a key read. Every anchor row walked every hop, each read's address being the value the previous read returned: scalar, dependent, proportional to rows × depth. The graph has no foreign keys; everything is Cartesian coordinates. A hop is a coordinate range on the sealed ordered address, and a chain of hops is the intersection of those ranges (`[max(lo), min(hi))`); no value is read as an address. lance-graph had already measured this before #358 was written: D-TELEPORT-0 (#1484) shows a gated gather accelerates work but does not eliminate it, while a range found at the crossing point eliminates it (COUNT `hi - lo`, ~28 ns). The crossword probe (D-PUZZLE-0) had also recorded the gather as "not needed: elimination is an AND within one space". Neither was read.
- **No replacement here.** The rebuild uses what lance-graph's mask-risc and Quack already have (`Lowering::Range`, ternlog fusion over resident planes, `CountKeyRunsU32`, `fold_ranges`, `prefix_*`). A primitive is added to ndarray only if that rebuild measures a gap.

## 2026-10-11 — `cpu_guard` no longer kills library hosts; three OOB paths and the AMX rung closed; fleet co-research map

- **Defect found and fixed (X1):** the pre-`main` hook from #348 runs in every artifact that links ndarray, a `cdylib` included. Measured: an `x86-64-v4` cdylib `dlopen`ed by a C host under `qemu -cpu Haswell` ended the host with 132. A JVM loading lance-graph-java's `.so`, or Python loading tesseract-ocr-python, would die the same way. The guard now exits only when its code lies in the main executable (ELF: object at `getauxval(AT_PHDR)`, FreeBSD `elf_aux_info`; macOS `dladdr` vs `_NSGetMachExecuteHeader()`; Windows `GetModuleHandleExW`); in a library it prints a `warning:` and returns. Every lookup failure answers "library".
- **sentinel-qa:** no BLOCK, no loader-lock deadlock (glibc `dl_iterate_phdr` takes `dl_load_write_lock`, not the `dl_load_lock` `dlopen` holds; both recursive). Its two CONDITIONAL findings were real and are fixed: the first version trusted "first object = main program" (false on bionic; glibc `dlmopen` walks only the caller's namespace) and `_dyld_get_image_header(0)` (dyld can put an inserted dylib there). Measured: the first-object rule kills a `dlmopen(LM_ID_NEWLM)` host with 132; the `AT_PHDR` rule survives.
- **Probe in CI:** `scripts/cpu-guard-library-probe.sh`, job `cpu-guard-library`: `dlopen` host survives with the warning, `dlmopen` host survives, v4 executable exits 132, all under `qemu -cpu Haswell`. Disable runs: the pre-fix guard fails leg 1; the first-object rule fails leg 2. Unit tests pin both sides of the lookup (a test binary is its own executable; libc's `malloc` is not).
- **Unsafe inventory, all four confirmed safe-code OOB paths now closed:** `row_mut` (asserts), `sgemm/dgemm_blocked` (`assert_c_extent`), `int8_gemm_amx_tiled` (shape + AMX asserts), plus `dot_i8` from #349. Tests read panic messages and pass in debug and `--release`; each fix reverted turns its test red in `--release`.
- **AMX rung** in `simd_runtime/cpu_ops.rs` now requires `avx512f && avx512vnni`, the features of the kernels it installs.
- **Co-research map:** `.claude/knowledge/coresearch-2026-10-11-simd-fleet.md` — every point of the earlier fearless_simd / Accelerate / unsafe listings marked CLOSED / LOOSE / EXCLUDED, 27 crosswalk ideas, low/high/heavy fruit with probes. Two earlier "loose" rows are actually closed by measurement (array-backed AVX2 integer types: blackboard (15)/(18)). Other-repo items are recorded there, not pushed.
- **Open:** 18 facade types in no parity crate; `mul_add` not bit-identical across realizations (wasm); aarch64 guard; 95 runtime-detect sites unclassified; ladybug "generic" slice floors at AVX2; MedCare/q2 v4 Railway images unverified against the host CPU.

## 2026-10-10 — the three `PackedDatabase`s (stroke split pinned)

- **`PackedDatabase` ×3 is not a duplicate.** `packed` (fixed 128/384/1536 + an index) and `cascade` (width-derived split) lay out the same strokes at 2048 bytes, now pinned by `stroke_split_equals_the_cascade_split_at_2048` (red if cascade's split point moves); they keep separate query paths. `cam_pq::PackedDatabase` holds 6-byte CAM codes and shares only the name. Doc cross-links added; not merged.
- **Withdrawn the same day:** `mask_row_window` (signed `i64` column) and `bit_sliced_weighted_count` (signed sum over positive/negative planes). Signed masks are not part of this facade. A 256×256 tile is the palette256 × palette256 address (`u8:u8`), answered by 256×256 distance/compose tables, not by geometric windows.

## 2026-10-10 — x86-64-v2 realization (SSE4.2 without AVX) via the scalar backend

- **What:** an eighth realization, selected at compile time by `all(target_arch = "x86_64", target_feature = "sse4.2", not(target_feature = "avx"))`. You get it with `target-cpu=native` on a v2-only CPU (Nehalem/Westmere, Silvermont-class Atom, VMs that hide AVX) or with `.cargo/config-v2.toml`. `simd.rs` routes this arm to `simd_scalar.rs`: the AVX2/AVX-512 types wrap 256/512-bit registers and cannot be the v2 realization, so plain arrays that LLVM compiles to SSE are used instead. Baseline x86-64 builds (no SSE4.2) are unchanged: they keep the AVX2 arm and the `cpu_guard` AVX2 floor, which now exempts `sse4.2 && !avx2` (the AVX and v2 arms together).
- **API gap closed in `simd_scalar.rs`:** `F32Mask16::to_bitmask` and `F32x16::gather` (unsafe, same contract as the AVX2 polyfill). sentinel-qa: `gather` CONDITIONAL, satisfied by the SAFETY comment added at the one call site in `hpc/cam_pq.rs`; `to_bitmask` PARITY-OK.
- **Evidence:**
  - `scripts/masking-parity.sh v2-qemu` passes all 15 groups under `qemu-x86_64-static -cpu Nehalem`. The objdump witness finds no `%ymm`, `%zmm`, mask register, or VEX op on xmm. Disable run: with the `simd.rs` routing reverted, the binary SIGILLs under Nehalem.
  - Per-test sweep of all 2541 v2 lib tests, each as its own process under Nehalem: 28 SIGILLs, all in `simd_avx2`'s own test modules (`tests`, `u8x32_tests`, `f16_precision_tests`), which call AVX2 intrinsics directly. No library path faulted. Those modules are gated off v2 (36 tests). Full v2 suite afterwards: 2474 passed, 0 failed, 31 ignored.
  - Clippy `-D warnings` clean on v2, v3, v4, avx and baseline. Codegen witness avx2/avx512 PASS. fmt clean.
  - New CI row `realization/v2` runs the parity arm, the objdump witness and the SIMD unit tests under Nehalem.
- **Open:** `crate::simd_avx2` stays public on v2 builds and nothing checks for AVX2 at startup there, so a direct caller SIGILLs. Documented in the `simd.rs` module doc; the safe path is the `crate::simd` re-exports.

## 2026-10-10 — `tests/splat3d_correctness.rs`: clippy 1.99 clean under `--features splat3d`

- Five lints, all in the test file: an unneeded `mut` on a closure, an over-precise f32 literal (`0.28209479177387814` → `0.282_094_8`; same bits, `0x3e906ebb`), and three `chunks_exact(3)` → `as_chunks::<3>().0.iter()`.
- No behaviour change: `cargo test --features splat3d --test splat3d_correctness` 5/5.
- The file is `#![cfg(feature = "splat3d")]`, so a plain `cargo clippy --test splat3d_correctness` compiles nothing and reports success. The feature has to be on to see these lints.

## 2026-10-10 — `simd_avx.rs`: AVX-without-AVX2 realization (Sandy/Ivy Bridge, Bulldozer–Jaguar), plus three pre-existing x86 fixes

- **What:** a seventh realization, selected at compile time by `all(target_feature = "avx", not(target_feature = "avx2"))`. You get it with `target-cpu=native` on such a CPU, or with `.cargo/config-avx.toml` (`sandybridge`). The types and the `simd.rs` exports are unchanged; the 49 AVX2-only items in `simd_avx2.rs` and 19 in `simd_avx512.rs` are cfg-gated, and `simd_avx.rs` supplies the same methods from SSE2–SSE4.1 halves plus AVX1 float-domain ops. There are no runtime feature checks. The `cpu_guard` AVX2 startup floor applies only when the AVX2 arm is compiled in. Baseline builds (no `avx` cfg) are UNCHANGED: they keep the AVX2 arm and the floor. Whether the SSE tier should take them over is an open operator question.
- **Evidence:**
  - `scripts/masking-parity.sh avx-qemu` passes all 15 groups under `qemu-x86_64-static -cpu SandyBridge`, with header `avx2=false avx512f=false`.
  - 422 `simd` lib tests pass on that arm under qemu.
  - The CI `realization/avx` row runs both, plus an objdump witness. The witness checks the parity binary for AVX2 integer ymm ops, FMA3 and F16C, and finds none. It can fire: the AVX2-op check finds 20,162 hits on a v3 binary. Its FMA/F16C check has never been seen to fire, because the parity program never calls `mul_add`; the unit test under qemu covers that case instead.
  - Clippy `-D warnings` is clean on v3, v4, avx and baseline. Lib tests pass on v3 (2510) and v4 (2561). Codegen witness avx2/avx512 and parity v3/v4 PASS.
- **sentinel-qa BLOCK, fixed:** `F32x8::mul_add` called `_mm256_fmadd_ps` ungated, and F32x8 is exported on this arm, so a Sandy Bridge build faulted. It now has `cfg(target_feature = "fma")` with a per-lane `f32::mul_add` fallback (fused, one rounding). Test `f32x8_mul_add_is_fused` separates fused from unfused rounding. Disable: forcing the FMA body on the AVX build gives SIGILL under qemu. The F16C sites in `simd_avx512.rs` are runtime-detected and need nothing.
- **Pre-existing bugs found and fixed:**
  - `simd_avx2::dot_i8`, a safe `pub fn` with no in-tree callers: `vpmaddubsw` saturated at `a = b = 127` (4080 instead of 516128), and a shorter `b` was read past its end. This is inventory row 410. Both arms now use `pmovsxbw` + `pmaddwd`, fold into an i64 every 16,384 chunks, and sum over `min` length. Test `simd_avx2_dot_i8_is_exact` is red on the old code on both arms.
  - Five x86 256-bit methods had **no test on any stable arm**: `U16x16::{mullo, blend_epi32}`, `U8x32::shuffle_bytes`, `I8x32::cmp_gt` and `I16x16::cmp_gt`. Found because their disable runs stayed green. Test `x86_256bit_integer_methods_match_scalar` now checks them against scalar references on every x86 arm.
- **Disable runs on `simd_avx.rs`, all red, each restored:** cmpgt bias dropped (6 tests), `reduce_min` shuffle, saturating sub → wrapping, `transpose8` unpack swap, blend operand swap, I8 cmp_gt operand swap, I16 cmp_gt half swap, shuffle operand swap, mullo → mulhi. The first run of the I16 half swap crashed qemu itself (`QEMU internal SIGSEGV`) under the multithreaded harness. That is not a detection; single-threaded, the assertion fails as it should.
- **Unsafe:** 29 new blocks in `simd_avx.rs`, all SAFETY-commented, verdict IRREDUCIBLE. They are appended to `.claude/knowledge/unsafe-inventory/sites.tsv` with a README addendum.
- **Open:**
  - The SSE-tier scope decision (all non-AVX builds vs only v2 builds).
  - The `saturating_abs` SSSE3 patch, awaiting approval.
  - `dot_i8` changed its results; it has no in-tree callers, so the effect on external consumers is unknown.
- **Plan:** `.claude/plans/simd-avx1-backend-v1.md`.

## 2026-10-08 — `PillarReport::deferred` + `certified()`; `Cascade::query` documents that Stroke 1 can drop true hits

- **Pillars:** Pillar-15/16/17 run no probe but report `passed = true`. A gate on `passed` counted them as certified. `PillarReport` now has `deferred: bool` (true only for those three) and `certified() = passed && !deferred`. `print()` shows `DEFERRED`. `passed` keeps its meaning, so existing callers do not change.
  - Breaking for code that builds `PillarReport` with a struct literal: add `deferred: false`. All 18 in-tree literals are updated.
  - Pinned by `deferred_pillars_are_not_certified`: 12–14 certified, 15–17 deferred, and `deferred` agrees with `n_paths == n_hops == 0` on every report.
- **Cascade:** `Cascade::query`'s Stroke 1 drops any candidate whose scaled prefix estimate exceeds `threshold + 3σ`. Nothing falls back to an exact check, so a hit within the threshold whose differing bits sit in the prefix is lost. This is how a statistical cascade works, so the behaviour stays. The doc now says recall is not guaranteed and that returned hits are exact.
  - Pinned by `stroke1_drops_a_prefix_heavy_true_hit`: 400 bits in the prefix are dropped, the same 400 at the tail are kept, and 127 fillers keep the warm-up σ small.
- **Disable runs, both red, both restored:**
  - `certified()` returning `passed`;
  - Stroke 1 also admitting `d <= threshold`.
- **Also:** the `SplitMix64::new` doctest failed under `deny(warnings)` because of an unused `mut`. Fixed.
- **Not fixed (pre-existing, unrelated):** clippy errors in `tests/splat3d_correctness.rs` under `--tests`.
- **Source:** lance-graph board `2026-10-08-mexhat-bucket-cascade-probe.md`, which flagged both behaviours.

## 2026-10-08 — `PowerSums::checked_affine`, `CrossPowerSums::checked_affine`: power sums of an affine image from the sums alone

- **New** (both in `src/simd_masking_ops.rs`, reached through `ndarray::simd`):
  - `PowerSums::checked_affine(a, b)`: the sums of `a·x + b`;
  - `CrossPowerSums::checked_affine([a, b, c, d], [tx, ty])`: the sums of `A·(x, y) + t`, using `S' = A·S + n·t` and `M' = A·M·Aᵀ + A·S·tᵀ + t·Sᵀ·Aᵀ + n·t·tᵀ`.

  Both use checked `i128` arithmetic and return `None` instead of wrapping. Each field is narrowed back to its declared width (`i64` / `u128` / `i128`).
- **Why:** the lance-graph `algebraic_recipe_probe` (D-ART-1, merged in lance-graph #1418) measured three things:
  - composed affine chains over these summaries are bitwise equal to materialise-and-fold;
  - the summary path is 2.5–4× cheaper than materialising the transformed rows;
  - a warm summary transform costs 14 ns, independent of the row count.

  Before this, nothing in ndarray or lance-graph transformed a summary. I read every `impl` block on `origin/master` 36ce111: only `checked_merge`, `x()` and `y()`. lance-graph's `jc::stats` only reads summaries.
- **Precondition, in the docs and pinned by a test:** the group key must not depend on a transformed column. With `x ≥ 0` as the key, shifting x by 20 moves rows between groups, so per-group transforms differ from the truth.
- **Evidence:**
  - 400 random cases match a fold of the transformed rows through `masked_group_cross_power_sums_i32`. Each case has 1–300 rows, coefficients in [−5, 5] (reflections included) and translations in [−100, 100], under random masks and 3 groups. The univariate form is checked against the x marginal.
  - Composition: two calls equal one call with `A2·A1` and `A2·t1 + t2` whenever both succeed. Failure need not agree: translating by `i64::MAX` and back fails stepwise but is the identity composed (pinned, after review). The identity map leaves the sums unchanged, and the zero map leaves only the translation.
  - Overflow refuses in every narrowed field; 2 doctests.
- **Disable runs, all red, each restored:**
  - dropped the `2·tx·(A·S)x` term;
  - dropped the `ty·(A·S)x` cross term;
  - dropped `n·tx`;
  - dropped the univariate `2ab·Σx`;
  - `as i64` instead of the checked narrowing, separately for `sum_x` and for `sum_y`.

  The first overflow test was vacuous: its translation already overflowed the square, so the `i64` narrowing it claimed to test never ran. The `as i64` disable stayed green, which is how it was found. The fixture was rebuilt so that only the narrowing can refuse (`n·t = 3·2^62`).
- **Full run:** `cargo test -p ndarray --lib` passed 2547 (32 ignored), with debug 0. clippy `-D warnings` and fmt are clean. Scalar code with no target-specific paths.
- **Not done:** a batch form over many groups; a float variant; a rotation by `PhaseLut` turns, which needs real-valued coefficients and so is a different contract.

## 2026-10-08 — `hpc::phase`: phases in turns, a `(cos, sin)` LUT with stated error bounds, a drift-free accumulator

- **New:** `src/hpc/phase.rs`, re-exported from `ndarray::simd`:
  - `turns_from_radians` / `radians_from_turns`: a phase is a `u32` in turns (`2^32` = one rotation), so `3θ` is `p.wrapping_mul(3)` and wraparound is free;
  - `PhaseLut` (`2^bits` `[cos, sin]` pairs, `bits` in 2..=20) with `nearest`, `lerp`, `lerp_batch`, and per-component bounds `nearest_error_bound()` (`π/2^bits` + f32 rounding) and `lerp_error_bound()` (`h²/8` + 4·f32 epsilon);
  - `phase_lut_4096()`, a shared 32 KB table;
  - `PhaseStep { start, step }` with `at(n) = start + n·step` mod one turn, and `from_radians` reporting the representable-step offset.
- **Why:** the lance-graph `phasor_trig_probe` (D-PHT-1, merged in lance-graph #1416) measured interpolation at 2^12 entries:
  - same accuracy as f32 `sin_cos` (4.6e-7 vs 5.1e-7 relative);
  - about 4.5× faster than f32 `sin_cos` and 12× faster than f64 (x86-64-v3, release);
  - an integer accumulator has no drift by construction, while an f32 complex recurrence reached 1.95 units on R = 100 after 1M steps.

  ndarray had no phase LUT, no CORDIC and no SIMD `sin`/`cos`. `vml::vscos`/`vssin` call scalar `cos`/`sin` per lane.
- **Not SIMD:** the lookups are scalar. A gather-based batch path is a separate, unmeasured step.
- **Evidence:**
  - 10 unit tests, 20 doctests;
  - bounds are checked two-sided: never exceeded, and not vacuous (nearest reaches > 0.5 of its bound, lerp > 0.1 at ≤ 12 bits);
  - the last interval interpolates into entry 0; `wrapping_mul(3)` equals `3θ mod 2π`;
  - conversions round-trip and wrap, and NaN maps to 0;
  - 1M accumulator steps equal the closed form, and the looked-up point stays within the bound.
- **Disable runs, all red, each restored:**
  - nearest without the half-step rounding;
  - lerp without the wrap into entry 0;
  - the lerp bound without the chord sag;
  - `at` ignoring `start`.
- **Full run:** `cargo test -p ndarray --lib` passed 2543, with debug 0. clippy `-D warnings` and fmt are clean. Only the native realization was run, and the code has no target-specific paths.
- **Next (not done):**
  - a SIMD gather batch (`lerp_batch` over `U32x16`), measured against the scalar loop;
  - lance-graph consumers switching to `ndarray::simd::PhaseLut`.

## 2026-10-04 — `ternary_match_strided16_to_mask`: the 16-byte strided care match

- **New:** `simd::ternary_match_strided16_to_mask(bytes, first_offset, stride, count, &[u8;16], &[u8;16], out)`, the full-width sibling of the 12-byte `ternary_match_strided_to_mask`. All 128 bits participate. Same execution model: scalar LE gathers, `U64x8` ternlog `XOR_AND` on two `u64` halves, scalar tail, full overwrite. No population-sized scratch. The 12-byte kernel is unchanged.
- **Why:** lance-graph mask-risc matches a 12-byte facet payload in place; a 16-byte care match needed extracted hi/lo `u64` columns (materialisation). Consumer exposure follows in a dependent lance-graph PR.
- **Evidence:** byte-wise reference test across 9 care masks (none, all, first, last, 64-bit boundary, 4 random) × 9 row counts × strides 16/24/512 from a misaligned offset; a byte-15-only difference misses under full care while the 12-byte matcher calls it a hit; out-of-bounds panic; doctest. Disable runs all red: bytes 12..15 ignored, low-half care ignored, no tail, high half ignored in the vector path. clippy `-D warnings` clean. Only the default dispatch was run locally; `simd-matrix.yaml` covers the other realizations.

## 2026-09-30 — `group_walk` becomes a (group,row) visitor; `PowerSums` + `masked_group_power_sums_i32{,_via,_pair}`

- **Walker:** the private `group_walk` now takes `groups: usize` and `fold: FnMut(group, row)`; it never sees a sink. Its `i64` slot was an accident of the first folds, not part of what it does. All 15 call sites were migrated mechanically (`|k, i| out[k] = …`, passing `out.len()`); no public signature changed.
- **New:** `#[repr(C)] PowerSums { n: u64, sum: i64, sum_sq: u128 }`, the degree-0/1/2 power sums, exact integers, deliberately free of statistical vocabulary (meaning is jc's job upstream). Three kernels share one fold. Compile-time layout pin: size 32, offsets 0/8/16, align == `align_of::<u128>()` (16 on x86_64/aarch64, 8 on some cross targets; pin `align(16)` explicitly if it ever crosses an ABI), plus the arithmetic Σx row bound `(2^32-1)·2^31 ≤ i64::MAX`.
- **Why this shape (scratch benchmark before the change: 72 cells of resident/via/pair keys × mask density 1/50/100 % × K 1…65 536 × realistic/extreme values, median of 15 reps, two runs):** the existing sum through the new visitor ran at 0.994× the old walker; a slot-generic walker compiles to the same 79-instruction stream as the visitor with a record sink, so the visitor dominates at zero cost. A record (AoS) beats three lanes (SoA) by 1.37× (median) at K = 65 536 and up to 2.5× on pair keys: one cache line per row instead of three, and 2 stack reloads in the hot loop instead of 6. Three separate passes cost 2.17× (median). Unexplained, reproducible in both runs: SoA beats AoS by ~35 % on dense resident/via keys at K = 16. Recorded, not chased; the decision does not depend on it.
- **Evidence:** 9 new tests against an independent per-row i128/u128 oracle (resident/via at 7 lengths × sparse/half/dense masks; pair with both drops; an unreached group stays zero; agreement with the count/sum folds; accumulate; an extreme fixture whose exact Σx² > `u64::MAX`, asserted from the oracle first; 2^20 × `i32::MIN` exact). **Disable run** (Σx² truncated to u64 in the fold): exit 101, the 4 exactness tests red, the 5 others green. Even the ordinary randomized fixture overflows u64, so the width is needed on realistic data too. Full `cargo test --lib` 2516 passed; group doctests 17/17; clippy `-D warnings` and fmt clean.
- **Next (not done):** mask-risc `GroupFold::PowerSumsI32` + `Out::PowerSums`, reusing `Value::GroupReduced` (no new Value variant), with an oracle arm and differential tests; only after that is green does R2IL get a byte. No real-crate codegen witness has been run for the walker yet; the no-regression figure comes from the scratch copy.

## 2026-09-25 (2) — encryption: Argon2 KDF + envelope behind a default-on `kdf` feature

- `crates/encryption`: `argon2` is optional; `kdf = ["dep:argon2"]`, `default = ["kdf"]`,
  `wasm-bindings` implies `kdf`. `kdf`, `envelope` and the root `seal/open/KdfParams/EnvelopeError`
  re-exports are gated.
- Why: the only in-tree consumer (OGAR `ogar-encryption`) owns its KDF + envelope on argon2 0.6
  (the AdaWorldAPI/password-hashes fork) and needs only aead/hash/sign/channel here. With
  `default-features = false` argon2 0.5 is no longer compiled into it.
- Verified: `cargo test -p encryption` green with default, `--no-default-features`
  (12 + 28, argon2 absent from `cargo tree`), and `--features wasm-bindings`; clippy
  `-D warnings` clean with no default features; wasm32 check green.
- Loose end: OGAR moves its wasm bindings onto its own argon2-0.6 envelope (separate PR).

## 2026-09-25 — U64x8::transpose8: the one physical routing step argon2 needs

`U64x8::transpose8([U64x8; 8]) -> [U64x8; 8]`, `out[i]` lane `j` == `rows[j]` lane `i`, on all six realizations. AVX-512: 8 unpack + 16 `vshufi64x2` (24). AVX2: four 4×4 blocks, `unpack` + `vperm2i128`. NEON / wasm: 32 `vtrn1q`/`vtrn2q` or `i64x2.shuffle` on 2×2 blocks. Scalar / nightly: the index map.

**Why a transpose and not a lane rotation (folding doctrine: move the city only when physics forces it).** A teleport count over argon2's `Block::compress` (a word teleports when its lane changes between stages, 8 lanes, register choice free): the vertical layout (lane = permutation) costs **0** inside each pass, because BLAKE2b's diagonal `G(v0,v5,v10,v15)` is register renaming, and 112 at each of load, row→column and store (336). The horizontal "reference" layout costs 480 (96 per pass just for diagonalization); a greedy per-stage optimum 432. Row→column is the irreducible rendezvous: a column `G` reads rows 0,2,4,6, which sit in four different lanes. Load and store are only canonicalization: storing argon2 blocks transposed carries the map across calls and leaves 224. Teleports are not the only cost — control steps and backend (AVX-512 vs AVX2 shuffle cost) count too; measure per tier.

**Evidence:** `simd::tests::u64x8_transpose8_matches_the_index_map` (64 distinct words, fixture asserted non-symmetric, involution) passes native AVX-512 and pinned v3; `neon-parity.sh` (qemu) and `wasm-parity.sh` (node) pass with new check `0x310`. **Disable runs, all red:** AVX-512 stage-3 chunk select `0x88→0xDD`; AVX2 `vperm2i128 0x20→0x31`; NEON `vtrn2q→vtrn1q` (rc 784); wasm `<1,3>→<0,2>` (rc 784). Full `cargo test --lib` native: 2483 passed. clippy `-D warnings` clean native and v3. Not run: nightly-simd arm.

**Next:** argon2 fork `compress_simd` — load, row pass, `transpose8` ×2, column pass, `transpose8` ×2, XOR, store, all in registers; then the transposed block storage layout (changes `Block::as_ref()` contents — needs a decision).

## 2026-09-24 (2) — U64x8::mul_lo32: the widening lo32×lo32→u64 multiply (argon2 BlaMka)

Added on all six realizations: AVX-512 `_mm512_mul_epu32`; AVX2 `_mm256_mul_epu32` per half; NEON `vmovn_u64` + `vmull_u32`; wasm `i32x4_shuffle::<0,2,0,2>` + `u64x2_extmul_low_u32x4`; scalar reference loop; nightly masked `core::simd` multiply. Unblocks argon2's BlaMka (`a + b + 2·lo32(a)·lo32(b)`), which `ogar-encryption` → a2ui sessions and ogar-auth logins run; also the limb multiply radix-2²⁶ Poly1305 / curve25519 need.

Why intrinsics, not portable source, on AVX-512 and NEON: the LLVM probe (see the 2026-09-24 inventory entry) showed the portable form in BlaMka's add chain lowered to `VPMULLQ` on x86-64-v4 and stayed scalar `madd` on aarch64.

**Evidence:** `simd::tests::u64x8_mul_lo32_matches_scalar` (every operand lane has non-zero high bits and is asserted to differ under a full 64-bit multiply; 5 lanes exceed 32-bit products; commutativity; RFC 9106 fBlaMka) passes native (AVX-512) and pinned v3; `neon-parity.sh` (qemu) and `wasm-parity.sh` (node) pass with the new `0x30F` check. **Disable runs, all red:** AVX-512 → `_mm512_mullo_epi64` fails lane 0; NEON high-half `vshrn` → rc 783 (0x30F); wasm `<1,3,1,3>` shuffle → rc 783. Full `cargo test --lib` native: 2478 passed. clippy `-D warnings` clean native and v3. Not run: the nightly-simd arm (no nightly toolchain here; CI's nightly rows cover it).

**Trap found:** `cargo --config X clippy` does NOT apply `X` — `clippy` is an external subcommand and cargo does not forward `--config` given before it. Measured: rustc ran with `target-cpu=native` only. `cargo clippy --config X` works (`native` then `x86-64-v3`, last wins). `cargo --config X test` is fine (built-in subcommand). A "v3 clippy" run the first way silently re-checks the native tier.

**Next:** vendor `argon2` and give `Block::compress` a vertical `U64x8` lane (8 independent G's per register; rotates already exist); RFC 9106 vectors as the oracle.

## 2026-09-24 — per-CPU SIMD inventory generated from LLVM's TableGen source

`tools/gen_llvm_inventory.py` reads llvm-project's `X86.td`, `AArch64Processors.td`, `AArch64Features.td` (plus the instruction/predicate `.td` files) at the `llvmorg-*` tag matching `rustc -vV` (22.1.8 under the pinned 1.98.1), resolves every processor's features, and writes `tools/llvm-inventory/inventory.json` + `.claude/knowledge/llvm-cpu-inventory.md`. Same pattern as `gen_ternlog_bodies.py`: committed output, generator as provenance; default mode exits 1 if the output is stale.

**Verified, not asserted:** `--verify-rustc` compares EVERY CPU (92 x86, 99 aarch64) with rustc's own `--print cfg -C target-cpu=...` over all features stable rustc exposes (56 / 37), using rustc's own Rust↔LLVM name table parsed from `rustc_codegen_llvm/src/llvm_util.rs` at the pinned release. 191/191 agree. The comparator failed first and drove five real fixes: `!listremove`; `Architecture64` implied list is the first list arg, not the last; aarch64 arch DefaultExts are part of rustc's cfg (apple-m4 `ssbs`); x86 ABI baseline `sse/sse2` is target-level; **tune records imply ISA features** (`TuneOryon` → FullFP16/FP16FML/SPE).

**Findings the table makes visible (for crypto dispatch):**
- `x86-64-v3` (our portable baseline) has no `aes` and no `pclmul` — compile-time dispatch cannot reach AES-NI or PCLMULQDQ on the v3 build.
- `haswell` in LLVM has `pclmul` but not `aes`; `arrowlake` has `avxifma` (VEX IFMA) without AVX-512.
- aarch64 `neoverse-v2` (Graviton4/Grace) and `cortex-x925` have no `aes` → no hardware AES and no 64-bit PMULL without an explicit `+aes`.

**Primitive rows** (mul_lo32, var shift/permute u32, IFMA, clmul, AES round) name the LLVM instruction def and gating predicate; the generator ASSERTS they still exist in the `.td` files, so an LLVM rename fails loudly.

**Loose ends:** the `backend` column mirrors the `simd.rs` cfg ladder by hand (not parsed); no wasm rows (wasm has no processor table); no CI job runs the staleness check yet; rustc builds on rust-lang's LLVM fork (`rustc/22.1-2026-05-19`) — its AArch64 `.td` files matched the upstream tag byte-for-byte here, and `--verify-rustc` is the guard if that ever diverges.

## 2026-09-23 (21) — ternlog → Count/Any without a mask: a slice loop, NOT a new ISA primitive

Question asked (lance-graph #1270 prompt): what is the smallest T1 operation that lets an arbitrary 2/3-input Boolean membership END in Count/Any without writing a mask — and does existing `U64x8` composition already do it register-only?

**Answer (MEASURED): the composition exists on every realization; only the slice loop was missing.** `U64x8::{ternlog::<IMM>, popcnt, +, |, reduce_sum}` are present on avx512 / avx2-polyfill / scalar / neon / wasm, so no backend code is added. Added two slice functions to `simd_masking_ops.rs` + the facade, built only from those methods:

- `mask_ternlog_popcount::<IMM>(a, b, c) -> u64` — `Σ popcount(ternlog(a,b,c))`, lane-wise accumulate, one `reduce_sum`.
- `mask_ternlog_any::<IMM>(a, b, c) -> bool` — OR-accumulate, horizontal test once per block of 8 chunks.

Word-level contract (both): every bit of every word counts, exactly as `popcount_batch_u64`/`mask_any` over the materialized `mask_ternlog` result would; an odd `IMM` sets the last word's dead tail bits and they count (caller masks the last word). Register PADDING never counts — the tail runs through the packed op and only the live lanes are read, because `ternlog(0,0,0)` is all-ones for an odd table (pinned by `mask_ternlog_folds_never_count_register_padding`, NOR3 over 9 words).

Evidence: `examples/ternlog_fold_probe.rs` (M = materialize+reduce, R = register fold, S = scalar fused), `AND2_OR`. Count M/R: avx2 1.27–1.50×, avx512 1.90–1.94×. Any M/R (all-zero worst case): avx2 3.2–6.2×, avx512 2.6–4.4×. A per-chunk Any test LOST to M on avx2 at 16K words (0.91×) — hence the block. S ≈ R on avx2 and at the memory-bound avx512 size: the win is not writing the mask, not SIMD per se.

Tests: `mask_ternlog_folds_match_the_materializing_pair_for_all_256_tables` (all 256 tables × 14 lengths × dense/sparse, against the exact pair they replace), padding test, two length-mismatch panics. Parity: `slice_ternlog!` in `crates/simd-masking-parity` now also checks both folds (`0x69x` count, `0x65x` any); green on native v4, native v3, neon-qemu, wasm, wasm-scalar.

Consumer: lance-graph-mask-risc fused terminal `MaskOp::{And,Or,Xor,AndNot,Ternlog} → Count/Any`.

## 2026-09-21 (20) — six index-addressed mask primitives (0xDxx): gather / scatter-or / keyed group-sum (direct + via index) / indexed equality / ORDERED key-run distinct fold

All in `simd_masking_ops.rs` + the `simd::` facade, documented in ADDRESS terms only (`index` / `table` / `keys`; no join, foreign-key, semijoin, table-name or ERP vocabulary — T1 does not know what a consumer means by an index lane). All are deliberately scalar bit-walks: permutations/scatters indexed by data, not a fixed stride, so none of this crate's backends can vector-load them (same shape as `masked_strided_group_sum`, which is NOT a keyed group-by — it sums one record's own byte-groups into a scalar; zero callers of it are affected).

- `mask_gather_u32(src, src_rows, index, out)` — bit `i` of `out` = bit `index[i]` of `src`, zero-fallback out of range, full overwrite of `out`. Survival condition: `src` is resident state, `out` a tile of the caller's scratch.
- `mask_scatter_or_u32(src, index, out, out_rows)` — OR through `index` into `out`; ACCUMULATES (the caller zeroes once). Survival condition: `out` is the demanded sink or the accumulator of the fold whose scalar leaves — never a buffer another pass reads back.
- `masked_group_sum_i32(mask, keys, values, out)` / `masked_group_sum_i32_via(mask, index, table, values, out)` — one-pass keyed segmented sum, key read directly or through `index`→`table` (fused; no remapped key lane of N is materialised). Accumulate.
- `eq_u32_via_to_mask(index, table, v, out_words)` — `index[i] < table.len() && table[index[i]] == v` packed as a mask; full overwrite like gather.
- `masked_key_run_count_u32(keys, mask_words, &mut KeyRunCarry) -> Option<usize>` — on a NON-DECREASING key lane, the count of distinct keys among selected elements as a run fold with an O(1) carry (`KeyRunCarry { key: Option<u32>, hit: bool }`, two scalar fields; `finish()` closes the last run). Any descent — checked over EVERY key, selected or not (`1 2 1` with `1 0 1` selected is the pinned whole-lane counterexample) — returns `None` and leaves the carry exactly as on entry (the walk commits a local copy only on `Some`). Contiguous-but-unsorted (`3 3 1 1`) is refused too, deliberately: order is the one contiguity certificate checkable with O(1) state in the same pass. Nothing is ever over-counted.

Fold kernels accumulate into the caller's sink and never zero it (operator ruling, same day): every unit test prefills `out` explicitly and each accumulating function has two-sided tests (a preloaded slot survives beside the call's own contribution; a second call sums/unions on top), disable-verified red-then-green by temporarily restoring the whole-buffer zero.

Parity: `check_gather_scatter_group` in `crates/simd-masking-parity` — `0xD0x`/`0xD1x`/`0xD2x` gather/scatter/group-sum (+ accumulation checks `0xD11`/`0xD22`/`0xD32`), `0xD3x` via-index group-sum, `0xD40` indexed equality, `0xD50` run fold threaded across uneven tiles vs a seen-set reference, `0xD51` a sorted lane is never refused, `0xD52` one descent is refused, `0xD53` a refused call leaves the carry unchanged. All against naive per-element references, disable-verified red-then-green.

Consumer: lance-graph-mask-risc (`Gather`, `ScatterOrU32`, `GroupSum*`, `Pred::EqU32Via`, `CountKeyRunsU32` → `ExecError::LaneNotOrdered`).

## 2026-09-17 (19) — G8 named: a tree-depth column (`lzcnt(bswap(x)) >> 2`) is the missing primitive for basin-local ranking; popcount is only its tie-break

Filed, not built. Full text in `masking-ops-state.md` § OUTLOOK G8 and the
2026-09-17 EPIPHANIES entry. Two things for the next session:

- **Loose end:** the gate is a named consumer call site that ranks by depth.
  Candidates: lance-graph `FacetCascade` tail ranking (basin-local similarity)
  and `NiblePath::common_prefix_depth` (the packed-`u64` carrier where this
  `lzcnt` IS the fold — `ISS-NIBLEPATH-FOLD-IS-CARRIER-2-UNMASKED`). Either
  one, once it exists as a call, licenses the build.
- **Decision recorded:** do NOT add a `popcount` variant for this; the existing
  `popcount_batch_u64` already serves the tie-break. The gap is `lzcnt` (+
  `bswap`), and (8) on the lance-graph board had already named the `lzcnt`
  half.

Consistent with (18): stripping HEEL/HIP makes the operand start power-of-two,
so the tail-padding question never arises for this op.

## 2026-09-16 (18) — the tail OPTIMISATION IS INERT ON EVERY POWER-OF-TWO POPULATION >= 512 ROWS, including the 4096-row tile

Established before writing the rewrite (15)-(17) argued for, and it changes
whether that rewrite is worth doing at all. No code; this entry is the gate.

### The arithmetic

A mask over `n` rows is `ceil(n/64)` words (`lgj-abi`'s `mask_words_for`, and
this file's own `mask_words_for`). The facade's algebra ops walk `U64x8`, so a
TAIL exists only when `words % 8 != 0`. For a power of two, `words = 2^(k-6)`,
and `2^(k-6) % 8 == 0` for every `k >= 9`. So:

| rows | words | tail | tail SHARE of the op | what the REWRITE would WIN |
|---:|---:|---:|---:|---:|
| 64 | 1 | 1 | 100 % | 67 % |
| 128 | 2 | 2 | 100 % | 67 % |
| 256 | 4 | 4 | 100 % | 67 % |
| **512** | **8** | **0** | **none** | **none** |
| **4096** | **64** | **0** | **none** | **none** |
| 10 000 | 157 | 5 | 73 % | 49 % |
| 65 536 | 1024 | 0 | **none** | **none** |
| 1 000 000 | 15 625 | 1 | 2.6 % | **1.7 %** |
| 16 777 216 | 262 144 | 0 | **none** | **none** |

⊘ **Two corrections, both codex on #316, both to this table and its headline.**

**(a) The headline dropped its own condition.** It read "inert on every
power-of-two population". False below 512 rows: 64/128/256 rows are 1/2/4
words, so `words % 8 != 0` and the tail is the WHOLE op. The derivation right
above the table says `k >= 9` and the prose below said "at or above 512 rows" —
the TITLE is what lost it, which is the fourth level of this session's one
defect class: after a label outrunning its accumulator, a claim outrunning its
evidence and a measurement outrunning its regime, **a headline outrunning the
derivation directly beneath it.**

**(b) A SHARE is not a WIN, and this entry conflated them.** The 16 ns is the
padded tail's share of the current op; the rewrite does not remove it, it
replaces it with #315's measured fixed-step tail of **5.33 ns**. So the win is
`(16 − 5.33) / current`, and every share figure overstated it by exactly
`16 / 10.67 = 1.5×`. At a million rows: current `1953 × 0.31 + 16 ≈ 621 ns`,
win `10.67 ns ≈ 1.7 %` — not 2.6 %.

**Every power-of-two population at or above 512 rows has NO TAIL AT ALL**, and
this workspace's shapes are overwhelmingly powers of two — the 4096-row tile,
the 64-word mask, the 512-byte node, the 4096-centroid codebook.

### What this does to (15)-(17)

Those entries are not wrong; they are **scoped narrower than they read.** The
probe swept `base = 8` and `base = 64` WORDS — 512 and 4096 rows — plus `k` of
1..7, i.e. exactly the small end, and its "7 of 8 mask sizes have a tail" is a
statement about ARBITRARY sizes. The consumers' sizes are not arbitrary.

So the honest reading of the merged measurement:

- "the padded tail is routinely larger than the work it trails" — true **at
  8-71 words**, which is 512-4544 rows.
- On a million-row table the same tail is **2.6 %**.
- On the canonical 4096-row tile it is **0 %** — the op has no tail to pay for.

### Consequence: the 11-function rewrite is NOT justified yet

It would touch a hot facade across six realizations to win 0 % on the canonical
shape, ~2.6 % on a large arbitrary one, and a lot on sizes like 10 000 rows.
Whether that last case is real is a CONSUMER question nobody has asked yet:
which populations actually reach `mask_and` and friends, at what row counts.

**The gate for step (b) is therefore not "a quieter machine" (what I told the
reviewer on #315) — it is a census of real consumer population sizes.** If they
are powers of two, the work is inert and should not be done; if arbitrary row
counts dominate, it is worth ~2.6 % there and much more on small masks.

### And ternlog specifically points the other way

For `mask_ternlog` the padded form is **ONE** instruction — a full-width
`vpternlogq zmm` over the zero-padded register. The fixed-step peel measured in
(16) needs **three** logic ops at 4-lane plus more at 2-lane plus a scalar
step. So for ternlog the padded tail may well be the CHEAPER shape, which is
the opposite of the direction (15) proposed for it, and is an independent
reason not to sweep all 11 sites uniformly.

### The rule this is an instance of

(15)-(17) were each about a label outrunning its measurement. This one is one
level up: **a measurement outrunning its REGIME.** The numbers were correct at
the sizes probed and the conclusion was stated without them. Before a kernel
optimisation lands, ask what the consumer's actual shapes are — a 3x win on a
size nobody runs is worth nothing, and the cheapest way to find that out is
arithmetic on the size formula, not another benchmark.

### The consumer census (18) called for — run, and it closes the question

Done read-only against `lance-graph-java`'s `lgj-abi`, the binding consumer of
the facade's mask algebra.

**1. There is NO tiling of the population.** `lgj_pattern_open(n_rows, …)` /
`lgj_rowstore_open(n_rows, …)` take the row count directly and a mask spans the
WHOLE population (`abi.rs::mask_words_for` = `n_rows.div_ceil(64)`). The only
"tile" in that crate is the 12-byte facet register, not the rows. So the padded
tail is paid ONCE per op and amortizes over the entire body — the favourable
direction for the status quo.

**2. Every committed population size is blind to the tail**, and in a
bimodal way that is worth seeing laid out:

| rows | words | can it see a tail? |
|---:|---:|---|
| 4, 8, 10, 16, 32, 64 | 1 | **all tail** — not one full group |
| 70, 100, 128 | 2 | **all tail** |
| 200 | 4 | **all tail** |
| 500 | 8 | none |
| 1000, 1024 | 16 | none |
| 4096 | 64 | none |
| 64000 | 1000 | none |

The small sizes are correctness fixtures where the op IS its tail and speed is
irrelevant; every size large enough to have a body has **zero tail**. So no
committed test or bench in the consumer can ever exercise the regime the
optimisation targets — which is exactly why #315's probe had to choose
`base = 8` and `64` words to see it at all.

**3. Where it does bite** — reported as the WIN the rewrite would deliver, not
the tail's share, per the correction above (padded 16 ns replaced by #315's
measured fixed-step 5.33 ns, against a body of `groups × 0.31 ns`):

| population | tail share | REWRITE WIN |
|---:|---:|---:|
| 5 000 rows | 85 % | 57 % |
| 50 000 | 35 % | 23 % |
| 100 000 | 21 % | 14 % |
| ~325 000 | 7.5 % | **5 %** |
| ~502 000 | 5 % | 3.4 % |
| 1 000 000 | 2.6 % | **1.7 %** |
| ~1 735 000 | 1.5 % | **1 %** |
| any power of two ≥ 512 | 0 % | **0 %** |

So the crossovers move in with the correction: the win falls under **5 %** above
~325 k rows and under **1 %** above ~1.74 M, where the share figures put those
thresholds at ~502 k and ~2.6 M.

### Verdict on step (b): DO NOT BUILD IT

The optimisation is worth something only for arbitrary populations in roughly
the **5 k – 325 k row** band (where the WIN, not the share, clears 5 %). Outside it: under 512 rows the op is all tail and
untimed, above ~2.6 M rows it is under 1 %, and on every power of two it is
exactly zero. Against that it would touch a hot facade at 11 sites across six
realizations, and make `mask_ternlog` WORSE (its padded form is one full-width
`vpternlogq`; the peel is three ops plus more).

**So step (b) is closed as measured-not-worth-doing, not deferred.** Reopening
it needs a named consumer workload whose populations sit in that band — not
another kernel benchmark.

Cross-ref: (15) the trip-count finding and the codegen witnesses stand
unchanged — `U64x4 &` really is bit-identical to a hand-written loop, fixed
peels really are packed on aarch64, the `avx512vl` gate really is unnecessary.
What is withdrawn is only the implied priority of acting on them.

---

## 2026-09-16 (17) — ⊘ CORRECTS (16) twice: the unit was OBSERVATIONS not widths, and "lower bound" was one claim too many

Both caught by coderabbit on the same PR (#315), both are errors (16) introduced
while correcting (15), and both are the SAME defect class (15) and (16) already
name — a label or a claim outrunning what the measurement supports. Third
generation of one mistake in one session, which is the finding worth keeping.

### 1. "7 of 98 widths" — wrong unit, overstated the design 7×

The sweep visits `2 bases × 7 k = 14` **distinct widths** and repeats them
`REPEATS = 7` times, so the counter tops out at **98 OBSERVATIONS of 14
widths**. (16) reported "7 of 98 widths", which invents 84 widths that do not
exist. Corrected in both the probe's labels and here:

```
median ABSOLUTE tail cost, 7 qualified observations of 14 widths (ns):
  P 16.82    D 5.24    S 6.28    F 5.33
observations where all four tails were measurable: 7 of 98
  (14 distinct widths × 7 passes)
```

The measured numbers are unchanged; what was wrong is what they were counting.

### 2. "the gap is a LOWER BOUND" — not established, withdrawn

(16) said the censored D−F gap is "a **lower bound** on any true difference".
That is one claim too many. Truncation does compress the gap toward zero — but
only toward zero **from whichever side the truly cheaper arm sits on**, and
which arm that is is precisely what this sample cannot say. A bound needs the
sign first. So the honest statement, now in both places:

> **selection-biased; direction and magnitude unresolved.**

Note this is STRICTLY more honest than the claim it replaces, and it weakens
nothing that mattered: the decision never rested on the size of D−F, only on
the absence of support for the expensive option.

### Why this keeps happening, stated so the next session can shortcut it

Five instances, one class, three of them introduced *by the fix for the
previous one*:

| # | the claim | what the code/design actually had |
|---|---|---|
| 1 | D/P ratio read as a tail result | arms with different bodies; `tail == 0` rows moved |
| 2 | "widths where D beats S: N of 14" | a count thresholded by a floor that is itself a draw |
| 3 | "pooled over all 7 passes" | the last pass alone |
| 4 | "D removes 121.3% of the padded cost" | a fraction inflated by a negative numerator |
| 5 | "7 of 98 **widths**" / "a **lower bound**" | 98 observations of 14 widths / no established sign |

**The generalizable rule: correcting one statistic does not audit the ones
beside it, and the correction itself is a new claim needing the same check.**
The cheap sweep is mechanical — for every printed line, name the accumulator
behind it, its UNIT, and its SCOPE, then read whether the words match all
three. That sweep found instance 5's siblings in one pass (all thirteen
accumulators pool; none is cleared) where four rounds of review had found them
one at a time.

Corollary for a verdict rather than a label: state only what the sample can
support. "No measured support for the expensive option" survives every one of
the five corrections above. "The cheap option is equal", "the gap is a lower
bound", and every ratio drawn from a near-zero denominator did not.

---

## 2026-09-16 (16) — ⊘ CORRECTS (15): its headline numbers came from a BUGGY binary, and the D-vs-F ordering is NOT established

Same PR (#315), same day, four codex findings later. Entry (15) stands on its
codegen half and is **withdrawn on its timing half**. Read them together; (15)
is not deleted.

### What is WITHDRAWN from (15)

> `D − S = +2.9 pts` and **`D − F = −0.7 pts`**

Those came from a binary whose medians, printed as *"pooled over all 7 passes"*,
were computed from **the last pass alone**: `s_frac`/`d_frac`/`f_frac` were
cleared at the top of every pass while `qualified`, `rows` and `wins` on the
same screen accumulated across all seven — two denominators under one heading,
and a run could call itself resolvable off a single final-pass observation.

**The pooling had been written and silently lost.** `cargo fmt` reindented the
target between the replacement being composed and applied, so the string match
found nothing, and a passing `clippy -D warnings` plus plausible output gave no
sign. **Second instance of that exact failure in one session** — the other ate
an entire `println!` block while leaving its `Vec::push` calls alive, so the
lint saw a used variable and the commit message shipped a claim the diff did
not contain. *Assert on the anchor, and diff the commit against the message.*

### What replaces it

With pooling correct, this machine reports **INCONCLUSIVE**: 7 of 98 widths
resolvable against a 3.65 ns floor. The least-processed form of the result,
which has no ratio pathology at all:

```
median ABSOLUTE tail cost, qualified widths (ns):
  P 16.82    D 5.24    S 6.28    F 5.33
```

**The padded tail is ~3× every alternative** — an order of magnitude above the
floor, so that part is solid and is what the probe was built to establish. The
ordering of D against F (0.09 ns apart here) is **not** established, and the
probe now says INCONCLUSIVE rather than picking.

### The codex finding that changed the architecture answer: TERNLOG

Every timing arm was two-input AND, and `mask_ternlog` is the ONE algebra op
whose narrow descent would reach `_mm256_ternarylogic_epi64` — a VL
instruction. So the AND arms could never have settled the VL question, and
(15) overreached in saying they did. Measured on a fixed-step arbitrary
three-input truth table:

```
v4:  vpor / vpternlogq $32 / vpternlogq $236    3 logic ops, 2 of them VL
v3:  vandnps/vandps/vorps/vandps/vorps          5 logic ops, packed, no VL
```

Two halves, opposite directions:

- **The `avx512vl` GATE is unnecessary — and for a better reason than (15)
  gave.** LLVM reaches `vpternlogq` on a 256-bit `ymm` from PLAIN RUST when the
  target allows it and degrades to packed boolean ops when it does not. Naming
  VL in our source would duplicate tier selection the compiler already does.
- **Ternlog's THROUGHPUT question is OPEN.** One intrinsic is one instruction
  where LLVM used three. That gap is ternlog-specific; the AND arms lower to a
  single `vandps`.

### The statistical correction, because I had it backwards IN THE SOURCE

Widths contribute only when all four tail costs clear the floor (unfiltered,
negative tails gave *"D removes 121.3% of the padded cost"*). My comment claimed
this was *conservative against* the peel arms and that symmetry left D−F
untilted. **The second half is false.** Near the floor an arm qualifies only on
draws where its OWN error pushed it upward, so the observed D−F gap is
compressed toward zero — favouring exactly the "fixed steps tie intrinsics"
reading I drew from it. Symmetry applies the conditioning to both arms rather
than cancelling it. The filter stays as the lesser evil; the source now calls
the sample **censored** and the gap a **lower bound**, and names precision (more
iterations, a quiet machine) as the fix rather than more filtering.

### And the overclaim in the INCONCLUSIVE branch

It reported "no support" and then asserted D, S and F were "within a point or
two" and recommended F — a measurement claim drawn from data the same paragraph
had just rejected. Removed; that branch now recommends nothing.

### Net standing position

| claim | status |
|---|---|
| padded tail costs ~3× any alternative | **established** |
| `U64x4 &` is bit-identical to a hand-written loop (assembler MERGES the symbols) | **established** |
| fixed-width peels are packed on aarch64 too (`and v0.16b`) | **established** |
| `avx512vl` gate unnecessary, incl. ternlog | **established** (codegen) |
| narrow `U64x4`/`U64x2` facade type | **no measured support** — which is not the same as shown equivalent |
| F ties D | **NOT established** — needs a quiet machine |
| ternlog tail throughput | **OPEN** |

The **rule** worth carrying: absence of support for the expensive option is a
reason not to build it yet, never evidence that the cheap one is equal. (15)
blurred those; this entry separates them.

---

## 2026-09-16 (15) — the mask-algebra tail wanted a fixed TRIP COUNT, not intrinsics; the `U64x4`/`U64x2` + `avx512vl` build is CANCELLED

PR #315 (branch `claude/mask-algebra-tail-probe`). The planned step (b) — give
`U64x4`/`U64x2` a real surface across six backend files, add a `tail_descend`
helper, gate `mask_ternlog`'s tail behind `avx512vl` — is **not justified**, and
the probe that was written to support it is what killed it.

### What the earlier measurement actually compared

`D` (an x86 intrinsic 4→2→1 descent) against `P` (the zero-padded full-width op
production runs today). D won by 5–17×, which is real. It is also **the wrong
comparison for deciding what to build**, because the alternative it did not
test was free. Two arms were added:

| arm | tail |
|---|---|
| S | `for i in done..n` |
| F | FIXED-WIDTH steps, plain Rust, zero intrinsics |

Resolvable v4 run (floor 1.32 ns, 34 of 98 widths resolvable), as the share of
the padded tail's cost removed: **S 79.6% · D 82.5% · F 83.2%**, i.e.
`D − S = +2.9 pts` and **`D − F = −0.7 pts`**.

**The mechanism is the trip count.** `done..n` is unknown at compile time, so
LLVM emits a scalar loop with a branch per word. `for j in 0..4` compiles to a
single `vandps ymm`. Intrinsics contribute nothing on top of that.

### The codegen half, and it is the stronger half

`examples/narrow_bitop_codegen_probe.rs`. On the x86 backends `U64x4` is
`pub struct U64x4(pub [u64; 4])` — the `avx2_int_type!` scalar polyfill — and
the obvious reading is that the facade cannot supply a real 256-bit `and`
without being retyped to `__m256i`. That reading is false, and the assembler
says so outright:

```
probe_u64x4_and = probe_scalar4_and
        vmovups (%rsi), %ymm0
        vandps  (%rdi), %ymm0, %ymm0
        vmovups %ymm0, (%rdx)
```

The two functions produced **bit-identical machine code and were merged into
one symbol**. So the scalar polyfill never cost anything, and retyping it would
buy nothing. A struct's storage type is not its codegen.

### The decision

Write the tail as fixed-width steps in plain Rust. It needs **no backend edits
and no raw intrinsics** — so `simd_masking_ops.rs` keeps the `cfg(target_arch)`-free
property its own header claims (`:117`), there is no exception to the
all-SIMD-from-the-facade invariant, and it covers **all 11** algebra tails
rather than the 8 an x86 descent could reach, because NEON, wasm and scalar get
it for free. `avx512vl` stays unused in `src/` — this would have been its first
dependency anywhere in the tree.

### Four measurement errors, all mine, each caught by a number the probe printed

Kept because the failure modes generalize past this probe.

1. **Confounded bodies.** The arms had different bodies, so at `n % 8 == 0` —
   *no tail at all* — D/P still read 0.72–0.84. A tail strategy cannot move a
   call with no tail. Shared one `body()`, then isolated with
   difference-in-differences, `t(base+k) − t(base)` at fixed body size.
2. **A floor-thresholded COUNT is not a statistic.** "Widths where D beats S"
   gave **2 of 14** then **10 of 14** on consecutive runs, off floors of
   1.35 ns and 0.64 ns. The magnitudes being thresholded were stable
   throughout. A verdict that flips with the floor cannot decide a six-file
   change.
3. **A per-pass median over 14 widths is itself noise** — it swung `D − S`
   across **[−27, +34]** points. Pool across passes for the headline; print the
   per-pass spread beside it so the scatter is visible rather than implied.
4. **A negative tail inflates a fraction.** `(pt − dt)/pt > 1` when `dt < 0`,
   and pooling those produced *"D removes 121.3% of the padded cost"* — not a
   quantity. This is the SAME asymmetric-noise error codex caught in the ratio
   column on this very PR, **reintroduced one statistic later**: rejecting a
   negative *denominator* is not enough when a negative *numerator* inflates
   instead. Widths now qualify only when all four tail costs clear the floor.

### Two rules worth carrying forward

- **A probe must be able to say INCONCLUSIVE.** A k-word tail costs ~1 ns and
  the floor on a busy machine is ~2 ns, so some runs genuinely cannot resolve
  the question. It now reports that instead of manufacturing a verdict — and
  notes that inconclusive is *not neutral about what to build*: D, S and F land
  within a point or two, so the burden of proof is on the expensive option and
  it has not been met.
- **`is_x86_feature_detected!` is the HOST, `cfg!(target_feature)` is the
  BUILD.** The header printed the first, so a `--config .cargo/config-v3.toml`
  build on this AVX-512 machine announced `avx512f=true`. That is exactly the
  read-the-arm's-own-report failure entry (14) warns about, committed by the
  session that wrote entry (14). It now prints both, labelled.

---

## 2026-09-16 (14) — the default `target-cpu` now MEASURES THE HOST; a config that a caller can silently REPLACE was never a guarantee

Three findings, one root cause, PR #313 (branch `claude/c64-6502-falsifier-shztkk`).
The root cause is one sentence: **a build flag you did not have to ask for is a
flag you cannot tell you got.**

### 1. The flip: `.cargo/config.toml` → `target-cpu=native`

It used to pin `x86-64-v3`. That is the correct PORTABLE baseline and still is —
it moved into `.cargo/config-v3.toml`, where a row that needs it SAYS so. What
was wrong was making it the *unnamed default*, because then every AVX-512
measurement needs an incantation, and a forgotten incantation does not fail.

**The incident that prompted it, same session.** Gating the `pack<const L>` fold
I ran `scripts/codegen-witness.sh avx512` WITHOUT
`CARGO_ARGS='--config .cargo/config-v4.toml'`. It built v3 and printed:

```
   probe_ternlog_u64x8: 0 vpternlog
   FAIL: probe_ternlog_u64x8 has no vpternlog on an AVX-512 build
```

Three FAILs, on probe symbols the change under test never touched. The assertion
was right, the build was the wrong one, and **nothing in the output said which**.
That is the workspace's own recorded trap — *a timing without its target-cpu is
an anecdote* — with a second door: an ASSERTION without its target-cpu is a
false alarm, and a false alarm on symbols you did not touch is the shape most
likely to be believed.

After the flip the identical bare command PASSES with 6 `vpternlog`.

### 2. The pin is load-bearing in BOTH directions — measured two-sided

A flip that only made v4 easier would have moved the landmine, not removed it.
On this AVX-512 host:

| command | result |
|---|---|
| `codegen-witness.sh avx2` bare | **FAIL** `has no packed logic` — grading v4 assembly against "no vpternlog may appear" |
| `codegen-witness.sh avx2` + `config-v3` | **PASS** |

So the matrix's portable row now PINS v3 instead of inheriting it. Unpinned it
would grade whichever tier the runner SKU happens to be — and some Azure runner
generations carry AVX-512, so it would be **nondeterministic across reruns**,
which is worse than wrong.

**The rule this generalizes to: a tier is READ, never inferred.** Every probe
and the parity program print `avx512f=true|false` precisely because the default
no longer names a tier. Cite that line, not "it was the default".

### 3. The bigger find, and it was NOT the one I went looking for

`.github/workflows/ci.yaml` sets a workflow-global `RUSTFLAGS: "-D warnings"`.
A RUSTFLAGS env **REPLACES** every cargo-config `rustflags` entry rather than
joining it. So from the moment that variable was introduced, **nothing in
`.cargo/config.toml` had ever applied to any job in that workflow** — not the
target-cpu, and not the two cfgs that compile out curve25519-dalek's AVX2
backend (57 raw `_mm*` under 52 `unsafe`) and poly1305's (424 under 30).

Those are the second and third unaudited SIMD surfaces beside `ndarray::simd`,
in the crypto path. The config file argues at length for keeping them out of the
binary — the matryoshka rule. **In CI they were in.**

Measured two-sided, same tree, same unit (`cargo build -p encryption -v`):

| RUSTFLAGS | `-Ctarget-cpu` | `poly1305_force_soft` |
|---|---:|---:|
| unset | 65× | 65× |
| `-D warnings` | **0** | **0** |
| `-D warnings` + the two cfgs | — | present, clean |

Fixed by putting the two **arch-neutral** cfgs into that global RUSTFLAGS.
`-Ctarget-cpu` stays out for the reason it was removed (i686 is 32-bit, s390x is
not x86); both cfgs are read by their crates on every arch.

**⊘ Correction to how this file has been reasoning.** Several earlier entries
cite `.cargo/config.toml:83` as evidence of what a build *was*. That is sound
only when no RUSTFLAGS env is set. **Before citing any config flag as in force,
check whether the caller sets RUSTFLAGS.** Entries (13) and earlier are not
wrong — they used `env -u RUSTFLAGS` — but the habit of citing the file rather
than the arm's own report is what let this sit unnoticed.

### 4. Two real defects the flip surfaced on DAY ONE

Both in code the v3 default never compiled, and therefore never linted:

- `src/simd_int_ops.rs` — `needless_return` in the runtime-VNNI block. The lint
  is **config-dependent**: the trailing scalar fallback is cfg'd out when
  `avx512vnni`/`avxvnni` is a compile feature, so the second `return` is
  trailing there and load-bearing on v3. **`allow`, not `expect`** — `expect`
  would fail the v3 build for the lint NOT firing, turning one arm's cleanup
  into the other arm's error. Worth keeping: a cfg-dependent lint is the one
  case where `expect` is the wrong tool.
- `examples/ternlogq_tail_descent_probe.rs` — `print_literal`. Gated
  `avx512f + avx512vl`, so #311's own clippy run never compiled it. My #311
  commit message claimed "clippy v3 `--examples --tests` clean"; that was TRUE
  and did not cover this file. **A green lint over code that was cfg'd out is
  not evidence about that code.**

### 5. The open question — ANSWERED the same day, and the answer is bigger

A new `host-native` matrix row runs the unpinned parity program and is
**`continue-on-error` on purpose**: a row whose answer is "whatever this
runner is" cannot gate a merge on pool scheduling.

**Measured on its first run, and it beat the question.** Within ONE workflow
run (35148155422, head `c1bd7015`), two jobs — both `runs-on: ubuntu-latest`,
both under the `target-cpu=native` default — reported different tiers:

| job | reports |
|---|---|
| `realization/nightly x x86_64` | `avx512f=TRUE` |
| `realization/host-native x x86_64` | `avx512f=FALSE` |

**GitHub's `ubuntu-latest` pool is HETEROGENEOUS: the tier is decided per
JOB, not per run and not per repo.** So `native` in CI is a coin flip, and
an ISA assertion on an unpinned row would pass or fail on scheduling. That
is the empirical vindication of pinning the portable row — a green unpinned
run would have proven only that the day's scheduling was lucky.

**⊘ Correction to this session's own reasoning, recorded because the error is
instructive.** When the nightly row failed I inferred "the GitHub runner has
AVX-512" from the failure's mechanism alone (the errors sat in
`#[cfg(all(test, target_feature = "avx512f"))]` modules, so that predicate
had to be true). The inference was locally valid and the generalization was
wrong: it was true of THAT job, and false of another job in the same run. **A
mechanism that proves a fact about one runner proves nothing about "the
runner".** The `host-native` row is what caught it, which is the whole reason
a row that only reports is worth having.

### 5b. What the nightly CI failure actually was — a REAL bug, not collateral

`realization/nightly x x86_64` went red on the first push. Root cause, and it
is the flip earning its keep rather than the flip breaking something:

`cargo +nightly test --features nightly-simd` **fails to compile on ANY host
where `avx512f` is a compile-time feature**, and has for as long as both
existed. The call sites live in `#[cfg(all(test, target_feature = "avx512f"))]`
modules of `src/simd_avx512.rs`; under the old v3 default that predicate was
false, so the two features never co-compiled anywhere — not in CI, not
locally. Any developer on an AVX-512 machine hits it today.

The gap was a stated-contract violation: both polyfill files' own doc comments
say *"API mirrors `simd_avx512::<Type>` so consumer code is backend-agnostic"*,
and four types were short — `I8x64`/`I8x32` (zero, add, sub, cmp_gt) and
`I16x32`/`I16x16` (those plus min, max).

**Fixed the surface, did not pin the row.** Pinning the nightly row to v3
would have hidden a defect that bites outside CI and stopped that row ever
witnessing the combination again — "disable the thing that found the bug".

Semantics were READ off the native bodies, not guessed: `add`/`sub` are
`_mm512_add/sub_epi{8,16}`, i.e. WRAPPING, so the polyfill uses `+`/`-` and
NOT the `saturating_*` methods sitting next to them, which are a different
operation and the obvious way to get this subtly wrong. `cmp_gt` delegates to
each type's existing `cmpgt_mask` so the two spellings cannot drift.

Evidence is a RUN, not a lint: `cargo +nightly test --lib --features
nightly-simd` -> **2534 passed**, and the ones that matter are the AVX-512
backend's OWN test vectors now executing against the `core::simd` polyfill and
agreeing with the native expectations. That is cross-backend parity this repo
did not previously have.

### What did NOT change

v3 is still the portable distribution baseline. The SIGILL floor argument in the
config file still holds (`simd_avx2.rs`'s `__m256`/`__m256i` bodies need AVX2
present) — `native` clears it on any host that has the features, and on a host
that does not, `simd.rs` selects a backend that host can run.

## 2026-09-16 (13) — the `VPTERNLOGQ` tail is a DESCENT, not a pad (5–8×); a 64×2 re-apply on a full-width mask is NOT (0.5–0.7×); the GEMM block-stop tail is INERT (0.99–1.02×)

Three probes, one question in three places (operator: *"instead of padding the
tail you could simply split the N×64×8 + N×64×2 tail"*, then *"would the gather
vs re-apply be faster with 64×2 instead of 64×8"*, then *"would the MKL GEMM
stop logic profit from a tail optimization"*). All AVX-512 (`.cargo/config-v4.toml`,
`avx512f=true` printed by each program), release, `black_box` on inputs AND
outputs, every arm gated bit-identical before timing. Branch
`claude/c64-6502-falsifier-shztkk`, PR #311.

### 1. `examples/ternlogq_tail_descent_probe.rs` — the TAIL. YES.

`mask_ternlog` chunks over `U64x8` (512 rows) and ends on three `pad_tail`s
(zero-fill three `[u64; 8]`, one zmm op, prefix copy). The alternative: descend
zmm → ymm → xmm (`4 + 2 + 1`, every lane live, all in vector registers).

Crux — for a remainder of `t` words, tail only, ns/call, 3 runs:

| t | shape | P padded zmm | **G greedy** | X all-xmm | winner |
|---:|---|---:|---:|---:|---|
| 1 | `1` | 13.1–13.8 | 1.78–1.90 | 1.49–1.60 | G = X (identical code) |
| 2 | `2` | 13.0–13.7 | **1.74–1.94** | 2.57–2.78 | G |
| 3 | `2+1` | 17.1–18.6 | **2.13–2.36** | 2.82–3.23 | G |
| 4 | `4` vs `2+2` | 12.8–13.6 | **1.59–1.76** | 2.92–3.00 | G |
| 5 | `4+1` vs `2+2+1` | 17.3–18.3 | **2.08–2.13** | 3.23–3.49 | G |
| **6** | **`4+2`** vs `2+2+2` | 17.0–18.3 | **2.26–2.74** | 3.29–3.68 | **G** |
| 7 | `4+2+1` vs `2+2+2+1` | 16.8–18.5 | **2.38–2.57** | 3.68–3.95 | G |

Greedy widest-first wins every `t ≥ 2`: 1.3–1.6× over all-xmm, 5–8× over
padding. The operator's crux (`t = 6`): one ymm + one xmm beats three xmm.

End to end through the real chunk loop:

| words | rows | tail | padded ns | descend ns | ratio |
|---:|---:|---:|---:|---:|---:|
| 3 (`ogar-r2il` `CallMask`) | 192 | 3 | 18.1 | 2.3 | **7.7–8.0×** |
| 1–7 | 64–448 | 1–7 | 13–23 | 2.0–2.6 | 5.9–8.0× |
| 9 | 576 | 1 | 14.2 | 3.7 | 4.2× |
| 11 | 704 | 3 | 21.9 | 3.6 | 5.4–5.6× |
| 31 | 1 984 | 7 | 23.6 | 6.8 | 2.5–3.3× |
| 194 | 12 416 | 2 | 41.4 | 26.5 | 1.3–1.4× |
| 8 / 16 / 24 / 64 | — | none | — | — | 1.0–1.4× (loop shape, not tail) |

asm: 33 zmm + 3 ymm + 6 xmm `vpternlogq`, folded memory operands, **zero** GPR
and/or/xor on lane data — a descent is not the scalar peel
`scripts/codegen-witness.sh` caps at `SLICE_GPR_CAP=6`. Follow-up named, not
built: `U64x4::ternlog` / `U64x2::ternlog` on the facade + rewire
`mask_ternlog`'s tail; an un-gated `pack<const L>` sibling of `pack_under` to
retire the 12 hand-rolled `if !tail.is_empty()` sites.

> *Correction 2026-09-16 (counted, after Codex on lance-graph #1244):* "12"
> is the number of branches literally named `tail`; the full set of
> hand-rolled tail branches in `simd_masking_ops.rs` at `c746735` is
> **23** — 12 `tail` + 7 `ta` + 3 `td` + 1 `ts` (`mask_shift_morton`).
> *Scope, corrected same day (Codex on #312):* they are TWO kinds. The 12
> `tail` branches are predicate-packing tails (one `values` slice → output
> words) — an un-gated `pack<const L>` retires exactly those. The 11
> `ta`/`td`/`ts` branches are mask-ALGEBRA tails (multi-input, in-place,
> and the accumulating Morton shift) — a packer cannot express them; they
> are what the VL descent (`U64x4::ternlog` / `U64x2::ternlog` + a
> `tail_descend` helper over the lane op) is for. Two follow-ups, one per
> kind; neither retires the other's set.

### 2. `examples/ternlogq_sparse_reapply_probe.rs` — FULL-WIDTH sparse frontier. NO.

1 024 words (65 536 rows, the MQ / `lgj_hop` population), `dst = src ∧ gate ∧
elig`, arms: F8 full zmm pass (shipped), S8/S4/S2 chunk-skip at zmm/ymm/xmm
(`vptestmq` → kortest), S1 GPR floor, W per-bit gather walk. ns/call, 3 runs:

| frontier | shape | live | F8 | S8 | S4 | S2 | S1 | W |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.01 % | uniform | 7 | 143–164 | **121–141** | 148–168 | 239–277 | 192–233 | 404–435 |
| 0.01 % | clustered | 7 | 148–163 | **125–136** | 144–145 | 240–242 | 223 | 358–368 |
| 0.1 % | clustered | 66 | 127–161 | **103–132** | 137–145 | 227–240 | 198–223 | 394–421 |
| 1 % | uniform | 655 | **153–162** | 190–197 | 216–222 | 277–289 | 198–224 | 918–1 013 |
| 1 % | clustered | 655 | 152–162 | **123–132** | 129–146 | 190–240 | 223–227 | 933–981 |
| 10 % | uniform | 6 554 | **153–162** | 188–200 | 213–222 | 314–334 | 216–224 | 9 987–10 849 |
| 10 % | clustered | 6 554 | 152–161 | **135–141** | 144–157 | 239–258 | 193–222 | 6 187–6 926 |
| 100 % | either | 65 536 | **145–161** | 172–205 | 194–222 | 313–339 | 201–229 | 52–58 k |

S2 is 1.5–2.1× SLOWER than the full pass everywhere; S4 never beats S8; the
skip is worth ≤ 1.24× on clustered frontiers and LOSES on uniform ≥ 1 %
(branch mispredicts). 150 ns for 32 KiB of traffic is L1 bandwidth; narrower
chunks are more iterations, not less work. The gather walks all 1 024 words
before knowing they are empty (≥ 360 ns at 7 bits, ~0.8 ns/bit after). The
64×2 rung is a tail instrument only.

### 3. `kernels_avx512.rs::block_stop_probe` (ignored test) — the GEMM stop. INERT.

`sgemm_blocked`'s M-stop pads the last `MR=6` panel and the ukernel computes all
six accumulators regardless of `mr_eff`; every power-of-two `m` has such a tail
(128 = 21·6+2, 256 = 42·6+4, 512 = 85·6+2, 1024 = 170·6+4). A test-local `R×16`
tail ukernel (R ∈ {2, 4}) on the tail tile only, bit-identical, best of 9:

| m×n×k | tail | shipped ms | desc ms | ratio | FMA waste |
|---|---:|---:|---:|---:|---:|
| 126×256×256 | 0 | 0.183 | 0.185 | 0.987× | 0.0 % |
| 128×256×256 | 2 | 0.190 | 0.192 | 0.989× | 3.1 % |
| 130×256×256 | 4 | 0.190 | 0.191 | 0.992× | 1.5 % |
| 132×256×256 | 0 | 0.193 | 0.190 | 1.012× | 0.0 % |
| 128³ | 2 | 0.056 | 0.055 | 1.015× | 3.1 % |
| 256³ | 4 | 0.347 | 0.350 | 0.992× | 0.8 % |
| 512³ | 2 | 3.110 | 3.054 | 1.018× | 0.8 % |
| 1024³ | 4 | 32.57 | 32.04 | 1.016× | 0.2 % |

Noise. ~66 GFLOP/s at 1024³ (half of one core's FMA peak): packing and memory
traffic hide the padded rows. K-stop has no waste; N-stop padding is on lanes
the FMA unit processes anyway — no lane-width descent applies to GEMM. The BF16
`vdpbf16ps` path's stop problem is ONE accumulator chain per row
(`amx_matmul.rs:686-697`, latency-bound), not its tails.

### The rule the three share

The tail descent paid where the pad cost **loads and a copy** (3 zero-fills +
prefix copy per call). It buys nothing where the padding is **ALU on lanes the
unit processes anyway** (GEMM N-stop, sparse re-apply, GEMM M-stop hidden
behind bandwidth). Sibling finding the same day, lance-graph #1241: the facet's
per-axis LCP was gathering + re-folding per call; reading the single `u128`
register masked to the axis bytes (the `-f` done ONCE at mint) took it
12.5 → 5.8 ns for both axes.

## 2026-09-16 (12) — ⊘ the G1 ratio was INFLATED by dead-store elimination; corrected 6.75× → 5.84×, and the conclusion survives

codex P2 on PR #309, and it was load-bearing. Entry (11)'s numbers are
superseded by the ones here.

**The defect.** `timed()` repeats a closure with nothing reading the result, and
`hex_tenant_mq_probe` had **zero `black_box` anywhere**. A write-only closure is
then dead code an optimizing build may delete. The exposure was not symmetric —
it ran in exactly the direction that flattered the new arm:

- the widened-**i32** arms were accidentally protected by a LATER read: the
  spread loop consumes `elig`, and the parity `assert_eq!` at `:764` consumes
  `m_new`;
- the native-**u8** arms had **no reader at all** — `elig_u8` and `m_new_u8` are
  read only by the asserts that run *before* their timed calls.

So the very ratio the probe exists to measure could have been the optimizer
deleting one side of it.

**Corrected, release, both tiers, all six timed sites `black_box`ed on BOTH
inputs and outputs:**

| tier | M1b: 6 masks | coal: one re-chain |
|---|---|---|
| v4 / AVX-512 | 8.06× → **6.91×** | 6.75× → **5.84×** |
| v3 / AVX2 | 7.77× → **6.38×** | 6.53× → **6.48×** |

Absolutes behind the v4 coal row are the tell: the u8 arm got **slower**
(1006 → 1082 ns) and the i32 arm got **faster** (6789 → 6319 ns) — the
signature of dead-store elimination on the u8 side specifically, not of noise.
Maintained steps at x=4 move with it: i32 1.02 → **0.74**, u8 0.15 → **0.13**.

**v3's coal ratio barely moved (6.53 → 6.48) while v4's moved 13%**, which is
itself consistent with the mechanism rather than with noise: AVX-512 codegen had
more room to eliminate the dead stores. A noise explanation would not pick the
tier with more optimization headroom.

**The conclusion survives; the number does not.** The widening was still the
cost, at ~5.8-6.5× rather than ~6.5-6.8×, and still nearly tier-independent,
so still a WIDTH effect rather than an ISA one.

### The lesson, which is sharper than the fix

I had the measurement discipline right in every other respect on this probe —
bit-identity asserted before timing, both arms in one process, the widened
column's materialization deliberately left outside the timed region — and
still shipped a number that an optimizer could have manufactured. **A
benchmark's correctness is not only about what it MEASURES; it is about
whether the code under test is still THERE.** The asymmetry is what made it
dangerous: had neither arm been protected, both would have been deleted and
the ratio would have looked absurd. One arm accidentally protected by an
unrelated later read is the case that produces a plausible wrong answer.

`timed()` now carries the rule in its own doc comment with this incident as
provenance, so the next closure written against it cannot omit the guard by
accident — the same "put the rule where the next person will be standing"
move as the v4 `-D warnings` disable trap in `CLAUDE.md`.

## 2026-09-16 (11) — the G1 falsifier is ANSWERED, and the widening WAS the cost: 6.75× on the re-chain

> **⊘ SUPERSEDED ON ITS NUMBERS by entry (12) above** — every ratio below was
> inflated by dead-store elimination in the un-`black_box`ed timed closures.
> The coal ratio is **5.84× (v4) / 6.48× (v3)**, not 6.75×/6.53×. The
> conclusion (the widening was the cost; a width effect, not an ISA one) is
> unchanged; the method notes below stand and are worth reading — they are
> what made the correction cheap.

The plan pre-registered this and carried it open through BOTH N2 and N3:
*"build `gt_u8_to_mask`, re-run both probes; if neither the 8.9 µs re-chain nor
the #308 crossover moves, the widening was not the cost and G1 drops in
priority."* Answered on the half that could be run. Commit `92b4fcd`.

| tier | M1b: 6 masks (widened i32 → native u8) | ratio | coal: one re-chain | ratio |
|---|---|---|---|---|
| **v4 / AVX-512** | 40810 ns → **5064 ns** | **8.06×** | 6789 ns → **1006 ns** | **6.75×** |
| v3 / AVX2 | 43798 ns → 5638 ns | 7.77× | 7189 ns → 1101 ns | 6.53× |

In the probe's own cost-model units (v4, x=4) a maneuver drops from **1.02
maintained steps to 0.15** — a re-chain used to cost a whole maintained step
and now costs about a seventh of one. That changes the Mississippi Queen coal
budget qualitatively, not marginally: re-chaining was priced as roughly "skip a
step", and it is now close to free relative to a step.

### The method is what makes the number worth anything

- **Bit-identity asserted BEFORE either arm is timed.** Two `assert_eq!`s; the
  probe aborts on mismatch. A timing comparison between operations that do not
  produce the same answer measures nothing — the same rule the parity-oracle
  work states as *"an oracle must reproduce the operation under test, not
  something in its neighbourhood that also rotates."*
- **One process, one dataset, both arms.** The native arm was **added beside**
  the widened one, never swapped in. That turned out to matter: **neither tier
  reproduces the 8.9 µs this probe's re-chain is quoted at** (v4 6789, v3
  7189), so that historical absolute came from a build this session does not
  reproduce. A before/after across runs would have been contaminated by that
  drift; a ratio measured side by side is not.
- **The widened column's materialization sits OUTSIDE the timed region** (built
  once, up front), so 6.75× is steady-state sweep cost only — the reading that
  FAVOURS the widened arm. The real end-to-end gap is larger.

### The ratio is nearly tier-independent, and that is the interesting part

6.75× (v4) vs 6.53× (v3) — essentially the same. **So this is a WIDTH effect,
not an ISA effect**, and it would not have shown up by picking a better
instruction. Arithmetic that bounds it: for N elements the i32 path issues
N/16 compares reading 4N bytes; the u8 path issues N/64 compares reading N
bytes — 4× fewer instructions AND 4× less memory. Observed 6.5-8× exceeds
either factor alone.

The plausible remainder is **the packing**, which is exactly the property N3
had to discover the hard way: at u8 one 64-lane chunk IS one whole 64-bit mask
word, so `out_words[g] = bits` with no shift, while the i32 path must
shift-and-OR each 16-bit group into its word (`out_words[g / 4] |= bits <<
((g % 4) * 16)`). Labelled **CONJECTURE** — it is consistent with the numbers
and with the architecture, but it is an attribution, not a separate
measurement. Isolating it would need a third arm that packs u8 results the i32
way.

### Half the falsifier is BLOCKED, not skipped — and the distinction matters

`r2il_column_scan_probe` is the other pre-registered half, and it is the more
interesting one: its own header names BOTH gaps this wave closed — *"1. No
`u8` comparator ... a consumer must keep a widened copy"* and *"2. No `u64`
RANGE comparator ... the ordered family stops at `i32`"*, i.e. N2 and N3
respectively. It even records that **100 % of the real Ram-space offsets exceed
2³²**, and that it worked around G2 by splitting the offset into hi32/lo32
columns, *"valid only because the chosen window lies inside one `hi32`
bucket"*.

It cannot run here. It needs a column dump from `r2sleigh-lift`'s
`win32_census`, which needs a Win32 PE binary; the generator exists in the
sibling repo (`99d2553`) but **no PE binary exists in this container**.
Synthesizing a dump would yield a number shaped like the falsifier's answer
without being it, and that probe's own docs insist on *"a real lift rather than
a synthetic stream"*. So:

- **G1: measured, and the answer is that closing it was worth it** (on the hex
  tenant; the r2il crossover half is still owed).
- **G2: code landed on six realizations, measurement still OPEN.** Nothing yet
  shows the u64 range family pays for itself, because the one consumer that
  would show it is the blocked probe. Recorded as open rather than inferred
  from G1's result — the widths are different and G1's win came partly from a
  packing property that **does not hold at u64**.

Reproduce: `CARGO_PROFILE_DEV_DEBUG=0 env -u RUSTFLAGS cargo --config
.cargo/config-v4.toml run --release --example hex_tenant_mq_probe`, and the
same without `--config` for the v3 row.

## 2026-09-16 (10) — N3 / T1 gap G2 LANDED on all six realizations, and a cross-target "it compiles" needed a ROUTING PROOF to mean anything

`{eq,ne,gt,ge,lt,le}_u64_to_mask` + the `simd.rs` facade + the lane primitive
`U64x8::{cmpeq_mask, cmpgt_mask} -> u8` on every arm that lacked it — commit
`e05afbd`. `i64` deliberately not built (no consumer), same rule that skipped
`u16` in N2.

**The width where the packing is NOT free, which is the fact N2 could not
teach.** `U8x64` is 64 lanes against a 64-bit word, so one chunk was one whole
word with no shift at all. `U64x8` is 8 lanes: eight groups share a word and
each must land at its own byte, `out_words[g / 8] |= (bits as u64) << ((g % 8)
* 8)`. Nothing upstream of this family exercises that shift — every u8 test
would pass with it wrong — so it got a test whose whole job is the shift.

**Per-arm, because only two of six have the instruction.** avx512 native
(`_mm512_cmp{eq,gt}_epu64_mask`; `__mmask8` IS `u8`, read out of the
toolchain's own stdarch rather than assumed). NEON native (`cmhi`/`cmeq` — and
the plan's earlier instinct to write this as a scalar fold would have been
wrong: a gap in this repo's WRAPPER is not a gap in the ISA). WASM has **no**
unsigned ordered 64-bit compare at all, so it flips the sign bit of both
operands into `i64x2_gt` — the same trick `U8x32::cmpgt_mask` already carries
at byte width, cited rather than re-derived. scalar and avx2 are both flat
`[u64; 8]` polyfills (the avx2 file says so itself), where Rust's `>` on `u64`
already IS the unsigned compare.

### ⊘ The census defect this wave found in the plan's OWN table

§18 graded the nightly arm "compare-to-mask: **none**". False, and not
marginally: `src/simd_nightly/` has carried **18 such pairs across every
width** — `U64x8::{cmpeq_mask, cmpgt_mask} -> u8` included — since before this
wave started.

**Why the census missed it is the exact mirror of the trap §18 itself
documents.** §18 warns that a FILE-WIDE grep makes an absent surface look
present (`cmpeq_mask` hits in `simd_avx2.rs` come from the adjacent `U8x64`
block). This is the inverse: the nightly arm is a **directory**, not a
`simd_<arm>.rs` file, so a census shaped around the single-file arms skips it
and a PRESENT surface looks absent. Both failures are the same error —
letting the search SHAPE stand in for the thing searched.

It reframes the wave, and downward in difficulty: **N2 and N3 were not adding
a capability, they were bringing the stable arms up to a contract the
validation arm already stated.** The nightly bodies are therefore the contract
reference (return width, bit order, `simd_gt` on a `u64` element type being
already unsigned), and `masking-parity.sh nightly` becomes a genuine
cross-realization differential rather than a same-author self-check. That gate
was not in the plan and is stronger than what was.

### ★ ROUTING PROOFS — the new method, and it is the durable part of this entry

A cross-target `cargo check` that passes is evidence about **nothing** unless
you know WHICH arm it compiled. `simd_neon` and `simd_wasm` are declared in
`lib.rs` behind `#[cfg(feature = "std")]` alone — no target cfg — so their
mere presence in a build proves nothing; the arch gate is inside each file.
A wasm check without `+simd128` compiles the scalar arm and reports success
while never touching `simd_wasm.rs`.

So each arm was proved by RENAMING its `cmpgt_mask` and confirming that
exactly the target routing to it fails — and the compiler names the arm:

| target | error names |
|---|---|
| `wasm32 +simd128` | `wasm32_simd::U64x8` |
| `wasm32` bare | `U64x8` (the scalar arm) |
| `x86_64` v3 | `simd_avx2::U64x8` |
| `aarch64` | `simd_neon::U64x8` |

**The anchor assertion earned its place on the neon one.** `simd_neon.rs` has
TWO `pub fn cmpgt_mask(self, other: Self) -> u8` — the `U64x2` leaf and the
`U64x8` composition — so the script refused the non-unique anchor instead of
silently renaming whichever came first. Re-aimed at the composition by
anchoring on its `self.0[p]` loop body.

### Three semantic disables, red-then-green

| test | disable | observed |
|---|---|---|
| `gt_lt_u64_to_mask_are_unsigned_not_signed` | `epu64` → `epi64` | `0x8000000000000000 > 0x7fffffffffffffff must be true unsigned` |
| `u64_packing_places_each_group_in_its_own_byte` | `(g % 8) * 8` → `* 4` | `group 1 must occupy byte 1 alone (got 0x...0ff0)` |
| `u64_family_matches_scalar_reference_randomized` | `lt` loses the operand swap | `ge n=8 t=0 i=0` |

Restore was by `cp` from a backup, **not** `git checkout` — which sidesteps the
workspace's known trap (checkout reverts to the last COMMIT, so a disable run
over uncommitted work deletes it) without needing to commit first, and let the
disables run while the last worker was still writing a different file.

### Gate, all six realizations

`avx512` (v4): 2370 lib tests, clippy `-D warnings`, 8 doctests, parity
`avx512f=true`. `avx2` (v3): 2319. `neon`: `cargo check --target aarch64`
(check only — no qemu here). `wasm+simd128` and `scalar` (wasm32 without
simd128): built and RUN under node, both PASS. `nightly`: PASS,
`nightly-simd=true`. The 2370-vs-2319 gap is arch-gated tests, not a
regression.

### Two corrections to the plan's own honest-scope claims, both made before code

§18b closed with *"no aarch64 or wasm32 target is installed in this
container"*. **Three are installed.** Both cross arms compile-check clean on
the unmodified tree, and wasm can additionally be RUN under node. The
paragraph would have sent a worker into those arms believing the gate did not
exist. Residual limit stated precisely instead of dropped: NEON can be checked
but not run.

### Operator rule landed the same session: `CARGO_PROFILE_DEV_DEBUG=0`

*"use debug 0."* Measured here on the identical tree and the identical run:
`target/debug` **1.9 GB → 291 MB**, 6.5×, for a suite that passed 2319 tests
either way. **Debug info is the disk hog, not the code** — and this container's
writable allowance is a fixed per-session budget that presents as `No space
left on device` mid-LINK, not as a full disk, so the symptom points at the
wrong thing. Recorded in `CLAUDE.md` beside the build-config block. Note a
profile change invalidates the whole cache, so `target/debug` gets deleted
before the switch rather than a second copy growing beside it.

### Still open

G2's own measurement half, exactly as G1's: the code exists, and existing code
is not a moved measurement. PR #308's `find_ram_in_range` re-expressed its
query by splitting offsets into hi32/lo32 buckets to dodge the missing
primitive; until that probe is re-run against the real `u64` family, the claim
that G2 was worth closing is unmeasured. Same for N2's `hex_tenant_mq_probe`
re-chain. Two probes, both still unrun, both pre-registered.

## 2026-09-16 (9) — N2 / T1 gap G1 LANDED: at `u8` the packing is FREE, and a disable run has a second failure door

Six functions in `simd_masking_ops.rs` (`{eq,ne,gt,ge,lt,le}_u8_to_mask`) plus
the `simd.rs` facade re-export that makes them reachable — commit `a8e7d7d`.
Gap G1 of the DuckDB→V3 translation matrix closed for the `u8` width; `u16` is
deliberately NOT built, because no consumer compares `u16` lanes and a
speculative family is a maintenance surface with no falsifier attached to it.

**The one genuinely new fact, and it does not generalize.** `U8x64` is 64 lanes
and a mask word is 64 bits, so `cmpeq_mask` / `cmpgt_mask` over one
`as_chunks::<64>()` group yields *exactly one whole* `out_words[g]` — no shift,
no accumulate, no partial-word carry. That is why these bodies are visibly
shorter than their `i32` siblings, where `I32x16` needs four chunks and three
shifts per word. It is worth stating precisely because the temptation in N3 is
to assume the same shape: it is false there. `U64x2::cmpgt_mask -> u8` composes
×4 per the operator's `64x2 × 4` rule and then has to be PACKED,
`out_words[g / 8] |= (bits as u64) << ((g % 8) * 8)`. The u8 family is the only
width in the matrix where the lane count and the word width coincide.

Three shapes, deliberately not four — `eq`/`gt` direct; `lt` as an OPERAND SWAP
(`t.cmpgt_mask(v)`, never `x > t - 1`, which underflows at `t == 0`, the same
reasoning the `i32` family already carries for `i32::MIN`); `ge`/`le`/`ne` as
the complement of their strict sibling with `clear_mask_tail` re-run, which
fixes both the partial last word and every surplus word. The tail is
`pad_tail` into one zero-padded register through the same packed compare, then
`& word_range_mask(0, tail.len())` — load-bearing, because on the `lt` arm the
zero padding compares TRUE against any `threshold > 0` and would report phantom
set bits.

**Disable table — all three red-then-green, none assumed:**

| test | disable | observed |
|---|---|---|
| `gt_lt_u8_to_mask_are_unsigned_not_signed` | `gt_u8_to_mask` compares signed | `0x80 > 0x7F must be true unsigned (signed: -128 > 127 is false)` |
| `complement_forms_clear_every_trailing_bit` | `ge_u8_to_mask` fixes only the last live word | `ge: bit 128 (n=65) must be clear` |
| `u8_family_matches_scalar_reference_randomized` | `lt_u8_to_mask` loses the operand swap | `lt n=1 t=0` |

The unsigned falsifier is the one that matters at this width: `u8` values
`0x80..=0xFF` are NEGATIVE under a signed compare, so an implementation that
reached for a signed lane op passes every small-value test and inverts on
exactly half the domain. The surplus-word test pre-sets **two** words past
`ceil(n/64)` to `u64::MAX` at `n = 65` and `n = 100` (both non-multiples of 64),
so neither a writer that skips the surplus words nor one that fixes only the
last live word can pass by accident.

**⊘ THE NEW TRAP, and I walked into it on the first disable.** The v4 config
carries `-D warnings`. The signed disable removed the last use of
`threshold_v`; `unused variable` became a hard error; the test binary was never
built; the run emitted no `test result:` line at all. Piped through a grep for
the failing assertion, that is **byte-identical to a guard that is not
load-bearing** — no output either way. I read it as "the falsifier is inert"
for one turn before re-running unfiltered and seeing `error: unused variable:
threshold_v`.

This is the workspace's existing trap (*a disable that does not APPLY is
indistinguishable from a guard that does not bind*) with a **second door**: a
disable that applies, asserts its anchors, and still never runs. The anchor
assertion — which I did have, and which correctly reported `3 anchor(s)
asserted unique` — does not protect against it, because the edit genuinely
landed. **Read the exit status and the `test result:` line, never only a grep
of the assertions**; and prefix rather than delete when a disable orphans a
binding. Recorded in `CLAUDE.md` beside the v4 invocation, which is where a
session looks before running anything under that config.

**Chunking is vindicated as the dispatch fix, on evidence.** Worker B vanished
after 3–5 h with nothing written; this identical class of work, handed out as
one small scoped chunk (A1: one file, six functions, an explicit "do not run
cargo", `tee -a` durability), came back complete with a correct hand-back —
including the one thing it was right NOT to do itself: it FLAGGED the
cross-file `simd.rs` re-export dependency rather than smuggling a second file
into a one-file task. Without that flag the six `///` examples (`use
ndarray::simd::eq_u8_to_mask;`) would not have compiled, and the failure would
have surfaced only in a doctest run nobody had scheduled.

**v4 gate (`--config .cargo/config-v4.toml`, `env -u RUSTFLAGS`):** clippy
clean at `-D warnings`; **2366** lib tests pass, 0 failed; the **6** new
doctests pass; facade parity `avx512f=true`, 11 check groups bit-identical.

Loose ends: the six `_under` siblings (care-masked forms) are not built — the
`i32`/`u32` families have them and the shape is mechanical, but no caller needs
a care-masked `u8` compare yet. `u16` is not built, same reason. The G1
*measurement* (re-run `hex_tenant_mq_probe`'s 8.9 µs re-chain and PR #308's
`r2il_column_scan_probe` crossover) has NOT been done: if neither moves, the
4× widening was not the cost the matrix assumed and G1 drops in priority
regardless of the code now existing.

## 2026-09-16 (8) — LLVM counter-test: the unfused bit-exactness contract SURVIVES codegen, and BF16 tile GEMM is fully fused — both now measured, not read

Operator: *"ggf mit LLVM Gegentesten."* Correct reflex — entry (7) asserted
things about generated code having only read source. Done, with the repo's own
witness technique (`scripts/codegen-witness.sh`'s method: optimized build,
`--emit=asm`, per-symbol instruction counts), under **v4**:

```
env -u RUSTFLAGS cargo --config .cargo/config-v4.toml rustc --release --lib --features std -- --emit=asm
```

Counts are per mangled symbol body in the emitted `.s`:

| symbol | `vfmadd*` | `vmul{pd,ps,sd,ss}` | `vadd*` | `%zmm` refs |
|---|---|---|---|---|
| `simd_ops::gemm_f64_tiled` — the UNFUSED contract | **0** | 22 | 15 | 57 |
| `simd_ops::gemm_f64_tiled_fma` — the fused tier | **15** | 7 | 0 | 33 |
| `simd_ops::bf16_tile_gemm_16x16` | **17** | **0** | 19 | 193 |

### What this settles

**The bit-exactness contract holds at the instruction level.**
`gemm_f64_tiled`'s doc (`simd.rs:632`) claims bit-identity across backends via
UNFUSED mul+add in ascending-k order. A contraction by LLVM would break that
silently, and nothing in the tree checked it. Measured: **zero `vfmadd` in that
symbol** under v4. Rust does not enable FP contraction by default, so this is
the expected outcome — but expected is not verified, and the whole point of the
contract is that it must not depend on a default nobody re-checks.

**BF16 tile GEMM is fully fused, on zmm.** `vmul = 0` alongside 17 `vfmadd`
means every multiply in that symbol is fused; there is no unfused product
anywhere in the accumulate. With 193 `%zmm` references the accumulator is in
512-bit registers, which is the register-residency half of entry (7)'s claim.
The 19 `vadd` are the horizontal `reduce_sum` and the `c[i*16+j] +=`, not the
inner product.

**The fused tier is fused as documented**: 15 `vfmadd`, 0 `vadd`; its 7 `vmul`
are the α/β scaling, outside the accumulate.

### The gap this exposes, named

`add_mul_f32` / `add_mul_f64` produce **no standalone symbol** — they are
`#[inline]` and were inlined away, so the counter-test cannot witness them from
the library asm. That is exactly why `examples/ternlog_codegen_probe.rs` exists
in the shape it does: `#[inline(never)]` bodies, `black_box` inputs so nothing
constant-folds, and a self-check that a packed-but-wrong body fails before its
assembly is trusted. **An `add_mul` arm in that probe is the clean follow-up**;
until it exists, the FMA claim for those two functions is verified by reading
only, and is labelled so.

### Method note worth keeping

`--config .cargo/config-v4.toml` is load-bearing here for the reason
`codegen-witness.sh` already documents: cargo JOINS matching `target.*.rustflags`
entries and the LAST `-Ctarget-cpu` wins, so the env-var form passes v4 and THEN
`.cargo/config.toml`'s v3, producing a v3 build that reports itself as v4. This
run used `--config`, which is the same cfg key at higher precedence.

> **⊘ CORRECTED 2026-09-16 (codex/coderabbit, PR #309) — the mechanism above is
> stated BACKWARDS, and the two halves belong to different cargo rules.**
> Cargo joins matching `target.<cfg>.rustflags` across **config sources**
> (`--config` + `.cargo/config.toml`), last `-Ctarget-cpu` winning — that half
> is right, and it is why `--config` is load-bearing. But the `RUSTFLAGS`
> **environment variable is not a config source**: it is mutually exclusive
> with them and REPLACES the lot, so it can never "pass v4 and THEN v3."
>
> The real trap runs the other way, and `CLAUDE.md` states it correctly: an
> **already-set** `RUSTFLAGS` (from anything in the environment) silently
> discards `config-v4.toml`'s `-Ctarget-cpu=x86-64-v4` entirely, so the arm
> measures whatever that env var says while the command line claims v4. That
> is why every v4 invocation is written `env -u RUSTFLAGS cargo --config …`,
> and why the parity program prints `avx512f=true|false` rather than trusting
> the flag it was launched with.

## 2026-09-16 (7) — `array_windows` + `add_mul` closes TWO different mantissa losses, and "bit exact" splits into two contracts the tree already distinguishes

Operator: *"Und hilft dadurch immer bit exakt zu sein ohne mantissa Verluste —
besonders bei BF16X16 tile Gemm und F32 x add_mul."* Verified at both named
sites, and the verification turned up a distinction worth keeping.

### The two losses the pair closes

**(1) Product rounding.** The exact product of two f32s needs ~48 mantissa bits;
f32 holds 24. An unfused `a*b + c` rounds the product to 24 bits BEFORE the add,
then rounds again. `mul_add` carries the full-width product into the addend and
rounds ONCE. `add_mul_f32` (`simd_ops.rs:158`) is exactly this —
`va.mul_add(vb, vacc)` on `F32x16`, and its scalar tail (`:169`,
`acc[i] = a[i].mul_add(b[i], acc[i])`) uses the SAME fused op, so the tail is not
a second rounding regime and the function does not change behaviour with length.

**(2) Accumulator narrowing — the bigger one, and it is what BF16 is about.**
BF16 carries 8 mantissa bits against f32's 24. `bf16_tile_gemm_16x16`
(`simd_ops.rs`) takes `a_bf16: &[u16]`, `b_bf16: &[u16]` and `c: &mut [f32]`,
decodes BF16 → f32 **once, before the loops** (`bf16_to_f32_batch`), then
accumulates entirely in an `F32x16` REGISTER via `mul_add`, writing to `c` only
at the closing `reduce_sum()`. **BF16 is the input format and never the
accumulate format.** Round-tripping the accumulator through BF16 storage would
truncate 16 mantissa bits per step — a loss of a different order than (1).

**Where the const window comes in:** `array_windows::<{PREFERRED_*_LANES}>`
makes N a compile-time constant so the chain unrolls into registers and the
accumulator is never spilled. A spill to a narrower slot re-opens (2), which is
why the const size is not an ergonomic detail.

### ⊘ But "bit exact" is TWO contracts here, and the tree chose differently for each

`simd.rs:632-641` states it plainly for the f64 GEMM:

> *"Crate-native tiled f64 GEMM … with a bit-exactness contract: **unfused
> mul+add in ascending-k order** per element → bit-identical on every backend
> (AVX-512/AVX2/NEON/WASM/scalar) and, at α=1 β=0, bit-identical to the naive
> triple-loop reference."* — `gemm_f64_tiled_fma` is *"the fast fused tier (same
> tiling/order, one rounding per step) … **not the backend engine, because its
> scalar polyfill can lower to libm `fma()` on baseline builds**."*

So:

| sense of "bit exact" | how it is achieved | which kernel |
|---|---|---|
| **fewest roundings / no mantissa loss** — the operator's sense | FUSE: one rounding per step | `add_mul_f32/f64`, `bf16_tile_gemm_16x16`, `gemm_f64_tiled_fma` |
| **reproducible across backends and against the naive reference** | DO NOT fuse, and pin the k-order | `gemm_f64_tiled` — the ground-truth GEMM for probes/certification |

They pull opposite ways for one reason: whether `mul_add` becomes a hardware FMA
or an unfused pair is a TARGET property (the scalar polyfill may reach libm
`fma()`), so fusing buys accuracy at the cost of cross-backend identity. The
accuracy sense is right for compute; the reproducibility sense is what a parity
oracle needs. A session citing "bit exact" about a float kernel must say which.

### One adjacent finding, named and NOT fixed

`bf16_tile_gemm_16x16` allocates inside its `(i, j)` double loop — a
`vec![0.0f32; k]` per column gather, so 256 allocations per call, plus the two
decode buffers. `.claude/rules/data-flow.md` §1 says "never allocate inside a hot
loop — slice into pre-allocated storage". Recorded here rather than drive-by
fixed; it is a real defect in a kernel nobody asked me to touch today.

## 2026-09-16 (6) — ⊘ `array_windows` exists for `add_mul`, not for "overlap"; I had the right conclusion from the wrong reason

Operator: *"array_windows ist immer für add_mul um rounding roundtrips zu
vermeiden."* Verified against the facade, which says it itself
(`src/simd.rs:625-630`):

> *"`array_chunks` (non-overlapping) and `array_windows` (overlapping) are the
> stable-Rust foundation primitives for SIMD-staged kernels — **together with
> `add_mul_f32` / `add_mul_f64` below**, they reach within a few % of a
> Cranelift-JIT'd inner loop on the BLAS-graph GEMM path and are the reason the
> JIT-native option was deemed unnecessary."*

And `src/simd.rs:142-150` exists solely to serve it: `PREFERRED_F64_LANES` is
declared per arm (8 avx512 / 4 avx2 / 2 neon / 2 wasm / 4 scalar) *"for
`array_windows`"*, with the documented call shape
`data.array_windows::<{PREFERRED_F64_LANES}>()` → `F64x8::from_array(*window)`.

**Why the const size is the whole point.** `array_windows` yields `&[T; N]` with
`N` a compile-time constant, so the FMA chain unrolls into registers and the
accumulator never spills. A dynamic-length `slice::windows()` cannot, and every
spill/reload is an extra rounding — the "rounding roundtrip". One fused
`mul_add` per step, one rounding; the alternative rounds at the multiply, again
at the reload, again at the add.

> **⊘ CORRECTED 2026-09-16 (coderabbit, PR #309) — "every spill/reload is an
> extra rounding" is FALSE and mis-attributes a real effect.** An `f32` spilled
> to memory and reloaded as `f32` is bit-exact; the store/load is lossless.
> Rounding enters only on a NARROWING store (`f32 → bf16`/`f16`), or where a
> wider accumulator is forced back to the narrow type.
>
> The rounding difference being described is real but its cause is **FMA, not
> the spill**: `mul_add` computes `a*b + c` with a single rounding at the end,
> where separate multiply-then-add rounds the product first and the sum second.
> That is one extra rounding per step, and it is present whether or not
> anything spills. Read the paragraph above with "spill/reload" replaced by
> "the un-fused multiply's intermediate rounding"; the conclusion (prefer one
> fused `mul_add` per step) is unchanged and the mechanism is now the right one.

**My error, recorded because I said it out loud.** I had written that
`array_windows` "fits nowhere in this wave" because *a compare-to-mask has no
overlap*. The conclusion is right and the reason is wrong: overlap is not what
the primitive is for. A compare-to-mask does not ACCUMULATE at all, which is why
it never reaches for `array_windows` — and a stencil that accumulates over a
fixed window reaches for it even though its windows could be described some
other way.

Helper selection, corrected, for this wave and after:

| helper | for | in this wave |
|---|---|---|
| `slice::as_chunks::<L>()` | non-overlapping lanes **plus the tail**, which a predicate builder must mask | the predicate bodies |
| `array_chunks::<T, L>` | same walk, **tail discarded** (`simd_ops.rs:423` is literally `as_chunks::<N>().0.iter()`) | only where the length is a guaranteed multiple; `array_chunks_checked` surfaces a violation as `Err` instead of truncating |
| `array_windows::<T, N>` + `add_mul_*` | the FMA staging pair, `N` const so the accumulator stays in registers | nowhere — masking accumulates nothing |
| `X::from_slice` / `copy_to_slice` | the typed-wrapper ↔ slice bridge | throughout |

## 2026-09-16 (5) — why worker-side cargo is prohibited ABSOLUTELY: residue is the cost, BACKEND POLLUTION is the correctness failure

Operator, verbatim: *"Worker are prohibited from running cargo"*, and the reason:
*"Würdest du mit jedem worker kompilieren hättest du target residue backend
pollution."* The second half was not written down anywhere and is the stronger
argument, so it now sits in `.claude/rules/agent-cargo-hygiene.md` beside the
residue one.

The shared `target/` holds ONE realization at a time. A target-cpu change
invalidates the cache, so a worker's plain `cargo test` — which takes
`.cargo/config.toml`, i.e. **v3/AVX2** — run after the orchestrator built
`--config .cargo/config-v4.toml` **replaces** the v4 artifacts rather than
adding to them. The next probe reports whichever tier compiled last and says
nothing about which.

**This is plan §17's defect one scale down, and the severity differs.** On the
orchestrator's own runs a tier is merely UNLABELLED — a re-run under a named
config repairs it, which is exactly what happened today (273.9×–300.9× v3 →
110.2×–123.2× v4). With N workers compiling on their own schedule it becomes
UNATTRIBUTABLE: the interleaving is gone and no number can be traced to a
backend afterwards.

One shared `target/`, one realization, one compiler — the orchestrator. Workers
edit. Both worker briefs dispatched today carry the prohibition verbatim as
rule 1, with no carve-out for `test` or `clippy`.

Separately, operator correction to my own framing: **clippy is not compiling.**
I had read the rule file's "tests yes, compile no" as contradicting the absolute
prohibition on the grounds that clippy compiles. It does not — it type-checks and
lints. The rule file was left unedited on that point; only the missing second
reason was appended. Practical consequence for the orchestrator's gates: a green
`cargo clippy` proves types and lints, NOT that a runnable artifact builds. The
evidence for today's landings was the `cargo run --release` probe and parity
runs, not the lint.

## 2026-09-16 (4) — the AVX2 tier's `U8x64` byte compares were scalar loops beside a vectorized `U8x32` that already solved them

Found while scoping T1 gap G1 (the `u8` compare-to-mask family): on the v3/AVX2
arm `U8x64::{cmpeq_mask, cmpgt_mask}` built the `u64` one bit at a time, under a
comment calling itself a "scalar fallback", while `U8x32` in the SAME file
already carried `_mm256_cmpeq_epi8` + `_mm256_movemask_epi8` and an UNSIGNED
`cmpgt_mask` with the sign-bias XOR that AVX2 needs (it has only the signed
`_mm256_cmpgt_epi8`). Both now compose two halves: `(lo) | (hi << 32)`.

**Scope, and it decides where this is exercised:** this body compiles ONLY on
the v3 arm. Under x86-64-v4 `U8x64` is the native `__m512i` from
`simd_avx512.rs` and none of it is reached. Per the operator ruling recorded in
entry (3), v3 is not where this workspace MEASURES — it is where the
realization matrix requires every backend to stay bit-exact, which is the whole
reason to fix it rather than leave it.

Disable run (after the commit `3a5da8c`, so the restore could not eat it):
swapping the `lo`/`hi` halves fails 2 of 3 tests — the scalar-oracle test and
the lane-position test at indices 0/31/32/63. The sign-boundary test correctly
stays GREEN under that disable, because it tests signedness, not composition;
each of the three pins its own property and none of them is redundant.

Gates on the v3 arm: clippy `-D warnings` clean, fmt clean, 70 tests across the
two touched modules, masking parity 11 groups bit-identical.

## 2026-09-16 (3) — ⊘ every reveal-ratio number in this arc was v3/AVX2, including today's; the AVX-512 ratio is 110–123×, and CLAUDE.md was why

Operator ruling: *"It's unacceptable to use avx2 / of course you need to run
ndarray with x86 v4 avx512f."* Correct, and the reason I was not is a
documentation defect I have now fixed rather than worked around.

`CLAUDE.md:84` claimed `.cargo/config.toml` sets `target-cpu=x86-64-v4`
("AVX-512 mandatory"). It sets **v3**, and always has (`.cargo/config.toml:83`),
deliberately — v3 is the portable CI/distribution floor. So a plain `cargo run`
measures AVX2. Every number in §14, in the (5) STORNO, and in my own §16.2
entry earlier today is a v3 number that does not say so. CLAUDE.md now carries
the v4 invocation and the `env -u RUSTFLAGS` trap explicitly.

Same probe, same binary, same host (Xeon with the full AVX-512 set), verified by
the parity program's own `avx512f=` line:

| | v3 / AVX2 | **v4 / AVX-512** |
|---|---|---|
| TCAM sweep | 14 126–15 141 ns | **5 298–5 484 ns** |
| range write | 50–52 ns | 43–49 ns |
| reveal ratio | 273.9×–300.9× | **110.2×–123.2×** |
| ternlogq | 149.0 ns (0.146/word) | **111.6 ns (0.109/word)** |
| coal | 5 630 ns = 0.79 steps | **4 666 ns = 0.62 steps** |

**The generalizable finding: a ratio between two arms that vectorize
differently belongs to the pair AND the target-cpu.** The TCAM sweep gains 2.7×
from AVX-512; the range write is memory-bound and gains ~nothing. The ratio
therefore falls by ~2.5× *because the wider ISA helps the arm being beaten*.
§14's 291 ns/pass (0.285 ns/word) is 2.0× my v3 and 2.6× my v4 per word, so it
belongs to neither run and its config was never recorded — it cannot be placed
on this table at all.

What survives on the correct tier: the matrix's G6 re-scope trigger is "below
~10×", and 110× clears it by an order of magnitude, so the claim stands while
the headline number is more than halved. The SHAPE is config-independent and was
never the headline — the TCAM arm is flat in node size on both tiers, the range
arm tracks the node.

Standing rule: every timing published for this plan names its target-cpu.
`mask_set_range`'s 5/5 tests and the 11 parity groups are green under v4 as
well as v3.

## 2026-09-16 (2) — N1 / T1 gap G6 LANDED: `mask_set_range`, and the primitive changed the measured SHAPE, not only the code

`pub fn mask_set_range(out_words: &mut [u64], lo: usize, hi: usize)` — full
overwrite (bits `[lo, hi)` set, everything else zeroed), address-blind, no
per-bit loop, single-word case its own branch. Plan §16.6 N1; matrix §3 G6.
Consumer wired: `hex_tenant_mq_probe`'s `range_reveal` keeps its `(lo, hi)`
trie arithmetic and calls the primitive for the write.

**The measurement is a MIXED result and is recorded as one.** The probe's range
arm:

| level | rows/node | hand-rolled ns | with the primitive |
|---|---|---|---|
| 0 | 65 536 | 89 | 52 |
| 1 | 4 096 | 54 | 50 |
| 2 | 256 | 44 | 51 |
| 3 | 16 | 43 | 50 |
| 4 | 1 | 43 | 52 |

Faster at large ranges, **marginally slower at small ones**, flat overall.
Mechanism, and it is the reason to keep the primitive rather than the ratio:
the hand-rolled version zeroed the WHOLE buffer and then overwrote the
interior, paying 1024 redundant word writes at level 0 and none at level 4; the
primitive splits the zero-fill around the range, so it writes each word once.
Reveal-vs-TCAM band: **161.8×–343.5× → 273.9×–300.9×** — a higher floor and a
flatter curve. Both bands are one host, one fixture, one seed; §16.2's
portability caveat applies unchanged.

`n` read 6 556 ns with residual 2.2 % here against 7 678 / 15.9 % on the
immediately preceding run of the SAME binary. That spread is cross-run noise on
this host, not an effect of the change — recorded so neither number is cited as
a before/after.

**Disable runs, both red-then-green, both after the commit (`33716b9`) so the
restore could not eat the work:**

| disable | observed |
|---|---|
| drop the three zero-fills and make the single-word write an `\|=` (i.e. OR, not overwrite) | 3 of 5 unit tests FAIL, including `..._overwrites_a_dirty_destination_rather_than_oring`; the two `should_panic` guards correctly stay green |
| make the single-word branch unreachable so it falls into the two-edge path | 2 of 5 unit tests FAIL **and the parity program ABORTS** — so the new `0xBxx` group is non-vacuous, not decoration |

Gates: clippy `-D warnings` clean, `cargo fmt` clean, 5/5 unit tests, masking
parity **11** groups bit-identical (was 10), probe gate (range mask == TCAM
mask, popcount == node size) green at every level.

Not built, named: no OR-ing variant (no consumer, and a zero-caller function is
dead code here). Still open from §16.6: whether a nibble-aligned
`reveal(prefix, level)` beats the general `[lo, hi)` — the general form shipped
first as a decision, not a finding.

## 2026-09-16 (1) — census of this plan against the board and git: four governance defects, a fourth hex-tenant run, and the wave is the DuckDB matrix's own T1 gap list

Three read-only censuses (ndarray code, ndarray plan+board, lance-graph
consumers) plus my own verification of every decisive claim. Full text:
`.claude/plans/gemm-ternlog-mask-consolidation-v1.md` §16.

- **§14's numbers are stale against entry (5)'s STORNO, and the STORNO's own
  commit `e5a87e6` edited this plan without touching them** (verified by diff:
  one line changed, §15's tail law). §16.1 tabulates every correction.
- **A fourth hex-tenant run** (§16.2) puts the reveal ratio at 161.8×–343.5×,
  below the stated ~200× floor, so across four runs the honest range is
  ~160–490×. Its `ternlogq` is 152 ns/pass against the board's 280–300 — a
  different HOST, not a better estimate. Consequence worth keeping: **coal
  denominated in "maintained steps" is not a portable unit** (µs fell, steps
  rose, because the step got cheaper). The invariant across all four runs is the
  SHAPE: the TCAM arm is flat in node size, the range arm tracks it.
- **`D-GTM-0m` names two unrelated probes** nine days apart (`f1f4023`
  behavioural soak, `d9459f0` hex tenant). Not renumbered — that would break the
  commit messages carrying the results — but no new work may use the id.
- **`D-GTM-0n` is measured, committed, and in NO governance doc.** Its
  mask-vs-sparse-survivor crossover (0.1–0.8 % active) is directly relevant to
  §12.5 pt 2's "no mask-beats-sparse claim until a sparse arm exists", and that
  question could not be asked while the probe was invisible.
- **The wave is not new.** `duckdb-to-v3-translation-matrix-v1.md` §3 already
  lists G6 (`mask_set_range`), G1 (u8/u16 compare-to-mask) and G2 (ordered
  u64/i64) as verified-absent with pre-registered falsifiers. N1 = G6 (two
  consumers working around it, payoff measured). N2 = G1 (two fixtures measure
  the 4× widening cost; the matrix's falsifier stands unchanged). N3 = G2 —
  **PR #308 answers the matrix's own open question**: the ordered-u64 predicate
  count is ≥ 1, and 100 % of the real offsets exceed 2³², so narrowing is
  unsound. G2 is a gap.

## 2026-09-14 (5) — STORNO on entries (3) and (2), from the #307 council (measurement-skeptic, kernel-membrane, overclaim): same numbers, tighter words

The numbers stand; the wording ran past them. Corrections, each to the sentence it replaces:

- (3) *"full-field −14 %"* → **−5 % to −14 % across two runs** (14 517 vs 16 944 and 16 507 vs 17 462): within this density's cross-run noise, i.e. no reliable full-field win over the per-bit loop. The table pinned the better run.
- (3) *"node-span −66 % (n 17.0 → 5.7 µs)"* → **on this fixture (frontier confined to one 64-word level-1 tile, 1/16 of the field, 29 % of the tile span), restricting the shifts to the tile span cuts the x=0 STEP from 16.9 to 5.7 µs (−66 %, one run).** It is a step ratio, not an op ratio: every arm still carries the full-field housekeeping (scratch zeroing, `OR2_AND`, the reverse walk over 1024 words) AND the probe's own per-rep reset — the `rails_run` copy is **786 KiB** (65 536 × 12 B), not the "8 KiB" the probe comment said (fixed), ~1 µs per step amortized inside every `n`. A frontier straddling k nodes pays Σ spans.
- (3) *"the ratio survives the degree-1 ablation"* → **a −33 % gain survives** (4 487 vs 6 704); the ratio halves. What the ablation shows is that the word op's advantage is not hex-specific; the other half of the degree-6 gain scales with the per-bit loop's direction count.
- (3) *"remaining 5.7 µs is the field-wide housekeeping"* → housekeeping **plus** the reset amortization; neither is separated.
- (3) *"delta-frontier on top of the node span buys nothing (5.7 → 6.0)"* → no gain; the +0.4 µs is inside single-window noise, not a finding.
- (2)/(3) *"coal = 8.9 µs = 0.48 maintained steps"* → **8.8–13.7 µs across three runs = 0.47–0.76 steps at x=4** (single window each). *"ternlogq 281 ns/pass"* → 280–300 across runs, max residual ≤ 2.8 %; the "1.7 % at x=1" is fit-derived. *"228–462×"* range-reveal ratio → ~200–490× across three runs at N = 65 536; the range arm's floor is the 8 KiB output clear.
- (3) *"68/68 gates"* → 68/68 probe ROWS pass the three spread gates on one fixture and one seed. *"1.8 % density"* → 1.8 % of the field, **29 % of the tile span** — the denominator that explains why the word op loses full-field and wins node-span.
- Method: one 50 ms window per cell, no repeats, no variance reported; cross-run spread is visible only because three runs were banked (ladder x=0 spread 3 %, `shift` 14 %, coal 56 %). Single-fixture observations, all of them.
- Kernel-membrane, on `mask_shift_morton`: the slice IS the field — a sub-span shift is NOT the restriction of the full-field shift (no carry crosses the span edge). The probe's node arm was correct only because a level-1 tile is Morton-aligned and the source is confined to it; that law is now on the op's doc and the probe asserts `lo % len == 0` at the call site. The op is a lattice axis shift (four Cartesian moves; hex diagonals are two-call compositions), renamed as such in its docs.
- Codex P2 on the probe: the Hebbian reverse walk credited any predecessor in the accumulated `state`; under the delta-frontier arms only `delta` cells propagated, so an older active neighbour of a newly reached cell could be credited for a firing it did not carry. Fixed (attribution against the step's SOURCE frontier, `delta` published after the walk) and **measured inert on this fixture — all 68 rows' fired/step and survivors identical before and after** — because eligibility is static here: an older predecessor's target was already settled when that predecessor was itself in the delta. Real for dynamic eligibility, unobservable in this probe.

## 2026-09-14 (4) — D-MRX-0: `*_to_mask_under` — the gated predicate mask-risc's `Pred { under }` promised and T1 lacked

**Why now.** lance-graph #1225's kernel-membrane review (PR2 council) ruled the
executor may not compose a gated predicate from `*_to_mask` + `mask_and` (the
whole plane, twice) nor skip words itself (a compute path above the facade):
*"PR3 lands `*_to_mask_under` first."* This is that word.

**Shape.** ONE private engine, `pack_under::<T, L>(name, values, under, out,
group_bits)`: `out[w] = under[w] & pred(values)[w]`, the predicate evaluated
only where `under[w] != 0`. The skip is word-granular (64 rows) — the unit
the caller holds; a per-group skip is reachable and deliberately not done. An
executor may skip coarser (mask-risc speaks of 1024-row chunks) with a result
identical by construction (a skipped chunk is an all-zero gate) — not
exercised by any test. COMPARE cost ∝ live gate WORDS (a sparse frontier
spread across every word pays every compare); the per-word gate test and
zero store stay ∝ rows/64; no timing of the skip exists, only the call count
below. The predicate's own tail law makes a phantom gate bit past `n` vanish —
the AND conforms regardless, so a gate never needs cleaning before use
(surplus `under` words are never read). Ten public
members, one per `Pred` variant (`gt/lt/ge/le/eq/ne_i32`, `eq/ne_u32`,
`ternary_match_u32/u64`), each one `pack_under` call over the SAME lane op its
ungated sibling uses — no new backend semantics, so no backend file changed.

**Falsifiers.** (1) family ≡ `ungated & gate` word-for-word at ten lengths with
phantom gate bits present; (2) the skip is MEASURED: a counting closure sees
20 of 40 groups under an alternating gate, 40 under all-ones — disable-run
red (`left: 40, right: 20`) with the `gate == 0` early-out removed, green
restored (verified once, not re-runnable); (3) phantom bits do not leak at
n = 70; (4) short gate panics; (5) each public member is ONE `pack_under`
delegation, counted from the source, so the skip test on the private engine
covers all ten;
doctests 10/10. Parity harness group 10 (`0xAxx`, `check_predicates_under`):
alternating-zero gate with random phantom bits, reference reads the gate BIT
per row. Native (AVX2), nightly (`core::simd`), wasm simd128 and wasm scalar: all
10/10 bit-identical here; neon has no qemu in this sandbox, and the
`neon-simd/parity-qemu` CI job on #307 is the witness for that arm (green).

**Allocation.** Engine + first member by the orchestrator; nine members +
tests by a worker agent against a written spec (its Bash died on a full disk
mid-run — the tasks tmpfs and the checkout share one allowance — so it landed
Tasks A–C unverified and reported exactly that; the orchestrator gated
centrally after freeing 6.5 GB of stale scratch targets and landed the parity
arm itself). W1a deviation record as for `mask_andnot` / `mask_ternlog`:
free-fn family shape beside its siblings, not a struct method.

**Loose ends.** The strided operand family (12-in-16-byte register compares
for `LaneRef`) and `u8/u16/u64` compare-to-mask (DuckDB matrix G1/G2) remain
T1 gaps; neither is needed for PR3's first executor.

## 2026-09-14 (3) — D-GTM-1m MEASURED: `mask_shift_morton` lands; the win is in the NODE SPAN, not the op — n = 17.0 → 5.7 µs (−66 %)

`mask_shift_morton` (255c36d) is bit-exact (F1–F4, parity 9/9 on native/
nightly/wasm/wasm-scalar; neon-qemu absent here) — and over the FULL field it
barely moves `n`: 14.5–16.5 µs vs 17.0 µs for the per-bit loop. The worker
implementer named the mechanism correctly: the op is FIELD-size-bound (1024
words × ~8 passes per direction) while the per-bit loop is ACTIVE-bound, so at
1.8 % density they cost about the same and the op loses once gates thin the
frontier.

**The fix is the fixed-spatial-distribution dividend a second time.** A trie
node is a contiguous word span AND a square Morton sub-field (the level-1 tile =
64 words = a 64×64 field, `log2(64)` even), so the shifts run over the node's
own span with no correctness change (the source ⊆ tile, so no carry enters the
span; a carry leaving it is what `& tile` removes anyway). Measured, dirs = 6,
x = 0, same gates green (68/68 rows, 0 heap B/step):

| arm | ns/step | vs ladder |
|---|---|---|
| ladder (per-bit, full state) | 16,944 | — |
| nnue (per-bit, delta frontier) | 9,296 | −45 % |
| shift (word op, full field) | 14,517 | −14 % |
| **node (word op, tile span)** | **5,677** | **−66 %** |
| node+g / node+nn / node+nn+g | 5,722 / 6,044 / 5,774 | — |

Delta-frontier on top of the node span buys nothing (5.7 → 6.0), as predicted:
a span-bound op does not care how many bits are set. Degree-1 control: node
4.5 µs vs ladder 6.7 µs — the ratio survives the E-Q8 ablation, so the gain is
the word op, not the six. The ternlog fit is unchanged (281 ns/pass, n = 17.0 µs
on the ladder arm by construction). Remaining 5.7 µs is the field-wide
housekeeping (scratch zeroing, `OR2_AND`, the Hebbian reverse walk over 1024
words) — the next rung restricts THOSE to the node span too and re-measures;
not claimed here.

Rule extracted: **a word-level op pays for the span it is given; give it the
node, never the field.** The same statement as "top-down is a range, not a
compare" (2026-09-14 (2)), now on the grey side.

## 2026-09-14 (2) — D-GTM-0m: the hex TENANT — top-down traversal AND spread on ONE Morton-keyed SoA; `step = x·ternlogq + n` measured, and the chain is 1.7 % of it

Probe: `examples/hex_tenant_mq_probe.rs` (`--release`, committed; output banked
in the session scratchpad). Operator statement it builds (2026-09-14): *"static
traversal top down AND plasticity (spread) in the same substrate — SoA gets a
hex tenant with 6×2×8 bit and the field is a trie (fixed spatial distribution)."*
This is `gemm-ternlog-mask-consolidation-v1.md` §9 M1/M1b/M2/M3 and §11.10
(`substrate == mask geometry == projection surface`) executed on the merged #306
facade, not argued. Substrate: 65,536 rows = 256×256 axial hex cells, **row =
Morton(q, r)**, payload = the V3 12-byte register read `6×(u8:u8)` with rail `d`
= hex direction `d`, `u8:u8 = (permeability, strength)`. §9 R1 ("not obviously
the same six") is resolved by construction: adjacency and carving ARE the same
six once the rail index is the direction. Three gates, all green (32/32 cells):
range reveal == TCAM reveal at every level/prefix; Morton-arm spread == an
independent row-major axial BFS at every step (plasticity bytes compared too);
hot-path heap = **0 B/step** everywhere (counting allocator).

**White — top-down is a RANGE, not a compare.** A trie node at nibble level L is
`2^(16−4L)` CONTIGUOUS rows, so revealing it is a range write: **49–99 ns** vs
**22.4–22.8 µs** for the general `ternary_match_u32_to_mask` sweep over the
address column — **228–462×**. That is the fixed-spatial-distribution dividend
stated as a number: the TCAM op stays for addresses that are NOT laid out (the
D-GTM-0l linker case); a minted, Morton-keyed tenant never pays it.

**Grey — the cost model, fitted (identity gates, survivors held at 1175):**
`step = x·ternlogq + n` with **ternlogq = 291 ns/pass** (8 KiB masks, 0.285
ns/word) and **n = 17.3 µs**, max residual 2.8 % over x ∈ {0,1,2,4,8,16,32}.
So at x = 1 the chain is **1.7 %** of the step; even x = 32 only doubles it.
`n` is the ONE non-mask op on the path — the per-active-bit hex shift (dilated-
integer add per direction). **That is the missing substrate word**: a mask-level
neighbour shift on the Morton lattice (`mask_shift_hex(state, d, dst)` — within
a nibble a 4×4 block shift, carries across blocks), which would fold `n` into a
handful of word passes. Filed, not built. First rung without it: the **NNUE
reading** — spread from the DELTA frontier (`scratch & !state`), never from the
accumulated state — gives the identical closure (gate green) at **8.8 µs**
(−48 %), 8.4 µs with the real gates. The E-Q8 control is in the table (degree-1
arm: 7.0 µs, 301 survivors — a different closure, so a cost floor, not a cost
equivalence).

**Coal.** One re-chain (regenerate a resident mask from its column,
`gt_i32_to_mask` over 256 KiB) = **8.9 µs = 30.6 ternlogq passes = 0.48
maintained steps** at x = 4. M2 is linear: x → x±1 is one pass (291 ns), no
cliff. M1b generation (6 eligibility masks) = 75 µs once per mask generation.
Plasticity: 740 rows' strength bytes bumped IN the register (1,263 firings over
24 steps), on survivors only — the first version fired on every re-reached cell
the gates then removed, which is the "fire before you know it survived" bug the
reverse walk fixes.

**Stated limits.** The T1 compare is i32-wide, so the u8 permeability column is
widened 4× for `gt_i32_to_mask` — `n_gen` and coal are UPPER bounds; a u8/u16
compare-to-mask is a T1 addition. One fixture density (62 % permeable), one
tile size, timing floor 50 ms, no `perf`. No production caller; this is W0.

## 2026-09-14 — AVX2 arm of the mask family MEASURED, not rewritten: 6 of 10 shapes were already packed, 4 earned intrinsic realizations

**The pre-compaction plan was wrong, and the instrument said so before code
was written.** The five-flavour audit (entry below) scheduled a rewrite of
`simd_avx2.rs`'s `U64x8`/`I32x16` from `avx2_int_type!` array polyfills to
native `[__m256i; 2]` types. Before doing it I added the mask family to the
codegen oracle as Group F (`.claude/knowledge/simd-codegen-oracle/probes.rs`,
ten `#[inline(never)]` probes calling the SHIPPED library methods, each with
a runtime self-check against the bit-serial definition) and ran it on the
untouched polyfill at `-Ctarget-cpu=x86-64-v3`:

| shape | packed / scalar-lane-arith |
|---|---|
| `ternlog::<MAJ3>` / `::<0xCA>` u64x8 | 18 / 0 |
| `ternlog::<XOR_AND>` u32x16 | 8 / 0 |
| `andnot` u64x8 | 6 / 0 |
| `popcnt` u64x8 | 21 / 0 (vpshufb nibble LUT, not 8× popcntq) |
| `xor_popcount` u64x8 | 25 / 0 |
| **`rotate_left`** u64x8 | **0 / 8** `rolq` |
| **`reduce_max`** i32x16 | **0 / 17** `cmpl` |
| **`gt_bitmask`** i32x16 | **23 / 3** MIXED — lanes 0, 13–15 peeled to scalar |
| **`cmpge_zero_mask`** i32x16 | **17 / 11** MIXED — same peel |

The whole bit-logic half — the generated Shannon ladders, andnot, popcount
— was packed from scalar source, exactly the oracle README's standing
finding ("a recent PR hand-wrote ~700 lines of intrinsics to fix a gap that
did not exist"). A `[__m256i; 2]` rewrite would have re-implemented six
already-packed shapes and broken every `.0[i]` site in the file's seven
`U64x8`/`I32x16`/`U32x16` impl blocks for nothing.

**What shipped instead (backend-local, narrow `unsafe`, no `#[target_feature]`):**
`U64x8::rotate_left/right` → `vpsllq`+`vpsrlq`+`vpor` per 256-bit half
(uniform xmm count; 10 packed / 2 scalar — the 2 are `n % 64` / `64 - n`
count setup, not lane data); `I32x16::reduce_min/max` → `vpminsd`/`vpmaxsd`
tree 16→8→4→2→1 (8 / 0); `I32x16::gt_bitmask` → `vpcmpgtd` + movemask per
half (9 / 0); `I32x16::cmpge_zero_mask` → complemented sign-bit movemask
(10 / 0). SAFETY precondition on every block: this file is the x86-64-v3
backend, `.cargo/config.toml` pins the target-cpu for every x86_64 build
that selects the arm — the footing the native `U16x16` already stood on.
Oracle re-run: ALL PROBES MATCH; Group F rows now carry `expect =
"vectorized"` with 60 % floors and both runs' numbers in the notes.

**Two stale claims corrected in the same pass.** `I32x16::gt_bitmask`'s doc
comment said the oracle had measured a clean packed lowering for "exactly
this form" — it had not been probed; measured, it was the mixed peel above.
And `simd.rs`'s AVX2-arm comment claimed `simd_avx2.rs` carries
per-function `#[target_feature(enable = "avx,avx2,fma")]` — grep finds
zero, and by the operator's standing rule there must be none (one backend
file, one compile-time target). Both rewritten to what is true.

**Instrument findings, recorded not explained.** (a) `scripts/neon-asm-rung3.sh`
misreported `check_ternlog_all_tables` as scalarised on its first real run
because it counted LLVM's `.LBB*` basic-block labels as symbol boundaries —
684 vector ops fragmented into hundreds of 4-op stubs. Fixed (function
symbols only) and the scalar reference oracles excluded from the gate: rung
3 PASS at 794 vector / 33 scalar. (b) The oracle's untouched hand-written
`shiftor_rot_u64x8` probe flipped 0→10 packed in the same run that made the
library rotate an intrinsic, while its two siblings stayed scalar; mechanism
not established, noted on its baseline row as a finding about the instrument.

**Gates on the final tree:** v3 clippy `-D warnings` + full lib 2292/2292;
v4 clippy + 114 masking/simd tests; aarch64 check + rung 3 PASS; WASM parity
OK; oracle ALL MATCH. New falsifier
`i32x16_compare_bitmasks_and_reductions_at_lane_extremes` places the signed
extremes at lanes 0/7/8/15 and walks MIN/MAX through every lane, so a
wrong half order or a lane-dropping tree cannot pass it.

## 2026-09-13 (2) — FIVE-FLAVOUR AUDIT of the masking substrate: U64x8/I32x16 were SCALAR on NEON, WASM and (as array polyfills) AVX2

**Operator correction, verbatim in substance:** *re-read the dispatch
architecture before using `safe_intrinsic_probe` to establish policy.* There
are five execution flavours — (1) x86-64-v3 default/CI → `simd_avx2`;
(2) AVX-512/v4 → `simd_avx512`; (3) `target-cpu=native` → backend from the
build host's CPUID; (4) `nightly-simd` → `simd_nightly`/`core::simd`;
(5) `--features runtime-dispatch` → one LazyLock capability detection, then the
selected kernel. **`#[target_feature]` propagation is NOT the architecture.**
For every compile-time flavour the selected backend file IS the capability
proof and raw intrinsics stay at a narrow backend-local `unsafe` boundary; for
flavour 5 the LazyLock branch is the proof; nightly inherits no ISA contract.
**Never route a mask primitive through Scalar because rustc wants `unsafe` at
an intrinsic.** (Measured: PR #306 adds no `#[target_feature]` outside the
probe's two demonstration arms; the worker briefs forbid it verbatim.)

**The audit's finding, the one that mattered:** the mask family is built on
`U64x8` (all bulk algebra + ternlog) and `I32x16` (the signed-compare family),
and `simd.rs` resolved BOTH to the **scalar** backend on aarch64
(`:390-393`) and wasm32 (`:408-414`), while the v3 arm's are `avx2_int_type!`
array polyfills. Only the `U32x16` paths (`eq_u32`/`ne_u32`/`ternary_match_u32`)
reached NEON/v128. So the "424 NEON vector ops" rung-3 measurement was on the
one lane type the family barely uses, and every `mask_and`/`mask_ternlog`/
`gt_i32_to_mask` ran scalar loops on three of five flavours. The
`agnostic-surface-cpu-matrix.md` rows claiming NEON `4×uint64x2_t` /
`4×int32x4_t` were wrong (the dispatch-architecture matrix's ❌ was right).

**Fix (PR1 scope — "backend-local polyfill completion"):** native `U64x8`
(`[uint64x2_t;4]` / `[v128;4]` / `[__m256i;2]`) and `I32x16` (`[int32x4_t;4]` /
`[v128;4]` / `[__m256i;2]`) in `simd_neon.rs`, `simd_wasm.rs`, `simd_avx2.rs`
with the FULL scalar `impl_int_type!` surface (so nothing that compiled
against the scalar re-export breaks — census: no consumer constructs these
types or reads `.0`); generator arms for their `ternlog`; `simd.rs` re-export
flip; harness arms (`check_u64x8_algebra`, `check_i32x16_compare`) on NEON and
WASM; `scripts/neon-asm-rung3.sh` — the rung-3 count made symmetric
(same mnemonic set on v-regs and w/x-regs, incl. `orn`/`mvn`), attributed per
symbol, with a gate that every `ternlog` symbol is vector-dominant.

**Recorded limits, not fixed here:** flavour 4 — the mask family does not
compile under `nightly-simd` (`I32x16` has `cmpgt_mask`, not `gt_bitmask`;
`U64x8` has no `andnot`; `ternlog` is the 36-op minterm) — PRE-EXISTING (same
calls lived in `simd_int_ops` before #306; CI's nightly job is skipped).
> ⊘ SUPERSEDED within #306 (e730109 "nightly realization complete"): the
> nightly arm now carries `gt_bitmask`, `andnot`, `ternlog` and the W1a
> types; the parity program runs on it (`masking-parity.sh nightly`) and
> the matrix's nightly row exercises it. The limit above is history.
Flavour 5 — no mask trampolines in `simd_runtime`; a release binary runs the
v3-compiled mask kernels on every host. Both are separate decisions.

**Council corrections folded in (C2, overclaim audit):** "≤ 7 ops" → 7/8 per
vocabulary, now asserted by the generator; "113/113" → the filter is named;
the x86 256-table sweep gained a `U32x16` twin; "public surface unchanged" →
facade-preserved, module paths removed; `#![forbid(unsafe_code)]` is now
declared on `simd_masking_ops.rs` rather than claimed; the wasm harness
comment no longer claims the NEON equality it does not run; `mask_any` is
documented tail-blind (its pair `mask_all` takes `n_rows`); the generator gained
`--check` (regenerate-and-diff; a hand-edited body is now detectable).

## 2026-09-13 — `simd_masking_ops.rs` + generated backend-local `ternlog` bodies + the DuckDB-vector-execution primitive set (PR1 of the mask-RISC arc)

**Three-layer contract, operator-ruled this session — the architecture law
this entry exists to make durable:**

```text
consumers (lance-graph-mask-risc, lgj-abi kernels, planner)
        │  semantic ops only: TERNLOG<IMM>, AND, XOR, COUNT, eq→mask …
        ▼
simd_masking_ops.rs     slice/chunk/tail ergonomics, *_assign forms,
        │               mask composition, masked reductions — NEVER an ISA
        ▼
simd.rs                 architecture-agnostic lane types, compile-time selected
        ▼
simd_{avx512,avx2,neon,wasm,scalar}.rs   each owns its realization, as a PEER
```

- **POLYFILL LAW.** ndarray is the ISA membrane. Every public mask/SIMD
  primitive a consumer uses has compile-time implementations for AVX-512,
  AVX2, NEON, WASM SIMD and scalar. **Scalar is a peer backend, not a
  fallback.** No runtime ISA dispatch, no fallback chains. Hardware-specific
  optimisation — including truth-table specialisation of `ternlog` — lives
  entirely inside the corresponding backend file. Consumers never branch on
  ISA; `TERNLOG` stays semantic above the backends.
- **BACKEND LAW.** No shared generic/polyfill implementation body that the
  backends delegate into. Shared *tests* and shared *generated truth-table
  logic* are fine; a shared *runtime* body is not. The route to remove
  repeated source is code generation emitting backend-LOCAL bodies.

**What landed:**

> **AMX fill (2026-09-14):** `src/hpc/amx_ops.rs` — the surviving
> `X86InstrAMX.td` surface (amx-transpose is absent by design) as mnemonics
> with `const` tile operands (INT8×4, BF16, FP16, COMPLEX×2, FP8×4, MOVRS×2,
> AVX512 row ops ×6 under `avx512f` cfg, STTILECFG/TILELOADDT1, all 8 tiles)
> plus TF32 as hand-encoded raw bytes (nightly's LLVM 23 rejects the
> mnemonic; b80fd83). `amx_features()` per LLVM `Host.cpp` bits;
> `amx_report()` prints the tiers. Encoding falsifiers read each wrapper's
> bytes out of the test binary's ELF symtab on any x86 host: the four
> GEMM-tier sequences are pinned to the EMR-VALIDATED table, every other
> pinned op is pinned to LLVM's own emission (a drift guard, not silicon
> validation). The "mirrored operand convention" turned out to be a misread
> of that table (Gotcha 15). Extended tiers are assembler-verified only.

> **CI finding (2026-09-14, e730109 red on `tier4-avx512-check`):** `ci.yaml`'s
> workflow-global `RUSTFLAGS: "-D warnings"` REPLACES every `.cargo/config*`
> rustflags entry (cargo precedence: RUSTFLAGS > target.<triple> > target.<cfg>
> > build). Consequences, both measured: (a) the v4 job never had a
> target-cpu, with the env-var recipe (which loses to the joined cfg `v3`
> locally) or with `--config` (erased by the global env in CI) — the new
> vpternlog assertion caught it at 0; (b) EVERY x86 job in CI builds at the
> x86-64 baseline, without the v3 pin and without the dalek/poly1305 `--cfg`s
> that `.cargo/config.toml` exists to apply. (a) is fixed in this PR
> (`env -u RUSTFLAGS` + `--config .cargo/config-v4.toml`, `-Dwarnings` moved
> into that file). (b) is pre-existing and out of this PR's concern: the fix
> is a triple-scoped `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS` for the
> x86 jobs plus per-target flags for nostd/wasm/aarch64, its own PR.

1. **`src/simd_masking_ops.rs`** — the mask family moved out of
   `simd_int_ops.rs` wholesale (predicates→mask, mask algebra, ternlog,
   masked reductions, care-masked register match, blend) with its tests.
   `simd_int_ops.rs` is integer arithmetic/conversion again. Every moved
   `pub fn` (31/31) still re-exports through `ndarray::simd`, AND the 13
   mask functions that were public on master as `ndarray::simd_int_ops::<f>`
   (`simd_int_ops` is `pub mod`, so those were public paths — the first
   draft dropped them and called the surface "unchanged", C2; CodeRabbit
   round 2 caught the downstream break) are re-exported from `simd_int_ops`
   as a compatibility surface, verified complete by diffing master's
   `pub fn` list against HEAD's `pub fn` + `pub use` set (0 missing). The
   canonical path is the facade; `lance-graph-planner`
   `examples/dcr_w0_replay_budget.rs` moves to it in the lance-graph PR.
2. **`tools/gen_ternlog_bodies.py`** — Shannon-lowers each 8-bit table into
   two 2-input tables (`f = (!c & T0) | (c & T1)`), ≤ 7 ops (the naive
   minterm form was up to 36), self-checks all 256 tables in Python, and
   PRINTS each backend's body in that backend's own vocabulary between
   `GEN-TERNLOG` markers (worst case **7 ops** where the vocabulary has a
   native and-not — NEON `vbic`, WASM `v128.andnot` — and **8** where and-not
   is spelled `x & !y`, the avx2/scalar operator vocabularies; the generator
   ASSERTS these bounds on the emitted text, `count_ops`; the earlier "≤ 7 for
   any table" was wrong for two of four backends — C2 council finding): operator traits on the array lanes (avx2, scalar),
   per-`u32`-lane for NEON (`#[cfg(target_arch = "aarch64")]`-gated helper),
   `v128_*` intrinsics for WASM (helper inside the cfg-gated `wasm32_simd`
   module). AVX-512 keeps `_mm512_ternarylogic_epi64` untouched. The generic
   `simd_ternlog_lower.rs` that a first cut shared across four backends was
   DELETED — it violated the Backend Law and also blew the debug stack
   (`#[inline(always)]` × 256 tables in one test frame).
   Two generator traps recorded: a `const` item cannot read the enclosing
   fn's `IMM` (E0401) — the tables are `let`-bound and fold identically after
   monomorphisation; and the helper must be placed INSIDE the cfg-gated
   module or every host compiles it and fails to resolve the intrinsics.
3. **New primitives** (all through `ndarray::simd`): `lt/ge/le/ne/eq_i32_to_mask`,
   `ne_u32_to_mask`, `mask_not{,_assign}` (tail re-cleared against `n_rows`),
   `mask_xor{,_assign}` (its own primitive, lane `^` — NOT `ternlog::<XOR3>`,
   whose AVX2 minterm cost is pointless for a native op), `mask_any`,
   `mask_all`, `ternary_match_{u32,u64,strided}_to_mask` (care-masked
   register match via `ternlog::<XOR_AND>` + zero test — the TCAM shape of a
   V3 12-byte facet), `masked_min/max_i32`, `blend_i32`; immediates
   `XOR_AND = 0x28`, `AND2_OR = 0xEA`. Ordered compares derive from `gt`
   by complement, so they are exact at `i32::MIN`/`MAX` (threshold shifting
   underflows).

**Acceptance matrix, measured (not asserted):** for every IMM in 0..=255,
bit-serial reference == the compiled realisation —
x86 arms, `cargo test --lib -- simd_masking_ops::tests simd_int_ops::tests
simd::tests` (a FILTER — the lib suite is ~3,100 tests; 113 is the selected
set): v3 113/113, v4 (separate target dir) 113/113. On x86 the 256-table
sweep now runs on BOTH lane types (`U64x8` and, since the C2 finding, a
distinct `U32x16` sweep — the v3 arm carries two separate generated
ladders and v4 two different intrinsics, so one sweep proved nothing about
the other); **WASM: run for real under node** via
`scripts/wasm-parity.sh`, whose harness gained `check_ternlog_all_tables`
(256 tables × `U32x16` native v128 body × `U64x8` scalar body, two operand
triples each) — rc=0; **NEON: rungs 1 and 3 of the AArch64 ladder measured on this host** —
`cargo check --target aarch64-unknown-linux-gnu` of lib+tests and the
harness (all 256 monomorphisations) compile; the cross-compiled harness
assembly selects **424 NEON vector logical ops** (`and/orr/eor/bic/orn
v.16b` — LLVM fuses `orr(mvn)` into `orn`) against 41 scalar ops left in
harness scaffolding. The FIRST generated NEON body — a per-`u32`-lane loop
through `to_array()`/`from_array()` — SCALARIZED: 536 scalar vs 4 vector
ops. Same truth tables, same tests, rung 3 red. The body is now emitted
per 128-bit quad in the backend's own intrinsic vocabulary
(`vandq/vorrq/veorq/vbicq/vmvnq_u32` on `uint32x4_t`). Rung 2 (run under
qemu) is CI's `neon_simd` job — no cross linker / qemu on this host, stated
not assumed; rung 5 (Apple/AArch64 hardware) is a later performance gate,
never a blocker for authoring the backend. Both harness arms use the SAME check body — shared tests are
allowed, shared implementation is not.

**AArch64 acceptance ladder (operator, 2026-09-13)** — the LLVM/Clang
intrinsic corpus is the remote instruction catalogue for a backend the
author cannot run: (1) cross-target compile succeeds; (2) parity harness
compiles/runs under an emulator where sensible; (3) generated LLVM IR /
assembly contains the expected NEON operations and no unexpected
scalarisation; (4) truth-table / reference parity is exhaustive where
possible; (5) real hardware benchmarking is a LATER performance gate.
Three different proofs, kept sharp: LLVM says what lowering is available,
cross-compiled assembly says what LLVM actually selected, hardware says
whether the selection is fast.

**Two standing rules (operator, 2026-09-13), recorded where the next
backend author will look:**

- **97 % safe. `unsafe` only for byte-code asm (AMX-class inline asm).**
  Operator, on the intrinsic question: *"98 % of intrinsics are available in
  safe mode by rust 1.98.1 — if not, document where and why."* Measured on
  the pinned 1.98.1 with `tools/safe_intrinsic_probe` (re-run after every
  toolchain bump; the answer is a toolchain property):

  | arch / call shape | 1.98.1 |
  |---|---|
  | aarch64: plain fn → `vandq_u32` | **E0133** — caller must carry `#[target_feature(enable = "neon")]`; build-config `neon` "does not remove the requirement" |
  | aarch64: `#[target_feature(neon)]` fn → `vandq_u32` | OK (safe, no `unsafe`) |
  | aarch64: plain fn → that safe annotated fn | **E0133** — the requirement propagates up the chain |
  | x86_64: plain fn → `_mm_and_si128` (sse2, baseline) | **E0133** |
  | x86_64: plain fn → `_mm256_and_si256`, even with `-Ctarget-cpu=x86-64-v3` | **E0133** |
  | x86_64: plain fn → `_mm512_ternarylogic_epi64`, even with `-Ctarget-cpu=x86-64-v4` | **E0133** |
  | wasm32: plain fn → `v128_and`, with or without `+simd128` | **OK** |

  So the intrinsic *functions* are safe, but rustc only accepts a per-fn
  `#[target_feature]` as evidence — and in this repo that evidence is
  **illogical to state** (operator ruling): every `simd_{arch}.rs` is compiled
  for exactly one target CPU, selected by `cfg` at compile time, so the
  feature is already a property of the file. Annotating each fn would be a
  second, redundant declaration of the same fact, and it would propagate to
  every safe caller up to the pub boundary. rustc simply does not read the
  `cfg` as proof. Consequence: one expression-narrow `unsafe` at the
  intrinsic boundary per backend method, with a SAFETY line (the generated
  NEON body); the generated WASM body carries none; `simd_masking_ops.rs`
  and every consumer above it stay `forbid(unsafe_code)`. Follow-up, not
  this PR: the 20 pre-existing `unsafe` blocks in `simd_wasm.rs` are
  removable under this finding.
- **Conversions are bit-exact; rounding happens at most once.** F32 →
  BF16x16 rounds exactly once, through a fused `add_mul` — never a separate
  multiply then add, never a convert-then-convert. Mask primitives carry no
  floats, so this PR is unaffected; the rule binds the BF16 lanes and every
  future reduction that touches them.

**Loose ends:** `simd_masking_ops` still has only slice-level compositions
that consumers already needed; the ergonomic fused forms the mask-RISC
executor will want (`masked_count_where_eq`, chunked survivor-word skip
helpers) land with that consumer, backend-first. A `stride_bytes == 8` twin
of the contiguous `eq_u32_strided` fast path is still unbuilt (no caller).

## 2026-09-05 — D-GTM-0l MEASURED (prefix-tract coverage, R2IL 6502 ore)

The probe I flagged as decisive ran. `examples/prefix_tract_coverage_probe.rs`
against the Elite-rs R2IL harvest (427 long-range call edges, 2,647 packed addresses;
ore passed by path, never vendored — its provenance forbids redistribution).

- Prefix locality is REAL: k>=2 shared prefix is 15.69% of edges vs 1.52% under a
  degree-preserving null (50 shuffles). ~11x enrichment.
- The tract codebook does NOT compress: 7.62x at k=1 (4 KiB buckets, 16 of them on a
  64 KiB image — no resolution left), 1.66x at k=2, 1.08x at k=3, 1.00x at k=4.
- The non-local residual is DIFFUSE, not a hub set: 262 edges over 113 targets,
  entropy 6.36 bits vs 6.82 uniform. A k=1 tract plus explicit far edges is 318
  entries against 427 edges.

Verdict [G] on this ore: "white matter as an interpretation of packed location
prefixes" fails its own success condition — one tract per edge is an edge list.
Scope leg: these are PHYSICAL addresses from a 1986 linker, not semantic addresses
minted so the prefix carries meaning. The falsification is of the physical case only.
Next probe is the same instrument against an OGAR-minted classid space; the plan's
new §13 carries the full tables and the pass/fail condition for it.

# Current epoch (2026-05-26) — splat / palette / pillar / 3DGS

> **Read this first.** The "Polyglot Notebook" architecture below is a
> separate/older program, not the current epoch.

## 2026-09-05 (W0 MEASURED) — mask/trie vs GEMM: 0k passes, 0j falsifies the density framing

Probe `examples/hex_trie_vs_gemm_probe.rs` (committed, --release). N=4096, mask
512 B, dense relation 64 MB, correctness gate on survivor counts at every cell.

**D-GTM-0k ANSWERED, cleanly.** Mask hot path = **0 bytes/step** at every
density, every depth, both relation shapes — measured with a counting global
allocator, not asserted. GEMM = 73,728 B/step (packing buffer inside gemm_f32).
The invariant's own falsifier passes.

**D-GTM-0j FALSIFIES §11.1 pt 6.** "GEMM is attractive when information is
dense" — measured, there is NO density crossover: masks win 745x at 0.02%
relation density and 297x at 100%. Both costs are flat in density (GEMM O(N²)
FMAs; mask O(active·N/64) word ORs). Honest correction, a TYPE boundary not a
density one: **masks win whenever the relation is Boolean; a relation that
carries VALUES needs a value-aware algorithm** — which one (GEMM, CSR SpMV, other)
is the still-unrun weighted arm, not a conclusion of 0j. A bitmask is 32x denser
than f32 before any algorithm runs, so a 0/1 relation in f32 was never the right
representation.

**The headline numbers are explicitly NOT evidence** (§12.5): the dense-f32
baseline is mis-specified, and the missing arm is CSR SpMV (O(nnz) — at deg=1
that is ~4096 FMAs, same order as the mask arm's 11.7 µs, so it would plausibly
cross). The one internally fair comparison is PREFIX vs RANDOM inside the mask
arm: 21-79 ns flat vs 305-35,522 ns scaling with active bits — structure worth
~3 orders of magnitude, degrading exactly where there is nothing to exploit.

**The gate caught a bug in my own probe.** RANDOM failed immediately (912 vs
930): the GEMM arm computes `{i : srcs(i) ∩ active ≠ ∅}` while the mask arm was
unioning `srcs(i)` over active i — those agree only for a SYMMETRIC relation
(bucket membership is, random is not). The mask arm must union the TRANSPOSE.
A second flaw was caught by reading, not by any gate: mask timings at/below
timer resolution made every early "speedup" (25,940x…853,300x) a noise ratio;
both arms now run to a 50 ms floor and report ns/step.

**0h graded [S]:** no perf in this sandbox; residency inferred from timing
(PREFIX 70 ns at depth 1 → 21-27 ns at depths 8/32, no knee to 32) — consistent
with resident, not proof. **0l is now the decisive probe** — with the density
axis dead, the hypothesis stands or falls on prefix-routing coverage vs codebook
entropy on the R2IL/C64 ore. New probe implied by 12.4: the weighted arm.

## 2026-09-05 (v1.3) — the invariant strengthened: `substrate == mask geometry == projection surface`

Operator: "make the 96-bit object holographic" was metaphor while the cube wanted
voxel-by-voxel states. The Panela/photolithographic layer fixes it — **the cube is
never stored.** Holographic now means: *the information to reconstruct/address the
relevant 3-D relation is distributed through the 2-D 6×2×8 surface*, and the
volume appears only when a question requires it. Depth ← packed location; local
curvature ← hex adjacency; scale ← trie prefixes; permeability ← masks; dumb
physics ← VPTERNLOGQ (meaning lives in layout, never in the instruction —
`membrane-tiers.md` T1 from the other side). Hardware inversion: don't flatten
3-D onto silicon; make the higher-dimensional object a mask-address projection of
the 2-D surface. **Resolves the §11.9 diamond flag [S]→[H]:** bonds are implied
by address+masks, not walked, so coordination-4 vs the 16-ary trie is not a
conflict. The hologram's test already sits in the program: recover the relation
(D-GTM-0l, codebook entropy) without allocating it (D-GTM-0k, bytes/step → 0).

## 2026-09-05 (v1.2) — GEMM plan: grey/white matter over ONE packed register; D-GTM-5 corrected a third time

**Operator statement folded in as §11.** Hex field = digital grey/white matter over
one packed-address substrate, not two graphs. Grey = local hex state in the
existing 96-bit `6×2×8` register (same geometry is substrate AND mask; learning
changes permeability masks, never pointers). White = trie routing through packed
location (`ADDRESS & PREFIX_MASK == PREFIX`; a tract is `(prefix, mask, learned
transition)`, never a materialized path). TERNLOGQ is the membrane algebra.
**Invariant: `substrate == selection == routing`** — expanding a mask into IDs,
materializing a neighbour list, or converting the trie to an edge table on the hot
path is the loss condition. Hypothesis is NOT "ternlog replaces GEMM": GEMM wins
when dense; hex/trie may win when cognition is successive elimination.

**Reconciled with the measured hex record, not against it.** Q6/Q7/Q8 tested a
learned *association overlay* (recall/interference); §11 is a *compute + bytes*
claim — the bar r2il §7.2 already sharpened ("wins only as a COMPUTE topology").
E-Q8's degree-ablation lesson is now a MANDATORY control on every new probe. §9 R1
re-graded [S]→[H]: adjacency (grey, six neighbours) and carving (white, six rails)
are two readings of the same 12 bytes — `le-contract.md` §3 already says the
register "holds every sanctioned reading at once".

**The census bites both existing HHTL arms AND my own §9:** blasgraph
`heel_search → Vec<SearchHit>` (k=50 per tier) and splat3d `Vec<BlockDepthDecision>`
both materialize IDs; `splat3d/tile.rs`'s packed `(tile_id<<32 | depth)` key already
conforms. **D-GTM-5 corrected a THIRD time:** v1 `Vec<u32>` → v1.1 `ArrayVec<u32>`
→ v1.2 `pack_a_masked_f32` consumes mask words directly (tzcnt / vpcompress),
zero index materialization. Each revision removed one layer; the invariant is the
fixed point.

**K0..K7 [H]** = the SPO 2³ `TriadicProjection` masks (`cam-codebook-resonance-
projection.md`: 8 observation/query masks, "not decorative — the query grammar")
= the 8 rows of a ternlog truth table. **Six operator falsifiers** D-GTM-0g..0l
(mask/trie vs GEMM; VPTERNLOGQ residency vs depth; density sweep; crossover;
bytes-materialized/step → 0; prefix-routing codebook entropy) with one
pre-registered kill condition. **Panela + diamond (§11.9):** the toy's
positive/negative shape IS the invariant; diamond lattice (coord 4, tetrahedral)
as white-matter geometry is [S] — it conflicts with the 16-ary nibble trie unless
read as two bits of a level; flagged for one operator word.

## 2026-09-05 (later) — GEMM consolidation plan v1.1: Mississippi Queen amendment + Wave 0 static results

**Operator metaphor folded in (§9).** Mississippi Queen: the river board is laid a
few hex tiles ahead of the lead boat, speed changes ±1 and is committed before the
move, extra maneuvers cost from a fixed coal budget, and a tile laid for the leader
is free for every boat behind. Graded per the mechanism-vs-rhyme rule:

- **M1 [G] CORRECTS D-GTM-F4/D-GTM-5.** v1 said the compacted row-index list is
  "built once per mask generation" — laying the whole river before any boat moves.
  Wrong shape: `pack_a_f32` (`kernels_avx512.rs:552`) already walks a panel cursor,
  so mask→index expansion belongs ONE PANEL AHEAD of that cursor, in that loop.
  Signature changes `mask_to_row_indices(&[u64]) -> Vec<u32>` →
  `next_panel_indices(&[u64], cursor, mr) -> ArrayVec<u32, SGEMM_MR>` (stack, no
  hot-loop alloc — which also fixes a quiet `data-flow.md` §1 violation in v1).
- **M1b [G] — the amortization itself.** Many boats, one river: the cache key is
  `(mask generation, panel index)`, NOT the call. Per-call caching amortizes nothing.
- **M2 [H]** lookahead depth adapts ±1 and commits before the panel → D-GTM-0e
  becomes a LADDER (lookahead 1/2/4/8 × density 10/50/90%), not one crossover.
- **M3 [H]** coal = a bounded budget for mid-stream re-chains; replaces the
  T2→T1 prohibition (`membrane-tiers.md:105`) with a budget.
- **R1 [S] the hexagon is rhyme** pending one operator word: the game's six is
  ADJACENCY, the substrate's six (`6×(u8:u8)` facet rails, 6-byte HHTL path =
  CAM-PQ 6×256) is FIELD CARVING. Same cardinality, different mechanism. Unbuilt.

**Wave 0 static probes run (§10) — each corrected the inventory:**

- **0a:** both duplicate names DIVERGENT, only one a defect. `bf16_tile_gemm_16x16`
  = polyfill (`simd_ops.rs`, F32x16 decode) vs dispatcher (`hpc/`, AMX/VNNI) —
  legitimate, and `simd.rs:714` already renames the dispatcher `_amx`.
  `simd_avx2.rs:462 sgemm_blocked` is a **naive scalar triple loop** — neither AVX2
  nor blocked; file, name and body disagree three ways.
- **0b:** `blas_level3.rs` is NOT empty — 393 lines, zero `pub fn` because it is a
  **trait** (`BlasLevel3<A>`: gemm/gemm_into/syrk/symm/trmm/trsm, blanket impl,
  re-exported `simd.rs:656`) dispatching to `BlasFloat::backend_gemm`
  (`backend/mod.rs:75`, impl'd **f32/f64 only**). CLAUDE.md was right; my `pub fn`
  grep was blind. **Re-frames D-GTM-F3: TWO facades already exist** — the generic
  trait method and the four free functions — and `BlasFloat`'s `num_traits::Float`
  bound structurally excludes i8/bf16 from the generic one. W1's first question is
  which is canonical, not how to build one.
- **0f caller census:** `pruned_gemm_rows` **0 callers**, `mixed_precision_gemm`
  **0**, `blas_gemm` 0 external. §2.3 called `pruned_gemm_rows` "the ONLY existing
  mask→GEMM bridge" — it is dead code, so D-GTM-5 is a FIRST WRITER, not a
  migration. Only `bf16_tile_gemm_16x16` has real external consumers (5).

**Incidental find, reported not fixed (lance-graph call sites):** the 5 external
references reach `bf16_tile_gemm_16x16` by two paths that resolve to two different
bodies. `symbiont/src/domino.rs:27` imports it from `ndarray::simd` alongside
`amx_available` and its doc mentions tile ops — but that name is the POLYFILL; it
wants `bf16_tile_gemm_16x16_amx`. `thinking-engine/examples/amx_bf16_probe.rs:15`
imports from `ndarray::hpc::bf16_tile_gemm::*`, reaching past the facade — the exact
form the "all SIMD from `ndarray::simd`, never `hpc::*`" iron rule forbids. ndarray's
own facade is correct; both defects are consumer-side (and symbiont is deprecated).

**Not run:** 0c (f64/tail bench), 0d (MKL-ternlog tail hunch), 0e (the M2 ladder —
now known to measure a zero-caller kernel, fine for a probe, not production evidence).

## 2026-09-05 — AMX f32 GEMM was silently bf16; `matmul_f32` made exact; consolidation plan filed

**Finding (measured, PR #303):** `hpc::amx_matmul::matmul_f32` downcast both operands
to BF16 once and ran `TDPBF16PS` — ~1e-3 relative error under an f32 name, `Ok(())`
returned. Found via burn (burn#9): 50 linalg tests failed (25 qr / 13 lu / 7 svd /
3 det / 1 attention) vs 1826/1826 on the exact path. The one-rounding + f32-accumulate
discipline was correctly implemented and still insufficient: single rounding discards
16 of 24 significand bits. The existing test used `(i+j)*0.5` / `(i*3+j)*0.25` inputs —
all exactly BF16-representable — at 1% tolerance, so it could neither see nor fail on it.

**Decision:** `matmul_f32` delegates to `backend::native::gemm_f32` (exact, every host).
Both AMX-f32 variants (`matmul_f32_amx_split` 3-pass hi/lo split, `matmul_f32_bf16_fast`
1-pass) kept as NAMED opt-ins carrying the bench table. Why not the split: measured
`gemm_paths_bench` — AMX loses on BOTH axes at every size (1024³: F32x16 `sgemm_blocked`
27.3 ms / 1.4e-6; matrixmultiply 28.8 ms; AMX 3-pass 159 ms / 1.5e-6; AMX 1-pass
45.9 ms / 1.6e-4). AMX is a BF16/INT8 unit; `matmul_bf16_to_f32` / `matmul_i8_to_i32`
untouched.

**Plan filed:** `.claude/plans/gemm-ternlog-mask-consolidation-v1.md` (DRAFT v1) —
54 `gemm|matmul` entry points across 12 files, 4 unified; one facade per dtype
(D-GTM-F3), F32x16 `sgemm_blocked` as the exact default (D-GTM-F1), ternlog chaining
at T1 feeding a compacted-index GEMM prefilter (D-GTM-F4). Cached-mask reuse is
CONSUMED from lance-graph-java `mask-risc-lowering-v1` (v4.2), not re-planned. W0 is
six measurement probes; nothing in W1+ is built.

**Loose ends:** burn's `amx-f32` feature becomes dead once #303 merges — delete it
(burn#9 follow-up). `hpc/blas_level3.rs` shows zero `pub fn` in the inventory grep
(D-GTM-0b). `simd_ops.rs:587` duplicates `hpc/bf16_tile_gemm.rs:45` by name (D-GTM-0a).

## 2026-09-04 — W1.5 signature primitives: PR #293/#294/#295 landed, no board entry until now

Three merged PRs closing W1.5 signature-kernel work items went unrecorded on
this blackboard — corrected here.

**PR #293 — `hpc: signature_pde_sweep`** (merged), closes W1.5-#6
`TD-NDARRAY-SIMD-SIGNATURE-PDE-SWEEP`. Signature kernel `<S(X),S(Y)>` via the
Goursat PDE, anti-diagonal SIMD wavefront. **Correction it recorded:** the
consumer-contract doc sketched `f32`/`F32x16`; sigker is actually
`f64`/`Vec<f64>`. **Now wired:** lance-graph `crates/sigker/src/kernel.rs:35`
does `use ndarray::hpc::signature_pde::signature_pde_sweep;`.

**PR #294 — `hpc: randomized_signature_sweep`** (merged), closes W1.5-#7
`TD-NDARRAY-SIMD-RANDOMIZED-PROJECTION`. Cuchiero-Schmocker-Teichmann
randomized-signature recurrence on `F64x8`. New file
`src/hpc/randomized_signature.rs` + `examples/randomized_signature_bench.rs`.
Public API: `randomized_signature_sweep`, `randomized_signature_sweep_with`,
`randomized_signature_step`, `const INCREMENT_EPSILON = 1e-15`. Same
lane-type correction as #293 (doc sketched `F32x16`; real consumer is f64 →
`F64x8`); doc also wrongly sketched per-step re-derived Gaussians and a
single-register update — real shape is materialize-once buffers + runtime-k
`k×k` GEMV + axpy, `O(T·d·k²)`. Built only on already-parity-confirmed
`F64x8` methods (splat, from_slice, mul_add, reduce_sum, copy_to_slice) → zero
new arch-specific code, zero `unsafe`. [MEASURED] 2.00x @ k=32 up to 3.79x @
k=512 vs scalar; max rel err 1e-14; cross-backend contract is 1e-9 relative
tolerance, NOT bit-equality (reduce_sum order differs per backend). Second
commit `c129662` fixed a real bug CodeRabbit caught: the ragged-path guard
used `debug_assert_eq!`, which compiles out under `--release`; a wider later
path point would silently truncate and return a signature for the WRONG
path. Switched to `assert_eq!` + a `should_panic` test proving it fires in
release. **Loose end:** sigker's `RandomizedSignatureBuilder::encode` does
NOT yet delegate — still its own scalar loop
(lance-graph `crates/sigker/src/randomized.rs:95`). Wiring is in flight this
session.

**PR #295 — `hpc: docstring the randomized_signature tests, bench, and e2e
pipeline tests`** (merged, master `183c324`). Comments only, no behavioural
change. Motivation: CodeRabbit's docstring-coverage check on #294 reported
61.76% against an 80% threshold, scoped to functions touched by that diff (34
functions / 3 files) — gap was entirely test + bench code; all 3 public fns
and all 4 private compute helpers were already documented. Commit 1:
docstringed SplitMix64 methods, `wiggly_path`, `assert_matches_reference`, 10
of 11 test bodies, 8 of 9 bench fns in `src/hpc/randomized_signature.rs` +
`examples/randomized_signature_bench.rs`. Commit 2: docstringed the 7
`e2e_tests` pipeline tests in `src/hpc/mod.rs` (outside the check's scope —
#294's diff only added a `pub mod` line to that file — but the last
undocumented fns in the hpc surface). Result: 42/42 functions documented
across the three files. CI green: 13 non-skipped jobs incl.
tests/{stable,beta,1.97.1}, clippy/1.97.1, format/stable, wasm-simd,
neon-simd, tier4-avx512, nostd/thumbv6m. **Caveat worth recording:** the PR
was merged ~5s after leaving draft, so CodeRabbit never re-ran the coverage
check — the 100% figure is verified by a strict `///` scan, not by the bot's
own (looser) heuristic.

**Loose ends (all three PRs):**
- sigker randomized-signature wiring not yet landed (in flight, see #294).
- W1.5-#8 `TD-NDARRAY-SIMD-LYNDON-PACK` is the last unbuilt W1.5 primitive.
  Its gate (jc Pillar 11, Hambly-Lyons) IS activated — `jc/src/lib.rs:26`
  says "Pillar 11 activated 2026-05-07" — so #8 is unblocked, not deferred.
- The consumer-contract doc's W1.5 lane-type sketches have now been wrong
  twice (both #293 and #294). #8's `I16x16` sketch should be treated as
  unverified until checked against the real consumer.

## 2026-09-01 (latest) — Pillar-11 lattice lane: BIT-EXACT i128 lattice signature + Hambly–Lyons Thm 5/6 certificate

`src/hpc/pillar/lattice_signature.rs` (feature `pillar`). For unit-step
lattice walks every level-`k` signature coefficient is a rational with
denominator `k!`, so the lane stores `k!·S_k` as `i128` and the whole
computation is bit-exact — identity is `==`, no tolerance. Chen composition
with a unit step is a binomial convolution against a tensor supported on
`(a,…,a)` only, so each step costs `O(Σ_k d^k·k)`. Depth policy is INTEGER:
`theorem2_depth(L) = ⌈47917·L/10000⌉ ≥ ⌊2e·ln(1+√2)·L⌋` (the PUBLISHED
constant: Annals of Math 171 (2010) Theorem 5, `⌊2e·log(1+√2)·L⌋`; the
arXiv v2 preprint's Thm 2 states `e` — a version trap CodeRabbit caught on
lance-graph #1133 and the Annals PDF confirmed; the float never enters the
kernel), `theorem3_factor(d) = 2⌈log₃(d/2)⌉+3` by integer loop.
Measured (debug): 52/52 reduced `d=2` words of length ≤ 3 separated at the
theorem depth (`LATTICE_L_MAX = 3` — the doubled constant makes depth ⌊c·L⌋
grow to 19 at L=4, and `d^depth` coefficients per level exhaust memory); 64/64 tree-like words EXACTLY the identity at a fixed depth 12
(`LATTICE_TREELIKE_DEPTH`, since identity holds at every depth and the
theorem depth for length-6 words is 28); 64
reduced length-8 words share `S^(2) = 1` with the constant path (the
paper's §1.6 figure-of-8 class) and every one separates at level 3
(`3!·S_xxy = 6` for the canonical one); `d = 1` collapses the 64 length-6
words to exactly 7 tensors (net increment only — the `d ≥ 2` precondition
is now a pin, not prose). Parity pin against the existing f32 lane
`signature_d2_deg3` on every lattice word of length ≤ 6 (exact small
integers). Bit-exactness pin: FNV digest `0x7C9612A734212FC6` over all
words of length ≤ 3 at theorem depth. `prove_pillar_11_lattice()` reports
`psd_rate` = separated fraction (1.0), `n_paths` = 52, `n_hops` = 64
false merges, `lognorm_concentration` = deepest separation level (3).
**Disambiguation:** `signature.rs` stays the f32 depth-3 kernel-STABILITY
battery; this lane is the UNIQUENESS half, and it is the ndarray twin of
lance-graph `jc::hambly_lyons` W6 (PR #1133) with the f64 tolerance
replaced by integer equality. **SIMD:** scalar integer reference lane on
purpose; the W1.5 sigker vectorised lane (now unblocked) must reproduce
these `i128` tensors bit-for-bit. Loose ends: an `i128` lane in
`ndarray::simd` does not exist; the `d ≥ 3` arm of Theorem 3 is
implemented (depth formula) but not exercised by a test beyond the factor
pins; `crates/sigker-parity` should gain a W1b test comparing this lane
against `sigker::signature_truncated` on lattice words (exact ints vs f64).

## 2026-08-31 — W1a-#9 masking primitives SHIPPED on every dispatch arm (PR #285)

`U64x8`/`U32x16` gained `andnot` (set difference, `self & !other` — argument
order deliberately differs from the raw Intel intrinsic, same direction on
every backend) and `ternlog::<IMM>` (any 3-input boolean via the VPTERNLOG
truth-table immediate; single VPTERNLOGQ/D on avx512, const-folded minterm
composition elsewhere). Review round forced the completion that mattered:
the methods exist on ALL SIX arms (scalar, avx2, avx512, neon `U32x16`,
wasm `U32x16` via per-part `v128_andnot`, nightly via core::simd), the
named immediates live on the always-compiled facade as
`crate::simd::ternlog` (their first home in the scalar backend was compiled
out on x86 — three bots caught it independently), and every portable arm
carries the avx512-equivalent compile-time IMM domain guard. Doc examples
on all twelve method sites.

> **⊘ Correction (2026-08-31, codex P2 pair on the record PR — both
> accepted):** (a) the sentence that stood here claimed the avx512 doc
> examples "execute in this environment's doc-test run" — under the
> default v3 config the examples import the FACADE types, so what runs is
> default-facade coverage, not the avx512 backend; the claim is retired.
> The honest replacement is a MEASUREMENT: this host carries avx512f
> (cpuinfo), and all five w1a9 facade tests pass under
> `CARGO_BUILD_RUSTFLAGS='-Ctarget-cpu=x86-64-v4'` — that run IS the
> avx512 backend's runtime verification, hardware-executed, not inferred.
> (b) the scalar U64x8 ternlog was missing the IMM const guard the entry
> recorded as complete (U32x16 had it; U64x8 did not — `ternlog::<256>`
> compiled and silently truncated). Guard added with the same message as
> every other arm. Declined finding, reasons on the PR thread: extending the
pre-existing off-by-default nightly arm is REQUIRED (not extending it is
the E0599 hole), and the stable-only rule governs the default build graph,
which is untouched. Loose end, deliberate: whole-crate wasm compile-check
is blocked by the pre-existing getrandom wasm dependency gap — the
wasm-simd-parity sibling crate remains the verification home for that arm.
Consumer side: lance-graph's mask-algebra arc (D-MAR-1, #1099) is the
first caller; the codegen probe measured `vpternlogq $0x80` / `vandnps`
single-instruction lowering under v4.

## 2026-07-29 — blake3 dependency DROPPED: call sites swapped to the in-tree module

Operator: "go ahead" on the rung-3a swap, with the measured cost table in
hand. This closes the only rung of `the-simd-ladder.md` that carried a cargo
cycle (`blake3 → ndarray::simd`).

1. **15 call sites, 8 modules** (`seal`, `merkle_tree`, `plane`, `vsa`,
   `spo_bundle`, `crystal_encoder`, `compression_curves`, `deepnsm`) now
   reach `crate::hpc::blake3`. Implemented as one `use super::blake3;` per
   module rather than rewriting each `blake3::` path — the in-tree API is
   shape-compatible (`hash`, `Hasher::{new,new_keyed,new_derive_key,update,
   finalize,finalize_xof}`, `Hash::as_bytes → &[u8;32]`), so the diff is 10
   added lines, not 15 edited ones. `spo_bundle`'s use is inside
   `#[cfg(test)]`, so it takes `use crate::hpc::blake3;` there instead of
   leaning on the subtree's blanket `unused_imports` allow.
2. **Dependency gone.** `dep:blake3` off the `std` feature; the ~55-line
   Cargo.toml comment block replaced with a do-not-re-add note. `blake3`
   **and** its transitive `constant_time_eq` are both absent from
   `Cargo.lock`. nostd matrix untouched — every call site is under
   `pub mod hpc`, itself `#[cfg(feature = "std")]`.
3. **What this actually bought:** the second SIMD surface. Even at
   `default-features = false, features = ["pure"]` the crate shipped its own
   `rust_{sse2,sse41,avx2}.rs` intrinsics beside `ndarray::simd` — the exact
   thing the matryoshka pattern exists to prevent. The old Cargo.toml comment
   named this and said "Tracked, not done here."

**Cost, accepted with numbers in hand [MEASURED, not re-measurable]:**
1.25–1.39× across the input sizes this crate hashes (16 B 1.34–1.39×, 256 B
1.25–1.29×, 2 KB 1.30×); 4.7–4.9× at 64 KB, which no call site here touches.
The A/B bench needs both implementations present and is unbuildable from this
commit forward, by its own design note.

**Loose ends.**
- `AdaWorldAPI/BLAKE3` (v1.8.5) exists and is an **unmodified upstream
  mirror** — no ndarray wiring, all `ffi_*`/`rust_*` files intact. Master had
  been pinning `blake3 = { version = "1" }` from **crates.io** while that fork
  existed, i.e. the P0 fork rule was already broken. This change resolves it
  by deletion; wiring the fork instead would have been the other resolution
  and would NOT have closed the second-surface problem.
- Verified `src/hpc/blake3_test_vectors.json` is **byte-identical** (31,922 B)
  to that fork's `test_vectors.json`, so the correctness tests run against
  genuine upstream vectors.
- Rung 3b (`hash_many`) still absent; that is the whole 64 KB gap. Not worth
  building for ndarray's own call sites — nothing here hashes bulk.

## 2026-07-06 — F64 GEMM completed: FMA tier + register residency + native-engine swap

Operator: "complete the F64 gemm… and pr". Three moves, all on the entry
below's foundation:

1. **`gemm_f64_tiled_fma`** — fast fused tier via const-generic
   `gemm_f64_tiled_impl<const FMA: bool>` (monomorphized, no runtime
   branch). Per-element ascending-p order preserved; fused step
   `c = fma(α·a, b, c)`. Bit-identical to the reference tier on
   integer-valued operands (products+sums < 2^53 — asserted with
   `assert_eq!` on the full shape sweep); last-ulp-per-step differences
   on general floats (tolerance test scaled k·ε to SUMMAND magnitude —
   the initial result-scaled tolerance was wrong for cancellation-heavy
   elements and failed honestly). Cross-backend caveat documented (WASM
   without relaxed-simd has unfused vector lanes + fused scalar tail).
2. **Register-resident C row-block** (both tiers): C block loaded into
   `[F64x8; TILE/LANES]` accumulators + scalar tail array ONCE per
   (kk,ii,jj,i), whole kb-loop accumulates in registers, one store.
   f64→f64 store/reload never rounds ⇒ per-element op sequence
   unchanged ⇒ every bit-equality test green untouched. [MEASURED]
   ref 4.6→10.0 GF, fma 4.7→10.7 GF (2.2×).
3. **Engine swap:** `backend::native::gemm_f64` now routes to the
   crate-native tiled kernel — the f64 GEMM behind
   `BlasFloat::backend_gemm` / `hpc::blas_level3::blas_gemm` / batched
   linalg is entirely own Rust; matrixmultiply remains only in gemm_f32
   and upstream `Array::dot` (impl_linalg.rs, untouched at ~33 GF).
   **[REVISED post-verify] Engine = the UNFUSED reference tier**, not
   fma: the verify pass surfaced a cliff — the AVX2-polyfill/scalar
   `mul_add` lowers to a libm `fma()` call on baseline x86-64 builds
   (consumers do NOT inherit this repo's `.cargo` target-cpu pin; CI
   lands exactly there). The unfused tier has no libm dependence on any
   backend, costs only ~7% vs fused on pinned builds (10.0 vs 10.7 GF),
   and makes the backend engine bit-identical to the certification
   reference. `gemm_f64_tiled_fma` stays public for FMA-pinned
   consumers. New panic contract documented on `gemm_f64` (# Panics —
   checked preconditions vs the old wrapper's silent-UB on short
   slices; matches CBLAS xerbla behavior).

[MEASURED, 3-engine, this VM (v3 compile → AVX2 arm, PREFERRED_F64_LANES=4;
host runtime has avx512f but committed .cargo config is v3)]:
256³/512³/1024³ — ref 11.2/10.0/9.6 GF | fma 11.9/10.7/10.3 GF |
matrixmultiply 34.1/32.3/33.7 GF | max|fma−mm| ≤ 1.4e-13.
**Own-engine gap: ~3.1×** (was 6.6× pre-restructure). Trade accepted per
operator priority (own reverse-engineered Rust in the path, auditable
numerics); blast radius = hpc BLAS surface only. 2185/2185 lib tests
green WITH the swap.

[LOOSE END → next rung] Closing the 3× needs a real microkernel: B-panel
register reuse (i-tiling IR=2..4 × narrower j-block), then A/B packing —
the matrixmultiply Goto recipe, own-Rust edition. Also: `gemm_f32_tiled`
still dead in native.rs `mod scalar` (f32 sibling completion);
avx512f compile arm untested on CI (v3 config) — the F64x8=__m512d arm
runs only on local v4 builds.

**[VERIFY OUTCOME]** 3-angle adversarial pass on the completion diff:
numerics PASS / swap-trace PASS / docs FAIL→fixed. Substantive P1 acted
on: baseline-x86 libm-fma cliff → engine revised to the unfused
reference tier (see #3 REVISED above). Doc P1s fixed: two stale
"gemm_f64 delegates to matrixmultiply" claims (simd.rs comment +
gemm_f64_tiled rustdoc) contradicted the swap in the same diff. P2s
fixed: fma determinism scoped to per-(build,runtime) (wasm relaxed-simd
fusion is implementation-defined); AVX2 vfmadd naming corrected (per-
lane f64::mul_add polyfill, fused semantics); integer-corpus bound
comment corrected (k_max=128, ≈2.1e4). All gates re-run green after
fixes: clippy -D warnings, 2185/2185 lib tests, 4 gemm doctests.

## 2026-07-06 (later) — `ndarray::simd::gemm_f64_tiled` surfaced (operator directive)

The crate-native tiled f64 GEMM graduated from dead code
(`backend/native.rs` private `mod scalar`, zero callers) to the canonical
simd surface: `src/simd_ops.rs::gemm_f64_tiled`, re-exported
**unconditionally** in `src/simd.rs` (alloc-free; `pub mod simd` itself is
std-gated in lib.rs — see reviewer note below if that changed).

- **Bit-exactness contract (documented on the fn):** every C[i,j] gets
  `c = c + (α·A[i,p])·B[p,j]` ascending-p, mul and add UNFUSED — the
  `*`/`+` operators on F64x8 lower to plain mul/add intrinsics on ALL
  five backends (AVX-512 `_mm512_mul/add_pd`, AVX2 per-half, NEON
  `vmulq/vaddq_f64`, WASM `f64x2_mul/add`, scalar) and Rust never
  FP-contracts explicit intrinsics → bit-identical across backends; at
  α=1 β=0 bit-identical to the naive triple-loop reference.
- Innermost j-loop vectorized on dispatched `F64x8` (one source, every
  backend, per the simd_ops polyfill model); TILE=64 blocking preserved
  verbatim from the original.
- [MEASURED] vs naive scalar triple loop, single thread, this EMR VM:
  128³ 2.23×, 256³ 2.54×, 512³ 6.74× (4.6 GFLOP/s), **bit-equal: true**
  at every size (W1a bench criterion; well above the 0.5× reject line).
- W1a compliance: parity tests = 7 new tests in
  `simd_ops::gemm_f64_tiled_tests` (fixed-seed splitmix64 corpus, 13
  shape sweep incl. multi-tile 70³, strided lda/ldb/ldc with
  sentinel-padding assert, α/β semantics, β=0-over-NaN, k=0, m/n=0,
  denormals/−0.0) — all bit-equality (`to_bits`), not tolerance. Zero
  `unsafe`. No new feature detection. Consumer sites named: the
  `direct_matmul` f64 ground-truth in `examples/subpel_tap_tile.rs` +
  `examples/gridlake_field_tile.rs`, both REWIRED to it (bit-identical
  swap — subpel prints identical numbers pre/post).
- Free-fn shape note: matches the existing simd-surface GEMM family
  (`bf16_tile_gemm_16x16`, `matmul_i8_to_i32`) — operator-directed, not
  a speculative W1a-queue addition.
- Dead code removed: `native.rs` `gemm_f64_tiled` deleted (pointer
  comment left); `gemm_f32_tiled` stays dead in `mod scalar` pending the
  same treatment (UNUSED_INVENTORY thread).
- Gates: clippy `-D warnings` clean (lib + both examples), fmt clean,
  **2182/2182 lib tests**, doctest green, `--no-default-features` build
  green.

[NOTE] `--tests` clippy surfaces 3 PRE-EXISTING test-code lints
(property_mask.rs:426 unusual_byte_groupings, bitwise.rs:637 identity_op,
palette_codec.rs:806 needless_range_loop) — not touched here; the house
gate (`cargo clippy -- -D warnings`, no --tests) is clean.

[OBSERVED, then MEASURED] `amx_available()` flipped true→false between
runs two hours apart (subpel ran AMX TDPBF16PS earlier, F32x16 polyfill
later; identical BF16-class errors either way — tier ladder correct).
**Diagnosis via `examples/amx_probe` per AMX_GOTCHAS discipline** (initial
"enablement drift / Gotcha 14 adjacent" guess was WRONG): CPUID leaf-7
TILE/INT8/BF16 bits all false, `cpu_model() = OtherX86`, `has_amx() =
false` — the **silicon identity itself changed** (morning: EMR 0xCF with
AMX). The session container was rescheduled onto non-AMX/CPUID-masked
silicon. NOT Gotcha 4 (that signature is has_amx()==true with
available==false) and NOT Gotcha 14 (corruption while available==true).
Gotcha 9's always-print-the-tier discipline is what surfaced the flip.
Consequence for remote sessions: the host under an ephemeral container
can change mid-session — re-run `amx_probe`/`amx_report()` before any
AMX-tier claim, never carry `amx_available()` results across runs.

[LOOSE END] subpel_tap_tile findings 1-3 from the same-day review still
queued (Gotcha-14 assert guard, PackedBf16B throughput leg, positive-
operand comment fix). Adversarial 3-angle verify workflow on this diff
was in flight at commit time; findings (if any) land as follow-up.

**[VERIFY OUTCOME, same day]** 3-angle adversarial review (IEEE/bit-
exactness, W1a compliance, regression-trace): **PASS / PASS / PASS**.
One convergent P1 fixed in the follow-up commit: the simd.rs re-export
comment claimed no_std availability, but `pub mod simd`/`simd_ops` are
std-gated in lib.rs — the no_std build passes because the code is
compiled OUT (comment corrected; un-gating simd_ops for a genuinely
no_std kernel is possible future work, not this diff). P2s folded in:
cross-backend bit-identity scoped to non-NaN inputs (NaN payloads are
backend-defined, WASM may canonicalize); `alpha == 0.0` non-short-
circuit documented (0·Inf=NaN propagates, −0.0 can flip, unlike BLAS
quick-return); Panics doc states which checks are skipped (m/n==0, k==0);
length-extent asserts now overflow-checked (`checked_mul`); parity corpus
widened to 70+ invocations (full 13-shape sweep × 4 α/β combos) for the
W1a "50+" letter; free-fn-shape precedent sentence added to the doc
(GEMM family: bf16_tile_gemm_16x16, matmul_i8_to_i32). Deferred as
noise: x87-only i586 excess-precision footnote (tier-2, pre-SSE2).

## 2026-07-06 — Review pass: health check green + 10 findings on subpel_tap_tile (#235)

Review-only session (no code changes). **Health check:** `cargo fmt --check`
clean, `cargo clippy -p ndarray --lib -- -D warnings` clean, clippy on the new
example clean, **2175/2175 lib tests pass** (30 ignored). The stale top-of-
CLAUDE.md "build fails (exit 101)" note again does NOT reproduce. The example
`subpel_tap_tile` runs green end-to-end on this EMR host (tier = AMX TDPBF16PS,
rel err 0.157% / 0.215%, asserts pass).

**Findings on `examples/subpel_tap_tile.rs` (PR #235), most severe first:**
1. Lines 208-209 hard-assert rel err < 0.05 on AMX-dispatched results with no
   contention guard — flakes on oversubscribed VMs per Gotcha 14 (precedent:
   `#[ignore]` gating in bf16_tile_gemm.rs:572).
2. Throughput leg (3) times per-call allocs + f32→bf16 of BOTH operands + the
   kernel's per-call VNNI pack of the CONSTANT H — printed 1.00 M/s measures
   wrapper overhead, not the tile op; use `PackedBf16B` +
   `bf16_tile_gemm_16x16_packed` (the API built for exactly this).
3. Line 167 comment "(fits u8 and i8; positive operand)" is false (x reaches
   ≈ −19.6 for r ≥ 11) — porting hazard toward the u8×i8 int8 path.
4. Reuse: `mix()` is the 5th example-local splitmix64 copy (public bit-identical
   `hpc::cam_index::SplitMix64` exists); `direct_matmul` duplicates
   `backend::native::gemm_f64` — **[MEASURED this session] bit-exact, 0/256
   lanes differ** vs the naive loop on the probe's exact operands (operator
   correction: earlier "independence" refutation was wrong — the BF16 tile
   kernel shares zero code with gemm_f64).
5. Cleanups: Vec<f32> C + copy (kernel takes &mut [f32] — stack array works),
   to_bf16 double-alloc, b_pad identical-index loop = prefix copy, direct_hv
   duplicated FIR pass, padded-16→32 scaffold now copy-pasted across 2 probes
   (suggest one public padded helper on ndarray::simd before probe #3).

**Refuted during verify:** .gitattributes deletion is the deliberate,
documented revert PR #236 (union merge mangles [[example]] blocks — no residue
found); clippy needless_range_loop claim (empirically clean under -D warnings);
f32 checksum absorption (print-only anti-DCE); transpose_matrix reuse (net
loss — Vec round-trips vs 8-line stack helper).

[LOOSE END] Findings 1-3 are worth a small follow-up PR (contention guard or
warning, packed-B throughput leg, comment fix); none applied here (review-only).

**[ADDENDUM, same day — operator challenge "our gemm, not the stoneage
external":** the first bit-exactness probe compared naive-loop vs
`backend::native::gemm_f64`, which delegates to the EXTERNAL
`matrixmultiply::dgemm` (native.rs:249; registry dep, Cargo.toml:154). Re-ran
against the crate's OWN scalar `gemm_f64_tiled` (native.rs:473, verbatim):
**bit-exact too — 0/256 lanes differ** on the probe's operands AND on random
f64 at K=64. All three (naive / own tiled / matrixmultiply) agree bit-for-bit
on these shapes. **Structural finding the challenge surfaced:** the crate's
entire PUBLIC f64 GEMM surface (`gemm_f64`, `BlasLevel3::blas_gemm` via
`backend_gemm`) is external-backed, while the own-Rust `gemm_f64_tiled` sits
dead in the private `mod scalar` with zero callers. If the policy is
own-reverse-engineered-Rust-only, the right fix for finding #4 is to surface
`gemm_f64_tiled` (or route the scalar tier of `backend_gemm` through it) and
point probes at THAT — files under the UNUSED_INVENTORY dead-code thread.]**

## 2026-07-02 (later) — bf16 tile GEMM: VDPBF16PS middle tier + PackedBf16B (loose end closed)

Closed the [LOOSE END] from the 1BRC entry below. `hpc/bf16_tile_gemm.rs`
is now a three-tier ladder — **AMX TDPBF16PS → AVX-512 VDPBF16PS →
decode+FMA polyfill** — with the polyfill kernel (`simd_ops.rs`) untouched:

- **VDPBF16PS tier** (`avx512bf16_path`, private): bf16 pairs multiplied
  natively per zmm (no bf16→f32 decode), f32 lane accumulators, SAME VNNI
  operand layout as the AMX tile → one packed buffer serves both tile
  tiers. `_mm512_dpbf16_ps` verified stable on Rust 1.94. Runtime
  `is_x86_feature_detected!("avx512bf16")` (EMR box has it).
- **`PackedBf16B`** + **`bf16_tile_gemm_16x16_packed`**: VNNI pack (and
  its per-call allocation) hoisted out of hot loops; `vnni_index(row,col)
  = (row/2)·32 + 2·col + (row&1)` supports staging B DIRECTLY in VNNI
  layout (zero pack cost — the right shape for one-hot/sparse staging).
- **`bf16_tile_gemm_tier()`**: names the tier that will run (Gotcha 9
  reporting). Re-exports via `ndarray::simd::*` (W1a surface).
- **Exactness boundary preserved (operator condition):** bit-exact across
  ALL tiers for bf16-exact integer operands with accumulation < 2^24 —
  asserted with `assert_eq!` in the new parity tests (vnni_index vs
  vnni_pack_bf16; packed==unpacked==i64 reference; VDPBF16PS exact +
  tolerance-parity vs polyfill on floats; accumulate semantics). Gotcha-14
  contention parity test included as `#[ignore]` (fails on oversubscribed
  VMs BY DESIGN; run `--ignored` on dedicated silicon).

[MEASURED] onebrc probe GEMM leg with direct-VNNI staging: **3.6 → 21.3
Mrows/s (5.9×), 23.7 → 141.9 GMAC/s** (single thread — near the 169.7
GMAC/s int8 AMX anchor in AMX_GOTCHAS). 413/413 stations still EXACT;
8/8 lib tests + 2 doctests green; clippy/fmt clean.

[NOTE] Dispatch-behavior change signed off by operator: the row-major
entry `bf16_tile_gemm_16x16` now routes avx512bf16-without-AMX hosts
through VDPBF16PS instead of decode+FMA (bit-exact within the integer
boundary; BF16-precision-class accumulation-order differences on general
floats, same as any tier change).

[ADDED, same day] **LE byte contract on `PackedBf16B`** (operator "Go" —
first brick of the SoA-Morton batch-writer / write-hiding design):
`as_le_bytes()` (zero-cost reinterpret; LE by construction — the module
is x86_64-only) + `from_le_bytes()` (endian-correct anywhere, plain copy
on LE). This is the persistence/mailbox face per lance-graph's
SoaEnvelope discipline (envelope bytes LE from creation to tombstone).
Test `le_byte_view_roundtrips_and_is_truly_le` asserts byte 2i = low
byte of lane i AND that a GEMM over the roundtripped buffer stays
bit-exact. 9/9 lib tests green. Next bricks (lance-graph side): batch
writer flushing tile buffers as envelope tenants; write-hiding = stage
morsel N+1's VNNI writes while morsel N's tiles compute.

## 2026-07-02 — 1BRC-on-substrate probe (`examples/onebrc_cascade_probe.rs`)

1BRC workload (min/mean/max per station) restated on the substrate, as a
sibling of `morton_cascade_probe`. Branch `claude/1brc-lance-graph-xfx5tu`.
Three paths certified bit-for-bit against a scalar integer reference
(413 stations, integer tenths → exact in f32/f64 by construction):

- **Morton scatter**: stations minted as cells on a 64×64 Morton grid
  (4×4 tile = one F32x16), morsel-batched (64K rows) scatter into
  L1-resident SoA accumulators, (min,max,Σ,n) monoid fold.
- **AMX BF16 tile-GEMM group-by**: (Σ,n) as `C += A[16×K]·B[K×16]` via
  the NEW `ndarray::simd::bf16_tile_gemm_16x16_amx` re-export (W1a: the
  AMX-dispatching hpc wrapper surfaced through the canonical polyfill,
  same pattern as `matmul_i8_to_i32`; the `_amx` suffix disambiguates
  from the pure-FMA `simd::bf16_tile_gemm_16x16`) — B = per-row one-hot
  station indicator (26 column-blocks of 16), A rows = {1, hi(t), lo(t),
  bf16-RNE(t)} with the exactness split `hi=(t/256)·256, lo=t−hi` (both
  bf16-exact; f32 tile accumulation exact for K=4096). Clear-by-undo
  keeps B staging O(rows). AMX **actually ran** (amx_available()==true
  printed per Gotcha 9 discipline; EMR-class Xeon, kernel 6.18.5).
- **Aggregate pyramid** over the tile grid: hierarchical (min,mean,max)
  per tile/region/root in the same pass + band-prune queries
  (Belichtungsmesser on the MIN channel).

[MEASURED] 10M rows, 4-core Xeon EMR VM, single thread:
reference 453 Mrows/s | morton scatter 443 Mrows/s (**substrate tax ≈ 2%**)
| tile-GEMM 3.6 Mrows/s = 23.7 GMAC/s (dense one-hot indicator = the
honest price of group-by-as-matmul; per-call `vnni_pack_bf16` alloc in
`bf16_tile_gemm_16x16` is a visible overhead) | pyramid fold 0.02 ms |
band query prune 90.2%. All 413 stations EXACT on both paths; PASS.
Also EXACT at 100M rows (idle). **"Is BF16 precise enough?" — measured:**
the naive bf16-RNE row through the same tile gives max per-station
|Δmean| = 0.0123 tenths (0.0012 °C, N≈24k/station — quantization bias
averages out); single readings off by ≤ 2 tenths (half-ulp of bf16 at
|t|∈[512,1024)). Verdict: bf16-direct fine for means, hi/lo split (free —
spare A rows) required for min/max + exactness certification.

[FINDING → **Gotcha 14**, `.claude/AMX_GOTCHAS.md`] On this oversubscribed
VM, **AMX tile state silently corrupts under host CPU contention**: idle
= 413/413 exact at 100M rows; with 4 busy-loop competitors = 89-152/413
(whole rows lost, no fault); guest-side core pinning does NOT mitigate
(124/413); AVX-512 scatter path in the same run stays exact → isolated
to TMM state; suspected host-vCPU-switch XTILEDATA loss. Consequences
written into the gotcha: never certify AMX numerics on shared VMs; parity
tests must also run under deliberate load (Gotcha 9 extension); short
tile residency = harm reduction only.

[CROSS-REPO] Algebraic certification (partition/regroup invariance of the
monoid fold, bf16 hi/lo decomposition exactness) lands as a diagnostic
probe in `lance-graph/crates/jc` (`onebrc_agg`) — kernels here, proof
there, per the architecture rule (ndarray = hardware, jc = proof).

[LOOSE END] AMX has no min/max tile op → min/max stay on the scatter
path by construction. `bf16_tile_gemm_16x16` allocates + VNNI-packs B on
every call — a pre-packed-B variant would lift the GEMM leg
substantially; file under W1-adjacent if the group-by-as-GEMM shape
recurs. Text-ingest leg (SWAR/SIMD parse of the 13 GB file) deliberately
NOT probed here — separate probe if pursued (would exercise
`byte_scan.rs`).

## 2026-06-28 — WASM SIMD128 backend filled in (`src/simd_wasm.rs`)

Replaced the commented-out scaffolding in `src/simd_wasm.rs` with a real
`core::arch::wasm32` SIMD128 backend, mirroring `simd_neon::aarch64_simd`'s
proven split (native v128 for the float/byte hot path, scalar fallback for
the long tail). Branch `claude/ndarray-wasm-scalar-zr9n46`.

**`src/simd_wasm.rs::wasm32_simd`** (gated `#[cfg(all(target_arch="wasm32",
target_feature="simd128"))]`):
- `F32x16` / `F64x8` as `[v128;4]` + `F32Mask16` / `F64Mask8` — full API
  parity with the scalar macro (splat/from_slice/from_array/to_array/
  copy_to_slice/reduce_{sum,min,max}/abs/sqrt/round/floor/mul_add/
  simd_{min,max,clamp,lt,le,gt,ge,eq,ne}/to_bits/from_bits/cast_i32 +
  Add/Sub/Mul/Div/*Assign/Neg/Debug/PartialEq/Default + Mask::select).
- `I8x16` (one `v128`) = UNION of the scalar + NEON method sets
  (add/sub/min/max/cmp_gt + from_i4_packed_u64/lane_i8/saturating_abs)
  so consumers are portable across every backend.
- Free hot-kernels (v128 counterparts to the NEON kernels):
  `dot_f32x4_wasm`, `popcount_u8x16_wasm`, `hamming_u8x16_wasm`,
  `hamming_u8x64_wasm` (Fingerprint<256> distance via `i8x16_popcnt`),
  `base17_l1_wasm`, `codebook_gather_f32x4_wasm`, `bf16_to_f32_batch_wasm`.
- `mul_add`: `f32x4_relaxed_madd` under `+relaxed-simd`, else mul+add
  (base simd128 has no FMA). `round()` = `f32x4_nearest` (ties-even, =NEON).
  NaN in simd_min/max follows IEEE (NaN-propagating, =NEON); the existing
  `simd_exp_f32` NaN save/restore already absorbs this. All documented.

**Dispatch (`src/simd.rs`):** new `target_arch="wasm32" + target_feature=
"simd128"` arm re-exports the 8 native names from `wasm32_simd` and the
remainder from `scalar`; the "Other non-x86" arm now excludes that case
(wasm-without-simd128 + riscv etc. stay full-scalar). Added wasm32
`PREFERRED_*_LANES` arms (F32=4/F64=2/U64=2/I16=8, 128-bit widths) and a
`.cargo/config-wasm.toml` (`-Ctarget-feature=+simd128`).

**Unblocked the wasm build (pre-existing x86 leaks, not SIMD-scaffolding):**
the crate did NOT compile for wasm at all — `src/simd.rs` re-exported the
x86-only `amx_matmul` / `simd_amx` modules unconditionally, and
`backend::gemm_bf16` called `amx_matmul::matmul_bf16_to_f32` directly.
Gated both re-exports to `#[cfg(target_arch="x86_64")]`; split `gemm_bf16`
into the IDENTICAL x86 AMX path + a non-x86 branch routing through the
portable `hpc::quantized::bf16_gemm_f32(.., 1.0, 0.0)` (the same scalar
reference the AMX dispatcher itself falls back to → bit-equivalent). x86
behavior is untouched by construction (the original block now lives under
`cfg(target_arch="x86_64")`).

[VERIFICATION] (1) `cargo build -p ndarray --lib` for wasm32 **+simd128**
(native) AND **without** simd128 (scalar) AND **--no-default-features**
(no_std) AND x86_64 default — all green. (2) A standalone faithful copy of
`wasm32_simd` built to wasm32+simd128 and run under **node**: 51 numeric
checks (incl. exact mask bit-patterns, saturating_abs(i8::MIN)=127,
Hamming=512, Base17 vs scalar incl. a pathological |a-b|=60000 overflow
case, bf16 shift) all PASS. (3) x86 regression: 217 SIMD tests + 85
backend/bf16 tests pass; `clippy -p ndarray --lib -- -D warnings` clean;
`fmt --check` clean. Harness: `/tmp/.../scratchpad/wasmverify`.

[ADVERSARIAL REVIEW] Ran a 3-angle Opus review (cfg-gating / intrinsic-
semantics / x86-regression). x86-regression = PASS (x86 path byte-identical;
non-x86 bf16 fallback bit-equivalent). Two findings resolved: (P0 cfg-gating
"no_std arm break") = **false positive** — `pub mod simd` is itself
`#[cfg(feature="std")]` (lib.rs:239), so the native wasm arm is transitively
std-gated; `--no-default-features` wasm build is clean (empirically
confirmed). (P1 base17 i16 wrap) = **real, fixed** — `base17_l1_wasm` now
sign-extends i16→i32 via `i32x4_extend_{low,high}_i16x8` BEFORE the subtract,
so `|a-b|` is computed in i32 and matches the scalar reference for the full
i16 range (the prior i16-domain abs-diff, like NEON's `vabdq_s16`, wrapped at
|a-b|>i16::MAX). Doc nits (mul_add ULP wording, reduce_sum order, Tier-enum
comment) also tightened.

[NOTE] The stale top-of-CLAUDE.md "Build currently fails (exit 101)" no
longer reproduces — x86 lib builds clean this turn.

[LOOSE END] Full-crate (workspace) wasm build still blocked by `getrandom
0.3` (via `ndarray-rand`/`numeric-tests`, members that depend ON ndarray)
needing the `wasm_js` backend — orthogonal to this work; `-p ndarray --lib`
is the correct wasm surface and it is green. `bf16_to_f32_batch_wasm` is
provided + tested but NOT wired into the `bf16_to_f32_batch` dispatch (left
scalar to keep the BF16 path untouched); wire it if a wasm BF16 hot path
appears. Native U8x64/I32x16/U64x8 stay scalar on wasm (same as NEON keeps
them scalar) — the free Hamming/Base17 kernels cover those hot paths.

## 2026-06-17 — DECISION: HHTL fork ladder coded in `hpc::entropy_ladder` (CONJECTURE)

Reified the operator's standing idea — *if the orthogonal (helix/CAM-PQ)
leaf residue is strong enough, free energy forks into another domain
(HHTL shift = new exploration)* — as pure functions beside the existing
entropy/quadrant code. Unifies four vocabularies as one 2-axis structure:
`entropy_ladder::Quadrant(entropy,energy)` ≡ `lance-graph-contract::mul::
FlowState(challenge,skill)` (Csikszentmihalyi) ≡ Friston model-vs-surprise
≡ Staunen↔Wisdom.

- `residue_surprise(mag, noise_floor, sigma_k) → [0,1]` — orthogonal residue
  magnitude (prediction error the in-domain centroid codebook fails to
  explain) → challenge axis. Below floor = quantization (≈0); linear ramp
  over `sigma_k·noise_floor`. Threshold provenance per `I-NOISE-FLOOR-JIRAK`
  (Berry-Esseen wrong under CAM-PQ weak dependence); ramp is an honest proxy
  pending Jirak calibration, **not** a claimed bound.
- `ForkAction {Commit, DescendDeeper, ForkBasin, ForkDomain}` + `fork_decision`
  — bands challenge−skill on the shipped `mul::flow_state_from` boundaries
  (Anxiety δ>0.2, Boredom δ<-0.2; the matched middle |δ|≤0.2, which
  flow_state_from splits into Flow/Transition, collapses to one in-domain
  branch here); HHTL depth decides descend-vs-
  fork. `ForkDomain` (mint a new classid = the Friston model-switch) requires
  BOTH leaf depth AND challenge≫skill — the "strong enough AT THE LEAF" invariant.

Layering kept honest: the `FlowState` *assessment* stays in lance-graph
(thinking); the fork *math* lives here in ndarray (substrate, where residue +
energy physically are) — per the Architecture Rule. Pure fns + one enum, no
struct/layer, composes with `Quadrant`. 5 lib + 2 doctests, clippy clean.
Branch `claude/jirak-math-theorems-harvest-rfii13`.

**Loose ends (CONJECTURE → gated):** (a) feed the *real* `edge_codec::
CoarseResidue` magnitude from the live codec into `fork_decision` (currently
caller-supplied); (b) `ForkDomain` vs `ForkBasin` should be arbitrated by
residue *orthogonality* (⊥ all in-domain centroids = genuinely new), not the
depth+delta proxy; (c) Jirak-derived σ threshold to replace the `sigma_k`
proxy. This driver-side wire merges with lance-graph `materialize`'s
`ThoughtCtx::from_live` step (same call-site).


## 2026-06-10 — DECISION: GUID prefix→shape routing crystallized (docs-only)

The operator-pinned canonical GUID (`OGAR/CLAUDE.md`: hex dash-groups =
`classid(8)-HEEL(4)-HIP(4)-TWIG(4)-[basin·leaf+id]`; 3×4 tiers, `>> 2`)
now has its ndarray-side contract at
`.claude/knowledge/guid-prefix-shape-routing.md`: ndarray = MECHANISM
(layout-only `PrefixShapeTable`, opaque `ShapeId(u16)`, longest-prefix,
L1/L2-resident, no distance API — no-umbrella honored), consumer =
POLICY (lance-graph registers the table). GridLake continuation: key
selects grid family + pyramid level; value stays one byte-store
(column-substrate identity). φ-quorum anti-eigenvalue-theater contract
pinned with the PP-13 casebook as failure catalog; probes named
(ROUTE-1, QUORUM-1, PHI-1, PYR-1, CODEBOOK-44; HILBERT-L4 = existing
P0-4 blocker for any L4 cascade claim). CONJECTURE until coded — no
.rs touched in this commit.

## Evidence model (binding — from PR #200)
- **L0** = source · passing tests · ratified standards (ground truth).
- **L1** = `.claude/PR-X12-docs-audit.md` (#200) + `.claude/knowledge/plans-alignment-triage.md` — claims-about-source; **spot-check, never inherit**.
- **L2** = `.claude/plans/*` + `pr-x12-*` perspective docs = **inspiration, NOT evidence**.
- **Whole-file reads only** — no `grep`/`sed`/`head`/`tail` (`ls` to locate).
- Build/bench locally at `target-cpu=x86-64-v4`; committed `.cargo/config.toml` stays **v3** (GitHub/CI).

## Settled architecture (grounded this epoch, whole-read)
- **Cognitive similarity/cosine = Palette256 + Fisher-z**, integer: `hpc::cam_pq`
  squared-L2 ADC (u8 codebook indices) gated by θ = `distance::similarity_z` (atanh).
  Validated 10k×10k @ θ≈cos-0.90. **No float MAC in the distance kernel.**
- The cognitive **"splat"** = `lance-graph-contract::splat::CamPlaneSplat` (q8) →
  `AwarenessPlane16K` (16 384-bit OR deposition). **Sibling of, not the same as,** the
  graphics `splat3d` EWA renderer (per `splat3d/mod.rs`).
- EWA float-Σ sandwich (`splat3d::spd3`, Pillar 6/7) = uncertainty propagation +
  certification, **not** similarity. Pillar suite (6–17) certifies the substrate;
  **Pflug-10 certifies the CAM-PQ palette**.
- Typed distance (`cognitive-distance-typing.md`): one named fn per metric, newtype
  outputs, **no `fn distance<T>` umbrella**, conversions explicit. `palette→fisher→
  cosine→hamming` roundtrip is the named anti-pattern.

## Outstanding (per triage + #200)
- **#4** pr-x12 doc-fixes + evidence-policy + archive fabrication-heavy plans (Geo/Gov).
- **#5** ASG-leaf canon spec (Gov) — prerequisite for #7.
- **#7** ASG-leaf impl (Kernel) — must **extend `CamPlaneSplat`**, not reinvent; trails #5.
- `cam-pq-production-wiring` (UNOWNED, lance-graph) — route `cam_pq` through `CamCodecContract`.
- `UNUSED_INVENTORY_1.95` A1–A9 dead-code (phantom `SimdTier::{Sse2,WasmSimd128}`, stale 1.64 imports).

## Consolidation-sprint debt (PR-X program; ground-truthed `ls src/hpc/` 2026-05-27)
> Shipped-state vs `pr-master-consolidation.md`. Landed: ✅ **PR-X10** `linalg/`,
> ✅ **PR-X11** `pillar/`, ✅ **PR-X13** `ogit_bridge/`, ✅ **PR-X3** `blocked_grid/`.
- **PR-X12 codec ⚠️ v1 NEAR-COMPLETE** — `ctu/mode/predict` + now **`rdo` (A6, λ-RDO,
  integer fixed-point λ_q8 — no float) + `ans` (A7, static-table rANS over the 4-symbol
  mode alphabet, bit-exact round-trip)**. Remaining: `transform` (A4, deferred to v2 per
  design Q2) + `stream` (A8, framing over `ans`). 81 lib + 20 doctests green, clippy clean.
- **PR-X4 splat4d ❌ OUTSTANDING** — no `src/hpc/splat4d/`. Unbuilt.
- **PR-X9 cognitive ❌ OUTSTANDING** — no `src/hpc/cognitive/`. Unbuilt; must **consume**
  `lance-graph-contract::splat::CamPlaneSplat` (q8), never redefine it (contract is sacred).

## Merged / closed this epoch
- ✅ #201 triage · #205 `3dgs-tiles` (cesium tileset) · #206 + #208 render-depth cert.
- ❌ #207 EWA-SYRK bench **closed** (wrong regime — category error).
- 🗑 `phi_spiral.rs` abandoned (float, wrong manifold). Net new usable code this
  session = 0 (see `board/EPIPHANIES.md` grounding-discipline entry).

---

# Polyglot Notebook — Single Binary Architecture

> Separate/older program — NOT the current epoch (see top of file).

## The Binary

One `cargo build`. Ships as one executable. Contains:

```
reactive runtime     (transcoded from marimo Python)
graph query engines  (transcoded from graph-notebook Python)
kernel protocol      (Rust-native ZMQ, from kernel-protocol spec)
document publisher   (transcoded from quarto TS/Deno)
local graph database (lance-graph, already Rust)
SIMD kernels         (ndarray, already Rust)
graph compiler       (rs-graph-llm, already Rust)
web frontend         (marimo's JS/React, served by the binary)
```

External process: R only (Bardioc/almato). Speaks Arrow IPC to the binary.

## Repos → Crates

| Repo (source) | Becomes | Work |
|------|---------|------|
| marimo | `crate::runtime` + `crate::server` | Transcode Python→Rust |
| graph-notebook | `crate::query::{cypher,gremlin,sparql,nars}` | Transcode Python→Rust |
| kernel-protocol | `crate::kernel` | Implement from spec in Rust |
| quarto | `crate::publish` | Transcode TS→Rust |
| quarto-r | external R process | Stays R, Arrow IPC bridge |
| lance-graph | `crate::graph` | Already Rust, integrate |
| ndarray | `crate::simd` + `crate::linalg` | Already Rust, integrate |
| rs-graph-llm | `crate::compiler` | Already Rust, fix build |

## Scopes (parallel, non-overlapping)

### SCOPE A: Reactive Runtime (marimo → Rust)
Transcode marimo's reactive cell execution model to Rust.
The core insight: cells have dependencies, when a cell's input changes,
downstream cells re-execute. That's a DAG scheduler — natural in Rust.

### SCOPE B: Query Engines (graph-notebook → Rust)
Transcode graph-notebook's Cypher/Gremlin/SPARQL executors to Rust.
Bolt protocol client, WebSocket client, HTTP client — all Rust-native.
Add local path: Cypher → lance-graph semiring (no network).

### SCOPE C: Kernel Protocol (kernel-protocol spec → Rust)
Implement Jupyter kernel wire protocol in Rust.
Only needed for R (IRkernel) — everything else runs in-process.
ZMQ via zeromq-rs. Connection file parsing. Message ser/de.

### SCOPE D: Publisher (quarto TS → Rust)
Transcode Quarto's document rendering pipeline to Rust.
Pandoc AST manipulation. Markdown → PDF/HTML.
Custom graph visualization extension.

### SCOPE E: Integration (lance-graph + ndarray + rs-graph-llm)
Wire the existing Rust crates into the binary.
Fix rs-graph-llm build. SIMD kernels for graph ops.
This is mostly Cargo.toml workspace wiring + API surface.

## Decisions
[DECISION] One binary, no Python runtime
[DECISION] marimo's JS frontend served by Rust HTTP server (axum/actix)
[DECISION] R is the ONLY external process (Arrow IPC bridge)
[DECISION] Cypher executes locally via lance-graph semiring by default
[DECISION] Remote DB connections (Neo4j, FalkorDB) via native Bolt client
[DECISION] vis.js graph rendering served as static assets by the binary

## Architecture Decisions

### 2026-06-13 — GEMM-dispatch routing fixes (savant-architect)
Branch `claude/wonderful-hawking-lodtql`. Three public GEMM entry points
were not routing to the accelerated kernels.

- **`backend::gemm_bf16` (src/backend/mod.rs)** — ALREADY FIXED in the
  working tree this session. Now routes to
  `hpc::amx_matmul::matmul_bf16_to_f32` (AMX `TDPBF16PS` → AVX-512
  `VDPBF16PS` → scalar). Slice→ArrayView2 wrapping mirrors the call shape
  in `simd_runtime::matmul`; inputs sliced to exact `m*k`/`k*n`/`m*n`.
  Bit-equivalent on non-AMX/non-AVX512BF16 hosts because the dispatcher's
  scalar fallback is the same `quantized::bf16_gemm_f32(a,b,c,m,n,k,1.0,0.0)`
  the old direct call used (alpha=1, beta=0 preserved).
- **`backend::gemm_i8` (src/backend/mod.rs)** — ALREADY FIXED in the
  working tree this session. Routes to `simd_int_ops::gemm_u8_i8`
  (4-tier: AMX `TDPBUSD` → VNNI-zmm → AVX-VNNI-ymm → scalar).
  [DECISION] Deliberately NOT routed to `amx_matmul::matmul_i8_to_i32` as
  the literal task text asked: `gemm_i8` is **u8×i8→i32**, but
  `matmul_i8_to_i32` is **i8×i8→i32** and would reinterpret A-bytes ≥128
  as negative — NOT bit-equivalent. `gemm_u8_i8`'s scalar fallback is the
  same `quantized::int8_gemm_i32` the old `vnni_gemm::int8_gemm_vnni`
  used → bit-identical on scalar hosts; VNNI-zmm arm calls the same
  `int8_gemm_vnni_avx512` kernel as before. All tiers integer-exact.
- **`native::gemv_f32` / `gemv_f64` (src/backend/native.rs)** — FIXED
  THIS TURN (was calling `scalar::gemv_*` unconditionally). Now matches
  on `tier()`: Scalar tier → unchanged `scalar::gemv_*` (byte-identical);
  Avx2/Avx512 tiers → per-row `dot_f32`/`dot_f64` (the existing
  dispatched, parity-tested SIMD dot). GEMV = stack of row dots; each A
  row is row-major-contiguous so contiguous `dot_*` loads apply. Leading
  `n` of each `lda`-wide row taken via `&a[i*lda..i*lda+n]`; no new bounds
  requirement vs scalar ref. SIMD tiers carry the module's documented
  1-2 ULP reduce-order drift (within BLAS tol; `test_gemv_f32` uses 1e-5,
  no byte-exact consumer asserts gemv).

[UNSAFE-AUDIT] gemv fix added **zero** new `unsafe` — it reuses the
already-audited `dot_*` kernels. No new sentinel-qa surface from this turn.
The two mod.rs fixes contain `unsafe` repr(transparent) slice reinterprets
(BF16/u16) that were landed earlier this session and warrant the standard
sentinel-qa pass if not already covered.

[LOOSE END] Repo references modules that exist on disk but the Glob/Grep
index was transiently stale this session (returned empty for
`simd_int_ops.rs`, `vnni_gemm.rs`, `bf16_gemm_f32`); Bash ground-truth
confirmed all present. Orchestrator should `cargo fmt`/`clippy`/`test`
centrally (edits were edit-only, no compile performed here).

---

## 2026-07-11 — U32x16 ARX lane + ChaCha20 matryoshka (see .claude/CHACHA20_MATRYOSHKA_PLAN.md)

**DONE:** `ndarray::simd::U32x16` full ARX triple (Add/BitXor/**rotate_left**) on
every tier — avx512 native `_mm512_rolv_epi32`, native wasm `[U32x4;4]`, avx2/
scalar/nightly. Node-run wasm parity CI gate (`wasm_simd` job + `scripts/wasm-parity.sh`
+ `crates/wasm-simd-parity/`, workspace-excluded, tests the real types, no drift).
Interim `src/simd_crypto.rs` (chacha20 scalar+avx512+wasm128, RustCrypto-parity-proven)
is superseded by the matryoshka once the fork lands.

**TO-DO (deferred, token limit):**
1. Native neon `U32x16 = [U32x4;4]` (extend `U32x4(uint32x4_t)` w/ xor+rotl, compose,
   fix F32x16 to_bits, swap simd.rs aarch64 arm).
2. aarch64 cross (qemu) parity CI job — generalize `wasm-simd-parity` to a shared
   `simd-parity` harness; closes NEON's x86-suite blind spot.
3. avx2 native `U32x16` (2×__m256i, TD-SIMD-3) — optional.
4. **Matryoshka execution:** fork `chacha20`, clone `avx2.rs` backend → rewire over
   `ndarray::simd::U32x16`, `[patch]` into the encryption stack (transitive accel),
   gate vs RustCrypto `soft`, retire `simd_crypto.rs`. Full plan in the doc above.

---

## 2026-07-12 — PR #240 CI fully green (no_std/MSRV fix chain closed)

Tip `5a914c37`. All 20 checks pass; the three previously-red failures are resolved:

- **261f736a** — `simd_crypto` dispatcher: `is_x86_feature_detected!` → compile-time
  `#[cfg(all(target_arch="x86_64", target_feature="avx512f"))]` (no runtime detection;
  the workspace SIMD-dispatch rule). Unblocked `blas-msrv` + `nostd/thumbv6m`.
- **5a914c37** — three no_std/bare-`--no-default-features` test-build fixes:
  - `simd_crypto` tests: `vec![[0u8;64]; n]` → fixed arrays `[[0u8;64]; 40]` / `[[0u8;64]; 16]`
    (no `vec!` under no_std).
  - `tests/chacha20_rustcrypto_parity.rs`: added `#![cfg(feature = "std")]` (imports
    std-gated `ndarray::simd`; no-ops under `--no-default-features`).
  - `src/tri.rs`: `Array2::<i32>::zeros(...)` (serde_json dep-drift added
    `impl PartialEq<Value> for i32`, making bare `Array2::zeros` element-type ambiguous).

Green jobs of note: `tests/{stable,beta,1.95.0}`, `blas-msrv`, `nostd/thumbv6m-none-eabi`,
`clippy/1.95.0`, `format/stable`, `native-backend/stable`, `tier4-avx512-check`,
`wasm-simd/parity-node` (new gate), `hpc-stream-parallel/rayon`, CodeRabbit.

Deferred (task #30, token-limit call): native neon `U32x16=[U32x4;4]` + aarch64 cross
parity CI + the matryoshka chacha20 fork. Plan in `.claude/CHACHA20_MATRYOSHKA_PLAN.md`.

---

## 2026-07-12 — Matryoshka finalized + NEON cross-CI (deferred #30 CLOSED)

- **Native NEON `U32x16 = [U32x4;4]` ARX lane** (commit 06a61bf9): bitxor/
  rotate_left on U32x4, composed U32x16 Add/BitXor/rotate_left; also fixed the
  pre-existing aarch64 stable-compile breakage (`u16x8` alias; nightly-only
  `vdotq_s32` → stable widening NEON). aarch64 now `cargo check`-clean on stable.
- **ChaCha20 matryoshka + `simd_crypto.rs` RETIRED** (commit 20dc6c3f):
  `vendor/chacha20/` fork (name/version kept, own [workspace]); the ONE delta is
  `backends/ndarray_simd.rs` — the transpose block16 over `ndarray::simd::U32x16`
  (pure +/^/rotate_left, no intrinsics, no unsafe), compile-time-selected under
  cfg(x86_64+avx512f), `[patch.crates-io]`-folded under encryption. Triple parity
  gate GREEN (fork RFC 8439 vectors through ndarray_simd @ v4; encryption 23 AEAD
  tests @ v3+v4). Deleted src/simd_crypto.rs + the parity test + the chacha20 dev-dep
  + the ndarray::simd::chacha20_* surface.
- **NEON cross parity CI**: `crates/neon-simd-parity` (excluded bin) +
  `scripts/neon-parity.sh` (cross-build aarch64 + run under qemu-aarch64-static) +
  CI `neon_simd` job (added to conclusion needs). Runtime-verifies U32x16 ARX /
  F32x16 / I8x16 == scalar on real aarch64. Green locally under qemu.

Follow-ups (documented in `.claude/CHACHA20_MATRYOSHKA_PLAN.md`): wasm matryoshka
backend (simd128 branch); cross-repo `[patch]` for MedCare-rs; the workspace
default is x86-64-v3 (avx2) so ndarray_simd activates on avx512 builds only.

---

## 2026-07-16 — PR-X12 x265/x266 plan review: audit applied + H.267 standards grounding

- **PR-X12-docs-audit corrections finally APPLIED** (they had sat unapplied
  since 2026-05-22): fabricated symbols marked ([PLANNED] `batched_ssd_search`;
  `blasgraph::tropical_gemm` / `bgz17::tropical_spmv` removed — real min-plus is
  method `ScalarCsr::spmv_min_plus`, lossy sibling); blasgraph restored as
  bit-exact canon over bgz17; per-arch DCT crossovers tagged [UNCALIBRATED];
  false `signature_kernel_pde` Goursat-bug claim withdrawn (its convergence
  tests pass); the R-11 unit is leaves-at-8×8 not CTUs, and the count itself
  was corrected to 129,600 exact (padded 130,560; the old 132,710 was
  ungrounded) → ~129 ns/leaf budget; §9 falsifiability matrix tagged
  FORWARD-CONDITIONAL. Tier-1 docs (`woa-multiarch-orchestration`,
  `bgz-jc-substrate-synergies`) ⛔ QUARANTINED pending rewrite.
- **NEW: `.claude/knowledge/pr-x12-h266-h267-standards-landscape.md`** —
  sourced public-standards anchor: H.266/VVC (2020, ~40-50% over HEVC, dec
  1.5-2×/enc ~10×), ECM-16.1 (~27% over VTM, complexity flagged impractical),
  NNVC v7 (NN in-loop ≈9% RA each — the antithesis of our anti-neural rule),
  H.267 (CfP Jul 2026 → submissions Nov 2026 → evaluation Jan 2027 → finalize
  ~2028; requirement ≥40% over VVC Main 10 at 4K+). "x266" in our docs =
  PR-X12 3DGS scene codec, never H.266.
- x266 lens doc got §12 reality-check addendum + F-3b falsifier
  (conventional-plus-neural acceptance risk); capstone + 3DGS plan index got
  standards-watch sections. Watch dates: Nov 2026, Jan 2027.
- Status note: `src/hpc/codec/` now has `ans.rs` + `rdo.rs` (A7/A6 debts
  D-CODEC-2/-3 have code); still no `ndarray-codec` crate (Plan H open).

---

## 2026-07-16 (2) — H.268 codename + graded Morton/wgpu synergy matrix

- **Codename ruling:** the "x266" placeholder (PR-X12 3DGS scene codec) is
  internally codenamed **H.268** — INTERNAL ONLY, never an ITU designation
  (H.267 itself is still prospective). Registered in the x266 lens header,
  landscape doc, capstone, 3DGS plan index.
- **NEW: `.claude/knowledge/pr-x12-h268-morton-wgpu-synergies.md`** — the
  "industry-impractical vs realistically-achievable" matrix, every claim
  adversarially verified (workflow wf_6c6fb99a-cb4, 15 agents, file:line
  receipts): 1× FEASIBLE-NOW (the scoping row), 2× NEEDS-PROBE, 7×
  OVERCLAIM-CORRECTED. Load-bearing findings: wasm SIMD128 lane IS real +
  CI-parity-verified (simd_wasm.rs; wasm-simd/parity-node); bgz17 256×256
  tables are texture-isomorphic (dense u16, R16Uint-ready) but zero GPU-LUT
  code exists; ctu.rs is an ARENA tree (no Morton in codec dir) — flat
  Morton SoA is an unimplemented refactor; D-PHASE/D-WHP are [H] with unrun
  probes (J2 kill: dither-only); a2ui-paint wgpu = untested quad demo,
  `webgl` feature unwired; ndarray deliberately "no GPU, no wgpu".
- **Probe queue established:** PROBE-GPU-LUT, PROBE-MORTON-CTU,
  PROBE-RANS-INTERLEAVE (new names), + OGAR PHASE-1/PERT-RHO/PYR-1,
  WHP-1..4, Plan E bits/Gaussian, a2ui N2 — each with pass/kill conditions.

---

## 2026-07-16 (3) — H.268 addendum: comma closure + 96-bit carving + kernel-shape rule + replayable-tile synergies

- **`pr-x12-h268-morton-wgpu-synergies.md` extended §7-§10** (old §6
  Cross-references renumbered to §11), per
  `.claude/plans/H268-comma-96bit-replayable-addendum-v1.md`.
- **§7 comma closure:** Pythagorean-comma/X-Trans anti-moiré framing;
  `CurveRuler` stride-4-over-17 as the coprime-integer surrogate.
  D-QUANTGATE rationale restated to its three real legs (libm
  non-portability, WGSL floats not IEEE-pinned, bijective closure) —
  the "floats round differently" leg is explicitly withdrawn, with
  receipts (`std::f64::consts::{GOLDEN_RATIO,EULER_GAMMA}` compile
  bit-exact on 1.94/1.95; no `std::simd::const::*`; `gemm_f64_tiled`
  five-backend bit-identical). φ-PLACES/walk-QUANTIZES/γ-CORRECTS
  division of labor stated as a rule.
- **§8 96-bit facet carving:** CAM-PQ 48b + helix `ResidueEdge` 24b +
  turbovec 24b = 96 bit = the V3 12-byte content-blind payload identity;
  `Signed360` (48b) is the out-of-row alternate carving. Three flavours
  of 256 (post-review correction + operator refinement): CAM-PQ =
  6×256² compressed to per-query 6×256 f32 ADC rows (6KB,
  `cam_pq.rs:76-84`); bgz17 = the explicit materialized 256² u16 (+ k×k
  u8 compose; 388KB benchmark = 3 S/P/O planes × 128KB); V3 facet =
  explicit 6×256² as codec-agnostic ADDRESS (6×(u8:u8) rails = 96 bit;
  classid→ClassView switches which codec's 256² family each rail
  indexes).
- **§9 kernel-shape rule:** VNNI/AMX for matmul-shaped ops, LUT/texture
  for lookup-shaped ops — turbovec NativeLut measured **11.4×** faster
  than the VPDPBUSD GEMM polyfill (n=20k/dim=512/4-bit, FINDING). ITU
  claim scoped to compute kernels only (not CABAC/conformance/ECM count).
- **§10 replayable-tile synergies:** 4×4 Morton tile as the shared
  object between H.268 (phase-side seekability — entropy-level seek
  still A8-gated; seekable grain; C6-scoped native tiling) and cognitive
  shaders (RNG-free exploration, replayable thinking on the CPU/wasm
  integer path, anti-confabulation [H, needs correlation-spectrum
  probe], cache-native 192B working set) — all nine consequences stay
  **probe-gated** (D-MTS-1..3, PHASE-1/PERT-RHO/PYR-1, WHP-1..4, L4
  doc-lock); no kill condition weakened.
- **§8 fourth-mode follow-up (post-#243):** the Hambly–Lyons anchor is
  in-workspace, not external — THIS repo `src/hpc/pillar/signature.rs`
  (Pillar-11 B7: sig transform + sig-kernel, Gram PSD, 1000-Lévy-path
  certification) + lance-graph jc Pillar 11 (`hambly_lyons.rs`, feature
  `hambly-lyons` → sigker). Only the ladder→signature MAPPING stays
  [S]; probe builds on the Pillar-11 harnesses. §8 sentence amended.
- **§10 forward synthesis (operator):** two candidate adoptions for the
  tile pyramid, probe-gated — [H] one WH family for both pyramid sides
  (OGAR sign side is already WH-of-the-address-tree; bgz-tensor's
  hadamard_rotate = same family as magnitude-side preconditioner;
  PROBE-WH-MAG = WHT₁₆+i4/i2 vs direct on real tile magnitudes) and
  [S] signature-as-trajectory-checksum (tree-like equivalence = the
  digest's null space, the formal "which detours leave no comma";
  PROBE-SIG-CHECKSUM on the Pillar-11 harnesses). Neither adds stored
  tile fields.

---

## 2026-07-16 (4) — h268-probe-wave-v1 RESULTS (adjudicated)

- **PROBE-WH-MAG → NEUTRAL; bare-tile leg CLOSED NOT-TRANSFERRING.**
  B/A 0.929/1.317/1.869 — WHT₁₆ spreads outlier energy tile-wide,
  inflating the per-cell quantization floor; the row-level win needs the
  passthrough escape + centroid residual the probe deliberately omits.
  Shipped row codec untouched. PROBE-WH-MAG-2 named, deferred.
- **PROBE-SIG-CHECKSUM → PASS** with the depth-2 bound: parallel-chord
  interior displacement is EXACTLY signature-invisible — null space
  exceeds tree-like equivalence; mitigate via depth 3 or paired digest.
- **PROBE-WALK-SPECTRUM → KILL** of §10(g)'s "decorrelated by
  construction" (walk lattice |R| 0.875 vs PRNG 0.0205 = 42.7×;
  C(13)=−15 sidelobe, coprimality ≠ decorrelation); "known period-17
  structure" half CONFIRMED (R(17m)=1−8m/N). D-QUANTGATE unaffected.
- Doc updates: §10(g) corrected, §10 forward-synthesis RESULT lines,
  §5 results sub-table. Canonical verdicts: lance-graph
  E-H268-PROBE-WAVE-1-RESULTS + plan h268-probe-wave-v1.md Results.
  Probes: bgz-tensor probe_wh_mag / jc sig_checksum / helix
  walk_spectrum (all suites green).

## 2026-07-16 (5) — sprite amortization spec'd + two standing corrections

- **PROBE-SPRITE-REPLAY spec'd** (plan `x265-sprite-replay-probe-v1.md`,
  §5 row added): moving object = HHTL-anchored splat sprite + helix
  motion code, mapped onto the x265 I/P/B grammar (I = splat set at
  anchor; P = one helix code per sprite, replacing per-block MV search;
  B = parametric interpolation along the helical path). Scope guards:
  NOT H.268, NOT x265 bit-parity — GOP-grammar replay on our primitives;
  CPU/wasm carries the bit-exactness claims, wgpu is render-grade (C9).
  Amortizations: motion search → address arithmetic in the Morton
  cascade; the minimal wgpu harness doubles as PROBE-GPU-LUT's missing
  harness. KILL: helix object-motion collapsing back into a dense MV
  field.
- **§10(i) honesty amendment**: the 3-cache-line tile claim holds only
  under the analytic Fisher-z canon (materialized 256² u16 = 128KB =
  L2-resident); analytic drops table residency to 8B and makes rail
  reads |Δi8| arithmetic (four tiles/lane per AVX-512 register).
- **PROBE-WH-MAG-2 deferral weakened**: the Skip/Merge/Delta/Escape
  mode grammar already IS the per-tile escape tier; WH-MAG-2 = WH under
  the mode grammar, not a wait for new machinery.

## 2026-07-25 — encryption: the KDF cost fields are acted on before they are authenticated

**Status:** FINDING (reproducer in `envelope::tests::every_single_bit_flip_is_refused_and_none_of_them_are_expensive`)

Found by a downstream consumer building a password-sealed record POC on
`encryption::envelope`. An exhaustive single-bit-flip sweep over a sealed
blob did not fail — it **aborted the test process**. One flipped bit in the
`m_cost_kib` header field asks Argon2id for a 4 TiB allocation; the
allocation fails, and a failed allocation in Rust aborts rather than
unwinding.

The header IS authenticated (it is the AEAD's associated data), and that
was the reasoning behind not checking it. But verifying the tag needs the
key, and deriving the key means first running Argon2id **with the
parameters the blob just supplied**. So there is a window, before anything
is proven, where an attacker-chosen cost decides how much memory this
process reserves. Tamper detection works exactly as designed and the
process still dies before reaching it. *Authenticated-but-only-later is not
the same as trusted.*

`KdfParams::validate()` now gates m/t/p **before any allocation**, in
`derive_key` and in `decode_header`. The tests assert the refusal is
**cheap** — an expensive rejection is itself the attack.

**Codex P1 on the first cut, and it was right:** the initial ceiling
(1 GiB / 64 passes) was chosen as "below Argon2's 4 TiB roof", which is a
rounding error, not a limit — 1 GiB × 64 passes pre-authentication is
equally fatal on a browser tab or a small container, and a few concurrent
requests exhaust the host. Replaced by `CostLimits`, a caller-supplied
budget: `DEFAULT` = 128 MiB / 4 / 2 (twice the memory and one pass more
than the heaviest shipped preset, so a cost bump still opens old and new
blobs), `SHIPPED_PRESETS_ONLY` = exactly 64 MiB / 3 / 1 for services that
mint every blob they open. `open_within` / `derive_key_within` take the
budget explicitly.

Measured worst case the default admits: **414 ms, 128 MiB** (release, this
box; the `#[ignore]`d `worst_admitted_cost_is_within_the_documented_budget`
prints it). The bit-flip sweep dropped 13.5 s → 2.3 s once the tighter cap
started refusing the flips it used to honour — the sweep had itself been
running multi-hundred-MiB derivations.

**Not done — an allowlist of known profiles** (Codex's alternative) would
break cost bumps in the other direction: a reader shipped before the writer
would reject the new profile. A bounded budget keeps the forward
compatibility the header format exists for.

## 2026-08-18 — mask_andnot / mask_andnot_assign added for lance-graph-java D-LGJ-W8

Added `mask_andnot(a, b, dst)` (`dst = a & !b`) and `mask_andnot_assign(a, b)`
(`a &= !b`) to `src/simd_int_ops.rs`, re-exported through
`ndarray::simd::{mask_andnot, mask_andnot_assign}`. Consumer: lance-graph-java
wave D-LGJ-W8 — the mask-native navigation correction — `lgj_mask_andnot`
behind `Mask.minus`.

Both follow the existing mask-op family shape exactly: `U64x8`-chunked
polyfill dispatch with a scalar tail, panic-on-length-mismatch, and the
tail-bit semantics documented precisely (`dst`'s tail is zero whenever `a`'s
tail is zero, because `a & !b` is a bitwise subset of `a` — the same
pre-conforming-inputs contract `mask_or` already carries). Parity vs an
independent scalar reference, algebra identities
(`(a & !b) | (a & b) == a`, `(a & !b) & b == 0`), and a dedicated
tail-conformance falsifier (a conforming `a` against a maximally dirty `b`,
including a `b`-tail-only-dirty arm) are all in place.

**EXPLICIT W1a DEVIATION RECORD.** The pair follows the existing mask-op
*family* shape (free functions re-exported through `ndarray::simd`) rather
than the W1a struct-method litmus —
`.claude/knowledge/vertical-simd-consumer-contract.md:325-326` would reject
a free fn for a *new* primitive. Rationale: `mask_andnot` /
`mask_andnot_assign` are not a new primitive shape, they are the fifth and
sixth members of the existing `mask_and` / `mask_and_assign` / `mask_or` /
`mask_or_assign` free-function family; a lone struct-method member sitting
beside four free-fn siblings would fragment exactly the polyfill surface
the `simd.rs` re-export comment (:686-693) protects, not honor it. All
other W1a criteria hold in full:
parity vs scalar reference, tail-bit semantics documented, all backends
reached via the existing polyfill dispatch (`crate::simd::U64x8`, which
resolves to AVX-512 / AVX2 / NEON-scalar / wasm-scalar / portable-scalar
per target — every arm confirmed to carry `Not`). Deviation was
council-surfaced (5+3, S2-7) and operator-visible, not smuggled.

Loose ends: none.

## 2026-09-04 — mask_ternlog / mask_ternlog_assign + contiguous fast path in eq_u32_strided_to_mask (lance-graph-java lgj_hop)

Added `mask_ternlog::<IMM>(a, b, c, dst)` and `mask_ternlog_assign::<IMM>(a, b, c)`
to `src/simd_int_ops.rs`, re-exported through `ndarray::simd::{mask_ternlog,
mask_ternlog_assign}`. Consumer: lance-graph-java `lgj_hop`, whose selection
`selected = class_f ∧ src ∧ struct_f` was two `mask_and_assign` passes through a
scratch write and is now ONE `AND3` (0x80) pass — the rank-1 spelling of a
3-input mask op replaced by the op itself.

Shape: the general member of the mask-op family (`mask_and` is `AND2` with `c`
ignored, `mask_andnot` is `AND2_ANDNOT`). `U64x8::ternlog::<IMM>` polyfill
dispatch (one VPTERNLOGQ per 512 bits on AVX-512; AVX2/NEON/wasm/scalar arms
already carried `ternlog` from W1a-#9) with a bit-serial scalar tail
(`ternlog_word`) that doubles as the parity reference. Tail-bit contract stated
precisely: conforming inputs give a conforming `dst` **iff `IMM` is even** (the
all-zero row of the truth table); every named immediate in `simd::ternlog` is
even; the subset-shaped tables inherit `mask_andnot`'s stronger "subset of `a`"
guarantee. Tests: all 256 tables × 13 lengths against an independent bit-serial
reference, `AND3 == and∘and` (non-vacuous: both narrowers must contribute),
tail-conforms-iff-even with the odd (NOR3) can-it-fire arm, length-mismatch
panics for both forms.

**W1a deviation record — same as 2026-08-18 `mask_andnot`:** free-fn family
shape, not struct-method; a lone method beside six free-fn siblings would
fragment the `simd.rs` re-export surface. All other W1a criteria in full.

**Second change, same PR:** `eq_u32_strided_to_mask` at `stride_bytes == 4` was
gathering 16 bounds-checked scalar `u32` reads into a temporary array before the
`U32x16` compare — a copy where a cast belonged. That is the exact shape of
every facet lane in lance-graph-java's facet-major columnar store (ABI minor
10), so the store was contiguous and the kernel still read it as strided. Added
a contiguous path: one fixed `[u8; 64]` window per 16 elements (safe `try_into`,
bounds proven up front), which the compiler lowers to a single vector load. The
existing `eq_u32_strided_stride4_matches_contiguous_primitive` parity test
covers it. Measured through lance-graph-java's own `columnar_hop_bench`
(65 536 rows, 32 facets, both changes together): `lgj_hop` 6 342/6 408/7 547 µs
→ **1 203/1 101/1 851 µs** (classid / hop2 / all-rows frontiers), 4.1–5.8×,
equivalence asserted before timing. 16 MB of lane read in ~1.2 ms ≈ 13 GB/s,
up from 2.1 GB/s.

Loose ends: the general strided path still gathers scalar (correct — at row
strides ≥ a cache line a hardware gather buys nothing, per the doc); a
`stride_bytes == 8` twin for `u64` lanes does not exist yet because no caller
compares `u64` lanes.

## 2026-10-10 — `cpu_guard`: build-vs-CPU check before `main` (SIGILL → message)

New `src/cpu_guard.rs` (`std`, x86_64): compares `cfg!(target_feature)` against
CPUID + XCR0 read directly, from an `.init_array` / `__mod_init_func` /
`.CRT$XCU` hook, and exits 132 with the missing feature list. API:
`check_build_cpu()`, `assert_build_cpu()`, `missing_build_features()`.
Build-time behaviour unchanged: cross-building any tier on any runner works.

Finding worth keeping: `is_x86_feature_detected!` returns `true` without asking
the CPU when the feature is compiled in (`cfg!(..) || runtime`). The first
version used it and passed its own check under qemu, then SIGILLed in `main`.

Measured (examples/cpu_guard_probe.rs, qemu-user-static 8.2):
- v4 build, `-cpu Haswell|Skylake-Server|Icelake-Server|max` → message, exit 132.
- v3 build, `-cpu Haswell` → runs, exit 0 (silence twin).
- v3 build, `-cpu Nehalem` (no AVX) → still SIGILL, inside the guard: the
  guard is VEX-encoded like the rest of a v3 build. Documented as not covered.
Gates: clippy `-D warnings` v3 / v4 / aarch64 clean; v4 `--lib` 2558 passed.
Loose ends: aarch64 not covered (`is_aarch64_feature_detected!` has the same
short-circuit; needs `getauxval(AT_HWCAP)`). The ctor is linked even when the
consumer references nothing in `cpu_guard` (checked with `nm`), but that was
measured for one example binary only.

## 2026-10-10 — Rust 1.98.1 → 1.99.0 (channel only; `rust-version` floor stays 1.98.1)

Edited: `rust-toolchain.toml` (+ bump log), CI clippy matrix and the three
`dtolnay/rust-toolchain@` steps, both Dockerfiles, CLAUDE.md, README(-DE).
Kept: `rust-version = "1.98.1"` and CI `MSRV`/`BLAS_MSRV` (no 1.99-only API
used). The toolchain file's "move TOGETHER" rule is superseded for this bump,
noted in its bump log. Measurement records that say "on 1.98.1" were left alone.

1.99 delta fixed (all in test crates): `missing_safety_doc` ×4 on mock
`pub unsafe extern "C" fn cblas_*gemm` (blas-mock-tests), `manual_contains` ×3
(blas-mock-tests/tests/use-blas.rs), deprecated `std::f64::NAN` ×4 through a
shadowing `use std::f64;` (tests/numeric.rs).

Gates on 1.99.0, each with its tier:

| gate | result |
|---|---|
| clippy `--workspace --all-targets -D warnings`, v3 and v4 (minus blas-tests, cesium) | exit 0 |
| CI rows: clippy `--features approx,serde,rayon` / `--features native` | exit 0 |
| `test --lib` v3 (`avx512f=false`) | 2507 passed, 31 ignored |
| `test --lib` v4 | 2558 passed, 32 ignored |
| `test --doc` | 684 + 4 passed |
| masking-parity native (host, avx512f=true) / native v3 (avx512f=false) | PASS / PASS |
| masking-parity wasm / wasm-scalar / neon-qemu / nightly | PASS ×4 |
| codegen-witness avx512 (v4, 6 vpternlog) / avx2 (v3) | PASS / PASS |
| floor: `cargo +1.98.1 check --workspace --exclude blas-tests --all-targets` | exit 0 |

Pre-existing, NOT 1.99, unchanged: `blas-tests` needs a BLAS backend feature
("Missing backend"); `cesium` lib tests fail clippy identically on 1.98.1
(constant assertions, no-effect / always-zero ops). The 1.99 hard error
`no_mangle_generic_items` and the `#[repr(simd)]`-on-macro change: nothing hit,
all targets compiled.

Note for amx-savant, deliberately not acted on: 1.99 stabilizes passing 128-bit
integers through vector registers in x86 `asm!`; candidate for the
byte-encoded inline-asm paths in `hpc/amx_ops.rs`.

## 2026-10-10 — `unsafe` inventory (1,301 sites) — `.claude/knowledge/unsafe-inventory/`

903 fork + 398 upstream sites, each with a verdict and workaround (`sites.tsv`),
from a regex pre-pass, a native clippy run, and ten reading-level reviews. The
orchestrator corrected one class with the compiler: `safe_intrinsic_probe`
re-run on 1.99.0 is identical to 1.98.1 (E0133 for value intrinsics in plain fns
on x86_64 and aarch64, even baseline SSE2/NEON; only wasm32 simd128 is safe),
so 212 value-intrinsic blocks rated REMOVABLE were relabelled NEEDS-TF.
Four safe-code out-of-bounds paths were re-read and confirmed: `simd_avx2::dot_i8`,
`GridBlockMut::row_mut` (debug_assert only), `sgemm_blocked`/`dgemm_blocked`
(start-only slice check before 16-lane stores), `int8_gemm_amx_tiled`
(AMX + alignment gates debug_assert only).
Loose ends: none of the 160 flags is fixed yet; 860 sites lack `// SAFETY:`;
sentinel-qa has not audited the verdicts (reading-level, not compiled for
NEON/wasm/feature-gated files).

## 2026-10-10 — cpu_guard checked against LLVM `getHostCPUFeatures`

Every CPUID leaf/register/bit in `cpu_guard` matches
`llvm/lib/TargetParser/Host.cpp` (main, fetched 2026-10-10). Two gating
differences fixed to mirror LLVM: (1) on Apple targets AVX-512 OS state is
assumed (Darwin saves it lazily; XCR0 does not show it before first use), so
the guard no longer refuses a correct AVX-512 build on an AVX-512 Mac;
(2) `xsave`/`xsaveopt`/`xsavec`/`xsaves` are gated on OS AVX state as LLVM does.
Decision (operator): pre-AVX CPUs (15+ years) are out of scope, so the
"v3 build on Nehalem still SIGILLs inside the guard" case is not a gap.

## 2026-10-10 — agent cards expanded; inventory scope rules

`sentinel-qa` card: environment 1.99/debug-0, starts from the inventory, the
measured facts (value intrinsics need a `#[target_feature]` caller; the
`is_*_feature_detected!` short-circuit; `debug_assert!` is not a bounds check;
runtime checks must cover every callee feature), scope rules (nightly unsafe by
design; MKL/OpenBLAS lab-only). `amx-savant` card: the stale "1.94, only
LDTILECFG mnemonic" claim superseded (1.98.1 accepts all AMX mnemonics,
`amx_ops.rs`); 1.99 `u128`-in-`xmm_reg` asm operand verified (E0658 on 1.98.1),
plus the measured Rust-ABI `u128` return in `rax:rdx`; AMX gating gaps; lib
tests no longer pre-broken.
Inventory: 10 nightly rows → `NIGHTLY-BY-DESIGN`, 32 MKL/OpenBLAS rows tagged
`[lab-only]`. Floor-gated candidates recorded: `Vec::into_parts` in
`OwnedRepr::from` (1.99-only, probed). From the other session's feedback, the
per-population ABI header and Register128-through-extern-"C" items belong to
lance-graph, not ndarray, and were not applied here.

## 2026-10-10 — Workstreams B + C: `I8x16`/`U8x16` parity, `cmp_gt` scoped

B: `I8x16::{zero, add, sub, min, max}` added to the AVX-512 polyfill, scalar and
nightly arms (wasm and NEON already had them); `U8x16` with NEON's surface
(`LANES, splat, zero, from_slice, from_array, to_array, copy_to_slice, add, sub,
min, max`) added to AVX-512 polyfill, scalar, wasm and nightly, and exported
with `u8x16` from all six `simd.rs` blocks (it was not exported anywhere before,
NEON included). `add`/`sub` WRAP on every arm, matching `vaddq_s8`. New parity
group `check_i8x16_u8x16_lanes` (codes 0xF00-0xF32) in simd-masking-parity:
PASS on native-v4, native-v3, wasm, wasm-scalar, neon-qemu, nightly.
C (masking-ops-cartographer verdict): register-level `cmp_gt(self, other)` /
`cmp*_mask` exist on EVERY arm at native widths; G7 governs slice-level
predicates, not register methods, so nothing is replicated. Doc paragraph on
NEON `I8x16`/`I16x8::cmp_gt` and wasm `I8x16::cmp_gt`; G7 scope note in
`masking-ops-state.md`. NEON `cmp_gt` transmutes replaced with `vst1q_u8/u16`
into a local array + `// SAFETY:`.
Gates: clippy -D warnings v3, v4, aarch64; nightly check; lib tests v3 2507 /
v4 2558; doctests 684+4. (wasm32 lib clippy fails on `getrandom` in default
deps, pre-existing; the parity arm builds wasm for real.)
SoA 128-bit codegen check (probe over committed HEAD, 1.99, `-Ctarget-cpu`):
no `vpextrq` anywhere. `soa_u64x8_xor_popcnt` via `to_array()`: v3 34 `vmovq`
(8-byte loads + transpose: v3 `U64x8` is a flat `[u64; 8]` polyfill), v4 0.
Through the typed `popcnt()` + `reduce_sum()`: v3 17, v4 1. `U8x64` and the
`I8x16` polyfill: 0. Real AVX2 integer backends would remove the v3 cost.

## 2026-10-10 — Workstream D: SAFETY-comment truth sweep (comment-only)

Every comment that cited a pinned tier as if it were a compile-time guarantee
now states the caller obligation, in the form of `U64x8::avx2_halves`:
26 `SAFETY: AVX2 baseline` sites + 4 longer ones in `simd_avx2.rs`; the
`avx2_halves` statement itself (it claimed `.cargo/config.toml` pins v3 — the
default is `target-cpu=native`); `I8x16::saturating_abs` in `simd_avx512.rs`
(SSSE3 is NOT in the x86_64 baseline this file compiles for); the AVX2-arm
selection comment in `simd.rs`; `Fingerprint::as_u8x64` docs (endianness never
depended on a pin). NEON "baseline" comments were left: NEON really is baseline
on aarch64. Diff is comment lines only (checked); fmt + clippy v3/v4 clean.
Pending operator decision, NOT landed: `saturating_abs` cfg(ssse3) + scalar
fallback, which removes the SIGILL path on baseline builds.
Addendum (same day, from sentinel-qa's review of the saturating_abs proposal):
`I8x32::saturating_abs` (simd_avx512.rs) claimed a `#[target_feature(enable =
"avx2")]` annotation on its callers that does not exist; rewritten to the
caller-obligation form. Not a unique hole: every `I8x32` method uses
`_mm256_*`. sentinel-qa verdict on the saturating_abs cfg(ssse3) patch:
CONDITIONAL — sound and both paths agree on all 256 inputs, but land it only
with an exhaustive 256-value test and a standing CI line for the
`-Ctarget-cpu=x86-64` baseline build (otherwise the scalar branch is never
compiled in CI). Patch held for operator approval.
PR #348 codex P1 (cpu_guard table coverage): CONFIRMED and fixed. 11 x86_64
features some rustc 1.99 `-Ctarget-cpu` model enables were absent from the
guard (sse4a tbm kl widekl sha512 sm3 sm4 avxifma avxvnniint8 avxneconvert
avxvnniint16); bit positions + gating copied from LLVM Host.cpp. A coverage
test pins rustc's full CPU-model feature list (regenerate on toolchain bump).
AMX is not a stable cfg target_feature, so -Ctarget-cpu never enables it.
Codex P1 #2 (guard should require AVX2 on every x86_64 build, because
simd_avx2 is always selected without AVX-512): path is real, but the fix
changes the crate minimum ISA for every consumer -> raised to the operator.

## Optional to-do: pre-AVX guard (operator, 2026-10-10 — postponed, not scheduled)

A SIGILL guard for CPUs older than ~15 years, i.e. without AVX (Nehalem and
earlier, also AVX-less Atom/Pentium/Celeron parts), running an AVX-or-later
build. Today `guard_before_main` itself is VEX-encoded on such builds and faults
inside the guard (measured: `x86-64-v3` under `qemu -cpu Nehalem`).

Open design point, to settle before implementing: the check has to run as
non-VEX code inside a crate compiled with `-Ctarget-cpu=v3/v4/native`, and Rust
can only ADD target features per function, never remove them. The likely shape
is a `global_asm!` routine (plain CPUID + XGETBV + `write`/`exit`, legacy SSE2
encodings only) that `.init_array` (or `__mod_init_func` / `.CRT$XCU`) points at,
ahead of the Rust guard. Falsifier: the same `x86-64-v3` build under
`qemu -cpu Nehalem` must print the message and exit 132, not SIGILL; and the
existing Haswell runs must stay silent.

Separate from the still-open AVX2 question on PR #348 (Codex P1: a non-AVX2
build reaching `simd_avx2` on an AVX-only CPU), which is awaiting the
operator's choice.

## AVX2 startup floor in cpu_guard (operator decision, 2026-10-10, PR #348 codex P1)

Operator chose the runtime-check option, as a STARTUP check only: no
`is_x86_feature_detected!` anywhere in the SIMD code, because that would break
compile-time dispatch. Implemented as `cpu_guard::BACKEND_FLOOR` (one row, AVX2
CPUID bit + YMM OS state, `compiled = true` on every x86_64 build), unioned into
`missing_build_features`. The message says no rebuild can help.

Measured, baseline build (CI's RUSTFLAGS, no target-cpu), `cpu_guard_probe`:
qemu `-cpu Nehalem` 132, `SandyBridge` 132, `IvyBridge` 132, `Haswell` 0,
`max` 0. Side effect: a baseline build on a PRE-AVX CPU now gets the message
too (the guard is not VEX-encoded there). The optional pre-AVX to-do above
remains only for builds compiled with `target-cpu` v3/v4/native.

## simd_avx.rs (AVX-without-AVX2 backend) — started 2026-10-10, plan `.claude/plans/simd-avx1-backend-v1.md`

Operator chose Option A after #348. P0 landed: `.cargo/config-avx.toml`
(`-Ctarget-cpu=sandybridge`) and `scripts/masking-parity.sh avx-qemu` (run under
`qemu-x86_64-static -cpu SandyBridge`). Before the backend exists the arm FAILS
with exit 132 from `cpu_guard`'s AVX2 floor (measured) — the expected red.
No CI row yet; it is added when the arm goes green.

## Codec8: 8-bit code spaces + certified tanh tables — plan RATIFIED 2026-10-24 (PR #370, being refactored)

Plan `.claude/plans/quantized-codec8-v2.md` (content v3), ratified by a 5+3 council (five Sonnet
savants: prior-art, iron-rule, code-truth, cascade-impact, creative-explorer; three Sonnet reviewers:
overclaim, dilution-collapse, firewall; 0 BLOCK, 7 FIX(P1), 8 FIX(P2), all applied).
Decisions recorded: one `Codec8<Storage, CodeSpace, Rounding, NanPolicy>` over sealed markers,
calibration as a marker type, no runtime dispatch (operator ruling), certified `const` tables from
`tools/gen_codec8_tables.py` (mpmath, `--check` in CI), SIMD primitives land first under W1a.
Loose ends found by the council: `pub mod hpc` allows `clippy::all` (`src/lib.rs:525`), so clippy
does not gate any hpc file today (codec8 opts back in); simd-matrix does not trigger on hpc files
other than amx; `I8x64` lacks xor/cmpeq_mask/blend and no f32->i8 round+narrow primitive exists.
Open for the operator: plan §8 (NativeLane rounding, spoFC rounding, U8+NaN arm, tool, ±inf).
PR #370's runtime-scale prototype was backed out in 62c43c9.

### Codec8 phase (a) landed on PR #370 (2026-10-24)

`src/hpc/codec8.rs` scalar: 14 unit tests + 10 doctests green, clippy -D warnings clean (codec8 opts
back into clippy::all), fmt clean. G5 asm identity: generic == hand-written on x86-64-v3 and -v4,
negative control differs. G6 2% timing band not resolvable here (identical code varies up to 17%);
recorded as NOT MET, G5 is the evidence. Results in plan §11. Next: phase (b) SIMD primitives in
src/simd_*.rs under W1a.

## U16x32 facade gaps filled on every backend (2026-10-29, branch claude/u16x32-facade-gaps)

Trigger: turbovec's AVX2 FastScan kernel is being rewritten against `ndarray::simd` at 64-byte width
(U8x64 -> U16x32 -> F32x16). U16x32 had a different method set per backend and no u16 -> f32 path.

Added on AVX-512, AVX2, AVX (simd_avx.rs, 128-bit quarters), scalar and nightly: `zero`, `simd_min/max`,
`saturating_add/sub`, `cmpeq_mask`/`cmpgt_mask` (u32), `reduce_min/max`, `to_f32x16_lo/hi`; on AVX-512 the bit
operators, `Not`, `SubAssign`, `Default`; on nightly the widening/shift/mullo/pack methods. `reduce_sum` returns
`u16` (wrapping) everywhere; AVX-512 returned `u32`.

Bugs found by the new parity test (`simd::u16x32_facade_parity`), both pre-existing on AVX-512 and now fixed:
`shl`/`shr` returned 0 for every count except 1, 2, 4, 8 (including 0); `pack_saturate_u8` used `packus_epi16`,
which saturates as signed and interleaves its inputs per 128-bit lane.

Witnessed: parity 4/4 on AVX-512 (native), AVX2 (config-v3), AVX (config-avx, qemu SandyBridge), scalar (config-v2,
qemu Nehalem) and nightly-simd. Lib suite 2653 passed. clippy -D warnings clean on default/v3/v2; the AVX arm's
clippy errors are all pre-existing (same set on master). Disable run: AVX2 cmpgt as `>=` -> parity red.

Trap recorded: `cargo --config <file> clippy` DROPS the config (clippy is an external subcommand); the v3 lint pass
reported clean in 0.05s while linting the native build. Put `--config` after the subcommand:
`cargo clippy --config .cargo/config-v3.toml`. `cargo --config <file> test` does apply it.

## dot4_u8_i8_add + U8x64 nibble split on every backend (2026-10-29, branch claude/dot4-nibble-facade)

Trigger: turbovec's VNNI "permute-dot" kernels are raw `vpdpbusd` on x86 and `SDOT` on aarch64 (the same
operation written twice), plus a GFNI-only macro variant for the high nibble. Adding the operation to the facade
lets those kernels move onto `ndarray::simd`.

Added on AVX-512, AVX2, AVX, scalar, NEON, wasm and nightly: `I32x16::dot4_u8_i8_add(a: U8x64, b: I8x64)`
(`vpdpbusd` when avx512vnni is compiled in, otherwise widen-then-`madd`; see the contract doc's P0 section on why
`vpmaddubsw` is wrong) and `U8x64::low_nibbles` / `high_nibbles` (GFNI `gf2p8affine` when compiled in).

Fixed on the way: on aarch64 and wasm, `U16x32` comes from the scalar file but `F32x16` is native, so the scalar
`to_f32x16_lo/hi` (PR #385) returned a type that is not `ndarray::simd::F32x16`, and the aarch64 lib tests did not
compile at all. They now return `crate::simd::F32x16`. CI never builds aarch64/wasm lib tests, only the two
parity programs, which is why it slipped through; both programs now check dot4 and the nibbles (codes 0x500..).

Witnessed: `simd::dot4_nibble_facade_parity` 4/4 on native (AVX-512 + VNNI + GFNI), config-v4 (AVX-512 emulation),
config-v3 (AVX2), config-avx (qemu SandyBridge), config-v2 (scalar, qemu Nehalem), aarch64 (qemu, plus
`u16x32_facade_parity`) and nightly-simd; `neon-parity.sh` and `wasm-parity.sh` pass. Lib suite 2657 passed
(native). clippy -D warnings clean on native/v4/v3/v2 (`--config` AFTER the subcommand) and aarch64; the AVX arm's
8 errors are pre-existing, none on added lines. Disable runs, all red as expected: `vpmaddubsw` AVX2 realization
(saturation test + reference), wrong GFNI matrix (nibble test), `vpdpbusds` for `vpdpbusd` (reference, i32::MAX acc).

Loose ends: AVX-VNNI (`avxvnni`, 256-bit `vpdpbusd`) is not used on the AVX2 arm; NEON could use `USDOT` when i8mm
is compiled in. Neither is measured. The signed form (`i8 x i8`, turbovec's `xor 0x80` + `zero` correction) is not
a facade word yet.


## dot4_u8_i8_add_masked + 9-bit TurboVec9 cost probe (2026-10-29, branch claude/u9-turbovec9-substrate)

Follow-up to #386. Added on every backend: `I32x16::dot4_u8_i8_add_masked(a, keep, b)`; two calls with the positive
plane and its complement give an exact 9-bit sign-magnitude x i8 dot product (all i8 incl. -128, i32 accumulators,
no widening). Crate-private `simd_masking_ops::{BIT_IN_BYTE, mask_byte_spread}` expand a u64 mask to bytes with one
AND + one compare per register. Measurements, precision tables and the TurboVec handoff:
`.claude/knowledge/turbovec9-u9-substrate.md`; probe `examples/u9_cost_probe.rs` (R1-excluded: it times shuffle
lookups on purpose).

Witnessed: 8/8 dot4 tests on native (VNNI), v4, v3, avx (qemu), v2 (qemu), aarch64 (qemu), nightly; neon/wasm parity
programs pass (0x504, 0x505). clippy -D warnings clean on native, v4, v3. Disable runs all red: unmasked AVX-512 move,
reversed BIT_IN_BYTE (AVX2), mask dropped in the fused AVX2 loop.

Key numbers (AVX-512 VNNI, L1): masked pair 1.27-1.33 ns/64 lanes vs dot4 1.10-1.19; 512-entry lookup 6.1 ns
(vpermi2b) / 38-40 ns (per-position reads). Stored uniform SM9 46.0 dB vs i4 20.2 dB at the same per-dim L1 cost and
1.4x per dim streamed. AVX2: masked pair 6.35-6.44 ns vs dot4 1.59-1.79 ns (corrected after review: the first
facade timing returned lane 0 only and let the optimizer drop half the AVX2 work; probe kernel B also mishandled a
negative zero; both fixed, every exact kernel now checked against an i64 reference before it is timed).

Loose ends: fused single-widen SM9 op for non-VNNI tiers; NEON SDOT/USDOT and AVX-VNNI unused; no NEON/wasm timings;
recall on a real TurboVec index is the TurboVec owner's measurement.

## U9 x U9 head-to-head: U8 x U8 x sign x mul_add vs U8 x I8 byte-dot (2026-10-29, branch claude/u9-head-to-head)

Probe-only, no production change: `examples/u9_head_to_head/{kernels,main}.rs`, `tests/u9_head_to_head.rs`, report
`.claude/knowledge/turbovec9-u9-head-to-head.md`. Both candidates use only facade words and share one i64 oracle:
511 x 511 exhaustive pairs, mixed full blocks, worst-case runs past both flush intervals, never-touched refusal.
Passed on native, v4, v3, avx (qemu), v2 (qemu), aarch64 (qemu), nightly; 12 disable runs all red.
Contract (report § arithmetic contract): unsigned product + polarity XOR as routing + exact fold; A and B are two
facade compositions of it. B is long multiplication, `m = low7 - top`, tested for all 256 magnitudes via `prepare_b`.

Verdict: B (U8 x I8 byte-dot) is the cheaper exact I9 substrate in every row, symmetric included. B encodes with AND,
XOR and the presence bit only: `low7 = |b| & 0x7F`, `top = |b| ^ low7`, `negative = plane_a ^ plane_b`, four masked
byte-dots, `(pos_low7 - pos_top) - (neg_low7 - neg_top)`; no magnitude is negated. Disassembly (AVX-512): no shuffle, permute,
pack, extract or insert in B, the baselines or the flushes; on AVX2 LLVM puts 4 vpshufb in the facade's masked byte-dot. VNNI L1, ns/64: B end-to-end 3.05-3.06 vs A' 7.64-7.83;
B scan 2.75-2.81 vs A 7.02-7.19; plain byte-dot 1.94. AVX2: B end-to-end 10.1-10.2 vs A' 75-81 (A dominated by
`U8x64::mask_blend`'s per-lane AVX2 realization, not changed).

Loose ends: the U8x64 -> I8x64 bit view (`bits_as_i8` is a store/load stand-in, 1.16-1.27 ns/block with the split;
not added, it is a u8/i8 crossing); recall on a real TurboVec-U9 index (owner's experiment, defined in the report).
Re-measured after review (Codex, PR #388): timed operands are now compact (72 B/block, not a padded 128-B `Vec<Block>`)
and the preparation row consumes every lane. Streamed VNNI B end-to-end 12.9-16.3 -> 6.0-6.5, B scan 5.9-6.9 -> 2.75-2.80;
verdict unchanged.

## D-U9-ABACUS: schoolbook U9 x U9 on bit planes (2026-10-29, branch claude/u9-abacus, stacked on #388)

Probe-only: `examples/u9_abacus/{abacus,main}.rs`, `tests/u9_abacus.rs`, report
`.claude/knowledge/u9-abacus-probe.md`. `carry_save3` (exact full adder on 64 bit columns) ADOPT-LAB; byte-abacus
as a B replacement REFUSE: best fold (per-plane popcount) 12.4 ns/64 arithmetic with free planes vs B 2.9 end-to-end
on VNNI, carry-save folds ~290 ns (LLVM does not unroll them; scalar, no vpternlog). No break-even for prepared
operands. On v4/AVX2 LLVM lowers `count_ones` to a `vpshufb` nibble table. Exact on all 7 tiers; 9 disable runs red.
D (A' products + 16-bit place-value column, carry by bit logic, no f32): react beats A' ~10 % on AVX-512 (5.2-5.7 vs
6.3-6.5 ns arith L1; LLVM folds the carry into 2 vpternlogq), anticipate wins on AVX2; B still 2.3x faster on VNNI because D
widens u8->u16 before mullo. ADOPT-LAB as A's f32 replacement, DEFER as B replacement. Exact on 7 tiers; 5 disables red.
E (B's split at 128, anchor term as masked sum << 7): E3 (3 byte-dots, +1/-1 sign bytes) ties B on VNNI (2.84-2.92 vs 2.81-2.89 e2e,
2.28 vs 2.34-2.41 arith), E4/Esum slower, AVX2 lost to mask_blend. No adoption. Facade gaps recorded: vertical masked vpsadbw
accumulate; sign plane -> +1/-1 bytes without mask_blend. Exact on 7 tiers; 5 disables red.
Re-measured after review (Codex, PR #389): compact timed operands (as #388) and the plane-extraction row consumes all 16
planes (VNNI L1 2.52 -> 3.5 ns). Verdicts unchanged; streamed D react arith now level with A' (both memory-bound).

## D-DOMINO-MOV-0: bit flip, positional substitution, lazy FULL carry (2026-10-29, branch claude/u9-domino, stacked on #389)

Probe-only: `examples/u9_domino/{domino,main}.rs`, `tests/u9_domino.rs`, report `.claude/knowledge/u9-domino-probe.md`.
F (eager flip ripple on 64-lane bit planes) ADOPT-LAB: beats native per-lane adds on dense/single-lane masks (1.94 vs
6.99 ns/add), at the 64K boundary beats D only on AVX2 (5.7 vs 9.4 ns/64, D's array-backed U16x32 shuffles) and still
loses to native u64 lanes there. P/L/PL REFUSE: flag tests cost more than the XOR/AND they skip (1.6-1.9 vs 0.5 ns per
FULL column). R1 (two u64) and R2 (u128) compile to identical code. Coverage audit of #389: C's tests are lane-blind
(totals only); EMPTY flags only matter over stale words (Y2 was green until stale-word runs were added). 7 tests on 5
tiers; 6 disable runs red.
Review fix (Codex, PR #391): PL's ordinary ripple now marks an all-ones result FULL (as L); new test + per-add FULL
invariant in check_all, Y7 red; 8 tests on 5 tiers. Re-measured on 3 tiers: PL ~2.2 ns per FULL column; verdicts unchanged.

## U64x8::sum8_u8_add_masked: vertical masked byte sum (2026-10-29, branch claude/sum8-u8-masked)

Facade word closing the gap #389 recorded for candidate E's anchor term: lane j += sum of kept bytes 8j..8j+8, no
horizontal reduction. One realization per backend (AVX-512 maskz + vpsadbw; AVX2 register mask + vpsadbw; AVX psadbw per
quarter; NEON uaddlp/uadalp; wasm extadd_pairwise; scalar; nightly SWAR). Parity in simd.rs + wasm/neon harnesses
(0x506/0x507); 7 tiers green; 7 disable runs red. 0.687 ns/64 bytes on AVX-512 (281-285x the reference loop), 1.99 ns on
AVX2 (98x). Knowledge: `turbovec9-u9-substrate.md` § second facade word. Not yet wired into the abacus probe (#389).

## U9 arc closeout: open fruit (2026-10-29, after #388-#391 merged)

Closed: #388 (B wins, contract recorded), #389 (C refused, D adopt-lab, E no
adoption), #390 (`sum8_u8_add_masked`), #391 (F adopt-lab, P/L/PL refused).
Every Codex finding fixed and re-measured. Excluded, do not reopen without new
evidence: bit-plane multiplication as a B replacement; lazy EMPTY/FULL flags
in bit-sliced counters.

| # | fruit | size | gate |
|---|---|---|---|
| U1 | ~~wire `sum8_u8_add_masked` into candidate E (Esum's anchor term) and re-measure E against B~~ DONE: #393 (D-U9-E5; ADOPT-LAB only without VNNI) | low | E's oracle tests unchanged; one row per tier |
| U2 | AVX2 streamed B is 27 - 33 ns against 9 - 10 in L1, more than the extra bytes explain | low | one probe that separates bandwidth from the masked byte-dot's 4 `vpshufb` |
| U3 | NEON and wasm timings for B, D and F (only x86 measured) | low | a real aarch64 host; qemu numbers are not valid |
| U4 | sign plane to `+1/-1` bytes without `mask_blend` (E3's cost on AVX2) | high | facade word with parity on all realizations; must pass the facet-stride guard |
| U5 | AVX2 `U8x64::mask_blend` is a per-lane loop and dominates every A/E3 row there | high | facet-stride R2 burn-down item; parity unchanged |
| U6 | ~~`U8x64 -> I8x64` bit view for B's `low7`/`top` (today a store/load)~~ PRIMITIVE SHIPPED: operator ruling 2026-10-30 sanctions `U8x64::reinterpret_as_i8(ReinterpretBits)` (`src/simd.rs`); still OPEN: B has not been migrated. The `bits_as_i8` store/load stand-in remains in `examples/u9_head_to_head/kernels.rs:228` and is still called by `prepare_b` (`:238`, `:334-335`) and `examples/u9_abacus/anchor.rs` (`:38`, `:103`); move those onto `reinterpret_as_i8`, then re-measure B (2026-11-10). | heavy | ruling made; the migration and re-measure remain |
| U7 | recall on a real TurboVec-U9 index (arithmetic parity says nothing about retrieval) | heavy | owner experiment, defined in the head-to-head report |

## D-U9-E5: the U9 anchor through vertical masked byte sums (2026-10-29, branch claude/u9-e5)

Probe-only: `AccE5` in `examples/u9_abacus/anchor.rs` (E3/E4/Esum/B unchanged), 5 tests in `tests/u9_abacus.rs`,
report `.claude/knowledge/u9-e5-probe.md`. Consumer gate for #390: E's split `|b| = low7 + 128*bit7`, two masked low7
byte-dots, anchor as two persistent `U64x8::sum8_u8_add_masked` accumulators reduced only at flush. Exact on 7
realizations; wasm/neon parity pass; 6 disable runs red. Verdict: ADOPT-LAB on AVX-512 without VNNI (L1 e2e 5.14-5.30 vs B
5.67-7.50, 8 runs; byte-dot emulated in ~10 insns there), REFUSE on VNNI (3.55-3.95 vs 2.92-3.25: B's anchor dot shares the
sign's zero-masked copy, E5 pays maskz+vpsadbw+vpaddq per sign; 0 spills) and AVX2 (mask built in registers per call,
8 vpshufb + 16 vpmuludq per block). Overall DEFER as B replacement. Closes fruit U1 (blackboard U9 fruit list, #392).


## D-POF-ANT-0: Position x Order x Law antennas (2026-10-29, branch claude/pof-antennas)

Lab only: `examples/pof_antennas/*`, `tests/pof_antennas.rs` (41 tests, 7 realizations green, 14 disable runs red), report
`.claude/knowledge/pof-antennas-probe.md`. No facade/backend/storage/trait change; #393 untouched. Findings: sharing a
prepared basis wins without sharing a mask (P1 0.79-0.93x on AVX-512); invariant folds need no carry under a rebase and
an equivariant result needs ONE `conjugate_mask` of the result (P2-lazy 6.3 vs 16.4 ns VNNI); `conjugate_mask` itself costs
4.4 ns because its mask->bytes expansion is a scalar `from_fn` (a `mask_blend` expansion is 5.6x faster on AVX-512, 2.5x
slower on AVX2). E2 (sign-routed operand once, anchor narrows it; lowering drops E5's kandq/kandnq, keeps 4 zero-masked
moves) beats E5 on every AVX-512 row and B on v4 (L1 e2e 4.69 vs 5.11 vs 5.63), still 1.10x B on VNNI, 7x worse on AVX2
(per-lane mask_blend). E3 two fused consumers 0.6-0.94x on every tier. A6: Exposure field fold tier-independent
(6.1-8.0 us/field), Morton = row-major at 8 KiB. LAW already lives in mask-risc (ternlog commutativity, per-terminal merge
laws, ExtentUnsupported, row bounds) and WITNESS in OrderedLaneWitness; no new trait.

| # | fruit | size | gate |
|---|---|---|---|
| P1 | `Perm64::conjugate_mask` mask expansion via one masked select on AVX-512, current path on AVX2 | low | perm.rs owner PR; parity on all realizations |
| P2 | E2 as the AVX-512-without-VNNI U9 kernel (joins #393's ADOPT-LAB row) | low | integration owner |
| P3 | AVX2 P1 anomaly: setup+exec 8 ns apart, 42 ns together | low | asm of the combined path |
| P4 | RPR stale cases X1-X9 / #1848 B0 fixture can reuse the A5 scalar oracle | high | lance-graph owners |

## 2026-10-30 — D-BINARY-ABACUS-POLYFILL-0
- PR A #402 (draft): `half_add_mask` / `full_add_mask` in `simd_masking_ops`, re-exported; vectorized `pow2n_from_int` (vsexp 4x, vserf 2.4x on AVX-512); `U32x16` `Shl`/`Shr<Self>` added to AVX2, AVX, NEON, wasm, nightly.
- Lab: `Abacus<BITS>` with transactional refusal in `examples/u9_domino`; cost equal to eager F. PR B and PR C deferred: no consumer, planes already cheap with existing words. Report: `.claude/knowledge/binary-abacus-polyfill-probe.md`.
- Loose end: NEON `simd_exp_f32` has ~47 scalar fcmp/csel (pre-existing, select/compare path); AVX2 mask packing for `select` still lane by lane.

## 2026-10-30 — D-SIMD-MICRO-MACRO-1 step 1: packed microtile oracle (lab only)

- `examples/microtile/` + `tests/microtile.rs`: 128-bit tiles of `5×U24/I24` (+8 metadata
  bits) and `14×U9/I9` (+2 spare), field-isolated add/sub/carry/borrow/signed overflow,
  intra-tile stencil, exact unsigned+signed fold; u128, SoA `U64x8`, widened `U32x16`,
  bit-plane (`full_add_mask`) realizations, all against one unpacked oracle.
- 9 tests green on AVX-512, AVX2, AVX, v2, NEON (qemu), nightly. Disable runs D1–D13 red
  except D6 (redundant mask, removed).
- Cost gate: no single winner. U24x5 → widened for add and fold; U9x14 → packed SoA for
  L2-resident add, bit planes for the fold. u128 alone never wins (not vectorized).
- Found: NEON/wasm `U32x16` lacks `&`, `|`, `-`, `!`, `+=`, `from_slice`, `copy_to_slice`.
  Recorded, not fixed.
- Open: steps 2–4 (KPEA method binding, Thought-0 delta reuse, interlacing). H13 stays
  deferred. Report: `.claude/knowledge/microtile-probe.md`.

### Haiku run log — QUOT8 bench wave (2026-11-11)
- guarded-executor × bench/decide card: 1 run, COUNT bench=54 decide=18 (matched card), 0 wrong, 0 missed.
  Orchestrator regenerated all 18 decisions byte-identical. Result: plan §17 (NO GO, LAB ONLY).

## 2026-11-13: `count_set_at` (D-VAS-R12, gate A)

- Added `ndarray::simd::count_set_at(bits, n_rows, positions) -> Option<u64>`
  in `src/simd_masking_ops.rs`, beside `count_gt_i32_at`: the number of listed
  positions whose bit is set in an LSB-first row mask. A bag: a repeated
  position counts once per occurrence. `None` for a mask whose length is not
  `n_rows.div_ceil(64)` or a position not below `n_rows`. Tail bits are never
  read. A plain loop on every backend; no speed claim, nothing measured.
- Tests committed against a stub first (3 failed), then the body. Disable
  runs, anchors asserted, exit 101 each: row bound, mask length, bit order.
- Parity: group `0x87x` added (25 groups); `native` passes on the default
  config (avx512f=true) and on `config-v3.toml` (avx512f=false). The cross
  arms (neon, wasm, avx, v2, nightly) were not run here.
- Haiku run: `harvest-scout`, call sites of `count_gt_i32_at` / `sum_i32_at`;
  41 hits reported, 6 files; checked against my own grep of src/ and crates/:
  0 wrong, 0 missed.
- Consumer: lance-graph mask-risc `SelFold` (gate B), not started.

## 2026-11-30 — Rust 1.99.0 → 1.100.1 (channel only; `rust-version` floor stays 1.99.0)

Edited: `rust-toolchain.toml` (+ bump log), CI clippy matrix and the four
`dtolnay/rust-toolchain@` steps, both Dockerfiles, CLAUDE.md, README(-DE), the
safe-intrinsic probe header. Kept: `rust-version = "1.99.0"` and CI
`MSRV`/`BLAS_MSRV` (no 1.100-only API used), as lance-graph did for the same bump.

Toolchain leg measured alone first: error-SET diff of
`clippy --workspace --all-targets --keep-going --message-format=short -D warnings`
on 1.99.0 vs 1.100.1, unchanged code. The first 1.100.1 run reported FEWER
errors (10 vs 16): a new `needless_bool` in the library (`blas_compat_1d`,
feature blas) failed `ndarray`, so the targets with baseline errors were never
reached. Fixed in order, each re-measured on both toolchains:

- `needless_bool`: src/linalg/impl_linalg.rs, same truth table.
- `needless_range_loop` ×2, reached once the lib built: examples/u9_abacus,
  examples/u9_domino (`iter_mut().skip(start)` keeps a start past BITS empty).
- `cargo::unused_dependencies` (Cargo's new lint, warn): p64 → fractal removed;
  ndarray-gen / ndarray-rand / ndarray + ron moved to dev-dependencies of
  blas-tests / numeric-tests / serialization-tests.
- rustfmt 1.100 splits macro arguments after a doc comment: 39 sites in
  amx_ops.rs and simd_masking_ops.rs; both rustfmts accept the result.
- Cargo 1.100's new build-dir layout: a bare `--emit=asm` no longer writes next
  to the example / into deps/. codegen-witness.sh and neon-asm-rung3.sh found
  nothing (unchanged neon gate on 1.100.1: exit 2); codec8_asm_diff.sh read a
  STALE .s from the 1.99.0 build. All three now pass `--emit=asm=<path>`.

After the fixes the error sets are identical (16 pre-existing: cesium lib
tests, u64x64 example, blas-tests without a backend; 0 unused-dep warnings).

Gates on 1.100.1:

| gate | result |
|---|---|
| CI rows: clippy `--features approx,serde,rayon` / `--features native` (CI RUSTFLAGS) | exit 0 |
| `fmt --all --check` (1.100.1 and 1.99.0) | exit 0 |
| `test --lib` native (host, avx512f=true) | 2744 passed, 32 ignored |
| `test --lib` v3 | 2693 passed, 31 ignored |
| `test --doc` | 927 passed, 44 ignored |
| masking-parity native (avx512f=true) / native v3 (avx512f=false) | PASS / PASS |
| codegen-witness avx2 (v3) / avx512 (v4) / neon (aarch64) | PASS ×3 (also on 1.99.0) |
| neon-asm-rung3 | PASS, 800 vector / 48 scalar (same on 1.99.0) |
| aarch64 configs pi5 / graviton / apple-m2, `check --lib` | exit 0 (1.100 rejects ABI-altering ARM target features; none of ours do) |
| floor: `cargo +1.99.0 check --workspace --exclude blas-tests --all-targets` | exit 0 |
| safe_intrinsic_probe | unchanged: E0133 on aarch64 / x86-64-v4 without `#[target_feature]`; wasm OK |

Not run here: masking-parity wasm / wasm-scalar / neon-qemu / avx-qemu /
v2-qemu / nightly, the i686 and s390x cross rows (1.100 changes the x86 "Rust"
ABI to use SSE registers where always available).

1.100 abilities, measured as compiling on 1.100.1 and E0658 on 1.99.0:
`Allocator` + `Vec::with_capacity_in` (a 64-byte `Align64` allocator probe
gives a 64-aligned `Vec<f32, Align64>`), `core::mem::DropGuard`,
`Vec::from_fn`, the `!` type. Synergy notes and the probe plan are in the
PR body; nothing adopts them yet (`rust-version` would move to 1.100).

Loose ends: `OwnedRepr` is a plain `Vec<A>`, so `f32` arrays are 4-byte
aligned while every SIMD backend uses unaligned loads (0 aligned load/store
intrinsics in src/). An aligned-allocator `OwnedRepr` is the candidate; it
needs a split-load benchmark first, never a claim.

## 2026-12-29 — `hpc::evidence`: a learner has to beat its rival before it is adopted (branch claude/evidence)

- `src/hpc/evidence.rs`. `commit → observe → Ledger → Verdict → NarsTruth`; the order is enforced by the types. Exact sign-flip test up to 20 groups, drawn patterns above, Holm, points and ranges, abstention.
- Copied groups are refused. Groups whose rival loss spreads less than 5 % count as one observation and never lead to adoption; the 5 % is a working choice.
- Same p-values as the EXO-667 scorer on the violin laboratory's export (0.759765625 and 0.00048828125).
- Knows no model format. `lance-graph-onnx` sits above ndarray, so an ONNX learner hands in its numbers from there.

## 2026-12-26 — `simd::Einsum`: f32 Einstein summation, rounded once (branch ccr-a86d1f2f-015t11)

- `src/hpc/einsum_f32.rs`. Operands become strided views over one list of axes (diagonal = added strides); a contraction runs on the `gemm_f32_wide` kernel. A copy is made only where a group's axes are not evenly spaced. With three or more operands the intermediates are f64.
- Donor: equation syntax and left-to-right order from Burn's `burn-einsum`. Its execution (permute, reshape, matmul, permute per step) was not taken.
- The gemm kernel is generic over f32/f64. Doing only that made it 2 to 9 % slower, because every element type got its own copy of the inner loop. The loop is now one non-generic `kernel` (`#[inline(never)]`), at the old speed within noise.
- Measured on an AVX-512 host: `bhqd,bhkd->bhqk` costs the same as `matmul_f32_batched_wide` on a transposed operand. Swapping the factors for a narrow result was slower for 1 to 9 columns, so it is not done.
- Loose end: `bi,bi->b` runs one dot product at a time and does not vectorize over `b`.

## 2026-12-29 — `hpc::audio::bowed`: bowed violin preset, phrasing, self-listening player (branch claude/bowed-violin-preset)

- `src/hpc/audio/bowed/`. A `Phrase` (detache, legato, staccato, spiccato, martele, tremolo, trill, five arpeggio patterns) becomes 1 kHz `BowFrame`s, then sound: travelling-wave string at 192 kHz, exact stick/slip, 131 body resonances coupled both ways, f-holes, golden-ratio rotation of the resonances. `F64x8` only, no `unsafe`, no new dependency.
- Donor: the C and Python study for Linear EXO-667. Without noise the port differs from the C program by -55 to -60 dB; a 64-sample fixture guards it. About 21x real time on an AVX-512 host.
- Three listening loops: finger correction inside long notes, memory between takes, steering of the whole hand towards a wanted feeling. The player finds out by trying which movement changes which axis; it is not told.
- `transcribe` writes down one voice at a time (pitch, timing, slurs, staccato, tremolo, vibrato).
- Measured: the approved light hand (about 0.6 N) reaches one slip per period on 1 of 128 notes, a 3.3 times heavier arm on 83 of 128. The light hand stays the default because it was approved by ear; `NoteMemory::full_tone()` is the other one.
- Loose ends: one string at a time (no double stops, no plucking); `feel` cannot reliably move warmth or clarity on this instrument and says so in `Feeling::reach`; practising by ear alone does not find the full tone; `transcribe` is tested on synthetic voices only, never on a real recording.
- Added after listening: `NoteMemory::confident()` (quicker turns, opening strokes, weight in step with speed; about three of four notes at one slip per period) and `Phrase::shaped(soft, loud, drama)`, a loudness curve read off the notes. Range pp to ff measured over six notes: 19 dB, against 9 dB for `full_tone`.
- Pressure against bow speed lowered by 18 % in `confident`, split between less force and more speed: less force alone cost full tones (192 to 154 of 256). `ViolinPreset::with_rosin(0.82)` with it lowers non-repeating sound above 2 kHz by 16 % and keeps 195 of 256.
- `ArmCurve` / `Player::feel_out_string`: the player learns by ear and by touch how the arm follows string length. Two players agree: unchanged up to about B4, then less weight, down to 0.38 of it at D#6; bow speed stays about the same, so speed per weight rises 2.6 times. On fresh players at D6: rough 0.066 to 0.026, fullness 0.72 to 0.96, notes at one slip per period 1.00 to 0.90. `Player::confident` carries the curve at half strength: over whole phrases (6 players) that keeps the grip (climbing line 87 of 96 full notes against 90, rough 0.0433 to 0.0360), the full curve does not (70 of 96). `HeardNote::hollow` now also looks for three and four slips per period.
- `Grip::Yield`, now used by `Player::confident`: pressure measured as `force * (sticking - sliding friction) * contact / (2 * string * speed)`. In a scan over pitch (E5 to D6), string weight, contact point and force, one slip per period sets in between about 0.2 and 0.35 of it in most rows. Push to twice the settled value until the string has flowed for six periods, then ease off. Against the fixed weight with the length curve, notes above D#5 carry 6 dB less non-repeating sound (8 players), 3 dB of it from the grip and strings, 3 dB from capping the hair rubbing, which had grown with force.
- Fixed: the string was 3.6 samples (at 192 kHz) too short, so high notes were 20 to 40 cents sharp. `BowFrame::string` sets the wave impedance; G, D, A, E use rounded assumed values.
- After listening (glides, bounced notes like a brushed pizzicato): the finger now lands in 3 ms while the bow turns, and the ear's finger correction is dropped with the old finger instead of sliding into the next note. Time without a clear pitch per change fell from 38 to 22 ms in legato and from 32 to 23 ms in detache (16 ms window). With `Grip::Yield`, spiccato falls onto the string already moving, with twice the pull; staccato and martele start faster.
