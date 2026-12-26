# D-CODEC9-CLOSURE-0: arithmetic closure over U8 magnitude × polarity

READ BY: savant-architect, vector-synthesis, simd-savant, anyone adding arithmetic over Codec9 / DR512 lanes.

Status: research result, 2026-12-05, Linear EXO-535. Base master 2d730df. Shipped, all in `abakus::pm`, no new SIMD primitive: the polarity laws (`lift_odd`, `lift_even`, `lift_xor`, and the order law `cmp_pm`) and the operations over them (`mul_pm`, `div_pm`, `div_const_pm`, `rem_pm`, `min_pm`, `max_pm`, `clamp_pm`, `abs_pm`, `relu_pm`, `square_pm`, `shr_pm`, `avg_pm`, `sum_pm`). The one remaining gap is the element-wise multiply-accumulate, which needs a u16 → i32 widening word (open item 1).

> ⊘ **Status superseded 2026-12-25.** The multiply-accumulate gap closed with `PmMac` (#446, Section 12) and needed no backend word. `div_pm` k = 1 and `rem_pm` now read their magic from one u16 table per lane through `U8x64::lookup_u16` (#456, Section 15). Section 16 classifies every widening sequence against the existing primitives; one gap remains, terminal requantization, and it is parked (Section 11, item 9).

## Section 1: Principle

- U8 provides magnitude arithmetic.
- The polarity plane (XOR, AND, OR) provides sign composition.
- Mask algebra provides conditional routing.
- Abakus (`hpc::abakus::pm`) provides exact carry and accumulation contracts.
- Codec9 (`hpc::codec9`) provides representation, calibration, rounding and the never-touched code.
- LUT9 (`simd::lut9`, `src/simd_stride.rs:87`) provides odd (sign-preserving) magnitude functions.

Two contracts share the 8+1 bits and are never mixed: Arithmetic511 (Codec9: 511 values, P=0,M=0 never touched) and Codebook512 (TurboVec9: 512 centroid IDs, every ID valid; an ID is never read as a signed magnitude). Everything in this doc is Arithmetic511. See `.claude/knowledge/turbovec9-u9-head-to-head.md` § "What this means for TurboVec-U9".

## Section 2: Polarity laws, not per-op functions

Every native U8 kernel lifts to P × M through ONE polarity law. The kernel computes magnitudes only and never sees a sign. The laws live in `src/hpc/abakus/pm.rs`:

- additive: `add_pm` / `sub_pm` / `neg_pm` (existing).
- odd: `lift_odd(x, mag)`. Sign-preserving unary kernel. P is kept. Never touched stays never touched, whatever the kernel wrote. Touched → 0 becomes +0. This is LUT9's presence rule for any kernel; `lift_odd` is bit-identical to `simd::lut9` for random odd tables (tested).
- even: `lift_even(x, mag)`. P = touched.
- xor: `lift_xor(a, b, lo, hi)`. Binary multiplicative kernel with exact 16-bit result `hi·256+lo`. P = ¬(P_a ⊕ P_b) on both-touched. Never touched absorbs. Zero → +0. A result above 255 is a carry lane, exact in the byte planes. Precondition (documented, `debug_assert`): the kernel writes 0 where either input is never touched. This holds for every multiplicative kernel, because the never-touched code is a zero magnitude.
- order: `cmp_pm` → `PmOrder { lt, le, eq, ge, gt, comparable }`. Sign-magnitude orders like an IEEE float: positives by magnitude, negatives REVERSED (larger magnitude is smaller), every negative below `+0`. Comparing raw codewords as unsigned numbers orders the negatives backwards. There is no `-0` value (that code is never touched), so `+0` is the only zero. Never touched is unordered (NaN-like): all relations false, `comparable` says which lanes were compared. `min_pm`/`max_pm` ignore never touched (IEEE `minimumNumber`/`maximumNumber`); `clamp_pm` keeps a never-touched `x` never touched (a bound is not a value for `x`).

Rounding everywhere (div, shr, avg, div_const) is read from Codec8's own `div_round` (what it returns for 1/2 and 3/2), so TiesAway, TiesEven and Floor mean exactly what Codec8 means. On a magnitude Floor is truncation toward zero. A zero result is always `+0`: `mean(-1, +0) = -0.5` is `-1` under TiesAway and `+0` under TiesEven and Floor, never the never-touched code.

`mul_pm` is `lift_xor` over `U16x32` widen + `mullo`.

`div_pm<R: Rounding>(a, b, k)` is `lift_xor` over Codec8's existing u8 division contract `Rounding::div_round(M_a·k, M_b)` (`src/hpc/codec8.rs:209`).

- k is in 1..=257. It is the numerator scale; the result is at scale s_a/(s_b·k).
- Division by valid +0 is reported in its own `by_zero` mask.
- Refused lanes hold +0 bytes, never the never-touched code.
- Never touched takes precedence over a zero divisor.
- TiesAway / TiesEven on the magnitude equal signed rounding (both are symmetric).
- Floor on the magnitude is TRUNCATION TOWARD ZERO of the signed quotient (-7/2 = -3), not signed floor.

## Section 3: Closure matrix

Columns: op | status | realization (existing words) | never-touched | zero | range / carry | notes.

| op | status | realization | never-touched | zero | range / carry | notes |
|---|---|---|---|---|---|---|
| NEG | EXISTS | `neg_pm`: `P ^= (M != 0)` | fixed point | +0 stays +0, -0 never produced | ±255 | — |
| ADD | EXISTS | `add_pm`: saturating_add / max-min diff + `mask_blend` | identity | touched zero → +0 | carry mask where exact \|sum\| > 255; byte saturated | `PmSum::lane` reports `Escaped` |
| SUB | EXISTS | `sub_pm = add_pm(a, neg_pm(b))` | identity | as ADD | as ADD | no separate subtractor |
| MUL | NEW (this PR) | `mul_pm`: `U16x32::from_u8x64_lo/hi` + `mullo` + `shr/shl` + `pack_saturate_u8` + U8x64 masks | ABSORBS | touched zero product → +0 | exact always (max 65 025 fits u16); kept as two byte planes `(lo, hi)`; carry mask where \|p\| > 255 | polarity ¬(P_a ⊕ P_b) |
| SQUARE | BUILT (`square_pm`) | `mul_pm(x, x)` | absorbs | +0 | exact, max 65 025 | positive by construction |
| ABS | BUILT (`abs_pm`) | magnitude unchanged, `pos = touched(x)` | fixed point | +0 | ±255 | one OR; not worth a function |
| ReLU | BUILT (`relu_pm`) | negative lanes → `mag = mask_blend(neg, mag, 0)`, `pos \|= neg` where neg = `!pos & touched` | fixed point | negative → +0 | 0..255 | — |
| CMP (lt/le/eq/ge/gt) | BUILT (`cmp_pm`) | over masks: both positive: M_a < M_b; both negative: M_a > M_b; mixed: by polarity; +0 sits between -1 and +1 | undefined: report a separate "comparable" mask = touched(a) & touched(b) | +0 is the only zero | — | the order key is (P, P ? M : 255-M); no new primitive needed |
| MIN/MAX | BUILT (`min_pm`, `max_pm`) via CMP + `mask_blend` + pos select | ignored (IEEE minimumNumber/maximumNumber) | — | — | — | — |
| CLAMP | BUILT (`clamp_pm`) via MIN/MAX | x never touched stays never touched | — | — | — | — |
| DIV (variable d) | BUILT (`div_pm`) | `lift_xor` over Codec8 `Rounding::div_round(M_a·k, M_b)`, k in 1..=257 | absorbs | d = +0 goes to a separate `by_zero` mask; refused lanes hold +0 bytes, never the never-touched code | exact 16-bit result per `lift_xor`; result at scale s_a/(s_b·k) | polarity ¬(P_a ⊕ P_b); per-lane u128 division in the reused contract (see Section 6) |
| DIV (constant d) | BUILT (`div_const_pm::<R>`), equal to `div_pm::<R>(·,·,1)` for every d, sign and mode (tested) | `U16x32::mul_high` by `ceil(2^16/d)`; d = 1 is the identity | absorbs | — | exact floor for every n < 256 and 2 ≤ d ≤ 255 (exhaustive check, all 65 280 cases) | equals `div_pm::<Floor>(·,·,1)`; would be the vector realization for k = 1. NOT exact for 16-bit products (4 284 026 failures over n ≤ 65 025), so requantizing a product needs its own magic/shift |
| REM | BUILT (`rem_pm`) | truncating: the remainder takes the dividend's polarity, as Rust `%` | — | — | — | — |
| MUL_ADD element-wise `acc[i] += a[i]*b[i]` | BUILT (`PmMac`, `PmMacWide`; 2026-12-05, Section 12) | u8×u8 products widened to u32 by reading the same register as u16 then u32 lanes (no convert, no shuffle, no byte planes); polarity routed in U8 into unsigned positive/negative stripes | absorbs in the product, identity in the sum | touched zero → +0 | exact; `MAC_STEPS` = 66 051 steps per `PmMac` with no width check; `PmMacWide` flushes to i64 | scale witness at construction / merge |
| MUL_ADD horizontal (weighted dot) | EXISTS | `I32x16::dot4_u8_i8_add_masked` twice (pos/neg plane) for \|w\| ≤ 127 or w = -128; "B scan" (low7/top split, 4 masked byte-dots) for full ±255 × ±255, `examples/u9_head_to_head/kernels.rs` | caller reads the plane; P=0,M=0 contributes 0 | — | 16 448 calls per i32 accumulator before wrap | measured in turbovec9-u9-head-to-head.md |
| REDUCE (sum) | BUILT (`sum_pm`, exact i32 via `sum_bytes_u64` of the positive and negative parts) | masked byte-dot with weight 1, or positive/negative tallies | — | — | — | — |
| LUT9 (odd f) | EXISTS | `simd::lut9` | preserved | nonzero → 0 becomes +0 | 0..255 | table[0] must be 0 |
| even f (\|x\|-like, x²-like) | COMPOSABLE | `lut_u8` on magnitude, `pos = touched` | preserved | +0 | — | built as the law `lift_even` |
| rectifying f | COMPOSABLE | `lut_u8` + ReLU mask | — | — | — | — |
| general asymmetric f | DEFERRED | two `lut_u8` tables blended by the plane, plus an output sign table: a 512-entry function; only if a consumer needs one | — | — | — | refuse a general 512-entry LUT until measured need |

## Section 4: The native U8 surface × sign

| U8 kernel(s) | law | P×M result | status |
|---|---|---|---|
| `saturating_add`, `saturating_sub`, `simd_max/min` (as difference) | additive | `add_pm`/`sub_pm`/`neg_pm` | exists |
| `U16x32` widen + `mullo` (U8 `Mul` wraps → refused) | xor | `mul_pm` | new |
| Codec8 `Rounding::div_round` (no vector integer division exists) | xor | `div_pm` | new |
| `U16x32::mul_high` by ⌈2¹⁶/d⌉ + `mullo` remainder, constant d | xor | `div_const_pm::<R>` = `div_pm::<R>(·,·,1)` | built |
| `pairwise_avg` | additive | `avg_pm::<R>`: same sign `pairwise_avg(ma, mb)`, opposite `pairwise_avg(hi − lo, 0)`, then the dropped half rounded by R; never carries | built |
| `shr_epi16`/`shl_epi16` (+ byte mask), `lut_u8`, `low/high_nibbles` | odd | `lift_odd`; `shr_pm::<R>` for `x / 2^s` rounded by R; shl is `mul_pm` by `+2^s` | built |
| `lut_u8` with an even function | even | `lift_even` | law built |
| `cmpeq_mask`, `cmpgt_mask`, `simd_min/max`, `reduce_min/max` | order | `cmp_pm`, `min_pm`, `max_pm`, `clamp_pm`; never touched → `comparable` mask | built (argmax not built) |
| `sum_bytes_u64` (`reduce_sum` wraps u8 → refused) | additive fold | `sum_pm`: Σ positive part − Σ negative part, exact | built |
| `mask_blend`, `movemask` | routing | used by every law | — |
| `shuffle/permute_bytes`, `unpack_*`, `nibble_popcount_lut` | none (byte moves) | would need the P bit moved identically; no bit-permute word | refused as arithmetic |
| wrapping `Add`/`Sub`/`Mul`, bitwise ops on magnitudes | none | not exact / not numeric over signed values | refused |

Note: `U8x32` exists only on x86_64 builds (`src/simd.rs:392-402`). `U8x64` exists on every backend, so `Pm` stays on `U8x64`. A `Pm32` on `U8x32` would duplicate it and is refused.

## Section 5: mul_pm / div_pm contract and evidence

- Source: `src/hpc/abakus/pm.rs` (`lift_odd`, `lift_even`, `lift_xor`, `mul_pm`, `PmProduct`, `PmWide`, `div_pm`, `PmQuotient`), branch `claude/codec9-closure-mul-pm`.
- Never touched absorbs (contrast with `add_pm`, where it is the identity). Reason: `add_pm` over `mul_pm` then sums only lanes where both sides hold a value; a missing side contributes nothing. The never-touched code is a zero magnitude, so its product is already zero; only the polarity reads presence.
- `PmProduct::lane` → `PmLane` (`Escaped` on carry).
- `wide` → `PmWide::Exact(i32)`, including carry lanes.
- `into_byte_planes` → `(lo, hi, pos)`: exact 16-bit magnitude as two byte planes; `hi` ≠ 0 exactly on carry lanes. This is the "nested magnitude byte planes" geometry E of `adaptive-pm-width-slice-seal-research-prompt.md`, for one multiply.

Oracle: `tests/mul_pm.rs` has 8 tests.

1. mul over all 512 × 512 codeword pairs against an independent `Option<i32>` product; carry count = 4 × #{(x,y) ∈ 1..255² : xy > 255}; +0 from negative·zero asserted.
2. absorb and +0 cases.
3. exactness.
4. `div_pm` over 512² × {TiesAway, TiesEven, Floor} × k ∈ {1, 255, 257} against an independent f64 signed oracle (exact here).
5. Floor vs ties cases.
6. `lift_odd` == `lut9` for 8 random odd tables.
7. `lift_odd` over halving (= i32 truncating `/2`) and over a kernel writing non-zero on never touched.
8. `lift_even` = |x|.

Backends: green on AVX-512 (host), AVX2 (`.cargo/config-v3.toml`), AVX (qemu SandyBridge), x86-64-v2 / scalar (qemu Nehalem), NEON (qemu aarch64), via `TEST=mul_pm scripts/add-pm-backends.sh <arm>`. wasm and nightly not run.

Disable runs, each red:

| id | disabled |
|---|---|
| D1 | XOR polarity (instead of ¬XOR) |
| D2 | zero normalization |
| D3 | carry ignored |
| D4 | absorb → identity |
| D5 | `by_zero` not reported |
| D6 | `lift_odd` writes kernel output on never touched |
| D7 | `lift_odd` has no +0 canonicalization |
| D8 | `lift_even` keeps sign |

## Section 6: Measurements

`cargo run --release --features std --example add_pm`, one Xeon (AVX-512 BW, VNNI), 4096 blocks per operand (L2-resident), magnitudes uniform 0..159 (most products carry), best of 50, two passes, after the `lift_xor` precondition change.

| arm | AVX-512 (native) | AVX2 (config-v3) |
|---|---|---|
| mul_pm | 12.6 – 14.8 ns / 64 lanes | 12.0 – 17.2 |
| mul magnitude work only (whole high plane kept observable) | 3.8 – 4.2 | 7.5 – 8.7 |
| mul decode → i32 → encode (scalar) | 671 – 687 | 595 – 656 |
| div_pm (TiesEven, k = 1, per-position u128 div_round) | 558 – 630 | 551 |
| add_pm (reference) | 12.9 – 13.9 | 51.0 – 52.7 |

Notes:

- The magnitude-only arm first passed only one byte of the high plane through `black_box`, so part of its work could be dropped; the row above is re-measured with the whole plane kept (earlier: 3.2 – 3.4 / 12.2 – 14.7).
- `div_pm` cost is the per-lane u128 division in the reused contract. The vector candidate for k = 1 is `mul_high` by a per-divisor magic plus a remainder test for ties. Not built, not measured.
- Timing noise between passes is about 20%; best-of-50 per pass.
- Carry density was not varied.
- The scalar decode baseline is not an equal-semantics SIMD signed baseline; the ratio is not a claim against a vectorized signed path.
- NEON timing not measured (qemu only).

## Section 7: Division and scale

For calibrated values x = s_a·M_a, y = s_b·M_b the quotient has scale s_a/s_b. The quotient of stored magnitudes is the result only at that scale.

- A division therefore needs a declared output scale and rounding. `div_pm` takes the rounding from Codec8's `Rounding` and the numerator scale k from the caller (result at scale s_a/(s_b·k)).
- Codec8 already notes (`codec8.rs:741`, `division_and_reciprocal_disagree_at_a_tie`) that a precomputed reciprocal changes codes at half-ties. A prepared reciprocal is only acceptable where the contract says floor (integer) quotient, not nearest.
- Floor on the magnitude is truncation toward zero of the signed quotient, not signed floor.
- Division by valid +0 is a refusal mask. It must never produce the never-touched code.
- No 256×256 division table: not measured, and the constant-divisor path is exact without one.
- REM is deferred. Convention to declare: truncation, remainder takes the dividend's polarity.

## Section 8: Accumulation width (adaptive integer ADD_MUL)

Facts:

- A product is at most 65 025.
- i32 holds 33 025 worst-case element-wise products.
- The masked byte-dot accumulator holds 16 448 calls.

Recommendation: a bound-certified fixed width chosen once per fold from (dot length × max |product|). No per-value dispatch, no dynamic integer type.

Sparse carry escalation (`mul_pm` byte planes, `add_pm` carry masks) was the candidate alternative where most lanes do not carry. Measured 2026-12-05 (Section 14): it has **no crossover**. The dense widened fold wins at every density, including zero carries. REFUSED for sum folds.

**NNUE (EXO-536 data, stockfish-rs#34, net nn-1b6a82263149, measured by that session):** every affine i8 weight is in ±127 (no -128), every affine input activation in 0..127, dot lengths 1024 / 62 / 32, observed fc_0 outputs need 18 bits plus sign. Verdicts:

- REFUSED: a P×M weight form for fc_0/fc_1/fc_2. The existing u8 × i8 → i32 dot is already exact; a sign plane over |w| ≤ 127 equals the i8 two's complement and adds nothing exact.
- REFUSED: P×M for the HalfKA feature transformer: |w| reaches 1294, outside a u8 magnitude. The i16 wrapping accumulator is the format's contract.
- Width: fc_0 worst case is 1024·127·127 + |b| ≈ 2^24, so i32 is certified once per fold. An i16 accumulator with escape would escape on a large share of outputs (18-bit observed range); not measured, and no case for it.
- Their transform `clamp(a)·clamp(b) / 512` is an unsigned u8 × u8 product: the same widen + `mullo` magnitude kernel as `mul_pm`, with no polarity.

Existing Abakus column counters (`u9-abacus-probe.md`) cover bit-plane tallies, not this.

## Section 9: TurboVec-U9: audit, no new code

- Arithmetic511 vs Codebook512 is preserved. Nothing in this PR reads a TurboVec ID as a signed magnitude; `Pm` is Arithmetic511 only.
- Standalone fork AdaWorldAPI/turbovec @ 4be433d (2026-10-29): features `bench-internals`, `mask-skip-counter`, `turbovec9-lab` (isolated 9-bit Lloyd-Max probe, `codebook.rs:72`). No `ndarray-simd` feature.
- LG bridge `lance-graph/crates/lance-graph-turbovec` (lance-graph @ 4fe027f): `Cargo.toml:31` requests `features = ["ndarray-simd"]`; `src/lib.rs:116-117` calls `reconstruct_db_i8_transposed` / `search_polyfill_with_db`, which the fork no longer has. `cargo metadata --manifest-path crates/lance-graph-turbovec/Cargo.toml` fails: "turbovec does not have that feature". This confirms #1847's W5 "stale bridge" first-hand. The repair is a lance-graph compatibility PR (W5), not ndarray work, and blocks nothing here.
- Relation to this work: the B scan (`u9_head_to_head`) is the horizontal ±255×±255 dot; `mul_pm` is the element-wise product. Neither says anything about recall. Retrieval recall and arithmetic exactness stay separate criteria (head-to-head § "What this means for TurboVec-U9": SM9 46.0 dB vs Lloyd-Max IDs 49.9 dB, probe-local).
- ~~Open fruit (blackboard U6): migrate the B scan's `bits_as_i8` stand-in to `reinterpret_as_i8(ReinterpretBits)`.~~ DONE 2026-12-05: the stand-in is deleted; both probes still pass their oracle asserts. L1 timing is unchanged within noise (B scan 3.45 → 3.19–3.56 ns/64 on AVX-512); the streamed rows vary 3–14 ns between passes of identical code and support no claim.

## Section 10: Second pass (2026-12-05): order law and the rest

Tests: `tests/mul_pm.rs` now has 17 tests, each against an independent oracle (i32 arithmetic, or an f64 rational with the stated signed rounding, exact at these sizes):

- `cmp_pm` over all 512² pairs (lt/le/eq/ge/gt/comparable vs i32 order; negative pairs exercised).
- `min_pm`/`max_pm` over all pairs vs minimumNumber/maximumNumber.
- `clamp_pm`: every x × a 31 × 31 grid of bounds.
- `abs_pm`, `relu_pm`, `square_pm` over every codeword.
- `shr_pm` for s = 0..=8 × three modes.
- `avg_pm` over all pairs × three modes, including that -0.5 goes to -1 under TiesAway and to +0 otherwise.
- `rem_pm` over all pairs vs Rust `%`.
- `div_const_pm` vs `div_pm` for all 256 divisors × both signs × three modes. This caught a real defect before commit: the divisor `(0, negative)` is the never-touched code and must absorb, not report division by zero.
- `sum_pm` on 2000 random blocks, plus 64 × +255 (no u8 wrap).

Green on AVX-512 (host), AVX2, AVX (qemu), x86-64-v2 scalar (qemu), NEON (qemu), wasm-simd128 and wasm-scalar (node).

Disable runs, each red:

| id | disabled |
|---|---|
| E1 | negative flip removed (negatives ordered by raw magnitude) |
| E2 | never touched made comparable |
| E3 | max takes no value over never touched |
| E4 | clamp lets a bound fabricate a value |
| E5 | avg has no +0 canonicalization (-0.5 becomes never touched) |
| E6 | TiesEven parity ignored |
| E7 | shr keeps bits from the neighbouring byte |
| E8 | div_const tie test off |
| E9 | rem takes the xor sign |
| E10 | sum adds negatives |

Timing, ns per 64 lanes, same host and setup as Section 6, two passes each:

| op | AVX-512 | AVX2 |
|---|---|---|
| `cmp_pm` | 12.7 | 6.7 – 10.6 |
| `max_pm` | 13.9 – 14.1 | 8.3 – 12.3 |
| `shr_pm` (s = 3) | 14.1 – 14.4 | 29.4 – 30.6 |
| `avg_pm` | 24.2 – 24.7 | 62.7 – 104.8 |
| `div_const_pm` (d = -7) | 13.9 – 14.2 | 15.8 – 23.0 |
| `rem_pm` (per-position `%`) | 163 – 165 | 130 – 157 |
| `div_pm` (per-position u128 `div_round`) | 561 – 595 | 551 – 569 |

`div_const_pm` is about 40× faster than `div_pm` for the same results. `avg_pm` on AVX2 is the outlier; the array-backed AVX2 `U8x64` (facet-stride burn-down list) is the likely cause and was not profiled.

## Section 11: Open items

1. ~~u16 → i32 widening word for the element-wise exact MAC~~ DONE 2026-12-05 (Section 12): no backend word was needed; three same-width reinterprets in `src/simd.rs` suffice.
2. ~~Vector `rem` and a vector `div_pm` for variable divisors~~ DONE 2026-12-05 (Section 13).
3. `argmax`/`argmin` over a block.
4. ~~B-scan migration to `ReinterpretBits` (blackboard U6)~~ DONE 2026-12-05 (Section 9).
5. ~~Carry-density sweep and an equal-semantics SIMD signed baseline~~ DONE 2026-12-05 (Section 14): no crossover; dense wins.
6. `avg_pm` on AVX2.
7. NEON/wasm timing on hardware (correctness only so far).
8. LG bridge W5 (lance-graph).
9. Terminal requantization of a `PmMacSum` back to P×M U8 under a declared rounding, with an exact saturation mask (Section 16). PARKED: one example-level consumer reads `PmMacSum`, and none writes a result back into Codec9 lanes. Defining it changes a public contract.
10. ~~LUT9 u8-gather arm: measured on AVX-512 only; AVX2 build and the table-padding decision (per-call padded copy vs a padded table type) are open (Section 15).~~ DONE by #470 (Section 15): built and measured on AVX-512 and AVX2; padded table type `LookupU8`, with a plain `[u8; 256]` still accepted.

## Section 12: ADD_MUL (2026-12-05, after #445)

**Widening without byte planes.** `src/simd.rs` adds three same-width bit reinterprets in the `ReinterpretBits` pattern: one generic body each, so every backend gets them with no `src/simd_{arch}.rs` edit. They are `U8x64 → U16x32`, `U16x32 → U32x16` and `U32x16 → I32x16`.
- Reading the magnitudes as `u16` lanes, the even bytes are `v.shl(8).shr(8)` and the odd bytes `v.shr(8)`. Both multiply in place with `mullo`, exact up to 65 025.
- Reading each `u16` product register as `u32` lanes gives its low and high halves as `(x << 16) >> 16` and `x >> 16`.
- The four results are four `U32x16` stripes holding lanes `4j + {0, 2, 1, 3}` on little-endian (`{3, 1, 2, 0}` on big-endian). The stripe-to-lane map is applied once, at `finish`.
- No convert instruction, no shuffle, and no `PmProduct` byte planes are materialized.

**Three folds, distinguished.**
- Element-wise ADD_MUL (`acc[i] += a[i] · b[i]` over steps): `PmMac`, `PmMacWide`.
- Vertical weighted fold (`Σ_k w_k · x_k`, a scalar weight per step): the same `PmMac`, with the weight block splatted.
- Horizontal dot (`Σ_i a[i] · b[i]` within a fold): `PmMacSum::total`. For weights within ±127 (or -128), the existing `I32x16::dot4_u8_i8_add_masked` pair remains the faster path; for full ±255 × ±255 the "B scan" of `turbovec9-u9-head-to-head.md` applies.

**Contract.**
- Never touched absorbs in the product (xor law) and is the identity in the sum (additive law). A lane is touched when at least one of its products was, and a touched lane that sums to zero is `+0`.
- Scale: every product accumulated must share `s_a · s_b`. `PmMac::new(scale)` records it; `add_mul_scaled` and `merge` check it; plain `add_mul` trusts the caller.
- Bound: `MAC_STEPS = ⌊(2³² − 1) / 65 025⌋ = 66 051` steps per `PmMac`, proven, so there is no width test per step. `fold` checks the bound once per call. `PmMacWide` is for unbounded folds: one counter compare per step, and a cold flush into i64 every `MAC_STEPS`. Escalation is the unbounded alternative, never a cost on the bounded path.
- Cancellation: positive and negative accumulate apart, and the signed value is formed in i64 at `finish`. So cancellation is exact after either side passes i32 (tested: 33 026 × 65 025 positive, then 33 025 negative), and in `PmMacWide` after either side passes u32.

**Four strategies measured** (`examples/add_mul`, 4096 steps of 64 lanes, uniform magnitudes, best of 30, ns per step; every arm equals a scalar i64 oracle before it is timed):

| strategy | AVX-512 | AVX2 | bound | note |
|---|---|---|---|---|
| A signed I32, sign as `(x ^ m) − m` | 6.2 – 6.4 | 16.0 – 21.5 | 33 025 steps | exact only while every partial sum fits i32 |
| B `PmMac`, positive/negative u32 | 6.6 – 6.9 | 20.0 – 21.9 | 66 051 steps | the library form |
| C u32 magnitude × polarity, running | 12.7 | 71.8 – 84.4 | 2³¹ magnitude | a compare/flip per step |
| D Abakus positional byte-plane tallies | 10.7 | 27.7 – 29.5 | 257 steps per u16 tally | materializes `mul_pm` planes |
| E scalar decode → i64 | 42.7 – 44.2 | 568 – 611 | — | baseline |

A is 5 – 20 % faster than B. B has twice the bound, needs no sign mask, and forms its result in i64. C and D were exact but slower. 50 % never-touched lanes changed nothing material.

**Cold-prepared reciprocal (`PmDivisor`).**
- Measured: no faster than `div_const_pm` with a divisor known only at run time (24 – 29 ns vs 26 – 29 on AVX-512; 31 – 36 vs 32 on AVX2).
- The setup is one integer division and a few splats per call. The ~2× gain (12 ns) comes from a divisor known at compile time, which folds into either form.
- `PmDivisor` stays as the prepared form; its docs say it is not faster.

**Evidence.**
- `tests/add_mul_pm.rs`, 12 tests against i128 oracles:
  - every codeword pair accumulated in every lane;
  - the stripe-to-lane map;
  - untouched vs zero;
  - the exact `MAC_STEPS` boundary;
  - refusal past the bound;
  - cancellation past i32;
  - one-sided and cancelling sums past u32 in `PmMacWide`;
  - merge vs sequential;
  - scale refusals;
  - the prepared divisor vs `div_pm` over every codeword.
- Green on AVX-512, AVX2, AVX, x86-64-v2 scalar, NEON, and wasm / wasm-scalar (the 3 `should_panic` tests are ignored there; wasm aborts on panic).
- Disables F1–F8, each red: routing off, wrong stripe map, low half not isolated, never touched made present, no flush, scale unchecked, fold bound unchecked, reciprocal rounded down.
- F5 was green at first: in the cancelling case both u32 stripes wrapped exactly once and cancelled modulo 2³². The one-sided test was added because of that.

## Section 13: Vector division for variable divisors (2026-12-05)

`div_pm` and `rem_pm` were a per-lane scalar `u128` loop. Two exact vector paths replace it; the tests are unchanged (512² × three roundings × k ∈ {1, 255, 257}, all eight realizations green, nightly included).

- **k = 1 and `rem_pm`: magic table, the simd_stride shape.** Each lane's `⌈2^16 / d⌉` is one read of a 256-entry byte table at the position the divisor already holds (`simd::lut_u8`, two tables for the low and high byte). Then it runs the same `mul_high`, remainder and rounding as `PmDivisor`, now one shared function (`magic_divrem`). `d = 1` is the dividend itself, and `d = 0` reads magic 0.
- **k > 1: f32 floor quotient.** The numerator `a·k` is at most 65 535, so a u8 magic does not apply.
  - `floor(n / d)` in f32 is exact: a non-integer quotient is at least 1/255 from the next integer, and half an ulp below 2^16 is 1/512.
  - The remainder `n − q·d` (< 2^24) and the rounding stay in f32. The rounding uses floors of `(2r − d + 512) / 512`, both exact.
  - On `U32x16` it uses only shift and add: AVX2 has no `Mul` there and NEON has no `Sub`.
- **Backend change:** AVX2 `I32x16::cast_f32` is now two `vcvtdq2ps` instead of a scalar loop. Same result as `as f32` for every `i32`. `cast_i32` was left alone: `vcvttps` gives `i32::MIN` out of range where the scalar loop saturates, and changing that is a separate decision.
- Disables, each red: rounding mode (×3), floor vs round, k ignored, rem from the quotient, d = 1 blend, magic high byte, magic floor vs ceil, rem zero-divisor mask, table-path rounding.

Timing (ns per 64 lanes, best of 50, two passes; AVX-512 = default config on an avx512bw Xeon, AVX2 = `.cargo/config-v3.toml`):

| arm | AVX-512 | AVX2 |
|---|---|---|
| before: scalar `div_pm` | 558–630 | 551–569 |
| `div_pm` k = 1, magic table | 74–81 | 71.5 |
| `div_pm` k = 257, f32 | 53 | 195 |
| before: scalar `rem_pm` | ~164 | 130–157 |
| `rem_pm`, magic table | 112 | 57.5 |
| `rem_pm` via the f32 path (measured, not kept) | 38–41 | 168 |
| `div_const_pm` (unchanged) | 12 | 19–21 |

Neither path wins on both tiers. The f32 path is faster on AVX-512; the table is about 3× faster on AVX2, where the float casts still go through arrays. The table path is kept for k = 1 and `rem_pm` because it is the only one faster than the old code on both tiers.

Open:
- ~~`lut_u8` reads two byte tables, so 128 reads per 64 lanes. A u16 table read would halve that.~~ DONE by #456 (Section 15): one `lookup_u16` per 64 lanes.
- AVX2 `F32x16::cast_i32` is still a scalar loop. Its out-of-range semantics need a decision first.
- NEON and wasm timings are not measured (correctness only).

## Section 14: Carry-density sweep (2026-12-05)

Question: for an exact element-wise sum fold `acc[i] += x[i]` over P×M lanes, at what carry density does sparse escalation stop beating a dense widened accumulator?

- **Sparse:** keep `u8` lanes with `add_pm`, and handle only the lanes in the carry mask (`#[cold]` escape). A carried lane spills its exact value into an `i32` side array and restarts at +0.
- **Dense:** the equal-semantics widened baseline, `PmMac` with `b = +1`. It is exact with the same absence rules.

Probe: `examples/carry_density`.
- The data simulates the sparse rule, so each lane carries with a target probability p per step.
- One input lane in 16 is never touched, and lane 63 is never touched at all.
- Both arms must equal an i64 oracle (values and touched mask) before timing. Disables C1–C4 (escape value, restart, touched mask on each arm) are each red.

ns per 64-lane step, 4096 steps, best of 30, two passes; AVX-512 default config, AVX2 `.cargo/config-v3.toml`:

| realized lane-carry rate | steps with a carry | sparse/dense, AVX-512 | sparse/dense, AVX2 |
|---|---|---|---|
| 0 | 0 | 2.90–2.91 (11.0–12.5 vs 3.8–4.3) | 3.18–3.49 (44.1 vs 12.6–13.9) |
| 0.02 % | 1.2 % | 2.78–2.96 | 3.48–3.49 |
| 0.36 % | 21 % | 3.24–3.32 | 3.12–3.53 |
| 1.4 % | 60 % | 3.92–3.94 | 3.72–3.84 |
| 5.4 % | 97 % | 5.42–5.46 | 4.15–4.17 |
| 46 % | ~100 % | 10.4–10.5 | 5.96–6.20 |

Finding: there is no crossover. With no carries, the sparse arm is a pure `add_pm` fold. Its polarity routing (same/opposite polarity, min/max, three blends) costs about 3× one `PmMac` routing step, before any escape.

Consequence: an exact sum or MAC fold widens on every step, with `PmMac`, or `PmMacWide` when unbounded. `add_pm` stays the right word for one pairwise sum whose result is read in P×M form. It is not an accumulator. Bounds: §8 and `MAC_STEPS`.

## Section 15: u16 gather for the division magic (#456, 2026-12-13)

**Change.** `divrem_table` reads each lane's `⌈2^16/d⌉` once from a 256-entry u16 table with `U8x64::lookup_u16(&LookupU16)`, instead of two `lut_u8` byte reads. The magic is defined only for `d` in `2..=255`: the table holds 0 for `d = 0` (quotient 0; the caller handles it, and `div_pm` reports it in `by_zero`), and for `d = 1`, where `⌈2^16/1⌉ = 65 536` does not fit a `u16`, it also holds 0 and `divrem_table` blends the dividend back in as the quotient. `LookupU16` is `#[repr(C, align(64))]` with two `u16` of padding after the 256 entries, so a 32-bit gather of entry 255 stays inside the type. Per backend: AVX-512 four `_mm512_i32gather_epi32` (scale 2) plus `vpmovdw`; AVX2 eight `_mm256_i32gather_epi32` plus a mask and `_mm256_packus_epi32` in byte order; AVX-only and scalar an indexed read; nightly `Simd::gather_or_default`. Results are unchanged: the 17 `mul_pm` tests, including the exhaustive `div_pm` oracle, pass on AVX-512, AVX2, AVX (qemu), x86-64-v2 (qemu), NEON (qemu) and nightly-simd.

**Measured.** `div_pm` k = 1, the whole result passed through `black_box`, pinned to one core, 15 interleaved rounds, medians (scratch harness against a consumer crate; not the `examples/add_pm` harness of Sections 6 and 13, so the rows are not comparable across sections):

| build | master before #456 | #456 |
|---|---|---|
| AVX-512, default codegen units | 75.7 ns | 43.1 ns |
| AVX-512, `codegen-units=1` | 56.3 ns | 14.6 ns |
| AVX2 (`config-v3`) | 60.4 ns | 39.9 ns |

Stack stores/loads in the disassembled `div_pm` went from 12/13 to 3/2.

**Two measurement lessons.**
- A timing that consumes only `by_zero()` lets the compiler delete the quotient work; the "8.7 ns" figure seen once came from that. Time the whole result.
- The gap between default codegen units and `codegen-units=1` (43 vs 15 ns) is code-unit outlining (rust-lang/rust#47745). It is a build-profile effect, not a kernel change; no profile was changed.

**LUT9 (#470).** `lut9` reads each 64-byte block with `U8x64::lookup_u8(&LookupU8)`: a 256-entry byte table with three zero bytes after it, since x86's narrowest gather reads 4 bytes and entry 255's read would otherwise run past the table. AVX-512 uses four `vpgatherdd` (scale 1) and `vpmovdb`; AVX2 eight `vpgatherdd` with `lookup_u16`'s index grouping, then `vpackusdw` and `vpackuswb`, so no byte permute is needed; AVX and scalar an indexed read; nightly `Simd::gather_or_default`. `lut9` takes a sealed `Lut9Table`: a `LookupU8` is read where it sits, and a plain `[u8; 256]` is copied once per call into a `LookupU8`, so existing callers are unchanged. The polarity plane is untouched; the table maps only the magnitude. Measured, ns/byte, pinned, 11 interleaved rounds, medians:

| tier | input | before #470 | plain `[u8; 256]` | `LookupU8` |
|---|---|---|---|---|
| AVX-512 | 256 bytes | 0.347 | 0.225 | 0.212 |
| AVX-512 | 65 536 bytes | 0.310 | 0.190 | 0.189 |
| AVX2 | 256 bytes | 0.333 | 0.235 | 0.221 |
| AVX2 | 65 536 bytes | 0.304 | 0.203 | 0.203 |

The per-call copy costs about 6 % on a 256-byte input and nothing measurable at 65 536 bytes. `lookup_u16` is not used for byte-valued tables. A byte-permute (`vpermb`) LUT9 variant is not pursued: a permute used as a table lookup is FACET STRIDE rule 1's forbidden shape.

## Section 16: Widening sequences and ADD_MUL (2026-12-13, EXO-535 /012)

**Question.** Which sequences that produce widened intermediates are already served by `PmMac` / `PmMacWide` / `PmMacSum`, which compose from them, and which genuinely need precision.

Classes: A closed in U8+P; B needs only a carry mask; C the wide result itself is demanded; D the sum is wide but no individual product needs to be materialized.

| Operation or sequence | Primitive | Class | ADD_MUL |
|---|---|---|---|
| NEG, ABS, ReLU, MIN/MAX, CLAMP, CMP, AVG, SHR, REM, DIV k = 1 / const | the `*_pm` words | A | n/a |
| ADD/SUB, one pairwise result | `add_pm`, `sub_pm` | B | not an accumulator (Section 14) |
| MUL/SQUARE when the product is read; DIV k > 1 | `mul_pm`, `square_pm`, `div_pm` | C | not needed |
| Element-wise MAC, weighted sum (splatted weight), dot over 64 | `PmMac`, `PmMacSum::total` | D | already |
| Dot over 256 (4 blocks), affine (`add_mul(c, +1)`), grouped (one `PmMac` per group, `merge`), matrix product (K ≤ `MAC_STEPS` per `PmMac`, else `PmMacWide`), degree-2 polynomial | compositions of the above | D | composable, no new word |
| Positive/negative cancellation past i32 or u32 | split stripes, i64 at `finish` | D | built in |
| Degree ≥ 3 polynomial, Horner | none | C | refused: an operand is already wide |
| LUT9 (odd f) | `lut9` | A | not substitutable: nonlinear |
| Terminal: `PmMacSum` → U8+P at a declared scale and rounding | none (scalar) | — | gap, parked (Section 11, item 9) |

**Discriminating benchmark.** `examples/add_mul` (every arm equals a scalar i64 oracle before timing), pinned to one core, best of 30, two passes, 4096 steps of 64 lanes, ndarray master 9d459573:

| arm | AVX-512 | AVX2 |
|---|---|---|
| A signed i32 | 5.15–5.18 | 14.49–14.58 |
| B `PmMac` | 5.52–5.55 | 18.61–18.75 |
| C u32 magnitude × polarity | 10.48–10.49 | 62.76–62.90 |
| D `mul_pm` byte planes → tallies | 8.54–8.56 | 23.06–23.11 |
| E scalar i64 | 32.4–32.6 | 429–462 |

B against D is the ADD_MUL-versus-materialization question: 1.55× on AVX-512, 1.23× on AVX2. 50 % never-touched lanes changed nothing. This is one dependent chain per lane; an independent-throughput arm and an explicit 256-lane arm are not measured.

**Consumers (all sibling checkouts, 2026-12-13).** In ndarray only `examples/` and `tests/` read `PmMac`. Outside it, one consumer: `lance-graph-tflite/examples/retrieve_resident.rs` (a lab example, exact cosine over 256-lane CNN feature columns). Other Codec9 users (XLOG `pm_ledger`, `pm-tile-fold-probe`, `exact-decimal-probe`, tflite resident activations) use `add_pm`, `max_pm` or `touched`. NNUE refused P×M (Section 8). Only arm D of `examples/add_mul` builds byte planes in order to sum them; no library or consumer path does.
