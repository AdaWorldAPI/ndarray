# Project NDARRAY Expansion

> HPC Rust Transformation — porting `adaworldapi/rustynum` features into this ndarray fork.

## ███ FACET STRIDE ███ — P0, read before writing any SIMD or byte code

```
   ╔══════════════════════════════════════════════════════════════════╗
   ║                                                                  ║
   ║      '{0}..{15}' -f $128.split()                                 ║
   ║                                                                  ║
   ║      A 128-bit value IS sixteen u8 positions.                    ║
   ║      ONE mov reads all sixteen. Nothing moves to read one.       ║
   ║                                                                  ║
   ╚══════════════════════════════════════════════════════════════════╝
```

Operator-ruled 2026-10-27, after a session built a byte table lookup out of
sixteen in-lane shuffles and masks three times over. **This is the best
practice. Do not re-derive it, do not argue it, apply it.** The precedent is
`ternary_match_strided16_to_mask` in `src/simd_masking_ops.rs`: it loads each
16-byte register with plain moves and reads every byte position in place,
with no shuffle anywhere.

1. **Read positions, don't move them.** A 128-bit (or 256/512-bit) value is
   read as `{0}..{15}` positions by the load that brought it in. Never use a
   byte shuffle, permute, swizzle or table-lookup instruction
   (`shuffle_bytes`, `permute_bytes`, `*_shuffle_epi8`, `permutexvar_epi8`,
   `swizzle_dyn`, `vqtbl*`) to compute a result: no lookups assembled from
   shuffles plus masks, no folds or reductions across rows built from
   shuffles. A shuffle is only for a genuine byte MOVE from one position to
   another, and only when a cast with one mov cannot do it.
2. **Scalar only in the scalar backend.** A per-lane scalar loop belongs in
   `src/simd_scalar.rs` and nowhere else. In `simd_avx2.rs`, `simd_avx512.rs`,
   `simd_avx.rs`, `simd_neon.rs`, `simd_wasm.rs`, `simd_amx.rs` and
   `simd_nightly/`, a scalar loop is forbidden when a split realization exists
   (on AVX2: two `U8x32` / two 128-bit halves).
3. **u8 has no sign. Never mix u8 with i8.** No `as i8` on unsigned data in
   SIMD code, no signed compare on unsigned bytes, no u8 <-> i8 conversion
   lines. Use the unsigned type end to end.
   The one sanctioned crossing (operator, 2026-10-30) is a bit reinterpret
   with an explicit intent parameter: `U8x64::reinterpret_as_i8(ReinterpretBits)`
   / `I8x64::reinterpret_as_u8(ReinterpretBits)`. Nothing is converted, the
   marker must be written at the call site, and arithmetic afterwards follows
   the new type. A plain `as i8` stays forbidden.

**Guard:** `.claude/hooks/facet-stride-guard.sh` runs after every Edit/Write
(wired in `.claude/settings.json`) and checks the lines the change adds:
R1 shuffle-as-compute, R2 scalar loop in a non-scalar backend, R3 u8/i8 mix.
A hit blocks the edit (exit 2) with the rule text. A genuine exception carries
`// facet-stride: ok <reason>` on the line or the line above; a marker without
a reason is rejected.

```sh
bash .claude/hooks/facet-stride-guard.sh --diff origin/master   # lines a branch adds
bash .claude/hooks/facet-stride-guard.sh --all                  # whole-tree audit
```

**Exclusions** (`.claude/hooks/facet-stride-exclude.txt`, `path | rules |
reason`, a reason is required) are only for code whose byte shuffle IS the
defined operation: cipher rounds (`vendor/chacha20`, rotate by 8/16 bits),
permutation maps (`src/hpc/perm.rs`), and a benchmark that measures the
anti-pattern on purpose. Never for a lookup or a fold. `--root <dir>` audits
another checkout (lance-graph: 10 hits, all nibble-table popcount, in
`.claude/knowledge/facet-stride-audit-lance-graph-2026-10-27.txt`).

The existing tree is NOT clean: the 2026-10-27 audit found 166 hits outside
tests (7 R1, all nibble-table popcount; 157 R2, 81 of them the array-backed
AVX2 types; 2 R3, the u8 `splat`s that cast to the `i8` intrinsic
parameter), listed in `.claude/knowledge/facet-stride-audit-2026-10-27.txt`.
They are a burn-down list, not a precedent: existing code that violates the
shape is never a reason to write more of it.

## Quick Context
- **What**: High-performance linear algebra with pluggable BLAS backends (Native SIMD, MKL, OpenBLAS)
- **Source**: `adaworldapi/rustynum` — reference GEMM, SIMD, and FFI implementations
- **Target**: This repo — ndarray fork enhanced with HPC backends
- **Rust**: stable only — the pinned `rust-toolchain.toml` (1.100.1; `rust-version` in `Cargo.toml` is the floor, 1.99.0). No nightly features on any default or supported build path.
  - **The one documented exception — `nightly-simd` (opt-in, validation-only, since PR #173):** a Cargo feature that swaps the SIMD realization for `core::simd` (`src/simd_nightly/*`, `#![feature(portable_simd)]`) so the realization matrix can witness that backend too. It is never enabled by default, nothing on stable may depend on it, every stable CI row builds without it, and it is exercised only by the dedicated nightly CI rows (`nightly-simd-polyfill`, the `simd-matrix` nightly row) and `scripts/masking-parity.sh nightly`. Removing the feature would drop that backend from the matrix; enabling it anywhere by default would violate this rule.

## Agent Protocol
This project uses specialized agents in `.claude/agents/`. Follow these rules:

1. **Always read `.claude/blackboard.md` before starting any task**
2. After completing work, update the blackboard with decisions and loose ends
3. Delegate appropriately:
   - GEMM kernels, SIMD, memory layout, Backend trait design → `savant-architect`
   - `unsafe` code, FFI audit, benchmarking → `sentinel-qa`
   - Embedding ops, distance metrics, vector store bridges → `vector-synthesis`
   - API surface, docs, feature gates, Cargo.toml → `product-engineer`
   - Feature prioritization, gap analysis, phase planning → `l3-strategist`
4. When encountering `unsafe` code, **always** delegate to sentinel-qa for audit
5. Write decisions to the blackboard, not just to chat
6. **Cargo build residue** — fan out the Sonnet fleet in the *shared* checkout (no per-agent worktrees), edit-only; the Opus orchestrator compiles/lints/tests **once** in the single 7 GB `target/`. Opus may run cargo freely. See `.claude/rules/agent-cargo-hygiene.md`.
7. **Haiku for supervised harvest and mapping** — `harvest-scout`, `census-counter`, `quote-harvester`, `substrate-mapper` and `spec-editor` run on Haiku: read-only discovery, fact maps of large surfaces, and edits written out in full by the orchestrator. Haiku never authors, decides, reviews or runs cargo. The orchestrator Reads what it relies on and logs hits and misses on the blackboard. See `.claude/rules/agent-model-tiers.md`.

## Hard Rules
- OpenBLAS and MKL are **mutually exclusive** feature gates. Never both.
- Zero-cost abstractions: generics monomorphize, no `Box<dyn>` in hot paths.
- Every `unsafe` block needs a `// SAFETY:` comment.
- **`&&`-chain a commit to the edit that produces it — never sequence it
  after.** An anchor assertion in an edit script protects the FILE; it does
  not protect the RECORD. Measured here 2026-09-16: an edit script's assertion
  fired correctly (a mid-line anchor that did not match), the script aborted,
  no bad edit landed — and the `git commit` that followed it ran anyway,
  shipping a message claiming two files while `git show --stat` showed one.
  For one commit a plan was documented as updated while it was not. The
  narrative remedy (`git show` the diff before claiming it) is real but
  optional; `python3 edit.py && git add … && git commit …` is mechanical and
  cannot be forgotten.
- All public APIs need `///` doc comments with examples.
- `cargo clippy -- -D warnings` must pass.
- **Every compile runs with `CARGO_PROFILE_DEV_DEBUG=0`** (operator, 2026-09-16:
  *"use debug 0"*). Not a preference — **debug info is the disk hog, not the
  code**, and this container's writable allowance is a fixed per-session budget
  that presents as `No space left on device` mid-link, not as a full disk.
  Measured here the same day on the identical tree and the identical test run:
  `target/debug` is **1.9 GB with debug info and 291 MB without** — a 6.5×
  cut, for a run that passed 2319 tests either way. Export it (plus
  `CARGO_PROFILE_TEST_DEBUG=0` and `CARGO_INCREMENTAL=0`) as ENV, never as a
  profile edit in `Cargo.toml`: the rule governs the agent's compiles, not the
  profile a human commits. `--release` is NOT a substitute — it is slower to
  build and the test runs need the dev path. And because a profile change
  invalidates the whole cache, **delete `target/debug` before switching rather
  than growing a second copy beside it.**
- **All new public `pub fn` in `src/simd_*.rs` follows the W1a consumer contract** at `.claude/knowledge/vertical-simd-consumer-contract.md` — struct methods on typed wrappers, closure-parameterized batch primitives, all three backends (AVX*/NEON/scalar) implemented, parity test mandatory, saturating/overflow semantics documented. The Ada stack (lance-graph + downstream) enforces "all SIMD from `ndarray::simd`" via its `simd-savant` agent; missing primitives in ndarray force consumer-side raw-intrinsic violations, so additions here are gating the consumer-side sweep. **VPABSB does NOT saturate `i8::MIN`** — see § "VPABSB correction" in the contract doc before implementing `saturating_abs` or any abs primitive.

## Compaction Preservation
When summarizing this conversation, preserve:
- All entries in `.claude/blackboard.md`
- Current epoch number and loose ends
- Which agents have been consulted and their verdicts
- Any BLOCK findings from sentinel-qa

## Repository Structure (Actual as of 2026-03-22)
```
src/
├── lib.rs              # Re-exports, feature gates
├── backend/
│   ├── mod.rs          # BlasFloat trait (was planned as LinalgBackend)
│   ├── native.rs       # Pure Rust + SIMD microkernels
│   ├── mkl.rs          # Intel MKL FFI (feature = "intel-mkl")
│   ├── openblas.rs     # OpenBLAS FFI (feature = "openblas")
├── simd.rs             # Consumer-facing SIMD module, re-exports all types
├── simd_avx512.rs      # AVX-512 type definitions (11 types from rustynum)
├── simd_avx2.rs        # AVX2 functions
│   └── kernels_avx512.rs  # AVX-512 kernel implementations
├── hpc/                # 55 modules — ALL DONE (880 lib tests)
│   ├── blas_level1.rs  # BLAS L1 (dot, axpy, scal, nrm2, asum, etc.)
│   ├── blas_level2.rs  # BLAS L2 (gemv, ger, symv, trmv, trsv)
│   ├── blas_level3.rs  # BLAS L3 (gemm, syrk, trsm, symm)
│   ├── quantized.rs    # BF16 GEMM, Int8 GEMM
│   ├── lapack.rs       # LU, Cholesky, QR
│   ├── fft.rs          # FFT/IFFT (Cooley-Tukey radix-2)
│   ├── vml.rs          # Vector math (exp, ln, sqrt, etc.)
│   ├── statistics.rs   # Median, var, std, percentile, top_k
│   ├── activations.rs  # Sigmoid, softmax, log_softmax
│   ├── fingerprint.rs, plane.rs, seal.rs, node.rs  # Cognitive core
│   ├── cascade.rs, bf16_truth.rs, causality.rs     # Truth/cascade
│   ├── blackboard.rs   # Typed slot arena
│   ├── bnn.rs, clam.rs, arrow_bridge.rs            # Additional crates
│   ├── hdc.rs, nars.rs, qualia.rs, spo_bundle.rs   # Cognitive extensions
│   └── ... (27 more modules)
```

## Status (2026-03-22 Audit)
- **All "must be ported" items: DONE** — see `.claude/blackboard.md` for full inventory
- **880 lib tests passing**, 2 doctest failures out of 302
- **Build currently fails (exit 101)** — needs investigation
- See blackboard for detailed per-module test counts

## Session: Qwen3.5 × Opus 4.5/4.6 Reverse Engineering (2026-03-31)

### New Modules
- `src/hpc/styles/` — 34 cognitive primitives (rte, htd, smad, tcp, irs, mcp, tca, cdt, mct, lsi, pso, cdi, cws, are, tcf, ssr, etd, amp, zcf, hpm, cur, mpc, ssam, idr, spp, icr, sdd, dtmf, hkf). Each is `fn(Base17, NarsTruth) → result`. 49 tests.
- `src/hpc/causal_diff.rs` — CausalEdge64 (u64 packed), scaffold_to_palette3d_layers(), quality scoring (GOOD/BAD/UNCERTAIN), NARS self-reinforcement LoRA, PAL8 serialization (4101 bytes).
- **Build config — the default is `target-cpu=native`: it MEASURES THE MACHINE
  IT RUNS ON, and therefore NAMES NO TIER.**

  > ⊘ **SUPERSEDED 2026-09-16.** This bullet read *"AVX-512 is NOT the default…
  > `.cargo/config.toml` sets `x86-64-v3` (AVX2), deliberately… for AVX-512 you
  > must ask for it, every time."* That was accurate for the old default and is
  > now wrong on its main clause. **What survives unchanged: v3 IS the portable
  > distribution baseline** — it moved out of the unnamed default into
  > `.cargo/config-v3.toml`, where a row that depends on it says so.
  >
  > Why the flip: a default naming a tier the host is not means every AVX-512
  > measurement needs an incantation, and a forgotten incantation does not fail
  > — it grades the wrong tier silently. Measured the day of the flip:
  > `scripts/codegen-witness.sh avx512` run WITHOUT
  > `CARGO_ARGS='--config .cargo/config-v4.toml'` built v3 and reported three
  > `FAIL: … has no vpternlog on an AVX-512 build` on probe symbols the change
  > under test never touched. Same command after the flip: PASS, 6 vpternlog.

  A plain `cargo build`/`run`/`test` therefore measures **whatever this host
  is** — on an AVX-512 box, AVX-512. **So a tier is never inferred from "it was
  the default"; it is READ from the arm's own report** (`simd-masking-parity`
  and every probe print `avx512f=true|false`) or PINNED by the caller:

  ```sh
  env -u RUSTFLAGS cargo --config .cargo/config-v3.toml <cmd>   # portable baseline (AVX2)
  env -u RUSTFLAGS cargo --config .cargo/config-v4.toml run --release --example <name>
  ```

  **The pin is load-bearing in BOTH directions, measured two-sided the same
  day on an AVX-512 host:** `codegen-witness.sh avx2` BARE now FAILS
  (`has no packed logic` — it is grading v4 assembly against an assertion that
  no vpternlog may appear), and PASSES with
  `CARGO_ARGS='--config .cargo/config-v3.toml'`. The portable CI row pins it
  for exactly this reason.

  `env -u RUSTFLAGS` is load-bearing: a RUSTFLAGS env var REPLACES every
  cargo-config rustflags entry, so it silently drops `-Ctarget-cpu=x86-64-v4`
  and the arm does NOT measure v4 while claiming to (the trap
  `scripts/masking-parity.sh` documents).

  > ⊘ **CORRECTED 2026-09-16 (coderabbit, #313).** This read "*and the arm
  > measures v3*". Wrong, and this session's own measurement is what disproves
  > it: RUSTFLAGS replaces **every** config rustflags entry, so it drops the
  > DEFAULT config's target-cpu too, not just the overlay's. Measured on one
  > unit — `RUSTFLAGS="-D warnings"` produced **zero** `-Ctarget-cpu` flags,
  > against 65 with the env unset. What you actually get is rustc's own default
  > for the target, i.e. the `x86-64` baseline (SSE2), which is LOWER than v3
  > and is the tier `simd_avx2.rs`'s intrinsics SIGILL on. The sentence was
  > wrong before the native flip as well; the flip only changed which config
  > gets discarded.

  **That same mechanism had silently disabled the whole config in CI, and it is
  the more serious half (found 2026-09-16).** `.github/workflows/ci.yaml` sets a
  workflow-global `RUSTFLAGS: "-D warnings"`, so **none** of
  `.cargo/config.toml`'s flags had ever applied to any job in that workflow —
  not the target-cpu, and **not the two crypto-backend cfgs**
  (`curve25519_dalek_backend="serial"`, `poly1305_force_soft`) that keep
  dalek's 57 and poly1305's 424 raw intrinsics OUT of the binary. That is the
  matryoshka guarantee the config file argues for at length, absent in CI.
  Measured two-sided on one unit: no RUSTFLAGS → 65× `-Ctarget-cpu`, 65×
  `poly1305_force_soft`; `RUSTFLAGS="-D warnings"` → **zero of each**. Fixed by
  putting the two **arch-neutral** cfgs into that global RUSTFLAGS (target-cpu
  stays out — it is the arch-sensitive part, correctly removed for the i686 /
  s390x cross rows). **The general rule: a config that can be silently replaced
  is not a guarantee.** Before citing any `.cargo/config.toml` flag as being in
  force, check whether the caller sets RUSTFLAGS. Verify the arm you got — the parity program prints
  `avx512f=true|false`, and any probe that reports timings should too.
  `.cargo/config-avx512.toml` is the stricter Sapphire Rapids EXECUTION config
  (VNNI/BF16/FP16/AMX) and SIGILLs on earlier AVX-512 silicon; `config-native.toml`
  resolves the host CPUID.
  (This line previously claimed `config.toml` was v4 "AVX-512 mandatory" — it
  never was, and that error made a whole measurement arc read v3 as v4. Corrected
  2026-09-16 against `.cargo/config.toml:83`.)

  **The v4 config also carries `-D warnings`, which makes a DISABLE RUN fail
  in a way that reads as success.** A disable typically removes a use of
  something; the variable it fed then goes unused; `-D warnings` promotes that
  to a hard error; the test binary is never built, so the run emits no `test
  result:` line at all. Piped through a `grep` for the failing assertion, "did
  not compile" and "the guard was not load-bearing" look identical — the
  workspace's known trap (*a disable that does not APPLY is indistinguishable
  from a guard that does not bind*) with a second door. Measured 2026-09-16 on
  the `gt_u8_to_mask` signed-compare disable: it silently produced `error:
  unused variable: threshold_v` and I nearly recorded the falsifier as inert.
  **Always read the disable run's exit status and the `test result:` line
  itself, never only a grep of its assertions** — and prefix, don't delete,
  when a disable orphans a binding.
- `src/simd.rs` — compile-time AVX-512 dispatch via `cfg(target_feature = "avx512f")`.

### The parity arms are ALL reachable here — never report one as blocked without apt

`scripts/masking-parity.sh` takes `native | nightly | wasm | wasm-scalar |
neon-qemu | avx-qemu | v2-qemu`, and the cross arms are an `apt-get` away, not an environment
limit. Measured 2026-09-16: `neon-qemu` failed with a bare
`No such file or directory (os error 2)` — which reads as "this target is not
available here" and is in fact a **missing linker**, then a missing
interpreter, in two separate steps:

```sh
scripts/install-qemu-user.sh gcc-aarch64-linux-gnu
```

The scripts invoke `qemu-aarch64-static` / `qemu-x86_64-static`, so plain
`qemu-user` alone leaves a second, differently worded failure
(`command not found`) that looks like a fresh problem rather than the same one.

> ⊘ **CORRECTED 2026-11-05.** This read *"Install `qemu-user-static`"* with
> `sudo apt-get install -y gcc-aarch64-linux-gnu qemu-user-static`. Ubuntu 26.04
> (the GitHub `ubuntu-latest` image since early November) dropped that package:
> it is now virtual with no installation candidate and `apt-get install` exits
> 100, which turned `neon-simd/parity-qemu` red on PR #408 before anything was
> built. `scripts/install-qemu-user.sh` installs `qemu-user-static` where it
> still exists, else `qemu-user` plus links for the `-static` names; every CI
> qemu step calls it. Both branches were run on Ubuntu 24.04
> (`QEMU_INSTALL_FORCE_PLAIN=1` takes the 26.04 branch), and
> `scripts/neon-parity.sh` passed through the linked plain `qemu-aarch64`.

**And `native` is the HOST arm — it names no tier at all.**

> ⊘ **SUPERSEDED 2026-09-16.** This line read *"`native` is the AVX2 arm, not
> the AVX-512 one — it takes `.cargo/config.toml` (v3)"*. True until the default
> flipped; false the moment it did, and it is the SAME defect class this whole
> section warns about — a doc asserting a tier instead of reading the arm's own
> report. Caught in review, on the PR that caused it.

`scripts/masking-parity.sh native` builds with the DEFAULT config, which is now
`target-cpu=native`: on an AVX-512 host that arm is AVX-512, on a v3 host it is
AVX2. So a green `native` witnesses **whatever this machine is** — read the
header line to find out which. To witness AVX2 specifically, pin it:

```sh
CARGO_ARGS='--config .cargo/config-v3.toml' bash scripts/masking-parity.sh native
```

The AVX-512 arm can also be pinned explicitly, which is what CI does and what
you want when the host is not AVX-512:

```sh
cd crates/simd-masking-parity
env -u RUSTFLAGS cargo --config ../../.cargo/config-v4.toml run --release
```

Read the program's own header line to confirm which arm you actually got
(`avx512f=true`, `neon=true`, …) — that line exists precisely because the
config can silently not apply. Seven of the eight realizations are reachable
without nightly (AVX2, AVX-512, AVX-without-AVX2, x86-64-v2, NEON,
wasm-simd128, wasm-scalar). The AVX arm (`src/simd_avx.rs`,
`.cargo/config-avx.toml`) runs under `qemu-x86_64-static -cpu SandyBridge`;
the v2 arm (SSE4.2 without AVX, routed to `simd_scalar.rs`,
`.cargo/config-v2.toml`) runs under `-cpu Nehalem` (both need `apt-get install
-y qemu-user-static`). Only `nightly-simd` needs a toolchain this repo does
not pin. The same lesson the
sibling `lance-graph-java` records for the JDK: **a stale index or a missing
helper binary reporting absence is not evidence of absence.**

### Key Data
- 5 Qwen3.5 models indexed: 685 MB bgz7 from 201 GB BF16 safetensors
- GitHub Release `v0.1.0-bgz-data` on AdaWorldAPI/lance-graph: 41 bgz7 files
- 4 diffs: FfnGate dominant (0.6%), v2 reverts v1, K stable at 27B, K shifted at 9B

### Benchmark
- SPO Palette Distance: 611M lookups/sec, 1.8 ns/lookup, 388 KB RAM
- 17K tokens/sec (triple model, 4096 heads, Pearl 2³)

### Architecture Rule
- ndarray = hardware (SIMD, Palette, Base17, SpoDistanceMatrices, read_bgz7_file)
- lance-graph = thinking (NarsTruth, NarsEngine, TripleModel, AutocompleteCache)
- causal-edge = protocol (CausalEdge64, NarsTables, forward/learn)
- p64 = convergence highway (both repos meet here)
