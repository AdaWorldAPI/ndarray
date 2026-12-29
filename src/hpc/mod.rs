#![allow(clippy::all, unused_imports, dead_code)]
//! HPC extensions for ndarray — ported from rustynum.
//!
//! This module provides high-performance computing extensions:
//! - BLAS Level 1/2/3 operations as extension traits
//! - Statistics (median, var, std, percentile)
//! - Activation functions (sigmoid, softmax, log_softmax)
//! - HDC (Hyperdimensional Computing) operations
//! - CogRecord 4-channel cognitive units
//! - Graph operations with VerbCodebook
//! - BF16 and Int8 quantized GEMM
//! - LAPACK factorizations (LU, Cholesky, QR)
//! - FFT (forward, inverse, real-to-complex)
//! - VML (vectorized math library)

// SIMD capability singleton — graduated to crate root (it never depended
// on anything else in `hpc/`); re-exported here for back-compat with
// existing `crate::hpc::simd_caps::*` imports across the workspace.
pub use crate::simd_caps;
// LazyLock frozen SIMD dispatch — function pointers selected once at startup
pub mod simd_dispatch;

pub mod blas_level1;
pub mod blas_level2;
pub mod blas_level3;
pub mod reductions;
pub mod statistics;
pub mod rolling_floor;
/// Phases in `u32` turns, a `(cos, sin)` lookup table with stated error
/// bounds, and a drift-free integer phase accumulator.
pub mod phase;
/// Reliability & validity statistics: Pearson r, Spearman ρ, Cronbach α, ICC.
pub mod reliability;
/// Learning that has to prove itself: committed predictions, a sign-flip test over
/// independent groups, and the verdict as a NARS truth value.
pub mod evidence;
/// Entropy ladder: Staunen↔Wisdom coordinate over NARS truth + Pearl-2³ SPO.
pub mod entropy_ladder;
/// Signature kernel via the Goursat PDE, generalized-dimension, SIMD wavefront.
pub mod signature_pde;
/// Randomized signatures (Cuchiero et al.): fixed-width random-projection
/// path encoding, SIMD GEMV + axpy per increment.
pub mod randomized_signature;
pub mod activations;
pub mod hdc;
// Bitwise SIMD primitives — graduated to crate root. Back-compat re-export.
pub use crate::bitwise;
pub mod projection;
pub mod cogrecord;
pub mod graph;
pub mod quantized;
pub mod codec8;
/// Canonical DR512 numerical codec, with compile-time rounding and calibration.
pub mod codec9;
/// Compile-time-configured 9-bit P3109-style floating-point family (experimental).
pub mod fpu9;
/// Arithmetic over the Codec9 representation (experimental).
pub mod abakus;
pub mod lapack;
pub mod fft;
pub mod vml;
pub mod packed;

// Cognitive layer types (migrated from rustynum-core)
#[allow(missing_docs)]
pub mod fingerprint;

// PR-X1 primitives (MultiLaneColumn, array_chunks) live at the crate root
// in `crate::simd_soa` + `crate::simd_ops` and are re-exported via
// `crate::simd::*`. They are intentionally NOT under `hpc::*` — SIMD
// substrate goes through the `simd_{type}.rs` family per the W1a layering
// rule (carriers in simd_soa, slicing/ops in simd_ops).
#[allow(missing_docs)]
pub mod plane;

// In-tree BLAKE3 — see `.claude/knowledge/blake3-in-tree-measured.md`.
//
// A plain `//` comment, not `///`: this is repo incident history, and an outer
// doc comment here would be concatenated into the published rustdoc for the
// module.
//
// The module is fully documented, so it is deliberately NOT under the
// `#[allow(missing_docs)]` that guards `plane`. An earlier revision declared
// it on the line directly after that attribute, which silently re-targeted the
// attribute onto this module and left `plane` unguarded — seven CI jobs failed
// on `missing_docs` errors in a file the change never touched.
pub mod blake3;
#[allow(missing_docs)]
pub mod seal;
#[allow(missing_docs)]
pub mod soa;
#[allow(missing_docs)]
pub mod node;
#[allow(missing_docs)]
pub mod cascade;
// HEEL F64x8 distance kernels — graduated to crate root. Back-compat re-export.
pub use crate::heel_f64x8;
// AMX is an x86_64-only ISA (Intel Sapphire Rapids+); both modules use
// `asm!` with `rcx`/`rax` register names that don't exist on other
// architectures (rejected at parse time on s390x / aarch64 / wasm32).
// `bf16_tile_gemm` is the safe wrapper around `amx_matmul`, so it inherits
// the same gate.
#[cfg(target_arch = "x86_64")]
#[allow(missing_docs)]
pub mod amx_matmul;
/// The full AMX mnemonic surface (INT8 / BF16 / FP16 / COMPLEX / FP8 / TF32 /
/// MOVRS / AVX512 row ops) with `const` tile operands, plus per-tier CPUID
/// detection — see the module doc for what has executed vs. only assembled.
#[cfg(target_arch = "x86_64")]
pub mod amx_ops;
#[cfg(target_arch = "x86_64")]
pub mod bf16_tile_gemm;
/// INT8 (`u8 × i8 → i32`) tile GEMM via AMX `TDPBUSD` — mirror of
/// `bf16_tile_gemm` for the integer operand family.
#[cfg(target_arch = "x86_64")]
pub mod int8_tile_gemm;
/// Edge-codec flavors (coarse / coarse+residue / PQ-32×4) for the canonical
/// node edge block — selectable per class, measured via `reliability`.
pub mod edge_codec;
/// 64-lane byte permutations as composable maps: compose on the index
/// register, move the payload once at a named `materialize_*` call.
pub mod perm;
#[allow(missing_docs)]
pub mod bf16_truth;
#[allow(missing_docs)]
pub mod causality;
#[allow(missing_docs)]
pub mod causal_diff;
#[allow(missing_docs)]
pub mod styles;
#[allow(missing_docs)]
pub mod nars;
#[allow(missing_docs)]
pub mod blackboard;
/// 4-bit weights in blocks, unpacked by row or multiplied in place.
pub mod blocks4;
pub mod bulk;
/// Row gather from a table into a caller buffer (ONNX `Gather`, axis 0).
pub mod gather;
/// f32 matrix product with exact f64 products and one final rounding.
pub mod gemm_f32_wide;
/// Einstein summation over f32 arrays with one final rounding: see the example
/// on [`Einsum`](einsum_f32::Einsum).
pub mod einsum_f32;
/// Functions of one BF16, F16 or f32 value, rounded once. The example is on
/// [`UnaryFn`](unary::UnaryFn).
pub mod unary;
/// Reductions over any axes, as one fold per output. The example is on
/// [`ReduceFn`](reduce::ReduceFn).
pub mod reduce;
/// Operations that move or pick elements, for any element type. Each function
/// has its example, such as [`tile`](tensor_ops::tile).
pub mod tensor_ops;
/// Checked i64 arithmetic for shape computation (ONNX `Add`/`Sub`/`Mul`/`Div`/`Range` on int64).
pub mod checked_i64;
#[allow(missing_docs)]
pub mod bnn;
#[allow(missing_docs)]
pub mod clam;
#[allow(missing_docs)]
pub mod clam_search;
pub mod clam_v3;
#[allow(missing_docs)]
pub mod clam_compress;
#[allow(missing_docs)]
pub mod arrow_bridge;
#[allow(missing_docs)]
pub mod merkle_tree;

// Sprint 1: Quick Wins (hot-path gap fill)
#[allow(missing_docs)]
pub mod cam_index;
#[allow(missing_docs)]
pub mod prefilter;
#[allow(missing_docs)]
pub mod binding_matrix;
#[allow(missing_docs)]
pub mod qualia_gate;
#[allow(missing_docs)]
pub mod dn_tree;

// Sprint 3: CLAM + BNN Ports
#[allow(missing_docs)]
pub mod bnn_cross_plane;
#[allow(missing_docs)]
pub mod bnn_causal_trajectory;

// Qualia system: 16-channel phenomenal coloring
#[allow(missing_docs)]
pub mod qualia;

/// Sparse-feature `i16` accumulator with exact delta updates.
pub mod feature_accumulator;

// Sprint 2: Core Cognitive Layer
#[allow(missing_docs)]
pub mod kernels;
#[allow(missing_docs)]
pub mod organic;
#[allow(missing_docs)]
pub mod substrate;
#[allow(missing_docs)]
pub mod tekamolo;
#[allow(missing_docs)]
pub mod vsa;
#[allow(missing_docs)]
#[cfg(feature = "hpc-extras")]
pub mod spo_bundle;
#[allow(missing_docs)]
#[cfg(feature = "hpc-extras")]
pub mod deepnsm;
#[allow(missing_docs)]
pub mod surround_metadata;
#[allow(missing_docs, dead_code)]
pub mod cyclic_bundle;
#[allow(missing_docs, dead_code)]
#[cfg(feature = "hpc-extras")]
pub mod compression_curves;
#[allow(missing_docs)]
#[cfg(feature = "hpc-extras")]
pub mod crystal_encoder;
#[allow(missing_docs)]
pub mod udf_kernels;

// p64 bridge: Palette64/3D attention, NARS, CausalEdge64 compat
#[allow(missing_docs)]
#[cfg(feature = "hpc-extras")]
pub mod p64_bridge;

// Session C: bgz17 dual-path integration
#[allow(missing_docs)]
pub mod bgz17_bridge;
#[allow(missing_docs)]
pub mod palette_distance;
#[allow(missing_docs)]
pub mod layered_distance;
#[allow(missing_docs)]
pub mod parallel_search;

#[allow(missing_docs)]
// ZeckF64 progressive edge encoding + batch/top-k
pub mod zeck;

// SIMD-accelerated spatial / byte-scan / hash utilities — graduated to crate root.
// Back-compat re-exports for existing `use ndarray::hpc::{distance,byte_scan,spatial_hash}::*`.
pub use crate::byte_scan;
pub use crate::distance;
pub use crate::spatial_hash;

// Variable-width palette index codec — graduated to crate root.
// Back-compat re-export for existing `use ndarray::hpc::palette_codec::*`.
pub use crate::palette_codec;

// SIMD-accelerated HPC modules (block properties, nibble light data, AABB
// collision) — all three graduated to crate root. Back-compat re-exports.
pub use crate::aabb;
pub use crate::nibble;
pub use crate::property_mask;

// Holographic phase-space operations (ported from rustynum-holo)
#[allow(missing_docs)]
#[allow(clippy::needless_range_loop)]
#[allow(clippy::too_many_arguments)]
pub mod holo;

// CAM-PQ: Content-Addressable Memory as Product Quantization
// Unifies FAISS PQ6x8 and CLAM 48-bit archetypes. 170× compression, 500M cands/sec.
#[allow(missing_docs)]
pub mod cam_pq;

/// GGUF model file reader — extract f32 weights from quantized models.
#[allow(missing_docs)]
pub mod gguf;

/// Streaming GGUF → bgz17 indexer. One tensor at a time, bounded RAM.
#[allow(missing_docs)]
pub mod gguf_indexer;

/// Safetensors header parser + streaming indexer for BF16 model weights.
#[allow(missing_docs)]
pub mod safetensors;

/// HTTP range reader — Read + Seek over HTTP for streaming GGUF from HuggingFace.
#[allow(missing_docs)]
pub mod http_reader;

/// Jina embedding codec — GGUF → Base17 → Palette → CausalEdge64.
#[allow(missing_docs)]
pub mod jina;

/// Shared model primitives — safetensors, SIMD layers, API types.
#[allow(missing_docs)]
pub mod models;

/// GPT-2 inference engine — full forward pass + OpenAI-compatible API types.
#[allow(missing_docs)]
pub mod gpt2;

/// Stable Diffusion inference — CLIP + UNet + VAE + DDIM scheduler.
#[allow(missing_docs)]
pub mod stable_diffusion;

/// OpenChat 3.5 inference — Mistral-7B architecture (GQA + RoPE + RMSNorm + SiLU).
#[allow(missing_docs)]
pub mod openchat;

// jitson: JSON config → scan pipeline (parser, validator, template, precompile, packed)
// Always available — no Cranelift dependency.
#[allow(missing_docs)]
pub mod jitson;

// jitson_cranelift: Cranelift JIT compilation backend (ScanParams, JitEngine, ScanKernel)
// Only compiled with the "jit-native" feature flag.
#[cfg(feature = "jit-native")]
#[allow(missing_docs)]
pub mod jitson_cranelift;
pub mod ocr_simd;
pub mod ocr_felt;
pub mod renderer;
pub mod framebuffer;

/// CPU-SIMD 3D Gaussian Splatting forward renderer (Kerbl 2023).
/// Pure SIMD, no GPU, no wgpu. Sibling of `renderer` (SPO graph viz);
/// shares math (EWA-sandwich, SPD push-forward) with the cognitive
/// `lance_graph_contract::splat` but is a distinct namespace.
#[cfg(feature = "splat3d")]
#[allow(missing_docs)]
pub mod splat3d;

/// PR-X12 A1 — cognitive-cell codec (x265-shaped mode taxonomy over
/// BlockedGrid CTUs). Gated by `feature = "codec"`. A1 ships only the
/// CTU carrier + quad-tree partition; A2-A8 (mode tags, predict,
/// transform, quantise, RDO, rANS, stream) land in follow-up sprints.
#[cfg(feature = "codec")]
pub mod codec;
/// Audio primitives: MDCT, band energies, PVQ, AudioFrame codec.
/// Transcoded from Opus CELT for the HHTL cascade → waveform pipeline.
pub mod audio;

/// Vertical streaming structs for the EdgeColumn SoA (D-CSV-11b, sprint-12).
/// Per cognitive-substrate-convergence-v1.md §5 L-20.
#[allow(missing_docs)]
pub mod stream;

/// Middle-layer linalg: `MatN` carrier + `Mat2/3/4` aliases + `Spd2/Spd3` SPD-cone (PR-X10 A1).
/// Foundation for A2-A12 (Quat, inverse, eig_sym, SVD, polar, mat_exp, SH, conv, batched, RoPE, attention, loss).
#[cfg(feature = "linalg")]
pub mod linalg;

/// Pillar probe certification module: shared splitmix64 RNG, PillarReport, SPD helpers,
/// and per-pillar prove() probes (Pillar-6 through Pillar-11). PR-X11 B8.
#[cfg(feature = "pillar")]
pub mod pillar;

/// OGIT ontology bridge — RDF 1.1 Turtle lexer + parser (OGIT subset).
/// Gated behind `ogit_bridge` feature flag; zero external deps.
#[cfg(feature = "ogit_bridge")]
#[allow(missing_docs)]
pub mod ogit_bridge;

#[cfg(all(test, feature = "hpc-extras"))]
mod e2e_tests {
    //! End-to-end pipeline test: Fingerprint → Node → Seal → Cascade → CLAM → Causality → BNN

    use super::bf16_truth::PackedQualia;
    use super::blackboard::Blackboard;
    use super::bnn::bnn_dot;
    use super::cascade::{Band, Cascade};
    use super::causality::{causality_decompose, CausalityDirection};
    use super::clam::{knn_brute, ClamTree};
    use super::fingerprint::Fingerprint;
    use super::node::{Node, _P_, __O, SPO, S__};
    use super::seal::Seal;

    /// Fingerprint -> Node -> Seal: two independently seeded nodes are
    /// *comparable* (non-zero overlap) and *distinct* (non-zero disagreement),
    /// and a plane's Merkle root detects mutation.
    ///
    /// The seal half is the discriminating one. `verify` returns `Wisdom` against
    /// the root it was built from, then `Staunen` after a single further
    /// `encounter` -- so a `merkle()` that ignored later writes, or a `verify`
    /// that always agreed, fails here. The plane is rebuilt from scratch rather
    /// than reusing the nodes above, to keep the root deterministic.
    #[test]
    fn pipeline_fingerprint_to_node_to_seal() {
        // 1. Create two nodes and accumulate evidence
        let mut a = Node::random(42);
        let mut b = Node::random(99);

        // 2. Measure distance (SPO full)
        let d = a.distance(&mut b, SPO);
        match d {
            super::plane::Distance::Measured {
                disagreement, overlap, ..
            } => {
                assert!(overlap > 0, "random nodes should have overlap");
                assert!(disagreement > 0, "different seeds should disagree");
            }
            super::plane::Distance::Incomparable => panic!("random nodes should be comparable"),
        }

        // 3. Seal integrity: build from scratch for deterministic test
        let mut p = super::plane::Plane::new();
        p.encounter("hello");
        p.encounter("hello");

        let root = p.merkle();
        assert_eq!(p.verify(&root), Seal::Wisdom);

        // 4. Mutate and detect change
        p.encounter("world");
        assert_eq!(p.verify(&root), Seal::Staunen);
    }

    /// Cascade search over a packed database of 50 random 256-byte fingerprints
    /// must find the query itself at Hamming distance 0.
    ///
    /// The query *is* `database[0]`, so an exact self-hit is the falsifiable
    /// minimum: a cascade whose band thresholds rejected the foveal band, or
    /// whose stride walked the packed buffer at the wrong vector width, would
    /// return results that never contain `index == 0`.
    #[test]
    fn pipeline_cascade_search() {
        let vec_bytes = 256;
        let num_vectors = 50;

        // Build a database of random fingerprints
        let mut database = Vec::with_capacity(vec_bytes * num_vectors);
        for i in 0..num_vectors {
            let fp = Fingerprint::<32>::from_words({
                let mut words = [0u64; 32];
                let mut seed = (i as u64).wrapping_add(1).wrapping_mul(0x9E3779B97F4A7C15);
                for w in words.iter_mut() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *w = seed;
                }
                words
            });
            database.extend_from_slice(fp.as_bytes());
        }

        // Query = first vector (should find itself at distance 0)
        let query = database[0..vec_bytes].to_vec();
        let cascade = Cascade::from_threshold(vec_bytes as u64 * 4, vec_bytes);
        let results = cascade.query(&query, &database, vec_bytes, num_vectors);
        assert!(results.iter().any(|r| r.index == 0 && r.hamming == 0));
    }

    /// CLAM k-NN over one-hot vectors: brute force returns exactly `k` hits with
    /// the self-match ranked first at distance 0, and `ClamTree::build` covers
    /// the whole input.
    ///
    /// The data is deliberately one-hot (vector `i` sets byte `i % vec_len`), so
    /// distances are uniform apart from the self-match and the ranking has a
    /// single unambiguous winner. `root().cardinality == n` is the coverage
    /// check -- a tree that dropped points during partitioning still builds
    /// non-empty, so `!nodes.is_empty()` alone would not catch it.
    #[test]
    fn pipeline_clam_knn() {
        let vec_len = 32;
        let n = 20;
        // Create distinct vectors: all zeros except vector i has byte i set to 0xFF
        let mut data = vec![0u8; n * vec_len];
        for i in 0..n {
            data[i * vec_len + (i % vec_len)] = 0xFF;
        }
        // Query = vector 0 (byte 0 is 0xFF, rest zeros)
        let query = data[0..vec_len].to_vec();

        // Brute force k-NN
        let result = knn_brute(&data, vec_len, &query, 5);
        assert_eq!(result.hits.len(), 5);
        // First hit should be exact match (distance 0)
        assert_eq!(result.hits[0].1, 0);
        assert_eq!(result.hits[0].0, 0);

        // Build CLAM tree
        let tree = ClamTree::build(&data, vec_len, 3);
        assert!(!tree.nodes.is_empty());
        assert_eq!(tree.root().cardinality, n);
    }

    /// Causality decomposition reads the *sign* of each qualia channel:
    /// positive resonance decomposes to `Forward`, negative to `Backward`.
    ///
    /// Three channels are set with mixed signs (warmth +, social -, sacredness +)
    /// against a zero baseline, so the test discriminates in a way a single
    /// channel could not: a decomposition that ignored sign, or applied one
    /// direction uniformly across channels, matches on at most two of the three.
    #[test]
    fn pipeline_causality_decomposition() {
        let mut a = PackedQualia::zero();
        let b = PackedQualia::zero();
        a.resonance[4] = 10; // warmth: positive → Forward
        a.resonance[6] = -5; // social: negative → Backward
        a.resonance[8] = 3; // sacredness: positive → Forward

        let dec = causality_decompose(&a, &b, None);
        assert_eq!(dec.warmth_dir, CausalityDirection::Forward);
        assert_eq!(dec.social_dir, CausalityDirection::Backward);
        assert_eq!(dec.sacredness_dir, CausalityDirection::Forward);
    }

    /// Binary neural dot over 16384-bit fingerprints, pinned at both poles:
    /// all-ones against all-ones is a full 16384 matches scoring `+1.0`, and
    /// all-zeros against all-ones is 0 matches scoring `-1.0`.
    ///
    /// Testing both ends fixes the whole affine mapping from match count to
    /// score. Either pole alone would admit a wrong scale or offset.
    #[test]
    fn pipeline_bnn_inference() {
        let act = Fingerprint::<256>::ones();
        let weight = Fingerprint::<256>::ones();
        let result = bnn_dot(&act, &weight);
        assert_eq!(result.match_count, 16384);
        assert!((result.score - 1.0).abs() < 1e-6);

        let zero = Fingerprint::<256>::zero();
        let result2 = bnn_dot(&zero, &weight);
        assert_eq!(result2.match_count, 0);
        assert!((result2.score - (-1.0)).abs() < 1e-6);
    }

    /// Blackboard typed-slot arena: allocate two differently typed slots, mutate
    /// each through `get_mut`, and read the mutations back through `get`.
    ///
    /// Both a present and an absent key are asserted against `contains`, so the
    /// membership check cannot pass by unconditionally returning `true` -- and
    /// the read-back is what proves `get_mut` hands out a reference into the
    /// arena rather than a copy that is dropped.
    #[test]
    fn pipeline_blackboard_arena() {
        let mut bb = Blackboard::new();
        bb.alloc_vec_f32("activations", vec![0.0f32; 16384]);
        bb.alloc_vec_u8("fingerprint", vec![0u8; 2048]);

        let act = bb.get_mut::<Vec<f32>>("activations").unwrap();
        act[0] = 1.0;
        assert_eq!(act.len(), 16384);

        let fp = bb.get_mut::<Vec<u8>>("fingerprint").unwrap();
        fp[0] = 0xFF;
        assert_eq!(fp.len(), 2048);

        // Verify reads work
        assert_eq!(bb.get::<Vec<f32>>("activations").unwrap()[0], 1.0);
        assert_eq!(bb.get::<Vec<u8>>("fingerprint").unwrap()[0], 0xFF);
        assert!(bb.contains("activations"));
        assert!(!bb.contains("nonexistent"));
    }

    /// The whole chain in one pass: `Node` -> truth -> per-plane distance ->
    /// Merkle seal -> cascade band -> BNN inference.
    ///
    /// Where the tests above each pin one stage, this one pins that the stages
    /// *compose* on the same pair of nodes -- every plane mask (`S__`, `_P_`,
    /// `__O`, `SPO`) yields `Measured` rather than `Incomparable`, and the
    /// fingerprints that come out the far end still score strictly inside
    /// `(-1, 1)`, which a stage that silently zeroed or saturated its output
    /// would violate.
    #[test]
    fn pipeline_full_e2e() {
        // Full pipeline: Node → truth → causality → cascade → BNN
        let mut node_a = Node::random(1);
        let mut node_b = Node::random(2);

        // Extract truth values
        let truth_a = node_a.truth(SPO);
        let truth_b = node_b.truth(SPO);
        assert!(truth_a.evidence > 0);
        assert!(truth_b.evidence > 0);

        // Measure per-plane distances
        let d_s = node_a.distance(&mut node_b, S__);
        let d_p = node_a.distance(&mut node_b, _P_);
        let d_o = node_a.distance(&mut node_b, __O);
        let d_full = node_a.distance(&mut node_b, SPO);

        // All should be Measured for random nodes
        assert!(matches!(d_s, super::plane::Distance::Measured { .. }));
        assert!(matches!(d_p, super::plane::Distance::Measured { .. }));
        assert!(matches!(d_o, super::plane::Distance::Measured { .. }));
        assert!(matches!(d_full, super::plane::Distance::Measured { .. }));

        // Seal verification
        let root = node_a.s.merkle();
        assert_eq!(node_a.s.verify(&root), Seal::Wisdom);

        // Cascade band classification
        let cascade = Cascade::from_threshold(1000, 2048);
        assert_eq!(cascade.expose(100), Band::Foveal);
        assert_eq!(cascade.expose(1500), Band::Reject);

        // BNN inference
        let bits_a = node_a.s.bits().clone();
        let bits_b = node_b.s.bits().clone();
        let bnn_result = bnn_dot(&bits_a, &bits_b);
        assert!(bnn_result.score > -1.0 && bnn_result.score < 1.0);
    }
}
pub mod vnni_gemm;
pub mod blocked_grid;
