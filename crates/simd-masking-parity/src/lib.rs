//! The ONE masking parity program of the SIMD realization matrix.
//!
//! [`run`] exercises the shipped `ndarray::simd` masking facade — every
//! predicate→mask, the mask algebra, all 256 `ternlog` tables on both mask
//! lane widths, the care-masked register matches (contiguous and strided),
//! the tail rules at 0 / 1 / 63 / 64 / 65 / 130 rows, the masked reductions,
//! and `blend` — against references computed here (bit-serial for `ternlog`,
//! scalar word-serial for the rest; none of them touches an `ndarray::simd`
//! type), and returns `0` iff every result is bit-identical. It has NO idea which backend
//! `simd.rs` selected: no `cfg(target_feature)`, no backend module, no
//! intrinsic. The build (its `-Ctarget-cpu`, its target, its
//! `nightly-simd` feature) chooses the realization; this program only asks
//! whether that realization agrees with the definition.
//!
//! Return codes are distinct per assertion so a CI failure names the exact
//! op and shape: `0x1IM` / `0x2IM` = ternlog table `IM` on `U32x16` /
//! `U64x8`, `0x3xx` `U64x8` algebra, `0x4xx` `I32x16` compares, `0x5xx`
//! predicate→mask, `0x6xx` mask algebra, `0x7xx` care-match, `0x8xx` masked
//! reductions and blend, `0x9xx` `mask_shift_morton` (the Morton hex
//! neighbour shift, D-GTM-1m), `0xAxx` the gated `*_to_mask_under`
//! predicates (mask-risc `Pred { under }`, D-MRX-0), `0xBxx` `mask_set_range`
//! (the range WRITE, N1), `0xCxx` the unsigned `u8` / `u64` compare→mask
//! family (`eq`/`ne`/`gt`/`ge`/`lt`/`le`, N2/N3 — built earlier but never
//! exercised by this program until now), `0xDxx` the data-indexed
//! permutation/scatter family (`mask_gather_u32`/`mask_scatter_or_u32`/
//! `masked_group_sum_i32`/`masked_group_sum_i32_via`, for
//! the index-addressed permutation/scatter family); `0xD3x` the
//! index-addressed `masked_group_sum_i32_via` (two-hop zero-fallback); `0xD4x`
//! `eq_u32_via_to_mask` (the same index lane, packed as a predicate rather than
//! folded into a sum) and its ordered sibling `range_i32_via_to_mask`; `0xExx` the `F64x8` lane compares (all six relations
//! over every pair of 16 IEEE edge values: NaN, ±0, ±inf, subnormal); `0x73x` / `0x74x` / `0x750` the strided 16-byte register match (all sixteen
//! bytes; strides 16 / 20 / 32 / 512 from first offsets 0..15, care bits in
//! bytes 12..16); `0xFxx` the 16-lane byte vectors `I8x16` / `U8x16` (wrapping
//! `add`/`sub`, signed/unsigned `min`/`max`, the load/store round trips); `0x10xx`
//! the saturating narrows down the 512-bit ladder (`I32x16 → I16x32 → I8x64 /
//! U8x64`) and the `F32x16` ↔ `I32x16` casts; `0x11xx` `F32x16` / `F64x8`
//! `mul_add` rounding once, bit for bit against an exact integer reference (no
//! `mul_add`, so no libm in the binary); `0x12xx` the `I32x16` gemmlowp requantization
//! methods against an independent `i128` reference; `0x13xx` the NaN / presence
//! bijection (`not_nan_*_to_mask`, `nan_where_clear_*`, `presence_nan_mismatches_*`)
//! against a bit-pattern NaN reference; `0x139xx`–`0x13Cxx` the SQL comparisons over
//! a NULL=NaN lane and `mask_not_under` (SQL `NOT` under presence) against a
//! bit-pattern ordering; `0x17xx` the products with 4-bit weights. `main.rs` (native / qemu) and
//! `selfcheck()` (the wasm cdylib export, driven by `run.mjs`) both call
//! [`run`].

use ndarray::simd::{add_mul_f32, add_mul_f64, mul_add_f32, mul_add_f64, F32x8, F64x4};
use ndarray::simd::{
    blend_i32, count_gt_i32_at, count_set_at, eq_f32_to_mask, eq_f64_to_mask, eq_i32_to_mask, eq_i32_to_mask_under,
    eq_u32_strided_to_mask, eq_u32_to_mask, eq_u32_to_mask_under, eq_u32_via_to_mask, eq_u64_to_mask, eq_u8_to_mask,
    ge_f32_to_mask, ge_f64_to_mask, ge_i32_to_mask, ge_i32_to_mask_under, ge_u64_to_mask, ge_u8_to_mask,
    gt_f32_to_mask, gt_f64_to_mask, gt_i32_to_mask, gt_i32_to_mask_under, gt_u64_to_mask, gt_u8_to_mask,
    le_f32_to_mask, le_f64_to_mask, le_i32_to_mask, le_i32_to_mask_under, le_u64_to_mask, le_u8_to_mask,
    lt_f32_to_mask, lt_f64_to_mask, lt_i32_to_mask, lt_i32_to_mask_under, lt_u64_to_mask, lt_u8_to_mask, lut9, lut_u8,
    mask_all, mask_and, mask_and_assign, mask_andnot, mask_andnot_assign, mask_any, mask_gather_u32,
    mask_gather_u32_under, mask_not, mask_not_assign, mask_not_under, mask_or, mask_or_assign, mask_scatter_or_u16,
    mask_scatter_or_u32, mask_set_range, mask_shift_morton, mask_ternlog, mask_ternlog_any, mask_ternlog_assign,
    mask_ternlog_popcount, mask_xor, mask_xor_assign, masked_argmax_i32, masked_argmin_i32, masked_argminmax_i32,
    masked_group_sum_i32, masked_group_sum_i32_via, masked_key_run_count_u32, masked_max_i32, masked_min_i32,
    masked_strided_group_sum, masked_sum_i32, masked_sum_wrapping_add_i32, nan_where_clear_f32, nan_where_clear_f64,
    ne_f32_to_mask, ne_f64_to_mask, ne_i32_to_mask, ne_i32_to_mask_under, ne_u32_to_mask, ne_u32_to_mask_under,
    ne_u64_to_mask, ne_u8_to_mask, not_nan_f32_to_mask, not_nan_f64_to_mask, presence_nan_mismatches_f32,
    presence_nan_mismatches_f64, range_i32_via_to_mask, sum_i32_at, ternary_match_strided16_to_mask,
    ternary_match_strided_to_mask, ternary_match_u32_to_mask, ternary_match_u32_to_mask_under,
    ternary_match_u64_to_mask, ternary_match_u64_to_mask_under, ternlog, F32x16, F64x8, I16x32, I32x16, I8x16, I8x64,
    KeyRunCarry, LaneElement, MortonDir, U32x16, U64x8, U8x16, UnaryFn,
};

/// Number of check groups [`run`] executes (for the log line only).
pub const CHECKS: usize = 29;

/// The wasm export: identical to [`run`], `extern "C"` so `run.mjs` can call it.
#[no_mangle]
pub extern "C" fn selfcheck() -> u32 {
    run()
}

/// Run every group; `0` on success, else the code of the first failing assertion.
pub fn run() -> u32 {
    let groups: [fn() -> Result<(), u32>; CHECKS] = [
        check_ternlog_all_tables, check_u64x8_algebra, check_i32x16_compare, check_predicates_to_mask,
        check_mask_algebra, check_care_match, check_masked_reductions, check_blend, check_morton_shift,
        check_predicates_under, check_set_range, check_unsigned_compare_to_mask, check_gather_scatter_group,
        check_f64x8_compare, check_i8x16_u8x16_lanes, check_care_match16, check_narrow_ladder,
        check_mul_add_single_rounding, check_fixedpoint_requant, check_nan_presence_bijection,
        check_sql_null_predicates, check_lut9, check_lut_u8, check_position_folds, check_count_set_at,
        check_ieee_bit_exact, check_widen_i8, check_unary_fn, check_blocks4,
    ];
    for g in groups {
        if let Err(code) = g() {
            return code;
        }
    }
    0
}

/// The row lengths every slice-level check runs at: the empty mask, a single
/// row, one word minus one, exactly one word, one word plus one, and a
/// three-word mask with a partial tail.
const LENS: [usize; 6] = [0, 1, 63, 64, 65, 130];

/// Deterministic SplitMix64 so every realization sees the same operands.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn words_for(n: usize) -> usize {
    n.div_ceil(64)
}

/// Bit-serial ternlog reference: bit `i` of the result is `imm >> (a_i<<2 | b_i<<1 | c_i)`.
fn reference_ternlog_u64(imm: u32, a: u64, b: u64, c: u64) -> u64 {
    let mut r = 0u64;
    for bit in 0..64 {
        let idx = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1);
        r |= (((imm >> idx) & 1) as u64) << bit;
    }
    r
}

/// The reference mask writer every predicate is checked against: bit `i` of
/// word `i / 64` iff `pred(i)`, every other bit (tail and surplus words) zero.
fn reference_mask(n: usize, out_len: usize, pred: impl Fn(usize) -> bool) -> Vec<u64> {
    let mut w = vec![0u64; out_len];
    for i in 0..n {
        if pred(i) {
            w[i / 64] |= 1u64 << (i % 64);
        }
    }
    w
}

/// Mixed-sign `i32` operands with the extremes and equal pairs at every length.
fn i32_values(n: usize, rng: &mut SplitMix64) -> Vec<i32> {
    let fixed = [i32::MIN, i32::MAX, 0, -1, 1, 7, 7, -7, 100, -100];
    (0..n)
        .map(|i| if i < fixed.len() { fixed[i] } else { rng.next() as i32 })
        .collect()
}

fn u32_values(n: usize, rng: &mut SplitMix64) -> Vec<u32> {
    let fixed = [0, u32::MAX, 1, 0x8000_0000, 7, 7, 0xDEAD_BEEF];
    (0..n)
        .map(|i| if i < fixed.len() { fixed[i] } else { rng.next() as u32 })
        .collect()
}

// ── 0x1xx / 0x2xx: ternlog, all 256 tables, both lane widths ────────────────

fn check_ternlog_all_tables() -> Result<(), u32> {
    let u32_triples: [([u32; 16], [u32; 16], [u32; 16]); 2] = [
        ([0xF0F0_F0F0; 16], [0xCCCC_CCCC; 16], [0xAAAA_AAAA; 16]),
        (
            [
                0x0000_0000, 0xFFFF_FFFF, 0x0000_0001, 0x8000_0000, 0x1234_5678, 0x9ABC_DEF0, 0xDEAD_BEEF, 0xCAFE_BABE,
                0x0F0F_0F0F, 0xF0F0_F0F0, 0x5555_5555, 0xAAAA_AAAA, 0x0000_00FF, 0xFF00_0000, 0x0101_0101, 0x8080_8080,
            ],
            [
                0x9E37_79B9, 0x1111_1111, 0xDEAD_C0DE, 0x0BAD_F00D, 0x7FFF_FFFF, 0x0000_0000, 0xFFFF_FFFF, 0x1357_9BDF,
                0x2468_ACE0, 0xFEDC_BA98, 0x0000_0010, 0x0000_001F, 0xABCD_EF01, 0x1020_4080, 0x0F0F_F0F0, 0xC0DE_CAFE,
            ],
            [
                0x1357_9BDF, 0xC0DE_CAFE, 0x0000_0000, 0xFFFF_FFFF, 0xA5A5_A5A5, 0x5A5A_5A5A, 0x0000_8000, 0x8000_0001,
                0x7777_7777, 0x8888_8888, 0x0F0F_0F0F, 0xF0F0_F0F0, 0x1234_5678, 0x8765_4321, 0xFFFF_0000, 0x0000_FFFF,
            ],
        ),
    ];
    let u64_triples: [([u64; 8], [u64; 8], [u64; 8]); 2] = [
        ([0xF0F0_F0F0_F0F0_F0F0; 8], [0xCCCC_CCCC_CCCC_CCCC; 8], [0xAAAA_AAAA_AAAA_AAAA; 8]),
        (
            [
                0,
                u64::MAX,
                1,
                1 << 63,
                0x1234_5678_9ABC_DEF0,
                0xDEAD_BEEF_CAFE_BABE,
                0x0F0F_0F0F_F0F0_F0F0,
                0x5555_AAAA_5555_AAAA,
            ],
            [
                0x9E37_79B9_7F4A_7C15,
                0x1111_1111_1111_1111,
                0xDEAD_C0DE_0BAD_F00D,
                u64::MAX,
                0,
                0x1357_9BDF_2468_ACE0,
                0xFEDC_BA98_7654_3210,
                0xC0DE_CAFE_C0DE_CAFE,
            ],
            [
                0x1357_9BDF_1357_9BDF,
                0,
                u64::MAX,
                0xA5A5_A5A5_5A5A_5A5A,
                0x8000_0000_0000_0001,
                0x7777_7777_8888_8888,
                0xFFFF_0000_0000_FFFF,
                0x0123_4567_89AB_CDEF,
            ],
        ),
    ];

    macro_rules! check_imm {
        ($imm:expr) => {{
            const IMM: i32 = $imm;
            for (a, b, c) in &u32_triples {
                let got = U32x16::from_array(*a)
                    .ternlog::<IMM>(U32x16::from_array(*b), U32x16::from_array(*c))
                    .to_array();
                for i in 0..16 {
                    let want = reference_ternlog_u64(IMM as u32, a[i] as u64, b[i] as u64, c[i] as u64) as u32;
                    if got[i] != want {
                        return Err(0x100 | IMM as u32);
                    }
                }
            }
            for (a, b, c) in &u64_triples {
                let got = U64x8::from_array(*a)
                    .ternlog::<IMM>(U64x8::from_array(*b), U64x8::from_array(*c))
                    .to_array();
                for i in 0..8 {
                    if got[i] != reference_ternlog_u64(IMM as u32, a[i], b[i], c[i]) {
                        return Err(0x200 | IMM as u32);
                    }
                }
            }
        }};
    }
    macro_rules! check_row {
        ($hi:expr) => {
            check_imm!($hi * 16 + 0);
            check_imm!($hi * 16 + 1);
            check_imm!($hi * 16 + 2);
            check_imm!($hi * 16 + 3);
            check_imm!($hi * 16 + 4);
            check_imm!($hi * 16 + 5);
            check_imm!($hi * 16 + 6);
            check_imm!($hi * 16 + 7);
            check_imm!($hi * 16 + 8);
            check_imm!($hi * 16 + 9);
            check_imm!($hi * 16 + 10);
            check_imm!($hi * 16 + 11);
            check_imm!($hi * 16 + 12);
            check_imm!($hi * 16 + 13);
            check_imm!($hi * 16 + 14);
            check_imm!($hi * 16 + 15);
        };
    }
    check_row!(0);
    check_row!(1);
    check_row!(2);
    check_row!(3);
    check_row!(4);
    check_row!(5);
    check_row!(6);
    check_row!(7);
    check_row!(8);
    check_row!(9);
    check_row!(10);
    check_row!(11);
    check_row!(12);
    check_row!(13);
    check_row!(14);
    check_row!(15);
    Ok(())
}

// ── 0x3xx: U64x8 algebra (the operators the bulk mask ops ride) ─────────────

fn check_u64x8_algebra() -> Result<(), u32> {
    let a_arr: [u64; 8] = [
        0,
        u64::MAX,
        1 << 63,
        0xF0F0_F0F0_F0F0_F0F0,
        0x1234_5678_9ABC_DEF0,
        1,
        0xDEAD_BEEF_CAFE_BABE,
        0x5555_AAAA_5555_AAAA,
    ];
    let b_arr: [u64; 8] = [
        u64::MAX,
        0,
        1 << 63,
        0xCCCC_CCCC_CCCC_CCCC,
        0x0FED_CBA9_8765_4321,
        1,
        0xC0DE_CAFE_C0DE_CAFE,
        0xAAAA_5555_AAAA_5555,
    ];
    let (a, b) = (U64x8::from_array(a_arr), U64x8::from_array(b_arr));
    if a.to_array() != a_arr {
        return Err(0x300);
    }
    let mut back = [0u64; 8];
    U64x8::from_slice(&a_arr).copy_to_slice(&mut back);
    if back != a_arr {
        return Err(0x301);
    }
    let (and, or, xor, not, andnot) =
        ((a & b).to_array(), (a | b).to_array(), (a ^ b).to_array(), (!a).to_array(), a.andnot(b).to_array());
    let pop = a.popcnt().to_array();
    let mut hamming = 0u64;
    for i in 0..8 {
        if and[i] != a_arr[i] & b_arr[i] {
            return Err(0x302);
        }
        if or[i] != a_arr[i] | b_arr[i] {
            return Err(0x303);
        }
        if xor[i] != a_arr[i] ^ b_arr[i] {
            return Err(0x304);
        }
        if not[i] != !a_arr[i] {
            return Err(0x305);
        }
        if andnot[i] != a_arr[i] & !b_arr[i] {
            return Err(0x306);
        }
        if pop[i] != a_arr[i].count_ones() as u64 {
            return Err(0x307);
        }
        hamming += (a_arr[i] ^ b_arr[i]).count_ones() as u64;
    }
    if a.xor_popcount(b) != hamming {
        return Err(0x308);
    }
    for &n in &[0u32, 1, 7, 31, 32, 63] {
        let (l, r) = (a.rotate_left(n).to_array(), a.rotate_right(n).to_array());
        for i in 0..8 {
            if l[i] != a_arr[i].rotate_left(n) {
                return Err(0x309);
            }
            if r[i] != a_arr[i].rotate_right(n) {
                return Err(0x30A);
            }
        }
    }
    let mut sum = 0u64;
    for &x in &a_arr {
        sum = sum.wrapping_add(x);
    }
    if a.reduce_sum() != sum {
        return Err(0x30B);
    }
    if (a + b).to_array() != core::array::from_fn(|i| a_arr[i].wrapping_add(b_arr[i])) {
        return Err(0x30C);
    }
    if (a - b).to_array() != core::array::from_fn(|i| a_arr[i].wrapping_sub(b_arr[i])) {
        return Err(0x30D);
    }
    if !(a == U64x8::from_array(a_arr)) || a == b {
        return Err(0x30E);
    }
    Ok(())
}

// ── 0x4xx: I32x16 compares and reductions (the ordered-predicate primitive) ─

fn check_i32x16_compare() -> Result<(), u32> {
    let a_arr: [i32; 16] =
        [i32::MIN, i32::MAX, 0, -1, 1, -2, 7, 7, 100, -100, 0x7FFF_0000, -0x7FFF_0000, 42, -42, 2, -3];
    let b_arr: [i32; 16] =
        [i32::MIN, i32::MAX, 0, 0, -1, -2, 7, 8, -100, 100, -0x7FFF_0000, 0x7FFF_0000, 41, -41, -3, 2];
    let (a, b) = (I32x16::from_array(a_arr), I32x16::from_array(b_arr));
    if a.to_array() != a_arr {
        return Err(0x400);
    }
    let gt = a.gt_bitmask(b);
    let ge0 = a.cmpge_zero_mask();
    for i in 0..16 {
        if ((gt >> i) & 1 == 1) != (a_arr[i] > b_arr[i]) {
            return Err(0x401);
        }
        if ((ge0 >> i) & 1 == 1) != (a_arr[i] >= 0) {
            return Err(0x402);
        }
    }
    if a.simd_min(b).to_array() != core::array::from_fn(|i| a_arr[i].min(b_arr[i])) {
        return Err(0x403);
    }
    if a.simd_max(b).to_array() != core::array::from_fn(|i| a_arr[i].max(b_arr[i])) {
        return Err(0x404);
    }
    if a.reduce_min() != i32::MIN || a.reduce_max() != i32::MAX {
        return Err(0x405);
    }
    // Extremes in EVERY lane position, so a reduction tree that drops a lane
    // (the 16→8→4→2→1 ladders) is caught wherever the drop happens.
    for lane in 0..16 {
        let mut arr = [0i32; 16];
        arr[lane] = i32::MIN;
        arr[(lane + 5) % 16] = i32::MAX;
        let v = I32x16::from_array(arr);
        if v.reduce_min() != i32::MIN || v.reduce_max() != i32::MAX {
            return Err(0x406);
        }
    }
    let mut sum = 0i32;
    for &x in &a_arr {
        sum = sum.wrapping_add(x);
    }
    if a.reduce_sum() != sum {
        return Err(0x407);
    }
    if !(a == I32x16::from_array(a_arr)) || a == b {
        return Err(0x408);
    }
    Ok(())
}

// ── 0xExx: F64x8 lane compares — every pair of IEEE edge values ─────────────
//
// All six relations against plain scalar `f64` operators. The edge set covers
// NaN (positive, negative, payload-carrying), ±0, ±inf, the extremes and a
// subnormal. Expected semantics are IEEE-754 / Rust's own: `==`,`<`,`>`,`<=`,
// `>=` are ORDERED (false if either operand is NaN), `!=` is UNORDERED (true
// if either is NaN), and `+0.0 == -0.0`. The mask is read back through
// `select`, the only accessor every realization of `F64Mask8` shares.

fn f64_mask_bits(m: impl FnOnce(F64x8, F64x8) -> F64x8) -> u8 {
    let lanes = m(F64x8::splat(1.0), F64x8::splat(0.0)).to_array();
    let mut bits = 0u8;
    for (i, &v) in lanes.iter().enumerate() {
        if v == 1.0 {
            bits |= 1 << i;
        }
    }
    bits
}

fn check_f64x8_compare() -> Result<(), u32> {
    let edges: [f64; 16] = [
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7FF0_0000_0000_0001), // signalling-pattern NaN with payload
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        f64::from_bits(1), // smallest subnormal
        1.0,
        -1.0,
        1.0 + f64::EPSILON,
        0.5,
        1.0,
    ];
    let mut pairs = 0u32;
    for chunk in 0..(16 * 16 / 8) {
        let mut a_arr = [0.0f64; 8];
        let mut b_arr = [0.0f64; 8];
        for lane in 0..8 {
            let k = chunk * 8 + lane;
            a_arr[lane] = edges[k / 16];
            b_arr[lane] = edges[k % 16];
        }
        let (a, b) = (F64x8::from_array(a_arr), F64x8::from_array(b_arr));
        let expect = |rel: fn(f64, f64) -> bool| -> u8 {
            let mut bits = 0u8;
            for lane in 0..8 {
                if rel(a_arr[lane], b_arr[lane]) {
                    bits |= 1 << lane;
                }
            }
            bits
        };
        let got = [
            f64_mask_bits(|t, f| a.simd_eq(b).select(t, f)),
            f64_mask_bits(|t, f| a.simd_ne(b).select(t, f)),
            f64_mask_bits(|t, f| a.simd_lt(b).select(t, f)),
            f64_mask_bits(|t, f| a.simd_le(b).select(t, f)),
            f64_mask_bits(|t, f| a.simd_gt(b).select(t, f)),
            f64_mask_bits(|t, f| a.simd_ge(b).select(t, f)),
        ];
        let want = [
            expect(|x, y| x == y),
            expect(|x, y| x != y),
            expect(|x, y| x < y),
            expect(|x, y| x <= y),
            expect(|x, y| x > y),
            expect(|x, y| x >= y),
        ];
        for rel in 0..6 {
            if got[rel] != want[rel] {
                return Err(0xE00 | rel as u32);
            }
        }
        pairs += 8;
    }
    // Anti-vacuity: every one of the 16 x 16 edge pairs was checked.
    if pairs != 256 {
        return Err(0xE0F);
    }
    Ok(())
}

// ── 0xFxx: I8x16 / U8x16 lane arithmetic — wrapping add/sub, min/max ────────
//
// Every op is checked lane-for-lane against scalar `wrapping_add` /
// `wrapping_sub` / `min` / `max`. Each operand vector has 16 DISTINCT lanes,
// so a lane permutation (a swapped half, a reversed load) cannot pass, and
// the edge values `MIN`/`MAX`/`-1`/`0`/`1` (i8) and `0`/`255`/`1`/`128` (u8)
// sit in pairs that overflow both ways: `MAX+1`, `MIN-1`, `MIN+MIN`,
// `255+1`, `0-1`. A saturating implementation fails here; so does a signed
// `min` on the unsigned type (128 vs 1). Only facade methods every arm ships
// are used: no `cmp_gt`, no `==` on the vector types.

fn check_i8x16_u8x16_lanes() -> Result<(), u32> {
    // Lane pairs that wrap: i8 A[1]+B[1] = MAX+1, A[0]-C[0] = MIN-1,
    // A[0]+A[0] = MIN+MIN; u8 C[1]+A[1] = 255+1, A[0]-B[0] = 0-1, and
    // A[3]=128 vs D[3]=1 separates unsigned from signed min/max.
    let i8_vecs: [[i8; 16]; 4] = [
        [i8::MIN, i8::MAX, -1, 0, 1, 2, -2, 64, -64, 100, -100, 124, -125, 42, 7, -7],
        [i8::MAX, 1, i8::MIN, -1, 0, 126, -127, 65, -65, 27, -29, 5, -5, 8, -8, 3],
        [1, i8::MIN, 0, i8::MAX, -1, 3, -3, 11, -11, 13, -13, 99, -99, 50, -50, 20],
        [-1, i8::MAX, 1, i8::MIN, 0, -2, 2, -127, 126, -64, 63, -100, 99, 9, -9, 17],
    ];
    let u8_vecs: [[u8; 16]; 4] = [
        [0, 255, 1, 128, 2, 254, 127, 129, 64, 192, 10, 200, 33, 77, 5, 250],
        [1, 0, 255, 127, 253, 3, 128, 126, 191, 65, 246, 56, 34, 78, 6, 249],
        [255, 1, 128, 0, 254, 2, 129, 127, 63, 193, 11, 199, 32, 76, 4, 251],
        [128, 129, 0, 1, 3, 253, 255, 254, 190, 66, 245, 57, 35, 79, 7, 248],
    ];
    // Lane distinctness of the fixtures is a precondition, not an assumption.
    for v in &i8_vecs {
        for i in 0..16 {
            for j in (i + 1)..16 {
                if v[i] == v[j] {
                    return Err(0xF0E);
                }
            }
        }
    }
    for v in &u8_vecs {
        for i in 0..16 {
            for j in (i + 1)..16 {
                if v[i] == v[j] {
                    return Err(0xF0E);
                }
            }
        }
    }

    let mut i8_wrapped = 0u32;
    let mut u8_wrapped = 0u32;

    for a_arr in &i8_vecs {
        let a = I8x16::from_array(*a_arr);
        if a.to_array() != *a_arr {
            return Err(0xF00);
        }
        for b_arr in &i8_vecs {
            let b = I8x16::from_array(*b_arr);
            let add = a.add(b).to_array();
            let sub = a.sub(b).to_array();
            let min = a.min(b).to_array();
            let max = a.max(b).to_array();
            for i in 0..16 {
                if add[i] != a_arr[i].wrapping_add(b_arr[i]) {
                    return Err(0xF01);
                }
                if sub[i] != a_arr[i].wrapping_sub(b_arr[i]) {
                    return Err(0xF02);
                }
                if min[i] != a_arr[i].min(b_arr[i]) {
                    return Err(0xF03);
                }
                if max[i] != a_arr[i].max(b_arr[i]) {
                    return Err(0xF04);
                }
                if a_arr[i].checked_add(b_arr[i]).is_none() || a_arr[i].checked_sub(b_arr[i]).is_none() {
                    i8_wrapped += 1;
                }
            }
        }
    }
    // The named wrap cases, explicitly: MAX+1, MIN-1, MIN+MIN.
    let w = I8x16::splat(i8::MAX).add(I8x16::splat(1)).to_array();
    let x = I8x16::splat(i8::MIN).sub(I8x16::splat(1)).to_array();
    let y = I8x16::splat(i8::MIN).add(I8x16::splat(i8::MIN)).to_array();
    if w != [i8::MIN; 16] || x != [i8::MAX; 16] || y != [0i8; 16] {
        return Err(0xF05);
    }

    for a_arr in &u8_vecs {
        let a = U8x16::from_array(*a_arr);
        if a.to_array() != *a_arr {
            return Err(0xF10);
        }
        for b_arr in &u8_vecs {
            let b = U8x16::from_array(*b_arr);
            let add = a.add(b).to_array();
            let sub = a.sub(b).to_array();
            let min = a.min(b).to_array();
            let max = a.max(b).to_array();
            for i in 0..16 {
                if add[i] != a_arr[i].wrapping_add(b_arr[i]) {
                    return Err(0xF11);
                }
                if sub[i] != a_arr[i].wrapping_sub(b_arr[i]) {
                    return Err(0xF12);
                }
                if min[i] != a_arr[i].min(b_arr[i]) {
                    return Err(0xF13);
                }
                if max[i] != a_arr[i].max(b_arr[i]) {
                    return Err(0xF14);
                }
                if a_arr[i].checked_add(b_arr[i]).is_none() || a_arr[i].checked_sub(b_arr[i]).is_none() {
                    u8_wrapped += 1;
                }
            }
        }
    }
    // 255+1 and 0-1, explicitly; and unsigned ordering: max(128, 1) is 128.
    let w = U8x16::splat(255).add(U8x16::splat(1)).to_array();
    let x = U8x16::splat(0).sub(U8x16::splat(1)).to_array();
    let m = U8x16::splat(128).max(U8x16::splat(1)).to_array();
    if w != [0u8; 16] || x != [255u8; 16] || m != [128u8; 16] {
        return Err(0xF15);
    }

    // Anti-vacuity: the fixtures really overflowed, in both types.
    if i8_wrapped == 0 || u8_wrapped == 0 {
        return Err(0xF0F);
    }

    // from_slice reads the FIRST 16 of a longer slice; copy_to_slice writes
    // exactly the first 16 and leaves the rest untouched.
    let long_i8: [i8; 20] = core::array::from_fn(|i| (i as i8).wrapping_mul(13).wrapping_sub(100));
    let want_i8: [i8; 16] = core::array::from_fn(|i| long_i8[i]);
    if I8x16::from_slice(&long_i8).to_array() != want_i8 {
        return Err(0xF20);
    }
    let mut out_i8 = [99i8; 20];
    I8x16::from_array(want_i8).copy_to_slice(&mut out_i8);
    if out_i8[..16] != want_i8 || out_i8[16..] != [99i8; 4] {
        return Err(0xF21);
    }
    let long_u8: [u8; 20] = core::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(200));
    let want_u8: [u8; 16] = core::array::from_fn(|i| long_u8[i]);
    if U8x16::from_slice(&long_u8).to_array() != want_u8 {
        return Err(0xF22);
    }
    let mut out_u8 = [99u8; 20];
    U8x16::from_array(want_u8).copy_to_slice(&mut out_u8);
    if out_u8[..16] != want_u8 || out_u8[16..] != [99u8; 4] {
        return Err(0xF23);
    }

    // zero() is splat(0), and splat fills every lane.
    if I8x16::zero().to_array() != I8x16::splat(0).to_array() || I8x16::zero().to_array() != [0i8; 16] {
        return Err(0xF30);
    }
    if U8x16::zero().to_array() != U8x16::splat(0).to_array() || U8x16::zero().to_array() != [0u8; 16] {
        return Err(0xF31);
    }
    if I8x16::splat(-7).to_array() != [-7i8; 16] || U8x16::splat(201).to_array() != [201u8; 16] {
        return Err(0xF32);
    }
    Ok(())
}

// ── 0x5xx: predicate → mask, every tail shape, full-overwrite + zero tail ────

fn check_predicates_to_mask() -> Result<(), u32> {
    let mut rng = SplitMix64(0x5EED_0000_0001);
    for &n in &LENS {
        // One surplus word beyond ceil(n/64) so the "surplus words are written
        // zero" half of the contract is observable, pre-filled with garbage so
        // a writer that ORs instead of overwriting is caught.
        let out_len = words_for(n) + 1;
        let vals = i32_values(n, &mut rng);
        let uvals = u32_values(n, &mut rng);
        let thresholds = [i32::MIN, -1, 0, 1, 7, i32::MAX];
        let mut out = vec![u64::MAX; out_len];
        for (k, &t) in thresholds.iter().enumerate() {
            let k = k as u32;
            macro_rules! pred {
                ($f:ident, $op:tt, $code:expr) => {{
                    out.iter_mut().for_each(|w| *w = u64::MAX);
                    $f(&vals, t, &mut out);
                    if out != reference_mask(n, out_len, |i| vals[i] $op t) {
                        return Err($code | k);
                    }
                }};
            }
            pred!(eq_i32_to_mask, ==, 0x500);
            pred!(ne_i32_to_mask, !=, 0x510);
            pred!(lt_i32_to_mask, <, 0x520);
            pred!(le_i32_to_mask, <=, 0x530);
            pred!(gt_i32_to_mask, >, 0x540);
            pred!(ge_i32_to_mask, >=, 0x550);
        }
        for (k, &needle) in [0u32, 7, u32::MAX, 0x8000_0000].iter().enumerate() {
            let k = k as u32;
            out.iter_mut().for_each(|w| *w = u64::MAX);
            eq_u32_to_mask(&uvals, needle, &mut out);
            if out != reference_mask(n, out_len, |i| uvals[i] == needle) {
                return Err(0x560 | k);
            }
            out.iter_mut().for_each(|w| *w = u64::MAX);
            ne_u32_to_mask(&uvals, needle, &mut out);
            if out != reference_mask(n, out_len, |i| uvals[i] != needle) {
                return Err(0x570 | k);
            }
        }
        // Strided: a u32 at byte 4 of every 16-byte record.
        let mut bytes = vec![0u8; n * 16 + 3];
        for i in 0..n {
            bytes[4 + i * 16..8 + i * 16].copy_from_slice(&uvals[i].to_le_bytes());
        }
        out.iter_mut().for_each(|w| *w = u64::MAX);
        eq_u32_strided_to_mask(&bytes, 4, 16, n, 7, &mut out);
        if out != reference_mask(n, out_len, |i| uvals[i] == 7) {
            return Err(0x580);
        }
    }
    Ok(())
}

// ── 0xAxx: the gated predicates — `out = pred & under`, survivor-word skip ──

/// Every `*_to_mask_under` against `reference_mask(n, out_len, |i| pred(i) &&
/// gate_bit(i))`. The gate is built with every other word forced to ZERO (so
/// the skip path is exercised on every length > 64 — 65 and 130 here) and
/// random bits elsewhere INCLUDING, at lengths whose last word index is even
/// (1, 63, 130), that word's bits past `n` — the reference reads the gate BIT
/// for row `i`, so a phantom past `n` never enters it, and the primitive must
/// agree. One surplus out word pre-filled `u64::MAX` catches an OR-er.
fn check_predicates_under() -> Result<(), u32> {
    let mut rng = SplitMix64(0x5EED_0000_00A0);
    for &n in &LENS {
        let out_len = words_for(n) + 1;
        let vals = i32_values(n, &mut rng);
        let uvals = u32_values(n, &mut rng);
        let vals64: Vec<u64> = (0..n).map(|_| rng.next() % 16).collect();
        let gate: Vec<u64> = (0..words_for(n))
            .map(|w| if w % 2 == 1 { 0 } else { rng.next() | 1 })
            .collect();
        let gate_bit = |i: usize| (gate[i / 64] >> (i % 64)) & 1 == 1;
        let mut out = vec![u64::MAX; out_len];
        let thresholds = [i32::MIN, -1, 0, 7, i32::MAX];
        for (k, &t) in thresholds.iter().enumerate() {
            let k = k as u32;
            macro_rules! pred {
                ($f:ident, $op:tt, $code:expr) => {{
                    out.iter_mut().for_each(|w| *w = u64::MAX);
                    $f(&vals, t, &gate, &mut out);
                    if out != reference_mask(n, out_len, |i| vals[i] $op t && gate_bit(i)) {
                        return Err($code | k);
                    }
                }};
            }
            pred!(gt_i32_to_mask_under, >, 0xA00);
            pred!(lt_i32_to_mask_under, <, 0xA10);
            pred!(ge_i32_to_mask_under, >=, 0xA20);
            pred!(le_i32_to_mask_under, <=, 0xA30);
            pred!(ne_i32_to_mask_under, !=, 0xA40);
            pred!(eq_i32_to_mask_under, ==, 0xA50);
        }
        for (k, &needle) in [0u32, 7, u32::MAX, 0x8000_0000].iter().enumerate() {
            let k = k as u32;
            out.iter_mut().for_each(|w| *w = u64::MAX);
            eq_u32_to_mask_under(&uvals, needle, &gate, &mut out);
            if out != reference_mask(n, out_len, |i| uvals[i] == needle && gate_bit(i)) {
                return Err(0xA60 | k);
            }
            out.iter_mut().for_each(|w| *w = u64::MAX);
            ne_u32_to_mask_under(&uvals, needle, &gate, &mut out);
            if out != reference_mask(n, out_len, |i| uvals[i] != needle && gate_bit(i)) {
                return Err(0xA70 | k);
            }
        }
        for (k, &(pattern, care)) in [(0b1010u32, 0b1011u32), (7, u32::MAX), (0, 0)]
            .iter()
            .enumerate()
        {
            let k = k as u32;
            out.iter_mut().for_each(|w| *w = u64::MAX);
            ternary_match_u32_to_mask_under(&uvals, pattern, care, &gate, &mut out);
            if out != reference_mask(n, out_len, |i| (uvals[i] ^ pattern) & care == 0 && gate_bit(i)) {
                return Err(0xA80 | k);
            }
            let (p64, c64) = (u64::from(pattern), u64::from(care));
            out.iter_mut().for_each(|w| *w = u64::MAX);
            ternary_match_u64_to_mask_under(&vals64, p64, c64, &gate, &mut out);
            if out != reference_mask(n, out_len, |i| (vals64[i] ^ p64) & c64 == 0 && gate_bit(i)) {
                return Err(0xA90 | k);
            }
        }
    }
    Ok(())
}

// ── 0x6xx: mask algebra, in-place forms, ternlog over slices, any / all ─────

/// Word counts for the mask-algebra group. `LENS` are ROW counts, and at 130
/// rows a mask is only 3 words — below one `U64x8` chunk — so iterating `LENS`
/// here would run the padded tail of every word op and never its `as_chunks`
/// body (savant-architect, PR #306). These counts straddle the 8-word chunk
/// boundary and cover every tail length 1..=7.
const WORD_LENS: [usize; 14] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31];

/// Row counts for the mask-algebra group: every full-word count in
/// `WORD_LENS`, plus, for each non-zero word count, three partially-live
/// final words (63, 32 and 1 live bits). The full-word counts keep the
/// `as_chunks` bodies covered; the partial ones are the ONLY inputs that
/// reach the tail branches of `mask_not` / `mask_not_assign` / `mask_all` and
/// the tail-only `mask_any` check below — with `n` always `nw * 64`, that
/// branch was dead and a backend mishandling tail bits would still have
/// passed (CodeRabbit on PR #306).
fn row_lens() -> Vec<usize> {
    let mut v = Vec::with_capacity(WORD_LENS.len() * 4);
    for &nw in &WORD_LENS {
        v.push(nw * 64);
        if nw > 0 {
            v.push(nw * 64 - 1);
            v.push(nw * 64 - 32);
            v.push(nw * 64 - 63);
        }
    }
    v
}

fn check_mask_algebra() -> Result<(), u32> {
    let mut rng = SplitMix64(0x6000_0000_0002);
    for n in row_lens() {
        let nw = words_for(n);
        // Conforming inputs: random bits with the tail beyond `n` cleared.
        let tail_mask = |i: usize| -> u64 {
            let live = n.saturating_sub(i * 64).min(64);
            if live == 64 {
                u64::MAX
            } else {
                (1u64 << live) - 1
            }
        };
        let a: Vec<u64> = (0..nw).map(|i| rng.next() & tail_mask(i)).collect();
        let b: Vec<u64> = (0..nw).map(|i| rng.next() & tail_mask(i)).collect();
        let c: Vec<u64> = (0..nw).map(|i| rng.next() & tail_mask(i)).collect();
        let mut dst = vec![u64::MAX; nw];

        mask_and(&a, &b, &mut dst);
        if dst.iter().zip(&a).zip(&b).any(|((&d, &x), &y)| d != x & y) {
            return Err(0x600);
        }
        mask_or(&a, &b, &mut dst);
        if dst.iter().zip(&a).zip(&b).any(|((&d, &x), &y)| d != x | y) {
            return Err(0x601);
        }
        mask_xor(&a, &b, &mut dst);
        if dst.iter().zip(&a).zip(&b).any(|((&d, &x), &y)| d != x ^ y) {
            return Err(0x602);
        }
        mask_andnot(&a, &b, &mut dst);
        if dst.iter().zip(&a).zip(&b).any(|((&d, &x), &y)| d != x & !y) {
            return Err(0x603);
        }
        mask_not(&a, n, &mut dst);
        if dst
            .iter()
            .enumerate()
            .any(|(i, &d)| d != !a[i] & tail_mask(i))
        {
            return Err(0x604);
        }
        // In-place forms agree with the out-of-place ones.
        let mut t = a.clone();
        mask_and_assign(&mut t, &b);
        if t.iter().zip(&a).zip(&b).any(|((&d, &x), &y)| d != x & y) {
            return Err(0x605);
        }
        let mut t = a.clone();
        mask_or_assign(&mut t, &b);
        if t.iter().zip(&a).zip(&b).any(|((&d, &x), &y)| d != x | y) {
            return Err(0x606);
        }
        let mut t = a.clone();
        mask_xor_assign(&mut t, &b);
        if t.iter().zip(&a).zip(&b).any(|((&d, &x), &y)| d != x ^ y) {
            return Err(0x607);
        }
        let mut t = a.clone();
        mask_andnot_assign(&mut t, &b);
        if t.iter().zip(&a).zip(&b).any(|((&d, &x), &y)| d != x & !y) {
            return Err(0x608);
        }
        let mut t = a.clone();
        mask_not_assign(&mut t, n);
        if t.iter()
            .enumerate()
            .any(|(i, &d)| d != !a[i] & tail_mask(i))
        {
            return Err(0x609);
        }
        // Slice-level ternlog at the named immediates plus the two constant
        // tables and the odd-parity one.
        macro_rules! slice_ternlog {
            ($imm:expr, $code:expr) => {{
                const IMM: i32 = $imm;
                mask_ternlog::<IMM>(&a, &b, &c, &mut dst);
                for i in 0..nw {
                    if dst[i] != reference_ternlog_u64(IMM as u32, a[i], b[i], c[i]) {
                        return Err($code);
                    }
                }
                let mut t = a.clone();
                mask_ternlog_assign::<IMM>(&mut t, &b, &c);
                if t != dst {
                    return Err($code | 0x8);
                }
                // The no-mask folds equal the materializing pair they replace.
                let want: u64 = dst.iter().map(|w| u64::from(w.count_ones())).sum();
                if mask_ternlog_popcount::<IMM>(&a, &b, &c) != want {
                    return Err($code | 0x80);
                }
                if mask_ternlog_any::<IMM>(&a, &b, &c) != mask_any(&dst) {
                    return Err($code | 0x40);
                }
            }};
        }
        slice_ternlog!(ternlog::AND2_OR, 0x610);
        slice_ternlog!(ternlog::XOR_AND, 0x611);
        slice_ternlog!(ternlog::MAJ3, 0x612);
        slice_ternlog!(ternlog::AND3, 0x613);
        slice_ternlog!(ternlog::OR3, 0x614);
        slice_ternlog!(0x00, 0x615);
        slice_ternlog!(0xFF, 0x616);
        slice_ternlog!(0x96, 0x617);

        // any / all on the tail shapes: all-zero, all-live-set, one bit
        // missing (the LAST live row), and a set bit ONLY in the tail (a
        // non-conforming mask, which `any` must still see and `all` ignore).
        let zero = vec![0u64; nw];
        let full: Vec<u64> = (0..nw).map(tail_mask).collect();
        if mask_any(&zero) {
            return Err(0x620);
        }
        if mask_any(&full) != (n > 0) {
            return Err(0x621);
        }
        if !mask_all(&zero, 0) || !mask_all(&full, n) {
            return Err(0x622);
        }
        if n > 0 {
            if mask_all(&zero, n) {
                return Err(0x623);
            }
            let mut missing = full.clone();
            missing[(n - 1) / 64] &= !(1u64 << ((n - 1) % 64));
            if mask_all(&missing, n) || (n > 1 && !mask_any(&missing)) {
                return Err(0x624);
            }
            if !n.is_multiple_of(64) {
                let mut tail_only = zero.clone();
                tail_only[nw - 1] = 1u64 << (n % 64);
                if !mask_any(&tail_only) || mask_all(&tail_only, n) {
                    return Err(0x625);
                }
            }
        }
    }
    Ok(())
}

// ── 0x7xx: care-masked matches — contiguous u32 / u64 and the strided 12-byte register ──

fn check_care_match() -> Result<(), u32> {
    let mut rng = SplitMix64(0x7000_0000_0003);
    let cases_u32: [(u32, u32); 5] = [
        (0, 0),
        (7, u32::MAX),
        (0xDEAD_BEEF, 0xFFFF_0000),
        (0x8000_0000, 0x8000_0000),
        (0x1234_5678, 0x0F0F_0F0F),
    ];
    for &n in &LENS {
        let out_len = words_for(n) + 1;
        let vals = u32_values(n, &mut rng);
        let vals64: Vec<u64> = (0..n)
            .map(|i| if i % 3 == 0 { vals[i] as u64 } else { rng.next() })
            .collect();
        let mut out = vec![u64::MAX; out_len];
        for (k, &(pattern, care)) in cases_u32.iter().enumerate() {
            out.iter_mut().for_each(|w| *w = u64::MAX);
            ternary_match_u32_to_mask(&vals, pattern, care, &mut out);
            if out != reference_mask(n, out_len, |i| (vals[i] ^ pattern) & care == 0) {
                return Err(0x700 | k as u32);
            }
            let (p64, c64) = ((pattern as u64) << 32 | pattern as u64, (care as u64) << 32 | care as u64);
            out.iter_mut().for_each(|w| *w = u64::MAX);
            ternary_match_u64_to_mask(&vals64, p64, c64, &mut out);
            if out != reference_mask(n, out_len, |i| (vals64[i] ^ p64) & c64 == 0) {
                return Err(0x710 | k as u32);
            }
        }
        // Strided 12-byte register at byte 4 of each 16-byte facet; every
        // third record is forced to match on the cared bytes.
        let mut bytes = vec![0u8; n * 16 + 5];
        let pattern: [u8; 12] = [0xA5, 0x00, 0x5A, 0xFF, 0x01, 0x02, 0x03, 0x04, 0x80, 0x7F, 0x10, 0x20];
        let care: [u8; 12] = [0xFF, 0x00, 0x0F, 0xFF, 0xFF, 0x00, 0xFF, 0x00, 0x80, 0x7F, 0xFF, 0xFF];
        for i in 0..n {
            let reg = &mut bytes[4 + i * 16..16 + i * 16];
            for (k, b) in reg.iter_mut().enumerate() {
                *b = if i % 3 == 0 {
                    pattern[k] ^ (!care[k] & (rng.next() as u8))
                } else {
                    rng.next() as u8
                };
            }
        }
        out.iter_mut().for_each(|w| *w = u64::MAX);
        ternary_match_strided_to_mask(&bytes, 4, 16, n, &pattern, &care, &mut out);
        let want = reference_mask(n, out_len, |i| {
            let reg = &bytes[4 + i * 16..16 + i * 16];
            (0..12).all(|k| (reg[k] ^ pattern[k]) & care[k] == 0)
        });
        if out != want {
            return Err(0x720);
        }
        // Anti-vacuity: the forced records must actually match, and at least
        // one unforced record must not (for n >= 2), or the check proved nothing.
        if n >= 2 && (want[0] & 1 == 0 || want.iter().map(|w| w.count_ones()).sum::<u32>() as usize == n) {
            return Err(0x721);
        }
    }
    Ok(())
}

// ── 0x73x / 0x74x / 0x750: the strided 16-byte register match ───────────────
//
// `ternary_match_strided16_to_mask` reads ALL sixteen bytes of each record in
// place. The 12-byte check above cannot see bytes 12..16, so this group pins
// them: strides 16 / 20 / 32 / 512, every first offset 0..15 (so every
// alignment of the record start), the tail lengths 0 / 1 / 3 / 4 / 5 / 15 /
// 16 / 17 / 63 / 64 / 65 / 130, and care masks that put their bits in bytes
// 12..16 alone and in the middle of the register. The buffer is sized to the
// last record's last byte and not one byte more, so any read past the final
// record faults instead of passing on slack. The reference is bytewise.

/// Strides under test: the packed Dn128 lane, an odd non-multiple of 8, a
/// power of two above 16, and the wide row.
const STRIDES16: [usize; 4] = [16, 20, 32, 512];

/// Row counts under test: the empty lane, every sub-group tail, a whole group,
/// and the 64-row word boundary either side.
const TAILS16: [usize; 12] = [0, 1, 3, 4, 5, 15, 16, 17, 63, 64, 65, 130];

/// Bytewise definition of the match: record at byte `o` hits iff every byte
/// `k < 16` satisfies `(reg[k] ^ pattern[k]) & care[k] == 0`.
fn strided16_hit(bytes: &[u8], o: usize, pattern: &[u8; 16], care: &[u8; 16]) -> bool {
    (0..16).all(|k| (bytes[o + k] ^ pattern[k]) & care[k] == 0)
}

fn check_care_match16() -> Result<(), u32> {
    let mut rng = SplitMix64(0x7000_0000_0016);
    let mut pattern = [0u8; 16];
    for b in pattern.iter_mut() {
        *b = rng.next() as u8;
    }
    let single = |k: usize| {
        let mut c = [0u8; 16];
        c[k] = 0xFF;
        c
    };
    let mut tail4 = [0u8; 16];
    tail4[12..16].fill(0xFF);
    let mut boundary = [0u8; 16];
    boundary[7] = 0x80; // bit 63
    boundary[8] = 0x01; // bit 64
    let mut cares: Vec<[u8; 16]> =
        vec![[0u8; 16], [0xFFu8; 16], single(12), single(13), single(14), single(15), tail4, single(0), boundary];
    for _ in 0..3 {
        let mut c = [0u8; 16];
        for b in c.iter_mut() {
            *b = rng.next() as u8;
        }
        cares.push(c);
    }

    let (mut hits, mut misses) = (0usize, 0usize);
    for &stride in &STRIDES16 {
        for off in 0..16usize {
            for &n in &TAILS16 {
                let len = if n == 0 { off } else { off + (n - 1) * stride + 16 };
                let out_len = words_for(n) + 1;
                for (ci, care) in cares.iter().enumerate() {
                    // Filler everywhere (record gaps included), then the records.
                    let mut bytes = vec![0u8; len];
                    for b in bytes.iter_mut() {
                        *b = rng.next() as u8;
                    }
                    for i in 0..n {
                        let o = off + i * stride;
                        for k in 0..16 {
                            let noise = !care[k] & (rng.next() as u8);
                            bytes[o + k] = match i % 4 {
                                // hit: equal on every cared bit, noise elsewhere
                                0 | 3 => pattern[k] ^ noise,
                                // near-miss: a hit with ONE cared bit flipped,
                                // in a byte that walks 12, 13, 14, 15
                                1 => {
                                    let hit = pattern[k] ^ noise;
                                    if k == 12 + (i / 4) % 4 && care[k] != 0 {
                                        hit ^ (care[k] & care[k].wrapping_neg())
                                    } else {
                                        hit
                                    }
                                }
                                _ => rng.next() as u8,
                            };
                        }
                    }
                    let mut out = vec![u64::MAX; out_len];
                    ternary_match_strided16_to_mask(&bytes, off, stride, n, &pattern, care, &mut out);
                    let want = reference_mask(n, out_len, |i| strided16_hit(&bytes, off + i * stride, &pattern, care));
                    if out != want {
                        return Err(0x730 | ci as u32);
                    }
                    let h = want.iter().map(|w| w.count_ones() as usize).sum::<usize>();
                    hits += h;
                    misses += n - h;
                }
            }
        }
    }
    // Anti-vacuity: the sweep must have produced both hits and misses.
    if hits == 0 || misses == 0 {
        return Err(0x750);
    }

    // Each of bytes 12..16 alone decides the answer: every record equals the
    // pattern except that the chosen rows differ in byte `k` only, and the
    // expected mask is written out here, not derived from the matcher.
    for k in 12..16usize {
        let care = single(k);
        for &stride in &STRIDES16 {
            for off in 0..16usize {
                for &n in TAILS16.iter().filter(|&&n| n > 0) {
                    let mut bytes = vec![0u8; off + (n - 1) * stride + 16];
                    for b in bytes.iter_mut() {
                        *b = rng.next() as u8;
                    }
                    let flipped = [n - 1, n / 2];
                    for i in 0..n {
                        let o = off + i * stride;
                        bytes[o..o + 16].copy_from_slice(&pattern);
                        if flipped.contains(&i) {
                            bytes[o + k] ^= 0x40;
                        }
                    }
                    let out_len = words_for(n) + 1;
                    let mut out = vec![u64::MAX; out_len];
                    ternary_match_strided16_to_mask(&bytes, off, stride, n, &pattern, &care, &mut out);
                    let want = reference_mask(n, out_len, |i| !flipped.contains(&i));
                    if out != want {
                        return Err(0x740 | (k - 12) as u32);
                    }
                }
            }
        }
    }
    Ok(())
}

// ── 0x8xx: masked reductions ────────────────────────────────────────────────

fn check_masked_reductions() -> Result<(), u32> {
    let mut rng = SplitMix64(0x8000_0000_0004);
    for &n in &LENS {
        let nw = words_for(n);
        let vals = i32_values(n, &mut rng);
        let rhs = i32_values(n, &mut rng);
        let tail_mask = |i: usize| -> u64 {
            let live = n.saturating_sub(i * 64).min(64);
            if live == 64 {
                u64::MAX
            } else {
                (1u64 << live) - 1
            }
        };
        let masks: [Vec<u64>; 4] = [
            vec![0u64; nw],
            (0..nw).map(tail_mask).collect(),
            (0..nw).map(|i| rng.next() & tail_mask(i)).collect(),
            (0..nw)
                .map(|i| 0x8000_0000_0000_0001u64 & tail_mask(i))
                .collect(),
        ];
        for (k, m) in masks.iter().enumerate() {
            let k = k as u32;
            let selected: Vec<i32> = (0..n)
                .filter(|&i| (m[i / 64] >> (i % 64)) & 1 == 1)
                .map(|i| vals[i])
                .collect();
            let want_sum: i64 = selected.iter().map(|&v| v as i64).sum();
            if masked_sum_i32(&vals, m) != want_sum {
                return Err(0x800 | k);
            }
            let want_wrapping_add = (0..n)
                .filter(|&i| (m[i / 64] >> (i % 64)) & 1 == 1)
                .fold(0i64, |acc, i| acc.wrapping_add(vals[i].wrapping_add(rhs[i]) as i64));
            if masked_sum_wrapping_add_i32(&vals, &rhs, m) != want_wrapping_add {
                return Err(0x850 | k);
            }
            if masked_min_i32(&vals, m) != selected.iter().copied().min() {
                return Err(0x810 | k);
            }
            if masked_max_i32(&vals, m) != selected.iter().copied().max() {
                return Err(0x820 | k);
            }
            // Coordinate folds: position and value, lowest position on ties.
            // The oracle keeps a row only when it is strictly better.
            let (mut lo, mut hi): (Option<(usize, i32)>, Option<(usize, i32)>) = (None, None);
            for i in (0..n).filter(|&i| (m[i / 64] >> (i % 64)) & 1 == 1) {
                if lo.is_none_or(|(_, v)| vals[i] < v) {
                    lo = Some((i, vals[i]));
                }
                if hi.is_none_or(|(_, v)| vals[i] > v) {
                    hi = Some((i, vals[i]));
                }
            }
            if masked_argmin_i32(&vals, m) != lo {
                return Err(0x890 | k);
            }
            if masked_argmax_i32(&vals, m) != hi {
                return Err(0x8a0 | k);
            }
            if masked_argminmax_i32(&vals, m) != lo.zip(hi) {
                return Err(0x8b0 | k);
            }
            // Lane select by a 16-bit mask, the step the coordinate folds use.
            if n >= 32 {
                let lanes_a: [i32; 16] = core::array::from_fn(|i| vals[i]);
                let lanes_b: [i32; 16] = core::array::from_fn(|i| vals[16 + i]);
                let bits = (m[0] ^ (m[0] >> 16)) as u16;
                let want: [i32; 16] =
                    core::array::from_fn(|i| if (bits >> i) & 1 == 1 { lanes_b[i] } else { lanes_a[i] });
                let got = ndarray::simd::I32x16::mask_blend(
                    bits,
                    ndarray::simd::I32x16::from_array(lanes_a),
                    ndarray::simd::I32x16::from_array(lanes_b),
                );
                if got.to_array() != want {
                    return Err(0x8c0 | k);
                }
            }
            // Per-code counts, the neighbour-addition power sums and the row of
            // a code, against sums and a scan taken directly from the rows.
            {
                let codes: Vec<u8> = vals.iter().map(|v| v.to_le_bytes()[0]).collect();
                let mut counts = [0u64; 256];
                ndarray::simd::masked_code_counts_u8(&codes, m, &mut counts);
                let rows: Vec<usize> = (0..n)
                    .filter(|&i| (m[i / 64] >> (i % 64)) & 1 == 1)
                    .collect();
                let got = ndarray::simd::code_power_sums_u8(&counts);
                if rows.is_empty() != got.is_none() {
                    return Err(0x8d0 | k);
                }
                if let Some(got) = got {
                    let mut want = [0u128; 4];
                    for &i in &rows {
                        let x = u128::from(codes[i]);
                        want[0] += x;
                        want[1] += x * x;
                        want[2] += x * x * x;
                        want[3] += x * x * x * x;
                    }
                    let lo = rows.iter().map(|&i| codes[i]).min();
                    let hi = rows.iter().map(|&i| codes[i]).max();
                    if got.n != rows.len() as u64 || got.sum != want || Some(got.min) != lo || Some(got.max) != hi {
                        return Err(0x8e0 | k);
                    }
                    for code in [got.min, got.max, 0u8] {
                        let scan = rows.iter().copied().find(|&i| codes[i] == code);
                        if ndarray::simd::masked_first_row_of_code_u8(&codes, m, code) != scan {
                            return Err(0x8f0 | k);
                        }
                    }
                }
            }
        }
        // The extremes must survive the masked min/max exactly, not saturate.
        if n > 0 {
            let full: Vec<u64> = (0..nw).map(tail_mask).collect();
            if masked_min_i32(&vals, &full) != Some(i32::MIN)
                || (n > 1 && masked_max_i32(&vals, &full) != Some(i32::MAX))
            {
                return Err(0x830);
            }
        }
        // Strided group sum: 16-byte records, a register of `groups` fields of
        // `group_bytes` bytes at offset 4, for all three legal widths.
        for (gk, &(groups, group_bytes)) in [(3usize, 2usize), (6, 1), (2, 4), (1, 4)]
            .iter()
            .enumerate()
        {
            let mut bytes = vec![0u8; n * 16 + 1];
            let mut fields: Vec<Vec<u64>> = Vec::with_capacity(n);
            for i in 0..n {
                let mut rec = Vec::with_capacity(groups);
                for g in 0..groups {
                    let v = rng.next() & ((1u64 << (8 * group_bytes)) - 1);
                    let off = 4 + i * 16 + g * group_bytes;
                    bytes[off..off + group_bytes].copy_from_slice(&v.to_le_bytes()[..group_bytes]);
                    rec.push(v);
                }
                fields.push(rec);
            }
            let m = &masks[2];
            let want: i64 = (0..n)
                .filter(|&i| (m[i / 64] >> (i % 64)) & 1 == 1)
                .map(|i| fields[i].iter().sum::<u64>() as i64)
                .sum();
            if masked_strided_group_sum(&bytes, 4, 16, n, groups, group_bytes, m) != Some(want) {
                return Err(0x840 | gk as u32);
            }
        }
    }
    Ok(())
}

// ── 0x86x: position-form folds — a `&[u32]` selection read as a bag ─────────
//
// `sum_i32_at` / `count_gt_i32_at` against a row-at-a-time reference: a set
// (sorted, duplicate-free; must equal the mask fold), the same set reversed
// (order must not matter), a bag with every position doubled, and one
// out-of-range position at the front, middle and end (must be `None`).
fn check_position_folds() -> Result<(), u32> {
    let mut rng = SplitMix64(0x8000_0000_0086);
    for &n in &LENS {
        let vals = i32_values(n, &mut rng);
        let set: Vec<u32> = (0..n as u32).filter(|_| rng.next() % 3 == 0).collect();
        let reversed: Vec<u32> = set.iter().rev().copied().collect();
        let doubled: Vec<u32> = set.iter().flat_map(|&p| [p, p]).collect();
        let lists: [&[u32]; 3] = [&set, &reversed, &doubled];
        for (k, list) in lists.iter().enumerate() {
            let k = k as u32;
            let want_sum = list
                .iter()
                .fold(0i64, |a, &p| a.wrapping_add(vals[p as usize] as i64));
            if sum_i32_at(&vals, list) != Some(want_sum) {
                return Err(0x860 | k);
            }
            for t in [i32::MIN, -1, 0, i32::MAX - 1, i32::MAX] {
                let want = list.iter().filter(|&&p| vals[p as usize] > t).count() as u64;
                if count_gt_i32_at(&vals, list, t) != Some(want) {
                    return Err(0x864 | k);
                }
            }
        }
        // A set must agree with the mask form of the same selection.
        let mut mask = vec![0u64; words_for(n)];
        for &p in &set {
            mask[p as usize / 64] |= 1u64 << (p % 64);
        }
        if sum_i32_at(&vals, &set) != Some(masked_sum_i32(&vals, &mask)) {
            return Err(0x868);
        }
        // Out of range, at every place in the list.
        for at in [0usize, set.len() / 2, set.len()] {
            let mut bad = set.clone();
            bad.insert(at, n as u32);
            if sum_i32_at(&vals, &bad).is_some() || count_gt_i32_at(&vals, &bad, 0).is_some() {
                return Err(0x869);
            }
        }
    }
    Ok(())
}

// ── 0x87x: `count_set_at` — a bag of positions counted against a row mask ───
//
// Against one `bool` per row: a set, its reverse, every position doubled; a
// non-row position at the front, middle and end; a mask one word short and
// one word long (all must be `None`).
fn check_count_set_at() -> Result<(), u32> {
    let mut rng = SplitMix64(0x8000_0000_0087);
    for &n in &LENS {
        let rows: Vec<bool> = (0..n).map(|_| rng.next() % 2 == 0).collect();
        let mut bits = vec![0u64; words_for(n)];
        for (i, &on) in rows.iter().enumerate() {
            if on {
                bits[i / 64] |= 1u64 << (i % 64);
            }
        }
        let set: Vec<u32> = (0..n as u32).filter(|_| rng.next() % 3 == 0).collect();
        let reversed: Vec<u32> = set.iter().rev().copied().collect();
        let doubled: Vec<u32> = set.iter().flat_map(|&p| [p, p]).collect();
        let lists: [&[u32]; 3] = [&set, &reversed, &doubled];
        for (k, list) in lists.iter().enumerate() {
            let want = list.iter().filter(|&&p| rows[p as usize]).count() as u64;
            if count_set_at(&bits, n, list) != Some(want) {
                return Err(0x870 | k as u32);
            }
        }
        for at in [0usize, set.len() / 2, set.len()] {
            let mut bad = set.clone();
            bad.insert(at, n as u32);
            if count_set_at(&bits, n, &bad).is_some() {
                return Err(0x874);
            }
        }
        let mut long = bits.clone();
        long.push(0);
        if count_set_at(&long, n, &set).is_some() {
            return Err(0x875);
        }
        if !bits.is_empty() && count_set_at(&bits[..bits.len() - 1], n, &set).is_some() {
            return Err(0x876);
        }
    }
    Ok(())
}

fn check_blend() -> Result<(), u32> {
    let mut rng = SplitMix64(0x8800_0000_0005);
    for &n in &LENS {
        let nw = words_for(n);
        let a = i32_values(n, &mut rng);
        let b: Vec<i32> = (0..n).map(|_| rng.next() as i32).collect();
        let m: Vec<u64> = (0..nw).map(|_| rng.next()).collect();
        let mut dst = vec![0i32; n];
        blend_i32(&m, &a, &b, &mut dst);
        for i in 0..n {
            let want = if (m[i / 64] >> (i % 64)) & 1 == 1 { a[i] } else { b[i] };
            if dst[i] != want {
                return Err(0x880);
            }
        }
    }
    Ok(())
}

// ── 0x9xx: mask_shift_morton — the Morton hex neighbour shift (D-GTM-1m) ────
//
// The reference below is an INDEPENDENT transcription of
// `hex_tenant_mq_probe.rs::neighbour`'s dilated-integer add/sub (never a
// call into `mask_shift_morton`), generalized from the probe's fixed
// 256×256/16-bit field to whatever field size this check picks.

/// Even/odd address-bit split for a field of `n_cells` cells.
fn morton_axis_bits(n_cells: usize) -> (u32, u32) {
    let total_bits = n_cells.trailing_zeros();
    let mut x = 0u32;
    let mut b = 0u32;
    while b < total_bits {
        x |= 1u32 << b;
        b += 2;
    }
    (x, x << 1)
}

/// One dilated-integer neighbour step; `None` at the field edge (no wrap).
fn morton_neighbour(m: u32, dq: i32, dr: i32, x_bits: u32, y_bits: u32) -> Option<u32> {
    let mut x = m & x_bits;
    let mut y = m & y_bits;
    match dq {
        1 => {
            if x == x_bits {
                return None;
            }
            x = (x | y_bits).wrapping_add(1) & x_bits;
        }
        -1 => {
            if x == 0 {
                return None;
            }
            x = x.wrapping_sub(1) & x_bits;
        }
        _ => {}
    }
    match dr {
        1 => {
            if y == y_bits {
                return None;
            }
            y = (y | x_bits).wrapping_add(1) & y_bits;
        }
        -1 => {
            if y == 0 {
                return None;
            }
            y = y.wrapping_sub(1) & y_bits;
        }
        _ => {}
    }
    Some(x | y)
}

fn morton_reference_shift(src: &[u64], dq: i32, dr: i32, n_cells: usize, x_bits: u32, y_bits: u32) -> Vec<u64> {
    let mut dst = vec![0u64; src.len()];
    for i in 0..n_cells {
        if (src[i >> 6] >> (i & 63)) & 1 == 0 {
            continue;
        }
        if let Some(j) = morton_neighbour(i as u32, dq, dr, x_bits, y_bits) {
            let j = j as usize;
            dst[j >> 6] |= 1u64 << (j & 63);
        }
    }
    dst
}

fn check_morton_shift() -> Result<(), u32> {
    let mut rng = SplitMix64(0x9000_0000_0001);
    let dirs = [
        (MortonDir::PosQ, 1i32, 0i32),
        (MortonDir::NegQ, -1, 0),
        (MortonDir::PosR, 0, 1),
        (MortonDir::NegR, 0, -1),
    ];
    for &n_words in &[1usize, 4, 64, 1024] {
        let n_cells = n_words * 64;
        let (x_bits, y_bits) = morton_axis_bits(n_cells);
        for _ in 0..4 {
            let src: Vec<u64> = (0..n_words).map(|_| rng.next()).collect();
            for (k, &(dir, dq, dr)) in dirs.iter().enumerate() {
                let mut got = vec![0u64; n_words];
                mask_shift_morton(&src, dir, &mut got);
                let want = morton_reference_shift(&src, dq, dr, n_cells, x_bits, y_bits);
                if got != want {
                    return Err(0x900 | k as u32);
                }
            }
            // 0x904: the OR-accumulate contract — a pre-filled `dst` keeps its
            // prior bits (every other arm starts from zero and cannot see an
            // overwrite).
            let prior: Vec<u64> = (0..n_words).map(|_| rng.next()).collect();
            let mut got = prior.clone();
            mask_shift_morton(&src, MortonDir::PosQ, &mut got);
            let want = morton_reference_shift(&src, 1, 0, n_cells, x_bits, y_bits);
            let expect: Vec<u64> = prior.iter().zip(&want).map(|(p, w)| p | w).collect();
            if got != expect {
                return Err(0x904);
            }
        }
    }
    Ok(())
}

// ── 0xBxx: mask_set_range — the range WRITE, no per-bit loop (N1) ───────────
//
// The reference below is a from-scratch bit-serial writer over `[lo, hi)`
// membership — it does not call `mask_set_range` and does not reuse
// `reference_mask`'s predicate-over-index shape, because a range write's law
// is membership in an interval, not a predicate over `values[i]`.

fn set_range_reference(n_words: usize, lo: usize, hi: usize) -> Vec<u64> {
    let mut w = vec![0u64; n_words];
    for i in lo..hi {
        w[i / 64] |= 1u64 << (i % 64);
    }
    w
}

fn check_set_range() -> Result<(), u32> {
    let mut rng = SplitMix64(0xB000_0000_0006);
    for &n_words in &[1usize, 2, 3, 4, 8] {
        let capacity = n_words * 64;
        // The boundary shapes the primitive's own doc names, plus randomized
        // fuzz within capacity. `lo == hi` (both 0 and both `capacity`) is
        // the legal empty range; the rest straddle every word-alignment case.
        let mut cases: Vec<(usize, usize)> =
            vec![(0, 0), (capacity, capacity), (0, capacity), (0, 1), (capacity - 1, capacity), (5, 6)];
        if n_words >= 2 {
            cases.push((60, 70)); // adjacent words, neither aligned
            cases.push((64, 128)); // both endpoints word-aligned
            cases.push((0, 64)); // lo aligned, leaves surplus words unset
        }
        for _ in 0..12 {
            let lo = (rng.next() as usize) % (capacity + 1);
            let span = (rng.next() as usize) % (capacity + 1 - lo);
            cases.push((lo, lo + span));
        }
        for (lo, hi) in cases {
            let mut got = vec![u64::MAX; n_words]; // pre-dirtied: an OR-er fails immediately
            mask_set_range(&mut got, lo, hi);
            let want = set_range_reference(n_words, lo, hi);
            if got != want {
                return Err(0xB00);
            }
        }
        // Anti-vacuity: a genuinely non-trivial range sets EXACTLY `hi - lo`
        // bits, not "some" bits — catches an always-set-everything or
        // always-set-nothing implementation that could otherwise still pass
        // every case above.
        if capacity >= 8 {
            let (lo, hi) = (3, capacity - 2);
            let mut got = vec![0u64; n_words];
            mask_set_range(&mut got, lo, hi);
            let popcount: u32 = got.iter().map(|w| w.count_ones()).sum();
            if popcount as usize != hi - lo {
                return Err(0xB01);
            }
        }
    }
    Ok(())
}

// ── 0xCxx: unsigned u8 / u64 compare → mask — N2/N3's untested twelve ──────
//
// `eq_i32_to_mask` et al. (0x5xx) are SIGNED comparisons; `u8` and `u64` have
// no sign, and `simd_masking_ops.rs`'s own doc comments name the risk this
// group exists to catch: an arm that reaches its ordering by flipping the
// top bit and running the SIGNED compare instruction the hardware actually
// offers (the trick some realizations use for `gt`/`ge`/`lt`/`le` at these
// widths) gets every element with that bit set BACKWARDS if it forgets the
// flip. So the value sets below sit ON that bit — `0x80` for `u8`, `1 << 63`
// for `u64` — rather than merely including some large number somewhere in
// the fixture.
//
// The two widths also differ in PACKING, not just in domain. `u8`'s 64-lane
// `U8x64` register is exactly one output word wide, so `LENS` (which
// straddles the 64-ROW boundary) already straddles `u8`'s only packing seam
// too — reused directly below, no new lengths needed. `u64`'s `U64x8`
// register is 8 lanes, and EIGHT of those pack into one output word
// (`out_words[g / 8] |= (bits as u64) << ((g % 8) * 8)`) — a seam `LENS`
// alone never isolates, since none of its six values sit at a bare multiple
// of 8 outside the already-covered 0/64/128-adjacent cases. `U64_CMP_LENS`
// adds 7 / 8 / 9: a register short of full, exactly one register with
// nothing left over, and one register plus a one-element tail that must
// land at BYTE 1 of the SAME word rather than spilling into a new one — the
// placement a naive `g * 8` (forgetting the `% 8`) would get wrong starting
// at exactly this length.

/// Row lengths for the `u64` half of [`check_unsigned_compare_to_mask`]:
/// [`LENS`] plus 7 / 8 / 9, which straddle the 8-lane `U64x8` register
/// boundary that `LENS` alone never isolates (see the banner above).
const U64_CMP_LENS: [usize; 9] = [0, 1, 7, 8, 9, 63, 64, 65, 130];

/// `u8` operands spanning the full unsigned range, with a fixed prefix
/// sitting exactly on `0x7F` / `0x80` — the byte pair a SIGNED `i8` compare
/// would misorder relative to unsigned `u8` ordering — before random fill.
fn u8_values(n: usize, rng: &mut SplitMix64) -> Vec<u8> {
    let fixed = [0u8, 0xFF, 0x7F, 0x80, 0x81, 0xFE, 1, 7, 7];
    (0..n)
        .map(|i| if i < fixed.len() { fixed[i] } else { rng.next() as u8 })
        .collect()
}

/// `u64` operands including the sign-bit boundary a SIGNED `i64` compare
/// would misorder: `1 << 63` itself, one below it (the largest value still
/// "positive" under a signed read), one above it, and `u64::MAX`.
fn u64_values(n: usize, rng: &mut SplitMix64) -> Vec<u64> {
    let fixed = [0u64, u64::MAX, 1u64 << 63, 0x7FFF_FFFF_FFFF_FFFF, (1u64 << 63) + 1, 0x7FFF_FFFF_FFFF_FFFE, 1, 7, 7];
    (0..n)
        .map(|i| if i < fixed.len() { fixed[i] } else { rng.next() })
        .collect()
}

fn check_unsigned_compare_to_mask() -> Result<(), u32> {
    let mut rng = SplitMix64(0xC000_0000_0007);

    // u8: `LENS` already straddles its only packing seam (see the banner
    // above), so it is reused directly rather than duplicated.
    let u8_thresholds = [0u8, 1, 0x7F, 0x80, 0x81, 0xFE, 0xFF, 7];
    for &n in &LENS {
        let out_len = words_for(n) + 1;
        let vals = u8_values(n, &mut rng);
        let mut out = vec![u64::MAX; out_len];
        for (k, &t) in u8_thresholds.iter().enumerate() {
            let k = k as u32;
            macro_rules! pred8 {
                ($f:ident, $op:tt, $code:expr) => {{
                    out.iter_mut().for_each(|w| *w = u64::MAX);
                    $f(&vals, t, &mut out);
                    if out != reference_mask(n, out_len, |i| vals[i] $op t) {
                        return Err($code | k);
                    }
                }};
            }
            pred8!(eq_u8_to_mask, ==, 0xC00);
            pred8!(ne_u8_to_mask, !=, 0xC10);
            pred8!(lt_u8_to_mask, <, 0xC20);
            pred8!(le_u8_to_mask, <=, 0xC30);
            pred8!(gt_u8_to_mask, >, 0xC40);
            pred8!(ge_u8_to_mask, >=, 0xC50);
        }
    }

    // u64: `LENS` plus the register-boundary lengths 7 / 8 / 9 (see the
    // banner above).
    let u64_thresholds =
        [0u64, 1, 0x7FFF_FFFF_FFFF_FFFF, 1u64 << 63, (1u64 << 63) + 1, 0x7FFF_FFFF_FFFF_FFFE, u64::MAX, 7];
    for &n in &U64_CMP_LENS {
        let out_len = words_for(n) + 1;
        let vals = u64_values(n, &mut rng);
        let mut out = vec![u64::MAX; out_len];
        for (k, &t) in u64_thresholds.iter().enumerate() {
            let k = k as u32;
            macro_rules! pred64 {
                ($f:ident, $op:tt, $code:expr) => {{
                    out.iter_mut().for_each(|w| *w = u64::MAX);
                    $f(&vals, t, &mut out);
                    if out != reference_mask(n, out_len, |i| vals[i] $op t) {
                        return Err($code | k);
                    }
                }};
            }
            pred64!(eq_u64_to_mask, ==, 0xC60);
            pred64!(ne_u64_to_mask, !=, 0xC70);
            pred64!(lt_u64_to_mask, <, 0xC80);
            pred64!(le_u64_to_mask, <=, 0xC90);
            pred64!(gt_u64_to_mask, >, 0xCA0);
            pred64!(ge_u64_to_mask, >=, 0xCB0);
        }
    }
    Ok(())
}

// ── 0xDxx: mask_gather_u32 / mask_scatter_or_u32 / masked_group_sum_i32 —
// the index-addressed permutation/scatter family. Every reference below is a plain `for`
// loop indexed by the SAME data (`index`/`keys`) the primitive under test
// reads, never a call back into the primitive itself.

fn check_gather_scatter_group() -> Result<(), u32> {
    let mut rng = SplitMix64(0xD000_0000_0008);
    for &n in &LENS {
        let nw = words_for(n);

        // ── mask_gather_u32 ──────────────────────────────────────────────
        let src_rows = 40usize;
        let src_words = words_for(src_rows);
        let src: Vec<u64> = (0..src_words).map(|_| rng.next()).collect();
        // Every third address is deliberately out of range, so the
        // "false by contract" arm is exercised, not merely plausible.
        let index: Vec<u32> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    (src_rows as u64 + 5 + i as u64) as u32
                } else {
                    (rng.next() % src_rows as u64) as u32
                }
            })
            .collect();
        let out_len = nw + 1; // dirty, over-long
        let mut out = vec![u64::MAX; out_len];
        mask_gather_u32(&src, src_rows, &index, &mut out);
        let want = reference_mask(n, out_len, |i| {
            let idx = index[i] as usize;
            idx < src_rows && (src[idx / 64] >> (idx % 64)) & 1 == 1
        });
        if out != want {
            return Err(0xD00);
        }

        // ── mask_gather_u32_under ────────────────────────────────────────
        // Gate tail bits past `n` are left dirty on purpose: a kernel that
        // used them would address `index` out of bounds.
        let gate: Vec<u64> = (0..out_len).map(|_| rng.next()).collect();
        let mut out = vec![u64::MAX; out_len];
        mask_gather_u32_under(&src, src_rows, &index, &gate, &mut out);
        let want = reference_mask(n, out_len, |i| {
            let idx = index[i] as usize;
            (gate[i / 64] >> (i % 64)) & 1 == 1 && idx < src_rows && (src[idx / 64] >> (idx % 64)) & 1 == 1
        });
        if out != want {
            return Err(0xD01);
        }

        // ── mask_scatter_or_u32 ──────────────────────────────────────────
        // `out2` starts explicitly zeroed (the caller's job now, not the
        // primitive's): the accumulate contract means a dirty prefill would
        // stay dirty rather than being cleared, so parity against a
        // from-zero reference needs a from-zero `out2`.
        let out_rows = 50usize;
        let out_words_count = words_for(out_rows);
        let src_bits: Vec<u64> = (0..nw).map(|_| rng.next()).collect();
        // Every fourth target is deliberately out of range.
        let idx2: Vec<u32> = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    (out_rows as u64 + 7 + i as u64) as u32
                } else {
                    (rng.next() % out_rows as u64) as u32
                }
            })
            .collect();
        let out_len2 = out_words_count + 1; // over-long, but zeroed not dirty
        let mut out2 = vec![0u64; out_len2];
        mask_scatter_or_u32(&src_bits, &idx2, &mut out2, out_rows);
        let mut want2 = vec![false; out_rows];
        for i in 0..n {
            if (src_bits[i / 64] >> (i % 64)) & 1 == 1 {
                let t = idx2[i] as usize;
                if t < out_rows {
                    want2[t] = true;
                }
            }
        }
        let want2_words = reference_mask(out_rows, out_len2, |t| want2[t]);
        if out2 != want2_words {
            return Err(0xD10);
        }

        // Accumulation check: preload a bit, prove it survives the call
        // unioned with the scatter result — the reference is the union
        // regardless of whether the preloaded bit also happens to be a
        // scatter target, which is exactly what accumulation must produce.
        {
            let preset_bit = out_rows - 1;
            let mut out2_acc = vec![0u64; out_len2];
            out2_acc[preset_bit / 64] |= 1u64 << (preset_bit % 64);
            mask_scatter_or_u32(&src_bits, &idx2, &mut out2_acc, out_rows);
            let mut want2_acc = want2.clone();
            want2_acc[preset_bit] = true;
            let want2_acc_words = reference_mask(out_rows, out_len2, |t| want2_acc[t]);
            if out2_acc != want2_acc_words {
                return Err(0xD11);
            }
        }

        // ── mask_scatter_or_u16: the same ordinals read as u16 in place ──
        // (0xD12). Every ordinal here fits u16; the twin must equal the u32
        // reference bit for bit, and draws nothing from `rng`.
        {
            let idx16: Vec<u16> = idx2
                .iter()
                .map(|&t| u16::try_from(t).expect("fits u16"))
                .collect();
            let mut out16 = vec![0u64; out_len2];
            mask_scatter_or_u16(&src_bits, &idx16, &mut out16, out_rows);
            if out16 != want2_words {
                return Err(0xD12);
            }
        }

        // ── masked_group_sum_i32 ─────────────────────────────────────────
        let n_groups = 12usize;
        let mask_bits: Vec<u64> = (0..nw).map(|_| rng.next()).collect();
        // Every fifth key is deliberately out of range.
        let keys: Vec<u32> = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    (n_groups as u64 + 3 + i as u64) as u32
                } else {
                    (rng.next() % n_groups as u64) as u32
                }
            })
            .collect();
        let values = i32_values(n, &mut rng);
        // `out` starts explicitly zeroed: the caller's job now, not the
        // primitive's.
        let mut group_out = vec![0i64; n_groups + 1]; // one unreferenced slot
        masked_group_sum_i32(&mask_bits, &keys, &values, &mut group_out);
        let mut want_group = vec![0i64; n_groups];
        for i in 0..n {
            if (mask_bits[i / 64] >> (i % 64)) & 1 == 1 {
                let k = keys[i] as usize;
                if k < n_groups {
                    want_group[k] = want_group[k].wrapping_add(values[i] as i64);
                }
            }
        }
        if group_out[..n_groups] != want_group[..] {
            return Err(0xD20);
        }
        // The unreferenced slot must stay exactly as the caller left it
        // (zero here), never touched.
        if group_out[n_groups] != 0 {
            return Err(0xD21);
        }
        // Accumulation check: preload every group slot with a known value,
        // prove the call adds its contribution on top rather than resetting.
        {
            let preload = 1_000_000i64;
            let mut group_out_acc = vec![preload; n_groups + 1];
            masked_group_sum_i32(&mask_bits, &keys, &values, &mut group_out_acc);
            for k in 0..n_groups {
                if group_out_acc[k] != preload.wrapping_add(want_group[k]) {
                    return Err(0xD22);
                }
            }
            if group_out_acc[n_groups] != preload {
                return Err(0xD22);
            }
        }

        // ── masked_group_sum_i32_via ─────────────────────────────────────
        // Same n_groups/mask_bits/values as above, but the key is reached
        // through a second-hop `index -> remap` lane rather than a direct
        // `keys` lane — out-of-range addresses are mixed in at BOTH hops.
        let n_partners = 8usize;
        // Every fourth index is deliberately out of range for `remap`.
        let index: Vec<u32> = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    (n_partners as u64 + 6 + i as u64) as u32
                } else {
                    (rng.next() % n_partners as u64) as u32
                }
            })
            .collect();
        // Every third partner deliberately resolves out of range for `out`.
        let remap: Vec<u32> = (0..n_partners)
            .map(|p| {
                if p % 3 == 0 {
                    (n_groups as u64 + 4) as u32
                } else {
                    (rng.next() % n_groups as u64) as u32
                }
            })
            .collect();
        // `out` starts explicitly zeroed: the caller's job now, not the
        // primitive's.
        let mut via_out = vec![0i64; n_groups + 1]; // one unreferenced slot
        masked_group_sum_i32_via(&mask_bits, &index, &remap, &values, &mut via_out);
        let mut want_via = vec![0i64; n_groups];
        for i in 0..n {
            if (mask_bits[i / 64] >> (i % 64)) & 1 != 1 {
                continue;
            }
            let j = index[i] as usize;
            if j >= remap.len() {
                continue;
            }
            let k = remap[j] as usize;
            if k < n_groups {
                want_via[k] = want_via[k].wrapping_add(values[i] as i64);
            }
        }
        if via_out[..n_groups] != want_via[..] {
            return Err(0xD30);
        }
        // The unreferenced slot must stay exactly as the caller left it
        // (zero here), never touched.
        if via_out[n_groups] != 0 {
            return Err(0xD31);
        }
        // Accumulation check: preload every group slot, prove the call adds
        // its contribution on top rather than resetting.
        {
            let preload = 2_000_000i64;
            let mut via_out_acc = vec![preload; n_groups + 1];
            masked_group_sum_i32_via(&mask_bits, &index, &remap, &values, &mut via_out_acc);
            for k in 0..n_groups {
                if via_out_acc[k] != preload.wrapping_add(want_via[k]) {
                    return Err(0xD32);
                }
            }
            if via_out_acc[n_groups] != preload {
                return Err(0xD32);
            }
        }

        // ── eq_u32_via_to_mask ────────────────────────────────────────────
        // A predicate evaluated through the same index lane `masked_group_sum_i32_via`
        // uses for its key, but packed into a bitmask rather than folded into a
        // sum: `index[i] < table.len() && table[index[i]] == v`.
        let table_len = 9usize;
        let table: Vec<u32> = (0..table_len).map(|_| (rng.next() % 5) as u32).collect();
        let v = 2u32;
        // Every fourth index is deliberately out of range for `table`.
        let index2: Vec<u32> = (0..n)
            .map(|i| {
                if i % 4 == 0 {
                    (table_len as u64 + 6 + i as u64) as u32
                } else {
                    (rng.next() % table_len as u64) as u32
                }
            })
            .collect();
        let mut via_mask = vec![u64::MAX; out_len]; // dirty, over-long
        eq_u32_via_to_mask(&index2, &table, v, &mut via_mask);
        let want_via_mask = reference_mask(n, out_len, |i| {
            let k = index2[i] as usize;
            k < table.len() && table[k] == v
        });
        if via_mask != want_via_mask {
            return Err(0xD40);
        }

        // ── range_i32_via_to_mask ────────────────────────────────────────
        // The ordered sibling, over the same index lane.
        let signed: Vec<i32> = table.iter().map(|&t| t as i32 - 2).collect();
        for (lo, hi) in [(i32::MIN, -1), (0, i32::MAX), (-1, 1), (1, 0)] {
            via_mask.fill(u64::MAX);
            range_i32_via_to_mask(&index2, &signed, lo, hi, &mut via_mask);
            let want = reference_mask(n, out_len, |i| {
                signed
                    .get(index2[i] as usize)
                    .is_some_and(|v| (lo..=hi).contains(v))
            });
            if via_mask != want {
                return Err(0xD41);
            }
        }

        // ── masked_key_run_count_u32 ─────────────────────────────────────
        // A key-ORDERED lane (sorted with repeats), folded in uneven tiles
        // with the carry threaded through; the reference is a plain
        // seen-set over the selected elements — the population-sized state
        // the fold replaces on an ordered lane.
        let mut keys: Vec<u32> = (0..n).map(|_| (rng.next() % 23) as u32).collect();
        keys.sort_unstable();
        let sel: Vec<bool> = (0..n).map(|_| rng.next().is_multiple_of(3)).collect();
        let sel_bits = reference_mask(n, nw, |i| sel[i]);
        let mut carry = KeyRunCarry::default();
        let mut got = 0usize;
        let mut start = 0usize;
        let tile = 37usize;
        while start < n {
            let end = (start + tile).min(n);
            let mut tile_bits = vec![0u64; (end - start).div_ceil(64).max(1)];
            for i in start..end {
                if sel[i] {
                    tile_bits[(i - start) / 64] |= 1 << ((i - start) % 64);
                }
            }
            let Some(closed) = masked_key_run_count_u32(&keys[start..end], &tile_bits, &mut carry) else {
                return Err(0xD51);
            };
            got += closed;
            start = end;
        }
        got += carry.finish();
        let want: std::collections::BTreeSet<u32> = (0..n).filter(|&i| sel[i]).map(|i| keys[i]).collect();
        if got != want.len() {
            return Err(0xD50);
        }
        let _ = sel_bits;
        // The refusal half: one descent anywhere in the lane must be seen.
        // Rotate the smallest key to the END so the descent is the LAST
        // element: by then a non-transactional walk would have advanced
        // through every run of the lane, which is what 0xD53 must catch.
        if n >= 2 && keys[0] < keys[n - 1] {
            let mut bad = keys[1..].to_vec();
            bad.push(keys[0]);
            let mut c = KeyRunCarry {
                key: Some(bad[0]),
                hit: true,
            };
            let before = c;
            if masked_key_run_count_u32(&bad, &sel_bits, &mut c).is_some() {
                return Err(0xD52);
            }
            // A refused call commits nothing: the carry is as on entry.
            if c != before {
                return Err(0xD53);
            }
        }
    }
    Ok(())
}

/// The saturating narrows down the 512-bit ladder (16×32 → 32×16 → 64×8) and the in-range
/// f32 ↔ i32 casts, against `clamp` / `as` references.
fn check_narrow_ladder() -> Result<(), u32> {
    let mut rng = SplitMix64(0x1000_0000_0017);
    let edges32 =
        [i32::MIN, i32::MIN + 1, -32769, -32768, -32767, -256, -129, -128, -127, -1, 0, 1, 127, 128, 255, 256];
    let edges16 = [i16::MIN, -32767, -300, -256, -129, -128, -127, -1, 0, 1, 127, 128, 254, 255, 256, i16::MAX];
    let (mut sat, mut kept) = (0usize, 0usize);
    for round in 0..64u32 {
        // Round 0 is the edge set; later rounds mix random words with values near the seams.
        let a: [i32; 32] = core::array::from_fn(|i| match (round, rng.next()) {
            (0, _) => edges32[i % 16].wrapping_add(if i >= 16 { 1 } else { 0 }),
            (_, r) if r % 3 == 0 => r as i32,
            (_, r) => (r as i32) >> (16 + (r >> 40) % 16),
        });
        let lo = I32x16::from_array(a[..16].try_into().unwrap());
        let hi = I32x16::from_array(a[16..].try_into().unwrap());
        let n16 = lo.narrow_saturating_i16(hi).to_array();
        for i in 0..32 {
            let want = a[i].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            if n16[i] != want {
                return Err(0x1000 + i as u32);
            }
            if want as i32 == a[i] {
                kept += 1
            } else {
                sat += 1
            }
        }
        // Chained to 8 bits: two saturating steps equal one clamp to the narrow range.
        let n16v = I16x32::from_array(n16);
        let back: [i16; 32] = core::array::from_fn(|i| n16[31 - i]);
        let (i8s, u8s) = (
            n16v.narrow_saturating_i8(I16x32::from_array(back))
                .to_array(),
            n16v.narrow_saturating_u8(I16x32::from_array(back))
                .to_array(),
        );
        for i in 0..64 {
            let src = if i < 32 {
                a[i]
            } else {
                a[63 - i].clamp(i16::MIN as i32, i16::MAX as i32)
            };
            if i8s[i] != src.clamp(-128, 127) as i8 {
                return Err(0x1040 + i as u32);
            }
            if u8s[i] != src.clamp(0, 255) as u8 {
                return Err(0x1080 + i as u32);
            }
        }
    }
    // The i16 edge set directly, both halves.
    let e = I16x32::from_array(core::array::from_fn(|i| edges16[i % 16]));
    let f = I16x32::from_array(core::array::from_fn(|i| edges16[15 - i % 16]));
    let (i8s, u8s) = (e.narrow_saturating_i8(f).to_array(), e.narrow_saturating_u8(f).to_array());
    for i in 0..64 {
        let v = if i < 32 {
            edges16[i % 16]
        } else {
            edges16[15 - (i - 32) % 16]
        };
        if i8s[i] != v.clamp(-128, 127) as i8 || u8s[i] != v.clamp(0, 255) as u8 {
            return Err(0x10C0 + i as u32);
        }
    }
    // Anti-vacuity: the rounds must both saturate and pass lanes through.
    if sat < 64 || kept < 64 {
        return Err(0x10F0);
    }
    // Casts, in range only (out-of-range and NaN differ by backend by design).
    for _ in 0..64 {
        let v: [i32; 16] = core::array::from_fn(|_| (rng.next() as i32) >> (rng.next() % 31));
        let f = I32x16::from_array(v).cast_f32().to_array();
        for i in 0..16 {
            if f[i].to_bits() != (v[i] as f32).to_bits() {
                return Err(0x10F1);
            }
        }
        let x: [f32; 16] = core::array::from_fn(|_| {
            f32::from_bits((rng.next() as u32 & 0x807F_FFFF) | (((rng.next() % 31) as u32 + 112) << 23))
        });
        let t = F32x16::from_array(x).cast_i32().to_array();
        for i in 0..16 {
            if t[i] != x[i] as i32 {
                return Err(0x10F2);
            }
        }
    }
    Ok(())
}

// ── 0x16xx: signed i8 -> i16 widen ───────────────────────────────────────────

/// `I16x32::from_i8x64_lo` / `from_i8x64_hi` sign-extend: lane `i` of each half is
/// `v[i] as i16` / `v[32 + i] as i16`. Every one of the 256 `i8` values reaches every lane
/// position of both halves, and narrowing the widened halves back is the identity.
fn check_widen_i8() -> Result<(), u32> {
    let mut rng = SplitMix64(0x16_0000);
    let (mut neg, mut nonneg) = (0usize, 0usize);
    for round in 0..64u32 {
        // Rounds 0..4 rotate all 256 values through the 64 lanes; later rounds are random.
        let v: [i8; 64] = core::array::from_fn(|i| {
            if round < 4 {
                ((round as usize * 64 + i) as u8) as i8
            } else {
                rng.next() as i8
            }
        });
        let x = I8x64::from_array(v);
        let (lo, hi) = (I16x32::from_i8x64_lo(x).to_array(), I16x32::from_i8x64_hi(x).to_array());
        for i in 0..32 {
            if lo[i] != i16::from(v[i]) {
                return Err(0x1600 + i as u32);
            }
            if hi[i] != i16::from(v[32 + i]) {
                return Err(0x1620 + i as u32);
            }
        }
        if I16x32::from_array(lo)
            .narrow_saturating_i8(I16x32::from_array(hi))
            .to_array()
            != v
        {
            return Err(0x1640);
        }
        neg += v.iter().filter(|&&b| b < 0).count();
        nonneg += v.iter().filter(|&&b| b >= 0).count();
    }
    // Anti-vacuity: a zero-extending widen passes only when no lane is negative.
    if neg < 64 || nonneg < 64 {
        return Err(0x16F0);
    }
    Ok(())
}

/// `F32x16::mul_add` and `F64x8::mul_add` round once: bit-identical to the
/// exact reference [`oracle_fma`] (NaN matches any NaN). The fixtures include ties that
/// double rounding resolves the wrong way, and products the f64 emulation must
/// hand to its lane fallback.
fn check_mul_add_single_rounding() -> Result<(), u32> {
    let mut rng = SplitMix64(0x1100_0000_0018);
    let same32 = |x: f32, y: f32| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
    let same64 = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
    let mut unfused_differs = 0usize;

    // f32: random bit patterns over every exponent (subnormals, inf, NaN), plus
    // a near-cancelling c and a tie broken by a tiny c.
    let x = 1.0f32 + f32::EPSILON * 2048.0; // 1 + 2^-12: x * x = 1 + 2^-11 + 2^-24
    for round in 0..4096u32 {
        let r32 = |r: &mut SplitMix64| f32::from_bits(r.next() as u32);
        let (a, b, c): ([f32; 16], [f32; 16], [f32; 16]) = match round % 4 {
            0 => (
                core::array::from_fn(|_| r32(&mut rng)),
                core::array::from_fn(|_| r32(&mut rng)),
                core::array::from_fn(|_| r32(&mut rng)),
            ),
            1 => {
                let a: [f32; 16] =
                    core::array::from_fn(|_| f32::from_bits((rng.next() as u32 & 0x807F_FFFF) | 0x3F00_0000));
                let b: [f32; 16] =
                    core::array::from_fn(|_| f32::from_bits((rng.next() as u32 & 0x807F_FFFF) | 0x3F00_0000));
                (a, b, core::array::from_fn(|i| -(a[i] * b[i])))
            }
            _ => {
                // a * b = (1 + 2^-11 + 2^-24) * 4^k: a tie in f32 that c (far below
                // half an ulp, alternating sign) must break.
                let k = (rng.next() % 100) as i32 - 50;
                let scale = 2f32.powi(k);
                let sign = |i: usize| if i.is_multiple_of(2) { 1.0f32 } else { -1.0 };
                (
                    [x * scale; 16],
                    [x * scale; 16],
                    core::array::from_fn(|i| sign(i) * scale * scale * 2f32.powi(-40 - i as i32)),
                )
            }
        };
        let got = F32x16::from_array(a)
            .mul_add(F32x16::from_array(b), F32x16::from_array(c))
            .to_array();
        for i in 0..16 {
            let want = oracle_fma_f32(a[i], b[i], c[i]);
            if !same32(got[i], want) {
                return Err(0x1100 + (round % 4) * 16 + i as u32);
            }
            if !same32(a[i] * b[i] + c[i], want) {
                unfused_differs += 1;
            }
        }
    }
    if unfused_differs < 256 {
        return Err(0x11F0);
    }

    // f64: in-range operands (the vector path), a cancelling c, the same tie
    // trick, and out-of-range lanes (the lane fallback). In the tie rounds c sits
    // below the 53 bits after the product's error term pl, so `tl + pl` is
    // inexact and only its round-to-odd keeps the tie broken. Round 4 makes the
    // exact sum itself a midpoint, so the final rounding must pick the even
    // neighbour (ties-away or ties-toward-zero fail it). Round 5 sits on the
    // edges of the vector path's domain (see `edge_lanes_f64`).
    let mut unfused_differs = 0usize;
    let (mut emulation_wrong, mut vector_pairs, mut mixed_pairs, mut exact_product_pairs) =
        (0usize, 0usize, 0usize, 0usize);
    // (1 + 2^-26)(1 + 2^-27) = 1 + 2^-26 + 2^-27 + 2^-53: 2^-53 is half an ulp, a tie.
    let (ya, yb) = (1.0f64 + f64::EPSILON * 2f64.powi(26), 1.0f64 + f64::EPSILON * 2f64.powi(25));
    for round in 0..6144u32 {
        let rin = |r: &mut SplitMix64| {
            f64::from_bits((r.next() & 0x800F_FFFF_FFFF_FFFF) | ((1023 - 400 + r.next() % 800) << 52))
        };
        let (a, b, c): ([f64; 8], [f64; 8], [f64; 8]) = match round % 6 {
            0 => (
                core::array::from_fn(|_| rin(&mut rng)),
                core::array::from_fn(|_| rin(&mut rng)),
                core::array::from_fn(|_| rin(&mut rng)),
            ),
            1 => {
                let a: [f64; 8] = core::array::from_fn(|_| rin(&mut rng));
                let b: [f64; 8] = core::array::from_fn(|_| rin(&mut rng));
                (a, b, core::array::from_fn(|i| -(a[i] * b[i])))
            }
            2 => {
                let k = (rng.next() % 400) as i32 - 200;
                (
                    core::array::from_fn(|_| ya * 2f64.powi(k)),
                    [yb; 8],
                    core::array::from_fn(
                        |i| if i.is_multiple_of(2) { 1.0 } else { -1.0 } * 2f64.powi(k - 114 - i as i32),
                    ),
                )
            }
            3 => (
                core::array::from_fn(|_| f64::from_bits(rng.next())),
                core::array::from_fn(|_| f64::from_bits(rng.next())),
                core::array::from_fn(|_| f64::from_bits(rng.next())),
            ),
            4 => {
                // a * b = (1 + 2^-26 + 2^-27 + 2^-53) * 2^k; each c cancels the middle
                // terms so the exact sum is a midpoint between two f64 neighbours:
                //   lane 0: 1 + 2^-53                  -> 1            (even below)
                //   lane 1: 1 + 2^-52 + 2^-53          -> 1 + 2^-51    (even above)
                //   lane 2: 1 + 2^-26 + 2^-53          -> 1 + 2^-26    (even below)
                //   lane 3: 1 + 2^-26 + 2^-52 + 2^-53  -> 1 + 2^-26 + 2^-51 (even above)
                // Lanes 4..7 are the same sums negated.
                let k = (rng.next() % 1800) as i32 - 900;
                let s = 2f64.powi(k);
                let (e26, e27, e52) = (2f64.powi(-26), 2f64.powi(-27), 2f64.powi(-52));
                let cut = [-(e26 + e27), -(e26 + e27 - e52), -e27, -(e27 - e52)];
                let neg = |i: usize| if i < 4 { 1.0 } else { -1.0 };
                (
                    core::array::from_fn(|i| neg(i) * ya * s),
                    [yb; 8],
                    core::array::from_fn(|i| neg(i) * cut[i % 4] * s),
                )
            }
            _ => edge_lanes_f64(&mut rng),
        };
        if round % 6 == 5 {
            for p in 0..4 {
                let ok = |i: usize| f64_vector_domain(a[i], b[i], c[i]);
                match (ok(2 * p), ok(2 * p + 1)) {
                    (true, true) => vector_pairs += 1,
                    (false, false) => {}
                    _ => mixed_pairs += 1,
                }
                // In domain or with an exact product: the vector path's repair.
                let exact = |i: usize| [a[i], b[i]].iter().any(|x| *x == 0.0 || !x.is_finite());
                let repaired = |i: usize| ok(i) || exact(i);
                if repaired(2 * p) && repaired(2 * p + 1) && !(ok(2 * p) && ok(2 * p + 1)) {
                    exact_product_pairs += 1;
                }
            }
            for i in 0..8 {
                if !same64(emulated_fma_f64_unguarded(a[i], b[i], c[i]), oracle_fma_f64(a[i], b[i], c[i])) {
                    emulation_wrong += 1;
                }
            }
        }
        let got = F64x8::from_array(a)
            .mul_add(F64x8::from_array(b), F64x8::from_array(c))
            .to_array();
        for i in 0..8 {
            let want = oracle_fma_f64(a[i], b[i], c[i]);
            if !same64(got[i], want) {
                return Err(0x1140 + (round % 6) * 8 + i as u32);
            }
            if !same64(a[i] * b[i] + c[i], want) {
                unfused_differs += 1;
            }
        }
    }
    if unfused_differs < 256 {
        return Err(0x11F1);
    }
    // Round 5 must reach both paths, split pairs between them, and contain
    // lanes on which the emulation alone is wrong: those lanes fail if the
    // domain guard of `F64x8::mul_add` is removed or widened.
    if emulation_wrong < 256 {
        return Err(0x11F2);
    }
    if vector_pairs < 256 {
        return Err(0x11F3);
    }
    if mixed_pairs < 256 {
        return Err(0x11F4);
    }
    if exact_product_pairs < 128 {
        return Err(0x11F5);
    }
    Ok(())
}

/// The domain of the wasm `F64x8::mul_add` vector path:
/// `2^-460 <= |a|, |b| <= 2^460` and `|c| <= 2^960` (NaN is outside).
fn f64_vector_domain(a: f64, b: f64, c: f64) -> bool {
    let (lo, hi, chi) = (2f64.powi(-460), 2f64.powi(460), 2f64.powi(960));
    (lo..=hi).contains(&a.abs()) && (lo..=hi).contains(&b.abs()) && c.abs() <= chi
}

/// The wasm vector path's emulated FMA without its domain guard, in scalar
/// f64: Dekker's product, two-sum with `c`, the error terms summed and rounded
/// to odd, one final rounding. Used only to show that the edge fixtures hold
/// lanes this algorithm gets wrong outside its domain.
fn emulated_fma_f64_unguarded(a: f64, b: f64, c: f64) -> f64 {
    let split = |x: f64| {
        let t = 134_217_729.0 * x; // 2^27 + 1
        let hi = t - (t - x);
        (hi, x - hi)
    };
    let two_sum = |x: f64, y: f64| {
        let s = x + y;
        let yy = s - x;
        (s, (x - (s - yy)) + (y - yy))
    };
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let ph = a * b;
    let pl = (((ah * bh - ph) + ah * bl) + al * bh) + al * bl;
    let (th, tl) = two_sum(c, ph);
    let (s, e) = two_sum(tl, pl);
    let bits = s.to_bits();
    let v = if e != 0.0 && s.is_finite() && bits & 1 == 0 {
        f64::from_bits(if (bits ^ e.to_bits()) >> 63 == 1 {
            bits - 1
        } else {
            bits + 1
        })
    } else {
        s
    };
    th + v
}

/// Lanes on and around the edges of [`f64_vector_domain`]. Pairs are the v128
/// halves `F64x8::mul_add` dispatches on:
/// * lanes 0, 1: inside, at the lower and the upper bound of `|a|`, `|b|`;
/// * lanes 2, 3: one lane just below the lower bound (or `|c|` just above
///   `2^960`), one inside with `|c| == 2^960`, so the pair is mixed;
/// * lanes 4, 6: lanes the emulation gets wrong outside the domain (a product
///   whose error terms underflow; a product above `f64::MAX`), `|a|` just above
///   `2^460`, and a zero, infinity or NaN in `a` or `b` (the exact-product
///   repair, which keeps the pair in the vector) against every kind of `c`;
/// * lanes 5, 7: inside, so pairs (4, 5) and (6, 7) are mixed and a widened
///   guard sends the witness lanes to the vector path.
fn edge_lanes_f64(rng: &mut SplitMix64) -> ([f64; 8], [f64; 8], [f64; 8]) {
    // A random sign and significand with biased exponent `e` (1..=2046).
    let with_exp = |r: &mut SplitMix64, e: u64| f64::from_bits((r.next() & 0x800F_FFFF_FFFF_FFFF) | e << 52);
    let sign = |r: &mut SplitMix64| if r.next() & 1 == 0 { 1.0 } else { -1.0 };
    let (lo, hi, chi) = (2f64.powi(-460), 2f64.powi(460), 2f64.powi(960));
    let lo_in = |r: &mut SplitMix64| {
        if r.next() & 3 == 0 {
            sign(r) * lo
        } else {
            with_exp(r, 1023 - 460)
        }
    };
    let hi_in = |r: &mut SplitMix64| {
        if r.next() & 3 == 0 {
            sign(r) * hi
        } else {
            with_exp(r, 1023 + 459)
        }
    };
    let mut a = [0f64; 8];
    let mut b = [0f64; 8];
    let mut c = [0f64; 8];
    // Lane 0: the smallest products of the vector path, a small c.
    a[0] = lo_in(rng);
    b[0] = lo_in(rng);
    c[0] = {
        let e = 1023 - 920 - 40 - rng.next() % 80;
        with_exp(rng, e)
    };
    // Lane 1: the largest products, nearly cancelled by c.
    a[1] = hi_in(rng);
    b[1] = hi_in(rng);
    c[1] = -(a[1] * b[1]) * (1.0 + f64::EPSILON * (rng.next() % 64) as f64);
    // Lane 2: |a| one binade below the bound, or |c| just above 2^960.
    if rng.next() & 1 == 0 {
        a[2] = with_exp(rng, 1023 - 461);
        b[2] = lo_in(rng);
        c[2] = {
            let e = 1023 - 921 - 40 - rng.next() % 80;
            with_exp(rng, e)
        };
    } else {
        a[2] = hi_in(rng);
        b[2] = with_exp(rng, 1023 + 400);
        c[2] = f64::from_bits(with_exp(rng, 1023 + 960).to_bits() | 1);
    }
    // Lane 3: inside, with |c| exactly 2^960.
    a[3] = hi_in(rng);
    b[3] = {
        let e = 1023 + 400 + rng.next() % 60;
        with_exp(rng, e)
    };
    c[3] = sign(rng) * chi;
    // Lane 4: operands of 2^-496 to 2^-545, so the product lies near or below
    // the subnormal range, where Dekker's error terms underflow; a tiny c.
    a[4] = {
        let e = 1023 - 496 - rng.next() % 50;
        with_exp(rng, e)
    };
    b[4] = {
        let e = 1023 - 496 - rng.next() % 50;
        with_exp(rng, e)
    };
    c[4] = f64::from_bits(rng.next() & 0x800F_FFFF_FFFF_FFFF);
    // Lanes 5 and 7: inside, so each witness lane shares its v128 with an
    // in-range lane and reaches the vector path if the guard is widened.
    a[5] = lo_in(rng);
    b[5] = hi_in(rng);
    c[5] = {
        let e = 1023 - 40 + rng.next() % 80;
        with_exp(rng, e)
    };
    a[7] = {
        let e = 1023 - 200 + rng.next() % 400;
        with_exp(rng, e)
    };
    b[7] = {
        let e = 1023 - 200 + rng.next() % 400;
        with_exp(rng, e)
    };
    c[7] = -(a[7] * b[7]);
    // Lane 6, by turns: |a * b| in [2^1024, 2^1026) with c bringing the sum
    // back into range; |a| just above 2^460; an infinity, NaN or zero.
    match rng.next() % 3 {
        0 => {
            a[6] = with_exp(rng, 1023 + 524);
            b[6] = with_exp(rng, 1023 + 500);
            c[6] = if (a[6] * b[6]).is_sign_negative() {
                f64::MAX
            } else {
                -f64::MAX
            };
        }
        1 => {
            a[6] = f64::from_bits(with_exp(rng, 1023 + 460).to_bits() | 1);
            b[6] = with_exp(rng, 1023 + 300);
            c[6] = with_exp(rng, 1023 + 700);
        }
        _ => {
            // A zero, infinity or NaN in a or b, against every kind of c.
            let special = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -0.0];
            let s = special[(rng.next() % 5) as usize];
            let x = {
                let e = 1023 + rng.next() % 64;
                with_exp(rng, e)
            };
            (a[6], b[6]) = if rng.next() & 1 == 0 { (s, x) } else { (x, s) };
            let cs = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
            let k = rng.next() % 7;
            c[6] = if k < 5 { cs[k as usize] } else { with_exp(rng, 1023) };
        }
    }
    (a, b, c)
}

/// `I32x16::saturating_rounding_doubling_high_mul`, `rounding_divide_by_pot` and
/// `multiply_by_quantized_multiplier` against an independent `i128` reference
/// written from the definitions (no call into the scalar functions of
/// `simd_fixedpoint`): srdhm is `ab / 2^31` rounded half toward +inf with the
/// `MIN * MIN` saturation, rdpot is `x / 2^e` rounded half away from zero, and
/// the multiplier is their composition. Anti-vacuity: the rounding must differ
/// from truncation on some lanes, the saturating case must be hit, and exact ties
/// of both signs must occur.
fn check_fixedpoint_requant() -> Result<(), u32> {
    fn o_srdhm(a: i32, b: i32) -> i32 {
        let p = a as i128 * b as i128;
        let q = (p + (1i128 << 30)).div_euclid(1i128 << 31);
        q.clamp(i32::MIN as i128, i32::MAX as i128) as i32
    }
    fn o_rdpot(x: i32, e: u32) -> i32 {
        let d = 1i128 << e;
        let m = (x as i128).abs();
        let r = (2 * m + d).div_euclid(2 * d);
        (if x < 0 { -r } else { r }) as i32
    }
    fn o_mbqm(x: i32, m: i32, s: i32) -> i32 {
        let left = s.max(0) as u32;
        let right = (-s).max(0) as u32;
        let xs = ((x as i128) << left) as i32; // wraps like the realization's contract
        o_rdpot(o_srdhm(xs, m), right)
    }

    let mut rng = SplitMix64(0x1200_0000_0019);
    const EDGE: [i32; 12] = [
        i32::MIN,
        i32::MIN + 1,
        -1,
        0,
        1,
        i32::MAX - 1,
        i32::MAX,
        1 << 30,
        -(1 << 30),
        (1 << 30) + 1,
        -(1 << 30) - 1,
        1 << 15,
    ];
    const EXPS: [u32; 4] = [0, 1, 30, 31];
    let (mut trunc_differs_srdhm, mut trunc_differs_rdpot) = (0usize, 0usize);
    let (mut min_min, mut tie_pos, mut tie_neg) = (0usize, 0usize, 0usize);

    for round in 0..512u32 {
        // ---- M1: srdhm ----
        let mut a = [0i32; 16];
        let mut b = [0i32; 16];
        for i in 0..16 {
            match (round as usize + i) % 4 {
                0 => {
                    a[i] = rng.next() as i32;
                    b[i] = rng.next() as i32;
                }
                1 => {
                    a[i] = EDGE[(rng.next() % 12) as usize];
                    b[i] = EDGE[(rng.next() % 12) as usize];
                }
                2 => {
                    // exact tie: odd * odd * 2^30
                    let f = |r: &mut SplitMix64| {
                        let m = ((r.next() % 0x7FFF) as i32 | 1) << 15;
                        if r.next() & 1 == 0 {
                            m
                        } else {
                            -m
                        }
                    };
                    a[i] = f(&mut rng);
                    b[i] = f(&mut rng);
                }
                _ => {
                    a[i] = if i % 2 == 0 { i32::MIN } else { rng.next() as i32 };
                    b[i] = if i % 4 == 0 { i32::MIN } else { rng.next() as i32 };
                }
            }
        }
        let got = I32x16::from_array(a)
            .saturating_rounding_doubling_high_mul(I32x16::from_array(b))
            .to_array();
        for i in 0..16 {
            let want = o_srdhm(a[i], b[i]);
            if got[i] != want {
                return Err(0x1200 + i as u32);
            }
            let p = a[i] as i128 * b[i] as i128;
            if want as i128 != p / (1i128 << 31) {
                trunc_differs_srdhm += 1;
            }
            if a[i] == i32::MIN && b[i] == i32::MIN {
                min_min += 1;
            }
            if p.rem_euclid(1i128 << 31) == 1i128 << 30 {
                if p >= 0 {
                    tie_pos += 1
                } else {
                    tie_neg += 1
                }
            }
        }

        // ---- M2: rounding_divide_by_pot ----
        let mut x = [0i32; 16];
        let mut e = [0i32; 16];
        for i in 0..16 {
            let ex = match (round as usize + i) % 4 {
                0 => (rng.next() % 32) as u32,
                1 => EXPS[(rng.next() % 4) as usize],
                2 => EXPS[i % 4],
                _ => 1 + (rng.next() % 31) as u32,
            };
            let r = rng.next() as i32;
            x[i] = match (round as usize + i) % 3 {
                0 => r,
                1 if ex >= 1 => ((r >> ex) << ex) | (1i32 << (ex - 1)), // exact tie
                1 => r,
                _ => EDGE[(rng.next() % 12) as usize],
            };
            e[i] = ex as i32;
        }
        let got = I32x16::from_array(x)
            .rounding_divide_by_pot(I32x16::from_array(e))
            .to_array();
        for i in 0..16 {
            let want = o_rdpot(x[i], e[i] as u32);
            if got[i] != want {
                return Err(0x1210 + i as u32);
            }
            if want as i128 != (x[i] as i128) / (1i128 << e[i]) {
                trunc_differs_rdpot += 1;
            }
        }

        // ---- M3: multiply_by_quantized_multiplier ----
        let mut mx = [0i32; 16];
        let mut mm = [0i32; 16];
        let mut ms = [0i32; 16];
        for i in 0..16 {
            let s = match (round as usize + i) % 4 {
                0 => (rng.next() % 62) as i32 - 31,
                1 => -31 + (rng.next() % 4) as i32,
                2 => 27 + (rng.next() % 4) as i32,
                _ => (rng.next() % 5) as i32 - 2,
            };
            ms[i] = s;
            mm[i] = match (round as usize + i) % 3 {
                0 => (rng.next() >> 33) as i32 | (1 << 30), // normalised, as quantize_multiplier yields
                1 => (rng.next() >> 33) as i32,
                _ => [0, 1, 1 << 30, i32::MAX][(rng.next() % 4) as usize],
            };
            // keep x << max(s, 0) inside i32 (the documented contract)
            mx[i] = (rng.next() as i32) >> (s.max(0) + 1);
        }
        let got = I32x16::from_array(mx)
            .multiply_by_quantized_multiplier(I32x16::from_array(mm), I32x16::from_array(ms))
            .to_array();
        for i in 0..16 {
            if got[i] != o_mbqm(mx[i], mm[i], ms[i]) {
                return Err(0x1220 + i as u32);
            }
        }
    }
    if trunc_differs_srdhm < 256 {
        return Err(0x12F0);
    }
    if trunc_differs_rdpot < 256 {
        return Err(0x12F1);
    }
    if min_min == 0 {
        return Err(0x12F2);
    }
    if tie_pos == 0 || tie_neg == 0 {
        return Err(0x12F3);
    }
    Ok(())
}

/// Exact `a * b + c`, rounded once to nearest-even: the reference for the
/// `0x11xx` group. It holds the exact sum in a 4608-bit integer (bit 0 is
/// `2^ORACLE_BASE`, below every product of two subnormals), so it shares no
/// arithmetic with the realization under test and calls no `mul_add`.
const ORACLE_WORDS: usize = 72;
const ORACLE_BASE: i32 = -2300;

/// An IEEE binary format: `p` significand bits, smallest step `2^gmin`,
/// largest exponent `emax`.
#[derive(Clone, Copy)]
struct Format {
    p: u32,
    gmin: i32,
    emax: i32,
}
const BINARY32: Format = Format {
    p: 24,
    gmin: -149,
    emax: 127,
};
const BINARY64: Format = Format {
    p: 53,
    gmin: -1074,
    emax: 1023,
};

/// A finite value as `(negative, m, e)` with value `m * 2^e`, from its bits.
fn oracle_split(bits: u64, f: Format) -> (bool, u128, i32) {
    let frac_bits = f.p - 1;
    let total = if f.p == 24 { 32 } else { 64 };
    let neg = bits >> (total - 1) & 1 == 1;
    let exp = (bits >> frac_bits) & ((1u64 << (total - 1 - frac_bits)) - 1);
    let frac = bits & ((1u64 << frac_bits) - 1);
    if exp == 0 {
        (neg, frac as u128, f.gmin)
    } else {
        (neg, (frac | 1u64 << frac_bits) as u128, exp as i32 - 1 + f.gmin)
    }
}

fn oracle_place(m: u128, e: i32) -> [u64; ORACLE_WORDS] {
    let mut w = [0u64; ORACLE_WORDS];
    let off = (e - ORACLE_BASE) as usize;
    let (word, bit) = (off / 64, off % 64);
    let lo = m << bit;
    let hi = if bit == 0 { 0 } else { m >> (128 - bit) };
    w[word] = lo as u64;
    w[word + 1] = (lo >> 64) as u64;
    w[word + 2] = hi as u64;
    w
}

fn oracle_cmp(x: &[u64; ORACLE_WORDS], y: &[u64; ORACLE_WORDS]) -> core::cmp::Ordering {
    x.iter().rev().cmp(y.iter().rev())
}

fn oracle_add(x: &[u64; ORACLE_WORDS], y: &[u64; ORACLE_WORDS]) -> [u64; ORACLE_WORDS] {
    let mut out = [0u64; ORACLE_WORDS];
    let mut carry = 0u64;
    for i in 0..ORACLE_WORDS {
        let (s1, c1) = x[i].overflowing_add(y[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        out[i] = s2;
        carry = (c1 | c2) as u64;
    }
    out
}

/// `x - y` for `x >= y`.
fn oracle_sub(x: &[u64; ORACLE_WORDS], y: &[u64; ORACLE_WORDS]) -> [u64; ORACLE_WORDS] {
    let mut out = [0u64; ORACLE_WORDS];
    let mut borrow = 0u64;
    for i in 0..ORACLE_WORDS {
        let (d1, b1) = x[i].overflowing_sub(y[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = (b1 | b2) as u64;
    }
    out
}

fn oracle_bit(w: &[u64; ORACLE_WORDS], i: usize) -> bool {
    w[i / 64] >> (i % 64) & 1 == 1
}

/// Round the exact magnitude `w * 2^ORACLE_BASE` to the format; returns the
/// result's bit pattern (sign applied).
fn oracle_round(neg: bool, w: &[u64; ORACLE_WORDS], f: Format) -> u64 {
    let total = if f.p == 24 { 32 } else { 64 };
    let sign = (neg as u64) << (total - 1);
    let Some(h) = (0..ORACLE_WORDS * 64).rev().find(|&i| oracle_bit(w, i)) else {
        return sign;
    };
    let top = h as i32 + ORACLE_BASE;
    let g = (top - (f.p as i32 - 1)).max(f.gmin);
    let shift = (g - ORACLE_BASE) as usize;
    let mut q: u64 = 0;
    for i in (shift..=h).rev() {
        q = q << 1 | oracle_bit(w, i) as u64;
    }
    let round = shift > 0 && oracle_bit(w, shift - 1);
    let sticky = (0..shift.saturating_sub(1)).any(|i| oracle_bit(w, i));
    if round && (sticky || q & 1 == 1) {
        q += 1;
    }
    let (mut q, mut g) = (q, g);
    if q == 1u64 << f.p {
        q >>= 1;
        g += 1;
    }
    let frac_bits = f.p - 1;
    if q >> frac_bits == 0 {
        // Subnormal (or zero): only reachable at the smallest step.
        return sign | q;
    }
    let t = g + frac_bits as i32;
    if t > f.emax {
        return sign | (((1u64 << (total - 1 - frac_bits)) - 1) << frac_bits);
    }
    let biased = (t - (f.gmin + frac_bits as i32) + 1) as u64;
    sign | biased << frac_bits | (q & ((1u64 << frac_bits) - 1))
}

/// The oracle on bit patterns; `None` means the exact result is NaN.
fn oracle_fma(a: u64, b: u64, c: u64, f: Format, value: impl Fn(u64) -> f64) -> Option<u64> {
    let total = if f.p == 24 { 32 } else { 64 };
    let (va, vb, vc) = (value(a), value(b), value(c));
    if va.is_nan() || vb.is_nan() || vc.is_nan() {
        return None;
    }
    let sign_of = |x: u64| x >> (total - 1) & 1 == 1;
    let sp = sign_of(a) != sign_of(b);
    let inf = |neg: bool| ((neg as u64) << (total - 1)) | (((1u64 << (total - f.p)) - 1) << (f.p - 1));
    if va.is_infinite() || vb.is_infinite() {
        if va == 0.0 || vb == 0.0 || (vc.is_infinite() && sign_of(c) != sp) {
            return None;
        }
        return Some(inf(sp));
    }
    if vc.is_infinite() {
        return Some(c);
    }
    if va == 0.0 || vb == 0.0 {
        if vc == 0.0 {
            // Round to nearest: -0 only when both terms are -0.
            return Some(((sp && sign_of(c)) as u64) << (total - 1));
        }
        return Some(c);
    }
    let (_, ma, ea) = oracle_split(a, f);
    let (_, mb, eb) = oracle_split(b, f);
    let prod = oracle_place(ma * mb, ea + eb);
    if vc == 0.0 {
        return Some(oracle_round(sp, &prod, f));
    }
    let (sc, mc, ec) = oracle_split(c, f);
    let cw = oracle_place(mc, ec);
    let (neg, mag) = if sp == sc {
        (sp, oracle_add(&prod, &cw))
    } else if oracle_cmp(&prod, &cw) != core::cmp::Ordering::Less {
        (sp, oracle_sub(&prod, &cw))
    } else {
        (sc, oracle_sub(&cw, &prod))
    };
    if mag.iter().all(|&x| x == 0) {
        return Some(0);
    }
    Some(oracle_round(neg, &mag, f))
}

fn oracle_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    let v = |x: u64| f32::from_bits(x as u32) as f64;
    match oracle_fma(a.to_bits() as u64, b.to_bits() as u64, c.to_bits() as u64, BINARY32, v) {
        Some(bits) => f32::from_bits(bits as u32),
        None => f32::NAN,
    }
}

fn oracle_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    match oracle_fma(a.to_bits(), b.to_bits(), c.to_bits(), BINARY64, f64::from_bits) {
        Some(bits) => f64::from_bits(bits),
        None => f64::NAN,
    }
}

// ── 0x14xx: lut9 — a 256-entry magnitude table over a sign-magnitude
// lane. The reference indexes `table` with a plain array lookup and builds
// the output sign plane bit by bit; it never calls the primitive.

fn check_lut9() -> Result<(), u32> {
    // Canonical P×M four-way truth table, independent of random parity.
    let identity: [u8; 256] = core::array::from_fn(|i| i as u8);
    let mut actual = [0u8; 4];
    let mut actual_presence = [u64::MAX];
    lut9(&[0, 0, 255, 255], &[0b1010], &identity, &mut actual, &mut actual_presence);
    if actual != [0, 0, 255, 255] || actual_presence != [0b1010] {
        return Err(0x1430);
    }
    let mut rng = SplitMix64(0x1400_0000_0001);
    // A random table with some zero entries away from index 0, so a sign bit
    // must be cleared at nonzero magnitudes too, and every quarter differs.
    let mut table = [0u8; 256];
    for t in table.iter_mut().skip(1) {
        let r = rng.next() as u8;
        *t = if r.is_multiple_of(7) { 0 } else { r };
    }
    const ODD_LUT_LENS: [usize; 11] = [0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 300];
    for (case, &n) in ODD_LUT_LENS.iter().enumerate() {
        let case = case as u32;
        let words = words_for(n);
        for pass in 0..2u32 {
            // Pass 0: every magnitude at every lane position modulo a stride;
            // pass 1: random magnitudes.
            let stride = |i: usize| ((i * 37 + 11) % 256) as u8;
            let mags: Vec<u8> = (0..n)
                .map(|i| if pass == 0 { stride(i) } else { rng.next() as u8 })
                .collect();
            let mut presences: Vec<u64> = (0..words).map(|_| rng.next()).collect();
            if words > 0 && !n.is_multiple_of(64) {
                // Junk sign bits past the last row must not reach the output.
                presences[words - 1] |= u64::MAX << (n % 64);
            }
            let mut out = vec![0xAAu8; n + 3];
            let mut out_presences = vec![u64::MAX; words + 1];
            lut9(&mags, &presences, &table, &mut out, &mut out_presences);
            for i in 0..n {
                if out[i] != table[mags[i] as usize] {
                    return Err(0x1400 | (pass << 7) | case);
                }
            }
            if out[n..].iter().any(|&b| b != 0xAA) {
                return Err(0x1410 | (pass << 7) | case);
            }
            let want = reference_mask(n, words + 1, |i| {
                ((presences[i / 64] >> (i % 64)) & 1 == 1) || (table[mags[i] as usize] == 0 && mags[i] != 0)
            });
            if out_presences != want {
                return Err(0x1420 | (pass << 7) | case);
            }
        }
    }
    Ok(())
}

/// Group 0x15: `lut_u8`, the FACET STRIDE table lookup, against a
/// per-byte read of the table at every length around the 16-byte facet.
fn check_lut_u8() -> Result<(), u32> {
    let mut rng = SplitMix64(0x1500_0000_0001);
    let mut table = [0u8; 256];
    for t in table.iter_mut() {
        *t = rng.next() as u8;
    }
    const LUT_LENS: [usize; 12] = [0, 1, 15, 16, 17, 31, 32, 33, 64, 65, 255, 300];
    for (case, &n) in LUT_LENS.iter().enumerate() {
        let case = case as u32;
        let values: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        let mut out = vec![0xAAu8; n + 3];
        lut_u8(&values, &table, &mut out);
        for i in 0..n {
            if out[i] != table[values[i] as usize] {
                return Err(0x1500 | case);
            }
        }
        if out[n..].iter().any(|&b| b != 0xAA) {
            return Err(0x1510 | case);
        }
    }
    Ok(())
}

#[cfg(test)]
mod oracle_tests {
    use super::*;

    /// The oracle against the host's `mul_add` (a hardware FMA on the hosts
    /// these tests run on): random patterns, cancellation, ties, the
    /// subnormal and overflow edges, and every pair of special values.
    #[test]
    fn oracle_matches_hardware_fma() {
        let mut rng = SplitMix64(0x0AC1_E000_0001);
        let specials64 = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1.5,
        ];
        for &a in &specials64 {
            for &b in &specials64 {
                for &c in &specials64 {
                    let (w, g) = (a.mul_add(b, c), oracle_fma_f64(a, b, c));
                    assert!(
                        w.to_bits() == g.to_bits() || (w.is_nan() && g.is_nan()),
                        "f64 {a:e} {b:e} {c:e}: {g:e} vs {w:e}"
                    );
                    let (x, y, z) = (a as f32, b as f32, c as f32);
                    let (w, g) = (x.mul_add(y, z), oracle_fma_f32(x, y, z));
                    assert!(
                        w.to_bits() == g.to_bits() || (w.is_nan() && g.is_nan()),
                        "f32 {x:e} {y:e} {z:e}: {g:e} vs {w:e}"
                    );
                }
            }
        }
        for round in 0..300_000u32 {
            let (a, b, c) = match round % 3 {
                0 => (f64::from_bits(rng.next()), f64::from_bits(rng.next()), f64::from_bits(rng.next())),
                1 => {
                    let ea = 1 + rng.next() % 2046;
                    let t = if rng.next() & 1 == 0 {
                        rng.next() % 70
                    } else {
                        1990 + rng.next() % 70
                    };
                    let eb = (t + 1023).saturating_sub(ea).clamp(1, 2046);
                    let a = f64::from_bits((rng.next() & 0x800F_FFFF_FFFF_FFFF) | ea << 52);
                    let b = f64::from_bits((rng.next() & 0x800F_FFFF_FFFF_FFFF) | eb << 52);
                    (a, b, f64::from_bits(rng.next() & 0x801F_FFFF_FFFF_FFFF))
                }
                _ => {
                    let a = f64::from_bits(rng.next());
                    let b = f64::from_bits(rng.next());
                    (a, b, -(a * b))
                }
            };
            let (w, g) = (a.mul_add(b, c), oracle_fma_f64(a, b, c));
            assert!(w.to_bits() == g.to_bits() || (w.is_nan() && g.is_nan()), "f64 {a:e} {b:e} {c:e}: {g:e} vs {w:e}");
            let (x, y) = (f32::from_bits(rng.next() as u32), f32::from_bits(rng.next() as u32));
            let z = if round % 2 == 0 {
                f32::from_bits(rng.next() as u32)
            } else {
                -(x * y)
            };
            let (w, g) = (x.mul_add(y, z), oracle_fma_f32(x, y, z));
            assert!(w.to_bits() == g.to_bits() || (w.is_nan() && g.is_nan()), "f32 {x:e} {y:e} {z:e}: {g:e} vs {w:e}");
        }
    }
}

// ── 0x13xx: the NaN / presence bijection ─────────────────────────────────────
//
// `presence bit i == 0  ⇔  values[i] is NaN`, held by three primitives: the
// lane → mask derivation (`not_nan_*_to_mask`), the mask → lane stamp
// (`nan_where_clear_*`) and the witness (`presence_nan_mismatches_*`). The
// reference classifies NaN from the BIT PATTERN (exponent all ones, mantissa
// non-zero) and never compares a float, so it shares nothing with the
// realization's ordered `simd_eq`. Edge values: quiet and signalling-pattern
// NaN, negative NaN, full payload, ±inf (exponent all ones but NOT NaN), ±0,
// the smallest subnormal, MAX. Lengths cover every lane-group boundary of the
// 8-lane f64 and 16-lane f32 packers.

const NAN_LENS: [usize; 12] = [0, 1, 7, 8, 15, 16, 17, 63, 64, 65, 130, 200];

fn nan_bits_f64(b: u64) -> bool {
    (b >> 52) & 0x7FF == 0x7FF && b & ((1u64 << 52) - 1) != 0
}

fn nan_bits_f32(b: u32) -> bool {
    (b >> 23) & 0xFF == 0xFF && b & ((1u32 << 23) - 1) != 0
}

fn nan_lane_f64(n: usize, rng: &mut SplitMix64) -> Vec<f64> {
    const EDGES: [u64; 11] = [
        0x7FF8_0000_0000_0000, 0xFFF8_0000_0000_0000, 0x7FF0_0000_0000_0001, 0x7FFF_FFFF_FFFF_FFFF,
        0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000, 0x0000_0000_0000_0000, 0x8000_0000_0000_0000,
        0x0000_0000_0000_0001, 0x7FEF_FFFF_FFFF_FFFF, 0x3FF0_0000_0000_0000,
    ];
    (0..n)
        .map(|_| {
            let r = rng.next();
            if r.is_multiple_of(3) {
                f64::from_bits(EDGES[(r >> 8) as usize % EDGES.len()])
            } else {
                f64::from_bits(rng.next())
            }
        })
        .collect()
}

fn nan_lane_f32(n: usize, rng: &mut SplitMix64) -> Vec<f32> {
    const EDGES: [u32; 11] = [
        0x7FC0_0000, 0xFFC0_0000, 0x7F80_0001, 0x7FFF_FFFF, 0x7F80_0000, 0xFF80_0000, 0x0000_0000, 0x8000_0000,
        0x0000_0001, 0x7F7F_FFFF, 0x3F80_0000,
    ];
    (0..n)
        .map(|_| {
            let r = rng.next();
            if r.is_multiple_of(3) {
                f32::from_bits(EDGES[(r >> 8) as usize % EDGES.len()])
            } else {
                f32::from_bits(rng.next() as u32)
            }
        })
        .collect()
}

fn check_nan_presence_bijection() -> Result<(), u32> {
    let mut rng = SplitMix64(0x0BAD_C0DE_F00D_0013);
    let mut nan_rows = 0usize;
    let mut witnessed = 0u64;
    for (li, &n) in NAN_LENS.iter().enumerate() {
        let code = li as u32;
        let words = words_for(n);
        let v64 = nan_lane_f64(n, &mut rng);
        let v32 = nan_lane_f32(n, &mut rng);

        // lane → mask, against the bit-pattern reference; surplus word and tail zero.
        let mut got = vec![u64::MAX; words + 1];
        not_nan_f64_to_mask(&v64, &mut got);
        if got != reference_mask(n, words + 1, |i| !nan_bits_f64(v64[i].to_bits())) {
            return Err(0x1300 | code);
        }
        nan_rows += v64.iter().filter(|x| nan_bits_f64(x.to_bits())).count();
        let mut got32 = vec![u64::MAX; words + 1];
        not_nan_f32_to_mask(&v32, &mut got32);
        if got32 != reference_mask(n, words + 1, |i| !nan_bits_f32(v32[i].to_bits())) {
            return Err(0x1310 | code);
        }

        // A random presence plane with set bits past `n` (dead bits).
        let mut presence: Vec<u64> = (0..words + 1).map(|_| rng.next()).collect();
        if !n.is_multiple_of(64) {
            presence[n / 64] |= !0u64 << (n % 64);
        }
        let bit = |p: &[u64], i: usize| (p[i / 64] >> (i % 64)) & 1 == 1;

        // Witness, against the reference count over live rows only.
        let want = (0..n)
            .filter(|&i| bit(&presence, i) == nan_bits_f64(v64[i].to_bits()))
            .count() as u64;
        if presence_nan_mismatches_f64(&v64, &presence) != want {
            return Err(0x1340 | code);
        }
        witnessed += want;
        let want32 = (0..n)
            .filter(|&i| bit(&presence, i) == nan_bits_f32(v32[i].to_bits()))
            .count() as u64;
        if presence_nan_mismatches_f32(&v32, &presence) != want32 {
            return Err(0x1350 | code);
        }

        // mask → lane: NaN exactly under clear bits, set rows bit-identical.
        let mut s64 = v64.clone();
        nan_where_clear_f64(&presence, &mut s64);
        for i in 0..n {
            let ok = if bit(&presence, i) {
                s64[i].to_bits() == v64[i].to_bits()
            } else {
                nan_bits_f64(s64[i].to_bits())
            };
            if !ok {
                return Err(0x1320 | code);
            }
        }
        let mut s32 = v32.clone();
        nan_where_clear_f32(&presence, &mut s32);
        for i in 0..n {
            let ok = if bit(&presence, i) {
                s32[i].to_bits() == v32[i].to_bits()
            } else {
                nan_bits_f32(s32[i].to_bits())
            };
            if !ok {
                return Err(0x1330 | code);
            }
        }

        // The bijection: a derived plane agrees with its lane; stamping NaN under
        // (random AND derived) makes the lane agree with that plane, and
        // re-deriving returns the plane bit for bit.
        let mut derived = vec![0u64; words];
        not_nan_f64_to_mask(&v64, &mut derived);
        if presence_nan_mismatches_f64(&v64, &derived) != 0 {
            return Err(0x1360 | code);
        }
        let mut plane = vec![0u64; words];
        mask_and(&presence[..words], &derived, &mut plane);
        let mut stamped = v64.clone();
        nan_where_clear_f64(&plane, &mut stamped);
        let mut again = vec![0u64; words];
        not_nan_f64_to_mask(&stamped, &mut again);
        if presence_nan_mismatches_f64(&stamped, &plane) != 0 || again != plane {
            return Err(0x1370 | code);
        }
        let mut derived32 = vec![0u64; words];
        not_nan_f32_to_mask(&v32, &mut derived32);
        let mut plane32 = vec![0u64; words];
        mask_and(&presence[..words], &derived32, &mut plane32);
        let mut stamped32 = v32.clone();
        nan_where_clear_f32(&plane32, &mut stamped32);
        let mut again32 = vec![0u64; words];
        not_nan_f32_to_mask(&stamped32, &mut again32);
        if presence_nan_mismatches_f32(&v32, &derived32) != 0
            || presence_nan_mismatches_f32(&stamped32, &plane32) != 0
            || again32 != plane32
        {
            return Err(0x1380 | code);
        }
    }
    // Anti-vacuity: NaN rows of the edge kinds exist, and the witness fires.
    if nan_rows < 40 {
        return Err(0x13F0);
    }
    if witnessed < 100 {
        return Err(0x13F1);
    }
    Ok(())
}

// ── 0x139x–0x13Cx: SQL comparisons over a NULL=NaN lane, and NOT under presence ─
//
// The reference orders floats by their BIT PATTERN (sign-magnitude to a signed
// key, `-0` and `+0` both key 0) and treats a NaN pattern as NULL, so it never
// performs a float compare. TRUE(x op t) = neither is NULL and key(x) op key(t);
// FALSE = neither is NULL and not key(x) op key(t). `mask_not_under(T, presence)`
// must equal FALSE exactly when `presence` is the PREDICATE's presence (the
// column's, or empty for a NULL threshold): a bare complement would wrongly set
// every NULL row, and the column's plane under a NULL threshold every present one.

fn key64(b: u64) -> Option<i128> {
    if nan_bits_f64(b) {
        return None;
    }
    let mag = (b & 0x7FFF_FFFF_FFFF_FFFF) as i128;
    Some(if b >> 63 == 1 { -mag } else { mag })
}

fn key32(b: u32) -> Option<i128> {
    if nan_bits_f32(b) {
        return None;
    }
    let mag = (b & 0x7FFF_FFFF) as i128;
    Some(if b >> 31 == 1 { -mag } else { mag })
}

/// `op` 0..6 = lt, le, gt, ge, eq, ne over the reference keys.
fn ref_rel(op: usize, a: i128, b: i128) -> bool {
    match op {
        0 => a < b,
        1 => a <= b,
        2 => a > b,
        3 => a >= b,
        4 => a == b,
        _ => a != b,
    }
}

fn check_sql_null_predicates() -> Result<(), u32> {
    type F64Op = fn(&[f64], f64, &mut [u64]);
    type F32Op = fn(&[f32], f32, &mut [u64]);
    let ops64: [F64Op; 6] =
        [lt_f64_to_mask, le_f64_to_mask, gt_f64_to_mask, ge_f64_to_mask, eq_f64_to_mask, ne_f64_to_mask];
    let ops32: [F32Op; 6] =
        [lt_f32_to_mask, le_f32_to_mask, gt_f32_to_mask, ge_f32_to_mask, eq_f32_to_mask, ne_f32_to_mask];
    let thr64: [u64; 9] = [
        0x7FF8_0000_0000_0000, 0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7FF0_0000_0000_0000,
        0xFFF0_0000_0000_0000, 0x0000_0000_0000_0001, 0x3FF0_0000_0000_0000, 0xBFF0_0000_0000_0000,
        0x7FEF_FFFF_FFFF_FFFF,
    ];
    let thr32: [u32; 9] = [
        0x7FC0_0000, 0x0000_0000, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x0000_0001, 0x3F80_0000, 0xBF80_0000,
        0x7F7F_FFFF,
    ];
    let mut rng = SplitMix64(0x5A1_0000_0000_0013);
    let mut ieee_not_would_leak = 0usize;
    let mut true_bits = 0usize;
    for &n in NAN_LENS.iter() {
        let words = words_for(n);
        let mut v64 = nan_lane_f64(n, &mut rng);
        let mut v32 = nan_lane_f32(n, &mut rng);
        // Plant the thresholds into the lane so `=` and the boundaries of `<=`/`>=` fire.
        for i in (0..n).step_by(5) {
            v64[i] = f64::from_bits(thr64[i % thr64.len()]);
            v32[i] = f32::from_bits(thr32[i % thr32.len()]);
        }
        let mut present = vec![0u64; words];
        not_nan_f64_to_mask(&v64, &mut present);
        let mut present32 = vec![0u64; words];
        not_nan_f32_to_mask(&v32, &mut present32);
        for (ti, (&t64, &t32)) in thr64.iter().zip(&thr32).enumerate() {
            for op in 0..6 {
                let code = ((ti as u32) << 4) | op as u32;
                // f64 TRUE plane, with a surplus word that must come back zero.
                let mut got = vec![u64::MAX; words + 1];
                ops64[op](&v64, f64::from_bits(t64), &mut got);
                let truth = |i: usize| match (key64(v64[i].to_bits()), key64(t64)) {
                    (Some(a), Some(b)) => Some(ref_rel(op, a, b)),
                    _ => None,
                };
                if got != reference_mask(n, words + 1, |i| truth(i) == Some(true)) {
                    return Err(0x1_3900 | code);
                }
                true_bits += (0..n).filter(|&i| truth(i) == Some(true)).count();
                // NOT under the predicate's presence (empty for a NULL
                // threshold) is exactly the FALSE plane.
                let pred_present = if key64(t64).is_some() {
                    present.clone()
                } else {
                    vec![0u64; words]
                };
                let mut neg = vec![0u64; words];
                mask_not_under(&got[..words], &pred_present, &mut neg);
                if neg != reference_mask(n, words, |i| truth(i) == Some(false)) {
                    return Err(0x1_3B00 | code);
                }
                // Rows a bare complement would wrongly report as FALSE: NULL rows.
                ieee_not_would_leak += (0..n)
                    .filter(|&i| truth(i).is_none() && key64(t64).is_some())
                    .count();

                let mut got32 = vec![u64::MAX; words + 1];
                ops32[op](&v32, f32::from_bits(t32), &mut got32);
                let truth32 = |i: usize| match (key32(v32[i].to_bits()), key32(t32)) {
                    (Some(a), Some(b)) => Some(ref_rel(op, a, b)),
                    _ => None,
                };
                if got32 != reference_mask(n, words + 1, |i| truth32(i) == Some(true)) {
                    return Err(0x1_3A00 | code);
                }
                let pred_present32 = if key32(t32).is_some() {
                    present32.clone()
                } else {
                    vec![0u64; words]
                };
                let mut neg32 = vec![0u64; words];
                mask_not_under(&got32[..words], &pred_present32, &mut neg32);
                if neg32 != reference_mask(n, words, |i| truth32(i) == Some(false)) {
                    return Err(0x1_3C00 | code);
                }
            }
        }
    }
    // Anti-vacuity: TRUE rows exist, and NULL rows exist where a bare NOT would leak.
    if true_bits < 1000 {
        return Err(0x13F2);
    }
    if ieee_not_would_leak < 500 {
        return Err(0x13F3);
    }
    Ok(())
}

// ============================================================================
// IEEE 754 bit-exactness: the polyfill contract for the float facade
// ============================================================================
//
// Every float method of the facade must return the SAME BITS on every CPU:
// each operation is one correctly rounded IEEE 754 operation, never an
// estimate, never a narrow-compute-widen round trip. This group checks that
// two ways, on whichever realization the build compiled:
//
//   1. lane by lane against the scalar IEEE operation (`+ - * /`, `sqrt`,
//      single-rounded FMA, round-half-even, `floor`, `abs`, `copysign`,
//      `1/x`, the six compares and the three classifications), and
//   2. by folding every result into one digest that must equal
//      [`IEEE_GOLDEN`] — the same constant on AVX-512, AVX2, AVX, x86-64-v2,
//      NEON, wasm simd128, wasm scalar and the `core::simd` backend. A
//      realization whose scalar reference itself were off would still be
//      caught by the constant.
//
// What IEEE 754 leaves open, and this group therefore does not pin:
//   * NaN sign and payload: any NaN counts as the one canonical NaN.
//   * `simd_min` / `simd_max` of `+0` and `-0`: the lane is skipped.
//   * `simd_min` / `simd_max` with a NaN operand on the 512-bit types: the
//     AVX-512 realization is the raw `vminps`/`vmaxps` (second operand), the
//     others ignore the NaN. Pre-existing and left untouched; skipped here.
//     The 256-bit types are checked with NaN operands (NaN ignored, as
//     `f32::min`).
// Reductions (`reduce_sum`, …) are outside this group: their summation order
// is a property of the realization.

/// Digest every realization must reproduce (see [`ieee_digest`]).
pub const IEEE_GOLDEN: u64 = 0xEE52_C9E7_819D_32C3;

/// FNV-1a over the canonical result bits of every operation in the group.
struct Fnv(u64);
impl Fnv {
    fn word(&mut self, x: u64) {
        for b in x.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
}

fn canon32(x: f32) -> u64 {
    if x.is_nan() {
        0x7FC0_0000
    } else {
        u64::from(x.to_bits())
    }
}
fn canon64(x: f64) -> u64 {
    if x.is_nan() {
        0x7FF8_0000_0000_0000
    } else {
        x.to_bits()
    }
}

const IEEE_SPECIALS: [f64; 20] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    1.5,
    2.5,
    -2.5,
    3.0,
    1e-3,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    0.1,
    -7.75,
    16777217.0,
    1e30,
    -1e-30,
    4.0,
    1e-45,
];

macro_rules! ieee_group {
    ($vec:ident, $elem:ident, $lanes:expr, $canon:ident, $fma:ident, $from_bits:expr, $wide_nan_minmax:expr,
     $rng:ident, $h:ident, $code:expr) => {{
        for round in 0..600usize {
            let gen = |r: &mut SplitMix64, salt: usize| -> [$elem; $lanes] {
                core::array::from_fn(|i| {
                    if round % 3 == 0 {
                        IEEE_SPECIALS[(round + i * 7 + salt * 5) % IEEE_SPECIALS.len()] as $elem
                    } else {
                        $from_bits(r.next())
                    }
                })
            };
            let (a, b, c) = (gen(&mut $rng, 0), gen(&mut $rng, 1), gen(&mut $rng, 2));
            let (va, vb, vc) = ($vec::from_array(a), $vec::from_array(b), $vec::from_array(c));
            // (result lanes, scalar IEEE reference lanes)
            let ops: [([$elem; $lanes], [$elem; $lanes]); 11] = [
                ((va + vb).to_array(), core::array::from_fn(|i| a[i] + b[i])),
                ((va - vb).to_array(), core::array::from_fn(|i| a[i] - b[i])),
                ((va * vb).to_array(), core::array::from_fn(|i| a[i] * b[i])),
                ((va / vb).to_array(), core::array::from_fn(|i| a[i] / b[i])),
                (va.sqrt().to_array(), a.map($elem::sqrt)),
                (va.mul_add(vb, vc).to_array(), core::array::from_fn(|i| $fma(a[i], b[i], c[i]))),
                (va.round().to_array(), a.map($elem::round_ties_even)),
                (va.floor().to_array(), a.map($elem::floor)),
                (va.abs().to_array(), a.map($elem::abs)),
                (va.copysign(vb).to_array(), core::array::from_fn(|i| a[i].copysign(b[i]))),
                (va.recip().to_array(), a.map(|x| 1.0 / x)),
            ];
            for (k, (got, want)) in ops.iter().enumerate() {
                for i in 0..$lanes {
                    // abs and copysign are bit operations: exact even on NaN.
                    let (g, w) = if k == 8 || k == 9 {
                        (u64::from(got[i].to_bits()), u64::from(want[i].to_bits()))
                    } else {
                        ($canon(got[i]), $canon(want[i]))
                    };
                    if g != w {
                        return Err($code + k as u32);
                    }
                    $h.word(g);
                }
            }
            let bit = |f: &dyn Fn(usize) -> bool| -> u64 { (0..$lanes).filter(|&i| f(i)).fold(0, |m, i| m | (1 << i)) };
            let masks: [(u64, u64); 9] = [
                (va.simd_eq(vb).to_bitmask().into(), bit(&|i| a[i] == b[i])),
                (va.simd_ne(vb).to_bitmask().into(), bit(&|i| a[i] != b[i])),
                (va.simd_lt(vb).to_bitmask().into(), bit(&|i| a[i] < b[i])),
                (va.simd_le(vb).to_bitmask().into(), bit(&|i| a[i] <= b[i])),
                (va.simd_gt(vb).to_bitmask().into(), bit(&|i| a[i] > b[i])),
                (va.simd_ge(vb).to_bitmask().into(), bit(&|i| a[i] >= b[i])),
                (va.is_nan().to_bitmask().into(), bit(&|i| a[i].is_nan())),
                (va.is_finite().to_bitmask().into(), bit(&|i| a[i].is_finite())),
                (va.is_infinite().to_bitmask().into(), bit(&|i| a[i].is_infinite())),
            ];
            for (k, (g, w)) in masks.iter().enumerate() {
                if g != w {
                    return Err($code + 0x20 + k as u32);
                }
                $h.word(*g);
            }
            let (mn, mx) = (va.simd_min(vb).to_array(), va.simd_max(vb).to_array());
            for i in 0..$lanes {
                let mixed_zero = a[i] == 0.0 && b[i] == 0.0 && a[i].to_bits() != b[i].to_bits();
                let nan = a[i].is_nan() || b[i].is_nan();
                if mixed_zero || (nan && !$wide_nan_minmax) {
                    continue;
                }
                if $canon(mn[i]) != $canon(a[i].min(b[i])) || $canon(mx[i]) != $canon(a[i].max(b[i])) {
                    return Err($code + 0x40);
                }
                $h.word($canon(mn[i]));
                $h.word($canon(mx[i]));
            }
        }
    }};
}

/// Runs the IEEE group and returns its digest, or the code of the first lane
/// that differs from the scalar IEEE operation.
pub fn ieee_digest() -> Result<u64, u32> {
    let mut rng = SplitMix64(0x1EEE_0754_0000_0001);
    let mut h = Fnv(0xCBF2_9CE4_8422_2325);
    let f32b = |x: u64| f32::from_bits(x as u32);
    let f64b = |x: u64| f64::from_bits(x);
    ieee_group!(F32x16, f32, 16, canon32, mul_add_f32, f32b, false, rng, h, 0xC000);
    ieee_group!(F64x8, f64, 8, canon64, mul_add_f64, f64b, false, rng, h, 0xC100);
    ieee_group!(F32x8, f32, 8, canon32, mul_add_f32, f32b, true, rng, h, 0xC200);
    ieee_group!(F64x4, f64, 4, canon64, mul_add_f64, f64b, true, rng, h, 0xC300);

    // Slice FMA `acc[i] += a[i] * b[i]`: the 16/8-lane body and the scalar
    // tail must both be the single-rounded FMA, at every remainder length.
    for n in [0usize, 1, 7, 8, 15, 16, 17, 31, 33, 100] {
        let a32: Vec<f32> = (0..n).map(|_| f32b(rng.next())).collect();
        let b32: Vec<f32> = (0..n).map(|_| f32b(rng.next())).collect();
        let mut acc32: Vec<f32> = (0..n).map(|_| f32b(rng.next())).collect();
        let want32: Vec<f32> = (0..n)
            .map(|i| mul_add_f32(a32[i], b32[i], acc32[i]))
            .collect();
        add_mul_f32(&mut acc32, &a32, &b32);
        let a64: Vec<f64> = (0..n).map(|_| f64b(rng.next())).collect();
        let b64: Vec<f64> = (0..n).map(|_| f64b(rng.next())).collect();
        let mut acc64: Vec<f64> = (0..n).map(|_| f64b(rng.next())).collect();
        let want64: Vec<f64> = (0..n)
            .map(|i| mul_add_f64(a64[i], b64[i], acc64[i]))
            .collect();
        add_mul_f64(&mut acc64, &a64, &b64);
        for i in 0..n {
            if canon32(acc32[i]) != canon32(want32[i]) {
                return Err(0xC400);
            }
            if canon64(acc64[i]) != canon64(want64[i]) {
                return Err(0xC401);
            }
            h.word(canon32(acc32[i]));
            h.word(canon64(acc64[i]));
        }
    }
    Ok(h.0)
}

/// The float facade is IEEE 754 bit-exact and returns the same bits on every
/// realization (see the section comment above for the exact scope).
fn check_ieee_bit_exact() -> Result<(), u32> {
    if ieee_digest()? != IEEE_GOLDEN {
        return Err(0xC4FF);
    }
    Ok(())
}

/// Digest of [`check_unary_fn`]; the same on every realization.
pub const UNARY_GOLDEN: u64 = 0x3537_DEE8_E821_71EA;

/// Every `UnaryFn` over every BF16 and F16 value and over 65,536 `f32` values.
/// The 16-bit results are correctly rounded and the `f32` ones are made of
/// single IEEE operations, so one constant holds everywhere. NaN counts as one
/// value, whatever its payload.
pub fn unary_digest() -> u64 {
    use ndarray::hpc::quantized::{BF16, F16};
    use UnaryFn::*;
    const ALL: [UnaryFn; 28] = [
        Acos,
        Acosh,
        Asin,
        Asinh,
        Atan,
        Atanh,
        Cosh,
        Sinh,
        Tan,
        Log,
        Reciprocal,
        RoundTiesEven,
        Sign,
        Softplus,
        Softsign,
        Mish,
        HardSwish,
        Gelu,
        GeluTanh,
        Celu { alpha: 1.3 },
        Elu { alpha: 0.7 },
        LeakyRelu { alpha: 0.01 },
        Selu {
            alpha: 1.673_263_2,
            gamma: 1.050_701,
        },
        Shrink { lambd: 0.5, bias: 0.25 },
        Swish { alpha: 1.1 },
        Clip { min: -1.25, max: 2.0 },
        ThresholdedRelu { alpha: 1.0 },
        Swish { alpha: 1.0 },
    ];
    fn fold<T: LaneElement>(h: &mut Fnv, x: Vec<T>, bits: fn(T) -> u64, nan: fn(T) -> bool) {
        let x = ndarray::Array1::from(x);
        let mut y = x.clone();
        for f in ALL {
            f.apply(x.view(), y.view_mut());
            for &v in &y {
                h.word(if nan(v) { u64::MAX } else { bits(v) });
            }
        }
    }
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    let all = 0..=u16::MAX;
    fold(&mut h, all.clone().map(BF16).collect(), |v| v.0.into(), |v| v.to_f32().is_nan());
    fold(&mut h, all.clone().map(F16).collect(), |v| v.0.into(), |v| v.to_f32().is_nan());
    let spread = |b: u16| f32::from_bits(u32::from(b) << 16 | u32::from(b).wrapping_mul(40_503) & 0xffff);
    fold(&mut h, all.map(spread).collect(), |v| v.to_bits().into(), f32::is_nan);
    h.0
}

fn check_unary_fn() -> Result<(), u32> {
    if unary_digest() != UNARY_GOLDEN {
        return Err(0xE00);
    }
    Ok(())
}

/// Digest of [`check_blocks4`]; the same on every realization.
pub const BLOCKS4_GOLDEN: u64 = 0x4CF3_2B70_57AF_ED23;

/// Both products with 4-bit weights, over every block size, columns that end
/// within a lane, a block and 64 bytes of codes, and rows that fill a tile and
/// do not. Each step is one IEEE operation in a fixed order.
pub fn blocks4_digest() -> u64 {
    use ndarray::simd::{matmul_blocks4_f32, matmul_blocks4_i8, Blocks4};
    let mut rng = SplitMix64(0x4B17);
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    let n = 5;
    for block in [16usize, 32, 64, 128, 256] {
        for k in [1usize, 37, 128, 133, 300] {
            let blocks = k.div_ceil(block);
            let bytes = |rng: &mut SplitMix64, len: usize| (0..len).map(|_| rng.next() as u8).collect::<Vec<u8>>();
            let codes = bytes(&mut rng, n * blocks * block / 2);
            let zeros = bytes(&mut rng, n * blocks.div_ceil(2));
            let real = |rng: &mut SplitMix64| rng.next() as i32 as f32 / 1e9;
            let scales: Vec<f32> = (0..n * blocks).map(|_| real(&mut rng)).collect();
            let a = ndarray::Array2::from_shape_simple_fn((10, k), || real(&mut rng));
            for zeros in [Some(&zeros[..]), None] {
                let w = Blocks4::padded(n, k, block, &codes, &scales, zeros).unwrap();
                for product in [matmul_blocks4_f32, matmul_blocks4_i8] {
                    let mut y = ndarray::Array2::zeros((10, n));
                    product(a.view(), &w, y.view_mut());
                    y.iter().for_each(|v: &f32| h.word(v.to_bits().into()));
                }
            }
        }
    }
    h.0
}

fn check_blocks4() -> Result<(), u32> {
    if blocks4_digest() != BLOCKS4_GOLDEN {
        return Err(0x1700);
    }
    Ok(())
}
