//! Bridge between ndarray Fingerprint<256> (2KB) and Base17 (34 bytes).
//!
//! Converts flat 16384-bit fingerprint planes to i16\[17\] base patterns
//! using golden-step octave averaging.
//!
//! This is a self-contained port of the bgz17 crate's `base17` module,
//! ensuring data interoperability without adding an external dependency.

const BASE_DIM: usize = 17;
const FULL_DIM: usize = 16384;
const GOLDEN_STEP: usize = 11;
const FP_SCALE: f64 = 256.0;

/// Golden-step position table.
const GOLDEN_POS: [u8; BASE_DIM] = {
    let mut t = [0u8; BASE_DIM];
    let mut i = 0;
    while i < BASE_DIM {
        t[i] = ((i * GOLDEN_STEP) % BASE_DIM) as u8;
        i += 1;
    }
    t
};

/// Number of octaves.
const N_OCTAVES: usize = (FULL_DIM + BASE_DIM - 1) / BASE_DIM;

/// 17-dimensional base pattern. 34 bytes.
///
/// Each dimension is an i16 fixed-point value (scaled by 256) representing
/// the average of golden-step-selected positions from a 16384-element accumulator.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Base17 {
    pub dims: [i16; BASE_DIM],
}

// ============================================================================
// Kernels: one body each on `crate::simd::I32x16`, whose backend
// (AVX-512 / AVX2 / NEON / wasm / scalar) `crate::simd` selects at compile
// time. Dims 0..16 go through one 16-lane vector; dim 16 is added scalar.
// ============================================================================

/// Per-dimension L1 weights for dims 0..16 (dim 16 has weight 1): dim 0
/// weighs 20, dims 1..=6 weigh 3, the rest 1, as in the bgz17 crate's
/// `Base17::l1_weighted`.
const WEIGHT_VEC: [i32; 16] = [20, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1];

#[inline]
fn l1_kernel(a: &[i16; 17], b: &[i16; 17]) -> u32 {
    let va = crate::simd::I32x16::from_i16_slice(a);
    let vb = crate::simd::I32x16::from_i16_slice(b);
    let sum16 = (va - vb).abs().reduce_sum() as u32;
    sum16 + (a[16] as i32 - b[16] as i32).unsigned_abs()
}

#[inline]
fn l1_weighted_kernel(a: &[i16; 17], b: &[i16; 17]) -> u32 {
    let va = crate::simd::I32x16::from_i16_slice(a);
    let vb = crate::simd::I32x16::from_i16_slice(b);
    let vw = crate::simd::I32x16::from_array(WEIGHT_VEC);
    let sum16 = ((va - vb).abs() * vw).reduce_sum() as u32;
    sum16 + (a[16] as i32 - b[16] as i32).unsigned_abs()
}

#[inline]
fn sign_agreement_kernel(a: &[i16; 17], b: &[i16; 17]) -> u32 {
    let va = crate::simd::I32x16::from_i16_slice(a);
    let vb = crate::simd::I32x16::from_i16_slice(b);
    // Equal signs <=> the XOR of the sign-extended lanes is non-negative.
    let count16 = (va ^ vb).cmpge_zero_mask().count_ones();
    count16 + u32::from((a[16] >= 0) == (b[16] >= 0))
}

#[inline]
fn xor_bind_kernel(a: &[i16; 17], b: &[i16; 17]) -> [i16; 17] {
    let va = crate::simd::I32x16::from_i16_slice(a);
    let vb = crate::simd::I32x16::from_i16_slice(b);
    // The low 16 bits of the XOR of two sign-extended lanes are the XOR
    // of the i16 inputs, so narrowing is exact.
    let narrow = (va ^ vb).to_i16_array();
    let mut dims = [0i16; 17];
    dims[..16].copy_from_slice(&narrow);
    dims[16] = (a[16] as u16 ^ b[16] as u16) as i16;
    dims
}

/// Deterministic PRNG step (PCG-like LCG).
#[inline(always)]
fn prng_step(state: &mut u64) {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
}

/// Compute noise value from PRNG state.
#[inline(always)]
fn noise_from_state(state: u64, scale: i16) -> i16 {
    ((state >> 33) as i16).wrapping_mul(scale) >> 15
}

#[inline]
fn inject_noise_kernel(dims: &[i16; 17], scale: i16, seed: u64) -> [i16; 17] {
    let mut state = seed;
    let mut noise_vals = [0i32; 16];
    for v in &mut noise_vals {
        prng_step(&mut state);
        *v = noise_from_state(state, scale) as i32;
    }
    let vd = crate::simd::I32x16::from_i16_slice(dims);
    let vn = crate::simd::I32x16::from_array(noise_vals);
    // i16 + i16 fits in i32; clamping to the i16 range is i16 saturating_add.
    let clamped = (vd + vn)
        .simd_min(crate::simd::I32x16::splat(i16::MAX as i32))
        .simd_max(crate::simd::I32x16::splat(i16::MIN as i32));
    let mut result = [0i16; 17];
    result[..16].copy_from_slice(&clamped.to_i16_array());
    prng_step(&mut state);
    result[16] = dims[16].saturating_add(noise_from_state(state, scale));
    result
}

// Scalar oracles for the kernels above (test-only).
#[cfg(test)]
mod oracle {
    use super::{noise_from_state, prng_step};

    pub fn l1(a: &[i16; 17], b: &[i16; 17]) -> u32 {
        (0..17)
            .map(|i| (a[i] as i32 - b[i] as i32).unsigned_abs())
            .sum()
    }

    pub fn l1_weighted(a: &[i16; 17], b: &[i16; 17]) -> u32 {
        (0..17)
            .map(|i| {
                let w = if i == 0 {
                    20
                } else if i < 7 {
                    3
                } else {
                    1
                };
                (a[i] as i32 - b[i] as i32).unsigned_abs() * w
            })
            .sum()
    }

    pub fn sign_agreement(a: &[i16; 17], b: &[i16; 17]) -> u32 {
        (0..17).filter(|&i| (a[i] >= 0) == (b[i] >= 0)).count() as u32
    }

    pub fn xor_bind(a: &[i16; 17], b: &[i16; 17]) -> [i16; 17] {
        core::array::from_fn(|i| (a[i] as u16 ^ b[i] as u16) as i16)
    }

    pub fn inject_noise(dims: &[i16; 17], scale: i16, seed: u64) -> [i16; 17] {
        let mut state = seed;
        core::array::from_fn(|i| {
            prng_step(&mut state);
            dims[i].saturating_add(noise_from_state(state, scale))
        })
    }
}

/// SPO triple of Base17 patterns. 102 bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpoBase17 {
    pub subject: Base17,
    pub predicate: Base17,
    pub object: Base17,
}

/// Palette edge: 3-byte compressed SPO triple (one u8 index per plane).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PaletteEdge {
    pub s_idx: u8,
    pub p_idx: u8,
    pub o_idx: u8,
}

impl Base17 {
    /// Byte size of serialized form.
    pub const BYTE_SIZE: usize = BASE_DIM * 2; // 34

    /// Encode i8\[16384\] accumulator into a Base17 pattern.
    ///
    /// For each of 17 base dimensions, averages the accumulator values at
    /// golden-step-selected positions across all octaves, then scales by
    /// FP_SCALE (256) into fixed-point i16.
    pub fn encode(acc: &[i8]) -> Self {
        assert!(acc.len() >= FULL_DIM);
        let mut sum = [0i64; BASE_DIM];
        let mut count = [0u32; BASE_DIM];

        for octave in 0..N_OCTAVES {
            for bi in 0..BASE_DIM {
                let dim = octave * BASE_DIM + GOLDEN_POS[bi] as usize;
                if dim < FULL_DIM {
                    sum[bi] += acc[dim] as i64;
                    count[bi] += 1;
                }
            }
        }

        let mut dims = [0i16; BASE_DIM];
        for d in 0..BASE_DIM {
            if count[d] > 0 {
                let mean = sum[d] as f64 / count[d] as f64;
                dims[d] = (mean * FP_SCALE).round().clamp(-32768.0, 32767.0) as i16;
            }
        }
        Base17 { dims }
    }

    /// All-zero pattern (identity for xor_bind).
    pub fn zero() -> Self {
        Base17 { dims: [0i16; BASE_DIM] }
    }

    /// L1 (Manhattan) distance — multi-versioned kernel.
    ///
    /// Runtime dispatch via LazyLock: AVX-512 → AVX2 → scalar.
    /// One binary serves all ISAs.
    #[inline]
    pub fn l1(&self, other: &Base17) -> u32 {
        l1_kernel(&self.dims, &other.dims)
    }

    /// PCDVQ-informed L1: weight sign dimension 20x over mantissa.
    ///
    /// From arxiv 2506.05432: direction (sign) is 20x more sensitive to
    /// quantization than magnitude. BF16 decomposition maps to polar:
    ///   dim 0 = sign (direction), dims 1-6 = exponent (magnitude scale),
    ///   dims 7-16 = mantissa (fine detail).
    /// PCDVQ-weighted L1 via SIMD: sign=20x, magnitude=3x, detail=1x.
    ///
    /// Runtime dispatch via LazyLock: AVX-512 -> AVX2 -> scalar.
    #[inline]
    pub fn l1_weighted(&self, other: &Base17) -> u32 {
        l1_weighted_kernel(&self.dims, &other.dims)
    }

    /// Sign-bit agreement (out of 17) — multi-versioned kernel.
    ///
    /// Runtime dispatch via LazyLock: AVX-512 -> AVX2 -> scalar.
    #[inline]
    pub fn sign_agreement(&self, other: &Base17) -> u32 {
        sign_agreement_kernel(&self.dims, &other.dims)
    }

    /// XOR bind: path composition in hyperdimensional space.
    /// Self-inverse: `a.xor_bind(&b).xor_bind(&b) == a`.
    ///
    /// Runtime dispatch via LazyLock: AVX-512 -> AVX2 -> scalar.
    #[inline]
    pub fn xor_bind(&self, other: &Base17) -> Base17 {
        let dims = xor_bind_kernel(&self.dims, &other.dims);
        Base17 { dims }
    }

    /// Bundle: element-wise majority vote (set union in VSA).
    ///
    /// For each dimension, sums all patterns and takes the average.
    /// Ties (sum == 0) resolve to 0.
    pub fn bundle(patterns: &[&Base17]) -> Base17 {
        if patterns.is_empty() {
            return Base17::zero();
        }
        let mut dims = [0i16; BASE_DIM];
        let mut sums = [0i64; BASE_DIM];
        for p in patterns {
            for d in 0..BASE_DIM {
                sums[d] += p.dims[d] as i64;
            }
        }
        let n = patterns.len() as i64;
        for d in 0..BASE_DIM {
            dims[d] = (sums[d] / n).clamp(-32768, 32767) as i16;
        }
        Base17 { dims }
    }

    /// Permute: cyclic dimension shift (sequence encoding in VSA).
    ///
    /// `result[i] = self[(i + shift) % 17]`.
    #[inline]
    pub fn permute(&self, shift: usize) -> Base17 {
        let mut dims = [0i16; BASE_DIM];
        for i in 0..BASE_DIM {
            dims[i] = self.dims[(i + shift) % BASE_DIM];
        }
        Base17 { dims }
    }

    /// #6 Thought Randomization — calibrated noise injection on Base17.
    /// Flip dims with magnitude proportional to coefficient of variation.
    /// Science: Kirkpatrick et al. (1983), Rahimi & Recht (2007).
    ///
    /// Runtime dispatch via LazyLock: AVX-512 -> AVX2 -> scalar.
    pub fn inject_noise(&self, cv: f32, seed: u64) -> Base17 {
        let scale = (cv * 32767.0).min(32767.0) as i16;
        let dims = inject_noise_kernel(&self.dims, scale, seed);
        Base17 { dims }
    }

    /// Serialize to 34 bytes (little-endian).
    pub fn to_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut buf = [0u8; Self::BYTE_SIZE];
        for i in 0..BASE_DIM {
            let b = self.dims[i].to_le_bytes();
            buf[i * 2] = b[0];
            buf[i * 2 + 1] = b[1];
        }
        buf
    }

    /// Deserialize from 34 bytes (little-endian).
    pub fn from_bytes(buf: &[u8; Self::BYTE_SIZE]) -> Self {
        let mut dims = [0i16; BASE_DIM];
        for i in 0..BASE_DIM {
            dims[i] = i16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]);
        }
        Base17 { dims }
    }
}

impl SpoBase17 {
    /// Byte size of serialized form.
    pub const BYTE_SIZE: usize = Base17::BYTE_SIZE * 3; // 102

    /// Encode three i8\[16384\] accumulator planes.
    pub fn encode(s: &[i8], p: &[i8], o: &[i8]) -> Self {
        SpoBase17 {
            subject: Base17::encode(s),
            predicate: Base17::encode(p),
            object: Base17::encode(o),
        }
    }

    /// Combined L1 distance (sum of three planes).
    #[inline]
    pub fn l1(&self, other: &SpoBase17) -> u32 {
        self.subject.l1(&other.subject) + self.predicate.l1(&other.predicate) + self.object.l1(&other.object)
    }

    /// Per-plane L1 distances.
    #[inline]
    pub fn l1_per_plane(&self, other: &SpoBase17) -> (u32, u32, u32) {
        (self.subject.l1(&other.subject), self.predicate.l1(&other.predicate), self.object.l1(&other.object))
    }
}

impl PaletteEdge {
    /// Serialize to 3 bytes.
    pub fn to_bytes(self) -> [u8; 3] {
        [self.s_idx, self.p_idx, self.o_idx]
    }

    /// Deserialize from 3 bytes.
    pub fn from_bytes(b: &[u8; 3]) -> Self {
        PaletteEdge {
            s_idx: b[0],
            p_idx: b[1],
            o_idx: b[2],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel equals its scalar oracle, on random values and on the
    /// i16 extremes where the i32 widening and the noise clamp matter.
    #[test]
    fn kernels_match_scalar_oracles() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let edges = [i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX];
        for round in 0..2000 {
            let mut pick = |r: u64| -> [i16; 17] {
                core::array::from_fn(|_| {
                    let v = next();
                    if r % 3 == 0 {
                        edges[(v % edges.len() as u64) as usize]
                    } else {
                        v as i16
                    }
                })
            };
            let (a, b) = (pick(round), pick(round + 1));
            assert_eq!(l1_kernel(&a, &b), oracle::l1(&a, &b), "l1 {a:?} {b:?}");
            assert_eq!(l1_weighted_kernel(&a, &b), oracle::l1_weighted(&a, &b));
            assert_eq!(sign_agreement_kernel(&a, &b), oracle::sign_agreement(&a, &b));
            assert_eq!(xor_bind_kernel(&a, &b), oracle::xor_bind(&a, &b));
            let seed = next();
            for scale in [i16::MIN, -1, 0, 1, 1000, i16::MAX] {
                assert_eq!(
                    inject_noise_kernel(&a, scale, seed),
                    oracle::inject_noise(&a, scale, seed),
                    "inject_noise scale {scale}"
                );
            }
        }
    }

    #[test]
    fn test_golden_coverage() {
        let mut seen = [false; BASE_DIM];
        for &p in &GOLDEN_POS {
            seen[p as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn test_l1_self_zero() {
        let a = Base17 {
            dims: [100, -50, 0, 127, -128, 1, -1, 50, 25, -25, 0, 0, 0, 0, 0, 0, 0],
        };
        assert_eq!(a.l1(&a), 0);
    }

    #[test]
    fn test_l1_symmetric() {
        let a = Base17 { dims: [100; BASE_DIM] };
        let b = Base17 { dims: [-100; BASE_DIM] };
        assert_eq!(a.l1(&b), b.l1(&a));
    }

    #[test]
    fn test_xor_bind_self_inverse() {
        let a = Base17 {
            dims: [100, -200, 300, -400, 500, -600, 700, -800, 900, -1000, 1100, -1200, 1300, -1400, 1500, -1600, 1700],
        };
        let b = Base17 {
            dims: [-50, 150, -250, 350, -450, 550, -650, 750, -850, 950, -1050, 1150, -1250, 1350, -1450, 1550, -1650],
        };
        let bound = a.xor_bind(&b);
        let recovered = bound.xor_bind(&b);
        assert_eq!(a, recovered, "xor_bind must be its own inverse");
    }

    #[test]
    fn test_xor_bind_identity() {
        let a = Base17 {
            dims: [100, -200, 300, -400, 500, -600, 700, -800, 900, -1000, 1100, -1200, 1300, -1400, 1500, -1600, 1700],
        };
        let zero = Base17::zero();
        assert_eq!(a.xor_bind(&zero), a, "xor_bind with zero must be identity");
    }

    #[test]
    fn test_bundle_single() {
        let a = Base17 { dims: [100; BASE_DIM] };
        let result = Base17::bundle(&[&a]);
        assert_eq!(result, a);
    }

    #[test]
    fn test_bundle_majority() {
        let pos = Base17 { dims: [100; BASE_DIM] };
        let neg = Base17 { dims: [-100; BASE_DIM] };
        let result = Base17::bundle(&[&pos, &pos, &neg]);
        for d in 0..BASE_DIM {
            assert!(result.dims[d] > 0, "dim {} should be positive from majority vote", d);
        }
    }

    #[test]
    fn test_permute_identity() {
        let a = Base17 {
            dims: [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16, 17],
        };
        assert_eq!(a.permute(0), a, "permute(0) must be identity");
        assert_eq!(a.permute(BASE_DIM), a, "permute(17) must wrap to identity");
    }

    #[test]
    fn test_permute_cyclic() {
        let a = Base17 {
            dims: [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16, 17],
        };
        let shifted = a.permute(1);
        for i in 0..BASE_DIM {
            assert_eq!(shifted.dims[i], a.dims[(i + 1) % BASE_DIM]);
        }
    }

    #[test]
    fn test_byte_roundtrip() {
        let a = Base17 {
            dims: [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16, 17],
        };
        let bytes = a.to_bytes();
        let b = Base17::from_bytes(&bytes);
        assert_eq!(a, b);
    }

    #[test]
    fn test_encode_all_zeros() {
        let acc = vec![0i8; FULL_DIM];
        let b = Base17::encode(&acc);
        assert_eq!(b, Base17::zero());
    }

    #[test]
    fn test_encode_all_positive() {
        let acc = vec![1i8; FULL_DIM];
        let b = Base17::encode(&acc);
        // Each dim should average to 1.0, scaled by 256 = 256
        for d in 0..BASE_DIM {
            assert_eq!(b.dims[d], 256, "dim {} should be 256", d);
        }
    }

    #[test]
    fn test_spo_l1_self_zero() {
        let edge = SpoBase17 {
            subject: Base17 { dims: [100; BASE_DIM] },
            predicate: Base17 { dims: [-50; BASE_DIM] },
            object: Base17 { dims: [25; BASE_DIM] },
        };
        assert_eq!(edge.l1(&edge), 0);
    }

    #[test]
    fn test_spo_encode() {
        let s = vec![1i8; FULL_DIM];
        let p = vec![-1i8; FULL_DIM];
        let o = vec![0i8; FULL_DIM];
        let spo = SpoBase17::encode(&s, &p, &o);
        assert!(spo.subject.dims[0] > 0);
        assert!(spo.predicate.dims[0] < 0);
        assert_eq!(spo.object.dims[0], 0);
    }

    #[test]
    fn test_palette_edge_roundtrip() {
        let pe = PaletteEdge {
            s_idx: 42,
            p_idx: 128,
            o_idx: 255,
        };
        let bytes = pe.to_bytes();
        let pe2 = PaletteEdge::from_bytes(&bytes);
        assert_eq!(pe, pe2);
    }

    #[test]
    fn test_l1_weighted_sign_dim_dominates() {
        let a = Base17 { dims: [0; 17] };
        let mut b_sign = Base17 { dims: [0; 17] };
        b_sign.dims[0] = 100;
        let mut b_mant = Base17 { dims: [0; 17] };
        b_mant.dims[10] = 100;

        let d_sign = a.l1_weighted(&b_sign);
        let d_mant = a.l1_weighted(&b_mant);

        assert_eq!(d_sign, 100 * 20);
        assert_eq!(d_mant, 100 * 1);
        assert!(d_sign > d_mant * 10);
    }

    #[test]
    fn test_inject_noise() {
        let b = Base17 { dims: [100; 17] };
        let noisy = b.inject_noise(0.1, 42);
        assert_ne!(b.dims, noisy.dims); // should be different
        let dist = b.l1(&noisy);
        assert!(dist > 0); // noise injected
        assert!(dist < 17 * 32767); // not totally destroyed
    }

    #[test]
    fn test_sign_agreement_self() {
        let a = Base17 {
            dims: [100, -50, 30, 0, 10, -20, 40, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        };
        assert_eq!(a.sign_agreement(&a), BASE_DIM as u32);
    }

    #[test]
    fn test_sign_agreement_opposite() {
        let a = Base17 { dims: [1; BASE_DIM] };
        let b = Base17 { dims: [-1; BASE_DIM] };
        assert_eq!(a.sign_agreement(&b), 0);
    }
}
