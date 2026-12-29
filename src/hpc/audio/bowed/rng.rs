//! Small deterministic random source, so that a seed always gives the same take.

/// xorshift64* generator.
#[derive(Clone, Debug)]
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        // splitmix step: neighbouring seeds must not give neighbouring streams
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Rng((z ^ (z >> 31)) | 1)
    }

    pub(crate) fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Two independent standard normal values.
    pub(crate) fn normal_pair(&mut self) -> (f64, f64) {
        let r = (-2.0 * (self.uniform() + 1e-300).ln()).sqrt();
        let (s, c) = (2.0 * core::f64::consts::PI * self.uniform()).sin_cos();
        (r * c, r * s)
    }

    pub(crate) fn normal(&mut self) -> f64 {
        self.normal_pair().0
    }
}
