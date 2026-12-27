//! 16-bit floats with a carry bit: F16 where the value fits, BF16 where not.
//!
//! F16 keeps 11 significant bits but ends at 65 504 and loses bits below
//! `2^-14`; BF16 keeps 8 over the whole f32 range. A mixed lane stores each
//! element in whichever is the more accurate of the two, with one bit per
//! element naming the BF16 ones. In trained weights 0.01 to 0.03 % of the
//! elements need it, so most words of 64 bits are 0 and their blocks are plain
//! F16.
//!
//! What it buys, measured with `examples/carry_lanes`: a dot product over
//! weights is as accurate as with F16 (8 times BF16), and one with values past
//! the F16 range is as accurate as with BF16, where F16 gives infinity or NaN.
//! Each element is as close as the nearer of the two formats. A sum can be
//! closer than with either, since each of them may lose a different element.
//! Where the range is known to fit, use F16: decoding a mixed lane costs a
//! little more. The numbers are in
//! `.claude/knowledge/carry-lanes-probe.md`.
//!
//! Experimental, see [`super`].
use crate::hpc::quantized::{BF16, F16};
use crate::hpc::unary::LaneElement;
use crate::simd::{F32x16, U32x16};

/// Below `2^-16` the steps of BF16 are no wider than those of F16, `2^-24`.
const LOW: f32 = 1.525_878_9e-5;
/// From here on F16 rounds to infinity.
const HIGH: f32 = 65520.0;

/// Round 16 lanes, ties to even. Returns the elements and the carry bits: bit
/// `i` set says element `i` is BF16. Zero, infinity and NaN are F16.
///
/// # Example
///
/// ```
/// use ndarray::hpc::abakus::carry::{load, store};
/// use ndarray::simd::F32x16;
///
/// let mut x = [0.1f32; 16];
/// x[3] = 1.0e6;
/// let (y, carry) = store(F32x16::from_array(x));
/// assert_eq!(carry, 1 << 3);
/// let y = load(&y, carry).to_array();
/// assert!((y[0] - 0.1).abs() < 0.1 / 2048.0 && (y[3] - 1.0e6).abs() < 1.0e6 / 256.0);
/// ```
#[inline(always)]
pub fn store(v: F32x16) -> ([u16; 16], u16) {
    let s = F32x16::splat;
    let a = v.abs();
    let small = a.simd_lt(s(LOW)).to_bitmask() & a.simd_gt(s(0.0)).to_bitmask();
    let large = a.simd_ge(s(HIGH)).to_bitmask() & a.simd_lt(s(f32::INFINITY)).to_bitmask();
    let carry = small | large;
    let x = F16::store(v).map(|h| h.0);
    if carry == 0 {
        return (x, 0);
    }
    let b = BF16::store(v);
    (core::array::from_fn(|i| if carry >> i & 1 == 1 { b[i].0 } else { x[i] }), carry)
}

/// The 16 values, exactly.
#[inline(always)]
pub fn load(x: &[u16; 16], carry: u16) -> F32x16 {
    let narrow = F16::load(&x.map(F16));
    if carry == 0 {
        return narrow;
    }
    const LANE: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let u = U32x16::splat;
    // Each lane's own bit at 2^30, which is the f32 2.0; a clear one is 0.0.
    let bit = (u(u32::from(carry)) >> U32x16::from_array(LANE)) << u(31) >> u(1);
    F32x16::from_bits(bit)
        .simd_gt(F32x16::splat(0.0))
        .select(BF16::load(&x.map(BF16)), narrow)
}

/// Mixed 16-bit floats in place: the elements, and 64 carry bits per word.
///
/// # Example
///
/// ```
/// use ndarray::hpc::abakus::carry::Mixed16;
///
/// let x = [0.5f32, -3.0, 131072.0, 1.0e-6];
/// let (mut values, mut carry) = ([0; 4], [0; 1]);
/// let y = Mixed16::encode(&x, &mut values, &mut carry);
/// assert!(y.carries()); // 131072 and 1.0e-6
/// let sum = (0..y.blocks()).map(|i| y.block(i).reduce_sum()).sum::<f32>();
/// assert_eq!(sum, 131069.5);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Mixed16<'a> {
    values: &'a [u16],
    carry: &'a [u64],
}

impl<'a> Mixed16<'a> {
    /// A view of stored elements.
    ///
    /// # Panics
    ///
    /// Panics unless there is one carry word per 64 elements, the last one
    /// possibly short.
    pub fn new(values: &'a [u16], carry: &'a [u64]) -> Self {
        assert_eq!(carry.len(), values.len().div_ceil(64), "one carry word per 64 elements");
        Self { values, carry }
    }

    /// Round `x` into `values` and `carry`.
    ///
    /// # Panics
    ///
    /// Panics if the lengths do not fit, see [`Self::new`].
    pub fn encode(x: &[f32], values: &'a mut [u16], carry: &'a mut [u64]) -> Self {
        assert_eq!(x.len(), values.len(), "one element per value");
        assert_eq!(carry.len(), values.len().div_ceil(64), "one carry word per 64 elements");
        carry.fill(0);
        for (i, (x, y)) in x.chunks(16).zip(values.chunks_mut(16)).enumerate() {
            let mut b = [0.0; 16];
            b[..x.len()].copy_from_slice(x);
            let (v, c) = store(F32x16::from_array(b));
            y.copy_from_slice(&v[..y.len()]);
            carry[i / 4] |= u64::from(c) << (i % 4 * 16);
        }
        Self { values, carry }
    }

    /// The number of elements.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Is there no element?
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The number of blocks of 16, the last one possibly short.
    pub fn blocks(&self) -> usize {
        self.values.len().div_ceil(16)
    }

    /// Elements `16 i..16 i + 16`, exactly, with zeros past the end.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not below [`Self::blocks`].
    #[inline(always)]
    pub fn block(&self, i: usize) -> F32x16 {
        let carry = (self.carry[i / 4] >> (i % 4 * 16)) as u16;
        let x = &self.values[16 * i..];
        if let Some(x) = x.first_chunk::<16>() {
            return load(x, carry);
        }
        let mut b = [0; 16];
        b[..x.len()].copy_from_slice(x);
        load(&b, carry)
    }

    /// Does any element need the carry?
    pub fn carries(&self) -> bool {
        self.carry.iter().any(|&w| w != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(x: [f32; 16]) -> ([f32; 16], u16) {
        let (y, carry) = store(F32x16::from_array(x));
        (load(&y, carry).to_array(), carry)
    }

    /// Everything F16 or BF16 holds: exact where the chosen format holds it.
    #[test]
    fn every_16_bit_value() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        for x in all.as_chunks::<16>().0 {
            let h = x.map(|v| F16(v).to_f32());
            let (y, _) = round_trip(h);
            for (h, y) in h.iter().zip(y) {
                // Below 2^-16 BF16 has 8 bits, and so has every F16 down there.
                assert!(h.to_bits() == y.to_bits() || h.is_nan() && y.is_nan(), "{h:e}: {y:e}");
            }
            let b = x.map(|v| BF16(v).to_f32());
            let (y, carry) = round_trip(b);
            for (i, (b, y)) in b.iter().zip(y).enumerate() {
                assert!(b.to_bits() == y.to_bits() || b.is_nan() && y.is_nan(), "{b:e}: {y:e}");
                let a = b.abs();
                let wide = a > 0.0 && a < LOW || (HIGH..f32::INFINITY).contains(&a);
                assert_eq!(carry >> i & 1 == 1, wide, "{b:e}");
            }
        }
    }

    /// Never further away than the nearer of the two formats.
    #[test]
    fn the_better_of_the_two() {
        let mut bits = 0x9e37_79b9u32;
        let mut edges = vec![];
        for e in [LOW, HIGH, 65504.0, 6.103_515_6e-5, 2.0 * LOW, 0.5 * LOW] {
            edges.extend((0..64).map(|i| f32::from_bits(e.to_bits() - 32 + i)));
        }
        let random = (0..1 << 18).map(|_| {
            bits = bits.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits(bits)
        });
        let x: Vec<f32> = edges.into_iter().chain(random).collect();
        for x in x.as_chunks::<16>().0 {
            let (y, _) = round_trip(*x);
            let v = F32x16::from_array(*x);
            let (b, h) = (BF16::load(&BF16::store(v)).to_array(), F16::load(&F16::store(v)).to_array());
            for i in 0..16 {
                let off = |y: f32| (f64::from(y) - f64::from(x[i])).abs();
                if x[i].is_nan() {
                    assert!(y[i].is_nan());
                } else if x[i].is_finite() {
                    assert!(off(y[i]) <= off(b[i]).min(off(h[i])), "{:e}: {:e}, {:e}, {:e}", x[i], y[i], b[i], h[i]);
                } else {
                    assert_eq!(x[i], y[i]);
                }
            }
        }
    }

    /// F16 loses the second element, BF16 a bit of the first.
    #[test]
    fn a_sum_can_beat_both_formats() {
        let two = |e: i32| 2f32.powi(e);
        let mut x = [0.0; 16];
        (x[0], x[1]) = (two(-10) + two(-20), two(-26));
        let v = F32x16::from_array(x);
        let sum = |v: F32x16| v.to_array().iter().map(|&v| f64::from(v)).sum::<f64>() * f64::from(1 << 26);
        let (m, carry) = store(v);
        assert_eq!(sum(v), 65_601.0);
        assert_eq!(sum(load(&m, carry)), 65_601.0);
        assert_eq!(sum(F16::load(&F16::store(v))), 65_600.0);
        assert_eq!(sum(BF16::load(&BF16::store(v))), 65_537.0);
    }

    #[test]
    fn every_length_and_carry_position() {
        for len in 0..200 {
            let mut x: Vec<f32> = (0..len).map(|i| i as f32 + 1.0).collect();
            if len > 0 {
                x[len * 7 / 11] = -1_048_576.0;
            }
            let (mut values, mut carry) = (vec![0; len], vec![u64::MAX; len.div_ceil(64)]);
            let y = Mixed16::encode(&x, &mut values, &mut carry);
            assert_eq!((y.len(), y.is_empty(), y.carries()), (len, len == 0, len > 0));
            let got: Vec<f32> = (0..y.blocks())
                .flat_map(|i| y.block(i).to_array())
                .collect();
            assert_eq!(got[..len], x);
            assert!(got[len..].iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    #[should_panic(expected = "one carry word per 64 elements")]
    fn a_missing_carry_word() {
        Mixed16::new(&[0; 65], &[0]);
    }
}
