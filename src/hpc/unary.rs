//! Element-wise functions in f32 lanes: [`UnaryFn`] over BF16, F16 and f32.
//!
//! A block of 16 elements is read where it lies, contiguous or strided, widened
//! to one `F32x16`, evaluated, and rounded once to the element type. No f32 copy
//! of the operand exists, and nothing is allocated. [`UnaryFn::apply_chain`]
//! keeps the block in its register across several functions, so a chain rounds
//! once instead of once per function.
//!
//! **BF16 and F16 are correctly rounded.** An f32 result has bits to spare, so
//! rounding it can go wrong only where it lies next to a tie between two 16-bit
//! numbers. A block with such a lane is computed again in f64; for BF16 that is
//! about one element in 4,000. The tests run all 65,536 inputs of each type
//! through every function and compare them with the f64 kernels, which are
//! themselves checked against `std`. f32 has no spare bits: there the result is
//! within 6 ULP.
//!
//! Small results keep their bits: `sinh`, `atanh`, `Elu` and the others go
//! through `expm1` and `log1p`, never through a difference of nearly equal
//! numbers. Where an exponent is itself a product, its rounding error is carried
//! along, because `exp` would magnify it.
//!
//! An element's result does not depend on its position or on the layout, and,
//! fused steps being fused on every backend, not on the CPU, except for `Tan`
//! beyond `2^17`, which uses `std`.

use crate::hpc::quantized::{BF16, F16};
use crate::simd::{cast_f32_to_bf16_batch, F32x16, F64x8, U32x16, U64x8};
use crate::{ArrayView, ArrayViewMut, Axis, Dimension, Zip};
use core::f64::consts::{FRAC_2_PI, FRAC_2_SQRT_PI, FRAC_PI_2, FRAC_PI_4, LN_2, SQRT_2};
use core::ops::{Add, Div, Mul, Neg, Sub};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for super::BF16 {}
    impl Sealed for super::F16 {}
}

/// An element type [`UnaryFn`] reads and writes: `f32`, [`BF16`] or [`F16`].
///
/// # Example
///
/// ```
/// use ndarray::simd::LaneElement;
/// use ndarray::hpc::quantized::BF16;
///
/// let v = BF16::load(&[BF16::ONE; 16]);
/// assert_eq!(BF16::store(v + v)[0].to_f32(), 2.0);
/// ```
pub trait LaneElement: Copy + sealed::Sealed {
    /// Zero, to fill a short block.
    const ZERO: Self;
    /// Widen 16 elements into one register, exactly.
    fn load(x: &[Self; 16]) -> F32x16;
    /// Round each lane to this type, ties to even.
    fn store(v: F32x16) -> [Self; 16];
    /// Is some lane so close to a tie of this type that an error of 8 ULP could
    /// round it the wrong way?
    fn near_tie(v: F32x16) -> bool;
    /// The nearest value of this type, ties to even.
    fn nearest(v: f64) -> Self;
    /// Is a product of two of these exact in f32?
    const HALF: bool;
}

impl LaneElement for f32 {
    const ZERO: Self = 0.0;
    const HALF: bool = false;
    #[inline(always)]
    fn nearest(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn load(x: &[Self; 16]) -> F32x16 {
        F32x16::from_array(*x)
    }
    #[inline(always)]
    fn store(v: F32x16) -> [Self; 16] {
        v.to_array()
    }
    #[inline(always)]
    fn near_tie(_: F32x16) -> bool {
        false
    }
}

impl LaneElement for BF16 {
    const ZERO: Self = BF16::ZERO;
    const HALF: bool = true;
    #[inline(always)]
    fn nearest(v: f64) -> Self {
        BF16::from_f32_rounded(round_to_odd(v))
    }
    #[inline(always)]
    fn load(x: &[Self; 16]) -> F32x16 {
        F32x16::from_array(x.map(BF16::to_f32))
    }
    #[inline(always)]
    fn store(v: F32x16) -> [Self; 16] {
        let mut out = [BF16::ZERO; 16];
        cast_f32_to_bf16_batch(&v.to_array(), &mut out);
        out
    }
    #[inline(always)]
    fn near_tie(v: F32x16) -> bool {
        // The 16 bits that rounding drops, against one half.
        let near = |v: &f32| (v.to_bits() & 0xffff).wrapping_sub(0x8000 - 8) <= 16;
        v.to_array().iter().fold(false, |any, v| any | near(v))
    }
}

impl LaneElement for F16 {
    const ZERO: Self = F16::ZERO;
    const HALF: bool = true;
    #[inline(always)]
    fn nearest(v: f64) -> Self {
        F16::from_f32_rounded(round_to_odd(v))
    }
    // In lanes, not through the batch casts: those save and restore the float
    // control register per call, which costs more than a block of most functions.
    #[inline(always)]
    fn load(x: &[Self; 16]) -> F32x16 {
        let u = F32x16::splat;
        let h = U32x16::from_array(x.map(|h| u32::from(h.0)));
        let magnitude = (h << U32x16::splat(17)) >> U32x16::splat(4);
        let sign = ((h >> U32x16::splat(15)) << U32x16::splat(31)) + U32x16::splat(0x3f80_0000);
        // An F16 subnormal counts steps of 2^-24, the last bit of 1/2. As the
        // bits of an f32 it would be a subnormal too, and slow to multiply.
        let small = F32x16::from_bits((magnitude >> U32x16::splat(13)) + U32x16::splat(0x3f00_0000)) - u(0.5);
        // The exponent is 112 too small: added, not multiplied. Infinity and NaN
        // come out at 65536 and above.
        let v = F32x16::from_bits(magnitude + U32x16::splat(112 << 23));
        let v = v.simd_lt(u(6.103_515_6e-5)).select(small, v);
        let v = v.simd_eq(u(65536.0)).select(u(f32::INFINITY), v);
        let nan = v.simd_gt(u(65536.0)).to_bitmask() & v.simd_lt(u(f32::INFINITY)).to_bitmask();
        let v = v * F32x16::from_bits(sign);
        if nan == 0 {
            v
        } else {
            let v = v.to_array();
            F32x16::from_array(core::array::from_fn(|i| if nan >> i & 1 == 1 { f32::NAN } else { v[i] }))
        }
    }
    #[inline(always)]
    fn store(v: F32x16) -> [Self; 16] {
        let (u, f) = (U32x16::splat, F32x16::splat);
        let a = v.abs();
        let b = a.to_bits();
        let odd = (b >> u(13)) << u(31) >> u(31);
        let normal = ((b + odd + u(0xfff)) >> u(13)) - u(112 << 10);
        // Beside 1/2 the last bit of an f32 is 2^-24, an F16 subnormal step, so
        // the addition rounds there.
        let small = (a + f(0.5)).to_bits() - u(0x3f00_0000);
        let as_f = F32x16::from_bits;
        let h = a
            .simd_lt(f(6.103_515_6e-5))
            .select(as_f(small), as_f(normal));
        let h = a.simd_ge(f(65520.0)).select(as_f(u(0x7c00)), h);
        let h = a.simd_eq(a).select(h, as_f(u(0x7e00)));
        let sign = v.to_bits() >> u(31) << u(15);
        (h.to_bits() + sign).to_array().map(|h| F16(h as u16))
    }
    #[inline(always)]
    fn near_tie(v: F32x16) -> bool {
        let (u, f) = (U32x16::splat, F32x16::splat);
        let a = v.abs();
        // The 13 bits that rounding drops, as a number: the mantissa of 2^23 + n.
        let dropped = F32x16::from_bits((a.to_bits() << u(19) >> u(19)) + u(0x4b00_0000));
        let normal = (dropped - f(8_388_608.0 + 4096.0)).abs().simd_le(f(8.0));
        // Below 2^-14 the results are multiples of 2^-24.
        let steps = a * f(16_777_216.0);
        let small = (steps - steps.floor() - f(0.5))
            .abs()
            .simd_le(f(5.0e-4))
            .to_bitmask();
        normal.to_bitmask() | small & steps.simd_lt(f(1024.0)).to_bitmask() != 0
    }
}

/// A function of one number, with its parameters.
///
/// # Example
///
/// ```
/// use ndarray::{arr1, Array1};
/// use ndarray::simd::UnaryFn;
///
/// let x = arr1(&[-1.0f32, 0.0, 2.0]);
/// let mut y = Array1::<f32>::zeros(3);
/// UnaryFn::Elu { alpha: 1.0 }.apply(x.view(), y.view_mut());
/// assert_eq!(y, arr1(&[-0.632_120_55, 0.0, 2.0]));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnaryFn {
    /// Inverse cosine; NaN outside `[-1, 1]`.
    Acos,
    /// Inverse hyperbolic cosine; NaN below 1.
    Acosh,
    /// Inverse sine; NaN outside `[-1, 1]`.
    Asin,
    /// Inverse hyperbolic sine.
    Asinh,
    /// Inverse tangent.
    Atan,
    /// Inverse hyperbolic tangent; NaN outside `[-1, 1]`.
    Atanh,
    /// Hyperbolic cosine.
    Cosh,
    /// Hyperbolic sine.
    Sinh,
    /// Tangent.
    Tan,
    /// Natural logarithm; NaN below 0, `-inf` at 0.
    Log,
    /// `1 / x`.
    Reciprocal,
    /// The nearest integer, ties to even.
    RoundTiesEven,
    /// -1, 0 or 1; NaN stays NaN.
    Sign,
    /// `ln(1 + e^x)`.
    Softplus,
    /// `x / (1 + |x|)`.
    Softsign,
    /// `x * tanh(ln(1 + e^x))`.
    Mish,
    /// `x * max(0, min(1, x / 6 + 1 / 2))`.
    HardSwish,
    /// `x * Φ(x)`, with the normal distribution function `Φ`.
    Gelu,
    /// `x * (1 + tanh(sqrt(2 / π) * (x + 0.044715 * x^3))) / 2`.
    GeluTanh,
    /// `x` from 0 up, `alpha * (e^(x / alpha) - 1)` below.
    Celu {
        /// The slope or scale named above.
        alpha: f32,
    },
    /// `x` from 0 up, `alpha * (e^x - 1)` below.
    Elu {
        /// The slope or scale named above.
        alpha: f32,
    },
    /// `x` from 0 up, `alpha * x` below.
    LeakyRelu {
        /// The slope or scale named above.
        alpha: f32,
    },
    /// `gamma` times [`Elu`](Self::Elu).
    Selu {
        /// The scale inside `Elu`.
        alpha: f32,
        /// The outer scale.
        gamma: f32,
    },
    /// `x + bias` below `-lambd`, `x - bias` above `lambd`, 0 elsewhere (NaN too).
    Shrink {
        /// Half the width of the zero band.
        lambd: f32,
        /// What the outside moves towards 0.
        bias: f32,
    },
    /// `x / (1 + e^(-alpha * x))`.
    Swish {
        /// The slope or scale named above.
        alpha: f32,
    },
    /// `min(max(x, min), max)`; NaN stays NaN.
    Clip {
        /// The lower bound.
        min: f32,
        /// The upper bound, which wins where they cross.
        max: f32,
    },
    /// `x` above `alpha`, 0 elsewhere (NaN too).
    ThresholdedRelu {
        /// The threshold.
        alpha: f32,
    },
}

impl UnaryFn {
    /// `out[i] = f(x[i])`.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::{arr2, Array2};
    /// use ndarray::simd::UnaryFn;
    ///
    /// // A transposed operand is read in place.
    /// let x = arr2(&[[0.0f32, 1.0], [-1.0, 0.5]]);
    /// let mut y = Array2::<f32>::zeros((2, 2));
    /// UnaryFn::Atan.apply(x.t(), y.view_mut());
    /// assert_eq!(y, arr2(&[[0.0, -0.785_398_2], [0.785_398_2, 0.463_647_6]]));
    /// ```
    pub fn apply<T: LaneElement, D: Dimension>(&self, x: ArrayView<'_, T, D>, out: ArrayViewMut<'_, T, D>) {
        // One loop per function: the choice is made once, outside it.
        macro_rules! each {
            ($($name:ident { $($p:ident),* })*) => {
                match *self { $(Self::$name { $($p),* } => run(&[*self], x, out, |v| Self::$name { $($p),* }.kernel(v)),)* }
            };
        }
        each! {
            Acos {} Acosh {} Asin {} Asinh {} Atan {} Atanh {} Cosh {} Sinh {} Tan {} Log {} Reciprocal {}
            RoundTiesEven {} Sign {} Softplus {} Softsign {} Mish {} HardSwish {} Gelu {} GeluTanh {}
            Celu { alpha } Elu { alpha } LeakyRelu { alpha } Selu { alpha, gamma } Shrink { lambd, bias }
            Swish { alpha } Clip { min, max } ThresholdedRelu { alpha }
        }
    }

    /// `out[i] = f_n(.. f_1(x[i]))`, rounding to `T` once at the end.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::arr1;
    /// use ndarray::hpc::quantized::BF16;
    /// use ndarray::simd::UnaryFn;
    ///
    /// let x = arr1(&[3.0f32]).mapv(BF16::from_f32_rounded);
    /// let mut y = x.clone();
    /// // 1 / (1 / 3): rounding 1/3 to BF16 in between would give 2.984375.
    /// UnaryFn::apply_chain(&[UnaryFn::Reciprocal, UnaryFn::Reciprocal], x.view(), y.view_mut());
    /// assert_eq!(y[0].to_f32(), 3.0);
    /// ```
    pub fn apply_chain<T: LaneElement, D: Dimension>(
        chain: &[Self], x: ArrayView<'_, T, D>, out: ArrayViewMut<'_, T, D>,
    ) {
        run(chain, x, out, |v| mapped(chain, v));
    }

    #[inline(always)]
    pub(crate) fn through<V: Lane>(chain: &[Self], v: V) -> V {
        if chain.is_empty() {
            v
        } else {
            mapped(chain, v)
        }
    }

    /// One register through the function, for a caller that folds further.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::simd::{F32x16, UnaryFn};
    ///
    /// let v = UnaryFn::Reciprocal.eval(F32x16::splat(4.0));
    /// assert_eq!(v.reduce_sum(), 4.0);
    /// ```
    #[inline]
    pub fn eval(&self, v: F32x16) -> F32x16 {
        mapped(&[*self], v)
    }

    #[inline(always)]
    fn kernel<V: Lane>(self, x: V) -> V {
        let c = |v: f32| V::c(f64::from(v));
        let (zero, one, half) = (V::c(0.0), V::c(1.0), V::c(0.5));
        match self {
            Self::Acos => V::c(2.0) * atan(((one - x) / (one + x)).sqrt()),
            Self::Acosh => {
                let t = x - one;
                let r = log1p(t + (t * (t + V::c(2.0))).sqrt());
                let (hi, lo) = V::split(LN_2);
                let r = x.gt(V::c(1.0e5), ln(x) + lo + hi, r);
                x.lt(one, V::c(f64::NAN), r)
            }
            Self::Asin => atan(x / ((one - x) * (one + x)).sqrt()),
            Self::Asinh => {
                let a = x.abs();
                let r = log1p(a + a * (a / (one + a.mul_add(a, one).sqrt())));
                // Beyond, a^2 may overflow and 1 is lost beside it anyway.
                let (hi, lo) = V::split(LN_2);
                odd(x, a.gt(V::c(1.0e5), ln(a) + lo + hi, r))
            }
            Self::Atan => atan(x),
            Self::Atanh => {
                let a = x.abs();
                odd(x, half * log1p((a + a) / (one - a)))
            }
            Self::Cosh => {
                let h = exp_half(x.abs());
                h + V::c(0.25) / h
            }
            Self::Sinh => {
                let a = x.abs();
                let (e, h) = (expm1(a), exp_half(a));
                odd(x, a.gt(one, h - V::c(0.25) / h, half * (e + e / (e + one))))
            }
            Self::Tan => tan(x),
            Self::Log => ln(x),
            Self::Reciprocal => one / x,
            Self::RoundTiesEven => {
                // Adding this leaves no fraction bits, so the addition itself
                // rounds, ties to even.
                let (shift, a) = (V::c(V::NO_FRACTION), x.abs());
                odd(x, a.lt(shift, (a + shift) - shift, a))
            }
            Self::Sign => x.or_nan(x.gt(zero, one, x.lt(zero, -one, zero))),
            Self::Softplus => {
                let r = log1p(exp(-x.abs(), zero));
                x.gt(zero, x + r, r)
            }
            Self::Softsign => x / (one + x.abs()),
            Self::Mish => {
                // tanh(ln(1 + e)) = (e^2 + 2e) / (e^2 + 2e + 2); 1 long before 40.
                let e = exp(x.gt(V::c(40.0), V::c(40.0), x), zero);
                let n = e * (e + V::c(2.0));
                let r = x * (n / (n + V::c(2.0)));
                // Far down it is x e^x, whose factor may leave the range alone.
                x.lt(V::c(-40.0), exp_times(x, zero, x), r)
            }
            Self::HardSwish => {
                let g = (x + V::c(3.0)) / V::c(6.0);
                let g = g.gt(one, one, g);
                x * g.lt(zero, zero, g)
            }
            Self::Gelu => {
                // x Φ(x), with 1 - Φ(a) = t/2 e^(P(t) - a^2/2).
                let a = x.abs();
                let a = a.gt(V::c(40.0), V::c(40.0), a);
                let t = V::c(2.0) / (V::c(2.0) + a / V::c(SQRT_2));
                let (sq, low) = two_prod(a, a);
                let p = erfc_poly(t + t - one) - half * low;
                let q = exp_times(-half * sq, p, half * t * x.gt(V::c(40.0), V::c(40.0), x));
                x.lt(zero, q, x - q)
            }
            Self::GeluTanh => {
                // (1 + tanh(v)) / 2 = 1 / (1 + e^(-2v)), 2v = c1 x + c3 x^3.
                let a = x.gt(V::c(30.0), V::c(30.0), x.lt(V::c(-30.0), V::c(-30.0), x));
                let ((c1, c1l), (c3, c3l)) = (V::split(-GELU_C1), V::split(-GELU_C1 * 0.044715));
                let (s, sl) = two_prod(a, a);
                let (q, ql) = two_prod(c3, s);
                let (p3, p3l) = two_prod(q, a);
                let (p1, p1l) = two_prod(c1, a);
                let sum = p1 + p3;
                let z = sum - p1;
                let low = (p1 - (sum - z)) + (p3 - z);
                let low = low + p1l + p3l + (ql + c3.mul_add(sl, c3l * s)).mul_add(a, c1l * a);
                over_one_plus_exp(x, sum, low)
            }
            Self::Celu { alpha } => {
                let k = c(alpha);
                let q = x / k;
                let low = q.lt(V::c(-50.0), zero, (-q).mul_add(k, x) / k);
                x.lt(zero, k * expm1_sum(q, low), x)
            }
            Self::Elu { alpha } => x.lt(zero, c(alpha) * expm1(x), x),
            Self::LeakyRelu { alpha } => x.lt(zero, c(alpha) * x, x),
            Self::Selu { alpha, gamma } => {
                let (k, _) = V::split(f64::from(alpha) * f64::from(gamma));
                x.lt(zero, k * expm1(x), c(gamma) * x)
            }
            Self::Shrink { lambd, bias } => {
                let r = x.gt(c(lambd), x - c(bias), zero);
                x.lt(-c(lambd), x + c(bias), r)
            }
            Self::Swish { alpha } => {
                let (p, low) = two_prod(-c(alpha), x);
                over_one_plus_exp(x, p, low)
            }
            Self::Clip { min, max } => {
                let r = x.lt(c(min), c(min), x);
                r.gt(c(max), c(max), r)
            }
            Self::ThresholdedRelu { alpha } => x.gt(c(alpha), x, zero),
        }
    }
}

/// `sqrt(8 / π)`.
const GELU_C1: f64 = SQRT_2 * FRAC_2_SQRT_PI;

/// Every element through `f`: over the slice where both arrays run through memory
/// alike, else along the last axis, a buffer at a time.
#[inline(always)]
fn run<T: LaneElement, D: Dimension>(
    chain: &[UnaryFn], x: ArrayView<'_, T, D>, mut out: ArrayViewMut<'_, T, D>, f: impl Fn(F32x16) -> F32x16,
) {
    const N: usize = 128;
    assert_eq!(x.shape(), out.shape(), "x and out have different shapes");
    if x.strides() == out.strides() {
        if let (Some(xs), Some(ys)) = (x.as_slice_memory_order(), out.as_slice_memory_order_mut()) {
            return blocks(chain, xs, ys, &f);
        }
    }
    let last = Axis(x.ndim() - 1);
    Zip::from(x.lanes(last))
        .and(out.lanes_mut(last))
        .for_each(|x, mut y| {
            for i in (0..x.len()).step_by(N) {
                let n = (x.len() - i).min(N);
                let (mut from, mut to) = ([T::ZERO; N], [T::ZERO; N]);
                for (b, j) in from[..n].iter_mut().zip(i..) {
                    *b = x[j];
                }
                blocks(chain, &from[..n], &mut to[..n], &f);
                for (r, j) in to[..n].iter().zip(i..) {
                    y[j] = *r;
                }
            }
        });
}

/// 16 elements at a time through `f`. Not inlined, and one block body for the
/// full blocks and the tail: `f` is large, and each copy is compiled per function
/// and element type.
#[inline(never)]
fn blocks<T: LaneElement>(chain: &[UnaryFn], xs: &[T], ys: &mut [T], f: &impl Fn(F32x16) -> F32x16) {
    let (xc, xr) = xs.as_chunks::<16>();
    let (yc, yr) = ys.as_chunks_mut::<16>();
    let mut tail = [T::ZERO; 16];
    tail[..xr.len()].copy_from_slice(xr);
    for i in 0..xs.len().div_ceil(16) {
        let x = T::load(xc.get(i).unwrap_or(&tail));
        let y = f(x);
        let y = T::store(if T::near_tie(y) { again(chain, x) } else { y });
        match yc.get_mut(i) {
            Some(to) => *to = y,
            None => yr.copy_from_slice(&y[..yr.len()]),
        }
    }
}

/// One register through a chain. The only copy of all kernels per register type.
#[inline(never)]
fn mapped<V: Lane>(chain: &[UnaryFn], v: V) -> V {
    chain.iter().fold(v, |v, f| f.kernel(v))
}

/// The block in f64, rounded to odd: no lane is a tie of a 16-bit type unless the
/// f64 result is one, so the second rounding is right.
#[cold]
#[inline(never)]
fn again(chain: &[UnaryFn], x: F32x16) -> F32x16 {
    let x = x.to_array();
    let half = |at: usize| {
        let v = F64x8::from_array(core::array::from_fn(|i| f64::from(x[at + i])));
        mapped(chain, v).to_array()
    };
    let (lo, hi) = (half(0), half(8));
    F32x16::from_array(core::array::from_fn(|i| round_to_odd(if i < 8 { lo[i] } else { hi[i - 8] })))
}

/// `v` if it is an f32, else the neighbour whose last bit is 1.
pub(crate) fn round_to_odd(v: f64) -> f32 {
    let f = v as f32;
    if f64::from(f) == v || f.is_nan() {
        return f;
    }
    let cut = if f64::from(f).abs() > v.abs() {
        f32::from_bits(f.to_bits() - 1)
    } else {
        f
    };
    f32::from_bits(cut.to_bits() | 1)
}

/// The register type a kernel runs on: `F32x16`, and `F64x8` where a rounding is
/// close.
pub(crate) trait Lane:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    /// Has 53 significant bits, not 24: series need all their terms.
    const WIDE: bool;
    /// The smallest number from which on every value is an integer.
    const NO_FRACTION: f64;
    /// `e^x` is 0 in the result type below this.
    const EXP_MIN: f64;
    /// And infinite above this.
    const EXP_MAX: f64;
    /// ln 2 in two parts; a multiple of the first has no rounding error.
    const LN2: [f64; 2];
    /// π/2 in three parts.
    const PIO2: [f64; 3];
    /// Where the reduction by them ends.
    const TAN_MAX: f64;

    fn c(v: f64) -> Self;
    /// A constant and what its rounding to a lane lost.
    fn split(v: f64) -> (Self, Self);
    fn mul_add(self, b: Self, c: Self) -> Self;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn floor(self) -> Self;
    /// `if self < b { yes } else { no }`, per lane.
    fn lt(self, b: Self, yes: Self, no: Self) -> Self;
    /// `if self == b { yes } else { no }`, per lane.
    fn eq(self, b: Self, yes: Self, no: Self) -> Self;
    /// `2^k` for an integral `k` inside the exponent range.
    fn pow2(k: Self) -> Self;
    /// Exponent and mantissa in `[1, 2)` of a positive normal number.
    fn frexp(self) -> (Self, Self);
    /// `std`'s tangent.
    fn std_tan(self) -> Self;
    /// Is some lane larger than `b`?
    fn any_gt(self, b: Self) -> bool;

    #[inline(always)]
    fn gt(self, b: Self, yes: Self, no: Self) -> Self {
        b.lt(self, yes, no)
    }
    /// `r`, but NaN where `self` is NaN.
    #[inline(always)]
    fn or_nan(self, r: Self) -> Self {
        self.eq(self, r, self)
    }
}

impl Lane for F32x16 {
    const WIDE: bool = false;
    const NO_FRACTION: f64 = 8_388_608.0;
    const EXP_MIN: f64 = -110.0;
    const EXP_MAX: f64 = 100.0;
    const LN2: [f64; 2] = [0.693_359_375, LN_2 - 0.693_359_375];
    const PIO2: [f64; 3] = [1.570_796_370_506_286_6, -4.371_138_828_673_793e-8, -1.715_124_510_005_881_9e-15];
    const TAN_MAX: f64 = 131_072.0;

    #[inline(always)]
    fn c(v: f64) -> Self {
        Self::splat(v as f32)
    }
    #[inline(always)]
    fn split(v: f64) -> (Self, Self) {
        (Self::splat(v as f32), Self::splat((v - f64::from(v as f32)) as f32))
    }
    #[inline(always)]
    fn mul_add(self, b: Self, c: Self) -> Self {
        F32x16::mul_add(self, b, c)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        F32x16::abs(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        F32x16::sqrt(self)
    }
    #[inline(always)]
    fn floor(self) -> Self {
        F32x16::floor(self)
    }
    #[inline(always)]
    fn lt(self, b: Self, yes: Self, no: Self) -> Self {
        self.simd_lt(b).select(yes, no)
    }
    #[inline(always)]
    fn eq(self, b: Self, yes: Self, no: Self) -> Self {
        self.simd_eq(b).select(yes, no)
    }
    #[inline(always)]
    fn pow2(k: Self) -> Self {
        // `2^23 + 127 + k` holds the biased exponent in its low mantissa bits;
        // the shift moves them into the exponent field, everything else out.
        Self::from_bits((k + Self::splat(8_388_608.0 + 127.0)).to_bits() << U32x16::splat(23))
    }
    #[inline(always)]
    fn frexp(self) -> (Self, Self) {
        let bits = self.to_bits();
        let e = bits >> U32x16::splat(23);
        let m = Self::from_bits(bits - (e << U32x16::splat(23)) + U32x16::splat(0x3f80_0000));
        (Self::from_bits(e + U32x16::splat(0x4b00_0000)) - Self::splat(8_388_608.0 + 127.0), m)
    }
    #[inline(always)]
    fn std_tan(self) -> Self {
        Self::from_array(self.to_array().map(|v| f64::from(v).tan() as f32))
    }
    #[inline(always)]
    fn any_gt(self, b: Self) -> bool {
        self.simd_gt(b).to_bitmask() != 0
    }
}

impl Lane for F64x8 {
    const WIDE: bool = true;
    const NO_FRACTION: f64 = 4_503_599_627_370_496.0;
    const EXP_MIN: f64 = -700.0;
    const EXP_MAX: f64 = 700.0;
    const LN2: [f64; 2] = [LN_2, 2.319_046_813_846_299_6e-17];
    const PIO2: [f64; 3] = [FRAC_PI_2, 6.123_233_995_736_766e-17, 0.0];
    const TAN_MAX: f64 = 1_048_576.0;

    #[inline(always)]
    fn c(v: f64) -> Self {
        Self::splat(v)
    }
    #[inline(always)]
    fn split(v: f64) -> (Self, Self) {
        (Self::splat(v), Self::splat(0.0))
    }
    #[inline(always)]
    fn mul_add(self, b: Self, c: Self) -> Self {
        F64x8::mul_add(self, b, c)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        F64x8::abs(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        F64x8::sqrt(self)
    }
    #[inline(always)]
    fn floor(self) -> Self {
        F64x8::floor(self)
    }
    #[inline(always)]
    fn lt(self, b: Self, yes: Self, no: Self) -> Self {
        self.simd_lt(b).select(yes, no)
    }
    #[inline(always)]
    fn eq(self, b: Self, yes: Self, no: Self) -> Self {
        self.simd_eq(b).select(yes, no)
    }
    #[inline(always)]
    fn pow2(k: Self) -> Self {
        let biased = k + Self::splat(4_503_599_627_370_496.0 + 1023.0);
        Self::from_bits(biased.to_bits() << U64x8::splat(52))
    }
    #[inline(always)]
    fn frexp(self) -> (Self, Self) {
        let bits = self.to_bits();
        let e = bits >> U64x8::splat(52);
        let m = Self::from_bits(bits - (e << U64x8::splat(52)) + U64x8::splat(0x3ff0_0000_0000_0000));
        let e = Self::from_bits(e + U64x8::splat(0x4330_0000_0000_0000));
        (e - Self::splat(4_503_599_627_370_496.0 + 1023.0), m)
    }
    #[inline(always)]
    fn std_tan(self) -> Self {
        Self::from_array(self.to_array().map(f64::tan))
    }
    #[inline(always)]
    fn any_gt(self, b: Self) -> bool {
        self.simd_gt(b).to_bitmask() != 0
    }
}

/// `r` with the sign of `x`; `x` itself where it is 0 or NaN.
#[inline(always)]
fn odd<V: Lane>(x: V, r: V) -> V {
    let zero = V::c(0.0);
    x.eq(zero, x, x.or_nan(x.lt(zero, -r, r)))
}

/// The product and its rounding error; no error where the product is infinite.
#[inline(always)]
fn two_prod<V: Lane>(a: V, b: V) -> (V, V) {
    let p = a * b;
    (p, finite(a.mul_add(b, -p)))
}

/// 0 in place of NaN.
#[inline(always)]
fn finite<V: Lane>(v: V) -> V {
    v.eq(v, v, V::c(0.0))
}

/// Horner's rule, highest coefficient first. The first `spare` coefficients do
/// not reach a 24-bit result.
#[inline(always)]
fn poly<V: Lane>(x: V, c: &[f64], spare: usize) -> V {
    let c = if V::WIDE { c } else { &c[spare..] };
    let mut r = V::c(c[0]);
    for &k in &c[1..] {
        r = r.mul_add(x, V::c(k));
    }
    r
}

/// `(k, e^r - 1)` with `x + low = k ln 2 + r`; `low` is small beside 1.
#[inline(always)]
fn exp_parts<V: Lane>(x: V, low: V) -> (V, V) {
    // floor(t + 1/2): `round` breaks ties differently across the backends.
    let k = ((x + low) * V::c(1.0 / LN_2) + V::c(0.5)).floor();
    let r = (-k).mul_add(V::c(V::LN2[0]), x);
    let r = (-k).mul_add(V::c(V::LN2[1]), r) + low;
    const TAYLOR: [f64; 12] = [
        1.0 / 6_227_020_800.0,
        1.0 / 479_001_600.0,
        1.0 / 39_916_800.0,
        1.0 / 3_628_800.0,
        1.0 / 362_880.0,
        1.0 / 40_320.0,
        1.0 / 5_040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
    ];
    let p = poly(r, &TAYLOR, 6);
    (k, (p * r).mul_add(r, r))
}

/// `2^k (1 + p)`, in two steps because `2^k` alone may leave the exponent range.
#[inline(always)]
fn scale<V: Lane>(k: V, p: V) -> V {
    scale_by(k, p, V::c(1.0))
}

/// `2^k (1 + p) m`.
#[inline(always)]
fn scale_by<V: Lane>(k: V, p: V, m: V) -> V {
    let k1 = (k * V::c(0.5)).floor();
    p.mul_add(m, m) * V::pow2(k1) * V::pow2(k - k1)
}

#[inline(always)]
fn clamp_exp<V: Lane>(x: V) -> V {
    let (lo, hi) = (V::c(V::EXP_MIN), V::c(V::EXP_MAX));
    x.lt(lo, lo, x.gt(hi, hi, x))
}

/// `e^(x + low)`, for a `low` that is small beside 1.
#[inline(always)]
pub(crate) fn exp<V: Lane>(x: V, low: V) -> V {
    let (k, p) = exp_parts(clamp_exp(x), low);
    x.lt(V::c(V::EXP_MIN), V::c(0.0), scale(k, p))
}

/// `m / (1 + e^(x + low))`, also where `e^x` overflows and the result does not.
#[inline(always)]
fn over_one_plus_exp<V: Lane>(m: V, x: V, low: V) -> V {
    let zero = V::c(0.0);
    let up = x.gt(zero, V::c(1.0), zero);
    let (v, low) = (x.gt(zero, -x, x), x.gt(zero, -low, low));
    up.eq(zero, m, exp_times(v, low, m)) / (V::c(1.0) + exp(v, low))
}

/// `m e^(x + low)`, scaling last: `e^x` alone may be subnormal.
#[inline(always)]
fn exp_times<V: Lane>(x: V, low: V, m: V) -> V {
    let (k, p) = exp_parts(clamp_exp(x), low);
    x.lt(V::c(V::EXP_MIN), m * V::c(0.0), scale_by(k, p, m))
}

/// `e^x / 2`, which stays finite a little longer than `e^x`.
#[inline(always)]
fn exp_half<V: Lane>(x: V) -> V {
    let (k, p) = exp_parts(clamp_exp(x), V::c(0.0));
    scale(k - V::c(1.0), p)
}

/// `e^x - 1` for `x <= 1`, with the bits of a small `x` kept.
#[inline(always)]
fn expm1<V: Lane>(x: V) -> V {
    expm1_sum(x, V::c(0.0))
}

#[inline(always)]
fn expm1_sum<V: Lane>(x: V, low: V) -> V {
    // Below -50 the result is -1 to every bit; above 1 nobody asks.
    let x = x.lt(V::c(-50.0), V::c(-50.0), x.gt(V::c(1.0), V::c(1.0), x));
    let (k, p) = exp_parts(x, low);
    let s = V::pow2(k);
    p.mul_add(s, s - V::c(1.0))
}

/// Natural logarithm; NaN below 0.
#[inline(always)]
fn ln<V: Lane>(x: V) -> V {
    let (zero, one) = (V::c(0.0), V::c(1.0));
    // An f32 subnormal has no exponent field to read.
    let tiny = V::c(f64::from(f32::MIN_POSITIVE));
    let y = x.lt(tiny, x * V::c(16_777_216.0), x);
    let (e, m) = y.frexp();
    let e = x.lt(tiny, e - V::c(24.0), e);
    let root = V::c(SQRT_2);
    let (e, m) = (m.gt(root, e + one, e), m.gt(root, m * V::c(0.5), m));
    // ln m = 2 atanh(s) with |s| < 0.1716.
    let s = (m - one) / (m + one);
    let z = s * s;
    const ATANH: [f64; 10] = [
        2.0 / 21.0,
        2.0 / 19.0,
        2.0 / 17.0,
        2.0 / 15.0,
        2.0 / 13.0,
        2.0 / 11.0,
        2.0 / 9.0,
        2.0 / 7.0,
        2.0 / 5.0,
        2.0 / 3.0,
    ];
    let r = (poly(z, &ATANH, 5) * z).mul_add(s, s + s);
    let r = e.mul_add(V::c(V::LN2[0]), e.mul_add(V::c(V::LN2[1]), r));
    let r = x.lt(zero, V::c(f64::NAN), r);
    let r = x.eq(zero, V::c(f64::NEG_INFINITY), r);
    x.eq(V::c(f64::INFINITY), x, x.or_nan(r))
}

/// `ln(1 + x)`, with the bits of a small `x` kept.
#[inline(always)]
fn log1p<V: Lane>(x: V) -> V {
    let y = V::c(1.0) + x;
    // What the addition rounded away; whichever term is larger holds the rest.
    let lost = x.gt(V::c(1.0), V::c(1.0) - (y - x), x - (y - V::c(1.0)));
    // At -1 and at infinity the correction is not a number.
    ln(y) + finite(lost / y)
}

/// Inverse tangent, by the Cephes rational function on `|x| <= 0.66`.
#[inline(always)]
fn atan<V: Lane>(x: V) -> V {
    let (zero, one) = (V::c(0.0), V::c(1.0));
    let a = x.abs();
    let (big, mid) = (V::c(2.414_213_562_373_095), V::c(0.66));
    let v = a.gt(big, -one / a, a.gt(mid, (a - one) / (a + one), a));
    let ((h2, l2), (h4, l4)) = (V::split(FRAC_PI_2), V::split(FRAC_PI_4));
    let base = a.gt(big, h2, a.gt(mid, h4, zero));
    let low = a.gt(big, l2, a.gt(mid, l4, zero));
    let z = v * v;
    const P: [f64; 5] = [
        -8.750_608_600_031_904e-1, -1.615_753_718_733_365e1, -7.500_855_792_314_705e1, -1.228_866_684_490_136_1e2,
        -6.485_021_904_942_025e1,
    ];
    const Q: [f64; 6] = [
        1.0, 2.485_846_490_142_306_3e1, 1.650_270_098_316_988_5e2, 4.328_810_604_912_903e2, 4.853_903_996_359_137e2,
        1.945_506_571_482_614e2,
    ];
    odd(x, base + ((v * z).mul_add(poly(z, &P, 0) / poly(z, &Q, 0), v) + low))
}

/// Tangent. Where the reduction by a three-part π/2 runs out of bits, `std`.
#[inline(always)]
fn tan<V: Lane>(x: V) -> V {
    let half = V::c(0.5);
    let k = (x * V::c(FRAC_2_PI) + half).floor();
    let r = (-k).mul_add(V::c(V::PIO2[0]), x);
    let r = (-k).mul_add(V::c(V::PIO2[1]), r);
    let r = (-k).mul_add(V::c(V::PIO2[2]), r);
    let z = r * r;
    const SIN: [f64; 7] = [
        -1.0 / 1_307_674_368_000.0,
        1.0 / 6_227_020_800.0,
        -1.0 / 39_916_800.0,
        1.0 / 362_880.0,
        -1.0 / 5_040.0,
        1.0 / 120.0,
        -1.0 / 6.0,
    ];
    const COS: [f64; 9] = [
        1.0 / 20_922_789_888_000.0,
        -1.0 / 87_178_291_200.0,
        1.0 / 479_001_600.0,
        -1.0 / 3_628_800.0,
        1.0 / 40_320.0,
        -1.0 / 720.0,
        1.0 / 24.0,
        -0.5,
        1.0,
    ];
    let s = (poly(z, &SIN, 2) * z).mul_add(r, r);
    let c = poly(z, &COS, 2);
    let even = (k * half).floor();
    let r = (even + even).eq(k, s / c, -c / s);
    let r = x.eq(V::c(0.0), x, r);
    let max = V::c(V::TAN_MAX);
    if x.abs().any_gt(max) {
        x.abs().gt(max, x.std_tan(), r)
    } else {
        r
    }
}

/// `ln(erfc(a) / t) + a^2` with `t = 2 / (2 + a)`, in powers of `u = 2t - 1`: a
/// polynomial fitted to the exact function.
#[inline(always)]
fn erfc_poly<V: Lane>(u: V) -> V {
    if V::WIDE {
        poly(u, &ERFC_WIDE, 0)
    } else {
        poly(u, &ERFC, 0)
    }
}

/// Good to 1.3e-8 for `a <= 11`, highest power first.
const ERFC: [f64; 11] = [
    -1.413_082_170_113_147_7e-4, 5.146_714_957_808_52e-4, -3.582_813_294_887_482e-5, -2.297_372_507_959_237_4e-3,
    1.705_194_666_259_773e-3, 8.821_535_844_931_595e-3, -9.862_664_100_111_487e-3, -4.689_606_660_424_032_5e-2,
    4.734_265_619_234_759e-2, 6.726_432_594_536_436e-1, -6.717_940_771_887_589e-1,
];

/// Good to 5e-15 for `a <= 27`: the reference.
const ERFC_WIDE: [f64; 22] = [
    -1.028_654_955_866_042_2e-7, 1.370_711_439_505_366_3e-7, 8.075_811_762_425_693e-7, -1.621_703_541_816_715_2e-6,
    -2.298_134_107_518_815e-6, 8.804_993_212_794_17e-6, -4.308_606_486_256_798_4e-7, -3.029_070_189_081_917_8e-5,
    3.206_161_038_347_68e-5, 7.142_641_513_141_114e-5, -1.744_168_940_856_410_5e-4, -9.373_802_741_449_448e-5,
    6.737_049_739_275_095e-4, -1.462_468_871_982_650_2e-4, -2.345_816_165_407_935e-3, 1.758_933_601_048_397e-3,
    8.824_938_842_175_513e-3, -9.872_689_370_042_6e-3, -4.689_561_024_143_561e-2, 4.734_330_684_199_16e-2,
    6.726_432_239_777_662e-1, -6.717_940_840_566_925e-1,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{arr0, arr1, s, Array1, Array2};
    use core::f64::consts::PI;

    fn wide(f: UnaryFn, x: &[f32]) -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len() + 8);
        for b in x.chunks(8) {
            let v = F64x8::from_array(core::array::from_fn(|i| b.get(i).map_or(0.0, |&v| f64::from(v))));
            out.extend_from_slice(&f.kernel(v).to_array()[..b.len()]);
        }
        out
    }

    /// Every function, with the f64 formula it has to agree with.
    fn all() -> Vec<(UnaryFn, fn(f64) -> f64)> {
        use UnaryFn::*;
        fn softplus(x: f64) -> f64 {
            x.max(0.0) + (-x.abs()).exp().ln_1p()
        }
        vec![
            (Acos, f64::acos),
            (Acosh, |x| {
                if x < 1.0 {
                    f64::NAN
                } else {
                    ((x - 1.0) + ((x - 1.0) * (x + 1.0)).sqrt()).ln_1p()
                }
            }),
            (Asin, f64::asin),
            (Asinh, |x| match x {
                _ if x.is_infinite() => x,
                _ => (x.abs() + x * x / (1.0 + (x * x + 1.0).sqrt()))
                    .ln_1p()
                    .copysign(x),
            }),
            (Atan, f64::atan),
            (Atanh, |x| (0.5 * (2.0 * x.abs() / (1.0 - x.abs())).ln_1p()).copysign(x)),
            (Cosh, f64::cosh),
            (Sinh, f64::sinh),
            (Tan, f64::tan),
            (Log, f64::ln),
            (Reciprocal, |x| 1.0 / x),
            (RoundTiesEven, f64::round_ties_even),
            (Sign, |x| {
                if x.is_nan() {
                    x
                } else {
                    f64::from(i8::from(x > 0.0) - i8::from(x < 0.0))
                }
            }),
            (Softplus, softplus),
            (Softsign, |x| x / (1.0 + x.abs())),
            (Mish, |x| x * softplus(x).tanh()),
            (HardSwish, |x| x * (x / 6.0 + 0.5).clamp(0.0, 1.0)),
            (Gelu, |x| match x {
                _ if x > 30.0 || x == 0.0 => x,
                _ if x == f64::NEG_INFINITY => f64::NAN,
                _ if x < -30.0 => -0.0,
                _ => x * phi(x),
            }),
            (GeluTanh, |x| x / (1.0 + (-2.0 * (2.0 / PI).sqrt() * (x + 0.044715 * x * x * x)).exp())),
            (Celu { alpha: 2.5 }, |x| if x < 0.0 { 2.5 * (x / 2.5).exp_m1() } else { x }),
            (Elu { alpha: 0.7 }, |x| if x < 0.0 { f64::from(0.7f32) * x.exp_m1() } else { x }),
            (LeakyRelu { alpha: 0.01 }, |x| if x < 0.0 { f64::from(0.01f32) * x } else { x }),
            (
                Selu {
                    alpha: 1.673_263_2,
                    gamma: 1.050_701,
                },
                |x| {
                    let g = f64::from(1.050_701f32);
                    if x < 0.0 {
                        g * f64::from(1.673_263_2f32) * x.exp_m1()
                    } else {
                        g * x
                    }
                },
            ),
            (Shrink { lambd: 0.5, bias: 0.25 }, |x| match x {
                _ if x < -0.5 => x + 0.25,
                _ if x > 0.5 => x - 0.25,
                _ => 0.0,
            }),
            (Swish { alpha: 1.1 }, |x| x / (1.0 + (-f64::from(1.1f32) * x).exp())),
            (Clip { min: -1.25, max: 2.0 }, |x| if x.is_nan() { x } else { x.clamp(-1.25, 2.0) }),
            (ThresholdedRelu { alpha: 1.0 }, |x| if x > 1.0 { x } else { 0.0 }),
        ]
    }

    /// Φ from its series and, below -3, its continued fraction.
    fn phi(x: f64) -> f64 {
        let density = (-0.5 * x * x).exp() / (2.0 * PI).sqrt();
        if x.abs() < 3.0 {
            let (mut term, mut sum, mut n) = (x, x, 1.0);
            while term.abs() > 1e-18 * sum.abs() {
                n += 2.0;
                term *= x * x / n;
                sum += term;
            }
            return 0.5 + density * sum;
        }
        let a = x.abs();
        let tail = density / (1..200).rev().fold(a, |f, n| a + f64::from(n) / f);
        if x < 0.0 {
            tail
        } else {
            1.0 - tail
        }
    }

    /// ULP distance; NaN equals NaN.
    fn ulp(a: f32, b: f32) -> u32 {
        if a.is_nan() || b.is_nan() {
            return if a.is_nan() && b.is_nan() { 0 } else { u32::MAX };
        }
        let key = |v: f32| {
            let b = i64::from(v.to_bits() & 0x7fff_ffff);
            if v.is_sign_negative() {
                -b
            } else {
                b
            }
        };
        (key(a) - key(b)).unsigned_abs() as u32
    }

    /// Every sign and exponent, and dense points in `[-20, 20]`.
    fn points() -> Vec<f32> {
        let step = if cfg!(debug_assertions) { 40_009 } else { 4_001 };
        let mut v: Vec<f32> = (0..=u32::MAX - 41_000)
            .step_by(step)
            .map(f32::from_bits)
            .collect();
        v.extend((-20_000..=20_000).map(|i| i as f32 * 1.0e-3 + 1.0e-5));
        v.extend([0.0, -0.0, 1.0, -1.0, 0.5, 2.5, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, 1e-45]);
        v
    }

    #[test]
    fn the_reference_agrees_with_std() {
        let xs = points();
        for (f, exact) in all() {
            for (&x, y) in xs.iter().zip(wide(f, &xs)) {
                let (y, want) = (y as f32, exact(f64::from(x)) as f32);
                assert!(ulp(y, want) <= 1, "{f:?} at {x:e}: {y:e}, not {want:e}");
            }
        }
    }

    /// All 65,536 inputs of a 16-bit type through every function.
    fn exhaustive<T: LaneElement + PartialEq + core::fmt::Debug>(
        from: fn(u16) -> T, to: fn(T) -> f32, round: fn(f32) -> T,
    ) {
        let x: Vec<T> = (0..=u16::MAX).map(from).collect();
        let xf: Vec<f32> = x.iter().map(|&v| to(v)).collect();
        let mut wrong = Vec::new();
        for (f, _) in all() {
            let mut y = Array1::from(x.clone());
            f.apply(arr1(&x).view(), y.view_mut());
            for ((&x, &y), want) in xf.iter().zip(&y).zip(wide(f, &xf)) {
                let want = round(round_to_odd(want));
                if y != want && !(to(y).is_nan() && to(want).is_nan()) {
                    wrong.push(format!("{f:?} at {x:e}: {:e}, not {:e}", to(y), to(want)));
                }
            }
        }
        assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), {
            let mut m = std::collections::BTreeMap::new();
            for w in &wrong {
                let e = m
                    .entry(w.split(" at ").next().unwrap().to_string())
                    .or_insert((0, Vec::new()));
                e.0 += 1;
                if e.1.len() < 3 {
                    e.1.push(w.split(" at ").nth(1).unwrap().to_string());
                }
            }
            m.iter()
                .map(|(k, v)| format!("{k}: {} {:?}", v.0, v.1))
                .collect::<Vec<_>>()
                .join("\n")
        });
    }

    #[test]
    fn every_bf16_is_correctly_rounded() {
        exhaustive(BF16, BF16::to_f32, BF16::from_f32_rounded);
    }

    #[test]
    fn every_f16_is_correctly_rounded() {
        exhaustive(F16, F16::to_f32, F16::from_f32_rounded);
    }

    #[test]
    fn f32_is_within_6_ulp() {
        let xs = points();
        for (f, _) in all() {
            let mut y = Array1::zeros(xs.len());
            f.apply(arr1(&xs).view(), y.view_mut());
            let worst = xs.iter().zip(&y).zip(wide(f, &xs));
            let (d, x, y, w) = worst
                .map(|((&x, &y), w)| (ulp(y, w as f32), x, y, w))
                .max_by_key(|t| t.0)
                .unwrap();
            assert!(d <= 6, "{f:?} at {x:e}: {y:e}, not {w:e} ({d} ulp)");
        }
    }

    #[test]
    fn f16_lanes_convert_like_the_scalar_functions() {
        let all: Vec<F16> = (0..=u16::MAX).map(F16).collect();
        for x in all.as_chunks::<16>().0 {
            for (got, x) in F16::load(x).to_array().iter().zip(x) {
                assert!(got.to_bits() == x.to_f32().to_bits() || got.is_nan() && x.to_f32().is_nan(), "{x:?}");
            }
        }
        // Around every F16 and every tie between two.
        let ties = all
            .iter()
            .map(|x| x.to_f32())
            .filter(|x| x.is_finite())
            .flat_map(|x| {
                let half = x + x * 0.000_488_281_25;
                [x, half, half + 2.980_232_2e-8, x + 2.980_232_2e-8]
                    .map(|v| [-1, 0, 1].map(|d| v.to_bits().wrapping_add_signed(d)))
            });
        let xs: Vec<f32> = ties
            .flatten()
            .chain([0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 1])
            .map(f32::from_bits)
            .collect();
        for x in xs.as_chunks::<16>().0 {
            for (got, &x) in F16::store(F32x16::from_array(*x)).iter().zip(x) {
                let want = F16::from_f32_rounded(x);
                assert!(*got == want || x.is_nan() && got.to_f32().is_nan(), "{x:e}: {got:?}, not {want:?}");
            }
        }
    }

    /// One value gives one result wherever it stands: chunk, tail, stride.
    #[test]
    fn position_and_layout_do_not_matter() {
        let base = Array2::from_shape_fn((37, 5), |(i, j)| (i as f32 - 18.0) * 0.37 + j as f32 * 0.011);
        for f in [UnaryFn::Gelu, UnaryFn::Tan, UnaryFn::Sinh, UnaryFn::Log] {
            let mut whole = Array2::zeros((37, 5));
            f.apply(base.view(), whole.view_mut());
            let mut strided = Array2::zeros((13, 5));
            f.apply(base.slice(s![..;3, ..;-1]), strided.view_mut());
            for ((i, j), v) in strided.indexed_iter() {
                assert_eq!(v.to_bits(), whole[(3 * i, 4 - j)].to_bits(), "{f:?}");
            }
        }
        let mut y = arr0(0.0f32);
        UnaryFn::Reciprocal.apply(arr0(4.0f32).view(), y.view_mut());
        assert_eq!(y.into_scalar(), 0.25);
    }

    #[test]
    fn a_chain_is_its_functions_in_order() {
        let chain = [UnaryFn::Elu { alpha: 1.0 }, UnaryFn::Softplus, UnaryFn::Log];
        let x = Array1::linspace(-5.0f32..=5.0, 99);
        let mut one = x.clone();
        UnaryFn::apply_chain(&chain, x.view(), one.view_mut());
        let mut step = x;
        for f in chain {
            let from = step.clone();
            f.apply(from.view(), step.view_mut());
        }
        assert_eq!(one, step);
    }
}
