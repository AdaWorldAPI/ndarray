//! Operations on [`Fpu9`](super::Fpu9): conversion, comparison, and arithmetic.
//!
//! Every operation follows the Codec9/Abakus discipline of separating exact
//! integer significand × `2^e` mechanics from polarity and rounding policy,
//! while keeping FPU9's numerical float contract (NaN propagates, single `+0`)
//! distinct from Codec9's epistemic never-touched presence.
//!
//! # Example
//!
//! ```
//! use ndarray::hpc::fpu9::{ops, K9P4, K9P9, Saturation};
//!
//! let a: K9P9 = ops::convert::convert(K9P4::from_f32(-1.5, Saturation::Finite), Saturation::Finite);
//! assert_eq!(a.to_f64(), -1.5);
//! assert_eq!(ops::compare::partial_cmp(a, K9P9::ZERO), Some(core::cmp::Ordering::Less));
//! ```

/// Numerical comparison (IEEE `partial_cmp` semantics and an explicit total order).
pub mod compare;
/// Exact cross-precision and cross-domain conversion.
pub mod convert;
/// Fast integer-dyadic multiplication (single rounding, XOR sign, canonical `+0`).
pub mod mul;

/// Exact dyadic decomposition of a non-NaN, non-infinity magnitude code:
/// returns `(S, E2)` such that the value magnitude is `S * 2^E2`.
///
/// Mirrors Codec9's `split_f32` exact-integer-times-power-of-two split so
/// downstream arithmetic never relies on an intermediate float rounding.
#[inline(always)]
fn dyadic_parts(mag: u16, p: u8, bias: i32) -> (u64, i32) {
    let t = (p - 1) as i32;
    let eb = mag >> (p - 1);
    let frac = mag & ((1u16 << (p - 1)) - 1);
    if eb == 0 {
        (u64::from(frac), 2 - i32::from(p) - bias)
    } else {
        ((1u64 << t) | u64::from(frac), i32::from(eb) - bias - t)
    }
}
