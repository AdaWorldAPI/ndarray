//! Shared-source SIMD convolutions for TFLite's NHWC float layout.
//!
//! The existing [`super::conv`] kernels are channel-first. FaceMesh V2 instead
//! supplies NHWC inputs, OHWI CONV_2D filters and `[1, H, W, C]` depthwise
//! filters. These standalone kernels reuse the already-dispatched
//! [`crate::simd::F32x16`]; they contain no executor, runtime dispatch or new
//! ISA implementation.
//!
//! Vector accumulation changes the scalar reduction order. Consumers must use
//! an explicit f32 tolerance and certify the composed model separately.

use crate::simd::{mul_add_f32, F32x16};

/// Spatial padding rule for NHWC convolution.
///
/// # Example
///
/// ```
/// use ndarray::hpc::linalg::conv_nhwc::NhwcPadding;
///
/// let valid = NhwcPadding::Valid;
/// let same = NhwcPadding::Same;
/// assert_ne!(valid, same);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NhwcPadding {
    /// Emit only positions whose full filter window lies inside the input.
    Valid,
    /// Pad both spatial axes so the output uses `ceil(input / stride)` geometry.
    Same,
}

/// Terminal activation fused into an NHWC convolution.
///
/// # Example
///
/// ```
/// use ndarray::hpc::linalg::conv_nhwc::NhwcActivation;
///
/// let none = NhwcActivation::None;
/// let relu = NhwcActivation::Relu;
/// assert_ne!(none, relu);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NhwcActivation {
    /// Store the accumulated value unchanged.
    None,
    /// Apply scalar-compatible `value.max(0.0)`, including its NaN behavior.
    Relu,
}

/// TFLite dilation-1 output size and leading padding for one spatial axis.
#[inline]
fn pad_dim(input: usize, filter: usize, stride: usize, padding: NhwcPadding) -> (usize, usize) {
    assert!(input > 0 && filter > 0, "input and filter dimensions must be nonzero");
    assert!(stride > 0, "stride must be nonzero");
    let out = match padding {
        NhwcPadding::Same => input.div_ceil(stride),
        NhwcPadding::Valid => {
            assert!(input >= filter, "VALID filter exceeds input");
            (input - filter) / stride + 1
        }
    };
    let total = ((out - 1) * stride + filter).saturating_sub(input);
    (out, total / 2)
}

#[inline]
fn activate(v: f32, activation: NhwcActivation) -> f32 {
    match activation {
        NhwcActivation::None => v,
        NhwcActivation::Relu => v.max(0.0),
    }
}

/// Native backends provide f32 FMA directly. SIMD128 does not, and its facade
/// deliberately emulates `mul_add` through f64; ordinary f32 multiply + add is
/// both cheaper and closer to the non-FMA scalar Reference on that target.
#[inline(always)]
fn conv_mul_add(x: F32x16, w: F32x16, acc: F32x16) -> F32x16 {
    #[cfg(target_arch = "wasm32")]
    {
        x * w + acc
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        x.mul_add(w, acc)
    }
}

/// NHWC CONV_2D with an OHWI filter, optional bias and fused None/ReLU.
///
/// `input_shape` is `(N,H,W,C)` and `filter_shape` is `(CO,fh,fw,C)`.
/// `out` has exactly `N*OH*OW*CO` elements. Out-of-image taps are skipped,
/// matching lance-graph's `Reference` rather than reading padded storage.
///
/// # Example
///
/// ```
/// use ndarray::hpc::linalg::conv_nhwc::{conv2d_nhwc_f32, NhwcActivation, NhwcPadding};
///
/// let input = [1.0, 2.0, 3.0, 4.0];
/// let mut out = [0.0; 4];
/// conv2d_nhwc_f32(
///     &input, (1, 2, 2, 1), &[1.0], (1, 1, 1, 1), None, (1, 1),
///     NhwcPadding::Same, NhwcActivation::None, &mut out,
/// );
/// assert_eq!(out, input);
/// ```
pub fn conv2d_nhwc_f32(
    input: &[f32], input_shape: (usize, usize, usize, usize), filter: &[f32],
    filter_shape: (usize, usize, usize, usize), bias: Option<&[f32]>, stride: (usize, usize), padding: NhwcPadding,
    activation: NhwcActivation, out: &mut [f32],
) {
    let (n, h, w, ci) = input_shape;
    let (co, fh, fw, fci) = filter_shape;
    assert_eq!(fci, ci, "filter input channels differ");
    assert_eq!(input.len(), n * h * w * ci, "input length");
    assert_eq!(filter.len(), co * fh * fw * ci, "filter length");
    assert!(bias.is_none_or(|b| b.len() == co), "bias length");
    let (oh, ph) = pad_dim(h, fh, stride.0, padding);
    let (ow, pw) = pad_dim(w, fw, stride.1, padding);
    assert_eq!(out.len(), n * oh * ow * co, "output length");

    for b in 0..n {
        for oy in 0..oh {
            let y0 = oy as isize * stride.0 as isize - ph as isize;
            for ox in 0..ow {
                let x0 = ox as isize * stride.1 as isize - pw as isize;
                let out_base = ((b * oh + oy) * ow + ox) * co;
                // Four independent output-channel accumulators reuse every input
                // vector and avoid one serial FMA chain per output point.
                for c in (0..co).step_by(4) {
                    let group = (co - c).min(4);
                    let mut acc = [F32x16::splat(0.0); 4];
                    let mut tail = [0.0f32; 4];
                    for ky in 0..fh {
                        let iy = y0 + ky as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..fw {
                            let ix = x0 + kx as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let ib = ((b * h + iy as usize) * w + ix as usize) * ci;
                            let fb = ((c * fh + ky) * fw + kx) * ci;
                            let filter_plane = fh * fw * ci;
                            let mut k = 0;
                            while k + 16 <= ci {
                                let x = F32x16::from_slice(&input[ib + k..]);
                                for (j, acc) in acc.iter_mut().enumerate().take(group) {
                                    let w = F32x16::from_slice(&filter[fb + j * filter_plane + k..]);
                                    *acc = conv_mul_add(x, w, *acc);
                                }
                                k += 16;
                            }
                            while k < ci {
                                for (j, tail) in tail.iter_mut().enumerate().take(group) {
                                    *tail = mul_add_f32(input[ib + k], filter[fb + j * filter_plane + k], *tail);
                                }
                                k += 1;
                            }
                        }
                    }
                    for j in 0..group {
                        let bias = bias.map_or(0.0, |v| v[c + j]);
                        out[out_base + c + j] = activate(acc[j].reduce_sum() + tail[j] + bias, activation);
                    }
                }
            }
        }
    }
}

/// NHWC DEPTHWISE_CONV_2D, depth multiplier 1, with `[1,fh,fw,C]` filter.
///
/// Channels are vector lanes, so no horizontal reduction is needed. Optional
/// bias and fused None/ReLU are applied before the terminal store.
///
/// # Example
///
/// ```
/// use ndarray::hpc::linalg::conv_nhwc::{depthwise_nhwc_f32, NhwcActivation, NhwcPadding};
///
/// let input = [1.0, -2.0, 3.0, -4.0];
/// let mut out = [0.0; 4];
/// depthwise_nhwc_f32(
///     &input, (1, 1, 1, 4), &[1.0; 4], (1, 1, 1, 4), None, (1, 1),
///     NhwcPadding::Valid, NhwcActivation::Relu, &mut out,
/// );
/// assert_eq!(out, [1.0, 0.0, 3.0, 0.0]);
/// ```
pub fn depthwise_nhwc_f32(
    input: &[f32], input_shape: (usize, usize, usize, usize), filter: &[f32],
    filter_shape: (usize, usize, usize, usize), bias: Option<&[f32]>, stride: (usize, usize), padding: NhwcPadding,
    activation: NhwcActivation, out: &mut [f32],
) {
    let (n, h, w, c) = input_shape;
    let (one, fh, fw, fc) = filter_shape;
    assert_eq!(one, 1, "depthwise filter leading dimension must be 1");
    assert_eq!(fc, c, "only depth multiplier 1 is supported");
    assert_eq!(input.len(), n * h * w * c, "input length");
    assert_eq!(filter.len(), fh * fw * c, "filter length");
    assert!(bias.is_none_or(|b| b.len() == c), "bias length");
    let (oh, ph) = pad_dim(h, fh, stride.0, padding);
    let (ow, pw) = pad_dim(w, fw, stride.1, padding);
    assert_eq!(out.len(), n * oh * ow * c, "output length");

    for b in 0..n {
        for oy in 0..oh {
            let y0 = oy as isize * stride.0 as isize - ph as isize;
            for ox in 0..ow {
                let x0 = ox as isize * stride.1 as isize - pw as isize;
                let out_base = ((b * oh + oy) * ow + ox) * c;
                let mut ch = 0;
                while ch + 16 <= c {
                    let mut acc = F32x16::splat(0.0);
                    for ky in 0..fh {
                        let iy = y0 + ky as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..fw {
                            let ix = x0 + kx as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let ib = ((b * h + iy as usize) * w + ix as usize) * c + ch;
                            let fb = (ky * fw + kx) * c + ch;
                            let x = F32x16::from_slice(&input[ib..]);
                            let w = F32x16::from_slice(&filter[fb..]);
                            acc = conv_mul_add(x, w, acc);
                        }
                    }
                    if let Some(bias) = bias {
                        acc = acc + F32x16::from_slice(&bias[ch..]);
                    }
                    if activation == NhwcActivation::Relu {
                        let zero = F32x16::splat(0.0);
                        // Match `f32::max`: an unordered/NaN lane selects zero.
                        acc = zero.simd_lt(acc).select(acc, zero);
                    }
                    acc.copy_to_slice(&mut out[out_base + ch..]);
                    ch += 16;
                }
                while ch < c {
                    let mut total = 0.0f32;
                    for ky in 0..fh {
                        let iy = y0 + ky as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..fw {
                            let ix = x0 + kx as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let ib = ((b * h + iy as usize) * w + ix as usize) * c + ch;
                            let fb = (ky * fw + kx) * c + ch;
                            total = mul_add_f32(input[ib], filter[fb], total);
                        }
                    }
                    let bias = bias.map_or(0.0, |v| v[ch]);
                    out[out_base + ch] = activate(total + bias, activation);
                    ch += 1;
                }
            }
        }
    }
}

/// In-place NHWC per-channel PReLU: `x >= 0 ? x : x * alpha[channel]`.
///
/// This covers FaceMesh's channel slope form. General broadcasting remains the
/// consumer's responsibility. The comparison preserves `-0` and sends NaN
/// through the negative/NaN multiplication arm, as lance-graph Reference does.
///
/// # Example
///
/// ```
/// use ndarray::hpc::linalg::conv_nhwc::prelu_nhwc_f32_inplace;
///
/// let mut x = [-1.0, 2.0];
/// prelu_nhwc_f32_inplace(&mut x, (1, 1, 1, 2), &[0.25, 0.5]);
/// assert_eq!(x, [-0.25, 2.0]);
/// ```
pub fn prelu_nhwc_f32_inplace(x: &mut [f32], shape: (usize, usize, usize, usize), alpha: &[f32]) {
    let (n, h, w, c) = shape;
    assert_eq!(x.len(), n * h * w * c, "input length");
    assert_eq!(alpha.len(), c, "PReLU requires one slope per channel");
    let zero = F32x16::splat(0.0);
    for pixel in 0..n * h * w {
        let base = pixel * c;
        let mut ch = 0;
        while ch + 16 <= c {
            let v = F32x16::from_slice(&x[base + ch..]);
            let a = F32x16::from_slice(&alpha[ch..]);
            // Not >= is intentional: NaN must be multiplied by alpha.
            v.simd_ge(zero)
                .select(v, v * a)
                .copy_to_slice(&mut x[base + ch..]);
            ch += 16;
        }
        while ch < c {
            let v = x[base + ch];
            x[base + ch] = if v >= 0.0 { v } else { v * alpha[ch] };
            ch += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pad(input: usize, filter: usize, stride: usize, padding: NhwcPadding) -> (usize, usize) {
        pad_dim(input, filter, stride, padding)
    }

    fn reference_conv(
        x: &[f32], xs: (usize, usize, usize, usize), f: &[f32], fs: (usize, usize, usize, usize), bias: Option<&[f32]>,
        stride: (usize, usize), padding: NhwcPadding, activation: NhwcActivation,
    ) -> Vec<f32> {
        let (n, h, w, ci) = xs;
        let (co, fh, fw, _) = fs;
        let (oh, ph) = pad(h, fh, stride.0, padding);
        let (ow, pw) = pad(w, fw, stride.1, padding);
        let mut out = vec![0.0; n * oh * ow * co];
        for b in 0..n {
            for oy in 0..oh {
                for ox in 0..ow {
                    for c in 0..co {
                        let mut total = 0.0f32;
                        for ky in 0..fh {
                            let iy = (oy * stride.0) as isize - ph as isize + ky as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            for kx in 0..fw {
                                let ix = (ox * stride.1) as isize - pw as isize + kx as isize;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                let ib = ((b * h + iy as usize) * w + ix as usize) * ci;
                                let fb = ((c * fh + ky) * fw + kx) * ci;
                                for k in 0..ci {
                                    // Deliberately scalar and non-FMA: Reference oracle.
                                    total += x[ib + k] * f[fb + k];
                                }
                            }
                        }
                        out[((b * oh + oy) * ow + ox) * co + c] =
                            activate(total + bias.map_or(0.0, |v| v[c]), activation);
                    }
                }
            }
        }
        out
    }

    fn reference_depthwise(
        x: &[f32], xs: (usize, usize, usize, usize), f: &[f32], fs: (usize, usize, usize, usize), bias: Option<&[f32]>,
        stride: (usize, usize), padding: NhwcPadding, activation: NhwcActivation,
    ) -> Vec<f32> {
        let (n, h, w, c) = xs;
        let (_, fh, fw, _) = fs;
        let (oh, ph) = pad(h, fh, stride.0, padding);
        let (ow, pw) = pad(w, fw, stride.1, padding);
        let mut out = vec![0.0; n * oh * ow * c];
        for b in 0..n {
            for oy in 0..oh {
                for ox in 0..ow {
                    for ch in 0..c {
                        let mut total = 0.0f32;
                        for ky in 0..fh {
                            let iy = (oy * stride.0) as isize - ph as isize + ky as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            for kx in 0..fw {
                                let ix = (ox * stride.1) as isize - pw as isize + kx as isize;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                let ib = ((b * h + iy as usize) * w + ix as usize) * c + ch;
                                let fb = (ky * fw + kx) * c + ch;
                                total += x[ib] * f[fb];
                            }
                        }
                        out[((b * oh + oy) * ow + ox) * c + ch] =
                            activate(total + bias.map_or(0.0, |v| v[c]), activation);
                    }
                }
            }
        }
        out
    }

    struct Random(u64);
    impl Random {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            let unit = (self.0 >> 40) as f32 / ((1u64 << 24) - 1) as f32;
            (unit - 0.5) * 3.0
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    fn check(actual: &[f32], expected: &[f32]) -> (f32, u32) {
        let mut max_scaled = 0.0f32;
        let mut max_ulp = 0u32;
        for (&a, &e) in actual.iter().zip(expected) {
            let error = (a - e).abs();
            max_scaled = max_scaled.max(error / e.abs().max(1.0));
            assert!(error <= 2e-5 * e.abs().max(1.0), "actual={a} expected={e}");
            let key = |v: f32| {
                let bits = v.to_bits();
                if bits & 0x8000_0000 != 0 {
                    !bits
                } else {
                    bits | 0x8000_0000
                }
            };
            max_ulp = max_ulp.max(key(a).abs_diff(key(e)));
        }
        (max_scaled, max_ulp)
    }

    #[test]
    fn randomized_conv_and_depthwise_match_reference() {
        let cases = [
            (1, 5, 7, 16, 5, 3, 3, (1, 1), NhwcPadding::Valid),
            (1, 6, 6, 17, 4, 3, 3, (1, 1), NhwcPadding::Same),
            (2, 7, 5, 7, 3, 3, 2, (2, 1), NhwcPadding::Same),
            (1, 8, 9, 32, 8, 1, 1, (2, 2), NhwcPadding::Valid),
            (1, 4, 4, 3, 2, 4, 4, (1, 1), NhwcPadding::Same),
            (1, 3, 3, 19, 6, 2, 4, (2, 2), NhwcPadding::Same),
        ];
        let mut rng = Random(0x46414c454d455348);
        let mut max_scaled = 0.0f32;
        let mut max_ulp = 0;
        for &(n, h, w, ci, co, fh, fw, stride, padding) in &cases {
            let x = rng.vec(n * h * w * ci);
            let f = rng.vec(co * fh * fw * ci);
            let bias = rng.vec(co);
            for activation in [NhwcActivation::None, NhwcActivation::Relu] {
                let (oh, _) = pad(h, fh, stride.0, padding);
                let (ow, _) = pad(w, fw, stride.1, padding);
                let expected =
                    reference_conv(&x, (n, h, w, ci), &f, (co, fh, fw, ci), Some(&bias), stride, padding, activation);
                let mut actual = vec![0.0; n * oh * ow * co];
                conv2d_nhwc_f32(
                    &x,
                    (n, h, w, ci),
                    &f,
                    (co, fh, fw, ci),
                    Some(&bias),
                    stride,
                    padding,
                    activation,
                    &mut actual,
                );
                let (s, u) = check(&actual, &expected);
                max_scaled = max_scaled.max(s);
                max_ulp = max_ulp.max(u);

                let df = rng.vec(fh * fw * ci);
                let db = rng.vec(ci);
                let expected = reference_depthwise(
                    &x,
                    (n, h, w, ci),
                    &df,
                    (1, fh, fw, ci),
                    Some(&db),
                    stride,
                    padding,
                    activation,
                );
                let mut actual = vec![0.0; n * oh * ow * ci];
                depthwise_nhwc_f32(
                    &x,
                    (n, h, w, ci),
                    &df,
                    (1, fh, fw, ci),
                    Some(&db),
                    stride,
                    padding,
                    activation,
                    &mut actual,
                );
                let (s, u) = check(&actual, &expected);
                max_scaled = max_scaled.max(s);
                max_ulp = max_ulp.max(u);
            }
        }
        eprintln!("randomized parity: max_scaled_error={max_scaled:e}, max_ulp={max_ulp}");
    }

    #[test]
    fn prelu_covers_signs_zero_nan_and_channel_tail() {
        let c = 19;
        let mut x = Random(7).vec(c * 2);
        x[0] = -0.0;
        x[1] = f32::NAN;
        let original = x.clone();
        let alpha: Vec<f32> = (0..c).map(|i| 0.01 * (i + 1) as f32).collect();
        prelu_nhwc_f32_inplace(&mut x, (1, 1, 2, c), &alpha);
        for (i, (&a, &v)) in x.iter().zip(&original).enumerate() {
            let expected = if v >= 0.0 { v } else { v * alpha[i % c] };
            assert_eq!(a.to_bits(), expected.to_bits(), "lane {i}");
        }
    }

    #[test]
    fn depthwise_relu_matches_scalar_nan_semantics() {
        let x = [f32::NAN; 17];
        let f = [1.0; 17];
        let mut actual = [f32::NAN; 17];
        depthwise_nhwc_f32(
            &x,
            (1, 1, 1, 17),
            &f,
            (1, 1, 1, 17),
            None,
            (1, 1),
            NhwcPadding::Valid,
            NhwcActivation::Relu,
            &mut actual,
        );
        let expected = reference_depthwise(
            &x,
            (1, 1, 1, 17),
            &f,
            (1, 1, 1, 17),
            None,
            (1, 1),
            NhwcPadding::Valid,
            NhwcActivation::Relu,
        );
        for (ch, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "channel {ch}");
            assert_eq!(a.to_bits(), 0, "ReLU must map NaN to positive zero");
        }
    }

    #[test]
    fn valid_extreme_stride_does_not_overflow() {
        assert_eq!(pad(2, 1, usize::MAX, NhwcPadding::Valid), (1, 0));
        let input = [2.0, 3.0];
        let mut conv = [0.0; 1];
        conv2d_nhwc_f32(
            &input,
            (1, 2, 1, 1),
            &[4.0],
            (1, 1, 1, 1),
            None,
            (usize::MAX, 1),
            NhwcPadding::Valid,
            NhwcActivation::None,
            &mut conv,
        );
        assert_eq!(conv, [8.0]);

        let mut depthwise = [0.0; 1];
        depthwise_nhwc_f32(
            &input,
            (1, 2, 1, 1),
            &[5.0],
            (1, 1, 1, 1),
            None,
            (usize::MAX, 1),
            NhwcPadding::Valid,
            NhwcActivation::None,
            &mut depthwise,
        );
        assert_eq!(depthwise, [10.0]);
    }

    #[test]
    fn same_padding_and_scalar_reference_parity() {
        assert_eq!(pad(8, 3, 2, NhwcPadding::Same), (4, 0));
        assert_eq!(pad(4, 2, 2, NhwcPadding::Same), (2, 0));
        assert_eq!(pad(8, 3, 2, NhwcPadding::Valid), (3, 0));
        // A simple exact case against the independent scalar Reference.
        // Integrated lane-disable identity remains a LaneHook test.
        let x = [1.0f32; 16 * 16];
        let f = [1.0f32; 16 * 16];
        let mut out = [0.0f32; 16];
        depthwise_nhwc_f32(
            &x,
            (1, 4, 4, 16),
            &f,
            (1, 4, 4, 16),
            None,
            (1, 1),
            NhwcPadding::Valid,
            NhwcActivation::None,
            &mut out,
        );
        let expected = reference_depthwise(
            &x,
            (1, 4, 4, 16),
            &f,
            (1, 4, 4, 16),
            None,
            (1, 1),
            NhwcPadding::Valid,
            NhwcActivation::None,
            &mut out,
        );
        assert_eq!(out.as_slice(), expected.as_slice());
    }

    #[test]
    #[ignore = "host timing witness; run explicitly in release mode"]
    fn timing_witness() {
        use std::hint::black_box;
        use std::time::Instant;

        fn median(mut values: Vec<u128>) -> u128 {
            values.sort_unstable();
            values[values.len() / 2]
        }

        let cases = [(1, 16, 16, 16, 16, 3, 3), (1, 8, 8, 64, 64, 1, 1)];
        let mut rng = Random(0x54494d494e47);
        for &(n, h, w, c, co, fh, fw) in &cases {
            let x = rng.vec(n * h * w * c);
            let f = rng.vec(co * fh * fw * c);
            let df = rng.vec(fh * fw * c);
            let bias = rng.vec(co);
            let db = rng.vec(c);
            let (oh, _) = pad(h, fh, 1, NhwcPadding::Same);
            let (ow, _) = pad(w, fw, 1, NhwcPadding::Same);
            let mut reference_ns = Vec::new();
            let mut simd_ns = Vec::new();
            let mut depth_reference_ns = Vec::new();
            let mut depth_simd_ns = Vec::new();
            for _ in 0..13 {
                let start = Instant::now();
                black_box(reference_conv(
                    &x,
                    (n, h, w, c),
                    &f,
                    (co, fh, fw, c),
                    Some(&bias),
                    (1, 1),
                    NhwcPadding::Same,
                    NhwcActivation::None,
                ));
                reference_ns.push(start.elapsed().as_nanos());
                let start = Instant::now();
                let mut out = vec![0.0; n * oh * ow * co];
                conv2d_nhwc_f32(
                    &x,
                    (n, h, w, c),
                    &f,
                    (co, fh, fw, c),
                    Some(&bias),
                    (1, 1),
                    NhwcPadding::Same,
                    NhwcActivation::None,
                    &mut out,
                );
                black_box(out);
                simd_ns.push(start.elapsed().as_nanos());
                let start = Instant::now();
                black_box(reference_depthwise(
                    &x,
                    (n, h, w, c),
                    &df,
                    (1, fh, fw, c),
                    Some(&db),
                    (1, 1),
                    NhwcPadding::Same,
                    NhwcActivation::None,
                ));
                depth_reference_ns.push(start.elapsed().as_nanos());
                let start = Instant::now();
                let mut out = vec![0.0; n * oh * ow * c];
                depthwise_nhwc_f32(
                    &x,
                    (n, h, w, c),
                    &df,
                    (1, fh, fw, c),
                    Some(&db),
                    (1, 1),
                    NhwcPadding::Same,
                    NhwcActivation::None,
                    &mut out,
                );
                black_box(out);
                depth_simd_ns.push(start.elapsed().as_nanos());
            }
            let r = median(reference_ns);
            let s = median(simd_ns);
            let dr = median(depth_reference_ns);
            let ds = median(depth_simd_ns);
            println!("timing shape=N{n},H{h},W{w},C{c},CO{co},K{fh}x{fw},SAME,S1");
            println!("conv_reference_ns={r} conv_simd_ns={s} speedup={:.3}", r as f64 / s as f64);
            println!("depthwise_reference_ns={dr} depthwise_simd_ns={ds} speedup={:.3}", dr as f64 / ds as f64);
        }
    }
}
