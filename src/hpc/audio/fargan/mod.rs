// Port of dnn/fargan.c from Opus (https://gitlab.xiph.org/xiph/opus, 02ba31e).
//
// Copyright (c) 2023 Amazon
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
// - Redistributions of source code must retain the above copyright
// notice, this list of conditions and the following disclaimer.
//
// - Redistributions in binary form must reproduce the above copyright
// notice, this list of conditions and the following disclaimer in the
// documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
// OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
// LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
// NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! FARGAN: twenty numbers per 10 ms in, 16 kHz speech out.
//!
//! This is the renderer of a voice, not a text-to-speech system. Something else has
//! to supply the features: 18 cepstral coefficients, the pitch and how voiced the
//! sound is. Because they arrive every 10 ms, level, pitch and brightness can change
//! in the middle of a word.
//!
//! ```text
//! features, 20 per 10 ms ──► conditioning ──► 4 × 2.5 ms: gain, pitch prediction, 3 GRUs ──► 160 samples
//!                                                 ▲                                    │
//!                                                 └────────── the last 256 samples ◄───┘
//! ```
//!
//! The weights are not part of this crate. [`Fargan::from_opus`] reads the weight
//! file that Opus writes (`dump_weights_blob`, or `lpcnet_weights.bin` in its tests).
//!
//! # Longest pitch period
//!
//! Opus allows periods up to 256 samples, the whole length of the pitch memory. When
//! 120 LibriSpeech sentences of 40 speakers were lowered by 2 and by 4 semitones, 41
//! of the 240 results rang, up to 42 dB too loud; Opus's own program does the same.
//! With at most [`LONGEST_PERIOD`] samples (63.5 Hz) none did (Linear EXO-677).
//! Lower pitches are therefore raised to that limit; [`Fargan::with_opus_pitch_range`]
//! turns this off.
//!
//! # Example
//!
//! ```no_run
//! use ndarray::hpc::audio::fargan::{Fargan, Precision, FEATURES, FRAME};
//!
//! let model = Fargan::from_opus(&std::fs::read("weights_blob.bin")?, Precision::Int8)?;
//! let features = vec![[0.0f32; FEATURES]; 100]; // one second, from your own source
//! let mut voice = model.voice(&features[0])?;
//! let mut pcm = [0.0f32; FRAME];
//! for frame in &features {
//!     model.speak(&mut voice, frame, &mut pcm)?;
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::HashMap;
use std::fmt;

use crate::hpc::models::layers::matmul_vec;
use crate::simd::{F32x16, I32x16, I8x64, U8x64};

/// Samples per second.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::fargan::{FRAME, SAMPLE_RATE};
/// assert_eq!(SAMPLE_RATE / FRAME, 100); // frames per second
/// ```
pub const SAMPLE_RATE: usize = 16_000;
/// Samples per call of [`Fargan::speak`]: 10 ms.
///
/// # Example
///
/// ```
/// let pcm = [0.0f32; ndarray::hpc::audio::fargan::FRAME];
/// assert_eq!(pcm.len(), 160);
/// ```
pub const FRAME: usize = 160;
/// Numbers per frame: 18 cepstral coefficients, [`PITCH`], [`VOICING`].
///
/// # Example
///
/// ```
/// let frame = [0.0f32; ndarray::hpc::audio::fargan::FEATURES];
/// assert_eq!(frame.len(), 20);
/// ```
pub const FEATURES: usize = 20;
/// Index of the pitch, in octaves: `log2(256 / period) - 1.5`.
///
/// Adding 1 raises the voice by an octave.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::fargan::{FEATURES, PITCH, SAMPLE_RATE};
///
/// let mut frame = [0.0f32; FEATURES];
/// let period = SAMPLE_RATE as f32 / 125.0; // 125 Hz
/// frame[PITCH] = (256.0 / period).log2() - 1.5;
/// assert_eq!(frame[PITCH], -0.5);
/// ```
pub const PITCH: usize = 18;
/// Index of the voicing, about -0.5 (noise) to 0.5 (clear tone).
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::fargan::{FEATURES, VOICING};
///
/// let mut whispered = [0.0f32; FEATURES];
/// whispered[VOICING] = -0.5;
/// assert_eq!(whispered[FEATURES - 1], -0.5);
/// ```
pub const VOICING: usize = 19;
/// Longest pitch period in samples that is used by default. See the module text.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::fargan::{LONGEST_PERIOD, SAMPLE_RATE};
/// assert_eq!(SAMPLE_RATE / LONGEST_PERIOD, 63); // Hz
/// ```
pub const LONGEST_PERIOD: usize = 252;

const SUB: usize = FRAME / 4;
const MEMORY: usize = 256;
const SHORTEST_PERIOD: usize = 32;
const COND: usize = 80;
const FWC_IN: usize = SUB + 4 + SUB + COND;
const GRU: [usize; 3] = [160, 128, 128];
const EMBED: usize = 12;
/// Widest layer input, rounded up to whole 64-byte registers.
const WIDEST: usize = 704;
/// Features beyond this are refused; real ones stay below about 20.
const FEATURE_LIMIT: f32 = 1e6;

/// How the large layers are computed.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::fargan::{Fargan, Precision};
///
/// // 32 bits need the 32-bit arrays, 8 bits the 8-bit ones
/// assert!(Fargan::from_opus(&[], Precision::F32).is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Opus's 8-bit weights, activations as unsigned bytes. The fast one.
    ///
    /// The four small layers for which Opus ships no 8-bit weights stay `f32`.
    Int8,
    /// 32-bit weights throughout, for comparison.
    F32,
}

/// Why a weight file or a frame was refused.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::fargan::{Fargan, Precision};
///
/// let error = Fargan::from_opus(&[], Precision::Int8).unwrap_err();
/// assert_eq!(error.to_string(), "weight array cond_net_pembed_weights_float is missing");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FarganError {
    /// The bytes at this offset are not a weight record.
    Record(usize),
    /// The file has no array of this name.
    Missing(String),
    /// An array has the wrong length in bytes.
    Size {
        /// Name of the array.
        name: String,
        /// Bytes needed.
        expected: usize,
        /// Bytes found.
        found: usize,
    },
    /// An array of weights holds NaN or infinity.
    Weight(String),
    /// The feature at this index is NaN, infinite or absurdly large.
    Feature(usize),
}

impl fmt::Display for FarganError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Record(at) => write!(f, "no weight record at byte {at}"),
            Self::Missing(name) => write!(f, "weight array {name} is missing"),
            Self::Size { name, expected, found } => {
                write!(f, "weight array {name} has {found} bytes, expected {expected}")
            }
            Self::Weight(name) => write!(f, "weight array {name} is not finite"),
            Self::Feature(i) => write!(f, "feature {i} is not a usable number"),
        }
    }
}

impl std::error::Error for FarganError {}

/// The named arrays of an Opus weight file.
struct Arrays<'a>(HashMap<&'a [u8], &'a [u8]>);

impl<'a> Arrays<'a> {
    const HEAD: usize = 64;

    fn read(blob: &'a [u8]) -> Result<Self, FarganError> {
        let mut arrays = HashMap::new();
        let mut at = 0;
        while at < blob.len() {
            let bad = || FarganError::Record(at);
            let head = blob.get(at..at + Self::HEAD).ok_or_else(bad)?;
            let int = |k: usize| {
                let v = i32::from_le_bytes([head[k], head[k + 1], head[k + 2], head[k + 3]]);
                usize::try_from(v).map_err(|_| bad())
            };
            let (size, padded) = (int(12)?, int(16)?);
            let name = &head[20..];
            let end = name.iter().position(|&c| c == 0).ok_or_else(bad)?;
            let data = blob
                .get(at + Self::HEAD..)
                .and_then(|rest| rest.get(..padded))
                .and_then(|block| block.get(..size))
                .ok_or_else(bad)?;
            arrays.insert(&name[..end], data);
            at += Self::HEAD + padded;
        }
        Ok(Arrays(arrays))
    }

    fn bytes(&self, layer: &str, part: &str, expected: usize) -> Result<&'a [u8], FarganError> {
        let name = format!("{layer}_{part}");
        match self.0.get(name.as_bytes()) {
            None => Err(FarganError::Missing(name)),
            Some(b) if b.len() != expected => Err(FarganError::Size {
                name,
                expected,
                found: b.len(),
            }),
            Some(b) => Ok(b),
        }
    }

    fn floats(&self, layer: &str, part: &str, n: usize) -> Result<Vec<f32>, FarganError> {
        let v: Vec<f32> = self
            .bytes(layer, part, 4 * n)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if v.iter().all(|x| x.is_finite()) {
            Ok(v)
        } else {
            Err(FarganError::Weight(format!("{layer}_{part}")))
        }
    }
}

enum Weights {
    F32 {
        rows: Vec<f32>,
        bias: Vec<f32>,
    },
    /// Rows padded to 64 bytes. `offset` holds the bias minus the share of the 127
    /// that is added to every activation.
    Int8 {
        rows: Vec<i8>,
        scale: Vec<f32>,
        offset: Vec<f32>,
    },
}

struct Layer {
    inputs: usize,
    outputs: usize,
    weights: Weights,
}

impl Layer {
    /// Opus stores 32-bit weights by column; the kernel here reads rows.
    fn float(a: &Arrays, name: &str, inputs: usize, outputs: usize, biased: bool) -> Result<Self, FarganError> {
        let columns = a.floats(name, "weights_float", inputs * outputs)?;
        let mut rows = vec![0.0; inputs * outputs];
        for (i, column) in columns.chunks_exact(outputs).enumerate() {
            for (o, &w) in column.iter().enumerate() {
                rows[o * inputs + i] = w;
            }
        }
        let bias = if biased {
            a.floats(name, "bias", outputs)?
        } else {
            vec![0.0; outputs]
        };
        Ok(Layer {
            inputs,
            outputs,
            weights: Weights::F32 { rows, bias },
        })
    }

    /// Opus stores 8-bit weights in blocks of 8 outputs by 4 inputs.
    fn int8(a: &Arrays, name: &str, inputs: usize, outputs: usize) -> Result<Self, FarganError> {
        let blocks = a.bytes(name, "weights_int8", inputs * outputs)?;
        let stride = inputs.next_multiple_of(64);
        let mut rows = vec![0i8; outputs * stride];
        for (k, block) in blocks.chunks_exact(32).enumerate() {
            let (o, i) = (k / (inputs / 4) * 8, k % (inputs / 4) * 4);
            for (r, four) in block.chunks_exact(4).enumerate() {
                for (j, &b) in four.iter().enumerate() {
                    rows[(o + r) * stride + i + j] = i8::from_le_bytes([b]);
                }
            }
        }
        Ok(Layer {
            inputs,
            outputs,
            weights: Weights::Int8 {
                rows,
                scale: a.floats(name, "scale", outputs)?,
                offset: a.floats(name, "subias", outputs)?,
            },
        })
    }

    fn run(&self, x: &[f32], y: &mut [f32]) {
        let (x, y) = (&x[..self.inputs], &mut y[..self.outputs]);
        match &self.weights {
            Weights::F32 { rows, bias } => matmul_vec(x, rows, bias, y, self.inputs, self.outputs),
            Weights::Int8 { rows, scale, offset } => {
                let stride = self.inputs.next_multiple_of(64);
                let mut bytes = [0u8; WIDEST];
                let bytes = &mut bytes[..stride];
                for (b, &x) in bytes.iter_mut().zip(x) {
                    *b = (127.0 * x + 127.0).round_ties_even() as u8;
                }
                for ((y, row), (&scale, &offset)) in y
                    .iter_mut()
                    .zip(rows.chunks_exact(stride))
                    .zip(scale.iter().zip(offset))
                {
                    let mut sum = I32x16::splat(0);
                    for (b, w) in bytes.chunks_exact(64).zip(row.chunks_exact(64)) {
                        sum = sum.dot4_u8_i8_add(U8x64::from_slice(b), I8x64::from_slice(w));
                    }
                    *y = sum.reduce_sum() as f32 * scale + offset;
                }
            }
        }
    }
}

/// `x (n0 + n1 x² + n2 x⁴) / (d0 + d1 x² + d2 x⁴) + shift`, limited to `low..=1`.
///
/// Opus's approximation, in its order of operations. An activation is rounded to one
/// of 255 steps, so a difference in the last bit can grow to a whole step.
fn rational(v: F32x16, n: [f32; 3], d: [f32; 3], shift: f32, low: f32) -> F32x16 {
    let c = F32x16::splat;
    // The result is at its limit long before 100; beyond, the powers would overflow.
    let v = v.simd_max(c(-100.0)).simd_min(c(100.0));
    let x2 = v * v;
    let poly = |p: [f32; 3]| c(p[2]).mul_add(x2, c(p[1])).mul_add(x2, c(p[0]));
    let y = (poly(n) * v).mul_add(c(1.0) / poly(d), c(shift));
    y.simd_min(c(1.0)).simd_max(c(low))
}

fn each16(x: &mut [f32], f: impl Fn(F32x16) -> F32x16) {
    let mut lanes = [0.0; 16];
    for c in x.chunks_mut(16) {
        lanes[..c.len()].copy_from_slice(c);
        f(F32x16::from_slice(&lanes)).copy_to_slice(&mut lanes);
        c.copy_from_slice(&lanes[..c.len()]);
    }
}

fn tanh(x: &mut [f32]) {
    each16(x, |v| rational(v, [952.528, 96.392_36, 0.608_630_4], [952.724, 413.368, 11.886_009], 0.0, -1.0));
}

fn sigmoid(x: &mut [f32]) {
    each16(x, |v| rational(v, [238.132, 6.024_522_3, 0.009_509_85], [952.724, 103.342, 0.742_875_6], 0.5, 0.0));
}

/// `x *= sigmoid(gate(x))`
fn gated(gate: &Layer, x: &mut [f32]) {
    let mut g = [0.0; 192];
    let g = &mut g[..x.len()];
    gate.run(x, g);
    sigmoid(g);
    for (x, g) in x.iter_mut().zip(g) {
        *x *= *g;
    }
}

struct Gru {
    input: Layer,
    recurrent: Layer,
    gate: Layer,
}

impl Gru {
    fn step(&self, state: &mut [f32], x: &[f32]) {
        let n = state.len();
        let (mut z, mut r) = ([0.0; 480], [0.0; 480]);
        self.input.run(x, &mut z);
        self.recurrent.run(state, &mut r);
        let (update, rest) = z[..3 * n].split_at_mut(n);
        let (reset, new) = rest.split_at_mut(n);
        for (v, r) in update.iter_mut().chain(reset.iter_mut()).zip(&r) {
            *v += r;
        }
        sigmoid(update);
        sigmoid(reset);
        for ((h, r), g) in new.iter_mut().zip(&r[2 * n..]).zip(reset) {
            *h += r * *g;
        }
        tanh(new);
        for ((s, u), h) in state.iter_mut().zip(update).zip(new) {
            *s = *u * *s + (1.0 - *u) * *h;
        }
    }
}

/// What one voice carries from frame to frame: about 4.5 kB.
///
/// Made by [`Fargan::voice`]. Clone it to continue one moment in two ways.
///
/// # Example
///
/// ```no_run
/// use ndarray::hpc::audio::fargan::{Fargan, Precision, FEATURES};
///
/// let model = Fargan::from_opus(&std::fs::read("weights_blob.bin")?, Precision::Int8)?;
/// let now = model.voice(&[0.0; FEATURES])?;
/// let other = now.clone();
/// assert_eq!(now, other);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Voice {
    deemphasis: f32,
    sound: [f32; MEMORY],
    conditioning: [f32; 128],
    subframes: [f32; 2 * FWC_IN],
    gru1: [f32; GRU[0]],
    gru2: [f32; GRU[1]],
    gru3: [f32; GRU[2]],
    period: usize,
}

/// The network. One model can serve any number of [`Voice`]s at the same time.
///
/// # Example
///
/// ```no_run
/// use ndarray::hpc::audio::fargan::{Fargan, Precision, FEATURES};
///
/// let model = Fargan::from_opus(&std::fs::read("weights_blob.bin")?, Precision::Int8)?;
/// let anna = model.voice(&[0.0; FEATURES])?;
/// let ben = model.voice(&[0.1; FEATURES])?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Fargan {
    period_embedding: Vec<f32>,
    dense1: Layer,
    conv1: Layer,
    dense2: Layer,
    gain: Layer,
    framewise: Layer,
    framewise_gate: Layer,
    gru: [Gru; 3],
    skip_gate: Layer,
    skip: Layer,
    out: Layer,
    pitch_gain: Layer,
    precision: Precision,
    longest: usize,
}

impl fmt::Debug for Fargan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fargan")
            .field("precision", &self.precision)
            .field("longest_period", &self.longest)
            .finish_non_exhaustive()
    }
}

impl Fargan {
    /// Reads the weight file that Opus writes.
    ///
    /// Other networks in the same file are ignored. [`Precision::Int8`] needs the
    /// 8-bit arrays and never falls back to 32 bits for a layer that lacks them.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::fargan::{Fargan, FarganError, Precision};
    ///
    /// assert_eq!(Fargan::from_opus(b"not weights", Precision::Int8).unwrap_err(), FarganError::Record(0));
    /// ```
    pub fn from_opus(blob: &[u8], precision: Precision) -> Result<Self, FarganError> {
        let a = Arrays::read(blob)?;
        let small = |name: &str, i, o| Layer::float(&a, name, i, o, true);
        let large = |name: &str, i, o, biased| match precision {
            Precision::Int8 => Layer::int8(&a, name, i, o),
            Precision::F32 => Layer::float(&a, name, i, o, biased),
        };
        let gru = |k: usize, inputs| {
            let (name, n) = (format!("sig_net_gru{}", k + 1), GRU[k]);
            Ok(Gru {
                input: large(&format!("{name}_input"), inputs, 3 * n, false)?,
                recurrent: large(&format!("{name}_recurrent"), n, 3 * n, false)?,
                gate: large(&format!("{name}_glu_gate"), n, n, true)?,
            })
        };
        Ok(Fargan {
            period_embedding: a.floats("cond_net_pembed", "weights_float", 224 * EMBED)?,
            dense1: small("cond_net_fdense1", FEATURES + EMBED, 64)?,
            conv1: large("cond_net_fconv1", 192, 128, true)?,
            dense2: large("cond_net_fdense2", 128, 4 * COND, true)?,
            gain: small("sig_net_cond_gain_dense", COND, 1)?,
            framewise: large("sig_net_fwc0_conv", 2 * FWC_IN, 192, true)?,
            framewise_gate: large("sig_net_fwc0_glu_gate", 192, 192, true)?,
            gru: [gru(0, 192 + 2 * SUB)?, gru(1, GRU[0] + 2 * SUB)?, gru(2, GRU[1] + 2 * SUB)?],
            skip_gate: large("sig_net_skip_glu_gate", 128, 128, true)?,
            skip: large("sig_net_skip_dense", 688, 128, true)?,
            out: large("sig_net_sig_dense_out", 128, SUB, true)?,
            pitch_gain: small("sig_net_gain_dense_out", 192, 4)?,
            precision,
            longest: LONGEST_PERIOD,
        })
    }

    /// Allows periods up to 256 samples (62.5 Hz), as Opus does.
    ///
    /// Lowered deep voices can then ring; see the module text. Meant for comparison
    /// with Opus.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ndarray::hpc::audio::fargan::{Fargan, Precision};
    ///
    /// let model = Fargan::from_opus(&std::fs::read("weights_blob.bin")?, Precision::Int8)?;
    /// let as_opus = model.with_opus_pitch_range();
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_opus_pitch_range(mut self) -> Self {
        self.longest = MEMORY;
        self
    }

    /// How the large layers are computed.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ndarray::hpc::audio::fargan::{Fargan, Precision};
    ///
    /// let model = Fargan::from_opus(&std::fs::read("weights_blob.bin")?, Precision::Int8)?;
    /// assert_eq!(model.precision(), Precision::Int8);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// A voice that starts from silence, prepared for its first frame.
    ///
    /// `first` is the frame that will be spoken first; pass it to
    /// [`speak`](Self::speak) again.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ndarray::hpc::audio::fargan::{Fargan, Precision, FEATURES};
    ///
    /// let model = Fargan::from_opus(&std::fs::read("weights_blob.bin")?, Precision::Int8)?;
    /// let voice = model.voice(&[0.0; FEATURES])?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn voice(&self, first: &[f32; FEATURES]) -> Result<Voice, FarganError> {
        let (features, period) = self.prepare(first)?;
        let mut v = Voice {
            deemphasis: 0.0,
            sound: [0.0; MEMORY],
            conditioning: [0.0; 128],
            subframes: [0.0; 2 * FWC_IN],
            gru1: [0.0; GRU[0]],
            gru2: [0.0; GRU[1]],
            gru3: [0.0; GRU[2]],
            period,
        };
        let mut cond = [0.0; 4 * COND];
        for _ in 0..5 {
            self.condition(&mut v, &features, period, &mut cond);
        }
        // Warm up the subframe network, but let it hear silence.
        let mut unheard = [0.0; SUB];
        for c in cond.chunks_exact(COND) {
            self.subframe(&mut v, c, &mut unheard);
            v.sound[MEMORY - SUB..].fill(0.0);
        }
        v.deemphasis = 0.0;
        Ok(v)
    }

    /// Speaks one frame of 10 ms. Allocates nothing.
    ///
    /// Samples are nominally within ±1 but not clipped. On an error neither the voice
    /// nor `pcm` changes.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ndarray::hpc::audio::fargan::{Fargan, Precision, FEATURES, FRAME};
    ///
    /// let model = Fargan::from_opus(&std::fs::read("weights_blob.bin")?, Precision::Int8)?;
    /// let frame = [0.0; FEATURES];
    /// let mut voice = model.voice(&frame)?;
    /// let mut pcm = [0.0; FRAME];
    /// model.speak(&mut voice, &frame, &mut pcm)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn speak(
        &self, voice: &mut Voice, features: &[f32; FEATURES], pcm: &mut [f32; FRAME],
    ) -> Result<(), FarganError> {
        let (features, period) = self.prepare(features)?;
        let mut cond = [0.0; 4 * COND];
        self.condition(voice, &features, period, &mut cond);
        // The sound is one frame behind the conditioning, so the previous period holds.
        for (c, pcm) in cond.chunks_exact(COND).zip(pcm.chunks_exact_mut(SUB)) {
            self.subframe(voice, c, pcm);
        }
        voice.period = period;
        Ok(())
    }

    /// Checks a frame, raises its pitch to the limit and reads the period from it.
    fn prepare(&self, features: &[f32; FEATURES]) -> Result<([f32; FEATURES], usize), FarganError> {
        if let Some(i) = features
            .iter()
            .position(|x| !x.is_finite() || x.abs() > FEATURE_LIMIT)
        {
            return Err(FarganError::Feature(i));
        }
        let mut f = *features;
        if self.longest < MEMORY {
            f[PITCH] = f[PITCH].max((MEMORY as f32 / self.longest as f32).log2() - 1.5);
        }
        let period = (0.5 + MEMORY as f64 / (f[PITCH] as f64 + 1.5).exp2()).floor();
        Ok((f, period.clamp(SHORTEST_PERIOD as f64, self.longest as f64) as usize))
    }

    fn condition(&self, v: &mut Voice, features: &[f32; FEATURES], period: usize, out: &mut [f32; 4 * COND]) {
        let (mut x, mut y) = ([0.0; FEATURES + EMBED], [0.0; 192]);
        x[..FEATURES].copy_from_slice(features);
        let row = (period - SHORTEST_PERIOD).min(223) * EMBED;
        x[FEATURES..].copy_from_slice(&self.period_embedding[row..row + EMBED]);
        y[..128].copy_from_slice(&v.conditioning);
        self.dense1.run(&x, &mut y[128..]);
        tanh(&mut y[128..]);
        v.conditioning.copy_from_slice(&y[64..]);
        let mut z = [0.0; 128];
        self.conv1.run(&y, &mut z);
        tanh(&mut z);
        self.dense2.run(&z, out);
        tanh(out);
    }

    fn subframe(&self, v: &mut Voice, cond: &[f32], pcm: &mut [f32]) {
        let mut gain = [0.0];
        self.gain.run(cond, &mut gain);
        let gain = gain[0].exp();
        let norm = 1.0 / (1e-5 + gain);
        let heard = |x: f32| (norm * x).clamp(-1.0, 1.0);

        // One period ago, two samples wider on both sides, and the last subframe.
        let (mut pred, mut prev) = ([0.0; SUB + 4], [0.0; SUB]);
        let mut at = MEMORY as isize - v.period as isize - 2;
        for p in &mut pred {
            *p = heard(v.sound[at.max(0) as usize]);
            at += 1;
            if at == MEMORY as isize {
                at -= v.period as isize;
            }
        }
        for (p, &x) in prev.iter_mut().zip(&v.sound[MEMORY - SUB..]) {
            *p = heard(x);
        }
        let ago = &pred[2..SUB + 2];

        v.subframes.copy_within(FWC_IN.., 0);
        let now = &mut v.subframes[FWC_IN..];
        now[..COND].copy_from_slice(cond);
        now[COND..COND + SUB + 4].copy_from_slice(&pred);
        now[COND + SUB + 4..].copy_from_slice(&prev);
        let mut frame = [0.0; 192];
        self.framewise.run(&v.subframes, &mut frame);
        tanh(&mut frame);
        gated(&self.framewise_gate, &mut frame);
        let mut pitch_gain = [0.0; 4];
        self.pitch_gain.run(&frame, &mut pitch_gain);
        sigmoid(&mut pitch_gain);

        // skip: the three GRUs, the framewise layer, one period ago, the last subframe
        let mut skip = [0.0; 688];
        let mut x = [0.0; 192 + 2 * SUB];
        x[..192].copy_from_slice(&frame);
        let (mut width, mut done) = (192, 0);
        let states: [&mut [f32]; 3] = [&mut v.gru1, &mut v.gru2, &mut v.gru3];
        for ((gru, state), &g) in self.gru.iter().zip(states).zip(&pitch_gain) {
            for (x, a) in x[width..].iter_mut().zip(ago) {
                *x = g * a;
            }
            x[width + SUB..width + 2 * SUB].copy_from_slice(&prev);
            gru.step(state, &x[..width + 2 * SUB]);
            width = state.len();
            let out = &mut skip[done..done + width];
            out.copy_from_slice(state);
            gated(&gru.gate, out);
            x[..width].copy_from_slice(out);
            done += width;
        }
        skip[done..done + 192].copy_from_slice(&frame);
        done += 192;
        for (s, a) in skip[done..].iter_mut().zip(ago) {
            *s = pitch_gain[3] * a;
        }
        skip[done + SUB..].copy_from_slice(&prev);
        let mut y = [0.0; 128];
        self.skip.run(&skip, &mut y);
        tanh(&mut y);
        gated(&self.skip_gate, &mut y);
        self.out.run(&y, pcm);
        tanh(pcm);
        for s in pcm.iter_mut() {
            *s *= gain;
        }

        v.sound.copy_within(SUB.., 0);
        v.sound[MEMORY - SUB..].copy_from_slice(pcm);
        for s in pcm {
            *s += 0.85 * v.deemphasis;
            v.deemphasis = *s;
        }
    }
}

#[cfg(test)]
mod tests;
