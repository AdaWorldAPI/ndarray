//! The instrument: one bowed string, a wooden body, two f-holes.
//!
//! Travelling waves on a string at 192 kHz, exact stick/slip friction with
//! elastic hair, and a bank of body resonances coupled both ways at the bridge.
//! Output is stereo at 48 kHz.

use super::preset_modes::{ModeRow, EARTHY_MODES, GOLDEN_MODES};
use super::rng::Rng;
use crate::simd::F32x16;

/// Output sample rate in Hz.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{FRAME, SAMPLE_RATE};
///
/// assert_eq!(SAMPLE_RATE as usize / FRAME, 1000); // frames a second
/// ```
pub const SAMPLE_RATE: u32 = 48_000;
/// Output samples per control frame (1 ms).
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{BowFrame, Violin, ViolinPreset, FRAME};
///
/// let mut block = [[0.0; 2]; FRAME]; // one millisecond, left and right
/// Violin::new(&ViolinPreset::golden(), 1).render(BowFrame::rest(220.0), &mut block);
/// ```
pub const FRAME: usize = 48;

const OVERSAMPLE: usize = 4;
const FS: f64 = 192_000.0;
const DT: f64 = 1.0 / FS;
const DELAY: usize = 8192;
/// Inner steps between two updates of the slow quantities (12 kHz).
const SLOW: usize = 16;

/// What the player does at one instant. One frame is sent per millisecond.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::BowFrame;
///
/// let bow = BowFrame { speed: 0.4, force: 1.5, ..BowFrame::rest(220.0) };
/// assert_eq!((bow.pitch_hz, bow.speed), (220.0, 0.4));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BowFrame {
    /// Stopped pitch of the string in Hz.
    pub pitch_hz: f32,
    /// Bow speed in m/s. The sign is the bow direction.
    pub speed: f32,
    /// Force of the hair on the string in N. Zero lifts the bow.
    pub force: f32,
    /// Contact point as a fraction of the string length, measured from the bridge.
    pub contact: f32,
    /// How heavy the string feels to the bow: its wave impedance in kg/s, about
    /// 0.37 for a violin's G string down to 0.20 for its E string, and about three
    /// times that on a cello.
    pub string: f32,
}

impl BowFrame {
    /// A resting bow, lifted off the string.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::BowFrame;
    ///
    /// assert_eq!(BowFrame::rest(440.0).force, 0.0);
    /// ```
    pub fn rest(pitch_hz: f32) -> Self {
        BowFrame {
            pitch_hz,
            speed: 0.0,
            force: 0.0,
            contact: 0.145,
            string: 0.37,
        }
    }

    fn sane(self) -> [f64; 5] {
        let ok = |v: f32, lo: f32, hi: f32, or: f32| {
            if v.is_finite() {
                v.clamp(lo, hi) as f64
            } else {
                or as f64
            }
        };
        [
            ok(self.pitch_hz, 60.0, 3500.0, 440.0),
            ok(self.speed, -3.0, 3.0, 0.0),
            ok(self.force, 0.0, 12.0, 0.0),
            ok(self.contact, 0.05, 0.30, 0.145),
            ok(self.string, 0.1, 2.0, 0.37),
        ]
    }
}

/// How the body resonances turn against each other over time.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Rotation, ViolinPreset};
///
/// let still = ViolinPreset { rotation: Rotation::Still, ..ViolinPreset::golden() };
/// assert_ne!(still.rotation, ViolinPreset::golden().rotation);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotation {
    /// The body stands still.
    Still,
    /// Every resonance turns at its own rate; rates and phases are spaced by the
    /// golden ratio, so no two resonances ever lock.
    Golden,
    /// Rates in 1:2:4:8 ratios. The pattern repeats exactly; kept as the control
    /// condition for listening tests.
    Locked,
}

/// Everything that makes this violin, or its larger sibling, sound like itself.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Rotation, ViolinPreset};
///
/// let mut preset = ViolinPreset::golden();
/// assert_eq!(preset.rotation, Rotation::Golden);
/// preset.rotation = Rotation::Locked; // the control version
/// ```
#[derive(Clone, Debug)]
pub struct ViolinPreset {
    /// Body resonances, sorted by frequency.
    pub modes: Vec<ModeRow>,
    /// Rosin grain: how much grip varies along the hair.
    pub grain: f64,
    /// Roughness of the hair scales, as a fraction of the bow speed.
    pub hair: f64,
    /// Grain that remains once the string swings freely (0..1).
    pub grain_floor: f64,
    /// Audible rubbing of the hair, sent straight to the body.
    pub rub: f64,
    /// Strength of the air moving through the f-holes (0 closes the box).
    pub f_holes: f64,
    /// Strength of the four open strings ringing along.
    pub open_strings: f64,
    /// Movement of the body resonances.
    pub rotation: Rotation,
    /// Depth of that movement (0..1).
    pub rotation_depth: f64,
    /// Final gain.
    pub gain: f64,
    /// A breath of room behind the violin: 1 is a soft tail 20 dB below it that
    /// sets in after 25 ms, without wall echoes; 0 is dry.
    pub room: f64,
    /// The four open strings in Hz, from the lowest.
    pub tuning: [f64; 4],
    /// How many times deeper the enclosed air sounds than a violin's.
    pub size: f64,
    /// How many times heavier the strings are than a violin's. Hair and rosin feel
    /// the bow's force as a share of this.
    pub weight: f64,
    /// How many times more a string dulls at its two ends, each time a wave arrives.
    pub dull: f64,
    /// Weight of the four open strings in kg/s, where they hang on the same bridge as
    /// the bowed one: each pushes the body, and the body moves them all. Zero leaves
    /// them out. A violin has [`open_strings`](Self::open_strings) instead, which ring
    /// along and do not act back.
    pub shared: [f64; 4],
}

impl ViolinPreset {
    /// The approved preset: warm body, open f-holes, no wall echo, golden rotation.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Rotation, ViolinPreset};
    ///
    /// let violin = ViolinPreset::golden();
    /// assert_eq!((violin.modes.len(), violin.rotation), (131, Rotation::Golden));
    /// ```
    pub fn golden() -> Self {
        ViolinPreset {
            modes: GOLDEN_MODES.to_vec(),
            grain: 0.10,
            hair: 0.05,
            grain_floor: 0.25,
            rub: 0.02728,
            f_holes: 1.0,
            open_strings: 0.75,
            rotation: Rotation::Golden,
            rotation_depth: 0.28,
            gain: 9.0,
            room: 1.0,
            tuning: [196.0, 293.66, 440.0, 659.26],
            size: 1.0,
            weight: 1.0,
            dull: 1.0,
            shared: [0.0; 4],
        }
    }

    /// The earthier wood of an earlier plateau: a stronger, slower ground between
    /// 270 and 540 Hz. F-holes, open strings, rosin, golden rotation and room are the
    /// same as in [`golden`](Self::golden).
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Rotation, ViolinPreset};
    ///
    /// let earthy = ViolinPreset::earthy();
    /// assert_eq!(earthy.rotation, Rotation::Golden);
    /// assert_ne!(earthy.modes, ViolinPreset::golden().modes);
    /// ```
    pub fn earthy() -> Self {
        ViolinPreset {
            modes: EARTHY_MODES.to_vec(),
            ..Self::golden()
        }
    }

    /// The golden violin on earthy ground: below 620 Hz the string feels half of the
    /// golden and half of the earthy body, above it only the golden one.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::ViolinPreset;
    ///
    /// let both = ViolinPreset::golden_earth();
    /// assert!(both.modes.len() > ViolinPreset::golden().modes.len());
    /// ```
    pub fn golden_earth() -> Self {
        const GROUND: f64 = 620.0;
        let half = |y: f64, f: f64| if f < GROUND { 0.5 * y } else { y };
        let mut modes: Vec<ModeRow> = GOLDEN_MODES
            .iter()
            .map(|&[f, q, y, r]| [f, q, half(y, f), r])
            // the two bodies were written down with opposite signs; turned round, their
            // low notes add up instead of cancelling
            .chain(
                EARTHY_MODES
                    .iter()
                    .filter(|m| m[0] < GROUND)
                    .map(|&[f, q, y, r]| [f, q, half(y, f), -r]),
            )
            .collect();
        modes.sort_by(|a, b| a[0].total_cmp(&b[0]));
        ViolinPreset {
            modes,
            ..Self::golden()
        }
    }

    /// A cello: the golden body grown to its size, tuned C2 G2 D3 A3.
    ///
    /// Its lowest resonances lie 2.6 times deeper than the violin's, which puts the
    /// breathing of the box near 105 Hz and the main wood between 160 and 230 Hz. A
    /// cello is smaller than its pitch asks for, so the upper resonances move less, by
    /// a factor of 1.6 at the top.
    ///
    /// Its strings are heavier and the bridge gives way more, so they feel each other:
    /// a note that an open string knows swells and lives on after the stroke. Wound
    /// strings dull faster; without that the C string slips several times a period.
    /// Scaled by rule and by these tests, not fitted to an instrument.
    ///
    /// The bow needs a string weight between 0.55 (A) and 1.1 (C), see
    /// [`BowFrame::string`], and about three times the force.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{BowFrame, Violin, ViolinPreset, FRAME};
    ///
    /// let mut cello = Violin::new(&ViolinPreset::cello(), 1);
    /// let mut out = [[0.0; 2]; FRAME];
    /// let bow = BowFrame { speed: 0.3, force: 4.0, string: 1.1, ..BowFrame::rest(65.41) };
    /// for _ in 0..300 {
    ///     cello.render(bow, &mut out);
    /// }
    /// assert!(out.iter().any(|s| s[0].abs() > 1e-3));
    /// ```
    pub fn cello() -> Self {
        const DEEPER: f64 = 2.6;
        const WEIGHT: f64 = 2.7;
        const GIVE: f64 = 1.3;
        let lowest = GOLDEN_MODES[0][0];
        let grown = |&[f, q, y, r]: &ModeRow| [f / (DEEPER * (lowest / f).powf(0.15)), q, GIVE * y, r];
        ViolinPreset {
            modes: GOLDEN_MODES.iter().map(grown).collect(),
            tuning: [65.41, 98.0, 146.83, 220.0],
            size: DEEPER,
            weight: WEIGHT,
            dull: 3.0,
            shared: [1.1, 0.9, 0.7, 0.55],
            open_strings: 0.0,
            grain: 0.12,
            ..Self::golden()
        }
    }

    /// The same violin with more (above 1) or less (below 1) rosin on the hair:
    /// grain, scales and audible rubbing together.
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::ViolinPreset;
    ///
    /// let smooth = ViolinPreset::golden().with_rosin(0.82);
    /// assert!(smooth.rub < ViolinPreset::golden().rub);
    /// ```
    pub fn with_rosin(mut self, amount: f64) -> Self {
        let amount = amount.max(0.0);
        self.grain *= amount;
        self.hair *= amount;
        self.rub *= amount;
        self
    }

    /// The same violin with its resonances turning in lockstep.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Rotation, ViolinPreset};
    ///
    /// assert_eq!(ViolinPreset::locked().rotation, Rotation::Locked);
    /// ```
    pub fn locked() -> Self {
        ViolinPreset {
            rotation: Rotation::Locked,
            ..Self::golden()
        }
    }
}

impl Default for ViolinPreset {
    fn default() -> Self {
        Self::golden()
    }
}

/// Sixteen body resonances side by side, in single precision.
///
/// A low resonance nearly stands still from one sample to the next: its recursion has a first
/// coefficient close to -2 and a second close to 1. `f32` would round away what tells it from
/// one that never stops, so `near2` and `near1` hold the distance from -2 and from 1 instead.
#[derive(Clone)]
struct Lanes {
    b0: [f32; 16],
    near2: [f32; 16],
    near1: [f32; 16],
    // string -> body, and hair noise -> body
    s1: [f32; 16],
    s2: [f32; 16],
    t1: [f32; 16],
    t2: [f32; 16],
    // last two outputs, for the quarter-turn partner of each resonance
    y1: [f32; 16],
    y2: [f32; 16],
    // output gains per ear: in phase and a quarter turn later
    lp: [f32; 16],
    lq: [f32; 16],
    rp: [f32; 16],
    rq: [f32; 16],
    rad: [f32; 16],
    quad: [f32; 16],
    depth: [f32; 16],
    cos: [f32; 16],
    sin: [f32; 16],
    dcos: [f32; 16],
    dsin: [f32; 16],
}

const ZERO16: [f32; 16] = [0.0; 16];
const PHI: f64 = 1.618_033_988_749_895;

impl Lanes {
    /// One step of all sixteen: what the bridge pushes and what the hair adds go in, what the
    /// body will do next at the bridge and what leaves for the two ears come out.
    #[inline(always)]
    fn step(&mut self, push: F32x16, rub: F32x16) -> [F32x16; 3] {
        let v = F32x16::from_array;
        let (b0, near2, near1) = (v(self.b0), v(self.near2), v(self.near1));
        let (df, dr) = (b0 * push, b0 * rub);
        let y = df + v(self.s1);
        let s1 = v(self.s2) + y + y - near2 * y;
        self.s2 = (near1 * y - y - df).to_array();
        self.s1 = s1.to_array();
        let r = dr + v(self.t1);
        self.t1 = (v(self.t2) + r + r - near2 * r).to_array();
        self.t2 = (near1 * r - r - dr).to_array();
        let all = y + r;
        let (mid, quarter) = (v(self.y1), all - v(self.y2));
        self.y2 = self.y1;
        self.y1 = all.to_array();
        [s1, v(self.lp) * mid + v(self.lq) * quarter, v(self.rp) * mid + v(self.rq) * quarter]
    }

    /// Set to zero what has died away. Below 1e-38 a processor takes many times as long for
    /// every number, so a silent body would cost more than a sounding one.
    fn settle(&mut self) {
        let (zero, least) = (F32x16::splat(0.0), F32x16::splat(1e-22));
        for state in [&mut self.s1, &mut self.s2, &mut self.t1, &mut self.t2, &mut self.y1, &mut self.y2] {
            let v = F32x16::from_array(*state);
            *state = v.abs().simd_lt(least).select(zero, v).to_array();
        }
    }

    fn turn(&mut self, ear_cos: f32, ear_sin: f32) {
        let v = F32x16::from_array;
        let (c, s) = (v(self.cos), v(self.sin));
        let (dc, ds) = (v(self.dcos), v(self.dsin));
        let (nc, ns) = (c * dc - s * ds, s * dc + c * ds);
        // one step back to length 1, or rounding lets them drift off the circle
        let size = F32x16::splat(1.5) - F32x16::splat(0.5) * (nc * nc + ns * ns);
        let (nc, ns) = (nc * size, ns * size);
        self.cos = nc.to_array();
        self.sin = ns.to_array();
        let (one, rad, dep, quad) = (F32x16::splat(1.0), v(self.rad), v(self.depth), v(self.quad));
        self.lp = (rad * (one + dep * nc)).to_array();
        self.lq = (rad * dep * ns * quad).to_array();
        // the other ear stands elsewhere: same turn, a little ahead
        let (ec, es) = (F32x16::splat(ear_cos), F32x16::splat(ear_sin));
        let (rc, rs) = (nc * ec - ns * es, ns * ec + nc * es);
        self.rp = (rad * (one + dep * rc)).to_array();
        self.rq = (rad * dep * rs * quad).to_array();
    }
}

/// Second-order filter section, transposed direct form II.
#[derive(Clone, Copy, Default)]
pub(super) struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    s: [f64; 2],
}

impl Biquad {
    pub(super) fn band(f: f64, q: f64, gain: f64) -> Self {
        let w = 2.0 * core::f64::consts::PI * f / SAMPLE_RATE as f64;
        let al = w.sin() / (2.0 * q);
        let n = 1.0 + al;
        Biquad {
            b: [gain * al / n, 0.0, -gain * al / n],
            a: [-2.0 * w.cos() / n, (1.0 - al) / n],
            s: [0.0; 2],
        }
    }

    fn low(f: f64, q: f64, gain: f64) -> Self {
        let w = 2.0 * core::f64::consts::PI * f / SAMPLE_RATE as f64;
        let (al, c) = (w.sin() / (2.0 * q), w.cos());
        let n = 1.0 + al;
        let g = gain * (1.0 - c) / n;
        Biquad {
            b: [g / 2.0, g, g / 2.0],
            a: [-2.0 * c / n, (1.0 - al) / n],
            s: [0.0; 2],
        }
    }

    #[inline]
    pub(super) fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.s[0];
        self.s[0] = self.b[1] * x - self.a[0] * y + self.s[1];
        self.s[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// One open string answering through the bridge.
#[derive(Clone)]
struct OpenString {
    line: Vec<f64>,
    at: usize,
    len: usize,
    frac: f64,
    loss: f64,
}

impl OpenString {
    fn new(f: f64) -> Self {
        let d = SAMPLE_RATE as f64 / f - 0.5;
        let len = d as usize;
        OpenString {
            line: vec![0.0; len + 3],
            at: 0,
            len,
            frac: d - len as f64,
            loss: 10f64.powf(-3.0 / (f * 1.6)),
        }
    }

    #[inline]
    fn run(&mut self, x: f64) -> f64 {
        let n = self.line.len();
        let back = |k: usize| self.line[(self.at + n - k) % n];
        let fed = (1.0 - self.frac) * back(self.len) + back(self.len + 1) + self.frac * back(self.len + 2);
        let y = (1.0 - self.loss) * x + 0.5 * self.loss * fed;
        self.line[self.at] = y;
        self.at = (self.at + 1) % n;
        y
    }
}

/// How far the two ends of the string, bridge and nut, follow a wave in one step.
fn ends(dull: f64) -> (f64, f64) {
    (0.45 / dull, 0.62 / dull)
}

/// Samples lost at both ends together.
fn lost(dull: f64) -> f64 {
    let late = |open: f64| (1.0 - open) / open;
    let (bridge, nut) = ends(dull);
    3.8 + (late(bridge) - late(0.45)) + (late(nut) - late(0.62))
}

/// A string nobody bows, hung on the same bridge as the bowed one.
#[derive(Clone)]
struct Neighbour {
    z: f64,
    line: Vec<f64>,
    delay: f64,
    ends: [f64; 2],
    // 1 while it is free, going to 0 while it is the one under the bow
    free: f64,
}

impl Neighbour {
    /// What arrives at the bridge now.
    #[inline]
    fn arriving(&self, at: usize) -> f64 {
        -self.free * Violin::read(&self.line, at, self.delay)
    }

    /// Send back what the bridge's movement `vb` makes of it.
    #[inline]
    fn leave(&mut self, at: usize, vb: f64, from: f64, open: [f64; 2]) {
        self.ends[0] += open[0] * ((vb - from) - self.ends[0]);
        self.ends[1] += open[1] * (self.ends[0] - self.ends[1]);
        self.line[at] = 0.985 * self.ends[1];
    }
}

/// One ear's path: f-holes and open strings.
#[derive(Clone)]
struct EarPath {
    air: [Biquad; 7],
    strings: [OpenString; 4],
    last_hole: Vec<f64>,
}

impl EarPath {
    fn new(preset: &ViolinPreset) -> Self {
        let deep = |f: f64| f / preset.size;
        EarPath {
            // below its breathing note the box lets air slip out in step with the
            // wood; above, the standing waves of the enclosed air leak through
            air: [
                Biquad::low(deep(273.0), 6.0, -0.13),
                Biquad::band(deep(468.0), 16.0, 0.30),
                Biquad::band(deep(1035.0), 14.0, 1.0),
                Biquad::band(deep(1290.0), 14.0, 0.95),
                Biquad::band(deep(1610.0), 14.0, 0.75),
                Biquad::band(deep(1890.0), 14.0, 0.65),
                Biquad::band(deep(2450.0), 5.0, 0.55),
            ],
            strings: preset.tuning.map(OpenString::new),
            // the holes of a larger box lie further apart, though not by all of its size
            last_hole: vec![0.0; (9.0 * preset.size.powf(0.6)).round() as usize + 2],
        }
    }

    #[inline]
    fn run(&mut self, x: f64, holes: f64, open: f64, far: bool) -> f64 {
        let h: f64 = holes * self.air.iter_mut().map(|b| b.run(x)).sum::<f64>();
        let y = x + h;
        let ring: f64 = self.strings.iter_mut().map(|s| s.run(y)).sum();
        self.last_hole.rotate_right(1);
        self.last_hole[0] = h;
        // a violin's two holes lie 9 cm apart: 0.19 ms between them, heard by the far ear only
        let side = if far {
            let n = self.last_hole.len();
            let late = 0.88 * self.last_hole[n - 2] + 0.12 * self.last_hole[n - 1];
            0.5 * (late - h)
        } else {
            0.0
        };
        y + open * ring + side
    }
}

/// The room behind the violin: thinly scattered single reflections that fade and
/// darken. There is no loop in it, so no pitch of its own can ring.
#[derive(Clone)]
struct Room {
    line: Vec<f32>,
    at: usize,
    // delay in samples and strength, for each ear and each of four stretches of time
    taps: [[Vec<(usize, f32)>; 4]; 2],
    dark: [[f32; 4]; 2],
}

impl Room {
    const LINE: usize = 1 << 15;
    /// Ends of the four stretches in seconds, and how fast each follows the sound.
    const SPANS: [(f32, f32); 4] = [(0.10, 0.45), (0.20, 0.34), (0.36, 0.25), (0.60, 0.18)];

    fn new(amount: f64) -> Self {
        let mut rng = Rng::new(0x0005_EED0_F400);
        let mut one_ear = || {
            let mut taps: [Vec<(usize, f32)>; 4] = Default::default();
            let mut power = 0.0f32;
            let mut t = 0.025f32;
            for (span, &(end, _)) in Self::SPANS.iter().enumerate() {
                while t < end {
                    let swell = ((t - 0.025) / 0.03).min(1.0);
                    let g = swell * (-6.91 * t / 0.48).exp() * rng.normal().signum() as f32;
                    taps[span].push(((t * SAMPLE_RATE as f32) as usize, g));
                    power += g * g;
                    // about a thousand reflections a second, never evenly spaced
                    t += 0.001 * (1.0 + 0.45 * rng.normal() as f32).clamp(0.1, 1.9);
                }
            }
            let scale = 0.1 * amount as f32 / power.sqrt();
            taps.iter_mut().flatten().for_each(|x| x.1 *= scale);
            taps
        };
        Room {
            line: vec![0.0; Self::LINE],
            at: 0,
            taps: [one_ear(), one_ear()],
            dark: [[0.0; 4]; 2],
        }
    }

    #[inline]
    fn run(&mut self, x: f32) -> [f32; 2] {
        self.at = (self.at + 1) & (Self::LINE - 1);
        self.line[self.at] = x;
        let mut out = [0.0; 2];
        for (ear, o) in out.iter_mut().enumerate() {
            for (span, &(_, open)) in Self::SPANS.iter().enumerate() {
                let sum: f32 = self.taps[ear][span]
                    .iter()
                    .map(|&(d, g)| g * self.line[self.at.wrapping_sub(d) & (Self::LINE - 1)])
                    .sum();
                self.dark[ear][span] += open * (sum - self.dark[ear][span]);
                *o += self.dark[ear][span];
            }
        }
        out
    }
}

/// A violin, or a cello by its preset, that turns bow frames into sound, one millisecond at a time.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{BowFrame, ViolinPreset, Violin, FRAME};
///
/// let mut violin = Violin::new(&ViolinPreset::golden(), 7);
/// let mut out = [[0.0f32; 2]; FRAME];
/// for ms in 0..200 {
///     let ease = (ms as f32 / 30.0).min(1.0);
///     violin.render(BowFrame { pitch_hz: 440.0, speed: 0.45 * ease, force: ease, contact: 0.145, string: 0.37 }, &mut out);
/// }
/// assert!(out.iter().any(|s| s[0].abs() > 1e-3));
/// ```
#[derive(Clone)]
pub struct Violin {
    preset: ViolinPreset,
    lanes: Vec<Lanes>,
    b0_sum: f64,
    held: f64,
    left: Vec<f64>,
    right: Vec<f64>,
    at: usize,
    bridge_lp: f64,
    nut_lp: f64,
    heat: f64,
    stretch: f64,
    sticking: bool,
    rough: f64,
    rosin: f64,
    grit: f64,
    rub: f64,
    now: [f64; 5],
    started: bool,
    rng: Rng,
    ears: [EarPath; 2],
    neighbours: Vec<Neighbour>,
    room: Option<Room>,
    slips: u64,
}

impl Violin {
    /// Build the instrument. The seed fixes the hair's grain.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{BowFrame, Violin, ViolinPreset, FRAME};
    ///
    /// let mut violin = Violin::new(&ViolinPreset::golden(), 1);
    /// let mut out = [[0.0; 2]; FRAME];
    /// violin.render(BowFrame::rest(220.0), &mut out);
    /// assert!(out.iter().flatten().all(|v| v.abs() < 1e-3));
    /// ```
    pub fn new(preset: &ViolinPreset, seed: u64) -> Self {
        let mut lanes = Vec::with_capacity(preset.modes.len().div_ceil(16));
        let mut b0_sum = 0.0;
        for (block, rows) in preset.modes.chunks(16).enumerate() {
            let mut l = Lanes {
                b0: ZERO16,
                near2: ZERO16,
                near1: ZERO16,
                s1: ZERO16,
                s2: ZERO16,
                t1: ZERO16,
                t2: ZERO16,
                y1: ZERO16,
                y2: ZERO16,
                lp: ZERO16,
                lq: ZERO16,
                rp: ZERO16,
                rq: ZERO16,
                rad: ZERO16,
                quad: ZERO16,
                depth: ZERO16,
                cos: [1.0; 16],
                sin: ZERO16,
                dcos: [1.0; 16],
                dsin: ZERO16,
            };
            for (k, &[f, q, y, rad]) in rows.iter().enumerate() {
                let w = 2.0 * core::f64::consts::PI * f / FS;
                let al = w.sin() / (2.0 * q);
                let b0 = y * al / (1.0 + al);
                l.b0[k] = b0 as f32;
                // 1 - cos(w) written so that it loses no digits for a small w
                l.near2[k] = (2.0 * (al + 2.0 * (0.5 * w).sin().powi(2)) / (1.0 + al)) as f32;
                l.near1[k] = (2.0 * al / (1.0 + al)) as f32;
                l.rad[k] = rad as f32;
                l.quad[k] = (1.0 / (2.0 * w.sin())) as f32;
                b0_sum += b0;
                let j = (block * 16 + k) as f64;
                let (rate, phase, depth) = match preset.rotation {
                    Rotation::Still => (0.0, 0.0, 0.0),
                    Rotation::Golden => {
                        let g = (j * PHI).fract();
                        (0.25 * PHI.powf(4.5 * g), g, preset.rotation_depth)
                    }
                    Rotation::Locked => (0.25 * 2f64.powf(j % 4.0), (j % 4.0) / 4.0, preset.rotation_depth),
                };
                l.depth[k] = if f < 350.0 { 0.4 * depth } else { depth } as f32;
                let (ph, step) =
                    (2.0 * core::f64::consts::PI * phase, 2.0 * core::f64::consts::PI * rate * SLOW as f64 / FS);
                l.cos[k] = ph.cos() as f32;
                l.sin[k] = ph.sin() as f32;
                l.dcos[k] = step.cos() as f32;
                l.dsin[k] = step.sin() as f32;
            }
            lanes.push(l);
        }
        Violin {
            preset: preset.clone(),
            lanes,
            b0_sum,
            held: 0.0,
            left: vec![0.0; DELAY],
            right: vec![0.0; DELAY],
            at: 0,
            bridge_lp: 0.0,
            nut_lp: 0.0,
            heat: 0.0,
            stretch: 0.0,
            sticking: false,
            rough: 0.0,
            rosin: 0.0,
            grit: 0.0,
            rub: 0.0,
            now: BowFrame::rest(440.0).sane(),
            started: false,
            rng: Rng::new(seed),
            ears: [EarPath::new(preset), EarPath::new(preset)],
            neighbours: preset
                .tuning
                .iter()
                .zip(preset.shared)
                .filter(|s| s.1 > 0.0)
                .map(|(f, z)| Neighbour {
                    z,
                    line: vec![0.0; DELAY],
                    // one of the lost samples is the second line, which it does not have
                    delay: FS / f + 1.0 - lost(preset.dull),
                    ends: [0.0; 2],
                    free: 1.0,
                })
                .collect(),
            room: (preset.room > 0.0).then(|| Room::new(preset.room)),
            slips: 0,
        }
    }

    /// How often the string has slipped under the hair so far. One slip per
    /// period of the note is the normal motion of a bowed string.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{BowFrame, Violin, ViolinPreset, FRAME};
    ///
    /// let mut violin = Violin::new(&ViolinPreset::golden(), 1);
    /// let mut out = [[0.0; 2]; FRAME];
    /// let bow = BowFrame { speed: 0.4, force: 1.5, ..BowFrame::rest(220.0) };
    /// for _ in 0..100 {
    ///     violin.render(bow, &mut out);
    /// }
    /// assert!(violin.slips() > 0);
    /// ```
    pub fn slips(&self) -> u64 {
        self.slips
    }

    #[inline]
    fn read(line: &[f64], at: usize, d: f64) -> f64 {
        let i = d as usize;
        let u = d - i as f64;
        let g = |k: usize| line[at.wrapping_sub(k) & (DELAY - 1)];
        g(i) * (1.0 + u) * (1.0 - u) * (2.0 - u) / 2.0 + g(i + 1) * u * (1.0 + u) * (2.0 - u) / 2.0
            - g(i.wrapping_sub(1)) * u * (1.0 - u) * (2.0 - u) / 6.0
            - g(i + 2) * u * (1.0 + u) * (1.0 - u) / 6.0
    }

    /// Move the bow to `next` over one millisecond and write 48 stereo samples.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{BowFrame, Violin, ViolinPreset, FRAME};
    ///
    /// // each call is the next millisecond; the string keeps sounding from one to the next
    /// let mut violin = Violin::new(&ViolinPreset::golden(), 1);
    /// let mut out = [[0.0; 2]; FRAME];
    /// let bow = BowFrame { speed: 0.4, force: 1.5, ..BowFrame::rest(220.0) };
    /// for _ in 0..100 {
    ///     violin.render(bow, &mut out);
    /// }
    /// assert!(out.iter().any(|s| s[0] != 0.0));
    /// ```
    pub fn render(&mut self, next: BowFrame, out: &mut [[f32; 2]; FRAME]) {
        const KS: f64 = 40_000.0; // stiffness of the hair, N/m
        const CS: f64 = 4.0; // damping of the hair, N s/m
        /// Force per bow speed of an ordinary stroke; above it the hair bites.
        const EASY: f64 = 0.676_53;
        let to = next.sane();
        if !self.started {
            self.now = [to[0], 0.0, 0.0, to[3], to[4]];
            self.started = true;
        }
        let from = self.now;
        self.now = to;
        let p = &self.preset;
        let steps = FRAME * OVERSAMPLE;
        let (mut af, mut ag, mut nf, mut ng) = (0.0, 0.0, 0.0, 0.0);
        // what the two ends let pass, and how many samples that takes
        let (bridge, nut) = ends(p.dull);
        let lost = lost(p.dull);
        let (ear_sin, ear_cos) = (2.0 * core::f64::consts::PI * 0.35 / (PHI * PHI)).sin_cos();
        let mut acc = [0.0f64; 2];
        for k in 0..steps {
            let u = k as f64 / steps as f64;
            let mix = |i: usize| from[i] * (1.0 - u) + to[i] * u;
            let (f0, mut v, mut n0, beta) = (mix(0), mix(1), mix(2), mix(3));
            let z = mix(4);
            let zz = 2.0 * z;
            let av = v.abs();
            if k % SLOW == 0 {
                // hair scales every 60 um, rosin grains every 0.4 mm: both pass by with the bow
                let tau = 2.0 * core::f64::consts::PI * DT;
                af = 1.0 - (-tau * (av / 60e-6).clamp(150.0, 14_000.0)).exp();
                ag = 1.0 - (-tau * (av / 4e-4).clamp(25.0, 3_000.0)).exp();
                nf = ((2.0 - af) / af).sqrt();
                ng = ((2.0 - ag) / ag).sqrt();
                for l in &mut self.lanes {
                    l.settle();
                    l.turn(ear_cos as f32, ear_sin as f32);
                }
                // the string under the bow is not open as well
                for n in &mut self.neighbours {
                    let free = if n0 > 1e-4 && (z / n.z - 1.0).abs() < 0.08 {
                        0.0
                    } else {
                        1.0
                    };
                    n.free += 0.01 * (free - n.free);
                }
            }
            // waves arriving at the bow, and the bridge with the whole body behind it
            // a few samples are lost at both ends of the string
            let total = FS / f0 - lost;
            let from_bridge = Self::read(&self.left, self.at, beta * total);
            let from_nut = Self::read(&self.right, self.at, (1.0 - beta) * total);
            // and the other strings, if they share it
            let (mut others, mut weight) = (0.0, 0.0);
            let mut from_others = [0.0; 4];
            for (n, from) in self.neighbours.iter().zip(&mut from_others) {
                *from = n.arriving(self.at);
                others += n.z * 2.0 * *from;
                weight += n.z;
            }
            let vb = (self.held + self.b0_sum * z * 2.0 * from_bridge + self.b0_sum * others)
                / (1.0 + self.b0_sum * z + self.b0_sum * weight);
            let push = z * (2.0 * from_bridge - vb) + (others - weight * vb);
            let (fp, fr) = (F32x16::splat(push as f32), F32x16::splat(self.rub as f32));
            let mut held = F32x16::splat(0.0);
            let (mut l_out, mut r_out) = (F32x16::splat(0.0), F32x16::splat(0.0));
            for l in &mut self.lanes {
                let [next, left, right] = l.step(fp, fr);
                held = held + next;
                l_out = l_out + left;
                r_out = r_out + right;
            }
            self.held = f64::from(held.reduce_sum());
            acc[0] += f64::from(l_out.reduce_sum());
            acc[1] += f64::from(r_out.reduce_sum());
            // losses at both ends
            self.bridge_lp += bridge * ((vb - from_bridge) - self.bridge_lp);
            self.nut_lp += nut * (-from_nut - self.nut_lp);
            let (back_b, back_n) = (0.9985 * 0.994 * self.bridge_lp, 0.9975 * self.nut_lp);
            let vh = back_b + back_n;
            // the hair under the string right now
            let (e1, e2) = self.rng.normal_pair();
            self.rough += af * (e1 - self.rough);
            self.rosin += ag * (e2 - self.rosin);
            let (scale, grain) = (self.rough * nf, self.rosin * ng);
            let bite = n0 / p.weight / (av / 0.46 + 0.05);
            let bite = p.grain_floor + (1.0 - p.grain_floor) * ((bite / EASY - 1.35) / 1.2).clamp(0.0, 1.0);
            self.grit += (p.grain * bite - self.grit) * 2e-4;
            v *= 1.0 + p.hair * bite * scale;
            n0 *= (1.0 + 0.35 * self.grit * grain).max(0.3);
            let mix_noise = 0.75 * scale + 0.65 * grain;
            let still =
                0.8 * (1.0 - 0.18 * self.heat) * (1.0 + 0.30 * self.grit * (0.6 * scale + 0.8 * grain)).max(0.4);
            let moving = 0.28 * (1.0 + self.grit * mix_noise).max(0.15);
            let v0 = 0.10 * (1.0 + 0.5 * self.heat);
            let mut force = 0.0;
            if n0 > 1e-4 {
                let gap = v - vh;
                let grip = (KS * (self.stretch + DT * gap) + CS * gap) / (1.0 + (KS * DT + CS) / zz);
                let (sg, x) = (if gap > 0.0 { 1.0 } else { -1.0 }, gap.abs());
                let b = v0 - x + moving * n0 / zz;
                let c = -x * v0 + still * n0 * v0 / zz;
                let disc = b * b - 4.0 * c;
                if grip.abs() <= still * n0 {
                    // once slipping, the string keeps slipping as long as it can
                    let slide = if !self.sticking && disc > 0.0 {
                        (-b + disc.sqrt()) / 2.0
                    } else {
                        0.0
                    };
                    if slide > 1e-9 {
                        force = sg * (x - slide) * zz;
                    } else {
                        force = grip;
                        self.sticking = true;
                    }
                } else {
                    let slide = if disc > 0.0 {
                        ((-b + disc.sqrt()) / 2.0).max(0.0)
                    } else {
                        x
                    };
                    force = sg * (x - slide) * zz;
                    self.slips += self.sticking as u64;
                    self.sticking = false;
                }
                let slip = v - (vh + force / zz);
                self.heat += ((8.0 * force.abs() * slip.abs()).min(1.0) - self.heat) / (FS * 0.004);
                if self.sticking {
                    self.stretch += DT * slip;
                } else {
                    self.stretch = force / KS;
                }
            } else {
                self.stretch = 0.0;
                self.sticking = false;
            }
            // the scales cannot stand up any further than they do at about 0.7 N
            self.rub = p.rub * (n0 / p.weight).min(0.7) * scale * (v - (vh + force / zz)).abs() / (v.abs() + 0.02);
            let dv = force / zz;
            self.at = (self.at + 1) & (DELAY - 1);
            self.left[self.at] = back_n + dv;
            self.right[self.at] = back_b + dv;
            for (n, from) in self.neighbours.iter_mut().zip(from_others) {
                n.leave(self.at, vb, from, [bridge, nut]);
            }
            if k % OVERSAMPLE == OVERSAMPLE - 1 {
                let i = k / OVERSAMPLE;
                for (ear, path) in self.ears.iter_mut().enumerate() {
                    let y = path.run(acc[ear] / OVERSAMPLE as f64, p.f_holes, p.open_strings, ear == 1);
                    out[i][ear] = (p.gain * y) as f32;
                }
                if let Some(room) = &mut self.room {
                    let late = room.run(0.5 * (out[i][0] + out[i][1]));
                    out[i][0] += late[0];
                    out[i][1] += late[1];
                }
                acc = [0.0; 2];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every resonance of the violin, struck once, against the same one in `f64`.
    #[test]
    fn single_precision_keeps_every_resonance_in_tune() {
        let preset = ViolinPreset::golden();
        let mut violin = Violin::new(&preset, 1);
        let steps = 24_000;
        let (mut off, mut all) = (vec![0.0f64; preset.modes.len()], vec![0.0f64; preset.modes.len()]);
        let mut state = vec![[0.0f64; 2]; preset.modes.len()];
        for i in 0..steps {
            let x = if i == 0 { 1.0 } else { 0.0 };
            for l in &mut violin.lanes {
                l.step(F32x16::splat(x as f32), F32x16::splat(0.0));
            }
            for (k, (&[f, q, y, _], s)) in preset.modes.iter().zip(&mut state).enumerate() {
                let w = 2.0 * core::f64::consts::PI * f / FS;
                let al = w.sin() / (2.0 * q);
                let b = y * al / (1.0 + al) * x;
                let out = b + s[0];
                *s = [s[1] + 2.0 * w.cos() / (1.0 + al) * out, -b - (1.0 - al) / (1.0 + al) * out];
                off[k] += (out - f64::from(violin.lanes[k / 16].y1[k % 16])).powi(2);
                all[k] += out * out;
            }
        }
        for (k, (o, a)) in off.iter().zip(&all).enumerate() {
            let share = (o / a).sqrt();
            assert!(share < 1e-3, "{:.0} Hz differs by {share:.1e}", preset.modes[k][0]);
        }
    }

    #[test]
    fn what_has_died_away_is_zero_and_the_rest_stays() {
        let mut violin = Violin::new(&ViolinPreset::golden(), 1);
        let l = &mut violin.lanes[0];
        l.s1 = [1e-30; 16];
        l.t2 = [-1e-40; 16];
        l.s2 = [-1e-9; 16];
        l.settle();
        assert_eq!((l.s1, l.t2, l.s2), ([0.0; 16], [0.0; 16], [-1e-9; 16]));
    }
}
