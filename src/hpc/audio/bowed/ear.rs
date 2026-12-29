//! The inner ear: gammatone places, and what a player notices about a note.

use super::engine::SAMPLE_RATE;
use super::phrase::Phrase;

const FS: f64 = SAMPLE_RATE as f64;

/// What was heard of one note. Nothing in here comes from the score's intention,
/// only from sound (the written pitch tells the ear where to listen).
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::HeardNote;
///
/// // `cents` means something only where a pitch was found
/// let nothing = HeardNote::default();
/// assert_eq!((nothing.pitched, nothing.cents), (false, 0.0));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HeardNote {
    /// Whether a pitch was found near the written one. If not, `cents` is 0 without
    /// meaning "in tune", and the player learns nothing from this note.
    pub pitched: bool,
    /// Heard pitch minus written pitch, in cents.
    pub cents: f32,
    /// Loudness over all places of the inner ear, in arbitrary log units.
    pub loudness: f32,
    /// How much of the ear fires in step with the string (0..1).
    pub regular: f32,
    /// Share of loudness at the places of the ground tone and first overtone.
    pub ground: f32,
    /// Loudness-weighted mean place, in octaves above 100 Hz.
    pub bright: f32,
    /// How much the sound already repeats after a half, a third or a quarter of a
    /// period: 0 is a full tone, near 1 the string slips several times and has lost
    /// its ground.
    pub hollow: f32,
    /// Sound above 2 kHz that does not repeat with the string, relative to the note.
    pub rough: f32,
}

impl HeardNote {
    /// How full the tone is: the ear fires together, the ground tone carries, and
    /// the string has not jumped into the octave.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::HeardNote;
    ///
    /// let full = HeardNote { regular: 0.8, ground: 0.4, ..HeardNote::default() };
    /// let split = HeardNote { hollow: 0.9, ..full };
    /// assert!(full.fullness() > split.fullness());
    /// ```
    pub fn fullness(&self) -> f32 {
        self.regular + 0.25 * self.ground - 0.5 * self.hollow
    }
}

/// Felt qualities that can be read off a sound, each from about -1 to 1.
///
/// Zero is the player's own neutral performance of the same notes. The names
/// follow the axes of the musical qualia vectors; axes such as grief or hope
/// have no measurable counterpart in a single tone and are left out on purpose.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::Qualia;
///
/// let glowing = Qualia { warmth: 0.8, edge: -0.3, ..Qualia::default() };
/// assert!(glowing.warmth > glowing.brightness);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Qualia {
    /// Energy: how loud and driven.
    pub arousal: f32,
    /// Weight of the ground tones.
    pub warmth: f32,
    /// Weight of the high places.
    pub brightness: f32,
    /// How cleanly the string speaks.
    pub clarity: f32,
    /// Rosin, friction, bite.
    pub edge: f32,
}

impl Qualia {
    /// Pick the playable axes out of a 17-axis musical qualia vector, in the order
    /// valence, arousal, dominance, warmth, brightness, tension, clarity, social,
    /// nostalgia, sacredness, desire, grief, awe, shame, hope, edge, resolution hunger.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::Qualia;
    ///
    /// let mut axes = [0.0; 17];
    /// axes[3] = 0.7; // warmth
    /// assert_eq!(Qualia::from_axes17(&axes).warmth, 0.7);
    /// ```
    pub fn from_axes17(v: &[f32; 17]) -> Self {
        Qualia {
            arousal: v[1],
            warmth: v[3],
            brightness: v[4],
            clarity: v[6],
            edge: v[15],
        }
    }

    /// The five axes as an array: arousal, warmth, brightness, clarity, edge.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::Qualia;
    ///
    /// let q = Qualia { arousal: 0.5, edge: -0.2, ..Qualia::default() };
    /// assert_eq!(q.to_array(), [0.5, 0.0, 0.0, 0.0, -0.2]);
    /// ```
    pub fn to_array(self) -> [f32; 5] {
        [self.arousal, self.warmth, self.brightness, self.clarity, self.edge]
    }

    /// Inverse of [`to_array`](Self::to_array).
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::Qualia;
    ///
    /// let axes = [0.1, 0.2, 0.3, 0.4, 0.5];
    /// assert_eq!(Qualia::from_array(axes).to_array(), axes);
    /// ```
    pub fn from_array(a: [f32; 5]) -> Self {
        Qualia {
            arousal: a[0],
            warmth: a[1],
            brightness: a[2],
            clarity: a[3],
            edge: a[4],
        }
    }

    /// Straight-line distance between two feelings.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::Qualia;
    ///
    /// let far = Qualia { warmth: 0.6, clarity: 0.8, ..Qualia::default() };
    /// assert!((far.distance(Qualia::default()) - 1.0).abs() < 1e-6);
    /// ```
    pub fn distance(self, other: Self) -> f32 {
        self.to_array()
            .iter()
            .zip(other.to_array())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt()
    }
}

/// One place on the basilar membrane: fourth-order gammatone, shifted to zero.
fn place(x: &[f64], f: f64) -> Vec<f64> {
    let w = 2.0 * core::f64::consts::PI * f / FS;
    let p = (-2.0 * core::f64::consts::PI * 1.019 * 24.7 * (4.37 * f / 1000.0 + 1.0) / FS).exp();
    let (ds, dc) = w.sin_cos();
    let (mut c, mut s) = (1.0f64, 0.0f64);
    let mut st = [[0.0f64; 2]; 4];
    x.iter()
        .map(|&v| {
            let mut z = [v * c, -v * s];
            for q in &mut st {
                q[0] = (1.0 - p) * z[0] + p * q[0];
                q[1] = (1.0 - p) * z[1] + p * q[1];
                z = *q;
            }
            let y = 2.0 * (z[0] * c - z[1] * s);
            (c, s) = (c * dc - s * ds, s * dc + c * ds);
            y.max(0.0)
        })
        .collect()
}

/// Normalised repetition of `x` at a lag of `d` samples (may be fractional).
fn repeat(x: &[f64], d: f64) -> f64 {
    let (i, u) = (d as usize, d.fract());
    let n = x.len().saturating_sub(i + 1);
    let (mut ab, mut aa, mut bb) = (0.0, 1e-18, 1e-18);
    for (a, w) in x[..n].iter().zip(x[i..].windows(2)) {
        let b = w[0] * (1.0 - u) + w[1] * u;
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    ab / (aa * bb).sqrt()
}

/// Heard pitch near `hz`, in cents off, from the time pattern over several periods.
pub(crate) fn pitch_cents(x: &[f64], hz: f64, reach: f64) -> Option<f64> {
    let period = FS / hz;
    let many = ((x.len() as f64 * 0.45 / period) as usize).clamp(1, 8) as f64;
    // a wide first look at one or two periods, then a fine look over many
    let (mut at, mut span, mut best) = (0.0f64, reach, f64::MIN);
    for (n, step) in [(many.min(2.0), 8.0), (many, 2.0), (many, 0.5)] {
        let center = at;
        let mut c = center - span;
        best = f64::MIN;
        while c <= center + span {
            let d = n * period * 2f64.powf(-c / 1200.0);
            if (d as usize) + 8 < x.len() {
                let r = repeat(x, d);
                if r > best {
                    (best, at) = (r, c);
                }
            }
            c += step;
        }
        span = if step > 4.0 { 16.0 } else { 3.0 };
    }
    (best > 0.35).then_some(at)
}

/// The listening half of the player.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::Ear;
///
/// let tone: Vec<f32> = (0..9600)
///     .map(|i| (1..6).map(|h| (i as f32 * h as f32 * 0.05787).sin() / h as f32).sum::<f32>() * 0.1)
///     .collect(); // 442.1 Hz
/// let heard = Ear::new().note(&tone, 440.0);
/// assert!((heard.cents - 8.2).abs() < 1.5);
/// ```
#[derive(Clone, Debug)]
pub struct Ear {
    places: Vec<f64>,
}

impl Default for Ear {
    fn default() -> Self {
        Self::new()
    }
}

impl Ear {
    /// Eighteen places from 180 Hz to 7 kHz.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::Ear;
    ///
    /// let heard = Ear::new().note(&[0.0; 100], 440.0); // too short to judge
    /// assert!(!heard.pitched);
    /// ```
    pub fn new() -> Self {
        let n = 18;
        Ear {
            places: (0..n)
                .map(|i| 180.0 * (7000.0f64 / 180.0).powf(i as f64 / (n - 1) as f64))
                .collect(),
        }
    }

    /// Listen to one sounding note whose written pitch is `hz`.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::Ear;
    ///
    /// // silence has no pitch, which is not the same as being in tune
    /// assert!(!Ear::new().note(&[0.0; 9600], 440.0).pitched);
    /// ```
    pub fn note(&self, sound: &[f32], hz: f32) -> HeardNote {
        let hz = hz as f64;
        let mean = sound.iter().map(|&v| v as f64).sum::<f64>() / sound.len().max(1) as f64;
        let x: Vec<f64> = sound.iter().map(|&v| v as f64 - mean).collect();
        let period = FS / hz;
        if (x.len() as f64) < 4.0 * period {
            return HeardNote::default();
        }
        let found = pitch_cents(&x, hz, 80.0);
        let cents = found.unwrap_or(0.0);
        let lag = period * 2f64.powf(-cents / 1200.0);
        let skip = x.len() / 5;
        let (mut total, mut ground, mut center, mut sync) = (1e-12, 0.0, 0.0, 0.0);
        for &f in &self.places {
            let y = &place(&x, f)[skip..];
            let e = (y.iter().map(|v| v * v).sum::<f64>() / y.len() as f64).powf(0.3);
            let z: Vec<f64> = y.iter().map(|v| v.sqrt()).collect();
            let m = z.iter().sum::<f64>() / z.len() as f64;
            let z: Vec<f64> = z.iter().map(|v| v - m).collect();
            total += e;
            center += e * (f / 100.0).log2();
            sync += e * repeat(&z, lag);
            if f < 2.6 * hz {
                ground += e;
            }
        }
        // friction: above 2 kHz, whatever does not come back one period later
        let k = 1.0 - (-2.0 * core::f64::consts::PI * 2000.0 / FS).exp();
        let (mut a, mut b) = (0.0, 0.0);
        let high: Vec<f64> = x
            .iter()
            .map(|&v| {
                a += k * (v - a);
                b += k * (v - a - b);
                v - a - b
            })
            .collect();
        let r = repeat(&high, lag).clamp(-1.0, 1.0);
        let power = |s: &[f64]| s.iter().map(|v| v * v).sum::<f64>() / s.len() as f64;
        HeardNote {
            pitched: found.is_some(),
            cents: cents as f32,
            loudness: (10.0 * total.log2()) as f32,
            regular: (sync / total) as f32,
            ground: (ground / total) as f32,
            bright: (center / total) as f32,
            hollow: [2.0, 3.0, 4.0]
                .map(|k| repeat(&x, lag / k))
                .into_iter()
                .fold(0.0, f64::max) as f32,
            rough: ((1.0 - r) * power(&high) / (power(&x) + 1e-18)).sqrt() as f32,
        }
    }

    /// Listen to every note of a performance. `starts[i]` is when note `i` begins
    /// in the recording, in seconds.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// let take = player.play(&phrase);
    /// let heard = player.listen(&phrase, &take);
    /// assert!(heard[0].pitched && heard[0].cents.abs() < 60.0);
    /// ```
    pub fn phrase(&self, sound: &[f32], phrase: &Phrase, starts: &[f32]) -> Vec<HeardNote> {
        phrase
            .notes
            .iter()
            .zip(starts)
            .map(|(n, &t)| {
                let len = n.length.min(0.9);
                // skip the consonant; short strokes are over early
                let sounding = match n.articulation {
                    super::Articulation::Staccato | super::Articulation::Martele => 0.5,
                    super::Articulation::Spiccato => 0.8,
                    _ => 0.93,
                };
                let a = ((t + len * 0.30 * sounding) * FS as f32) as usize;
                let b = ((t + len * sounding) * FS as f32) as usize;
                let b = b.min(sound.len());
                self.note(&sound[a.min(b)..b], n.hz())
            })
            .collect()
    }
}
