//! The player: a hand with habits, an ear, and a memory of what it just heard.

use super::ear::{pitch_cents, Ear, HeardNote, Qualia};
use super::engine::{Biquad, BowFrame, Violin, ViolinPreset, FRAME, SAMPLE_RATE};
use super::motion::{Drift, Goal, Limb};
use super::phrase::{Articulation, Note, Phrase};
use super::rng::Rng;

/// Silence before the first note, in seconds.
const LEAD: f32 = 0.25;
/// Ringing after the last note, in seconds.
const TAIL: f32 = 0.9;
/// Loudness units (see [`HeardNote::loudness`]) per natural log of bow speed.
const LOUD_PER_SPEED: f32 = 7.6;
/// Mean result of [`Player::feel_out_string`] for two players with the confident
/// hand on the golden violin with 0.82 of its rosin: `[midi, pull, weight]`.
///
/// The weight is half of what the ear asked for at a medium loudness: the full
/// change left soft notes in whole phrases without a proper grip.
const BY_EAR: [[f32; 3]; 9] = [
    [55.0, -0.01, 0.00],
    [59.0, -0.02, 0.00],
    [63.0, -0.01, 0.00],
    [67.0, 0.01, -0.01],
    [71.0, 0.00, -0.04],
    [75.0, -0.03, -0.14],
    [79.0, -0.04, -0.32],
    [83.0, -0.04, -0.43],
    [87.0, -0.02, -0.47],
];
/// Extra weight of short strokes. A string pulled fast under a light bow jumps an
/// octave up; at 1.8 times the weight of a singing stroke it no longer does.
const SHORT: f64 = 1.8;
/// Extra weight of hammered strokes.
const HAMMER: f64 = 2.0;
/// Usable length of bow hair in metres.
const BOW: f64 = 0.62;

/// What the hand knows about one note of the phrase it is working on.
///
/// `cents` and `speed` are corrections remembered from listening; the rest is
/// skill found by practice. Values are natural logs except `cents` and `contact`.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{NoteMemory, Player, ViolinPreset};
///
/// let mut player = Player::new(ViolinPreset::golden(), 7);
/// player.hand = NoteMemory { weight: 0.2, ..NoteMemory::default() };
/// assert_eq!(player.hand.weight, 0.2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoteMemory {
    /// Finger correction in cents.
    pub cents: f32,
    /// Bow speed correction.
    pub speed: f32,
    /// Learned pull (bow speed).
    pub pull: f32,
    /// Learned weight on the string.
    pub weight: f32,
    /// Learned shift of the contact point (positive is away from the bridge).
    pub contact: f32,
    /// Learned strength of the consonant.
    pub bite: f32,
    /// Drive of the arm, from 0 (careful, the bow is set and then drawn) to 1 (the
    /// arm is already moving, every stroke opens up, and loudness reaches from
    /// whisper to full force).
    pub verve: f32,
}

impl NoteMemory {
    /// A heavy arm: about 2 N at a medium bow, enough for the string to slip once
    /// per period on most notes. Darker and denser than the default hand.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::NoteMemory;
    ///
    /// assert!(NoteMemory::full_tone().weight > NoteMemory::default().weight);
    /// ```
    pub fn full_tone() -> Self {
        NoteMemory {
            weight: 0.80,
            bite: 0.0,
            ..Self::default()
        }
    }

    /// The hand between the light one, which whistles without body, and the heavy one,
    /// which scrapes. `lean` 0 is the light hand, 1 the full one; about 0.4 comes
    /// closest to the recording that was liked best.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::NoteMemory;
    ///
    /// let hand = NoteMemory::between(0.4);
    /// assert!(hand.weight > NoteMemory::default().weight);
    /// assert!(hand.weight < NoteMemory::full_tone().weight);
    /// ```
    pub fn between(lean: f32) -> Self {
        let (light, full) = (Self::default(), Self::full_tone());
        let t = lean.clamp(0.0, 1.0);
        NoteMemory {
            weight: light.weight + (full.weight - light.weight) * t,
            bite: light.bite + (full.bite - light.bite) * t,
            ..light
        }
    }
}

impl NoteMemory {
    /// A self-assured arm: more bow, weight to match, quick turns, strokes that
    /// open. The combination was searched for the attack that speaks at once.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::NoteMemory;
    ///
    /// assert!(NoteMemory::confident().verve > NoteMemory::default().verve);
    /// ```
    pub fn confident() -> Self {
        NoteMemory {
            pull: 0.48,
            weight: 1.10,
            contact: -0.005,
            bite: -0.45,
            verve: 1.0,
            ..Self::default()
        }
    }
}

impl Default for NoteMemory {
    /// The light hand of the approved recordings: about 0.6 N at a medium bow. The
    /// string mostly slips two or more times per period, an airy surface tone.
    fn default() -> Self {
        NoteMemory {
            cents: 0.0,
            speed: 0.0,
            pull: 0.06,
            weight: -0.40,
            contact: 0.01,
            bite: -0.28,
            verve: 0.0,
        }
    }
}

/// How the hand finds the right pressure for a string.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Grip, Player, ViolinPreset};
///
/// let mut player = Player::new(ViolinPreset::golden(), 7);
/// player.grip = Grip::Yield { flow: 0.36, push: 2.0 };
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Grip {
    /// A set arm weight, the same for every string.
    Weight,
    /// Pressure measured against the point where this string starts to flow, like
    /// ketchup: push until it gives, then ease off at once.
    ///
    /// The measure is shear times friction over pull,
    /// `force * (sticking - sliding friction) * contact / (2 * string * speed)`.
    /// On this violin a string changes from several slips per period to one between
    /// about 0.2 and 0.35, whatever its pitch and weight.
    Yield {
        /// Where the measure settles once the string flows.
        flow: f32,
        /// How much more is pressed until it gives, as a factor.
        push: f32,
    },
}

/// How the arm adapts to the sounding length of the string.
///
/// A shorter string answers a lighter arm: at the same weight it scrapes. The
/// curve is found by ear with [`Player::feel_out_string`]; pitches in between are
/// interpolated, and outside the ends hold.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::ArmCurve;
///
/// let (_, low) = ArmCurve::by_ear().at(57.0);
/// let (_, high) = ArmCurve::by_ear().at(83.0);
/// assert!(high < low); // less weight on the short string
/// assert_eq!(ArmCurve::default().at(83.0), (0.0, 0.0));
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArmCurve {
    /// `[midi, pull, weight]`, sorted by pitch; the last two are natural logs added
    /// to the hand.
    pub points: Vec<[f32; 3]>,
}

impl ArmCurve {
    /// The curve the confident hand found on the golden violin.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::ArmCurve;
    ///
    /// assert!(!ArmCurve::by_ear().points.is_empty());
    /// ```
    pub fn by_ear() -> Self {
        ArmCurve {
            points: BY_EAR.to_vec(),
        }
    }

    /// Change of pull and weight at a pitch.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::ArmCurve;
    ///
    /// let arm = ArmCurve { points: vec![[60.0, 0.0, 0.0], [70.0, 0.2, -0.4]] };
    /// let (pull, weight) = arm.at(65.0);
    /// assert!((pull - 0.1).abs() < 1e-6 && (weight + 0.2).abs() < 1e-6);
    /// ```
    pub fn at(&self, midi: f32) -> (f32, f32) {
        let (Some(first), Some(last)) = (self.points.first(), self.points.last()) else {
            return (0.0, 0.0);
        };
        let m = midi.clamp(first[0], last[0]);
        for w in self.points.windows(2) {
            if m <= w[1][0] {
                let u = (m - w[0][0]) / (w[1][0] - w[0][0]).max(1e-6);
                return (w[0][1] + u * (w[1][1] - w[0][1]), w[0][2] + u * (w[1][2] - w[0][2]));
            }
        }
        (last[1], last[2])
    }
}

/// The bearing of the whole hand, each lever from -1 to 1.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::Bearing;
///
/// let bold = Bearing { weight: 0.5, bite: 0.4, ..Bearing::default() };
/// assert_eq!((bold.speed, bold.weight), (0.0, 0.5));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bearing {
    /// Slower or faster bow.
    pub speed: f32,
    /// Lighter or heavier arm.
    pub weight: f32,
    /// Towards the bridge (-1) or the fingerboard (1).
    pub contact: f32,
    /// Softer or harder consonants.
    pub bite: f32,
}

impl Bearing {
    fn to_array(self) -> [f32; 4] {
        [self.speed, self.weight, self.contact, self.bite]
    }

    fn from_array(a: [f32; 4]) -> Self {
        let c = |v: f32| v.clamp(-1.0, 1.0);
        Bearing {
            speed: c(a[0]),
            weight: c(a[1]),
            contact: c(a[2]),
            bite: c(a[3]),
        }
    }
}

/// A finished performance.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
///
/// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
/// let mut player = Player::new(ViolinPreset::golden(), 7);
/// let take = player.play(&phrase);
/// assert_eq!((take.starts.len(), take.slips.len()), (1, 1));
/// ```
#[derive(Clone, Debug)]
pub struct Performance {
    /// Stereo samples at [`SAMPLE_RATE`].
    pub audio: Vec<[f32; 2]>,
    /// When each note of the phrase begins in the recording, in seconds.
    pub starts: Vec<f32>,
    /// How often the string slipped per period of each note, leaving out the first
    /// 60 ms. One is a full tone; two or more is a bow too light for its speed.
    pub slips: Vec<f32>,
}

impl Performance {
    /// Both ears together.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// let take = player.play(&phrase);
    /// assert_eq!(take.mono().len(), take.audio.len());
    /// ```
    pub fn mono(&self) -> Vec<f32> {
        self.audio.iter().map(|s| 0.5 * (s[0] + s[1])).collect()
    }

    /// A 16-bit stereo WAV file. A take that is too loud for it is turned down as a
    /// whole, never clipped.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// assert!(player.play(&phrase).to_wav().starts_with(b"RIFF"));
    /// ```
    pub fn to_wav(&self) -> Vec<u8> {
        let data = (self.audio.len() * 4) as u32;
        let peak = self
            .audio
            .iter()
            .flatten()
            .fold(0.0f32, |a, v| a.max(v.abs()));
        let scale = 32767.0 * (0.95 / peak.max(1e-9)).min(1.0);
        let mut w = Vec::with_capacity(44 + data as usize);
        w.extend_from_slice(b"RIFF");
        w.extend_from_slice(&(36 + data).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        w.extend_from_slice(&16u32.to_le_bytes());
        w.extend_from_slice(&1u16.to_le_bytes());
        w.extend_from_slice(&2u16.to_le_bytes());
        w.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        w.extend_from_slice(&(SAMPLE_RATE * 4).to_le_bytes());
        w.extend_from_slice(&4u16.to_le_bytes());
        w.extend_from_slice(&16u16.to_le_bytes());
        w.extend_from_slice(b"data");
        w.extend_from_slice(&data.to_le_bytes());
        for v in self.audio.iter().flatten() {
            w.extend_from_slice(&((v * scale) as i16).to_le_bytes());
        }
        w
    }
}

/// How far one step of learning got.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
///
/// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
/// let mut player = Player::new(ViolinPreset::golden(), 7);
/// let first = player.rehearse(&phrase, 1)[0];
/// assert!(first.cents >= 0.0 && first.loudness >= 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reflection {
    /// Mean distance from the imagined pitch, in cents.
    pub cents: f32,
    /// Mean distance from the imagined loudness balance.
    pub loudness: f32,
}

/// Result of [`Player::feel`].
///
/// # Example
///
/// ```no_run
/// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, Qualia, ViolinPreset};
///
/// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
/// let mut player = Player::new(ViolinPreset::golden(), 7);
/// let aim = Qualia { arousal: 0.6, ..Qualia::default() };
/// let feeling = player.feel(&phrase, aim, 2, 4);
/// if feeling.reach.arousal < 3.0 {
///     println!("this hand cannot make that difference heard");
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Feeling {
    /// The bearing the hand settled on.
    pub bearing: Bearing,
    /// What was heard at the end.
    pub heard: Qualia,
    /// Closest distance to the wanted feeling so far: neutral playing first, then
    /// after each round of steering.
    pub distance: Vec<f32>,
    /// How far each axis can be moved by this hand on this phrase, as a multiple
    /// of the scatter between takes. Below about 3 the wish cannot be heard, and
    /// the player leaves that axis alone.
    pub reach: Qualia,
}

/// A violinist who listens to himself.
///
/// The hand has fixed habits (some fingers always a little flat, some strokes
/// always a little loud) and fresh unsteadiness in every take. It may only use
/// what it hears to correct them.
///
/// # Example
///
/// ```no_run
/// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, Qualia, ViolinPreset};
///
/// let phrase = Phrase::new(100.0)
///     .notes(&[(57.0, 0.5), (60.0, 0.5), (64.0, 0.5)], Articulation::Detache)
///     .note(69.0, 2.0, Articulation::Legato);
/// let mut player = Player::new(ViolinPreset::golden(), 107);
/// player.rehearse(&phrase, 2);                       // play, listen, remember
/// player.feel(&phrase, Qualia { warmth: 0.8, ..Default::default() }, 3, 3);
/// let take = player.play(&phrase);
/// std::fs::write("phrase.wav", take.to_wav()).unwrap();
/// ```
#[derive(Clone, Debug)]
pub struct Player {
    /// The instrument in hand.
    pub preset: ViolinPreset,
    /// Correct the finger while a long note is sounding.
    pub attentive: bool,
    /// Bearing of the whole hand.
    pub bearing: Bearing,
    /// How this hand plays a note it has not worked on yet.
    pub hand: NoteMemory,
    /// How it adapts to the length of the string.
    pub arm: ArmCurve,
    /// How it finds the right pressure.
    pub grip: Grip,
    /// What is known about each note of the phrase practised last. It is used for
    /// that phrase only, whatever its dynamics; any other is played with `hand`.
    /// A memory set from outside applies to whatever is played next.
    pub memory: Vec<NoteMemory>,
    learned: Option<u64>,
    seed: u64,
    take: u64,
    steady: bool,
    ear: Ear,
}

/// Wave impedance of the string a note is played on in first position. Rounded
/// values of the usual order for G, D, A and E strings, not a measured set.
fn string_weight(midi: f32) -> f64 {
    match midi {
        m if m < 62.0 => 0.37,
        m if m < 69.0 => 0.34,
        m if m < 76.0 => 0.30,
        _ => 0.25,
    }
}

fn goal(at: f64, value: f64, rise: f64) -> Goal {
    Goal { at, value, rise }
}

impl Player {
    /// A player with the habits belonging to `seed`.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{NoteMemory, Player, ViolinPreset};
    ///
    /// let player = Player::new(ViolinPreset::golden(), 7);
    /// assert_eq!(player.hand, NoteMemory::default());
    /// ```
    pub fn new(preset: ViolinPreset, seed: u64) -> Self {
        Player {
            preset,
            attentive: true,
            bearing: Bearing::default(),
            hand: NoteMemory::default(),
            arm: ArmCurve::default(),
            grip: Grip::Weight,
            memory: Vec::new(),
            learned: None,
            seed,
            take: 0,
            steady: false,
            ear: Ear::new(),
        }
    }

    /// A self-assured player: [`NoteMemory::confident`] with an arm that knows the
    /// length of the string.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Grip, Player, ViolinPreset};
    ///
    /// let player = Player::confident(ViolinPreset::golden(), 7);
    /// assert!(matches!(player.grip, Grip::Yield { .. }));
    /// ```
    pub fn confident(preset: ViolinPreset, seed: u64) -> Self {
        Player {
            hand: NoteMemory {
                weight: 0.0,
                contact: 0.02,
                ..NoteMemory::confident()
            },
            // the light upper strings need a longer bow to be heard as loud
            arm: ArmCurve {
                points: vec![[69.0, 0.0, 0.0], [79.0, 0.25, 0.0]],
            },
            grip: Grip::Yield { flow: 0.36, push: 2.0 },
            ..Self::new(preset, seed)
        }
    }

    /// Feel out the string from low to high and learn how much pull and weight each
    /// length wants.
    ///
    /// On every length the player tries several ways of drawing the bow, hears each
    /// `takes` times through the inner ear, and feels in the hand whether the string
    /// catches once per period. A way that is not clearly better than the present
    /// one is not taken up.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ndarray::hpc::audio::bowed::{Player, ViolinPreset};
    ///
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// let arm = player.feel_out_string(3); // several hundred short takes
    /// assert_eq!(arm.points.len(), 9);
    /// ```
    pub fn feel_out_string(&mut self, takes: usize) -> &ArmCurve {
        let takes = takes.max(3) as u64;
        let base = Player {
            attentive: false,
            memory: Vec::new(),
            arm: ArmCurve::default(),
            ..self.clone()
        };
        let mut ways = vec![[0.0f32, 0.0]];
        for pull in [-0.25f32, 0.0, 0.25] {
            for weight in [-1.0f32, -0.66, -0.33, 0.0] {
                if pull != 0.0 || weight != 0.0 {
                    ways.push([pull, weight]);
                }
            }
        }
        let mut found: Vec<[f32; 3]> = Vec::new();
        for step in 0..9 {
            let midi = 55.0 + 4.0 * step as f32;
            let notes = [(midi, 0.16), (midi, 0.16), (midi, 0.16), (midi, 0.45)];
            let phrase = Phrase::new(60.0)
                .dynamic(0.58)
                .notes(&notes, Articulation::Detache);
            let hands: Vec<Player> = ways
                .iter()
                .map(|w| Player {
                    arm: ArmCurve {
                        points: vec![[midi, w[0], w[1]]],
                    },
                    ..base.clone()
                })
                .collect();
            let mut score = vec![Vec::with_capacity(takes as usize); hands.len()];
            for t in 0..takes {
                self.take += 1;
                let take = self.take + t;
                std::thread::scope(|s| {
                    let jobs: Vec<_> = hands
                        .iter()
                        .map(|h| {
                            let phrase = &phrase;
                            s.spawn(move || {
                                let p = h.perform(phrase, take);
                                let heard = h.listen(phrase, &p);
                                let n = heard.len() as f32;
                                let ear = heard.iter().map(|x| x.fullness() - x.rough).sum::<f32>() / n;
                                let catches = p.slips.iter().filter(|x| (**x - 1.0).abs() < 0.15).count();
                                ear + 0.15 * catches as f32 / n
                            })
                        })
                        .collect();
                    for (v, j) in score.iter_mut().zip(jobs) {
                        v.push(j.join().unwrap_or(0.0));
                    }
                });
            }
            // gain over the present way, take by take
            let mut gains: Vec<(f32, f32, [f32; 2])> = (1..ways.len())
                .map(|k| {
                    let d: Vec<f32> = score[k].iter().zip(&score[0]).map(|(a, b)| a - b).collect();
                    let n = d.len() as f32;
                    let mean = d.iter().sum::<f32>() / n;
                    let var = d.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / (n - 1.0);
                    (mean, (var / n).sqrt(), ways[k])
                })
                .collect();
            gains.sort_by(|a, b| b.0.total_cmp(&a.0));
            // the three best together say more than the single best
            let good: Vec<_> = gains.iter().take(3).filter(|g| g.0 > 2.5 * g.1).collect();
            let share = |i: usize| good.iter().map(|g| g.2[i]).sum::<f32>() / 3.0;
            found.push([midi, share(0), share(1)]);
        }
        // neighbouring lengths cannot differ much
        let smooth = |k: usize, i: usize| {
            let (a, b) = (found[k.saturating_sub(1)][i], found[(k + 1).min(found.len() - 1)][i]);
            0.25 * a + 0.5 * found[k][i] + 0.25 * b
        };
        self.arm = ArmCurve {
            points: (0..found.len())
                .map(|k| [found[k][0], smooth(k, 1), smooth(k, 2)])
                .collect(),
        };
        &self.arm
    }

    /// Fixed habit of this hand for a pitch: cents and log bow speed.
    fn habit(&self, midi: f32) -> (f64, f64) {
        if self.steady {
            return (0.0, 0.0);
        }
        let key = (midi * 2.0).round() as i64 as u64;
        let (a, b) = Rng::new(self.seed ^ key.wrapping_mul(0xA076_1D64_78BD_642F)).normal_pair();
        (13.0 * a, 0.14 * b)
    }

    /// The memory, if it belongs to this phrase.
    fn known(&self, phrase: &Phrase) -> &[NoteMemory] {
        match self.learned {
            Some(id) if id != tune(phrase) => &[],
            _ => &self.memory,
        }
    }

    /// Turn to a phrase: what was learned for another one is put aside.
    fn turn_to(&mut self, phrase: &Phrase) {
        if self.known(phrase).is_empty() {
            self.memory.clear();
        }
        self.memory.resize(phrase.notes.len(), self.hand);
        self.learned = Some(tune(phrase));
    }

    /// Play the phrase once. Every call is a new take.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// // no two takes are alike
    /// assert_ne!(player.play(&phrase).audio, player.play(&phrase).audio);
    /// ```
    pub fn play(&mut self, phrase: &Phrase) -> Performance {
        self.take += 1;
        self.perform(phrase, self.take)
    }

    /// Play the phrase `takes` times, listen to each and keep the best one.
    ///
    /// How the hair happens to catch changes the voice of the wood between 1 and
    /// 2 kHz by several dB from take to take, even with the same movement. Kept is
    /// the take with most of that voice and the steadiest tone, each measured
    /// against the spread of the takes. Returns the take and its place in the row.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// let (take, chosen) = player.record(&phrase, 3);
    /// assert!(chosen < 3);
    /// assert_eq!(take.starts.len(), 1);
    /// ```
    pub fn record(&mut self, phrase: &Phrase, takes: usize) -> (Performance, usize) {
        let mut row: Vec<Performance> = (0..takes.max(1)).map(|_| self.play(phrase)).collect();
        let voice: Vec<f64> = row.iter().map(voice_of_the_wood).collect();
        let steady: Vec<f64> = row
            .iter()
            .map(|t| {
                let heard = self.listen(phrase, t);
                heard.iter().map(|h| h.regular as f64).sum::<f64>() / heard.len().max(1) as f64
            })
            .collect();
        let (voice, steady) = (standing(&voice), standing(&steady));
        let best = (0..row.len())
            .max_by(|&a, &b| (voice[a] + steady[a]).total_cmp(&(voice[b] + steady[b])))
            .unwrap_or(0);
        (row.swap_remove(best), best)
    }

    fn perform(&self, phrase: &Phrase, take: u64) -> Performance {
        let known = self.known(phrase);
        let mut rng = Rng::new(self.seed.rotate_left(32) ^ take);
        let hush = if self.steady { 0.0 } else { 1.0 };
        let bear = self.bearing;
        let (mut finger, mut speed, mut force, mut place, mut swing) = (vec![], vec![], vec![], vec![], vec![]);
        let mut starts = Vec::with_capacity(phrase.notes.len());
        // planned bow speed of each note in m/s, and when a new stroke begins
        let (mut paces, mut strokes) = (Vec::with_capacity(phrase.notes.len()), Vec::new());
        let mut dir = -1.0f64;
        let mut used = 0.0f64; // metres of bow spent in the current stroke
        let mut before: Option<&Note> = None;
        for (i, n) in phrase.notes.iter().enumerate() {
            let m = known.get(i).copied().unwrap_or(self.hand);
            let (hc, hv) = self.habit(n.midi);
            let (jc, jv) = rng.normal_pair();
            let s = (LEAD + n.start) as f64 + hush * 0.005 * rng.normal();
            starts.push(s as f32);
            let len = n.length as f64;
            let after = phrase.notes.get(i + 1);
            let joined = before.is_some_and(|b| n.start - (b.start + b.length) < 0.03);
            let leads_on = after.is_some_and(|a| a.start - (n.start + n.length) < 0.03);
            // finger
            let cents = hc + hush * 5.0 * jc + m.cents as f64;
            let pitch = (n.hz() as f64).log2() + cents / 1200.0;
            // the finger drops while the bow turns; any earlier or slower and the string,
            // still ringing, would glide along with it
            finger.push(goal(s - 0.004, pitch, 0.003));
            // arm: 1.0 of `a` is 0.90 m/s
            let verve = m.verve.clamp(0.0, 1.0) as f64;
            let (length_pull, length_weight) = self.arm.at(n.midi);
            let own =
                (hv + hush * 0.05 * jv + (m.speed + m.pull + length_pull) as f64 + 0.30 * bear.speed as f64).exp();
            let wish = |dynamic: f32| {
                let d = dynamic as f64;
                // careful: a narrow, even range; with verve about 20 dB from pp to ff
                (0.20 + 0.60 * d) * (1.0 - verve) + 0.5 * (2.3 * (d - 0.5)).exp() * verve
            };
            let a = wish(n.dynamic) * own;
            let steady = 0.6 * 0.5f64.powf(0.8) + 0.4 * a.powf(0.8);
            // a driven string needs weight nearly in step with the speed of the bow
            let driven = 0.5f64.powf(0.8) * (a / 0.5).powf(0.85);
            let arm = ((m.weight + length_weight) as f64 + 0.45 * bear.weight as f64).exp();
            let yields = matches!(self.grip, Grip::Yield { .. });
            // measured against the flowing point, the weight follows the speed by itself
            let f = if yields {
                arm
            } else {
                1.02 * (steady * (1.0 - verve) + driven * verve) * arm
            };
            let bite = 1.0 + 0.3 * (m.bite as f64 + 0.9 * bear.bite as f64).exp();
            paces.push(0.9016 * a);
            // loud lies nearer the bridge, soft nearer the fingerboard
            let lean = -0.030 * verve * (n.dynamic as f64 - 0.5);
            place.push(goal(s - 0.02, 0.145 + lean + m.contact as f64 + 0.030 * bear.contact as f64, 0.03));
            // extra weight for short strokes, unless the arm already gives enough
            let enough = |most: f64| {
                if yields {
                    1.3 * f
                } else {
                    f * (1.5 / f).clamp(1.0, most)
                }
            };
            let (short, hammer) = (enough(SHORT), enough(HAMMER));
            let follow = |x: f64| if yields { 1.0 } else { x };
            let slurred = joined
                && n.articulation == Articulation::Legato
                && before.is_some_and(|b| b.articulation == n.articulation);
            used += 0.9 * a * len;
            if slurred && used < BOW {
                speed.push(goal(s - 0.02, dir * a, 0.08));
                force.push(goal(s - 0.02, f, 0.08));
            } else {
                used = 0.9 * a * len;
                strokes.push(s);
                let turning = if joined { 0.10 } else { 0.0 };
                dir = -dir;
                match n.articulation {
                    Articulation::Legato if joined => {
                        // out of hair: turn the bow as quietly as possible
                        speed.push(goal(s - 0.022, dir * a, 0.040));
                        force.push(goal(s - 0.030, f * 0.9, 0.040));
                        force.push(goal(s + 0.030, f, 0.060));
                    }
                    Articulation::Detache | Articulation::Legato | Articulation::Trill { .. } => {
                        force.push(goal(s - 0.030, f * follow(bite), 0.030));
                        force.push(goal(s + 0.030, f, 0.050));
                        speed.push(goal(s - 0.026 - 0.006 * verve, -dir * a * turning, 0.022));
                        speed.push(goal(s - 0.004 - 0.011 * verve, dir * a * 1.08, 0.030 - 0.011 * verve));
                        if verve > 0.0 {
                            // the stroke opens instead of being held
                            let l = len.min(0.5);
                            speed.push(goal(s + 0.18 * l, dir * a * (1.0 + 0.30 * verve), 0.45 * l));
                            force.push(goal(s + 0.18 * l, f * follow(1.0 + 0.10 * verve), 0.45 * l));
                        }
                    }
                    Articulation::Staccato if yields => {
                        // bites, rings on while the bow slows, and only then is the string stopped
                        let stop = s + (0.3 * len).min(0.16);
                        force.push(goal(s - 0.030, f * 1.05, 0.026));
                        force.push(goal(s + 0.030, f * 1.05, 0.050));
                        speed.push(goal(s - 0.026, 0.0, 0.015));
                        speed.push(goal(s - 0.004, dir * a * 2.2, 0.022));
                        speed.push(goal(s + 0.026, dir * a * 0.33, stop - s));
                        speed.push(goal(stop, 0.0, 0.050));
                        force.push(goal(stop + 0.03, 0.0, 0.020));
                    }
                    Articulation::Staccato => {
                        let stop = s + (0.42 * len).min(0.13);
                        force.push(goal(s - 0.030, short * (0.35 + bite), 0.030));
                        force.push(goal(s + 0.030, short * 1.05, 0.050));
                        speed.push(goal(s - 0.026, 0.0, 0.015));
                        speed.push(goal(s - 0.004, dir * a * 1.1, 0.024));
                        speed.push(goal(stop, 0.0, 0.022));
                    }
                    Articulation::Spiccato if yields => {
                        // a fast bow drops onto the string and springs off again while it still moves
                        speed.push(goal(s - 0.011, dir * a * 3.0, 0.034));
                        force.push(goal(s - 0.002, f * 1.04, 0.012));
                        let lift = s + (0.33 * len).clamp(0.024, 0.065);
                        force.push(goal(lift, 0.0, 0.039));
                        speed.push(goal(lift, dir * a * 0.95, 0.05));
                        speed.push(goal(s + 0.7 * len, 0.0, 0.2 * len));
                    }
                    Articulation::Spiccato => {
                        force.push(goal(s - 0.016, short * (0.2 + bite), 0.020));
                        force.push(goal(s + (0.30 * len).clamp(0.030, 0.060), 0.0, 0.035));
                        speed.push(goal(s - 0.020, dir * a * 1.25, 0.030));
                        speed.push(goal(s + 0.6 * len, 0.0, 0.3 * len));
                    }
                    Articulation::Martele if yields => {
                        // catches, bursts out, then sinks and sings
                        force.push(goal(s - 0.050, f * 1.15, 0.035));
                        force.push(goal(s + 0.040, f * 0.78, 0.060));
                        speed.push(goal(s - 0.040, 0.0, 0.015));
                        speed.push(goal(s - 0.004, dir * a * 1.95, 0.023));
                        speed.push(goal(s + 0.030, dir * a * 0.84, 0.26 * len));
                        speed.push(goal(s + 0.3 * len, 0.0, 0.25 * len));
                        force.push(goal(s + 0.40 * len, 0.0, 0.12 * len));
                        if len > 0.3 {
                            swing.push(goal(s + 0.05, 0.8 * n.vibrato as f64 / 1200.0, 0.12));
                            swing.push(goal(s + 0.8 * len, 0.0, 0.10));
                        }
                    }
                    Articulation::Martele => {
                        force.push(goal(s - 0.060, hammer * (0.6 + bite), 0.035));
                        force.push(goal(s + 0.040, hammer * 1.1, 0.060));
                        speed.push(goal(s - 0.040, 0.0, 0.015));
                        speed.push(goal(s - 0.004, dir * a * 1.25, 0.022));
                        speed.push(goal(s + 0.12, dir * a * 0.8, 0.10));
                        speed.push(goal(s + 0.55 * len, 0.0, (0.12 * len).max(0.03)));
                    }
                    Articulation::Tremolo(rate) if yields => {
                        let gap = 1.0 / (rate as f64).clamp(4.0, 16.0);
                        force.push(goal(s - 0.030, f * 2.3, 0.030));
                        let mut t = s - 0.004;
                        let mut k = 0;
                        while t < s + len - 0.5 * gap {
                            // quick turns, and the arm leans into every other stroke
                            let lean = if k % 2 == 0 { 1.0 } else { 0.97 };
                            speed.push(goal(t, dir * a * 1.9 * lean, 0.55 * gap));
                            speed.push(goal(t + 0.45 * gap, dir * a * 1.9 * lean * 0.86, 0.4 * gap));
                            force.push(goal(t - 0.10 * gap, f * 0.75, 0.15 * gap));
                            force.push(goal(t + 0.32 * gap, f * 2.3, 0.15 * gap));
                            dir = -dir;
                            k += 1;
                            t += gap * (1.0 + hush * 0.05 * rng.normal()).clamp(0.8, 1.2);
                        }
                        dir = -dir;
                    }
                    Articulation::Tremolo(rate) => {
                        let gap = 1.0 / (rate as f64).clamp(4.0, 16.0);
                        force.push(goal(s - 0.030, short * bite, 0.030));
                        force.push(goal(s + 0.030, short, 0.050));
                        let mut t = s - 0.004;
                        while t < s + len - 0.5 * gap {
                            speed.push(goal(t, dir * a * 1.1, 0.38 * gap));
                            dir = -dir;
                            t += gap * (1.0 + hush * 0.05 * rng.normal()).clamp(0.8, 1.2);
                        }
                        dir = -dir;
                    }
                }
            }
            if let Articulation::Trill { semitones, rate } = n.articulation {
                let gap = 1.0 / (rate as f64).clamp(2.0, 14.0);
                let (mut t, mut up) = (s + 1.3 * gap, true);
                while t < s + len - 0.6 * gap {
                    finger.push(goal(t, pitch + if up { semitones as f64 / 12.0 } else { 0.0 }, 0.004));
                    up = !up;
                    t += gap;
                }
            }
            let sings = matches!(n.articulation, Articulation::Detache | Articulation::Legato);
            if sings && len > 0.35 {
                // a long bow opens after the attack; the hand starts to swing a little later
                speed.push(goal(s + 0.18, dir * a * (0.85 + 0.20 * verve), 0.20));
                force.push(goal(s + 0.18, f * follow(0.92), 0.20));
                // on its way to the next note the tone already grows or fades towards it
                let to = after.filter(|_| leads_on).map_or(n.dynamic, |x| x.dynamic);
                let lead = (wish(to) / wish(n.dynamic)).powf(0.6 * verve);
                speed.push(goal(s + 0.45 * len, dir * a * 1.05 * lead, 0.35 * len));
                force.push(goal(s + 0.45 * len, f * follow(0.92 * lead.powf(0.85)), 0.35 * len));
                swing.push(goal(s + 0.16, n.vibrato as f64 / 1200.0, 0.30));
                swing.push(goal(s + len - 0.12, 0.0, 0.10));
            }
            if !leads_on && !matches!(n.articulation, Articulation::Spiccato) {
                let fade = (0.30 * len).clamp(0.05, 0.45);
                speed.push(goal(s + len - 0.67 * fade, 0.0, fade));
                force.push(goal(s + len - 0.47 * fade, 0.0, 0.87 * fade));
            }
            before = Some(n);
        }
        self.sound(phrase, starts, (paces, strokes), [finger, speed, force, place, swing], rng)
    }

    /// Carry out the movements, listening on the way.
    fn sound(
        &self, phrase: &Phrase, starts: Vec<f32>, (paces, strokes): (Vec<f64>, Vec<f64>), goals: [Vec<Goal>; 5],
        mut rng: Rng,
    ) -> Performance {
        let first = phrase
            .notes
            .first()
            .map_or(440.0f64, |n| n.hz() as f64)
            .log2();
        let [finger, speed, force, place, swing] = goals;
        let mut limbs = [
            Limb::new(first, finger),
            Limb::new(0.0, speed),
            Limb::new(0.0, force),
            Limb::new(0.145, place),
            Limb::new(0.0, swing),
        ];
        let mut violin = Violin::new(&self.preset, self.seed);
        let hush = if self.steady { 0.0 } else { 1.0 };
        let mut drift = [Drift::new(0.5, 0.05), Drift::new(0.06, 0.03), Drift::new(0.5, 2.0 / 1200.0)];
        let sway = 2.0 * core::f64::consts::PI * rng.uniform();
        let ms = ((phrase.seconds() + LEAD + TAIL) * 1000.0) as usize;
        let mut audio = Vec::with_capacity(ms * FRAME);
        let mut block = [[0.0f32; 2]; FRAME];
        let mut slipped = vec![(0u64, 0.0f64); starts.len()];
        let (mut trim, mut trim_goal, mut now) = (0.0f64, 0.0f64, 0usize);
        // the ketchup moment: 1 while the string is still being pushed, 0 once it flows
        let (mut pushing, mut stroke, mut gave) = (0.0f64, 0usize, 0u64);
        let mut string = 0.37f64;
        for k in 0..ms {
            let t = k as f64 * 1e-3;
            let [pitch, v, n, b, sw] = limbs.each_mut().map(|l| l.step(t));
            let d = drift.each_mut().map(|d| hush * d.step(rng.normal()));
            while now + 1 < starts.len() && starts[now + 1] as f64 <= t {
                now += 1;
                // a new finger goes down: the old correction must not slide into it
                (trim, trim_goal) = (0.0, 0.0);
            }
            // the ear closes the loop inside long notes: hear 180 ms, then move the finger
            let sung = starts.get(now).map_or(0.0, |&s| t - s as f64);
            let steady_pitch = phrase.notes.get(now).is_some_and(|n| {
                n.length > 0.45 && matches!(n.articulation, Articulation::Detache | Articulation::Legato)
            });
            if self.attentive && !self.steady && steady_pitch && sung > 0.26 && k % 60 == 0 {
                let note = &phrase.notes[now];
                if sung < note.length as f64 {
                    let tail = &audio[audio.len().saturating_sub(180 * FRAME)..];
                    let heard: Vec<f64> = tail
                        .iter()
                        .map(|s: &[f32; 2]| 0.5 * (s[0] + s[1]) as f64)
                        .collect();
                    if let Some(off) = pitch_cents(&heard, note.hz() as f64, 60.0) {
                        if off.abs() > 5.0 {
                            trim_goal = (trim_goal - 0.35 * off).clamp(-60.0, 60.0);
                        }
                    }
                }
            }
            trim += (trim_goal - trim) * 0.03;
            let vib = sw * (2.0 * core::f64::consts::PI * 5.7 * t + sway).sin();
            let hz = 2f64.powf(pitch + d[2] + vib + trim / 1200.0);
            let slips_before = violin.slips();
            let speed = 0.9016 * v * (1.0 + d[0] + d[1]);
            let contact = b.clamp(0.08, 0.19);
            let press = match self.grip {
                Grip::Weight => 1.482 * n.max(0.0),
                Grip::Yield { flow, push } => {
                    if strokes.get(stroke).is_some_and(|&s| t >= s - 0.030) {
                        (pushing, gave) = (1.0, slips_before);
                        stroke += 1;
                    }
                    // the hand feels the string give, over a few periods, and lets go
                    let begun = stroke > 0 && t >= strokes[stroke - 1];
                    if !begun {
                        gave = slips_before;
                    } else if slips_before >= gave + 3 && t - strokes[stroke - 1] > 6.0 / hz {
                        pushing *= 0.94;
                    }
                    // the note about to begin already sets the string and the pace
                    let ahead = starts
                        .iter()
                        .skip(now + 1)
                        .take_while(|&&s| t >= s as f64 - 0.030)
                        .count();
                    let at = (now + ahead).min(paces.len().saturating_sub(1));
                    let own = phrase.notes.get(at).map_or(0.37, |n| string_weight(n.midi));
                    string += 0.12 * (own - string);
                    let pace = speed.abs().max(0.6 * paces.get(at).copied().unwrap_or(0.0));
                    // high notes give a little earlier; exponent read off a scan from G3 to D6
                    let height = (440.0 / hz).powf(0.3);
                    let measure = flow as f64 * height * (1.0 + (push as f64 - 1.0) * pushing);
                    n.max(0.0) * measure * 2.0 * string * pace / (0.52 * contact)
                }
            };
            violin.render(
                BowFrame {
                    pitch_hz: hz as f32,
                    speed: speed as f32,
                    force: (press * (1.0 + 0.5 * d[0] - 0.2 * d[1])) as f32,
                    contact: contact as f32,
                    string: string as f32,
                },
                &mut block,
            );
            audio.extend_from_slice(&block);
            // count only while the bow is really drawn
            if let Some(count) = slipped
                .get_mut(now)
                .filter(|_| sung > 0.06 && v.abs() > 0.15 && n > 0.1)
            {
                count.0 += violin.slips() - slips_before;
                count.1 += hz * 1e-3;
            }
        }
        let slips = slipped
            .iter()
            .map(|&(k, periods)| {
                if periods > 1.0 {
                    (k as f64 / periods) as f32
                } else {
                    f32::NAN
                }
            })
            .collect();
        Performance { audio, starts, slips }
    }

    /// Listen to a performance of the phrase.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// let take = player.play(&phrase);
    /// assert_eq!(player.listen(&phrase, &take).len(), 1);
    /// ```
    pub fn listen(&self, phrase: &Phrase, take: &Performance) -> Vec<HeardNote> {
        self.ear.phrase(&take.mono(), phrase, &take.starts)
    }

    /// Hear the phrase inwardly: this instrument and this technique without the
    /// habits and the shaking of the hand. Nothing is played or remembered.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let player = Player::new(ViolinPreset::golden(), 7);
    /// // the same every time, because nothing trembles
    /// assert_eq!(player.imagine(&phrase), player.imagine(&phrase));
    /// ```
    pub fn imagine(&self, phrase: &Phrase) -> Vec<HeardNote> {
        let mut inner = self.clone();
        inner.steady = true;
        for m in inner.memory.iter_mut().chain([&mut inner.hand]) {
            m.cents = 0.0;
            m.speed = 0.0;
        }
        let take = inner.perform(phrase, 0);
        inner.listen(phrase, &take)
    }

    /// Compare what was heard with what was imagined and remember the difference
    /// for the next take. Differences too small to hear are left alone.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// let imagined = player.imagine(&phrase);
    /// let take = player.play(&phrase);
    /// let heard = player.listen(&phrase, &take);
    /// assert!(player.reflect(&phrase, &heard, &imagined).cents.is_finite());
    /// assert_eq!(player.memory.len(), 1);
    /// ```
    pub fn reflect(&mut self, phrase: &Phrase, heard: &[HeardNote], imagined: &[HeardNote]) -> Reflection {
        self.turn_to(phrase);
        // a note without a pitch in either was not measured and teaches nothing
        let pairs: Vec<_> = heard.iter().zip(imagined).collect();
        let measured = |p: &(&HeardNote, &HeardNote)| p.0.pitched && p.1.pitched;
        let n = pairs.iter().filter(|p| measured(p)).count().max(1) as f32;
        let sum = |f: fn(&(&HeardNote, &HeardNote)) -> f32| pairs.iter().filter(|p| measured(p)).map(f).sum::<f32>();
        let shift = sum(|p| p.0.loudness) / n - sum(|p| p.1.loudness) / n;
        let (mut cents, mut loud) = (0.0, 0.0);
        for (m, (h, i)) in self.memory.iter_mut().zip(&pairs) {
            if !measured(&(h, i)) {
                continue;
            }
            let dc = h.cents - i.cents;
            let dl = h.loudness - i.loudness - shift;
            cents += dc.abs() / n;
            loud += dl.abs() / n;
            if dc.abs() > 6.0 {
                m.cents = (m.cents - 0.8 * dc).clamp(-80.0, 80.0);
            }
            if dl.abs() > 0.4 {
                m.speed = (m.speed - 0.8 * dl / LOUD_PER_SPEED).clamp(-0.6, 0.6);
            }
        }
        Reflection { cents, loudness: loud }
    }

    /// Play, listen and remember, `rounds` times. Returns what was heard each time,
    /// before the correction it led to.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// assert_eq!(player.rehearse(&phrase, 2).len(), 2);
    /// ```
    pub fn rehearse(&mut self, phrase: &Phrase, rounds: usize) -> Vec<Reflection> {
        let imagined = self.imagine(phrase);
        (0..rounds)
            .map(|_| {
                let take = self.play(phrase);
                let heard = self.listen(phrase, &take);
                self.reflect(phrase, &heard, &imagined)
            })
            .collect()
    }

    /// Practise the tone itself: try small changes of pull, weight, contact and
    /// bite, and keep for each note what sounded fuller to the inner ear.
    /// Returns the mean fullness before each round.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// let fullness = player.practise(&phrase, 1);
    /// assert_eq!((fullness.len(), player.memory.len()), (1, 1));
    /// ```
    pub fn practise(&mut self, phrase: &Phrase, rounds: usize) -> Vec<f32> {
        self.turn_to(phrase);
        let mut rng = Rng::new(self.seed ^ 0x5EED ^ self.take);
        let mut trace = Vec::with_capacity(rounds);
        for r in 0..rounds {
            self.take += 1;
            let reach = 0.975f32.powi(r as i32);
            let mut hands = vec![self.clone()];
            for _ in 0..3 {
                let mut h = self.clone();
                for m in &mut h.memory {
                    let mut nudge = |size: f32| size * reach * rng.normal() as f32;
                    m.pull = (m.pull + nudge(0.14)).clamp(-0.35, 0.35);
                    m.weight = (m.weight + nudge(0.20)).clamp(-0.9, 1.3);
                    m.contact = (m.contact + nudge(0.010)).clamp(-0.035, 0.035);
                    m.bite = (m.bite + nudge(0.35)).clamp(-1.2, 1.2);
                }
                hands.push(h);
            }
            let heard = self_hear(&hands, phrase, self.take);
            let now = &heard[0];
            trace.push(now.iter().map(HeardNote::fullness).sum::<f32>() / now.len().max(1) as f32);
            for (i, m) in self.memory.iter_mut().enumerate() {
                let score = |v: usize| heard[v].get(i).map_or(0.0, HeardNote::fullness);
                if let Some(best) = (1..hands.len()).max_by(|&a, &b| score(a).total_cmp(&score(b))) {
                    if score(best) > score(0) + 0.006 {
                        // move most of the way: one lucky try is weak evidence
                        let b = hands[best].memory[i];
                        m.pull += 0.6 * (b.pull - m.pull);
                        m.weight += 0.6 * (b.weight - m.weight);
                        m.contact += 0.6 * (b.contact - m.contact);
                        m.bite += 0.6 * (b.bite - m.bite);
                    }
                }
            }
        }
        trace
    }

    /// Mean of what was heard, as raw numbers: loudness, ground, place, regularity,
    /// log roughness.
    fn impression(heard: &[HeardNote]) -> [f32; 5] {
        let n = heard.len().max(1) as f32;
        let mean = |f: fn(&HeardNote) -> f32| heard.iter().map(f).sum::<f32>() / n;
        [
            mean(|h| h.loudness),
            mean(|h| h.ground),
            mean(|h| h.bright),
            mean(|h| h.regular),
            mean(|h| (h.rough + 1e-4).ln()),
        ]
    }

    /// Find the bearing of the hand that makes the phrase feel like `aim`.
    ///
    /// The player is not told which movement makes a tone warm or edgy. It first
    /// tries every lever in both directions, listens, and only then steers. The
    /// scale of each axis is its own reach: 1 is the furthest a single lever took
    /// it. Every try is played `takes` times, because one take of a bowed string
    /// says little about the next; effects smaller than that scatter are ignored.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase, Player, Qualia, ViolinPreset};
    ///
    /// let phrase = Phrase::new(120.0).note(57.0, 0.5, Articulation::Detache);
    /// let mut player = Player::new(ViolinPreset::golden(), 7);
    /// let aim = Qualia { arousal: 0.6, ..Qualia::default() };
    /// let feeling = player.feel(&phrase, aim, 2, 4);
    /// assert_eq!(player.bearing, feeling.bearing);
    /// ```
    pub fn feel(&mut self, phrase: &Phrase, aim: Qualia, rounds: usize, takes: usize) -> Feeling {
        let takes = takes.max(2) as u64;
        let first = self.take + 1;
        self.take += takes;
        let start = self.clone();
        let with = |b: Bearing| Player {
            bearing: b,
            ..start.clone()
        };
        let listen = |hands: &[Player]| -> Vec<Vec<[f32; 5]>> {
            let mut all = vec![Vec::with_capacity(takes as usize); hands.len()];
            for t in 0..takes {
                for (a, h) in all.iter_mut().zip(self_hear(hands, phrase, first + t)) {
                    a.push(Self::impression(&h));
                }
            }
            all
        };
        let mean = |v: &[[f32; 5]]| -> [f32; 5] {
            core::array::from_fn(|q| v.iter().map(|r| r[q]).sum::<f32>() / v.len() as f32)
        };
        let mut hands = vec![with(Bearing::default())];
        for lever in 0..4 {
            for side in [-0.8f32, 0.8] {
                let mut b = [0.0; 4];
                b[lever] = side;
                hands.push(with(Bearing::from_array(b)));
            }
        }
        let tries = listen(&hands);
        let raw: Vec<[f32; 5]> = tries.iter().map(|v| mean(v)).collect();
        let neutral = raw[0];
        // scatter of one averaged try, pooled over all of them
        let doubt: [f32; 5] = core::array::from_fn(|q| {
            let sum: f32 = tries
                .iter()
                .zip(&raw)
                .flat_map(|(v, m)| v.iter().map(move |r| (r[q] - m[q]).powi(2)))
                .sum();
            (sum / (tries.len() as f32 * (takes - 1) as f32) / takes as f32).sqrt()
        });
        let reach = |q: usize| {
            raw[1..]
                .iter()
                .map(|r| (r[q] - neutral[q]).abs())
                .fold(1e-4, f32::max)
        };
        let unit: [f32; 5] = core::array::from_fn(|q| reach(q).max(3.0 * doubt[q]));
        let felt = |r: &[f32; 5]| Qualia::from_array(core::array::from_fn(|q| (r[q] - neutral[q]) / unit[q]));
        let slope: [[f32; 4]; 5] = core::array::from_fn(|q| {
            core::array::from_fn(|l| {
                let d = raw[2 + 2 * l][q] - raw[1 + 2 * l][q];
                if d.abs() > 2.0 * core::f32::consts::SQRT_2 * doubt[q] {
                    d / unit[q] / 1.6
                } else {
                    0.0
                }
            })
        });
        let mut best = (aim.distance(Qualia::default()), Bearing::default(), Qualia::default());
        // what was already tried may be closest
        for (h, r) in hands.iter().zip(&raw) {
            let q = felt(r);
            if aim.distance(q) < best.0 {
                best = (aim.distance(q), h.bearing, q);
            }
        }
        let mut distance = vec![aim.distance(Qualia::default())];
        let mut trust = 0.8f32;
        for _ in 0..rounds {
            // always step from the best place so far, more carefully after a miss
            let miss: [f32; 5] = core::array::from_fn(|q| aim.to_array()[q] - best.2.to_array()[q]);
            let step = steer(&slope, &miss);
            let at = best.1.to_array();
            let b = Bearing::from_array(core::array::from_fn(|l| at[l] + trust * step[l].clamp(-0.8, 0.8)));
            let here = felt(&mean(&listen(core::slice::from_ref(&with(b)))[0]));
            let d = aim.distance(here);
            if d < best.0 {
                best = (d, b, here);
            } else {
                trust *= 0.5;
            }
            distance.push(best.0);
        }
        self.bearing = best.1;
        Feeling {
            bearing: best.1,
            heard: best.2,
            distance,
            reach: Qualia::from_array(core::array::from_fn(|q| reach(q) / doubt[q].max(1e-6))),
        }
    }
}

fn self_hear(hands: &[Player], phrase: &Phrase, take: u64) -> Vec<Vec<HeardNote>> {
    std::thread::scope(|s| {
        let jobs: Vec<_> = hands
            .iter()
            .map(|h| s.spawn(move || h.listen(phrase, &h.perform(phrase, take))))
            .collect();
        jobs.into_iter()
            .map(|j| j.join().unwrap_or_default())
            .collect()
    })
}

/// Damped least squares: the lever change that best closes `miss`.
fn steer(slope: &[[f32; 4]; 5], miss: &[f32; 5]) -> [f32; 4] {
    let mut m = [[0.0f32; 5]; 4];
    for (i, row) in m.iter_mut().enumerate() {
        for j in 0..4 {
            row[j] = slope.iter().map(|s| s[i] * s[j]).sum::<f32>() + if i == j { 0.15 } else { 0.0 };
        }
        row[4] = slope.iter().zip(miss).map(|(s, e)| s[i] * e).sum();
    }
    // positive definite, so elimination without pivoting is safe
    for i in 0..4 {
        let head = m[i];
        for (r, row) in m.iter_mut().enumerate() {
            if r != i {
                let k = row[i] / head[i];
                for (a, b) in row.iter_mut().zip(head) {
                    *a -= k * b;
                }
            }
        }
    }
    core::array::from_fn(|i| m[i][4] / m[i][i])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steering_solves_a_plain_system() {
        let mut slope = [[0.0; 4]; 5];
        for (i, r) in slope.iter_mut().take(4).enumerate() {
            r[i] = 2.0;
        }
        let s = steer(&slope, &[2.0, -2.0, 0.0, 4.0, 9.0]);
        for (a, b) in s.iter().zip([4.0, -4.0, 0.0, 8.0]) {
            assert!((a - b / 4.15).abs() < 1e-5);
        }
        let b = Bearing::from_array([3.0, -0.5, 0.0, -9.0]);
        assert_eq!(b.to_array(), [1.0, -0.5, 0.0, -1.0]);
    }
}

/// What makes a phrase the same tune: its pitches and lengths, not its dynamics.
fn tune(phrase: &Phrase) -> u64 {
    phrase.notes.iter().fold(phrase.notes.len() as u64, |h, n| {
        let word = (n.midi.to_bits() as u64) << 32 | n.length.to_bits() as u64;
        (h ^ word)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29)
    })
}

/// Share of the sound between about 1 and 2 kHz, in dB.
fn voice_of_the_wood(take: &Performance) -> f64 {
    let mut band = Biquad::band(1400.0, 1.4, 1.0);
    let (mut part, mut all) = (0.0f64, 1e-12f64);
    for x in take.mono() {
        let x = x as f64;
        let y = band.run(x);
        part += y * y;
        all += x * x;
    }
    10.0 * (part / all + 1e-12).log10()
}

/// Each value as distance from the mean in units of the spread.
fn standing(values: &[f64]) -> Vec<f64> {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let spread = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    values
        .iter()
        .map(|v| (v - mean) / spread.max(1e-9))
        .collect()
}
