//! Phrasing: what is played, and how it is spoken by the bow.

/// How one note is spoken.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
///
/// let p = Phrase::new(60.0)
///     .note(57.0, 1.0, Articulation::Legato)
///     .note(60.0, 1.0, Articulation::Trill { semitones: 2.0, rate: 6.0 })
///     .note(64.0, 1.0, Articulation::Tremolo(8.0));
/// assert_eq!(p.notes[2].articulation, Articulation::Tremolo(8.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Articulation {
    /// One bow stroke per note, connected, with a consonant at every turn.
    Detache,
    /// Slurred: the bow keeps moving and only the finger changes the note.
    Legato,
    /// Short, the bow stops on the string and stays there.
    Staccato,
    /// Bounced: the bow leaves the string and lets it ring.
    Spiccato,
    /// Hammered: pressed hard, released suddenly, then stopped.
    Martele,
    /// Fast small strokes on one note, in strokes per second.
    Tremolo(f32),
    /// One bow, the finger alternating with a note `semitones` higher, in
    /// changes per second.
    Trill {
        /// Distance of the upper note.
        semitones: f32,
        /// Finger changes per second.
        rate: f32,
    },
}

/// Written loudness marks as values for [`Phrase::dynamic`] and [`Phrase::shaped`].
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::Dynamic;
///
/// let steps = [Dynamic::PP, Dynamic::P, Dynamic::MP, Dynamic::MF, Dynamic::F, Dynamic::FF];
/// assert!(steps.is_sorted());
/// ```
pub struct Dynamic;

impl Dynamic {
    /// Pianissimo.
    pub const PP: f32 = 0.05;
    /// Piano.
    pub const P: f32 = 0.22;
    /// Mezzopiano.
    pub const MP: f32 = 0.40;
    /// Mezzoforte.
    pub const MF: f32 = 0.58;
    /// Forte.
    pub const F: f32 = 0.78;
    /// Fortissimo.
    pub const FF: f32 = 1.0;
}

/// One note of a phrase.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
///
/// let p = Phrase::new(120.0).note(69.0, 1.0, Articulation::Detache);
/// let note = p.notes[0];
/// assert_eq!((note.start, note.length, note.midi), (0.0, 0.5, 69.0));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    /// Pitch as a MIDI note number; fractions are allowed (69.0 is A4 at 440 Hz).
    pub midi: f32,
    /// Start in seconds from the beginning of the phrase.
    pub start: f32,
    /// Written length in seconds, up to the next note.
    pub length: f32,
    /// Loudness from 0 (barely there) to 1 (full bow).
    pub dynamic: f32,
    /// How it is spoken.
    pub articulation: Articulation,
    /// Vibrato depth in cents once the hand swings; 0 for none.
    pub vibrato: f32,
}

impl Note {
    /// Frequency in Hz.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let p = Phrase::new(60.0).note(69.0, 1.0, Articulation::Legato);
    /// assert_eq!(p.notes[0].hz(), 440.0);
    /// ```
    pub fn hz(&self) -> f32 {
        440.0 * 2f32.powf((self.midi - 69.0) / 12.0)
    }
}

/// Order in which the notes of a chord are broken.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Articulation, Pattern, Phrase};
///
/// let p = Phrase::new(60.0).arpeggio(&[57.0, 60.0, 64.0], Pattern::Down, 3, 0.25, Articulation::Spiccato);
/// assert_eq!(p.notes[0].midi, 64.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    /// Low to high, again and again.
    Up,
    /// High to low, again and again.
    Down,
    /// Up and back down without repeating the turning notes.
    UpDown,
    /// Outer notes first, moving inwards.
    Converge,
    /// Steps through the chord by the golden ratio: every note is visited,
    /// neighbours never repeat a short cycle.
    Golden,
}

impl Pattern {
    /// Index into a chord of `size` notes for step `i`.
    fn index(self, i: usize, size: usize) -> usize {
        match self {
            Pattern::Up => i % size,
            Pattern::Down => size - 1 - i % size,
            Pattern::UpDown => {
                let period = (2 * size).saturating_sub(2).max(1);
                let k = i % period;
                if k < size {
                    k
                } else {
                    period - k
                }
            }
            Pattern::Converge => {
                let k = i % size;
                if k % 2 == 0 {
                    k / 2
                } else {
                    size - 1 - k / 2
                }
            }
            Pattern::Golden => ((i as f64 * 0.618_033_988_749_895).fract() * size as f64) as usize,
        }
    }
}

/// A line of notes, built step by step.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::{Articulation, Pattern, Phrase};
///
/// let phrase = Phrase::new(96.0)
///     .dynamic(0.6)
///     .arpeggio(&[57.0, 60.0, 64.0, 69.0], Pattern::UpDown, 8, 0.5, Articulation::Spiccato)
///     .notes(&[(67.0, 1.0), (65.0, 1.0)], Articulation::Legato)
///     .vibrato(18.0)
///     .note(64.0, 2.0, Articulation::Detache)
///     .rest(0.5)
///     .note(57.0, 2.0, Articulation::Tremolo(11.0))
///     .hairpin(0.4, 0.9);
/// assert_eq!(phrase.notes.len(), 12);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Phrase {
    /// The notes in order of time.
    pub notes: Vec<Note>,
    beat: f32,
    cursor: f32,
    dynamic: f32,
    vibrato: f32,
}

impl Phrase {
    /// An empty phrase at `bpm` beats per minute.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let p = Phrase::new(120.0).note(57.0, 1.0, Articulation::Detache);
    /// assert_eq!(p.seconds(), 0.5);
    /// ```
    pub fn new(bpm: f32) -> Self {
        Phrase {
            notes: Vec::new(),
            beat: 60.0 / bpm.clamp(10.0, 400.0),
            cursor: 0.0,
            dynamic: 0.5,
            vibrato: 13.0,
        }
    }

    /// A phrase from finished notes, for example from [`transcribe`](super::transcribe).
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let mut notes = Phrase::new(60.0).notes(&[(57.0, 1.0), (60.0, 1.0)], Articulation::Legato).notes;
    /// notes.reverse();
    /// let p = Phrase::from_notes(notes);
    /// assert_eq!(p.notes[0].midi, 57.0);
    /// // a beat lasts one second in what is added afterwards
    /// assert_eq!(p.note(64.0, 1.0, Articulation::Legato).seconds(), 3.0);
    /// ```
    pub fn from_notes(mut notes: Vec<Note>) -> Self {
        notes.sort_by(|a, b| a.start.total_cmp(&b.start));
        let cursor = notes.last().map_or(0.0, |n| n.start + n.length);
        Phrase {
            notes,
            cursor,
            ..Phrase::new(60.0)
        }
    }

    /// Loudness of the notes that follow (0..1).
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Dynamic, Phrase};
    ///
    /// let p = Phrase::new(60.0).dynamic(Dynamic::FF).note(57.0, 1.0, Articulation::Detache);
    /// assert_eq!(p.notes[0].dynamic, 1.0);
    /// ```
    pub fn dynamic(mut self, dynamic: f32) -> Self {
        self.dynamic = dynamic.clamp(0.0, 1.0);
        self
    }

    /// Vibrato depth in cents of the notes that follow.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let p = Phrase::new(60.0).vibrato(17.0).note(57.0, 1.0, Articulation::Legato);
    /// assert_eq!(p.notes[0].vibrato, 17.0);
    /// ```
    pub fn vibrato(mut self, cents: f32) -> Self {
        self.vibrato = cents.clamp(0.0, 80.0);
        self
    }

    /// Add one note of `beats` beats.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let p = Phrase::new(60.0).note(57.0, 1.0, Articulation::Legato).note(60.0, 1.0, Articulation::Legato);
    /// assert_eq!(p.notes[1].start, 1.0);
    /// ```
    pub fn note(mut self, midi: f32, beats: f32, articulation: Articulation) -> Self {
        let length = beats.max(0.0) * self.beat;
        self.notes.push(Note {
            midi,
            start: self.cursor,
            length,
            dynamic: self.dynamic,
            articulation,
            vibrato: self.vibrato,
        });
        self.cursor += length;
        self
    }

    /// Add several `(midi, beats)` notes spoken the same way.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let p = Phrase::new(60.0).notes(&[(57.0, 1.0), (60.0, 2.0)], Articulation::Legato);
    /// assert_eq!((p.notes.len(), p.seconds()), (2, 3.0));
    /// ```
    pub fn notes(self, line: &[(f32, f32)], articulation: Articulation) -> Self {
        line.iter()
            .fold(self, |p, &(midi, beats)| p.note(midi, beats, articulation))
    }

    /// Silence of `beats` beats.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let p = Phrase::new(60.0).rest(2.0).note(57.0, 1.0, Articulation::Detache);
    /// assert_eq!(p.notes[0].start, 2.0);
    /// ```
    pub fn rest(mut self, beats: f32) -> Self {
        self.cursor += beats.max(0.0) * self.beat;
        self
    }

    /// Break a chord into `count` notes of `beats` beats each.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Pattern, Phrase};
    ///
    /// let p = Phrase::new(60.0).arpeggio(&[57.0, 60.0, 64.0], Pattern::UpDown, 4, 0.25, Articulation::Spiccato);
    /// let line: Vec<f32> = p.notes.iter().map(|n| n.midi).collect();
    /// assert_eq!(line, [57.0, 60.0, 64.0, 60.0]);
    /// ```
    pub fn arpeggio(
        self, chord: &[f32], pattern: Pattern, count: usize, beats: f32, articulation: Articulation,
    ) -> Self {
        if chord.is_empty() {
            return self;
        }
        (0..count).fold(self, |p, i| p.note(chord[pattern.index(i, chord.len())], beats, articulation))
    }

    /// Let the loudness of the whole phrase so far grow or fade from `from` to `to`.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Dynamic, Phrase};
    ///
    /// let p = Phrase::new(60.0)
    ///     .notes(&[(57.0, 1.0), (59.0, 1.0), (60.0, 1.0)], Articulation::Legato)
    ///     .hairpin(Dynamic::PP, Dynamic::FF);
    /// assert!(p.notes[0].dynamic < p.notes[2].dynamic);
    /// ```
    pub fn hairpin(mut self, from: f32, to: f32) -> Self {
        let end = self.notes.last().map_or(1.0, |n| n.start.max(1e-3));
        for n in &mut self.notes {
            n.dynamic = (from + (to - from) * n.start / end).clamp(0.0, 1.0);
        }
        self
    }

    /// Give the piece its own curve between two loudnesses, for example
    /// [`Dynamic::PP`] and [`Dynamic::FF`].
    ///
    /// The curve is read off the notes: a line that climbs grows, one that sinks
    /// fades; every breath (a rest or a held note) starts a new arch; long and
    /// leaping notes carry more; and the whole piece leans towards its climax, the
    /// highest stretch it holds. `drama` from 0 to 1 says how much of the range is
    /// used.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Dynamic, Phrase};
    ///
    /// let line = [(57.0, 1.0), (60.0, 1.0), (64.0, 1.0), (69.0, 2.0), (64.0, 1.0), (57.0, 2.0)];
    /// let p = Phrase::new(80.0).notes(&line, Articulation::Legato).shaped(Dynamic::PP, Dynamic::FF, 1.0);
    /// let loudest = p.notes.iter().max_by(|a, b| a.dynamic.total_cmp(&b.dynamic)).unwrap();
    /// assert_eq!(loudest.midi, 69.0);
    /// assert!(p.notes[0].dynamic < 0.4 && loudest.dynamic > 0.95);
    /// ```
    pub fn shaped(mut self, soft: f32, loud: f32, drama: f32) -> Self {
        let n = self.notes.len();
        if n < 2 {
            return self;
        }
        let mid = |x: &Note| x.start + 0.5 * x.length;
        let (lo, hi) = self
            .notes
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), x| (l.min(x.midi), h.max(x.midi)));
        let span = (hi - lo).max(3.0);
        let mean_len = self.notes.iter().map(|x| x.length).sum::<f32>() / n as f32;
        // height of the line around a moment, over `width` seconds
        let height = |t: f32, width: f32| {
            let (mut a, mut b) = (0.0, 1e-6);
            for x in &self.notes {
                let d = (mid(x) - t) / width;
                let w = x.length * (-0.5 * d * d).exp();
                a += w * (x.midi - lo) / span;
                b += w;
            }
            a / b
        };
        let total = self.seconds().max(1e-3);
        let climax = self
            .notes
            .iter()
            .max_by(|a, b| height(mid(a), 0.6).total_cmp(&height(mid(b), 0.6)))
            .map_or(0.5 * total, mid);
        // breaths: after a rest, or after a note much longer than the others
        let mut arch = vec![0usize; n];
        for i in 1..n {
            let (p, x) = (&self.notes[i - 1], &self.notes[i]);
            let breath = x.start - (p.start + p.length) > 0.08 || p.length > 2.2 * mean_len;
            arch[i] = arch[i - 1] + breath as usize;
        }
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let x = &self.notes[i];
                let mine = || {
                    self.notes
                        .iter()
                        .zip(&arch)
                        .filter(|(_, a)| **a == arch[i])
                        .map(|(x, _)| x)
                };
                let from = mine().map(|x| x.start).fold(f32::MAX, f32::min);
                let to = mine().map(|x| x.start + x.length).fold(0.0, f32::max);
                let bow = (core::f32::consts::PI * ((mid(x) - from) / (to - from).max(1e-3)).clamp(0.0, 1.0)).sin();
                let far = (mid(x) - climax).abs() / climax.max(total - climax).max(1e-6);
                let leap = if i > 0 {
                    ((x.midi - self.notes[i - 1].midi) / 12.0).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let held = (x.length / mean_len.max(1e-6) - 1.0).clamp(0.0, 1.0);
                0.38 * height(mid(x), 0.35) + 0.30 * (1.0 - far) + 0.16 * bow + 0.08 * leap + 0.08 * held
            })
            .collect();
        let (low, high) = want
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
        let middle = 0.5 * (soft + loud);
        for (x, w) in self.notes.iter_mut().zip(want) {
            let full = soft + (loud - soft) * (w - low) / (high - low).max(1e-3);
            x.dynamic = (middle + drama.clamp(0.0, 1.0) * (full - middle)).clamp(0.0, 1.0);
        }
        self
    }

    /// Move every note by `semitones`.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let p = Phrase::new(60.0).note(57.0, 1.0, Articulation::Legato).transposed(12.0);
    /// assert_eq!(p.notes[0].midi, 69.0);
    /// ```
    pub fn transposed(mut self, semitones: f32) -> Self {
        for n in &mut self.notes {
            n.midi += semitones;
        }
        self
    }

    /// Length in seconds.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::audio::bowed::{Articulation, Phrase};
    ///
    /// let p = Phrase::new(60.0).note(57.0, 1.0, Articulation::Legato).rest(0.5);
    /// assert_eq!(p.seconds(), 1.5);
    /// ```
    pub fn seconds(&self) -> f32 {
        self.cursor
            .max(self.notes.last().map_or(0.0, |n| n.start + n.length))
    }
}
