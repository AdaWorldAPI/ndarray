//! Learning a phrase by ear from someone else's recording.

use super::engine::SAMPLE_RATE;
use super::phrase::{Articulation, Note, Phrase};

const HOP: usize = 480; // 10 ms
const WINDOW: usize = 1536;
const SHORTEST: usize = 640; // the least sound that shows two periods of 150 Hz

/// One moment of a melody line.
#[derive(Clone, Copy, Debug)]
struct Moment {
    midi: f32,  // NaN while nothing is pitched
    level: f32, // dB
}

fn resample(pcm: &[f32], rate: u32) -> Vec<f64> {
    let step = rate as f64 / SAMPLE_RATE as f64;
    let n = (pcm.len() as f64 / step) as usize;
    (0..n)
        .map(|i| {
            let p = i as f64 * step;
            let (k, u) = (p as usize, p.fract());
            let at = |k: usize| pcm.get(k).copied().unwrap_or(0.0) as f64;
            at(k) * (1.0 - u) + at(k + 1) * u
        })
        .collect()
}

/// Pitch by normalised difference with a preference for the shortest good period.
fn follow(x: &[f64]) -> Vec<Moment> {
    let (lo, hi) = (SAMPLE_RATE as usize / 2400, SAMPLE_RATE as usize / 150);
    let mut out = Vec::with_capacity(x.len() / HOP);
    let mut start = 0;
    // towards the end the window shrinks, so that a last note is heard to its end
    while start + SHORTEST + hi + 1 < x.len() {
        let w = &x[start..start + WINDOW.min(x.len() - start - hi - 1)];
        let power = w.iter().map(|v| v * v).sum::<f64>() / w.len() as f64;
        let level = (10.0 * (power + 1e-14).log10()) as f32;
        let mut midi = f32::NAN;
        if power > 1e-10 {
            let mut diff = vec![1.0f64; hi + 1];
            let mut sum = 0.0;
            for d in 1..=hi {
                // every second sample is enough to find the valley
                let e: f64 = w
                    .iter()
                    .zip(&x[start + d..])
                    .step_by(2)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                sum += e;
                diff[d] = e * d as f64 / (sum + 1e-18);
            }
            // the shortest period that is nearly as good as the best one: a strong
            // overtone alone never gets that close
            let lags = lo.max(2)..hi;
            let deepest = lags.clone().map(|d| diff[d]).fold(f64::MAX, f64::min);
            let good = |&d: &usize| diff[d] < deepest + 0.06 && diff[d] <= diff[d + 1] && diff[d] <= diff[d - 1];
            if let Some(d) = lags.clone().find(good).filter(|_| deepest < 0.30) {
                let (a, b, c) = (diff[d - 1], diff[d], diff[d + 1]);
                let bend = a - 2.0 * b + c;
                let at = d as f64 + if bend > 1e-12 { 0.5 * (a - c) / bend } else { 0.0 };
                midi = (69.0 + 12.0 * (SAMPLE_RATE as f64 / at / 440.0).log2()) as f32;
            }
        }
        out.push(Moment { midi, level });
        start += HOP;
    }
    // too little is left to find a pitch: what sounded last goes on as long as it is heard
    while let Some(&last) = out.last().filter(|_| start + HOP <= x.len()) {
        let power = x[start..start + HOP].iter().map(|v| v * v).sum::<f64>() / HOP as f64;
        let level = (10.0 * (power + 1e-14).log10()) as f32;
        out.push(Moment { level, ..last });
        start += HOP;
    }
    out
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f32::NAN)
}

/// Write down a single melodic line as a [`Phrase`] that a
/// [`Player`](super::Player) can play back.
///
/// Heard are pitch, timing, loudness, vibrato depth, and whether notes were
/// tied, detached, short, or repeated as a tremolo. The recording should hold one
/// voice at a time between about 150 Hz and 2400 Hz; chords are not separated.
/// Notes may be up to 50 dB softer than the loudest one.
///
/// # Example
///
/// ```
/// use ndarray::hpc::audio::bowed::transcribe;
///
/// // two plain tones, A4 then C5, with a gap between them
/// let rate = 48_000;
/// let tone = |hz: f32, n: usize| (0..n).map(move |i| {
///     let t = i as f32 / rate as f32;
///     0.2 * (6.2832 * hz * t).sin() * (t * 50.0).min(1.0).min((n as f32 / rate as f32 - t) * 50.0)
/// });
/// let mut pcm: Vec<f32> = tone(440.0, 24_000).collect();
/// pcm.extend(core::iter::repeat(0.0).take(4_800));
/// pcm.extend(tone(523.25, 24_000));
/// let phrase = transcribe(&pcm, rate);
/// let heard: Vec<i32> = phrase.notes.iter().map(|n| n.midi.round() as i32).collect();
/// assert_eq!(heard, [69, 72]);
/// ```
pub fn transcribe(pcm: &[f32], sample_rate: u32) -> Phrase {
    let x = resample(pcm, sample_rate.max(1));
    let line = follow(&x);
    let top = line.iter().map(|m| m.level).fold(f32::MIN, f32::max);
    let loud_enough = |m: &Moment| m.midi.is_finite() && m.level > top - 32.0;
    // a soft note also counts if it holds its level; a loud one ringing out does not
    let holds = |i: usize| {
        let soft = |m: &Moment| m.midi.is_finite() && m.level > top - 50.0;
        line.get(i..i + 7)
            .is_some_and(|w| w.iter().all(soft) && w[6].level > w[0].level - 2.0)
    };
    let mut soft_note = vec![false; line.len()];
    for i in 0..line.len() {
        if holds(i) {
            soft_note[i..i + 7].fill(true);
        }
    }
    let voice: Vec<bool> = line
        .iter()
        .zip(&soft_note)
        .map(|(m, s)| *s || loud_enough(m))
        .collect();
    let alive = |i: usize| voice.get(i).copied().unwrap_or(false);
    // cut the line into notes: silence, a lasting change of pitch, or a new attack
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut from: Option<usize> = None;
    let mut valley = f32::MAX;
    let mut crest = f32::MIN;
    for i in 0..line.len() {
        let m = &line[i];
        let Some(a) = from else {
            if alive(i) && alive(i + 1) {
                from = Some(i);
                (valley, crest) = (f32::MAX, m.level);
            }
            continue;
        };
        if !alive(i) && !alive(i + 1) {
            spans.push((a, i));
            from = None;
            continue;
        }
        crest = crest.max(m.level);
        valley = if m.level >= crest {
            f32::MAX
        } else {
            valley.min(m.level)
        };
        let recent = median(
            (a.max(i.saturating_sub(12))..i)
                .filter(|&k| alive(k))
                .map(|k| line[k].midi)
                .collect(),
        );
        let ahead: Vec<f32> = (i..i + 4)
            .filter(|&k| alive(k))
            .map(|k| line[k].midi)
            .collect();
        let moved = ahead.len() >= 3 && ahead.iter().all(|p| (p - recent).abs() > 0.62) && {
            let m = median(ahead.clone());
            ahead.iter().all(|p| (p - m).abs() < 0.5)
        };
        let struck = valley < crest - 4.5 && m.level > valley + 3.5;
        if i > a + 2 && (moved || struck) {
            spans.push((a, i));
            from = Some(i);
            (valley, crest) = (f32::MAX, m.level);
        }
    }
    if let Some(a) = from {
        spans.push((a, line.len()));
    }
    spans = tidy(&line, spans);
    let loud: Vec<f32> = spans
        .iter()
        .map(|&(a, b)| line[a..b].iter().map(|m| m.level).fold(f32::MIN, f32::max))
        .collect();
    let peak = loud.iter().copied().fold(f32::MIN, f32::max);
    let sec = |i: usize| (i * HOP) as f32 / SAMPLE_RATE as f32;
    let origin = spans.first().map_or(0, |s| s.0);
    let mut notes: Vec<Note> = Vec::with_capacity(spans.len());
    for (k, &(a, b)) in spans.iter().enumerate() {
        let pitched = sounding(&line, (a, b));
        let midi = median(pitched.clone());
        let next = spans.get(k + 1).map(|s| s.0);
        // rests longer than a breath stay rests
        let length = match next {
            Some(n) if sec(n - b) < 0.35 => sec(n - a),
            _ => sec(b - a),
        };
        let held = line[a..b]
            .iter()
            .filter(|m| m.level > loud[k] - 12.0)
            .count() as f32
            * 0.01;
        // a slur has no dip and no fresh consonant at the seam
        let tied = k > 0 && spans[k - 1].1 == a && dip(&x, sec(a)) > loud[k].min(loud[k - 1]) - 5.0;
        let vibrato = if pitched.len() > 30 {
            let steady: Vec<f32> = pitched
                .iter()
                .filter(|p| (*p - midi).abs() < 0.7)
                .copied()
                .collect();
            let var = steady.iter().map(|p| (p - midi) * (p - midi)).sum::<f32>() / steady.len().max(1) as f32;
            (100.0 * (2.0 * var).sqrt()).min(60.0)
        } else {
            0.0
        };
        notes.push(Note {
            midi,
            start: sec(a - origin),
            length,
            dynamic: (1.0 + (loud[k] - peak) / 24.0).clamp(0.1, 1.0) * 0.8,
            articulation: if tied {
                Articulation::Legato
            } else if length > 0.12 && held < 0.62 * length {
                Articulation::Staccato
            } else {
                Articulation::Detache
            },
            vibrato,
        });
    }
    // a slur begins with the note before the first tied one
    for k in 1..notes.len() {
        if notes[k].articulation == Articulation::Legato && notes[k - 1].articulation == Articulation::Detache {
            notes[k - 1].articulation = Articulation::Legato;
        }
    }
    Phrase::from_notes(gather_tremolo(notes, &x, sec(origin)))
}

/// Pitch of the part that is really played, not of what rings on afterwards.
fn sounding(line: &[Moment], (a, b): (usize, usize)) -> Vec<f32> {
    let part = &line[a + (b - a) / 6..b];
    let top = part.iter().map(|m| m.level).fold(f32::MIN, f32::max);
    part.iter()
        .filter(|m| m.midi.is_finite() && m.level > top - 9.0)
        .map(|m| m.midi)
        .collect()
}

fn span_pitch(line: &[Moment], span: (usize, usize)) -> f32 {
    median(sounding(line, span))
}

/// Quietest 4 ms within 30 ms of a moment, in dB.
fn dip(x: &[f64], at: f32) -> f32 {
    let c = (at * SAMPLE_RATE as f32) as usize + WINDOW / 2;
    let part = &x[c.saturating_sub(1440).min(x.len())..(c + 1440).min(x.len())];
    part.chunks(192)
        .map(|w| (10.0 * (w.iter().map(|v| v * v).sum::<f64>() / w.len() as f64 + 1e-14).log10()) as f32)
        .fold(f32::MAX, f32::min)
}

/// Attack noise is not a note: a scrap shorter than 70 ms belongs to the note it
/// leads into, or to the one it follows.
fn tidy(line: &[Moment], spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    let mut pending: Option<usize> = None;
    for (k, &(a, b)) in spans.iter().enumerate() {
        let a = pending.take().unwrap_or(a);
        if b - a < 7 {
            if spans.get(k + 1).is_some_and(|n| n.0 <= b + 3) {
                pending = Some(a);
            } else if let Some(last) = out.last_mut().filter(|l| l.1 + 1 >= a) {
                last.1 = b;
            }
            continue;
        }
        out.push((a, b));
    }
    // the same pitch going on without a new stroke is one note
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(out.len());
    for s in out {
        if let Some(last) = joined.last_mut() {
            let seam = line[s.0.saturating_sub(4)..(s.0 + 2).min(line.len())]
                .iter()
                .map(|m| m.level)
                .fold(f32::MAX, f32::min);
            let around = line[last.0..s.1]
                .iter()
                .map(|m| m.level)
                .fold(f32::MIN, f32::max);
            let same = (span_pitch(line, *last) - span_pitch(line, s)).abs() < 0.5;
            if same && last.1 == s.0 && seam > around - 7.0 {
                last.1 = s.1;
                continue;
            }
        }
        joined.push(s);
    }
    joined
}

/// Strokes per second if a stretch of sound trembles evenly.
fn tremble(x: &[f64], from: f32, to: f32) -> Option<f32> {
    let hop = 192; // 4 ms
    let (a, b) = ((from * SAMPLE_RATE as f32) as usize, (to * SAMPLE_RATE as f32) as usize);
    let part = x.get(a..b.min(x.len()))?;
    let level: Vec<f64> = part
        .chunks(hop)
        .map(|c| (c.iter().map(|v| v * v).sum::<f64>() / c.len() as f64 + 1e-12).log10() * 10.0)
        .collect();
    if level.len() < 100 {
        return None;
    }
    let soft: Vec<f64> = level
        .windows(5)
        .map(|w| w.iter().sum::<f64>() / 5.0)
        .collect();
    // only what moves faster than the phrase itself
    let swing: Vec<f64> = (0..soft.len())
        .map(|i| {
            let near = &soft[i.saturating_sub(25)..(i + 26).min(soft.len())];
            (soft[i] - near.iter().sum::<f64>() / near.len() as f64).clamp(-8.0, 8.0)
        })
        .collect();
    let size = (swing.iter().map(|v| v * v).sum::<f64>() / swing.len() as f64).sqrt();
    let alike = |lag: usize| {
        let n = swing.len() - lag;
        swing[..n]
            .iter()
            .zip(&swing[lag..])
            .map(|(p, q)| p * q)
            .sum::<f64>()
            / n as f64
            / (size * size + 1e-9)
    };
    // 16 down to 7 strokes per second; slower swings are vibrato or notes
    let best = (15..=36).max_by(|&p, &q| alike(p).total_cmp(&alike(q)))?;
    let crest = alike(best) > alike(best - 3) && alike(best) > alike(best + 3);
    (size > 1.4 && crest && alike(best) > 0.25).then(|| 250.0 / best as f32)
}

/// Quick strokes on one pitch are one trembling note.
fn gather_tremolo(notes: Vec<Note>, x: &[f64], origin: f32) -> Vec<Note> {
    let mut out: Vec<Note> = Vec::with_capacity(notes.len());
    let mut i = 0;
    while i < notes.len() {
        let mut j = i + 1;
        while j < notes.len()
            && notes[j - 1].length < 0.7
            && notes[j].length < 0.8
            && (notes[j].midi - notes[i].midi).abs() < 0.5
            && notes[j].start - (notes[j - 1].start + notes[j - 1].length) < 0.08
        {
            j += 1;
        }
        let mut n = notes[i];
        let last = notes[j - 1];
        let end = last.start + last.length;
        if let Some(rate) = tremble(x, origin + n.start, origin + end).filter(|_| end - n.start > 0.45) {
            n.length = end - n.start;
            n.articulation = Articulation::Tremolo(rate);
            n.vibrato = 0.0;
            out.push(n);
            i = j;
        } else {
            out.push(n);
            i += 1;
        }
    }
    out
}
