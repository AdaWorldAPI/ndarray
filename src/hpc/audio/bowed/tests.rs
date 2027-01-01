use super::*;
use crate::hpc::audio::bowed::motion::{Goal, Limb};

/// 64 output samples of the reference implementation in C, 110 ms into a plain
/// stroke on A3 without rosin noise, f-holes, open strings or rotation.
#[rustfmt::skip]
const REFERENCE: [f32; 64] = [
    -4.158960e-03, -4.445138e-03, -4.966660e-03, -5.642367e-03, -6.250846e-03, -6.630365e-03, -6.769813e-03, -6.854214e-03,
    -7.139616e-03, -7.808950e-03, -8.835586e-03, -9.980445e-03, -1.089637e-02, -1.130223e-02, -1.112865e-02, -1.054645e-02,
    -9.890601e-03, -9.465525e-03, -9.416200e-03, -9.569985e-03, -9.855329e-03, -1.025273e-02, -1.043844e-02, -1.024308e-02,
    -9.812994e-03, -9.421974e-03, -9.336612e-03, -9.696879e-03, -1.039183e-02, -1.070042e-02, -1.027508e-02, -9.203853e-03,
    -7.657466e-03, -5.892497e-03, -4.082534e-03, -2.356042e-03, -7.815403e-04, 5.350014e-04, 1.489747e-03, 2.002028e-03,
    2.124050e-03, 2.034169e-03, 2.002594e-03, 2.241956e-03, 2.822217e-03, 3.627225e-03, 4.452728e-03, 5.123283e-03,
    5.597857e-03, 5.973903e-03, 6.400071e-03, 7.015409e-03, 7.564940e-03, 7.711185e-03, 7.555857e-03, 7.309490e-03,
    7.202720e-03, 7.376130e-03, 7.832199e-03, 8.312678e-03, 8.664964e-03, 9.031743e-03, 9.391134e-03, 9.631946e-03,
];

fn bare() -> ViolinPreset {
    ViolinPreset {
        grain: 0.0,
        hair: 0.0,
        rub: 0.0,
        f_holes: 0.0,
        open_strings: 0.0,
        rotation: Rotation::Still,
        gain: 1.0,
        room: 0.0,
        ..ViolinPreset::golden()
    }
}

fn stroke(t: f32) -> BowFrame {
    BowFrame {
        pitch_hz: 220.0,
        speed: 0.45 * (t / 0.03).min(1.0),
        force: (t / 0.02).min(1.0),
        contact: 0.145,
        string: 0.37,
    }
}

#[test]
fn string_and_body_match_the_reference() {
    let mut violin = Violin::new(&bare(), 1);
    let mut out = Vec::new();
    let mut block = [[0.0f32; 2]; FRAME];
    for ms in 0..115 {
        // the C program leaves its string 3.6 samples (at 192 kHz) shorter
        let bow = BowFrame {
            pitch_hz: 1.0 / (1.0 / 220.0 - 3.6 / 192_000.0),
            ..stroke(ms as f32 * 1e-3)
        };
        violin.render(bow, &mut block);
        out.extend(block.iter().map(|s| s[0]));
    }
    // the first frame only moves the bow into place
    let mine = &out[FRAME + 5280..FRAME + 5344];
    let power: f32 = REFERENCE.iter().map(|v| v * v).sum();
    let miss: f32 = REFERENCE
        .iter()
        .zip(mine)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    assert!((miss / power).sqrt() < 0.01, "relative error {}", (miss / power).sqrt());
}

#[test]
fn a_heavy_bow_slips_once_per_period_and_a_light_one_more_often() {
    let slips = |force: f32| {
        let mut violin = Violin::new(&bare(), 1);
        let mut block = [[0.0f32; 2]; FRAME];
        let bow = |t: f32| BowFrame {
            force: force * (t / 0.02).min(1.0),
            ..stroke(t)
        };
        for ms in 0..250 {
            violin.render(bow(ms as f32 * 1e-3), &mut block);
        }
        let before = violin.slips();
        for _ in 0..200 {
            violin.render(bow(1.0), &mut block);
        }
        (violin.slips() - before) as f32 / (0.2 * 220.0)
    };
    let (full, light) = (slips(2.0), slips(0.5));
    assert!((full - 1.0).abs() < 0.05, "{full}");
    assert!(light > 1.8, "{light}");
}

#[test]
fn rotation_touches_the_sound_and_not_the_string() {
    let run = |rotation| {
        let mut violin = Violin::new(
            &ViolinPreset {
                rotation,
                ..ViolinPreset::golden()
            },
            3,
        );
        let mut block = [[0.0f32; 2]; FRAME];
        for ms in 0..120 {
            violin.render(stroke(ms as f32 * 1e-3), &mut block);
        }
        (violin.slips(), block)
    };
    let (still, golden, locked) = (run(Rotation::Still), run(Rotation::Golden), run(Rotation::Locked));
    assert_eq!(still.0, golden.0);
    assert_eq!(still.0, locked.0);
    assert_ne!(still.1, golden.1);
    assert_ne!(golden.1, locked.1);
    // both ears hear the same thing only while the body stands still, apart from the f-holes
    let bare_still = {
        let mut v = Violin::new(&bare(), 3);
        let mut b = [[0.0f32; 2]; FRAME];
        for ms in 0..60 {
            v.render(stroke(ms as f32 * 1e-3), &mut b);
        }
        b
    };
    assert!(bare_still.iter().all(|s| s[0] == s[1]));
}

#[test]
fn nonsense_input_stays_finite_and_a_lifted_bow_is_silent() {
    let mut violin = Violin::new(&ViolinPreset::golden(), 1);
    let mut block = [[1.0f32; 2]; FRAME];
    violin.render(BowFrame::rest(440.0), &mut block);
    assert!(block.iter().flatten().all(|v| *v == 0.0));
    for (i, bad) in [f32::NAN, f32::INFINITY, -1e30, 1e30]
        .iter()
        .cycle()
        .take(40)
        .enumerate()
    {
        let f = BowFrame {
            pitch_hz: *bad,
            speed: if i % 2 == 0 { *bad } else { 0.4 },
            force: *bad,
            contact: *bad,
            string: *bad,
        };
        violin.render(f, &mut block);
        assert!(block.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn limb_rises_in_the_asked_time() {
    let mut limb = Limb::new(
        0.0,
        vec![Goal {
            at: 0.0,
            value: 1.0,
            rise: 0.080,
        }],
    );
    let way: Vec<f64> = (0..400).map(|k| limb.step(k as f64 * 1e-3)).collect();
    let at = |level: f64| way.iter().position(|v| *v >= level).unwrap() as i32;
    assert!((at(0.9) - at(0.1) - 80).abs() <= 1);
    assert!(way.windows(2).all(|w| w[1] >= w[0]));
}

#[test]
fn arpeggio_patterns() {
    let chord = [1.0, 2.0, 3.0, 4.0];
    let line = |p| {
        let phrase = Phrase::new(60.0).arpeggio(&chord, p, 8, 0.25, Articulation::Spiccato);
        phrase
            .notes
            .iter()
            .map(|n| n.midi as u8)
            .collect::<Vec<_>>()
    };
    assert_eq!(line(Pattern::Up), [1, 2, 3, 4, 1, 2, 3, 4]);
    assert_eq!(line(Pattern::Down), [4, 3, 2, 1, 4, 3, 2, 1]);
    assert_eq!(line(Pattern::UpDown), [1, 2, 3, 4, 3, 2, 1, 2]);
    assert_eq!(line(Pattern::Converge), [1, 4, 2, 3, 1, 4, 2, 3]);
    let golden = line(Pattern::Golden);
    assert!((1..=4).all(|n| golden.contains(&n)));
    assert!(golden.windows(2).all(|w| w[0] != w[1]));
    assert!(Phrase::new(60.0)
        .arpeggio(&[], Pattern::Up, 8, 0.25, Articulation::Legato)
        .notes
        .is_empty());
}

#[test]
fn ear_notices_a_jump_into_the_octave() {
    let tone = |parts: &[(f32, f32)]| -> Vec<f32> {
        (0..7200)
            .map(|i| {
                parts
                    .iter()
                    .map(|(h, a)| a * (i as f32 * h * 0.0575959).sin())
                    .sum()
            })
            .collect()
    };
    let full = Ear::new().note(&tone(&[(1.0, 0.1), (2.0, 0.05), (3.0, 0.06)]), 440.0);
    let jumped = Ear::new().note(&tone(&[(2.0, 0.1), (4.0, 0.05)]), 440.0);
    assert!(full.hollow < 0.5 && jumped.hollow > 0.95);
    assert!(full.fullness() > jumped.fullness());
}

#[test]
fn a_seed_repeats_a_player_and_not_a_take() {
    let phrase = Phrase::new(120.0).note(62.0, 0.3, Articulation::Detache);
    let mut a = Player::new(ViolinPreset::golden(), 5);
    let mut b = Player::new(ViolinPreset::golden(), 5);
    let first = a.play(&phrase);
    assert_eq!(first.audio, b.play(&phrase).audio);
    assert_ne!(first.audio, a.play(&phrase).audio);
    let loud = Performance {
        audio: vec![[2.0, -1.0]; 3],
        ..first
    };
    let wav = loud.to_wav();
    assert_eq!(wav.len(), 44 + 12);
    let left = i16::from_le_bytes([wav[44], wav[45]]);
    let right = i16::from_le_bytes([wav[46], wav[47]]);
    assert!((31_120..=31_130).contains(&left) && (right as i32 * -2 - left as i32).abs() < 3);
}

#[test]
fn listening_to_oneself_corrects_the_finger() {
    let phrase = Phrase::new(100.0).notes(&[(57.0, 0.4), (60.0, 0.4), (64.0, 0.4)], Articulation::Detache);
    let (mut before, mut after) = (0.0, 0.0);
    for seed in 200..204 {
        let heard = Player::new(ViolinPreset::golden(), seed).rehearse(&phrase, 2);
        before += heard[0].cents;
        after += heard[1].cents;
    }
    assert!(after < 0.75 * before, "{before} -> {after}");
}

#[test]
fn the_full_hand_draws_a_fuller_tone() {
    let phrase = Phrase::new(100.0).notes(&[(57.0, 0.5), (62.0, 0.5), (69.0, 0.5)], Articulation::Detache);
    let full = |hand| {
        (0..4)
            .flat_map(|seed| {
                let mut p = Player::new(ViolinPreset::golden(), seed);
                p.hand = hand;
                p.play(&phrase).slips
            })
            .filter(|s| (s - 1.0).abs() < 0.15)
            .count()
    };
    let (heavy, light) = (full(NoteMemory::full_tone()), full(NoteMemory::default()));
    assert!(heavy >= light + 5, "{heavy} against {light} of 12");
}

#[test]
fn a_line_is_written_down() {
    // plain synthetic voice with a slur, a repeated note and a rest
    let rate = 44_100.0f32;
    let mut pcm = Vec::new();
    let mut turn = 0.0f32;
    for (midi, seconds, gap) in [(62.0f32, 0.4f32, 0.0f32), (65.0, 0.4, 0.06), (65.0, 0.3, 0.5), (69.0, 0.6, 0.0)] {
        let n = (seconds * rate) as usize;
        for i in 0..n {
            turn = (turn + 440.0 * 2f32.powf((midi - 69.0) / 12.0) / rate).fract();
            let end = if gap > 0.0 {
                ((n - i) as f32 / 600.0).min(1.0)
            } else {
                1.0
            };
            let v: f32 = (1..6)
                .map(|h| (6.283_185 * turn * h as f32).sin() / h as f32)
                .sum();
            pcm.push(0.1 * end * v);
        }
        pcm.extend(std::iter::repeat_n(0.0, (gap * rate) as usize));
    }
    let phrase = transcribe(&pcm, 44_100);
    let midi: Vec<i32> = phrase.notes.iter().map(|n| n.midi.round() as i32).collect();
    assert_eq!(midi, [62, 65, 65, 69]);
    assert_eq!(phrase.notes[1].articulation, Articulation::Legato);
    let starts: Vec<f32> = phrase.notes.iter().map(|n| n.start).collect();
    for (a, b) in starts.iter().zip([0.0, 0.4, 0.86, 1.66]) {
        assert!((a - b).abs() < 0.03, "{starts:?}");
    }
    assert!(transcribe(&[], 48_000).notes.is_empty());
    assert!(transcribe(&vec![0.0; 48_000], 48_000).notes.is_empty());
}

#[test]
fn a_piece_finds_its_own_curve_and_the_arm_can_follow_it() {
    let line = [(57.0, 1.0), (60.0, 1.0), (64.0, 1.0), (69.0, 2.0), (65.0, 1.0), (60.0, 1.0), (57.0, 2.0)];
    let plain = Phrase::new(120.0).notes(&line, Articulation::Legato);
    let shaped = plain.clone().shaped(Dynamic::PP, Dynamic::FF, 1.0);
    let d: Vec<f32> = shaped.notes.iter().map(|n| n.dynamic).collect();
    assert!((d.iter().copied().fold(f32::MAX, f32::min) - Dynamic::PP).abs() < 1e-3);
    assert!((d[3] - Dynamic::FF).abs() < 1e-3);
    assert!(d[..4].windows(2).all(|w| w[1] > w[0]) && d[3..6].windows(2).all(|w| w[1] < w[0]), "{d:?}");
    // no drama, no curve
    let flat = plain.shaped(Dynamic::PP, Dynamic::FF, 0.0);
    assert!(flat
        .notes
        .iter()
        .all(|n| (n.dynamic - flat.notes[0].dynamic).abs() < 1e-6));
    let level = |dynamic| {
        let phrase = Phrase::new(60.0)
            .dynamic(dynamic)
            .note(62.0, 0.5, Articulation::Detache);
        let mut p = Player::new(ViolinPreset::golden(), 9);
        p.hand = NoteMemory::confident();
        let m = p.play(&phrase).mono();
        let part = &m[19_200..31_200];
        10.0 * (part.iter().map(|v| v * v).sum::<f32>() / part.len() as f32).log10()
    };
    assert!(level(Dynamic::FF) - level(Dynamic::PP) > 12.0);
}

#[test]
fn a_short_string_wants_a_lighter_arm() {
    let arm = ArmCurve::by_ear();
    assert_eq!(arm.at(40.0), arm.at(55.0));
    assert_eq!(arm.at(99.0), arm.at(87.0));
    let half = arm.at(81.0).1;
    assert!((half - 0.5 * (arm.at(79.0).1 + arm.at(83.0).1)).abs() < 1e-5);
}

#[test]
fn a_string_is_pushed_until_it_flows_and_not_beyond() {
    let phrase = Phrase::new(60.0).notes(&[(81.0, 0.3), (84.0, 0.3), (86.0, 0.3)], Articulation::Detache);
    let play = |grip: Grip| {
        let (mut rough, mut full) = (0.0, 0);
        for seed in 0..3 {
            let mut p = Player::confident(ViolinPreset::golden(), seed);
            p.grip = grip;
            let take = p.play(&phrase);
            rough += p
                .listen(&phrase, &take)
                .iter()
                .map(|h| h.rough)
                .sum::<f32>()
                / 9.0;
            full += take
                .slips
                .iter()
                .filter(|s| (**s - 1.0).abs() < 0.15)
                .count();
        }
        (rough, full)
    };
    let Grip::Yield { flow, push } = Player::confident(ViolinPreset::golden(), 0).grip else {
        panic!("the confident player feels for the flowing point");
    };
    let right = play(Grip::Yield { flow, push });
    let timid = play(Grip::Yield {
        flow: 0.4 * flow,
        push: 1.0,
    });
    let crushed = play(Grip::Yield { flow: 3.0 * flow, push });
    assert!(right.1 >= 8, "{right:?}");
    assert!(timid.1 + 3 < right.1, "{timid:?}");
    assert!(crushed.0 > 1.5 * right.0, "{crushed:?} {right:?}");
}

#[test]
fn notes_sound_at_their_written_pitch() {
    for midi in [57.0f32, 69.0, 81.0, 86.0] {
        let hz = 440.0 * 2f32.powf((midi - 69.0) / 12.0);
        let mut violin = Violin::new(&bare(), 1);
        let mut block = [[0.0f32; 2]; FRAME];
        let mut out = Vec::new();
        for ms in 0..300 {
            let t = ms as f32 * 1e-3;
            let bow = BowFrame {
                pitch_hz: hz,
                force: 1.6 * (t / 0.02).min(1.0),
                ..stroke(t)
            };
            violin.render(bow, &mut block);
            out.extend(block.iter().map(|s| s[0]));
        }
        let heard = Ear::new().note(&out[7200..], hz);
        assert!(heard.pitched, "{midi}: no pitch");
        let cents = heard.cents;
        assert!(cents.abs() < 6.0, "{midi}: {cents}");
    }
}

#[test]
fn a_new_finger_does_not_slide() {
    // slurred fourths and fifths: in the first 30 ms of the new note the ear may find
    // no clear pitch yet, but never one in between
    let line = [(62.0, 0.4), (69.0, 0.4), (64.0, 0.4), (71.0, 0.4)];
    let phrase = Phrase::new(60.0).notes(&line, Articulation::Legato);
    for seed in 0..3 {
        let mut p = Player::confident(ViolinPreset::golden(), seed);
        let take = p.play(&phrase);
        let mono = take.mono();
        for (note, start) in phrase.notes.iter().zip(&take.starts).skip(1) {
            let from = (start * SAMPLE_RATE as f32) as usize;
            let cents = Ear::new().note(&mono[from..from + 1440], note.hz()).cents;
            assert!(cents.abs() < 50.0, "seed {seed}, {}: {cents}", note.midi);
        }
    }
}

#[test]
fn the_room_is_quiet_late_and_has_no_echo_of_its_own() {
    let play = |room: f64| {
        let mut violin = Violin::new(&ViolinPreset { room, ..bare() }, 1);
        let mut out = Vec::new();
        let mut block = [[0.0f32; 2]; FRAME];
        for ms in 0..500 {
            violin.render(stroke(ms as f32 * 1e-3), &mut block);
            out.extend(block.iter().map(|s| s[0]));
        }
        out
    };
    let (dry, wet) = (play(0.0), play(1.0));
    // nothing comes back before 25 ms
    assert_eq!(dry[..1200], wet[..1200]);
    let power = |x: &mut dyn Iterator<Item = f32>| x.map(|v| v * v).sum::<f32>();
    let late = power(&mut dry.iter().zip(&wet).skip(12_000).map(|(a, b)| b - a));
    let all = power(&mut dry.iter().skip(12_000).copied());
    let level = 10.0 * (late / all).log10();
    assert!((-32.0..-14.0).contains(&level), "{level} dB");
}

#[test]
fn golden_and_earthy_ground_add_up() {
    let low = |preset: ViolinPreset| {
        let sum: f64 = preset
            .modes
            .iter()
            .filter(|m| m[0] < 420.0)
            .map(|m| m[2] * m[3])
            .sum();
        sum.abs()
    };
    let (golden, both) = (low(ViolinPreset::golden()), low(ViolinPreset::golden_earth()));
    assert!(both > 0.6 * golden, "{both} against {golden}");
}

#[test]
fn what_was_learned_for_one_phrase_stays_with_it() {
    let line = |a: f32, b: f32| Phrase::new(120.0).notes(&[(a, 0.5), (b, 0.5)], Articulation::Detache);
    let (first, second) = (line(57.0, 60.0), line(64.0, 62.0));
    let mut player = Player::new(ViolinPreset::golden(), 5);
    let fresh = player.clone().play(&second).audio;
    player.rehearse(&first, 0);
    player.memory = vec![
        NoteMemory {
            cents: 60.0,
            ..player.hand
        };
        2
    ];
    let heard = player.imagine(&first);
    player.reflect(&first, &heard, &heard);
    assert_eq!(player.clone().play(&second).audio, fresh);
    // softer or louder, it is still the same tune
    assert_ne!(player.clone().play(&first).audio, Player::new(ViolinPreset::golden(), 5).play(&first).audio);
}

#[test]
fn silence_is_not_in_tune_and_teaches_nothing() {
    let phrase = Phrase::new(60.0).note(57.0, 0.5, Articulation::Detache);
    let mut player = Player::new(ViolinPreset::golden(), 5);
    let imagined = player.imagine(&phrase);
    assert!(imagined[0].pitched);
    let silence = Ear::new().phrase(&vec![0.0; 48_000], &phrase, &[0.0]);
    assert!(!silence[0].pitched);
    player.reflect(&phrase, &silence, &imagined);
    assert_eq!(player.memory, [player.hand]);
}

#[test]
fn the_ear_catches_soft_notes_and_the_very_end() {
    let tone = |hz: f32, amp: f32, n: usize| {
        (0..n).map(move |i| {
            let t = i as f32 / 48_000.0;
            let end = n as f32 / 48_000.0 - t;
            amp * (core::f32::consts::TAU * hz * t).sin() * (t.min(end) * 100.0).min(1.0)
        })
    };
    let gap = || core::iter::repeat_n(0.0f32, 9_600);
    let pcm: Vec<f32> = tone(440.0, 0.5, 24_000)
        .chain(gap())
        .chain(tone(523.25, 0.005, 24_000))
        .collect();
    let heard = transcribe(&pcm, 48_000);
    let pitch: Vec<i32> = heard.notes.iter().map(|n| n.midi.round() as i32).collect();
    assert_eq!(pitch, [69, 72]);
    // 80 ms and not a sample of silence after it
    let short: Vec<f32> = tone(440.0, 0.3, 3_840).collect();
    assert_eq!(transcribe(&short, 48_000).notes.len(), 1);
}

#[test]
fn a_phrase_without_length_keeps_finite_dynamics() {
    let p = Phrase::new(60.0)
        .notes(&[(57.0, 0.0), (60.0, 0.0)], Articulation::Detache)
        .shaped(Dynamic::PP, Dynamic::FF, 1.0);
    assert!(p.notes.iter().all(|n| n.dynamic.is_finite()));
}

#[test]
fn a_cello_sings_on_its_four_strings() {
    for (hz, string) in [(65.41f32, 1.1f32), (98.0, 0.9), (146.83, 0.7), (220.0, 0.55)] {
        let (speed, contact) = (0.35, 0.13);
        // the force at which the string slips once per period, and a little more
        let force = 1.4 * 0.36 * (440.0 / hz).powf(0.3) * 2.0 * string * speed / (0.52 * contact);
        let mut cello = Violin::new(
            &ViolinPreset {
                room: 0.0,
                ..ViolinPreset::cello()
            },
            3,
        );
        let mut block = [[0.0f32; 2]; FRAME];
        let mut sound = Vec::new();
        let mut before = 0;
        for ms in 0..1500 {
            let ease = (ms as f32 / 40.0).min(1.0);
            let bow = BowFrame {
                pitch_hz: hz,
                speed: speed * ease,
                force: force * ease,
                contact,
                string,
            };
            cello.render(bow, &mut block);
            if ms == 499 {
                before = cello.slips();
            }
            if ms >= 500 {
                sound.extend(block.iter().map(|s| f64::from(s[0])));
            }
        }
        let slips = (cello.slips() - before) as f32 / hz;
        assert!((slips - 1.0).abs() < 0.1, "{hz} Hz: {slips} slips a period");
        // the third partial stands where it belongs and not a third of a tone beside it
        let power = |cents: f64| {
            let w = core::f64::consts::TAU * 3.0 * f64::from(hz) * 2f64.powf(cents / 1200.0) / SAMPLE_RATE as f64;
            let n = sound.len() as f64;
            let (c, s) = sound.iter().enumerate().fold((0.0, 0.0), |(c, s), (i, x)| {
                let x = x * (core::f64::consts::PI * i as f64 / n).sin().powi(2);
                (c + x * (w * i as f64).cos(), s + x * (w * i as f64).sin())
            });
            c * c + s * s
        };
        assert!(power(0.0) > 4.0 * power(35.0).max(power(-35.0)), "{hz} Hz is out of tune");
    }
}

#[test]
fn a_cello_is_deeper_than_a_violin() {
    let (violin, cello) = (ViolinPreset::golden(), ViolinPreset::cello());
    assert_eq!(violin.modes.len(), cello.modes.len());
    assert!(cello.modes.is_sorted_by(|a, b| a[0] <= b[0]));
    assert!((cello.modes[0][0] - 105.0).abs() < 1.0, "{}", cello.modes[0][0]);
    assert!(cello
        .tuning
        .iter()
        .zip(violin.tuning)
        .all(|(c, v)| *c < v / 2.9));
}

#[test]
fn a_cello_s_strings_feel_each_other() {
    // how much is left 0.3 s after the bow, against the note itself, in dB
    let left = |hz: f32, shared: bool| {
        let mut preset = ViolinPreset {
            room: 0.0,
            ..ViolinPreset::cello()
        };
        if !shared {
            preset.shared = [0.0; 4];
        }
        let mut cello = Violin::new(&preset, 3);
        let mut block = [[0.0f32; 2]; FRAME];
        let mut level = |from: usize, to: usize| {
            let mut sum = 0.0;
            for ms in from..to {
                let ease = (ms as f32 / 40.0).min(1.0) * ((1000.0 - ms as f32) / 30.0).clamp(0.0, 1.0);
                let (speed, force) = (0.35 * ease, 5.5 * ease);
                cello.render(
                    BowFrame {
                        pitch_hz: hz,
                        speed,
                        force,
                        contact: 0.13,
                        string: 0.7,
                    },
                    &mut block,
                );
                sum += block.iter().map(|s| f64::from(s[0]).powi(2)).sum::<f64>();
            }
            sum / (to - from) as f64
        };
        level(0, 700);
        let note = level(700, 900);
        level(900, 1250);
        10.0 * (level(1250, 1350) / note).log10()
    };
    // G3 is an octave above the open G and a partial of the open C; F sharp is neither
    let (g, alone, f_sharp) = (left(196.0, true), left(196.0, false), left(185.0, true));
    assert!(g > alone + 4.0 && g > f_sharp + 4.0, "G {g}, without the others {alone}, F sharp {f_sharp}");
}
