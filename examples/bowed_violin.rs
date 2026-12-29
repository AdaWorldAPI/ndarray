//! A short original study for the bowed violin preset.
//!
//! `cargo run --release --example bowed_violin -- out.wav`
//! `cargo run --release --example bowed_violin -- out.wav line.f32 44100`
//!
//! Without a recording the player rehearses a study that uses every articulation.
//! With one (raw mono `f32`, little endian, and its sample rate) it writes down
//! the melody it hears, rehearses it, and plays it back.

use std::io::{Error, ErrorKind};

use ndarray::hpc::audio::bowed::{transcribe, Articulation::*, Dynamic, Pattern, Phrase, Player, ViolinPreset};

fn study() -> Phrase {
    Phrase::new(84.0)
        .dynamic(0.45)
        .arpeggio(&[57.0, 62.0, 65.0, 69.0], Pattern::Golden, 8, 0.25, Spiccato)
        .arpeggio(&[58.0, 62.0, 65.0, 70.0], Pattern::UpDown, 8, 0.25, Spiccato)
        .dynamic(0.55)
        .notes(&[(69.0, 1.5), (70.0, 0.5), (69.0, 0.5), (67.0, 0.5), (65.0, 1.0)], Legato)
        .notes(&[(64.0, 0.5), (65.0, 0.5), (67.0, 0.5), (64.0, 0.5)], Detache)
        .dynamic(0.6)
        .notes(&[(62.0, 0.5), (62.0, 0.25), (63.0, 0.25), (65.0, 0.5), (63.0, 0.5)], Staccato)
        .dynamic(0.75)
        .notes(&[(74.0, 1.0), (72.0, 1.0), (70.0, 1.0), (69.0, 1.0)], Martele)
        .dynamic(0.5)
        .note(63.0, 2.0, Tremolo(8.0))
        .note(
            64.0,
            1.0,
            Trill {
                semitones: 1.0,
                rate: 7.5,
            },
        )
        .rest(0.25)
        .dynamic(0.5)
        .vibrato(17.0)
        .note(62.0, 4.0, Detache)
        .shaped(Dynamic::PP, Dynamic::FF, 0.9)
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = args.first().map_or("bowed_violin.wav", String::as_str);
    let phrase = match args.get(1) {
        Some(path) => {
            let raw = std::fs::read(path)?;
            let pcm: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let rate = match args.get(2) {
                Some(r) => r
                    .parse()
                    .map_err(|_| Error::new(ErrorKind::InvalidInput, format!("not a sample rate in Hz: {r}")))?,
                None => 48_000,
            };
            transcribe(&pcm, rate)
        }
        None => study(),
    };
    println!("{} notes, {:.1} s", phrase.notes.len(), phrase.seconds());
    let mut player = Player::confident(ViolinPreset::golden().with_rosin(0.82), 107);
    for (i, r) in player.rehearse(&phrase, 3).iter().enumerate() {
        println!("take {}: {:.1} cents and {:.2} loudness units off", i + 1, r.cents, r.loudness);
    }
    std::fs::write(out, player.play(&phrase).to_wav())
}
