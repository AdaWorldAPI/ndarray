//! A bowed violin as a preset: physical string and body, phrasing, and a player
//! who hears himself.
//!
//! ```text
//! Phrase ──► Player (hand, habits, memory) ──► BowFrame, 1 kHz ──► Violin ──► sound
//!               ▲                                                             │
//!               └──── Ear: pitch, loudness, fullness, felt qualities ◄────────┘
//! recording ──► transcribe ──► Phrase
//! ```
//!
//! Three loops run at three speeds. Inside a long note the finger follows the
//! heard pitch ([`Player::attentive`]). From take to take the player remembers
//! what it heard ([`Player::rehearse`]) and what sounded fuller
//! ([`Player::practise`]). Over the whole phrase it steers its bearing towards a
//! wanted feeling ([`Player::feel`]).
//!
//! Three hands are ready to use: the light, airy one of the approved recordings
//! (the default); [`NoteMemory::full_tone`], whose heavier arm makes the string slip
//! once per period on most notes; and [`NoteMemory::confident`], which adds drive
//! and follows a [`Phrase::shaped`] curve from pp to ff. [`Performance::slips`]
//! tells them apart.
//!
//! [`ViolinPreset::cello`] is the same string and bow on a larger body. [`Player`] and
//! [`Phrase`] were written for the violin; a cello is played with [`BowFrame`]s.
//!
//! Status: exploratory. The tone was tuned by a listener on a physical model, not
//! fitted to a measured instrument, and one string sounds at a time: no double
//! stops, no plucking.

mod body;
mod ear;
mod engine;
mod learn;
mod motion;
mod phrase;
mod player;
mod preset_modes;
mod rng;
#[cfg(test)]
mod tests;

pub use ear::{Ear, HeardNote, Qualia};
pub use engine::{BowFrame, Rotation, Violin, ViolinPreset, FRAME, SAMPLE_RATE};
pub use learn::transcribe;
pub use phrase::{Articulation, Dynamic, Note, Pattern, Phrase};
pub use player::{ArmCurve, Bearing, Feeling, Grip, NoteMemory, Performance, Player, Reflection};
pub use preset_modes::{ModeRow, EARTHY_MODES, GOLDEN_MODES};
