//! Learning that has to prove itself: predict, commit, observe, compare, adopt.
//!
//! A learner says what it expects *before* it can see the answer. A simple rival,
//! usually "the last value again", answers the same question. Only when the learner
//! wins by more than chance over **independent** groups is it worth adopting, and
//! the result becomes a [`NarsTruth`] that belief revision can use.
//!
//! ```text
//! commit(group, own, rival) ──► Committed ──observe(truth)──► Outcome ──► Ledger ──► Verdict ──► NarsTruth
//! ```
//!
//! The order is kept by the types: an [`Outcome`] exists only through
//! [`Committed::observe`], and what was committed can no longer be changed.
//!
//! The learner may be anything that yields numbers: a formula, an online regression,
//! a recurrent cell, an ONNX model run elsewhere. This module knows none of them.
//!
//! # What counts as a group
//!
//! The test flips the sign of whole groups, so each must be an experiment of its own.
//! One run listed twelve times always agrees with itself and would reach
//! `p = 2 / 2^12` for any effect, however small. Copied groups are therefore refused.
//! Groups that differ, but hardly, are reported as [`Verdict::independent`]` = false`:
//! they never lead to adoption and weigh as much as a single observation.
//!
//! # Example
//!
//! ```
//! use ndarray::hpc::evidence::{commit, Ledger, Prediction, Terms};
//!
//! let mut ledger = Ledger::new();
//! for group in 0..12u32 {
//!     let level = 1.0 + 0.3 * group as f64;
//!     for step in 1..20 {
//!         let truth = level * step as f64;
//!         // the learner has understood the rise, the rival repeats the last value
//!         let own = Prediction::Point(truth + 0.1 * level);
//!         let rival = Prediction::Point(level * (step - 1) as f64);
//!         ledger.record(commit(group, Some(own), rival)?.observe(truth)?);
//!     }
//! }
//! let verdict = ledger.verdict(&Terms::default())?;
//! assert!(verdict.adopted);
//! assert_eq!((verdict.wins, verdict.losses), (12, 0));
//! assert!(verdict.truth().is_positive());
//! # Ok::<(), ndarray::hpc::evidence::Refused>(())
//! ```

use std::collections::BTreeMap;

use crate::hpc::holo::SplitMix64;
use crate::hpc::nars::NarsTruth;
use crate::simd::F64x8;

/// Up to this many groups every sign pattern is counted, beyond it they are drawn.
pub const EXACT_GROUPS: usize = 20;
/// Sign patterns drawn when there are too many to count.
const DRAWS: usize = 100_000;

/// Why no answer is given.
#[derive(Clone, Debug, PartialEq)]
pub enum Refused {
    /// There is nothing to judge.
    Empty,
    /// A number is NaN or infinite.
    NotFinite,
    /// The bounds of an interval are out of order or leave no room.
    Interval,
    /// A term lies outside its range.
    Terms(&'static str),
    /// Points and intervals were mixed; they are scored differently.
    Mixed,
    /// Two groups hold the same observations, so one is a copy of the other.
    Copied(u32, u32),
}

impl core::fmt::Display for Refused {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Refused::Empty => write!(f, "there is nothing to judge"),
            Refused::NotFinite => write!(f, "a number is not finite"),
            Refused::Interval => write!(f, "an interval must be ordered and wider than zero"),
            Refused::Terms(what) => write!(f, "{what} is out of range"),
            Refused::Mixed => write!(f, "points and intervals cannot be compared"),
            Refused::Copied(a, b) => write!(f, "groups {a} and {b} agree in every number: one is a copy"),
        }
    }
}

impl std::error::Error for Refused {}

/// What somebody expects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prediction {
    /// One number, scored by its distance to the truth.
    Point(f64),
    /// A range meant to hold the truth nine times out of ten, scored by its width
    /// plus twenty times the distance by which the truth lies outside.
    Range {
        /// Lower bound.
        low: f64,
        /// Upper bound.
        high: f64,
    },
}

impl Prediction {
    fn check(self) -> Result<Self, Refused> {
        match self {
            Prediction::Point(x) if !x.is_finite() => Err(Refused::NotFinite),
            Prediction::Range { low, high } if !(low.is_finite() && high.is_finite()) => Err(Refused::NotFinite),
            Prediction::Range { low, high } if low >= high => Err(Refused::Interval),
            fine => Ok(fine),
        }
    }

    /// How far off this was, zero being perfect.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::evidence::Prediction;
    ///
    /// assert_eq!(Prediction::Point(2.0).loss(5.0), 3.0);
    /// let range = Prediction::Range { low: 0.0, high: 4.0 };
    /// assert_eq!(range.loss(1.0), 4.0);
    /// assert_eq!(range.loss(5.0), 24.0);
    /// ```
    pub fn loss(self, truth: f64) -> f64 {
        match self {
            Prediction::Point(x) => (x - truth).abs(),
            Prediction::Range { low, high } => high - low + 20.0 * ((low - truth).max(0.0) + (truth - high).max(0.0)),
        }
    }

    fn is_point(self) -> bool {
        matches!(self, Prediction::Point(_))
    }
}

/// A prediction that can no longer be changed and waits for the answer.
#[derive(Debug)]
#[must_use = "a committed prediction counts only once the truth is observed"]
pub struct Committed {
    group: u32,
    own: Option<Prediction>,
    rival: Prediction,
}

/// Commit to a prediction before the truth is known. `None` means "I do not know".
///
/// The rival's answer is fixed at the same moment, so neither can be tuned later.
pub fn commit(group: u32, own: Option<Prediction>, rival: Prediction) -> Result<Committed, Refused> {
    let own = own.map(Prediction::check).transpose()?;
    let rival = rival.check()?;
    if own.is_some_and(|o| o.is_point() != rival.is_point()) {
        return Err(Refused::Mixed);
    }
    Ok(Committed { group, own, rival })
}

impl Committed {
    /// Open the envelope: compare what was expected with what happened.
    pub fn observe(self, truth: f64) -> Result<Outcome, Refused> {
        if !truth.is_finite() {
            return Err(Refused::NotFinite);
        }
        let rival = self.rival.loss(truth);
        Ok(Outcome {
            group: self.group,
            // not knowing is no better and no worse than asking the rival
            own: self.own.map_or(rival, |o| o.loss(truth)),
            rival,
            answered: self.own.is_some(),
            print: [truth.to_bits(), print(self.own), print(Some(self.rival))],
        })
    }
}

/// One committed prediction and how it turned out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    group: u32,
    own: f64,
    rival: f64,
    answered: bool,
    // what was asked, said and seen, to tell a repeated run from an equal score
    print: [u64; 3],
}

/// A prediction as one word, equal only for equal predictions (up to hashing).
fn print(p: Option<Prediction>) -> u64 {
    let mix = |x: u64| SplitMix64(x).next();
    match p {
        None => 1,
        Some(Prediction::Point(x)) => mix(x.to_bits()),
        Some(Prediction::Range { low, high }) => mix(mix(low.to_bits()) ^ high.to_bits()),
    }
}

/// What is asked of a learner before it is adopted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Terms {
    /// Largest acceptable chance that luck alone looks this good.
    pub alpha: f64,
    /// Smallest share of questions the learner must answer.
    pub answered: f64,
    /// Smallest spread of the rival's loss between groups, relative to its mean,
    /// for them to count as separate experiments. The default of 5 % is a working
    /// choice, not a derived value.
    pub spread: f64,
    /// Seed of the drawn sign patterns, used only above [`EXACT_GROUPS`].
    pub seed: u64,
}

impl Default for Terms {
    fn default() -> Self {
        Terms {
            alpha: 0.05,
            answered: 0.8,
            spread: 0.05,
            seed: 0,
        }
    }
}

/// All outcomes so far.
#[derive(Clone, Debug, Default)]
pub struct Ledger {
    rows: Vec<Outcome>,
}

/// What the outcomes amount to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verdict {
    /// Mean advantage over the rival, in units of the loss. Positive is better.
    pub gain: f64,
    /// Chance that luck alone looks at least this good (one-sided).
    pub p: f64,
    /// Groups in which the learner was better.
    pub wins: usize,
    /// Groups in which the rival was better.
    pub losses: usize,
    /// Share of questions answered.
    pub answered: f64,
    /// Spread of the rival's loss between groups, relative to its mean.
    pub spread: f64,
    /// Whether the groups differ enough to count as separate experiments.
    pub independent: bool,
    /// Whether every term is met.
    pub adopted: bool,
}

impl Ledger {
    /// An empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one outcome.
    pub fn record(&mut self, outcome: Outcome) {
        self.rows.push(outcome);
    }

    /// Judge everything recorded so far.
    pub fn verdict(&self, terms: &Terms) -> Result<Verdict, Refused> {
        if !(terms.alpha > 0.0 && terms.alpha < 1.0) {
            return Err(Refused::Terms("alpha"));
        }
        if !(0.0..=1.0).contains(&terms.answered) {
            return Err(Refused::Terms("answered"));
        }
        if !(terms.spread >= 0.0 && terms.spread.is_finite()) {
            return Err(Refused::Terms("spread"));
        }
        let mut groups: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for r in &self.rows {
            groups.entry(r.group).or_default().extend([r.own, r.rival]);
        }
        refuse_copies(&self.rows)?;
        let mean = |v: &[f64], from: usize| {
            let part = v.iter().skip(from).step_by(2);
            part.sum::<f64>() / (v.len() / 2) as f64
        };
        let rival: Vec<f64> = groups.values().map(|v| mean(v, 1)).collect();
        let gains: Vec<f64> = groups.values().map(|v| mean(v, 1) - mean(v, 0)).collect();
        let p = sign_flip(&gains, Tail::Better, terms.seed)?;
        let gain = gains.iter().sum::<f64>() / gains.len() as f64;
        let answered = self.rows.iter().filter(|r| r.answered).count() as f64 / self.rows.len() as f64;
        let spread = relative_spread(&rival);
        let independent = gains.len() > 1 && spread >= terms.spread;
        Ok(Verdict {
            gain,
            p,
            wins: gains.iter().filter(|g| **g > 0.0).count(),
            losses: gains.iter().filter(|g| **g < 0.0).count(),
            answered,
            spread,
            independent,
            adopted: independent && gain > 0.0 && p < terms.alpha && answered >= terms.answered,
        })
    }
}

impl Verdict {
    /// The verdict as evidence for "this learner is better than its rival".
    ///
    /// Every independent group is one observation. Groups that are not independent
    /// count as one observation together, so repetition cannot buy confidence.
    ///
    /// # Example
    ///
    /// ```
    /// use ndarray::hpc::evidence::Verdict;
    ///
    /// let twelve = Verdict {
    ///     gain: 1.0, p: 0.0002, wins: 12, losses: 0, answered: 1.0, spread: 0.3, independent: true, adopted: true,
    /// };
    /// let echo = Verdict { independent: false, adopted: false, ..twelve };
    /// assert!(twelve.truth().confidence > 0.9);
    /// assert!(echo.truth().confidence < 0.51);
    /// ```
    pub fn truth(&self) -> NarsTruth {
        let total = (self.wins + self.losses) as f32;
        if total == 0.0 {
            return NarsTruth::ignorance();
        }
        let weight = if self.independent { 1.0 } else { 1.0 / total };
        NarsTruth::from_evidence(self.wins as f32 * weight, self.losses as f32 * weight)
    }
}

/// Two groups with the same observations are one run listed twice, in whatever order
/// they were recorded. Equal scores of different observations are no copies.
fn refuse_copies(rows: &[Outcome]) -> Result<(), Refused> {
    let mut groups: BTreeMap<u32, Vec<[u64; 3]>> = BTreeMap::new();
    for r in rows {
        groups.entry(r.group).or_default().push(r.print);
    }
    let mut seen: BTreeMap<Vec<[u64; 3]>, u32> = BTreeMap::new();
    for (g, mut prints) in groups {
        prints.sort_unstable();
        if let Some(first) = seen.insert(prints, g) {
            return Err(Refused::Copied(first, g));
        }
    }
    Ok(())
}

/// Standard deviation between the values divided by the size of their mean.
fn relative_spread(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    if mean == 0.0 {
        0.0
    } else {
        var.sqrt() / mean.abs()
    }
}

/// Which results count as "at least this good".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tail {
    /// Only a sum as large: is it better?
    Better,
    /// A sum as far from zero on either side: is it different?
    Either,
}

/// Sign-flip test: the chance that the sum of `gains` would look this good if each
/// group had been as likely to fall the other way.
///
/// Exact up to [`EXACT_GROUPS`] groups; above that, 100 000 patterns are drawn from
/// `seed` and the observed one is counted along with them.
///
/// # Example
///
/// ```
/// use ndarray::hpc::evidence::{sign_flip, Tail};
///
/// // twelve out of twelve is the smallest p that twelve groups can give
/// let p = sign_flip(&[0.3; 12], Tail::Either, 0)?;
/// assert_eq!(p, 2.0 / 4096.0);
/// # Ok::<(), ndarray::hpc::evidence::Refused>(())
/// ```
pub fn sign_flip(gains: &[f64], tail: Tail, seed: u64) -> Result<f64, Refused> {
    if gains.is_empty() {
        return Err(Refused::Empty);
    }
    let sum: f64 = gains.iter().sum();
    let size: f64 = gains.iter().map(|g| g.abs()).sum();
    if !size.is_finite() {
        return Err(Refused::NotFinite);
    }
    let seen = if tail == Tail::Either { sum.abs() } else { sum };
    // equal sums must count as equal although they were added in another order
    let line = seen - 1e-12 * size;
    let hits = |s: f64| (if tail == Tail::Either { s.abs() } else { s }) >= line;
    if gains.len() > EXACT_GROUPS {
        let mut rng = SplitMix64(seed);
        let mut count = 0usize;
        for _ in 0..DRAWS {
            let mut s = 0.0;
            for part in gains.chunks(64) {
                let signs = rng.next();
                for (i, g) in part.iter().enumerate() {
                    s += if signs >> i & 1 == 1 { *g } else { -*g };
                }
            }
            count += hits(s) as usize;
        }
        return Ok((1 + count) as f64 / (1 + DRAWS) as f64);
    }
    // every pattern is one sum of the first half plus one of the second
    let (a, b) = gains.split_at(gains.len() / 2);
    let (a, b) = (patterns(a), patterns(b));
    let (mut lanes, rest) = (Vec::with_capacity(b.len() / 8), b.chunks_exact(8).remainder());
    lanes.extend(b.chunks_exact(8).map(F64x8::from_slice));
    let limit = F64x8::splat(line);
    let mut count = 0u64;
    for &x in &a {
        let first = F64x8::splat(x);
        for &l in &lanes {
            let s = first + l;
            let s = if tail == Tail::Either { s.abs() } else { s };
            count += s.simd_ge(limit).to_bitmask().count_ones() as u64;
        }
        count += rest.iter().filter(|&&y| hits(x + y)).count() as u64;
    }
    Ok(count as f64 / (a.len() * b.len()) as f64)
}

/// The sums of `v` under all sign patterns.
fn patterns(v: &[f64]) -> Vec<f64> {
    let mut all = Vec::with_capacity(1 << v.len());
    all.push(0.0);
    for &x in v {
        let n = all.len();
        for i in 0..n {
            all.push(all[i] - x);
            all[i] += x;
        }
    }
    all
}

/// Holm's correction: p-values that stay honest when several questions are asked of
/// the same data. The order of the input is kept.
///
/// # Example
///
/// ```
/// use ndarray::hpc::evidence::holm;
///
/// assert_eq!(holm(&[0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]);
/// ```
pub fn holm(p: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let (mut out, mut run) = (vec![0.0; p.len()], 0.0f64);
    for (rank, &i) in order.iter().enumerate() {
        run = run.max((p[i] * (p.len() - rank) as f64).min(1.0));
        out[i] = run;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hpc::nars::nars_revision;

    // Group means of the violin laboratory's export (lance-graph a9f47d5d5), judged
    // independently by the scorer of EXO-667: 0.759765625 and 0.00048828125.
    const FORECAST: [f64; 12] = [
        -3.875e-8, 6.0375e-8, -1.21e-8, -1.03425e-7, 1.87e-8, 8.825e-9, -6.44e-8, 9.585e-8, -7.585e-8, -8.295e-8,
        3.3325e-8, 7.725e-9,
    ];
    const PRACTICE: [f64; 12] = [
        -1.026e-6, -9.47e-7, -9.75e-7, -1.076e-6, -1.828e-6, -9.41e-7, -1.817e-6, -1.863e-6, -1.286e-6, -1.959e-6,
        -1.15e-6, -9.16e-7,
    ];

    fn ledger(groups: u32, level: impl Fn(u32) -> f64, own: impl Fn(u32, f64) -> Option<f64>) -> Ledger {
        let mut l = Ledger::new();
        for g in 0..groups {
            for step in 1..6 {
                let truth = level(g) * step as f64;
                let own = own(g, truth).map(Prediction::Point);
                let rival = Prediction::Point(truth - level(g));
                l.record(commit(g, own, rival).unwrap().observe(truth).unwrap());
            }
        }
        l
    }

    #[test]
    fn agrees_with_the_reference_scorer() {
        assert_eq!(sign_flip(&FORECAST, Tail::Better, 0), Ok(0.759765625));
        assert_eq!(sign_flip(&PRACTICE, Tail::Either, 0), Ok(0.00048828125));
        assert_eq!(sign_flip(&PRACTICE, Tail::Better, 0), Ok(1.0));
    }

    #[test]
    fn counts_every_pattern_like_a_plain_loop() {
        let mut rng = SplitMix64(9);
        for n in 1..=11usize {
            let v: Vec<f64> = (0..n)
                .map(|_| (rng.next() >> 40) as f64 / 1e7 - 0.6)
                .collect();
            let sum: f64 = v.iter().sum();
            let all = (0..1u32 << n).map(|m| {
                let s = v.iter().enumerate();
                s.map(|(i, x)| if m >> i & 1 == 1 { *x } else { -*x })
                    .sum::<f64>()
            });
            let plain = all.filter(|s| s.abs() >= sum.abs() - 1e-9).count() as f64 / f64::from(1u32 << n);
            assert_eq!(sign_flip(&v, Tail::Either, 0), Ok(plain), "{n} groups");
        }
    }

    #[test]
    fn drawn_patterns_come_close_to_counted_ones() {
        let v: Vec<f64> = (0..20)
            .map(|i| 0.35 + ((i * 7) % 11) as f64 / 5.0 - 1.0)
            .collect();
        let exact = sign_flip(&v, Tail::Better, 0).unwrap();
        // a 21st group without any effect changes nothing but the method
        let drawn = sign_flip(&[&v[..], &[0.0]].concat(), Tail::Better, 3).unwrap();
        assert!((exact - drawn).abs() < 0.006, "{exact} {drawn}");
    }

    #[test]
    fn a_copied_run_is_refused() {
        let l = ledger(12, |_| 1.0, |_, t| Some(t));
        assert_eq!(l.verdict(&Terms::default()), Err(Refused::Copied(0, 1)));
    }

    #[test]
    fn a_shuffled_copy_is_still_a_copy_and_an_equal_score_is_not() {
        let mut shuffled = Ledger::new();
        let steps = [(0.0, 1.0), (0.0, 2.0), (0.0, 3.0)];
        for (g, order) in [[0, 1, 2], [2, 0, 1]].into_iter().enumerate() {
            for k in order {
                let (own, rival) = steps[k];
                let c = commit(g as u32, Some(Prediction::Point(own)), Prediction::Point(rival));
                shuffled.record(c.unwrap().observe(0.0).unwrap());
            }
        }
        assert_eq!(shuffled.verdict(&Terms::default()), Err(Refused::Copied(0, 1)));
        // the same losses, but another question and another answer
        let mut equal = Ledger::new();
        for (g, at) in [(0, 0.0), (1, 10.0)] {
            let c = commit(g, Some(Prediction::Point(at)), Prediction::Point(at + 1.0));
            equal.record(c.unwrap().observe(at).unwrap());
        }
        assert!(equal.verdict(&Terms::default()).is_ok());
    }

    #[test]
    fn hardly_different_runs_convince_nobody() {
        let l = ledger(12, |g| 1.0 + 0.001 * g as f64, |_, t| Some(t));
        let v = l.verdict(&Terms::default()).unwrap();
        assert_eq!((v.wins, v.p), (12, 1.0 / 4096.0));
        assert!(!v.independent && !v.adopted);
        // and saying it again a hundred times does not help
        assert!(v.truth().confidence < 0.51);
    }

    #[test]
    fn a_real_advantage_is_adopted_and_becomes_a_belief() {
        let l = ledger(12, |g| 1.0 + 0.2 * g as f64, |_, t| Some(t + 0.1));
        let v = l.verdict(&Terms::default()).unwrap();
        assert!(v.adopted, "{v:?}");
        let before = NarsTruth::from_evidence(1.0, 3.0);
        assert!(nars_revision(before, v.truth()).expectation() > before.expectation());
    }

    #[test]
    fn silence_and_a_worse_learner_are_not_adopted() {
        let level = |g: u32| 1.0 + 0.2 * g as f64;
        let silent = ledger(12, level, |_, _| None)
            .verdict(&Terms::default())
            .unwrap();
        assert_eq!((silent.gain, silent.answered), (0.0, 0.0));
        assert!(!silent.adopted);
        assert_eq!(silent.truth().confidence, NarsTruth::ignorance().confidence);
        // right wherever it speaks, but it hardly ever speaks
        let shy = ledger(12, level, |_, t| (t < 1.5).then_some(t));
        assert!(!shy.verdict(&Terms::default()).unwrap().adopted);
        let worse = ledger(12, level, |g, t| Some(t + 2.0 * level(g)));
        let worse = worse.verdict(&Terms::default()).unwrap();
        assert!(!worse.adopted && !worse.truth().is_positive());
    }

    #[test]
    fn nonsense_is_refused() {
        let p = Prediction::Point;
        assert_eq!(commit(0, Some(p(f64::NAN)), p(0.0)).unwrap_err(), Refused::NotFinite);
        let range = Prediction::Range { low: 1.0, high: 1.0 };
        assert_eq!(commit(0, None, range).unwrap_err(), Refused::Interval);
        let range = Prediction::Range { low: 0.0, high: 1.0 };
        assert_eq!(commit(0, Some(range), p(0.0)).unwrap_err(), Refused::Mixed);
        assert_eq!(commit(0, None, p(0.0)).unwrap().observe(f64::INFINITY), Err(Refused::NotFinite));
        assert_eq!(Ledger::new().verdict(&Terms::default()), Err(Refused::Empty));
        let odd = Terms {
            alpha: 0.0,
            ..Terms::default()
        };
        assert_eq!(Ledger::new().verdict(&odd), Err(Refused::Terms("alpha")));
        assert_eq!(sign_flip(&[f64::NAN], Tail::Better, 0), Err(Refused::NotFinite));
    }

    #[test]
    fn holm_never_falls_below_a_smaller_p() {
        assert_eq!(holm(&[0.5, 0.9]), [1.0, 1.0]);
        assert!(holm(&[]).is_empty());
    }
}
