//! Movement of hand and bow: goals in time, reached through a chain of equal lags.

/// Lag time constant for a 10-90 % rise of one second through four equal lags.
const RISE: f64 = 6.680_78 - 1.744_77;

/// Where a joint should be, from when, and how long the rise takes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Goal {
    pub(crate) at: f64,
    pub(crate) value: f64,
    pub(crate) rise: f64,
}

/// Follows goals the way a limb does: no jumps in place, speed or acceleration.
#[derive(Clone, Debug)]
pub(crate) struct Limb {
    goals: Vec<Goal>,
    next: usize,
    goal: f64,
    gap: [f64; 4],
    tau: f64,
}

impl Limb {
    pub(crate) fn new(start: f64, mut goals: Vec<Goal>) -> Self {
        goals.sort_by(|a, b| a.at.total_cmp(&b.at));
        Limb {
            goals,
            next: 0,
            goal: start,
            gap: [0.0; 4],
            tau: 0.01,
        }
    }

    /// Advance by one millisecond ending at time `t` (seconds).
    pub(crate) fn step(&mut self, t: f64) -> f64 {
        while let Some(g) = self.goals.get(self.next).filter(|g| g.at <= t) {
            for q in &mut self.gap {
                *q += self.goal - g.value;
            }
            self.goal = g.value;
            self.tau = (g.rise / RISE).max(1e-4);
            self.next += 1;
        }
        let a = (1e-3 / self.tau).min(60.0);
        let e = (-a).exp();
        let g = self.gap;
        self.gap = [
            g[0] * e,
            (g[1] + g[0] * a) * e,
            (g[2] + g[1] * a + g[0] * a * a / 2.0) * e,
            (g[3] + g[2] * a + g[1] * a * a / 2.0 + g[0] * a * a * a / 6.0) * e,
        ];
        self.goal + self.gap[3]
    }
}

/// Slow unsteadiness: wanders and is always pulled back.
#[derive(Clone, Debug)]
pub(crate) struct Drift {
    keep: f64,
    kick: f64,
    at: f64,
}

impl Drift {
    pub(crate) fn new(seconds: f64, size: f64) -> Self {
        let keep = (-1e-3 / seconds).exp();
        Drift {
            keep,
            kick: size * (1.0 - keep * keep).sqrt(),
            at: 0.0,
        }
    }

    pub(crate) fn step(&mut self, normal: f64) -> f64 {
        self.at = self.at * self.keep + self.kick * normal;
        self.at
    }
}
