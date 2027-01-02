//! The body of a bowed instrument, a block of samples at a time.
//!
//! A resonance is one complex number `p`, just inside the unit circle: what it holds turns by `p`
//! with every sample. Left alone for `n` samples it holds `p^n x`, and the body answers the bridge
//! with the power sum `Σ cᵢ pᵢⁿ xᵢ`. So instead of stepping 137 resonances 32 times, one matrix
//! product gives all 32 answers, and another takes in all 32 pushes at the end.
//!
//! - **Few rows.** No resonance turns much more than once in a block. Through [`NODES`]
//!   Chebyshev points a polynomial then meets every `p^n` within 1e-5, so the matrix has that
//!   many rows and not [`BLOCK`].
//! - **Within a block** the bridge feels at once what it has just pushed. That answer is the same
//!   for every block, `Σ cᵢ pᵢᵐ`, and is added sample by sample from the few pushes before.
//! - **The ears** hear at the output rate, and the turning of the resonances is laid straight
//!   from one millisecond to the next.

use super::engine::{Rotation, ViolinPreset, FRAME, FS, OVERSAMPLE, PHI};
use super::preset_modes::ModeRow;
use crate::simd::F32x16;

/// Samples in a block.
pub(super) const BLOCK: usize = 32;
/// Points of the polynomial through a block.
const NODES: usize = 12;
/// Output samples in a block.
pub(super) const HEARD: usize = BLOCK / OVERSAMPLE;
const BLOCKS: usize = FRAME * OVERSAMPLE / BLOCK;
const WIDE: usize = 16;

const _: () = assert!((FRAME * OVERSAMPLE).is_multiple_of(BLOCK) && BLOCK == 2 * WIDE);

type Row = [f32; WIDE];
type Kernel = [f32; BLOCK];

/// Complex numbers, real and imaginary part, of sixteen resonances.
#[derive(Clone, Copy, Default)]
struct Two {
    re: Row,
    im: Row,
}

/// A complex number while the tables are made.
#[derive(Clone, Copy)]
struct Turn(f64, f64);

impl Turn {
    fn times(self, o: Turn) -> Turn {
        Turn(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }

    fn over(self, o: Turn) -> Turn {
        let d = o.0 * o.0 + o.1 * o.1;
        Turn((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }

    fn less(self, o: Turn) -> Turn {
        Turn(self.0 - o.0, self.1 - o.1)
    }

    /// This number to the power `n`.
    fn power(self, n: f64) -> Turn {
        let size = (0.5 * n * (self.0 * self.0 + self.1 * self.1).ln()).exp();
        let (s, c) = (n * self.1.atan2(self.0)).sin_cos();
        Turn(size * c, size * s)
    }
}

/// Sixteen resonances side by side.
#[derive(Clone)]
struct Group {
    /// `p` to the power of every node, and of a whole block.
    nodes: [Two; NODES],
    block: Two,
    /// `p` summed over the samples of every output sample.
    heard: [Two; HEARD],
    /// How what is held becomes the bridge's answer.
    answer: Two,
    /// How what is held becomes sound, in phase and a quarter turn later.
    phase: [Two; 2],
    /// What the samples closest to an input add to that, see [`Body::near`].
    close: [Row; 4],
    // turning
    rad: Row,
    quad: Row,
    depth: Row,
    place: Two,
    step: Two,
    /// What is held, from the bridge alone and with the noise of the hair.
    push: Two,
    all: Two,
    /// How what is held becomes sound at the two ears now, and its change from block to block.
    ears: [Two; 2],
    change: [Two; 2],
}

/// All resonances of a body.
#[derive(Clone)]
pub(super) struct Body {
    groups: Vec<Group>,
    /// What a push moves at once.
    pub(super) b0_sum: f64,
    /// Polynomials through the nodes at 0..=BLOCK samples.
    through: [[f32; NODES]; BLOCK + 1],
    /// The bridge's answer to a push `m` samples ago stands at `BLOCK - 1 - m`.
    echo: Kernel,
    /// Where the other ear stands in the turning.
    apart: Turn,
    /// What the ears hear of an input, from three samples after to `BLOCK - 4` before the
    /// first sample of an output sample: now, and its change from block to block.
    near: [[f32; BLOCK]; 2],
    drift: [[f32; BLOCK]; 2],
    /// What samples 1 and 2 before an input's own hear beyond the resonance itself.
    tail: [[f32; 2]; 2],
    blocks: usize,
    // the block being played
    held: Kernel,
    pushes: [f32; 2 * BLOCK],
    rubs: Kernel,
    /// The last two inputs of the block before, latest first.
    last: [f32; 2],
}

fn all(f: impl Fn(usize) -> f64) -> Row {
    core::array::from_fn(|k| f(k) as f32)
}

fn both(f: impl Fn(usize) -> Turn) -> Two {
    Two {
        re: all(|k| f(k).0),
        im: all(|k| f(k).1),
    }
}

/// Real part of `a b`, summed by the caller.
#[inline(always)]
fn real(a: &Two, re: F32x16, im: F32x16) -> F32x16 {
    F32x16::from_array(a.re) * re - F32x16::from_array(a.im) * im
}

#[inline(always)]
fn imag(a: &Two, re: F32x16, im: F32x16) -> F32x16 {
    F32x16::from_array(a.re) * im + F32x16::from_array(a.im) * re
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = F32x16::splat(0.0);
    for (x, y) in a.as_chunks::<WIDE>().0.iter().zip(b.as_chunks::<WIDE>().0) {
        sum = sum + F32x16::from_array(*x) * F32x16::from_array(*y);
    }
    sum.reduce_sum()
}

impl Group {
    /// The first coefficient of a resonance: what it gives without having held anything.
    fn at_once(&[f, q, y, _]: &ModeRow) -> f64 {
        let al = (2.0 * core::f64::consts::PI * f / FS).sin() / (2.0 * q);
        y * al / (1.0 + al)
    }

    fn new(rows: &[ModeRow], first: usize, preset: &ViolinPreset) -> Self {
        // what is missing in the last group stands still and is silent
        let row = |k: usize| rows.get(k).copied().unwrap_or([1000.0, 20.0, 0.0, 0.0]);
        let turn = |k: usize| {
            let [f, q, y, _] = row(k);
            let w = 2.0 * core::f64::consts::PI * f / FS;
            let al = w.sin() / (2.0 * q);
            let b0 = y * al / (1.0 + al);
            let size = ((1.0 - al) / (1.0 + al)).sqrt();
            let c = w.cos() / (1.0 + al) / size;
            let p = Turn(size * c, size * (1.0 - c * c).sqrt());
            // b0 (1 - p^-2) / (1 - p*/p), twice: the other half is its mirror image
            let one = Turn(1.0, 0.0);
            let c = one
                .less(p.power(-2.0))
                .over(one.less(Turn(p.0, -p.1).over(p)));
            (p, b0, Turn(2.0 * b0 * c.0, 2.0 * b0 * c.1))
        };
        let spin = |k: usize| {
            let j = (first + k) as f64;
            let f = row(k)[0];
            let (rate, phase, depth) = match preset.rotation {
                Rotation::Still => (0.0, 0.0, 0.0),
                Rotation::Golden => {
                    let g = (j * PHI).fract();
                    (0.25 * PHI.powf(4.5 * g), g, preset.rotation_depth)
                }
                Rotation::Locked => (0.25 * 2f64.powf(j % 4.0), (j % 4.0) / 4.0, preset.rotation_depth),
            };
            let around = 2.0 * core::f64::consts::PI;
            (around * phase, around * rate * 1e-3, if f < 350.0 { 0.4 * depth } else { depth })
        };
        let angle = |a: f64| Turn(a.cos(), a.sin());
        let sound = |k: usize, late: bool| {
            let (p, _, c) = turn(k);
            let back = c.over(p);
            if late {
                c.less(back.over(p))
            } else {
                back
            }
        };
        let close = |f: fn(f64, Turn, Turn) -> f64| all(|k| f(turn(k).1, turn(k).2, turn(k).2.over(turn(k).0)));
        Group {
            nodes: core::array::from_fn(|j| both(|k| turn(k).0.power(node(j)))),
            block: both(|k| turn(k).0.power(BLOCK as f64)),
            heard: core::array::from_fn(|g| {
                both(|k| {
                    (0..OVERSAMPLE).fold(Turn(0.0, 0.0), |sum, i| {
                        let z = turn(k).0.power((g * OVERSAMPLE + i) as f64);
                        Turn(sum.0 + z.0, sum.1 + z.1)
                    })
                })
            }),
            answer: both(|k| turn(k).2),
            phase: [both(|k| sound(k, false)), both(|k| sound(k, true))],
            close: [
                close(|b0, _, _| b0),
                close(|b0, c, _| b0 - c.0),
                close(|_, _, back| back.0),
                close(|b0, c, _| c.0 - b0),
            ],
            rad: all(|k| row(k)[3]),
            quad: all(|k| 1.0 / (2.0 * (2.0 * core::f64::consts::PI * row(k)[0] / FS).sin())),
            depth: all(|k| spin(k).2),
            place: both(|k| angle(spin(k).0)),
            step: both(|k| angle(spin(k).1)),
            push: Two::default(),
            all: Two::default(),
            ears: [Two::default(); 2],
            change: [Two::default(); 2],
        }
    }

    /// Gains of an ear `apart` in the turning: in phase, and a quarter turn later.
    fn gains(&self, apart: Turn) -> [F32x16; 2] {
        let v = F32x16::from_array;
        let (c, s) = (F32x16::splat(apart.0 as f32), F32x16::splat(apart.1 as f32));
        let (re, im) = (real(&self.place, c, s), imag(&self.place, c, s));
        let deep = v(self.rad) * v(self.depth);
        [v(self.rad) + deep * re, deep * im * v(self.quad)]
    }

    /// The same as what makes sound of what is held.
    fn ear(&self, [lp, lq]: [F32x16; 2]) -> [F32x16; 2] {
        let v = F32x16::from_array;
        let [p, q] = &self.phase;
        [lp * v(p.re) + lq * v(q.re), lp * v(p.im) + lq * v(q.im)]
    }
}

/// Node `j` in samples.
fn node(j: usize) -> f64 {
    let x = (core::f64::consts::PI * (j as f64 + 0.5) / NODES as f64).cos();
    0.5 * BLOCK as f64 * (1.0 - x)
}

impl Body {
    pub(super) fn new(preset: &ViolinPreset) -> Self {
        let groups: Vec<Group> = preset
            .modes
            .chunks(WIDE)
            .enumerate()
            .map(|(g, rows)| Group::new(rows, g * WIDE, preset))
            .collect();
        let through = core::array::from_fn(|n| {
            core::array::from_fn(|j| {
                (0..NODES)
                    .filter(|i| *i != j)
                    .map(|i| (n as f64 - node(i)) / (node(j) - node(i)))
                    .product::<f64>() as f32
            })
        });
        let (sin, cos) = (2.0 * core::f64::consts::PI * 0.35 / (PHI * PHI)).sin_cos();
        let mut body = Body {
            groups,
            b0_sum: preset.modes.iter().map(|m| Group::at_once(m)).sum(),
            through,
            echo: [0.0; BLOCK],
            apart: Turn(cos, sin),
            near: [[0.0; BLOCK]; 2],
            drift: [[0.0; BLOCK]; 2],
            tail: [[0.0; 2]; 2],
            blocks: 0,
            held: [0.0; BLOCK],
            pushes: [0.0; 2 * BLOCK],
            rubs: [0.0; BLOCK],
            last: [0.0; 2],
        };
        let answer = body.powers(|g| [F32x16::from_array(g.answer.re), F32x16::from_array(g.answer.im)]);
        body.echo = core::array::from_fn(|i| if i < BLOCK - 1 { answer[BLOCK - 1 - i] } else { 0.0 });
        // the first millisecond starts where the turning stands
        let (now, near, _) = body.listen();
        body.near = near;
        for (g, ears) in body.groups.iter_mut().zip(now) {
            g.ears = ears;
        }
        body
    }

    /// The power sum `Σ cᵢ pᵢⁿ` for 0..=BLOCK samples.
    fn powers(&self, c: impl Fn(&Group) -> [F32x16; 2]) -> [f32; BLOCK + 1] {
        let mut at = [F32x16::splat(0.0); NODES];
        for g in &self.groups {
            let [re, im] = c(g);
            for (a, p) in at.iter_mut().zip(&g.nodes) {
                *a = *a + real(p, re, im);
            }
        }
        let at = at.map(|a| a.reduce_sum());
        self.through
            .map(|l| l.iter().zip(at).map(|(l, a)| l * a).sum())
    }

    /// What the ears make of the body as the resonances stand now.
    fn listen(&self) -> (Vec<[Two; 2]>, [[f32; BLOCK]; 2], [[f32; 2]; 2]) {
        let here = [Turn(1.0, 0.0), self.apart];
        let ears = self.groups.iter().map(|g| {
            here.map(|e| {
                let [re, im] = g.ear(g.gains(e));
                Two {
                    re: re.to_array(),
                    im: im.to_array(),
                }
            })
        });
        let mut tail = [[0.0; 2]; 2];
        let near = core::array::from_fn(|e| {
            let mut h = self.powers(|g| g.ear(g.gains(here[e])));
            // an input's own sample and the two after it hear it before it is held
            let mut own = [0.0f32; 3];
            for g in &self.groups {
                let [lp, lq] = g.gains(here[e]);
                let [b0, b1, late, b2] = g.close.map(F32x16::from_array);
                own[0] += (lq * b0).reduce_sum();
                own[1] += (lp * b1 + lq * late).reduce_sum();
                own[2] += (lq * b2).reduce_sum();
            }
            h[0] = own[0];
            h[1] += own[1];
            h[2] += own[2];
            tail[e] = [own[1], own[2]];
            // the input `lag` samples before an output sample's first is heard by four of them
            core::array::from_fn(|i| {
                let lag = i as i32 - (OVERSAMPLE as i32 - 1);
                (lag..lag + OVERSAMPLE as i32)
                    .filter(|m| (0..BLOCK as i32).contains(m))
                    .map(|m| h[m as usize])
                    .sum()
            })
        });
        (ears.collect(), near, tail)
    }

    /// Before a block: everything the body will answer if it is left alone.
    pub(super) fn begin(&mut self) {
        if self.blocks.is_multiple_of(BLOCKS) {
            self.turn();
        }
        self.blocks += 1;
        let mut at = [F32x16::splat(0.0); NODES];
        for g in &mut self.groups {
            let v = F32x16::from_array;
            let (x, y) = (v(g.push.re), v(g.push.im));
            let (re, im) = (real(&g.answer, x, y), imag(&g.answer, x, y));
            for (a, p) in at.iter_mut().zip(&g.nodes) {
                *a = *a + real(p, re, im);
            }
        }
        let at = at.map(|a| a.reduce_sum());
        for (h, l) in self.held.iter_mut().zip(&self.through) {
            *h = l.iter().zip(at).map(|(l, a)| l * a).sum();
        }
    }

    /// What the body does at the bridge before sample `n` of the block.
    #[inline(always)]
    pub(super) fn answer(&self, n: usize) -> f64 {
        // the pushes of this block end where the echo does
        f64::from(self.held[n] + dot(&self.echo, &self.pushes[n..n + BLOCK]))
    }

    /// Sample `n` of the block: what the bridge pushes and what the hair adds.
    #[inline(always)]
    pub(super) fn push(&mut self, n: usize, push: f64, rub: f64) {
        self.pushes[n + BLOCK - 1] = push as f32;
        self.rubs[n] = rub as f32;
    }

    /// After a block: what the two ears heard, summed over every output sample.
    pub(super) fn end(&mut self) -> [[f32; 2]; HEARD] {
        let pushes: Kernel = core::array::from_fn(|n| self.pushes[n + BLOCK - 1]);
        let inputs: Kernel = core::array::from_fn(|n| pushes[n] + self.rubs[n]);
        // both inputs, seen from the end of the block through the nodes
        let seen = |x: &Kernel| {
            let mut at = [0.0f32; NODES];
            for (n, x) in x.iter().enumerate() {
                for (a, l) in at.iter_mut().zip(&self.through[BLOCK - n]) {
                    *a += l * x;
                }
            }
            at.map(F32x16::splat)
        };
        let (from_push, from_all) = (seen(&pushes), seen(&inputs));
        let mut sound = [[F32x16::splat(0.0); HEARD]; 2];
        for g in &mut self.groups {
            let v = F32x16::from_array;
            let (x, y) = (v(g.all.re), v(g.all.im));
            for ((ear, change), sound) in g.ears.iter_mut().zip(&g.change).zip(&mut sound) {
                let (re, im) = (real(ear, x, y), imag(ear, x, y));
                for (s, p) in sound.iter_mut().zip(&g.heard) {
                    *s = *s + real(p, re, im);
                }
                ear.re = (v(ear.re) + v(change.re)).to_array();
                ear.im = (v(ear.im) + v(change.im)).to_array();
            }
            let (px, py) = (v(g.push.re), v(g.push.im));
            let (mut re, mut im) = (real(&g.block, px, py), imag(&g.block, px, py));
            let (mut all_re, mut all_im) = (real(&g.block, x, y), imag(&g.block, x, y));
            for ((p, a), b) in g.nodes.iter().zip(&from_push).zip(&from_all) {
                let (pr, pi) = (v(p.re), v(p.im));
                re = re + pr * *a;
                im = im + pi * *a;
                all_re = all_re + pr * *b;
                all_im = all_im + pi * *b;
            }
            g.push = Two {
                re: settled(re),
                im: settled(im),
            };
            g.all = Two {
                re: settled(all_re),
                im: settled(all_im),
            };
        }
        // inputs of this block, latest first, with room for those that are not there yet
        let mut latest = [0.0f32; 2 * BLOCK];
        for (n, x) in inputs.iter().enumerate() {
            latest[BLOCK - 1 - n] = *x;
        }
        let mut out = [[0.0; 2]; HEARD];
        for (e, sound) in sound.iter().enumerate() {
            for (i, s) in sound.iter().enumerate() {
                let newest = BLOCK - 1 - (i * OVERSAMPLE + OVERSAMPLE - 1);
                out[i][e] = s.reduce_sum() + dot(&self.near[e], &latest[newest..newest + BLOCK]);
            }
            let [one, two] = self.tail[e];
            out[0][e] += one * self.last[0] + two * (self.last[0] + self.last[1]);
            for (n, d) in self.near[e].iter_mut().zip(&self.drift[e]) {
                *n += d;
            }
        }
        self.last = [inputs[BLOCK - 1], inputs[BLOCK - 2]];
        self.pushes = [0.0; 2 * BLOCK];
        out
    }

    /// Turn the resonances by a millisecond and lay the way there.
    fn turn(&mut self) {
        for g in &mut self.groups {
            let v = F32x16::from_array;
            let (x, y) = (v(g.step.re), v(g.step.im));
            let (c, s) = (real(&g.place, x, y), imag(&g.place, x, y));
            // one step back to length 1, or rounding lets them drift off the circle
            let size = F32x16::splat(1.5) - F32x16::splat(0.5) * (c * c + s * s);
            g.place = Two {
                re: (c * size).to_array(),
                im: (s * size).to_array(),
            };
        }
        let (ears, near, tail) = self.listen();
        let part = 1.0 / BLOCKS as f32;
        for (g, to) in self.groups.iter_mut().zip(ears) {
            for ((change, now), to) in g.change.iter_mut().zip(&g.ears).zip(to) {
                let v = F32x16::from_array;
                change.re = ((v(to.re) - v(now.re)) * F32x16::splat(part)).to_array();
                change.im = ((v(to.im) - v(now.im)) * F32x16::splat(part)).to_array();
            }
        }
        for e in 0..2 {
            self.drift[e] = core::array::from_fn(|i| (near[e][i] - self.near[e][i]) * part);
        }
        self.tail = tail;
    }

    /// The body without a string, for whoever wants to know how it sounds.
    #[cfg(test)]
    fn run(&mut self, input: &[[f64; 2]]) -> (Vec<f64>, Vec<[f32; 2]>) {
        let (mut held, mut out) = (Vec::new(), Vec::new());
        for block in input.as_chunks::<BLOCK>().0 {
            self.begin();
            for (n, [push, rub]) in block.iter().enumerate() {
                held.push(self.answer(n));
                self.push(n, *push, *rub);
            }
            out.extend(self.end());
        }
        (held, out)
    }
}

/// Zero for what has died away. Below 1e-38 a processor takes many times as long for every
/// number, so a silent body would cost more than a sounding one.
#[inline(always)]
fn settled(x: F32x16) -> Row {
    x.abs()
        .simd_lt(F32x16::splat(1e-22))
        .select(F32x16::splat(0.0), x)
        .to_array()
}

#[cfg(test)]
mod tests {
    use super::super::rng::Rng;
    use super::*;

    /// The body sample by sample in `f64`: what it answers at the bridge before every sample, and
    /// what the ears hear. The reference for everything above.
    fn by_sample(preset: &ViolinPreset, input: &[[f64; 2]]) -> (Vec<f64>, Vec<[f64; 2]>) {
        let n = preset.modes.len();
        let groups: Vec<Group> = preset
            .modes
            .chunks(WIDE)
            .enumerate()
            .map(|(g, r)| Group::new(r, g * WIDE, preset))
            .collect();
        let (sin, cos) = (2.0 * core::f64::consts::PI * 0.35 / (PHI * PHI)).sin_cos();
        let (mut held, mut out) = (Vec::new(), vec![[0.0; 2]; input.len() / OVERSAMPLE]);
        let mut state = vec![[0.0f64; 6]; n];
        for (i, [push, rub]) in input.iter().enumerate() {
            let mut answer = 0.0;
            for (k, (&[f, q, y, rad], s)) in preset.modes.iter().zip(&mut state).enumerate() {
                let w = 2.0 * core::f64::consts::PI * f / FS;
                let al = w.sin() / (2.0 * q);
                let (b0, a1, a2) = (y * al / (1.0 + al), -2.0 * w.cos() / (1.0 + al), (1.0 - al) / (1.0 + al));
                answer += s[0];
                let a = b0 * push + s[0];
                (s[0], s[1]) = (s[1] - a1 * a, -b0 * push - a2 * a);
                let b = b0 * rub + s[2];
                (s[2], s[3]) = (s[3] - a1 * b, -b0 * rub - a2 * b);
                let g = &groups[k / WIDE];
                let at = f64::from(g.place.im[k % WIDE]).atan2(f64::from(g.place.re[k % WIDE]))
                    + f64::from(g.step.im[k % WIDE]).atan2(f64::from(g.step.re[k % WIDE])) * i as f64
                        / (FRAME * OVERSAMPLE) as f64;
                let depth = f64::from(g.depth[k % WIDE]);
                for (e, o) in out[i / OVERSAMPLE].iter_mut().enumerate() {
                    let (sa, ca) = (at + if e == 1 { sin.atan2(cos) } else { 0.0 }).sin_cos();
                    *o += rad * (1.0 + depth * ca) * s[4] + rad * depth * sa / (2.0 * w.sin()) * (a + b - s[5]);
                }
                (s[5], s[4]) = (s[4], a + b);
            }
            held.push(answer);
        }
        (held, out)
    }

    /// Everything the bow could do to it at once: noise, steps and silence.
    fn rough(n: usize) -> Vec<[f64; 2]> {
        let mut rng = Rng::new(5);
        (0..n)
            .map(|i| {
                let (a, b) = rng.normal_pair();
                let saw = ((i * 196) % 192_000) as f64 / 96_000.0 - 1.0;
                if i > n * 3 / 4 {
                    [0.0; 2]
                } else {
                    [saw + 0.1 * a, 0.05 * b]
                }
            })
            .collect()
    }

    fn below(a: impl Iterator<Item = (f64, f64)>) -> f64 {
        let (d, s) = a.fold((0.0, 0.0), |(d, s), (x, y)| (d + (x - y).powi(2), s + x * x));
        10.0 * (d / s).log10()
    }

    #[test]
    fn a_block_is_the_same_as_its_samples() {
        let golden = ViolinPreset::golden();
        for preset in [
            ViolinPreset {
                rotation: Rotation::Still,
                ..golden.clone()
            },
            golden,
            ViolinPreset::golden_earth(),
            ViolinPreset::cello(),
        ] {
            let input = rough(BLOCK * 900);
            let (held, out) = by_sample(&preset, &input);
            let (fast, heard) = Body::new(&preset).run(&input);
            let bridge = below(held.iter().copied().zip(fast));
            let ears = below(
                out.as_flattened()
                    .iter()
                    .copied()
                    .zip(heard.as_flattened().iter().map(|x| f64::from(*x))),
            );
            assert!(bridge < -105.0 && ears < -70.0, "bridge {bridge:.0} dB, ears {ears:.0} dB");
        }
    }

    #[test]
    fn a_body_falls_silent_altogether() {
        let mut body = Body::new(&ViolinPreset::golden());
        let mut input = vec![[0.0; 2]; BLOCK * 20_000];
        input[3] = [1.0, 0.5];
        body.run(&input[..BLOCK * 300]);
        assert!(body.groups.iter().any(|g| g.push.re != [0.0; WIDE]));
        body.run(&input[BLOCK * 300..]);
        for g in &body.groups {
            assert_eq!([g.push.re, g.push.im, g.all.re, g.all.im], [[0.0; WIDE]; 4]);
        }
    }
}
