//! What late and lost values can do to a converted model that reads its own output (issue #669).
//!
//! In the real-time mode a part goes on with its own newest values and with values of other parts from any earlier step. Let `A`
//! bound the influence of every value on every new one, entry by entry: `|new_i - new_i'| <= sum_j A_ij |u_j - u_j'|` for any two sets
//! of values, whichever steps they come from. If `v > 0` is a vector with `A v <= q v`, then, measured with the norm `max_i |u_i| / v_i`:
//!
//! - **`q <= 1` and nothing is added from outside:** no new value is larger than the largest value of any earlier step, so none is larger
//!   than the largest first one. Nothing was used about *which* earlier step a value is from, so this holds for every delay and every loss;
//! - **`q < 1`:** two runs with the same delays and losses come together, whatever their first values were, as long as every old value is
//!   replaced again and again; and no value leaves a range that is fixed by what is added from outside.
//!
//! (`docs/research/2027-01-01-late-values-stability.md` has the argument and its sources.) Everything here goes through the
//! global model too: a correction is a function of the summaries, and a summary is a mean of values of one earlier step.
//!
//! **Networks.** The slope of `tanh` is between 0 and 1. The influence of a value is an interval over all ways through the network, so ways that
//! always work against each other cancel, and others do not. For a network trained without a limit this is far above 1: nothing is
//! shown for it. `--max-influence` trains one for which it is below 1 ([`crate::sn::train`]). That a `tanh` network cannot give more than some largest
//! number, whatever it reads, is true and says little: the plan names that number and stays `unverified`.
//!
//! **Arithmetic.** Bounds are computed in 64 bits, and every one is made larger than the rounding of its own computation. The run's rounding
//! is not in them: it can add a relative error of its format's size in every step.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::format;
use std::prelude::v1::*;
use std::vec;

use mlp_core::{ACT_NONE, ACT_TANH};

use crate::dense::Network;
use crate::num::Format;
use crate::sn::model::{Model, Weights};

/// A closed interval, rounded outwards.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub const ZERO: Interval = Interval { lo: 0.0, hi: 0.0 };
    const ALL: Interval = Interval { lo: f64::NEG_INFINITY, hi: f64::INFINITY };

    fn point(x: f64) -> Interval {
        Interval { lo: x, hi: x }
    }

    /// One step of the format outwards, which is more than the rounding of one operation.
    fn out(lo: f64, hi: f64) -> Interval {
        Interval { lo: lo.next_down(), hi: hi.next_up() }
    }

    fn add(self, o: Interval) -> Interval {
        if o == Interval::ZERO {
            return self;
        }
        if self == Interval::ZERO {
            return o;
        }
        Interval::out(self.lo + o.lo, self.hi + o.hi)
    }

    fn times(self, w: f64) -> Interval {
        if w == 0.0 || self == Interval::ZERO {
            return Interval::ZERO;
        }
        let (a, b) = (self.lo * w, self.hi * w);
        Interval::out(a.min(b), a.max(b))
    }

    /// The product with an interval of numbers that are not negative.
    fn scaled(self, by: Interval) -> Interval {
        if self == Interval::ZERO || by == Interval::ZERO {
            return Interval::ZERO;
        }
        let lo = if self.lo < 0.0 { self.lo * by.hi } else { self.lo * by.lo };
        let hi = if self.hi > 0.0 { self.hi * by.hi } else { self.hi * by.lo };
        Interval::out(lo, hi)
    }

    fn magnitude(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }

    /// `tanh`, which grows with its argument; the library's is within a few steps of the format.
    fn tanh(self) -> Interval {
        let t = |x: f64| libm::tanh(x);
        Interval { lo: (t(self.lo) - 1e-15).max(-1.0), hi: (t(self.hi) + 1e-15).min(1.0) }
    }

    /// The slope `1 - tanh²` over the interval.
    fn slope(self) -> Interval {
        let at = |x: f64| {
            let t = libm::tanh(x);
            1.0 - t * t
        };
        let far = at(self.lo.abs().max(self.hi.abs()));
        let near = if self.lo <= 0.0 && self.hi >= 0.0 { 1.0 } else { at(self.lo.abs().min(self.hi.abs())) };
        Interval { lo: (far - 1e-15).max(0.0), hi: (near + 1e-15).min(1.0) }
    }

    fn hull(self, o: Interval) -> Interval {
        Interval { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi) }
    }

}

/// The values the run is known to keep to: per value of a place the smallest and the largest, the same at every place.
pub type Range = Vec<Interval>;

/// How values influence new ones, as bounds; and what the model gives for values in the range.
pub struct Influence {
    /// Per new value (place by place): `(place, value, bound)`.
    near: Vec<Vec<(u32, u32, f64)>>,
    /// Per new value: the bound of its part's correction's influence.
    of_correction: Vec<f64>,
    /// Per part and component of its summary: the influence on the part's correction, and that of the mean over all parts.
    own: Vec<Vec<f64>>,
    mean: Vec<Vec<f64>>,
    projection: Vec<f64>,
    parts: Vec<Vec<usize>>,
    values: usize,
    /// Per value of a place: the smallest and largest new value over all places.
    pub gives: Range,
    /// Whether something is added that no value of the run gives (a constant, a bias, a value from outside).
    pub adds: bool,
}

/// A bound of a sum of `terms` products that are not negative, above its rounding.
fn above(x: f64, terms: usize) -> f64 {
    x * (1.0 + (terms as f64 + 8.0) * 2.5e-16)
}

/// The values of a network's layers for inputs in `x`, and with them the influence of some of its inputs: `slopes[k]` holds, per input of the
/// network, how it changes with quantity `k`.
fn through(net: &Network, mut x: Vec<Interval>, mut slopes: Vec<Vec<Interval>>) -> Result<(Vec<Interval>, Vec<Vec<Interval>>), String> {
    for l in &net.layers {
        if ![ACT_NONE, ACT_TANH].contains(&l.act) {
            return Err("a network with another activation than tanh".to_string());
        }
        let sum = |h: usize, x: &[Interval], bias: f64| l.w[h * l.n_in..(h + 1) * l.n_in].iter().zip(x).fold(Interval::point(bias), |s, (&w, v)| if w == 0.0 { s } else { s.add(v.times(w)) });
        let z: Vec<Interval> = (0..l.n_out).map(|h| sum(h, &x, l.bias[h])).collect();
        let d: Vec<Interval> = z.iter().map(|z| if l.act == ACT_TANH { z.slope() } else { Interval::point(1.0) }).collect();
        for s in &mut slopes {
            *s = (0..l.n_out).map(|h| sum(h, s, 0.0).scaled(d[h])).collect();
        }
        x = if l.act == ACT_TANH { z.into_iter().map(Interval::tanh).collect() } else { z };
    }
    Ok((x, slopes))
}

/// The influence in `model` for values in `range`; `None`: for all values. An error says why there is no bound.
pub fn influence(model: &Model, range: Option<&Range>) -> Result<Influence, String> {
    let (n, ci, co) = (model.len(), model.values_in, model.values_out);
    if ci != co {
        return Err("the model does not give the values it reads".to_string());
    }
    if model.rounds != 1 {
        return Err("more than one round of exchange in a step".to_string());
    }
    if model.free() != (0, 0) {
        return Err("values that belong to no place".to_string());
    }
    let parts: Vec<Vec<usize>> = (0..model.parts).map(|p| model.places_of(p)).collect();
    let u: Range = range.cloned().unwrap_or_else(|| vec![Interval::ALL; ci]);
    // the corrections: a summary is a mean over a part, so each component keeps to the range of the projection of one place
    let dim = model.summary.dim();
    let s: Vec<Interval> = (0..dim).map(|k| (0..ci).fold(Interval::ZERO, |x, c| x.add(u[c].times(model.summary.projection[k * ci + c])))).collect();
    let (mut own, mut mean, mut g) = (vec![vec![0.0; dim]; model.parts], vec![vec![0.0; dim]; model.parts], Interval::ZERO);
    if let Some(global) = model.global.as_ref().filter(|g| g.out.iter().any(|&w| w != 0.0)) {
        let (mut by_own, mut by_mean) = (vec![Interval::ZERO; dim], vec![Interval::ZERO; dim]);
        for h in 0..global.hidden {
            let mut z = Interval::point(global.bias[h]);
            for k in 0..dim {
                z = z.add(s[k].times(global.own[h * dim + k])).add(s[k].times(global.mean[h * dim + k]));
            }
            let slope = z.slope();
            g = g.add(z.tanh().times(global.out[h]));
            for k in 0..dim {
                by_own[k] = by_own[k].add(Interval::point(global.own[h * dim + k]).scaled(slope).times(global.out[h]));
                by_mean[k] = by_mean[k].add(Interval::point(global.mean[h * dim + k]).scaled(slope).times(global.out[h]));
            }
        }
        // (the same weights and the same range for every part)
        own.iter_mut().for_each(|o| *o = by_own.iter().map(|x| x.magnitude()).collect());
        mean.iter_mut().for_each(|o| *o = by_mean.iter().map(|x| x.magnitude()).collect());
    }
    let mut out = Influence { near: Vec::with_capacity(n * co), of_correction: Vec::with_capacity(n * co), own, mean, projection: model.summary.projection.iter().map(|w| w.abs()).collect(), parts, values: ci, gives: vec![Interval { lo: f64::INFINITY, hi: f64::NEG_INFINITY }; co], adds: false };
    for i in 0..n {
        let near = &model.neighbors[i];
        let solved = model.classical.contains_key(&i);
        match model.weights_of(i) {
            Weights::Linear(w) => {
                for o in 0..co {
                    // the coefficients of the place's own values are added up before the values are multiplied
                    let mut of: BTreeMap<(u32, u32), Interval> = (0..ci).map(|c| ((i as u32, c as u32), Interval::point(w.own[o * ci + c]))).collect();
                    for &j in near {
                        if let Some(t) = w.term(model.places.relative(i, j)) {
                            for c in 0..ci {
                                for (place, a) in [(i, t.own[o * ci + c]), (j, t.neighbor[o * ci + c])] {
                                    let e = of.entry((place as u32, c as u32)).or_insert(Interval::ZERO);
                                    *e = e.add(Interval::point(a));
                                }
                            }
                        }
                    }
                    let outside = model.outside[i * co + o];
                    out.adds |= outside != 0.0;
                    let given = of.iter().fold(Interval::point(outside), |x, (&(_, c), a)| {
                        let m = a.magnitude();
                        if m == 0.0 { x } else { x.add(u[c as usize].times(a.lo).hull(u[c as usize].times(a.hi))) }
                    });
                    let given = if solved { given } else { given.add(g) };
                    out.gives[o] = out.gives[o].hull(given);
                    out.near.push(of.into_iter().map(|((j, c), a)| (j, c, a.magnitude())).filter(|x| x.2 != 0.0).collect());
                    out.of_correction.push(if solved { 0.0 } else { 1.0 });
                }
                // (a correction is a network's, with a bias)
                out.adds |= !solved && g != Interval::ZERO;
            }
            Weights::Net(w) => {
                out.adds = true;
                let m = w.phi.layers.last().map_or(0, |l| l.n_out);
                // the sum of the messages, how it changes with the place's own values, and with every neighbour's
                let mut sum = vec![Interval::ZERO; m];
                let mut by_own = vec![vec![Interval::ZERO; m]; ci];
                let mut by_near: Vec<Vec<Interval>> = Vec::with_capacity(near.len() * ci);
                for &j in near {
                    let rel = model.places.relative(i, j);
                    let inputs: Vec<Interval> = u.iter().chain(&u).copied().chain(rel.iter().map(|&r| Interval::point(model.format.div(model.format.round(r), w.rel_scale)))).collect();
                    let unit = |k: usize| (0..inputs.len()).map(|x| if x == k { Interval::point(1.0) } else { Interval::ZERO }).collect::<Vec<_>>();
                    let (y, slopes) = through(&w.phi, inputs.clone(), (0..2 * ci).map(unit).collect())?;
                    sum.iter_mut().zip(&y).for_each(|(s, y)| *s = s.add(*y));
                    for c in 0..ci {
                        by_own[c].iter_mut().zip(&slopes[c]).for_each(|(s, y)| *s = s.add(*y));
                    }
                    by_near.extend(slopes.into_iter().skip(ci));
                }
                let mut inputs = u.clone();
                inputs.extend(&sum);
                inputs.push(Interval::point(if model.places.boundary[i] { 1.0 } else { 0.0 }));
                inputs.extend(model.outside[i * co..(i + 1) * co].iter().map(|&x| Interval::point(x)));
                inputs.push(g);
                let blank = vec![Interval::ZERO; inputs.len()];
                let with_sum = |s: &[Interval]| {
                    let mut x = blank.clone();
                    x[ci..ci + m].copy_from_slice(s);
                    x
                };
                let mut slopes: Vec<Vec<Interval>> = by_own.iter().enumerate().map(|(c, s)| { let mut x = with_sum(s); x[c] = Interval::point(1.0); x }).collect();
                slopes.extend(by_near.iter().map(|s| with_sum(s)));
                let mut last = blank.clone();
                *last.last_mut().expect("the correction") = Interval::point(1.0);
                slopes.push(last);
                let (y, slopes) = through(&w.psi, inputs, slopes)?;
                for o in 0..co {
                    out.gives[o] = out.gives[o].hull(y[o]);
                    let mut row: Vec<(u32, u32, f64)> = (0..ci).map(|c| (i as u32, c as u32, slopes[c][o].magnitude())).collect();
                    for (k, &j) in near.iter().enumerate() {
                        row.extend((0..ci).map(|c| (j as u32, c as u32, slopes[ci + k * ci + c][o].magnitude())));
                    }
                    out.near.push(row);
                    out.of_correction.push(slopes.last().expect("the correction")[o].magnitude());
                }
            }
            #[allow(unreachable_patterns)]
            _ => return Err("a part computes airflow, whose step is not linear".to_string()),
        }
    }
    if out.near.iter().flatten().any(|x| !x.2.is_finite()) || out.of_correction.iter().any(|x| !x.is_finite()) {
        return Err("an influence has no bound".to_string());
    }
    Ok(out)
}

impl Influence {
    /// An upper bound of `A v`.
    pub fn apply(&self, v: &[f64]) -> Vec<f64> {
        let (ci, dim) = (self.values, self.own.first().map_or(0, Vec::len));
        // the summaries of `v`, and their mean
        let summary: Vec<Vec<f64>> = self
            .parts
            .iter()
            .map(|own| (0..dim).map(|k| above(own.iter().map(|&i| (0..ci).map(|c| self.projection[k * ci + c] * v[i * ci + c]).sum::<f64>()).sum::<f64>() / own.len().max(1) as f64, own.len() * ci + 1)).collect())
            .collect();
        let mean: Vec<f64> = (0..dim).map(|k| above(summary.iter().map(|s| s[k]).sum::<f64>() / summary.len().max(1) as f64, summary.len() + 1)).collect();
        let mut correction = vec![0.0; v.len() / ci.max(1)];
        for (p, own) in self.parts.iter().enumerate() {
            let g = above((0..dim).map(|k| self.own[p][k] * summary[p][k] + self.mean[p][k] * mean[k]).sum(), 2 * dim);
            own.iter().for_each(|&i| correction[i] = g);
        }
        self.near
            .iter()
            .enumerate()
            .map(|(r, row)| above(row.iter().map(|&(j, c, a)| a * v[j as usize * ci + c as usize]).sum::<f64>() + self.of_correction[r] * correction[r / ci], row.len() + 1))
            .collect()
    }

    /// The smallest `q` found with `A v <= q v`, and its `v` (the largest entry is 1). Any `v > 0` gives a true bound; the better ones come from
    /// applying `A` again and again.
    pub fn factor(&self, tries: usize) -> (f64, Vec<f64>) {
        let n = self.near.len();
        let mut v = vec![1.0; n];
        let mut best = (f64::INFINITY, v.clone());
        for _ in 0..tries {
            let next = self.apply(&v);
            let q = next.iter().zip(&v).map(|(a, b)| (a / b).next_up()).fold(0.0, f64::max);
            if q < best.0 {
                best = (q, v.clone());
            }
            let most = next.iter().copied().fold(0.0, f64::max);
            if !(most.is_finite() && most > 0.0) {
                break;
            }
            // (half of the old one: a step that only swaps two values would never settle; and no entry becomes zero)
            v = next.iter().zip(&v).map(|(a, b)| (0.5 * a / most + 0.5 * b).max(1e-9)).collect();
            let top = v.iter().copied().fold(0.0, f64::max);
            v.iter_mut().for_each(|x| *x /= top);
        }
        best
    }
}

/// What is shown of a model for any first values, every delay and every loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Claim {
    /// No value leaves the range of the first ones.
    Bounded,
    /// All influences on a value together are below 1.
    Contraction,
    Nothing,
}

/// How often `A` is applied to find a good `v`.
const TRIES: usize = 300;

/// What can be said of `model`, and the numbers for the plan.
pub fn claim(model: &Model) -> Result<(Claim, Vec<(String, String)>), String> {
    let a = influence(model, None)?;
    let text = |x: f64| format!("{x:?}");
    let mut numbers = Vec::new();
    let plain = a.apply(&vec![1.0; a.near.len()]).into_iter().fold(0.0, f64::max);
    let (q, v) = a.factor(TRIES);
    // (coefficients that add up to 1 do so only to the rounding of their format)
    let near_one = 1.0 + 64.0 * if model.format == Format::F32 { f64::from(f32::EPSILON) } else { f64::EPSILON };
    let keeps = !a.adds && plain <= near_one;
    let (claim, holds) = if q < 1.0 {
        // what is added from outside: what the model gives when every value of the run is zero
        let zero = influence(model, Some(&vec![Interval::ZERO; model.values_in]))?;
        // (without weights where that is enough: the range is then the plainest)
        let (least, by) = if plain < 1.0 { (1.0, plain) } else { (v.iter().copied().fold(1.0, f64::min), q) };
        let from_outside = zero.gives.iter().map(|g| g.magnitude()).fold(0.0, f64::max);
        numbers.push(("bound of all influences on a value, weighted".to_string(), text(q)));
        let range = if keeps {
            "no value leaves the range of the first ones".to_string()
        } else {
            let times = if least == 1.0 { 1.0 } else { (1.0 / least).next_up() };
            format!("no value is larger than {times:?} times the largest first one, or than {:?}, whichever is more", above(from_outside / least / (1.0 - by), 8))
        };
        (Claim::Contraction, format!("{range}; and where old values are replaced again and again, two runs from different first values, with the same delays and losses, come together"))
    } else {
        numbers.push(("largest sum of the influences on a value".to_string(), text(plain)));
        if keeps { (Claim::Bounded, "no value leaves the range of the first ones".to_string()) } else { (Claim::Nothing, String::new()) }
    };
    if claim == Claim::Nothing {
        numbers.push(("best weighted bound found".to_string(), text(q)));
        numbers.push(("limit".to_string(), if a.adds { "below 1, as the model adds something that no value gives" } else { "1" }.to_string()));
        if let (true, most) = (a.gives.iter().all(|g| g.magnitude().is_finite()), a.gives.iter().map(|g| g.magnitude()).fold(0.0, f64::max)) {
            numbers.push(("largest value the networks can give at all".to_string(), text(most)));
        }
    } else {
        numbers.push(("holds for".to_string(), "any first values, every delay and every loss, apart from rounding".to_string()));
        numbers.push(("what holds".to_string(), holds));
        numbers.push(("not shown".to_string(), "how far the run is from that of one device".to_string()));
    }
    Ok((claim, numbers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::Format;
    use crate::sn::data::Rng;
    use crate::sn::model::{GlobalModel, Local, Summary};
    use crate::sn::{train, Neighbors, Places};

    /// A model with a global model and seeded weights, all of them `size` times as large as at the start of a training.
    fn model(seed: u64, size: f64) -> Model {
        let places = Places::grid([4, 3, 1], 1.0).unwrap();
        let graph = places.graph(&Neighbors::Coupling).unwrap();
        let mut w = train::initial(Format::F64, 4, seed, 1.0, 2, 2);
        let mut rng = Rng(seed + 100);
        w.phi.layers.iter_mut().chain(&mut w.psi.layers).for_each(|l| l.w.iter_mut().chain(&mut l.bias).for_each(|x| *x = size * (*x + 0.1 * rng.symmetric())));
        let mut draw = |n: usize| (0..n).map(|_| size * rng.symmetric()).collect::<Vec<f64>>();
        Model {
            classical: Default::default(),
            format: Format::F64,
            part_of_place: (0..12).map(|i| i % 4 / 2).collect(),
            parts: 2,
            values_in: 2,
            values_out: 2,
            neighbors: graph.adj,
            outside: draw(24),
            local: Local::Shared(Weights::Net(w)),
            rounds: 1,
            summary: Summary { dim: 2, projection: draw(4) },
            global: Some(GlobalModel { dim: 2, hidden: 3, own: draw(6), mean: draw(6), bias: draw(3), out: draw(3), free_in: 0, free_out: 0, extra: Vec::new(), free_w: Vec::new(), free_b: Vec::new() }),
            places,
        }
    }

    #[test]
    fn no_two_inputs_give_outputs_further_apart_than_the_influences_allow() {
        let mut rng = Rng(9);
        for seed in 0..6 {
            let m = model(seed, if seed % 2 == 0 { 1.0 } else { 0.4 });
            let a = influence(&m, None).unwrap();
            let (q, v) = a.factor(200);
            let mut nearest = 0.0f64;
            for k in 0..400 {
                let size = [1e-3, 0.3, 3.0][k % 3];
                let x: Vec<f64> = (0..24).map(|_| rng.symmetric() * 2.0).collect();
                let d: Vec<f64> = v.iter().map(|v| size * v * if k % 2 == 0 { rng.symmetric() } else { rng.symmetric().signum() }).collect();
                let y: Vec<f64> = x.iter().zip(&d).map(|(x, d)| x + d).collect();
                let (gx, gy) = (m.run(&x).unwrap().outputs, m.run(&y).unwrap().outputs);
                let allowed = a.apply(&x.iter().zip(&y).map(|(x, y)| (x - y).abs()).collect::<Vec<_>>());
                for i in 0..24 {
                    let moved = (gx[i] - gy[i]).abs();
                    assert!(moved <= allowed[i] + 1e-12, "seed {seed}, value {i}: {moved} and {}", allowed[i]);
                    nearest = nearest.max(moved / allowed[i]);
                    // (and the weighted form)
                    assert!(moved / v[i] <= q * d.iter().zip(&v).map(|(d, v)| d.abs() / v).fold(0.0, f64::max) + 1e-12);
                }
            }
            // the bound is not empty either
            assert!(nearest > 0.02, "{nearest}");
        }
    }

    #[test]
    fn intervals_hold_what_they_are_made_of() {
        let mut rng = Rng(4);
        let mut draw = || { let (a, b) = (3.0 * rng.symmetric(), 3.0 * rng.symmetric()); (Interval { lo: a.min(b), hi: a.max(b) }, rng.symmetric().abs(), 2.0 * rng.symmetric()) };
        for _ in 0..2000 {
            let ((x, s, w), (y, t, _)) = (draw(), draw());
            let (a, b) = (x.lo + s * (x.hi - x.lo), y.lo + t * (y.hi - y.lo));
            let has = |i: Interval, v: f64| assert!(i.lo <= v && v <= i.hi, "{v} in {i:?}");
            has(x.add(y), a + b);
            has(x.times(w), a * w);
            has(x.tanh(), libm::tanh(a));
            has(x.slope(), 1.0 - libm::tanh(a) * libm::tanh(a));
            let p = Interval { lo: y.lo.abs().min(y.hi.abs()) , hi: y.lo.abs().max(y.hi.abs()) };
            has(x.scaled(p), a * (p.lo + t * (p.hi - p.lo)));
        }
    }

    #[test]
    fn what_cannot_be_bounded_is_said() {
        let mut m = model(1, 1.0);
        m.rounds = 2;
        assert!(claim(&m).unwrap_err().contains("round"));
        m.rounds = 1;
        // weights so small that everything is a contraction, and one that is not finite
        let small = claim(&model(1, 0.05)).unwrap();
        assert_eq!(small.0, Claim::Contraction);
        assert!(small.1.iter().any(|(k, v)| k == "what holds" && v.contains("or than")), "{:?}", small.1);
        assert_eq!(claim(&m).unwrap().0, Claim::Nothing);
        m.summary.projection[0] = f64::INFINITY;
        assert!(!matches!(claim(&m), Ok((Claim::Bounded | Claim::Contraction, _))));
    }
}
