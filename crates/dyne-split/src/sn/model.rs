//! The form of the converted model: small models that read their neighbours only, and one global model
//! (issue #561).
//!
//! **A small model** computes the places of one part on one device. For every place `i` of its own it
//!
//! 1. computes one shared function `phi(own value, neighbour's value, where the neighbour is as seen from i)` for
//!    every neighbour `j` of the place,
//! 2. adds the results in increasing order of the neighbours' numbers, from zero, one at a time,
//! 3. and computes the output with `psi(own value, that sum, the boundary's mark, the value from outside the
//!    domain, the correction g of its part)`.
//!
//! Nothing in this form has a seat for a particular neighbour: when the number or the identity of the
//! neighbours changes, the same weights keep working. On a grid the neighbours are the grid's neighbours and the
//! form is the same.
//!
//! **The summary** of a part is the mean over its places of a linear projection of the place's value. **The
//! global model** receives every part's summary, and nothing else, and returns one correction per part. Its
//! form does not depend on the number of parts: the correction of part `p` is a function of `p`'s summary and of
//! the mean of all summaries, with the same weights for every part.
//!
//! Two kinds of weights: **linear** ([`LinearWeights`]: `phi` multiplies the two values by coefficients, `psi`
//! adds; what a conversion without training gives) and **networks** ([`NetWeights`]: `phi` and `psi` are small
//! dense networks; what training gives). Every sum is computed in the model's number format, one term at a time
//! in a fixed order ([`crate::num::Format`]), so two runs give the same bits.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;
use std::{format, vec};

use crate::dense::{Arithmetic, DenseLayer, Network};
use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::sn::places::Places;

/// One term of a linear `phi`: for a neighbour at the relative position `rel`, `own * (own values) + neighbor *
/// (neighbour's values)`. With several values per place `own` and `neighbor` are matrices, row by row:
/// `m[o * values_in + c]` multiplies input value `c` for output value `o`.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    pub rel: [f64; 3],
    pub own: Vec<f64>,
    pub neighbor: Vec<f64>,
}

/// Linear weights: the output of a place is `own * (own values) + Σ phi + (values from outside) + g`, where a
/// neighbour whose relative position is in no term adds nothing. `own` is a matrix like a [`Term`]'s.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearWeights {
    pub own: Vec<f64>,
    pub terms: Vec<Term>,
}

impl LinearWeights {
    pub(crate) fn term(&self, rel: [f64; 3]) -> Option<&Term> {
        let same = |t: &&Term| t.rel.iter().zip(&rel).all(|(a, b)| a.to_bits() == b.to_bits() || (*a == 0.0 && *b == 0.0));
        self.terms.iter().find(same)
    }
}

/// Network weights. `phi` takes `(own values, neighbour's values, relative position: 3 numbers)` and gives a
/// message; `psi` takes `(own values, the sum of the messages, the boundary's mark, the values from outside, the
/// correction)` and gives the output values.
#[derive(Clone, Debug, PartialEq)]
pub struct NetWeights {
    pub phi: Network,
    pub psi: Network,
    /// The relative position is divided by this before `phi` reads it (the largest distance along an axis
    /// between connected places where the weights were trained), so the weights serve a domain of another size.
    pub rel_scale: f64,
}

/// The number of inputs of `phi` for `values_in` values per place.
pub const fn phi_inputs(values_in: usize) -> usize {
    2 * values_in + 3
}

/// The number of inputs of `psi` besides the summed message.
pub const fn psi_extra_inputs(values_in: usize, values_out: usize) -> usize {
    values_in + values_out + 2
}

/// One step of airflow (the lattice Boltzmann method) at a place, which is no weighted sum: a place holds the populations of its
/// directions, 9 on a 2D grid and 19 on a 3D one. Population `k` of the next step is the collided population `k` of the
/// place `from[k]`, or the place's own collided opposite one where there is a wall (`None`). So a place collides what it
/// has of every neighbour itself, and gets the populations only.
#[derive(Clone, Debug, PartialEq)]
pub struct AirWeights {
    pub tau: f64,
    /// Per population; the first, at rest, comes from the place itself.
    pub from: Vec<Option<usize>>,
}

impl AirWeights {
    /// The next populations of the place, from those of any place, in `format`.
    fn step<'u>(&self, format: Format, own: &[f64], of: &dyn Fn(usize) -> &'u [f64]) -> Vec<f64> {
        let arithmetic = if format == Format::F32 { crate::builtin_run::Arithmetic::F32 } else { crate::builtin_run::Arithmetic::F64 };
        let axes = if self.from.len() == crate::lattice::MOST { 3 } else { 2 };
        let lattice = crate::lattice::Lattice::for_axes(axes).expect("2 or 3 axes");
        let omega = arithmetic.omega(self.tau);
        let mine = lattice.collide(arithmetic, own, omega);
        self.from.iter().enumerate().map(|(k, from)| match from {
            _ if k == 0 => mine[0],
            None => mine[lattice.opp(k)],
            Some(j) => lattice.collide(arithmetic, of(*j), omega)[k],
        }).collect()
    }
}

/// The weights of a place.
#[derive(Clone, Debug, PartialEq)]
pub enum Weights {
    Linear(LinearWeights),
    Net(NetWeights),
    Air(AirWeights),
}

/// One step of airflow over all places ([`AirWeights`]), as [`LinearModel`](crate::sn::LinearModel) is one of a linear equation.
#[derive(Clone, Debug, PartialEq)]
pub struct AirModel {
    pub format: Format,
    pub tau: f64,
    /// Per place and population: the place it comes from, or `None` at a wall.
    pub from: Vec<Vec<Option<usize>>>,
}

impl AirModel {
    /// The populations of a place.
    pub fn values(&self) -> usize {
        self.from.first().map_or(0, Vec::len)
    }

    pub fn weights(&self, place: usize) -> Weights {
        Weights::Air(AirWeights { tau: self.tau, from: self.from[place].clone() })
    }

    /// The places that `place` reads besides itself.
    pub fn reads(&self, place: usize) -> impl Iterator<Item = usize> + '_ {
        self.from[place].iter().skip(1).flatten().copied().filter(move |&j| j != place)
    }

    /// One step from the populations of all places.
    pub fn eval(&self, x: &[f64]) -> Vec<f64> {
        let q = self.values();
        let x: Vec<f64> = x.iter().map(|&v| self.format.round(v)).collect();
        (0..self.from.len()).flat_map(|i| AirWeights { tau: self.tau, from: self.from[i].clone() }.step(self.format, &x[i * q..(i + 1) * q], &|j| &x[j * q..(j + 1) * q])).collect()
    }
}

/// Whether every place uses the same weights.
#[derive(Clone, Debug, PartialEq)]
pub enum Local {
    /// One set of weights for every place of every small model.
    Shared(Weights),
    /// One set of weights per place.
    PerPlace(Vec<Weights>),
}

impl Local {
    pub fn of(&self, place: usize) -> &Weights {
        match self {
            Local::Shared(w) => w,
            Local::PerPlace(list) => &list[place],
        }
    }

    pub fn is_shared(&self) -> bool {
        matches!(self, Local::Shared(_))
    }
}

/// The summary of a part: component `k` is the mean over the part's places of `Σ_c projection[k * values_in + c]
/// * value c of the place`.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// The summary's dimension.
    pub dim: usize,
    pub projection: Vec<f64>,
}

impl Summary {
    /// The summary's dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }
}

/// The global model: the correction of part `p` is `Σ_h out[h] * tanh(Σ_k own[h][k] * s_p[k] + Σ_k mean[h][k] *
/// m[k] + bias[h])`, where `s_p` is the part's summary and `m` the mean of all parts' summaries. The same weights
/// serve any number of parts.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalModel {
    /// The summary's dimension and the width of the hidden layer.
    pub dim: usize,
    pub hidden: usize,
    /// `own[h * dim + k]`, `mean[h * dim + k]`.
    pub own: Vec<f64>,
    pub mean: Vec<f64>,
    pub bias: Vec<f64>,
    /// The output layer; all zero until training changes it, so the correction starts at zero.
    pub out: Vec<f64>,
    /// The model's inputs that have no place (the words of an instruction, for example) and its outputs that
    /// have none (one answer for the whole domain): how many of each. The global model reads the first besides
    /// the summaries, through `extra[h * free_in + f]`, and gives the second, where `e` are the inputs without a
    /// place:
    ///
    /// ```text
    /// Σ_h free_w[o * hidden + h] * tanh(Σ_k (own[h][k] + mean[h][k]) * m[k] + Σ_f extra[h][f] * e[f] + bias[h]) + free_b[o]
    /// ```
    ///
    /// All empty when every element has a place.
    pub free_in: usize,
    pub free_out: usize,
    pub extra: Vec<f64>,
    pub free_w: Vec<f64>,
    pub free_b: Vec<f64>,
}

impl GlobalModel {
    fn mean(&self, format: Format, summaries: &[Vec<f64>]) -> Vec<f64> {
        let n = format;
        (0..self.dim).map(|k| n.div(n.sum(summaries.iter().map(|s| s[k])), n.round(summaries.len() as f64))).collect()
    }

    /// The sum before the tanh of hidden unit `h` for the summary `s` (of a part, or the mean itself).
    fn hidden_sum(&self, n: Format, h: usize, s: &[f64], mean: &[f64], free: &[f64]) -> f64 {
        let mut z = 0.0f64;
        for k in 0..self.dim {
            z = n.add(z, n.mul(self.own[h * self.dim + k], s[k]));
        }
        for k in 0..self.dim {
            z = n.add(z, n.mul(self.mean[h * self.dim + k], mean[k]));
        }
        for f in 0..self.free_in {
            z = n.add(z, n.mul(self.extra[h * self.free_in + f], free[f]));
        }
        n.add(z, self.bias[h])
    }

    /// The corrections of all parts from all parts' summaries and the inputs that have no place, and nothing
    /// else.
    pub fn corrections(&self, format: Format, summaries: &[Vec<f64>], free: &[f64]) -> Vec<f64> {
        let n = format;
        let mean = self.mean(n, summaries);
        summaries
            .iter()
            .map(|s| {
                let mut g = 0.0f64;
                for h in 0..self.hidden {
                    g = n.add(g, n.mul(self.out[h], n.tanh(self.hidden_sum(n, h, s, &mean, free))));
                }
                g
            })
            .collect()
    }

    /// The outputs that have no place, from all parts' summaries and the inputs that have no place.
    pub fn free_outputs(&self, format: Format, summaries: &[Vec<f64>], free: &[f64]) -> Vec<f64> {
        let n = format;
        if self.free_out == 0 {
            return Vec::new();
        }
        let mean = self.mean(n, summaries);
        let t: Vec<f64> = (0..self.hidden).map(|h| n.tanh(self.hidden_sum(n, h, &mean, &mean, free))).collect();
        (0..self.free_out)
            .map(|o| {
                let mut y = 0.0f64;
                for h in 0..self.hidden {
                    y = n.add(y, n.mul(self.free_w[o * self.hidden + h], t[h]));
                }
                n.add(y, self.free_b[o])
            })
            .collect()
    }
}

/// The converted model.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    /// The number format of every device and of the single-device run.
    pub format: Format,
    pub places: Places,
    /// The small model (part) that computes each place, and the number of small models.
    pub part_of_place: Vec<usize>,
    pub parts: usize,
    /// How many values a place reads and how many it gives. Input element `p * values_in + c` is value `c` of
    /// place `p`, and likewise for outputs.
    pub values_in: usize,
    pub values_out: usize,
    /// For every place its neighbours, in increasing order ([`crate::sn::Decided::place`]). The only part of the
    /// model that changes when neighbours are decided again.
    pub neighbors: Vec<Vec<usize>>,
    /// The values that reach each place from outside the domain (the boundary's value times its coefficient,
    /// the original model's constant term), one per output value: `outside[p * values_out + o]`. Inputs of the
    /// place, not weights.
    pub outside: Vec<f64>,
    pub local: Local,
    /// The places whose part computes with a classical solver instead of the weights in `local`
    /// ([`crate::sn::Converted::replace_solver`]): their coefficients, by place. Such a place reads the same
    /// neighbours' values and gives the same outputs as before; it does not apply the global model's correction,
    /// which was made for a small model. Empty after [`crate::sn::convert`].
    pub classical: std::collections::BTreeMap<usize, Weights>,
    /// How many times the small models exchange values and compute: the output of one round is the input of the
    /// next.
    pub rounds: u32,
    pub summary: Summary,
    /// `None` only when the global model was forbidden; such a result is not a structure-native model.
    pub global: Option<GlobalModel>,
}

/// One run of the model.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// The outputs of the places, place by place.
    pub outputs: Vec<f64>,
    /// The outputs that have no place (from the global model); empty when every output has a place.
    pub free_outputs: Vec<f64>,
    /// Every part's summary and correction (the correction is zero without a global model).
    pub summaries: Vec<Vec<f64>>,
    pub corrections: Vec<f64>,
    /// The values that went from one small model to another: `(from part, to part, number of values)` (every value
    /// of a place that is read counts) summed over
    /// the rounds, in increasing order. Only neighbours appear.
    pub exchanged: Vec<(usize, usize, u64)>,
}

/// `net` applied to `x` in its arithmetic, sums one product at a time in the order of the inputs.
pub(crate) fn forward(net: &Network, x: &[f64]) -> Vec<f64> {
    let n = net.arithmetic.format;
    let mut a: Vec<f64> = x.to_vec();
    for ly in &net.layers {
        let mut next = Vec::with_capacity(ly.n_out);
        for i in 0..ly.n_out {
            let mut acc = 0.0f64;
            for (w, v) in ly.w[i * ly.n_in..(i + 1) * ly.n_in].iter().zip(&a) {
                acc = n.add(acc, n.mul(*w, *v));
            }
            acc = n.add(acc, ly.bias[i]);
            next.push(net.arithmetic.activate(ly.act, acc));
        }
        a = next;
    }
    a
}

/// A dense layer of zeros.
pub(crate) fn layer(n_in: usize, n_out: usize, act: u32) -> DenseLayer {
    DenseLayer { n_in, n_out, act, w: vec![0.0; n_in * n_out], bias: vec![0.0; n_out] }
}

/// A network in the format `format` with Dyne's own functions.
pub(crate) fn network(format: Format, layers: Vec<DenseLayer>) -> Network {
    Network { layers, weights_f32: format == Format::F32, clip: None, arithmetic: Arithmetic::of(format) }
}

impl Model {
    /// The number of places.
    pub fn len(&self) -> usize {
        self.part_of_place.len()
    }

    pub fn is_empty(&self) -> bool {
        self.part_of_place.is_empty()
    }

    /// The places of part `p`, in increasing order.
    pub fn places_of(&self, p: usize) -> Vec<usize> {
        (0..self.len()).filter(|&i| self.part_of_place[i] == p).collect()
    }

    /// The weights place `i` computes with: its part's classical solver, or `local`.
    pub fn weights_of(&self, i: usize) -> &Weights {
        self.classical.get(&i).unwrap_or_else(|| self.local.of(i))
    }

    /// The output values of place `i` from the values `u` of the places and the correction `g` of its part.
    /// Reads the values of place `i` and of its neighbours only.
    pub fn place_output(&self, i: usize, u: &[f64], g: f64) -> Vec<f64> {
        let n = self.format;
        let (ci, co) = (self.values_in, self.values_out);
        let of = |p: usize| &u[p * ci..(p + 1) * ci];
        let own = of(i);
        let g = if self.classical.contains_key(&i) { 0.0 } else { g };
        match self.weights_of(i) {
            // (the step is the solver's: what comes from outside is in it, and no correction is added)
            Weights::Air(w) => w.step(n, own, &of),
            Weights::Linear(w) => {
                let mut sum = vec![0.0f64; co];
                for &j in &self.neighbors[i] {
                    if let Some(t) = w.term(self.places.relative(i, j)) {
                        let other = of(j);
                        for o in 0..co {
                            let a = n.sum_products(t.own[o * ci..(o + 1) * ci].iter().copied().zip(own.iter().copied()));
                            let b = n.sum_products(t.neighbor[o * ci..(o + 1) * ci].iter().copied().zip(other.iter().copied()));
                            sum[o] = n.add(sum[o], n.add(a, b));
                        }
                    }
                }
                (0..co)
                    .map(|o| {
                        let d = n.sum_products(w.own[o * ci..(o + 1) * ci].iter().copied().zip(own.iter().copied()));
                        n.add(n.add(n.add(d, sum[o]), self.outside[i * co + o]), g)
                    })
                    .collect()
            }
            Weights::Net(w) => {
                let m = w.phi.layers.last().map_or(0, |l| l.n_out);
                let mut sum = vec![0.0f64; m];
                let mut z = Vec::with_capacity(phi_inputs(ci));
                for &j in &self.neighbors[i] {
                    let rel = self.places.relative(i, j);
                    z.clear();
                    z.extend_from_slice(own);
                    z.extend_from_slice(of(j));
                    z.extend(rel.iter().map(|&r| n.div(n.round(r), w.rel_scale)));
                    let message = forward(&w.phi, &z);
                    for (s, v) in sum.iter_mut().zip(&message) {
                        *s = n.add(*s, *v);
                    }
                }
                let mut q = Vec::with_capacity(m + psi_extra_inputs(ci, co));
                q.extend_from_slice(own);
                q.extend_from_slice(&sum);
                q.push(if self.places.boundary[i] { 1.0 } else { 0.0 });
                q.extend_from_slice(&self.outside[i * co..(i + 1) * co]);
                q.push(g);
                forward(&w.psi, &q)
            }
        }
    }

    /// Every part's summary of the values `u`: it reads the part's own places only.
    pub fn summaries(&self, u: &[f64]) -> Vec<Vec<f64>> {
        (0..self.parts).map(|p| self.summary_of(p, u)).collect()
    }

    /// The summary of part `p`, from the values of its own places in `u`.
    pub fn summary_of(&self, p: usize, u: &[f64]) -> Vec<f64> {
        let n = self.format;
        let own = self.places_of(p);
        let count = n.round(own.len().max(1) as f64);
        let ci = self.values_in;
        (0..self.summary.dim)
            .map(|k| {
                let row = &self.summary.projection[k * ci..(k + 1) * ci];
                n.div(n.sum(own.iter().flat_map(|&i| row.iter().zip(&u[i * ci..(i + 1) * ci]).map(move |(&w, &v)| n.mul(w, v)))), count)
            })
            .collect()
    }

    /// The number of inputs that have no place, and of outputs that have none.
    pub fn free(&self) -> (usize, usize) {
        self.global.as_ref().map_or((0, 0), |g| (g.free_in, g.free_out))
    }

    fn check_input(&self, x: &[f64]) -> SplitResult<()> {
        if x.len() != self.len() * self.values_in + self.free().0 {
            return Err(SplitError::bad_input("input", format!("{} values for {} places of {} values each and {} inputs without a place", x.len(), self.len(), self.values_in, self.free().0)));
        }
        if self.rounds > 1 && self.values_in != self.values_out {
            return Err(SplitError::bad_input("rounds", "more than one round needs as many output values per place as input values"));
        }
        Ok(())
    }

    /// Runs the model: the parts send their summaries of the input to the global model, which returns the
    /// corrections (zero without a global model); then the small models exchange their neighbours' values and
    /// compute, `rounds` times. `x` holds the values of the places, place by place, then the inputs that have no
    /// place; those go to the global model only, which also gives the outputs that have no place.
    pub fn run(&self, x: &[f64]) -> SplitResult<Run> {
        self.check_input(x)?;
        let u: Vec<f64> = x.iter().map(|&v| self.format.round(v)).collect();
        let (placed, free) = u.split_at(self.len() * self.values_in);
        let summaries = self.summaries(placed);
        let (corrections, free_outputs) = match &self.global {
            Some(g) => (g.corrections(self.format, &summaries, free), g.free_outputs(self.format, &summaries, free)),
            None => (vec![0.0; self.parts], Vec::new()),
        };
        let mut run = self.run_with(x, &corrections)?;
        run.free_outputs = free_outputs;
        Ok(run)
    }

    /// [`Model::run`] with the corrections given instead of computed by the global model.
    pub fn run_with(&self, x: &[f64], corrections: &[f64]) -> SplitResult<Run> {
        self.check_input(x)?;
        if corrections.len() != self.parts {
            return Err(SplitError::bad_input("corrections", format!("{} corrections for {} parts", corrections.len(), self.parts)));
        }
        let mut u: Vec<f64> = x[..self.len() * self.values_in].iter().map(|&v| self.format.round(v)).collect();
        let summaries = self.summaries(&u);
        // what one round sends: every place read across two parts, once per reading part
        let mut sent: Vec<(usize, usize, usize)> = Vec::new();
        for i in 0..self.len() {
            for &j in &self.neighbors[i] {
                if self.part_of_place[j] != self.part_of_place[i] {
                    sent.push((self.part_of_place[j], self.part_of_place[i], j));
                }
            }
        }
        sent.sort_unstable();
        sent.dedup();
        let mut exchanged: Vec<(usize, usize, u64)> = Vec::new();
        for &(from, to, _) in &sent {
            match exchanged.last_mut() {
                Some(e) if e.0 == from && e.1 == to => e.2 += u64::from(self.rounds) * self.values_in as u64,
                _ => exchanged.push((from, to, u64::from(self.rounds) * self.values_in as u64)),
            }
        }
        for _ in 0..self.rounds {
            u = (0..self.len()).flat_map(|i| self.place_output(i, &u, corrections[self.part_of_place[i]])).collect();
        }
        Ok(Run { outputs: u, free_outputs: Vec::new(), summaries, corrections: corrections.to_vec(), exchanged })
    }
}
