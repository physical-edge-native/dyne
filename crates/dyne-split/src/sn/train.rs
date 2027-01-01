//! Training the converted model against the original (issue #561).
//!
//! The objective is the mean over the data of the squared difference between the original model's outputs and
//! the converted model's. Everything that could make two runs differ is fixed:
//!
//! - **the optimiser**: Adam with a step of 1/100, decay rates 9/10 and 999/1000 and a floor of 1e-8;
//! - **the seed** of the initial weights ([`crate::sn::Settings::seed`]; uniform, scaled by the layer's size; the
//!   global model's output layer starts at zero, so the correction starts at zero);
//! - **the order of the batches**: the training data in their order, `batch` samples at a time, from the start
//!   again after the end;
//! - **the sums**: every sum, of a forward pass and of a gradient, starts from zero and adds one term at a time
//!   in a fixed order (samples in order, places in order, neighbours in increasing order), in the model's number
//!   format ([`crate::num::Format`]), with Dyne's own `tanh`.
//!
//! **Outputs in different units.** The outputs of a model recorded elsewhere can differ in size by orders of
//! magnitude (a depth near 1, a focal length in pixels near 500), and a step of 1/100 then never reaches the
//! large ones. For such a model ([`OutputScale`]) the output layers start at the mean of every output value over
//! the training data and take steps in proportion to its deviation. The objective is the same; only where the
//! output layers start and how far they step differ. The finished weights hold no trace of it. Likewise the weights
//! by which the global model reads the inputs without a place (a word's number can be 30,000) start and step in
//! inverse proportion to the input's deviation ([`free_deviations`]); an input that never changes gets weight zero.
//!
//! Training stops when the measure on the data set aside reaches the threshold; it is looked at every
//! [`CHECK_EVERY`] steps and after the last step. If it is not reached in `max_steps` steps the conversion stops
//! with `E_TASK_METRIC`.
//!
//! The trained weights are shared by every place: `phi` is one layer (`tanh`), `psi` is one hidden layer (`tanh`)
//! and a linear output, both of the configured width.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;
use std::vec;

use mlp_core::{ACT_NONE, ACT_TANH};

use crate::error::SplitResult;
use crate::num::Format;
use crate::sn::data::Rng;
use crate::sn::model::{layer, network, phi_inputs, psi_extra_inputs, GlobalModel, Local, Model, NetWeights, Weights};
use crate::sn::places::{PlaceGraph, Places};

/// The measure on the data set aside is computed every this many steps (and after the last one).
pub const CHECK_EVERY: u64 = 25;

/// The step of the optimiser, and its other constants.
pub const RATE: f64 = 0.01;
const BETA1: f64 = 0.9;
const BETA2: f64 = 0.999;
const FLOOR: f64 = 1e-8;

/// The largest distance along an axis between two connected places (1 if all are at one point).
pub fn rel_scale(places: &Places, graph: &PlaceGraph) -> f64 {
    let mut most = 0.0f64;
    for (i, adj) in graph.adj.iter().enumerate() {
        for &j in adj {
            for c in places.relative(i, j) {
                most = most.max(c.abs());
            }
        }
    }
    if most > 0.0 {
        most
    } else {
        1.0
    }
}

/// The initial weights of the small models for places of `values_in` input and `values_out` output values:
/// uniform in `±sqrt(6 / (inputs + outputs))` per layer, from the seed.
pub fn initial(format: Format, hidden: usize, seed: u64, rel_scale: f64, values_in: usize, values_out: usize) -> NetWeights {
    let mut rng = Rng(seed ^ 0x736D_616C_6C);
    let mut fill = |n_in: usize, n_out: usize, act: u32| {
        let mut l = layer(n_in, n_out, act);
        let limit = libm::sqrt(6.0 / (n_in + n_out) as f64);
        for w in l.w.iter_mut() {
            *w = format.round(rng.symmetric() * limit);
        }
        l
    };
    let phi = network(format, vec![fill(phi_inputs(values_in), hidden, ACT_TANH)]);
    let psi = network(format, vec![fill(hidden + psi_extra_inputs(values_in, values_out), hidden, ACT_TANH), fill(hidden, values_out, ACT_NONE)]);
    NetWeights { phi, psi, rel_scale: format.round(rel_scale) }
}

/// Every trained number in one fixed order: `phi` (weights, biases), `psi` layer by layer, the summary's
/// projection, the global model (own, mean, bias, out).
struct Params {
    v: Vec<f64>,
    hidden: usize,
    dim: usize,
    has_global: bool,
    ci: usize,
    co: usize,
    fi: usize,
    fo: usize,
}

struct Layout {
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
    w3: usize,
    b3: usize,
    proj: usize,
    own: usize,
    mean: usize,
    bias: usize,
    out: usize,
    extra: usize,
    free_w: usize,
    free_b: usize,
    len: usize,
}

impl Params {
    fn layout(&self) -> Layout {
        let (h, d) = (self.hidden, self.dim);
        let q = h + psi_extra_inputs(self.ci, self.co);
        let w1 = 0;
        let b1 = w1 + h * phi_inputs(self.ci);
        let w2 = b1 + h;
        let b2 = w2 + h * q;
        let w3 = b2 + h;
        let b3 = w3 + self.co * h;
        let proj = b3 + self.co;
        let own = proj + d * self.ci;
        let mean = own + h * d;
        let bias = mean + h * d;
        let out = bias + h;
        let extra = out + h;
        let free_w = extra + h * self.fi;
        let free_b = free_w + self.fo * h;
        let len = if self.has_global { free_b + self.fo } else { proj };
        Layout { w1, b1, w2, b2, w3, b3, proj, own, mean, bias, out, extra, free_w, free_b, len }
    }

    fn of(model: &Model, weights: &NetWeights) -> Params {
        let hidden = weights.phi.layers[0].n_out;
        let dim = model.summary.dim();
        let mut v = Vec::new();
        v.extend_from_slice(&weights.phi.layers[0].w);
        v.extend_from_slice(&weights.phi.layers[0].bias);
        for l in &weights.psi.layers {
            v.extend_from_slice(&l.w);
            v.extend_from_slice(&l.bias);
        }
        if let Some(g) = &model.global {
            v.extend_from_slice(&model.summary.projection);
            v.extend_from_slice(&g.own);
            v.extend_from_slice(&g.mean);
            v.extend_from_slice(&g.bias);
            v.extend_from_slice(&g.out);
            v.extend_from_slice(&g.extra);
            v.extend_from_slice(&g.free_w);
            v.extend_from_slice(&g.free_b);
        }
        let (fi, fo) = model.free();
        Params { v, hidden, dim, has_global: model.global.is_some(), ci: model.values_in, co: model.values_out, fi, fo }
    }

    fn write(&self, model: &mut Model, rel_scale: f64) {
        let l = self.layout();
        let (h, d) = (self.hidden, self.dim);
        let format = model.format;
        let mut phi = layer(phi_inputs(self.ci), h, ACT_TANH);
        phi.w.copy_from_slice(&self.v[l.w1..l.b1]);
        phi.bias.copy_from_slice(&self.v[l.b1..l.w2]);
        let mut hid = layer(h + psi_extra_inputs(self.ci, self.co), h, ACT_TANH);
        hid.w.copy_from_slice(&self.v[l.w2..l.b2]);
        hid.bias.copy_from_slice(&self.v[l.b2..l.w3]);
        let mut last = layer(h, self.co, ACT_NONE);
        last.w.copy_from_slice(&self.v[l.w3..l.b3]);
        last.bias.copy_from_slice(&self.v[l.b3..l.proj]);
        model.local = Local::Shared(Weights::Net(NetWeights { phi: network(format, vec![phi]), psi: network(format, vec![hid, last]), rel_scale }));
        if self.has_global {
            model.summary.projection = self.v[l.proj..l.own].to_vec();
            model.summary.dim = d;
            model.global = Some(GlobalModel {
                dim: d,
                hidden: h,
                own: self.v[l.own..l.mean].to_vec(),
                mean: self.v[l.mean..l.bias].to_vec(),
                bias: self.v[l.bias..l.out].to_vec(),
                out: self.v[l.out..l.extra].to_vec(),
                free_in: self.fi,
                free_out: self.fo,
                extra: self.v[l.extra..l.free_w].to_vec(),
                free_w: self.v[l.free_w..l.free_b].to_vec(),
                free_b: self.v[l.free_b..l.len].to_vec(),
            });
        }
    }
}

/// The sum of the squared differences of one sample, with its gradient added to `grad` (scaled by `scale`). `weight`: what every
/// difference is multiplied by first (`None`: they are taken as they are).
#[allow(clippy::too_many_arguments)]
fn sample_gradient(model: &Model, p: &Params, rel: &[Vec<[f64; 3]>], x: &[f64], want: &[f64], weight: Option<&[f64]>, scale: f64, grad: &mut [f64]) -> f64 {
    let n = model.format;
    // a difference for the loss, and its derivative with respect to the output
    let weighed = |diff: f64, at: usize| match weight {
        None => (diff, n.mul(2.0, diff)),
        Some(w) => {
            let d = n.mul(diff, w[at]);
            (d, n.mul(n.mul(2.0, d), w[at]))
        }
    };
    let l = p.layout();
    let (h, d, ci, co, fi, fo) = (p.hidden, p.dim, p.ci, p.co, p.fi, p.fo);
    let pin = phi_inputs(ci);
    let q_len = h + psi_extra_inputs(ci, co);
    let places = model.len();
    let parts = model.parts;
    let v = &p.v;
    let all: Vec<f64> = x.iter().map(|&a| n.round(a)).collect();
    // the values of the places, then the inputs without a place; the outputs likewise
    let (u, e) = all.split_at(places * ci);
    let (want, want_free) = want.split_at(places * co);
    // the summaries, their mean and the corrections
    let mut own_places: Vec<Vec<usize>> = vec![Vec::new(); parts];
    for i in 0..places {
        own_places[model.part_of_place[i]].push(i);
    }
    let mut mean_u = vec![0.0f64; parts * ci];
    let mut s = vec![0.0f64; parts * d];
    let mut m = vec![0.0f64; d];
    let mut t = vec![0.0f64; parts * h];
    let mut g = vec![0.0f64; parts];
    if p.has_global {
        for part in 0..parts {
            let count = n.round(own_places[part].len().max(1) as f64);
            for k in 0..d {
                let row = &v[l.proj + k * ci..l.proj + (k + 1) * ci];
                s[part * d + k] = n.div(n.sum(own_places[part].iter().flat_map(|&i| row.iter().zip(&u[i * ci..(i + 1) * ci]).map(|(&w, &a)| n.mul(w, a)))), count);
            }
            // the mean of the part's values, for the projection's gradient
            for c in 0..ci {
                mean_u[part * ci + c] = n.div(n.sum(own_places[part].iter().map(|&i| u[i * ci + c])), count);
            }
        }
        for k in 0..d {
            m[k] = n.div(n.sum((0..parts).map(|part| s[part * d + k])), n.round(parts as f64));
        }
        for part in 0..parts {
            let mut acc = 0.0f64;
            for j in 0..h {
                let mut z = 0.0f64;
                for k in 0..d {
                    z = n.add(z, n.mul(v[l.own + j * d + k], s[part * d + k]));
                }
                for k in 0..d {
                    z = n.add(z, n.mul(v[l.mean + j * d + k], m[k]));
                }
                for f in 0..fi {
                    z = n.add(z, n.mul(v[l.extra + j * fi + f], e[f]));
                }
                z = n.add(z, v[l.bias + j]);
                t[part * h + j] = n.tanh(z);
                acc = n.add(acc, n.mul(v[l.out + j], t[part * h + j]));
            }
            g[part] = acc;
        }
    }
    let mut dg = vec![0.0f64; parts];
    let mut loss = 0.0f64;
    let mut a = vec![0.0f64; h];
    let mut q = vec![0.0f64; q_len];
    let mut hid = vec![0.0f64; h];
    let mut dq = vec![0.0f64; q_len];
    let mut dhid = vec![0.0f64; h];
    let mut z = vec![0.0f64; pin];
    for i in 0..places {
        let part = model.part_of_place[i];
        let nb = &model.neighbors[i];
        // phi for every neighbour, kept for the way back
        let mut msgs = vec![0.0f64; nb.len() * h];
        let mut zin = vec![0.0f64; nb.len() * pin];
        let mut sum = vec![0.0f64; h];
        for (e, &j) in nb.iter().enumerate() {
            z[..ci].copy_from_slice(&u[i * ci..(i + 1) * ci]);
            z[ci..2 * ci].copy_from_slice(&u[j * ci..(j + 1) * ci]);
            z[2 * ci..].copy_from_slice(&rel[i][e]);
            zin[e * pin..(e + 1) * pin].copy_from_slice(&z);
            for o in 0..h {
                let mut acc = 0.0f64;
                for (c, zc) in z.iter().enumerate() {
                    acc = n.add(acc, n.mul(v[l.w1 + o * pin + c], *zc));
                }
                a[o] = n.tanh(n.add(acc, v[l.b1 + o]));
            }
            msgs[e * h..(e + 1) * h].copy_from_slice(&a);
            for o in 0..h {
                sum[o] = n.add(sum[o], a[o]);
            }
        }
        q[..ci].copy_from_slice(&u[i * ci..(i + 1) * ci]);
        q[ci..ci + h].copy_from_slice(&sum);
        q[ci + h] = if model.places.boundary[i] { 1.0 } else { 0.0 };
        q[ci + h + 1..ci + h + 1 + co].copy_from_slice(&model.outside[i * co..(i + 1) * co]);
        q[q_len - 1] = g[part];
        for o in 0..h {
            let mut acc = 0.0f64;
            for c in 0..q_len {
                acc = n.add(acc, n.mul(v[l.w2 + o * q_len + c], q[c]));
            }
            hid[o] = n.tanh(n.add(acc, v[l.b2 + o]));
        }
        dhid.iter_mut().for_each(|c| *c = 0.0);
        for k in 0..co {
            let mut y = 0.0f64;
            for o in 0..h {
                y = n.add(y, n.mul(v[l.w3 + k * h + o], hid[o]));
            }
            y = n.add(y, v[l.b3 + k]);
            // a value the place does not have is not a number: it is not compared
            let diff = if want[i * co + k].is_nan() { 0.0 } else { n.sub(y, n.round(want[i * co + k])) };
            let (diff, back) = weighed(diff, i * co + k);
            loss = n.add(loss, n.mul(diff, diff));
            // the way back through the output layer
            let dy = n.mul(back, scale);
            grad[l.b3 + k] = n.add(grad[l.b3 + k], dy);
            for o in 0..h {
                grad[l.w3 + k * h + o] = n.add(grad[l.w3 + k * h + o], n.mul(dy, hid[o]));
                dhid[o] = n.add(dhid[o], n.mul(dy, v[l.w3 + k * h + o]));
            }
        }
        dq.iter_mut().for_each(|c| *c = 0.0);
        for o in 0..h {
            let dz = n.mul(dhid[o], n.sub(1.0, n.mul(hid[o], hid[o])));
            grad[l.b2 + o] = n.add(grad[l.b2 + o], dz);
            for c in 0..q_len {
                grad[l.w2 + o * q_len + c] = n.add(grad[l.w2 + o * q_len + c], n.mul(dz, q[c]));
                dq[c] = n.add(dq[c], n.mul(dz, v[l.w2 + o * q_len + c]));
            }
        }
        dg[part] = n.add(dg[part], dq[q_len - 1]);
        for e in 0..nb.len() {
            for o in 0..h {
                let ao = msgs[e * h + o];
                let dz = n.mul(dq[ci + o], n.sub(1.0, n.mul(ao, ao)));
                grad[l.b1 + o] = n.add(grad[l.b1 + o], dz);
                for c in 0..pin {
                    grad[l.w1 + o * pin + c] = n.add(grad[l.w1 + o * pin + c], n.mul(dz, zin[e * pin + c]));
                }
            }
        }
    }
    if p.has_global {
        let mut ds = vec![0.0f64; parts * d];
        let mut dm = vec![0.0f64; d];
        if fo > 0 {
            // the outputs without a place: the same hidden layer at the mean of the summaries
            let mut t0 = vec![0.0f64; h];
            for j in 0..h {
                let mut z = 0.0f64;
                for k in 0..d {
                    z = n.add(z, n.mul(v[l.own + j * d + k], m[k]));
                }
                for k in 0..d {
                    z = n.add(z, n.mul(v[l.mean + j * d + k], m[k]));
                }
                for f in 0..fi {
                    z = n.add(z, n.mul(v[l.extra + j * fi + f], e[f]));
                }
                t0[j] = n.tanh(n.add(z, v[l.bias + j]));
            }
            let mut dt0 = vec![0.0f64; h];
            for o in 0..fo {
                let mut y = 0.0f64;
                for j in 0..h {
                    y = n.add(y, n.mul(v[l.free_w + o * h + j], t0[j]));
                }
                y = n.add(y, v[l.free_b + o]);
                let (diff, back) = weighed(n.sub(y, n.round(want_free[o])), want.len() - want_free.len() + o);
                loss = n.add(loss, n.mul(diff, diff));
                let dy = n.mul(back, scale);
                grad[l.free_b + o] = n.add(grad[l.free_b + o], dy);
                for j in 0..h {
                    grad[l.free_w + o * h + j] = n.add(grad[l.free_w + o * h + j], n.mul(dy, t0[j]));
                    dt0[j] = n.add(dt0[j], n.mul(dy, v[l.free_w + o * h + j]));
                }
            }
            for j in 0..h {
                let dz = n.mul(dt0[j], n.sub(1.0, n.mul(t0[j], t0[j])));
                grad[l.bias + j] = n.add(grad[l.bias + j], dz);
                for k in 0..d {
                    grad[l.own + j * d + k] = n.add(grad[l.own + j * d + k], n.mul(dz, m[k]));
                    grad[l.mean + j * d + k] = n.add(grad[l.mean + j * d + k], n.mul(dz, m[k]));
                    dm[k] = n.add(dm[k], n.mul(dz, n.add(v[l.own + j * d + k], v[l.mean + j * d + k])));
                }
                for f in 0..fi {
                    grad[l.extra + j * fi + f] = n.add(grad[l.extra + j * fi + f], n.mul(dz, e[f]));
                }
            }
        }
        for part in 0..parts {
            for j in 0..h {
                let th = t[part * h + j];
                grad[l.out + j] = n.add(grad[l.out + j], n.mul(dg[part], th));
                let dz = n.mul(n.mul(dg[part], v[l.out + j]), n.sub(1.0, n.mul(th, th)));
                grad[l.bias + j] = n.add(grad[l.bias + j], dz);
                for f in 0..fi {
                    grad[l.extra + j * fi + f] = n.add(grad[l.extra + j * fi + f], n.mul(dz, e[f]));
                }
                for k in 0..d {
                    grad[l.own + j * d + k] = n.add(grad[l.own + j * d + k], n.mul(dz, s[part * d + k]));
                    grad[l.mean + j * d + k] = n.add(grad[l.mean + j * d + k], n.mul(dz, m[k]));
                    ds[part * d + k] = n.add(ds[part * d + k], n.mul(dz, v[l.own + j * d + k]));
                    dm[k] = n.add(dm[k], n.mul(dz, v[l.mean + j * d + k]));
                }
            }
        }
        for k in 0..d {
            let share = n.div(dm[k], n.round(parts as f64));
            for part in 0..parts {
                let total = n.add(ds[part * d + k], share);
                for c in 0..ci {
                    grad[l.proj + k * ci + c] = n.add(grad[l.proj + k * ci + c], n.mul(total, mean_u[part * ci + c]));
                }
            }
        }
    }
    loss
}

/// The standard deviation of every input without a place over the training inputs `x` (the values of the places
/// first, `placed` of them), in the format `n`.
pub fn free_deviations(n: Format, x: &[Vec<f64>], placed: usize) -> Vec<f64> {
    let count = n.round(x.len().max(1) as f64);
    let many = x.first().map_or(0, |x| x.len() - placed);
    (placed..placed + many)
        .map(|k| {
            let mean = n.div(n.sum(x.iter().map(|x| n.round(x[k]))), count);
            let off = |x: &Vec<f64>| n.sub(n.round(x[k]), mean);
            n.sqrt(n.div(n.sum(x.iter().map(|x| n.mul(off(x), off(x)))), count))
        })
        .collect()
}

/// The mean and the standard deviation of every output value over the training data: of every value of a place
/// (over all places that have it; they share their weights) and of every output without a place.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputScale {
    pub place: Vec<(f64, f64)>,
    pub free: Vec<(f64, f64)>,
}

impl OutputScale {
    /// Of `want` (the outputs of `places` places of `values_out` values each, then those without a place), summed
    /// in order in the format `n`.
    pub fn of(n: Format, want: &[Vec<f64>], places: usize, values_out: usize) -> OutputScale {
        let stat = |values: &dyn Fn() -> std::boxed::Box<dyn Iterator<Item = f64>>| {
            let count = n.round(values().count().max(1) as f64);
            let mean = n.div(n.sum(values()), count);
            let var = n.div(n.sum(values().map(|v| n.mul(n.sub(v, mean), n.sub(v, mean)))), count);
            (mean, n.sqrt(var))
        };
        let placed = places * values_out;
        let free = want.first().map_or(0, |y| y.len() - placed);
        let column = |first: usize, step: usize, many: usize| {
            let v: Vec<f64> = want.iter().flat_map(|y| (0..many).map(move |i| y[first + i * step])).filter(|v| !v.is_nan()).map(|v| n.round(v)).collect();
            stat(&move || std::boxed::Box::new(v.clone().into_iter()))
        };
        OutputScale { place: (0..values_out).map(|o| column(o, values_out, places)).collect(), free: (0..free).map(|f| column(placed + f, 1, 1)).collect() }
    }
}

/// What [`fit`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    /// The number of training steps done.
    pub steps: u64,
    /// The measure on the data set aside after the last step, and whether it reached the threshold.
    pub value: f64,
    pub reached: bool,
    /// The mean squared difference of the last batch.
    pub last_loss: f64,
}

/// Trains `model` (its weights must be network weights, [`initial`]) on `train` against `want` (the original
/// model's outputs for `train`), `batch` samples per step, at most `max_steps` steps. `measure(model)` gives the
/// measure on the data set aside; training stops when it is at least `threshold`. `scale`: see the module's
/// description. `weight`: per output, what its error is multiplied by in the objective, for outputs of different units.
#[allow(clippy::too_many_arguments)]
pub fn fit(model: &mut Model, train: &[Vec<f64>], want: &[Vec<f64>], batch: usize, max_steps: u64, threshold: f64, scale: Option<&OutputScale>, weight: Option<&[f64]>, measure: &mut dyn FnMut(&Model) -> SplitResult<f64>) -> SplitResult<Fit> {
    let n = model.format;
    let Local::Shared(Weights::Net(weights)) = &model.local else {
        return Err(crate::error::SplitError::bad_input("model", "training needs shared network weights"));
    };
    let scale_rel = weights.rel_scale;
    let mut p = Params::of(model, weights);
    let l = p.layout();
    let len = l.len;
    let mut rate = vec![n.round(RATE); len];
    if let Some(s) = scale {
        let h = p.hidden;
        let place = s.place.iter().enumerate().map(|(o, &v)| (l.w3 + o * h, l.b3 + o, v));
        let free = s.free.iter().enumerate().filter(|_| p.has_global).map(|(o, &v)| (l.free_w + o * h, l.free_b + o, v));
        for (w, b, (mean, deviation)) in place.chain(free) {
            for k in w..w + h {
                p.v[k] = n.mul(p.v[k], deviation);
                rate[k] = n.mul(rate[k], deviation);
            }
            p.v[b] = mean;
            rate[b] = n.mul(rate[b], deviation);
        }
        if p.has_global && p.fi > 0 {
            for (f, d) in free_deviations(n, train, model.len() * p.ci).into_iter().enumerate() {
                let by = if d > 0.0 { n.div(1.0, d) } else { 0.0 };
                for j in 0..h {
                    let k = l.extra + j * p.fi + f;
                    p.v[k] = n.mul(p.v[k], by);
                    rate[k] = n.mul(rate[k], by);
                }
            }
        }
        p.write(model, scale_rel);
    }
    // the relative positions phi reads, once
    let rel: Vec<Vec<[f64; 3]>> = (0..model.len())
        .map(|i| {
            model.neighbors[i]
                .iter()
                .map(|&j| {
                    let r = model.places.relative(i, j);
                    [n.div(n.round(r[0]), scale_rel), n.div(n.round(r[1]), scale_rel), n.div(n.round(r[2]), scale_rel)]
                })
                .collect()
        })
        .collect();
    let mut m1 = vec![0.0f64; len];
    let mut m2 = vec![0.0f64; len];
    let (mut pow1, mut pow2) = (1.0f64, 1.0f64);
    let batch = batch.min(train.len()).max(1);
    let per_value = n.round(1.0 / (batch * want.first().map_or(1, |y| y.iter().filter(|v| !v.is_nan()).count()).max(1)) as f64);
    let mut at = 0usize;
    let mut fit = Fit { steps: 0, value: f64::NAN, reached: false, last_loss: f64::NAN };
    for step in 1..=max_steps {
        let mut grad = vec![0.0f64; len];
        let mut loss = 0.0f64;
        for _ in 0..batch {
            loss = n.add(loss, sample_gradient(model, &p, &rel, &train[at], &want[at], weight, per_value, &mut grad));
            at = (at + 1) % train.len();
        }
        pow1 *= BETA1;
        pow2 *= BETA2;
        let (c1, c2) = (n.round(1.0 - pow1), n.round(1.0 - pow2));
        for k in 0..len {
            m1[k] = n.add(n.mul(n.round(BETA1), m1[k]), n.mul(n.round(1.0 - BETA1), grad[k]));
            m2[k] = n.add(n.mul(n.round(BETA2), m2[k]), n.mul(n.round(1.0 - BETA2), n.mul(grad[k], grad[k])));
            let update = n.div(n.div(m1[k], c1), n.add(n.sqrt(n.div(m2[k], c2)), n.round(FLOOR)));
            p.v[k] = n.sub(p.v[k], n.mul(rate[k], update));
        }
        fit.steps = step;
        fit.last_loss = n.mul(loss, per_value);
        if step % CHECK_EVERY == 0 || step == max_steps {
            p.write(model, scale_rel);
            fit.value = measure(model)?;
            if fit.value >= threshold {
                fit.reached = true;
                return Ok(fit);
            }
        }
    }
    p.write(model, scale_rel);
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sn::model::Summary;

    fn small() -> Model {
        let places = Places::grid([3, 2, 1], 1.0).unwrap();
        let graph = places.graph(&crate::sn::Neighbors::Coupling).unwrap();
        let format = Format::F64;
        let mut rng = Rng(3);
        let hidden = 3;
        let mut g = GlobalModel {
            dim: 2,
            hidden,
            own: vec![0.0; hidden * 2],
            mean: vec![0.0; hidden * 2],
            bias: vec![0.0; hidden],
            out: vec![0.0; hidden],
            free_in: 2,
            free_out: 2,
            extra: vec![0.0; hidden * 2],
            free_w: vec![0.0; 2 * hidden],
            free_b: vec![0.0; 2],
        };
        for w in g.own.iter_mut().chain(g.mean.iter_mut()).chain(g.bias.iter_mut()).chain(g.out.iter_mut()).chain(g.extra.iter_mut()).chain(g.free_w.iter_mut()).chain(g.free_b.iter_mut()) {
            *w = rng.symmetric();
        }
        Model {
            classical: Default::default(),
            format,
            part_of_place: vec![0, 0, 1, 0, 1, 1],
            parts: 2,
            values_in: 2,
            values_out: 3,
            neighbors: graph.adj.clone(),
            outside: (0..18).map(|k| if k % 5 == 1 { 0.5 } else { 0.0 }).collect(),
            local: Local::Shared(Weights::Net(initial(format, hidden, 5, rel_scale(&places, &graph), 2, 3))),
            rounds: 1,
            summary: Summary { dim: 2, projection: vec![0.7, -0.2, 0.1, 0.4] },
            global: Some(g),
            places,
        }
    }

    /// The loss of one sample as the model itself computes it.
    fn loss_of(model: &Model, x: &[f64], want: &[f64]) -> f64 {
        let run = model.run(x).unwrap();
        run.outputs.iter().chain(&run.free_outputs).zip(want).map(|(y, w)| (y - w) * (y - w)).sum()
    }

    #[test]
    fn the_gradient_agrees_with_differences_of_the_model_s_own_outputs() {
        let mut model = small();
        // two values in and three out per place, and two inputs and two outputs without a place
        let x: Vec<f64> = (0..14).map(|k| ((k * 5 % 7) as f64 - 3.0) * 0.3).collect();
        let want: Vec<f64> = (0..20).map(|k| ((k * 3 % 5) as f64 - 2.0) * 0.2).collect();
        let Local::Shared(Weights::Net(w)) = model.local.clone() else { unreachable!() };
        let p = Params::of(&model, &w);
        let len = p.layout().len;
        let rel: Vec<Vec<[f64; 3]>> = (0..model.len()).map(|i| model.neighbors[i].iter().map(|&j| model.places.relative(i, j).map(|c| c / w.rel_scale)).collect()).collect();
        let mut grad = vec![0.0; len];
        let loss = sample_gradient(&model, &p, &rel, &x, &want, None, 1.0, &mut grad);
        assert!((loss - loss_of(&model, &x, &want)).abs() < 1e-12);
        // every trained number, by a central difference through `Model::run`
        let eps = 1e-6;
        for k in 0..len {
            let mut hi = Params { v: p.v.clone(), ..p };
            hi.v[k] += eps;
            hi.write(&mut model, w.rel_scale);
            let up = loss_of(&model, &x, &want);
            hi.v[k] -= 2.0 * eps;
            hi.write(&mut model, w.rel_scale);
            let down = loss_of(&model, &x, &want);
            let numeric = (up - down) / (2.0 * eps);
            assert!((numeric - grad[k]).abs() <= 1e-6 * (1.0 + grad[k].abs()), "parameter {k}: {numeric} against {}", grad[k]);
        }
    }
}
