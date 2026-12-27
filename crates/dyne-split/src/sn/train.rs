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
use crate::sn::model::{layer, network, GlobalModel, Local, Model, NetWeights, Weights, PHI_INPUTS, PSI_EXTRA_INPUTS};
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

/// The initial weights of the small models: uniform in `±sqrt(6 / (inputs + outputs))` per layer, from the seed.
pub fn initial(format: Format, hidden: usize, seed: u64, rel_scale: f64) -> NetWeights {
    let mut rng = Rng(seed ^ 0x736D_616C_6C);
    let mut fill = |n_in: usize, n_out: usize, act: u32| {
        let mut l = layer(n_in, n_out, act);
        let limit = libm::sqrt(6.0 / (n_in + n_out) as f64);
        for w in l.w.iter_mut() {
            *w = format.round(rng.symmetric() * limit);
        }
        l
    };
    let phi = network(format, vec![fill(PHI_INPUTS, hidden, ACT_TANH)]);
    let psi = network(format, vec![fill(hidden + PSI_EXTRA_INPUTS, hidden, ACT_TANH), fill(hidden, 1, ACT_NONE)]);
    NetWeights { phi, psi, rel_scale: format.round(rel_scale) }
}

/// Every trained number in one fixed order: `phi` (weights, biases), `psi` layer by layer, the summary's
/// projection, the global model (own, mean, bias, out).
struct Params {
    v: Vec<f64>,
    hidden: usize,
    dim: usize,
    has_global: bool,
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
    len: usize,
}

impl Params {
    fn layout(&self) -> Layout {
        let (h, d) = (self.hidden, self.dim);
        let q = h + PSI_EXTRA_INPUTS;
        let w1 = 0;
        let b1 = w1 + h * PHI_INPUTS;
        let w2 = b1 + h;
        let b2 = w2 + h * q;
        let w3 = b2 + h;
        let b3 = w3 + h;
        let proj = b3 + 1;
        let own = proj + d;
        let mean = own + h * d;
        let bias = mean + h * d;
        let out = bias + h;
        let len = if self.has_global { out + h } else { proj };
        Layout { w1, b1, w2, b2, w3, b3, proj, own, mean, bias, out, len }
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
        }
        Params { v, hidden, dim, has_global: model.global.is_some() }
    }

    fn write(&self, model: &mut Model, rel_scale: f64) {
        let l = self.layout();
        let (h, d) = (self.hidden, self.dim);
        let format = model.format;
        let mut phi = layer(PHI_INPUTS, h, ACT_TANH);
        phi.w.copy_from_slice(&self.v[l.w1..l.b1]);
        phi.bias.copy_from_slice(&self.v[l.b1..l.w2]);
        let mut hid = layer(h + PSI_EXTRA_INPUTS, h, ACT_TANH);
        hid.w.copy_from_slice(&self.v[l.w2..l.b2]);
        hid.bias.copy_from_slice(&self.v[l.b2..l.w3]);
        let mut last = layer(h, 1, ACT_NONE);
        last.w.copy_from_slice(&self.v[l.w3..l.b3]);
        last.bias.copy_from_slice(&self.v[l.b3..l.proj]);
        model.local = Local::Shared(Weights::Net(NetWeights { phi: network(format, vec![phi]), psi: network(format, vec![hid, last]), rel_scale }));
        if self.has_global {
            model.summary.projection = self.v[l.proj..l.own].to_vec();
            model.global = Some(GlobalModel {
                dim: d,
                hidden: h,
                own: self.v[l.own..l.mean].to_vec(),
                mean: self.v[l.mean..l.bias].to_vec(),
                bias: self.v[l.bias..l.out].to_vec(),
                out: self.v[l.out..l.len].to_vec(),
            });
        }
    }
}

/// The sum of the squared differences of one sample, with its gradient added to `grad` (scaled by `scale`).
#[allow(clippy::too_many_arguments)]
fn sample_gradient(model: &Model, p: &Params, rel: &[Vec<[f64; 3]>], x: &[f64], want: &[f64], scale: f64, grad: &mut [f64]) -> f64 {
    let n = model.format;
    let l = p.layout();
    let (h, d) = (p.hidden, p.dim);
    let q_len = h + PSI_EXTRA_INPUTS;
    let places = model.len();
    let parts = model.parts;
    let v = &p.v;
    let u: Vec<f64> = x.iter().map(|&a| n.round(a)).collect();
    // the summaries, their mean and the corrections
    let mut own_places: Vec<Vec<usize>> = vec![Vec::new(); parts];
    for i in 0..places {
        own_places[model.part_of_place[i]].push(i);
    }
    let mut mean_u = vec![0.0f64; parts];
    let mut s = vec![0.0f64; parts * d];
    let mut m = vec![0.0f64; d];
    let mut t = vec![0.0f64; parts * h];
    let mut g = vec![0.0f64; parts];
    if p.has_global {
        for part in 0..parts {
            let count = n.round(own_places[part].len().max(1) as f64);
            for k in 0..d {
                s[part * d + k] = n.div(n.sum(own_places[part].iter().map(|&i| n.mul(v[l.proj + k], u[i]))), count);
            }
            // the mean of the part's values, for the projection's gradient
            mean_u[part] = n.div(n.sum(own_places[part].iter().map(|&i| u[i])), count);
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
    for i in 0..places {
        let part = model.part_of_place[i];
        let nb = &model.neighbors[i];
        // phi for every neighbour, kept for the way back
        let mut msgs = vec![0.0f64; nb.len() * h];
        let mut zin = vec![0.0f64; nb.len() * PHI_INPUTS];
        let mut sum = vec![0.0f64; h];
        for (e, &j) in nb.iter().enumerate() {
            let r = rel[i][e];
            let z = [u[i], u[j], r[0], r[1], r[2]];
            zin[e * PHI_INPUTS..(e + 1) * PHI_INPUTS].copy_from_slice(&z);
            for o in 0..h {
                let mut acc = 0.0f64;
                for (c, zc) in z.iter().enumerate() {
                    acc = n.add(acc, n.mul(v[l.w1 + o * PHI_INPUTS + c], *zc));
                }
                a[o] = n.tanh(n.add(acc, v[l.b1 + o]));
            }
            msgs[e * h..(e + 1) * h].copy_from_slice(&a);
            for o in 0..h {
                sum[o] = n.add(sum[o], a[o]);
            }
        }
        q[0] = u[i];
        q[1..1 + h].copy_from_slice(&sum);
        q[1 + h] = if model.places.boundary[i] { 1.0 } else { 0.0 };
        q[2 + h] = model.outside[i];
        q[3 + h] = g[part];
        let mut y = 0.0f64;
        for o in 0..h {
            let mut acc = 0.0f64;
            for c in 0..q_len {
                acc = n.add(acc, n.mul(v[l.w2 + o * q_len + c], q[c]));
            }
            hid[o] = n.tanh(n.add(acc, v[l.b2 + o]));
            y = n.add(y, n.mul(v[l.w3 + o], hid[o]));
        }
        y = n.add(y, v[l.b3]);
        let diff = n.sub(y, n.round(want[i]));
        loss = n.add(loss, n.mul(diff, diff));
        // the way back
        let dy = n.mul(n.mul(2.0, diff), scale);
        grad[l.b3] = n.add(grad[l.b3], dy);
        dq.iter_mut().for_each(|c| *c = 0.0);
        for o in 0..h {
            grad[l.w3 + o] = n.add(grad[l.w3 + o], n.mul(dy, hid[o]));
            let dz = n.mul(n.mul(dy, v[l.w3 + o]), n.sub(1.0, n.mul(hid[o], hid[o])));
            grad[l.b2 + o] = n.add(grad[l.b2 + o], dz);
            for c in 0..q_len {
                grad[l.w2 + o * q_len + c] = n.add(grad[l.w2 + o * q_len + c], n.mul(dz, q[c]));
                dq[c] = n.add(dq[c], n.mul(dz, v[l.w2 + o * q_len + c]));
            }
        }
        dg[part] = n.add(dg[part], dq[3 + h]);
        for e in 0..nb.len() {
            for o in 0..h {
                let ao = msgs[e * h + o];
                let dz = n.mul(dq[1 + o], n.sub(1.0, n.mul(ao, ao)));
                grad[l.b1 + o] = n.add(grad[l.b1 + o], dz);
                for c in 0..PHI_INPUTS {
                    grad[l.w1 + o * PHI_INPUTS + c] = n.add(grad[l.w1 + o * PHI_INPUTS + c], n.mul(dz, zin[e * PHI_INPUTS + c]));
                }
            }
        }
    }
    if p.has_global {
        let mut ds = vec![0.0f64; parts * d];
        let mut dm = vec![0.0f64; d];
        for part in 0..parts {
            for j in 0..h {
                let th = t[part * h + j];
                grad[l.out + j] = n.add(grad[l.out + j], n.mul(dg[part], th));
                let dz = n.mul(n.mul(dg[part], v[l.out + j]), n.sub(1.0, n.mul(th, th)));
                grad[l.bias + j] = n.add(grad[l.bias + j], dz);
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
                grad[l.proj + k] = n.add(grad[l.proj + k], n.mul(total, mean_u[part]));
            }
        }
    }
    loss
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
/// measure on the data set aside; training stops when it is at least `threshold`.
#[allow(clippy::too_many_arguments)]
pub fn fit(model: &mut Model, train: &[Vec<f64>], want: &[Vec<f64>], batch: usize, max_steps: u64, threshold: f64, measure: &mut dyn FnMut(&Model) -> SplitResult<f64>) -> SplitResult<Fit> {
    let n = model.format;
    let Local::Shared(Weights::Net(weights)) = &model.local else {
        return Err(crate::error::SplitError::bad_input("model", "training needs shared network weights"));
    };
    let scale_rel = weights.rel_scale;
    let mut p = Params::of(model, weights);
    let len = p.layout().len;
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
    let scale = n.round(1.0 / (batch * model.len()) as f64);
    let mut at = 0usize;
    let mut fit = Fit { steps: 0, value: f64::NAN, reached: false, last_loss: f64::NAN };
    for step in 1..=max_steps {
        let mut grad = vec![0.0f64; len];
        let mut loss = 0.0f64;
        for _ in 0..batch {
            loss = n.add(loss, sample_gradient(model, &p, &rel, &train[at], &want[at], scale, &mut grad));
            at = (at + 1) % train.len();
        }
        pow1 *= BETA1;
        pow2 *= BETA2;
        let (c1, c2) = (n.round(1.0 - pow1), n.round(1.0 - pow2));
        for k in 0..len {
            m1[k] = n.add(n.mul(n.round(BETA1), m1[k]), n.mul(n.round(1.0 - BETA1), grad[k]));
            m2[k] = n.add(n.mul(n.round(BETA2), m2[k]), n.mul(n.round(1.0 - BETA2), n.mul(grad[k], grad[k])));
            let update = n.div(n.div(m1[k], c1), n.add(n.sqrt(n.div(m2[k], c2)), n.round(FLOOR)));
            p.v[k] = n.sub(p.v[k], n.mul(n.round(RATE), update));
        }
        fit.steps = step;
        fit.last_loss = n.mul(loss, scale);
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
        let mut g = GlobalModel { dim: 1, hidden, own: vec![0.0; hidden], mean: vec![0.0; hidden], bias: vec![0.0; hidden], out: vec![0.0; hidden] };
        for w in g.own.iter_mut().chain(g.mean.iter_mut()).chain(g.bias.iter_mut()).chain(g.out.iter_mut()) {
            *w = rng.symmetric();
        }
        Model {
            format,
            part_of_place: vec![0, 0, 1, 0, 1, 1],
            parts: 2,
            neighbors: graph.adj.clone(),
            outside: vec![0.0, 0.5, 0.0, 0.0, -0.25, 0.0],
            local: Local::Shared(Weights::Net(initial(format, hidden, 5, rel_scale(&places, &graph)))),
            rounds: 1,
            summary: Summary { projection: vec![0.7] },
            global: Some(g),
            places,
        }
    }

    /// The loss of one sample as the model itself computes it.
    fn loss_of(model: &Model, x: &[f64], want: &[f64]) -> f64 {
        model.run(x).unwrap().outputs.iter().zip(want).map(|(y, w)| (y - w) * (y - w)).sum()
    }

    #[test]
    fn the_gradient_agrees_with_differences_of_the_model_s_own_outputs() {
        let mut model = small();
        let x = [0.3, -0.8, 0.5, 1.1, -0.2, 0.9];
        let want = [0.1, 0.2, -0.3, 0.4, 0.0, -0.6];
        let Local::Shared(Weights::Net(w)) = model.local.clone() else { unreachable!() };
        let p = Params::of(&model, &w);
        let len = p.layout().len;
        let rel: Vec<Vec<[f64; 3]>> = (0..model.len()).map(|i| model.neighbors[i].iter().map(|&j| model.places.relative(i, j).map(|c| c / w.rel_scale)).collect()).collect();
        let mut grad = vec![0.0; len];
        let loss = sample_gradient(&model, &p, &rel, &x, &want, 1.0, &mut grad);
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
