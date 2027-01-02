//! One exact training step of a dense network, on one device and split over several (issue #561).
//!
//! [`sgd_step`] takes one step of stochastic gradient descent on a fixed batch: the loss is the mean of the squared
//! errors over all outputs of all samples, the learning rate is an argument. [`sgd_step_split`] takes the same step
//! with the network's units spread over devices, each device computing only with its own weights and with what
//! other devices send it. The gradient of every parameter and every updated weight are the same bits in both,
//! whatever the assignment, also when one layer is divided between devices.
//!
//! **Units.** As in [`crate::build::mlp`]: the inputs first, then the rows of layer 1, of layer 2 and so on; a row
//! is one output of a layer with its weights and its bias, and belongs to one device.
//!
//! **The step, operation by operation** (this order is the definition; the split keeps it):
//!
//! 1. Forward, sample by sample: for row `i` of a layer, `z = 0; z += w[i][j] * a[j]` for `j` increasing, then
//!    `z += bias[i]`, then `a[i] = activation(z)`: the order of `mlp-core`'s inference.
//! 2. The error of output `o` of a sample: `e = 2 * (a[o] - target[o]) / (samples * outputs)`.
//! 3. Backward, layer by layer from the last: `delta[i] = e[i] * activation'(z[i])`; for a unit `j` of the layer
//!    below, `e[j] = 0; e[j] += w[i][j] * delta[i]` for `i` increasing.
//! 4. Gradients, summed over the samples in order, starting from 0: `g_w[i][j] += delta[i] * a[j]`,
//!    `g_bias[i] += delta[i]`.
//! 5. Update: `w -= rate * g`.
//!
//! **What a split sends.** Forward, a device sends each of its units' values once to every other device that has a
//! row reading it (as in inference). Backward, the device of row `i` sends the product `w[i][j] * delta[i]` to the
//! device of unit `j` when that is another device; the receiver adds its own and the received products in
//! increasing `i`. The operands and the order of every sum are those of one device, hence the same bits. The sum
//! over `i` in step 3 is the only one whose terms can lie on several devices.
//! [`SplitStep::forward_bytes`] and [`SplitStep::backward_bytes`] count the two directions apart, one value of the
//! format (4 or 8 bytes) each, for the whole batch.
//!
//! **Memory, work and plans.** [`training_unit_memory`] says what a unit keeps in training (weights, gradients,
//! the optimizer's state, the values kept for the backward pass for a whole batch) and [`training_unit_compute`]
//! its work forward and backward; [`training_graph`] is the coupling graph for the task "train" with those
//! figures and with every coupling's reverse, so that a split counts both directions; [`sgd_step_on_plan`] takes the step on a plan's split and writes what
//! was sent into the plan.
//!
//! **The numbers.** Every operation of the step, forward, backward and the update, is done in the network's
//! arithmetic ([`crate::dense::Arithmetic`]): a network read from ONNX with 32-bit weights is trained in 32 bits
//! (its updated weights are 32-bit values), on every device and on one; a network loaded from an `mlp-core` model
//! in 64 bits. Inputs, targets and the learning rate are rounded to the format first.
//!
//! **Guarantees.** [`TrainGuarantee::BitExact`] is the default and what is described above.
//! [`TrainGuarantee::Deterministic`] ([`sgd_step_split_with`]) adds the backward terms device by device, which
//! sends less and gives the same bits every time for the same assignment, but not one device's bits;
//! [`difference`] measures the distance.
//!
//! **Limits.** The derivative of `Relu` and `LeakyRelu` at exactly 0 is that of the negative
//! side (0 and 0.01), the usual convention. A network whose output is clipped cannot be trained here: the
//! step stops with `E_UNSUPPORTED_OP` naming `Clip`. The split step runs its devices one after another in one process; it shows what each
//! device computes and sends, not how long that takes.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::BTreeMap;
use std::format;
use std::string::ToString;
use std::vec;
use std::vec::Vec;


pub use crate::dense::{Arithmetic, DenseLayer, Network};
use crate::error::{SplitError, SplitResult};
use crate::num::Format;

/// The result of one training step.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The gradient of the loss by every weight and bias, in the shape of the network.
    pub gradients: Network,
    /// The network after `w -= rate * gradient`.
    pub updated: Network,
    /// The loss before the step: the mean of the squared errors (summed sample by sample, output by output).
    pub loss: f64,
}

fn check_batch(net: &Network, inputs: &[Vec<f64>], targets: &[Vec<f64>], rate: f64) -> SplitResult<()> {
    net.check()?;
    if net.clip.is_some() {
        // the operator that cannot be trained, in the form of every unsupported operator
        return Err(SplitError::unsupported_op([crate::error::UnsupportedOp {
            op: "Clip".to_string(),
            count: 1,
            first_node: "the network's output".to_string(),
            first_node_index: net.layers.len() as u64,
        }]));
    }
    let (n_in, n_out) = (net.layers[0].n_in, net.layers[net.layers.len() - 1].n_out);
    if inputs.is_empty() || inputs.len() != targets.len() {
        return Err(SplitError::bad_input("batch", format!("{} inputs and {} targets: a batch needs at least one sample and as many targets as inputs", inputs.len(), targets.len())));
    }
    for (s, (x, t)) in inputs.iter().zip(targets).enumerate() {
        if x.len() != n_in || t.len() != n_out {
            return Err(SplitError::bad_input(format!("batch[{s}]"), format!("{} input values and {} target values for a network of {n_in} inputs and {n_out} outputs", x.len(), t.len())));
        }
    }
    if !rate.is_finite() {
        return Err(SplitError::bad_input("rate", "the learning rate must be a finite number"));
    }
    Ok(())
}

pub(crate) fn update(net: &Network, gradients: &Network, rate: f64) -> Network {
    let n = net.arithmetic.format;
    let rate = n.round(rate);
    let mut out = net.clone();
    for (ly, g) in out.layers.iter_mut().zip(&gradients.layers) {
        for (w, gw) in ly.w.iter_mut().zip(&g.w) {
            *w = n.sub(*w, n.mul(rate, *gw));
        }
        for (b, gb) in ly.bias.iter_mut().zip(&g.bias) {
            *b = n.sub(*b, n.mul(rate, *gb));
        }
    }
    out
}

/// One step of stochastic gradient descent on one device: `inputs[s]` and `targets[s]` are sample `s` of the batch.
/// The order of the operations is in the module documentation.
pub fn sgd_step(net: &Network, inputs: &[Vec<f64>], targets: &[Vec<f64>], rate: f64) -> SplitResult<Step> {
    check_batch(net, inputs, targets, rate)?;
    let nl = net.layers.len();
    let n_out = net.layers[nl - 1].n_out;
    let (n, arith) = (net.arithmetic.format, net.arithmetic);
    let scale = n.round((inputs.len() * n_out) as f64);
    let mut gradients = net.zeros_like();
    let mut loss = 0.0;
    for (x, t) in inputs.iter().zip(targets) {
        // forward: a[0] the inputs, a[l + 1] and z[l] the values and sums of layer l
        let mut a: Vec<Vec<f64>> = vec![x.iter().map(|&v| n.round(v)).collect()];
        let mut z: Vec<Vec<f64>> = Vec::with_capacity(nl);
        for ly in &net.layers {
            let below = &a[a.len() - 1];
            let mut zs = Vec::with_capacity(ly.n_out);
            let mut vs = Vec::with_capacity(ly.n_out);
            for i in 0..ly.n_out {
                let mut acc = 0.0f64;
                for j in 0..ly.n_in {
                    acc = n.add(acc, n.mul(ly.w[i * ly.n_in + j], below[j]));
                }
                acc = n.add(acc, ly.bias[i]);
                zs.push(acc);
                vs.push(arith.activate(ly.act, acc));
            }
            z.push(zs);
            a.push(vs);
        }
        let mut e: Vec<f64> = Vec::with_capacity(n_out);
        for o in 0..n_out {
            let d = n.sub(a[nl][o], n.round(t[o]));
            loss = n.add(loss, n.mul(d, d));
            e.push(n.div(n.mul(2.0, d), scale));
        }
        // backward
        for l in (0..nl).rev() {
            let ly = &net.layers[l];
            let delta: Vec<f64> = (0..ly.n_out).map(|i| n.mul(e[i], arith.derivative(ly.act, z[l][i], a[l + 1][i]))).collect();
            let g = &mut gradients.layers[l];
            for i in 0..ly.n_out {
                for j in 0..ly.n_in {
                    g.w[i * ly.n_in + j] = n.add(g.w[i * ly.n_in + j], n.mul(delta[i], a[l][j]));
                }
                g.bias[i] = n.add(g.bias[i], delta[i]);
            }
            if l > 0 {
                let mut below = vec![0.0f64; ly.n_in];
                for (j, ej) in below.iter_mut().enumerate() {
                    for i in 0..ly.n_out {
                        *ej = n.add(*ej, n.mul(ly.w[i * ly.n_in + j], delta[i]));
                    }
                }
                e = below;
            }
        }
    }
    let updated = update(net, &gradients, rate);
    Ok(Step { gradients, updated, loss: n.div(loss, scale) })
}

/// What a split training step promises about its result (the plan's `guarantees.training`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainGuarantee {
    /// Every gradient and every updated parameter has the bits of the step on one device.
    BitExact,
    /// The same plan and the same inputs give the same bits every time; they need not be one device's bits.
    Deterministic,
}

impl TrainGuarantee {
    /// The name in a plan: `bit_exact` or `deterministic`.
    pub const fn name(self) -> &'static str {
        match self {
            TrainGuarantee::BitExact => "bit_exact",
            TrainGuarantee::Deterministic => "deterministic",
        }
    }

    /// How far one step may be from the step that one device takes from the same parameters and optimizer state, as the
    /// relative difference of [`difference`]: `1/1000000` for `deterministic` (the plan's
    /// `guarantees.training_step_tolerance`). Over several steps the rounding differences grow, and no bound is stated.
    pub const fn step_tolerance(self) -> Option<&'static str> {
        match self {
            TrainGuarantee::BitExact => None,
            TrainGuarantee::Deterministic => Some("1/1000000"),
        }
    }

    /// Reads [`TrainGuarantee::name`] back.
    pub fn from_name(s: &str) -> Option<TrainGuarantee> {
        match s {
            "bit_exact" => Some(TrainGuarantee::BitExact),
            "deterministic" => Some(TrainGuarantee::Deterministic),
            _ => None,
        }
    }
}

/// The method that turns gradients into new weights, as far as a plan needs to know it: how much state it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Optimizer {
    /// Stochastic gradient descent: no state.
    Sgd,
    /// Momentum: one value per weight.
    Momentum,
    /// Adam: two values per weight.
    Adam,
}

impl Optimizer {
    /// Values of state per weight: 0, 1 or 2.
    pub const fn state_per_weight(self) -> u64 {
        match self {
            Optimizer::Sgd => 0,
            Optimizer::Momentum => 1,
            Optimizer::Adam => 2,
        }
    }
}

/// How far a training step's result is from a reference step's (the single-device one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Difference {
    /// `|loss − reference loss| / |reference loss|` (0 if both are 0).
    pub loss_relative: f64,
    /// The relative L2 difference of all updated parameters: `‖p − reference‖ / ‖reference‖`.
    pub parameters_relative_l2: f64,
}

impl Difference {
    /// The larger of the two, number by number; one that is not a number stays (`f64::max` would drop it).
    pub fn or(&self, other: &Difference) -> Difference {
        let larger = |a: f64, b: f64| if a.is_nan() || a > b { a } else { b };
        Difference { loss_relative: larger(self.loss_relative, other.loss_relative), parameters_relative_l2: larger(self.parameters_relative_l2, other.parameters_relative_l2) }
    }
}

/// [`TrainGuarantee::step_tolerance`] as a number.
const STEP_TOLERANCE: f64 = 1e-6;

impl Difference {
    /// `E_PLAN_INVALID` if this difference of step `step`, taken from the same state as on one device, is beyond what
    /// `deterministic` allows. Numbers that are not finite are not compared: such a run says that it is no result.
    pub(crate) fn within_step_tolerance(&self, step: u64) -> Result<(), crate::error::SplitError> {
        let worst = self.or(&Difference { loss_relative: self.parameters_relative_l2, parameters_relative_l2: self.loss_relative }).loss_relative;
        if worst <= STEP_TOLERANCE || !worst.is_finite() {
            return Ok(());
        }
        Err(crate::error::SplitError::plan_invalid("REQ-TASK-3", "guarantees.training_step_tolerance", format!("step {step} differs from the step that one device takes from the same parameters by {worst:e}, more than the {STEP_TOLERANCE:e} that the guarantee `deterministic` allows")))
    }
}

/// Measures `step` against `reference`: the relative difference of the loss and the relative L2 difference of the
/// updated parameters. Both are 0 for a bit-exact step. The sums of squares run over the parameters in order.
pub fn difference(reference: &Step, step: &Step) -> Difference {
    let pairs = reference.updated.layers.iter().zip(&step.updated.layers).flat_map(|(a, b)| b.w.iter().chain(&b.bias).copied().zip(a.w.iter().chain(&a.bias).copied()));
    let (num, den) = crate::norm::difference_squares(pairs);
    let rel = |d: f64, r: f64| if d == 0.0 { 0.0 } else { d / r };
    Difference {
        loss_relative: rel((step.loss - reference.loss).abs(), reference.loss.abs()),
        parameters_relative_l2: rel(libm::sqrt(num), libm::sqrt(den)),
    }
}

/// The result of one training step of a split network.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitStep {
    pub step: Step,
    /// The number of devices: one more than the largest device number of the assignment.
    pub devices: usize,
    /// `forward_bytes[a * devices + b]`: bytes of unit values device `a` sent to device `b` during the step (8 per
    /// value; a value goes once per sample to each device that reads it).
    pub forward_bytes: Vec<u64>,
    /// `backward_bytes[a * devices + b]`: bytes of gradient terms device `a` sent to device `b` (8 per product
    /// `w[i][j] * delta[i]`; one per sample for every weight whose row and whose input unit are on different
    /// devices). No term is sent towards the network's inputs: they have no error to compute.
    pub backward_bytes: Vec<u64>,
}

impl SplitStep {
    /// The interfaces of the step: for every pair of devices `a < b` that exchanged anything, the bytes of forward
    /// values and of backward gradient terms, both directions added. Every such interface carries both, so its
    /// direction is "both".
    pub fn interfaces(&self) -> Vec<TrainInterface> {
        let nd = self.devices;
        let mut out = Vec::new();
        for a in 0..nd {
            for b in a + 1..nd {
                let forward = self.forward_bytes[a * nd + b] + self.forward_bytes[b * nd + a];
                let backward = self.backward_bytes[a * nd + b] + self.backward_bytes[b * nd + a];
                if forward + backward > 0 {
                    out.push(TrainInterface { a, b, forward_bytes: forward, backward_bytes: backward });
                }
            }
        }
        out
    }
}

/// What two devices exchange in one training step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainInterface {
    pub a: usize,
    pub b: usize,
    /// Bytes of unit values, both ways.
    pub forward_bytes: u64,
    /// Bytes of gradient terms, both ways.
    pub backward_bytes: u64,
}

/// What one device holds during a split step: its rows' weights, and for the current sample the values it
/// computed or received.
struct Device {
    /// values of units, own or received, by unit number
    value: BTreeMap<usize, f64>,
    /// sums before the activation, of own rows
    z: BTreeMap<usize, f64>,
    /// delta of own rows
    delta: BTreeMap<usize, f64>,
    /// received gradient terms: (row unit i, input unit j) -> w[i][j] * delta[i]
    term: BTreeMap<(usize, usize), f64>,
}

/// The same step as [`sgd_step`] with the units spread over devices: `device_of_unit[u]` is the device of unit `u`
/// (inputs first, then the rows layer by layer, as [`crate::build::mlp`] numbers them). Gradients and updated
/// weights have the bits of [`sgd_step`] for every assignment; the result also counts what the devices sent each
/// other. See the module documentation.
pub fn sgd_step_split(net: &Network, device_of_unit: &[usize], inputs: &[Vec<f64>], targets: &[Vec<f64>], rate: f64) -> SplitResult<SplitStep> {
    sgd_step_split_with(net, device_of_unit, inputs, targets, rate, TrainGuarantee::BitExact)
}

/// [`sgd_step_split`] with the guarantee chosen ([`TrainGuarantee`]).
///
/// With [`TrainGuarantee::Deterministic`] the backward sum of a unit is taken device by device: each device adds
/// the terms of its own rows (in increasing row order) and sends that one partial sum; the unit's device adds the
/// partial sums in increasing device order. That sends one value per device and unit instead of one per weight,
/// and gives the same bits every time for the same assignment and inputs, but not the bits of one device: the
/// order of the additions depends on the assignment. [`difference`] measures how far the result is.
pub fn sgd_step_split_with(
    net: &Network,
    device_of_unit: &[usize],
    inputs: &[Vec<f64>],
    targets: &[Vec<f64>],
    rate: f64,
    guarantee: TrainGuarantee,
) -> SplitResult<SplitStep> {
    check_batch(net, inputs, targets, rate)?;
    let widths = net.widths();
    let off = crate::build::mlp_offsets(&widths);
    if device_of_unit.len() != net.units() {
        return Err(SplitError::bad_input("device_of_unit", format!("{} entries for a network of {} units", device_of_unit.len(), net.units())));
    }
    let nd = device_of_unit.iter().max().map_or(1, |&d| d + 1);
    let nl = net.layers.len();
    let n_out = net.layers[nl - 1].n_out;
    let (n, arith) = (net.arithmetic.format, net.arithmetic);
    let scale = n.round((inputs.len() * n_out) as f64);
    // every device accumulates the gradients of its own rows; they are gathered at the end
    let mut gradients = net.zeros_like();
    let mut loss = 0.0;
    let mut forward_bytes = vec![0u64; nd * nd];
    let mut backward_bytes = vec![0u64; nd * nd];
    let dev = |u: usize| device_of_unit[u];
    for (x, t) in inputs.iter().zip(targets) {
        let mut devices: Vec<Device> =
            (0..nd).map(|_| Device { value: BTreeMap::new(), z: BTreeMap::new(), delta: BTreeMap::new(), term: BTreeMap::new() }).collect();
        // the inputs are held by their devices
        for (j, &v) in x.iter().enumerate() {
            devices[dev(j)].value.insert(j, n.round(v));
        }
        // forward, layer by layer
        for (l, ly) in net.layers.iter().enumerate() {
            // messages: the owner of each unit of the layer below sends its value once to every other device with a
            // row of this layer (every row reads every unit below)
            let readers: Vec<usize> = {
                let mut r: Vec<usize> = (0..ly.n_out).map(|i| dev(off[l + 1] + i)).collect();
                r.sort_unstable();
                r.dedup();
                r
            };
            for j in 0..ly.n_in {
                let u = off[l] + j;
                let owner = dev(u);
                let v = devices[owner].value[&u];
                for &r in &readers {
                    if r != owner {
                        devices[r].value.insert(u, v);
                        forward_bytes[owner * nd + r] += n.bytes();
                    }
                }
            }
            // every device computes its own rows from its own weights and the values it holds
            for d in 0..nd {
                for i in 0..ly.n_out {
                    let u = off[l + 1] + i;
                    if dev(u) != d {
                        continue;
                    }
                    let mut acc = 0.0f64;
                    for j in 0..ly.n_in {
                        acc = n.add(acc, n.mul(ly.w[i * ly.n_in + j], devices[d].value[&(off[l] + j)]));
                    }
                    acc = n.add(acc, ly.bias[i]);
                    devices[d].z.insert(u, acc);
                    devices[d].value.insert(u, arith.activate(ly.act, acc));
                }
            }
        }
        // the error of each output, on the output's device
        let mut e: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nd];
        for o in 0..n_out {
            let u = off[nl] + o;
            let d = n.sub(devices[dev(u)].value[&u], n.round(t[o]));
            loss = n.add(loss, n.mul(d, d));
            e[dev(u)].insert(u, n.div(n.mul(2.0, d), scale));
        }
        // backward, layer by layer
        for l in (0..nl).rev() {
            let ly = &net.layers[l];
            for d in 0..nd {
                for i in 0..ly.n_out {
                    let u = off[l + 1] + i;
                    if dev(u) != d {
                        continue;
                    }
                    let delta = n.mul(e[d][&u], arith.derivative(ly.act, devices[d].z[&u], devices[d].value[&u]));
                    devices[d].delta.insert(u, delta);
                    // the row's own gradients, with the values of the layer below that the device holds
                    let g = &mut gradients.layers[l];
                    for j in 0..ly.n_in {
                        g.w[i * ly.n_in + j] = n.add(g.w[i * ly.n_in + j], n.mul(delta, devices[d].value[&(off[l] + j)]));
                    }
                    g.bias[i] = n.add(g.bias[i], delta);
                }
            }
            if l == 0 {
                break;
            }
            let mut below: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nd];
            if guarantee == TrainGuarantee::Deterministic {
                // every device sends, for each unit of the layer below held elsewhere, the sum of its own rows'
                // terms; the unit's device adds the partial sums in increasing device order
                for j in 0..ly.n_in {
                    let uj = off[l] + j;
                    let dj = dev(uj);
                    let mut ej = 0.0f64;
                    for d in 0..nd {
                        let (mut partial, mut any) = (0.0f64, false);
                        for i in 0..ly.n_out {
                            let ui = off[l + 1] + i;
                            if dev(ui) == d {
                                partial = n.add(partial, n.mul(ly.w[i * ly.n_in + j], devices[d].delta[&ui]));
                                any = true;
                            }
                        }
                        if any {
                            if d != dj {
                                backward_bytes[d * nd + dj] += n.bytes();
                            }
                            ej = n.add(ej, partial);
                        }
                    }
                    below[dj].insert(uj, ej);
                }
                e = below;
                continue;
            }
            // messages: the device of row i sends w[i][j] * delta[i] to the device of unit j, if another
            for i in 0..ly.n_out {
                let ui = off[l + 1] + i;
                let di = dev(ui);
                let delta = devices[di].delta[&ui];
                for j in 0..ly.n_in {
                    let uj = off[l] + j;
                    let dj = dev(uj);
                    if dj != di {
                        devices[dj].term.insert((ui, uj), n.mul(ly.w[i * ly.n_in + j], delta));
                        backward_bytes[di * nd + dj] += n.bytes();
                    }
                }
            }
            // every device adds, for its own units of the layer below, its own and the received terms in increasing i
            for j in 0..ly.n_in {
                let uj = off[l] + j;
                let dj = dev(uj);
                let mut ej = 0.0f64;
                for i in 0..ly.n_out {
                    let ui = off[l + 1] + i;
                    ej = n.add(ej, if dev(ui) == dj { n.mul(ly.w[i * ly.n_in + j], devices[dj].delta[&ui]) } else { devices[dj].term[&(ui, uj)] });
                }
                below[dj].insert(uj, ej);
            }
            e = below;
        }
    }
    let updated = update(net, &gradients, rate);
    Ok(SplitStep { step: Step { gradients, updated, loss: n.div(loss, scale) }, devices: nd, forward_bytes, backward_bytes })
}

/// What every unit keeps during training, in bytes, in unit order (inputs first, then the rows layer by layer):
/// the weights, the gradients, the optimizer's state and the values kept for the backward pass.
///
/// With `b` the bytes of one value of the network's format (8, or 4 for a network computed in 32 bits):
/// - An input unit: `b * batch`, its value for every sample of the batch.
/// - A row with `n_in` inputs:
///   - its weights and bias, `b * (n_in + 1)`;
///   - their gradients, `b * (n_in + 1)`;
///   - the optimizer's state, `b * (n_in + 1)` times [`Optimizer::state_per_weight`] (0 for stochastic gradient
///     descent, 1 for momentum, 2 for Adam);
///   - the values kept for the backward pass, its sum and its value for every sample: `2 * b * batch`;
///   - while one sample's backward pass runs, the running sum of the gradient terms it is sent from the layer
///     above, and its delta: `2 * b`. The terms are not kept: the rows above send theirs in increasing row
///     order, and each is added when it arrives, which is the order one device adds them in.
///
/// Values a device receives from the layer below are not in this figure: the matcher adds them from the graph's
/// couplings, as for inference.
pub fn training_unit_memory(net: &Network, batch: u64, optimizer: Optimizer) -> Vec<u64> {
    let b = net.arithmetic.format.bytes();
    let mut out = vec![b * batch; net.layers.first().map_or(0, |l| l.n_in)];
    for ly in net.layers.iter() {
        let weights = b * (ly.n_in as u64 + 1);
        let row = weights * (2 + optimizer.state_per_weight()) + 2 * b * batch + 2 * b;
        out.extend(core::iter::repeat_n(row, ly.n_out));
    }
    out
}

/// The work of every unit in one training step, forward and backward together, for one sample: an input 0; a row
/// with `n_in` inputs `2 * n_in` forward (a multiply-add per weight) and `4 * n_in + 2` backward (its delta, a
/// multiply-add per weight for the gradients and one for the terms it sends down, its bias gradient).
pub fn training_unit_compute(net: &Network) -> Vec<u64> {
    let mut out = vec![0u64; net.layers.first().map_or(0, |l| l.n_in)];
    for ly in &net.layers {
        out.extend(core::iter::repeat_n(2 * ly.n_in as u64 + 4 * ly.n_in as u64 + 2, ly.n_out));
    }
    out
}

/// The coupling graph of the network for the task "train": the graph of [`crate::entries::dense_network`] with
/// - every unit's memory replaced by [`training_unit_memory`],
/// - every unit's work replaced by [`training_unit_compute`] (forward and backward),
/// - every coupling's bytes multiplied by the batch: one update of the graph is one step over the batch,
/// - for every coupling from a row its reverse added, with the same strength and bytes: the gradient that goes back
///   along it (none goes to the network's inputs),
/// - for every row that has both, the list of what it sends ([`crate::coupling::Sends`]): its value, once to every
///   device that reads it, and one gradient term per weight, as [`TrainGuarantee::BitExact`] needs.
///   [`training_graph_under`] makes the graph for [`TrainGuarantee::Deterministic`], where fewer are sent.
///
/// A plan made from this graph therefore counts the bytes a step sends ([`sgd_step_split`]), forward and backward
/// together, and splitting it over a device map keeps each device within its memory for training, or stops with
/// `E_INFEASIBLE_MEMORY`. The units' memory holds the gradient terms they receive, so split it with
/// [`crate::plan::PlanOptions::received_in_units`], as [`partition_for_training`] does.
pub fn training_graph(net: &Network, rate_hz: crate::rational::Rational, batch: u64, optimizer: Optimizer) -> SplitResult<crate::coupling::CouplingGraph> {
    training_graph_under(net, rate_hz, batch, optimizer, TrainGuarantee::BitExact)
}

/// [`training_graph`] for a guarantee. Under [`TrainGuarantee::Deterministic`] a device sends one sum of gradient terms
/// to a row, whichever of its units give them. As in the graph of a model of operators ([`crate::train_traffic`]), the
/// row's entry then has the bytes of its value and of the sum that comes back ([`crate::coupling::Sends::returned`]), and
/// the coupling back has none of its own.
pub fn training_graph_under(net: &Network, rate_hz: crate::rational::Rational, batch: u64, optimizer: Optimizer, guarantee: TrainGuarantee) -> SplitResult<crate::coupling::CouplingGraph> {
    let sums = guarantee == TrainGuarantee::Deterministic;
    net.check()?;
    if batch == 0 {
        return Err(SplitError::bad_input("batch", "a batch has at least one sample"));
    }
    let inference = crate::entries::dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), rate_hz)?;
    let memory = training_unit_memory(net, batch, optimizer);
    let compute = training_unit_compute(net);
    let mut units = inference.units().to_vec();
    for u in units.iter_mut() {
        u.memory = memory[u.id as usize];
        u.compute = compute[u.id as usize];
    }
    let value = net.arithmetic.format.bytes();
    let first_row = net.layers[0].n_in as u64; // units before it are the inputs
    let bytes = value.checked_mul(batch).ok_or_else(|| SplitError::bad_input("batch", "too many bytes in a step"))?;
    let both = bytes.checked_mul(2).ok_or_else(|| SplitError::bad_input("batch", "too many bytes in a step"))?;
    let mut couplings = Vec::with_capacity(2 * inference.couplings().len());
    // what every row sends back, one term per unit it reads, and who reads its value
    let mut readers: Vec<Vec<u64>> = vec![Vec::new(); inference.len()];
    let mut terms: Vec<(u64, u64)> = Vec::new();
    for c in inference.couplings() {
        let mut forward = crate::coupling::Coupling { bytes, ..c.clone() };
        if c.src >= first_row {
            let back = if sums { 0 } else { bytes };
            couplings.push(crate::coupling::Coupling { src: c.dst, dst: c.src, bytes: back, ..forward.clone() });
            if sums {
                forward.bytes = both;
            } else {
                terms.push((c.dst, c.src));
            }
            readers[c.src as usize].push(c.dst);
        }
        couplings.push(forward);
    }
    let mut sends = Vec::with_capacity(terms.len());
    let mut sends_terms = vec![false; inference.len()];
    for &(row, to) in &terms {
        sends_terms[row as usize] = true;
        sends.push(crate::coupling::Sends::of_units(row, bytes, [to]));
    }
    for (u, mut to) in readers.into_iter().enumerate() {
        if sums && !to.is_empty() {
            to.sort_unstable();
            sends.push(crate::coupling::Sends::of_units(u as u64, both, to).with_returned(bytes));
        } else if sends_terms[u] && !to.is_empty() {
            to.sort_unstable();
            sends.push(crate::coupling::Sends::of_units(u as u64, bytes, to));
        }
    }
    let graph = crate::coupling::CouplingGraph::new(inference.fields().to_vec(), units, couplings)?;
    Ok(if sends.is_empty() { graph } else { graph.with_sends(sends)? })
}

/// What a whole network keeps in training, in bytes, by kind: the sum of [`training_unit_memory`] over the units,
/// taken apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingMemory {
    /// Weights and biases.
    pub weights: u64,
    /// Their gradients (the same amount).
    pub gradients: u64,
    /// The optimizer's state (0, 1 or 2 times the weights).
    pub optimizer_state: u64,
    /// The values kept for the backward pass, for the whole batch (inputs, sums and values of the rows).
    pub activations: u64,
    /// What one sample's backward pass needs besides: every row's delta and the running sum of its gradient terms.
    pub backward_pass: u64,
}

impl TrainingMemory {
    /// All of it.
    pub fn total(&self) -> u64 {
        self.weights + self.gradients + self.optimizer_state + self.activations + self.backward_pass
    }

    /// Adds the amount by kind, its total and the batch to the details of an `E_INFEASIBLE_MEMORY` error.
    pub(crate) fn add_to(&self, e: &mut SplitError, batch: u64) {
        use crate::error::Json;
        if let Json::Object(map) = &mut e.details {
            for (key, value) in [
                ("weights_bytes", self.weights),
                ("gradients_bytes", self.gradients),
                ("optimizer_state_bytes", self.optimizer_state),
                ("activations_bytes", self.activations),
                ("backward_pass_bytes", self.backward_pass),
                ("training_total_bytes", self.total()),
                ("batch", batch),
            ] {
                map.insert(key.to_string(), Json::UInt(value));
            }
        }
    }
}

/// [`TrainingMemory`] of a network for a batch size and an optimizer.
pub fn training_memory(net: &Network, batch: u64, optimizer: Optimizer) -> TrainingMemory {
    let b = net.arithmetic.format.bytes();
    let mut m = TrainingMemory { weights: 0, gradients: 0, optimizer_state: 0, activations: 0, backward_pass: 0 };
    m.activations += b * batch * net.layers.first().map_or(0, |l| l.n_in) as u64;
    for ly in net.layers.iter() {
        let (rows, weights) = (ly.n_out as u64, b * (ly.n_in as u64 + 1));
        m.weights += rows * weights;
        m.gradients += rows * weights;
        m.optimizer_state += rows * weights * optimizer.state_per_weight();
        m.activations += rows * 2 * b * batch;
        m.backward_pass += rows * 2 * b;
    }
    m
}

/// Splits the network over a device map for the task "train": [`training_graph`] through
/// [`crate::plan::partition_graph`]. If no split holds the training memory, the `E_INFEASIBLE_MEMORY` error says,
/// besides what the matcher reports, how the network's amount is made up: its details get `weights_bytes`,
/// `gradients_bytes`, `optimizer_state_bytes`, `activations_bytes` and `backward_pass_bytes` ([`TrainingMemory`]),
/// `batch` and `training_total_bytes`.
pub fn partition_for_training(
    net: &Network,
    devices: &crate::device_map::DeviceMapInput,
    settings: &crate::matching::Settings,
    rate_hz: crate::rational::Rational,
    batch: u64,
    optimizer: Optimizer,
) -> SplitResult<crate::plan::Partitioned> {
    partition_for_training_under(net, devices, settings, rate_hz, batch, optimizer, TrainGuarantee::BitExact)
}

/// [`partition_for_training`] for a guarantee ([`training_graph_under`]).
pub fn partition_for_training_under(
    net: &Network,
    devices: &crate::device_map::DeviceMapInput,
    settings: &crate::matching::Settings,
    rate_hz: crate::rational::Rational,
    batch: u64,
    optimizer: Optimizer,
    guarantee: TrainGuarantee,
) -> SplitResult<crate::plan::Partitioned> {
    use crate::error::ErrorCode;
    let graph = training_graph_under(net, rate_hz, batch, optimizer, guarantee)?;
    match crate::plan::partition_graph(&graph, devices, settings, &crate::plan::Provenance::default(), &crate::plan::PlanOptions { solver: "neural".to_string(), task: "train".to_string(), received_in_units: true, stability: crate::plan::Stability::of_network("train"), ..Default::default() }) {
        Err(mut e) if e.code == ErrorCode::InfeasibleMemory => {
            training_memory(net, batch, optimizer).add_to(&mut e, batch);
            Err(e)
        }
        other => other,
    }
}

/// One training step on the split a plan describes: [`sgd_step_split`] with the plan's assignment of units to
/// devices, after which the plan's interfaces carry what the step sent (forward values and backward gradient
/// terms apart, direction both; `PartitionPlan::set_training`). `partitioned` is the result of
/// [`crate::plan::partition_graph`] for [`training_graph`] of the same network.
pub fn sgd_step_on_plan(
    net: &Network,
    partitioned: &mut crate::plan::Partitioned,
    inputs: &[Vec<f64>],
    targets: &[Vec<f64>],
    rate: f64,
) -> SplitResult<SplitStep> {
    sgd_step_on_plan_with(net, partitioned, inputs, targets, rate, TrainGuarantee::BitExact)
}

/// [`sgd_step_on_plan`] with the guarantee chosen.
pub fn sgd_step_on_plan_with(
    net: &Network,
    partitioned: &mut crate::plan::Partitioned,
    inputs: &[Vec<f64>],
    targets: &[Vec<f64>],
    rate: f64,
    guarantee: TrainGuarantee,
) -> SplitResult<SplitStep> {
    let device = &partitioned.matching.device;
    let part = &partitioned.matching.part;
    if device.len() != net.units() || part.len() != net.units() {
        return Err(SplitError::plan_invalid("REQ-AI-2", "parts", format!("the plan is for {} units and the network has {}", device.len(), net.units())));
    }
    let step = sgd_step_split_with(net, device, inputs, targets, rate, guarantee)?;
    record_step(partitioned, &step)?;
    Ok(step)
}

/// What one training step over `batch` samples sends between every two parts, counted without running it:
/// `(a, b, forward, backward)` with `a < b`, both ways together, as [`SplitStep::interfaces`] gives it after a step.
pub fn step_traffic(net: &Network, part_of_unit: &[usize], batch: u64, guarantee: TrainGuarantee) -> Vec<(usize, usize, u64, u64)> {
    let off = crate::build::mlp_offsets(&net.widths());
    let parts = part_of_unit.iter().max().map_or(1, |&p| p + 1);
    let bytes = net.arithmetic.format.bytes() * batch;
    let mut sent = vec![(0u64, 0u64); parts * parts]; // [lower part * parts + higher part]
    for (l, ly) in net.layers.iter().enumerate() {
        // how many rows of the layer every part has: each of them reads every unit below
        let mut rows = vec![0u64; parts];
        for i in 0..ly.n_out {
            rows[part_of_unit[off[l + 1] + i]] += 1;
        }
        for j in 0..ly.n_in {
            let owner = part_of_unit[off[l] + j];
            for (p, &n) in rows.iter().enumerate().filter(|&(p, &n)| p != owner && n > 0) {
                let s = &mut sent[owner.min(p) * parts + owner.max(p)];
                s.0 += bytes;
                if l > 0 {
                    // one term per row, or one sum
                    s.1 += bytes * if guarantee == TrainGuarantee::BitExact { n } else { 1 };
                }
            }
        }
    }
    sent.into_iter().enumerate().filter(|(_, s)| s.0 + s.1 > 0).map(|(k, s)| (k / parts, k % parts, s.0, s.1)).collect()
}

/// Writes what a split step sent into the plan's interfaces (`PartitionPlan::set_training`).
fn record_step(partitioned: &mut crate::plan::Partitioned, step: &SplitStep) -> SplitResult<()> {
    let device = &partitioned.matching.device;
    let part = &partitioned.matching.part;
    // devices to parts: every unit of a device is in one part
    let mut part_of_device = vec![usize::MAX; step.devices];
    for (u, &d) in device.iter().enumerate() {
        part_of_device[d] = part[u];
    }
    let traffic: Vec<(usize, usize, u64, u64)> =
        step.interfaces().iter().map(|i| (part_of_device[i.a], part_of_device[i.b], i.forward_bytes, i.backward_bytes)).collect();
    partitioned.plan.set_training(&traffic)
}

/// One training step with the optimizer of `state` on the split a plan describes: [`train_step_split`] with the
/// plan's assignment of units to devices, after which the plan's interfaces carry what the step sent, as
/// [`sgd_step_on_plan`] records it (the optimizer's update sends nothing). Call it once per step with the network
/// and the state the step before returned; `partitioned` is the result of [`partition_for_training`] (or of
/// [`crate::plan::partition_graph`] for [`training_graph`]) for the same network and the same optimizer, so that
/// the devices' memory was counted with the optimizer's state.
#[allow(clippy::too_many_arguments)]
pub fn train_step_on_plan(
    net: &Network,
    partitioned: &mut crate::plan::Partitioned,
    inputs: &[Vec<f64>],
    targets: &[Vec<f64>],
    rate: f64,
    hyper: &Hyper,
    state: &OptimizerState,
    guarantee: TrainGuarantee,
) -> SplitResult<(SplitStep, OptimizerState)> {
    let device = partitioned.matching.device.clone();
    if device.len() != net.units() || partitioned.matching.part.len() != net.units() {
        return Err(SplitError::plan_invalid("REQ-AI-2", "parts", format!("the plan is for {} units and the network has {}", device.len(), net.units())));
    }
    let (step, next) = train_step_split(net, &device, inputs, targets, rate, hyper, state, guarantee)?;
    record_step(partitioned, &step)?;
    Ok((step, next))
}

/// The constants of [`Optimizer::Momentum`] and [`Optimizer::Adam`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hyper {
    /// Momentum's factor on the kept velocity.
    pub momentum: f64,
    /// Adam's decay of the mean of the gradients.
    pub beta1: f64,
    /// Adam's decay of the mean of the squared gradients.
    pub beta2: f64,
    /// Adam's term added to the root.
    pub epsilon: f64,
}

impl Default for Hyper {
    /// The usual values: 0.9; 0.9, 0.999, 1e-8.
    fn default() -> Hyper {
        Hyper { momentum: 0.9, beta1: 0.9, beta2: 0.999, epsilon: 1e-8 }
    }
}

/// What an optimizer keeps between steps: values per weight and bias, in the shape of the network. A weight's
/// state lives where the weight lives (with its row's device), so keeping it sends nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerState {
    pub optimizer: Optimizer,
    /// Steps taken so far.
    pub steps: u64,
    /// Momentum's velocity, or Adam's mean of the gradients; empty for stochastic gradient descent.
    pub first: Option<Network>,
    /// Adam's mean of the squared gradients.
    pub second: Option<Network>,
    /// Adam's `beta1^steps` and `beta2^steps`, by repeated multiplication in the network's number format.
    pub powers: (f64, f64),
}

impl OptimizerState {
    /// The state before the first step: zeros.
    pub fn new(optimizer: Optimizer, net: &Network) -> OptimizerState {
        let zeros = || Some(net.zeros_like());
        let (first, second) = match optimizer {
            Optimizer::Sgd => (None, None),
            Optimizer::Momentum => (zeros(), None),
            Optimizer::Adam => (zeros(), zeros()),
        };
        OptimizerState { optimizer, steps: 0, first, second, powers: (1.0, 1.0) }
    }
}

fn same_shape(a: &Network, b: &Network) -> bool {
    a.layers.len() == b.layers.len() && a.layers.iter().zip(&b.layers).all(|(x, y)| x.n_in == y.n_in && x.n_out == y.n_out)
}

/// An optimizer's update of one number, for one step ([`apply_update`] has the formulas).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rule {
    optimizer: Optimizer,
    n: Format,
    rate: f64,
    momentum: f64,
    /// Adam's `beta1`, `beta2` and `epsilon`; `1 - beta1` and `1 - beta2`; `1 - p1` and `1 - p2`.
    betas: (f64, f64),
    epsilon: f64,
    rest: (f64, f64),
    bias: (f64, f64),
}

impl Rule {
    /// The rule of the next step, `powers` being [`OptimizerState::powers`] before it; second: the powers after it.
    pub(crate) fn new(optimizer: Optimizer, n: Format, rate: f64, hyper: &Hyper, powers: (f64, f64)) -> SplitResult<(Rule, (f64, f64))> {
        for (name, v, open_low) in [("momentum", hyper.momentum, false), ("beta1", hyper.beta1, false), ("beta2", hyper.beta2, false), ("epsilon", hyper.epsilon, true)] {
            if !v.is_finite() || v < 0.0 || (!open_low && v >= 1.0) || (open_low && v == 0.0) {
                return Err(SplitError::bad_input(name, "momentum, beta1 and beta2 are in [0, 1), epsilon is above 0"));
            }
        }
        if !rate.is_finite() {
            return Err(SplitError::bad_input("rate", "the learning rate must be a finite number"));
        }
        let betas = (n.round(hyper.beta1), n.round(hyper.beta2));
        let after = if optimizer == Optimizer::Adam { (n.mul(powers.0, betas.0), n.mul(powers.1, betas.1)) } else { powers };
        let rule = Rule {
            optimizer,
            n,
            rate: n.round(rate),
            momentum: n.round(hyper.momentum),
            betas,
            epsilon: n.round(hyper.epsilon),
            rest: (n.sub(1.0, betas.0), n.sub(1.0, betas.1)),
            bias: (n.sub(1.0, after.0), n.sub(1.0, after.1)),
        };
        Ok((rule, after))
    }

    /// The number after the step, from the number `w`, its gradient `g` and its state, which moves on.
    #[inline]
    pub(crate) fn each(&self, w: f64, g: f64, first: &mut f64, second: &mut f64) -> f64 {
        let n = self.n;
        match self.optimizer {
            Optimizer::Sgd => n.sub(w, n.mul(self.rate, g)),
            Optimizer::Momentum => {
                *first = n.add(n.mul(self.momentum, *first), g);
                n.sub(w, n.mul(self.rate, *first))
            }
            Optimizer::Adam => {
                *first = n.add(n.mul(self.betas.0, *first), n.mul(self.rest.0, g));
                *second = n.add(n.mul(self.betas.1, *second), n.mul(n.mul(self.rest.1, g), g));
                n.sub(w, n.div(n.mul(self.rate, n.div(*first, self.bias.0)), n.add(n.sqrt(n.div(*second, self.bias.1)), self.epsilon)))
            }
        }
    }
}

/// The optimizer's update of every weight and bias from its gradient: the network after the step and the state
/// after it. Every value is updated by itself, from its own gradient and its own state, with single operations
/// of the network's number format in this order (`g` the gradient, `r` the rate):
///
/// - stochastic gradient descent: `w = w - r * g`;
/// - momentum: `v = momentum * v + g`, then `w = w - r * v`;
/// - Adam: `m = beta1 * m + (1 - beta1) * g`; `s = beta2 * s + ((1 - beta2) * g) * g`; with `p1 = p1 * beta1` and
///   `p2 = p2 * beta2` once per step, `w = w - (r * (m / (1 - p1))) / (sqrt(s / (1 - p2)) + epsilon)`.
///
/// The update reads nothing of another weight, so on a split network each device applies it to its own rows and
/// the result has the bits of one device whenever the gradients have them.
pub fn apply_update(net: &Network, gradients: &Network, rate: f64, hyper: &Hyper, state: &OptimizerState) -> SplitResult<(Network, OptimizerState)> {
    let kept = |s: &Option<Network>| s.as_ref().is_some_and(|k| same_shape(k, net));
    let fits = match state.optimizer {
        Optimizer::Sgd => true,
        Optimizer::Momentum => kept(&state.first),
        Optimizer::Adam => kept(&state.first) && kept(&state.second),
    };
    if !same_shape(gradients, net) || !fits {
        return Err(SplitError::bad_input("optimizer state", "the gradients and the optimizer's state must have the shape of the network"));
    }
    let n = net.arithmetic.format;
    let (rule, powers) = Rule::new(state.optimizer, n, rate, hyper, state.powers)?;
    let mut next = state.clone();
    next.steps += 1;
    next.powers = powers;
    let mut out = net.clone();
    match state.optimizer {
        Optimizer::Sgd => out = update(net, gradients, rate),
        Optimizer::Momentum => {
            let velocity = next.first.as_mut().expect("checked above");
            for ((ly, g), v) in out.layers.iter_mut().zip(&gradients.layers).zip(velocity.layers.iter_mut()) {
                for k in 0..ly.w.len() {
                    ly.w[k] = rule.each(ly.w[k], g.w[k], &mut v.w[k], &mut 0.0);
                }
                for k in 0..ly.bias.len() {
                    ly.bias[k] = rule.each(ly.bias[k], g.bias[k], &mut v.bias[k], &mut 0.0);
                }
            }
        }
        Optimizer::Adam => {
            let (mean, square) = (next.first.as_mut().expect("checked above"), next.second.as_mut().expect("checked above"));
            for (((ly, g), m), s) in out.layers.iter_mut().zip(&gradients.layers).zip(mean.layers.iter_mut()).zip(square.layers.iter_mut()) {
                for k in 0..ly.w.len() {
                    ly.w[k] = rule.each(ly.w[k], g.w[k], &mut m.w[k], &mut s.w[k]);
                }
                for k in 0..ly.bias.len() {
                    ly.bias[k] = rule.each(ly.bias[k], g.bias[k], &mut m.bias[k], &mut s.bias[k]);
                }
            }
        }
    }
    Ok((out, next))
}

/// One training step on one device with the optimizer of `state`: the gradients of [`sgd_step`], then
/// [`apply_update`]. Returns the step and the optimizer's state after it.
pub fn train_step(net: &Network, inputs: &[Vec<f64>], targets: &[Vec<f64>], rate: f64, hyper: &Hyper, state: &OptimizerState) -> SplitResult<(Step, OptimizerState)> {
    let mut step = sgd_step(net, inputs, targets, rate)?;
    let (updated, next) = apply_update(net, &step.gradients, rate, hyper, state)?;
    step.updated = updated;
    Ok((step, next))
}

/// [`train_step`] with the units spread over devices ([`sgd_step_split_with`] for the gradients and what the
/// devices send; the update is applied by each device to its own rows and sends nothing). With
/// [`TrainGuarantee::BitExact`] the updated weights and the state have the bits of [`train_step`] for every
/// assignment and every optimizer.
#[allow(clippy::too_many_arguments)]
pub fn train_step_split(
    net: &Network,
    device_of_unit: &[usize],
    inputs: &[Vec<f64>],
    targets: &[Vec<f64>],
    rate: f64,
    hyper: &Hyper,
    state: &OptimizerState,
    guarantee: TrainGuarantee,
) -> SplitResult<(SplitStep, OptimizerState)> {
    let mut split = sgd_step_split_with(net, device_of_unit, inputs, targets, rate, guarantee)?;
    let (updated, next) = apply_update(net, &split.step.gradients, rate, hyper, state)?;
    split.step.updated = updated;
    Ok((split, next))
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorCode;
    use mlp_core::{ACT_ELU, ACT_LEAKY_RELU, ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_TANH};

    /// Deterministic numbers in (-1, 1) from a seed (a 64-bit linear congruential generator).
    fn numbers(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    fn network(widths: &[usize], acts: &[u32], seed: u64) -> Network {
        let layers = (1..widths.len())
            .map(|l| DenseLayer {
                n_in: widths[l - 1],
                n_out: widths[l],
                act: acts[l - 1],
                w: numbers(seed + l as u64, widths[l - 1] * widths[l]),
                bias: numbers(seed + 100 + l as u64, widths[l]),
            })
            .collect();
        Network { layers, weights_f32: false, clip: None, arithmetic: Arithmetic::MLP_CORE }
    }

    fn batch(n: usize, n_in: usize, n_out: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        ((0..n).map(|s| numbers(seed + s as u64, n_in)).collect(), (0..n).map(|s| numbers(seed + 1000 + s as u64, n_out)).collect())
    }

    fn loss(net: &Network, x: &[Vec<f64>], t: &[Vec<f64>]) -> f64 {
        sgd_step(net, x, t, 0.0).unwrap().loss
    }

    #[test]
    fn a_step_beyond_its_bound_is_an_error() {
        let of = |loss_relative, parameters_relative_l2| Difference { loss_relative, parameters_relative_l2 }.within_step_tolerance(3);
        assert!(of(0.0, 1e-6).is_ok() && of(1e-6, 0.0).is_ok());
        for e in [of(1.1e-6, 0.0).unwrap_err(), of(0.0, 2.9e-3).unwrap_err()] {
            assert!(e.code.as_str() == "E_PLAN_INVALID" && e.message.contains("step 3"), "{}", e.message);
        }
        // a run that blew up is no result, and is said to be none elsewhere
        assert!(of(f64::NAN, 0.0).is_ok());
    }

    #[test]
    fn the_gradient_is_the_slope_of_the_loss() {
        // smooth activations, so that a central difference is close
        let net = network(&[3, 5, 4, 2], &[ACT_TANH, ACT_SIGMOID, ACT_NONE], 7);
        let (x, t) = batch(6, 3, 2, 11);
        let step = sgd_step(&net, &x, &t, 0.01).unwrap();
        let h = 1e-6;
        for l in 0..net.layers.len() {
            for k in 0..net.layers[l].w.len() + net.layers[l].bias.len() {
                let nw = net.layers[l].w.len();
                let bump = |delta: f64| {
                    let mut n = net.clone();
                    if k < nw {
                        n.layers[l].w[k] += delta;
                    } else {
                        n.layers[l].bias[k - nw] += delta;
                    }
                    loss(&n, &x, &t)
                };
                let slope = (bump(h) - bump(-h)) / (2.0 * h);
                let g = if k < nw { step.gradients.layers[l].w[k] } else { step.gradients.layers[l].bias[k - nw] };
                assert!((slope - g).abs() <= 1e-8 + 1e-6 * g.abs(), "layer {l} parameter {k}: slope {slope}, gradient {g}");
            }
        }
        // the update is w - rate * g, to the bit
        let l0 = &net.layers[0];
        assert_eq!(step.updated.layers[0].w[3].to_bits(), (l0.w[3] - 0.01 * step.gradients.layers[0].w[3]).to_bits());
        // a step lowers the loss
        assert!(loss(&step.updated, &x, &t) < step.loss);
    }

    #[test]
    fn a_split_step_has_the_bits_of_one_device() {
        let acts = [ACT_RELU, ACT_TANH, ACT_LEAKY_RELU, ACT_ELU, ACT_SIGMOID, ACT_RELU, ACT_NONE];
        for (case, widths) in [vec![4usize, 8, 2], vec![3, 7, 5, 4], vec![2, 1, 1], vec![5, 6, 6, 6, 3]].into_iter().enumerate() {
            let net = network(&widths, &acts[case..case + widths.len() - 1], 20 + case as u64);
            let (x, t) = batch(16, widths[0], widths[widths.len() - 1], 30 + case as u64);
            let single = sgd_step(&net, &x, &t, 0.01).unwrap();
            let units = net.units();
            let off = crate::build::mlp_offsets(&widths);
            let mut assignments: Vec<Vec<usize>> = vec![
                vec![0; units],
                // two devices: every layer cut in the middle, the inputs on device 0
                crate::build::mlp_rows(&widths, 2.min(*widths[1..].iter().min().unwrap()), 0).device,
                // whole layers alternating between two devices
                (0..units).map(|u| (0..widths.len()).find(|&l| u < off[l + 1]).unwrap() % 2).collect(),
                // one unit per device
                (0..units).collect(),
            ];
            // scattered over three devices, twice
            for seed in [1u64, 2] {
                assignments.push(numbers(seed, units).iter().map(|v| ((v + 1.0) * 1.5) as usize % 3).collect());
            }
            for assign in &assignments {
                let split = sgd_step_split(&net, assign, &x, &t, 0.01).unwrap();
                assert!(split.step.gradients.same_bits(&single.gradients), "gradients differ, case {case}, assignment {assign:?}");
                assert!(split.step.updated.same_bits(&single.updated), "weights differ, case {case}, assignment {assign:?}");
                assert_eq!(split.step.loss.to_bits(), single.loss.to_bits());
            }
            // on one device nothing is sent
            let one = sgd_step_split(&net, &assignments[0], &x, &t, 0.01).unwrap();
            assert!(one.interfaces().is_empty());
        }
    }

    #[test]
    fn a_network_of_32_bit_weights_is_trained_in_32_bits_on_every_device() {
        let narrow = |v: &mut Vec<f64>| v.iter_mut().for_each(|x| *x = f64::from(*x as f32));
        let mut net = network(&[4, 6, 5, 2], &[ACT_TANH, ACT_SIGMOID, ACT_NONE], 3);
        for ly in net.layers.iter_mut() {
            narrow(&mut ly.w);
            narrow(&mut ly.bias);
        }
        net.weights_f32 = true;
        net.arithmetic = Arithmetic::of(Format::F32);
        let (x, t) = batch(8, 4, 2, 4);
        let single = sgd_step(&net, &x, &t, 0.01).unwrap();
        // every gradient and every updated weight is a 32-bit value
        let all_narrow = |n: &Network| n.layers.iter().all(|l| l.w.iter().chain(&l.bias).all(|&v| f64::from(v as f32).to_bits() == v.to_bits()));
        assert!(all_narrow(&single.gradients) && all_narrow(&single.updated));
        // and they are not the 64-bit step's numbers rounded: the format is part of the computation
        let mut wide = net.clone();
        wide.arithmetic = Arithmetic::of(Format::F64);
        let in64 = sgd_step(&wide, &x, &t, 0.01).unwrap();
        assert!(!in64.gradients.same_bits(&single.gradients));
        // split over three devices: the same bits, and 4 bytes a value on the wire
        let assign: Vec<usize> = numbers(9, net.units()).iter().map(|v| ((v + 1.0) * 1.5) as usize % 3).collect();
        let split = sgd_step_split(&net, &assign, &x, &t, 0.01).unwrap();
        assert!(split.step.gradients.same_bits(&single.gradients) && split.step.updated.same_bits(&single.updated));
        assert_eq!(split.step.loss.to_bits(), single.loss.to_bits());
        assert!(split.forward_bytes.iter().chain(&split.backward_bytes).all(|b| b % 4 == 0));
        assert!(split.forward_bytes.iter().sum::<u64>() % 8 != 0 || split.backward_bytes.iter().sum::<u64>() > 0);
        assert_eq!(training_unit_memory(&net, 1, Optimizer::Sgd)[0], 4);
    }

    #[test]
    fn what_a_split_sends_is_counted_apart() {
        // 2 inputs, 2 hidden rows, 1 output; the hidden layer cut: units 0, 1 (inputs), 2 (row) on device 0, units 3 (row), 4 (output) on device 1
        let net = network(&[2, 2, 1], &[ACT_TANH, ACT_NONE], 5);
        let (x, t) = batch(3, 2, 1, 6);
        let s = sgd_step_split(&net, &[0, 0, 0, 1, 1], &x, &t, 0.1).unwrap();
        // forward per sample: the two inputs to device 1 (row 3 reads them) and unit 2 to device 1 (the output reads it): 3 values
        // backward per sample: the output's term for unit 2 goes to device 0 (1 product); terms towards inputs are not sent
        assert_eq!(s.interfaces(), [TrainInterface { a: 0, b: 1, forward_bytes: 3 * 3 * 8, backward_bytes: 3 * 8 }]);
        assert_eq!((s.forward_bytes[1], s.forward_bytes[2]), (72, 0));
        assert_eq!((s.backward_bytes[1], s.backward_bytes[2]), (0, 24));
    }

    #[test]
    fn what_cannot_be_trained_stops_with_a_code() {
        let net = network(&[2, 2, 1], &[ACT_TANH, ACT_NONE], 5);
        let (x, t) = batch(2, 2, 1, 6);
        assert_eq!(sgd_step(&net, &x, &t[..1], 0.1).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(sgd_step(&net, &[], &[], 0.1).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(sgd_step(&net, &x, &t, f64::NAN).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(sgd_step_split(&net, &[0, 0, 1], &x, &t, 0.1).unwrap_err().code, ErrorCode::BadInput);
        let mut broken = net.clone();
        broken.layers[1].n_in = 3;
        assert_eq!(sgd_step(&broken, &x, &t, 0.1).unwrap_err().code, ErrorCode::BadInput);
        let mut clipped = net.clone();
        clipped.clip = Some((-1.0, 1.0));
        assert_eq!(sgd_step(&clipped, &x, &t, 0.1).unwrap_err().code, ErrorCode::UnsupportedOp);
        assert_eq!(sgd_step_split(&clipped, &[0; 5], &x, &t, 0.1).unwrap_err().code, ErrorCode::UnsupportedOp);
    }

    #[test]
    fn a_stored_model_becomes_a_network() {
        // a .dynm file of one layer 2 -> 1 with tanh and 64-bit weights, written by hand
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend(b"DYNM");
        bytes.extend(1u16.to_le_bytes());
        bytes.extend(0u16.to_le_bytes());
        for v in [2u32, 1, 3, 0] {
            bytes.extend(v.to_le_bytes());
        }
        for v in [1u32, 2, 1, ACT_TANH] {
            bytes.extend(v.to_le_bytes());
        }
        for v in [0.5f64, -0.25, 0.125] {
            bytes.extend(v.to_le_bytes());
        }
        let mut m = std::boxed::Box::new(mlp_core::new_mlp());
        m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
        assert_eq!(m.model_load(bytes.len()), mlp_core::LOAD_OK);
        let net = Network::from_mlp(&m).unwrap();
        assert_eq!(net.layers, [DenseLayer { n_in: 2, n_out: 1, act: ACT_TANH, w: vec![0.5, -0.25], bias: vec![0.125] }]);
        // the file stores 64-bit weights, so a weight takes 8 bytes, though these would fit 32
        assert!(!net.weights_f32 && net.clip.is_none());
        // its forward pass is the model's inference, to the bit
        let x = [0.3, -0.7];
        let mut y = [0.0];
        m.eval_point(&x, &mut y);
        let target = y[0] - 1.0;
        let step = sgd_step(&net, &[x.to_vec()], &[vec![target]], 0.0).unwrap();
        // loss = (y - target)^2 / 1 = 1 exactly only if the forward value has the model's bits
        assert_eq!(step.loss.to_bits(), ((y[0] - target) * (y[0] - target)).to_bits());
    }
    /// Every weight and bias of a network, as bits.
    fn bits(net: &Network) -> Vec<u64> {
        net.layers.iter().flat_map(|l| l.w.iter().chain(&l.bias)).map(|v| v.to_bits()).collect()
    }

    #[test]
    fn momentum_and_adam_steps_are_the_same_bits_on_every_split() {
        for format in [Format::F64, Format::F32] {
            let mut net0 = network(&[5, 7, 6, 3], &[ACT_TANH, ACT_RELU, ACT_NONE], 11);
            net0.arithmetic = Arithmetic::of(format);
            let inputs: Vec<Vec<f64>> = (0..4).map(|s| numbers(100 + s, 5)).collect();
            let targets: Vec<Vec<f64>> = (0..4).map(|s| numbers(200 + s, 3)).collect();
            let units = net0.units();
            let assignments: Vec<Vec<usize>> = vec![(0..units).map(|u| u % 3).collect(), (0..units).map(|u| (u * 7 + 1) % 4).collect(), (0..units).map(|u| usize::from(u >= units / 2)).collect()];
            for optimizer in [Optimizer::Sgd, Optimizer::Momentum, Optimizer::Adam] {
                let hyper = Hyper::default();
                // five steps on one device
                let (mut net, mut state) = (net0.clone(), OptimizerState::new(optimizer, &net0));
                let mut losses = Vec::new();
                for _ in 0..5 {
                    let (step, next) = train_step(&net, &inputs, &targets, 0.01, &hyper, &state).unwrap();
                    losses.push(step.loss);
                    (net, state) = (step.updated, next);
                }
                assert_eq!(state.steps, 5);
                assert!(losses[4] < losses[0], "{optimizer:?} {losses:?}");
                // the same five steps on every split: the same weights and the same state, bit for bit
                for assignment in &assignments {
                    let (mut split_net, mut split_state) = (net0.clone(), OptimizerState::new(optimizer, &net0));
                    for _ in 0..5 {
                        let (step, next) = train_step_split(&split_net, assignment, &inputs, &targets, 0.01, &hyper, &split_state, TrainGuarantee::BitExact).unwrap();
                        (split_net, split_state) = (step.step.updated, next);
                    }
                    assert_eq!(bits(&split_net), bits(&net), "{optimizer:?}");
                    for (a, b) in [(&split_state.first, &state.first), (&split_state.second, &state.second)] {
                        assert_eq!(a.as_ref().map(bits), b.as_ref().map(bits));
                    }
                    assert_eq!((split_state.powers.0.to_bits(), split_state.powers.1.to_bits()), (state.powers.0.to_bits(), state.powers.1.to_bits()));
                }
                // every value stays a value of the format
                assert!(bits(&net).iter().all(|&b| format.round(f64::from_bits(b)).to_bits() == b));
            }
        }
    }

    #[test]
    fn the_optimizers_do_what_their_formulas_say() {
        // one weight, one sample, no activation: y = w x, loss = (y - t)^2, gradient 2 (w x - t) x
        let mut net = network(&[1, 1], &[ACT_NONE], 3);
        net.layers[0].w[0] = 0.5;
        net.layers[0].bias[0] = 0.0;
        let (x, t, rate) = (2.0, 3.0, 0.125);
        let g = 2.0 * (0.5 * x - t) * x; // -8
        let hyper = Hyper::default();
        // stochastic gradient descent through this entry is sgd_step
        let (s, _) = train_step(&net, &[vec![x]], &[vec![t]], rate, &hyper, &OptimizerState::new(Optimizer::Sgd, &net)).unwrap();
        assert_eq!(bits(&s.updated), bits(&sgd_step(&net, &[vec![x]], &[vec![t]], rate).unwrap().updated));
        assert_eq!(s.gradients.layers[0].w[0], g);
        // momentum: the first step is the plain step, the second carries 0.9 of the first velocity
        let (m1, st1) = train_step(&net, &[vec![x]], &[vec![t]], rate, &hyper, &OptimizerState::new(Optimizer::Momentum, &net)).unwrap();
        assert_eq!(m1.updated.layers[0].w[0], 0.5 - rate * g);
        let (m2, st2) = train_step(&m1.updated, &[vec![x]], &[vec![t]], rate, &hyper, &st1).unwrap();
        let v2 = 0.9 * g + m2.gradients.layers[0].w[0];
        assert_eq!(st2.first.as_ref().unwrap().layers[0].w[0], v2);
        assert_eq!(m2.updated.layers[0].w[0], m1.updated.layers[0].w[0] - rate * v2);
        // Adam: the first step moves every value by about the rate, against the gradient's sign
        let (a1, sa) = train_step(&net, &[vec![x]], &[vec![t]], rate, &hyper, &OptimizerState::new(Optimizer::Adam, &net)).unwrap();
        let moved = a1.updated.layers[0].w[0] - 0.5;
        assert!((moved - rate).abs() < 1e-7, "{moved}");
        assert_eq!(sa.powers, (0.9, 0.999));
        // a state of another shape, or constants out of range, stop
        let other = network(&[2, 1], &[ACT_NONE], 3);
        let bad = apply_update(&net, &s.gradients, rate, &hyper, &OptimizerState::new(Optimizer::Adam, &other)).unwrap_err();
        assert_eq!(bad.code, ErrorCode::BadInput);
        let wild = Hyper { beta1: 1.0, ..hyper };
        assert_eq!(apply_update(&net, &s.gradients, rate, &wild, &OptimizerState::new(Optimizer::Adam, &net)).unwrap_err().code, ErrorCode::BadInput);
    }
}
