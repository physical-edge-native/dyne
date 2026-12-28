//! `dyne train` for an ONNX model read as a graph of operators (issue #561).
//!
//! [`train`] splits the model for training ([`crate::commands::partition`] with the task `train`: the memory of
//! gradients, optimizer state and kept activations and the traffic of both directions are counted) and runs
//! training steps on that split: forward, backward and the update of every parameter
//! ([`crate::oprun::sgd_step_split`]), then the optimizer's rule on the parameters ([`apply_update`]).
//!
//! The loss is the mean of the squared errors against one target tensor per model output. Inputs and targets are
//! numbers between -1 and 1 drawn from two seeds, the same at every step; an input of whole numbers is zeros, as
//! in `dyne run`. The batch is the one the model's input shapes hold.
//!
//! **The two guarantees.** `bit_exact`: gradients, parameters and the optimizer's state have the bits of the step
//! on one device. `deterministic` asks for less: the same plan and inputs give the same bits every time, and the
//! difference from one device is measured. The operators have one form of the backward sums, the bit-exact one, and
//! it is used for both; under `deterministic` the measured difference is therefore 0, and nothing is saved in
//! bytes by asking for less. The report says so.
//!
//! **What is sent.** An interface of the plan carries the values sent forward and the gradient terms sent back
//! (`training`), also between parts that share a parameter and nothing else. Two parts that exchange bytes the
//! training graph does not state (the receiver of a term can depend on the numbers, see
//! [`crate::opcoupling::OpCoupling::terms`]) and have no interface are named in the plan's `decisions` (rule REQ-AI-2)
//! and in the report. A parameter that several devices use lives on one of them and is sent to the others after the
//! update; those bytes are in the report and not in the plan's interfaces, which have no place for them.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::commands::{Input, PartitionSettings, TrainReport, TrainSettings};
use crate::dense::{Arithmetic, DenseLayer, Functions, Network};
use crate::device_map::DeviceMapInput;
use crate::error::{SplitError, SplitResult};
use crate::onnx_run::{Dtype, Tensor};
use crate::opgraph::{Format, Kind, OpGraph, ValueId};
use crate::oprun::{sgd_step, sgd_step_split, SplitStep, Step};
use crate::train::{Difference, Hyper, Optimizer, OptimizerState, TrainGuarantee};

/// Tensors as the layers of a network, so that the optimizers are the ones of [`crate::train`], operation for
/// operation, in the model's number format.
fn as_network(format: Format, tensors: &[Tensor]) -> Network {
    let layers = tensors.iter().map(|t| DenseLayer { n_in: t.data.len(), n_out: 1, act: 0, w: t.data.clone(), bias: Vec::new() }).collect();
    Network { layers, weights_f32: format == Format::F32, clip: None, arithmetic: Arithmetic { format, functions: Functions::Dyne } }
}

fn float_of(g: &OpGraph) -> Dtype {
    if g.format == Format::F32 {
        Dtype::F32
    } else {
        Dtype::F64
    }
}

/// The parameters of a model, in the order of [`OpGraph::params`].
pub fn parameters(g: &OpGraph) -> SplitResult<Vec<Tensor>> {
    let of = |v: ValueId| -> SplitResult<Tensor> {
        let data = match &g.values[v].kind {
            Kind::Const { data, .. } => data.to_vec()?,
            _ => Vec::new(),
        };
        Ok(Tensor { name: g.values[v].name.clone(), dtype: float_of(g), dims: g.values[v].dims.clone(), data })
    };
    g.params.iter().map(|&v| of(v)).collect()
}

/// The optimizer's state before the first step: zeros.
pub fn optimizer_state(g: &OpGraph, optimizer: Optimizer) -> SplitResult<OptimizerState> {
    Ok(OptimizerState::new(optimizer, &as_network(g.format, &parameters(g)?)))
}

/// The parameters after one step of the optimizer of `state` from `gradients`, and the state after it
/// ([`crate::train::apply_update`]). Every number is updated from its own gradient and state alone, so on a split
/// model each device does it for the parameters it keeps.
pub fn apply_update(g: &OpGraph, gradients: &[Tensor], rate: f64, hyper: &Hyper, state: &OptimizerState) -> SplitResult<(Vec<Tensor>, OptimizerState)> {
    let before = parameters(g)?;
    let (after, next) = crate::train::apply_update(&as_network(g.format, &before), &as_network(g.format, gradients), rate, hyper, state)?;
    let updated = before.into_iter().zip(after.layers).map(|(t, layer)| Tensor { data: layer.w, ..t }).collect();
    Ok((updated, next))
}

/// One training step on one device with the optimizer of `state`.
pub fn train_step(g: &OpGraph, inputs: &[Tensor], targets: &[Tensor], rate: f64, hyper: &Hyper, state: &OptimizerState) -> SplitResult<(Step, OptimizerState)> {
    let mut step = sgd_step(g, inputs, targets, rate)?;
    let (updated, next) = apply_update(g, &step.gradients, rate, hyper, state)?;
    step.updated = updated;
    Ok((step, next))
}

/// [`train_step`] with the points spread over devices (`device_of_point`): the same bits for every assignment.
pub fn train_step_split(
    g: &OpGraph,
    device_of_point: &[usize],
    inputs: &[Tensor],
    targets: &[Tensor],
    rate: f64,
    hyper: &Hyper,
    state: &OptimizerState,
) -> SplitResult<(SplitStep, OptimizerState)> {
    let mut split = sgd_step_split(g, device_of_point, inputs, targets, rate)?;
    let (updated, next) = apply_update(g, &split.step.gradients, rate, hyper, state)?;
    split.step.updated = updated;
    Ok((split, next))
}

/// How far a step's result is from a reference step's: the relative difference of the loss and the relative L2
/// difference of all updated parameters, as [`crate::train::difference`].
pub fn difference(reference: &Step, step: &Step) -> Difference {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (a, b) in reference.updated.iter().zip(&step.updated) {
        for (x, y) in a.data.iter().zip(&b.data) {
            num += (y - x) * (y - x);
            den += x * x;
        }
    }
    let rel = |d: f64, r: f64| if d == 0.0 { 0.0 } else { d / r };
    Difference { loss_relative: rel((step.loss - reference.loss).abs(), reference.loss.abs()), parameters_relative_l2: rel(num.sqrt(), den.sqrt()) }
}

/// Deterministic numbers in [-1, 1) from a seed (splitmix64), the ones `dyne run` draws for a model's inputs.
fn drawn(g: &OpGraph, v: ValueId, seed: u64) -> Tensor {
    let value = &g.values[v];
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let data = if value.int { vec![0.0; value.len()] } else { (0..value.len()).map(|_| g.format.round(next())).collect() };
    Tensor { name: value.name.clone(), dtype: if value.int { Dtype::I64 } else { float_of(g) }, dims: value.dims.clone(), data }
}

fn digest(tensors: &[Tensor]) -> String {
    let bytes: Vec<u8> = tensors.iter().flat_map(|t| &t.data).flat_map(|x| x.to_le_bytes()).collect();
    crate::sha256::sha256_hex(&bytes)
}

/// `dyne train` for `input`, a model of operators ([`Input::Operators`]): the split for training and `run.steps`
/// steps on it. The report is the one of [`crate::commands::train`]; with `run.verify_single` every step is also
/// taken on one device from the same parameters and state (`bit_exact`: the same bits of loss, gradients,
/// parameters and state; `deterministic`: a second split run gives the same bits, and the largest difference
/// from one device is reported).
///
/// `E_MODE_UNSUPPORTED` for another input, or a model without parameters; `E_BAD_INPUT` for a batch other than the
/// one in the model's input shapes; the errors of the split (`E_INFEASIBLE_MEMORY`, ...) and of the step
/// (`E_UNSUPPORTED_OP` for an operator that cannot be trained) otherwise.
pub fn train(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings, run: &TrainSettings) -> Result<TrainReport, SplitError> {
    let Input::Operators { graph, .. } = input else {
        return Err(SplitError::mode_unsupported("task train", "this training is for an ONNX model read as a graph of operators"));
    };
    let settings = PartitionSettings { task: "train".to_string(), ..settings.clone() };
    if graph.params.is_empty() {
        return Err(SplitError::mode_unsupported("task train", "the model has no parameter to train"));
    }
    if run.steps == 0 {
        return Err(SplitError::bad_input("--steps", "at least one step"));
    }
    // the shapes of the model fix the batch
    let first = graph.inputs.first().and_then(|&v| graph.values[v].dims.first()).copied().unwrap_or(1) as u64;
    if settings.batch != 1 && settings.batch != first {
        return Err(SplitError::bad_input("--batch", format!("the model's input shape holds a batch of {first}, not {}; give another shape with --input-shape", settings.batch)));
    }
    let guarantee = TrainGuarantee::from_name(settings.train_guarantee.as_deref().unwrap_or("bit_exact")).ok_or_else(|| SplitError::bad_input("--train-guarantee", "bit_exact or deterministic"))?;
    let optimizer = [("sgd", Optimizer::Sgd), ("momentum", Optimizer::Momentum), ("adam", Optimizer::Adam)]
        .into_iter()
        .find(|(name, _)| *name == settings.optimizer)
        .map(|x| x.1)
        .ok_or_else(|| SplitError::bad_input("--optimizer", format!("sgd, momentum or adam, not {:?}", settings.optimizer)))?;
    let mut partitioned = crate::commands::partition(input, devices, &settings)?;
    // the points run where the plan puts them: the numbers of the parts stand for the devices
    let part = input.part_of_points(&partitioned.plan)?;
    let inputs: Vec<Tensor> = graph.inputs.iter().enumerate().map(|(k, &v)| drawn(graph, v, run.input_seed.wrapping_add(k as u64))).collect();
    let targets: Vec<Tensor> = graph.outputs.iter().enumerate().map(|(k, &v)| drawn(graph, v, run.target_seed.wrapping_add(k as u64))).collect();
    let (rate, hyper) = (run.rate.to_f64(), Hyper::default());

    let mut text = format!(
        "training: {} steps of {} on the batch of {first} the model's input shape holds (inputs of seed {}, targets of seed {}), rate {}, guarantee {}\n",
        run.steps,
        settings.optimizer,
        run.input_seed,
        run.target_seed,
        run.rate.text(),
        guarantee.name()
    );
    // the split run and, to compare, one device and (deterministic) the split run again, each from its own result
    let start = (**graph).clone();
    let (mut model, mut state) = (start.clone(), optimizer_state(&start, optimizer)?);
    let (mut single_model, mut single_state) = (start.clone(), state.clone());
    let (mut again_model, mut again_state) = (start, state.clone());
    let mut losses = Vec::new();
    let mut verified = run.verify_single.then_some(true);
    let mut worst = Difference { loss_relative: 0.0, parameters_relative_l2: 0.0 };
    let mut last: Option<SplitStep> = None;
    for _ in 0..run.steps {
        let (split, next) = train_step_split(&model, &part, &inputs, &targets, rate, &hyper, &state)?;
        losses.push(split.step.loss);
        if run.verify_single {
            let (single, single_next) = train_step(&single_model, &inputs, &targets, rate, &hyper, &single_state)?;
            let d = difference(&single, &split.step);
            worst = Difference { loss_relative: worst.loss_relative.max(d.loss_relative), parameters_relative_l2: worst.parameters_relative_l2.max(d.parameters_relative_l2) };
            let same = match guarantee {
                TrainGuarantee::BitExact => single.same_bits(&split.step) && single_next == next,
                TrainGuarantee::Deterministic => {
                    let (second, second_next) = train_step_split(&again_model, &part, &inputs, &targets, rate, &hyper, &again_state)?;
                    let same = second.step.same_bits(&split.step) && second_next == next;
                    again_model = second.step.apply(&again_model);
                    again_state = second_next;
                    same
                }
            };
            verified = Some(verified == Some(true) && same);
            single_model = single.apply(&single_model);
            single_state = single_next;
        }
        model = split.step.apply(&model);
        state = next;
        last = Some(split);
    }

    // what the last step sent, on the plan's interfaces
    let step = last.expect("at least one step");
    let sent = |bytes: &[u64], a: usize, b: usize| if a < step.devices && b < step.devices { bytes[a * step.devices + b] + bytes[b * step.devices + a] } else { 0 };
    let parts = partitioned.plan.parts.len();
    let pairs = || (0..parts).flat_map(move |a| (a + 1..parts).map(move |b| (a, b)));
    let traffic: Vec<(usize, usize, u64, u64)> =
        pairs().map(|(a, b)| (a, b, sent(&step.forward_bytes, a, b), sent(&step.backward_bytes, a, b))).filter(|t| t.2 + t.3 > 0).collect();
    let joined = |a: usize, b: usize| partitioned.plan.interfaces.iter().any(|i| (i.a, i.b) == (a, b));
    let (on_interfaces, apart): (Vec<_>, Vec<_>) = traffic.into_iter().partition(|t| joined(t.0, t.1));
    partitioned.plan.set_training(&on_interfaces)?;
    // two parts that share a parameter and nothing else exchange its gradient terms and have no interface
    for &(a, b, forward, backward) in &apart {
        let note = format!("parts {a} and {b} have no interface and exchange {forward} bytes of values and {backward} bytes of gradient terms per training step: a parameter that both use lives on one of them. The matcher did not count these bytes");
        text += &format!("{note}\n");
        partitioned.plan.decisions.push(crate::plan::Decision {
            interface: None,
            rule: "REQ-AI-2".to_string(),
            source: vec!["equation".to_string()],
            evidence: vec![("parts".to_string(), format!("{a},{b}")), ("forward_bytes".to_string(), forward.to_string()), ("backward_bytes".to_string(), backward.to_string())],
            alternatives: Vec::new(),
            text: note,
        });
    }
    partitioned.plan.task = "train".to_string();
    partitioned.plan.guarantees.training = Some(guarantee.name().to_string());

    let parameters_sha256 = digest(&parameters(&model)?);
    for (k, loss) in losses.iter().enumerate() {
        text += &format!("step {}: loss before the step {loss:e}\n", k + 1);
    }
    text += &format!("sha256 of the parameters after the last step {parameters_sha256}\n");
    for i in &partitioned.plan.interfaces {
        if let Some((forward, backward)) = i.training {
            text += &format!("interface {}, parts {} and {}: {forward} bytes of values forward and {backward} bytes of gradient terms backward in the last step\n", i.id, i.a, i.b);
        }
    }
    for (a, b) in pairs().filter(|&(a, b)| sent(&step.update_bytes, a, b) > 0) {
        text += &format!("parts {a} and {b}: {} bytes of updated parameters that both use, after the last step\n", sent(&step.update_bytes, a, b));
    }
    if guarantee == TrainGuarantee::Deterministic {
        text += "the operators are trained with the bit-exact sums under this guarantee too: more than it asks for, at the same bytes\n";
    }
    let yes = |b: bool| if b { "yes" } else { "NO" };
    if let Some(v) = verified {
        match guarantee {
            TrainGuarantee::BitExact => text += &format!("equal to one device bit for bit (gradients, parameters, optimizer state, every step): {}\n", yes(v)),
            TrainGuarantee::Deterministic => {
                text += &format!("largest difference from one device: loss {:e} relative, parameters {:e} relative L2\n", worst.loss_relative, worst.parameters_relative_l2);
                text += &format!("a second split run gave the same bits: {}\n", yes(v));
            }
        }
    }
    Ok(TrainReport { partitioned, losses, parameters_sha256, verified, difference: verified.is_some().then_some(worst), text })
}
