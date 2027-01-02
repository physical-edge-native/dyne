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
//! difference from one device is measured. For that every part adds up its own gradient terms for a number that another
//! part has and sends one sum instead of every term ([`crate::oprun::sgd_step_split_in`]).
//!
//! **What is sent.** The training graph the matcher splits holds everything a step sends
//! ([`crate::train_traffic`]), so every two parts that exchange something have an interface. It carries
//! (`training`) the bytes sent forward (the values, and after the update the parameters that both parts use, from
//! the part that keeps them) and the bytes of gradient terms sent back, as the last step sent them.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::commands::{Input, PartitionSettings, TrainReport, TrainSettings, TrainSteps};
use crate::dense::{Arithmetic, DenseLayer, Functions, Network};
use crate::device_map::DeviceMapInput;
use crate::error::{SplitError, SplitResult};
use crate::model_inputs::{drawn, drawn_inputs, float_of, given_batch};
use crate::onnx_run::Tensor;
use crate::opgraph::{Format, Kind, OpGraph, ValueId};
use crate::numbers::{Numbers, NumbersFile};
use crate::saves::{Checksum, Found, Identity, Saves};
use crate::oprun::{advance, Storage, sgd_step, sgd_step_split_in, Advance, Kept, SplitStep, Step};
use crate::plan::PartitionPlan;
use crate::train::{Difference, Hyper, Optimizer, OptimizerState, TrainGuarantee};

/// Tensors as the layers of a network, so that the optimizers are the ones of [`crate::train`], operation for
/// operation, in the model's number format.
fn as_network(format: Format, tensors: &[Tensor]) -> Network {
    let layers = tensors.iter().map(|t| DenseLayer { n_in: t.data.len(), n_out: 1, act: 0, w: t.data.clone(), bias: Vec::new() }).collect();
    Network { layers, weights_f32: format == Format::F32, clip: None, arithmetic: Arithmetic { format, functions: Functions::Dyne } }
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
    // (plain gradient descent has none)
    let sized = if optimizer == Optimizer::Sgd { Vec::new() } else { parameters(g)? };
    Ok(OptimizerState::new(optimizer, &as_network(g.format, &sized)))
}

/// The parameters after one step of the optimizer of `state` from `gradients`, and the state after it
/// ([`crate::train::apply_update`]). Every number is updated from its own gradient and state alone, so on a split
/// model each device does it for the parameters it keeps.
pub fn apply_update(g: &OpGraph, gradients: &[Tensor], rate: f64, hyper: &Hyper, state: &OptimizerState) -> SplitResult<(Vec<Tensor>, OptimizerState)> {
    let before = parameters(g)?;
    // one tensor at a time would need the state cut up; the old numbers at least are not kept twice
    let network = as_network(g.format, &before);
    let named: Vec<Tensor> = before.into_iter().map(|t| Tensor { data: Vec::new(), ..t }).collect();
    let (after, next) = crate::train::apply_update(&network, &as_network(g.format, gradients), rate, hyper, state)?;
    let updated = named.into_iter().zip(after.layers).map(|(t, layer)| Tensor { data: layer.w, ..t }).collect();
    Ok((updated, next))
}

/// `step`, whose update is that of plain gradient descent, with the update of the optimizer of `state`, and the state
/// after it. Holds as few copies of the parameters at once as it can: a large model's step is mostly those.
fn with_optimizer(g: &OpGraph, step: &mut Step, rate: f64, hyper: &Hyper, state: &OptimizerState) -> SplitResult<OptimizerState> {
    if state.optimizer == Optimizer::Sgd {
        // the same operations on every number; what is left is to check the settings and to count the step
        let none = as_network(g.format, &[]);
        return Ok(crate::train::apply_update(&none, &none, rate, hyper, state)?.1);
    }
    step.updated = Vec::new();
    let (updated, next) = apply_update(g, &step.gradients, rate, hyper, state)?;
    step.updated = updated;
    Ok(next)
}

/// One training step on one device with the optimizer of `state`.
pub fn train_step(g: &OpGraph, inputs: &[Tensor], targets: &[Tensor], rate: f64, hyper: &Hyper, state: &OptimizerState) -> SplitResult<(Step, OptimizerState)> {
    let mut step = sgd_step(g, inputs, targets, rate)?;
    let next = with_optimizer(g, &mut step, rate, hyper, state)?;
    Ok((step, next))
}

/// [`train_step`] with the points spread over devices (`device_of_point`) under `guarantee`: with
/// [`TrainGuarantee::BitExact`] the same bits for every assignment.
#[allow(clippy::too_many_arguments)]
pub fn train_step_split<'a>(
    g: &OpGraph,
    device_of_point: impl Into<crate::oprun::Devices<'a>>,
    inputs: &[Tensor],
    targets: &[Tensor],
    rate: f64,
    hyper: &Hyper,
    state: &OptimizerState,
    guarantee: TrainGuarantee,
) -> SplitResult<(SplitStep, OptimizerState)> {
    let mut split = sgd_step_split_in(g, device_of_point, inputs, targets, rate, 0, guarantee)?;
    let next = with_optimizer(g, &mut split.step, rate, hyper, state)?;
    Ok((split, next))
}

/// [`train_step_split`] with every device by itself and its messages in the hands of `deliver` ([`crate::oprun::apart::sgd_step_apart_delivering`]): the
/// step alone, without what was sent.
#[allow(clippy::too_many_arguments)]
pub fn train_step_delivering<'a>(
    g: &OpGraph,
    device_of_point: impl Into<crate::oprun::Devices<'a>>,
    inputs: &[Tensor],
    targets: &[Tensor],
    rate: f64,
    hyper: &Hyper,
    state: &OptimizerState,
    guarantee: TrainGuarantee,
    deliver: crate::oprun::Deliver<'_>,
) -> SplitResult<(Step, OptimizerState)> {
    let (mut step, _) = crate::oprun::apart::sgd_step_apart_delivering(g, device_of_point, inputs, targets, rate, guarantee, Some(deliver))?;
    let next = with_optimizer(g, &mut step, rate, hyper, state)?;
    Ok((step, next))
}

/// How far `step` is from the step `reference`, which was compared with the updated parameters of `step`
/// ([`Advance::off`]): the relative difference of the loss and the relative L2 difference of all updated parameters, as
/// [`crate::train::difference`].
fn difference(reference: &Advance, step: &Advance) -> Difference {
    let rel = |d: f64, r: f64| if d == 0.0 { 0.0 } else { d / r };
    Difference { loss_relative: rel((step.loss - reference.loss).abs(), reference.loss.abs()), parameters_relative_l2: rel(reference.off.0.sqrt(), reference.off.1.sqrt()) }
}

/// The files of a training that keeps its parameters on disk ([`TrainSettings::weights_on_disk`]): one per step and run
/// whose result another step or a comparison reads. Their names are `BASE.weights-PROCESS-NUMBER.tmp`, and a name that is
/// taken is passed over: a file that is there is never written.
struct Files<'a> {
    base: Option<&'a std::path::Path>,
    format: Format,
    /// the numbers of one file
    numbers: usize,
    /// how many files there may be at one time
    room: usize,
    /// the number in the last name, the files made, and the most of them there were at one time
    name: usize,
    made: std::vec::Vec<std::path::PathBuf>,
    most: usize,
}

impl Files<'_> {
    fn new<'a>(graph: &OpGraph, optimizer: Optimizer, guarantee: TrainGuarantee, run: &'a TrainSettings) -> Files<'a> {
        Files { base: run.weights_on_disk.as_deref(), format: graph.format, numbers: Storage::numbers(graph, optimizer), room: files_at_once(run.steps, guarantee, run.verify_single), name: 0, made: Vec::new(), most: 0 }
    }

    /// A new file of `numbers` numbers.
    fn create(&mut self, base: &std::path::Path, numbers: usize) -> SplitResult<NumbersFile> {
        loop {
            self.name += 1;
            let mut path = std::ffi::OsString::from(base);
            path.push(format!(".weights-{}-{}.tmp", std::process::id(), self.name));
            let path = std::path::PathBuf::from(path);
            // (what is there now is another run's, or was left by one; so is what appears between the two lines)
            if path.exists() {
                continue;
            }
            match NumbersFile::create(&path, self.format, numbers) {
                Err(_) if path.exists() => continue,
                Ok(file) => {
                    self.made.push(path);
                    self.most = self.most.max(self.made.iter().filter(|p| p.exists()).count());
                    return Ok(file);
                }
                e => return e,
            }
        }
    }

    /// The file of the next run.
    fn next(&mut self) -> SplitResult<Option<NumbersFile>> {
        self.base.map(|base| self.create(base, self.numbers)).transpose()
    }

    /// Whether there is room for all files that exist at one time; the error names what interrupted runs may have left.
    fn check_room(&mut self) -> SplitResult<()> {
        let Some(base) = self.base else { return Ok(()) };
        match self.create(base, self.numbers * self.room) {
            Ok(_) => Ok(()),
            Err(e) => {
                let what = if self.room > 1 { format!(" ({} files at one time)", self.room) } else { String::new() };
                Err(SplitError { message: format!("{}{what}{}", e.message, self.left().iter().map(|n| format!("; {n}")).collect::<String>()), ..e })
            }
        }
    }

    /// The files of this name that are there and are not this run's, as notes for the user.
    fn left(&self) -> Vec<String> {
        let Some((parent, name)) = self.base.and_then(|b| Some((b.parent()?, b.file_name()?.to_str()?))) else { return Vec::new() };
        let mut found: Vec<(std::path::PathBuf, u64)> = std::fs::read_dir(parent)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|f| f.file_name().to_str().and_then(|n| n.strip_prefix(name)).is_some_and(|n| n.starts_with(".weights-") && n.ends_with(".tmp")))
            .map(|f| (f.path(), f.metadata().map_or(0, |m| m.len())))
            .filter(|f| !self.made.contains(&f.0))
            .collect();
        found.sort();
        found.iter().map(|(path, bytes)| format!("{} ({bytes} bytes) is from a run that was interrupted, or from one that is running now; if none is, delete it", path.display())).collect()
    }
}

/// Writes tensors one after another in the model's format, each filled up to a multiple of eight bytes.
fn tensors_to(part: &mut crate::saves::Part, tensors: &[&Numbers], format: Format) -> SplitResult<()> {
    for data in tensors {
        let mut numbers = data.reader(crate::numbers::BLOCK_BYTES);
        let mut bytes = Vec::new();
        for first in (0..data.len()).step_by(1 << 14) {
            bytes.clear();
            let block: Vec<f64> = (first..data.len().min(first + (1 << 14))).map(|e| numbers.get(e)).collect();
            crate::numbers::put_numbers(format, &block, &mut bytes);
            bytes.resize(bytes.len().next_multiple_of(8), 0);
            part.write(&bytes)?;
        }
        numbers.finish()?;
    }
    Ok(())
}

/// How many files of parameters a training has at one time: a step reads the last one and writes the next; a run to compare
/// with has its own if another step follows, and under `deterministic`, where it goes its own way, reads its last one too.
fn files_at_once(steps: u64, guarantee: TrainGuarantee, verify_single: bool) -> usize {
    let deterministic = guarantee == TrainGuarantee::Deterministic;
    match (steps, deterministic, verify_single) {
        (0 | 1, _, _) => 1,
        (2, false, _) => 2,
        (2, true, _) => 3,
        (_, false, false) => 2,
        (_, false, true) => 3,
        (_, true, _) => 4,
    }
}

/// Where a run leaves its parameters: in its file, or, on disk without one, nowhere.
fn storage(on_disk: bool, file: &mut Option<NumbersFile>) -> Storage<'_> {
    match file {
        Some(file) => Storage::File(file),
        None if on_disk => Storage::Nowhere,
        None => Storage::Memory,
    }
}

/// What a training says before it compares, where every step was taken by parts that are apart too.
const PARTS_APART: &str = "every step was taken again by every part by itself, with its own and received numbers, and compared\n";

/// The note of a plan for training a model of operators: what its guarantee rests on.
pub const ONE_COMPUTATION_NOTE: &str = "a training step of this model is one computation that counts what every part would hold and send, so guarantees.training holds by construction; a run with --verify-single takes every step again with every part by itself and compares, unless the parameters are on disk or the parts need too much memory for one computer, which it says; that comparison makes the update of the parameters for all parts in one place, from the gradients the parts worked out, and the updated parameters a part sends to another are counted, not sent";

/// Which stored numbers a training step updates, for the plan's notes.
pub(crate) fn trained_note(g: &OpGraph) -> String {
    let numbers = |of: &mut dyn Iterator<Item = ValueId>| of.fold((0usize, 0usize), |(n, sum), v| (n + 1, sum + g.values[v].len()));
    let (tensors, count) = numbers(&mut g.params.iter().copied());
    let Some(list) = &g.trained.list else {
        return format!("a training step updates every stored tensor of floating-point numbers that the model reads, {tensors} with {count} numbers: no list of parameters was given (--parameters)");
    };
    let mut read = std::vec![false; g.values.len()];
    for v in g.nodes.iter().flat_map(|n| n.op.operands()) {
        match &g.values[v].kind {
            Kind::View(map) => map.roots().for_each(|r| read[r] = true),
            _ => read[v] = true,
        }
    }
    let still = |v: &ValueId| read[*v] && !g.values[*v].int && matches!(g.values[*v].kind, Kind::Const { param: false, .. });
    let (kept, kept_count) = numbers(&mut (0..g.values.len()).filter(still));
    let used = g.params.iter().filter(|&&v| !g.trained.folded.iter().any(|f| f.0 == v)).count();
    let mut text = format!("a training step updates the {tensors} stored tensors with {count} numbers that the list of parameters names; {kept} other stored tensors with {kept_count} numbers stay as they are");
    if list.len() > used {
        text += &format!("; {} names of the list are of tensors that no operator reads by itself, such as a normalisation folded into the layer before it", list.len() - used);
    }
    text
}

/// `E_BAD_INPUT` if a tensor that a training step would update holds a number that is not finite, with the first few names: the
/// first step would end in nothing but such numbers. An exported model can have them where they never matter, in a constant
/// that a `Where` always passes over. Only the parameters are looked at, a block of the file at a time.
pub(crate) fn are_finite(g: &OpGraph) -> SplitResult<()> {
    const NAMED: usize = 5;
    let (mut names, mut count) = (Vec::new(), 0usize);
    for &v in &g.params {
        let Kind::Const { data, .. } = &g.values[v].kind else { continue };
        let mut numbers = data.reader(crate::numbers::BLOCK_BYTES);
        let found = (0..data.len()).any(|e| !numbers.get(e).is_finite());
        // (a read that failed gives such a number, too)
        numbers.finish()?;
        if found {
            count += 1;
            if names.len() < NAMED {
                names.push(format!("{:?}", g.values[v].name));
            }
        }
    }
    if count == 0 {
        return Ok(());
    }
    let more = if count > names.len() { format!(" and {} more", count - names.len()) } else { String::new() };
    Err(SplitError::bad_input(
        "parameters",
        format!("{count} of the {} tensors that a training step would update hold numbers that are not finite (NaN or infinite): {}{more}; name the tensors to train, without these, in a file given with --parameters", g.params.len(), names.join(", ")),
    ))
}

/// SHA-256 of the parameters' eight-byte numbers, in the order of [`OpGraph::params`].
pub(crate) fn digest(g: &OpGraph) -> SplitResult<String> {
    let mut hash = crate::sha256::Sha256::new();
    for &v in &g.params {
        if let Kind::Const { data, .. } = &g.values[v].kind {
            let mut numbers = data.reader(crate::numbers::BLOCK_BYTES);
            for first in (0..data.len()).step_by(4096) {
                hash.update(&(first..data.len().min(first + 4096)).flat_map(|e| numbers.get(e).to_le_bytes()).collect::<Vec<u8>>());
            }
            numbers.finish()?;
        }
    }
    Ok(hash.finish_hex())
}

/// `g` with the parameters `updated`, which move into it.
pub(crate) fn advanced(mut g: OpGraph, updated: Vec<Numbers>) -> OpGraph {
    let params = g.params.clone();
    for (v, data) in params.into_iter().zip(updated) {
        g.values[v].kind = Kind::Const { data, param: true };
    }
    g
}

/// The batch the input shapes of a model of operators hold: the first length of its first input.
pub(crate) fn batch_of(graph: &OpGraph) -> u64 {
    graph.inputs.first().and_then(|&v| graph.values[v].dims.first()).copied().unwrap_or(1) as u64
}

/// The batch of a model of operators is in its input shapes ([`batch_of`]), so `batch` (the setting; 1 when it is
/// not given) must be 1 or that length: `E_BAD_INPUT` otherwise.
pub(crate) fn check_batch(graph: &OpGraph, batch: u64) -> Result<(), SplitError> {
    let first = batch_of(graph);
    if batch != 1 && batch != first {
        return Err(SplitError::bad_input("--batch", format!("the model's input shape holds a batch of {first}, not {batch}; give another shape with --input-shape")));
    }
    Ok(())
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
    let (guarantee, optimizer) = checked(graph, &settings, run)?;
    let mut partitioned = crate::commands::partition_alone(input, devices, &settings)?;
    // the points run where the plan puts them: the numbers of the parts stand for the devices
    let part = crate::commands::part_of_points(&partitioned)?;
    let steps = take_steps(graph, &part, &mut partitioned.plan, &settings, guarantee, optimizer, run)?;
    let TrainSteps { losses, parameters_sha256, verified, difference, largest_difference, largest_step_difference, sent, text } = steps;
    Ok(TrainReport { partitioned, losses, parameters_sha256, verified, difference, largest_difference, largest_step_difference, sent, text })
}

/// [`train`] for the commands: `split` gets the split before the first step, to compare its plan (`dyne run`) or to write it
/// (`dyne train`). Gives what the steps gave, the plan with what the last one sent, and the split's rate of steps. The graph of
/// the split and the matcher's view of it are gone when the first step starts: for a graph network of millions of units
/// they take as much memory as the step.
pub(crate) fn train_as_planned(
    input: Input,
    devices: &DeviceMapInput,
    settings: &PartitionSettings,
    run: &TrainSettings,
    split: impl FnOnce(&Input, &crate::plan::Partitioned) -> Result<(), SplitError>,
) -> Result<(TrainSteps, PartitionPlan, crate::matching::Ratio), SplitError> {
    let Input::Operators { graph, .. } = &input else {
        return Err(SplitError::mode_unsupported("task train", "this training is for an ONNX model read as a graph of operators"));
    };
    let settings = PartitionSettings { task: "train".to_string(), ..settings.clone() };
    let (guarantee, optimizer) = checked(graph, &settings, run)?;
    let partitioned = crate::commands::partition_alone(&input, devices, &settings)?;
    split(&input, &partitioned)?;
    let part = crate::commands::part_of_points(&partitioned)?;
    let rate = crate::traffic::step_rate(&partitioned.demand);
    let mut plan = partitioned.plan.clone();
    drop(partitioned);
    // (`made` keeps the graph of the split, too)
    let Input::Operators { graph, made, .. } = input else { unreachable!("looked at above") };
    drop(made);
    let steps = take_steps(&graph, &part, &mut plan, &settings, guarantee, optimizer, run)?;
    Ok((steps, plan, rate))
}

/// What a training of `graph` needs before anything is split.
fn checked(graph: &OpGraph, settings: &PartitionSettings, run: &TrainSettings) -> Result<(TrainGuarantee, Optimizer), SplitError> {
    if graph.params.is_empty() {
        return Err(SplitError::mode_unsupported("task train", "the model has no parameter to train"));
    }
    if run.steps == 0 {
        return Err(SplitError::bad_input("--steps", "at least one step"));
    }
    check_batch(graph, settings.batch)?;
    let guarantee = TrainGuarantee::from_name(settings.train_guarantee.as_deref().unwrap_or("bit_exact")).ok_or_else(|| SplitError::bad_input("--train-guarantee", "bit_exact or deterministic"))?;
    let optimizer = [("sgd", Optimizer::Sgd), ("momentum", Optimizer::Momentum), ("adam", Optimizer::Adam)]
        .into_iter()
        .find(|(name, _)| *name == settings.optimizer)
        .map(|x| x.1)
        .ok_or_else(|| SplitError::bad_input("--optimizer", format!("sgd, momentum or adam, not {:?}", settings.optimizer)))?;
    // room on the disk is looked for now, too: splitting a large model takes minutes
    Files::new(graph, optimizer, guarantee, run).check_room()?;
    are_finite(graph)?;
    Ok((guarantee, optimizer))
}

/// The saves `run` asks for, and the one to go on from. A comparison with another run is refused: its state is not saved.
pub(crate) fn saves_of(run: &TrainSettings, identity: impl FnOnce() -> Identity) -> SplitResult<Option<(Saves, Option<Found>)>> {
    let Some(wish) = &run.save else { return Ok(None) };
    if run.verify_single {
        return Err(SplitError::mode_unsupported("--verify-single", "the run that is compared with is not saved: leave out --save or --resume, or --verify-single"));
    }
    Saves::open(wish, identity()).map(Some)
}

/// The losses of the steps before a save, one for each; `E_BAD_INPUT` if none of `steps` steps is left.
pub(crate) fn saved_losses(found: &Found, steps: u64) -> SplitResult<Vec<f64>> {
    let losses = found.numbers("losses")?;
    if losses.len() as u64 != found.done {
        return Err(SplitError::bad_input("--resume", "the save's list of losses is not as long as its steps"));
    }
    if found.done >= steps {
        return Err(SplitError::bad_input("--resume", format!("the save is after step {}, and --steps asks for {steps} in all: nothing is left to do", found.done)));
    }
    Ok(losses)
}

/// The steps of [`train`], the points divided as `part` says; `plan` gets what the last step sent.
#[allow(clippy::too_many_arguments)]
fn take_steps(
    graph: &OpGraph,
    part: &crate::run_list::RunList<usize>,
    plan: &mut PartitionPlan,
    settings: &PartitionSettings,
    guarantee: TrainGuarantee,
    optimizer: Optimizer,
    run: &TrainSettings,
) -> Result<TrainSteps, SplitError> {
    let (inputs, held, named) = match &run.inputs {
        Some(folder) => (given_batch(graph, folder)?, String::new(), format!("inputs in {}", folder.display())),
        None => {
            let (inputs, held) = drawn_inputs(graph, run.input_seed, &run.input_ranges)?;
            (inputs, held, format!("inputs of seed {}", run.input_seed))
        }
    };
    let targets: Vec<Tensor> = graph.outputs.iter().enumerate().map(|(k, &v)| drawn(graph, v, run.target_seed.wrapping_add(k as u64), &[])).collect();
    let (rate, hyper, first) = (run.rate.to_f64(), Hyper::default(), batch_of(graph));

    let mut text = format!(
        "training: {} steps of {} on the batch of {first} the model's input shape holds ({named}, targets of seed {}), rate {}, guarantee {}\n{held}",
        run.steps,
        settings.optimizer,
        run.target_seed,
        run.rate.text(),
        guarantee.name()
    );
    // the split run and, to compare, one device and (deterministic) the split run again, each from its own result
    // (a run to compare with that is as the split run so far, bit for bit, has no copy of its own: `None`)
    let mut model = graph.clone();
    let mut state = Kept::new(&model, optimizer);
    let mut single_run: Option<(OpGraph, Kept, Option<NumbersFile>)> = None;
    let mut again_run: Option<(OpGraph, Kept, Option<NumbersFile>)> = None;
    // with the parameters on disk: the file of `model` (none before the first step: they are the model's own)
    let mut files = Files::new(graph, optimizer, guarantee, run);
    files.left().iter().for_each(|note| text += &format!("note: {note}\n"));
    let mut model_file: Option<NumbersFile> = None;
    let on_disk = run.weights_on_disk.is_some();
    let mut losses = Vec::new();
    let mut verified = run.verify_single.then_some(true);
    let mut finite = crate::commands::Finite::default();
    // the difference from one device is part of the weaker guarantee's report (REQ-TASK-3)
    let identity = || {
        let sha256 = |x: SplitResult<String>| x.unwrap_or_else(|e| e.message);
        let mut batch = Checksum::new();
        inputs.iter().for_each(|t| t.data.chunks(1 << 13).for_each(|c| batch.update(&c.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())));
        let parts = part.runs().map(|(d, n)| format!("{d} {n}\n")).collect::<String>();
        std::vec![
            ("parameters before the first step", sha256(digest(graph))),
            ("graph", plan.input.graph_sha256.clone()),
            ("split", crate::sha256::sha256_hex(parts.as_bytes())),
            ("batch", format!("{:016x}", batch.finish())),
            ("training", format!("{}, targets of seed {}, rate {}, {}, computed again in {} segments", settings.optimizer, run.target_seed, run.rate.text(), guarantee.name(), settings.recompute)),
        ]
    };
    let mut saves = saves_of(run, identity)?;
    if let Some(found) = saves.as_mut().and_then(|s| s.1.take()) {
        losses = saved_losses(&found, run.steps)?;
        // the numbers stay in the save's files, which are there until the next save is done, and the first step reads them
        let tensors = |name: &str| -> SplitResult<Vec<Numbers>> {
            let path = found.checked(name)?;
            let mut at = 0;
            graph.params.iter().map(|&v| {
                let n = graph.values[v].len();
                let first = at;
                at += (n as u64 * graph.format.bytes()).next_multiple_of(8);
                Numbers::in_file(&path, first, graph.format, n)
            }).collect()
        };
        model = advanced(model, tensors("parameters")?);
        for (of, name) in [(&mut state.first, "first"), (&mut state.second, "second")] {
            if !of.is_empty() {
                *of = tensors(name)?;
            }
        }
        let [a, b] = found.numbers("powers")?[..] else { return Err(SplitError::bad_input("--resume", "the save is not of this training")) };
        state.powers = (a, b);
        text += &crate::schedule::resumed(found.done, run.steps, "steps");
    }
    // the comparison runs every part by itself where there is room for it
    let nd = 1 + part.runs().map(|r| *r.0).max().unwrap_or(0);
    let apart = run.verify_single && !on_disk && nd > 1 && crate::oprun::apart::fits(graph, nd);
    let mut uncounted = 0;
    let measured = (run.verify_single || guarantee == TrainGuarantee::Deterministic) && saves.is_none();
    let mut worst = Difference { loss_relative: 0.0, parameters_relative_l2: 0.0 };
    let mut now = worst;
    let mut in_one_step = worst;
    let mut last: Option<SplitStep> = None;
    for step_number in losses.len() as u64 + 1..=run.steps {
        // the state before the step is kept only if another run is to start from it
        let before = measured.then(|| state.clone());
        let mut file = files.next()?;
        let (step, sent) = advance(&model, Some(part.into()), &inputs, &targets, rate, &hyper, &mut state, settings.recompute, guarantee, storage(on_disk, &mut file), None)?;
        #[cfg(test)]
        let step = Advance { loss: crate::planted::off(crate::planted::Fault::SplitStep, step.loss), ..step };
        // what a run to compare with gives is read again only by its next step
        let mut own_file = || if step_number < run.steps { files.next() } else { Ok(None) };
        losses.push(step.loss);
        let not_finite = |ok: bool| if ok { None } else { Some(&f64::NAN) }.into_iter();
        finite.look(losses.len(), step.loss, not_finite(step.gradients_finite), not_finite(step.updated_finite));
        if let Some(before) = &before {
            let (m, mut single_next) = single_run.as_ref().map_or((&model, before.clone()), |r| (&r.0, r.1.clone()));
            let mut single_file = own_file()?;
            let to = storage(on_disk, &mut single_file);
            let (single, _) = advance(m, None, &inputs, &targets, rate, &hyper, &mut single_next, settings.recompute, guarantee, to, Some(&step.updated))?;
            now = difference(&single, &step);
            worst = worst.or(&now);
            let equal = single.same_bits(&step);
            if guarantee == TrainGuarantee::Deterministic {
                // one step from the same state, which the run on one device has left where it went its own way
                let one = if single_run.is_none() {
                    now
                } else {
                    let to = if on_disk { Storage::Nowhere } else { Storage::Memory };
                    let (same_start, _) = advance(&model, None, &inputs, &targets, rate, &hyper, &mut before.clone(), settings.recompute, guarantee, to, Some(&step.updated))?;
                    difference(&same_start, &step)
                };
                one.within_step_tolerance(step_number)?;
                in_one_step = in_one_step.or(&one);
            }
            // its parameters go before the next step starts, unless they are to be kept
            single_run = match (single_run.take(), single.updated) {
                (None, _) if equal => None,
                (before, updated) => Some((advanced(before.map_or_else(|| model.clone(), |r| r.0), updated), single_next, single_file)),
            };
            let divided = if apart {
                let (divided, really) = crate::oprun::apart::advance_apart(&model, part.into(), &inputs, &targets, rate, &hyper, &mut before.clone(), guarantee)?;
                let counted = sent.as_ref().expect("a split step");
                if (&really.forward_bytes, &really.backward_bytes) != (&counted.forward_bytes, &counted.backward_bytes) {
                    return Err(SplitError::plan_invalid("REQ-EXC-2", "traffic of a training step", "the parts by themselves sent other amounts than the split step counted"));
                }
                uncounted = really.uncounted;
                Some(divided.same_bits(&step))
            } else {
                None
            };
            let same = match guarantee {
                TrainGuarantee::Deterministic if divided.is_some() => true,
                TrainGuarantee::BitExact => equal,
                TrainGuarantee::Deterministic if !run.verify_single => true,
                TrainGuarantee::Deterministic => {
                    let (m, mut second_next) = again_run.as_ref().map_or((&model, before.clone()), |r| (&r.0, r.1.clone()));
                    let mut second_file = own_file()?;
                    let to = storage(on_disk, &mut second_file);
                    let (second, _) = advance(m, Some(part.into()), &inputs, &targets, rate, &hyper, &mut second_next, settings.recompute, guarantee, to, None)?;
                    let same = second.same_bits(&step);
                    again_run = match again_run.take() {
                        None if same => None,
                        before => Some((advanced(before.map_or_else(|| model.clone(), |r| r.0), second.updated), second_next, second_file)),
                    };
                    same
                }
            };
            verified = verified.map(|v| v && same && divided != Some(false));
        }
        model = advanced(model, step.updated);
        // (the file of the step before goes here)
        model_file = file;
        last = sent;
        if let Some((s, _)) = saves.as_mut().filter(|(s, _)| s.due(step_number)) {
            s.save(step_number, |file| {
                let parameters: Vec<&Numbers> = model.params.iter().filter_map(|&v| if let Kind::Const { data, .. } = &model.values[v].kind { Some(data) } else { None }).collect();
                file("parameters", &mut |part| tensors_to(part, &parameters, graph.format))?;
                for (of, name) in [(&state.first, "first"), (&state.second, "second")] {
                    if !of.is_empty() {
                        file(name, &mut |part| tensors_to(part, &of.iter().collect::<Vec<_>>(), graph.format))?;
                    }
                }
                file("powers", &mut |part| part.numbers([state.powers.0, state.powers.1].into_iter()))?;
                file("losses", &mut |part| part.numbers(losses.iter().copied()))
            })?;
        }
    }
    if let Some((s, _)) = &saves {
        text += &s.text();
    }

    // what the last step sent, on the plan's interfaces
    let step = last.expect("at least one step");
    let sent = |bytes: &[u64], a: usize, b: usize| if a < step.devices && b < step.devices { bytes[a * step.devices + b] + bytes[b * step.devices + a] } else { 0 };
    let parts = plan.parts.len();
    let pairs = || (0..parts).flat_map(move |a| (a + 1..parts).map(move |b| (a, b)));
    let traffic: Vec<(usize, usize, u64, u64)> = pairs()
        .map(|(a, b)| (a, b, sent(&step.forward_bytes, a, b) + sent(&step.update_bytes, a, b), sent(&step.backward_bytes, a, b)))
        .filter(|t| t.2 + t.3 > 0)
        .collect();
    plan.set_training(&traffic)?;
    let forward: std::vec::Vec<u64> = step.forward_bytes.iter().zip(&step.update_bytes).map(|(a, b)| a + b).collect();
    let sent = crate::commands::sent_by_interface(plan, step.devices, &forward, &step.backward_bytes);
    plan.task = "train".to_string();
    plan.guarantees.training = Some(guarantee.name().to_string());

    let parameters_sha256 = digest(&model)?;
    if model_file.take().is_some() {
        let bytes = files.numbers as u64 * graph.format.bytes();
        text += &format!("the parameters were kept on disk while the steps ran: {bytes} bytes a file, {} made, at most {} at one time, all removed; one process stood for all devices, and their memory in the plan is that of devices that hold their parameters\n", files.made.len(), files.most);
    }
    for (k, loss) in losses.iter().enumerate() {
        text += &format!("step {}: loss before the step {loss:e}\n", k + 1);
    }
    text += &format!("sha256 of the parameters after the last step {parameters_sha256}\n");
    for i in &plan.interfaces {
        if let Some((forward, backward)) = i.training {
            text += &format!("interface {}, parts {} and {}: {forward} bytes of values and updated parameters forward and {backward} bytes of gradient terms backward in the last step\n", i.id, i.a, i.b);
        }
    }
    if guarantee == TrainGuarantee::Deterministic {
        text += "every part adds up its gradient terms for a number of another part and sends one sum\n";
    }
    let yes = |b: bool| if b { "yes" } else { "NO" };
    text += &finite.text();
    if guarantee == TrainGuarantee::Deterministic {
        // (a run that is saved is not compared: the run to compare with is not in the save)
        text += &if measured { crate::commands::differences_text(&now, &worst) + &crate::commands::step_difference_text(&in_one_step) } else { "not compared with one device, because the run is saved\n".to_string() };
    }
    verified = verified.map(|v| v && finite.holds());
    if let Some(v) = verified {
        text += if apart { PARTS_APART } else { crate::oprun::ONE_COMPUTATION };
        if uncounted > 0 {
            text += &format!("note: the last step sent {uncounted} bytes more than the plan counts: terms for numbers that are computed from stored ones only, which every part computes for itself\n");
        }
        match guarantee {
            TrainGuarantee::BitExact => text += &format!("equal to one device bit for bit (gradients, parameters, optimizer state, every step): {}\n", yes(v)),
            TrainGuarantee::Deterministic => text += &format!("a second split run gave the same bits: {}\n", yes(v)),
        }
    }
    Ok(TrainSteps { losses, parameters_sha256, verified, difference: measured.then_some(now), largest_difference: measured.then_some(worst), largest_step_difference: (measured && guarantee == TrainGuarantee::Deterministic).then_some(in_one_step), sent, text })
}
