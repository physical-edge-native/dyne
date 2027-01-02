//! The commands of `dyne`, as library functions (issue #561; requirements REQ-IN-1 and REQ-IN-2 of the
//! maintainer's instructions).
//!
//! ```text
//! dyne analyze <input> [--grain auto|element|axis:K] [--input-shape [NAME=]N,N,...]... -o graph.dcg
//! dyne partition <input>|--from-graph graph.dcg --devices device.yaml|N [--mode exact|realtime] [--ai-mode exact|structure-native]
//!                [--task infer|train] [--batch N] [--optimizer sgd|momentum|adam] [--recompute N] [--parameters names.txt]
//!                [--train-guarantee bit_exact|deterministic] [--input-shape [NAME=]N,N,...]...
//!                [--grain auto|element|axis:K] [--recurrent] [--actor split_actor.wasm]
//!                [--allow-unverified] [--allow-suspended] [--set KEY=VALUE]... -o out/
//! dyne partition <model.onnx> --devices device.yaml|N --parts auto|N [--inferences N] [--time-limit SECONDS] [--periodic] -o out/
//!                (more parts than devices, computed one after another: [`crate::schedule`])
//! dyne train <model.dynm> --devices device.yaml|N [--steps N] [--rate R] [--batch N] [--optimizer sgd|momentum|adam]
//!            [--recompute N] [--parameters names.txt] [--train-guarantee bit_exact|deterministic] [--input-seed S | --inputs FOLDER] [--input-range NAME:LO:HI]... [--target-seed T] [--verify-single] [--weights-on-disk] -o out/
//! dyne resource device.yaml -o resource.yaml
//! dyne measure [FILE] [--format f32|f64]          (this computer's `flops` and `storage_bytes_per_s` for a device map: [`crate::speed`])
//! dyne run out/ [--steps N] [--verify-single] [--stats stats.json] [--skip-verify]                (a problem)
//! dyne run out/ [--input-seed S] [--verify-single] [--stats stats.json] [--skip-verify]           (a network)
//! dyne run out/ --serve [--without-exchange] [--verify-single] [--skip-verify]                    (a converted body's controller: numbers in, numbers out)
//! dyne run out/ --serve [--runtime runtime.yaml] [--stats stats.json] [--record folder]           (the same split with --mode realtime: late and lost messages, stopping devices)
//! dyne run out/ --inputs FOLDER [--outputs FOLDER] [--verify-single] [--stats stats.json]     (an ONNX model)
//! dyne run out/ [--steps N] [--rate R] [--input-seed S] [--target-seed T] [--verify-single]     (a plan for training)
//! dyne run <lbm problem.toml> --parts NxMxK|NxM [--steps N] [--verify-single]
//! dyne run out/ --on computers.txt  (a split with --parts: its devices are on several computers, which the file names: [`crate::computers`])
//! dyne node --listen IP:PORT       (waits for such runs and computes this computer's part)
//! dyne run out/ --engine NAME      (a model split with --parts: the devices of the class gpu compute with another runtime, in a program that has one: [`crate::engine`])
//! dyne run out/ --save DIR|--resume DIR [--save-every N]      (parts in turns, and training: go on after the process stopped: [`crate::saves`])
//! dyne verify out/
//! dyne onnx-coverage <model.onnx>
//! dyne sn-diagnose <model> --places-file F --devices device.yaml|N --data FILE|FOLDER [-o out.json]   (see [`crate::sn::diagnose`])
//! dyne replay <record> [--compare <record>] [--old-record]
//! ```
//!
//! Every command is one function here ([`analyze`], [`partition`], [`write_output`], [`run`], [`verify`],
//! [`onnx_coverage`], and [`crate::resource::write_resource_file`]); [`main`] reads a command line and calls them,
//! and the binary `dyne` only prints what [`main`] returns. So the command line, a Rust caller and the Python
//! package (which starts the binary) give the same bytes.
//!
//! **Inputs** ([`Input::read`]), by the file's extension:
//!
//! | extension | what | how its graph is made |
//! |---|---|---|
//! | `.toml` | an equation's problem ([`crate::problem_file`]) | the equation's template and the file's values |
//! | `.dynm` | a trained dense network (mlp-core's format) | [`crate::entries::mlp`] |
//! | `.xml` | a body's joint tree (MJCF) | [`crate::entries::mjcf`] with [`BodyCosts::default`] |
//! | `.dcg` | a coupling graph | read as it is |
//! | `.onnx` | an ONNX model that is a chain of dense layers and activations | [`crate::dense_stream`]: couplings as blocks, one per layer, the weights read in a stream |
//! | `.onnx` | any other ONNX model, read as a graph of operators ([`crate::opgraph`]) | [`crate::opcoupling`]: one unit per point, or above a size per group of points ([`crate::opgrain`]) |
//!
//! **An `.onnx` model** goes one of two ways, by its form. A chain of dense layers is read without its weights
//! ([`crate::dense_stream`]): they stay in the file, or in the separate file the model names (ONNX external
//! data), and are read in a stream; a model above 2^20 weights is split with runs of rows as the matcher's units
//! ([`crate::dense_stream::partition`]), and `run` reads each part's rows from the file by their position. Every
//! other model, and every model with `--task train`, is read as a graph of operators: an operator outside
//! Dyne's table stops with `E_UNSUPPORTED_OP`, which lists them all; an input whose shape the model leaves open
//! stops with `E_DYNAMIC_SHAPE` unless `--input-shape` fixes it (`--input-shape NAME=N,N,...` per input, or the
//! bare `N,N,...` for the model's first input); `run` does one inference of inputs drawn from `--input-seed` on
//! the plan's split, each part by itself with its own and received values ([`crate::oprun::turns::run_apart`]), and, with `--verify-single`, compares every output with
//! [`crate::oprun::infer`] bit for bit. With `--task train` the graph that is split counts a training step
//! ([`crate::optrain::training_coupling`]); `dyne train` runs the steps ([`crate::operator_train`]).
//! The model's own inputs: `dyne run out/ --inputs FOLDER` reads `input_<i>.pb` (ONNX tensor files, in the order
//! of the model's inputs) instead of drawing inputs from the seed; a folder of such folders is run one after the
//! other in the one process, in the order of their names; `--outputs FOLDER` writes each output as
//! `output_<j>.pb`. Drawn whole-number inputs (token numbers, masks) are 0 and the command says so;
//! `--input-range NAME:LO:HI`, once per input, draws them from a range ([`crate::model_inputs`]). Both options also
//! give the batch of `dyne train` and of `dyne run` on a plan for training; the targets stay drawn.
//! The units of such a model are its points, one by one, up to about 2^20 readings; above that they are groups of
//! points along one axis of the inputs (an image's rows, a sequence's tokens, a graph's nodes), as `--grain` says
//! and the plan's notes record ([`crate::opgrain`]); `model.units` in the output then names every point's unit.
//! Either way the output directory gets the model and its weight files under `model/`, under their own names (a
//! link where the file system allows one, else a copy); the operator form also writes `model.shapes`, the shapes
//! that were fixed, which is how `run` knows which of the two ways the directory was made.
//!
//! **The device map is required.** `--devices` takes a `device.yaml`, or a whole number as the shorthand that
//! generates the device map of that many identical devices on one wired network (`--nodes N` is the same
//! shorthand). Without either, `partition` stops with `E_NO_DEVICE_MAP`.
//!
//! **The output directory** of `partition` holds `plan.json`, the parts' descriptions (`parts/`, none for a graph
//! given directly), `resource.yaml`, `device.yaml` (as given, or as generated), `graph.dcg` (the coupling graph the
//! plan was made from), and a copy of the input that `run` needs: `problem.toml` or `model.dynm`. It appears only
//! if everything succeeded.
//!
//! **`run`** reads that directory and nothing else. The split is the one `plan.json` states: the exchange is taken
//! from the plan ([`PartitionPlan::exchange_table`], which also checks it against `graph.dcg`). What runs:
//!
//! | input | split run | `--verify-single` compares with |
//! |---|---|---|
//! | `heat`, `wave`, `vibration`, `lbm` | [`crate::builtin_run::run_builtin`] (the flux form) | [`crate::builtin_run::run_builtin_single`], every step, bit for bit |
//! | `advection_upwind` with `[flow] velocity_schedule` | [`crate::flow_run::run_advection`] (interfaces switch to both ways when the flow reverses) | [`crate::flow_run::run_advection_single`], every step, bit for bit |
//! | the output of a conversion (`--ai-mode structure-native`) | the small models and the global model ([`crate::sn::run`]) | the same model on one device, bit for bit |
//! | `heat` with a part on a device whose `numeric` is a fixed-point format | [`crate::builtin_run::run_heat_fixed`]: one flux per face, computed by its owner in the coarser of the two sides' formats | the same step in 64-bit floating point on one device, by the worked-out bound of the conversion (and the same formats on one device, bit for bit) |
//! | the other equations of [`GridSolver`] | one thread per device ([`crate::threads::run_threads_table`]) | the same model on one device, bit for bit |
//! | `poisson` (boundary `fixed`) | [`crate::global::solve_plan`] as the plan says | without a global component: [`crate::global::solve_single`], bit for bit; with one: [`crate::global::solve_two_level_single`], the same iteration on one device, bit for bit, and the run must reach the plan's residual tolerance |
//! | a coupling graph given directly, mode `realtime` | [`crate::realtime_run::run_graph_realtime`]: every unit puts out its step number; the messages, their times and the traffic are real | nothing: no value depends on the split |
//! | a network | one thread per device, one inference of a seeded input | the same on one device and mlp-core's own inference, bit for bit |
//!
//! A heat problem with `local_time_steps = true` in which places need small steps of their own runs with
//! [`crate::multirate_run`], and is compared with its run on one device; no other run takes such a problem.
//!
//! `--stats FILE` also writes the run as JSON ([`RunReport::stats_json`]): the final value of every unit and
//! what every interface exchanged.
//!
//! The devices' number formats are the plan's. `heat`, `wave`, `vibration` and `lbm` run in `f32` when all devices
//! compute in it, compared with one device in `f32`; in the mode `realtime` every part computes in its own of `f32`
//! and `f64`, and `heat` in fixed point too. Every other combination stops with `E_MODE_UNSUPPORTED`, naming the
//! device ([`crate::formats`]). A network runs in its own data type on every device.
//!
//! Initial values are the problem file's `[initial] pattern`; for `lbm` the density is `1 + 0.01 × pattern`, at
//! rest. A graph given directly and a joint tree have no arithmetic here: `run` stops with `E_MODE_UNSUPPORTED`.
//!
//! **A room too large to plan cell by cell** (the lattice Boltzmann method on millions of cells):
//! `dyne run <problem.toml> --parts NxMxK` ([`run_tiled_lbm`]) generates a device map of N x M x K devices (on a 2D grid `NxM` will do), splits the
//! grid over it in blocks of cells ([`crate::lbm_blocks`]), runs with [`crate::lbm_digest`] and prints only the SHA-256 of the last state.
//! No coupling graph is built and the matcher is not run there; the output says so.
//!
//! **Settings of `partition`** are given as `--set KEY=VALUE`, as often as needed ([`PartitionSettings::set`]);
//! a key given twice is `E_BAD_INPUT`:
//!
//! | key | value | default | meaning |
//! |---|---|---|---|
//! | `parts` | `all` or `auto` | `all` | every device gets a part, or the objective also decides how many devices are used |
//! | `balance_tolerance` | a number such as `0.2` or `1/5` | `0.1` | how far a device's compute may be from its share by speed |
//! | `sharing` | `wired=pair\|shared,wireless=pair\|shared` | `wired=pair,wireless=shared` | whether everything that crosses a network adds up against its bandwidth |
//! | `mode` | `exact` (the synchronous mode) or `realtime` | `exact` | the same as `--mode` |
//! | `deadline_s` | seconds, or `none` | each device's own (its fastest unit's period) | realtime mode: the time one step may take |
//! | `latency_factor` | a whole number | `10` | realtime mode: how many times the network's latency a cut edge's timescale must be |
//! | `power_budget_w` | watts | none | the most power the exchange may take |
//! | `energy_weight` | a number, 0 or more | `0` | the weight of energy in the objective |
//! | `solve_tolerance` | above 0, below 1 | `1/1000000`, and `1/10000` when all parts compute in f32 | a problem solved by iteration (`poisson`): the residual, relative to the right-hand side, at which it ends |
//! | `compute_format` | `f32` | every device's own `numeric` | a problem file: all devices compute in this format, so that devices of different formats take part in one exact split; the bits are those of one device in `f32` |
//! | `solve_max_exchanges` | a whole number | `10000`, or twice the rounds that the grid and the tolerance ask for if that is more | the same: the most exchanges it may take |
//! | `solve_rounds` | a whole number, at most `solve_max_exchanges` | one round | the same: the rounds of one step that load, deadline, power and traffic of the plan are counted for |
//! | `balance_every` | a whole number above 0 | `50` | with `--ai-mode structure-native --convert-mode solvers`: the steps between two exchanges with the global model ([`crate::balance`]) |
//! | `prune_zero_weights` | `true` or `false` | `false` | a dense network: a weight of exactly zero gives no coupling, and the run (split and on one device) does not read the value it would multiply |
//! | `tolerance` | above 0, below 1 | `1/100000`; `1/1000` with a fixed-point device, and for `poisson` with all parts in f32 | realtime mode: the criterion for the relative L2 difference from one device, which the plan records and `run` reports against |
//!
//! The flags: `--allow-unverified` goes on when a field's stability cannot be verified (the plan then says
//! `unverified`) instead of stopping with `E_STABILITY_UNVERIFIED` (a condition that is met and is necessary, not
//! sufficient, as that of the lattice Boltzmann method, does not stop: the plan says `unverified`, with the warning
//! `W_STABILITY_UNVERIFIED`); `--allow-suspended` lets a first split leave
//! out units no device can take; `--input-shape` fixes the free dimensions of an ONNX model's input;
//! `--actor FILE` names another built solver for microcontrollers than the one that is part of this library
//! (`crates/split-actor`; `build.rs` builds it). Every part of a problem on a device of the class `mcu`, or with a
//! fixed-point format, has its own WebAssembly module `parts/part-NNNN.wasm` as its artifact, also in the fallback
//! plans; where the solver has no arithmetic for the problem the artifact is `null` and the plan's notes say why.
//! When every part has a module, `dyne run --verify-single` also runs the modules on simulated boards and compares
//! their values with the run's, bit for bit;
//! `--recurrent` says that a network's output is its next input: the plan's stability is then the certified
//! bound of the network's gain, and the split stops with `E_STABILITY_UNVERIFIED` when that bound is not below 1;
//! `--fallback auto|forbid` (`auto` by default) says whether an ONNX operator without an implementation of
//! Dyne's own may be handed to ONNX Runtime ([`crate::fallback`]): with `auto` such operators become blocks, each on
//! a device that has that runtime; with `forbid`, and for training, they are listed and the command stops with
//! `E_UNSUPPORTED_OP`. Running such a plan needs a build with the feature `onnxruntime`.
//!
//! **`--ai-mode structure-native`** converts the input into small models that read their neighbours only, plus
//! one global model, instead of splitting it as it is: [`crate::sn::command`] lists its options (`--places`,
//! `--data`, `--data-gen`, `--metric-threshold`, `--summary-dim`, `--halo`, `--rounds`, `--max-steps`,
//! `--global`, `--direct-conversion` and others) and what it writes. [`partition`] itself does not convert; the
//! library entry is [`crate::sn::command::partition`].
//!
//! **The task** (`--task infer|train`, `infer` by default) says what the split is counted for. For `train` the
//! input is a network and the graph that is split is [`crate::train::training_graph_under`]: per unit the memory of
//! weights, gradients, the optimizer's state (`--optimizer sgd|momentum|adam`) and the activations kept for the
//! backward pass (times `--batch`), the work of the forward and the backward pass, and on every coupling the
//! gradient going back. `graph.dcg` in the output is that graph. `--train-guarantee bit_exact|deterministic`
//! names which of the two guarantees a training run is to give ([`crate::train::TrainGuarantee`]). For an ONNX model
//! `--recompute N` lets a step compute values again in N segments instead of keeping them for the backward pass
//! ([`crate::optrain::schedule`]): the same bits, less memory, more work; the plan counts both. More segments do not always save
//! more: compare the plans.
//! `--weights-on-disk` of `dyne train`, and of `dyne run` on a plan for training, is for a model whose parameters do not fit
//! into the memory of the one process that stands for all devices: each is read while an operator needs it, updated as soon
//! as its gradient is complete, and written to a file beside the output directory. The same bits, more time, and room on
//! the disk for the parameters and the optimizer's state: one file of them for one step, up to four at one time for more
//! steps; the room is looked for at the start. The files, `.OUT.weights-PROCESS-NUMBER.tmp`, are removed at the end and after
//! an error. A run that is interrupted (Ctrl-C, a signal, a lost machine) leaves them; the next one names them, and they can
//! be deleted.
//! `--parameters FILE` names the stored tensors of an ONNX model that are trained, one initializer's name a line (empty
//! lines and lines that begin with `#` are skipped); the others keep their numbers and need no gradient, nor do
//! the values that no trained one has a part in: no work, memory or messages are spent or counted for them. The scripts of
//! `python/dyne_export` write such a list, `parameters.txt`, beside the model. Without the option every stored tensor of
//! floating-point numbers is trained. The plan's notes say which; the output directory keeps the list as
//! `model.parameters`.
//!
//! **`dyne train`** ([`train`]) makes that split and runs training steps on it: the mean of the squared errors on
//! one fixed batch (`--batch` samples; inputs and targets are numbers between −1 and 1 drawn from `--input-seed`
//! and `--target-seed`), `--rate` as the learning rate (`1/100` by default), `--steps` steps. The output directory
//! is that of `partition` with the task `train` in the plan, the interfaces carrying the last step's forward and
//! backward bytes, and `training.json` ([`TrainReport::to_json`]: the loss before every step and the SHA-256 of
//! the parameters after the last). `--verify-single` takes every step on one device too and compares as the
//! guarantee says; a step with a loss, a gradient or a parameter that is not finite never passes. It makes no plans for the
//! loss of a device, since the steps are taken at once; `dyne partition --task train` makes them, for `dyne run --runtime`.
//!
//! The settings are the matcher's ([`crate::matching::Settings::set`], which also has `memory_share`).
//!
//! **A plan of the mode `realtime`** (heat, wave, vibration, lbm, advection_upwind, poisson; a dense network from a `.dynm` file, on one input
//! that stays the same, one step per layer and more where messages are late) runs with [`crate::realtime_run`]: every part
//! goes on with the newest values that have arrived, a message arrives after the latency of its path in
//! `resource.yaml`, and the output gives per interface and direction what was sent, late and lost, and the relative
//! L2 difference of the final state from one device against the plan's tolerance
//! (`guarantees.equivalence.tolerance`); with `--verify-single` a run outside the tolerance fails.
//!
//! **A conversion for the mode `realtime`** (`--ai-mode structure-native --mode realtime`; trained small models, and models that
//! keep their weights: message passing, Attention over places, and by roles) runs with [`crate::sn::realtime`]: every device goes on with the newest message of each kind
//! that has arrived, and every step is compared with the same model in the synchronous mode. `--runtime FILE` may say
//! `message_delay_s` (added to every way), `drop_rate` and `seed`. A whole-body controller runs with `--serve`.
//!
//! **Not implemented yet, and stopping with `E_MODE_UNSUPPORTED`** (never silently ignored): `dyne run` on a
//! realtime plan of another input, and `deadline_s` in the synchronous mode (it is the realtime mode's setting).
//! `--allow-suspended` is
//! read and checked; a split that would need it stops with the error it stops with without it.
//!
//! Every failure is a [`SplitError`]; the binary prints it as one line of JSON and exits with status 1. A plan's
//! warnings (`W_IMBALANCE` and the others; [`plan_warnings`]) are in its `decisions` and are printed by
//! `dyne partition` on the standard error output in the same JSON form; they do not change the exit status.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::format;
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::coupling::CouplingGraph;
use crate::device_map::{DeviceMapInput, Numeric};
use crate::entries::BodyCosts;
use crate::error::{Json, SplitError, StagedDir, Warning, WarningCode};
use crate::fixed::Q;
use crate::opcoupling::Grain;
pub use crate::opgrain::GrainSetting;
use crate::matching::{Demand, Settings};
use crate::model_inputs::{numbers, InputRange};
use crate::plan::{partition_graph, partition_instance, PartitionPlan, Partitioned, PlanOptions, Provenance};
use crate::problem_file::ProblemFile;
use crate::rational::Rational;
use crate::run_list::RunList;
use crate::sha256::sha256_hex;
use crate::solvers::GridSolver;

/// The commands and their options, on one line.
pub const USAGE: &str = "dyne analyze <input> [--grain G] [--input-shape S] -o graph.dcg | partition <input>|--from-graph graph.dcg --devices device.yaml|N [--mode exact|realtime] [--ai-mode exact|structure-native (with it: the options at the end of `dyne --help`)] [--task infer|train] [--batch N] [--optimizer sgd|momentum|adam] [--recompute N] [--parameters names.txt] [--train-guarantee bit_exact|deterministic] [--grain auto|element|axis:K] [--recurrent] [--actor split_actor.wasm] [--input-shape [NAME=]N,N,...]... [--fallback auto|forbid] [--allow-unverified] [--allow-suspended] [--parts auto|N [--inferences N] [--time-limit SECONDS] [--periodic]] [--set KEY=VALUE]... -o out/ | train <model.dynm> --devices device.yaml|N [--steps N] [--rate R] [--batch N] [--optimizer sgd|momentum|adam] [--recompute N] [--parameters names.txt] [--train-guarantee bit_exact|deterministic] [--input-seed S | --inputs FOLDER] [--input-range NAME:LO:HI]... [--target-seed T] [--verify-single] [--weights-on-disk] -o out/ | resource device.yaml -o resource.yaml | measure [FILE] [--format f32|f64] | run out/ [--steps N] [--verify-single] [--input-seed S | --inputs FOLDER [--outputs FOLDER]] [--input-range NAME:LO:HI]... [--stats stats.json] | run out/ --save FOLDER|--resume FOLDER [--save-every N] | run out/ --engine NAME | run out/ --on computers.txt | node --listen IP:PORT [--folder FOLDER] [--once] [--allow-any-address] | run <lbm problem.toml> --parts NxMxK [--steps N] [--verify-single] | verify out/ | onnx-coverage <model.onnx> | sn-diagnose <model> (--places-file F | --places AxBxC) [--elements-file F] --devices device.yaml|N --data FILE|FOLDER [--division AxB[xC]|FILE] [--neighbors RULE] [--seed S] [--sample K] [--halo H] [--probes N] [--directions N] [--run-with COMMAND] [-o out.json] | replay <record> [--compare <record>] [--old-record] | partition ... [--recovery rollback|reconstruct|none] [--checkpoint-interval N] [--replicas N] [--global-replica] [--allow-no-fallback] [--on-loss take_over|go_on] [--fallback-plans always|never] | verify out/ --plan fallback/without-<device>.json | run out/ --runtime runtime.yaml [--stats stats.json] [--record folder] | replace out/ --part N (--artifact FILE | --solver nn.dynm [--allow-unverified] | --solver problem.toml [--values FILE --data FILE])";

/// The file of an output directory of the task `train` with the options the split was made with.
pub const TASK_FILE: &str = "task.json";

/// The names of the tensors that are trained (`--parameters`), in an output directory.
pub const PARAMETERS_FILE: &str = "model.parameters";

/// The names in a file of `--parameters`.
fn parameters_of(path: &Path) -> Result<Vec<String>, SplitError> {
    let text = read_text(path)?;
    let names: Vec<String> = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(str::to_string).collect();
    if names.is_empty() {
        return Err(SplitError::bad_input(path.display().to_string(), "it names no parameter: one stored tensor's name a line"));
    }
    Ok(names)
}

/// The options of a split as its output directory keeps them: a list of parameters is the directory's own file.
fn kept_options<'a>(options: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
    options.iter().map(|&(k, v)| if k == "--parameters" { (k, PARAMETERS_FILE) } else { (k, v) }).collect()
}

/// What a command splits.
#[derive(Clone, Debug)]
pub enum Input {
    /// An equation's problem, with the file's text.
    Problem { file: ProblemFile, text: String },
    /// A trained dense network: the bytes of its `.dynm` file.
    Network { bytes: Vec<u8> },
    /// A body's joint tree: the text of its MJCF file.
    Body { xml: String },
    /// A coupling graph given directly.
    Graph { graph: CouplingGraph },
    /// An ONNX model read as a graph of operators ([`crate::opgraph::OpGraph`]): the file, the shapes that fix
    /// its open input dimensions (by input name), and the graph.
    /// `grain` says what its units are ([`crate::opgrain`]).
    Operators { path: PathBuf, shapes: Vec<(String, Vec<usize>)>, graph: std::boxed::Box<crate::opgraph::OpGraph>, grain: GrainSetting, made: crate::opgrain::Made },
    /// A dense network in an ONNX file, read without its weights: they stay in the file, or in the separate
    /// file the model names, and are read in a stream ([`crate::dense_stream`]).
    Onnx { path: PathBuf, net: crate::dense_stream::DenseStream },
}

/// Tells the system's allocator (glibc) to map buffers of at least `from` bytes one by one and to give them back to the
/// system as soon as they are freed. Otherwise it keeps what was freed, for every thread apart: a run in turns with several
/// devices held twice the memory its parts need. For the whole process, so the commands call it and the library's
/// functions do not.
#[cold]
pub(crate) fn give_freed_memory_back(from: i32) {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn mallopt(parameter: core::ffi::c_int, value: core::ffi::c_int) -> core::ffi::c_int;
        }
        const M_MMAP_THRESHOLD: core::ffi::c_int = -3;
        // SAFETY: the C library's own function; it takes two numbers and may be called at any time.
        unsafe { mallopt(M_MMAP_THRESHOLD, from) };
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let _ = from;
}

/// The commands, as an unknown one is answered with.
const COMMANDS: [&str; 11] = ["analyze", "partition", "train", "resource", "measure", "run", "verify", "onnx-coverage", "replay", "replace", "node"];
/// Where the errors of the command line point.
const HELP: &str = "`dyne --help` lists the commands and their options";

/// What a split is, unless a conversion is asked for (30.1 of the instructions), as `dyne --help` says it.
const EXACT: &str = "
Without --ai-mode, or with --ai-mode exact, dyne partition is model parallelism: one model is split without
changing its content and run on several devices; Dyne guarantees that the result equals the run on one device.
Training with --train-guarantee deterministic does not give that guarantee, nor does --mode realtime; operators
run by ONNX Runtime agree within a tolerance. The plan states what holds.

--mode says how the devices run, and not how the model is split. --mode exact, the default, is the
synchronous mode: a device waits until its neighbours' values are there. --mode realtime is the realtime mode:
no device waits, and each goes on with the last values that arrived.

--verify-single compares a run with the same model on one device. Both use the same arithmetic of Dyne, so it does
not notice a mistake that both make, such as sums added in another order.
In dyne train of an ONNX model the training goes on with one computation that counts what the parts would send;
--verify-single also takes every step with every part by itself and compares the two.
";

/// What a script reads from the end of `dyne replay`.
const REPLAY_STATUS: &str = "
dyne replay ends with status 0 if the states are equal and 1 if they differ (or for an error). With
--old-record, which replays a record of version 1, a replay that shows no difference ends with status 3: such
a record does not hold all that the parts received, so whether its steps were computed right is not known.
";

/// [`USAGE`] for reading: every command on lines of its own, no line wider than 110 characters where the options
/// allow, and the options of the conversion after them.
pub fn help_text() -> String {
    folded(USAGE) + EXACT + REPLAY_STATUS + "\nWith --ai-mode structure-native, dyne partition also takes:\n        " + &folded(crate::sn::command::USAGE)
}

fn folded(usage: &str) -> String {
    let mut commands = vec![String::new()];
    let mut depth = 0i32;
    let words: Vec<&str> = usage.split(' ').collect();
    for w in &words {
        if *w == "|" && depth == 0 {
            commands.push("dyne".to_string());
            continue;
        }
        depth += w.matches(['[', '(']).count() as i32 - w.matches([']', ')']).count() as i32;
        let line = commands.last_mut().expect("one at least");
        let width = line.rsplit('\n').next().map_or(0, |l| l.chars().count());
        if width + 1 + w.chars().count() > 110 {
            *line += "\n       ";
        }
        if !line.is_empty() {
            line.push(' ');
        }
        *line += w;
    }
    commands.join("\n") + "\n"
}

/// ` (did you mean X?)` for the known word nearest to `given`, if one is near enough to be a slip of the hand.
fn nearest<'a>(given: &str, known: impl Iterator<Item = &'a str>) -> String {
    let distance = |a: &str, b: &str| {
        let b: Vec<char> = b.chars().collect();
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.chars().enumerate() {
            let mut diagonal = row[0];
            row[0] = i + 1;
            for (j, y) in b.iter().enumerate() {
                let next = (diagonal + usize::from(x != *y)).min(row[j] + 1).min(row[j + 1] + 1);
                diagonal = std::mem::replace(&mut row[j + 1], next);
            }
        }
        row[b.len()]
    };
    let best = known.map(|k| (distance(given, k), k)).min();
    best.filter(|&(d, k)| d <= 2 && d < k.len() / 2).map_or(String::new(), |(_, k)| format!(" (did you mean {k}?)"))
}

fn read_text(path: &Path) -> Result<String, SplitError> {
    std::fs::read_to_string(path).map_err(|e| SplitError::io(path, &e))
}

pub(crate) fn load_network(bytes: &[u8], place: &str) -> Result<std::boxed::Box<mlp_core::Mlp>, SplitError> {
    if bytes.len() > mlp_core::LOAD_CAP {
        return Err(SplitError::bad_input(place, format!("{} bytes, more than mlp-core loads ({})", bytes.len(), mlp_core::LOAD_CAP)));
    }
    let mut m = std::boxed::Box::new(mlp_core::new_mlp());
    m.load_buf_mut()[..bytes.len()].copy_from_slice(bytes);
    let code = m.model_load(bytes.len());
    if code != mlp_core::LOAD_OK {
        return Err(SplitError::bad_input(place, format!("not a .dynm model mlp-core loads (code {code})")));
    }
    Ok(m)
}

fn dense_of(bytes: &[u8], place: &str) -> Result<crate::dense::Network, SplitError> {
    crate::dense::Network::from_mlp(&*load_network(bytes, place)?)
}

/// `graph` with its blocks written out as single couplings, with the weights of the network `model` (the bytes
/// of a `.dynm` file). The matcher and the run work on this; the plan records the hash of `graph` as given.
fn expanded(graph: &CouplingGraph, model: Option<&[u8]>) -> Result<CouplingGraph, SplitError> {
    if graph.blocks().is_empty() {
        return Ok(graph.clone());
    }
    let Some(bytes) = model else {
        return Err(SplitError::bad_input("graph.dcg", "its couplings are blocks of weights, and there is no model.dynm to read the weights from"));
    };
    let net = dense_of(bytes, "model.dynm")?;
    crate::blocks::expand(graph, &|block, row, col| net.weight(block, row as usize, col as usize))
}

impl Input {
    /// Reads an input file; its kind is its extension (see the module's description).
    pub fn read(path: &Path) -> Result<Input, SplitError> {
        let place = path.display().to_string();
        match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
            "toml" => {
                let text = read_text(path)?;
                // read_file also loads the voxel file of the shape, when the problem names one
                let file = crate::problem_file::read_file(path).map_err(SplitError::from)?;
                Ok(Input::Problem { file, text })
            }
            "dynm" => {
                let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
                load_network(&bytes, &place)?;
                Ok(Input::Network { bytes })
            }
            "xml" => Ok(Input::Body { xml: read_text(path)? }),
            "dcg" => Ok(Input::Graph { graph: crate::dcg::read_file(path).map_err(SplitError::from)? }),
            // a chain of dense layers is read in a stream; every other model as a graph of operators
            "onnx" => match crate::dense_stream::DenseStream::from_onnx_file(path) {
                Ok(net) => Ok(Input::Onnx { path: path.to_path_buf(), net }),
                Err(_) => Input::read_onnx(path, &[]),
            },
            other => Err(SplitError::bad_input(place, format!("an input ends in .toml (a problem), .dynm (a network), .xml (a joint tree) or .dcg (a coupling graph), not {other:?}"))),
        }
    }

    /// Reads an ONNX model as a graph of operators. `shapes` fixes open input dimensions: `(input name, shape)`;
    /// an empty name stands for the model's first input (the bare form of `--input-shape`).
    ///
    /// `E_UNSUPPORTED_OP` lists every operator outside Dyne's table, `E_DYNAMIC_SHAPE` names an input whose shape
    /// is still open; the other errors are [`crate::opgraph::OpGraph::from_onnx_file`]'s. Weights the model keeps
    /// in separate files are read from the model's directory.
    pub fn read_onnx(path: &Path, shapes: &[(String, Vec<usize>)]) -> Result<Input, SplitError> {
        Input::read_onnx_with(path, shapes, &[])
    }

    /// [`Input::read_onnx`] for a model with parts that another runtime runs: `blocks` are those parts
    /// ([`crate::fallback::find_file`] of the same file).
    pub fn read_onnx_with(path: &Path, shapes: &[(String, Vec<usize>)], blocks: &[crate::fallback::FallbackBlock]) -> Result<Input, SplitError> {
        let read = |shapes: &[(String, Vec<usize>)]| {
            let borrowed: Vec<(&str, &[usize])> = shapes.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
            crate::opgraph::OpGraph::from_onnx_file_with_fallback(path, &borrowed, blocks)
        };
        let mut shapes = shapes.to_vec();
        let graph = loop {
            match read(&shapes) {
                Ok(g) => break g,
                // a shape given without a name is for the input the model leaves open
                Err(e) if e.code == crate::error::ErrorCode::DynamicShape && shapes.iter().any(|(n, _)| n.is_empty()) => {
                    let Some(Json::Str(name)) = e.details.get("input").cloned() else { return Err(e) };
                    if name.is_empty() {
                        return Err(e);
                    }
                    let unnamed = shapes.iter().position(|(n, _)| n.is_empty()).expect("just checked");
                    shapes[unnamed].0 = name;
                }
                Err(e) => return Err(e),
            }
        };
        // a shape given without a name was taken for the model's first input: record it under that input's name
        let first = graph.inputs.first().map(|&v| graph.values[v].name.clone()).unwrap_or_default();
        for shape in shapes.iter_mut().filter(|(n, _)| n.is_empty()) {
            shape.0 = first.clone();
        }
        shapes.retain(|(n, _)| !n.is_empty());
        Ok(Input::Operators { path: path.to_path_buf(), shapes, graph: std::boxed::Box::new(graph), grain: GrainSetting::Auto, made: Default::default() })
    }

    /// `dyne analyze`: the input's coupling graph.
    pub fn graph(&self) -> Result<CouplingGraph, SplitError> {
        match self {
            Input::Problem { file, .. } => Ok(file.graph().map_err(SplitError::from)?.graph),
            // couplings as blocks, one per layer, the weights by their SHA-256 (the form of large models)
            Input::Network { bytes } => crate::blocks::dense_graph(&dense_of(bytes, "model")?, Rational::ONE),
            Input::Body { xml } => crate::entries::mjcf(xml, &BodyCosts::default()).map_err(SplitError::from),
            Input::Graph { graph } => Ok(graph.clone()),
            Input::Operators { .. } => Ok(self.coupling()?.expect("an operator graph").graph.clone()),
            Input::Onnx { net, .. } => Ok(std::sync::Arc::unwrap_or_clone(net.analyse(Rational::ONE, &crate::dense_stream::Limits::default())?.graph)),
        }
    }

    /// For a model read as a graph of operators: its coupling graph for one inference at the first grain a split
    /// tries. `None` for another input.
    fn coupling(&self) -> Result<Option<std::sync::Arc<crate::opcoupling::OpCoupling>>, SplitError> {
        let Input::Operators { graph, grain, made, .. } = self else { return Ok(None) };
        made.coupling(graph, crate::opgrain::candidates(graph, *grain)?[0], None).map(Some)
    }
}

/// The unit of every point of a model of operators as `part` split it; `None` when unit `p` is point `p`, and for
/// another input.
fn unit_of_point(part: &Partitioned) -> Option<&RunList<u64>> {
    // unit `p` is point `p` for every one only when every run is one point
    part.operators.as_ref().map(|c| &c.unit_of_point).filter(|u| u.runs().enumerate().any(|(k, (&unit, n))| n != 1 || unit != k as u64))
}

/// The part of every point of a model of operators under a split of it.
pub(crate) fn part_of_points(part: &Partitioned) -> Result<RunList<usize>, SplitError> {
    let c = part.operators.as_ref().ok_or_else(|| SplitError::bad_input("input", "only a model read as a graph of operators has points"))?;
    c.device_of_point(&part.plan.part_of_units(c.graph.len())?)
}

/// `input` with the grain a split of it over `devices` takes, so that the splits made for other devices (the
/// fallback plans) have the same units, and that split. Any input but a model of operators that decides by itself is
/// left as it is, without a split.
pub(crate) fn with_fixed_grain(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings) -> Result<(Input, Option<Partitioned>), SplitError> {
    let mut input = input.clone();
    let mut first = None;
    if let Input::Operators { graph, grain, made, .. } = &input {
        let all = crate::opgrain::candidates(graph, *grain)?;
        if all.len() > 1 {
            let part = partition_alone(&input, devices, settings)?;
            let training = settings.training()?;
            for g in all {
                if part.operators.as_ref().is_some_and(|c| made.has(g, training, c)) {
                    let fixed = match g {
                        Grain::Element => GrainSetting::Element,
                        Grain::Along { axis } => GrainSetting::Along(axis),
                    };
                    if let Input::Operators { grain, .. } = &mut input {
                        *grain = fixed;
                    }
                    break;
                }
            }
            first = Some(part);
        }
    }
    Ok((input, first))
}

/// The number format of an operator graph as a device map names it.
fn dtype_of(g: &crate::opgraph::OpGraph) -> crate::device_map::Numeric {
    match g.format {
        crate::num::Format::F32 => crate::device_map::Numeric::F32,
        crate::num::Format::F64 => crate::device_map::Numeric::F64,
    }
}

/// The text of `model.shapes` in an output directory: one line `name=d,d,...` per input shape that was fixed.
fn shapes_text(shapes: &[(String, Vec<usize>)]) -> String {
    shapes.iter().map(|(n, d)| format!("{n}={}\n", d.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))).collect()
}

fn shapes_of(text: &str) -> Result<Vec<(String, Vec<usize>)>, SplitError> {
    text.lines()
        .map(|line| {
            let (name, dims) = line.rsplit_once('=').ok_or_else(|| SplitError::bad_input("model.shapes", format!("name=d,d,..., not {line:?}")))?;
            let dims: Option<Vec<usize>> = dims.split(',').map(|d| d.parse().ok()).collect();
            Ok((name.to_string(), dims.ok_or_else(|| SplitError::bad_input("model.shapes", format!("name=d,d,..., not {line:?}")))?))
        })
        .collect()
}

/// `dyne analyze <input> -o graph.dcg`: writes the input's coupling graph and returns it.
pub fn analyze(input: &Path, out: &Path) -> Result<CouplingGraph, SplitError> {
    analyze_input(&Input::read(input)?, out)
}

/// [`analyze`] of an input that was read, for example with the settings `--grain` and `--input-shape`
/// ([`PartitionSettings::read_input`]).
pub fn analyze_input(input: &Input, out: &Path) -> Result<CouplingGraph, SplitError> {
    let graph = input.graph()?;
    crate::error::write_file_atomic(out, crate::dcg::to_text(&graph).as_bytes())?;
    Ok(graph)
}

/// The settings of `dyne partition` besides the input and the device map.
#[derive(Clone, Debug, PartialEq)]
pub struct PartitionSettings {
    /// `exact` or `realtime` (the same as the matcher's setting `mode`).
    pub mode: String,
    /// `exact` or `structure-native` (the latter is carried out by [`crate::sn::command`]).
    pub ai_mode: String,
    pub matcher: Settings,
    /// `infer` or `train` (`--task`).
    pub task: String,
    /// `bit_exact` or `deterministic` (`--train-guarantee`); only with `task = train`.
    pub train_guarantee: Option<String>,
    /// With `task = train`: the samples of one step (`--batch`, 1 by default) and `sgd`, `momentum` or `adam`
    /// (`--optimizer`, `sgd` by default): they decide the memory a device needs for training.
    pub batch: u64,
    pub optimizer: String,
    /// With `task = train`, for a model of operators: in how many segments (2 or more) a training step computes values again
    /// instead of keeping them for the backward pass (`--recompute`): the same bits with less memory and more work
    /// ([`crate::optrain::schedule`]). 0, the default: every value is kept.
    pub recompute: usize,
    /// With `task = train`, for a model of operators: the file with the names of the stored tensors that are trained
    /// (`--parameters`); applied when the input is read ([`crate::opgraph::OpGraph::train_only`]). `None`: all of them.
    pub parameters: Option<PathBuf>,
    /// Go on when a field's stability cannot be verified (`--allow-unverified`).
    pub allow_unverified: bool,
    /// Let a first split leave out units that no device can take (`--allow-suspended`).
    pub allow_suspended: bool,
    /// `auto` or `forbid` (`--fallback`): whether an ONNX operator Dyne has no implementation of may be handed to
    /// ONNX Runtime ([`crate::fallback`]); `forbid` stops with `E_UNSUPPORTED_OP` listing every such operator.
    pub fallback: String,
    /// The dimensions of an ONNX model's first input (`--input-shape` in its bare form `N,N,...`).
    pub input_shape: Option<Vec<u64>>,
    /// The shapes of an ONNX model's inputs by name (`--input-shape NAME=N,N,...`, as often as needed).
    pub input_shapes: Vec<(String, Vec<u64>)>,
    /// What a unit of an ONNX model of operators is (`--grain`): applied when the input is read.
    pub grain: GrainSetting,
    /// A network whose output becomes its next input (`--recurrent`): the split is made only if the network's
    /// gain is certified to be below 1, or with `allow_unverified` ([`crate::sn::stability`]).
    pub recurrent: bool,
    /// For a problem solved by iteration (`poisson`): the residual, relative to the right-hand side, at which the
    /// solve ends (`--set solve_tolerance`; by default 1/1000000, or 1/10000 when all parts compute in f32), and the most exchanges it may take
    /// (`--set solve_max_exchanges`; by default 10000, or more where the problem needs it: [`crate::plan::rounds_allowed`]). The plan records both in its entry `solver` and the run reads them there.
    pub solve_tolerance: Option<Rational>,
    pub solve_max_exchanges: Option<u64>,
    /// The same: the rounds of one step the plan's load, deadline, power and traffic are counted for (`--set
    /// solve_rounds`); `None`: one, and the plan says so.
    pub solve_rounds: Option<u64>,
    /// For a problem computed by its own solvers: a global model that balances what the parts exchange, every so many
    /// steps (`--convert-mode solvers`, `--set balance_every`; [`crate::balance`]). `None`: none.
    pub balance_every: Option<u64>,
    /// For a dense network (`--set prune_zero_weights=true`): a weight of exactly zero gives no coupling, and no run
    /// reads the value it would multiply. The plan says so ([`crate::entries::PRUNED_NOTE`]) and the run goes by it.
    pub prune_zero_weights: bool,
    /// For a problem: the format every device computes in, whatever its own (`--set compute_format=f32`), so that
    /// devices of different formats take part in one exact split, whose bits are those of one device in that format.
    /// `None`: every device computes in its own.
    pub compute_format: Option<Numeric>,
    /// Realtime mode: the criterion for the relative L2 difference from one device (`--set tolerance`, REQ-EX-2);
    /// `None`: 1/100000, or 1/1000 when a part computes in fixed point. The plan records it.
    pub tolerance: Option<Rational>,
    /// The built solver for microcontrollers (the bytes of `--actor FILE`); `None`: the one in this library
    /// ([`crate::part_module::solver`]).
    pub actor: Option<Vec<u8>>,
    /// The settings of self-healing (`--recovery` and its companions, [`crate::heal_cmd::heal_of`]): the split
    /// prepares for the loss of every device, and a device whose loss leaves no plan is `E_NO_FALLBACK`. `None`:
    /// nobody asked for it, and [`PartitionSettings::fallback_plans`] decides.
    pub heal: Option<crate::heal::HealSettings>,
    /// Without [`PartitionSettings::heal`]: whether plans for the loss of every device are made (`--fallback-plans
    /// always` or `never`). `None`: for up to [`crate::heal_cmd::ALWAYS_UP_TO`] devices. Nothing is saved then, and a
    /// device whose loss leaves no plan is the warning `W_NO_FALLBACK`.
    pub fallback_plans: Option<bool>,
    /// The keys given with [`PartitionSettings::set`], to refuse a repeat. Public so that a caller in another crate
    /// can write `PartitionSettings { mode: ..., ..Default::default() }`; leave it empty.
    pub given: Vec<String>,
}

impl Default for PartitionSettings {
    fn default() -> Self {
        PartitionSettings {
            mode: "exact".to_string(),
            ai_mode: "exact".to_string(),
            matcher: Settings::default(),
            task: "infer".to_string(),
            train_guarantee: None,
            batch: 1,
            optimizer: "sgd".to_string(),
            recompute: 0,
            parameters: None,
            allow_unverified: false,
            allow_suspended: false,
            fallback: "auto".to_string(),
            input_shape: None,
            input_shapes: Vec::new(),
            grain: GrainSetting::Auto,
            recurrent: false,
            solve_tolerance: None,
            solve_max_exchanges: None,
            solve_rounds: None,
            balance_every: None,
            prune_zero_weights: false,
            compute_format: None,
            tolerance: None,
            actor: None,
            heal: None,
            fallback_plans: None,
            given: Vec::new(),
        }
    }
}

impl PartitionSettings {
    /// Reads the input of `dyne partition`: [`Input::read`], with the settings' input shapes for an ONNX model.
    pub fn read_input(&self, path: &Path) -> Result<Input, SplitError> {
        self.read_input_on(path, None)
    }

    /// [`PartitionSettings::read_input`] for a split over `devices`: a model with operators for another runtime
    /// is refused with that reason when no device has the runtime ([`crate::fallback::require_file_on`]).
    pub fn read_input_on(&self, path: &Path, devices: Option<&DeviceMapInput>) -> Result<Input, SplitError> {
        let mut input = self.read_any(path, devices)?;
        self.choose_parameters(&mut input)?;
        match &mut input {
            Input::Operators { grain, .. } => *grain = self.grain,
            _ => self.grain_applies(&input)?,
        }
        Ok(input)
    }

    /// `E_BAD_INPUT` for a setting of training steps on a split for inference, which has no use for it.
    fn training_applies(&self) -> Result<(), SplitError> {
        let plain = PartitionSettings::default();
        let unused = |name: &str, value: String| SplitError::bad_input(name, format!("{value} is given, and the task is {}: it applies to --task train", self.task));
        if self.task != "train" && self.batch != plain.batch {
            return Err(unused("--batch", self.batch.to_string()));
        }
        if self.task != "train" && self.optimizer != plain.optimizer {
            return Err(unused("--optimizer", self.optimizer.clone()));
        }
        if self.task != "train" && self.recompute != plain.recompute {
            return Err(unused("--recompute", self.recompute.to_string()));
        }
        if let (true, Some(file)) = (self.task != "train", &self.parameters) {
            return Err(unused("--parameters", file.display().to_string()));
        }
        Ok(())
    }

    /// Trains what the settings' list names, if there is one.
    fn choose_parameters(&self, input: &mut Input) -> Result<(), SplitError> {
        if let (Some(file), Input::Operators { graph, .. }) = (&self.parameters, input) {
            let names = parameters_of(file)?;
            graph.train_only(&names).map_err(|e| {
                // the line of the name the error quotes
                let line = read_text(file).ok().and_then(|text| text.lines().enumerate().filter(|(_, l)| !l.is_empty() && e.message.contains(&format!("{l:?}"))).last().map(|x| x.0));
                let place = line.map_or(file.display().to_string(), |l| format!("{}, line {}", file.display(), l + 1));
                SplitError::bad_input(place, e.message.trim_start_matches("bad input at list of parameters: "))
            })?;
        }
        Ok(())
    }

    /// `--grain` is for a model read as a graph of operators; given for another input it would be ignored.
    fn grain_applies(&self, input: &Input) -> Result<(), SplitError> {
        match input {
            Input::Operators { grain, .. } if self.grain == GrainSetting::Auto || self.grain == *grain => Ok(()),
            Input::Operators { .. } => Err(SplitError::bad_input("--grain", "the input was read with another grain: read it with these settings")),
            _ if self.grain == GrainSetting::Auto => Ok(()),
            _ => Err(SplitError::bad_input("--grain", "this input is not a model read as a graph of operators; its units are given by its form")),
        }
    }

    fn read_any(&self, path: &Path, devices: Option<&DeviceMapInput>) -> Result<Input, SplitError> {
        if path.extension().and_then(|e| e.to_str()) != Some("onnx") {
            if self.input_shape.is_some() || !self.input_shapes.is_empty() {
                return Err(SplitError::bad_input("--input-shape", "it is for an ONNX model; this input states its own shape"));
            }
            return Input::read(path);
        }
        let usizes = |d: &[u64]| d.iter().map(|&x| x as usize).collect::<Vec<usize>>();
        let mut shapes: Vec<(String, Vec<usize>)> = self.input_shapes.iter().map(|(n, d)| (n.clone(), usizes(d))).collect();
        if let Some(d) = &self.input_shape {
            shapes.push((String::new(), usizes(d)));
        }
        let policy = crate::fallback::Policy::from_name(&self.fallback).ok_or_else(|| SplitError::bad_input("--fallback", format!("auto or forbid, not {:?}", self.fallback)))?;
        // a chain of dense layers is read in a stream (inference); every other model, and every model that is to
        // be trained, as a graph of operators
        if self.task != "train" {
            if let Ok(net) = crate::dense_stream::DenseStream::from_onnx_file(path) {
                return Ok(Input::Onnx { path: path.to_path_buf(), net });
            }
        }
        match Input::read_onnx(path, &shapes) {
            // An operator Dyne has no implementation of. With `forbid`, and for training, that is the answer: every
            // such operator is listed. With `auto` the operators are handed to another runtime as blocks, each one
            // unit of the graph (fallback::require says whether they can, and stops with its own reason if not).
            Err(e) if e.code == crate::error::ErrorCode::UnsupportedOp && self.fallback == "auto" && self.task != "train" => {
                let blocks = match devices {
                    Some(d) => crate::fallback::require_file_on(path, policy, false, &d.resource()?.graph())?,
                    None => crate::fallback::require_file(path, policy, false)?,
                };
                Input::read_onnx_with(path, &shapes, &blocks)
            }
            other => other,
        }
    }

    /// One setting by its name (the table in the module's description), as `--set KEY=VALUE` gives it.
    /// `E_BAD_INPUT` for a name that is not a setting, a value that is not one of the setting's, or a repeat.
    pub fn set(&mut self, key: &str, value: &str) -> Result<(), SplitError> {
        let place = format!("--set {key}");
        if self.given.iter().any(|k| k == key) {
            return Err(SplitError::bad_input(place, "given twice"));
        }
        match key {
            "solve_tolerance" => {
                let t = Rational::parse(value).filter(|t| !t.is_zero() && *t < Rational::ONE);
                self.solve_tolerance = Some(t.ok_or_else(|| SplitError::bad_input(place, format!("a number above 0 and below 1, such as 1e-8 or 1/1000, not {value:?}")))?);
            }
            "tolerance" => {
                let t = Rational::parse(value).filter(|t| !t.is_zero() && *t < Rational::ONE);
                self.tolerance = Some(t.ok_or_else(|| SplitError::bad_input(place, format!("a number above 0 and below 1, such as 1e-4 or 1/10000, not {value:?}")))?);
            }
            "solve_max_exchanges" => {
                let n = value.parse::<u64>().ok().filter(|&n| n > 0);
                self.solve_max_exchanges = Some(n.ok_or_else(|| SplitError::bad_input(place, format!("a whole number above 0, not {value:?}")))?);
            }
            "compute_format" => {
                self.compute_format = Some(Numeric::from_name(value).filter(|f| *f == Numeric::F32).ok_or_else(|| SplitError::bad_input(place, format!("f32, not {value:?}")))?);
            }
            "solve_rounds" => {
                let n = value.parse::<u64>().ok().filter(|&n| n > 0);
                self.solve_rounds = Some(n.ok_or_else(|| SplitError::bad_input(place, format!("a whole number above 0, not {value:?}")))?);
            }
            "balance_every" => {
                let n = value.parse::<u64>().ok().filter(|&n| n > 0);
                self.balance_every = Some(n.ok_or_else(|| SplitError::bad_input(place, format!("a whole number above 0, not {value:?}")))?);
            }
            "prune_zero_weights" => {
                self.prune_zero_weights = match value {
                    "true" => true,
                    "false" => false,
                    _ => return Err(SplitError::bad_input(place, format!("true or false, not {value:?}"))),
                }
            }
            // every other setting is the matcher's
            _ => self.matcher.set(key, value)?,
        }
        self.given.push(key.to_string());
        Ok(())
    }

    /// The settings of an iterative solve that were given.
    fn solve_text(&self) -> Option<String> {
        let mut text = String::new();
        if let Some(t) = self.solve_tolerance {
            text += &format!("solve_tolerance={}\n", t.text());
        }
        if let Some(n) = self.solve_max_exchanges {
            text += &format!("solve_max_exchanges={n}\n");
        }
        if let Some(n) = self.solve_rounds {
            text += &format!("solve_rounds={n}\n");
        }
        (!text.is_empty()).then_some(text)
    }

    /// The settings that are not the matcher's, one `KEY=VALUE` line each; `None` when none is given. The matcher's
    /// hash of the settings does not contain them: the plan's `config_sha256` is the hash of that hash and this
    /// text, and [`crate::verify_rules::SETTINGS_FILE`] keeps it.
    pub(crate) fn beyond_the_matchers(&self) -> Option<String> {
        let mut text = self.solve_text().unwrap_or_default();
        if let Some(t) = self.tolerance {
            text += &format!("tolerance={}\n", t.text());
        }
        if let Some(n) = self.balance_every {
            text += &format!("balance_every={n}\n");
        }
        if self.prune_zero_weights {
            text += "prune_zero_weights=true\n";
        }
        if let Some(f) = self.compute_format {
            text += &format!("compute_format={}\n", f.name());
        }
        (!text.is_empty()).then_some(text)
    }

    /// What the plan of a split with these settings is built with.
    pub(crate) fn plan_options(&self, solver: &str) -> PlanOptions {
        PlanOptions {
            solver: solver.to_string(),
            allow_unverified: self.allow_unverified,
            task: self.task.clone(),
            train_guarantee: self.train_guarantee.clone(),
            realtime_tolerance: self.tolerance,
            stability: if solver == "neural" { crate::plan::Stability::of_network(&self.task) } else { Default::default() },
            ..PlanOptions::default()
        }
    }

    /// [`Self::plan_options`] for a problem file.
    pub(crate) fn problem_options(&self, file: &ProblemFile) -> Result<PlanOptions, SplitError> {
        // what a run on fixed-point devices will do, for the bound the plan records (it is written only when a
        // part's device has a fixed-point format): the file's steps, one product per face and one for the unit
        // itself, and the largest magnitude of an initial value
        let fixed_point_run = crate::fixed_run::assumed_magnitude(file)?.map(|magnitude| (file.steps, 2 * file.instance.grid.len() as u64 + 1, magnitude));
        let mut plan_options = PlanOptions { fixed_point_run, ..self.plan_options("classical") };
        plan_options.values_in_device_format = true;
        plan_options.model_dtype = self.compute_format;
        plan_options.modules = crate::part_module::sizes_for(file, self.actor.as_deref())?;
        plan_options.fixed_point_modules = file.kind == "heat";
        plan_options.condition_bound = (file.kind == "poisson" && file.instance.boundary == crate::template::Boundary::Fixed).then(|| crate::solvers::poisson_condition(&file.instance.grid)).flatten();
        if let Some(t) = self.solve_tolerance {
            plan_options.tolerance = crate::matching::ratio(t.num(), t.den());
            plan_options.single_tolerance = plan_options.tolerance;
        }
        if let Some(n) = self.solve_max_exchanges {
            plan_options.max_exchanges = n;
        }
        plan_options.rounds_from_condition = self.solve_max_exchanges.is_none();
        plan_options.solve_rounds = self.solve_rounds;
        plan_options.gathering = self.balance_every.map(|every| balance_of(file, every)).transpose()?;
        if !file.velocity_schedule.entries.is_empty() && file.instance.solid.is_none() {
            plan_options.next_to = crate::flow_run::next_to(&file.instance);
        }
        let most = match plan_options.condition_bound.filter(|_| plan_options.rounds_from_condition) {
            Some(k) => crate::plan::rounds_allowed(plan_options.max_exchanges, k, plan_options.tolerance),
            None => plan_options.max_exchanges,
        };
        if let Some(n) = self.solve_rounds.filter(|&n| n > most) {
            return Err(SplitError::bad_input("--set solve_rounds", format!("{n} rounds are more than the solve may take ({most}, solve_max_exchanges)")));
        }
        Ok(plan_options)
    }

    /// The training step a split for training is counted for.
    fn training(&self) -> Result<Option<crate::opgrain::Training>, SplitError> {
        (self.task == "train").then(|| Ok(crate::opgrain::Training { optimizer: self.optimizer()?, recompute: self.recompute, guarantee: self.train_guarantee.as_deref().and_then(crate::train::TrainGuarantee::from_name).unwrap_or(crate::train::TrainGuarantee::BitExact) })).transpose()
    }

    /// `--recompute` and `--parameters` are for a model of operators only.
    fn recompute_applies(&self) -> Result<(), SplitError> {
        if self.recompute != 0 {
            return Err(SplitError::bad_input("--recompute", "it is for an ONNX model read as a graph of operators: the training step of a .dynm network keeps its values"));
        }
        if self.parameters.is_some() {
            return Err(SplitError::bad_input("--parameters", "it is for an ONNX model: every weight of a .dynm network is trained"));
        }
        Ok(())
    }

    /// The optimizer of `--optimizer`.
    fn optimizer(&self) -> Result<crate::train::Optimizer, SplitError> {
        match self.optimizer.as_str() {
            "sgd" => Ok(crate::train::Optimizer::Sgd),
            "momentum" => Ok(crate::train::Optimizer::Momentum),
            "adam" => Ok(crate::train::Optimizer::Adam),
            other => Err(SplitError::bad_input("--optimizer", format!("sgd, momentum or adam, not {other:?}"))),
        }
    }

    /// What is read but not implemented: stops instead of giving a plan that ignores it.
    fn refuse_unimplemented(&self, realtime: bool) -> Result<(), SplitError> {
        match self.task.as_str() {
            "infer" => {
                if let Some(g) = &self.train_guarantee {
                    return Err(SplitError::bad_input("--train-guarantee", format!("{g:?} is given, and the task is infer: it applies to --task train")));
                }
            }
            "train" => {
                if let Some(other) = self.train_guarantee.as_deref().filter(|g| crate::train::TrainGuarantee::from_name(g).is_none()) {
                    return Err(SplitError::bad_input("--train-guarantee", format!("bit_exact or deterministic, not {other:?}")));
                }
                self.optimizer()?;
                if self.batch == 0 {
                    return Err(SplitError::bad_input("--batch", "a batch has at least one sample"));
                }
                if self.recompute == 1 {
                    return Err(SplitError::bad_input("--recompute", "with one segment nothing is computed again: give 2 or more, or 0 for none"));
                }
            }
            other => return Err(SplitError::bad_input("--task", format!("infer or train, not {other:?}"))),
        }
        // the deadline is used in realtime mode only; given for the synchronous mode it would be ignored, so it is refused
        if self.matcher.deadline_s.is_some() && !realtime {
            return Err(SplitError::mode_unsupported("setting deadline_s", "the deadline is the realtime mode's setting (--mode realtime); the synchronous mode (`exact`) has no use for it"));
        }
        Ok(())
    }
}

/// `dyne partition`, without writing anything: the input matched against the device map, and its plan.
///
/// In the mode `realtime` the matcher takes, among the splits that keep every cut edge slow against the network's
/// latency, every part within its deadline and the traffic within the networks, the one with the smallest
/// estimated error of cutting ([`crate::matching::Mode::Realtime`]); the plan then says `mode: realtime` and its
/// equivalence is a tolerance. `E_MODE_UNSUPPORTED` for `structure-native` (a conversion gives another kind of
/// result: [`crate::sn::command::partition`]); `E_BAD_INPUT` for another word.
///
/// With `recurrent` the stability of applying the network again and again is decided first and recorded in
/// `guarantees.stability`; `E_STABILITY_UNVERIFIED` when it cannot be verified and that is not allowed.
///
/// The result is the whole of what the command `dyne partition` writes: its plan also names the plans for the loss of
/// each device ([`PartitionSettings::heal`], [`PartitionSettings::fallback_plans`]), whose files are in
/// [`Partitioned::fallback_files`]. [`partition_alone`] makes the split without them.
pub fn partition(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings) -> Result<Partitioned, SplitError> {
    let mut files = Vec::new();
    let mut part = crate::heal_cmd::partition_into(input, devices, settings, crate::heal::Files { without_demand: false, take: &mut |name, bytes| {
        files.push((name, bytes));
        Ok(())
    } })?;
    files.extend(crate::heal_cmd::kept_files(settings, devices.map.devices.len()));
    part.fallback_files = files;
    Ok(part)
}

/// The split of [`partition`] alone: no plans for the loss of a device, and nothing in the plan about them. The runs
/// under self-healing make their splits with it.
pub fn partition_alone(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings) -> Result<Partitioned, SplitError> {
    settings.grain_applies(input)?;
    settings.training_applies()?;
    let stability = if settings.recurrent { Some(recurrent_stability(input, settings.allow_unverified)?) } else { None };
    let mut part = partition_once(input, devices, settings)?;
    if let Some(s) = stability {
        part.plan.guarantees.stability = s;
    }
    if let Some(text) = settings.beyond_the_matchers() {
        part.plan.input.config_sha256 = sha256_hex(format!("{}\n{text}", part.plan.input.config_sha256).as_bytes());
    }
    if let Input::Problem { file, .. } = input {
        // parts on microcontrollers: a module each in place of a description (REQ-MAP-3)
        crate::part_module::add_modules(&mut part, file, settings.actor.as_deref())?;
    }
    Ok(part)
}

/// The stability of a network whose output is its next input: the certified bound of its gain
/// ([`crate::sn::stability::gain`]), which holds for a chain of dense layers.
fn recurrent_stability(input: &Input, allow_unverified: bool) -> Result<crate::plan::Stability, SplitError> {
    let place = "--recurrent";
    let net = match input {
        Input::Network { bytes } => Some(dense_of(bytes, "model")?),
        Input::Onnx { net, .. } => Some(net.to_network()?),
        // for training a dense chain is read as operators too
        Input::Operators { path, graph, .. } => {
            let shape = |ids: &[usize]| ids.iter().map(|&v| graph.values[v].dims.clone()).collect::<Vec<_>>();
            if shape(&graph.inputs) != shape(&graph.outputs) {
                return Err(SplitError::bad_input(place, "the outputs do not have the shapes of the inputs, so they cannot be the next inputs"));
            }
            crate::dense_stream::DenseStream::from_onnx_file(path).ok().map(|n| n.to_network()).transpose()?
        }
        _ => return Err(SplitError::bad_input(place, "an option for a network; this input is not one")),
    };
    if let Some((first, last)) = net.as_ref().and_then(|n| Some((n.layers.first()?, n.layers.last()?))) {
        if first.n_in != last.n_out {
            return Err(SplitError::bad_input(place, format!("the network has {} inputs and {} outputs: its output cannot be its next input", first.n_in, last.n_out)));
        }
    }
    let gain = match &net {
        Some(net) => crate::sn::stability::gain(net),
        None => Err("the model is not a chain of dense layers: the product of spectral norms does not bound a network with branches, attention or normalisation".to_string()),
    };
    let record = crate::sn::stability::record(&gain);
    crate::sn::stability::require(&record, allow_unverified)?;
    Ok(record)
}

fn partition_once(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings) -> Result<Partitioned, SplitError> {
    // the mode is the matcher's setting; `--mode realtime` and `--set mode=realtime` are the same thing
    let mut matcher = settings.matcher.clone();
    match settings.mode.as_str() {
        "exact" => {}
        "realtime" => matcher.mode = crate::matching::Mode::Realtime,
        other => return Err(SplitError::bad_input("--mode", format!("exact or realtime, not {other:?}"))),
    }
    let realtime = matcher.mode == crate::matching::Mode::Realtime;
    match settings.ai_mode.as_str() {
        "exact" => {}
        "structure-native" => {
            return Err(SplitError::mode_unsupported("structure-native", "this function splits a model as it is; the conversion is sn::command::partition (the command line calls it for --ai-mode structure-native)"))
        }
        other => return Err(SplitError::bad_input("--ai-mode", format!("exact or structure-native, not {other:?}"))),
    }
    settings.refuse_unimplemented(realtime)?;
    if settings.balance_every.is_some() && !matches!(input, Input::Problem { .. }) {
        return Err(SplitError::bad_input("--convert-mode", "solvers: it is for a problem file, whose parts compute with the equation's own solver"));
    }
    if settings.tolerance.is_some() && (!realtime || !matches!(input, Input::Problem { .. })) {
        return Err(SplitError::bad_input("--set tolerance", "it is the realtime mode's criterion for the difference from one device, for a problem file"));
    }
    if settings.compute_format.is_some() && !matches!(input, Input::Problem { .. }) {
        return Err(SplitError::bad_input("--set compute_format", "it is for a problem file, which computes in its devices' formats; this input has a format of its own"));
    }
    if settings.solve_text().is_some() && !matches!(input, Input::Problem { file, .. } if file.kind == "poisson") {
        return Err(SplitError::bad_input("--set", "solve_tolerance, solve_max_exchanges and solve_rounds are for a problem solved by iteration (poisson)"));
    }
    if settings.prune_zero_weights && (settings.task != "infer" || realtime || !matches!(input, Input::Network { .. } | Input::Onnx { .. })) {
        return Err(SplitError::mode_unsupported("--set prune_zero_weights", "zero weights are left out of a dense network (a .dynm file, or an ONNX model that is a chain of dense layers), for exact inference"));
    }
    let options = |solver: &str| settings.plan_options(solver);
    let with = |solver: &str| options(solver);
    if settings.task == "train" && realtime {
        return Err(SplitError::mode_unsupported("realtime", "a split for training is made in the synchronous mode (`exact`)"));
    }
    if let Input::Operators { graph, .. } = input {
        // an ONNX model as a graph of operators: its points, or groups of them, are the units; for training the
        // memory and the work of a training step are counted (optrain)
        let train = settings.task == "train";
        let training = settings.training()?;
        if train {
            crate::operator_train::check_batch(graph, settings.batch)?;
        }
        let Input::Operators { grain, made, .. } = input else { unreachable!("matched above") };
        let mut tried: Vec<(Grain, SplitError)> = Vec::new();
        // a split that is out of balance because a network carries no more (real-time mode): other units may do better
        let mut narrow: Option<(Grain, Partitioned)> = None;
        let candidates = crate::opgrain::candidates(graph, *grain)?;
        if candidates.len() > 1 && crate::opgrain::readings(graph) > crate::opgrain::SLOW_READINGS {
            // making the units of such a model takes minutes for each candidate: first what no units can change
            let supply = crate::matching::Supply::from_device_graph(&devices.resource()?.graph());
            let share = |bytes: u64| (bytes as u128 * matcher.memory_share.0 as u128 / matcher.memory_share.1.max(1) as u128) as u64;
            let taking = || supply.devices.iter().filter(|d| d.parts);
            crate::opgrain::weights_fit(graph, taking().fold(0u64, |sum, d| sum.saturating_add(share(d.memory_bytes))), taking().count())?;
        }
        for grain in candidates {
            let units = made.coupling(graph, grain, training)?;
            let mut notes = vec![crate::opgrain::note(graph, grain, &units)];
            if settings.recompute > 0 {
                let crate::optrain::Schedule { again, segments, .. } = crate::optrain::schedule(graph, settings.recompute);
                let asked = if segments == settings.recompute { String::new() } else { format!(" ({} were asked for, more than there is room for)", settings.recompute) };
                notes.push(format!("a training step computes values again in {segments} segments{asked} instead of keeping them: {} of {} operators are computed twice; memory and work are counted so", again.iter().filter(|&&a| a).count(), again.len()));
            }
            if train {
                notes.push(crate::operator_train::trained_note(graph));
                notes.push(crate::operator_train::ONE_COMPUTATION_NOTE.to_string());
            }
            for (g, e) in &tried {
                notes.push(format!("units along {} were tried before: {} ({})", crate::opgrain::name(*g), e.code.as_str(), e.message));
            }
            if let Some((g, _)) = &narrow {
                notes.push(format!("units along {} were tried before: with them the networks carry only a split out of balance", crate::opgrain::name(*g)));
            }
            let provenance = Provenance { notes, ..Provenance::default() };
            let plan_options = PlanOptions { model_dtype: Some(dtype_of(graph)), ..options("neural") };
            // parts of the model run by another runtime: each is one unit, placed where that runtime is, and the
            // plan names them (W_FALLBACK)
            let split = if graph.fallback.is_empty() {
                partition_graph(&units.graph, devices, &matcher, &provenance, &plan_options)
            } else {
                crate::fallback::partition(&units.graph, &units.fallback, devices, &matcher, &provenance, &plan_options).map(|(part, _)| part)
            };
            use crate::error::ErrorCode as E;
            match split {
                Ok(mut part) => {
                    if train {
                        // what a step will send forward and backward (REQ-AI-2)
                        let traffic = crate::train_traffic::both_directions(&units, &part.matching.part, part.plan.parts.len());
                        part.plan.set_training(&traffic)?;
                        part.plan.task = "train".to_string();
                        part.plan.guarantees.training = Some(settings.train_guarantee.clone().unwrap_or_else(|| "bit_exact".to_string()));
                    }
                    part.operators = Some(units);
                    if part.matching.objective.excess > 0 && crate::matching::bandwidth_in_the_way(&part.demand, &part.supply, &matcher, &part.matching.device) {
                        if narrow.as_ref().is_none_or(|(_, n)| part.matching.objective.excess < n.matching.objective.excess) {
                            narrow = Some((grain, part));
                        }
                        continue;
                    }
                    return Ok(part);
                }
                // what other units could change
                Err(e) if matches!(e.code, E::InfeasibleMemory | E::InfeasibleCompute | E::InfeasibleLatency | E::InfeasibleBandwidth | E::InfeasiblePower | E::ConstraintTooLarge) => tried.push((grain, e)),
                // (with a split at hand, other units that cannot be split are no reason to stop)
                Err(_) if narrow.is_some() => {}
                Err(e) => return Err(e),
            }
        }
        if let Some((_, part)) = narrow {
            return Ok(part);
        }
        let mut e = crate::opgrain::none_fits(tried);
        if let (Some(t), crate::error::ErrorCode::InfeasibleMemory) = (training, e.code) {
            crate::optrain::training_memory_in(graph, t.optimizer, t.recompute).add_to(&mut e, crate::operator_train::batch_of(graph));
        }
        return Err(e);
    }
    if settings.task == "train" {
        // counted for training (REQ-TASK-1): memory for gradients, optimizer state and kept activations, traffic
        // both ways, work forward and backward
        let Input::Network { bytes } = input else {
            return Err(SplitError::mode_unsupported("task train", "training is split for a network (a .dynm file); this input has no training step"));
        };
        settings.recompute_applies()?;
        let net = crate::dense::Network::from_mlp(&*load_network(bytes, "model")?)?;
        let guarantee = settings.train_guarantee.as_deref().and_then(crate::train::TrainGuarantee::from_name).unwrap_or(crate::train::TrainGuarantee::BitExact);
        let mut part = crate::train::partition_for_training_under(&net, devices, &matcher, Rational::ONE, settings.batch, settings.optimizer()?, guarantee)?;
        // what a step will send forward and backward (REQ-AI-2)
        part.plan.set_training(&crate::train::step_traffic(&net, &part.matching.part, settings.batch, guarantee))?;
        part.plan.task = "train".to_string();
        part.plan.guarantees.training = Some(guarantee.name().to_string());
        // the network's own data type wins over the devices' number formats, as for inference
        let dtype = net.numeric();
        for p in part.plan.parts.iter_mut() {
            p.target.1 = dtype.name();
        }
        return Ok(part);
    }
    match input {
        // the template's fields say the form their run exchanges in (flux for heat, wave and vibration), and the plan
        // is counted in it; `run` checks the plan's form before it runs
        Input::Problem { file, .. } => {
            let plan_options = settings.problem_options(file)?;
            let mut part = partition_instance(&file.template(), &file.instance, devices, &matcher, &plan_options)?;
            let bound = crate::fixed_run::plan_bound(file, &part.plan)?;
            if let Some(f) = part.plan.guarantees.fixed_point.as_mut() {
                f.bound = bound;
            }
            Ok(part)
        }
        Input::Network { bytes } => {
            let mut notes = vec!["dense network from a .dynm file: an edge's strength is the absolute value of its weight".to_string()];
            notes.extend(settings.prune_zero_weights.then(|| crate::entries::PRUNED_NOTE.to_string()));
            let net = dense_of(bytes, "model")?;
            let weight = |block: usize, row: u64, col: u64| net.weight(block, row as usize, col as usize);
            // a network has a data type of its own: it wins over a device's number format in parts[].target
            let model_dtype = Some(net.numeric());
            let graph = crate::blocks::dense_graph_with(&net, Rational::ONE, settings.prune_zero_weights)?;
            crate::plan::partition_graph_with_weights(&graph, devices, &matcher, &Provenance { notes, ..Provenance::default() }, &PlanOptions { model_dtype, ..with("neural") }, &weight)
        }
        Input::Body { .. } => {
            let mut notes = vec!["joint tree from an MJCF file, with the default figures per body and joint (entries::BodyCosts)".to_string()];
            notes.extend((!realtime).then(|| crate::plan::NOT_RUN.to_string()));
            partition_graph(&input.graph()?, devices, &matcher, &Provenance { notes, ..Provenance::default() }, &PlanOptions { stability: crate::plan::Stability::of_joint_tree(), ..with("classical") })
        }
        Input::Onnx { net, .. } => {
            let mut notes = vec!["dense network from an ONNX file, its weights read in a stream: an edge's strength is the absolute value of its weight".to_string()];
            if realtime {
                return Err(SplitError::mode_unsupported("realtime", "a dense network read in a stream is split in the synchronous mode (`exact`)"));
            }
            notes.extend(settings.prune_zero_weights.then(|| crate::entries::PRUNED_NOTE.to_string()));
            let net = &crate::dense_stream::DenseStream { prune_zero_weights: settings.prune_zero_weights, ..net.clone() };
            let analysed = net.analysed()?;
            // the model's own data type wins over the devices' number formats
            let model_dtype = Some(if net.weights_f32 { crate::device_map::Numeric::F32 } else { crate::device_map::Numeric::F64 });
            let part = crate::dense_stream::partition(net, &analysed, devices, &matcher, &Provenance { notes, ..Provenance::default() }, &PlanOptions { model_dtype, ..with("neural") })?;
            Ok(Partitioned { graph: Some(analysed.graph.clone()), ..part })
        }
        // a graph given directly: the plan alone, no stability, and nothing in the plan that says how it came here,
        // so that the command and a call of `partition_graph` with `Provenance::direct()` give the same bytes
        Input::Operators { .. } => unreachable!("handled above"),
        Input::Graph { graph } => partition_graph(graph, devices, &matcher, &Provenance::direct(), &PlanOptions { allow_unverified: settings.allow_unverified, ..PlanOptions::default() }),
    }
}

/// Writes the output directory of `dyne partition` (see the module's description), all of it or nothing.
pub fn write_output(dir: &Path, input: &Input, devices: &DeviceMapInput, part: &Partitioned) -> Result<(), SplitError> {
    write_output_with(dir, input, devices, part, &[])
}

/// [`write_output`] with more files (`(relative path, content)`: the fallback plans), in the same all-or-nothing
/// step.
pub fn write_output_with(dir: &Path, input: &Input, devices: &DeviceMapInput, part: &Partitioned, more: &[(String, String)]) -> Result<(), SplitError> {
    write_output_of(dir, input, devices, part, more, graph_of(input, &PartitionSettings::default(), part)?.as_ref())
}

/// The coupling graph `part` is a split of: for a model of operators the one the split carries, for the task
/// `train` the network's training graph ([`crate::train::training_graph_under`]), else the input's own ([`Input::graph`]).
pub fn graph_of<'a>(input: &Input, settings: &PartitionSettings, part: &'a Partitioned) -> Result<Cow<'a, CouplingGraph>, SplitError> {
    if let Some(graph) = &part.graph {
        return Ok(Cow::Borrowed(graph));
    }
    Ok(Cow::Owned(match (&part.operators, settings.task.as_str(), input) {
        (Some(c), _, _) => return Ok(Cow::Borrowed(&c.graph)),
        (None, "train", Input::Network { bytes }) => {
            let net = crate::dense::Network::from_mlp(&*load_network(bytes, "model")?)?;
            let guarantee = settings.train_guarantee.as_deref().and_then(crate::train::TrainGuarantee::from_name).unwrap_or(crate::train::TrainGuarantee::BitExact);
            crate::train::training_graph_under(&net, Rational::ONE, settings.batch, settings.optimizer()?, guarantee)?
        }
        // a plan with pruned weights says so itself: the graph is made again without them
        (None, _, Input::Network { bytes }) if is_pruned(&part.plan) => crate::blocks::dense_graph_with(&dense_of(bytes, "model")?, Rational::ONE, true)?,
        (None, _, Input::Onnx { net, .. }) if is_pruned(&part.plan) => {
            let net = crate::dense_stream::DenseStream { prune_zero_weights: true, ..net.clone() };
            std::sync::Arc::unwrap_or_clone(net.analyse(Rational::ONE, &crate::dense_stream::Limits::default())?.graph)
        }
        _ => input.graph()?,
    }))
}

/// Whether a plan was made with `prune_zero_weights`.
fn is_pruned(plan: &PartitionPlan) -> bool {
    plan.analysis.notes.iter().any(|n| n == crate::entries::PRUNED_NOTE)
}

/// [`write_output_with`] with the graph the plan was made from given ([`graph_of`]).
pub fn write_output_of(dir: &Path, input: &Input, devices: &DeviceMapInput, part: &Partitioned, more: &[(String, String)], graph: &CouplingGraph) -> Result<(), SplitError> {
    let more: Vec<(String, Vec<u8>)> = more.iter().map(|(name, text)| (name.clone(), text.clone().into_bytes())).collect();
    write_output_files(dir, input, devices, part, &more, graph)
}

/// [`write_output_of`] with files of any content.
pub fn write_output_files(dir: &Path, input: &Input, devices: &DeviceMapInput, part: &Partitioned, more: &[(String, Vec<u8>)], graph: &CouplingGraph) -> Result<(), SplitError> {
    write_output_into(StagedDir::begin(dir)?, input, devices, part, more, graph)
}

/// [`write_output_files`] into a directory that was begun before, with what was written there already.
fn write_output_into(staged: StagedDir, input: &Input, devices: &DeviceMapInput, part: &Partitioned, more: &[(String, Vec<u8>)], graph: &CouplingGraph) -> Result<(), SplitError> {
    write_split_into(&staged, input, devices, part, graph)?;
    finish_output(staged, &part.plan, more)
}

/// The last files of an output directory, the plan among them, and the directory gets its name.
fn finish_output(staged: StagedDir, plan: &PartitionPlan, more: &[(String, Vec<u8>)]) -> Result<(), SplitError> {
    for (name, bytes) in more {
        staged.write(name, bytes)?;
    }
    staged.write("plan.json", plan.to_json().as_bytes())?;
    if let Some(files) = crate::board_files::place(&staged, plan)? {
        let mut with = plan.clone();
        files.into_iter().zip(&mut with.parts).for_each(|(f, p)| p.board_file = f);
        staged.write("plan.json", with.to_json().as_bytes())?;
    }
    staged.commit_output()
}

/// All files of a split but its plan: what a training step does not change.
fn write_split_into(staged: &StagedDir, input: &Input, devices: &DeviceMapInput, part: &Partitioned, graph: &CouplingGraph) -> Result<(), SplitError> {
    for (name, bytes) in &part.fallback_files {
        staged.write(name, bytes)?;
    }
    part.write_parts_into(staged)?;
    staged.write("device.yaml", devices.yaml.as_bytes())?;
    staged.write_pieces("graph.dcg", |out| crate::dcg::text_in_pieces(graph, out))?;
    match input {
        Input::Problem { text, file } => write_problem_into(staged, text, file)?,
        Input::Network { bytes } => staged.write("model.dynm", bytes)?,
        Input::Body { xml } => staged.write("body.xml", xml.as_bytes())?,
        Input::Graph { .. } => {}
        Input::Onnx { .. } | Input::Operators { .. } => {
            if let Some(units) = unit_of_point(part) {
                staged.write(crate::opgrain::UNITS_FILE, crate::opgrain::units_text(units).as_bytes())?;
            }
            write_onnx_into(staged, input)?;
        }
    }
    Ok(())
}

/// A problem file and the files it names.
pub(crate) fn write_problem_into(staged: &StagedDir, text: &str, file: &ProblemFile) -> Result<(), SplitError> {
    staged.write("problem.toml", text.as_bytes())?;
    // a file of initial values goes with the problem, under the name the problem gives it, so that `run`
    // reads the same start (its SHA-256 is checked again there)
    if let (Some(named), Some(values)) = (&file.initial_file, &file.initial_values) {
        below(&named.file)?;
        staged.write(&named.file, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    // and so does the shape (one named by a whole path is found there)
    if let (Some(named), Some(cells)) = (&file.voxel, &file.voxel_bytes) {
        if !Path::new(&named.file).is_absolute() {
            below(&named.file).map_err(|_| SplitError::bad_input("[geometry] file", format!("{:?}: a voxel file is named by a whole path, or by one below the problem file's directory", named.file)))?;
            staged.write(&named.file, cells)?;
        }
    }
    Ok(())
}

/// An ONNX model and the files of its weights go under `model/`, under their own names: a link where the
/// file system allows one, else a copy (never read into memory). The same for both ways of reading it.
pub(crate) fn write_onnx_into(staged: &StagedDir, input: &Input) -> Result<(), SplitError> {
    let (path, mut files) = match input {
        Input::Onnx { path, net } => (path, net.files.iter().filter(|(p, _)| p != path).map(|(p, rel)| (p.clone(), PathBuf::from(rel))).collect::<Vec<_>>()),
        Input::Operators { path, shapes, graph, .. } => {
            staged.write("model.shapes", shapes_text(shapes).as_bytes())?;
            if let Some(names) = &graph.trained.list {
                staged.write(PARAMETERS_FILE, names.iter().map(|n| format!("{n}\n")).collect::<String>().as_bytes())?;
            }
            let beside = path.parent().unwrap_or(Path::new("."));
            (path, crate::opgraph::OpGraph::external_files_of(path)?.into_iter().map(|rel| (beside.join(&rel), PathBuf::from(rel))).collect())
        }
        _ => unreachable!("matched above"),
    };
    files.insert(0, (path.clone(), path.file_name().map(PathBuf::from).unwrap_or_default()));
    for (from, rel) in files {
        let to = staged.path().join(ONNX_DIR).join(rel);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent).map_err(|e| SplitError::io(parent, &e))?;
        }
        if std::fs::hard_link(&from, &to).is_err() {
            std::fs::copy(&from, &to).map_err(|e| SplitError::io(&to, &e))?;
        }
    }
    Ok(())
}

/// The graph of operators of an output directory's ONNX model, read with the shapes kept beside it.
pub(crate) fn operators_as_written(dir: &Path, model: &Path) -> Result<crate::opgraph::OpGraph, SplitError> {
    let shapes = shapes_of(&read_text(&dir.join("model.shapes"))?)?;
    let borrowed: Vec<(&str, &[usize])> = shapes.iter().map(|(n, d)| (n.as_str(), d.as_slice())).collect();
    crate::opgraph::OpGraph::from_onnx_file(model, &borrowed)
}

/// `E_BAD_INPUT` unless a file of initial values is named by a path that stays below the problem's directory.
pub(crate) fn below(file: &str) -> Result<(), SplitError> {
    let relative = Path::new(file);
    if relative.is_absolute() || relative.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
        return Err(SplitError::bad_input("[initial] file", format!("{file:?}: a file of initial values is named by a path below the problem file's directory")));
    }
    Ok(())
}

/// The directory of an output directory that holds an ONNX model and the files of its weights.
pub const ONNX_DIR: &str = "model";

/// The one `.onnx` file of an output directory's [`ONNX_DIR`], if the directory holds one.
pub(crate) fn onnx_of(dir: &Path) -> Result<Option<PathBuf>, SplitError> {
    let model_dir = dir.join(ONNX_DIR);
    let Ok(entries) = std::fs::read_dir(&model_dir) else {
        return Ok(None);
    };
    let mut found: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "onnx")).collect();
    found.sort();
    match found.len() {
        0 => Ok(None),
        1 => Ok(found.pop()),
        n => Err(SplitError::bad_input(model_dir.display().to_string(), format!("{n} .onnx files: an output directory holds one model"))),
    }
}

/// What a run on several devices says where every part computed by itself.
fn by_itself(devices: usize) -> &'static str {
    if devices > 1 { ", each by itself with its own and received values" } else { "" }
}

/// Runs the plan of a dense ONNX model: one inference of the input of the seed, each part reading its rows from
/// the weights' file by their position ([`crate::dense_stream::unit_values_split`]). The values are those of
/// every unit (the inputs, then each layer's rows). One exchange per interface and direction is reported: all
/// the values that go that way during the inference.
fn run_onnx(plan: &PartitionPlan, net: &crate::dense_stream::DenseStream, settings: &RunSettings) -> Result<RunReport, SplitError> {
    // the plan says whether the terms of weight zero are left out
    let net = &crate::dense_stream::DenseStream { prune_zero_weights: is_pruned(plan), ..net.clone() };
    if plan.mode != "exact" {
        return Err(SplitError::mode_unsupported(plan.mode.clone(), "a dense network read in a stream runs plans of the synchronous mode (`exact`)"));
    }
    let limits = crate::dense_stream::Limits::default();
    let steps = net.layers.len() as u64;
    if settings.steps.is_some_and(|s| s != steps) {
        return Err(SplitError::bad_input("--steps", format!("a network of {steps} layers runs {steps} steps (one inference)")));
    }
    let part = plan.part_of_units(net.units())?;
    if settings.inputs.is_some() || settings.outputs.is_some() {
        return run_onnx_inputs(plan, net, &part, &limits, settings);
    }
    let x = numbers(net.layers[0].n_in, settings.input_seed);
    let (values, split) = crate::dense_stream::unit_values_split(net, &part, &x, &limits)?;
    let mut measured = Vec::new();
    for i in &plan.interfaces {
        for (from, to) in [(i.a, i.b), (i.b, i.a)] {
            let bytes = split.bytes.get(from * split.devices + to).copied().unwrap_or(0);
            if bytes > 0 {
                measured.push((i.id, from, to, bytes, 1));
            }
        }
    }
    let equal = if settings.verify_single { Some(same_bits(&crate::dense_stream::unit_values(net, &x, &limits)?, &values)) } else { None };
    let values_sha256 = digest(&values);
    let mut text = format!("network: one inference ({steps} steps) of the input of seed {}, the weights read from their file\n", settings.input_seed);
    text += &format!("{} parts ran {steps} steps{}; sha256 of the final values {values_sha256}\n", plan.parts.len(), by_itself(split.devices));
    for (interface, from, to, bytes, exchanges) in &measured {
        text += &format!("interface {interface}, part {from} to part {to}: {exchanges} exchanges of {bytes} bytes\n");
    }
    if let Some(e) = equal {
        text += &format!("equal to one device bit for bit: {}\n", yes(e));
    }
    crate::verify_rules::exchanged_as_planned(plan, &measured, &planned_inferences(plan, 1))?;
    Ok(finished(plan, None, RunReport { values, values_sha256, steps, inferences: Some(1), measured, equal_to_single: equal, text, ..RunReport::default() }))
}

/// [`run_onnx`] with the model's own inputs (`--inputs`) or its outputs as files (`--outputs`): the values are the
/// model's outputs, one inference after the other, as for a model read as a graph of operators. The last dimension
/// of an input is the first layer's width; every row of it is one inference.
fn run_onnx_inputs(plan: &PartitionPlan, net: &crate::dense_stream::DenseStream, part: &[usize], limits: &crate::dense_stream::Limits, settings: &RunSettings) -> Result<RunReport, SplitError> {
    use crate::onnx_run::{Dtype, Tensor};
    let (n_in, n_out) = (net.layers[0].n_in, net.layers[net.layers.len() - 1].n_out);
    let dtype = if net.weights_f32 { Dtype::F32 } else { Dtype::F64 };
    let sets = match &settings.inputs {
        Some(folder) => crate::model_inputs::input_sets(folder, 1)?,
        None => vec![(String::new(), vec![Tensor { name: String::new(), dtype, dims: vec![1, n_in], data: numbers(n_in, settings.input_seed).into_iter().map(|x| net.arithmetic.format.round(x)).collect() }])],
    };
    let devices = plan.parts.len();
    let steps = net.layers.len() as u64;
    let (mut values, mut bytes, mut runs) = (Vec::new(), vec![0u64; devices * devices], 0u64);
    let mut equal = settings.verify_single.then_some(true);
    let mut text = String::new();
    for (name, inputs) in &sets {
        let x = &inputs[0];
        if x.dims.last() != Some(&n_in) || x.dtype != dtype {
            return Err(SplitError::bad_input(format!("--inputs {name}"), format!("input_0.pb has the type {:?} and the shape {:?}; the model reads {dtype:?} rows of {n_in} numbers", x.dtype, x.dims)));
        }
        let rows: Vec<Vec<f64>> = x.data.chunks(n_in).map(<[f64]>::to_vec).collect();
        let split = crate::dense_stream::infer_split(net, part, &rows, limits)?;
        for a in 0..split.devices.min(devices) {
            for b in 0..split.devices.min(devices) {
                bytes[a * devices + b] += split.bytes[a * split.devices + b];
            }
        }
        if settings.verify_single {
            let single = crate::dense_stream::infer(net, &rows, limits)?;
            equal = Some(equal == Some(true) && single.len() == split.outputs.len() && single.iter().zip(&split.outputs).all(|(a, b)| same_bits(a, b)));
        }
        let out: Vec<f64> = split.outputs.concat();
        if let Some(folder) = &settings.outputs {
            let mut dims = x.dims.clone();
            *dims.last_mut().expect("the width was checked") = n_out;
            crate::error::write_file_atomic(folder.join(name).join("output_0.pb"), &Tensor { name: String::new(), dtype, dims, data: out.clone() }.to_bytes())?;
        }
        if !name.is_empty() {
            text += &format!("inputs {name}: sha256 of the outputs {}\n", digest(&out));
        }
        runs += rows.len() as u64;
        values.extend(out);
    }
    let values_sha256 = digest(&values);
    text = format!("network: {runs} inferences ({steps} steps each), the weights read from their file\n{text}{devices} parts ran {steps} steps{}; sha256 of the final values {values_sha256}\n", by_itself(devices));
    let mut measured = Vec::new();
    for i in &plan.interfaces {
        for (from, to) in [(i.a, i.b), (i.b, i.a)] {
            let sent = bytes[from * devices + to];
            if sent > 0 {
                measured.push((i.id, from, to, sent / runs.max(1), runs));
                text += &format!("interface {}, part {from} to part {to}: {runs} exchanges of {} bytes\n", i.id, sent / runs.max(1));
            }
        }
    }
    if let Some(e) = equal {
        text += &format!("equal to one device bit for bit: {}\n", yes(e));
    }
    crate::verify_rules::exchanged_as_planned(plan, &measured, &planned_inferences(plan, runs))?;
    Ok(finished(plan, None, RunReport { values, values_sha256, steps, inferences: Some(runs), measured, equal_to_single: equal, text, ..RunReport::default() }))
}

/// What `dyne partition` and `dyne run` read back from an output directory.
struct Output {
    plan: PartitionPlan,
    graph: GraphOf,
    demand: Demand,
    /// The graph's couplings are blocks of an ONNX model too large to write out one by one: `demand` has no
    /// edges, and the plan is checked on the blocks ([`crate::dense_stream::verify_plan`]).
    blocks_only: bool,
}

/// The coupling graph of an output directory: read from `graph.dcg`, or made from the model beside it and found to be
/// what the file holds.
enum GraphOf {
    Read(CouplingGraph),
    Made(std::sync::Arc<crate::opcoupling::OpCoupling>),
}

impl std::ops::Deref for GraphOf {
    type Target = CouplingGraph;
    fn deref(&self) -> &CouplingGraph {
        match self {
            GraphOf::Read(g) => g,
            GraphOf::Made(c) => &c.graph,
        }
    }
}

/// For a directory with a split of a model of operators for training: the coupling graph of the model with the settings the
/// directory keeps, if `graph.dcg` holds it byte for byte. A check needs that graph anyway ([`training_traffic_of`]), and
/// of a large one there is no room for two. `None` otherwise, also where something is wrong: the check then says what.
fn made_for_training(dir: &Path, plan: &PartitionPlan) -> Option<std::sync::Arc<crate::opcoupling::OpCoupling>> {
    if plan.task != "train" || !dir.join(TASK_FILE).exists() || !dir.join("model.shapes").exists() {
        return None;
    }
    let (_, input, _, split) = training_of(dir).ok()?;
    let Input::Operators { graph, grain, .. } = input else { return None };
    let training = split.training().ok()?;
    crate::opgrain::candidates(&graph, grain).ok()?.into_iter().find_map(|grain| {
        let c = crate::opgrain::Made::default().coupling(&graph, grain, training).ok()?;
        crate::dcg::file_is(&dir.join("graph.dcg"), &c.graph).then_some(c)
    })
}

fn read_output(dir: &Path) -> Result<Output, SplitError> {
    let plan = PartitionPlan::from_json(&read_text(&dir.join("plan.json"))?)?;
    if let Some(made) = made_for_training(dir, &plan).filter(|c| c.graph.blocks().is_empty()) {
        let demand = Demand::from_graph(&made.graph);
        return Ok(Output { plan, graph: GraphOf::Made(made), demand, blocks_only: false });
    }
    let graph = crate::dcg::read_file(&dir.join("graph.dcg")).map_err(SplitError::from)?;
    if let (false, Some(onnx)) = (graph.blocks().is_empty(), onnx_of(dir)?) {
        let net = crate::dense_stream::DenseStream::from_onnx_file(&onnx)?;
        if graph.blocks().iter().map(|b| b.edges()).sum::<u128>() > crate::dense_stream::DEFAULT_EDGE_LIMIT as u128 {
            let demand = Demand::from_graph(&graph);
            return Ok(Output { plan, graph: GraphOf::Read(graph), demand, blocks_only: true });
        }
        let full = net.to_network()?;
        let demand = Demand::from_graph(&crate::blocks::expand(&graph, &|block, row, col| full.weight(block, row as usize, col as usize))?);
        return Ok(Output { plan, graph: GraphOf::Read(graph), demand, blocks_only: false });
    }
    // a network's graph holds blocks; the demand is counted on the single couplings
    let model_path = dir.join("model.dynm");
    let model = if graph.blocks().is_empty() { None } else { std::fs::read(&model_path).ok() };
    let mut demand = if graph.blocks().is_empty() { Demand::from_graph(&graph) } else { Demand::from_graph(&expanded(&graph, model.as_deref())?) };
    // (a problem's values are in the devices' formats)
    demand.values_in_device_format = dir.join("problem.toml").is_file();
    Ok(Output { plan, graph: GraphOf::Read(graph), demand, blocks_only: false })
}

/// The graph of an output directory with every coupling written out.
fn expanded_of<'a>(dir: &Path, out: &'a Output) -> Result<std::borrow::Cow<'a, CouplingGraph>, SplitError> {
    use std::borrow::Cow;
    if out.graph.blocks().is_empty() {
        return Ok(Cow::Borrowed(&out.graph));
    }
    if let Some(onnx) = onnx_of(dir)? {
        let full = crate::dense_stream::DenseStream::from_onnx_file(&onnx)?.to_network()?;
        return crate::blocks::expand(&out.graph, &|block, row, col| full.weight(block, row as usize, col as usize)).map(Cow::Owned);
    }
    expanded(&out.graph, std::fs::read(dir.join("model.dynm")).ok().as_deref()).map(Cow::Owned)
}

/// What an output directory's plan was made of, for [`verify`].
fn source_of<'a>(dir: &Path, out: &Output, problem: Option<&'a ProblemFile>) -> Result<crate::verify_rules::Source<'a>, SplitError> {
    use crate::verify_rules::Source;
    if crate::sn::run::is_converted(dir) || dir.join(crate::sn::inherit::FILE).exists() {
        return Ok(Source::Rebuilt);
    }
    if let Some(file) = problem {
        return Ok(Source::Problem { file, replaced: crate::sn::replace::solvers(dir, &out.plan)?.is_some() });
    }
    // the record of applying a network again and again is worked out only when the plan has one
    let recorded = out.plan.guarantees.stability.method == crate::sn::stability::METHOD;
    if let Some(onnx) = onnx_of(dir)? {
        let shapes = dir.join("model.shapes");
        // read with the parts that another runtime runs as the plan has them
        let (dtype, input) = if shapes.exists() {
            let text = read_text(&shapes)?;
            let dtype = dtype_of(&*operators_of(&onnx, &text, &out.plan)?);
            (dtype, if recorded { Some(Input::read_onnx(&onnx, &shapes_of(&text)?)?) } else { None })
        } else {
            let net = crate::dense_stream::DenseStream::from_onnx_file(&onnx)?;
            (if net.weights_f32 { crate::device_map::Numeric::F32 } else { crate::device_map::Numeric::F64 }, if recorded { Some(Input::read(&onnx)?) } else { None })
        };
        return Ok(Source::Model { dtype: Some(dtype), recurrent: input.and_then(|i| recurrent_stability(&i, true).ok()) });
    }
    if dir.join("model.dynm").exists() {
        let input = Input::read(&dir.join("model.dynm"))?;
        let Input::Network { bytes } = &input else { unreachable!("a .dynm file is a network") };
        let dtype = Some(dense_of(bytes, "model.dynm")?.numeric());
        return Ok(Source::Model { dtype, recurrent: if recorded { recurrent_stability(&input, true).ok() } else { None } });
    }
    Ok(if dir.join("body.xml").exists() { Source::Body } else { Source::Direct })
}

/// `dyne verify out/`: the plan against the graph it was made from and against the files next to it.
///
/// `E_PLAN_VERSION`, or `E_PLAN_INVALID` naming the rule and the place: the plan's exchange settings contradict
/// `graph.dcg` ([`PartitionPlan::verify`]), a hash in `input` is not the hash of its file, or a part's description
/// is missing or is not the file the plan names.
pub fn verify(dir: &Path) -> Result<String, SplitError> {
    verify_read(dir, &read_output(dir)?, false)
}

/// [`verify`] before a run. A run under self-healing writes what it observes into `resource.yaml` and raises its
/// revision; the plan was made for the state before, which `device.yaml` still gives. Such a directory can be run
/// again: the plan is checked against the state it was made for.
pub(crate) fn verify_to_run(dir: &Path) -> Result<String, SplitError> {
    verify_read(dir, &read_output(dir)?, true)
}

/// [`verify`] on an output directory whose plan and graph are read already; `to_run`: see [`verify_to_run`].
fn verify_read(dir: &Path, out: &Output, to_run: bool) -> Result<String, SplitError> {
    if out.blocks_only {
        crate::dense_stream::verify_plan(&out.graph, &out.plan)?;
    } else {
        out.plan.verify(&out.demand)?;
    }
    let differs = |what: &str, file: &str| SplitError::plan_invalid("REQ-PLAN-1", format!("input.{what}"), format!("it is not the hash of {file} in the output directory"));
    if out.plan.input.graph_sha256 != crate::dcg::sha256_hex(&out.graph) {
        return Err(differs("graph_sha256", "graph.dcg"));
    }
    let resource_text = read_text(&dir.join("resource.yaml"))?;
    let mut resource = crate::resource::Resource::parse(&resource_text)?;
    if out.plan.input.devices_sha256 != sha256_hex(resource_text.as_bytes()) {
        // the state before anything was observed, from device.yaml
        let first = if resource.revision > 1 { DeviceMapInput::from_yaml(&read_text(&dir.join("device.yaml"))?)?.resource().ok() } else { None };
        let first = first.and_then(|f| [false, true].map(|power| f.clone().with_power_paths(power)).into_iter().find(|f| f.sha256() == out.plan.input.devices_sha256));
        resource = match first {
            Some(f) if to_run => f,
            Some(_) => {
                return Err(SplitError::plan_invalid(
                    "REQ-PLAN-1",
                    "input.devices_sha256",
                    format!(
                        "resource.yaml was changed by observation since the split (revision {}); the plan fits the state in device.yaml it was made for. `dyne run` starts from that state; for a plan that fits what was observed, split again with a device.yaml that says so",
                        resource.revision
                    ),
                ))
            }
            None => return Err(differs("devices_sha256", "resource.yaml")),
        };
    }
    if let Some(h) = &out.plan.input.device_yaml_sha256 {
        if *h != sha256_hex(read_text(&dir.join("device.yaml"))?.as_bytes()) {
            return Err(differs("device_yaml_sha256", "device.yaml"));
        }
    }
    // before anything was observed, resource.yaml is what device.yaml gives
    if resource.revision == 1 {
        let first = DeviceMapInput::from_yaml(&read_text(&dir.join("device.yaml"))?)?.resource()?;
        if [false, true].iter().all(|&power| first.clone().with_power_paths(power).sha256() != resource.sha256()) {
            return Err(SplitError::plan_invalid("REQ-MAP-1", "input.devices_sha256", "resource.yaml is not what device.yaml gives"));
        }
    }
    if dir.join(crate::opgrain::UNITS_FILE).exists() {
        // the units of a model of operators are groups of its points: the file must name the graph's units
        let model = onnx_of(dir)?.ok_or_else(|| SplitError::bad_input(crate::opgrain::UNITS_FILE, "there is no model it could belong to"))?;
        let graph = operators_of(&model, &read_text(&dir.join("model.shapes"))?, &out.plan)?;
        let units = units_of(dir, &out.plan, &graph)?.map_or(0, |u| crate::opgrain::units_in(&u));
        if units != out.graph.len() {
            return Err(SplitError::plan_invalid("REQ-PLAN-1", crate::opgrain::UNITS_FILE, format!("it names {units} units, and graph.dcg has {}", out.graph.len())));
        }
    }
    let files = descriptions_are_the_plans(dir, &out.plan)?;
    for (part, bytes) in out.plan.parts.iter().zip(&files) {
        if let Some(bytes) = bytes.as_ref().filter(|_| part.artifact.as_ref().is_some_and(|a| a.ends_with(".wasm"))) {
            crate::part_module::check_memory(part, bytes)?;
        }
    }
    crate::board_files::check(dir, &out.plan)?;
    // the mandatory rules (REQ-IN-1), for the plan and for every fallback plan
    let expanded_graph = if out.blocks_only { None } else { Some(expanded_of(dir, out)?) };
    let settings_path = dir.join(crate::verify_rules::SETTINGS_FILE);
    let settings = if settings_path.exists() { Some(read_text(&settings_path)?) } else { None };
    let received_in_units = out.plan.task == "train" && dir.join("model.dynm").exists();
    let problem = if dir.join("problem.toml").exists() { Some(crate::problem_file::read_file(&dir.join("problem.toml")).map_err(SplitError::from)?) } else { None };
    let source = source_of(dir, out, problem.as_ref())?;
    let graph_compared = if graph_is_the_inputs(dir, out, &source)? { "" } else { "; graph.dcg was not made again from the ONNX model" };
    let reconstructs = dir.join("healing.yaml").exists() && crate::heal_cmd::reconstructs(dir, &out.plan)?;
    let training = if out.plan.task == "train" && dir.join(TASK_FILE).exists() {
        let (options, _) = crate::sn::kept::options_of(TASK_FILE, &read_text(&dir.join(TASK_FILE))?)?;
        Some(options.into_iter().find(|(k, _)| k == "--train-guarantee").map_or("bit_exact".to_string(), |(_, v)| v))
    } else {
        None
    };
    let devices = DeviceMapInput::from_yaml(&read_text(&dir.join("device.yaml"))?)?;
    let saves = crate::heal_cmd::saves_of(dir, &out.plan)?;
    let traffic = if out.plan.task == "train" && dir.join(TASK_FILE).exists() { Some(training_traffic_of(dir, out)?) } else { None };
    let from_files = match &source {
        crate::verify_rules::Source::Rebuilt => Some(crate::sn::expected::expected_plan(dir, &out.plan)?),
        crate::verify_rules::Source::Problem { replaced: true, .. } => Some(crate::sn::replace::claims_from_files(dir, &out.plan)?),
        _ => None,
    };
    let given = crate::verify_rules::Given { graph: expanded_graph.as_deref(), resource: &resource, settings: settings.as_deref(), received_in_units, source: &source, reconstructs, training: training.as_deref(), devices: &devices, saves: saves.as_ref(), training_traffic: traffic.as_deref(), from_files: from_files.as_ref(), files: &files };
    let rules = crate::verify_rules::check(&out.plan, &given)?;
    // (a converted model's parts move as they are: there are no plans for a loss)
    prepared_for_every_loss(dir, &out.plan, &resource, saves.as_ref().is_some_and(|s| !s.settings.go_on) && !matches!(source, crate::verify_rules::Source::Rebuilt))?;
    for (failed, file) in &out.plan.fallbacks {
        let named = |e: SplitError| SplitError::plan_invalid("REQ-HEAL-1", file.clone(), format!("the plan without {failed}: {}", e.message));
        let plan = read_text(&dir.join(file)).and_then(|t| PartitionPlan::from_json(&t)).map_err(named)?;
        let mut without = resource.clone();
        without.set_alive(failed, false)?;
        // a plan of the same split: the same graph, settings, mode and task
        let of = |p: &PartitionPlan| [("input.graph_sha256", p.input.graph_sha256.clone()), ("input.config_sha256", p.input.config_sha256.clone()), ("mode", p.mode.clone()), ("task", p.task.clone())];
        if let Some(((what, said), (_, is))) = of(&plan).into_iter().zip(of(&out.plan)).find(|(a, b)| a != b) {
            return Err(named(SplitError::plan_invalid("REQ-PLAN-1", what, format!("it says {said:?}, and plan.json {is:?}"))));
        }
        if !plan.fallbacks.is_empty() || !plan.single_points.is_empty() {
            return Err(named(SplitError::plan_invalid("REQ-HEAL-1", "fallbacks", "a fallback plan has none of its own")));
        }
        // (its parts' descriptions are below a directory of its own)
        let files = descriptions_are_the_plans(&dir.join(file.strip_suffix(".json").unwrap_or(file)), &plan).map_err(named)?;
        // a replaced solver belongs to the part of the plan it was put in: a fallback plan has the problem's own
        let own = match &source {
            crate::verify_rules::Source::Problem { file, .. } => Some(crate::verify_rules::Source::Problem { file, replaced: false }),
            _ => None,
        };
        crate::verify_rules::check(&plan, &crate::verify_rules::Given { resource: &without, source: own.as_ref().unwrap_or(&source), files: &files, ..given }).map_err(named)?;
    }
    Ok(format!(
        "plan in {}: {} parts, {} interfaces; {rules}{graph_compared}; the exchange settings agree with graph.dcg; the hashes of graph.dcg, resource.yaml, device.yaml and the parts' descriptions agree\n",
        dir.display(),
        out.plan.parts.len(),
        out.plan.interfaces.len()
    ))
}

/// `graph.dcg` is the graph of the problem or the model beside it, for what is read quickly: a problem, a body and a
/// network in a `.dynm` file. `false`: it was not compared, as the graph of an ONNX model for inference.
fn graph_is_the_inputs(dir: &Path, out: &Output, source: &crate::verify_rules::Source<'_>) -> Result<bool, SplitError> {
    use crate::verify_rules::Source;
    let (file, graph) = match source {
        Source::Problem { file, .. } => ("problem.toml", file.graph().map_err(SplitError::from)?.graph),
        Source::Body => ("body.xml", Input::Body { xml: read_text(&dir.join("body.xml"))? }.graph()?),
        Source::Model { .. } if dir.join("model.dynm").exists() && out.plan.task != "train" => {
            let Input::Network { bytes } = Input::read(&dir.join("model.dynm"))? else { unreachable!("a .dynm file is a network") };
            ("model.dynm", crate::blocks::dense_graph_with(&dense_of(&bytes, "model")?, Rational::ONE, is_pruned(&out.plan))?)
        }
        // (a training graph is compared where its traffic is counted: `training_traffic_of`)
        Source::Model { .. } => return Ok(out.plan.task == "train"),
        _ => return Ok(true),
    };
    if crate::dcg::sha256_hex(&graph) != out.plan.input.graph_sha256 {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "input.graph_sha256", format!("graph.dcg is not the graph of {file}")));
    }
    Ok(true)
}

/// Every part's description is the file the plan names, by its hash; a plan that names none has none beside it. Returns
/// what the files hold.
fn descriptions_are_the_plans(dir: &Path, plan: &PartitionPlan) -> Result<Vec<Option<Vec<u8>>>, SplitError> {
    let mut files = Vec::with_capacity(plan.parts.len());
    for part in &plan.parts {
        let place = format!("parts[{}].artifact_sha256", part.id);
        let invalid = |why: String| Err(SplitError::plan_invalid("REQ-OPS-2", place.clone(), why));
        match (&part.artifact, &part.artifact_sha256) {
            (Some(name), Some(hash)) => {
                let bytes = std::fs::read(dir.join(name)).map_err(|e| SplitError::plan_invalid("REQ-OPS-2", place.clone(), format!("{name} cannot be read: {e}")))?;
                if *hash != sha256_hex(&bytes) {
                    return invalid(format!("it is not the hash of {name}"));
                }
                files.push(Some(bytes));
            }
            (None, None) => files.push(None),
            _ => return invalid("a description has both a file and a hash".to_string()),
        }
    }
    Ok(files)
}

/// Every device whose loss a plan is prepared for has a fallback plan or is named as a single point of failure, once;
/// any other plan names none.
fn prepared_for_every_loss(dir: &Path, plan: &PartitionPlan, resource: &crate::resource::Resource, prepared: bool) -> Result<(), SplitError> {
    let invalid = |why: String| Err(SplitError::plan_invalid("REQ-HEAL-1", "fallbacks", why));
    let mut named: Vec<&str> = plan.fallbacks.iter().map(|f| f.0.as_str()).chain(plan.single_points.iter().map(|f| f.0.as_str())).collect();
    named.sort_unstable();
    let mut alive: Vec<&str> = resource.devices.iter().filter(|d| prepared && d.observed.alive).map(|d| d.id.as_str()).collect();
    alive.sort_unstable();
    if named != alive {
        return invalid(format!("it names the devices {named:?}, and the plan was prepared for the loss of {alive:?}"));
    }
    for (device, file) in &plan.fallbacks {
        if *file != crate::heal::fallback_path(device) {
            return invalid(format!("the plan without {device} is not {file}"));
        }
    }
    // what the plan says of it in its decisions: a warning exactly when a device has no plan, and how many were made
    let figures = |rule: &str, first: &str| -> Vec<Vec<(&str, String)>> {
        let of = plan.decisions.iter().filter(|d| d.rule == rule && (rule.starts_with("W_") || d.evidence.first().is_some_and(|e| e.0 == first)));
        of.map(|d| d.evidence.iter().map(|(k, v)| (k.as_str(), v.clone())).collect()).collect()
    };
    let single: Vec<&str> = plan.single_points.iter().map(|p| p.0.as_str()).collect();
    let warned = figures("W_NO_FALLBACK", "devices");
    let expected = if single.is_empty() { Vec::new() } else { vec![vec![("devices", single.join(", ")), ("count", single.len().to_string())]] };
    if warned != expected {
        return Err(SplitError::plan_invalid("REQ-HEAL-1", "decisions", format!("the warning W_NO_FALLBACK is not the one for the devices without a plan ({})", if single.is_empty() { "none".to_string() } else { single.join(", ") })));
    }
    // (a plan that a program made without the command says nothing of the number)
    let counted = figures("REQ-HEAL-1", "fallback_plans");
    let devices = if named.is_empty() { resource.devices.len() } else { named.len() };
    if counted.len() > 1 || counted.iter().any(|c| *c != [("fallback_plans", plan.fallbacks.len().to_string()), ("devices", devices.to_string())]) {
        return Err(SplitError::plan_invalid("REQ-HEAL-1", "decisions", format!("the reason about fallback plans does not state the {} there are, for {devices} devices", plan.fallbacks.len())));
    }
    match plan.single_points.iter().find(|(d, _)| dir.join(crate::heal::fallback_path(d)).exists()) {
        Some((d, _)) => invalid(format!("{d} is named as a single point of failure, and there is a plan without it")),
        None => Ok(()),
    }
}

/// For [`verify`] on a directory for training: what a step sends for a given division ([`PartitionPlan::set_training`]).
#[allow(clippy::type_complexity)]
fn training_traffic_of(dir: &Path, out: &Output) -> Result<std::boxed::Box<crate::verify_rules::TrainingTraffic<'static>>, SplitError> {
    // `dyne train` wrote what its steps sent, which for a model of operators is not always what a split can count
    let of_operators = |c: std::sync::Arc<crate::opcoupling::OpCoupling>| -> std::boxed::Box<crate::verify_rules::TrainingTraffic<'static>> {
        if dir.join("training.json").exists() {
            return std::boxed::Box::new(|_: &[usize], _| Ok(None));
        }
        std::boxed::Box::new(move |part: &[usize], parts| Ok(Some(crate::train_traffic::both_directions(&c, part, parts))))
    };
    if let GraphOf::Made(c) = &out.graph {
        return Ok(of_operators(c.clone()));
    }
    let graph_sha256 = &out.plan.input.graph_sha256;
    let (_, input, _, split) = training_of(dir)?;
    let guarantee = split.train_guarantee.as_deref().and_then(crate::train::TrainGuarantee::from_name).unwrap_or(crate::train::TrainGuarantee::BitExact);
    // graph.dcg is the training graph of the model with the settings in the task's file
    let other = || SplitError::plan_invalid("REQ-PLAN-1", "input.graph_sha256", format!("graph.dcg is not the graph of a training step of the model with the settings in {TASK_FILE}"));
    match input {
        Input::Network { bytes } => {
            let net = crate::dense::Network::from_mlp(&*load_network(&bytes, "model")?)?;
            if crate::dcg::sha256_hex(&crate::train::training_graph_under(&net, Rational::ONE, split.batch, split.optimizer()?, guarantee)?) != *graph_sha256 {
                return Err(other());
            }
            Ok(std::boxed::Box::new(move |part: &[usize], _| Ok(Some(crate::train::step_traffic(&net, part, split.batch, guarantee)))))
        }
        Input::Operators { graph, grain, made, .. } => {
            let training = split.training()?;
            let mut found = None;
            for g in crate::opgrain::candidates(&graph, grain)? {
                let c = made.coupling(&graph, g, training)?;
                if crate::dcg::sha256_hex(&c.graph) == *graph_sha256 {
                    found = Some(c);
                    break;
                }
            }
            Ok(of_operators(found.ok_or_else(other)?))
        }
        _ => Ok(std::boxed::Box::new(|_: &[usize], _| Ok(None))),
    }
}

/// The options of `dyne run`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunSettings {
    /// The steps to run; `None`: the problem file's `steps` (a network always runs one inference).
    pub steps: Option<u64>,
    /// Also run on one device and compare.
    pub verify_single: bool,
    /// The seed of a network's input.
    pub input_seed: u64,
    /// For a plan of the task `train`: the seed of the targets, and the learning rate ([`TrainSettings`]).
    pub target_seed: u64,
    pub rate: Rational,
    /// For a model read as a graph of operators: a folder of inputs as ONNX tensor files, `input_<i>.pb` in the
    /// order of the model's inputs, instead of inputs drawn from the seed. A folder without `input_0.pb` is taken
    /// as a folder of such folders: every one of them is run, in the order of their names, in the one process.
    pub inputs: Option<PathBuf>,
    /// Where to write the outputs of such a run as `output_<j>.pb` (under the name of the inputs' folder when
    /// there are several).
    pub outputs: Option<PathBuf>,
    /// For a model read as a graph of operators, without `inputs`: the ranges its whole-number inputs are drawn
    /// from; one without a range is 0 ([`crate::model_inputs`]).
    pub input_ranges: Vec<InputRange>,
    /// For a plan of the task `train`: [`TrainSettings::weights_on_disk`].
    pub weights_on_disk: Option<PathBuf>,
    /// For a run in turns and for training: save the state from time to time, to go on after the process stopped
    /// ([`crate::saves`]).
    pub save: Option<crate::saves::SaveSettings>,
}

impl RunReport {
    /// The run as one line of JSON, for `dyne run --stats FILE`: the keys in alphabetical order,
    ///
    /// ```text
    /// {"equal_to_single":true|false|null,"fallback_runtime":"...",
    ///  "interfaces":[{"bytes_per_exchange":B,"exchanges":N,"from":PART,"interface":I,"to":PART},...],
    ///  "single_device_format":"f64",
    ///  "solve":{...},"steps":N,"substeps":M,"traffic":{"networks":[...],"total":{...}}|null,
    ///  "values":[...],"values_bits":["..."],"values_sha256":"..."}
    /// ```
    ///
    /// `single_device_format` is there for a problem, and for a network in the mode `realtime`: the number format in which the
    /// one device computes that the run is compared with. `fallback_runtime` is there when another runtime ran a part of the model: its name and version.
    /// `training` is there for a plan of the task `train` (what `training.json` of `dyne train` holds). `solve` is
    /// there for a problem solved by iteration ([`SolveStats`]), `substeps` for a heat problem with
    /// places that take small steps of their own (the most small steps within one step). `traffic` is what the
    /// run sent in bytes per second, in the plan's classes ([`crate::traffic::measured_traffic`]; an iterative
    /// solve counts as one step); `null` when an exchange was on no interface of the plan (a reversed flow).
    ///
    /// `interfaces` is what was measured, per interface and direction, in the order the command prints it.
    /// `values` are the final values as the shortest decimal numbers that read back to the same bits (`null` for
    /// one that is not finite); `values_bits` are the same values as 16 hexadecimal digits each, exact in every
    /// case. The same run gives the same bytes.
    pub fn stats_json(&self) -> String {
        let interfaces: Vec<String> = self
            .measured
            .iter()
            .map(|(i, from, to, bytes, n)| format!("{{\"bytes_per_exchange\":{bytes},\"exchanges\":{n},\"from\":{from},\"interface\":{i},\"to\":{to}}}"))
            .collect();
        let values: Vec<String> = self.values.iter().map(|v| if v.is_finite() { format!("{v:?}") } else { "null".to_string() }).collect();
        let bits: Vec<String> = self.values.iter().map(|v| format!("\"{:016x}\"", v.to_bits())).collect();
        let solve = self.solve.as_ref().map_or(String::new(), |s| format!("\"solve\":{},", s.to_json()));
        let training = self.training.as_ref().map_or(String::new(), |t| format!("\"training\":{},", t.trim_end()));
        let substeps = self.substeps.map_or(String::new(), |m| format!("\"substeps\":{m},"));
        let runtime = self.fallback_runtime.as_ref().map_or(String::new(), |r| format!("\"fallback_runtime\":\"{r}\","));
        let late = self.late.as_ref().map_or(String::new(), |l| format!("\"late_messages\":{l},"));
        let format = self.single_device_format.as_ref().map_or(String::new(), |f| format!("\"single_device_format\":\"{f}\","));
        // a count that failed is its error, never a bare null
        let traffic = match (&self.traffic, &self.traffic_error) {
            (Some(t), _) => t.to_json(),
            (None, Some(e)) => format!("{{\"error\":{}}}", e.to_json()),
            (None, None) => "null".to_string(),
        };
        format!(
            "{{\"equal_to_single\":{},{runtime}\"interfaces\":[{}],{late}{format}{solve}\"steps\":{},{substeps}\"traffic\":{traffic},{training}\"values\":[{}],\"values_bits\":[{}],\"values_sha256\":\"{}\"}}\n",
            self.equal_to_single.map_or("null".to_string(), |e| e.to_string()),
            interfaces.join(","),
            self.steps,
            values.join(","),
            bits.join(","),
            self.values_sha256
        )
    }
}

impl Default for RunSettings {
    fn default() -> Self {
        RunSettings { steps: None, verify_single: false, input_seed: 1, target_seed: TrainSettings::default().target_seed, rate: TrainSettings::default().rate, inputs: None, outputs: None, input_ranges: Vec::new(), weights_on_disk: None, save: None }
    }
}

/// What `dyne run` found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunReport {
    /// The value of every unit after the last step (for `lbm`, 19 per unit).
    pub values: Vec<f64>,
    /// SHA-256 of `values` (each as its eight bytes, low byte first).
    pub values_sha256: String,
    pub steps: u64,
    /// For a network used for inference: how many inferences the run made, over which its traffic is counted.
    pub inferences: Option<u64>,
    /// Per interface and direction: `(interface, from part, to part, bytes of one exchange, exchanges)`, as measured.
    pub measured: Vec<(usize, usize, usize, u64, u64)>,
    /// With `verify_single`: whether the comparison held (see the module's table); `None` without it.
    pub equal_to_single: Option<bool>,
    /// The number format of the one device the run is, or would be, compared with, where the run says it.
    pub single_device_format: Option<String>,
    /// The lines the command prints.
    pub text: String,
    /// For a problem solved by iteration: how the solve went.
    pub solve: Option<SolveStats>,
    /// For a heat problem with places that take small steps of their own: the most small steps within one step.
    pub substeps: Option<u32>,
    /// What was sent, in the plan's classes and bytes per second.
    pub traffic: Option<crate::plan::Traffic>,
    /// Why there is no `traffic`, when counting it failed.
    pub traffic_error: Option<SplitError>,
    /// For a plan of the task `train`: the training steps ([`TrainReport::to_json`]). `values` is then empty, and
    /// `values_sha256` is the hash of the parameters after the last step.
    pub training: Option<String>,
    /// What ran the parts of the model without an implementation of Dyne's own, with its version
    /// ([`crate::fallback::Runner::versions`]).
    pub fallback_runtime: Option<String>,
    /// For a converted model in the realtime mode: what late messages cost ([`crate::sn::realtime`]), as JSON.
    pub late: Option<String>,
}

/// How an iterative solve went ([`crate::global::GlobalRun`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SolveStats {
    pub converged: bool,
    /// The settings the solve ended by: the residual relative to the right-hand side (2-norms), the most exchanges.
    pub tolerance: f64,
    pub max_exchanges: u64,
    /// Rounds of exchange and residual check, and the Jacobi sweeps among them.
    pub iterations: u64,
    pub sweeps: u64,
    /// The largest residual magnitude at the last check.
    pub residual_max: f64,
    /// Whether the global component was used, and its messages: summaries up, corrections down, counted per part.
    pub global: bool,
    pub summaries: u64,
    pub corrections: u64,
    /// With `verify_single` and a global component: the iterations the parts need without its correction, and
    /// whether they converged within `max_exchanges`.
    pub without_global: Option<(u64, bool)>,
}

impl SolveStats {
    fn to_json(&self) -> String {
        let number = |x: f64| if x.is_finite() { format!("{x:?}") } else { "null".to_string() };
        let without = self.without_global.map_or("null".to_string(), |(n, c)| format!("{{\"converged\":{c},\"iterations\":{n}}}"));
        format!(
            "{{\"converged\":{},\"corrections\":{},\"global\":{},\"iterations\":{},\"max_exchanges\":{},\"residual_max\":{},\"summaries\":{},\"sweeps\":{},\"tolerance\":{},\"without_global\":{without}}}",
            self.converged,
            self.corrections,
            self.global,
            self.iterations,
            self.max_exchanges,
            number(self.residual_max),
            self.summaries,
            self.sweeps,
            number(self.tolerance)
        )
    }
}

/// The line about the largest magnitude among `values`, and whether all of them are finite.
pub(crate) fn largest_line(values: &[f64]) -> (String, bool) {
    if let Some(i) = values.iter().position(|v| !v.is_finite()) {
        return (format!("value {i} is {}: the run did not stay finite, so no comparison of it counts\n", values[i]), false);
    }
    let largest = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if largest == 0.0 {
        return (format!("largest absolute value: {largest:?}\nevery value is 0: that the runs agree proves nothing\n"), true);
    }
    (format!("largest absolute value: {largest:?}\n"), true)
}

/// The line in place of a comparison when a run was asked for no steps.
pub(crate) const NOTHING_COMPUTED: &str = "no step was computed: there is nothing to compare\n";

/// What `inferences` of a network send by its plan: every interface once per inference, both ways.
fn planned_inferences(plan: &PartitionPlan, inferences: u64) -> Vec<(usize, usize, usize, u64, u64)> {
    plan.interfaces.iter().flat_map(|i| [(i.id, i.a, i.b, i.exchange.bytes_a_to_b, inferences), (i.id, i.b, i.a, i.exchange.bytes_b_to_a, inferences)]).collect()
}

/// Completes a report. With `verify_single` the text gets the largest absolute value, before its last line (the
/// comparison), and a run with a value that is not finite does not pass whatever it equals: two runs that blow up
/// in the same way have the same bits. [`RunReport::traffic`] comes from the report's own counts; a solve is one
/// step, whatever number of steps was asked, and so is an inference, whatever number of layers it has. `step_rate`: the steps of a second, from the graph's demand
/// ([`crate::traffic::step_rate`]); without it, from an interface that exchanges every step.
///
/// A run of no steps has the start values on both sides. It gets [`NOTHING_COMPUTED`] in place of every
/// comparison, and `equal_to_single` is `None`.
fn finished(plan: &PartitionPlan, step_rate: Option<crate::matching::Ratio>, mut report: RunReport) -> RunReport {
    if report.steps == 0 {
        let kept: Vec<&str> = report.text.lines().filter(|l| !l.ends_with(": yes") && !l.ends_with(": NO")).collect();
        report.text = kept.iter().map(|l| format!("{l}\n")).collect::<String>() + NOTHING_COMPUTED;
        report.equal_to_single = None;
    }
    if report.equal_to_single.is_some() {
        let (line, finite) = largest_line(&report.values);
        let last = report.text.trim_end().rfind('\n').map_or(0, |i| i + 1);
        report.text.insert_str(last, &line);
        if !finite {
            report.equal_to_single = Some(false);
        }
    }
    // the run of a conversion has counted already, with what went to and from its global model
    if report.traffic.is_some() {
        return report;
    }
    let measured: Vec<crate::exec::Measured> = report
        .measured
        .iter()
        .map(|&(interface, from, to, bytes, n)| crate::exec::Measured { interface, from, to, bytes_per_exchange: bytes, values_per_exchange: 0, exchanges: n, period_steps: 1, bytes: bytes * n })
        .collect();
    let (steps, summaries, corrections) = report.solve.as_ref().map_or((report.inferences.unwrap_or(report.steps), 0, 0), |s| (1, s.summaries, s.corrections));
    let counts = crate::traffic::RunCounts { steps, measured: &measured, summaries, corrections };
    let traffic = match step_rate {
        Some(rate) => crate::traffic::measured_traffic_at(plan, &counts, rate),
        None => crate::traffic::measured_traffic(plan, &counts),
    };
    record_traffic(&mut report, traffic);
    report
}

/// Puts the counted traffic into the report, or the reason why it could not be counted: into the statistics and
/// into the text, before its last line.
fn record_traffic(report: &mut RunReport, traffic: Result<crate::plan::Traffic, SplitError>) {
    match traffic {
        Ok(t) => report.traffic = Some(t),
        Err(e) => {
            // a run of no steps already says so
            if report.steps > 0 {
                let last = report.text.trim_end().rfind('\n').map_or(0, |i| i + 1);
                report.text.insert_str(last, &format!("the traffic could not be counted: {}\n", e.message));
            }
            report.traffic_error = Some(e);
        }
    }
}

pub(crate) fn digest(values: &[f64]) -> String {
    sha256_hex(&values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// How a problem's initial values are named in the output: `pattern "name"`, or `values from the file "name"`.
fn initial_name(pf: &ProblemFile) -> String {
    match &pf.initial_file {
        Some(f) => format!("values from the file {:?}", f.file),
        None => format!("pattern {:?}", pf.initial.name()),
    }
}

fn yes(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "NO"
    }
}

fn exec_error(e: crate::exec::ExecError) -> SplitError {
    SplitError::plan_invalid("REQ-EXC-2", "interfaces", format!("the plan could not be run as it stands: {e:?}"))
}

/// `dyne run out/`: runs the plan of an output directory. See the module's description for what runs and what
/// `verify_single` compares. A comparison that does not hold is reported in the result, not as an error.
pub fn run(dir: &Path, settings: &RunSettings) -> Result<RunReport, SplitError> {
    // the output of a conversion: the small models and the global model, each on its own values
    if let Some(r) = crate::sn::run::run_dir(dir, settings)? {
        let plan = PartitionPlan::from_json(&read_text(&dir.join("plan.json"))?)?;
        return Ok(finished(&plan, None, r));
    }
    // a part whose solver was replaced by a network (`dyne replace --solver`): the mixed run
    if let Some(r) = crate::sn::replace::run_dir(dir, settings.steps, settings.verify_single)? {
        let plan = PartitionPlan::from_json(&read_text(&dir.join("plan.json"))?)?;
        let measured = r
            .sent
            .iter()
            .map(|&(from, to, values)| (plan.interfaces.iter().find(|i| (i.a, i.b) == (from.min(to), from.max(to))).map_or(usize::MAX, |i| i.id), from, to, 8 * values, r.steps))
            .collect();
        return Ok(finished(&plan, None, RunReport { values_sha256: digest(&r.values), values: r.values, steps: r.steps, measured, equal_to_single: r.equal_to_single, text: r.text, ..RunReport::default() }));
    }
    let training = dir.join(TASK_FILE).exists();
    if !settings.input_ranges.is_empty() && !training && !dir.join("model.shapes").exists() {
        return Err(SplitError::bad_input("--input-range", "it is for the whole-number inputs of an ONNX model read as a graph of operators; this output directory holds another kind of input"));
    }
    if training {
        return run_training(dir, settings);
    }
    // An ONNX model: the plan and the model are all the run needs. The coupling graph is not read (for a model of
    // some thousand points it is by far the largest file of the directory, and reading it was most of the time
    // of a run). `model.shapes` is there when the model was read as a graph of operators; without it the model
    // is a dense chain read in a stream.
    if let Some(model) = onnx_of(dir)? {
        let plan = PartitionPlan::from_json(&read_text(&dir.join("plan.json"))?)?;
        let shapes_path = dir.join("model.shapes");
        if !shapes_path.exists() {
            return run_onnx(&plan, &crate::dense_stream::DenseStream::from_onnx_file(&model)?, settings);
        }
        if plan.mode != "exact" {
            return Err(SplitError::mode_unsupported(plan.mode.clone(), "a model read as a graph of operators runs in the synchronous mode (`exact`)"));
        }
        let graph = operators_of(&model, &read_text(&shapes_path)?, &plan)?;
        let units = units_of(dir, &plan, &graph)?;
        return run_operators(&plan, &graph, units.as_ref(), &model, settings);
    }
    if settings.inputs.is_some() || settings.outputs.is_some() {
        return Err(SplitError::mode_unsupported("exact", "--inputs and --outputs are for an ONNX model; this output directory holds another kind of input"));
    }
    run_read(dir, &read_output(dir)?, settings)
}

/// [`run`] for a plan that [`verify`] accepts: its error otherwise, before anything is computed. For a problem, a
/// network, a body or a graph the plan and the graph are read once for both.
pub fn run_verified(dir: &Path, settings: &RunSettings) -> Result<RunReport, SplitError> {
    let special = crate::sn::run::is_converted(dir) || crate::sn::inherit::is_inherited(dir) || dir.join(TASK_FILE).exists() || onnx_of(dir)?.is_some();
    if special || settings.inputs.is_some() || settings.outputs.is_some() || !settings.input_ranges.is_empty() {
        verify_to_run(dir)?;
        return run(dir, settings);
    }
    let out = read_output(dir)?;
    verify_read(dir, &out, true)?;
    if crate::sn::replace::solvers(dir, &out.plan)?.is_some() {
        return run(dir, settings);
    }
    run_read(dir, &out, settings)
}

/// The run of a problem, a network, a body or a graph whose plan and graph are read already.
fn run_read(dir: &Path, out: &Output, settings: &RunSettings) -> Result<RunReport, SplitError> {
    let (problem_path, model_path) = (dir.join("problem.toml"), dir.join("model.dynm"));
    let model = if problem_path.exists() {
        Model::Problem(crate::problem_file::read_file(&problem_path).map_err(SplitError::from)?)
    } else if model_path.exists() {
        Model::Network(std::fs::read(&model_path).map_err(|e| SplitError::io(&model_path, &e))?)
    } else if dir.join("body.xml").exists() {
        Model::None
    } else {
        Model::Graph
    };
    let resource_path = dir.join("resource.yaml");
    let resource = if resource_path.exists() { Some(read_text(&resource_path)?) } else { None };
    let mut report = run_plan(&out.plan, &out.graph, &model, resource.as_deref(), settings)?;
    // what was sent is what the plan's settings give (REQ-EXC-2). A solve ends when it has converged, not after a
    // number of steps the plan could know: there one exchange is compared
    if report.steps > 0 && !report.measured.is_empty() {
        let expected = |steps: u64| Ok::<_, SplitError>(out.plan.expected_exchange(&out.demand, &out.plan.exchange_table(&out.demand)?, steps));
        if report.solve.is_some() {
            let one: Vec<_> = report.measured.iter().map(|&(i, from, to, bytes, n)| (i, from, to, bytes, n.min(1))).collect();
            crate::verify_rules::exchanged_as_planned(&out.plan, &one, &expected(1)?)?;
        } else {
            crate::verify_rules::exchanged_as_planned(&out.plan, &report.measured, &expected(report.inferences.unwrap_or(report.steps))?)?;
        }
    }
    if settings.verify_single && out.plan.mode == "exact" && report.steps > 0 {
        // the parts' own modules, on simulated boards, must give the run's values
        if let Some(values) = crate::part_module::run_modules_of(dir, &out.plan, report.steps)? {
            let same = same_bits(&values, &report.values);
            let line = format!("the parts' modules on simulated boards give the same values bit for bit: {}\n", yes(same));
            // the comparison with one device stays the last line
            let last = report.text.trim_end().rfind('\n').map_or(0, |i| i + 1);
            report.text.insert_str(last, &line);
            report.equal_to_single = Some(report.equal_to_single == Some(true) && same);
        }
    }
    Ok(report)
}

/// `dyne run` on a plan of the task `train`: training steps on the plan's split (`--steps`, 1 by default), as
/// [`train`] takes them; nothing in the directory changes. The split is made again from the options the directory
/// keeps ([`TASK_FILE`]) and must be the plan's.
fn run_training(dir: &Path, settings: &RunSettings) -> Result<RunReport, SplitError> {
    if settings.outputs.is_some() {
        return Err(SplitError::mode_unsupported("task train", "--outputs is for inference; a training step gives losses and parameters (--stats)"));
    }
    let (plan, input, devices, split) = training_of(dir)?;
    // the hashes of the graph, the devices and the settings determine a plan; its interfaces are not compared,
    // because `dyne train` writes on them what a step sent
    // (where a part's state is saved is not the split's: a plan prepared for the loss of a device names it)
    let split_only = |p: &PartitionPlan| p.parts.iter().map(|x| x.without_saves()).collect::<Vec<_>>();
    let is_the_plan = |made: &PartitionPlan| {
        if split_only(made) != split_only(&plan) || made.input != plan.input {
            return Err(SplitError::plan_invalid("REQ-DET-1", "plan.json", format!("splitting the directory's model again with the options of {TASK_FILE} does not give it")));
        }
        Ok(())
    };
    let steps = TrainSettings { steps: settings.steps.unwrap_or(1), rate: settings.rate, input_seed: settings.input_seed, target_seed: settings.target_seed, verify_single: settings.verify_single, inputs: settings.inputs.clone(), input_ranges: settings.input_ranges.clone(), weights_on_disk: settings.weights_on_disk.clone(), save: settings.save.clone() };
    let (report, made, step_rate) = if let Input::Operators { .. } = input {
        // (the split is compared before the steps, and of it only what they need stays in memory)
        crate::operator_train::train_as_planned(input, &devices, &split, &steps, |_, made| is_the_plan(&made.plan))?
    } else {
        let report = train(&input, &devices, &split, &steps)?;
        is_the_plan(&report.partitioned.plan)?;
        let rate = crate::traffic::step_rate(&report.partitioned.demand);
        (report.steps(), report.partitioned.plan, rate)
    };
    let mut text = report.text.clone();
    text += &format!("{} parts ran {} steps; sha256 of the final values {}\n", plan.parts.len(), steps.steps, report.parameters_sha256);
    if let Some(v) = report.verified {
        text += &if split.train_guarantee.as_deref() == Some("deterministic") { format!("the same bits when the split run is repeated: {}\n", yes(v)) } else { format!("equal to one device bit for bit: {}\n", yes(v)) };
    }
    let traffic = Some(crate::traffic::training_traffic(&made, step_rate)?);
    Ok(RunReport { values_sha256: report.parameters_sha256.clone(), steps: steps.steps, equal_to_single: report.verified, text, traffic, training: Some(report.to_json(&split)), ..RunReport::default() })
}

/// The ONNX model of an output directory as its split read it: with the shapes that were fixed, or as a dense chain
/// read in a stream when the directory records none, and with the grain of `settings`.
pub(crate) fn model_input(dir: &Path, model: &Path, settings: &PartitionSettings) -> Result<Input, SplitError> {
    let shapes = dir.join("model.shapes");
    let mut input = if shapes.exists() { Input::read_onnx(model, &shapes_of(&read_text(&shapes)?)?)? } else { Input::read(model)? };
    if let Input::Operators { grain, .. } = &mut input {
        *grain = settings.grain;
    }
    Ok(input)
}

/// What an output directory for training holds: its plan, the model as the split read it, the devices, and the
/// settings of the split ([`TASK_FILE`]).
pub(crate) fn training_of(dir: &Path) -> Result<(PartitionPlan, Input, DeviceMapInput, PartitionSettings), SplitError> {
    let plan = PartitionPlan::from_json(&read_text(&dir.join("plan.json"))?)?;
    let (options, flags) = crate::sn::kept::options_of(TASK_FILE, &read_text(&dir.join(TASK_FILE))?)?;
    let options: Vec<(&str, &str)> = options.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
    let mut split = PartitionSettings { task: "train".to_string(), ..partition_settings(&options, &flags)? };
    split.parameters = split.parameters.map(|_| dir.join(PARAMETERS_FILE));
    let input = match onnx_of(dir)? {
        Some(model) => {
            let mut input = Input::read_onnx(&model, &shapes_of(&read_text(&dir.join("model.shapes"))?)?)?;
            split.choose_parameters(&mut input)?;
            if let Input::Operators { grain, .. } = &mut input {
                *grain = split.grain;
            }
            input
        }
        None => Input::read(&dir.join("model.dynm"))?,
    };
    let devices = match options.iter().find(|(k, _)| *k == "--devices" || *k == "--nodes") {
        Some((_, n)) => DeviceMapInput::from_arg(Some(n))?,
        None => DeviceMapInput::from_yaml(&read_text(&dir.join("device.yaml"))?)?,
    };
    Ok((plan, input, devices, split))
}

/// The operator graph of an output directory's model: with the shapes that were fixed, and with the parts another
/// runtime runs as the plan has them.
fn operators_of(model: &Path, shapes: &str, plan: &PartitionPlan) -> Result<std::boxed::Box<crate::opgraph::OpGraph>, SplitError> {
    let blocks = if plan.fallback_blocks.is_empty() { Vec::new() } else { crate::fallback::find_file(model)? };
    match Input::read_onnx_with(model, &shapes_of(shapes)?, &blocks)? {
        Input::Operators { graph, .. } => Ok(graph),
        _ => unreachable!("read_onnx_with gives an operator graph"),
    }
}

/// The unit of every point as an output directory records it; `None` when unit `p` is point `p`. The file must be
/// the one whose hash the plan's notes state ([`crate::opgrain::note`]).
fn units_of(dir: &Path, plan: &PartitionPlan, g: &crate::opgraph::OpGraph) -> Result<Option<RunList<u64>>, SplitError> {
    let path = dir.join(crate::opgrain::UNITS_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let text = read_text(&path)?;
    let units = crate::opgrain::units_from_text(&text, g)?;
    let hash = sha256_hex(text.as_bytes());
    if !plan.analysis.notes.iter().any(|n| n.contains(&hash)) {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", crate::opgrain::UNITS_FILE, "it is not the file whose SHA-256 the plan states"));
    }
    Ok(Some(units))
}

/// What a plan is run with.
enum Model {
    Problem(ProblemFile),
    Network(Vec<u8>),
    /// A graph of operators, the unit of every point when units are not points, and the model's file.
    Operators(std::boxed::Box<crate::opgraph::OpGraph>, Option<RunList<u64>>, PathBuf),
    /// A coupling graph given directly.
    Graph,
    /// A joint tree.
    None,
}

/// The runner of a model's fallback blocks, and the directory it works in, removed when this is dropped. A build
/// without the feature `onnxruntime` has none and says so when a block is to be run.
struct BlockRunner {
    runner: std::boxed::Box<dyn crate::fallback::Runner>,
    work: Option<PathBuf>,
}

impl BlockRunner {
    #[cfg(feature = "onnxruntime")]
    fn new(model: &Path) -> BlockRunner {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let work = std::env::temp_dir().join(format!("dyne-run-{}-{n}", std::process::id()));
        BlockRunner { runner: std::boxed::Box::new(crate::fallback_ort::OrtRunner::new(model, &work)), work: Some(work) }
    }
    #[cfg(not(feature = "onnxruntime"))]
    fn new(_model: &Path) -> BlockRunner {
        BlockRunner { runner: std::boxed::Box::new(crate::fallback::NoRunner), work: None }
    }
}

impl Drop for BlockRunner {
    fn drop(&mut self) {
        if let Some(work) = &self.work {
            let _ = std::fs::remove_dir_all(work);
        }
    }
}

/// One inference of an operator graph on the split a plan states ([`crate::oprun::turns::run_apart`]): each point on
/// the device of its part, and each part a thread with its own and received values; the inputs are the folder's or drawn from the seed ([`crate::model_inputs`]), in
/// the order of the model's inputs. `unit_of_point`: the plan's unit of every point (`None`: point
/// `p` is unit `p`); `model` is the model's file, which a runner of fallback blocks reads.
fn run_operators(plan: &PartitionPlan, g: &crate::opgraph::OpGraph, unit_of_point: Option<&RunList<u64>>, model: &Path, settings: &RunSettings) -> Result<RunReport, SplitError> {
    if plan.task == "train" {
        return Err(SplitError::mode_unsupported("task train", "this command runs one inference; a plan counted for training is run by training steps"));
    }
    if settings.steps.is_some_and(|s| s != 1) {
        return Err(SplitError::bad_input("--steps", "a model runs one inference: 1 step"));
    }
    let units = unit_of_point.map_or(g.points(), crate::opgrain::units_in);
    let mut part_of_unit = vec![usize::MAX; units];
    let blocks = BlockRunner::new(model);
    for part in &plan.parts {
        for &(a, b) in &part.units {
            for unit in a..=b {
                *part_of_unit.get_mut(unit as usize).ok_or_else(|| SplitError::plan_invalid("REQ-PLAN-1", format!("parts[{}].units", part.id), "a unit number beyond the model's units"))? = part.id;
            }
        }
    }
    let part_of_point: RunList<usize> = match unit_of_point {
        Some(units) => units.map(|&u| part_of_unit[u as usize]),
        None => part_of_unit.into_iter().collect(),
    };
    if part_of_point.runs().any(|r| *r.0 == usize::MAX) {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", "a point of the model is in no part"));
    }
    // the sets of inputs: one drawn from the seed, or those of the folder `--inputs` names
    let (sets, mut text) = match &settings.inputs {
        None => {
            let (inputs, held) = crate::model_inputs::drawn_inputs(g, settings.input_seed, &settings.input_ranges)?;
            (vec![(String::new(), inputs)], format!("model: one inference of the inputs of seed {} ({} points, {} outputs)\n{held}", settings.input_seed, g.points(), g.outputs.len()))
        }
        Some(folder) => {
            let sets = crate::model_inputs::given_inputs(g, folder)?;
            let text = format!("model: {} inferences of the inputs in {} ({} points, {} outputs)\n", sets.len(), folder.display(), g.points(), g.outputs.len());
            (sets, text)
        }
    };
    let devices = plan.parts.len();
    let mut values: Vec<f64> = Vec::new();
    let mut bytes = vec![0u64; devices * devices];
    let mut equal = settings.verify_single.then_some(true);
    let apart = g.fallback.is_empty();
    for (name, inputs) in &sets {
        // every part by itself; a model with parts that another runtime runs, in one computation that counts what the
        // parts would send
        let (outputs, ran, sent) = if apart {
            crate::oprun::turns::run_apart(g, &part_of_point, inputs)?
        } else {
            let split = crate::oprun::infer_split_with(g, &part_of_point, inputs, &*blocks.runner)?;
            (split.outputs, split.devices, split.bytes)
        };
        for a in 0..ran.min(devices) {
            for b in 0..ran.min(devices) {
                bytes[a * devices + b] += sent[a * ran + b];
            }
        }
        if settings.verify_single {
            let single = crate::oprun::infer_with(g, inputs, &*blocks.runner)?;
            // bit for bit; with a part another runtime runs, within the plan's tolerance
            let near = |x: &[f64], y: &[f64]| {
                let t = crate::fallback::TOLERANCE.0 as f64 / crate::fallback::TOLERANCE.1 as f64;
                x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits() || (a - b).abs() <= t * (1.0 + a.abs()))
            };
            let equal_data = |x: &[f64], y: &[f64]| if g.fallback.is_empty() { same_bits(x, y) } else { near(x, y) };
            let same = single.len() == outputs.len() && single.iter().zip(&outputs).all(|(x, y)| x.dims == y.dims && equal_data(&x.data, &y.data));
            equal = Some(equal == Some(true) && same);
        }
        if let Some(folder) = &settings.outputs {
            for (j, t) in outputs.iter().enumerate() {
                crate::error::write_file_atomic(&folder.join(name).join(format!("output_{j}.pb")), &t.to_bytes())?;
            }
        }
        let set_values: Vec<f64> = outputs.iter().flat_map(|t| t.data.iter().copied()).collect();
        if !name.is_empty() {
            text += &format!("inputs {name}: sha256 of the outputs {}\n", digest(&set_values));
        }
        values.extend(set_values);
    }
    let values_sha256 = digest(&values);
    text += &format!("{} parts ran 1 step{}; sha256 of the final values {values_sha256}\n", plan.parts.len(), by_itself(if apart { devices } else { 1 }));
    let fallback_runtime = blocks.runner.versions();
    if let Some(runtime) = &fallback_runtime {
        text += &format!("operators without an implementation of Dyne's own were run by {runtime}\n");
    }
    let mut measured = Vec::new();
    for a in 0..devices {
        for b in 0..devices {
            let sent = bytes[a * devices + b];
            if sent > 0 {
                let interface = plan.interfaces.iter().find(|i| (i.a, i.b) == (a.min(b), a.max(b))).map_or(usize::MAX, |i| i.id);
                text += &format!("part {a} to part {b}: {sent} bytes\n");
                measured.push((interface, a, b, sent / sets.len() as u64, sets.len() as u64));
            }
        }
    }
    if let Some(same) = equal {
        if !apart && devices > 1 {
            text += crate::oprun::ONE_COMPUTATION;
        }
        text += &if g.fallback.is_empty() {
            format!("equal to one device bit for bit: {}\n", yes(same))
        } else {
            format!("equal to one device within {}/{} x (1 + |x|): {}\n", crate::fallback::TOLERANCE.0, crate::fallback::TOLERANCE.1, yes(same))
        };
    }
    crate::verify_rules::exchanged_as_planned(plan, &measured, &planned_inferences(plan, sets.len() as u64))?;
    Ok(finished(plan, None, RunReport { values, values_sha256, steps: 1, inferences: Some(sets.len() as u64), measured, equal_to_single: equal, text, fallback_runtime, ..RunReport::default() }))
}

/// `dyne partition` and `dyne run` in one call, without files: runs the plan `part` of `input` as [`run`] would
/// run it from its output directory. The older command `dyne-split-run` uses this, so a problem gives the same
/// bits through every entry.
pub fn run_partitioned(input: &Input, part: &Partitioned, settings: &RunSettings) -> Result<RunReport, SplitError> {
    if let Input::Onnx { net, .. } = input {
        return run_onnx(&part.plan, net, settings);
    }
    let model = match input {
        Input::Problem { file, .. } => Model::Problem(file.clone()),
        Input::Network { bytes } => Model::Network(bytes.clone()),
        Input::Graph { .. } => Model::Graph,
        Input::Body { .. } | Input::Onnx { .. } => Model::None,
        Input::Operators { graph, path, .. } => Model::Operators(graph.clone(), unit_of_point(part).cloned(), path.clone()),
    };
    run_plan(&part.plan, graph_of(input, &PartitionSettings::default(), part)?.as_ref(), &model, Some(&part.resource_yaml), settings)
}

/// The fixed-point format of every device of a `resource.yaml` that names one (REQ-MAP-3), by device id.
fn fixed_devices(resource_yaml: &str) -> Result<Vec<(String, Q)>, SplitError> {
    let resource = crate::resource::Resource::parse(resource_yaml)?;
    let mut fixed = Vec::new();
    for d in &resource.devices {
        if let Some(q) = Q::of(&d.numeric)? {
            fixed.push((d.id.clone(), q));
        }
    }
    Ok(fixed)
}

/// The devices of a plan with the paths it was made for: the fastest ones, or, for a plan made with a power setting
/// that took them, those of least power (its interfaces state the networks, and its global component the devices, that a message passes).
pub(crate) struct Ways<'a> {
    devices: &'a crate::device_graph::DeviceGraph,
    least_power: bool,
}

impl<'a> Ways<'a> {
    pub(crate) fn of(plan: &PartitionPlan, devices: &'a crate::device_graph::DeviceGraph) -> Ways<'a> {
        let least = Ways { devices, least_power: true };
        let fast = Ways { devices, least_power: false };
        let fits = |ways: &Ways| {
            let route = |a: &str, b: &str| devices.device(a).zip(devices.device(b)).and_then(|(a, b)| ways.route(a, b));
            let same = |stated: &[String], mut passed: Vec<&str>| {
                let mut stated: Vec<&str> = stated.iter().map(String::as_str).collect();
                (stated.sort_unstable(), passed.sort_unstable());
                stated == passed
            };
            let networks = |r: &crate::device_graph::Route| r.networks.iter().map(|&k| devices.networks[k].id.as_str()).collect();
            let passed = |r: &crate::device_graph::Route| r.devices.iter().map(|&d| devices.devices[d].id.as_str()).collect();
            plan.interfaces.iter().all(|i| route(&plan.parts[i.a].device, &plan.parts[i.b].device).is_some_and(|r| same(&i.networks, networks(r))))
                && plan.global.iter().all(|g| plan.parts.iter().zip(&g.links).all(|(p, link)| route(&p.device, &g.device).is_some_and(|r| same(link, passed(r)))))
        };
        if !fits(&fast) && fits(&least) {
            least
        } else {
            fast
        }
    }

    fn route(&self, a: usize, b: usize) -> Option<&crate::device_graph::Route> {
        if self.least_power {
            self.devices.power_route(a, b)
        } else {
            self.devices.route(a, b)
        }
    }

    fn supply(&self) -> crate::matching::Supply {
        if self.least_power {
            crate::matching::Supply::from_device_graph_least_power(self.devices)
        } else {
            crate::matching::Supply::from_device_graph(self.devices)
        }
    }

    /// The networks a message from device `from` to device `to` crosses; none on one device, or without a path.
    pub(crate) fn networks(&self, from: &str, to: &str) -> Vec<String> {
        let route = self.devices.device(from).zip(self.devices.device(to)).and_then(|(a, b)| self.route(a, b));
        route.iter().flat_map(|r| &r.networks).map(|&k| self.devices.networks[k].id.clone()).collect()
    }

    /// For a message from device `from` to device `to` after `work` operations there, in steps of `dt` seconds:
    /// the delay of the path, and the time of the work (a slow device's values leave late).
    pub(crate) fn message(&self, from: &str, to: &str, work: u64, dt: Rational) -> Result<(Rational, Rational), SplitError> {
        let inexact = |what: &str| SplitError::bad_input("the step's length", format!("{what} / step does not fit an exact 128-bit fraction"));
        let device = |id: &str| self.devices.device(id).ok_or_else(|| SplitError::plan_invalid("REQ-PLAN-1", "parts[].device", format!("`{id}` is not a device of resource.yaml")));
        let (a, b) = (device(from)?, device(to)?);
        let route = self.route(a, b).ok_or_else(|| SplitError::plan_invalid("REQ-MAP-2", "resource.yaml", format!("there is no path between {from} and {to}")))?;
        let delay = self.devices.route_latency_s(route).and_then(|l| l.checked_div(dt)).ok_or_else(|| inexact("latency"))?;
        let time = Rational::from_int(work).checked_div(self.devices.devices[a].flops).and_then(|t| t.checked_div(dt)).ok_or_else(|| inexact("a part's computation time"))?;
        Ok((delay, time))
    }
}

/// The fixed-point format of every unit's device (`None`: floating point). The plan's part says whether the device
/// computes in its own format here: with `compute_format` it does not.
fn unit_formats(plan: &PartitionPlan, units: usize, fixed: &[(String, Q)]) -> Vec<Option<Q>> {
    let mut formats = vec![None; units];
    for part in &plan.parts {
        if let Some((_, q)) = fixed.iter().find(|(id, _)| *id == part.device && part.target.1.starts_with('q')) {
            for unit in part.units.iter().flat_map(|&(a, b)| a..=b) {
                formats[unit as usize] = Some(*q);
            }
        }
    }
    formats
}

/// What every part computes in, for the report of a run with parts in fixed point.
fn formats_text(plan: &PartitionPlan) -> String {
    let names: Vec<String> = plan.parts.iter().map(|p| format!("part {} on {}: {}", p.id, p.device, p.target.1)).collect();
    format!("number formats: {}\n", names.join("; "))
}

/// The bound of the fixed-point conversion after `steps` steps, with what it assumes (24.1 item 13).
fn bound_text(model: &crate::fixed_run::MixedDiffusion, steps: u64) -> Result<String, SplitError> {
    Ok(format!(
        "fixed point rounds to the nearest; bound of the difference from 64-bit floating point after {steps} steps: {:e} (assumed magnitude of the values {:e}; guide value, no bound: steps x operations x half a unit = {:e})\n",
        model.error_bound(steps)?,
        model.magnitude(),
        model.bound_guide(steps)
    ))
}

/// Why that bound proves nothing, when it is not smaller than the values it is about.
fn useless_bound(model: &crate::fixed_run::MixedDiffusion, steps: u64) -> Result<Option<String>, SplitError> {
    let (bound, size) = (model.error_bound(steps)?, model.magnitude());
    Ok((bound >= size).then(|| format!("the bound {bound:e} is not smaller than the assumed magnitude of the values {size:e}, so it says nothing about how good the result is; a format with more bits after the point has a smaller one")))
}

/// Per flow of `table`: [`Ways::message`] between the two parts' devices.
fn lateness(plan: &PartitionPlan, table: &crate::exec::ExchangeTable, ways: &Ways, dt: Rational) -> Result<(Vec<Rational>, Vec<Rational>), SplitError> {
    let times = table.flows.iter().map(|f| ways.message(&plan.parts[f.from].device, &plan.parts[f.to].device, plan.parts[f.from].compute, dt));
    Ok(times.collect::<Result<Vec<_>, _>>()?.into_iter().unzip())
}

/// What the realtime run of a problem sent: `(interface, from part, to part, bytes of one message, messages)`. The
/// values are the run's own count, never the plan's bytes, so that comparing the two says something (REQ-EXC-2). A
/// value takes 4 bytes where both parts compute in f32, else 8; a module's messages hold 64-bit numbers.
fn messages_sent(plan: &PartitionPlan, deliveries: &[crate::realtime_run::Delivery]) -> Vec<(usize, usize, usize, u64, u64)> {
    let single = |p: usize| plan.parts[p].target.1 == "f32" && plan.parts[p].module.is_none();
    deliveries.iter().map(|d| (d.interface, d.from, d.to, d.values * if single(d.from) && single(d.to) { 4 } else { 8 }, d.sent)).collect()
}

/// The lines about the messages of a realtime run.
fn deliveries_text(deliveries: &[crate::realtime_run::Delivery], delay: &[Rational], compute: &[Rational]) -> String {
    let mut text = String::new();
    for ((d, steps_late), work) in deliveries.iter().zip(delay).zip(compute) {
        text += &format!(
            "interface {}, part {} to part {}: {} sent, {} late, {} lost, {} steps on an older value (delay {} steps, computation {:.3e} steps)\n",
            d.interface, d.from, d.to, d.sent, d.late, d.lost, d.stale_steps, crate::device_map::decimal(*steps_late), work.to_f64()
        );
    }
    text
}

/// A plan of the mode `realtime` whose coupling graph was given directly ([`crate::realtime_run::run_graph_realtime`]):
/// there is no update rule, so every unit puts out its step number at its own rate, and what is shown is the
/// split, the messages and their times. By default at least 100 steps, in whole periods of the exchanges, because
/// only then the measured traffic is the plan's. A global component of units of the graph exchanges summaries and
/// answers with every part ([`crate::realtime_run::run_graph_realtime_with_global`]). There is nothing to compare with one device: no output depends
/// on what is received.
fn run_graph(plan: &PartitionPlan, out: &Output, resource_yaml: Option<&str>, settings: &RunSettings) -> Result<RunReport, SplitError> {
    let unsupported = |why: &str| SplitError::mode_unsupported("realtime", why.to_string());
    if settings.verify_single {
        return Err(unsupported("a coupling graph given directly has no values that depend on the split, so there is nothing for --verify-single to compare"));
    }
    let resource_yaml = resource_yaml.ok_or_else(|| unsupported("the realtime run needs the output directory's resource.yaml for the networks' latencies"))?;
    let devices = crate::resource::Resource::parse(resource_yaml)?.graph();
    let ways = Ways::of(plan, &devices);
    let table = plan.exchange_table(&out.demand)?;
    let rate = crate::traffic::step_rate(&out.demand);
    let dt = Rational::ONE.checked_div(rate).ok_or_else(|| SplitError::bad_input("graph.dcg", "no unit has a rate above zero"))?;
    let period = crate::realtime_run::whole_period_of(plan, &table).unwrap_or(1).max(1);
    let steps = settings.steps.unwrap_or(100u64.div_ceil(period).saturating_mul(period));
    let (delay, compute) = lateness(plan, &table, &ways, dt)?;
    let arrival = |exchange: usize, s: u64| Some(crate::realtime_run::arrival_time(delay[exchange], compute[exchange], s));
    let run = match &plan.global {
        None => crate::realtime_run::run_graph_realtime(plan, &out.demand, steps, &arrival)?,
        Some(g) => {
            // a summary leaves after its part's computation, the answer after the global units'
            let work = g.units.iter().flat_map(|&(a, b)| a..=b).try_fold(0u64, |s, u| s.checked_add(out.demand.units.get(u as usize)?.compute));
            let work = work.ok_or_else(|| SplitError::plan_invalid("REQ-PLAN-1", "global.units", "a unit that the graph does not have, or work beyond 64 bits"))?;
            let both = plan.parts.iter().map(|p| Ok([ways.message(&p.device, &g.device, p.compute, dt)?, ways.message(&g.device, &p.device, work, dt)?]));
            let both = both.collect::<Result<Vec<_>, SplitError>>()?;
            let summary = |part: usize, direction: crate::realtime_run::SummaryWay, s: u64| {
                let (delay, compute) = both[part][usize::from(direction == crate::realtime_run::SummaryWay::Down)];
                Some(crate::realtime_run::arrival_time(delay, compute, s))
            };
            crate::realtime_run::run_graph_realtime_with_global(plan, &out.demand, steps, &arrival, &summary)?
        }
    };
    let values_sha256 = digest(&run.values);
    let mut text = format!("coupling graph given directly: {steps} steps of {} s, every unit puts out its step number at its own rate\n", dt.text());
    text += "mode realtime: a message arrives after its sender's computation and its path's latency\n";
    text += &format!("{} parts ran {steps} steps; sha256 of the final values {values_sha256}\n", plan.parts.len());
    text += &deliveries_text(&run.deliveries, &delay, &compute);
    // one exchange's bytes may differ from another's (units of several rates), so the traffic is taken from the bytes
    for s in &run.summaries {
        text += &format!(
            "part {} and the global component on {}: {} summaries of {} bytes, {} answers of {} bytes, {} late, {} lost; the newest answer is of round {}\n",
            s.part, plan.global.as_ref().map_or("", |g| &g.device), s.summaries, s.summary_bytes, s.corrections, s.correction_bytes, s.late, s.lost, s.newest_answer
        );
    }
    let traffic = crate::traffic::graph_traffic(plan, &run, &ways.supply(), rate);
    let measured = run.measured.iter().map(|m| (m.interface, m.from, m.to, m.bytes_per_exchange, m.exchanges)).collect();
    let mut report = RunReport { values: run.values, values_sha256, steps, measured, text, ..RunReport::default() };
    record_traffic(&mut report, traffic);
    Ok(report)
}

/// The most steps a realtime run of a network takes unless it is told a number.
const REALTIME_STEPS: u64 = 100_000;

/// The realtime run of a dense network (a `.dynm` file; REQ-EX-2): one step computes every row once from the newest
/// values that have arrived, on the same input all the time, so the output follows `layers` steps behind, and
/// later where messages are late. Without `--steps` the run is long enough for the slowest message to pass every
/// layer. **The network's output** is compared with the finished inference on one device, not all units together: the
/// inputs never change and would hide a wrong output.
fn run_network_realtime(plan: &PartitionPlan, out: &Output, bytes: &[u8], resource_yaml: Option<&str>, settings: &RunSettings) -> Result<RunReport, SplitError> {
    let resource_yaml = resource_yaml.ok_or_else(|| SplitError::mode_unsupported("realtime", "the realtime run needs the output directory's resource.yaml for the networks' latencies"))?;
    let devices = crate::resource::Resource::parse(resource_yaml)?.graph();
    let m = load_network(bytes, "model.dynm")?;
    let model = crate::mlp_model::MlpVertices::new(&m, numbers(m.n_in(), settings.input_seed));
    let model = if out.graph.blocks().iter().any(|b| b.nonzero.is_some()) { model.pruned() } else { model };
    let layers = model.steps();
    let problem = out.demand.problem();
    let table = plan.exchange_table(&out.demand)?;
    let rate = crate::traffic::step_rate(&out.demand);
    let dt = Rational::ONE.checked_div(rate).ok_or_else(|| SplitError::bad_input("graph.dcg", "no unit has a rate above zero"))?;
    let (delay, compute) = lateness(plan, &table, &Ways::of(plan, &devices), dt)?;
    let arrival = |exchange: usize, s: u64| Some(crate::realtime_run::arrival_time(delay[exchange], compute[exchange], s));
    let latest = (0..table.flows.len()).filter_map(|i| arrival(i, 0)).max().unwrap_or(0);
    // after so many steps every value has passed every layer, whatever was late
    let enough = layers.saturating_mul(latest.saturating_add(1));
    if settings.steps.is_none() && enough > REALTIME_STEPS {
        return Err(SplitError::bad_input("--steps", format!("messages arrive up to {latest} steps late, so the output needs {enough} steps; state the number of steps to run that many")));
    }
    let steps = settings.steps.unwrap_or(enough);
    let tolerance = crate::realtime_run::plan_tolerance(plan)?;
    let run = crate::realtime_run::run_model_realtime(&problem, &table, &model, steps, &crate::realtime_run::RealtimeOptions { tolerance, arrival: &arrival })?;
    let single = crate::exec::run_table_single(&problem, &table, &model, layers).map_err(exec_error)?;
    let error = crate::realtime_run::relative_l2(model.output(&run.values), model.output(&single.values));
    let within = error <= tolerance;
    let values_sha256 = digest(&run.values);
    let mut text = format!("network: {layers} layers, {steps} steps on the input of seed {}\n", settings.input_seed);
    text += "mode realtime: every part goes on with the newest values that have arrived; a message arrives after its sender's computation and its path's latency\n";
    if steps < enough {
        text += &format!("note: messages arrive up to {latest} steps late, so the output is sure to be computed from the input only after {enough} steps, and these are {steps}\n");
    }
    text += &format!("{} parts ran {steps} steps; sha256 of the final values {values_sha256}\n", plan.parts.len());
    text += &deliveries_text(&run.deliveries, &delay, &compute);
    // (a network has a data type of its own, whatever the devices')
    let reference = dense_of(bytes, "model.dynm")?.numeric().name();
    text += &single_device_text(&reference);
    text += &format!(
        "relative L2 difference of all units from one device at the same step: {:e} (largest over the steps {:e})\nrelative L2 difference of the output from one device's inference: {error:e}; within the tolerance {tolerance:e}: {}\n",
        run.final_error,
        run.worst_error,
        yes(within)
    );
    // (one direction of an interface can be several flows)
    let measured = run.deliveries.iter().zip(&table.flows).map(|(d, f)| (d.interface, d.from, d.to, table.flow_bytes(&problem, f), d.sent)).collect();
    Ok(finished(plan, Some(rate), RunReport { values: run.values, values_sha256, steps, measured, equal_to_single: settings.verify_single.then_some(within), single_device_format: Some(reference.to_string()), text, ..RunReport::default() }))
}

/// The format of the one device a realtime run in `formats` is compared with: the parts' own, or `f64` where they differ or
/// one computes in fixed point.
fn single_device_format(formats: &crate::formats::Formats) -> crate::builtin_run::Arithmetic {
    match formats {
        crate::formats::Formats::Floats(all) if all.windows(2).all(|x| x[0] == x[1]) => all.first().copied().unwrap_or_default(),
        _ => crate::builtin_run::Arithmetic::F64,
    }
}

/// The global model that balances what the parts of `file` exchange, for its plan. `E_MODE_UNSUPPORTED` for an equation
/// or a form of it that has no such balance.
fn balance_of(file: &ProblemFile, every: u64) -> Result<crate::plan::Gathering, SplitError> {
    let no = |why: String| SplitError::mode_unsupported("--convert-mode solvers", why);
    if file.kind == "poisson" {
        return Err(no("a Poisson problem has a global component of its own: split it without --ai-mode".to_string()));
    }
    let Some((quantity, can_grow)) = crate::balance::quantity_of(&file.kind) else {
        return Err(no(format!("no balance is worked out for {:?}; it is for heat, advection_upwind, lbm, wave and vibration", file.kind)));
    };
    if file.instance.local_time_steps {
        return Err(no("places with time steps of their own exchange more often than once a step, and this is not balanced yet".to_string()));
    }
    if !file.velocity_schedule.entries.is_empty() || file.kind == "advection_upwind" && crate::realtime_run::transport_solver(file).is_err() {
        return Err(no("this flow is not balanced yet: it changes during the run, or has solid cells or a speed per place".to_string()));
    }
    Ok(crate::plan::Gathering::flux_balance(every, quantity, can_grow))
}

/// What the global model of a structure made only of solvers did, in words. Every difference is against one device.
fn balance_text(device: &str, every: u64, b: &crate::balance::Balance) -> String {
    let sum = |f: &dyn Fn(&crate::balance::Exchanges) -> u64| b.exchanges.iter().map(f).sum::<u64>();
    let mut text = format!(
        "the global model on {device} balanced what the parts exchange every {every} steps: {} summaries, {} answers, {} late, {} lost; largest change of a cell: {:e}\n",
        sum(&|e| e.summaries),
        sum(&|e| e.corrections),
        sum(&|e| e.late),
        sum(&|e| e.lost),
        b.largest_correction
    );
    if let Some(s) = b.seen() {
        text += &format!("the whole before step {}, as the global model saw it: total {:e}, values from {:e} to {:e}\n", s.step, s.total, s.least, s.largest);
    }
    text
}

/// The bytes the parts and a balancing global model sent each other in a run.
fn with_balance(traffic: crate::plan::Traffic, plan: &PartitionPlan, b: &crate::balance::Balance, steps: u64, supply: &crate::matching::Supply, rate: Rational) -> Result<crate::plan::Traffic, SplitError> {
    let bytes = |p: usize| {
        let (up, down) = crate::balance::numbers(plan.interfaces.iter().filter(|i| i.a == p || i.b == p).count() as u64);
        8 * (u128::from(up * b.exchanges[p].summaries) + u128::from(down * b.exchanges[p].corrections))
    };
    let sent: Vec<(usize, u128)> = (0..plan.parts.len()).map(|p| (p, bytes(p))).collect();
    crate::traffic::with_summaries(traffic, plan, &sent, steps, supply, rate)
}

/// The line that says it.
pub(crate) fn single_device_text(format: &str) -> String {
    format!("number format of the one device compared with: {format}\n")
}

/// The run of a plan of the mode `realtime` (REQ-EX-2): every part advances by its own clock and uses the newest
/// values that have arrived; a message sent for a step arrives after the latency of the path between the two
/// devices, as `resource.yaml` gives it ([`crate::realtime_run::arrival_after`]). The final state is compared with
/// the run on one device by its relative L2 difference against the plan's tolerance
/// (`guarantees.equivalence.tolerance`).
fn run_realtime(plan: &PartitionPlan, out: &Output, model: &Model, resource_yaml: Option<&str>, settings: &RunSettings) -> Result<RunReport, SplitError> {
    let unsupported = |why: &str| SplitError::mode_unsupported("realtime", why.to_string());
    if let Model::Graph = model {
        return run_graph(plan, out, resource_yaml, settings);
    }
    if let Model::Network(bytes) = model {
        return run_network_realtime(plan, out, bytes, resource_yaml, settings);
    }
    let Model::Problem(pf) = model else {
        return Err(unsupported("the realtime run is for the built-in heat, wave, vibration, lbm, advection_upwind and poisson problems, dense networks from a .dynm file and coupling graphs; this plan has none of them"));
    };
    crate::formats::problem_run(plan, &pf.kind)?;
    let resource_yaml = resource_yaml.ok_or_else(|| unsupported("the realtime run needs the output directory's resource.yaml for the networks' latencies"))?;
    let devices = crate::resource::Resource::parse(resource_yaml)?.graph();
    let n = pf.instance.grid.iter().map(|&g| g as usize).product::<usize>();
    if out.graph.len() != n && !runs_around_walls(&pf.kind) {
        return Err(unsupported("solid cells have no arithmetic in this command"));
    }
    if pf.kind == "poisson" {
        return run_poisson_realtime(plan, out, pf, &devices, settings);
    }
    let initial: Vec<f64> = pf.start()?;
    let steps = settings.steps.unwrap_or(pf.steps);
    let formats = crate::formats::problem_run(plan, &pf.kind)?;
    let reference = single_device_format(&formats).name();
    // (transport by a flow sends values, whatever the form)
    if pf.kind != "advection_upwind" {
        crate::builtin_run::check_form(&pf.kind, plan)?;
    }
    let table = plan.exchange_table(&out.demand)?;
    let (delay, compute) = lateness(plan, &table, &Ways::of(plan, &devices), pf.instance.dt)?;
    let arrival = |exchange: usize, s: u64| Some(crate::realtime_run::arrival_time(delay[exchange], compute[exchange], s));
    // the tolerance is the plan's (guarantees.equivalence.tolerance); a plan without one has the run's default
    let tolerance = plan.guarantees.equivalence_tolerance.map_or(crate::realtime_run::TOLERANCE, |t| t.to_f64());
    let options = crate::realtime_run::RealtimeOptions { tolerance, arrival: &arrival };
    let mut conversion = String::new();
    // a structure made only of solvers: its global model
    let balancing = plan.global.as_ref().filter(|g| g.kind == crate::balance::KIND);
    let to_global = match balancing {
        Some(g) => to_and_from(plan, &g.device, &Ways::of(plan, &devices), pf.instance.dt)?,
        None => Vec::new(),
    };
    let summary = summary_arrival(&to_global);
    let mut balanced = None;
    let run = match formats {
        crate::formats::Formats::WithFixed if balancing.is_some() => return Err(unsupported("parts in fixed point do not balance what they exchange yet")),
        crate::formats::Formats::Floats(arithmetic) if balancing.is_some() => {
            let o = crate::balance::BalanceOptions { every: balancing.map_or(1, |g| g.period_steps), arrival: &summary };
            let (run, b) = if pf.kind == "advection_upwind" {
                crate::realtime_run::run_transport_realtime_balanced(&arithmetic, pf, &table, steps, &options, &o)?
            } else {
                crate::realtime_run::run_builtin_realtime_balanced(&arithmetic, &pf.kind, &pf.instance, &initial, &table, steps, &options, &o)?
            };
            balanced = Some(b);
            run
        }
        crate::formats::Formats::WithFixed => {
            let model = crate::fixed_run::MixedDiffusion::new(pf, unit_formats(plan, n, &fixed_devices(resource_yaml)?))?;
            conversion = formats_text(plan) + &bound_text(&model, steps)?;
            if let Some(why) = useless_bound(&model, steps)? {
                conversion += &format!("{why}\n");
            }
            conversion += "the bound is of the conversion alone: against the same run, with the same messages, in 64-bit floating point\n";
            crate::realtime_run::run_heat_realtime_fixed(&model, &pf.instance, &initial, &table, steps, &options)?
        }
        crate::formats::Formats::Floats(arithmetic) if pf.kind == "advection_upwind" => crate::realtime_run::run_transport_realtime(&arithmetic, pf, &table, steps, &options)?,
        crate::formats::Formats::Floats(arithmetic) => crate::realtime_run::run_builtin_realtime_in(&arithmetic, &pf.kind, &pf.instance, &initial, &table, steps, &options)?,
    };
    let values = run.states.last().cloned().unwrap_or(initial);
    let values_sha256 = digest(&values);
    let mut text = format!("problem: {}, {} steps, initial {}\n", pf.kind, steps, initial_name(&pf));
    text += &conversion;
    text += "mode realtime: every part goes on with the newest values that have arrived; a message arrives after its sender's computation and its path's latency\n";
    text += &format!("{} parts ran {steps} steps; sha256 of the final values {values_sha256}\n", plan.parts.len());
    text += &deliveries_text(&run.deliveries, &delay, &compute);
    if let (Some(g), Some(b)) = (balancing, &balanced) {
        text += &balance_text(&g.device, g.period_steps, b);
    }
    text += &single_device_text(reference);
    text += &format!(
        "relative L2 difference of the final state from one device: {:e} (largest over the steps {:e}); within the tolerance {:e}: {}\n",
        run.final_error,
        run.worst_error,
        run.tolerance,
        yes(run.within)
    );
    let measured = messages_sent(plan, &run.deliveries);
    let rate = crate::traffic::step_rate(&out.demand);
    let mut report = finished(plan, Some(rate), RunReport { values, values_sha256, steps, measured, equal_to_single: settings.verify_single.then_some(run.within), single_device_format: Some(reference.to_string()), text, ..RunReport::default() });
    count_balance(&mut report, plan, balanced.as_ref(), &Ways::of(plan, &devices).supply(), rate)?;
    Ok(report)
}

/// For every part, the delay and the computing time of a message to the global component on `device` and of its answer, in
/// steps of `dt`. What the component computes counts as no time.
fn to_and_from(plan: &PartitionPlan, device: &str, ways: &Ways, dt: Rational) -> Result<Vec<[(Rational, Rational); 2]>, SplitError> {
    plan.parts.iter().map(|p| Ok([ways.message(&p.device, device, p.compute, dt)?, ways.message(device, &p.device, 0, dt)?])).collect()
}

/// When a message between a part and the global component is there ([`to_and_from`]).
fn summary_arrival(both: &[[(Rational, Rational); 2]]) -> impl Fn(usize, crate::realtime_run::SummaryWay, u64) -> Option<u64> + '_ {
    |part, way, s| {
        let (delay, compute) = both[part][usize::from(way == crate::realtime_run::SummaryWay::Down)];
        Some(crate::realtime_run::arrival_time(delay, compute, s))
    }
}

/// Adds what a balancing global model and the parts sent each other to a report's traffic.
fn count_balance(report: &mut RunReport, plan: &PartitionPlan, balance: Option<&crate::balance::Balance>, supply: &crate::matching::Supply, rate: Rational) -> Result<(), SplitError> {
    let Some(b) = balance else { return Ok(()) };
    if let Some(t) = report.traffic.take() {
        report.traffic = Some(with_balance(t, plan, b, report.steps, supply, rate)?);
    }
    Ok(())
}

/// A synchronous run's global model that balances what the parts exchange ([`crate::balance`]): the same steps with the
/// parts' own reckoning of what flows over their borders and every message in time. It must give `states` bit for bit and
/// nothing back: anything else is a fault of the run.
fn balanced_in_time(plan: &PartitionPlan, pf: &ProblemFile, arithmetic: crate::builtin_run::Arithmetic, initial: &[f64], table: &crate::exec::ExchangeTable, steps: u64, last: &[f64]) -> Result<Option<crate::balance::Balance>, SplitError> {
    let Some(g) = plan.global.as_ref().filter(|g| g.kind == crate::balance::KIND) else { return Ok(None) };
    let options = crate::realtime_run::RealtimeOptions { tolerance: 0.0, arrival: &|_, s| Some(s) };
    let o = crate::balance::BalanceOptions { every: g.period_steps, arrival: &|_, _, s| Some(s) };
    let formats = vec![arithmetic; table.parts];
    let (run, b) = if pf.kind == "advection_upwind" {
        crate::realtime_run::run_transport_realtime_balanced(&formats, pf, table, steps, &options, &o)?
    } else {
        crate::realtime_run::run_builtin_realtime_balanced(&formats, &pf.kind, &pf.instance, initial, table, steps, &options, &o)?
    };
    if b.largest_correction != 0.0 || run.states.last().is_some_and(|x| !same_bits(x, last)) {
        return Err(SplitError::plan_invalid("REQ-SP-4", "global", "in the synchronous mode the parts' sums of what they exchange do not agree: a message was damaged, or a part computes something else"));
    }
    Ok(Some(b))
}

/// Whether the run of the equation `kind` takes a shape with solid cells: the built-in solvers of
/// [`crate::builtin_run`] do, in floating point.
fn runs_around_walls(kind: &str) -> bool {
    ["heat", "wave", "vibration", "lbm"].contains(&kind)
}

/// The time of one round of a solve by iteration in realtime mode: one is due once a step, or as often as the plan counts.
pub(crate) fn round_seconds(plan: &PartitionPlan, dt: Rational) -> Result<Rational, SplitError> {
    let counted = plan.solver.and_then(|s| s.counted_rounds).unwrap_or(1);
    dt.checked_div(Rational::from_int(counted)).ok_or_else(|| SplitError::bad_input("--set solve_rounds", "the time of one round does not fit an exact 128-bit fraction"))
}

/// The realtime run of a Poisson problem ([`crate::global_realtime`]): one round of the solve per time step of the problem,
/// until the global component finds the residual within the plan's tolerance.
fn run_poisson_realtime(plan: &PartitionPlan, out: &Output, pf: &ProblemFile, devices: &crate::device_graph::DeviceGraph, settings: &RunSettings) -> Result<RunReport, SplitError> {
    crate::solvers::check_poisson(&pf.instance)?;
    crate::solvers::check_poisson_source(pf)?;
    if settings.steps.is_some_and(|s| s != 1) {
        return Err(SplitError::bad_input("--steps", "a Poisson problem is solved once, by iteration: 1 step (--set solve_max_exchanges=N of `dyne partition` bounds the iterations)"));
    }
    let dt = round_seconds(plan, pf.instance.dt)?;
    let ways = Ways::of(plan, devices);
    let table = plan.exchange_table(&out.demand)?;
    let (delay, compute) = lateness(plan, &table, &ways, dt)?;
    let arrival = |exchange: usize, s: u64| Some(crate::realtime_run::arrival_time(delay[exchange], compute[exchange], s));
    // a summary leaves after its part's computation; the coarse solve is small and counts as no time
    let both: Vec<[(Rational, Rational); 2]> = match &plan.global {
        Some(g) => plan.parts.iter().map(|p| Ok([ways.message(&p.device, &g.device, p.compute, dt)?, ways.message(&g.device, &p.device, 0, dt)?])).collect::<Result<_, SplitError>>()?,
        None => Vec::new(),
    };
    let summary = |part: usize, way: crate::realtime_run::SummaryWay, s: u64| {
        let (delay, compute) = both[part][usize::from(way == crate::realtime_run::SummaryWay::Down)];
        Some(crate::realtime_run::arrival_time(delay, compute, s))
    };
    let options = crate::realtime_run::RealtimeOptions { tolerance: crate::realtime_run::plan_tolerance(plan)?, arrival: &arrival };
    let run = crate::global_realtime::solve_plan_realtime(&out.demand, plan, &crate::solvers::poisson_rhs(pf), &options, &summary)?;
    let (tolerance, max_exchanges) = crate::global::convergence_of(plan);
    let values_sha256 = digest(&run.values);
    let mut text = format!("problem: {}, solved by iteration, one round every {} s, initial {}\n", pf.kind, dt.text(), initial_name(pf));
    text += "mode realtime: every part goes on with the newest values that have arrived; a message arrives after its sender's computation and its path's latency\n";
    text += &format!("{} parts ran {} rounds ({} sweeps, {} corrections by the global component), residual within the plan's tolerance: {}\n", plan.parts.len(), run.iterations, run.sweeps, run.corrected, yes(run.converged));
    text += &format!("sha256 of the final values {values_sha256}\n");
    text += &deliveries_text(&run.deliveries, &delay, &compute);
    for s in &run.summaries {
        text += &format!("part {} and the global component on {}: {} summaries, {} answers, {} late, {} lost\n", s.part, plan.global.as_ref().map_or("", |g| &g.device), s.summaries, s.corrections, s.late, s.lost);
    }
    if run.converged && !run.within {
        text += &format!("the solves end at a residual, and on this grid that leaves a larger difference: split again with a smaller tolerance than {tolerance:e} (--set solve_tolerance), in f64 if the devices compute in f32\n");
    }
    if !run.converged {
        text += &format!("{}\n", crate::global::why_not_converged(&out.demand, plan, &crate::solvers::poisson_rhs(pf), &run.values, run.residual_max)?);
    }
    let reference = single_device_format(&crate::formats::problem_run(plan, &pf.kind)?).name();
    text += &single_device_text(reference);
    text += &format!(
        "relative L2 difference from the solve on one device ({} sweeps{}): {:e}; within the tolerance {:e}: {}\n",
        run.single_sweeps,
        if run.single_converged { "" } else { ", not converged" },
        run.error,
        options.tolerance,
        yes(run.within)
    );
    let measured = messages_sent(plan, &run.deliveries);
    let solve = SolveStats {
        converged: run.converged,
        tolerance,
        max_exchanges,
        iterations: run.iterations,
        sweeps: run.sweeps,
        residual_max: run.residual_max,
        global: plan.global.is_some(),
        summaries: run.summaries.iter().map(|s| s.summaries).sum(),
        corrections: run.summaries.iter().map(|s| s.corrections).sum(),
        without_global: None,
    };
    let equal_to_single = settings.verify_single.then_some(run.converged && run.within);
    Ok(finished(plan, Some(crate::traffic::step_rate(&out.demand)), RunReport { values: run.values, values_sha256, steps: 1, measured, equal_to_single, single_device_format: Some(reference.to_string()), text, solve: Some(solve), ..RunReport::default() }))
}

fn run_plan(plan: &PartitionPlan, graph: &CouplingGraph, model: &Model, resource_yaml: Option<&str>, settings: &RunSettings) -> Result<RunReport, SplitError> {
    let fixed = &resource_yaml.map(fixed_devices).transpose()?.unwrap_or_default()[..];
    if let Model::Operators(g, units, path) = model {
        if plan.mode != "exact" {
            return Err(SplitError::mode_unsupported(plan.mode.clone(), "a model read as a graph of operators runs in the synchronous mode (`exact`)"));
        }
        return run_operators(plan, g, units.as_ref(), path, settings);
    }
    let network = if let Model::Network(bytes) = model { Some(bytes.as_slice()) } else { None };
    let mut out = Output { plan: plan.clone(), graph: GraphOf::Read(graph.clone()), demand: Demand::from_graph(&expanded(graph, network)?), blocks_only: false };
    out.demand.values_in_device_format = matches!(model, Model::Problem(_));
    match plan.mode.as_str() {
        "exact" => {}
        "realtime" => return run_realtime(plan, &out, model, resource_yaml, settings),
        other => return Err(SplitError::mode_unsupported(other.to_string(), "this command runs plans of the synchronous mode (`exact`) and of the realtime mode (`realtime`)")),
    }
    let table = out.plan.exchange_table(&out.demand)?;
    // (the run counts a value in f32 with 4 bytes; the messages of a part that is a module hold 64-bit numbers)
    let wide = |a: usize, b: usize| [a, b].iter().all(|&p| plan.parts[p].target.1 == "f32") && [a, b].iter().any(|&p| plan.parts[p].module.is_some());
    let as_measured = |m: &[crate::exec::Measured]| m.iter().map(|m| (m.interface, m.from, m.to, m.bytes_per_exchange * if wide(m.from, m.to) { 2 } else { 1 }, m.exchanges)).collect::<Vec<_>>();
    let mut text = String::new();
    let (values, steps, measured, equal);
    let mut fixed_check: Option<bool> = None;
    // why the bound of a fixed-point run proves nothing, when it does not
    let mut no_bound: Option<String> = None;
    let (mut solve, mut substeps): (Option<SolveStats>, Option<u32>) = (None, None);
    let mut inferences = None;
    let mut single_device_format = None;
    let mut balanced = None;
    if let Model::Problem(pf) = model {
        // a problem has no data type of its own: every part computes in its device's format, or nothing runs
        let arithmetic = match crate::formats::problem_run(plan, &pf.kind)? {
            crate::formats::Formats::Floats(all) => all.first().copied().unwrap_or_default(),
            crate::formats::Formats::WithFixed => crate::builtin_run::Arithmetic::F64,
        };
        let n = pf.instance.grid.iter().map(|&g| g as usize).product::<usize>();
        let pattern: Vec<f64> = pf.initial_state()?;
        steps = settings.steps.unwrap_or(pf.steps);
        single_device_format = Some(arithmetic.name().to_string());
        text += &format!("problem: {}, {} steps, initial {}\n", pf.kind, steps, initial_name(&pf));
        if arithmetic != crate::builtin_run::Arithmetic::F64 {
            text += &format!("number format of all devices, and of the one device compared with: {}\n", arithmetic.name());
        }
        let formats = unit_formats(&out.plan, out.graph.len(), fixed);
        match pf.kind.as_str() {
            _ if formats.iter().any(Option::is_some) => {
                // parts on fixed-point devices: the converted step, compared by its bound (see `fixed_run`)
                let model = crate::fixed_run::MixedDiffusion::new(pf, formats)?;
                let problem = out.demand.problem();
                let split = crate::builtin_run::run_heat_fixed(&model, &pf.instance, &pattern, &table, steps)?;
                let ran = split.states.last().cloned().unwrap_or_else(|| (0..n).map(|v| crate::exec::VertexModel::init(&model, v)).collect());
                let bound = model.error_bound(steps)?;
                text += &formats_text(&out.plan);
                text += &bound_text(&model, steps)?;
                if !bound.is_finite() {
                    return Err(SplitError::mode_unsupported("exact", format!("the fixed-point format is too coarse for {steps} steps: the difference from floating point has no finite bound")));
                }
                no_bound = useless_bound(&model, steps)?;
                fixed_check = if settings.verify_single {
                    let floating = crate::exec::run_table_single(&problem, &table, &model.floating(), steps).map_err(exec_error)?;
                    let again = crate::exec::run_table_single(&problem, &table, &model, steps).map_err(exec_error)?;
                    let largest = floating.values.iter().zip(&ran).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    let (diff2, ref2) = crate::norm::difference_squares(ran.iter().copied().zip(floating.values.iter().copied()));
                    let relative = if ref2 > 0.0 { (diff2 / ref2).sqrt() } else { diff2.sqrt() };
                    text += &format!("largest difference from one device in 64-bit floating point: {largest:e}; relative L2 difference: {relative:e}\n");
                    text += &format!("equal to the same number formats on one device bit for bit: {}\n", yes(same_bits(&again.values, &ran)));
                    Some(largest <= bound && same_bits(&again.values, &ran))
                } else {
                    None
                };
                equal = fixed_check;
                measured = as_measured(&split.measured);
                values = ran;
            }
            "heat" if pf.instance.local_time_steps && crate::template::check_stability(&pf.template(), &pf.instance, true)?.max_substeps > 1 => {
                // places that take small steps of their own within one step (REQ-ST-5)
                crate::builtin_run::check_form(&pf.kind, &out.plan)?;
                crate::formats::check_f64(plan, "the run of \"heat\" with local time steps")?;
                let split = crate::multirate_run::run_heat_multirate(&pf.instance, &pattern, Some(&table), steps)?;
                let most = split.substeps.iter().copied().max().unwrap_or(1);
                let least = split.substeps.iter().copied().filter(|&m| m > 1).min().unwrap_or(1);
                let small = if least == most { most.to_string() } else { format!("{least} to {most}") };
                text += &format!("local time steps: {} of {} places take {small} small steps within one step\n", split.substeps.iter().filter(|&&m| m > 1).count(), split.substeps.len());
                substeps = Some(most);
                equal = if settings.verify_single {
                    let single = crate::multirate_run::run_heat_multirate_single(&pf.instance, &pattern, steps)?;
                    Some(single.len() == split.states.len() && single.iter().zip(&split.states).all(|(a, b)| same_bits(a, b)))
                } else {
                    None
                };
                measured = as_measured(&split.measured);
                values = split.states.last().cloned().unwrap_or(pattern);
            }
            "heat" | "wave" | "vibration" | "lbm" => {
                let initial: Vec<f64> = pf.start()?;
                // a plan counted in another form than this run exchanges in stops here with E_PLAN_INVALID
                let split = crate::builtin_run::run_builtin_plan(&pf.kind, &pf.instance, &initial, &out.plan, &out.demand, steps)?;
                values = split.states.last().cloned().unwrap_or(initial.clone());
                balanced = balanced_in_time(plan, pf, arithmetic, &initial, &table, steps, &values)?;
                measured = as_measured(&split.measured);
                equal = if settings.verify_single {
                    let single = crate::builtin_run::run_builtin_single_in(arithmetic, &pf.kind, &pf.instance, &initial, steps)?;
                    Some(single.len() == split.states.len() && single.iter().zip(&split.states).all(|(a, b)| same_bits(a, b)))
                } else {
                    None
                };
            }
            "poisson" => {
                crate::solvers::check_poisson(&pf.instance)?;
                crate::solvers::check_poisson_source(pf)?;
                if settings.steps.is_some_and(|s| s != 1) {
                    return Err(SplitError::bad_input("--steps", "a Poisson problem is solved once, by iteration: 1 step (--set solve_max_exchanges=N of `dyne partition` bounds the iterations)"));
                }
                let rhs = crate::solvers::poisson_rhs(pf);
                let global = out.plan.global.is_some();
                let solved = crate::global::solve_plan(&out.demand, &out.plan, &rhs, global)?;
                text += &format!(
                    "solved by iteration{}: {} iterations ({} sweeps), residual within the plan's tolerance: {}\n",
                    if global { " with the global component" } else { "" },
                    solved.iterations,
                    solved.sweeps,
                    yes(solved.converged)
                );
                if !solved.converged {
                    text += &format!("{}\n", crate::global::why_not_converged(&out.demand, &out.plan, &rhs, &solved.values, solved.residual_max)?);
                }
                // the settings the solve ended by: the plan's
                let (tolerance, max_exchanges) = crate::global::convergence_of(&out.plan);
                let mut stats = SolveStats {
                    converged: solved.converged,
                    tolerance,
                    max_exchanges,
                    iterations: solved.iterations,
                    sweeps: solved.sweeps,
                    residual_max: solved.residual_max,
                    global,
                    summaries: solved.summaries,
                    corrections: solved.corrections,
                    without_global: None,
                };
                equal = if settings.verify_single {
                    // with a global component: the same two-level iteration on one device; without: the plain one
                    let (single, sweeps_or_rounds, single_ok) = if global { crate::global::solve_two_level_single(&out.demand, &out.plan, &rhs)? } else { crate::global::solve_single_in(arithmetic, &out.demand, &rhs, tolerance, max_exchanges) };
                    let same = single_ok == solved.converged && same_bits(&single, &solved.values);
                    let mut within = true;
                    if global {
                        let plain = crate::global::solve_plan(&out.demand, &out.plan, &rhs, false)?;
                        stats.without_global = Some((plain.iterations, plain.converged));
                        text += &format!("equal to the same iteration on one device ({sweeps_or_rounds} iterations) bit for bit: {}\n", yes(same));
                        text += &format!("iterations with the global component: {}; without its correction: {}{}\n", solved.iterations, plain.iterations, if plain.converged { "" } else { " (not converged)" });
                        // without the correction it is the plain iteration, bit for bit the one of one device
                        let error = crate::realtime_run::relative_l2(&solved.values, &plain.values);
                        text += &format!("relative L2 difference from the plain solve on one device: {error:e}; ");
                        match out.plan.guarantees.equivalence_tolerance {
                            // (a solve cut short has no residual to rest a bound on)
                            _ if !(solved.converged && plain.converged) => text += "not compared with the plan's bound: a solve did not converge\n",
                            None => text += "the plan has no bound for it (analysis.notes says why)\n",
                            Some(bound) => {
                                within = error <= bound.to_f64();
                                text += &format!("within the plan's bound {:e}: {}\n", bound.to_f64(), yes(within));
                            }
                        }
                    }
                    Some(solved.converged && same && within)
                } else {
                    None
                };
                solve = Some(stats);
                measured = as_measured(&solved.measured);
                values = solved.values;
            }
            "advection_upwind" if !pf.velocity_schedule.entries.is_empty() => {
                // a flow that changes during the run: the interfaces switch to the both-ways exchange of the plan when it reverses
                let reversed = out.plan.exchange_table_both_ways(&out.demand)?;
                let split = crate::flow_run::run_advection_tables_in(arithmetic, &pf.instance, &pf.velocity_schedule, &pattern, &table, Some(&reversed), steps)?;
                for sw in &split.switches {
                    text += &format!("step {}: parts {} and {} exchange both ways from here on (the flow reversed)\n", sw.step, sw.a, sw.b);
                }
                equal = if settings.verify_single {
                    let single = crate::flow_run::run_advection_single_in(arithmetic, &pf.instance, &pf.velocity_schedule, &pattern, steps)?;
                    Some(single.len() == split.states.len() && single.iter().zip(&split.states).all(|(a, b)| same_bits(a, b)))
                } else {
                    None
                };
                measured = split.measured.iter().map(|m| (m.interface.unwrap_or(usize::MAX), m.from, m.to, m.bytes_per_exchange * if wide(m.from, m.to) { 2 } else { 1 }, m.exchanges)).collect();
                values = split.states.last().cloned().unwrap_or(pattern);
            }
            _ => {
                let model = GridSolver::new(pf)?.in_arithmetic(arithmetic);
                let mut problem = out.demand.problem();
                // (a synchronous run has one format on all parts)
                let single = arithmetic == crate::builtin_run::Arithmetic::F32;
                problem.vertices.iter_mut().for_each(|v| v.out_bytes = crate::matching::sent_bytes(v.out_bytes, single));
                let split = crate::threads::run_threads_table(&problem, &table, &model, steps).map_err(exec_error)?;
                equal = if settings.verify_single {
                    let single = crate::exec::run_table_single(&problem, &table, &model, steps).map_err(exec_error)?;
                    Some(same_bits(&single.values, &split.run.values))
                } else {
                    None
                };
                measured = as_measured(&split.measured);
                values = split.run.values;
                // (transport by a constant flow)
                balanced = balanced_in_time(plan, pf, arithmetic, &pattern, &table, steps, &values)?;
            }
        }
    } else if let Model::Network(bytes) = model {
        let m = load_network(bytes, "model.dynm")?;
        let x = numbers(m.n_in(), settings.input_seed);
        // the plan's graph says whether the terms of weight zero are left out
        let pruned = graph.blocks().iter().any(|b| b.nonzero.is_some());
        let model = crate::mlp_model::MlpVertices::new(&m, x.clone()).layer_by_layer();
        let model = if pruned { model.pruned() } else { model };
        let table = model.each_value_once(&table);
        inferences = Some(1);
        steps = model.steps();
        if settings.steps.is_some_and(|s| s != steps) {
            return Err(SplitError::bad_input("--steps", format!("a network of {steps} layers runs {steps} steps (one inference)")));
        }
        text += &format!("network: one inference ({steps} steps) of the input of seed {}\n", settings.input_seed);
        let problem = out.demand.problem();
        let split = crate::threads::run_threads_table(&problem, &table, &model, steps).map_err(exec_error)?;
        equal = if settings.verify_single {
            let single = crate::exec::run_table_single(&problem, &table, &model, steps).map_err(exec_error)?;
            // mlp-core reads every weight: its result is a reference only for a model that does too
            let mut reference = vec![0.0; m.n_out()];
            let evaluated = load_network(bytes, "model.dynm")?.eval_point(&x, &mut reference) == m.n_out() as i32;
            Some(evaluated && same_bits(&single.values, &split.run.values) && (pruned || same_bits(model.output(&split.run.values), &reference)))
        } else {
            None
        };
        measured = as_measured(&split.measured);
        values = split.run.values;
    } else {
        return Err(SplitError::mode_unsupported("exact", "there is a plan but no model to run (a coupling graph or a joint tree has no arithmetic)"));
    }
    let values_sha256 = digest(&values);
    text += &format!("{} parts ran {steps} steps; sha256 of the final values {values_sha256}\n", out.plan.parts.len());
    for (interface, from, to, bytes, exchanges) in &measured {
        text += &format!("interface {interface}, part {from} to part {to}: {exchanges} exchanges of {bytes} bytes\n");
    }
    if let (Some(g), Some(b)) = (&plan.global, &balanced) {
        text += &balance_text(&g.device, g.period_steps, b);
    }
    if let (Some(why), None) = (&no_bound, fixed_check) {
        text += &format!("{why}\n");
    }
    if let Some(e) = fixed_check {
        text += &match no_bound {
            Some(why) => format!("within the bound of the fixed-point conversion: {}, but {why}\n", yes(e)),
            None => format!("within the bound of the fixed-point conversion: {}\n", yes(e)),
        };
    } else if let Some(e) = equal {
        if out.plan.global.is_some() && balanced.is_none() {
            // another iteration than on one device: not the same bits (the plan's equivalence is a tolerance)
            text += &format!("with a global component the comparison is the plan's residual tolerance: {}\n", yes(e));
        } else {
            text += &format!("equal to one device bit for bit: {}\n", yes(e));
        }
    }
    let rate = crate::traffic::step_rate(&out.demand);
    let mut report = finished(plan, Some(rate), RunReport { values, values_sha256, steps, measured, equal_to_single: equal, single_device_format, text, solve, substeps, inferences, ..RunReport::default() });
    if let (Some(_), Some(text)) = (&balanced, resource_yaml) {
        let devices = crate::resource::Resource::parse(text)?.graph();
        count_balance(&mut report, plan, balanced.as_ref(), &Ways::of(plan, &devices).supply(), rate)?;
    }
    Ok(report)
}

/// What [`run_tiled_lbm`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TiledReport {
    /// SHA-256 of the state after the last step: the 19 populations (9 on a 2D grid) of every cell in grid order, each as its eight
    /// bytes, low byte first.
    pub sha256: String,
    pub steps: u64,
    /// The device map generated for the regions (`node0` … on `lan`).
    pub device_yaml: String,
    /// `(from region, to region, bytes per step)`.
    pub traffic: Vec<(usize, usize, u64)>,
    /// With `verify_single`: whether the run on one device has the same digest.
    pub equal_to_single: Option<bool>,
    pub text: String,
}

/// `dyne run <problem.toml> --parts NxMxK`: a lattice Boltzmann problem too large to plan cell by cell (a room of
/// millions of cells), split over as many devices as the product of `parts` and run with only a digest of the last
/// state kept ([`crate::lbm_blocks`]).
///
/// `--parts` is the shorthand of the device map: that many identical devices on one wired network, generated by
/// [`DeviceMapInput::from_nodes`]. The matcher splits the coupling graph of blocks of cells over them; only the number
/// of devices counts, not how it is written as a product. The
/// arithmetic and the digest are those of the built-in `lbm`; the initial density is `1 + 0.01 × pattern`, at rest,
/// as in [`run`]. `E_BAD_INPUT` if the problem is not `lbm` on a 2D or 3D grid (`parts` has one number per axis; a third one of 1 is taken on a 2D grid).
pub fn run_tiled_lbm(problem: &Path, parts: impl AsRef<[usize]>, steps: Option<u64>, verify_single: bool) -> Result<TiledReport, SplitError> {
    let pf = crate::problem_file::read_file(problem).map_err(SplitError::from)?;
    if pf.kind != "lbm" || !matches!(pf.instance.grid.len(), 2 | 3) {
        return Err(SplitError::bad_input(problem.display().to_string(), "`dyne run <problem> --parts` runs an lbm problem on a 2D or 3D grid; plan other problems with `dyne partition`"));
    }
    let parts = parts.as_ref();
    if parts.contains(&0) {
        return Err(SplitError::bad_input("--parts", "every number of parts must be at least 1"));
    }
    let axes = pf.instance.grid.len();
    if parts.len() != axes && !(axes == 2 && parts.len() == 3 && parts[2] == 1) {
        return Err(SplitError::bad_input("--parts", format!("one number per axis of the grid, which has {axes}: {}", if axes == 2 { "NxM" } else { "NxMxK" })));
    }
    let grid = crate::lbm_digest::grid3(&pf.instance);
    let regions = parts.iter().product::<usize>();
    let devices = DeviceMapInput::from_nodes(regions)?;
    // blocks of cells as units: smaller ones for a small room, so that every device has some to choose from
    let mut edge = crate::lbm_blocks::BLOCK_EDGE;
    while edge > 1 && grid.iter().map(|n| n.div_ceil(edge)).product::<usize>() < 8 * regions {
        edge /= 2;
    }
    let (blocks, made) = crate::lbm_blocks::plan_blocks(&pf.instance, edge, &devices, &Settings::default(), &PlanOptions::default())?;
    let steps = steps.unwrap_or(pf.steps);
    // a file of initial values is read whole; a pattern is computed cell by cell, so that a room of millions of
    // cells needs no list of them
    let from_file = if pf.initial_file.is_some() { Some(pf.initial_state()?) } else { None };
    let density = |cell: usize| {
        1.0 + 0.01 * match &from_file {
            Some(values) => values[cell],
            None => pf.initial.value(&pf.instance.grid, [cell % grid[0], cell / grid[0] % grid[1], cell / (grid[0] * grid[1])]),
        }
    };
    let split = crate::lbm_blocks::run_blocks(&pf.instance, &blocks, &made, &density, steps, 0)?;
    let equal = if verify_single { Some(crate::lbm_digest::run_lbm_digest_single(&pf.instance, &density, steps, 0)?.sha256 == split.sha256) } else { None };
    let per_step: u64 = split.traffic.iter().map(|t| t.2).sum();
    let mut text = format!(
        "problem: lbm, grid {} = {} cells, {steps} steps, initial {}\n",
        pf.instance.grid.iter().map(|n| format!("{n}")).collect::<Vec<_>>().join("x"),
        grid[0] * grid[1] * grid[2],
        initial_name(&pf)
    );
    text += &format!(
        "split by the matcher: {} blocks of at most {} cells over {regions} devices of the generated device map (node0 to node{} on one wired network), {} interfaces\n",
        blocks.boxes.len(),
        vec![format!("{edge}"); pf.instance.grid.len()].join("x"),
        regions - 1,
        made.plan.interfaces.len()
    );
    text += &format!("{} pairs of parts exchange, {per_step} bytes per step in all\n", split.traffic.len());
    text += &format!("sha256 of the final populations {}\n", split.sha256);
    if let Some(e) = equal {
        text += &format!("equal to one device bit for bit: {}\n", yes(e));
    }
    Ok(TiledReport { sha256: split.sha256, steps, device_yaml: devices.yaml, traffic: split.traffic, equal_to_single: equal, text })
}

/// `dyne onnx-coverage <model.onnx>`: one line per operator the model uses, sorted by name,
///
/// ```text
/// <operator>\t<count>\t<supported|unsupported>\tinference:<yes|no>\ttraining:<yes|no>\t<status>
/// ```
///
/// The sixth column is how the operator is carried out ([`crate::onnx_ops::Status`]): `own_training` (Dyne's
/// own implementation, inference and training), `own_inference` (Dyne's own, inference only), `decomposed` (into
/// operators Dyne has), `fallback` (handed to another runtime) or `impossible`.
///
/// The third column says whether a split runs the operator's inference (the same as the fourth; it is the column
/// the command has always had). The fifth says whether a split also runs its training (REQ-TASK-2). Then two
/// lines: `supported for inference: S of K kinds; for training: T of K kinds`, and last, as before,
/// `supported kinds: <supported>/<used>` (for inference).
///
/// The table of supported operators is [`crate::onnx_ops`]'s. The command ends with status 0 also when an
/// operator is unsupported: it is a list; `dyne partition` is what stops with `E_UNSUPPORTED_OP`.
pub fn onnx_coverage(path: &Path) -> Result<String, SplitError> {
    let coverage = crate::onnx_ops::scan_file(path)?;
    let yes_no = |b: bool| if b { "yes" } else { "no" };
    let mut text = String::new();
    for o in &coverage.ops {
        text += &format!(
            "{}\t{}\t{}\tinference:{}\ttraining:{}\t{}\n",
            o.op,
            o.count,
            if o.supported { "supported" } else { "unsupported" },
            yes_no(o.supported),
            yes_no(o.training),
            // one word each, so that the columns stay separated by tabs alone
            match o.status {
                crate::onnx_ops::Status::OwnTraining => "own_training",
                crate::onnx_ops::Status::OwnInference => "own_inference",
                crate::onnx_ops::Status::Decomposed => "decomposed",
                crate::onnx_ops::Status::Fallback => "fallback",
                crate::onnx_ops::Status::Impossible => "impossible",
            }
        );
    }
    let kinds = coverage.ops.len();
    let supported = coverage.ops.iter().filter(|o| o.supported).count();
    let trained = coverage.ops.iter().filter(|o| o.training).count();
    text += &format!("supported for inference: {supported} of {kinds} kinds; for training: {trained} of {kinds} kinds\n");
    text += &format!("supported kinds: {supported}/{kinds}\n");
    Ok(text)
}

/// The settings of `dyne train` besides those of the split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainSettings {
    /// The training steps to run (1 by default).
    pub steps: u64,
    /// The learning rate, exact (`1/100` by default); it is used as the nearest `f64`.
    pub rate: Rational,
    /// The seeds of the batch: the inputs and the targets are numbers between −1 and 1 drawn from them, the same
    /// batch at every step (1 and 2 by default).
    pub input_seed: u64,
    pub target_seed: u64,
    /// Also run every step on one device and compare.
    pub verify_single: bool,
    /// For a model read as a graph of operators: the folder of the batch's inputs (`input_<i>.pb`, one set) in place
    /// of the drawn ones; the targets stay drawn from their seed. Without it, the ranges its whole-number inputs
    /// are drawn from ([`crate::model_inputs`]).
    pub inputs: Option<PathBuf>,
    pub input_ranges: Vec<InputRange>,
    /// For a model read as a graph of operators: the parameters are not held in memory. A step reads each from its file
    /// while an operator needs it, and writes the updated ones, with the optimizer's state, into a new file, whose name
    /// begins with this path. The files are removed at the end and after an error; an interrupted process leaves them. The
    /// same bits, for a model that does not fit into memory.
    pub weights_on_disk: Option<PathBuf>,
    /// Save the parameters and the optimizer's state from time to time ([`crate::saves`]). Not together with a comparison.
    pub save: Option<crate::saves::SaveSettings>,
}

impl Default for TrainSettings {
    fn default() -> Self {
        TrainSettings { steps: 1, rate: Rational::new(1, 100).expect("a small fraction"), input_seed: 1, target_seed: 2, verify_single: false, inputs: None, input_ranges: Vec::new(), weights_on_disk: None, save: None }
    }
}

/// Whether everything a training run computed was finite. Two runs that both blow up have the same bits; that is
/// not a training step that keeps its guarantee.
#[derive(Default)]
pub(crate) struct Finite {
    first: Option<(usize, &'static str)>,
}

impl Finite {
    /// Looks at step `step` (from 1) of the split run.
    pub(crate) fn look<'a>(&mut self, step: usize, loss: f64, gradients: impl Iterator<Item = &'a f64>, mut updated: impl Iterator<Item = &'a f64>) {
        if self.first.is_some() {
            return;
        }
        let what = if !loss.is_finite() {
            "the loss"
        } else if !{ gradients }.all(|x| x.is_finite()) {
            "a gradient"
        } else if !updated.all(|x| x.is_finite()) {
            "a parameter after the update"
        } else {
            return;
        };
        self.first = Some((step, what));
    }

    pub(crate) fn holds(&self) -> bool {
        self.first.is_none()
    }

    /// The line that says so; empty when everything was finite.
    pub(crate) fn text(&self) -> String {
        self.first.map_or(String::new(), |(step, what)| format!("not finite: {what} in step {step}; such a run is never counted as equal to one device\n"))
    }
}

/// What `dyne train` did.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainReport {
    /// The split, with the plan's interfaces carrying the last step's forward and backward bytes.
    pub partitioned: Partitioned,
    /// The loss before each step (the mean of the squared errors).
    pub losses: Vec<f64>,
    /// SHA-256 of every weight and bias after the last step (layer by layer, the weights then the biases, each as
    /// its eight bytes, low byte first).
    pub parameters_sha256: String,
    /// With `verify_single`: for the guarantee `bit_exact`, whether every step's gradients, updated parameters
    /// and optimizer state had the bits of the step on one device; for `deterministic`, whether a second split
    /// run gave the same bits. Never true when a loss, a gradient or a parameter was not finite. `None` without it.
    pub verified: Option<bool>,
    /// The difference from one device after the last step (REQ-TASK-3): measured with `verify_single`, and always
    /// under the guarantee `deterministic`.
    pub difference: Option<crate::train::Difference>,
    /// The largest difference from one device over the steps, measured when `difference` is.
    pub largest_difference: Option<crate::train::Difference>,
    /// Under the guarantee `deterministic`, the largest difference of one step from the step of one device that starts from
    /// the same parameters and optimizer state: what `guarantees.training_step_tolerance` bounds.
    pub largest_step_difference: Option<crate::train::Difference>,
    /// What the last step sent, by interface.
    pub sent: Vec<StepTraffic>,
    /// The lines the command prints.
    pub text: String,
}

/// What a step sent over every interface of the plan; `forward` and `backward`: `[from * devices + to]`.
pub(crate) fn sent_by_interface(plan: &PartitionPlan, devices: usize, forward: &[u64], backward: &[u64]) -> Vec<StepTraffic> {
    let of = |bytes: &[u64], a: usize, b: usize| if a < devices && b < devices { bytes[a * devices + b] } else { 0 };
    plan.interfaces.iter().map(|i| {
        let (fa, fb, ba, bb) = (of(forward, i.a, i.b), of(forward, i.b, i.a), of(backward, i.a, i.b), of(backward, i.b, i.a));
        StepTraffic { interface: i.id, a_to_b: fa + ba, b_to_a: fb + bb, forward: fa + fb, backward: ba + bb }
    }).collect()
}

/// What one training step sends over an interface: the same bytes by direction and by what they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepTraffic {
    pub interface: usize,
    pub a_to_b: u64,
    pub b_to_a: u64,
    /// values and updated parameters, and gradient terms or their sums; both directions together
    pub forward: u64,
    pub backward: u64,
}

/// What training steps gave, without the split they ran on: the fields of [`TrainReport`].
#[derive(Clone, Debug)]
pub(crate) struct TrainSteps {
    pub losses: Vec<f64>,
    pub parameters_sha256: String,
    pub verified: Option<bool>,
    pub difference: Option<crate::train::Difference>,
    pub largest_difference: Option<crate::train::Difference>,
    pub largest_step_difference: Option<crate::train::Difference>,
    pub sent: Vec<StepTraffic>,
    pub text: String,
}

impl TrainReport {
    pub(crate) fn steps(&self) -> TrainSteps {
        TrainSteps { losses: self.losses.clone(), parameters_sha256: self.parameters_sha256.clone(), verified: self.verified, difference: self.difference, largest_difference: self.largest_difference, largest_step_difference: self.largest_step_difference, sent: self.sent.clone(), text: self.text.clone() }
    }

    /// The run as one line of JSON (`training.json` in the output directory): `batch`, `difference` (from one
    /// device after the last step: `loss_relative` and `parameters_relative_l2`, or null when it was not measured),
    /// `guarantee`, `interfaces` (what the last step sent over each: `bytes_a_to_b`, `bytes_b_to_a`, and the same bytes as
    /// `forward_bytes`, `backward_bytes`), `largest_difference` (the same over all steps), `largest_step_difference` (of one
    /// step from the same state, under `deterministic`), `losses`, `optimizer`,
    /// `parameters_sha256`, `steps`, `verified` (true, false or null), keys in alphabetical order.
    pub fn to_json(&self, settings: &PartitionSettings) -> String {
        self.steps().to_json(settings)
    }
}

impl TrainSteps {
    /// See [`TrainReport::to_json`].
    pub(crate) fn to_json(&self, settings: &PartitionSettings) -> String {
        let number = |x: f64| if x.is_finite() { format!("{x:?}") } else { "null".to_string() };
        let of = |d: &Option<crate::train::Difference>| d.as_ref().map_or("null".to_string(), |d| format!("{{\"loss_relative\":{},\"parameters_relative_l2\":{}}}", number(d.loss_relative), number(d.parameters_relative_l2)));
        let (difference, largest, in_one_step) = (of(&self.difference), of(&self.largest_difference), of(&self.largest_step_difference));
        let sent: Vec<String> = self.sent.iter().map(|s| format!("{{\"backward_bytes\":{},\"bytes_a_to_b\":{},\"bytes_b_to_a\":{},\"forward_bytes\":{},\"interface\":{}}}", s.backward, s.a_to_b, s.b_to_a, s.forward, s.interface)).collect();
        let losses: Vec<String> = self.losses.iter().map(|l| if l.is_finite() { format!("{l:?}") } else { "null".to_string() }).collect();
        format!(
            "{{\"batch\":{},\"difference\":{difference},\"guarantee\":\"{}\",\"interfaces\":[{}],\"largest_difference\":{largest},\"largest_step_difference\":{in_one_step},\"losses\":[{}],\"optimizer\":\"{}\",\"parameters_sha256\":\"{}\",\"steps\":{},\"verified\":{}}}\n",
            settings.batch,
            settings.train_guarantee.as_deref().unwrap_or("bit_exact"),
            sent.join(","),
            losses.join(","),
            settings.optimizer,
            self.parameters_sha256,
            self.losses.len(),
            self.verified.map_or("null".to_string(), |v| v.to_string())
        )
    }
}

/// The lines on how far training under `deterministic` is from one device.
pub(crate) fn differences_text(last: &crate::train::Difference, largest: &crate::train::Difference) -> String {
    let line = |what: &str, d: &crate::train::Difference| format!("{what}: loss {:e} relative, parameters {:e} relative L2\n", d.loss_relative, d.parameters_relative_l2);
    line("difference from one device after the last step", last) + &line("largest difference from one device", largest)
}

/// The line on the largest difference of a single step ([`crate::train::TrainGuarantee::step_tolerance`]).
pub(crate) fn step_difference_text(largest: &crate::train::Difference) -> String {
    format!("largest difference of one step from the same parameters: loss {:e} relative, parameters {:e} relative L2; at most 1e-6 is allowed\n", largest.loss_relative, largest.parameters_relative_l2)
}

fn parameters_digest(net: &crate::dense::Network) -> String {
    let mut bytes = Vec::new();
    for layer in &net.layers {
        for x in layer.w.iter().chain(&layer.bias) {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    sha256_hex(&bytes)
}

/// `dyne train`: splits a network for training ([`partition`] with the task `train`) and runs training steps on
/// that split ([`crate::train::train_step_on_plan`]): the mean of the squared errors on one fixed batch, the
/// optimizer of the settings. The batch is `settings.batch` samples drawn from the two seeds. After the last
/// step the plan's interfaces carry what that step sent forward and backward.
///
/// With `verify_single` every step is also taken on one device ([`crate::train::train_step`]) from the same
/// network and state: under the guarantee `bit_exact` the gradients, the updated parameters and the optimizer's
/// state must have the same bits; under `deterministic` a second split run must give the same bits, and the
/// difference from one device is reported ([`crate::train::difference`]): after the last step, and the largest of
/// the steps. Under `deterministic` that difference is measured without `verify_single` too (REQ-TASK-3), which
/// takes the step on one device every time.
///
/// `E_MODE_UNSUPPORTED` for an input that is not a network; the errors of the split and of the step otherwise
/// (`E_INFEASIBLE_MEMORY` with what the training memory is made of, `E_UNSUPPORTED_OP` for an output clip).
pub fn train(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings, run: &TrainSettings) -> Result<TrainReport, SplitError> {
    use crate::train::{train_step, train_step_on_plan, Hyper, OptimizerState, TrainGuarantee};
    let settings = PartitionSettings { task: "train".to_string(), ..settings.clone() };
    if let Input::Operators { .. } = input {
        return crate::operator_train::train(input, devices, &settings, run);
    }
    let Input::Network { bytes } = input else {
        return Err(SplitError::mode_unsupported("task train", "training is run for a network (a .dynm file); this input has no training step"));
    };
    if run.inputs.is_some() || !run.input_ranges.is_empty() {
        return Err(SplitError::bad_input("command line", "--inputs and --input-range are for an ONNX model; a .dynm network's batch is drawn from --input-seed"));
    }
    if run.weights_on_disk.is_some() {
        return Err(SplitError::bad_input("--weights-on-disk", "it is for an ONNX model: a .dynm network is trained in memory"));
    }
    if run.steps == 0 {
        return Err(SplitError::bad_input("--steps", "at least one step"));
    }
    let rate = run.rate.to_f64();
    let guarantee = TrainGuarantee::from_name(settings.train_guarantee.as_deref().unwrap_or("bit_exact"))
        .ok_or_else(|| SplitError::bad_input("--train-guarantee", "bit_exact or deterministic"))?;
    let optimizer = settings.optimizer()?;
    let mut part = partition_alone(input, devices, &settings)?;
    let start = crate::dense::Network::from_mlp(&*load_network(bytes, "model")?)?;
    let (n_in, n_out) = (start.layers.first().map_or(0, |l| l.n_in), start.layers.last().map_or(0, |l| l.n_out));
    let batch = settings.batch as usize;
    let rows = |seed: u64, width: usize| -> Vec<Vec<f64>> { numbers(batch * width, seed).chunks(width.max(1)).map(<[f64]>::to_vec).collect() };
    let (inputs, targets) = (rows(run.input_seed, n_in), rows(run.target_seed, n_out));
    let hyper = Hyper::default();
    let mut text = format!(
        "training: {} steps of {} on a batch of {batch} (inputs of seed {}, targets of seed {}), rate {}, guarantee {}\n",
        run.steps,
        settings.optimizer,
        run.input_seed,
        run.target_seed,
        run.rate.text(),
        guarantee.name()
    );
    // the split run, and beside it the run on one device and, for the guarantee `deterministic`, the split run again
    let (mut net, mut state) = (start.clone(), OptimizerState::new(optimizer, &start));
    let (mut single_net, mut single_state) = (start.clone(), OptimizerState::new(optimizer, &start));
    let (mut again_net, mut again_state, mut again_part) = (start.clone(), OptimizerState::new(optimizer, &start), part.clone());
    let mut losses = Vec::new();
    let mut verified = run.verify_single.then_some(true);
    let identity = || {
        vec![
            ("model", sha256_hex(bytes)),
            ("training", format!("{} on a batch of {batch}, seeds {} and {}, rate {}, {}", settings.optimizer, run.input_seed, run.target_seed, run.rate.text(), guarantee.name())),
            ("split", part.plan.input.graph_sha256.clone() + &format!("{:?}", part.plan.parts.iter().map(|p| (&p.device, &p.units)).collect::<Vec<_>>())),
        ]
    };
    let mut saves = crate::operator_train::saves_of(run, identity)?;
    if let Some(found) = saves.as_mut().and_then(|s| s.1.take()) {
        losses = crate::operator_train::saved_losses(&found, run.steps)?;
        let powers = found.numbers("powers")?;
        let wrong = || SplitError::bad_input("--resume", "the save is not of this network");
        let set = |net: &mut crate::dense::Network, name: &str| -> Result<(), SplitError> {
            let x = found.numbers(name)?;
            if x.len() != net.numbers().count() {
                return Err(wrong());
            }
            net.layers.iter_mut().flat_map(|l| l.w.iter_mut().chain(l.bias.iter_mut())).zip(x).for_each(|(a, b)| *a = b);
            Ok(())
        };
        set(&mut net, "parameters")?;
        state.first.as_mut().map_or(Ok(()), |s| set(s, "first"))?;
        state.second.as_mut().map_or(Ok(()), |s| set(s, "second"))?;
        let [a, b] = powers[..] else { return Err(wrong()) };
        (state.powers, state.steps) = ((a, b), found.done);
        text += &crate::schedule::resumed(found.done, run.steps, "steps");
    }
    let mut finite = Finite::default();
    // the difference from one device is part of the weaker guarantee's report (REQ-TASK-3)
    let measured = (run.verify_single || guarantee == TrainGuarantee::Deterministic) && saves.is_none();
    let mut worst = crate::train::Difference { loss_relative: 0.0, parameters_relative_l2: 0.0 };
    let mut now = worst;
    let mut in_one_step = worst;
    let mut sent = Vec::new();
    for done in losses.len() as u64 + 1..=run.steps {
        let (step, next) = train_step_on_plan(&net, &mut part, &inputs, &targets, rate, &hyper, &state, guarantee)?;
        #[cfg(test)]
        let step = {
            let mut step = step;
            step.step.loss = crate::planted::off(crate::planted::Fault::SplitStep, step.step.loss);
            step
        };
        sent = sent_by_interface(&part.plan, step.devices, &step.forward_bytes, &step.backward_bytes);
        losses.push(step.step.loss);
        finite.look(losses.len(), step.step.loss, step.step.gradients.numbers(), step.step.updated.numbers());
        if measured {
            let (single, single_next) = train_step(&single_net, &inputs, &targets, rate, &hyper, &single_state)?;
            now = crate::train::difference(&single, &step.step);
            worst = worst.or(&now);
            if guarantee == TrainGuarantee::Deterministic {
                // one step from the same state, which the run on one device has left
                let one = crate::train::difference(&train_step(&net, &inputs, &targets, rate, &hyper, &state)?.0, &step.step);
                one.within_step_tolerance(done)?;
                in_one_step = in_one_step.or(&one);
            }
            let same = match guarantee {
                TrainGuarantee::BitExact => {
                    single.loss.to_bits() == step.step.loss.to_bits() && single.gradients.same_bits(&step.step.gradients) && single.updated.same_bits(&step.step.updated) && single_next == next
                }
                TrainGuarantee::Deterministic if !run.verify_single => true,
                TrainGuarantee::Deterministic => {
                    let (second, second_next) = train_step_on_plan(&again_net, &mut again_part, &inputs, &targets, rate, &hyper, &again_state, guarantee)?;
                    let same = second.step.loss.to_bits() == step.step.loss.to_bits() && second.step.updated.same_bits(&step.step.updated) && second_next == next;
                    (again_net, again_state) = (second.step.updated, second_next);
                    same
                }
            };
            verified = verified.map(|v| v && same);
            (single_net, single_state) = (single.updated, single_next);
        }
        (net, state) = (step.step.updated, next);
        if let Some((s, _)) = saves.as_mut().filter(|(s, _)| s.due(done)) {
            s.save(done, |file| {
                let mut numbers = |name: &str, x: &mut dyn Iterator<Item = f64>| file(name, &mut |part| part.numbers(&mut *x));
                numbers("parameters", &mut net.numbers().copied())?;
                state.first.as_ref().map_or(Ok(()), |n| numbers("first", &mut n.numbers().copied()))?;
                state.second.as_ref().map_or(Ok(()), |n| numbers("second", &mut n.numbers().copied()))?;
                numbers("powers", &mut [state.powers.0, state.powers.1].into_iter())?;
                numbers("losses", &mut losses.iter().copied())
            })?;
        }
    }
    if let Some((s, _)) = &saves {
        text += &s.text();
    }
    part.plan.task = "train".to_string();
    part.plan.guarantees.training = Some(guarantee.name().to_string());
    let parameters_sha256 = parameters_digest(&net);
    for (k, loss) in losses.iter().enumerate() {
        text += &format!("step {}: loss before the step {loss:e}\n", k + 1);
    }
    text += &format!("sha256 of the parameters after the last step {parameters_sha256}\n");
    for i in &part.plan.interfaces {
        if let Some((forward, backward)) = i.training {
            text += &format!("interface {}, parts {} and {}: {forward} bytes of values forward and {backward} bytes of gradient terms backward in the last step\n", i.id, i.a, i.b);
        }
    }
    text += &finite.text();
    if guarantee == TrainGuarantee::Deterministic {
        // (a run that is saved is not compared: the run to compare with is not in the save)
        text += &if measured { differences_text(&now, &worst) + &step_difference_text(&in_one_step) } else { "not compared with one device, because the run is saved\n".to_string() };
    }
    verified = verified.map(|v| v && finite.holds());
    if let Some(v) = verified {
        match guarantee {
            TrainGuarantee::BitExact => text += &format!("equal to one device bit for bit (gradients, parameters, optimizer state, every step): {}\n", yes(v)),
            TrainGuarantee::Deterministic => text += &format!("the same bits when the split run is repeated: {}\n", yes(v)),
        }
    }
    Ok(TrainReport { partitioned: part, losses, parameters_sha256, verified, difference: measured.then_some(now), largest_difference: measured.then_some(worst), largest_step_difference: (measured && guarantee == TrainGuarantee::Deterministic).then_some(in_one_step), sent, text })
}

/// The warnings a plan carries in its `decisions` (a decision whose rule is a warning code), in the form the
/// commands print on the standard error output: `{"code":"W_…","message":…,"details":{…}}`.
pub fn plan_warnings(plan: &PartitionPlan) -> Vec<Warning> {
    let codes = [WarningCode::StrongCut, WarningCode::Degraded, WarningCode::LatencyMargin, WarningCode::Imbalance, WarningCode::Fallback, WarningCode::NoFallback, WarningCode::StabilityUnverified];
    plan.decisions
        .iter()
        .filter_map(|d| {
            let code = codes.into_iter().find(|c| c.as_str() == d.rule)?;
            let mut details: Vec<(String, Json)> = d.evidence.iter().map(|(k, v)| (k.clone(), Json::Str(v.clone()))).collect();
            if let Some(i) = d.interface {
                details.push(("interface".to_string(), Json::UInt(i as u64)));
            }
            Some(Warning::new(code, d.text.clone(), Json::object(details)))
        })
        .collect()
}

/// Prints a plan's warnings, one line of JSON each, on the standard error output.
pub fn report_warnings(plan: &PartitionPlan) {
    for w in plan_warnings(plan) {
        std::eprintln!("{}", w.to_json());
    }
}

/// What `--save`, `--resume` and `--save-every` ask for.
#[cold]
fn save_wish<'a>(option: &dyn Fn(&str) -> Option<&'a str>) -> Result<Option<crate::saves::SaveSettings>, SplitError> {
    let every = option("--save-every").map(|n| n.parse::<u64>().ok().filter(|&n| n > 0).ok_or_else(|| SplitError::bad_input("--save-every", format!("a whole number of turns or steps above 0, not {n:?}")))).transpose()?;
    match (option("--save"), option("--resume")) {
        (Some(_), Some(_)) => Err(SplitError::bad_input("command line", "--save and --resume: give one of the two; a run that goes on with --resume DIR also saves there")),
        (None, None) if every.is_some() => Err(SplitError::bad_input("--save-every", "it goes with --save or --resume")),
        (None, None) => Ok(None),
        (save, resume) => Ok(Some(crate::saves::SaveSettings { folder: PathBuf::from(save.or(resume).expect("one of them")), resume: resume.is_some(), every })),
    }
}

/// What `--parts`, `--inferences`, `--time-limit` and `--periodic` of `dyne partition` ask for; `None` without `--parts`.
#[cold]
fn schedule_wish<'a>(option: &dyn Fn(&str) -> Option<&'a str>, set: &[&str], settings: &PartitionSettings) -> Result<Option<crate::schedule::Wish>, SplitError> {
    let Some(parts) = option("--parts") else {
        return match ["--inferences", "--time-limit"].into_iter().find(|n| option(n).is_some()).or(set.iter().copied().find(|f| *f == "--periodic")) {
            Some(name) => Err(SplitError::bad_input(name, "it goes with --parts (--parts auto: as many as is fastest)")),
            None => Ok(None),
        };
    };
    let whole = |name: &str, text: &str| text.parse::<u64>().ok().filter(|&n| n > 0).ok_or_else(|| SplitError::bad_input(name, format!("a whole number above 0, not {text:?}")));
    let limit = option("--time-limit").map(|t| Rational::parse(t).filter(|x| !x.is_zero()).map(|x| x.to_f64()).ok_or_else(|| SplitError::bad_input("--time-limit", format!("a number of seconds above 0, not {t:?}")))).transpose()?;
    if limit.is_none() && (set.contains(&"--periodic") || settings.recurrent) {
        return Err(SplitError::bad_input("--time-limit", "a computation that is repeated with a fixed period (--periodic, --recurrent), such as a robot's control, needs a time limit: the seconds one run may take"));
    }
    Ok(Some(crate::schedule::Wish { parts: if parts == "auto" { None } else { Some(whole("--parts", parts).map_err(|_| SplitError::bad_input("--parts", format!("a whole number above 0 or auto, not {parts:?}")))?) }, inferences: option("--inferences").map_or(Ok(1), |n| whole("--inferences", n))?, time_limit_s: limit }))
}

/// The device map of a command line: `--devices VALUE` (a file, or a whole number) or `--nodes N`.
fn devices_of(devices: Option<&str>, nodes: Option<&str>) -> Result<DeviceMapInput, SplitError> {
    match (devices, nodes) {
        (Some(_), Some(_)) => Err(SplitError::bad_input("command line", "--devices and --nodes: give one of the two")),
        (Some(d), None) => DeviceMapInput::from_arg(Some(d)),
        (None, Some(n)) if !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()) => DeviceMapInput::from_arg(Some(n)),
        (None, Some(n)) => Err(SplitError::bad_input("--nodes", format!("a whole number, not {n:?}"))),
        (None, None) => Err(SplitError::no_device_map()),
    }
}

/// The settings of `dyne partition` from its options with a value and its flags, as the command line gives them.
pub fn partition_settings(options: &[(&str, &str)], set: &[&str]) -> Result<PartitionSettings, SplitError> {
    let mut settings = PartitionSettings::default();
    let option = |name: &str| options.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
    if let Some(m) = option("--mode") {
        settings.mode = m.to_string();
    }
    if let Some(m) = option("--ai-mode") {
        settings.ai_mode = m.to_string();
    }
    if let Some(t) = option("--task") {
        settings.task = t.to_string();
    }
    settings.train_guarantee = option("--train-guarantee").map(str::to_string);
    if let Some(f) = option("--fallback") {
        if f != "auto" && f != "forbid" {
            return Err(SplitError::bad_input("--fallback", format!("auto or forbid, not {f:?}")));
        }
        settings.fallback = f.to_string();
    }
    if let Some(b) = option("--batch") {
        settings.batch = b.parse::<u64>().map_err(|_| SplitError::bad_input("--batch", format!("a whole number, not {b:?}")))?;
    }
    if let Some(o) = option("--optimizer") {
        settings.optimizer = o.to_string();
    }
    if let Some(n) = option("--recompute") {
        settings.recompute = n.parse::<usize>().map_err(|_| SplitError::bad_input("--recompute", format!("a whole number, not {n:?}")))?;
    }
    settings.parameters = option("--parameters").map(PathBuf::from);
    if let Some(g) = option("--grain") {
        settings.grain = GrainSetting::parse(g)?;
    }
    settings.recurrent = set.contains(&"--recurrent");
    settings.allow_unverified = set.contains(&"--allow-unverified");
    settings.allow_suspended = set.contains(&"--allow-suspended");
    for (_, shape) in options.iter().filter(|(k, _)| *k == "--input-shape") {
        let (name, numbers) = match shape.rsplit_once('=') {
            Some((name, numbers)) if !name.is_empty() => (Some(name), numbers),
            Some(_) => return Err(SplitError::bad_input("--input-shape", format!("NAME=N,N,... or N,N,..., not {shape:?}"))),
            None => (None, *shape),
        };
        let dims: Option<Vec<u64>> = numbers.split(',').map(|d| d.parse::<u64>().ok().filter(|&d| d > 0)).collect();
        let dims = dims.ok_or_else(|| SplitError::bad_input("--input-shape", format!("whole numbers above 0 separated by commas, not {shape:?}")))?;
        match name {
            Some(name) if settings.input_shapes.iter().any(|(n, _)| n == name) => return Err(SplitError::bad_input("--input-shape", format!("the input {name:?} is given twice"))),
            Some(name) => settings.input_shapes.push((name.to_string(), dims)),
            None if settings.input_shape.is_some() => return Err(SplitError::bad_input("--input-shape", "a shape without a name is given twice; name the inputs: NAME=N,N,...")),
            None => settings.input_shape = Some(dims),
        }
    }
    for (_, pair) in options.iter().filter(|(k, _)| *k == "--set") {
        let (key, value) = pair.split_once('=').ok_or_else(|| SplitError::bad_input("--set", format!("KEY=VALUE, not {pair:?}")))?;
        settings.set(key, value)?;
    }
    Ok(settings)
}

/// Where files that go with the output directory `out`, and not into it, begin: beside it, hidden, with its name.
fn beside(out: &Path) -> Result<PathBuf, SplitError> {
    let whole = std::path::absolute(out).map_err(|e| SplitError::io(out, &e))?;
    let (Some(parent), Some(name)) = (whole.parent(), whole.file_name()) else {
        return Err(SplitError::bad_input("--weights-on-disk", format!("{} has no directory beside it for the file", out.display())));
    };
    std::fs::create_dir_all(parent).map_err(|e| SplitError::io(parent, &e))?;
    let mut hidden = std::ffi::OsString::from(".");
    hidden.push(name);
    Ok(parent.join(hidden))
}

/// The error of a solve that used up its iterations: what it has is not the solution the plan promises.
fn not_converged(text: &str, mode: &str) -> SplitError {
    SplitError::mode_unsupported(mode, format!("the solve did not reach the plan's tolerance within its largest number of exchanges ({})", text.trim_end().replace('\n', "; ")))
}

/// Runs one command line (without the program's name) and returns what it prints on the standard output.
pub fn main(args: &[String]) -> Result<String, SplitError> {
    main_with(args, &mut crate::engine::NoEngines)
}

/// [`main`] for a program that has engines: `make` makes the one that `dyne run --engine NAME` names ([`crate::engine`]).
pub fn main_with(args: &[String], make: &mut dyn crate::engine::Engines) -> Result<String, SplitError> {
    let usage = || SplitError::bad_input("command line", format!("a command is missing: {}; {HELP}", COMMANDS.join(", ")));
    let (command, rest) = args.split_first().ok_or_else(usage)?;
    // positional arguments, options with a value, and flags
    let with_value = ["-o", "--output", "--devices", "--nodes", "--mode", "--ai-mode", "--steps", "--input-seed", "--compare", "--parts", "--task", "--train-guarantee", "--batch", "--optimizer", "--recompute", "--parameters", "--input-shape", "--set", "--stats", "--recovery", "--on-loss", "--fallback-plans", "--checkpoint-interval", "--replicas", "--plan", "--runtime", "--record", "--part", "--artifact", "--rate", "--target-seed", "--fallback", "--solver", "--inputs", "--outputs", "--grain", "--actor", "--input-range", "--sample", "--probes", "--directions", "--division", "--run-with", "--time-limit", "--inferences", "--format", "--save", "--save-every", "--engine", "--on", "--listen", "--folder", "--values"];
    let flags = ["--periodic", "--verify-single", "--allow-unverified", "--allow-suspended", "--allow-no-fallback", "--global-replica", "--skip-verify", "--weights-on-disk", "--serve", "--without-exchange", "--once", "--allow-any-address", "--old-record"];
    // the options of the conversion (`--ai-mode structure-native`) are listed by its own module
    let with_value: Vec<&str> = with_value.iter().copied().chain(crate::sn::command::OPTIONS).collect();
    let flags: Vec<&str> = flags.iter().copied().chain(crate::sn::command::FLAGS).collect();
    let (mut positional, mut options, mut set): (Vec<&str>, Vec<(&str, &str)>, Vec<&str>) = (Vec::new(), Vec::new(), Vec::new());
    let mut i = 0;
    while i < rest.len() {
        let a = rest[i].as_str();
        if a == "--from-graph" && (command == "partition" || command == "analyze") {
            // the input as an option: a coupling graph's file, and nothing else (REQ-IR-6)
            let v = rest.get(i + 1).ok_or_else(|| SplitError::bad_input("command line", format!("{a} needs a value")))?;
            if !v.ends_with(".dcg") {
                return Err(SplitError::bad_input(a, format!("the file of a coupling graph (.dcg), not {v:?}")));
            }
            positional.push(v);
            i += 2;
        } else if with_value.contains(&a) {
            let v = rest.get(i + 1).ok_or_else(|| SplitError::bad_input("command line", format!("{a} needs a value")))?;
            options.push((if a == "--output" { "-o" } else { a }, v.as_str()));
            i += 2;
        } else if flags.contains(&a) {
            set.push(a);
            i += 1;
        } else if a.starts_with('-') && a.len() > 1 {
            return Err(SplitError::bad_input("command line", format!("unknown option {a}{}; {HELP}", nearest(a, with_value.iter().chain(&flags).copied()))));
        } else {
            positional.push(a);
            i += 1;
        }
    }
    let option = |name: &str| options.iter().find(|(k, _)| *k == name).map(|(_, v)| *v);
    let allowed = |names: &[&str]| -> Result<(), SplitError> {
        match options.iter().map(|(k, _)| *k).chain(set.iter().copied()).find(|k| !names.contains(k)) {
            Some(k) => Err(SplitError::bad_input("command line", format!("{k} is not an option of `dyne {command}`; {HELP}"))),
            None => Ok(()),
        }
    };
    let one = |what: &str| -> Result<PathBuf, SplitError> {
        match positional.as_slice() {
            [p] if what == "output directory" && !["plan.json", crate::schedule::FILE].iter().any(|n| Path::new(p).join(n).exists()) => {
                Err(SplitError::bad_input(p.to_string(), "it is not an output directory of `dyne partition` or `dyne train`: it has no plan.json"))
            }
            [p] => Ok(PathBuf::from(p)),
            _ => Err(SplitError::bad_input("command line", format!("`dyne {command}` takes one {what}, and {} were given; {HELP}", positional.len()))),
        }
    };
    let number = |name: &str| -> Result<Option<u64>, SplitError> {
        option(name).map(|v| v.parse::<u64>().map_err(|_| SplitError::bad_input(name, format!("a whole number, not {v:?}")))).transpose()
    };
    let rate = || -> Result<Option<Rational>, SplitError> {
        option("--rate").map(|r| Rational::parse(r).filter(|r| !r.is_zero()).ok_or_else(|| SplitError::bad_input("--rate", format!("a number above 0 such as 0.01 or 1/100, not {r:?}")))).transpose()
    };
    // the batch or the inputs of a model: from a folder, or drawn from a seed and ranges
    let ranges = || -> Result<Vec<InputRange>, SplitError> {
        if let (Some(_), Some(other)) = (option("--inputs"), ["--input-seed", "--input-range"].into_iter().find(|n| option(n).is_some())) {
            return Err(SplitError::bad_input("command line", format!("--inputs and {other}: give one of the two")));
        }
        InputRange::parse_all(options.iter().filter(|(k, _)| *k == "--input-range").map(|(_, v)| *v))
    };
    let output = || option("-o").map(PathBuf::from).ok_or_else(|| SplitError::bad_input("-o", "the output is required"));
    match command.as_str() {
        "analyze" => {
            allowed(&["-o", "--grain", "--input-shape"])?;
            let (input, out) = (one("input")?, output()?);
            let settings = partition_settings(&options, &set)?;
            let g = if settings == PartitionSettings::default() { analyze(&input, &out)? } else { analyze_input(&settings.read_input(&input)?, &out)? };
            Ok(format!("{}: {} units, {} couplings, {} fields; sha256 {}\n", out.display(), g.len(), g.couplings().len(), g.fields().len(), crate::dcg::sha256_hex(&g)))
        }
        "partition" => {
            let own: Vec<&str> = ["-o", "--devices", "--nodes", "--mode", "--ai-mode", "--fallback", "--task", "--train-guarantee", "--batch", "--optimizer", "--recompute", "--parameters", "--input-shape", "--grain", "--actor", "--set", "--allow-unverified", "--allow-suspended", "--recovery", "--on-loss", "--fallback-plans", "--checkpoint-interval", "--replicas", "--global-replica", "--allow-no-fallback", "--parts", "--time-limit", "--inferences", "--periodic"].iter().copied().chain(crate::sn::command::OPTIONS).chain(crate::sn::command::FLAGS).collect();
            allowed(&own)?;
            // the device map first: without one nothing is read or split
            let devices = devices_of(option("--devices"), option("--nodes"))?;
            let (path, out) = (one("input")?, output()?);
            let mut settings = partition_settings(&options, &set)?;
            // (a conversion trains its small models: `--batch` is its samples per training step)
            let converts = settings.ai_mode == "structure-native";
            if !converts {
                // (a conversion trains its small models, with a new buffer in every step)
                give_freed_memory_back(128 << 10);
            }
            if let Some(name) = ["--batch", "--optimizer", "--recompute", "--parameters"].into_iter().find(|n| settings.task != "train" && option(n).is_some() && !(converts && *n == "--batch")) {
                return Err(SplitError::bad_input(name, "it is for a split for training: give --task train"));
            }
            let wish = schedule_wish(&option, &set, &settings)?;
            // a problem computed by its own solvers, with a global model that balances what they exchange: split as a problem is
            let every = format!("balance_every={}", settings.balance_every.unwrap_or(crate::balance::EVERY));
            let options: Vec<(&str, &str)> = if converts && option("--convert-mode") == Some("solvers") {
                crate::sn::command::only_solvers(&options, &set)?;
                settings.ai_mode = "exact".to_string();
                settings.balance_every = settings.balance_every.or(Some(crate::balance::EVERY));
                // (as the options that would give the same split without the two words)
                let given = options.iter().any(|(k, v)| *k == "--set" && v.starts_with("balance_every="));
                options.iter().copied().filter(|(k, _)| !["--convert-mode", "--ai-mode"].contains(k)).chain((!given).then_some(("--set", every.as_str()))).collect()
            } else if settings.balance_every.is_some() {
                return Err(SplitError::bad_input("--set balance_every", "it is for --ai-mode structure-native --convert-mode solvers"));
            } else {
                options.clone()
            };
            settings.actor = option("--actor").map(|f| std::fs::read(f).map_err(|e| SplitError::io(Path::new(f), &e))).transpose()?;
            // an ONNX model that is converted from recorded pairs need not be read as a graph of operators: its
            // declared shapes are enough. Where the file declares none, the graph gives them
            match crate::sn::command::from_onnx_file(&path, &options, &set, &devices, &settings, &out) {
                Ok(Some(text)) => return Ok(text + &crate::board_files::text(&out)?),
                Ok(None) => {}
                Err(e) if e.code == crate::error::ErrorCode::DynamicShape => {}
                Err(e) => return Err(e),
            }
            let input = settings.read_input_on(&path, Some(&devices))?;
            // `--ai-mode structure-native` converts instead of splitting: its own module, its own output
            if let Some(text) = crate::sn::command::from_command_line(&options, &set, &input, &devices, &settings, &out)? {
                return Ok(text + &crate::board_files::text(&out)?);
            }
            if let Some(wish) = &wish {
                if let Some(other) = ["--recovery", "--on-loss", "--fallback-plans", "--checkpoint-interval", "--replicas", "--actor"].into_iter().find(|n| option(n).is_some()).or(["--allow-no-fallback", "--global-replica"].into_iter().find(|n| set.contains(n))) {
                    return Err(SplitError::mode_unsupported("parts in turns", format!("{other} is for a split that gives every device one part, without --parts")));
                }
                if let Input::Problem { file, text } = &input {
                    if settings.task != "infer" || settings.mode != "exact" || settings.matcher.mode != crate::matching::Mode::Exact {
                        return Err(SplitError::mode_unsupported("parts in turns", "a problem is computed in turns in the synchronous mode (`exact`)"));
                    }
                    let (schedule, compared) = crate::grid_schedule::plan(file, &devices, settings.matcher.memory_share, settings.compute_format, wish)?;
                    let staged = StagedDir::begin(&out)?;
                    write_problem_into(&staged, text, file)?;
                    staged.write("device.yaml", devices.yaml.as_bytes())?;
                    staged.write("resource.yaml", devices.resource()?.to_yaml().as_bytes())?;
                    staged.write(crate::schedule::FILE, schedule.to_json(&compared, &sha256_hex(text.as_bytes()), wish.time_limit_s).as_bytes())?;
                    staged.commit_output()?;
                    return Ok(schedule.text(&out, &compared));
                }
                let (schedule, compared, input) = crate::schedule::plan(&input, &devices, &settings, wish)?;
                crate::schedule::write(&out, &input, &devices, &schedule, &compared, wish)?;
                return Ok(schedule.text(&out, &compared));
            }
            // with a self-healing option the split also prepares for the loss of every device (heal_cmd)
            if settings.actor.is_some() && !matches!(input, Input::Problem { .. }) {
                return Err(SplitError::bad_input("--actor", "the solver for microcontrollers computes a problem's equations; this input is not a problem file"));
            }
            if settings.actor.is_some() && !devices.map.devices.iter().any(crate::part_module::takes_module) {
                return Err(SplitError::bad_input("--actor", "the solver is for microcontrollers and fixed-point devices; the device map has none"));
            }
            settings.heal = crate::heal_cmd::heal_of(option("--recovery"), number("--checkpoint-interval")?, number("--replicas")?, set.contains(&"--allow-no-fallback"), set.contains(&"--global-replica"))?;
            if option("--on-loss").map(|v| crate::heal_cmd::on_loss(v, "--on-loss")).transpose()? == Some(true) {
                if settings.heal.is_some() || option("--fallback-plans") == Some("always") {
                    return Err(SplitError::bad_input("--on-loss", "with go_on nobody takes over: no state is saved and no fallback plans are made, so the options for these have no effect"));
                }
                settings.heal = Some(crate::heal_cmd::going_on());
            }
            settings.fallback_plans = option("--fallback-plans")
                .map(|v| match v {
                    "always" => Ok(true),
                    "never" => Ok(false),
                    _ => Err(SplitError::bad_input("--fallback-plans", format!("always or never, not {v:?}"))),
                })
                .transpose()?;
            // [`partition`], except that the plans for the loss of a device go to their files as they are made
            let staged = StagedDir::begin(&out)?;
            let mut part = crate::heal_cmd::partition_into(&input, &devices, &settings, crate::heal::Files { without_demand: true, take: &mut |name, bytes| staged.write(name, &bytes) }).map_err(|mut e| {
                if let Some(text) = crate::schedule::proposal(&e, &input, &devices, &settings) {
                    e.message += &text;
                }
                e
            })?;
            // the split is made: writing it needs the graph again, and no longer the matcher's copy of it
            part.demand = Default::default();
            let mut kept: Vec<(String, Vec<u8>)> = Vec::new();
            // the options its split was counted with, by which `dyne run` also knows a directory for training
            if settings.task == "train" {
                kept.push((TASK_FILE.to_string(), crate::sn::kept::options_text(&kept_options(&options), &set).into_bytes()));
            }
            // and other settings than the defaults, for `dyne verify`
            kept.extend(crate::verify_rules::settings_file(&settings).map(|(name, text)| (name, text.into_bytes())));
            if let Some(heal) = crate::heal_cmd::prepares_with(&settings, devices.map.devices.len()) {
                kept.push(("healing.yaml".to_string(), crate::heal_cmd::healing_yaml(&heal, &kept_options(&options), &set).into_bytes()));
            }
            write_output_into(staged, &input, &devices, &part, &kept, graph_of(&input, &settings, &part)?.as_ref())?;
            // warnings are in the plan's decisions and, as chapter 16 of the instructions says, on standard error
            report_warnings(&part.plan);
            let mut text = format!("{}: {} parts, {} interfaces, global component: {}\n", out.display(), part.plan.parts.len(), part.plan.interfaces.len(), if part.plan.global.is_some() { "yes" } else { "none" });
            if let Some(g) = part.plan.global.as_ref().filter(|g| g.kind == crate::balance::KIND) {
                text += &format!("kind {}: the parts compute with the equation's own solver; the global model on {} balances what they exchange every {} steps\n", part.plan.kind, g.device, g.period_steps);
                let t = &part.plan.traffic.total;
                text += &format!("its summaries and answers add {:.1} bytes per second to the {:.1} that the parts exchange: a split without a global model (--ai-mode exact) sends less\n", t.summary.to_f64(), t.interface.to_f64());
                if part.plan.mode == "realtime" && matches!(&input, Input::Problem { file, .. } if crate::balance::quantity_of(&file.kind).is_some_and(|q| q.1)) {
                    text += "warning: when messages are late this equation's values can grow without bound, with this global model and without: it balances sums and does not make the real-time mode stable\n";
                }
            }
            text += &part.plan.traffic.two_amounts();
            for p in &part.plan.parts {
                let units: u64 = p.units.iter().map(|(a, b)| b - a + 1).sum();
                text += &format!("part {} on {}: {units} units\n", p.id, p.device);
            }
            text += &crate::heal_cmd::loss_line(&part.plan).unwrap_or_default();
            // devices the split leaves out, with the plan's reason
            for d in part.plan.decisions.iter().filter(|d| d.interface.is_none() && d.text.contains(" get no part: ")) {
                text += &format!("note: {}\n", d.text);
                if d.rule == "REQ-DET-2" && matches!(input, Input::Problem { .. }) {
                    text += "note: to use them all, let every device compute in f32: --set compute_format=f32\n";
                }
            }
            if let Input::Problem { file, .. } = &input {
                for n in part.plan.analysis.notes.iter().filter(|n| n.starts_with(crate::plan::ROUNDS_DERIVED)) {
                    text += &format!("note: {n}\n");
                }
                text += &crate::formats::note(&part.plan, &file.kind);
            } else if matches!(input, Input::Graph { .. }) {
                if part.plan.mode == "exact" {
                    text += "note: `dyne run` cannot compute this plan: a coupling graph given directly has no arithmetic (with --runtime, or in the realtime mode, it runs with a provisional update that shows the messages)\n";
                }
            } else if matches!(input, Input::Body { .. }) {
                text += "note: `dyne run` cannot run this plan: a joint tree has no arithmetic here; the plan's guarantees are for the program that runs it\n";
            } else {
                if part.plan.mode == "realtime" && !matches!(input, Input::Network { .. }) {
                    text += "note: `dyne run` cannot run this plan: the realtime run is for the built-in heat, wave, vibration, lbm, advection_upwind and poisson problems, dense networks from a .dynm file and coupling graphs\n";
                }
                let small: Vec<&str> = part.plan.parts.iter().filter(|p| p.target.0 == "mcu").map(|p| p.device.as_str()).collect();
                if !small.is_empty() {
                    text += &format!("note: the parts on microcontrollers ({}) are written as descriptions, not as WebAssembly modules: only built-in problems have modules\n", small.join(", "));
                }
            }
            text += &crate::heal_cmd::run_note(&part.plan, &input, &settings);
            Ok(text + &crate::part_module::modules_text(&part) + &crate::board_files::text(&out)?)
        }
        "train" => {
            allowed(&["-o", "--devices", "--nodes", "--mode", "--train-guarantee", "--batch", "--optimizer", "--recompute", "--parameters", "--input-shape", "--grain", "--set", "--steps", "--rate", "--input-seed", "--target-seed", "--inputs", "--input-range", "--verify-single", "--weights-on-disk", "--allow-unverified", "--save", "--resume", "--save-every"])?;
            let devices = devices_of(option("--devices"), option("--nodes"))?;
            let (path, out) = (one("input")?, output()?);
            let settings = PartitionSettings { task: "train".to_string(), ..partition_settings(&options, &set)? };
            let mut run = TrainSettings { verify_single: set.contains(&"--verify-single"), ..TrainSettings::default() };
            if let Some(n) = number("--steps")? {
                run.steps = n;
            }
            run.rate = rate()?.unwrap_or(run.rate);
            run.input_seed = number("--input-seed")?.unwrap_or(run.input_seed);
            run.target_seed = number("--target-seed")?.unwrap_or(run.target_seed);
            run.inputs = option("--inputs").map(PathBuf::from);
            run.input_ranges = ranges()?;
            run.save = save_wish(&option)?;
            run.weights_on_disk = set.contains(&"--weights-on-disk").then(|| beside(&out)).transpose()?;
            let input = settings.read_input(&path)?;
            // (a model of operators: the split is written before the first step, and its graph is not kept during the steps)
            let (report, plan, staged) = if let Input::Operators { .. } = input {
                let mut staged = None;
                let (report, plan, _) = crate::operator_train::train_as_planned(input, &devices, &settings, &run, |input, part| {
                    let dir = StagedDir::begin(&out)?;
                    write_split_into(&dir, input, &devices, part, graph_of(input, &settings, part)?.as_ref())?;
                    staged = Some(dir);
                    Ok(())
                })?;
                (report, plan, staged.expect("written before the first step"))
            } else {
                let report = train(&input, &devices, &settings, &run)?;
                let dir = StagedDir::begin(&out)?;
                write_split_into(&dir, &input, &devices, &report.partitioned, graph_of(&input, &settings, &report.partitioned)?.as_ref())?;
                (report.steps(), report.partitioned.plan, dir)
            };
            let split_only: Vec<(&str, &str)> = options.iter().copied().filter(|(k, _)| !["--steps", "--rate", "--input-seed", "--target-seed", "--inputs", "--input-range", "--save", "--resume", "--save-every"].contains(k)).collect();
            let flags: Vec<&str> = set.iter().copied().filter(|f| !["--verify-single", "--weights-on-disk"].contains(f)).collect();
            let mut more = vec![("training.json".to_string(), report.to_json(&settings)), (TASK_FILE.to_string(), crate::sn::kept::options_text(&kept_options(&split_only), &flags))];
            more.extend(crate::verify_rules::settings_file(&settings));
            finish_output(staged, &plan, &more.into_iter().map(|(name, text)| (name, text.into_bytes())).collect::<Vec<_>>())?;
            report_warnings(&plan);
            if report.verified == Some(false) {
                return Err(SplitError::mode_unsupported("task train", format!("the split training does not keep its guarantee ({})", report.text.trim_end().replace('\n', "; "))));
            }
            Ok(format!("{}: {} parts, {} interfaces\nnote: no plans for the loss of a device are made here; `dyne partition --task train` makes them\n{}", out.display(), plan.parts.len(), plan.interfaces.len(), report.text))
        }
        "resource" => {
            allowed(&["-o"])?;
            if positional.is_empty() {
                return Err(SplitError::no_device_map());
            }
            let (input, out) = (one("device.yaml")?, output()?);
            let r = crate::resource::write_resource_file(&input, &out)?;
            Ok(format!("{}: {} devices, {} networks; sha256 {}\n", out.display(), r.devices.len(), r.networks.len(), r.sha256()))
        }
        "measure" => {
            allowed(&["--format"])?;
            let format = match option("--format") {
                None | Some("f32") => crate::num::Format::F32,
                Some("f64") => crate::num::Format::F64,
                Some(other) => return Err(SplitError::bad_input("--format", format!("f32 or f64, not {other:?}"))),
            };
            let file = if positional.is_empty() { None } else { Some(one("file")?) };
            crate::speed::text(file.as_deref(), format)
        }
        "run" if option("--parts").is_some() => {
            // the large-room form: a problem file and a tiling, a digest only
            allowed(&["--steps", "--verify-single", "--parts"])?;
            let p = option("--parts").expect("checked");
            let n: Vec<usize> = p.split('x').filter_map(|x| x.parse().ok()).collect();
            if !matches!(n.len(), 2 | 3) || p.split('x').count() != n.len() {
                return Err(SplitError::bad_input("--parts", format!("three numbers as NxMxK (on a 2D grid two, as NxM), not {p:?}")));
            }
            let report = run_tiled_lbm(&one("problem file")?, &n, number("--steps")?, set.contains(&"--verify-single"))?;
            if report.equal_to_single == Some(false) {
                return Err(SplitError::mode_unsupported("exact", format!("the split run does not equal one device ({})", report.text.replace('\n', "; "))));
            }
            Ok(report.text)
        }
        "run" if option("--on").is_some() && option("--runtime").is_some() => {
            Err(SplitError::mode_unsupported("--on", "--runtime simulates lost messages, delays and events for devices inside one computer, and between several computers the messages really go over TCP, which sends again what the network loses: leave out --runtime or --on"))
        }
        "run" if (option("--runtime").is_some() || option("--record").is_some()) && !set.contains(&"--serve") => {
            // a run under self-healing, with events, statistics and a record (heal_cmd)
            allowed(&["--steps", "--verify-single", "--skip-verify", "--runtime", "--stats", "--record", "--rate", "--input-seed", "--target-seed", "--inputs", "--input-range"])?;
            // what a training step is made with, for a directory of the task `train`
            let given = ["--rate", "--input-seed", "--target-seed", "--inputs", "--input-range"].into_iter().filter(|n| option(n).is_some());
            let plain = TrainSettings::default();
            let training = TrainSettings {
                rate: rate()?.unwrap_or(plain.rate),
                input_seed: number("--input-seed")?.unwrap_or(plain.input_seed),
                target_seed: number("--target-seed")?.unwrap_or(plain.target_seed),
                inputs: option("--inputs").map(PathBuf::from),
                input_ranges: ranges()?,
                ..plain
            };
            let args = crate::heal_cmd::RunArgs {
                steps: number("--steps")?,
                runtime: option("--runtime").map(PathBuf::from),
                stats: option("--stats").map(PathBuf::from),
                record: option("--record").map(PathBuf::from),
                verify_single: set.contains(&"--verify-single"),
                training,
                training_options: given.map(str::to_string).collect(),
            };
            let dir = one("output directory")?;
            // a converted model in the realtime mode: late and lost messages (a whole-body controller has --serve)
            if crate::sn::realtime::runs(&dir)? {
                if let Some(k) = ["--record", "--rate", "--target-seed", "--input-range"].into_iter().find(|k| option(k).is_some()) {
                    return Err(SplitError::mode_unsupported(k, "it is not for a converted model in the realtime mode"));
                }
                if !set.contains(&"--skip-verify") {
                    verify_to_run(&dir)?;
                }
                let trouble = crate::heal_cmd::trouble_of(args.runtime.as_deref())?;
                let settings = RunSettings { steps: args.steps, verify_single: args.verify_single, input_seed: number("--input-seed")?.unwrap_or(1), inputs: option("--inputs").map(PathBuf::from), ..RunSettings::default() };
                let report = crate::sn::realtime::run_dir(&dir, &settings, &trouble)?;
                if let Some(path) = &args.stats {
                    crate::error::write_file_atomic(path, report.stats_json().as_bytes())?;
                }
                return Ok(report.text);
            }
            if !set.contains(&"--skip-verify") {
                verify_to_run(&dir)?;
            }
            let text = crate::heal_cmd::run(&dir, &args)?;
            let mode_of_plan = || -> Result<String, SplitError> { Ok(PartitionPlan::from_json(&read_text(&dir.join("plan.json"))?)?.mode) };
            if text.contains("residual within the plan's tolerance: NO") {
                return Err(not_converged(&text, &mode_of_plan()?));
            }
            if crate::heal_cmd::differs_from_one_device(&text) {
                let why = if text.contains(": the run did not stay finite") { "the run gave a value that is not finite" } else { "the run does not equal one device" };
                return Err(SplitError::mode_unsupported(mode_of_plan()?, format!("{why} ({})", text.replace('\n', "; "))));
            }
            Ok(text)
        }
        // a converted controller, used again and again by a program that moves the body (sn::limbs)
        "run" if set.contains(&"--serve") => {
            allowed(&["--serve", "--without-exchange", "--verify-single", "--skip-verify", "--runtime", "--stats", "--record"])?;
            let dir = one("output directory")?;
            if !set.contains(&"--skip-verify") {
                verify_to_run(&dir)?;
            }
            // in the realtime mode under self-healing, with statistics (heal_cmd)
            let given = ["--runtime", "--stats", "--record"].into_iter().any(|o| option(o).is_some());
            if given || PartitionPlan::from_json(&read_text(&dir.join("plan.json"))?)?.mode == "realtime" {
                if let Some(k) = ["--without-exchange", "--verify-single"].into_iter().find(|k| set.contains(k)) {
                    return Err(SplitError::mode_unsupported(k, "it is for a controller split for the synchronous mode (`exact`), run without --runtime, --stats and --record"));
                }
                let path = |o: &str| option(o).map(PathBuf::from);
                let args = crate::heal_cmd::RunArgs { steps: None, runtime: path("--runtime"), stats: path("--stats"), record: path("--record"), verify_single: false, training: TrainSettings::default(), training_options: Vec::new() };
                // (the standard output is the controller's)
                std::eprint!("{}", crate::heal_cmd::serve(&dir, &args, &mut std::io::stdin().lock(), &mut std::io::stdout().lock())?);
                return Ok(String::new());
            }
            crate::sn::limbs::serve(&dir, set.contains(&"--without-exchange"), set.contains(&"--verify-single"), &mut std::io::stdin().lock(), &mut std::io::stdout().lock())?;
            Ok(String::new())
        }
        "node" => {
            allowed(&["--listen", "--folder", "--once", "--allow-any-address"])?;
            let listen = option("--listen").ok_or_else(|| SplitError::bad_input("--listen", "the address of this computer in your network and a port, for example --listen 192.168.1.20:4700"))?;
            let settings = crate::computers::NodeSettings {
                listen: listen.parse().map_err(|_| SplitError::bad_input("--listen", format!("{listen:?} is not ip:port, for example 192.168.1.20:4700")))?,
                any_address: set.contains(&"--allow-any-address"),
                folder: option("--folder").map(PathBuf::from),
                once: set.contains(&"--once"),
            };
            crate::computers::serve(&settings, make, &mut |text| {
                // (a program that started this one may have closed the other end)
                let mut out = std::io::stdout().lock();
                let _ = std::io::Write::write_all(&mut out, text.as_bytes()).and_then(|()| std::io::Write::flush(&mut out));
            })?;
            Ok(String::new())
        }
        "run" => {
            allowed(&["--steps", "--verify-single", "--skip-verify", "--weights-on-disk", "--input-seed", "--target-seed", "--rate", "--stats", "--inputs", "--outputs", "--input-range", "--save", "--resume", "--save-every", "--engine", "--on"])?;
            let settings = RunSettings {
                save: save_wish(&option)?,
                steps: number("--steps")?,
                verify_single: set.contains(&"--verify-single"),
                input_seed: number("--input-seed")?.unwrap_or(1),
                target_seed: number("--target-seed")?.unwrap_or(RunSettings::default().target_seed),
                rate: rate()?.unwrap_or(RunSettings::default().rate),
                inputs: option("--inputs").map(PathBuf::from),
                outputs: option("--outputs").map(PathBuf::from),
                input_ranges: ranges()?,
                weights_on_disk: if set.contains(&"--weights-on-disk") { Some(beside(&one("output directory")?)?) } else { None },
            };
            let dir = one("output directory")?;
            if dir.join(crate::schedule::FILE).exists() {
                if let Some(name) = ["--target-seed", "--rate"].into_iter().find(|n| option(n).is_some()).or(["--weights-on-disk"].into_iter().find(|n| set.contains(n))) {
                    return Err(SplitError::bad_input(name, "it is for a plan of the task `train`"));
                }
                // the estimate is on the screen before the work begins
                let report = crate::schedule::run(&dir, &settings, &mut |text| std::eprint!("{text}"), option("--engine").map(|name| (name, &mut *make)), option("--on").map(Path::new))?;
                if let Some(stats) = option("--stats") {
                    crate::error::write_file_atomic(Path::new(stats), report.stats_json().as_bytes())?;
                }
                if report.equal_to_single == Some(false) {
                    return Err(SplitError::mode_unsupported("exact", format!("the run in turns does not agree with one device ({})", report.text.trim_end().replace('\n', "; "))));
                }
                return Ok(report.text);
            }
            // what the directory's kind of input does not use is refused, not ignored
            if option("--on").is_some() {
                return Err(SplitError::mode_unsupported("--on", "several computers compute an ONNX model or a physics problem that was split with --parts (dyne partition --parts auto, or --parts N); this directory holds something else"));
            }
            if option("--engine").is_some() {
                return Err(SplitError::mode_unsupported("--engine", "an engine computes the parts of an ONNX model or a physics problem that was split with --parts (dyne partition --parts auto, or --parts N); this directory holds something else"));
            }
            if settings.save.is_some() && !dir.join(TASK_FILE).exists() {
                return Err(SplitError::mode_unsupported("--save", "a run is saved if its parts are computed in turns (dyne partition --parts auto, or --parts 1) and for training; this directory holds neither"));
            }
            if dir.join("plan.json").exists() && !dir.join(TASK_FILE).exists() {
                if let Some(name) = ["--target-seed", "--rate"].into_iter().find(|n| option(n).is_some()) {
                    return Err(SplitError::bad_input(name, "it is for a plan of the task `train`"));
                }
                if settings.weights_on_disk.is_some() {
                    return Err(SplitError::bad_input("--weights-on-disk", "it is for a plan of the task `train`"));
                }
                let drawn = !dir.join("problem.toml").exists() && (crate::sn::run::is_converted(&dir) || crate::sn::inherit::is_inherited(&dir) || dir.join("model.dynm").exists() || onnx_of(&dir)?.is_some());
                if option("--input-seed").is_some() && !drawn {
                    return Err(SplitError::bad_input("--input-seed", "it is for a model's inputs; a problem's initial values are stated in its file, and a body or a coupling graph has no drawn input"));
                }
            }
            // a plan that `dyne verify` refuses is not run, unless that is asked for
            let report = if set.contains(&"--skip-verify") { run(&dir, &settings)? } else { run_verified(&dir, &settings)? };
            // the statistics are written whatever the comparison says: they are what was run
            if let Some(stats) = option("--stats") {
                crate::error::write_file_atomic(Path::new(stats), report.stats_json().as_bytes())?;
            }
            if report.solve.as_ref().is_some_and(|s| !s.converged) {
                let mode = if report.text.contains("\nmode realtime: ") { "realtime" } else { "exact" };
                return Err(not_converged(&report.text, mode));
            }
            if report.equal_to_single == Some(false) {
                let mode = if report.text.contains("\nmode realtime: ") { "realtime" } else { "exact" };
                // (a value that is not finite is refused even where both runs have it)
                let why = if report.text.contains(": the run did not stay finite") { "the run gave a value that is not finite" } else { "the split run does not agree with one device" };
                return Err(SplitError::mode_unsupported(mode, format!("{why} ({})", report.text.trim_end().replace('\n', "; "))));
            }
            Ok(report.text)
        }
        "verify" => {
            allowed(&["--plan"])?;
            let dir = one("output directory")?;
            if dir.join(crate::schedule::FILE).exists() {
                return match option("--plan") {
                    Some(_) => Err(SplitError::bad_input("--plan", "a schedule has no plans for the loss of a device")),
                    None => crate::schedule::verify(&dir),
                };
            }
            match option("--plan") {
                Some(plan) => crate::heal_cmd::verify_plan(&one("output directory")?, plan),
                None => verify(&one("output directory")?),
            }
        }
        "sn-diagnose" => {
            allowed(&["-o", "--output", "--devices", "--nodes", "--places-file", "--places", "--elements-file", "--neighbors", "--division", "--data", "--seed", "--sample", "--halo", "--probes", "--directions", "--division", "--run-with"])?;
            let devices = devices_of(option("--devices"), option("--nodes"))?;
            crate::sn::diagnose::command(&one("model")?, &|name| option(name).map(str::to_string), &devices)
        }
        "onnx-coverage" => {
            allowed(&[])?;
            onnx_coverage(&one("model")?)
        }
        "replay" => {
            allowed(&["--compare", "--stats", "--old-record"])?;
            crate::heal_cmd::replay(&one("record")?, option("--compare").map(Path::new), option("--stats").map(Path::new), set.contains(&"--old-record"))
        }
        "replace" => {
            allowed(&["--part", "--artifact", "--solver", "--values", "--data", "--allow-unverified"])?;
            let part = number("--part")?.ok_or_else(|| SplitError::bad_input("--part", "the part's number is required"))? as usize;
            if crate::sn::inherit::is_inherited(&one("output directory")?) {
                let Some(solver) = option("--solver").filter(|s| s.ends_with(".toml") && option("--artifact").is_none()) else {
                    return Err(SplitError::mode_unsupported("replace", "a model converted with --convert-mode inherit computes with the original model's weights and formulas in every part; a part can only get the solver of a problem (--solver problem.toml) in place of its outputs"));
                };
                if set.contains(&"--allow-unverified") {
                    return Err(SplitError::bad_input("command line", "for a model that keeps its weights: --part, --solver, --values and --data"));
                }
                return crate::sn::strip::replace(&one("output directory")?, part, Path::new(solver), option("--values"), option("--data"));
            }
            if let Some(name) = ["--values", "--data"].into_iter().find(|n| option(n).is_some()) {
                return Err(SplitError::bad_input(name, "it is for a part of a model that keeps its weights (--convert-mode inherit)"));
            }
            // a network in place of a part's solver (sn::replace), or a new description of the part (heal_cmd)
            match (option("--solver"), option("--artifact")) {
                (Some(_), Some(_)) => return Err(SplitError::bad_input("command line", "--solver and --artifact: give one of the two")),
                // on a converted model: a step of a heat problem in place of a part's small model (sn::kept)
                (Some(solver), None) if solver.ends_with(".toml") => {
                    if set.contains(&"--allow-unverified") {
                        return Err(SplitError::bad_input("--allow-unverified", "for a converted model the conversion's own option applies"));
                    }
                    let dir = one("output directory")?;
                    return Ok(crate::sn::kept::replace(&dir, part, Path::new(solver))? + &crate::board_files::text(&dir)?);
                }
                (Some(_), None) if one("output directory")?.join(crate::sn::kept::FILE).exists() => {
                    return Err(SplitError::mode_unsupported("replace", "in a converted model a part's solver is replaced by a heat problem (.toml), not by a network"));
                }
                (Some(solver), None) => return crate::sn::replace::replace(&one("output directory")?, part, Path::new(solver), set.contains(&"--allow-unverified")),
                _ => {}
            }
            if set.contains(&"--allow-unverified") {
                return Err(SplitError::bad_input("--allow-unverified", "it goes with --solver"));
            }
            let artifact = option("--artifact").ok_or_else(|| SplitError::bad_input("--artifact", "the new description's file (or --solver, a network in place of the part's solver) is required"))?;
            crate::heal_cmd::replace(&one("output directory")?, part, Path::new(artifact))
        }
        "--help" | "-h" | "help" => Ok(help_text()),
        other => Err(SplitError::bad_input("command line", format!("unknown command {other:?}{}; {HELP}", nearest(other, COMMANDS.iter().copied())))),
    }
}

#[cfg(test)]
mod traffic_tests {
    use super::*;

    /// A count of the traffic that fails is shown with its reason, in the text and in the statistics.
    #[test]
    fn a_failed_traffic_count_is_shown() {
        let input = Input::Problem {
            text: String::new(),
            file: crate::problem_file::parse("[problem]\nkind = \"heat\"\ngrid = [16]\nspacing = 1\ndt = 1\nsteps = 1\n\n[coefficients]\nalpha = 0.2\n").unwrap(),
        };
        let part = partition(&input, &DeviceMapInput::from_nodes(2).unwrap(), &PartitionSettings::default()).unwrap();
        // an exchange on an interface the plan does not have
        let sent = |interface| finished(&part.plan, None, RunReport { steps: 1, measured: vec![(interface, 0, 1, 8, 1)], text: "first\nlast\n".to_string(), ..RunReport::default() });
        let good = sent(0);
        assert!(good.traffic.is_some() && good.traffic_error.is_none() && good.text == "first\nlast\n");
        let bad = sent(7);
        assert!(bad.traffic.is_none() && bad.text.contains("the traffic could not be counted: "), "{}", bad.text);
        assert!(bad.stats_json().contains("\"traffic\":{\"error\":{\"code\":\"E_PLAN_INVALID\""), "{}", bad.stats_json());
    }
}
