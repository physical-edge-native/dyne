//! Converted models in the real-time mode: nobody waits for a late message, and the run measures what that costs
//! (issue #590; `docs/design/2027-01-01-converted-models-in-realtime.md`).
//!
//! `dyne run out/` of a conversion made with `--mode realtime` uses the model once per step and, beside it, the same
//! converted model in the synchronous mode on the same inputs. Where a message is late or lost, the device goes on with the
//! newest one it has ([`crate::sn::mailbox`]). The **error** of a step is the relative L2 distance between the two outputs,
//! `|y_late - y_sync| / |y_sync|` over all outputs. It says what late messages cost; how far the converted model is from the original
//! is another number, which the plan has.
//!
//! **What the model is given.** A model that reads its own output (a problem, or one converted with `--recurrent` or
//! `--allow-unverified`) starts from the first input, and each of the two runs goes on with its own output. Any other model gets
//! a series of inputs: the folders of `--inputs` in the order of their names, or, without them, inputs that move in a straight
//! line from one drawn input to the next in [`MOVES`] steps. (With an input that never changes, a late message would cost nothing.)
//!
//! **Delays** are those of the device map: the sender's computation and the latency of the way. `message_delay_s` of the
//! runtime file is added to every way, and `drop_rate` and `seed` say which messages are lost. All of it is simulated in
//! one process.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::Path;
use std::prelude::v1::*;
use std::vec;

use crate::commands::{RunReport, RunSettings};
use crate::error::{SplitError, SplitResult};
use crate::onnx_run::Tensor;
use crate::plan::PartitionPlan;
use crate::rational::Rational;
use crate::sn::mailbox::{Counts, Mailboxes, Way};
use crate::sn::rows::{self, Block, Division, Options, Program};
use crate::sn::run::Loaded;

/// In how many steps a drawn input moves to the next one.
pub const MOVES: u64 = 8;

/// The numbers of every tensor of an input or an output, in the order of the model's.
pub type Numbers = Vec<Vec<f64>>;

/// A converted model that is ready to be used.
pub trait Model {
    /// What its messages are made of.
    type Number: Clone;
    /// The small models, and the global model if there is one.
    fn workers(&self) -> usize;
    /// One use in which every message is in time (`late`: `None`), or one with the mailboxes.
    fn run(&self, x: &Numbers, late: Option<&Mailboxes<Self::Number>>) -> SplitResult<Numbers>;
}

/// What a run is given.
pub enum Given<'a> {
    /// The first input of a model that reads its own output.
    First(Numbers),
    /// The input of every step.
    Series(&'a dyn Fn(u64) -> SplitResult<Numbers>),
}

/// What a run gives.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    /// The error of every step; the first step is a synchronous one and has none.
    pub errors: Vec<f64>,
    /// Whether every message used in the step was the one of the step.
    pub in_time: Vec<bool>,
    /// The outputs of the last step, late and synchronous.
    pub last: Numbers,
    pub last_sync: Numbers,
    pub counts: Counts,
}

impl Series {
    /// The mean and the largest error over the steps after the first; zeros if there is none.
    pub fn mean_and_most(&self) -> (f64, f64) {
        let e = &self.errors[1.min(self.errors.len())..];
        (e.iter().sum::<f64>() / e.len().max(1) as f64, e.iter().fold(0.0, |m: f64, &x| if x > m || x.is_nan() { x } else { m }))
    }
}

/// `|a - b| / |b|` over all numbers; 0 when both are zero.
pub fn distance(a: &Numbers, b: &Numbers) -> f64 {
    let (mut above, mut below) = (0.0, 0.0);
    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
        above += (x - y) * (x - y);
        below += y * y;
    }
    if above == 0.0 { 0.0 } else { (above / below).sqrt() }
}

/// Uses `model` `steps` times with messages that take `ways`, of which the share `loss` is lost.
/// `each(step, late, synchronous)` sees the outputs of every step.
pub fn series<M: Model>(model: &M, given: &Given<'_>, steps: u64, ways: Vec<Vec<Option<Way>>>, loss: f64, seed: u64, each: &mut dyn FnMut(u64, &Numbers, &Numbers)) -> SplitResult<Series> {
    series_with(model, given, steps, Mailboxes::new(ways, loss, seed), each)
}

/// [`series`] with mailboxes of the caller's.
pub fn series_with<M: Model>(model: &M, given: &Given<'_>, steps: u64, mut boxes: Mailboxes<M::Number>, each: &mut dyn FnMut(u64, &Numbers, &Numbers)) -> SplitResult<Series> {
    let mut out = Series { errors: Vec::new(), in_time: Vec::new(), last: Vec::new(), last_sync: Vec::new(), counts: Counts::default() };
    for step in 0..steps {
        let (x, x_sync) = match given {
            Given::First(first) if step == 0 => (first.clone(), None),
            Given::First(_) => (core::mem::take(&mut out.last), Some(core::mem::take(&mut out.last_sync))),
            Given::Series(of) => (of(step)?, None),
        };
        let before = boxes.counts();
        out.last = model.run(&x, Some(&boxes))?;
        out.last_sync = model.run(x_sync.as_ref().unwrap_or(&x), None)?;
        out.errors.push(distance(&out.last, &out.last_sync));
        out.in_time.push(boxes.all_in_time_since(&before));
        each(step, &out.last, &out.last_sync);
        boxes.next_step();
    }
    out.counts = boxes.counts();
    Ok(out)
}

/// Inputs that move in a straight line from one drawn input to the next in [`MOVES`] steps: tensors of `sizes` numbers in `[-1, 1)`.
pub fn moving(sizes: &[usize], seed: u64, step: u64) -> Numbers {
    let drawn = |k: u64| -> Numbers {
        let mut rng = crate::sn::data::Rng(seed.wrapping_add(k.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        sizes.iter().map(|&n| (0..n).map(|_| rng.symmetric()).collect()).collect()
    };
    let (from, to, at) = (drawn(step / MOVES), drawn(step / MOVES + 1), (step % MOVES) as f64 / MOVES as f64);
    from.iter().zip(&to).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + (b - a) * at).collect()).collect()
}

impl Model for Loaded {
    type Number = f64;
    fn workers(&self) -> usize {
        self.parts.len() + usize::from(self.global.is_some())
    }
    fn run(&self, x: &Numbers, late: Option<&Mailboxes<f64>>) -> SplitResult<Numbers> {
        Ok(vec![self.run_split_late(&x.concat(), late)?.outputs])
    }
}

/// A message-passing model that keeps its weights, with its rows divided.
pub struct Rows {
    pub program: Program,
    pub division: Division,
}

impl Rows {
    /// The shape of input `k`.
    pub fn shape(&self, k: usize) -> Vec<usize> {
        let (space, row) = self.program.shape_of(k);
        core::iter::once(self.program.spaces[space].rows).chain(row.iter().copied()).collect()
    }
}

impl Model for Rows {
    type Number = f32;
    fn workers(&self) -> usize {
        self.division.parts.len() + usize::from(self.division.global.is_some())
    }
    fn run(&self, x: &Numbers, late: Option<&Mailboxes<f32>>) -> SplitResult<Numbers> {
        if x.len() != self.program.inputs {
            return Err(SplitError::bad_input("input", std::format!("{} inputs; the model has {}", x.len(), self.program.inputs)));
        }
        let blocks: Vec<Block> = x.iter().enumerate().map(|(k, v)| Block { dims: self.shape(k), data: v.iter().map(|&v| v as f32).collect() }).collect();
        let (out, _) = rows::run_late(&self.program, &self.division, &blocks, Options::default(), late)?;
        Ok(out.into_iter().map(|b| b.data.into_iter().map(f64::from).collect()).collect())
    }
}

/// What the runtime file says about the messages.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trouble {
    /// Seconds every message takes more than its way's latency.
    pub delay_s: Option<Rational>,
    /// The share of the messages that is lost, and the seed it is drawn from.
    pub loss: f64,
    pub seed: u64,
}

/// Whether `dir` holds a conversion for the realtime mode that is run here: any but a whole-body controller's, which
/// `dyne run --serve` runs.
pub fn runs(dir: &Path) -> SplitResult<bool> {
    let form = crate::sn::roles::form_of(dir);
    if form.as_deref() == Some("limbs") || !(crate::sn::run::is_converted(dir) || crate::sn::inherit::is_inherited(dir)) {
        return Ok(false);
    }
    let text = std::fs::read_to_string(dir.join("plan.json")).map_err(|e| SplitError::io(&dir.join("plan.json"), &e))?;
    Ok(PartitionPlan::from_json(&text)?.mode == "realtime")
}

/// The ways between the workers of `plan`, in steps of `dt` seconds. (What the global model computes is not in the plan
/// and counts as no time.) Two parts without an interface send each other nothing.
pub fn ways(plan: &PartitionPlan, resource: &crate::resource::Resource, dt: Rational, trouble: &Trouble) -> SplitResult<Vec<Vec<Option<Way>>>> {
    let graph = resource.graph();
    let ways = crate::commands::Ways::of(plan, &graph);
    let more = trouble.delay_s.unwrap_or(Rational::ZERO).checked_div(dt).ok_or_else(inexact)?;
    let parts = plan.parts.len();
    let mut out = vec![vec![None; parts + 1]; parts + 1];
    let mut put = |a: usize, b: usize, from: &str, to: &str, work: u64| -> SplitResult<()> {
        if from != to {
            let (delay, compute) = ways.message(from, to, work, dt)?;
            out[a][b] = Some((delay.checked_add(more).unwrap_or(delay), compute));
        }
        Ok(())
    };
    let device = |p: usize| plan.parts[p].device.as_str();
    for i in &plan.interfaces {
        for (a, b) in [(i.a, i.b), (i.b, i.a)] {
            put(a, b, device(a), device(b), plan.parts[a].compute)?;
        }
    }
    if let Some(g) = &plan.global {
        for p in 0..parts {
            put(p, parts, device(p), &g.device, plan.parts[p].compute)?;
            put(parts, p, &g.device, device(p), 0)?;
        }
    }
    Ok(out)
}

/// What one use sends: `(from part, to part, bytes of one exchange, exchanges)`, and the bytes of every part to and from the
/// global model.
struct PerUse {
    between: Vec<(usize, usize, u64, u64)>,
    with_global: Vec<(usize, u128)>,
}

/// `dyne run out/` of a conversion made with `--mode realtime` (the module's description).
pub fn run_dir(dir: &Path, settings: &RunSettings, trouble: &Trouble) -> SplitResult<RunReport> {
    if settings.verify_single {
        return Err(SplitError::mode_unsupported("--verify-single", "a run in the realtime mode is compared with the same model in the synchronous mode anyway, step by step"));
    }
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("plan.json")).map_err(|e| SplitError::io(&dir.join("plan.json"), &e))?)?;
    match crate::sn::roles::form_of(dir).as_deref() {
        None if crate::sn::run::is_converted(dir) => {
            let model = Loaded::from_dir(dir)?;
            let a = &model.arrangement;
            let bytes = model.format().bytes();
            let (rounds, first) = (u64::from(model.parts[0].rounds), model.run_split(&vec![0.0; a.elements_in])?);
            let per_use = PerUse {
                between: first.exchanged.iter().map(|&(a, b, n)| (a, b, n * bytes, rounds)).collect(),
                with_global: first.with_global.iter().map(|&(p, up, down)| (p, u128::from((up + down) * bytes))).collect(),
            };
            let feeds = a.elements_in == a.elements_out && crate::sn::stability::repeated(&plan.guarantees.stability).is_ok();
            let start = if feeds { Some(crate::sn::run::input(dir, &model, settings)?) } else { None };
            let ways = ways(&plan, &crate::sn::run::resource_of(dir)?, step_of(dir, &plan)?, trouble)?;
            report(dir, settings, trouble, &plan, &model, ways, &[vec![a.elements_in]], &[None], per_use, start)
        }
        None if !crate::sn::inherit::is_inherited(dir) => Err(SplitError::bad_input("plan.json", "the directory is not the output of a conversion")),
        None => {
            let (_, program, division) = crate::sn::inherit::read_dir(dir)?;
            let model = Rows { program, division };
            let shapes: Vec<Vec<usize>> = (0..model.program.inputs).map(|k| model.shape(k)).collect();
            let sent = rows::planned(&model.program, &model.division)?;
            let per_use = per_use(&sent, model.division.sending.number_bytes(), plan.parts.len());
            let ways = ways(&plan, &crate::sn::run::resource_of(dir)?, step_of(dir, &plan)?, trouble)?;
            report(dir, settings, trouble, &plan, &model, ways, &shapes, &vec![None; shapes.len()], per_use, None)
        }
        Some("roles") => {
            let model = crate::sn::roles::Ready::from_dir(dir, &plan)?;
            let (shapes, fixed): (Vec<Vec<usize>>, Vec<Option<Vec<f64>>>) = model.inputs(settings.input_seed)?.into_iter().unzip();
            let dt = step_of(dir, &plan)?;
            let more = trouble.delay_s.unwrap_or(Rational::ZERO).checked_div(dt).ok_or_else(inexact)?;
            let ways = model.ways(&crate::sn::run::resource_of(dir)?.graph(), dt, more)?;
            report(dir, settings, trouble, &plan, &model, ways, &shapes, &fixed, per_use(&model.sent()?, 4, plan.parts.len()), None)
        }
        Some("attention") => {
            let model = crate::sn::tokens::Ready::from_dir(dir, &plan)?;
            let shapes = model.shapes();
            let ways = ways(&plan, &crate::sn::run::resource_of(dir)?, step_of(dir, &plan)?, trouble)?;
            let per_use = per_use(model.sent(), 4, plan.parts.len());
            report(dir, settings, trouble, &plan, &model, ways, &shapes, &vec![None; shapes.len()], per_use, None)
        }
        Some(other) => Err(SplitError::mode_unsupported("realtime", std::format!("a conversion of the form {other:?} is run in the synchronous mode (`exact`)"))),
    }
}

fn inexact() -> SplitError {
    SplitError::bad_input("message_delay_s", "delay / step does not fit an exact 128-bit fraction")
}

/// The seconds of a step.
fn step_of(dir: &Path, plan: &PartitionPlan) -> SplitResult<Rational> {
    Rational::ONE.checked_div(crate::sn::run::rate_of(dir, plan)?).ok_or_else(|| SplitError::bad_input("--rate-hz", "the model is never used"))
}

fn per_use(sent: &rows::Sent, number_bytes: u64, parts: usize) -> PerUse {
    let of = |m: &std::collections::BTreeMap<usize, u64>, p: usize| u128::from(number_bytes * m.get(&p).copied().unwrap_or(0));
    PerUse {
        between: sent.between.iter().map(|(&(a, b), &n)| (a, b, number_bytes * n, 1)).collect(),
        with_global: (0..parts).map(|p| (p, of(&sent.summaries, p) + of(&sent.corrections, p))).collect(),
    }
}

/// Runs the model and writes the report. `ways`: between the workers. `fixed`: the inputs that stay the same when none are given. `start`: the first input, the steps and what the input is called, for a model that reads
/// its own output.
#[allow(clippy::too_many_arguments)]
fn report<M: Model>(dir: &Path, settings: &RunSettings, trouble: &Trouble, plan: &PartitionPlan, model: &M, mut ways: Vec<Vec<Option<Way>>>, shapes: &[Vec<usize>], fixed: &[Option<Vec<f64>>], per_use: PerUse, start: Option<(Vec<f64>, u64, String)>) -> SplitResult<RunReport> {
    let rate = crate::sn::run::rate_of(dir, plan)?;
    ways.truncate(model.workers());
    let sizes: Vec<usize> = shapes.iter().map(|d| d.iter().product()).collect();
    // the input of every step
    let sets: Vec<(String, Vec<Tensor>)> = match &settings.inputs {
        Some(folder) if start.is_none() => crate::model_inputs::input_sets(folder, shapes.len())?,
        _ => Vec::new(),
    };
    for (name, tensors) in &sets {
        if let Some(k) = (0..shapes.len()).find(|&k| tensors[k].data.len() != sizes[k] || (shapes[k].len() > 1 && tensors[k].dims != shapes[k])) {
            return Err(SplitError::bad_input("--inputs", std::format!("input {k} of {name:?} has the shape {:?}; the model reads {:?}", tensors[k].dims, shapes[k])));
        }
    }
    let of = |step: u64| -> SplitResult<Numbers> {
        Ok(match sets.get(step as usize) {
            Some((_, tensors)) => tensors.iter().map(|t| t.data.clone()).collect(),
            None => moving(&sizes, settings.input_seed, step).into_iter().zip(fixed).map(|(x, f)| f.clone().unwrap_or(x)).collect(),
        })
    };
    let (given, steps, named) = match start {
        Some((x, steps, named)) => (Given::First(vec![x]), steps, std::format!("{named}; every step reads the outputs of the one before")),
        None if sets.is_empty() => (Given::Series(&of), settings.steps.unwrap_or(4 * MOVES), std::format!("inputs that move from one drawn from the seed {} to the next in {MOVES} steps", settings.input_seed)),
        None => {
            if settings.steps.is_some_and(|s| s > sets.len() as u64) {
                return Err(SplitError::bad_input("--steps", std::format!("more steps than the {} inputs", sets.len())));
            }
            (Given::Series(&of), settings.steps.unwrap_or(sets.len() as u64), std::format!("the inputs in {}", settings.inputs.as_ref().map_or(String::new(), |p| p.display().to_string())))
        }
    };
    if steps == 0 {
        return Err(SplitError::bad_input("--steps", "at least one step"));
    }
    let run = series(model, &given, steps, ways, trouble.loss, trouble.seed, &mut |_, _, _| {})?;
    let (mean, most) = run.mean_and_most();
    let finite = run.last.iter().flatten().all(|v| v.is_finite());
    let c = &run.counts;
    let mut text = std::format!("converted model ({}): {} small models, {steps} steps, {} per second, {named}\n", plan.kind, plan.parts.len(), crate::device_map::decimal(rate));
    text += "mode realtime: no device waits; it goes on with the newest message of each kind that has arrived (the first step waits for all). Delays and losses are simulated in one process\n";
    text += &std::format!("messages: {} sent, {} lost; an older one was used {} times, up to {} steps old\n", c.sent, c.lost, c.older, c.oldest);
    text += &std::format!("difference from the synchronous mode, |late - synchronous| / |synchronous| over all outputs: mean {mean:e}, largest {most:e}, last step {:e}\n", run.errors.last().copied().unwrap_or(0.0));
    if !finite {
        text += "the run did not stay finite\n";
    }
    let mut measured = Vec::new();
    for &(from, to, bytes, exchanges) in &per_use.between {
        let id = plan.interfaces.iter().find(|i| (i.a, i.b) == (from.min(to), from.max(to))).map_or(usize::MAX, |i| i.id);
        measured.push((id, from, to, bytes, exchanges * steps));
    }
    let with_global: Vec<(usize, u128)> = per_use.with_global.iter().map(|&(p, b)| (p, b * u128::from(steps))).collect();
    let traffic = Some(crate::sn::run::counted_traffic(dir, plan, &measured, &with_global, steps)?);
    if let Some(folder) = &settings.outputs {
        for (k, v) in run.last.iter().enumerate() {
            let t = Tensor::new(crate::onnx_run::Dtype::F64, vec![v.len()], v.clone())?;
            crate::error::write_file_atomic(folder.join(std::format!("output_{k}.pb")), &t.to_bytes())?;
        }
    }
    let number = |x: f64| if x.is_finite() { std::format!("{x:?}") } else { "null".to_string() };
    let late = std::format!(
        "{{\"errors\":[{}],\"finite\":{finite},\"largest_error\":{},\"lost\":{},\"mean_error\":{},\"older_used\":{},\"oldest_steps\":{},\"sent\":{}}}",
        run.errors.iter().map(|&e| number(e)).collect::<Vec<_>>().join(","),
        number(most), c.lost, number(mean), c.older, c.oldest, c.sent
    );
    let values: Vec<f64> = run.last.into_iter().flatten().collect();
    let values_sha256 = crate::sha256::sha256_hex(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    if !finite {
        return Err(SplitError::mode_unsupported("realtime", std::format!("the run gave a value that is not finite ({})", text.trim_end().replace('\n', "; "))));
    }
    Ok(RunReport { values, values_sha256, steps, measured, text, traffic, late: Some(late), ..RunReport::default() })
}
