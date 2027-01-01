//! One call to split a problem, run it and check it bit for bit (issue #381).
//!
//! [`split_and_run`] puts the crate's pieces together in the order a new user needs them:
//!
//! 1. **choose a split** ([`Choice`]): a split you give, the best of several candidates by the cost model, or
//!    [`crate::partition::greedy`];
//! 2. **check it** against the hard constraints ([`crate::check`]: memory, deadline, power, raw data, links) and
//!    stop if it breaks one, unless [`Options::allow_violations`] is set;
//! 3. **run it**, one thread per device exchanging only messages ([`crate::threads::run_threads`]);
//!    With [`Options::network`] the split runs over a virtual network with message loss, delay and reordering
//!    instead ([`crate::netrun`]);
//! 4. **run the single-device reference** ([`crate::exec::run_single`]) and compare the two results bit for bit,
//!    and the bytes actually sent with the cost model's;
//! 5. if the two differ, **find the first difference** ([`Difference`], issue #382): the first step after which a
//!    vertex's value differs, the lowest such vertex, its device, both values as bits, and which of its inputs come
//!    from other devices.
//!
//! The search for the first difference replays the split and the single run with the sequential executor
//! ([`crate::exec::run`]), bisecting on the number of steps (about 2·log2(steps) replays). For a model whose update
//! depends only on its arguments, as [`VertexModel`] asks, the sequential executor and the threads give the same
//! bits, so the replay finds the difference the threads produced. If the replay finds none, the model depends on
//! something outside its arguments, for example state shared between vertices or the threads' timing. The
//! conditions under which a split stays bit-exact, and the ways it breaks, are in
//! `docs/2026-12-12-bit-exact-conditions.md`. A reduction over a block (condition B1) is the usual cause.
//!
//! The pieces stay public; this module only composes them. The costs in the [`Outcome`] come from the cost model
//! ([`crate::evaluate`]), not from timing the threads. They are only as good as the figures you give for the
//! vertices and devices.
//!
//! ```
//! use dyne_split::build::{chain, rectangles};
//! use dyne_split::exec::VertexModel;
//! use dyne_split::pipeline::{split_and_run, Choice, Options};
//! use dyne_split::{Device, Devices, Link, Vertex};
//!
//! // A 1D heat chain of 40 points with fixed ends.
//! struct Heat;
//! impl VertexModel for Heat {
//!     type State = f64;
//!     fn init(&self, v: usize) -> f64 { if v == 20 { 100.0 } else { 0.0 } }
//!     fn value(&self, _v: usize, s: &f64) -> f64 { *s }
//!     fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
//!         if v == 0 || v == 39 { return *u; }
//!         *u + 0.25 * (input(v - 1) - 2.0 * *u + input(v + 1))
//!     }
//! }
//!
//! let problem = chain(40, Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None });
//! let dev = Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
//! let devices = Devices {
//!     devices: vec![dev, dev],
//!     links: vec![Link { a: 0, b: 1, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 }],
//! };
//! let options = Options::new(Choice::Given(rectangles([40], [2])));
//! let out = split_and_run(&problem, &devices, &Heat, 100, &options).unwrap();
//! assert!(out.bit_exact && out.traffic_matches_model);
//! ```
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-16.

use core::fmt;
use std::format;
use std::vec::Vec;

use crate::exec::{run, run_single, ExecError, Run, VertexModel};
use crate::partition::{greedy, multilevel, GreedyOptions, MultilevelOptions};
use crate::netrun::{run_virtnet, NetOptions, NetStats};
use crate::threads::{run_threads, run_threads_table};
use crate::{check, evaluate, Devices, Problem, Report, Split, Violation};

/// How [`split_and_run`] chooses the split.
#[derive(Clone, Debug)]
pub enum Choice {
    /// Use this split.
    Given(Split),
    /// The best of these candidates: first the ones that break no hard constraint, then the shortest step time
    /// by the cost model, then the fewest bytes per step, then the earliest in the list.
    Best(Vec<Split>),
    /// Grow one region per device and refine it ([`crate::partition::greedy`]); works on any problem graph.
    Greedy(GreedyOptions),
    /// Coarsen, split and refine level by level ([`crate::partition::multilevel`], issue #451); any problem graph.
    Multilevel(MultilevelOptions),
    /// The cost model's best (as [`Choice::Best`]) of these candidates followed by the general partitioners:
    /// `greedy` and `multilevel`, each without a neighbour limit and with the boards' limit of
    /// [`crate::board::MAX_LINKS`] (issue #457). Give the structured shapes you know as candidates (for example
    /// [`crate::partition::best_grid_split`] or rectangles); [`Outcome::candidates`] lists them first, then the four
    /// general splits in that order.
    Auto(Vec<Split>),
}

/// The general partitioners [`Choice::Auto`] adds: greedy and multilevel without a limit (when `limited_only` is
/// false) and with the boards' neighbour limit.
fn general_candidates(problem: &Problem, devices: &Devices, limited_only: bool) -> Vec<Split> {
    use crate::board::MAX_LINKS;
    let g4 = GreedyOptions { max_neighbours: Some(MAX_LINKS), ..GreedyOptions::default() };
    let m4 = MultilevelOptions { max_neighbours: Some(MAX_LINKS), ..MultilevelOptions::default() };
    let mut out = Vec::new();
    if !limited_only {
        out.push(greedy(problem, devices, GreedyOptions::default()));
    }
    out.push(greedy(problem, devices, g4));
    if !limited_only {
        out.push(multilevel(problem, devices, MultilevelOptions::default()));
    }
    out.push(multilevel(problem, devices, m4));
    out
}

/// Options of [`split_and_run`].
#[derive(Clone, Debug)]
pub struct Options {
    /// How to choose the split.
    pub choice: Choice,
    /// The step deadline in seconds for [`crate::check`] (`f64::INFINITY`: none).
    pub deadline_s: f64,
    /// Run the split even if it breaks a hard constraint (the [`Outcome`] still lists them).
    pub allow_violations: bool,
    /// Run the split over a virtual network with message loss, delay and reordering ([`crate::netrun`], issue
    /// #397) instead of threads that deliver every message at once. `None`: threads.
    pub network: Option<NetOptions>,
}

impl Options {
    /// The given choice, no deadline, stop on a broken constraint.
    pub fn new(choice: Choice) -> Self {
        Options { choice, deadline_s: f64::INFINITY, allow_violations: false, network: None }
    }
}

/// What [`split_and_run`] found.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The split that was run.
    pub split: Split,
    /// Its costs per step by the cost model ([`crate::evaluate`]).
    pub report: Report,
    /// The hard constraints it breaks (empty unless [`Options::allow_violations`] was set).
    pub violations: Vec<Violation>,
    /// The run over the devices (one thread each).
    pub split_run: Run,
    /// The single-device reference run.
    pub single_run: Run,
    /// Every vertex's final value has the same bits in both runs.
    pub bit_exact: bool,
    /// The bytes sent between devices in every step equal the cost model's bytes per step.
    pub traffic_matches_model: bool,
    /// When the runs differ: where they first differ ([`Difference`]). `None` when they agree, and also when they
    /// differ but a sequential replay does not reproduce it (the model then depends on more than its arguments).
    pub first_difference: Option<Difference>,
    /// What the virtual network did, when [`Options::network`] was set.
    pub network: Option<NetStats>,
    /// With [`Choice::Best`]: every candidate as evaluated, in the order given, with the hard constraints it breaks
    /// (issue #399). Empty for the other choices.
    pub candidates: Vec<Candidate>,
}

/// A candidate split of [`Choice::Best`] as evaluated by the cost model.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// Its position in the list given.
    pub index: usize,
    /// Its modelled step time in seconds (infinite if the split is malformed).
    pub step_s: f64,
    /// Its modelled bytes between devices per step.
    pub bytes: u64,
    /// The hard constraints it breaks; empty if it is allowed.
    pub violations: Vec<Violation>,
}

/// Where a split run and the single-device run first differ (issue #382).
#[derive(Clone, Debug, PartialEq)]
pub struct Difference {
    /// Values first differ after this many steps (1 = after the first step).
    pub after_steps: u64,
    /// The lowest-numbered vertex whose value differs then.
    pub vertex: usize,
    /// The device that holds it in the split.
    pub device: usize,
    /// Its value in the split run, as bits (`f64::to_bits`).
    pub split_bits: u64,
    /// Its value in the single-device run, as bits.
    pub single_bits: u64,
    /// Its inputs held by other devices, whose values reached it as messages.
    pub remote_inputs: Vec<usize>,
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The first difference between `split` and one device over `steps` steps, by bisection on replays with the
/// sequential executor; `None` if the replays agree after `steps` steps.
fn first_difference<M: VertexModel>(problem: &Problem, split: &Split, model: &M, steps: u64) -> Result<Option<Difference>, ExecError> {
    let differs = |k: u64| -> Result<Option<(Vec<f64>, Vec<f64>)>, ExecError> {
        let (a, b) = (run(problem, split, model, k)?, run_single(problem, model, k)?);
        Ok(if same_bits(&a.values, &b.values) { None } else { Some((a.values, b.values)) })
    };
    if differs(steps)?.is_none() {
        return Ok(None);
    }
    // the smallest k in 1..=steps whose values differ (0 steps: both hold the initial states, which agree)
    let (mut lo, mut hi) = (0u64, steps); // values agree after lo steps, differ after hi steps
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if differs(mid)?.is_some() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let (a, b) = differs(hi)?.expect("differs after hi steps");
    let vertex = (0..a.len()).find(|&v| a[v].to_bits() != b[v].to_bits()).expect("a differing vertex");
    let device = split.device[vertex];
    let remote_inputs = problem.inputs[vertex].iter().copied().filter(|&u| split.device[u] != device).collect();
    Ok(Some(Difference {
        after_steps: hi,
        vertex,
        device,
        split_bits: a[vertex].to_bits(),
        single_bits: b[vertex].to_bits(),
        remote_inputs,
    }))
}

/// Why [`split_and_run`] stopped.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// [`Choice::Best`] was given no candidates.
    NoCandidate,
    /// The chosen split breaks these hard constraints (set [`Options::allow_violations`] to run it anyway).
    Violations(Split, Vec<Violation>),
    /// A run failed: the split does not cover every vertex, or the model read a value that is not an input.
    Exec(ExecError),
}

impl From<ExecError> for Error {
    fn from(e: ExecError) -> Self {
        Error::Exec(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NoCandidate => write!(f, "no candidate split was given"),
            Error::Violations(_, v) => {
                write!(f, "the split breaks {} hard constraint(s)", v.len())?;
                for x in v {
                    write!(f, "; {x}")?;
                }
                Ok(())
            }
            Error::Exec(e) => write!(f, "the run failed: {e:?}"),
        }
    }
}

impl std::error::Error for Error {}

fn choose(problem: &Problem, devices: &Devices, choice: &Choice, deadline_s: f64) -> Result<(Split, Vec<Candidate>), Error> {
    match choice {
        Choice::Given(s) => Ok((s.clone(), Vec::new())),
        Choice::Greedy(opt) => Ok((greedy(problem, devices, *opt), Vec::new())),
        Choice::Multilevel(opt) => Ok((multilevel(problem, devices, *opt), Vec::new())),
        Choice::Auto(extra) => {
            let mut all = extra.clone();
            all.extend(general_candidates(problem, devices, false));
            choose(problem, devices, &Choice::Best(all), deadline_s)
        }
        Choice::Best(cands) => {
            let mut evaluated = Vec::with_capacity(cands.len());
            for (index, s) in cands.iter().enumerate() {
                let violations = check(problem, devices, s, deadline_s);
                // a malformed split cannot be evaluated: rank it last
                let (step_s, bytes) = if s.device.len() == problem.len()
                    && s.device.iter().all(|&d| d < devices.devices.len())
                {
                    let r = evaluate(problem, devices, s);
                    (r.step_s, r.bytes)
                } else {
                    (f64::INFINITY, u64::MAX)
                };
                evaluated.push(Candidate { index, step_s, bytes, violations });
            }
            let mut best: Option<&Candidate> = None;
            for c in &evaluated {
                let key = (!c.violations.is_empty(), c.step_s, c.bytes);
                // strictly better only, so the earliest candidate wins ties
                if best.is_none_or(|b| key < (!b.violations.is_empty(), b.step_s, b.bytes)) {
                    best = Some(c);
                }
            }
            let i = best.ok_or(Error::NoCandidate)?.index;
            Ok((cands[i].clone(), evaluated))
        }
    }
}

/// Chooses a split of `problem` over `devices`, checks it, runs `model` on it for `steps` steps (one thread per
/// device) and on one device, and compares the two bit for bit. See the module documentation.
pub fn split_and_run<M>(problem: &Problem, devices: &Devices, model: &M, steps: u64, options: &Options) -> Result<Outcome, Error>
where
    M: VertexModel + Sync,
    M::State: Send,
{
    let (split, candidates) = choose(problem, devices, &options.choice, options.deadline_s)?;
    let violations = check(problem, devices, &split, options.deadline_s);
    if violations.contains(&Violation::Malformed) {
        return Err(Error::Exec(ExecError::Malformed));
    }
    if !violations.is_empty() && !options.allow_violations {
        return Err(Error::Violations(split, violations));
    }
    let report = evaluate(problem, devices, &split);
    let (split_run, network) = match &options.network {
        None => (run_threads(problem, &split, model, steps)?, None),
        Some(net) => {
            let r = run_virtnet(problem, &split, model, steps, net)?;
            (r.run, Some(r.stats))
        }
    };
    let single_run = run_single(problem, model, steps)?;
    let bit_exact = split_run.values.len() == single_run.values.len()
        && split_run.values.iter().zip(&single_run.values).all(|(a, b)| a.to_bits() == b.to_bits());
    let traffic_matches_model = split_run.bytes_per_step.iter().all(|&b| b == report.bytes);
    let first_difference = if bit_exact { None } else { first_difference(problem, &split, model, steps)? };
    Ok(Outcome { split, report, violations, split_run, single_run, bit_exact, traffic_matches_model, first_difference, network, candidates })
}

impl Outcome {
    /// Vertices per device, in device order.
    pub fn vertices_per_device(&self) -> Vec<usize> {
        let nd = self.report.devices.len();
        let mut n = std::vec![0usize; nd];
        for &d in &self.split.device {
            n[d] += 1;
        }
        n
    }
}

impl fmt::Display for Outcome {
    /// A short summary: the split, its modelled costs, and the verdicts.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for c in self.candidates.iter().filter(|c| !c.violations.is_empty()) {
            write!(f, "candidate {} rejected:", c.index)?;
            for (k, v) in c.violations.iter().enumerate() {
                write!(f, "{} {v}", if k == 0 { "" } else { ";" })?;
            }
            writeln!(f)?;
        }
        writeln!(f, "vertices per device: {:?}", self.vertices_per_device())?;
        writeln!(
            f,
            "cost model, per step: {:.3} ms, {} bytes between devices, {:.3e} J",
            self.report.step_s * 1e3,
            self.report.bytes,
            self.report.joules
        )?;
        for (d, c) in self.report.devices.iter().enumerate() {
            writeln!(
                f,
                "  device {d}: compute {:.3} ms, receive {:.3} ms, sends {} B, receives {} B",
                c.compute_s * 1e3,
                c.receive_s * 1e3,
                c.bytes_out,
                c.bytes_in
            )?;
        }
        if !self.violations.is_empty() {
            writeln!(f, "broken constraints (run anyway): {:?}", self.violations)?;
        }
        if let Some(n) = &self.network {
            writeln!(
                f,
                "virtual network: {} messages delivered, {} attempts lost and sent again, {} arrived out of order, last step done at {:.1} ms",
                n.delivered,
                n.lost,
                n.reordered,
                n.finish_us as f64 / 1e3
            )?;
        }
        writeln!(f, "bytes sent match the cost model: {}", if self.traffic_matches_model { "yes" } else { "no" })?;
        if !self.bit_exact {
            match &self.first_difference {
                Some(d) => writeln!(
                    f,
                    "first difference: after step {}, vertex {} on device {} (split {:#018x}, single {:#018x}), inputs from other devices {:?}",
                    d.after_steps, d.vertex, d.device, d.split_bits, d.single_bits, d.remote_inputs
                )?,
                None => writeln!(
                    f,
                    "first difference: not reproduced by a sequential replay; the model depends on more than its arguments (shared state or timing)"
                )?,
            }
        }
        write!(f, "bit-exact with the single-device run: {}", if self.bit_exact { "yes" } else { "no" })
    }
}

/// What [`split_and_run_on_boards`] found: the PC run, the boards' configurations, and the simulated boards' run.
#[derive(Clone, Debug)]
pub struct OnBoards {
    /// The split chosen and checked on the PC ([`split_and_run`]).
    pub outcome: Outcome,
    /// Each board's configuration and the checksum it must report.
    pub configs: Vec<crate::board::BoardConfig>,
    /// The configurations run as the boards' WebAssembly build on simulated boards.
    pub boards: crate::boards_sim::BoardsRun,
}

/// Why [`split_and_run_on_boards`] stopped.
#[derive(Clone, Debug)]
pub enum BoardsStop {
    /// The PC part stopped ([`split_and_run`]'s error).
    Split(Error),
    /// The boards' firmware cannot carry the plan.
    Plan(crate::board::BoardError),
    /// The simulated boards could not run it.
    Run(crate::boards_sim::BoardsError),
    /// The boards ran, but a board's checksum or the field differs from the PC run.
    Differs(std::boxed::Box<OnBoards>),
}

/// `options` with the boards' neighbour limit (issue #451): `Greedy` and `Multilevel` without a limit get
/// [`crate::board::MAX_LINKS`], `Best` drops the candidates over it while at least one is left, and `Auto` keeps its
/// candidates within it and adds only the limited general partitioners (issue #457). A `Given` split
/// over the limit is refused by [`crate::board::board_configs`] with a readable reason.
fn for_boards(problem: &Problem, devices: &Devices, options: &Options) -> Options {
    use crate::board::{most_neighbours, MAX_LINKS};
    let mut o = options.clone();
    match &mut o.choice {
        Choice::Greedy(g) => {
            g.max_neighbours.get_or_insert(MAX_LINKS);
        }
        Choice::Multilevel(m) => {
            m.max_neighbours.get_or_insert(MAX_LINKS);
        }
        Choice::Best(cands) => {
            let within: Vec<Split> = cands.iter().filter(|s| most_neighbours(problem, s) <= MAX_LINKS).cloned().collect();
            if !within.is_empty() {
                *cands = within;
            }
        }
        Choice::Auto(extra) => {
            // the caller's shapes within the limit, then the general partitioners with the limit
            let mut all: Vec<Split> = extra.iter().filter(|s| most_neighbours(problem, s) <= MAX_LINKS).cloned().collect();
            all.extend(general_candidates(problem, devices, true));
            o.choice = Choice::Best(all);
        }
        Choice::Given(_) => {}
    }
    o
}

/// One call from a problem and the devices at hand to the boards' own solver (issue #413): [`split_and_run`] chooses
/// and checks the split on the PC, the model writes each board's configuration ([`crate::board::BoardModel`]), and
/// [`crate::boards_sim::run_boards`] runs them as `wasm` (split-actor's build for this model) on simulated boards,
/// over [`Options::network`] or, without one, a network losing 10% of the messages with 2 ms latency and up to 4 ms
/// jitter. The split keeps within the boards' limit of [`crate::board::MAX_LINKS`] neighbours where the choice
/// allows it (issue #451): `Greedy` and `Multilevel` are given the limit, and `Best` drops candidates over it. Every board must report its expected checksum and the boards' field must equal the PC run bit for bit;
/// otherwise [`BoardsStop::Differs`] carries what was found.
pub fn split_and_run_on_boards<M>(
    problem: &Problem,
    devices: &Devices,
    model: &M,
    steps: u64,
    options: &Options,
    wasm: &[u8],
) -> Result<OnBoards, BoardsStop>
where
    M: crate::board::BoardModel + Sync,
    M::State: Send,
{
    let steps = model.steps(steps);
    let options = for_boards(problem, devices, options);
    let outcome = split_and_run(problem, devices, model, steps, &options).map_err(BoardsStop::Split)?;
    let nb = outcome.split.device.iter().copied().max().map_or(0, |m| m + 1);
    let peers: Vec<std::string::String> = (0..nb).map(|i| std::format!("<idx {i}>")).collect();
    let configs = model
        .board_configs(&outcome.split, steps, &peers, 1, crate::board::Floats::Exact)
        .map_err(BoardsStop::Plan)?;
    let net = options.network.clone().unwrap_or_else(|| NetOptions::new(0.1, 2000, 2000));
    let boards = crate::boards_sim::run_boards(wasm, &configs, steps, &net).map_err(BoardsStop::Run)?;
    let field = boards.field(&configs, problem.len());
    let same = field.iter().zip(&outcome.split_run.values).all(|(a, b)| a.to_bits() == b.to_bits());
    let found = OnBoards { outcome, configs, boards };
    if found.boards.all_expected && same && found.outcome.bit_exact {
        Ok(found)
    } else {
        Err(BoardsStop::Differs(std::boxed::Box::new(found)))
    }
}

/// What [`run_partitioned`] found.
#[derive(Clone, Debug)]
pub struct PlanOutcome {
    /// The run of the plan: the values, and what was sent per interface and direction.
    pub split_run: crate::exec::TableRun,
    /// The same model on one device.
    pub single_run: Run,
    /// Whether the two give the same bits for every unit.
    pub bit_exact: bool,
    /// Whether the bytes of one exchange and the number of exchanges measured on every interface and direction
    /// equal what the plan's exchange settings say (REQ-EXC-2).
    pub exchange_matches_plan: bool,
    /// What the plan says: `(interface, from part, to part, bytes of one exchange, exchanges)`.
    pub expected_exchange: Vec<(usize, usize, usize, u64, u64)>,
    /// The virtual network's counters, when the plan ran over one.
    pub network: Option<NetStats>,
}

/// Runs a partition plan (issue #561): the exchange is read from the plan
/// ([`crate::plan::PartitionPlan::exchange_table`], which also checks the plan against the graph), the model runs
/// with one thread per device, or over a virtual network when `network` is given, and on one device, and the two
/// results and the measured exchange are compared. The plan's fields must be advanced explicitly; a field solved by
/// iteration runs with [`crate::global::solve_plan`].
pub fn run_partitioned<M>(
    partitioned: &crate::plan::Partitioned,
    model: &M,
    steps: u64,
    network: Option<&NetOptions>,
) -> Result<PlanOutcome, crate::error::SplitError>
where
    M: VertexModel + Sync,
    M::State: Send,
{
    use crate::error::SplitError;
    let plan = &partitioned.plan;
    if let Some(i) = plan.interfaces.iter().find(|i| !matches!(i.exchange.per_step, crate::plan::PerStep::Times(1))) {
        return Err(SplitError::mode_unsupported(
            plan.mode.clone(),
            format!("interface {} exchanges until converged; run the plan with global::solve_plan", i.id),
        ));
    }
    let exec = |e: ExecError| match e {
        ExecError::Malformed => SplitError::plan_invalid("REQ-PLAN-1", "parts", "the plan does not give every unit a part"),
        ExecError::NotAnInput { vertex, input } => {
            SplitError::bad_input(format!("unit {vertex}"), format!("the model read unit {input}, which is not one of its inputs in the graph"))
        }
        ExecError::MissingValue { vertex, input } => SplitError::plan_invalid(
            "REQ-EXC-2",
            "interfaces",
            format!("unit {vertex} read unit {input} of another part, which the plan's exchange does not deliver"),
        ),
    };
    let problem = partitioned.demand.problem();
    let table = plan.exchange_table(&partitioned.demand)?;
    let (split_run, stats) = match network {
        None => (run_threads_table(&problem, &table, model, steps).map_err(exec)?, None),
        Some(net) => {
            let (r, measured) = crate::netrun::run_virtnet_table(&problem, &table, model, steps, net).map_err(exec)?;
            (crate::exec::TableRun { run: r.run, measured }, Some(r.stats))
        }
    };
    let single_run = crate::exec::run_table_single(&problem, &table, model, steps).map_err(exec)?;
    let bit_exact = split_run.run.values.len() == single_run.values.len()
        && split_run.run.values.iter().zip(&single_run.values).all(|(a, b)| a.to_bits() == b.to_bits());
    // This run exchanges values (the model is given vertex by vertex). On a flux interface the plan's bytes are
    // those of the flux form (one flux per cut face from the owner), which a flux-form run measures; here the
    // bytes compared are those of the values the plan's halo and direction select, and the exchanges are the plan's.
    let mut expected_exchange = plan.expected_exchange(&partitioned.demand, &table, steps);
    for (e, f) in expected_exchange.iter_mut().zip(&table.flows) {
        if plan.interfaces[f.interface].exchange.form == crate::plan::Form::Flux {
            e.3 = table.flow_bytes(&problem, f);
        }
    }
    let got: Vec<_> = split_run.measured.iter().map(|m| (m.interface, m.from, m.to, m.bytes_per_exchange, m.exchanges)).collect();
    let exchange_matches_plan = got == expected_exchange;
    Ok(PlanOutcome { split_run, single_run, bit_exact, exchange_matches_plan, expected_exchange, network: stats })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{chain, rectangles};
    use crate::{Device, Link, Vertex};

    struct Heat;
    impl VertexModel for Heat {
        type State = f64;
        fn init(&self, v: usize) -> f64 {
            if (10..14).contains(&v) {
                100.0
            } else {
                0.0
            }
        }
        fn value(&self, _v: usize, s: &f64) -> f64 {
            *s
        }
        fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
            if v == 0 || v == 29 {
                return *u;
            }
            *u + 0.25 * (input(v - 1) - 2.0 * *u + input(v + 1))
        }
    }

    fn devices(speeds: &[f64], memory: u64) -> Devices {
        let mut d = Devices::default();
        for &s in speeds {
            d.devices.push(Device { ops_per_s: s, memory, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
        }
        for a in 0..speeds.len() {
            for b in a + 1..speeds.len() {
                d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        d
    }

    fn problem() -> Problem {
        chain(30, Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None })
    }

    fn split_of(counts: &[usize]) -> Split {
        let mut device = Vec::new();
        for (d, &c) in counts.iter().enumerate() {
            device.extend(core::iter::repeat_n(d, c));
        }
        Split { device }
    }

    #[test]
    fn every_choice_runs_bit_exact() {
        let (p, d) = (problem(), devices(&[1e6, 1e6, 4e6], 1 << 20));
        for choice in [
            Choice::Given(rectangles([30], [3])),
            Choice::Greedy(GreedyOptions::default()),
            Choice::Best(std::vec![rectangles([30], [3]), split_of(&[5, 5, 20])]),
        ] {
            let out = split_and_run(&p, &d, &Heat, 50, &Options::new(choice)).unwrap();
            assert!(out.bit_exact && out.traffic_matches_model, "{out}");
            assert_eq!(out.split_run.values.len(), 30);
        }
    }

    #[test]
    fn best_prefers_the_shorter_step() {
        // device 2 is four times faster: giving it more points shortens the step
        let (p, d) = (problem(), devices(&[1e6, 1e6, 4e6], 1 << 20));
        let even = rectangles([30], [3]);
        let weighted = split_of(&[5, 5, 20]);
        let out = split_and_run(&p, &d, &Heat, 5, &Options::new(Choice::Best(std::vec![even, weighted.clone()]))).unwrap();
        assert_eq!(out.split, weighted);
        assert_eq!(out.vertices_per_device(), std::vec![5, 5, 20]);
    }

    #[test]
    fn a_broken_constraint_stops_unless_allowed() {
        // 16 bytes per vertex, 100 bytes per device: ten vertices do not fit
        let (p, d) = (problem(), devices(&[1e6, 1e6, 1e6], 100));
        let choice = Choice::Given(rectangles([30], [3]));
        match split_and_run(&p, &d, &Heat, 5, &Options::new(choice.clone())) {
            Err(Error::Violations(_, v)) => assert!(matches!(v[0], Violation::Memory { .. }), "{v:?}"),
            other => panic!("expected a memory violation, got {other:?}"),
        }
        let mut opt = Options::new(choice);
        opt.allow_violations = true;
        let out = split_and_run(&p, &d, &Heat, 5, &opt).unwrap();
        assert!(out.bit_exact && !out.violations.is_empty());
    }

    /// A model that breaks the contract the way a reduction over a block does (condition B1 of the bit-exact
    /// document): from the fourth step on, vertex 10 adds a small multiple of the sum of the values updated before
    /// it in the same step, which it learns from state shared between vertices. On one device that is vertices
    /// 0..10; with vertices 0..15 on device 1 and 15..30 on device 0, the sequential executor updates device 0
    /// first, so the sum also holds 15..30 and vertex 10 (on device 1) differs after step 4.
    struct OrderDependent {
        running: std::sync::Mutex<(u64, f64)>, // (step, sum of the values updated so far in that step)
    }
    impl VertexModel for OrderDependent {
        type State = f64;
        fn init(&self, v: usize) -> f64 {
            *self.running.lock().unwrap() = (u64::MAX, 0.0);
            v as f64 * 0.1
        }
        fn value(&self, _v: usize, s: &f64) -> f64 {
            *s
        }
        fn update(&self, v: usize, step: u64, u: &f64, _input: &dyn Fn(usize) -> f64) -> f64 {
            let mut r = self.running.lock().unwrap();
            if r.0 != step {
                *r = (step, 0.0);
            }
            r.1 += *u;
            if v == 10 && step >= 3 {
                // from the fourth step on, vertex 10 adds the running sum: a "reduction" over what came before it
                *u + 1e-3 * r.1
            } else {
                *u
            }
        }
    }

    #[test]
    fn the_first_difference_is_named() {
        let p = problem();
        let d = devices(&[1e6, 1e6], 1 << 20);
        // device 1 holds 0..15, device 0 holds 15..30: the sequential executor updates device 0's vertices first
        let mut device = std::vec![1usize; 15];
        device.extend(std::vec![0usize; 15]);
        let split = Split { device };
        let model = OrderDependent { running: std::sync::Mutex::new((u64::MAX, 0.0)) };
        let out = split_and_run(&p, &d, &model, 8, &Options::new(Choice::Given(split))).unwrap();
        // the threads may or may not reproduce the order of the sequential executor; when they do not differ,
        // there is nothing to diagnose
        if out.bit_exact {
            assert!(out.first_difference.is_none());
            return;
        }
        if let Some(diff) = &out.first_difference {
            assert_eq!((diff.after_steps, diff.vertex, diff.device), (4, 10, 1), "{out}");
            assert_ne!(diff.split_bits, diff.single_bits);
            assert!(diff.remote_inputs.is_empty(), "vertex 10's neighbours are on its own device");
            assert!(std::format!("{out}").contains("first difference: after step 4, vertex 10 on device 1"));
        }
    }

    #[test]
    fn the_bisection_finds_the_first_step_and_vertex() {
        let p = problem();
        let mut device = std::vec![1usize; 15];
        device.extend(std::vec![0usize; 15]);
        let split = Split { device };
        let model = OrderDependent { running: std::sync::Mutex::new((u64::MAX, 0.0)) };
        let diff = first_difference(&p, &split, &model, 50).unwrap().expect("the runs differ");
        assert_eq!((diff.after_steps, diff.vertex, diff.device), (4, 10, 1));
        // a model that follows the contract never differs
        assert_eq!(first_difference(&p, &split, &Heat, 50).unwrap(), None);
    }

    #[test]
    fn over_a_lossy_network_it_stays_bit_exact() {
        let (p, d) = (problem(), devices(&[1e6, 1e6, 4e6], 1 << 20));
        let mut opt = Options::new(Choice::Given(rectangles([30], [3])));
        opt.network = Some(NetOptions::new(0.3, 2000, 3000));
        let out = split_and_run(&p, &d, &Heat, 80, &opt).unwrap();
        assert!(out.bit_exact && out.traffic_matches_model, "{out}");
        let n = out.network.as_ref().expect("network statistics");
        assert!(n.lost > 0 && n.reordered > 0, "{n:?}");
        assert!(std::format!("{out}").contains("virtual network: "));
    }

    #[test]
    fn best_says_why_candidates_are_rejected() {
        // 16 bytes per vertex: 30 vertices need 480 bytes; devices of 200 bytes hold at most 12
        let (p, d) = (problem(), devices(&[1e6, 1e6, 1e6], 200));
        let even = rectangles([30], [3]); // 10 each: 160 bytes, fits
        let lopsided = split_of(&[20, 5, 5]); // device 0 needs 320 bytes
        let out = split_and_run(&p, &d, &Heat, 5, &Options::new(Choice::Best(std::vec![lopsided, even.clone()]))).unwrap();
        assert_eq!(out.split, even);
        assert_eq!(out.candidates.len(), 2);
        assert_eq!(out.candidates[0].violations, std::vec![Violation::Memory { device: 0, need: 320, have: 200 }]);
        assert!(out.candidates[1].violations.is_empty());
        let text = std::format!("{out}");
        assert!(text.contains("candidate 0 rejected: device 0 needs 0.3 KiB of memory and has 0.2 KiB"), "{text}");
        // when every candidate breaks a constraint, the error says why in words
        let e = split_and_run(&p, &d, &Heat, 5, &Options::new(Choice::Given(split_of(&[20, 5, 5])))).unwrap_err();
        assert_eq!(std::format!("{e}"), "the split breaks 1 hard constraint(s); device 0 needs 0.3 KiB of memory and has 0.2 KiB");
    }

    #[test]
    fn errors_are_reported() {
        let (p, d) = (problem(), devices(&[1e6, 1e6], 1 << 20));
        assert_eq!(split_and_run(&p, &d, &Heat, 1, &Options::new(Choice::Best(Vec::new()))).unwrap_err(), Error::NoCandidate);
        let short = Split { device: std::vec![0; 10] };
        assert_eq!(
            split_and_run(&p, &d, &Heat, 1, &Options::new(Choice::Given(short))).unwrap_err(),
            Error::Exec(ExecError::Malformed)
        );
    }
}
