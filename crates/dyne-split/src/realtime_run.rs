//! The built-in solvers when messages are late or lost (issue #561): the real-time mode, where no part waits, and
//! the synchronous mode (`exact`), where a lost message is sent again.
//!
//! # Real-time mode ([`run_builtin_realtime`])
//!
//! Every part does its step at its own deadline with **the latest value that has arrived** for each thing it
//! receives; it never waits. The run is simulated in steps: a message sent for step `s` over a directed exchange
//! arrives at the step `arrival(exchange, s)` gives (`s` itself: in time; later: late; `None`: lost). At step
//! `s` a receiver uses, per exchange, the message with the highest send step among those that have arrived by
//! `s`.
//!
//! - `heat`: every part sends the values of its border units, and works out the flux of a cut face for itself from its own
//!   current value and the latest it has of the other side (the initial ones before anything has arrived). For a stable
//!   step a new value is then a weighted mean of values that were there, whatever is late or lost, so the values stay
//!   within the initial ones (and 0 at a fixed edge). The two sides of a face can use values of different ages: what
//!   is conserved in the synchronous mode is not here.
//! - `wave`, `vibration` (flux form): the higher-numbered part sends its border values; the owner computes
//!   each cut face's flux from its own current value and the latest value it has of the other side, applies it,
//!   and sends the fluxes; the other part applies the latest fluxes it has. Before anything has arrived the owner
//!   uses the other side's initial values (exchanged at set-up) and the other part a flux of zero.
//! - `lbm`: each part collides the latest populations it has of its neighbours' border cells (their initial ones
//!   before anything arrives).
//!
//! - `advection_upwind` ([`run_transport_realtime`]) and heat with a part in fixed point
//!   ([`run_heat_realtime_fixed`]): as heat, in the parts' formats.
//! - `poisson` is solved by iteration, one round per step: [`crate::global_realtime`].
//!
//! When every message arrives in time this is the synchronous run, bit for bit. Otherwise the result differs from the
//! single-device run; [`RealtimeRun::error`] gives the relative L2 difference after every step
//! (`|x - reference| / |reference|` over all values), and [`RealtimeRun::within`] whether the final state is within
//! the tolerance, which is the criterion the run is judged by, not something the plan guarantees (1e-5 by default;
//! 1e-3 is the default for arithmetic converted to fixed point; both are settings of
//! [`RealtimeOptions`]). Per exchange the run counts the messages that were late and lost and the steps at which
//! the receiver went on with an older value.
//!
//! # Synchronous mode with lost messages ([`run_builtin_resending`])
//!
//! A message that does not arrive is sent again until it does; nobody goes on without it. The result is the synchronous
//! run's, bit for bit; only the number of sends grows. The resends are counted per exchange, with the longest run
//! of misses in a row (a network whose misses go on is one whose strength has dropped; acting on that is the
//! running system's part).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::balance::{Balance, BalanceOptions};
use crate::builtin_run::{face_coefficients, run_builtin, run_builtin_from, run_builtin_from_in, run_builtin_single_in, unsupported, Arithmetic, BuiltinRun, BuiltinState, Grid, Nb};
use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::lattice::{Lattice, Populations, MOST};
use crate::template::{Boundary, ProblemInstance};

/// The default tolerance of the real-time mode: relative L2 error against the single-device run.
pub const TOLERANCE: f64 = 1e-5;
/// The default tolerance when the arithmetic was converted to fixed point.
pub const TOLERANCE_FIXED_POINT: f64 = 1e-3;

/// Settings of [`run_builtin_realtime`].
pub struct RealtimeOptions<'a> {
    /// The largest relative L2 error against the single-device run that still counts as agreeing.
    pub tolerance: f64,
    /// `arrival(exchange, send step)`: the step at which the message arrives (not before its send step), or `None`
    /// if it is lost. `exchange` is the index of the flow in the exchange table.
    pub arrival: &'a dyn Fn(usize, u64) -> Option<u64>,
}

/// The tolerance a realtime plan states (`guarantees.equivalence.tolerance`), as the nearest `f64`: the one place
/// the setting lives. A plan that was not made for the realtime mode (`guarantees.equivalence.kind` is not
/// `tolerance`) is `E_PLAN_INVALID`.
#[cfg(feature = "std")]
pub fn plan_tolerance(plan: &crate::plan::PartitionPlan) -> Result<f64, SplitError> {
    match (plan.guarantees.equivalence.as_str(), plan.guarantees.equivalence_tolerance) {
        ("tolerance", Some(t)) => Ok(t.to_f64()),
        _ => Err(SplitError::plan_invalid("REQ-EX-2", "guarantees.equivalence", "the plan was not made for the realtime mode: it states no tolerance against one device")),
    }
}

/// [`run_builtin_realtime`] from a partition plan: the exchange table is the plan's, the plan must have been
/// made for the form this run exchanges in ([`crate::builtin_run::check_form`]), and the tolerance the run
/// reports against is the plan's ([`plan_tolerance`]) unless `tolerance` gives another.
#[cfg(feature = "std")]
pub fn run_builtin_realtime_plan(
    kind: &str,
    instance: &ProblemInstance,
    initial: &[f64],
    plan: &crate::plan::PartitionPlan,
    demand: &crate::matching::Demand,
    steps: u64,
    arrival: &dyn Fn(usize, u64) -> Option<u64>,
    tolerance: Option<f64>,
) -> Result<RealtimeRun, SplitError> {
    crate::builtin_run::check_form(kind, plan)?;
    let arithmetic = crate::formats::floats(plan, &format!("the realtime run of \"{kind}\""))?;
    let tolerance = match tolerance {
        Some(t) => t,
        None => plan_tolerance(plan)?,
    };
    let table = plan.exchange_table(demand)?;
    run_builtin_realtime_in(&arithmetic, kind, instance, initial, &table, steps, &RealtimeOptions { tolerance, arrival })
}

/// What happened on one directed exchange (one flow of the table).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delivery {
    pub interface: usize,
    pub from: usize,
    pub to: usize,
    /// The values in one message, counted where it is made up (0 before the first): border values, fluxes, or the 19
    /// populations (9 on a 2D grid) of every border cell.
    pub values: u64,
    pub sent: u64,
    /// Arrived at a later step than they were sent for.
    pub late: u64,
    pub lost: u64,
    /// Steps at which the receiver went on with a value older than that step's.
    pub stale_steps: u64,
    /// The longest run of steps in a row without this step's value.
    pub longest_stale_run: u64,
}

/// The result of [`run_builtin_realtime`].
#[derive(Clone, Debug, PartialEq)]
pub struct RealtimeRun {
    /// The state after every step (as `BuiltinRun::states`).
    pub states: Vec<Vec<f64>>,
    /// The relative L2 difference from the single-device run after every step.
    pub error: Vec<f64>,
    /// The largest of [`RealtimeRun::error`].
    pub worst_error: f64,
    /// The error of the final state: the one the mode's requirement is about.
    pub final_error: f64,
    pub tolerance: f64,
    /// The final state is within the tolerance of the single-device run's.
    pub within: bool,
    /// One entry per flow of the table, in the table's order.
    pub deliveries: Vec<Delivery>,
}

/// The messages of one exchange: those still on their way, and the latest that has arrived.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Channel {
    /// `(arrival step, send step, payload)`.
    pub(crate) pending: Vec<(u64, u64, Vec<f64>)>,
    pub(crate) latest: Option<(u64, Vec<f64>)>,
}

impl Channel {
    pub(crate) fn deliver(&mut self, now: u64) {
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].0 <= now {
                let (_, sent, payload) = self.pending.swap_remove(i);
                if self.latest.as_ref().is_none_or(|(s, _)| *s < sent) {
                    self.latest = Some((sent, payload));
                }
            } else {
                i += 1;
            }
        }
    }
}

pub(crate) fn relative_l2(x: &[f64], reference: &[f64]) -> f64 {
    let (d, r) = crate::norm::difference_squares(x.iter().copied().zip(reference.iter().copied()));
    if r == 0.0 {
        if d == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        libm::sqrt(d / r)
    }
}

/// Runs the built-in solver `kind` in real-time mode, split as `table` says. See the module's description.
///
/// Errors: those of [`run_builtin`] for the problem and the table, and `E_BAD_INPUT` when `arrival` gives a step
/// before the send step.
pub fn run_builtin_realtime(
    kind: &str,
    instance: &ProblemInstance,
    initial: &[f64],
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
) -> Result<RealtimeRun, SplitError> {
    run_builtin_realtime_in(&vec![Arithmetic::F64; table.parts], kind, instance, initial, table, steps, options)
}

/// [`run_builtin_realtime`] with the floating-point format of every part (REQ-MAP-3). A part computes in its own
/// format and rounds what it receives to it. The reference on one device computes in the parts' format when they
/// all have the same, and in `f64` otherwise.
pub fn run_builtin_realtime_in(
    arithmetic: &[Arithmetic],
    kind: &str,
    instance: &ProblemInstance,
    initial: &[f64],
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
) -> Result<RealtimeRun, SplitError> {
    let one = reference_format(arithmetic, table)?;
    // the reference, and all the checks of the problem (kind, stability, sizes)
    let reference = run_builtin_single_in(one, kind, instance, initial, steps)?;
    // the checks of the table against the problem: one synchronous step
    run_builtin(kind, instance, initial, Some(table), steps.min(1))?;
    // every part rounds the initial values to its own format when it starts
    let state = BuiltinState::initial_in(one, kind, instance, initial);
    Ok(realtime_started(arithmetic, kind, instance, &state, &state.values, Vec::new(), reference, table, steps, options, None)?.0)
}

/// [`run_builtin_realtime_in`] with a global model that balances what the parts exchange ([`crate::balance`]); also
/// returns what it did.
#[allow(clippy::too_many_arguments)]
pub fn run_builtin_realtime_balanced(
    arithmetic: &[Arithmetic],
    kind: &str,
    instance: &ProblemInstance,
    initial: &[f64],
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
    balance: &BalanceOptions<'_>,
) -> Result<(RealtimeRun, Balance), SplitError> {
    let one = reference_format(arithmetic, table)?;
    let reference = run_builtin_single_in(one, kind, instance, initial, steps)?;
    run_builtin(kind, instance, initial, Some(table), steps.min(1))?;
    let state = BuiltinState::initial_in(one, kind, instance, initial);
    let mut books = Balance::new(table);
    let run = realtime_started(arithmetic, kind, instance, &state, &state.values, Vec::new(), reference, table, steps, options, Some((balance, &mut books)))?.0;
    Ok((run, books))
}

/// [`run_builtin_realtime`] continued: runs the steps `state.step .. state.step + steps` from `state` (a saved
/// state of an exact or a real-time run), under `table`, and returns the run and the state after it. Nothing is
/// in flight at the start: until a message of this run arrives, a part goes on with the other parts' values of
/// `state` (the saved state is what all parts have in common), and for a wave with a flux of zero where it does not own the
/// face. The steps' numbers given to `arrival` go on from `state.step`. The error is measured against the synchronous
/// single-device run continued from the same state.
pub fn run_builtin_realtime_from(
    kind: &str,
    instance: &ProblemInstance,
    state: &BuiltinState,
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
) -> Result<(RealtimeRun, BuiltinState), SplitError> {
    // the reference and the checks, through the synchronous run continued from the state
    let f64s = vec![Arithmetic::F64; table.parts];
    let reference = run_builtin_from(kind, instance, state, None, steps)?.0.states;
    run_builtin_from(kind, instance, state, Some(table), steps.min(1))?;
    let run = realtime_started(&f64s, kind, instance, state, &state.values, Vec::new(), reference, table, steps, options, None)?.0;
    let after = state_after(kind, state, &run, steps);
    Ok((run, after))
}

/// The state after `steps` steps of `run`, which started from `state`.
fn state_after(kind: &str, state: &BuiltinState, run: &RealtimeRun, steps: u64) -> BuiltinState {
    let leapfrog = kind == "wave" || kind == "vibration";
    match run.states.len() {
        0 => state.clone(),
        len => BuiltinState {
            step: state.step + steps,
            values: run.states[len - 1].clone(),
            previous: match (leapfrog, len) {
                (false, _) => Vec::new(),
                (true, 1) => state.values.clone(),
                (true, _) => run.states[len - 2].clone(),
            },
        },
    }
}

/// A real-time run's state with its messages: the solver's state, what every exchange last delivered and what
/// is still on its way. With it a run can be made in pieces, even one step at a time, and a message lost or late
/// in one piece leaves the receiver with the older value in the next ([`run_builtin_realtime_step`]).
#[derive(Clone, Debug, PartialEq)]
pub struct RealtimeState {
    pub state: BuiltinState,
    /// The values all parts had in common when the messages started: what a part uses of another part until a
    /// first message arrives.
    base: Vec<f64>,
    /// One per flow of the exchange table the pieces run under; empty before the first piece.
    channels: Vec<Channel>,
}

impl RealtimeState {
    /// Nothing sent yet: every part knows `state` (a start, a saved state all parts went back to, or the state
    /// handed over at a change of plan). Take a new one whenever the exchange table changes.
    pub fn new(state: BuiltinState) -> RealtimeState {
        RealtimeState { base: state.values.clone(), state, channels: Vec::new() }
    }

    /// Messages still on their way.
    pub fn in_flight(&self) -> usize {
        self.channels.iter().map(|c| c.pending.len()).sum()
    }
}

/// [`run_builtin_realtime_from`] with the messages kept between calls: runs the steps
/// `state.state.step .. + steps` and returns the run and the state with its messages after them. `steps` calls of
/// one step give the states of one call of `steps` steps. The table must be the one of the earlier pieces
/// (`E_PLAN_INVALID` otherwise; after a change of plan start from [`RealtimeState::new`]). The counts in
/// [`RealtimeRun::deliveries`] are those of this call; the longest run of stale steps does not continue across
/// calls. The error of a call is measured against the synchronous run continued from the state the call started
/// from, so for the error against one uninterrupted single-device run compare the states yourself.
pub fn run_builtin_realtime_step(
    kind: &str,
    instance: &ProblemInstance,
    state: &RealtimeState,
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
) -> Result<(RealtimeRun, RealtimeState), SplitError> {
    run_builtin_realtime_step_in(&vec![Arithmetic::F64; table.parts], kind, instance, state, table, steps, options)
}

/// [`run_builtin_realtime_step`] with the floating-point format of every part, as [`run_builtin_realtime_in`].
pub fn run_builtin_realtime_step_in(
    arithmetic: &[Arithmetic],
    kind: &str,
    instance: &ProblemInstance,
    state: &RealtimeState,
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
) -> Result<(RealtimeRun, RealtimeState), SplitError> {
    if !state.channels.is_empty() && state.channels.len() != table.flows.len() {
        return Err(SplitError::plan_invalid("REQ-EX-2", "state", "the state's messages belong to another exchange table"));
    }
    let reference = run_builtin_from_in(reference_format(arithmetic, table)?, kind, instance, &state.state, None, steps)?.0.states;
    run_builtin_from(kind, instance, &state.state, Some(table), steps.min(1))?;
    let (run, channels) = realtime_started(arithmetic, kind, instance, &state.state, &state.base, state.channels.clone(), reference, table, steps, options, None)?;
    let after = state_after(kind, &state.state, &run, steps);
    Ok((run, RealtimeState { state: after, base: state.base.clone(), channels }))
}

/// The realtime run of a heat problem whose parts are not all in floating point (REQ-EX-2, REQ-MAP-3): every unit
/// computes `model`'s step in its device's format, from the newest values that have arrived; before any has, from
/// the initial ones. A message carries the values of the flow's units. The state is compared with the run on one
/// device in `f64` ([`run_builtin_single`](crate::builtin_run::run_builtin_single)), so the error holds the
/// conversion to fixed point as well as the late messages.
#[cfg(feature = "std")]
pub fn run_heat_realtime_fixed(
    model: &crate::fixed_run::MixedDiffusion,
    instance: &ProblemInstance,
    initial: &[f64],
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
) -> Result<RealtimeRun, SplitError> {
    let reference = run_builtin_single_in(Arithmetic::F64, "heat", instance, initial, steps)?;
    run_builtin("heat", instance, initial, Some(table), steps.min(1))?;
    let run = run_values_realtime(&|_| model, &|_, x| x, initial.len(), reference, table, steps, options, None)?;
    model.check_states(&run.states)?;
    Ok(run)
}

/// The realtime run of transport by a constant flow (`advection_upwind`, REQ-EX-2): a message carries the values of the
/// flow's units, and every unit takes the newest value of its upstream neighbours that has arrived, before any has
/// the initial one. Every part computes in its own floating-point format (`arithmetic`, one per part), and the state
/// is compared with one device in the parts' format, or in `f64` when they differ.
///
/// However late the messages are and whichever are lost, the values stay within the initial ones (and 0, at a fixed
/// edge): for a stable step `sum C <= 1`, and `u' = (1 - sum C) u + sum C × (an earlier value upstream)` is a weighted
/// mean of values that were there. That bounds their size, not the difference from the run on one device.
///
/// `E_MODE_UNSUPPORTED` for a flow that changes during the run, solid cells and a speed per place;
/// `E_PLAN_INVALID` when a part needs a value the table does not deliver.
#[cfg(feature = "std")]
pub fn run_transport_realtime(arithmetic: &[Arithmetic], file: &crate::problem_file::ProblemFile, table: &ExchangeTable, steps: u64, options: &RealtimeOptions<'_>) -> Result<RealtimeRun, SplitError> {
    let solver = transport_solver(file)?;
    let one = reference_format(arithmetic, table)?;
    let of_part: Vec<crate::solvers::GridSolver> = arithmetic.iter().map(|&a| solver.clone().in_arithmetic(a)).collect();
    let initial = file.initial_state()?;
    let reference = crate::flow_run::run_advection_single_in(one, &file.instance, &file.velocity_schedule, &initial, steps)?;
    // the checks of the table against the problem: one synchronous step
    crate::flow_run::run_advection(&file.instance, &file.velocity_schedule, &initial, table, steps.min(1))?;
    run_values_realtime(&|p| &of_part[p], &|p, x| arithmetic[p].round(x), initial.len(), reference, table, steps, options, None)
}

/// [`run_transport_realtime`] with a global model that balances what the parts exchange ([`crate::balance`]); also
/// returns what it did.
#[cfg(feature = "std")]
pub fn run_transport_realtime_balanced(arithmetic: &[Arithmetic], file: &crate::problem_file::ProblemFile, table: &ExchangeTable, steps: u64, options: &RealtimeOptions<'_>, balance: &BalanceOptions<'_>) -> Result<(RealtimeRun, Balance), SplitError> {
    let solver = transport_solver(file)?;
    let one = reference_format(arithmetic, table)?;
    let of_part: Vec<crate::solvers::GridSolver> = arithmetic.iter().map(|&a| solver.clone().in_arithmetic(a)).collect();
    let initial = file.initial_state()?;
    let reference = crate::flow_run::run_advection_single_in(one, &file.instance, &file.velocity_schedule, &initial, steps)?;
    crate::flow_run::run_advection(&file.instance, &file.velocity_schedule, &initial, table, steps.min(1))?;
    let flows: Vec<(usize, usize, f64)> = solver.upstream().into_iter().filter(|&(v, up, _)| table.part[v] != table.part[up]).collect();
    let mut books = Balance::new(table);
    let run = run_values_realtime(
        &|p| &of_part[p],
        &|p, x| arithmetic[p].round(x),
        initial.len(),
        reference,
        table,
        steps,
        options,
        Some(Balanced { options: balance, balance: &mut books, flows: &flows, arithmetic, add: &|r, state: &mut (f64, f64), c| state.0 = r.add(state.0, r.round(c)) }),
    )?;
    Ok((run, books))
}

/// What [`run_values_started`] needs to balance what the parts exchange: what flows, `(to, from, share)`, `share` times
/// the value upstream in a step; and how a cell is given an amount.
#[cfg(feature = "std")]
struct Balanced<'b, S> {
    options: &'b BalanceOptions<'b>,
    balance: &'b mut Balance,
    flows: &'b [(usize, usize, f64)],
    arithmetic: &'b [Arithmetic],
    add: &'b dyn Fn(Arithmetic, &mut S, f64),
}

/// The step of [`run_transport_realtime`], for a problem it can run.
#[cfg(feature = "std")]
pub(crate) fn transport_solver(file: &crate::problem_file::ProblemFile) -> Result<crate::solvers::GridSolver, SplitError> {
    if file.kind != "advection_upwind" {
        return Err(unsupported(&format!("the equation \"{}\" in the realtime run of transport by a flow", file.kind)));
    }
    if !file.velocity_schedule.entries.is_empty() {
        return Err(SplitError::mode_unsupported("realtime", "a flow that changes during the run has no realtime run yet: when it turns round, the parts must switch to another exchange together"));
    }
    crate::solvers::GridSolver::new(file)
}

/// One step of [`run_transport_realtime`] with the messages kept between calls, as [`run_builtin_realtime_step_in`].
/// `solver` computes in the format `arithmetic`, and the caller has checked the table against the problem.
#[cfg(feature = "std")]
pub(crate) fn transport_realtime_step(
    arithmetic: Arithmetic,
    solver: &crate::solvers::GridSolver,
    state: &RealtimeState,
    table: &ExchangeTable,
    options: &RealtimeOptions<'_>,
) -> Result<RealtimeState, SplitError> {
    if !state.channels.is_empty() && state.channels.len() != table.flows.len() {
        return Err(SplitError::plan_invalid("REQ-EX-2", "state", "the state's messages belong to another exchange table"));
    }
    let start = Started { state: state.state.values.iter().map(|&x| (x, 0.0)).collect(), base: &state.base, channels: state.channels.clone(), step: state.state.step };
    let (run, channels) = run_values_started(&|_| solver, &|_, x| arithmetic.round(x), start, Vec::new(), table, 1, options, None)?;
    let values = run.states.into_iter().next_back().expect("one step was asked for");
    Ok(RealtimeState { state: BuiltinState { step: state.state.step + 1, values, previous: Vec::new() }, base: state.base.clone(), channels })
}

/// Where [`run_values_started`] begins.
#[cfg(feature = "std")]
struct Started<'b, S> {
    state: Vec<S>,
    /// What a part takes for a value of another part until a message has arrived.
    base: &'b [f64],
    /// Empty: nothing was sent yet.
    channels: Vec<Channel>,
    step: u64,
}

/// A realtime run in which every message carries the values of its flow's units: every unit takes `model(part)`'s step
/// from the newest values its part has of the others', which are the initial ones until a message has arrived.
/// `received(part, x)` is the value as the part takes it in. The table must deliver every value a part reads, and
/// every step.
#[cfg(feature = "std")]
#[allow(clippy::too_many_arguments)]
fn run_values_realtime<'m, M: crate::exec::VertexModel + 'm>(
    model: &dyn Fn(usize) -> &'m M,
    received: &dyn Fn(usize, f64) -> f64,
    n: usize,
    reference: Vec<Vec<f64>>,
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
    balanced: Option<Balanced<'_, M::State>>,
) -> Result<RealtimeRun, SplitError> {
    let part = &table.part;
    let state: Vec<M::State> = (0..n).map(|v| model(part[v]).init(v)).collect();
    let base: Vec<f64> = (0..n).map(|v| model(part[v]).value(v, &state[v])).collect();
    Ok(run_values_started(model, received, Started { state, base: &base, channels: Vec::new(), step: 0 }, reference, table, steps, options, balanced)?.0)
}

/// [`run_values_realtime`] from a given state and its messages; also returns the messages after it.
#[cfg(feature = "std")]
#[allow(clippy::too_many_arguments)]
fn run_values_started<'m, M: crate::exec::VertexModel + 'm>(
    model: &dyn Fn(usize) -> &'m M,
    received: &dyn Fn(usize, f64) -> f64,
    start: Started<'_, M::State>,
    reference: Vec<Vec<f64>>,
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
    mut balanced: Option<Balanced<'_, M::State>>,
) -> Result<(RealtimeRun, Vec<Channel>), SplitError> {
    let part = &table.part;
    let Started { mut state, base, mut channels, step: first } = start;
    let n = state.len();
    let values = |state: &[M::State]| -> Vec<f64> { (0..n).map(|v| model(part[v]).value(v, &state[v])).collect() };
    let mut cur = values(&state);
    let mut known: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); table.parts];
    for f in &table.flows {
        known[f.to].extend(f.units.iter().map(|&u| (u, received(f.to, base[u]))));
    }
    channels.resize(table.flows.len(), Channel { pending: Vec::new(), latest: None });
    let mut deliveries: Vec<Delivery> = table
        .flows
        .iter()
        .map(|f| Delivery { interface: f.interface, from: f.from, to: f.to, values: 0, sent: 0, late: 0, lost: 0, stale_steps: 0, longest_stale_run: 0 })
        .collect();
    let mut stale_run = vec![0u64; table.flows.len()];
    let mut states = Vec::with_capacity(steps as usize);
    for step in first..first + steps {
        if let Some(b) = &mut balanced {
            let back = b.balance.exchange(b.options, step, &|p| crate::balance::watched(cur.iter().zip(part).filter(|x| *x.1 == p).map(|x| *x.0)))?;
            if back.iter().any(Option::is_some) {
                for (x, &p) in state.iter_mut().zip(part) {
                    if let Some(c) = back[p] {
                        (b.add)(b.arithmetic[p], x, c);
                    }
                }
                cur = values(&state);
            }
        }
        for (i, f) in table.flows.iter().enumerate() {
            let (channel, d) = (&mut channels[i], &mut deliveries[i]);
            let payload: Vec<f64> = f.units.iter().map(|&u| cur[u]).collect();
            d.sent += 1;
            d.values = payload.len() as u64;
            match (options.arrival)(i, step) {
                None => d.lost += 1,
                Some(a) if a < step => return Err(SplitError::bad_input("arrival", format!("a message sent for step {step} cannot arrive at step {a}"))),
                Some(a) => {
                    d.late += u64::from(a > step);
                    channel.pending.push((a, step, payload));
                }
            }
            channel.deliver(step);
            if let Some((_, payload)) = &channel.latest {
                known[f.to].extend(f.units.iter().zip(payload).map(|(&u, &x)| (u, received(f.to, x))));
            }
            if channel.latest.as_ref().is_some_and(|(s, _)| *s == step) {
                stale_run[i] = 0;
            } else {
                stale_run[i] += 1;
                d.stale_steps += 1;
                d.longest_stale_run = d.longest_stale_run.max(stale_run[i]);
            }
        }
        if let Some(b) = &mut balanced {
            for &(to, from, share) in b.flows {
                let (p, q) = (part[to], part[from]);
                let reckoned = |p: usize, x: f64| b.arithmetic[p].mul(b.arithmetic[p].round(share), x);
                b.balance.flowed(p, q, reckoned(p, known[p][&from]), reckoned(q, cur[from]));
            }
        }
        // the table delivers every value a part reads: the caller has checked it
        let next = (0..n).map(|v| model(part[v]).update(v, step, &state[v], &|u| if part[u] == part[v] { cur[u] } else { known[part[v]][&u] })).collect();
        state = next;
        cur = values(&state);
        states.push(cur.clone());
    }
    let error: Vec<f64> = states.iter().zip(&reference).map(|(x, r)| relative_l2(x, r)).collect();
    let worst_error = error.iter().fold(0.0f64, |m, &e| if e > m || e.is_nan() { e } else { m });
    let final_error = error.last().copied().unwrap_or(0.0);
    Ok((RealtimeRun { states, error, worst_error, final_error, tolerance: options.tolerance, within: final_error <= options.tolerance, deliveries }, channels))
}

/// The format of the reference run on one device: the parts' when it is the same for all, else `f64`.
fn reference_format(arithmetic: &[Arithmetic], table: &ExchangeTable) -> Result<Arithmetic, SplitError> {
    if arithmetic.len() != table.parts {
        return Err(SplitError::bad_input("arithmetic", format!("{} formats for {} parts", arithmetic.len(), table.parts)));
    }
    Ok(match arithmetic.first() {
        Some(&first) if arithmetic.iter().all(|&a| a == first) => first,
        _ => Arithmetic::F64,
    })
}

/// The faces between cells of different parts, `(lower, upper, axis)`, in increasing order.
fn cut_faces(grid: &Grid<'_>, part: &[usize], k: &crate::builtin_run::FaceK, ndim: usize) -> Vec<(usize, usize, usize)> {
    let of = |lo: usize, a: usize| {
        let mut off = [0i32; 3];
        off[a] = 1;
        match grid.nb(lo, off) {
            Nb::Unit(hi) if part[lo] != part[hi] && !k.closed(lo, a) => Some((lo, hi, a)),
            _ => None,
        }
    };
    (0..part.len()).flat_map(|lo| (0..ndim).filter_map(move |a| of(lo, a))).collect()
}

/// Adds to every cell what the global model gives its part back before `step`.
fn give_back(balance: &mut Balance, options: &BalanceOptions<'_>, step: u64, part: &[usize], arithmetic: &[Arithmetic], values: &mut [f64]) -> Result<(), SplitError> {
    let back = balance.exchange(options, step, &|p| crate::balance::watched(values.iter().zip(part).filter(|x| *x.1 == p).map(|x| *x.0)))?;
    for (x, &p) in values.iter_mut().zip(part) {
        if let Some(c) = back[p] {
            *x = arithmetic[p].add(*x, arithmetic[p].round(c));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn realtime_started(
    arithmetic: &[Arithmetic],
    kind: &str,
    instance: &ProblemInstance,
    state: &BuiltinState,
    base: &[f64],
    channels_in: Vec<Channel>,
    reference: Vec<Vec<f64>>,
    table: &ExchangeTable,
    steps: u64,
    options: &RealtimeOptions<'_>,
    mut balance: Option<(&BalanceOptions<'_>, &mut Balance)>,
) -> Result<(RealtimeRun, Vec<Channel>), SplitError> {
    crate::template::whole_steps_only(&crate::entries::builtin_template(kind).expect("checked by the reference run"), instance)?;
    let first = state.step;
    let initial: &[f64] = &state.values;
    let made = crate::entries::builtin(kind, instance)?;
    let n = made.graph.len();
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    let mut point_of = vec![0usize; n];
    for (p, u) in made.unit_of[0].iter().enumerate() {
        if let Some(u) = u {
            point_of[*u as usize] = p;
        }
    }
    let grid = Grid { inst: instance, dims: [g(0), g(1), g(2)], unit_of: &made.unit_of[0], point_of };
    let part = &table.part;
    let lbm = kind == "lbm";
    let ndim = instance.grid.len();
    let mut channels: Vec<Channel> = if channels_in.is_empty() { table.flows.iter().map(|_| Channel { pending: Vec::new(), latest: None }).collect() } else { channels_in };
    let mut deliveries: Vec<Delivery> = table
        .flows
        .iter()
        .map(|f| Delivery { interface: f.interface, from: f.from, to: f.to, values: 0, sent: 0, late: 0, lost: 0, stale_steps: 0, longest_stale_run: 0 })
        .collect();
    let mut stale_run = vec![0u64; table.flows.len()];
    let flow_of = |from: usize, to: usize| table.flows.iter().position(|f| f.from == from && f.to == to);
    let send = |i: usize, step: u64, payload: Vec<f64>, channels: &mut Vec<Channel>, deliveries: &mut Vec<Delivery>| -> Result<(), SplitError> {
        deliveries[i].sent += 1;
        deliveries[i].values = payload.len() as u64;
        match (options.arrival)(i, step) {
            None => deliveries[i].lost += 1,
            Some(a) if a < step => return Err(SplitError::bad_input("arrival", format!("a message sent for step {step} cannot arrive at step {a}"))),
            Some(a) => {
                if a > step {
                    deliveries[i].late += 1;
                }
                channels[i].pending.push((a, step, payload));
            }
        }
        Ok(())
    };
    // marks, per flow and step, whether the receiver had this step's value
    let mut mark = |i: usize, fresh: bool, deliveries: &mut Vec<Delivery>| {
        if fresh {
            stale_run[i] = 0;
        } else {
            deliveries[i].stale_steps += 1;
            stale_run[i] += 1;
            deliveries[i].longest_stale_run = deliveries[i].longest_stale_run.max(stale_run[i]);
        }
    };
    let mut states: Vec<Vec<f64>> = Vec::with_capacity(steps as usize);

    if lbm {
        let (lat, tau) = Lattice::of(instance, &|why| SplitError::mode_unsupported("realtime", why))?;
        let collide = |p: usize, pop: &[f64]| lat.collide(arithmetic[p], pop, arithmetic[p].omega(tau));
        let start: Vec<Populations> = (0..n).map(|u| lat.of_cell(base, u)).collect();
        let mut f: Vec<Populations> = (0..n).map(|v| lat.of_cell(initial, v).map(|x| arithmetic[part[v]].round(x))).collect();
        // the links between cells of different parts: population `i` comes to `v` from `w`
        let links: Vec<(usize, usize, usize)> = if balance.is_none() {
            Vec::new()
        } else {
            let from = |v: usize, i: usize| match grid.nb(v, lat.from(i)) {
                Nb::Unit(w) if part[w] != part[v] => Some((v, i, w)),
                _ => None,
            };
            (0..n).flat_map(|v| (1..lat.q).filter_map(move |i| from(v, i))).collect()
        };
        for step in first..first + steps {
            if let Some((o, b)) = &mut balance {
                // the mass: what is given back is at rest
                let back = b.exchange(o, step, &|p| crate::balance::watched((0..n).filter(|&v| part[v] == p).map(|v| f[v][..lat.q].iter().sum())))?;
                for (v, x) in f.iter_mut().enumerate() {
                    if let Some(c) = back[part[v]] {
                        let r = arithmetic[part[v]];
                        let more = lat.at_rest(Arithmetic::F64, c);
                        x.iter_mut().zip(more).take(lat.q).for_each(|(x, c)| *x = r.add(*x, r.round(c)));
                    }
                }
            }
            for (i, fl) in table.flows.iter().enumerate() {
                let payload: Vec<f64> = fl.units.iter().flat_map(|&u| f[u][..lat.q].iter().copied()).collect();
                send(i, step, payload, &mut channels, &mut deliveries)?;
            }
            // what every part has of the others' border cells: the latest arrived, else the initial ones
            let mut halo: Vec<BTreeMap<usize, Populations>> = vec![BTreeMap::new(); table.parts];
            for (i, fl) in table.flows.iter().enumerate() {
                channels[i].deliver(step);
                mark(i, channels[i].latest.as_ref().is_some_and(|(s, _)| *s == step), &mut deliveries);
                for (k, &u) in fl.units.iter().enumerate() {
                    let pop = match &channels[i].latest {
                        Some((_, payload)) => collide(fl.to, &payload[k * lat.q..(k + 1) * lat.q]),
                        None => collide(fl.to, &start[u]),
                    };
                    halo[fl.to].insert(u, pop);
                }
            }
            let own: Vec<Populations> = f.iter().enumerate().map(|(v, p)| collide(part[v], p)).collect();
            if let Some((_, b)) = &mut balance {
                for &(v, i, w) in &links {
                    b.flowed(part[v], part[w], halo[part[v]][&w][i], own[w][i]);
                }
            }
            let mut next = vec![[0.0f64; MOST]; n];
            for v in 0..n {
                next[v][0] = own[v][0];
                for i in 1..lat.q {
                    next[v][i] = match grid.nb(v, lat.from(i)) {
                        Nb::Itself => own[v][i],
                        Nb::None => own[v][lat.opp(i)],
                        Nb::Unit(w) if part[w] == part[v] => own[w][i],
                        Nb::Unit(w) => halo[part[v]][&w][i],
                    };
                }
            }
            f = next;
            states.push(lat.state(&f));
        }
    } else if kind == "heat" {
        let k = face_coefficients(kind, instance, &grid, n)?;
        let mut cur: Vec<f64> = initial.iter().zip(part).map(|(&x, &p)| arithmetic[p].round(x)).collect();
        // what every part has of the others' border units: the latest arrived, else the initial ones
        let mut known: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); table.parts];
        for fl in &table.flows {
            known[fl.to].extend(fl.units.iter().map(|&u| (u, base[u])));
        }
        let cuts: Vec<(usize, usize, usize)> = if balance.is_some() { cut_faces(&grid, part, &k, ndim) } else { Vec::new() };
        for step in first..first + steps {
            if let Some((o, b)) = &mut balance {
                give_back(b, o, step, part, arithmetic, &mut cur)?;
            }
            for (i, fl) in table.flows.iter().enumerate() {
                send(i, step, fl.units.iter().map(|&u| cur[u]).collect(), &mut channels, &mut deliveries)?;
                channels[i].deliver(step);
                mark(i, channels[i].latest.as_ref().is_some_and(|(s, _)| *s == step), &mut deliveries);
                if let Some((_, payload)) = &channels[i].latest {
                    known[fl.to].extend(fl.units.iter().copied().zip(payload.iter().copied()));
                }
            }
            if let Some((_, b)) = &mut balance {
                for &(lo, hi, a) in &cuts {
                    // the flow over the face as each side reckons it, with what it has of the other
                    let reckoned = |p: usize| {
                        let (r, of) = (arithmetic[p], |w: usize| if part[w] == p { Some(cur[w]) } else { known[p].get(&w).map(|&x| arithmetic[p].round(x)) });
                        Some(r.flux(r.round(k.up[lo][a]), of(lo)?, of(hi)?))
                    };
                    if let (Some(got), Some(gave)) = (reckoned(part[lo]), reckoned(part[hi])) {
                        b.flowed(part[lo], part[hi], got, gave);
                    }
                }
            }
            let mut next = vec![0.0f64; n];
            for v in 0..n {
                let (p, u) = (part[v], cur[v]);
                let r = arithmetic[p];
                let value = |w: usize| -> Result<f64, SplitError> {
                    if part[w] == p {
                        return Ok(cur[w]);
                    }
                    known[p].get(&w).map(|&x| r.round(x)).ok_or_else(|| SplitError::plan_invalid("REQ-EXC-2", format!("unit {v}"), format!("it reads unit {w} of another part, which the table does not deliver")))
                };
                let mut acc = 0.0f64;
                for a in 0..ndim {
                    let mut off = [0i32; 3];
                    off[a] = 1;
                    let (above, below) = (grid.nb(v, off), grid.nb(v, off.map(|x: i32| -x)));
                    let low = match below {
                        Nb::Unit(w) if k.closed(w, a) => 0.0,
                        Nb::Unit(w) => -r.flux(r.round(k.up[w][a]), value(w)?, u),
                        Nb::None if instance.boundary == Boundary::Fixed => -r.flux(r.round(k.own[v]), 0.0, u),
                        _ => 0.0,
                    };
                    let high = match above {
                        Nb::Unit(_) if k.closed(v, a) => 0.0,
                        Nb::Unit(w) => r.flux(r.round(k.up[v][a]), u, value(w)?),
                        Nb::None if instance.boundary == Boundary::Fixed => r.flux(r.round(k.own[v]), u, 0.0),
                        _ => 0.0,
                    };
                    acc = r.add(if a == 0 { low } else { r.add(acc, low) }, high);
                }
                next[v] = r.advance(u, None, acc);
            }
            cur = next;
            states.push(cur.clone());
        }
    } else {
        // (wave and vibration: two time levels)
        let k = face_coefficients(kind, instance, &grid, n)?;
        let fixed = instance.boundary == Boundary::Fixed;
        let neighbour = |v: usize, a: usize, sign: i32| {
            let mut off = [0i32; 3];
            off[a] = sign;
            grid.nb(v, off)
        };
        // the cut faces, grouped by the flow that carries their fluxes, in a fixed order
        let mut cuts: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new(); // (lo, hi, owner, value flow, flux flow, axis)
        for lo in 0..n {
            for a in 0..ndim {
                if let Nb::Unit(hi) = neighbour(lo, a, 1) {
                    if part[lo] != part[hi] && !k.closed(lo, a) {
                        let (owner, other) = (part[lo].min(part[hi]), part[lo].max(part[hi]));
                        // run_builtin's one step above has checked that both flows exist
                        let value_flow = flow_of(other, owner).expect("checked by the synchronous step");
                        let flux_flow = flow_of(owner, other).expect("checked by the synchronous step");
                        cuts.push((lo, hi, owner, value_flow, flux_flow, a));
                    }
                }
            }
        }
        // a unit's value in its own part's format
        let own = |x: &[f64]| -> Vec<f64> { x.iter().zip(part).map(|(&x, &p)| arithmetic[p].round(x)).collect() };
        let mut cur = own(initial);
        let mut prev = own(&state.previous);
        for step in first..first + steps {
            let ks = |r: Arithmetic, x: f64| if step == 0 { r.mul(0.5, r.round(x)) } else { r.round(x) };
            if let Some((o, b)) = &mut balance {
                give_back(b, o, step, part, arithmetic, &mut cur)?;
            }
            // 1. the higher-numbered parts send their border values
            for (i, fl) in table.flows.iter().enumerate() {
                if cuts.iter().any(|c| c.3 == i) {
                    send(i, step, fl.units.iter().map(|&u| cur[u]).collect(), &mut channels, &mut deliveries)?;
                }
            }
            // 2. the owners compute the fluxes from the latest values they have, and send them
            let mut owner_flux: BTreeMap<(usize, usize), f64> = BTreeMap::new();
            let mut outgoing: Vec<Vec<f64>> = vec![Vec::new(); table.flows.len()];
            let mut value_seen = vec![false; table.flows.len()];
            for &(lo, hi, owner, value_flow, flux_flow, axis) in &cuts {
                if !value_seen[value_flow] {
                    value_seen[value_flow] = true;
                    channels[value_flow].deliver(step);
                    mark(value_flow, channels[value_flow].latest.as_ref().is_some_and(|(s, _)| *s == step), &mut deliveries);
                }
                let theirs = if part[lo] == owner { hi } else { lo };
                let at = table.flows[value_flow].units.binary_search(&theirs).expect("checked by the synchronous step");
                let other_value = match &channels[value_flow].latest {
                    Some((_, payload)) => payload[at],
                    None => base[theirs],
                };
                let (u_lo, u_hi) = if part[lo] == owner { (cur[lo], other_value) } else { (other_value, cur[hi]) };
                let r = arithmetic[owner];
                let f = r.flux(ks(r, k.up[lo][axis]), r.round(u_lo), r.round(u_hi));
                owner_flux.insert((lo, hi), f);
                outgoing[flux_flow].push(f);
            }
            for (i, payload) in outgoing.into_iter().enumerate() {
                if !payload.is_empty() {
                    send(i, step, payload, &mut channels, &mut deliveries)?;
                }
            }
            // 3. the other parts take the latest fluxes they have (zero before any has arrived)
            let mut other_flux: BTreeMap<(usize, usize), f64> = BTreeMap::new();
            let mut flux_seen = vec![false; table.flows.len()];
            let mut position = vec![0usize; table.flows.len()];
            for &(lo, hi, _, _, flux_flow, _) in &cuts {
                if !flux_seen[flux_flow] {
                    flux_seen[flux_flow] = true;
                    channels[flux_flow].deliver(step);
                    mark(flux_flow, channels[flux_flow].latest.as_ref().is_some_and(|(s, _)| *s == step), &mut deliveries);
                }
                let at = position[flux_flow];
                position[flux_flow] += 1;
                other_flux.insert((lo, hi), channels[flux_flow].latest.as_ref().map_or(0.0, |(_, payload)| payload[at]));
            }
            if let Some((_, b)) = &mut balance {
                for &(lo, hi, owner, ..) in &cuts {
                    let (own, other) = (owner_flux[&(lo, hi)], arithmetic[part[lo].max(part[hi])].round(other_flux[&(lo, hi)]));
                    let (got, gave) = if part[lo] == owner { (own, other) } else { (other, own) };
                    b.flowed(part[lo], part[hi], got, gave);
                }
            }
            // 4. the update, as in the synchronous run
            let face = |lo: usize, hi: usize, a: usize, me: usize| -> f64 {
                let r = arithmetic[part[me]];
                if k.closed(lo, a) {
                    0.0
                } else if part[lo] == part[hi] {
                    r.flux(ks(r, k.up[lo][a]), cur[lo], cur[hi])
                } else if part[me] == part[lo].min(part[hi]) {
                    owner_flux[&(lo, hi)]
                } else {
                    r.round(other_flux[&(lo, hi)])
                }
            };
            let mut next = vec![0.0f64; n];
            for v in 0..n {
                let r = arithmetic[part[v]];
                let u = cur[v];
                let mut acc = 0.0f64;
                for a in 0..ndim {
                    let low = match neighbour(v, a, -1) {
                        Nb::Unit(w) if k.closed(w, a) => 0.0,
                        Nb::Unit(w) => -face(w, v, a, v),
                        Nb::None if fixed => -r.flux(ks(r, k.own[v]), 0.0, u),
                        _ => 0.0,
                    };
                    let high = match neighbour(v, a, 1) {
                        Nb::Unit(w) => face(v, w, a, v),
                        Nb::None if fixed => r.flux(ks(r, k.own[v]), u, 0.0),
                        _ => 0.0,
                    };
                    acc = r.add(if a == 0 { low } else { r.add(acc, low) }, high);
                }
                next[v] = r.advance(u, (step > 0).then(|| prev[v]), acc);
            }
            prev = cur;
            cur = next;
            states.push(cur.clone());
        }
    }
    let error: Vec<f64> = states.iter().zip(&reference).map(|(x, r)| relative_l2(x, r)).collect();
    let worst_error = error.iter().fold(0.0f64, |m, &e| if e > m || e.is_nan() { e } else { m });
    let final_error = error.last().copied().unwrap_or(0.0);
    let within = final_error <= options.tolerance;
    Ok((RealtimeRun { states, error, worst_error, final_error, tolerance: options.tolerance, within, deliveries }, channels))
}

/// The arrival step of a message with the values for step `s`, in steps: `s + floor(compute_steps + delay_steps)`.
///
/// The values a part needs at step `s` are those the sender computed in the step before. The sender starts that
/// step one period before step `s` starts, has the values after its computation time (`compute_steps`, the
/// device's computation time for a step divided by the period), and they travel for the path's delay
/// (`delay_steps`, the delay divided by the period). A message is used from the first step that starts after it
/// has arrived. So while computation time plus delay is below one period the message is in time (the step
/// itself, as in the synchronous mode); it is one step late from one period on, two from two.
pub fn arrival_time(delay_steps: crate::rational::Rational, compute_steps: crate::rational::Rational, s: u64) -> u64 {
    match compute_steps.checked_add(delay_steps) {
        Some(x) => s.saturating_add((x.num() / x.den()).min(u64::MAX as u128) as u64),
        // too large for exact fractions: never in this run
        None => u64::MAX,
    }
}

/// [`arrival_time`] with a computation time of zero, for where none is known: `s + floor(delay_steps)`. (Until
/// 2026-12-28 this function counted a value as sent when the next step starts, which made any delay above zero
/// one step late: `s + floor(delay_steps) + 1`. That is `arrival_time` with a computation time of one period.)
pub fn arrival_after(delay_steps: crate::rational::Rational, s: u64) -> u64 {
    arrival_time(delay_steps, crate::rational::Rational::ZERO, s)
}

/// Messages dropped on purpose, for tests: each send is lost with the probability `rate`, decided by a fixed
/// function of `seed`, the exchange, the step and the attempt, so a run can be repeated exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drops {
    /// Between 0 and 1.
    pub rate: crate::rational::Rational,
    pub seed: u64,
}

impl Drops {
    /// Whether the `attempt`-th send of the message of `step` over `exchange` is lost.
    pub fn lost(&self, exchange: usize, step: u64, attempt: u64) -> bool {
        // SplitMix64 over the four numbers
        let mut x = self.seed;
        for v in [exchange as u64, step, attempt] {
            x = x.wrapping_add(0x9e3779b97f4a7c15).wrapping_add(v.wrapping_mul(0xbf58476d1ce4e5b9));
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^= x >> 31;
        }
        // x / 2^64 < rate
        let (num, den) = (self.rate.num(), self.rate.den());
        if num >= den {
            return true;
        }
        match (x as u128).checked_mul(den) {
            Some(lhs) => lhs < num << 64,
            None => (x as f64) < self.rate.to_f64() * 18446744073709551616.0,
        }
    }
}

/// The observed strength of a network from what arrives over it: every 10 misses in a row halve it, not below 1/20;
/// 100 arrivals in a row put it back to the declared value. Misses never raise it: a network declared weaker than
/// 1/20 stays at its declared value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrengthObserver {
    pub declared: crate::rational::Rational,
    pub observed: crate::rational::Rational,
    miss_run: u64,
    hit_run: u64,
}

impl StrengthObserver {
    pub fn new(declared: crate::rational::Rational) -> StrengthObserver {
        StrengthObserver { declared, observed: declared, miss_run: 0, hit_run: 0 }
    }

    /// Records one message; returns the new observed strength when it changed.
    pub fn record(&mut self, arrived: bool) -> Option<crate::rational::Rational> {
        use crate::rational::Rational;
        let before = self.observed;
        if arrived {
            self.miss_run = 0;
            self.hit_run += 1;
            if self.hit_run >= 100 {
                self.observed = self.declared;
            }
        } else {
            self.hit_run = 0;
            self.miss_run += 1;
            if self.miss_run % 10 == 0 {
                let floor = Rational::new(1, 20).expect("a constant");
                let half = self.observed.checked_div(Rational::from_int(2)).unwrap_or(floor);
                self.observed = half.max(floor.min(self.observed));
            }
        }
        (self.observed != before).then_some(self.observed)
    }
}

/// The run statistics of one interface: what its two directions add up to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InterfaceStats {
    pub interface: usize,
    /// Sends repeated in synchronous mode.
    pub resent: u64,
    /// Messages that did not arrive in real-time mode.
    pub missed: u64,
}

/// `missed` per interface from a real-time run's deliveries.
pub fn missed_by_interface(deliveries: &[Delivery]) -> Vec<InterfaceStats> {
    let mut out: BTreeMap<usize, InterfaceStats> = BTreeMap::new();
    for d in deliveries {
        out.entry(d.interface).or_insert(InterfaceStats { interface: d.interface, resent: 0, missed: 0 }).missed += d.lost;
    }
    out.into_values().collect()
}

/// `resent` per interface from a synchronous run's resends.
pub fn resent_by_interface(resends: &[Resends]) -> Vec<InterfaceStats> {
    let mut out: BTreeMap<usize, InterfaceStats> = BTreeMap::new();
    for r in resends {
        out.entry(r.interface).or_insert(InterfaceStats { interface: r.interface, resent: 0, missed: 0 }).resent += r.resent;
    }
    out.into_values().collect()
}

/// What resending cost on one directed exchange.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resends {
    pub interface: usize,
    pub from: usize,
    pub to: usize,
    /// Messages delivered (one per exchange of the run).
    pub delivered: u64,
    /// Sends that did not arrive and were repeated.
    pub resent: u64,
    /// The most misses in a row.
    pub longest_miss_run: u64,
}

/// Runs the built-in solver `kind` in synchronous mode over exchanges that lose messages: `lost(exchange, step,
/// attempt)` says whether the `attempt`-th send (from 0) of the message of `step` over the flow `exchange` of the
/// table is lost. A lost message is sent again until it arrives; the result is [`run_builtin`]'s, bit for bit.
/// `max_attempts` bounds the sends of one message: when none of them arrives the run cannot go on in synchronous mode and
/// stops with `E_MODE_UNSUPPORTED`.
pub fn run_builtin_resending(
    kind: &str,
    instance: &ProblemInstance,
    initial: &[f64],
    table: &ExchangeTable,
    steps: u64,
    lost: &dyn Fn(usize, u64, u64) -> bool,
    max_attempts: u64,
) -> Result<(BuiltinRun, Vec<Resends>), SplitError> {
    let run = run_builtin(kind, instance, initial, Some(table), steps)?;
    let mut out = Vec::with_capacity(table.flows.len());
    for (i, (f, m)) in table.flows.iter().zip(&run.measured).enumerate() {
        let mut r = Resends { interface: f.interface, from: f.from, to: f.to, delivered: 0, resent: 0, longest_miss_run: 0 };
        let mut miss_run = 0u64;
        // the steps at which this flow exchanged (every step for the built-in runs, when it carries anything)
        for step in 0..m.exchanges {
            let mut attempt = 0u64;
            while lost(i, step, attempt) {
                attempt += 1;
                r.resent += 1;
                miss_run += 1;
                r.longest_miss_run = r.longest_miss_run.max(miss_run);
                if attempt >= max_attempts {
                    return Err(unsupported(&format!(
                        "the message of step {step} from part {} to part {} did not arrive in {max_attempts} sends; the synchronous mode (`exact`) cannot go on without it",
                        f.from, f.to
                    )));
                }
            }
            miss_run = 0;
            r.delivered += 1;
        }
        out.push(r);
    }
    Ok((run, out))
}

/// The result of [`run_model_realtime`].
#[derive(Clone, Debug, PartialEq)]
pub struct ModelRun {
    /// Every unit's value after the last step.
    pub values: Vec<f64>,
    /// The relative L2 difference from the single-device run after the last step, over all units, and the largest
    /// over the steps.
    pub final_error: f64,
    pub worst_error: f64,
    /// The final values are within the tolerance of the single-device run's.
    pub within: bool,
    /// One entry per flow of the table, in the table's order.
    pub deliveries: Vec<Delivery>,
}

/// Runs a solver given unit by unit ([`crate::exec::VertexModel`], for one a dense network) in the real-time mode,
/// split as `table` says: at every step each part computes its units from its own values and the latest values that
/// have arrived, before anything has arrived from the senders' values at the start (exchanged at set-up). The
/// single-device run it is compared with takes the same steps with nothing late.
///
/// When every message arrives in time this is [`crate::exec::run_table`], bit for bit.
///
/// `E_PLAN_INVALID` when a unit reads one of another part that no flow sends; `E_BAD_INPUT` for an arrival before
/// the send step.
pub fn run_model_realtime<M: crate::exec::VertexModel>(problem: &crate::Problem, table: &ExchangeTable, model: &M, steps: u64, options: &RealtimeOptions) -> Result<ModelRun, SplitError> {
    let n = problem.len();
    let start: Vec<M::State> = (0..n).map(|v| model.init(v)).collect();
    // what each part holds of the other parts' units
    let mut held: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); table.parts];
    for f in &table.flows {
        for &u in &f.units {
            held[f.to].insert(u, model.value(u, &start[u]));
        }
    }
    for (v, inputs) in problem.inputs.iter().enumerate() {
        if let Some(u) = inputs.iter().find(|&&u| table.part[u] != table.part[v] && !held[table.part[v]].contains_key(&u)) {
            return Err(SplitError::plan_invalid("REQ-EXC-2", "interfaces", format!("unit {v} of part {} reads unit {u} of part {}, which no exchange sends", table.part[v], table.part[*u])));
        }
    }
    let mut deliveries: Vec<Delivery> = table.flows.iter().map(|f| Delivery { interface: f.interface, from: f.from, to: f.to, values: 0, sent: 0, late: 0, lost: 0, stale_steps: 0, longest_stale_run: 0 }).collect();
    let mut channels: Vec<Channel> = table.flows.iter().map(|_| Channel { pending: Vec::new(), latest: None }).collect();
    let mut stale_run = vec![0u64; table.flows.len()];
    let (mut split, mut single) = (start.clone(), start);
    let (mut final_error, mut worst_error) = (0.0, 0.0);
    let values = |state: &[M::State]| -> Vec<f64> { state.iter().enumerate().map(|(v, s)| model.value(v, s)).collect() };
    for step in 0..steps {
        for (i, f) in table.flows.iter().enumerate() {
            let period = f.period_steps.max(1);
            if step % period == f.phase_steps {
                deliveries[i].sent += 1;
                let payload: Vec<f64> = f.units.iter().map(|&u| model.value(u, &split[u])).collect();
                deliveries[i].values = payload.len() as u64;
                match (options.arrival)(i, step) {
                    None => deliveries[i].lost += 1,
                    Some(at) if at < step => return Err(SplitError::bad_input("arrival", format!("a message sent for step {step} cannot arrive at step {at}"))),
                    Some(at) => {
                        deliveries[i].late += u64::from(at > step);
                        channels[i].pending.push((at, step, payload));
                    }
                }
            }
            channels[i].deliver(step);
            if let Some((_, payload)) = &channels[i].latest {
                for (&u, &x) in f.units.iter().zip(payload) {
                    held[f.to].insert(u, x);
                }
            }
            // the newest message that was due by now, against the newest that is there
            if step >= f.phase_steps {
                let due = step - (step - f.phase_steps) % period;
                if channels[i].latest.as_ref().is_some_and(|(sent, _)| *sent == due) {
                    stale_run[i] = 0;
                } else {
                    deliveries[i].stale_steps += 1;
                    stale_run[i] += 1;
                    deliveries[i].longest_stale_run = deliveries[i].longest_stale_run.max(stale_run[i]);
                }
            }
        }
        let advance = |state: &[M::State], read: &dyn Fn(usize, usize) -> f64| -> Vec<M::State> {
            (0..n)
                .map(|v| if (step + 1) % table.interval[v].max(1) == 0 { model.update(v, step, &state[v], &|u| read(v, u)) } else { state[v].clone() })
                .collect()
        };
        let next = advance(&split, &|v, u| if table.part[u] == table.part[v] { model.value(u, &split[u]) } else { held[table.part[v]].get(&u).copied().unwrap_or(f64::NAN) });
        single = advance(&single, &|_, u| model.value(u, &single[u]));
        split = next;
        final_error = relative_l2(&values(&split), &values(&single));
        if final_error > worst_error || final_error.is_nan() {
            worst_error = final_error;
        }
    }
    Ok(ModelRun { values: values(&split), final_error, worst_error, within: final_error <= options.tolerance, deliveries })
}

/// The realtime run of a plan whose graph was given directly, without the model it describes ([`run_graph_realtime`]).
#[cfg(feature = "std")]
#[derive(Clone, Debug, PartialEq)]
pub struct GraphRun {
    pub steps: u64,
    /// Every unit's output after the last step: how many times it was updated.
    pub values: Vec<f64>,
    /// What was sent over every exchange of the plan's table, in its order. The bytes are those of the values in
    /// each message as it was sent, not the plan's figures.
    pub measured: Vec<crate::exec::Measured>,
    /// What happened to the messages, in the same order.
    pub deliveries: Vec<Delivery>,
    /// With a global component: what every part exchanged with it, part by part. Empty otherwise.
    pub summaries: Vec<SummaryTraffic>,
}

/// What one part sent to the global component and got back from it ([`GraphRun::summaries`]).
#[cfg(feature = "std")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SummaryTraffic {
    pub part: usize,
    /// Bytes of one summary (each unit's value that a global unit reads, once) and of one correction (each global
    /// unit's value that a unit of the part reads, once).
    pub summary_bytes: u64,
    pub correction_bytes: u64,
    /// How many of each were sent.
    pub summaries: u64,
    pub corrections: u64,
    /// Of the two together: arrived at a later step than they were sent for, and lost.
    pub late: u64,
    pub lost: u64,
    /// The number of the newest answer the part holds at the end (see [`run_graph_realtime_with_global`]).
    pub newest_answer: u64,
}

/// Which way a message between a part and the global component goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SummaryWay {
    /// The part's summary to the global component.
    Up,
    /// The global component's correction to the part.
    Down,
}

/// The smallest number of steps after which every exchange of `table` has gone through whole periods. A run of a
/// multiple of it measures the plan's traffic per second exactly; another length counts part of a period as a
/// whole exchange. `None` when it does not fit 64 bits.
#[cfg(feature = "std")]
pub fn whole_period(table: &ExchangeTable) -> Option<u64> {
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    table.flows.iter().map(|f| f.period_steps.max(1)).try_fold(1u64, |l, p| (l / gcd(l, p)).checked_mul(p))
}

/// Runs a plan whose coupling graph was given directly for `steps` steps in the realtime mode. Such a graph has no
/// update rule, so every unit takes the provisional one (24.3 item 16 of the instructions, and
/// [`crate::heal_run::CountingStepper`]): at its own rate it puts out the number of its step. The messages are real:
/// at every step an exchange is due, the sending part sends its units' newest outputs; `arrival` says when they
/// arrive, as for [`run_builtin_realtime`]; each message's bytes and fate are counted. No unit's output depends on
/// what it receives, so there is no error to measure: this run shows the split, the times and the traffic.
///
/// [`crate::traffic::measured_traffic_at`] turns `measured` into the plan's classes; over a multiple of
/// [`whole_period`] steps the two agree when the plan counts its bytes right.
///
/// `E_MODE_UNSUPPORTED` for a plan with a global component ([`run_graph_realtime_with_global`] runs it) or for an
/// interface counted in flux form; `E_BAD_INPUT` for an arrival before the send step.
#[cfg(feature = "std")]
pub fn run_graph_realtime(plan: &crate::plan::PartitionPlan, demand: &crate::matching::Demand, steps: u64, arrival: &dyn Fn(usize, u64) -> Option<u64>) -> Result<GraphRun, SplitError> {
    run_graph(plan, demand, steps, arrival, None)
}

/// [`whole_period`] of a plan: its exchanges and those with its global component.
#[cfg(feature = "std")]
pub fn whole_period_of(plan: &crate::plan::PartitionPlan, table: &ExchangeTable) -> Option<u64> {
    let mut all = ExchangeTable { part: Vec::new(), parts: 0, flows: table.flows.clone(), interval: Vec::new() };
    if let Some(g) = &plan.global {
        all.flows.push(crate::exec::Flow { interface: 0, from: 0, to: 0, units: Vec::new(), period_steps: g.period_steps.max(1), phase_steps: 0 });
    }
    whole_period(&all)
}

/// [`run_graph_realtime`] for a plan whose global component is units of the graph (fields of the role `global`).
///
/// Every `global.period_steps` steps, as the plan says, every part sends its summary (the newest outputs of its
/// units that a global unit reads) and the global component sends every part its correction (the newest outputs of
/// the global units that a unit of the part reads). These messages are numbered by round, from 1.
/// `summary_arrival(part, way, send step)` says when one arrives, as `arrival` does for the interfaces' messages; a
/// part on the global component's own device can be given an arrival at the send step.
///
/// The provisional update of the parts' units is unchanged. A global unit puts out, at its own rate, **the number
/// of the newest round of which it has every part's summary**: the smallest over the parts of the round of the
/// newest summary that arrived, 0 before all have sent one. It is the smallest rule that depends on every summary:
/// one part whose summaries are late or lost holds it back, and with nothing late it is the number of rounds.
///
/// Errors: as [`run_graph_realtime`]; `E_MODE_UNSUPPORTED` when the global component is not units of the graph (a
/// coarse correction of a solver has no units to put out numbers).
#[cfg(feature = "std")]
pub fn run_graph_realtime_with_global(
    plan: &crate::plan::PartitionPlan,
    demand: &crate::matching::Demand,
    steps: u64,
    arrival: &dyn Fn(usize, u64) -> Option<u64>,
    summary_arrival: &dyn Fn(usize, SummaryWay, u64) -> Option<u64>,
) -> Result<GraphRun, SplitError> {
    run_graph(plan, demand, steps, arrival, Some(summary_arrival))
}

/// The exchange with the global component during a run.
#[cfg(feature = "std")]
struct GlobalExchange {
    period: u64,
    is_global: Vec<bool>,
    traffic: Vec<SummaryTraffic>,
    /// Per part: the summaries on their way or arrived (the payload is not kept: only the round counts), and the
    /// corrections with the global output they carry.
    up: Vec<Channel>,
    down: Vec<Channel>,
}

#[cfg(feature = "std")]
impl GlobalExchange {
    fn new(plan: &crate::plan::PartitionPlan, demand: &crate::matching::Demand, table: &ExchangeTable) -> Result<Option<GlobalExchange>, SplitError> {
        let Some(g) = &plan.global else { return Ok(None) };
        let empty = || plan.parts.iter().map(|_| Channel { pending: Vec::new(), latest: None }).collect::<Vec<_>>();
        if g.kind == crate::plan::REDUCTION {
            // no unit of the graph: the plan has the numbers
            let (summary_bytes, correction_bytes) = (g.bytes_per_number() * g.summary_per_part, g.bytes_per_number() * g.correction_per_part);
            let traffic = (0..plan.parts.len()).map(|part| SummaryTraffic { part, summary_bytes, correction_bytes, summaries: 0, corrections: 0, late: 0, lost: 0, newest_answer: 0 }).collect();
            return Ok(Some(GlobalExchange { period: g.period_steps.max(1), is_global: vec![false; demand.units.len()], traffic, up: empty(), down: empty() }));
        }
        if g.units.is_empty() {
            return Err(SplitError::mode_unsupported("realtime", "a coupling graph given directly runs with a provisional update, which has no solver's coarse correction for the plan's global component"));
        }
        let mut is_global = vec![false; demand.units.len()];
        for u in g.units.iter().flat_map(|&(a, b)| a..=b) {
            *is_global.get_mut(u as usize).ok_or_else(|| SplitError::plan_invalid("REQ-PLAN-1", "global.units", format!("the graph has no unit {u}")))? = true;
        }
        // a value goes once per part and way, with the largest bytes of its couplings
        let mut up: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        let mut down: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for e in &demand.edges {
            let key = match (is_global[e.src], is_global[e.dst]) {
                (false, true) => up.entry((table.part[e.src], e.src)),
                (true, false) => down.entry((table.part[e.dst], e.src)),
                _ => continue,
            };
            let bytes = key.or_insert(0);
            *bytes = (*bytes).max(e.bytes);
        }
        let sum = |m: &BTreeMap<(usize, usize), u64>, p: usize| m.range((p, 0)..(p + 1, 0)).map(|(_, b)| b).sum::<u64>();
        let traffic = (0..plan.parts.len())
            .map(|part| SummaryTraffic { part, summary_bytes: sum(&up, part), correction_bytes: sum(&down, part), summaries: 0, corrections: 0, late: 0, lost: 0, newest_answer: 0 })
            .collect();
        Ok(Some(GlobalExchange { period: g.period_steps.max(1), is_global, traffic, up: empty(), down: empty() }))
    }

    /// The messages due at `step` leave, and those that have arrived by now are delivered. `output`: the global
    /// units' newest output.
    fn exchange(&mut self, step: u64, output: f64, summary_arrival: &dyn Fn(usize, SummaryWay, u64) -> Option<u64>) -> Result<(), SplitError> {
        for (p, t) in self.traffic.iter_mut().enumerate() {
            if step % self.period == 0 {
                for way in [SummaryWay::Up, SummaryWay::Down] {
                    let (channel, payload) = match way {
                        SummaryWay::Up => {
                            t.summaries += 1;
                            (&mut self.up[p], Vec::new())
                        }
                        SummaryWay::Down => {
                            t.corrections += 1;
                            (&mut self.down[p], vec![output])
                        }
                    };
                    match summary_arrival(p, way, step) {
                        None => t.lost += 1,
                        Some(at) if at < step => return Err(SplitError::bad_input("arrival", format!("a message sent for step {step} cannot arrive at step {at}"))),
                        Some(at) => {
                            t.late += u64::from(at > step);
                            channel.pending.push((at, step, payload));
                        }
                    }
                }
            }
            self.up[p].deliver(step);
            self.down[p].deliver(step);
            if let Some((_, answer)) = &self.down[p].latest {
                t.newest_answer = answer[0] as u64;
            }
        }
        Ok(())
    }

    /// The newest round of which every part's summary is there.
    fn complete_round(&self) -> f64 {
        self.up.iter().map(|c| c.latest.as_ref().map_or(0, |(sent, _)| sent / self.period + 1)).min().unwrap_or(0) as f64
    }
}

#[cfg(feature = "std")]
fn run_graph(
    plan: &crate::plan::PartitionPlan,
    demand: &crate::matching::Demand,
    steps: u64,
    arrival: &dyn Fn(usize, u64) -> Option<u64>,
    summary_arrival: Option<&dyn Fn(usize, SummaryWay, u64) -> Option<u64>>,
) -> Result<GraphRun, SplitError> {
    let no = |why: &str| SplitError::mode_unsupported("realtime", format!("a coupling graph given directly runs with a provisional update, which has no {why}"));
    if plan.global.is_some() && summary_arrival.is_none() {
        return Err(no("summaries for the plan's global component unless their arrival is given (run_graph_realtime_with_global)"));
    }
    if plan.interfaces.iter().any(|i| i.exchange.form == crate::plan::Form::Flux) {
        return Err(no("fluxes, and the plan counts an interface in flux form"));
    }
    let table = plan.exchange_table(demand)?;
    let interval = demand.intervals()?;
    // the bytes of one value of unit `u` on its way to part `to`
    // (a summary to a unit of the global component is another message: the plan's interfaces do not count it)
    let global_units = plan.global.as_ref().map_or(&[][..], |g| &g.units);
    let mut largest = vec![0u64; demand.units.len()];
    for e in demand.edges.iter().filter(|e| !global_units.iter().any(|&(a, b)| (a..=b).contains(&(e.dst as u64)))) {
        largest[e.src] = largest[e.src].max(e.bytes);
    }
    let value_bytes = |u: usize, to: usize| demand.listed_bytes(u, to, &|w| table.part[w]).unwrap_or(largest[u]);
    let mut measured: Vec<crate::exec::Measured> = table
        .flows
        .iter()
        .map(|f| crate::exec::Measured {
            interface: f.interface,
            from: f.from,
            to: f.to,
            bytes_per_exchange: f.units.iter().map(|&u| value_bytes(u, f.to)).sum(),
            values_per_exchange: f.units.len() as u64,
            exchanges: 0,
            period_steps: f.period_steps,
            bytes: 0,
        })
        .collect();
    let mut deliveries: Vec<Delivery> = table
        .flows
        .iter()
        .map(|f| Delivery { interface: f.interface, from: f.from, to: f.to, values: 0, sent: 0, late: 0, lost: 0, stale_steps: 0, longest_stale_run: 0 })
        .collect();
    let mut channels: Vec<Channel> = table.flows.iter().map(|_| Channel { pending: Vec::new(), latest: None }).collect();
    let mut stale_run = vec![0u64; table.flows.len()];
    let mut values = vec![0.0f64; demand.units.len()];
    let mut global = GlobalExchange::new(plan, demand, &table)?;
    let is_global: Vec<bool> = global.as_ref().map_or(vec![false; values.len()], |g| g.is_global.clone());
    // the global units' newest output: that of the one updated last (they all follow the same rule)
    let mut output = 0.0f64;
    for step in 0..steps {
        if let (Some(g), Some(when)) = (global.as_mut(), summary_arrival) {
            g.exchange(step, output, when)?;
        }
        for (i, f) in table.flows.iter().enumerate() {
            let period = f.period_steps.max(1);
            if step % period == f.phase_steps {
                deliveries[i].sent += 1;
                let payload: Vec<f64> = f.units.iter().map(|&u| values[u]).collect();
                deliveries[i].values = payload.len() as u64;
                measured[i].exchanges += 1;
                measured[i].bytes += measured[i].bytes_per_exchange;
                match arrival(i, step) {
                    None => deliveries[i].lost += 1,
                    Some(at) if at < step => return Err(SplitError::bad_input("arrival", format!("a message sent for step {step} cannot arrive at step {at}"))),
                    Some(at) => {
                        deliveries[i].late += u64::from(at > step);
                        channels[i].pending.push((at, step, payload));
                    }
                }
            }
            channels[i].deliver(step);
            // the newest message that was due by now, against the newest that is there
            if step >= f.phase_steps {
                let due = step - (step - f.phase_steps) % period;
                if channels[i].latest.as_ref().is_some_and(|(sent, _)| *sent == due) {
                    stale_run[i] = 0;
                } else {
                    deliveries[i].stale_steps += 1;
                    stale_run[i] += 1;
                    deliveries[i].longest_stale_run = deliveries[i].longest_stale_run.max(stale_run[i]);
                }
            }
        }
        let round = global.as_ref().map_or(0.0, GlobalExchange::complete_round);
        if global_units.is_empty() {
            output = round;
        }
        for (u, (x, &i)) in values.iter_mut().zip(&interval).enumerate() {
            if (step + 1) % i.max(1) == 0 {
                if is_global[u] {
                    *x = round;
                    output = round;
                } else {
                    *x += 1.0;
                }
            }
        }
    }
    Ok(GraphRun { steps, values, measured, deliveries, summaries: global.map_or(Vec::new(), |g| g.traffic) })
}
