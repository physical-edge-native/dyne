//! Running a plan while devices are lost, return, move, join and leave (issue #561).
//!
//! [`HealRun`] is the runtime of self-healing in one process: every device of the plan is simulated, time comes
//! from a replaceable [`Clock`], and the computation itself is a [`Stepper`] (a built-in solver, or the stand-in
//! update of a graph given without its model). A test, or a caller that tries out a device map, takes devices
//! away ([`HealRun::lose`]), brings them back ([`HealRun::bring_back`]), changes `device.yaml` (through the
//! [`ResourceKeeper`]) and reads what happened from [`RunStats`].
//!
//! # What happens when
//!
//! Every call of [`HealRun::step`] first lets every simulated device that is up send its heartbeat (if a
//! heartbeat interval has passed), then lets the keeper look at the time and at `device.yaml`, then handles each
//! change of `resource.yaml`, and then computes one step if it can (a round in which the plan was replaced
//! computes nothing: [`Progress::Switched`]).
//!
//! **A device of the running plan is lost.** In the synchronous mode (`exact`) the others cannot finish the step that needs its
//! values: `step` returns [`Progress::Waiting`] until the silence is noticed. Then, by the way of restoring state
//! ([`Recovery`]):
//!
//! - `rollback`: every device goes back to the last step `c` for which all states were saved (every
//!   `checkpoint_interval` steps; a save counts when the devices that keep it have confirmed it), switches to
//!   the fallback plan at step `c`, and runs again from there. External inputs of the steps run again come from
//!   the record, not from the source. In the synchronous mode the result equals the run without the loss bit for bit.
//! - `reconstruct`: nothing goes back. At the switch step the lost part's values are made up: the values its
//!   neighbours last received from it are kept, the others are the solution of Laplace's equation between them
//!   (on a chain: the straight line; towards an insulated end: the nearest known value; next to a fixed boundary
//!   value: that value), and then all of the part's values are shifted so that their sum is the last sum the part
//!   reported (every `summary_interval` steps). Reported in [`RunStats::reconstructed`]; approximate.
//! - `none`: the run starts again from the initial state under the fallback plan.
//!
//! The switch step is one number for all devices: the saved step (`rollback`), the step nobody has finished yet
//! (`reconstruct`, synchronous mode), or, in the realtime mode, the step at which the loss was noticed plus the margin
//! (3 by default); until then the others go on with the last values they received from the lost part.
//!
//! **Messages in the realtime mode** (built-in solvers): a message arrives after the latency of its way, as in the
//! plain realtime run; a lost one ([`Drops`]) and those of a device that is down never do. A part always uses the
//! last value that has arrived. After a change of plan every device knows the states that were handed over.
//!
//! After the switch to the fallback plan, the plan is made again for the devices as they are now; it has the same
//! parts and interfaces as the fallback plan, so nothing is switched and the [`Switch`] says `changed: false`.
//!
//! **Any other change** (a device returns, moves, joins, leaves; a network's strength changes; `device.yaml`
//! changes; the flow turns): the plan is made again by the ordinary split for the observed resource, with new
//! fallback plans. If its parts and interfaces differ from the running plan's, every unit's state goes from its
//! old device to its new one before the switch step is computed, and that step and the later ones run under the
//! new plan. A device that was taken out of `device.yaml` but is up hands its state over like any other.
//!
//! **The global component's device is lost**: from the moment it is noticed until the switch, the run reports
//! `W_DEGRADED` ([`RunStats::degraded`], reason `no_global`). If no fallback plan exists (the device carried
//! nothing else, or no other device can carry the global component) the degraded stretch stays open. With a copy
//! of the component ([`HealSettings::global_replica`]) nothing is missing: the copy's correction is used from the
//! next step on, unless the lost device held a part as well, whose summary is then missing until the switch.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::boxed::Box;
use std::collections::BTreeMap;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::builtin_run::Arithmetic;
use crate::clock::Clock;
use crate::device_map::DeviceMapInput;
use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::heal::{Cause, Degraded, Exchanged, HealSettings, LateSteps, Prepared, Reconstructed, Recovery, Report, Rewrite, Rollback, RunStats, Switch, SwitchTo, prepare_with};
use crate::keeper::{Heartbeat, ResourceKeeper};
use crate::plan::{PartitionPlan, Partitioned};
use crate::record::{Record, StepRecord};

/// The computation a [`HealRun`] drives: one step of every unit, split as a table says.
pub trait Stepper {
    /// The number of units.
    fn units(&self) -> usize;
    /// Values per unit in a state (1 unless a unit holds several numbers).
    fn width(&self) -> usize {
        1
    }
    /// The state before step 0: `units() * width()` values, unit by unit.
    fn initial(&self) -> Vec<f64>;
    /// `Err` if `plan` cannot be run by this computation (for example, counted in another exchange form).
    fn accepts(&self, _plan: &PartitionPlan) -> Result<(), SplitError> {
        Ok(())
    }
    /// The state after step `step` (from 0) from the state before it, computed split as `table` says. In the
    /// synchronous mode the result must not depend on the table.
    fn step(&self, step: u64, state: &[f64], table: &ExchangeTable) -> Result<Vec<f64>, SplitError>;
    /// `value` in the format the devices compute in. Everything that enters the state from outside a step goes
    /// through it: external inputs, values made up after a loss, injected faults.
    fn round(&self, value: f64) -> f64 {
        value
    }
    /// The bits of a value in that format.
    fn bits(&self) -> u32 {
        64
    }
    /// `value` with one of its [`Stepper::bits`] turned over (0: the lowest).
    fn flip(&self, value: f64, bit: u32) -> f64 {
        f64::from_bits(value.to_bits() ^ (1u64 << (bit % 64)))
    }
    /// `value` with `amount` added, as a device adds it.
    fn plus(&self, value: f64, amount: f64) -> f64 {
        self.round(value + self.round(amount))
    }
    /// The values held fixed just outside the domain next to `unit` (one per such boundary face); empty for a
    /// unit inside, or at an insulated edge. Used when lost values are made up.
    fn fixed_boundary(&self, _unit: usize) -> Vec<f64> {
        Vec::new()
    }
    /// [`Stepper::step`] with the running plan at hand, for a computation whose exchange can change without a
    /// new plan (a flow that reverses: the plan holds the exchange to switch to). Also says whether the step
    /// used that other exchange.
    fn step_plan(&self, step: u64, state: &[f64], table: &ExchangeTable, _plan: &PartitionPlan, _demand: &crate::matching::Demand) -> Result<(Vec<f64>, bool), SplitError> {
        Ok((self.step(step, state, table)?, false))
    }
    /// Synchronous mode over networks that lose messages: [`Stepper::step_plan`] by devices that each have only their own values and what they receive,
    /// with `deliver` saying of every message whether it arrives. `None`: the computation has no such run, and the losses are only counted.
    fn step_delivering(&self, _step: u64, _plan: &PartitionPlan, _demand: &crate::matching::Demand, _table: &ExchangeTable, _deliver: crate::oprun::Deliver<'_>) -> Option<Result<Vec<f64>, SplitError>> {
        None
    }
    /// Whether [`Stepper::step_delivering`] has a run.
    fn delivers(&self) -> bool {
        false
    }
    /// Whether the computation goes on while a device is missing, in the synchronous mode too: an iteration, which
    /// reaches the same solution from any values. The missing units keep their last values, and the plan given to
    /// [`Stepper::step_plan`] then has no global component (a sum of all parts cannot be formed). `false`: the
    /// run waits until every device is there or the plan was switched.
    fn goes_on_without_all(&self) -> bool {
        false
    }
    /// Whether a step needs nothing of the steps before it (one inference each): after a loss nothing is gone back
    /// to, and the step that was not finished is computed under the new plan.
    fn stateless(&self) -> bool {
        false
    }
    /// A device is gone, and with it its share of the state before step `_step`. For a computation that keeps its state itself: it is not used
    /// again, unless it is the save of step `_saved`, which other devices hold.
    fn lost(&self, _step: u64, _saved: u64) {}
    /// Whether step `_step` exchanges the other way than `_table` says, because a flow turned round: the plan then has the exchange to use.
    fn other_way(&self, _step: u64, _state: &[f64], _table: &ExchangeTable) -> bool {
        false
    }
    /// What the parts send each other in a step from `_state` that the values of the units do not say, for the record.
    fn sent_fluxes(&self, _state: &[f64], _table: &ExchangeTable) -> Result<Vec<crate::multirate_run::SentFlux>, SplitError> {
        Ok(Vec::new())
    }
    /// A step of one part again, from its own values and those it received (`_view`, the rest not a number) and the fluxes it received. `None`: the values
    /// are all there is ([`Stepper::step`]).
    fn step_received(&self, _view: &[f64], _table: &dyn Fn() -> ExchangeTable, _received: &[crate::multirate_run::SentFlux]) -> Option<Result<Vec<f64>, SplitError>> {
        None
    }
    /// Whether no step can be computed without the plan's global component: the run then waits for its device, or for a plan with it on another one.
    /// `false`: the others go on without it, with reduced accuracy.
    fn needs_global(&self) -> bool {
        false
    }
    /// Whether the plan's global component takes part in step `_step`.
    fn corrects(&self, _step: u64) -> bool {
        true
    }
    /// The time one step stands for, in seconds: a message's latency divided by it is its delay in steps. `None`:
    /// not known, and messages are never late.
    fn step_seconds(&self) -> Option<crate::rational::Rational> {
        None
    }
    /// Takes the inputs of the step that comes, which are then not added to the state (`false`: they are). For a
    /// computation that is given all its inputs in every step.
    fn take_inputs(&self, _inputs: &[(usize, f64)]) -> bool {
        false
    }
    /// One step of the realtime mode by a computation that sends other things than its units' values and keeps account of its messages itself.
    /// `None`: it does not. What it used is recorded in place of the arrivals ([`Stepper::replay_own`]).
    fn step_own(&self, _step: u64, _state: &[f64], _around: &Around<'_>) -> Option<Result<Own, SplitError>> {
        None
    }
    /// The state after a recorded step of [`Stepper::step_own`], from the state before it; `None`: no such computation.
    fn replay_own(&self, _step: &StepRecord, _state: &[f64]) -> Option<Result<Vec<f64>, SplitError>> {
        None
    }
    /// Whether the realtime mode sends fluxes that one side works out for both. Where that side is lost for good, the other has to do it.
    fn sends_fluxes(&self) -> bool {
        false
    }
    /// Whether the plan's global component took part in step `step`, asked after it.
    fn corrected(&self, step: u64) -> bool {
        self.corrects(step)
    }
    /// [`Stepper::step_realtime`] with the running plan at hand, for a computation with a global component: `summary` gives
    /// the step at which what a part and that component send each other arrives, by part, way and the step it is sent at.
    #[allow(clippy::too_many_arguments)]
    fn step_realtime_plan(
        &self,
        step: u64,
        state: &[f64],
        flight: Option<Flight>,
        table: &ExchangeTable,
        arrivals: &[Option<u64>],
        _plan: &PartitionPlan,
        _demand: &crate::matching::Demand,
        _summary: &SummaryArrival<'_>,
    ) -> Option<Result<(Vec<f64>, Flight), SplitError>> {
        self.step_realtime(step, state, flight, table, arrivals)
    }
    /// One step of the realtime mode: every part uses the last value that has arrived. `flight` holds the
    /// messages of the earlier steps under the same table (`None`: every part knows `state`); `arrivals[i]` is
    /// the step at which the message sent now over the table's flow `i` arrives, `None` if it never does.
    /// Returns the state after the step and the messages then. `None`: this computation has no realtime form,
    /// and [`Stepper::step_plan`] is used (every message in time).
    fn step_realtime(&self, _step: u64, _state: &[f64], _flight: Option<Flight>, _table: &ExchangeTable, _arrivals: &[Option<u64>]) -> Option<Result<(Vec<f64>, Flight), SplitError>> {
        None
    }
}

/// The delay of a way and the computation time of the sender, in steps.
pub type Way = (crate::rational::Rational, crate::rational::Rational);

fn arrives((delay, compute): Way, sent: u64) -> u64 {
    crate::realtime_run::arrival_time(delay, compute, sent)
}

/// What a computation that has messages of its own ([`Stepper::step_own`]) is told of a step's surroundings.
pub struct Around<'a> {
    pub plan: &'a PartitionPlan,
    pub table: &'a ExchangeTable,
    /// Per part of the plan: it is not computed; and: what it sends goes out.
    pub stands: &'a [bool],
    pub sends: &'a [bool],
    /// Per flow of the table, and per part to the global component and back.
    pub ways: &'a [Way],
    pub global_ways: &'a [[Way; 2]],
    /// The global component's device is there.
    pub global_there: bool,
}

/// So many times a message is sent in the synchronous mode before the run gives up.
const MOST_SENDS: u64 = 1000;

/// Whether what is drawn for `z` happens, with probability `rate` (splitmix64).
fn chance(mut z: u64, rate: f64) -> bool {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    rate > 0.0 && ((z >> 11) as f64 / (1u64 << 53) as f64) < rate
}

/// The result of [`Stepper::step_own`].
pub struct Own {
    pub after: Vec<f64>,
    /// Per value that was used, in an order of the computation's own, the step it was sent at; `None`: there was none.
    pub used: Vec<Option<u64>>,
    /// Per part of the plan: it used a value of an earlier step, or none where there should be one.
    pub older: Vec<bool>,
    /// The global component answered.
    pub corrected: bool,
    /// The devices that sent messages to others in this step, and whether one of them arrived or is under way.
    pub heard: BTreeMap<String, bool>,
}

/// When a message between a part and the global component arrives: by the part, the way and the step it is sent at.
pub type SummaryArrival<'a> = dyn Fn(usize, crate::realtime_run::SummaryWay, u64) -> Option<u64> + 'a;

/// What every exchange last delivered and what is still on its way, between two steps of the realtime mode.
pub type Flight = crate::realtime_run::RealtimeState;

/// The messages are the earlier steps'; the state is the caller's (an input can have changed it).
fn with_state(flight: Option<Flight>, now: crate::builtin_run::BuiltinState) -> Flight {
    match flight {
        Some(mut f) => {
            f.state = now;
            f
        }
        None => Flight::new(now),
    }
}

fn bits_of(arithmetic: Arithmetic) -> u32 {
    match arithmetic {
        Arithmetic::F64 => 64,
        Arithmetic::F32 => 32,
    }
}

/// `value`, a number of the format, with one of its bits turned over.
fn flipped(arithmetic: Arithmetic, value: f64, bit: u32) -> f64 {
    match arithmetic {
        Arithmetic::F64 => f64::from_bits(value.to_bits() ^ (1u64 << (bit % 64))),
        Arithmetic::F32 => f64::from(f32::from_bits((value as f32).to_bits() ^ (1u32 << (bit % 32)))),
    }
}

/// `E_MODE_UNSUPPORTED` unless every part of the plan computes in the format of the run.
fn in_the_format(plan: &PartitionPlan, what: &str, arithmetic: Arithmetic) -> Result<(), SplitError> {
    crate::formats::check(plan, what, arithmetic.name(), &|n| n.name() == arithmetic.name())
}

/// Whether the problem's built-in solver has a run that goes on from a saved step.
pub(crate) fn builtin_goes_on(file: &crate::problem_file::ProblemFile) -> Result<(), SplitError> {
    if !["heat", "wave", "vibration", "lbm"].contains(&file.kind.as_str()) {
        return Err(SplitError::mode_unsupported("self-healing run", std::format!("the solver \"{}\" has no run that goes on from a saved step; heat, wave, vibration and lbm have", file.kind)));
    }
    Ok(())
}

/// A problem solved by iteration (`poisson`) as a [`Stepper`]: a step is one round, the correction of the global
/// component that ends the iteration before and one sweep ([`crate::global::Iteration`]). The first round has no
/// sweep before it and so no correction, as in [`crate::global::solve_plan`]. It goes on while a device is missing.
pub struct IterationStepper {
    pub iteration: crate::global::Iteration,
    /// The grid's dimensions with more than one point, for the values fixed outside the grid.
    pub axes: usize,
    /// The global component's actor is gone: no corrections, though its device is up.
    pub actor_stopped: std::rc::Rc<std::cell::Cell<bool>>,
    /// Realtime mode: the time of one round, in seconds.
    pub round_s: Option<crate::rational::Rational>,
    /// Realtime mode: the messages, and whether the last round ended with the global component finding a residual within the tolerance.
    pub late: std::rc::Rc<LateSolve>,
}

/// The realtime side of an [`IterationStepper`].
#[derive(Default)]
pub struct LateSolve {
    run: std::cell::RefCell<Option<crate::global_realtime::RealtimeIteration>>,
    found: std::cell::Cell<bool>,
    corrected: std::cell::Cell<bool>,
}

impl LateSolve {
    /// Whether the last round found a residual within the tolerance: no sweep followed, and the solve is done.
    pub fn found(&self) -> bool {
        self.found.get()
    }
}

impl Stepper for IterationStepper {
    fn units(&self) -> usize {
        self.iteration.units()
    }
    fn initial(&self) -> Vec<f64> {
        vec![0.0; self.iteration.units()]
    }
    fn accepts(&self, plan: &PartitionPlan) -> Result<(), SplitError> {
        in_the_format(plan, "the self-healing solve of \"poisson\"", self.iteration.arithmetic())
    }
    fn round(&self, value: f64) -> f64 {
        self.iteration.arithmetic().round(value)
    }
    fn bits(&self) -> u32 {
        bits_of(self.iteration.arithmetic())
    }
    fn flip(&self, value: f64, bit: u32) -> f64 {
        flipped(self.iteration.arithmetic(), value, bit)
    }
    fn step(&self, _step: u64, state: &[f64], table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        self.iteration.round(state, table, false)
    }
    fn step_plan(&self, step: u64, state: &[f64], table: &ExchangeTable, plan: &PartitionPlan, _demand: &crate::matching::Demand) -> Result<(Vec<f64>, bool), SplitError> {
        Ok((self.iteration.round(state, table, plan.global.is_some() && self.corrects(step))?, false))
    }
    fn fixed_boundary(&self, unit: usize) -> Vec<f64> {
        vec![0.0; (2 * self.axes).saturating_sub(self.iteration.inputs(unit))]
    }
    fn goes_on_without_all(&self) -> bool {
        true
    }
    fn corrects(&self, step: u64) -> bool {
        step > 0 && !self.actor_stopped.get()
    }
    fn corrected(&self, step: u64) -> bool {
        if self.late.run.borrow().is_some() { self.late.corrected.get() } else { self.corrects(step) }
    }
    fn step_seconds(&self) -> Option<crate::rational::Rational> {
        self.round_s
    }
    fn step_realtime_plan(
        &self,
        step: u64,
        state: &[f64],
        flight: Option<Flight>,
        _table: &ExchangeTable,
        arrivals: &[Option<u64>],
        plan: &PartitionPlan,
        demand: &crate::matching::Demand,
        summary: &SummaryArrival<'_>,
    ) -> Option<Result<(Vec<f64>, Flight), SplitError>> {
        let mut late = self.late.run.borrow_mut();
        // (no flight: another plan, or a return to a save; every part knows `state`)
        if flight.is_none() || late.is_none() {
            match crate::global_realtime::RealtimeIteration::new(self.iteration.clone(), demand, plan, state, step) {
                Ok(run) => *late = Some(run),
                Err(e) => return Some(Err(e)),
            }
        }
        let run = late.as_mut().expect("just made");
        let (mut own, before) = (state.to_vec(), run.corrected);
        let sums = |part: usize, way: crate::realtime_run::SummaryWay, s: u64| if self.actor_stopped.get() { None } else { summary(part, way, s) };
        let found = run.round(&mut own, &|flow, _| arrivals.get(flow).copied().flatten(), &sums);
        self.late.corrected.set(run.corrected > before);
        Some(found.map(|found| {
            self.late.found.set(found);
            let now = with_state(flight, crate::builtin_run::BuiltinState { step, values: own.clone(), previous: Vec::new() });
            (own, now)
        }))
    }
}

/// The transport of a quantity by a flow (`advection_upwind`) as a [`Stepper`]. The velocity follows the
/// problem's schedule. A step whose flow runs against the direction the plan was made for needs values the
/// plan's one-way exchange does not deliver; it is then computed with the exchange the plan prepared for that
/// case (both ways), and the run counts a switch of direction. That is not a new split: the split is made again
/// only when the mean direction stays turned ([`crate::flow_turn`]).
pub struct AdvectionStepper {
    pub instance: crate::template::ProblemInstance,
    pub schedule: crate::flow_run::FlowSchedule,
    pub initial: Vec<f64>,
    /// The floating-point format every device computes in; a plan with another one is not accepted.
    pub arithmetic: Arithmetic,
    /// The step of the realtime mode, or why this problem has none (a flow that changes).
    late: Result<crate::solvers::GridSolver, SplitError>,
}

impl AdvectionStepper {
    /// From a problem file, with its initial values (the file's, which must have been loaded, or the pattern's).
    pub fn from_problem(file: &crate::problem_file::ProblemFile) -> Result<AdvectionStepper, SplitError> {
        if file.voxel.is_some() {
            return Err(SplitError::mode_unsupported("self-healing run", "the transport by a flow has no run around the solid cells of a voxel file"));
        }
        let initial = file.initial_state().map_err(SplitError::from)?;
        Ok(AdvectionStepper { instance: file.instance.clone(), schedule: file.velocity_schedule.clone(), initial, arithmetic: Arithmetic::F64, late: crate::realtime_run::transport_solver(file) })
    }

    /// The same with devices that compute in `arithmetic`.
    pub fn in_arithmetic(self, arithmetic: Arithmetic) -> AdvectionStepper {
        AdvectionStepper { arithmetic, ..self }
    }

    /// The velocity at `step`.
    pub fn velocity(&self, step: u64) -> crate::flow_run::Velocity {
        self.schedule.at(step, crate::flow_run::Velocity::of(&self.instance))
    }

    fn one(&self, step: u64, state: &[f64], table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        let now = self.velocity(step).applied(&self.instance);
        let mut run = crate::flow_run::run_advection_tables_in(self.arithmetic, &now, &crate::flow_run::FlowSchedule::default(), state, table, None, 1)?;
        Ok(run.states.pop().expect("one step was asked for"))
    }
}

impl Stepper for AdvectionStepper {
    fn units(&self) -> usize {
        self.initial.len()
    }
    fn initial(&self) -> Vec<f64> {
        self.arithmetic.all(&self.initial)
    }
    fn accepts(&self, plan: &PartitionPlan) -> Result<(), SplitError> {
        if let (Err(e), "realtime") = (&self.late, plan.mode.as_str()) {
            return Err(e.clone());
        }
        in_the_format(plan, "the self-healing run of \"advection_upwind\"", self.arithmetic)
    }
    fn step_seconds(&self) -> Option<crate::rational::Rational> {
        Some(self.instance.dt)
    }
    fn step_realtime(&self, step: u64, state: &[f64], flight: Option<Flight>, table: &ExchangeTable, arrivals: &[Option<u64>]) -> Option<Result<(Vec<f64>, Flight), SplitError>> {
        let solver = match &self.late {
            Ok(s) => s.clone().in_arithmetic(self.arithmetic),
            Err(e) => return Some(Err(e.clone())),
        };
        // (a table that leaves out a value a part reads is refused, as by the plain run)
        if flight.is_none() {
            if let Err(e) = self.one(step, state, table) {
                return Some(Err(e));
            }
        }
        let flight = with_state(flight, crate::builtin_run::BuiltinState { step, values: state.to_vec(), previous: Vec::new() });
        let arrival = |flow: usize, _send: u64| arrivals.get(flow).copied().flatten();
        let options = crate::realtime_run::RealtimeOptions { tolerance: f64::INFINITY, arrival: &arrival };
        Some(crate::realtime_run::transport_realtime_step(self.arithmetic, &solver, &flight, table, &options).map(|after| (after.state.values.clone(), after)))
    }
    fn round(&self, value: f64) -> f64 {
        self.arithmetic.round(value)
    }
    fn bits(&self) -> u32 {
        bits_of(self.arithmetic)
    }
    fn flip(&self, value: f64, bit: u32) -> f64 {
        flipped(self.arithmetic, value, bit)
    }
    fn step(&self, step: u64, state: &[f64], table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        self.one(step, state, table)
    }
    fn other_way(&self, step: u64, state: &[f64], table: &ExchangeTable) -> bool {
        // (the table does not deliver what the step reads)
        self.schedule != crate::flow_run::FlowSchedule::default() && self.one(step, state, table).is_err_and(|e| e.code == crate::error::ErrorCode::PlanInvalid)
    }
}

/// A built-in solver (`heat`, `wave`, `vibration`, `lbm`) as a [`Stepper`], on the built-in run that continues
/// from a given state ([`crate::builtin_run::run_builtin_from`]).
///
/// A state holds per unit: the value (`heat`); the value and the value one step earlier (`wave`, `vibration`:
/// two numbers per unit, because the next step needs both); the 19 populations (`lbm`; 9 on a 2D grid).
pub struct BuiltinStepper {
    pub kind: String,
    pub instance: crate::template::ProblemInstance,
    /// One value per unit, as the problem gives them (`lbm`: the density).
    pub initial: Vec<f64>,
    /// The floating-point format every device computes in; a plan with another one is not accepted.
    pub arithmetic: Arithmetic,
}

impl BuiltinStepper {
    /// Whether places take small steps of their own ([`crate::multirate_run`]).
    fn small_steps(&self) -> bool {
        let template = || crate::entries::builtin_template(&self.kind).expect("a built-in solver");
        self.kind == "heat" && self.instance.local_time_steps && crate::template::check_stability(&template(), &self.instance, false).is_ok_and(|s| s.max_substeps > 1)
    }

    /// From a problem file: its solver, its values and its initial pattern.
    pub fn from_problem(file: &crate::problem_file::ProblemFile) -> Result<BuiltinStepper, SplitError> {
        builtin_goes_on(file)?;
        // the same initial values as `dyne run`, one per unit: a solid cell of a voxel file is none
        let initial = file.start().map_err(SplitError::from)?;
        Ok(BuiltinStepper { kind: file.kind.clone(), instance: file.instance.clone(), initial, arithmetic: Arithmetic::F64 })
    }

    fn leapfrog(&self) -> bool {
        self.kind == "wave" || self.kind == "vibration"
    }

    fn unpack(&self, step: u64, state: &[f64]) -> crate::builtin_run::BuiltinState {
        if self.leapfrog() {
            crate::builtin_run::BuiltinState { step, values: state.iter().step_by(2).copied().collect(), previous: state.iter().skip(1).step_by(2).copied().collect() }
        } else {
            crate::builtin_run::BuiltinState { step, values: state.to_vec(), previous: Vec::new() }
        }
    }

    fn pack(&self, st: &crate::builtin_run::BuiltinState) -> Vec<f64> {
        if self.leapfrog() {
            st.values.iter().zip(&st.previous).flat_map(|(&v, &p)| [v, p]).collect()
        } else {
            st.values.clone()
        }
    }
}

impl Stepper for BuiltinStepper {
    fn units(&self) -> usize {
        self.initial.len()
    }
    fn width(&self) -> usize {
        match self.kind.as_str() {
            "wave" | "vibration" => 2,
            "lbm" => crate::lattice::Lattice::for_axes(self.instance.grid.len()).map_or(1, |l| l.q),
            _ => 1,
        }
    }
    fn round(&self, value: f64) -> f64 {
        self.arithmetic.round(value)
    }
    fn bits(&self) -> u32 {
        bits_of(self.arithmetic)
    }
    fn flip(&self, value: f64, bit: u32) -> f64 {
        flipped(self.arithmetic, value, bit)
    }
    fn initial(&self) -> Vec<f64> {
        self.pack(&crate::builtin_run::BuiltinState::initial_in(self.arithmetic, &self.kind, &self.instance, &self.initial))
    }
    fn accepts(&self, plan: &PartitionPlan) -> Result<(), SplitError> {
        crate::builtin_run::check_form(&self.kind, plan)?;
        let what = std::format!("the self-healing run of \"{}\"", self.kind);
        in_the_format(plan, &what, self.arithmetic)
    }
    fn step(&self, step: u64, state: &[f64], table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        let (_, after) = crate::builtin_run::run_builtin_from_in(self.arithmetic, &self.kind, &self.instance, &self.unpack(step, state), Some(table), 1)?;
        Ok(self.pack(&after))
    }
    fn sent_fluxes(&self, state: &[f64], table: &ExchangeTable) -> Result<Vec<crate::multirate_run::SentFlux>, SplitError> {
        if !self.small_steps() {
            return Ok(Vec::new());
        }
        Ok(crate::multirate_run::run_heat_multirate(&self.instance, state, Some(table), 1)?.fluxes)
    }
    fn step_received(&self, view: &[f64], table: &dyn Fn() -> ExchangeTable, received: &[crate::multirate_run::SentFlux]) -> Option<Result<Vec<f64>, SplitError>> {
        self.small_steps().then(|| crate::multirate_run::step_heat_multirate_received(&self.instance, view, &table(), received))
    }
    fn step_seconds(&self) -> Option<crate::rational::Rational> {
        Some(self.instance.dt)
    }
    fn sends_fluxes(&self) -> bool {
        self.leapfrog()
    }
    fn step_realtime(&self, step: u64, state: &[f64], flight: Option<Flight>, table: &ExchangeTable, arrivals: &[Option<u64>]) -> Option<Result<(Vec<f64>, Flight), SplitError>> {
        let flight = with_state(flight, self.unpack(step, state));
        let arrival = |flow: usize, _send: u64| arrivals.get(flow).copied().flatten();
        let options = crate::realtime_run::RealtimeOptions { tolerance: f64::INFINITY, arrival: &arrival };
        Some(crate::realtime_run::run_builtin_realtime_step_in(&std::vec![self.arithmetic; table.parts], &self.kind, &self.instance, &flight, table, 1, &options).map(|(_, after)| (self.pack(&after.state), after)))
    }
}

/// The stand-in update of a coupling graph given without its model: there is no update rule, so every unit
/// counts its own steps. A unit that is updated once every `i` steps holds, after step `s`, the number
/// `(s + 1) / i` (whole division). Only splitting, switching, suspended units and the times of outputs can be
/// checked with it.
pub struct CountingStepper {
    /// `interval[u]`: unit `u` is updated once every so many steps.
    pub interval: Vec<u64>,
}

impl CountingStepper {
    pub fn new(demand: &crate::matching::Demand) -> Result<CountingStepper, SplitError> {
        Ok(CountingStepper { interval: demand.intervals()? })
    }
}

impl Stepper for CountingStepper {
    fn units(&self) -> usize {
        self.interval.len()
    }
    fn initial(&self) -> Vec<f64> {
        vec![0.0; self.interval.len()]
    }
    fn step(&self, step: u64, state: &[f64], _table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        Ok(state.iter().zip(&self.interval).map(|(&x, &i)| if (step + 1) % i.max(1) == 0 { x + 1.0 } else { x }).collect())
    }
}

/// What one call of [`HealRun::step`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    /// The step with this number was computed.
    Computed(u64),
    /// Nothing was computed: a device the step needs does not answer, and its loss is not yet established.
    Waiting,
    /// Nothing was computed: the plan was replaced, and the step with this number is the first under the new
    /// plan. [`HealRun::state`] is the state the new plan starts from (after going back, or with made-up values).
    Switched(u64),
}

/// External inputs of a step: `(unit, value)`, each added to the unit's first value before the step is computed.
pub type InputSource = Box<dyn FnMut(u64) -> Vec<(usize, f64)>>;

/// The ordinary split a [`HealRun`] makes plans with.
pub type SplitFn<'a> = Box<dyn Fn(&DeviceMapInput) -> Result<Partitioned, SplitError> + 'a>;

/// A switch that was announced for a later step (realtime mode).
struct Pending {
    step: u64,
    cause: Cause,
    to: SwitchTo,
    next: Prepared,
    /// The parts of the running plan that were lost and are made up at the switch, with the units they held.
    lost: Vec<(Vec<usize>, usize)>,
    decided_ns: u64,
    /// The revision of `resource.yaml` it was announced under (set by [`HealRun::announce`]).
    revision: u64,
}

/// The exchanges under one plan.
#[derive(Clone, Default)]
struct SentUnder {
    /// The plan, its exchanges and its graph, once another one took its place.
    ended: Option<(PartitionPlan, ExchangeTable, std::sync::Arc<crate::matching::Demand>)>,
    steps: u64,
    /// The first step under it.
    from_step: u64,
    /// Per part: the steps it was not computed, and those it was computed with older values ([`LateSteps`]).
    late: Vec<(u64, u64)>,
    /// Exchanges per flow of the plan's table.
    exchanges: Vec<u64>,
    /// Rounds in which the parts exchanged with the global component: sums sent, corrections received.
    summaries: u64,
    corrections: u64,
}

/// A plan running under self-healing. See the module's description.
pub struct HealRun<'a, C: Clock, S: Stepper> {
    stepper: S,
    keeper: ResourceKeeper<C>,
    split: SplitFn<'a>,
    mode: String,
    memory_share: (u64, u64),
    heal: HealSettings,
    prepared: Prepared,
    table: ExchangeTable,
    /// The device of every unit under the running plan.
    owner: Vec<String>,
    state: Vec<f64>,
    /// The next step to compute.
    step: u64,
    /// Simulated devices that are up (send heartbeats and compute).
    up: BTreeMap<String, bool>,
    beat_ns: BTreeMap<String, u64>,
    /// Units whose device is down or that are suspended: they keep their values.
    frozen: Vec<bool>,
    /// The last save every device has: the step and the state before it.
    saved: (u64, Vec<f64>),
    /// Per part of the plan that ran then, the devices that hold its share of `saved`: its own and those with copies.
    /// A lost device is struck off; a part without any cannot go back.
    saved_on: Vec<Vec<String>>,
    /// The part of every unit at that time.
    saved_part: Vec<usize>,
    /// Per sending and receiving part, what the receiver holds of the sender's units: the step it was sent at, the units, and their rows of the state.
    inbox: BTreeMap<(usize, usize), (u64, Vec<usize>, Vec<f64>)>,
    /// What the parts got last of the global component's own units.
    from_global: Vec<(usize, Vec<f64>)>,
    /// Devices that joined by their own word and that the last plan was made without, since none was possible with them.
    left_out: Vec<String>,
    /// The last sum each unit's part reported, as `(step, sum per value of the width)` per part of the running plan.
    sums: Vec<Vec<f64>>,
    pending: Option<Pending>,
    inputs: Option<InputSource>,
    record: Record,
    stats: RunStats,
    handled: usize,
    /// `(step, unit, fault)`: after the step, the unit's first value is changed.
    faults: Vec<(u64, usize, Fault)>,
    /// Devices whose heartbeats do not arrive before the given time, though they are up.
    /// What was sent under every plan that ran, the running one last.
    sent_under: Vec<SentUnder>,
    /// Cloud devices of the running plan that nothing on site can reach: nothing comes from them.
    cut_off: Vec<String>,
    held: BTreeMap<String, u64>,
    /// Devices that stopped while they had a part. Up again, such a device sends no heartbeat until the others have noticed
    /// that it was gone: they would take it for one that still holds its part.
    emptied: std::collections::BTreeSet<String>,
    /// When the devices stopped whose loss was not noticed yet.
    stopped: BTreeMap<String, u64>,
    /// With [`HealSettings::messages_count`]: the devices that ran in the last round, and those of which no message of its step arrived.
    ran: Option<std::collections::BTreeSet<String>>,
    quiet: std::collections::BTreeSet<String>,
    /// From which step on the units of a device that stopped have stood still.
    standing: BTreeMap<String, u64>,
    drops: Drops,
    /// Messages sent per interface so far, for the every-n-th pattern.
    sent: BTreeMap<usize, u64>,
    /// The same per ordered pair of parts, for a computation that sends its own messages.
    sent_by_parts: BTreeMap<(usize, usize), u64>,
    /// Whether the run waits for messages that are sent again; how long it still has to after the last step; and until when it does.
    waits: bool,
    to_wait_ns: u64,
    busy_until_ns: u64,
    /// Changes of `resource.yaml` that wait for the next round.
    queued: Vec<Rewrite>,
    /// Every plan that was put in place, with the index of its entry in [`RunStats::switches`].
    installed: Vec<(usize, PartitionPlan)>,
    /// For leaving units out while running: the whole graph and the split of another graph.
    suspend: Option<(crate::coupling::CouplingGraph, GraphSplitFn<'a>)>,
    /// The last step used the exchange the plan prepared for a reversed flow.
    other_way: bool,
    /// The matcher's settings, for the units no device finishes in time.
    matcher: crate::matching::Settings,
    /// Realtime mode: the messages between two steps (`None` right after a start or a change of plan).
    flight: Option<Flight>,
    /// Realtime mode: per flow of the table, the delay of the way between the two devices, in steps.
    delay: Vec<Way>,
    /// With [`HealSettings::go_on`]: the lost devices of the plan whose parts nobody computes; the last values the others got
    /// of a device that stopped (`(unit, values)`); and the state before the last step, which is what was sent for it.
    without: std::collections::BTreeSet<String>,
    blank: std::collections::BTreeSet<String>,
    /// The table to compute by while parts are missing that would work out fluxes for others ([`Stepper::sends_fluxes`]): theirs are the highest
    /// numbers. With the number of every flow in the plan's table.
    by: Option<(ExchangeTable, Vec<usize>)>,
    /// Realtime mode: seconds that every message takes besides its way's latency.
    message_delay_s: crate::rational::Rational,
    /// The record keeps the states' hashes and not what a step was computed from: it cannot be replayed.
    hashes_only: bool,
    /// The same per part to the global component, and back.
    summary_delay: Vec<[Way; 2]>,
}

/// A wrong computation, for trying out the record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fault {
    /// The amount is added to the value.
    Add(f64),
    /// One bit of the value (0: the lowest) is turned over.
    FlipBit(u32),
}

/// Interface messages that do not arrive, for trying out a run (the exchange itself is not disturbed in the
/// synchronous mode: a message is sent again until it arrives, and only the counts change).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Drops {
    /// Each message is lost with this probability (0 to 1), decided by a generator started from `seed`.
    pub rate: f64,
    pub seed: u64,
    /// Every n-th message of each interface is lost.
    pub every_nth: Option<u64>,
    /// Only messages that use this network are lost; `None`: on any network.
    pub network: Option<String>,
}

fn alloc_format(e: &SplitError) -> String {
    std::format!("{}: {}", e.code.as_str(), e.message)
}

/// The reason of a stretch in which a lost device's parts are computed by nobody ([`HealSettings::go_on`]).
pub(crate) const NOT_TAKEN_OVER: &str = "not_taken_over";

/// The device of every unit; the empty name for a suspended unit. The units of a global component the graph
/// names are on the global component's device.
fn owners(plan: &PartitionPlan, n: usize) -> Result<Vec<String>, SplitError> {
    let mut owner: Vec<String> = crate::suspend::part_of_units(plan, n)?.into_iter().map(|p| plan.parts.get(p).map(|x| x.device.clone()).unwrap_or_default()).collect();
    if let Some(g) = &plan.global {
        for u in g.units.iter().flat_map(|&(a, b)| a..=b) {
            owner[u as usize] = g.device.clone();
        }
    }
    Ok(owner)
}

/// Per part of `plan`, the devices that hold its state after a save.
fn holders(plan: &PartitionPlan) -> Vec<Vec<String>> {
    plan.parts.iter().map(|p| std::iter::once(&p.device).chain(&p.checkpoint_on).cloned().collect()).collect()
}

/// Whether two plans keep the global component and its copy in the same places (or both have none).
fn same_global(a: &PartitionPlan, b: &PartitionPlan) -> bool {
    match (&a.global, &b.global) {
        (Some(x), Some(y)) => x.device == y.device && x.units == y.units && x.replica.as_ref().map(|r| &r.device) == y.replica.as_ref().map(|r| &r.device),
        (None, None) => true,
        _ => false,
    }
}

/// The split of another graph over a device map, for leaving units out ([`crate::heal::Suspend`]).
pub type GraphSplitFn<'a> = Box<dyn Fn(&crate::coupling::CouplingGraph, &DeviceMapInput) -> Result<Partitioned, SplitError> + 'a>;

impl<'a, C: Clock, S: Stepper> HealRun<'a, C, S> {
    /// Starts `prepared` (made by [`prepare_with`] with `split` for `devices`) at step 0. `mode` is the plan's
    /// (`exact` or `realtime`).
    pub fn new(mut prepared: Prepared, devices: DeviceMapInput, heal: HealSettings, stepper: S, clock: C, split: SplitFn<'a>) -> Result<HealRun<'a, C, S>, SplitError> {
        if heal.go_on {
            (prepared.fallbacks, prepared.single_points, prepared.recovery) = (Vec::new(), Vec::new(), Recovery::None);
        }
        let plan = &prepared.partitioned.plan;
        stepper.accepts(plan)?;
        let n = stepper.units();
        let table = crate::suspend::exchange_table(plan, &prepared.partitioned.demand)?;
        let owner = owners(plan, n)?;
        let mode = plan.mode.clone();
        let matcher = prepared.matcher.clone().unwrap_or_else(|| {
            let mut m = crate::matching::Settings::default();
            if mode == "realtime" {
                m.mode = crate::matching::Mode::Realtime;
            }
            m
        });
        let keeper = ResourceKeeper::new(devices, heal.clone(), clock)?;
        let up: BTreeMap<String, bool> = keeper.resource().devices.iter().map(|d| (d.id.clone(), d.observed.alive)).collect();
        // a unit the first split suspended, or one on a device that is not alive, is not computed from the start
        let frozen = owner.iter().map(|d| !up.get(d).copied().unwrap_or(false)).collect();
        let state = stepper.initial();
        let width = stepper.width();
        let record = Record::new(n, width, &state, &table.part);
        let mut run = HealRun {
            stepper,
            keeper,
            split,
            mode,
            memory_share: matcher.memory_share,
            heal,
            table,
            owner,
            saved: (0, state.clone()),
            saved_on: holders(&prepared.partitioned.plan),
            saved_part: Vec::new(),
            inbox: BTreeMap::new(),
            from_global: Vec::new(),
            left_out: Vec::new(),
            sums: Vec::new(),
            state,
            step: 0,
            up,
            beat_ns: BTreeMap::new(),
            frozen,
            pending: None,
            inputs: None,
            record,
            stats: RunStats::default(),
            handled: 0,
            faults: Vec::new(),
            sent_under: vec![SentUnder::default()],
            cut_off: Vec::new(),
            held: BTreeMap::new(),
            emptied: Default::default(),
            stopped: Default::default(),
            ran: None,
            quiet: Default::default(),
            standing: BTreeMap::new(),
            drops: Drops::default(),
            sent: BTreeMap::new(),
            sent_by_parts: BTreeMap::new(),
            waits: false,
            to_wait_ns: 0,
            busy_until_ns: 0,
            queued: Vec::new(),
            installed: Vec::new(),
            suspend: None,
            other_way: false,
            matcher,
            flight: None,
            delay: Vec::new(),
            without: Default::default(),
            blank: Default::default(),
            by: None,
            message_delay_s: crate::rational::Rational::ZERO,
            hashes_only: false,
            summary_delay: Vec::new(),
            prepared,
        };
        run.sums = run.part_sums();
        run.everybody_knows();
        (run.delay, run.summary_delay) = run.delays();
        run.note_suspended();
        Ok(run)
    }

    /// The matcher's share of memory a part may use (for the saves' memory), in place of the prepared split's.
    pub fn with_memory_share(mut self, share: (u64, u64)) -> Self {
        self.memory_share = share;
        self
    }

    /// Lets the plans made while running leave out units that no alive device can take (a unit pinned to a lost
    /// device, a unit whose sensor is gone): they are suspended, their neighbours go on with the last values, and
    /// `W_DEGRADED` is reported until a device that can take them is back. `graph` is the whole graph the plan
    /// was made from; `split` splits the graph of the units that stay.
    pub fn with_suspension(mut self, graph: crate::coupling::CouplingGraph, split: GraphSplitFn<'a>) -> Self {
        self.suspend = Some((graph, split));
        self
    }

    /// The matcher's settings the plans are made with ([`crate::heal::matcher_of`]), in place of the ones the
    /// prepared split carries ([`Prepared::matcher`]). They say, among others, which units no device finishes in
    /// time: in the realtime mode those are suspended.
    pub fn with_matcher(mut self, matcher: crate::matching::Settings) -> Self {
        self.matcher = matcher;
        self
    }

    /// Opens or closes the degraded stretch of suspended units to match the running plan.
    fn note_suspended(&mut self) {
        if self.plan().global_lost() {
            self.open_degraded("no_global", Vec::new());
        }
        let units: Vec<u64> = self.plan().suspended.iter().map(|s| s.0).collect();
        let open = self.stats.degraded.iter().rposition(|d| d.reason == "suspended" && d.until_step.is_none());
        if open.is_some_and(|i| self.stats.degraded[i].units == units) {
            return;
        }
        let at = self.step;
        self.close_degraded("suspended", at);
        if !units.is_empty() {
            self.open_degraded("suspended", units);
        }
    }

    /// External inputs, asked for once per step. A step that is run again after going back gets the recorded
    /// values, not a second call.
    pub fn with_inputs(mut self, source: InputSource) -> Self {
        self.inputs = Some(source);
        self
    }

    /// The keeper of `resource.yaml`: give it a `device.yaml` to poll, a file to write, observations.
    pub fn keeper(&mut self) -> &mut ResourceKeeper<C> {
        &mut self.keeper
    }

    /// A fault for trying out the record: the device that holds `unit` computes step `step` wrongly, by `amount`
    /// in the unit's first value. It changes the state after that step.
    pub fn inject_fault(&mut self, step: u64, unit: usize, amount: f64) {
        self.faults.push((step, unit, Fault::Add(amount)));
    }

    /// Like [`HealRun::inject_fault`], with any [`Fault`].
    pub fn inject(&mut self, step: u64, unit: usize, fault: Fault) {
        self.faults.push((step, unit, fault));
    }

    /// The heartbeats of `device` do not arrive until the clock shows `until_ns`, though the device is up and
    /// computes. Shorter than the timeout, nothing happens; longer, the device is taken as lost and returns.
    pub fn hold_heartbeats(&mut self, device: &str, until_ns: u64) {
        self.held.insert(device.to_string(), until_ns);
    }

    /// Interface messages that do not arrive from now on.
    pub fn set_drops(&mut self, drops: Drops) {
        self.drops = drops;
    }

    /// Synchronous mode: whether a step that had to send messages again takes longer by that time on the run's clock (`false`, the default: the time is
    /// only counted, [`RunStats::resend_wait_ns`]). For a simulated clock that whoever steps the run moves on.
    pub fn wait_for_resends(&mut self, wait: bool) {
        self.waits = wait;
    }

    /// `count` messages in a row did not arrive on `network`.
    pub fn lose_messages(&mut self, network: &str, count: u64) -> Result<(), SplitError> {
        for _ in 0..count {
            if let Some(r) = self.keeper.delivery(network, false)? {
                self.queued.push(r);
            }
        }
        Ok(())
    }

    /// A heartbeat of `device` that carries where the device is. A move to another zone, or of a metre or more,
    /// is recorded and the plan is made again in the next round.
    pub fn heartbeat_from(&mut self, device: &str, beat: &Heartbeat) -> Result<(), SplitError> {
        let changes = self.keeper.heartbeat(device, beat)?;
        self.queued.extend(changes);
        Ok(())
    }

    /// The strength of `network` was observed (0 to 1); the plan is made again in the next round if it changed.
    pub fn observe_strength(&mut self, network: &str, strength: crate::rational::Rational) -> Result<(), SplitError> {
        let change = self.keeper.observe_strength(network, strength)?;
        self.queued.extend(change);
        Ok(())
    }

    /// Every plan that was put in place while running, with the index of its entry in [`RunStats::switches`].
    pub fn installed(&self) -> &[(usize, PartitionPlan)] {
        &self.installed
    }

    /// The simulated device `device` stops: no heartbeats, no computing, its state is gone.
    pub fn lose(&mut self, device: &str) {
        self.up.insert(device.to_string(), false);
        let now = self.keeper.clock().now_ns();
        self.stopped.entry(device.to_string()).or_insert(now);
        // (also what it held of the others' last save, whether or not anybody notices that it was gone)
        self.save_lost(&[device.to_string()]);
        if self.owner.iter().any(|o| o == device) {
            self.emptied.insert(device.to_string());
            self.standing.entry(device.to_string()).or_insert(self.step);
        }
        for (u, o) in self.owner.iter().enumerate() {
            if o == device {
                self.frozen[u] = true;
            }
        }
        self.copy_goes_on();
        self.take_away(device);
    }

    /// The values of the parts of `device` are gone: of its units' rows only those stay that another device received. All else is not a number, so that
    /// whatever uses it shows.
    fn take_away(&mut self, device: &str) {
        if self.stepper.stateless() {
            return;
        }
        if !(0..self.owner.len()).any(|u| self.owner[u] == device && self.frozen[u]) {
            return;
        }
        self.blank.insert(device.to_string());
        self.stepper.lost(self.step, self.saved.0);
        // (also what this device held of those that went before it)
        self.blank.clone().iter().for_each(|d| self.keep_what_others_hold(d));
    }

    /// The rows of the units of `device`, which has lost its values.
    fn keep_what_others_hold(&mut self, device: &str) {
        let units: Vec<usize> = (0..self.owner.len()).filter(|&u| self.owner[u] == device && self.frozen[u]).collect();
        let (w, held) = (self.stepper.width(), self.held_by_others(device));
        let rows: Vec<(usize, Vec<f64>)> = units.iter().map(|&u| (u, held.get(&u).cloned().unwrap_or_default())).collect();
        for (u, row) in &rows {
            match row.is_empty() {
                true => self.state[u * w..(u + 1) * w].fill(f64::NAN),
                false => self.state[u * w..(u + 1) * w].copy_from_slice(row),
            }
        }
        self.record.taken_away(self.step, rows);
    }

    /// What devices that are there hold of the units of `device`: the values that reached them last.
    fn held_by_others(&self, device: &str) -> BTreeMap<usize, Vec<f64>> {
        let (w, parts) = (self.stepper.width(), &self.plan().parts);
        let there = |d: &String| d != device && self.up.get(d).copied().unwrap_or(false) && !self.blank.contains(d) && !self.cut_off.contains(d);
        let mut out: BTreeMap<usize, (u64, Vec<f64>)> = BTreeMap::new();
        for (&(from, to), (sent, units, rows)) in &self.inbox {
            if parts.get(from).is_none_or(|p| p.device != device) || !parts.get(to).is_some_and(|p| there(&p.device)) {
                continue;
            }
            for (u, row) in units.iter().zip(rows.chunks(w)) {
                if out.get(u).is_none_or(|(at, _)| at < sent) {
                    out.insert(*u, (*sent, row.to_vec()));
                }
            }
        }
        let mut out: BTreeMap<usize, Vec<f64>> = out.into_iter().map(|(u, (_, row))| (u, row)).collect();
        // (the parts get the values of the global component's own units as its corrections)
        if self.plan().global.as_ref().is_some_and(|g| g.device == device) && parts.iter().any(|p| there(&p.device)) {
            out.extend(self.from_global.iter().cloned());
        }
        out
    }

    /// The units the plan's global component has of its own, with a state.
    fn global_units(&self) -> Vec<usize> {
        let units = self.plan().global.iter().flat_map(|g| &g.units).flat_map(|&(a, b)| a as usize..=b as usize);
        units.filter(|_| !self.stepper.stateless()).collect()
    }

    /// The global component's own units went with its device: what is left is what the parts got from it last. No save holds them.
    fn report_global_state(&mut self) {
        if self.global_down() && !self.global_units().is_empty() {
            let (w, first) = (self.stepper.width(), self.stepper.initial());
            for u in self.global_units() {
                if self.state[u * w..(u + 1) * w].iter().any(|x| x.is_nan()) {
                    self.state[u * w..(u + 1) * w].copy_from_slice(&first[u * w..(u + 1) * w]);
                    self.record.made_up(self.step, vec![(u, first[u * w..(u + 1) * w].to_vec())]);
                }
            }
            self.report("W_DEGRADED", std::format!("the state of the global component went with its device at step {}: it goes on from the values the parts got from it last (reconstructed: approximate)", self.step));
        }
    }

    /// The rows of `state` that flow `i` carries.
    fn rows_of(&self, i: usize, state: &[f64]) -> Vec<f64> {
        let w = self.stepper.width();
        self.table.flows[i].units.iter().flat_map(|&u| state[u * w..(u + 1) * w].iter().copied()).collect()
    }

    /// Every device knows the state (at the start, and when it was handed over at a change of plan).
    fn everybody_knows(&mut self) {
        if !self.stepper.stateless() {
            self.inbox = self.table.flows.iter().enumerate().map(|(i, f)| ((f.from, f.to), (self.step, f.units.clone(), self.rows_of(i, &self.state)))).collect();
            let w = self.stepper.width();
            self.from_global = self.global_units().into_iter().map(|u| (u, self.state[u * w..(u + 1) * w].to_vec())).collect();
        }
    }

    /// The devices `gone` held parts of the last save. Where nobody else did, these values are gone.
    fn save_lost(&mut self, gone: &[String]) {
        self.saved_on.iter_mut().for_each(|on| on.retain(|d| !gone.contains(d)));
        if self.saved.0 == 0 || self.stepper.stateless() {
            return;
        }
        let w = self.stepper.width();
        for (u, &p) in self.saved_part.iter().enumerate() {
            if self.saved_on.get(p).is_some_and(Vec::is_empty) {
                self.saved.1[u * w..(u + 1) * w].fill(f64::NAN);
            }
        }
    }

    /// A copy of the global component goes on with the component's own units.
    fn copy_goes_on(&mut self) {
        if self.replica_there() {
            let own: Vec<u64> = self.plan().global.iter().flat_map(|g| g.units.clone()).flat_map(|(a, b)| a..=b).collect();
            for u in own {
                self.frozen[u as usize] = false;
            }
        }
    }

    /// The simulated device `device` is up again, without the state it had. (A device that `device.yaml` lists for the
    /// first time is up.) If the others have not noticed yet that it was gone, it sends no heartbeat until they have:
    /// they would take it for a device that still holds its part, and wait for the part for ever.
    pub fn bring_back(&mut self, device: &str) {
        self.up.insert(device.to_string(), true);
        if !self.emptied.contains(device) {
            // (if nobody noticed yet, nobody will)
            self.stopped.remove(device);
        }
    }

    /// The state before the next step: `units * width` values.
    pub fn state(&self) -> &[f64] {
        &self.state
    }

    /// The last save: the step it was taken before, and its values, `units * width` as [`HealRun::state`]. What no device holds any more is not a number.
    pub fn saved(&self) -> (u64, &[f64]) {
        (self.saved.0, &self.saved.1)
    }

    /// The next step to compute.
    pub fn next_step(&self) -> u64 {
        self.step
    }

    /// The running plan.
    pub fn plan(&self) -> &PartitionPlan {
        &self.prepared.partitioned.plan
    }

    /// The running plan with its fallback plans.
    pub fn prepared(&self) -> &Prepared {
        &self.prepared
    }

    pub fn stats(&self) -> &RunStats {
        &self.stats
    }

    /// Realtime mode: every message between two devices takes `seconds` more than its way's latency.
    pub fn delay_messages(&mut self, seconds: crate::rational::Rational) {
        self.message_delay_s = seconds;
        (self.delay, self.summary_delay) = self.delays();
    }

    /// Keeps of every step the hashes of its state alone, for a run without an end that nobody replays.
    pub fn keep_hashes_only(&mut self) {
        self.hashes_only = true;
    }

    /// What every device received, step by step, with the hashes of the states.
    pub fn record(&self) -> &Record {
        &self.record
    }

    /// Whether a copy of the global component runs on a device that is there.
    fn replica_there(&self) -> bool {
        let replica = self.plan().global.as_ref().and_then(|g| g.replica.as_ref());
        replica.is_some_and(|r| self.up.get(&r.device).copied().unwrap_or(false) && !self.cut_off.contains(&r.device))
    }

    /// Whether nothing computes the plan's global component: its device is down, and no copy is there.
    fn global_down(&self) -> bool {
        self.plan().global.as_ref().is_some_and(|g| !self.up.get(&g.device).copied().unwrap_or(false)) && !self.replica_there()
    }

    /// With [`HealSettings::go_on`]: the lost devices whose parts nobody computes.
    pub fn without(&self) -> &std::collections::BTreeSet<String> {
        &self.without
    }

    /// Per unit: it is not computed at present.
    pub fn standing_units(&self) -> &[bool] {
        &self.frozen
    }

    /// Whether every device the running plan needs is there.
    pub fn complete(&self) -> bool {
        !self.global_down() && !self.frozen.iter().zip(&self.owner).any(|(&f, o)| f && !o.is_empty())
    }

    /// The exchanges of the running plan.
    pub fn table(&self) -> &ExchangeTable {
        &self.table
    }

    /// The mode of the plan: `exact` or `realtime`.
    pub fn mode(&self) -> &str {
        &self.mode
    }

    fn part_sums(&self) -> Vec<Vec<f64>> {
        let w = self.stepper.width();
        let mut sums = vec![vec![0.0; w]; self.table.parts];
        for (u, &p) in self.table.part.iter().enumerate() {
            for k in 0..w {
                sums[p][k] += self.state[u * w + k];
            }
        }
        sums
    }

    fn report(&mut self, code: &str, message: String) {
        self.stats.warnings.push(Report { step: self.step, at_ns: self.keeper.clock().now_ns(), code: code.to_string(), message });
    }

    fn open_degraded(&mut self, reason: &str, units: Vec<u64>) {
        // (nothing is computed without it, so nothing is less accurate)
        if reason == "no_global" && self.stepper.needs_global() {
            return;
        }
        if self.stats.degraded.iter().any(|d| d.reason == reason && d.until_step.is_none()) {
            return;
        }
        self.stats.degraded.push(Degraded { from_step: self.step, until_step: None, reason: reason.to_string(), units });
        self.report("W_DEGRADED", std::format!("running with reduced accuracy from step {}: {reason}", self.step));
    }

    fn close_degraded(&mut self, reason: &str, at: u64) {
        for d in self.stats.degraded.iter_mut().filter(|d| d.reason == reason && d.until_step.is_none()) {
            d.until_step = Some(at);
        }
    }

    /// The plan with its fallback plans for the devices as the keeper sees them now. A device that joined by its own
    /// word must not take away a plan the others have: if none is possible with it (or none this run can compute),
    /// the plan is made without it, the newest first, and that is reported.
    fn prepare_now(&mut self) -> Result<Prepared, SplitError> {
        let first = self.prepare_for(&self.keeper.devices());
        let why = match &first {
            Ok(p) => self.stepper.accepts(&p.partitioned.plan).err(),
            Err(e) => Some(e.clone()),
        };
        let joined = self.keeper.joined();
        let Some(why) = why else {
            self.left_out.clear();
            let mut first = first?;
            // the same for the plans prepared for the next loss: where there is none with it, one without it counts
            let missing: Vec<String> = first.single_points.iter().map(|x| x.device.clone()).filter(|d| !joined.contains(d)).collect();
            let reason = first.single_points.iter().find(|x| missing.contains(&x.device)).map(|x| (x.code.clone(), x.reason.clone()));
            if let Some((code, reason)) = reason.filter(|_| !joined.is_empty()) {
                if let Ok(others) = self.keeper.devices_without(&joined).and_then(|d| self.prepare_for(&d)) {
                    let taken = first.take_missing_fallbacks(others, |f| self.stepper.accepts(&f.partitioned.plan).is_ok() && missing.contains(&f.failed_device));
                    if !taken.is_empty() {
                        self.report(&code, std::format!("the plan for the loss of {} is made without {}, joined by its own word: {reason}", taken.join(", "), joined.join(", ")));
                    }
                }
            }
            return Ok(first);
        };
        if joined.is_empty() {
            return first;
        }
        for n in (0..joined.len()).rev() {
            let without = joined[n..].to_vec();
            let Ok(next) = self.keeper.devices_without(&without).and_then(|d| self.prepare_for(&d)) else { continue };
            if self.stepper.accepts(&next.partitioned.plan).is_err() {
                continue;
            }
            if self.left_out != without {
                self.report(why.code.as_str(), std::format!("the plan is made without {}, joined by its own word: {}", without.join(", "), why.message));
                self.left_out = without;
            }
            return Ok(next);
        }
        first
    }

    /// The plan with its fallback plans for `devices`.
    fn prepare_for(&self, devices: &DeviceMapInput) -> Result<Prepared, SplitError> {
        // while running, a unit nobody can take is suspended, never an error
        let heal = HealSettings { allow_no_fallback: true, allow_suspended: self.suspend.is_some(), global_replica: false, ..self.heal.clone() };
        let suspend = self.suspend.as_ref().map(|(graph, split)| crate::heal::Suspend { graph, matcher: self.matcher.clone(), split: &**split });
        let mut now = prepare_with(devices, self.memory_share, &heal, &*self.split, suspend.as_ref())?;
        if self.heal.global_replica {
            // (while running, a device too few for a copy is no error)
            crate::heal::place_replica(&mut now, &self.matcher)?;
        }
        Ok(now)
    }

    /// Puts `next` in place of the running plan at the current step.
    fn install(&mut self, next: Prepared, cause: Cause, to: SwitchTo, decided_ns: u64) -> Result<(), SplitError> {
        let plan = &next.partitioned.plan;
        self.stepper.accepts(plan)?;
        let n = self.stepper.units();
        let table = crate::suspend::exchange_table(plan, &next.partitioned.demand)?;
        let owner = owners(plan, n)?;
        let moved = owner.iter().zip(&self.owner).filter(|(a, b)| a != b).count() as u64;
        self.stats.switches.push(Switch { step: self.step, at_ns: decided_ns, cause, to, revision: self.keeper.resource().revision, changed: true, moved_units: moved, devices: plan.parts.iter().map(|p| p.device.clone()).collect() });
        let ended = (self.prepared.partitioned.plan.clone(), self.table.clone(), self.prepared.partitioned.demand.clone());
        self.sent_under.last_mut().expect("there is always one").ended = Some(ended);
        self.sent_under.push(SentUnder { from_step: self.step, ..SentUnder::default() });
        self.table = table;
        self.owner = owner;
        self.prepared = next;
        self.installed.push((self.stats.switches.len() - 1, self.prepared.partitioned.plan.clone()));
        for u in 0..n {
            self.frozen[u] = !self.up.get(&self.owner[u]).copied().unwrap_or(false);
        }
        // (every device that is up has the values it needs now)
        let up = &self.up;
        self.emptied.retain(|d| !up.get(d).copied().unwrap_or(false) && self.owner.contains(d));
        self.standing.retain(|d, _| !up.get(d).copied().unwrap_or(false));
        // (one that stopped between the announcement and now has none, and gets a part all the same)
        for d in self.owner.iter().filter(|d| !d.is_empty() && !up.get(*d).copied().unwrap_or(false)) {
            if !self.emptied.contains(d) {
                self.emptied.insert(d.clone());
            }
            self.standing.insert(d.clone(), self.step);
        }
        self.standing.retain(|d, _| self.owner.contains(d));
        self.copy_goes_on();
        self.record.plan_changed(self.step, &self.table.part);
        // the states were handed over: every device knows them, and nothing of the old plan is on its way
        self.flight = None;
        (self.delay, self.summary_delay) = self.delays();
        self.other_way = false;
        self.sums = self.part_sums();
        self.blank.clear();
        self.everybody_knows();
        // (but what was handed to a device that is not there is with the others only as far as they use it)
        let away: std::collections::BTreeSet<String> = self.owner.iter().filter(|d| !d.is_empty() && !self.up.get(*d).copied().unwrap_or(false)).cloned().collect();
        away.iter().for_each(|d| self.take_away(d));
        self.note_suspended();
        if self.plan().global.is_some() && !self.global_down() {
            let at = self.step;
            self.close_degraded("no_global", at);
        }
        Ok(())
    }

    /// Makes up the values of `units` (the part `part` of the plan that is being left) at the current step.
    fn reconstruct(&mut self, units: &[usize], part: usize) {
        self.make_up(units, part, true);
    }

    /// [`HealRun::reconstruct`]; `shifted`: to the last sum the part reported.
    fn make_up(&mut self, units: &[usize], part: usize, shifted: bool) {
        let w = self.stepper.width();
        let lost: BTreeMap<usize, usize> = units.iter().enumerate().map(|(i, &u)| (u, i)).collect();
        // the values the neighbours hold: those that reached them last. Of the others nobody knows anything
        let held = self.plan().parts.get(part).map(|p| p.device.clone()).map_or_else(BTreeMap::new, |d| self.held_by_others(&d));
        let known: Vec<bool> = units.iter().map(|u| held.contains_key(u)).collect();
        for u in units {
            match held.get(u) {
                Some(row) => self.state[u * w..(u + 1) * w].copy_from_slice(row),
                None => self.state[u * w..(u + 1) * w].fill(0.0),
            }
        }
        // the lost part's own edges, from the graph
        let demand = &self.prepared.partitioned.demand;
        let mut nb: Vec<Vec<usize>> = vec![Vec::new(); units.len()];
        for e in &demand.edges {
            if let (Some(&a), Some(&b)) = (lost.get(&e.src), lost.get(&e.dst)) {
                if a != b && !nb[a].contains(&b) {
                    nb[a].push(b);
                    nb[b].push(a);
                }
            }
        }
        let fixed: Vec<Vec<f64>> = units.iter().map(|&u| self.stepper.fixed_boundary(u)).collect();
        // (where nobody holds a value of the part and nobody was told its sum, it starts again from the first values)
        if !shifted && !known.contains(&true) {
            let first = self.stepper.initial();
            units.iter().for_each(|&u| self.state[u * w..(u + 1) * w].copy_from_slice(&first[u * w..(u + 1) * w]));
        }
        for k in 0..w {
            let mut x: Vec<f64> = units.iter().map(|&u| self.state[u * w + k]).collect();
            let any_known = known.iter().any(|&b| b) || (shifted && fixed.iter().any(|f| !f.is_empty()));
            if any_known {
                crate::heal::fill(&mut x, &known, &nb, &fixed);
            }
            // shifted so that the sum is the last one the part reported
            let sum: f64 = x.iter().sum();
            let shift = if shifted && self.sums[part][k].is_finite() { (self.sums[part][k] - sum) / x.len().max(1) as f64 } else { 0.0 };
            for (i, &u) in units.iter().enumerate() {
                self.state[u * w + k] = self.stepper.round(x[i] + shift);
            }
        }
        let made_up = units.iter().map(|&u| (u, self.state[u * w..(u + 1) * w].to_vec())).collect();
        self.record.made_up(self.step, made_up);
        self.stats.reconstructed.push(Reconstructed { part, step: self.step });
        self.report("W_DEGRADED", std::format!("the state of part {part} was made up at step {} (reconstructed: approximate)", self.step));
    }

    /// A device was lost, or a cloud device is out of reach; `cause` is what is reported.
    fn heal_loss(&mut self, device: &str, cause: Cause, at_ns: u64) -> Result<(), SplitError> {
        let plan = self.plan().clone();
        if plan.global.as_ref().is_some_and(|g| g.device == device) && !self.replica_there() {
            self.open_degraded("no_global", Vec::new());
        }
        let Some(part) = plan.parts.iter().position(|p| p.device == device) else {
            self.report_global_state();
            // it held the global component only, and nothing else can hold it: the others go on without it
            if let Some(f) = self.prepared.fallbacks.iter().find(|f| f.failed_device == device && f.partitioned.plan.global_lost()).cloned() {
                let next = Prepared { partitioned: f.partitioned, fallbacks: Vec::new(), single_points: Vec::new(), recovery: self.prepared.recovery, checkpoint_on: f.checkpoint_on, suspended: Vec::new(), matcher: None };
                if self.mode == "realtime" {
                    self.announce(Pending { step: self.step + self.heal.switch_margin_steps, cause, to: SwitchTo::Fallback, next, lost: Vec::new(), decided_ns: at_ns, revision: 0 });
                    return Ok(());
                }
                return self.install(next, cause, SwitchTo::Fallback, at_ns);
            }
            // it carried no part: the plan is made again like after any other change
            return self.rebuild(cause, at_ns);
        };
        let fallback = match self.prepared.fallbacks.iter().find(|f| f.failed_device == device).cloned() {
            Some(f) => f,
            // no plan was prepared for this loss: units may be suspended (those that only this device could take), or the
            // running plan was put in place a moment ago and its fallback plans are not made yet. So it is made now
            None if self.suspend.is_some() || !self.prepared.single_points.iter().any(|p| p.device == device) => {
                let p = self.prepare_now().map_err(|e| SplitError::no_fallback(device, alloc_format(&e)))?;
                crate::heal::Fallback { failed_device: device.to_string(), path: crate::heal::fallback_path(device), checkpoint_on: p.checkpoint_on.clone(), partitioned: p.partitioned, unreachable: Vec::new() }
            }
            None => return Err(SplitError::no_fallback(device, "the device is a single point of failure of the running plan")),
        };
        self.stepper.accepts(&fallback.partitioned.plan).map_err(|e| SplitError::no_fallback(device, alloc_format(&e)))?;
        let units: Vec<usize> = (0..self.owner.len()).filter(|&u| self.owner[u] == device).collect();
        // the fallback plan as the plan to run; its own fallback plans are made after the switch
        let next = Prepared { partitioned: fallback.partitioned.clone(), fallbacks: Vec::new(), single_points: Vec::new(), recovery: self.prepared.recovery, checkpoint_on: fallback.checkpoint_on.clone(), suspended: Vec::new(), matcher: None };
        match self.prepared.recovery {
            Recovery::Rollback | Recovery::None => {
                let (c, state) = self.go_back_to();
                self.state = state;
                self.step = c;
                self.record.go_back(c);
                self.pending = None;
                self.install(next, cause.clone(), SwitchTo::Fallback, at_ns)?;
                self.save(c);
            }
            Recovery::Reconstruct => {
                if self.mode == "realtime" {
                    self.announce(Pending { step: self.step + self.heal.switch_margin_steps, cause: cause.clone(), to: SwitchTo::Fallback, next, lost: vec![(units, part)], decided_ns: at_ns, revision: 0 });
                    return Ok(());
                }
                self.reconstruct(&units, part);
                self.install(next, cause.clone(), SwitchTo::Fallback, at_ns)?;
            }
        }
        // then the plan made again for the devices as they are
        self.rebuild(cause, at_ns)
    }

    /// Makes the plan again for the observed resource and switches to it if it differs.
    fn rebuild(&mut self, cause: Cause, at_ns: u64) -> Result<(), SplitError> {
        // a device of the running plan has lost its state, which nobody noticed yet: it cannot hand it over. The plan is made
        // again when its loss is answered, for the devices as they are then
        if !self.emptied.is_empty() {
            return Ok(());
        }
        if !self.without.is_empty() {
            self.report("W_DEGRADED", std::format!("the plan stays after {}: it is not made again while {} is missing and nobody takes over", cause.name(), self.without.iter().cloned().collect::<Vec<_>>().join(", ")));
            return Ok(());
        }
        let next = match self.prepare_now() {
            Ok(p) => p,
            Err(e) => {
                // no plan for the devices as they are: the running plan stays, and the reason is reported
                self.report(e.code.as_str(), std::format!("no new plan after {}: {}", cause.name(), e.message));
                self.call_off();
                return Ok(());
            }
        };
        // a plan the computation cannot run (a device of another number format joined) is no plan for this run
        if let Err(e) = self.stepper.accepts(&next.partitioned.plan) {
            self.report(e.code.as_str(), std::format!("the new plan after {} is not taken: {}", cause.name(), e.message));
            self.call_off();
            return Ok(());
        }
        let (new, old) = (&next.partitioned.plan, self.plan());
        if new.same_split(old) && same_global(new, old) {
            self.stats.switches.push(Switch { step: self.step, at_ns, cause, to: SwitchTo::Rebuilt, revision: self.keeper.resource().revision, changed: false, moved_units: 0, devices: old.parts.iter().map(|p| p.device.clone()).collect() });
            // the fallback plans are kept up to date all the same
            self.prepared.fallbacks = next.fallbacks;
            self.prepared.single_points = next.single_points;
            self.call_off();
            return Ok(());
        }
        if self.mode == "realtime" {
            self.announce(Pending { step: self.step + self.heal.switch_margin_steps, cause, to: SwitchTo::Rebuilt, next, lost: Vec::new(), decided_ns: at_ns, revision: 0 });
            return Ok(());
        }
        self.install(next, cause, SwitchTo::Rebuilt, at_ns)
    }

    /// The running plan is the one for the devices as they are: a switch announced for other devices (one that was back and
    /// is gone again) does not take place. One that makes up the parts of a lost device does.
    fn call_off(&mut self) {
        if self.pending.as_ref().is_some_and(|p| p.lost.is_empty()) {
            self.pending = None;
            if self.plan().global.is_some() && !self.global_down() {
                let at = self.step;
                self.close_degraded("no_global", at);
            }
        }
    }

    /// Announces a switch. It replaces one announced before; the parts lost since the running plan was put in
    /// place are still made up.
    fn announce(&mut self, mut next: Pending) {
        if let Some(before) = self.pending.take() {
            for (units, part) in before.lost {
                if !next.lost.iter().any(|x| x.1 == part) {
                    next.lost.push((units, part));
                }
            }
            next.lost.sort_by_key(|x| x.1);
        }
        next.revision = self.keeper.resource().revision;
        self.pending = Some(next);
    }

    /// The step and the state to go on from after a loss: the last save, or the start; where every step stands for
    /// itself, the step that is due.
    fn go_back_to(&mut self) -> (u64, Vec<f64>) {
        if self.stepper.stateless() {
            return (self.step, self.state.clone());
        }
        // (the saves are the parts': without the global component's own units only the start is whole)
        let whole = self.global_units().is_empty() || !self.global_down();
        let (c, state) = if self.prepared.recovery == Recovery::Rollback && whole { self.saved.clone() } else { (0, self.stepper.initial()) };
        self.stats.rollbacks.push(Rollback { noticed_at_step: self.step, to_step: c });
        (c, state)
    }

    /// Several devices were lost at once, or one more before the switch for an earlier loss: no plan was prepared
    /// for that, so one is made now for all of them together.
    fn heal_losses(&mut self, lost: &[String], cause: Cause, at_ns: u64) -> Result<(), SplitError> {
        let plan = self.plan().clone();
        if plan.global.as_ref().is_some_and(|g| lost.contains(&g.device)) && !self.replica_there() {
            self.open_degraded("no_global", Vec::new());
        }
        let next = self.prepare_now().and_then(|p| self.stepper.accepts(&p.partitioned.plan).map(|()| p)).map_err(|e| SplitError::no_fallback(lost.join(", "), alloc_format(&e)))?;
        let gone: Vec<(Vec<usize>, usize)> = plan
            .parts
            .iter()
            .enumerate()
            .filter(|(_, p)| lost.contains(&p.device))
            .map(|(k, p)| ((0..self.owner.len()).filter(|&u| self.owner[u] == p.device).collect(), k))
            .collect();
        match self.prepared.recovery {
            Recovery::Reconstruct => {
                if self.mode == "realtime" {
                    self.announce(Pending { step: self.step + self.heal.switch_margin_steps, cause, to: SwitchTo::Rebuilt, next, lost: gone, decided_ns: at_ns, revision: 0 });
                    return Ok(());
                }
                for (units, part) in &gone {
                    self.reconstruct(units, *part);
                }
                self.install(next, cause, SwitchTo::Rebuilt, at_ns)
            }
            // nothing is lost with a device that held no part: the others go on from where they are
            _ if gone.is_empty() => self.install(next, cause, SwitchTo::Rebuilt, at_ns),
            _ => {
                let (c, state) = self.go_back_to();
                self.state = state;
                self.step = c;
                self.record.go_back(c);
                self.pending = None;
                self.install(next, cause, SwitchTo::Rebuilt, at_ns)?;
                self.save(c);
                Ok(())
            }
        }
    }

    /// Every device of the running plan saves its part's state before step `step`, and sends the copies.
    fn save(&mut self, step: u64) {
        self.saved = (step, self.state.clone());
        self.saved_on = holders(self.plan());
        self.saved_part.clone_from(&self.table.part);
    }

    /// With [`HealSettings::go_on`]: the parts of the devices that are gone are computed by nobody, and those of the devices that are
    /// back by them. The plan changes only for another reason than these, and only while none is missing.
    fn go_on_without(&mut self, rewrites: &[Rewrite]) -> Result<(), SplitError> {
        let plan = self.plan();
        let used: std::collections::BTreeSet<String> = plan.parts.iter().map(|p| &p.device).chain(plan.global.iter().map(|g| &g.device)).cloned().collect();
        let there: std::collections::BTreeSet<&String> = self.keeper.resource().devices.iter().filter(|d| d.observed.alive && !self.cut_off.contains(&d.id)).map(|d| &d.id).collect();
        let gone: Vec<String> = used.iter().filter(|d| !there.contains(d) && !self.without.contains(*d)).cloned().collect();
        let back: Vec<String> = self.without.iter().filter(|d| there.contains(d)).cloned().collect();
        gone.iter().for_each(|d| self.leave(d));
        back.iter().for_each(|d| self.rejoin(d));
        let fluxes = self.stepper.sends_fluxes();
        if !(gone.is_empty() && back.is_empty()) && (fluxes || self.stepper.goes_on_without_all()) && self.mode == "realtime" {
            self.by = (fluxes && !self.without.is_empty()).then(|| self.lost_last());
            // (every part knows the state now: what it holds of the lost ones is the last they sent. In a solve it had corrected that since)
            self.flight = None;
            let part = self.by.as_ref().map_or(&self.table.part, |b| &b.0.part).clone();
            self.record.plan_changed(self.step, &part);
        }
        match rewrites.iter().find(|r| !matches!(r.cause, Cause::DeviceLost(_) | Cause::DeviceReturned(_))) {
            Some(other) => self.rebuild(other.cause.clone(), other.at_ns),
            None => Ok(()),
        }
    }

    /// The plan's table with the parts that are not computed after all others.
    fn lost_last(&self) -> (ExchangeTable, Vec<usize>) {
        let stands = self.stands();
        let order: Vec<usize> = (0..self.table.parts).filter(|&p| !stands[p]).chain((0..self.table.parts).filter(|&p| stands[p])).collect();
        let number = |p: usize| order.iter().position(|&x| x == p).expect("every part");
        let mut flows: Vec<(crate::exec::Flow, usize)> = self.table.flows.iter().enumerate().map(|(i, f)| (crate::exec::Flow { from: number(f.from), to: number(f.to), ..f.clone() }, i)).collect();
        flows.sort_by_key(|(f, _)| (f.from, f.to));
        let (flows, of) = flows.into_iter().unzip();
        (ExchangeTable { part: self.table.part.iter().map(|&p| number(p)).collect(), flows, ..self.table.clone() }, of)
    }

    /// `device` is lost, and nobody takes over.
    fn leave(&mut self, device: &str) {
        self.without.insert(device.to_string());
        let from = self.standing.remove(device).unwrap_or(self.step).min(self.step);
        let units: Vec<usize> = (0..self.owner.len()).filter(|&u| self.owner[u] == device).collect();
        let w = self.stepper.width();
        // the others know what reached them last, and not what it computed after that. (One that is only out of reach has the rest of its values)
        let known: Vec<(usize, Vec<f64>)> = self.held_by_others(device).into_iter().collect();
        known.iter().for_each(|(u, v)| self.state[u * w..(u + 1) * w].copy_from_slice(v));
        if !known.is_empty() {
            self.record.made_up(self.step, known);
        }
        units.iter().for_each(|&u| self.frozen[u] = true);
        if self.plan().global.as_ref().is_some_and(|g| g.device == device) && !self.replica_there() {
            self.open_degraded("no_global", Vec::new());
        }
        if let Some(part) = self.plan().parts.iter().find(|p| p.device == device).map(|p| p.id) {
            let units: Vec<u64> = units.iter().map(|&u| u as u64).collect();
            self.report("W_DEGRADED", std::format!("running with reduced accuracy from step {from}: part {part} on {device} is not computed and nobody takes it over ({}); its neighbours use its last values", crate::heal::stretches(&units)));
            self.stats.degraded.push(Degraded { from_step: from, until_step: None, reason: NOT_TAKEN_OVER.to_string(), units });
        }
    }

    /// `device` is back and computes its parts again. What it had is gone if it stopped; then its values are made up from those the others still hold.
    fn rejoin(&mut self, device: &str) {
        self.without.remove(device);
        let units: Vec<usize> = (0..self.owner.len()).filter(|&u| self.owner[u] == device).collect();
        let part = self.plan().parts.iter().position(|p| p.device == device);
        if let (true, Some(part)) = (self.blank.remove(device), part) {
            self.make_up(&units, part, false);
        }
        units.iter().for_each(|&u| self.frozen[u] = false);
        let (at, first) = (self.step, units.first().map(|&u| u as u64));
        for d in self.stats.degraded.iter_mut().filter(|d| d.reason == NOT_TAKEN_OVER && d.until_step.is_none() && d.units.first().copied() == first) {
            d.until_step = Some(at);
        }
        if self.plan().global.is_some() && !self.global_down() {
            self.close_degraded("no_global", at);
        }
    }

    /// Handles what changed in one round. However much it was, one new plan is made for all of it.
    fn handle(&mut self, rewrites: &[Rewrite]) -> Result<(), SplitError> {
        let Some(first) = rewrites.first() else { return Ok(()) };
        self.stats.rewrites.extend(rewrites.iter().cloned());
        // the devices that are gone for the running plan: lost, or in the cloud and out of reach (a network lost
        // its strength, or the map changed): for the devices on site that is the loss of what runs there
        self.cut_off = crate::heal::cloud_out_of_reach(self.plan(), self.keeper.resource());
        for (u, o) in self.owner.iter().enumerate() {
            if self.cut_off.contains(o) {
                self.frozen[u] = true;
                self.standing.entry(o.clone()).or_insert(self.step);
            }
        }
        self.copy_goes_on();
        let mut lost: Vec<String> = rewrites.iter().filter_map(|r| if let Cause::DeviceLost(d) = &r.cause { Some(d.clone()) } else { None }).collect();
        lost.extend(self.cut_off.iter().filter(|d| !lost.contains(d)).cloned().collect::<Vec<_>>());
        if self.heal.go_on {
            return self.go_on_without(rewrites);
        }
        // what a lost device held of the last save is gone
        self.save_lost(&lost);
        let plan = self.plan();
        let used = |d: &String| plan.parts.iter().any(|p| &p.device == d) || plan.global.as_ref().is_some_and(|g| &g.device == d);
        let Some(at) = lost.iter().position(used) else {
            return self.rebuild(first.cause.clone(), first.at_ns);
        };
        // what is reported: the loss of a device the plan uses, or else the first change
        let of = rewrites.iter().find(|r| matches!(&r.cause, Cause::DeviceLost(d) if used(d))).unwrap_or(first);
        let (cause, at_ns) = (of.cause.clone(), of.at_ns);
        let waiting = self.pending.as_ref().is_some_and(|p| !p.lost.is_empty());
        let goes_back = self.prepared.recovery == Recovery::Rollback && !self.stepper.stateless() && plan.parts.iter().any(|p| lost.contains(&p.device));
        // (before the first save it is the start that the run goes back to, whose values every device has)
        if goes_back && self.saved.0 > 0 && self.saved_on.iter().any(Vec::is_empty) {
            return Err(SplitError::no_fallback(lost.join(", "), std::format!("no device that is left holds a part of the save of step {}, the last one", self.saved.0)));
        }
        if lost.len() == 1 && !waiting {
            return self.heal_loss(&lost[at], cause, at_ns);
        }
        self.heal_losses(&lost, cause, at_ns)
    }

    /// Puts a plan made elsewhere in place of the running one, by the same procedure as any other switch: for
    /// a caller that decides the interfaces itself (the neighbours of small models, decided again when the
    /// resource changes). The plan must be for the same graph. If its parts and interfaces equal the running
    /// plan's, nothing is switched, a [`Switch`] with `changed: false` is recorded and `false` is returned.
    /// Otherwise every device switches at one step (the next step in the synchronous mode, the next step plus the
    /// margin in the realtime mode) and `true` is returned. The fallback plans of the plan that ran are dropped;
    /// they are made again at the next change of `resource.yaml`.
    pub fn install_plan(&mut self, plan: PartitionPlan, cause: Cause) -> Result<bool, SplitError> {
        let now = self.keeper.clock().now_ns();
        let old = self.plan();
        if plan.parts == old.parts && plan.interfaces == old.interfaces {
            let devices = old.parts.iter().map(|p| p.device.clone()).collect();
            self.stats.switches.push(Switch { step: self.step, at_ns: now, cause, to: SwitchTo::Rebuilt, revision: self.keeper.resource().revision, changed: false, moved_units: 0, devices });
            return Ok(false);
        }
        let partitioned = Partitioned { plan, ..self.prepared.partitioned.clone() };
        let checkpoint_on = partitioned.plan.parts.iter().map(|p| p.checkpoint_on.clone()).collect();
        let next = Prepared { partitioned, fallbacks: Vec::new(), single_points: Vec::new(), recovery: self.prepared.recovery, checkpoint_on, suspended: Vec::new(), matcher: None };
        if self.mode == "realtime" {
            self.announce(Pending { step: self.step + self.heal.switch_margin_steps, cause, to: SwitchTo::Rebuilt, next, lost: Vec::new(), decided_ns: now, revision: 0 });
        } else {
            self.install(next, cause, SwitchTo::Rebuilt, now)?;
        }
        Ok(true)
    }

    /// Tells the run that the plan must be made again for a reason the keeper does not see (the flow turned).
    pub fn replan(&mut self, cause: Cause) -> Result<(), SplitError> {
        let now = self.keeper.clock().now_ns();
        self.rebuild(cause, now)
    }

    /// One round: heartbeats, the keeper's look at the time and at `device.yaml`, the handling of what changed,
    /// and one step if every device it needs is there.
    pub fn step(&mut self) -> Result<Progress, SplitError> {
        let now = self.keeper.clock().now_ns();
        let interval = self.heal.heartbeat_interval_ns;
        let switched_before = self.stats.switches.iter().filter(|s| s.changed).count();
        let mut rewrites = std::mem::take(&mut self.queued);
        let ids: Vec<String> = self.up.iter().filter(|(_, &up)| up).map(|(id, _)| id.clone()).collect();
        let running: Vec<String> = ids.into_iter().filter(|id| !self.emptied.contains(id)).collect();
        // (a message of the last step is a sign of life, whatever has become of its sender)
        let last = self.ran.take().filter(|_| self.heal.messages_count).map(|ran| ran.difference(&self.quiet).cloned().collect());
        if self.heal.messages_count {
            self.ran = Some(running.iter().cloned().collect());
            self.quiet.clear();
        }
        for id in last.unwrap_or(running) {
            if self.held.get(&id).is_some_and(|&until| now < until) {
                continue;
            }
            let due = self.beat_ns.get(&id).is_none_or(|&t| now >= t + interval);
            if due {
                self.beat_ns.insert(id.clone(), now);
                rewrites.extend(self.keeper.heartbeat(&id, &Heartbeat::default())?);
            }
        }
        rewrites.extend(self.keeper.tick()?);
        self.stats.note_losses(&rewrites, &mut self.stopped, self.step);
        // once its loss was noticed a device is like any other that is gone or comes back
        let there: std::collections::BTreeSet<&String> = self.keeper.resource().devices.iter().filter(|d| d.observed.alive).map(|d| &d.id).collect();
        self.emptied.retain(|d| there.contains(d));
        // a device the map lists for the first time is there, like the devices listed at the start (`lose` takes
        // one away)
        for d in &self.keeper.resource().devices {
            self.up.entry(d.id.clone()).or_insert(true);
        }
        self.handle(&rewrites)?;
        self.stats.bad_device_maps = self.keeper.bad_device_maps();
        while self.handled < self.keeper.reports().len() {
            let mut r = self.keeper.reports()[self.handled].clone();
            r.step = self.step;
            self.stats.warnings.push(r);
            self.handled += 1;
        }
        // an announced switch whose step has come. At a switch every device hands over the state of its part; one that has
        // none any more cannot, so the switch waits until its loss is noticed and answered
        if self.emptied.is_empty() && self.pending.as_ref().is_some_and(|p| p.step <= self.step) {
            let p = self.pending.take().expect("checked");
            for (units, part) in &p.lost {
                self.reconstruct(units, *part);
            }
            // the plan is made again after a fallback plan, and if the devices changed since (one is back)
            let again = p.to == SwitchTo::Fallback || p.revision != self.keeper.resource().revision;
            self.install(p.next, p.cause.clone(), p.to, p.decided_ns)?;
            if again {
                self.rebuild(p.cause, p.decided_ns)?;
            }
        }
        if self.stats.switches.iter().filter(|s| s.changed).count() > switched_before {
            return Ok(Progress::Switched(self.step));
        }
        // (the last step ends when what was sent again has arrived)
        if self.to_wait_ns > 0 {
            self.busy_until_ns = now + std::mem::take(&mut self.to_wait_ns);
        }
        if now < self.busy_until_ns {
            return Ok(Progress::Waiting);
        }
        // the synchronous mode waits for every device of the plan; the realtime mode goes on with the last values
        // (a suspended unit has no device to wait for)
        let missing = self.frozen.iter().zip(&self.owner).any(|(&f, o)| f && !o.is_empty());
        let goes_on = self.stepper.goes_on_without_all();
        // (nor is a device waited for that is known to be gone and that nobody replaces)
        let waits = missing && self.frozen.iter().zip(&self.owner).any(|(&f, o)| f && !o.is_empty() && !self.without.contains(o));
        let waits = waits && !goes_on || self.stepper.needs_global() && self.global_down();
        if waits && self.mode != "realtime" {
            return Ok(Progress::Waiting);
        }
        let missing = missing || (goes_on && self.global_down());
        // without all parts and the global component there is no correction
        let without_global = (goes_on && missing && self.plan().global.is_some()).then(|| {
            let mut plan = self.plan().clone();
            plan.global = None;
            plan
        });
        if without_global.is_some() {
            self.open_degraded("no_global", Vec::new());
        }
        let s = self.step;
        // saves and sums are taken of the state before the step
        if self.prepared.recovery == Recovery::Rollback && !self.stepper.stateless() && s % self.heal.checkpoint_interval.max(1) == 0 && !missing && self.saved.0 != s {
            self.save(s);
            self.stats.checkpoints.push(s);
            let sent = self.plan().checkpoint.as_ref().map_or(0, |c| c.bytes_per_checkpoint);
            self.stats.checkpoint_bytes.push(sent);
        }
        if s % self.heal.summary_interval.max(1) == 0 && !missing {
            self.sums = self.part_sums();
        }
        let w = self.stepper.width();
        let inputs = match self.record.inputs_of(s) {
            Some(recorded) => recorded,
            None => self.inputs.as_mut().map(|f| f(s)).unwrap_or_default(),
        };
        let mut before = self.state.clone();
        for &(u, v) in inputs.iter().filter(|_| !self.stepper.take_inputs(&inputs)) {
            if u < self.stepper.units() {
                before[u * w] = self.stepper.plus(before[u * w], v);
            }
        }
        // (in a step after a flow turned round the parts exchange the other way, which the plan has prepared)
        let forward = if self.mode != "realtime" && self.stepper.other_way(s, &before, &self.table) {
            let both = self.plan().exchange_table_both_ways(&self.prepared.partitioned.demand)?;
            Some(std::mem::replace(&mut self.table, both))
        } else {
            None
        };
        let (missed, arrived) = self.send_messages(s)?;
        // (without every part's sum there is no correction)
        let without_global = match without_global {
            None if !self.send_sums(s, missing)? => Some(PartitionPlan { global: None, ..self.plan().clone() }),
            given => given,
        };
        let mut arrivals = Vec::new();
        let mut realtime = None;
        let mut own = None;
        if self.mode == "realtime" {
            if self.plan().global.is_some() && self.global_down() {
                self.open_degraded("no_global", Vec::new());
            }
            let (stands, sends) = (self.stands(), self.sends());
            let around = Around { plan: self.plan(), table: &self.table, stands: &stands, sends: &sends, ways: &self.delay, global_ways: &self.summary_delay, global_there: self.plan().global.is_some() && !self.global_down() };
            own = self.stepper.step_own(s, &before, &around).transpose()?;
        }
        if self.mode == "realtime" && own.is_none() {
            // a lost message, and one from a device that is down or out of reach, never arrives; the others after their way's delay
            let sends = self.sends();
            arrivals = (0..self.table.flows.len())
                .map(|i| {
                    let up = sends.get(self.table.flows[i].from).copied().unwrap_or(false);
                    (up && !missed.contains(&i)).then(|| arrives(self.delay[i], s))
                })
                .collect();
            let answers = self.plan().global.is_some() && !self.global_down();
            let summary = |part: usize, way: crate::realtime_run::SummaryWay, sent: u64| {
                let ways = self.summary_delay.get(part).filter(|_| answers && sends.get(part).copied().unwrap_or(false))?;
                Some(arrives(ways[usize::from(way == crate::realtime_run::SummaryWay::Down)], sent))
            };
            let now = &self.prepared.partitioned;
            let ordered: Option<Vec<Option<u64>>> = self.by.as_ref().map(|(_, of)| of.iter().map(|&i| arrivals[i]).collect());
            let (table, arrivals) = match (&self.by, &ordered) {
                (Some((table, _)), Some(ordered)) => (table, ordered),
                _ => (&self.table, &arrivals),
            };
            realtime = self.stepper.step_realtime_plan(s, &before, self.flight.take(), table, arrivals, &now.plan, &now.demand, &summary).transpose()?;
        }
        self.count_late(s, &arrivals, own.as_ref().map(|o| &o.older[..]));
        if self.heal.messages_count && self.mode == "realtime" {
            self.quiet = self.unheard(s, &missed, own.as_ref().map(|o| &o.heard));
        }
        if realtime.is_none() {
            // (what is computed does not depend on them)
            arrivals.clear();
        }
        let has_own = own.as_ref().map(|o| o.corrected);
        let (mut after, other_way) = match (realtime, own) {
            (_, Some(own)) => {
                arrivals = own.used;
                (own.after, false)
            }
            (Some((after, flight)), None) => {
                self.flight = Some(flight);
                (after, false)
            }
            (None, None) if self.losing() && self.stepper.delivers() => (self.step_over_losses(s)?, false),
            (None, None) => self.stepper.step_plan(s, &before, arrived.as_ref().unwrap_or(&self.table), without_global.as_ref().unwrap_or(&self.prepared.partitioned.plan), &self.prepared.partitioned.demand)?,
        };
        let other_way = other_way || forward.is_some();
        if other_way && !self.other_way {
            self.stats.direction_switches.push(s);
        }
        self.other_way = other_way;
        for (u, &frozen) in self.frozen.iter().enumerate() {
            if frozen {
                after[u * w..(u + 1) * w].copy_from_slice(&self.state[u * w..(u + 1) * w]);
            }
        }
        for &(_, u, fault) in self.faults.iter().filter(|f| f.0 == s) {
            after[u * w] = match fault {
                Fault::Add(amount) => self.stepper.plus(after[u * w], amount),
                Fault::FlipBit(bit) => self.stepper.flip(after[u * w], bit),
            };
        }
        let frozen: Vec<usize> = (0..self.frozen.len()).filter(|&u| self.frozen[u]).collect();
        let arrivals = match &self.by {
            Some((_, of)) if !arrivals.is_empty() && has_own.is_none() => of.iter().map(|&i| arrivals[i]).collect(),
            _ => arrivals,
        };
        let mut now = StepRecord { arrivals, ..StepRecord::of(s, &inputs, &frozen, &before, &after, self.by.as_ref().map_or(&self.table, |b| &b.0), w, self.keeper.clock().now_ns()) };
        if has_own.is_some() {
            // (its messages follow from the inputs and from which were used)
            now.messages.clear();
        }
        if self.hashes_only {
            (now.inputs, now.arrivals) = Default::default();
        } else if self.mode != "realtime" {
            now.fluxes = self.stepper.sent_fluxes(&before, &self.table)?;
        }
        self.record.push(now);
        self.state = after;
        if !self.stepper.stateless() {
            let sends = self.sends();
            for i in 0..self.table.flows.len() {
                let f = &self.table.flows[i];
                if s % f.period_steps.max(1) == f.phase_steps && sends.get(f.from).copied().unwrap_or(false) && (self.mode != "realtime" || !missed.contains(&i)) {
                    let (between, units) = ((f.from, f.to), f.units.clone());
                    self.inbox.insert(between, (s, units, self.rows_of(i, &before)));
                }
            }
            if !self.from_global.is_empty() && !self.global_down() {
                self.from_global.iter_mut().for_each(|(u, row)| row.copy_from_slice(&before[*u * w..(*u + 1) * w]));
            }
        }
        if let Some(forward) = forward {
            self.table = forward;
        }
        let corrected = self.plan().global.is_some() && without_global.is_none() && has_own.unwrap_or_else(|| self.stepper.corrected(s));
        if goes_on {
            // an iteration: what its check exchanged is counted by `count_check`
            self.sent_under.last_mut().expect("there is always one").corrections += u64::from(corrected);
        } else {
            self.count_exchanges(s, corrected);
        }
        self.sent_under.last_mut().expect("there is always one").steps += 1;
        self.step = s + 1;
        self.stats.steps = self.step;
        self.stats.steps_computed += 1;
        Ok(Progress::Computed(s))
    }

    /// Per part: its device is away, or back without the values to go on with, and it is not computed.
    fn stands(&self) -> Vec<bool> {
        let mut stands = vec![false; self.plan().parts.len()];
        for (&p, _) in self.table.part.iter().zip(&self.frozen).filter(|x| *x.1) {
            if let Some(s) = stands.get_mut(p) {
                *s = true;
            }
        }
        stands
    }

    /// Per part: what it sends goes out. A device that is back but has nothing to go on with has nothing to send.
    fn sends(&self) -> Vec<bool> {
        let there = |d: &String| self.up.get(d).copied().unwrap_or(false) && !self.cut_off.contains(d);
        self.plan().parts.iter().zip(self.stands()).map(|(p, stands)| !stands && there(&p.device)).collect()
    }

    /// The devices that run and of which nothing of step `s` arrives: all their messages are lost (`missed`: the flows of the table; `own`:
    /// what the computation says of its own), or, where they had none to send, their heartbeat.
    fn unheard(&self, s: u64, missed: &[usize], own: Option<&BTreeMap<String, bool>>) -> std::collections::BTreeSet<String> {
        let mut heard: BTreeMap<&str, bool> = BTreeMap::new();
        let plan = self.plan();
        if let Some(own) = own {
            heard.extend(own.iter().map(|(d, &h)| (d.as_str(), h)));
        } else {
            let sends = self.sends();
            for (i, f) in self.table.flows.iter().enumerate().filter(|(_, f)| s % f.period_steps.max(1) == f.phase_steps) {
                // (the units of a global component of the graph are on no part)
                let Some(p) = plan.parts.get(f.from).filter(|_| sends[f.from]) else { continue };
                *heard.entry(p.device.as_str()).or_default() |= !missed.contains(&i);
            }
            if let Some(g) = plan.global.as_ref().filter(|_| !self.global_down() && self.stepper.corrects(s)) {
                // (the sums and their corrections all arrive in this simulation)
                heard.extend(plan.parts.iter().zip(sends).filter(|(p, sends)| *sends && p.device != g.device).map(|(p, _)| (p.device.as_str(), true)));
                heard.insert(&g.device, true);
            }
        }
        let alone = |id: &str| {
            let of = id.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3));
            self.drops.network.is_some() || !chance(self.drops.seed ^ of ^ s.wrapping_mul(0xD1B5_4A32_D192_ED03), self.drops.rate)
        };
        self.up.iter().filter(|(id, &up)| up && !heard.get(id.as_str()).copied().unwrap_or_else(|| alone(id))).map(|(id, _)| id.clone()).collect()
    }

    /// Counts which parts are behind at step `s`. `arrivals`: the step at which each flow's message of this step arrives;
    /// empty where every message that is sent is there in time. `known`: the parts on older values, where the computation says it.
    fn count_late(&mut self, s: u64, arrivals: &[Option<u64>], known: Option<&[bool]>) {
        let np = self.plan().parts.len();
        let stands = self.stands();
        let mut older = known.map_or(vec![false; np], <[bool]>::to_vec);
        for (i, f) in self.table.flows.iter().enumerate().filter(|(_, f)| known.is_none() && s % f.period_steps.max(1) == f.phase_steps && f.to < np) {
            older[f.to] |= match arrivals.get(i) {
                Some(at) => at.is_none_or(|a| a > s),
                None => stands.get(f.from).copied().unwrap_or(false),
            };
        }
        let now = self.sent_under.last_mut().expect("there is always one");
        now.late.resize(np, (0, 0));
        for ((late, stands), older) in now.late.iter_mut().zip(stands).zip(older) {
            late.0 += u64::from(stands);
            late.1 += u64::from(older && !stands);
        }
    }

    /// The statistics per plan that ran: who was behind, and what was exchanged.
    fn per_plan(&self) -> (Vec<LateSteps>, Vec<Exchanged>) {
        let (mut late, mut exchanged) = (Vec::new(), Vec::new());
        for (number, under) in self.sent_under.iter().enumerate().filter(|(_, x)| x.steps > 0 || !x.exchanges.is_empty()) {
            let running = &self.prepared.partitioned;
            let (plan, table, demand) = under.ended.as_ref().map_or((&running.plan, &self.table, &running.demand), |e| (&e.0, &e.1, &e.2));
            for (p, &(not_computed, on_older_values)) in under.late.iter().enumerate() {
                if self.mode == "realtime" || not_computed + on_older_values > 0 {
                    late.push(LateSteps { plan: number, plan_from_step: under.from_step, part: plan.parts[p].id, device: plan.parts[p].device.clone(), not_computed, on_older_values });
                }
            }
            let sent = under.exchanges.iter().copied().chain(std::iter::repeat(0));
            for ((interface, from, to, bytes, _), exchanges) in plan.expected_exchange(demand, table, 1).into_iter().zip(sent) {
                exchanged.push(Exchanged { plan: number, plan_from_step: under.from_step, interface, from, to, exchanges, bytes: bytes * exchanges });
            }
        }
        (late, exchanged)
    }

    /// Counts the exchanges of step `s`: every flow that is due and whose sender is there.
    fn count_exchanges(&mut self, s: u64, with_global: bool) {
        let plan = &self.prepared.partitioned.plan;
        let sends = self.sends();
        let now = self.sent_under.last_mut().expect("there is always one");
        now.exchanges.resize(self.table.flows.len(), 0);
        for (n, f) in now.exchanges.iter_mut().zip(&self.table.flows) {
            // (to a device that is known to be gone nothing is sent)
            let heard = self.without.is_empty() || plan.parts.get(f.to).is_none_or(|p| !self.without.contains(&p.device));
            if s % f.period_steps.max(1) == f.phase_steps && heard && sends.get(f.from).copied().unwrap_or(false) {
                *n += match plan.interfaces.get(f.interface).map(|i| i.exchange.per_step) {
                    Some(crate::plan::PerStep::Times(k)) => u64::from(k),
                    _ => 1,
                };
            }
        }
        now.summaries += u64::from(with_global);
    }

    /// Counts what one check of an iterative solve exchanges: the interfaces' values and, if every part and the
    /// global component are there, the sums.
    pub fn count_check(&mut self) {
        // the first check sends its sums as well (they hold the residual), though no correction follows it
        let with_global = self.plan().global.is_some() && self.complete() && self.stepper.corrects(self.step.max(1));
        self.count_exchanges(self.step, with_global);
    }

    /// [`RunStats::traffic`] so far. `solves`: for an iterative solve, how many (one solve is one step of the
    /// problem, whatever its iterations).
    pub fn traffic(&self, solves: Option<u64>) -> Option<crate::plan::Traffic> {
        use crate::rational::Rational;
        let running = (self.prepared.partitioned.plan.clone(), self.table.clone(), self.prepared.partitioned.demand.clone());
        let steps = solves.unwrap_or(self.sent_under.iter().map(|x| x.steps).sum());
        let mut out: Option<crate::plan::Traffic> = None;
        for part in &self.sent_under {
            let (plan, table, demand) = part.ended.as_ref().unwrap_or(&running);
            let measured: Vec<crate::exec::Measured> = plan
                .expected_exchange(demand, table, 1)
                .into_iter()
                .zip(part.exchanges.iter().copied().chain(std::iter::repeat(0)))
                .map(|((interface, from, to, bytes, _), n)| crate::exec::Measured { interface, from, to, bytes_per_exchange: bytes, values_per_exchange: 0, exchanges: n, period_steps: 1, bytes: bytes * n })
                .collect();
            let np = plan.parts.len() as u64;
            let iterated = solves.is_some();
            let counts = crate::traffic::RunCounts { steps, measured: &measured, summaries: if iterated { part.summaries * np } else { 0 }, corrections: if iterated { part.corrections * np } else { 0 } };
            let mut t = crate::traffic::measured_traffic_at(plan, &counts, crate::traffic::step_rate(demand)).ok()?;
            if !iterated && part.summaries > 0 {
                // a global component of the graph: the plan's figure per second, for the share of the steps it was there
                let share = Rational::new(part.summaries as u128, steps as u128)?;
                t.total.summary = plan.traffic.total.summary.checked_mul(share)?;
                for ((_, row), (_, planned)) in t.networks.iter_mut().zip(&plan.traffic.networks) {
                    row.summary = planned.summary.checked_mul(share)?;
                }
            }
            out = Some(match out {
                None => t,
                Some(sum) => sum.plus(&t)?,
            });
        }
        out
    }

    /// Sends the interface messages of step `s`, of which some get lost ([`Drops`]), and tells the keeper of every one. In the synchronous mode a lost
    /// one is sent again until it is there, and the second result is the table of what arrived, with which the step is computed (`None`: nothing gets
    /// lost). In the realtime mode it is sent once; the first result holds the flows whose message was lost.
    fn send_messages(&mut self, s: u64) -> Result<(Vec<usize>, Option<ExchangeTable>), SplitError> {
        let losing = self.losing();
        if losing && self.mode != "realtime" && self.stepper.delivers() {
            // (its own messages are lost where it sends them)
            return Ok((Vec::new(), None));
        }
        // (without losses there is something to count only while a network is weaker than it was declared, or missed messages)
        if !losing && !self.keeper.counts_deliveries() {
            return Ok((Vec::new(), None));
        }
        let (realtime, sends) = (self.mode == "realtime", self.sends());
        let due: Vec<(usize, usize)> = self.table.flows.iter().enumerate().filter(|(_, f)| s % f.period_steps.max(1) == f.phase_steps).map(|(k, f)| (k, f.interface)).collect();
        // (the messages of a step are under way at the same time)
        let mut longest = 0;
        let mut missed = Vec::new();
        let mut there: Vec<bool> = self.table.flows.iter().map(|f| s % f.period_steps.max(1) != f.phase_steps).collect();
        for (flow, i) in due {
            let networks = self.plan().interfaces.get(i).map(|x| x.networks.clone()).unwrap_or_default();
            let can_be_lost = losing && self.drops.network.as_ref().is_none_or(|n| networks.contains(n));
            if !can_be_lost && !sends.get(self.table.flows[flow].from).copied().unwrap_or(false) {
                there[flow] = true;
                continue;
            }
            let mut attempts = 0u64;
            while !there[flow] {
                let lost = can_be_lost && self.is_lost(i);
                there[flow] = !lost;
                attempts += 1;
                for n in &networks {
                    if let Some(r) = self.keeper.delivery(n, !lost)? {
                        self.queued.push(r);
                    }
                }
                if can_be_lost {
                    let counted = self.lost_over(i);
                    *(if realtime { &mut counted.2 } else { &mut counted.1 }) += u64::from(lost);
                }
                if lost && realtime {
                    missed.push(flow);
                    break;
                }
                if lost {
                    longest = longest.max(attempts.saturating_mul(self.there_and_back_ns(&networks)));
                }
                if lost && attempts >= MOST_SENDS {
                    let f = &self.table.flows[flow];
                    return Err(SplitError::mode_unsupported("exact", std::format!("the message of step {s} from part {} to part {} did not arrive in {MOST_SENDS} sends; the synchronous mode cannot go on without it", f.from, f.to)));
                }
            }
        }
        self.took_longer(longest);
        let arrived = (losing && !realtime).then(|| ExchangeTable { flows: self.table.flows.iter().zip(&there).filter(|x| *x.1).map(|x| x.0.clone()).collect(), ..self.table.clone() });
        Ok((missed, arrived))
    }

    /// The time from sending a message over `networks` to having its acknowledgement: their latencies, twice.
    fn there_and_back_ns(&self, networks: &[String]) -> u64 {
        let all = self.keeper.resource().networks.iter().filter(|n| networks.contains(&n.id));
        all.map(|n| (2.0 * n.latency_s.to_f64() * crate::clock::NS_PER_S as f64).round() as u64).sum()
    }

    /// The step that is being computed takes `ns` more than without losses.
    fn took_longer(&mut self, ns: u64) {
        self.stats.resend_wait_ns += ns;
        if self.waits {
            self.to_wait_ns += ns;
        }
    }

    /// Whether messages get lost.
    fn losing(&self) -> bool {
        self.drops.rate > 0.0 || self.drops.every_nth.is_some()
    }

    /// One step of a computation whose devices send their own messages ([`Stepper::step_delivering`]). Each is sent again until it arrives. What gets lost
    /// goes by the two parts and by how many messages the one has sent the other, whatever the order the devices take turns in.
    fn step_over_losses(&mut self, s: u64) -> Result<Vec<f64>, SplitError> {
        use std::sync::{Mutex, PoisonError};
        let now = &self.prepared.partitioned;
        let interface = |a: usize, b: usize| now.plan.interfaces.iter().find(|i| (i.a, i.b) == (a.min(b), a.max(b)));
        // per ordered pair: the sends of earlier steps, and of this one whether each arrived
        let sends: Mutex<BTreeMap<(usize, usize), (u64, Vec<bool>)>> = Mutex::new(self.sent_by_parts.iter().map(|(&k, &n)| (k, (n, Vec::new()))).collect());
        let drops = &self.drops;
        let deliver = |from: usize, to: usize, _number: u64| -> Result<bool, SplitError> {
            let can_be_lost = interface(from, to).is_some_and(|i| drops.network.as_ref().is_none_or(|n| i.networks.contains(n)));
            let mut all = sends.lock().unwrap_or_else(PoisonError::into_inner);
            let (before, of_step) = all.entry((from, to)).or_default();
            for _ in 0..MOST_SENDS {
                let k = *before + of_step.len() as u64 + 1;
                let of = ((from as u64) << 32 | to as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let lost = can_be_lost && (drops.every_nth.is_some_and(|n| n > 0 && k % n == 0) || chance(drops.seed ^ of ^ k.wrapping_mul(0xD1B5_4A32_D192_ED03), drops.rate));
                of_step.push(!lost);
                if !lost {
                    return Ok(true);
                }
            }
            Err(SplitError::mode_unsupported("exact", std::format!("a message of step {s} from part {from} to part {to} did not arrive in {MOST_SENDS} sends; the synchronous mode cannot go on without it")))
        };
        let after = self.stepper.step_delivering(s, &now.plan, &now.demand, &self.table, &deliver).unwrap_or_else(|| Err(SplitError::mode_unsupported("exact", "the computation has no run over lost messages")))?;
        let told: Vec<(Option<usize>, Vec<String>, Vec<bool>)> = sends.into_inner().unwrap_or_else(PoisonError::into_inner).into_iter().map(|((from, to), (before, of_step))| {
            self.sent_by_parts.insert((from, to), before + of_step.len() as u64);
            interface(from, to).map_or((None, Vec::new(), Vec::new()), |i| (Some(i.id), i.networks.clone(), of_step))
        }).collect();
        // (a pair's messages follow each other, those of several pairs are under way at the same time: at least this long)
        let longest = told.iter().map(|(_, networks, arrived)| arrived.iter().filter(|x| !**x).count() as u64 * self.there_and_back_ns(networks)).max();
        self.took_longer(longest.unwrap_or(0));
        for (i, networks, arrived) in told {
            for &there in &arrived {
                for n in &networks {
                    let change = self.keeper.delivery(n, there)?;
                    self.queued.extend(change);
                }
            }
            if let Some(i) = i.filter(|_| !arrived.is_empty()) {
                self.lost_over(i).1 += arrived.iter().filter(|x| !**x).count() as u64;
            }
        }
        Ok(after)
    }

    /// The counts of interface `i`: sent again, missed.
    fn lost_over(&mut self, i: usize) -> &mut (usize, u64, u64) {
        let all = &mut self.stats.interfaces;
        if !all.iter().any(|x| x.0 == i) {
            all.push((i, 0, 0));
            all.sort();
        }
        all.iter_mut().find(|x| x.0 == i).expect("just added")
    }

    /// Synchronous mode: the sums of step `s` go to the global component and its corrections back, over networks that lose messages. A lost one is sent
    /// again until it is there. Whether all arrived.
    fn send_sums(&mut self, s: u64, missing: bool) -> Result<bool, SplitError> {
        let losing = self.losing();
        let Some(g) = self.plan().global.clone().filter(|_| losing && !missing && self.mode != "realtime" && self.stepper.corrects(s)) else { return Ok(true) };
        let mut all = true;
        // (the sums of all parts at the same time, then the corrections)
        let mut longest = [0; 2];
        let graph = self.keeper.resource().graph();
        let ways = crate::commands::Ways::of(self.plan(), &graph);
        // (a part on the global component's device sends nothing)
        let paths: Vec<(usize, Vec<String>)> = self.plan().parts.iter().enumerate().map(|(p, x)| (p, ways.networks(&x.device, &g.device))).collect();
        for (p, networks) in paths.iter().filter(|x| !x.1.is_empty()) {
            let p = *p;
            if self.drops.network.as_ref().is_some_and(|n| !networks.contains(n)) {
                continue;
            }
            for (way, name) in ["sum", "correction"].into_iter().enumerate() {
                let (mut there, mut attempts) = (false, 0);
                while !there {
                    // (numbered from the end, apart from the interfaces)
                    there = !self.is_lost(usize::MAX - 2 * p - way);
                    attempts += 1;
                    for n in networks {
                        let change = self.keeper.delivery(n, there)?;
                        self.queued.extend(change);
                    }
                    self.stats.sums_resent += u64::from(!there);
                    if !there && attempts >= MOST_SENDS {
                        return Err(SplitError::mode_unsupported("exact", std::format!("the {name} of step {s} of part {p} did not arrive in {MOST_SENDS} sends; the synchronous mode cannot go on without it")));
                    }
                }
                longest[way] = longest[way].max((attempts - 1) * self.there_and_back_ns(networks));
                all &= there;
            }
        }
        self.took_longer(longest[0] + longest[1]);
        Ok(all)
    }

    /// Whether the next message over interface `i` is lost.
    fn is_lost(&mut self, i: usize) -> bool {
        let k = self.sent.entry(i).or_insert(0);
        *k += 1;
        // of the seed, the interface and the message's number
        self.drops.every_nth.is_some_and(|n| n > 0 && *k % n == 0) || chance(self.drops.seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k.wrapping_mul(0xD1B5_4A32_D192_ED03), self.drops.rate)
    }

    /// Per flow of the table, and per part to and from the global component: the delay of the way and the sender's computation
    /// time, in steps, as in the run without self-healing (0 where the step's length is not known or there is no way).
    fn delays(&self) -> (Vec<Way>, Vec<[Way; 2]>) {
        use crate::rational::Rational;
        let none = (Rational::ZERO, Rational::ZERO);
        let (plan, demand) = (self.plan(), &self.prepared.partitioned.demand);
        // (units that only count their steps: the step is the one of the plan's figures)
        let dt = self.stepper.step_seconds().or_else(|| Rational::ONE.checked_div(crate::traffic::step_rate(demand)));
        let Some(dt) = dt.filter(|_| self.mode == "realtime") else {
            return (vec![none; self.table.flows.len()], vec![[none; 2]; plan.parts.len()]);
        };
        let graph = self.keeper.resource().graph();
        let ways = crate::commands::Ways::of(plan, &graph);
        let more = self.message_delay_s.checked_div(dt).unwrap_or(Rational::ZERO);
        let way = |from: &str, to: &str, work: u64| {
            let (delay, compute) = ways.message(from, to, work, dt).unwrap_or(none);
            if from == to { (delay, compute) } else { (delay.checked_add(more).unwrap_or(delay), compute) }
        };
        let flows = self.table.flows.iter().map(|f| (&plan.parts[f.from], &plan.parts[f.to])).map(|(a, b)| way(&a.device, &b.device, a.compute)).collect();
        let sums = plan.global.iter().flat_map(|g| plan.parts.iter().map(|p| [way(&p.device, &g.device, p.compute), way(&g.device, &p.device, 0)])).collect();
        (flows, sums)
    }

    /// Ends the run and returns what it reports, with the record.
    /// A realtime run that ends between the loss of a device and the switch to another plan says so: the units of that
    /// device have old values.
    pub fn finish(mut self) -> (RunStats, Record, Vec<f64>) {
        for (device, from) in std::mem::take(&mut self.standing) {
            let units: Vec<u64> = (0..self.owner.len()).filter(|&u| self.frozen[u] && self.owner[u] == device).map(|u| u as u64).collect();
            if from < self.step && !units.is_empty() {
                let part = self.plan().parts.iter().find(|p| p.device == device).map_or("the global component".to_string(), |p| std::format!("part {}", p.id));
                self.report("W_DEGRADED", std::format!("the run ended before the loss of device {device} was answered: {part} reached step {from}, and the values of its {} units are old", units.len()));
                self.stats.degraded.push(Degraded { from_step: from, until_step: None, reason: "ended_before_switch".to_string(), units });
            }
        }
        (self.stats.late_steps, self.stats.exchanged) = self.per_plan();
        self.stats.strangers = self.keeper.strangers().iter().map(|(id, n)| (id.clone(), *n)).collect();
        self.stats.traffic = self.traffic(self.stepper.goes_on_without_all().then_some(1));
        (self.stats, self.record, self.state)
    }
}
