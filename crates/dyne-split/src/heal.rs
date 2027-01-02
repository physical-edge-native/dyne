//! Self-healing: what is prepared when a model is split, and what a run reports about it (issue #561).
//!
//! When a model is split over the devices at hand, Dyne also prepares for losing any one of them:
//!
//! - a **fallback plan** per device: the ordinary partition plan for the devices that remain, written beside the
//!   plan as `fallback/without-<device>.json` and named in the plan's `fallbacks`
//!   ([`partition_with_fallbacks`], [`prepare_with`]). A device whose loss leaves no valid plan is a single point of failure: an
//!   error (`E_NO_FALLBACK`) unless [`HealSettings::allow_no_fallback`] is set, and then recorded;
//! - for every part, the devices that keep copies of its state ([`Prepared::checkpoint_on`]), when the state
//!   is restored by going back to a saved step ([`Recovery::Rollback`]).
//!
//! While a plan runs, the runtime (`heal_run`) watches heartbeats and `device.yaml`, rewrites
//! `resource.yaml`, switches plans at one step number on every device and restores lost state. What happened is
//! reported as [`RunStats`].
//!
//! The settings and their defaults are in [`HealSettings`]. All of them are provisional values that a caller can
//! change.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::clock::{NS_PER_MS, NS_PER_S};
use crate::device_map::DeviceMapInput;
use crate::error::{ErrorCode, SplitError};
use crate::plan::{Decision, Partitioned};
use crate::rational::Rational;
use crate::resource::Resource;

/// How the state of a lost device is restored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recovery {
    /// Every device saves its state on other devices at regular steps; after a failure all devices go back to the
    /// last step everyone has a copy of, and run again from there. In the synchronous mode (`exact`) the final result equals the
    /// run without the failure bit for bit.
    Rollback,
    /// Nothing goes back: the lost values are made up from the neighbours' interface values and the last sum the
    /// lost part reported. Approximate, and reported as such.
    Reconstruct,
    /// Nothing is saved. Fallback plans are still made; after a failure the run starts again from the initial
    /// state.
    None,
}

impl Recovery {
    pub fn name(self) -> &'static str {
        match self {
            Recovery::Rollback => "rollback",
            Recovery::Reconstruct => "reconstruct",
            Recovery::None => "none",
        }
    }

    pub fn from_name(s: &str) -> Option<Recovery> {
        [Recovery::Rollback, Recovery::Reconstruct, Recovery::None].into_iter().find(|r| r.name() == s)
    }

    /// The default of a mode: `rollback` in the synchronous mode, `reconstruct` in the realtime mode.
    pub fn default_of(mode: &str) -> Recovery {
        if mode == "realtime" {
            Recovery::Reconstruct
        } else {
            Recovery::Rollback
        }
    }
}

/// The settings of self-healing. `Default` gives the defaults named on each item.
#[derive(Clone, Debug, PartialEq)]
pub struct HealSettings {
    /// `None`: the mode's default ([`Recovery::default_of`]).
    pub recovery: Option<Recovery>,
    /// Every this many steps each device saves its whole state on other devices. Default 100.
    pub checkpoint_interval: u64,
    /// On how many other devices a device saves its state. Default 1.
    pub replicas: usize,
    /// The part of a unit's memory that is state to save, as a fraction. Default all of it. In training the
    /// gradients are not state: of a parameter, its gradient and `s` numbers of the optimizer, `(1 + s) / (2 + s)`
    /// is saved. That is taken of all a unit holds, so it is an upper bound (the values kept for the backward pass
    /// are in it). Set by [`partition_with_fallbacks`] ([`HealSettings::for_split`]).
    pub saved_share: (u64, u64),
    /// Every this many steps each part sends the sum of its values to the devices that keep its copies (used by
    /// [`Recovery::Reconstruct`]). Default 10.
    pub summary_interval: u64,
    /// Realtime mode: the device that notices a failure at step `s` announces the switch for step `s` plus this
    /// many steps. Default 3.
    pub switch_margin_steps: u64,
    /// The time between two heartbeats of a device. Default 100 ms.
    pub heartbeat_interval_ns: u64,
    /// A device is taken as lost when nothing was heard from it for longer than this. `None`: three heartbeat
    /// intervals.
    pub heartbeat_timeout_ns: Option<u64>,
    /// Every message a device sends counts as its heartbeat ([`HealSettings::count_messages`]), in place of heartbeats every
    /// [`HealSettings::heartbeat_interval_ns`].
    pub messages_count: bool,
    /// The time between two readings of `device.yaml`. Default 1 s.
    pub poll_interval_ns: u64,
    /// A device that is observed this far (in metres) or farther from its recorded position, or in another zone,
    /// has moved. Default 1.
    pub move_threshold_m: f64,
    /// This many messages in a row that did not arrive on one network lower its observed strength. Default 10.
    pub undelivered_limit: u64,
    /// The mean direction of a flow has turned when it is this many degrees or more from the direction at the time
    /// of the split. Default 45.
    pub flow_turn_degrees: f64,
    /// The split is made again when the flow stayed turned for this many steps in a row. Default 100.
    pub flow_turn_steps: u64,
    /// Plans for the loss of every device are made beforehand (the default). `false`: the plan for a loss is made when it has happened, where
    /// making one takes long and a loss is rare.
    pub plans_ahead: bool,
    /// Nobody takes over what a lost device computed: its parts wait for it, their neighbours go on with the last values they
    /// got, and the plan stays. No fallback plans are made and nothing is saved.
    pub go_on: bool,
    /// A device without a fallback plan is recorded as a single point of failure in place of `E_NO_FALLBACK`.
    pub allow_no_fallback: bool,
    /// The first split may leave units suspended (no device can take them) in place of the usual error.
    pub allow_suspended: bool,
    /// Keep a copy of the global component on a second device: the one that carries the component in the fallback
    /// plan for the loss of its device ([`place_replica`]). The parts send their summaries to both; when the
    /// component's device is lost, the copy's correction is used from the next step on.
    pub global_replica: bool,
}

impl Default for HealSettings {
    fn default() -> Self {
        HealSettings {
            recovery: None,
            checkpoint_interval: 100,
            replicas: 1,
            saved_share: (1, 1),
            summary_interval: 10,
            switch_margin_steps: 3,
            heartbeat_interval_ns: 100 * NS_PER_MS,
            heartbeat_timeout_ns: None,
            messages_count: false,
            poll_interval_ns: NS_PER_S,
            move_threshold_m: 1.0,
            undelivered_limit: 10,
            flow_turn_degrees: 45.0,
            flow_turn_steps: 100,
            plans_ahead: true,
            go_on: false,
            allow_no_fallback: false,
            allow_suspended: false,
            global_replica: false,
        }
    }
}

impl HealSettings {
    /// [`HealSettings::for_split`] for a given input. An inference has no state: nothing is saved and nothing can be
    /// made up, whatever way of restoring was asked for.
    pub fn for_input(&self, input: &crate::commands::Input, settings: &crate::commands::PartitionSettings) -> Result<HealSettings, SplitError> {
        use crate::commands::Input;
        let mut heal = self.for_split(settings)?;
        if settings.task != "train" && matches!(input, Input::Network { .. } | Input::Onnx { .. } | Input::Operators { .. }) {
            heal.recovery = Some(Recovery::None);
        }
        Ok(heal)
    }

    /// These settings for a split with `settings`: what is state to save depends on the task. Training goes back to
    /// a save or starts again; parameters are not made up from their neighbours (`E_MODE_UNSUPPORTED`).
    pub fn for_split(&self, settings: &crate::commands::PartitionSettings) -> Result<HealSettings, SplitError> {
        let mut heal = self.clone();
        if settings.task == "train" {
            if heal.recovery == Some(Recovery::Reconstruct) {
                return Err(SplitError::mode_unsupported("--recovery reconstruct", "the parameters of a lost part cannot be made up from the values at its interfaces; for --task train use rollback or none"));
            }
            let per_weight = match settings.optimizer.as_str() {
                "momentum" => 1,
                "adam" => 2,
                _ => 0,
            };
            heal.saved_share = (1 + per_weight, 2 + per_weight);
        }
        Ok(heal)
    }

    /// Every message a device sends counts as its heartbeat, and a device of which none came in `steps` steps of `step_ns` is taken as
    /// lost. A device that has nothing to send in a step sends one heartbeat in it. The messages of a step are there when the next one begins.
    pub fn count_messages(&mut self, steps: u64, step_ns: u64) {
        self.messages_count = true;
        self.heartbeat_interval_ns = 0;
        // (a silence longer than this)
        self.heartbeat_timeout_ns = Some(steps.saturating_mul(step_ns).saturating_sub(1));
    }

    /// The silence after which a device is taken as lost.
    pub fn heartbeat_timeout(&self) -> u64 {
        self.heartbeat_timeout_ns.unwrap_or(3 * self.heartbeat_interval_ns)
    }

    /// The way of restoring state in `mode` (`exact` or `realtime`).
    pub fn recovery_in(&self, mode: &str) -> Recovery {
        if self.go_on {
            return Recovery::None;
        }
        self.recovery.unwrap_or_else(|| Recovery::default_of(mode))
    }
}

/// The plan to switch to when one device is lost.
#[derive(Clone, Debug, PartialEq)]
pub struct Fallback {
    /// The device whose loss this plan is for.
    pub failed_device: String,
    /// Where the plan is written, relative to the output directory: `fallback/without-<device>.json`.
    pub path: String,
    /// The ordinary result of splitting over the remaining devices. The tables of its `matching`
    /// per unit and interface are empty, and so are its `resource_yaml` and `supply`: they are those of the device map with the lost device not alive ([`resource_without`]), and a copy per
    /// device would take room that grows with the cube of their number.
    pub partitioned: Partitioned,
    /// Remaining devices the plan does not use because they cannot reach the group of devices it runs on.
    pub unreachable: Vec<String>,
    /// `checkpoint_on[p]` for the fallback plan's own parts (see [`Prepared::checkpoint_on`]).
    pub checkpoint_on: Vec<Vec<String>>,
}

/// A device whose loss leaves no valid plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinglePoint {
    pub device: String,
    /// The code of the error the split without the device stopped with, for example `E_INFEASIBLE_MEMORY`.
    pub code: String,
    pub reason: String,
}

/// A unit no alive, reachable device can take.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Suspended {
    pub unit: u64,
    /// Why: `sensor`, `pinned`, `deadline`, `cloud`, or `tied` (joined to a suspended unit by an edge that must not
    /// be cut).
    pub reason: String,
    pub text: String,
}

/// A split with what self-healing prepares beside it.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    /// The plan to run. Its `fallbacks` name every entry of [`Prepared::fallbacks`].
    pub partitioned: Partitioned,
    /// One per device that has a fallback plan, in the order of the devices' ids.
    pub fallbacks: Vec<Fallback>,
    /// The devices without one (only with [`HealSettings::allow_no_fallback`]), in the order of their ids.
    pub single_points: Vec<SinglePoint>,
    /// The way lost state is restored.
    pub recovery: Recovery,
    /// `checkpoint_on[p]`: the devices that keep copies of part `p`'s state (empty unless the recovery is
    /// `rollback` or `reconstruct`).
    pub checkpoint_on: Vec<Vec<String>>,
    /// Units that are not placed ([`HealSettings::allow_suspended`]).
    pub suspended: Vec<Suspended>,
    /// The matcher's settings the plans were made with, for the plans made while running. `None`: made by
    /// [`prepare_with`] without `suspend`, which does not see them.
    pub matcher: Option<crate::matching::Settings>,
}

/// Why the running plan was replaced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cause {
    /// A device's heartbeats stopped.
    DeviceLost(String),
    /// A lost device's heartbeats returned.
    DeviceReturned(String),
    /// A device was observed in another zone or far from its recorded position.
    DeviceMoved(String),
    /// A network's observed strength changed.
    StrengthChanged(String),
    /// The content of `device.yaml` changed.
    DeviceMapChanged,
    /// A device joined: its first heartbeat after `device.yaml` lists it, or one that carries its declaration.
    DeviceJoined(String),
    /// The mean direction of the flow stayed turned.
    FlowTurned,
}

impl Cause {
    /// A short word for reports: `device_lost`, `device_returned`, `device_moved`, `strength_changed`,
    /// `device_map_changed`, `device_joined`, `flow_turned`.
    pub fn name(&self) -> &'static str {
        match self {
            Cause::DeviceLost(_) => "device_lost",
            Cause::DeviceReturned(_) => "device_returned",
            Cause::DeviceMoved(_) => "device_moved",
            Cause::StrengthChanged(_) => "strength_changed",
            Cause::DeviceMapChanged => "device_map_changed",
            Cause::DeviceJoined(_) => "device_joined",
            Cause::FlowTurned => "flow_turned",
        }
    }

    /// The device or network the cause names, if any.
    pub fn subject(&self) -> Option<&str> {
        match self {
            Cause::DeviceLost(s) | Cause::DeviceReturned(s) | Cause::DeviceMoved(s) | Cause::StrengthChanged(s) | Cause::DeviceJoined(s) => Some(s),
            Cause::DeviceMapChanged | Cause::FlowTurned => None,
        }
    }
}

/// Which plan the run went to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchTo {
    /// The fallback plan prepared for the lost device.
    Fallback,
    /// A plan made again for the devices as they are now.
    Rebuilt,
}

/// One replacement of the running plan, or one decision not to replace it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Switch {
    /// The step every remaining device changed plans at: this step and the later ones are computed under the new
    /// plan.
    pub step: u64,
    /// The time on the runtime's clock when the switch was decided.
    pub at_ns: u64,
    pub cause: Cause,
    pub to: SwitchTo,
    /// The revision of `resource.yaml` the new plan was made for.
    pub revision: u64,
    /// `false`: the plan made again has the same parts and interfaces as the running one, and nothing was switched.
    pub changed: bool,
    /// The number of units whose state moved from one device to another before `step` was computed.
    pub moved_units: u64,
    /// The devices that run the plan from `step` on: each of them switched at this step.
    pub devices: Vec<String>,
}

/// One rewriting of `resource.yaml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rewrite {
    pub revision: u64,
    pub at_ns: u64,
    pub cause: Cause,
}

/// A stretch of steps run with reduced accuracy (`W_DEGRADED`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Degraded {
    /// The first step of the stretch.
    pub from_step: u64,
    /// The first step after it; `None` while it lasts.
    pub until_step: Option<u64>,
    /// `no_global` (the global component's device is lost and the iteration goes on without its correction),
    /// `suspended` (some units are not computed), `reconstructed` (lost state was made up) or `ended_before_switch` (the
    /// run ended before the loss of a device was answered: its units have the values they had at `from_step`).
    pub reason: String,
    /// The suspended units, for `suspended`.
    pub units: Vec<u64>,
}

/// Going back to a saved step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rollback {
    /// The step that was being computed when the loss was noticed.
    pub noticed_at_step: u64,
    /// The saved step every remaining device went back to (0: the initial state).
    pub to_step: u64,
}

/// State that was made up after a loss ([`Recovery::Reconstruct`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reconstructed {
    /// The part of the plan before the loss whose values were made up.
    pub part: usize,
    pub step: u64,
}

/// What a run reports about self-healing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunStats {
    /// The number of steps of the final history (steps run again after going back count once).
    pub steps: u64,
    /// The steps that were computed, counting those run again.
    pub steps_computed: u64,
    pub switches: Vec<Switch>,
    pub rewrites: Vec<Rewrite>,
    pub degraded: Vec<Degraded>,
    pub rollbacks: Vec<Rollback>,
    pub reconstructed: Vec<Reconstructed>,
    /// The steps at which every device's state was saved and acknowledged.
    pub checkpoints: Vec<u64>,
    /// The bytes sent between devices for each of them.
    pub checkpoint_bytes: Vec<u64>,
    /// Readings of `device.yaml` that were not a valid device map; the run went on with the last valid one.
    pub bad_device_maps: u64,
    /// Per interface of the running plan that lost a message at the first try: `(interface, sent again, missed)`.
    /// A message is sent again in the synchronous mode and missed in the realtime mode.
    pub interfaces: Vec<(usize, u64, u64)>,
    /// Synchronous mode: for how long the steps waited for messages that were sent again, in nanoseconds. A lost message is noticed, and sent again, after
    /// the way there and back.
    pub resend_wait_ns: u64,
    /// Synchronous mode: how often a sum for the global component, or a correction from it, was sent again because it was lost.
    pub sums_resent: u64,
    /// The steps from which interfaces exchanged the other way because the flow ran against the direction the
    /// plan was made for. Not new splits: those are the [`Switch`]es with the cause [`Cause::FlowTurned`].
    pub direction_switches: Vec<u64>,
    /// Everything reported while running, in order (`W_DEGRADED`, and `E_BAD_INPUT` as a warning).
    pub warnings: Vec<Report>,
    /// Every time a device was taken as lost, in order.
    pub losses: Vec<Loss>,
    /// Heartbeats that came from devices the device map does not list, per sender. They change nothing.
    pub strangers: Vec<(String, u64)>,
    /// Events of the runtime file that changed nothing, because the run ended before they could.
    pub without_effect: Vec<String>,
    /// What the parts sent in bytes per second, in the plan's classes ([`crate::traffic`]), over all plans that
    /// ran, each weighted by its steps; a step that was computed again counts again. Heartbeats, saved states and
    /// messages sent again (counted in `interfaces`) are not in it. `None` for a run of no steps.
    #[cfg(feature = "std")]
    pub traffic: Option<crate::plan::Traffic>,
    /// Per plan that ran and per part of it, the steps the part was behind. A realtime run lists every part, any other
    /// only those that were. What goes on after a loss without waiting ([`crate::heal_run`]) is late here, too.
    pub late_steps: Vec<LateSteps>,
    /// Per plan that ran and per interface and direction, what the parts exchanged.
    pub exchanged: Vec<Exchanged>,
    /// The number format in which the one device computes that the run is compared with; `None` where the model says it.
    pub single_device_format: Option<String>,
}

/// A device was taken as lost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loss {
    pub device: String,
    /// When it stopped; `None`: it was running, and only nothing was heard from it.
    pub stopped_ns: Option<u64>,
    pub noticed_ns: u64,
    /// The next step to compute when it was noticed.
    pub step: u64,
}

#[cfg(feature = "std")]
impl RunStats {
    /// Keeps the losses among `rewrites`; `stopped`: when the devices stopped whose loss nobody noticed yet.
    pub(crate) fn note_losses(&mut self, rewrites: &[Rewrite], stopped: &mut alloc::collections::BTreeMap<String, u64>, step: u64) {
        for r in rewrites {
            if let Cause::DeviceLost(device) = &r.cause {
                self.losses.push(Loss { device: device.clone(), stopped_ns: stopped.remove(device), noticed_ns: r.at_ns, step });
            }
        }
    }
}

/// How often a part was behind under one plan; a step computed again counts again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LateSteps {
    /// Which plan the part is of: 0 the one the run began with, `k` the `k`-th written to `replans/`.
    pub plan: usize,
    /// The first step under that plan. After a return to an earlier step two plans can have the same.
    pub plan_from_step: u64,
    pub part: usize,
    pub device: String,
    /// Steps at which it was not computed: its device was away, and its values stayed those of the step before.
    pub not_computed: u64,
    /// Steps computed with a neighbour's values that were older than they should be: the message was late, lost or not sent.
    pub on_older_values: u64,
}

/// What went over an interface in one direction under one plan; a step computed again counts again, a lost message counts as
/// sent, and one that was sent again counts once ([`RunStats::interfaces`] has those).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchanged {
    /// As [`LateSteps::plan`].
    pub plan: usize,
    pub plan_from_step: u64,
    pub interface: usize,
    pub from: usize,
    pub to: usize,
    pub exchanges: u64,
    /// Of all of them together.
    pub bytes: u64,
}

/// Something the run tells the outside while it goes on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub step: u64,
    pub at_ns: u64,
    /// `W_DEGRADED`, or the code of an error that did not stop the run (`E_BAD_INPUT` for a `device.yaml` that
    /// could not be read).
    pub code: String,
    pub message: String,
}

/// The file a fallback plan is written to, relative to the output directory. A character of the device's id that
/// is not a letter, a digit, `.`, `_` or `-` is written as `%` and its two hexadecimal digits.
pub fn fallback_path(device: &str) -> String {
    let mut name = String::new();
    for b in device.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-') {
            name.push(b as char);
        } else {
            name.push_str(&alloc::format!("%{b:02x}"));
        }
    }
    alloc::format!("fallback/without-{name}.json")
}

/// The bytes of state of every part: the memory of its units.
fn state_bytes(part: &Partitioned, share: (u64, u64)) -> Vec<u64> {
    let mut out = alloc::vec![0u64; part.plan.parts.len()];
    // suspended units are on no part and hold no state to save
    if let Ok(of) = crate::suspend::part_of_units(&part.plan, part.demand.units.len()) {
        for (u, &p) in of.iter().enumerate() {
            if p < out.len() {
                out[p] = out[p].saturating_add(part.demand.units[u].memory);
            }
        }
        // parameters that several units use are state only when they are trained
        for (bytes, users) in part.demand.shared.iter().filter(|_| part.plan.task == "train").map(|s| (s.bytes, &s.units)) {
            let mut on = alloc::vec![false; out.len()];
            for u in users.iter().flat_map(|&(a, b)| a..=b) {
                if let Some(seen) = on.get_mut(of[u]) {
                    *seen = true;
                }
            }
            for (o, _) in out.iter_mut().zip(on).filter(|x| x.1) {
                *o = o.saturating_add(bytes);
            }
        }
    }
    out.iter().map(|&b| (b as u128 * share.0 as u128).div_ceil(share.1.max(1) as u128) as u64).collect()
}

/// Where the saves are and what they take.
struct Saves {
    /// Per part, the devices that keep a copy.
    on: Vec<Vec<String>>,
    /// `None` when nothing is saved to go back to.
    figures: Option<crate::plan::PlanCheckpoint>,
}

impl Saves {
    fn none(parts: usize) -> Saves {
        Saves { on: alloc::vec![Vec::new(); parts], figures: None }
    }

    /// Writes them into `plan`, which has none yet: a part's memory then includes what its device holds of saves
    /// (REQ-SP-5).
    fn write(&self, plan: &mut crate::plan::PartitionPlan) {
        for (p, on) in plan.parts.iter_mut().zip(&self.on) {
            p.checkpoint_on = on.clone();
            p.saved_states_bytes = self.figures.iter().flat_map(|c| &c.held).find(|h| h.0 == p.device).map_or(0, |h| h.1);
            p.memory_bytes = p.memory_bytes.saturating_add(p.saved_states_bytes);
        }
        plan.checkpoint = self.figures.clone();
    }
}

/// Where every part's state is saved: for the part's device, the alive devices it reaches directly, by the time
/// its state takes to get there and then by id; the first `replicas` of them.
///
/// With `count_memory` (the recovery goes back to saved state), a device also holds its own last save and the
/// saves others send it, and all of that must fit in its share of memory: `E_INFEASIBLE_MEMORY` otherwise.
pub fn checkpoint_devices(part: &Partitioned, resource: &Resource, heal: &HealSettings, memory_share: (u64, u64), count_memory: bool) -> Result<Vec<Vec<String>>, SplitError> {
    Ok(saves_of(part, resource, heal, memory_share, count_memory)?.on)
}

/// Writes into the plan where the saves are and what they take, as a split prepared for the loss of a device does.
pub(crate) fn write_saves(part: &mut Partitioned, resource: &Resource, heal: &HealSettings, memory_share: (u64, u64), count_memory: bool) -> Result<(), SplitError> {
    saves_of(part, resource, heal, memory_share, count_memory)?.write(&mut part.plan);
    Ok(())
}

/// [`checkpoint_devices`] with what the saves take.
fn saves_of(part: &Partitioned, resource: &Resource, heal: &HealSettings, memory_share: (u64, u64), count_memory: bool) -> Result<Saves, SplitError> {
    saves_for(&part.plan, &state_bytes(part, heal.saved_share), resource, heal, memory_share, count_memory)
}

/// Writes into the plan of a converted model, which has no saves in it, where the parts' states are saved and what
/// that takes. `bytes`: the state of every part; 0 for one that waits for a device.
pub(crate) fn write_state_saves(plan: &mut crate::plan::PartitionPlan, bytes: &[u64], resource: &Resource, heal: &HealSettings, memory_share: (u64, u64)) -> Result<(), SplitError> {
    let mut saves = saves_for(plan, bytes, resource, heal, memory_share, true)?;
    saves.on.iter_mut().zip(bytes).filter(|x| *x.1 == 0).for_each(|(on, _)| on.clear());
    saves.write(plan);
    Ok(())
}

/// The same for the states `bytes` of the parts of `plan`.
fn saves_for(plan: &crate::plan::PartitionPlan, bytes: &[u64], resource: &Resource, heal: &HealSettings, memory_share: (u64, u64), count_memory: bool) -> Result<Saves, SplitError> {
    let graph = resource.graph();
    let replicas = heal.replicas;
    let mut out = Vec::new();
    let mut held = alloc::vec![0u64; graph.devices.len()];
    let mut saved = held.clone();
    let mut sent = 0u64;
    for (p, pp) in plan.parts.iter().enumerate() {
        let Some(d) = graph.device(&pp.device) else {
            out.push(Vec::new());
            continue;
        };
        let mut near: Vec<(Rational, usize)> = (0..graph.devices.len())
            .filter(|&x| x != d && graph.devices[x].alive && graph.devices[x].parts && graph.direct(d, x).is_some())
            .filter_map(|x| graph.transfer_s(d, x, bytes[p]).map(|t| (t, x)))
            .collect();
        // the devices are in the order of their ids, so the index breaks ties by id
        near.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        near.truncate(replicas);
        held[d] = held[d].saturating_add(pp.without_saves().memory_bytes);
        if count_memory {
            for x in core::iter::once(d).chain(near.iter().map(|n| n.1)) {
                held[x] = held[x].saturating_add(bytes[p]);
                saved[x] = saved[x].saturating_add(bytes[p]);
            }
            sent = sent.saturating_add(bytes[p].saturating_mul(near.len() as u64));
        }
        out.push(near.iter().map(|&(_, x)| graph.devices[x].id.clone()).collect());
    }
    if count_memory {
        for (d, dev) in graph.devices.iter().enumerate() {
            let limit = (dev.memory_bytes as u128 * memory_share.0 as u128 / memory_share.1.max(1) as u128) as u64;
            if held[d] > limit {
                let saves = saved[d];
                let mut e = SplitError::infeasible_memory(held[d], limit);
                e.message = alloc::format!(
                    "device {} needs {} bytes and {limit} are available: {saves} of them are for saved states (its own part's last state and those of the parts that save on it, --recovery rollback with --replicas {replicas}). Less is needed with a smaller --replicas, or with --recovery reconstruct or none, which save nothing; --set memory_share= says how much of a memory may be used",
                    dev.id, held[d]
                );
                if let crate::error::Json::Object(details) = &mut e.details {
                    details.insert("device".to_string(), crate::error::Json::Str(dev.id.clone()));
                    details.insert("saved_states_bytes".to_string(), crate::error::Json::UInt(saves));
                }
                return Err(e);
            }
        }
    }
    let held: Vec<(String, u64)> = graph.devices.iter().zip(&saved).filter(|x| *x.1 > 0).map(|(d, &b)| (d.id.clone(), b)).collect();
    let figures = (!held.is_empty()).then(|| crate::plan::PlanCheckpoint { interval_steps: heal.checkpoint_interval, bytes_per_checkpoint: sent, held });
    Ok(Saves { on: out, figures })
}

/// What a split needs to leave units out: the whole graph, and the ordinary split of another graph (the graph of
/// the units that stay) over a device map.
pub struct Suspend<'a> {
    pub graph: &'a crate::coupling::CouplingGraph,
    /// The matcher's settings of the split (its mode and deadline say which units no device finishes in time).
    pub matcher: crate::matching::Settings,
    #[allow(clippy::type_complexity)]
    pub split: &'a dyn Fn(&crate::coupling::CouplingGraph, &DeviceMapInput) -> Result<Partitioned, SplitError>,
}

/// Makes up the values of the places of a lost part that nobody holds: Laplace's equation between the `known` ones, and between the values
/// `fixed` outside the domain next to a place. `nb[i]`: the places next to place `i`.
pub(crate) fn fill(x: &mut [f64], known: &[bool], nb: &[Vec<usize>], fixed: &[Vec<f64>]) {
    let (s, c) = known.iter().zip(&*x).filter(|(k, _)| **k).fold((0.0, 0usize), |(s, c), (_, v)| (s + v, c + 1));
    let mean = if c > 0 { s / c as f64 } else { 0.0 };
    x.iter_mut().zip(known).filter(|(_, k)| !**k).for_each(|(x, _)| *x = mean);
    // by sweeps in the order of the places (Gauss-Seidel, forward then backward) until nothing moves by more than one part in 10^13
    let scale = x.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    for _ in 0..200_000 {
        let mut change = 0.0f64;
        for i in (0..x.len()).chain((0..x.len()).rev()) {
            let count = nb[i].len() + fixed[i].len();
            if known[i] || count == 0 {
                continue;
            }
            let sum: f64 = nb[i].iter().map(|&j| x[j]).sum::<f64>() + fixed[i].iter().sum::<f64>();
            let v = sum / count as f64;
            change = change.max((v - x[i]).abs());
            x[i] = v;
        }
        if change <= 1e-13 * scale {
            break;
        }
    }
}

/// Places in words: `place 4`, or `places 0 to 5, 9, 12 to 15`. `places`: in rising order.
pub fn stretches(places: &[u64]) -> String {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &p in places {
        match runs.last_mut() {
            Some(r) if r.1 + 1 == p => r.1 = p,
            _ => runs.push((p, p)),
        }
    }
    let said: Vec<String> = runs.iter().map(|&(a, b)| if a == b { a.to_string() } else { alloc::format!("{a} to {b}") }).collect();
    alloc::format!("{} {}", if places.len() == 1 { "place" } else { "places" }, said.join(", "))
}

/// Where the parts of a converted model go when some have lost their device. Such a part has weights of its own, so it
/// is not split again: it moves as it is. `placed[p]` is the device of part `p` of `plan` now, `None` for one that
/// waits for a device. The result lists every part whose device is not alive (or not listed) and every waiting one,
/// in increasing order, with the device it goes to, or `None` if it has to wait.
///
/// A device takes a part if it is alive, the device map does not say `parts: false`, it has no part and not the global component, computes in the part's number
/// format, has the memory (within `memory_share`) and reaches the devices of all the part's neighbours that have
/// one. A waiting part whose own device (that of `plan`) can take it again gets that one, unless another part has no other
/// and this one has. Then, among such devices, the one with the shortest exchanges is taken, then the first by id. As many
/// parts as possible get a device; if not all can, those with the smaller number go first.
pub fn moves_of_parts(plan: &crate::plan::PartitionPlan, placed: &[Option<String>], resource: &Resource, memory_share: (u64, u64)) -> Vec<(usize, Option<String>)> {
    let graph = resource.graph();
    let at: Vec<Option<usize>> = (0..plan.parts.len())
        .map(|p| placed.get(p).and_then(|d| d.as_deref()).and_then(|id| graph.device(id)).filter(|&d| graph.devices[d].alive))
        .collect();
    let global = plan.global.as_ref().and_then(|g| graph.device(&g.device));
    let homeless: Vec<usize> = (0..at.len()).filter(|&p| at[p].is_none()).collect();
    // all parts have to stay together: the devices that reach each other and have the most parts, or, if no part has
    // a device left, those a new plan would be made for
    let groups = graph.components();
    let parts_on = |g: &Vec<usize>| at.iter().flatten().filter(|d| g.contains(d)).count();
    let most = groups.iter().map(parts_on).max().unwrap_or(0);
    let together: &[usize] = match groups.iter().find(|g| most > 0 && parts_on(g) == most) {
        Some(g) => g,
        None if groups.is_empty() => &[],
        None => &groups[running_group(&graph, &groups)],
    };
    // per part without a device, the devices that can take it, the best first
    let candidates: Vec<Vec<usize>> = homeless
        .iter()
        .map(|&p| {
            let part = &plan.parts[p];
            let mut can: Vec<(Rational, usize)> = together
                .iter()
                .copied()
                .filter(|&d| {
                    let x = &graph.devices[d];
                    let limit = x.memory_bytes as u128 * memory_share.0 as u128 / memory_share.1.max(1) as u128;
                    x.alive && x.parts && global != Some(d) && !at.contains(&Some(d)) && x.numeric.name() == part.target.1 && part.memory_bytes as u128 <= limit
                })
                .filter_map(|d| {
                    let near = plan.interfaces.iter().filter_map(|i| if i.a == p { Some((i, i.b)) } else { (i.b == p).then_some((i, i.a)) });
                    let mut cost = Rational::ZERO;
                    for (i, other) in near {
                        if let Some(o) = at[other] {
                            cost = cost.checked_add(graph.transfer_s(d, o, i.exchange.bytes_a_to_b.saturating_add(i.exchange.bytes_b_to_a))?)?;
                        }
                    }
                    Some((cost, d))
                })
                .collect();
            can.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(core::cmp::Ordering::Equal).then(x.1.cmp(&y.1)));
            can.into_iter().map(|x| x.1).collect()
        })
        .collect();
    // a part gets its best free device; if all are taken, the parts before it make room where they have another
    fn take(k: usize, candidates: &[Vec<usize>], taken: &mut alloc::collections::BTreeMap<usize, usize>, tried: &mut Vec<usize>) -> bool {
        let (free, held): (Vec<usize>, Vec<usize>) = candidates[k].iter().partition(|d| !taken.contains_key(d));
        for d in free.into_iter().chain(held) {
            if tried.contains(&d) {
                continue;
            }
            tried.push(d);
            let holder = taken.get(&d).copied();
            if holder.is_none_or(|h| take(h, candidates, taken, tried)) {
                taken.insert(d, k);
                return true;
            }
        }
        false
    }
    let mut taken = alloc::collections::BTreeMap::new();
    // a waiting part whose own device is there again stays where it is; it makes room only if it has another device
    for (k, &p) in homeless.iter().enumerate() {
        if let Some(d) = graph.device(&plan.parts[p].device).filter(|d| candidates[k].contains(d)) {
            taken.entry(d).or_insert(k);
        }
    }
    for k in (0..homeless.len()).filter(|k| !taken.values().any(|x| x == k)).collect::<Vec<_>>() {
        take(k, &candidates, &mut taken, &mut Vec::new());
    }
    let device_of = |k: usize| taken.iter().find(|x| *x.1 == k).map(|x| graph.devices[*x.0].id.clone());
    homeless.iter().enumerate().map(|(k, &p)| (p, device_of(k))).collect()
}

/// Which of the groups of devices that cannot reach each other a plan is made for (see [`partition_observed`]).
fn running_group(graph: &crate::device_graph::DeviceGraph, groups: &[Vec<usize>]) -> usize {
    // (a device that takes no part does not make its group the one that goes on)
    let on_site = |g: &Vec<usize>| g.iter().any(|&d| graph.devices[d].parts && graph.devices[d].location != crate::device_map::Location::Cloud);
    let total = |g: &Vec<usize>| g.iter().filter(|&&d| graph.devices[d].parts).fold(Rational::ZERO, |a, &d| a.checked_add(graph.devices[d].flops).unwrap_or(a));
    // the groups are ordered by their first device, so the first of equal totals holds the smallest id
    let mut best = 0;
    for i in 1..groups.len() {
        if (on_site(&groups[i]), total(&groups[i])) > (on_site(&groups[best]), total(&groups[best])) {
            best = i;
        }
    }
    best
}

/// The cloud devices among the devices of `plan` that `resource` says are lost, or that the devices on site
/// cannot reach any more (all ways to them have the strength 0 or lead over lost devices).
pub fn cloud_out_of_reach(plan: &crate::plan::PartitionPlan, resource: &Resource) -> Vec<String> {
    let graph = resource.graph();
    let groups = graph.components();
    let running: &[usize] = if groups.is_empty() { &[] } else { &groups[running_group(&graph, &groups)] };
    let global = |id: &str| plan.global.as_ref().is_some_and(|g| g.device == id || g.replica.as_ref().is_some_and(|r| r.device == id));
    let used = |id: &str| plan.parts.iter().any(|p| p.device == id) || global(id);
    graph
        .devices
        .iter()
        .enumerate()
        .filter(|(d, x)| x.location == crate::device_map::Location::Cloud && used(&x.id) && !running.contains(d))
        .map(|(_, x)| x.id.clone())
        .collect()
}

/// The plan to go on with when cloud devices are lost or out of reach and the devices on site cannot take all
/// that was there (REQ-MAP-10: what REQ-HEAL-4 says of the global component holds for everything placed in the
/// cloud): the units that were on the devices `gone` and that no device on site can take wait. `None` if units
/// that were elsewhere would have to wait too, or if the rest cannot be split.
///
/// The units that wait are the ones no single device can take ([`crate::suspend::suspended_units`]). If the rest
/// still does not fit, the units of `gone` wait one after the other, the heaviest first (work, or memory if
/// memory is what lacks), and the smallest number of them with which the rest fits is taken.
fn cloud_units_wait(main: &Partitioned, gone: &[String], devices: &DeviceMapInput, without: &Resource, why: &SplitError, s: &Suspend) -> Option<(Partitioned, Vec<String>)> {
    let on = |id: &str| gone.iter().any(|g| g == id);
    let parts = main.plan.parts.iter().filter(|p| on(&p.device)).flat_map(|p| p.units.iter());
    let global = main.plan.global.iter().filter(|g| on(&g.device)).flat_map(|g| g.units.iter());
    let there: alloc::collections::BTreeSet<u64> = parts.chain(global).flat_map(|&(a, b)| a..=b).collect();
    let only_theirs = |p: &Partitioned| p.plan.suspended.iter().all(|x| there.contains(&x.0));
    let mut why = why.clone();
    match partition_observed(devices, without, &|d| (s.split)(s.graph, d), Some(s)) {
        Ok(x) if only_theirs(&x.0) => return Some(x),
        Ok(_) => return None,
        Err(e) => why = if why.code == ErrorCode::NoFallback { e } else { why },
    }
    let memory = why.code == ErrorCode::InfeasibleMemory;
    let mut heaviest: Vec<u64> = there.iter().copied().collect();
    heaviest.sort_by_key(|&u| {
        let x = s.graph.unit(u);
        (core::cmp::Reverse(if memory { x.memory } else { x.compute }), u)
    });
    let reason = if memory { "memory" } else { "deadline" };
    let attempt = |k: usize| -> Option<(Partitioned, Vec<String>)> {
        let left_out: Vec<Suspended> = {
            let mut v: Vec<Suspended> = heaviest[..k]
                .iter()
                .map(|&u| Suspended { unit: u, reason: reason.to_string(), text: alloc::format!("unit {u} was on a cloud device that is lost or out of reach ({}), and the devices on site cannot take it as well ({})", gone.join(", "), why.code.as_str()) })
                .collect();
            v.sort_by_key(|x| x.unit);
            crate::suspend::with_tied(s.graph, v)
        };
        let x = split_leaving_out(devices, without, s, left_out).ok()?;
        only_theirs(&x.0).then_some(x)
    };
    // the smallest number of units that is enough: 1, 2, 4, … until one is, then by halving
    let (mut low, mut high) = (0, 1.min(heaviest.len()));
    let mut best = loop {
        match attempt(high) {
            Some(x) => break x,
            None if high >= heaviest.len() => return None,
            None => (low, high) = (high, (2 * high).min(heaviest.len())),
        }
    };
    while high - low > 1 {
        let mid = (low + high) / 2;
        match attempt(mid) {
            Some(x) => (best, high) = (x, mid),
            None => low = mid,
        }
    }
    Some(best)
}

/// The split of the units that are not in `left_out`; units that nothing can take for another reason wait as
/// well. The plan lists all of them, in the numbers of the whole graph, with a `W_DEGRADED` decision.
fn split_leaving_out(devices: &DeviceMapInput, resource: &Resource, s: &Suspend, mut left_out: Vec<Suspended>) -> Result<(Partitioned, Vec<String>), SplitError> {
    let (rest, old) = crate::suspend::without(s.graph, &left_out)?;
    if rest.is_empty() {
        return Err(SplitError::bad_input("devices", "every unit would be suspended"));
    }
    let inner = Suspend { graph: &rest, matcher: s.matcher.clone(), split: s.split };
    let (mut part, unreachable) = partition_observed(devices, resource, &|d| (s.split)(&rest, d), Some(&inner)).map_err(|e| crate::suspend::numbered(e, s.graph, &old))?;
    left_out.extend(part.plan.suspended.iter().map(|(u, reason, text)| Suspended { unit: old[*u as usize], reason: reason.clone(), text: text.clone() }));
    left_out.sort_by_key(|x| x.unit);
    crate::suspend::lift_plan(&mut part.plan, &old, &left_out, s.graph);
    part.demand = std::sync::Arc::new(crate::matching::Demand::from_graph(s.graph));
    if !part.plan.decisions.iter().any(|d| d.rule == "W_DEGRADED") {
        part.plan.decisions.push(suspended_decision(&left_out));
    }
    if left_out.iter().any(|x| x.reason == "global") && !part.plan.global_lost() {
        mark_global_lost(&mut part.plan, None, "E_INFEASIBLE_COMPUTE");
    }
    Ok((part, unreachable))
}

fn suspended_decision(left_out: &[Suspended]) -> Decision {
    let units: Vec<String> = left_out.iter().map(|x| x.unit.to_string()).collect();
    Decision {
        interface: None,
        rule: "W_DEGRADED".to_string(),
        source: alloc::vec!["device".to_string()],
        evidence: alloc::vec![("suspended_units".to_string(), units.join(","))],
        alternatives: Vec::new(),
        text: alloc::format!("{} units are suspended: no alive device that can be reached can take them; their neighbours go on with the last values", left_out.len()),
    }
}

/// The plan for `resource` (the observed state of `devices`' map), by the ordinary split `split`.
///
/// If the alive devices fall into two or more groups that cannot reach each other, the plan is made for the group
/// with the largest total speed (`flops`; for equal totals, the one with the device of the smallest id;
/// `running_group`). A group of cloud devices only is never chosen over one with a device on site: the cloud
/// helps, and what is on site goes on without it (REQ-MAP-10). The
/// alive devices outside it are returned and recorded in the plan's `decisions`. The plan's `resource.yaml` is
/// `resource` as it is: those devices stay alive in it.
///
/// With `suspend`, units that no device of that group can take are left out of the split and listed in the
/// plan's `suspended` ([`crate::suspend`]); without it, such a unit is the ordinary split's error.
pub fn partition_observed(
    devices: &DeviceMapInput,
    resource: &Resource,
    split: &dyn Fn(&DeviceMapInput) -> Result<Partitioned, SplitError>,
    suspend: Option<&Suspend>,
) -> Result<(Partitioned, Vec<String>), SplitError> {
    let graph = resource.graph();
    let groups = graph.components();
    if groups.is_empty() {
        return Err(SplitError::bad_input("devices", "no device is alive"));
    }
    let best = running_group(&graph, &groups);
    let outside: Vec<usize> = groups.iter().enumerate().filter(|&(i, _)| i != best).flat_map(|(_, g)| g.iter().copied()).collect();
    let mut reachable = resource.clone();
    for &d in &outside {
        reachable.devices[d].observed.alive = false;
    }
    let left_out = suspend.map(|s| crate::suspend::suspended_units(s.graph, &reachable, Some(&s.matcher))).unwrap_or_default();
    let mut part = match suspend {
        Some(s) if !left_out.is_empty() => {
            let (reduced, old) = crate::suspend::without(s.graph, &left_out)?;
            if reduced.is_empty() {
                return Err(SplitError::bad_input("devices", "no alive device can take any unit: every unit would be suspended"));
            }
            let mut part = (s.split)(&reduced, &devices.with_observed(reachable)).map_err(|e| crate::suspend::numbered(e, s.graph, &old))?;
            crate::suspend::lift_plan(&mut part.plan, &old, &left_out, s.graph);
            part.demand = std::sync::Arc::new(crate::matching::Demand::from_graph(s.graph));
            part.plan.decisions.push(suspended_decision(&left_out));
            if left_out.iter().any(|x| x.reason == "global") {
                mark_global_lost(&mut part.plan, None, "E_INFEASIBLE_COMPUTE");
            }
            part
        }
        _ => split(&devices.with_observed(reachable))?,
    };
    if outside.is_empty() {
        // the split was made for `resource` as it is
        return Ok((part, Vec::new()));
    }
    let unreachable: Vec<String> = outside.iter().map(|&d| graph.devices[d].id.clone()).collect();
    let used: Vec<&str> = groups[best].iter().map(|&d| graph.devices[d].id.as_str()).collect();
    part.resource_yaml = resource.to_yaml();
    part.plan.input.devices_sha256 = resource.sha256();
    part.plan.decisions.push(Decision {
        interface: None,
        rule: "REQ-HEAL-1".to_string(),
        source: alloc::vec!["device".to_string()],
        evidence: alloc::vec![("used_group".to_string(), used.join(",")), ("unused_devices".to_string(), unreachable.join(","))],
        alternatives: Vec::new(),
        text: alloc::format!(
            "the alive devices cannot all reach each other; the plan uses the group with the largest total speed ({}) and leaves out {}",
            used.join(", "),
            unreachable.join(", ")
        ),
    });
    Ok((part, unreachable))
}

/// Takes the global component out of a plan whose global device is lost and that nothing else can hold: the
/// units the component held (if the graph names them) are listed as suspended with the reason `global`, its
/// traffic is no longer counted, and a `W_DEGRADED` decision says why. `kind` and `structure_native` stay as
/// they are: they are about the structure, and the loss is a temporary state.
pub(crate) fn lose_global(plan: &mut crate::plan::PartitionPlan, device: &str, why: &SplitError) {
    let Some(global) = plan.global.take() else { return };
    for u in global.units.iter().flat_map(|&(a, b)| a..=b) {
        plan.suspended.push((u, "global".to_string(), alloc::format!("unit {u} belongs to the global component, whose device {device} is lost and which no other device can hold")));
    }
    plan.suspended.sort();
    for (net, (_, row)) in plan.networks.iter_mut().zip(plan.traffic.networks.iter_mut()) {
        // bytes per second against bits per second, rounded down so that the load is never counted too small
        let bits = row.summary.num().saturating_mul(8) / row.summary.den();
        net.load_bps = net.load_bps.saturating_sub(bits.min(u64::MAX as u128) as u64);
        row.summary = Rational::ZERO;
    }
    plan.traffic.total.summary = Rational::ZERO;
    plan.decisions.push(global_lost_decision(Some(device), why.code.as_str()));
}

/// The decision that says a plan goes on without its global component: `device` is the device that was lost, if
/// the plan is made for its loss; `code` is why no other device can hold the component.
fn global_lost_decision(device: Option<&str>, code: &str) -> Decision {
    let mut evidence = alloc::vec![("global_component".to_string(), "lost".to_string())];
    evidence.extend(device.map(|d| ("failed_device".to_string(), d.to_string())));
    evidence.push(("no_other_place".to_string(), code.to_string()));
    let without = device.map(|d| alloc::format!("without device {d} ")).unwrap_or_default();
    Decision {
        interface: None,
        rule: "W_DEGRADED".to_string(),
        source: alloc::vec!["device".to_string()],
        evidence,
        alternatives: Vec::new(),
        text: alloc::format!("{without}the global component has no device ({code}); the parts go on without it, with reduced accuracy, until one that can hold it is there"),
    }
}

/// What leaves the devices' sensors when `lost` is gone and every part stays where `part`'s plan has it, without the global
/// component if `lost` held that: for a plan that is kept for the loss of a device without a part. The split does not
/// change, but the lost device may be the fastest, on which everything would be collected, or have sensors of its own.
/// `None` if nothing changes.
pub(crate) fn sensors_without(part: &mut Partitioned, sensors: &crate::traffic::Sensors, lost: &str) -> Result<Option<crate::plan::Traffic>, SplitError> {
    let Some(d) = part.supply.devices.iter().position(|x| x.id == lost) else { return Ok(None) };
    let global = part.plan.global.as_ref();
    let gone = global.is_some_and(|g| g.device == lost);
    if sensors.is_empty() || !(gone || part.supply.fastest() == Some(d) || sensors.delivers(lost)) {
        return Ok(None);
    }
    let index = |id: &str| part.supply.devices.iter().position(|x| x.id == id);
    let of_part: Vec<Option<usize>> = part.plan.parts.iter().map(|p| index(&p.device)).collect();
    let of_global = global.filter(|_| !gone).and_then(|g| index(&g.device));
    let global_units: Vec<(u64, u64)> = global.filter(|_| !gone).map_or(Vec::new(), |g| g.units.clone());
    let in_global = |u: usize| global_units.iter().any(|&(a, b)| (a..=b).contains(&(u as u64)));
    let units = part.plan.part_of_units_partial(part.demand.units.len());
    let in_part = |u: usize| units[u] < of_part.len();
    let device_of = |u: usize| if in_part(u) { of_part[units[u]] } else { of_global };
    let mut traffic = crate::plan::Traffic {
        networks: part.plan.traffic.networks.iter().map(|(n, _)| (n.clone(), crate::plan::TrafficRow::ZERO)).collect(),
        total: crate::plan::TrafficRow::ZERO,
        per_inference: None,
    };
    let was = core::mem::replace(&mut part.supply.devices[d].alive, false);
    let counted = traffic.sensors(&sensors.of_units(&in_part, &in_global), &device_of, &part.supply);
    part.supply.devices[d].alive = was;
    counted.map(|()| Some(traffic))
}

/// Puts the figures of [`sensors_without`] into a plan, and the networks' loads that follow from them.
pub(crate) fn state_sensors(plan: &mut crate::plan::PartitionPlan, of: &crate::plan::Traffic) {
    let rows = plan.traffic.networks.iter_mut().map(|(_, r)| r).chain([&mut plan.traffic.total]);
    let mut changed = false;
    for (row, now) in rows.zip(of.networks.iter().map(|(_, r)| r).chain([&of.total])) {
        changed |= row.sensor_input != now.sensor_input;
        (row.raw_sensor, row.sensor_input, row.centralized_baseline) = (now.raw_sensor, now.sensor_input, now.centralized_baseline);
    }
    if changed {
        for (net, (_, row)) in plan.networks.iter_mut().zip(&plan.traffic.networks) {
            net.load_bps = row.load_bps().unwrap_or(net.load_bps);
        }
    }
}

/// The plan to go on with when the device of the global component is lost and the split without it failed with
/// `why`. If the device held no part, it is the plan `main` without the global component. If it held a part
/// too, the other units are split again without the units of the global component (`suspend` must be there for
/// that); `None` if that cannot be done either.
fn degraded_without(main: &Partitioned, devices: &DeviceMapInput, without: &Resource, device: &str, why: &SplitError, suspend: Option<&Suspend>) -> Option<(Partitioned, Vec<String>)> {
    if main.plan.global.as_ref().is_none_or(|g| g.device != device) {
        return None;
    }
    if main.plan.parts.iter().all(|p| p.device != device) {
        let mut part = main.clone();
        lose_global(&mut part.plan, device, why);
        part.resource_yaml = without.to_yaml();
        part.plan.input.devices_sha256 = without.sha256();
        return Some((part, Vec::new()));
    }
    split_without_global(devices, without, suspend?, Some(device), why)
}

/// The plan `main` itself, as the plan for the loss of a device that takes no part in it: a device that holds
/// neither a part nor the global component, and that is on one network at most, so that no way leads over it.
/// Nothing the plan uses is lost, so nothing moves and nothing is searched again. `None` for any other device.
/// Devices on a network with a cloud device are not taken either: the way to the nearest device on site, which
/// says what may be in the cloud, can change with them.
fn same_without(main: &Partitioned, without: &Resource, lost: &str) -> Option<Partitioned> {
    let plan = &main.plan;
    if plan.parts.iter().any(|p| p.device == lost) || plan.global.as_ref().is_some_and(|g| g.device == lost) {
        return None;
    }
    let cloud = |id: &String| without.devices.iter().any(|d| &d.id == id && d.location == crate::device_map::Location::Cloud);
    let mut on = without.networks.iter().filter(|n| n.devices.iter().any(|d| d == lost));
    if let Some(net) = on.next() {
        if on.next().is_some() || net.devices.iter().any(cloud) {
            return None;
        }
    }
    let mut part = main.clone();
    part.resource_yaml = without.to_yaml();
    part.plan.input.devices_sha256 = without.sha256();
    part.plan.decisions.push(Decision {
        interface: None,
        rule: "REQ-HEAL-1".to_string(),
        source: alloc::vec!["device".to_string()],
        evidence: alloc::vec![("failed_device".to_string(), lost.to_string()), ("holds".to_string(), "nothing".to_string())],
        alternatives: Vec::new(),
        text: alloc::format!("device {lost} holds no part and no way leads over it: the plan stays as it is"),
    });
    Some(part)
}

/// The split of the other units when nothing can hold the global component the graph names: its units are
/// listed as suspended with the reason `global`, and the plan is that of a lost global component. `None` if the
/// graph names none, or if the other units cannot be split either.
fn split_without_global(devices: &DeviceMapInput, resource: &Resource, s: &Suspend, device: Option<&str>, why: &SplitError) -> Option<(Partitioned, Vec<String>)> {
    let away = device.map(|d| alloc::format!("whose device {d} is lost and ")).unwrap_or_default();
    let mut left_out: Vec<Suspended> = crate::suspend::global_units(s.graph)
        .into_iter()
        .map(|u| Suspended { unit: u, reason: "global".to_string(), text: alloc::format!("unit {u} belongs to the global component, {away}which no alive device can hold") })
        .collect();
    if left_out.is_empty() {
        return None;
    }
    // units that nothing can take for another reason wait as well; numbered in the graph of the other units
    let (rest, old) = crate::suspend::without(s.graph, &left_out).ok()?;
    let inner = Suspend { graph: &rest, matcher: s.matcher.clone(), split: s.split };
    let (mut part, unreachable) = partition_observed(devices, resource, &|d| (s.split)(&rest, d), Some(&inner)).ok()?;
    left_out.extend(part.plan.suspended.iter().map(|(u, reason, text)| Suspended { unit: old[*u as usize], reason: reason.clone(), text: text.clone() }));
    left_out.sort_by_key(|x| x.unit);
    crate::suspend::lift_plan(&mut part.plan, &old, &left_out, s.graph);
    part.demand = std::sync::Arc::new(crate::matching::Demand::from_graph(s.graph));
    mark_global_lost(&mut part.plan, device, why.code.as_str());
    Some((part, unreachable))
}

/// Records in a plan without a global component that the model has one, which is away.
fn mark_global_lost(plan: &mut crate::plan::PartitionPlan, device: Option<&str>, code: &str) {
    plan.structure_native.global_model = true;
    plan.kind = plan.structure_native.kind(plan.keeps_the_original()).to_string();
    plan.decisions.push(global_lost_decision(device, code));
}

/// Splits over `devices` with `split` (an ordinary split: [`crate::commands::partition`],
/// [`crate::plan::partition_graph`] with the caller's arguments) and prepares for the loss of any one device.
///
/// For every alive device, the split is made again for the same device map with that device observed as not
/// alive ([`partition_observed`]); a device that takes no part in the plan keeps the plan as it is. When that fails, when the recovery is `rollback` and no device of the fallback
/// plan holds a save of the lost device's part, or when the saves do not fit in memory, the device is a single
/// point of failure: `E_NO_FALLBACK`, or an entry of [`Prepared::single_points`] with
/// [`HealSettings::allow_no_fallback`]. Losing the global component alone is not a failure: if no other device
/// can hold it, the fallback plan goes on without it, with a `W_DEGRADED` decision. The same holds for every unit
/// placed in the cloud: when a cloud device is lost, or the loss of another device cuts the way to it, the units
/// that were there and that nothing on site can take wait (`suspended`), whatever
/// [`HealSettings::allow_suspended`] says (it is about a first split). Leaving units out needs `suspend`, which a
/// graph given directly has. Only when another unit has nowhere to go is the device a single point of failure.
///
/// [`HealSettings::global_replica`] is not looked at here; [`place_replica`] puts the copy into the result.
///
/// The default way of restoring state is that of the plan's mode ([`Recovery::default_of`]). `memory_share` is the
/// matcher's ([`crate::matching::Settings::memory_share`]).
pub fn prepare_with(
    devices: &DeviceMapInput,
    memory_share: (u64, u64),
    heal: &HealSettings,
    split: &dyn Fn(&DeviceMapInput) -> Result<Partitioned, SplitError>,
    suspend: Option<&Suspend>,
) -> Result<Prepared, SplitError> {
    prepare(devices, memory_share, heal, split, suspend, None, None, None)
}

/// Lets `part` use the matcher's view of the graph that `main` has, if it is the same: one copy for all plans.
fn share_demand(part: &mut Partitioned, main: &Partitioned) {
    if !std::sync::Arc::ptr_eq(&part.demand, &main.demand) && part.demand == main.demand {
        part.demand = main.demand.clone();
    }
}

/// The split for one observed state, with the devices left out ([`partition_observed`]).
type Observed = Result<(Partitioned, Vec<String>), SplitError>;

/// Ordinary splits for several observed states, side by side, in the order of the states.
type SideBySide<'a> = &'a dyn Fn(&[Resource]) -> Vec<Observed>;

/// The memory that splits made side by side may take together, by [`split_bytes`]. A constant, and never what the machine
/// has free: a plan does not depend on the machine it is made on.
const SIDE_BY_SIDE_BYTES: u128 = 256_000_000;

/// About what one more split of the graph takes while it is made: the matcher's tables per unit and per coupling (1 KB
/// each, which is what a network's training graph takes; a grid takes a third of it) and per pair of devices (150 bytes: the
/// way between them). Rather too much than too little.
fn split_bytes(demand: &crate::matching::Demand, devices: usize) -> u128 {
    1000 * (demand.units.len() + demand.edges.len()) as u128 + 150 * (devices as u128).pow(2)
}

/// How many splits of the graph are made at the same time: one per processor, and fewer, down to one, so that they take no
/// more than [`SIDE_BY_SIDE_BYTES`] together. The plans are the same however many it is.
fn splits_at_once(demand: &crate::matching::Demand, devices: usize) -> usize {
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
    processors.min((SIDE_BY_SIDE_BYTES / split_bytes(demand, devices).max(1)).max(1) as usize)
}

/// Where the files of the fallback plans go, `(relative path, content)`.
///
/// `without_demand`: the result may come without the matcher's view of the graph and of the devices, without the tables of
/// `matching` per unit and interface, and without the parts' descriptions, which then go with the files. They are given
/// back before the fallback plans are made, so that those hold no more than the first split did.
pub struct Files<'a> {
    #[allow(clippy::type_complexity)]
    pub take: &'a mut dyn FnMut(String, Vec<u8>) -> Result<(), SplitError>,
    pub without_demand: bool,
}

/// [`prepare_with`]; `files`: every fallback plan goes there as soon as it is made, and the result keeps only the one
/// for the loss of the global component's device ([`place_replica`] reads it); `first`: the ordinary split, if it was
/// made already; `side_by_side`: how several of the splits are made at once, where they may be ([`splits_at_once`]). The
/// result is the same: every split depends on its own observed state only, and they are looked at in the order of the devices.
fn prepare(
    devices: &DeviceMapInput,
    memory_share: (u64, u64),
    heal: &HealSettings,
    split: &dyn Fn(&DeviceMapInput) -> Result<Partitioned, SplitError>,
    suspend: Option<&Suspend>,
    side_by_side: Option<SideBySide>,
    first: Option<Partitioned>,
    mut files: Option<Files>,
) -> Result<Prepared, SplitError> {
    // units are left out only where the settings allow it (a first split: only on request)
    let any_suspend = suspend;
    let suspend = suspend.filter(|_| heal.allow_suspended);
    let base = devices.resource()?;
    // a running system goes on without a global component that no device can hold
    let go_on = |resource: &Resource, e: SplitError| suspend.and_then(|s| split_without_global(devices, resource, s, None, &e)).ok_or(e);
    // the plan itself is the ordinary split. (While running, a part of the devices may be out of reach: then the plan is
    // for the group that goes on.)
    let first = match first {
        Some(p) => Ok((p, Vec::new())),
        None if devices.observed.is_none() && suspend.is_none() => split(devices).map(|p| (p, Vec::new())),
        None => partition_observed(devices, &base, split, suspend),
    };
    let (mut partitioned, _) = first.or_else(|e| go_on(&base, e))?;
    // the plan says its mode, whichever setting asked for it (`--mode` or `--set mode=`)
    let recovery = heal.recovery_in(&partitioned.plan.mode);
    let saves = recovery != Recovery::None;
    let rollback = recovery == Recovery::Rollback;
    let kept = if saves { saves_of(&partitioned, &base, heal, memory_share, rollback)? } else { Saves::none(partitioned.plan.parts.len()) };
    let checkpoint_on = kept.on.clone();
    let (mut fallbacks, mut plans) = (Vec::new(), Vec::new());
    let mut single_points = Vec::new();
    // (none is prepared for where nobody takes over)
    let lost_ones: Vec<&crate::resource::ResourceDevice> = base.devices.iter().filter(|d| d.observed.alive && !heal.go_on && heal.plans_ahead).collect();
    let state_without = |id: &str| -> Result<Resource, SplitError> {
        let mut without = base.clone();
        without.set_alive(id, false)?;
        Ok(without)
    };
    // what is needed of the matcher's view of the graph from here on
    let units = partitioned.demand.units.len();
    let pins: Vec<(usize, String)> = partitioned.demand.units.iter().enumerate().filter_map(|(u, x)| Some((u, x.pin.clone()?))).collect();
    let states = if saves { state_bytes(&partitioned, heal.saved_share) } else { Vec::new() };
    let threads = side_by_side.map_or(1, |_| splits_at_once(&partitioned.demand, base.devices.len()));
    // what leaves the sensors when a device without a part is lost: such a loss keeps the plan as it is
    let mut sensors_then: alloc::collections::BTreeMap<String, crate::plan::Traffic> = Default::default();
    let idle = |id: &String| partitioned.plan.parts.iter().all(|p| &p.device != id);
    let idle: Vec<&String> = lost_ones.iter().map(|d| &d.id).filter(|id| idle(id)).collect();
    if !idle.is_empty() {
        let sensors = crate::traffic::Sensors::of(&partitioned.demand);
        for id in idle {
            if let Some(traffic) = sensors_without(&mut partitioned, &sensors, id)? {
                sensors_then.insert(id.clone(), traffic);
            }
        }
    }
    let with_sensors = |mut part: Partitioned, lost: &str| {
        if let Some(t) = sensors_then.get(lost) {
            state_sensors(&mut part.plan, t);
        }
        part
    };
    // (a copy of the global component is placed with them at the end)
    if let Some(files) = files.as_mut().filter(|f| f.without_demand && !heal.global_replica) {
        // the parts' descriptions are written now, unless a fallback plan may be this plan with its parts: that of a device
        // that holds none, or of the global component's
        let held = |id: &String| partitioned.plan.parts.iter().any(|p| &p.device == id);
        if partitioned.plan.global.is_none() && lost_ones.iter().all(|d| held(&d.id)) {
            for (name, text) in core::mem::take(&mut partitioned.artifacts) {
                (files.take)(name, text.into_bytes())?;
            }
        }
        partitioned.demand = Default::default();
        partitioned.supply = Default::default();
        (partitioned.matching.device, partitioned.matching.part, partitioned.matching.interfaces) = Default::default();
    }
    // the splits made ahead of the device that is looked at, a few devices at a time
    let mut made_ahead: alloc::collections::BTreeMap<usize, Observed> = Default::default();
    let mut seen_to = 0;
    for (n, lost) in lost_ones.iter().enumerate() {
        let without = state_without(&lost.id)?;
        if let Some(split) = side_by_side.filter(|_| n == seen_to && threads > 1) {
            let (mut which, mut states) = (Vec::new(), Vec::new());
            while seen_to < lost_ones.len() && states.len() < threads {
                let state = state_without(&lost_ones[seen_to].id)?;
                if same_without(&partitioned, &state, &lost_ones[seen_to].id).is_none() {
                    which.push(seen_to);
                    states.push(state);
                }
                seen_to += 1;
            }
            made_ahead.extend(which.into_iter().zip(split(&states)));
        }
        let as_fallback = |(part, unreachable): (Partitioned, Vec<String>)| -> Result<Fallback, SplitError> {
            // a unit wired to a device stays there: a plan that puts it elsewhere is not a plan for this loss
            let of = if pins.is_empty() { Vec::new() } else { crate::suspend::part_of_units(&part.plan, units)? };
            for (u, pin) in &pins {
                if let Some(p) = part.plan.parts.get(of[*u]) {
                    if &p.device != pin {
                        return Err(SplitError::no_fallback(lost.id.clone(), alloc::format!("unit {u} is pinned to device {pin}")));
                    }
                }
            }
            if rollback {
                let used: Vec<&str> = part.plan.parts.iter().map(|p| p.device.as_str()).collect();
                for (p, pp) in partitioned.plan.parts.iter().enumerate() {
                    if pp.device == lost.id && !checkpoint_on[p].iter().any(|c| used.contains(&c.as_str())) {
                        return Err(SplitError::no_fallback(lost.id.clone(), alloc::format!("no device of the plan without it holds a save of part {p}")));
                    }
                }
            }
            let mut part = part;
            share_demand(&mut part, &partitioned);
            // (without a view of its own it has the parts of the plan itself)
            let own = if saves && !part.demand.units.is_empty() { state_bytes(&part, heal.saved_share) } else { states.clone() };
            let kept = if saves { saves_for(&part.plan, &own, &without, heal, memory_share, rollback)? } else { Saves::none(part.plan.parts.len()) };
            kept.write(&mut part.plan);
            let checkpoint_on = kept.on;
            if recovery == Recovery::Reconstruct {
                part.plan.guarantees.recovery = Some("approximate".to_string());
            }
            // one copy per device of what grows with the square of their number is too much, and nothing needs it
            // ([`resource_without`] gives the text again)
            part.resource_yaml = String::new();
            part.supply = Default::default();
            // (nor what the matcher says of every unit and every value sent: the plan has it)
            (part.matching.device, part.matching.part, part.matching.interfaces) = Default::default();
            Ok(Fallback { failed_device: lost.id.clone(), path: fallback_path(&lost.id), partitioned: part, unreachable, checkpoint_on })
        };
        let made = if let Some(part) = same_without(&partitioned, &without, &lost.id) {
            as_fallback((with_sensors(part, &lost.id), Vec::new()))
        } else if without.devices.iter().any(|d| d.observed.alive) {
            made_ahead.remove(&n).unwrap_or_else(|| partition_observed(devices, &without, split, suspend)).and_then(&as_fallback).or_else(|e| {
                // the global component alone has nowhere to go: degraded operation, not a stop
                match degraded_without(&partitioned, devices, &without, &lost.id, &e, any_suspend) {
                    Some((part, unreachable)) => as_fallback((with_sensors(part, &lost.id), unreachable)).map_err(|_| e),
                    None => {
                        // what was in the cloud waits if nothing on site can take it
                        let gone = cloud_out_of_reach(&partitioned.plan, &without);
                        let waiting = any_suspend.filter(|_| !gone.is_empty()).and_then(|s| cloud_units_wait(&partitioned, &gone, devices, &without, &e, s));
                        match waiting.map(&as_fallback) {
                            Some(Ok(f)) => Ok(f),
                            _ => go_on(&without, e).and_then(&as_fallback),
                        }
                    }
                }
            })
        } else {
            Err(SplitError::no_fallback(lost.id.clone(), "no other device remains"))
        };
        match made {
            Ok(mut f) => {
                plans.push((f.failed_device.clone(), f.path.clone()));
                match files.as_mut() {
                    None => fallbacks.push(f),
                    Some(files) => {
                        f.hand_over(files.take)?;
                        if partitioned.plan.global.as_ref().is_some_and(|g| g.device == f.failed_device) {
                            fallbacks.push(f);
                        }
                    }
                }
            }
            Err(e) if heal.allow_no_fallback => single_points.push(SinglePoint { device: lost.id.clone(), code: e.code.as_str().to_string(), reason: e.message.clone() }),
            Err(e) if e.code == ErrorCode::NoFallback => return Err(e),
            Err(e) => return Err(SplitError::no_fallback(lost.id.clone(), alloc::format!("{}: {}", e.code.as_str(), e.message))),
        }
    }
    partitioned.plan.fallbacks = plans;
    partitioned.plan.single_points = single_points.iter().map(|s| (s.device.clone(), s.reason.clone())).collect();
    kept.write(&mut partitioned.plan);
    if recovery == Recovery::Reconstruct {
        partitioned.plan.guarantees.recovery = Some("approximate".to_string());
    }
    partitioned.plan.decisions.extend(no_fallback_decision(&single_points));
    let suspended = partitioned.plan.suspended.iter().map(|(unit, reason, text)| Suspended { unit: *unit, reason: reason.clone(), text: text.clone() }).collect();
    Ok(Prepared { partitioned, fallbacks, single_points, recovery, checkpoint_on, suspended, matcher: any_suspend.map(|s| s.matcher.clone()) })
}

/// The warning about the devices whose loss leaves no plan; `None` without any. Why there is none for each is in the
/// plan's `fallbacks`.
fn no_fallback_decision(single_points: &[SinglePoint]) -> Option<Decision> {
    let devices = single_points.iter().map(|s| s.device.as_str()).collect::<Vec<_>>().join(", ");
    (!single_points.is_empty()).then(|| Decision {
        interface: None,
        rule: "W_NO_FALLBACK".to_string(),
        source: alloc::vec!["device".to_string()],
        evidence: alloc::vec![("devices".to_string(), devices.clone()), ("count".to_string(), single_points.len().to_string())],
        alternatives: Vec::new(),
        text: alloc::format!("single points of failure: there is no plan to go on with when one of these devices is lost: {devices} (`fallbacks` says why for each)"),
    })
}

/// Puts a copy of the global component on the device that carries the component in the fallback plan for the loss of
/// its device. Whether there is one: `false` without a global component, or if no other device can hold it.
pub fn place_replica(prepared: &mut Prepared, matcher: &crate::matching::Settings) -> Result<bool, SplitError> {
    let Some(global) = &prepared.partitioned.plan.global else { return Ok(false) };
    let after = prepared.fallbacks.iter().find(|f| f.failed_device == global.device).and_then(|f| f.partitioned.plan.global.as_ref());
    let Some(device) = after.map(|g| g.device.clone()) else { return Ok(false) };
    crate::replica::add_global_replica(&mut prepared.partitioned, &device, matcher)?;
    Ok(true)
}

/// The matcher's settings of a split; realtime if either `--mode realtime` or `--set mode=realtime` asked for it.
pub fn matcher_of(settings: &crate::commands::PartitionSettings) -> crate::matching::Settings {
    let mut m = settings.matcher.clone();
    if settings.mode == "realtime" {
        m.mode = crate::matching::Mode::Realtime;
    }
    m
}

/// `dyne partition` with fallback plans: [`crate::commands::partition`] for `input`, prepared for the loss of any
/// one device ([`prepare_with`]).
pub fn partition_with_fallbacks(
    input: &crate::commands::Input,
    devices: &DeviceMapInput,
    settings: &crate::commands::PartitionSettings,
    heal: &HealSettings,
) -> Result<Prepared, SplitError> {
    prepare_input(input, devices, settings, heal, None)
}

/// [`partition_with_fallbacks`] that hands over the files of every fallback plan as soon as
/// it is made and keeps none.
pub fn partition_with_fallback_files(
    input: &crate::commands::Input,
    devices: &DeviceMapInput,
    settings: &crate::commands::PartitionSettings,
    heal: &HealSettings,
    files: Files,
) -> Result<Partitioned, SplitError> {
    prepare_input(input, devices, settings, heal, Some(files)).map(|p| p.partitioned)
}

fn prepare_input(
    input: &crate::commands::Input,
    devices: &DeviceMapInput,
    settings: &crate::commands::PartitionSettings,
    heal: &HealSettings,
    files: Option<Files>,
) -> Result<Prepared, SplitError> {
    // the fallback plans are plans over the same units as the plan
    let (input, first) = crate::commands::with_fixed_grain(input, devices, settings)?;
    let input = &input;
    // a graph given directly can leave units out (`--allow-suspended`, or the setting)
    let heal = HealSettings { allow_suspended: heal.allow_suspended || settings.allow_suspended, ..heal.clone() };
    let split_graph = |g: &crate::coupling::CouplingGraph, d: &DeviceMapInput| crate::commands::partition_alone(&crate::commands::Input::Graph { graph: g.clone() }, d, settings);
    let suspend = match input {
        crate::commands::Input::Graph { graph } => Some(Suspend { graph, matcher: matcher_of(settings), split: &split_graph }),
        _ => None,
    };
    let heal = heal.for_input(input, settings)?;
    let split = |d: &DeviceMapInput| crate::commands::partition_alone(input, d, settings);
    let at_once = |states: &[Resource]| -> Vec<Observed> {
        std::thread::scope(|scope| {
            let one = |state: &Resource| partition_observed(devices, state, &split, None);
            // the first on this thread, which can use the memory again that the split before it gave back
            let (Some(first), rest) = (states.first(), states.get(1..).unwrap_or(&[])) else { return Vec::new() };
            let running: Vec<_> = rest.iter().map(|state| scope.spawn(move || one(state))).collect();
            let mut out = Vec::from([one(first)]);
            out.extend(running.into_iter().map(|t| t.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))));
            out
        })
    };
    // A model read from a file is split for one loss after the other: its weights and its graph may be all that fits. (So is
    // what may leave units out, which goes through `suspend`.)
    let in_memory = matches!(input, crate::commands::Input::Problem { .. } | crate::commands::Input::Graph { .. } | crate::commands::Input::Body { .. });
    let side_by_side = (in_memory && !heal.allow_suspended).then_some(&at_once as SideBySide);
    let mut prepared = prepare(devices, settings.matcher.memory_share, &heal, &split, suspend.as_ref(), side_by_side, first, files)?;
    let matcher = matcher_of(settings);
    if heal.global_replica {
        let Some(global) = prepared.partitioned.plan.global.as_ref().map(|g| g.device.clone()) else {
            return Err(SplitError::bad_input("global_replica", "the plan has no global component to keep a copy of"));
        };
        if !place_replica(&mut prepared, &matcher)? && !heal.allow_no_fallback {
            return Err(SplitError::no_fallback(global, "no other device can hold a copy of the global component"));
        }
    }
    prepared.matcher = Some(matcher);
    Ok(prepared)
}

/// The `resource.yaml` a fallback plan was made for: that of `devices`, with `device` observed as not alive.
/// `sha256` is the plan's `input.devices_sha256`; `None` if the text does not have it (the plan was made for another
/// device map).
pub fn resource_without(devices: &DeviceMapInput, device: &str, sha256: &str) -> Result<Option<Resource>, SplitError> {
    let mut resource = devices.resource()?;
    resource.set_alive(device, false)?;
    // (with a power budget the text also has the paths of least power)
    Ok([false, true].map(|power| resource.clone().with_power_paths(power)).into_iter().find(|r| r.sha256() == sha256))
}

impl Fallback {
    /// Hands the plan's files over, one at a time, as [`Prepared::fallback_files`] and [`Prepared::fallback_modules`] give
    /// them, and keeps nothing but the plan.
    fn hand_over(&mut self, take: &mut dyn FnMut(String, Vec<u8>) -> Result<(), SplitError>) -> Result<(), SplitError> {
        let stem = self.path.strip_suffix(".json").unwrap_or(&self.path).to_string();
        let part = &mut self.partitioned;
        part.demand = Default::default();
        take(self.path.clone(), part.plan.to_json().into_bytes())?;
        for (name, text) in core::mem::take(&mut part.artifacts) {
            take(alloc::format!("{stem}/{name}"), text.into_bytes())?;
        }
        for (name, bytes) in core::mem::take(&mut part.modules) {
            take(alloc::format!("{stem}/{name}"), bytes)?;
        }
        Ok(())
    }
}

impl Prepared {
    /// Takes from `other`, prepared for the same graph over fewer devices, the plans for losses that this one has no
    /// plan for, if `accept` says so. The devices whose loss has a plan now.
    pub fn take_missing_fallbacks(&mut self, other: Prepared, accept: impl Fn(&Fallback) -> bool) -> Vec<String> {
        let mut taken = Vec::new();
        for f in other.fallbacks {
            let Some(at) = self.single_points.iter().position(|s| s.device == f.failed_device).filter(|_| accept(&f)) else { continue };
            self.single_points.remove(at);
            let plan = &mut self.partitioned.plan;
            plan.single_points.retain(|s| s.0 != f.failed_device);
            plan.fallbacks.push((f.failed_device.clone(), f.path.clone()));
            taken.push(f.failed_device.clone());
            self.fallbacks.push(f);
        }
        let decisions = &mut self.partitioned.plan.decisions;
        decisions.retain(|d| d.rule != "W_NO_FALLBACK");
        decisions.extend(no_fallback_decision(&self.single_points));
        taken
    }

    /// The files of the fallback plans, `(relative path, content)`: each plan at its [`Fallback::path`], and its
    /// parts' descriptions under the directory of the same name (`fallback/without-<device>/`), to which the paths inside
    /// a fallback plan are relative.
    pub fn fallback_files(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for f in &self.fallbacks {
            let stem = f.path.strip_suffix(".json").unwrap_or(&f.path);
            out.push((f.path.clone(), f.partitioned.plan.to_json()));
            for (name, text) in &f.partitioned.artifacts {
                out.push((alloc::format!("{stem}/{name}"), text.clone()));
            }
        }
        out
    }

    /// The modules of the fallback plans' parts on microcontrollers, beside those plans' descriptions.
    pub fn fallback_modules(&self) -> Vec<(String, Vec<u8>)> {
        let of = |f: &Fallback| {
            let stem = f.path.strip_suffix(".json").unwrap_or(&f.path).to_string();
            f.partitioned.modules.iter().map(move |(name, bytes)| (alloc::format!("{stem}/{name}"), bytes.clone())).collect::<Vec<_>>()
        };
        self.fallbacks.iter().flat_map(of).collect()
    }

    /// Writes the output directory of `dyne partition` with the fallback plans in it, all of it or nothing.
    pub fn write(&self, dir: &std::path::Path, input: &crate::commands::Input, devices: &DeviceMapInput) -> Result<(), SplitError> {
        // a graph given directly has no descriptions of parts, in the plan or in its fallback plans
        let mut more: Vec<(String, Vec<u8>)> = self.fallback_files().into_iter().map(|(name, text)| (name, text.into_bytes())).collect();
        more.extend(self.fallback_modules());
        crate::commands::write_output_files(dir, input, devices, &self.partitioned, &more, crate::commands::graph_of(input, &crate::commands::PartitionSettings::default(), &self.partitioned)?.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_documented_ones() {
        let s = HealSettings::default();
        assert_eq!(s.checkpoint_interval, 100);
        assert_eq!(s.replicas, 1);
        assert_eq!(s.summary_interval, 10);
        assert_eq!(s.switch_margin_steps, 3);
        assert_eq!(s.heartbeat_interval_ns, 100_000_000);
        assert_eq!(s.heartbeat_timeout(), 300_000_000);
        assert_eq!(s.poll_interval_ns, 1_000_000_000);
        assert_eq!(s.undelivered_limit, 10);
        assert_eq!((s.flow_turn_degrees, s.flow_turn_steps), (45.0, 100));
        assert_eq!(s.recovery_in("exact"), Recovery::Rollback);
        assert_eq!(s.recovery_in("realtime"), Recovery::Reconstruct);
        let none = HealSettings { recovery: Some(Recovery::None), heartbeat_timeout_ns: Some(7), ..HealSettings::default() };
        assert_eq!(none.recovery_in("exact"), Recovery::None);
        assert_eq!(none.heartbeat_timeout(), 7);
        for r in [Recovery::Rollback, Recovery::Reconstruct, Recovery::None] {
            assert_eq!(Recovery::from_name(r.name()), Some(r));
        }
        assert_eq!(Recovery::from_name("other"), None);
    }
}
