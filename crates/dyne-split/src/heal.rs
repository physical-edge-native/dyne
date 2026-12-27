//! Self-healing: what is prepared when a model is split, and what a run reports about it (issue #561).
//!
//! When a model is split over the devices at hand, Dyne also prepares for losing any one of them:
//!
//! - a **fallback plan** per device: the ordinary partition plan for the devices that remain, written beside the
//!   plan as `fallback/without-<device>.json` and named in the plan's `fallbacks`
//!   (`partition_with_fallbacks`). A device whose loss leaves no valid plan is a single point of failure: an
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
use crate::error::Warning;
use crate::plan::Partitioned;

/// How the state of a lost device is restored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recovery {
    /// Every device saves its state on other devices at regular steps; after a failure all devices go back to the
    /// last step everyone has a copy of, and run again from there. In the exact mode the final result equals the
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

    /// The default of a mode: `rollback` in the exact mode, `reconstruct` in the realtime mode.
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
    /// A device without a fallback plan is recorded as a single point of failure in place of `E_NO_FALLBACK`.
    pub allow_no_fallback: bool,
    /// The first split may leave units suspended (no device can take them) in place of the usual error.
    pub allow_suspended: bool,
    /// Keep a copy of the global component on a second device.
    pub global_replica: bool,
}

impl Default for HealSettings {
    fn default() -> Self {
        HealSettings {
            recovery: None,
            checkpoint_interval: 100,
            replicas: 1,
            summary_interval: 10,
            switch_margin_steps: 3,
            heartbeat_interval_ns: 100 * NS_PER_MS,
            heartbeat_timeout_ns: None,
            poll_interval_ns: NS_PER_S,
            move_threshold_m: 1.0,
            undelivered_limit: 10,
            flow_turn_degrees: 45.0,
            flow_turn_steps: 100,
            allow_no_fallback: false,
            allow_suspended: false,
            global_replica: false,
        }
    }
}

impl HealSettings {
    /// The silence after which a device is taken as lost.
    pub fn heartbeat_timeout(&self) -> u64 {
        self.heartbeat_timeout_ns.unwrap_or(3 * self.heartbeat_interval_ns)
    }

    /// The way of restoring state in `mode` (`exact` or `realtime`).
    pub fn recovery_in(&self, mode: &str) -> Recovery {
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
    /// The ordinary result of splitting over the remaining devices. Its `resource_yaml` lists the lost device with
    /// `alive: false`.
    pub partitioned: Partitioned,
    /// Remaining devices the plan does not use because they cannot reach the group of devices it runs on.
    pub unreachable: Vec<String>,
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
    /// A device that is not in `device.yaml` sent heartbeats.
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
    /// `suspended` (some units are not computed) or `reconstructed` (lost state was made up).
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
    /// Readings of `device.yaml` that were not a valid device map; the run went on with the last valid one.
    pub bad_device_maps: u64,
    /// Everything reported while running, in order (`W_DEGRADED`, and `E_BAD_INPUT` as a warning).
    pub warnings: Vec<Report>,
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

impl Report {
    pub(crate) fn warning(step: u64, at_ns: u64, w: &Warning) -> Report {
        Report { step, at_ns, code: w.code.as_str().to_string(), message: w.message.clone() }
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
