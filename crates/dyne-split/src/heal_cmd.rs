//! The commands of self-healing and operation (issue #561): what `dyne` does with the options below. The command
//! line itself is read in [`crate::commands`]; this file holds the functions it calls.
//!
//! | Command | What it does |
//! |---|---|
//! | `dyne partition … --recovery rollback\|reconstruct\|none`, `--checkpoint-interval N`, `--replicas N`, `--global-replica`, `--allow-no-fallback` | Any of these makes the split prepare for the loss of every device ([`crate::heal::partition_with_fallbacks`]): the fallback plans are written under `fallback/`, and `healing.yaml` keeps the settings for `dyne run` |
//! | `dyne partition …` without them | Up to 100 devices the fallback plans are made all the same, nothing is saved, and a device whose loss leaves no plan is a warning (`W_NO_FALLBACK`) and not an error. `--fallback-plans always\|never` chooses; above 100 devices they are made only on request |
//! | `dyne verify out/ --plan fallback/without-<device>.json` | Checks one fallback plan: against the graph, against the `resource.yaml` that `device.yaml` gives without the device, and that it uses no device that is not alive there |
//! | `dyne run out/ --runtime runtime.yaml [--stats stats.json] [--record folder]` (`--runtime` or `--record` selects this run) | Runs the plan under self-healing ([`crate::heal_run::HealRun`]) with the events of `runtime.yaml`; writes the statistics, the record (`folder/record.txt`), the rewritten `resource.yaml` and every plan made while running (`replans/`) |
//! | `dyne run out/ --serve [--runtime runtime.yaml] [--stats stats.json] [--record folder]` of a controller split with `--mode realtime` | The same for a converted controller whose inputs come on the standard input ([`serve`], [`crate::sn::limb_run`]) |
//! | `dyne replay <record> [--compare <record>] [--stats stats.json] [--old-record]` | Computes a recorded run again on one computer and reports the first step and part whose state differs from the record (or from the record given with `--compare`) |
//! | `dyne replace out/ --part N --artifact FILE` | Puts another description in place of part N's, if it exchanges in the same form; only that part's hash changes |
//!
//! # `runtime.yaml`
//!
//! ```yaml
//! version: 1
//! clock: mock                 # mock (default: time moves by step_s per round) or system
//! step_s: 0.01                # mock time per round
//! heartbeat_interval_s: 0.1   # and heartbeat_timeout_s, poll_interval_s, switch_margin_steps, summary_interval
//! heartbeats: messages        # in place of the line above: every message a device sends counts as its heartbeat (one alone where it has none to send),
//! lost_after_steps: 3         # and a device of which none came for this many steps is lost (default 3; or heartbeat_timeout_s, a silence longer than that)
//! move_threshold_m: 1         # a device whose heartbeat says it moved this far has moved: the split is made again
//! flow_turn_degrees: 45       # a flow: the split is made again when the mean direction stayed this far from
//! flow_turn_steps: 100        # the direction at the split for this many steps in a row
//! on_loss: take_over          # or go_on: nobody takes over what a lost device computed, its neighbours use its last values
//! message_delay_s: 0.02       # a converted controller (--serve): every message takes this much more than its way's latency
//! sensors_from_other_devices: true  # the same: a lost device's sensors and motors can be used from the one that takes over
//! drop_rate: 0.1              # interface messages lost at the first try: with seed, or
//! seed: 7
//! drop_pattern: every_nth     # every n-th message of each interface,
//! n: 10
//! drop_network: radio         # on this network only
//! inputs:                     # external inputs added before every step
//!   - {unit: 0, add: 0.125}
//! events:
//!   - {step: 20, stop_device: b}            # after step 20 has finished
//!   - {step: 30, start_device: b}
//!   - {at_s: 1.0, hold_heartbeat: b, for_s: 0.6}
//!   - {step: 300, flip_bit: 0, unit: 17}    # or part: 2 (the part's first unit): the state after step 300
//!   - {step: 40, device_yaml: other.yaml}   # from then on device.yaml is read from this file
//!   - {step: 100, lose_messages: 20, network: radio}         # to_device: b may be added; misses are counted per network
//!   - {step: 50, heartbeat: b, pos: [3, 0, 1], zone: hall}   # a heartbeat that says where the device is
//!   - {step: 55, heartbeat: d, declares: {class: cpu, sensors: [thermometer]}, networks: [cable]}   # a new device
//!                                                           # that says what it is, as device.yaml would: it joins
//!   - {step: 60, observe_strength: 0.25, network: radio}
//!   - {after_iteration: 10, stop_global_actor: true}        # a problem solved by iteration (poisson): the global
//!                                                           # component answers in the first 10 iterations only
//! ```
//!
//! A path in it is relative to the file. A run with the mock clock is deterministic.
//!
//! A setting that has no effect in the run is refused with an error that names it: an unknown key, a value out of its
//! range, a setting that needs another one, a device, network or unit that does not exist. An event the run ends
//! before is reported.
//!
//! A problem solved by iteration (`poisson`) takes the events too: a step is one iteration there. While a device is
//! missing the other parts go on without the global component's correction, and `W_DEGRADED` is reported until the
//! plan was switched. `inputs`, `--record`, and `--verify-single` together with such events are refused
//! (`E_MODE_UNSUPPORTED`).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::clock::{Clock, MockClock, SystemClock, NS_PER_S};
use crate::commands::{Input, PartitionSettings};
use crate::device_map::DeviceMapInput;
use crate::error::{Json, SplitError};
use crate::builtin_run::Arithmetic;
use crate::exec::ExchangeTable;
use crate::heal::{partition_with_fallbacks, HealSettings, Recovery, RunStats};
use crate::heal_live::LiveRun;
use crate::heal_run::{BuiltinStepper, CountingStepper, Drops, Fault, HealRun, Progress, Stepper};
use crate::matching::Demand;
use crate::plan::{PartitionPlan, Partitioned};
use crate::record::{first_difference, replay as replay_record, Record};
use crate::yaml::{Node, Value};

impl Stepper for std::boxed::Box<dyn Stepper> {
    fn needs_global(&self) -> bool {
        (**self).needs_global()
    }
    fn delivers(&self) -> bool {
        (**self).delivers()
    }
    fn other_way(&self, step: u64, state: &[f64], table: &ExchangeTable) -> bool {
        (**self).other_way(step, state, table)
    }
    fn sent_fluxes(&self, state: &[f64], table: &ExchangeTable) -> Result<Vec<crate::multirate_run::SentFlux>, SplitError> {
        (**self).sent_fluxes(state, table)
    }
    fn step_received(&self, view: &[f64], table: &dyn Fn() -> ExchangeTable, received: &[crate::multirate_run::SentFlux]) -> Option<Result<Vec<f64>, SplitError>> {
        (**self).step_received(view, table, received)
    }
    fn step_delivering(&self, step: u64, plan: &PartitionPlan, demand: &Demand, table: &ExchangeTable, deliver: crate::oprun::Deliver<'_>) -> Option<Result<Vec<f64>, SplitError>> {
        (**self).step_delivering(step, plan, demand, table, deliver)
    }
    fn lost(&self, step: u64, saved: u64) {
        (**self).lost(step, saved)
    }
    fn units(&self) -> usize {
        (**self).units()
    }
    fn width(&self) -> usize {
        (**self).width()
    }
    fn initial(&self) -> Vec<f64> {
        (**self).initial()
    }
    fn accepts(&self, plan: &PartitionPlan) -> Result<(), SplitError> {
        (**self).accepts(plan)
    }
    fn step(&self, step: u64, state: &[f64], table: &ExchangeTable) -> Result<Vec<f64>, SplitError> {
        (**self).step(step, state, table)
    }
    fn fixed_boundary(&self, unit: usize) -> Vec<f64> {
        (**self).fixed_boundary(unit)
    }
    fn step_plan(&self, step: u64, state: &[f64], table: &ExchangeTable, plan: &PartitionPlan, demand: &Demand) -> Result<(Vec<f64>, bool), SplitError> {
        (**self).step_plan(step, state, table, plan, demand)
    }
    fn step_seconds(&self) -> Option<crate::rational::Rational> {
        (**self).step_seconds()
    }
    fn goes_on_without_all(&self) -> bool {
        (**self).goes_on_without_all()
    }
    fn stateless(&self) -> bool {
        (**self).stateless()
    }
    fn round(&self, value: f64) -> f64 {
        (**self).round(value)
    }
    fn bits(&self) -> u32 {
        (**self).bits()
    }
    fn flip(&self, value: f64, bit: u32) -> f64 {
        (**self).flip(value, bit)
    }
    fn corrects(&self, step: u64) -> bool {
        (**self).corrects(step)
    }
    fn step_realtime(&self, step: u64, state: &[f64], flight: Option<crate::heal_run::Flight>, table: &ExchangeTable, arrivals: &[Option<u64>]) -> Option<Result<(Vec<f64>, crate::heal_run::Flight), SplitError>> {
        (**self).step_realtime(step, state, flight, table, arrivals)
    }
    fn corrected(&self, step: u64) -> bool {
        (**self).corrected(step)
    }
    fn take_inputs(&self, inputs: &[(usize, f64)]) -> bool {
        (**self).take_inputs(inputs)
    }
    fn step_own(&self, step: u64, state: &[f64], around: &crate::heal_run::Around<'_>) -> Option<Result<crate::heal_run::Own, SplitError>> {
        (**self).step_own(step, state, around)
    }
    fn replay_own(&self, step: &crate::record::StepRecord, state: &[f64]) -> Option<Result<Vec<f64>, SplitError>> {
        (**self).replay_own(step, state)
    }
    fn step_realtime_plan(
        &self,
        step: u64,
        state: &[f64],
        flight: Option<crate::heal_run::Flight>,
        table: &ExchangeTable,
        arrivals: &[Option<u64>],
        plan: &PartitionPlan,
        demand: &Demand,
        summary: &crate::heal_run::SummaryArrival<'_>,
    ) -> Option<Result<(Vec<f64>, crate::heal_run::Flight), SplitError>> {
        (**self).step_realtime_plan(step, state, flight, table, arrivals, plan, demand, summary)
    }
}

/// The clock of a command: the mock one or the machine's.
#[derive(Clone)]
enum AnyClock {
    Mock(MockClock),
    System(SystemClock),
}

impl Clock for AnyClock {
    fn now_ns(&self) -> u64 {
        match self {
            AnyClock::Mock(c) => c.now_ns(),
            AnyClock::System(c) => c.now_ns(),
        }
    }
}

fn read(path: &Path) -> Result<String, SplitError> {
    std::fs::read_to_string(path).map_err(|e| SplitError::io(path, &e))
}

fn bad(place: &str, why: impl Into<String>) -> SplitError {
    SplitError::bad_input(place.to_string(), why.into())
}

// ---- small readers of YAML -------------------------------------------------------------------------------------

fn yaml(path: &Path) -> Result<Node, SplitError> {
    crate::yaml::parse(&read(path)?).map_err(|e| bad(&std::format!("{} line {}", path.display(), e.line), e.reason))
}

fn key<'a>(node: &'a Node, name: &str) -> Option<&'a Node> {
    match &node.value {
        Value::Map(m) => m.iter().find(|(k, _)| k == name).map(|(_, v)| v),
        _ => None,
    }
}

fn text(node: &Node) -> Option<&str> {
    match &node.value {
        Value::Scalar { text, .. } => Some(text),
        _ => None,
    }
}

fn items(node: &Node) -> &[Node] {
    match &node.value {
        Value::Seq(s) => s,
        _ => &[],
    }
}

fn number<T: std::str::FromStr>(node: &Node, name: &str, place: &str) -> Result<Option<T>, SplitError> {
    match key(node, name) {
        None => Ok(None),
        Some(v) => text(v).and_then(|t| t.parse::<T>().ok()).map(Some).ok_or_else(|| bad(&std::format!("{place}: {name} (line {})", v.line), "a number is expected")),
    }
}

/// A node written as YAML on one line.
fn yaml_text(node: &Node) -> String {
    match &node.value {
        Value::Null => "null".to_string(),
        // (a number stays a number)
        Value::Scalar { text, quoted: false } if !text.is_empty() && text.chars().all(|c| c.is_ascii_alphanumeric() || "+-._/".contains(c)) => text.clone(),
        Value::Scalar { text, .. } => std::format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\"")),
        Value::Seq(items) => std::format!("[{}]", items.iter().map(yaml_text).collect::<Vec<_>>().join(", ")),
        Value::Map(items) => std::format!("{{{}}}", items.iter().map(|(k, v)| std::format!("{k}: {}", yaml_text(v))).collect::<Vec<_>>().join(", ")),
    }
}

fn seconds_ns(node: &Node, name: &str, place: &str) -> Result<Option<u64>, SplitError> {
    match number::<f64>(node, name, place)? {
        Some(s) if !(s >= 0.0 && s.is_finite()) => Err(bad(&std::format!("{place}: {name}"), std::format!("a time of 0 s or more, not {s}"))),
        s => Ok(s.map(|s| (s * NS_PER_S as f64).round() as u64)),
    }
}

/// The text of a setting; `E_BAD_INPUT` if it is a list or a mapping.
fn word<'a>(node: &'a Node, name: &str, place: &str) -> Result<Option<&'a str>, SplitError> {
    key(node, name).map(|v| text(v).ok_or_else(|| bad(&std::format!("{place}: {name} (line {})", v.line), "one value is expected, not a list or a mapping"))).transpose()
}

/// The items of a list; `E_BAD_INPUT` if the setting is something else.
fn list_of<'a>(node: &'a Node, name: &str, place: &str) -> Result<&'a [Node], SplitError> {
    match key(node, name) {
        None => Ok(&[]),
        Some(Node { value: Value::Seq(s), .. }) => Ok(s),
        Some(v) => Err(bad(&std::format!("{place}: {name} (line {})", v.line), "a list is expected")),
    }
}

/// `E_BAD_INPUT` if `node` is no mapping, or has a key that is not one of `known`: a setting without effect is
/// refused, not passed over.
fn only(node: &Node, known: &[&str], place: &str) -> Result<(), SplitError> {
    let Value::Map(map) = &node.value else { return Err(bad(place, "a mapping is expected")) };
    match map.iter().find(|(k, _)| !known.contains(&k.as_str())) {
        Some((k, _)) => Err(bad(place, std::format!("{k:?} has no effect here; the keys are {}", known.join(", ")))),
        None => Ok(()),
    }
}

// ---- dyne partition ---------------------------------------------------------------------------------------------

/// The self-healing settings of a `dyne partition` command line; `None` if it names none of them (then the split
/// is the ordinary one, without fallback plans).
pub fn heal_of(recovery: Option<&str>, checkpoint_interval: Option<u64>, replicas: Option<u64>, allow_no_fallback: bool, global_replica: bool) -> Result<Option<HealSettings>, SplitError> {
    if recovery.is_none() && checkpoint_interval.is_none() && replicas.is_none() && !allow_no_fallback && !global_replica {
        return Ok(None);
    }
    let mut heal = HealSettings { allow_no_fallback, global_replica, ..HealSettings::default() };
    if let Some(r) = recovery {
        heal.recovery = Some(Recovery::from_name(r).ok_or_else(|| bad("--recovery", std::format!("rollback, reconstruct or none, not {r:?}")))?);
    }
    if let Some(c) = checkpoint_interval {
        if c == 0 {
            return Err(bad("--checkpoint-interval", "at least 1"));
        }
        heal.checkpoint_interval = c;
    }
    if let Some(r) = replicas {
        heal.replicas = r as usize;
    }
    Ok(Some(heal))
}

/// What is done when a device is lost: `take_over` (`false`) or `go_on` (`true`, [`HealSettings::go_on`]).
pub(crate) fn on_loss(value: &str, place: &str) -> Result<bool, SplitError> {
    match value {
        "take_over" => Ok(false),
        "go_on" => Ok(true),
        _ => Err(bad(place, std::format!("take_over or go_on, not {value:?}"))),
    }
}

/// The settings of a split for a run in which nobody takes over what a lost device computed.
pub fn going_on() -> HealSettings {
    HealSettings { go_on: true, ..unasked() }
}

/// An inference of a divided model and a training step need every part.
fn needs_all_parts(what: &str) -> SplitError {
    SplitError::mode_unsupported("on_loss: go_on", std::format!("{what} needs the values of every part, so it cannot go on without one; on_loss: take_over is possible"))
}

/// Up to so many devices, a split comes with a plan for the loss of each without being asked.
pub const ALWAYS_UP_TO: usize = 100;

/// The settings of self-healing a split with `settings` over so many devices is prepared with; `None`: no plans for
/// the loss of a device are made. Always up to [`ALWAYS_UP_TO`] devices, above only on request, since there is one plan
/// per device.
pub fn prepares_with(settings: &PartitionSettings, devices: usize) -> Option<HealSettings> {
    settings.heal.clone().or_else(|| settings.fallback_plans.unwrap_or(devices <= ALWAYS_UP_TO).then(unasked))
}

/// The settings of a split that nobody asked to prepare for a loss: plans, nothing saved, and a device whose loss
/// leaves no plan is a warning (`W_NO_FALLBACK`).
fn unasked() -> HealSettings {
    HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, ..HealSettings::default() }
}

/// What was done for the loss of a device, for the text of `dyne partition`; the same is a decision of the plan.
fn prepared_note(plan: &PartitionPlan, input: &Input, settings: &PartitionSettings) -> String {
    let (n, single) = (plan.fallbacks.len(), plan.single_points.len());
    let mut s = std::format!("fallback plans for the loss of a device: {n} of {}{}", n + single, if n > 0 { ", in fallback/" } else { "" });
    if single > 0 {
        s += &std::format!("; without a plan for {}", plan.single_points.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(", "));
    }
    s += &match &plan.checkpoint {
        Some(c) => std::format!("; the state is saved every {} steps", c.interval_steps),
        None if plan.guarantees.recovery.is_some() => "; the state of a lost part is made up from its neighbours".to_string(),
        None if settings.task != "train" && matches!(input, Input::Network { .. } | Input::Onnx { .. } | Input::Operators { .. }) => "; one inference leaves no state to save for the next".to_string(),
        // (advice only where the option would be taken and was not refused already)
        None if settings.heal.is_some() || settings.recompute != 0 => "; no state is saved".to_string(),
        None => "; no state is saved (--recovery rollback saves it)".to_string(),
    };
    s
}

fn note_decision(text: String, evidence: Vec<(String, String)>) -> crate::plan::Decision {
    crate::plan::Decision { interface: None, rule: "REQ-HEAL-1".to_string(), source: std::vec!["device".to_string()], evidence, alternatives: Vec::new(), text }
}

/// Writes into the plan of a split without fallback plans that it has none, and why.
fn note_unprepared(plan: &mut PartitionPlan, devices: usize, choice: Option<bool>) {
    let why = if choice.is_some() { "--fallback-plans never".to_string() } else { std::format!("{devices} devices, and they are made without being asked for up to {ALWAYS_UP_TO}") };
    let text = std::format!("no fallback plans were made beforehand ({why}): `dyne run --runtime` makes its own when it starts, where it can. --fallback-plans always makes one per device");
    plan.decisions.push(note_decision(text, std::vec![("fallback_plans".to_string(), "0".to_string()), ("devices".to_string(), devices.to_string())]));
}

/// The line of `dyne partition` about the loss of a device.
pub fn loss_line(plan: &PartitionPlan) -> Option<String> {
    plan.decisions.iter().find(|d| d.rule == "REQ-HEAL-1" && d.evidence.first().is_some_and(|e| e.0 == "fallback_plans")).map(|d| std::format!("{}\n", d.text))
}

/// The run under self-healing does not balance what the parts exchange yet ([`crate::balance`]): it refuses such a plan
/// instead of running it without its global model.
fn balance_goes_on(plan: &PartitionPlan) -> Result<(), SplitError> {
    match &plan.global {
        Some(g) if g.kind == crate::balance::KIND => Err(SplitError::mode_unsupported("--runtime", "a global model that balances what the parts exchange (--convert-mode solvers) runs without --runtime only, so far")),
        _ => Ok(()),
    }
}

/// Whether `dyne run --runtime` can go on with a problem's plan after a loss, as far as the solver and the devices'
/// number formats decide it.
fn problem_goes_on(plan: &PartitionPlan, file: &crate::problem_file::ProblemFile) -> Result<(), SplitError> {
    balance_goes_on(plan)?;
    if file.kind == "poisson" {
        return crate::formats::one_float(plan, "the self-healing solve of \"poisson\"").map(|_| ());
    }
    let what = std::format!("the self-healing run of \"{}\"", file.kind);
    if file.kind != "advection_upwind" {
        crate::heal_run::builtin_goes_on(file)?;
    } else if plan.mode == "realtime" {
        crate::realtime_run::transport_solver(file)?;
    }
    crate::formats::one_float(plan, &what).map(|_| ())
}

/// What `dyne partition` says when the fallback plans are for other programs only, because
/// `dyne run --runtime` cannot go on with this plan after a loss; empty otherwise, and when `dyne run` refuses the
/// plan altogether, which [`crate::formats::note`] says.
pub fn run_note(plan: &PartitionPlan, input: &Input, settings: &PartitionSettings) -> String {
    if plan.fallbacks.is_empty() {
        return String::new();
    }
    let goes_on = match input {
        Input::Problem { file, .. } if crate::formats::problem_run(plan, &file.kind).is_ok() => problem_goes_on(plan, file),
        Input::Network { .. } if plan.mode == "realtime" => Err(SplitError::mode_unsupported(plan.mode.clone(), "inferences under --runtime are for a plan of the synchronous mode (`exact`)")),
        _ if settings.task == "train" && settings.recompute != 0 => Err(SplitError::mode_unsupported("--recompute", "training under self-healing keeps every value: split without --recompute")),
        _ => Ok(()),
    };
    let Err(e) = goes_on else { return String::new() };
    let reason = match &e.details {
        crate::error::Json::Object(o) => match o.get("reason") {
            Some(crate::error::Json::Str(s)) => s.clone(),
            _ => e.message.clone(),
        },
        _ => e.message.clone(),
    };
    std::format!("note: `dyne run --runtime` cannot go on with this split after the loss of a device: {reason}\n")
}

/// The files that say how a split was prepared, for a directory the library writes: `healing.yaml` without the options of
/// a command, and the split's settings where they are not the defaults.
pub(crate) fn kept_files(settings: &PartitionSettings, devices: usize) -> Vec<(String, Vec<u8>)> {
    let Some(heal) = prepares_with(settings, devices) else { return Vec::new() };
    let mut files = std::vec![("healing.yaml".to_string(), healing_part(&heal).into_bytes())];
    files.extend(crate::verify_rules::settings_file(settings).map(|(name, text)| (name, text.into_bytes())));
    files
}

/// The text of `healing.yaml`: the settings a later `dyne run` needs to make the same plans again. Where the directory
/// and the device map were is not among them: the same split gives the same bytes anywhere.
pub(crate) fn healing_yaml(heal: &HealSettings, options: &[(&str, &str)], flags: &[&str]) -> String {
    let q = |s: &str| std::format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
    let options: Vec<&(&str, &str)> = options.iter().filter(|(k, v)| crate::sn::kept::keeps(k, v)).collect();
    let mut s = healing_part(heal);
    s += if options.is_empty() { "partition_options: []\n" } else { "partition_options:\n" };
    for (k, v) in options {
        s += &std::format!("  - [{}, {}]\n", q(k), q(v));
    }
    s += &std::format!("partition_flags: [{}]\n", flags.iter().map(|f| q(f)).collect::<Vec<_>>().join(", "));
    s
}

/// The settings of self-healing in `healing.yaml`.
fn healing_part(heal: &HealSettings) -> String {
    let mut s = String::from("version: 1\n");
    s += &std::format!("recovery: {}\n", heal.recovery.map_or("default", Recovery::name));
    s += &std::format!("checkpoint_interval: {}\nreplicas: {}\nallow_no_fallback: {}\n", heal.checkpoint_interval, heal.replicas, heal.allow_no_fallback);
    if heal.global_replica {
        s += "global_replica: true\n";
    }
    if heal.go_on {
        s += "on_loss: go_on\n";
    }
    s
}

/// [`crate::commands::partition`]: the split and, where the settings or the default ask for it, the plans for the loss of
/// each device. Their files go to `files`, `(relative path, content)`, one plan after the other as they are made, so
/// that none has to be held ([`crate::heal::Files`]).
pub fn partition_into(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings, files: crate::heal::Files) -> Result<Partitioned, SplitError> {
    if settings.heal.is_some() && settings.fallback_plans == Some(false) {
        return Err(bad("--fallback-plans", "never, and the options of self-healing ask for the plans"));
    }
    if settings.heal.is_some() && settings.recompute != 0 {
        return Err(SplitError::mode_unsupported("--recompute", "training under self-healing keeps every value: give --recompute without the options of self-healing"));
    }
    if let (Input::Operators { graph, .. }, "train") = (input, settings.task.as_str()) {
        // (once, before the first split: the file is read for it)
        crate::operator_train::are_finite(graph)?;
    }
    if settings.heal.as_ref().is_some_and(|h| h.go_on) && (settings.task == "train" || matches!(input, Input::Network { .. } | Input::Onnx { .. } | Input::Operators { .. })) {
        return Err(needs_all_parts(if settings.task == "train" { "a training step" } else { "an inference of a divided model" }));
    }
    let count = devices.map.devices.len();
    let Some(heal) = prepares_with(settings, count) else {
        let mut part = partition_plain(input, devices, settings)?;
        note_unprepared(&mut part.plan, count, settings.fallback_plans);
        return Ok(part);
    };
    let mut part = crate::heal::partition_with_fallback_files(input, devices, settings, &heal, files)?;
    let plan = &mut part.plan;
    if heal.go_on {
        let text = "nobody takes over what a lost device computes (--on-loss go_on): no fallback plans were made and no state is saved, its neighbours go on with its last values, and it computes its parts again when it is back".to_string();
        plan.decisions.push(note_decision(text, std::vec![("fallback_plans".to_string(), "0".to_string()), ("devices".to_string(), count.to_string())]));
        return Ok(part);
    }
    let (made, devices_in_all) = (plan.fallbacks.len().to_string(), (plan.fallbacks.len() + plan.single_points.len()).to_string());
    plan.decisions.push(note_decision(prepared_note(plan, input, settings), std::vec![("fallback_plans".to_string(), made), ("devices".to_string(), devices_in_all)]));
    Ok(part)
}

/// `dyne partition` without fallback plans: the ordinary split, except that with `--allow-suspended` a graph
/// given directly leaves out the units no device can take ([`crate::suspend`]) in place of the usual error.
fn partition_plain(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings) -> Result<Partitioned, SplitError> {
    match input {
        Input::Graph { graph } if settings.allow_suspended => {
            let split_graph = |g: &crate::coupling::CouplingGraph, d: &DeviceMapInput| crate::commands::partition_alone(&Input::Graph { graph: g.clone() }, d, settings);
            let suspend = crate::heal::Suspend { graph, matcher: crate::heal::matcher_of(settings), split: &split_graph };
            Ok(crate::heal::partition_observed(devices, &devices.resource()?, &|d| crate::commands::partition_alone(input, d, settings), Some(&suspend))?.0)
        }
        _ => crate::commands::partition_alone(input, devices, settings),
    }
}

// ---- dyne verify --plan -----------------------------------------------------------------------------------------

/// `dyne verify out/ --plan <file>`: checks a fallback plan of an output directory. `E_PLAN_INVALID` naming what
/// is wrong.
pub fn verify_plan(dir: &Path, relative: &str) -> Result<String, SplitError> {
    let invalid = |place: &str, why: String| SplitError::plan_invalid("REQ-HEAL-1", place.to_string(), why);
    let main = PartitionPlan::from_json(&read(&dir.join("plan.json"))?)?;
    let Some((device, _)) = main.fallbacks.iter().find(|(_, p)| p == relative) else {
        return Err(invalid("fallbacks", std::format!("the plan of the output directory names no fallback plan {relative:?}")));
    };
    let plan = PartitionPlan::from_json(&read(&dir.join(relative))?)?;
    let graph = crate::dcg::read_file(&dir.join("graph.dcg")).map_err(SplitError::from)?;
    plan.verify(&Demand::from_graph(&graph))?;
    // (`resource.yaml` itself changes while the plan runs; `device.yaml` is the user's)
    let devices = DeviceMapInput::from_yaml(&read(&dir.join("device.yaml"))?)?;
    let Some(resource) = crate::heal::resource_without(&devices, device, &plan.input.devices_sha256)? else {
        return Err(invalid("input.devices_sha256", std::format!("it is not the hash of the resource.yaml that device.yaml gives with {device} not alive")));
    };
    for p in &plan.parts {
        match resource.devices.iter().find(|d| d.id == p.device) {
            Some(d) if d.observed.alive => {}
            _ => return Err(invalid(&std::format!("parts[{}].device", p.id), std::format!("device {} is lost or not in device.yaml", p.device))),
        }
    }
    Ok(std::format!("{relative}: the plan without {device} is valid: {} parts, {} interfaces\n", plan.parts.len(), plan.interfaces.len()))
}

/// Whether what the runtime file names is there: the units of its inputs, its networks, and its devices (in the
/// device map of the directory or in one an event puts in its place). `flow`: whether the problem has a flow.
fn check_names(rt: &Runtime, devices: &DeviceMapInput, units: usize, flow: bool) -> Result<(), SplitError> {
    if rt.global_until.is_some() {
        return Err(bad("runtime: stop_global_actor", "only a problem solved by iteration (poisson) has a global component that can stop alone"));
    }
    if let Some(k) = rt.given.iter().find(|k| k.starts_with("flow_turn_")).filter(|_| !flow) {
        return Err(bad(&std::format!("runtime: {k}"), "it has no effect: the problem has no flow"));
    }
    if let Some((u, _)) = rt.inputs.iter().find(|x| x.0 >= units) {
        return Err(bad("runtime: inputs", std::format!("there is no unit {u}; the units are 0 to {}", units.saturating_sub(1))));
    }
    let mut maps = std::vec![devices.map.clone()];
    for e in &rt.events {
        if let Action::DeviceYaml(p) = &e.action {
            // (a map that cannot be read is an event of its own: the run goes on with the last one and reports it)
            if let Ok(m) = read(p).and_then(|t| DeviceMapInput::from_yaml(&t)) {
                maps.push(m.map);
            } else if !p.exists() {
                return Err(bad(&e.place, std::format!("there is no file {}", p.display())));
            }
        }
    }
    for e in &rt.events {
        if let Action::Beat(_, crate::keeper::Heartbeat { declares: Some(d), .. }) = &e.action {
            let with: Vec<_> = maps.iter().map(|m| d.onto(m)).collect();
            if let Some(Err(e2)) = with.iter().find(|_| with.iter().all(|m| m.is_err())) {
                return Err(bad(&e.place, e2.message.clone()));
            }
            maps.extend(with.into_iter().flatten());
        }
    }
    let network = |id: &str, place: &str| -> Result<(), SplitError> {
        let known = maps.iter().any(|m| m.networks.iter().any(|n| n.id == id));
        known.then_some(()).ok_or_else(|| bad(place, std::format!("there is no network {id:?}")))
    };
    let device = |id: &str, place: &str| -> Result<(), SplitError> {
        let known = maps.iter().any(|m| m.devices.iter().any(|d| d.id == id));
        known.then_some(()).ok_or_else(|| bad(place, std::format!("there is no device {id:?}")))
    };
    if let Some(n) = &rt.drops.network {
        network(n, "runtime: drop_network")?;
    }
    for e in &rt.events {
        match &e.action {
            Action::Stop(d) | Action::Start(d) | Action::Hold(d, _) => device(d, &e.place)?,
            // a heartbeat may come from a device nobody listed: it is counted and changes nothing
            Action::Beat(..) => {}
            Action::LoseMessages(n, _) | Action::Strength(n, _) => network(n, &e.place)?,
            Action::DeviceYaml(_) => {}
        }
    }
    for (n, d, place) in &rt.receivers {
        device(d, place)?;
        if !maps.iter().any(|m| m.networks.iter().any(|x| &x.id == n && x.devices.contains(d))) {
            return Err(bad(place, std::format!("device {d:?} is not on the network {n:?}")));
        }
    }
    Ok(())
}

// ---- dyne run --runtime -----------------------------------------------------------------------------------------

/// What `dyne run` was given for a run under self-healing.
#[derive(Clone, Debug, Default)]
pub struct RunArgs {
    pub steps: Option<u64>,
    pub runtime: Option<PathBuf>,
    pub stats: Option<PathBuf>,
    pub record: Option<PathBuf>,
    pub verify_single: bool,
    /// For a directory of the task `train`: the rate, the batch. `training_options`: the names of
    /// these options that were given. An inference takes the seed and the ranges; anything else refuses all of them.
    pub training: crate::commands::TrainSettings,
    pub training_options: Vec<String>,
}

enum Action {
    Stop(String),
    Start(String),
    Hold(String, u64),
    DeviceYaml(PathBuf),
    LoseMessages(String, u64),
    Beat(String, crate::keeper::Heartbeat),
    Strength(String, crate::rational::Rational),
}

struct Event {
    /// Fires once step `step` has finished, or once the clock shows `at_ns`.
    step: Option<u64>,
    at_ns: Option<u64>,
    action: Action,
    done: bool,
    /// The clock when it fired.
    fired_ns: u64,
    /// Where it stands in the file and what it is, for messages.
    place: String,
}

struct Runtime {
    /// The names of the settings the file gives.
    given: Vec<String>,
    mock: bool,
    step_ns: u64,
    drops: Drops,
    inputs: Vec<(usize, f64)>,
    events: Vec<Event>,
    /// `(step, unit or part, is part, fault, place)`.
    faults: Vec<(u64, usize, bool, Fault, String)>,
    /// `to_device` of the events that lose messages: `(network, device, place)`.
    receivers: Vec<(String, String, String)>,
    /// `on_loss`, if the file says it: nobody takes over.
    go_on: Option<bool>,
    /// Messages count as heartbeats, and a device is lost after this many steps without one.
    lost_after_steps: Option<u64>,
    /// Realtime mode: seconds every message takes more than its way's latency.
    message_delay_s: crate::rational::Rational,
    /// A converted controller: other devices can use the sensors and motors of a lost one.
    sensors_reachable: bool,
    /// An iterated solve: the global component's actor stops after so many iterations.
    global_until: Option<u64>,
}

fn runtime_of(path: Option<&Path>, heal: &mut HealSettings) -> Result<Runtime, SplitError> {
    let mut rt = Runtime { given: Vec::new(), mock: true, step_ns: NS_PER_S / 100, drops: Drops::default(), inputs: Vec::new(), events: Vec::new(), faults: Vec::new(), receivers: Vec::new(), go_on: None, lost_after_steps: None, message_delay_s: crate::rational::Rational::ZERO, sensors_reachable: false, global_until: None };
    let Some(path) = path else { return Ok(rt) };
    let place = path.display().to_string();
    let root = yaml(path)?;
    let Value::Map(map) = &root.value else { return Err(bad(&place, "a mapping of settings is expected")) };
    const KNOWN: [&str; 24] = ["heartbeats", "lost_after_steps", "on_loss", "message_delay_s", "sensors_from_other_devices", "move_threshold_m", "flow_turn_degrees", "flow_turn_steps", "version", "clock", "step_s", "heartbeat_interval_s", "heartbeat_timeout_s", "poll_interval_s", "switch_margin_steps", "summary_interval", "drop_rate", "seed", "drop_pattern", "n", "drop_network", "inputs", "events", "undelivered_limit"];
    if let Some((k, v)) = map.iter().find(|(k, _)| !KNOWN.contains(&k.as_str())) {
        return Err(bad(&std::format!("{place} line {}", v.line), std::format!("unknown setting {k:?}")));
    }
    rt.given = map.iter().map(|(k, _)| k.clone()).collect();
    if let Some(v) = word(&root, "version", &place)?.filter(|v| *v != "1") {
        return Err(bad(&std::format!("{place}: version"), std::format!("this version of dyne reads version 1, not {v:?}")));
    }
    match word(&root, "clock", &place)? {
        None | Some("mock") => {}
        Some("system") => rt.mock = false,
        Some(other) => return Err(bad(&place, std::format!("clock: mock or system, not {other:?}"))),
    }
    if let Some(ns) = seconds_ns(&root, "step_s", &place)? {
        if !rt.mock {
            return Err(bad(&std::format!("{place}: step_s"), "it sets the mock clock's time per round and has no effect with clock: system"));
        }
        rt.step_ns = ns.max(1);
    }
    if let Some(ns) = seconds_ns(&root, "heartbeat_interval_s", &place)? {
        heal.heartbeat_interval_ns = ns.max(1);
    }
    heal.heartbeat_timeout_ns = seconds_ns(&root, "heartbeat_timeout_s", &place)?.or(heal.heartbeat_timeout_ns);
    let given = |k: &str| key(&root, k).is_some();
    rt.lost_after_steps = match word(&root, "heartbeats", &place)? {
        None | Some("own") if given("lost_after_steps") => return Err(bad(&std::format!("{place}: lost_after_steps"), "it has no effect without heartbeats: messages; heartbeat_timeout_s is for heartbeats of their own")),
        None | Some("own") => None,
        Some("messages") => {
            if given("heartbeat_interval_s") {
                return Err(bad(&std::format!("{place}: heartbeat_interval_s"), "it has no effect with heartbeats: messages, which come with every step"));
            }
            if given("lost_after_steps") && given("heartbeat_timeout_s") {
                return Err(bad(&std::format!("{place}: lost_after_steps"), "it and heartbeat_timeout_s say the same: give one of them"));
            }
            Some(number::<u64>(&root, "lost_after_steps", &place)?.unwrap_or(3)).filter(|_| !given("heartbeat_timeout_s"))
        }
        Some(other) => return Err(bad(&std::format!("{place}: heartbeats"), std::format!("own or messages, not {other:?}"))),
    };
    if rt.lost_after_steps == Some(0) {
        return Err(bad(&std::format!("{place}: lost_after_steps"), "at least 1"));
    }
    if let Some(n) = rt.lost_after_steps {
        heal.count_messages(n, rt.step_ns);
    } else if word(&root, "heartbeats", &place)? == Some("messages") {
        (heal.messages_count, heal.heartbeat_interval_ns) = (true, 0);
    }
    if let Some(ns) = seconds_ns(&root, "poll_interval_s", &place)? {
        heal.poll_interval_ns = ns.max(1);
    }
    heal.switch_margin_steps = number(&root, "switch_margin_steps", &place)?.unwrap_or(heal.switch_margin_steps);
    heal.summary_interval = number(&root, "summary_interval", &place)?.unwrap_or(heal.summary_interval);
    heal.undelivered_limit = number(&root, "undelivered_limit", &place)?.unwrap_or(heal.undelivered_limit);
    if let Some(m) = number::<f64>(&root, "move_threshold_m", &place)? {
        if !(m > 0.0 && m.is_finite()) {
            return Err(bad(&std::format!("{place}: move_threshold_m"), std::format!("a distance above 0 m, not {m}")));
        }
        heal.move_threshold_m = m;
    }
    heal.flow_turn_degrees = number(&root, "flow_turn_degrees", &place)?.unwrap_or(heal.flow_turn_degrees);
    heal.flow_turn_steps = number(&root, "flow_turn_steps", &place)?.unwrap_or(heal.flow_turn_steps);
    rt.go_on = word(&root, "on_loss", &place)?.map(|v| on_loss(v, &std::format!("{place}: on_loss"))).transpose()?;
    if let Some(d) = word(&root, "message_delay_s", &place)? {
        rt.message_delay_s = crate::rational::Rational::parse(d).ok_or_else(|| bad(&std::format!("{place}: message_delay_s"), std::format!("seconds, 0 or more, not {d:?}")))?;
    }
    rt.sensors_reachable = match word(&root, "sensors_from_other_devices", &place)? {
        None | Some("false") => false,
        Some("true") => true,
        Some(other) => return Err(bad(&std::format!("{place}: sensors_from_other_devices"), std::format!("true or false, not {other:?}"))),
    };
    rt.drops.rate = number(&root, "drop_rate", &place)?.unwrap_or(0.0);
    rt.drops.seed = number(&root, "seed", &place)?.unwrap_or(0);
    if !(0.0..=1.0).contains(&rt.drops.rate) {
        return Err(bad(&std::format!("{place}: drop_rate"), std::format!("a number from 0 to 1, not {}", rt.drops.rate)));
    }
    match word(&root, "drop_pattern", &place)? {
        None => {}
        Some("every_nth") => rt.drops.every_nth = Some(number::<u64>(&root, "n", &place)?.filter(|n| *n > 0).ok_or_else(|| bad(&place, "drop_pattern: every_nth needs n, at least 1"))?),
        Some(other) => return Err(bad(&place, std::format!("drop_pattern: every_nth, not {other:?}"))),
    }
    rt.drops.network = word(&root, "drop_network", &place)?.map(str::to_string);
    // settings that only say how another one works
    for (name, needs) in [("n", &["drop_pattern"][..]), ("seed", &["drop_rate"]), ("drop_network", &["drop_rate", "drop_pattern"])] {
        if key(&root, name).is_some() && needs.iter().all(|k| key(&root, k).is_none()) {
            return Err(bad(&std::format!("{place}: {name}"), std::format!("it has no effect without {}", needs.join(" or "))));
        }
    }
    for i in list_of(&root, "inputs", &place)? {
        only(i, &["unit", "add"], &std::format!("{place} line {}: inputs", i.line))?;
        let unit = number::<usize>(i, "unit", &place)?.ok_or_else(|| bad(&place, "an input needs unit"))?;
        rt.inputs.push((unit, number::<f64>(i, "add", &place)?.ok_or_else(|| bad(&place, "an input needs add"))?));
    }
    // every kind of event with the keys that go with it
    const EVENTS: [(&str, &[&str]); 9] = [
        ("stop_device", &["step", "at_s"]),
        ("start_device", &["step", "at_s"]),
        ("hold_heartbeat", &["step", "at_s", "for_s"]),
        ("flip_bit", &["step", "unit", "part"]),
        ("device_yaml", &["step", "at_s"]),
        ("lose_messages", &["step", "at_s", "network", "to_device"]),
        ("heartbeat", &["step", "at_s", "pos", "zone", "declares", "networks"]),
        ("observe_strength", &["step", "at_s", "network"]),
        ("stop_global_actor", &["after_iteration"]),
    ];
    for e in list_of(&root, "events", &place)? {
        let at = std::format!("{place} line {}", e.line);
        let kinds: Vec<&(&str, &[&str])> = EVENTS.iter().filter(|(k, _)| key(e, k).is_some()).collect();
        let (kind, with) = match kinds.as_slice() {
            [one] => **one,
            [] => return Err(bad(&at, std::format!("an event is one of {}", EVENTS.map(|x| x.0).join(", ")))),
            more => return Err(bad(&at, std::format!("one event holds one of {}; write them as events of their own", more.iter().map(|x| x.0).collect::<Vec<_>>().join(", ")))),
        };
        let keys: Vec<&str> = std::iter::once(kind).chain(with.iter().copied()).collect();
        only(e, &keys, &std::format!("{at}: {kind}"))?;
        for k in keys.iter().filter(|k| !["pos", "declares", "networks"].contains(*k)) {
            word(e, k, &at)?;
        }
        let name = |k: &str| key(e, k).and_then(text).map(str::to_string);
        if kind == "stop_global_actor" {
            if name(kind).as_deref() != Some("true") {
                return Err(bad(&std::format!("{at}: {kind}"), "true is the only value"));
            }
            if rt.global_until.is_some() {
                return Err(bad(&std::format!("{at}: {kind}"), "the actor stops once; the file says so twice"));
            }
            rt.global_until = Some(number::<u64>(e, "after_iteration", &at)?.ok_or_else(|| bad(&at, "stop_global_actor needs after_iteration"))?);
            continue;
        }
        let step = number::<u64>(e, "step", &at)?;
        let at_ns = seconds_ns(e, "at_s", &at)?;
        if step.is_none() && at_ns.is_none() {
            return Err(bad(&at, "an event needs step or at_s"));
        }
        if step.is_some() && at_ns.is_some() {
            return Err(bad(&at, "an event has step or at_s, not both"));
        }
        let when = step.map_or_else(|| std::format!("at {} s", at_ns.unwrap_or(0) as f64 / NS_PER_S as f64), |s| std::format!("after step {s}"));
        let what = std::format!("{at}: {kind} {when}");
        if let Some(bit) = number::<u32>(e, "flip_bit", &at)?.filter(|_| kind == "flip_bit") {
            if bit > 63 {
                return Err(bad(&std::format!("{at}: flip_bit"), std::format!("a value has the bits 0 to 63, not {bit}")));
            }
            let step = step.ok_or_else(|| bad(&at, "flip_bit needs step"))?;
            match (number::<usize>(e, "unit", &at)?, number::<usize>(e, "part", &at)?) {
                (Some(u), None) => rt.faults.push((step, u, false, Fault::FlipBit(bit), what)),
                (None, Some(p)) => rt.faults.push((step, p, true, Fault::FlipBit(bit), what)),
                _ => return Err(bad(&at, "flip_bit needs unit or part")),
            }
            continue;
        }
        let action = if let Some(d) = name("stop_device") {
            Action::Stop(d)
        } else if let Some(d) = name("start_device") {
            Action::Start(d)
        } else if let Some(d) = name("hold_heartbeat") {
            Action::Hold(d, seconds_ns(e, "for_s", &at)?.ok_or_else(|| bad(&at, "hold_heartbeat needs for_s"))?)
        } else if let Some(f) = name("device_yaml") {
            Action::DeviceYaml(path.parent().unwrap_or(Path::new(".")).join(f))
        } else if let Some(n) = number::<u64>(e, "lose_messages", &at)? {
            Action::LoseMessages(name("network").ok_or_else(|| bad(&at, "lose_messages needs network"))?, n)
        } else if let Some(d) = name("heartbeat") {
            let pos = match key(e, "pos").map(items) {
                None => None,
                Some([x, y, z]) => {
                    let c = |n: &Node| text(n).and_then(crate::device_map::Signed::parse).ok_or_else(|| bad(&at, "pos holds three numbers"));
                    Some([c(x)?, c(y)?, c(z)?])
                }
                Some(_) => return Err(bad(&at, "pos holds three numbers")),
            };
            let declares = match (key(e, "declares"), list_of(e, "networks", &at)?) {
                (None, []) => None,
                (None, _) => return Err(bad(&std::format!("{at}: networks"), "it has no effect without declares: the networks a device joins on")),
                (Some(_), []) => return Err(bad(&std::format!("{at}: declares"), "a device that joins says which networks it is on (networks: [...])")),
                (Some(items), networks) => {
                    let networks = networks.iter().map(|n| text(n).map(str::to_string).ok_or_else(|| bad(&std::format!("{at}: networks"), "names of networks are expected"))).collect::<Result<Vec<_>, _>>()?;
                    Some(crate::keeper::Declaration::new(&d, &yaml_text(items), networks).map_err(|e| bad(&std::format!("{at}: declares"), e.message))?)
                }
            };
            Action::Beat(d, crate::keeper::Heartbeat { pos, zone: name("zone"), declares })
        } else if let Some(v) = name("observe_strength") {
            let strength = crate::rational::Rational::parse(&v).filter(|r| *r <= crate::rational::Rational::ONE).ok_or_else(|| bad(&at, "observe_strength is a number from 0 to 1"))?;
            Action::Strength(name("network").ok_or_else(|| bad(&at, "observe_strength needs network"))?, strength)
        } else {
            return Err(bad(&at, std::format!("{kind} cannot be read")));
        };
        if let (Action::LoseMessages(net, _), Some(d)) = (&action, name("to_device")) {
            rt.receivers.push((net.clone(), d, at.clone()));
        }
        rt.events.push(Event { step, at_ns, action, done: false, fired_ns: 0, place: what });
    }
    Ok(rt)
}

/// The settings of [`healing_of`] as the split used them, which depend on the task ([`HealSettings::for_split`]) and on
/// whether there is state at all ([`HealSettings::for_input`]).
fn healing_used(dir: &Path, plan: &PartitionPlan) -> Result<HealSettings, SplitError> {
    let (heal, settings, _) = healing_of(dir, plan)?;
    let mut heal = heal.for_split(&PartitionSettings { task: plan.task.clone(), ..settings })?;
    if plan.task != "train" && (dir.join("model.dynm").exists() || crate::commands::onnx_of(dir)?.is_some()) {
        heal.recovery = Some(Recovery::None);
    }
    Ok(heal)
}

/// Whether the state of a lost part is made up from its neighbours' in a directory with `healing.yaml`.
pub(crate) fn reconstructs(dir: &Path, plan: &PartitionPlan) -> Result<bool, SplitError> {
    Ok(healing_used(dir, plan)?.recovery_in(&plan.mode) == Recovery::Reconstruct)
}

/// How a directory made for the loss of a device saves the parts' state; `None` for any other directory.
pub(crate) fn saves_of(dir: &Path, plan: &PartitionPlan) -> Result<Option<crate::verify_rules::Saves>, SplitError> {
    if !dir.join("healing.yaml").exists() {
        return Ok(None);
    }
    let settings = healing_used(dir, plan)?;
    let recovery = settings.recovery_in(&plan.mode);
    Ok(Some(crate::verify_rules::Saves { settings, rollback: recovery == Recovery::Rollback, none: recovery == Recovery::None }))
}

/// How the state of the converted model in `dir` is saved; `None` if nothing is.
pub(crate) fn saving_of(dir: &Path) -> Result<Option<HealSettings>, SplitError> {
    if !dir.join("healing.yaml").exists() {
        return Ok(None);
    }
    let plan = PartitionPlan::from_json(&read(&dir.join("plan.json"))?)?;
    Ok(Some(healing_of(dir, &plan)?.0).filter(|h| h.recovery == Some(Recovery::Rollback)))
}

/// What `healing.yaml` of an output directory says. A directory made without self-healing: nothing saved, no error for
/// a device without a fallback plan, and the settings its `plan` was split with.
fn healing_of(dir: &Path, plan: &PartitionPlan) -> Result<(HealSettings, PartitionSettings, bool), SplitError> {
    let (heal, mut settings, prepared) = healing_stated(dir, plan)?;
    // the solver of `--actor` is not among the settings that are kept: it is in the modules themselves
    settings.actor = crate::part_module::given_solver(dir, plan)?;
    Ok((heal, settings, prepared))
}

fn healing_stated(dir: &Path, plan: &PartitionPlan) -> Result<(HealSettings, PartitionSettings, bool), SplitError> {
    let path = dir.join("healing.yaml");
    // the settings of the split, kept beside the plan when they are not the defaults
    let beside_the_plan = || -> Result<PartitionSettings, SplitError> {
        let kept = dir.join(crate::verify_rules::SETTINGS_FILE);
        let text = if kept.exists() { Some(read(&kept)?) } else { None };
        crate::verify_rules::split_settings(plan, text.as_deref())?.ok_or_else(|| {
            SplitError::plan_invalid("REQ-HEAL-5", "input.config_sha256", std::format!("the plan was made with other settings than the defaults, and the directory does not say which ({} is missing); make it again with `dyne partition`", crate::verify_rules::SETTINGS_FILE))
        })
    };
    if !path.exists() {
        return Ok((HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, ..HealSettings::default() }, beside_the_plan()?, false));
    }
    let place = path.display().to_string();
    let root = yaml(&path)?;
    match key(&root, "version").and_then(text) {
        Some("1") => {}
        v => return Err(bad(&std::format!("{place}: version"), std::format!("this build reads version 1, not {}", v.unwrap_or("a file without one")))),
    }
    let mut heal = HealSettings::default();
    heal.recovery = match key(&root, "recovery").and_then(text) {
        None | Some("default") => None,
        Some(r) => Some(Recovery::from_name(r).ok_or_else(|| bad(&place, "recovery"))?),
    };
    heal.checkpoint_interval = number(&root, "checkpoint_interval", &place)?.unwrap_or(heal.checkpoint_interval);
    heal.replicas = number(&root, "replicas", &place)?.unwrap_or(heal.replicas);
    heal.allow_no_fallback = key(&root, "allow_no_fallback").and_then(text) == Some("true");
    heal.global_replica = key(&root, "global_replica").and_then(text) == Some("true");
    heal.go_on = key(&root, "on_loss").and_then(text) == Some("go_on");
    if key(&root, "partition_options").is_none() {
        // written by the library, which has no command line to keep
        return Ok((heal, beside_the_plan()?, true));
    }
    let mut options: Vec<(String, String)> = Vec::new();
    for pair in key(&root, "partition_options").map(items).unwrap_or(&[]) {
        match items(pair) {
            [k, v] => options.push((text(k).unwrap_or("").to_string(), text(v).unwrap_or("").to_string())),
            _ => return Err(bad(&place, "partition_options holds pairs")),
        }
    }
    let flags: Vec<String> = key(&root, "partition_flags").map(items).unwrap_or(&[]).iter().filter_map(|f| text(f).map(str::to_string)).collect();
    let options: Vec<(&str, &str)> = options.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let flags: Vec<&str> = flags.iter().map(String::as_str).collect();
    Ok((heal, crate::commands::partition_settings(&options, &flags)?, true))
}

fn number_json(x: f64) -> String {
    if x.is_finite() {
        std::format!("{x:?}")
    } else {
        "null".to_string()
    }
}

/// The statistics of a run as JSON, on one line.
///
/// Keys: `steps`, `steps_computed`, `values_sha256`, `values` (the same names as the plain run's statistics), `step_sha256` (one per step: the hash of the
/// state after it), `step_max` (one per step: the largest value after it), `switches[] = {step, at_s, cause, device, to, revision, changed, moved_units, devices, plan}` (`device`: the device the cause names; `devices`: the devices that run the plan from `step` on, each of which switched at that step; `plan`:
/// the file of the plan that was put in place, relative to the output directory; null when nothing changed),
/// `rewrites[] = {revision, at_s, cause, subject}`, `rollbacks[] = {noticed_at_step, to_step}`,
/// `reconstructed[] = {part, step}`, `degraded[] = {from_step, until_step, reason, units}`, `checkpoints`, `checkpoint_bytes`,
/// `interfaces[] = {id, resent, missed}`, `sums_resent` (sums for the global component and corrections from it that were lost and sent again in the
/// synchronous mode), `resend_wait_s` (how long the steps waited for what was sent again: per lost message the latency of its path, there and back), `bad_device_maps`, `direction_switches` (the steps from which interfaces
/// exchanged the other way because the flow reversed), `flow_resplits` (how many times the split was made again
/// because the flow's mean direction stayed turned; each is also in `switches` with the cause `flow_turned`), `traffic` (bytes per second
/// per network and in total, of the division, beside the plan's computed figure for gathering everything on one device: [`RunStats::traffic`]), `without_effect` (events the run ended before), `strangers` (heartbeats of devices the device map does not list,
/// by their name), `losses[] = {device, stopped_at_s, noticed_at_s, after_s, step}` (every time a device was taken as lost; `stopped_at_s` is null
/// where it was running and only nothing was heard from it), `status[] = {code, step, at_s, message}`, `late_steps[] = {plan, plan_from_step, part, device, not_computed,
/// on_older_values}` ([`crate::heal::LateSteps`]), `exchanged[] = {plan, plan_from_step, interface, from, to, exchanges, bytes}`
/// ([`crate::heal::Exchanged`]), `single_device_format` (the number format of the one device the run is compared with; null
/// for a model with a format of its own).
pub fn stats_json(stats: &RunStats, record: &Record, state: &[f64], plans: &[(usize, String)]) -> String {
    let s = |x: &str| Json::Str(x.to_string()).to_json();
    let secs = |ns: u64| number_json(ns as f64 / NS_PER_S as f64);
    let list = |v: Vec<String>| std::format!("[{}]", v.join(","));
    let mut out = String::from("{");
    out += &std::format!("\"steps\":{},\"steps_computed\":{},", stats.steps, stats.steps_computed);
    out += &std::format!("\"values_sha256\":{},", s(&crate::sha256::sha256_hex(&state.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())));
    out += &std::format!("\"values\":{},", list(state.iter().map(|x| number_json(*x)).collect()));
    out += &std::format!("\"step_sha256\":{},", list(record.steps.iter().map(|st| s(&st.state_sha256)).collect()));
    out += &std::format!("\"step_max\":{},", list(record.steps.iter().map(|st| number_json(st.largest)).collect()));
    let switches = stats.switches.iter().enumerate().map(|(k, w)| {
        let plan = plans.iter().find(|p| p.0 == k).map_or("null".to_string(), |p| s(&p.1));
        std::format!(
            "{{\"step\":{},\"at_s\":{},\"cause\":{},\"device\":{},\"to\":{},\"revision\":{},\"changed\":{},\"moved_units\":{},\"devices\":{},\"plan\":{plan}}}",
            w.step,
            secs(w.at_ns),
            s(w.cause.name()),
            w.cause.subject().map_or("null".to_string(), s),
            s(if w.to == crate::heal::SwitchTo::Fallback { "fallback" } else { "rebuilt" }),
            w.revision,
            w.changed,
            w.moved_units,
            list(w.devices.iter().map(|d| s(d)).collect())
        )
    });
    out += &std::format!("\"switches\":{},", list(switches.collect()));
    let rewrites = stats.rewrites.iter().map(|r| std::format!("{{\"revision\":{},\"at_s\":{},\"cause\":{},\"subject\":{}}}", r.revision, secs(r.at_ns), s(r.cause.name()), r.cause.subject().map_or("null".to_string(), s)));
    out += &std::format!("\"rewrites\":{},", list(rewrites.collect()));
    out += &std::format!("\"rollbacks\":{},", list(stats.rollbacks.iter().map(|r| std::format!("{{\"noticed_at_step\":{},\"to_step\":{}}}", r.noticed_at_step, r.to_step)).collect()));
    out += &std::format!("\"reconstructed\":{},", list(stats.reconstructed.iter().map(|r| std::format!("{{\"part\":{},\"step\":{}}}", r.part, r.step)).collect()));
    let degraded = stats.degraded.iter().map(|d| {
        std::format!("{{\"from_step\":{},\"until_step\":{},\"reason\":{},\"units\":{}}}", d.from_step, d.until_step.map_or("null".to_string(), |u| u.to_string()), s(&d.reason), list(d.units.iter().map(|u| u.to_string()).collect()))
    });
    out += &std::format!("\"degraded\":{},", list(degraded.collect()));
    out += &std::format!("\"checkpoints\":{},", list(stats.checkpoints.iter().map(|c| c.to_string()).collect()));
    out += &std::format!("\"checkpoint_bytes\":{},", list(stats.checkpoint_bytes.iter().map(|c| c.to_string()).collect()));
    out += &std::format!("\"interfaces\":{},", list(stats.interfaces.iter().map(|i| std::format!("{{\"id\":{},\"resent\":{},\"missed\":{}}}", i.0, i.1, i.2)).collect()));
    out += &std::format!("\"sums_resent\":{},\"resend_wait_s\":{},", stats.sums_resent, secs(stats.resend_wait_ns));
    out += &std::format!("\"bad_device_maps\":{},", stats.bad_device_maps);
    out += &std::format!("\"direction_switches\":{},", list(stats.direction_switches.iter().map(|c| c.to_string()).collect()));
    out += &std::format!("\"flow_resplits\":{},", stats.switches.iter().filter(|w| w.cause == crate::heal::Cause::FlowTurned).count());
    out += &std::format!("\"traffic\":{},", stats.traffic.as_ref().map_or("null".to_string(), crate::plan::Traffic::to_json));
    out += &std::format!("\"strangers\":{{{}}},", stats.strangers.iter().map(|(id, n)| std::format!("{}:{n}", s(id))).collect::<Vec<_>>().join(","));
    let losses = stats.losses.iter().map(|l| {
        let (stopped, after) = l.stopped_ns.map_or(("null".to_string(), "null".to_string()), |t| (secs(t), secs(l.noticed_ns - t)));
        std::format!("{{\"device\":{},\"stopped_at_s\":{stopped},\"noticed_at_s\":{},\"after_s\":{after},\"step\":{}}}", s(&l.device), secs(l.noticed_ns), l.step)
    });
    out += &std::format!("\"losses\":{},", list(losses.collect()));
    out += &std::format!("\"without_effect\":{},", list(stats.without_effect.iter().map(|e| s(e)).collect()));
    let status = stats.warnings.iter().map(|w| std::format!("{{\"code\":{},\"step\":{},\"at_s\":{},\"message\":{}}}", s(&w.code), w.step, secs(w.at_ns), s(&w.message)));
    out += &std::format!("\"status\":{},", list(status.collect()));
    let late = stats.late_steps.iter().map(|l| std::format!("{{\"plan\":{},\"plan_from_step\":{},\"part\":{},\"device\":{},\"not_computed\":{},\"on_older_values\":{}}}", l.plan, l.plan_from_step, l.part, s(&l.device), l.not_computed, l.on_older_values));
    out += &std::format!("\"late_steps\":{},", list(late.collect()));
    let exchanged = stats.exchanged.iter().map(|e| std::format!("{{\"plan\":{},\"plan_from_step\":{},\"interface\":{},\"from\":{},\"to\":{},\"exchanges\":{},\"bytes\":{}}}", e.plan, e.plan_from_step, e.interface, e.from, e.to, e.exchanges, e.bytes));
    out += &std::format!("\"exchanged\":{},", list(exchanged.collect()));
    out += &std::format!("\"single_device_format\":{}}}\n", stats.single_device_format.as_deref().map_or("null".to_string(), s));
    out
}

/// The lines about the parts that were behind, and about devices that were taken as lost though they ran.
fn late_text(stats: &RunStats) -> String {
    let running = stats.losses.iter().filter(|l| l.stopped_ns.is_none()).count();
    let alarms = if running == 0 { String::new() } else { std::format!("{running} times a device was taken as lost that was running: nothing was heard from it in time\n") };
    let late = stats.late_steps.iter().filter(|l| l.not_computed + l.on_older_values > 0);
    late.map(|l| std::format!("part {} on {}, plan from step {}: {} steps not computed, {} steps on an older value\n", l.part, l.device, l.plan_from_step, l.not_computed, l.on_older_values)).fold(alarms, |a, l| a + &l)
}

/// How the line about the comparison of a realtime run with one device begins.
const NEAR_LINE: &str = "relative L2 difference ";

/// Whether the text of a run under self-healing says that it is not the run on one device.
pub(crate) fn differs_from_one_device(text: &str) -> bool {
    // (what one device is said to have computed differs: the same problem, inferences, or converted model)
    text.contains("bit for bit: NO") || text.lines().any(|l| (l.starts_with(NEAR_LINE) || l.contains("; within the tolerance ")) && l.ends_with(": NO"))
}

/// The comparison of a realtime run with one device, as `dyne run` makes it: by the relative L2 difference and the
/// tolerance. `sound`: nothing else speaks against the result.
fn near_text(what: &str, values: &[f64], one: &[f64], tolerance: f64, sound: bool) -> String {
    let error = crate::realtime_run::relative_l2(values, one);
    std::format!("{NEAR_LINE}{what}: {error:e}; within the tolerance {tolerance:e}: {}\n", if error <= tolerance && sound { "yes" } else { "NO" })
}

/// The lines about the places that nobody computed, and nobody took over.
fn left_text(stats: &RunStats, step: &str) -> String {
    let left = stats.degraded.iter().filter(|d| d.reason == crate::heal_run::NOT_TAKEN_OVER);
    left.map(|d| {
        let until = d.until_step.map_or("the end".to_string(), |s| std::format!("{step} {s}"));
        std::format!("not computed from {step} {} to {until}, and not taken over: {}\n", d.from_step, crate::heal::stretches(&d.units))
    })
    .collect()
}

/// How the report of a part that is behind at the end of a run begins ([`HealRun::finish`]).
const ENDED_BEFORE: &str = "the run ended before the loss of device ";

/// The first line of a record's model when its devices computed the problem in `f32`.
const PROBLEM_F32: &str = "problem f32";

/// The word before a voxel file's cells in the first line of a record's model.
const WALLS: &str = " walls ";

/// The model of a problem as a record holds it: a line that names the format and, with a voxel file, its cells
/// ([`cells_text`]), so that a replay needs no other file; then the problem file's text.
fn problem_model(file: &crate::problem_file::ProblemFile, text: &str, arithmetic: Arithmetic) -> String {
    let tag = if arithmetic == Arithmetic::F32 { PROBLEM_F32 } else { "problem" };
    let walls = file.voxel_bytes.as_ref().map_or(String::new(), |b| std::format!("{WALLS}{}", cells_text(b)));
    std::format!("{tag}{walls}\n{text}")
}

/// The problem and the format of a record's model; `None` when it is no problem.
fn problem_of(model: &str) -> Result<Option<(crate::problem_file::ProblemFile, Arithmetic)>, SplitError> {
    let Some((first, text)) = model.split_once('\n') else { return Ok(None) };
    let (tag, walls) = first.split_once(WALLS).map_or((first, None), |(tag, cells)| (tag, Some(cells)));
    let arithmetic = match tag {
        "problem" => Arithmetic::F64,
        PROBLEM_F32 => Arithmetic::F32,
        _ => return Ok(None),
    };
    let mut file = crate::problem_file::parse(text).map_err(SplitError::from)?;
    if let Some(cells) = walls {
        let points = file.instance.grid.iter().map(|&n| n as usize).product();
        let bytes = cells_from(cells, points).ok_or_else(|| bad("record", "the cells of the voxel file are not one byte per grid point, as runs COUNTxBYTE"))?;
        file.apply_voxels(&bytes).map_err(SplitError::from)?;
    }
    Ok(Some((file, arithmetic)))
}

/// The bytes of a voxel file as runs of equal ones: `COUNTxBYTE`, separated by commas.
fn cells_text(bytes: &[u8]) -> String {
    bytes.chunk_by(|a, b| a == b).map(|run| std::format!("{}x{}", run.len(), run[0])).collect::<Vec<_>>().join(",")
}

/// The bytes [`cells_text`] wrote, if there are `points` of them.
fn cells_from(text: &str, points: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for run in text.split(',') {
        let (count, byte) = run.split_once('x')?;
        let (count, byte) = (count.parse::<usize>().ok()?, byte.parse::<u8>().ok()?);
        if count > points - out.len() {
            return None;
        }
        out.resize(out.len() + count, byte);
    }
    (out.len() == points).then_some(out)
}

/// The stepper of a problem file: a built-in solver, or the transport by a flow.
/// `arithmetic` is the format of the devices.
fn problem_stepper(file: &crate::problem_file::ProblemFile, arithmetic: Arithmetic) -> Result<std::boxed::Box<dyn Stepper>, SplitError> {
    if file.kind == "advection_upwind" {
        return Ok(std::boxed::Box::new(crate::heal_run::AdvectionStepper::from_problem(file)?.in_arithmetic(arithmetic)));
    }
    Ok(std::boxed::Box::new(BuiltinStepper { arithmetic, ..BuiltinStepper::from_problem(file)? }))
}

fn velocity_f64(v: &crate::flow_run::Velocity) -> [f64; 3] {
    [0, 1, 2].map(|a| if v.negative[a] { -v.speed[a].to_f64() } else { v.speed[a].to_f64() })
}

/// The input and the stepper of an output directory, with the text that lets a record be replayed alone.
fn model_of(dir: &Path) -> Result<(Input, std::boxed::Box<dyn Stepper>, String, Option<u64>), SplitError> {
    let problem = dir.join("problem.toml");
    if problem.exists() {
        let text = read(&problem)?;
        // read_file also loads the files of initial values and of the shape that the problem names
        let file = crate::problem_file::read_file(&problem).map_err(SplitError::from)?;
        let plan = PartitionPlan::from_json(&read(&dir.join("plan.json"))?)?;
        let arithmetic = match file.kind.as_str() {
            "heat" | "wave" | "vibration" | "lbm" | "advection_upwind" => crate::formats::one_float(&plan, &std::format!("the self-healing run of \"{}\"", file.kind))?,
            _ => Arithmetic::F64,
        };
        let stepper = problem_stepper(&file, arithmetic)?;
        let steps = file.steps;
        let model = problem_model(&file, &text, arithmetic);
        return Ok((Input::Problem { file, text }, stepper, model, Some(steps)));
    }
    // what has a computation of its own is not a graph given directly, whose units only count their steps
    let other = [
        ("a joint tree", dir.join("body.xml").exists()),
        ("a model converted with its weights kept", crate::sn::inherit::is_inherited(dir)),
    ];
    if let Some((what, _)) = other.iter().find(|x| x.1) {
        return Err(SplitError::mode_unsupported("self-healing run", std::format!("{what} cannot yet be run under self-healing; a problem file, a network, an ONNX model (inference and training), and a coupling graph given directly can")));
    }
    let graph = crate::dcg::read_file(&dir.join("graph.dcg")).map_err(SplitError::from)?;
    let stepper = CountingStepper::new(&Demand::from_graph(&graph))?;
    let model = std::format!("counting\n{}", stepper.interval.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
    Ok((Input::Graph { graph }, std::boxed::Box::new(stepper), model, None))
}

/// A run that events can happen to: of a plan that is split again ([`HealRun`]), or of a converted model
/// ([`crate::heal_live::LiveRun`]).
trait Eventful {
    fn keeper(&mut self) -> &mut crate::keeper::ResourceKeeper<AnyClock>;
    fn stats(&self) -> &RunStats;
    fn installed(&self) -> &[(usize, PartitionPlan)];
    fn next_step(&self) -> u64;
    fn step(&mut self) -> Result<Progress, SplitError>;
    fn lose(&mut self, device: &str);
    fn bring_back(&mut self, device: &str);
    fn hold_heartbeats(&mut self, device: &str, until_ns: u64);
    fn lose_messages(&mut self, network: &str, count: u64) -> Result<(), SplitError>;
    fn heartbeat_from(&mut self, device: &str, beat: &crate::keeper::Heartbeat) -> Result<(), SplitError>;
    fn observe_strength(&mut self, network: &str, strength: crate::rational::Rational) -> Result<(), SplitError>;
}

macro_rules! eventful {
    ($run:ident) => {
        fn keeper(&mut self) -> &mut crate::keeper::ResourceKeeper<AnyClock> {
            $run::keeper(self)
        }
        fn stats(&self) -> &RunStats {
            $run::stats(self)
        }
        fn installed(&self) -> &[(usize, PartitionPlan)] {
            $run::installed(self)
        }
        fn next_step(&self) -> u64 {
            $run::next_step(self)
        }
        fn step(&mut self) -> Result<Progress, SplitError> {
            $run::step(self)
        }
        fn lose(&mut self, device: &str) {
            $run::lose(self, device)
        }
        fn bring_back(&mut self, device: &str) {
            $run::bring_back(self, device)
        }
        fn hold_heartbeats(&mut self, device: &str, until_ns: u64) {
            $run::hold_heartbeats(self, device, until_ns)
        }
        fn lose_messages(&mut self, network: &str, count: u64) -> Result<(), SplitError> {
            $run::lose_messages(self, network, count)
        }
        fn heartbeat_from(&mut self, device: &str, beat: &crate::keeper::Heartbeat) -> Result<(), SplitError> {
            $run::heartbeat_from(self, device, beat)
        }
        fn observe_strength(&mut self, network: &str, strength: crate::rational::Rational) -> Result<(), SplitError> {
            $run::observe_strength(self, network, strength)
        }
    };
}

impl<S: Stepper> Eventful for HealRun<'_, AnyClock, S> {
    eventful!(HealRun);
}

impl Eventful for LiveRun<AnyClock> {
    eventful!(LiveRun);
}

/// Lets the events happen that are due when `finished` steps are done and the clock shows `now`.
fn fire<R: Eventful>(run: &mut R, events: &mut [Event], finished: u64, now: u64, source: &RefCell<PathBuf>) -> Result<(), SplitError> {
    for e in events.iter_mut().filter(|e| !e.done) {
        let due = e.step.is_some_and(|s| finished > s) || e.at_ns.is_some_and(|t| now >= t);
        if !due {
            continue;
        }
        (e.done, e.fired_ns) = (true, now);
        match &e.action {
            Action::Stop(d) => run.lose(d),
            Action::Start(d) => run.bring_back(d),
            Action::Hold(d, for_ns) => run.hold_heartbeats(d, now + for_ns),
            Action::DeviceYaml(p) => *source.borrow_mut() = p.clone(),
            Action::LoseMessages(net, count) => run.lose_messages(net, *count)?,
            Action::Beat(d, beat) => run.heartbeat_from(d, beat)?,
            Action::Strength(net, strength) => run.observe_strength(net, *strength)?,
        }
    }
    Ok(())
}

/// The events without effect: the run ended before them, or (another device map) before `device.yaml` was read again.
fn without_effect<R: Eventful>(events: &[Event], run: &mut R) -> Vec<String> {
    let read_ns = run.keeper().last_read_ns();
    let unread = |e: &&Event| e.done && matches!(e.action, Action::DeviceYaml(_)) && read_ns.is_none_or(|t| t < e.fired_ns);
    let ended = events.iter().filter(|e| !e.done).map(|e| e.place.clone());
    ended.chain(events.iter().filter(unread).map(|e| std::format!("{} (device.yaml is read again every poll_interval_s, 1 s by default)", e.place))).collect()
}

/// Refuses the settings of the runtime file that are for a converted controller, which `dyne run --serve` runs.
fn not_served(rt: Runtime) -> Result<Runtime, SplitError> {
    if !rt.mock && rt.lost_after_steps.is_some() {
        return Err(bad("runtime: heartbeats", "with clock: system nothing says how long a step is meant to take: give heartbeat_timeout_s"));
    }
    match rt.given.iter().find(|k| ["message_delay_s", "sensors_from_other_devices"].contains(&k.as_str())) {
        Some(k) => Err(bad(&std::format!("runtime: {k}"), "it is for a controller converted by parts of the body, run with --serve")),
        None => Ok(rt),
    }
}

/// What a runtime file says about the messages of a converted model in the realtime mode ([`crate::sn::realtime`]). Devices that
/// are lost, and the other settings, are for the runs under self-healing and are refused.
pub(crate) fn trouble_of(path: Option<&Path>) -> Result<crate::sn::realtime::Trouble, SplitError> {
    let rt = runtime_of(path, &mut HealSettings::default())?;
    if let Some(k) = rt.given.iter().find(|k| !["version", "message_delay_s", "drop_rate", "seed"].contains(&k.as_str())) {
        return Err(SplitError::mode_unsupported("realtime", std::format!("runtime: {k} has no effect on a converted model in the realtime mode yet; message_delay_s, drop_rate and seed have")));
    }
    Ok(crate::sn::realtime::Trouble { delay_s: Some(rt.message_delay_s), loss: rt.drops.rate, seed: rt.drops.seed })
}

/// `dyne run out/ --runtime …`: the plan of an output directory under self-healing. See the module's description.
pub fn run(dir: &Path, args: &RunArgs) -> Result<String, SplitError> {
    let plan_text = read(&dir.join("plan.json"))?;
    let plan = PartitionPlan::from_json(&plan_text)?;
    balance_goes_on(&plan)?;
    if plan.task == "train" {
        return train_under_healing(dir, args);
    }
    if crate::sn::run::is_converted(dir) {
        return live_under_healing(dir, &plan, args);
    }
    if crate::sn::inherit::is_inherited(dir) {
        return rows_under_healing(dir, &plan, args);
    }
    if dir.join("model.dynm").exists() || crate::commands::onnx_of(dir)?.is_some() {
        return infer_under_healing(dir, &plan, args);
    }
    if let Some(name) = args.training_options.first() {
        return Err(bad(name, "it is for a plan of the task `train`, or for the inferences of a model"));
    }
    let problem = dir.join("problem.toml");
    if problem.exists() {
        let file = crate::problem_file::read_file(&problem).map_err(SplitError::from)?;
        if file.kind == "poisson" {
            return run_iterated(dir, &plan, &file, args);
        }
    }
    let (input, stepper, model, file_steps) = model_of(dir)?;
    let (mut heal, settings, prepared_with_healing) = healing_of(dir, &plan)?;
    let rt = not_served(runtime_of(args.runtime.as_deref(), &mut heal)?)?;
    let steps = args.steps.or(file_steps).ok_or_else(|| bad("--steps", "the number of steps is required for an input without one"))?;
    let device_yaml = dir.join("device.yaml");
    let devices = DeviceMapInput::from_yaml(&read(&device_yaml)?)?;
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal)?;
    // the plans made while running must continue the plan of the directory; an artifact is not part of the split
    // (a part on a microcontroller has a module, which `--actor` may have made from another solver)
    let without_artifacts = |p: &PartitionPlan| {
        let mut p = p.clone();
        for part in p.parts.iter_mut() {
            (part.artifact, part.artifact_sha256) = (None, None);
        }
        p
    };
    let same = without_artifacts(&prepared.partitioned.plan).same_split(&without_artifacts(&plan)) && (!prepared_with_healing || prepared.partitioned.plan.fallbacks == plan.fallbacks);
    if !same {
        return Err(SplitError::plan_invalid("REQ-HEAL-5", "plan.json", "splitting the directory's input again does not give its plan; make the directory with `dyne partition` and its self-healing options"));
    }
    let mock = MockClock::new();
    let clock = if rt.mock { AnyClock::Mock(mock.clone()) } else { AnyClock::System(SystemClock::new()) };
    let expect = stepper.initial();
    if let Some((_, _, _, Fault::FlipBit(bit), place)) = rt.faults.iter().find(|f| matches!(f.3, Fault::FlipBit(b) if b >= stepper.bits())) {
        return Err(bad(place, std::format!("the devices compute in {} bits: a value has the bits 0 to {}, not {bit}", stepper.bits(), stepper.bits() - 1)));
    }
    check_names(&rt, &devices, stepper.units(), matches!(&input, Input::Problem { file, .. } if file.kind == "advection_upwind"))?;
    let settings_ref = &settings;
    // the input the plan is made again from: the directory's, and for a flow the one with the velocity of the
    // moment once the flow has turned
    let current = Rc::new(RefCell::new(input.clone()));
    let splits = current.clone();
    let flow = match &input {
        Input::Problem { file, .. } if file.kind == "advection_upwind" => Some((crate::heal_run::AdvectionStepper::from_problem(file)?, file.clone())),
        _ => None,
    };
    let mut turn = flow.as_ref().map(|(f, _)| crate::flow_turn::FlowTurn::new(velocity_f64(&f.velocity(0)), &heal));
    let mut watched: Option<u64> = None;
    heal.go_on = rt.go_on.unwrap_or(heal.go_on);
    let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), std::boxed::Box::new(move |d| crate::commands::partition_alone(&splits.borrow(), d, settings_ref)))?;
    // a graph given directly can leave units out while running
    if let Input::Graph { graph } = &input {
        run = run.with_suspension(graph.clone(), std::boxed::Box::new(move |g, d| crate::commands::partition_alone(&Input::Graph { graph: g.clone() }, d, settings_ref)));
    }
    let source = Rc::new(RefCell::new(device_yaml));
    let reads = source.clone();
    run.keeper().set_source(std::boxed::Box::new(move || {
        let path = reads.borrow().clone();
        std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))
    }));
    run.keeper().set_output(dir.join("resource.yaml"))?;
    if !rt.inputs.is_empty() {
        let inputs = rt.inputs.clone();
        run = run.with_inputs(std::boxed::Box::new(move |_| inputs.clone()));
    }
    run.set_drops(rt.drops.clone());
    run.wait_for_resends(rt.mock);
    let n = expect.len();
    let first_part = run.plan().part_of_units(n / run.record().width.max(1))?;
    for &(step, x, is_part, fault, _) in &rt.faults {
        let unit = if is_part { first_part.iter().position(|&p| p == x).ok_or_else(|| bad("runtime: flip_bit", std::format!("there is no part {x}")))? } else { x };
        if unit >= first_part.len() {
            return Err(bad("runtime: flip_bit", std::format!("there is no unit {unit}")));
        }
        run.inject(step, unit, fault);
    }
    let mut events = rt.events;
    let mut idle = 0u64;
    while run.next_step() < steps {
        let now = clock.now_ns();
        let finished = run.next_step();
        let fired = fire(&mut run, &mut events, finished, now, &source);
        or_say(&run, fired)?;
        // a flow: once per step, look at the mean direction; when it has stayed turned, split again for it
        if let (Some((f, file)), Some(turn)) = (&flow, turn.as_mut()) {
            if watched != Some(finished) {
                watched = Some(finished);
                let v = f.velocity(finished);
                if turn.observe(velocity_f64(&v)) {
                    let mut file = file.clone();
                    file.instance = v.applied(&file.instance);
                    *current.borrow_mut() = Input::Problem { file, text: String::new() };
                    let made = run.replan(crate::heal::Cause::FlowTurned);
                    or_say(&run, made)?;
                }
            }
        }
        let done = run.step();
        match or_say(&run, done)? {
            Progress::Computed(_) => idle = 0,
            _ => idle += 1,
        }
        if idle > 1_000_000 {
            return Err(SplitError::mode_unsupported("self-healing run", "the run waited a million rounds for a device and nothing changed"));
        }
        if rt.mock {
            mock.advance_ns(rt.step_ns);
        } else if idle > 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    // what the file asked for and the run did not reach
    let mut unreached = without_effect(&events, &mut run);
    unreached.extend(rt.faults.iter().filter(|f| f.0 >= steps).map(|f| f.4.clone()));
    // the plans made while running, readable after the run
    let plans = write_replans(dir, &run, "step")?;
    let last_mode = run.plan().mode.clone();
    let parts = run.plan().parts.len();
    let (mut stats, mut record, state) = run.finish();
    stats.without_effect = unreached.clone();
    let format = matches!(&input, Input::Problem { .. }).then(|| if model.starts_with(PROBLEM_F32) { Arithmetic::F32 } else { Arithmetic::F64 });
    stats.single_device_format = format.map(|f| f.name().to_string());
    record.model = model;
    // the hash and the values printed are those of `dyne run`: one value per unit for wave and vibration (the
    // state also holds the value one step earlier), all of the state otherwise
    let leapfrog = matches!(&input, Input::Problem { file, .. } if file.kind == "wave" || file.kind == "vibration");
    let values: Vec<f64> = if leapfrog { state.iter().step_by(2).copied().collect() } else { state.clone() };
    if let Some(folder) = &args.record {
        std::fs::create_dir_all(folder).map_err(|e| SplitError::io(folder, &e))?;
        crate::error::write_file_atomic(folder.join("record.txt"), record.to_text().as_bytes())?;
    }
    if let Some(path) = &args.stats {
        crate::error::write_file_atomic(path, stats_json(&stats, &record, &values, &plans).as_bytes())?;
    }
    let sha = crate::sha256::sha256_hex(&values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    // (a part whose device was lost too late for an answer did not run to the end)
    let left = stats.degraded.iter().filter(|d| d.reason == crate::heal_run::NOT_TAKEN_OVER && d.until_step.is_none()).count();
    let behind: Vec<&str> = stats.warnings.iter().filter(|w| w.message.starts_with(ENDED_BEFORE)).map(|w| w.message.as_str()).collect();
    let mut text = if behind.len() + left == 0 { std::format!("{parts} parts ran {steps} steps; sha256 of the final values {sha}\n") } else { std::format!("{} of {parts} parts ran {steps} steps; sha256 of the values at the end, some of them old, {sha}\n", parts - (behind.len() + left).min(parts)) };
    text += &left_text(&stats, "step");
    for w in &behind {
        text += &std::format!("{w}\n");
    }
    // (in the synchronous mode a lost message is sent again and changes nothing)
    let missed: u64 = stats.interfaces.iter().map(|i| i.2).sum();
    if missed > 0 {
        text += &std::format!("{missed} messages were lost and not sent again: their receivers went on with older values, so the result can differ from that of a run without losses\n");
    }
    text += &late_text(&stats);
    for (id, n) in &stats.strangers {
        text += &std::format!("{n} heartbeats of {id}, which the device map does not list: ignored\n");
    }
    text += &std::format!("self-healing: {} switches, {} rewrites of resource.yaml, {} steps computed\n", stats.switches.iter().filter(|s| s.changed).count(), stats.rewrites.len(), stats.steps_computed);
    for w in &stats.warnings {
        std::eprintln!("{{\"code\":{},\"message\":{},\"details\":{{\"step\":{}}}}}", Json::Str(w.code.clone()).to_json(), Json::Str(w.message.clone()).to_json(), w.step);
    }
    for e in &unreached {
        text += &std::format!("did not happen, the run ended before it: {e}\n");
        std::eprintln!("{{\"code\":\"E_BAD_INPUT\",\"message\":{},\"details\":{{\"step\":{steps}}}}}", Json::Str(std::format!("the run ended before the event {e}")).to_json());
    }
    if args.verify_single && steps == 0 {
        text += crate::commands::NOTHING_COMPUTED;
    } else if args.verify_single {
        let b = model_of(dir)?.1;
        let (units, w) = (b.units(), b.width());
        let mut reference = b.initial();
        let alone = ExchangeTable { part: std::vec![0; units], parts: 1, flows: Vec::new(), interval: std::vec![1; units] };
        for s in 0..steps {
            for &(u, v) in &rt.inputs {
                reference[u * w] = b.plus(reference[u * w], v);
            }
            reference = b.step(s, &reference, &alone)?;
        }
        if let Some(f) = format.filter(|f| *f == Arithmetic::F32 || last_mode == "realtime") {
            text += &crate::commands::single_device_text(f.name());
        }
        let equal = reference.iter().zip(&state).all(|(a, b)| a.to_bits() == b.to_bits());
        // two runs that blew up in the same way are equal and wrong: that is never a yes
        let (line, finite) = crate::commands::largest_line(&state);
        text += &line;
        if last_mode == "realtime" && matches!(&input, Input::Problem { .. }) {
            // (of wave and vibration the values, not those one step earlier)
            let one: Vec<f64> = if leapfrog { reference.iter().step_by(2).copied().collect() } else { reference };
            let tolerance = plan.guarantees.equivalence_tolerance.map_or(crate::realtime_run::TOLERANCE, |t| t.to_f64());
            text += &near_text("of the final state from one device", &values, &one, tolerance, finite && behind.len() + left == 0);
        } else {
            text += &std::format!("equal to one device bit for bit: {}\n", if equal && finite && behind.len() + left == 0 { "yes" } else { "NO" });
        }
    }
    Ok(text)
}

/// Writes the plans that were put in place while running into `replans/`, and takes away those an earlier run left
/// there. `unit`: what the run counts, for the names. The names with the numbers of their switches.
fn write_replans<R: Eventful>(dir: &Path, run: &R, unit: &str) -> Result<Vec<(usize, String)>, SplitError> {
    let folder = dir.join("replans");
    if let Ok(old) = std::fs::read_dir(&folder) {
        for path in old.flatten().map(|f| f.path()) {
            // (only what a run writes: 0001-step-12.json)
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let number = |t: &str| !t.is_empty() && t.bytes().all(|c| c.is_ascii_digit());
            let ours = name.strip_suffix(".json").map(|n| n.split('-').collect::<Vec<_>>()).is_some_and(|n| matches!(n[..], [k, "step" | "iteration", at] if number(k) && number(at)));
            if ours {
                std::fs::remove_file(&path).map_err(|e| SplitError::io(&path, &e))?;
            }
        }
    }
    let mut plans: Vec<(usize, String)> = Vec::new();
    for (k, p) in run.installed() {
        let name = std::format!("replans/{:04}-{unit}-{}.json", plans.len() + 1, run.stats().switches[*k].step);
        std::fs::create_dir_all(&folder).map_err(|e| SplitError::io(&folder, &e))?;
        crate::error::write_file_atomic(dir.join(&name), p.to_json().as_bytes())?;
        plans.push((*k, name));
    }
    Ok(plans)
}

/// `result`, which `run` gave. If it is an error, what was reported until then is printed first: it often says why.
fn or_say<R: Eventful, T>(run: &R, result: Result<T, SplitError>) -> Result<T, SplitError> {
    if result.is_err() {
        for w in &run.stats().warnings {
            std::eprintln!("{{\"code\":{},\"message\":{},\"details\":{{\"step\":{}}}}}", Json::Str(w.code.clone()).to_json(), Json::Str(w.message.clone()).to_json(), w.step);
        }
    }
    result
}

/// One round of a run with an event file.
fn round<R: Eventful>(run: &mut R, events: &mut [Event], now: u64, source: &Rc<RefCell<PathBuf>>) -> Result<Progress, SplitError> {
    let finished = run.next_step();
    let done = fire(run, events, finished, now, source).and_then(|()| run.step());
    or_say(run, done)
}

/// Runs `steps` steps of `run` with the events of the file, and writes the plans that were put in place. Returns
/// their names with the numbers of their switches, and the events the run ended before.
#[allow(clippy::type_complexity)]
fn drive<R: Eventful>(dir: &Path, run: &mut R, rt: Runtime, clock: &AnyClock, mock: &MockClock, steps: u64) -> Result<(Vec<(usize, String)>, Vec<String>), SplitError> {
    let source = Rc::new(RefCell::new(dir.join("device.yaml")));
    let reads = source.clone();
    run.keeper().set_source(std::boxed::Box::new(move || {
        let path = reads.borrow().clone();
        std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))
    }));
    run.keeper().set_output(dir.join("resource.yaml"))?;
    let mut events = rt.events;
    let mut idle = 0u64;
    while run.next_step() < steps {
        idle = if matches!(round(run, &mut events, clock.now_ns(), &source)?, Progress::Computed(_)) { 0 } else { idle + 1 };
        if idle > 1_000_000 {
            return Err(SplitError::mode_unsupported("self-healing run", "the run waited a million rounds for a device and nothing changed"));
        }
        if rt.mock {
            mock.advance_ns(rt.step_ns);
        } else if idle > 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    let plans = write_replans(dir, run, "step")?;
    Ok((plans, without_effect(&events, run)))
}

/// A directory of `dyne partition --ai-mode structure-native` under `dyne run --runtime`: the converted model is used
/// `--steps` times while its devices change ([`crate::heal_live`]). `--verify-single`: every step is compared with the
/// same model, with the same neighbours, on one device.
fn live_under_healing(dir: &Path, plan: &PartitionPlan, args: &RunArgs) -> Result<String, SplitError> {
    let refuse = |what: &str| Err(SplitError::mode_unsupported("a converted model under --runtime", std::format!("{what} is not possible")));
    if let Some(name) = args.training_options.iter().find(|n| n.as_str() != "--input-seed") {
        return refuse(name);
    }
    if args.record.is_some() {
        return refuse("--record");
    }
    let mut heal = HealSettings::default();
    let rt = not_served(runtime_of(args.runtime.as_deref(), &mut heal)?)?;
    if let Some(k) = rt.given.iter().find(|k| ["inputs", "drop_rate", "drop_pattern", "drop_network", "summary_interval", "switch_margin_steps"].contains(&k.as_str())) {
        return refuse(&std::format!("the setting {k}"));
    }
    if let Some(f) = rt.faults.first() {
        return refuse(&std::format!("the event {}", f.4));
    }
    let devices = DeviceMapInput::from_yaml(&read(&dir.join("device.yaml"))?)?;
    check_names(&rt, &devices, 0, false)?;
    // an earlier run wrote what it observed; a run starts from the state the model was made for
    let made_for = [false, true].into_iter().map(|power| Ok(devices.resource()?.with_power_paths(power))).collect::<Result<Vec<_>, SplitError>>()?;
    if let Some(r) = made_for.iter().find(|r| r.sha256() == plan.input.devices_sha256) {
        crate::error::write_file_atomic(&dir.join("resource.yaml"), r.to_yaml().as_bytes())?;
    }
    let live = crate::sn::live::Live::from_dir(dir)?;
    heal.go_on = rt.go_on == Some(true);
    // (a run in which nobody takes over never goes back)
    let saving = if heal.go_on { None } else { saving_of(dir)? };
    let settings = crate::commands::RunSettings { steps: args.steps, input_seed: args.training.input_seed, ..Default::default() };
    let (first, steps, named) = live.first_input(dir, &settings)?;
    if steps == 0 {
        return Err(bad("--steps", "at least one step"));
    }
    let mut inputs = crate::sn::data::Rng(settings.input_seed);
    // (the first input is the start of the same sequence)
    first.iter().for_each(|_| {
        inputs.next_u64();
    });
    let rate = crate::sn::run::rate_of(dir, plan)?;
    let mock = MockClock::new();
    let clock = if rt.mock { AnyClock::Mock(mock.clone()) } else { AnyClock::System(SystemClock::new()) };
    let mut run = LiveRun::new(live, devices, heal, clock.clone(), first, inputs, rate, steps, args.verify_single)?.with_memory_share(healing_of(dir, plan)?.1.matcher.memory_share).saving(saving)?;
    let (plans, unreached) = drive(dir, &mut run, rt, &clock, &mock, steps)?;
    let overflow = run.not_finite();
    let (values, equal, parts, recurrent) = (run.values().to_vec(), run.equal_to_single(steps), run.plan().parts.len(), run.recurrent());
    let mut stats = run.finish()?;
    stats.without_effect = unreached.clone();
    let sha = crate::sha256::sha256_hex(&values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let mut text = std::format!("converted model ({}): {parts} small models, {steps} steps, {named}\n", plan.kind);
    if steps > 1 {
        text += if recurrent { "every step reads the outputs of the one before\n" } else { "every step has an input of its own\n" };
    }
    text += &std::format!("self-healing: {} switches, {} rewrites of resource.yaml, {} steps computed\n", stats.switches.iter().filter(|s| s.changed).count(), stats.rewrites.len(), stats.steps_computed);
    text += &left_text(&stats, "step");
    for (id, n) in &stats.strangers {
        text += &std::format!("{n} heartbeats of {id}, which the device map does not list: ignored\n");
    }
    for w in &stats.warnings {
        std::eprintln!("{{\"code\":{},\"message\":{},\"details\":{{\"step\":{}}}}}", Json::Str(w.code.clone()).to_json(), Json::Str(w.message.clone()).to_json(), w.step);
    }
    for e in &unreached {
        text += &std::format!("did not happen, the run ended before it: {e}\n");
        std::eprintln!("{{\"code\":\"E_BAD_INPUT\",\"message\":{},\"details\":{{\"step\":{steps}}}}}", Json::Str(std::format!("the run ended before the event {e}")).to_json());
    }
    text += &std::format!("{parts} parts ran {steps} steps; sha256 of the final values {sha}\n");
    if let Some(k) = overflow {
        text += &std::format!("a value after step {k} was not finite: the run did not stay finite, so no comparison of it counts\n");
    }
    if let Some(e) = equal {
        text += &std::format!("equal to the same converted model on one device, every step, bit for bit: {}\n", if e { "yes" } else { "NO" });
    }
    if let Some(path) = &args.stats {
        crate::error::write_file_atomic(path, stats_json(&stats, &Record::new(0, 1, &[], &[]), &values, &plans).as_bytes())?;
    }
    Ok(text)
}

/// A directory with a network or an ONNX model, not for training, under `dyne run --runtime`: `--steps` inferences
/// (1 by default), each of an input of its own ([`crate::heal_infer`]), with the events of the file. With
/// `--verify-single` every answer is compared with one device's.
fn infer_under_healing(dir: &Path, plan: &PartitionPlan, args: &RunArgs) -> Result<String, SplitError> {
    if let Some(name) = args.training_options.iter().find(|n| !["--input-seed", "--input-range"].contains(&n.as_str())) {
        return Err(bad(name, "not possible for inferences under --runtime: their inputs are drawn, with --input-seed and --input-range"));
    }
    let (heal, mut settings, prepared_with_healing) = healing_of(dir, plan)?;
    settings.task = "infer".to_string();
    let input = match crate::commands::onnx_of(dir)? {
        Some(model) => crate::commands::model_input(dir, &model, &settings)?,
        None => Input::read(&dir.join("model.dynm"))?,
    };
    let mut heal = heal.for_input(&input, &settings)?;
    let rt = not_served(runtime_of(args.runtime.as_deref(), &mut heal)?)?;
    let refuse = |what: &str| Err(SplitError::mode_unsupported("inferences under --runtime", std::format!("{what} is not possible")));
    if rt.given.iter().any(|k| k == "inputs") {
        return refuse("the setting inputs (every inference draws its own input)");
    }
    if let Some(f) = rt.faults.first() {
        return refuse(&std::format!("the event {}", f.4));
    }
    if args.record.is_some() {
        return refuse("--record");
    }
    let steps = args.steps.unwrap_or(1);
    if steps == 0 {
        return Err(bad("--steps", "at least one inference"));
    }
    let devices = DeviceMapInput::from_yaml(&read(&dir.join("device.yaml"))?)?;
    let input = crate::commands::with_fixed_grain(&input, &devices, &settings)?.0;
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal)?;
    let made = &prepared.partitioned.plan;
    if !made.same_split(plan) || (prepared_with_healing && made.fallbacks != plan.fallbacks) {
        return Err(SplitError::plan_invalid("REQ-HEAL-5", "plan.json", "splitting the directory's model again does not give its plan; make the directory with `dyne partition` and its self-healing options"));
    }
    check_names(&rt, &devices, prepared.partitioned.demand.units.len(), false)?;
    if rt.go_on == Some(true) {
        return Err(needs_all_parts("an inference of a divided model"));
    }
    let stepper = Rc::new(crate::heal_infer::InferStepper::new(&input, &prepared.partitioned, &args.training)?);
    let mock = MockClock::new();
    let clock = if rt.mock { AnyClock::Mock(mock.clone()) } else { AnyClock::System(SystemClock::new()) };
    let (input_ref, settings_ref) = (&input, &settings);
    let mut run = HealRun::new(prepared, devices, heal, stepper.clone(), clock.clone(), std::boxed::Box::new(move |d| crate::commands::partition_alone(input_ref, d, settings_ref)))?;
    run.set_drops(rt.drops.clone());
    run.wait_for_resends(rt.mock);
    let (plans, unreached) = drive(dir, &mut run, rt, &clock, &mock, steps)?;
    let parts = run.plan().parts.len();
    let (mut stats, record, _) = run.finish();
    stats.traffic = stepper.traffic();
    stats.without_effect = unreached.clone();
    let answers = stepper.answers(steps);
    let mut text = std::format!("inference: {steps} inputs of the seeds from {}\n", args.training.input_seed);
    for (k, a) in answers.iter().enumerate() {
        text += &std::format!("inference {}: sha256 of the outputs {}\n", k + 1, crate::heal_infer::digest(a));
    }
    text += &std::format!("self-healing: {} switches, {} rewrites of resource.yaml, {} steps computed\n", stats.switches.iter().filter(|s| s.changed).count(), stats.rewrites.len(), stats.steps_computed);
    for w in &stats.warnings {
        std::eprintln!("{{\"code\":{},\"message\":{},\"details\":{{\"step\":{}}}}}", Json::Str(w.code.clone()).to_json(), Json::Str(w.message.clone()).to_json(), w.step);
    }
    for e in &unreached {
        text += &std::format!("did not happen, the run ended before it: {e}\n");
        std::eprintln!("{{\"code\":\"E_BAD_INPUT\",\"message\":{},\"details\":{{\"step\":{steps}}}}}", Json::Str(std::format!("the run ended before the event {e}")).to_json());
    }
    let values = answers.concat();
    text += &std::format!("{parts} parts ran {steps} steps; sha256 of the final values {}\n", crate::heal_infer::digest(&values));
    if args.verify_single {
        let mut equal = true;
        for (k, a) in answers.iter().enumerate() {
            let one = stepper.infer(k as u64, None)?.0;
            equal &= one.len() == a.len() && one.iter().zip(a).all(|(x, y)| x.to_bits() == y.to_bits());
        }
        let (line, finite) = crate::commands::largest_line(&values);
        text += &std::format!("{line}equal to one device bit for bit: {}\n", if equal && finite { "yes" } else { "NO" });
    }
    if let Some(path) = &args.stats {
        crate::error::write_file_atomic(path, stats_json(&stats, &record, &values, &plans).as_bytes())?;
    }
    Ok(text)
}

/// A model converted with its weights kept under `dyne run --runtime` ([`crate::heal_rows`]): `--steps` uses of it, each with an input of its own. With
/// `--verify-single` every answer is compared with the original model's on one device, within the conversion's tolerance.
fn rows_under_healing(dir: &Path, plan: &PartitionPlan, args: &RunArgs) -> Result<String, SplitError> {
    let refuse = |what: &str| Err(SplitError::mode_unsupported("a model converted with its weights kept under --runtime", std::format!("{what} is not possible")));
    if let Some(form) = crate::sn::roles::form_of(dir) {
        return refuse(&std::format!("a conversion of the form {form:?} (only one of a message-passing model)"));
    }
    // (what replaces a part of the model belongs to the division it was made for)
    if dir.join("replaced.json").exists() {
        return refuse("a model of which a solver replaces a part");
    }
    if plan.mode != "exact" {
        return refuse("the realtime mode");
    }
    if let Some(name) = args.training_options.iter().find(|n| n.as_str() != "--input-seed") {
        return refuse(name);
    }
    if args.record.is_some() {
        return refuse("--record");
    }
    let mut heal = HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, plans_ahead: false, ..HealSettings::default() };
    let rt = not_served(runtime_of(args.runtime.as_deref(), &mut heal)?)?;
    if rt.go_on == Some(true) {
        return Err(needs_all_parts("a use of this model"));
    }
    if rt.given.iter().any(|k| k == "inputs") {
        return refuse("the setting inputs (every use draws its own)");
    }
    if let Some(f) = rt.faults.first() {
        return refuse(&std::format!("the event {}", f.4));
    }
    let steps = args.steps.unwrap_or(1);
    if steps == 0 {
        return Err(bad("--steps", "at least one use"));
    }
    let devices = DeviceMapInput::from_yaml(&read(&dir.join("device.yaml"))?)?;
    let matcher = healing_of(dir, plan)?.1.matcher;
    let memory_share = matcher.memory_share;
    let moving = crate::sn::inherit::Moving::from_dir(dir, matcher)?;
    let stepper = Rc::new(crate::heal_rows::RowsStepper::new(moving, &devices, args.training.input_seed, args.verify_single)?);
    let splits = stepper.clone();
    let split = move |d: &DeviceMapInput| splits.split(d);
    let prepared = crate::heal::prepare_with(&devices, memory_share, &heal, &split, None)?;
    check_names(&rt, &devices, prepared.partitioned.demand.units.len(), false)?;
    let mock = MockClock::new();
    let clock = if rt.mock { AnyClock::Mock(mock.clone()) } else { AnyClock::System(SystemClock::new()) };
    let mut run = HealRun::new(prepared, devices, heal, stepper.clone(), clock.clone(), std::boxed::Box::new(split))?;
    run.set_drops(rt.drops.clone());
    run.wait_for_resends(rt.mock);
    let (plans, unreached) = drive(dir, &mut run, rt, &clock, &mock, steps)?;
    let parts = run.plan().parts.len();
    let (mut stats, record, _) = run.finish();
    stats.traffic = stepper.traffic();
    stats.without_effect = unreached.clone();
    let (answers, values, worst) = stepper.answers(steps);
    let mut text = std::format!("converted model ({}), weights inherited: {steps} uses, inputs of the seeds from {}\n", plan.kind, args.training.input_seed);
    for (k, sha) in answers.iter().enumerate() {
        text += &std::format!("use {}: sha256 of the outputs {sha}\n", k + 1);
    }
    text += &std::format!("self-healing: {} switches, {} rewrites of resource.yaml, {} steps computed\n", stats.switches.iter().filter(|s| s.changed).count(), stats.rewrites.len(), stats.steps_computed);
    for w in &stats.warnings {
        std::eprintln!("{{\"code\":{},\"message\":{},\"details\":{{\"step\":{}}}}}", Json::Str(w.code.clone()).to_json(), Json::Str(w.message.clone()).to_json(), w.step);
    }
    for e in &unreached {
        text += &std::format!("did not happen, the run ended before it: {e}\n");
        std::eprintln!("{{\"code\":\"E_BAD_INPUT\",\"message\":{},\"details\":{{\"step\":{steps}}}}}", Json::Str(std::format!("the run ended before the event {e}")).to_json());
    }
    text += &std::format!("{parts} parts ran {steps} steps; sha256 of the outputs of the last use {}\n", crate::heal_infer::digest(&values));
    if let Some(worst) = worst {
        let allowed = crate::sn::inherit::TOLERANCE;
        text += &std::format!("against the original model on one device, every use: largest |got - expected| / (1 + |expected|) = {worst:e}");
        // (a conversion that sends less than everything gives another result, and its plan has the measure of it)
        text += &if plan.round_exchange.is_none() { std::format!("; within the tolerance {allowed:e}: {}\n", if worst <= allowed { "yes" } else { "NO" }) } else { " (an approximation: not everything is sent)\n".to_string() };
    }
    if let Some(path) = &args.stats {
        crate::error::write_file_atomic(path, stats_json(&stats, &record, &values, &plans).as_bytes())?;
    }
    Ok(text)
}

/// A directory of the task `train` under `dyne run --runtime`: its training steps with the events of the file
/// ([`crate::heal_train`]). With `--verify-single` and the guarantee `bit_exact`, the loss, the parameters and the optimizer's
/// state after every step are compared with the same step on one device, whatever was lost on the way.
fn train_under_healing(dir: &Path, args: &RunArgs) -> Result<String, SplitError> {
    let (plan, input, devices, settings) = crate::commands::training_of(dir)?;
    let (heal, _, prepared_with_healing) = healing_of(dir, &plan)?;
    let mut heal = heal.for_split(&settings)?;
    let rt = not_served(runtime_of(args.runtime.as_deref(), &mut heal)?)?;
    let refuse = |what: &str| Err(SplitError::mode_unsupported("training under --runtime", std::format!("{what} is not possible")));
    if rt.go_on == Some(true) {
        return Err(needs_all_parts("a training step"));
    }
    if rt.given.iter().any(|k| k == "inputs") {
        return refuse("the setting inputs (a batch is given with --inputs)");
    }
    if let Some(f) = rt.faults.first() {
        return refuse(&std::format!("the event {}", f.4));
    }
    if args.record.is_some() {
        return refuse("--record");
    }
    let bit_exact = settings.train_guarantee.as_deref().unwrap_or("bit_exact") == "bit_exact";
    if args.verify_single && !bit_exact {
        return refuse("--verify-single with the guarantee deterministic (its sums depend on the split, which changes when a device is lost)");
    }
    let steps = args.steps.unwrap_or(1);
    if steps == 0 {
        return Err(bad("--steps", "at least one step"));
    }
    let input = crate::commands::with_fixed_grain(&input, &devices, &settings)?.0;
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal)?;
    let split_only = |p: &PartitionPlan| p.parts.iter().map(|x| x.without_saves()).collect::<Vec<_>>();
    let made = &prepared.partitioned.plan;
    if split_only(made) != split_only(&plan) || made.input != plan.input || (prepared_with_healing && made.fallbacks != plan.fallbacks) {
        return Err(SplitError::plan_invalid("REQ-HEAL-5", "plan.json", "splitting the directory's model again does not give its plan; make the directory with `dyne partition` and its self-healing options"));
    }
    check_names(&rt, &devices, prepared.partitioned.demand.units.len(), false)?;
    let (stepper, header) = crate::heal_train::TrainStepper::new(&input, &prepared.partitioned, &settings, &args.training, heal.checkpoint_interval, args.verify_single || !bit_exact)?;
    let stepper = Rc::new(stepper);
    let mock = MockClock::new();
    let clock = if rt.mock { AnyClock::Mock(mock.clone()) } else { AnyClock::System(SystemClock::new()) };
    let (input_ref, settings_ref) = (&input, &settings);
    let mut run = HealRun::new(prepared, devices, heal, stepper.clone(), clock.clone(), std::boxed::Box::new(move |d| crate::commands::partition_alone(input_ref, d, settings_ref)))?;
    run.set_drops(rt.drops.clone());
    run.wait_for_resends(rt.mock);
    let (plans, unreached) = drive(dir, &mut run, rt, &clock, &mock, steps)?;
    let partitioned = run.prepared().partitioned.clone();
    let (mut stats, record, _) = run.finish();
    stats.traffic = stepper.traffic();
    stats.without_effect = unreached.clone();
    let end = stepper.before(steps).expect("the newest parameters are kept");
    let sha = end.sha256()?;
    let (losses, finite) = stepper.losses(steps);
    let mut text = header;
    for (k, loss) in losses.iter().enumerate() {
        text += &std::format!("step {}: loss before the step {loss:e}\n", k + 1);
    }
    text += &std::format!("sha256 of the parameters after the last step {sha}\n");
    text += &std::format!("self-healing: {} switches, {} rewrites of resource.yaml, {} steps computed\n", stats.switches.iter().filter(|s| s.changed).count(), stats.rewrites.len(), stats.steps_computed);
    for w in &stats.warnings {
        std::eprintln!("{{\"code\":{},\"message\":{},\"details\":{{\"step\":{}}}}}", Json::Str(w.code.clone()).to_json(), Json::Str(w.message.clone()).to_json(), w.step);
    }
    for e in &unreached {
        text += &std::format!("did not happen, the run ended before it: {e}\n");
        std::eprintln!("{{\"code\":\"E_BAD_INPUT\",\"message\":{},\"details\":{{\"step\":{steps}}}}}", Json::Str(std::format!("the run ended before the event {e}")).to_json());
    }
    text += &std::format!("{} parts ran {steps} steps; sha256 of the final values {sha}\n", partitioned.plan.parts.len());
    if !finite {
        text += "a loss, a gradient or a parameter was not finite: the training blew up, so no comparison of it counts\n";
    }
    let differences = stepper.differences(steps);
    let verified = differences.filter(|_| args.verify_single).map(|d| finite && d.2);
    if let (Some((now, worst, _)), false) = (differences, bit_exact) {
        text += &crate::commands::differences_text(&now, &worst);
    }
    if let Some(v) = verified {
        text += &std::format!("equal to one device bit for bit: {}\n", if v { "yes" } else { "NO" });
    }
    if let Some(path) = &args.stats {
        let report = crate::commands::TrainReport { partitioned, losses, parameters_sha256: sha.clone(), verified, difference: differences.map(|d| d.0), largest_difference: differences.map(|d| d.1), largest_step_difference: None, sent: std::vec::Vec::new(), text: String::new() };
        // the statistics of any run under self-healing, with those of the training in front; it has no unit values
        let rest = stats_json(&stats, &record, &[], &plans);
        let rest = rest.replacen(&std::format!("\"values_sha256\":\"{}\"", crate::sha256::sha256_hex(&[])), &std::format!("\"values_sha256\":\"{sha}\""), 1);
        let out = std::format!("{{\"training\":{},{}", report.to_json(&settings).trim_end(), rest.strip_prefix('{').expect("an object"));
        crate::error::write_file_atomic(path, out.as_bytes())?;
    }
    Ok(text)
}

/// A problem solved by iteration (`poisson`) under `dyne run --runtime`: the plan's iteration, in which the
/// global component's actor can stop after a number of iterations (`{after_iteration: K, stop_global_actor:
/// true}`). The parts then go on with their exchange and sweeps alone, without the correction, and the run
/// reports `W_DEGRADED`; it still converges, in more iterations.
///
/// The statistics hold `values`, `values_sha256`, `iterations`, `sweeps`, `converged`, `residual_norm` (the
/// largest residual magnitude at every check), `parts[] = {id, sweeps}`, `global_lost_after`, and `status[]`
/// and `degraded[]` as the other runs have them, counted in iterations.
fn run_iterated(dir: &Path, plan: &PartitionPlan, file: &crate::problem_file::ProblemFile, args: &RunArgs) -> Result<String, SplitError> {
    crate::formats::problem_run(plan, &file.kind)?;
    if file.instance.boundary != crate::template::Boundary::Fixed {
        return Err(SplitError::mode_unsupported("exact", "a poisson problem is solved with the boundary \"fixed\" only (the value outside the grid is 0)"));
    }
    // (a right-hand side that vanishes in 64 bits would end at once, with zeros)
    crate::solvers::check_poisson_source(file)?;
    let mut heal = HealSettings::default();
    let rt = not_served(runtime_of(args.runtime.as_deref(), &mut heal)?)?;
    // what this run cannot do is refused by its name
    let refuse = |what: &str| Err(SplitError::mode_unsupported("a problem solved by iteration under --runtime", std::format!("{what} is not possible")));
    if rt.given.iter().any(|k| k == "inputs") {
        return refuse("the setting inputs (a value added in every iteration has no meaning for the solution)");
    }
    if args.record.is_some() {
        return refuse("--record (a replay of an iteration)");
    }
    if args.steps.is_some_and(|s| s != 1 && s != file.steps) {
        return refuse("--steps other than 1 (one step is one solve)");
    }
    if args.verify_single && rt.global_until.is_some() {
        return refuse("--verify-single together with stop_global_actor");
    }
    if rt.global_until.is_some() && plan.global.is_none() {
        return Err(bad("runtime: stop_global_actor", "the plan has no global component"));
    }
    let changing = rt.given.iter().any(|k| !["version", "events"].contains(&k.as_str())) || !rt.events.is_empty() || !rt.faults.is_empty();
    // (in the realtime mode the messages have their times, whatever happens to the devices)
    if changing || plan.mode == "realtime" {
        // (times of the clock and the heartbeats, and messages sent again, change neither the plan nor the values)
        if args.verify_single && !(rt.events.is_empty() && rt.faults.is_empty()) {
            return refuse("--verify-single together with events of devices (the plan changes, and with it the iteration's bits; the residual says how good the solution is)");
        }
        return iterate_under_healing(dir, plan, file, args, rt, heal, changing);
    }
    let graph = crate::dcg::read_file(&dir.join("graph.dcg")).map_err(SplitError::from)?;
    let demand = Demand::from_graph(&graph);
    let rhs = crate::solvers::poisson_rhs(file);
    let has_global = plan.global.is_some();
    let options = crate::global::GlobalOptions { use_global: has_global, global_until: rt.global_until };
    let solved = crate::global::solve_plan_with(&demand, plan, &rhs, &options)?;
    let sha = crate::sha256::sha256_hex(&solved.values.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let lost = solved.global_lost_after;
    let message = lost.map(|k| std::format!("running with reduced accuracy from iteration {k}: the global component's actor is lost; the parts go on without its correction"));
    if let Some(path) = &args.stats {
        let s = |x: &str| Json::Str(x.to_string()).to_json();
        let list = |v: Vec<String>| std::format!("[{}]", v.join(","));
        let mut out = String::from("{");
        out += &std::format!("\"values_sha256\":{},\"values\":{},", s(&sha), list(solved.values.iter().map(|x| number_json(*x)).collect()));
        out += &std::format!("\"iterations\":{},\"sweeps\":{},\"converged\":{},", solved.iterations, solved.sweeps, solved.converged);
        out += &std::format!("\"residual_norm\":{},", list(solved.residual_history.iter().map(|x| number_json(*x)).collect()));
        out += &std::format!("\"parts\":{},", list(solved.sweeps_per_part.iter().enumerate().map(|(p, n)| std::format!("{{\"id\":{p},\"sweeps\":{n}}}")).collect()));
        out += &std::format!("\"global_lost_after\":{},", lost.map_or("null".to_string(), |k| k.to_string()));
        // one solve is one step of the problem, as in the plan's figures
        let counts = crate::traffic::RunCounts { steps: 1, measured: &solved.measured, summaries: solved.summaries, corrections: solved.corrections };
        let traffic = crate::traffic::measured_traffic_at(plan, &counts, crate::traffic::step_rate(&demand)).ok();
        out += &std::format!("\"traffic\":{},", traffic.as_ref().map_or("null".to_string(), crate::plan::Traffic::to_json));
        match (&message, lost) {
            (Some(m), Some(k)) => {
                out += &std::format!("\"degraded\":[{{\"from_iteration\":{k},\"until_iteration\":null,\"reason\":\"no_global\"}}],");
                out += &std::format!("\"status\":[{{\"code\":\"W_DEGRADED\",\"iteration\":{k},\"message\":{}}}]}}\n", s(m));
            }
            _ => out += "\"degraded\":[],\"status\":[]}\n",
        }
        crate::error::write_file_atomic(path, out.as_bytes())?;
    }
    if let (Some(m), Some(k)) = (&message, lost) {
        std::eprintln!("{{\"code\":\"W_DEGRADED\",\"message\":{},\"details\":{{\"iteration\":{k}}}}}", Json::Str(m.clone()).to_json());
    }
    if let Some(k) = rt.global_until.filter(|_| lost.is_none()) {
        std::eprintln!("{{\"code\":\"E_BAD_INPUT\",\"message\":\"the solve ended before the event stop_global_actor after iteration {k}\",\"details\":{{\"iteration\":{}}}}}", solved.iterations);
    }
    let mut text = std::format!(
        "solved by iteration{}: {} iterations, {} sweeps, residual within the plan's tolerance: {}\n",
        if has_global { " with the global component" } else { "" },
        solved.iterations,
        solved.sweeps,
        if solved.converged { "yes" } else { "NO" }
    );
    if !solved.converged {
        text += &std::format!("{}\n", crate::global::why_not_converged(&demand, plan, &rhs, &solved.values, solved.residual_max)?);
    }
    if let Some(k) = lost {
        text += &std::format!("the global component's actor stopped after iteration {k}; the parts went on without its correction\n");
    }
    text += &std::format!("{} parts ran {} steps; sha256 of the final values {sha}\n", plan.parts.len(), args.steps.unwrap_or(file.steps));
    if args.verify_single {
        // the reference: the same iteration with every value on one device
        text += &same_iteration_text(plan, &demand, &rhs, &solved.values)?;
    }
    Ok(text)
}

/// The comparison of a solve in the synchronous mode with the same iteration on one device.
fn same_iteration_text(plan: &PartitionPlan, demand: &Demand, rhs: &[f64], values: &[f64]) -> Result<String, SplitError> {
    let (tolerance, most) = crate::global::convergence_of(plan);
    let single = if plan.global.is_some() { crate::global::solve_two_level_single(demand, plan, rhs)?.0 } else { crate::global::solve_single_in(crate::formats::one_float(plan, "the solve by iteration")?, demand, rhs, tolerance, most - 1).0 };
    let (line, finite) = crate::commands::largest_line(values);
    let equal = finite && single.iter().zip(values).all(|(a, b)| a.to_bits() == b.to_bits());
    Ok(std::format!("{line}equal to one device bit for bit: {}\n", if equal { "yes" } else { "NO" }))
}

/// [`run_iterated`] with a clock, heartbeats and events: the iteration under the self-healing run
/// ([`crate::heal_run::IterationStepper`]). A step is one iteration, and `step` in an event counts iterations.
/// While a device is missing, the parts that are there go on without the correction (`W_DEGRADED`); the solve is
/// not taken as finished then. The fallback plan ends that. If the state goes back to a save, those iterations are
/// done again and count again. `changing`: the runtime file asks for more than the run as it is.
fn iterate_under_healing(dir: &Path, plan: &PartitionPlan, file: &crate::problem_file::ProblemFile, args: &RunArgs, rt: Runtime, mut heal: HealSettings, changing: bool) -> Result<String, SplitError> {
    let (made_with, settings, prepared_with_healing) = healing_of(dir, plan)?;
    // how the directory was made says what was prepared, the runtime file the times
    heal.recovery = made_with.recovery;
    heal.checkpoint_interval = made_with.checkpoint_interval;
    heal.replicas = made_with.replicas;
    heal.allow_no_fallback = made_with.allow_no_fallback;
    heal.go_on = made_with.go_on;
    heal.global_replica = made_with.global_replica;
    let device_yaml = dir.join("device.yaml");
    let devices = DeviceMapInput::from_yaml(&read(&device_yaml)?)?;
    let input = Input::Problem { file: file.clone(), text: read(&dir.join("problem.toml"))? };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal)?;
    if !(prepared.partitioned.plan.same_split(plan) && (!prepared_with_healing || prepared.partitioned.plan.fallbacks == plan.fallbacks)) {
        return Err(SplitError::plan_invalid("REQ-HEAL-5", "plan.json", "splitting the directory's input again does not give its plan; make the directory with `dyne partition` and its self-healing options"));
    }
    heal.go_on = rt.go_on.unwrap_or(heal.go_on);
    let iteration = crate::global::Iteration::new_in(crate::formats::one_float(plan, "the self-healing solve of \"poisson\"")?, &prepared.partitioned.demand, crate::solvers::poisson_rhs(file))?;
    let units = iteration.units();
    let mut named = rt;
    let global_until = named.global_until.take(); // (checked by the caller: the plan has the component)
    let rt = named;
    check_names(&rt, &devices, units, false)?;
    let actor_stopped = Rc::new(std::cell::Cell::new(false));
    let axes = file.instance.grid.iter().filter(|&&n| n > 1).count();
    let late = Rc::new(crate::heal_run::LateSolve::default());
    let stepper = crate::heal_run::IterationStepper { iteration: iteration.clone(), axes, actor_stopped: actor_stopped.clone(), round_s: Some(crate::commands::round_seconds(plan, file.instance.dt)?), late: late.clone() };
    let realtime = plan.mode == "realtime";
    let (tolerance, max_exchanges) = crate::global::convergence_of(plan);
    let mock = MockClock::new();
    let clock = if rt.mock { AnyClock::Mock(mock.clone()) } else { AnyClock::System(SystemClock::new()) };
    let settings_ref = &settings;
    let input_ref = &input;
    let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), std::boxed::Box::new(move |d| crate::commands::partition_alone(input_ref, d, settings_ref)))?;
    let source = Rc::new(RefCell::new(device_yaml));
    let reads = source.clone();
    run.keeper().set_source(std::boxed::Box::new(move || {
        let path = reads.borrow().clone();
        std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))
    }));
    run.keeper().set_output(dir.join("resource.yaml"))?;
    run.set_drops(rt.drops.clone());
    run.wait_for_resends(rt.mock);
    let first_part = run.plan().part_of_units(units)?;
    for &(step, x, is_part, fault, ref place) in &rt.faults {
        let unit = if is_part { first_part.iter().position(|&p| p == x) } else { Some(x).filter(|u| *u < units) };
        run.inject(step, unit.ok_or_else(|| bad(place, std::format!("there is no {} {x}", if is_part { "part" } else { "unit" })))?, fault);
    }
    let mut events = rt.events;
    let (mut iterations, mut residuals) = (0u64, Vec::new());
    let (mut check, mut idle) = (true, 0u64);
    let converged = loop {
        if check {
            iterations += 1;
            // (the actor answers in the first `global_until` iterations)
            actor_stopped.set(global_until.is_some_and(|k| iterations > k));
            run.count_check();
            let table = run.table();
            // (of the parts that are computed, where nobody takes over the others)
            let (alone, stands) = (!run.without().is_empty(), run.standing_units());
            let (_, within, largest) = iteration.residual_without(run.state(), &table.part, table.parts, tolerance, &|u| alone && stands[u]);
            residuals.push(largest);
            // a part that is missing cannot say that its residual is small. In the realtime mode the sums that arrive
            // say it, in the round itself; without a global component to hear them it is taken from the values here
            let heard = realtime && !alone && !actor_stopped.get() && (run.plan().global.is_some() || run.plan().parts.len() == 1);
            let finished = within && (alone || run.complete()) && !heard;
            if finished || (iterations >= max_exchanges && !realtime) {
                break finished;
            }
        }
        check = matches!(round(&mut run, &mut events, clock.now_ns(), &source)?, Progress::Computed(_));
        if check && realtime && (late.found() || iterations >= max_exchanges) {
            break late.found();
        }
        idle = if check { 0 } else { idle + 1 };
        if idle > 1_000_000 {
            return Err(SplitError::mode_unsupported("self-healing run", "the run waited a million rounds for a device and nothing changed"));
        }
        if rt.mock {
            mock.advance_ns(rt.step_ns);
        }
    };
    let mut unreached = without_effect(&events, &mut run);
    unreached.extend(rt.faults.iter().filter(|f| f.0 >= run.next_step()).map(|f| f.4.clone()));
    let lost = global_until.filter(|&k| iterations > k);
    if global_until.is_some() && lost.is_none() {
        unreached.push("stop_global_actor".to_string());
    }
    let last = run.plan().clone();
    let plans = write_replans(dir, &run, "iteration")?;
    let (mut stats, mut record, state) = run.finish();
    stats.without_effect = unreached.clone();
    let format = crate::formats::one_float(plan, "the self-healing solve of \"poisson\"")?;
    stats.single_device_format = Some(format.name().to_string());
    if late.found() {
        // the round in which the residual was found small has no sweep: it is no step
        stats.steps -= 1;
        stats.steps_computed -= 1;
        record.steps.pop();
    }
    if let Some(k) = lost {
        stats.degraded.push(crate::heal::Degraded { from_step: k, until_step: None, reason: "no_global".to_string(), units: Vec::new() });
        stats.warnings.push(crate::heal::Report { step: k, at_ns: 0, code: "W_DEGRADED".to_string(), message: std::format!("running with reduced accuracy from iteration {k}: the global component's actor is lost; the parts go on without its correction") });
    }
    if let Some(path) = &args.stats {
        // the statistics of any run under self-healing, with those of a solve in front
        let mut out = std::format!("{{\"iterations\":{iterations},\"sweeps\":{},\"converged\":{converged},", stats.steps_computed);
        if realtime && !changing {
            let away = |p: usize| stats.late_steps.iter().filter(|l| l.part == p).map(|l| l.not_computed).sum::<u64>();
            out += &std::format!("\"parts\":[{}],", (0..last.parts.len()).map(|p| std::format!("{{\"id\":{p},\"sweeps\":{}}}", stats.steps_computed - away(p))).collect::<Vec<_>>().join(","));
        }
        out += &std::format!("\"residual_norm\":[{}],", residuals.iter().map(|x| number_json(*x)).collect::<Vec<_>>().join(","));
        out += &std::format!("\"global_lost_after\":{},", lost.map_or("null".to_string(), |k| k.to_string()));
        out += stats_json(&stats, &record, &state, &plans).strip_prefix('{').expect("an object");
        crate::error::write_file_atomic(path, out.as_bytes())?;
    }
    for w in &stats.warnings {
        std::eprintln!("{{\"code\":{},\"message\":{},\"details\":{{\"iteration\":{}}}}}", Json::Str(w.code.clone()).to_json(), Json::Str(w.message.clone()).to_json(), w.step);
    }
    let sha = crate::sha256::sha256_hex(&state.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    let mut text = std::format!(
        "solved by iteration{}: {iterations} iterations, {} sweeps, residual within the plan's tolerance: {}\n",
        if plan.global.is_some() { " with the global component" } else { "" },
        stats.steps_computed,
        if converged { "yes" } else { "NO" }
    );
    if let (false, Some(&residual)) = (converged, residuals.last()) {
        let demand = Demand::from_graph(&crate::dcg::read_file(&dir.join("graph.dcg")).map_err(SplitError::from)?);
        text += &std::format!("{}\n", crate::global::why_not_converged(&demand, &last, &crate::solvers::poisson_rhs(file), &state, residual)?);
    }
    text += &late_text(&stats);
    text += &left_text(&stats, "iteration");
    let left = stats.degraded.iter().filter(|d| d.reason == crate::heal_run::NOT_TAKEN_OVER && d.until_step.is_none()).count();
    if left > 0 {
        text += "the residual is that of the places that were computed, next to the last values of the others\n";
    }
    text += &std::format!("self-healing: {} switches, {} rewrites of resource.yaml\n", stats.switches.iter().filter(|s| s.changed).count(), stats.rewrites.len());
    for e in &unreached {
        text += &std::format!("did not happen, the solve ended before it: {e}\n");
        std::eprintln!("{{\"code\":\"E_BAD_INPUT\",\"message\":{},\"details\":{{\"iteration\":{iterations}}}}}", Json::Str(std::format!("the solve ended before the event {e}")).to_json());
    }
    let ran = if left > 0 { std::format!("{} of {}", last.parts.len() - left, last.parts.len()) } else { last.parts.len().to_string() };
    text += &std::format!("{ran} parts ran {} steps; sha256 of the final values {sha}\n", args.steps.unwrap_or(file.steps));
    if args.verify_single {
        let (demand, rhs) = (Demand::from_graph(&crate::dcg::read_file(&dir.join("graph.dcg")).map_err(SplitError::from)?), crate::solvers::poisson_rhs(file));
        if !realtime {
            return Ok(text + &same_iteration_text(plan, &demand, &rhs, &state)?);
        }
        let (single, single_sweeps, _) = crate::global::solve_single_in(format, &demand, &rhs, tolerance, max_exchanges);
        let (line, finite) = crate::commands::largest_line(&state);
        text += &crate::commands::single_device_text(format.name());
        text += &line;
        text += &near_text(&std::format!("from the solve on one device ({single_sweeps} sweeps)"), &state, &single, crate::realtime_run::plan_tolerance(plan)?, finite && converged);
    }
    Ok(text)
}

/// The folder of a record that holds the converted controller it is of.
const CONTROLLER: &str = "model";

/// `dyne run out/ --serve` for a converted controller ([`crate::sn::limbs`]) split for the realtime mode: under self-healing, with the
/// delays, losses and events of the runtime file. A use of the model is a step, and the time of one is `step_s`, or what the plan's uses per
/// second say. Numbers go in and out as in [`crate::sn::limbs::serve`]; the statistics and the record are written when the input
/// ends. Returns what the run says.
///
/// The statistics are those of any run under self-healing, with these in front: `stale_values_used` (uses of a value sent at an earlier step),
/// `zeros_used` (uses of zeros where nothing had come yet), `lost_messages`, `message_delay_s`, `stability` (the plan's), `sensors_from_other_devices` and
/// `taken_over[] = {step, at_s, what, from, to}`: a part of the body, or `global_model`, that went to another device. The `values` are the
/// last outputs in the model's order.
pub fn serve(dir: &Path, args: &RunArgs, from: &mut dyn std::io::Read, to: &mut dyn std::io::Write) -> Result<String, SplitError> {
    use crate::rational::Rational;
    if crate::sn::roles::form_of(dir).as_deref() != Some("limbs") {
        return Err(bad("--serve", "it is for a conversion by parts of the body (--limbs-file)"));
    }
    let plan = PartitionPlan::from_json(&read(&dir.join("plan.json"))?)?;
    if plan.mode != "realtime" {
        return Err(SplitError::mode_unsupported(plan.mode, "delays, lost messages and changing devices are for a controller split with --mode realtime (--resume DIR --max-steps 0 takes the weights of DIR as they are)"));
    }
    let mut heal = HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, ..HealSettings::default() };
    let rt = runtime_of(args.runtime.as_deref(), &mut heal)?;
    if let Some(k) = rt.given.iter().find(|k| ["inputs", "drop_pattern", "drop_network", "flow_turn_degrees", "flow_turn_steps"].contains(&k.as_str())) {
        return Err(bad(&std::format!("runtime: {k}"), "it has no effect on a converted controller"));
    }
    if rt.global_until.is_some() {
        return Err(bad("runtime: stop_global_actor", "of a converted controller the device with the global model can stop (stop_device)"));
    }
    let (_, settings, _) = healing_of(dir, &plan)?;
    let matcher = crate::heal::matcher_of(&PartitionSettings { mode: plan.mode.clone(), ..settings });
    let memory_share = matcher.memory_share;
    heal.go_on = rt.go_on == Some(true);
    let moving = crate::sn::limbs::Moving::from_dir(dir, matcher, rt.sensors_reachable)?;
    let step_ns = if rt.given.iter().any(|k| k == "step_s") { rt.step_ns } else { Rational::from_int(NS_PER_S).checked_div(moving.rate_hz).map_or(rt.step_ns, |ns| ns.to_f64() as u64).max(1) };
    if let Some(n) = rt.lost_after_steps {
        heal.count_messages(n, step_ns);
    }
    let step_s = Rational::from_int(step_ns).checked_div(Rational::from_int(NS_PER_S)).expect("not divided by zero");
    let controller = crate::sn::limb_run::Controller::new(moving.net.clone(), step_s, (rt.drops.rate, rt.drops.seed));
    let (order_in, order_out) = moving.order();
    let in_order = |state: &[f64]| -> Vec<f32> {
        let mut out = std::vec![0.0; order_out.len()];
        order_out.iter().zip(controller.outputs(state)).for_each(|(&e, v)| out[e] = v);
        out
    };
    let devices = DeviceMapInput::from_yaml(&read(&dir.join("device.yaml"))?)?;
    check_names(&rt, &devices, moving.limbs.names.len(), false)?;
    let split = |d: &DeviceMapInput| moving.split(d);
    let prepared = crate::heal::prepare_with(&devices, memory_share, &heal, &split, None)?;
    if !prepared.partitioned.plan.same_split(&plan) {
        return Err(SplitError::plan_invalid("REQ-HEAL-5", "plan.json", "the files of the directory do not give its plan; make it again with `dyne partition`"));
    }
    let mock = MockClock::new();
    let clock = if rt.mock { AnyClock::Mock(mock.clone()) } else { AnyClock::System(SystemClock::new()) };
    let x: Rc<RefCell<Vec<(usize, f64)>>> = Rc::default();
    let given = x.clone();
    let mut run = HealRun::new(prepared, devices, heal, controller.clone(), clock.clone(), std::boxed::Box::new(split))?.with_inputs(std::boxed::Box::new(move |_| given.borrow().clone()));
    run.delay_messages(rt.message_delay_s);
    if args.record.is_none() {
        run.keep_hashes_only();
    }
    let source = Rc::new(RefCell::new(dir.join("device.yaml")));
    let reads = source.clone();
    run.keeper().set_source(std::boxed::Box::new(move || {
        let path = reads.borrow().clone();
        std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))
    }));
    run.keeper().set_output(dir.join("resource.yaml"))?;
    let first_part = run.plan().part_of_units(moving.limbs.names.len())?;
    for &(step, u, is_part, fault, ref place) in &rt.faults {
        let unit = if is_part { first_part.iter().position(|&p| p == u) } else { Some(u).filter(|u| *u < first_part.len()) };
        run.inject(step, unit.ok_or_else(|| bad(place, "there is no such part"))?, fault);
    }
    let mut events = rt.events;
    crate::sn::limbs::answer(&moving.limbs, from, to, &mut |input| {
        *x.borrow_mut() = order_in.iter().enumerate().map(|(k, &e)| (k, f64::from(input[e]))).collect();
        let mut idle = 0u64;
        while !matches!(round(&mut run, &mut events, clock.now_ns(), &source)?, Progress::Computed(_)) {
            idle += 1;
            if idle > 1_000_000 {
                return Err(SplitError::mode_unsupported("self-healing run", "the run waited a million rounds for a device and nothing changed"));
            }
        }
        if rt.mock {
            mock.advance_ns(step_ns);
        }
        Ok(in_order(run.state()))
    })?;
    let unreached = without_effect(&events, &mut run);
    let plans = write_replans(dir, &run, "step")?;
    // who took over what, from one plan to the next
    let places = |p: &PartitionPlan| -> Result<Vec<String>, SplitError> {
        let parts = p.part_of_units(moving.limbs.names.len())?.into_iter().map(|k| p.parts[k].device.clone());
        Ok(parts.chain(p.global.iter().map(|g| g.device.clone())).collect())
    };
    let names: Vec<&str> = moving.limbs.names.iter().map(String::as_str).chain(["global_model"]).collect();
    let (mut taken, mut before) = (Vec::new(), places(&plan)?);
    for (k, p) in run.installed() {
        let (now, w) = (places(p)?, &run.stats().switches[*k]);
        for ((what, a), b) in names.iter().zip(&before).zip(&now).filter(|((_, a), b)| a != b) {
            taken.push((w.step, w.at_ns, what.to_string(), a.clone(), b.clone()));
        }
        before = now;
    }
    let (mut stats, mut record, state) = run.finish();
    stats.without_effect = unreached;
    let counts = controller.counts();
    record.model = std::format!("body\n{}", counts.lag);
    if let Some(folder) = &args.record {
        std::fs::create_dir_all(folder).map_err(|e| SplitError::io(folder, &e))?;
        crate::sn::limbs::copy_model(dir, &folder.join(CONTROLLER))?;
        crate::error::write_file_atomic(folder.join("record.txt"), record.to_text().as_bytes())?;
    }
    let seconds = |ns: u64| ns as f64 / NS_PER_S as f64;
    if let Some(path) = &args.stats {
        let s = |x: &str| Json::Str(x.to_string()).to_json();
        let took = taken.iter().map(|(step, at, what, a, b)| std::format!("{{\"step\":{step},\"at_s\":{},\"what\":{},\"from\":{},\"to\":{}}}", seconds(*at), s(what), s(a), s(b))).collect::<Vec<_>>().join(",");
        let mut out = std::format!("{{\"stale_values_used\":{},\"zeros_used\":{},\"lost_messages\":{},", counts.stale_values_used, counts.zeros_used, counts.lost_messages);
        out += &std::format!("\"message_delay_s\":{},\"stability\":{},\"sensors_from_other_devices\":{},\"taken_over\":[{took}],", rt.message_delay_s.to_f64(), s(&plan.guarantees.stability.status), rt.sensors_reachable);
        let values: Vec<f64> = in_order(&state).into_iter().map(f64::from).collect();
        out += stats_json(&stats, &record, &values, &plans).strip_prefix('{').expect("an object");
        crate::error::write_file_atomic(path, out.as_bytes())?;
    }
    for w in &stats.warnings {
        std::eprintln!("{{\"code\":{},\"message\":{},\"details\":{{\"step\":{}}}}}", Json::Str(w.code.clone()).to_json(), Json::Str(w.message.clone()).to_json(), w.step);
    }
    let mut text = std::format!("mode realtime: {} uses of the controller, one every {} s; {} values of an earlier use, {} zeros where nothing had come, {} messages lost\n", stats.steps, step_s.to_f64(), counts.stale_values_used, counts.zeros_used, counts.lost_messages);
    for (step, at, what, a, b) in &taken {
        text += &std::format!("step {step}, at {} s: {what} went from {a} to {b}\n", seconds(*at));
    }
    text += &late_text(&stats);
    text += &left_text(&stats, "step");
    for e in &stats.without_effect {
        text += &std::format!("did not happen, the run ended before it: {e}\n");
    }
    Ok(text)
}

// ---- dyne replay ------------------------------------------------------------------------------------------------

fn record_of(path: &Path) -> Result<Record, SplitError> {
    let file = if path.is_dir() { path.join("record.txt") } else { path.to_path_buf() };
    Record::from_text(&read(&file)?)
}

/// `folder`: where the record lies.
fn stepper_of(record: &Record, folder: &Path) -> Result<std::boxed::Box<dyn Stepper>, SplitError> {
    if let Some((mut file, arithmetic)) = problem_of(&record.model)? {
        // the record holds the state the run started from, so the replay does not need the file of initial
        // values, only the model
        file.initial_file = None;
        return problem_stepper(&file, arithmetic);
    }
    match record.model.split_once('\n') {
        Some(("counting", list)) => {
            let interval: Option<Vec<u64>> = list.trim().split(',').map(|x| x.parse().ok()).collect();
            Ok(std::boxed::Box::new(CountingStepper { interval: interval.ok_or_else(|| bad("record", "the model's intervals are whole numbers"))? }))
        }
        Some(("body", lag)) => {
            let lag = lag.trim().parse().map_err(|_| bad("record", "how many steps a message can be late is a whole number"))?;
            let net = crate::sn::limbs::net_of(&folder.join(CONTROLLER))?;
            Ok(std::boxed::Box::new(crate::sn::limb_run::Controller::new(net, crate::rational::Rational::ONE, (0.0, 0)).with_lag(lag)))
        }
        _ => Err(bad("record", "the record does not say what computes its steps (a record written by `dyne run --record` does)")),
    }
}

/// The exit status of `dyne replay` when it cannot tell whether a record's steps were computed right.
pub const NOT_KNOWN: i32 = 3;

/// The exit status of `dyne replay` for what [`replay`] returned: 0 for equal states, 1 for a difference, and
/// [`NOT_KNOWN`] for a record of version 1 that shows none, so that a script does not take it for equal.
pub fn replay_status(replay_text: &str) -> i32 {
    match replay_text.lines().last() {
        Some(l) if l.starts_with("{\"first_difference\":null,") => 0,
        Some(l) if l.starts_with("{\"first_difference\":\"not_known\",") => NOT_KNOWN,
        _ => 1,
    }
}

/// `dyne replay <record> [--compare <record>] [--stats stats.json] [--old-record]`: computes the recorded run again on one
/// computer and compares its states with the record's own, or with those of the record given to compare with.
/// The last line printed is JSON: `{"first_difference":null,"steps":N}` or
/// `{"first_difference":{"step":S,"part":P,"recorded_sha256":H,"replayed_sha256":H},"steps":N}`: the smallest step,
/// and at it the smallest part, whose hash differs, with both hashes; the exit status is then 1 ([`replay_status`]). A record is a file, or a folder that holds `record.txt`.
///
/// A record of version 1 does not say all that a part received, so its replay cannot show that the steps were computed right: it is refused unless `old`
/// is set (`--old-record`), and then the text says so and never that the states are equal: `{"first_difference":"not_known","steps":N}`, with
/// the exit status [`NOT_KNOWN`] ([`replay_status`]).
pub fn replay(record: &Path, compare: Option<&Path>, stats: Option<&Path>, old: bool) -> Result<String, SplitError> {
    let field = record_of(record)?;
    let other = match compare {
        Some(p) => record_of(p)?,
        None => field.clone(),
    };
    let is_old = field.version < 2 || other.version < 2;
    if is_old && !old {
        return Err(SplitError::mode_unsupported("replay", "the record is of version 1, from an earlier dyne, and does not say all that the parts received, so its replay cannot show that the steps were computed right; --old-record replays it all the same"));
    }
    if old && !is_old {
        return Err(bad("--old-record", "it is for a record of version 1, and this one is of version 2"));
    }
    let stepper = stepper_of(&field, if record.is_dir() { record } else { record.parent().unwrap_or(Path::new(".")) })?;
    let (replayed, state) = replay_record(&field, &stepper)?;
    let difference = first_difference(&other, &replayed);
    if let Some(path) = stats {
        let st = RunStats { steps: replayed.steps.len() as u64, steps_computed: replayed.steps.len() as u64, ..RunStats::default() };
        crate::error::write_file_atomic(path, stats_json(&st, &replayed, &state, &[]).as_bytes())?;
    }
    let against = if compare.is_some() { "the record compared with" } else { "the record" };
    let mut text = std::format!("replayed {} steps on one computer\n", replayed.steps.len());
    if is_old {
        text += "the record is of version 1, from an earlier dyne: a message or a flux that is missing in it, and a part that used a value it never received, do not show in this replay\n";
    }
    match &difference {
        None if is_old => {
            text += "no difference was found in what the record holds, which does not show that the steps were computed right\n";
            text += &std::format!("{{\"first_difference\":\"not_known\",\"steps\":{}}}\n", replayed.steps.len());
        }
        None => {
            text += &std::format!("every step's state equals {against} bit for bit\n");
            text += &std::format!("{{\"first_difference\":null,\"steps\":{}}}\n", replayed.steps.len());
        }
        Some(d) => {
            text += &std::format!("the first difference from {against}: step {}, part {}\n", d.step, d.part);
            // (a record holds the hashes of the states, not their values)
            text += &std::format!(
                "{{\"first_difference\":{{\"step\":{},\"part\":{},\"recorded_sha256\":\"{}\",\"replayed_sha256\":\"{}\"}},\"steps\":{}}}\n",
                d.step, d.part, d.first, d.second, replayed.steps.len()
            );
        }
    }
    Ok(text)
}

// ---- dyne replace -----------------------------------------------------------------------------------------------

/// The form a part's description exchanges in: its interfaces without the lists of units' values that may differ
/// in nothing: all of `interfaces` and `global`, as canonical text.
fn form_of(description: &crate::json::Value) -> Option<Json> {
    fn convert(v: &crate::json::Value) -> Json {
        use crate::json::Value as V;
        match v {
            V::Null => Json::Null,
            V::Bool(b) => Json::Bool(*b),
            V::Num(n) => n.parse::<u64>().map(Json::UInt).unwrap_or_else(|_| Json::Str(n.clone())),
            V::Str(s) => Json::Str(s.clone()),
            V::Arr(a) => Json::Array(a.iter().map(convert).collect()),
            V::Obj(o) => Json::object(o.iter().map(|(k, v)| (k.clone(), convert(v)))),
        }
    }
    Some(Json::object([("interfaces", convert(description.get("interfaces")?)), ("global", convert(description.get("global")?))]))
}

/// `dyne replace out/ --part N --artifact FILE`: puts the description in `FILE` in place of part `N`'s. The new
/// description must exchange in the same form (the same `interfaces` and `global` as the one in place):
/// `E_INTERFACE_MISMATCH` with the expected and the actual form otherwise, and nothing is changed. The plan's
/// hash of that part is updated; no other file and no other hash changes.
///
/// A part on a microcontroller has a WebAssembly module instead; it is replaced by another module of that part
/// ([`crate::part_module::check_replacement`]).
pub fn replace(dir: &Path, part: usize, artifact: &Path) -> Result<String, SplitError> {
    let plan_path = dir.join("plan.json");
    let mut plan = PartitionPlan::from_json(&read(&plan_path)?)?;
    let Some(p) = plan.parts.get(part) else { return Err(bad("--part", std::format!("the plan has {} parts", plan.parts.len()))) };
    let Some(relative) = p.artifact.clone() else { return Err(bad("--part", "the plan has no descriptions of parts (a graph given directly)")) };
    let parse = |text: &str, place: &str| crate::json::parse(text).map_err(|_| bad(place, "not JSON")).and_then(|v| form_of(&v).ok_or_else(|| bad(place, "a part's description has `interfaces` and `global`")));
    let new = if relative.ends_with(".wasm") {
        let bytes = |path: &Path| std::fs::read(path).map_err(|e| SplitError::io(path, &e));
        let new = bytes(artifact)?;
        crate::part_module::check_replacement(&bytes(&dir.join(&relative))?, &new)?;
        new
    } else {
        let old_text = read(&dir.join(&relative))?;
        let new_text = read(artifact)?;
        let expected = parse(&old_text, &relative)?;
        let actual = parse(&new_text, &artifact.display().to_string())?;
        if expected != actual {
            return Err(SplitError::interface_mismatch(expected, actual));
        }
        new_text.into_bytes()
    };
    let before = p.artifact_sha256.clone().unwrap_or_default();
    let after = crate::sha256::sha256_hex(&new);
    // a part of a problem says which solver it has: what the plan says of all parts together follows from the files
    let of_problem = dir.join("problem.toml").exists() && !crate::sn::run::is_converted(dir) && !crate::sn::inherit::is_inherited(dir);
    let solvers = |p: &PartitionPlan| p.parts.iter().map(|x| x.solver.clone()).collect::<Vec<_>>();
    if of_problem && solvers(&crate::sn::replace::claims_from_files(dir, &plan)?) != solvers(&plan) {
        return Err(SplitError::plan_invalid("REQ-OPS-2", "parts", "plan.json does not say what the parts' descriptions say (a part has another solver); nothing was replaced"));
    }
    plan.parts[part].artifact_sha256 = Some(after.clone());
    // the description first: if the plan cannot be written, the old hash names a file that is gone, which
    // `dyne verify` reports
    let old = std::fs::read(dir.join(&relative)).map_err(|e| SplitError::io(&dir.join(&relative), &e))?;
    crate::error::write_file_atomic(dir.join(&relative), &new)?;
    if of_problem {
        plan = match crate::sn::replace::claims_from_files(dir, &plan) {
            // (with the same solvers as before the plan's other statements stay)
            Ok(p) if solvers(&p) != solvers(&plan) => p,
            Ok(_) => plan,
            Err(e) => {
                crate::error::write_file_atomic(dir.join(&relative), &old)?;
                return Err(e);
            }
        };
    }
    crate::error::write_file_atomic(&plan_path, plan.to_json().as_bytes())?;
    Ok(std::format!("part {part}: {relative} replaced; sha256 {before} -> {after}\n"))
}
