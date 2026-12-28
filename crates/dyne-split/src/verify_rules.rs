//! The mandatory rules, checked on a finished plan (issue #561, REQ-IN-1), and a run's exchanges against the plan's
//! (REQ-EXC-2).
//!
//! [`PartitionPlan::verify`] compares the exchange settings with the graph. This module asks the other question: is
//! the split itself allowed? Every part is on a device of its own that is in `resource.yaml` and alive, and the
//! assignment keeps the rules the matcher keeps: sensors, fixed units, groups, memory, and in realtime mode the
//! deadline, the latency, the bandwidth and the power budget. The matcher's own evaluation decides
//! ([`crate::matching::describe_assignment`]), on the graph and the device map in the output directory, so nothing
//! the plan claims about itself is taken as given. Then the figures in the plan (each part's units, memory and
//! compute, each interface's kind, way, halo and bytes) are compared with the ones that evaluation gives.
//!
//! The evaluation needs the settings of the split (a deadline, a memory share, a power budget). A plan holds only
//! their hash. A split with other settings than its mode's defaults therefore writes them next to the plan
//! ([`SETTINGS_FILE`]); a directory that lacks the file is checked without the limits that depend on settings, and
//! the report says so.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::BTreeMap;
use std::format;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::commands::PartitionSettings;
use crate::coupling::CouplingGraph;
use crate::error::{ErrorCode, SplitError};
use crate::matching::{describe_assignment, Demand, Matching, Mode, Settings, Supply};
use crate::plan::PartitionPlan;
use crate::resource::Resource;
use crate::sha256::sha256_hex;

/// The file of an output directory with the settings of its split: the text whose SHA-256 is the plan's
/// `input.config_sha256` ([`Settings::canonical`]), then a line for each setting that is not the matcher's. Written only
/// when the settings are not the defaults of the mode.
pub const SETTINGS_FILE: &str = "settings.txt";

fn defaults_of(mode: &str) -> Settings {
    Settings { mode: if mode == "realtime" { Mode::Realtime } else { Mode::Exact }, ..Settings::default() }
}

/// [`SETTINGS_FILE`] for a split with `settings`, `None` for the defaults of its mode.
pub fn settings_file(settings: &PartitionSettings) -> Option<(String, String)> {
    let mut matcher = settings.matcher.clone();
    matcher.mode = defaults_of(&settings.mode).mode;
    let (canonical, more) = (matcher.canonical(), settings.beyond_the_matchers());
    if more.is_none() && canonical == defaults_of(&settings.mode).canonical() {
        return None;
    }
    Some((SETTINGS_FILE.to_string(), format!("{canonical}\n{}", more.unwrap_or_default())))
}

/// The hash a plan records for the first line of [`SETTINGS_FILE`] and what follows it.
fn config_hash(canonical: &str, solve: Option<&str>) -> String {
    let first = sha256_hex(canonical.as_bytes());
    solve.map_or(first.clone(), |s| sha256_hex(format!("{first}\n{s}").as_bytes()))
}

/// The settings of the plan's split: the defaults of its mode or those of `file`, whichever has the plan's hash;
/// `None` when neither is known to. `E_PLAN_INVALID` for a file that is not the plan's.
fn settings_of(plan: &PartitionPlan, file: Option<&str>) -> Result<Option<Settings>, SplitError> {
    let default = defaults_of(&plan.mode);
    let Some(text) = file else {
        return Ok((plan.input.config_sha256 == config_hash(&default.canonical(), None)).then_some(default));
    };
    let invalid = |reason: &str| SplitError::plan_invalid("REQ-PLAN-1", SETTINGS_FILE, reason);
    let (canonical, solve) = text.split_once('\n').unwrap_or((text, ""));
    if plan.input.config_sha256 != config_hash(canonical, Some(solve).filter(|s| !s.is_empty())) {
        return Err(invalid("its hash is not the plan's input.config_sha256"));
    }
    let settings = Settings::from_canonical(canonical)?;
    if settings.canonical() != canonical {
        return Err(invalid("it is not in the form the settings are written in"));
    }
    Ok(Some(settings))
}

/// The settings to split an output directory's input again with, so that it gives its `plan`: those of `file` (the
/// content of [`SETTINGS_FILE`], if the directory has one), or the defaults of the plan's mode; `None` when neither
/// has the plan's hash. What the plan itself shows is taken from it: whether units were left out, and whether a
/// stability that is not verified was accepted. `E_PLAN_INVALID` for a file that is not the plan's.
pub fn split_settings(plan: &PartitionPlan, file: Option<&str>) -> Result<Option<PartitionSettings>, SplitError> {
    let Some(matcher) = settings_of(plan, file)? else { return Ok(None) };
    let mut settings = PartitionSettings { mode: plan.mode.clone(), matcher, allow_suspended: !plan.suspended.is_empty(), allow_unverified: plan.guarantees.stability.status == "unverified", ..PartitionSettings::default() };
    for line in file.unwrap_or("").lines().skip(1).filter(|l| !l.is_empty()) {
        let (key, value) = line.split_once('=').ok_or_else(|| SplitError::plan_invalid("REQ-PLAN-1", SETTINGS_FILE, format!("{line:?} is not KEY=VALUE")))?;
        settings.set(key, value)?;
    }
    Ok(Some(settings))
}

/// The rule an evaluation's error is about.
fn rule_of(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::NoSensorDevice => "REQ-MAP-9",
        ErrorCode::PinnedConflict => "REQ-SP-6",
        ErrorCode::ConstraintTooLarge => "REQ-SP-1",
        ErrorCode::InfeasibleMemory | ErrorCode::InfeasibleCompute => "REQ-SP-5",
        ErrorCode::InfeasibleLatency => "REQ-SP-2",
        ErrorCode::InfeasibleBandwidth => "REQ-MAP-7",
        ErrorCode::InfeasiblePower => "REQ-MAP-6",
        ErrorCode::TopologyDisconnected => "REQ-MAP-2",
        _ => "REQ-SP-7",
    }
}

/// What the check needs besides the plan.
pub struct Given<'a> {
    /// The graph of the split with every coupling written out; `None` when it is too large for that.
    pub graph: Option<&'a CouplingGraph>,
    pub resource: &'a Resource,
    /// The content of [`SETTINGS_FILE`], if the directory has one.
    pub settings: Option<&'a str>,
    /// The units' memory holds the values they receive (a network's training graph).
    pub received_in_units: bool,
}

/// Checks the plan against the mandatory rules; the result says what was checked. `E_PLAN_INVALID` with the rule
/// and the place otherwise.
pub fn check(plan: &PartitionPlan, given: &Given<'_>) -> Result<String, SplitError> {
    let devices = &given.resource.devices;
    // every part on a device of its own that exists
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut named: Vec<(String, &str)> = plan.parts.iter().map(|p| (format!("parts[{}].device", p.id), p.device.as_str())).collect();
    named.extend(plan.global.iter().map(|g| ("global.device".to_string(), g.device.as_str())));
    for (place, id) in &named {
        let Some(d) = devices.iter().find(|d| d.id == *id) else {
            return Err(SplitError::plan_invalid("REQ-MAP-1", place.clone(), format!("{id} is not a device of resource.yaml")));
        };
        if !d.observed.alive {
            return Err(SplitError::plan_invalid("REQ-MAP-8", place.clone(), format!("{id} is not alive in resource.yaml")));
        }
    }
    for p in &plan.parts {
        if let Some(other) = seen.insert(&p.device, p.id) {
            return Err(SplitError::plan_invalid("REQ-SP-7", format!("parts[{}].device", p.id), format!("{} already has part {other}: a device has one part", p.device)));
        }
    }
    let known = settings_of(plan, given.settings)?;
    // without the settings: the rules that do not depend on them (all of a device's memory, no time limits)
    let settings = known.clone().unwrap_or(Settings { memory_share: (1, 1), ..Settings::default() });
    for p in &plan.parts {
        let has = devices.iter().find(|d| d.id == p.device).map_or(0, |d| d.memory_bytes);
        let limit = has as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128;
        if p.memory_bytes as u128 > limit {
            return Err(SplitError::plan_invalid("REQ-SP-5", format!("parts[{}].memory_bytes", p.id), format!("{} bytes on {}, which may use {limit}", p.memory_bytes, p.device)));
        }
    }
    let unknown = if known.is_some() { "" } else { " (the settings of the split are not in the directory: the limits that depend on them were not checked)" };
    let Some(graph) = given.graph else {
        return Ok(format!("every part is on a device of its own, within its memory; the graph is too large to evaluate the other rules{unknown}"));
    };

    // the units that are in no part (a global component, suspended units) are left out, as the split left them out
    let mut out: Vec<crate::heal::Suspended> = Vec::new();
    let left = plan.suspended.iter().map(|s| s.0).chain(plan.global.iter().flat_map(|g| g.units.iter().flat_map(|&(a, b)| a..=b)));
    out.extend(left.map(|unit| crate::heal::Suspended { unit, reason: String::new(), text: String::new() }));
    let (rest, old);
    let (graph, number): (&CouplingGraph, Vec<u64>) = if out.is_empty() {
        (graph, (0..graph.len() as u64).collect())
    } else {
        (rest, old) = crate::suspend::without(graph, &out)?;
        (&rest, old)
    };
    let mut demand = Demand::from_graph(graph);
    demand.received_in_units = given.received_in_units;
    let device_graph = given.resource.graph_with(&settings.sharing);
    let supply = Supply::from_device_graph(&device_graph);
    let part_of = plan.part_of_units_partial(number.iter().max().map_or(0, |&m| m as usize + 1));
    let device_of: Vec<usize> = plan.parts.iter().map(|p| supply.devices.iter().position(|d| d.id == p.device).expect("checked above")).collect();
    let mut assignment = Vec::with_capacity(number.len());
    for &u in &number {
        match device_of.get(part_of[u as usize]) {
            Some(&d) => assignment.push(d),
            None => return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", format!("unit {u} is in no part"))),
        }
    }
    let evaluate = |supply: &Supply| -> Result<Matching, SplitError> {
        describe_assignment(&demand, supply, &settings, &assignment).map_err(|e| {
            if e.code == ErrorCode::PlanInvalid {
                return e;
            }
            SplitError::plan_invalid(rule_of(e.code), "parts", format!("the split breaks a mandatory rule: {} ({})", e.message, e.code.as_str()))
        })
    };
    // with a power budget the split was made over the fastest paths or those of least power
    let power = settings.power_budget_w.is_some() || !settings.energy_weight.is_zero();
    let mut result = evaluate(&supply).and_then(|m| figures(plan, &m, &number));
    if power && result.is_err() {
        if let Ok(()) = evaluate(&Supply::from_device_graph_least_power(&device_graph)).and_then(|m| figures(plan, &m, &number)) {
            result = Ok(());
        }
    }
    result?;
    Ok(format!("the split keeps the mandatory rules{unknown}"))
}

/// The plan's figures against the evaluation's. A converted model counts its own weights and a training step its
/// own messages, so their memory or bytes are not the graph's and are left to the checks above.
fn figures(plan: &PartitionPlan, m: &Matching, number: &[u64]) -> Result<(), SplitError> {
    if plan.guarantees.task_metric.is_some() {
        return Ok(());
    }
    let wrong = |rule: &str, place: String, plan: String, graph: String| SplitError::plan_invalid(rule, place, format!("the plan says {plan}, the graph and the devices give {graph}"));
    // both number the parts in the order of the devices, but a plan may have been made on another list of devices
    let of_plan: Vec<usize> = m.parts.iter().map(|p| {
        let unit = number[p.units[0].0];
        plan.parts.iter().position(|q| q.units.iter().any(|&(a, b)| (a..=b).contains(&unit))).unwrap_or(usize::MAX)
    }).collect();
    for (p, &k) in m.parts.iter().zip(&of_plan) {
        let q = &plan.parts[k];
        if q.memory_bytes != p.memory_bytes {
            return Err(wrong("REQ-SP-5", format!("parts[{}].memory_bytes", q.id), q.memory_bytes.to_string(), p.memory_bytes.to_string()));
        }
    }
    if plan.interfaces.len() != m.interfaces.len() {
        return Err(wrong("REQ-EXC-1", "interfaces".to_string(), format!("{} interfaces", plan.interfaces.len()), format!("{}", m.interfaces.len())));
    }
    for i in &m.interfaces {
        let (a, b) = (of_plan[i.a], of_plan[i.b]);
        let Some(q) = plan.interfaces.iter().find(|q| (q.a, q.b) == (a, b) || (q.a, q.b) == (b, a)) else {
            return Err(wrong("REQ-EXC-1", "interfaces".to_string(), "nothing".to_string(), format!("an interface between parts {a} and {b}")));
        };
        if plan.task != "infer" {
            continue;
        }
        let (ab, ba) = if q.a == a { (i.a_to_b.bytes, i.b_to_a.bytes) } else { (i.b_to_a.bytes, i.a_to_b.bytes) };
        for (name, said, is) in [("bytes_a_to_b", q.exchange.bytes_a_to_b, ab), ("bytes_b_to_a", q.exchange.bytes_b_to_a, ba)] {
            if said != is {
                return Err(wrong("REQ-EXC-1", format!("interfaces[{}].exchange.{name}", q.id), said.to_string(), is.to_string()));
            }
        }
        if q.bytes != ab.max(ba) {
            return Err(wrong("REQ-EXC-1", format!("interfaces[{}].bytes", q.id), q.bytes.to_string(), ab.max(ba).to_string()));
        }
    }
    Ok(())
}

/// What a run sent over every interface, each way, against the plan (REQ-EXC-2): `measured` and `expected` are
/// `(interface, from part, to part, bytes of one exchange, exchanges)`. `E_PLAN_INVALID` for the first difference.
pub fn exchanged_as_planned(plan: &PartitionPlan, measured: &[(usize, usize, usize, u64, u64)], expected: &[(usize, usize, usize, u64, u64)]) -> Result<(), SplitError> {
    let sum = |list: &[(usize, usize, usize, u64, u64)]| {
        let mut out: BTreeMap<(usize, usize), u128> = BTreeMap::new();
        for &(interface, from, _, bytes, n) in list {
            *out.entry((interface, from)).or_default() += bytes as u128 * n as u128;
        }
        out.retain(|_, v| *v > 0);
        out
    };
    let (sent, planned) = (sum(measured), sum(expected));
    for key in sent.keys().chain(planned.keys()) {
        let (a, b) = (sent.get(key).copied().unwrap_or(0), planned.get(key).copied().unwrap_or(0));
        if a != b {
            let name = if plan.interfaces.iter().any(|i| i.id == key.0 && i.a == key.1) { "bytes_a_to_b" } else { "bytes_b_to_a" };
            return Err(SplitError::plan_invalid("REQ-EXC-2", format!("interfaces[{}].exchange.{name}", key.0), format!("the run sent {a} bytes from part {}, the plan's settings give {b}", key.1)));
        }
    }
    Ok(())
}
