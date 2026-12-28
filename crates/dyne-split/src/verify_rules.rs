//! The mandatory rules, checked on a finished plan (issue #561, REQ-IN-1), and a run's exchanges against the plan's
//! (REQ-EXC-2).
//!
//! [`PartitionPlan::verify`] compares the exchange settings with the graph. This module asks the other question: is
//! the split itself allowed? Every part is on a device of its own that is in `resource.yaml` and alive, and the
//! assignment keeps the rules the matcher keeps: sensors, fixed units, groups, memory, and in realtime mode the
//! deadline, the latency, the bandwidth and the power budget. The matcher's own evaluation decides
//! ([`crate::matching::describe_assignment`]), on the graph and the device map in the output directory, so nothing
//! the plan claims about itself is taken as given.
//!
//! Then the plan is built a second time, by [`crate::plan::build_plan`], from that evaluation and from the problem or
//! model in the directory ([`Source`]), and what the given plan says is compared with it (`claims`): every part's
//! memory and compute, every interface's exchange, and the guarantees. A guarantee that was made weaker is refused
//! like one that was made stronger.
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
use crate::plan::{PartitionPlan, PlanOptions, Stability};
use crate::problem_file::ProblemFile;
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
fn settings_of(plan: &PartitionPlan, file: Option<&str>) -> Result<Option<PartitionSettings>, SplitError> {
    let mut settings = PartitionSettings { mode: plan.mode.clone(), task: plan.task.clone(), matcher: defaults_of(&plan.mode), allow_unverified: true, ..PartitionSettings::default() };
    let Some(text) = file else {
        return Ok((plan.input.config_sha256 == config_hash(&settings.matcher.canonical(), None)).then_some(settings));
    };
    let invalid = |reason: &str| SplitError::plan_invalid("REQ-PLAN-1", SETTINGS_FILE, reason);
    let (canonical, more) = text.split_once('\n').unwrap_or((text, ""));
    if plan.input.config_sha256 != config_hash(canonical, Some(more).filter(|s| !s.is_empty())) {
        return Err(invalid("its hash is not the plan's input.config_sha256"));
    }
    for line in more.lines() {
        let (key, value) = line.split_once('=').ok_or_else(|| invalid("a line is not KEY=VALUE"))?;
        settings.set(key, value)?;
    }
    settings.matcher = Settings::from_canonical(canonical)?;
    if settings.matcher.canonical() != canonical {
        return Err(invalid("it is not in the form the settings are written in"));
    }
    Ok(Some(settings))
}

/// The settings to split an output directory's input again with, so that it gives its `plan`: those of `file` (the
/// content of [`SETTINGS_FILE`], if the directory has one), or the defaults of the plan's mode; `None` when neither
/// has the plan's hash. What the plan itself shows is taken from it: whether units were left out, and whether a
/// stability that is not verified was accepted. `E_PLAN_INVALID` for a file that is not the plan's.
pub fn split_settings(plan: &PartitionPlan, file: Option<&str>) -> Result<Option<PartitionSettings>, SplitError> {
    let Some(settings) = settings_of(plan, file)? else { return Ok(None) };
    let settings = PartitionSettings {
        mode: plan.mode.clone(),
        allow_suspended: !plan.suspended.is_empty(),
        allow_unverified: plan.guarantees.stability.status == "unverified",
        ..settings
    };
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

/// What the split was made of, as the output directory holds it.
pub enum Source<'a> {
    /// A problem file. `replaced`: a part's solver was replaced by a network (`dyne replace`).
    Problem { file: &'a ProblemFile, replaced: bool },
    /// A network or an ONNX model, with its data type and the stability record for applying it again and again
    /// (as `--recurrent` asks for).
    Model { dtype: Option<crate::device_map::Numeric>, recurrent: Option<Stability> },
    /// A body's joint tree.
    Body,
    /// A coupling graph given directly, without the model it describes.
    Direct,
    /// The output of a conversion: another model than the one it was made from, judged by a measure on data.
    Rebuilt,
}

/// What the check needs besides the plan.
#[derive(Clone, Copy)]
pub struct Given<'a> {
    /// The graph of the split with every coupling written out; `None` when it is too large for that.
    pub graph: Option<&'a CouplingGraph>,
    pub resource: &'a Resource,
    /// The content of [`SETTINGS_FILE`], if the directory has one.
    pub settings: Option<&'a str>,
    /// The units' memory holds the values they receive (a network's training graph).
    pub received_in_units: bool,
    pub source: &'a Source<'a>,
    /// Lost state is made up from the neighbours' values (`healing.yaml`).
    pub reconstructs: bool,
    /// The guarantee of the training steps the directory keeps, for the task `train`.
    pub training: Option<&'a str>,
}

/// Checks the plan against the mandatory rules; the result says what was checked. `E_PLAN_INVALID` with the rule
/// and the place otherwise.
pub fn check(plan: &PartitionPlan, given: &Given<'_>) -> Result<String, SplitError> {
    let devices = &given.resource.devices;
    // every part on a device of its own that exists
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut named: Vec<(String, &str)> = plan.parts.iter().map(|p| (format!("parts[{}].device", p.id), p.device.as_str())).collect();
    named.extend(plan.global.iter().map(|g| ("global.device".to_string(), g.device.as_str())));
    named.extend(plan.global.iter().filter_map(|g| g.replica.as_ref()).map(|r| ("global.replica.device".to_string(), r.device.as_str())));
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
    let settings = known.as_ref().map_or(Settings { memory_share: (1, 1), ..Settings::default() }, |k| k.matcher.clone());
    for p in &plan.parts {
        let has = devices.iter().find(|d| d.id == p.device).map_or(0, |d| d.memory_bytes);
        let limit = has as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128;
        if p.memory_bytes as u128 > limit {
            return Err(SplitError::plan_invalid("REQ-SP-5", format!("parts[{}].memory_bytes", p.id), format!("{} bytes on {}, which may use {limit}", p.memory_bytes, p.device)));
        }
    }
    if let Some(c) = &plan.checkpoint {
        for (k, (id, bytes)) in c.held.iter().enumerate() {
            let at = format!("checkpoint.held[{k}]");
            let Some(d) = devices.iter().find(|d| &d.id == id) else {
                return Err(SplitError::plan_invalid("REQ-MAP-1", at, format!("{id} is not a device of resource.yaml")));
            };
            if !d.observed.alive {
                return Err(SplitError::plan_invalid("REQ-MAP-8", at, format!("{id} is not alive in resource.yaml")));
            }
            let limit = d.memory_bytes as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128;
            if *bytes as u128 > limit {
                return Err(SplitError::plan_invalid("REQ-SP-5", at, format!("{bytes} bytes of saved states on {id}, which may use {limit}")));
            }
        }
    }
    // a part's memory says the same of the saves as the list of the devices that hold them
    for p in &plan.parts {
        let held = plan.checkpoint.iter().flat_map(|c| &c.held).find(|h| h.0 == p.device).map_or(0, |h| h.1);
        differs("REQ-SP-5", format!("parts[{}].saved_states_bytes", p.id), &p.saved_states_bytes, &held)?;
    }
    let unknown = if known.is_some() { "" } else { " (the settings of the split are not in the directory: the limits that depend on them were not checked)" };
    let Some(graph) = given.graph else {
        // only a dense network in the exact mode comes here: its guarantees can be stated without the graph
        let g = &plan.guarantees;
        differs("REQ-PLAN-1", "mode".to_string(), &plan.mode.as_str(), &"exact")?;
        differs("REQ-EX-1", "guarantees.equivalence".to_string(), &(g.equivalence.as_str(), &g.equivalence_reference, &g.equivalence_tolerance), &("bit_exact", &None, &None))?;
        differs("REQ-SP-3", "guarantees.conservation".to_string(), &g.conservation.len(), &0)?;
        if let Source::Model { dtype, recurrent } = given.source {
            differs("REQ-ST-1", "guarantees.stability".to_string(), &g.stability, &recurrent.clone().unwrap_or_else(|| Stability::of_network(&plan.task)))?;
            for p in &plan.parts {
                let target = devices.iter().find(|d| d.id == p.device).map(|d| crate::device_graph::target_numeric(d.numeric, *dtype).name());
                differs("REQ-MAP-3", format!("parts[{}].target", p.id), &Some(&p.target.1), &target.as_ref())?;
            }
        }
        return Ok(format!("every part is on a device of its own, within its memory, and the guarantees are those the inputs give; the graph is too large to evaluate the other rules{unknown}"));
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
    if matches!(given.source, Source::Direct) {
        // distances are counted on the graph: every edge is one step
        demand.edges.edit(|e| e.span = 1);
    }
    let device_graph = given.resource.graph_with(&settings.sharing);
    let with_modules = |supply: Supply| match given.source {
        Source::Problem { file, .. } => {
            let options = PlanOptions { modules: crate::part_module::sizes_of_plan(plan), fixed_point_modules: file.kind == "heat", ..PlanOptions::default() };
            crate::plan::with_modules(supply, &options)
        }
        _ => supply,
    };
    let supply = with_modules(Supply::from_device_graph(&device_graph));
    let part_of = plan.part_of_units_partial(number.iter().max().map_or(0, |&m| m as usize + 1));
    let device_of: Vec<usize> = plan.parts.iter().map(|p| supply.devices.iter().position(|d| d.id == p.device).expect("checked above")).collect();
    let numeric = |d: usize| crate::device_graph::target_numeric(supply.devices[d].numeric, if let Source::Model { dtype, .. } = given.source { *dtype } else { None });
    if plan.mode == "realtime" && matches!(given.source, Source::Problem { .. }) && device_of.iter().any(|&d| matches!(numeric(d), crate::device_map::Numeric::Fixed { .. })) {
        crate::plan::exchange_values(&mut demand);
    }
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
    // the plan again, from the evaluation; its units get the numbers of the whole graph
    let again = |supply: &Supply| -> Result<(), SplitError> {
        let matching = evaluate(supply)?;
        if matches!(given.source, Source::Rebuilt) {
            return rebuilt_claims(plan);
        }
        // (without the settings the evaluation leaves the realtime limits out, but the plan is one of its mode)
        let built_with = Settings { mode: defaults_of(&plan.mode).mode, ..settings.clone() };
        let mut expected = crate::plan::build_plan(&demand, supply, &built_with, &matching, &options_for(plan, given, known.as_ref(), graph)?)?.plan;
        if !out.is_empty() {
            crate::suspend::lift_plan(&mut expected, &number, &[], graph);
        }
        claims(plan, &expected, given, known.is_some())?;
        // what goes to the global component and to its replica; its units are numbered in the whole graph
        let whole = plan.global.as_ref().filter(|g| !g.units.is_empty()).and(given.graph).map(Demand::from_graph);
        crate::replica::check(plan, whole.as_ref().unwrap_or(&demand), supply, &matching, &settings).map_err(|e| {
            if e.code == ErrorCode::PlanInvalid {
                return e;
            }
            SplitError::plan_invalid(rule_of(e.code), "global.replica", format!("{} ({})", e.message, e.code.as_str()))
        })
    };
    // with a power budget the split was made over the fastest paths or those of least power
    let mut result = again(&supply);
    if result.is_err() && (settings.power_budget_w.is_some() || !settings.energy_weight.is_zero()) && again(&with_modules(Supply::from_device_graph_least_power(&device_graph))).is_ok() {
        result = Ok(());
    }
    result?;
    let guarantees = match given.source {
        Source::Rebuilt => "; the measure a converted model is judged by needs its data and was not worked out again",
        Source::Problem { replaced: true, .. } => "; its figures and guarantees are those the inputs give, but for the replaced solver's stability",
        _ => "; its figures and guarantees are those the inputs give",
    };
    Ok(format!("the split keeps the mandatory rules{guarantees}{unknown}"))
}

/// What the plan is built with, from the directory's inputs alone.
fn options_for(plan: &PartitionPlan, given: &Given<'_>, known: Option<&PartitionSettings>, graph: &CouplingGraph) -> Result<PlanOptions, SplitError> {
    let default = PartitionSettings { task: plan.task.clone(), allow_unverified: true, ..PartitionSettings::default() };
    let settings = known.unwrap_or(&default);
    let mut options = match given.source {
        Source::Problem { file, .. } => {
            let mut o = settings.problem_options(file)?;
            // (the figures of the modules that are there: `dyne partition --actor` can have made them from another solver)
            o.modules = crate::part_module::sizes_of_plan(plan);
            o.fixed_point_bound_worked_out = crate::fixed_run::plan_bound(file, plan)?;
            (o.stability, o.substeps) = crate::plan::instance_stability(&file.template(), &file.instance, true)?;
            if o.substeps > 1 {
                let made = crate::template::instantiate(&file.template(), &file.instance).map_err(SplitError::from)?;
                o.unit_substeps = made.substeps;
            }
            o
        }
        Source::Model { dtype, recurrent } => {
            let mut o = PlanOptions { model_dtype: *dtype, ..settings.plan_options("neural") };
            // the split says which of the two it is; a record of repeated use must be the one the network gives
            if let Some(r) = recurrent {
                o.stability = r.clone();
            }
            o
        }
        Source::Body | Source::Rebuilt => settings.plan_options("classical"),
        Source::Direct => PlanOptions { stability: Stability { status: "not_applicable".to_string(), method: "none".to_string(), evidence: Vec::new() }, ..PlanOptions::default() },
    };
    options.artifacts = false;
    options.received_in_units = given.received_in_units;
    options.train_guarantee = given.training.map(str::to_string);
    options.field_ids = Some(graph.fields().iter().map(|f| f.id as u64).collect());
    Ok(options)
}

fn differs<T: std::fmt::Debug + PartialEq>(rule: &str, place: String, said: &T, is: &T) -> Result<(), SplitError> {
    if said == is {
        return Ok(());
    }
    Err(SplitError::plan_invalid(rule, place, format!("the plan says {said:?}, its inputs give {is:?}")))
}

/// What a converted model's plan may say about its equivalence: the measure on data, or a tolerance for one that
/// keeps its trained weights.
fn rebuilt_claims(plan: &PartitionPlan) -> Result<(), SplitError> {
    let g = &plan.guarantees;
    let kind = if g.conversion.is_some() { "tolerance" } else { "task_metric" };
    differs("REQ-SN-1", "guarantees.equivalence.kind".to_string(), &g.equivalence, &kind.to_string())?;
    differs("REQ-SN-1", "guarantees.equivalence.metric".to_string(), &g.task_metric.is_some(), &g.conversion.is_none())?;
    differs("REQ-SN-5", "guarantees.equivalence.sums".to_string(), &g.sums.as_deref(), &g.conversion.as_ref().map(|_| "f64"))
}

/// What `plan` says against `expected`, the plan its own inputs give. Left out: what a run or another command adds
/// (the bytes of a training step, a replaced solver), and with unknown settings the tolerances they set.
fn claims(plan: &PartitionPlan, expected: &PartitionPlan, given: &Given<'_>, known: bool) -> Result<(), SplitError> {
    let replaced = matches!(given.source, Source::Problem { replaced: true, .. });
    let training = plan.task == "train";
    differs("REQ-PLAN-1", "parts".to_string(), &plan.parts.len(), &expected.parts.len())?;
    for (p, e) in plan.parts.iter().zip(&expected.parts) {
        let at = |what: &str| format!("parts[{}].{what}", p.id);
        differs("REQ-SP-7", at("device"), &p.device, &e.device)?;
        differs("REQ-PLAN-1", at("units"), &p.units, &e.units)?;
        differs("REQ-SP-5", at("memory_bytes"), &p.without_saves().memory_bytes, &e.without_saves().memory_bytes)?;
        differs("REQ-PLAN-1", at("compute"), &p.compute, &e.compute)?;
        differs("REQ-ST-5", at("substeps"), &p.substeps, &e.substeps)?;
        differs("REQ-MAP-3", at("target"), &p.target, &e.target)?;
        if !replaced {
            differs("REQ-HY-1", at("solver"), &p.solver, &e.solver)?;
        }
    }
    differs("REQ-EXC-1", "interfaces".to_string(), &plan.interfaces.len(), &expected.interfaces.len())?;
    for (i, e) in plan.interfaces.iter().zip(&expected.interfaces) {
        let at = |what: &str| format!("interfaces[{}].{what}", i.id);
        differs("REQ-EXC-1", at("a, b"), &(i.a, i.b), &(e.a, e.b))?;
        differs("REQ-SP-3", at("kind"), &i.kind, &e.kind)?;
        differs("REQ-SP-3", at("owner"), &i.owner, &e.owner)?;
        differs("REQ-EXC-1", at("variables"), &i.variables, &e.variables)?;
        differs("REQ-EXC-1", at("rate_hz"), &i.rate_hz, &e.rate_hz)?;
        differs("REQ-MAP-2", at("link"), &i.link, &e.link)?;
        differs("REQ-MAP-2", at("networks"), &i.networks, &e.networks)?;
        differs("REQ-EXC-1", at("exchange.halo_width"), &i.exchange.halo_width, &e.exchange.halo_width)?;
        differs("REQ-EXC-1", at("exchange.period_steps"), &i.exchange.period_steps, &e.exchange.period_steps)?;
        differs("REQ-SP-3", at("exchange.form"), &i.exchange.form, &e.exchange.form)?;
        if known {
            differs("REQ-EXC-1", at("exchange.per_step"), &i.exchange.per_step, &e.exchange.per_step)?;
        }
        if !training {
            differs("REQ-EXC-1", at("exchange.direction"), &i.exchange.direction, &e.exchange.direction)?;
            differs("REQ-EXC-1", at("exchange.bytes_a_to_b"), &i.exchange.bytes_a_to_b, &e.exchange.bytes_a_to_b)?;
            differs("REQ-EXC-1", at("exchange.bytes_b_to_a"), &i.exchange.bytes_b_to_a, &e.exchange.bytes_b_to_a)?;
            differs("REQ-EXC-1", at("bytes"), &i.bytes, &e.bytes)?;
            differs("REQ-MAP-6", at("power_w"), &i.power_w, &e.power_w)?;
        }
    }
    // (whether there is a global component is checked with the component itself)
    let of_parts = |s: &crate::plan::StructureNative| (s.device_mapping, s.matching, s.neighbor_only);
    differs("REQ-SN-1", "structure_native (device_mapping, matching, neighbor_only)".to_string(), &of_parts(&plan.structure_native), &of_parts(&expected.structure_native))?;
    let (g, mut want) = (&plan.guarantees, expected.guarantees.clone());
    // parts another runtime runs: the graph's units say so, and then no bit is promised
    let handed_over = given.graph.is_some_and(|graph| graph.units().iter().any(|u| u.requires.is_some()));
    if handed_over {
        want.equivalence = "tolerance".to_string();
        want.equivalence_reference = None;
        want.equivalence_tolerance = crate::rational::Rational::new(crate::fallback::TOLERANCE.0, crate::fallback::TOLERANCE.1);
    }
    if replaced {
        want.equivalence_reference = Some(crate::plan::SAME_SOLVERS.to_string());
    }
    differs("REQ-OPC-3", "fallback_blocks".to_string(), &!plan.fallback_blocks.is_empty(), &handed_over)?;
    differs("REQ-EX-1", "guarantees.equivalence.kind".to_string(), &g.equivalence, &want.equivalence)?;
    differs("REQ-EX-1", "guarantees.equivalence.reference".to_string(), &g.equivalence_reference, &want.equivalence_reference)?;
    if known {
        differs("REQ-EX-2", "guarantees.equivalence.tolerance".to_string(), &g.equivalence_tolerance, &want.equivalence_tolerance)?;
    }
    differs("REQ-SN-1", "guarantees.equivalence.metric".to_string(), &(&g.task_metric, &g.conversion, &g.sums), &(&None, &None, &None))?;
    differs("REQ-SP-3", "guarantees.conservation".to_string(), &g.conservation, &want.conservation)?;
    if plan.mode == "realtime" && !plan.interfaces.is_empty() && g.stability.status == "verified" {
        return Err(SplitError::plan_invalid("REQ-ST-1", "guarantees.stability", format!("a realtime split is not verified: {}", crate::plan::LATE_VALUES)));
    }
    if !replaced {
        differs("REQ-ST-1", "guarantees.stability".to_string(), &g.stability, &want.stability)?;
    }
    differs("REQ-HEAL-3", "guarantees.recovery".to_string(), &g.recovery, &given.reconstructs.then(|| "approximate".to_string()))?;
    differs("REQ-TASK-3", "guarantees.training".to_string(), &g.training, &want.training)?;
    differs("REQ-MAP-3", "guarantees.fixed_point".to_string(), &g.fixed_point, &want.fixed_point)?;
    differs("REQ-SP-7", "rounds".to_string(), &plan.rounds, &expected.rounds)?;
    differs("REQ-ST-5", "substeps".to_string(), &plan.substeps, &expected.substeps)?;
    differs("REQ-SP-9", "order".to_string(), &plan.order, &expected.order)?;
    differs("REQ-FLOW-2", "part_order".to_string(), &plan.part_order, &expected.part_order)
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
