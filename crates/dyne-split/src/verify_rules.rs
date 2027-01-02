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
//! Then the plan is made a second time, by [`crate::plan::partition_graph`] with the plan's own division given to it
//! ([`Settings::given`]) and from the problem or model in the directory ([`Source`]), and the two are compared field by
//! field, the words apart (`compare`). A guarantee that was made weaker is refused like one that was made stronger.
//! What cannot be worked out again, the report names. The plan of a conversion, and the claims about a replaced solver,
//! are made again from the directory's files by the code that wrote them ([`crate::sn::expected`],
//! [`crate::sn::replace::claims_from_files`]).
//!
//! Of the decisions the warnings and the figures given for an interface are compared; the file of every part is compared with what the split gives it.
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
use crate::matching::{Mode, Settings, Supply};
use crate::plan::{PartitionPlan, PlanOptions, Provenance, Stability, J};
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
    /// `device.yaml`; `resource` is its state the plan was made for.
    pub devices: &'a crate::device_map::DeviceMapInput,
    /// For a plan prepared for the loss of a device: how state is saved.
    pub saves: Option<&'a Saves>,
    /// For the task `train`: what a step sends between the parts, from the part of every unit and the number of parts;
    /// `None` when only a run can count it.
    pub training_traffic: Option<&'a TrainingTraffic<'a>>,
    /// What the file of each part holds, in the order of the plan's parts; `None` for a part without a file.
    pub files: &'a [Option<Vec<u8>>],
    /// For a converted model and for a split with a replaced solver: the plan the files of the directory lead to, made
    /// by the code that wrote it.
    pub from_files: Option<&'a PartitionPlan>,
}

/// How the parts' state is saved (`healing.yaml`).
pub struct Saves {
    pub settings: crate::heal::HealSettings,
    /// In the plan's mode: going back to a save, or no saves at all.
    pub rollback: bool,
    pub none: bool,
}

/// See [`Given::training_traffic`]; the figures are those [`PartitionPlan::set_training`] takes.
pub type TrainingTraffic<'a> = dyn Fn(&[usize], usize) -> Result<Option<Vec<(usize, usize, u64, u64)>>, SplitError> + 'a;

/// Checks the plan against the mandatory rules; the result says what was checked. `E_PLAN_INVALID` with the rule
/// and the place otherwise.
pub fn check(plan: &PartitionPlan, given: &Given<'_>) -> Result<String, SplitError> {
    let said = split_is_allowed(plan, given)?;
    // (last: a wrong figure of the plan itself is named first)
    if !crate::fallback::is_said(plan) {
        return Err(SplitError::plan_invalid("REQ-OPC-3", "decisions", "the warning W_FALLBACK is not the one for the plan's fallback_blocks"));
    }
    explained_as_planned(plan)?;
    Ok(said)
}

fn split_is_allowed(plan: &PartitionPlan, given: &Given<'_>) -> Result<String, SplitError> {
    let devices = &given.resource.devices;
    // every part on a device of its own that exists
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    let mut named: Vec<(String, &str)> = plan.parts.iter().map(|p| (format!("parts[{}].device", p.id), p.device.as_str())).collect();
    named.extend(plan.global.iter().map(|g| ("global.device".to_string(), g.device.as_str())));
    named.extend(plan.global.iter().filter_map(|g| g.replica.as_ref()).map(|r| ("global.replica.device".to_string(), r.device.as_str())));
    named.extend(plan.global.iter().flat_map(|g| g.pieces.iter().enumerate()).map(|(k, p)| (format!("global.pieces[{k}].device"), p.device.as_str())));
    for (place, id) in &named {
        let Some(d) = devices.iter().find(|d| d.id == *id) else {
            return Err(SplitError::plan_invalid("REQ-MAP-1", place.clone(), format!("{id} is not a device of resource.yaml")));
        };
        if !d.observed.alive {
            return Err(SplitError::plan_invalid("REQ-MAP-8", place.clone(), format!("{id} is not alive in resource.yaml")));
        }
    }
    let named_global = &given.resource.global_model;
    if let Some((place, id)) = named.iter().skip(plan.parts.len()).find(|(_, id)| !named_global.is_empty() && !named_global.iter().any(|g| g == id)) {
        return Err(SplitError::plan_invalid("REQ-MAP-1", place.clone(), format!("{id} is not among the devices that `global_model` in resource.yaml names ({})", named_global.join(", "))));
    }
    for p in &plan.parts {
        if devices.iter().any(|d| d.id == p.device && d.parts == Some(false)) {
            return Err(SplitError::plan_invalid("REQ-MAP-1", format!("parts[{}].device", p.id), format!("resource.yaml says `parts: false` for {}", p.device)));
        }
        if let Some(other) = seen.insert(&p.device, p.id) {
            return Err(SplitError::plan_invalid("REQ-SP-7", format!("parts[{}].device", p.id), format!("{} already has part {other}: a device has one part", p.device)));
        }
    }
    let known = settings_of(plan, given.settings)?;
    // without the settings: the rules that do not depend on them (all of a device's memory, no time limits)
    let settings = known.as_ref().map_or(Settings { memory_share: (1, 1), ..Settings::default() }, |k| k.matcher.clone());
    // a piece of a global model beside the small model on its device
    for (k, piece) in plan.global.iter().flat_map(|g| g.pieces.iter().enumerate()) {
        let has = devices.iter().find(|d| d.id == piece.device).map_or(0, |d| d.memory_bytes);
        let limit = has as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128;
        let taken = piece.memory_bytes + plan.parts.iter().filter(|p| p.device == piece.device).map(|p| p.memory_bytes).sum::<u64>();
        if taken as u128 > limit {
            return Err(SplitError::plan_invalid("REQ-SP-5", format!("global.pieces[{k}].memory_bytes"), format!("{taken} bytes on {} with what is there besides, which may use {limit}", piece.device)));
        }
    }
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
        // only a dense network in the synchronous mode comes here: its guarantees can be stated without the graph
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

    // the split again, by the code that made it, with the plan's own division given to it: everything the plan says
    // is then compared with what its inputs give (REQ-IN-1)
    let suspended: Vec<crate::heal::Suspended> = plan.suspended.iter().map(|(unit, reason, text)| crate::heal::Suspended { unit: *unit, reason: reason.clone(), text: text.clone() }).collect();
    let (rest, old);
    let (split_graph, number): (&CouplingGraph, Vec<u64>) = if suspended.is_empty() {
        (graph, (0..graph.len() as u64).collect())
    } else {
        (rest, old) = crate::suspend::without(graph, &suspended)?;
        (&rest, old)
    };
    let supply = Supply::from_device_graph(&given.resource.graph_with(&settings.sharing));
    let part_of = plan.part_of_units_partial(number.iter().max().map_or(0, |&m| m as usize + 1));
    let device_of: Vec<usize> = plan.parts.iter().map(|p| supply.devices.iter().position(|d| d.id == p.device).expect("checked above")).collect();
    let global_fields = split_graph.global_fields();
    let mut assignment = Vec::with_capacity(number.len());
    for (x, &u) in split_graph.units().iter().zip(&number) {
        // (the units of a field that is the global component are in no part)
        if global_fields.contains(&x.field) {
            continue;
        }
        match device_of.get(part_of[u as usize]) {
            Some(&d) => assignment.push(d),
            None => return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", format!("unit {u} is in no part"))),
        }
    }
    // (without the settings the evaluation leaves the realtime limits out, but the plan is one of its mode)
    let matcher = Settings { mode: defaults_of(&plan.mode).mode, given: Some(std::sync::Arc::new(assignment)), ..settings.clone() };
    let mut provenance = Provenance { given_directly: matches!(given.source, Source::Direct), ..Provenance::default() };
    if let Source::Problem { file, .. } = given.source {
        provenance.template_sha256 = Some(file.template().sha256_hex());
        provenance.instance_sha256 = Some(file.instance.sha256_hex());
    }
    let options = options_for(plan, given, known.as_ref(), split_graph)?;
    let split_for = |resource: &Resource| {
        let mut devices = given.devices.with_observed(resource.clone());
        devices.generated_from_nodes = plan.input.generated_device_yaml.as_ref().map(|_| resource.devices.len());
        crate::plan::partition_graph(split_graph, &devices, &matcher, &provenance, &options)
    };
    let made = split_for(given.resource).or_else(|e| {
        // a plan for going on without the global component, whose device held no part: the plan with that device there, less
        // the component, as [`crate::heal`] makes it. That no other device can hold it is what the error just said.
        let lost = plan.decisions.iter().find(|d| d.rule == "W_DEGRADED").and_then(|d| d.evidence.iter().find(|(k, _)| k == "failed_device")).map(|(_, id)| id.as_str());
        let Some(lost) = lost.filter(|_| plan.global_lost() && plan.suspended.iter().all(|s| s.1 != "global")) else { return Err(e) };
        let mut with = given.resource.clone();
        if !with.set_alive(lost, true).unwrap_or(false) {
            return Err(e);
        }
        let Ok(mut made) = split_for(&with) else { return Err(e) };
        if made.plan.global.as_ref().is_none_or(|g| g.device != lost) {
            return Err(e);
        }
        let sensors = crate::traffic::Sensors::of(&made.demand);
        let sensors = crate::heal::sensors_without(&mut made, &sensors, lost)?;
        crate::heal::lose_global(&mut made.plan, lost, &e);
        if let Some(t) = sensors {
            crate::heal::state_sensors(&mut made.plan, &t);
        }
        made.plan.input.devices_sha256 = given.resource.sha256();
        Ok(made)
    });
    let made = made.map_err(|e| {
        if e.code == ErrorCode::PlanInvalid {
            return e;
        }
        SplitError::plan_invalid(rule_of(e.code), "parts", format!("the split breaks a mandatory rule: {} ({})", e.message, e.code.as_str()))
    })?;
    if matches!(given.source, Source::Rebuilt) {
        rebuilt_claims(plan)?;
        let want = given.from_files.ok_or_else(|| SplitError::plan_invalid("REQ-SN-1", "plan.json", "the files of the conversion are missing"))?;
        every_field(plan, want)?;
        return Ok(format!("the split keeps the mandatory rules; its figures are those the files of the conversion give; the measure a converted model is judged by needs its data and was not worked out again; not compared: {}{unknown}", crate::sn::expected::TAKEN_OVER.join("; ")));
    }
    let left_out = compare(plan, made, given, &number, &suspended, &matcher, known.is_some())?;
    Ok(format!("the split keeps the mandatory rules; its figures and guarantees are those the inputs give{left_out}{unknown}"))
}

/// Compares the whole plan with `made`, the split its inputs give for its own division. The result says what could
/// not be compared, beside the words (the decisions and the notes).
fn compare(plan: &PartitionPlan, made: crate::plan::Partitioned, given: &Given<'_>, number: &[u64], suspended: &[crate::heal::Suspended], matcher: &Settings, known: bool) -> Result<String, SplitError> {
    let mut made = made;
    let graph = given.graph.expect("only called with a graph");
    let mut not_compared: Vec<&str> = Vec::new();
    // what is recorded after the split: the units left out, a training step's traffic, the saves
    if let Some(saves) = &given.saves {
        let share = matcher.memory_share;
        if !saves.none {
            crate::heal::write_saves(&mut made, given.resource, &saves.settings, share, saves.rollback)?;
        }
    }
    if let Some(replica) = plan.global.as_ref().and_then(|g| g.replica.as_ref()) {
        crate::replica::add_global_replica(&mut made, &replica.device, matcher).map_err(|e| {
            if e.code == ErrorCode::PlanInvalid {
                return e;
            }
            SplitError::plan_invalid(rule_of(e.code), "global.replica", format!("{} ({})", e.message, e.code.as_str()))
        })?;
    }
    if !suspended.is_empty() {
        crate::suspend::lift_plan(&mut made.plan, number, suspended, graph);
    }
    let (mut want, artifacts) = (made.plan, made.artifacts);
    want.input.graph_sha256 = plan.input.graph_sha256.clone();
    crate::board_files::taken_over(plan, &mut want);
    if let Some(traffic) = given.training_traffic {
        match traffic(&made.matching.part, plan.parts.len())? {
            Some(t) => want.set_training(&t)?,
            None => {
                not_compared.push("the bytes of a training step, which `dyne train` measured");
                // the bytes are taken from the plan's interfaces; its traffic, load, times and power have to follow from them
                let sent: Vec<_> = plan.interfaces.iter().filter_map(|i| i.training.map(|(forward, backward)| (i.a, i.b, forward, backward))).collect();
                want.set_training(&sent)?;
            }
        }
    }
    if plan.global_lost() {
        // a plan for the time while the global component is away: the structure is the model's, which has one
        want.structure_native.global_model = true;
        want.kind = want.structure_native.kind(want.keeps_the_original()).to_string();
    }
    want.task = plan.task.clone();
    want.guarantees.recovery = given.reconstructs.then(|| "approximate".to_string());
    // parts another runtime runs: the graph's units say so, and then no bit is promised
    if graph.units().iter().any(|u| u.requires.is_some()) {
        want.guarantees.equivalence = "tolerance".to_string();
        want.guarantees.equivalence_reference = None;
        want.guarantees.equivalence_tolerance = crate::rational::Rational::new(crate::fallback::TOLERANCE.0, crate::fallback::TOLERANCE.1);
        if !plan.fallback_blocks.is_empty() {
            want.fallback_blocks = plan.fallback_blocks.clone();
            not_compared.push("the nodes of the parts ONNX Runtime runs");
        }
    }
    // another runtime than Dyne's own computes parts of the model (the crate dyne-gpu): no bit is promised
    if let Some(backend) = &plan.guarantees.backend {
        if plan.guarantees.equivalence_tolerance.is_none() {
            return Err(SplitError::plan_invalid("REQ-EX-1", "guarantees.equivalence.tolerance", format!("{backend} computes parts of the model, and the plan states no tolerance")));
        }
        want.guarantees.equivalence = "tolerance".to_string();
        want.guarantees.equivalence_reference = None;
        want.guarantees.equivalence_tolerance = plan.guarantees.equivalence_tolerance;
        want.guarantees.backend = Some(backend.clone());
        not_compared.push("the tolerance of the parts another runtime computes");
    }
    if matches!(given.source, Source::Problem { replaced: true, .. }) {
        let files = given.from_files.ok_or_else(|| SplitError::plan_invalid("REQ-HY-1", "parts", "the networks of the replaced solvers are missing"))?;
        for (w, p) in want.parts.iter_mut().zip(&files.parts) {
            w.solver = p.solver.clone();
        }
        want.guarantees.stability = files.guarantees.stability.clone();
        want.guarantees.equivalence_reference = files.guarantees.equivalence_reference.clone();
        want.kind = files.kind.clone();
    }
    // the files a part is in are compared by their hashes, and the fallback plans are checked one by one
    for (w, p) in want.parts.iter_mut().zip(&plan.parts) {
        (w.artifact, w.artifact_sha256) = (p.artifact.clone(), p.artifact_sha256.clone());
    }
    (want.fallbacks, want.single_points) = (plan.fallbacks.clone(), plan.single_points.clone());
    // the settings' hash was compared with their file
    want.input.config_sha256 = plan.input.config_sha256.clone();
    if !known {
        want.guarantees.equivalence_tolerance = plan.guarantees.equivalence_tolerance;
        want.networks = plan.networks.clone();
        for (w, i) in want.interfaces.iter_mut().zip(&plan.interfaces) {
            w.transfer_s = i.transfer_s;
        }
        not_compared.push("the hash of the settings, the tolerances, the networks' loads and the transfer times, which depend on the settings");
    }
    if known {
        same_reasons(plan, &want)?;
    } else {
        not_compared.push("the warnings and the figures of the reasons, which depend on the settings");
    }
    // whether that tolerance is a bound, a criterion or absent for a reason stands in a note
    let of_tolerance = |p: &PartitionPlan| -> Vec<String> { p.analysis.notes.iter().filter(|n| n.starts_with("tolerance_to_plain_single_device ")).cloned().collect() };
    if known {
        differs("REQ-EX-2", "analysis.notes (tolerance_to_plain_single_device)".to_string(), &of_tolerance(plan), &of_tolerance(&want))?;
    }
    // the words
    (want.decisions, want.analysis.notes) = (plan.decisions.clone(), plan.analysis.notes.clone());
    claims(plan, &want)?;
    every_field(plan, &want)?;
    // every part's file is that part's: the same units, and the same values sent and received
    if suspended.is_empty() {
        for (k, p) in plan.parts.iter().enumerate() {
            let Some(file) = given.files.get(k).and_then(Option::as_ref) else { continue };
            let made = artifacts.iter().find(|(name, _)| Some(name) == p.artifact.as_ref()).map(|(_, text)| text.as_str());
            is_the_parts(p, file, made)?;
        }
        if let Source::Problem { file, .. } = given.source {
            if !crate::part_module::are_the_parts(plan, graph.len(), file, given.files)? {
                not_compared.push("what the parts' modules exchange (this build has no solver for microcontrollers)");
            }
        }
    }
    Ok(if not_compared.is_empty() { String::new() } else { format!("; not compared: {}", not_compared.join("; ")) })
}

/// `E_PLAN_INVALID` with the place of the first field in which `plan` is not `want`.
fn every_field(plan: &PartitionPlan, want: &PartitionPlan) -> Result<(), SplitError> {
    let (said, is) = (plan.json(), want.json());
    let member = |j: &J, key: &str| match j {
        J::Obj(m) => m.iter().find(|x| x.0 == key).map_or(J::Null, |x| x.1.clone()),
        _ => J::Null,
    };
    // (the traffic first: a network's load follows from it)
    let first = ["traffic", "networks"].iter().find_map(|key| first_difference(&member(&said, key), &member(&is, key), key.to_string()));
    if let Some((place, said, is)) = first.or_else(|| first_difference(&said, &is, String::new())) {
        let rule = match place.split(['.', '[']).next().unwrap_or_default() {
            "traffic" => "REQ-TRAF-1",
            "networks" => "REQ-MAP-7",
            "global" if place.contains("links") => "REQ-MAP-2",
            "global" => "REQ-GL-1",
            "checkpoint" => "REQ-HEAL-3",
            _ => "REQ-PLAN-1",
        };
        return Err(SplitError::plan_invalid(rule, place, format!("the plan says {said}, its inputs give {is}")));
    }
    Ok(())
}

/// The warnings, and the figures in the reasons of every interface, are those of `made`: they are how a plan says that
/// something is wrong with it, and none may be missing, changed or added. The words are not compared, nor what is added
/// after the split: that a part's module sends values (`REQ-EXC-2`), that a running plan is degraded, that ONNX Runtime
/// runs a part (compared with the plan's own list of those parts), and that a device has no fallback plan.
pub(crate) fn same_reasons(plan: &PartitionPlan, made: &PartitionPlan) -> Result<(), SplitError> {
    let figures = |p: &PartitionPlan| -> Vec<(String, Vec<(String, String)>)> {
        let at = |d: &crate::plan::Decision| d.interface.map_or(d.rule.clone(), |i| format!("{} at interface {i}", d.rule));
        p.decisions.iter().filter(|d| (d.interface.is_some() && d.rule != "REQ-EXC-2") || (d.rule.starts_with("W_") && d.rule != "W_DEGRADED" && d.rule != "W_FALLBACK" && d.rule != "W_NO_FALLBACK")).map(|d| (at(d), d.evidence.clone())).collect()
    };
    let (says, gives) = (figures(plan), figures(made));
    let k = says.iter().zip(&gives).take_while(|(a, b)| a == b).count();
    let shown = |x: Option<&(String, Vec<(String, String)>)>| x.map_or("no more".to_string(), |(at, evidence)| format!("{at} ({})", evidence.iter().map(|(n, v)| format!("{n} {v}")).collect::<Vec<_>>().join(", ")));
    if says.len() == k && gives.len() == k {
        return Ok(());
    }
    Err(SplitError::plan_invalid("REQ-SP-8", "decisions", format!("the plan gives as the next reason {}, and its inputs give {}", shown(says.get(k)), shown(gives.get(k)))))
}

/// The bytes and the path in the decision on an interface are those of the interface: the reasons explain this plan.
fn explained_as_planned(plan: &PartitionPlan) -> Result<(), SplitError> {
    for (k, d) in plan.decisions.iter().enumerate().filter(|(_, d)| d.rule == "REQ-SP-7" || d.rule == "REQ-SN-2") {
        let Some(id) = d.interface else { continue };
        let Some(i) = plan.interfaces.iter().find(|i| i.id == id) else {
            return Err(SplitError::plan_invalid("REQ-SP-7", format!("decisions[{k}].interface"), format!("the plan has no interface {id}")));
        };
        for (name, said) in &d.evidence {
            let is = match name.as_str() {
                "bytes_a_to_b" => i.exchange.bytes_a_to_b.to_string(),
                "bytes_b_to_a" => i.exchange.bytes_b_to_a.to_string(),
                "path" => i.link.join(" > "),
                _ => continue,
            };
            if *said != is {
                return Err(SplitError::plan_invalid("REQ-SP-7", format!("decisions[{k}].evidence.{name}"), format!("it says {said}, and interface {id} has {is}")));
            }
        }
    }
    Ok(())
}

/// Whether the description `file` is the one of part `p`; `made` is the description the split gives. Only what the part
/// is and what it exchanges is compared: `dyne replace --artifact` may change the rest.
fn is_the_parts(p: &crate::plan::PlanPart, file: &[u8], made: Option<&str>) -> Result<(), SplitError> {
    let place = format!("parts[{}].artifact", p.id);
    let (Some(name), Some(made)) = (&p.artifact, made) else { return Ok(()) };
    if !name.ends_with(".json") {
        return Ok(());
    }
    let read = |text: &str| crate::json::parse(text).map_err(|_| SplitError::plan_invalid("REQ-OPS-2", place.clone(), format!("{name} is not JSON")));
    let text = std::str::from_utf8(file).map_err(|_| SplitError::plan_invalid("REQ-OPS-2", place.clone(), format!("{name} is not UTF-8 text")))?;
    let (said, is) = (read(text)?, read(made)?);
    for key in ["part", "units", "interfaces", "global"] {
        if said.get(key) != is.get(key) {
            return Err(SplitError::plan_invalid("REQ-OPS-2", place, format!("`{key}` in {name} is not what the plan gives part {}", p.id)));
        }
    }
    let solver = said.get("solver").and_then(crate::json::Value::as_str);
    if solver != Some(p.solver.as_str()) {
        return Err(SplitError::plan_invalid("REQ-OPS-2", place, format!("{name} names the solver {}, and the plan {}", solver.unwrap_or("nothing"), p.solver)));
    }
    Ok(())
}

/// The first place where two JSON values differ, with what stands there in each.
fn first_difference(a: &J, b: &J, place: String) -> Option<(String, String, String)> {
    let shown = |j: &J| {
        let text = j.text();
        if text.chars().count() > 200 { text.chars().take(200).chain("...".chars()).collect() } else { text }
    };
    match (a, b) {
        (J::Obj(x), J::Obj(y)) if x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.0 == q.0) => {
            x.iter().zip(y).find_map(|(p, q)| first_difference(&p.1, &q.1, if place.is_empty() { p.0.to_string() } else { format!("{place}.{}", p.0) }))
        }
        (J::Obj(x), J::Obj(y)) => {
            // a field that only one of the two has
            let only = |x: &[(&'static str, J)], y: &[(&'static str, J)]| x.iter().find(|p| y.iter().all(|q| q.0 != p.0)).map(|p| (p.0, shown(&p.1)));
            let at = |key: &str| if place.is_empty() { key.to_string() } else { format!("{place}.{key}") };
            let nothing = "nothing".to_string();
            only(x, y).map(|(k, v)| (at(k), v, nothing.clone())).or_else(|| only(y, x).map(|(k, v)| (at(k), nothing, v)))
        }
        (J::Arr(x), J::Arr(y)) if x.len() == y.len() => x.iter().zip(y).enumerate().find_map(|(i, (p, q))| first_difference(p, q, format!("{place}[{i}]"))),
        _ => {
            let (said, is) = (shown(a), shown(b));
            (a != b).then_some((place, said, is))
        }
    }
}

/// The floating-point format that every part of a plan computes in, if it is one.
fn one_format(plan: &PartitionPlan) -> Option<crate::device_map::Numeric> {
    use crate::device_map::Numeric;
    [Numeric::F32, Numeric::F64].into_iter().find(|n| plan.parts.iter().all(|p| p.target.1 == n.name()))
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
            o.fixed_point_bound = crate::fixed_run::plan_bound(file, plan)?;
            (o.stability, o.substeps) = crate::plan::instance_stability(&file.template(), &file.instance, true)?;
            o.neighbour_weights = crate::plan::neighbour_weights(&file.template(), &file.instance);
            let made = crate::template::instantiate(&file.template(), &file.instance).map_err(SplitError::from)?;
            o.shape = made.provenance.iter().map(|p| (p.possible, p.removed_by_geometry, p.removed_by_coefficient)).collect();
            if o.substeps > 1 {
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
        Source::Body => PlanOptions { stability: Stability::of_joint_tree(), ..settings.plan_options("classical") },
        // (a converted model computes in one format of its own on devices of any; the plan made again from its files names it)
        Source::Rebuilt => PlanOptions { model_dtype: given.from_files.and_then(one_format), ..settings.plan_options("classical") },
        Source::Direct => PlanOptions { stability: Stability { status: "not_applicable".to_string(), method: "none".to_string(), evidence: Vec::new() }, ..PlanOptions::default() },
    };
    // (without the settings: the solve ends as the plan's entry says, and its interfaces must say the same)
    if let (None, Some(s)) = (known, &plan.solver) {
        (options.tolerance, options.single_tolerance) = (s.tolerance, s.tolerance);
        (options.max_exchanges, options.solve_rounds, options.rounds_from_condition) = (s.max_rounds, s.counted_rounds, false);
    }
    // (the descriptions too: the files are compared with them)
    options.artifacts = !matches!(given.source, Source::Direct | Source::Rebuilt);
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
    // (sums in the model's own format: a Transformer; which of the two it is, the plan made again says)
    let sums = g.sums.as_deref().filter(|&s| s == "f32").or(Some("f64"));
    differs("REQ-SN-5", "guarantees.equivalence.sums".to_string(), &g.sums.as_deref(), &g.conversion.as_ref().and(sums))
}

/// What `plan` says against `expected`, the plan its own inputs give: the claims that belong to a rule, which the error
/// names. [`compare`] looks at all the rest.
fn claims(plan: &PartitionPlan, expected: &PartitionPlan) -> Result<(), SplitError> {
    differs("REQ-PLAN-1", "parts".to_string(), &plan.parts.len(), &expected.parts.len())?;
    for (p, e) in plan.parts.iter().zip(&expected.parts) {
        let at = |what: &str| format!("parts[{}].{what}", p.id);
        differs("REQ-SP-7", at("device"), &p.device, &e.device)?;
        differs("REQ-PLAN-1", at("units"), &p.units, &e.units)?;
        differs("REQ-SP-5", at("memory_bytes"), &p.without_saves().memory_bytes, &e.without_saves().memory_bytes)?;
        differs("REQ-PLAN-1", at("compute"), &p.compute, &e.compute)?;
        differs("REQ-ST-5", at("substeps"), &p.substeps, &e.substeps)?;
        differs("REQ-MAP-3", at("target"), &p.target, &e.target)?;
        differs("REQ-HY-1", at("solver"), &p.solver, &e.solver)?;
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
        differs("REQ-EXC-1", at("exchange.per_step"), &i.exchange.per_step, &e.exchange.per_step)?;
        differs("REQ-EXC-1", at("exchange.direction"), &i.exchange.direction, &e.exchange.direction)?;
        differs("REQ-EXC-1", at("exchange.bytes_a_to_b"), &i.exchange.bytes_a_to_b, &e.exchange.bytes_a_to_b)?;
        differs("REQ-EXC-1", at("exchange.bytes_b_to_a"), &i.exchange.bytes_b_to_a, &e.exchange.bytes_b_to_a)?;
        differs("REQ-EXC-1", at("bytes"), &i.bytes, &e.bytes)?;
        differs("REQ-MAP-6", at("power_w"), &i.power_w, &e.power_w)?;
    }
    // (whether there is a global component is checked with the component itself)
    let of_parts = |s: &crate::plan::StructureNative| (s.device_mapping, s.matching, s.neighbor_only);
    differs("REQ-SN-1", "structure_native (device_mapping, matching, neighbor_only)".to_string(), &of_parts(&plan.structure_native), &of_parts(&expected.structure_native))?;
    let (g, want) = (&plan.guarantees, &expected.guarantees);
    differs("REQ-OPC-3", "fallback_blocks".to_string(), &!plan.fallback_blocks.is_empty(), &!expected.fallback_blocks.is_empty())?;
    differs("REQ-EX-1", "guarantees.equivalence.kind".to_string(), &g.equivalence, &want.equivalence)?;
    differs("REQ-EX-1", "guarantees.equivalence.reference".to_string(), &g.equivalence_reference, &want.equivalence_reference)?;
    differs("REQ-EX-2", "guarantees.equivalence.tolerance".to_string(), &g.equivalence_tolerance, &want.equivalence_tolerance)?;
    differs("REQ-SN-1", "guarantees.equivalence.metric".to_string(), &(&g.task_metric, &g.conversion, &g.sums), &(&None, &None, &None))?;
    differs("REQ-SP-3", "guarantees.conservation".to_string(), &g.conservation, &want.conservation)?;
    if plan.mode == "realtime" && !plan.interfaces.is_empty() && g.stability.status == "verified" && want.stability.status != "verified" {
        return Err(SplitError::plan_invalid("REQ-ST-1", "guarantees.stability", format!("a realtime split is not verified: {}", crate::plan::LATE_VALUES)));
    }
    differs("REQ-ST-1", "guarantees.stability".to_string(), &g.stability, &want.stability)?;
    differs("REQ-HEAL-3", "guarantees.recovery".to_string(), &g.recovery, &want.recovery)?;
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
