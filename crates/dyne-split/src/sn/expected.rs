//! The plan an output directory's own files lead to, for `dyne verify` (issue #561).
//!
//! [`expected_plan`] makes the plan of a conversion again from what lies beside it (the model or the parts' weights,
//! `graph.dcg`, `device.yaml`, the settings), with the plan's own division into parts and without training. It is the
//! code that wrote the plan, so a figure that was changed afterwards differs. Files that do not belong to each other
//! are `E_PLAN_INVALID` with their name.
//!
//! Some things only the plan says, and they are taken from it: [`TAKEN_OVER`].
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::path::Path;
use std::prelude::v1::*;

use crate::device_map::DeviceMapInput;
use crate::error::{SplitError, SplitResult};
use crate::plan::{PartitionPlan, PlanOptions, Provenance, Stability};
use crate::rational::Rational;
use crate::sn::run::Loaded;
use crate::sn::{inherit, stability, Converted};

/// What [`expected_plan`] cannot work out and takes over from the plan: the division, and for a conversion by training
/// or from coefficients the measure with what it was reached with (the training data are not in the directory).
pub const TAKEN_OVER: [&str; 8] = [
    "parts[].device and parts[].units",
    "guarantees.equivalence: metric, value, threshold, data_sha256, seed, batch, steps and the values of groups (the measure of every output) of a conversion judged by a measure",
    "guarantees.stability: that an unverified result was allowed",
    "guarantees.stability.method: which of the checks was asked for (each is made again)",
    "structure_native.matching",
    "input.generated_device_yaml: that the device map was generated from a number",
    "decisions: the texts, the alternatives and what is about the whole plan, but for the warnings",
    "analysis.notes",
];

/// See the [module description](self). For a directory that is not the output of a conversion `E_BAD_INPUT`.
pub fn expected_plan(dir: &Path, plan: &PartitionPlan) -> SplitResult<PartitionPlan> {
    let settings = settings(dir, plan)?;
    let mut made = if inherit::is_inherited(dir) {
        inherit::expected(dir, plan, settings.matcher)?
    } else if crate::sn::run::is_converted(dir) {
        converted(dir, plan, settings.matcher)?
    } else {
        return Err(SplitError::bad_input("plan.json", "the directory is not the output of a conversion"));
    };
    // the format a part is said to be made for is the one its file computes in
    for p in &plan.parts {
        let name = p.artifact.clone().unwrap_or_default();
        let own = crate::json::parse(&read(dir, &name)?).ok().and_then(|v| v.get("format").and_then(|f| f.as_str()).map(str::to_string));
        if own.as_deref() != Some(&*p.target.1) {
            return Err(SplitError::plan_invalid("REQ-MAP-3", format!("parts[{}].target", p.id), format!("the plan says {}, and the part computes in {}", p.target.1, own.unwrap_or_else(|| "no format".to_string()))));
        }
    }
    // the warnings, and what is said of every interface, are figures; the rest of the reasons are the search's words
    crate::verify_rules::same_reasons(plan, &made)?;
    made.decisions.clone_from(&plan.decisions);
    crate::board_files::taken_over(plan, &mut made);
    made.analysis.notes.clone_from(&plan.analysis.notes);
    Ok(made)
}

fn read(dir: &Path, name: &str) -> SplitResult<String> {
    std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e))
}

/// The device map in `device.yaml`, as given or as generated from the number the plan was made for.
pub(crate) fn settings(dir: &Path, plan: &PartitionPlan) -> SplitResult<crate::commands::PartitionSettings> {
    let path = dir.join(crate::verify_rules::SETTINGS_FILE);
    let text = if path.exists() { Some(read(dir, crate::verify_rules::SETTINGS_FILE)?) } else { None };
    crate::verify_rules::split_settings(plan, text.as_deref())?
        .ok_or_else(|| SplitError::plan_invalid("REQ-PLAN-1", "input.config_sha256", "the settings of the split are not the defaults, and settings.txt is not in the directory"))
}

pub(crate) fn devices(dir: &Path, plan: &PartitionPlan) -> SplitResult<DeviceMapInput> {
    let given = DeviceMapInput::from_yaml(&read(dir, "device.yaml")?)?;
    let generated_from_nodes = plan.input.generated_device_yaml.as_ref().map(|_| given.map.devices.len());
    Ok(DeviceMapInput { generated_from_nodes, ..given })
}

/// `E_PLAN_INVALID` for the first of `files` (name, text) that `dir` holds otherwise.
pub(crate) fn same_files(dir: &Path, files: &[(String, String)]) -> SplitResult<()> {
    for (name, text) in files {
        if &read(dir, name)? != text {
            return Err(SplitError::plan_invalid("REQ-SN-1", name, "the file is not the one that belongs to the model, the devices and the division"));
        }
    }
    Ok(())
}

fn converted(dir: &Path, plan: &PartitionPlan, matcher: crate::matching::Settings) -> SplitResult<PartitionPlan> {
    let devices = devices(dir, plan)?;
    let resource = devices.resource()?;
    let mut c = Converted::from_loaded(dir, &Loaded::from_dir(dir)?)?;
    let numbers: Option<Vec<usize>> = plan.parts.iter().map(|p| resource.devices.iter().position(|d| d.id == p.device)).collect();
    let numbers = numbers.ok_or_else(|| SplitError::plan_invalid("REQ-MAP-1", "parts", "a part's device is not in device.yaml"))?;
    let division: Vec<usize> = c.model.part_of_place.iter().map(|&p| numbers[p]).collect();
    let solvers: Vec<String> = plan
        .parts
        .iter()
        .map(|p| {
            let name = p.artifact.clone().unwrap_or_default();
            let v = crate::json::parse(&read(dir, &name)?).map_err(|e| SplitError::bad_input(&name, format!("{e:?}")))?;
            v.get("solver").and_then(|s| s.as_str()).map(str::to_string).ok_or_else(|| SplitError::bad_input(&name, "\"solver\" is missing"))
        })
        .collect::<SplitResult<_>>()?;
    let options = PlanOptions { solver: solvers.first().cloned().unwrap_or_default(), artifacts: false, stability: Stability::of_network("infer"), model_dtype: (!c.settings.problem).then_some(crate::device_graph::numeric_of(c.model.format)), ..PlanOptions::default() };
    let part = crate::plan::plan_division(&c.coupling, &devices, &matcher, &Provenance::default(), &options, &division)?;
    let mut base = part.plan;
    if base.parts.iter().map(|p| &p.device).ne(plan.parts.iter().map(|p| &p.device)) {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", "the parts are not in the order of the split"));
    }
    base.parts.iter_mut().zip(solvers).for_each(|(p, solver)| p.solver = solver);
    let said = &plan.guarantees.stability;
    let method = stability::synchronous_method(said);
    if method == stability::METHOD {
        base.guarantees.stability = stability::record(&stability::model_gain(&c.model));
    } else if method == crate::sn::command::STEP_LIMIT {
        // one step with the coefficients of the problem, whose condition is checked
        let file = crate::problem_file::parse(&read(dir, "problem.toml")?).map_err(SplitError::from)?;
        crate::plan::instance_stability(&file.template(), &file.instance, false)?;
        if !c.direct || !c.model.classical.is_empty() {
            return Err(SplitError::plan_invalid("REQ-ST-1", "guarantees.stability", "the weights are not the coefficients of the problem's own step"));
        }
        base.guarantees.stability = crate::sn::command::own_step();
    }
    let allowed = said.evidence.iter().any(|(k, _)| k == stability::ALLOWED);
    if stability::is_late(said) {
        base.guarantees.stability = stability::late(&base.guarantees.stability, &c.model, allowed);
    } else if allowed {
        stability::allow(&mut base.guarantees.stability);
    }
    c.plan = base;
    let rate_hz = c.coupling.units().iter().map(|u| u.rate_hz).max().unwrap_or(Rational::ONE);
    let halo = c.settings.halo;
    c.rebuild(&resource, &part.supply, halo, rate_hz, true)?;
    same_files(dir, &c.artifacts)?;
    // what the plan's file says of the weights besides
    let member = |text: &str| crate::json::parse(text).ok().and_then(|v| v.get("weights").cloned());
    if member(&c.plan_json()) != member(&read(dir, "plan.json")?) {
        return Err(SplitError::plan_invalid("REQ-SN-1", "weights", "it is not what the files of the weights give"));
    }
    // the saves of its state, as healing.yaml asks for them
    if let Some(heal) = crate::heal_cmd::saving_of(dir)? {
        // (for the devices as device.yaml gives them: resource.yaml may have been changed by a run)
        c.save_state(&heal, &resource)?;
    }
    Ok(c.plan)
}
