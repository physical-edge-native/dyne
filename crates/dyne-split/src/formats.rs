//! Which number format a run computes in, against the formats of the devices its plan was made for (issue #561;
//! requirements REQ-MAP-3 and REQ-DET-2 of the maintainer's instructions).
//!
//! A plan names per part the format it is generated for (`parts[].target.numeric`: the device's `numeric`, unless
//! the model has a data type of its own). A run that computes in another format would give other bits than those
//! devices do, and its comparison with one device would say nothing about them. So every run of a problem checks
//! the plan first ([`check`]) and stops with `E_MODE_UNSUPPORTED`, naming the device and its format, if it does not
//! compute in that format. Bits are the same only between devices of the same format (REQ-DET-2); a synchronous run (mode `exact`)
//! over devices of different floating-point formats therefore stops as well.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::string::String;
use std::vec::Vec;

use crate::builtin_run::Arithmetic;
use crate::device_map::Numeric;
use crate::error::SplitError;
use crate::plan::PartitionPlan;

/// Every part's format must be one the run `what` computes in (`computes`); `formats` says them in words.
pub fn check(plan: &PartitionPlan, what: &str, formats: &str, computes: &dyn Fn(Numeric) -> bool) -> Result<(), SplitError> {
    for part in &plan.parts {
        let name = &part.target.1;
        let numeric = Numeric::from_name(name)
            .ok_or_else(|| SplitError::plan_invalid("REQ-MAP-3", format!("parts[{}].target.numeric", part.id), format!("`{name}` is not a number format")))?;
        if !computes(numeric) {
            let kind = if matches!(numeric, Numeric::Fixed { .. }) { " (a fixed-point format)" } else { "" };
            return Err(SplitError::mode_unsupported(
                plan.mode.clone(),
                format!("the device `{}` (part {}) computes in {name}{kind}, and {what} computes in {formats}; a run in another format would not give this device's values. To run this split here, state `numeric: f64` for the device in the device map and split again; the plan itself is valid for the device", part.device, part.id),
            ));
        }
    }
    Ok(())
}

/// [`check`] for a run that computes in 64-bit floating point only.
pub fn check_f64(plan: &PartitionPlan, what: &str) -> Result<(), SplitError> {
    check(plan, what, "f64 only", &|n| n == Numeric::F64)
}

fn of(numeric: Numeric) -> Option<Arithmetic> {
    match numeric {
        Numeric::F64 => Some(Arithmetic::F64),
        Numeric::F32 => Some(Arithmetic::F32),
        _ => None,
    }
}

/// The floating-point format of every part, for a run that lets every part compute in its own.
pub fn floats(plan: &PartitionPlan, what: &str) -> Result<Vec<Arithmetic>, SplitError> {
    check(plan, what, "f64 or f32", &|n| of(n).is_some())?;
    Ok(plan.parts.iter().map(|p| Numeric::from_name(&p.target.1).and_then(of).expect("checked above")).collect())
}

/// The one floating-point format all parts compute in, for a synchronous run. Parts of different formats have no synchronous
/// run: equal bits are promised between devices of one format only (REQ-DET-2).
pub fn one_float(plan: &PartitionPlan, what: &str) -> Result<Arithmetic, SplitError> {
    let formats = floats(plan, what)?;
    let first = formats.first().copied().unwrap_or_default();
    if let Some(i) = formats.iter().position(|&f| f != first) {
        return Err(SplitError::mode_unsupported(
            plan.mode.clone(),
            format!(
                "the device `{}` (part {}) computes in {}, and the device `{}` (part {}) in {}; devices of different floating-point formats do not give the bits of one device, so {what} needs one format on all of them (`numeric` in the device map) or the realtime mode",
                plan.parts[i].device, plan.parts[i].id, formats[i].name(), plan.parts[0].device, plan.parts[0].id, first.name()
            ),
        ));
    }
    Ok(first)
}

/// What the parts of a plan compute in, for its run.
#[derive(Clone, Debug, PartialEq)]
pub enum Formats {
    /// Every part in floating point: one format per part. A synchronous run has the same for all.
    Floats(Vec<Arithmetic>),
    /// The heat step with parts in fixed point, the others in `f64`.
    WithFixed,
}

/// The formats `dyne run` runs the plan of a built-in problem (`kind`) in, or why it has no run in the formats of
/// the plan's parts: the one place that says it, for the run and for the note `dyne partition` prints ([`note`]).
pub fn problem_run(plan: &PartitionPlan, kind: &str) -> Result<Formats, SplitError> {
    let realtime = plan.mode == "realtime";
    let what = format!("the {}run of \"{kind}\"", if realtime { "realtime " } else { "" });
    // (fixed point needs a bound of its error, which only the explicit heat step has)
    if kind == "heat" && plan.parts.iter().any(|p| matches!(Numeric::from_name(&p.target.1), Some(Numeric::Fixed { .. }))) {
        check(plan, &what, "f64 or fixed point where a device is in fixed point", &|n| matches!(n, Numeric::F64 | Numeric::Fixed { .. }))?;
        return Ok(Formats::WithFixed);
    }
    if realtime && !matches!(kind, "heat" | "wave" | "vibration" | "lbm" | "advection_upwind" | "poisson") {
        return Err(SplitError::mode_unsupported("realtime", format!("the realtime run is for the built-in heat, wave, vibration, lbm, advection_upwind and poisson problems, not \"{kind}\"")));
    }
    // (the global component of a solve computes with every part's numbers)
    if !realtime || kind == "poisson" {
        one_float(plan, &what)?;
    }
    floats(plan, &what).map(Formats::Floats)
}

/// What `dyne partition` says when `dyne run` will not run the plan of a problem of `kind`; empty otherwise.
pub fn note(plan: &PartitionPlan, kind: &str) -> String {
    let Err(e) = problem_run(plan, kind) else { return String::new() };
    let reason = match &e.details {
        crate::error::Json::Object(o) => match o.get("reason") {
            Some(crate::error::Json::Str(s)) => s.clone(),
            _ => e.message.clone(),
        },
        _ => e.message.clone(),
    };
    format!("note: `dyne run` cannot run this plan: {reason}\n")
}
