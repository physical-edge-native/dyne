//! The traffic a run measured, in the classes a partition plan counts it in (issue #561, REQ-TRAF-1).
//!
//! A plan's `traffic` says, per network and in total, how many bytes per second go as raw sensor data, over the
//! interfaces, and to and from the global component, and what one device doing the same work alone would need.
//! [`measured_traffic`] gives the same table from what a run counted, so the two can be put side by side:
//!
//! - `interface`: the bytes the run sent over every exchange of its table, divided by the time the steps stand
//!   for (the plan's step rate).
//! - `summary`: the summaries and corrections the run counted for the parts that are not on the global
//!   component's device, in bytes (two numbers up, one number per part down, 8 bytes each).
//! - `raw_sensor`: 0. A run sends only what its exchange table lists, and a plan never cuts a raw edge.
//! - `centralized_baseline`: the plan's figure. It is the traffic of another arrangement (all raw data to the
//!   fastest device), which this run did not make; it stands in the row for the comparison.
//!
//! A network's share of an interface's bytes is the interface's networks in the plan; its share of the summary
//! bytes is its share in the plan (the same parts send the same messages over the same paths).
//!
//! Written by an AI assistant from the rule above.

use alloc::format;

use crate::error::SplitError;
use crate::exec::Measured;
use crate::matching::{ratio, Ratio};
use crate::plan::{PartitionPlan, Traffic, TrafficRow};

/// What a run counted.
#[derive(Clone, Copy, Debug)]
pub struct RunCounts<'a> {
    /// The steps the run made.
    pub steps: u64,
    /// The run's exchanges, with the plan's interface numbers.
    pub measured: &'a [Measured],
    /// Summaries sent to the global component and corrections sent back, counted per part and message
    /// (`GlobalRun::summaries`, `GlobalRun::corrections`); 0 and 0 without a global component.
    pub summaries: u64,
    pub corrections: u64,
}

/// The run's traffic in bytes per second, per network of the plan and in total. See the module's description.
///
/// Errors: `E_BAD_INPUT` for a run of no steps; `E_PLAN_INVALID` for an exchange on an interface the plan does
/// not have, or a number that leaves exact 128-bit fractions.
pub fn measured_traffic(plan: &PartitionPlan, run: &RunCounts<'_>) -> Result<Traffic, SplitError> {
    if run.steps == 0 {
        return Err(SplitError::bad_input("steps", "a run of no steps has no traffic per second"));
    }
    let wide = || SplitError::plan_invalid("REQ-TRAF-1", "traffic", "a figure leaves exact 128-bit fractions");
    let zero = |r: &TrafficRow| TrafficRow { raw_sensor: Ratio::ZERO, interface: Ratio::ZERO, summary: Ratio::ZERO, centralized_baseline: r.centralized_baseline };
    let mut out = Traffic { networks: plan.traffic.networks.iter().map(|(id, r)| (id.clone(), zero(r))).collect(), total: zero(&plan.traffic.total) };
    // steps per second, from an interface: its exchange rate times the steps between exchanges
    let mut steps_per_second: Option<Ratio> = None;
    for m in run.measured {
        let Some(i) = plan.interfaces.get(m.interface) else {
            return Err(SplitError::plan_invalid("REQ-TRAF-1", format!("interfaces[{}]", m.interface), "the run exchanged on an interface the plan does not have"));
        };
        let rate = i.rate_hz.checked_mul(ratio(i.exchange.period_steps.max(1) as u128, 1)).ok_or_else(wide)?;
        steps_per_second.get_or_insert(rate);
        let per_second = ratio(m.bytes as u128, run.steps as u128).checked_mul(rate).ok_or_else(wide)?;
        out.total.interface = out.total.interface.checked_add(per_second).ok_or_else(wide)?;
        for id in &i.networks {
            if let Some((_, row)) = out.networks.iter_mut().find(|(n, _)| n == id) {
                row.interface = row.interface.checked_add(per_second).ok_or_else(wide)?;
            }
        }
    }
    if let (Some(g), true) = (&plan.global, run.summaries + run.corrections > 0) {
        let np = plan.parts.len().max(1) as u128;
        // the parts whose messages pass a network: those not on the global component's device
        let remote = g.links.iter().filter(|l| l.len() > 1).count() as u128;
        let rate = match steps_per_second {
            Some(r) => r,
            None => match plan.interfaces.first() {
                Some(i) => i.rate_hz.checked_mul(ratio(i.exchange.period_steps.max(1) as u128, 1)).ok_or_else(wide)?,
                None => Ratio::ZERO,
            },
        };
        // per part: 2 numbers per summary, one number per part per correction
        let bytes = (run.summaries as u128 / np) * 2 * 8 + (run.corrections as u128 / np) * np * 8;
        let total = ratio(bytes * remote, run.steps as u128).checked_mul(rate).ok_or_else(wide)?;
        out.total.summary = total;
        if !plan.traffic.total.summary.is_zero() {
            for ((_, row), (_, planned)) in out.networks.iter_mut().zip(&plan.traffic.networks) {
                row.summary = total.checked_mul(planned.summary).and_then(|x| x.checked_div(plan.traffic.total.summary)).ok_or_else(wide)?;
            }
        }
    }
    Ok(out)
}
