//! The traffic a run measured, in the figures a partition plan counts it in (issue #561, REQ-TRAF-1).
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
//! - `sensor_input` (only when the plan has it): the plan's figure, not a measured one. A run on a computer reads the
//!   model's inputs from files or makes them; it does not send what a board's sensor would say to another board.
//! - `centralized_baseline`: the plan's figure. It is the traffic of another arrangement (all raw data to the
//!   fastest device, and what the others work out from their sensors where no raw data is declared for them), which this
//!   run did not make; it stands in the row for the comparison.
//!
//! Two amounts are there to compare: the traffic when divided, which is the sum of the first four
//! ([`TrafficRow::divided`]), and the traffic when collected on one device, `centralized_baseline`.
//!
//! A network's share of an interface's bytes is the interface's networks in the plan; its share of the summary
//! bytes is its share in the plan (the same parts send the same messages over the same paths).
//!
//! Written by an AI assistant from the rule above.

use alloc::format;
use alloc::string::{String, ToString};

use alloc::vec::Vec;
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

/// The steps per second of a plan's run: the rate of the fastest unit.
pub fn step_rate(demand: &crate::matching::Demand) -> Ratio {
    demand.units.iter().map(|u| u.rate_hz).fold(Ratio::ZERO, |m, r| if r > m { r } else { m })
}

/// [`measured_traffic_at`] with the step rate read from the plan. A plan does not state it, but an interface that
/// exchanges at every step joins units that are both updated at every step, so its `rate_hz` is the step rate. A
/// plan without such an interface (every interface has a slower side) is `E_BAD_INPUT` here: give the rate.
pub fn measured_traffic(plan: &PartitionPlan, run: &RunCounts<'_>) -> Result<Traffic, SplitError> {
    let every_step = plan.interfaces.iter().find(|i| i.exchange.period_steps == 1).map(|i| i.rate_hz);
    let rate = match every_step {
        Some(r) => r,
        // nothing is exchanged: no rate is needed
        None if plan.interfaces.is_empty() && run.measured.is_empty() => Ratio::ZERO,
        None => return Err(SplitError::bad_input("steps", "no interface of the plan exchanges at every step, so the plan does not show the steps per second: measured_traffic_at takes them")),
    };
    measured_traffic_at(plan, run, rate)
}

/// The run's traffic in bytes per second, per network of the plan and in total, for a run of `steps_per_second`
/// ([`step_rate`]). See the module's description.
///
/// Errors: `E_BAD_INPUT` for a run of no steps; `E_PLAN_INVALID` for an exchange on an interface the plan does
/// not have, or a number that leaves exact 128-bit fractions.
pub fn measured_traffic_at(plan: &PartitionPlan, run: &RunCounts<'_>, steps_per_second: Ratio) -> Result<Traffic, SplitError> {
    if run.steps == 0 {
        return Err(SplitError::bad_input("steps", "a run of no steps has no traffic per second"));
    }
    let wide = || SplitError::plan_invalid("REQ-TRAF-1", "traffic", "a figure leaves exact 128-bit fractions");
    let zero = |r: &TrafficRow| TrafficRow { raw_sensor: Ratio::ZERO, interface: Ratio::ZERO, summary: Ratio::ZERO, sensor_input: r.sensor_input, centralized_baseline: r.centralized_baseline };
    let mut out = Traffic { networks: plan.traffic.networks.iter().map(|(id, r)| (id.clone(), zero(r))).collect(), total: zero(&plan.traffic.total), per_inference: None };
    for m in run.measured {
        let Some(i) = plan.interfaces.get(m.interface) else {
            return Err(SplitError::plan_invalid("REQ-TRAF-1", format!("interfaces[{}]", m.interface), "the run exchanged on an interface the plan does not have"));
        };
        let per_second = ratio(m.bytes as u128, run.steps as u128).checked_mul(steps_per_second).ok_or_else(wide)?;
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
        // per part: 2 numbers per summary, one number per part per correction
        let number = g.bytes_per_number() as u128;
        let bytes = (run.summaries as u128 / np) * 2 * number + (run.corrections as u128 / np) * np * number;
        // the replica gets every summary as well, and sends nothing
        let copies = g.replica.iter().flat_map(|r| &r.links).filter(|l| l.len() > 1).count() as u128;
        let bytes = bytes * remote + (run.summaries as u128 / np) * 2 * number * copies;
        let total = ratio(bytes, run.steps as u128).checked_mul(steps_per_second).ok_or_else(wide)?;
        out.total.summary = total;
        if !plan.traffic.total.summary.is_zero() {
            for ((_, row), (_, planned)) in out.networks.iter_mut().zip(&plan.traffic.networks) {
                row.summary = total.checked_mul(planned.summary).and_then(|x| x.checked_div(plan.traffic.total.summary)).ok_or_else(wide)?;
            }
        }
    }
    Ok(out)
}

/// The traffic of training in bytes per second, from what a step sent: the values, updated parameters and gradient
/// terms the plan's interfaces carry after a run ([`PartitionPlan::set_training`]). All of it is `interface`; every
/// step sends the same.
///
/// It is the traffic the plan states after the run. The plan made before the run states the same where it can count
/// exactly: a step sends less than that for an operator that passes its gradient to one of several values (a maximum:
/// counted for all of them), and more or less for a look-up by indices that are known only when the model runs
/// ([`crate::train_traffic`]).
pub fn training_traffic(plan: &PartitionPlan, steps_per_second: Ratio) -> Result<Traffic, SplitError> {
    let mut measured = alloc::vec::Vec::new();
    for i in &plan.interfaces {
        let (forward, backward) = i.training.unwrap_or((0, 0));
        let sent = forward + backward;
        measured.push(Measured { interface: i.id, from: i.a, to: i.b, bytes_per_exchange: sent, values_per_exchange: 0, exchanges: 1, period_steps: 1, bytes: sent });
    }
    measured_traffic_at(plan, &RunCounts { steps: 1, measured: &measured, summaries: 0, corrections: 0 }, steps_per_second)
}

/// What of a demand leaves devices' sensors: all that the figures `raw_sensor`, `sensor_input` and `centralized_baseline`
/// are counted from. Small beside the demand, so it can be kept when that is given back.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Sensors {
    /// The raw couplings: the sending unit, the receiving one, and bytes per second.
    raw: Vec<(usize, usize, Ratio)>,
    deliveries: Vec<crate::matching::DemandDelivery>,
}

impl Sensors {
    pub(crate) fn of(demand: &crate::matching::Demand) -> Sensors {
        let per_second = |e: &crate::matching::DemandEdge| {
            let rate = demand.units[e.src].rate_hz;
            Ratio::new(e.bytes as u128 * rate.num(), rate.den())
        };
        Sensors { raw: demand.edges.iter().filter(|e| e.raw).filter_map(|e| Some((e.src, e.dst, per_second(&e)?))).collect(), deliveries: demand.deliveries.clone() }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.raw.is_empty() && self.deliveries.is_empty()
    }

    /// Whether the device `id` says something about a unit's place.
    pub(crate) fn delivers(&self, id: &str) -> bool {
        self.deliveries.iter().any(|d| d.device == id)
    }

    /// Without what belongs to units that are left out: `part` says of a unit whether a part has it, `global` whether the
    /// global component has it. (A raw coupling counts between units of parts only.)
    pub(crate) fn of_units(&self, part: &dyn Fn(usize) -> bool, global: &dyn Fn(usize) -> bool) -> Sensors {
        Sensors {
            raw: self.raw.iter().filter(|(a, b, _)| part(*a) && part(*b)).copied().collect(),
            deliveries: self.deliveries.iter().filter(|d| part(d.unit) || global(d.unit)).cloned().collect(),
        }
    }
}

impl Traffic {
    /// Adds what leaves the devices' sensors: every raw coupling's data, from the device of its sensor to the fastest
    /// device, as `centralized_baseline` (and as `raw_sensor` if it were between devices in this plan), and what
    /// [`Traffic::deliver`] says. The one place where a plan's collected amount is counted.
    pub(crate) fn sensors(&mut self, sensors: &Sensors, device_of: &dyn Fn(usize) -> Option<usize>, supply: &crate::matching::Supply) -> Result<(), SplitError> {
        let plus = |x: &mut Ratio, y: Ratio| *x = x.checked_add(y).unwrap_or(*x);
        let fastest = supply.fastest();
        for &(src, dst, per_second) in &sensors.raw {
            let (Some(to), Some(from)) = (fastest, device_of(src)) else { continue };
            // raw couplings are never cut: nothing of them is between devices in a plan
            if device_of(dst) != Some(from) {
                plus(&mut self.total.raw_sensor, per_second);
            }
            if from != to {
                if let Some(path) = &supply.paths[from][to] {
                    plus(&mut self.total.centralized_baseline, per_second);
                    for &n in &path.networks {
                        plus(&mut self.networks[n].1.centralized_baseline, per_second);
                    }
                }
            }
        }
        let raw: alloc::collections::BTreeSet<usize> = sensors.raw.iter().filter_map(|r| device_of(r.0)).collect();
        self.deliver(&sensors.deliveries, device_of, &|d| raw.contains(&d), supply)
    }

    /// Adds what devices' sensors say about the units' places ([`crate::coupling::Delivery`]): from the device of the
    /// sensor to the one that computes the unit (`device_of`; `None`: nothing computes it now), on every network of the
    /// path and once in the total, as `sensor_input`; and from the device of the sensor to the fastest device as
    /// `centralized_baseline`, by the same rule: one device that does all the work owns every place. **Not** for a device
    /// whose raw readings the input declares (`has_raw`): these are collected already, and one device that has them can work
    /// out the rest itself. Counting both would make the collected amount too large, in favour of dividing. A device that is
    /// not there delivers nothing. Without deliveries nothing changes.
    ///
    /// Errors: `E_BAD_INPUT` for a device that the device map does not have, or that has no way to the unit's device.
    pub(crate) fn deliver(&mut self, deliveries: &[crate::matching::DemandDelivery], device_of: &dyn Fn(usize) -> Option<usize>, has_raw: &dyn Fn(usize) -> bool, supply: &crate::matching::Supply) -> Result<(), SplitError> {
        if deliveries.is_empty() {
            return Ok(());
        }
        let wide = || SplitError::plan_invalid("REQ-TRAF-1", "traffic", "a figure leaves exact 128-bit fractions");
        for row in self.networks.iter_mut().map(|(_, r)| r).chain([&mut self.total]) {
            row.sensor_input.get_or_insert(Ratio::ZERO);
        }
        let fastest = supply.fastest();
        for d in deliveries {
            let place = || format!("deliveries of unit {}", d.unit);
            let Some(from) = supply.devices.iter().position(|x| x.id == d.device) else {
                return Err(SplitError::bad_input(place(), format!("`{}` is not a device of the device map", d.device)));
            };
            if !supply.devices[from].alive {
                continue;
            }
            let per_second = d.rate_hz.checked_mul(Ratio::from_int(d.bytes)).ok_or_else(wide)?;
            let to_unit = device_of(d.unit);
            if let Some(to) = to_unit.filter(|&to| to != from) {
                let Some(path) = &supply.paths[from][to] else {
                    return Err(SplitError::bad_input(place(), format!("`{}` has no way to `{}`, which computes the unit", d.device, supply.devices[to].id)));
                };
                for row in path.networks.iter().map(|&n| Some(n)).chain([None]) {
                    let row = match row { Some(n) => &mut self.networks[n].1, None => &mut self.total };
                    row.sensor_input = Some(row.sensor_input.unwrap_or(Ratio::ZERO).checked_add(per_second).ok_or_else(wide)?);
                }
            }
            if let Some(path) = fastest.filter(|&to| to != from && !has_raw(from)).and_then(|to| supply.paths[from][to].as_ref()) {
                for row in path.networks.iter().map(|&n| Some(n)).chain([None]) {
                    let row = match row { Some(n) => &mut self.networks[n].1, None => &mut self.total };
                    row.centralized_baseline = row.centralized_baseline.checked_add(per_second).ok_or_else(wide)?;
                }
            }
        }
        Ok(())
    }

    /// The two amounts there are to compare, in lines for a person: the traffic when divided, with what it is made of, and
    /// when collected on one device. Empty if the plan knows of no sensor: the second amount would be nothing.
    pub(crate) fn two_amounts(&self) -> String {
        let t = &self.total;
        let Some(divided) = t.divided().filter(|_| t.sensor_input.is_some() || !t.centralized_baseline.is_zero()) else { return String::new() };
        let n = crate::device_map::decimal;
        let said = t.sensor_input.map_or(String::new(), |x| format!("; {} that devices work out from their sensors and send to the device that owns the place", n(x)));
        format!(
            "traffic when divided: {} bytes per second ({} of raw sensor data, which is never sent to another device; {} between parts; {} to and from the global model{said})\n\
             traffic when collected on one device (calculated): {} bytes per second\n",
            n(divided), n(t.raw_sensor), n(t.interface), n(t.summary), n(t.centralized_baseline)
        )
    }

    /// The sum with another run's traffic, network by network; `None` if a figure leaves exact 128-bit fractions.
    pub fn plus(mut self, other: &Traffic) -> Option<Traffic> {
        let add = |a: &mut TrafficRow, b: &TrafficRow| -> Option<()> {
            a.raw_sensor = a.raw_sensor.checked_add(b.raw_sensor)?;
            a.interface = a.interface.checked_add(b.interface)?;
            a.summary = a.summary.checked_add(b.summary)?;
            Some(())
        };
        add(&mut self.total, &other.total)?;
        for (id, row) in &other.networks {
            match self.networks.iter_mut().find(|x| &x.0 == id) {
                Some((_, r)) => add(r, row)?,
                None => self.networks.push((id.clone(), row.clone())),
            }
        }
        Some(self)
    }

    /// The mean over `steps` steps of a sum over them (the baseline and the sensors' input are no sums and stay).
    pub fn per(&self, steps: u64) -> Option<Traffic> {
        let share = Ratio::new(1, steps as u128)?;
        let row = |r: &TrafficRow| -> Option<TrafficRow> {
            Some(TrafficRow { raw_sensor: r.raw_sensor.checked_mul(share)?, interface: r.interface.checked_mul(share)?, summary: r.summary.checked_mul(share)?, sensor_input: r.sensor_input, centralized_baseline: r.centralized_baseline })
        };
        Some(Traffic { per_inference: self.per_inference, networks: self.networks.iter().map(|(id, r)| Some((id.clone(), row(r)?))).collect::<Option<_>>()?, total: row(&self.total)? })
    }
}

/// [`measured_traffic_at`] for the run of a graph given directly ([`crate::realtime_run::GraphRun`]), with what the
/// parts exchanged with the plan's global component as `summary`: every message's bytes, on every network of the
/// path between the part's device and the component's (`supply`: the devices and paths the plan was made for). A part
/// on the component's own device sends nothing over a network.
pub fn graph_traffic(plan: &PartitionPlan, run: &crate::realtime_run::GraphRun, supply: &crate::matching::Supply, steps_per_second: Ratio) -> Result<Traffic, SplitError> {
    let out = measured_traffic_at(plan, &RunCounts { steps: run.steps, measured: &run.measured, summaries: 0, corrections: 0 }, steps_per_second)?;
    let sent: alloc::vec::Vec<(usize, u128)> =
        run.summaries.iter().map(|s| (s.part, s.summary_bytes as u128 * s.summaries as u128 + s.correction_bytes as u128 * s.corrections as u128)).collect();
    let out = with_summaries(out, plan, &sent, run.steps, supply, steps_per_second)?;
    // the replica gets every summary once more, and sends no correction
    let Some(replica) = plan.global.as_ref().and_then(|g| g.replica.as_ref()) else { return Ok(out) };
    let copies: alloc::vec::Vec<(usize, u128)> = run.summaries.iter().map(|s| (s.part, s.summary_bytes as u128 * s.summaries as u128)).collect();
    with_device(out, plan, (&replica.device, "global.replica.device"), &copies, run.steps, supply, steps_per_second)
}

/// `traffic` with the bytes every part exchanged with the global component in `steps` steps (`sent`: part, bytes both
/// ways) as `summary`: on every network of the path between the part's device and the component's, and once in the
/// total. A part on the component's own device sends nothing over a network and counts nowhere. (What a replica gets
/// is not in it: [`graph_traffic`] and [`measured_traffic_at`] add that.)
pub fn with_summaries(out: Traffic, plan: &PartitionPlan, sent: &[(usize, u128)], steps: u64, supply: &crate::matching::Supply, steps_per_second: Ratio) -> Result<Traffic, SplitError> {
    let Some(g) = &plan.global else { return Ok(out) };
    with_device(out, plan, (&g.device, "global.device"), sent, steps, supply, steps_per_second)
}

/// [`with_summaries`] for the exchange with one device, given with its place in the plan.
fn with_device(mut out: Traffic, plan: &PartitionPlan, (to, at): (&str, &str), sent: &[(usize, u128)], steps: u64, supply: &crate::matching::Supply, steps_per_second: Ratio) -> Result<Traffic, SplitError> {
    let wide = || SplitError::plan_invalid("REQ-TRAF-1", "traffic", "a figure leaves exact 128-bit fractions");
    let device = |id: &str, place: String| {
        supply.devices.iter().position(|d| d.id == id).ok_or_else(|| SplitError::plan_invalid("REQ-PLAN-1", place, format!("`{id}` is not a device of the supply")))
    };
    let there = device(to, at.to_string())?;
    for &(part, bytes) in sent {
        let place = format!("parts[{part}].device");
        let from = device(&plan.parts[part].device, place.clone())?;
        if from == there {
            continue;
        }
        let path = supply.paths[from][there].as_ref().ok_or_else(|| SplitError::plan_invalid("REQ-MAP-2", place, format!("there is no path to {to}")))?;
        let per_second = ratio(bytes, steps as u128).checked_mul(steps_per_second).ok_or_else(wide)?;
        out.total.summary = out.total.summary.checked_add(per_second).ok_or_else(wide)?;
        for &n in &path.networks {
            let id = &supply.networks[n].id;
            if let Some((_, row)) = out.networks.iter_mut().find(|(x, _)| x == id) {
                row.summary = row.summary.checked_add(per_second).ok_or_else(wide)?;
            }
        }
    }
    Ok(out)
}
