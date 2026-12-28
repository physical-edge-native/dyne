//! The replica of the global component (issue #561, REQ-HEAL-4): a second device that gets every part's summary as
//! well and holds what the component holds, so that it can go on at once when the component's device is lost.
//!
//! Only the summaries are sent twice; the corrections come from the first device. The plan states the replica as
//! `global.replica` (its device, and the way from every part to it), and counts it: the summaries in the traffic and
//! in the networks' load, and the component's memory against what the device has left.
//!
//! Which device it is, is the caller's choice ([`crate::heal`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::error::SplitError;
use crate::matching::{ratio, Demand, Matching, Mode, Ratio, Settings, Supply};
use crate::plan::{Decision, GlobalReplica, Partitioned, PartitionPlan};

fn wrong(place: &str, reason: impl Into<String>) -> SplitError {
    SplitError::plan_invalid("REQ-HEAL-4", place, reason)
}

fn plus(x: Ratio, y: Ratio) -> Result<Ratio, SplitError> {
    x.checked_add(y).ok_or_else(|| SplitError::plan_invalid("REQ-TRAF-1", "traffic", "a figure leaves exact 128-bit fractions"))
}

/// What the parts and the global component exchange, and what the component holds.
struct Component {
    /// Per part, the bytes of its summary and of what it gets back, each time.
    each: Vec<(u64, u64)>,
    /// Exchanges per second.
    rate: Ratio,
    memory: u64,
    /// The component's own units, if the graph names them.
    units: Vec<usize>,
}

fn component(plan: &PartitionPlan, demand: &Demand, step: Ratio) -> Result<Component, SplitError> {
    let Some(g) = &plan.global else { return Err(wrong("global", "the plan has no global component")) };
    let rate = ratio(step.num(), step.den() * g.period_steps.max(1) as u128);
    let np = plan.parts.len();
    match g.kind.as_str() {
        "coarse_space" => {
            let value = g.bytes_per_part / (g.summary_per_part + g.correction_per_part).max(1);
            let memory = crate::plan::coarse_memory(np as u64, g.summary_per_part, value);
            Ok(Component { each: vec![(g.summary_per_part * value, g.correction_per_part * value); np], rate, memory, units: Vec::new() })
        }
        "global_field" => {
            let part = plan.part_of_units_partial(demand.units.len());
            let units: Vec<usize> = g.units.iter().flat_map(|&(a, b)| a as usize..=b as usize).collect();
            if units.last().is_some_and(|&u| u >= demand.units.len()) {
                return Err(wrong("global.units", "a unit outside the graph"));
            }
            let mut own = vec![false; demand.units.len()];
            units.iter().for_each(|&u| own[u] = true);
            // a unit's value once per part, with its largest size
            let mut up: Vec<BTreeMap<usize, u64>> = vec![BTreeMap::new(); np];
            let mut down = up.clone();
            for e in demand.edges.iter() {
                let (to, p) = match (own[e.src], own[e.dst]) {
                    (false, true) => (&mut up, part[e.src]),
                    (true, false) => (&mut down, part[e.dst]),
                    _ => continue,
                };
                // (a suspended unit is in no part)
                if let Some(to) = to.get_mut(p) {
                    let bytes = to.entry(e.src).or_insert(0);
                    *bytes = (*bytes).max(e.bytes);
                }
            }
            let sum = |m: &BTreeMap<usize, u64>| m.values().sum::<u64>();
            let shared = demand.shared.iter().filter(|w| w.units.iter().any(|&(a, b)| units.iter().any(|&u| (a as usize..=b as usize).contains(&u)))).map(|w| w.bytes).sum::<u64>();
            let memory = units.iter().map(|&u| demand.units[u].memory).sum::<u64>() + shared;
            Ok(Component { each: up.iter().zip(&down).map(|(a, b)| (sum(a), sum(b))).collect(), rate, memory, units })
        }
        kind => Err(wrong("global.kind", format!("a replica is made of a classical solver's component, not of `{kind}`"))),
    }
}

fn device_of(supply: &Supply, id: &str, place: &str) -> Result<usize, SplitError> {
    supply.devices.iter().position(|d| d.id == id).ok_or_else(|| SplitError::plan_invalid("REQ-MAP-1", place, format!("{id} is not a device of the map")))
}

/// What the replica on `device` adds: the ways to it, and the bytes per second of the summaries over every network
/// and in all.
struct Added {
    links: Vec<Vec<String>>,
    networks: Vec<Ratio>,
    total: Ratio,
}

/// The bytes per second between every part and device `d`, `bytes` per part each time.
fn sent_to(plan: &PartitionPlan, supply: &Supply, d: usize, rate: Ratio, bytes: impl Fn(usize) -> u64) -> Result<Added, SplitError> {
    let mut out = Added { links: Vec::new(), networks: vec![Ratio::ZERO; supply.networks.len()], total: Ratio::ZERO };
    for (k, p) in plan.parts.iter().enumerate() {
        let from = device_of(supply, &p.device, "parts[].device")?;
        if from == d {
            out.links.push(vec![p.device.clone()]);
            continue;
        }
        let Some(path) = &supply.paths[from][d] else {
            return Err(SplitError::plan_invalid("REQ-MAP-2", "global.replica", format!("no network leads from {} to {}", p.device, supply.devices[d].id)));
        };
        out.links.push(path.devices.iter().map(|&x| supply.devices[x].id.clone()).collect());
        let per_second = ratio(bytes(k) as u128 * rate.num(), rate.den());
        out.total = plus(out.total, per_second)?;
        for &n in &path.networks {
            out.networks[n] = plus(out.networks[n], per_second)?;
        }
    }
    Ok(out)
}

/// The replica's ways and traffic, with every rule about its device checked. `load(n)`: what network `n` carries in
/// bits per second without it.
fn added(plan: &PartitionPlan, demand: &Demand, supply: &Supply, matching: &Matching, settings: &Settings, device: &str, load: &dyn Fn(usize) -> Ratio) -> Result<Added, SplitError> {
    let c = component(plan, demand, matching.step_rate_hz)?;
    let g = plan.global.as_ref().expect("checked by component");
    let d = device_of(supply, device, "global.replica.device")?;
    let dev = &supply.devices[d];
    if device == g.device {
        return Err(wrong("global.replica.device", format!("{device} has the global component itself")));
    }
    if !dev.alive {
        return Err(SplitError::plan_invalid("REQ-MAP-8", "global.replica.device", format!("{device} is not alive")));
    }
    for &u in &c.units {
        let unit = &demand.units[u];
        if unit.pin.as_ref().is_some_and(|p| p != device) || unit.sensor.as_ref().is_some_and(|s| !dev.sensors.contains(s) || (unit.zone.is_some() && unit.zone != dev.zone)) {
            return Err(wrong("global.replica.device", format!("the global unit {u} cannot be on {device}: it is tied to another device or to a sensor")));
        }
    }
    let limit = (dev.memory_bytes as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128) as u64;
    // (a device without a part can hold saved states)
    let saves = plan.checkpoint.iter().flat_map(|c| &c.held).find(|h| h.0 == device).map_or(0, |h| h.1);
    let held = plan.parts.iter().find(|p| p.device == device).map_or(saves, |p| p.memory_bytes);
    let needed = held.saturating_add(c.memory);
    if needed > limit {
        return Err(SplitError::infeasible_memory(needed, limit));
    }
    let out = sent_to(plan, supply, d, c.rate, |k| c.each[k].0)?;
    if settings.mode != Mode::Realtime {
        return Ok(out);
    }
    // realtime mode: the replica computes in time as the component's own device must ...
    let compute: u128 = c.units.iter().map(|&u| demand.units[u].compute as u128).sum();
    let seconds = ratio(compute, dev.flops.max(1) as u128);
    let rates = |units: &mut dyn Iterator<Item = usize>| -> Result<Ratio, SplitError> {
        units.map(|u| &demand.units[u]).try_fold(Ratio::ZERO, |x, u| plus(x, u.rate_hz.checked_mul(Ratio::from_int(u.compute)).unwrap_or(Ratio::ZERO)))
    };
    let (in_time, deadline) = match settings.deadline_s {
        Some(deadline) => (seconds <= deadline, deadline),
        None if c.units.is_empty() => (true, Ratio::ZERO),
        None => {
            let here = plan.parts.iter().filter(|p| p.device == device).flat_map(|p| p.units.iter().flat_map(|&(a, b)| a as usize..=b as usize));
            let all = plus(rates(&mut c.units.iter().copied())?, rates(&mut here.into_iter())?)?;
            let fastest = c.units.iter().map(|&u| demand.units[u].rate_hz).max().unwrap_or(Ratio::ONE);
            (all <= Ratio::from_int(dev.flops), ratio(fastest.den(), fastest.num().max(1)))
        }
    };
    if !in_time {
        return Err(SplitError::infeasible_compute(device, seconds.text(), deadline.text()));
    }
    // ... and no network carries more than it can (REQ-MAP-7): on a wireless one everything counts, on a wired one
    // what two devices exchange
    let bits = |bytes: u64| ratio(bytes as u128 * 8 * c.rate.num(), c.rate.den());
    for (n, net) in supply.networks.iter().enumerate().filter(|(n, _)| !out.networks[*n].is_zero()) {
        let mut most = Ratio::ZERO;
        if net.wireless {
            most = plus(load(n), ratio(out.networks[n].num() * 8, out.networks[n].den()))?;
        } else {
            for (k, p) in plan.parts.iter().enumerate() {
                let from = device_of(supply, &p.device, "parts[].device")?;
                if from == d || !supply.paths[from][d].as_ref().is_some_and(|x| x.networks.contains(&n)) {
                    continue;
                }
                let mut between = bits(c.each[k].0);
                for i in matching.interfaces.iter().filter(|i| i.networks.contains(&n)) {
                    if [(i.a, i.b), (i.b, i.a)].iter().any(|&(x, y)| x == k && plan.parts[y].device == device) {
                        between = plus(between, i.bytes_per_second.checked_mul(Ratio::from_int(8)).unwrap_or(Ratio::ZERO))?;
                    }
                }
                if p.device == g.device {
                    // the replica's own part, if any, exchanges with the component on the other device
                    for (j, _) in plan.parts.iter().enumerate().filter(|(_, x)| x.device == device) {
                        between = plus(between, bits(c.each[j].0 + c.each[j].1))?;
                    }
                }
                most = most.max(between);
            }
        }
        if most > Ratio::from_int(net.capacity_bps) {
            let needed = most.num().div_ceil(most.den()).min(u64::MAX as u128) as u64;
            let mut e = SplitError::infeasible_bandwidth(0, net.id.clone(), needed, net.capacity_bps);
            // no interface of two parts: the summaries sent a second time
            e.message = format!("with a replica of the global component on device {device} network {} carries {needed} bit/s and offers {}", net.id, net.capacity_bps);
            if let crate::error::Json::Object(details) = &mut e.details {
                details.remove("interface");
                details.insert("replica_device".to_string(), crate::error::Json::Str(device.to_string()));
            }
            return Err(e);
        }
    }
    Ok(out)
}

/// Puts a replica of the global component on `device` into a finished split: `global.replica` with the ways to it,
/// the second summaries in the traffic and the networks' load, a decision that says so, and the replica's device in
/// the parts' descriptions.
///
/// Errors: `E_INFEASIBLE_MEMORY` when the component does not fit there next to the part the device has; in realtime
/// mode `E_INFEASIBLE_COMPUTE` and `E_INFEASIBLE_BANDWIDTH` by the rules for the component itself; `E_PLAN_INVALID`
/// for a plan without a global component of a classical solver or with a replica already, and for a device that has
/// the component itself, is not alive, cannot be reached from every part or may not hold the component's units. The
/// split is unchanged after an error.
pub fn add_global_replica(part: &mut Partitioned, device: &str, settings: &Settings) -> Result<(), SplitError> {
    if part.plan.global.as_ref().is_some_and(|g| g.replica.is_some()) {
        return Err(wrong("global.replica", "the plan has a replica already"));
    }
    let load = |n: usize| Ratio::from_int(part.plan.networks[n].load_bps);
    let more = added(&part.plan, &part.demand, &part.supply, &part.matching, settings, device, &load)?;
    let plan = &mut part.plan;
    let mut traffic = plan.traffic.clone();
    traffic.total.summary = plus(traffic.total.summary, more.total)?;
    for ((_, row), x) in traffic.networks.iter_mut().zip(&more.networks) {
        row.summary = plus(row.summary, *x)?;
    }
    plan.traffic = traffic;
    for (net, x) in plan.networks.iter_mut().zip(&more.networks) {
        net.load_bps = net.load_bps.saturating_add((x.num() * 8).div_ceil(x.den()).min(u64::MAX as u128) as u64);
    }
    // the parts' descriptions end with the global component (`,"global":{...}}`)
    for (path, text) in part.artifacts.iter_mut() {
        let Some(p) = plan.parts.iter_mut().find(|p| p.artifact.as_ref() == Some(path)) else { continue };
        if let Some(head) = text.strip_suffix("}}\n").filter(|t| t.contains("\"global\":{")) {
            *text = format!("{head},\"replica\":{}}}}}\n", crate::error::Json::Str(device.to_string()).to_json());
            p.artifact_sha256 = Some(crate::sha256::sha256_hex(text.as_bytes()));
        }
    }
    let g = plan.global.as_mut().expect("checked by added");
    plan.decisions.push(Decision {
        interface: None,
        rule: "REQ-HEAL-4".to_string(),
        source: vec!["device".to_string()],
        evidence: vec![("device".to_string(), g.device.clone()), ("replica_device".to_string(), device.to_string()), ("summary_bytes_per_second".to_string(), more.total.text())],
        alternatives: Vec::new(),
        text: format!("The parts send their summaries to device {device} as well: it goes on with the global component when device {} is lost.", g.device),
    });
    g.replica = Some(GlobalReplica { device: device.to_string(), links: more.links });
    crate::plan::state_iteration_basis(plan);
    Ok(())
}

/// Checks a plan's global component against its inputs: its memory next to the part its device has, the summaries and
/// corrections its traffic counts, and its replica's device, ways and room. `E_PLAN_INVALID` otherwise, or the replica's own error
/// ([`add_global_replica`]). A plan without a component, or with one that is a model of its own, is left alone.
#[cfg(feature = "std")]
pub(crate) fn check(plan: &PartitionPlan, demand: &Demand, supply: &Supply, matching: &Matching, settings: &Settings) -> Result<(), SplitError> {
    let Some(g) = plan.global.as_ref().filter(|g| g.kind == "coarse_space" || g.kind == "global_field") else { return Ok(()) };
    let c = component(plan, demand, matching.step_rate_hz)?;
    // (a component that the graph names is placed with its units' memory; both are counted alike here)
    let has = supply.devices.iter().find(|d| d.id == g.device).map_or(0, |d| d.memory_bytes);
    let limit = (has as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128) as u64;
    let needed = plan.parts.iter().filter(|p| p.device == g.device).fold(c.memory, |x, p| x.saturating_add(p.memory_bytes));
    if needed > limit {
        return Err(SplitError::plan_invalid("REQ-SP-5", "global.device", format!("the global component and the part on {} need {needed} bytes, and it may use {limit}", g.device)));
    }
    let mut want = sent_to(plan, supply, device_of(supply, &g.device, "global.device")?, c.rate, |k| c.each[k].0 + c.each[k].1)?;
    if let Some(r) = &g.replica {
        // the load without the replica: the parts' exchanges and the component's
        let before = want.networks.clone();
        let load = |n: usize| ratio(before[n].num() * 8, before[n].den()).checked_add(matching.networks[n].load_bps).unwrap_or(Ratio::ZERO);
        let more = added(plan, demand, supply, matching, settings, &r.device, &load)?;
        if r.links != more.links {
            return Err(SplitError::plan_invalid("REQ-MAP-2", "global.replica.links", format!("the plan says {:?}, its inputs give {:?}", r.links, more.links)));
        }
        want.total = plus(want.total, more.total)?;
        for (x, y) in want.networks.iter_mut().zip(&more.networks) {
            *x = plus(*x, *y)?;
        }
    }
    let differs = |place: String, said: Ratio, is: Ratio| {
        if said == is { Ok(()) } else { Err(SplitError::plan_invalid("REQ-TRAF-1", place, format!("the plan says {}, its inputs give {}", said.text(), is.text()))) }
    };
    differs("traffic.total.summary".to_string(), plan.traffic.total.summary, want.total)?;
    for (net, x) in supply.networks.iter().zip(&want.networks) {
        let said = plan.traffic.networks.iter().find(|(id, _)| *id == net.id).map_or(Ratio::ZERO, |(_, row)| row.summary);
        differs(format!("traffic.networks[{}].summary", net.id), said, *x)?;
    }
    Ok(())
}
