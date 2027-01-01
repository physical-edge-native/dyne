//! Suspended units: units no alive, reachable device can take (issue #561).
//!
//! Some units can only be computed on particular devices: a unit pinned to a device, a unit that uses a kind
//! of sensor directly (and, if it names a zone, a sensor of that zone), and, in the realtime mode, a unit whose
//! work only a fast device finishes within the deadline (`deadline`), or only a cloud device to which the way is too
//! slow for the unit's couplings (`cloud`; [`crate::matching::units_out_of_time`]). When no alive device of the group of
//! devices that goes on can take such a unit, the unit is not moved elsewhere: it is **suspended**. So is every
//! unit joined to a suspended one by something that must not be cut (the same constraint group, or a coupling
//! that carries raw sensor data). The other units are split as usual, the plan lists the suspended ones with the
//! reason (`suspended`), their neighbours go on with the last values they received from them, and the run
//! reports `W_DEGRADED` until a device that can take them is there again.
//!
//! [`suspended_units`] finds them; [`without`] gives the graph of the other units, renumbered without gaps, for
//! the ordinary split; [`lift_plan`] writes that split's plan in the numbers of the whole graph;
//! [`exchange_table`] gives the table a runtime follows, in which the suspended units sit on an extra, last part
//! that exchanges nothing.
//!
//! The units of a field with the role global belong together. If one of them has no device in time, all of them
//! wait with the reason `global`, and the plan is that of a lost global component
//! ([`crate::plan::PartitionPlan::global_lost`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::BTreeMap;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::coupling::CouplingGraph;
use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::heal::Suspended;
use crate::matching::Demand;
use crate::plan::PartitionPlan;
use crate::resource::Resource;

/// The units of `graph` that no device of `resource` can take, in the order of their ids. A device counts if it
/// is alive (a caller that leaves devices out, because they cannot reach the others, marks them as not alive
/// first). `matcher`: the split's settings, for the units that no device finishes in time (`None`: not asked).
pub fn suspended_units(graph: &CouplingGraph, resource: &Resource, matcher: Option<&crate::matching::Settings>) -> Vec<Suspended> {
    let alive: Vec<&crate::resource::ResourceDevice> = resource.devices.iter().filter(|d| d.observed.alive).collect();
    let n = graph.len();
    let mut why: Vec<Option<(String, String)>> = vec![None; n];
    for u in graph.units() {
        let i = u.id as usize;
        if let Some(pin) = &u.pin {
            if !alive.iter().any(|d| &d.id == pin) {
                why[i] = Some(("pinned".to_string(), std::format!("unit {} is pinned to device {pin}, which is not alive or cannot be reached", u.id)));
                continue;
            }
        }
        if let Some(kind) = &u.sensor {
            let fits = |d: &&crate::resource::ResourceDevice| {
                let zone = d.observed.zone.as_ref().or(d.zone.as_ref());
                d.sensors.contains(kind) && (u.zone.is_none() || zone == u.zone.as_ref())
            };
            if !alive.iter().any(|d| fits(d)) {
                let place = u.zone.as_ref().map(|z| std::format!(" in zone {z}")).unwrap_or_default();
                why[i] = Some(("sensor".to_string(), std::format!("unit {} uses a {kind} sensor{place}, and no alive device that can be reached has one", u.id)));
            }
        }
    }
    if let Some(m) = matcher {
        let supply = crate::matching::Supply::from_device_graph(&resource.graph_with(&m.sharing));
        for (u, reason, text) in crate::matching::units_out_of_time(graph, &supply, m) {
            why[u as usize].get_or_insert((reason.to_string(), text));
        }
        let global = global_units(graph);
        if global.iter().any(|&u| why[u as usize].is_some()) {
            for &u in &global {
                let because = why[u as usize].take().map(|w| w.1).unwrap_or_else(|| "it goes with the other units of the component".to_string());
                why[u as usize] = Some(("global".to_string(), std::format!("unit {u} belongs to the global component, which no alive device that can be reached can hold: {because}")));
            }
        }
    }
    let out = why.into_iter().enumerate().filter_map(|(u, w)| w.map(|(reason, text)| Suspended { unit: u as u64, reason, text })).collect();
    with_tied(graph, out)
}

/// `suspended` with every unit joined to one of them by something that must not be cut: the same constraint group,
/// or a coupling that carries raw sensor data.
pub fn with_tied(graph: &CouplingGraph, suspended: Vec<Suspended>) -> Vec<Suspended> {
    let mut why: Vec<Option<(String, String)>> = vec![None; graph.len()];
    for s in suspended {
        why[s.unit as usize] = Some((s.reason, s.text));
    }
    // what must not be cut ties units together: constraint groups and raw data
    let mut ties: Vec<(usize, usize)> = Vec::new();
    for members in graph.groups().values() {
        for w in members.windows(2) {
            ties.push((w[0] as usize, w[1] as usize));
        }
    }
    for c in graph.couplings().iter().filter(|c| c.raw) {
        ties.push((c.src as usize, c.dst as usize));
    }
    loop {
        let mut grew = false;
        for &(a, b) in &ties {
            for (x, y) in [(a, b), (b, a)] {
                if why[x].is_some() && why[y].is_none() {
                    why[y] = Some(("tied".to_string(), std::format!("unit {y} cannot be separated from the suspended unit {x}")));
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    why.into_iter().enumerate().filter_map(|(u, w)| w.map(|(reason, text)| Suspended { unit: u as u64, reason, text })).collect()
}

/// The units of the fields with the role global, in the order of their ids.
pub fn global_units(graph: &CouplingGraph) -> Vec<u64> {
    let fields = graph.global_fields();
    graph.units().iter().filter(|u| fields.contains(&u.field)).map(|u| u.id).collect()
}

/// The graph of the units that are not suspended, renumbered without gaps in the same order, with the old number
/// of every new unit. Couplings to or from a suspended unit are left out. `E_MODE_UNSUPPORTED` for a graph whose
/// couplings are held as blocks.
pub fn without(graph: &CouplingGraph, suspended: &[Suspended]) -> Result<(CouplingGraph, Vec<u64>), SplitError> {
    if !graph.blocks().is_empty() {
        return Err(SplitError::mode_unsupported("suspended units", "a graph whose couplings are held as blocks cannot leave units out yet"));
    }
    let out: Vec<u64> = suspended.iter().map(|s| s.unit).collect();
    let old: Vec<u64> = (0..graph.len() as u64).filter(|u| !out.contains(u)).collect();
    let new: BTreeMap<u64, u64> = old.iter().enumerate().map(|(i, &u)| (u, i as u64)).collect();
    let units = old.iter().map(|&u| crate::coupling::Unit { id: new[&u], ..graph.unit(u).clone() }).collect::<Vec<_>>();
    let couplings = graph
        .couplings()
        .iter()
        .filter_map(|c| Some(crate::coupling::Coupling { src: *new.get(&c.src)?, dst: *new.get(&c.dst)?, ..c.clone() }))
        .collect();
    let used: Vec<u32> = units.iter().map(|u| u.field).collect();
    let fields = graph.fields().iter().filter(|f| used.contains(&f.id)).cloned().collect();
    let reduced = CouplingGraph::new(fields, units, couplings).map_err(|e| SplitError::bad_input(e.place.clone(), e.reason.clone()))?;
    // shared weights stay with the units that use them; those only suspended units use go with them
    let shared: Vec<crate::coupling::SharedWeights> = graph
        .shared()
        .iter()
        .map(|w| crate::coupling::SharedWeights::of_units(w.bytes, w.units.iter().flat_map(|&(a, b)| a..=b).filter_map(|u| new.get(&u).copied())))
        .filter(|w| !w.units.is_empty())
        .collect();
    // what the remaining units send to the remaining readers; values that no reader is left to tell apart are one
    let mut sends: BTreeMap<(u64, Vec<u64>), (u64, u64, u64)> = BTreeMap::new();
    for x in graph.sends() {
        if let Some(&src) = new.get(&x.src) {
            let readers: Vec<u64> = x.readers.iter().flat_map(|&(a, b)| a..=b).filter_map(|u| new.get(&u).copied()).collect();
            if !readers.is_empty() {
                let e = sends.entry((src, readers)).or_insert((0, 0, 0));
                *e = (e.0 + x.bytes, e.1 + x.passing, e.2 + x.returned);
            }
        }
    }
    let sends: Vec<crate::coupling::Sends> = sends.into_iter().map(|((src, readers), (bytes, passing, returned))| crate::coupling::Sends::of_units(src, bytes, readers).with_passing(passing).with_returned(returned)).collect();
    let bad = |e: crate::coupling::GraphError| SplitError::bad_input(e.place.clone(), e.reason.clone());
    let reduced = if sends.is_empty() { reduced } else { reduced.with_sends(sends).map_err(bad)? };
    let reduced = if shared.is_empty() { reduced } else { reduced.with_shared(shared).map_err(|e| SplitError::bad_input(e.place.clone(), e.reason.clone()))? };
    let held: Vec<crate::coupling::Held> = graph.held().iter().filter_map(|h| Some(crate::coupling::Held { unit: *new.get(&h.unit)?, ..*h })).collect();
    let reduced = if held.is_empty() { reduced } else { reduced.with_held(held).map_err(bad)? };
    let deliveries = graph.deliveries().iter().filter_map(|d| Some(crate::coupling::Delivery { unit: *new.get(&d.unit)?, ..d.clone() })).collect();
    let reduced = reduced.with_deliveries(deliveries).map_err(bad)?;
    let reduced = reduced.with_reduction(graph.reduction()).map_err(bad)?;
    let reduced = reduced.with_weights(graph.weights().to_vec()).map_err(bad)?;
    Ok((reduced, old))
}

/// `e`, an error of splitting the graph that [`without`] gave, with the units' numbers in `graph`: `old` is what `without`
/// gave beside it.
pub(crate) fn numbered(e: SplitError, graph: &CouplingGraph, old: &[u64]) -> SplitError {
    let groups = graph.groups();
    e.with_unit_numbers(old, |g| groups.contains_key(&g))
}

pub(crate) fn ranges(mut units: Vec<u64>) -> Vec<(u64, u64)> {
    units.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for u in units {
        match out.last_mut() {
            Some(r) if r.1 + 1 == u => r.1 = u,
            _ => out.push((u, u)),
        }
    }
    out
}

/// Rewrites a plan made for the graph of [`without`] in the numbers of the whole graph: every part's units get
/// their old numbers, the plan lists the suspended units, and its graph hash is the whole graph's.
pub fn lift_plan(plan: &mut PartitionPlan, old: &[u64], suspended: &[Suspended], graph: &CouplingGraph) {
    for p in plan.parts.iter_mut() {
        let units: Vec<u64> = p.units.iter().flat_map(|&(a, b)| a..=b).map(|u| old[u as usize]).collect();
        p.units = ranges(units);
    }
    for r in plan.interfaces.iter_mut().filter_map(|i| i.if_reversed.as_mut()) {
        for units in [&mut r.units_a_to_b, &mut r.units_b_to_a] {
            *units = ranges(units.iter().flat_map(|&(a, b)| a..=b).map(|u| old[u as usize]).collect());
        }
    }
    if let Some(g) = plan.global.as_mut() {
        g.units = ranges(g.units.iter().flat_map(|&(a, b)| a..=b).map(|u| old[u as usize]).collect());
    }
    plan.suspended = suspended.iter().map(|s| (s.unit, s.reason.clone(), s.text.clone())).collect();
    plan.input.graph_sha256 = crate::dcg::sha256_hex(graph);
}

/// The part of every unit of a plan with suspended units: the plan's parts, and one more number (the number of
/// parts) for the suspended units. `E_PLAN_INVALID` if a unit is in no part and not suspended, or in two.
pub fn part_of_units(plan: &PartitionPlan, units: usize) -> Result<Vec<usize>, SplitError> {
    plan.part_of_units(units)
}

/// The exchange table of a plan. Without suspended units it is the plan's own
/// ([`PartitionPlan::exchange_table`]). With them, the table of the other units is read from the plan and written
/// in the numbers of the whole graph; the suspended units are on one more part, after the plan's, that sends and
/// receives nothing.
pub fn exchange_table(plan: &PartitionPlan, demand: &Demand) -> Result<ExchangeTable, SplitError> {
    if !plan.has_units_outside_parts() {
        return plan.exchange_table(demand);
    }
    // (the plan's own function comes here for a plan with suspended units; below it is called on a plan without)
    let n = demand.units.len();
    let part = part_of_units(plan, n)?;
    let out = plan.parts.len();
    let old: Vec<usize> = (0..n).filter(|&u| part[u] != out).collect();
    let mut new = vec![usize::MAX; n];
    for (i, &u) in old.iter().enumerate() {
        new[u] = i;
    }
    // the demand and the plan of the units that are computed, in their own numbers
    let reduced_demand = Demand {
        units: old.iter().map(|&u| demand.units[u].clone()).collect(),
        edges: demand
            .edges
            .iter()
            .filter(|e| new[e.src] != usize::MAX && new[e.dst] != usize::MAX)
            .map(|e| crate::matching::DemandEdge { src: new[e.src], dst: new[e.dst], ..e.clone() })
            .collect(),
        fields: demand.fields.clone(),
        // (memory and bytes only: which units are exchanged does not depend on them)
        shared: Vec::new(),
        sends: Vec::new(),
        held: Vec::new(),
        deliveries: Vec::new(),
        received_in_units: false,
        values_in_device_format: demand.values_in_device_format,
    };
    let mut reduced_plan = plan.clone();
    reduced_plan.suspended.clear();
    // (the units of a global component are outside the parts in the same way)
    if let Some(g) = reduced_plan.global.as_mut() {
        g.units.clear();
    }
    for p in reduced_plan.parts.iter_mut() {
        p.units = ranges(p.units.iter().flat_map(|&(a, b)| a..=b).map(|u| new[u as usize] as u64).collect());
    }
    let t = reduced_plan.exchange_table(&reduced_demand)?;
    let mut interval = demand.intervals()?;
    for (i, &u) in old.iter().enumerate() {
        interval[u] = t.interval[i];
    }
    let flows = t.flows.into_iter().map(|f| crate::exec::Flow { units: f.units.iter().map(|&u| old[u]).collect(), ..f }).collect();
    Ok(ExchangeTable { part, parts: out + 1, flows, interval })
}
