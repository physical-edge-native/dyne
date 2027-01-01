//! Conversion of a message-passing model that keeps its trained weights and formulas: only who computes what
//! changes (`--convert-mode inherit`, issue #561).
//!
//! 1. **Places** are the vertices of the graph, of one or several sets, numbered set after set in the order in which
//!    the model names them. The sets with edges inside them (a mesh) are divided by the partitioner; a vertex of
//!    another set (a grid point that only exchanges with the mesh) goes where the nearest vertex of the mesh is.
//! 2. **A small model** updates its vertices and computes the edges into them, with the original weights, in every
//!    round of the original, and gets the values of the vertices across its interfaces from its neighbours.
//! 3. **The global model** computes the long edges, those between the first [`Settings::representatives`] vertices
//!    of the mesh, and every edge whose two ends are on devices that do not talk to each other directly. In every
//!    round it receives the values of the vertices at the ends of its edges as they are (the summary), computes the
//!    edges with the original weights, and returns the sum at every vertex (the correction). The small model adds it
//!    to the sum over its own edges before it updates the vertex.
//! 4. **The result** agrees with the original within `|got − expected| ≤ 1e-4 (1 + |expected|)`; not bit for bit,
//!    because the edges into a vertex are added up in another order. Nothing is trained.
//!
//! Which edges there are comes out of the ONNX file ([`crate::sn::rows`]). Two things do not and are declared: the
//! positions of the vertices when there is more than one set of them, and how many vertices are the coarse ones.
//!
//! **The output directory** holds `plan.json`, the model file with its weights as given, `inherit.json` (what
//! every worker computes) and a description per part; [`run_dir`] runs it.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::prelude::v1::*;
use std::{format, vec};

use crate::commands::{RunReport, RunSettings};
use crate::coupling::{Coupling, CouplingGraph, Delivery, Field, Kind, Reach, SharedWeights, Timescale, Unit};
use crate::device_map::DeviceMapInput;
use crate::error::{SplitError, SplitResult};
use crate::json::Value;
use crate::matching::Supply;
use crate::plan::{PartitionPlan, PerInference, PlanGlobal, PlanNetwork, PlanOptions, Provenance, Representative, J};
use crate::rational::Rational;
use crate::resource::Resource;
use crate::sha256::sha256_hex;
use crate::sn::neighbors::{self, Decided};
use crate::sn::places::{PlaceGraph, Places};
use crate::sn::rows::{self, Block, Division, Options, Program, Rows, Sending, Sent, Share};
use crate::sn::{ranges, strip, Conditions, GlobalSetting, PlanKind};

/// The file that says what every worker computes; it marks a directory as the output of this conversion.
pub const FILE: &str = "inherit.json";

/// The settings of [`convert`].
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The first so many vertices of the mesh are its coarse ones: the global model computes the edges between
    /// them. 0: only the edges between devices that do not talk directly, if there are any.
    pub representatives: usize,
    /// The coarse vertices are at most this share of all places (1/10 by default). Ends of edges between devices that
    /// do not talk directly are not counted: they follow from the devices.
    pub representative_limit: Rational,
    /// How often the model runs, for the plan's traffic and the devices' load. One inference in an hour by default:
    /// the values of all rounds of a large model do not pass an ordinary network in a second.
    pub rate_hz: Rational,
    /// Whether there must be a global model (the default). Without one the result is not structure-native.
    pub global: GlobalSetting,
    /// What is sent in the rounds on the mesh. Less than everything (not the default) gives another result than the
    /// original's.
    pub sending: Sending,
    /// What devices' sensors say about the vertices ([`Places::reads`]): traffic, when another device computes the vertex.
    pub reads: Vec<Delivery>,
    /// The parts whose outputs a solver gives ([`crate::sn::strip`]). A conversion has none at first.
    pub replaced: Vec<strip::Replacement>,
    pub matcher: crate::matching::Settings,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { representatives: 0, representative_limit: Rational::new(1, 10).expect("a number"), rate_hz: Rational::new(1, 3600).expect("a number"), global: GlobalSetting::Required, sending: Sending::default(), reads: Vec::new(), replaced: Vec::new(), matcher: crate::matching::Settings::default() }
    }
}

/// The allowed difference from the original: `|got − expected| ≤ TOLERANCE (1 + |expected|)`.
pub const TOLERANCE: f64 = 1e-4;

/// The result of [`convert`].
#[derive(Clone, Debug)]
pub struct Inherited {
    pub plan: PartitionPlan,
    pub kind: PlanKind,
    pub conditions: Conditions,
    pub program: Program,
    pub division: Division,
    /// The small model of every place, places numbered set after set.
    pub part_of_place: Vec<usize>,
    /// The vertices the global model reads or corrects, as places, in increasing order.
    pub representatives: Vec<usize>,
    /// How many vertices were declared coarse.
    pub coarse: usize,
    pub decided: Decided,
    /// What one inference sends, in numbers.
    pub planned: Sent,
    pub coupling: CouplingGraph,
    /// `(relative path, content)` of the files besides the plan and the model.
    pub artifacts: Vec<(String, String)>,
    pub resource_yaml: String,
}

/// [`Inherited`] without the model, and the split its plan is of.
struct Made {
    plan: PartitionPlan,
    kind: PlanKind,
    conditions: Conditions,
    division: Division,
    part_of_place: Vec<usize>,
    representatives: Vec<usize>,
    coarse: usize,
    decided: Decided,
    planned: Sent,
    coupling: CouplingGraph,
    artifacts: Vec<(String, String)>,
    resource: Resource,
    part: crate::plan::Partitioned,
}

impl Made {
    fn with(self, program: Program) -> Inherited {
        let Made { plan, kind, conditions, division, part_of_place, representatives, coarse, decided, planned, coupling, artifacts, resource, part: _ } = self;
        Inherited { plan, kind, conditions, program, division, part_of_place, representatives, coarse, decided, planned, coupling, artifacts, resource_yaml: resource.to_yaml() }
    }
}

/// The number of the first place of every vertex space.
fn first_places(p: &Program) -> BTreeMap<usize, usize> {
    let mut first = BTreeMap::new();
    let mut n = 0;
    for s in p.vertex_spaces() {
        first.insert(s, n);
        n += p.spaces[s].rows;
    }
    first
}

/// The nearest of the points `to` for every point of `from` (equal distances: the smaller number), over a grid of
/// cells so that a point is compared with those around it only.
fn nearest(from: &[[f64; 3]], to: &[[f64; 3]]) -> Vec<usize> {
    let d2 = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|c| (a[c] - b[c]) * (a[c] - b[c])).sum::<f64>();
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for p in to {
        for c in 0..3 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    let widest = (0..3).map(|c| hi[c] - lo[c]).fold(0.0, f64::max);
    let cell = if widest > 0.0 { widest / libm::sqrt(to.len() as f64).max(1.0) } else { 1.0 };
    let key = |p: &[f64; 3]| [0, 1, 2].map(|c| libm::floor((p[c] - lo[c]) / cell) as i64);
    let mut cells: BTreeMap<[i64; 3], Vec<usize>> = BTreeMap::new();
    for (k, p) in to.iter().enumerate() {
        cells.entry(key(p)).or_default().push(k);
    }
    from.iter()
        .map(|p| {
            let at = key(p);
            let mut best: Option<(f64, usize)> = None;
            for reach in 0..4i64 {
                for x in -reach..=reach {
                    for y in -reach..=reach {
                        for z in -reach..=reach {
                            // the shell at this distance only; the inner ones were looked at
                            if x.abs().max(y.abs()).max(z.abs()) != reach {
                                continue;
                            }
                            for &k in cells.get(&[at[0] + x, at[1] + y, at[2] + z]).into_iter().flatten() {
                                let d = d2(p, &to[k]);
                                if best.is_none_or(|(b, j)| d < b || (d == b && k < j)) {
                                    best = Some((d, k));
                                }
                            }
                        }
                    }
                }
                // everything outside these shells is at least `reach` cells away
                if best.is_some_and(|(d, _)| libm::sqrt(d) <= reach as f64 * cell) {
                    return best.expect("found").1;
                }
            }
            (0..to.len()).min_by(|&a, &b| d2(p, &to[a]).total_cmp(&d2(p, &to[b])).then(a.cmp(&b))).expect("at least one vertex")
        })
        .collect()
}

/// Every edge as `(space, edge, the places it joins)`: the place it goes to first, then those it reads.
fn edges_of<'a>(p: &'a Program, first: &'a BTreeMap<usize, usize>) -> impl Iterator<Item = (usize, u32, usize, Vec<usize>)> + 'a {
    p.edge_spaces().into_iter().flat_map(move |s| {
        let Rows::Edges { into, to, reads } = &p.spaces[s].kind else { unreachable!("an edge space") };
        (0..p.spaces[s].rows as u32).map(move |e| {
            let goes = first[into] + to[e as usize] as usize;
            (s, e, goes, reads.iter().map(|(v, l)| first[v] + l[e as usize] as usize).filter(|&r| r != goes).collect())
        })
    })
}

/// The partitioner's division with fewer edges between devices that do not talk ([`Shift`]). How many vertices of the
/// mesh are elsewhere than in `plan`.
fn settle(plan: &PartitionPlan, part_of_unit: &mut [usize], supply: &Supply, resource: &Resource, ground: &Ground, settings: &Settings) -> usize {
    let (adj, compute, memory) = (&ground.mesh_adj, &ground.compute, &ground.memory);
    let graph = resource.graph();
    let at: Vec<Option<usize>> = plan.parts.iter().map(|p| graph.device(&p.device)).collect();
    let talk: Vec<Vec<bool>> = at.iter().map(|a| at.iter().map(|b| matches!((a, b), (Some(a), Some(b)) if a == b || graph.direct(*a, *b).is_some())).collect()).collect();
    if talk.iter().flatten().all(|&t| t) {
        return 0;
    }
    let mut held = vec![0u64; plan.parts.len()];
    part_of_unit.iter().zip(memory).for_each(|(&p, &m)| held[p] += m);
    let (num, den) = settings.matcher.memory_share;
    let room: Vec<u64> = plan
        .parts
        .iter()
        .map(|p| {
            let all = supply.devices.iter().find(|d| d.id == p.device).map_or(0, |d| u128::from(d.memory_bytes) * u128::from(num) / u128::from(den.max(1)));
            // what the part holds besides its units (the shared weights) stays
            (all as u64).saturating_sub(p.memory_bytes.saturating_sub(held[p.id]))
        })
        .collect();
    let mut load = vec![0u64; plan.parts.len()];
    part_of_unit.iter().zip(compute).for_each(|(&p, &c)| load[p] += c);
    let shift = Shift { adj, compute, memory, talk: &talk, room: &room, first: &load, tolerance: settings.matcher.balance_tolerance };
    let start = part_of_unit.to_vec();
    shift.run(part_of_unit);
    // where single moves get stuck, a search that also takes moves for the worse, a few times
    let mut best = shift.cost(part_of_unit);
    for seed in 0..SEARCHES {
        if best.0 == 0 {
            break;
        }
        let mut other = part_of_unit.to_vec();
        shift.wander(&mut other, seed);
        shift.run(&mut other);
        let cost = shift.cost(&other);
        if cost < best {
            best = cost;
            part_of_unit.copy_from_slice(&other);
        }
    }
    part_of_unit.iter().zip(&start).filter(|(a, b)| a != b).count()
}

/// How many times [`Shift::wander`] is tried.
const SEARCHES: u64 = 8;

/// Divides the model over the devices ([module description](self)). `positions` holds the position of every place
/// (set after set); it may be empty when the model has one set of vertices.
///
/// `E_BAD_INPUT` when positions are missing or do not fit, or when more vertices are declared coarse than
/// [`Settings::representative_limit`] allows; `E_GLOBAL_WITHOUT_COARSE` when a global model is required and no edge
/// would be computed by it; with a global model forbidden, `E_BAD_INPUT` when some edge needs one; the
/// partitioner's errors.
pub fn convert(program: Program, positions: &[[f64; 3]], devices: &DeviceMapInput, settings: &Settings) -> SplitResult<Inherited> {
    if settings.sending.neighbors == 0 || settings.sending.global == 0 {
        return Err(SplitError::bad_input("sending", "an exchange every so many rounds: at least 1"));
    }
    let ground = Ground::of(&program, positions, settings)?;
    Ok(search(&program, &ground, devices, settings)?.with(program))
}

/// The conversion for `devices`: the division is the matcher's, with fewer edges between devices that do not talk to each other.
fn search(program: &Program, ground: &Ground, devices: &DeviceMapInput, settings: &Settings) -> SplitResult<Made> {
    let n = ground.units.len();
    let share = Rational::from_int(settings.representatives as u64).checked_div(Rational::from_int(n as u64)).unwrap_or(Rational::ONE);
    if share > settings.representative_limit {
        return Err(SplitError::bad_input("representative_limit", format!("{} of {n} vertices are coarse, more than the limit {}", settings.representatives, settings.representative_limit.text())));
    }
    let coupling = ground.graph(program, &ground.between)?;
    let part = crate::plan::partition_graph(&coupling, devices, &settings.matcher, &Provenance::default(), &options())?;
    let of_place = part.plan.part_of_units(n)?;
    let mut part_of_unit: Vec<usize> = ground.of_mesh.iter().map(|&i| of_place[i]).collect();
    let resource = devices.resource()?;
    let moved = settle(&part.plan, &mut part_of_unit, &part.supply, &resource, ground, settings);
    let part_of_place: Vec<usize> = ground.with.iter().map(|&k| part_of_unit[k]).collect();
    let device_of_part: Vec<String> = part.plan.parts.iter().map(|p| p.device.clone()).collect();
    let mut out = finish(program, ground, &part_of_place, &device_of_part, devices, settings)?;
    out.plan.analysis.notes.extend(part.plan.analysis.notes.iter().filter(|n| !out.plan.analysis.notes.contains(n)).cloned().collect::<Vec<_>>());
    if moved > 0 {
        out.plan.analysis.notes.push(format!("{moved} vertices of the mesh moved between parts after the matching, so that fewer edges join devices that do not talk to each other directly; every part stays within the balance tolerance of its work"));
    } else if out.coupling == coupling {
        // the division is the matcher's own: so are its reasons and what it compared
        out.plan.decisions = crate::plan::follow_interfaces(&part.plan.decisions, &part.plan.interfaces, &out.plan.interfaces, 4);
    }
    Ok(out)
}

/// (a program of rows holds and sends its values in 32 bits)
fn options() -> PlanOptions {
    super::tokens::options(crate::num::Format::F32)
}

/// What the model says of its vertices before anything is divided.
struct Ground {
    first: BTreeMap<usize, usize>,
    /// The vertices of the sets with edges inside, as places, and for every place the one of them it goes with.
    of_mesh: Vec<usize>,
    with: Vec<usize>,
    /// The places from `coarse.0` to before `coarse.1` are coarse.
    coarse: (usize, usize),
    units: Vec<Unit>,
    /// The bytes an edge that is not a long one brings, per pair (from, to), and the neighbours of every place.
    between: BTreeMap<(usize, usize), u64>,
    place_adj: Vec<Vec<usize>>,
    /// Per vertex of the mesh, with all that goes with it: the edges to others, the work and the memory.
    mesh_adj: Vec<BTreeMap<usize, u64>>,
    compute: Vec<u64>,
    memory: Vec<u64>,
    reads: Vec<Delivery>,
}

impl Ground {
    fn of(p: &Program, positions: &[[f64; 3]], settings: &Settings) -> SplitResult<Ground> {
        let (representatives, rate_hz) = (settings.representatives, settings.rate_hz);
        let first = first_places(p);
        let n: usize = p.vertex_spaces().iter().map(|&s| p.spaces[s].rows).sum();
        // the sets with edges inside are the ones to divide
        let meshes: Vec<usize> = p
            .vertex_spaces()
            .into_iter()
            .filter(|s| p.edge_spaces().iter().any(|&e| matches!(&p.spaces[e].kind, Rows::Edges { into, reads, .. } if into == s && reads.iter().any(|(r, l)| r == s && !same_list(p, e, l)))))
            .collect();
        if meshes.is_empty() {
            return Err(SplitError::mode_unsupported("inherit", "no set of vertices has edges inside it, so nothing says which vertices are neighbours"));
        }
        if !(positions.is_empty() && meshes.len() == p.vertex_spaces().len() || positions.len() == n) {
            return Err(SplitError::bad_input("--places-file", format!("{} positions; the model has {n} vertices in the sets {:?}, and every one needs its position to find the nearest vertex of the mesh", positions.len(), p.vertex_spaces().iter().map(|&s| p.spaces[s].rows).collect::<Vec<_>>())));
        }
        let position = |i: usize| positions.get(i).copied().unwrap_or([0.0; 3]);
        let of_mesh: Vec<usize> = meshes.iter().flat_map(|s| first[s]..first[s] + p.spaces[*s].rows).collect();
        let mut mesh_number = vec![usize::MAX; n];
        of_mesh.iter().enumerate().for_each(|(k, &i)| mesh_number[i] = k);
        // where a vertex of another set goes: with the nearest vertex of a mesh
        let others: Vec<usize> = (0..n).filter(|&i| mesh_number[i] == usize::MAX).collect();
        let near = nearest(&others.iter().map(|&i| position(i)).collect::<Vec<_>>(), &of_mesh.iter().map(|&i| position(i)).collect::<Vec<_>>());
        let mut with = mesh_number;
        others.iter().zip(&near).for_each(|(&i, &k)| with[i] = k);
        if representatives > p.spaces[meshes[0]].rows {
            return Err(SplitError::bad_input("--representatives", format!("{representatives}; the mesh has {} vertices", p.spaces[meshes[0]].rows)));
        }
        let coarse = (first[&meshes[0]], first[&meshes[0]] + representatives);

        // the partitioner's graph: one unit per place, with the edges into it; a vertex of another set is in one
        // constraint group with the vertex of the mesh it goes with
        let (work, held) = (p.work_per_row(), p.held_per_row());
        let mut unit_compute = vec![0u64; n];
        let mut unit_memory = vec![0u64; n];
        for (&s, &f) in &first {
            for i in f..f + p.spaces[s].rows {
                unit_compute[i] = work[s];
                unit_memory[i] = 4 * held[s];
            }
        }
        let read_bytes: BTreeMap<usize, u64> = p.edge_spaces().into_iter().map(|e| (e, 4 * p.read_width(e))).collect();
        let mut between: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        let mut mesh_adj: Vec<BTreeMap<usize, u64>> = vec![BTreeMap::new(); of_mesh.len()];
        let mut place_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (s, _, to, from) in edges_of(p, &first) {
            if is_long(coarse, to, &from) {
                continue;
            }
            unit_compute[to] += work[s];
            unit_memory[to] += 4 * held[s];
            for f in from {
                *between.entry((f, to)).or_default() += read_bytes[&s];
                place_adj[to].push(f);
                place_adj[f].push(to);
                if with[f] != with[to] {
                    *mesh_adj[with[f]].entry(with[to]).or_default() += 1;
                    *mesh_adj[with[to]].entry(with[f]).or_default() += 1;
                }
            }
        }
        for l in place_adj.iter_mut() {
            l.sort_unstable();
            l.dedup();
        }
        let mut compute = vec![0u64; of_mesh.len()];
        let mut memory = vec![0u64; of_mesh.len()];
        let mut members = vec![0usize; of_mesh.len()];
        for i in 0..n {
            compute[with[i]] += unit_compute[i];
            memory[with[i]] += unit_memory[i];
            members[with[i]] += 1;
        }
        let units = (0..n)
            .map(|i| {
                let mut u = Unit::new(i as u64, 0, unit_compute[i], unit_memory[i], rate_hz);
                u.pos = (!positions.is_empty()).then(|| position(i));
                u.group = (members[with[i]] > 1).then_some(with[i] as u64);
                u
            })
            .collect();
        Ok(Ground { first, of_mesh, with, coarse, units, between, place_adj, mesh_adj, compute, memory, reads: settings.reads.clone() })
    }

    /// The coupling graph with the edges of `between`.
    fn graph(&self, p: &Program, between: &BTreeMap<(usize, usize), u64>) -> SplitResult<CouplingGraph> {
        let mut field = Field::new(0, Reach::Finite { hops: 1 });
        field.label = "vertices".to_string();
        let couplings = between.iter().map(|(&(from, to), &bytes)| Coupling::new(from as u64, to as u64, Rational::ONE, Timescale::Inf, Kind::Info, bytes)).collect();
        Ok(CouplingGraph::new(vec![field], self.units.clone(), couplings)?.with_shared(vec![SharedWeights { bytes: 4 * p.shared_numbers() as u64, units: vec![(0, self.units.len() as u64 - 1)] }])?.with_deliveries(self.reads.clone())?)
    }
}

/// Whether an edge joins coarse vertices only.
fn is_long(coarse: (usize, usize), to: usize, from: &[usize]) -> bool {
    let is_coarse = |i: usize| (coarse.0..coarse.1).contains(&i);
    !from.is_empty() && is_coarse(to) && from.iter().all(|&f| is_coarse(f))
}

/// The conversion for a division that is settled: `part_of_place` over the devices `device_of_part`. Everything in the
/// plan and the files follows from this, the model and the device map, so the check of an output directory makes it
/// again and compares ([`expected`]).
fn finish(p: &Program, ground: &Ground, part_of_place: &[usize], device_of_part: &[String], devices: &DeviceMapInput, settings: &Settings) -> SplitResult<Made> {
    let resource = devices.resource()?;
    let decided = neighbors::decide(&PlaceGraph { adj: ground.place_adj.clone() }, part_of_place, device_of_part, &resource)?;
    // the graph of the plan holds what the small models compute: an edge between devices that do not talk is the
    // global model's
    let apart: BTreeSet<(usize, usize)> = decided.dropped.iter().copied().collect();
    let mut between = ground.between.clone();
    between.retain(|&(f, t), _| !apart.contains(&(f.min(t), f.max(t))));
    let coupling = ground.graph(p, &between)?;
    let mut notes = vec![
        "structure conversion that keeps the original's weights: one unit per vertex with the edges into it; a vertex outside the mesh is grouped with the nearest vertex of the mesh".to_string(),
        "values are 32-bit; every sum is taken in 64 bits and rounded once".to_string(),
        format!("bytes per second, network loads and power are for {} uses of the model per second (--rate-hz; 1/3600 unless it is given)", settings.rate_hz.text()),
        format!("sets of vertices, in the order of the places: {:?}", p.vertex_spaces().iter().map(|&s| p.spaces[s].rows).collect::<Vec<_>>()),
    ];
    if settings.matcher.mode == crate::matching::Mode::Realtime {
        notes.push(super::stability::LATE_NOTE.to_string());
    }
    if !apart.is_empty() {
        notes.push(format!("{} pairs of vertices are joined by an edge and on devices that do not talk to each other directly: the global model computes these edges, and graph.dcg leaves them out", apart.len()));
    }
    let numbers: Option<Vec<usize>> = device_of_part.iter().map(|id| resource.devices.iter().position(|d| &d.id == id)).collect();
    let numbers = numbers.ok_or_else(|| SplitError::bad_input("parts", "a part's device is not in the device map"))?;
    let device_of_unit: Vec<usize> = part_of_place.iter().map(|&q| numbers[q]).collect();
    let part = crate::plan::plan_division(&coupling, devices, &settings.matcher, &Provenance { notes, ..Provenance::default() }, &options(), &device_of_unit)?;
    if part.plan.parts.iter().map(|p| &p.device).ne(device_of_part) {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", "the parts are not in the order of the split"));
    }
    let parts = device_of_part.len();
    let empty = || Share { rows: vec![Vec::new(); p.spaces.len()] };
    let mut division = Division { parts: vec![empty(); parts], global: None, sending: settings.sending, solved: Vec::new() };
    let mut global = empty();
    for (&s, &f) in &ground.first {
        for r in 0..p.spaces[s].rows {
            division.parts[part_of_place[f + r]].rows[s].push(r as u32);
        }
    }
    let mut representatives = BTreeSet::new();
    for (s, e, to, from) in edges_of(p, &ground.first) {
        if is_long(ground.coarse, to, &from) || from.iter().any(|&f| apart.contains(&(f.min(to), f.max(to)))) {
            global.rows[s].push(e);
            representatives.insert(to);
            representatives.extend(from);
        } else {
            division.parts[part_of_place[to]].rows[s].push(e);
        }
    }
    let global_edges = distinct_edges(p, &global);
    match (settings.global, global_edges) {
        (GlobalSetting::Required, 0) => return Err(SplitError::global_without_coarse("vertices (--representatives says how many of the mesh are coarse)")),
        (GlobalSetting::Forbid, 0) => {}
        (GlobalSetting::Forbid, n) => {
            return Err(SplitError::bad_input("--global", format!("forbid, and {n} edges need a global model: those between coarse vertices (--representatives), and those between devices that do not talk to each other directly")));
        }
        (GlobalSetting::Required, _) => division.global = Some(global),
    }
    let positions: Vec<[f64; 3]> = ground.units.iter().filter_map(|u| u.pos).collect();
    for r in &settings.replaced {
        let made = strip::solved(p, &division, &positions, r, &|a, b| decided.parts.iter().any(|x| (x.a, x.b) == (a, b)))?;
        division.solved.push(made);
    }
    let planned = rows::planned(p, &division)?;
    let supply = part.supply.clone();
    let mut out = Made {
        plan: part.plan.clone(),
        kind: PlanKind::Distributed,
        conditions: Conditions { device_mapping: false, matching: true, neighbor_only: false, global_model: false },
        part_of_place: part_of_place.to_vec(),
        representatives: representatives.into_iter().collect(),
        coarse: ground.coarse.1 - ground.coarse.0,
        decided,
        planned,
        coupling,
        artifacts: Vec::new(),
        resource: resource.clone(),
        division,
        part,
    };
    out.fill_plan(p, &resource, &supply, device_of_part, global_edges, settings)?;
    Ok(out)
}

/// The plan the files of an output directory lead to, with the division of `plan`: made again from the model, the
/// positions in `graph.dcg` and `device.yaml`, without searching for a division. `E_PLAN_INVALID` when a file
/// besides the plan is not the one that belongs to it.
pub(crate) fn expected(dir: &Path, plan: &PartitionPlan, matcher: crate::matching::Settings) -> SplitResult<PartitionPlan> {
    match super::roles::form_of(dir).as_deref() {
        Some("attention") => return super::tokens::expected(dir, plan, matcher),
        Some("roles") => return super::roles::expected(dir, plan, matcher),
        Some("limbs") => return super::limbs::expected(dir, plan, matcher),
        _ => {}
    }
    let mut made = remade(dir, plan, matcher, &strip::read(dir)?)?;
    super::expected::same_files(dir, &made.artifacts)?;
    // the data are not in the directory: the measure is what the command found
    if made.plan.guarantees.conversion.is_none() {
        // (but which outputs it is given for follows from the model)
        let outputs = output_names(&made.program);
        if plan.guarantees.task_metric.as_ref().is_none_or(|m| m.groups.iter().map(|g| &g.0).ne(&outputs)) {
            return Err(SplitError::plan_invalid("REQ-SN-1", "guarantees.equivalence.groups", format!("the measure is given for every output of the model, in its order: {outputs:?}")));
        }
        made.plan.guarantees.task_metric.clone_from(&plan.guarantees.task_metric);
    }
    Ok(made.plan)
}

/// Whether the directory holds another conversion with kept weights than a message-passing model's.
pub(crate) fn other_form(dir: &Path) -> bool {
    super::roles::form_of(dir).is_some()
}

/// The conversion in `dir` with the solvers of `list` in place of parts. `E_PLAN_INVALID` when the directory is not what its
/// files give.
pub(crate) fn again(dir: &Path, list: &[strip::Replacement]) -> SplitResult<Inherited> {
    let path = dir.join("plan.json");
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?)?;
    let expected = super::expected::expected_plan(dir, &plan)?;
    if expected.to_json() != plan.to_json() {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "plan.json", "the plan is not the one its files give (`dyne verify` says where): convert the model again into a new directory, and replace the part there"));
    }
    let mut made = remade(dir, &plan, super::expected::settings(dir, &plan)?.matcher, list)?;
    // (what the search said stays true: the division is the same, and only the interfaces' bytes change)
    made.plan.decisions = crate::plan::follow_interfaces(&plan.decisions, &plan.interfaces, &made.plan.interfaces, made.division.sending.number_bytes());
    made.plan.analysis.notes.clone_from(&plan.analysis.notes);
    Ok(made)
}

/// The model in an output directory, its graph, and what the conversion was made with, with the solvers of `list` in place of parts.
fn made_with(dir: &Path, plan: &PartitionPlan, matcher: crate::matching::Settings, list: &[strip::Replacement]) -> SplitResult<(Program, CouplingGraph, Ground, Settings)> {
    let program = Program::from_onnx(&dir.join("model.onnx"))?;
    let coupling = crate::dcg::read_file(&dir.join("graph.dcg"))?;
    let n = coupling.len();
    let positions: Vec<[f64; 3]> = coupling.units().iter().filter_map(|u| u.pos).collect();
    let rate_hz = coupling.units().iter().map(|u| u.rate_hz).max().unwrap_or(Rational::ONE);
    let text = std::fs::read_to_string(dir.join(FILE)).map_err(|e| SplitError::io(&dir.join(FILE), &e))?;
    let v = crate::json::parse(&text).map_err(|e| SplitError::bad_input(FILE, format!("{e:?}")))?;
    let coarse = v.get("coarse").and_then(Value::as_u64).ok_or_else(|| SplitError::bad_input(FILE, "\"coarse\" is missing"))?;
    let settings = Settings {
        representatives: usize::try_from(coarse).unwrap_or(usize::MAX),
        representative_limit: Rational::ONE,
        rate_hz,
        global: if plan.global.is_some() { GlobalSetting::Required } else { GlobalSetting::Forbid },
        sending: sending_of(&v)?,
        reads: coupling.deliveries().to_vec(),
        replaced: list.to_vec(),
        matcher,
    };
    let ground = Ground::of(&program, &positions, &settings)?;
    if ground.units.len() != n {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "graph.dcg", format!("{n} units; the model has {} vertices", ground.units.len())));
    }
    Ok((program, coupling, ground, settings))
}

/// The conversion made again from the files of `dir` and the division of `plan`, with the solvers of `list`.
fn remade(dir: &Path, plan: &PartitionPlan, matcher: crate::matching::Settings, list: &[strip::Replacement]) -> SplitResult<Inherited> {
    let (program, coupling, ground, settings) = made_with(dir, plan, matcher, list)?;
    let n = coupling.len();
    let device_of_part: Vec<String> = plan.parts.iter().map(|p| p.device.clone()).collect();
    let made = finish(&program, &ground, &plan.part_of_units(n)?, &device_of_part, &super::expected::devices(dir, plan)?, &settings)?;
    if made.coupling != coupling {
        return Err(SplitError::plan_invalid("REQ-SN-5", "graph.dcg", "it is not the graph of the model with this division"));
    }
    Ok(made.with(program))
}

/// What is sent, as [`FILE`] says it; nothing there means everything.
fn sending_of(v: &Value) -> SplitResult<Sending> {
    let Some(r) = v.get("round_exchange") else { return Ok(Sending::default()) };
    let every = |k: &Value| k.as_u64().filter(|&n| n > 0);
    match r.as_arr() {
        Some([a, b, numbers]) => match (every(a), every(b), numbers.as_str()) {
            (Some(neighbors), Some(global), Some(n @ ("f16" | "f32"))) => Some(Sending { neighbors, global, half: n == "f16" }),
            _ => None,
        },
        _ => None,
    }
    .ok_or_else(|| SplitError::bad_input(FILE, "\"round_exchange\" is two numbers of rounds and a number format"))
}

/// The names of the outputs a measure is given for one by one: none for a model with a single output.
fn output_names(p: &Program) -> Vec<String> {
    if p.outputs.len() > 1 { (0..p.outputs.len()).map(|k| format!("output {k}")).collect() } else { Vec::new() }
}

/// The measure of a conversion that sends less than everything, over all samples of the data: `one_minus_relative_l2`
/// against the answers in the data, or against the original where there are none.
pub(crate) fn measure(c: &Inherited, data: &Path) -> SplitResult<crate::plan::TaskMetric> {
    let p = &c.program;
    let dims = |v: usize| {
        let (space, row) = p.shape_of(v);
        core::iter::once(p.spaces[space].rows).chain(row.iter().copied()).collect::<Vec<usize>>()
    };
    let ins: Vec<Vec<usize>> = (0..p.inputs).map(dims).collect();
    let ports: Vec<(String, usize)> = p.outputs.iter().enumerate().map(|(k, &v)| (format!("output {k}"), dims(v).iter().product())).collect();
    let bytes = std::fs::read(data).map_err(|e| SplitError::io(data, &e))?;
    let numbers = |d: &[Vec<usize>]| d.iter().map(|d| d.iter().product::<usize>()).sum();
    let crate::sn::Data::Given { inputs, answers, sha256, .. } = crate::sn::Data::from_bytes(&bytes, numbers(&ins), ports.iter().map(|p| p.1).sum())? else { unreachable!("read from a file") };
    let flat = |b: Vec<Block>| b.into_iter().flat_map(|b| b.data).map(f64::from).collect::<Vec<f64>>();
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for (k, x) in inputs.into_iter().enumerate() {
        let mut at = 0;
        let x: Vec<Block> = ins
            .iter()
            .map(|d| {
                let n: usize = d.iter().product();
                at += n;
                Block { dims: d.clone(), data: x[at - n..at].iter().map(|&v| v as f32).collect() }
            })
            .collect();
        got.push(flat(c.run(&x, Options::default())?.0));
        want.push(match &answers {
            Some(a) => a[k].clone(),
            None => flat(rows::run(p, &Division::single(p), &x, Options::default())?.0),
        });
    }
    let (value, each) = crate::sn::data::by_group(&got, &want, &crate::sn::data::groups(&ports, &want));
    let groups = if ports.len() > 1 { each.into_iter().map(|(name, v)| (name, format!("{v:?}"))).collect() } else { Vec::new() };
    Ok(crate::plan::TaskMetric { metric: "one_minus_relative_l2".to_string(), value: format!("{value:?}"), threshold: None, data_sha256: sha256, seed: 0, batch: None, steps: 0, groups, measured_at_revision: None })
}

/// The global model's edges, each counted once however many rounds have rows of their own for it.
fn distinct_edges(p: &Program, global: &Share) -> u64 {
    let key = |s: usize| match &p.spaces[s].kind {
        Rows::Edges { into, to, reads } => (*into, std::sync::Arc::as_ptr(to), reads.iter().map(|(v, l)| (*v, std::sync::Arc::as_ptr(l))).collect::<Vec<_>>()),
        Rows::Vertices => unreachable!("an edge space"),
    };
    let mut seen = Vec::new();
    let mut count = 0;
    for s in p.edge_spaces() {
        let k = key(s);
        if !seen.contains(&k) {
            seen.push(k);
            count += global.rows[s].len() as u64;
        }
    }
    count
}

/// Moves vertices of the mesh between the parts so that fewer edges join two devices that do not talk to each other
/// directly: in every round such an edge costs a way through the global model. The partitioner's division is the
/// start; a vertex moves only when that lowers the number of such edges, or leaves it and lowers the number of cut
/// edges, and when every part stays within `tolerance` of the work the partitioner gave it and within its device's
/// memory.
struct Shift<'a> {
    adj: &'a [BTreeMap<usize, u64>],
    compute: &'a [u64],
    memory: &'a [u64],
    /// Whether two parts' devices talk directly or are the same.
    talk: &'a [Vec<bool>],
    /// The most memory of a part's units.
    room: &'a [u64],
    /// The work the partitioner gave every part.
    first: &'a [u64],
    tolerance: (u64, u64),
}

impl Shift<'_> {
    /// The work and the memory of every part.
    fn sums(&self, part: &[usize]) -> (Vec<u64>, Vec<u64>) {
        let (mut load, mut held) = (vec![0u64; self.talk.len()], vec![0u64; self.talk.len()]);
        for (k, &p) in part.iter().enumerate() {
            load[p] += self.compute[k];
            held[p] += self.memory[k];
        }
        (load, held)
    }

    fn within(&self, load: u64, p: usize) -> bool {
        u128::from(load.abs_diff(self.first[p])) * u128::from(self.tolerance.1) <= u128::from(self.first[p]) * u128::from(self.tolerance.0)
    }

    /// The edges between devices that do not talk, and the cut edges (both counted from both ends).
    fn cost(&self, part: &[usize]) -> (u64, u64) {
        let mut sum = (0, 0);
        for (k, a) in self.adj.iter().enumerate() {
            for (&j, &n) in a {
                let (p, q) = (part[k], part[j]);
                sum.0 += if self.talk[p][q] { 0 } else { n };
                sum.1 += if p == q { 0 } else { n };
            }
        }
        sum
    }

    /// (edges to devices that do not talk, cut edges) of vertex `k` if it were in part `p`.
    fn at(&self, k: usize, p: usize, part: &[usize]) -> (u64, u64) {
        self.adj[k].iter().fold((0, 0), |(apart, cut), (&j, &n)| {
            let q = part[j];
            (apart + if self.talk[p][q] { 0 } else { n }, cut + if p == q { 0 } else { n })
        })
    }

    /// Many random moves of a vertex to a neighbour's part. A move for the worse is taken too while it is not worse
    /// than a limit that falls to nothing (threshold accepting: no exponential, so every computer gives the same).
    /// Balance and memory hold all the time, and a part further from its first work counts as worse. Ends early
    /// at a division without edges between devices that do not talk.
    fn wander(&self, part: &mut [usize], seed: u64) {
        let (mut load, mut held) = self.sums(part);
        let mut state = seed;
        let mut random = |below: usize| {
            // splitmix64
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % below.max(1) as u64) as usize
        };
        let mut apart = self.cost(part).0 / 2;
        let steps = (part.len() * 1000).min(4_000_000);
        // how far part `p` is from its first work, squared, in units of that work
        let off = |load: u64, p: usize| {
            let first = self.first[p].max(1) as f64;
            (load as f64 - first) * (load as f64 - first) / first
        };
        let typical = self.compute.iter().sum::<u64>() as f64 / part.len().max(1) as f64;
        for step in 0..steps {
            if apart == 0 {
                break;
            }
            let k = random(part.len());
            if self.adj[k].is_empty() {
                continue;
            }
            let (Some((&j, _)), p) = (self.adj[k].iter().nth(random(self.adj[k].len())), part[k]) else { continue };
            let q = part[j];
            let (c, m) = (self.compute[k], self.memory[k]);
            if q == p || !self.within(load[q] + c, q) || !self.within(load[p] - c, p) || held[q] + m > self.room[q] {
                continue;
            }
            let (now, then) = (self.at(k, p, part), self.at(k, q, part));
            let edges = 6.0 * (then.0 as f64 - now.0 as f64) + 0.3 * (then.1 as f64 - now.1 as f64);
            let balance = (off(load[q] + c, q) - off(load[q], q) + off(load[p] - c, p) - off(load[p], p)) / typical;
            let limit = 6.0 * (steps - step) as f64 / steps as f64;
            if edges + 3.0 * balance <= limit {
                part[k] = q;
                (load[p], load[q]) = (load[p] - c, load[q] + c);
                (held[p], held[q]) = (held[p] - m, held[q] + m);
                apart = apart + then.0 - now.0;
            }
        }
    }

    fn run(&self, part: &mut [usize]) {
        let (mut load, mut held) = self.sums(part);
        loop {
            let mut moved = false;
            for k in 0..part.len() {
                let p = part[k];
                let now = self.at(k, p, part);
                if now.1 == 0 {
                    continue;
                }
                let near: BTreeSet<usize> = self.adj[k].keys().map(|&j| part[j]).filter(|&q| q != p).collect();
                let best = near
                    .into_iter()
                    .filter(|&q| self.within(load[q] + self.compute[k], q) && self.within(load[p] - self.compute[k], p) && held[q] + self.memory[k] <= self.room[q])
                    .map(|q| (self.at(k, q, part), q))
                    .min();
                if let Some((then, q)) = best.filter(|(then, _)| *then < now) {
                    debug_assert!(then < now);
                    part[k] = q;
                    load[p] -= self.compute[k];
                    load[q] += self.compute[k];
                    held[p] -= self.memory[k];
                    held[q] += self.memory[k];
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
    }
}

/// The structural check of a division, by its dependencies: every edge is computed by one worker; a small model
/// computes edges into its own vertices, and reads vertices that are its own or of a part an interface (`pairs`) joins
/// it to; the global model reads and adds to the `representatives` (sorted) only. What breaks this, or `None`.
pub fn wiring(p: &Program, division: &Division, part_of_place: &[usize], pairs: &[(usize, usize)], representatives: &[usize]) -> Option<String> {
    let first = first_places(p);
    let linked: BTreeSet<(usize, usize)> = pairs.iter().flat_map(|&(a, b)| [(a, b), (b, a)]).collect();
    // the worker of every edge: a part, or the number of parts for the global model
    let parts = division.parts.len();
    let mut worker: BTreeMap<usize, Vec<Option<usize>>> = p.edge_spaces().into_iter().map(|s| (s, vec![None; p.spaces[s].rows])).collect();
    for (w, share) in division.parts.iter().chain(&division.global).enumerate() {
        for (&s, of) in &mut worker {
            for &e in &share.rows[s] {
                if of[e as usize].replace(w).is_some() {
                    return Some(format!("edge {e} of set {s} is computed twice"));
                }
            }
        }
    }
    for (s, e, to, from) in edges_of(p, &first) {
        let Some(w) = worker[&s][e as usize] else { return Some(format!("edge {e} of set {s} is computed by no one")) };
        if w == parts {
            if let Some(v) = from.iter().chain([&to]).find(|v| representatives.binary_search(v).is_err()) {
                return Some(format!("the global model reads vertex {v}, which is not a representative one"));
            }
        } else if part_of_place[to] != w {
            return Some(format!("part {w} computes edge {e} of set {s}, which goes into part {}", part_of_place[to]));
        } else if let Some(v) = from.iter().find(|&&v| part_of_place[v] != w && !linked.contains(&(w, part_of_place[v]))) {
            return Some(format!("part {w} reads vertex {v} of part {}, and the plan has no interface between them", part_of_place[*v]));
        }
    }
    None
}

/// Whether `list` is the list of the vertices the edges of space `e` go to.
fn same_list(p: &Program, e: usize, list: &std::sync::Arc<Vec<u32>>) -> bool {
    matches!(&p.spaces[e].kind, Rows::Edges { to, .. } if std::sync::Arc::ptr_eq(to, list))
}

/// What a conversion that keeps the weights says about itself, for its plan.
pub(crate) struct Facts<'a> {
    pub decided: &'a Decided,
    /// What one inference sends, in numbers.
    pub planned: &'a Sent,
    pub part_of_place: &'a [usize],
    pub rounds: u64,
    pub has_global: bool,
    pub representative: Option<Representative>,
    /// Bytes of one number that is sent.
    pub number_bytes: u64,
}

/// Fills in a plan made by the split what the conversion exchanges: the interfaces, the global model, the traffic and the
/// parts. Returns whether everything between small models passes an interface between neighbours.
pub(crate) fn fill(plan: &mut PartitionPlan, facts: &Facts<'_>, supply: &Supply, device_of_part: &[String], rate_hz: Rational) -> SplitResult<bool> {
    let parts = device_of_part.len();
    let bytes_of = facts.number_bytes;
    let unmapped = || SplitError::bad_input("parts", "a part's device is not in the device map");
    let device = |id: &str| supply.devices.iter().position(|d| d.id == id).ok_or_else(unmapped);
    let part_devices: Vec<usize> = device_of_part.iter().map(|d| device(d)).collect::<SplitResult<_>>()?;
    let mut load: Vec<Rational> = vec![Rational::ZERO; supply.networks.len()];
    let mut rows: Vec<(Rational, Rational)> = vec![(Rational::ZERO, Rational::ZERO); supply.networks.len()];
    let per_second = |bytes: u64| Rational::from_int(bytes).checked_mul(rate_hz).unwrap_or(Rational::ZERO);
    let plus = |a: &mut Rational, b: Rational| *a = a.checked_add(b).unwrap_or(*a);
    let sent = |from: usize, to: usize| bytes_of * facts.planned.between.get(&(from, to)).copied().unwrap_or(0);
    // the interfaces: the neighbours that exchange values
    let template = plan.interfaces.first().cloned();
    let mut interfaces = Vec::new();
    for pair in &facts.decided.parts {
        let (to_b, to_a) = (sent(pair.a, pair.b), sent(pair.b, pair.a));
        if to_a + to_b == 0 {
            continue;
        }
        let Some(mut i) = plan.interfaces.iter().find(|i| (i.a, i.b) == (pair.a, pair.b)).or(template.as_ref()).cloned() else {
            return Err(SplitError::plan_invalid("REQ-SN-5", "interfaces", "two parts exchange values and the split has no interface"));
        };
        let same = device_of_part[pair.a] == device_of_part[pair.b];
        i.id = interfaces.len();
        (i.a, i.b) = (pair.a, pair.b);
        (i.kind, i.owner, i.if_reversed) = (Kind::Info, None, None);
        i.variables = pair.a_to_b.len().max(pair.b_to_a.len()) as u64;
        i.bytes = to_a.max(to_b);
        i.rate_hz = rate_hz;
        i.link = if same { vec![device_of_part[pair.a].clone()] } else { vec![device_of_part[pair.a].clone(), device_of_part[pair.b].clone()] };
        i.networks = pair.network.iter().cloned().collect();
        (i.exchange.bytes_a_to_b, i.exchange.bytes_b_to_a) = (to_b, to_a);
        i.exchange.direction = match (to_b > 0, to_a > 0) {
            (true, false) => crate::plan::Flow::AToB,
            (false, true) => crate::plan::Flow::BToA,
            _ => crate::plan::Flow::Both,
        };
        let network = pair.network.as_ref().and_then(|id| supply.networks.iter().position(|x| &x.id == id));
        i.transfer_s = network.map_or(Rational::ZERO, |k| Rational::new(u128::from(to_a + to_b) * 8, u128::from(supply.networks[k].capacity_bps.max(1))).unwrap_or(Rational::ZERO));
        if let Some(k) = network {
            plus(&mut load[k], per_second(8 * (to_a + to_b)));
            plus(&mut rows[k].0, per_second(to_a + to_b));
        }
        interfaces.push(i);
    }
    // the reasons recorded per interface follow the interfaces to their new numbers
    plan.decisions = crate::plan::follow_interfaces(&plan.decisions, &plan.interfaces, &interfaces, bytes_of);
    let covered = facts.planned.between.keys().all(|&(a, b)| interfaces.iter().any(|i| (i.a, i.b) == (a.min(b), a.max(b))));
    plan.interfaces = interfaces;
    plan.part_order.clear();
    plan.rounds = facts.rounds;
    // the global model
    // what goes over a network: the part on the global model's device exchanges with it on the device
    let (mut up_sent, mut down_sent) = (bytes_of * facts.planned.summaries.values().sum::<u64>(), bytes_of * facts.planned.corrections.values().sum::<u64>());
    plan.global = None;
    if facts.has_global {
        let one = |m: &BTreeMap<usize, u64>| m.values().max().copied().unwrap_or(0);
        let (most_up, most_down) = (one(&facts.planned.summaries), one(&facts.planned.corrections));
        let d = super::global_device(supply, &part_devices, bytes_of * (most_up + most_down), None, None)?;
        let mut links = Vec::with_capacity(parts);
        for (k, &p) in part_devices.iter().enumerate() {
            if p == d {
                links.push(vec![supply.devices[d].id.clone()]);
                up_sent -= bytes_of * facts.planned.summaries.get(&k).copied().unwrap_or(0);
                down_sent -= bytes_of * facts.planned.corrections.get(&k).copied().unwrap_or(0);
                continue;
            }
            let path = supply.paths[p][d].as_ref().ok_or_else(|| SplitError::global_without_coarse("places"))?;
            links.push(path.devices.iter().map(|&x| supply.devices[x].id.clone()).collect());
            let bytes = bytes_of * (facts.planned.summaries.get(&k).copied().unwrap_or(0) + facts.planned.corrections.get(&k).copied().unwrap_or(0));
            for &net in &path.networks {
                plus(&mut load[net], per_second(8 * bytes));
                plus(&mut rows[net].1, per_second(bytes));
            }
        }
        plan.global = Some(PlanGlobal {
            kind: "global_model".to_string(),
            device: supply.devices[d].id.clone(),
            fields: vec![0],
            summary_per_part: most_up,
            summary_dimension: facts.planned.summaries.values().sum(),
            correction_per_part: most_down,
            period_steps: 1,
            per_step: "each_inference".to_string(),
            bytes_per_part: bytes_of * most_up.max(most_down),
            links,
            units: Vec::new(),
            artifact: Some(FILE.to_string()),
            artifact_sha256: None,
            form: None,
            representative: facts.representative,
            replica: None,
            pieces: Vec::new(),
        });
    }
    plan.networks = supply
        .networks
        .iter()
        .zip(&load)
        .map(|(net, l)| PlanNetwork { id: net.id.clone(), load_bps: l.num().div_ceil(l.den()).min(u128::from(u64::MAX)) as u64, capacity_bps: net.capacity_bps })
        .collect();
    for ((_, row), (interface, summary)) in plan.traffic.networks.iter_mut().zip(&rows) {
        (row.interface, row.summary) = (*interface, *summary);
    }
    for (net, (_, row)) in plan.networks.iter_mut().zip(&plan.traffic.networks).filter(|(_, (_, row))| row.sensor_input.is_some()) {
        net.load_bps = row.load_bps().unwrap_or(net.load_bps);
    }
    let between = bytes_of * facts.planned.between.values().sum::<u64>();
    (plan.traffic.total.interface, plan.traffic.total.summary) = (per_second(between), per_second(up_sent + down_sent));
    plan.traffic.per_inference = Some(PerInference { interface: between, summary: up_sent, correction: down_sent });
    // the parts, by their places
    for part in &mut plan.parts {
        let own: Vec<u64> = facts.part_of_place.iter().enumerate().filter(|(_, &q)| q == part.id).map(|(i, _)| i as u64).collect();
        part.units.clear();
        for i in own {
            match part.units.last_mut() {
                Some(r) if r.1 + 1 == i => r.1 = i,
                _ => part.units.push((i, i)),
            }
        }
    }
    Ok(covered)
}

/// Finds the four conditions of a filled plan and writes them and the kind into it. `covered`: from [`fill`]; `wired`: no worker
/// reads more than it may.
pub(crate) fn conditions(plan: &mut PartitionPlan, resource: &Resource, device_of_part: &[String], covered: bool, wired: bool) -> (Conditions, PlanKind) {
    // the conditions, each as it was found
    let graph = resource.graph();
    let real = |id: &str| graph.device(id).is_some();
    let links_real = plan.interfaces.iter().all(|i| match i.link.as_slice() {
        [_] => true,
        [a, b] => match (graph.device(a), graph.device(b)) {
            (Some(x), Some(y)) => graph.direct(x, y).is_some_and(|k| i.networks == [graph.networks[k].id.clone()]),
            _ => false,
        },
        _ => false,
    });
    let c = Conditions {
        device_mapping: device_of_part.iter().all(|d| real(d)) && links_real && plan.global.as_ref().is_none_or(|g| real(&g.device) && g.links.iter().all(|l| !l.is_empty())),
        matching: true,
        // every value that goes from one small model to another passes an interface between neighbours, and no edge
        // reads more than its worker may
        neighbor_only: covered && wired,
        global_model: plan.global.is_some() && wired,
    };
    let kind = PlanKind::of(&c, true, plan.global.is_some());
    plan.kind = kind.name().to_string();
    plan.structure_native = crate::plan::StructureNative { device_mapping: c.device_mapping, matching: c.matching, neighbor_only: c.neighbor_only, global_model: c.global_model };
    (c, kind)
}

impl Made {
    fn fill_plan(&mut self, program: &Program, resource: &Resource, supply: &Supply, device_of_part: &[String], global_edges: u64, settings: &Settings) -> SplitResult<()> {
        let plan = &mut self.plan;
        let facts = Facts {
            decided: &self.decided,
            planned: &self.planned,
            part_of_place: &self.part_of_place,
            rounds: program.rounds() as u64,
            has_global: self.division.global.is_some(),
            representative: Some(Representative { vertices: self.representatives.len() as u64, edges: global_edges }),
            number_bytes: self.division.sending.number_bytes(),
        };
        let covered = fill(plan, &facts, supply, device_of_part, settings.rate_hz)?;
        plan.guarantees.equivalence_reference = None;
        let sending = self.division.sending;
        for s in &self.division.solved {
            plan.parts[s.part].solver = "hybrid".to_string();
            plan.parts[s.part].strip = Some(strip::of_plan(program, &self.division, s)?);
        }
        if sending.is_full() && self.division.solved.is_empty() {
            plan.guarantees.equivalence = "tolerance".to_string();
            plan.guarantees.equivalence_tolerance = Rational::parse("0.0001");
            plan.guarantees.conversion = Some("inherit".to_string());
            plan.guarantees.sums = Some("f64".to_string());
        } else {
            // another result than the original's: how far, is measured on data ([`convert_file`])
            plan.guarantees.equivalence = "task_metric".to_string();
            plan.guarantees.equivalence_tolerance = None;
            plan.round_exchange = (!sending.is_full()).then(|| crate::plan::RoundExchange { neighbors_every: sending.neighbors, global_every: sending.global, numbers: if sending.half { "f16" } else { "f32" }.to_string() });
        }
        self.artifacts.extend(strip::artifacts(&settings.replaced));
        // the files
        let list = |r: &[u32]| ranges(&r.iter().map(|&e| e as usize).collect::<Vec<_>>());
        let edges = |share: &Share| J::Arr(program.edge_spaces().iter().map(|&s| list(&share.rows[s])).collect());
        let mut members = vec![
            ("vertices", J::Arr(program.vertex_spaces().iter().map(|&s| J::Num(program.spaces[s].rows as u128)).collect())),
            ("edges", J::Arr(program.edge_spaces().iter().map(|&s| J::Num(program.spaces[s].rows as u128)).collect())),
            ("coarse", J::Num(self.coarse as u128)),
            ("representatives", ranges(&self.representatives)),
            ("model_sha256", J::Arr(program.files.iter().map(|(name, sha)| J::Arr(vec![J::Str(name.clone()), J::Str(sha.clone())])).collect())),
            ("global_edges", self.division.global.as_ref().map_or(J::Null, &edges)),
        ];
        if let Some(r) = &plan.round_exchange {
            members.push(("round_exchange", J::Arr(vec![J::Num(u128::from(r.neighbors_every)), J::Num(u128::from(r.global_every)), J::Str(r.numbers.clone())])));
        }
        let mut text = J::Obj(members).text();
        text.push('\n');
        if let Some(g) = &mut plan.global {
            g.artifact_sha256 = Some(sha256_hex(text.as_bytes()));
        }
        self.artifacts.push((FILE.to_string(), text));
        for (part, share) in plan.parts.iter_mut().zip(&self.division.parts) {
            let mut members = vec![
                ("part", J::Num(part.id as u128)),
                ("device", J::Str(part.device.clone())),
                ("solver", J::Str(part.solver.clone())),
                ("format", J::Str("f32".to_string())),
                ("vertices", J::Arr(program.vertex_spaces().iter().map(|&s| list(&share.rows[s])).collect())),
                ("edges", J::Arr(program.edge_spaces().iter().map(|&s| J::Num(share.rows[s].len() as u128)).collect())),
                ("model", J::Str("model.onnx".to_string())),
            ];
            if let Some(r) = settings.replaced.iter().find(|r| r.part == part.id) {
                members.push(("step_sha256", J::Str(sha256_hex(r.problem.as_bytes()))));
                members.push(("values_sha256", J::Str(sha256_hex(r.values.as_bytes()))));
            }
            let mut text = J::Obj(members).text();
            text.push('\n');
            let path = format!("parts/part-{:04}.json", part.id);
            part.artifact = Some(path.clone());
            part.artifact_sha256 = Some(sha256_hex(text.as_bytes()));
            self.artifacts.push((path, text));
        }
        // no edge reads more than its worker may
        let pairs: Vec<(usize, usize)> = plan.interfaces.iter().map(|i| (i.a, i.b)).collect();
        let wired = wiring(program, &self.division, &self.part_of_place, &pairs, &self.representatives).is_none();
        (self.conditions, self.kind) = conditions(plan, resource, device_of_part, covered, wired);
        Ok(())
    }
}

impl Inherited {
    /// Runs the converted model: one thread per small model and one for the global model.
    pub fn run(&self, inputs: &[Block], options: Options) -> SplitResult<(Vec<Block>, Sent)> {
        rows::run(&self.program, &self.division, inputs, options)
    }
}

/// The largest `|got − expected| / (1 + |expected|)`; infinite when one of the two is not a number.
pub fn worst_difference(got: &[Block], expected: &[Block]) -> f64 {
    let mut worst = 0.0f64;
    for (g, e) in got.iter().zip(expected) {
        for (&g, &e) in g.data.iter().zip(&e.data) {
            let d = (f64::from(g) - f64::from(e)).abs() / (1.0 + f64::from(e).abs());
            worst = if d.is_nan() { if g.to_bits() == e.to_bits() { worst } else { f64::INFINITY } } else { worst.max(d) };
        }
    }
    worst
}

/// Reads the ONNX file at `path`, converts it and writes the output directory: `Ok(None)` when the model is not
/// message passing and `required` is not set. `check` is asked once the model is known to be one. The model file and its weights are copied unchanged.
/// `data`: samples of the input, with the right outputs or without, for the measure of a conversion that sends less than
/// everything ([`Settings::sending`]); `E_BAD_INPUT` when only one of the two is given.
#[allow(clippy::too_many_arguments)]
pub fn convert_file(path: &Path, positions: Option<&Places>, devices: &DeviceMapInput, settings: &Settings, data: Option<&Path>, required: bool, check: &dyn Fn() -> SplitResult<()>, out: &Path) -> SplitResult<Option<Inherited>> {
    let program = match Program::from_onnx(path) {
        Ok(p) => p,
        Err(e) if !required && e.code == crate::error::ErrorCode::ModeUnsupported => return Ok(None),
        Err(e) => return Err(e),
    };
    check()?;
    match (settings.sending.is_full(), data) {
        (true, Some(_)) => return Err(SplitError::bad_input("--data", "it has no effect on a conversion that keeps the weights and sends everything, whose result is the original's; it is for --exchange-every, --global-exchange-every and --exchange-format f16, or for --convert-mode train")),
        (false, None) => return Err(SplitError::bad_input("--data", "with fewer exchanges or 16-bit numbers the result is an approximation, and its measure goes into the plan: give samples of the input (with the right outputs, or without: then the original's are taken)")),
        _ => {}
    }
    let settings = &Settings { reads: positions.map_or(Vec::new(), |p| p.reads.clone()), ..settings.clone() };
    let mut c = convert(program, positions.map_or(&[], |p| &p.pos), devices, settings)?;
    if let Some(data) = data {
        c.plan.guarantees.task_metric = Some(measure(&c, data)?);
    }
    let staged = crate::error::StagedDir::begin(out)?;
    staged.write("plan.json", c.plan.to_json().as_bytes())?;
    for (name, text) in &c.artifacts {
        staged.write(name, text.as_bytes())?;
    }
    staged.write("resource.yaml", c.resource_yaml.as_bytes())?;
    staged.write("device.yaml", devices.yaml.as_bytes())?;
    staged.write("graph.dcg", crate::dcg::to_text(&c.coupling).as_bytes())?;
    super::command::write_settings(&staged, &settings.matcher)?;
    copy_model(path, &staged)?;
    staged.commit_output()?;
    Ok(Some(c))
}

/// Copies a model file, as `model.onnx`, and the files with its weights.
pub(crate) fn copy_model(path: &Path, staged: &crate::error::StagedDir) -> SplitResult<()> {
    let copy = |from: &Path, name: &Path| -> SplitResult<()> {
        let to = staged.path().join(name);
        if let Some(dir) = to.parent() {
            std::fs::create_dir_all(dir).map_err(|e| SplitError::io(dir, &e))?;
        }
        std::fs::copy(from, &to).map(|_| ()).map_err(|e| SplitError::io(from, &e))
    };
    copy(path, Path::new("model.onnx"))?;
    let beside = path.parent().unwrap_or(Path::new("."));
    for name in crate::opgraph::OpGraph::external_files_of(path)? {
        copy(&beside.join(&name), Path::new(&name))?;
    }
    Ok(())
}

/// What `dyne partition` prints for this conversion.
pub fn summary(dir: &Path, c: &Inherited) -> String {
    let g = c.plan.global.as_ref();
    let mut text = format!(
        "{}: kind {}, {} small models, {} neighbour pairs, global model: {}\n",
        dir.display(),
        c.kind.name(),
        c.plan.parts.len(),
        c.plan.interfaces.len(),
        g.map_or("none".to_string(), |g| format!("on {}, {} edges between {} vertices", g.device, g.representative.map_or(0, |r| r.edges), c.representatives.len()))
    );
    text += &super::command::computes_in("f32", false);
    text += &format!("weights inherited, nothing trained; {} rounds; ", c.program.rounds());
    text += &match (&c.plan.round_exchange, &c.plan.guarantees.task_metric) {
        (Some(r), m) => {
            let measure = m.as_ref().map_or(String::new(), |m| m.groups.iter().fold(format!(": {} = {} on the given data", m.metric, m.value), |s, (output, value)| s + &format!(", {output}: {value}")));
            format!("on the mesh neighbours exchange every {} and the global model every {} rounds, numbers sent in {}\nan approximation{measure}\n", r.neighbors_every, r.global_every, r.numbers)
        }
        _ => format!("to agree with the original within {TOLERANCE:e} (1 + |expected|)\n"),
    };
    if let Some(t) = c.plan.traffic.per_inference {
        text += &format!("bytes per inference: {} between small models, {} summaries, {} corrections\n", t.interface, t.summary, t.correction);
    }
    text += &c.plan.traffic.sensor_input_line();
    for p in &c.plan.parts {
        let units: u64 = p.units.iter().map(|(a, b)| b - a + 1).sum();
        text += &format!("part {} on {}: {units} places\n", p.id, p.device);
    }
    text
}

/// Whether `dir` holds the output of this conversion.
pub fn is_inherited(dir: &Path) -> bool {
    dir.join(FILE).is_file()
}

/// Reads the division back from an output directory: the plan, the model and who computes what.
pub fn read_dir(dir: &Path) -> SplitResult<(PartitionPlan, Program, Division)> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let plan = PartitionPlan::from_json(&read("plan.json")?)?;
    let text = read(FILE)?;
    if let Some(g) = &plan.global {
        if g.artifact_sha256.as_deref() != Some(sha256_hex(text.as_bytes()).as_str()) {
            return Err(SplitError::plan_invalid("REQ-SN-5", FILE, "the file is not the one the plan was written with (its SHA-256 differs)"));
        }
    }
    let v = crate::json::parse(&text).map_err(|e| SplitError::bad_input(FILE, format!("{e:?}")))?;
    let p = Program::from_onnx(&dir.join("model.onnx"))?;
    let first = first_places(&p);
    let n = p.vertex_spaces().iter().map(|&s| p.spaces[s].rows).sum();
    let part_of_place = plan.part_of_units(n)?;
    let empty = || Share { rows: vec![Vec::new(); p.spaces.len()] };
    let mut division = Division { parts: vec![empty(); plan.parts.len()], global: None, sending: sending_of(&v)?, solved: Vec::new() };
    let bad = || SplitError::bad_input(FILE, "\"global_edges\" does not fit the model");
    let global = v.get("global_edges").ok_or_else(bad)?;
    if let Some(sets) = global.as_arr() {
        let mut share = empty();
        if sets.len() != p.edge_spaces().len() {
            return Err(bad());
        }
        for (&s, set) in p.edge_spaces().iter().zip(sets) {
            for r in set.as_arr().ok_or_else(bad)? {
                let [a, b] = r.as_arr().unwrap_or(&[]) else { return Err(bad()) };
                let (Some(a), Some(b)) = (Value::as_u64(a), Value::as_u64(b)) else { return Err(bad()) };
                if a > b || b >= p.spaces[s].rows as u64 || share.rows[s].last().is_some_and(|&l| u64::from(l) >= a) {
                    return Err(bad());
                }
                share.rows[s].extend(a as u32..=b as u32);
            }
        }
        division.global = Some(share);
    }
    for (&s, &f) in &first {
        for r in 0..p.spaces[s].rows {
            division.parts[part_of_place[f + r]].rows[s].push(r as u32);
        }
    }
    for s in p.edge_spaces() {
        let Rows::Edges { into, to, .. } = &p.spaces[s].kind else { unreachable!("an edge space") };
        for (e, &r) in to.iter().enumerate() {
            if !division.global.as_ref().is_some_and(|g| g.rows[s].binary_search(&(e as u32)).is_ok()) {
                division.parts[part_of_place[first[into] + r as usize]].rows[s].push(e as u32);
            }
        }
    }
    let recorded = v.get("model_sha256").and_then(Value::as_arr).ok_or_else(|| SplitError::bad_input(FILE, "\"model_sha256\" is missing"))?;
    let has = |name: &str, sha: &str| recorded.iter().filter_map(|r| r.as_arr()).any(|r| r.iter().map(Value::as_str).eq([Some(name), Some(sha)]));
    if let Some((name, _)) = p.files.iter().find(|(name, sha)| !has(name, sha)) {
        return Err(SplitError::plan_invalid("REQ-SN-5", name, "the model's file is not the one that was converted (its SHA-256 differs)"));
    }
    let named = v.get("representatives").and_then(Value::as_arr).ok_or_else(bad)?;
    let representatives: Vec<usize> = named.iter().filter_map(|r| r.as_arr()).filter_map(|r| Some(r.first()?.as_u64()? as usize..=r.get(1)?.as_u64()? as usize)).flatten().collect();
    let pairs: Vec<(usize, usize)> = plan.interfaces.iter().map(|i| (i.a, i.b)).collect();
    if let Some(what) = wiring(&p, &division, &part_of_place, &pairs, &representatives) {
        return Err(SplitError::plan_invalid("REQ-SN-1", FILE, what));
    }
    let replaced = strip::read(dir)?;
    if !replaced.is_empty() {
        let positions: Vec<[f64; 3]> = crate::dcg::read_file(&dir.join("graph.dcg"))?.units().iter().filter_map(|u| u.pos).collect();
        for r in &replaced {
            let hash = plan.parts.get(r.part).and_then(|p| p.artifact_sha256.clone());
            let text = read(&format!("parts/part-{:04}.json", r.part))?;
            let own = crate::json::parse(&text).ok();
            let says = |key: &str, of: &str| own.as_ref().and_then(|v| v.get(key)).and_then(Value::as_str) == Some(sha256_hex(of.as_bytes()).as_str());
            if hash != Some(sha256_hex(text.as_bytes())) || !says("step_sha256", &r.problem) || !says("values_sha256", &r.values) {
                return Err(SplitError::plan_invalid("REQ-HY-1", strip::FILE, format!("the solver of part {} is not the one the plan was written with", r.part)));
            }
            let made = strip::solved(&p, &division, &positions, r, &|a, b| pairs.contains(&(a, b)))?;
            division.solved.push(made);
        }
    }
    if plan.parts.iter().filter(|p| p.strip.is_some()).count() != division.solved.len() {
        return Err(SplitError::plan_invalid("REQ-HY-1", strip::FILE, "the plan names other parts with a solver"));
    }
    Ok((plan, p, division))
}

/// A conversion whose places can go to other devices while it runs: the weights are the original's, which every device has.
pub(crate) struct Moving {
    pub program: Program,
    /// Uses of the model per second.
    pub rate_hz: Rational,
    ground: Ground,
    settings: Settings,
    plan: PartitionPlan,
}

impl Moving {
    pub fn from_dir(dir: &Path, matcher: crate::matching::Settings) -> SplitResult<Moving> {
        let plan = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("plan.json")).map_err(|e| SplitError::io(&dir.join("plan.json"), &e))?)?;
        let (program, _, ground, settings) = made_with(dir, &plan, matcher, &[])?;
        Ok(Moving { program, rate_hz: settings.rate_hz, ground, settings, plan })
    }

    /// The split for the devices as they are observed, who computes what in it, and the devices. For those the plan of the directory was made for
    /// (`home`) it is that plan; else the conversion from the start for the devices that are left.
    pub fn split(&self, devices: &DeviceMapInput, home: bool) -> SplitResult<(crate::plan::Partitioned, Division, Resource)> {
        let made = if home {
            let device_of_part: Vec<String> = self.plan.parts.iter().map(|p| p.device.clone()).collect();
            let mut made = finish(&self.program, &self.ground, &self.plan.part_of_units(self.ground.units.len())?, &device_of_part, devices, &self.settings)?;
            made.plan = self.plan.clone();
            made
        } else {
            match search(&self.program, &self.ground, devices, &self.settings) {
                // (the devices that are left all talk to each other, and no vertices were named coarse: nothing is left for a global model)
                // (if something is, what is missing is the device)
                Err(e) if e.code == crate::error::ErrorCode::GlobalWithoutCoarse => {
                    search(&self.program, &self.ground, devices, &Settings { global: GlobalSetting::Forbid, ..self.settings.clone() }).map_err(|_| e)?
                }
                made => made?,
            }
        };
        let Made { plan, division, resource, mut part, .. } = made;
        part.plan = plan;
        Ok((part, division, resource))
    }

    /// The shape of input `k`, all its rows first.
    pub fn shape(&self, k: usize) -> Vec<usize> {
        let (space, row) = self.program.shape_of(k);
        core::iter::once(self.program.spaces[space].rows).chain(row.iter().copied()).collect()
    }

    /// Numbers for every input, from the seed.
    pub fn drawn(&self, seed: u64) -> Vec<Block> {
        let mut rng = crate::sn::data::Rng(seed);
        (0..self.program.inputs).map(|k| Block { data: (0..self.shape(k).iter().product()).map(|_| rng.symmetric() as f32).collect(), dims: self.shape(k) }).collect()
    }
}

/// `dyne run out/` for this conversion. With `verify_single` the result is compared with the original model on one
/// device (the same formulas, all rows in one worker) within [`TOLERANCE`].
pub fn run_dir(dir: &Path, settings: &RunSettings) -> SplitResult<RunReport> {
    match super::roles::form_of(dir).as_deref() {
        Some("attention") => return super::tokens::run_dir(dir, settings),
        Some("roles") => return super::roles::run_dir(dir, settings),
        Some("limbs") => return super::limbs::run_dir(dir, settings),
        _ => {}
    }
    let (plan, p, division) = read_dir(dir)?;
    if settings.steps.is_some_and(|s| s != 1) {
        return Err(SplitError::bad_input("--steps", "one inference is run"));
    }
    let shape = |k: usize| {
        let (space, row) = p.shape_of(k);
        let mut dims = vec![p.spaces[space].rows];
        dims.extend(row);
        dims
    };
    // the sets of inputs: those of the folder `--inputs` names (or of the folders in it), or one from the seed
    let sets: Vec<(String, Vec<Block>)> = match &settings.inputs {
        Some(folder) => {
            let mut sets = Vec::new();
            for (name, tensors) in crate::model_inputs::input_sets(folder, p.inputs)? {
                let mut blocks = Vec::with_capacity(tensors.len());
                for (k, t) in tensors.into_iter().enumerate() {
                    if t.dims != shape(k) {
                        return Err(SplitError::bad_input("--inputs", format!("input {k} of {name:?} has the shape {:?}; the model reads {:?}", t.dims, shape(k))));
                    }
                    blocks.push(Block { dims: t.dims, data: t.data.iter().map(|&v| v as f32).collect() });
                }
                sets.push((name, blocks));
            }
            sets
        }
        None => {
            let mut rng = crate::sn::data::Rng(settings.input_seed);
            vec![(String::new(), (0..p.inputs).map(|k| Block { data: (0..shape(k).iter().product()).map(|_| rng.symmetric() as f32).collect(), dims: shape(k) }).collect())]
        }
    };
    let mut values: Vec<f64> = Vec::new();
    let mut sent = Sent::default();
    let (mut worst, mut clipped) = (0.0f64, 0);
    // with solvers in place of parts: whether the other parts give what they give without them
    let network = Division { solved: Vec::new(), ..division.clone() };
    let mut others_same = true;
    for (name, inputs) in &sets {
        let (outputs, counted) = rows::run(&p, &division, inputs, Options::default())?;
        clipped += counted.clipped;
        sent = counted;
        if let Some(folder) = &settings.outputs {
            for (k, o) in outputs.iter().enumerate() {
                let t = crate::onnx_run::Tensor::new(crate::onnx_run::Dtype::F32, o.dims.clone(), o.data.iter().map(|&v| v.into()).collect())?;
                crate::error::write_file_atomic(folder.join(name).join(format!("output_{k}.pb")), &t.to_bytes())?;
            }
        }
        if settings.verify_single {
            worst = worst.max(worst_difference(&outputs, &rows::run(&p, &Division::single(&p), inputs, Options::default())?.0));
            if let Some(first) = division.solved.first() {
                let without = rows::run(&p, &network, inputs, Options::default())?.0;
                let solved: BTreeSet<u32> = division.solved.iter().flat_map(|s| division.parts[s.part].rows[first.space].iter().copied()).collect();
                for (a, b) in outputs.iter().zip(&without) {
                    let width = a.data.len() / a.dims[0].max(1);
                    others_same &= (0..a.dims[0]).filter(|&r| !solved.contains(&(r as u32))).all(|r| (r * width..(r + 1) * width).all(|k| a.data[k].to_bits() == b.data[k].to_bits()));
                }
            }
        }
        values.extend(outputs.iter().flat_map(|o| o.data.iter().map(|&v| f64::from(v))));
    }
    let count = sets.len() as u64;
    let size = division.sending.number_bytes();
    let mut text = format!("converted model ({}), weights inherited: {} small models, {} rounds, {count} inferences\n", plan.kind, division.parts.len(), p.rounds());
    let mut measured = Vec::new();
    for (&(from, to), &numbers) in &sent.between {
        let id = plan.interfaces.iter().find(|i| (i.a, i.b) == (from.min(to), from.max(to))).map_or(usize::MAX, |i| i.id);
        measured.push((id, from, to, size * numbers, count));
        text += &format!("part {from} to part {to}: {} bytes per inference\n", size * numbers);
    }
    if let Some(g) = &plan.global {
        // what goes over a network, as the plan and the statistics count it
        let away = |m: &BTreeMap<usize, u64>| size * m.iter().filter(|(&p, _)| plan.parts[p].device != g.device).map(|(_, v)| v).sum::<u64>();
        text += &format!("global model on {}: {} bytes of summaries, {} bytes of corrections per inference from and to other devices\n", g.device, away(&sent.summaries), away(&sent.corrections));
    }
    for (k, (space, numbers)) in p.edge_spaces().iter().filter_map(|s| Some((s, sent.by_edges.get(s)?))).enumerate() {
        text += &format!("of the bytes between small models, for the edges of set {k} ({} edges): {}\n", p.spaces[*space].rows, size * numbers);
    }
    if division.sending.half {
        text += &format!("numbers beyond the range of 16 bits, sent as the largest one: {clipped} in all inferences\n");
    }
    let mut equal = None;
    if settings.verify_single {
        text += &format!("against the original model on one device: largest |got - expected| / (1 + |expected|) = {worst:e}");
        text += &if !division.solved.is_empty() {
            equal = Some(others_same);
            let parts: Vec<String> = division.solved.iter().map(|s| s.part.to_string()).collect();
            format!(" (an approximation: a solver gives the outputs of part {})\nthe other parts bit for bit as without the solver: {}\n", parts.join(", "), if others_same { "yes" } else { "no" })
        } else if division.sending.is_full() {
            equal = Some(worst <= TOLERANCE);
            format!(", within {TOLERANCE:e}: {}\n", if worst <= TOLERANCE { "yes" } else { "no" })
        } else {
            " (an approximation: not everything is sent)\n".to_string()
        };
    }
    let values_sha256 = sha256_hex(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    // every inference sends the same; one is a step
    let of = |m: &BTreeMap<usize, u64>, p: usize| u128::from(m.get(&p).copied().unwrap_or(0));
    let with_global: Vec<(usize, u128)> = (0..plan.parts.len()).map(|p| (p, u128::from(size) * u128::from(count) * (of(&sent.summaries, p) + of(&sent.corrections, p)))).collect();
    let traffic = Some(super::run::counted_traffic(dir, &plan, &measured, &with_global, count)?);
    Ok(RunReport { values, values_sha256, steps: count, measured, equal_to_single: equal, text, traffic, ..RunReport::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square grid with diagonals, one quarter per device, and the four devices in a row: the quarters of the
    /// first and the last touch along a side, and no single move helps.
    #[test]
    fn a_search_that_takes_moves_for_the_worse_parts_devices_that_do_not_talk() {
        const SIDE: usize = 12;
        let mut adj = vec![BTreeMap::new(); SIDE * SIDE];
        for a in 0..SIDE * SIDE {
            for b in 0..SIDE * SIDE {
                if a != b && (a / SIDE).abs_diff(b / SIDE) <= 1 && (a % SIDE).abs_diff(b % SIDE) <= 1 {
                    adj[a].insert(b, 1);
                }
            }
        }
        let start: Vec<usize> = (0..SIDE * SIDE).map(|v| [[0, 1], [3, 2]][v / SIDE / (SIDE / 2)][v % SIDE / (SIDE / 2)]).collect();
        let talk: Vec<Vec<bool>> = (0..4usize).map(|p| (0..4).map(|q| p.abs_diff(q) <= 1).collect()).collect();
        let one = vec![1; SIDE * SIDE];
        let first = [36; 4];
        let shift = Shift { adj: &adj, compute: &one, memory: &one, talk: &talk, room: &[40; 4], first: &first, tolerance: (1, 6) };
        let mut greedy = start.clone();
        shift.run(&mut greedy);
        assert!(shift.cost(&greedy).0 > 0);
        let found: Vec<Vec<usize>> = (0..SEARCHES)
            .map(|seed| {
                let mut part = greedy.clone();
                shift.wander(&mut part, seed);
                part
            })
            .collect();
        assert!(found.iter().any(|p| shift.cost(p).0 == 0));
        for part in &found {
            // the tolerance allows 42, the memory only 40
            assert!((0..4).all(|p| (30..=40).contains(&part.iter().filter(|&&q| q == p).count())));
        }
        let mut again = greedy;
        shift.wander(&mut again, 0);
        assert_eq!(again, found[0]);
    }
}
