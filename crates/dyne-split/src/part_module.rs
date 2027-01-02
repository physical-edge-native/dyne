//! A part of a plan as a WebAssembly module of its own: the artifact for a microcontroller, and for a device that
//! computes in fixed point (issue #561; requirements REQ-MAP-3 and REQ-DET-2 of the maintainer's instructions).
//!
//! The solver is `split-actor` (no `std`, static memory), the same for every part. What a part computes is its
//! configuration: the pairs a host passes to `dyne_cfg`, and its links. [`part_modules`] puts the two in one file
//! per part: the solver's module with one more custom section, named [`SECTION`], that holds the configuration as
//! JSON. WebAssembly runtimes skip custom sections they do not know, so the file runs wherever the solver runs; each
//! part has its own file and its own SHA-256, and the same plan gives the same bytes.
//!
//! The step is the heat step of [`crate::fixed_run::MixedDiffusion`] in the number format of each part's
//! device, fixed point or `f64`; [`run_part_modules`] runs the files on simulated boards ([`crate::boards_sim`])
//! and gives that model's bits. The solver's bytes come from the caller: they are built from `crates/split-actor`
//! (`cargo build --release --target wasm32-unknown-unknown`).
//!
//! A plan whose parts all compute in `f64`, or all in `f32`, has [`flux_part_modules`] instead: the built-in heat,
//! wave and vibration solvers ([`crate::builtin_run`]) in their own order of operations and in that format, so the
//! parts give the bits of the run on one device (REQ-MAP-3 asks this of an `f64` microcontroller). Transport by a
//! constant flow, diffusion with a coefficient per axis, the fourth-order equation and a field that drives another one have them too, with the bits of [`crate::solvers::GridSolver`]. A plan that mixes
//! `f32` with another format has no modules. In a plan with a part in fixed point
//! every part computes the flux of a cut face in the coarser of the two sides' formats, so both sides get the same
//! one ([`crate::fixed_run::face_format`]); each module is told its neighbours' formats.
//!
//! **What is sent.** The parts send values both ways, 8 bytes per unit that the other part reads. A plan for these
//! solvers counts the flux form: values one way and one flux per cut face the other way. Where every unit has at most
//! one cut face to the other part (a straight cut) the two are the same number of bytes. Where a unit has two or
//! more (a corner), the plan counts a flux for each face and the module sends that unit's value once, so the module
//! sends fewer bytes than the plan states, never more. The bits and the conservation of the total are the same: both
//! sides of a cut face compute the same flux from the same two values.
//!
//! **Memory.** The library carries the solver in two builds, for parts of up to 1024 and up to 2048 units, both with
//! a stack of 8 KiB: a module declares one or two pages of 64 KiB, the least that holds its part
//! ([`module_memory`], [`memory_for`]). A solver given by the caller is used as it is.
//!
//! The lattice Boltzmann method in three dimensions has a solver of its own, `crates/lbm-actor`, in three builds of
//! one, two and four pages ([`LBM_SIZES`]). Its parts send values, a border cell's nineteen populations, in messages of
//! eight cells, so one step of the method is several calls of `dyne_step`. In two dimensions ([`LBM_PLANE_SIZES`]) a cell has nine
//! populations, and a message eighteen cells.
//!
//! Limits, the solver's: 2048 units per part, 9 neighbouring parts ([`crate::board::MAX_PART_LINKS`]), 170 values
//! per link and 680 over all of them; uniform coefficients, no
//! solid cells; fixed point for heat only. Heat, wave and vibration with solid cells, and heat with a coefficient per place, have
//! a solver with a list of faces (`crates/face-actor`, issue #675): 1024 units per part, in floating point. `node-esp32` reads the section from the file (issue #573); what a run needs
//! besides it, the steps and the boards' addresses, is a short message ([`crate::part_boards`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::{BTreeMap, BTreeSet};
use std::format;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::board::{configs, pairs, BoardConfig, Floats, Val, MAX_LINKS, MAX_OWN};
use crate::boards_sim::{run_boards_each, BoardsRun};
use crate::builtin_run::Arithmetic;
use crate::error::{Json, SplitError};
use crate::fixed::Q;
use crate::fixed_run::MixedDiffusion;
use crate::json::{parse, Value};
use crate::netrun::NetOptions;
use crate::plan::PartitionPlan;
use crate::problem_file::ProblemFile;
use crate::sha256::sha256_hex;
use crate::{Problem, Split};

/// The name of the custom section with the part's configuration.
pub const SECTION: &str = "dyne.split.part";

/// One part's module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartModule {
    pub part: usize,
    /// Relative to the plan's output directory: `parts/part-0000.wasm`.
    pub path: String,
    pub bytes: Vec<u8>,
    pub sha256: String,
}

fn bad(place: &str, why: impl Into<String>) -> SplitError {
    SplitError::bad_input(place, why)
}

fn leb(mut n: usize, out: &mut Vec<u8>) {
    loop {
        let byte = (n & 0x7F) as u8;
        n >>= 7;
        if n == 0 {
            return out.push(byte);
        }
        out.push(byte | 0x80);
    }
}

fn read_leb(bytes: &[u8], at: &mut usize) -> Option<usize> {
    let mut n = 0usize;
    for shift in (0..35).step_by(7) {
        let b = *bytes.get(*at)?;
        *at += 1;
        n |= ((b & 0x7F) as usize) << shift;
        if b & 0x80 == 0 {
            return Some(n);
        }
    }
    None
}

/// Where the configuration's section starts and its JSON text, if the module has one.
fn find_section(bytes: &[u8]) -> Result<Option<(usize, &[u8])>, SplitError> {
    if !bytes.starts_with(b"\0asm\x01\0\0\0") {
        return Err(bad("module", "not a WebAssembly module (version 1)"));
    }
    let short = || bad("module", "the module ends inside a section");
    let mut at = 8;
    while at < bytes.len() {
        let start = at;
        let id = bytes[at];
        at += 1;
        let size = read_leb(bytes, &mut at).ok_or_else(short)?;
        let end = at.checked_add(size).filter(|&e| e <= bytes.len()).ok_or_else(short)?;
        if id == 0 {
            let len = read_leb(bytes, &mut at).ok_or_else(short)?;
            let name_end = at.checked_add(len).filter(|&e| e <= end).ok_or_else(short)?;
            if &bytes[at..name_end] == SECTION.as_bytes() {
                return Ok(Some((start, &bytes[name_end..end])));
            }
        }
        at = end;
    }
    Ok(None)
}

/// The modules of every part of `model` split by `split` (part by part, in order), from the solver's module
/// `actor`. The units of a part must have one number format.
///
/// `E_BAD_INPUT` when `actor` is not a module of its own; `E_MODE_UNSUPPORTED` when a part is beyond the solver's
/// limits or mixes number formats.
pub fn part_modules(actor: &[u8], model: &MixedDiffusion, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    linear_modules(Solver::Given(actor), model, split)
}

fn linear_modules(actor: Solver<'_>, model: &MixedDiffusion, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    let nd = split.device.iter().copied().max().map_or(0, |m| m + 1);
    let mut first = std::vec![None; nd];
    for (v, &d) in split.device.iter().enumerate().take(model.problem().len()) {
        let format = *first[d].get_or_insert(model.format(v));
        if format != model.format(v) {
            return Err(no(format!("part {d} has units of different number formats")));
        }
    }
    let format = |part: usize| first[part].flatten();
    modules(actor, &model.problem(), split, &|own| model.actor_values(own), &format)
}

/// The modules of every part of the built-in problem `file` (`heat`, `wave` or `vibration`) split by `split`, every
/// part in `f64`: [`run_part_modules`] then gives the bits of [`crate::builtin_run::run_builtin_single`].
///
/// Errors as [`part_modules`], and `E_MODE_UNSUPPORTED` for another equation, and for solid cells or a coefficient per place in an equation other than heat,
/// wave and vibration (a coefficient per place: heat's only).
pub fn flux_part_modules(actor: &[u8], file: &ProblemFile, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    flux_part_modules_in(actor, Arithmetic::F64, file, split)
}

/// [`flux_part_modules`] with every part in `arithmetic`; in `f32` the modules give the bits of
/// [`crate::builtin_run::run_builtin_single_in`]. The solver is told by a model number of its own, so one built
/// before it knew `f32` refuses the configuration.
pub fn flux_part_modules_in(actor: &[u8], arithmetic: Arithmetic, file: &ProblemFile, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    flux_modules(Solver::Given(actor), arithmetic, file, split)
}

fn flux_modules(actor: Solver<'_>, arithmetic: Arithmetic, file: &ProblemFile, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    match file.kind.as_str() {
        "advection_upwind" | "anisotropic_diffusion" | "fourth_order" => return per_axis_modules(actor, arithmetic, file, split),
        "one_way_pair" => return pair_modules(actor, arithmetic, file, split),
        "lbm" => return lbm_modules(actor, arithmetic, file, split),
        _ => {}
    }
    use dyne_wire::abi::split::{CFG_LEAPFROG, CFG_MODEL, MODEL_FLUX, MODEL_FLUX_SINGLE};
    let solver = match arithmetic {
        Arithmetic::F64 => MODEL_FLUX,
        Arithmetic::F32 => MODEL_FLUX_SINGLE,
    };
    let inst = &file.instance;
    if file.kind == "poisson" {
        return Err(no("the parts of a Poisson problem run together with its global component, and the plan names no module of theirs".to_string()));
    }
    if !["heat", "wave", "vibration"].contains(&file.kind.as_str()) {
        return Err(no(format!("the solver \"{}\" is not one of heat, anisotropic_diffusion, fourth_order, one_way_pair, wave, vibration, advection_upwind and lbm", file.kind)));
    }
    if needs_faces(file) {
        return face_modules(actor, arithmetic, file, split);
    }
    crate::template::check_stability(&file.template(), inst, false)?;
    crate::template::whole_steps_only(&file.template(), inst)?;
    let r = crate::builtin_run::coefficient(&file.kind, inst)?;
    let grid = crate::fixed_run::grid_only(inst, file.initial_state()?, r);
    modules(actor, &grid.problem(), split, &|own| {
        let mut values = grid.actor_values(own);
        values[0] = (CFG_MODEL, Val::Int(solver as u64));
        values.insert(1, (CFG_LEAPFROG, Val::Int(u64::from(file.kind != "heat"))));
        values
    }, &|_| None)
}

/// The modules of transport by a constant flow, of diffusion with a coefficient per axis and of the fourth-order equation: the bits of
/// [`crate::solvers::GridSolver`]. What a part reads of a flow comes from upstream only, so on most links values go one way.
fn per_axis_modules(actor: Solver<'_>, arithmetic: Arithmetic, file: &ProblemFile, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    use dyne_wire::abi::split::{CFG_COURANT, CFG_FLOW_NEGATIVE, CFG_MODEL, MODEL_DIFFUSION, MODEL_DIFFUSION_SINGLE, MODEL_FOURTH_ORDER, MODEL_FOURTH_ORDER_SINGLE, MODEL_UPWIND, MODEL_UPWIND_SINGLE};
    if !file.velocity_schedule.entries.is_empty() {
        return changing_flow_modules(actor, arithmetic, file, split);
    }
    // (it refuses what it does not compute: a flow that changes, solid cells, a coefficient per place)
    let solver = crate::solvers::GridSolver::new(file)?;
    let (along, negative) = solver.per_axis().ok_or_else(|| no("the equation has no coefficient per axis".to_string()))?;
    let (wide, single) = match file.kind.as_str() {
        "advection_upwind" => (MODEL_UPWIND, MODEL_UPWIND_SINGLE),
        "fourth_order" => (MODEL_FOURTH_ORDER, MODEL_FOURTH_ORDER_SINGLE),
        _ => (MODEL_DIFFUSION, MODEL_DIFFUSION_SINGLE),
    };
    let model = if arithmetic == Arithmetic::F32 { single } else { wide };
    let grid = crate::fixed_run::grid_only(&file.instance, file.initial_state()?, along[0]);
    let problem = file.graph().map_err(SplitError::from)?.graph.to_problem();
    modules(actor, &problem, split, &|own| {
        let mut values = grid.actor_values(own);
        values[0] = (CFG_MODEL, Val::Int(model as u64));
        for a in 0..3 {
            values.insert(1, (CFG_FLOW_NEGATIVE + a as u32, Val::Int(u64::from(negative[a]))));
            values.insert(1, (CFG_COURANT + a as u32, Val::Float(along[a])));
        }
        values
    }, &|_| None)
}

/// The modules of a field that drives another one: the bits of [`crate::solvers::GridSolver`]. The source's units come first.
fn pair_modules(actor: Solver<'_>, arithmetic: Arithmetic, file: &ProblemFile, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    use dyne_wire::abi::split::{CFG_DRIVE, CFG_MODEL, CFG_SOURCE_EVERY, CFG_SOURCE_R, MODEL_PAIR, MODEL_PAIR_SINGLE};
    let solver = crate::solvers::GridSolver::new(file)?;
    let (r, source_r, every, drive) = solver.pair().ok_or_else(|| no("the equation has no source".to_string()))?;
    let start = file.initial_state()?;
    let grid = crate::fixed_run::grid_only(&file.instance, [&start[..], &start[..]].concat(), r);
    let problem = file.graph().map_err(SplitError::from)?.graph.to_problem();
    modules(actor, &problem, split, &|own| {
        let mut values = grid.actor_values(own);
        values[0] = (CFG_MODEL, Val::Int(u64::from(if arithmetic == Arithmetic::F32 { MODEL_PAIR_SINGLE } else { MODEL_PAIR })));
        values.splice(1..1, [(CFG_SOURCE_R, Val::Float(source_r)), (CFG_SOURCE_EVERY, Val::Int(every)), (CFG_DRIVE, Val::Float(drive))]);
        values
    }, &|_| None)
}

/// The modules of the lattice Boltzmann method (`crates/lbm-actor`): the bits of [`crate::builtin_run`]'s run. A
/// border cell travels as its nineteen populations, as the plan counts, in several messages per step.
/// Transport by a flow that changes during the run (issue #575). Every part knows all velocities of the run. Neighbours exchange in every
/// step what any of them needs, so nothing has to switch when the flow turns.
fn changing_flow_modules(actor: Solver<'_>, arithmetic: Arithmetic, file: &ProblemFile, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    use dyne_wire::abi::split::{CFG_COURANT, CFG_FLOW_FROM, CFG_FLOW_NEGATIVE, CFG_MODEL, FLOWS_MAX, MODEL_UPWIND, MODEL_UPWIND_SINGLE};
    let initial = file.initial_state()?;
    // (a run may have more steps than the file says: all velocities)
    let steps = file.velocity_schedule.entries.last().map_or(0, |e| e.0 + 1);
    let (flows, reads) = crate::flow_run::for_boards(arithmetic, &file.instance, &file.velocity_schedule, &initial, steps)?;
    if flows.len() > FLOWS_MAX {
        return Err(no(format!("the flow has {} velocities during the run, and the solver holds {FLOWS_MAX}", flows.len())));
    }
    let mut problem = file.graph().map_err(SplitError::from)?.graph.to_problem();
    problem.inputs = reads;
    let model = if arithmetic == Arithmetic::F32 { MODEL_UPWIND_SINGLE } else { MODEL_UPWIND };
    let grid = crate::fixed_run::grid_only(&file.instance, initial, 0.0);
    modules(actor, &problem, split, &|own| {
        let mut values = grid.actor_values(own);
        values[0] = (CFG_MODEL, Val::Int(u64::from(model)));
        for (step, courant, negative) in &flows {
            for a in 0..3 {
                values.push((CFG_COURANT + a as u32, Val::Float(courant[a])));
                values.push((CFG_FLOW_NEGATIVE + a as u32, Val::Int(u64::from(negative[a]))));
            }
            values.push((CFG_FLOW_FROM, Val::Int(*step)));
        }
        values
    }, &|_| None)
}

/// Whether the problem is one of `crates/face-actor`: solid cells, or heat with a coefficient per place.
fn needs_faces(file: &ProblemFile) -> bool {
    let inst = &file.instance;
    let given = |c: &str| inst.coefficients.get(c).is_some_and(|c| c.values.is_some());
    match file.kind.as_str() {
        "heat" => inst.solid.is_some() || given("alpha"),
        // (the run on one device has no arithmetic for a coefficient per place here)
        "wave" | "vibration" => inst.solid.is_some() && inst.coefficients.values().all(|c| c.values.is_none()),
        _ => false,
    }
}

fn face_modules(actor: Solver<'_>, arithmetic: Arithmetic, file: &ProblemFile, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    use crate::builtin_run::{faces_of, Across};
    use dyne_wire::abi::split::*;
    let inst = &file.instance;
    crate::template::check_stability(&file.template(), inst, false)?;
    crate::template::whole_steps_only(&file.template(), inst)?;
    let actor = if let Solver::Own = actor { Solver::OwnFaces } else { actor };
    let faces = faces_of(arithmetic, &file.kind, inst)?;
    let problem = file.graph().map_err(SplitError::from)?.graph.to_problem();
    let grid = crate::fixed_run::grid_only(inst, file.start()?, 0.0);
    let model = if arithmetic == Arithmetic::F32 { MODEL_FACES_SINGLE } else { MODEL_FACES };
    let mut units = std::vec![0usize; split.device.iter().copied().max().map_or(0, |m| m + 1)];
    split.device.iter().for_each(|&d| units[d] += 1);
    let most = FACE_SIZES[FACE_SIZES.len() - 1];
    if let (Solver::OwnFaces, Some(part)) = (actor, units.iter().position(|&n| n > most)) {
        return Err(no(format!("part {part} has {} units, and the solver for solid cells and a coefficient per place holds {most}", units[part])));
    }
    let values = |own: &[usize]| {
        let mut out = std::vec![(CFG_MODEL, Val::Int(u64::from(model))), (CFG_LEAPFROG, Val::Int(u64::from(file.kind != "heat"))), (CFG_NDIM, Val::Int(inst.grid.len() as u64))];
        out.extend(grid.actor_values(own).into_iter().filter(|(k, _)| [CFG_INIT, CFG_INIT_REPEAT].contains(k)));
        let place: BTreeMap<usize, usize> = own.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let received: BTreeSet<usize> = own.iter().flat_map(|&v| &faces[v]).filter_map(|f| if let Across::Unit(w, _) = f { Some(*w) } else { None }).filter(|w| !place.contains_key(w)).collect();
        let received: BTreeMap<usize, usize> = received.into_iter().enumerate().map(|(i, v)| (v, own.len() + i)).collect();
        // every coefficient once, by its bits
        let mut numbers: BTreeMap<u64, u64> = BTreeMap::new();
        let mut codes: Vec<Vec<(u64, u64)>> = Vec::with_capacity(own.len());
        for &v in own {
            let mut number = |k: f64| {
                let next = numbers.len() as u64;
                *numbers.entry(k.to_bits()).or_insert_with(|| {
                    out.push((CFG_COEFFICIENT, Val::Float(k)));
                    next
                })
            };
            codes.push(faces[v].iter().map(|f| match *f {
                Across::Nothing => (u64::from(FACE_CLOSED), 0),
                Across::Edge(k) => (u64::from(FACE_EDGE), number(k)),
                Across::Unit(w, k) => (u64::from(FACE_UNIT) + place.get(&w).or_else(|| received.get(&w)).copied().unwrap_or(0) as u64, number(k)),
            }).collect());
        }
        let mut i = 0;
        while i < codes.len() {
            out.extend(codes[i].iter().map(|&(to, k)| (CFG_FACE, Val::Int(to + FACE_SCALE * k))));
            let follows = |a: &[(u64, u64)], b: &[(u64, u64)]| a.iter().zip(b).all(|(a, b)| a.1 == b.1 && b.0 == if a.0 >= u64::from(FACE_UNIT) { a.0 + 1 } else { a.0 });
            let same = codes[i..].windows(2).take_while(|w| follows(&w[0], &w[1])).count();
            if same > 0 {
                out.push((CFG_FACE_REPEAT, Val::Int(same as u64)));
            }
            i += 1 + same;
        }
        out
    };
    let made = modules_sized(actor, &problem, split, &values, &|_| None, &|part| (units[part], 0))?;
    // (how many different coefficients and received values it takes, the solver says itself)
    for m in &made {
        crate::boards_sim::start_board(solver_of(&m.bytes)?, &read_part_module(&m.bytes)?).map_err(|e| no(format!("the solver for solid cells and a coefficient per place does not take part {}: {e:?}", m.part)))?;
    }
    Ok(made)
}

fn lbm_modules(actor: Solver<'_>, arithmetic: Arithmetic, file: &ProblemFile, split: &Split) -> Result<Vec<PartModule>, SplitError> {
    use dyne_wire::abi::split::{CFG_MODEL, CFG_SUBSTEPS, LBM_CELLS_PER_MESSAGE, LBM_PLANE_CELLS_PER_MESSAGE, MODEL_LBM, MODEL_LBM_PLANE, MODEL_LBM_PLANE_SINGLE, MODEL_LBM_SINGLE};
    let inst = &file.instance;
    if let Some(why) = fluid_not_computed(file) {
        return Err(no(why.to_string()));
    }
    crate::template::check_stability(&file.template(), inst, false)?;
    crate::template::whole_steps_only(&file.template(), inst)?;
    let plane = inst.grid.len() == 2;
    let actor = if let Solver::Own = actor { Solver::OwnFluid(plane) } else { actor };
    let problem = file.graph().map_err(SplitError::from)?.graph.to_problem();
    let (most_cells, most_received) = *lbm_sizes(plane).last().expect("there are sizes");
    // the cells each part receives from each other one: they decide the build and how often a step sends
    let mut received: BTreeMap<(usize, usize), BTreeSet<usize>> = BTreeMap::new();
    let nd = split.device.iter().copied().max().map_or(0, |m| m + 1);
    let (mut cells, mut ghosts) = (std::vec![0usize; nd], std::vec![0usize; nd]);
    for (&to, inputs) in split.device.iter().zip(&problem.inputs) {
        cells[to] += 1;
        for &w in inputs.iter().filter(|&&w| split.device[w] != to) {
            if received.entry((to, split.device[w])).or_default().insert(w) {
                ghosts[to] += 1;
            }
        }
    }
    // (a cell that several parts read is sent to each; the solver has twice as much room for what it sends)
    let mut sent = std::vec![0usize; nd];
    received.iter().for_each(|(&(_, from), list)| sent[from] += list.len());
    for (g, s) in ghosts.iter_mut().zip(&sent) {
        *g = (*g).max(s.div_ceil(2));
    }
    if let Some(part) = (0..nd).find(|&d| cells[d] > most_cells || ghosts[d] > most_received) {
        return Err(no(format!("part {part} has {} cells, sends {} and receives {}, and the solver holds {most_cells}, {} and {most_received}", cells[part], sent[part], received.iter().filter(|((to, _), _)| *to == part).map(|(_, l)| l.len()).sum::<usize>(), 2 * most_received)));
    }
    let substeps = received.values().map(|c| c.len().div_ceil(if plane { LBM_PLANE_CELLS_PER_MESSAGE } else { LBM_CELLS_PER_MESSAGE })).max().unwrap_or(1);
    // the density `dyne run` starts from
    let density = file.initial_state()?.iter().map(|x| 1.0 + 0.01 * x).collect();
    let grid = crate::fixed_run::grid_only(inst, density, arithmetic.omega(inst.coefficients["tau"].reference.to_f64()));
    let model = match (plane, arithmetic) {
        (false, Arithmetic::F64) => MODEL_LBM,
        (false, Arithmetic::F32) => MODEL_LBM_SINGLE,
        (true, Arithmetic::F64) => MODEL_LBM_PLANE,
        (true, Arithmetic::F32) => MODEL_LBM_PLANE_SINGLE,
    };
    let made = modules_sized(actor, &problem, split, &|own| {
        let mut values = grid.actor_values(own);
        values[0] = (CFG_MODEL, Val::Int(model as u64));
        values.insert(1, (CFG_SUBSTEPS, Val::Int(substeps as u64)));
        values
    }, &|_| None, &|part| (cells[part], ghosts[part]))?;
    if let Solver::Given(_) = actor {
        // its sizes are not known here: whether it takes the parts, it says itself
        for m in &made {
            crate::boards_sim::start_board(solver_of(&m.bytes)?, &read_part_module(&m.bytes)?).map_err(|e| no(format!("the solver given does not start as part {}: {e:?}", m.part)))?;
        }
    }
    Ok(made)
}

/// Why the solver for the lattice Boltzmann method does not compute `file`; `None` when it does.
fn fluid_not_computed(file: &ProblemFile) -> Option<&'static str> {
    let inst = &file.instance;
    if !(2..=3).contains(&inst.grid.len()) {
        return Some("the lattice Boltzmann solver takes grids of two and three dimensions");
    }
    if inst.boundary == crate::template::Boundary::Fixed {
        return Some("a fixed boundary for the lattice Boltzmann method");
    }
    if inst.solid.is_some() {
        return Some("solid cells");
    }
    if inst.coefficients.get("tau").is_none_or(|tau| tau.values.is_some()) {
        return Some("a coefficient per place");
    }
    None
}

fn no(why: String) -> SplitError {
    SplitError::mode_unsupported("exact", format!("the parts cannot run as WebAssembly modules: {why}"))
}

fn modules(actor: Solver<'_>, p: &Problem, split: &Split, values: &dyn Fn(&[usize]) -> Vec<(u32, Val)>, format: &dyn Fn(usize) -> Option<Q>) -> Result<Vec<PartModule>, SplitError> {
    let mut units = std::vec![0usize; split.device.iter().copied().max().map_or(0, |m| m + 1)];
    for &d in &split.device {
        units[d] += 1;
    }
    modules_sized(actor, p, split, values, format, &|part| (units[part], 0))
}

/// [`modules`], with what a part needs room for: its units, and the units it receives when that decides the build.
fn modules_sized(actor: Solver<'_>, p: &Problem, split: &Split, values: &dyn Fn(&[usize]) -> Vec<(u32, Val)>, format: &dyn Fn(usize) -> Option<Q>, size: &dyn Fn(usize) -> (usize, usize)) -> Result<Vec<PartModule>, SplitError> {
    if find_section(actor.for_part((0, 0))?)?.is_some() {
        return Err(bad("actor", "this module is a part already; give the solver as it was built"));
    }
    if split.device.len() != p.len() {
        return Err(bad("split", format!("{} units are given a part, the problem has {}", split.device.len(), p.len())));
    }
    let nd = split.device.iter().copied().max().map_or(0, |m| m + 1);
    let peers = std::vec![String::new(); nd];
    let zeros = std::vec![0.0; p.len()];
    let mut list = configs(p, split, 0, &zeros, &|_, own| pairs(&values(own), Floats::Exact), &peers, 0, MAX_OWN, usize::MAX).map_err(|e| no(e.to_string()))?;
    // the number formats at the links' other ends: a link's place in the list is its face
    for c in list.iter_mut() {
        use dyne_wire::abi::split::{CFG_PEER_FRAC_BITS, CFG_PEER_INT_BITS};
        for (face, &(_, peer)) in c.links.iter().enumerate() {
            if let Some(q) = format(peer) {
                c.cfg.push((CFG_PEER_INT_BITS + face as u32, q.int_bits as f64));
                c.cfg.push((CFG_PEER_FRAC_BITS + face as u32, q.frac_bits as f64));
            }
        }
    }
    list.iter()
        .map(|c| {
            let solver = actor.for_part(size(c.idx))?;
            if c.links.len() > MAX_LINKS {
                // (more links than every solver has, which also share its room: whether it takes them, it says itself)
                crate::boards_sim::start_board(solver, c).map_err(|e| no(format!("the solver does not take part {} with its {} links: {e:?}", c.idx, c.links.len())))?;
            }
            Ok(module_with(solver, c))
        })
        .collect()
}

/// The module of one part: `solver` with the configuration `c` in the section [`SECTION`].
pub(crate) fn module_with(solver: &[u8], c: &BoardConfig) -> PartModule {
    let text = section_text(c);
    let mut content = Vec::new();
    leb(SECTION.len(), &mut content);
    content.extend_from_slice(SECTION.as_bytes());
    content.extend_from_slice(text.as_bytes());
    let mut bytes = solver.to_vec();
    bytes.push(0);
    leb(content.len(), &mut bytes);
    bytes.extend_from_slice(&content);
    PartModule { part: c.idx, path: format!("parts/part-{:04}.wasm", c.idx), sha256: sha256_hex(&bytes), bytes }
}

/// `cfg`: the pairs for `dyne_cfg`, in order, every value a whole number; `links`: per face, the link's number and
/// the part at its other end; `units`: the part's units as `[first, last]` runs.
fn section_text(c: &BoardConfig) -> String {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &v in &c.own {
        match runs.last_mut() {
            Some((_, last)) if *last + 1 == v => *last = v,
            _ => runs.push((v, v)),
        }
    }
    let join = |xs: Vec<String>| xs.join(",");
    format!(
        "{{\"version\":1,\"part\":{},\"units\":[{}],\"links\":[{}],\"cfg\":[{}]}}",
        c.idx,
        join(runs.iter().map(|(a, b)| format!("[{a},{b}]")).collect()),
        join(c.links.iter().map(|(id, e)| format!("[{id},{e}]")).collect()),
        join(c.cfg.iter().map(|(k, v)| format!("[{k},{v}]")).collect()),
    )
}

/// The configuration in a part's module.
pub fn read_part_module(bytes: &[u8]) -> Result<BoardConfig, SplitError> {
    let place = format!("section {SECTION}");
    let wrong = |why: &str| bad(&place, why);
    let (_, text) = find_section(bytes)?.ok_or_else(|| wrong("the module has no such section: it is not a part of a plan"))?;
    let text = core::str::from_utf8(text).map_err(|_| wrong("not UTF-8 text"))?;
    let v = parse(text).map_err(|e| wrong(&format!("{e:?}")))?;
    if v.get("version").and_then(Value::as_u64) != Some(1) {
        return Err(wrong("not version 1"));
    }
    let two = |key: &str| -> Result<Vec<(u64, u64)>, SplitError> {
        let malformed = || wrong(&format!("`{key}` is not a list of pairs of whole numbers"));
        let list = v.get(key).and_then(Value::as_arr).ok_or_else(malformed)?;
        list.iter()
            .map(|x| match x.as_arr() {
                Some([a, b]) => a.as_u64().zip(b.as_u64()).ok_or_else(malformed),
                _ => Err(malformed()),
            })
            .collect()
    };
    let mut own = Vec::new();
    for (a, b) in two("units")? {
        if b < a || b - a >= MAX_OWN as u64 || own.len() > MAX_OWN {
            return Err(wrong("`units` is not a list of runs within the solver's limit"));
        }
        own.extend(a as usize..=b as usize);
    }
    Ok(BoardConfig {
        idx: v.get("part").and_then(Value::as_u64).ok_or_else(|| wrong("`part` is missing"))? as usize,
        json: String::new(),
        expected_crc32: 0,
        own,
        links: two("links")?.into_iter().map(|(id, e)| (id as u32, e as usize)).collect(),
        cfg: two("cfg")?.into_iter().map(|(k, x)| (k as u32, x as f64)).collect(),
    })
}

/// The configuration's text in a part's module, as the firmware reads it ([`crate::part_boards`]).
pub fn section_of(module: &[u8]) -> Result<&[u8], SplitError> {
    Ok(find_section(module)?.ok_or_else(|| bad("module", format!("it has no section {SECTION}: it is not a part of a plan")))?.1)
}

/// The solver in a part's module: the bytes before the section with its configuration.
pub(crate) fn solver_of(module: &[u8]) -> Result<&[u8], SplitError> {
    let (at, _) = find_section(module)?.ok_or_else(|| bad("module", format!("it has no section {SECTION}: it is not a part of a plan")))?;
    Ok(&module[..at])
}

/// The form a part's module exchanges in (REQ-OPS-2): the part, its units, its links, the grid the units' numbers are
/// of, which units go over which link each way, and what decides the flux of a cut face, which both sides work out for
/// themselves: the solver's model, its coefficient, the part's number format and its neighbours'. (Transport by a
/// flow exchanges values alone: its coefficients are not in it.) The initial values are not in it:
/// [`check_replacement`] compares them.
fn interface_form(c: &BoardConfig) -> Json {
    use dyne_wire::abi::split::{CFG_BITS_HI, CFG_CLEAR, CFG_EXACT, CFG_FRAC_BITS, CFG_INT_BITS, CFG_LEAPFROG, CFG_MODEL, CFG_NDIM, CFG_NX, CFG_NY, CFG_NZ, CFG_R, CFG_SEND, MODEL_UPWIND, MODEL_UPWIND_SINGLE};
    let pair = |a: u64, b: u64| Json::Array(std::vec![Json::UInt(a), Json::UInt(b)]);
    let mut units: Vec<(u64, u64)> = Vec::new();
    for &v in &c.own {
        match units.last_mut() {
            Some((_, last)) if *last + 1 == v as u64 => *last = v as u64,
            _ => units.push((v as u64, v as u64)),
        }
    }
    let exchange = |k: u32| (CFG_SEND..CFG_CLEAR).contains(&k);
    let grid = |k: u32| [CFG_NX, CFG_NY, CFG_NZ, CFG_NDIM].contains(&k);
    let format = |k: u32| [CFG_MODEL, CFG_LEAPFROG, CFG_INT_BITS, CFG_FRAC_BITS].contains(&k);
    let of = |chosen: &dyn Fn(u32) -> bool| Json::Array(c.cfg.iter().filter(|(k, _)| chosen(*k)).map(|&(k, v)| pair(k as u64, v as u64)).collect());
    // the coefficient of a flux, given exactly as the two halves of its bits (`CFG_BITS_HI`, then `CFG_EXACT + key`)
    let model = c.cfg.iter().find(|(k, _)| *k == CFG_MODEL).map_or(0, |x| x.1 as u32);
    let mut coefficient = Vec::new();
    if model != MODEL_UPWIND && model != MODEL_UPWIND_SINGLE {
        let mut high = 0u64;
        for &(k, v) in &c.cfg {
            match k {
                CFG_BITS_HI => high = v as u64,
                k if k == CFG_EXACT + CFG_R => coefficient = std::vec![Json::UInt(high << 32 | v as u64)],
                CFG_R => coefficient = std::vec![Json::UInt(v.to_bits())],
                _ => {}
            }
        }
    }
    Json::object([
        ("part", Json::UInt(c.idx as u64)),
        ("units", Json::Array(units.into_iter().map(|(a, b)| pair(a, b)).collect())),
        ("links", Json::Array(c.links.iter().map(|&(id, e)| pair(id as u64, e as u64)).collect())),
        ("grid", of(&grid)),
        ("format", of(&format)),
        ("coefficient_bits", Json::Array(coefficient)),
        ("exchange", of(&exchange)),
    ])
}

/// Whether the module `new` can take the place of the part's module `old`: it must exchange in the same form and start
/// from the same values, which are the problem's (`E_INTERFACE_MISMATCH` with what was expected and what `new` has
/// otherwise), and start with its configuration (`E_BAD_INPUT`). The solver may be another build.
pub fn check_replacement(old: &[u8], new: &[u8]) -> Result<(), SplitError> {
    let (before, config) = (read_part_module(old)?, read_part_module(new)?);
    let (expected, actual) = (interface_form(&before), interface_form(&config));
    if expected != actual {
        return Err(SplitError::interface_mismatch(expected, actual));
    }
    let start = |module: &[u8], c: &BoardConfig| crate::boards_sim::start_values(solver_of(module)?, c).map_err(|e| bad("module", format!("it does not start as part {}: {e:?}", c.idx)));
    let (is, has) = (start(old, &before)?, start(new, &config)?);
    // as the modules hold them, in the part's number format; the first unit that differs is named
    if let Some(k) = (0..is.len()).find(|&k| is[k].to_bits() != has[k].to_bits()) {
        let at = |x: f64| Json::object([("unit", Json::UInt(before.own[k] as u64)), ("start_value", Json::Str(format!("{x}")))]);
        return Err(SplitError::interface_mismatch(at(is[k]), at(has[k])));
    }
    Ok(())
}

/// Runs the modules of all parts of one plan for `steps` steps, one simulated board per part, their messages over
/// the virtual network `net`. Returns every unit's value after the last step, in unit order (for `lbm` its nineteen
/// populations), and what the boards
/// did (its `all_expected` says nothing here: a part's module carries no expected checksum).
///
/// `E_BAD_INPUT` for modules that are not the parts of one plan, each once; `E_MODE_UNSUPPORTED` when a part stops,
/// for one because a value left its fixed-point format.
pub fn run_part_modules(modules: &[&[u8]], steps: u64, net: &NetOptions) -> Result<(Vec<f64>, BoardsRun), SplitError> {
    let mut read = Vec::with_capacity(modules.len());
    for m in modules {
        read.push((read_part_module(m)?, solver_of(m)?));
    }
    read.sort_by_key(|(c, _)| c.idx);
    let (parts, solvers): (Vec<BoardConfig>, Vec<&[u8]>) = read.into_iter().unzip();
    let units: usize = parts.iter().map(|c| c.own.len()).sum();
    let mut seen = std::vec![false; units];
    let whole = parts.iter().enumerate().all(|(i, c)| c.idx == i) && parts.iter().flat_map(|c| &c.own).all(|&v| v < units && !core::mem::replace(&mut seen[v], true));
    if !whole || parts.is_empty() {
        return Err(bad("modules", "these are not all the parts of one plan, each once"));
    }
    // the calls of `dyne_step` in one step of the problem, the same for every part
    let calls = |c: &BoardConfig| c.cfg.iter().find(|(k, _)| *k == dyne_wire::abi::split::CFG_SUBSTEPS).map_or(1, |x| x.1 as u64);
    let substeps = calls(&parts[0]);
    if parts.iter().any(|c| calls(c) != substeps) {
        return Err(bad("modules", "the parts do not agree on the messages per step"));
    }
    let run = run_boards_each(&solvers, &parts, steps.saturating_mul(substeps), net).map_err(|e| {
        SplitError::mode_unsupported(
            "exact",
            match e {
                crate::boards_sim::BoardsError::Step { board, code } if code == dyne_wire::abi::split::STEP_OUT_OF_RANGE => format!("a value left the fixed-point format of part {board}"),
                e => format!("the modules did not run: {e:?}"),
            },
        )
    })?;
    // (a cell of the lattice Boltzmann method has nineteen values)
    let per_unit = run.values[0].len() / parts[0].own.len().max(1);
    let mut values = std::vec![0.0; units * per_unit];
    for (c, mine) in parts.iter().zip(&run.values) {
        for (&v, x) in c.own.iter().zip(mine.chunks_exact(per_unit)) {
            values[v * per_unit..(v + 1) * per_unit].copy_from_slice(x);
        }
    }
    Ok((values, run))
}

/// Whether part `p` of a plan is to be a module: it is on a microcontroller, or its device computes in fixed point.
fn wants_module(p: &crate::plan::PlanPart) -> bool {
    p.target.0 == "mcu" || p.target.1.starts_with('q')
}

/// Whether a part on this device would be a module.
pub(crate) fn takes_module(d: &crate::device_map::DeviceDecl) -> bool {
    d.class == crate::device_map::DeviceClass::Mcu || matches!(d.numeric, Some(crate::device_map::Numeric::Fixed { .. }))
}

/// The most units a part may have for the solver's smaller build (its feature `small`).
pub const SMALL_OWN: usize = 1024;

/// What a module asks of the device it runs on, in bytes ([`module_memory`]). The runtime needs more for itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleMemory {
    /// The linear memory the module declares: whole pages of 65536 bytes. A runtime allocates this when it loads it.
    pub linear: u64,
    /// The part of it that holds the stack and the static data (state, message buffers, tables); 0 when the module
    /// does not say (it does not export `__heap_base`).
    pub used: u64,
    /// The module itself: code, constants, and the part's configuration.
    pub code: u64,
}

impl ModuleMemory {
    /// What the device must hold: the linear memory and the module.
    pub fn total(&self) -> u64 {
        self.linear + self.code
    }
}

/// Reads what a module asks for from its bytes.
pub fn module_memory(bytes: &[u8]) -> Result<ModuleMemory, SplitError> {
    if !bytes.starts_with(b"\0asm\x01\0\0\0") {
        return Err(bad("module", "not a WebAssembly module (version 1)"));
    }
    let short = || bad("module", "the module ends inside a section");
    let (mut linear, mut globals, mut heap_base) = (None, Vec::new(), None);
    let mut at = 8;
    while at < bytes.len() {
        let id = bytes[at];
        at += 1;
        let size = read_leb(bytes, &mut at).ok_or_else(short)?;
        let end = at.checked_add(size).filter(|&e| e <= bytes.len()).ok_or_else(short)?;
        let mut i = at;
        let section = &bytes[..end];
        match id {
            // memories: a count, then per memory the flags and the smallest number of pages
            5 if read_leb(section, &mut i).ok_or_else(short)? > 0 => {
                i += 1;
                linear = Some(65536 * read_leb(section, &mut i).ok_or_else(short)? as u64);
            }
            // globals: type, mutability, and here always one constant of 32 bits; read until something else comes
            6 => {
                for _ in 0..read_leb(section, &mut i).ok_or_else(short)? {
                    if section.get(i) != Some(&0x7F) || section.get(i + 2) != Some(&0x41) {
                        break;
                    }
                    i += 3;
                    globals.push(read_leb(section, &mut i).ok_or_else(short)? as u64);
                    i += 1;
                }
            }
            // exports: a name, a kind (3: a global) and an index
            7 => {
                for _ in 0..read_leb(section, &mut i).ok_or_else(short)? {
                    let len = read_leb(section, &mut i).ok_or_else(short)?;
                    let name = i.checked_add(len).and_then(|e| section.get(i..e)).ok_or_else(short)?;
                    i += len;
                    let kind = *section.get(i).ok_or_else(short)?;
                    i += 1;
                    let index = read_leb(section, &mut i).ok_or_else(short)?;
                    if kind == 3 && name == b"__heap_base" {
                        heap_base = Some(index);
                    }
                }
            }
            _ => {}
        }
        at = end;
    }
    let linear = linear.ok_or_else(|| bad("module", "the module declares no memory of its own"))?;
    Ok(ModuleMemory { linear, used: heap_base.and_then(|i| globals.get(i).copied()).unwrap_or(0), code: bytes.len() as u64 })
}

/// What the module of a part of `units` units will ask for, before it is made; its configuration, a few bytes per
/// run of units and per distinct initial value, comes on top. `None` for a part larger than the solver holds.
pub fn memory_for(units: usize) -> Result<Option<ModuleMemory>, SplitError> {
    if units > MAX_OWN {
        return Ok(None);
    }
    module_memory(solver_for(units)?).map(Some)
}

/// The code of a module as a plan counts it: without the part's configuration, and rounded up to 4096 bytes, so that
/// two compilers that differ by a few bytes give the same plan.
pub(crate) fn counted_code(solver: u64) -> u64 {
    solver.div_ceil(4096) * 4096
}

/// What a part of `file`'s problem asks for as a module, by its units: for the matcher and the plan. `None` when the
/// solver does not compute the problem (then its parts on microcontrollers have no module, and the plan says so), or
/// when this library was built without the solver.
pub fn sizes_for(file: &ProblemFile, actor: Option<&[u8]>) -> Result<Option<crate::matching::ModuleSizes>, SplitError> {
    let inst = &file.instance;
    let plane = inst.grid.len() == 2;
    let fluid = file.kind == "lbm" && fluid_not_computed(file).is_none();
    let faces = needs_faces(file);
    let whole_steps = crate::template::whole_steps_only(&file.template(), inst).is_ok();
    let computed = (faces && whole_steps) || (fluid || ["heat", "advection_upwind", "anisotropic_diffusion", "fourth_order", "one_way_pair", "wave", "vibration"].contains(&file.kind.as_str())) && inst.solid.is_none() && inst.coefficients.values().all(|c| c.values.is_none()) && whole_steps;
    if !computed {
        return Ok(None);
    }
    let build = |units: usize, bytes: &[u8]| -> Result<(u64, u64, u64), SplitError> {
        let m = module_memory(bytes)?;
        Ok((units as u64, m.linear, counted_code(m.code)))
    };
    let builds = match actor {
        Some(given) => std::vec![build(if fluid { lbm_sizes(plane)[2].0 } else if faces { FACE_SIZES[FACE_SIZES.len() - 1] } else { MAX_OWN }, given)?],
        None if built().is_err() => return Ok(None),
        None if fluid => lbm_sizes(plane).iter().map(|&(cells, _)| build(cells, lbm_build(plane, cells, 0)?)).collect::<Result<_, _>>()?,
        None if faces => FACE_SIZES.iter().map(|&units| build(units, face_solver_for(units)?)).collect::<Result<_, _>>()?,
        None => std::vec![build(SMALL_OWN, solver_for(SMALL_OWN)?)?, build(MAX_OWN, solver_for(MAX_OWN)?)?],
    };
    Ok(Some(crate::matching::ModuleSizes { builds }))
}

/// The sizes a finished plan states for its modules, for working the plan out again; the files are compared with
/// them on their own ([`check_memory`]).
pub(crate) fn sizes_of_plan(plan: &PartitionPlan) -> Option<crate::matching::ModuleSizes> {
    let mut builds: Vec<(u64, u64, u64)> = Vec::new();
    for p in &plan.parts {
        let Some(m) = &p.module else { continue };
        let (units, linear) = (p.units.iter().map(|(a, b)| b - a + 1).sum::<u64>(), m.total() - m.code);
        match builds.iter_mut().find(|b| (b.1, b.2) == (linear, m.code)) {
            Some(b) => b.0 = b.0.max(units),
            None => builds.push((units, linear, m.code)),
        }
    }
    builds.sort_unstable();
    (!builds.is_empty()).then_some(crate::matching::ModuleSizes { builds })
}

/// The solver the modules of an output directory were made from, when it was given by the user (`--actor`): for
/// splitting the directory's input again in the same way. `None` when they ask for what this library's own builds
/// ask for, or there are none.
pub(crate) fn given_solver(dir: &std::path::Path, plan: &PartitionPlan) -> Result<Option<Vec<u8>>, SplitError> {
    for part in &plan.parts {
        let (Some(name), Some(m)) = (part.artifact.as_ref().filter(|a| a.ends_with(".wasm")), &part.module) else { continue };
        let own = [solver_for(SMALL_OWN), solver_for(MAX_OWN)].into_iter().chain([false, true].into_iter().flat_map(|plane| lbm_sizes(plane).iter().map(move |&(cells, _)| lbm_build(plane, cells, 0)))).chain(FACE_SIZES.map(face_solver_for));
        if own.flatten().filter_map(|b| module_memory(b).ok()).any(|own| (own.linear, counted_code(own.code)) == (m.total() - m.code, m.code)) {
            continue;
        }
        let path = dir.join(name);
        let mut bytes = std::fs::read(&path).map_err(|e| SplitError::io(&path, &e))?;
        if let Some((at, _)) = find_section(&bytes)? {
            bytes.truncate(at);
        }
        return Ok(Some(bytes));
    }
    Ok(None)
}

/// Whether the plan's figures for `part` are what its module's file `bytes` asks for (`E_PLAN_INVALID` otherwise).
pub(crate) fn check_memory(part: &crate::plan::PlanPart, bytes: &[u8]) -> Result<(), SplitError> {
    let end = find_section(bytes)?.map_or(bytes.len(), |(at, _)| at);
    let asks = module_memory(bytes)?;
    let (linear, code) = (asks.linear, counted_code(end as u64));
    match &part.module {
        Some(m) if m.total() - m.code == linear && m.code == code && m.total() == part.without_saves().memory_bytes => Ok(()),
        _ => Err(SplitError::plan_invalid("REQ-SP-5", format!("parts[{}].memory", part.id), format!("the module declares {linear} bytes of memory and has {code} bytes of code (in steps of 4096), and the plan says otherwise"))),
    }
}

/// The build of this library's solver for a part of `units` units: the smallest that holds it.
pub fn solver_for(units: usize) -> Result<&'static [u8], SplitError> {
    static SMALL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/split_actor_small.wasm"));
    let large = built()?;
    Ok(if units <= SMALL_OWN { SMALL } else { large })
}

/// The builds of the lattice Boltzmann solver (`crates/lbm-actor`), smallest first: the most cells a part has, and the
/// most it receives.
pub const LBM_SIZES: [(usize, usize); 3] = [(96, 96), (256, 192), (640, 256)];

/// [`LBM_SIZES`] of the builds for two dimensions.
pub const LBM_PLANE_SIZES: [(usize, usize); 3] = [(192, 128), (512, 256), (1280, 384)];

fn lbm_sizes(plane: bool) -> &'static [(usize, usize); 3] {
    if plane { &LBM_PLANE_SIZES } else { &LBM_SIZES }
}

/// The build of this library's lattice Boltzmann solver for a part of `cells` cells that receives `received`: the
/// smallest that holds it.
pub fn lbm_solver_for(cells: usize, received: usize) -> Result<&'static [u8], SplitError> {
    lbm_build(false, cells, received)
}

/// [`lbm_solver_for`] for two dimensions.
pub fn lbm_plane_solver_for(cells: usize, received: usize) -> Result<&'static [u8], SplitError> {
    lbm_build(true, cells, received)
}

fn lbm_build(plane: bool, cells: usize, received: usize) -> Result<&'static [u8], SplitError> {
    static BUILDS: [[&[u8]; 3]; 2] = [
        [
            include_bytes!(concat!(env!("OUT_DIR"), "/lbm_actor_small.wasm")),
            include_bytes!(concat!(env!("OUT_DIR"), "/lbm_actor_medium.wasm")),
            include_bytes!(concat!(env!("OUT_DIR"), "/lbm_actor.wasm")),
        ],
        [
            include_bytes!(concat!(env!("OUT_DIR"), "/lbm_plane_small.wasm")),
            include_bytes!(concat!(env!("OUT_DIR"), "/lbm_plane_medium.wasm")),
            include_bytes!(concat!(env!("OUT_DIR"), "/lbm_plane.wasm")),
        ],
    ];
    built()?;
    let i = lbm_sizes(plane).iter().position(|&(c, r)| cells <= c && received <= r);
    i.map(|i| BUILDS[usize::from(plane)][i]).ok_or_else(|| no(format!("a part of {cells} cells that receives {received} is larger than the lattice Boltzmann solver holds")))
}

/// The builds of the solver for the small models of a converted model (`crates/sn-actor`), smallest first: 1, 4 and 16
/// pages of memory ([`crate::sn::boards`]).
pub fn small_model_solvers() -> Result<[&'static [u8]; 3], SplitError> {
    built()?;
    Ok([
        include_bytes!(concat!(env!("OUT_DIR"), "/sn_actor_small.wasm")),
        include_bytes!(concat!(env!("OUT_DIR"), "/sn_actor_medium.wasm")),
        include_bytes!(concat!(env!("OUT_DIR"), "/sn_actor.wasm")),
    ])
}

/// The builds of `crates/face-actor`, smallest first: the most units a part has.
pub const FACE_SIZES: [usize; 2] = [448, 1024];

/// The build of this library's solver for solid cells and a coefficient per place for a part of `units` units: the smallest that
/// holds it.
pub fn face_solver_for(units: usize) -> Result<&'static [u8], SplitError> {
    built()?;
    Ok(if units <= FACE_SIZES[0] { include_bytes!(concat!(env!("OUT_DIR"), "/face_actor_small.wasm")) } else { include_bytes!(concat!(env!("OUT_DIR"), "/face_actor.wasm")) })
}

/// This library's build of `crates/motion-actor`, constant-velocity prediction of one area ([`crate::motion`]).
pub fn motion_solver() -> Result<&'static [u8], SplitError> {
    built()?;
    Ok(include_bytes!(concat!(env!("OUT_DIR"), "/motion_actor.wasm")))
}

/// The solver the modules are made from: `given` (`dyne partition --actor`), or the one built into this library
/// (`build.rs` builds `crates/split-actor`). `E_BAD_INPUT` with the reason and the way to build it when it is not
/// there.
pub fn solver(given: Option<&[u8]>) -> Result<&[u8], SplitError> {
    match given {
        Some(actor) => Ok(actor),
        None => built(),
    }
}

fn built() -> Result<&'static [u8], SplitError> {
    static BUILT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/split_actor.wasm"));
    if !BUILT.is_empty() {
        return Ok(BUILT);
    }
    Err(bad(
        "the solver for microcontrollers",
        format!(
            "it is not part of this build ({}); install its target with `rustup target add wasm32-unknown-unknown` and build dyne-split again, or build crates/split-actor (cargo build --release --target wasm32-unknown-unknown) and name the file with --actor",
            env!("DYNE_SOLVER_MISSING")
        ),
    ))
}

/// Which solver a part's module is made from: the caller's for every part, or this library's build for its size.
#[derive(Clone, Copy)]
enum Solver<'a> {
    Given(&'a [u8]),
    Own,
    /// This library's lattice Boltzmann solver; `true`: for two dimensions
    OwnFluid(bool),
    /// This library's solver with a list of faces
    OwnFaces,
}

impl<'a> Solver<'a> {
    /// `(units, received)`: the units of the part, and those it receives when that decides the build.
    fn for_part(self, (units, received): (usize, usize)) -> Result<&'a [u8], SplitError> {
        match self {
            Solver::Given(actor) => Ok(actor),
            Solver::Own => solver_for(units),
            Solver::OwnFluid(plane) => lbm_build(plane, units, received),
            Solver::OwnFaces => face_solver_for(units),
        }
    }
}

/// The artifacts of a split problem's parts on microcontrollers and on fixed-point devices (REQ-MAP-3): each gets
/// its module, `parts/part-NNNN.wasm`, in [`crate::plan::Partitioned::modules`], and the plan names it, with its
/// SHA-256, in place of the part's JSON description. `actor`: [`solver`]'s.
///
/// When every part of the plan computes in `f64` the modules are [`flux_part_modules`]'; with a fixed-point part
/// they are [`part_modules`]'. For a problem the solver cannot compute (another equation, more units or neighbours
/// than it holds) those parts have no artifact, `null` in the plan, and the plan's notes say why. `E_BAD_INPUT`
/// when there is no solver, or `actor` is not one.
pub fn add_modules(made: &mut crate::plan::Partitioned, file: &ProblemFile, actor: Option<&[u8]>) -> Result<(), SplitError> {
    let chosen: Vec<usize> = (0..made.plan.parts.len()).filter(|&i| wants_module(&made.plan.parts[i])).collect();
    if chosen.is_empty() {
        return Ok(());
    }
    let actor = match actor {
        Some(given) => Solver::Given(given),
        None => {
            solver(None)?;
            Solver::Own
        }
    };
    made.modules.clear();
    match modules_of(&made.plan, made.demand.units.len(), file, actor) {
        Ok(mut modules) => {
            modules.retain(|m| chosen.contains(&m.part));
            record_modules(&mut made.plan, &mut made.artifacts, &modules)?;
            state_what_modules_send(made, &chosen);
            if !file.velocity_schedule.entries.is_empty() {
                let list: Vec<String> = chosen.iter().map(|i| i.to_string()).collect();
                made.plan.analysis.notes.push(format!("the modules of part(s) {} exchange in every step what any velocity of the run needs, both ways where the flow turns; the interfaces' bytes are those of `dyne run`, which switches when it turns", list.join(", ")));
            }
            made.modules = modules.into_iter().map(|m| (m.path, m.bytes)).collect();
        }
        Err(e) if e.code == crate::error::ErrorCode::ModeUnsupported => {
            for &i in &chosen {
                let part = &mut made.plan.parts[i];
                if let Some(old) = part.artifact.take() {
                    made.artifacts.retain(|(path, _)| *path != old);
                }
                part.artifact_sha256 = None;
            }
            let list: Vec<String> = chosen.iter().map(|i| i.to_string()).collect();
            // (the reason alone: the message names a mode, and it is the modules that are not there, in any mode)
            let reason = match &e.details {
                Json::Object(details) => details.get("reason").and_then(|r| if let Json::Str(s) = r { Some(s.as_str()) } else { None }),
                _ => None,
            };
            made.plan.analysis.notes.push(format!("no artifact for part(s) {} on microcontrollers or fixed-point devices: {}", list.join(", "), reason.unwrap_or(&e.message)));
        }
        Err(e) => return Err(e),
    }
    Ok(())
}

/// For every interface counted in fluxes with a module at one end: a decision that says what the module sends there,
/// which is values both ways (see "What is sent" in the module's description).
fn state_what_modules_send(made: &mut crate::plan::Partitioned, chosen: &[usize]) {
    for (i, info) in made.plan.interfaces.iter().zip(&made.matching.interfaces) {
        let ends: Vec<String> = [i.a, i.b].iter().filter(|p| chosen.contains(p)).map(|p| p.to_string()).collect();
        if i.exchange.form != crate::plan::Form::Flux || ends.is_empty() {
            continue;
        }
        let bytes = |values: usize| (8 * values as u64).to_string();
        made.plan.decisions.push(crate::plan::Decision {
            interface: Some(i.id),
            rule: "REQ-EXC-2".to_string(),
            source: std::vec!["device".to_string()],
            evidence: std::vec![
                ("module_parts".to_string(), ends.join(",")),
                ("module_form".to_string(), "values".to_string()),
                ("module_bytes_a_to_b".to_string(), bytes(info.a_to_b.units.len())),
                ("module_bytes_b_to_a".to_string(), bytes(info.b_to_a.units.len())),
            ],
            alternatives: Vec::new(),
            text: format!(
                "Part(s) {} have a WebAssembly module, and modules send values both ways: {} from part {} and {} from part {} per exchange. Each side then works out the flux of a cut face from the same two values. The interface's form and bytes are those of `dyne run`, where the owner sends the flux.",
                ends.join(", "),
                info.a_to_b.units.len(),
                i.a,
                info.b_to_a.units.len(),
                i.b
            ),
        });
    }
}

/// For `dyne verify`: whether the modules among `files` (what the plan's parts have, in order) are those of their parts
/// ([`check_replacement`] against the module the split gives; `E_PLAN_INVALID`). `false`: this build has no solver to
/// make them with, and only the part and its units were compared.
pub fn are_the_parts(plan: &PartitionPlan, units: usize, file: &ProblemFile, files: &[Option<Vec<u8>>]) -> Result<bool, SplitError> {
    let modules: Vec<(usize, &[u8])> = plan.parts.iter().zip(files).enumerate().filter(|(_, (p, _))| p.artifact.as_ref().is_some_and(|a| a.ends_with(".wasm"))).filter_map(|(i, (_, f))| Some((i, f.as_deref()?))).collect();
    if modules.is_empty() {
        return Ok(true);
    }
    let invalid = |i: usize, why: String| SplitError::plan_invalid("REQ-OPS-2", format!("parts[{i}].artifact"), why);
    for &(i, bytes) in &modules {
        let c = read_part_module(bytes).map_err(|e| invalid(i, e.message))?;
        let own: Vec<usize> = plan.parts[i].units.iter().flat_map(|&(a, b)| a as usize..=b as usize).collect();
        if (c.idx, &c.own) != (i, &own) {
            return Err(invalid(i, format!("the module is of part {} with {} units, and not of this part with its {}", c.idx, c.own.len(), own.len())));
        }
    }
    if solver(None).is_err() {
        return Ok(false);
    }
    let made = modules_of(plan, units, file, Solver::Own)?;
    for &(i, bytes) in &modules {
        check_replacement(&made[i].bytes, bytes).map_err(|e| invalid(i, format!("the module is not one of this part: {}", e.message)))?;
    }
    Ok(true)
}

/// The module of every part of `plan`, a plan of the problem `file` with `units` units.
fn modules_of(plan: &PartitionPlan, units: usize, file: &ProblemFile, actor: Solver<'_>) -> Result<Vec<PartModule>, SplitError> {
    let mut device = std::vec![0usize; units];
    let mut formats = std::vec![None; units];
    let mut single = 0;
    for (i, part) in plan.parts.iter().enumerate() {
        let numeric = crate::device_map::Numeric::from_name(&part.target.1).ok_or_else(|| SplitError::plan_invalid("REQ-MAP-3", format!("parts[{i}].target.numeric"), "not a number format"))?;
        let format = Q::of(&numeric)?;
        if wants_module(part) && numeric == crate::device_map::Numeric::F16 {
            return Err(no(format!("part {i} computes in f16, and the solver knows f64, f32 and fixed point")));
        }
        single += usize::from(numeric == crate::device_map::Numeric::F32);
        for unit in part.units.iter().flat_map(|&(a, b)| a..=b) {
            device[unit as usize] = i;
            formats[unit as usize] = format;
        }
    }
    let split = Split { device };
    if single > 0 && single < plan.parts.len() {
        // (in synchronous mode the two sides of a cut would not compute the same flux; in realtime they need not)
        return Err(no("some parts compute in f32 and others do not, and there are no modules for such a mix".to_string()));
    }
    if formats.iter().all(Option::is_none) {
        flux_modules(actor, if single > 0 { Arithmetic::F32 } else { Arithmetic::F64 }, file, &split)
    } else {
        linear_modules(actor, &MixedDiffusion::new(file, formats)?, &split)
    }
}

/// [`add_modules`], with the modules written under `folder` too, and one line per module (or the reason there is
/// none).
pub fn write_modules(mut made: crate::plan::Partitioned, file: &ProblemFile, actor: Option<&[u8]>, folder: &std::path::Path) -> Result<(crate::plan::Partitioned, String), SplitError> {
    add_modules(&mut made, file, actor)?;
    for (name, bytes) in &made.modules {
        let path = folder.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| SplitError::io(parent, &e))?;
        }
        std::fs::write(&path, bytes).map_err(|e| SplitError::io(&path, &e))?;
    }
    let text = modules_text(&made);
    Ok((made, text))
}

/// What `dyne partition` prints about the modules: a line per module, or why there is none; empty for a split
/// without parts on microcontrollers.
pub fn modules_text(made: &crate::plan::Partitioned) -> String {
    let mut text = String::new();
    for part in &made.plan.parts {
        if let Some((name, bytes)) = made.modules.iter().find(|(name, _)| Some(name) == part.artifact.as_ref()) {
            text += &format!("part {} on {}: {name} ({} bytes)", part.id, part.device, bytes.len());
            if let Some(m) = &part.module {
                text += &format!(", asks for {} bytes of memory: {} that it declares and {} for its code", m.total(), m.total() - m.code, m.code);
            }
            text += "\n";
        }
    }
    for note in made.plan.analysis.notes.iter().filter(|n| n.starts_with("no artifact for part(s) ")) {
        text += &format!("{note}\n");
    }
    text
}

/// Runs the modules an output directory holds, when all parts of `plan` have one: every unit's value after `steps`
/// steps, in unit order (nineteen per unit for `lbm`). `None` when a part has another artifact or none. Each file is checked against the plan's
/// SHA-256 first (`E_PLAN_INVALID`).
pub fn run_modules_of(dir: &std::path::Path, plan: &PartitionPlan, steps: u64) -> Result<Option<Vec<f64>>, SplitError> {
    let mut files = Vec::with_capacity(plan.parts.len());
    for (i, part) in plan.parts.iter().enumerate() {
        let Some(name) = part.artifact.as_ref().filter(|a| a.ends_with(".wasm")) else { return Ok(None) };
        let path = dir.join(name);
        let bytes = std::fs::read(&path).map_err(|e| SplitError::io(&path, &e))?;
        if part.artifact_sha256.as_deref() != Some(sha256_hex(&bytes).as_str()) {
            return Err(SplitError::plan_invalid("REQ-OPS-2", format!("parts[{i}].artifact_sha256"), format!("it is not the hash of {name}")));
        }
        files.push(bytes);
    }
    let files: Vec<&[u8]> = files.iter().map(Vec::as_slice).collect();
    Ok(Some(run_part_modules(&files, steps, &NetOptions::new(0.0, 1000, 0))?.0))
}

/// Records `modules` as their parts' artifacts in `plan` (path and SHA-256) and takes those parts' descriptions out
/// of `artifacts` (the text files of [`crate::plan::Partitioned`]). Give only the parts that are to be modules, as
/// those on microcontrollers; the others keep what they have.
pub fn record_modules(plan: &mut PartitionPlan, artifacts: &mut Vec<(String, String)>, modules: &[PartModule]) -> Result<(), SplitError> {
    for m in modules {
        let part = plan.parts.get_mut(m.part).ok_or_else(|| bad("modules", format!("the plan has no part {}", m.part)))?;
        if let Some(old) = part.artifact.replace(m.path.clone()) {
            artifacts.retain(|(path, _)| *path != old);
        }
        part.artifact_sha256 = Some(m.sha256.clone());
    }
    Ok(())
}
