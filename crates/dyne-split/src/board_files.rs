//! The files for microcontrollers that `dyne partition` writes beside a plan whose parts do not run alone (issue #628).
//!
//! A part of a heat, wave or flow problem is a file by itself, and the plan names it ([`crate::part_module`]). The small models
//! of a converted model ([`crate::sn::boards`]) and the parts of a Poisson problem ([`crate::poisson_boards`]) run together
//! with a global model or component on another device. Their plans keep naming the parts' descriptions, or nothing, and the
//! files for boards are in a folder of their own, `boards/part-NNNN.wasm`, one per part on a microcontroller.
//!
//! The input in the files of a converted model is that of `dyne run` without options; `dyne-split-boards` writes files with
//! another one, and the boards' messages for either.
//!
//! **Memory.** The plan records every file with what it needs on its board ([`BoardFile`]): what the solver declares, its
//! code, and the firmware's buffers per link. A split whose file does not fit is not written: `E_INFEASIBLE_MEMORY`. The matcher
//! does not know these numbers, which are final only after training, so another division might have fitted. A split that boards
//! cannot take for another reason, such as more than nine links, is made all the same, and the command says why it has no files.
//!
//! The files follow from the other files of the directory. So `dyne verify` makes them again and compares what they say, and
//! `dyne replace` writes them anew.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::format;
use std::path::Path;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::commands::RunSettings;
use crate::error::{SplitError, SplitResult, StagedDir};
use crate::part_module::{counted_code, module_memory, read_part_module, section_of, small_model_solvers, solver_of, PartModule};
use crate::plan::{BoardFile, PartitionPlan};
use crate::sha256::sha256_hex;
use crate::sn::boards::BoardModels;
use crate::sn::run::Loaded;
use crate::verify_rules::{split_settings, SETTINGS_FILE};

/// The folder in the output directory.
pub const FOLDER: &str = "boards";

fn name(part: usize) -> String {
    format!("{FOLDER}/part-{part:04}.wasm")
}

fn no(why: &str) -> SplitError {
    SplitError::mode_unsupported("exact", why)
}

/// The files of the plan in `dir`; `None` if it has no part on a microcontroller, or is neither a converted model nor a
/// Poisson problem.
fn made(dir: &Path, plan: &PartitionPlan) -> SplitResult<Option<Vec<PartModule>>> {
    if plan.parts.iter().all(|p| p.target.0 != "mcu") {
        return Ok(None);
    }
    let mut modules = if crate::sn::run::is_converted(dir) {
        if plan.mode != "exact" {
            return Err(no("the boards run in the synchronous mode only"));
        }
        let loaded = Loaded::from_dir(dir)?;
        let (x, _, _) = crate::sn::run::input(dir, &loaded, &RunSettings::default())?;
        BoardModels::new(&loaded, &x)?.modules
    } else if let Some(file) = poisson(dir)? {
        let demand = crate::matching::Demand::from_graph(&crate::dcg::read_file(&dir.join("graph.dcg")).map_err(SplitError::from)?);
        crate::poisson_boards::models(&file, &demand, plan)?.modules
    } else {
        return Ok(None);
    };
    modules.retain(|m| plan.parts[m.part].target.0 == "mcu");
    Ok(Some(modules))
}

fn poisson(dir: &Path) -> SplitResult<Option<crate::problem_file::ProblemFile>> {
    let path = dir.join("problem.toml");
    if !path.is_file() {
        return Ok(None);
    }
    Ok(Some(crate::problem_file::read_file(&path).map_err(SplitError::from)?).filter(|f| f.kind == "poisson"))
}

fn plan_of(dir: &Path) -> SplitResult<PartitionPlan> {
    let path = dir.join("plan.json");
    PartitionPlan::from_json(&std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?)
}

/// What the firmware keeps per link of a run: two datagrams sent, one that came early, and the one being made
/// (`v2link_t` in `node-esp32/main/node_v2.c`, which refuses to compile when it is larger).
pub const LINK_BYTES: u64 = 5952;

/// The record of a file with the bytes `bytes`.
fn record(part: usize, bytes: &[u8]) -> SplitResult<BoardFile> {
    let declared = module_memory(bytes)?.linear;
    let links = read_part_module(bytes)?.links.len() as u64 * LINK_BYTES;
    Ok(BoardFile { path: name(part), sha256: sha256_hex(bytes), declared, code: counted_code(solver_of(bytes)?.len() as u64), links })
}

/// Per device the bytes that a part may use, by the directory's device map and the split's settings.
fn rooms(dir: &Path, plan: &PartitionPlan) -> SplitResult<BTreeMap<String, u64>> {
    let text = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let settings = if dir.join(SETTINGS_FILE).is_file() { Some(text(SETTINGS_FILE)?) } else { None };
    let share = split_settings(plan, settings.as_deref())?.unwrap_or_default().matcher.memory_share;
    Ok(rooms_in(&crate::resource::Resource::parse(&text("resource.yaml")?)?, share))
}

fn rooms_in(resource: &crate::resource::Resource, (num, den): (u64, u64)) -> BTreeMap<String, u64> {
    resource.devices.iter().map(|d| (d.id.clone(), (u128::from(d.memory_bytes) * u128::from(num) / u128::from(den.max(1))) as u64)).collect()
}

fn fits(part: usize, device: &str, needs: &BoardFile, room: u64) -> SplitResult<()> {
    if needs.total() <= room {
        return Ok(());
    }
    let mut e = SplitError::infeasible_memory(needs.total(), room);
    e.message = format!(
        "part {part} on {device} needs {} bytes on the board: {} that its solver declares, {} for its code and {} for its links; {device} may use {room}. Give it fewer units, more devices, or a smaller model",
        needs.total(), needs.declared, needs.code, needs.links
    );
    Err(e)
}

/// `E_INFEASIBLE_MEMORY` when a board of `plan` has no room for any small model, whatever its weights will be.
pub(crate) fn room_for_the_smallest(plan: &PartitionPlan, resource: &crate::resource::Resource, share: (u64, u64)) -> SplitResult<()> {
    let boards: Vec<_> = plan.parts.iter().filter(|p| p.target.0 == "mcu").collect();
    if plan.mode != "exact" || boards.is_empty() {
        return Ok(());
    }
    // (a build of this library without the solvers makes no files)
    let Some(solver) = small_model_solvers().ok().and_then(|s| s.first().copied()) else { return Ok(()) };
    let least = BoardFile { path: String::new(), sha256: String::new(), declared: module_memory(solver)?.linear, code: counted_code(solver.len() as u64), links: if plan.parts.len() > 1 { LINK_BYTES } else { 0 } };
    let rooms = rooms_in(resource, share);
    boards.iter().try_for_each(|p| fits(p.id, &p.device, &least, rooms.get(&p.device).copied().unwrap_or(0)))
}

/// For an output directory that is complete but not yet in its place: writes the files of `plan` for boards and returns their
/// records, per part. `None` when there are none to record. `E_INFEASIBLE_MEMORY` when one needs more than its board may use.
pub(crate) fn place(staged: &StagedDir, plan: &PartitionPlan) -> SplitResult<Option<Vec<Option<BoardFile>>>> {
    let dir = staged.path();
    let had = plan.parts.iter().any(|p| p.board_file.is_some());
    let none = || Ok(had.then(|| plan.parts.iter().map(|_| None).collect()));
    let modules = match made(dir, plan) {
        Ok(Some(modules)) => modules,
        // ([`text`] says why)
        Ok(None) | Err(_) => return none(),
    };
    let rooms = rooms(dir, plan)?;
    let mut out: Vec<Option<BoardFile>> = plan.parts.iter().map(|_| None).collect();
    for m in &modules {
        let (r, device) = (record(m.part, &m.bytes)?, &plan.parts[m.part].device);
        fits(m.part, device, &r, rooms.get(device).copied().unwrap_or(0))?;
        staged.write(&r.path, &m.bytes)?;
        out[m.part] = Some(r);
    }
    Ok(Some(out))
}

/// What the command prints about the files of the output directory `dir`: a line per file, or why there are none.
pub fn text(dir: &Path) -> SplitResult<String> {
    let plan = plan_of(dir)?;
    let mut text = String::new();
    for p in &plan.parts {
        if let Some(f) = &p.board_file {
            text += &format!("part {} on {}: {} for the board, which needs {} bytes of memory for it: {} declared, {} for its code and {} for its links\n", p.id, p.device, f.path, f.total(), f.declared, f.code, f.links);
        }
    }
    if text.is_empty() {
        return Ok(made(dir, &plan).err().map_or(String::new(), |e| format!("note: no files for the parts on microcontrollers: {}\n", e.message)));
    }
    if plan.global.is_some() {
        text += "note: the boards' files run together with the global model or component on a computer (dyne-split-boards)\n";
    }
    Ok(text)
}

/// For a plan made again to be compared with `plan`: the records of files, which [`check`] compares with the files.
pub(crate) fn taken_over(plan: &PartitionPlan, made: &mut PartitionPlan) {
    plan.parts.iter().zip(&mut made.parts).for_each(|(p, m)| m.board_file.clone_from(&p.board_file));
}

/// Whether the files that `plan` records are there, are those of its parts and fit: every part's configuration is the same, and
/// the solver in the file, which may be of another build, starts with it. `E_PLAN_INVALID` otherwise. A plan that records none
/// was made without files.
pub fn check(dir: &Path, plan: &PartitionPlan) -> SplitResult<()> {
    if plan.parts.iter().all(|p| p.board_file.is_none()) {
        return Ok(());
    }
    let invalid = |file: &str, why: String| SplitError::plan_invalid("REQ-OPS-2", file, why);
    let modules = match made(dir, plan) {
        Ok(m) => m.unwrap_or_default(),
        Err(e) => return Err(invalid(FOLDER, format!("the plan names files for boards, and it gives none: {}", e.message))),
    };
    let rooms = rooms(dir, plan)?;
    for p in &plan.parts {
        let (said, module) = match (&p.board_file, modules.iter().find(|m| m.part == p.id)) {
            (None, None) => continue,
            (Some(said), Some(m)) => (said, m),
            (said, _) => return Err(invalid(&format!("parts[{}].board_file", p.id), format!("the plan names {} file for a board, and the part {} one", if said.is_some() { "a" } else { "no" }, if said.is_some() { "has not" } else { "has" }))),
        };
        let file = name(p.id);
        if said.path != file {
            return Err(invalid(&format!("parts[{}].board_file.path", p.id), format!("{}, and not {file}", said.path)));
        }
        let bytes = std::fs::read(dir.join(&file)).map_err(|e| invalid(&file, format!("it cannot be read: {e}")))?;
        let (got, want) = (section_of(&bytes).map_err(|e| invalid(&file, e.message))?, section_of(&module.bytes)?);
        if got != want || sha256_hex(&bytes) != said.sha256 {
            return Err(invalid(&file, "it is not the file of this part of the plan".to_string()));
        }
        if record(p.id, &bytes)? != *said {
            return Err(invalid(&format!("parts[{}].board_file.memory", p.id), format!("it is not what {file} needs")));
        }
        fits(p.id, &p.device, said, rooms.get(&p.device).copied().unwrap_or(0)).map_err(|e| SplitError::plan_invalid("REQ-SP-5", format!("parts[{}].board_file.memory", p.id), e.message))?;
        crate::boards_sim::start_board(solver_of(&bytes)?, &read_part_module(&bytes)?).map_err(|e| invalid(&file, format!("its solver does not start: {e:?}")))?;
    }
    Ok(())
}
