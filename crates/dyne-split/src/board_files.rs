//! The files for microcontrollers that `dyne partition` writes beside a plan whose parts do not run alone (issue #628).
//!
//! A part of a heat, wave or flow problem is a file by itself, and the plan names it ([`crate::part_module`]). The small models
//! of a converted model ([`crate::sn::boards`]) and the parts of a Poisson problem ([`crate::poisson_boards`]) run together
//! with a global model or component on another device. Their plans keep naming the parts' descriptions, or nothing, and the
//! files for boards are in a folder of their own, `boards/part-NNNN.wasm`, one per part on a microcontroller.
//!
//! The input in the files of a converted model is that of `dyne run` without options; `dyne-split-boards` writes files with
//! another one, and the boards' messages for either. **The plan does not count the memory these files ask for.** A split that
//! boards cannot take is made all the same, and the command says why it has no files.
//!
//! The files follow from the other files of the directory. So `dyne verify` makes them again and compares what they say, and
//! `dyne replace` writes them anew.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::format;
use std::path::Path;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::commands::RunSettings;
use crate::error::{SplitError, SplitResult};
use crate::part_module::{read_part_module, section_of, solver_of, PartModule};
use crate::plan::PartitionPlan;
use crate::sn::boards::BoardModels;
use crate::sn::run::Loaded;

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

/// Writes the files of the plan in `dir`, in place of those that are there, and returns a line per file, or one line that says
/// why there are none. Only a file that cannot be written is an error.
pub fn write(dir: &Path) -> SplitResult<String> {
    let folder = dir.join(FOLDER);
    // (only files of these names: somebody else's folder may have had this name before the split)
    if folder.is_dir() {
        for entry in std::fs::read_dir(&folder).map_err(|e| SplitError::io(&folder, &e))? {
            let path = entry.map_err(|e| SplitError::io(&folder, &e))?.path();
            if path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("part-") && n.ends_with(".wasm")) {
                std::fs::remove_file(&path).map_err(|e| SplitError::io(&path, &e))?;
            }
        }
    }
    let plan = plan_of(dir)?;
    let modules = match made(dir, &plan) {
        Ok(None) => return Ok(String::new()),
        Ok(Some(modules)) => modules,
        Err(e) => return Ok(format!("note: no files for the parts on microcontrollers: {}\n", e.message)),
    };
    std::fs::create_dir_all(&folder).map_err(|e| SplitError::io(&folder, &e))?;
    let mut text = String::new();
    for m in &modules {
        let path = dir.join(name(m.part));
        std::fs::write(&path, &m.bytes).map_err(|e| SplitError::io(&path, &e))?;
        text += &format!("part {} on {}: {} ({} bytes) for the board\n", m.part, plan.parts[m.part].device, name(m.part), m.bytes.len());
    }
    if plan.global.is_some() {
        text += "note: the boards' files run together with the global model or component on a computer (dyne-split-boards)\n";
    }
    Ok(text)
}

/// Writes the files again if the directory has some: after a part of it was changed.
pub fn renew(dir: &Path) -> SplitResult<String> {
    if !dir.join(FOLDER).is_dir() {
        return Ok(String::new());
    }
    write(dir)
}

/// Whether the files in `dir`, if it has any, are those of its plan: every part's configuration is the same, and the solver in
/// the file, which may be of another build, starts with it. `E_PLAN_INVALID` otherwise.
pub fn check(dir: &Path, plan: &PartitionPlan) -> SplitResult<()> {
    if !dir.join(FOLDER).is_dir() {
        return Ok(());
    }
    let invalid = |file: &str, why: String| SplitError::plan_invalid("REQ-OPS-2", file, why);
    let modules = match made(dir, plan) {
        Ok(m) => m.unwrap_or_default(),
        Err(e) => return Err(invalid(FOLDER, format!("there are files for boards, and this plan gives none: {}", e.message))),
    };
    for m in &modules {
        let file = name(m.part);
        let bytes = std::fs::read(dir.join(&file)).map_err(|e| invalid(&file, format!("it cannot be read: {e}")))?;
        let (got, want) = (section_of(&bytes).map_err(|e| invalid(&file, e.message))?, section_of(&m.bytes)?);
        if got != want {
            return Err(invalid(&file, "it is not the file of this part of the plan".to_string()));
        }
        crate::boards_sim::start_board(solver_of(&bytes)?, &read_part_module(&bytes)?).map_err(|e| invalid(&file, format!("its solver does not start: {e:?}")))?;
    }
    Ok(())
}
