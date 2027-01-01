//! Parts that measure `crates/motion-actor` on boards: constant-velocity prediction, one area per board (issue #656).
//!
//! The solver makes its own moving picture with something in nearly every patch, so that no sensors are needed and the
//! search has as much to do as it can have. The result of every board is known before the run, from the same files run here.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::format;
use std::string::String;
use std::vec::Vec;

use dyne_wire::abi::motion::*;
use dyne_wire::abi::split::{CFG_CLEAR, CFG_SUBSTEPS};

use crate::board::{crc32, BoardConfig};
use crate::error::SplitError;
use crate::part_boards::{message, PartBoard};
use crate::part_module::{module_with, motion_solver, section_of, PartModule};
use crate::peer::Node;
use crate::sn::boards::PartNode;

/// Width and height of a board's area in patches: the largest of the demonstration's.
const SIDE: usize = 5;
/// The most boards: the room of the solver has room for so many areas.
pub const MOST_BOARDS: usize = 5;

/// What a trial runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trial {
    pub steps: u64,
    /// Rows of cells compared per step at most; `None`: every shift of every patch in full.
    pub limit: Option<u32>,
}

/// The files of a trial, what every board needs and must report, and the WebAssembly instructions of `dyne_step` in one
/// step, on average, per board.
#[derive(Clone, Debug)]
pub struct Made {
    pub modules: Vec<PartModule>,
    pub boards: Vec<PartBoard>,
    pub instructions: Vec<u64>,
}

/// A trial on `devices`, whose areas are beside each other in this order.
pub fn trial(devices: &[String], addresses: &BTreeMap<String, String>, trial: Trial, generation: u32) -> Result<Made, SplitError> {
    let n = devices.len();
    if n == 0 || n > MOST_BOARDS {
        return Err(SplitError::bad_input("devices", format!("{n} boards: this trial takes 1 to {MOST_BOARDS}")));
    }
    if trial.steps == 0 || trial.steps > u64::from(u32::MAX / 2) || trial.limit == Some(0) {
        return Err(SplitError::bad_input("steps, limit", "both are at least 1"));
    }
    let address = |p: usize| addresses.get(&devices[p]).ok_or_else(|| SplitError::bad_input("addresses", format!("the device {} has none", devices[p])));
    let mut modules = Vec::with_capacity(n);
    for p in 0..n {
        // (a link has the number of the board on its left)
        let links: Vec<(u32, usize)> = [p.checked_sub(1).map(|q| (q as u32, q)), (p + 1 < n).then_some((p as u32, p + 1))].into_iter().flatten().collect();
        let mut cfg: Vec<(u32, usize)> = Vec::from([
            (CFG_CLEAR, 0), (CFG_SUBSTEPS, 2), (CFG_ROOM_W, n * SIDE), (CFG_ROOM_H, SIDE), (CFG_BACK, 5), (CFG_STEP_MS, 100),
            (CFG_OLDEST, 10), (CFG_OLDEST_SHIFT, 3), (CFG_LIMIT, trial.limit.unwrap_or(0) as usize), (CFG_FULL, trial.limit.is_none().into()), (CFG_TEST_PICTURE, 1),
        ]);
        for q in std::iter::once(p).chain(links.iter().map(|l| l.1)) {
            cfg.extend([q * SIDE, 0, SIDE, SIDE].map(|x| (CFG_AREA, x)));
        }
        let config = BoardConfig {
            idx: p,
            json: String::new(),
            expected_crc32: 0,
            own: (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| y * n * SIDE + p * SIDE + x)).collect(),
            links,
            cfg: cfg.into_iter().map(|(k, v)| (k, v as f64)).collect(),
        };
        modules.push(module_with(motion_solver()?, &config));
    }
    let (values, instructions) = run(&modules, trial.steps)?;
    let mut boards = Vec::with_capacity(n);
    for (p, m) in modules.iter().enumerate() {
        let peers = [p.checked_sub(1), Some(p + 1).filter(|&q| q < n)].into_iter().flatten().map(|q| Ok((q, address(q)?.clone()))).collect::<Result<Vec<_>, SplitError>>()?;
        address(p)?;
        boards.push(PartBoard {
            part: p,
            device: devices[p].clone(),
            on_board: true,
            file: m.path.clone(),
            message: message(generation, trial.steps, p, section_of(&m.bytes)?, &peers, None),
            expected_crc32: crc32(&values[p]),
        });
    }
    Ok(Made { modules, boards, instructions })
}

/// Runs the files here, all calls in step: every board's values at the end, and its instructions per step.
fn run(modules: &[PartModule], steps: u64) -> Result<(Vec<Vec<f64>>, Vec<u64>), SplitError> {
    let mut nodes = modules.iter().map(|m| PartNode::new(&m.bytes)).collect::<Result<Vec<_>, _>>()?;
    for _ in 0..2 * steps {
        let sent = nodes.iter_mut().map(Node::outbox).collect::<Result<Vec<_>, _>>()?;
        for (from, messages) in sent.iter().enumerate() {
            for (link, m) in messages {
                let to = if *link as usize == from { from + 1 } else { from - 1 };
                nodes[to].inbox(*link, m)?;
            }
        }
        nodes.iter_mut().try_for_each(Node::step)?;
    }
    let instructions = nodes.iter().map(|n| n.instructions / steps).collect();
    Ok((nodes.iter_mut().map(PartNode::values).collect::<Result<_, _>>()?, instructions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trial_is_the_same_with_and_without_the_short_search() {
        let devices: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
        let addresses = devices.iter().enumerate().map(|(i, d)| (d.clone(), format!("10.0.0.{}:4210", i + 1))).collect();
        let of = |limit| trial(&devices, &addresses, Trial { steps: 2, limit }, 1).unwrap();
        let (full, short, limited) = (of(None), of(Some(1_000_000)), of(Some(700)));
        let results = |m: &Made| m.boards.iter().map(|b| b.expected_crc32).collect::<Vec<_>>();
        assert_eq!(results(&full), results(&short));
        assert_ne!(results(&full), results(&limited), "the limit is reached");
        std::println!("instructions per step: in full {:?}, at most 700 rows {:?}", full.instructions, limited.instructions);
        assert!(limited.instructions.iter().all(|&n| n < 220_000) && full.instructions.iter().all(|&n| n > 4_000_000));
        assert!(trial(&devices[..1], &addresses, Trial { steps: 2, limit: Some(0) }, 1).is_err());
        assert!(trial(&devices, &BTreeMap::new(), Trial { steps: 1, limit: Some(9) }, 1).is_err(), "no addresses");
    }
}
