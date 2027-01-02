//! Parts that run `crates/motion-actor` on boards: constant-velocity prediction, one area per board (issue #656).
//!
//! The solver makes its own moving picture with something in nearly every patch, so that no sensors are needed and the
//! search has as much to do as it can have. In the synchronous mode the result of every board is known before the run, from the
//! same files run here. By the clock ([`Clock`]) it depends on which messages came when; every board then records what it took,
//! and [`replay`] computes the steps again from the records.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::{BTreeMap, BTreeSet};
use std::format;
use std::string::String;
use std::vec::Vec;

use dyne_wire::abi::motion::*;
use dyne_wire::abi::split::CFG_CLEAR;

use crate::board::{crc32, BoardConfig};
use crate::error::SplitError;
use crate::part_boards::{message, PartBoard};
use crate::part_module::{module_with, motion_solver, section_of, PartModule};
use crate::peer::Node;
use crate::sn::boards::PartNode;
use crate::sn::feed::Feed;

/// Width and height of a board's area in patches: the largest of the demonstration's.
const SIDE: usize = 5;
/// The most boards.
pub const MOST_BOARDS: usize = 6;
/// The demonstration's areas for six boards: first column, first row, width, height, in patches.
const SIX: [[usize; 4]; 6] = [[0, 0, 5, 5], [5, 0, 4, 5], [9, 0, 5, 5], [0, 5, 5, 4], [5, 5, 4, 4], [9, 5, 5, 4]];

/// The room for `n` boards, and their areas: beside each other, and for six boards the demonstration's.
fn areas(n: usize) -> ((usize, usize), Vec<[usize; 4]>) {
    if n == 6 { ((14, 9), SIX.to_vec()) } else { ((n * SIDE, SIDE), (0..n).map(|p| [p * SIDE, 0, SIDE, SIDE]).collect()) }
}

/// The areas that touch area `p`, corners too: the number of the link, which both ends have, and the other part.
fn beside(areas: &[[usize; 4]], p: usize) -> Vec<(u32, usize)> {
    let near = |a: usize, aw: usize, b: usize, bw: usize| a <= b + bw && b <= a + aw;
    let [x, y, w, h] = areas[p];
    let touches = |&[a, b, c, d]: &[usize; 4]| near(x, w, a, c) && near(y, h, b, d);
    (0..areas.len()).filter(|&q| q != p && touches(&areas[q])).map(|q| ((p.min(q) * MOST_BOARDS + p.max(q)) as u32, q)).collect()
}

/// Steps by the clock, without waiting for neighbours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    pub period_ms: u32,
    /// How long a board waits for its neighbours' messages.
    pub wait_ms: u32,
    /// When step 0 begins: microseconds of the boards' synchronised time.
    pub t0_us: u64,
}

/// What a trial runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trial {
    pub steps: u64,
    /// Rows of cells compared per step at most; `None`: every shift of every patch in full.
    pub limit: Option<u32>,
    /// `None`: the synchronous mode.
    pub clock: Option<Clock>,
    /// The boards take the cells that are given to them at every step (`dyne_input_put` of the firmware) in place of the moving picture.
    /// The checksums and instructions are then those of an empty room, which nobody has to report.
    pub live: bool,
}

/// The files of a trial, what every board needs and must report, and the WebAssembly instructions of `dyne_step` in one
/// step, on average, per board.
#[derive(Clone, Debug)]
pub struct Made {
    pub modules: Vec<PartModule>,
    pub boards: Vec<PartBoard>,
    pub instructions: Vec<u64>,
}

/// A trial on `devices`, one area each in this order. By the clock the expected checksums are those of a run in which all
/// messages come in time, which a board need not have.
pub fn trial(devices: &[String], addresses: &BTreeMap<String, String>, trial: Trial, generation: u32) -> Result<Made, SplitError> {
    let n = devices.len();
    if n == 0 || n > MOST_BOARDS {
        return Err(SplitError::bad_input("devices", format!("{n} boards: this trial takes 1 to {MOST_BOARDS}")));
    }
    if trial.steps == 0 || trial.steps > u64::from(u32::MAX) || trial.limit == Some(0) {
        return Err(SplitError::bad_input("steps, limit", "both are at least 1"));
    }
    let address = |p: usize| addresses.get(&devices[p]).ok_or_else(|| SplitError::bad_input("addresses", format!("the device {} has none", devices[p])));
    let ((width, height), areas) = areas(n);
    let mut modules = Vec::with_capacity(n);
    for p in 0..n {
        let links = beside(&areas, p);
        let mut cfg: Vec<(u32, usize)> = Vec::from([
            (CFG_CLEAR, 0), (CFG_ROOM_W, width), (CFG_ROOM_H, height), (CFG_BACK, 5), (CFG_STEP_MS, 100),
            (CFG_OLDEST, 10), (CFG_OLDEST_SHIFT, 3), (CFG_LIMIT, trial.limit.unwrap_or(0) as usize), (CFG_FULL, trial.limit.is_none().into()), (CFG_TEST_PICTURE, usize::from(!trial.live)),
        ]);
        for q in std::iter::once(p).chain(links.iter().map(|l| l.1)) {
            cfg.extend(areas[q].map(|x| (CFG_AREA, x)));
        }
        let config = BoardConfig {
            idx: p,
            json: String::new(),
            expected_crc32: 0,
            own: { let [x, y, w, h] = areas[p]; (y..y + h).flat_map(|y| (x..x + w).map(move |x| y * width + x)).collect() },
            links,
            cfg: cfg.into_iter().map(|(k, v)| (k, v as f64)).collect(),
        };
        modules.push(module_with(motion_solver()?, &config));
    }
    let (values, instructions) = run(&modules, &areas, trial.steps)?;
    let everybody = (0..n).map(|p| address(p).cloned()).collect::<Result<Vec<String>, SplitError>>()?;
    let feed = Feed { uses: trial.steps, period_ms: 0 };
    let mut boards = Vec::with_capacity(n);
    for (p, m) in modules.iter().enumerate() {
        let peers = beside(&areas, p).into_iter().map(|(_, q)| Ok((q, address(q)?.clone()))).collect::<Result<Vec<_>, SplitError>>()?;
        boards.push(PartBoard {
            part: p,
            device: devices[p].clone(),
            on_board: true,
            file: m.path.clone(),
            message: {
                let text = message(generation, trial.steps, p, section_of(&m.bytes)?, &peers, trial.live.then_some((&feed, &everybody[..])));
                trial.clock.map_or(text.clone(), |c| text.replacen(",\"mode\"", &format!(",\"clock\":{{\"period_ms\":{},\"wait_ms\":{},\"t0_us\":{},\"log\":true}},\"mode\"", c.period_ms, c.wait_ms, c.t0_us), 1))
            },
            expected_crc32: crc32(&values[p]),
        });
    }
    Ok(Made { modules, boards, instructions })
}

/// Runs the files here, all in step: every board's values at the end, and its instructions per step.
fn run(modules: &[PartModule], areas: &[[usize; 4]], steps: u64) -> Result<(Vec<Vec<f64>>, Vec<u64>), SplitError> {
    let mut nodes = modules.iter().map(|m| PartNode::new(&m.bytes)).collect::<Result<Vec<_>, _>>()?;
    for _ in 0..steps {
        let sent = nodes.iter_mut().map(Node::outbox).collect::<Result<Vec<_>, _>>()?;
        for (from, messages) in sent.iter().enumerate() {
            for (link, m) in messages {
                nodes[other_end(areas, from, *link)].inbox(*link, m)?;
            }
        }
        nodes.iter_mut().try_for_each(Node::step)?;
    }
    let instructions = nodes.iter().map(|n| n.instructions / steps).collect();
    Ok((nodes.iter_mut().map(PartNode::values).collect::<Result<_, _>>()?, instructions))
}

fn other_end(areas: &[[usize; 4]], from: usize, link: u32) -> usize {
    beside(areas, from).into_iter().find(|l| l.0 == link).map_or(from, |l| l.1)
}

/// What a board published after a step by the clock (`dyne/node/<part>/step`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub step: u32,
    /// The first step since the board started.
    pub first: bool,
    /// The messages the solver got, in order, as `(link, step)`: before the step began, and before it was computed.
    pub took: [Vec<(u32, u32)>; 2],
    pub crc32: u32,
}

impl Record {
    pub fn from_json(text: &str) -> Result<Record, SplitError> {
        use crate::json::Value;
        let bad = || SplitError::bad_input("record", format!("not the record of a step: {text}"));
        let v = crate::json::parse(text).map_err(|_| bad())?;
        let number = |v: Option<&Value>| v.and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok());
        let lists = v.get("took").and_then(Value::as_arr).ok_or_else(bad)?;
        let list = |l: &Value| l.as_arr()?.iter().map(|m| { let m = m.as_arr()?; Some((number(m.first())?, number(m.get(1))?)) }).collect::<Option<Vec<_>>>();
        let took: Vec<Vec<(u32, u32)>> = lists.iter().map(list).collect::<Option<_>>().ok_or_else(bad)?;
        let crc32 = v.get("crc32").and_then(Value::as_str).and_then(|t| u32::from_str_radix(t.strip_prefix("0x")?, 16).ok()).ok_or_else(bad)?;
        Ok(Record { step: number(v.get("step")).ok_or_else(bad)?, first: number(v.get("first")) == Some(1), took: took.try_into().map_err(|_| bad())?, crc32 })
    }
}

/// What [`replay`] found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Replayed {
    /// Steps whose checksum is that of the computation here, and steps whose checksum is another.
    pub equal: u64,
    pub different: u64,
    /// Steps that cannot be computed again, because a message comes from a step without a record.
    pub unknown: u64,
}

/// Computes the steps of a trial by the clock again, from every board's records in their order (`records[p]`: part `p`), and
/// compares the checksums. The test picture is the only input, so nothing else is needed.
///
/// A board that is switched off within a step has sent its cells and published no record. Cells come from the board's own
/// picture alone, so the ones that others say they got from such a step are computed here without one.
pub fn replay(modules: &[PartModule], records: &[Vec<Record>]) -> Result<Replayed, SplitError> {
    let (_, areas) = areas(modules.len());
    // the messages that were sent: (from, link, call)
    let mut sent: BTreeMap<(usize, u32, u32), Vec<u8>> = BTreeMap::new();
    let mut nodes: Vec<Option<PartNode>> = modules.iter().map(|_| None).collect();
    // per board: its place in the records, and the phase of that step (0: not begun)
    let mut at = std::vec![(0usize, 0usize); modules.len()];
    // the steps of every board that others have a message of
    let mut asked: Vec<BTreeSet<u32>> = std::vec![BTreeSet::new(); modules.len()];
    for (p, r) in records.iter().enumerate().flat_map(|(p, list)| list.iter().map(move |r| (p, r))) {
        for &(link, step) in r.took.iter().flatten() {
            asked[other_end(&areas, p, link)].insert(step);
        }
    }
    let mut out = Replayed::default();
    loop {
        let mut moved = false;
        for p in 0..modules.len() {
            while let Some(r) = records[p].get(at[p].0) {
                let phase = at[p].1;
                let came: Option<Vec<(u32, &Vec<u8>)>> = r.took[phase].iter().map(|&(link, call)| Some((link, sent.get(&(other_end(&areas, p, link), link, call))?))).collect();
                let Some(came) = came else { break };
                moved = true;
                if r.first && phase == 0 {
                    nodes[p] = Some(PartNode::by_clock(&modules[p].bytes)?);
                }
                let Some(node) = &mut nodes[p] else {
                    // (a board whose first record is missing)
                    out.unknown += 1;
                    at[p] = (at[p].0 + 1, 0);
                    continue;
                };
                for (link, m) in came {
                    node.inbox(link, m)?;
                }
                if phase == 0 {
                    node.set_step(u64::from(r.step))?;
                    for (link, m) in node.outbox()? {
                        sent.insert((p, link, r.step), m);
                    }
                    at[p].1 = 1;
                } else {
                    node.step()?;
                    let same = crc32(&node.values()?) == r.crc32;
                    (out.equal, out.different) = (out.equal + u64::from(same), out.different + u64::from(!same));
                    at[p] = (at[p].0 + 1, 0);
                    // the end of a run: a step that was begun after it
                    let next = records[p].get(at[p].0);
                    if next.is_none_or(|n| n.first) {
                        let until = next.map_or(u32::MAX, |n| n.step);
                        if let Some(&step) = asked[p].range(r.step + 1..until.max(r.step + 1)).next() {
                            node.set_step(u64::from(step))?;
                            for (link, m) in node.outbox()? {
                                sent.insert((p, link, step), m);
                            }
                        }
                    }
                }
            }
        }
        if !moved {
            break;
        }
    }
    out.unknown += records.iter().zip(&at).map(|(r, a)| (r.len() - a.0) as u64).sum::<u64>();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trial_is_the_same_with_and_without_the_short_search() {
        let devices: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
        let addresses = devices.iter().enumerate().map(|(i, d)| (d.clone(), format!("10.0.0.{}:4210", i + 1))).collect();
        let of = |limit| trial(&devices, &addresses, Trial { steps: 2, limit, clock: None, live: false }, 1).unwrap();
        let (full, short, limited) = (of(None), of(Some(1_000_000)), of(Some(700)));
        let results = |m: &Made| m.boards.iter().map(|b| b.expected_crc32).collect::<Vec<_>>();
        assert_eq!(results(&full), results(&short));
        assert_ne!(results(&full), results(&limited), "the limit is reached");
        std::println!("instructions per step: in full {:?}, at most 700 rows {:?}", full.instructions, limited.instructions);
        assert!(limited.instructions.iter().all(|&n| n < 150_000) && full.instructions.iter().all(|&n| n > 4_000_000));
        assert!(trial(&devices[..1], &addresses, Trial { steps: 2, limit: Some(0), clock: None, live: false }, 1).is_err());
        assert!(trial(&devices, &BTreeMap::new(), Trial { steps: 1, limit: Some(9), clock: None, live: false }, 1).is_err(), "no addresses");
        // the cells come from the boards' firmware: the files have no picture, and the messages ask for input
        let live = trial(&devices, &addresses, Trial { steps: 2, limit: Some(9), clock: None, live: true }, 1).unwrap();
        for (m, b) in live.modules.iter().zip(&live.boards) {
            assert!(crate::part_module::read_part_module(&m.bytes).unwrap().cfg.contains(&(CFG_TEST_PICTURE, 0.0)));
            assert!(b.message.contains("\"input\":{\"live\":true,\"period_ms\":0"), "{}", b.message);
        }
    }
}
