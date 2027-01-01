//! What each microcontroller needs to run its part of a plan on the firmware `node-esp32`, and what it must report
//! (issue #573).
//!
//! The configuration of a part is in the part's own file ([`crate::part_module`]), and the firmware reads it there. What
//! the file cannot know is which board has which address and how many steps to run. [`part_boards`] writes that as one
//! short message per board, from the plan's directory:
//!
//! ```text
//! {"gen":1,"cluster":{"steps":40,"step_period_ms":0},"node":{"idx":P},
//!  "part":{"crc32":C,"peers":[{"part":Q,"peer":"192.168.50.31:4210"}]},"mode":{"field_every":0,"rt_every":100}}
//! ```
//!
//! `C` is the CRC-32 of the configuration in the part's file: a board that holds another part, or a part of another plan,
//! refuses the message. The expected result is the CRC-32 of the part's values at the end, from `dyne run` of the same
//! directory, which is compared with the run on one device first. So a board that reports it has the bits of one device.
//!
//! **A converted model** (`dyne partition --ai-mode structure-native`, issue #574) has files for boards only once its input is
//! known: [`small_model_boards`] makes them ([`crate::sn::boards`]), with the messages and the expected results. Its global
//! model runs on a larger device, which [`join`]s the boards' run over the network, and so does a small model that the plan puts
//! on a larger device. The addresses then name the device of the global model too, as `global`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::format;
use std::path::Path;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::board::crc32;
use crate::commands::{run_verified, RunSettings};
use crate::error::SplitError;
use crate::part_module::{read_part_module, section_of};
use crate::peer::{take_part, Node, Traffic, Waits};
use crate::plan::PartitionPlan;
use crate::sn::boards::{one_device, BoardModels};
use crate::sn::feed::{replay, Feed, Record, Replayed};
use crate::sn::run::Loaded;

/// One board's part of a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartBoard {
    pub part: usize,
    /// The device of the plan's device map.
    pub device: String,
    /// Whether it is a microcontroller; a part on a larger device runs there ([`join`]).
    pub on_board: bool,
    /// The part's file, relative to the plan's directory.
    pub file: String,
    /// The message for `dyne/cfg/<board>`.
    pub message: String,
    /// The CRC-32 the board must report at the end (`"crc32"` in its status).
    pub expected_crc32: u32,
}

/// Reads the boards' addresses: one line per device, its name in the device map and `ip:port`; `#` starts a comment.
pub fn read_addresses(text: &str) -> Result<BTreeMap<String, String>, SplitError> {
    let mut out = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let bad = |why: &str| SplitError::bad_input(format!("addresses, line {}", n + 1), why);
        let words: Vec<&str> = line.split_whitespace().collect();
        let [device, address] = words[..] else { return Err(bad("expected a device and its address, ip:port")) };
        if address.parse::<std::net::SocketAddrV4>().is_err() {
            return Err(bad("the address is not an IPv4 address with a port"));
        }
        if out.insert(device.to_string(), address.to_string()).is_some() {
            return Err(bad("this device has an address already"));
        }
    }
    Ok(out)
}

/// The messages and expected results of every part of the plan in `dir` for `steps` steps (`None`: the problem's).
/// `generation` is the number the boards repeat in their answer.
///
/// `E_MODE_UNSUPPORTED` for a plan that does not run in the synchronous mode or has a part without a file of its own;
/// `E_BAD_INPUT` when a board has no address; the errors of `dyne run` otherwise.
pub fn part_boards(dir: &Path, addresses: &BTreeMap<String, String>, steps: Option<u64>, generation: u32) -> Result<Vec<PartBoard>, SplitError> {
    let path = dir.join("plan.json");
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?)?;
    if plan.mode != "exact" {
        return Err(SplitError::mode_unsupported(&plan.mode, "the firmware runs the parts of a plan in the synchronous mode only"));
    }
    let run = run_verified(dir, &RunSettings { steps, verify_single: true, ..RunSettings::default() })?;
    if run.equal_to_single != Some(true) {
        return Err(SplitError::plan_invalid("REQ-MAP-3", "parts", "the split run does not have the values of the run on one device"));
    }
    if run.steps == 0 || run.steps > u64::from(u32::MAX) {
        return Err(SplitError::bad_input("steps", "the firmware counts steps from 1 to 4294967295"));
    }
    let units: usize = plan.parts.iter().flat_map(|p| &p.units).map(|(a, b)| (b - a + 1) as usize).sum();
    let per_unit = run.values.len() / units.max(1);
    let address = |part: usize| -> Result<&String, SplitError> {
        let device = &plan.parts[part].device;
        addresses.get(device).ok_or_else(|| SplitError::bad_input("addresses", format!("the device {device} (part {part}) has none")))
    };
    let mut out = Vec::with_capacity(plan.parts.len());
    for (i, part) in plan.parts.iter().enumerate() {
        let Some(file) = part.artifact.as_ref().filter(|a| a.ends_with(".wasm")) else {
            return Err(SplitError::mode_unsupported("exact", format!("part {i} on {} has no file for a microcontroller", part.device)));
        };
        address(i)?;
        let path = dir.join(file);
        let bytes = std::fs::read(&path).map_err(|e| SplitError::io(&path, &e))?;
        let config = read_part_module(&bytes)?;
        let mut peers = Vec::with_capacity(config.links.len());
        for &(_, other) in &config.links {
            peers.push((other, address(other)?.clone()));
        }
        let values: Vec<f64> = config.own.iter().flat_map(|&v| run.values[v * per_unit..(v + 1) * per_unit].iter().copied()).collect();
        out.push(PartBoard {
            part: i,
            device: part.device.clone(),
            on_board: part.target.0 == "mcu",
            file: file.clone(),
            message: message(generation, run.steps, i, section_of(&bytes)?, &peers, None),
            expected_crc32: crc32(&values),
        });
    }
    Ok(out)
}

/// The message for the board with part `part`, whose file has the configuration `section`; `peers`: the parts at the
/// other ends of its links and their addresses; `live`: the boards take new input at every use, and the address of every part.
pub(crate) fn message(generation: u32, steps: u64, part: usize, section: &[u8], peers: &[(usize, String)], live: Option<(&Feed, &[String])>) -> String {
    let peers: Vec<String> = peers.iter().map(|(q, at)| format!("{{\"part\":{q},\"peer\":\"{at}\"}}")).collect();
    format!(
        "{{\"gen\":{generation},\"cluster\":{{\"steps\":{steps},\"step_period_ms\":0}},\"node\":{{\"idx\":{part}}},\"part\":{{\"crc32\":{},\"peers\":[{}]}}{},\"mode\":{{\"field_every\":0,\"rt_every\":100}}}}",
        dyne_wire::envelope::crc32(section),
        peers.join(","),
        live.map_or(String::new(), |(l, all)| format!(",\"input\":{{\"live\":true,\"period_ms\":{},\"log\":true,\"boards\":[{}]}}", l.period_ms, all.iter().map(|a| format!("\"{a}\"")).collect::<Vec<_>>().join(",")))
    )
}

/// The name of the global model's device in the addresses.
pub const GLOBAL: &str = "global";

/// A converted model, or a Poisson problem, ready to run on boards and a larger device.
#[derive(Clone, Debug)]
pub struct SharedRun {
    pub models: BoardModels,
    /// Per part its message and its expected checksum; `file` is where the command writes the part's file, and is not in the
    /// plan's directory.
    pub boards: Vec<PartBoard>,
    /// How often the model is used.
    pub uses: u64,
    /// The outputs without a place of the last use, which the global model gives.
    pub free_outputs: Vec<f64>,
    /// The address of every part, then of the global model.
    addresses: Vec<String>,
    /// The boards take new input at every use; then the checksums are those of one use of the input in the files.
    pub live: Option<Feed>,
}

/// The files, messages and expected results for the converted model in `dir`. The input is that of `dyne run` with the same
/// `settings` (`input_seed` or `inputs`), and `steps` the uses of the model. The results are those of the converted model on
/// one device, and the files were run here against them.
pub fn small_model_boards(dir: &Path, addresses: &BTreeMap<String, String>, settings: &RunSettings, generation: u32) -> Result<SharedRun, SplitError> {
    small_models(dir, addresses, settings, generation, None)
}

/// [`small_model_boards`] for a run in which every board takes new input at every use ([`crate::sn::feed`]): `live.uses` uses,
/// for which the input of `settings` is what a place has until it gets its first value. The files were run here for one use
/// of that input. `E_MODE_UNSUPPORTED` if a part is not on a microcontroller.
pub fn live_boards(dir: &Path, addresses: &BTreeMap<String, String>, settings: &RunSettings, generation: u32, live: Feed) -> Result<SharedRun, SplitError> {
    small_models(dir, addresses, settings, generation, Some(live))
}

/// The records of a run of [`live_boards`] (`text`: a line each), computed again on one device ([`crate::sn::feed::replay`]).
/// `settings` are those the boards' files were made with.
pub fn replay_records(dir: &Path, settings: &RunSettings, text: &str) -> Result<Replayed, SplitError> {
    crate::commands::verify(dir)?;
    let loaded = Loaded::from_dir(dir)?;
    let (start, _, _) = crate::sn::run::input(dir, &loaded, settings)?;
    let records: Vec<Record> = text.lines().filter(|l| !l.trim().is_empty()).map(Record::from_line).collect::<Result<_, _>>()?;
    replay(&loaded, &start, records)
}

fn small_models(dir: &Path, addresses: &BTreeMap<String, String>, settings: &RunSettings, generation: u32, live: Option<Feed>) -> Result<SharedRun, SplitError> {
    crate::commands::verify(dir)?;
    let loaded = Loaded::from_dir(dir)?;
    let (x, uses, _) = crate::sn::run::input(dir, &loaded, settings)?;
    if let Some(l) = &live {
        if uses != 1 || l.uses == 0 || l.uses > u64::from(u32::MAX) {
            return Err(SplitError::bad_input("steps", "a run with new input has a number of uses from 1 to 4294967295, and no steps"));
        }
        if loaded.plan.parts.len() > 64 {
            return Err(SplitError::mode_unsupported("exact", "a run with new input has at most 64 boards"));
        }
        if let Some(p) = loaded.plan.parts.iter().position(|p| p.target.0 != "mcu") {
            return Err(SplitError::mode_unsupported("exact", format!("part {p} is on {}, and only microcontrollers take new input at every use", loaded.plan.parts[p].device)));
        }
    }
    let (places, free_outputs) = one_device(&loaded, &x, uses)?;
    let models = BoardModels::new(&loaded, &x)?;
    let at = addresses_of(&loaded.plan, addresses)?;
    let co = loaded.parts[0].values_out;
    let want = |p: usize| loaded.parts[p].places_of(p).iter().flat_map(|&i| places[i * co..(i + 1) * co].iter().copied()).collect();
    shared_run(&loaded.plan, models, at, uses, generation, free_outputs, &want, live)
}

/// The files, messages and expected results for the Poisson problem in `dir` ([`crate::poisson_boards`], issue #575): its parts
/// on the boards, its global component on a larger device. One use is one iteration, and the boards are told as many as the
/// solve on one device needs; the results are those of that solve (the same iteration with the same parts).
pub fn poisson_run(dir: &Path, addresses: &BTreeMap<String, String>, generation: u32) -> Result<SharedRun, SplitError> {
    crate::commands::verify(dir)?;
    let path = dir.join("plan.json");
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?)?;
    let file = crate::problem_file::read_file(&dir.join("problem.toml")).map_err(SplitError::from)?;
    let demand = crate::matching::Demand::from_graph(&crate::dcg::read_file(&dir.join("graph.dcg")).map_err(SplitError::from)?);
    let solve = crate::poisson_boards::PoissonBoards::new(&file, &demand, &plan)?;
    let at = addresses_of(&plan, addresses)?;
    let want = |p: usize| solve.own[p].iter().map(|&v| solve.values[v]).collect();
    shared_run(&plan, solve.models.clone(), at, solve.iterations, generation, Vec::new(), &want, None)
}

/// The address of every part, then of the global model.
fn addresses_of(plan: &PartitionPlan, addresses: &BTreeMap<String, String>) -> Result<Vec<String>, SplitError> {
    let missing = |name: &str| SplitError::bad_input("addresses", format!("{name} has none"));
    let parts = &plan.parts;
    let mut at: Vec<String> = parts.iter().map(|p| addresses.get(&p.device).cloned().ok_or_else(|| missing(&p.device))).collect::<Result<_, _>>()?;
    if let Some(g) = &plan.global {
        // a device with a part as well needs an address of its own for the global model
        let own = addresses.get(&g.device).filter(|_| parts.iter().all(|p| p.device != g.device));
        at.push(addresses.get(GLOBAL).or(own).cloned().ok_or_else(|| missing("the global model (a line `global ip:port`)"))?);
    }
    Ok(at)
}

/// Runs `models` here and compares every part's values with `want`; then the boards' messages.
#[allow(clippy::too_many_arguments)]
fn shared_run(plan: &PartitionPlan, models: BoardModels, at: Vec<String>, uses: u64, generation: u32, free_outputs: Vec<f64>, want: &dyn Fn(usize) -> Vec<f64>, live: Option<Feed>) -> Result<SharedRun, SplitError> {
    let parts = &plan.parts;
    let run = models.run(uses)?;
    let uses = live.as_ref().map_or(uses, |l| l.uses);
    let mut boards = Vec::with_capacity(parts.len());
    for (p, m) in models.modules.iter().enumerate() {
        let want = want(p);
        if !want.iter().zip(&run.values[p]).all(|(a, b)| a.to_bits() == b.to_bits()) || want.len() != run.values[p].len() {
            return Err(SplitError::plan_invalid("REQ-SN-1", format!("parts[{p}]"), "its file does not give the values of the run on one device"));
        }
        let peers: Vec<(usize, String)> = read_part_module(&m.bytes)?.links.iter().map(|&(_, q)| (q, at[q].clone())).collect();
        boards.push(PartBoard { part: p, device: parts[p].device.clone(), on_board: parts[p].target.0 == "mcu", file: m.path.clone(), message: message(generation, uses, p, section_of(&m.bytes)?, &peers, live.as_ref().map(|l| (l, &at[..parts.len()]))), expected_crc32: crc32(&want) });
    }
    Ok(SharedRun { models, boards, uses, free_outputs, addresses: at, live })
}

/// Runs a part's `file` on this computer as a board would, by the `message` the board would get, listening on `port`: for
/// practising a run without boards. The values are the board's; `mode` in the message (reports, lost datagrams) is not followed.
pub fn run_as_board(file: &[u8], message: &str, port: u16, waits: &Waits) -> Result<Joined, SplitError> {
    use crate::json::Value;
    let bad = |why: &str| SplitError::bad_input("message", why);
    let config = read_part_module(file)?;
    let v = crate::json::parse(message).map_err(|e| bad(&format!("{e:?}")))?;
    let number = |v: Option<&Value>| v.and_then(Value::as_u64);
    let part = v.get("part").ok_or_else(|| bad("it has no `part`"))?;
    if number(v.get("node").and_then(|n| n.get("idx"))) != Some(config.idx as u64) || number(part.get("crc32")) != Some(u64::from(dyne_wire::envelope::crc32(section_of(file)?))) {
        return Err(bad(&format!("the file holds part {}, or a part of another plan", config.idx)));
    }
    if v.get("input").is_some() {
        return Err(bad("new input at every use needs a board, or the firmware's code"));
    }
    let steps = number(v.get("cluster").and_then(|c| c.get("steps"))).filter(|&s| s > 0).ok_or_else(|| bad("no number of steps"))?;
    let calls = config.cfg.iter().find(|(k, _)| *k == dyne_wire::abi::split::CFG_SUBSTEPS).map_or(1, |x| x.1 as u64);
    let peers = part.get("peers").and_then(Value::as_arr).unwrap_or(&[]);
    let address = |q: usize| peers.iter().find(|p| number(p.get("part")) == Some(q as u64)).and_then(|p| p.get("peer")?.as_str()?.parse::<std::net::SocketAddr>().ok());
    let links = config.links.iter().map(|&(id, q)| Ok((id, address(q).ok_or_else(|| bad(&format!("no address for part {q}")))?))).collect::<Result<Vec<_>, SplitError>>()?;
    let socket = std::net::UdpSocket::bind(("0.0.0.0", port)).map_err(|e| SplitError::bad_input("port", format!("{port}: {e}")))?;
    let mut node = crate::sn::boards::PartNode::new(file)?;
    let traffic = take_part(&mut node, &socket, &links, config.idx as u32, steps.saturating_mul(calls), waits)?;
    Ok(Joined { values: node.values()?, traffic })
}

impl SharedRun {
    /// Where part `p`'s board takes new input: its address with the next port (`V2_INPUT_PORT` of the firmware).
    pub fn input_address(&self, p: usize) -> Result<std::net::SocketAddr, SplitError> {
        let mut at: std::net::SocketAddr = self.addresses[p].parse().map_err(|e| SplitError::bad_input("addresses", format!("{e}")))?;
        let port = at.port().checked_add(1).ok_or_else(|| SplitError::bad_input("addresses", "the port after a board's must exist"))?;
        at.set_port(port);
        Ok(at)
    }
}

/// What a device that [`join`]ed a run did.
#[derive(Clone, Debug, PartialEq)]
pub struct Joined {
    /// The values it holds at the end: a part's, or the global model's outputs without a place.
    pub values: Vec<f64>,
    pub traffic: Traffic,
}

/// Takes part in the boards' run as `who`: `None` the global model, `Some(p)` the small model of part `p`. Listens on the
/// port of its address and returns when the run is done.
pub fn join(run: &SharedRun, who: Option<usize>, waits: &Waits) -> Result<Joined, SplitError> {
    let me = who.unwrap_or(run.models.global_part);
    if run.live.is_some() && who.is_some() {
        return Err(SplitError::bad_input("--join", "only microcontrollers take new input at every use; this computer can be the global model"));
    }
    let links: Vec<(u32, usize)> = match who {
        Some(p) if p < run.boards.len() => read_part_module(&run.models.modules[p].bytes)?.links,
        Some(p) => return Err(SplitError::bad_input("--join", format!("there is no part {p}"))),
        None => run.models.global_links.clone(),
    };
    let of = |part: usize| run.addresses[part].parse::<std::net::SocketAddr>().map_err(|e| SplitError::bad_input("addresses", format!("{e}")));
    let links = links.into_iter().map(|(id, q)| Ok((id, of(q)?))).collect::<Result<Vec<_>, SplitError>>()?;
    let port = match run.addresses.get(me) {
        Some(_) => of(me)?.port(),
        None => return Err(SplitError::bad_input("--join", "this model has no global model")),
    };
    let socket = std::net::UdpSocket::bind(("0.0.0.0", port)).map_err(|e| SplitError::bad_input("addresses", format!("port {port}: {e}")))?;
    let go = |node: &mut dyn Node| take_part(node, &socket, &links, me as u32, run.uses * run.models.calls, waits);
    match who {
        Some(p) => {
            let mut node = run.models.part_node(p)?;
            let traffic = go(&mut node)?;
            Ok(Joined { values: node.values()?, traffic })
        }
        None => {
            let mut node = run.models.global_node().ok_or_else(|| SplitError::bad_input("--join", "this model has no global model"))?;
            let traffic = go(&mut node)?;
            Ok(Joined { values: node.values().to_vec(), traffic })
        }
    }
}
