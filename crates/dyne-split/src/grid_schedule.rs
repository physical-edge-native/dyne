//! Parts computed in turns for a physics problem: how the grid is cut into slabs, how many steps are computed per load, how
//! long it will take, and which way is the fastest (issues #570 and #571; `docs/design/2027-01-01-parts-in-turns.md`).
//!
//! What is run is [`crate::grid_turns`]. This module chooses, as [`crate::schedule`] does for a neural network: the whole
//! grid on one device if it fits; otherwise every number of devices, each with as few slabs as its memory needs, several
//! steps per load, with and without loading ahead, and of these the one with the shortest estimated time.
//!
//! More steps per load read and write less and compute the border more often. The estimate weighs the two with the devices'
//! `flops` and `storage_bytes_per_s`; what a step of a point costs ([`point_work`]) was fitted to measured runs.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::boxed::Box;
use std::format;
use std::path::{Path, PathBuf};
use std::string::{String, ToString};
use std::time::Instant;
use std::vec;
use std::vec::Vec;

use crate::builtin_run::Arithmetic;
use crate::commands::{RunReport, RunSettings};
use crate::device_map::{DeviceClass, DeviceMapInput, Numeric};
use crate::computers::{Computers, Job};
use crate::engine::{Engines, GridEngine};
use crate::error::{SplitError, SplitResult};
use crate::grid_turns::{GridProblem, Slabs};
use crate::json::Value;
use crate::matching::Supply;
use crate::plan::J;
use crate::problem_file::ProblemFile;
use crate::saves::{Identity, Saves};
use crate::oprun::turns::Spent;
use crate::schedule::{end_text, is_here, job_of, loosest, merged, read_places, ready_text, spent_of, times_of, Made};
use crate::schedule::{machines, message_seconds, resumed, seconds, Estimate, Machine, Wish, FILE};

/// How a problem is computed in turns, and what that is expected to take.
#[derive(Clone, Debug, PartialEq)]
pub struct GridSchedule {
    pub devices: Vec<String>,
    pub arithmetic: Arithmetic,
    pub slabs: Slabs,
    pub steps: u64,
    /// `[device][turn]`: the most memory in use.
    pub memory: Vec<Vec<u64>>,
    pub estimate: Estimate,
}

/// A way that was looked at.
#[derive(Clone, Debug, PartialEq)]
pub struct Compared {
    pub devices: usize,
    pub turns: usize,
    pub block: u64,
    pub ahead: bool,
    pub outcome: Result<Estimate, String>,
}

/// The work of one step of one point, in operations of the product `dyne measure` times. Fitted to measured runs on one
/// computer (2027-01-01).
pub fn point_work(pf: &ProblemFile) -> f64 {
    let axes = pf.instance.grid.len() as f64;
    if pf.kind == "lbm" {
        return if axes < 3.0 { 4700.0 } else { 11300.0 };
    }
    let leapfrog = if pf.kind == "heat" { 0.0 } else { 15.0 };
    if pf.instance.solid.is_none() && axes > 1.0 {
        // whole rows at a time
        72.0 * axes - 83.0 + leapfrog
    } else {
        // every point looks for its neighbours
        600.0 + 550.0 * axes + leapfrog
    }
}

/// Writing one number of the initial state, and reading it at the end, in the same operations: what a run takes however few
/// steps it has.
const ENDS: f64 = 1450.0;

fn arithmetic_of(numeric: Numeric) -> SplitResult<Arithmetic> {
    match numeric {
        Numeric::F64 => Ok(Arithmetic::F64),
        Numeric::F32 => Ok(Arithmetic::F32),
        other => Err(SplitError::mode_unsupported("parts in turns", format!("a device computes in {}, and a problem is computed in turns in f64 or f32", other.name()))),
    }
}

/// `n` layers in `count` pieces as equal as possible, from layer `first` on.
#[cold]
fn pieces(first: usize, n: usize, count: usize) -> Vec<(usize, usize)> {
    (0..count).map(|i| (first + n * i / count, first + n * (i + 1) / count)).collect()
}

/// The layers of every device, by their speeds; `None` if one would have fewer than `least`.
#[cold]
fn shares(layers: usize, machines: &[&Machine], least: usize) -> Option<Vec<(usize, usize)>> {
    let all: f64 = machines.iter().map(|m| m.flops).sum();
    let (mut out, mut sum, mut from) = (Vec::new(), 0.0, 0);
    for (i, m) in machines.iter().enumerate() {
        sum += m.flops;
        let end = if i + 1 == machines.len() { layers } else { (layers as f64 * sum / all).round() as usize };
        if end < from + least.max(1) {
            return None;
        }
        out.push((from, end));
        from = end;
    }
    Some(out)
}

/// The most memory a slab takes: its layers and border while they are computed with, its result, and the next slab.
#[cold]
fn slab_memory(p: &GridProblem<'_>, pf: &ProblemFile, slabs: &Slabs, d: usize, t: usize) -> u64 {
    let walls = pf.instance.solid.as_ref().map_or(0, |s| s.len() as u64);
    let loaded = |slab: (usize, usize)| p.loaded(slab, slabs.block as usize, slabs.whole()).1;
    // (while a file's numbers are sorted into the values now and a step before, both are there)
    let arriving = |slab: (usize, usize)| loaded(slab) as u64 * p.layer_bytes() * if pf.kind == "wave" || pf.kind == "vibration" { 2 } else { 1 };
    let slab = slabs.slabs[d][t];
    let result = (slab.1 - slab.0) as u64 * p.layer_bytes();
    let next = slabs.slabs[d].get(t + 1).filter(|_| slabs.ahead).map_or(0, |&s| arriving(s));
    walls + arriving(slab).max(p.memory(loaded(slab)) + result + next)
}

/// The time of `steps` steps. `message`: the seconds of a message from one device to another.
#[cold]
fn estimate(p: &GridProblem<'_>, pf: &ProblemFile, slabs: &Slabs, machines: &[&Machine], steps: u64, message: &dyn Fn(usize, usize, u64) -> f64) -> Estimate {
    let work = point_work(pf) * p.layer as f64;
    let ends = (p.layers * p.layer * p.shown()) as f64 * ENDS / machines[0].flops;
    if slabs.whole() {
        let computing = steps as f64 * work * p.layers as f64 / machines[0].flops;
        return Estimate { total: computing + ends, computing, ..Estimate::default() };
    }
    let rounds = steps as f64 / slabs.block as f64;
    let (mut slowest, mut of_slowest) = (0.0, Estimate::default());
    for (d, mine) in slabs.slabs.iter().enumerate() {
        let m = machines[d];
        let (mut e, mut beside) = (Estimate::default(), 0.0);
        for (t, &slab) in mine.iter().enumerate() {
            let load = p.loaded(slab, slabs.block as usize, false).1 as f64 * p.layer_bytes() as f64 / m.storage;
            let store = (slab.1 - slab.0) as f64 * p.layer_bytes() as f64 / m.storage;
            let layers: usize = (0..slabs.block as usize).map(|left| p.loaded(slab, left, false).1).sum();
            let compute = layers as f64 * work / m.flops;
            e.loading += load;
            e.exchanging += store + if slabs.ahead && t > 0 { (load - beside).max(0.0) } else { load };
            e.computing += compute;
            beside = compute;
        }
        e.network = (0..slabs.slabs.len()).filter(|&a| a != d).map(|a| slabs.sent(p, a, d, slabs.block)).enumerate().filter(|x| x.1 > 0).map(|(i, bytes)| message(if i >= d { i + 1 } else { i }, d, bytes)).fold(0.0, f64::max);
        e.total = e.exchanging + e.computing + e.network;
        if e.total > slowest {
            (slowest, of_slowest) = (e.total, e);
        }
    }
    let e = of_slowest;
    Estimate { total: rounds * e.total + ends, loading: rounds * e.loading, exchanging: rounds * e.exchanging, computing: rounds * e.computing, network: rounds * e.network }
}

struct Planner<'a> {
    pf: &'a ProblemFile,
    machines: Vec<Machine>,
    supply: Supply,
    format: Option<Numeric>,
    compared: Vec<Compared>,
    found: Vec<GridSchedule>,
}

impl Planner<'_> {
    #[cold]
    fn look_at(&mut self, chosen: &[usize], count: Option<usize>) -> SplitResult<()> {
        let refused = |this: &mut Self, why: String| this.compared.push(Compared { devices: chosen.len(), turns: count.unwrap_or(0), block: 0, ahead: false, outcome: Err(why) });
        let formats: Vec<Numeric> = chosen.iter().map(|&d| self.format.unwrap_or(self.supply.devices[d].numeric)).collect();
        if formats.iter().any(|f| *f != formats[0]) {
            refused(self, "the devices compute in different number formats (--set compute_format gives them one)".to_string());
            return Ok(());
        }
        let arithmetic = match arithmetic_of(formats[0]) {
            Ok(a) => a,
            Err(e) => {
                refused(self, e.message);
                return Ok(());
            }
        };
        let p = GridProblem::new(self.pf, arithmetic)?;
        let of: Vec<Machine> = chosen.iter().map(|&d| self.machines[d].clone()).collect();
        let of: Vec<&Machine> = of.iter().collect();
        let Some(shares) = shares(p.layers, &of, count.unwrap_or(1)) else {
            refused(self, format!("the grid's {} layers are too few for so many parts", p.layers));
            return Ok(());
        };
        let steps = self.pf.steps.max(1);
        let message = |a: usize, b: usize, bytes: u64| message_seconds(&self.supply, chosen[a], chosen[b], bytes);
        let most_turns = shares.iter().map(|s| s.1 - s.0).min().expect("a device");
        let mut made: Vec<GridSchedule> = Vec::new();
        let mut needed = u64::MAX;
        let mut block = 1;
        while block <= steps.min(p.layers as u64) {
            for ahead in [false, true] {
                let with = |turns: usize| Slabs { slabs: shares.iter().map(|s| pieces(s.0, s.1 - s.0, turns)).collect(), block, ahead };
                let memory = |s: &Slabs| -> Vec<Vec<u64>> { s.slabs.iter().enumerate().map(|(d, mine)| (0..mine.len()).map(|t| slab_memory(&p, self.pf, s, d, t)).collect()).collect() };
                let fits = |m: &[Vec<u64>]| m.iter().zip(&of).all(|(mine, machine)| mine.iter().all(|&x| x <= machine.memory));
                // fewer turns need more memory: the fewest that fit
                let turns = match count {
                    Some(c) => Some(c).filter(|&c| fits(&memory(&with(c)))),
                    None => {
                        let (mut low, mut high) = (1, most_turns);
                        if !fits(&memory(&with(high))) {
                            needed = needed.min(memory(&with(high)).into_iter().flatten().max().unwrap_or(0));
                            None
                        } else {
                            while low < high {
                                let middle = (low + high) / 2;
                                if fits(&memory(&with(middle))) {
                                    high = middle;
                                } else {
                                    low = middle + 1;
                                }
                            }
                            Some(low)
                        }
                    }
                };
                let Some(turns) = turns else {
                    if let Some(c) = count {
                        needed = needed.min(memory(&with(c)).into_iter().flatten().max().unwrap_or(0));
                    }
                    continue;
                };
                if ahead && turns == 1 {
                    continue;
                }
                let slabs = with(turns);
                let e = estimate(&p, self.pf, &slabs, &of, steps, &message);
                made.push(GridSchedule { devices: of.iter().map(|m| m.id.clone()).collect(), arithmetic, memory: memory(&slabs), slabs, steps, estimate: e });
            }
            block *= 2;
        }
        // what is shown: the best number of steps per load, with and without loading ahead
        for ahead in [false, true] {
            if let Some(s) = made.iter().filter(|s| s.slabs.ahead == ahead).min_by(|a, b| a.estimate.total.total_cmp(&b.estimate.total)) {
                self.compared.push(Compared { devices: chosen.len(), turns: s.slabs.turns(), block: s.slabs.block, ahead, outcome: Ok(s.estimate) });
            }
        }
        if made.is_empty() {
            refused(self, format!("E_INFEASIBLE_MEMORY: a part needs {needed} bytes or more, and the smallest device has {}", of.iter().map(|m| m.memory).min().unwrap_or(0)));
        }
        self.found.extend(made);
        Ok(())
    }

    fn fastest(&self, among: impl Fn(&GridSchedule) -> bool) -> Option<GridSchedule> {
        self.found.iter().filter(|s| among(s)).min_by(|a, b| a.estimate.total.total_cmp(&b.estimate.total)).cloned()
    }
}

/// The way to compute `pf` on `devices` that `wish` asks for, and every way that was compared. `format`: the number format
/// of `--set compute_format`, else each device's own. The errors are those of [`crate::schedule::plan`].
#[cold]
pub fn plan(pf: &ProblemFile, devices: &DeviceMapInput, share: (u64, u64), format: Option<Numeric>, wish: &Wish) -> SplitResult<(GridSchedule, Vec<Compared>)> {
    if wish.inferences > 1 {
        return Err(SplitError::bad_input("--inferences", "it is for a model; a problem has steps"));
    }
    let (machines, supply) = machines(devices, share)?;
    let mut p = Planner { pf, machines, supply, format, compared: Vec::new(), found: Vec::new() };
    let mut order: Vec<usize> = (0..p.machines.len()).filter(|&d| p.supply.devices[d].takes_parts()).collect();
    order.sort_by(|&a, &b| p.machines[b].flops.total_cmp(&p.machines[a].flops).then(a.cmp(&b)));
    for &d in &order {
        // (an unstable problem, or one that is not computed in turns, is the same on every device)
        if wish.parts.is_none_or(|n| n > 0) {
            p.look_at(&[d], wish.parts.map(|n| n as usize))?;
        }
    }
    let chosen = match wish.parts {
        Some(0) => return Err(SplitError::bad_input("--parts", "at least one part")),
        Some(parts) => {
            for n in (2..=order.len()).filter(|&n| parts % n as u64 == 0) {
                p.look_at(&order[..n], Some((parts / n as u64) as usize))?;
            }
            p.fastest(|_| true)
        }
        None => match p.fastest(|s| s.slabs.whole()) {
            Some(s) => Some(s),
            None => {
                for n in 2..=order.len() {
                    p.look_at(&order[..n], None)?;
                }
                p.fastest(|_| true)
            }
        },
    };
    let compared = p.compared;
    let Some(s) = chosen else {
        let why: Vec<&str> = compared.iter().filter_map(|c| c.outcome.as_ref().err().map(String::as_str)).collect();
        let most = order.iter().map(|&d| p.machines[d].memory).max().unwrap_or(0);
        let mut e = SplitError::infeasible_memory(most + 1, most);
        e.message = format!("no way to compute the problem in turns fits: {}", why.join("; "));
        return Err(e);
    };
    if let Some(limit) = wish.time_limit_s.filter(|&l| s.estimate.total > l) {
        let mut e = SplitError::infeasible_compute(s.devices.join(", "), format!("{:.6}", s.estimate.total), format!("{limit}"));
        e.message = format!("the fastest way found takes an estimated {} ({}), and the time limit is {limit} s", seconds(s.estimate.total), s.form());
        return Err(e);
    }
    Ok((s, compared))
}

fn form(devices: usize, turns: usize, block: u64, ahead: bool) -> String {
    let d = if devices == 1 { "1 device".to_string() } else { format!("{devices} devices") };
    if devices == 1 && turns == 1 {
        return d;
    }
    let t = if turns == 1 { String::new() } else { format!(" x {turns} turns") };
    format!("{d}{t}, {block} step{} per load{}", if block == 1 { "" } else { "s" }, if ahead { ", loading ahead" } else { "" })
}

impl GridSchedule {
    pub fn parts(&self) -> usize {
        self.slabs.slabs.iter().map(Vec::len).sum()
    }

    pub fn form(&self) -> String {
        form(self.devices.len(), self.slabs.turns(), self.slabs.block, self.slabs.ahead)
    }

    /// The estimated time for the beginning and the end of a run, and for `steps` steps between them.
    fn expected(&self, steps: u64) -> (f64, f64) {
        let e = &self.estimate;
        let steps_of = e.computing + e.exchanging + e.network;
        ((e.total - steps_of).max(0.0), steps_of * steps as f64 / self.steps.max(1) as f64)
    }

    /// The estimate for people; `steps`: for that many steps.
    #[cold]
    pub fn estimate_text(&self, steps: u64) -> String {
        let share = steps as f64 / self.steps.max(1) as f64;
        let (ends, between) = self.expected(steps);
        let e = &self.estimate;
        let network = if self.devices.len() > 1 { format!(", messages {}", seconds(share * e.network)) } else { String::new() };
        format!("estimated time: {} for {steps} steps (computing {}, waiting for parts to load and store {}{network}, writing the first state and reading the last {}), from the speeds in resource.yaml\n", seconds(ends + between), seconds(share * e.computing), seconds(share * e.exchanging), seconds(ends))
    }

    /// What `dyne partition` prints.
    #[cold]
    pub fn text(&self, out: &Path, compared: &[Compared]) -> String {
        let mut text = format!("{}: {} parts: {}\n", out.display(), self.parts(), self.form());
        for (d, device) in self.devices.iter().enumerate() {
            let (first, last) = (self.slabs.slabs[d][0].0, self.slabs.slabs[d].last().expect("a slab").1);
            let most = self.slabs.slabs[d].iter().map(|s| s.1 - s.0).max().unwrap_or(0);
            text += &format!("{device}: layers {first} to {}, up to {most} at a time, needs {} bytes of memory\n", last - 1, self.memory[d].iter().max().unwrap_or(&0));
        }
        text += "compared:\n";
        for c in compared {
            text += &match &c.outcome {
                Ok(e) => format!("  {}: {}\n", form(c.devices, c.turns, c.block, c.ahead), seconds(e.total)),
                Err(why) => format!("  {} device{}: {why}\n", c.devices, if c.devices == 1 { "" } else { "s" }),
            };
        }
        text + &self.estimate_text(self.steps)
    }

    #[cold]
    pub fn to_json(&self, compared: &[Compared], problem_sha256: &str, limit: Option<f64>) -> String {
        let n = |x: u64| J::Num(x as u128);
        let ns = |s: f64| J::Num((s * 1e9).round().max(0.0) as u128);
        let e = &self.estimate;
        let pairs = |of: &[(usize, usize)]| J::Arr(of.iter().map(|s| J::Arr(vec![n(s.0 as u64), n(s.1 as u64)])).collect());
        let ways = compared.iter().map(|c| {
            J::Obj(vec![
                ("devices", n(c.devices as u64)),
                ("turns", n(c.turns as u64)),
                ("steps_per_load", n(c.block)),
                ("loading_ahead", J::Bool(c.ahead)),
                match &c.outcome {
                    Ok(e) => ("total_ns", ns(e.total)),
                    Err(why) => ("refused", J::Str(why.clone())),
                },
            ])
        });
        J::Obj(vec![
            ("version", n(1)),
            ("kind", J::Str("grid".to_string())),
            ("problem_sha256", J::Str(problem_sha256.to_string())),
            ("devices", J::Arr(self.devices.iter().cloned().map(J::Str).collect())),
            ("numeric", J::Str(self.arithmetic.name().to_string())),
            ("parts", n(self.parts() as u64)),
            ("slabs", J::Arr(self.slabs.slabs.iter().map(|s| pairs(s)).collect())),
            ("steps", n(self.steps)),
            ("steps_per_load", n(self.slabs.block)),
            ("loading_ahead", J::Bool(self.slabs.ahead)),
            ("memory_bytes", J::Arr(self.memory.iter().map(|m| J::Arr(m.iter().map(|&x| n(x)).collect())).collect())),
            ("estimate", J::Obj(vec![("computing_ns", ns(e.computing)), ("exchanging_ns", ns(e.exchanging)), ("loading_ns", ns(e.loading)), ("network_ns", ns(e.network)), ("total_ns", ns(e.total))])),
            ("time_limit_ns", limit.map_or(J::Null, ns)),
            ("compared", J::Arr(ways.collect())),
        ])
        .text()
            + "\n"
    }

    #[cold]
    fn from_json(v: &Value) -> SplitResult<(GridSchedule, String)> {
        let bad = |what: &str| SplitError::bad_input(FILE, format!("{what} is missing or not as `dyne partition` writes it"));
        let num = |v: &Value, key: &str| v.get(key).and_then(Value::as_u64).ok_or_else(|| bad(key));
        let list = |key: &str| v.get(key).and_then(Value::as_arr).ok_or_else(|| bad(key));
        let text = |key: &str| v.get(key).and_then(Value::as_str).map(String::from).ok_or_else(|| bad(key));
        if num(v, "version")? != 1 {
            return Err(bad("version 1"));
        }
        let devices: Vec<String> = list("devices")?.iter().filter_map(Value::as_str).map(String::from).collect();
        let slabs: Option<Vec<Vec<(usize, usize)>>> = list("slabs")?.iter().map(|d| d.as_arr()?.iter().map(|s| match s.as_arr()? { [a, b] => Some((a.as_u64()? as usize, b.as_u64()? as usize)), _ => None }).collect()).collect();
        let memory: Option<Vec<Vec<u64>>> = list("memory_bytes")?.iter().map(|d| d.as_arr()?.iter().map(Value::as_u64).collect()).collect();
        let e = v.get("estimate").ok_or_else(|| bad("estimate"))?;
        let s = |key: &str| num(e, key).map(|x| x as f64 * 1e-9);
        let schedule = GridSchedule {
            arithmetic: match text("numeric")?.as_str() {
                "f64" => Arithmetic::F64,
                "f32" => Arithmetic::F32,
                _ => return Err(bad("numeric")),
            },
            slabs: Slabs { slabs: slabs.ok_or_else(|| bad("slabs"))?, block: num(v, "steps_per_load")?, ahead: v.get("loading_ahead").and_then(Value::as_bool).ok_or_else(|| bad("loading_ahead"))? },
            steps: num(v, "steps")?,
            memory: memory.ok_or_else(|| bad("memory_bytes"))?,
            estimate: Estimate { total: s("total_ns")?, loading: s("loading_ns")?, exchanging: s("exchanging_ns")?, computing: s("computing_ns")?, network: s("network_ns")? },
            devices,
        };
        if schedule.devices.is_empty() || schedule.devices.len() != schedule.slabs.slabs.len() {
            return Err(bad("devices or slabs"));
        }
        Ok((schedule, text("problem_sha256")?))
    }
}

/// Reads the schedule `v` of `dir` and its problem, and works out again what it says.
#[cold]
fn checked(dir: &Path, v: &Value) -> SplitResult<(GridSchedule, ProblemFile)> {
    let wrong = |place: &str, why: String| SplitError::plan_invalid("REQ-PLAN-1", format!("{FILE}: {place}"), why);
    let (schedule, sha256) = GridSchedule::from_json(v)?;
    let path = dir.join("problem.toml");
    let text = std::fs::read(&path).map_err(|e| SplitError::io(&path, &e))?;
    if crate::sha256::sha256_hex(&text) != sha256 {
        return Err(wrong("problem_sha256", "the problem is not the one the schedule was made for".to_string()));
    }
    let pf = crate::problem_file::read_file(&path).map_err(SplitError::from)?;
    let p = GridProblem::new(&pf, schedule.arithmetic)?;
    let of = &schedule.slabs;
    let end = of.slabs.iter().flatten().try_fold(0, |at, s| (s.0 == at && s.1 > at).then_some(s.1));
    if end != Some(p.layers) || of.slabs.iter().any(Vec::is_empty) || of.block == 0 {
        return Err(wrong("slabs", format!("they are not the grid's {} layers in order", p.layers)));
    }
    let memory: Vec<Vec<u64>> = (0..of.slabs.len()).map(|d| (0..of.slabs[d].len()).map(|t| slab_memory(&p, &pf, of, d, t)).collect()).collect();
    if memory != schedule.memory {
        return Err(wrong("memory_bytes", "the memory is not what the parts need".to_string()));
    }
    let map = dir.join("device.yaml");
    let devices = DeviceMapInput::from_yaml(&std::fs::read_to_string(&map).map_err(|e| SplitError::io(&map, &e))?)?;
    let (all, supply) = machines(&devices, (1, 1))?;
    if let Some(d) = supply.devices.iter().find(|d| !d.takes_parts() && schedule.devices.contains(&d.id)) {
        return Err(wrong("devices", format!("device.yaml says `parts: false` for {}", d.id)));
    }
    for (id, needs) in schedule.devices.iter().zip(&memory) {
        let m = all.iter().find(|m| m.id == *id).ok_or_else(|| wrong("devices", format!("{id:?} is not in device.yaml")))?;
        if let Some(x) = needs.iter().find(|&&x| x > m.memory) {
            return Err(wrong("slabs", format!("a part needs {x} bytes and {id} has {}", m.memory)));
        }
    }
    Ok((schedule, pf))
}

/// `dyne verify` of a directory with such a schedule.
#[cold]
pub fn verify(dir: &Path, v: &Value) -> SplitResult<String> {
    let (s, _) = checked(dir, v)?;
    Ok(format!("{}: the schedule is valid: {} parts, {}\n", dir.display(), s.parts(), s.form()))
}

/// The folder of the state's files, which is there only while a run goes on.
struct StateFolder(std::path::PathBuf);

impl Drop for StateFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Up to how many final values a run gives back besides their hash.
const KEPT_VALUES: usize = 1 << 22;

/// Up to how many values over all steps the plain run on one device is used to compare with: it keeps every step.
const REFERENCE_VALUES: u64 = 1 << 27;

/// An engine for every device of the class `gpu` that is here.
#[cold]
fn engines_of(dir: &Path, s: &GridSchedule, pf: &ProblemFile, here: &dyn Fn(usize) -> bool, wanted: &str, make: &mut dyn Engines) -> SplitResult<Vec<Option<Box<dyn GridEngine>>>> {
    let grid = GridProblem::new(pf, s.arithmetic)?.for_engine().ok_or_else(|| SplitError::mode_unsupported("--engine", "there is no kernel for the lattice Boltzmann method"))?;
    let map = dir.join("device.yaml");
    let resource = DeviceMapInput::from_yaml(&std::fs::read_to_string(&map).map_err(|e| SplitError::io(&map, &e))?)?.resource()?.clone();
    let classes: Vec<_> = s.devices.iter().map(|id| resource.devices.iter().find(|x| x.id == *id).map_or(DeviceClass::Cpu, |x| x.class)).collect();
    crate::schedule::on_gpus(&s.devices, &classes, here, &mut || make.grid(wanted, &grid))
}

fn made(e: Option<&Box<dyn GridEngine>>, format: crate::num::Format) -> Made {
    e.map_or_else(Made::default, |e| Made { name: Some(e.name()), tolerance: e.tolerance(format) })
}

/// The times of the devices elsewhere, `[turn][device]`.
#[cold]
fn take_times(c: &Computers, spent: &mut [Vec<Spent>]) -> SplitResult<()> {
    for (p, _) in c.others() {
        for d in c.devices_of(p) {
            let x = c.take_values(p, "times")?;
            if x.len() != 5 * spent.len() {
                return Err(SplitError::bad_input("computers", "times that make no sense"));
            }
            spent.iter_mut().zip(x.chunks(5)).for_each(|(turn, x)| turn[d] = spent_of(x));
        }
    }
    Ok(())
}

/// A node's part of a run, whose plan is in `dir`. Gives a line for the user.
#[cold]
pub(crate) fn take_part(dir: &Path, v: &Value, c: &mut Computers, job: &Job, make: &mut dyn Engines) -> SplitResult<String> {
    let (s, pf) = checked(dir, v)?;
    let steps: u64 = job_of(job, "steps").and_then(|n| n.parse().ok()).ok_or_else(|| SplitError::bad_input("computers", "a job without a number of steps"))?;
    let mut by = Vec::new();
    if let Some(wanted) = job_of(job, "engine") {
        by = engines_of(dir, &s, &pf, &|d| c.here().contains(&d), wanted, make)?;
    }
    let format = if s.arithmetic == Arithmetic::F32 { crate::num::Format::F32 } else { crate::num::Format::F64 };
    let here = c.here().to_vec();
    c.ready(&here.iter().map(|&d| made(by.get(d).and_then(Option::as_ref), format).text()).collect::<Vec<_>>())?;
    let r = crate::grid_turns::run_with(&pf, s.arithmetic, &s.slabs, steps, dir, 0, None, &mut by, Some(&mut *c))?;
    for &d in &here {
        c.tell_values(0, "times", &r.spent.iter().flat_map(|t| times_of(&t[d])).collect::<Vec<f64>>());
    }
    c.tell_values(0, "counts", &[c.values_sent() as f64, c.again() as f64]);
    Ok(format!("{steps} steps, {}", here.iter().map(|&d| s.devices[d].clone()).collect::<Vec<_>>().join(", ")))
}

/// `dyne run` of a directory with such a schedule. `said` gets the estimate before anything is computed.
#[cold]
pub fn run(dir: &Path, v: &Value, settings: &RunSettings, said: &mut dyn FnMut(&str), engines: Option<(&str, &mut dyn Engines)>, on: Option<&Path>) -> SplitResult<RunReport> {
    if settings.inputs.is_some() || settings.outputs.is_some() || !settings.input_ranges.is_empty() {
        return Err(SplitError::mode_unsupported("exact", "--inputs, --outputs and --input-range are for an ONNX model; this output directory holds a problem"));
    }
    let (s, pf) = checked(dir, v)?;
    let steps = settings.steps.unwrap_or(pf.steps);
    let places = on.map(read_places).transpose()?;
    if places.is_some() && settings.save.is_some() {
        return Err(SplitError::mode_unsupported("--save", "a run on several computers is not saved yet"));
    }
    let mut wanted_engine = None;
    let mut by: Vec<Option<Box<dyn GridEngine>>> = Vec::new();
    if let Some((wanted, make)) = engines {
        by = engines_of(dir, &s, &pf, &|d| places.as_ref().is_none_or(|p| is_here(p, &s.devices[d])), wanted, make)?;
        wanted_engine = Some(wanted.to_string());
    }
    let format = if s.arithmetic == Arithmetic::F32 { crate::num::Format::F32 } else { crate::num::Format::F64 };
    let mut with: Vec<Made> = by.iter().map(|e| made(e.as_ref(), format)).collect();
    let computed_by = crate::schedule::names(by.iter().map(|e| e.as_ref().and_then(|e| e.plan_name())));
    said(&s.estimate_text(steps));
    let mut computers = None;
    let mut asked = Instant::now();
    if let Some(places) = &places {
        let mut job: Job = vec![("steps".to_string(), steps.to_string())];
        job.extend(wanted_engine.map(|w| ("engine".to_string(), w)));
        let mut files: Vec<PathBuf> = [crate::schedule::FILE, "device.yaml", "resource.yaml", "problem.toml"].iter().map(PathBuf::from).filter(|f| dir.join(f).exists()).collect();
        files.extend(pf.initial_file.iter().map(|f| PathBuf::from(&f.file)));
        files.extend(pf.voxel.iter().map(|v| PathBuf::from(&v.file)));
        let (c, answers) = crate::computers::lead(dir, &files, &s.devices, places, &job)?;
        with = merged(with, &answers, s.devices.len())?;
        computers = Some(c);
        said(&ready_text(&mut asked));
    }
    let tolerance = loosest(&with);
    // a folder of its own, so that two runs of one directory do not meet
    let state = StateFolder(dir.join(format!("state-{}", std::process::id())));
    std::fs::create_dir(&state.0).map_err(|e| SplitError::io(&state.0, &e))?;
    // (the state does not depend on the slabs: a save can be gone on from in another way)
    let identity = || -> SplitResult<Identity> {
        let text = std::fs::read(dir.join("problem.toml")).map_err(|e| SplitError::io(dir, &e))?;
        Ok(vec![("problem", crate::sha256::sha256_hex(&text)), ("number format", s.arithmetic.name().to_string()), ("engines", computed_by.clone())])
    };
    let mut saves = settings.save.as_ref().map(|wish| Saves::open(wish, identity()?)).transpose()?;
    let before = saves.as_ref().and_then(|s| s.1.as_ref()).map_or(0, |f| f.done);
    let started = Instant::now();
    let r = crate::grid_turns::run_with(&pf, s.arithmetic, &s.slabs, steps, &state.0, KEPT_VALUES, saves.as_mut().map(|(s, found)| (&mut *s, found.take())), &mut by, computers.as_mut());
    let mut r = r.map_err(|e| computers.as_ref().map_or(e.clone(), |c| c.fail(e)))?;
    let wall = started.elapsed().as_secs_f64();
    drop(state);
    let nd = s.devices.len();
    if let Some(c) = &computers {
        take_times(c, &mut r.spent).map_err(|e| c.fail(e))?;
    }
    let travelled = computers.map(|c| end_text(c, &s.devices)).transpose()?;
    let mut text = format!("problem: {}, {steps} steps\n{} parts ran, {}; sha256 of the final values {}\n", pf.kind, s.parts(), s.form(), r.values_sha256);
    text += &crate::schedule::engines_text(&s.devices, with.iter().map(|m| m.name.clone()), tolerance);
    text += &travelled.unwrap_or_default();
    let mut measured = Vec::new();
    for (i, (a, b)) in (0..nd).flat_map(|a| (a + 1..nd).map(move |b| (a, b))).enumerate() {
        for (from, to) in [(a, b), (b, a)] {
            let sent = r.bytes[from * nd + to];
            if sent > 0 {
                text += &format!("{} to {}: {sent} bytes in {} exchanges\n", s.devices[from], s.devices[to], r.rounds);
                measured.push((i, from, to, sent / r.rounds.max(1), r.rounds));
            }
        }
    }
    let total = |f: &dyn Fn(&crate::oprun::turns::Spent) -> f64| (0..nd).map(|d| r.spent.iter().map(|t| f(&t[d])).sum::<f64>()).fold(0.0, f64::max);
    text += &format!("measured time: {} (computing {}, waiting for parts to load and store {}; the busiest device's)\n", seconds(wall), seconds(total(&|s| s.computing)), seconds(total(&|s| s.exchanging)));
    if let Some((s, _)) = &saves {
        text += &resumed(before, steps, "steps");
        text += &s.text();
    }
    let (ends, between) = s.expected(steps - before);
    let network = s.estimate.network * (steps - before) as f64 / s.steps.max(1) as f64;
    text += &crate::schedule::beside(places.as_ref(), nd, ends + between, network, wall);
    text += &format!("largest absolute value: {:?}{}\n", r.largest, if r.finite { "" } else { ": the run did not stay finite" });
    let mut equal = None;
    if settings.verify_single && steps > 0 {
        let initial = pf.start().map_err(SplitError::from)?;
        let p = GridProblem::new(&pf, s.arithmetic)?;
        let plain = (initial.len() as u64).saturating_mul(steps).saturating_mul(p.kept() as u64) <= REFERENCE_VALUES;
        // (the hash, and the values, which are compared if an engine computed some of them)
        let reference = if plain {
            let last = crate::builtin_run::run_builtin_single_in(s.arithmetic, &pf.kind, &pf.instance, &initial, steps)?.pop().expect("a step");
            (crate::commands::digest(&last), Some(last))
        } else {
            let whole = Slabs { slabs: vec![vec![(0, p.layers)]], block: 1, ahead: false };
            let one = crate::grid_turns::run(&pf, s.arithmetic, &whole, steps, dir, if tolerance.is_some() { KEPT_VALUES } else { 0 }, None)?;
            (one.values_sha256, one.values)
        };
        let same = r.finite
            && (reference.0 == r.values_sha256
                || tolerance.is_some() && {
                    let (Some(got), Some(one)) = (&r.values, &reference.1) else {
                        return Err(SplitError::mode_unsupported("--verify-single", format!("the results of an engine are compared value by value, and only up to {KEPT_VALUES} values are kept")));
                    };
                    got.len() == one.len() && got.iter().zip(one).all(|(a, b)| crate::schedule::near(*a, *b, tolerance))
                });
        equal = Some(same);
        text += &crate::schedule::compared_text(same, tolerance, if plain { "" } else { " (the same solver with the whole grid in memory)" });
    }
    Ok(RunReport { values: r.values.unwrap_or_default(), values_sha256: r.values_sha256, steps, measured, equal_to_single: equal, single_device_format: Some(s.arithmetic.name().to_string()), text, ..RunReport::default() })
}
