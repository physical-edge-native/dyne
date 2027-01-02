//! More parts than devices: how a model is cut into parts that are computed one after another, how long that will take,
//! and which way is the fastest (issues #570 and #571; `docs/design/2027-01-01-parts-in-turns.md`).
//!
//! A [`Schedule`] is a number of devices and a list of turns. In every turn each device computes one part, so there are
//! `devices x turns` parts. [`plan`] makes one for an ONNX model and a device map:
//!
//! 1. If the whole model fits on one device, it is not split: one part, on the fastest device that holds it.
//! 2. Otherwise every number of devices is tried, the fastest devices first, each with as few turns as its memory needs
//!    and with and without loading the next part during the present one. The way with the shortest estimated time wins.
//! 3. A way is refused for its time only if there is a time limit ([`Wish::time_limit_s`]).
//!
//! # The estimate
//!
//! A turn takes as long as its slowest load, then for every operator the slowest device and the slowest message. With
//! loading ahead, the load of a turn runs beside the turn before it, and the longer of the two counts. The time of a load
//! is its bytes over the device's `storage_bytes_per_s`; the time of an operator is its work over the device's `flops`.
//! The work is counted in multiply-adds of a matrix product, two operations each. What Dyne does element by element costs
//! many times more than an operation of a product, and [`work`] says how much; the figures were fitted to measured runs.
//!
//! All figures come from the device map. Those it does not state are round defaults, not measurements.
//!
//! The functions here and in [`crate::oprun::turns`] that run once per command are marked `#[cold]`: the compiler then puts
//! them apart from the rest, so that a command that does not use them has fewer pages of the program in its memory. (Between
//! the others they took a split of a small dense network from 15.2 to 16.9 MB.)
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::{BTreeMap, BTreeSet};
use std::boxed::Box;
use std::format;
use std::path::{Path, PathBuf};
use std::string::{String, ToString};
use std::time::Instant;
use std::vec;
use std::vec::Vec;

use crate::commands::{Input, PartitionSettings, RunReport, RunSettings};
use crate::device_map::{DeviceClass, DeviceMapInput};
use crate::error::{ErrorCode, SplitError, SplitResult};
use crate::json::Value;
use crate::matching::Supply;
use crate::opgraph::{Kind, Op, OpGraph};
use crate::computers::{Computers, Job, Place};
use crate::engine::{Engine, Engines};
use crate::rational::Rational;
use crate::oprun::turns::{Hooks, Spent, loaded_by, near_together, number_bytes, size, trace, Stretch, Trace, Turn, Turns};
use crate::oprun::Devices;
use crate::plan::J;
use crate::run_list::RunList;
use crate::saves::{Checksum, Identity, Saves};

/// The file of an output directory that holds a schedule in place of a plan.
pub const FILE: &str = "schedule.json";

/// The format of [`FILE`].
const VERSION: u64 = 1;

/// What the user asks for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Wish {
    /// The number of parts; `None`: what is fastest.
    pub parts: Option<u64>,
    /// How many inferences one run makes (1 by default): several can share the loading of a part.
    pub inferences: u64,
    /// The most seconds the run may take.
    pub time_limit_s: Option<f64>,
}

/// One device as the estimate sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Machine {
    pub id: String,
    pub flops: f64,
    /// The memory a part may use.
    pub memory: u64,
    pub storage: f64,
}

/// Bytes per second from the storage of a device whose device map does not say it. Round figures, not measurements.
pub fn default_storage(class: DeviceClass) -> f64 {
    match class {
        DeviceClass::Gpu | DeviceClass::Cpu => 500e6,
        DeviceClass::Mcu => 10e6,
    }
}

/// How long a run takes, in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Estimate {
    pub total: f64,
    /// reading the parts, whether or not anything waits for it
    pub loading: f64,
    /// of `total`: waiting for parts to be read
    pub exchanging: f64,
    pub computing: f64,
    /// of `total`: messages between devices
    pub network: f64,
}

/// A way to run a model.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    /// The devices that compute, by their id.
    pub devices: Vec<String>,
    pub turns: Turns,
    /// With several devices: the device (its place in `devices`) of every point.
    pub division: Option<(Along, RunList<usize>)>,
    /// The speeds the devices' shares were made from, in operations per second.
    pub speeds: Vec<u64>,
    /// Inferences per run, and how many of them share the loading of a part.
    pub inferences: u64,
    pub together: u64,
    /// `[turn][device]`: the bytes read from the storage, and the most memory in use.
    pub loads: Vec<Vec<u64>>,
    pub memory: Vec<Vec<u64>>,
    pub estimate: Estimate,
}

/// A way that was looked at: its devices and turns and its time, or why it does not work.
#[derive(Clone, Debug, PartialEq)]
pub struct Compared {
    pub devices: usize,
    /// With several devices: along which dimension they share the operators.
    pub along: Option<Along>,
    pub turns: usize,
    pub ahead: bool,
    pub outcome: Result<Estimate, String>,
}

// What things cost, in operations of the product `dyne measure` times ([`crate::speed`]). Fitted to
// `examples/turns_cost.rs` on one computer (2027-01-01, a virtual CPU with 3.0e10 operations per second in that product);
// another processor has other ratios.
/// An operation of a product in a model, whose matrices are larger than that one, and of a convolution.
const PRODUCT: f64 = 1.3;
const CONVOLUTION: f64 = 1.9;
/// Copying one number of an operand into place for a product, along the file and across it (a transposed matrix).
const COPIED: f64 = 14.0;
const TURNED: f64 = 100.0;
/// One output element that is computed by itself, and one operation of it.
const ELEMENT: f64 = 430.0;
const OPERATION: f64 = 23.0;

/// The work of the elements `own` of node `k`, in operations of a matrix product.
pub fn work(g: &OpGraph, k: usize, own: &[Stretch]) -> f64 {
    let n = size(own) as f64;
    let out = g.nodes[k].out;
    let whole = own == [(0, g.values[out].len())];
    match &g.nodes[k].op {
        Op::MatMul { a, b, rows, inner, cols, ba, bb, .. } if ![*a, *b, out].iter().any(|&v| g.values[v].int) => {
            let (rows, inner, cols) = (*rows, *inner, *cols);
            let changes = 1 + bb.windows(2).filter(|w| w[0] != w[1]).count();
            // (a right side whose columns lie along the file is turned: `State::products_in`)
            let at = |e: usize| g.root(*b, e).1;
            let right = if inner > 1 && cols > 1 && at(0).abs_diff(at(cols)) < at(0).abs_diff(at(1)) { TURNED } else { COPIED };
            let (left, piece) = if whole {
                (ba.len() * rows * inner, changes * inner * cols)
            } else {
                // the rows that have an element, and as much of the right side as one row has
                let used: usize = own.iter().map(|s| (s.1 - 1) / cols - s.0 / cols + 1).sum::<usize>().min(ba.len() * rows);
                let widest = own.iter().map(|s| (s.1 - s.0).min(cols)).max().unwrap_or(0);
                (used * inner, changes * inner * widest)
            };
            2.0 * PRODUCT * inner as f64 * n + COPIED * (left as f64 + n) + right * piece as f64
        }
        Op::Conv { x, w, win, .. } => {
            let terms: f64 = (0..win.out_len()).map(|sp| { let mut t = 0usize; win.taps(sp, |_, _| t += 1); t as f64 }).sum::<f64>() / win.out_len().max(1) as f64;
            let channels = g.values[*w].dims[1] as f64;
            let share = n / g.values[out].len().max(1) as f64;
            // (the input around an output position is laid out once for all channels there: a device that has some of the
            // channels at every position lays all of it out)
            let positions = win.out_len().max(1);
            let first = own.first().map_or(0, |s| s.0 / positions);
            let some: usize = own.iter().take_while(|s| s.0 / positions == first).map(|s| s.1.min((first + 1) * positions) - s.0).sum();
            let around = (some as f64 / positions as f64).max(share);
            let patches = g.values[*x].dims[0] as f64 * g.values[*x].dims[1] as f64 * win.out_len() as f64 * win.kernel_len() as f64;
            2.0 * CONVOLUTION * terms * channels * n + COPIED * (around * patches + share * g.values[*w].len() as f64 + n)
        }
        // the row's numbers are kept from one element to the next
        Op::Softmax { .. } => n * (ELEMENT + 45.0 * OPERATION),
        _ => {
            // every element of these costs about the same as the middle one
            let middle = own.get(own.len() / 2).map_or(0, |s| (s.0 + s.1) / 2);
            let each = if own.is_empty() { 0 } else { crate::oprun::cost(g, k, middle.min(g.values[out].len() - 1)).0 };
            n * (ELEMENT + OPERATION * each as f64)
        }
    }
}

/// What the nodes need on every device: what the cuts and the estimate are made from.
struct Profile<'g> {
    g: &'g OpGraph,
    trace: Option<&'g Trace>,
    nd: usize,
    /// stored numbers that stay in memory all the time (small tensors)
    always: u64,
    /// `[node][device]`
    work: Vec<Vec<f64>>,
    /// computed values held during the node, and room for copies it makes
    live: Vec<Vec<u64>>,
    room: Vec<Vec<u64>>,
    /// per node: what is sent after it, `(from, to, bytes)`; the inputs are sent with node 0
    sent: Vec<Vec<(usize, usize, u64)>>,
    /// per node: the stored tensors it has loaded
    loads: Vec<BTreeSet<usize>>,
    /// per stored tensor and device: bytes in memory, and bytes read from the file for them
    held: Vec<Vec<(u64, u64)>>,
    turns: (usize, usize),
}

impl<'g> Profile<'g> {
    #[cold]
    fn new(g: &'g OpGraph, trace: Option<&'g Trace>, piece: usize, kept: usize) -> Profile<'g> {
        let nd = trace.map_or(1, |t| t.devices);
        let n = g.nodes.len();
        let own = |v: usize, d: usize| -> Vec<Stretch> { trace.map_or_else(|| vec![(0, g.values[v].len())], |t| t.own[v][d].clone()) };
        let mut always = 0u64;
        let mut held = vec![Vec::new(); g.values.len()];
        for (v, value) in g.values.iter().enumerate() {
            let Kind::Const { data, .. } = &value.kind else { continue };
            match data.stored_type() {
                None => always += data.len() as u64 * 8,
                Some(format) => {
                    held[v] = (0..nd)
                        .map(|d| {
                            let read = trace.map_or_else(|| vec![(0, value.len())], |t| t.read[v][d].clone());
                            // (columns of a matrix: all of it is read, and they are kept)
                            let (kept, from_file) = match trace.and_then(|t| t.columns(g, v, d)) {
                                Some(c) => (value.len() / c.period * c.width, value.len()),
                                None => {
                                    let n = size(&near_together(&read, 16384));
                                    (n, n)
                                }
                            };
                            (kept as u64 * format.bytes(), from_file as u64 * format.bytes())
                        })
                        .collect();
                }
            }
        }
        // when each value is there: from its node (an input: from the start) to its last reader
        let mut last: Vec<usize> = vec![0; g.values.len()];
        for (k, node) in g.nodes.iter().enumerate() {
            last[node.out] = k;
            for v in node.op.operands() {
                crate::oprun::turns::roots_of(g, v, &mut |r| last[r] = k);
            }
        }
        for &v in &g.outputs {
            crate::oprun::turns::roots_of(g, v, &mut |r| last[r] = n.saturating_sub(1));
        }
        let mut change = vec![vec![0i128; nd]; n + 1];
        for (v, value) in g.values.iter().enumerate() {
            let from = match value.kind {
                Kind::Input => 0,
                Kind::Node(k) => k,
                _ => continue,
            };
            for d in 0..nd {
                let copies: usize = trace.map_or(0, |t| t.sent[v].iter().filter(|x| x.1 == d).map(|x| size(&x.2)).sum());
                let bytes = (size(&own(v, d)) + copies) as i128 * number_bytes(g, v) as i128;
                change[from][d] += bytes;
                change[last[v].max(from) + 1][d] -= bytes;
            }
        }
        let mut now = vec![0i128; nd];
        let (mut live, mut room, mut works, mut loads) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (k, node) in g.nodes.iter().enumerate() {
            for d in 0..nd {
                now[d] += change[k][d];
            }
            live.push(now.iter().map(|&x| x.max(0) as u64).collect());
            let mut of_node = Vec::new();
            let mut copies = Vec::new();
            for d in 0..nd {
                let own = own(node.out, d);
                let n = size(&own) as u64;
                of_node.push(work(g, k, &own));
                copies.push(if n == 0 {
                    0
                } else {
                    let width = g.format.bytes();
                    match &node.op {
                        Op::MatMul { rows, inner, cols, .. } => width * ((rows * inner) as u64 + (inner * cols) as u64 + n).min((rows * inner) as u64 + n + piece as u64),
                        Op::Conv { w, .. } => width * (g.values[*w].len() as u64 + n) + piece as u64 / 8,
                        _ => 0,
                    }
                });
            }
            // rows of a stored table are read in pieces
            let tables = crate::oprun::turns::looked_up(g, k).len() as u64;
            for c in copies.iter_mut() {
                *c += tables * kept as u64;
            }
            works.push(of_node);
            room.push(copies);
            loads.push(loaded_by(g, k));
        }
        let mut sent = vec![Vec::new(); n];
        if let Some(t) = trace {
            for (v, value) in g.values.iter().enumerate() {
                let k = match value.kind {
                    Kind::Input => 0,
                    Kind::Node(k) => k,
                    _ => continue,
                };
                sent[k].extend(t.sent[v].iter().map(|(a, b, e)| (*a, *b, size(e) as u64 * number_bytes(g, v))));
            }
        }
        Profile { g, trace, nd, always, work: works, live, room, sent, loads, held, turns: (piece, kept) }
    }

    /// The bytes of `tensors` in memory and read from the file, on device `d`.
    #[cold]
    fn stored(&self, tensors: &BTreeSet<usize>, d: usize) -> (u64, u64) {
        tensors.iter().fold((0, 0), |sum, &v| (sum.0 + self.held[v][d].0, sum.1 + self.held[v][d].1))
    }

    /// The computed values during node `k`, for `sets` inferences that share the loaded numbers.
    fn values(&self, k: usize, d: usize, sets: u64) -> u64 {
        self.live[k][d] * sets + self.room[k][d]
    }

    /// Cuts the nodes into turns, each as long as memory allows and with at most `most` loaded bytes per device.
    /// `E_INFEASIBLE_MEMORY` if a node does not fit even with its stored numbers read in pieces.
    #[cold]
    fn cut(&self, memory: &[u64], sets: u64, most: Option<u64>, pieces: bool) -> SplitResult<Vec<Turn>> {
        let n = self.g.nodes.len();
        let mut out: Vec<Turn> = Vec::new();
        let mut turn = Turn { nodes: (0, 0), streamed: Vec::new() };
        let mut loaded: BTreeSet<usize> = BTreeSet::new();
        let mut peak = vec![0u64; self.nd];
        for k in 0..n {
            let fits = |loaded: &BTreeSet<usize>, peak: &[u64]| {
                (0..self.nd).all(|d| {
                    let w = self.stored(loaded, d).0;
                    self.always + w + peak[d] <= memory[d] && most.is_none_or(|m| w <= m)
                })
            };
            let with = |loaded: &BTreeSet<usize>, peak: &[u64]| -> (BTreeSet<usize>, Vec<u64>) { (loaded.union(&self.loads[k]).copied().collect(), (0..self.nd).map(|d| peak[d].max(self.values(k, d, sets))).collect()) };
            let (next, next_peak) = with(&loaded, &peak);
            if fits(&next, &next_peak) {
                (loaded, peak) = (next, next_peak);
                turn.nodes.1 = k + 1;
                continue;
            }
            let (alone, alone_peak) = with(&BTreeSet::new(), &vec![0; self.nd]);
            if fits(&alone, &alone_peak) {
                if turn.nodes.0 < turn.nodes.1 {
                    out.push(std::mem::replace(&mut turn, Turn { nodes: (k, k), streamed: Vec::new() }));
                }
                (loaded, peak) = (alone, alone_peak);
                turn.nodes = (k, k + 1);
                continue;
            }
            // too large by itself: its stored numbers are read in pieces
            let streamed_peak: Vec<u64> = (0..self.nd).map(|d| self.values(k, d, sets) + self.loads[k].len() as u64 * self.turns.1 as u64).collect();
            if !pieces || self.loads[k].is_empty() || !fits(&BTreeSet::new(), &streamed_peak) {
                let (need, have) = (0..self.nd).map(|d| (self.always + if pieces { streamed_peak[d] } else { self.values(k, d, sets) + self.stored(&alone, d).0 }, memory[d])).max_by_key(|x| x.0.saturating_sub(x.1)).expect("a device");
                let mut e = SplitError::infeasible_memory(need.max(have + 1), have);
                e.message = format!("operator {k} ({}) needs {need} bytes for the values it reads and computes{}, and a part may use {have}", self.g.nodes[k].onnx_op, if pieces { " and the pieces of its weights" } else { " and its weights" });
                return Err(e);
            }
            let joined: Vec<u64> = (0..self.nd).map(|d| peak[d].max(streamed_peak[d])).collect();
            if fits(&loaded, &joined) {
                peak = joined;
            } else {
                out.push(std::mem::replace(&mut turn, Turn { nodes: (k, k), streamed: Vec::new() }));
                (loaded, peak) = (BTreeSet::new(), streamed_peak);
            }
            turn.nodes.1 = k + 1;
            turn.streamed.push(k);
        }
        out.push(turn);
        Ok(out)
    }

    /// Exactly `count` turns, the largest load as small as it can be.
    #[cold]
    fn cut_into(&self, count: usize, memory: &[u64], sets: u64) -> SplitResult<Vec<Turn>> {
        if count > self.g.nodes.len() {
            return Err(SplitError::bad_input("--parts", format!("{count} turns, and the model has {} operators", self.g.nodes.len())));
        }
        let fewest = self.cut(memory, sets, None, true)?;
        if fewest.len() > count {
            let mut e = SplitError::infeasible_memory(self.stored(&self.loads.iter().flatten().copied().collect(), 0).0 + self.always, memory[0]);
            e.message = format!("{count} turns are too few: the memory needs {}", fewest.len());
            return Err(e);
        }
        let (mut low, mut high) = (0u64, (0..self.nd).map(|d| self.stored(&self.loads.iter().flatten().copied().collect(), d).0).max().unwrap_or(0));
        let mut best = fewest;
        while low < high {
            let middle = low + (high - low) / 2;
            match self.cut(memory, sets, Some(middle), false) {
                Ok(t) if t.len() <= count => {
                    best = t;
                    high = middle;
                }
                _ => low = middle + 1,
            }
        }
        // nothing is smaller with these: the turns with the most nodes are halved
        while best.len() < count {
            let (i, t) = best.iter().enumerate().max_by_key(|(i, t)| (t.nodes.1 - t.nodes.0, usize::MAX - i)).expect("a turn");
            let (a, b) = t.nodes;
            let middle = a + (b - a) / 2;
            let (first, second) = t.streamed.iter().partition(|&&k| k < middle);
            let halves = [Turn { nodes: (a, middle), streamed: first }, Turn { nodes: (middle, b), streamed: second }];
            best.splice(i..=i, halves);
        }
        Ok(best)
    }

    /// For every turn on device `d`: the bytes of its stored numbers in memory, and of those that are not there from the
    /// turn before the bytes in memory and the bytes read from the file.
    #[cold]
    fn loads_of(&self, turns: &[Turn], d: usize) -> Vec<(u64, u64, u64)> {
        let mut before = BTreeSet::new();
        turns
            .iter()
            .map(|t| {
                let now = crate::oprun::turns::wanted(self.g, self.trace, d, t);
                let new = now.difference(&before).copied().collect();
                before = now.clone();
                let (arriving, read) = self.stored(&new, d);
                (self.stored(&now, d).0, arriving, read)
            })
            .collect()
    }

    /// The whole schedule's figures: bytes loaded, memory and time. `message`: the seconds of a message.
    #[cold]
    fn figures(&self, turns: &Turns, machines: &[&Machine], sets: u64, groups: f64, message: &dyn Fn(usize, usize, u64) -> f64) -> (Vec<Vec<u64>>, Vec<Vec<u64>>, Estimate) {
        let per_device: Vec<_> = (0..self.nd).map(|d| self.loads_of(&turns.turns, d)).collect();
        let (mut loads, mut memory) = (Vec::new(), Vec::new());
        let (mut load_s, mut compute_s, mut network_s) = (Vec::new(), Vec::new(), Vec::new());
        for (t, turn) in turns.turns.iter().enumerate() {
            loads.push(per_device.iter().map(|l| l[t].2).collect::<Vec<u64>>());
            memory.push(
                (0..self.nd)
                    .map(|d| {
                        let ahead = if turns.ahead && t + 1 < turns.turns.len() { per_device[d][t + 1].1 } else { 0 };
                        let peak = (turn.nodes.0..turn.nodes.1).map(|k| self.values(k, d, sets) + if turn.streamed.contains(&k) { self.loads[k].len() as u64 * self.turns.1 as u64 } else { 0 }).max().unwrap_or(0);
                        self.always + per_device[d][t].0 + ahead + peak
                    })
                    .collect::<Vec<u64>>(),
            );
            load_s.push((0..self.nd).map(|d| per_device[d][t].2 as f64 / machines[d].storage).fold(0.0, f64::max));
            let nodes = turn.nodes.0..turn.nodes.1;
            compute_s.push(sets as f64 * nodes.clone().map(|k| (0..self.nd).map(|d| self.work[k][d] / machines[d].flops + if turn.streamed.contains(&k) { self.stored(&self.loads[k], d).1 as f64 / machines[d].storage } else { 0.0 }).fold(0.0, f64::max)).sum::<f64>());
            network_s.push(sets as f64 * nodes.map(|k| self.sent[k].iter().map(|&(a, b, bytes)| message(a, b, bytes)).fold(0.0, f64::max)).sum::<f64>());
        }
        let mut waits = 0.0;
        for t in 0..turns.turns.len() {
            let beside = if turns.ahead && t > 0 { compute_s[t - 1] + network_s[t - 1] } else { 0.0 };
            waits += (load_s[t] - beside).max(0.0);
        }
        let (computing, network) = (compute_s.iter().sum::<f64>(), network_s.iter().sum::<f64>());
        let e = Estimate { total: groups * (waits + computing + network), loading: groups * load_s.iter().sum::<f64>(), exchanging: groups * waits, computing: groups * computing, network: groups * network };
        (loads, memory, e)
    }
}

/// The devices of a map as the estimate sees them, and the seconds of a message between two of them.
#[cold]
pub(crate) fn machines(devices: &DeviceMapInput, share: (u64, u64)) -> SplitResult<(Vec<Machine>, Supply)> {
    let resource = devices.resource()?;
    let supply = Supply::from_device_graph(&resource.graph());
    let machines = supply
        .devices
        .iter()
        .map(|d| {
            let stated = resource.devices.iter().find(|x| x.id == d.id).and_then(|x| x.storage_bytes_per_s);
            Machine { id: d.id.clone(), flops: d.flops.max(1) as f64, memory: (d.memory_bytes as u128 * share.0 as u128 / share.1.max(1) as u128) as u64, storage: stated.map_or(default_storage(d.class), |x| x.to_f64()) }
        })
        .collect();
    Ok((machines, supply))
}

#[cold]
pub(crate) fn message_seconds(supply: &Supply, a: usize, b: usize, bytes: u64) -> f64 {
    supply.paths[a][b].as_ref().map_or(f64::INFINITY, |p| p.networks.iter().map(|&n| supply.networks[n].latency_ns as f64 * 1e-9 + bytes as f64 * 8.0 / supply.networks[n].capacity_bps.max(1) as f64).sum())
}

/// Along which dimension of every operator's result the devices share the work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Along {
    /// The first one that is long enough: the samples of a batch, the tokens, the rows, the channels of an image.
    First,
    /// The last one: the numbers of a dense layer's result. Each device then reads its share of the weights only.
    Last,
    /// The third of four, else the first: the rows of an image, the tokens of an attention's table.
    Rows,
}

impl Along {
    const ALL: [Along; 3] = [Along::First, Along::Last, Along::Rows];

    fn name(self) -> &'static str {
        match self {
            Along::First => "first",
            Along::Last => "last",
            Along::Rows => "rows",
        }
    }
}

/// The device of every point when each operator's result is shared among the devices by their `speeds`, in consecutive
/// pieces along one dimension. One inference goes through the operators one after another, so devices that compute at the
/// same time have to share each of them. (The matcher of a plan divides the model as a whole: it may give the first
/// layers to one device and the last to another, which sends little and lets one of them wait.)
#[cold]
pub fn spread(g: &OpGraph, along: Along, speeds: &[f64]) -> RunList<usize> {
    let all: f64 = speeds.iter().sum();
    let mut until = Vec::new();
    speeds.iter().fold(0.0, |sum, s| {
        until.push((sum + s) / all);
        sum + s
    });
    let mut out: Vec<(usize, usize)> = Vec::new();
    for range in g.point_ranges() {
        let dims = &g.values[range.value].dims;
        let enough = |k: &usize| dims[*k] >= speeds.len();
        let first = (0..dims.len()).find(enough);
        let axis = match along {
            Along::First => first,
            Along::Last => (0..dims.len()).rev().find(enough),
            Along::Rows => Some(2).filter(|k| dims.len() == 4 && enough(k)).or(first),
        };
        let Some(axis) = axis else {
            out.push((0, range.len));
            continue;
        };
        let inside: usize = dims[axis + 1..].iter().product();
        let ends: Vec<usize> = until.iter().enumerate().map(|(d, u)| if d + 1 == speeds.len() { dims[axis] } else { (u * dims[axis] as f64).round() as usize }).collect();
        for _ in 0..range.len / (dims[axis] * inside).max(1) {
            let mut from = 0;
            for (d, &end) in ends.iter().enumerate() {
                if end > from {
                    out.push((d, (end - from) * inside));
                }
                from = end.max(from);
            }
        }
    }
    out.into_iter().flat_map(|(d, n)| std::iter::repeat_n(d, n)).collect()
}

struct Planner<'a> {
    g: &'a OpGraph,
    machines: Vec<Machine>,
    supply: Supply,
    wish: Wish,
    compared: Vec<Compared>,
    found: Vec<Schedule>,
}

impl Planner<'_> {
    /// How much of a matrix is copied at a time, and kept of a tensor read in pieces, on a device of `memory` bytes.
    fn pieces(memory: u64) -> (usize, usize) {
        ((memory / 16).clamp(64 << 10, 64 << 20) as usize, (memory / 8).clamp(64 << 10, 256 << 20) as usize)
    }

    /// The ways to run on `chosen` (numbers of machines), in `count` turns or as few as memory needs.
    #[cold]
    fn look_at(&mut self, chosen: &[usize], count: Option<usize>) -> SplitResult<()> {
        if chosen.len() == 1 {
            return self.look_at_division(chosen, count, None);
        }
        let speeds: Vec<f64> = chosen.iter().map(|&d| self.machines[d].flops).collect();
        let mut seen: Vec<RunList<usize>> = Vec::new();
        for along in Along::ALL {
            let division = spread(self.g, along, &speeds);
            if !seen.contains(&division) {
                self.look_at_division(chosen, count, Some((along, &division)))?;
                seen.push(division);
            }
        }
        Ok(())
    }

    #[cold]
    fn look_at_division(&mut self, chosen: &[usize], count: Option<usize>, division: Option<(Along, &RunList<usize>)>) -> SplitResult<()> {
        let along = division.map(|d| d.0);
        let names: Vec<String> = chosen.iter().map(|&d| self.machines[d].id.clone()).collect();
        let memory: Vec<u64> = chosen.iter().map(|&d| self.machines[d].memory).collect();
        let (piece, kept) = Planner::pieces(*memory.iter().min().expect("a device"));
        let failed = |this: &mut Self, turns: usize, ahead: bool, e: SplitError| this.compared.push(Compared { devices: chosen.len(), along, turns, ahead, outcome: Err(format!("{}: {}", e.code.as_str(), e.message)) });
        let traced = division.map(|(_, d)| trace(self.g, Devices::from(d))).transpose()?;
        if traced.as_ref().is_some_and(|t| t.devices != chosen.len()) {
            self.compared.push(Compared { devices: chosen.len(), along, turns: count.unwrap_or(0), ahead: false, outcome: Err("a device would have no work".to_string()) });
            return Ok(());
        }
        let profile = Profile::new(self.g, traced.as_ref(), piece, kept);
        let inferences = self.wish.inferences.max(1);
        // as many inferences together as leave room for the loads: with all of them, half of them, ...
        let mut sets = inferences;
        let mut tries: Vec<(Vec<Turn>, bool, u64)> = Vec::new();
        let mut error = None;
        loop {
            let plain = match count {
                Some(c) => profile.cut_into(c, &memory, sets),
                None => profile.cut(&memory, sets, None, true),
            };
            match plain {
                Ok(turns) => {
                    let in_pieces = turns.iter().any(|t| !t.streamed.is_empty());
                    if turns.len() > 1 && !in_pieces {
                        // two turns side by side: half the room for the loads of each
                        let peak: Vec<u64> = (0..profile.nd).map(|d| profile.always + (0..self.g.nodes.len()).map(|k| profile.values(k, d, sets)).max().unwrap_or(0)).collect();
                        let half = (0..profile.nd).map(|d| memory[d].saturating_sub(peak[d]) / 2).min().unwrap_or(0);
                        let halves = match count {
                            Some(_) => Some(turns.clone()).filter(|t| (0..profile.nd).all(|d| profile.loads_of(t, d).iter().all(|l| l.0 <= half))),
                            None => profile.cut(&memory, sets, Some(half), false).ok(),
                        };
                        tries.extend(halves.map(|t| (t, true, sets)));
                    }
                    tries.push((turns, false, sets));
                }
                Err(e) => error = Some(e),
            }
            if sets == 1 {
                break;
            }
            sets = sets.div_ceil(2);
        }
        if let (true, Some(e)) = (tries.is_empty(), error) {
            failed(self, count.unwrap_or(0), false, e);
        }
        let of_chosen: Vec<&Machine> = chosen.iter().map(|&d| &self.machines[d]).collect();
        let message = |a: usize, b: usize, bytes: u64| message_seconds(&self.supply, chosen[a], chosen[b], bytes);
        let mut made = Vec::new();
        for (turns, ahead, sets) in tries {
            let turns = Turns { turns, ahead, piece, kept };
            let (loads, memory, estimate) = profile.figures(&turns, &of_chosen, sets, inferences.div_ceil(sets) as f64, &message);
            made.push(Schedule { devices: names.clone(), turns, division: division.map(|(a, d)| (a, d.clone())), speeds: of_chosen.iter().map(|m| m.flops as u64).collect(), inferences, together: sets, loads, memory, estimate });
        }
        // the best of every pair (turns, ahead) is shown
        for s in &made {
            match self.compared.iter_mut().find(|c| (c.devices, c.along, c.turns, c.ahead) == (chosen.len(), along, s.turns.turns.len(), s.turns.ahead) && c.outcome.is_ok()) {
                Some(c) => {
                    if c.outcome.as_ref().is_ok_and(|e| s.estimate.total < e.total) {
                        c.outcome = Ok(s.estimate);
                    }
                }
                None => self.compared.push(Compared { devices: chosen.len(), along, turns: s.turns.turns.len(), ahead: s.turns.ahead, outcome: Ok(s.estimate) }),
            }
        }
        self.found.extend(made);
        Ok(())
    }

    fn fastest(&self, among: impl Fn(&Schedule) -> bool) -> Option<Schedule> {
        // (the first of equals: fewer devices, then fewer turns)
        self.found.iter().filter(|s| among(s)).min_by(|a, b| a.estimate.total.total_cmp(&b.estimate.total)).cloned()
    }
}

/// The input as a model this module can run in turns: `E_MODE_UNSUPPORTED` for one it cannot.
#[cold]
fn model_of(input: &Input, settings: &PartitionSettings) -> SplitResult<Input> {
    let no = |why: &str| Err(SplitError::mode_unsupported("parts in turns", why));
    if settings.task != "infer" {
        return no("parts are computed in turns for inference; a split for training gives every device one part");
    }
    if settings.mode != "exact" || settings.matcher.mode != crate::matching::Mode::Exact || settings.ai_mode != "exact" {
        return no("parts are computed in turns in the synchronous mode (`exact`) and for a model that is split as it is");
    }
    let input = match input {
        // a chain of dense layers is read as operators too
        Input::Onnx { path, .. } => Input::read_onnx(path, &[])?,
        Input::Operators { .. } => input.clone(),
        _ => return no("parts are computed in turns for an ONNX model or a problem file"),
    };
    let Input::Operators { graph, .. } = &input else { unreachable!("made above") };
    if !graph.fallback.is_empty() {
        return no("the model has operators that ONNX Runtime runs, and those are not computed in turns");
    }
    Ok(input)
}

/// The way to run `input` on `devices` that `wish` asks for, every way that was compared, and the input as it is run.
///
/// `E_INFEASIBLE_MEMORY` if no way fits, `E_INFEASIBLE_COMPUTE` if the fastest takes longer than the time limit,
/// `E_MODE_UNSUPPORTED` for an input or settings it is not made for.
#[cold]
pub fn plan(input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings, wish: &Wish) -> SplitResult<(Schedule, Vec<Compared>, Input)> {
    let input = model_of(input, settings)?;
    let Input::Operators { graph, .. } = &input else { unreachable!("a model of operators") };
    let (machines, supply) = machines(devices, settings.matcher.memory_share)?;
    let mut p = Planner { g: graph, machines, supply, wish: wish.clone(), compared: Vec::new(), found: Vec::new() };
    // the fastest devices first
    let mut order: Vec<usize> = (0..p.machines.len()).filter(|&d| p.supply.devices[d].takes_parts()).collect();
    order.sort_by(|&a, &b| p.machines[b].flops.total_cmp(&p.machines[a].flops).then(a.cmp(&b)));
    let chosen = match wish.parts {
        Some(0) => return Err(SplitError::bad_input("--parts", "at least one part")),
        Some(parts) => {
            for n in (1..=order.len()).filter(|&n| parts % n as u64 == 0) {
                let turns = Some((parts / n as u64) as usize);
                if n == 1 {
                    for &d in &order {
                        p.look_at(&[d], turns)?;
                    }
                } else {
                    p.look_at(&order[..n], turns)?;
                }
            }
            p.fastest(|_| true)
        }
        None => {
            for &d in &order {
                p.look_at(&[d], None)?;
            }
            // what fits on one device is not split
            match p.fastest(|s| s.turns.turns.len() == 1 && s.turns.turns[0].streamed.is_empty()) {
                Some(s) => Some(s),
                None => {
                    for n in 2..=order.len() {
                        p.look_at(&order[..n], None)?;
                    }
                    p.fastest(|_| true)
                }
            }
        }
    };
    let compared = p.compared;
    let Some(s) = chosen else {
        let why: Vec<&str> = compared.iter().filter_map(|c| c.outcome.as_ref().err().map(String::as_str)).collect();
        let most = order.iter().map(|&d| p.machines[d].memory).max().unwrap_or(0);
        let mut e = SplitError::infeasible_memory(most + 1, most);
        e.message = format!("no way to run the model in turns fits: {}", why.join("; "));
        return Err(e);
    };
    if let Some(limit) = wish.time_limit_s.filter(|&l| s.estimate.total > l) {
        let mut e = SplitError::infeasible_compute(s.devices.join(", "), format!("{:.6}", s.estimate.total), format!("{limit}"));
        e.message = format!("the fastest way found takes an estimated {} ({}), and the time limit is {limit} s", seconds(s.estimate.total), s.form());
        return Err(e);
    }
    Ok((s, compared, input))
}

/// A time for people: three digits.
#[cold]
pub fn seconds(s: f64) -> String {
    match s {
        s if s < 1e-3 => format!("{:.3} ms", s * 1e3),
        s if s < 1.0 => format!("{:.0} ms", s * 1e3),
        s if s < 120.0 => format!("{s:.1} s"),
        s if s < 7200.0 => format!("{:.0} min", s / 60.0),
        s => format!("{:.1} h", s / 3600.0),
    }
}

#[cold]
fn form(devices: usize, along: Option<Along>, turns: usize, ahead: bool) -> String {
    let d = if devices == 1 { "1 device".to_string() } else { format!("{devices} devices") };
    let shared = match along {
        None => "",
        Some(Along::First) => ", sharing along the first dimension",
        Some(Along::Last) => ", sharing along the last dimension",
        Some(Along::Rows) => ", sharing along the rows",
    };
    match turns {
        1 => format!("{d}{shared}"),
        t => format!("{d} x {t} turns{shared}{}", if ahead { ", loading ahead" } else { "" }),
    }
}

impl Schedule {
    #[cold]
    fn form(&self) -> String {
        form(self.devices.len(), self.division.as_ref().map(|d| d.0), self.turns.turns.len(), self.turns.ahead)
    }

    pub fn parts(&self) -> usize {
        self.devices.len() * self.turns.turns.len()
    }

    /// What is estimated, for people, before anything is computed.
    #[cold]
    pub fn estimate_text(&self) -> String {
        let e = &self.estimate;
        let network = if self.devices.len() > 1 { format!(", messages {}", seconds(e.network)) } else { String::new() };
        format!("estimated time: {} (computing {}, waiting for parts to load {}{network}), from the speeds in resource.yaml\n", seconds(e.total), seconds(e.computing), seconds(e.exchanging))
    }

    /// What `dyne partition` prints.
    #[cold]
    pub fn text(&self, out: &Path, compared: &[Compared]) -> String {
        let mut text = format!("{}: {} parts: {}\n", out.display(), self.parts(), self.form());
        for (t, turn) in self.turns.turns.iter().enumerate() {
            for (d, device) in self.devices.iter().enumerate() {
                text += &format!("turn {t} on {device}: operators {} to {}, loads {} bytes, needs {} bytes of memory\n", turn.nodes.0, turn.nodes.1.max(1) - 1, self.loads[t][d], self.memory[t][d]);
            }
        }
        if self.together > 1 {
            text += &format!("{} inferences share the loading of a part\n", self.together);
        }
        text += "compared:\n";
        for c in compared {
            text += &match &c.outcome {
                Ok(e) => format!("  {}: {}\n", form(c.devices, c.along, c.turns, c.ahead), seconds(e.total)),
                Err(why) => format!("  {}: {why}\n", form(c.devices, c.along, c.turns.max(1), c.ahead)),
            };
        }
        text + &self.estimate_text()
    }

    #[cold]
    fn to_json(&self, compared: &[Compared], model_sha256: &str, limit: Option<f64>) -> String {
        let n = |x: u64| J::Num(x as u128);
        let ns = |s: f64| J::Num((s * 1e9).round().max(0.0) as u128);
        let estimate = |e: &Estimate| J::Obj(vec![("computing_ns", ns(e.computing)), ("exchanging_ns", ns(e.exchanging)), ("loading_ns", ns(e.loading)), ("network_ns", ns(e.network)), ("total_ns", ns(e.total))]);
        let nd = self.devices.len();
        let turns = self.turns.turns.iter().enumerate().map(|(t, turn)| {
            let parts = (0..nd).map(|d| J::Obj(vec![("device", J::Str(self.devices[d].clone())), ("id", n((t * nd + d) as u64)), ("load_bytes", n(self.loads[t][d])), ("memory_bytes", n(self.memory[t][d]))])).collect();
            J::Obj(vec![("operators", J::Arr(vec![n(turn.nodes.0 as u64), n(turn.nodes.1 as u64)])), ("parts", J::Arr(parts)), ("read_in_pieces", J::Arr(turn.streamed.iter().map(|&k| n(k as u64)).collect()))])
        });
        let ways = compared.iter().map(|c| {
            let mut of = vec![("devices", n(c.devices as u64)), ("along", c.along.map_or(J::Null, |a| J::Str(a.name().to_string()))), ("turns", n(c.turns as u64)), ("loading_ahead", J::Bool(c.ahead))];
            of.push(match &c.outcome {
                Ok(e) => ("total_ns", ns(e.total)),
                Err(why) => ("refused", J::Str(why.clone())),
            });
            J::Obj(of)
        });
        let division = self.division.as_ref().map_or(J::Null, |d| J::Obj(vec![("along", J::Str(d.0.name().to_string())), ("speeds", J::Arr(self.speeds.iter().map(|&s| n(s)).collect())), ("sha256", J::Str(division_sha256(&d.1)))]));
        J::Obj(vec![
            ("version", n(VERSION)),
            ("model_sha256", J::Str(model_sha256.to_string())),
            ("devices", J::Arr(self.devices.iter().cloned().map(J::Str).collect())),
            ("parts", n(self.parts() as u64)),
            ("turns", J::Arr(turns.collect())),
            ("loading_ahead", J::Bool(self.turns.ahead)),
            ("copied_bytes", n(self.turns.piece as u64)),
            ("kept_bytes", n(self.turns.kept as u64)),
            ("inferences", n(self.inferences)),
            ("together", n(self.together)),
            ("estimate", estimate(&self.estimate)),
            ("time_limit_ns", limit.map_or(J::Null, ns)),
            ("compared", J::Arr(ways.collect())),
            ("division", division),
        ])
        .text()
            + "\n"
    }

    #[cold]
    fn from_json(text: &str) -> SplitResult<Written> {
        let bad = |what: &str| SplitError::bad_input(FILE, format!("{what} is missing or not as `dyne partition` writes it"));
        let v = crate::json::parse(text).map_err(|_| bad("the JSON text"))?;
        let num = |v: &Value, key: &str| v.get(key).and_then(Value::as_u64).ok_or_else(|| bad(key));
        if num(&v, "version")? != VERSION {
            return Err(bad("version 1"));
        }
        let list = |v: &Value, key: &str| -> SplitResult<Vec<Value>> { v.get(key).and_then(Value::as_arr).map(<[Value]>::to_vec).ok_or_else(|| bad(key)) };
        let flag = |v: &Value, key: &str| v.get(key).and_then(Value::as_bool).ok_or_else(|| bad(key));
        let devices: Vec<String> = list(&v, "devices")?.iter().map(|d| d.as_str().map(String::from).ok_or_else(|| bad("devices"))).collect::<SplitResult<_>>()?;
        let (mut turns, mut loads, mut memory) = (Vec::new(), Vec::new(), Vec::new());
        for t in list(&v, "turns")? {
            let whole = |x: &Value| x.as_u64().map(|x| x as usize).ok_or_else(|| bad("turns"));
            let nodes = list(&t, "operators")?.iter().map(whole).collect::<SplitResult<Vec<_>>>()?;
            let [a, b] = nodes[..] else { return Err(bad("turns[].operators")) };
            turns.push(Turn { nodes: (a, b), streamed: list(&t, "read_in_pieces")?.iter().map(whole).collect::<SplitResult<_>>()? });
            let parts = list(&t, "parts")?;
            if parts.len() != devices.len() {
                return Err(bad("turns[].parts"));
            }
            loads.push(parts.iter().map(|p| num(p, "load_bytes")).collect::<SplitResult<_>>()?);
            memory.push(parts.iter().map(|p| num(p, "memory_bytes")).collect::<SplitResult<_>>()?);
        }
        // the devices of the points follow from the model ([`checked`])
        let (mut speeds, mut division_sha256) = (Vec::new(), String::new());
        let division = match v.get("division") {
            Some(d) if d.is_null() => None,
            Some(d) => {
                let along = Along::ALL.into_iter().find(|a| d.get("along").and_then(Value::as_str) == Some(a.name())).ok_or_else(|| bad("division.along"))?;
                speeds = list(d, "speeds")?.iter().filter_map(Value::as_u64).filter(|&x| x > 0).collect();
                division_sha256 = d.get("sha256").and_then(Value::as_str).ok_or_else(|| bad("division.sha256"))?.to_string();
                Some((along, RunList::default()))
            }
            None => return Err(bad("division")),
        };
        if devices.is_empty() || turns.is_empty() || (devices.len() > 1) != division.is_some() || division.is_some() && speeds.len() != devices.len() {
            return Err(bad("devices, turns or division"));
        }
        let e = v.get("estimate").ok_or_else(|| bad("estimate"))?;
        let s = |key: &str| num(e, key).map(|x| x as f64 * 1e-9);
        let estimate = Estimate { total: s("total_ns")?, loading: s("loading_ns")?, exchanging: s("exchanging_ns")?, computing: s("computing_ns")?, network: s("network_ns")? };
        let schedule = Schedule {
            devices,
            turns: Turns { turns, ahead: flag(&v, "loading_ahead")?, piece: num(&v, "copied_bytes")? as usize, kept: num(&v, "kept_bytes")? as usize },
            division,
            speeds,
            inferences: num(&v, "inferences")?.max(1),
            together: num(&v, "together")?.max(1),
            loads,
            memory,
            estimate,
        };
        Ok(Written { schedule, model_sha256: v.get("model_sha256").and_then(Value::as_str).ok_or_else(|| bad("model_sha256"))?.to_string(), division_sha256 })
    }
}

/// The SHA-256 of the model file without its large tensors: which model it is, at the cost of reading a small part of it.
#[cold]
fn model_sha256(path: &Path) -> SplitResult<String> {
    Ok(crate::sha256::sha256_hex(&crate::numbers::leave_weights(path, crate::opgraph::LEAVE_BYTES)?))
}

/// Writes the output directory of a schedule: the model, the device map and [`FILE`].
#[cold]
pub fn write(out: &Path, input: &Input, devices: &DeviceMapInput, schedule: &Schedule, compared: &[Compared], wish: &Wish) -> SplitResult<()> {
    let Input::Operators { path, .. } = input else { return Err(SplitError::mode_unsupported("parts in turns", "an ONNX model is needed")) };
    let staged = crate::error::StagedDir::begin(out)?;
    crate::commands::write_onnx_into(&staged, input)?;
    staged.write("device.yaml", devices.yaml.as_bytes())?;
    staged.write("resource.yaml", devices.resource()?.to_yaml().as_bytes())?;
    staged.write(FILE, schedule.to_json(compared, &model_sha256(path)?, wish.time_limit_s).as_bytes())?;
    staged.commit_output()
}

/// A schedule as its file has it: without the devices of the points, which follow from the model.
struct Written {
    schedule: Schedule,
    model_sha256: String,
    division_sha256: String,
}

/// Which device has which points, as a hash: that a program of another version divides in the same way.
#[cold]
fn division_sha256(d: &RunList<usize>) -> String {
    crate::sha256::sha256_hex(d.runs().map(|(d, n)| format!("{d} {n}\n")).collect::<String>().as_bytes())
}

/// The schedule of an output directory; `None` if it holds something else.
#[cold]
fn read(dir: &Path) -> SplitResult<Option<Written>> {
    let path = dir.join(FILE);
    if !path.exists() {
        return Ok(None);
    }
    Schedule::from_json(&std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?).map(Some)
}

/// What a directory with a schedule holds, checked.
struct Checked {
    schedule: Schedule,
    g: OpGraph,
    traced: Option<Trace>,
    /// The class of each device.
    classes: Vec<DeviceClass>,
}

/// Reads the schedule of `dir` and works out again what it says: `E_PLAN_INVALID` if the model is another one, the turns
/// or the division are not of this model, a figure is not what the parts need, or a part does not fit its device.
#[cold]
fn checked(dir: &Path) -> SplitResult<Checked> {
    let wrong = |place: &str, why: String| SplitError::plan_invalid("REQ-PLAN-1", format!("{FILE}: {place}"), why);
    let Written { mut schedule, model_sha256: sha256, division_sha256: expected } = read(dir)?.ok_or_else(|| SplitError::bad_input(dir.display().to_string(), "it holds no schedule.json"))?;
    let model = crate::commands::onnx_of(dir)?.ok_or_else(|| SplitError::bad_input(dir.display().to_string(), "the model is not there"))?;
    if model_sha256(&model)? != sha256 {
        return Err(wrong("model_sha256", "the model is not the one the schedule was made for".to_string()));
    }
    let g = crate::commands::operators_as_written(dir, &model)?;
    let end = schedule.turns.turns.iter().try_fold(0, |at, t| (t.nodes.0 == at && t.nodes.1 >= at && t.streamed.iter().all(|k| (t.nodes.0..t.nodes.1).contains(k))).then_some(t.nodes.1));
    if end != Some(g.nodes.len()) {
        return Err(wrong("turns", format!("they are not the model's {} operators in order", g.nodes.len())));
    }
    let traced = match &mut schedule.division {
        Some((along, division)) => {
            *division = spread(&g, *along, &schedule.speeds.iter().map(|&s| s as f64).collect::<Vec<_>>());
            if division_sha256(division) != expected {
                return Err(wrong("division", "the devices' shares are not those the schedule was made with".to_string()));
            }
            Some(trace(&g, Devices::from(&*division))?)
        }
        None => None,
    };
    if traced.as_ref().map_or(1, |t| t.devices) != schedule.devices.len() {
        return Err(wrong("division", "a device has no part".to_string()));
    }
    let map = dir.join("device.yaml");
    let devices = DeviceMapInput::from_yaml(&std::fs::read_to_string(&map).map_err(|e| SplitError::io(&map, &e))?)?;
    // (the share of the memory a part may use was the user's when the split was made; no part may have more than all)
    let (all, supply) = machines(&devices, (1, 1))?;
    let of: Vec<&Machine> = schedule.devices.iter().map(|id| all.iter().find(|m| m.id == *id).ok_or_else(|| wrong("devices", format!("{id:?} is not in device.yaml")))).collect::<SplitResult<_>>()?;
    if let Some(d) = supply.devices.iter().find(|d| !d.takes_parts() && schedule.devices.contains(&d.id)) {
        return Err(wrong("devices", format!("device.yaml says `parts: false` for {}", d.id)));
    }
    let profile = Profile::new(&g, traced.as_ref(), schedule.turns.piece, schedule.turns.kept);
    let (loads, memory, _) = profile.figures(&schedule.turns, &of, schedule.together, 1.0, &|_, _, _| 0.0);
    if loads != schedule.loads || memory != schedule.memory {
        return Err(wrong("turns", "the bytes loaded or the memory are not what the parts need".to_string()));
    }
    for (d, m) in of.iter().enumerate() {
        if let Some(t) = memory.iter().find(|t| t[d] > m.memory) {
            return Err(wrong("turns", format!("a part needs {} bytes and {} has {}", t[d], m.id, m.memory)));
        }
    }
    drop(profile);
    let resource = devices.resource()?;
    let classes = schedule.devices.iter().map(|id| resource.devices.iter().find(|x| x.id == *id).map_or(DeviceClass::Cpu, |x| x.class)).collect();
    Ok(Checked { schedule, g, traced, classes })
}

/// The text of a directory's schedule if it is one of a physics problem ([`crate::grid_schedule`]).
#[cold]
fn of_grid(dir: &Path) -> SplitResult<Option<Value>> {
    let path = dir.join(FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?;
    let v = crate::json::parse(&text).map_err(|_| SplitError::bad_input(FILE, "it is not the JSON text that `dyne partition` writes"))?;
    Ok(Some(v).filter(|v| v.get("kind").and_then(Value::as_str) == Some("grid")))
}

/// `dyne verify` of a directory with a schedule.
#[cold]
pub fn verify(dir: &Path) -> SplitResult<String> {
    if let Some(v) = of_grid(dir)? {
        return crate::grid_schedule::verify(dir, &v);
    }
    let c = checked(dir)?;
    Ok(format!("{}: the schedule is valid: {} parts, {}\n", dir.display(), c.schedule.parts(), c.schedule.form()))
}

/// An engine for every device of the class `gpu` that is here; an error if the plan has none.
#[cold]
pub(crate) fn on_gpus<E>(devices: &[String], classes: &[DeviceClass], here: &dyn Fn(usize) -> bool, make: &mut dyn FnMut() -> SplitResult<E>) -> SplitResult<Vec<Option<E>>> {
    if !classes.contains(&DeviceClass::Gpu) {
        return Err(SplitError::bad_input("--engine", format!("it is for the devices of the class gpu, and none of {} is one", devices.join(", "))));
    }
    classes.iter().enumerate().map(|(d, class)| if *class == DeviceClass::Gpu && here(d) { make().map(Some) } else { Ok(None) }).collect()
}

impl Estimate {
    /// This estimate, `scale` times, beside the measured time: with the network if some devices are on other computers.
    #[cold]
    pub(crate) fn beside(&self, places: Option<&BTreeMap<String, Place>>, devices: usize, scale: f64, wall: f64) -> String {
        beside(places, devices, scale * self.total, scale * self.network, wall)
    }
}

/// An estimated time, `network` of it for the network, beside the measured time ([`Estimate::beside`]).
#[cold]
pub(crate) fn beside(places: Option<&BTreeMap<String, Place>>, devices: usize, total: f64, network: f64, wall: f64) -> String {
    let apart = places.is_some_and(|p| p.values().any(|at| *at != Place::Here));
    let (seconds, which) = match (apart, devices) {
        (true, _) => (total, " with the network of the device map"),
        (_, 1) => (total - network, ""),
        _ => (total - network, " without the network, which a run inside one computer does not have,"),
    };
    format!("the estimate{which} was {:.2} times the measured time\n", seconds / wall)
}

/// What computes a device's parts.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Made {
    /// `None`: Dyne's own arithmetic.
    pub name: Option<String>,
    pub tolerance: Option<Rational>,
}

impl Made {
    /// As a node tells it.
    pub(crate) fn text(&self) -> String {
        format!("{}\n{}", self.tolerance.map_or("0".to_string(), |t| t.text()), self.name.as_deref().unwrap_or(""))
    }

    fn parse(text: &str) -> Option<Made> {
        let (tolerance, name) = text.split_once('\n')?;
        Some(Made { name: (!name.is_empty()).then(|| name.to_string()), tolerance: Some(Rational::parse(tolerance)?).filter(|t| !t.is_zero()) })
    }
}

/// What computes here, with what the other computers said of theirs; nothing if all is Dyne's own arithmetic.
#[cold]
pub(crate) fn merged(mut here: Vec<Made>, answers: &BTreeMap<usize, String>, nd: usize) -> SplitResult<Vec<Made>> {
    here.resize(nd, Made::default());
    for (&d, text) in answers {
        here[d] = Made::parse(text).ok_or_else(|| SplitError::bad_input("computers", format!("{text:?} is not what a device computes with")))?;
    }
    Ok(if here.iter().all(|m| *m == Made::default()) { Vec::new() } else { here })
}

pub(crate) fn loosest(with: &[Made]) -> Option<Rational> {
    with.iter().filter_map(|m| m.tolerance).max_by(|a, b| a.to_f64().total_cmp(&b.to_f64()))
}

#[cold]
pub(crate) fn read_places(path: &Path) -> SplitResult<BTreeMap<String, Place>> {
    crate::computers::read_computers(&std::fs::read_to_string(path).map_err(|e| SplitError::io(path, &e))?)
}

pub(crate) fn is_here(places: &BTreeMap<String, Place>, device: &str) -> bool {
    places.get(device) == Some(&Place::Here)
}

/// Ends a run on several computers that went well, and says what went between them.
#[cold]
pub(crate) fn end_text(c: Computers, devices: &[String]) -> SplitResult<String> {
    let mut sent = c.values_sent();
    let (mut again, mut text) = (c.again(), String::new());
    for (p, name) in c.others() {
        let x = c.take_values(p, "counts").map_err(|e| c.fail(e))?;
        let [values, broken] = x[..] else { return Err(c.fail(SplitError::bad_input("computers", "counts that make no sense"))) };
        sent += values as u64;
        again += broken as u64;
        text += &format!("on another computer: {name}\n");
    }
    text += &format!("on this computer: {}\n", if c.here().is_empty() { "nothing but this report".to_string() } else { c.here().iter().map(|&d| devices[d].clone()).collect::<Vec<_>>().join(", ") });
    text += &format!("sent between the computers: {sent} values, 8 bytes each and 72 more for every {} of them; {again} connections were made again\n", crate::computers::PIECE);
    c.finish_all();
    Ok(text)
}

/// All turns of a group of inputs, of which the devices elsewhere compute theirs: they get their elements of the inputs and
/// give those of the outputs, and their times.
#[cold]
fn go_with<'g>(c: &mut Computers, g: &'g OpGraph, trace: Option<&Trace>, turns: &Turns, group: &[Vec<crate::onnx_run::Tensor>], live: crate::oprun::turns::Live<'g>, by: &mut [Option<Box<dyn Engine>>]) -> SplitResult<(crate::oprun::turns::Live<'g>, Vec<Vec<Spent>>)> {
    let elsewhere: Vec<(usize, usize)> = c.others().iter().flat_map(|(p, _)| c.devices_of(*p).into_iter().map(move |d| (*p, d))).collect();
    for &(p, d) in &elsewhere {
        c.tell_values(p, "inputs", &live.of_device(g, trace, d, &g.inputs));
    }
    let count = turns.turns.len();
    let (mut live, mut spent) = crate::oprun::turns::go(g, trace, turns, (0, count), group, live, &mut Hooks { engines: by, away: Some(c.away()), ..Hooks::default() })?;
    let outputs = crate::oprun::turns::output_values(g);
    for &(p, d) in &elsewhere {
        live.put(g, trace, d, &outputs, group.len(), &c.take_values(p, "outputs")?)?;
        let times = c.take_values(p, "times")?;
        if times.len() != 5 * count {
            return Err(SplitError::bad_input("computers", "times that make no sense"));
        }
        for (turn, x) in spent.iter_mut().zip(times.chunks(5)) {
            turn[d] = spent_of(x);
        }
    }
    Ok((live, spent))
}

pub(crate) fn spent_of(x: &[f64]) -> Spent {
    Spent { loading: x[0], exchanging: x[1], computing: x[2], waiting: x[3], loaded_bytes: x[4] as u64 }
}

pub(crate) fn times_of(s: &Spent) -> [f64; 5] {
    [s.loading, s.exchanging, s.computing, s.waiting, s.loaded_bytes as f64]
}

/// That the other computers are ready, `started` ago; the run's time begins now.
#[cold]
pub(crate) fn ready_text(started: &mut Instant) -> String {
    let took = started.elapsed().as_secs_f64();
    *started = Instant::now();
    format!("the other computers have the plan's files and are ready, after {}\n", seconds(took))
}

/// What a job says under a name.
pub(crate) fn job_of<'a>(job: &'a Job, name: &str) -> Option<&'a str> {
    job.iter().find(|(k, _)| k == name).map(|(_, v)| &v[..])
}

/// A node's part of a run: the plan in `dir` is checked as `dyne run` checks it, and the devices that are here are computed.
/// Gives a line for the user.
#[cold]
pub fn take_part(dir: &Path, c: &mut Computers, job: &Job, make: &mut dyn Engines) -> SplitResult<String> {
    if let Some(v) = of_grid(dir)? {
        return crate::grid_schedule::take_part(dir, &v, c, job, make);
    }
    let Checked { schedule, g, traced, classes } = checked(dir)?;
    let mut by: Vec<Option<Box<dyn Engine>>> = Vec::new();
    if let Some(wanted) = job_of(job, "engine") {
        by = on_gpus(&schedule.devices, &classes, &|d| c.here().contains(&d), &mut || make.network(wanted, g.format))?;
    }
    let made = |d: usize| by.get(d).and_then(Option::as_ref).map_or_else(Made::default, |e| Made { name: Some(e.name()), tolerance: e.tolerance(g.format) });
    c.ready(&c.here().iter().map(|&d| made(d).text()).collect::<Vec<_>>())?;
    let inferences: usize = job_of(job, "inferences").and_then(|n| n.parse().ok()).ok_or_else(|| SplitError::bad_input("computers", "a job without a number of inferences"))?;
    let (trace, outputs, here) = (traced.as_ref(), crate::oprun::turns::output_values(&g), c.here().to_vec());
    let blank = crate::oprun::turns::blank(&g)?;
    let mut left = inferences;
    while left > 0 {
        let n = left.min(schedule.together as usize);
        left -= n;
        let mut live = crate::oprun::turns::Live::none(trace);
        for &d in &here {
            live.put(&g, trace, d, &g.inputs, n, &c.take_values(0, "inputs")?)?;
        }
        let (live, spent) = crate::oprun::turns::go(&g, trace, &schedule.turns, (0, schedule.turns.turns.len()), &vec![blank.clone(); n], live, &mut Hooks { engines: &mut by, away: Some(c.away()), ..Hooks::default() })?;
        for &d in &here {
            c.tell_values(0, "outputs", &live.of_device(&g, trace, d, &outputs));
            c.tell_values(0, "times", &spent.iter().flat_map(|t| times_of(&t[d])).collect::<Vec<f64>>());
        }
    }
    c.tell_values(0, "counts", &[c.values_sent() as f64, c.again() as f64]);
    Ok(format!("{inferences} inferences, {}", here.iter().map(|&d| schedule.devices[d].clone()).collect::<Vec<_>>().join(", ")))
}

/// What computed a run, for the saves: a run goes on with the same engines only.
#[cold]
pub(crate) fn names(engines: impl ExactSizeIterator<Item = Option<String>>) -> String {
    if engines.len() == 0 {
        return "none".to_string();
    }
    engines.map(|e| e.unwrap_or_else(|| "none".to_string())).collect::<Vec<_>>().join(" ")
}

/// What computed each device's parts (nothing for a run without engines), and how the results agree with one device.
#[cold]
pub(crate) fn engines_text(devices: &[String], engines: impl Iterator<Item = Option<String>>, tolerance: Option<Rational>) -> String {
    let mut text: String = devices.iter().zip(engines).map(|(device, e)| format!("{device} computed with {}\n", e.unwrap_or_else(|| "Dyne's own arithmetic".to_string()))).collect();
    if let Some(t) = tolerance {
        text += &format!("the results agree with one device within {} of (1 + |value|), not bit for bit\n", t.text());
    }
    text
}

/// Whether `got` is what one device computed: its bits, or within the tolerance of the engines.
pub(crate) fn near(got: f64, one: f64, tolerance: Option<Rational>) -> bool {
    got.to_bits() == one.to_bits() || tolerance.is_some_and(|t| (got - one).abs() <= t.to_f64() * (1.0 + one.abs()))
}

#[cold]
pub(crate) fn compared_text(same: bool, tolerance: Option<Rational>, how: &str) -> String {
    match tolerance {
        None => format!("equal to one device bit for bit{how}: {}\n", if same { "yes" } else { "NO" }),
        Some(t) => format!("compared with one device{how}: {} the tolerance of {}\n", if same { "within" } else { "OUTSIDE" }, t.text()),
    }
}

/// `dyne run` of a directory with a schedule. `said` gets the estimate before anything is computed. `engines`: what the
/// user wrote after `--engine`, and what makes an engine of it; the devices of the class `gpu` get one each.
#[cold]
pub fn run(dir: &Path, settings: &RunSettings, said: &mut dyn FnMut(&str), engines: Option<(&str, &mut dyn Engines)>, on: Option<&Path>) -> SplitResult<RunReport> {
    // (buffers from 256 KiB on are mapped one by one, and a freed one is unmapped)
    crate::commands::give_freed_memory_back(256 << 10);
    if let Some(v) = of_grid(dir)? {
        return crate::grid_schedule::run(dir, &v, settings, said, engines, on);
    }
    if settings.steps.is_some_and(|s| s != 1) {
        return Err(SplitError::bad_input("--steps", "a model runs one inference: 1 step"));
    }
    let Checked { schedule, g, traced, classes } = checked(dir)?;
    let places = on.map(read_places).transpose()?;
    if places.is_some() && settings.save.is_some() {
        return Err(SplitError::mode_unsupported("--save", "a run on several computers is not saved yet"));
    }
    let mut wanted_engine = None;
    let mut by: Vec<Option<Box<dyn Engine>>> = Vec::new();
    if let Some((wanted, make)) = engines {
        wanted_engine = Some(wanted.to_string());
        by = on_gpus(&schedule.devices, &classes, &|d| places.as_ref().is_none_or(|p| is_here(p, &schedule.devices[d])), &mut || make.network(wanted, g.format))?;
    }
    // (values of an engine are not those of another: a saved run goes on with the same ones)
    let computed_by = names(by.iter().map(|e| e.as_ref().and_then(|e| e.plan_name())));
    let mut with: Vec<Made> = by.iter().map(|e| e.as_ref().map_or_else(Made::default, |e| Made { name: Some(e.name()), tolerance: e.tolerance(g.format) })).collect();
    said(&schedule.estimate_text());
    let (sets, held) = match &settings.inputs {
        Some(folder) => (crate::model_inputs::given_inputs(&g, folder)?, String::new()),
        None => {
            let mut sets = Vec::new();
            let mut held = String::new();
            for i in 0..schedule.inferences {
                let (inputs, text) = crate::model_inputs::drawn_inputs(&g, settings.input_seed + i, &settings.input_ranges)?;
                sets.push((if schedule.inferences == 1 { String::new() } else { format!("seed-{}", settings.input_seed + i) }, inputs));
                held = text;
            }
            (sets, held)
        }
    };
    let inputs: Vec<_> = sets.iter().map(|s| s.1.clone()).collect();
    let nd = schedule.devices.len();
    let mut spent = vec![vec![crate::oprun::turns::Spent::default(); nd]; schedule.turns.turns.len()];
    let identity = || -> SplitResult<Identity> {
        let text = |e: std::io::Error| SplitError::io(dir, &e);
        let mut numbers = Checksum::new();
        inputs.iter().flatten().for_each(|t| t.data.chunks(1 << 13).for_each(|c| numbers.update(&c.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())));
        // (the stored numbers, which the schedule's hash of the model does not cover)
        let model = crate::commands::onnx_of(dir)?.expect("the model was read");
        let mut files = vec![model.clone()];
        files.extend(OpGraph::external_files_of(&model)?.into_iter().map(|f| model.with_file_name(f)));
        let weights = files.iter().map(|f| crate::saves::checksum_of(f).map(|c| format!("{c:016x}"))).collect::<SplitResult<Vec<_>>>()?.join(" ");
        Ok(vec![("schedule", crate::sha256::sha256_hex(&std::fs::read(dir.join(FILE)).map_err(text)?)), ("model", weights), ("inputs", format!("{} sets, {:016x}", inputs.len(), numbers.finish())), ("engines", computed_by.clone())])
    };
    let mut saves = settings.save.as_ref().map(|wish| Saves::open(wish, identity()?)).transpose()?;
    let mut started = Instant::now();
    let count = schedule.turns.turns.len();
    // what is done is counted in turns, those of every group of inputs that shares the loading after the one before
    let groups: Vec<_> = inputs.chunks(schedule.together as usize).collect();
    let before = saves.as_ref().and_then(|s| s.1.as_ref()).map_or(0, |f| f.done);
    let mut done = before;
    let mut values: Vec<f64> = Vec::new();
    let mut live = None;
    let mut computers = None;
    if let Some(places) = &places {
        let mut job: Job = vec![("inferences".to_string(), inputs.len().to_string())];
        job.extend(wanted_engine.map(|w| ("engine".to_string(), w)));
        let model = crate::commands::onnx_of(dir)?.expect("the model was read");
        let mut files: Vec<PathBuf> = [FILE, "device.yaml", "resource.yaml", "model.shapes", crate::commands::PARAMETERS_FILE].iter().map(PathBuf::from).filter(|f| dir.join(f).exists()).collect();
        files.push(Path::new(crate::commands::ONNX_DIR).join(model.file_name().unwrap_or_default()));
        files.extend(OpGraph::external_files_of(&model)?.into_iter().map(|f| Path::new(crate::commands::ONNX_DIR).join(f)));
        let (c, answers) = crate::computers::lead(dir, &files, &schedule.devices, places, &job)?;
        with = merged(with, &answers, nd)?;
        computers = Some(c);
        said(&ready_text(&mut started));
    }
    let tolerance = loosest(&with);
    if let Some(found) = saves.as_mut().and_then(|s| s.1.take()) {
        values = found.numbers("outputs")?;
        if done as usize % count > 0 {
            live = Some(crate::oprun::turns::Live::read(&g, &found.read("values")?)?);
        }
    }
    while (done as usize) < groups.len() * count {
        let (group, mut t) = (groups[done as usize / count], done as usize % count);
        let mut now = match live.take() {
            Some(l) => l,
            None => crate::oprun::turns::begin(&g, traced.as_ref(), group)?,
        };
        let mut next = if saves.is_some() { 1 } else { count };
        while t < count {
            let range = (t, (t + next).min(count));
            let from = Instant::now();
            let (after, times) = match &mut computers {
                None => crate::oprun::turns::go(&g, traced.as_ref(), &schedule.turns, range, group, now, &mut Hooks { engines: &mut by, ..Hooks::default() })?,
                Some(c) => {
                    let done = go_with(c, &g, traced.as_ref(), &schedule.turns, group, now, &mut by);
                    done.map_err(|e| c.fail(e))?
                }
            };
            let took = from.elapsed();
            now = after;
            for (all, now) in spent[range.0..range.1].iter_mut().flatten().zip(times.iter().flatten()) {
                all.loading += now.loading;
                all.exchanging += now.exchanging;
                all.computing += now.computing;
                all.waiting += now.waiting;
                all.loaded_bytes += now.loaded_bytes;
            }
            done += (range.1 - range.0) as u64;
            t = range.1;
            if let Some((s, _)) = &mut saves {
                // (after the last turn of a group its outputs are saved instead, below)
                if t < count && s.due(done) {
                    s.save(done, |file| {
                        file("values", &mut |part| now.write(part))?;
                        file("outputs", &mut |part| part.numbers(values.iter().copied()))
                    })?;
                }
                next = s.until_due(done, (range.1 - range.0) as u64, took) as usize;
            }
        }
        values.extend(crate::oprun::turns::end(&g, traced.as_ref(), group, now)?.into_iter().flatten().flat_map(|t| t.data));
        if let Some((s, _)) = saves.as_mut().filter(|(s, _)| s.due(done)) {
            s.save(done, |file| file("outputs", &mut |part| part.numbers(values.iter().copied())))?;
        }
    }
    let bytes = crate::oprun::turns::bytes_of(&g, traced.as_ref(), inputs.len());
    let travelled = computers.map(|c| end_text(c, &schedule.devices)).transpose()?;
    // the outputs as tensors again, in the order they were computed
    let outputs = outputs_of(&g, &values, inputs.len())?;
    let wall = started.elapsed().as_secs_f64();
    let mut text = format!("model: {} inferences ({} points, {} outputs)\n{held}", sets.len(), g.points(), g.outputs.len());
    for ((name, _), of) in sets.iter().zip(&outputs) {
        if let Some(folder) = &settings.outputs {
            for (j, t) in of.iter().enumerate() {
                crate::error::write_file_atomic(folder.join(name).join(format!("output_{j}.pb")), &t.to_bytes())?;
            }
        }
        let of_set: Vec<f64> = of.iter().flat_map(|t| t.data.iter().copied()).collect();
        if !name.is_empty() {
            text += &format!("inputs {name}: sha256 of the outputs {}\n", crate::commands::digest(&of_set));
        }
    }
    text += &engines_text(&schedule.devices, with.iter().map(|m| m.name.clone()), tolerance);
    text += &travelled.unwrap_or_default();
    let values_sha256 = crate::commands::digest(&values);
    text += &format!("{} parts ran, {}; sha256 of the final values {values_sha256}\n", schedule.parts(), schedule.form());
    let mut measured = Vec::new();
    for (i, (a, b)) in (0..nd).flat_map(|a| (a + 1..nd).map(move |b| (a, b))).enumerate() {
        for (from, to) in [(a, b), (b, a)] {
            let sent = bytes[from * nd + to];
            if sent > 0 {
                text += &format!("{} to {}: {sent} bytes\n", schedule.devices[from], schedule.devices[to]);
                measured.push((i, from, to, sent / sets.len() as u64, sets.len() as u64));
            }
        }
    }
    let total = |f: &dyn Fn(&crate::oprun::turns::Spent) -> f64| (0..nd).map(|d| spent.iter().map(|t| f(&t[d])).sum::<f64>()).fold(0.0, f64::max);
    let (computing, exchanging) = (total(&|s| s.computing), total(&|s| s.exchanging));
    text += &format!("measured time: {} (computing {}, waiting for parts to load {}; the busiest device's)\n", seconds(wall), seconds(computing), seconds(exchanging));
    if let Some((s, _)) = &saves {
        text += &resumed(before, (groups.len() * count) as u64, "turns");
        text += &s.text();
    }
    if before == 0 {
        // (the estimate is for the inferences it was made for; messages between threads of one process take no time of a network)
        let scale = sets.len() as f64 / schedule.inferences as f64;
        text += &schedule.estimate.beside(places.as_ref(), nd, scale, wall);
    }
    let mut equal = None;
    if settings.verify_single {
        let mut same = true;
        for (x, y) in inputs.iter().zip(&outputs) {
            let one = crate::oprun::infer(&g, x)?;
            same &= one.len() == y.len() && one.iter().zip(y).all(|(a, b)| a.dims == b.dims && a.data.iter().zip(&b.data).all(|(p, q)| near(*q, *p, tolerance)));
        }
        equal = Some(same);
        text += &compared_text(same, tolerance, "");
    }
    Ok(RunReport { values, values_sha256, steps: 1, inferences: Some(sets.len() as u64), measured, equal_to_single: equal, text, ..RunReport::default() })
}

/// The values of every set's outputs, one after another, as the model's outputs.
#[cold]
fn outputs_of(g: &OpGraph, values: &[f64], sets: usize) -> SplitResult<Vec<Vec<crate::onnx_run::Tensor>>> {
    use crate::onnx_run::{Dtype, Tensor};
    let of_set: usize = g.outputs.iter().map(|&v| g.values[v].len()).sum();
    if values.len() != of_set * sets {
        return Err(SplitError::bad_input("--resume", "the saved outputs are not those of this model"));
    }
    let mut at = 0;
    Ok((0..sets)
        .map(|_| {
            let tensor = |&v: &usize| {
                let value = &g.values[v];
                let dtype = if value.int { Dtype::I64 } else { crate::model_inputs::float_of(g) };
                at += value.len();
                Tensor { name: value.name.clone(), dtype, dims: value.dims.clone(), data: values[at - value.len()..at].to_vec() }
            };
            g.outputs.iter().map(tensor).collect()
        })
        .collect())
}

/// For the report of a run that went on from a save.
#[cold]
pub(crate) fn resumed(before: u64, all: u64, unit: &str) -> String {
    if before == 0 { String::new() } else { format!("went on after {before} of {all} {unit}; the times are of the rest\n") }
}

/// What a split that stopped for lack of memory could be instead, as one sentence for the message of the error; nothing
/// if this module does not run such an input.
#[cold]
pub fn proposal(e: &SplitError, input: &Input, devices: &DeviceMapInput, settings: &PartitionSettings) -> Option<String> {
    if e.code != ErrorCode::InfeasibleMemory {
        return None;
    }
    let wish = Wish { inferences: 1, ..Wish::default() };
    let (form, total) = match input {
        Input::Problem { file, .. } if settings.mode == "exact" && settings.task == "infer" => {
            let (s, _) = crate::grid_schedule::plan(file, devices, settings.matcher.memory_share, settings.compute_format, &wish).ok()?;
            (s.form(), s.estimate.total)
        }
        _ => {
            let (s, _, _) = plan(input, devices, settings, &wish).ok()?;
            (s.form(), s.estimate.total)
        }
    };
    Some(format!("; computed one part after another ({form}) it would take an estimated {}: give --parts auto", seconds(total)))
}
