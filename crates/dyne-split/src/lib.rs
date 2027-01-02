//! Dyne's common form of splitting (issue #332, step 1).
//!
//! A **problem** is a graph of units of work and state ([`Vertex`]): a grid point, a joint, a neuron. An edge
//! `u -> v` says that `v`'s next step needs `u`'s value. The **devices at hand** are a graph of [`Device`]s and
//! [`Link`]s, from a microcontroller to a PC. A **split** ([`Split`]) puts every vertex on one device.
//!
//! [`evaluate`] computes what a split costs per step: compute time, memory, bytes on each link and energy.
//! [`check`] reports the hard constraints that a split breaks:
//! - a device's memory is exceeded;
//! - the step takes longer than the deadline;
//! - a device's power budget is exceeded;
//! - raw data leaves its owner's domain;
//! - two devices that must exchange values have no link.
//!
//! The constructors in [`build`] give the problem graphs of Dyne's solvers (a 1D chain, a 2D or 3D grid, a dense
//! neural-network layer) and the splits Dyne uses today.
//!
//! **Bit-exact results** (docs/2026-12-12-bit-exact-conditions.md) are a property of how each vertex is computed,
//! not of where. This crate keeps that apart: a split moves vertices between devices but never changes a vertex's
//! arithmetic. A solver whose step contains a layout-dependent reduction must not be described as one vertex per
//! block (condition B1 of that document).
//!
//! The cost model is deliberately simple and stated in [`evaluate`]; later steps of #332 can refine it.
//! [`instructions`] gives measured instructions per step of Dyne's 2D heat and wave solvers (counts, not time or
//! energy) for [`Vertex::ops`].
//! `no_std` with `alloc`, so a device can carry a plan too. The `std` feature (on by default) adds [`threads`],
//! the executor with one thread per device; build with `--no-default-features` for a microcontroller.
//!
//! Written by an AI assistant (Claude Code), 2026-12-13.
#![no_std]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

use alloc::vec;
use alloc::vec::Vec;

pub mod balance;
#[cfg(feature = "std")]
pub mod board;
#[cfg(feature = "std")]
pub mod board_files;
#[cfg(feature = "std")]
pub mod boards_sim;
pub mod blocks;
pub mod build;
pub mod builtin_run;
pub mod multirate_run;
pub mod central;
pub mod clock;
#[cfg(feature = "std")]
pub mod commands;
#[cfg(feature = "std")]
pub mod computers;
pub mod device_graph;
pub mod device_map;
pub mod pair_list;
pub mod coupling;
#[cfg(feature = "std")]
pub mod dense;
#[cfg(feature = "std")]
pub mod dense_stream;
pub mod dcg;
#[cfg(feature = "std")]
pub mod engine;
pub mod entries;
pub mod error;
pub mod exec;
#[cfg(feature = "std")]
pub mod fixed;
#[cfg(feature = "std")]
pub mod fixed_run;
#[cfg(feature = "std")]
pub mod formats;
#[cfg(feature = "std")]
pub mod motion;
#[cfg(feature = "std")]
pub mod part_boards;
#[cfg(feature = "std")]
pub mod peer;
#[cfg(feature = "std")]
pub mod poisson_boards;
#[cfg(feature = "std")]
pub mod part_module;
pub mod flow_run;
#[cfg(feature = "std")]
pub mod flow_turn;
#[cfg(feature = "std")]
pub mod global;
#[cfg(feature = "std")]
pub mod global_realtime;
#[cfg(feature = "std")]
pub mod heal;
#[cfg(feature = "std")]
pub mod heal_cmd;
#[cfg(feature = "std")]
pub mod heal_infer;
#[cfg(feature = "std")]
pub(crate) mod heal_rows;
#[cfg(feature = "std")]
pub mod heal_live;
#[cfg(feature = "std")]
pub mod heal_run;
#[cfg(feature = "std")]
pub mod heal_train;
pub mod instructions;
pub mod json;
#[cfg(feature = "std")]
pub mod keeper;
pub(crate) mod lattice;
pub mod lbm_blocks;
pub mod lbm_digest;
#[cfg(feature = "std")]
pub mod matching;
pub mod measures;
mod norm;
pub mod num;
#[cfg(feature = "std")]
pub mod numbers;
pub mod partition;
#[cfg(feature = "std")]
pub mod plan;
#[cfg(all(test, feature = "std"))]
mod planted;
#[cfg(feature = "std")]
pub mod traffic;
pub mod placement;
#[cfg(feature = "std")]
mod lanes;
#[cfg(feature = "std")]
mod products;
pub mod problem_file;
pub mod rational;
pub mod run_list;
pub mod realtime_run;
#[cfg(feature = "std")]
pub mod record;
#[cfg(feature = "std")]
pub mod replica;
pub mod resource;
pub mod sha256;
#[cfg(feature = "std")]
pub mod sn;
#[cfg(feature = "std")]
pub mod schedule;
#[cfg(feature = "std")]
pub mod saves;
#[cfg(feature = "std")]
pub mod grid_schedule;
#[cfg(feature = "std")]
pub mod grid_turns;
#[cfg(feature = "std")]
pub mod speed;
pub mod solver_choice;
pub mod solvers;
pub(crate) mod yaml;
pub mod structure;
#[cfg(feature = "std")]
pub mod suspend;
#[cfg(feature = "std")]
pub mod verify_rules;
pub mod template;
#[cfg(feature = "std")]
pub mod threads;
pub mod transport_run;
#[cfg(feature = "std")]
pub mod train;
#[cfg(feature = "std")]
pub mod train_traffic;
#[cfg(feature = "std")]
pub mod mlp_model;
#[cfg(feature = "std")]
pub mod netrun;
#[cfg(feature = "std")]
pub mod onnx_ops;
#[cfg(feature = "std")]
pub mod ops;
#[cfg(feature = "std")]
pub mod onnx_run;
#[cfg(feature = "std")]
pub mod opcoupling;
#[cfg(feature = "std")]
mod coupling_rows;
#[cfg(feature = "std")]
mod stored_rows;
#[cfg(feature = "std")]
pub mod optrain;
#[cfg(feature = "std")]
pub mod fallback;
#[cfg(feature = "onnxruntime")]
pub mod fallback_ort;
#[cfg(feature = "std")]
pub mod model_inputs;
#[cfg(feature = "std")]
pub mod opgrain;
#[cfg(feature = "std")]
pub mod operator_train;
#[cfg(feature = "std")]
pub mod opgraph;
#[cfg(feature = "std")]
pub mod oprun;
#[cfg(feature = "std")]
pub mod pipeline;

/// A unit of work and state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    /// Operations per step (for example floating-point operations).
    pub ops: f64,
    /// Bytes of state and constants the vertex keeps on its device.
    pub memory: u64,
    /// Bytes of the value it sends to other devices each step (sent once per receiving device, however many
    /// vertices there use it).
    pub out_bytes: u64,
    /// `Some(domain)` if the vertex holds raw data owned by `domain` (a sensor's readings). The vertex must then
    /// stay on a device of that domain, and its value must not be sent outside it.
    pub raw_owner: Option<u32>,
}

/// The problem: vertices, and for each vertex the vertices whose values it needs each step.
#[derive(Clone, Debug, Default)]
pub struct Problem {
    pub vertices: Vec<Vertex>,
    /// `inputs[v]`: the vertices whose values `v` needs each step, without repeats and without `v` itself.
    pub inputs: Vec<Vec<usize>>,
    /// Optional coupling strength of each input (issue #486; design record
    /// `docs/design/2026-12-22-coupling-time-scales-slow-exchange.md`): `couplings[v][k]` belongs to
    /// `inputs[v][k]`, for example `k Δt / h²` of the face between two heat cells. Empty when none is given, which is
    /// how every problem starts; set it with [`Problem::set_couplings`] once the graph is complete. In the default,
    /// bit-exact mode it changes nothing but this: an input of coupling exactly zero is not needed and is dropped.
    pub couplings: Vec<Vec<f64>>,
}

impl Problem {
    /// Adds a vertex and returns its index.
    pub fn add(&mut self, v: Vertex) -> usize {
        self.vertices.push(v);
        self.inputs.push(Vec::new());
        self.vertices.len() - 1
    }

    /// Records that `to` needs `from`'s value each step (repeats are ignored).
    pub fn need(&mut self, to: usize, from: usize) {
        if to != from && !self.inputs[to].contains(&from) {
            self.inputs[to].push(from);
        }
    }

    /// Gives every input the coupling `coupling(to, from)` and drops the inputs whose coupling is exactly zero (an
    /// insulating wall: the value is not read, so it need not be sent). Returns how many inputs were dropped.
    pub fn set_couplings(&mut self, coupling: impl Fn(usize, usize) -> f64) -> usize {
        let mut dropped = 0;
        let mut couplings = Vec::with_capacity(self.inputs.len());
        for (to, ins) in self.inputs.iter_mut().enumerate() {
            let mut kept = Vec::with_capacity(ins.len());
            let mut cs = Vec::with_capacity(ins.len());
            for &from in ins.iter() {
                let c = coupling(to, from);
                if c == 0.0 {
                    dropped += 1;
                } else {
                    kept.push(from);
                    cs.push(c);
                }
            }
            *ins = kept;
            couplings.push(cs);
        }
        self.couplings = couplings;
        dropped
    }

    /// The coupling of `inputs[to][k]`, if couplings were given.
    pub fn coupling(&self, to: usize, k: usize) -> Option<f64> {
        self.couplings.get(to).and_then(|c| c.get(k)).copied()
    }

    pub fn len(&self) -> usize {
        self.vertices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }
}

/// A device that can run vertices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Device {
    /// Operations per second it sustains.
    pub ops_per_s: f64,
    /// Bytes of memory available to vertices.
    pub memory: u64,
    /// Energy per operation, in joules.
    pub joules_per_op: f64,
    /// Average power it may spend, in watts (`None`: no budget, for example a PC on mains).
    pub power_w: Option<f64>,
    /// The owner domain it belongs to (whose raw data it may hold).
    pub domain: u32,
    /// A central computer (a PC or a server) rather than a device of the group.
    pub central: bool,
}

/// A direct link between two devices, used both ways.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub a: usize,
    pub b: usize,
    /// Bytes per second.
    pub bytes_per_s: f64,
    /// One-way latency in seconds.
    pub latency_s: f64,
    /// Probability that a message is lost and must be sent again (0 <= loss < 1).
    pub loss: f64,
    /// Energy per bit sent, in joules, charged to the sender.
    pub joules_per_bit: f64,
}

/// The compute at hand.
#[derive(Clone, Debug, Default)]
pub struct Devices {
    pub devices: Vec<Device>,
    pub links: Vec<Link>,
}

impl Devices {
    /// The link between `a` and `b`, if there is one.
    pub fn link(&self, a: usize, b: usize) -> Option<usize> {
        self.links.iter().position(|l| (l.a == a && l.b == b) || (l.a == b && l.b == a))
    }
}

/// A split: `device[v]` is the device that runs vertex `v`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Split {
    pub device: Vec<usize>,
}

/// What a split costs per step.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// Per device: operations, compute seconds, memory, bytes sent, bytes received, seconds spent receiving,
    /// joules (compute + sending).
    pub devices: Vec<DeviceCost>,
    /// `traffic[i]`: bytes per step from device `traffic[i].from` to `traffic[i].to` (only pairs that exchange).
    pub traffic: Vec<Traffic>,
    /// The step time: the slowest device's compute plus receive time.
    pub step_s: f64,
    /// Total bytes per step between devices.
    pub bytes: u64,
    /// Total joules per step.
    pub joules: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeviceCost {
    pub ops: f64,
    pub compute_s: f64,
    pub memory: u64,
    pub bytes_out: u64,
    pub bytes_in: u64,
    pub receive_s: f64,
    pub joules: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Traffic {
    pub from: usize,
    pub to: usize,
    pub bytes: u64,
}

/// A hard constraint that a split breaks.
#[derive(Clone, Debug, PartialEq)]
pub enum Violation {
    /// The split does not give every vertex a valid device.
    Malformed,
    /// `device` needs `need` bytes and has `have`.
    Memory { device: usize, need: u64, have: u64 },
    /// The step takes `step_s` seconds, longer than the deadline.
    Deadline { step_s: f64, deadline_s: f64 },
    /// `device` spends `watts` on average (its joules per step over the step time), above its budget.
    Power { device: usize, watts: f64, budget_w: f64 },
    /// Vertex `vertex` holds raw data of `owner` but is on a device of another domain.
    RawPlacement { vertex: usize, owner: u32, device: usize },
    /// Raw data of `owner` held by vertex `vertex` would be sent to `device`, outside the owner's domain.
    RawSent { vertex: usize, owner: u32, device: usize },
    /// Devices `a` and `b` must exchange values but have no link.
    NoLink { a: usize, b: usize },
}

impl core::fmt::Display for Violation {
    /// A readable reason (issue #399), for example "device 0 needs 412.0 KiB of memory and has 200.0 KiB".
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Violation::Malformed => write!(f, "the split does not give every vertex a valid device"),
            Violation::Memory { device, need, have } => write!(
                f,
                "device {device} needs {:.1} KiB of memory and has {:.1} KiB",
                need as f64 / 1024.0,
                have as f64 / 1024.0
            ),
            Violation::Deadline { step_s, deadline_s } => {
                write!(f, "a step takes {:.3} ms, longer than the deadline of {:.3} ms", step_s * 1e3, deadline_s * 1e3)
            }
            Violation::Power { device, watts, budget_w } => {
                write!(f, "device {device} spends {watts:.3} W on average, above its budget of {budget_w:.3} W")
            }
            Violation::RawPlacement { vertex, owner, device } => {
                write!(f, "vertex {vertex} holds raw data of owner {owner} but is on device {device}, outside that owner")
            }
            Violation::RawSent { vertex, owner, device } => {
                write!(f, "raw data of owner {owner} (vertex {vertex}) would be sent to device {device}, outside that owner")
            }
            Violation::NoLink { a, b } => write!(f, "devices {a} and {b} must exchange values but have no link"),
        }
    }
}

/// For each vertex, the distinct devices other than its own that need its value: `(vertex, device)` pairs in
/// increasing order of vertex, then device.
fn sends(problem: &Problem, split: &Split) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (to, ins) in problem.inputs.iter().enumerate() {
        for &from in ins {
            if split.device[from] != split.device[to] {
                out.push((from, split.device[to]));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn well_formed(problem: &Problem, devices: &Devices, split: &Split) -> bool {
    split.device.len() == problem.len() && split.device.iter().all(|&d| d < devices.devices.len())
}

/// The cost of a split per step.
///
/// Model (first version, issue #332):
/// - each device computes its vertices one after another: `compute_s = sum(ops) / ops_per_s`;
/// - a vertex's value is sent once to every other device that needs it (`out_bytes` each);
/// - a device receives its inputs over its links one after another, each costing `latency + bytes / bandwidth`,
///   divided by `1 - loss` for resending (the expected number of sends);
/// - the step time is the largest `compute_s + receive_s` over the devices (devices work in parallel; a step
///   waits for its inputs, as Dyne's devices do);
/// - energy per device is `ops * joules_per_op + bits sent * joules_per_bit / (1 - loss)`.
///
/// Pairs of devices without a link are left out of the receive time; [`check`] reports them.
///
/// Panics if the split is malformed (use [`check`] first when the split comes from outside).
pub fn evaluate(problem: &Problem, devices: &Devices, split: &Split) -> Report {
    evaluate_with(problem, devices, split, ReceiveModel::Sequential)
}

/// How a device's receive time adds up over its incoming links (issue #361).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ReceiveModel {
    /// The messages arrive strictly one after another: the receive time is the sum, over the incoming links, of
    /// `(latency + bytes / bytes_per_s) × resend`. The model of [`evaluate`].
    #[default]
    Sequential,
    /// The waits overlap and only the time on the shared radio adds up: the receive time is the largest
    /// `latency × resend` among the incoming links plus the sum of `bytes / bytes_per_s × resend`. A lower bound
    /// for one radio; which of the two models the boards follow is measured on the hardware day (issue #340,
    /// docs/research/2026-12-15-grid-split-on-the-boards.md).
    Overlapped,
}

/// [`evaluate`] with a chosen [`ReceiveModel`]. Everything but the receive time (and so the step time) is the same
/// in both models.
pub fn evaluate_with(problem: &Problem, devices: &Devices, split: &Split, receive: ReceiveModel) -> Report {
    assert!(well_formed(problem, devices, split), "malformed split");
    let nd = devices.devices.len();
    let mut cost = vec![DeviceCost::default(); nd];
    for (v, vx) in problem.vertices.iter().enumerate() {
        let c = &mut cost[split.device[v]];
        c.ops += vx.ops;
        c.memory += vx.memory;
    }
    // bytes per (from, to) device pair
    let mut pair = vec![0u64; nd * nd];
    for (v, d) in sends(problem, split) {
        pair[split.device[v] * nd + d] += problem.vertices[v].out_bytes;
    }
    let mut traffic = Vec::new();
    let mut bytes = 0;
    // Overlapped: per receiving device, the summed time on the radio and the longest wait
    let (mut airtime, mut wait) = (vec![0.0f64; nd], vec![0.0f64; nd]);
    for from in 0..nd {
        for to in 0..nd {
            let b = pair[from * nd + to];
            if b == 0 {
                continue;
            }
            traffic.push(Traffic { from, to, bytes: b });
            bytes += b;
            cost[from].bytes_out += b;
            cost[to].bytes_in += b;
            if let Some(li) = devices.link(from, to) {
                let l = &devices.links[li];
                let resend = 1.0 / (1.0 - l.loss);
                match receive {
                    ReceiveModel::Sequential => cost[to].receive_s += (l.latency_s + b as f64 / l.bytes_per_s) * resend,
                    ReceiveModel::Overlapped => {
                        airtime[to] += b as f64 / l.bytes_per_s * resend;
                        wait[to] = wait[to].max(l.latency_s * resend);
                    }
                }
                cost[from].joules += (b * 8) as f64 * l.joules_per_bit * resend;
            }
        }
    }
    if receive == ReceiveModel::Overlapped {
        for (d, c) in cost.iter_mut().enumerate() {
            c.receive_s = wait[d] + airtime[d];
        }
    }
    let mut step_s: f64 = 0.0;
    let mut joules = 0.0;
    for (d, c) in cost.iter_mut().enumerate() {
        let dev = &devices.devices[d];
        c.compute_s = c.ops / dev.ops_per_s;
        c.joules += c.ops * dev.joules_per_op;
        step_s = step_s.max(c.compute_s + c.receive_s);
        joules += c.joules;
    }
    Report { devices: cost, traffic, step_s, bytes, joules }
}

/// The hard constraints that a split breaks (empty if none), for a step deadline of `deadline_s` seconds.
///
/// Power: a device's joules per step divided by the step time (the device repeats its step at that rate) must not
/// exceed its budget.
pub fn check(problem: &Problem, devices: &Devices, split: &Split, deadline_s: f64) -> Vec<Violation> {
    if !well_formed(problem, devices, split) {
        return vec![Violation::Malformed];
    }
    let mut out = Vec::new();
    for (v, vx) in problem.vertices.iter().enumerate() {
        if let Some(owner) = vx.raw_owner {
            let d = split.device[v];
            if devices.devices[d].domain != owner {
                out.push(Violation::RawPlacement { vertex: v, owner, device: d });
            }
        }
    }
    for (v, d) in sends(problem, split) {
        if let Some(owner) = problem.vertices[v].raw_owner {
            if devices.devices[d].domain != owner {
                out.push(Violation::RawSent { vertex: v, owner, device: d });
            }
        }
    }
    let r = evaluate(problem, devices, split);
    for t in &r.traffic {
        if devices.link(t.from, t.to).is_none() {
            let (a, b) = if t.from < t.to { (t.from, t.to) } else { (t.to, t.from) };
            let v = Violation::NoLink { a, b };
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }
    for (d, c) in r.devices.iter().enumerate() {
        let have = devices.devices[d].memory;
        if c.memory > have {
            out.push(Violation::Memory { device: d, need: c.memory, have });
        }
    }
    if r.step_s > deadline_s {
        out.push(Violation::Deadline { step_s: r.step_s, deadline_s });
    }
    if r.step_s > 0.0 {
        for (d, c) in r.devices.iter().enumerate() {
            if let Some(budget_w) = devices.devices[d].power_w {
                let watts = c.joules / r.step_s;
                if watts > budget_w {
                    out.push(Violation::Power { device: d, watts, budget_w });
                }
            }
        }
    }
    out
}
