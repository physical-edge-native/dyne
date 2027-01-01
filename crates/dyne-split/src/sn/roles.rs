//! `--convert-mode inherit` for a vision-language-action model: its computation divided by roles, with its trained weights
//! kept (issue #561).
//!
//! `dyne partition model.onnx --ai-mode structure-native --convert-mode inherit --roles-file roles.txt --devices D -o out/`
//!
//! - **Encoders**: small models beside the cameras. An encoder computes everything that depends on its camera's picture
//!   alone. Its summary is what the rest of the model reads of it: the picture's tokens.
//! - **The global model**: everything that depends on several cameras, on the words or on the robot's state, but on nothing
//!   that changes from one denoising step to the next: the language model. Its correction is what the action computation reads
//!   of it: keys and values. Both are computed and sent once per picture and instruction.
//! - **The action computation**, on one device: everything that depends on the noisy actions or the time. It is repeated for
//!   every denoising step and sends nothing.
//!
//! Which number belongs where follows from the model's graph; the file only says what the inputs are ([`Roles::from_text`]):
//!
//! ```text
//! encoder front images 0 786432 on cam0     # name, input, first number, how many[, device]
//! action x_t                                # an input the action computation reads itself (one line says "on DEVICE")
//! action timestep
//! loop x_t v_t timestep 10                  # x_t += v_t * dt, 10 steps, the time from 1 down in steps of 1/10
//! ```
//!
//! The words and the state are not named: they go to the global model. Nothing of the model changes, so the result has the
//! original's bits. A global model that no device has room for is cut into as few consecutive pieces as fit, on devices that a
//! wired network joins, where the fewest bytes cross (`pieces_of`); each piece is computed once, one after the other. Then
//! the condition that every model is on one device is recorded as not met. The small models do not talk to each other, and the plan records that condition as not met.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::prelude::v1::*;
use std::{format, vec};

use crate::commands::{RunReport, RunSettings};
use crate::coupling::{CouplingGraph, Field, Reach, SharedWeights, Unit};
use crate::device_map::DeviceMapInput;
use crate::error::{SplitError, SplitResult};
use crate::json::Value;
use crate::numbers::Numbers;
use crate::onnx_run::{Dtype, Tensor};
use crate::opgraph::{Kind, OpGraph, ValueId};
use crate::matching::Supply;
use crate::plan::{GlobalPiece, PartitionPlan, PerInference, Provenance, Traffic, J};
use crate::rational::Rational;
use crate::run_list::RunList;
use crate::sha256::sha256_hex;
use crate::sn::inherit::{self, Facts, FILE, TOLERANCE};
use crate::sn::mailbox::{Mailboxes, Way, Which};
use crate::sn::rows::Sent;
use crate::sn::{neighbors, tokens, PlanKind};

/// The declaration, kept in the output directory.
pub const ROLES: &str = "roles.txt";

/// The picture of one camera: a stretch of an input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoder {
    pub name: String,
    pub input: String,
    pub first: usize,
    pub count: usize,
}

/// How the model is used again and again on its own result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loop {
    /// The input that a step changes, the output that says how fast, and the input with the time.
    pub x: String,
    pub v: String,
    pub time: String,
    pub steps: usize,
}

/// What a roles file says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Roles {
    pub encoders: Vec<Encoder>,
    /// The inputs the action computation reads itself.
    pub action: Vec<String>,
    pub repeat: Option<Loop>,
    /// The device of every encoder and, last, of the action computation, where the file names it.
    pub devices: Vec<Option<String>>,
}

impl Roles {
    /// Reads a declaration ([module description](self)). `E_BAD_INPUT` names the line that is wrong.
    pub fn from_text(text: &str) -> SplitResult<Roles> {
        let mut r = Roles::default();
        let mut action_on = None;
        for (k, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let wrong = |why: &str| SplitError::bad_input(format!("roles: line {}", k + 1), why);
            let mut words: Vec<&str> = line.split_whitespace().collect();
            let on = match words.as_slice() {
                [.., "on", device] => Some(device.to_string()),
                _ => None,
            };
            if on.is_some() {
                words.truncate(words.len() - 2);
            }
            let number = |w: &str| w.parse::<usize>().ok().filter(|&n| n <= 1 << 40).ok_or_else(|| wrong("a whole number is expected"));
            match words.as_slice() {
                ["encoder", name, input, first, count] => {
                    if r.encoders.iter().any(|e| e.name == *name) {
                        return Err(wrong("the name is taken"));
                    }
                    r.encoders.push(Encoder { name: name.to_string(), input: input.to_string(), first: number(first)?, count: number(count)? });
                    r.devices.push(on);
                }
                ["action", input] => {
                    r.action.push(input.to_string());
                    if on.is_some() && action_on.is_some() && on != action_on {
                        return Err(wrong("the action computation is on one device"));
                    }
                    action_on = action_on.or(on);
                }
                ["loop", x, v, time, steps] if on.is_none() && r.repeat.is_none() => {
                    r.repeat = Some(Loop { x: x.to_string(), v: v.to_string(), time: time.to_string(), steps: number(steps).ok().filter(|n| (1..=10_000).contains(n)).ok_or_else(|| wrong("the steps are from 1 to 10000"))? });
                }
                _ => return Err(wrong("a line is `encoder <name> <input> <first> <count> [on <device>]`, `action <input> [on <device>]` or, once, `loop <x> <v> <time> <steps>`")),
            }
        }
        if r.encoders.is_empty() || r.action.is_empty() {
            return Err(SplitError::bad_input("roles", "at least one encoder and one input of the action computation are needed"));
        }
        r.devices.push(action_on);
        if r.devices.iter().any(Option::is_some) && r.devices.iter().any(Option::is_none) {
            return Err(SplitError::bad_input("roles", "a device is named for every encoder and for the action computation, or for none"));
        }
        Ok(r)
    }

    fn roles(&self) -> usize {
        self.encoders.len() + 1
    }
}

/// What a number depends on: nothing given, one encoder's picture, more than that, or something that changes with every
/// denoising step.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Label(u16);
const NOTHING: Label = Label(u16::MAX);
const SEVERAL: Label = Label(u16::MAX - 1);
const STEP: Label = Label(u16::MAX - 2);

impl Label {
    fn with(self, other: Label) -> Label {
        match (self, other) {
            (NOTHING, l) | (l, NOTHING) => l,
            (STEP, _) | (_, STEP) => STEP,
            (a, b) if a == b => a,
            _ => SEVERAL,
        }
    }
}

/// The model with its numbers assigned to roles: encoder `k`, the action computation (`encoders`), the global model
/// (`encoders + 1`, and the numbers after it for the further pieces of a global model that is cut).
struct Divided {
    graph: OpGraph,
    roles: Roles,
    pieces: usize,
    /// Per value that is given or computed; empty for the others.
    role: Vec<RunList<u8>>,
    /// Per worker: what it computes. Its inputs are the model's that it reads and the values it receives; its outputs are what
    /// the others read of it (of the action computation: the model's outputs).
    own: Vec<OpGraph>,
    /// `bytes[a * workers + b]`: what worker `a` sends worker `b` in one inference, each number once.
    bytes: Vec<u64>,
    files: Vec<(String, String)>,
}

impl Divided {
    fn new(model: &Path, roles: Roles) -> SplitResult<Divided> {
        let mut g = OpGraph::from_onnx_file(model, &[])?;
        if roles.encoders.len() > 200 {
            return Err(SplitError::bad_input("roles", "at most 200 encoders"));
        }
        let find = |list: &[ValueId], name: &str, what: &str| {
            list.iter().copied().find(|&v| g.values[v].name == name).ok_or_else(|| SplitError::bad_input("roles", format!("the model has no {what} {name:?}; it has {:?}", list.iter().map(|&v| &g.values[v].name).collect::<Vec<_>>())))
        };
        // of an input for every number, of a node for all it computes
        let mut label: Vec<Vec<Label>> = vec![Vec::new(); g.values.len()];
        for &v in &g.inputs {
            label[v] = vec![SEVERAL; g.values[v].len()];
        }
        for (k, e) in roles.encoders.iter().enumerate() {
            let v = find(&g.inputs, &e.input, "input")?;
            let of = e.first.checked_add(e.count).and_then(|end| label[v].get_mut(e.first..end)).filter(|s| !s.is_empty() && s.iter().all(|&l| l == SEVERAL));
            of.ok_or_else(|| SplitError::bad_input("roles", format!("encoder {:?}: numbers {} to before {} of {:?}, which has {} and gives none to two encoders", e.name, e.first, e.first.saturating_add(e.count), e.input, g.values[v].len())))?.fill(Label(k as u16));
        }
        for name in &roles.action {
            label[find(&g.inputs, name, "input")?].fill(STEP);
        }
        if let Some(l) = &roles.repeat {
            let (x, v, _) = (find(&g.inputs, &l.x, "input")?, find(&g.outputs, &l.v, "output")?, find(&g.inputs, &l.time, "input")?);
            if g.values[x].len() != g.values[v].len() || ![&l.x, &l.time].iter().all(|n| roles.action.contains(n)) {
                return Err(SplitError::bad_input("roles", "loop: the two tensors have the same count of numbers, and the input and the time are inputs of the action computation"));
            }
        }
        for k in 0..g.nodes.len() {
            let out = g.nodes[k].out;
            match label_of(&g, &label, k) {
                NOTHING => {
                    // stored numbers only: computed once, here
                    let data = crate::oprun::fold(&g, k)?;
                    g.values[out].kind = Kind::Const { data: data.into(), param: false };
                }
                l => label[out] = vec![l],
            }
        }
        let (action, global) = (roles.encoders.len() as u8, roles.encoders.len() as u8 + 1);
        let role: Vec<RunList<u8>> = label
            .iter()
            .enumerate()
            .map(|(v, l)| {
                let many = if matches!(g.values[v].kind, Kind::Node(_)) { g.values[v].len() } else { 1 };
                let mut r = RunList::new();
                l.iter().for_each(|&l| r.push(match l { STEP => action, SEVERAL | NOTHING => global, Label(k) => k as u8 }, many));
                r
            })
            .collect();
        let nodes = std::mem::take(&mut g.nodes);
        let nodes = nodes.into_iter().filter(|n| matches!(g.values[n.out].kind, Kind::Node(_))).collect();
        crate::sn::attention::only_needed(&mut g, nodes);
        if let Some(e) = roles.encoders.iter().enumerate().find(|(k, _)| !g.nodes.iter().any(|n| role[n.out].get(0) == Some(&(*k as u8)))).map(|e| e.1) {
            return Err(SplitError::mode_unsupported("--roles-file", format!("nothing is computed from the picture of encoder {:?} alone: the model takes the pictures together from the start", e.name)));
        }
        if g.outputs.iter().any(|&v| (0..g.values[v].len()).any(|e| { let (r, e) = g.root(v, e); role[r].get(e) != Some(&action) })) {
            return Err(SplitError::mode_unsupported("--roles-file", "an output of the model is not of the action computation"));
        }
        let (own, bytes) = apart(&g, &role, roles.encoders.len(), 1);
        if let Some(e) = roles.encoders.iter().enumerate().find(|(k, _)| bytes[k * (roles.encoders.len() + 2) + usize::from(action)] > 0).map(|e| e.1) {
            return Err(SplitError::mode_unsupported("--roles-file", format!("the action computation reads the tokens of encoder {:?} directly, not through the global model", e.name)));
        }
        Ok(Divided { files: tokens::hashes(model)?, graph: g, roles, pieces: 1, role, own, bytes })
    }

    fn workers(&self) -> usize {
        self.roles.roles() + self.pieces
    }

    /// The nodes of the global model in their order, as numbers of nodes of the graph.
    fn global_nodes(&self) -> Vec<usize> {
        let global = self.roles.roles() as u8;
        (0..self.graph.nodes.len()).filter(|&k| self.role[self.graph.nodes[k].out].get(0).is_some_and(|&r| r >= global)).collect()
    }

    /// The same with the global model cut before the nodes `cuts` (places in [`Divided::global_nodes`], rising).
    fn cut(mut self, cuts: &[usize]) -> Divided {
        let first = self.roles.roles();
        for (place, k) in self.global_nodes().into_iter().enumerate() {
            let piece = cuts.iter().filter(|&&c| c <= place).count();
            let out = self.graph.nodes[k].out;
            let mut role = RunList::new();
            role.push((first + piece) as u8, self.graph.values[out].len());
            self.role[out] = role;
        }
        self.pieces = cuts.len() + 1;
        (self.own, self.bytes) = apart(&self.graph, &self.role, self.roles.encoders.len(), self.pieces);
        self
    }

    /// What worker `from` sends to worker `to` in one inference.
    fn sends(&self, from: usize, to: usize) -> u64 {
        self.bytes[from * self.workers() + to]
    }

    /// Runs the workers: the encoders and the global model once, piece after piece, and the action computation for every step.
    /// Every worker computes its own graph from what it is given and what it received. `in_memory`: the weights of one
    /// worker at a time are in memory while it computes, not read from the file. `took` gets each worker and the seconds of one
    /// computation of its graph.
    fn run(&self, inputs: &[Tensor], in_memory: bool, took: &mut dyn FnMut(usize, f64)) -> SplitResult<Vec<Tensor>> {
        self.run_late(inputs, in_memory, took, None)
    }

    /// Per computed value that a worker gives to others: the worker.
    fn makers(&self) -> BTreeMap<ValueId, usize> {
        (0..self.workers()).flat_map(|r| self.own[r].outputs.iter().map(move |&v| (v, r))).collect()
    }

    /// [`Divided::run`] in which, with `late`, the global model and the action computation go on with the newest messages that have
    /// arrived ([`crate::sn::mailbox`]). The workers are numbered as here. The summaries are the first exchange of a use, then
    /// come the pieces of the global model one after the other, and last the corrections, which are sent once for all
    /// denoising steps.
    fn run_late(&self, inputs: &[Tensor], in_memory: bool, took: &mut dyn FnMut(usize, f64), late: Option<&Mailboxes<f64>>) -> SplitResult<Vec<Tensor>> {
        let mut known: BTreeMap<ValueId, Tensor> = self.graph.inputs.iter().copied().zip(inputs.iter().cloned()).collect();
        let mut loaded: Option<(usize, OpGraph)> = None;
        let mut compute = |r: usize, known: &BTreeMap<ValueId, Tensor>, mine: &BTreeMap<ValueId, Tensor>| {
            if in_memory && loaded.as_ref().is_none_or(|l| l.0 != r) {
                // (the last worker's go first)
                loaded = None;
                loaded = Some((r, with_weights(&self.own[r])?));
            }
            let g = loaded.as_ref().map_or(&self.own[r], |l| &l.1);
            let given: Vec<Tensor> = g.inputs.iter().map(|v| mine.get(v).unwrap_or_else(|| &known[v]).clone()).collect();
            let start = std::time::Instant::now();
            let out = crate::oprun::infer(g, &given);
            took(r, start.elapsed().as_secs_f64());
            out
        };
        let action = self.roles.encoders.len();
        let makers = if late.is_some() { self.makers() } else { BTreeMap::new() };
        // what worker `r` has of the values that others made
        let received = |r: usize, known: &BTreeMap<ValueId, Tensor>| -> BTreeMap<ValueId, Tensor> {
            let Some(m) = late else { return BTreeMap::new() };
            let exchange = if r == action { self.pieces as u64 + 1 } else { (r.saturating_sub(action)).max(1) as u64 };
            let mut out = BTreeMap::new();
            for (number, v) in self.own[r].inputs.iter().enumerate() {
                if let Some(&from) = makers.get(v).filter(|&&from| from != r) {
                    let t = &known[v];
                    out.insert(*v, Tensor { data: m.exchange(from, r, Which { number: number as u32, exchange }, t.data.clone()), ..t.clone() });
                }
            }
            out
        };
        for r in (0..self.workers()).filter(|&r| r != action) {
            let out = compute(r, &known, &received(r, &known))?;
            known.extend(self.own[r].outputs.iter().copied().zip(out));
        }
        let mine = received(action, &known);
        let mut given = inputs.to_vec();
        let mut outputs = Vec::new();
        self.each_step(&mut given, &mut |_, given| {
            known.extend(self.graph.inputs.iter().copied().zip(given.iter().cloned()));
            outputs = compute(action, &known, &mine)?;
            Ok(outputs.clone())
        })?;
        if let Some(l) = &self.roles.repeat {
            outputs.push(given[self.input(&l.x)].clone());
        }
        Ok(outputs)
    }

    /// The original on one device: every step computes everything.
    fn original(&self, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        let mut given = inputs.to_vec();
        let mut outputs = Vec::new();
        self.each_step(&mut given, &mut |_, given| {
            outputs = crate::oprun::infer(&self.graph, given)?;
            Ok(outputs.clone())
        })?;
        if let Some(l) = &self.roles.repeat {
            outputs.push(given[self.input(&l.x)].clone());
        }
        Ok(outputs)
    }

    fn input(&self, name: &str) -> usize {
        self.graph.inputs.iter().position(|&v| self.graph.values[v].name == name).expect("checked when the roles were read")
    }

    /// Calls `step` once, or for every step of the loop, whose arithmetic it does: `x += v * dt` in the model's format.
    fn each_step(&self, given: &mut [Tensor], step: &mut dyn FnMut(usize, &[Tensor]) -> SplitResult<Vec<Tensor>>) -> SplitResult<()> {
        let Some(l) = &self.roles.repeat else { return step(0, given).map(|_| ()) };
        let f = self.graph.format;
        let (x, time) = (self.input(&l.x), self.input(&l.time));
        let v = self.graph.outputs.iter().position(|&v| self.graph.values[v].name == l.v).expect("checked when the roles were read");
        let dt = f.round(-1.0 / l.steps as f64);
        for k in 0..l.steps {
            given[time].data.fill(f.round(1.0 + k as f64 * dt));
            let out = step(k, given)?;
            given[x].data.iter_mut().zip(&out[v].data).for_each(|(x, v)| *x = f.round(*x + f.round(v * dt)));
        }
        Ok(())
    }

    /// Inputs drawn from a seed; whole numbers and masks are 1.
    fn drawn(&self, seed: u64) -> SplitResult<Vec<Tensor>> {
        let mut rng = crate::sn::data::Rng(seed);
        let dtype = if self.graph.format.bytes() == 8 { Dtype::F64 } else { Dtype::F32 };
        self.graph.inputs.iter().map(|&v| {
            let value = &self.graph.values[v];
            let data = (0..value.len()).map(|_| if value.int { 1.0 } else { f64::from(rng.symmetric() as f32) }).collect();
            Tensor::new(if value.int { Dtype::I64 } else { dtype }, value.dims.clone(), data).map_err(Into::into)
        }).collect()
    }
}

/// `g` with the stored numbers its nodes read in memory.
fn with_weights(g: &OpGraph) -> SplitResult<OpGraph> {
    let mut read: BTreeSet<ValueId> = BTreeSet::new();
    for v in g.nodes.iter().flat_map(|n| n.op.operands()) {
        match &g.values[v].kind {
            Kind::View(of) => read.extend(of.roots()),
            _ => { read.insert(v); }
        }
    }
    let mut out = g.clone();
    for v in read {
        if let Kind::Const { data, .. } = &mut out.values[v].kind {
            if data.held().is_none() {
                *data = if g.format.bytes() == 4 { Numbers::Narrow(data.narrow()?.into_owned()) } else { data.to_vec()?.into() };
            }
        }
    }
    Ok(out)
}

/// The graph of every worker and the bytes from worker to worker: `encoders`, the action computation, and `pieces` of the
/// global model.
fn apart(g: &OpGraph, role: &[RunList<u8>], encoders: usize, pieces: usize) -> (Vec<OpGraph>, Vec<u64>) {
    let workers = encoders + 1 + pieces;
    let of = |v: ValueId| match g.values[v].kind { Kind::Node(_) => role[v].get(0).map(|&r| usize::from(r)), _ => None };
    // per worker: the given and the received values it reads, and of the received ones which numbers
    let mut reads: Vec<BTreeMap<ValueId, Vec<bool>>> = vec![BTreeMap::new(); workers];
    for n in &g.nodes {
        let r = of(n.out).expect("a computed value has a role");
        for v in n.op.operands() {
            let mut roots: Vec<ValueId> = match &g.values[v].kind { Kind::View(of) => of.roots().collect(), _ => vec![v] };
            roots.sort_unstable();
            roots.dedup();
            roots.retain(|&q| matches!(g.values[q].kind, Kind::Input) || of(q).is_some_and(|q| q != r));
            for &q in &roots {
                reads[r].entry(q).or_insert_with(|| vec![false; g.values[q].len()]);
            }
            if roots.iter().any(|&q| of(q).is_some()) {
                for e in 0..g.values[v].len() {
                    let (q, e) = g.root(v, e);
                    if let Some(read) = reads[r].get_mut(&q) {
                        read[e] = true;
                    }
                }
            }
        }
    }
    let mut bytes = vec![0; workers * workers];
    let mut read_by_others: BTreeSet<ValueId> = BTreeSet::new();
    for (r, list) in reads.iter().enumerate() {
        for (&v, read) in list {
            if let Some(from) = of(v) {
                read_by_others.insert(v);
                bytes[from * workers + r] += read.iter().filter(|&&x| x).count() as u64 * if g.values[v].int { 8 } else { g.format.bytes() };
            }
        }
    }
    let own = (0..workers).map(|r| {
        let mut own = g.clone();
        let nodes = std::mem::take(&mut own.nodes).into_iter().filter(|n| of(n.out) == Some(r)).collect();
        own.inputs = reads[r].keys().copied().collect();
        for &v in &own.inputs {
            own.values[v].kind = Kind::Input;
        }
        // the action computation gives the model's outputs, the others what is read of them
        if r != encoders {
            own.outputs = read_by_others.iter().copied().filter(|&v| of(v) == Some(r)).collect();
        }
        crate::sn::attention::only_needed(&mut own, nodes);
        own
    }).collect();
    (own, bytes)
}

/// What the numbers node `k` computes depend on, taken as a whole: a node that reads the tokens of two cameras side by side is
/// not taken apart, so an encoder ends where its tokens join the others.
fn label_of(g: &OpGraph, label: &[Vec<Label>], k: usize) -> Label {
    let mut all = NOTHING;
    for v in g.nodes[k].op.operands() {
        let mut roots: Vec<ValueId> = match &g.values[v].kind { Kind::View(of) => of.roots().collect(), _ => vec![v] };
        roots.sort_unstable();
        roots.dedup();
        let mut given = false;
        for r in roots {
            match g.values[r].kind {
                Kind::Input => given = true,
                Kind::Const { .. } => {}
                _ => all = all.with(label[r].first().copied().unwrap_or(NOTHING)),
            }
        }
        if given {
            // an input can be of several cameras: the numbers that are read
            for e in 0..g.values[v].len() {
                let (r, e) = g.root(v, e);
                if matches!(g.values[r].kind, Kind::Input) {
                    all = all.with(label[r][e]);
                }
            }
        }
    }
    all
}

/// The settings of [`convert_file`].
#[derive(Clone, Debug)]
pub struct Settings {
    pub rate_hz: Rational,
    pub matcher: crate::matching::Settings,
}

struct Converted {
    plan: PartitionPlan,
    kind: PlanKind,
    divided: Divided,
    coupling: CouplingGraph,
    artifacts: Vec<(String, String)>,
    resource_yaml: String,
}

/// What a role takes: operations of one inference with all its steps, and the most bytes it holds at one time without the
/// weights.
fn work_of_role(d: &Divided, role: u8) -> (u64, u64) {
    let g = &d.graph;
    let steps = if usize::from(role) == d.roles.encoders.len() { d.roles.repeat.as_ref().map_or(1, |l| l.steps as u64) } else { 1 };
    let is_of = |v: ValueId| d.role[v].get(0) == Some(&role);
    let mut operations = 0;
    for (k, node) in g.nodes.iter().enumerate().filter(|(_, n)| is_of(n.out)) {
        // the middle number stands for all: only a convolution's window at the edge of a picture takes less
        let n = g.values[node.out].len();
        operations += steps * n as u64 * crate::oprun::cost(g, k, n / 2).0;
    }
    // an input counts where it is read
    let computed = |v: ValueId| matches!(g.values[v].kind, Kind::Node(_)) && is_of(v);
    (operations, crate::sn::attention::most_held(g, &|v, reader| reader.map_or_else(|| computed(v), |k| is_of(g.nodes[k].out))))
}

/// The bytes of the stored numbers, by the roles that read them.
fn weights_of_roles(d: &Divided) -> BTreeMap<Vec<u8>, u64> {
    let g = &d.graph;
    let mut read: Vec<BTreeSet<u8>> = vec![BTreeSet::new(); g.values.len()];
    for n in &g.nodes {
        let Some(&role) = d.role[n.out].get(0) else { continue };
        for v in n.op.operands() {
            match &g.values[v].kind {
                Kind::View(of) => of.roots().for_each(|r| { read[r].insert(role); }),
                _ => { read[v].insert(role); }
            }
        }
    }
    let mut out = BTreeMap::new();
    for (value, roles) in g.values.iter().zip(read) {
        if let (Kind::Const { data, .. }, false) = (&value.kind, roles.is_empty()) {
            *out.entry(roles.into_iter().collect()).or_default() += data.len() as u64 * g.format.bytes();
        }
    }
    out
}

/// What a piece of the global model takes on its device: its weights and the most it holds at one time.
fn memory_of_global(d: &Divided, role: u8) -> u64 {
    work_of_role(d, role).1 + weights_of_roles(d).iter().filter(|(r, _)| r.contains(&role)).map(|(_, b)| b).sum::<u64>()
}

fn path(supply: &Supply, a: usize, b: usize) -> SplitResult<crate::matching::SupplyPath> {
    if a == b {
        return Ok(crate::matching::SupplyPath { devices: vec![a], networks: Vec::new() });
    }
    supply.paths[a][b].clone().ok_or_else(|| SplitError::global_without_coarse("places"))
}

/// The most places at which a cut of the global model is looked for: those that the fewest bytes cross.
const CUTS: usize = 200;

/// Where the global model runs when it has no room beside the small model nearest to all: the places of the cuts
/// ([`Divided::cut`]) and the device of every piece. The devices are taken from those that reach every small model, the one
/// with the most room first, and wired networks join them. As few as possible; then the fewest bytes from piece to
/// piece; then the smallest largest piece; then the earliest cuts. Where the device map names devices for the global model,
/// only those are used. `E_INFEASIBLE_MEMORY` if all of them together are too small.
fn pieces_of(d: &Divided, supply: &Supply, small: &[usize], room: &dyn Fn(usize) -> u64) -> SplitResult<(Vec<usize>, Vec<usize>)> {
    let named = |x: usize| if supply.global_model.is_empty() { supply.devices[x].parts } else { supply.global_model.contains(&supply.devices[x].id) };
    let mut devices: Vec<usize> = (0..supply.devices.len()).filter(|&x| supply.devices[x].alive && named(x) && small.iter().all(|&p| p == x || supply.paths[p][x].is_some())).collect();
    devices.sort_by_key(|&x| (core::cmp::Reverse(room(x)), core::cmp::Reverse(supply.devices[x].flops), x));
    let wired = |a: usize, b: usize| supply.paths[a][b].as_ref().is_some_and(|p| p.networks.iter().all(|&n| !supply.networks[n].wireless));
    // groups that wired networks join, each begun with another device
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for &first in &devices {
        let mut chain = vec![first];
        for &x in &devices {
            if x != first && chain.iter().all(|&c| wired(c, x)) {
                chain.push(x);
            }
        }
        if !chains.iter().any(|c| c.len() == chain.len() && chain.iter().all(|x| c.contains(x))) {
            chains.push(chain);
        }
    }
    let line = Line::new(d);
    let places = line.places();
    // per group, `best[j]`: the cheapest way for the pieces so far to end before place `j`
    type Best = Option<((u64, u64), Vec<usize>)>;
    let mut best: Vec<Vec<Best>> = vec![Vec::new(); chains.len()];
    for k in 0..chains.iter().map(Vec::len).max().unwrap_or(0) {
        for (chain, best) in chains.iter().zip(&mut best).filter(|(c, _)| k < c.len()) {
            let space = room(chain[k]);
            *best = (0..places.len()).map(|j| {
                let from: Vec<(usize, (u64, u64), Vec<usize>)> = if k == 0 {
                    vec![(0, (0, 0), Vec::new())]
                } else {
                    (0..j).filter_map(|i| best[i].as_ref().map(|(cost, cuts)| (places[i], (cost.0 + line.crossing[places[i]], cost.1), [&cuts[..], &[places[i]]].concat()))).collect()
                };
                from.into_iter().filter_map(|(a, cost, cuts)| {
                    let memory = line.memory(a, places[j]);
                    (memory <= space).then(|| ((cost.0, cost.1.max(memory)), cuts))
                }).min()
            }).collect();
        }
        let done = chains.iter().zip(&best).filter(|(c, _)| k < c.len()).filter_map(|(c, b)| b.last().cloned().flatten().map(|b| (b, c)));
        if let Some(((_, cuts), chain)) = done.min_by(|a, b| a.0.cmp(&b.0)) {
            return Ok((cuts, chain[..=k].to_vec()));
        }
    }
    let together = |c: &Vec<usize>| c.iter().map(|&x| room(x)).sum::<u64>();
    Err(SplitError::infeasible_memory(line.memory(0, line.nodes.len()), chains.iter().map(together).max().unwrap_or(0)))
}

/// The global model as a line of nodes, for the choice of its cuts.
struct Line {
    /// Per node: its result, and the given or computed values and the stored numbers it reads.
    nodes: Vec<(ValueId, Vec<ValueId>, Vec<ValueId>)>,
    bytes: Vec<u64>,
    /// `crossing[c]`: the bytes of the results made before place `c` and read from there on.
    crossing: Vec<u64>,
    /// Per node: the place of the last node, of any role, that reads its result: until then its device keeps it.
    until: Vec<usize>,
}

impl Line {
    fn new(d: &Divided) -> Line {
        let g = &d.graph;
        let of_node = |k: usize| {
            let mut roots: BTreeSet<ValueId> = BTreeSet::new();
            for v in g.nodes[k].op.operands() {
                match &g.values[v].kind {
                    Kind::View(of) => roots.extend(of.roots()),
                    _ => { roots.insert(v); }
                }
            }
            let (stored, other) = roots.into_iter().partition(|&r| matches!(g.values[r].kind, Kind::Const { .. }));
            (g.nodes[k].out, other, stored)
        };
        let global = d.global_nodes();
        let nodes: Vec<(ValueId, Vec<ValueId>, Vec<ValueId>)> = global.iter().map(|&k| of_node(k)).collect();
        let mut place_of: BTreeMap<ValueId, usize> = nodes.iter().enumerate().map(|(k, n)| (n.0, k)).collect();
        for k in 0..g.nodes.len() {
            let place = global.partition_point(|&x| x <= k).saturating_sub(1);
            for v in of_node(k).1 {
                if let Some(until) = place_of.get_mut(&v) {
                    *until = place.max(*until);
                }
            }
        }
        let until = nodes.iter().map(|n| place_of[&n.0]).collect();
        let bytes = g.values.iter().map(|v| v.len() as u64 * if v.int { 8 } else { g.format.bytes() }).collect::<Vec<u64>>();
        let mut last = BTreeMap::new();
        nodes.iter().enumerate().for_each(|(k, n)| n.1.iter().for_each(|&v| { last.insert(v, k); }));
        let mut change = vec![0i64; nodes.len() + 2];
        for (k, n) in nodes.iter().enumerate() {
            if let Some(&end) = last.get(&n.0) {
                change[k + 1] += bytes[n.0] as i64;
                change[end + 1] -= bytes[n.0] as i64;
            }
        }
        let crossing = change.iter().scan(0i64, |sum, c| { *sum += c; Some(*sum as u64) }).take(nodes.len() + 1).collect();
        Line { nodes, bytes, crossing, until }
    }

    /// The places where a piece may end, rising; the last one is the end.
    fn places(&self) -> Vec<usize> {
        let mut inner: Vec<usize> = (1..self.nodes.len()).collect();
        inner.sort_by_key(|&c| (self.crossing[c], c));
        inner.truncate(CUTS);
        inner.push(self.nodes.len());
        inner.sort_unstable();
        inner
    }

    /// What the nodes `a..b` take on a device, counted as [`memory_of_global`] counts it.
    fn memory(&self, a: usize, b: usize) -> u64 {
        let mut stored = BTreeSet::new();
        // from where to where a value is held: from its node to its last reader, or from its first to its last reader here
        let mut held: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new();
        for (k, (out, read, numbers)) in self.nodes.iter().enumerate().take(b).skip(a) {
            stored.extend(numbers.iter().copied());
            for &v in read {
                let span = held.entry(v).or_insert((k, k));
                span.1 = k.max(span.1);
            }
            held.insert(*out, (k, self.until[k].min(b - 1)));
        }
        let mut change = vec![0i64; b - a + 1];
        for (v, (from, to)) in held {
            change[from - a] += self.bytes[v] as i64;
            change[to - a + 1] -= self.bytes[v] as i64;
        }
        let most = change.iter().scan(0i64, |sum, c| { *sum += c; Some(*sum) }).max().unwrap_or(0);
        most as u64 + stored.iter().map(|&v| self.bytes[v]).sum::<u64>()
    }
}

/// What an inference sends in the plan's classes, in bytes per second at `rate_hz` of them: summaries from an encoder to a piece of the
/// global model, corrections from a piece to the action computation, and as `interface` what the pieces send each other. For
/// a global model that is not on the device of [`inherit::fill`].
fn traffic_of(d: &Divided, plan: &Traffic, supply: &Supply, device_of_worker: &[usize], rate_hz: Rational) -> SplitResult<Traffic> {
    let wide = || SplitError::plan_invalid("REQ-TRAF-1", "traffic", "a figure leaves exact 128-bit fractions");
    let mut out = plan.clone();
    for row in out.networks.iter_mut().map(|x| &mut x.1).chain([&mut out.total]) {
        (row.interface, row.summary) = (Rational::ZERO, Rational::ZERO);
    }
    let mut each = PerInference { interface: 0, summary: 0, correction: 0 };
    let action = d.roles.encoders.len();
    for from in 0..d.workers() {
        for to in 0..d.workers() {
            let (bytes, a, b) = (d.sends(from, to), device_of_worker[from], device_of_worker[to]);
            if bytes == 0 || a == b {
                continue;
            }
            let inner = from > action && to > action;
            *(if inner { &mut each.interface } else if to > action { &mut each.summary } else { &mut each.correction }) += bytes;
            let per_second = Rational::from_int(bytes).checked_mul(rate_hz).ok_or_else(wide)?;
            let way = path(supply, a, b)?;
            for row in way.networks.into_iter().map(Some).chain([None]) {
                let row = match row { Some(n) => &mut out.networks[n].1, None => &mut out.total };
                let of = if inner { &mut row.interface } else { &mut row.summary };
                *of = of.checked_add(per_second).ok_or_else(wide)?;
            }
        }
    }
    out.per_inference = Some(each);
    Ok(out)
}

fn graph_of(d: &Divided, rate_hz: Rational) -> SplitResult<CouplingGraph> {
    let n = d.roles.roles();
    let mut field = Field::new(0, Reach::Finite { hops: 1 });
    field.label = "roles".to_string();
    let units = (0..n)
        .map(|i| {
            let (compute, memory) = work_of_role(d, i as u8);
            Unit::new(i as u64, 0, compute, memory, rate_hz)
        })
        .collect();
    // the global model is no unit: its weights are not counted here
    let mut shared = Vec::new();
    for (roles, bytes) in weights_of_roles(d) {
        let units: Vec<(u64, u64)> = roles.into_iter().map(u64::from).filter(|&r| r < n as u64).map(|r| (r, r)).collect();
        if !units.is_empty() {
            shared.push(SharedWeights { bytes, units: joined(units) });
        }
    }
    Ok(CouplingGraph::new(vec![field], units, Vec::new())?.with_shared(shared)?)
}

/// Ranges of one number each, in rising order, as the fewest ranges.
fn joined(ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if last.1 + 1 == a => last.1 = b,
            _ => out.push((a, b)),
        }
    }
    out
}

/// The plan of `d` with role `r` on the device `device_of_role[r]`, each role a part.
fn finish(d: Divided, coupling: CouplingGraph, text: &str, devices: &DeviceMapInput, matcher: &crate::matching::Settings, rate_hz: Rational, device_of_role: &[usize]) -> SplitResult<Converted> {
    let resource = devices.resource()?;
    let steps = d.roles.repeat.as_ref().map_or(1, |l| l.steps);
    let mut notes = vec![
        "structure conversion that keeps the original's weights: one unit per encoder and one for the action computation; the global model computes what depends on several inputs and not on the denoising step".to_string(),
        format!("an inference is one picture of every camera and one instruction, with {steps} denoising steps: summaries and corrections are sent once and used in every step"),
        "the small models do not talk to each other: neighbor_only is recorded as not met".to_string(),
        format!("bytes per second, network loads and power are for {} inferences per second (--rate-hz; 1/3600 unless it is given)", rate_hz.text()),
    ];
    if matcher.mode == crate::matching::Mode::Realtime {
        notes.push(crate::sn::stability::LATE_NOTE.to_string());
    }
    let mut part = crate::plan::plan_division(&coupling, devices, matcher, &Provenance { notes, ..Provenance::default() }, &tokens::options(d.graph.format), device_of_role)?;
    let device_of_part: Vec<String> = part.plan.parts.iter().map(|p| p.device.clone()).collect();
    let part_of_role = part.plan.part_of_units(d.roles.roles())?;
    let parts = device_of_part.len();
    let planned = sent(&d, &part_of_role, parts);
    let decided = neighbors::Decided { place: vec![Vec::new(); d.roles.roles()], parts: Vec::new(), dropped: Vec::new(), revision: 0 };
    let facts = Facts { decided: &decided, planned: &planned, part_of_place: &part_of_role, rounds: 1, has_global: true, representative: None, number_bytes: 4 };
    inherit::fill(&mut part.plan, &facts, &part.supply, &device_of_part, rate_hz)?;
    // the global model where that puts it, if there is room beside the small model there; else elsewhere, cut if it must be
    let used: Vec<u64> = part.supply.devices.iter().map(|x| part.plan.parts.iter().filter(|p| p.device == x.id).map(|p| p.memory_bytes).sum()).collect();
    let chosen = part.plan.global.as_ref().and_then(|g| part.supply.devices.iter().position(|x| x.id == g.device));
    let room = |x: usize| (u128::from(part.supply.devices[x].memory_bytes) * u128::from(matcher.memory_share.0) / u128::from(matcher.memory_share.1.max(1))).saturating_sub(u128::from(used[x])) as u64;
    let (mut on, mut starts) = (None, vec![0]);
    let mut d = d;
    if chosen.is_none_or(|x| room(x) < memory_of_global(&d, d.roles.roles() as u8)) {
        let small: Vec<usize> = device_of_part.iter().filter_map(|id| part.supply.devices.iter().position(|x| x.id == *id)).collect();
        let (cuts, devices) = pieces_of(&d, &part.supply, &small, &room).map_err(|e| crate::plan::on_named(&part.supply, e))?;
        d = d.cut(&cuts);
        starts.extend(cuts);
        let g = part.plan.global.as_mut().ok_or_else(|| SplitError::global_without_coarse("places"))?;
        g.device = part.supply.devices[devices[0]].id.clone();
        g.links = small.iter().map(|&p| path(&part.supply, p, devices[0]).map(|w| w.devices.iter().map(|&x| part.supply.devices[x].id.clone()).collect())).collect::<SplitResult<_>>()?;
        if devices.len() > 1 {
            g.pieces = devices.iter().enumerate().map(|(k, &x)| GlobalPiece { device: part.supply.devices[x].id.clone(), memory_bytes: memory_of_global(&d, (d.roles.roles() + k) as u8) }).collect();
        }
        let device_of_worker: Vec<usize> = part_of_role.iter().map(|&p| small[p]).chain(devices.iter().copied()).collect();
        part.plan.traffic = traffic_of(&d, &part.plan.traffic, &part.supply, &device_of_worker, rate_hz)?;
        for (net, (_, row)) in part.plan.networks.iter_mut().zip(&part.plan.traffic.networks) {
            let bits = row.interface.checked_add(row.summary).and_then(|x| x.checked_mul(Rational::from_int(8))).unwrap_or(Rational::ZERO);
            net.load_bps = bits.num().div_ceil(bits.den()).min(u128::from(u64::MAX)) as u64;
        }
        part.plan.analysis.notes.push(match devices.len() {
            1 => format!("the global model is on {}, the device with the most room: beside the small model on the nearest device it does not fit", part.supply.devices[devices[0]].id),
            n => format!("no device has room for the global model: it is cut as it is into {n} consecutive pieces, computed one after the other; its device is that of the first piece, and the condition that every model is on one device is not met"),
        });
        on = (devices.len() > 1).then_some(devices);
    }
    let plan = &mut part.plan;
    let g = &mut plan.guarantees;
    g.equivalence = "tolerance".to_string();
    g.equivalence_reference = None;
    g.equivalence_tolerance = Rational::parse("0.0001");
    g.conversion = Some("inherit".to_string());
    g.sums = Some(d.graph.format.name().to_string());
    let line = |v: J| { let mut s = v.text(); s.push('\n'); s };
    let global = d.roles.roles()..d.workers();
    let sizes = |r: usize| J::Num(global.clone().map(|q| u128::from(d.sends(r, q))).sum());
    let mut file = vec![
        ("form", J::Str("roles".to_string())),
        ("steps", J::Num(steps as u128)),
        ("encoders", J::Arr(d.roles.encoders.iter().enumerate().map(|(k, e)| J::Obj(vec![("name", J::Str(e.name.clone())), ("part", J::Num(part_of_role[k] as u128)), ("summary_bytes", sizes(k))])).collect())),
        ("action_part", J::Num(part_of_role[d.roles.encoders.len()] as u128)),
        ("correction_bytes", J::Num(global.clone().map(|q| u128::from(d.sends(q, d.roles.encoders.len()))).sum())),
        // what the device of the global model needs besides what is planned for its part
        ("global_memory_bytes", J::Num(global.clone().map(|q| u128::from(memory_of_global(&d, q as u8))).sum())),
        ("model_sha256", tokens::files_json(&d.files)),
    ];
    if let Some(on) = &on {
        let first = d.roles.roles();
        file.push(("global_pieces", J::Arr(on.iter().enumerate().map(|(k, &x)| J::Obj(vec![
            ("device", J::Str(part.supply.devices[x].id.clone())),
            ("first_operator", J::Num(starts[k] as u128)),
            ("memory_bytes", J::Num(u128::from(memory_of_global(&d, (first + k) as u8)))),
            ("operations", J::Num(u128::from(work_of_role(&d, (first + k) as u8).0))),
            ("sends", J::Arr((k + 1..d.pieces).filter(|&to| d.sends(first + k, first + to) > 0).map(|to| J::Obj(vec![("piece", J::Num(to as u128)), ("bytes", J::Num(u128::from(d.sends(first + k, first + to))))])).collect())),
        ])).collect())));
    }
    let file = line(J::Obj(file));
    if let Some(g) = &mut plan.global {
        g.artifact_sha256 = Some(sha256_hex(file.as_bytes()));
    }
    let mut artifacts = vec![(FILE.to_string(), file), (ROLES.to_string(), text.to_string())];
    for part in &mut plan.parts {
        let mut own: Vec<J> = d.roles.encoders.iter().zip(&part_of_role).filter(|(_, &p)| p == part.id).map(|(e, _)| J::Str(format!("encoder {}", e.name))).collect();
        own.extend((part_of_role[d.roles.encoders.len()] == part.id).then(|| J::Str("action".to_string())));
        let text = line(J::Obj(vec![
            ("part", J::Num(part.id as u128)),
            ("device", J::Str(part.device.clone())),
            ("solver", J::Str(part.solver.clone())),
            ("format", J::Str(d.graph.format.name().to_string())),
            ("roles", J::Arr(own)),
            ("model", J::Str("model.onnx".to_string())),
        ]));
        let path = format!("parts/part-{:04}.json", part.id);
        part.artifact = Some(path.clone());
        part.artifact_sha256 = Some(sha256_hex(text.as_bytes()));
        artifacts.push((path, text));
    }
    let (_, mut kind) = inherit::conditions(plan, &resource, &device_of_part, false, true);
    if on.is_some() {
        // a global model on several devices is not on exactly one
        let mut c = plan.structure_native.clone();
        c.device_mapping = false;
        kind = PlanKind::of(&crate::sn::Conditions { device_mapping: false, matching: c.matching, neighbor_only: c.neighbor_only, global_model: c.global_model }, true, true);
        plan.kind = kind.name().to_string();
        plan.structure_native = c;
    }
    Ok(Converted { plan: part.plan, kind, divided: d, coupling, artifacts, resource_yaml: resource.to_yaml() })
}

/// Between the parts, from the bytes between the workers. Workers on one part send each other nothing, and what the pieces of
/// the global model send each other is not in it: to the parts they are one.
fn sent(d: &Divided, part_of_role: &[usize], parts: usize) -> Sent {
    let (n, mut out) = (d.workers(), Sent::default());
    let part = |r: usize| part_of_role.get(r).copied().unwrap_or(parts);
    for from in 0..n {
        for to in 0..n {
            // in numbers of 32 bits: whole numbers are 2 of them
            let (a, b, numbers) = (part(from), part(to), d.sends(from, to) / 4);
            if a == b || numbers == 0 {
                continue;
            }
            *match (a == parts, b == parts) {
                (false, false) => out.between.entry((a, b)).or_default(),
                (false, true) => out.summaries.entry(a).or_default(),
                _ => out.corrections.entry(b).or_default(),
            } += numbers;
        }
    }
    out
}

/// Converts the ONNX file `model` by the declaration `text` and writes the output directory; returns the plan and what
/// `dyne partition` prints.
pub fn convert_file(model: &Path, text: &str, devices: &DeviceMapInput, settings: &Settings, out: &Path) -> SplitResult<(PartitionPlan, String)> {
    let d = Divided::new(model, Roles::from_text(text)?)?;
    let coupling = graph_of(&d, settings.rate_hz)?;
    let resource = devices.resource()?;
    let number = |id: &str| resource.devices.iter().position(|d| d.id == id).ok_or_else(|| SplitError::bad_input("roles", format!("the device map has no device {id:?}")));
    let named: Vec<usize> = d.roles.devices.iter().flatten().map(|id| number(id)).collect::<SplitResult<_>>()?;
    let device_of_role = if named.is_empty() {
        let part = crate::plan::partition_graph(&coupling, devices, &settings.matcher, &Provenance::default(), &tokens::options(d.graph.format))?;
        part.plan.part_of_units(d.roles.roles())?.into_iter().map(|p| number(&part.plan.parts[p].device)).collect::<SplitResult<_>>()?
    } else {
        named
    };
    let c = finish(d, coupling, text, devices, &settings.matcher, settings.rate_hz, &device_of_role)?;
    let staged = crate::error::StagedDir::begin(out)?;
    staged.write("plan.json", c.plan.to_json().as_bytes())?;
    for (name, text) in &c.artifacts {
        staged.write(name, text.as_bytes())?;
    }
    staged.write("resource.yaml", c.resource_yaml.as_bytes())?;
    staged.write("device.yaml", devices.yaml.as_bytes())?;
    staged.write("graph.dcg", crate::dcg::to_text(&c.coupling).as_bytes())?;
    super::command::write_settings(&staged, &settings.matcher)?;
    inherit::copy_model(model, &staged)?;
    staged.commit_output()?;
    let mut text = format!("{}: kind {}, {} small models, global model on {}\n", out.display(), c.kind.name(), c.plan.parts.len(), c.plan.global.as_ref().map_or("no device", |g| &g.device));
    text += &super::command::computes_in(c.divided.graph.format.name(), false);
    text += &format!("weights inherited, nothing trained; to agree with the original within {TOLERANCE:e} (1 + |expected|)\n");
    for (k, p) in c.plan.global.iter().flat_map(|g| g.pieces.iter().enumerate()) {
        text += &format!("global model, piece {k}: on {}, {} bytes of memory\n", p.device, p.memory_bytes);
    }
    if let Some(t) = c.plan.traffic.per_inference.filter(|t| t.interface > 0) {
        text += &format!("bytes per picture and instruction between the pieces of the global model: {}\n", t.interface);
    }
    if let Some(t) = c.plan.traffic.per_inference {
        text += &format!("bytes per picture and instruction: {} summaries, {} corrections; nothing per denoising step\n", t.summary, t.correction);
    }
    for (name, r) in c.divided.roles.encoders.iter().map(|e| format!("encoder {}", e.name)).chain(["action computation".to_string()]).zip(c.plan.part_of_units(c.divided.roles.roles())?) {
        text += &format!("{name}: part {r} on {}\n", c.plan.parts[r].device);
    }
    Ok((c.plan, text))
}

/// Whether `dir` holds the output of this conversion.
pub fn is_roles(dir: &Path) -> bool {
    dir.join(ROLES).is_file() && inherit::is_inherited(dir)
}

fn again(dir: &Path, plan: &PartitionPlan, matcher: &crate::matching::Settings) -> SplitResult<Converted> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let text = read(ROLES)?;
    let d = Divided::new(&dir.join("model.onnx"), Roles::from_text(&text)?)?;
    let v = crate::json::parse(&read(FILE)?).map_err(|e| SplitError::bad_input(FILE, format!("{e:?}")))?;
    tokens::same_model(&v, &d.files)?;
    let given = crate::dcg::read_file(&dir.join("graph.dcg"))?;
    let rate_hz = given.units().iter().map(|u| u.rate_hz).max().unwrap_or(Rational::ONE);
    let coupling = graph_of(&d, rate_hz)?;
    if coupling != given {
        return Err(SplitError::plan_invalid("REQ-SN-1", "graph.dcg", "it is not the graph of the model with these roles"));
    }
    let devices = super::expected::devices(dir, plan)?;
    let resource = devices.resource()?;
    let of_role = plan.part_of_units(d.roles.roles())?.into_iter().map(|p| resource.devices.iter().position(|d| d.id == plan.parts[p].device).ok_or_else(|| SplitError::plan_invalid("REQ-MAP-1", "parts", "a part's device is not in device.yaml"))).collect::<SplitResult<Vec<_>>>()?;
    finish(d, coupling, &text, &devices, matcher, rate_hz, &of_role)
}

/// The plan the files of an output directory lead to, with the division of `plan`.
pub(crate) fn expected(dir: &Path, plan: &PartitionPlan, matcher: crate::matching::Settings) -> SplitResult<PartitionPlan> {
    let made = again(dir, plan, &matcher)?;
    super::expected::same_files(dir, &made.artifacts)?;
    Ok(made.plan)
}

/// `dyne run out/`: one inference with all its denoising steps. The outputs are those of the last step and, with a loop, the
/// tensor it changed. With `verify_single` they are compared with the original's, which computes everything in every step.
pub fn run_dir(dir: &Path, settings: &RunSettings) -> SplitResult<RunReport> {
    run_as(dir, settings, false, &mut |_, _, _| {})
}

/// [`run_dir`], telling `took` for every computation of a role, in the order they are made: the role (`encoder NAME`, `global
/// model` or `global model, piece K`, `action computation`), its device, and the seconds. The roles are computed one at a time
/// in this process, on one thread, and what they send each other is not in the seconds. The weights of a role are read into memory
/// before its first computation, as a device has them, and that is not in the seconds either.
pub fn run_dir_timed(dir: &Path, settings: &RunSettings, took: &mut dyn FnMut(&str, &str, f64)) -> SplitResult<RunReport> {
    run_as(dir, settings, true, took)
}

/// The model in the output directory `dir`, divided as `plan` says.
fn divided_in(dir: &Path, plan: &PartitionPlan) -> SplitResult<Divided> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let mut d = Divided::new(&dir.join("model.onnx"), Roles::from_text(&read(ROLES)?)?)?;
    let file = crate::json::parse(&read(FILE)?).map_err(|e| SplitError::bad_input(FILE, format!("{e:?}")))?;
    tokens::same_model(&file, &d.files)?;
    let global = plan.global.as_ref().ok_or_else(|| SplitError::plan_invalid("REQ-SN-1", "global", "the plan has no global model"))?;
    if !global.pieces.is_empty() {
        let starts: Option<Vec<usize>> = file.get("global_pieces").and_then(Value::as_arr).and_then(|l| l.iter().map(|p| p.get("first_operator").and_then(Value::as_u64).map(|n| n as usize)).collect());
        let last = d.global_nodes().len();
        let starts = starts.filter(|s| s.len() == global.pieces.len() && s[0] == 0 && s.windows(2).all(|w| w[0] < w[1]) && s.last().is_some_and(|&x| x < last));
        d = d.cut(&starts.ok_or_else(|| SplitError::bad_input(FILE, "global_pieces does not say where the pieces in plan.json begin"))?[1..]);
    }
    Ok(d)
}

/// The device of every worker.
fn device_of_workers(d: &Divided, plan: &PartitionPlan) -> SplitResult<Vec<String>> {
    let global = plan.global.as_ref().ok_or_else(|| SplitError::plan_invalid("REQ-SN-1", "global", "the plan has no global model"))?;
    let pieces = if global.pieces.is_empty() { vec![global.device.clone()] } else { global.pieces.iter().map(|p| p.device.clone()).collect() };
    Ok(plan.part_of_units(d.roles.roles())?.iter().map(|&p| plan.parts[p].device.clone()).chain(pieces).collect())
}

fn run_as(dir: &Path, settings: &RunSettings, in_memory: bool, took: &mut dyn FnMut(&str, &str, f64)) -> SplitResult<RunReport> {
    let text = std::fs::read_to_string(dir.join("plan.json")).map_err(|e| SplitError::io(&dir.join("plan.json"), &e))?;
    let plan = PartitionPlan::from_json(&text)?;
    if settings.steps.is_some_and(|s| s != 1) {
        return Err(SplitError::bad_input("--steps", "one inference is run; how many denoising steps it has is in roles.txt"));
    }
    let d = divided_in(dir, &plan)?;
    let part_of_role = plan.part_of_units(d.roles.roles())?;
    let device_of_worker = device_of_workers(&d, &plan)?;
    let action = d.roles.encoders.len();
    let name_of_worker: Vec<String> = (0..d.workers()).map(|r| match r {
        _ if r < action => format!("encoder {}", d.roles.encoders[r].name),
        _ if r == action => "action computation".to_string(),
        _ if d.pieces == 1 => "global model".to_string(),
        _ => format!("global model, piece {}", r - action - 1),
    }).collect();
    let sets: Vec<(String, Vec<Tensor>)> = match &settings.inputs {
        Some(folder) => crate::model_inputs::input_sets(folder, d.graph.inputs.len())?,
        None => vec![(String::new(), d.drawn(settings.input_seed)?)],
    };
    // every number that crosses is sent once in an inference, whatever the input
    let counted = sent(&d, &part_of_role, plan.parts.len());
    let (mut values, mut worst) = (Vec::new(), 0.0f64);
    for (name, inputs) in &sets {
        if let Some((k, t)) = inputs.iter().enumerate().find(|(k, t)| t.dims != d.graph.values[d.graph.inputs[*k]].dims) {
            return Err(SplitError::bad_input("--inputs", format!("input {k} of {name:?} has the shape {:?}; the model reads {:?}", t.dims, d.graph.values[d.graph.inputs[k]].dims)));
        }
        let outputs = d.run(inputs, in_memory, &mut |r, seconds| took(&name_of_worker[r], &device_of_worker[r], seconds))?;
        if let Some(folder) = &settings.outputs {
            for (k, t) in outputs.iter().enumerate() {
                crate::error::write_file_atomic(folder.join(name).join(format!("output_{k}.pb")), &t.to_bytes())?;
            }
        }
        if settings.verify_single {
            worst = tokens::differences(&outputs, &d.original(inputs)?).iter().fold(worst, |w, d| w.max(d.0));
        }
        values.extend(outputs.iter().flat_map(|t| t.data.iter().copied()));
    }
    let count = sets.len() as u64;
    let steps = d.roles.repeat.as_ref().map_or(1, |l| l.steps);
    let mut text = format!("converted model ({}), weights inherited: {} encoders, the global model and the action computation, {count} inferences of {steps} denoising steps\n", plan.kind, d.roles.encoders.len());
    for (what, m) in [("summaries from", &counted.summaries), ("corrections to", &counted.corrections)] {
        for (&p, &numbers) in m {
            text += &format!("{what} part {p}: {} bytes per inference\n", 4 * numbers);
        }
    }
    for from in action + 1..d.workers() {
        for to in (from + 1..d.workers()).filter(|&to| d.sends(from, to) > 0) {
            text += &format!("{} on {} to {} on {}: {} bytes per inference\n", name_of_worker[from], device_of_worker[from], name_of_worker[to], device_of_worker[to], d.sends(from, to));
        }
    }
    let equal = settings.verify_single.then(|| {
        let within = worst <= TOLERANCE;
        text += &format!("against the original model on one device: largest |got - expected| / (1 + |expected|) = {worst:e}, within {TOLERANCE:e}: {}\n", if within { "yes" } else { "no" });
        within
    });
    let values_sha256 = sha256_hex(&values.iter().flat_map(|v: &f64| v.to_le_bytes()).collect::<Vec<u8>>());
    let of = |p: usize| [&counted.summaries, &counted.corrections].iter().map(|m| u128::from(m.get(&p).copied().unwrap_or(0))).sum::<u128>();
    let with_global: Vec<(usize, u128)> = (0..plan.parts.len()).map(|p| (p, 4 * u128::from(count) * of(p))).collect();
    // (an inference sends the same whatever its input)
    let supply = Supply::from_device_graph(&super::run::resource_of(dir)?.graph());
    let numbers: Option<Vec<usize>> = device_of_worker.iter().map(|id| supply.devices.iter().position(|x| x.id == *id)).collect();
    let numbers = numbers.ok_or_else(|| SplitError::plan_invalid("REQ-MAP-1", "parts", "a device is not in resource.yaml"))?;
    let traffic = Some(if d.pieces == 1 {
        super::run::counted_traffic(dir, &plan, &[], &with_global, count)?
    } else {
        Traffic { per_inference: None, ..traffic_of(&d, &plan.traffic, &supply, &numbers, super::run::rate_of(dir, &plan)?)? }
    });
    Ok(RunReport { values, values_sha256, steps: count, measured: Vec::new(), equal_to_single: equal, text, traffic, ..RunReport::default() })
}

/// Reads `form` of [`FILE`], for a directory of any conversion that keeps the weights.
pub(crate) fn form_of(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join(FILE)).ok()?;
    crate::json::parse(&text).ok()?.get("form").and_then(Value::as_str).map(str::to_string)
}

/// A conversion by roles that is ready to be used in the realtime mode ([`crate::sn::realtime`]).
pub struct Ready {
    d: Divided,
    plan: PartitionPlan,
}

impl Ready {
    pub fn from_dir(dir: &Path, plan: &PartitionPlan) -> SplitResult<Ready> {
        Ok(Ready { d: divided_in(dir, plan)?, plan: plan.clone() })
    }

    /// The shapes of the inputs, and what a run without given inputs takes for those of whole numbers, which cannot move.
    /// Each as `(shape, the numbers of an input of whole numbers)`.
    #[allow(clippy::type_complexity)]
    pub fn inputs(&self, seed: u64) -> SplitResult<Vec<(Vec<usize>, Option<Vec<f64>>)>> {
        let drawn = self.d.drawn(seed)?;
        Ok(self.d.graph.inputs.iter().zip(drawn).map(|(&v, t)| (self.d.graph.values[v].dims.clone(), self.d.graph.values[v].int.then_some(t.data))).collect())
    }

    /// The ways between the workers, in steps of `dt` seconds, `more` steps longer than the device map says.
    pub(crate) fn ways(&self, graph: &crate::device_graph::DeviceGraph, dt: Rational, more: Rational) -> SplitResult<Vec<Vec<Option<Way>>>> {
        let d = &self.d;
        let ways = crate::commands::Ways::of(&self.plan, graph);
        let device = device_of_workers(d, &self.plan)?;
        let n = d.workers();
        let mut out = vec![vec![None; n]; n];
        for (from, row) in out.iter_mut().enumerate() {
            for (to, way) in row.iter_mut().enumerate().filter(|(to, _)| d.sends(from, *to) > 0 && device[from] != device[*to]) {
                let (delay, compute) = ways.message(&device[from], &device[to], work_of_role(d, from as u8).0, dt)?;
                *way = Some((delay.checked_add(more).unwrap_or(delay), compute));
            }
        }
        Ok(out)
    }

    /// What an inference sends, between the parts and with the global model.
    pub(crate) fn sent(&self) -> SplitResult<Sent> {
        Ok(sent(&self.d, &self.plan.part_of_units(self.d.roles.roles())?, self.plan.parts.len()))
    }
}

impl crate::sn::realtime::Model for Ready {
    type Number = f64;
    fn workers(&self) -> usize {
        self.d.workers()
    }
    fn run(&self, x: &crate::sn::realtime::Numbers, late: Option<&Mailboxes<f64>>) -> SplitResult<crate::sn::realtime::Numbers> {
        let g = &self.d.graph;
        let float = if g.format == crate::num::Format::F32 { Dtype::F32 } else { Dtype::F64 };
        let inputs: Vec<Tensor> = g.inputs.iter().zip(x).map(|(&v, x)| Tensor::new(if g.values[v].int { Dtype::I64 } else { float }, g.values[v].dims.clone(), x.clone())).collect::<Result<_, _>>()?;
        Ok(self.d.run_late(&inputs, false, &mut |_, _| {}, late)?.into_iter().map(|t| t.data).collect())
    }
}
