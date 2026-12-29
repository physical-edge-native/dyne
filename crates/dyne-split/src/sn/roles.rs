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
//! original's bits. The small models do not talk to each other, and the plan records that condition as not met.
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
use crate::onnx_run::{Dtype, Tensor};
use crate::opgraph::{Kind, OpGraph, ValueId};
use crate::plan::{PartitionPlan, Provenance, J};
use crate::rational::Rational;
use crate::run_list::RunList;
use crate::sha256::sha256_hex;
use crate::sn::inherit::{self, Facts, FILE, TOLERANCE};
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
/// (`encoders + 1`).
struct Divided {
    graph: OpGraph,
    roles: Roles,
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
        let (own, bytes) = apart(&g, &role, roles.encoders.len() + 2);
        if let Some(e) = roles.encoders.iter().enumerate().find(|(k, _)| bytes[k * (roles.encoders.len() + 2) + usize::from(action)] > 0).map(|e| e.1) {
            return Err(SplitError::mode_unsupported("--roles-file", format!("the action computation reads the tokens of encoder {:?} directly, not through the global model", e.name)));
        }
        Ok(Divided { files: tokens::hashes(model)?, graph: g, roles, role, own, bytes })
    }

    fn workers(&self) -> usize {
        self.roles.roles() + 1
    }

    /// Runs the workers: the encoders and the global model once, the action computation for every step. Every worker computes
    /// its own graph from what it is given and what it received.
    fn run(&self, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        let mut known: BTreeMap<ValueId, Tensor> = self.graph.inputs.iter().copied().zip(inputs.iter().cloned()).collect();
        let compute = |g: &OpGraph, known: &BTreeMap<ValueId, Tensor>| {
            let given: Vec<Tensor> = g.inputs.iter().map(|v| known[v].clone()).collect();
            crate::oprun::infer(g, &given)
        };
        let action = self.roles.encoders.len();
        for r in (0..self.workers()).filter(|&r| r != action) {
            let out = compute(&self.own[r], &known)?;
            known.extend(self.own[r].outputs.iter().copied().zip(out));
        }
        let mut given = inputs.to_vec();
        let mut outputs = Vec::new();
        self.each_step(&mut given, &mut |_, given| {
            known.extend(self.graph.inputs.iter().copied().zip(given.iter().cloned()));
            outputs = compute(&self.own[action], &known)?;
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

/// The graph of every worker and the bytes from worker to worker.
fn apart(g: &OpGraph, role: &[RunList<u8>], workers: usize) -> (Vec<OpGraph>, Vec<u64>) {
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
        if r + 2 != workers {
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
    let notes = vec![
        "structure conversion that keeps the original's weights: one unit per encoder and one for the action computation; the global model computes what depends on several inputs and not on the denoising step".to_string(),
        format!("an inference is one picture of every camera and one instruction, with {steps} denoising steps: summaries and corrections are sent once and used in every step"),
        "the small models do not talk to each other: neighbor_only is recorded as not met".to_string(),
        format!("bytes per second, network loads and power are for {} inferences per second (--rate-hz; 1/3600 unless it is given)", rate_hz.text()),
    ];
    let mut part = crate::plan::plan_division(&coupling, devices, matcher, &Provenance { notes, ..Provenance::default() }, &tokens::options(d.graph.format), device_of_role)?;
    let device_of_part: Vec<String> = part.plan.parts.iter().map(|p| p.device.clone()).collect();
    let part_of_role = part.plan.part_of_units(d.roles.roles())?;
    let parts = device_of_part.len();
    let planned = sent(&d.bytes, &part_of_role, parts);
    let decided = neighbors::Decided { place: vec![Vec::new(); d.roles.roles()], parts: Vec::new(), dropped: Vec::new(), revision: 0 };
    let facts = Facts { decided: &decided, planned: &planned, part_of_place: &part_of_role, rounds: 1, has_global: true, representative: None, number_bytes: 4 };
    inherit::fill(&mut part.plan, &facts, &part.supply, &device_of_part, rate_hz)?;
    let plan = &mut part.plan;
    let g = &mut plan.guarantees;
    g.equivalence = "tolerance".to_string();
    g.equivalence_reference = None;
    g.equivalence_tolerance = Rational::parse("0.0001");
    g.conversion = Some("inherit".to_string());
    g.sums = Some(d.graph.format.name().to_string());
    let line = |v: J| { let mut s = v.text(); s.push('\n'); s };
    let sizes = |r: usize| J::Num(u128::from(d.bytes[r * d.workers() + d.workers() - 1]));
    let file = line(J::Obj(vec![
        ("form", J::Str("roles".to_string())),
        ("steps", J::Num(steps as u128)),
        ("encoders", J::Arr(d.roles.encoders.iter().enumerate().map(|(k, e)| J::Obj(vec![("name", J::Str(e.name.clone())), ("part", J::Num(part_of_role[k] as u128)), ("summary_bytes", sizes(k))])).collect())),
        ("action_part", J::Num(part_of_role[d.roles.encoders.len()] as u128)),
        ("correction_bytes", J::Num(u128::from(d.bytes[(d.workers() - 1) * d.workers() + d.roles.encoders.len()]))),
        // what the device of the global model needs besides what is planned for its part
        ("global_memory_bytes", J::Num(u128::from(work_of_role(&d, d.workers() as u8 - 1).1 + weights_of_roles(&d).iter().filter(|(r, _)| r.contains(&(d.workers() as u8 - 1))).map(|(_, b)| b).sum::<u64>()))),
        ("model_sha256", tokens::files_json(&d.files)),
    ]));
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
    let (_, kind) = inherit::conditions(plan, &resource, &device_of_part, false, true);
    Ok(Converted { plan: part.plan, kind, divided: d, coupling, artifacts, resource_yaml: resource.to_yaml() })
}

/// Between the parts, from the bytes between the workers. Workers on one part send each other nothing.
fn sent(bytes: &[u64], part_of_role: &[usize], parts: usize) -> Sent {
    let (n, mut out) = (part_of_role.len() + 1, Sent::default());
    let part = |r: usize| part_of_role.get(r).copied().unwrap_or(parts);
    for from in 0..n {
        for to in 0..n {
            // in numbers of 32 bits: whole numbers are 2 of them
            let (a, b, numbers) = (part(from), part(to), bytes[from * n + to] / 4);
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
    let text = std::fs::read_to_string(dir.join("plan.json")).map_err(|e| SplitError::io(&dir.join("plan.json"), &e))?;
    let plan = PartitionPlan::from_json(&text)?;
    if settings.steps.is_some_and(|s| s != 1) {
        return Err(SplitError::bad_input("--steps", "one inference is run; how many denoising steps it has is in roles.txt"));
    }
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let d = Divided::new(&dir.join("model.onnx"), Roles::from_text(&read(ROLES)?)?)?;
    tokens::same_model(&crate::json::parse(&read(FILE)?).map_err(|e| SplitError::bad_input(FILE, format!("{e:?}")))?, &d.files)?;
    let part_of_role = plan.part_of_units(d.roles.roles())?;
    let sets: Vec<(String, Vec<Tensor>)> = match &settings.inputs {
        Some(folder) => crate::model_inputs::input_sets(folder, d.graph.inputs.len())?,
        None => vec![(String::new(), d.drawn(settings.input_seed)?)],
    };
    // every number that crosses is sent once in an inference, whatever the input
    let counted = sent(&d.bytes, &part_of_role, plan.parts.len());
    let (mut values, mut worst) = (Vec::new(), 0.0f64);
    for (name, inputs) in &sets {
        if let Some((k, t)) = inputs.iter().enumerate().find(|(k, t)| t.dims != d.graph.values[d.graph.inputs[*k]].dims) {
            return Err(SplitError::bad_input("--inputs", format!("input {k} of {name:?} has the shape {:?}; the model reads {:?}", t.dims, d.graph.values[d.graph.inputs[k]].dims)));
        }
        let outputs = d.run(inputs)?;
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
    let equal = settings.verify_single.then(|| {
        let within = worst <= TOLERANCE;
        text += &format!("against the original model on one device: largest |got - expected| / (1 + |expected|) = {worst:e}, within {TOLERANCE:e}: {}\n", if within { "yes" } else { "no" });
        within
    });
    let values_sha256 = sha256_hex(&values.iter().flat_map(|v: &f64| v.to_le_bytes()).collect::<Vec<u8>>());
    let of = |p: usize| [&counted.summaries, &counted.corrections].iter().map(|m| u128::from(m.get(&p).copied().unwrap_or(0))).sum::<u128>();
    let with_global: Vec<(usize, u128)> = (0..plan.parts.len()).map(|p| (p, 4 * u128::from(count) * of(p))).collect();
    let traffic = Some(super::run::counted_traffic(dir, &plan, &[], &with_global, count)?);
    Ok(RunReport { values, values_sha256, steps: count, measured: Vec::new(), equal_to_single: equal, text, traffic, ..RunReport::default() })
}

/// Reads `form` of [`FILE`], for a directory of any conversion that keeps the weights.
pub(crate) fn form_of(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join(FILE)).ok()?;
    crate::json::parse(&text).ok()?.get("form").and_then(Value::as_str).map(str::to_string)
}
