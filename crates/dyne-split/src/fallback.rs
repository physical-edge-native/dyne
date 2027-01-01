//! Operators without an implementation of Dyne's own: found, grouped, and sized, so that ONNX Runtime can run
//! them as units of a split (issue #561, REQ-OPC-3).
//!
//! An operator of ONNX's default domain that Dyne neither implements nor takes apart
//! ([`crate::onnx_ops::Status::Fallback`]) can still be part of a split model: the nodes that use such operators
//! are grouped into **fallback blocks**, each block is one unit of the coupling graph that is never cut, and a
//! device that has ONNX Runtime runs it. The result of such a split equals one device within a tolerance, not
//! bit for bit, and it cannot be trained.
//!
//! [`find`] reads a model and returns its blocks:
//!
//! - **Grouping.** Fallback nodes that are connected (one reads a value the other computes) form one block,
//!   unless joining them would make the graph of units cyclic: if a value leaves a block, goes through operators
//!   of Dyne's own and comes back into a fallback node, that node cannot join the block (the block would have to
//!   run both before and after those operators). Such a node starts or joins another block. The grouping follows
//!   the order of the nodes in the file and is the same for the same file.
//! - **Memory.** The stored tensors a block's nodes read (its weights), and every value its nodes compute (its
//!   activations), in bytes of their declared element types. The shape of a value a block computes is the one
//!   declared in the file (`value_info`, as ONNX's shape inference writes it). Where none is declared, it follows
//!   from the shapes of the node's inputs for the recurrent operators (`LSTM`, `GRU`, `RNN`) and for operators
//!   whose result has the shape of their first input; for any other operator a missing or open shape is
//!   `E_DYNAMIC_SHAPE` naming the value. The inputs' shapes are known only when the model is read as a graph of
//!   operators ([`crate::opgraph::OpGraph::from_onnx_with_fallback`]), which completes the figures; until then
//!   [`find`] leaves such a value out of `activation_bytes` and `compute`.
//! - **Work.** An estimate from the shapes, in the units of the coupling graph (a multiply-add counts 2, another
//!   operation on an element 1): per node, 2 for every element of the stored tensors it reads (a recurrent operator's
//!   weights: for every step of every sample) and 1 for every element it computes. It is an estimate: Dyne does not know what the operator does with its weights.
//!
//! [`Policy`] is the setting `--fallback auto|forbid`. With `forbid`, [`require`] stops with `E_UNSUPPORTED_OP`
//! listing every operator Dyne does not implement, as before this module existed. With `auto` only the operators
//! that cannot be run at all ([`crate::onnx_ops::Status::Impossible`]) stop the model.
//!
//! Running a block is [`Runner`]; this crate has no ONNX Runtime in it.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::{BTreeMap, BTreeSet};
use std::format;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::error::{Json, SplitError, SplitResult, UnsupportedOp};
use crate::onnx_ops::{self, Status};
use crate::onnx_run::{Model, Tensor};

/// `--fallback`: what to do with an operator that has no implementation of Dyne's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Policy {
    /// Run it with ONNX Runtime as a unit that is not cut (the default).
    #[default]
    Auto,
    /// Stop with `E_UNSUPPORTED_OP`.
    Forbid,
}

impl Policy {
    pub const fn name(self) -> &'static str {
        match self {
            Policy::Auto => "auto",
            Policy::Forbid => "forbid",
        }
    }

    /// `auto` or `forbid`.
    pub fn from_name(s: &str) -> Option<Policy> {
        match s {
            "auto" => Some(Policy::Auto),
            "forbid" => Some(Policy::Forbid),
            _ => None,
        }
    }
}

/// The word a device lists under `runtimes` when it can run fallback blocks.
pub const RUNTIME: &str = "onnxruntime";

/// A group of connected nodes that ONNX Runtime runs as one unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FallbackBlock {
    /// The positions of its nodes in the file's list of nodes, increasing.
    pub nodes: Vec<usize>,
    /// Their names, in the same order (empty for a node without a name).
    pub node_names: Vec<String>,
    /// The operators they use, sorted, each once.
    pub operators: Vec<String>,
    /// The values it reads that are computed outside it or given to the model, in the order of first use.
    pub inputs: Vec<String>,
    /// The values it computes that are read outside it or are outputs of the model, in the order computed.
    pub outputs: Vec<String>,
    /// The stored tensors it reads, in the order of first use.
    pub weights: Vec<String>,
    /// The bytes of those stored tensors.
    pub weight_bytes: u64,
    /// The bytes of every value its nodes compute.
    pub activation_bytes: u64,
    /// The estimate of its work per run (see the module documentation).
    pub compute: u64,
}

impl FallbackBlock {
    /// What a device needs to hold the block.
    pub fn memory(&self) -> u64 {
        self.weight_bytes + self.activation_bytes
    }

    /// The block as the plan records it, without the device: `{"nodes":[…],"node_names":[…],"operators":[…]}`.
    pub fn to_json(&self) -> Json {
        Json::object([
            ("nodes", Json::Array(self.nodes.iter().map(|&n| Json::UInt(n as u64)).collect())),
            ("node_names", Json::Array(self.node_names.iter().map(|n| Json::Str(n.clone())).collect())),
            ("operators", Json::Array(self.operators.iter().map(|n| Json::Str(n.clone())).collect())),
        ])
    }
}

/// The bytes of one element of an ONNX element type, for the types a tensor of numbers can have.
fn element_bytes(elem_type: u64) -> Option<u64> {
    match elem_type {
        2 | 3 | 9 => Some(1),      // uint8, int8, bool
        4 | 5 | 10 => Some(2),     // uint16, int16, float16
        1 | 6 | 12 => Some(4),     // float, int32, uint32
        7 | 11 | 13 => Some(8),    // int64, double, uint64
        _ => None,
    }
}

fn shown(domain: &str, op: &str) -> String {
    if domain.is_empty() || domain == "ai.onnx" {
        op.to_string()
    } else {
        format!("{domain}::{op}")
    }
}

/// The operators of the model's nodes with the given status, as an `E_UNSUPPORTED_OP` lists them.
fn uses(model: &Model, wanted: &dyn Fn(Status) -> bool) -> Vec<UnsupportedOp> {
    let mut by_op: BTreeMap<String, UnsupportedOp> = BTreeMap::new();
    for (k, n) in model.nodes.iter().enumerate() {
        if wanted(onnx_ops::status(&n.domain, &n.op)) {
            let op = shown(&n.domain, &n.op);
            by_op.entry(op.clone()).or_insert_with(|| UnsupportedOp { op, count: 0, first_node: n.name.clone(), first_node_index: k as u64 }).count += 1;
        }
    }
    by_op.into_values().collect()
}

/// The fallback blocks of a model read from the bytes of an ONNX file, in the order of their first nodes. An
/// operator that cannot be run at all stops with `E_UNSUPPORTED_OP` listing every such operator, with the reason
/// in `details.reason`. A model whose operators are all Dyne's own gives no block.
pub fn find(bytes: &[u8]) -> SplitResult<Vec<FallbackBlock>> {
    find_in(&Model::parse(bytes)?)
}

fn read(path: &std::path::Path) -> SplitResult<Model> {
    // large weights are not read: only their shapes and types count here
    let limit = crate::opgraph::LEAVE_BYTES;
    Model::parse_leaving(&crate::numbers::leave_weights(path, limit)?, path.parent(), Some(limit))
}

/// [`find`] for a model file; weights the model keeps in separate files (ONNX's external data) are read from
/// the model's directory.
pub fn find_file(path: impl AsRef<std::path::Path>) -> SplitResult<Vec<FallbackBlock>> {
    find_in(&read(path.as_ref())?)
}

/// [`require`] for a model file, with its separate weight files read from the model's directory.
pub fn require_file(path: impl AsRef<std::path::Path>, policy: Policy, training: bool) -> SplitResult<Vec<FallbackBlock>> {
    require_in(&read(path.as_ref())?, policy, training)
}

pub(crate) fn find_in(model: &Model) -> SplitResult<Vec<FallbackBlock>> {
    let impossible = uses(model, &|s| s == Status::Impossible);
    if !impossible.is_empty() {
        return Err(with_reason(SplitError::unsupported_op(impossible), "these operators cannot be run by ONNX Runtime as a unit of a split: another domain than ONNX's default one, or an operator that holds sub-graphs or sequences"));
    }
    let n_nodes = model.nodes.len();
    let is_fallback: Vec<bool> = model.nodes.iter().map(|n| onnx_ops::status(&n.domain, &n.op) == Status::Fallback).collect();
    let mut producer: BTreeMap<&str, usize> = BTreeMap::new();
    for (k, n) in model.nodes.iter().enumerate() {
        for o in n.outputs.iter().filter(|o| !o.is_empty()) {
            producer.insert(o.as_str(), k);
        }
    }

    // blocks as sets that are joined: parent[b] is the block b was joined into (itself if none)
    fn root(parent: &[usize], mut b: usize) -> usize {
        while parent[b] != b {
            b = parent[b];
        }
        b
    }
    let mut parent: Vec<usize> = Vec::new();
    // per block: the blocks whose values it reads directly, and the blocks it depends on through operators of
    // Dyne's own
    let mut direct: Vec<BTreeSet<usize>> = Vec::new();
    let mut through: Vec<BTreeSet<usize>> = Vec::new();
    let mut block_of: Vec<Option<usize>> = vec![None; n_nodes];
    // per value computed by an operator of Dyne's own: the blocks it depends on without passing through a block
    let mut depends: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();

    for (k, n) in model.nodes.iter().enumerate() {
        // what this node reads: blocks directly, and blocks through operators of Dyne's own
        let (mut reads_direct, mut reads_through) = (BTreeSet::new(), BTreeSet::new());
        for i in n.inputs.iter().filter(|i| !i.is_empty()) {
            match producer.get(i.as_str()).copied() {
                Some(p) if p < k => match block_of[p] {
                    Some(b) => {
                        reads_direct.insert(root(&parent, b));
                    }
                    None => reads_through.extend(depends.get(i.as_str()).into_iter().flatten().map(|&b| root(&parent, b))),
                },
                Some(_) => return Err(SplitError::bad_input(n.at(), format!("its input {i} is computed by a later node: the nodes are not in an order in which each comes after what it reads"))),
                None => {}
            }
        }
        if !is_fallback[k] {
            let all: BTreeSet<usize> = reads_direct.union(&reads_through).copied().collect();
            for o in n.outputs.iter().filter(|o| !o.is_empty()) {
                depends.insert(o.as_str(), all.clone());
            }
            continue;
        }
        // which of the blocks it reads directly it can join: joining must not make a cycle, that is, no value may
        // leave the joined set and come back through operators of Dyne's own or through another block
        let mut joined: BTreeSet<usize> = BTreeSet::new();
        for &candidate in &reads_direct {
            let mut set = joined.clone();
            set.insert(candidate);
            // everything the joined set would read from outside itself
            let mut outside: Vec<usize> = reads_through.iter().copied().collect();
            outside.extend(reads_direct.iter().filter(|b| !set.contains(b)));
            for &b in &set {
                outside.extend(through[b].iter().map(|&x| root(&parent, x)));
                outside.extend(direct[b].iter().map(|&x| root(&parent, x)).filter(|x| !set.contains(x)));
            }
            // does any of it depend on the set?
            let (mut seen, mut stack) = (BTreeSet::new(), outside);
            let mut cyclic = false;
            while let Some(b) = stack.pop() {
                if set.contains(&b) {
                    cyclic = true;
                    break;
                }
                if seen.insert(b) {
                    stack.extend(through[b].iter().chain(&direct[b]).map(|&x| root(&parent, x)));
                }
            }
            if !cyclic {
                joined = set;
            }
        }
        let block = match joined.first().copied() {
            Some(first) => {
                for &b in joined.iter().skip(1) {
                    parent[b] = first;
                    let (d, t) = (std::mem::take(&mut direct[b]), std::mem::take(&mut through[b]));
                    direct[first].extend(d);
                    through[first].extend(t);
                }
                first
            }
            None => {
                parent.push(parent.len());
                direct.push(BTreeSet::new());
                through.push(BTreeSet::new());
                parent.len() - 1
            }
        };
        direct[block].extend(reads_direct.iter().copied());
        through[block].extend(reads_through.iter().copied());
        let members: BTreeSet<usize> = (0..parent.len()).filter(|&b| root(&parent, b) == block).collect();
        direct[block] = direct[block].iter().map(|&b| root(&parent, b)).filter(|b| !members.contains(b)).collect();
        block_of[k] = Some(block);
    }

    // the blocks, in the order of their first nodes
    let mut order: Vec<usize> = Vec::new();
    let mut nodes_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for k in 0..n_nodes {
        if let Some(b) = block_of[k] {
            let b = root(&parent, b);
            if !nodes_of.contains_key(&b) {
                order.push(b);
            }
            nodes_of.entry(b).or_default().push(k);
        }
    }
    // who reads each value
    let mut readers: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (k, n) in model.nodes.iter().enumerate() {
        for i in n.inputs.iter().filter(|i| !i.is_empty()) {
            readers.entry(i.as_str()).or_default().push(k);
        }
    }
    let mut out = Vec::with_capacity(order.len());
    for b in order {
        let nodes = nodes_of.remove(&b).unwrap_or_default();
        let inside: BTreeSet<usize> = nodes.iter().copied().collect();
        let mut block = FallbackBlock {
            nodes: nodes.clone(),
            node_names: nodes.iter().map(|&k| model.nodes[k].name.clone()).collect(),
            operators: nodes.iter().map(|&k| shown(&model.nodes[k].domain, &model.nodes[k].op)).collect::<BTreeSet<_>>().into_iter().collect(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            weights: Vec::new(),
            weight_bytes: 0,
            activation_bytes: 0,
            compute: 0,
        };
        for &k in &nodes {
            let n = &model.nodes[k];
            let given = n.inputs.first().and_then(|x| model.stored(x).map(|s| s.1.to_vec()).or_else(|| model.declared.get(x).and_then(declared_shape)));
            for (j, i) in n.inputs.iter().enumerate().filter(|(_, i)| !i.is_empty()) {
                if let Some((dtype, dims)) = model.stored(i) {
                    let elements = dims.iter().product::<usize>() as u64;
                    block.compute += 2 * elements * times_used(n, j, given.as_deref());
                    if !block.weights.contains(i) {
                        block.weights.push(i.clone());
                        block.weight_bytes += elements * stored_element_bytes(dtype);
                    }
                } else if !producer.get(i.as_str()).is_some_and(|p| inside.contains(p)) && !block.inputs.contains(i) {
                    block.inputs.push(i.clone());
                }
            }
            for o in n.outputs.iter().filter(|o| !o.is_empty()) {
                let declared = model.declared.get(o);
                let shape = declared.and_then(|d| d.shape.as_ref()).and_then(|s| s.iter().copied().collect::<Option<Vec<u64>>>());
                let read_outside = readers.get(o.as_str()).is_some_and(|r| r.iter().any(|k| !inside.contains(k)));
                if read_outside || model.outputs.contains(o) {
                    block.outputs.push(o.clone());
                }
                let (Some(shape), Some(d)) = (shape, declared) else {
                    if shape_follows(&n.op) {
                        continue; // sized when the shapes of its inputs are known
                    }
                    return Err(with_reason(SplitError::dynamic_shape(o.clone()), format!("{} is run by ONNX Runtime and the file does not declare the fixed shape of its output {o}: run ONNX's shape inference on the model first", n.at())));
                };
                let Some(bytes) = element_bytes(d.elem_type) else {
                    return Err(SplitError::unsupported_dtype(format!("ONNX element type {}", d.elem_type), format!("{}, output {o}", n.at())));
                };
                let elements: u64 = shape.iter().product();
                block.activation_bytes += elements * bytes;
                block.compute += elements;
            }
        }
        out.push(block);
    }
    Ok(out)
}

/// Operators whose result has the shape and the element type of their first input.
const LIKE_FIRST_INPUT: &[&str] = &[
    "Abs", "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "Ceil", "Celu", "Cosh", "Floor", "GroupNormalization", "HardSigmoid", "HardSwish", "Hardmax", "InstanceNormalization", "LRN", "Log", "LogSoftmax",
    "LpNormalization", "MeanVarianceNormalization", "Mish", "PRelu", "Round", "Selu", "Shrink", "Sign", "Sinh", "Softplus", "Softsign", "ThresholdedRelu",
];
const RECURRENT: &[&str] = &["GRU", "LSTM", "RNN"];

fn declared_shape(d: &onnx_ops::ValueInfo) -> Option<Vec<usize>> {
    d.shape.as_ref()?.iter().map(|x| x.map(|x| x as usize)).collect()
}

/// How often node `n` uses the stored tensor that is its input number `input`: a recurrent operator uses its weights once
/// for every step of every sample (`x`: the shape of its first input, if it is known), another operator once.
fn times_used(n: &crate::onnx_run::Node, input: usize, x: Option<&[usize]>) -> u64 {
    match x {
        // W, R, B and P; [steps, batch, input] or [batch, steps, input]. The others are the sequence and its first state
        Some(&[a, b, _]) if RECURRENT.contains(&n.op.as_str()) && matches!(input, 1..=3 | 7) => (a * b) as u64,
        _ => 1,
    }
}

/// Whether the shapes of the operator's outputs follow from the shapes of its inputs by a rule known here.
fn shape_follows(op: &str) -> bool {
    LIKE_FIRST_INPUT.contains(&op) || RECURRENT.contains(&op)
}

/// The shape and the ONNX element type of a value.
pub(crate) type Typed = (Vec<usize>, u64);

/// The shape of output number `output` of a node from its inputs' shapes, by the rules of [`shape_follows`].
fn output_shape(n: &crate::onnx_run::Node, output: usize, inputs: &[Option<&Typed>]) -> Option<Typed> {
    let (x, elem) = inputs.first().copied().flatten()?;
    if LIKE_FIRST_INPUT.contains(&n.op.as_str()) {
        return (output == 0).then(|| (x.clone(), *elem));
    }
    if !RECURRENT.contains(&n.op.as_str()) {
        return None;
    }
    // the recurrent operators: X is [steps, batch, input], or [batch, steps, input] with `layout` 1; R is
    // [directions, gates * hidden, hidden]
    let (r, _) = inputs.get(2).copied().flatten()?;
    let batch_first = n.int("layout", 0).ok()? == 1;
    let (&[a, b, _], &[directions, _, hidden]) = (&x[..], &r[..]) else { return None };
    let (steps, batch) = if batch_first { (b, a) } else { (a, b) };
    let dims = match (output, batch_first) {
        (0, false) => vec![steps, directions, batch, hidden],
        (0, true) => vec![batch, steps, directions, hidden],
        (_, false) => vec![directions, batch, hidden],
        (_, true) => vec![batch, directions, hidden],
    };
    Some((dims, *elem))
}

/// Sizes a block whose inputs' shapes are known (`known`: by name): sets its `activation_bytes` and `compute`,
/// and returns the shape and element type of each of its outputs, in their order. A shape the file declares is
/// taken as declared; another follows from the node's inputs, or is `E_DYNAMIC_SHAPE`.
pub(crate) fn size(model: &Model, block: &mut FallbackBlock, known: &BTreeMap<String, Typed>) -> SplitResult<Vec<Typed>> {
    let mut values: BTreeMap<&str, Typed> = known.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    for name in &block.weights {
        let (dtype, dims) = model.stored(name).ok_or_else(|| SplitError::bad_input("fallback", format!("a block names the weight {name} and the model does not store it")))?;
        let elem = match dtype {
            crate::onnx_run::Dtype::F32 => 1,
            crate::onnx_run::Dtype::F64 => 11,
            crate::onnx_run::Dtype::I64 => 7,
        };
        values.insert(name.as_str(), (dims.to_vec(), elem));
    }
    (block.activation_bytes, block.compute) = (0, 0);
    for &k in &block.nodes {
        let n = &model.nodes[k];
        let given = n.inputs.first().and_then(|x| values.get(x.as_str())).map(|x| x.0.clone());
        for (j, i) in n.inputs.iter().enumerate() {
            if let Some((_, dims)) = model.stored(i) {
                block.compute += 2 * dims.iter().product::<usize>() as u64 * times_used(n, j, given.as_deref());
            }
        }
        for (j, o) in n.outputs.iter().enumerate().filter(|(_, o)| !o.is_empty()) {
            let declared = model.declared.get(o).and_then(|d| Some((declared_shape(d)?, d.elem_type)));
            let typed = match declared {
                Some(t) => t,
                None => {
                    let inputs: Vec<Option<&Typed>> = n.inputs.iter().map(|i| values.get(i.as_str())).collect();
                    output_shape(n, j, &inputs).ok_or_else(|| SplitError::dynamic_shape(o.clone()))?
                }
            };
            let elements = typed.0.iter().product::<usize>() as u64;
            let bytes = element_bytes(typed.1).ok_or_else(|| SplitError::unsupported_dtype(format!("ONNX element type {}", typed.1), format!("{}, output {o}", n.at())))?;
            block.activation_bytes += elements * bytes;
            block.compute += elements;
            values.insert(o.as_str(), typed);
        }
    }
    block.outputs.iter().map(|o| values.get(o.as_str()).cloned().ok_or_else(|| SplitError::dynamic_shape(o.clone()))).collect()
}

fn stored_element_bytes(dtype: crate::onnx_run::Dtype) -> u64 {
    match dtype {
        crate::onnx_run::Dtype::F32 => 4,
        crate::onnx_run::Dtype::F64 | crate::onnx_run::Dtype::I64 => 8,
    }
}

fn with_reason(mut e: SplitError, reason: impl Into<String>) -> SplitError {
    if let Json::Object(members) = &mut e.details {
        members.insert("reason".to_string(), Json::Str(reason.into()));
    }
    e
}

/// What `--fallback` asks of a model read from the bytes of an ONNX file: with [`Policy::Forbid`],
/// `E_UNSUPPORTED_OP` listing every operator that has no implementation of Dyne's own; with [`Policy::Auto`],
/// the model's fallback blocks ([`find`]). `training`: the model is to be trained, which a fallback block cannot
/// be: `E_UNSUPPORTED_OP` listing the operators of the blocks, with the reason.
pub fn require(bytes: &[u8], policy: Policy, training: bool) -> SplitResult<Vec<FallbackBlock>> {
    require_in(&Model::parse(bytes)?, policy, training)
}

/// [`require_file`] for a split over the devices of a device map. Whether any device in use runs ONNX Runtime is
/// asked before the blocks are sized: if none does, `E_UNSUPPORTED_OP` lists the operators with that reason,
/// whatever shapes the file declares.
pub fn require_file_on(path: impl AsRef<std::path::Path>, policy: Policy, training: bool, devices: &crate::device_graph::DeviceGraph) -> SplitResult<Vec<FallbackBlock>> {
    let model = read(path.as_ref())?;
    let to_hand_over = uses(&model, &|s| s == Status::Fallback);
    let impossible = uses(&model, &|s| s == Status::Impossible);
    let refused_anyway = policy == Policy::Forbid || training || !impossible.is_empty();
    if !refused_anyway && !to_hand_over.is_empty() && !devices.devices.iter().any(|d| d.alive && runs(d)) {
        return Err(with_reason(SplitError::unsupported_op(to_hand_over), NO_RUNTIME));
    }
    require_in(&model, policy, training)
}

const NO_RUNTIME: &str = "no device of the device map runs ONNX Runtime (the classes cpu and gpu do unless `runtimes` in the device map says otherwise)";

fn require_in(model: &Model, policy: Policy, training: bool) -> SplitResult<Vec<FallbackBlock>> {
    let not_own = uses(model, &|s| matches!(s, Status::Fallback | Status::Impossible));
    if policy == Policy::Forbid {
        return if not_own.is_empty() { Ok(Vec::new()) } else { Err(SplitError::unsupported_op(not_own)) };
    }
    // training is refused before the blocks are sized, so that the operators are listed whatever the file declares
    if training && !not_own.is_empty() {
        return Err(with_reason(SplitError::unsupported_op(not_own), "the model is to be trained, and a part run by ONNX Runtime cannot be trained"));
    }
    find_in(model)
}

/// `E_UNSUPPORTED_OP` for a block that no device can take: `reason` says why (no device lists the runtime, or
/// none of those that do has the memory).
pub fn no_device(block: &FallbackBlock, reason: impl Into<String>) -> SplitError {
    let ops = block.operators.iter().map(|op| UnsupportedOp { op: op.clone(), count: 1, first_node: block.node_names.first().cloned().unwrap_or_default(), first_node_index: block.nodes.first().copied().unwrap_or(0) as u64 });
    with_reason(SplitError::unsupported_op(ops), reason)
}

/// What runs a fallback block: given the values of [`FallbackBlock::inputs`] in that order, the values of
/// [`FallbackBlock::outputs`] in that order. This crate does not implement it; an implementation hands the
/// block's nodes to ONNX Runtime.
pub trait Runner {
    fn run(&self, block: &FallbackBlock, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>>;

    /// What ran the blocks so far, with its version, for the report of a run; `None` before the first block.
    fn versions(&self) -> Option<String> {
        None
    }
}

/// The runner of a build without ONNX Runtime: `E_UNSUPPORTED_OP` naming the block's operators.
pub struct NoRunner;

impl Runner for NoRunner {
    fn run(&self, block: &FallbackBlock, _inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        Err(no_device(block, "this program was built without ONNX Runtime, so it can plan a split with this part but not run it"))
    }
}

// ---- placing a block: the required rule, and what the plan records ----

/// Whether a device of the device graph runs ONNX Runtime: whether its runtimes in force (the device map's
/// `runtimes`, or the default of its class) name it.
pub fn runs(device: &crate::device_graph::GraphDevice) -> bool {
    device.runs(RUNTIME)
}

/// The required rule before the split is made: every block needs a device that is alive, runs ONNX Runtime and
/// has the memory for it. `E_UNSUPPORTED_OP` with the block's operators and the reason in `details.reason`.
pub fn check_placement(blocks: &[(u64, FallbackBlock)], devices: &crate::device_graph::DeviceGraph) -> SplitResult<()> {
    for (_, block) in blocks {
        let able: Vec<&crate::device_graph::GraphDevice> = devices.devices.iter().filter(|d| d.alive && d.parts && runs(d)).collect();
        if able.is_empty() {
            return Err(no_device(block, NO_RUNTIME));
        }
        let largest = able.iter().map(|d| d.memory_bytes).max().unwrap_or(0);
        if largest < block.memory() {
            return Err(no_device(block, format!("it needs {} bytes (weights and activations) and the largest device that runs ONNX Runtime has {largest}", block.memory())));
        }
    }
    Ok(())
}

/// The tolerance a split with a fallback block is equal to one device within: `|got - expected| <= 1e-4 * (1 +
/// |expected|)`, the measure of a whole model against ONNX Runtime.
pub const TOLERANCE: (u128, u128) = (1, 10_000);

/// The figures of the decision `W_FALLBACK`.
fn evidence(blocks: usize, nodes: usize) -> Vec<(String, String)> {
    vec![("blocks".to_string(), blocks.to_string()), ("nodes".to_string(), nodes.to_string()), ("tolerance".to_string(), format!("{}/{}", TOLERANCE.0, TOLERANCE.1))]
}

/// Whether the plan says with one `W_FALLBACK`, and with its own figures, that ONNX Runtime runs parts of the model, and
/// says nothing of it when there are none.
pub(crate) fn is_said(plan: &crate::plan::PartitionPlan) -> bool {
    let said: Vec<&Vec<(String, String)>> = plan.decisions.iter().filter(|d| d.rule == crate::error::WarningCode::Fallback.as_str()).map(|d| &d.evidence).collect();
    let nodes = plan.fallback_blocks.iter().map(|b| b.nodes.len()).sum();
    match said[..] {
        [] => plan.fallback_blocks.is_empty(),
        [figures] => !plan.fallback_blocks.is_empty() && *figures == evidence(plan.fallback_blocks.len(), nodes),
        _ => false,
    }
}

/// Writes the blocks into a plan made for a graph in which unit `blocks[k].0` stands for block `blocks[k].1`:
/// `fallback_blocks` with the device each was placed on, the guarantee of equivalence as a tolerance
/// ([`TOLERANCE`]), and a decision `W_FALLBACK`. Returns the warning to print, or `None` without blocks (the plan
/// is then untouched).
pub fn record(partitioned: &mut crate::plan::Partitioned, blocks: &[(u64, FallbackBlock)]) -> SplitResult<Option<crate::error::Warning>> {
    if blocks.is_empty() {
        return Ok(None);
    }
    let mut records = Vec::with_capacity(blocks.len());
    for (unit, block) in blocks {
        let device = partitioned.matching.device.get(*unit as usize).and_then(|&d| partitioned.supply.devices.get(d));
        let Some(device) = device else {
            return Err(SplitError::plan_invalid("REQ-OPC-3", "fallback_blocks", format!("unit {unit} of a fallback block is not a unit of the plan")));
        };
        if !device.sensors.contains(&crate::matching::runtime_capability(RUNTIME)) {
            return Err(no_device(block, format!("the split put it on device {}, which does not run ONNX Runtime", device.id)));
        }
        records.push(crate::plan::FallbackRecord {
            unit: *unit,
            nodes: block.nodes.iter().map(|&n| n as u64).collect(),
            node_names: block.node_names.clone(),
            operators: block.operators.clone(),
            device: device.id.clone(),
        });
    }
    let operators: BTreeSet<String> = blocks.iter().flat_map(|b| b.1.operators.iter().cloned()).collect();
    let nodes: usize = blocks.iter().map(|b| b.1.nodes.len()).sum();
    let text = format!(
        "{} part(s) of the model ({nodes} node(s); operators {}) have no implementation of Dyne's own and are run by ONNX Runtime: the split equals one device within a tolerance, not bit for bit.",
        blocks.len(),
        operators.iter().cloned().collect::<Vec<_>>().join(", ")
    );
    let plan = &mut partitioned.plan;
    plan.fallback_blocks = records;
    plan.guarantees.equivalence = "tolerance".to_string();
    plan.guarantees.equivalence_reference = None;
    plan.guarantees.equivalence_tolerance = crate::matching::Ratio::new(TOLERANCE.0, TOLERANCE.1);
    plan.decisions.push(crate::plan::Decision {
        interface: None,
        rule: crate::error::WarningCode::Fallback.as_str().to_string(),
        source: vec!["equation".to_string(), "device".to_string()],
        evidence: evidence(blocks.len(), nodes),
        alternatives: Vec::new(),
        text: text.clone(),
    });
    let details = Json::object([("blocks", Json::UInt(blocks.len() as u64)), ("operators", Json::strings(operators.iter()))]);
    Ok(Some(crate::error::Warning::new(crate::error::WarningCode::Fallback, text, details)))
}

/// [`crate::plan::partition_graph`] for a graph with fallback blocks: the required rule is checked first
/// ([`check_placement`]), the graph is split (the units of the blocks carry `requires`, so the matcher places
/// them only on devices that run ONNX Runtime), and the blocks are written into the plan ([`record`]).
pub fn partition(
    graph: &crate::coupling::CouplingGraph,
    blocks: &[(u64, FallbackBlock)],
    devices: &crate::device_map::DeviceMapInput,
    settings: &crate::matching::Settings,
    provenance: &crate::plan::Provenance,
    options: &crate::plan::PlanOptions,
) -> SplitResult<(crate::plan::Partitioned, Option<crate::error::Warning>)> {
    if options.task == "train" && !blocks.is_empty() {
        return Err(with_reason(SplitError::unsupported_op(blocks.iter().flat_map(|b| b.1.operators.iter().map(|op| UnsupportedOp { op: op.clone(), count: 1, first_node: b.1.node_names.first().cloned().unwrap_or_default(), first_node_index: b.1.nodes.first().copied().unwrap_or(0) as u64 }))), "the model is to be trained, and a part run by ONNX Runtime cannot be trained"));
    }
    for (unit, _) in blocks {
        if graph.units().get(*unit as usize).is_none_or(|u| u.requires.as_deref() != Some(RUNTIME)) {
            return Err(SplitError::bad_input(format!("graph.units[{unit}]"), "the unit of a fallback block must require the runtime onnxruntime"));
        }
    }
    check_placement(blocks, &devices.resource()?.graph())?;
    let mut partitioned = crate::plan::partition_graph(graph, devices, settings, provenance, options)?;
    let warning = record(&mut partitioned, blocks)?;
    Ok((partitioned, warning))
}
