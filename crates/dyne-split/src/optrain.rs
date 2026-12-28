//! What a model of operators keeps while it is trained (issue #561, REQ-TASK-1): the memory side of
//! [`crate::opcoupling::coupling_graph`] with `train`, as [`crate::train::training_unit_memory`] counts it for
//! dense networks.
//!
//! [`training_coupling`] returns the coupling graph of a training step: the work is the forward and the backward
//! computation ([`crate::opcoupling::Options::train`]), and a unit's memory is
//!
//! - the stored numbers only it reads;
//! - every value it computes or receives as input, from its computation to the last use in the forward or the backward
//!   pass ([`value_spans`]). The batch is the first dimension of the model's tensors, so the values of every sample are
//!   already counted;
//! - one error term per value the model computes in its format (the gradient of the loss by that value). It is held
//!   from the backward computation of the value's last reader to that of the value itself, and then dropped
//!   ([`error_spans`]); a device needs room for the most of them at one time. The model's inputs and whole numbers
//!   have none;
//! - for every stored number in its memory that the step updates: its gradient, and the optimizer's state (none
//!   for stochastic gradient descent, one value for momentum, two for Adam).
//!
//! The values and the error terms are the graph's [`CouplingGraph::held`], over the positions of a training step
//! ([`error_spans`]); the weights, their gradients and the optimizer's state are in the units' `memory`. A run of the
//! step ([`crate::oprun::sgd_step_split`]) drops the error terms at the same places.
//!
//! A stored tensor that several units read (a convolution's kernel) stays a shared block: a part that has a unit
//! reading it keeps it once, and in training with its gradient and the optimizer's state when the step updates it
//! ([`crate::opcoupling::SharedParams::bytes`] is that whole amount in the result). The gradient of a shared
//! tensor is summed from the parts that read it; where that sum is held is the same amount on each of them.
//!
//! The couplings are those of the whole step: the values forward, the gradient terms back and the updated numbers
//! that several units read ([`crate::train_traffic`]); with blocks, the forward ones only.
//!
//! [`training_memory`] is the whole model's amount by kind, without any split.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::vec;
use std::vec::Vec;

use crate::coupling::CouplingGraph;
use crate::error::{SplitError, SplitResult};
use crate::opcoupling::{coupling_graph, coupling_graph_with_blocks, OpCoupling, Options};
use crate::opgraph::{Kind, OpGraph};
use crate::train::{Optimizer, TrainingMemory};

/// The coupling graph of one training step of `g` with `optimizer`: [`coupling_graph`] with `train`, and the
/// memory of training in the units and in the shared blocks. See the module documentation. `options.train` is
/// taken as set.
pub fn training_coupling(g: &OpGraph, options: &Options, optimizer: Optimizer) -> SplitResult<OpCoupling> {
    with_training_memory(g, options, optimizer, false)
}

/// [`training_coupling`] with the convolutions' couplings held as blocks
/// ([`crate::opcoupling::coupling_graph_with_blocks`]).
pub fn training_coupling_with_blocks(g: &OpGraph, options: &Options, optimizer: Optimizer) -> SplitResult<OpCoupling> {
    with_training_memory(g, options, optimizer, true)
}

fn with_training_memory(g: &OpGraph, options: &Options, optimizer: Optimizer, blocks: bool) -> SplitResult<OpCoupling> {
    let mut options = options.clone();
    options.train = true;
    let mut c = if blocks { coupling_graph_with_blocks(g, &options) } else { coupling_graph(g, &options) }?;
    let b = g.format.bytes();
    let per_param = 1 + optimizer.state_per_weight();
    let mut units = c.graph.units().to_vec();
    for u in units.iter_mut() {
        u.memory += b * c.unit_params[u.id as usize] * per_param;
    }
    for s in c.shared.iter_mut() {
        if s.trainable {
            s.bytes *= 1 + per_param;
        }
    }
    c.graph = CouplingGraph::with_blocks(c.graph.fields().to_vec(), units, c.graph.couplings().to_vec(), c.graph.blocks().to_vec()).and_then(|g| g.with_shared(crate::opcoupling::shared_weights(&c.shared))).and_then(|g| g.with_sends(c.graph.sends().to_vec())).and_then(|g| g.with_weights(c.graph.weights().to_vec())).and_then(|g| g.with_held(c.graph.held().to_vec())).map_err(|e| SplitError::bad_input(e.place, e.reason))?;
    // what the step sends back and after the update, besides the forward values
    crate::train_traffic::with_training_traffic(c)
}

/// The positions of a training step over which the numbers of every value are held; `None` for stored tensors and views. A
/// value is held from its computation (the model's inputs: position 0) to the last computation that reads it, forward or
/// backward ([`crate::oprun::backward_reads`]); the loss, at the start of the backward pass, reads the model's outputs. What
/// the backward pass does not read (the operands of a sum, say) goes in the forward pass. The positions are those of
/// [`error_spans`].
pub fn value_spans(g: &OpGraph) -> Vec<Option<(u32, u32)>> {
    let n = g.nodes.len();
    let mut spans: Vec<Option<(u32, u32)>> = vec![None; g.values.len()];
    g.inputs.iter().for_each(|&v| spans[v] = Some((0, 1)));
    let until = |spans: &mut Vec<Option<(u32, u32)>>, v: usize, at: usize| match &g.values[v].kind {
        Kind::View(map) => map.roots().for_each(|r| spans[r] = spans[r].map(|x| (x.0, x.1.max(at as u32)))),
        _ => spans[v] = spans[v].map(|x| (x.0, x.1.max(at as u32))),
    };
    for (k, node) in g.nodes.iter().enumerate() {
        spans[node.out] = Some((k as u32 + 1, k as u32 + 1));
        node.op.operands().into_iter().for_each(|v| until(&mut spans, v, k + 1));
        if !g.values[node.out].int {
            crate::oprun::backward_reads(g, k).into_iter().for_each(|v| until(&mut spans, v, 2 * n - k));
        }
    }
    g.outputs.iter().for_each(|&v| until(&mut spans, v, n + 1));
    spans
}

/// The positions of a training step over which the error terms of every node's result are held; `None` for whole numbers.
/// The model's inputs are given at position 0, node `k` of `n` is computed at `k + 1` in the forward pass and at `2 n - k`
/// in the backward pass, which goes from the last node to the first. The terms of a value are added from the backward
/// computation of its last reader on (for an output of the model: from the start of the backward pass), and are used up
/// by that of the node that computed it.
pub fn error_spans(g: &OpGraph) -> Vec<Option<(u32, u32)>> {
    let n = g.nodes.len();
    let mut last_reader: Vec<Option<usize>> = vec![None; g.values.len()];
    let roots = |v: usize| -> Vec<usize> {
        match &g.values[v].kind {
            Kind::View(map) => map.roots().collect(),
            _ => vec![v],
        }
    };
    for (k, node) in g.nodes.iter().enumerate() {
        // (a node of whole numbers has no backward computation)
        if !g.values[node.out].int {
            node.op.operands().into_iter().flat_map(roots).for_each(|r| last_reader[r] = Some(k));
        }
    }
    g.outputs.iter().copied().flat_map(roots).for_each(|r| last_reader[r] = Some(n - 1));
    let back = |k: usize| (2 * n - k) as u32;
    g.nodes.iter().enumerate().map(|(k, node)| (!g.values[node.out].int).then(|| (back(last_reader[node.out].unwrap_or(k)), back(k)))).collect()
}

/// What the whole model keeps in one training step, in bytes, by kind: weights (the stored numbers the step
/// updates), their gradients, the optimizer's state, the values ([`value_spans`]; the batch is
/// included in their shapes) and the error terms of the backward pass ([`error_spans`]), both at the moment at which the two
/// together are the most. Stored numbers the step does not update (indices, constants) are not in it; they are in the
/// units' memory of [`training_coupling`].
pub fn training_memory(g: &OpGraph, optimizer: Optimizer) -> TrainingMemory {
    let b = g.format.bytes();
    let weights = b * g.param_count();
    let (activations, backward_pass) = most_held(g);
    TrainingMemory {
        weights,
        gradients: weights,
        optimizer_state: weights * optimizer.state_per_weight(),
        activations,
        backward_pass,
    }
}

/// The bytes of values and of error terms held at the moment at which the two together are the most.
fn most_held(g: &OpGraph) -> (u64, u64) {
    // the change at every position
    let mut change = vec![(0i128, 0i128); 2 * g.nodes.len() + 2];
    let bytes = |v: usize| i128::from(g.values[v].len() as u64 * if g.values[v].int { 8 } else { g.format.bytes() });
    for (v, span) in value_spans(g).into_iter().enumerate() {
        if let Some((first, last)) = span {
            change[first as usize].0 += bytes(v);
            change[last as usize + 1].0 -= bytes(v);
        }
    }
    for (node, span) in g.nodes.iter().zip(error_spans(g)) {
        if let Some((first, last)) = span {
            change[first as usize].1 += bytes(node.out);
            change[last as usize + 1].1 -= bytes(node.out);
        }
    }
    let (mut now, mut most) = ((0i128, 0i128), (0i128, 0i128));
    for c in change {
        now = (now.0 + c.0, now.1 + c.1);
        if now.0 + now.1 > most.0 + most.1 {
            most = now;
        }
    }
    (most.0 as u64, most.1 as u64)
}
