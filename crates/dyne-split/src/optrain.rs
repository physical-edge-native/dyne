//! What a model of operators keeps while it is trained (issue #561, REQ-TASK-1): the memory side of
//! [`crate::opcoupling::coupling_graph`] with `train`, as [`crate::train::training_unit_memory`] counts it for
//! dense networks.
//!
//! [`training_coupling`] returns the coupling graph of a training step: the work is the forward and the backward
//! computation ([`crate::opcoupling::Options::train`]), and a unit's memory is
//!
//! - the stored numbers only it reads;
//! - every value it computes or receives as input, from its computation to the last use in the forward or the backward
//!   pass ([`schedule`]). The batch is the first dimension of the model's tensors, so the values of every sample are
//!   already counted;
//! - one error term per value the model computes in its format (the gradient of the loss by that value). It is held
//!   from the backward computation of the value's last reader to that of the value itself, and then dropped
//!   ([`schedule`]); a device needs room for the most of them at one time. The model's inputs and whole numbers
//!   have none;
//! - for every stored number in its memory that the step updates: its gradient, and the optimizer's state (none
//!   for stochastic gradient descent, one value for momentum, two for Adam).
//!
//! The values and the error terms are the graph's [`CouplingGraph::held`], over the positions of a training step
//! ([`schedule`]); the weights, their gradients and the optimizer's state are in the units' `memory`. A run of the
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

/// One computation of a training step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// A node in the forward pass.
    Forward(usize),
    /// A node once more, for the backward pass.
    Again(usize),
    /// A node in the backward pass (nothing to do for one of whole numbers).
    Backward(usize),
}

/// What a training step computes in which order, and what it holds meanwhile. A position is a task's place in `tasks`,
/// counted from 1; the model's inputs are given at position 0.
///
/// The nodes are computed from the first to the last and then backward from the last to the first. A value is held from its
/// computation to the last task that reads it, forward or backward; the loss, at the
/// first backward task, reads the model's outputs. What the backward pass does not read (the operands of a sum, say) goes
/// in the forward pass. Without recomputation node `k` of `n` is at `k + 1` and, backward, at `2 n - k`.
///
/// With `segments` of 2 or more the nodes are cut into that many runs. Of a run other than the last one only what later runs
/// read is kept; the values its own backward computation reads are computed once more just before it, from what was kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub tasks: Vec<Task>,
    /// Per value: over which positions its numbers are held, both ends included (none for stored tensors and views; two if
    /// it is computed twice).
    pub values: Vec<Vec<(u32, u32)>>,
    /// Per node: over which positions the error terms of its result are held. They are added from the backward computation
    /// of its last reader on (for an output of the model: from the first backward task), and are used up by its own. `None`
    /// for whole numbers.
    pub errors: Vec<Option<(u32, u32)>>,
    /// Per node: whether it is computed twice.
    pub again: Vec<bool>,
    /// How many segments there are: the number asked for, or fewer.
    pub segments: usize,
}

/// The [`Schedule`] of a training step of `g` in `segments` segments (0 and 1: nothing is computed twice). There may be
/// fewer segments than asked for: a model of few nodes has no place for more.
pub fn schedule(g: &OpGraph, segments: usize) -> Schedule {
    let n = g.nodes.len();
    let roots = |of: Vec<usize>| -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        for v in of {
            match &g.values[v].kind {
                Kind::View(map) => out.extend(map.roots()),
                Kind::Const { .. } => {}
                _ => out.push(v),
            }
        }
        out.retain(|&r| !matches!(g.values[r].kind, Kind::Const { .. }));
        out.sort_unstable();
        out.dedup();
        out
    };
    let forward: Vec<Vec<usize>> = g.nodes.iter().map(|node| roots(node.op.operands())).collect();
    let backward: Vec<Vec<usize>> = (0..n).map(|k| if g.values[g.nodes[k].out].int { Vec::new() } else { roots(crate::oprun::backward_reads(g, k)) }).collect();
    let outputs = roots(g.outputs.clone());
    let made = |v: usize| match g.values[v].kind {
        Kind::Node(k) => Some(k),
        _ => None,
    };
    let borders = borders(g, segments, &forward, &backward);
    let runs: Vec<(usize, usize)> = borders.windows(2).map(|w| (w[0], w[1])).collect();
    // from the last run to the first: which nodes are computed again, and which values must stay for that or for the
    // backward computation of a later run
    let mut kept = vec![false; g.values.len()];
    let mut again = vec![false; n];
    for (s, &(first, end)) in runs.iter().enumerate().rev() {
        let mut missing: Vec<usize> = backward[first..end].iter().flatten().copied().collect();
        while let Some(v) = missing.pop() {
            match made(v) {
                Some(k) if k < first => kept[v] = true,
                Some(k) if s + 1 < runs.len() && !kept[v] && !again[k] => {
                    again[k] = true;
                    missing.extend(&forward[k]);
                }
                _ => {}
            }
        }
    }
    let mut tasks: Vec<Task> = (0..n).map(Task::Forward).collect();
    for &(first, end) in runs.iter().rev() {
        tasks.extend((first..end).filter(|&k| again[k]).map(Task::Again));
        tasks.extend((first..end).rev().map(Task::Backward));
    }
    let mut values: Vec<Vec<(u32, u32)>> = vec![Vec::new(); g.values.len()];
    g.inputs.iter().for_each(|&v| values[v].push((0, 1)));
    let mut errors: Vec<Option<(u32, u32)>> = vec![None; n];
    let use_at = |values: &mut Vec<Vec<(u32, u32)>>, v: usize, at: u32| values[v].last_mut().expect("computed before it is read").1 = at;
    for (at, &task) in tasks.iter().enumerate() {
        let at = at as u32 + 1;
        match task {
            Task::Forward(k) | Task::Again(k) => {
                forward[k].iter().for_each(|&v| use_at(&mut values, v, at));
                values[g.nodes[k].out].push((at, at));
            }
            Task::Backward(k) => {
                if at as usize == n + 1 {
                    outputs.iter().for_each(|&v| use_at(&mut values, v, at));
                }
                backward[k].iter().for_each(|&v| use_at(&mut values, v, at));
                let opened = if at as usize == n + 1 { outputs.iter() } else { [].iter() };
                for q in opened.chain(&forward[k]).filter_map(|&v| made(v)).chain([k]) {
                    // (a node of whole numbers gives no terms)
                    let gives = !g.values[g.nodes[k].out].int || outputs.contains(&g.nodes[q].out);
                    if gives && !g.values[g.nodes[q].out].int && errors[q].is_none() {
                        errors[q] = Some((at, at));
                    }
                }
                if let Some(span) = &mut errors[k] {
                    span.1 = at;
                }
            }
        }
    }
    Schedule { tasks, values, errors, again, segments: runs.len() }
}

/// Where the runs of nodes of [`schedule`] begin, and the number of nodes at the end: runs whose backward computations read
/// about the same amount, each begun where the values that cross are the least around there.
fn borders(g: &OpGraph, segments: usize, forward: &[Vec<usize>], backward: &[Vec<usize>]) -> Vec<usize> {
    let n = g.nodes.len();
    let mut out = vec![0];
    if segments >= 2 && n > 0 {
        let bytes = |v: usize| g.values[v].len() as u64 * if g.values[v].int { 8 } else { g.format.bytes() };
        // the bytes of the values computed before a node and read by it or a later one
        let mut last = vec![0; g.values.len()];
        forward.iter().enumerate().for_each(|(k, of)| of.iter().for_each(|&v| last[v] = k));
        let mut crossing = vec![0i128; n + 1];
        for (k, node) in g.nodes.iter().enumerate().filter(|(k, node)| last[node.out] > *k) {
            crossing[k + 1] += i128::from(bytes(node.out));
            crossing[last[node.out] + 1] -= i128::from(bytes(node.out));
        }
        for k in 0..n {
            crossing[k + 1] += crossing[k];
        }
        let mut read = vec![false; g.values.len()];
        backward.iter().flatten().for_each(|&v| read[v] = true);
        let amount = |k: usize| if read[g.nodes[k].out] { u128::from(bytes(g.nodes[k].out)) } else { 0 };
        let all: u128 = (0..n).map(amount).sum();
        let around = n / segments / 6;
        let (mut so_far, mut share) = (0u128, 1u128);
        for k in 0..n {
            so_far += amount(k);
            while share < segments as u128 && so_far * segments as u128 >= all * share {
                let at = (k.saturating_sub(around) + 1..=(k + around + 1).min(n - 1)).min_by_key(|&at| crossing[at]);
                if let Some(at) = at.filter(|at| at > out.last().expect("begins with 0")) {
                    out.push(at);
                }
                share += 1;
            }
        }
    }
    out.push(n);
    out
}

/// What the whole model keeps in one training step, in bytes, by kind: weights (the stored numbers the step
/// updates), their gradients, the optimizer's state, the values ([`schedule`]; the batch is
/// included in their shapes) and the error terms of the backward pass ([`schedule`]), both at the moment at which the two
/// together are the most. Stored numbers the step does not update (indices, constants) are not in it; they are in the
/// units' memory of [`training_coupling`].
pub fn training_memory(g: &OpGraph, optimizer: Optimizer) -> TrainingMemory {
    training_memory_in(g, optimizer, 0)
}

/// [`training_memory`] of a step in `segments` segments ([`schedule`]).
pub fn training_memory_in(g: &OpGraph, optimizer: Optimizer, segments: usize) -> TrainingMemory {
    let b = g.format.bytes();
    let weights = b * g.param_count();
    let (activations, backward_pass) = most_held(g, &schedule(g, segments));
    TrainingMemory {
        weights,
        gradients: weights,
        optimizer_state: weights * optimizer.state_per_weight(),
        activations,
        backward_pass,
    }
}

/// The bytes of values and of error terms held at the moment at which the two together are the most.
fn most_held(g: &OpGraph, plan: &Schedule) -> (u64, u64) {
    // the change at every position
    let mut change = vec![(0i128, 0i128); plan.tasks.len() + 2];
    let bytes = |v: usize| i128::from(g.values[v].len() as u64 * if g.values[v].int { 8 } else { g.format.bytes() });
    for (v, spans) in plan.values.iter().enumerate() {
        for &(first, last) in spans {
            change[first as usize].0 += bytes(v);
            change[last as usize + 1].0 -= bytes(v);
        }
    }
    for (node, span) in g.nodes.iter().zip(&plan.errors) {
        if let &Some((first, last)) = span {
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
