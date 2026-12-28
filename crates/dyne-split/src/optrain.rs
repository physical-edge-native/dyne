//! What a model of operators keeps while it is trained (issue #561, REQ-TASK-1): the memory side of
//! [`crate::opcoupling::coupling_graph`] with `train`, as [`crate::train::training_unit_memory`] counts it for
//! dense networks.
//!
//! [`training_coupling`] returns the coupling graph of a training step: the work is the forward and the backward
//! computation ([`crate::opcoupling::Options::train`]), and a unit's memory is
//!
//! - what it keeps for inference: every value it computes or receives as input, and the stored numbers only it
//!   reads. A training step keeps all of these values until the backward pass has used them. The batch is the
//!   first dimension of the model's tensors, so the values of every sample are already counted;
//! - one error term per kept value of the model's format (the gradient of the loss by that value, held while the
//!   backward pass goes through it; indices have none);
//! - for every stored number in its memory that the step updates: its gradient, and the optimizer's state (none
//!   for stochastic gradient descent, one value for momentum, two for Adam).
//!
//! A stored tensor that several units read (a convolution's kernel) stays a shared block: a part that has a unit
//! reading it keeps it once, and in training with its gradient and the optimizer's state when the step updates it
//! ([`crate::opcoupling::SharedParams::bytes`] is that whole amount in the result). The gradient of a shared
//! tensor is summed from the parts that read it; where that sum is held is the same amount on each of them.
//!
//! [`training_memory`] is the whole model's amount by kind, without any split.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::format;
use std::vec;
use std::vec::Vec;

use crate::coupling::{Coupling, CouplingGraph, Kind, Sends, Timescale, UnitId};
use crate::error::{SplitError, SplitResult};
use crate::opcoupling::{coupling_graph, coupling_graph_with_blocks, OpCoupling, Options, UnitSends};
use crate::opgraph::OpGraph;
use crate::rational::Rational;
use crate::train::{Optimizer, TrainingMemory};

/// The coupling graph of one training step of `g` with `optimizer`: [`coupling_graph`] with `train`, the memory of
/// training in the units and in the shared blocks, and the couplings of the backward pass ([`with_backward`]). See the
/// module documentation. `options.train` is taken as set.
pub fn training_coupling(g: &OpGraph, options: &Options, optimizer: Optimizer) -> SplitResult<OpCoupling> {
    with_training_memory(g, options, optimizer, false)
}

/// [`training_coupling`] with the convolutions' couplings held as blocks
/// ([`crate::opcoupling::coupling_graph_with_blocks`]). It has no couplings of the backward pass: listed one by one
/// they would be as many as the blocks save.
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
        let (values, params) = (c.unit_values[u.id as usize], c.unit_params[u.id as usize]);
        u.memory += b * values + b * params * per_param;
    }
    for s in c.shared.iter_mut() {
        if s.trainable {
            s.bytes *= 1 + per_param;
        }
    }
    let (couplings, sends) = if blocks { (c.graph.couplings().to_vec(), c.graph.sends().to_vec()) } else { with_backward(&mut c, b)? };
    c.graph = CouplingGraph::with_blocks(c.graph.fields().to_vec(), units, couplings, c.graph.blocks().to_vec())
        .and_then(|g| g.with_shared(crate::opcoupling::shared_weights(&c.shared)))
        .and_then(|g| g.with_sends(sends))
        .map_err(|e| SplitError::bad_input(e.place, e.reason))?;
    Ok(c)
}

/// The couplings of a training step and what its units send: those of the forward pass, and for every pair of units
/// the gradient terms one gives the other ([`OpCoupling::terms`]), `bytes` each. That is the reverse of a coupling whose
/// values take a gradient, and a coupling between two units that use the same parameter, towards the one that adds
/// its gradient. A term is a number of its own for each receiver, so every unit that gives terms is listed in
/// [`OpCoupling::sends`]. The updated parameters sent back after the step are not in it.
fn with_backward(c: &mut OpCoupling, bytes: u64) -> SplitResult<(Vec<Coupling>, Vec<Sends>)> {
    // the forward values of a unit by who reads them; for a unit that is not listed the sets of its couplings form
    // a chain, so the values between two sizes are read by all couplings of the larger size and above
    let mut entries: BTreeMap<(UnitId, Vec<UnitId>), u64> = BTreeMap::new();
    let listed: BTreeSet<UnitId> = c.sends.iter().map(|s| s.src).collect();
    for s in &c.sends {
        entries.insert((s.src, s.readers.clone()), s.bytes);
    }
    let giving: BTreeSet<UnitId> = c.terms.iter().map(|t| t.0).collect();
    let mut couplings: BTreeMap<(UnitId, UnitId), Coupling> = c.graph.couplings().iter().map(|e| ((e.src, e.dst), e.clone())).collect();
    for of_unit in c.graph.couplings().chunk_by(|a, b| a.src == b.src).filter(|u| giving.contains(&u[0].src) && !listed.contains(&u[0].src)) {
        let sizes: BTreeSet<u64> = of_unit.iter().map(|e| e.bytes).filter(|&b| b > 0).collect();
        let mut below = 0;
        for size in sizes {
            let mut readers: Vec<UnitId> = of_unit.iter().filter(|e| e.bytes >= size).map(|e| e.dst).collect();
            readers.sort_unstable();
            entries.insert((of_unit[0].src, readers), size - below);
            below = size;
        }
    }
    for &(from, to, n) in &c.terms {
        *entries.entry((from, vec![to])).or_insert(0) += n * bytes;
        // as strong as the coupling it goes back along; without one, a term counts 1, as a value read without a weight
        let strength = c.graph.coupling(to, from).map_or(Rational::from_int(n), |e| e.strength());
        match couplings.entry((from, to)) {
            Entry::Vacant(v) => {
                v.insert(Coupling::new(from, to, strength, Timescale::Inf, Kind::Info, n * bytes));
            }
            Entry::Occupied(mut o) => {
                let e = o.get_mut();
                let sum = e.strength().checked_add(strength).ok_or_else(|| SplitError::bad_input(format!("coupling ({from}, {to})"), "the sum of the strengths does not fit an exact rational of 128 bits"))?;
                *e = Coupling::new(from, to, sum, Timescale::Inf, Kind::Info, e.bytes + n * bytes);
            }
        }
    }
    c.sends = entries.into_iter().map(|((src, readers), bytes)| UnitSends { src, bytes, readers }).collect();
    let sends = c.sends.iter().map(|s| Sends::of_units(s.src, s.bytes, s.readers.iter().copied())).collect();
    Ok((couplings.into_values().collect(), sends))
}

/// What the whole model keeps in one training step, in bytes, by kind: weights (the stored numbers the step
/// updates), their gradients, the optimizer's state, the kept values (every input and every operator's result,
/// the batch included in their shapes), and the error terms of the backward pass (one per kept value of the
/// model's format). Stored numbers the step does not update (indices, constants) are not in it; they are in the
/// units' memory of [`training_coupling`].
pub fn training_memory(g: &OpGraph, optimizer: Optimizer) -> TrainingMemory {
    let b = g.format.bytes();
    let weights = b * g.param_count();
    let mut kept: Vec<(u64, bool)> = g.inputs.iter().map(|&v| (g.values[v].len() as u64, g.values[v].int)).collect();
    kept.extend(g.nodes.iter().map(|n| (g.values[n.out].len() as u64, g.values[n.out].int)));
    TrainingMemory {
        weights,
        gradients: weights,
        optimizer_state: weights * optimizer.state_per_weight(),
        activations: kept.iter().map(|&(n, int)| n * if int { 8 } else { b }).sum(),
        backward_pass: kept.iter().filter(|k| !k.1).map(|k| k.0 * b).sum(),
    }
}
