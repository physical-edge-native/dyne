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
//! The couplings are those of the whole step: the values forward, the gradient terms back and the updated numbers
//! that several units read ([`crate::train_traffic`]); with blocks, the forward ones only.
//!
//! [`training_memory`] is the whole model's amount by kind, without any split.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::vec::Vec;

use crate::coupling::CouplingGraph;
use crate::error::{SplitError, SplitResult};
use crate::opcoupling::{coupling_graph, coupling_graph_with_blocks, OpCoupling, Options};
use crate::opgraph::OpGraph;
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
        let (values, params) = (c.unit_values[u.id as usize], c.unit_params[u.id as usize]);
        u.memory += b * values + b * params * per_param;
    }
    for s in c.shared.iter_mut() {
        if s.trainable {
            s.bytes *= 1 + per_param;
        }
    }
    c.graph = CouplingGraph::with_blocks(c.graph.fields().to_vec(), units, c.graph.couplings().to_vec(), c.graph.blocks().to_vec()).and_then(|g| g.with_shared(crate::opcoupling::shared_weights(&c.shared))).and_then(|g| g.with_sends(c.graph.sends().to_vec())).and_then(|g| g.with_weights(c.graph.weights().to_vec())).map_err(|e| SplitError::bad_input(e.place, e.reason))?;
    // what the step sends back and after the update, besides the forward values
    crate::train_traffic::with_training_traffic(c)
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
