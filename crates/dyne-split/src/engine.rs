//! What computes a device's share of a model in place of Dyne's own arithmetic, for example a GPU (issue #600).
//!
//! A runner goes through the nodes of a model in order, and a device waits where it needs values of another one. The nodes
//! between two such waits are a [`Stretch`]: the device can compute them at once, without the runner. An [`Engine`] is
//! given stretches to load, computes them as often as there are inputs, and gives them back when the part is put away.
//!
//! The runner keeps what it had to do: it cuts the nodes ([`cut`]), holds the values, sends and receives, and decides when
//! parts are loaded. It hands over the elements that [`Engine::reads`] lists and takes those of [`Stretch::gives`].
//! Sending what a stretch computed only when all of it is there cannot make two devices wait for each other: a stretch
//! ends where its device receives something.
//!
//! An engine other than Dyne's own arithmetic does not give its bits. The plan of a run with one states a tolerance
//! ([`crate::plan::Guarantees::backend`]).
//!
//! Needs the `std` feature (on by default). Written by an AI assistant (Claude Code), 2027-01-01.

use std::string::String;
use std::vec::Vec;

use std::boxed::Box;

use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::onnx_run::Tensor;
use crate::opgraph::{OpGraph, ValueId};
use crate::rational::Rational;
use crate::template::Boundary;

/// Elements `.0 .. .1` of a value.
pub type Run = (usize, usize);

/// Some elements of one value that is given or computed (never of a view or a stored tensor), as runs in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    pub value: ValueId,
    pub elements: Vec<Run>,
}

impl Share {
    pub fn len(&self) -> usize {
        self.elements.iter().map(|r| r.1 - r.0).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Nodes that a device computes without waiting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stretch {
    /// The nodes `nodes.0 .. nodes.1` of the model.
    pub nodes: (usize, usize),
    /// What the device computes of each of them, in their order; nothing of some.
    pub computes: Vec<Vec<Run>>,
    /// What of that others need: elements that another device reads, at whatever node, elements that this device reads after
    /// the stretch, and outputs of the model. Each value once, in increasing number, and none without elements.
    pub gives: Vec<Share>,
}

/// The number an engine gives a loaded stretch.
pub type Loaded = usize;

pub trait Engine: Send {
    /// The device and the program, for the report of a run.
    fn name(&self) -> String;

    /// The word the plan records (`guarantees.equivalence.backend`); `None` if the results have the bits of Dyne's own
    /// arithmetic.
    fn plan_name(&self) -> Option<String>;

    /// How far its results may be from those of Dyne's own arithmetic in this format: `|got - cpu| <= t * (1 + |cpu|)`;
    /// `None` if they are the same bits.
    fn tolerance(&self, format: Format) -> Option<Rational>;

    /// Reads the stored numbers the stretch needs and prepares it.
    fn load(&mut self, g: &OpGraph, stretch: &Stretch) -> SplitResult<Loaded>;

    /// The values a loaded stretch needs and does not compute.
    fn reads(&self, loaded: Loaded) -> &[Share];

    /// Computes it: `given[k]` holds the elements of `reads()[k]` one after another, and the result those of the stretch's
    /// `gives`, each as a tensor of one dimension.
    fn compute(&mut self, loaded: Loaded, given: &[Tensor]) -> SplitResult<Vec<Tensor>>;

    /// Gives back what the stretch takes of the device's memory. Its number is not used again.
    fn unload(&mut self, loaded: Loaded) -> SplitResult<()>;
}

/// A physics problem on a grid as a [`GridEngine`] needs it: a built-in solver in flux form (heat, wave, vibration) with one
/// coefficient, on a grid that is cut into slabs along its last axis ([`crate::grid_turns`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub format: Format,
    /// The number of axes, 1 to 3, and the points along each that is not cut (1 for one that is not there).
    pub axes: usize,
    pub dims: (usize, usize),
    /// The points along the last axis: the layers.
    pub layers: usize,
    pub boundary: Boundary,
    /// The step's coefficient; a step of wave and vibration needs the values one step before too, except for the first
    /// step of the run, which takes half the coefficient.
    pub k: f64,
    pub leapfrog: bool,
}

/// Layers of a grid that are loaded, and what is to be computed of them.
pub struct Slab<'a> {
    /// The grid's layer that the first one is (below 0 and beyond the end in a periodic grid), and their number.
    pub first: isize,
    pub count: usize,
    /// They are the whole grid. Otherwise there are as many layers on each side of `keep` as steps, or the grid's edge.
    pub whole: bool,
    /// The layers to give back, by their number in the slab.
    pub keep: (usize, usize),
    /// The values, and for `leapfrog` those one step before (otherwise empty).
    pub now: &'a [f64],
    pub before: &'a [f64],
    /// Per point whether it is solid; empty if none is.
    pub solid: &'a [bool],
    /// The number of the first step, and how many.
    pub step: u64,
    pub steps: u64,
}

/// Computes the steps of slabs in place of Dyne's own arithmetic.
pub trait GridEngine: Send {
    /// As [`Engine::name`], [`Engine::plan_name`] and [`Engine::tolerance`].
    fn name(&self) -> String;
    fn plan_name(&self) -> Option<String>;
    fn tolerance(&self, format: Format) -> Option<Rational>;

    /// The values of the layers `keep` after the steps, and for `leapfrog` those one step before (otherwise empty).
    fn advance(&mut self, slab: &Slab<'_>) -> SplitResult<(Vec<f64>, Vec<f64>)>;
}

/// What makes the engines of a program: from what the user wrote after `--engine`.
pub trait Engines {
    /// For the parts of an ONNX model in a format.
    fn network(&mut self, wanted: &str, format: Format) -> SplitResult<Box<dyn Engine>>;
    /// For the slabs of a grid.
    fn grid(&mut self, wanted: &str, grid: &Grid) -> SplitResult<Box<dyn GridEngine>>;
}

/// A program without engines.
pub struct NoEngines;

impl Engines for NoEngines {
    fn network(&mut self, wanted: &str, _format: Format) -> SplitResult<Box<dyn Engine>> {
        Err(none(wanted))
    }
    fn grid(&mut self, wanted: &str, _grid: &Grid) -> SplitResult<Box<dyn GridEngine>> {
        Err(none(wanted))
    }
}

fn none(wanted: &str) -> SplitError {
    SplitError::bad_input("--engine", std::format!("this program computes with Dyne's own arithmetic only, not with {wanted}: the program `dyne-gpu` (crates/dyne-gpu) takes the same commands and has engines"))
}

/// The nodes `nodes.0 .. nodes.1` cut after every node of whose value the device receives some elements
/// (`receives(node)`).
pub fn cut(nodes: (usize, usize), receives: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut from = nodes.0;
    for k in nodes.0..nodes.1 {
        if receives(k) || k + 1 == nodes.1 {
            out.push((from, k + 1));
            from = k + 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretches_end_where_something_is_received() {
        assert_eq!(cut((2, 9), |k| k == 4 || k == 5), [(2, 5), (5, 6), (6, 9)]);
        assert_eq!(cut((2, 9), |_| false), [(2, 9)]);
        assert_eq!(cut((2, 4), |k| k == 3), [(2, 4)]);
        assert!(cut((3, 3), |_| true).is_empty());
    }
}
