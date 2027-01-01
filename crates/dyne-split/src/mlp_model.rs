//! A multilayer perceptron of mlp-core as a [`VertexModel`] (issue #391): one vertex per input and per neuron,
//! one step per layer.
//!
//! Neuron `j` of layer `l` computes `act((Σ_{i ascending} W[j][i]·x_i) + b_j)`, with the output clip on the last
//! layer: the same operations in the same order as mlp-core's own inference (`Mlp::eval_point`). So every split of
//! the network's graph ([`crate::build::mlp`]) gives exactly mlp-core's bits. After `layers` steps the output
//! layer's vertices hold the network's output; [`MlpVertices::output`] reads them from a run.
//!
//! A row of a layer is never split between devices (its sum stays whole), which is what keeps the result
//! bit-exact (condition B1 of `docs/2026-12-12-bit-exact-conditions.md`). [`crate::build::mlp_rows`] gives splits
//! by rows. Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-16.

use std::vec::Vec;

use mlp_core::{activate, clip_value, Mlp};

use crate::build::mlp_offsets;
use crate::exec::{ExchangeTable, Flow, VertexModel};

/// An mlp-core network and one input vector, vertex by vertex.
pub struct MlpVertices<'a> {
    m: &'a Mlp,
    x: Vec<f64>,
    widths: Vec<usize>,
    off: Vec<usize>,
    /// Leave out the terms whose weight is exactly zero (they are then not read).
    prune_zero_weights: bool,
    /// Compute a layer's rows only in the step in which the layer below is final.
    once: bool,
}

impl<'a> MlpVertices<'a> {
    /// The network `m` (loaded) applied to the input `x` (`m.n_in()` values).
    pub fn new(m: &'a Mlp, x: Vec<f64>) -> Self {
        assert!(m.is_ready(), "the network is not loaded");
        assert_eq!(x.len(), m.n_in(), "one value per input");
        let widths = Self::widths_of(m);
        let off = mlp_offsets(&widths);
        MlpVertices { m, x, widths, off, prune_zero_weights: false, once: false }
    }

    /// The same network with the terms of weight exactly zero left out of every row's sum: the inputs of those
    /// terms are not read, so it runs on the coupling graph `entries::mlp_with` makes with `prune_zero_weights`.
    /// On one device and split it is the same model, so the two give the same bits; against the unpruned network
    /// the bits can differ only where an input is not finite or a sum's sign of zero matters.
    pub fn pruned(mut self) -> Self {
        self.prune_zero_weights = true;
        self
    }

    /// The same network with every row computed once, in the step of its layer, instead of in every step from values
    /// that are not final yet. The values after [`Self::steps`] steps are the same, and with
    /// [`Self::each_value_once`] every value is sent once.
    pub fn layer_by_layer(mut self) -> Self {
        self.once = true;
        self
    }

    /// `table` for one inference of [`Self::layer_by_layer`]: every value is sent in the one step in which the layer
    /// above reads it, so one inference sends what the table sends in one step.
    pub fn each_value_once(&self, table: &ExchangeTable) -> ExchangeTable {
        let mut flows = Vec::new();
        for f in &table.flows {
            for l in 0..self.widths.len() - 1 {
                let units: Vec<usize> = f.units.iter().copied().filter(|&u| self.at(u).0 == l).collect();
                if !units.is_empty() {
                    flows.push(Flow { units, period_steps: self.steps(), phase_steps: l as u64, ..f.clone() });
                }
            }
        }
        ExchangeTable { flows, ..table.clone() }
    }

    /// The layer widths of `m`, inputs first: the argument of [`crate::build::mlp`] and
    /// [`crate::build::mlp_rows`].
    pub fn widths_of(m: &Mlp) -> Vec<usize> {
        let mut w = std::vec![m.n_in()];
        w.extend((0..m.n_layers()).map(|l| m.layer(l).n_out));
        w
    }

    /// The layer widths, inputs first.
    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// Steps for one inference: one per layer.
    pub fn steps(&self) -> u64 {
        (self.widths.len() - 1) as u64
    }

    /// The network's output from the vertex values of a run of [`Self::steps`] steps.
    pub fn output<'v>(&self, values: &'v [f64]) -> &'v [f64] {
        let l = self.widths.len() - 1;
        &values[self.off[l]..self.off[l] + self.widths[l]]
    }

    /// (layer, row) of vertex v (layer 0 = the inputs).
    fn at(&self, v: usize) -> (usize, usize) {
        let l = self.off.iter().rposition(|&o| o <= v).expect("a vertex of the network");
        (l, v - self.off[l])
    }
}

impl VertexModel for MlpVertices<'_> {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        let (l, j) = self.at(v);
        if l == 0 {
            self.x[j]
        } else {
            0.0
        }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, step: u64, own: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let (l, j) = self.at(v);
        if l == 0 || (self.once && l as u64 != step + 1) {
            return *own;
        }
        let ly = self.m.layer(l - 1);
        let w_row = ly.w_off + j * ly.n_in;
        let mut acc = 0.0f64;
        for i in 0..ly.n_in {
            let w = self.m.param(w_row + i);
            if self.prune_zero_weights && w == 0.0 {
                continue;
            }
            acc += w * input(self.off[l - 1] + i);
        }
        acc += self.m.param(ly.w_off + ly.n_in * ly.n_out + j);
        let y = activate(ly.act, acc);
        match self.m.clip() {
            Some((lo, hi)) if l == self.widths.len() - 1 => clip_value(y, lo, hi),
            _ => y,
        }
    }
}
