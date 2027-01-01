//! Conversion without training: the Jacobian of a linear model, cut out (issue #561).
//!
//! When the original model is linear, `y = A x + b`, and its Jacobian `A` is zero outside the halo (place `i`
//! reads only places at most `halo` steps away in the place graph), the converted model's weights are the entries
//! of `A`: `phi` multiplies the neighbour's value by `A[i][j]`, `psi` adds the place's own term, the value from
//! outside the domain (`b[i]`) and the correction. Nothing is trained.
//!
//! **Shared weights.** If the coefficient of a neighbour depends only on where the neighbour is as seen from the
//! place, every place can use the same weights. Two forms are tried, in this order:
//!
//! - *plain*: `y_i = d u_i + Σ_j c(rel_ij) u_j`, when the diagonal `A[i][i]` is the same at every place;
//! - *difference*: `y_i = d u_i + Σ_j c(rel_ij) (u_j − u_i)`, when `A[i][i] + Σ_j A[i][j]` is the same at every
//!   place up to the rounding of the stored numbers. This is the case of a stencil whose boundary is the absence
//!   of a neighbour (an insulated wall): a place on the boundary has fewer terms, not other weights.
//!
//! Otherwise every place keeps its own weights.
//!
//! With several values per place every coefficient above is a matrix (outputs of the place by inputs of the
//! place), and "the same" means the same matrix.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;

use mlp_core::ACT_NONE;

use crate::dense::Network;
use crate::num::Format;
use crate::sn::model::{LinearWeights, Local, Term, Weights};
use crate::sn::places::{PlaceGraph, Places};

/// A linear model `y = A x + b`. With `values_in` input values and `values_out` output values per place, input
/// element `p * values_in + c` is value `c` of place `p`, and likewise for outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearModel {
    pub format: Format,
    /// The number of input elements.
    pub inputs: usize,
    /// `rows[i]`: the non-zero entries `(j, A[i][j])` of row `i`, in increasing order of `j`.
    pub rows: Vec<Vec<(usize, f64)>>,
    pub constant: Vec<f64>,
}

impl LinearModel {
    /// From a square dense matrix `a[i * n + j]` and the constant term.
    pub fn from_dense(format: Format, n: usize, a: &[f64], constant: &[f64]) -> LinearModel {
        LinearModel::from_matrix(format, n, n, a, constant)
    }

    /// From a dense matrix of `outputs` rows and `inputs` columns, `a[i * inputs + j]`, and the constant term.
    pub fn from_matrix(format: Format, outputs: usize, inputs: usize, a: &[f64], constant: &[f64]) -> LinearModel {
        let rows = (0..outputs).map(|i| (0..inputs).filter(|&j| a[i * inputs + j] != 0.0).map(|j| (j, a[i * inputs + j])).collect()).collect();
        LinearModel { format, inputs, rows, constant: constant.to_vec() }
    }

    /// The linear model a network is, if it is one: a single layer without activation and without clipping.
    pub fn of_network(net: &Network) -> Option<LinearModel> {
        match net.layers.as_slice() {
            [l] if l.act == ACT_NONE && net.clip.is_none() => Some(LinearModel::from_matrix(net.arithmetic.format, l.n_out, l.n_in, &l.w, &l.bias)),
            _ => None,
        }
    }

    /// Takes the model to `format`: every coefficient is rounded to it once.
    pub fn round_to(&mut self, format: Format) {
        self.format = format;
        for x in self.rows.iter_mut().flatten().map(|(_, a)| a).chain(self.constant.iter_mut()) {
            *x = format.round(*x);
        }
    }

    /// The number of output elements.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// `A x + b` in the model's format, each row's sum in increasing order of `j`, then the constant.
    pub fn eval(&self, x: &[f64]) -> Vec<f64> {
        let n = self.format;
        self.rows.iter().zip(&self.constant).map(|(row, &b)| n.add(n.sum_products(row.iter().map(|&(j, a)| (a, n.round(x[j])))), b)).collect()
    }

    /// The values per place of a model over `places` places: `(inputs, outputs)`, if they divide evenly.
    pub fn values_per_place(&self, places: usize) -> Option<(usize, usize)> {
        (places > 0 && self.inputs % places == 0 && self.len() % places == 0 && self.inputs > 0 && !self.is_empty()).then(|| (self.inputs / places, self.len() / places))
    }

    /// The block of the Jacobian from place `j` to place `i`: `values_out` rows of `values_in` entries.
    fn block(&self, i: usize, j: usize, ci: usize, co: usize) -> Vec<f64> {
        let mut m = vec![0.0; co * ci];
        for o in 0..co {
            for &(e, a) in &self.rows[i * co + o] {
                if e / ci == j {
                    m[o * ci + e % ci] = a;
                }
            }
        }
        m
    }

    /// Whether the Jacobian is zero outside the neighbours of `graph`: every entry joins a place with itself or
    /// with a place connected to it.
    pub fn zero_outside(&self, graph: &PlaceGraph) -> bool {
        let Some((ci, co)) = self.values_per_place(graph.len()) else { return false };
        self.rows.iter().enumerate().all(|(e, row)| row.iter().all(|&(f, _)| f / ci == e / co || graph.adj[e / co].binary_search(&(f / ci)).is_ok()))
    }

    /// How far the model reads: the largest number of steps in `graph` between a place and a place it reads
    /// (`None` if it reads a place that cannot be reached, or the model does not fit the places).
    pub fn reach(&self, graph: &PlaceGraph) -> Option<u32> {
        let (ci, co) = self.values_per_place(graph.len())?;
        let mut most = 0;
        for i in 0..graph.len() {
            let read: Vec<usize> = (0..co).flat_map(|o| self.rows[i * co + o].iter().map(|&(f, _)| f / ci)).filter(|&j| j != i).collect();
            if read.is_empty() {
                continue;
            }
            let dist = graph.distances(i);
            for j in read {
                most = most.max(dist[j]?);
            }
        }
        Some(most)
    }
}

fn same_rel(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x == y)
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The weights of place `i` alone: its rows of the Jacobian. `None` if two of its neighbours with different
/// coefficients are at the same relative position (the form cannot tell them apart).
pub(crate) fn of_place(model: &LinearModel, places: &Places, graph: &PlaceGraph, i: usize, ci: usize, co: usize) -> Option<LinearWeights> {
    let mut terms: Vec<Term> = Vec::new();
    for &j in &graph.adj[i] {
        let rel = places.relative(i, j);
        let c = model.block(i, j, ci, co);
        match terms.iter().find(|t| same_rel(t.rel, rel)) {
            Some(t) if !same_bits(&t.neighbor, &c) => return None,
            Some(_) => {}
            None => terms.push(Term { rel, own: vec![0.0; co * ci], neighbor: c }),
        }
    }
    Some(LinearWeights { own: model.block(i, i, ci, co), terms })
}

/// How the weights of a conversion without training are shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedForm {
    Plain,
    Difference,
}

/// The weights every place can share, if the stencil and its coefficients are the same at every place.
fn shared(model: &LinearModel, places: &Places, graph: &PlaceGraph, ci: usize, co: usize) -> Option<(LinearWeights, SharedForm)> {
    let n = graph.len();
    // the coefficient of a neighbour by its relative position, the same at every place
    let mut terms: Vec<Term> = Vec::new();
    for i in 0..n {
        for &j in &graph.adj[i] {
            let rel = places.relative(i, j);
            let c = model.block(i, j, ci, co);
            match terms.iter().find(|t| same_rel(t.rel, rel)) {
                Some(t) if !same_bits(&t.neighbor, &c) => return None,
                Some(_) => {}
                None => terms.push(Term { rel, own: vec![0.0; co * ci], neighbor: c }),
            }
        }
    }
    let diag: Vec<Vec<f64>> = (0..n).map(|i| model.block(i, i, ci, co)).collect();
    if diag.iter().all(|d| same_bits(d, &diag[0])) {
        return Some((LinearWeights { own: diag[0].clone(), terms }, SharedForm::Plain));
    }
    // difference form: the diagonal plus the row's other blocks, the same at every place up to rounding (it
    // needs as many outputs as inputs per place). The value kept is that of the first place with the most
    // neighbours.
    if ci != co {
        return None;
    }
    let row_sum = |i: usize| -> Vec<f64> {
        let mut d = diag[i].clone();
        for &j in &graph.adj[i] {
            for (x, y) in d.iter_mut().zip(model.block(i, j, ci, co)) {
                *x += y;
            }
        }
        d
    };
    let most = (0..n).map(|i| graph.adj[i].len()).max().unwrap_or(0);
    let d = row_sum((0..n).find(|&i| graph.adj[i].len() == most)?);
    let ulp = match model.format {
        Format::F32 => f64::from(f32::EPSILON),
        Format::F64 => f64::EPSILON,
    };
    let scale = diag.iter().flatten().fold(1.0f64, |m, v| m.max(v.abs()));
    let close = (0..n).all(|i| row_sum(i).iter().zip(&d).all(|(x, y)| (x - y).abs() <= 4.0 * ulp * scale * (graph.adj[i].len() + 1) as f64));
    if !close {
        return None;
    }
    let n_fmt = model.format;
    for t in terms.iter_mut() {
        t.own = t.neighbor.iter().map(|&c| n_fmt.round(-c)).collect();
    }
    Some((LinearWeights { own: d.iter().map(|&v| n_fmt.round(v)).collect(), terms }, SharedForm::Difference))
}

/// The weights of a conversion without training, or `None` when the form cannot hold this model's Jacobian.
/// `share`: `Some(true)` asks for shared weights (and gives `None` if the stencil is not the same everywhere),
/// `Some(false)` for one set per place, `None` for shared weights where the stencil and its coefficients are the
/// same at every place.
pub fn weights(model: &LinearModel, places: &Places, graph: &PlaceGraph, share: Option<bool>) -> Option<(Local, Option<SharedForm>)> {
    let (ci, co) = model.values_per_place(graph.len())?;
    if share != Some(false) {
        if let Some((w, form)) = shared(model, places, graph, ci, co) {
            return Some((Local::Shared(Weights::Linear(w)), Some(form)));
        }
        if share == Some(true) {
            return None;
        }
    }
    let per: Option<Vec<Weights>> = (0..graph.len()).map(|i| of_place(model, places, graph, i, ci, co).map(Weights::Linear)).collect();
    per.map(|w| (Local::PerPlace(w), None))
}
