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
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;

use mlp_core::ACT_NONE;

use crate::dense::Network;
use crate::num::Format;
use crate::sn::model::{LinearWeights, Local, Term, Weights};
use crate::sn::places::{PlaceGraph, Places};

/// A linear model `y = A x + b` over the places.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearModel {
    pub format: Format,
    /// `rows[i]`: the non-zero entries `(j, A[i][j])` of row `i`, in increasing order of `j`.
    pub rows: Vec<Vec<(usize, f64)>>,
    pub constant: Vec<f64>,
}

impl LinearModel {
    /// From a dense matrix `a[i * n + j]` and the constant term.
    pub fn from_dense(format: Format, n: usize, a: &[f64], constant: &[f64]) -> LinearModel {
        let rows = (0..n).map(|i| (0..n).filter(|&j| a[i * n + j] != 0.0).map(|j| (j, a[i * n + j])).collect()).collect();
        LinearModel { format, rows, constant: constant.to_vec() }
    }

    /// The linear model a network is, if it is one: a single layer without activation and without clipping, as
    /// many outputs as inputs.
    pub fn of_network(net: &Network) -> Option<LinearModel> {
        match net.layers.as_slice() {
            [l] if l.act == ACT_NONE && l.n_in == l.n_out && net.clip.is_none() => Some(LinearModel::from_dense(net.arithmetic.format, l.n_in, &l.w, &l.bias)),
            _ => None,
        }
    }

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

    fn entry(&self, i: usize, j: usize) -> f64 {
        self.rows[i].iter().find(|&&(k, _)| k == j).map_or(0.0, |&(_, a)| a)
    }

    /// Whether the Jacobian is zero outside the neighbours of `graph`: every entry `A[i][j]` with `j ≠ i` joins
    /// two connected places.
    pub fn zero_outside(&self, graph: &PlaceGraph) -> bool {
        self.rows.iter().enumerate().all(|(i, row)| row.iter().all(|&(j, _)| j == i || graph.adj[i].binary_search(&j).is_ok()))
    }

    /// How far the model reads: the largest number of steps in `graph` between a place and a place it reads
    /// (`None` if it reads a place that cannot be reached).
    pub fn reach(&self, graph: &PlaceGraph) -> Option<u32> {
        let mut most = 0;
        for (i, row) in self.rows.iter().enumerate() {
            if row.iter().all(|&(j, _)| j == i) {
                continue;
            }
            let dist = graph.distances(i);
            for &(j, _) in row {
                most = most.max(dist[j]?);
            }
        }
        Some(most)
    }
}

fn same_rel(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x == y)
}

/// The weights of place `i` alone: its row of the Jacobian. `None` if two of its neighbours with different
/// coefficients are at the same relative position (the form cannot tell them apart).
fn of_place(model: &LinearModel, places: &Places, graph: &PlaceGraph, i: usize) -> Option<LinearWeights> {
    let mut terms: Vec<Term> = Vec::new();
    for &j in &graph.adj[i] {
        let rel = places.relative(i, j);
        let c = model.entry(i, j);
        match terms.iter().find(|t| same_rel(t.rel, rel)) {
            Some(t) if t.neighbor.to_bits() != c.to_bits() => return None,
            Some(_) => {}
            None => terms.push(Term { rel, own: 0.0, neighbor: c }),
        }
    }
    Some(LinearWeights { own: model.entry(i, i), terms })
}

/// How the weights of a conversion without training are shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedForm {
    Plain,
    Difference,
}

/// The weights every place can share, if the stencil and its coefficients are the same at every place.
fn shared(model: &LinearModel, places: &Places, graph: &PlaceGraph) -> Option<(LinearWeights, SharedForm)> {
    let n = model.len();
    // the coefficient of a neighbour by its relative position, the same at every place
    let mut terms: Vec<Term> = Vec::new();
    for i in 0..n {
        for &j in &graph.adj[i] {
            let rel = places.relative(i, j);
            let c = model.entry(i, j);
            match terms.iter().find(|t| same_rel(t.rel, rel)) {
                Some(t) if t.neighbor.to_bits() != c.to_bits() => return None,
                Some(_) => {}
                None => terms.push(Term { rel, own: 0.0, neighbor: c }),
            }
        }
    }
    let diag: Vec<f64> = (0..n).map(|i| model.entry(i, i)).collect();
    if diag.iter().all(|d| d.to_bits() == diag[0].to_bits()) {
        return Some((LinearWeights { own: diag[0], terms }, SharedForm::Plain));
    }
    // difference form: the diagonal plus the row's other entries, the same at every place up to rounding. The
    // value kept is that of the first place with the most neighbours.
    let row_sum = |i: usize| diag[i] + graph.adj[i].iter().map(|&j| model.entry(i, j)).sum::<f64>();
    let most = (0..n).map(|i| graph.adj[i].len()).max().unwrap_or(0);
    let d = row_sum((0..n).find(|&i| graph.adj[i].len() == most)?);
    let ulp = match model.format {
        Format::F32 => f64::from(f32::EPSILON),
        Format::F64 => f64::EPSILON,
    };
    let scale = diag.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    let close = (0..n).all(|i| (row_sum(i) - d).abs() <= 4.0 * ulp * scale * (graph.adj[i].len() + 1) as f64);
    if !close {
        return None;
    }
    let n_fmt = model.format;
    for t in terms.iter_mut() {
        t.own = n_fmt.round(-t.neighbor);
    }
    Some((LinearWeights { own: n_fmt.round(d), terms }, SharedForm::Difference))
}

/// The weights of a conversion without training, or `None` when the form cannot hold this model's Jacobian.
/// `share`: `Some(true)` asks for shared weights (and gives `None` if the stencil is not the same everywhere),
/// `Some(false)` for one set per place, `None` for shared weights where the stencil and its coefficients are the
/// same at every place.
pub fn weights(model: &LinearModel, places: &Places, graph: &PlaceGraph, share: Option<bool>) -> Option<(Local, Option<SharedForm>)> {
    if share != Some(false) {
        if let Some((w, form)) = shared(model, places, graph) {
            return Some((Local::Shared(Weights::Linear(w)), Some(form)));
        }
        if share == Some(true) {
            return None;
        }
    }
    let per: Option<Vec<Weights>> = (0..model.len()).map(|i| of_place(model, places, graph, i).map(Weights::Linear)).collect();
    per.map(|w| (Local::PerPlace(w), None))
}
