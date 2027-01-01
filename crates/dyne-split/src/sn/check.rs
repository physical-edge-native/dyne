//! The structural check of a converted model, by following dependencies (issue #561).
//!
//! The check reads the model's wiring (which values each computation reads), or marks values and follows the marks,
//! and never evaluates a Jacobian at a point: a number that happens to be zero at one point proves nothing about the
//! structure.
//!
//! With the global model's corrections and every interface input taken as independent inputs:
//!
//! 1. the output of a small model depends only on its own places, on the inputs of its own interfaces, and on
//!    its own correction;
//! 2. with the corrections fixed and `R` rounds of exchange composed, the output of small model `i` does not
//!    depend on the input of small model `j` when `j` is more than `R` steps from `i` over the plan's interfaces;
//! 3. the summary of small model `i` depends on small model `i` only;
//! 4. the global model's inputs are the summaries only, and a summary is not larger than the limit. The one
//!    exception is declared, not found: inputs of the model that have no place (the words of an instruction) go
//!    to the global model, and to nothing else; no value of a place reaches it except through a summary.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;
use std::{format, vec};

use crate::sn::model::{Model, Weights};
use crate::sn::places::PlaceGraph;

/// The result of [`check`]: one answer per property, and what was found where one does not hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Structure {
    /// Property 1.
    pub own_and_interfaces_only: bool,
    /// Property 2.
    pub reach_within_rounds: bool,
    /// Property 3.
    pub summary_of_own_part: bool,
    /// Property 4 (false without a global model).
    pub global_reads_summaries_only: bool,
    /// The summary's dimension and its limit.
    pub summary_dim: usize,
    pub summary_limit: usize,
    pub violations: Vec<String>,
}

impl Structure {
    /// Whether the small models talk to their neighbours only, and to the global model through summaries and
    /// corrections only (properties 1 to 3, and 4 when there is a global model).
    pub fn neighbor_only(&self, has_global: bool) -> bool {
        self.own_and_interfaces_only && self.reach_within_rounds && self.summary_of_own_part && (!has_global || self.global_reads_summaries_only)
    }
}

/// The places whose values the output of place `i` reads in one round: itself and its neighbours.
pub fn reads(model: &Model, i: usize) -> Vec<usize> {
    let mut r = Vec::with_capacity(model.neighbors[i].len() + 1);
    r.push(i);
    r.extend_from_slice(&model.neighbors[i]);
    r
}

/// The neighbours whose values the output of place `i` reads in one round, by the operators of the model: a network reads
/// every neighbour; of linear weights a neighbour counts when one of its coefficients is not zero (they are the structure
/// of a linear model: nothing is evaluated at a point).
fn reads_in_one_round(model: &Model, i: usize) -> Vec<usize> {
    let read = |&j: &usize| match model.weights_of(i) {
        Weights::Linear(w) => w.term(model.places.relative(i, j)).is_some_and(|t| t.neighbor.iter().any(|&c| c != 0.0)),
        // (every other form reads all it is given)
        _ => true,
    };
    model.neighbors[i].iter().copied().filter(read).collect()
}

/// How far the small models read in one step (all rounds): the largest number of steps in `graph`, the graph in which a
/// neighbour is one step away, between a place and a place whose value its output depends on through the exchanges. What
/// goes through the global model is not counted: it is a mean, not a place.
pub fn reach(model: &Model, graph: &PlaceGraph) -> u32 {
    let reads: Vec<Vec<usize>> = (0..model.len()).map(|i| reads_in_one_round(model, i)).collect();
    let mut most = 0;
    for i in 0..model.len() {
        // the places read after all rounds
        let mut read = vec![i];
        for _ in 0..model.rounds {
            let more: Vec<usize> = read.iter().flat_map(|&j| reads[j].iter().copied()).collect();
            read.extend(more);
            read.sort_unstable();
            read.dedup();
        }
        // their distances: outwards from the place until all of them were met
        let mut left = read.len() - 1;
        let (mut seen, mut front, mut d) = (std::collections::BTreeSet::from([i]), vec![i], 0);
        while left > 0 && !front.is_empty() {
            d += 1;
            let mut next = Vec::new();
            for &a in &front {
                for &b in &graph.adj[a] {
                    if seen.insert(b) {
                        next.push(b);
                        if read.binary_search(&b).is_ok() {
                            left -= 1;
                            most = most.max(d);
                        }
                    }
                }
            }
            front = next;
        }
    }
    most
}

/// The number of steps between parts over the interfaces (`None`: not connected).
fn part_distances(parts: usize, interfaces: &[(usize, usize)], from: usize) -> Vec<Option<u32>> {
    let mut dist = vec![None; parts];
    dist[from] = Some(0);
    let mut front = vec![from];
    let mut d = 0;
    while !front.is_empty() {
        d += 1;
        let mut next = Vec::new();
        for &p in &front {
            for &(a, b) in interfaces {
                let q = if a == p {
                    b
                } else if b == p {
                    a
                } else {
                    continue;
                };
                if dist[q].is_none() {
                    dist[q] = Some(d);
                    next.push(q);
                }
            }
        }
        front = next;
    }
    dist
}

/// Checks `model` against the plan's interfaces (pairs of parts) and the limit of the summary's dimension.
pub fn check(model: &Model, interfaces: &[(usize, usize)], summary_limit: usize) -> Structure {
    let n = model.len();
    let part = &model.part_of_place;
    let mut violations = Vec::new();
    let linked = |a: usize, b: usize| a == b || interfaces.iter().any(|&(x, y)| (x, y) == (a, b) || (x, y) == (b, a));
    // 1. one round: own places and own interfaces
    let mut own_and_interfaces_only = true;
    for i in 0..n {
        for j in reads(model, i) {
            if j >= n || !linked(part[i], part[j]) {
                own_and_interfaces_only = false;
                if violations.len() < 8 {
                    violations.push(format!("place {i} of part {} reads place {j} of part {}, and the plan has no interface between them", part[i], part.get(j).copied().unwrap_or(usize::MAX)));
                }
            }
        }
    }
    // 2. R rounds composed: the parts an output depends on
    let mut reach_within_rounds = true;
    let mut depends: Vec<Vec<bool>> = (0..n).map(|i| (0..model.parts).map(|p| p == part[i]).collect()).collect();
    for _ in 0..model.rounds {
        depends = (0..n)
            .map(|i| {
                let mut d = vec![false; model.parts];
                for j in reads(model, i).into_iter().filter(|&j| j < n) {
                    for p in 0..model.parts {
                        d[p] = d[p] || depends[j][p];
                    }
                }
                d
            })
            .collect();
    }
    for p in 0..model.parts {
        let dist = part_distances(model.parts, interfaces, p);
        for i in (0..n).filter(|&i| part[i] == p) {
            for q in 0..model.parts {
                if depends[i][q] && dist[q].is_none_or(|d| d > model.rounds) {
                    reach_within_rounds = false;
                    if violations.len() < 8 {
                        violations.push(format!("after {} rounds place {i} of part {p} depends on part {q}, which is further than that over the interfaces", model.rounds));
                    }
                }
            }
        }
    }
    // 3. a summary reads its own part: every value of another place is marked with not-a-number, which no sum or
    // product loses, so the function that makes the summary shows whether it read one
    let own_only = |p: usize| {
        let mut u = vec![f64::NAN; n * model.values_in];
        for i in (0..n).filter(|&i| part[i] == p) {
            u[i * model.values_in..(i + 1) * model.values_in].fill(1.0);
        }
        !model.summary_of(p, &u).iter().any(|v| v.is_nan())
    };
    let mut summary_of_own_part = true;
    for p in (0..model.parts).filter(|&p| !own_only(p)) {
        summary_of_own_part = false;
        violations.push(format!("the summary of part {p} reads a value of another part"));
    }
    // 4. the global model's only inputs are the summaries (its function takes nothing else), of the right size
    let summary_dim = model.summary.dim();
    let global_reads_summaries_only = match &model.global {
        Some(g) => {
            let ok = g.dim == summary_dim
                && summary_dim <= summary_limit
                && g.own.len() == g.hidden * g.dim
                && g.mean.len() == g.hidden * g.dim
                && g.bias.len() == g.hidden
                && g.out.len() == g.hidden
                && g.extra.len() == g.hidden * g.free_in
                && g.free_w.len() == g.free_out * g.hidden
                && g.free_b.len() == g.free_out;
            if !ok {
                violations.push(format!("the global model takes summaries of dimension {} but the summary has {summary_dim} (limit {summary_limit})", g.dim));
            }
            ok
        }
        None => false,
    };
    Structure { own_and_interfaces_only, reach_within_rounds, summary_of_own_part, global_reads_summaries_only, summary_dim, summary_limit, violations }
}

#[cfg(test)]
mod tests {
    use crate::sn::model::Summary;
    use crate::sn::{convert, Data, Distribution, LinearModel, Original, Places, Settings};
    use std::prelude::v1::*;

    #[test]
    fn a_summary_that_would_read_more_than_its_part_is_found() {
        let n = 8;
        let rows = (0..n).map(|i| vec![(i, 0.5)]).collect();
        let original = Original::Linear(LinearModel { format: crate::num::Format::F64, inputs: n, rows, constant: vec![0.0; n] });
        let s = Settings { metric_threshold: None, data: Data::generated(1, 16, Distribution::Uniform), ..Settings::default() };
        let c = convert(&original, &Places::sequence(n).unwrap(), &crate::device_map::DeviceMapInput::from_nodes(2).unwrap(), &s).unwrap();
        let pairs = [(0, 1)];
        assert!(super::check(&c.model, &pairs, 8).summary_of_own_part);
        // a projection that gives no number is no proof that only own values were read
        let mut wrong = c.model.clone();
        wrong.summary = Summary { dim: 1, projection: vec![f64::NAN] };
        let found = super::check(&wrong, &pairs, 8);
        assert!(!found.summary_of_own_part && !found.neighbor_only(true) && found.violations.iter().any(|v| v.contains("summary of part")));
    }
}
