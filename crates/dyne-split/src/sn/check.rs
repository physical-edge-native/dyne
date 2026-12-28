//! The structural check of a converted model, by following dependencies (issue #561).
//!
//! The check reads the model's wiring (which values each computation reads) and never evaluates a Jacobian at a
//! point: a number that happens to be zero at one point proves nothing about the structure.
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

use crate::sn::model::Model;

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
    // 3. a summary reads its own part: the places `Model::summaries` sums over
    let summary_of_own_part = (0..model.parts).all(|p| model.places_of(p).iter().all(|&i| part[i] == p));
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
