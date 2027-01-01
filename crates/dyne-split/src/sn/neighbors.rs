//! Which small models are neighbours (issue #561).
//!
//! Two things decide it, and both must hold:
//!
//! 1. **The place graph** ([`crate::sn::Places::graph`]): the places are connected, by the declared couplings
//!    (the default), by the `k` nearest places, or by a radius.
//! 2. **The devices**: the two places are computed on the same device, or on two devices that are alive and talk
//!    to each other directly, as `resource.yaml` says ([`crate::device_graph::DeviceGraph::direct`]).
//!
//! Neighbours are not a fixed adjacency. They are decided again when the state of the devices changes, which is
//! when the revision of `resource.yaml` goes up (a device moved, a signal weakened, a device failed, came or
//! left), and not at every step ([`redecide`]). A small model keeps running when the number and the identity of
//! its neighbours change, because it sums one shared function over whatever neighbours it has
//! ([`crate::sn::Model`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;
use std::{format, vec};

use crate::error::{SplitError, SplitResult};
use crate::rational::Rational;
use crate::resource::Resource;
use crate::sn::places::PlaceGraph;

/// The rule that connects places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Neighbors {
    /// The physical couplings declared with the places (the edges of the coupling graph). The default.
    Coupling,
    /// The `k` nearest places by position.
    Knn { k: usize },
    /// The places at most `radius` apart.
    Radius { radius: Rational },
}

impl Default for Neighbors {
    fn default() -> Self {
        Neighbors::Coupling
    }
}

impl Neighbors {
    /// The rule as text: `coupling`, `knn:4`, `radius:1/2`.
    pub fn text(&self) -> String {
        match self {
            Neighbors::Coupling => "coupling".to_string(),
            Neighbors::Knn { k } => format!("knn:{k}"),
            Neighbors::Radius { radius } => format!("radius:{}", radius.text()),
        }
    }

    /// Reads `coupling`, `knn:<k>` or `radius:<number>`. `E_BAD_INPUT` otherwise.
    pub fn parse(text: &str) -> SplitResult<Neighbors> {
        let bad = || SplitError::bad_input("neighbors", format!("coupling, knn:<k> or radius:<number>, not {text:?}"));
        match text.split_once(':') {
            None if text == "coupling" => Ok(Neighbors::Coupling),
            Some(("knn", k)) => k.parse::<usize>().ok().filter(|&k| k > 0).map(|k| Neighbors::Knn { k }).ok_or_else(bad),
            Some(("radius", r)) => Rational::parse(r).filter(|r| !r.is_zero()).map(|radius| Neighbors::Radius { radius }).ok_or_else(bad),
            _ => Err(bad()),
        }
    }
}

/// Two neighbouring small models and what they exchange.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartPair {
    /// The two parts, `a < b`.
    pub a: usize,
    pub b: usize,
    /// The places of `a` whose values `b` reads, and the places of `b` whose values `a` reads, in increasing order.
    pub a_to_b: Vec<usize>,
    pub b_to_a: Vec<usize>,
    /// The network the two devices talk over; `None` when both parts are on one device.
    pub network: Option<String>,
}

/// The neighbours as decided for one revision of `resource.yaml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decided {
    /// The revision of `resource.yaml` this was decided for.
    pub revision: u64,
    /// For every place, its neighbours: the connected places it may read, in increasing order.
    pub place: Vec<Vec<usize>>,
    /// The connected places that are not neighbours because their devices do not talk directly (or one of them is
    /// not alive), as `(a, b)` with `a < b`.
    pub dropped: Vec<(usize, usize)>,
    /// The neighbouring small models, in increasing order.
    pub parts: Vec<PartPair>,
}

impl Decided {
    /// Whether parts `a` and `b` are neighbours.
    pub fn are_neighbors(&self, a: usize, b: usize) -> bool {
        let (a, b) = (a.min(b), a.max(b));
        self.parts.iter().any(|p| p.a == a && p.b == b)
    }
}

/// Decides the neighbours: `graph` connects the places, `part_of_place[p]` is the small model that computes place
/// `p`, `device_of_part[k]` is the identifier of the device of small model `k`, and `resource` says which devices
/// are alive and which talk directly.
///
/// `E_BAD_INPUT` if a part's device is not in `resource`.
pub fn decide(graph: &PlaceGraph, part_of_place: &[usize], device_of_part: &[String], resource: &Resource) -> SplitResult<Decided> {
    let devices = resource.graph();
    let mut index = Vec::with_capacity(device_of_part.len());
    for (k, id) in device_of_part.iter().enumerate() {
        index.push(devices.device(id).ok_or_else(|| SplitError::bad_input(format!("parts[{k}].device"), format!("the device {id:?} is not in resource.yaml")))?);
    }
    let alive = |d: usize| devices.devices[d].alive;
    // the network two parts talk over: Some(None) on one device, Some(Some(network)) directly, None otherwise
    let talk = |a: usize, b: usize| -> Option<Option<usize>> {
        let (da, db) = (index[a], index[b]);
        if !alive(da) || !alive(db) {
            None
        } else if da == db {
            Some(None)
        } else {
            devices.direct(da, db).map(Some)
        }
    };
    let n = graph.len();
    let mut place = vec![Vec::new(); n];
    let mut dropped = Vec::new();
    let mut parts: Vec<PartPair> = Vec::new();
    for a in 0..n {
        for &b in &graph.adj[a] {
            let (pa, pb) = (part_of_place[a], part_of_place[b]);
            if pa == pb {
                if alive(index[pa]) {
                    place[a].push(b);
                } else if a < b {
                    dropped.push((a, b));
                }
                continue;
            }
            let Some(network) = talk(pa, pb) else {
                if a < b {
                    dropped.push((a, b));
                }
                continue;
            };
            place[a].push(b);
            // place `a` (of part `pa`) reads place `b` (of part `pb`)
            let (lo, hi) = (pa.min(pb), pa.max(pb));
            let at = match parts.iter().position(|p| p.a == lo && p.b == hi) {
                Some(at) => at,
                None => {
                    parts.push(PartPair { a: lo, b: hi, a_to_b: Vec::new(), b_to_a: Vec::new(), network: network.map(|k| devices.networks[k].id.clone()) });
                    parts.len() - 1
                }
            };
            let list = if pb == lo { &mut parts[at].a_to_b } else { &mut parts[at].b_to_a };
            if !list.contains(&b) {
                list.push(b);
            }
        }
    }
    for p in parts.iter_mut() {
        p.a_to_b.sort_unstable();
        p.b_to_a.sort_unstable();
    }
    parts.sort_by_key(|p| (p.a, p.b));
    Ok(Decided { revision: resource.revision, place, dropped, parts })
}

/// Decides the neighbours again for a newer `resource.yaml`. `None` when its revision is the one `current` was
/// decided for: nothing changed, so nothing is decided (neighbours are never decided again within a revision).
pub fn redecide(current: &Decided, graph: &PlaceGraph, part_of_place: &[usize], device_of_part: &[String], resource: &Resource) -> SplitResult<Option<Decided>> {
    if resource.revision == current.revision {
        return Ok(None);
    }
    decide(graph, part_of_place, device_of_part, resource).map(Some)
}
