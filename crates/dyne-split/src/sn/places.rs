//! Places and the place graph (issue #561).
//!
//! A conversion starts by giving every element of the model's input and output a **place**: a point of the
//! space for a model of a field, a position in the sequence for a model of tokens, a node of the constant edge
//! list for a graph network. [`Places`] holds the places; [`Places::graph`] makes the **place graph**, which says
//! which places are connected, by one of three rules ([`crate::sn::Neighbors`]): the couplings declared with the
//! places, the `k` nearest places, or the places within a radius.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;
use std::{format, vec};

use crate::coupling::Delivery;
use crate::error::{SplitError, SplitResult};
use crate::rational::Rational;
use crate::sn::Neighbors;

/// The places of a model's inputs and outputs: place `p` holds input element `p` and output element `p`.
#[derive(Clone, Debug, PartialEq)]
pub struct Places {
    /// The position of every place; its length is the number of places.
    pub pos: Vec<[f64; 3]>,
    /// The declared couplings between places, as pairs `(a, b)` with `a < b`, in increasing order and without
    /// repeats: the edges of a grid, the steps of a sequence, the constant edge list of a graph network. Empty
    /// when only positions were given.
    pub edges: Vec<(usize, usize)>,
    /// Whether the place lies on the boundary of the domain (it has fewer neighbours than a place inside).
    pub boundary: Vec<bool>,
    /// What devices' sensors say about the places ([`Delivery`], the unit is the place). Empty when nothing was
    /// declared.
    pub reads: Vec<Delivery>,
}

fn bad(place: &str, reason: impl Into<String>) -> SplitError {
    SplitError::bad_input(format!("places.{place}"), reason)
}

impl Places {
    /// The number of places.
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// A model of a field on a grid of `shape[0] × shape[1] × shape[2]` points, `spacing` apart: place
    /// `x + shape[0] * (y + shape[1] * z)` is the point `(x, y, z)`; the couplings join the points next to each
    /// other along an axis. `E_BAD_INPUT` for an empty grid or a spacing that is not positive and finite.
    pub fn grid(shape: [usize; 3], spacing: f64) -> SplitResult<Places> {
        if shape.contains(&0) {
            return Err(bad("shape", "every axis needs at least one point"));
        }
        if !(spacing.is_finite() && spacing > 0.0) {
            return Err(bad("spacing", "the spacing must be positive and finite"));
        }
        let [nx, ny, nz] = shape;
        let n = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)).ok_or_else(|| bad("shape", "too many points"))?;
        let mut pos = Vec::with_capacity(n);
        let mut edges = Vec::new();
        let mut boundary = Vec::with_capacity(n);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let id = x + nx * (y + ny * z);
                    pos.push([x as f64 * spacing, y as f64 * spacing, z as f64 * spacing]);
                    let edge = |c: usize, len: usize| len > 1 && (c == 0 || c + 1 == len);
                    boundary.push(edge(x, nx) || edge(y, ny) || edge(z, nz));
                    if x + 1 < nx {
                        edges.push((id, id + 1));
                    }
                    if y + 1 < ny {
                        edges.push((id, id + nx));
                    }
                    if z + 1 < nz {
                        edges.push((id, id + nx * ny));
                    }
                }
            }
        }
        edges.sort_unstable();
        Ok(Places { pos, edges, boundary, reads: Vec::new() })
    }

    /// A model of `n` tokens in a row: place `p` is position `p` of the sequence, coupled to the positions
    /// before and after it.
    pub fn sequence(n: usize) -> SplitResult<Places> {
        Places::grid([n, 1, 1], 1.0)
    }

    /// A graph network with a constant edge list over `n` nodes: place `p` is node `p`. The places have no
    /// positions of their own (all at the origin), so only the rule by couplings can connect them. `E_BAD_INPUT`
    /// for no node, an edge that names a node that does not exist, or an edge from a node to itself.
    pub fn from_edges(n: usize, edges: &[(usize, usize)]) -> SplitResult<Places> {
        if n == 0 {
            return Err(bad("count", "a model needs at least one place"));
        }
        let mut list = Vec::with_capacity(edges.len());
        for (k, &(a, b)) in edges.iter().enumerate() {
            if a >= n || b >= n {
                return Err(bad(&format!("edges[{k}]"), format!("the edge joins {a} and {b} but there are {n} places")));
            }
            if a == b {
                return Err(bad(&format!("edges[{k}]"), "an edge joins two different places"));
            }
            list.push((a.min(b), a.max(b)));
        }
        list.sort_unstable();
        list.dedup();
        let mut degree = vec![0usize; n];
        for &(a, b) in &list {
            degree[a] += 1;
            degree[b] += 1;
        }
        let most = degree.iter().copied().max().unwrap_or(0);
        Ok(Places { pos: vec![[0.0; 3]; n], edges: list, boundary: degree.iter().map(|&d| d < most).collect(), reads: Vec::new() })
    }

    /// Places given by their positions alone; the rules by nearest places or by radius connect them.
    /// `E_BAD_INPUT` for no place or a position that is not finite.
    pub fn from_positions(pos: Vec<[f64; 3]>) -> SplitResult<Places> {
        if pos.is_empty() {
            return Err(bad("count", "a model needs at least one place"));
        }
        if let Some(k) = pos.iter().position(|p| p.iter().any(|c| !c.is_finite())) {
            return Err(bad(&format!("pos[{k}]"), "a position must be finite"));
        }
        let n = pos.len();
        Ok(Places { pos, edges: Vec::new(), boundary: vec![false; n], reads: Vec::new() })
    }

    /// The places of a coupling graph: one place per unit (units numbered from 0 without gaps), at the unit's
    /// position if it has one, coupled where the graph has a coupling either way. `E_BAD_INPUT` for an empty
    /// graph or unit numbers with gaps.
    pub fn from_coupling_graph(graph: &crate::coupling::CouplingGraph) -> SplitResult<Places> {
        let n = graph.len();
        if n == 0 || graph.units().iter().enumerate().any(|(k, u)| u.id != k as u64) {
            return Err(bad("units", "the graph needs units numbered from 0 without gaps"));
        }
        let edges: Vec<(usize, usize)> = graph.couplings().iter().filter(|c| c.src != c.dst).map(|c| (c.src as usize, c.dst as usize)).collect();
        let mut places = Places::from_edges(n, &edges)?;
        for (k, u) in graph.units().iter().enumerate() {
            if let Some(p) = u.pos {
                places.pos[k] = p;
            }
        }
        places.reads = graph.deliveries().to_vec();
        Ok(places)
    }

    /// Reads a declaration of places: one item per line,
    ///
    /// ```text
    /// place <number> <x> <y> <z>     # a place and its position; numbers from 0 without gaps, in order
    /// edge <a> <b>                   # a coupling between two places
    /// reads <place> <device> <bytes> # what the sensor of that device says about the place, per use of the model
    /// ```
    ///
    /// A device has the identifier it has in the device map, and the bytes are of what the device has worked out from
    /// its sensor's reading, not of the reading: that stays on the device. Several devices may see one place.
    /// Empty lines and lines starting with `#` are skipped. A declaration without edges gives places that the
    /// rules by nearest places or by radius connect. A place with fewer edges than the most any place has is
    /// marked as lying on the boundary. `E_BAD_INPUT` names the line that is wrong.
    pub fn from_text(text: &str) -> SplitResult<Places> {
        let mut pos: Vec<[f64; 3]> = Vec::new();
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut reads: Vec<(usize, Delivery)> = Vec::new(); // with the line
        for (k, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let wrong = |reason: &str| bad(&format!("line {}", k + 1), reason);
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                ["place", id, x, y, z] => {
                    if id.parse::<usize>().ok() != Some(pos.len()) {
                        return Err(wrong("places are numbered from 0 without gaps, in order"));
                    }
                    let mut p = [0.0; 3];
                    for (c, w) in p.iter_mut().zip([x, y, z]) {
                        *c = w.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| wrong("a position is three finite numbers"))?;
                    }
                    pos.push(p);
                }
                ["edge", a, b] => match (a.parse::<usize>(), b.parse::<usize>()) {
                    (Ok(a), Ok(b)) => edges.push((a, b)),
                    _ => return Err(wrong("an edge names two places by their numbers")),
                },
                ["reads", place, device, bytes] => match (place.parse::<u64>(), bytes.parse::<u64>()) {
                    (Ok(unit), Ok(bytes)) if bytes > 0 => {
                        if reads.iter().any(|(_, r)| (r.unit, r.device.as_str()) == (unit, *device)) {
                            return Err(wrong("the same place and device as in a line before: give the sum of the bytes once"));
                        }
                        reads.push((k + 1, Delivery { unit, device: device.to_string(), bytes }));
                    }
                    _ => return Err(wrong("what a device's sensor says is `reads <place> <device> <bytes>`, with at least one byte")),
                },
                _ => return Err(wrong("a line is `place <number> <x> <y> <z>`, `edge <a> <b>` or `reads <place> <device> <bytes>`")),
            }
        }
        if let Some((line, r)) = reads.iter().find(|(_, r)| r.unit >= pos.len() as u64) {
            return Err(bad(&format!("line {line}"), format!("there is no place {}: the file has {}", r.unit, pos.len())));
        }
        let mut places = if edges.is_empty() {
            Places::from_positions(pos)?
        } else {
            let places = Places::from_edges(pos.len(), &edges)?;
            Places { pos, ..places }
        };
        places.reads = reads.into_iter().map(|(_, r)| r).collect();
        places.reads.sort_unstable_by(|x, y| (x.unit, &x.device).cmp(&(y.unit, &y.device)));
        Ok(places)
    }

    fn check(&self) -> SplitResult<()> {
        let n = self.len();
        if n == 0 {
            return Err(bad("count", "a model needs at least one place"));
        }
        if self.boundary.len() != n {
            return Err(bad("boundary", format!("{} marks for {n} places", self.boundary.len())));
        }
        for (k, &(a, b)) in self.edges.iter().enumerate() {
            if a >= b || b >= n {
                return Err(bad(&format!("edges[{k}]"), format!("an edge is (a, b) with a < b < {n}, not ({a}, {b})")));
            }
        }
        Ok(())
    }

    /// The square of the distance between two places, computed in a fixed order.
    pub fn distance_squared(&self, a: usize, b: usize) -> f64 {
        let (p, q) = (self.pos[a], self.pos[b]);
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    }

    /// Where place `to` is as seen from place `from`.
    pub fn relative(&self, from: usize, to: usize) -> [f64; 3] {
        let (p, q) = (self.pos[from], self.pos[to]);
        [q[0] - p[0], q[1] - p[1], q[2] - p[2]]
    }

    /// The place graph by `rule`.
    ///
    /// - [`Neighbors::Coupling`]: the declared couplings. `E_BAD_INPUT` if none were declared and there is more
    ///   than one place: the graph cannot be made.
    /// - [`Neighbors::Knn`]: place `b` is connected to `a` if `b` is one of the `k` places nearest to `a` or `a`
    ///   one of the `k` nearest to `b` (equal distances: the smaller place number first). `E_BAD_INPUT` for
    ///   `k = 0`.
    /// - [`Neighbors::Radius`]: the places at most `radius` apart. `E_BAD_INPUT` for a radius of zero.
    pub fn graph(&self, rule: &Neighbors) -> SplitResult<PlaceGraph> {
        self.check()?;
        let n = self.len();
        let mut adj = vec![Vec::new(); n];
        match rule {
            Neighbors::Coupling => {
                if self.edges.is_empty() && n > 1 {
                    return Err(bad("edges", "no coupling between places was declared, so the rule `coupling` cannot make the place graph"));
                }
                for &(a, b) in &self.edges {
                    adj[a].push(b);
                    adj[b].push(a);
                }
            }
            Neighbors::Knn { k } => {
                if *k == 0 {
                    return Err(SplitError::bad_input("neighbors.k", "the number of nearest places must be at least 1"));
                }
                for a in 0..n {
                    let mut others: Vec<usize> = (0..n).filter(|&b| b != a).collect();
                    others.sort_by(|&x, &y| self.distance_squared(a, x).total_cmp(&self.distance_squared(a, y)).then(x.cmp(&y)));
                    for &b in others.iter().take(*k) {
                        adj[a].push(b);
                        adj[b].push(a);
                    }
                }
            }
            Neighbors::Radius { radius } => {
                if radius.is_zero() {
                    return Err(SplitError::bad_input("neighbors.radius", "the radius must be positive"));
                }
                let r = radius.to_f64();
                let limit = r * r;
                for a in 0..n {
                    for b in a + 1..n {
                        if self.distance_squared(a, b) <= limit {
                            adj[a].push(b);
                            adj[b].push(a);
                        }
                    }
                }
            }
        }
        for list in adj.iter_mut() {
            list.sort_unstable();
            list.dedup();
        }
        Ok(PlaceGraph { adj })
    }
}

/// Which places are connected: `adj[p]` lists the places connected to `p`, in increasing order, without `p`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaceGraph {
    pub adj: Vec<Vec<usize>>,
}

impl PlaceGraph {
    pub fn len(&self) -> usize {
        self.adj.len()
    }

    pub fn is_empty(&self) -> bool {
        self.adj.is_empty()
    }

    /// The pairs `(a, b)` with `a < b` that are connected, in increasing order.
    pub fn edges(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (a, list) in self.adj.iter().enumerate() {
            out.extend(list.iter().filter(|&&b| a < b).map(|&b| (a, b)));
        }
        out
    }

    /// The graph that connects every two places at most `halo` steps apart in this one (`halo = 1`: this graph).
    pub fn within(&self, halo: u32) -> PlaceGraph {
        let n = self.len();
        let mut adj = Vec::with_capacity(n);
        for a in 0..n {
            let mut seen = vec![false; n];
            seen[a] = true;
            let mut front = vec![a];
            let mut reached = Vec::new();
            for _ in 0..halo {
                let mut next = Vec::new();
                for &p in &front {
                    for &q in &self.adj[p] {
                        if !seen[q] {
                            seen[q] = true;
                            next.push(q);
                            reached.push(q);
                        }
                    }
                }
                front = next;
            }
            reached.sort_unstable();
            adj.push(reached);
        }
        PlaceGraph { adj }
    }

    /// The number of steps from `a` to every place (`None`: not reachable).
    pub fn distances(&self, a: usize) -> Vec<Option<u32>> {
        let mut dist = vec![None; self.len()];
        dist[a] = Some(0);
        let mut front = vec![a];
        let mut d = 0;
        while !front.is_empty() {
            d += 1;
            let mut next = Vec::new();
            for &p in &front {
                for &q in &self.adj[p] {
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
}

/// A radius as an exact number, from a decimal such as `"0.5"`. `None` if it is not a number.
pub fn radius(text: &str) -> Option<Rational> {
    Rational::parse(text)
}
