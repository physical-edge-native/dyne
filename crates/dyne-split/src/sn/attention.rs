//! Conversion of a Transformer whose tokens have places, such as the patches of a picture, with its trained weights kept
//! (`--convert-mode inherit`, issue #561).
//!
//! **What changes.** Only the Attention: a part's tokens refer in full to
//!
//! 1. the part's own tokens and the tokens of other parts at most `halo` steps from it on the graph of the places;
//! 2. the tokens without a place (a class or camera token), which the global model holds;
//! 3. everything farther away as means: every part divides its tokens into groups of `pool` places along every axis and
//!    sends the mean of a group. The global model computes the key and the value of the mean with the original weights and
//!    returns them. A token within the halo is not in the mean, so a group at the edge of a halo has a mean of its own for
//!    that receiver. The logarithm of the number of tokens in the mean is added to its Attention score.
//!
//! The tokens without a place are updated by the global model from the means of all groups. Everything else in the
//! model is computed as before, each number by the part its place belongs to: a convolution behind the Transformer reads
//! what it needs from the parts beside it.
//!
//! **`pool` = 1** loses nothing: every mean is one token. Only the order of the sums differs.
//!
//! **How.** [`rewrite`] turns the graph of operators into one that computes this, and says which worker computes each
//! number; [`crate::oprun::turns::run_apart`] runs it with every worker by itself and says what is sent. The Attention is found by its form: a product
//! of queries and keys, whose rows and whose columns each belong to one token, then `Softmax`, then the product with the
//! values. What a mean's key and value are computed from is the input of the key's and the value's own weight matrix.
//! A number that depends on a token's position (the sines of a rotary encoding) is averaged over the group like the token.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use std::collections::{BTreeMap, BTreeSet};
use std::prelude::v1::*;
use std::{format, vec};

use crate::error::{SplitError, SplitResult};
use crate::opgraph::{Binary, Elements, Even, Kind, Op, OpGraph, OpNode, Value, ValueId};
use crate::run_list::RunList;
use crate::sn::places::{PlaceGraph, Places};

/// No place: a constant, or a token that has none.
const FREE: u32 = (1 << 31) - 1;
/// Numbers of several places went into it; the rest is one of them ([`decide`]).
const MIXED: u32 = 1 << 31;

/// How far a token refers to others in full, and how many it sees as one beyond.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach {
    pub halo: u32,
    /// Places along every axis that make a group.
    pub pool: usize,
}

/// A model whose Attention looks at means far away ([module description](self)).
#[derive(Clone, Debug)]
pub struct Rewritten {
    pub graph: OpGraph,
    /// The worker of every point ([`OpGraph::point_ranges`]): a part, or the number of parts for the global model.
    pub worker: RunList<usize>,
    /// How many Attentions were found.
    pub attentions: usize,
    /// Tokens without a place, in the Attention that has the most.
    pub free_tokens: usize,
    /// Per part: the tokens of other parts it refers to in full, and the means it refers to.
    pub seen: Vec<(usize, usize)>,
}

fn not(node: &OpNode, why: impl core::fmt::Display) -> SplitError {
    SplitError::mode_unsupported("--convert-mode inherit", format!("node {:?} ({}): {why}", node.name, node.onnx_op))
}

/// The place these have; if they are not all the same, the one of them nearest to their middle, marked. Free ones do not
/// count. Any choice gives the same numbers; this one leaves a convolution's result where its window is, so that the work does
/// not drift to one side of a picture.
fn decide(pos: &[[f64; 3]], labels: impl Iterator<Item = u32>) -> u32 {
    let mut seen: Vec<(u32, f64)> = Vec::new();
    let mut mixed = 0;
    for l in labels {
        mixed |= l & MIXED;
        let l = l & !MIXED;
        if l != FREE {
            match seen.iter_mut().find(|s| s.0 == l) {
                Some(s) => s.1 += 1.0,
                None => seen.push((l, 1.0)),
            }
        }
    }
    match seen.len() {
        0 => FREE | mixed,
        1 => seen[0].0 | mixed,
        _ => {
            let count: f64 = seen.iter().map(|s| s.1).sum();
            let middle = [0, 1, 2].map(|c| seen.iter().map(|&(l, n)| pos[l as usize][c] * n).sum::<f64>() / count);
            let away = |l: u32| (0..3).map(|c| (pos[l as usize][c] - middle[c]) * (pos[l as usize][c] - middle[c])).sum::<f64>();
            let nearest = seen.iter().map(|&(l, _)| (away(l), l)).min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            nearest.expect("at least two").1 | MIXED
        }
    }
}

/// One Attention: the products and what is between them.
struct Attention {
    score: usize,
    /// Element by element, from the score on: the node, and the operand that comes from the score.
    chain: Vec<usize>,
    softmax: usize,
    out: usize,
}

struct Rewriter<'a> {
    g: OpGraph,
    pos: &'a [[f64; 3]],
    /// Per value that is given or computed: the place of every element.
    labels: Vec<Vec<u32>>,
    part_of_place: &'a [usize],
    parts: usize,
    /// Per place and part: within the halo of the part (or in it).
    near: Vec<Vec<bool>>,
    /// The group of every place.
    group: Vec<u32>,
    nodes: Vec<OpNode>,
    /// Per value made here: the worker of its elements, in runs.
    workers: BTreeMap<ValueId, RunList<usize>>,
    found: usize,
    free_tokens: usize,
    seen: Vec<(usize, usize)>,
}

/// Numbers of values, as a new value is put together from them.
type Refs = Vec<(u32, u32)>;

/// The numbers between the input of the key's and the value's weights and the key and value, by token.
struct Region {
    /// The nodes, in order.
    nodes: Vec<usize>,
    /// Per value of the region and per column of the Attention: its elements in rising order.
    of: BTreeMap<ValueId, Vec<Vec<u32>>>,
    /// Per value: the place of an element among those of its column.
    rank: BTreeMap<ValueId, Vec<u32>>,
    /// The inputs of the weight matrices: where the region begins.
    begin: BTreeSet<ValueId>,
}

impl<'a> Rewriter<'a> {
    fn new(g: &OpGraph, pos: &'a [[f64; 3]], place_of_input: &[Option<usize>], part_of_place: &'a [usize], parts: usize, near: Vec<Vec<bool>>, group: Vec<u32>) -> Rewriter<'a> {
        let mut labels = vec![Vec::new(); g.values.len()];
        let mut at = 0;
        for &v in &g.inputs {
            let n = g.values[v].len();
            labels[v] = place_of_input[at..at + n].iter().map(|p| p.map_or(FREE, |p| p as u32)).collect();
            at += n;
        }
        Rewriter { g: g.clone(), pos, labels, part_of_place, parts, near, group, nodes: Vec::with_capacity(g.nodes.len()), workers: BTreeMap::new(), found: 0, free_tokens: 0, seen: vec![(0, 0); parts] }
    }

    /// Whether node `k` reads stored numbers only.
    fn is_stored(&self, k: usize) -> bool {
        self.g.nodes[k].op.operands().iter().all(|&v| match &self.g.values[v].kind {
            Kind::View(of) => of.roots().all(|r| self.is_const(r)),
            _ => self.is_const(v),
        })
    }

    fn fold(&mut self, k: usize) -> SplitResult<()> {
        let data = crate::oprun::fold(&self.g, k)?;
        self.g.values[self.g.nodes[k].out].kind = Kind::Const { data: data.into(), param: false };
        Ok(())
    }

    fn decide(&self, labels: impl Iterator<Item = u32>) -> u32 {
        decide(self.pos, labels)
    }

    fn is_const(&self, v: ValueId) -> bool {
        matches!(self.g.values[v].kind, Kind::Const { .. })
    }

    /// The place of element `e` of `v`; a constant has none.
    fn label(&self, v: ValueId, e: usize) -> u32 {
        let (r, e) = self.g.root(v, e);
        if self.is_const(r) { FREE } else { self.labels[r][e] }
    }

    /// The place of every element the node computes.
    fn places_of(&self, k: usize) -> Vec<u32> {
        let node = &self.g.nodes[k];
        let n = self.g.values[node.out].len();
        let of = |v: ValueId| (0..self.g.values[v].len()).map(|e| self.label(v, e)).collect::<Vec<u32>>();
        match &node.op {
            Op::Unary { x, .. } => of(*x),
            Op::Binary { a, b, ia, ib, .. } => (0..n).map(|i| self.decide([self.label(*a, ia.at(i)), self.label(*b, ib.at(i))].into_iter())).collect(),
            Op::MatMul { a, b, rows, inner, cols, ba, bb, .. } => {
                let row: Vec<u32> = of(*a).chunks(*inner).map(|r| self.decide(r.iter().copied())).collect();
                let b = if self.g.values[*b].len() > 0 && !self.g.is_variable(*b) { Vec::new() } else { of(*b) };
                let batches = b.len() / (inner * cols).max(1);
                let col: Vec<u32> = (0..batches * cols).map(|c| self.decide((0..*inner).map(|j| b[(c / cols * inner + j) * cols + c % cols]))).collect();
                let mut out = Vec::with_capacity(n);
                for (&ta, &tb) in ba.iter().zip(bb) {
                    for r in 0..*rows {
                        let of_row = row[ta as usize * rows + r];
                        // (of a row of one place and a column of another: the row's)
                        out.extend((0..*cols).map(|c| if col.is_empty() { of_row } else { let both = self.decide([of_row, col[tb as usize * cols + c]].into_iter()); if of_row == FREE { both } else { of_row | both & MIXED } }));
                    }
                }
                out
            }
            Op::Reduce { x, base, offs, .. } => {
                let x = of(*x);
                base.iter().map(|&b| self.decide(offs.iter().map(|&o| x[(b + o) as usize]))).collect()
            }
            Op::Softmax { x, base, offs } => {
                let x = of(*x);
                let mut rows: BTreeMap<usize, u32> = BTreeMap::new();
                (0..n).map(|i| { let b = base.at(i); *rows.entry(b).or_insert_with(|| self.decide(offs.iter().map(|&o| x[b + o as usize]))) }).collect()
            }
            Op::Interpolate { x, taps } => {
                let x = of(*x);
                let mut read = Vec::new();
                (0..n).map(|i| { read.clear(); taps.each(i, &mut |e, _| read.push(x[e])); self.decide(read.iter().copied()) }).collect()
            }
            // the first channel a result reads stands for all: which worker computes a number does not change it
            Op::Conv { x, group, win, .. } => {
                let (space, out) = (win.in_len(), win.out_len());
                let (samples, m) = (self.g.values[node.out].dims[0], self.g.values[node.out].dims[1]);
                let channels = self.g.values[*x].dims[1];
                let mut all = Vec::with_capacity(n);
                for s in 0..samples {
                    let first: Vec<Vec<u32>> = (0..*group).map(|q| {
                        let at = (s * channels + q * (channels / group)) * space;
                        (0..out).map(|o| { let mut read = Vec::new(); win.taps(o, |_, i| read.push(self.label(*x, at + i))); self.decide(read.into_iter()) }).collect()
                    }).collect();
                    (0..m).for_each(|c| all.extend(&first[c / (m / group)]));
                }
                all
            }
            Op::ConvTranspose { x, group, win, .. } => {
                let (space, out) = (win.out_len(), win.in_len());
                let (samples, m) = (self.g.values[node.out].dims[0], self.g.values[node.out].dims[1]);
                let channels = self.g.values[*x].dims[1];
                let mut all = Vec::with_capacity(n);
                for s in 0..samples {
                    let first: Vec<Vec<u32>> = (0..*group).map(|q| {
                        let at = (s * channels + q * (channels / group)) * space;
                        (0..out).map(|o| { let mut read = Vec::new(); win.sources(o, |_, i| read.push(self.label(*x, at + i))); self.decide(read.into_iter()) }).collect()
                    }).collect();
                    (0..m).for_each(|c| all.extend(&first[c / (m / group)]));
                }
                all
            }
            _ => (0..n).map(|i| self.decide(crate::oprun::reads(&self.g, k, i).into_iter().map(|(v, e)| self.label(v, e)))).collect(),
        }
    }

    /// The Attention whose last product is node `out`, if it is one between tokens of different places.
    fn attention(&self, out: usize) -> SplitResult<Option<Attention>> {
        let Op::MatMul { a, .. } = &self.g.nodes[out].op else { return Ok(None) };
        let Kind::Node(softmax) = self.g.values[*a].kind else { return Ok(None) };
        // (a tensor put together here has no number among the original's nodes)
        let Some(Op::Softmax { x, .. }) = self.g.nodes.get(softmax).map(|n| &n.op) else { return Ok(None) };
        let (mut at, mut chain) = (*x, Vec::new());
        let score = loop {
            let Kind::Node(k) = self.g.values[at].kind else { return Ok(None) };
            match &self.g.nodes[k].op {
                Op::MatMul { a, b, .. } if self.g.is_variable(*a) && self.g.is_variable(*b) => break k,
                Op::Binary { a, b, .. } => {
                    chain.push(k);
                    at = if self.g.is_variable(*a) { *a } else { *b };
                }
                Op::Unary { x, .. } => {
                    chain.push(k);
                    at = *x;
                }
                _ => return Ok(None),
            }
        };
        chain.reverse();
        // whether the queries or the keys are of more than one place
        let Op::MatMul { a, b, .. } = &self.g.nodes[score].op else { unreachable!() };
        let places = |v: ValueId| (0..self.g.values[v].len()).map(|e| self.label(v, e) & !MIXED).filter(|&l| l != FREE).collect::<BTreeSet<u32>>();
        let (rows, cols) = (places(*a), places(*b));
        Ok((cols.len() > 1 || (cols.len() == 1 && rows.len() > 1)).then_some(Attention { score, chain, softmax, out }))
    }

    /// Gives a weight matrix that reads tokens put together from several tensors (a stored class token beside the patches,
    /// say) one tensor to read, each number where its token is: what is computed from a token is then found alike for all.
    fn join_tokens(&mut self, k: usize) {
        let Op::MatMul { a, b, .. } = self.g.nodes[k].op else { return };
        let Kind::View(of) = &self.g.values[a].kind else { return };
        if self.g.is_variable(b) || of.roots().collect::<BTreeSet<ValueId>>().len() < 2 {
            return;
        }
        let (n, dims, name) = (self.g.values[a].len(), self.g.values[a].dims.clone(), format!("{}/tokens", self.g.nodes[k].name));
        let labels = (0..n).map(|e| self.label(a, e)).collect();
        let out = self.add_value(name.clone(), dims, Kind::Node(usize::MAX));
        self.labels[out] = labels;
        self.nodes.push(OpNode { name, onnx_op: self.g.nodes[k].onnx_op.clone(), op: Op::Reduce { x: a, base: (0..n as u32).collect(), offs: vec![0], mean: false }, out });
        let Op::MatMul { a, .. } = &mut self.g.nodes[k].op else { unreachable!() };
        *a = out;
    }

    fn add_value(&mut self, name: String, dims: Vec<usize>, kind: Kind) -> ValueId {
        self.g.values.push(Value { name, dims, int: false, small: false, kind });
        self.labels.push(Vec::new());
        self.g.values.len() - 1
    }

    fn view(&mut self, name: &str, dims: Vec<usize>, of: Refs) -> ValueId {
        debug_assert_eq!(dims.iter().product::<usize>(), of.len());
        self.add_value(format!("{name}/view"), dims, Kind::View(Elements::List(of)))
    }

    fn constant(&mut self, name: &str, dims: Vec<usize>, data: Vec<f64>) -> ValueId {
        // numbers of the model's format
        let data = data.into_iter().map(|x| self.g.format.round(x)).collect::<Vec<_>>();
        self.add_value(format!("{name}/constant"), dims, Kind::Const { data: data.into(), param: false })
    }

    /// Adds a node; `workers`: who computes its elements, in runs.
    fn add(&mut self, like: usize, what: &str, op: Op, dims: Vec<usize>, workers: RunList<usize>) -> ValueId {
        let (name, onnx_op) = (format!("{}/{what}", self.g.nodes[like].name), self.g.nodes[like].onnx_op.clone());
        let out = self.add_value(name.clone(), dims, Kind::Node(usize::MAX));
        debug_assert_eq!(workers.len(), self.g.values[out].len());
        self.nodes.push(OpNode { name, onnx_op, op, out });
        self.workers.insert(out, workers);
        out
    }

    /// What lies between the inputs of the weight matrices and these numbers (`wanted`: the number of a value and its
    /// column of the Attention).
    fn region(&self, wanted: impl Iterator<Item = ((u32, u32), u32)>, columns: usize, node: usize) -> SplitResult<Region> {
        const NONE: u32 = u32::MAX;
        let node = &self.g.nodes[node];
        let mut col: BTreeMap<ValueId, Vec<u32>> = BTreeMap::new();
        let mark = |col: &mut BTreeMap<ValueId, Vec<u32>>, (v, e): (usize, usize), j: u32| -> SplitResult<()> {
            if self.is_const(v) {
                return Ok(());
            }
            let slot = &mut col.entry(v).or_insert_with(|| vec![NONE; self.g.values[v].len()])[e];
            if *slot != NONE && *slot != j {
                return Err(not(node, "a number goes into the keys or values of two tokens"));
            }
            *slot = j;
            Ok(())
        };
        for ((v, e), j) in wanted {
            mark(&mut col, (v as usize, e as usize), j)?;
        }
        let (mut nodes, mut begin) = (Vec::new(), BTreeSet::new());
        // from the last node to the first: a value's marks are complete when its node is reached
        loop {
            let next = col.keys().filter(|v| !begin.contains(*v)).filter_map(|&v| if let Kind::Node(k) = self.g.values[v].kind { Some(k) } else { None }).filter(|k| !nodes.contains(k)).max();
            let Some(k) = next else { break };
            nodes.push(k);
            let marks = col[&self.g.nodes[k].out].clone();
            let marked = marks.iter().enumerate().filter(|(_, &j)| j != NONE).map(|(i, &j)| (i, j));
            match &self.g.nodes[k].op {
                Op::Unary { x, .. } => {
                    for (i, j) in marked {
                        mark(&mut col, self.g.root(*x, i), j)?;
                    }
                }
                Op::Binary { a, b, ia, ib, .. } => {
                    for (i, j) in marked {
                        mark(&mut col, self.g.root(*a, ia.at(i)), j)?;
                        mark(&mut col, self.g.root(*b, ib.at(i)), j)?;
                    }
                }
                Op::Reduce { x, base, offs, .. } => {
                    for (i, j) in marked {
                        for &o in offs {
                            mark(&mut col, self.g.root(*x, (base[i] + o) as usize), j)?;
                        }
                    }
                }
                Op::MatMul { a, b, rows, inner, cols, ba, .. } if !self.g.is_variable(*b) => {
                    let mut last = (usize::MAX, NONE);
                    for (i, j) in marked {
                        let row = ba[i / (rows * cols)] as usize * rows + i % (rows * cols) / cols;
                        if last != (row, j) {
                            // the row as a whole: weights that also make queries are not taken apart
                            let start = i / cols * cols;
                            for e in start..start + cols {
                                mark(&mut col, (self.g.nodes[k].out, e), j)?;
                            }
                            for t in 0..*inner {
                                let r = self.g.root(*a, row * inner + t);
                                mark(&mut col, r, j)?;
                                begin.insert(r.0);
                            }
                            last = (row, j);
                        }
                    }
                }
                _ => return Err(not(&self.g.nodes[k], "it lies between a token and its key or value and is not computed for a mean of tokens")),
            }
        }
        if let Some(v) = col.keys().find(|v| !begin.contains(v) && matches!(self.g.values[**v].kind, Kind::Input)) {
            return Err(not(node, format!("a key or value is computed from {:?} without a weight matrix", self.g.values[*v].name)));
        }
        if begin.iter().any(|v| self.is_const(*v) || nodes.iter().any(|&k| self.g.nodes[k].out == *v)) {
            return Err(not(node, "two weight matrices, one behind the other, lie between a token and its key or value"));
        }
        nodes.reverse();
        let (mut of, mut rank) = (BTreeMap::new(), BTreeMap::new());
        for (v, marks) in col {
            let mut lists: Vec<Vec<u32>> = vec![Vec::new(); columns];
            let mut place = vec![NONE; marks.len()];
            for (e, &j) in marks.iter().enumerate().filter(|(_, &j)| j != NONE) {
                place[e] = lists[j as usize].len() as u32;
                lists[j as usize].push(e as u32);
            }
            if lists.iter().any(|l| l.len() != lists[0].len()) {
                return Err(not(node, "the tokens' keys and values are not computed alike"));
            }
            of.insert(v, lists);
            rank.insert(v, place);
        }
        Ok(Region { nodes, of, rank, begin })
    }

    /// A view of what the nodes read for sets of columns: for every set and every `every`-th of a column's elements of the
    /// node's result, the `n` elements `read(element, t)` of `v`. `at`: where the numbers of the region are for the
    /// sets. Stored numbers that differ between the members of a set are averaged.
    #[allow(clippy::too_many_arguments)]
    fn read_alike(&mut self, region: &Region, node: &OpNode, sets: &[Vec<u32>], at: &BTreeMap<ValueId, Refs>, v: ValueId, every: usize, n: usize, read: &dyn Fn(usize, usize) -> usize) -> SplitResult<ValueId> {
        let lists = &region.of[&node.out];
        let c = lists[0].len() / every;
        let mut refs = Refs::with_capacity(sets.len() * c * n);
        let mut stored: BTreeMap<ValueId, Vec<f64>> = BTreeMap::new();
        let mut averaged: Vec<f64> = Vec::new();
        let mut places = Vec::new();
        let unlike = || not(node, "the tokens' keys and values are not computed alike");
        for (i, set) in sets.iter().enumerate() {
            for o in 0..c {
                for t in 0..n {
                    let of = |j: u32| self.g.root(v, read(lists[j as usize][o * every] as usize, t));
                    let (r, e) = of(set[0]);
                    if let Some(&place) = region.rank.get(&r).map(|l| &l[e]) {
                        if set[1..].iter().map(|&j| of(j)).any(|(q, e)| q != r || region.rank[&r][e] != place) {
                            return Err(unlike());
                        }
                        refs.push(at[&r][i * region.of[&r][0].len() + place as usize]);
                    } else if set[1..].iter().all(|&j| of(j) == (r, e)) {
                        refs.push((r as u32, e as u32));
                    } else {
                        let mut sum = 0.0;
                        for &j in set {
                            let (r, e) = of(j);
                            if !self.is_const(r) {
                                return Err(unlike());
                            }
                            sum += stored.entry(r).or_insert_with(|| self.g.stored(r).unwrap_or_default()).get(e).ok_or_else(unlike)?;
                        }
                        places.push(refs.len());
                        refs.push((0, averaged.len() as u32));
                        averaged.push(sum / set.len() as f64);
                    }
                }
            }
        }
        if !averaged.is_empty() {
            let v = self.constant(&node.name, vec![averaged.len()], averaged);
            places.into_iter().for_each(|p| refs[p].0 = v as u32);
        }
        Ok(self.view(&node.name, vec![sets.len() * c, n], refs))
    }

    /// Computes the numbers of the region for sets of columns: a set stands for the mean of its members. `at`: per
    /// beginning value the numbers of the set's token, set after set; every value of the region is added to it.
    fn replay(&mut self, region: &Region, sets: &[Vec<u32>], at: &mut BTreeMap<ValueId, Refs>, worker: usize, what: &str) -> SplitResult<()> {
        for &k in &region.nodes {
            let node = self.g.nodes[k].clone();
            let lists = &region.of[&node.out];
            let (m, c) = (sets.len(), lists[0].len());
            let mut workers = RunList::new();
            workers.push(worker, m * c);
            let each = Even::new(0, &[m * c], &[1]);
            let op = match &node.op {
                Op::Unary { x, f } => Op::Unary { x: self.read_alike(region, &node, sets, at, *x, 1, 1, &|e, _| e)?, f: *f },
                Op::Binary { a, b, f, ia, ib } => {
                    let a = self.read_alike(region, &node, sets, at, *a, 1, 1, &|e, _| ia.at(e))?;
                    let b = self.read_alike(region, &node, sets, at, *b, 1, 1, &|e, _| ib.at(e))?;
                    Op::Binary { a, b, f: *f, ia: each.clone(), ib: each }
                }
                Op::Reduce { x, base, offs, mean } => {
                    let x = self.read_alike(region, &node, sets, at, *x, 1, offs.len(), &|e, t| (base[e] + offs[t]) as usize)?;
                    Op::Reduce { x, base: (0..m * c).map(|i| (i * offs.len()) as u32).collect(), offs: (0..offs.len() as u32).collect(), mean: *mean }
                }
                Op::MatMul { a, b, rows, inner, cols, ba, bb, c: bias, alpha, beta } => {
                    // whole rows, all with the same weights
                    let batch = |e: u32| bb[e as usize / (rows * cols)];
                    let first = &lists[0];
                    let whole = |l: &Vec<u32>| l.chunks(*cols).all(|r| r.len() == *cols && r[0] as usize % cols == 0 && r.iter().enumerate().all(|(q, &e)| e == r[0] + q as u32));
                    let biased = |e: u32| bias.as_ref().map(|(_, ci)| ci[e as usize]);
                    if !sets.iter().flatten().all(|&j| { let l = &lists[j as usize]; whole(l) && l.iter().zip(first).all(|(&e, &f)| batch(e) == batch(first[0]) && biased(e) == biased(f)) }) {
                        return Err(not(&node, "the tokens' keys and values are not computed alike"));
                    }
                    let x = self.read_alike(region, &node, sets, at, *a, *cols, *inner, &|e, t| (ba[e / (rows * cols)] as usize * rows + e % (rows * cols) / cols) * inner + t)?;
                    let bias = bias.as_ref().map(|(v, ci)| (*v, (0..m).flat_map(|_| first.iter().map(|&e| ci[e as usize])).collect()));
                    Op::MatMul { a: x, b: *b, rows: m * c / cols, inner: *inner, cols: *cols, ba: vec![0], bb: vec![batch(first[0])], c: bias, alpha: *alpha, beta: *beta }
                }
                _ => unreachable!("Rewriter::region lets no other operator through"),
            };
            let out = self.add(k, what, op, vec![m, c], workers);
            at.insert(node.out, (0..(m * c) as u32).map(|i| (out as u32, i)).collect());
        }
        Ok(())
    }

    /// Puts the Attention `t` together anew: one for every part, and one for the tokens without a place.
    fn convert(&mut self, t: &Attention) -> SplitResult<()> {
        let (score, last) = (self.g.nodes[t.score].clone(), self.g.nodes[t.out].clone());
        let Op::MatMul { a: query, b: key, rows, inner, cols, ba, bb, c: None, alpha, beta } = score.op.clone() else {
            return Err(not(&score, "a product with an addition"));
        };
        let Op::MatMul { b: value, rows: rows_out, inner: inner_out, cols: width, ba: ref turn, bb: ref vb, c: None, alpha: alpha_out, beta: beta_out, .. } = last.op else {
            return Err(not(&last, "a product with an addition"));
        };
        let heads = ba.len();
        let Op::Softmax { base, offs, .. } = &self.g.nodes[t.softmax].op else { unreachable!() };
        let whole_rows = offs.iter().copied().eq(0..cols as u32) && (0..heads * rows).all(|r| (0..cols).all(|j| base.at(r * cols + j) == r * cols));
        if !whole_rows || (rows_out, inner_out) != (rows, cols) || !turn.iter().copied().eq(0..heads as u32) || vb.len() != heads {
            return Err(not(&last, "the product with the values does not take the scores as they are"));
        }
        // between the scores and `Softmax`: the same number for all of them
        let mut scales: Vec<(usize, bool, f64)> = Vec::new();
        for &k in &t.chain {
            let node = &self.g.nodes[k];
            let n = self.g.values[node.out].len();
            match &node.op {
                Op::Unary { .. } => scales.push((k, true, 0.0)),
                Op::Binary { a, b, ia, ib, .. } => {
                    let first = self.g.is_variable(*a);
                    let (from, at, other, other_at) = if first { (*a, ia, *b, ib) } else { (*b, ib, *a, ia) };
                    let stored = (!self.g.is_variable(other)).then(|| self.g.stored(other)).flatten();
                    let same = stored.and_then(|s| { let x = *s.first()?; s.iter().all(|y| y.to_bits() == x.to_bits()).then_some(x) });
                    match same {
                        Some(x) if n == heads * rows * cols && (0..n).all(|i| at.at(i) == i) && self.g.values[from].len() == n && matches!(self.g.values[from].kind, Kind::Node(_)) => scales.push((k, first, x)),
                        _ => return Err(not(node, format!("something other than one number for all (a mask, say) is put on the scores of an Attention ({} values)", other_at.len()))),
                    }
                }
                _ => unreachable!(),
            }
        }
        let column_of_key = |h: usize, x: usize, j: usize| (bb[h] as usize * inner + x) * cols + j;
        let column_of_value = |h: usize, j: usize, q: usize| (vb[h] as usize * cols + j) * width + q;
        let row_of_query = |h: usize, i: usize, x: usize| (ba[h] as usize * rows + i) * inner + x;
        let one_place = |l: u32, what: &str| if l & MIXED == 0 { Ok(l) } else { Err(not(&score, format!("a {what} is computed from several places"))) };
        let place_of_column: Vec<u32> = (0..cols).map(|j| one_place(self.decide((0..heads).flat_map(|h| (0..inner).map(move |x| (h, x))).map(|(h, x)| self.label(key, column_of_key(h, x, j)))), "key")).collect::<SplitResult<_>>()?;
        let place_of_row: Vec<u32> = (0..rows).map(|i| one_place(self.decide((0..heads).flat_map(|h| (0..inner).map(move |x| (h, x))).map(|(h, x)| self.label(query, row_of_query(h, i, x)))), "query")).collect::<SplitResult<_>>()?;
        let root = |s: &Self, v: ValueId, e: usize| { let (r, e) = s.g.root(v, e); (r as u32, e as u32) };
        let wanted = (0..heads).flat_map(|h| (0..cols).map(move |j| (h, j))).flat_map(|(h, j)| {
            let keys = (0..inner).map(move |x| (key, column_of_key(h, x, j)));
            let values = (0..width).map(move |q| (value, column_of_value(h, j, q)));
            keys.chain(values).map(move |r| (r, j as u32))
        });
        let region = self.region(wanted.map(|((v, e), j)| (root(self, v, e), j)), cols, t.score)?;

        // who refers to what: tokens of the same place are told apart by their number at it
        let mut at_place: BTreeMap<u32, u32> = BTreeMap::new();
        let slot: Vec<u32> = place_of_column.iter().map(|&p| { let n = at_place.entry(p).or_default(); *n += 1; *n - 1 }).collect();
        let part = |p: u32| if p == FREE { self.parts } else { self.part_of_place[p as usize] };
        let row_part: Vec<usize> = place_of_row.iter().map(|&p| part(p)).collect();
        let free: Vec<u32> = (0..cols as u32).filter(|&j| place_of_column[j as usize] == FREE).collect();
        self.free_tokens = self.free_tokens.max(free.len());
        let mut sets: Vec<Vec<u32>> = Vec::new();
        let mut owner: Vec<usize> = Vec::new();
        let mut number: BTreeMap<Vec<u32>, u32> = BTreeMap::new();
        struct Seen { own: Vec<u32>, halo: Vec<u32>, far: Vec<u32> }
        let seen: Vec<Seen> = (0..=self.parts).map(|q| {
            let (mut own, mut halo) = (Vec::new(), Vec::new());
            let mut groups: BTreeMap<(usize, u32, u32), Vec<u32>> = BTreeMap::new();
            if row_part.contains(&q) {
                for j in 0..cols as u32 {
                    let p = place_of_column[j as usize];
                    match () {
                        () if p == FREE => {}
                        () if part(p) == q => own.push(j),
                        () if q < self.parts && self.near[p as usize][q] => halo.push(j),
                        () => groups.entry((part(p), self.group[p as usize], slot[j as usize])).or_default().push(j),
                    }
                }
            }
            let far = groups.into_iter().map(|((from, _, _), members)| *number.entry(members).or_insert_with_key(|m| { sets.push(m.clone()); owner.push(from); sets.len() as u32 - 1 })).collect();
            Seen { own, halo, far }
        }).collect();
        for (q, s) in seen.iter().enumerate().take(self.parts) {
            let most = &mut self.seen[q];
            *most = (most.0.max(s.halo.len()), most.1.max(s.far.len()));
        }

        // the means, each on the part that has the tokens; then their keys and values on the global model
        let mut means: BTreeMap<ValueId, Refs> = BTreeMap::new();
        if !sets.is_empty() {
            for &v in &region.begin {
                let lists = &region.of[&v];
                let w = lists[0].len();
                let mut refs = vec![(0, 0); sets.len() * w];
                let sizes: BTreeSet<usize> = sets.iter().map(Vec::len).collect();
                for n in sizes {
                    let of_size: Vec<usize> = (0..sets.len()).filter(|&i| sets[i].len() == n).collect();
                    let mut read = Refs::with_capacity(of_size.len() * w * n);
                    let mut workers = RunList::new();
                    for &i in &of_size {
                        (0..w).for_each(|o| read.extend(sets[i].iter().map(|&j| (v as u32, lists[j as usize][o]))));
                        workers.push(owner[i], w);
                    }
                    let mean: Refs = if n == 1 {
                        read
                    } else {
                        let len = of_size.len() * w;
                        let x = self.view(&score.name, vec![len, n], read);
                        let out = self.add(t.score, &format!("mean of {n}"), Op::Reduce { x, base: (0..len).map(|i| (i * n) as u32).collect(), offs: (0..n as u32).collect(), mean: true }, vec![of_size.len(), w], workers);
                        (0..len as u32).map(|i| (out as u32, i)).collect()
                    };
                    for (l, &i) in of_size.iter().enumerate() {
                        refs[i * w..(i + 1) * w].copy_from_slice(&mean[l * w..(l + 1) * w]);
                    }
                }
                means.insert(v, refs);
            }
            self.replay(&region, &sets, &mut means, self.parts, "means")?;
        }

        let mut result: Refs = vec![(0, 0); heads * rows * width];
        for (q, s) in seen.iter().enumerate() {
            let mine: Vec<usize> = (0..rows).filter(|&i| row_part[i] == q).collect();
            if mine.is_empty() {
                continue;
            }
            let what = if q == self.parts { "without a place".to_string() } else { format!("part {q}") };
            // the tokens of the halo come as they are; the part computes their keys and values
            let halo_sets: Vec<Vec<u32>> = s.halo.iter().map(|&j| vec![j]).collect();
            let mut halo: BTreeMap<ValueId, Refs> = region.begin.iter().map(|&v| (v, halo_sets.iter().flat_map(|j| region.of[&v][j[0] as usize].iter().map(|&e| (v as u32, e))).collect())).collect();
            if !halo_sets.is_empty() {
                self.replay(&region, &halo_sets, &mut halo, q, &format!("halo of {what}"))?;
            }
            // per column of the new Attention: the column it stands for, and where its numbers are
            enum Of { Itself, Halo(usize), Mean(usize) }
            let columns: Vec<(u32, Of, usize)> = s.own.iter().chain(&free).map(|&j| (j, Of::Itself, 1))
                .chain(s.halo.iter().enumerate().map(|(i, &j)| (j, Of::Halo(i), 1)))
                .chain(s.far.iter().map(|&i| (sets[i as usize][0], Of::Mean(i as usize), sets[i as usize].len())))
                .collect();
            let find = |s: &Self, c: &(u32, Of, usize), v: ValueId, e: usize| -> SplitResult<(u32, u32)> {
                let (r, e) = s.g.root(v, e);
                let (i, of) = match c.1 {
                    Of::Itself => return Ok((r as u32, e as u32)),
                    Of::Halo(i) => (i, &halo),
                    Of::Mean(i) => (i, &means),
                };
                let rank = region.rank.get(&r).ok_or_else(|| not(&score, "a key or value is a stored number"))?[e];
                Ok(of[&r][i * region.of[&r][0].len() + rank as usize])
            };
            let (r, c) = (mine.len(), columns.len());
            let pairs = |a: usize, b: usize| (0..a).flat_map(move |x| (0..b).map(move |y| (x, y)));
            let queries: Refs = (0..heads).flat_map(|h| mine.iter().flat_map(move |&i| (0..inner).map(move |x| (h, i, x)))).map(|(h, i, x)| root(self, query, row_of_query(h, i, x))).collect();
            let mut keys = Refs::with_capacity(heads * inner * c);
            let mut values = Refs::with_capacity(heads * c * width);
            for h in 0..heads {
                for (x, l) in pairs(inner, c) {
                    keys.push(find(self, &columns[l], key, column_of_key(h, x, columns[l].0 as usize))?);
                }
                for (l, x) in pairs(c, width) {
                    values.push(find(self, &columns[l], value, column_of_value(h, columns[l].0 as usize, x))?);
                }
            }
            let (a, b) = (self.view(&score.name, vec![heads, r, inner], queries), self.view(&score.name, vec![heads, inner, c], keys));
            let v = self.view(&last.name, vec![heads, c, width], values);
            let runs = |n: usize| { let mut w = RunList::new(); w.push(q, n); w };
            let (len, batches) = (heads * r * c, (0..heads as u32).collect::<Vec<_>>());
            let (each, same) = (Even::new(0, &[len], &[1]), Even::new(0, &[len], &[0]));
            let dims = vec![heads, r, c];
            let mut at = self.add(t.score, &what, Op::MatMul { a, b, rows: r, inner, cols: c, ba: batches.clone(), bb: batches.clone(), c: None, alpha, beta }, dims.clone(), runs(len));
            for &(k, first, x) in &scales {
                let op = match self.g.nodes[k].op.clone() {
                    Op::Unary { f, .. } => Op::Unary { x: at, f },
                    Op::Binary { f, .. } => {
                        let x = self.constant(&self.g.nodes[k].name.clone(), vec![1], vec![x]);
                        if first { Op::Binary { a: at, b: x, f, ia: each.clone(), ib: same.clone() } } else { Op::Binary { a: x, b: at, f, ia: same.clone(), ib: each.clone() } }
                    }
                    _ => unreachable!(),
                };
                at = self.add(k, &what, op, dims.clone(), runs(len));
            }
            if columns.iter().any(|c| c.2 > 1) {
                let sizes = self.constant(&score.name, vec![c], columns.iter().map(|c| libm::log(c.2 as f64)).collect());
                at = self.add(t.softmax, &format!("{what}/sizes of the groups"), Op::Binary { a: at, b: sizes, f: Binary::Add, ia: each, ib: Even::new(0, &[heads * r, c], &[0, 1]) }, dims.clone(), runs(len));
            }
            let weights = self.add(t.softmax, &what, Op::Softmax { x: at, base: Even::new(0, &[heads * r, c], &[c as isize, 0]), offs: (0..c as u32).collect() }, dims, runs(len));
            let out = self.add(t.out, &what, Op::MatMul { a: weights, b: v, rows: r, inner: c, cols: width, ba: batches.clone(), bb: batches, c: None, alpha: alpha_out, beta: beta_out }, vec![heads, r, width], runs(heads * r * width));
            for h in 0..heads {
                for (l, &i) in mine.iter().enumerate() {
                    for x in 0..width {
                        result[(h * rows + i) * width + x] = (out as u32, ((h * r + l) * width + x) as u32);
                    }
                }
            }
        }
        // the result under its old number, for the nodes that read it
        let n = result.len();
        let x = self.view(&last.name, vec![n], result);
        self.nodes.push(OpNode { op: Op::Reduce { x, base: (0..n as u32).collect(), offs: vec![0], mean: false }, ..last });
        self.labels[self.g.nodes[t.out].out] = (0..n).map(|e| place_of_row[e / width % rows]).collect();
        self.found += 1;
        Ok(())
    }
}

/// The most bytes of given and computed numbers that are held at one time when the nodes run in order and a value is given
/// back after the last node that reads it. Only the values `mine` says count: `mine(value, reader)` is asked for the value's
/// own node (`None`) and for every node that reads it.
pub(crate) fn most_held(g: &OpGraph, mine: &dyn Fn(ValueId, Option<usize>) -> bool) -> u64 {
    let n = g.nodes.len();
    // from where to where each value is held
    let mut from: Vec<Option<usize>> = vec![None; g.values.len()];
    let mut to = vec![0; g.values.len()];
    let mut own = vec![false; g.values.len()];
    for v in g.inputs.iter().copied().filter(|&v| mine(v, None)) {
        (from[v], own[v]) = (Some(0), true);
    }
    for (k, node) in g.nodes.iter().enumerate() {
        for v in node.op.operands() {
            let mut roots: Vec<ValueId> = match &g.values[v].kind { Kind::View(of) => of.roots().collect(), _ => vec![v] };
            roots.sort_unstable();
            roots.dedup();
            for r in roots.into_iter().filter(|&r| !matches!(g.values[r].kind, Kind::Const { .. })) {
                let reads = mine(r, Some(k));
                if reads && from[r].is_none() {
                    from[r] = Some(k);
                }
                if reads || own[r] {
                    to[r] = k;
                }
            }
        }
        if mine(node.out, None) {
            (from[node.out], own[node.out], to[node.out]) = (Some(k), true, k);
        }
    }
    let mut change = vec![0i64; n + 2];
    for (v, value) in g.values.iter().enumerate() {
        if let Some(a) = from[v] {
            let bytes = value.len() as i64 * if value.int { 8 } else { g.format.bytes() as i64 };
            change[a] += bytes;
            change[to[v].max(a) + 1] -= bytes;
        }
    }
    let (mut held, mut most) = (0, 0);
    for c in change {
        held += c;
        most = most.max(held);
    }
    most as u64
}

/// What a model takes in one inference as it is. What has no place is not counted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Work {
    /// Of a place, on average: operations, and the bytes of the numbers held at one time. Every token goes through the same weights; what
    /// tells one place from another is only where a convolution's window ends at the edge of a picture, and that would make
    /// the parts ragged.
    pub place: (u64, u64),
    /// Bytes of the stored numbers.
    pub stored: u64,
    /// Bytes of a token's keys in all Attentions together: about what a token sends to a part beside it.
    pub token: u64,
}

pub fn work_of_places(g: &OpGraph, place_of_input: &[Option<usize>], places: &Places) -> SplitResult<Work> {
    let everywhere = vec![0; places.len()];
    let mut s = Rewriter::new(g, &places.pos, place_of_input, &everywhere, 1, Vec::new(), Vec::new());
    let (mut work, mut token) = (0u64, 0);
    for k in 0..g.nodes.len() {
        if s.is_stored(k) {
            s.fold(k)?;
            continue;
        }
        let out = g.nodes[k].out;
        s.labels[out] = match s.attention(k)? {
            Some(t) => {
                // a token's result is its own
                let Op::MatMul { a, rows, inner, ba, .. } = &g.nodes[t.score].op else { unreachable!() };
                token += (ba.len() * inner) as u64 * g.format.bytes();
                let row: Vec<u32> = (0..ba.len() * rows).map(|r| s.decide((0..*inner).map(|x| s.label(*a, (ba[r / rows] as usize * rows + r % rows) * inner + x)))).collect();
                let width = g.values[out].len() / row.len();
                (0..g.values[out].len()).map(|e| row[e / width]).collect()
            }
            None => s.places_of(k),
        };
        for (i, _) in s.labels[out].iter().enumerate().filter(|(_, l)| **l & !MIXED != FREE) {
            work += crate::oprun::cost(g, k, i).0;
        }
    }
    let stored = g.values.iter().map(|v| if let Kind::Const { data, .. } = &v.kind { data.len() as u64 * g.format.bytes() } else { 0 }).sum();
    let n = places.len() as u64;
    Ok(Work { place: (work.div_ceil(n), most_held(g, &|_, reader| reader.is_none()).div_ceil(n)), stored, token })
}

/// The group of every place: `pool` steps of the grid the places lie on, along every axis.
fn groups(places: &Places, pool: usize) -> Vec<u32> {
    let axes: Vec<Vec<usize>> = (0..3).map(|c| {
        let mut at: Vec<f64> = places.pos.iter().map(|p| p[c]).collect();
        at.sort_by(f64::total_cmp);
        at.dedup();
        // the step is the smallest distance of two places along the axis
        let step = at.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min);
        places.pos.iter().map(|p| if step.is_finite() { libm::round((p[c] - at[0]) / step) as usize / pool } else { 0 }).collect()
    }).collect();
    let mut number: BTreeMap<[usize; 3], u32> = BTreeMap::new();
    (0..places.len()).map(|i| { let n = number.len() as u32; *number.entry([axes[0][i], axes[1][i], axes[2][i]]).or_insert(n) }).collect()
}

/// Gives `g` those of `nodes` (in order) that its outputs need. What nothing reads any more is emptied; the numbers of the
/// values stay.
pub(crate) fn only_needed(g: &mut OpGraph, nodes: Vec<OpNode>) {
    let mut needed = vec![false; g.values.len()];
    let need = |g: &OpGraph, needed: &mut Vec<bool>, v: ValueId| {
        needed[v] = true;
        if let Kind::View(of) = &g.values[v].kind {
            of.roots().for_each(|r| needed[r] = true);
        }
    };
    g.outputs.iter().for_each(|&v| need(g, &mut needed, v));
    let mut kept = Vec::with_capacity(nodes.len());
    for node in nodes.into_iter().rev() {
        if needed[node.out] {
            node.op.operands().into_iter().for_each(|v| need(g, &mut needed, v));
            kept.push(node);
        }
    }
    kept.reverse();
    kept.iter().enumerate().for_each(|(k, n)| g.values[n.out].kind = Kind::Node(k));
    for (value, _) in g.values.iter_mut().zip(&needed).filter(|(value, needed)| !**needed && !matches!(value.kind, Kind::Input)) {
        value.dims = vec![0];
        value.kind = Kind::Const { data: Vec::new().into(), param: false };
    }
    g.params.retain(|&v| needed[v]);
    g.nodes = kept;
}

/// Rewrites the Attentions of `g` for the parts `part_of_place` ([module description](self)). `place_of_input`: the place of
/// every input number, one input after the other. `E_MODE_UNSUPPORTED`, naming the node, for an Attention of another form;
/// `Ok(None)` for a model without an Attention between tokens of different places.
pub fn rewrite(g: &OpGraph, place_of_input: &[Option<usize>], places: &Places, graph: &PlaceGraph, part_of_place: &[usize], reach: Reach) -> SplitResult<Option<Rewritten>> {
    let given: usize = g.inputs.iter().map(|&v| g.values[v].len()).sum();
    if place_of_input.len() != given || part_of_place.len() != places.len() || graph.len() != places.len() {
        return Err(SplitError::bad_input("places", format!("they are for {} input numbers; the model has {given}", place_of_input.len())));
    }
    if reach.pool == 0 {
        return Err(SplitError::bad_input("--pool", "at least 1"));
    }
    let parts = part_of_place.iter().max().map_or(0, |m| m + 1);
    let within = graph.within(reach.halo);
    let near = (0..places.len()).map(|i| {
        let mut near = vec![false; parts];
        near[part_of_place[i]] = true;
        if reach.halo > 0 {
            within.adj[i].iter().for_each(|&j| near[part_of_place[j]] = true);
        }
        near
    }).collect();
    let mut s = Rewriter::new(g, &places.pos, place_of_input, part_of_place, parts, near, groups(places, reach.pool));
    for k in 0..g.nodes.len() {
        let node = &g.nodes[k];
        // what only stored numbers go into is computed once, here, and not sent
        if s.is_stored(k) {
            s.fold(k)?;
            continue;
        }
        s.join_tokens(k);
        match s.attention(k)? {
            Some(t) => s.convert(&t)?,
            None => {
                s.labels[node.out] = s.places_of(k);
                s.nodes.push(s.g.nodes[k].clone());
            }
        }
    }
    if s.found == 0 {
        return Ok(None);
    }
    let nodes = std::mem::take(&mut s.nodes);
    only_needed(&mut s.g, nodes);
    let mut worker = RunList::new();
    for r in s.g.point_ranges() {
        match s.workers.get(&r.value) {
            Some(w) => w.runs().for_each(|(&w, n)| worker.push(w, n)),
            None => s.labels[r.value].iter().for_each(|&l| worker.push(if l & !MIXED == FREE { parts } else { part_of_place[(l & !MIXED) as usize] }, 1)),
        }
    }
    Ok(Some(Rewritten { graph: s.g, worker, attentions: s.found, free_tokens: s.free_tokens, seen: s.seen }))
}
