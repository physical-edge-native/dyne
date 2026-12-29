//! The coupling graph of a model of operators: convolutions, attention, graph networks (issue #561).
//!
//! [`coupling_graph`] turns an [`OpGraph`] into the form the partitioner takes ([`CouplingGraph`]), edge by
//! edge. It extends what [`crate::entries::dense_network`] does for dense layers:
//!
//! - **Units.** A unit is one point of the model ([`OpGraph::point_ranges`]: an element of an input or of the
//!   output of an operator that reads several elements), or a group of points ([`Grain`]). The results of
//!   element-by-element operators are no units: each belongs to the point it is computed from (the first operand
//!   that is not stored in the model) and adds its work and its bytes to that point's unit.
//! - **Couplings.** From every point an element reads to the point that reads it: for a convolution, from each
//!   input element inside the kernel's window; for a `Softmax`, from every element of its row (so the row of a
//!   token is coupled to every token it attends to); for a `ScatterND` with addition, from every update added
//!   to the element. The strength is the magnitude of the stored weight the value is multiplied by (`|W|`, as
//!   for dense layers, also when it is zero), and 1 for a value that is read without a stored weight; several
//!   readings between the same two units add up. The kind is `Info`. `bytes` is the size of the distinct values
//!   the receiving unit reads from the sending unit.
//! - **Work** (`compute`): one multiply-add counts 2, one other operation on an element 1, one function (`exp`,
//!   `tanh`, `erf`, `sigmoid`) 20 ([`crate::oprun::cost`]); with `train`, the backward computation is added.
//! - **Memory.** A unit keeps the stored numbers only it reads (a dense row's weights) and, for training, its values. A run
//!   of inference holds a value only from the node that computes it to the last node that reads it, as
//!   [`crate::oprun`] does: these are the graph's [`CouplingGraph::held`], not in the units' `memory`; position 0 is
//!   that of the model's inputs, node `k` is at `k + 1`. A stored
//!   tensor with elements that several points read (a convolution's kernel) is a shared block ([`SharedParams`]): a part keeps it
//!   once if it has any unit that reads it ([`OpCoupling::part_memory`]); it is not in the units' `memory`. A table
//!   looked up by indices given at run time (an embedding) is needed whole by every unit that looks up.
//! - **Graph networks.** The list of edges is stored in the model (a model that computes it is refused when it is
//!   read, `E_DYNAMIC_SHAPE`). With [`Grain::Along`] over the axis of the nodes, a unit is (round, node): the
//!   rows of one node at one operator; all units of one node, in every round, get the same constraint group, so
//!   a node stays on one device. With [`Grain::Element`], the elements of a node's sum share a group.
//! - **Attention.** With [`Grain::Along`] over the axis of the tokens, a unit is (operator, token): the row of
//!   the `Softmax` of token `i` is in the unit of token `i` and has a coupling from every token.
//!
//! With [`Grain::Along`] the products of a `MatMul` and the rows of a `Softmax` are summed by rows, once for all
//! units that read them in the same way (`coupling_rows.rs`); the result is that of the walk over every product.
//!
//! This is the edge-by-edge form, for models small enough to list every edge. Reshape, Transpose and the other
//! operators that only move elements make no unit and no coupling of their own.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use crate::coupling_rows::{of_products, of_softmax, Outputs, Refused, Runs, Side, Stretch};
use crate::coupling::{Coupling, CouplingGraph, CouplingList, Field, Held, Kind as CouplingKind, Reach, Timescale, Unit, UnitId};
use crate::error::{SplitError, SplitResult};
use crate::numbers::Reader;
use crate::opgraph::{Binary, Kind, Op, OpGraph, ValueId};
use crate::ops::Operator;
use crate::oprun::{cost, NodeOperator, Zeros};
use crate::rational::Rational;
use crate::run_list::{RunList, StepList};
use crate::train::TrainGuarantee;

/// What a unit is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grain {
    /// One unit per point.
    Element,
    /// One unit per operator and position along an axis of the model's inputs (a token, a node of a graph): an
    /// input element's position is its index along `axis`; a point has the position of the first element it
    /// reads that has one (a sum of a `ScatterND`: its own row); the points of one operator with the same
    /// position are one unit. A point computed from stored numbers only is in the unit of the first position that
    /// reads it (`stored_rows.rs`): a row of the encoder of a graph's edges is with the node its message is computed at. Points
    /// without a position (computed from inputs with fewer axes, or read by nothing with a position) are one unit per operator.
    Along { axis: usize },
}

/// The settings of [`coupling_graph`].
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// How often the model is run, per second.
    pub rate_hz: Rational,
    pub grain: Grain,
    /// Whether the work counts a training step (forward and backward) instead of inference.
    pub train: bool,
    /// In how many segments a training step computes values again instead of keeping them ([`crate::optrain::schedule`]);
    /// 0: none is computed again.
    pub recompute: usize,
    /// What a training step sends back: every gradient term, or one sum per part and element.
    pub guarantee: TrainGuarantee,
}

impl Options {
    /// One unit per point, inference.
    pub fn new(rate_hz: Rational) -> Options {
        Options { rate_hz, grain: Grain::Element, train: false, recompute: 0, guarantee: TrainGuarantee::BitExact }
    }
}

/// A stored tensor that several units read: a part keeps it once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedParams {
    pub value: ValueId,
    pub name: String,
    /// Its size in the model's format.
    pub bytes: u64,
    /// The units that read it, increasing.
    pub units: Vec<UnitId>,
    /// Whether a training step updates it ([`OpGraph::params`]).
    pub trainable: bool,
}

/// Values of one unit that are read together: the bytes of every value of unit `src` whose readers are exactly
/// the units `readers` (increasing). See [`OpCoupling::sends`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitSends {
    pub src: UnitId,
    pub bytes: u64,
    pub readers: Vec<UnitId>,
}

/// The sums of gradient terms a training step sends back under [`TrainGuarantee::Deterministic`]. An entry reads the other
/// way round than what is sent: every part with one of the units `readers`, other than the part of `src`, sends the
/// `bytes` once to the part of `src`, however many of its units give terms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sums {
    /// To computed values, `src` being the unit that computed them. A part needs room for its sums until it sends them.
    pub values: Vec<UnitSends>,
    /// To parameters, `src` being the unit that adds the gradient. The room is counted with the parameter: a part that
    /// reads it has its gradient's too.
    pub parameters: Vec<UnitSends>,
}

/// The coupling graph of a model and how its units map to the model's points.
#[derive(Clone, Debug, PartialEq)]
pub struct OpCoupling {
    pub graph: CouplingGraph,
    /// The unit of every point.
    pub unit_of_point: RunList<UnitId>,
    pub shared: Vec<SharedParams>,
    /// Per unit: how many of the values it keeps are numbers of the model's format (not indices). Training keeps
    /// one error term for each ([`crate::optrain`]).
    pub unit_values: Vec<u64>,
    /// Per unit: how many of the stored numbers in its memory a training step updates.
    pub unit_params: Vec<u64>,
    /// For every block of the graph: its first receiving unit and the stored value that holds its weights (a
    /// convolution's kernel). Empty unless the graph was made by [`coupling_graph_with_blocks`].
    pub block_kernels: Vec<(UnitId, ValueId)>,
    /// The fallback blocks of the model ([`OpGraph::fallback`]) with the one unit each of them is: what
    /// [`crate::fallback::partition`] takes. Such a unit requires the runtime, is never cut (all the block's
    /// outputs are in it), and has the block's own figures for work and memory.
    pub fallback: Vec<(UnitId, crate::fallback::FallbackBlock)>,
    /// What the units send whose couplings alone do not say it. A unit may hold several values (`x` and `Relu(x)`),
    /// and different units may read different ones. A device that reads the unit gets every value that some unit on
    /// it reads, each once. The largest coupling from the unit into the device is that amount for every assignment
    /// if and only if the sets of values its couplings read form a chain (each contains the next). The units for
    /// which they do not are listed here, with ALL their values grouped by their readers; the bytes such a unit
    /// sends to a device are the sum over its entries with a reader there. Sorted by unit; empty for a model in
    /// which every unit's values are read together, a convolutional network for one. The graph carries the same
    /// list ([`CouplingGraph::sends`]).
    pub sends: Vec<UnitSends>,
    /// With [`Options::train`]: what the units send in one training step besides the values of the forward pass, sorted:
    /// gradient terms and updated parameters. [`crate::train_traffic`] defines them and puts them into the graph.
    /// Empty for inference and with blocks.
    pub training: Vec<UnitSends>,
    /// The part of `training` that is updated parameters, sent forward after the update; the rest is gradient terms.
    pub updates: Vec<UnitSends>,
    /// Under [`TrainGuarantee::Deterministic`]: the sums of gradient terms, which take the place of single terms.
    pub sums: Sums,
}

impl OpCoupling {
    /// The device of every point, for [`crate::oprun::infer_split`], from the device of every unit.
    pub fn device_of_point(&self, device_of_unit: &[usize]) -> SplitResult<RunList<usize>> {
        if device_of_unit.len() != self.graph.units().len() {
            return Err(SplitError::bad_input("device_of_unit", format!("{} entries for a graph of {} units", device_of_unit.len(), self.graph.units().len())));
        }
        Ok(self.unit_of_point.map(|&u| device_of_unit[u as usize]))
    }

    /// The graph with its blocks written out as single couplings, with the weights of `g` (the model the graph
    /// was made from): the edge-by-edge graph of [`coupling_graph`].
    pub fn expanded(&self, g: &OpGraph) -> SplitResult<CouplingGraph> {
        let kernels: Vec<std::borrow::Cow<'_, [f64]>> = self
            .graph
            .blocks()
            .iter()
            .map(|b| {
                let value = self.block_kernels.iter().find(|k| k.0 == b.dst_first).map(|k| k.1);
                match value.map(|v| &g.values[v].kind) {
                    Some(Kind::Const { data, .. }) => data.slice(),
                    _ => Err(SplitError::bad_input("blocks", "a block of the graph has no stored kernel in this model")),
                }
            })
            .collect::<SplitResult<_>>()?;
        let columns: Vec<u64> = self.graph.blocks().iter().map(|b| b.weights.shape[1]).collect();
        crate::blocks::expand(&self.graph, &|block, row, col| kernels[block].get((row * columns[block] + col) as usize).copied().unwrap_or(f64::NAN))
    }

    /// The bytes each of `parts` parts keeps: its units' memory, every shared block once if one of its units reads it,
    /// and the most that its units' values take at one time ([`CouplingGraph::held`]). Copies of other parts' values are
    /// not in it.
    pub fn part_memory(&self, part_of_unit: &[usize], parts: usize) -> Vec<u64> {
        let mut out = vec![0u64; parts];
        for u in self.graph.units() {
            out[part_of_unit[u.id as usize]] += u.memory;
        }
        // the change of what is held at every position
        let mut change: Vec<BTreeMap<u32, i128>> = vec![BTreeMap::new(); parts];
        for h in self.graph.held() {
            let of_part = &mut change[part_of_unit[h.unit as usize]];
            *of_part.entry(h.first).or_insert(0) += i128::from(h.bytes);
            *of_part.entry(h.last + 1).or_insert(0) -= i128::from(h.bytes);
        }
        for (part, of_part) in change.into_iter().enumerate() {
            let (mut now, mut most) = (0i128, 0i128);
            for d in of_part.into_values() {
                now += d;
                most = most.max(now);
            }
            out[part] += most as u64;
        }
        for s in &self.shared {
            let readers: BTreeSet<usize> = s.units.iter().map(|&u| part_of_unit[u as usize]).collect();
            for p in readers {
                out[p] += s.bytes;
            }
        }
        out
    }
}

const NONE: u32 = u32::MAX;

/// The points that read the elements of a stored tensor: per element NONE, the one point that reads it, or MANY.
/// A table is made only for a tensor some of whose elements differ in this; a weight of an attention, all of whose
/// elements every token reads, takes no memory here.
#[derive(Clone)]
enum ReadBy {
    /// Every element.
    All(u32),
    Each(Vec<u32>),
}

const MANY: u32 = u32::MAX - 1;

impl ReadBy {
    /// `count` readings of element `e` of `len`, the last of them by `point`.
    fn mark(&mut self, len: usize, e: usize, count: usize, point: u32) {
        if count == 0 || matches!(self, ReadBy::All(MANY)) {
            return;
        }
        if let ReadBy::All(all) = *self {
            *self = ReadBy::Each(vec![all; len]);
        }
        if let ReadBy::Each(each) = self {
            let slot = &mut each[e];
            *slot = if count == 1 && (*slot == NONE || *slot == point) { point } else { MANY };
        }
    }

    /// How many of `len` elements are read.
    fn elements(&self, len: usize) -> u64 {
        match self {
            ReadBy::All(NONE) => 0,
            ReadBy::All(_) => len as u64,
            ReadBy::Each(each) => each.iter().filter(|&&p| p != NONE).count() as u64,
        }
    }

    /// The points that read one element each, one entry per element; `None` if several points read an element.
    fn single(&self) -> Option<impl Iterator<Item = u32> + '_> {
        match self {
            ReadBy::Each(each) if !each.contains(&MANY) => Some(each.iter().copied().filter(|&p| p != NONE)),
            _ => None,
        }
    }
}

/// Who adds the gradient of each number of a parameter: the unit that reads it first in the forward order.
#[derive(Clone)]
enum AddedBy {
    /// One unit for all numbers (NONE: read by no unit yet).
    All(u32),
    Each(Vec<u32>),
}

/// The gradient terms units give each other in a training step and who reads each parameter, noted while the nodes
/// are walked. The definitions are in [`crate::train_traffic`].
struct Terms<'g> {
    g: &'g OpGraph,
    /// Whether they are counted at all.
    on: bool,
    /// Whether a part sends sums of terms: then the terms are counted at the end, from who reads what.
    summed: bool,
    /// Per value: whether it takes gradient terms at all ([`OpGraph::graded`]).
    takes: Vec<bool>,
    /// With sums, per value: whether nodes that give it terms read it, and whether others do.
    read_as: Vec<(bool, bool)>,
    /// With sums, for the values of which both are true: the elements a unit gives terms to, by (the unit that computed
    /// them, the unit that gives). For any other value the couplings say it.
    given: BTreeMap<(UnitId, UnitId), Runs>,
    added_by: Vec<AddedBy>,
    count: BTreeMap<(UnitId, UnitId), u64>,
    /// Bytes of terms that go to one of several units, which one being known only in the run.
    chosen: BTreeMap<(UnitId, Vec<UnitId>), u64>,
    /// Per parameter: the numbers each unit reads.
    param_reads: BTreeMap<ValueId, BTreeMap<UnitId, Runs>>,
    /// Per trained table that is looked up by indices known only in the run, and per position across its rows: the units
    /// that look one number up there, in the order of the run.
    looked_up: BTreeMap<(ValueId, usize), Vec<UnitId>>,
}

/// Whether node `k` gives a term to every element of the model's format it reads: not one of whole numbers, and not one
/// whose gradient goes to one of several elements ([`Terms::chosen`]).
fn gives_to_all(g: &OpGraph, k: usize) -> bool {
    !g.values[g.nodes[k].out].int && !matches!(g.nodes[k].op, Op::Pool { max: true, .. } | Op::Extreme { .. } | Op::Where { .. })
}

impl Terms<'_> {
    /// With sums: `unit` gives terms to `elements`, which `to` computed.
    fn give(&mut self, unit: UnitId, to: UnitId, elements: &Runs) {
        if self.on && self.summed && unit != to && elements.counts().any(|(v, _)| self.read_as[v] == (true, true)) {
            self.given.entry((to, unit)).or_default().insert_all(elements);
        }
    }

    fn trained(&self, v: ValueId) -> bool {
        self.on && matches!(self.g.values[v].kind, Kind::Const { param: true, .. })
    }

    /// Whether elements of `v` take gradient terms on the device that computed them.
    fn graded(&self, v: ValueId) -> bool {
        self.on && self.takes[v] && matches!(self.g.values[v].kind, Kind::Node(_))
    }

    /// `unit` reads number `e` of the stored tensor `v`: if it is the first, the gradient is added there.
    fn read(&mut self, v: ValueId, e: usize, unit: UnitId) {
        if !self.trained(v) {
            return;
        }
        self.reads(v, unit, &Runs::one(v as u32, e as u32));
        if let AddedBy::All(all) = self.added_by[v] {
            if all != NONE {
                // every number has been read before
                return;
            }
            self.added_by[v] = AddedBy::Each(vec![all; self.g.values[v].len()]);
        }
        if let AddedBy::Each(each) = &mut self.added_by[v] {
            if each[e] == NONE {
                each[e] = unit as u32;
            }
        }
    }

    /// [`Terms::read`] of the `n` numbers `e`, `e + step`, ...
    fn read_stretch(&mut self, v: ValueId, (e, step, n): (usize, isize, usize), unit: UnitId) {
        if !self.trained(v) || n == 0 {
            return;
        }
        if step != 1 {
            // (one number read `n` times, or numbers apart)
            (0..if step == 0 { 1 } else { n }).for_each(|k| self.read(v, e.wrapping_add_signed(k as isize * step), unit));
            return;
        }
        self.reads(v, unit, &Runs::range(v as u32, e as u32, n as u32));
        let len = self.g.values[v].len();
        match &mut self.added_by[v] {
            AddedBy::All(all) if *all != NONE => {}
            AddedBy::All(all) if n == len => *all = unit as u32,
            by => {
                if let AddedBy::All(all) = *by {
                    *by = AddedBy::Each(vec![all; len]);
                }
                if let AddedBy::Each(each) = by {
                    each[e..e + n].iter_mut().filter(|u| **u == NONE).for_each(|u| *u = unit as u32);
                }
            }
        }
    }

    /// One term from `unit` to each of the elements `e`, `e + step`, ... of `v` that takes any, `home` being the unit of
    /// all of them if they are computed.
    fn give_stretch(&mut self, v: ValueId, (e, step, n): (usize, isize, usize), unit: UnitId, home: Option<UnitId>) {
        if self.graded(v) {
            if let Some(home) = home {
                self.to_unit(unit, home, n as u64);
                // (the test first: the elements are listed for few values)
                if self.summed && self.read_as[v] == (true, true) {
                    self.give(unit, home, &Runs::of((0..n).map(|k| (v as u32, e.wrapping_add_signed(k as isize * step) as u32)).collect()));
                }
            }
        } else if self.trained(v) {
            if matches!(self.added_by[v], AddedBy::All(_)) {
                self.to_param(unit, v, e, n as u64);
                return;
            }
            let at = |k: usize| e.wrapping_add_signed(k as isize * step);
            let mut k = 0;
            while k < n {
                let adder = self.adder(v, at(k));
                let same = (k..n).take_while(|&k| self.adder(v, at(k)) == adder).count();
                self.to_param(unit, v, at(k), same as u64);
                k += same;
            }
        }
    }

    fn reads(&mut self, v: ValueId, unit: UnitId, numbers: &Runs) {
        if self.trained(v) {
            self.param_reads.entry(v).or_default().entry(unit).or_default().insert_all(numbers);
        }
    }

    /// The unit that takes the terms for element `e` of `v`, `home` being that of a computed value.
    fn taker(&self, v: ValueId, e: usize, home: impl FnOnce() -> Option<UnitId>) -> Option<UnitId> {
        if self.graded(v) {
            home()
        } else if self.trained(v) {
            Some(self.adder(v, e)).filter(|&u| u != NONE).map(u64::from)
        } else {
            None
        }
    }

    /// Everything as [`OpCoupling::training`]: the terms, and every number of a parameter after the update, from the
    /// unit that adds its gradient to the others that read it. Second: the latter alone ([`OpCoupling::updates`]).
    /// Third: with sums of terms, those to parameters ([`Sums::parameters`]).
    fn finish(self) -> (Vec<UnitSends>, Vec<UnitSends>, Vec<UnitSends>) {
        let bytes = self.g.format.bytes();
        let mut sent: BTreeMap<(UnitId, Vec<UnitId>), u64> = BTreeMap::new();
        for (&(from, to), &n) in &self.count {
            *sent.entry((from, vec![to])).or_insert(0) += n * bytes;
        }
        for (key, b) in &self.chosen {
            *sent.entry(key.clone()).or_insert(0) += b;
        }
        let mut updates: BTreeMap<(UnitId, Vec<UnitId>), u64> = BTreeMap::new();
        for (&v, by_unit) in self.param_reads.iter().filter(|p| p.1.len() > 1) {
            let sets: Vec<(Vec<UnitId>, &Runs)> = by_unit.iter().map(|(&u, r)| (vec![u], r)).collect();
            Runs::by_members(&sets, |_, of, who| {
                let mut from = of.start;
                while from < of.end {
                    // numbers next to each other whose gradient one unit adds
                    let adder = self.adder(v, from as usize);
                    let to = match &self.added_by[v] {
                        AddedBy::All(_) => of.end,
                        AddedBy::Each(each) => (from..of.end).find(|&e| each[e as usize] != adder).unwrap_or(of.end),
                    };
                    let others: Vec<UnitId> = who.iter().copied().filter(|&u| u != u64::from(adder)).collect();
                    if !others.is_empty() {
                        *updates.entry((u64::from(adder), others)).or_insert(0) += u64::from(to - from) * bytes;
                    }
                    from = to;
                }
            });
        }
        // whoever reads a parameter gives its number a sum, and gets the updated number
        let sums = if self.summed { updates.clone() } else { BTreeMap::new() };
        // which rows are looked up is not known, so neither is who adds the gradient of a row: some unit that looks up no
        // later than the reader itself. The most there can be: a term to every part with such a unit, and every row looked
        // up sent once to every part that looks up later
        let mut alike: BTreeMap<&Vec<UnitId>, u64> = BTreeMap::new();
        self.looked_up.values().for_each(|units| *alike.entry(units).or_insert(0) += 1);
        for (units, columns) in alike {
            let mut order: Vec<(UnitId, u64)> = Vec::new();
            for &u in units {
                match order.iter_mut().find(|x| x.0 == u) {
                    Some(x) => x.1 += 1,
                    None => order.push((u, 1)),
                }
            }
            let sorted = |of: &[(UnitId, u64)]| of.iter().map(|x| x.0).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
            for (k, &(u, n)) in order.iter().enumerate() {
                if k > 0 {
                    *sent.entry((u, sorted(&order[..k]))).or_insert(0) += n * columns * bytes;
                }
                if k + 1 < order.len() {
                    *updates.entry((u, sorted(&order[k + 1..]))).or_insert(0) += n * columns * bytes;
                }
            }
        }
        for (key, b) in &updates {
            *sent.entry(key.clone()).or_insert(0) += b;
        }
        let list = |of: BTreeMap<(UnitId, Vec<UnitId>), u64>| of.into_iter().map(|((src, readers), bytes)| UnitSends { src, bytes, readers }).collect();
        (list(sent), list(updates), list(sums))
    }

    /// `unit` reads all of `v`, which nothing has read before.
    fn read_all(&mut self, v: ValueId, unit: UnitId) -> bool {
        let first = matches!(self.added_by[v], AddedBy::All(NONE));
        if first {
            self.added_by[v] = AddedBy::All(unit as u32);
        }
        first
    }

    fn adder(&self, v: ValueId, e: usize) -> u32 {
        match &self.added_by[v] {
            AddedBy::All(all) => *all,
            AddedBy::Each(each) => each[e],
        }
    }

    /// `n` terms from `unit` to a number of a parameter.
    fn to_param(&mut self, unit: UnitId, v: ValueId, e: usize, n: u64) {
        if self.trained(v) && !self.summed {
            let to = self.adder(v, e);
            if to != NONE {
                self.to_unit(unit, u64::from(to), n);
            }
        }
    }

    fn to_unit(&mut self, from: UnitId, to: UnitId, n: u64) {
        if self.on && !self.summed && from != to && n > 0 {
            *self.count.entry((from, to)).or_insert(0) += n;
        }
    }
}

fn graph_error(e: crate::coupling::GraphError) -> SplitError {
    SplitError::bad_input(e.place, e.reason)
}

/// The coupling graph of `g`. See the module documentation.
pub fn coupling_graph(g: &OpGraph, options: &Options) -> SplitResult<OpCoupling> {
    build(g, options, false, true)
}

/// [`coupling_graph`] with every product, every row of a `Softmax` and every element-by-element operator walked
/// element by element, also where the units hold whole rows: the definition the sums by rows and the steps over
/// several elements are checked against. For small models.
#[doc(hidden)]
pub fn coupling_graph_walked(g: &OpGraph, options: &Options) -> SplitResult<OpCoupling> {
    build(g, options, false, false)
}

/// [`coupling_graph`] with a convolution's couplings held as one block per sample
/// ([`crate::blocks::Block::conv`]) instead of one coupling per pair of elements, so that a model of
/// convolutions is not listed edge by edge. That is done with [`Grain::Element`] for a convolution whose input
/// lies in the units in its own order (an input of the model or the result of a node, possibly through
/// element-by-element operators) and whose kernel and bias are stored; any other convolution, and every other
/// operator, stays edge by edge. Units, work and memory are those of [`coupling_graph`]; the graph has another
/// hash, and [`OpCoupling::expanded`] writes it out as the edge-by-edge graph.
pub fn coupling_graph_with_blocks(g: &OpGraph, options: &Options) -> SplitResult<OpCoupling> {
    build(g, options, true, true)
}

/// [`Sums::values`]: who gives terms to the elements of the computed values. `edges` are the couplings with the values they
/// read (`sources`), which say it for a value whose readers all give terms.
fn value_sums<E>(edges: &BTreeMap<(UnitId, UnitId), E>, sources: impl Fn(&E) -> &Runs, terms: &Terms<'_>) -> Vec<UnitSends> {
    let mut grouped: BTreeMap<(UnitId, Vec<UnitId>), u64> = BTreeMap::new();
    let mut count = |src: UnitId, sets: &[(Vec<UnitId>, &Runs)], both: bool| {
        Runs::by_members(sets, |v, of, who| {
            if terms.graded(v as usize) && terms.read_as[v as usize] == (true, both) {
                *grouped.entry((src, who)).or_insert(0) += of.len() as u64 * terms.g.format.bytes();
            }
        });
    };
    let mut sets: Vec<(Vec<UnitId>, &Runs)> = Vec::new();
    let mut edges = edges.iter().peekable();
    while let Some((&(src, dst), e)) = edges.next() {
        sets.push((vec![dst], sources(e)));
        if edges.peek().is_none_or(|e| e.0 .0 != src) {
            count(src, &sets, false);
            sets.clear();
        }
    }
    let mut given = terms.given.iter().peekable();
    while let Some((&(src, dst), of)) = given.next() {
        sets.push((vec![dst], of));
        if given.peek().is_none_or(|e| e.0 .0 != src) {
            count(src, &sets, true);
            sets.clear();
        }
    }
    grouped.into_iter().map(|((src, readers), bytes)| UnitSends { src, bytes, readers }).collect()
}

/// [`OpCoupling::sends`]: `edges` are the couplings with the values they read (`sources`), `blocks` the couplings
/// held as blocks, `block_reads[b][s]` the one value block `b` reads of its sending unit number `s`.
fn unit_sends<E>(
    edges: &BTreeMap<(UnitId, UnitId), E>,
    sources: impl Fn(&E) -> &Runs,
    blocks: &[crate::blocks::Block],
    block_reads: &[Vec<(u32, u32)>],
    bytes: &dyn Fn(u32) -> u64,
) -> Vec<UnitSends> {
    // the values blocks read of each unit
    let mut by_block: BTreeMap<UnitId, Vec<(usize, Runs)>> = BTreeMap::new();
    for (b, reads) in block_reads.iter().enumerate() {
        for (s, &(v, e)) in reads.iter().enumerate() {
            by_block.entry(blocks[b].src_first + s as u64).or_default().push((b, Runs::one(v, e)));
        }
    }
    // unit by unit: the couplings are in the order of the units that send
    let (mut edges, mut sending) = (edges.iter().peekable(), by_block.keys().copied().peekable());
    let mut reads: Vec<(UnitId, &Runs)> = Vec::new();
    let mut out = Vec::new();
    while let Some(src) = edges.peek().map(|e| e.0 .0).into_iter().chain(sending.peek().copied()).min() {
        sending.next_if_eq(&src);
        reads.clear();
        while let Some((&(_, dst), e)) = edges.next_if(|e| e.0 .0 == src) {
            reads.push((dst, sources(e)));
        }
        let in_blocks = by_block.get(&src).map_or(&[][..], |v| &v[..]);
        // a chain: sorted by size, each set is contained in the next (a block reads one value of the unit)
        let mut sets: Vec<&Runs> = reads.iter().map(|r| r.1).chain(in_blocks.iter().map(|b| &b.1)).collect();
        sets.sort_by_key(|s| s.len());
        if sets.windows(2).all(|w| w[0].is_subset(w[1])) {
            continue;
        }
        let of_blocks = in_blocks.iter().map(|(b, value)| {
            let block = &blocks[*b];
            ((block.dst_first..block.dst_first + block.dst_count).filter(|&dst| block.covers(src, dst)).collect::<Vec<_>>(), value)
        });
        let sets: Vec<(Vec<UnitId>, &Runs)> = reads.iter().map(|&(dst, values)| (vec![dst], values)).chain(of_blocks).collect();
        let mut grouped: BTreeMap<Vec<UnitId>, u64> = BTreeMap::new();
        Runs::by_members(&sets, |v, of, who| *grouped.entry(who).or_insert(0) += of.len() as u64 * bytes(v));
        out.extend(grouped.into_iter().map(|(readers, bytes)| UnitSends { src, bytes, readers }));
    }
    out
}

/// The shared tensors in the form the coupling graph carries them, so that the matcher counts each once per device
/// that has a unit reading it.
pub(crate) fn shared_weights(shared: &[SharedParams]) -> Vec<crate::coupling::SharedWeights> {
    shared.iter().filter(|s| s.bytes > 0 && !s.units.is_empty()).map(|s| crate::coupling::SharedWeights::of_units(s.bytes, s.units.iter().copied())).collect()
}

fn build(g: &OpGraph, options: &Options, as_blocks: bool, by_rows: bool) -> SplitResult<OpCoupling> {
    let ranges = g.point_ranges();
    let bytes_of = |v: ValueId| if g.values[v].int { 8 } else { g.format.bytes() };
    let scatter = g.nodes.iter().any(|n| matches!(n.op, Op::ScatterAdd { .. }));

    // home[v][e]: the point an element of a given or computed value belongs to, and owner[v][e] that point's unit
    // label[v][e]: its position along the axis (Grain::Along)
    // (stretches of equal steps; made when the value is given or computed, and dropped after the last node that reads it)
    let mut home: Vec<StepList> = vec![StepList::default(); g.values.len()];
    let mut owner: Vec<StepList> = vec![StepList::default(); g.values.len()];
    let mut label: Vec<StepList> = vec![StepList::default(); g.values.len()];
    let along = match options.grain {
        Grain::Element => None,
        Grain::Along { axis } => Some(axis),
    };
    let mut range_of_value: BTreeMap<ValueId, usize> = BTreeMap::new();
    for (r, range) in ranges.iter().enumerate() {
        range_of_value.insert(range.value, r);
        if range.node.is_none() {
            home[range.value] = StepList::counting(range.first as u32, range.len);
            let dims = &g.values[range.value].dims;
            label[range.value] = match along {
                Some(axis) if axis < dims.len() => {
                    let stride: usize = dims[axis + 1..].iter().product();
                    (0..range.len).map(|p| (p / stride % dims[axis]) as u32).collect()
                }
                _ => std::iter::repeat_n(NONE, range.len).collect(),
            };
        }
    }
    // the units of what is computed from stored numbers only are those of its readers' positions; what reads it takes
    // its own position from its other operands, so `label` has none for these values
    let of_readers = if along.is_some() { crate::stored_rows::positions(g, &label) } else { BTreeMap::new() };
    let placed = |v: ValueId, e: usize, label: u32| if label == NONE { of_readers.get(&v).map_or(NONE, |given| given.at(e)) } else { label };
    // what every element reads, summed between units while the nodes are walked: the strength, and the distinct
    // values read (value, element)
    struct Edge {
        strength: Rational,
        sources: Runs,
    }
    let mut edges: BTreeMap<(UnitId, UnitId), Edge> = BTreeMap::new();
    fn add_edge(edges: &mut BTreeMap<(UnitId, UnitId), Edge>, src: UnitId, dst: UnitId, strength: Rational) -> SplitResult<&mut Runs> {
        let edge = edges.entry((src, dst)).or_insert_with(|| Edge { strength: Rational::ZERO, sources: Runs::default() });
        edge.strength = edge.strength.checked_add(strength).ok_or_else(|| SplitError::bad_input(format!("coupling ({src}, {dst})"), "the sum of the weights' magnitudes does not fit an exact rational of 128 bits"))?;
        Ok(&mut edge.sources)
    }
    /// `dst` reads these elements of `src`, each with strength 1.
    fn add_readings(edges: &mut BTreeMap<(UnitId, UnitId), Edge>, src: UnitId, dst: UnitId, elements: Vec<(u32, u32)>) -> SplitResult<()> {
        if !elements.is_empty() {
            add_edge(edges, src, dst, Rational::from_int(elements.len() as u64))?.insert_all(&Runs::of(elements));
        }
        Ok(())
    }
    /// Of the `n` elements of a value from `e` on, those that belong to one unit ([`Side::stretch`]).
    fn of_one_unit(owner: &StepList, (v, e, n): (ValueId, usize, usize), graded: bool) -> Stretch {
        match owner.stretch(e) {
            // a stored value, or elements no unit computes
            None => (v, e, n, None),
            Some((u, step, m)) => (v, e, if step == 0 { n.min(m) } else { 1 }, (u != NONE).then_some((u64::from(u), graded))),
        }
    }
    let mut last_reader: Vec<Option<usize>> = vec![None; g.values.len()];
    let roots_of = |v: ValueId| -> Vec<ValueId> {
        match &g.values[v].kind {
            Kind::View(map) => map.roots().collect::<BTreeSet<ValueId>>().into_iter().collect(),
            _ => vec![v],
        }
    };
    for (k, node) in g.nodes.iter().enumerate() {
        for r in node.op.operands().into_iter().flat_map(roots_of) {
            last_reader[r] = Some(k);
        }
    }
    // the positions over which a run holds a value made at `first`
    let step = options.train.then(|| crate::optrain::schedule(g, options.recompute));
    let mut kept_to_end = vec![false; g.values.len()];
    g.outputs.iter().copied().flat_map(roots_of).for_each(|v| kept_to_end[v] = true);
    let span = |v: ValueId, first: usize| -> Option<Vec<(u32, u32)>> {
        if let Some(step) = &step {
            return Some(step.values[v].clone());
        }
        let last = match last_reader[v] {
            _ if kept_to_end[v] => g.nodes.len(),
            Some(k) => k + 1,
            // an input that nothing reads is kept, a result that nothing reads is given back at once
            None => if first == 0 { g.nodes.len() } else { first },
        };
        Some(vec![(first as u32, last as u32)])
    };
    // per stored value: which elements are read, and the units that read any of it
    let mut read: Vec<ReadBy> = vec![ReadBy::All(NONE); g.values.len()];
    let mut terms = Terms { g, on: options.train && !as_blocks, summed: options.guarantee == TrainGuarantee::Deterministic, takes: g.graded(), read_as: Vec::new(), given: BTreeMap::new(), added_by: vec![AddedBy::All(NONE); if options.train { g.values.len() } else { 0 }], count: BTreeMap::new(), chosen: BTreeMap::new(), param_reads: BTreeMap::new(), looked_up: BTreeMap::new() };
    if terms.on && terms.summed {
        terms.read_as = vec![(false, false); g.values.len()];
        for (k, node) in g.nodes.iter().enumerate() {
            for v in node.op.operands().into_iter().flat_map(roots_of) {
                let as_ = &mut terms.read_as[v];
                *as_ = (as_.0 || gives_to_all(g, k), as_.1 || !gives_to_all(g, k));
            }
        }
    }
    let mut readers: Vec<BTreeSet<UnitId>> = vec![BTreeSet::new(); g.values.len()];
    let mut blocks: Vec<crate::blocks::Block> = Vec::new();
    let mut block_kernels: Vec<(UnitId, ValueId)> = Vec::new();
    // per block: the value (value, element) each of its sending units is read for
    let mut block_reads: Vec<Vec<(u32, u32)>> = Vec::new();

    const MERGED_AT: usize = 1 << 16;
    // units: per point, or per (range, position). They are numbered as the ranges come (the inputs, then the nodes
    // in order), and within a range in the order in which its positions first appear, so a point's unit is known
    // as soon as the point is walked
    struct Units {
        // filled point by point: as runs of points of one unit, the list of all points is short
        of_point: RunList<UnitId>,
        field: Vec<u32>,
        label: Vec<u32>,
        of_block: BTreeMap<usize, u64>,
        // the units of the range being numbered, by position, and the last one asked for
        by_label: BTreeMap<u32, u64>,
        last: Option<(u32, u64)>,
        range: usize,
        // per unit: its work, the bytes of its values, and how many of them are numbers of the model's format
        compute: Vec<u64>,
        memory: Vec<u64>,
        values: Vec<u64>,
        // the bytes held only for a time, by unit and positions: those of the nodes before, then from `held_from` on
        // those of the node being walked, put together when they become `held_most` and at its end
        held: Vec<Held>,
        held_from: usize,
        held_most: usize,
        // in training: the bytes of error terms, by unit and positions ([`crate::optrain::Schedule::errors`])
        errors: BTreeMap<(UnitId, u32, u32), u64>,
        // the row being added to: elements next to each other mostly belong to one
        // (one per span of a value that is held twice)
        rows: Vec<((UnitId, u32, u32), u64)>,
        error_row: ((UnitId, u32, u32), u64),
        /// Over which positions the error terms of the value being counted are held, if it has any.
        error_span: Option<(u32, u32)>,
    }
    impl Units {
        fn assign(&mut self, g: &OpGraph, ranges: &[crate::opgraph::PointRange], r: usize, p: usize, label: u32, along: bool) -> UnitId {
            let range = &ranges[r];
            if self.range != r {
                self.by_label.clear();
                self.last = None;
                self.range = r;
            }
            let op = range.node.map(|k| &g.nodes[k].op);
            let (field, labels) = (&mut self.field, &mut self.label);
            let mut fresh = |l: u32| {
                field.push(r as u32);
                labels.push(l);
                field.len() as u64 - 1
            };
            let unit = if let Some(Op::Fallback { block, .. }) = op {
                // all outputs of a fallback block are one unit, whatever the grain
                *self.of_block.entry(*block).or_insert_with(|| fresh(NONE))
            } else if !along {
                fresh(match op {
                    Some(Op::ScatterAdd { .. }) => (p / g.values[range.value].dims[1..].iter().product::<usize>()) as u32,
                    _ => NONE,
                })
            } else {
                match self.last {
                    Some((l, unit)) if l == label => unit,
                    _ => *self.by_label.entry(label).or_insert_with(|| fresh(label)),
                }
            };
            self.last = Some((label, unit));
            debug_assert_eq!(self.of_point.len(), range.first + p, "the points are numbered in order");
            self.of_point.push(unit, 1);
            unit
        }

        fn close_row(&mut self) {
            for ((unit, first, last), bytes) in std::mem::take(&mut self.rows).into_iter().filter(|row| row.1 > 0) {
                self.held.push(Held { unit, bytes, first, last });
            }
            if self.held.len() - self.held_from >= self.held_most {
                self.merge_held();
                self.held_most = (2 * (self.held.len() - self.held_from)).max(MERGED_AT);
            }
            if self.error_row.1 > 0 {
                *self.errors.entry(self.error_row.0).or_insert(0) += std::mem::take(&mut self.error_row.1);
            }
        }

        /// One entry for each unit and span of the node being walked.
        fn merge_held(&mut self) {
            let of_node = &mut self.held[self.held_from..];
            of_node.sort_unstable_by_key(|h| (h.unit, h.first, h.last));
            let mut kept = 0;
            for k in 1..of_node.len() {
                let (h, last) = (of_node[k], of_node[kept]);
                if (h.unit, h.first, h.last) == (last.unit, last.first, last.last) {
                    of_node[kept].bytes += h.bytes;
                } else {
                    kept += 1;
                    of_node[kept] = h;
                }
            }
            let len = self.held.len().min(self.held_from + kept + 1);
            self.held.truncate(len);
        }

        /// The node is walked: no later one has a value made at its position.
        fn close_node(&mut self) {
            self.close_row();
            self.merge_held();
            (self.held_from, self.held_most) = (self.held.len(), MERGED_AT);
        }

        /// Adds one element that belongs to `unit`.
        /// `spans`: the positions over which a run holds it; `None`: all the time.
        fn count(&mut self, unit: UnitId, compute: u64, bytes: u64, int: bool, spans: Option<&[(u32, u32)]>) {
            self.count_several(1, unit, compute, bytes, int, spans);
        }

        /// [`Units::count`] of `n` elements, each with this work and these bytes.
        fn count_several(&mut self, n: u64, unit: UnitId, compute: u64, bytes: u64, int: bool, spans: Option<&[(u32, u32)]>) {
            let (compute, bytes) = (n * compute, n * bytes);
            let u = unit as usize;
            if self.compute.len() <= u {
                self.compute.resize(u + 1, 0);
                self.memory.resize(u + 1, 0);
                self.values.resize(u + 1, 0);
            }
            self.compute[u] += compute;
            match spans {
                Some(spans) => {
                    let same = self.rows.len() == spans.len() && self.rows.iter().zip(spans).all(|(row, at)| row.0 == (unit, at.0, at.1));
                    if !same {
                        self.close_row();
                        self.rows.extend(spans.iter().map(|at| ((unit, at.0, at.1), 0)));
                    }
                    self.rows.iter_mut().for_each(|row| row.1 += bytes);
                }
                None => self.memory[u] += bytes,
            }
            // (an error term is a number of the model's format, as its value)
            if let Some((first, last)) = self.error_span {
                if self.error_row.0 != (unit, first, last) {
                    self.close_row();
                    self.error_row.0 = (unit, first, last);
                }
                self.error_row.1 += bytes;
            }
            self.values[u] += if int { 0 } else { n };
        }
    }
    let mut units = Units { of_point: RunList::new(), field: Vec::new(), label: Vec::new(), of_block: BTreeMap::new(), by_label: BTreeMap::new(), last: None, range: usize::MAX, compute: Vec::new(), memory: Vec::new(), values: Vec::new(), held: Vec::new(), held_from: 0, held_most: MERGED_AT, errors: BTreeMap::new(), rows: Vec::new(), error_row: ((0, 0, 0), 0), error_span: None };
    for (r, range) in ranges.iter().enumerate() {
        if range.node.is_none() {
            let input_span = span(range.value, 0);
            for p in 0..range.len {
                let unit = units.assign(g, &ranges, r, p, label[range.value].at(p), along.is_some());
                owner[range.value].push(unit as u32);
                units.count(unit, 0, bytes_of(range.value), g.values[range.value].int, input_span.as_deref());
            }
        }
    }
    units.close_node();
    for (k, node) in g.nodes.iter().enumerate() {
        let out = node.out;
        let len = g.values[out].len();
        let operands = node.op.operands();
        let operator = NodeOperator { graph: g, node: k };
        let paired = matches!(node.op, Op::Conv { .. } | Op::MatMul { .. });
        let elementwise = node.op.is_elementwise();
        // a block run elsewhere has its own figure for memory, its outputs included
        let out_span = if matches!(node.op, Op::Fallback { .. }) { None } else { span(out, k + 1) };
        units.error_span = step.as_ref().and_then(|s| s.errors[k]);
        // a node computed twice counts twice
        let times = 1 + u64::from(step.as_ref().is_some_and(|s| s.again[k]));
        // (what no parameter has a part in has no backward computation)
        let backwards = options.train && (g.values[out].int || terms.takes[out]);
        // the node's range of points, if it has one of its own
        let own_range = if elementwise { None } else { range_of_value.get(&out).copied() };
        // the tables of an element-by-element operator, and the other two of any, are filled element by element below
        if let Some(r) = own_range {
            home[out] = StepList::counting(ranges[r].first as u32, len);
        }

        // a convolution as blocks, one per sample: its couplings from the input are not listed
        let mut as_block: Option<(BTreeSet<usize>, Vec<u32>)> = None;
        if let (true, None, Op::Conv { x, w, b, .. }) = (as_blocks, along, &node.op) {
            let win = match &node.op {
                Op::Conv { win, .. } => win,
                _ => unreachable!("a convolution"),
            };
            let kernel = match &g.values[*w].kind {
                Kind::Const { data, .. } => Some(data),
                _ => None,
            };
            let bias_stored = b.is_none_or(|b| matches!(g.values[b].kind, Kind::Const { .. }));
            let xd = &g.values[*x].dims;
            let (samples, channels, in_len) = (xd[0], xd[1], win.in_len());
            // where the input's elements live: one run of points per sample, in the input's own order
            let source = |e: usize| {
                let (v, at) = g.root(*x, e);
                (v, home[v].get(at).unwrap_or(NONE))
            };
            let per_sample = channels * in_len;
            let in_order = (0..samples).all(|n| {
                let (v0, first) = source(n * per_sample);
                first != NONE && (0..per_sample).all(|e| source(n * per_sample + e) == (v0, first + e as u32))
            });
            if kernel.is_some() && bias_stored && in_order {
                let from_input: BTreeSet<usize> = (0..g.values[*x].len()).map(|e| g.root(*x, e).0).collect();
                as_block = Some((from_input, (0..samples).map(|n| source(n * per_sample).1).collect()));
            }
        }

        // a convolution with a stored kernel whose input elements at one position belong to one unit, whatever
        // their channel: the sum over the channels is taken from the kernel once, not walked product by product
        let mut walked = true;
        if let Op::Conv { x, w, b, group, win } = &node.op {
            let stored_kernel = match &g.values[*w].kind {
                Kind::Const { data, .. } => Some(data.slice()?),
                _ => None,
            };
            let bias_stored = b.is_none_or(|b| matches!(g.values[b].kind, Kind::Const { .. }));
            if let (Some(kernel), true, Some(r)) = (stored_kernel, bias_stored, own_range) {
                let (xd, wd) = (&g.values[*x].dims, &g.values[*w].dims);
                let (m, cg) = (wd[0], wd[1]);
                let (samples, channels) = (xd[0], xd[1]);
                let (osz, isz, ksz) = (win.out_len(), win.in_len(), win.kernel_len());
                // the unit of the input at (sample, group, position), if it is the same for every channel
                let mut source_unit: Vec<UnitId> = Vec::with_capacity(samples * group * isz);
                let mut uniform = true;
                'positions: for n in 0..samples {
                    for gi in 0..*group {
                        for at in 0..isz {
                            let mut unit = None;
                            for c in 0..cg {
                                let (v, e) = g.root(*x, (n * channels + gi * cg + c) * isz + at);
                                let h = if matches!(g.values[v].kind, Kind::Const { .. }) { NONE } else { owner[v].get(e).unwrap_or(NONE) };
                                if h == NONE || unit.is_some_and(|u| u != h) {
                                    uniform = false;
                                    break 'positions;
                                }
                                unit = Some(h);
                            }
                            source_unit.push(u64::from(unit.unwrap_or(0)));
                        }
                    }
                }
                if uniform && cg > 0 {
                    walked = false;
                    // per output channel and kernel position: the exact sum of |w| over the group's input channels
                    let mut channel_sum: Vec<Rational> = Vec::with_capacity(m * ksz);
                    for o in 0..m {
                        for kp in 0..ksz {
                            let mut sum = Rational::ZERO;
                            for c in 0..cg {
                                let weight = Rational::from_f64_abs(kernel[(o * cg + c) * ksz + kp]).ok_or_else(|| SplitError::bad_input(format!("node {}", node.name), "a weight is not finite or is not an exact rational of 128 bits"))?;
                                sum = sum.checked_add(weight).ok_or_else(|| SplitError::bad_input(format!("node {}", node.name), "the sum of the weights' magnitudes does not fit an exact rational of 128 bits"))?;
                            }
                            channel_sum.push(sum);
                        }
                    }
                    // the kernel positions inside the input, per output position; and how many output positions use
                    // each kernel position (with the last of them)
                    let taps: Vec<Vec<(usize, usize)>> = (0..osz)
                        .map(|sp| {
                            let mut t = Vec::new();
                            win.taps(sp, |kp, at| t.push((kp, at)));
                            t
                        })
                        .collect();
                    let mut used = vec![(0usize, 0usize); ksz];
                    for (sp, t) in taps.iter().enumerate() {
                        for &(kp, _) in t {
                            used[kp] = (used[kp].0 + 1, sp);
                        }
                    }
                    let first = ranges[r].first;
                    let listed = as_block.is_none();
                    let mut counted: BTreeSet<(UnitId, u32)> = BTreeSet::new();
                    // the kernel's numbers a unit has read: per output channel and kernel position, all input channels
                    let mut kernel_read = vec![false; if terms.on { m * ksz } else { 0 }];
                    // who adds the gradients of these numbers, if one unit does for all input channels
                    let mut kernel_adder: Vec<Option<u32>> = vec![None; kernel_read.len()];
                    // and which of these each unit reads (the unit last seen saves most of the look-ups)
                    let mut kernel_last: Vec<UnitId> = vec![UnitId::MAX; kernel_read.len()];
                    let mut kernel_units: BTreeMap<UnitId, BTreeSet<u32>> = BTreeMap::new();
                    // the work of an output element depends on its position only
                    let work: Vec<(u64, u64)> = (0..osz).map(|sp| cost(g, k, sp)).collect();
                    let per_group = m / group;
                    for i in 0..len {
                        let (n, o, sp) = (i / (m * osz), (i / osz) % m, i % osz);
                        let gi = o / per_group;
                        // the position: that of the first element read that has one (channels in order, then the
                        // kernel positions in order); the output channels of a group read the same elements
                        let first_of_group = o % per_group == 0;
                        let mut position = if first_of_group { NONE } else { label[out].at(i - osz) };
                        'first: for c in 0..if first_of_group { cg } else { 0 } {
                            for &(_, at) in &taps[sp] {
                                let (v, e) = g.root(*x, (n * channels + gi * cg + c) * isz + at);
                                let l = label[v].get(e).unwrap_or(NONE);
                                if l != NONE {
                                    position = l;
                                    break 'first;
                                }
                            }
                        }
                        label[out].push(position);
                        let unit = units.assign(g, &ranges, r, i, placed(out, i, position), along.is_some());
                        owner[out].push(unit as u32);
                        let (forward, backward) = work[sp];
                        units.count(unit, forward * times + if backwards { backward } else { 0 }, bytes_of(out), g.values[out].int, out_span.as_deref());
                        if !taps[sp].is_empty() {
                            readers[*w].insert(unit);
                        }
                        if let Some(b) = b {
                            readers[*b].insert(unit);
                        }
                        if terms.on {
                            for &(kp, at) in &taps[sp] {
                                let kernel_at = |c: usize| (o * cg + c) * ksz + kp;
                                if !std::mem::replace(&mut kernel_read[o * ksz + kp], true) {
                                    (0..cg).for_each(|c| terms.read(*w, kernel_at(c), unit));
                                    if terms.trained(*w) {
                                        // (once there is one it stays)
                                        let adder = terms.adder(*w, kernel_at(0));
                                        kernel_adder[o * ksz + kp] = (1..cg).all(|c| terms.adder(*w, kernel_at(c)) == adder).then_some(adder);
                                    }
                                }
                                if std::mem::replace(&mut kernel_last[o * ksz + kp], unit) != unit {
                                    kernel_units.entry(unit).or_default().insert((o * ksz + kp) as u32);
                                }
                                if let Some(adder) = kernel_adder[o * ksz + kp] {
                                    terms.to_unit(unit, u64::from(adder), cg as u64);
                                } else {
                                    (0..cg).for_each(|c| terms.to_param(unit, *w, kernel_at(c), 1));
                                }
                                let at_input = (n * group + gi) * isz + at;
                                if terms.graded(g.root(*x, (n * channels + gi * cg) * isz + at).0) {
                                    terms.to_unit(unit, source_unit[at_input], cg as u64);
                                    if terms.summed {
                                        for c in 0..cg {
                                            let (v, e) = g.root(*x, (n * channels + gi * cg + c) * isz + at);
                                            terms.give(unit, source_unit[at_input], &Runs::one(v as u32, e as u32));
                                        }
                                    }
                                }
                            }
                            if let Some(b) = b {
                                terms.read(*b, o, unit);
                                terms.to_param(unit, *b, o, 1);
                            }
                        }
                        // (units along an axis: below, for all output channels of a group together)
                        if !listed || along.is_some() {
                            continue;
                        }
                        for &(kp, at) in &taps[sp] {
                            let at_input = (n * group + gi) * isz + at;
                            let from = source_unit[at_input];
                            if from == unit {
                                continue;
                            }
                            let sources = add_edge(&mut edges, from, unit, channel_sum[o * ksz + kp])?;
                            if counted.insert((unit, at_input as u32)) {
                                for c in 0..cg {
                                    let (v, e) = g.root(*x, (n * channels + gi * cg + c) * isz + at);
                                    sources.insert(v as u32, e as u32);
                                }
                            }
                        }
                    }
                    if listed && along.is_some() {
                        // the output channels of a group are one unit at every position, as they have one label
                        let mut group_sum = vec![Rational::ZERO; group * ksz];
                        for (at, &sum) in channel_sum.iter().enumerate() {
                            let slot = &mut group_sum[at / ksz / per_group * ksz + at % ksz];
                            *slot = slot.checked_add(sum).ok_or_else(|| SplitError::bad_input(format!("node {}", node.name), "the sum of the weights' magnitudes does not fit an exact rational of 128 bits"))?;
                        }
                        for n in 0..samples {
                            for gi in 0..*group {
                                for (sp, taps) in taps.iter().enumerate() {
                                    let unit = u64::from(owner[out].at((n * m + gi * per_group) * osz + sp));
                                    for &(kp, at) in taps {
                                        let at_input = (n * group + gi) * isz + at;
                                        let from = source_unit[at_input];
                                        if from == unit {
                                            continue;
                                        }
                                        let sources = add_edge(&mut edges, from, unit, group_sum[gi * ksz + kp])?;
                                        if counted.insert((unit, at_input as u32)) {
                                            for c in 0..cg {
                                                let (v, e) = g.root(*x, (n * channels + gi * cg + c) * isz + at);
                                                sources.insert(v as u32, e as u32);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for (&unit, positions) in &kernel_units {
                        let numbers = if positions.len() == m * ksz {
                            Runs::whole(*w as u32, g.values[*w].len() as u32)
                        } else {
                            Runs::of(positions.iter().flat_map(|&p| (0..cg).map(move |c| (*w as u32, ((p as usize / ksz * cg + c) * ksz + p as usize % ksz) as u32))).collect())
                        };
                        terms.reads(*w, unit, &numbers);
                    }
                    // which points read each stored number: one, or many
                    if used.iter().all(|u| u.0 * samples > 1) {
                        read[*w] = ReadBy::All(MANY);
                    }
                    for o in 0..m {
                        for kp in 0..ksz {
                            let count = used[kp].0 * samples;
                            let point = (first + o * osz + used[kp].1) as u32;
                            for c in 0..cg {
                                read[*w].mark(g.values[*w].len(), (o * cg + c) * ksz + kp, count, point);
                            }
                        }
                        if let Some(b) = b {
                            read[*b].mark(g.values[*b].len(), o, samples * osz, (first + o * osz) as u32);
                        }
                    }
                }
            }
        }

        // the weights this node reads that were left in their file
        let mut left_in_file: BTreeMap<ValueId, RefCell<Reader<'_>>> = BTreeMap::new();
        for &v in &operands {
            let roots: Vec<ValueId> = match &g.values[v].kind {
                Kind::View(map) => map.roots().collect(),
                _ => vec![v],
            };
            for r in roots {
                if let Kind::Const { data, .. } = &g.values[r].kind {
                    if data.held().is_none() {
                        left_in_file.entry(r).or_insert_with(|| RefCell::new(data.reader(crate::oprun::KEPT_BYTES)));
                    }
                }
            }
        }
        // units that hold whole rows (tokens): the rows of a product and of a Softmax are summed once for all that
        // read them in the same way, not walked product by product
        let stored_part = |v: ValueId| {
            let is_stored = |r: ValueId| matches!(g.values[r].kind, Kind::Const { .. });
            match &g.values[v].kind {
                Kind::View(map) => (!map.roots().any(is_stored), map.roots().all(is_stored)),
                _ if g.values[v].is_empty() => (true, true),
                _ => (!is_stored(v), is_stored(v)),
            }
        };
        let label_at = |label: &[StepList], (v, e): (usize, usize)| label[v].get(e).filter(|&l| l != NONE);
        let mut read_rows = Vec::new();
        if let (true, true, Some(r)) = (by_rows, along.is_some(), own_range) {
            let first = ranges[r].first;
            match &node.op {
                Op::MatMul { a, b, rows, inner, cols, ba, bb, c, .. } => {
                    let (rows, inner, cols) = (*rows, *inner, *cols);
                    let ((a_given, a_stored), (b_given, b_stored)) = (stored_part(*a), stored_part(*b));
                    // both given, or one stored and the other whatever it is; in training no stored number is multiplied
                    // by a stored one
                    let plain = (a_given || a_stored) && (b_given || b_stored) && !(a_stored && b_stored);
                    if inner > 0 && (plain || !terms.on && (a_stored || b_stored)) && c.as_ref().is_none_or(|c| stored_part(c.0).1) {
                        walked = false;
                        let a_at = |l: usize, q: usize| g.root(*a, l * inner + q);
                        let b_at = |l: usize, q: usize| g.root(*b, l / cols * inner * cols + l % cols + q * cols);
                        // where a line has its first position: that of an output element is the earlier of its two
                        let position = |at: &dyn Fn(usize, usize) -> (usize, usize), l: usize| (0..inner).find_map(|q| label_at(&label, at(l, q)).map(|p| (q, p)));
                        let a_position: Vec<Option<(usize, u32)>> = (0..g.values[*a].len() / inner).map(|l| position(&a_at, l)).collect();
                        let b_position: Vec<Option<(usize, u32)>> = (0..g.values[*b].len() / inner).map(|l| position(&b_at, l)).collect();
                        // the output elements with their lines of the left operand and of the right one: those of a
                        // row stand next to each other
                        let mut outputs: Vec<Outputs> = Vec::new();
                        // per line: how many output elements read it, and the last of them
                        let mut a_used = vec![(0usize, 0u32); a_position.len()];
                        let mut b_used = vec![(0usize, 0u32); b_position.len()];
                        for i in 0..len {
                            let (t, row, col) = (i / (rows * cols), i / cols % rows, i % cols);
                            let (la, lb) = (ba[t] as usize * rows + row, bb[t] as usize * cols + col);
                            let l = match (a_position[la], b_position[lb]) {
                                (Some(p), Some(q)) => if p.0 <= q.0 { p.1 } else { q.1 },
                                (p, q) => p.or(q).map_or(NONE, |p| p.1),
                            };
                            label[out].push(l);
                            let unit = units.assign(g, &ranges, r, i, placed(out, i, l), true);
                            owner[out].push(unit as u32);
                            Outputs::push(&mut outputs, unit, la as u32, lb as u32);
                            let point = (first + i) as u32;
                            a_used[la] = (a_used[la].0 + 1, point);
                            b_used[lb] = (b_used[lb].0 + 1, point);
                            if let Some((c, ci)) = c {
                                let (v, e) = g.root(*c, ci[i % ci.len()] as usize);
                                read[v].mark(g.values[v].len(), e, 1, point);
                                readers[v].insert(unit);
                                terms.read(v, e, unit);
                                terms.to_param(unit, v, e, 1);
                            }
                        }
                        // the operand with stored numbers (or both, in inference): which points read each of them (one,
                        // or many) and each tensor
                        let is_stored = |v: ValueId| matches!(g.values[v].kind, Kind::Const { .. });
                        for of_a in [true, false].into_iter().filter(|&of_a| !if of_a { a_given } else { b_given }) {
                            let stored_at: &dyn Fn(usize, usize) -> (usize, usize) = if of_a { &a_at } else { &b_at };
                            let used = if of_a { &a_used } else { &b_used };
                            // a weight that is the whole operand, also transposed, every line of it read by several elements
                            let operand = if of_a { *a } else { *b };
                            if let (Some(tensor), true) = (g.whole_stored(operand), used.iter().all(|u| u.0 > 1)) {
                                read[tensor] = ReadBy::All(MANY);
                            }
                            let mut tensors: Vec<BTreeSet<usize>> = Vec::with_capacity(used.len());
                            for (l, &(count, point)) in used.iter().enumerate() {
                                tensors.push((0..inner).map(|q| stored_at(l, q).0).filter(|&v| is_stored(v)).collect());
                                for q in 0..if count > 0 { inner } else { 0 } {
                                    let (v, e) = stored_at(l, q);
                                    if is_stored(v) {
                                        read[v].mark(g.values[v].len(), e, count, point);
                                    }
                                }
                            }
                            if terms.on {
                                // the unit and the line it reads, per output element
                                let lines_of = || outputs.iter().flat_map(|o| o.partners().map(|l| (o.unit, if of_a { o.line } else { l })));
                                // the first reader of every line, in the order of the output elements
                                let mut first_of: Vec<Option<UnitId>> = vec![None; used.len()];
                                lines_of().for_each(|(unit, l)| {
                                    first_of[l as usize].get_or_insert(unit);
                                });
                                // the stored tensor that is the whole operand, also transposed
                                let whole = g.whole_stored(operand);
                                let one = first_of[0].filter(|&u| first_of.iter().all(|&f| f == Some(u)));
                                if !whole.zip(one).is_some_and(|(v, u)| terms.read_all(v, u)) {
                                    for (l, unit) in first_of.iter().enumerate().filter_map(|(l, u)| u.map(|u| (l, u))) {
                                        for q in 0..inner {
                                            let (v, e) = stored_at(l, q);
                                            terms.read(v, e, unit);
                                        }
                                    }
                                }
                                let whole = whole.filter(|&v| matches!(terms.added_by[v], AddedBy::All(_)));
                                // a tensor whose gradients one unit adds, as most weights are: the elements of a unit
                                // are counted, not listed
                                let mut lines_read: BTreeMap<UnitId, BTreeSet<u32>> = BTreeMap::new();
                                let mut reads_all: BTreeSet<UnitId> = BTreeSet::new();
                                for (v, o) in outputs.iter().filter_map(|o| whole.map(|v| (v, o))) {
                                    terms.to_param(o.unit, v, 0, u64::from(o.lines) * inner as u64);
                                    if used.len() == 1 || !of_a && o.lines as usize == used.len() {
                                        reads_all.insert(o.unit);
                                    } else if of_a {
                                        lines_read.entry(o.unit).or_default().insert(o.line);
                                    } else {
                                        lines_read.entry(o.unit).or_default().extend(o.partners());
                                    }
                                }
                                for (v, unit) in reads_all.iter().filter_map(|&u| whole.map(|v| (v, u))) {
                                    terms.reads(v, unit, &Runs::whole(v as u32, g.values[v].len() as u32));
                                }
                                for (v, (&unit, lines)) in lines_read.iter().filter_map(|l| whole.map(|v| (v, l))).filter(|l| !reads_all.contains(l.1 .0)) {
                                    terms.reads(v, unit, &if lines.len() == used.len() {
                                        Runs::whole(v as u32, g.values[v].len() as u32)
                                    } else {
                                        Runs::of(lines.iter().flat_map(|&l| (0..inner).map(move |q| stored_at(l as usize, q))).map(|(v, e)| (v as u32, e as u32)).collect())
                                    });
                                }
                                let mut readings: Vec<(UnitId, u32)> = if whole.is_some() { Vec::new() } else { lines_of().collect() };
                                readings.sort_unstable();
                                for of_unit in readings.chunk_by(|a, b| a.0 == b.0) {
                                    let lines: BTreeSet<u32> = of_unit.iter().map(|r| r.1).collect();
                                    let numbers = lines.iter().flat_map(|&l| (0..inner).map(move |q| stored_at(l as usize, q))).collect::<Vec<_>>();
                                    for v in numbers.iter().map(|n| n.0).collect::<BTreeSet<_>>() {
                                        terms.reads(v, of_unit[0].0, &Runs::of(numbers.iter().filter(|n| n.0 == v).map(|&(v, e)| (v as u32, e as u32)).collect()));
                                    }
                                }
                                for same in readings.chunk_by(|a, b| a == b) {
                                    let (unit, l, n) = (same[0].0, same[0].1 as usize, same.len() as u64);
                                    for q in 0..inner {
                                        let (v, e) = stored_at(l, q);
                                        terms.to_param(unit, v, e, n);
                                    }
                                }
                            }
                            let one_tensor = tensors.windows(2).all(|t| t[0] == t[1]);
                            for o in &outputs {
                                let lines = if of_a { o.line..o.line + 1 } else { o.partners() };
                                for l in if one_tensor { lines.start..lines.start + 1 } else { lines } {
                                    for &v in &tensors[l as usize] {
                                        readers[v].insert(o.unit);
                                    }
                                }
                            }
                        }
                        // two stored operands: no unit reads another
                        let number = |l: usize, q: usize| {
                            let (v, e) = if a_stored { a_at(l, q) } else { b_at(l, q) };
                            let Kind::Const { data, .. } = &g.values[v].kind else { unreachable!("a stored number") };
                            match data.held() {
                                Some(held) => held[e],
                                None => left_in_file[&v].borrow_mut().get(e),
                            }
                        };
                        let a_from = |l: usize, q: usize| {
                            let (v, e, step, n) = g.root_stretch(*a, None, l * inner + q);
                            of_one_unit(&owner[v], (v, e, if step == 1 { n.min(inner - q) } else { 1 }), terms.graded(v))
                        };
                        let b_from = |l: usize, q: usize| {
                            let (v, e) = b_at(l, q);
                            of_one_unit(&owner[v], (v, e, 1), terms.graded(v))
                        };
                        let left = Side { stretch: &a_from, stored: a_stored.then_some(&number as _) };
                        let right = Side { stretch: &b_from, stored: b_stored.then_some(&number as _) };
                        if !b_stored {
                            read_rows.push(of_products(&right, &left, inner, Outputs::turned(&outputs)));
                        }
                        if !a_stored {
                            read_rows.push(of_products(&left, &right, inner, outputs));
                        }
                    }
                }
                Op::Softmax { x, base, offs } if stored_part(*x).0 => {
                    walked = false;
                    // every output element: the first element of its row, itself
                    let mut outputs: Vec<(UnitId, u32, u32)> = Vec::with_capacity(len);
                    let mut row_position: BTreeMap<u32, u32> = BTreeMap::new();
                    for i in 0..len {
                        let row = base.at(i) as u32;
                        let l = *row_position.entry(row).or_insert_with(|| offs.iter().find_map(|&o| label_at(&label, g.root(*x, (row + o) as usize))).unwrap_or(NONE));
                        label[out].push(l);
                        let unit = units.assign(g, &ranges, r, i, placed(out, i, l), true);
                        owner[out].push(unit as u32);
                        outputs.push((unit, row, i as u32));
                    }
                    let unit_of = |(v, e): (usize, usize)| owner[v].get(e).filter(|&u| u != NONE).map(|u| (u64::from(u), terms.graded(v)));
                    read_rows.push(of_softmax(offs, outputs, &|e| g.root(*x, e), &unit_of));
                }
                _ => {}
            }
            if !walked && !matches!(node.op, Op::Conv { .. }) {
                for i in 0..len {
                    let (forward, backward) = cost(g, k, i);
                    units.count(u64::from(owner[out].at(i)), forward * times + if backwards { backward } else { 0 }, bytes_of(out), g.values[out].int, out_span.as_deref());
                }
            }
        }
        for reads in read_rows {
            let reads = reads.map_err(|e| {
                SplitError::bad_input(
                    format!("node {}", node.name),
                    match e {
                        Refused::Weight => "a weight is not finite or is not an exact rational of 128 bits",
                        Refused::Sum => "the sum of the weights' magnitudes does not fit an exact rational of 128 bits",
                    },
                )
            })?;
            for (dst, from) in reads {
                for read in from.iter().filter(|read| read.src != dst) {
                    terms.to_unit(dst, read.src, read.terms);
                    terms.give(dst, read.src, &read.elements);
                    add_edge(&mut edges, read.src, dst, read.strength)?.insert_all(&read.elements);
                }
            }
        }

        // an operator of one or two operands, element by element: what it reads is known without asking it
        let direct: Option<[Option<(ValueId, Option<&crate::opgraph::Even>)>; 2]> = match &node.op {
            Op::Unary { x, .. } => Some([Some((*x, None)), None]),
            Op::Binary { a, b, ia, ib, .. } => Some([Some((*a, Some(ia))), Some((*b, Some(ib)))]),
            _ => None,
        };
        // whether each reading of an element gives back one term in training, or none (a comparison, whole numbers)
        let gives = !matches!(node.op, Op::Binary { f: Binary::Equal | Binary::Greater | Binary::GreaterOrEqual | Binary::LessOrEqual | Binary::And, .. });
        let trains = terms.on && terms.takes[out];
        if let (Some(reads), true, true) = (direct, len > 0, by_rows) {
            walked = false;
            let work = cost(g, k, 0);
            let work = work.0 * times + if backwards { work.1 } else { 0 };
            let is_stored = |v: ValueId| matches!(g.values[v].kind, Kind::Const { .. });
            // couplings and readers of elements next to each other are mostly the same: put together before they are
            // added
            let mut run: Option<((UnitId, UnitId), Vec<(u32, u32)>)> = None;
            let mut last_read: Option<(ValueId, UnitId)> = None;
            let mut from = 0;
            while from < len {
                let i = from;
                // the elements from `i` on that are taken at once: `n` that read elements at one distance, of one
                // unit and one position, and whose points count up
                let stretches = [0, 1].map(|k| reads[k].map(|(v, at)| g.root_stretch(v, at, i)));
                let mut n = len - i;
                let mut counting = 0;
                for (k, &(v, e, step, m)) in stretches.iter().flatten().enumerate() {
                    n = n.min(m);
                    if is_stored(v) {
                        continue;
                    }
                    let first = k == 0 || stretches[0].is_some_and(|s| is_stored(s.0));
                    let same = |of: &[StepList]| of[v].stretch(e).map_or((NONE, 0, 1), |s| if step == 0 { (s.0, 0, n) } else { s });
                    let ((_, a, na), (_, b, nb), (point, c, nc)) = (same(&owner), same(&label), same(&home));
                    let whole = (step == 0 || step == 1) && a == 0 && b == 0 && (c == 0 || c == 1 && point < NONE - len as u32);
                    n = if whole { n.min(na).min(nb).min(nc) } else { 1 };
                    if first {
                        counting = c;
                    }
                }
                from += n;
                let both = stretches.map(|s| s.map(|(v, e, _, _)| (v, e)));
                let each = || both.iter().copied().flatten();
                let first_variable = each().find(|r| !is_stored(r.0));
                let point = first_variable.map_or(NONE, |(v, e)| home[v].at(e));
                home[out].push_steps(point, counting, n);
                let position = each().find_map(|r| label_at(&label, r)).unwrap_or(NONE);
                label[out].push_steps(position, 0, n);
                let of_unit = first_variable.map_or(NONE, |(v, e)| owner[v].at(e));
                owner[out].push_steps(of_unit, 0, n);
                if point == NONE {
                    continue;
                }
                let unit = u64::from(of_unit);
                units.count_several(n as u64, unit, work, bytes_of(out), g.values[out].int, out_span.as_deref());
                if trains {
                    stretches.iter().flatten().for_each(|&(v, e, step, _)| terms.read_stretch(v, (e, step, n), unit));
                    for &(v, e, step, _) in stretches.iter().flatten().filter(|_| gives) {
                        let home = owner[v].get(e).filter(|&u| u != NONE).map(u64::from);
                        terms.give_stretch(v, (e, step, n), unit, home);
                    }
                }
                for (v, e, step, _) in stretches.iter().copied().flatten() {
                    let elements = (0..n).map(|k| e.wrapping_add_signed(k as isize * step));
                    if is_stored(v) {
                        if !matches!(read[v], ReadBy::All(MANY)) {
                            elements.enumerate().for_each(|(k, e)| read[v].mark(g.values[v].len(), e, 1, point + k as u32 * counting));
                        }
                        if last_read != Some((v, unit)) {
                            readers[v].insert(unit);
                            last_read = Some((v, unit));
                        }
                        continue;
                    }
                    let Some(from) = owner[v].get(e).filter(|&u| u != NONE) else { continue };
                    let pair = (u64::from(from), unit);
                    if pair.0 == pair.1 {
                        continue;
                    }
                    if run.as_ref().is_none_or(|r| r.0 != pair) {
                        if let Some(((src, dst), elements)) = run.replace((pair, Vec::new())) {
                            add_readings(&mut edges, src, dst, elements)?;
                        }
                    }
                    run.as_mut().expect("set above").1.extend(elements.map(|e| (v as u32, e as u32)));
                }
            }
            if let Some(((src, dst), elements)) = run {
                add_readings(&mut edges, src, dst, elements)?;
            }
        }

        // sums over a row, and rows added at the places of a list, for units that hold rows: what an element reads stands
        // next to each other for long stretches
        if let (true, true, Some(r), Op::Reduce { .. } | Op::ScatterAdd { .. }) = (by_rows, along.is_some(), own_range, &node.op) {
            walked = false;
            let mut owners = StepList::default();
            // output elements `i..i + of` of unit `unit` read the elements of `v` from `e` on, one each (`of` > 1), or
            // element `i` reads all `n` of them
            let mut reads = |unit: UnitId, i: usize, of: usize, v: ValueId, e: usize, n: usize| -> SplitResult<()> {
                let mut at = 0;
                while at < n {
                    let (v, e, step, m) = g.root_stretch(v, None, e + at);
                    let m = if step == 1 { m.min(n - at) } else { 1 };
                    if matches!(g.values[v].kind, Kind::Const { .. }) {
                        if !matches!(read[v], ReadBy::All(MANY)) {
                            for k in 0..m {
                                let point = ranges[r].first + i + if of > 1 { at + k } else { 0 };
                                read[v].mark(g.values[v].len(), e + k, 1, point as u32);
                            }
                        }
                        readers[v].insert(unit);
                        if trains {
                            terms.read_stretch(v, (e, step, m), unit);
                            terms.give_stretch(v, (e, step, m), unit, None);
                        }
                        at += m;
                        continue;
                    }
                    let (_, _, m, from) = of_one_unit(&owner[v], (v, e, m), false);
                    if trains {
                        terms.give_stretch(v, (e, step, m), unit, from.map(|f| f.0));
                    }
                    if let Some((from, _)) = from.filter(|f| f.0 != unit) {
                        add_edge(&mut edges, from, unit, Rational::from_int(m as u64))?.insert_range(v as u32, e as u32, m as u32);
                    }
                    at += m;
                }
                Ok(())
            };
            match &node.op {
                Op::Reduce { x, base, offs, .. } => {
                    // the row's places as stretches
                    let mut rows: Vec<(usize, usize)> = Vec::new();
                    for &o in offs {
                        match rows.last_mut() {
                            Some(last) if last.0 + last.1 == o as usize => last.1 += 1,
                            _ => rows.push((o as usize, 1)),
                        }
                    }
                    let work = if len > 0 { cost(g, k, 0) } else { (0, 0) };
                    for i in 0..len {
                        let first = base[i] as usize;
                        let position = offs.iter().find_map(|&o| label_at(&label, g.root(*x, first + o as usize))).unwrap_or(NONE);
                        label[out].push(position);
                        let unit = units.assign(g, &ranges, r, i, placed(out, i, position), true);
                        owners.push(unit as u32);
                        units.count(unit, work.0 * times + if backwards { work.1 } else { 0 }, bytes_of(out), g.values[out].int, out_span.as_deref());
                        for &(o, n) in &rows {
                            reads(unit, i, 1, *x, first + o, n)?;
                        }
                    }
                }
                Op::ScatterAdd { data, updates, row, start, list } => {
                    // a row of the result has one position, so it is one unit
                    let width: usize = g.values[out].dims[1..].iter().product();
                    for i in (0..len).step_by((*row).max(1)) {
                        let (r_out, position) = (i / row, (i / width) as u32);
                        let unit = (i..i + row).map(|i| units.assign(g, &ranges, r, i, position, true)).last().expect("a row of a tensor with elements");
                        label[out].push_steps(position, 0, *row);
                        owners.push_steps(unit as u32, 0, *row);
                        let work = cost(g, k, i);
                        units.count_several(*row as u64, unit, work.0 * times + if backwards { work.1 } else { 0 }, bytes_of(out), g.values[out].int, out_span.as_deref());
                        reads(unit, i, *row, *data, i, *row)?;
                        for &from in &list[start[r_out] as usize..start[r_out + 1] as usize] {
                            reads(unit, i, *row, *updates, from as usize * row, *row)?;
                        }
                    }
                }
                _ => unreachable!("matched above"),
            }
            owner[out] = owners;
        }

        // readings without a weight, one after the other between the same two units (the sum of a row): put together
        // before they are added
        let mut together: ((UnitId, UnitId), Vec<(u32, u32)>) = ((0, 0), Vec::new());
        let mut raw: Vec<(usize, usize)> = Vec::new();
        for i in 0..if walked { len } else { 0 } {
            raw.clear();
            operator.reads_in_order(i, &mut |input, e| raw.push(g.root(operands[input], e)));
            let stored = |(v, e): (usize, usize)| match &g.values[v].kind {
                Kind::Const { data, .. } => Some(match data.held() {
                    Some(held) => held[e],
                    None => left_in_file[&v].borrow_mut().get(e),
                }),
                _ => None,
            };
            // the point this element belongs to, and its position
            let first_variable = raw.iter().copied().find(|&r| stored(r).is_none());
            let point = if elementwise {
                let h = first_variable.map_or(NONE, |(v, e)| home[v].at(e));
                home[out].push(h);
                let of_unit = first_variable.map_or(NONE, |(v, e)| owner[v].at(e));
                owner[out].push(of_unit);
                h
            } else {
                home[out].at(i)
            };
            let position = match &node.op {
                Op::ScatterAdd { .. } if along.is_some() => {
                    let dims = &g.values[out].dims;
                    (i / dims[1..].iter().product::<usize>()) as u32
                }
                _ => raw.iter().map(|&(v, e)| label[v].get(e).unwrap_or(NONE)).find(|&l| l != NONE).unwrap_or(NONE),
            };
            label[out].push(position);
            if let Some(r) = own_range {
                owner[out].push(units.assign(g, &ranges, r, i, placed(out, i, position), along.is_some()) as u32);
            }
            if point == NONE {
                continue;
            }
            let (forward, backward) = cost(g, k, i);
            let unit = u64::from(owner[out].at(i));
            units.count(unit, forward * times + if backwards { backward } else { 0 }, bytes_of(out), g.values[out].int, out_span.as_deref());
            // the weight a value is multiplied by: its partner in a product of a Conv or a MatMul
            let mut strengths: Vec<((usize, usize), Option<f64>)> = Vec::new();
            if paired {
                for pair in raw.chunks(2) {
                    match pair {
                        [a, b] => match (stored(*a), stored(*b)) {
                            (None, w) => {
                                strengths.push((*a, w));
                                if w.is_none() {
                                    strengths.push((*b, None));
                                }
                            }
                            (w, None) => strengths.push((*b, w)),
                            (Some(_), Some(_)) => {}
                        },
                        // the bias, or the third operand of a Gemm
                        [a] if stored(*a).is_none() => strengths.push((*a, None)),
                        _ => {}
                    }
                }
            } else {
                strengths.extend(raw.iter().filter(|&&r| stored(r).is_none()).map(|&r| (r, None)));
            }
            for ((v, e), w) in strengths {
                let Some(from) = owner[v].get(e).filter(|&u| u != NONE) else { continue };
                if as_block.as_ref().is_some_and(|b| b.0.contains(&v)) {
                    continue;
                }
                let (src, dst) = (u64::from(from), unit);
                let strength = match w {
                    None if src == dst => continue,
                    None => {
                        if together.0 != (src, dst) {
                            let ((src, dst), elements) = std::mem::replace(&mut together, ((src, dst), Vec::new()));
                            add_readings(&mut edges, src, dst, elements)?;
                        }
                        together.1.push((v as u32, e as u32));
                        continue;
                    }
                    Some(w) => Rational::from_f64_abs(w).ok_or_else(|| SplitError::bad_input(format!("node {}", node.name), "a weight is not finite or is not an exact rational of 128 bits"))?,
                };
                if src != dst {
                    add_edge(&mut edges, src, dst, strength)?.insert(v as u32, e as u32);
                }
            }
            for &r in &raw {
                if stored(r).is_some() {
                    read[r.0].mark(g.values[r.0].len(), r.1, 1, point);
                    readers[r.0].insert(unit);
                }
            }
            // (a look-up by indices known only in the run is counted below)
            if terms.on && terms.takes[out] && !matches!(node.op, Op::Lookup { .. }) {
                raw.iter().for_each(|&(v, e)| terms.read(v, e, unit));
                let home_of = |(v, e): (usize, usize)| owner[v].get(e).filter(|&u| u != NONE).map(|u| u64::from(u));
                // the gradient goes to one of several elements, by their values: to every unit with a candidate, once
                let candidates: Option<Vec<(usize, usize)>> = match &node.op {
                    Op::Pool { max: true, .. } | Op::Extreme { .. } => Some(raw.clone()),
                    Op::Where { a, b, ia, ib, .. } => Some(vec![g.root(*a, ia.at(i)), g.root(*b, ib.at(i))]),
                    _ => None,
                };
                if let Some(candidates) = candidates {
                    let takers: BTreeSet<UnitId> = candidates.iter().filter_map(|&(v, e)| terms.taker(v, e, || home_of((v, e)))).filter(|&u| u != unit).collect();
                    if !takers.is_empty() {
                        *terms.chosen.entry((unit, takers.into_iter().collect())).or_insert(0) += g.format.bytes();
                    }
                } else {
                    operator.backward(g.format, &[], i, 0.0, 0.0, &Zeros, &mut |input, e, _| {
                        let (v, e) = g.root(operands[input], e);
                        if let Some(to) = terms.taker(v, e, || home_of((v, e))) {
                            terms.to_unit(unit, to, 1);
                            if terms.graded(v) {
                                terms.give(unit, to, &Runs::one(v as u32, e as u32));
                            }
                        }
                    });
                }
            }
        }
        let ((src, dst), elements) = together;
        add_readings(&mut edges, src, dst, elements)?;
        if let (Some((_, sample_first)), Op::Conv { x, w, group, win, .. }) = (&as_block, &node.op) {
            let Kind::Const { data: kernel, .. } = &g.values[*w].kind else { unreachable!("checked above") };
            let kernel = kernel.slice()?;
            let (channels, out_channels) = (g.values[*x].dims[1], g.values[out].dims[1]);
            {
                let as_u64 = |v: &[usize]| v.iter().map(|&x| x as u64).collect::<Vec<u64>>();
                let window = crate::blocks::ConvWindow {
                    in_channels: channels as u64,
                    out_channels: out_channels as u64,
                    group: *group as u64,
                    in_spatial: as_u64(&win.in_spatial),
                    out_spatial: as_u64(&win.out_spatial),
                    kernel: as_u64(&win.kernel),
                    strides: as_u64(&win.strides),
                    pads: as_u64(&win.pads),
                    dilations: as_u64(&win.dilations),
                };
                let columns = (channels / group * win.kernel_len()) as u64;
                let out_first = ranges[range_of_value[&out]].first;
                for n in 0..sample_first.len() {
                    let src_first = u64::from(sample_first[n]);
                    let dst_first = (out_first + n * out_channels * win.out_len()) as u64;
                    let block = crate::blocks::Block::conv(src_first, dst_first, CouplingKind::Info, g.format.bytes(), Timescale::Inf, g.format, window.clone(), &|row, col| kernel[(row * columns + col) as usize])?;
                    blocks.push(block);
                    block_kernels.push((dst_first, *w));
                    let per_sample = channels * win.in_len();
                    block_reads.push((0..per_sample).map(|e| g.root(*x, n * per_sample + e)).map(|(v, e)| (v as u32, e as u32)).collect());
                }
            }
        }
        // a table looked up by indices given at run time: any row may be asked for, so whoever looks up keeps it whole
        if let Op::Lookup { table, post, .. } = &node.op {
            let looking: BTreeSet<UnitId> = owner[out].iter().filter(|&u| u != NONE).map(|u| u64::from(u)).collect();
            for v in roots_of(*table).into_iter().filter(|&v| matches!(g.values[v].kind, Kind::Const { .. })) {
                read[v] = ReadBy::All(MANY);
                readers[v].extend(looking.iter().copied());
                if terms.trained(v) {
                    let rows = g.values[operands[1]].len();
                    for (i, u) in owner[out].iter().enumerate().filter(|&(_, u)| u != NONE) {
                        // position across the rows: (what is before the looked-up axis, what is after it)
                        terms.looked_up.entry((v, i / (rows * post) * post + i % post)).or_default().push(u64::from(u));
                    }
                }
            }
        }
        units.close_node();
        // what no later node reads
        for v in operands.iter().copied().flat_map(roots_of).chain([out]) {
            if last_reader[v].is_none_or(|last| last <= k) {
                home[v] = StepList::default();
                owner[v] = StepList::default();
                label[v] = StepList::default();
            }
        }
    }
    let Units { of_point: unit_of_point, field: unit_field, label: unit_label, of_block: block_unit, mut compute, mut memory, values: unit_values, held, errors, .. } = units;
    let n_units = unit_field.len();
    let mut unit_params = vec![0u64; n_units];
    // a block's unit has the block's own figures: its weights and every value it computes; its estimate of work
    for (&block, &unit) in &block_unit {
        compute[unit as usize] = g.fallback[block].compute;
        memory[unit as usize] = g.fallback[block].memory();
    }

    // stored numbers: a tensor whose every element is read by one point only (a dense layer's rows), or that one
    // unit alone reads, is in the memory of the units that read it; any other is a shared block
    let mut shared = Vec::new();
    let is_read: Vec<bool> = readers.iter().map(|r| !r.is_empty()).collect();
    for (v, value) in g.values.iter().enumerate() {
        let units = std::mem::take(&mut readers[v]);
        let bytes = bytes_of(v);
        if units.is_empty() {
            continue;
        }
        let trainable = g.params.contains(&v);
        if units.len() == 1 {
            let u = *units.first().expect("one unit") as usize;
            let kept = read[v].elements(value.len());
            memory[u] += bytes * kept;
            unit_params[u] += if trainable { kept } else { 0 };
        } else if let Some(points) = read[v].single() {
            for p in points {
                memory[unit_of_point[p as usize] as usize] += bytes;
                unit_params[unit_of_point[p as usize] as usize] += u64::from(trainable);
            }
        } else {
            shared.push(SharedParams { value: v, name: value.name.clone(), bytes: bytes * value.len() as u64, units: units.into_iter().collect(), trainable });
        }
    }

    let value_sums = if terms.on && terms.summed { value_sums(&edges, |e| &e.sources, &terms) } else { Vec::new() };
    let sends = unit_sends(&edges, |e| &e.sources, &blocks, &block_reads, &|v| bytes_of(v as usize));

    // couplings between units
    // (in the compact form at once: written out they would take several times the room)
    let couplings: CouplingList = edges
        .into_iter()
        .map(|((src, dst), edge)| {
            let bytes: u64 = edge.sources.counts().map(|(v, n)| n * bytes_of(v)).sum();
            Coupling::new(src, dst, edge.strength, Timescale::Inf, CouplingKind::Info, bytes)
        })
        .collect();

    let fields: Vec<Field> = ranges
        .iter()
        .enumerate()
        .map(|(r, range)| {
            let mut f = Field::new(r as u32, Reach::Finite { hops: 1 });
            f.label = match range.node {
                None => format!("input {}", g.values[range.value].name),
                Some(k) => format!("{} {}", g.nodes[k].onnx_op, g.nodes[k].name),
            };
            f
        })
        .collect();
    let grouped = scatter;
    let units: Vec<Unit> = (0..n_units)
        .map(|u| {
            let mut unit = Unit::new(u as u64, unit_field[u], compute[u], memory[u], options.rate_hz);
            if grouped && unit_label[u] != NONE {
                unit.group = Some(u64::from(unit_label[u]));
            }
            if block_unit.values().any(|&b| b == u as u64) {
                unit.requires = Some(crate::fallback::RUNTIME.into());
            }
            unit
        })
        .collect();
    let graph = if blocks.is_empty() { CouplingGraph::from_list(fields, units, couplings) } else { CouplingGraph::with_blocks(fields, units, couplings.to_vec(), blocks) }
        .and_then(|g| g.with_shared(shared_weights(&shared)))
        .and_then(|g| g.with_sends(sends.iter().map(|s| crate::coupling::Sends::of_units(s.src, s.bytes, s.readers.iter().copied())).collect()))
        .map_err(graph_error)?;
    let mut held = held;
    held.extend(errors.into_iter().map(|((unit, first, last), bytes)| Held { unit, bytes, first, last }));
    let graph = graph.with_held(held).map_err(graph_error)?;
    // the stored numbers the units read, also inside a part another runtime runs; with blocks too, so that the graph
    // with blocks written out is the one without
    let elsewhere: BTreeSet<&str> = g.fallback.iter().flat_map(|b| b.weights.iter().map(|w| w.as_str())).collect();
    let mut weights = Vec::new();
    for (v, value) in g.values.iter().enumerate() {
        if let Kind::Const { data, .. } = &value.kind {
            let read = is_read[v] || elsewhere.contains(value.name.as_str());
            if read && !value.int && !value.is_empty() {
                weights.push(crate::coupling::StoredNumbers { count: value.len() as u64, dtype: g.format, sha256: data.sha256(g.format)? });
            }
        }
    }
    let graph = graph.with_weights(weights).map_err(graph_error)?;
    let fallback = block_unit.iter().map(|(&block, &unit)| (unit, g.fallback[block].clone())).collect();
    let (training, updates, parameters) = terms.finish();
    Ok(OpCoupling { graph, unit_of_point, shared, unit_values, unit_params, block_kernels, fallback, sends, training, updates, sums: Sums { values: value_sums, parameters } })
}

/// The coupling graph of `g` with one unit per point: unit `p` is point `p` of [`OpGraph::point_ranges`], so the
/// part of unit `p` in a plan is the device of point `p` for [`crate::oprun::infer_split`] and
/// [`crate::oprun::sgd_step_split`]. Stored tensors that several units read (a convolution's kernel) are not in
/// the units' memory; [`coupling_graph`] also returns them. Not for a model with fallback blocks.
pub fn point_graph(g: &OpGraph, rate_hz: Rational) -> SplitResult<CouplingGraph> {
    if !g.fallback.is_empty() {
        // the points of a block are one unit, so units are not points there
        return Err(SplitError::bad_input("model", "a model with fallback blocks has units that hold several points: use coupling_graph and OpCoupling::device_of_point"));
    }
    Ok(coupling_graph(g, &Options::new(rate_hz))?.graph)
}
