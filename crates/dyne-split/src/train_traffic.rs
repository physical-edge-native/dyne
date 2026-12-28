//! What a training step of a model of operators sends, in the coupling graph the matcher splits (issue #561,
//! REQ-TASK-1).
//!
//! The graph of [`crate::opcoupling::coupling_graph`] has one direction only: the values read in the forward
//! computation. A training step ([`crate::oprun::sgd_step_split`]) sends more:
//!
//! - **backward**: the unit that computed an element gives one term to every element it read. A term for a
//!   value goes to the unit that computed the value; a term for a stored number the step updates goes to the
//!   number's **home**, the unit that reads it first in the forward order, which adds its gradient. The model's
//!   inputs get none;
//! - **after the update**: a stored number that several units read is sent from its home to the others, once to
//!   each part.
//!
//! [`with_training_traffic`] adds both to the graph: couplings from the reader back to the unit that computed the
//! value, and between a stored number's home and its other readers. A unit then sends different things to
//! different units, so the graph also says what each unit sends ([`crate::coupling::Sends`]): a value or an
//! updated number once to every part that reads it, a term to the one unit it is for. Counted that way, the bytes
//! between any two parts are the ones the split step sends, for every assignment, with two exceptions:
//!
//! - an operator that passes its gradient to one of several elements, chosen by their values (`MaxPool`,
//!   `ReduceMax`, `ReduceMin`, `Where`): each part that holds a candidate is counted as getting the term;
//! - a look-up by indices known only when the model runs (`Gather` with computed indices): which row of the
//!   table it reads is not known when the graph is made. Nothing is counted for the table.
//!
//! A new coupling's strength is that of the coupling the other way round (as in [`crate::train::training_graph`]);
//! between units that only share stored numbers it is 0.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::{BTreeMap, BTreeSet};
use std::vec;
use std::vec::Vec;

use crate::coupling::{Coupling, CouplingGraph, Kind as CouplingKind, Sends, Timescale, UnitId};
use crate::error::{SplitError, SplitResult};
use crate::opcoupling::OpCoupling;
use crate::opgraph::{Kind, Op, OpGraph, ValueId};
use crate::oprun::NodeOperator;
use crate::ops::{Operator, Values};
use crate::rational::Rational;

const NONE: u32 = u32::MAX;

struct Ones;

impl Values for Ones {
    fn get(&self, _input: usize, _element: usize) -> f64 {
        1.0
    }
}

/// What every unit sends in one training step: bytes by the sending unit and the set of units that get them, and how
/// many of them only pass through the receiver: a gradient term is added to its sum on arrival, an updated number
/// takes the place of the old one. (The values of the forward computation are kept for the backward one.)
type Sent = BTreeMap<(UnitId, Vec<UnitId>), (u64, u64)>;

fn sent_by_units(g: &OpGraph, unit_of_point: &[UnitId]) -> Sent {
    let bytes_of = |v: ValueId| if g.values[v].int { 8 } else { g.format.bytes() };
    // the unit that has each element, given or computed
    let mut owner: Vec<Vec<u32>> = vec![Vec::new(); g.values.len()];
    for r in g.point_ranges() {
        owner[r.value] = unit_of_point[r.first..r.first + r.len].iter().map(|&u| u as u32).collect();
    }
    let trained = |v: ValueId| matches!(g.values[v].kind, Kind::Const { param: true, .. });
    let mut home: Vec<Vec<u32>> = g.values.iter().enumerate().map(|(v, x)| if trained(v) { vec![NONE; x.len()] } else { Vec::new() }).collect();
    // the other units that read each computed value and each trained number
    let mut readers: BTreeMap<(ValueId, usize), BTreeSet<UnitId>> = BTreeMap::new();
    for (k, node) in g.nodes.iter().enumerate() {
        let operands = node.op.operands();
        let operator = NodeOperator { graph: g, node: k };
        let elementwise = node.op.is_elementwise();
        if elementwise {
            owner[node.out] = vec![NONE; g.values[node.out].len()];
        }
        for i in 0..g.values[node.out].len() {
            let mut read: Vec<(ValueId, usize)> = Vec::new();
            operator.reads_in_order(i, &mut |input, e| read.push(g.root(operands[input], e)));
            if elementwise {
                // computed where its first operand that is not stored is
                let first = read.iter().find(|&&(v, _)| !matches!(g.values[v].kind, Kind::Const { .. }));
                owner[node.out][i] = first.map_or(NONE, |&(v, e)| owner[v][e]);
            }
            let unit = owner[node.out][i];
            if unit == NONE {
                continue;
            }
            for (v, e) in read {
                let holder = if trained(v) {
                    let h = &mut home[v][e];
                    if *h == NONE {
                        *h = unit;
                    }
                    *h
                } else {
                    owner[v].get(e).copied().unwrap_or(NONE)
                };
                if holder != NONE && holder != unit {
                    readers.entry((v, e)).or_default().insert(u64::from(unit));
                }
            }
        }
    }
    let mut sent = Sent::new();
    for ((v, e), units) in readers {
        let holder = if trained(v) { home[v][e] } else { owner[v][e] };
        let (b, e) = (bytes_of(v), sent.entry((u64::from(holder), units.into_iter().collect())).or_insert((0, 0)));
        *e = (e.0 + b, e.1 + if trained(v) { b } else { 0 });
    }
    // the terms of the backward pass
    for (k, node) in g.nodes.iter().enumerate() {
        let operands = node.op.operands();
        let operator = NodeOperator { graph: g, node: k };
        let holder = |input: usize, e: usize| -> Option<(u32, u64)> {
            let (v, e) = g.root(operands[input], e);
            let h = match &g.values[v].kind {
                Kind::Node(_) => owner[v][e],
                Kind::Const { param: true, .. } => home[v][e],
                _ => NONE,
            };
            (h != NONE).then(|| (h, bytes_of(v)))
        };
        // one term, to one of several elements: which one depends on the values
        let condition = if let Op::Where { c, .. } = &node.op { Some(*c) } else { None };
        let chosen = condition.is_some() || matches!(node.op, Op::Pool { max: true, .. } | Op::Extreme { .. });
        for i in 0..g.values[node.out].len() {
            let unit = owner[node.out][i];
            if unit == NONE {
                continue;
            }
            let from = u64::from(unit);
            if chosen {
                let (mut units, mut bytes) = (BTreeSet::new(), 0);
                operator.reads_in_order(i, &mut |input, e| {
                    if Some(operands[input]) != condition {
                        if let Some((h, b)) = holder(input, e).filter(|x| x.0 != unit) {
                            units.insert(u64::from(h));
                            bytes = b;
                        }
                    }
                });
                // both branches of a `Where` that are read at all are candidates
                if let Op::Where { a, b, ia, ib, .. } = &node.op {
                    for (v, e) in [(*a, ia.at(i)), (*b, ib.at(i))] {
                        let input = operands.iter().position(|&x| x == v).expect("an operand");
                        if let Some((h, b)) = holder(input, e).filter(|x| x.0 != unit) {
                            units.insert(u64::from(h));
                            bytes = b;
                        }
                    }
                }
                if !units.is_empty() {
                    let e = sent.entry((from, units.into_iter().collect())).or_insert((0, 0));
                    *e = (e.0 + bytes, e.1 + bytes);
                }
            } else if !matches!(node.op, Op::Lookup { .. } | Op::Fallback { .. }) {
                operator.backward(g.format, &[], i, 1.0, 1.0, &Ones, &mut |input, e, _| {
                    if let Some((h, b)) = holder(input, e).filter(|x| x.0 != unit) {
                        let e = sent.entry((from, vec![u64::from(h)])).or_insert((0, 0));
                        *e = (e.0 + b, e.1 + b);
                    }
                });
            }
        }
    }
    sent
}

/// The coupling graph of `c` (made from `g` without blocks) with what a training step sends besides the forward
/// values. See the module documentation. A graph whose couplings are held as blocks is returned as it is: its
/// training traffic is not counted.
pub fn with_training_traffic(g: &OpGraph, mut c: OpCoupling) -> SplitResult<OpCoupling> {
    if !c.graph.blocks().is_empty() {
        return Ok(c);
    }
    let sent = sent_by_units(g, &c.unit_of_point);
    let mut bytes: BTreeMap<(UnitId, UnitId), u64> = BTreeMap::new();
    let mut entries_of: BTreeMap<UnitId, usize> = BTreeMap::new();
    for ((src, readers), (b, _)) in &sent {
        *entries_of.entry(*src).or_insert(0) += 1;
        for &r in readers {
            *bytes.entry((*src, r)).or_insert(0) += b;
        }
    }
    let known: BTreeMap<(UnitId, UnitId), Coupling> = c.graph.couplings().iter().map(|x| ((x.src, x.dst), x)).collect();
    let couplings: Vec<Coupling> = bytes
        .iter()
        .map(|(&(src, dst), &b)| match (known.get(&(src, dst)), known.get(&(dst, src))) {
            (Some(&x), _) => Coupling { bytes: b, ..x },
            (None, Some(&back)) => Coupling { src, dst, bytes: b, ..back },
            (None, None) => Coupling::new(src, dst, Rational::ZERO, Timescale::Inf, CouplingKind::Info, b),
        })
        .collect();
    // a forward coupling that a run would not send anything for (it cannot be missing) must stay in the graph
    let rest = known.iter().filter(|(pair, _)| !bytes.contains_key(pair)).map(|(_, &x)| x);
    let couplings: Vec<Coupling> = couplings.into_iter().chain(rest).collect();
    // a unit that sends one thing only needs no entry: its couplings say it all, unless some of it passes through
    let sends: Vec<Sends> = sent.into_iter().filter(|((src, _), (_, passing))| entries_of[src] > 1 || *passing > 0).map(|((src, readers), (b, passing))| Sends::of_units(src, b, readers).with_passing(passing)).collect();
    c.graph = CouplingGraph::new(c.graph.fields().to_vec(), c.graph.units().to_vec(), couplings)
        .and_then(|x| x.with_shared(c.graph.shared().to_vec()))
        .and_then(|x| x.with_sends(sends))
        .map_err(|e| SplitError::bad_input(e.place, e.reason))?;
    Ok(c)
}

/// The bytes one training step sends between parts, by the graph: `out[a * parts + b]` from part `a` to part `b`.
/// What a unit sends goes once to every part with a unit that reads it.
pub fn bytes_between(graph: &CouplingGraph, part_of_unit: &[usize], parts: usize) -> Vec<u64> {
    let mut out = vec![0u64; parts * parts];
    let sends = graph.sends();
    for u in graph.units() {
        let from = part_of_unit[u.id as usize];
        let start = sends.partition_point(|s| s.src < u.id);
        let mine: Vec<&Sends> = sends[start..].iter().take_while(|s| s.src == u.id).collect();
        let mut to = vec![0u64; parts];
        if mine.is_empty() {
            for c in graph.out_edges(u.id) {
                let p = part_of_unit[c.dst as usize];
                to[p] = to[p].max(c.bytes);
            }
        }
        for s in mine {
            let reached: BTreeSet<usize> = s.readers.iter().flat_map(|&(a, b)| a..=b).map(|r| part_of_unit[r as usize]).collect();
            for p in reached {
                to[p] += s.bytes;
            }
        }
        for (p, b) in to.into_iter().enumerate().filter(|x| x.0 != from) {
            out[from * parts + p] += b;
        }
    }
    out
}
