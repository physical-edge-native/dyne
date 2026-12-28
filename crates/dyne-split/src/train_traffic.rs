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
//! Under [`crate::train::TrainGuarantee::Deterministic`] a part sends one sum of terms for every element, whichever of its
//! units give the terms ([`crate::opcoupling::Sums`]). The graph lists such a sum at the unit it is **for**, with the units
//! that give the terms as readers: a coupling's bytes are then those of both directions, which is what a split is
//! evaluated with (a link carries what its two devices exchange), and the room for the sums is counted where they are
//! added up. The coupling back has no bytes of its own; it says that the two units wait for each other.
//! The entry says how many of its bytes go back ([`crate::coupling::Sends::returned`]), so that a plan states what each part
//! sends the other.
//!
//! Both are counted while the graph is built ([`crate::opcoupling`]), by whole rows where units hold rows, so that a model
//! need not be walked product by product. [`with_training_traffic`] adds them to the graph: couplings from the reader back to the unit that computed the
//! value, and between a stored number's home and its other readers. A unit then sends different things to
//! different units, so the graph also says what each unit sends ([`crate::coupling::Sends`]): a value or an
//! updated number once to every part that reads it, a term to the one unit it is for. Counted that way, the bytes
//! between any two parts are the ones the split step sends, for every assignment, with two exceptions, where it is not less unless said otherwise:
//!
//! - an operator that passes its gradient to one of several elements, chosen by their values (`MaxPool`,
//!   `ReduceMax`, `ReduceMin`, `Where`): each part that holds a candidate is counted as getting the term;
//! - a look-up by indices known only when the model runs (`Gather` with computed indices): which row of the trained
//!   table it reads is not known when the graph is made. The most there can be is counted: a gradient term to every part
//!   that looks up no later, and every row looked up sent after the update to every part that looks up later. If other
//!   operators read the same table (a tied output layer), what they send to the rows looked up is not counted.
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
use crate::opcoupling::{OpCoupling, UnitSends};
use crate::rational::Rational;

/// What unit `src` sends in the forward pass, from the couplings and the entries of a graph without blocks: bytes by the
/// set of units that get them. For a unit that is not listed the sets of values its couplings read form a chain
/// ([`OpCoupling::sends`]): what lies between two sizes is read by all couplings of the larger size and above.
fn forward(graph: &CouplingGraph, src: UnitId) -> BTreeMap<Vec<UnitId>, u64> {
    let start = graph.sends().partition_point(|s| s.src < src);
    let listed: BTreeMap<Vec<UnitId>, u64> =
        graph.sends()[start..].iter().take_while(|s| s.src == src).map(|s| (s.readers.iter().flat_map(|&(a, b)| a..=b).collect(), s.bytes)).collect();
    if !listed.is_empty() {
        return listed;
    }
    let couplings: Vec<Coupling> = graph.out_edges(src).collect();
    let mut sent = BTreeMap::new();
    let mut below = 0;
    for size in couplings.iter().map(|c| c.bytes).filter(|&b| b > 0).collect::<BTreeSet<u64>>() {
        let readers: BTreeSet<UnitId> = couplings.iter().filter(|c| c.bytes >= size).map(|c| c.dst).collect();
        sent.insert(readers.into_iter().collect(), size - below);
        below = size;
    }
    sent
}

/// The coupling graph of `c` (made with [`crate::opcoupling::Options::train`]) with what a training step sends besides
/// the forward values ([`OpCoupling::training`]). See the module documentation. A graph whose couplings are held as
/// blocks is returned as it is: its training traffic is not counted. It is made unit by unit: a large graph exists once
/// before and once after.
pub fn with_training_traffic(mut c: OpCoupling) -> SplitResult<OpCoupling> {
    if !c.graph.blocks().is_empty() {
        return Ok(c);
    }
    let before = c.graph.couplings();
    let mut couplings = crate::pair_list::Collector::after(crate::pair_list::PairList::default(), before.len());
    let mut sends: Vec<Sends> = Vec::new();
    // what a unit sends besides, with whether it only passes through the receiver and whether it is a sum, by the unit. A gradient term is
    // added to its sum on arrival, an updated number takes the place of the old one; the forward values are kept for the
    // backward pass. A sum is listed the other way round, at the unit it is for: what two parts exchange counts both ways
    // together. Room for it is needed where it is added up, with the reader, so there it does not only pass through
    let mut more: Vec<(&UnitSends, bool, bool)> = c.training.iter().map(|s| (s, true, false)).collect();
    more.extend(c.sums.values.iter().map(|s| (s, false, true)));
    more.extend(c.sums.parameters.iter().map(|s| (s, true, true)));
    more.sort_by_key(|s| s.0.src);
    let mut more = more.into_iter().peekable();
    // the sums still go back: the two units wait for each other in a step
    let mut back: Vec<(UnitId, UnitId)> = c.sums.values.iter().flat_map(|s| s.readers.iter().map(|&r| (r, s.src))).collect();
    back.sort_unstable();
    back.dedup();
    let mut back = back.into_iter().peekable();
    for src in 0..c.graph.len() as UnitId {
        // bytes, and how many of them only pass through the receiver, and how many go the other way
        let mut sent: BTreeMap<Vec<UnitId>, (u64, u64, u64)> = forward(&c.graph, src).into_iter().map(|(k, b)| (k, (b, 0, 0))).collect();
        while let Some((s, passes, sum)) = more.next_if(|s| s.0.src == src) {
            let e = sent.entry(s.readers.clone()).or_insert((0, 0, 0));
            *e = (e.0 + s.bytes, e.1 + if passes { s.bytes } else { 0 }, e.2 + if sum { s.bytes } else { 0 });
        }
        let mut bytes: BTreeMap<UnitId, u64> = BTreeMap::new();
        for (readers, (b, _, _)) in &sent {
            for &r in readers {
                *bytes.entry(r).or_insert(0) += b;
            }
        }
        while let Some((_, dst)) = back.next_if(|x| x.0 == src) {
            bytes.entry(dst).or_insert(0);
        }
        // a forward coupling that a run would not send anything for (it cannot be missing) must stay in the graph
        let mut to: BTreeMap<UnitId, Coupling> = c.graph.out_edges(src).map(|x| (x.dst, x)).collect();
        for (dst, b) in bytes {
            let x = to.entry(dst).or_insert_with(|| match before.find(dst as usize, src as usize) {
                Some(back) => Coupling { src, dst, ..before.get(back) },
                None => Coupling::new(src, dst, Rational::ZERO, Timescale::Inf, CouplingKind::Info, 0),
            });
            x.bytes = b;
        }
        to.into_values().for_each(|x| couplings.push(x));
        // a unit that sends one thing only needs no entry: its couplings say it all, unless some of it passes through or goes the
        // other way
        let several = sent.len() > 1;
        sends.extend(sent.into_iter().filter(|(_, (_, passing, returned))| several || *passing > 0 || *returned > 0).map(|(readers, (b, passing, returned))| Sends::of_units(src, b, readers).with_passing(passing).with_returned(returned)));
    }
    c.graph = c.graph.with_couplings(couplings.finish(), sends).map_err(|e| SplitError::bad_input(e.place, e.reason))?;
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
                to[p] += s.bytes - s.returned;
                if p != from {
                    out[p * parts + from] += s.returned;
                }
            }
        }
        for (p, b) in to.into_iter().enumerate().filter(|x| x.0 != from) {
            out[from * parts + p] += b;
        }
    }
    out
}

/// What one training step sends between every two parts that exchange, both ways together: `(a, b, forward, backward)`
/// with `a < b`: forward the values and the updated numbers, backward the gradient terms, as `dyne train` states them
/// after its last step. The exceptions of the module documentation hold: there `backward` is an upper bound.
pub fn both_directions(c: &OpCoupling, part_of_unit: &[usize], parts: usize) -> Vec<(usize, usize, u64, u64)> {
    let all = bytes_between(&c.graph, part_of_unit, parts);
    let between = |sends: &[crate::opcoupling::UnitSends]| {
        let mut out = vec![0u64; parts * parts];
        for s in sends {
            let from = part_of_unit[s.src as usize];
            let to: BTreeSet<usize> = s.readers.iter().map(|&r| part_of_unit[r as usize]).filter(|&p| p != from).collect();
            for p in to {
                out[from * parts + p] += s.bytes;
            }
        }
        out
    };
    let (training, updates) = (between(&c.training), between(&c.updates));
    let (to_values, to_parameters) = (between(&c.sums.values), between(&c.sums.parameters));
    let sums = |k: usize| to_values[k] + to_parameters[k];
    let mut out = Vec::new();
    for a in 0..parts {
        for b in a + 1..parts {
            let (k, l) = (a * parts + b, b * parts + a);
            let backward = training[k] + training[l] - updates[k] - updates[l] + sums(k) + sums(l);
            let total = all[k] + all[l];
            if total > 0 {
                out.push((a, b, total - backward, backward));
            }
        }
    }
    out
}
