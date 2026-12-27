//! Couplings held as blocks: all the edges between two ranges of units in one record (issue #561).
//!
//! A dense layer of 1024 rows reading 1024 units is a million couplings; a large model has billions. A [`Block`]
//! stands for all of them at once: every unit of a range of receiving units reads every unit of a range of sending
//! units (also where the weight is zero). It holds what a split needs without the weights themselves: the two
//! ranges, the kind, the bytes of one value, the time scale, a reference to the weights (where they are stored,
//! their shape, type and SHA-256), and for each receiving unit the sum of the magnitudes of its weights.
//!
//! - [`dense_blocks`] makes the blocks of a dense network, one per layer.
//! - [`Block::canonical`] is the block's canonical text, the form in which a graph with blocks is hashed: it
//!   contains the SHA-256 of the weights, so two models with the same shape and different weights have different
//!   hashes, and it leaves out where the weights are stored (a path is not part of the model).
//! - [`Block::couplings`] writes a block out as single couplings, given a way to read the weights, for the parts
//!   of Dyne that still work edge by edge and for checking the two forms against each other.
//! - An interface's data is counted as for single couplings: by the distinct sending units ([`Block::cut`]).
//!
//! The weights are identified by the SHA-256 of their values as [`weights_sha256`] lays them out: row by row for
//! the receiving units, each value in the model's format, little-endian. That is independent of how a file
//! happens to store the matrix (ONNX stores a `MatMul` matrix the other way round).
//!
//! `no_std` with `alloc`; [`dense_blocks`] needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::coupling::{Coupling, Kind, Timescale, UnitId};
#[cfg(feature = "std")]
use crate::dense::Network;
use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::rational::Rational;
use crate::sha256::Sha256;

/// Where a block's weights are, and what they are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightRef {
    /// The file that stores them (empty: they are only in memory). Not part of the canonical text.
    pub file: String,
    /// The byte position of the first value in the file. Not part of the canonical text.
    pub offset: u64,
    /// `[receiving units, sending units]`.
    pub shape: [u64; 2],
    /// The values' format.
    pub dtype: Format,
    /// The SHA-256 of the values ([`weights_sha256`]), as 64 hexadecimal digits.
    pub sha256: String,
}

/// All the couplings from a range of sending units to a range of receiving units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// The sending units: `src_first .. src_first + src_count`.
    pub src_first: UnitId,
    pub src_count: u64,
    /// The receiving units: `dst_first .. dst_first + dst_count`.
    pub dst_first: UnitId,
    pub dst_count: u64,
    pub kind: Kind,
    /// Bytes of one value sent.
    pub bytes: u64,
    pub timescale_s: Timescale,
    pub weights: WeightRef,
    /// For each receiving unit, in order: the sum of the magnitudes of its weights, exactly.
    pub row_abs_sum: Vec<Rational>,
}

/// The SHA-256 of a matrix of weights: `rows` receiving units by `cols` sending units, `weight(row, col)` read row
/// by row, each value written in `dtype` (4 or 8 bytes, little-endian).
pub fn weights_sha256(rows: u64, cols: u64, dtype: Format, weight: &dyn Fn(u64, u64) -> f64) -> String {
    let mut h = Sha256::new();
    let mut buf: Vec<u8> = Vec::with_capacity(8 * cols as usize);
    for r in 0..rows {
        buf.clear();
        for c in 0..cols {
            let v = weight(r, c);
            match dtype {
                Format::F32 => buf.extend_from_slice(&(v as f32).to_le_bytes()),
                Format::F64 => buf.extend_from_slice(&v.to_le_bytes()),
            }
        }
        h.update(&buf);
    }
    h.finish_hex()
}

fn timescale_text(t: &Timescale) -> String {
    match t {
        Timescale::Seconds(r) => r.text(),
        Timescale::Inf => "inf".to_string(),
    }
}

impl Block {
    /// A block for `weight(row, col)`: the weight from sending unit `src_first + col` to receiving unit
    /// `dst_first + row`. Reads every weight once, for the hash and the row sums. A weight that is not finite, or
    /// a row whose sum of magnitudes is not an exact rational of 128 bits, is `E_BAD_INPUT`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        src_first: UnitId,
        src_count: u64,
        dst_first: UnitId,
        dst_count: u64,
        kind: Kind,
        bytes: u64,
        timescale_s: Timescale,
        dtype: Format,
        weight: &dyn Fn(u64, u64) -> f64,
    ) -> SplitResult<Block> {
        if src_count == 0 || dst_count == 0 {
            return Err(SplitError::bad_input("block", "a block needs at least one sending and one receiving unit"));
        }
        let overlap = src_first < dst_first + dst_count && dst_first < src_first + src_count;
        if overlap {
            return Err(SplitError::bad_input("block", "the sending and the receiving range overlap: a unit would read itself"));
        }
        let mut row_abs_sum = Vec::with_capacity(dst_count as usize);
        for r in 0..dst_count {
            let mut sum = Rational::ZERO;
            for c in 0..src_count {
                let at = || format!("block weight[{r}][{c}]");
                let w = Rational::from_f64_abs(weight(r, c)).ok_or_else(|| SplitError::bad_input(at(), "the weight is not finite or is not an exact rational of 128 bits"))?;
                sum = sum.checked_add(w).ok_or_else(|| SplitError::bad_input(at(), "the sum of the row's magnitudes is not an exact rational of 128 bits"))?;
            }
            row_abs_sum.push(sum);
        }
        let sha256 = weights_sha256(dst_count, src_count, dtype, weight);
        Ok(Block {
            src_first,
            src_count,
            dst_first,
            dst_count,
            kind,
            bytes,
            timescale_s,
            weights: WeightRef { file: String::new(), offset: 0, shape: [dst_count, src_count], dtype, sha256 },
            row_abs_sum,
        })
    }

    /// How many couplings the block stands for.
    pub fn edges(&self) -> u128 {
        self.src_count as u128 * self.dst_count as u128
    }

    /// The block's canonical text: one line of JSON with the keys in this order, without the weights' location.
    pub fn canonical(&self) -> String {
        self.text(false)
    }

    /// The block as one line of JSON. With `location`, the weights' `file` and `offset` come first inside
    /// `"weights"` (the form of a `.dcg` file); without, the text is [`Block::canonical`].
    pub fn text(&self, location: bool) -> String {
        let sums: Vec<String> = self.row_abs_sum.iter().map(|r| format!("\"{}\"", r.text())).collect();
        let mut place = String::new();
        if location {
            place.push_str("\"file\":");
            crate::json::write_str(&mut place, &self.weights.file);
            place.push_str(&format!(",\"offset\":{},", self.weights.offset));
        }
        format!(
            "{{\"src\":[{},{}],\"dst\":[{},{}],\"kind\":\"{}\",\"bytes\":{},\"timescale_s\":\"{}\",\"weights\":{{{}\"shape\":[{},{}],\"dtype\":\"{}\",\"sha256\":\"{}\"}},\"row_abs_sum\":[{}]}}",
            self.src_first,
            self.src_count,
            self.dst_first,
            self.dst_count,
            self.kind.name(),
            self.bytes,
            timescale_text(&self.timescale_s),
            place,
            self.weights.shape[0],
            self.weights.shape[1],
            self.weights.dtype.name(),
            self.weights.sha256,
            sums.join(",")
        )
    }

    /// Whether the pair `(src, dst)` is one of the block's couplings.
    pub fn covers(&self, src: UnitId, dst: UnitId) -> bool {
        (self.src_first..self.src_first + self.src_count).contains(&src) && (self.dst_first..self.dst_first + self.dst_count).contains(&dst)
    }

    /// The block as single couplings, sorted by `(src, dst)`: one for every pair, with the strength `|weight|`
    /// (zero weights included, as the block includes them). `weight(row, col)` must be the weights the block was
    /// made from: their hash is checked first (`E_BAD_INPUT` if it differs).
    pub fn couplings(&self, weight: &dyn Fn(u64, u64) -> f64) -> SplitResult<Vec<Coupling>> {
        if weights_sha256(self.dst_count, self.src_count, self.weights.dtype, weight) != self.weights.sha256 {
            return Err(SplitError::bad_input("block weights", "the weights given are not the block's: their SHA-256 differs"));
        }
        let mut out = Vec::with_capacity(self.edges() as usize);
        for c in 0..self.src_count {
            for r in 0..self.dst_count {
                let s = Rational::from_f64_abs(weight(r, c)).ok_or_else(|| SplitError::bad_input(format!("block weight[{r}][{c}]"), "the weight is not an exact rational of 128 bits"))?;
                out.push(Coupling::new(self.src_first + c, self.dst_first + r, s, self.timescale_s.clone(), self.kind, self.bytes));
            }
        }
        Ok(out)
    }

    /// What crosses a cut of the block, for an assignment `part(unit)`: for every ordered pair of parts
    /// `(from, to)`, the number of distinct sending units of `from` that some receiving unit of `to` reads. Since
    /// every receiving unit reads every sending unit, that is the number of sending units in `from` whenever `to`
    /// holds a receiving unit. The bytes of that direction are the count times [`Block::bytes`]. The result is
    /// sorted by `(from, to)`.
    pub fn cut(&self, part: &dyn Fn(UnitId) -> usize) -> Vec<((usize, usize), u64)> {
        let mut senders: alloc::collections::BTreeMap<usize, u64> = alloc::collections::BTreeMap::new();
        for u in self.src_first..self.src_first + self.src_count {
            *senders.entry(part(u)).or_insert(0) += 1;
        }
        let mut receivers: Vec<usize> = (self.dst_first..self.dst_first + self.dst_count).map(part).collect();
        receivers.sort_unstable();
        receivers.dedup();
        let mut out = Vec::new();
        for (&from, &count) in &senders {
            for &to in &receivers {
                if from != to {
                    out.push(((from, to), count));
                }
            }
        }
        out
    }
}

/// The blocks of a dense network, one per layer: layer `l`'s rows (units `offset[l + 1]..`) read all units of the
/// layer below. Units are numbered as [`crate::build::mlp`] numbers them. A value sent is one value of the
/// network's format; the couplings carry information and have no time scale.
#[cfg(feature = "std")]
pub fn dense_blocks(net: &Network) -> SplitResult<Vec<Block>> {
    net.check()?;
    let off = crate::build::mlp_offsets(&net.widths());
    let dtype = if net.weights_f32 { Format::F32 } else { Format::F64 };
    let mut out = Vec::with_capacity(net.layers.len());
    for (l, ly) in net.layers.iter().enumerate() {
        out.push(Block::new(
            off[l] as u64,
            ly.n_in as u64,
            off[l + 1] as u64,
            ly.n_out as u64,
            Kind::Info,
            net.arithmetic.format.bytes(),
            Timescale::Inf,
            dtype,
            &|r, c| ly.w[r as usize * ly.n_in + c as usize],
        )?);
    }
    Ok(out)
}

/// The coupling graph of a dense network with its couplings as blocks: the fields and units of
/// [`crate::entries::dense_network_with`] (a row's memory counted in the model's weight type) and one block per
/// layer from [`dense_blocks`], no single coupling. Split it with
/// [`crate::plan::partition_graph_with_weights`] and `&|block, row, col| net.weight(block, row as usize, col as
/// usize)`. Its hash contains the weights' SHA-256 and differs from the hash of the same network's graph
/// written edge by edge.
#[cfg(feature = "std")]
pub fn dense_graph(net: &Network, rate_hz: Rational) -> SplitResult<crate::coupling::CouplingGraph> {
    let blocks = dense_blocks(net)?;
    // the entry's fields and units, without its couplings
    let mut options = crate::entries::DenseOptions::new(rate_hz);
    options.weight_bytes = net.bytes_per_weight();
    options.prune_zero_weights = true;
    let units_only = crate::entries::dense_network_with(&net.widths(), &|_, _, _| 0.0, &options)?;
    Ok(crate::coupling::CouplingGraph::with_blocks(units_only.fields().to_vec(), units_only.units().to_vec(), Vec::new(), blocks)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::{Arithmetic, DenseLayer};
    use crate::error::ErrorCode;
    use std::vec;

    fn numbers(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                f64::from((((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32)
            })
            .collect()
    }

    fn network(widths: &[usize], seed: u64) -> Network {
        let layers = (1..widths.len())
            .map(|l| DenseLayer { n_in: widths[l - 1], n_out: widths[l], act: 0, w: numbers(seed + l as u64, widths[l - 1] * widths[l]), bias: numbers(seed + 50 + l as u64, widths[l]) })
            .collect();
        Network { layers, weights_f32: true, clip: None, arithmetic: Arithmetic::of(Format::F32) }
    }

    #[test]
    fn a_block_stands_for_every_coupling_between_its_ranges() {
        let mut net = network(&[3, 4, 2], 1);
        net.layers[0].w[5] = 0.0; // a zero weight is still an edge of the block
        let blocks = dense_blocks(&net).unwrap();
        assert_eq!(blocks.len(), 2);
        let b = &blocks[0];
        assert_eq!((b.src_first, b.src_count, b.dst_first, b.dst_count, b.bytes, b.edges()), (0, 3, 3, 4, 4, 12));
        assert_eq!((blocks[1].src_first, blocks[1].dst_first, blocks[1].weights.shape), (3, 7, [2, 4]));
        // the row sums are the exact sums of the magnitudes
        let ly = &net.layers[0];
        for r in 0..4 {
            let mut sum = Rational::ZERO;
            for c in 0..3 {
                sum = sum.checked_add(Rational::from_f64_abs(ly.w[r * 3 + c]).unwrap()).unwrap();
            }
            assert_eq!(b.row_abs_sum[r], sum);
        }
        // written out: 12 couplings in (src, dst) order with the weights' magnitudes, the same as the graph built edge by edge
        let weight = |r: u64, c: u64| ly.w[r as usize * 3 + c as usize];
        let edges = b.couplings(&weight).unwrap();
        assert_eq!(edges.len(), 12);
        assert!(edges.windows(2).all(|w| (w[0].src, w[0].dst) < (w[1].src, w[1].dst)));
        let zero = edges.iter().find(|e| (e.src, e.dst) == (2, 4)).unwrap();
        assert!(zero.strength().is_zero());
        assert_eq!(edges[0].strength(), Rational::from_f64_abs(ly.w[0]).unwrap());
        assert_eq!((edges[0].bytes, edges[0].kind), (4, Kind::Info));
        // other weights are refused: the block is tied to its weights by their hash
        assert_eq!(b.couplings(&|r, c| weight(r, c) + 1.0).unwrap_err().code, ErrorCode::BadInput);
    }

    #[test]
    fn the_canonical_text_follows_the_weights_and_not_their_location() {
        let net = network(&[3, 4, 2], 1);
        let b = dense_blocks(&net).unwrap().remove(0);
        let text = b.canonical();
        assert!(text.starts_with("{\"src\":[0,3],\"dst\":[3,4],\"kind\":\"info\",\"bytes\":4,\"timescale_s\":\"inf\",\"weights\":{\"shape\":[4,3],\"dtype\":\"f32\",\"sha256\":\""), "{text}");
        assert_eq!(b.weights.sha256.len(), 64);
        // the hash is that of the 32-bit values row by row
        let raw: Vec<u8> = net.layers[0].w.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        assert_eq!(b.weights.sha256, crate::sha256::sha256_hex(&raw));
        // where the weights are stored does not change the text
        let mut moved = b.clone();
        moved.weights.file = "model.onnx".to_string();
        moved.weights.offset = 4096;
        assert_eq!(moved.canonical(), text);
        // one weight changed: another hash, another text
        let mut other = net.clone();
        other.layers[0].w[0] = f64::from(0.5f32);
        assert_ne!(dense_blocks(&other).unwrap()[0].canonical(), text);
        // the same weights counted as 64-bit values hash differently
        let mut wide = net.clone();
        wide.weights_f32 = false;
        assert_ne!(dense_blocks(&wide).unwrap()[0].weights.sha256, b.weights.sha256);
    }

    #[test]
    fn a_cut_counts_distinct_sending_units() {
        let net = network(&[3, 4, 2], 1);
        let b = dense_blocks(&net).unwrap().remove(0);
        // inputs 0, 1 and rows 3, 4 on part 0; input 2 and rows 5, 6 on part 1
        let part = |u: UnitId| usize::from(u == 2 || u >= 5);
        assert_eq!(b.cut(&part), vec![((0, 1), 2), ((1, 0), 1)]);
        // the same from the block written out edge by edge: distinct sources per direction
        let ly = &net.layers[0];
        let edges = b.couplings(&|r, c| ly.w[r as usize * 3 + c as usize]).unwrap();
        let mut seen: std::collections::BTreeSet<(usize, usize, u64)> = Default::default();
        for e in &edges {
            if part(e.src) != part(e.dst) {
                seen.insert((part(e.src), part(e.dst), e.src));
            }
        }
        assert_eq!(seen.iter().filter(|x| (x.0, x.1) == (0, 1)).count(), 2);
        assert_eq!(seen.iter().filter(|x| (x.0, x.1) == (1, 0)).count(), 1);
        // everything on one part: nothing crosses
        assert!(b.cut(&|_| 0).is_empty());
    }

    /// The dense network's units and fields without any single coupling, for a graph that holds its edges as blocks.
    fn units_of(net: &Network) -> (Vec<crate::coupling::Field>, Vec<crate::coupling::Unit>) {
        let rate = Rational::new(10, 1).unwrap();
        let g = crate::entries::dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), rate).unwrap();
        (g.fields().to_vec(), g.units().to_vec())
    }

    #[test]
    fn a_graph_holds_blocks_and_its_file_and_hash_carry_them() {
        use crate::coupling::CouplingGraph;
        let net = network(&[3, 4, 2], 1);
        let (fields, units) = units_of(&net);
        let mut blocks = dense_blocks(&net).unwrap();
        blocks[0].weights.file = "model.onnx".to_string();
        blocks[0].weights.offset = 128;
        // given in any order, kept sorted by the receiving range
        let g = CouplingGraph::with_blocks(fields.clone(), units.clone(), vec![], vec![blocks[1].clone(), blocks[0].clone()]).unwrap();
        assert_eq!(g.blocks(), &blocks[..]);
        assert!(g.couplings().is_empty());
        // the file: writing what was read gives the same bytes, and the location is in it
        let text = crate::dcg::to_text(&g);
        assert!(text.contains("\"blocks\":[\n{\"src\":[0,3],\"dst\":[3,4]") && text.contains("\"file\":\"model.onnx\",\"offset\":128,"), "{text}");
        let back = crate::dcg::from_text(&text).unwrap();
        assert_eq!(back, g);
        assert_eq!(crate::dcg::to_text(&back), text);
        // the hash: not the location, but the weights
        let mut moved = blocks.clone();
        moved[0].weights.file = "elsewhere/weights.bin".to_string();
        moved[0].weights.offset = 0;
        let g_moved = CouplingGraph::with_blocks(fields.clone(), units.clone(), vec![], moved).unwrap();
        assert_eq!(crate::dcg::sha256_hex(&g_moved), crate::dcg::sha256_hex(&g));
        let mut other = net.clone();
        other.layers[1].w[0] = f64::from(0.25f32);
        let g_other = CouplingGraph::with_blocks(fields.clone(), units.clone(), vec![], dense_blocks(&other).unwrap()).unwrap();
        assert_ne!(crate::dcg::sha256_hex(&g_other), crate::dcg::sha256_hex(&g));
        // a graph without blocks is written as it always was: no "blocks" key
        let plain = crate::entries::dense_network(&net.widths(), &|l, i, j| net.weight(l, i, j), Rational::new(10, 1).unwrap()).unwrap();
        assert!(plain.blocks().is_empty() && !crate::dcg::to_text(&plain).contains("blocks"));
        assert_ne!(crate::dcg::sha256_hex(&plain), crate::dcg::sha256_hex(&g));
    }

    #[test]
    fn the_dense_graph_with_blocks_has_the_units_of_the_edge_graph() {
        let net = network(&[3, 4, 2], 1);
        let rate = Rational::new(10, 1).unwrap();
        let g = dense_graph(&net, rate).unwrap();
        let by_edge = crate::entries::dense_network_sized(&net.widths(), &|l, i, j| net.weight(l, i, j), rate, 4).unwrap();
        assert_eq!((g.units(), g.fields()), (by_edge.units(), by_edge.fields()));
        assert!(g.couplings().is_empty());
        assert_eq!(g.blocks().iter().map(|b| b.edges()).sum::<u128>(), by_edge.couplings().len() as u128);
        // the same pairs, written out
        let mut pairs: Vec<(u64, u64)> = Vec::new();
        for (k, b) in g.blocks().iter().enumerate() {
            pairs.extend(b.couplings(&|r, c| net.weight(k, r as usize, c as usize)).unwrap().iter().map(|c| (c.src, c.dst)));
        }
        pairs.sort_unstable();
        assert_eq!(pairs, by_edge.couplings().iter().map(|c| (c.src, c.dst)).collect::<Vec<_>>());
    }

    #[test]
    fn a_graph_refuses_blocks_that_do_not_fit_it() {
        use crate::coupling::{Coupling, CouplingGraph};
        let net = network(&[3, 4, 2], 1);
        let (fields, units) = units_of(&net);
        let blocks = dense_blocks(&net).unwrap();
        let make = |couplings: Vec<Coupling>, blocks: Vec<Block>| CouplingGraph::with_blocks(fields.clone(), units.clone(), couplings, blocks);
        // a single coupling that repeats a pair of a block
        let twice = Coupling::new(0, 3, Rational::ONE, Timescale::Inf, Kind::Info, 4);
        assert!(make(vec![twice], blocks.clone()).is_err());
        // a single coupling elsewhere is fine
        let extra = Coupling::new(0, 8, Rational::ONE, Timescale::Inf, Kind::Info, 4);
        assert_eq!(make(vec![extra], blocks.clone()).unwrap().couplings().len(), 1);
        // the same block twice, a range outside the units, a wrong number of row sums
        assert!(make(vec![], vec![blocks[0].clone(), blocks[0].clone()]).is_err());
        let mut outside = blocks[1].clone();
        outside.dst_first = 100;
        assert!(make(vec![], vec![outside]).is_err());
        let mut short = blocks[0].clone();
        short.row_abs_sum.pop();
        assert!(make(vec![], vec![short]).is_err());
        // a file with a malformed block is bad input with the place
        let g = make(vec![], blocks).unwrap();
        let text = crate::dcg::to_text(&g).replace("\"dtype\":\"f32\"", "\"dtype\":\"f16\"");
        let e = crate::dcg::from_text(&text).unwrap_err();
        assert!(e.place.starts_with("blocks[0]"), "{}", e.place);
    }

    #[test]
    fn what_is_not_a_block_stops() {
        let w = |_: u64, _: u64| 1.0;
        assert_eq!(Block::new(0, 0, 3, 4, Kind::Info, 8, Timescale::Inf, Format::F64, &w).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(Block::new(0, 4, 3, 4, Kind::Info, 8, Timescale::Inf, Format::F64, &w).unwrap_err().code, ErrorCode::BadInput);
        assert_eq!(Block::new(0, 3, 3, 4, Kind::Info, 8, Timescale::Inf, Format::F64, &|_, _| f64::NAN).unwrap_err().code, ErrorCode::BadInput);
    }
}

/// The graph with every block written out as single couplings, `weight(block, row, column)` being the weight
/// from the block's sending unit `column` to its receiving unit `row` (checked against the block's SHA-256).
/// A graph without blocks comes back as it is. The result has another hash than the graph with blocks: it is
/// for the matcher and the run, not for the record.
pub fn expand(graph: &crate::coupling::CouplingGraph, weight: &dyn Fn(usize, u64, u64) -> f64) -> SplitResult<crate::coupling::CouplingGraph> {
    if graph.blocks().is_empty() {
        return Ok(graph.clone());
    }
    let mut couplings = graph.couplings().to_vec();
    for (k, block) in graph.blocks().iter().enumerate() {
        couplings.extend(block.couplings(&|row, column| weight(k, row, column))?);
    }
    Ok(crate::coupling::CouplingGraph::new(graph.fields().to_vec(), graph.units().to_vec(), couplings)?)
}
