//! What a device holds of the values of a model of operators in a run of inference (issue #561): the graph says for
//! every unit from which node to which its values are held, a split run measures it, and a plan's memory is not less
//! than what the run held.
//!
//! The models are built in the tests.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::coupling::{CouplingGraph, Held, Rational};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::matching::Settings;
use dyne_split::opcoupling::{coupling_graph, Grain, Options};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::infer_split;
use dyne_split::plan::{partition_graph, PlanOptions, Provenance};

fn options(grain: Grain) -> Options {
    Options { grain, ..Options::new(Rational::ONE) }
}

/// The most bytes of `rows` at one position.
fn most(rows: &[Held]) -> u64 {
    rows.iter().map(|at| rows.iter().filter(|h| h.first <= at.first && at.first <= h.last).map(|h| h.bytes).sum()).max().unwrap_or(0)
}

/// The rows a part holds: those of its units, and what other parts' units send it, over the sender's whole span.
fn rows_of(g: &CouplingGraph, part_of_unit: &[usize], parts: usize) -> Vec<Vec<Held>> {
    let mut out = vec![Vec::new(); parts];
    g.held().iter().for_each(|h| out[part_of_unit[h.unit as usize]].push(*h));
    for u in 0..g.units().len() as u64 {
        let own: Vec<&Held> = g.held().iter().filter(|h| h.unit == u).collect();
        let (Some(first), Some(last)) = (own.iter().map(|h| h.first).min(), own.iter().map(|h| h.last).max()) else { continue };
        let entries: Vec<_> = g.sends().iter().filter(|s| s.src == u).collect();
        for p in (0..parts).filter(|&p| p != part_of_unit[u as usize]) {
            let there = |r: u64| part_of_unit[r as usize] == p;
            let bytes: u64 = if entries.is_empty() {
                g.couplings().iter().filter(|c| c.src == u && there(c.dst)).map(|c| c.bytes).max().unwrap_or(0)
            } else {
                entries.iter().filter(|s| s.readers.iter().any(|&(a, b)| (a..=b).any(there))).map(|s| s.bytes).sum()
            };
            out[p].push(Held { unit: u, bytes, first, last });
        }
    }
    out
}

fn chain() -> Vec<u8> {
    // four products in a row, each result read by the next only, and the first input read again at the end
    let nodes = [node("MatMul", &["x", "a"], "h1", &[]), node("Relu", &["h1"], "r1", &[]), node("MatMul", &["r1", "b"], "h2", &[]), node("MatMul", &["h2", "c"], "h3", &[]), node("Add", &["h3", "x"], "y", &[])];
    let w = |name: &str, seed| tensor(name, &[4, 4], &numbers(seed, 16), false);
    model(&nodes, &[w("a", 1), w("b", 2), w("c", 3)], &[3, 4], false)
}

#[test]
fn a_value_is_held_from_its_node_to_its_last_reader() {
    let g = OpGraph::from_onnx(&chain(), &[]).unwrap();
    let c = coupling_graph(&g, &options(Grain::Along { axis: 0 })).unwrap();
    // units: 3 rows of the input, then of h1 (with r1), h2 and h3 (with y); 16 bytes a value and row. Positions: the input
    // 0, h1 1, r1 2, h2 3, h3 4, y 5
    let of = |u: u64| c.graph.held().iter().filter(|h| h.unit == u).map(|h| (h.bytes, h.first, h.last)).collect::<Vec<_>>();
    assert_eq!((of(0), of(3), of(6), of(9)), (vec![(16, 0, 5)], vec![(16, 1, 2), (16, 2, 3)], vec![(16, 3, 4)], vec![(16, 4, 5), (16, 5, 5)]));
    assert!(c.graph.units().iter().all(|u| u.memory == 0));
    // one device: the most is at the last node, the input, h3 and y; the weights besides
    assert_eq!(c.part_memory(&vec![0; c.graph.units().len()], 1), [3 * 48 + 3 * 64]);
    let run = infer_split(&g, &vec![0; g.points()], &[input(&[3, 4], 1, false)]).unwrap();
    assert_eq!(run.most_held_bytes, [3 * 48]);
    // a training step holds a value until its last use in the backward pass, where node k of 5 is computed at 10 - k: a
    // product reads its left side (its right one is a weight), a Relu its operand, a sum nothing, and the loss, at 6, the
    // output. The error terms: from the last reader's backward computation to the value's own
    let t = coupling_graph(&g, &Options { train: true, ..options(Grain::Along { axis: 0 }) }).unwrap();
    let of = |u: u64| t.graph.held().iter().filter(|h| h.unit == u).map(|h| (h.first, h.last)).collect::<Vec<_>>();
    assert_eq!((of(0), of(3), of(6), of(9)), (vec![(0, 10)], vec![(1, 9), (2, 8), (8, 9), (9, 10)], vec![(3, 7), (7, 8)], vec![(4, 5), (5, 6), (6, 6), (6, 7)]));
    assert!(t.graph.held().iter().all(|h| h.bytes == 16) && t.graph.units().iter().all(|u| u.memory == 0));
}

#[test]
fn a_split_run_holds_no_more_than_the_graph_says() {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let pads = ints_attr("pads", &[1, 1, 1, 1]);
    let image = model(
        &[
            node("Conv", &["x", "w0"], "c", &[pads.clone()]),
            node("Relu", &["c"], "r", &[]),
            node("MaxPool", &["r"], "p", &[ints_attr("kernel_shape", &[2, 2])]),
            node("Conv", &["p", "w1"], "a", &[pads.clone()]),
            node("Add", &["a", "p"], "s", &[]),
            node("GlobalAveragePool", &["s"], "y", &[]),
        ],
        &[w("w0", &[3, 2, 3, 3], 1), w("w1", &[3, 3, 3, 3], 2)],
        &[1, 2, 6, 5],
        false,
    );
    let mut below = 0;
    for (name, bytes) in [("chain", chain()), ("image", image), ("encoder", encoder(4, false, true)), ("graph network", graph_network(true))] {
        let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
        let inputs: Vec<_> = g.inputs.iter().enumerate().map(|(k, &v)| input(&g.values[v].dims, 90 + k as u64, g.format.bytes() == 8)).collect();
        for grain in [Grain::Element, Grain::Along { axis: 0 }, Grain::Along { axis: 1 }, Grain::Along { axis: 2 }] {
            let c = coupling_graph(&g, &options(grain)).unwrap();
            let n = c.graph.units().len();
            // one device: exactly
            let one = infer_split(&g, &vec![0; g.points()], &inputs).unwrap();
            assert_eq!(one.most_held_bytes, [most(c.graph.held())], "{name}, {grain:?}");
            for parts in [2usize, 3, 5] {
                for shift in 0..3 {
                    let of_unit: Vec<usize> = (0..n).map(|u| if shift == 0 { u * parts / n } else { (u * 7 + u / 3 * shift) % parts }).collect();
                    let run = infer_split(&g, &c.device_of_point(&of_unit).unwrap(), &inputs).unwrap();
                    for (p, rows) in rows_of(&c.graph, &of_unit, parts).iter().enumerate().take(run.devices) {
                        assert!(run.most_held_bytes[p] <= most(rows), "{name}, {grain:?}, part {p} of {parts}: {} held, {} said", run.most_held_bytes[p], most(rows));
                        below += u32::from(most(rows) < rows.iter().map(|h| h.bytes).sum());
                    }
                }
            }
            // the plan's memory of a part: the weights it reads and what it holds at one time
            let split = partition_graph(&c.graph, &DeviceMapInput::from_nodes(3).unwrap(), &Settings::default(), &Provenance::default(), &PlanOptions::default());
            let Ok(split) = split else { continue };
            let run = infer_split(&g, &c.device_of_point(&split.matching.part).unwrap(), &inputs).unwrap();
            for part in split.plan.parts.iter().filter(|p| (p.id as usize) < run.devices) {
                let held = run.most_held_bytes[part.id as usize];
                assert!(held <= part.memory_bytes, "{name}, {grain:?}, part {}: {held} held, {} planned", part.id, part.memory_bytes);
            }
        }
    }
    assert!(below > 20, "values are given back in time: {below}");
}
