//! The bytes one device sends another, counted from the coupling graph of a model of operators, against the bytes
//! a split run sends (issue #561): exact for every assignment, also when a unit holds several values that different
//! units read ([`dyne_split::opcoupling::OpCoupling::sends`]).
//!
//! The models are built in the tests.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::coupling::Rational;
use dyne_split::opcoupling::{coupling_graph, coupling_graph_with_blocks, Grain, OpCoupling, Options, UnitSends};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{infer_split, sgd_step_split, sgd_step_split_in};
use dyne_split::optrain::training_coupling;
use dyne_split::train::{Optimizer, TrainGuarantee};
use std::collections::BTreeMap;

/// The bytes between devices for an assignment of units, counted from the graph: a listed unit by its entries,
/// any other by its largest coupling into the device. `listed`: whether to use the entries at all.
fn count(c: &OpCoupling, device: &[usize], devices: usize, listed: bool) -> Vec<u64> {
    let mut out = vec![0u64; devices * devices];
    let entries: Vec<&UnitSends> = c.sends.iter().filter(|_| listed).collect();
    let is_listed = |u: u64| entries.binary_search_by(|e| e.src.cmp(&u)).is_ok();
    for s in &entries {
        let from = device[s.src as usize];
        for to in (0..devices).filter(|&to| to != from && s.readers.iter().any(|&r| device[r as usize] == to)) {
            out[from * devices + to] += s.bytes;
        }
    }
    let mut largest: BTreeMap<(u64, usize), u64> = BTreeMap::new();
    let mut edge = |src: u64, dst: u64, bytes: u64| {
        let to = device[dst as usize];
        if to != device[src as usize] && !is_listed(src) {
            let l = largest.entry((src, to)).or_insert(0);
            *l = (*l).max(bytes);
        }
    };
    c.graph.couplings().iter().for_each(|e| edge(e.src, e.dst, e.bytes));
    for b in c.graph.blocks() {
        for src in b.src_first..b.src_first + b.src_count {
            (b.dst_first..b.dst_first + b.dst_count).filter(|&dst| b.covers(src, dst)).for_each(|dst| edge(src, dst, b.bytes));
        }
    }
    for ((src, to), bytes) in largest {
        out[device[src as usize] * devices + to] += bytes;
    }
    out
}

/// Runs of consecutive units, units dealt out in turn, and three assignments without any order.
fn assignments(units: usize, devices: usize) -> Vec<Vec<usize>> {
    let mixed = |seed: u64| numbers(seed, units).iter().map(|x| ((x + 1.0) * 0.5 * devices as f64) as usize % devices).collect::<Vec<_>>();
    vec![(0..units).map(|u| u * devices / units).collect(), (0..units).map(|u| u % devices).collect(), mixed(71), mixed(72), mixed(73)]
}

/// Checks the count against the run; returns whether the count WITHOUT the entries was wrong somewhere.
fn check(name: &str, g: &OpGraph, c: &OpCoupling) -> bool {
    let inputs: Vec<_> = g.inputs.iter().enumerate().map(|(k, &v)| input(&g.values[v].dims, 90 + k as u64, g.format.bytes() == 8)).collect();
    let mut wrong_without = false;
    for devices in [2usize, 3, 5] {
        for (k, of_unit) in assignments(c.graph.len(), devices).into_iter().enumerate() {
            let run = infer_split(g, &c.device_of_point(&of_unit).unwrap(), &inputs).unwrap();
            let mut sent = vec![0u64; devices * devices];
            for a in 0..run.devices {
                for b in 0..run.devices {
                    sent[a * devices + b] = run.bytes[a * run.devices + b];
                }
            }
            assert_eq!(count(c, &of_unit, devices, true), sent, "{name}: {devices} devices, assignment {k}");
            wrong_without |= count(c, &of_unit, devices, false) != sent;
        }
    }
    wrong_without
}

fn grains() -> Vec<Grain> {
    let mut v = vec![Grain::Element];
    v.extend((0..3).map(|axis| Grain::Along { axis }));
    v
}

fn options(grain: Grain) -> Options {
    Options { grain, ..Options::new(Rational::ONE) }
}

#[test]
fn models_whose_units_hold_several_values_are_counted_exactly_at_every_grain() {
    let models = [("encoder", encoder(4, false, true)), ("encoder, 64-bit", encoder(3, true, false)), ("graph network", graph_network(false))];
    let mut needed = 0;
    for (name, bytes) in &models {
        let g = OpGraph::from_onnx(bytes, &[]).unwrap();
        for grain in grains() {
            let c = coupling_graph(&g, &options(grain)).unwrap();
            let wrong_without = check(&format!("{name}, {grain:?}"), &g, &c);
            // an empty list means that the couplings alone are always enough
            assert!(!wrong_without || !c.sends.is_empty(), "{name}, {grain:?}");
            needed += usize::from(wrong_without);
        }
    }
    assert!(needed >= 4, "the entries are needed: {needed}");
}

#[test]
fn a_convolutional_network_lists_nothing_unless_two_values_of_a_unit_are_read() {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let pad = ints_attr("pads", &[1, 1, 1, 1]);
    // the second convolution reads the Relu; `shortcut`: the third reads what comes before the Relu
    let network = |shortcut: bool| {
        let nodes = [
            node("Conv", &["x", "w0"], "c", &[pad.clone()]),
            node("Relu", &["c"], "r", &[]),
            node("Conv", &["r", "w1"], "a", &[pad.clone()]),
            node("Conv", &[if shortcut { "c" } else { "r" }, "w2"], "b", &[]),
            node("Add", &["a", "b"], "s", &[]),
            node("GlobalAveragePool", &["s"], "y", &[]),
        ];
        let constants = [w("w0", &[3, 2, 3, 3], 1), w("w1", &[2, 3, 3, 3], 2), w("w2", &[2, 3, 1, 1], 3)];
        OpGraph::from_onnx(&model(&nodes, &constants, &[1, 2, 5, 4], false), &[]).unwrap()
    };
    for shortcut in [false, true] {
        let g = network(shortcut);
        for grain in [Grain::Element, Grain::Along { axis: 2 }] {
            let c = coupling_graph(&g, &options(grain)).unwrap();
            assert_eq!(check("convolutions", &g, &c), shortcut);
            assert_eq!(c.sends.is_empty(), !shortcut);
        }
        // the form with blocks lists the same entries, the readers inside a block included
        let edges = coupling_graph(&g, &options(Grain::Element)).unwrap();
        let blocks = coupling_graph_with_blocks(&g, &options(Grain::Element)).unwrap();
        assert_eq!(blocks.graph.blocks().len(), 3);
        assert_eq!(blocks.sends, edges.sends);
        check("convolutions as blocks", &g, &blocks);
    }
}

#[test]
fn the_graph_carries_the_list_in_its_text_and_in_training() {
    let g = OpGraph::from_onnx(&encoder(4, false, true), &[]).unwrap();
    let c = coupling_graph(&g, &options(Grain::Along { axis: 1 })).unwrap();
    assert!(!c.sends.is_empty());
    assert_eq!(c.graph.sends().len(), c.sends.len());
    assert_eq!(c.graph.sends().iter().map(|s| s.bytes).sum::<u64>(), c.sends.iter().map(|s| s.bytes).sum::<u64>());
    assert_eq!(dyne_split::dcg::from_text(&dyne_split::dcg::to_text(&c.graph)).unwrap(), c.graph);
    let t = dyne_split::optrain::training_coupling(&g, &options(Grain::Along { axis: 1 }), dyne_split::train::Optimizer::Sgd).unwrap();
    // training sends the same values forward, and more (tests/train_traffic.rs)
    for f in c.graph.sends() {
        assert!(t.graph.sends().iter().any(|s| s.src == f.src && s.readers == f.readers && s.bytes >= f.bytes), "{f:?}");
    }
}

/// [`count`] from what the graph itself carries.
fn count_graph(g: &dyne_split::coupling::CouplingGraph, device: &[usize], devices: usize) -> Vec<u64> {
    let mut out = vec![0u64; devices * devices];
    let mut largest: BTreeMap<(u64, usize), u64> = BTreeMap::new();
    for s in g.sends() {
        let from = device[s.src as usize];
        for to in (0..devices).filter(|&to| to != from && (0..device.len()).any(|u| device[u] == to && s.read_by(u as u64))) {
            out[from * devices + to] += s.bytes - s.returned;
            out[to * devices + from] += s.returned;
        }
    }
    for e in g.couplings().iter().filter(|e| !g.sends().iter().any(|s| s.src == e.src)) {
        let (from, to) = (device[e.src as usize], device[e.dst as usize]);
        if from != to {
            let l = largest.entry((e.src, to)).or_insert(0);
            *l = (*l).max(e.bytes);
        }
    }
    for ((src, to), bytes) in largest {
        out[device[src as usize] * devices + to] += bytes;
    }
    out
}

/// The training graph against a split training step: the bytes from every device to every other one, values,
/// gradient terms and updated parameters together, for every assignment.
#[test]
fn a_training_graph_states_the_bytes_of_the_step() {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let of = |nodes: &[Vec<u8>], constants: &[Vec<u8>], x: &[usize]| model(nodes, constants, x, false);
    let pad = ints_attr("pads", &[1, 1, 1, 1]);
    let convolutions = of(
        &[
            node("Conv", &["x", "w0", "b0"], "c", &[pad.clone()]),
            node("Relu", &["c"], "r", &[]),
            node("AveragePool", &["r"], "p", &[ints_attr("kernel_shape", &[2, 2])]),
            node("Conv", &["p", "w1"], "a", &[pad.clone(), int_attr("group", 2)]),
            node("GlobalAveragePool", &["a"], "g", &[]),
            node("Flatten", &["g"], "f", &[]),
            node("Gemm", &["f", "d", "e"], "y", &[int_attr("transB", 1)]),
        ],
        &[w("w0", &[4, 2, 3, 3], 1), w("b0", &[4], 2), w("w1", &[4, 2, 3, 3], 3), w("d", &[2, 4], 4), w("e", &[2], 5)],
        &[2, 2, 5, 4],
    );
    // one weight used by two products, a scale used by every element, positions made from a weight alone
    let tied = of(
        &[
            node("Mul", &["p", "s"], "q", &[]),
            node("Add", &["x", "q"], "h", &[]),
            node("MatMul", &["h", "w"], "a", &[]),
            node("Tanh", &["a"], "t", &[]),
            node("Mul", &["t", "s"], "u", &[]),
            node("MatMul", &["u", "w"], "b", &[]),
            node("Softmax", &["b"], "y", &[]),
        ],
        &[w("p", &[4, 3], 1), w("s", &[1], 2), w("w", &[3, 3], 3)],
        &[2, 4, 3],
    );
    // a value that a comparison reads too, which gives it no terms
    let compared = of(
        &[
            node("MatMul", &["x", "w"], "h", &[]),
            node("MatMul", &["x", "v"], "k", &[]),
            node("Greater", &["h", "k"], "c", &[]),
            node("Cast", &["c"], "f", &[int_attr("to", 1)]),
            node("Mul", &["f", "h"], "m", &[]),
            node("MatMul", &["k", "w"], "n", &[]),
            node("Mul", &["h", "k"], "p", &[]),
            node("Add", &["m", "n"], "q", &[]),
            node("Add", &["q", "p"], "y", &[]),
        ],
        &[w("w", &[3, 3], 1), w("v", &[3, 3], 2)],
        &[2, 4, 3],
    );
    let models = [("comparison", compared), ("convolutions", convolutions), ("tied weights", tied), ("encoder", encoder(4, false, true)), ("encoder, 64-bit", encoder(3, true, false)), ("graph network", graph_network(false))];
    for (name, bytes) in &models {
        let g = OpGraph::from_onnx(bytes, &[]).unwrap();
        let wide = g.format.bytes() == 8;
        let inputs: Vec<_> = g.inputs.iter().enumerate().map(|(k, &v)| input(&g.values[v].dims, 90 + k as u64, wide)).collect();
        let targets: Vec<_> = g.outputs.iter().enumerate().map(|(k, &v)| input(&g.values[v].dims, 95 + k as u64, wide)).collect();
        for grain in grains() {
            let c = training_coupling(&g, &options(grain), Optimizer::Sgd).unwrap();
            for devices in [2usize, 3, 5] {
                for (k, of_unit) in assignments(c.graph.len(), devices).into_iter().enumerate() {
                    let step = sgd_step_split(&g, &c.device_of_point(&of_unit).unwrap(), &inputs, &targets, 0.1).unwrap();
                    let mut sent = vec![0u64; devices * devices];
                    for a in 0..step.devices {
                        for b in 0..step.devices {
                            let at = a * step.devices + b;
                            sent[a * devices + b] = step.forward_bytes[at] + step.backward_bytes[at] + step.update_bytes[at];
                        }
                    }
                    assert_eq!(count_graph(&c.graph, &of_unit, devices), sent, "{name}, {grain:?}: {devices} devices, assignment {k}");
                }
            }
            // sums of terms instead of terms: what every two devices exchange, forward and back
            let c = training_coupling(&g, &Options { guarantee: TrainGuarantee::Deterministic, ..options(grain) }, Optimizer::Sgd).unwrap();
            for devices in [2usize, 3, 5] {
                for (k, of_unit) in assignments(c.graph.len(), devices).into_iter().enumerate() {
                    let step = sgd_step_split_in(&g, &c.device_of_point(&of_unit).unwrap(), &inputs, &targets, 0.1, 0, TrainGuarantee::Deterministic).unwrap();
                    let both = |bytes: &[u64], a: usize, b: usize| if b < step.devices { bytes[a * step.devices + b] + bytes[b * step.devices + a] } else { 0 };
                    let mut sent = Vec::new();
                    for a in 0..devices {
                        for b in a + 1..devices {
                            let (forward, back) = (both(&step.forward_bytes, a, b) + both(&step.update_bytes, a, b), both(&step.backward_bytes, a, b));
                            if forward + back > 0 {
                                sent.push((a, b, forward, back));
                            }
                        }
                    }
                    assert_eq!(dyne_split::train_traffic::both_directions(&c, &of_unit, devices), sent, "{name}, {grain:?}: {devices} devices, assignment {k}, sums");
                    let mut one_way = vec![0u64; devices * devices];
                    for (at, bytes) in one_way.iter_mut().enumerate().filter(|x| x.0 / devices < step.devices && x.0 % devices < step.devices) {
                        let at = at / devices * step.devices + at % devices;
                        *bytes = step.forward_bytes[at] + step.backward_bytes[at] + step.update_bytes[at];
                    }
                    assert_eq!(count_graph(&c.graph, &of_unit, devices), one_way, "{name}, {grain:?}: {devices} devices, assignment {k}, sums in the graph");
                }
            }
        }
    }
}

/// Which rows of a table are looked up is known only in the run: the graph states the most a training step can send for the
/// table, which is what is sent when every row is looked up once more by the parts that follow.
#[test]
fn a_trained_table_that_is_looked_up_is_counted_with_the_most_it_can_send() {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let nodes = [node("Gather", &["table", "ids"], "e", &[]), node("MatMul", &["e", "w"], "h", &[]), node("Gather", &["table", "more"], "f", &[]), node("Add", &["h", "f"], "y", &[])];
    let bytes = model_typed(&nodes, &[w("table", &[7, 4], 1), w("w", &[4, 4], 2)], &[("ids", 7, &[1, 6]), ("more", 7, &[1, 6])], &["y"], false, 17);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let ids = |v: [i64; 6]| dyne_split::onnx_run::Tensor::new(dyne_split::onnx_run::Dtype::I64, vec![1, 6], v.map(|x| x as f64).to_vec()).unwrap();
    let target = [input(&[1, 6, 4], 95, false)];
    let (mut as_many, mut cases) = (0, 0);
    for grain in [Grain::Element, Grain::Along { axis: 1 }] {
        let c = training_coupling(&g, &options(grain), Optimizer::Sgd).unwrap();
        for devices in [2usize, 3] {
            for of_unit in assignments(c.graph.len(), devices) {
                let sent = |of: &[dyne_split::opcoupling::UnitSends], a: usize, b: usize| of.iter().filter(|s| of_unit[s.src as usize] == a && s.readers.iter().any(|&r| of_unit[r as usize] == b)).map(|s| s.bytes).sum::<u64>();
                for (first, second) in [([0, 1, 2, 3, 4, 5], [6, 6, 6, 6, 6, 6]), ([3, 3, 3, 3, 3, 3], [3, 3, 3, 3, 3, 3]), ([5, 0, 5, 1, 0, 2], [0, 5, 2, 2, 1, 6])] {
                    let step = sgd_step_split(&g, &c.device_of_point(&of_unit).unwrap(), &[ids(first), ids(second)], &target, 0.1).unwrap();
                    for a in 0..step.devices {
                        for b in (0..step.devices).filter(|&b| b != a) {
                            let (all, updates) = (sent(&c.training, a, b), sent(&c.updates, a, b));
                            let (back, after) = (step.backward_bytes[a * step.devices + b], step.update_bytes[a * step.devices + b]);
                            assert!(back <= all - updates && after <= updates, "{grain:?}, {devices} devices, from {a} to {b}: {back} back of {}, {after} after the update of {updates}", all - updates);
                            as_many += u32::from(back > 0 && back == all - updates);
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(as_many > 0, "the bound is reached in none of {cases} cases");
}
