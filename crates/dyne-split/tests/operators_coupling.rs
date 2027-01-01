//! The coupling graph of a model of operators: convolution, attention, a graph network (issue #561).
//!
//! The models are built in the tests; the expected units, couplings and bytes are counted by hand.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

mod common;

use common::*;
use dyne_split::coupling::{CouplingGraph, Kind, Rational};
use dyne_split::opcoupling::{coupling_graph, coupling_graph_walked, point_graph, Grain, OpCoupling, Options};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{infer, infer_split, sgd_step, sgd_step_split};

/// What a unit keeps, the values it holds for a time included.
fn memory_of(c: &OpCoupling, u: u64) -> u64 {
    c.graph.units()[u as usize].memory + c.graph.held().iter().filter(|h| h.unit == u).map(|h| h.bytes).sum::<u64>()
}

/// `c` with the values its units hold for a time in their memory: then what several parts keep adds up.
fn with_values_in_memory(c: &OpCoupling) -> OpCoupling {
    let mut units = c.graph.units().to_vec();
    units.iter_mut().for_each(|u| u.memory = memory_of(c, u.id));
    let graph = CouplingGraph::new(c.graph.fields().to_vec(), units, c.graph.couplings().iter().collect::<Vec<_>>()).unwrap();
    OpCoupling { graph, ..c.clone() }
}

fn hz() -> Rational {
    Rational::new(10, 1).unwrap()
}

#[test]
fn a_convolution_couples_each_output_to_its_window() {
    // 1 channel of 1 x 4, kernel 1 x 2 (0.5, -0.25): 3 outputs; output p reads inputs p and p + 1
    let bytes = model(&[node("Conv", &["x", "w"], "y", &[])], &[tensor("w", &[1, 1, 1, 2], &[0.5, -0.25], true)], &[1, 1, 1, 4], true);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let c = coupling_graph(&g, &Options::new(hz())).unwrap();
    // units are the points: 4 inputs, 3 outputs
    assert_eq!(c.unit_of_point, [0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(c.graph.units().len(), 7);
    let got: Vec<(u64, u64, Rational, u64)> = c.graph.couplings().iter().map(|e| (e.src, e.dst, e.strength(), e.bytes)).collect();
    let (half, quarter) = (Rational::new(1, 2).unwrap(), Rational::new(1, 4).unwrap());
    assert_eq!(got, [(0, 4, half, 8), (1, 4, quarter, 8), (1, 5, half, 8), (2, 5, quarter, 8), (2, 6, half, 8), (3, 6, quarter, 8)]);
    assert!(c.graph.couplings().iter().all(|e| e.kind == Kind::Info));
    // an output does 2 multiply-adds (4); with training, the backward computation is added (8)
    assert_eq!(c.graph.units()[4].compute, 4);
    let mut train = Options::new(hz());
    train.train = true;
    assert_eq!(coupling_graph(&g, &train).unwrap().graph.units()[4].compute, 4 + 8);
    // every unit keeps its own value; the kernel is shared by the three outputs and counted once per part
    assert!(c.graph.units().iter().all(|u| memory_of(&c, u.id) == 8));
    assert_eq!(c.shared.len(), 1);
    assert_eq!((c.shared[0].name.as_str(), c.shared[0].bytes, &c.shared[0].units[..]), ("w", 16, &[4, 5, 6][..]));
    assert_eq!(c.part_memory(&[0, 0, 1, 1, 0, 1, 1], 2), [3 * 8 + 16, 4 * 8 + 16]);
    assert_eq!(c.part_memory(&[0, 0, 0, 0, 1, 1, 1], 2), [4 * 8, 3 * 8 + 16]);
    // the graph with one unit per point is the same graph
    assert_eq!(point_graph(&g, hz()).unwrap(), c.graph);
}

#[test]
fn a_small_convolutional_network_is_split_by_its_units() {
    // 1 x 8 x 8 input, two convolutions 3 x 3 with padding 1 and 4 channels, Relu, Flatten, a dense layer
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let pad = ints_attr("pads", &[1, 1, 1, 1]);
    let nodes = [
        node("Conv", &["x", "w1", "b1"], "c1", &[pad.clone()]),
        node("Relu", &["c1"], "r1", &[]),
        node("Conv", &["r1", "w2", "b2"], "c2", &[pad.clone()]),
        node("Relu", &["c2"], "r2", &[]),
        node("Flatten", &["r2"], "f", &[]),
        node("Gemm", &["f", "w3", "b3"], "y", &[int_attr("transB", 1)]),
    ];
    let constants = [w("w1", &[4, 1, 3, 3], 1), w("b1", &[4], 2), w("w2", &[4, 4, 3, 3], 3), w("b2", &[4], 4), w("w3", &[3, 256], 5), w("b3", &[3], 6)];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[1, 1, 8, 8], false), &[]).unwrap();
    let c = coupling_graph(&g, &Options::new(hz())).unwrap();
    // units: 64 inputs, 256 + 256 convolution outputs, 3 dense outputs; Relu and Flatten make none
    assert_eq!(c.graph.units().len(), 64 + 256 + 256 + 3);
    assert_eq!(c.graph.units().len(), g.points());
    // an inner output of the first convolution reads 9 inputs, a corner 4; of the second, 9 x 4 and 4 x 4
    let into = |u: u64| c.graph.couplings().iter().filter(|e| e.dst == u).count();
    assert_eq!((into(64), into(64 + 9)), (4, 9));
    assert_eq!((into(64 + 256), into(64 + 256 + 9)), (16, 36));
    assert_eq!(into(64 + 512), 256);
    // 32-bit values: 4 bytes a coupling; the strength is the weight's magnitude
    assert!(c.graph.couplings().iter().all(|e| e.bytes == 4));
    let first = c.graph.couplings().iter().find(|e| (e.src, e.dst) == (0, 64)).unwrap();
    // output (channel 0, row 0, column 0) reads input (0, 0) with the kernel's centre, element (1, 1)
    assert_eq!(first.strength(), Rational::from_f64_abs(f64::from(numbers(1, 36)[4] as f32)).unwrap());
    // shared: the two kernels and their biases; the dense layer's rows are each read by one unit only
    let shared: Vec<(&str, u64)> = c.shared.iter().map(|s| (s.name.as_str(), s.bytes)).collect();
    assert_eq!(shared, [("w1", 36 * 4), ("b1", 16), ("w2", 144 * 4), ("b2", 16)]);
    // a dense output keeps its value, its 256 weights and its bias
    assert_eq!(memory_of(&c, 64 + 512), 4 + 257 * 4);
    // the upper and the lower half of the image on two devices, the dense layer on the second
    let part: Vec<usize> = (0..g.points())
        .map(|p| match p {
            p if p < 64 => p / 32,
            p if p < 576 => (p - 64) % 64 / 32,
            _ => 1,
        })
        .collect();
    // both parts use both kernels: each is counted once in each part
    let kept = with_values_in_memory(&c);
    let memory = kept.part_memory(&part, 2);
    let own: u64 = kept.graph.units().iter().map(|u| u.memory).sum();
    let kernels: u64 = c.shared.iter().map(|s| s.bytes).sum();
    assert_eq!(memory[0] + memory[1], own + 2 * kernels);
    // the plan's parts are the devices of the points: the split run has the bits of one device
    let devices = c.device_of_point(&part).unwrap();
    let (x, t) = (input(&[1, 1, 8, 8], 7, false), input(&[1, 3], 8, false));
    assert!(same_bits(&infer_split(&g, &devices, &[x.clone()]).unwrap().outputs, &infer(&g, &[x.clone()]).unwrap()));
    let split = sgd_step_split(&g, &devices, &[x.clone()], &[t.clone()], 0.01).unwrap();
    assert!(split.step.same_bits(&sgd_step(&g, &[x], &[t], 0.01).unwrap()));
    // what the run sends forward between the two parts is what the cut couplings carry: every value once
    // per part that reads it
    let mut cut_sources = std::collections::BTreeSet::new();
    for e in c.graph.couplings() {
        if part[e.src as usize] != part[e.dst as usize] {
            cut_sources.insert((e.src, part[e.dst as usize]));
        }
    }
    assert_eq!(split.forward_bytes.iter().sum::<u64>(), 4 * cut_sources.len() as u64);
}

#[test]
fn the_row_of_a_token_is_coupled_to_every_token() {
    // 3 tokens; units are (operator, token)
    let g = OpGraph::from_onnx(&encoder(3, true, false), &[]).unwrap();
    let c = coupling_graph(&g, &Options { rate_hz: hz(), grain: Grain::Along { axis: 1 }, train: false, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact }).unwrap();
    let ranges = g.point_ranges();
    let field_of = |onnx_op: &str, nth: usize| ranges.iter().enumerate().filter(|(_, r)| r.node.map_or(false, |k| g.nodes[k].onnx_op == onnx_op)).nth(nth).unwrap().0 as u32;
    // the Softmax of the attention: one unit per token, holding the rows of that token in both heads
    let soft = field_of("Softmax", 0);
    let soft_units: Vec<u64> = c.graph.units().iter().filter(|u| u.field == soft).map(|u| u.id).collect();
    assert_eq!(soft_units.len(), 3);
    let r = ranges[soft as usize];
    for p in 0..r.len {
        // element (head, token, key): 3 keys a row, 3 rows a head
        assert_eq!(c.unit_of_point[r.first + p], soft_units[p / 3 % 3]);
    }
    // the scores before it: token i's unit reads the keys of every token, so it has a coupling from the key
    // unit of each of the 3 tokens (its own included: another operator's unit)
    let scores = field_of("MatMul", 3);
    let score_units: Vec<u64> = c.graph.units().iter().filter(|u| u.field == scores).map(|u| u.id).collect();
    assert_eq!(score_units.len(), 3);
    let keys = field_of("MatMul", 1);
    for &u in &score_units {
        let from_keys = c.graph.couplings().iter().filter(|e| e.dst == u && c.graph.units()[e.src as usize].field == keys).count();
        assert_eq!(from_keys, 3);
    }
    // the mean over the tokens reads all three; the model's inputs are one unit per token
    assert_eq!(c.graph.units().iter().filter(|u| u.field == 0).count(), 3);
    // no group: the units of a token may go to different devices
    assert!(c.graph.units().iter().all(|u| u.group.is_none()));
    // every token on its own device, by its units: the split run has the bits of one device
    let position: Vec<usize> = {
        // a unit's token: the order in which the units of a field were made is the order of the tokens
        let mut seen: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
        c.graph.units().iter().map(|u| { let n = seen.entry(u.field).or_insert(0); *n += 1; (*n - 1) % 3 }).collect()
    };
    let devices = c.device_of_point(&position).unwrap();
    let (x, t) = (input(&[1, 3, 8], 1, true), input(&[1, 3], 2, true));
    assert!(same_bits(&infer_split(&g, &devices, &[x.clone()]).unwrap().outputs, &infer(&g, &[x.clone()]).unwrap()));
    assert!(sgd_step_split(&g, &devices, &[x.clone()], &[t.clone()], 0.01).unwrap().step.same_bits(&sgd_step(&g, &[x], &[t], 0.01).unwrap()));
}

#[test]
fn the_rounds_of_a_node_share_a_group() {
    let g = OpGraph::from_onnx(&graph_network(true), &[]).unwrap();
    // units (operator, node): the inputs, and per round the messages, the sums and the updates; the read-out
    let c = coupling_graph(&g, &Options { rate_hz: hz(), grain: Grain::Along { axis: 0 }, train: false, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact }).unwrap();
    let ranges = g.point_ranges();
    // the sums and the updates have one unit per node (5); the messages one per sending node that has an edge (5)
    for (f, r) in ranges.iter().enumerate() {
        let units = c.graph.units().iter().filter(|u| u.field == f as u32).count();
        assert_eq!(units, 5, "field {f} ({} points)", r.len);
    }
    // every unit has the group of its node; a node has one unit in each of the 8 fields
    for node in 0..5u64 {
        assert_eq!(c.graph.units().iter().filter(|u| u.group == Some(node)).count(), ranges.len());
    }
    assert!(c.graph.units().iter().all(|u| u.group.is_some()));
    // the first round's sum of node 3 (edges 0 -> 3, 4 -> 3, 2 -> 3, in the order of the list: 3 -> 0 is not
    // one of them) reads the messages of the sending nodes 0, 2 and 4
    let sums = ranges.iter().position(|r| r.node.map_or(false, |k| g.nodes[k].onnx_op == "ScatterND")).unwrap() as u32;
    let sum3 = c.graph.units().iter().find(|u| u.field == sums && u.group == Some(3)).unwrap().id;
    let mut senders: Vec<u64> = c.graph.couplings().iter().filter(|e| e.dst == sum3).map(|e| c.graph.units()[e.src as usize].group.unwrap()).collect();
    senders.sort_unstable();
    assert_eq!(senders, [0, 2, 4]);
    // a device per group: the split run has the bits of one device
    let part: Vec<usize> = c.graph.units().iter().map(|u| u.group.unwrap() as usize).collect();
    let devices = c.device_of_point(&part).unwrap();
    let (x, t) = (input(&[5, 4], 1, true), input(&[5, 2], 2, true));
    assert!(same_bits(&infer_split(&g, &devices, &[x.clone()]).unwrap().outputs, &infer(&g, &[x.clone()]).unwrap()));
    assert!(sgd_step_split(&g, &devices, &[x.clone()], &[t.clone()], 0.01).unwrap().step.same_bits(&sgd_step(&g, &[x], &[t], 0.01).unwrap()));
    // with one unit per point, the 4 elements of a node's sum share the node's group, in both rounds
    let points = coupling_graph(&g, &Options::new(hz())).unwrap();
    assert_eq!(points.graph.units().len(), g.points());
    for node in 0..5u64 {
        assert_eq!(points.graph.units().iter().filter(|u| u.group == Some(node)).count(), 2 * 4);
    }
}

#[test]
fn the_evaluator_and_the_coverage_accept_the_operators() {
    use dyne_split::onnx_ops::scan_bytes;
    use dyne_split::onnx_run::Model;
    // the encoder: every operator is in the table, for inference and for training
    let bytes = encoder(4, true, false);
    let coverage = scan_bytes(&bytes).unwrap();
    assert!(coverage.require_model_supported().is_ok());
    assert!(coverage.ops.iter().all(|o| o.supported && o.training), "{}", coverage.to_text_by_task());
    // the evaluator runs the file node by node with the same definitions: the bits of the graph form
    let x = input(&[1, 4, 8], 3, true);
    let by_node = Model::from_bytes(&bytes).unwrap().run(&[x.clone()]).unwrap();
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    assert!(same_bits(&by_node, &infer(&g, &[x]).unwrap()));
    // the graph network too (Gather and ScatterND with stored indices)
    let bytes = graph_network(false);
    let x = input(&[5, 4], 4, false);
    let by_node = Model::from_bytes(&bytes).unwrap().run(&[x.clone()]).unwrap();
    assert!(same_bits(&by_node, &infer(&OpGraph::from_onnx(&bytes, &[]).unwrap(), &[x]).unwrap()));
    // an operator outside the table is still refused, with the others of its kind
    let e = Model::from_bytes(&model(&[node("Conv", &["x", "w"], "c", &[]), node("LSTM", &["c"], "y", &[])], &[tensor("w", &[1, 1, 1, 1], &[1.0], true)], &[1, 1, 2, 2], true)).unwrap_err();
    assert_eq!(e.code, dyne_split::error::ErrorCode::UnsupportedOp);
    assert!(e.to_json().contains("LSTM") && !e.to_json().contains("Conv"));
}

/// A graph network of 6 nodes and 9 edges whose edges have stored features: an encoder of two products with a
/// normalisation and a residual computes 4 numbers an edge from them, and the message of an edge from those of its
/// sender and these. Two rounds. `x` is `[6, 4]`.
fn edge_encoder() -> OpGraph {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let (src, dst) = ([3i64, 1, 2, 5, 0, 4, 2, 0, 1], [0i64, 0, 1, 2, 3, 3, 4, 5, 5]);
    let mut constants = vec![w("feat", &[9, 3], 30), w("w1", &[3, 4], 31), w("b1", &[4], 32), w("w2", &[4, 4], 33), w("n", &[4], 34), int_tensor("src", &[9], &src), int_tensor("at", &[9, 1], &dst), tensor("zero", &[6, 4], &[0.0; 24], false)];
    let mut nodes = vec![
        node("Gemm", &["feat", "w1", "b1"], "e0", &[]),
        node("Relu", &["e0"], "e1", &[]),
        node("MatMul", &["e1", "w2"], "e2", &[]),
        node("ReduceMean", &["e2"], "mean", &[ints_attr("axes", &[1]), int_attr("keepdims", 1)]),
        node("Sub", &["e2", "mean"], "centred", &[]),
        node("Mul", &["centred", "n"], "scaled", &[]),
        node("Add", &["scaled", "e1"], "edge", &[]),
    ];
    let mut h = "x".to_string();
    for round in 0..2u64 {
        let n = |s: &str| format!("{s}{round}");
        constants.push(w(&n("wm"), &[8, 4], 40 + round));
        nodes.extend([
            node("Gather", &[&h, "src"], &n("from"), &[int_attr("axis", 0)]),
            // the stored rows first: a message still has the position of its sender
            node("Concat", &["edge", &n("from")], &n("both"), &[int_attr("axis", 1)]),
            node("MatMul", &[&n("both"), &n("wm")], &n("msg"), &[]),
            node("ScatterND", &["zero", "at", &n("msg")], &n("sum"), &[str_attr("reduction", "add")]),
            node("Tanh", &[&n("sum")], &n("h"), &[]),
        ]);
        h = n("h");
    }
    nodes.push(node("Relu", &[&h], "y", &[]));
    OpGraph::from_onnx(&model(&nodes, &constants, &[6, 4], false), &[]).unwrap()
}

/// Small models with operators over stored numbers only, read in other ways.
fn stored_only() -> Vec<OpGraph> {
    let onnx = |nodes: &[Vec<u8>], constants: &[Vec<u8>], x: &[usize]| OpGraph::from_onnx(&model(nodes, constants, x, false), &[]).unwrap();
    let (k, w) = (tensor("k", &[4, 3], &numbers(50, 12), false), tensor("w", &[3, 5], &numbers(51, 15), false));
    let stored = node("MatMul", &["k", "w"], "h", &[]);
    vec![
        // as the left and the right operand of a product with a given one, and by its columns
        onnx(&[stored.clone(), node("MatMul", &["x", "h"], "y", &[])], &[k.clone(), w.clone()], &[6, 4]),
        onnx(&[stored.clone(), node("MatMul", &["h", "x"], "y", &[])], &[k.clone(), w.clone()], &[5, 2]),
        onnx(&[stored.clone(), node("Transpose", &["h"], "t", &[ints_attr("perm", &[1, 0])]), node("Mul", &["t", "x"], "y", &[])], &[k.clone(), w.clone()], &[5, 4]),
        // a row that two positions read, one that none reads, and in the other order than they are stored
        onnx(&[stored.clone(), node("Gather", &["h", "rows"], "some", &[int_attr("axis", 0)]), node("Add", &["x", "some"], "y", &[])], &[k.clone(), w.clone(), int_tensor("rows", &[4], &[3, 0, 3, 1])], &[4, 5]),
        // as the third operand of a Gemm, in a sum over rows, a Softmax and a Where, and as an output itself
        onnx(
            &[
                stored,
                node("Softmax", &["h"], "s", &[int_attr("axis", 1)]),
                node("Gemm", &["x", "v", "s"], "g", &[]),
                node("Greater", &["g", "h"], "more", &[]),
                node("Where", &["more", "h", "g"], "p", &[]),
                node("Concat", &["p", "s"], "ps", &[int_attr("axis", 0)]),
                node("ReduceSum", &["ps", "first"], "r", &[int_attr("keepdims", 1)]),
                node("Add", &["r", "h"], "y", &[]),
            ],
            &[k, w, tensor("v", &[2, 5], &numbers(52, 10), false), int_tensor("first", &[1], &[0])],
            &[4, 2],
        ),
    ]
}

/// The rows computed from stored numbers only are in units of the position that reads them first, together with the
/// message they are read for: no edge's row is sent to another device, and nothing is in one unit for all edges.
#[test]
fn rows_from_stored_numbers_are_with_their_reader() {
    let g = edge_encoder();
    let c = coupling_graph(&g, &Options { rate_hz: hz(), grain: Grain::Along { axis: 0 }, train: false, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact }).unwrap();
    // the senders of the edges: a message has the position of its sender
    let src = [3u64, 1, 2, 5, 0, 4, 2, 0, 1];
    let ranges = g.point_ranges();
    let encoder: Vec<_> = ranges.iter().filter(|r| r.node.is_some_and(|k| ["Gemm", "ReduceMean"].contains(&g.nodes[k].onnx_op.as_str()) || g.nodes[k].onnx_op == "MatMul" && g.values[r.value].dims == [9, 4] && k < 4)).collect();
    assert_eq!(encoder.len(), 3);
    for r in &encoder {
        for p in 0..r.len {
            let unit = &c.graph.units()[c.unit_of_point[r.first + p] as usize];
            assert_eq!(unit.group, Some(src[p / (r.len / 9)]), "{p}");
        }
    }
    // six nodes, one unit each for the input, the three operators above, and a message and a sum in each of two rounds
    assert_eq!(c.graph.len(), 6 * (1 + 3 + 2 * 2));
    let position = |u: u64| c.graph.units()[u as usize].group.unwrap();
    // two devices by the nodes: only the messages cross, from a sender to the sum of its receiver
    let scatter: Vec<u32> = ranges.iter().enumerate().filter(|(_, r)| r.node.is_some_and(|k| g.nodes[k].onnx_op == "ScatterND")).map(|(f, _)| f as u32).collect();
    assert!(c.graph.couplings().iter().filter(|e| position(e.src) != position(e.dst)).all(|e| scatter.contains(&c.graph.units()[e.dst as usize].field)));
    // split by nodes, and with the encoder's rows anywhere: the bits of one device, forward and in a training step
    let (x, t) = (input(&[6, 4], 7, false), input(&[6, 4], 8, false));
    let one = infer(&g, &[x.clone()]).unwrap();
    let step = sgd_step(&g, &[x.clone()], &[t.clone()], 0.01).unwrap();
    let by_node: Vec<usize> = (0..c.graph.len()).map(|u| position(u as u64) as usize % 3).collect();
    let mut spread = c.device_of_point(&by_node).unwrap().iter().copied().collect::<Vec<_>>();
    let mut sent = Vec::new();
    for _ in 0..2 {
        let run = infer_split(&g, &spread, &[x.clone()]).unwrap();
        assert!(same_bits(&run.outputs, &one));
        assert!(sgd_step_split(&g, &spread, &[x.clone()], &[t.clone()], 0.01).unwrap().step.same_bits(&step));
        sent.push(run.bytes.iter().sum::<u64>());
        for r in &encoder {
            (0..r.len).for_each(|p| spread[r.first + p] = p % 3);
        }
    }
    // with the rows at their readers only messages are sent: two rounds, 4 numbers of 4 bytes, per edge between devices
    let dst = [0u64, 0, 1, 2, 3, 3, 4, 5, 5];
    let cut = src.iter().zip(&dst).filter(|(s, d)| *s % 3 != *d % 3).count() as u64;
    assert!(sent[0] == 2 * 16 * cut && sent[1] > sent[0], "{sent:?}, {cut} edges");
}

/// The units along an axis, worked out element by element from what [`dyne_split::oprun::reads`] lists: a point has the
/// position of the first element it reads that has one; one computed from stored numbers only has that of the first
/// element with a position that reads it (nodes in order, then elements).
#[test]
fn every_point_is_in_the_unit_of_its_position() {
    use dyne_split::opgraph::{Kind, Op};
    use dyne_split::oprun::reads;
    let mut graphs = stored_only();
    graphs.extend([edge_encoder(), OpGraph::from_onnx(&graph_network(false), &[]).unwrap(), OpGraph::from_onnx(&encoder(3, false, true), &[]).unwrap()]);
    let mut moved = 0;
    for (m, g) in graphs.iter().enumerate() {
        for axis in 0..2 {
            let mut fixed: Vec<bool> = g.values.iter().map(|v| matches!(v.kind, Kind::Const { .. })).collect();
            let mut position: Vec<Vec<Option<usize>>> = g.values.iter().map(|v| vec![None; v.len()]).collect();
            for &v in &g.inputs {
                let dims = &g.values[v].dims;
                if axis < dims.len() {
                    let stride: usize = dims[axis + 1..].iter().product();
                    (0..position[v].len()).for_each(|e| position[v][e] = Some(e / stride % dims[axis]));
                }
            }
            let all: Vec<Vec<Vec<(usize, usize)>>> = (0..g.nodes.len()).map(|k| (0..g.values[g.nodes[k].out].len()).map(|i| reads(g, k, i)).collect()).collect();
            for (node, read) in g.nodes.iter().zip(&all) {
                let scatter = matches!(node.op, Op::ScatterAdd { .. });
                fixed[node.out] = !scatter && read.iter().flatten().all(|r| fixed[r.0]);
                let width: usize = g.values[node.out].dims[1..].iter().product();
                for (i, r) in read.iter().enumerate() {
                    position[node.out][i] = if scatter { Some(i / width) } else { r.iter().filter(|r| !fixed[r.0]).find_map(|&(v, e)| position[v][e]) };
                }
            }
            for (node, read) in g.nodes.iter().zip(&all).rev() {
                for (i, r) in read.iter().enumerate().rev() {
                    let at = position[node.out][i];
                    r.iter().filter(|r| fixed[r.0] && at.is_some()).for_each(|&(v, e)| position[v][e] = at);
                }
            }
            let c = coupling_graph(g, &Options { rate_hz: hz(), grain: Grain::Along { axis }, train: false, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact }).unwrap();
            let mut units: std::collections::BTreeMap<(usize, Option<usize>), u64> = std::collections::BTreeMap::new();
            for (r, range) in g.point_ranges().iter().enumerate() {
                for p in 0..range.len {
                    let (at, unit) = (position[range.value][p], c.unit_of_point[range.first + p]);
                    assert_eq!(*units.entry((r, at)).or_insert(unit), unit, "model {m}, axis {axis}, value {}, element {p}", g.values[range.value].name);
                    moved += usize::from(fixed[range.value] && at.is_some());
                }
            }
            assert_eq!(units.len(), c.graph.len(), "model {m}, axis {axis}: two positions in one unit");
        }
    }
    assert!(moved > 200, "{moved}");
}

/// The sums by rows (products, `Softmax`) give what the walk over every product gives: units, couplings with their
/// exact strengths and bytes, work, memory, shared tensors.
#[test]
fn rows_summed_once_give_the_couplings_of_every_product() {
    let onnx = |nodes: &[Vec<u8>], constants: &[Vec<u8>], x: &[usize]| OpGraph::from_onnx(&model(nodes, constants, x, false), &[]).unwrap();
    let mut graphs = vec![
        OpGraph::from_onnx(&encoder(3, true, false), &[]).unwrap(),
        OpGraph::from_onnx(&encoder(5, false, true), &[]).unwrap(),
        OpGraph::from_onnx(&graph_network(false), &[]).unwrap(),
        // the stored operand on the left; and a weight whose rows are read twice (an Expand of one row)
        onnx(&[node("MatMul", &["w", "x"], "y", &[])], &[tensor("w", &[5, 4], &numbers(1, 20), false)], &[2, 4, 3]),
        onnx(&[node("Expand", &["w", "size"], "ww", &[]), node("MatMul", &["x", "ww"], "h", &[]), node("Softmax", &["h"], "y", &[int_attr("axis", 1)])], &[tensor("w", &[1, 3], &numbers(2, 3), false), int_tensor("size", &[2], &[4, 3])], &[2, 5, 4]),
        // a value times its own transpose, with a scale and a stored third operand
        onnx(&[node("Transpose", &["x"], "t", &[ints_attr("perm", &[1, 0])]), node("Gemm", &["x", "t", "c"], "y", &[float_attr("alpha", 0.5)])], &[tensor("c", &[4], &numbers(3, 4), false)], &[4, 3]),
        // a vector, and a product whose rows are part stored, part given (walked)
        onnx(&[node("MatMul", &["x", "w"], "y", &[])], &[tensor("w", &[6, 2], &numbers(4, 12), false)], &[6]),
        onnx(&[node("Concat", &["x", "k"], "xk", &[int_attr("axis", 1)]), node("MatMul", &["xk", "w"], "y", &[])], &[tensor("k", &[3, 2], &numbers(5, 6), false), tensor("w", &[4, 2], &numbers(6, 8), false)], &[3, 2]),
        // a product of two stored tensors, one of them read twice, which couples nothing: only who keeps them matters
        onnx(&[node("MatMul", &["k", "w"], "h", &[]), node("MatMul", &["x", "w"], "z", &[]), node("Add", &["z", "h"], "y", &[])], &[tensor("k", &[3, 4], &numbers(7, 12), false), tensor("w", &[4, 2], &numbers(8, 8), false)], &[3, 4]),
        // element-by-element operators over broadcast, transposed, joined and gathered operands, a tensor read twice
        onnx(
            &[
                node("Transpose", &["x"], "t", &[ints_attr("perm", &[0, 2, 1])]),
                node("Add", &["x", "row"], "a", &[]),
                node("Mul", &["t", "column"], "b", &[]),
                node("Transpose", &["b"], "bt", &[ints_attr("perm", &[0, 2, 1])]),
                node("Sub", &["a", "bt"], "c", &[]),
                node("ReduceMean", &["c"], "m", &[ints_attr("axes", &[2]), int_attr("keepdims", 1)]),
                node("Mul", &["m", "c"], "d", &[]),
                node("Gather", &["d", "some"], "e", &[int_attr("axis", 1)]),
                node("Concat", &["e", "d"], "f", &[int_attr("axis", 1)]),
                node("Mul", &["f", "f"], "s", &[]),
                node("Sigmoid", &["s"], "y", &[]),
            ],
            &[tensor("row", &[4], &numbers(9, 4), false), tensor("column", &[4, 1], &numbers(10, 4), false), int_tensor("some", &[3], &[2, 0, 2])],
            &[2, 3, 4],
        ),
        // sums over a row, over places that are not next to each other, and over a row that is part stored
        onnx(
            &[
                node("Concat", &["x", "k"], "xk", &[int_attr("axis", 2)]),
                node("ReduceSum", &["xk", "last"], "a", &[int_attr("keepdims", 1)]),
                node("ReduceMean", &["xk"], "b", &[ints_attr("axes", &[1]), int_attr("keepdims", 1)]),
                node("ReduceMean", &["xk"], "c", &[ints_attr("axes", &[0, 2]), int_attr("keepdims", 1)]),
                node("Add", &["a", "b"], "ab", &[]),
                node("Mul", &["ab", "c"], "y", &[]),
            ],
            &[tensor("k", &[2, 3, 2], &numbers(11, 12), false), int_tensor("last", &[1], &[2])],
            &[2, 3, 4],
        ),
        // one weight in two products, the second time transposed, and a comparison, which gives no gradient
        onnx(
            &[
                node("MatMul", &["x", "w"], "h", &[]),
                node("Transpose", &["w"], "wt", &[ints_attr("perm", &[1, 0])]),
                node("MatMul", &["h", "wt"], "z", &[]),
                node("Greater", &["z", "t"], "more", &[]),
                node("Where", &["more", "z", "x"], "s", &[]),
                node("Max", &["s", "t"], "y", &[]),
            ],
            &[tensor("w", &[3, 2], &numbers(12, 6), false), tensor("t", &[3], &numbers(13, 3), false)],
            &[4, 3],
        ),
    ];
    // rows computed from stored numbers only, which are in the units of what reads them
    graphs.push(edge_encoder());
    graphs.extend(stored_only());
    // a weight of zero still makes a coupling
    graphs.push(onnx(&[node("MatMul", &["x", "w"], "y", &[])], &[tensor("w", &[2, 2], &[0.0, 0.0, 0.0, -1.5], false)], &[3, 2]));
    for (k, g) in graphs.iter().enumerate() {
        for grain in (0..4).map(|axis| Grain::Along { axis }).chain([Grain::Element]) {
            use dyne_split::train::TrainGuarantee::{BitExact, Deterministic};
            for (train, recompute, guarantee) in [(false, 0, BitExact), (true, 0, BitExact), (true, 3, BitExact), (true, 0, Deterministic), (true, 3, Deterministic)] {
                let options = Options { rate_hz: hz(), grain, train, recompute, guarantee };
                let (rows, walked) = (coupling_graph(g, &options).unwrap(), coupling_graph_walked(g, &options).unwrap());
                assert!(!rows.graph.units().is_empty());
                assert_eq!(rows, walked, "model {k}, {grain:?}");
            }
        }
    }
    // a weight that is not a number is refused in both
    let g = onnx(&[node("MatMul", &["x", "w"], "y", &[])], &[tensor("w", &[2, 2], &[0.0, f64::NAN, 1.0, 1.0], false)], &[3, 2]);
    let options = Options { rate_hz: hz(), grain: Grain::Along { axis: 0 }, train: false, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact };
    assert_eq!(coupling_graph(&g, &options).unwrap_err().code, coupling_graph_walked(&g, &options).unwrap_err().code);
}

/// Any row of an embedding table may be asked for at run time: a part that looks up keeps the table whole, once.
#[test]
fn an_embedding_table_is_in_the_memory_of_who_looks_it_up() {
    let nodes = [node("Gather", &["table", "tokens"], "rows", &[]), node("MatMul", &["rows", "w"], "y", &[])];
    let constants = [tensor("table", &[10, 4], &numbers(1, 40), false), tensor("w", &[4, 2], &numbers(2, 8), false)];
    let g = OpGraph::from_onnx(&model_typed(&nodes, &constants, &[("tokens", 7, &[1, 3])], &["y"], false, 13), &[]).unwrap();
    for grain in [Grain::Element, Grain::Along { axis: 1 }] {
        let c = coupling_graph(&g, &Options { rate_hz: hz(), grain, train: false, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact }).unwrap();
        let kept = with_values_in_memory(&c);
        let table = c.shared.iter().find(|s| s.name == "table").expect("a shared tensor");
        assert_eq!((table.bytes, table.units.len(), table.trainable), (160, 3, true));
        assert_eq!(c.graph.shared().iter().map(|s| s.bytes).max(), Some(160));
        // the three tokens on two devices: each holds the table; the products' device does not
        let parts: Vec<usize> = (0..c.graph.units().len()).map(|u| if u < 3 { u % 2 } else { 2 }).collect();
        let memory = kept.part_memory(&parts, 3);
        let own = |p: usize| kept.graph.units().iter().filter(|u| parts[u.id as usize] == p).map(|u| u.memory).sum::<u64>();
        assert_eq!((memory[0] - own(0), memory[1] - own(1)), (160, 160));
        assert!(memory[2] - own(2) <= 32);
    }
    // one unit looks up: the table is in its own memory
    let one = OpGraph::from_onnx(&model_typed(&nodes, &constants, &[("tokens", 7, &[1, 1])], &["y"], false, 13), &[]).unwrap();
    let c = coupling_graph(&one, &Options::new(hz())).unwrap();
    assert!(c.shared.iter().all(|s| s.name != "table"));
    assert!(c.graph.units()[0].memory >= 160 && c.unit_params[0] == 40);
}
