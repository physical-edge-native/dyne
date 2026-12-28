//! Larger models of operators, split by the units of their coupling graphs: a transformer encoder of two layers
//! and a graph network on a grid (issue #561).
//!
//! The models are built in the tests. The split run is compared with the run on one device, bit for bit.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

mod common;

use common::*;
use dyne_split::coupling::Rational;
use dyne_split::error::ErrorCode;
use dyne_split::opcoupling::{coupling_graph, Grain, Options};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{infer, infer_split, sgd_step, sgd_step_split};

/// A transformer encoder: `layers` layers over `tokens` tokens of `width` numbers, `heads` heads, an inner width
/// `inner`, 32-bit numbers. `x` and `y` are `[1, tokens, width]`.
fn encoder_of(layers: usize, tokens: usize, width: usize, heads: usize, inner: usize) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.3).collect::<Vec<_>>(), false);
    let ones = |name: &str, seed: u64| tensor(name, &[width], &numbers_in(seed, width, 0.8, 1.2), false);
    let per_head = width / heads;
    let mut constants = vec![
        int_tensor("heads", &[4], &[1, tokens as i64, heads as i64, per_head as i64]),
        int_tensor("joined", &[3], &[1, tokens as i64, width as i64]),
        tensor("scale", &[], &[(per_head as f64).sqrt()], false),
    ];
    let mut nodes = Vec::new();
    let mut h = "x".to_string();
    for l in 0..layers {
        let n = |s: &str| format!("{s}{l}");
        let seed = 100 * (l as u64 + 1);
        for (k, name) in ["wq", "wk", "wv", "wo"].iter().enumerate() {
            constants.push(w(&n(name), &[width, width], seed + k as u64));
        }
        for (k, name) in ["bq", "bk", "bv", "bo", "e1", "e2", "b2"].iter().enumerate() {
            constants.push(w(&n(name), &[width], seed + 10 + k as u64));
        }
        constants.extend([ones(&n("g1"), seed + 20), ones(&n("g2"), seed + 21), w(&n("w1"), &[width, inner], seed + 30), w(&n("b1"), &[inner], seed + 31), w(&n("w2"), &[inner, width], seed + 32)]);
        for (p, perm) in [("q", [0i64, 2, 1, 3]), ("k", [0, 2, 3, 1]), ("v", [0, 2, 1, 3])] {
            nodes.extend([
                node("MatMul", &[&h, &n(&format!("w{p}"))], &n(&format!("{p}a")), &[]),
                node("Add", &[&n(&format!("{p}a")), &n(&format!("b{p}"))], &n(&format!("{p}b")), &[]),
                node("Reshape", &[&n(&format!("{p}b")), "heads"], &n(&format!("{p}c")), &[]),
                node("Transpose", &[&n(&format!("{p}c"))], &n(p), &[ints_attr("perm", &perm)]),
            ]);
        }
        nodes.extend([
            node("MatMul", &[&n("q"), &n("k")], &n("s0"), &[]),
            node("Div", &[&n("s0"), "scale"], &n("s1"), &[]),
            node("Softmax", &[&n("s1")], &n("att"), &[int_attr("axis", -1)]),
            node("MatMul", &[&n("att"), &n("v")], &n("c0"), &[]),
            node("Transpose", &[&n("c0")], &n("c1"), &[ints_attr("perm", &[0, 2, 1, 3])]),
            node("Reshape", &[&n("c1"), "joined"], &n("c2"), &[]),
            node("MatMul", &[&n("c2"), &n("wo")], &n("o0"), &[]),
            node("Add", &[&n("o0"), &n("bo")], &n("o1"), &[]),
            node("Add", &[&h, &n("o1")], &n("r1"), &[]),
            node("LayerNormalization", &[&n("r1"), &n("g1"), &n("e1")], &n("n1"), &[]),
            node("MatMul", &[&n("n1"), &n("w1")], &n("f0"), &[]),
            node("Add", &[&n("f0"), &n("b1")], &n("f1"), &[]),
            node("Gelu", &[&n("f1")], &n("f2"), &[]),
            node("MatMul", &[&n("f2"), &n("w2")], &n("f3"), &[]),
            node("Add", &[&n("f3"), &n("b2")], &n("f4"), &[]),
            node("Add", &[&n("n1"), &n("f4")], &n("r2"), &[]),
            node("LayerNormalization", &[&n("r2"), &n("g2"), &n("e2")], &if l + 1 == layers { "y".to_string() } else { n("h") }, &[]),
        ]);
        h = n("h");
    }
    model(&nodes, &constants, &[1, tokens, width], false)
}

#[test]
fn an_encoder_of_two_layers_cut_between_its_tokens() {
    // 2 layers, 16 tokens of 32 numbers, 2 heads, inner width 128
    let g = OpGraph::from_onnx(&encoder_of(2, 16, 32, 2, 128), &[]).unwrap();
    let c = coupling_graph(&g, &Options { rate_hz: Rational::new(1, 1).unwrap(), grain: Grain::Along { axis: 1 }, train: false, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact }).unwrap();
    // every operator that is a point has one unit per token: 16 units a field
    let ranges = g.point_ranges();
    assert!((0..ranges.len()).all(|f| c.graph.units().iter().filter(|u| u.field == f as u32).count() == 16));
    // the tokens' units in the order they were made: unit k of a field is token k
    let token = |u: u64| (u % 16) as usize;
    // per layer and token, the Softmax unit reads the scores of its own token only, and the scores read the
    // keys of all 16 tokens
    for (f, r) in ranges.iter().enumerate() {
        if r.node.map_or(false, |k| g.nodes[k].onnx_op == "Softmax") {
            for u in c.graph.units().iter().filter(|u| u.field == f as u32) {
                let sources: Vec<u64> = c.graph.couplings().iter().filter(|e| e.dst == u.id).map(|e| e.src).collect();
                assert_eq!(sources.len(), 1);
                assert_eq!(token(sources[0]), token(u.id));
                let into_scores = c.graph.couplings().iter().filter(|e| e.dst == sources[0]).count();
                // its own queries, and the keys of 16 tokens
                assert_eq!(into_scores, 1 + 16);
            }
        }
    }
    let x = input(&[1, 16, 32], 1, false);
    let t = input(&[1, 16, 32], 2, false);
    let single = infer(&g, &[x.clone()]).unwrap();
    let step = sgd_step(&g, &[x.clone()], &[t.clone()], 0.01).unwrap();
    // (a) the tokens in two halves on two devices, in every layer: each layer is cut inside, and each device
    // computes the Softmax rows of its own tokens; (b) one device per token; (c) the halves swapped in the
    // second layer, so that the cut also lies between the layers
    let second_layer = c.graph.units().len() as u64 / 2;
    let assignments: [Vec<usize>; 3] = [
        c.graph.units().iter().map(|u| token(u.id) / 8).collect(),
        c.graph.units().iter().map(|u| token(u.id)).collect(),
        c.graph.units().iter().map(|u| (token(u.id) / 8) ^ usize::from(u.id >= second_layer)).collect(),
    ];
    for (a, part) in assignments.iter().enumerate() {
        let devices = c.device_of_point(part).unwrap();
        let run = infer_split(&g, &devices, &[x.clone()]).unwrap();
        assert!(same_bits(&run.outputs, &single), "inference, assignment {a}");
        // every device sends to every other: attention reads all tokens
        let nd = run.devices;
        assert!((0..nd).all(|p| (0..nd).all(|q| (run.bytes[p * nd + q] > 0) == (p != q))), "assignment {a}");
        let split = sgd_step_split(&g, &devices, &[x.clone()], &[t.clone()], 0.01).unwrap();
        assert!(split.step.same_bits(&step), "training, assignment {a}");
    }
    // 32-bit model: every exchanged value is 4 bytes; with two halves, a device sends, per layer, the keys and
    // the values of its 8 tokens (2 x 8 x 32 numbers) to the other and nothing else forward
    let devices = c.device_of_point(&assignments[0]).unwrap();
    let run = infer_split(&g, &devices, &[x]).unwrap();
    assert_eq!(run.bytes, [0, 2 * (2 * 8 * 32) * 4, 2 * (2 * 8 * 32) * 4, 0]);
}

/// A graph network on a `side` x `side` grid: every node sends to its 4 neighbours, `rounds` rounds, 4 numbers a
/// node. With `edges_as_input`, the list of edges is an input of the model instead of being stored.
fn grid_network(side: usize, rounds: usize, edges_as_input: bool) -> Vec<u8> {
    let nodes_n = side * side;
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    for r in 0..side {
        for c in 0..side {
            for (dr, dc) in [(0i64, 1i64), (1, 0), (0, -1), (-1, 0)] {
                let (nr, nc) = (r as i64 + dr, c as i64 + dc);
                if nr >= 0 && nc >= 0 && (nr as usize) < side && (nc as usize) < side {
                    src.push((r * side + c) as i64);
                    dst.push(nr * side as i64 + nc);
                }
            }
        }
    }
    let edges = src.len();
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.5).collect::<Vec<_>>(), false);
    let mut constants = vec![int_tensor("src", &[edges], &src), tensor("zero", &[nodes_n, 4], &vec![0.0; nodes_n * 4], false)];
    if !edges_as_input {
        constants.push(int_tensor("at", &[edges, 1], &dst));
    }
    let mut nodes = Vec::new();
    let mut h = "x".to_string();
    for round in 0..rounds {
        let n = |s: &str| format!("{s}{round}");
        constants.extend([w(&n("wm"), &[4, 4], 10 + round as u64), w(&n("wu"), &[8, 4], 20 + round as u64), w(&n("bu"), &[4], 30 + round as u64)]);
        let out = if round + 1 == rounds { "y".to_string() } else { n("h") };
        nodes.extend([
            node("Gather", &[&h, "src"], &n("from"), &[int_attr("axis", 0)]),
            node("MatMul", &[&n("from"), &n("wm")], &n("m0"), &[]),
            node("Tanh", &[&n("m0")], &n("msg"), &[]),
            node("ScatterND", &["zero", "at", &n("msg")], &n("sum"), &[str_attr("reduction", "add")]),
            node("Concat", &[&h, &n("sum")], &n("both"), &[int_attr("axis", 1)]),
            node("MatMul", &[&n("both"), &n("wu")], &n("u0"), &[]),
            node("Add", &[&n("u0"), &n("bu")], &n("u1"), &[]),
            node("Tanh", &[&n("u1")], &out, &[]),
        ]);
        h = n("h");
    }
    let x_dims = [Some(nodes_n), Some(4)];
    let at_dims = [Some(edges), Some(1)];
    let mut inputs = vec![Input { name: "x", int: false, dims: &x_dims }];
    if edges_as_input {
        inputs.push(Input { name: "at", int: true, dims: &at_dims });
    }
    model_with(&nodes, &constants, &inputs, &["y"], false, 18)
}

#[test]
fn a_graph_network_on_a_grid_keeps_the_rounds_of_a_node_together() {
    // 8 x 8 nodes, 2 rounds, the edges stored in the model
    let g = OpGraph::from_onnx(&grid_network(8, 2, false), &[]).unwrap();
    let c = coupling_graph(&g, &Options { rate_hz: Rational::new(1, 1).unwrap(), grain: Grain::Along { axis: 0 }, train: false, recompute: 0, guarantee: dyne_split::train::TrainGuarantee::BitExact }).unwrap();
    // units (operator, node): the input and, per round, messages, sums and updates: 7 fields of 64 units
    assert_eq!(c.graph.units().len(), 7 * 64);
    for node in 0..64u64 {
        assert_eq!(c.graph.units().iter().filter(|u| u.group == Some(node)).count(), 7);
    }
    // a corner's sum reads the messages of its 2 neighbours, an inner node's of its 4
    let sums = g.point_ranges().iter().position(|r| r.node.map_or(false, |k| g.nodes[k].onnx_op == "ScatterND")).unwrap() as u32;
    let into = |node: u64| {
        let u = c.graph.units().iter().find(|u| u.field == sums && u.group == Some(node)).unwrap().id;
        let mut from: Vec<u64> = c.graph.couplings().iter().filter(|e| e.dst == u).map(|e| c.graph.units()[e.src as usize].group.unwrap()).collect();
        from.sort_unstable();
        from
    };
    assert_eq!(into(0), [1, 8]);
    assert_eq!(into(9), [1, 8, 10, 17]);
    // the grid in four quarters on four devices, every group whole: the bits of one device
    let part: Vec<usize> = c.graph.units().iter().map(|u| { let n = u.group.unwrap() as usize; (n / 8 / 4) * 2 + n % 8 / 4 }).collect();
    let devices = c.device_of_point(&part).unwrap();
    let (x, t) = (input(&[64, 4], 1, false), input(&[64, 4], 2, false));
    let run = infer_split(&g, &devices, &[x.clone()]).unwrap();
    assert!(same_bits(&run.outputs, &infer(&g, &[x.clone()]).unwrap()));
    // quarters that share a side exchange values; the two pairs of opposite quarters do not
    let sent = |a: usize, b: usize| run.bytes[a * 4 + b];
    assert!(sent(0, 1) > 0 && sent(0, 2) > 0 && sent(3, 1) > 0 && sent(3, 2) > 0);
    assert_eq!((sent(0, 3), sent(3, 0), sent(1, 2), sent(2, 1)), (0, 0, 0, 0));
    // per round a quarter sends the messages of its 4 nodes on the shared side: 4 nodes x 4 numbers x 4 bytes
    assert_eq!(sent(0, 1), 2 * 4 * 4 * 4);
    let split = sgd_step_split(&g, &devices, &[x.clone()], &[t.clone()], 0.01).unwrap();
    assert!(split.step.same_bits(&sgd_step(&g, &[x], &[t], 0.01).unwrap()));
    // the list of edges given as an input: not a fixed graph
    assert_eq!(OpGraph::from_onnx(&grid_network(8, 2, true), &[]).unwrap_err().code, ErrorCode::DynamicShape);
}
