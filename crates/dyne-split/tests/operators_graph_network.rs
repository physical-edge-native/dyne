//! Gather and ScatterND with a fixed list of edges (a graph network), the operators seen through the common
//! operator interface, and a dense network read both ways: one device and split, inference and a training step
//! (issue #561).
//!
//! The models are built in the tests. Each check is one of: a value computed by hand in the test with the sums in
//! the stated order; the split run against the run on one device, bit for bit; a gradient against the slope of
//! the loss.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

mod common;

use common::*;
use dyne_split::error::ErrorCode;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::{OpGraph, OPERATORS};
use dyne_split::oprun::{infer, reads, sgd_step, NodeOperator};
use dyne_split::ops::{backward_pass, forward_pass, Operator};

#[test]
fn a_scatter_adds_in_the_order_of_the_edges() {
    // 3 places, 5 updates going to places 0, 2, 0, 0, 2; the numbers are chosen so that another order of the
    // additions gives another result
    let nodes = [node("ScatterND", &["x", "i", "u"], "y", &[str_attr("reduction", "add")])];
    let updates = [1e16, 3.0, 1.0, -1e16, 4.0];
    let constants = [int_tensor("i", &[5, 1], &[0, 2, 0, 0, 2]), tensor("u", &[5], &updates, true)];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[3], true), &[]).unwrap();
    let x = Tensor::new(Dtype::F64, vec![3], vec![1.0, 10.0, 0.5]).unwrap();
    let y = &infer(&g, &[x.clone()]).unwrap()[0];
    let place0 = ((1.0f64 + 1e16) + 1.0) + -1e16;
    assert_eq!(y.data, [place0, 10.0, (0.5 + 3.0) + 4.0]);
    // (the other order of the same three updates gives another number)
    assert_ne!(place0.to_bits(), (((1.0f64 + 1e16) + -1e16) + 1.0).to_bits());
    // each output element is a point; it reads its place of the data and its updates
    assert_eq!(g.points(), 3 + 3);
    assert_eq!(reads(&g, 0, 0).len(), 4);
    assert_eq!(reads(&g, 0, 1).len(), 1);
    let t = input(&[3], 1, true);
    check_split(&g, &[x], &[t]);
}

/// A graph network: 5 nodes with 4 numbers each, 7 directed edges stored in the model, 2 rounds. In each round
/// every edge computes a message from its two ends, the messages are added at the receiving node in the order of
/// the edges, and every node is updated from its value and its sum. `x` is `[5, 4]`, `y` is `[5, 2]`.
fn graph_network(wide: bool) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.7).collect::<Vec<_>>(), wide);
    let (src, dst) = ([0i64, 1, 2, 3, 4, 0, 2], [1i64, 2, 0, 0, 3, 3, 3]);
    let mut constants = vec![int_tensor("src", &[7], &src), int_tensor("dst", &[7], &dst), int_tensor("at", &[7, 1], &dst), tensor("zero", &[5, 4], &[0.0; 20], wide), w("wr", &[4, 2], 90)];
    let mut nodes = Vec::new();
    let mut h = "x".to_string();
    for round in 0..2u64 {
        let n = |s: &str| format!("{s}{round}");
        constants.extend([w(&n("wm"), &[8, 4], 10 + round), w(&n("bm"), &[4], 20 + round), w(&n("wu"), &[8, 4], 30 + round), w(&n("bu"), &[4], 40 + round)]);
        nodes.extend([
            node("Gather", &[&h, "src"], &n("from"), &[int_attr("axis", 0)]),
            node("Gather", &[&h, "dst"], &n("to"), &[int_attr("axis", 0)]),
            node("Concat", &[&n("from"), &n("to")], &n("ends"), &[int_attr("axis", 1)]),
            node("MatMul", &[&n("ends"), &n("wm")], &n("m0"), &[]),
            node("Add", &[&n("m0"), &n("bm")], &n("m1"), &[]),
            node("Tanh", &[&n("m1")], &n("msg"), &[]),
            node("ScatterND", &["zero", "at", &n("msg")], &n("sum"), &[str_attr("reduction", "add")]),
            node("Concat", &[&h, &n("sum")], &n("both"), &[int_attr("axis", 1)]),
            node("MatMul", &[&n("both"), &n("wu")], &n("u0"), &[]),
            node("Add", &[&n("u0"), &n("bu")], &n("u1"), &[]),
            node("Tanh", &[&n("u1")], &n("h"), &[]),
        ]);
        h = n("h");
    }
    nodes.push(node("MatMul", &[&h, "wr"], "y", &[]));
    model(&nodes, &constants, &[5, 4], wide)
}

#[test]
fn a_graph_network_split_has_the_bits_of_one_device() {
    for wide in [true, false] {
        let g = OpGraph::from_onnx(&graph_network(wide), &[]).unwrap();
        // Gather and Concat make no node; per round: messages (7 x 4), sums (5 x 4), updates (5 x 4)
        let ops: Vec<&str> = g.nodes.iter().map(|n| n.onnx_op.as_str()).collect();
        assert_eq!(ops, ["MatMul", "Add", "Tanh", "ScatterND", "MatMul", "Add", "Tanh", "MatMul", "Add", "Tanh", "ScatterND", "MatMul", "Add", "Tanh", "MatMul"]);
        assert_eq!(g.points(), 20 + 2 * (28 + 20 + 20) + 10);
        // the stored zeros the sums start from are a parameter like any stored tensor a node reads
        assert_eq!(g.params.len(), 1 + 1 + 2 * 4);
        let x = input(&[5, 4], 50, wide);
        let t = input(&[5, 2], 51, wide);
        check_split(&g, &[x.clone()], &[t.clone()]);
        if wide {
            check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-6);
        }
        // every node on its own device: the points of a node's row, in every round, go together; the messages
        // of an edge are computed where the edge's receiving node is
        let dst = [1usize, 2, 0, 0, 3, 3, 3];
        let mut device = vec![0usize; g.points()];
        for r in g.point_ranges() {
            let rows = g.values[r.value].dims[0];
            let width = r.len / rows;
            for p in 0..r.len {
                device[r.first + p] = if rows == 7 { dst[p / width] } else { p / width };
            }
        }
        let single = sgd_step(&g, &[x.clone()], &[t.clone()], 0.05).unwrap();
        let split = dyne_split::oprun::sgd_step_split(&g, &device, &[x.clone()], &[t.clone()], 0.05).unwrap();
        assert!(split.step.same_bits(&single));
        assert_eq!(split.devices, 5);
        // values travel along the edges only: node 4 sends to node 3 (edge 4 -> 3) and receives from nobody
        let sent = |a: usize, b: usize| split.forward_bytes[a * 5 + b];
        assert!(sent(4, 3) > 0);
        assert!((0..5).all(|a| sent(a, 4) == 0));
        // there is no edge between nodes 1 and 3 or between 1 and 4, in either direction
        assert_eq!((sent(1, 3), sent(3, 1), sent(1, 4)), (0, 0, 0));
    }
}

#[test]
fn edges_that_are_not_stored_are_refused() {
    // the positions of a ScatterND given at run time
    let nodes = [node("ScatterND", &["x", "at", "u"], "y", &[str_attr("reduction", "add")])];
    let constants = [tensor("u", &[2], &[1.0, 2.0], true)];
    let inputs = [Input { name: "x", int: false, dims: &[Some(3)] }, Input { name: "at", int: true, dims: &[Some(2), Some(1)] }];
    assert_eq!(OpGraph::from_onnx(&model_with(&nodes, &constants, &inputs, &["y"], true, 18), &[]).unwrap_err().code, ErrorCode::DynamicShape);
    // the indices of a Gather of computed values given at run time
    let nodes = [node("Relu", &["x"], "r", &[]), node("Gather", &["r", "at"], "y", &[])];
    assert_eq!(OpGraph::from_onnx(&model_with(&nodes, &[], &inputs, &["y"], true, 18), &[]).unwrap_err().code, ErrorCode::DynamicShape);
    // a reduction other than addition, and a position outside the tensor
    let fixed = |attrs: &[Vec<u8>], at: i64| {
        let nodes = [node("ScatterND", &["x", "at", "u"], "y", attrs)];
        OpGraph::from_onnx(&model(&nodes, &[tensor("u", &[2], &[1.0, 2.0], true), int_tensor("at", &[2, 1], &[0, at])], &[3], true), &[])
    };
    assert_eq!(fixed(&[str_attr("reduction", "mul")], 1).unwrap_err().code, ErrorCode::BadInput);
    assert_eq!(fixed(&[str_attr("reduction", "add")], 3).unwrap_err().code, ErrorCode::BadInput);
    assert!(fixed(&[str_attr("reduction", "add")], -1).is_ok());
}

#[test]
fn every_node_is_an_operator_of_the_common_interface() {
    // a convolution with a bias followed by a Softmax over the channels
    let (wv, bv) = (numbers(1, 2 * 3 * 2 * 2), numbers(2, 2));
    let nodes = [node("Conv", &["x", "w", "b"], "c", &[ints_attr("pads", &[1, 0, 0, 1])]), node("Softmax", &["c"], "y", &[int_attr("axis", 1)])];
    let g = OpGraph::from_onnx(&model(&nodes, &[tensor("w", &[2, 3, 2, 2], &wv, true), tensor("b", &[2], &bv, true)], &[1, 3, 3, 3], true), &[]).unwrap();
    let x = input(&[1, 3, 3, 3], 3, true);
    let conv = NodeOperator { graph: &g, node: 0 };
    assert_eq!(conv.op_type(), "Conv");
    let shapes: [&[usize]; 3] = [&[1, 3, 3, 3], &[2, 3, 2, 2], &[2]];
    assert_eq!(conv.output_shape(&shapes).unwrap(), [1, 2, 3, 3]);
    assert_eq!(conv.output_shape(&shapes[..2]).unwrap_err().code, ErrorCode::BadInput);
    // output (channel 0, row 0, column 0): the first kernel row is in the padding; 3 channels x 2 positions,
    // each with its weight, and the bias; in the order (channel, row, column), weight before input
    let mut seen = Vec::new();
    conv.reads(&shapes, 0, &mut |k, e| seen.push((k, e)));
    assert_eq!(seen, [(1, 2), (0, 0), (1, 3), (0, 1), (1, 6), (0, 9), (1, 7), (0, 10), (1, 10), (0, 18), (1, 11), (0, 19), (2, 0)]);
    // one multiply-add counts 2; the bias 1
    assert_eq!(conv.cost(&shapes, 0), (2 * 6 + 1, 4 * 6 + 1));
    // the forward pass of the interface, with the output's elements on three devices, gives the node's values
    let output_device: Vec<usize> = (0..18).map(|o| o % 3).collect();
    let input_device: [&[usize]; 3] = [&[0; 27], &[0; 24], &[0; 2]];
    let (shape, c, traffic) = forward_pass(&conv, g.format, &shapes, &[&x.data, &wv, &bv], &input_device, &output_device).unwrap();
    assert_eq!(shape, [1, 2, 3, 3]);
    assert!(traffic.total() > 0);
    let soft = NodeOperator { graph: &g, node: 1 };
    let (_, y, _) = forward_pass(&soft, g.format, &[&[1, 2, 3, 3]], &[&c], &[&output_device], &vec![0; 18]).unwrap();
    let whole = infer(&g, &[x.clone()]).unwrap();
    assert!(y.iter().zip(&whole[0].data).all(|(a, b)| a.to_bits() == b.to_bits()));
    // the Softmax over 2 channels reads its row once (2 elements), though it passes over it twice
    let mut row = Vec::new();
    soft.reads(&[&[1, 2, 3, 3]], 4, &mut |k, e| row.push((k, e)));
    assert_eq!(row, [(0, 4), (0, 13)]);
    // the backward pass of the interface gives the gradients of a training step: loss = mean((y - t)^2)
    let t = input(&[1, 2, 3, 3], 4, true);
    let gy: Vec<f64> = y.iter().zip(&t.data).map(|(a, b)| 2.0 * (a - b) / 18.0).collect();
    let (gc, _) = backward_pass(&soft, g.format, &[&[1, 2, 3, 3]], &[&c], &y, &gy, &[&output_device], &vec![0; 18]).unwrap();
    let (grads, _) = backward_pass(&conv, g.format, &shapes, &[&x.data, &wv, &bv], &c, &gc[0], &input_device, &output_device).unwrap();
    let step = sgd_step(&g, &[x], &[t], 0.0).unwrap();
    assert!(grads[1].iter().zip(&step.gradients[0].data).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(grads[2].iter().zip(&step.gradients[1].data).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn the_list_of_operators() {
    assert!(OPERATORS.windows(2).all(|w| w[0].op < w[1].op));
    // every operator of the list runs; all but Clip train
    assert!(OPERATORS.iter().all(|o| o.infer));
    assert_eq!(OPERATORS.iter().filter(|o| !o.train).map(|o| o.op).collect::<Vec<_>>(), ["Clip"]);
    for op in ["Conv", "BatchNormalization", "MaxPool", "AveragePool", "GlobalAveragePool", "Flatten", "Reshape", "Transpose", "Concat", "Softmax", "LayerNormalization", "Gelu", "Erf", "Mul", "Div", "Sub", "Sqrt", "Pow", "ReduceMean", "Gather", "ScatterND", "Slice", "Unsqueeze", "Squeeze", "Cast", "Constant"] {
        assert!(dyne_split::opgraph::reads("", op), "{op}");
    }
    assert!(!dyne_split::opgraph::reads("", "LSTM") && !dyne_split::opgraph::reads("com.example", "Conv"));
    // a model with a Clip runs and is refused by a training step, naming the operator
    let g = OpGraph::from_onnx(&model(&[node("Mul", &["x", "k"], "a", &[]), node("Clip", &["a"], "y", &[float_attr("min", -0.5), float_attr("max", 0.5)])], &[tensor("k", &[3], &[2.0, 2.0, 2.0], true)], &[3], true), &[]).unwrap();
    let x = Tensor::new(Dtype::F64, vec![3], vec![-1.0, 0.125, 1.0]).unwrap();
    assert_eq!(infer(&g, &[x.clone()]).unwrap()[0].data, [-0.5, 0.25, 0.5]);
    let e = sgd_step(&g, &[x.clone()], &[x], 0.1).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(e.to_json().contains("Clip"));
}

#[test]
fn a_dense_network_gives_the_bits_of_the_dense_entry() {
    // 3 -> 4 (Gemm, tanh) -> 2 (MatMul, Add): the same file read as a dense network and as a graph of operators
    let (w0, b0, w1, b1) = (numbers(1, 12), numbers(2, 4), numbers(3, 8), numbers(4, 2));
    let nodes = [node("Gemm", &["x", "w0", "b0"], "h", &[int_attr("transB", 1)]), node("Tanh", &["h"], "a", &[]), node("MatMul", &["a", "w1"], "m", &[]), node("Add", &["m", "b1"], "y", &[])];
    let constants = [tensor("w0", &[4, 3], &w0, true), tensor("b0", &[4], &b0, true), tensor("w1", &[4, 2], &w1, true), tensor("b1", &[2], &b1, true)];
    let dims = [Some(5), Some(3)];
    let bytes = model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &dims }], &["y"], true, 17);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let net = dyne_split::dense::Network::from_onnx(&bytes).unwrap();
    let rows: Vec<Vec<f64>> = (0..5).map(|s| numbers(10 + s, 3)).collect();
    let targets: Vec<Vec<f64>> = (0..5).map(|s| numbers(20 + s, 2)).collect();
    let x = Tensor::new(Dtype::F64, vec![5, 3], rows.concat()).unwrap();
    let t = Tensor::new(Dtype::F64, vec![5, 2], targets.concat()).unwrap();
    let y = infer(&g, &[x.clone()]).unwrap();
    let dense_y = dyne_split::dense::infer(&net, &rows).unwrap().concat();
    assert!(y[0].data.iter().zip(&dense_y).all(|(a, b)| a.to_bits() == b.to_bits()));
    // one training step: the same loss, gradients and weights
    let step = sgd_step(&g, &[x], &[t], 0.05).unwrap();
    let dense_step = dyne_split::train::sgd_step(&net, &rows, &targets, 0.05).unwrap();
    assert_eq!(step.loss.to_bits(), dense_step.loss.to_bits());
    let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits());
    // w0 is stored [outputs][inputs] as the dense entry keeps it; w1 is stored [inputs][outputs]
    assert!(same(&step.gradients[0].data, &dense_step.gradients.layers[0].w));
    assert!(same(&step.gradients[1].data, &dense_step.gradients.layers[0].bias));
    assert!(same(&step.updated[3].data, &dense_step.updated.layers[1].bias));
    for i in 0..2 {
        for j in 0..4 {
            assert_eq!(step.updated[2].data[j * 2 + i].to_bits(), dense_step.updated.layers[1].w[i * 4 + j].to_bits());
        }
    }
}
