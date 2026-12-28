//! Operators that are taken apart when a model is read (Gelu, LayerNormalization, ReduceSumSquare), and
//! Greater, Max and Min (issue #561).
//!
//! The models are built in the tests; values are computed by hand in the stated order.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::onnx_ops::{scan_bytes, status, Status};
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::{Binary, Op, OpGraph, Unary};
use dyne_split::oprun::infer;

fn graph(nodes: &[Vec<u8>], constants: &[Vec<u8>], x_dims: &[usize]) -> OpGraph {
    OpGraph::from_onnx(&model(nodes, constants, x_dims, true), &[]).unwrap()
}

#[test]
fn gelu_and_layer_normalisation_become_basic_operators() {
    // Gelu: Div by sqrt(2), Erf, Add 1, Mul 0.5, Mul x: five element-by-element nodes, no node of its own
    let g = graph(&[node("Gelu", &["x"], "y", &[])], &[], &[2, 3]);
    let kinds: Vec<String> = g.nodes.iter().map(|n| match &n.op {
        Op::Unary { f, .. } => format!("{f:?}"),
        Op::Binary { f, .. } => format!("{f:?}"),
        _ => "other".to_string(),
    }).collect();
    assert_eq!(kinds, ["Div", "Erf", "Add", "Mul", "Mul"]);
    assert!(g.nodes.iter().all(|n| n.onnx_op == "Gelu"));
    // the points are the inputs only: every step is computed where its input element is
    assert_eq!(g.points(), 6);
    let x = input(&[2, 3], 1, true);
    let y = infer(&g, &[x.clone()]).unwrap();
    for e in 0..6 {
        let v = x.data[e];
        let want = v * (0.5 * (1.0 + dyne_split::num::erf(v / 2.0f64.sqrt())));
        assert_eq!(y[0].data[e].to_bits(), want.to_bits());
    }
    // the same model written out by hand gives the same graph of operations and the same bits
    let two = node("Constant", &[], "root", &[tensor_attr("value", &tensor("", &[], &[2.0f64.sqrt()], true))]);
    let half = node("Constant", &[], "half", &[tensor_attr("value", &tensor("", &[], &[0.5], true))]);
    let one = node("Constant", &[], "one", &[tensor_attr("value", &tensor("", &[], &[1.0], true))]);
    let written = graph(&[two, half, one, node("Div", &["x", "root"], "a", &[]), node("Erf", &["a"], "b", &[]), node("Add", &["one", "b"], "c", &[]), node("Mul", &["half", "c"], "d", &[]), node("Mul", &["x", "d"], "y", &[])], &[], &[2, 3]);
    assert!(same_bits(&infer(&written, &[x.clone()]).unwrap(), &y));
    // the approximation with tanh has a Tanh node and no Erf
    let approximate = graph(&[node("Gelu", &["x"], "y", &[str_attr("approximate", "tanh")])], &[], &[2, 3]);
    assert!(approximate.nodes.iter().any(|n| matches!(n.op, Op::Unary { f: Unary::Tanh, .. })));
    assert!(!approximate.nodes.iter().any(|n| matches!(n.op, Op::Unary { f: Unary::Erf, .. })));

    // LayerNormalization: two means over the row (points), the rest element by element
    let ln = graph(&[node("LayerNormalization", &["x", "s", "b"], "y", &[])], &[tensor("s", &[3], &numbers_in(2, 3, 0.5, 1.5), true), tensor("b", &[3], &numbers(3, 3), true)], &[2, 3]);
    assert_eq!(ln.nodes.iter().filter(|n| matches!(n.op, Op::Reduce { mean: true, .. })).count(), 2);
    assert!(ln.nodes.iter().any(|n| matches!(n.op, Op::Unary { f: Unary::Sqrt, .. })));
    assert!(ln.nodes.iter().any(|n| matches!(n.op, Op::Binary { f: Binary::Div, .. })));
    // points: 6 inputs, and per row its mean and its variance
    assert_eq!(ln.points(), 6 + 2 + 2);
    let t = input(&[2, 3], 4, true);
    check_split(&ln, &[x.clone()], &[t.clone()]);
    check_gradients(&ln, &[x.clone()], &[t.clone()], 1e-6, 1e-6);
    let trained = graph(&[node("Mul", &["x", "k"], "a", &[]), node("Gelu", &["a"], "y", &[])], &[tensor("k", &[2, 3], &numbers_in(5, 6, 0.5, 1.5), true)], &[2, 3]);
    check_split(&trained, &[x.clone()], &[t.clone()]);
    check_gradients(&trained, &[x], &[t], 1e-6, 1e-7);

    // the coverage says which operators are taken apart
    assert_eq!((status("", "Gelu"), status("", "LayerNormalization"), status("", "ReduceSumSquare")), (Status::Decomposed, Status::Decomposed, Status::Decomposed));
    assert_eq!((status("", "Conv"), status("", "Clip"), status("", "Softmax")), (Status::OwnTraining, Status::OwnInference, Status::OwnTraining));
    let coverage = scan_bytes(&model(&[node("Gelu", &["x"], "a", &[]), node("Relu", &["a"], "y", &[])], &[], &[2, 3], true)).unwrap();
    let statuses: Vec<(&str, Status)> = coverage.ops.iter().map(|o| (o.op.as_str(), o.status)).collect();
    assert_eq!(statuses, [("Gelu", Status::Decomposed), ("Relu", Status::OwnTraining)]);
    // a decomposed operator is supported, for inference and for training
    assert!(coverage.ops.iter().all(|o| o.supported && o.training));
}

#[test]
fn greater_max_min_and_the_sum_of_squares_by_hand() {
    let x = Tensor::new(Dtype::F64, vec![2, 3], vec![1.0, -2.0, 3.0, -4.0, 5.0, 0.5]).unwrap();
    let k = [0.5, 0.5, 4.0];
    let constants = [tensor("k", &[3], &k, true), tensor("m", &[2, 3], &[0.0, -3.0, 3.0, 9.0, 9.0, 0.25], true), tensor("one", &[], &[1.0], true), tensor("zero", &[], &[0.0], true)];
    let run = |nodes: &[Vec<u8>]| infer(&graph(nodes, &constants, &[2, 3]), &[x.clone()]).unwrap().remove(0);
    // Max and Min of three operands, with broadcasting
    assert_eq!(run(&[node("Max", &["x", "k", "m"], "y", &[])]).data, [1.0, 0.5, 4.0, 9.0, 9.0, 4.0]);
    assert_eq!(run(&[node("Min", &["x", "k", "m"], "y", &[])]).data, [0.0, -3.0, 3.0, -4.0, 0.5, 0.25]);
    // the sum of the squares over the last axis: ((0 + a*a) + b*b) + c*c
    let squares = run(&[node("ReduceSumSquare", &["x"], "y", &[ints_attr("axes", &[1]), int_attr("keepdims", 0)])]);
    assert_eq!(squares.dims, [2]);
    assert_eq!(squares.data, [((0.0 + 1.0) + 4.0) + 9.0, ((0.0 + 16.0) + 25.0) + 0.25]);
    // a guard as exported normalisations have it: where x is greater than 0 take x, else 1
    let guarded = run(&[node("Greater", &["x", "zero"], "positive", &[]), node("Where", &["positive", "x", "one"], "y", &[])]);
    assert_eq!(guarded.data, [1.0, 1.0, 3.0, 1.0, 5.0, 0.5]);

    // trained: the gradient of a Max or Min goes to the operand that was taken; behind a weight on each side
    let t = input(&[2, 3], 1, true);
    for op in ["Max", "Min"] {
        let g = graph(&[node("Mul", &["x", "k"], "a", &[]), node("Mul", &["x", "m"], "b", &[]), node(op, &["a", "b"], "y", &[])], &constants[..2], &[2, 3]);
        check_split(&g, &[x.clone()], &[t.clone()]);
        check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-7);
    }
    let g = graph(&[node("Mul", &["x", "k"], "a", &[]), node("ReduceSumSquare", &["a"], "s", &[ints_attr("axes", &[1])]), node("Greater", &["s", "one"], "big", &[]), node("Where", &["big", "s", "one"], "y", &[])], &constants, &[2, 3]);
    let t = input(&[2, 1], 2, true);
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
}
