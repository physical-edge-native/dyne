//! Softmax, normalisation over a layer, Gelu, Erf, the element-by-element and the shape operators, and a small
//! transformer encoder built from them: one device and split, inference and a training step (issue #561).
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
use dyne_split::opgraph::{Format, OpGraph};
use dyne_split::num as math;
use dyne_split::oprun::{infer, sgd_step};

fn graph(nodes: &[Vec<u8>], constants: &[Vec<u8>], x_dims: &[usize]) -> OpGraph {
    OpGraph::from_onnx(&model(nodes, constants, x_dims, true), &[]).unwrap()
}

fn scalar(name: &str, v: f64) -> Vec<u8> {
    node("Constant", &[], name, &[tensor_attr("value", &tensor("", &[], &[v], true))])
}

#[test]
fn softmax_by_hand() {
    // rows along the last axis: exp(x - largest), added in index order, then one division each
    let g = graph(&[node("Softmax", &["x"], "y", &[])], &[], &[2, 3, 4]);
    let x = input(&[2, 3, 4], 1, true);
    let y = &infer(&g, &[x.clone()]).unwrap()[0];
    for row in 0..6 {
        let r = &x.data[row * 4..row * 4 + 4];
        let largest = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = r.iter().map(|v| math::exp(v - largest)).collect();
        let sum = ((0.0 + e[0]) + e[1] + e[2]) + e[3];
        for k in 0..4 {
            assert_eq!(y.data[row * 4 + k].to_bits(), (e[k] / sum).to_bits());
        }
    }
    // along a middle axis: the row of element (n, c, k) is (n, 0..3, k)
    let mid = graph(&[node("Softmax", &["x"], "y", &[int_attr("axis", 1)])], &[], &[2, 3, 4]);
    let ym = &infer(&mid, &[x.clone()]).unwrap()[0];
    for n in 0..2 {
        for k in 0..4 {
            let r: Vec<f64> = (0..3).map(|c| x.data[(n * 3 + c) * 4 + k]).collect();
            let largest = r.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = r.iter().map(|v| math::exp(v - largest)).collect();
            let sum = (0.0 + e[0]) + e[1] + e[2];
            for c in 0..3 {
                assert_eq!(ym.data[(n * 3 + c) * 4 + k].to_bits(), (e[c] / sum).to_bits());
            }
        }
    }
    // before version 13 of the operator set, the row is everything from the axis (default 1) on
    let dims = [Some(2), Some(3), Some(4)];
    let old = OpGraph::from_onnx(&model_with(&[node("Softmax", &["x"], "y", &[])], &[], &[Input { name: "x", int: false, dims: &dims }], &["y"], true, 11), &[]).unwrap();
    let yo = &infer(&old, &[x.clone()]).unwrap()[0];
    for n in 0..2 {
        let total: f64 = yo.data[n * 12..(n + 1) * 12].iter().sum();
        assert!((total - 1.0).abs() < 1e-12);
    }
    // a model without parameters trains nothing; in front of a weight the gradient is the slope
    let weighted = graph(&[node("Mul", &["x", "s"], "xs", &[]), node("Softmax", &["xs"], "y", &[])], &[tensor("s", &[4], &numbers(2, 4), true)], &[2, 3, 4]);
    let t = input(&[2, 3, 4], 3, true);
    check_split(&weighted, &[x.clone()], &[t.clone()]);
    check_gradients(&weighted, &[x], &[t], 1e-6, 1e-7);
}

#[test]
fn layer_normalisation_by_hand() {
    let (scale, bias) = (numbers_in(1, 4, 0.5, 1.5), numbers(2, 4));
    let g = graph(&[node("LayerNormalization", &["x", "s", "b"], "y", &[float_attr("epsilon", 1e-3)])], &[tensor("s", &[4], &scale, true), tensor("b", &[4], &bias, true)], &[3, 4]);
    let x = input(&[3, 4], 3, true);
    let y = &infer(&g, &[x.clone()]).unwrap()[0];
    let eps = f64::from(1e-3f32);
    for row in 0..3 {
        let r = &x.data[row * 4..row * 4 + 4];
        let mean = (((0.0 + r[0]) + r[1]) + r[2] + r[3]) / 4.0;
        let d: Vec<f64> = r.iter().map(|v| v - mean).collect();
        let var = (((0.0 + d[0] * d[0]) + d[1] * d[1]) + d[2] * d[2] + d[3] * d[3]) / 4.0;
        let sd = (var + eps).sqrt();
        for k in 0..4 {
            assert_eq!(y.data[row * 4 + k].to_bits(), (d[k] / sd * scale[k] + bias[k]).to_bits());
        }
    }
    // over the last two axes, with a weight in front so that the gradient through the rows is checked
    let wide_rows = graph(
        &[node("Mul", &["x", "m"], "xm", &[]), node("LayerNormalization", &["xm", "s", "b"], "y", &[int_attr("axis", 1)])],
        &[tensor("m", &[2, 3, 4], &numbers_in(4, 24, 0.5, 1.5), true), tensor("s", &[3, 4], &numbers_in(5, 12, 0.5, 1.5), true), tensor("b", &[3, 4], &numbers(6, 12), true)],
        &[2, 3, 4],
    );
    let (x2, t2) = (input(&[2, 3, 4], 7, true), input(&[2, 3, 4], 8, true));
    check_split(&wide_rows, &[x2.clone()], &[t2.clone()]);
    check_gradients(&wide_rows, &[x2], &[t2], 1e-6, 1e-6);
    let t = input(&[3, 4], 9, true);
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
}

#[test]
fn element_by_element_operators_by_hand() {
    let x = input(&[2, 3], 1, true);
    let k = numbers_in(2, 3, 0.5, 1.5);
    let one = |op: &str, attrs: &[Vec<u8>]| infer(&graph(&[node(op, &["x"], "y", attrs)], &[], &[2, 3]), &[x.clone()]).unwrap()[0].data.clone();
    let two = |op: &str, swap: bool| {
        let operands = if swap { ["k", "x"] } else { ["x", "k"] };
        infer(&graph(&[node(op, &operands, "y", &[])], &[tensor("k", &[3], &k, true)], &[2, 3]), &[x.clone()]).unwrap()[0].data.clone()
    };
    let by_element = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> { (0..6).map(|e| f(x.data[e], k[e % 3])).collect() };
    let bits = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits());
    assert!(bits(&two("Sub", false), &by_element(&|a, b| a - b)));
    assert!(bits(&two("Sub", true), &by_element(&|a, b| b - a)));
    assert!(bits(&two("Mul", false), &by_element(&|a, b| a * b)));
    assert!(bits(&two("Div", false), &by_element(&|a, b| a / b)));
    assert!(bits(&two("Div", true), &by_element(&|a, b| b / a)));
    assert!(bits(&two("Pow", true), &by_element(&|a, b| libm::pow(b, a))));
    assert!(bits(&one("Erf", &[]), &x.data.iter().map(|&v| math::erf(v)).collect::<Vec<_>>()));
    assert!(bits(&one("Gelu", &[]), &x.data.iter().map(|&v| 0.5 * v * (1.0 + math::erf(v / std::f64::consts::SQRT_2))).collect::<Vec<_>>()));
    let approximate = one("Gelu", &[str_attr("approximate", "tanh")]);
    let exact = one("Gelu", &[]);
    assert!(approximate.iter().zip(&exact).all(|(a, b)| (a - b).abs() < 2e-3 && a.to_bits() != b.to_bits()));
    // the square root of the squares
    let root = graph(&[node("Mul", &["x", "x"], "sq", &[]), node("Sqrt", &["sq"], "y", &[])], &[], &[2, 3]);
    assert!(bits(&infer(&root, &[x.clone()]).unwrap()[0].data, &x.data.iter().map(|&v| (v * v).sqrt()).collect::<Vec<_>>()));
    // the means over an axis, kept or dropped, and over everything
    let mean = |attrs: &[Vec<u8>]| infer(&graph(&[node("ReduceMean", &["x"], "y", attrs)], &[], &[2, 3]), &[x.clone()]).unwrap().remove(0);
    let rows = mean(&[ints_attr("axes", &[1])]);
    assert_eq!(rows.dims, [2, 1]);
    assert_eq!(rows.data[1].to_bits(), ((((0.0 + x.data[3]) + x.data[4]) + x.data[5]) / 3.0).to_bits());
    let columns = mean(&[ints_attr("axes", &[0]), int_attr("keepdims", 0)]);
    assert_eq!(columns.dims, [3]);
    assert_eq!(columns.data[2].to_bits(), (((0.0 + x.data[2]) + x.data[5]) / 2.0).to_bits());
    let all = mean(&[]);
    assert_eq!(all.dims, [1, 1]);
    assert_eq!(all.data[0].to_bits(), (x.data.iter().fold(0.0, |s, v| s + v) / 6.0).to_bits());
    // from version 18 the axes are an input
    let dims = [Some(2), Some(3)];
    let by_input = OpGraph::from_onnx(&model_with(&[node("ReduceSum", &["x", "axes"], "y", &[])], &[int_tensor("axes", &[1], &[-1])], &[Input { name: "x", int: false, dims: &dims }], &["y"], true, 18), &[]).unwrap();
    assert_eq!(infer(&by_input, &[x.clone()]).unwrap()[0].data[0].to_bits(), (((0.0 + x.data[0]) + x.data[1]) + x.data[2]).to_bits());
}

#[test]
fn element_by_element_operators_train() {
    // every operator between two weights, so that both sides of each are checked against the slope of the loss
    let positive = input(&[2, 3], 1, true);
    let x = Tensor::new(Dtype::F64, vec![2, 3], positive.data.iter().map(|v| 1.5 + 0.5 * v).collect()).unwrap();
    let t = input(&[2, 3], 2, true);
    let c = |seed: u64| tensor(&format!("k{seed}"), &[2, 3], &numbers_in(seed, 6, 0.5, 1.5), true);
    for op in ["Sub", "Mul", "Div"] {
        for swap in [false, true] {
            let operands = if swap { ["k4", "a"] } else { ["a", "k4"] };
            let g = graph(&[node("Mul", &["x", "k3"], "a", &[]), node(op, &operands, "y", &[])], &[c(3), c(4)], &[2, 3]);
            check_split(&g, &[x.clone()], &[t.clone()]);
            check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-7);
        }
    }
    for (op, attrs) in [("Erf", vec![]), ("Gelu", vec![]), ("Gelu", vec![str_attr("approximate", "tanh")]), ("Sqrt", vec![]), ("Tanh", vec![]), ("Sigmoid", vec![]), ("Elu", vec![float_attr("alpha", 0.5)]), ("LeakyRelu", vec![])] {
        // x - 1.2 has both signs except for Sqrt, which gets the positive x
        let shift = if op == "Sqrt" { 0.0 } else { 1.2 };
        let g = graph(&[scalar("shift", shift), node("Sub", &["x", "shift"], "xs", &[]), node("Mul", &["xs", "k3"], "a", &[]), node(op, &["a"], "y", &attrs)], &[c(3)], &[2, 3]);
        check_split(&g, &[x.clone()], &[t.clone()]);
        check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-7);
    }
    // a power: the base is trained through; a stored exponent is a constant and stays as it is
    let g = graph(&[node("Mul", &["x", "k3"], "a", &[]), node("Pow", &["a", "p"], "y", &[])], &[c(3), tensor("p", &[], &[2.5], true)], &[2, 3]);
    assert_eq!(g.params.len(), 1);
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-7);
    // means and sums over axes
    for (op, attrs) in [("ReduceMean", vec![ints_attr("axes", &[1])]), ("ReduceSum", vec![ints_attr("axes", &[0]), int_attr("keepdims", 0)])] {
        let g = OpGraph::from_onnx(&model_with(&[node("Mul", &["x", "k3"], "a", &[]), node(op, &["a"], "y", &attrs)], &[c(3)], &[Input { name: "x", int: false, dims: &[Some(2), Some(3)] }], &["y"], true, 12), &[]).unwrap();
        let target = input(&g.values[g.outputs[0]].dims.clone(), 5, true);
        check_split(&g, &[x.clone()], &[target.clone()]);
        check_gradients(&g, &[x.clone()], &[target], 1e-6, 1e-7);
    }
}

#[test]
fn operators_that_move_elements_make_no_node() {
    // x is [2, 3, 4] holding 0..24
    let x = Tensor::new(Dtype::F64, vec![2, 3, 4], (0..24).map(f64::from).collect()).unwrap();
    let run = |nodes: &[Vec<u8>], constants: &[Vec<u8>]| {
        let g = graph(nodes, constants, &[2, 3, 4]);
        assert!(g.nodes.is_empty(), "a node was made");
        assert_eq!(g.points(), 24);
        infer(&g, &[x.clone()]).unwrap().remove(0)
    };
    let ints = |name: &str, v: &[i64]| int_tensor(name, &[v.len()], v);
    // Slice: rows 1..3 of axis 1 backwards, every second column
    let s = run(&[node("Slice", &["x", "st", "en", "ax", "sp"], "y", &[])], &[ints("st", &[2, 0]), ints("en", &[0, 4]), ints("ax", &[1, -1]), ints("sp", &[-1, 2])]);
    assert_eq!(s.dims, [2, 2, 2]);
    assert_eq!(s.data, [8.0, 10.0, 4.0, 6.0, 20.0, 22.0, 16.0, 18.0]);
    // Transpose with the default (all axes reversed)
    let t = run(&[node("Transpose", &["x"], "y", &[])], &[]);
    assert_eq!(t.dims, [4, 3, 2]);
    assert_eq!(&t.data[..6], [0.0, 12.0, 4.0, 16.0, 8.0, 20.0]);
    // Gather of stored indices along the last axis, negative indices from the end
    let gathered = run(&[node("Gather", &["x", "i"], "y", &[int_attr("axis", 2)])], &[ints("i", &[3, -4])]);
    assert_eq!(gathered.dims, [2, 3, 2]);
    assert_eq!(&gathered.data[..4], [3.0, 0.0, 7.0, 4.0]);
    // Unsqueeze, Squeeze, Concat, Flatten, Reshape, Identity, Cast in a row
    let chain = run(
        &[
            node("Unsqueeze", &["x", "a0"], "u", &[]),
            node("Concat", &["u", "u"], "c", &[int_attr("axis", 0)]),
            node("Slice", &["c", "one", "two", "zero"], "sl", &[]),
            node("Squeeze", &["sl", "a0"], "sq", &[]),
            node("Flatten", &["sq"], "f", &[int_attr("axis", 2)]),
            node("Reshape", &["f", "shape"], "r", &[]),
            node("Identity", &["r"], "id", &[]),
            node("Cast", &["id"], "y", &[int_attr("to", 11)]),
        ],
        &[ints("a0", &[0]), ints("zero", &[0]), ints("one", &[1]), ints("two", &[2]), ints("shape", &[0, -1])],
    );
    assert_eq!(chain.dims, [6, 4]);
    assert_eq!(chain.data, x.data);
    // ScatterND without a reduction replaces whole slices; the later of two updates of one place stays
    let scattered = run(
        &[node("ScatterND", &["x", "i", "u"], "y", &[])],
        &[int_tensor("i", &[3, 2], &[0, 1, 1, 2, 0, 1]), tensor("u", &[3, 4], &(100..112).map(f64::from).collect::<Vec<_>>(), true)],
    );
    assert_eq!(&scattered.data[4..8], [108.0, 109.0, 110.0, 111.0]);
    assert_eq!(&scattered.data[20..24], [104.0, 105.0, 106.0, 107.0]);
    assert_eq!(&scattered.data[..4], [0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn constants_computed_from_constants_are_stored() {
    // y = x / sqrt(2 * 8): the divisor is computed when the model is read
    let g = graph(&[scalar("two", 2.0), scalar("eight", 8.0), node("Mul", &["two", "eight"], "p", &[]), node("Sqrt", &["p"], "r", &[]), node("Div", &["x", "r"], "y", &[])], &[], &[3]);
    assert_eq!(g.nodes.len(), 1);
    assert!(g.params.is_empty());
    let y = infer(&g, &[Tensor::new(Dtype::F64, vec![3], vec![4.0, -8.0, 1.0]).unwrap()]).unwrap();
    assert_eq!(y[0].data, [1.0, -2.0, 0.25]);
    // whole numbers cast to the model's format
    let cast = graph(&[node("Cast", &["n"], "f", &[int_attr("to", 11)]), node("Mul", &["x", "f"], "y", &[])], &[int_tensor("n", &[3], &[1, 2, 3])], &[3]);
    assert_eq!(infer(&cast, &[Tensor::new(Dtype::F64, vec![3], vec![4.0, -8.0, 1.0]).unwrap()]).unwrap()[0].data, [4.0, -16.0, 3.0]);
    // a model that mixes 32-bit and 64-bit numbers cannot be split exactly
    let mixed = model(&[node("Mul", &["x", "k"], "y", &[])], &[tensor("k", &[3], &[1.0, 2.0, 3.0], false)], &[3], true);
    assert_eq!(OpGraph::from_onnx(&mixed, &[]).unwrap_err().code, ErrorCode::ModeUnsupported);
}

/// A transformer encoder layer over `tokens` tokens of 8 numbers with 2 heads, then the mean over the tokens and
/// a dense layer with a `Softmax`: `x` is `[1, tokens, 8]`, `y` is `[1, 3]`. The first normalisation is the
/// operator, the second is written out with `ReduceMean`, `Sub`, `Pow`, `Sqrt` and `Div`; the first activation is
/// `Gelu`, written out with `Erf` if `erf_form`.
fn encoder(tokens: usize, wide: bool, erf_form: bool) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.5).collect::<Vec<_>>(), wide);
    let ones = |name: &str, n: usize, seed: u64| tensor(name, &[n], &numbers_in(seed, n, 0.8, 1.2), wide);
    let constant = |name: &str, v: f64| node("Constant", &[], name, &[tensor_attr("value", &tensor("", &[], &[v], wide))]);
    let split_shape = [1, tokens as i64, 2, 4];
    let mut nodes = vec![
        node("Add", &["x", "pos"], "h0", &[]),
        // attention: queries, keys and values of 2 heads of 4 numbers
        node("MatMul", &["h0", "wq"], "q0", &[]),
        node("Add", &["q0", "bq"], "q1", &[]),
        node("MatMul", &["h0", "wk"], "k0", &[]),
        node("Add", &["k0", "bk"], "k1", &[]),
        node("MatMul", &["h0", "wv"], "v0", &[]),
        node("Add", &["v0", "bv"], "v1", &[]),
        node("Reshape", &["q1", "heads"], "q2", &[]),
        node("Reshape", &["k1", "heads"], "k2", &[]),
        node("Reshape", &["v1", "heads"], "v2", &[]),
        node("Transpose", &["q2"], "q", &[ints_attr("perm", &[0, 2, 1, 3])]),
        node("Transpose", &["k2"], "kt", &[ints_attr("perm", &[0, 2, 3, 1])]),
        node("Transpose", &["v2"], "v", &[ints_attr("perm", &[0, 2, 1, 3])]),
        node("MatMul", &["q", "kt"], "s0", &[]),
        constant("scale", 2.0),
        node("Div", &["s0", "scale"], "s1", &[]),
        node("Softmax", &["s1"], "att", &[int_attr("axis", -1)]),
        node("MatMul", &["att", "v"], "c0", &[]),
        node("Transpose", &["c0"], "c1", &[ints_attr("perm", &[0, 2, 1, 3])]),
        node("Reshape", &["c1", "joined"], "c2", &[]),
        node("MatMul", &["c2", "wo"], "o0", &[]),
        node("Add", &["o0", "bo"], "o1", &[]),
        node("Add", &["h0", "o1"], "r1", &[]),
        node("LayerNormalization", &["r1", "g1", "e1"], "n1", &[]),
        // feed-forward
        node("MatMul", &["n1", "w1"], "f0", &[]),
        node("Add", &["f0", "b1"], "f1", &[]),
    ];
    if erf_form {
        nodes.extend([constant("root2", std::f64::consts::SQRT_2), constant("half", 0.5), constant("one", 1.0)]);
        nodes.extend([node("Div", &["f1", "root2"], "g0", &[]), node("Erf", &["g0"], "g1e", &[]), node("Add", &["g1e", "one"], "g2", &[]), node("Mul", &["f1", "g2"], "g3", &[]), node("Mul", &["g3", "half"], "f2", &[])]);
    } else {
        nodes.push(node("Gelu", &["f1"], "f2", &[]));
    }
    nodes.extend([
        node("MatMul", &["f2", "w2"], "f3", &[]),
        node("Add", &["f3", "b2"], "f4", &[]),
        node("Add", &["n1", "f4"], "r2", &[]),
        // the second normalisation, written out
        node("ReduceMean", &["r2"], "m", &[ints_attr("axes", &[-1])]),
        node("Sub", &["r2", "m"], "d", &[]),
        constant("two", 2.0),
        node("Pow", &["d", "two"], "d2", &[]),
        node("ReduceMean", &["d2"], "var", &[ints_attr("axes", &[-1])]),
        constant("eps", 1e-5),
        node("Add", &["var", "eps"], "ve", &[]),
        node("Sqrt", &["ve"], "sd", &[]),
        node("Div", &["d", "sd"], "nd", &[]),
        node("Mul", &["nd", "g2n"], "ng", &[]),
        node("Add", &["ng", "e2"], "n2", &[]),
        // the mean over the tokens, a dense layer, Softmax
        node("ReduceMean", &["n2"], "pooled", &[ints_attr("axes", &[1]), int_attr("keepdims", 0)]),
        node("Gemm", &["pooled", "wc", "bc"], "logits", &[int_attr("transB", 1)]),
        node("Softmax", &["logits"], "y", &[]),
    ]);
    let constants = vec![
        w("pos", &[tokens, 8], 1),
        w("wq", &[8, 8], 2),
        w("bq", &[8], 3),
        w("wk", &[8, 8], 4),
        w("bk", &[8], 5),
        w("wv", &[8, 8], 6),
        w("bv", &[8], 7),
        w("wo", &[8, 8], 8),
        w("bo", &[8], 9),
        ones("g1", 8, 10),
        w("e1", &[8], 11),
        w("w1", &[8, 16], 12),
        w("b1", &[16], 13),
        w("w2", &[16, 8], 14),
        w("b2", &[8], 15),
        ones("g2n", 8, 16),
        w("e2", &[8], 17),
        w("wc", &[3, 8], 18),
        w("bc", &[3], 19),
        int_tensor("heads", &[4], &split_shape),
        int_tensor("joined", &[3], &[1, tokens as i64, 8]),
    ];
    let dims = [Some(1), Some(tokens), Some(8)];
    model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &dims }], &["y"], wide, 17_u64.max(if erf_form { 17 } else { 20 }))
}

#[test]
fn a_transformer_encoder_split_has_the_bits_of_one_device() {
    for (wide, erf_form) in [(true, false), (true, true), (false, false)] {
        let g = OpGraph::from_onnx(&encoder(4, wide, erf_form), &[]).unwrap();
        assert_eq!(g.format, if wide { Format::F64 } else { Format::F32 });
        // the weights are trained; the constants of the formulas (2, 1e-5, sqrt(2), ...) are not
        assert_eq!(g.params.len(), 19);
        let x = input(&[1, 4, 8], 30, wide);
        let t = input(&[1, 3], 31, wide);
        let y = check_split(&g, &[x.clone()], &[t.clone()]);
        // the output is a Softmax: positive numbers that add up to 1
        assert!(y[0].data.iter().all(|&v| v > 0.0) && (y[0].data.iter().sum::<f64>() - 1.0).abs() < 1e-6);
        if wide {
            check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-6);
            let step = sgd_step(&g, &[x.clone()], &[t.clone()], 1e-2).unwrap();
            assert!(sgd_step(&step.apply(&g), &[x], &[t], 0.0).unwrap().loss < step.loss);
        }
    }
    // Gelu written out with Erf is the same function as the operator: the same bits here, because the written-out
    // form multiplies in the order (x * (1 + erf(x / sqrt(2)))) * 0.5 and the operator in the order
    // (0.5 * x) * (1 + erf(x / sqrt(2))), and halving is exact
    let (a, b) = (OpGraph::from_onnx(&encoder(4, true, false), &[]).unwrap(), OpGraph::from_onnx(&encoder(4, true, true), &[]).unwrap());
    let x = input(&[1, 4, 8], 30, true);
    assert!(same_bits(&infer(&a, &[x.clone()]).unwrap(), &infer(&b, &[x]).unwrap()));
}

#[test]
fn the_rows_of_an_attention_are_points() {
    // 3 tokens: the scores are [1, 2 heads, 3, 3]; each of their 18 elements, and each of the 18 elements of the
    // Softmax over them, is a point of its own, so the row of a token can be placed with the token
    let g = OpGraph::from_onnx(&encoder(3, true, false), &[]).unwrap();
    let ranges = g.point_ranges();
    let softmax: Vec<_> = ranges.iter().filter(|r| r.node.map_or(false, |k| g.nodes[k].onnx_op == "Softmax")).collect();
    assert_eq!(softmax.iter().map(|r| r.len).collect::<Vec<_>>(), [18, 3]);
    // every token on its own device: all points whose value has a token axis go to that token's device
    let mut device = vec![0usize; g.points()];
    for r in &ranges {
        let dims = &g.values[r.value].dims;
        for p in 0..r.len {
            device[r.first + p] = match dims[..] {
                // [1, tokens, width] and [1, heads, tokens, anything]: the token is the row
                [1, 3, w] => p / w,
                [1, 2, 3, w] => p / w % 3,
                _ => 0,
            };
        }
    }
    let x = input(&[1, 3, 8], 40, true);
    let t = input(&[1, 3], 41, true);
    let single = infer(&g, &[x.clone()]).unwrap();
    let run = dyne_split::oprun::infer_split(&g, &device, &[x.clone()]).unwrap();
    assert!(same_bits(&run.outputs, &single));
    assert_eq!(run.devices, 3);
    // every token reads every other token (keys and values), so every pair of devices exchanges values both ways
    for a in 0..3 {
        for b in 0..3 {
            assert_eq!(run.bytes[a * 3 + b] > 0, a != b, "devices {a} and {b}");
        }
    }
    let step = dyne_split::oprun::sgd_step_split(&g, &device, &[x.clone()], &[t.clone()], 0.01).unwrap();
    assert!(step.step.same_bits(&sgd_step(&g, &[x], &[t], 0.01).unwrap()));
}

#[test]
fn an_embedding_is_read_by_indices_given_at_run_time() {
    // tokens [2, 3] (whole numbers) -> rows of a table [5, 4] -> mean over the tokens -> dense layer
    let table = numbers(1, 20);
    let nodes = [node("Gather", &["table", "tokens"], "e", &[]), node("ReduceMean", &["e"], "m", &[ints_attr("axes", &[1]), int_attr("keepdims", 0)]), node("Gemm", &["m", "w"], "y", &[int_attr("transB", 1)])];
    let constants = [tensor("table", &[5, 4], &table, true), tensor("w", &[2, 4], &numbers(2, 8), true)];
    let bytes = model_with(&nodes, &constants, &[Input { name: "tokens", int: true, dims: &[Some(2), Some(3)] }], &["y"], true, 17);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let tokens = Tensor::new(Dtype::I64, vec![2, 3], vec![0.0, 4.0, 4.0, 2.0, -1.0, 0.0]).unwrap();
    // the looked-up rows are computed where the tokens are and are not points: 6 tokens, 8 means, 4 outputs
    assert_eq!(g.points(), 6 + 8 + 4);
    let t = input(&[2, 2], 3, true);
    check_split(&g, &[tokens.clone()], &[t.clone()]);
    check_gradients(&g, &[tokens.clone()], &[t.clone()], 1e-6, 1e-7);
    // row 3 of the table is never read: its gradient is exactly zero and it stays as it is; row 4 is read 3 times
    let step = sgd_step(&g, &[tokens], &[t], 0.1).unwrap();
    assert!(step.gradients[0].data[12..16].iter().all(|&v| v == 0.0));
    assert_eq!(&step.updated[0].data[12..16], &table[12..16]);
    assert!(step.gradients[0].data[16..20].iter().all(|&v| v != 0.0));
    // an index outside the table stops the run
    let outside = Tensor::new(Dtype::I64, vec![2, 3], vec![0.0, 5.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(infer(&g, &[outside]).unwrap_err().code, ErrorCode::BadInput);
    // indices given at run time into a computed value are not a fixed graph
    let nodes = [node("Mul", &["x", "x"], "sq", &[]), node("Gather", &["sq", "tokens"], "y", &[])];
    let bytes = model_with(&nodes, &[], &[Input { name: "x", int: false, dims: &[Some(5), Some(4)] }, Input { name: "tokens", int: true, dims: &[Some(3)] }], &["y"], true, 17);
    assert_eq!(OpGraph::from_onnx(&bytes, &[]).unwrap_err().code, ErrorCode::DynamicShape);
}
