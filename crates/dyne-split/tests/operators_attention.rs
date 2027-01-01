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

#[test]
fn the_extra_outputs_of_a_layer_normalisation() {
    // the mean of every row and 1 / sqrt(variance + epsilon), with the normalised axis kept as 1
    let (scale, bias) = (numbers_in(1, 4, 0.5, 1.5), numbers(2, 4));
    let nodes = [node_with_outputs("LayerNormalization", &["x", "s", "b"], &["y", "mean", "inverse"], &[float_attr("epsilon", 1e-3)])];
    let dims = [Some(3), Some(4)];
    let bytes = model_with(&nodes, &[tensor("s", &[4], &scale, true), tensor("b", &[4], &bias, true)], &[Input { name: "x", int: false, dims: &dims }], &["y", "mean", "inverse"], true, 17);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let x = input(&[3, 4], 3, true);
    let out = infer(&g, &[x.clone()]).unwrap();
    assert_eq!((out[1].dims.clone(), out[2].dims.clone()), (vec![3, 1], vec![3, 1]));
    let eps = f64::from(1e-3f32);
    for row in 0..3 {
        let r = &x.data[row * 4..row * 4 + 4];
        let mean = (((0.0 + r[0]) + r[1]) + r[2] + r[3]) / 4.0;
        let d: Vec<f64> = r.iter().map(|v| v - mean).collect();
        let var = (((0.0 + d[0] * d[0]) + d[1] * d[1]) + d[2] * d[2] + d[3] * d[3]) / 4.0;
        assert_eq!(out[1].data[row].to_bits(), mean.to_bits());
        assert_eq!(out[2].data[row].to_bits(), (1.0 / (var + eps).sqrt()).to_bits());
        assert_eq!(out[0].data[row * 4].to_bits(), (d[0] / (var + eps).sqrt() * scale[0] + bias[0]).to_bits());
    }
    // the evaluator gives the three outputs too, with the same bits
    let by_node = dyne_split::onnx_run::Model::from_bytes(&bytes).unwrap().run(&[x.clone()]).unwrap();
    assert!(same_bits(&by_node, &out));
    // split and trained with all three as outputs
    let targets = [input(&[3, 4], 4, true), input(&[3, 1], 5, true), input(&[3, 1], 6, true)];
    check_split(&g, &[x.clone()], &targets);
    check_gradients(&g, &[x], &targets, 1e-6, 1e-6);
}

#[test]
fn a_cast_in_the_evaluator_changes_the_type() {
    use dyne_split::onnx_run::Model;
    // 64-bit numbers to 32 bits (rounded), to whole numbers (towards zero), and whole numbers to 32 bits
    let run = |to: i64, int: bool, values: &[f64]| {
        let dims = [Some(values.len())];
        let bytes = model_with(&[node("Cast", &["x"], "y", &[int_attr("to", to)])], &[], &[Input { name: "x", int, dims: &dims }], &["y"], true, 17);
        let x = Tensor::new(if int { Dtype::I64 } else { Dtype::F64 }, vec![values.len()], values.to_vec()).unwrap();
        Model::from_bytes(&bytes).unwrap().run(&[x]).unwrap().remove(0)
    };
    let narrow = run(1, false, &[0.1, -2.5]);
    assert_eq!((narrow.dtype, narrow.data.clone()), (Dtype::F32, vec![f64::from(0.1f32), -2.5]));
    let whole = run(7, false, &[2.9, -2.9]);
    assert_eq!((whole.dtype, whole.data.clone()), (Dtype::I64, vec![2.0, -2.0]));
    assert_eq!(run(1, true, &[3.0, -4.0]).dtype, Dtype::F32);
    // a type that is not read is refused with its name
    let dims = [Some(1)];
    let bytes = model_with(&[node("Cast", &["x"], "y", &[int_attr("to", 10)])], &[], &[Input { name: "x", int: false, dims: &dims }], &["y"], true, 17);
    let e = Model::from_bytes(&bytes).unwrap().run(&[Tensor::new(Dtype::F64, vec![1], vec![1.0]).unwrap()]).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedDtype);
    assert!(e.to_json().contains("FLOAT16"));
}

/// Attention over 4 tokens with a mask given at run time: the tokens and the mask are whole numbers; a token
/// whose mask is 0 is not attended to. Uses `Shape`, `Equal`, `Expand`, `Where` and a `Cast` of the mask.
fn masked_attention(wide: bool) -> Vec<u8> {
    let nodes = [
        node("Gather", &["table", "tokens"], "emb", &[]),
        node("Transpose", &["emb"], "emb_t", &[ints_attr("perm", &[0, 2, 1])]),
        node("MatMul", &["emb", "emb_t"], "scores", &[]),
        node("Unsqueeze", &["mask", "axis1"], "mask_row", &[]),
        node("Equal", &["mask_row", "zero"], "off", &[]),
        node("Shape", &["scores"], "shape", &[]),
        node("Expand", &["off", "shape"], "off_all", &[]),
        node("Where", &["off_all", "lowest", "scores"], "masked", &[]),
        node("Softmax", &["masked"], "att", &[int_attr("axis", -1)]),
        node("MatMul", &["att", "emb"], "mixed", &[]),
        node("Cast", &["mask"], "mask_f", &[int_attr("to", if wide { 11 } else { 1 })]),
        node("Unsqueeze", &["mask_f", "axis2"], "mask_col", &[]),
        node("Mul", &["mixed", "mask_col"], "y", &[]),
    ];
    let lowest = if wide { f64::MIN } else { f64::from(f32::MIN) };
    let constants = [
        tensor("table", &[6, 8], &numbers(1, 48), wide),
        int_tensor("axis1", &[1], &[1]),
        int_tensor("axis2", &[1], &[2]),
        int_tensor("zero", &[], &[0]),
    ];
    let constant = node("Constant", &[], "lowest", &[tensor_attr("value", &tensor("", &[], &[lowest], wide))]);
    let mut all = vec![constant];
    all.extend(nodes);
    let inputs = [Input { name: "tokens", int: true, dims: &[Some(1), Some(4)] }, Input { name: "mask", int: true, dims: &[Some(1), Some(4)] }];
    model_with(&all, &constants, &inputs, &["y"], wide, 17)
}

#[test]
fn attention_with_a_mask_given_at_run_time() {
    let ints = |v: &[f64]| Tensor::new(Dtype::I64, vec![1, 4], v.to_vec()).unwrap();
    for wide in [true, false] {
        let g = OpGraph::from_onnx(&masked_attention(wide), &[]).unwrap();
        // Shape and Expand make no node; Equal, Where and the Cast of the mask are element by element
        let ops: Vec<&str> = g.nodes.iter().map(|n| n.onnx_op.as_str()).collect();
        assert_eq!(ops, ["Gather", "MatMul", "Equal", "Where", "Softmax", "MatMul", "Cast", "Mul"]);
        assert_eq!(g.points(), 4 + 4 + 16 + 16 + 32);
        let (tokens, mask) = (ints(&[3.0, 0.0, 5.0, 3.0]), ints(&[1.0, 1.0, 0.0, 1.0]));
        let t = input(&[1, 4, 8], 2, wide);
        let y = check_split(&g, &[tokens.clone(), mask.clone()], &[t.clone()]);
        // the row of the masked token is zero; the others are not
        assert!(y[0].data[16..24].iter().all(|&v| v == 0.0) && y[0].data[..16].iter().all(|&v| v != 0.0));
        // with the mask, token 2 (row 5 of the table) is attended to by nobody and its own output is zero:
        // its row of the table has a gradient of exactly zero; without the mask it has one
        let step = sgd_step(&g, &[tokens.clone(), mask.clone()], &[t.clone()], 0.1).unwrap();
        assert!(step.gradients[0].data[40..48].iter().all(|&v| v == 0.0));
        assert!(step.gradients[0].data[24..32].iter().any(|&v| v != 0.0));
        let open = sgd_step(&g, &[tokens.clone(), ints(&[1.0; 4])], &[t.clone()], 0.1).unwrap();
        assert!(open.gradients[0].data[40..48].iter().any(|&v| v != 0.0));
        if wide {
            check_gradients(&g, &[tokens.clone(), mask.clone()], &[t.clone()], 1e-6, 1e-6);
        }
        // the evaluator runs the same file node by node, to the same bits
        let by_node = dyne_split::onnx_run::Model::from_bytes(&masked_attention(wide)).unwrap().run(&[tokens, mask]).unwrap();
        assert!(same_bits(&by_node, &y));
    }
}

#[test]
fn a_stored_condition_only_chooses_elements() {
    // Where with a condition computed from stored numbers: no node; Shape with a range; Expand of a row
    let nodes = [
        node("Shape", &["x"], "s", &[int_attr("start", 1)]),
        node("Expand", &["row", "s"], "rows", &[]),
        node("Equal", &["rows", "two"], "is_two", &[]),
        node("Where", &["is_two", "x", "minus"], "y", &[]),
    ];
    let constants = [int_tensor("row", &[3], &[1, 2, 2]), int_tensor("two", &[], &[2]), tensor("minus", &[1], &[-1.0], true)];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[2, 3], true), &[]).unwrap();
    assert!(g.nodes.is_empty());
    let x = Tensor::new(Dtype::F64, vec![2, 3], (1..=6).map(f64::from).collect()).unwrap();
    assert_eq!(infer(&g, &[x]).unwrap()[0].data, [-1.0, 2.0, 3.0, -1.0, 5.0, 6.0]);
    // a condition of floating-point numbers is refused
    let bad = model(&[node("Where", &["x", "x", "x"], "y", &[])], &[], &[2, 3], true);
    assert_eq!(OpGraph::from_onnx(&bad, &[]).unwrap_err().code, ErrorCode::BadInput);
}

#[test]
fn an_einsum_adds_in_the_order_of_its_labels() {
    // "bij,bjk->bik" is the product of stacked matrices: the bits of MatMul
    let (a, w) = (input(&[2, 3, 4], 1, true), numbers(2, 2 * 4 * 5));
    let constants = [tensor("w", &[2, 4, 5], &w, true)];
    let run = |nodes: &[Vec<u8>]| infer(&OpGraph::from_onnx(&model(nodes, &constants, &[2, 3, 4], true), &[]).unwrap(), &[a.clone()]).unwrap();
    let ein = run(&[node("Einsum", &["x", "w"], "y", &[str_attr("equation", "bij,bjk->bik")])]);
    assert!(same_bits(&ein, &run(&[node("MatMul", &["x", "w"], "y", &[])])));
    // by hand, with a label that is summed in one operand only and an output in another order:
    // "bij,bjk->kb": y[k][b] = sum over i, then j (the order the summed labels first appear) of x[b][i][j] * w[b][j][k]
    let y = &run(&[node("Einsum", &["x", "w"], "y", &[str_attr("equation", "bij , bjk -> kb")])])[0];
    assert_eq!(y.dims, [5, 2]);
    for k in 0..5 {
        for b in 0..2 {
            let mut sum = 0.0f64;
            for i in 0..3 {
                for j in 0..4 {
                    sum += a.data[(b * 3 + i) * 4 + j] * w[(b * 4 + j) * 5 + k];
                }
            }
            assert_eq!(y.data[k * 2 + b].to_bits(), sum.to_bits());
        }
    }
    // without "->": the labels that appear once, in alphabetical order ("ij,jk" gives "ik"); a trace "ii->"
    let g = OpGraph::from_onnx(&model(&[node("Einsum", &["x", "x"], "y", &[str_attr("equation", "ba,ac")])], &[], &[3, 3], true), &[]).unwrap();
    let m = input(&[3, 3], 3, true);
    let square = infer(&g, &[m.clone()]).unwrap();
    assert_eq!(square[0].dims, [3, 3]);
    assert_eq!(square[0].data[1 * 3 + 2].to_bits(), (((0.0 + m.data[3] * m.data[2]) + m.data[4] * m.data[5]) + m.data[5] * m.data[8]).to_bits());
    let trace = OpGraph::from_onnx(&model(&[node("Einsum", &["x"], "y", &[str_attr("equation", "ii->")])], &[], &[3, 3], true), &[]).unwrap();
    assert_eq!(infer(&trace, &[m.clone()]).unwrap()[0].data, [(0.0 + m.data[0]) + m.data[4] + m.data[8]]);
    // split and trained, also with one operand twice
    let g = OpGraph::from_onnx(&model(&[node("Einsum", &["x", "w"], "y", &[str_attr("equation", "bij,bjk->bik")])], &constants, &[2, 3, 4], true), &[]).unwrap();
    let t = input(&[2, 3, 5], 4, true);
    check_split(&g, &[a.clone()], &[t.clone()]);
    check_gradients(&g, &[a], &[t], 1e-6, 1e-7);
    let twice = OpGraph::from_onnx(&model(&[node("Mul", &["x", "s"], "xs", &[]), node("Einsum", &["xs", "xs"], "y", &[str_attr("equation", "ij,kj->ik")])], &[tensor("s", &[3, 3], &numbers_in(5, 9, 0.5, 1.5), true)], &[3, 3], true), &[]).unwrap();
    let t = input(&[3, 3], 6, true);
    check_split(&twice, &[m.clone()], &[t.clone()]);
    check_gradients(&twice, &[m], &[t], 1e-6, 1e-7);
    // what is not read is refused
    for equation in ["b...,b...->b", "ij,jk->iz", "ij->ii", "ij"] {
        let bad = model(&[node("Einsum", &["x", "w"], "y", &[str_attr("equation", equation)])], &constants, &[2, 3, 4], true);
        assert_eq!(OpGraph::from_onnx(&bad, &[]).unwrap_err().code, ErrorCode::BadInput, "{equation}");
    }
}

#[test]
fn more_element_by_element_operators_and_stored_shapes() {
    let positive = input(&[2, 3], 1, true);
    let x = Tensor::new(Dtype::F64, vec![2, 3], positive.data.iter().map(|v| 1.5 + 0.5 * v).collect()).unwrap();
    let t = input(&[2, 3], 2, true);
    let by_hand: [(&str, fn(f64) -> f64); 6] = [("Neg", |v| -v), ("Reciprocal", |v| 1.0 / v), ("Exp", math::exp), ("Sin", libm::sin), ("Cos", libm::cos), ("Tan", libm::tan)];
    for (op, f) in by_hand {
        let g = graph(&[node("Mul", &["x", "k"], "a", &[]), node(op, &["a"], "y", &[])], &[tensor("k", &[2, 3], &numbers_in(3, 6, 0.5, 0.9), true)], &[2, 3]);
        let k = numbers_in(3, 6, 0.5, 0.9);
        let y = infer(&g, &[x.clone()]).unwrap();
        for e in 0..6 {
            assert_eq!(y[0].data[e].to_bits(), f(x.data[e] * k[e]).to_bits(), "{op}");
        }
        check_split(&g, &[x.clone()], &[t.clone()]);
        check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-6);
    }
    // ConstantOfShape and Range are stored when the model is read; Split only renumbers elements
    let ints = |name: &str, v: &[i64]| int_tensor(name, &[v.len()], v);
    let nodes = [
        node("Shape", &["x"], "s", &[]),
        node("ConstantOfShape", &["s"], "halves", &[tensor_attr("value", &tensor("", &[1], &[0.5], true))]),
        node("Range", &["zero", "three", "one"], "r", &[]),
        node("Mul", &["halves", "r"], "scale", &[]),
        node("Mul", &["x", "scale"], "xs", &[]),
        node_with_outputs("Split", &["xs", "parts"], &["left", "right"], &[int_attr("axis", 1)]),
        node("Concat", &["right", "left"], "y", &[int_attr("axis", 1)]),
    ];
    let constants = [tensor("zero", &[], &[0.0], true), tensor("three", &[], &[3.0], true), tensor("one", &[], &[1.0], true), ints("parts", &[1, 2])];
    let g = graph(&nodes, &constants, &[2, 3]);
    assert_eq!(g.nodes.len(), 1);
    let y = infer(&g, &[x.clone()]).unwrap();
    // x * (0.5 * [0, 1, 2]) per row, then columns 1, 2 in front of column 0
    let want: Vec<f64> = (0..2).flat_map(|r| [x.data[r * 3 + 1] * 0.5, x.data[r * 3 + 2] * 1.0, x.data[r * 3] * 0.0]).collect();
    assert_eq!(y[0].data, want);
    // Split into equal parts by the number of outputs; parts that do not fit are refused
    let equal = graph(&[node_with_outputs("Split", &["x"], &["a", "b", "c"], &[int_attr("axis", 1)]), node("Concat", &["c", "b", "a"], "y", &[int_attr("axis", 1)])], &[], &[2, 3]);
    assert_eq!(infer(&equal, &[x.clone()]).unwrap()[0].data[..3], [x.data[2], x.data[1], x.data[0]]);
    let bad = model(&[node_with_outputs("Split", &["x", "parts"], &["a", "b"], &[int_attr("axis", 1)]), node("Concat", &["a", "b"], "y", &[int_attr("axis", 1)])], &[ints("parts", &[1, 1])], &[2, 3], true);
    assert_eq!(OpGraph::from_onnx(&bad, &[]).unwrap_err().code, ErrorCode::BadInput);
    // a Range whose limits are computed is not a fixed shape
    let computed = model(&[node("ReduceSum", &["x"], "n", &[int_attr("keepdims", 0)]), node("Range", &["zero", "n", "one"], "y", &[])], &constants[..3], &[2, 3], true);
    assert_eq!(OpGraph::from_onnx(&computed, &[]).unwrap_err().code, ErrorCode::DynamicShape);
}

#[test]
fn the_evaluator_runs_a_node_whose_shape_depends_on_its_operands() {
    // Range with limits given at run time: a model cannot be split on it (the shape is not fixed), but the
    // evaluator of single nodes takes the operands as stored
    let dims: [Option<usize>; 0] = [];
    let inputs = [Input { name: "start", int: false, dims: &dims }, Input { name: "limit", int: false, dims: &dims }, Input { name: "delta", int: false, dims: &dims }];
    let bytes = model_with(&[node("Range", &["start", "limit", "delta"], "y", &[])], &[], &inputs, &["y"], true, 17);
    assert_eq!(OpGraph::from_onnx(&bytes, &[]).unwrap_err().code, ErrorCode::DynamicShape);
    let one = |v: f64| Tensor::new(Dtype::F64, vec![], vec![v]).unwrap();
    let y = dyne_split::onnx_run::Model::from_bytes(&bytes).unwrap().run(&[one(1.0), one(2.0), one(0.25)]).unwrap();
    assert_eq!((y[0].dims.clone(), y[0].data.clone()), (vec![4], vec![1.0, 1.25, 1.5, 1.75]));
}
