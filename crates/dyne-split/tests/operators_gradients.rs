//! The gradients of the operators over their attributes (issue #561): for models of one operator, with every combination of
//! the attributes below, each gradient of a training step against the slope of the loss, and the split step against one
//! device. `scripts/onnx_operator_audit.py` compares the forward results of the same kind of models with ONNX Runtime.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::OpGraph;

/// `y = op(x * p, ...)` in 64-bit numbers, where `p` is trained and has the shape of `x`; `more`: further stored operands. The
/// numbers of `x * p` are all different, so that no two of them compete for a maximum.
fn check(op: &str, dims: &[usize], more: &[(&str, &[usize])], attrs: &[Vec<u8>], opset: u64) {
    let len: usize = dims.iter().product();
    let p: Vec<f64> = numbers(11, len).iter().map(|v| 1.5 + 0.5 * v).collect();
    let mut constants = vec![tensor("p", dims, &p, true)];
    let mut operands = vec!["h"];
    for (k, (name, d)) in more.iter().enumerate() {
        let n: usize = d.iter().product();
        constants.push(if let Some(v) = name.strip_prefix("int ") { int_tensor(name, d, &v.split(' ').map(|v| v.parse().unwrap()).collect::<Vec<i64>>()) } else { tensor(name, d, &numbers(20 + k as u64, n).iter().map(|v| v + 1.7).collect::<Vec<_>>(), true) });
        operands.push(name);
    }
    let bytes = model_typed(&[node("Mul", &["x", "p"], "h", &[]), node(op, &operands, "y", attrs)], &constants, &[("x", 11, dims)], &["y"], true, opset);
    let what = format!("{op} of {dims:?} with {more:?}, opset {opset}");
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap_or_else(|e| panic!("{what}: {}", e.to_json()));
    let mut x = input(dims, 31, true);
    if op == "Pow" {
        // a power of a negative number is a number for whole exponents only
        x.data.iter_mut().for_each(|v| *v = v.abs() + 0.1);
    }
    let y = &g.values[g.outputs[0]];
    let target = Tensor::new(Dtype::F64, y.dims.clone(), numbers(41, y.len())).unwrap();
    println!("{what}");
    check_gradients(&g, &[x.clone()], &[target.clone()], 1e-5, 1e-6);
    check_split(&g, &[x], &[target]);
}

#[test]
fn windows_with_strides_dilations_and_padding() {
    let ones = |name: &str, v: i64, rank: usize| ints_attr(name, &vec![v; rank]);
    for size in [&[7][..], &[5, 4], &[3, 4, 3]] {
        let r = size.len();
        let dims = |samples: usize, channels: usize| [&[samples, channels][..], size].concat();
        let forms: Vec<Vec<Vec<u8>>> = vec![
            vec![],
            vec![ones("strides", 2, r), ones("pads", 1, 2 * r)],
            vec![ones("dilations", 2, r), ones("pads", 2, 2 * r)],
            vec![ones("strides", 2, r), str_attr("auto_pad", "SAME_UPPER")],
            vec![ones("strides", 2, r), str_attr("auto_pad", "SAME_LOWER")],
            vec![ints_attr("pads", &[vec![1; r], vec![0; r]].concat())],
        ];
        for (k, form) in forms.iter().enumerate() {
            let with = |more: &[Vec<u8>]| [&form[..], more].concat();
            for group in [1usize, 2] {
                let w = [&[2, 2 / group][..], &vec![2; r]].concat();
                check("Conv", &dims(1, 2), &[("w", &w), ("b", &[2])], &with(&[int_attr("group", group as i64)]), 17);
                // (auto_pad of a ConvTranspose is not read)
                if !(3..5).contains(&k) {
                    let w = [&[2, 1][..], &vec![3; r]].concat();
                    check("ConvTranspose", &dims(1, 2), &[("w", &w), ("b", &[group])], &with(&[int_attr("group", group as i64)]), 17);
                }
            }
            let kernel = ones("kernel_shape", 2, r);
            for ceil in [0, 1] {
                let more = [kernel.clone(), int_attr("ceil_mode", ceil)];
                check("MaxPool", &dims(1, 2), &[], &with(&more), 17);
                for include in [0, 1] {
                    check("AveragePool", &dims(1, 2), &[], &with(&[&more[..], &[int_attr("count_include_pad", include)]].concat()), 19);
                }
            }
        }
        check("GlobalAveragePool", &dims(2, 3), &[], &[], 17);
    }
}

#[test]
fn rows_sums_and_normalisations_over_every_axis() {
    let dims = [2usize, 3, 4];
    for axis in 0..3i64 {
        let from = int_attr("axis", axis);
        let rest = &dims[axis as usize..];
        for opset in [11, 13] {
            check("Softmax", &dims, &[], &[from.clone()], opset);
        }
        for more in [&[("scale", rest)][..], &[("scale", rest), ("bias", rest)]] {
            check("LayerNormalization", &dims, more, &[from.clone(), float_attr("epsilon", 0.1)], 17);
        }
        for (exclusive, reverse) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            check("CumSum", &dims, &[(&format!("int {axis}"), &[])], &[int_attr("exclusive", exclusive), int_attr("reverse", reverse)], 17);
        }
        for keep in [0, 1] {
            for axes in [vec![axis], vec![axis, (axis + 1) % 3]] {
                for op in ["ReduceMean", "ReduceSum", "ReduceSumSquare", "ReduceMin"] {
                    check(op, &dims, &[], &[ints_attr("axes", &axes), int_attr("keepdims", keep)], 11);
                }
            }
        }
        check("Gather", &dims, &[("int 1 0 -1 1", &[2, 2])], &[from.clone()], 17);
        check("Concat", &dims, &[("k", &dims)], &[from], 17);
    }
    for shape in [&[2usize, 3][..], &[2, 3, 4], &[1, 3, 2, 2]] {
        check("BatchNormalization", shape, &[("scale", &[3]), ("bias", &[3]), ("mean", &[3]), ("var", &[3])], &[float_attr("epsilon", 0.1)], 17);
    }
}

#[test]
fn operands_that_are_stretched_and_functions() {
    for (op, dims, other) in [("Add", [2usize, 3], &[3usize][..]), ("Sub", [2, 1], &[2, 4]), ("Mul", [1, 3], &[4, 2, 1]), ("Div", [2, 3], &[2, 1]), ("Pow", [2, 3], &[1]), ("Max", [2, 3], &[3]), ("Min", [2, 1], &[1, 4])] {
        check(op, &dims, &[("k", other)], &[], 17);
    }
    for op in ["Relu", "Neg", "Reciprocal", "Exp", "Sin", "Cos", "Tan", "Tanh", "Sigmoid", "Erf", "Elu", "LeakyRelu", "Identity"] {
        let attrs = if matches!(op, "Elu" | "LeakyRelu") { vec![float_attr("alpha", 0.3)] } else { Vec::new() };
        check(op, &[2, 3], &[], &attrs, 17);
    }
    for form in ["none", "tanh"] {
        check("Gelu", &[2, 3], &[], &[str_attr("approximate", form)], 20);
    }
    for (a, b, ta, tb) in [([2usize, 3], [3usize, 4], 0, 0), ([3, 2], [3, 4], 1, 0), ([2, 3], [4, 3], 0, 1), ([3, 2], [4, 3], 1, 1)] {
        for c in [&[4usize][..], &[2, 1], &[]] {
            check("Gemm", &a, &[("b", &b), ("c", c)], &[int_attr("transA", ta), int_attr("transB", tb), float_attr("alpha", 0.5), float_attr("beta", 2.0)], 17);
        }
    }
    for (a, b) in [(&[2usize, 3][..], &[3usize, 2][..]), (&[3], &[3, 2]), (&[2, 3], &[3]), (&[2, 2, 3], &[3, 2]), (&[1, 2, 3], &[2, 3, 1])] {
        check("MatMul", a, &[("b", b)], &[], 17);
    }
    for (equation, a, b) in [("ij,jk->ik", &[2usize, 3][..], &[3usize, 2][..]), ("bij,bjk->bki", &[2, 2, 3], &[2, 3, 2]), ("ij,ij->", &[2, 3], &[2, 3]), ("i,j->ji", &[2], &[3])] {
        check("Einsum", a, &[("b", b)], &[str_attr("equation", equation)], 17);
    }
}

#[test]
fn resized_images() {
    for mode in ["nearest", "linear", "cubic"] {
        for transform in ["half_pixel", "align_corners", "asymmetric"] {
            for sizes in ["int 1 1 7 3", "int 1 1 2 6"] {
                let attrs = [str_attr("mode", mode), str_attr("coordinate_transformation_mode", transform)];
                let len = 12;
                let p: Vec<f64> = numbers(11, len).iter().map(|v| 1.5 + 0.5 * v).collect();
                let to: Vec<i64> = sizes[4..].split(' ').map(|v| v.parse().unwrap()).collect();
                let nodes = [node("Mul", &["x", "p"], "h", &[]), node("Resize", &["h", "", "", "to"], "y", &attrs)];
                let bytes = model_typed(&nodes, &[tensor("p", &[1, 1, 3, 4], &p, true), int_tensor("to", &[4], &to)], &[("x", 11, &[1, 1, 3, 4])], &["y"], true, 17);
                let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
                let y = &g.values[g.outputs[0]];
                let target = Tensor::new(Dtype::F64, y.dims.clone(), numbers(41, y.len())).unwrap();
                println!("{mode} {transform} {sizes}");
                check_gradients(&g, &[input(&[1, 1, 3, 4], 31, true)], &[target.clone()], 1e-5, 1e-6);
                check_split(&g, &[input(&[1, 1, 3, 4], 31, true)], &[target]);
            }
        }
    }
}
