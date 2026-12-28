//! Conditions and whole numbers of 32 bits as inputs and stored tensors, a mask that puts minus infinity in
//! front of a Softmax, and the operators And, GreaterOrEqual, LessOrEqual, IsNaN, ReduceMin and CumSum;
//! the arithmetic of shapes and indices that exporters leave in a model (issue #561).
//!
//! The models are built in the tests; values are computed by hand in the stated order.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::error::ErrorCode;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{infer, sgd_step};

fn ints(dims: &[usize], v: &[f64]) -> Tensor {
    Tensor::new(Dtype::I64, dims.to_vec(), v.to_vec()).unwrap()
}

/// Attention over 4 tokens as exported transformers write the mask: Equal(mask, 0), Reshape to [1, 1, 4], Expand
/// to the shape of the scores, a Cast to a condition, Where with minus infinity, Softmax.
fn masked(wide: bool, mask_type: u64) -> Vec<u8> {
    let minus_infinity = node("Constant", &[], "minus", &[tensor_attr("value", &tensor("", &[], &[f64::NEG_INFINITY], wide))]);
    let mut nodes = vec![
        minus_infinity,
        node("Gather", &["table", "tokens"], "emb", &[]),
        node("Transpose", &["emb"], "emb_t", &[ints_attr("perm", &[0, 2, 1])]),
        node("MatMul", &["emb", "emb_t"], "scores", &[]),
    ];
    // a mask of whole numbers is compared with 0; a mask that is a condition already is used as it is (1 = keep)
    if mask_type == 9 {
        nodes.push(node("And", &["mask", "mask"], "kept", &[]));
        nodes.push(node("Cast", &["kept"], "kept_n", &[int_attr("to", 7)]));
        nodes.push(node("Equal", &["kept_n", "zero"], "off", &[]));
    } else {
        nodes.push(node("Equal", &["mask", "zero"], "off", &[]));
    }
    nodes.extend([
        node("Reshape", &["off", "row"], "off_row", &[]),
        node("Shape", &["scores"], "shape", &[]),
        node("Expand", &["off_row", "shape"], "off_all", &[]),
        node("Cast", &["off_all"], "cond", &[int_attr("to", 9)]),
        node("Where", &["cond", "minus", "scores"], "blocked", &[]),
        node("Softmax", &["blocked"], "att", &[int_attr("axis", -1)]),
        node("MatMul", &["att", "emb"], "y", &[]),
    ]);
    let constants = [tensor("table", &[6, 8], &numbers(1, 48), wide), int_tensor("zero", &[], &[0]), int_tensor("row", &[3], &[1, 1, 4])];
    model_typed(&nodes, &constants, &[("tokens", 7, &[1, 4]), ("mask", mask_type, &[1, 4])], &["y"], wide, 13)
}

#[test]
fn a_mask_puts_minus_infinity_in_front_of_a_softmax() {
    // the mask as 64-bit whole numbers, as 32-bit whole numbers and as a condition
    for (wide, mask_type) in [(true, 7u64), (false, 7), (true, 6), (true, 9)] {
        let g = OpGraph::from_onnx(&masked(wide, mask_type), &[]).unwrap();
        let (tokens, mask) = (ints(&[1, 4], &[3.0, 0.0, 5.0, 3.0]), ints(&[1, 4], &[1.0, 1.0, 0.0, 1.0]));
        let t = input(&[1, 4, 8], 2, wide);
        let y = check_split(&g, &[tokens.clone(), mask.clone()], &[t.clone()]);
        assert!(y[0].data.iter().all(|v| v.is_finite()));
        // the masked token gets a weight of exactly zero: its row of the table (5) is read only as a query
        // (row 2 of the result), so with a target equal to that row of the result its gradient is exactly zero
        let mut target = t.clone();
        target.data[16..24].copy_from_slice(&y[0].data[16..24]);
        let step = sgd_step(&g, &[tokens.clone(), mask.clone()], &[target], 0.1).unwrap();
        assert!(step.gradients[0].data.iter().all(|v| v.is_finite()));
        assert!(step.gradients[0].data[40..48].iter().all(|&v| v == 0.0), "the masked token's row has a gradient");
        assert!(step.gradients[0].data[24..32].iter().any(|&v| v != 0.0));
        if wide {
            check_gradients(&g, &[tokens.clone(), mask.clone()], &[t], 1e-6, 1e-6);
        }
        // with a mask of ones nothing is replaced: the bits of the same model without the mask
        let plain = [
            node("Gather", &["table", "tokens"], "emb", &[]),
            node("Transpose", &["emb"], "emb_t", &[ints_attr("perm", &[0, 2, 1])]),
            node("MatMul", &["emb", "emb_t"], "scores", &[]),
            node("Softmax", &["scores"], "att", &[int_attr("axis", -1)]),
            node("MatMul", &["att", "emb"], "y", &[]),
        ];
        let unmasked = OpGraph::from_onnx(&model_typed(&plain, &[tensor("table", &[6, 8], &numbers(1, 48), wide)], &[("tokens", 7, &[1, 4])], &["y"], wide, 13), &[]).unwrap();
        assert!(same_bits(&infer(&g, &[tokens.clone(), ints(&[1, 4], &[1.0; 4])]).unwrap(), &infer(&unmasked, &[tokens]).unwrap()));
    }
}

#[test]
fn stored_conditions_and_32_bit_whole_numbers_are_read() {
    // a stored condition chooses between x and its negative; stored 32-bit indices pick columns
    let nodes = [node("Neg", &["x"], "minus", &[]), node("Where", &["keep", "x", "minus"], "w", &[]), node("Gather", &["w", "columns"], "y", &[int_attr("axis", 1)])];
    let columns: Vec<u8> = [2i32, 0, -1].iter().flat_map(|v| v.to_le_bytes()).collect();
    let constants = [raw_tensor("keep", &[3], 9, &[1, 0, 1]), raw_tensor("columns", &[3], 6, &columns)];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[2, 3], true), &[]).unwrap();
    let x = Tensor::new(Dtype::F64, vec![2, 3], (1..=6).map(f64::from).collect()).unwrap();
    // per row: (x0, -x1, x2) in the order of the columns 2, 0, 2
    assert_eq!(infer(&g, &[x]).unwrap()[0].data, [3.0, 1.0, 3.0, 6.0, 4.0, 6.0]);
    // half-precision numbers are still refused, with the type's name
    let e = OpGraph::from_onnx(&model(&[node("Relu", &["x"], "y", &[])], &[raw_tensor("unused", &[1], 10, &[0, 0])], &[2, 3], true), &[]).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedDtype);
}

#[test]
fn comparisons_the_smallest_and_running_sums_by_hand() {
    let x = Tensor::new(Dtype::F64, vec![2, 3], vec![1.0, -2.0, 3.0, 0.5, 0.5, -4.0]).unwrap();
    let constants = [tensor("one", &[], &[1.0], true), tensor("zero", &[], &[0.0], true), tensor("k", &[2, 3], &numbers_in(1, 6, 0.5, 1.5), true), int_tensor("axis", &[], &[1])];
    let run = |nodes: &[Vec<u8>]| infer(&OpGraph::from_onnx(&model(nodes, &constants, &[2, 3], true), &[]).unwrap(), &[x.clone()]).unwrap().remove(0);
    // 0.5 <= x <= 1 as a condition, used to choose
    let between = run(&[node("GreaterOrEqual", &["x", "zero"], "a", &[]), node("LessOrEqual", &["x", "one"], "b", &[]), node("And", &["a", "b"], "c", &[]), node("Where", &["c", "x", "zero"], "y", &[])]);
    assert_eq!(between.data, [1.0, 0.0, 0.0, 0.5, 0.5, 0.0]);
    // the square root of a negative number is not a number: replaced by 0
    let guarded = run(&[node("Sqrt", &["x"], "r", &[]), node("IsNaN", &["r"], "n", &[]), node("Where", &["n", "zero", "r"], "y", &[])]);
    assert_eq!(guarded.data, [1.0, 0.0, 3.0f64.sqrt(), 0.5f64.sqrt(), 0.5f64.sqrt(), 0.0]);
    // the smallest of every row; of two equal ones the first
    let smallest = run(&[node("ReduceMin", &["x"], "y", &[ints_attr("axes", &[1]), int_attr("keepdims", 0)])]);
    assert_eq!((smallest.dims.clone(), smallest.data.clone()), (vec![2], vec![-2.0, -4.0]));
    // running sums along the rows: forward, without the element itself, and from the end
    assert_eq!(run(&[node("CumSum", &["x", "axis"], "y", &[])]).data, [1.0, -1.0, 2.0, 0.5, 1.0, -3.0]);
    assert_eq!(run(&[node("CumSum", &["x", "axis"], "y", &[int_attr("exclusive", 1)])]).data, [0.0, 1.0, -1.0, 0.0, 0.5, 1.0]);
    assert_eq!(run(&[node("CumSum", &["x", "axis"], "y", &[int_attr("reverse", 1)])]).data, [2.0, 1.0, 3.0, -3.0, -3.5, -4.0]);
    // a running sum adds in increasing index also when it runs from the end: (0.5 + 0.5) + -4, not -4 + 0.5 + 0.5
    let big = Tensor::new(Dtype::F64, vec![1, 3], vec![1.0, 1e16, -1e16]).unwrap();
    let g = OpGraph::from_onnx(&model(&[node("CumSum", &["x", "axis"], "y", &[int_attr("reverse", 1)])], &constants, &[1, 3], true), &[]).unwrap();
    assert_eq!(infer(&g, &[big]).unwrap()[0].data[0], (1.0f64 + 1e16) + -1e16);

    // trained behind a weight: the gradient of the smallest goes to the first smallest element
    let t = input(&[2, 3], 2, true);
    let g = OpGraph::from_onnx(&model(&[node("Mul", &["x", "k"], "a", &[]), node("CumSum", &["a", "axis"], "y", &[])], &constants, &[2, 3], true), &[]).unwrap();
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x.clone()], &[t], 1e-6, 1e-7);
    let g = OpGraph::from_onnx(&model(&[node("Mul", &["x", "k"], "a", &[]), node("ReduceMin", &["a"], "y", &[ints_attr("axes", &[1])])], &constants, &[2, 3], true), &[]).unwrap();
    let t = input(&[2, 1], 3, true);
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-7);
    let step = sgd_step(&g, &[x], &[t], 0.0).unwrap();
    assert_eq!(step.gradients[0].data.iter().map(|&v| v != 0.0).collect::<Vec<_>>(), [false, true, false, false, false, true]);
}

#[test]
fn whole_numbers_stored_in_the_model_are_computed_with_when_it_is_read() {
    // the shape an exporter writes for an Expand: where the wanted size is -1 (a ConstantOfShape times -1) take 1,
    // else the size itself; then a slice without elements joined to a shape
    let ones = node("ConstantOfShape", &["rank"], "ones", &[tensor_attr("value", &int_tensor("", &[1], &[1]))]);
    let nodes = [
        ones,
        node("Mul", &["ones", "minus_one"], "unknown", &[]),
        node("Equal", &["wanted", "unknown"], "is_unknown", &[]),
        node("Where", &["is_unknown", "ones", "wanted"], "shape", &[]),
        node("Expand", &["x", "shape"], "wide", &[]),
        node("Slice", &["wanted", "three", "end"], "none", &[]),
        node("Sub", &["six", "two"], "four", &[]),
        node("Div", &["minus_seven", "two"], "minus_three", &[]),
        node("Add", &["four", "minus_three"], "one", &[]),
        node("Concat", &["one", "minus_one", "none"], "joined", &[int_attr("axis", 0)]),
        node("Reshape", &["wide", "joined"], "y", &[]),
    ];
    let one = |name: &str, v: i64| int_tensor(name, &[1], &[v]);
    let constants = [one("rank", 3), one("minus_one", -1), int_tensor("wanted", &[3], &[2, -1, 3]), one("three", 3), one("end", i64::MAX), one("six", 6), one("two", 2), one("minus_seven", -7)];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[2, 1, 3], true), &[]).unwrap();
    assert!(g.nodes.is_empty(), "nothing is left to compute");
    // -7 / 2 is -3 (toward zero), so the first dimension is 6 - 2 - 3 = 1
    let x = input(&[2, 1, 3], 1, true);
    let y = &infer(&g, &[x.clone()]).unwrap()[0];
    assert_eq!((y.dims.as_slice(), &y.data), (&[1usize, 6][..], &x.data));
    // refused: a division by zero, a result beyond 53 bits, a division of whole numbers known only at run time
    let refused = |op: &str, a: i64, b: i64| {
        let nodes = [node(op, &["a", "b"], "s", &[]), node("Reshape", &["x", "s"], "y", &[])];
        OpGraph::from_onnx(&model(&nodes, &[one("a", a), one("b", b)], &[2, 1, 3], true), &[]).unwrap_err().code
    };
    assert_eq!(refused("Div", 6, 0), ErrorCode::BadInput);
    assert_eq!(refused("Mul", 1 << 40, 1 << 40), ErrorCode::BadInput);
    let given = model_typed(&[node("Div", &["n", "two"], "m", &[]), node("Cast", &["m"], "y", &[int_attr("to", 11)])], &[one("two", 2)], &[("n", 7, &[3])], &["y"], true, 13);
    assert_eq!(OpGraph::from_onnx(&given, &[]).unwrap_err().code, ErrorCode::UnsupportedDtype);
}

#[test]
fn a_where_between_whole_numbers_chosen_at_run_time() {
    // masked tokens are replaced by token 0 before the table is read
    let nodes = [node("Equal", &["mask", "zero"], "off", &[]), node("Where", &["off", "zero", "tokens"], "kept", &[]), node("Gather", &["table", "kept"], "y", &[])];
    let constants = [int_tensor("zero", &[], &[0]), tensor("table", &[5, 2], &numbers(1, 10), false)];
    let g = OpGraph::from_onnx(&model_typed(&nodes, &constants, &[("tokens", 7, &[3]), ("mask", 7, &[3])], &["y"], false, 13), &[]).unwrap();
    let given = [ints(&[3], &[4.0, 2.0, 3.0]), ints(&[3], &[1.0, 0.0, 1.0])];
    let y = check_split(&g, &given, &[input(&[3, 2], 2, false)]);
    let table = tensor_rows(&g);
    assert_eq!(y[0].data, [&table[8..10], &table[0..2], &table[6..8]].concat());
}

/// The numbers of the model's one parameter.
fn tensor_rows(g: &OpGraph) -> Vec<f64> {
    g.stored(g.params[0]).unwrap()
}

#[test]
fn the_axis_of_a_running_sum_given_at_run_time() {
    // as 32-bit and as 64-bit whole numbers; the node evaluator takes any tensor, a split graph one with one axis
    let of = |elem_type: u64, dims: &[usize]| model_typed(&[node("CumSum", &["x", "axis"], "y", &[])], &[], &[("x", 11, dims), ("axis", elem_type, &[])], &["y"], true, 14);
    let x = Tensor::new(Dtype::F64, vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let rows = Tensor::new(Dtype::F64, vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    for elem_type in [6, 7] {
        let evaluator = |dims: &[usize]| dyne_split::onnx_run::Model::from_bytes(&of(elem_type, dims)).unwrap();
        assert_eq!(evaluator(&[4]).run(&[x.clone(), ints(&[], &[0.0])]).unwrap()[0].data, [1.0, 3.0, 6.0, 10.0]);
        assert_eq!(evaluator(&[2, 2]).run(&[rows.clone(), ints(&[], &[0.0])]).unwrap()[0].data, [1.0, 2.0, 4.0, 6.0]);
        assert_eq!(evaluator(&[2, 2]).run(&[rows.clone(), ints(&[], &[1.0])]).unwrap()[0].data, [1.0, 3.0, 3.0, 7.0]);
        let g = OpGraph::from_onnx(&of(elem_type, &[4]), &[]).unwrap();
        assert_eq!(infer(&g, &[x.clone(), ints(&[], &[0.0])]).unwrap()[0].data, [1.0, 3.0, 6.0, 10.0]);
        assert_eq!(OpGraph::from_onnx(&of(elem_type, &[2, 2]), &[]).unwrap_err().code, ErrorCode::DynamicShape);
    }
}

/// Positions counted from a mask, as exported language models compute them: the running sum of the mask minus 1,
/// used to look numbers up. In a 32-bit model the whole numbers stay exact beyond 2^24.
#[test]
fn whole_numbers_known_at_run_time_are_exact_and_have_no_gradient() {
    let nodes = [
        node("Cast", &["mask"], "m", &[int_attr("to", 7)]),
        node("CumSum", &["m", "axis"], "count", &[]),
        node("Sub", &["count", "one"], "position", &[]),
        node("Gather", &["table", "position"], "looked", &[]),
        node("ReduceSum", &["m", "axes"], "real", &[int_attr("keepdims", 1)]),
        node("ReduceMin", &["position"], "least", &[ints_attr("axes", &[1])]),
        node("Add", &["real", "large"], "sum", &[]),
        node("Mul", &["sum", "three"], "product", &[]),
        node("Sub", &["product", "least"], "whole", &[]),
        node("Cast", &["position"], "p", &[int_attr("to", 1)]),
        node("Unsqueeze", &["p", "last"], "pu", &[]),
        node("Mul", &["looked", "pu"], "y", &[]),
    ];
    let one = |name: &str, v: i64| int_tensor(name, &[1], &[v]);
    let constants = [int_tensor("axis", &[], &[1]), int_tensor("one", &[], &[1]), one("axes", 1), one("large", 1 << 25), one("three", 3), one("last", -1), tensor("table", &[5, 2], &numbers(1, 10), false)];
    let g = OpGraph::from_onnx(&model_typed(&nodes, &constants, &[("mask", 9, &[1, 4])], &["y"], false, 13), &[]).unwrap();
    let mask = ints(&[1, 4], &[1.0, 1.0, 0.0, 1.0]);
    let t = input(&[1, 4, 2], 2, false);
    let y = check_split(&g, &[mask.clone()], &[t.clone()]);
    // positions 0, 1, 1, 2
    let table = tensor_rows(&g);
    let want: Vec<f64> = [0usize, 1, 1, 2].iter().flat_map(|&p| [table[2 * p] * p as f64, table[2 * p + 1] * p as f64]).map(|v| f64::from(v as f32)).collect();
    assert_eq!(y[0].data, want);
    // the row read with position 0 gets a gradient of 0, rows 3 and 4 are not read
    let step = sgd_step(&g, &[mask.clone()], &[t], 0.1).unwrap();
    assert_eq!(step.gradients[0].data.iter().map(|&v| v != 0.0).collect::<Vec<_>>(), [false, false, true, true, true, true, false, false, false, false]);

    // (3 + 2^25) * 3 - 0 is odd: 32-bit numbers do not hold it
    let g = OpGraph::from_onnx(&model_typed(&nodes[..9], &constants, &[("mask", 9, &[1, 4])], &["whole"], false, 13), &[]).unwrap();
    let whole = infer(&g, &[mask.clone()]).unwrap().remove(0);
    assert_eq!((whole.dtype, whole.data), (Dtype::I64, vec![100663305.0]));
    // the node evaluator gives the same
    let m = dyne_split::onnx_run::Model::from_bytes(&model_typed(&nodes[..9], &constants, &[("mask", 9, &[1, 4])], &["whole"], false, 13)).unwrap();
    assert_eq!(m.run(&[mask]).unwrap()[0].data, [100663305.0]);
}

/// A 32-bit model with a part in 64 bits (a time embedding): the whole model is computed in the format of its inputs
/// and weights, and the nodes that ask for the other format are named.
#[test]
fn a_part_in_the_other_format_is_computed_in_the_models_and_named() {
    let nodes = [
        node("Constant", &[], "k", &[tensor_attr("value", &tensor("", &[1], &[0.1], true))]),
        node("Cast", &["x"], "wide", &[int_attr("to", 11)]),
        node("Mul", &["wide", "k"], "p", &[]),
        node("Cast", &["p"], "back", &[int_attr("to", 1)]),
        node("Add", &["back", "w"], "y", &[]),
    ];
    let g = OpGraph::from_onnx(&model(&nodes, &[tensor("w", &[3], &[1.0, 2.0, 3.0], false)], &[3], false), &[]).unwrap();
    assert_eq!((g.format, g.other_format.len()), (dyne_split::num::Format::F32, 2));
    let x = input(&[3], 1, false);
    let want: Vec<f64> = x.data.iter().zip([1.0f32, 2.0, 3.0]).map(|(&v, w)| f64::from(v as f32 * 0.1f32 + w)).collect();
    assert_eq!(infer(&g, &[x]).unwrap()[0].data, want);
    // a model without such nodes names none
    let plain = OpGraph::from_onnx(&model(&[node("Add", &["x", "w"], "y", &[])], &[tensor("w", &[3], &[1.0, 2.0, 3.0], false)], &[3], false), &[]).unwrap();
    assert!(plain.other_format.is_empty());
}
