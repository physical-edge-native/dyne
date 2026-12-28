//! Conditions and whole numbers of 32 bits as inputs and stored tensors, a mask that puts minus infinity in
//! front of a Softmax, and the operators And, GreaterOrEqual, LessOrEqual, IsNaN, ReduceMin and CumSum
//! (issue #561).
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
