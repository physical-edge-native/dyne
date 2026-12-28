//! `Cast` between every pair of number types that is read, and the limits of whole numbers (issue #561). The expected
//! values are ONNX Runtime's, or follow from ONNX's definition; `scripts/onnx_operator_audit.py` compares all operators
//! with ONNX Runtime in the same way.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::error::ErrorCode;
use dyne_split::onnx_run::{Dtype, Model, Tensor};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{infer, infer_split};

const FLOAT: u64 = 1;
const INT32: u64 = 6;
const INT64: u64 = 7;
const BOOL: u64 = 9;

/// Three types of numbers in the bytes of a tensor.
fn stored(name: &str, elem_type: u64, x: &[f64]) -> Vec<u8> {
    let raw: Vec<u8> = match elem_type {
        FLOAT => x.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect(),
        INT32 => x.iter().flat_map(|&v| (v as i32).to_le_bytes()).collect(),
        INT64 => x.iter().flat_map(|&v| (v as i64).to_le_bytes()).collect(),
        _ => x.iter().map(|&v| v as u8).collect(),
    };
    raw_tensor(name, &[x.len()], elem_type, &raw)
}

fn given(elem_type: u64, x: &[f64]) -> Tensor {
    Tensor::new(if elem_type == FLOAT { Dtype::F32 } else { Dtype::I64 }, vec![x.len()], x.to_vec()).unwrap()
}

/// `nodes` from `x` to `y`, with `x` given at run time on one device and on three, and with `x` stored in the model: the
/// three results must be the same.
fn result(nodes: &[Vec<u8>], elem_type: u64, x: &[f64]) -> Result<Vec<f64>, ErrorCode> {
    let run = |g: OpGraph, inputs: &[Tensor]| {
        let one = infer(&g, inputs)?;
        let devices: Vec<usize> = (0..g.points()).map(|p| p % 3).collect();
        let split = infer_split(&g, &devices, inputs)?;
        assert!(same_bits(&one, &split.outputs));
        Ok(one[0].data.clone())
    };
    let n = x.len();
    let at_run_time = OpGraph::from_onnx(&model_typed(nodes, &[], &[("x", elem_type, &[n])], &["y"], false, 17), &[]).and_then(|g| run(g, &[given(elem_type, x)]));
    let in_model = OpGraph::from_onnx(&model_typed(nodes, &[stored("x", elem_type, x)], &[], &["y"], false, 17), &[]).and_then(|g| run(g, &[]));
    let (a, b) = (at_run_time.map_err(|e: dyne_split::error::SplitError| e.code), in_model.map_err(|e| e.code));
    assert_eq!(a, b, "at run time, and stored");
    a
}

fn cast(from: &str, to: &str, elem_type: u64) -> Vec<u8> {
    node("Cast", &[from], to, &[int_attr("to", elem_type as i64)])
}

#[test]
fn a_cast_gives_the_numbers_of_onnx_runtime() {
    let whole = [2.0, 0.0, 1.0, -3.0];
    for from in [INT32, INT64] {
        // as a condition, and what is computed from it: not the whole number itself
        assert_eq!(result(&[cast("x", "y", BOOL)], from, &whole), Ok(vec![1.0, 0.0, 1.0, 1.0]));
        assert_eq!(result(&[cast("x", "c", BOOL), cast("c", "y", FLOAT)], from, &whole), Ok(vec![1.0, 0.0, 1.0, 1.0]));
        assert_eq!(result(&[cast("x", "c", BOOL), cast("c", "y", INT64)], from, &whole), Ok(vec![1.0, 0.0, 1.0, 1.0]));
        assert_eq!(result(&[cast("x", "y", FLOAT)], from, &whole), Ok(whole.to_vec()));
    }
    assert_eq!(result(&[cast("x", "y", INT32)], BOOL, &[1.0, 0.0]), Ok(vec![1.0, 0.0]));
    // the lowest 32 bits of a longer whole number
    let long = [4294967301.0, 2147483648.0, -2147483649.0, -7.0];
    assert_eq!(result(&[cast("x", "y", INT32)], INT64, &long), Ok(vec![5.0, -2147483648.0, 2147483647.0, -7.0]));
    // toward zero; every number but zero is true, one that is not a number too
    let real = [2.9, -2.9, 0.5, -0.0];
    for to in [INT32, INT64] {
        assert_eq!(result(&[cast("x", "y", to)], FLOAT, &real), Ok(vec![2.0, -2.0, 0.0, 0.0]));
    }
    assert_eq!(result(&[cast("x", "y", BOOL)], FLOAT, &[2.9, -0.5, 0.0, -0.0, f64::NAN]), Ok(vec![1.0, 1.0, 0.0, 0.0, 1.0]));
}

#[test]
fn a_whole_number_that_does_not_fit_stops_with_an_error() {
    // ONNX does not say what they are
    assert_eq!(result(&[cast("x", "y", INT64)], FLOAT, &[1.0, f64::NAN]), Err(ErrorCode::BadInput));
    assert_eq!(result(&[cast("x", "y", INT32)], FLOAT, &[3e9]), Err(ErrorCode::BadInput));
    assert_eq!(result(&[cast("x", "y", INT64)], FLOAT, &[3e9]), Ok(vec![3e9]));
    // arithmetic of 32 bits, and of 64 bits where a number is held exactly up to 2^53
    // (the evaluation node by node does not know which whole numbers are INT32: it leaves such a result to the graph)
    let by_node = |x: f64| Model::from_bytes(&model_typed(&[node("Add", &["x", "x"], "y", &[])], &[], &[("x", INT32, &[1])], &["y"], false, 17)).unwrap().run(&[given(INT32, &[x])]).map(|y| y[0].data[0]).map_err(|e| e.code);
    assert_eq!((by_node(7.0), by_node(2147483647.0)), (Ok(14.0), Err(ErrorCode::UnsupportedDtype)));
    let double = [node("Add", &["x", "x"], "y", &[])];
    let square = [node("Mul", &["x", "x"], "y", &[])];
    let big = 2147483647.0;
    assert_eq!(result(&double, INT32, &[big]), Err(ErrorCode::BadInput));
    assert_eq!(result(&double, INT64, &[big]), Ok(vec![2.0 * big]));
    assert_eq!(result(&[cast("x", "z", INT64), node("Add", &["z", "z"], "y", &[])], INT32, &[big]), Ok(vec![2.0 * big]));
    assert_eq!(result(&[node("Identity", &["x"], "z", &[]), node("Mul", &["z", "z"], "y", &[])], INT32, &[65536.0]), Err(ErrorCode::BadInput));
    assert_eq!(result(&square, INT64, &[65536.0]), Ok(vec![4294967296.0]));
    assert_eq!(result(&square, INT64, &[94906267.0]), Err(ErrorCode::BadInput));
}

#[test]
fn the_larger_or_smaller_of_a_number_and_nan_is_nan() {
    for op in ["Max", "Min"] {
        let nodes = [node("Neg", &["x"], "z", &[]), node(op, &["x", "z"], "y", &[]), node("IsNaN", &["y"], "n", &[])];
        let bytes = model_typed(&nodes, &[], &[("x", FLOAT, &[3])], &["n"], false, 17);
        let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
        assert_eq!(infer(&g, &[given(FLOAT, &[1.0, f64::NAN, -2.0])]).unwrap()[0].data, [0.0, 1.0, 0.0]);
        // a number first, not a number second
        let nodes = [node(op, &["x", "k"], "y", &[]), node("IsNaN", &["y"], "n", &[])];
        let bytes = model_typed(&nodes, &[stored("k", FLOAT, &[f64::NAN, 1.0])], &[("x", FLOAT, &[2])], &["n"], false, 17);
        let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
        assert_eq!(infer(&g, &[given(FLOAT, &[5.0, f64::NAN])]).unwrap()[0].data, [1.0, 1.0]);
    }
}

#[test]
fn nearest_positions_are_those_of_onnx_runtime_and_a_dilated_pooling_needs_its_pads() {
    // 5 positions to 3 with a scale of 0.6 in 32 bits: position 1 is (1 + 0.5) / 0.6 - 0.5 = 2 in 32 bits, and a little
    // less than 2 in 64 bits
    let resize = [node("Resize", &["x", "", "s"], "y", &[str_attr("mode", "nearest"), str_attr("nearest_mode", "floor")])];
    let bytes = model_typed(&resize, &[stored("s", FLOAT, &[1.0, 0.6])], &[("x", FLOAT, &[1, 5])], &["y"], false, 17);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let x = Tensor::new(Dtype::F32, vec![1, 5], vec![0.0, 1.0, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(infer(&g, &[x]).unwrap()[0].data, [0.0, 2.0, 3.0]);
    let pool = |dilation: i64| {
        let nodes = [node("MaxPool", &["x"], "y", &[ints_attr("kernel_shape", &[2]), ints_attr("dilations", &[dilation]), str_attr("auto_pad", "SAME_UPPER")])];
        OpGraph::from_onnx(&model_typed(&nodes, &[], &[("x", FLOAT, &[1, 1, 7])], &["y"], false, 17), &[]).map(|_| ()).map_err(|e| e.code)
    };
    assert_eq!((pool(1), pool(2)), (Ok(()), Err(ErrorCode::BadInput)));
}
