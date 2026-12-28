//! Weights of an operator model left in their file, against the same model held in memory (issue #561).
//!
//! `OpGraph::from_onnx_file` leaves large stored tensors where they are. Read with every tensor left there, a model
//! must give the same bits as in memory: results on one device and split, what the devices send and keep, the
//! coupling graph, and a training step. A stored weight that is reshaped, transposed, sliced and split is followed by
//! a rule instead of a list; it is compared with the same tensor given as an input, which is followed by a list.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use std::path::PathBuf;

use common::*;
use dyne_split::coupling::Rational;
use dyne_split::error::ErrorCode;
use dyne_split::numbers::leave_weights;
use dyne_split::opcoupling::{coupling_graph, coupling_graph_with_blocks, Grain, Options};
use dyne_split::opgraph::{Elements, Kind, OpGraph};
use dyne_split::oprun::{infer, infer_split, sgd_step, sgd_step_split};

fn scratch(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-operators-stored-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Two convolutions with a residual path: one 3 x 3 with stride 2, one 1 x 1 with stride 2 that reads every
/// second row and column only, one 3 x 3 whose result is added to the shortcut, then max pooling and a dense layer.
fn residual() -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let (pad, two) = (ints_attr("pads", &[1, 1, 1, 1]), ints_attr("strides", &[2, 2]));
    let nodes = [
        node("Conv", &["x", "w0"], "c0", &[pad.clone()]),
        node("Relu", &["c0"], "r0", &[]),
        node("Conv", &["r0", "w1"], "c1", &[pad.clone(), two.clone()]),
        node("Relu", &["c1"], "r1", &[]),
        node("Conv", &["r1", "w2"], "c2", &[pad]),
        node("Conv", &["r0", "w3"], "s", &[two.clone()]),
        node("Add", &["c2", "s"], "a", &[]),
        node("Relu", &["a"], "r2", &[]),
        node("MaxPool", &["r2"], "m", &[ints_attr("kernel_shape", &[2, 2]), two]),
        node("Flatten", &["m"], "f", &[]),
        node("Gemm", &["f", "w4"], "y", &[int_attr("transB", 1)]),
    ];
    let constants = [w("w0", &[3, 2, 3, 3], 1), w("w1", &[4, 3, 3, 3], 2), w("w2", &[4, 4, 3, 3], 3), w("w3", &[4, 3, 1, 1], 4), w("w4", &[5, 16], 5)];
    model(&nodes, &constants, &[1, 2, 8, 8], false)
}

/// The same model from memory and with every stored tensor of `leave` bytes or more left in the file.
fn same(name: &str, bytes: &[u8], grain: Grain) {
    let path = scratch(&format!("{name}.onnx"), bytes);
    let held = OpGraph::from_onnx(bytes, &[]).unwrap();
    assert!(!held.leaves_weights());
    assert_eq!(OpGraph::from_onnx_file(&path, &[]).unwrap(), held, "a small model is read into memory");
    let left = OpGraph::from_onnx_file_leaving(&path, &[], Some(1)).unwrap();
    assert!(left.leaves_weights());
    assert_eq!((left.points(), left.params.len(), left.format), (held.points(), held.params.len(), held.format));
    for v in 0..held.values.len() {
        assert_eq!(left.stored(v), held.stored(v), "{name}: value {}", held.values[v].name);
    }
    let inputs: Vec<_> = held.inputs.iter().enumerate().map(|(k, &v)| input(&held.values[v].dims, 90 + k as u64, false)).collect();
    let single = infer(&held, &inputs).unwrap();
    assert!(same_bits(&infer(&left, &inputs).unwrap(), &single), "{name}: one device");
    for devices in assignments(held.points()) {
        let (a, b) = (infer_split(&left, &devices, &inputs).unwrap(), infer_split(&held, &devices, &inputs).unwrap());
        assert!(same_bits(&a.outputs, &single), "{name}: split");
        assert_eq!((a.bytes, a.memory_bytes), (b.bytes, b.memory_bytes), "{name}");
    }
    for options in [Options::new(Rational::ONE), Options { grain, ..Options::new(Rational::ONE) }] {
        assert_eq!(coupling_graph(&left, &options).unwrap(), coupling_graph(&held, &options).unwrap(), "{name}: the coupling graph");
        let (a, b) = (coupling_graph_with_blocks(&left, &options).unwrap(), coupling_graph_with_blocks(&held, &options).unwrap());
        assert_eq!(a, b, "{name}: the coupling graph with blocks");
        assert_eq!(a.expanded(&left).unwrap(), b.expanded(&held).unwrap());
    }
    // a training step brings the weights into memory
    let targets: Vec<_> = single.iter().enumerate().map(|(k, t)| input(&t.dims, 190 + k as u64, false)).collect();
    let (a, b) = (sgd_step(&left, &inputs, &targets, 0.1).unwrap(), sgd_step(&held, &inputs, &targets, 0.1).unwrap());
    assert!(a.same_bits(&b), "{name}: a training step");
    assert_eq!(a.apply(&left), b.apply(&held));
    let devices = &assignments(held.points())[1];
    assert_eq!(sgd_step_split(&left, devices, &inputs, &targets, 0.1).unwrap(), sgd_step_split(&held, devices, &inputs, &targets, 0.1).unwrap());
}

#[test]
fn a_convolutional_network() {
    same("residual", &residual(), Grain::Along { axis: 2 });
}

#[test]
fn an_encoder() {
    same("encoder", &encoder(4, false, true), Grain::Along { axis: 1 });
}

/// The weight goes through Reshape, Transpose, Slice (with a step of -2), Split and Unsqueeze before it is used.
fn moved(stored: bool) -> Vec<u8> {
    let nodes = [
        node("Reshape", &["w", "s1"], "r", &[]),
        node("Transpose", &["r"], "t", &[ints_attr("perm", &[2, 0, 1])]),
        node("Slice", &["t", "from", "to", "axes", "steps"], "c", &[]),
        node_with_outputs("Split", &["c"], &["p", "q"], &[int_attr("axis", 1)]),
        // the two dimensions left of 5 x 3 and 5 x 3 are not evenly spaced in one run: a new shape across them
        node("Reshape", &["t", "s2"], "u", &[]),
        node("Unsqueeze", &["u", "zero"], "v", &[]),
        node("Transpose", &["w"], "wt", &[]),
        node("MatMul", &["x", "p"], "a", &[]),
        node("MatMul", &["x", "q"], "b", &[]),
        node("MatMul", &["y", "v"], "d", &[]),
        node("MatMul", &["z", "wt"], "e", &[]),
    ];
    let mut constants = vec![
        int_tensor("s1", &[3], &[4, 6, 5]),
        int_tensor("from", &[2], &[4, 1]),
        int_tensor("to", &[2], &[-100, 4]),
        int_tensor("axes", &[2], &[0, 2]),
        int_tensor("steps", &[2], &[-2, 1]),
        int_tensor("s2", &[2], &[10, 12]),
        int_tensor("zero", &[1], &[0]),
    ];
    let mut inputs = vec![
        Input { name: "x", int: false, dims: &[Some(3), Some(2), Some(2)] },
        Input { name: "y", int: false, dims: &[Some(1), Some(2), Some(10)] },
        Input { name: "z", int: false, dims: &[Some(2), Some(15)] },
    ];
    if stored {
        constants.push(tensor("w", &[8, 15], &numbers(5, 120), false));
    } else {
        inputs.push(Input { name: "w", int: false, dims: &[Some(8), Some(15)] });
    }
    model_with(&nodes, &constants, &inputs, &["a", "b", "d", "e"], false, 17)
}

#[test]
fn a_weight_that_is_moved_about_is_the_same_as_an_input_that_is() {
    let path = scratch("moved.onnx", &moved(true));
    let as_input = OpGraph::from_onnx(&moved(false), &[]).unwrap();
    let mut inputs: Vec<_> = [vec![3, 2, 2], vec![1, 2, 10], vec![2, 15]].iter().enumerate().map(|(k, d)| input(d, 7 + k as u64, false)).collect();
    let rest = inputs.clone();
    inputs.push(dyne_split::onnx_run::Tensor::new(dyne_split::onnx_run::Dtype::F32, vec![8, 15], numbers(5, 120).iter().map(|&v| f64::from(v as f32)).collect()).unwrap());
    let want = infer(&as_input, &inputs).unwrap();
    for g in [OpGraph::from_onnx(&moved(true), &[]).unwrap(), OpGraph::from_onnx_file_leaving(&path, &[], Some(100)).unwrap()] {
        // at least the plainly moved ones have no list
        let even = g.values.iter().filter(|v| matches!(v.kind, Kind::View(Elements::Even(..)))).count();
        assert!(even >= 6, "{even} views without a list");
        assert!(same_bits(&infer(&g, &rest).unwrap(), &want));
    }
}

#[test]
fn a_file_is_read_without_its_weights_and_a_cut_file_stops_the_run() {
    let bytes = residual();
    let path = scratch("cut.onnx", &bytes);
    let without = leave_weights(&path, 100).unwrap();
    // all kernels and the dense layer's weights hold more than 100 bytes, but for the 4 x 3 x 1 x 1 shortcut
    let weights = 4 * (3 * 2 * 9 + 4 * 3 * 9 + 4 * 4 * 9 + 5 * 16);
    assert!(without.len() < bytes.len() - weights + 5 * 100, "{} of {} bytes", without.len(), bytes.len());
    assert_eq!(leave_weights(&path, u64::MAX).unwrap(), bytes);
    let g = OpGraph::from_onnx_file_leaving(&path, &[], Some(1)).unwrap();
    let x = [input(&[1, 2, 8, 8], 1, false)];
    infer(&g, &x).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    assert_eq!(infer(&g, &x).unwrap_err().code, ErrorCode::BadInput);
}
