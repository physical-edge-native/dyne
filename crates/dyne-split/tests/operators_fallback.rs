//! A model with operators Dyne does not implement: the nodes that use them are a fallback block, one unit of
//! the coupling graph that is not cut and that something else runs (issue #561).
//!
//! The model is built in the test; the block is run by a stand-in written here, not by ONNX Runtime.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

mod common;

use common::*;
use dyne_split::coupling::Rational;
use dyne_split::error::ErrorCode;
use dyne_split::fallback::{self, FallbackBlock, Runner};
use dyne_split::onnx_run::Tensor;
use dyne_split::opcoupling::{coupling_graph, point_graph, Options};
use dyne_split::opgraph::{Op, OpGraph};
use dyne_split::oprun::{infer, infer_split, infer_split_with, infer_with, sgd_step};

/// Conv, then Sinh and Cosh (not implemented: one block), then Relu and a dense layer. `x` is `[1, 1, 4, 4]`.
fn model_bytes() -> Vec<u8> {
    let nodes = [
        node("Conv", &["x", "w"], "c", &[]),
        node("Sinh", &["c"], "s", &[]),
        node("Cosh", &["s"], "h", &[]),
        node("Relu", &["h"], "r", &[]),
        node("Flatten", &["r"], "f", &[]),
        node("Gemm", &["f", "w2"], "y", &[int_attr("transB", 1)]),
    ];
    let constants = [tensor("w", &[2, 1, 3, 3], &numbers(1, 18), true), tensor("w2", &[3, 8], &numbers(2, 24), true)];
    let dims = [Some(1), Some(1), Some(4), Some(4)];
    model_declaring(&nodes, &constants, &[Input { name: "x", int: false, dims: &dims }], &["y"], &[("c", &[1, 2, 2, 2]), ("s", &[1, 2, 2, 2]), ("h", &[1, 2, 2, 2])], true, 17)
}

/// Runs the block of this test: cosh(sinh(x)), element by element.
struct StandIn;

impl Runner for StandIn {
    fn run(&self, block: &FallbackBlock, inputs: &[Tensor]) -> dyne_split::error::SplitResult<Vec<Tensor>> {
        assert_eq!(block.operators, ["Cosh", "Sinh"]);
        let mut out = inputs[0].clone();
        for v in &mut out.data {
            *v = libm::cosh(libm::sinh(*v));
        }
        Ok(vec![out])
    }
}

#[test]
fn a_fallback_block_is_one_unit_and_is_run_as_a_whole() {
    let bytes = model_bytes();
    // without the blocks the model is refused, with the operators listed
    let e = OpGraph::from_onnx(&bytes, &[]).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(e.to_json().contains("Sinh") && e.to_json().contains("Cosh"));
    let blocks = fallback::find(&bytes).unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!((blocks[0].inputs.clone(), blocks[0].outputs.clone()), (vec!["c".to_string()], vec!["h".to_string()]));
    let g = OpGraph::from_onnx_with_fallback(&bytes, None, &[], &blocks).unwrap();
    let ops: Vec<&str> = g.nodes.iter().map(|n| n.onnx_op.as_str()).collect();
    assert_eq!(ops, ["Conv", "Cosh+Sinh", "Relu", "Gemm"]);
    assert!(matches!(g.nodes[1].op, Op::Fallback { block: 0, output: 0, .. }));
    // the block's output has the declared shape and its 8 elements are points
    assert_eq!(g.values[g.nodes[1].out].dims, [1, 2, 2, 2]);
    assert_eq!(g.points(), 16 + 8 + 8 + 3);
    // one device: the stand-in is called once; without a runner the run stops, naming the operators
    let x = input(&[1, 1, 4, 4], 3, true);
    let y = infer_with(&g, &[x.clone()], &StandIn).unwrap();
    let e = infer(&g, &[x.clone()]).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(e.to_json().contains("Sinh"));
    // by hand for one output: the same graph with the block's function applied in the test
    let conv = OpGraph::from_onnx(&model(&[node("Conv", &["x", "w"], "y", &[])], &[tensor("w", &[2, 1, 3, 3], &numbers(1, 18), true)], &[1, 1, 4, 4], true), &[]).unwrap();
    let c = infer(&conv, &[x.clone()]).unwrap();
    let w2 = numbers(2, 24);
    let mut sum = 0.0f64;
    for j in 0..8 {
        let h = libm::cosh(libm::sinh(c[0].data[j]));
        sum += h.max(0.0) * w2[j];
    }
    assert_eq!(y[0].data[0].to_bits(), sum.to_bits());

    // the coupling graph: the block's 8 points are one unit that requires the runtime, with the block's figures
    let coupling = coupling_graph(&g, &Options::new(Rational::new(1, 1).unwrap())).unwrap();
    assert_eq!(coupling.graph.units().len(), 16 + 8 + 1 + 3);
    assert_eq!(coupling.fallback.len(), 1);
    let (unit, block) = &coupling.fallback[0];
    let u = &coupling.graph.units()[*unit as usize];
    assert_eq!(u.requires.as_deref(), Some(fallback::RUNTIME));
    assert_eq!((u.compute, u.memory), (block.compute, block.memory()));
    assert!(coupling.graph.units().iter().filter(|v| v.id != *unit).all(|v| v.requires.is_none()));
    // it reads the 8 outputs of the convolution and the 3 dense rows read it
    assert_eq!(coupling.graph.couplings().iter().filter(|e| e.dst == *unit).count(), 8);
    assert_eq!(coupling.graph.couplings().iter().filter(|e| e.src == *unit).count(), 3);
    assert_eq!(point_graph(&g, Rational::new(1, 1).unwrap()).unwrap_err().code, ErrorCode::BadInput);

    // split: the block on device 1, the rest scattered over devices 0 and 2: the result of one device
    let part: Vec<usize> = coupling.graph.units().iter().map(|v| if v.id == *unit { 1 } else { (v.id % 2) as usize * 2 }).collect();
    let devices = coupling.device_of_point(&part).unwrap();
    let run = infer_split_with(&g, &devices, &[x.clone()], &StandIn).unwrap();
    assert!(same_bits(&run.outputs, &y));
    // the block's device receives the 8 values it reads (each once) and sends its 8 results to devices 0 and 2
    let to_block: u64 = [0usize, 2].iter().map(|&a| run.bytes[a * 3 + 1]).sum();
    assert_eq!(to_block, 8 * 8);
    assert!(run.bytes[3] > 0 && run.bytes[5] > 0);
    // a block is not cut; and a split run needs a runner too
    let mut cut = devices.iter().copied().collect::<Vec<usize>>();
    cut[16 + 8] = 0;
    assert_eq!(infer_split_with(&g, &cut, &[x.clone()], &StandIn).unwrap_err().code, ErrorCode::BadInput);
    assert_eq!(infer_split(&g, &devices, &[x.clone()]).unwrap_err().code, ErrorCode::UnsupportedOp);
    // a model with a block cannot be trained
    let e = sgd_step(&g, &[x], &[input(&[1, 3], 4, true)], 0.1).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
}

#[test]
fn a_block_whose_output_has_no_declared_shape_is_refused() {
    let nodes = [node("Mean", &["x"], "s", &[]), node("Relu", &["s"], "y", &[])];
    let dims = [Some(1), Some(4)];
    let inputs = [Input { name: "x", int: false, dims: &dims }];
    // with the shape declared the model is read; the block is found either way only if its values are declared
    let declared = model_declaring(&nodes, &[], &inputs, &["y"], &[("s", &[1, 4])], true, 17);
    let blocks = fallback::find(&declared).unwrap();
    assert!(OpGraph::from_onnx_with_fallback(&declared, None, &[], &blocks).is_ok());
    let bare = model_with(&nodes, &[], &inputs, &["y"], true, 17);
    assert_eq!(OpGraph::from_onnx_with_fallback(&bare, None, &[], &blocks).unwrap_err().code, ErrorCode::DynamicShape);
}

#[test]
fn a_blocks_large_weight_stays_in_the_file_and_the_block_is_the_same() {
    // the slope takes 1 MiB, the size from which a weight is left in the file
    let n = 1usize << 18;
    let nodes = [node("PRelu", &["x", "slope"], "p", &[]), node("Relu", &["p"], "y", &[])];
    let dims = [Some(1), Some(n)];
    let bytes = model_declaring(&nodes, &[tensor("slope", &[1, n], &numbers(1, n), false)], &[Input { name: "x", int: false, dims: &dims }], &["y"], &[("p", &[1, n])], false, 17);
    let path = std::env::temp_dir().join(format!("dyne-fallback-left-{}.onnx", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let blocks = fallback::find(&bytes).unwrap();
    assert_eq!(blocks[0].weight_bytes, 4 * n as u64);
    assert_eq!(fallback::find_file(&path).unwrap(), blocks);
    let held = OpGraph::from_onnx_with_fallback(&bytes, None, &[], &blocks).unwrap();
    let left = OpGraph::from_onnx_file_with_fallback(&path, &[], &blocks).unwrap();
    assert!(left.leaves_weights() && !held.leaves_weights());
    assert_eq!(left.fallback, held.fallback);
    assert_eq!(left.points(), held.points());
    // the file itself is not one of the separate files of its weights
    assert!(OpGraph::external_files_of(&path).unwrap().is_empty());
    std::fs::remove_file(&path).unwrap();
}
