//! The parts of a divided model as ONNX files: computed with Dyne's own arithmetic they give the bits of the undivided
//! model for every assignment of its points, and the values that go between them are the ones `infer_split` counts.
//! Needs no GPU and no ONNX Runtime.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

#[path = "../../dyne-split/tests/common/mod.rs"]
mod common;

use common::{float_attr, int_attr, int_tensor, ints_attr, node, numbers, numbers_in, str_attr, tensor, Input};
use dyne_gpu::cpu::DyneCpu;
use dyne_gpu::models::{self, drawn};
use dyne_gpu::parts::{self, Pieces};
use dyne_gpu::session::Session;
use dyne_gpu::Agreement;
use dyne_split::error::ErrorCode;
use dyne_split::num::Format;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{infer, infer_split};

const WIDE: bool = true;

fn given(g: &OpGraph) -> Vec<Tensor> {
    g.inputs
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            let value = &g.values[v];
            let data = drawn(77 + k as u64, value.len(), g.format);
            match (value.int, g.format) {
                (true, _) => Tensor::new(Dtype::I64, value.dims.clone(), data.iter().map(|x| (x * 3.0).trunc()).collect()),
                (_, Format::F32) => Tensor::new(Dtype::F32, value.dims.clone(), data),
                (_, Format::F64) => Tensor::new(Dtype::F64, value.dims.clone(), data),
            }
            .unwrap()
        })
        .collect()
}

/// One device, two halves, slabs of all layers, and points scattered over three devices.
fn assignments(g: &OpGraph) -> Vec<Vec<usize>> {
    let n = g.points();
    let along: Vec<usize> = g.point_ranges().iter().flat_map(|r| (0..r.len).map(move |e| e * 3 / r.len)).collect();
    let scattered = drawn(5, n, Format::F64).iter().map(|x| ((x + 1.0) * 1.5) as usize).collect();
    vec![vec![0; n], (0..n).map(|p| p * 2 / n).collect(), along, scattered]
}

fn check(name: &str, onnx: &[u8]) -> Vec<Pieces> {
    let g = OpGraph::from_onnx(onnx, &[]).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let inputs = given(&g);
    let whole = infer(&g, &inputs).unwrap();
    let mut out = Vec::new();
    for (k, devices) in assignments(&g).into_iter().enumerate() {
        let pieces = parts::write(&g, &devices).unwrap_or_else(|e| panic!("{name}, assignment {k}: {e:?}"));
        let split = infer_split(&g, &devices, &inputs).unwrap();
        assert_eq!(pieces.sent, split.bytes, "{name}, assignment {k}: bytes between the devices");
        let mut s = Session::new(&g, &pieces, vec![Box::new(DyneCpu::new())], &vec![0; pieces.devices]).unwrap_or_else(|e| panic!("{name}, assignment {k}: {e:?}"));
        assert_eq!(s.agreement(), Agreement::BitExact);
        let got = s.run(&inputs).unwrap_or_else(|e| panic!("{name}, assignment {k}: {e:?}"));
        assert_eq!(got.outputs.len(), whole.len());
        for (a, b) in got.outputs.iter().zip(&whole) {
            assert_eq!(a.dims, b.dims);
            assert!(Agreement::BitExact.holds(&a.data, &b.data), "{name}, assignment {k}: {:?} and {:?}", a.data, b.data);
        }
        drop(s);
        out.push(pieces);
    }
    out
}

/// A model of one input `x` of 64-bit numbers, whose output is `y`.
fn of(nodes: &[Vec<u8>], stored: &[Vec<u8>], dims: &[usize]) -> Vec<u8> {
    common::model(nodes, stored, dims, WIDE)
}

#[test]
fn dense_layers() {
    for format in [Format::F32, Format::F64] {
        let pieces = check("dense", &models::dense(format, 3, 7, 3).onnx);
        // on one device everything is one file; in three slabs every layer waits for the one before it
        assert_eq!(pieces[0].pieces.len(), 1);
        assert_eq!(pieces[2].pieces.len(), 3);
        // (cut along the batch, no value is exchanged: a slab is some of the three rows)
        assert!(pieces[2].sent.iter().all(|&b| b == 0), "{:?}", pieces[2].sent);
    }
    // alpha, beta, a turned matrix and a bias
    let attrs = [float_attr("alpha", 0.5), float_attr("beta", 2.0), int_attr("transB", 1)];
    check("gemm", &of(&[node("Gemm", &["x", "w", "b"], "y", &attrs)], &[tensor("w", &[4, 5], &numbers(1, 20), WIDE), tensor("b", &[4], &numbers(2, 4), WIDE)], &[3, 5]));
    // two computed matrices in several batches
    check("product", &of(&[node("Transpose", &["x"], "t", &[ints_attr("perm", &[0, 2, 1])]), node("MatMul", &["x", "t"], "y", &[])], &[], &[2, 3, 4]));
}

#[test]
fn a_file_holds_only_the_weights_its_device_reads() {
    // one layer of 64 x 64 on four inputs, its outputs in two halves: each file has one half of the matrix
    let m = models::dense(Format::F32, 1, 64, 1);
    let g = OpGraph::from_onnx(&m.onnx, &[]).unwrap();
    let devices: Vec<usize> = (0..g.points()).map(|p| usize::from(p % 64 >= 32)).collect();
    let pieces = parts::write(&g, &devices).unwrap();
    assert_eq!(pieces.pieces.len(), 2);
    for p in &pieces.pieces {
        assert!((64 * 32 * 4..64 * 32 * 4 + 2048).contains(&p.onnx.len()), "{}", p.onnx.len());
    }
}

#[test]
fn attention_and_normalisation() {
    check("attention", &models::attention(Format::F32, 5, 8, 2).onnx);
    check("attention", &models::attention(Format::F64, 4, 6, 3).onnx);
}

#[test]
fn a_transformer_encoder_and_a_graph_network() {
    for wide in [false, true] {
        check("encoder", &common::encoder(4, wide, wide));
        check("graph network", &common::graph_network(wide));
    }
}

#[test]
fn convolutions_and_pooling() {
    check("convolution", &models::convolution(Format::F32, 8, 4).onnx);
    check("convolution", &models::convolution(Format::F64, 6, 3).onnx);
    // strides, unequal padding, dilation, groups, two samples: gaps in what is read are not sent
    let attrs = [ints_attr("strides", &[2, 3]), ints_attr("pads", &[1, 0, 2, 1]), ints_attr("dilations", &[2, 1]), int_attr("group", 2)];
    check("grouped", &of(&[node("Conv", &["x", "w", "b"], "y", &attrs)], &[tensor("w", &[4, 1, 2, 2], &numbers(1, 16), WIDE), tensor("b", &[4], &numbers(2, 4), WIDE)], &[2, 2, 5, 7]));
    check("one dimension", &of(&[node("Conv", &["x", "w"], "y", &[ints_attr("strides", &[2])])], &[tensor("w", &[2, 3, 1], &numbers(1, 6), WIDE)], &[1, 3, 9]));
    check("turned", &of(&[node("ConvTranspose", &["x", "w"], "y", &[ints_attr("strides", &[2, 2])])], &[tensor("w", &[2, 3, 3, 3], &numbers(1, 54), WIDE)], &[1, 2, 3, 3]));
    let pool = [ints_attr("kernel_shape", &[3, 3]), ints_attr("strides", &[2, 2]), ints_attr("pads", &[1, 1, 1, 1])];
    check("largest", &of(&[node("MaxPool", &["x"], "y", &pool)], &[], &[1, 2, 5, 5]));
    check("average", &of(&[node("AveragePool", &["x"], "y", &pool)], &[], &[1, 2, 5, 5]));
    check("padded average", &of(&[node("AveragePool", &["x"], "y", &[pool.to_vec(), vec![int_attr("count_include_pad", 1)]].concat())], &[], &[1, 2, 5, 5]));
}

#[test]
fn operators_element_by_element() {
    for op in ["Relu", "Tanh", "Sigmoid", "Erf", "Neg", "Reciprocal", "Exp", "Softplus", "Sin", "Cos", "Tan", "Elu", "LeakyRelu", "Gelu", "Mish"] {
        check(op, &common::model_with(&[node(op, &["x"], "y", &[])], &[], &[Input { name: "x", int: false, dims: &[Some(3), Some(4)] }], &["y"], WIDE, 20));
    }
    for op in ["Add", "Sub", "Mul", "Div", "Max", "Min"] {
        check(op, &of(&[node(op, &["x", "c"], "y", &[])], &[tensor("c", &[4], &numbers_in(1, 4, 0.5, 1.5), WIDE)], &[3, 4]));
    }
    check("clip", &of(&[node("Clip", &["x", "low", "high"], "y", &[])], &[tensor("low", &[], &[-0.25], WIDE), tensor("high", &[], &[0.5], WIDE)], &[3, 4]));
    let c = [tensor("c", &[4], &[0.1, -0.2, 0.3, 0.0], WIDE)];
    for op in ["Greater", "GreaterOrEqual", "LessOrEqual", "Equal"] {
        check(op, &of(&[node(op, &["x", "c"], "t", &[]), node("Neg", &["x"], "n", &[]), node("Where", &["t", "x", "n"], "y", &[])], &c, &[3, 4]));
    }
}

#[test]
fn sums_and_choices() {
    let axis = [int_tensor("axis", &[1], &[1])];
    for op in ["ReduceSum", "ReduceMean", "ReduceMin"] {
        check(op, &common::model_with(&[node(op, &["x", "axis"], "y", &[])], &axis, &[Input { name: "x", int: false, dims: &[Some(3), Some(4), Some(2)] }], &["y"], WIDE, 18));
    }
    check("softmax", &of(&[node("Softmax", &["x"], "y", &[int_attr("axis", 1)])], &[], &[2, 3, 4]));
    check("running sum", &of(&[node("CumSum", &["x", "axis"], "y", &[])], &[int_tensor("axis", &[], &[1])], &[2, 4]));
    check("einsum", &of(&[node("Einsum", &["x", "w"], "y", &[str_attr("equation", "ij,jk->ki")])], &[tensor("w", &[4, 2], &numbers(1, 8), WIDE)], &[3, 4]));
    let add = [str_attr("reduction", "add")];
    check("scatter", &of(&[node("Mul", &["x", "x"], "u", &[]), node("ScatterND", &["zero", "at", "u"], "y", &add)], &[tensor("zero", &[5, 2], &numbers(3, 10), WIDE), int_tensor("at", &[4, 1], &[1, 3, 1, 1])], &[4, 2]));
    // a table read by given numbers
    let inputs = [Input { name: "i", int: true, dims: &[Some(2), Some(3)] }];
    check("table", &common::model_with(&[node("Gather", &["w", "i"], "r", &[]), node("MatMul", &["r", "m"], "y", &[])], &[tensor("w", &[3, 2], &numbers(1, 6), WIDE), tensor("m", &[2, 2], &numbers(2, 4), WIDE)], &inputs, &["y"], WIDE, 17));
}

#[test]
fn what_cannot_be_written_is_named() {
    let g = OpGraph::from_onnx(&models::dense(Format::F32, 1, 4, 1).onnx, &[]).unwrap();
    assert_eq!(parts::write(&g, &[0]).unwrap_err().code, ErrorCode::BadInput);
    // an operator Dyne has no implementation of
    let dims = [Some(1), Some(4)];
    let onnx = common::model_declaring(&[node("Sinh", &["x"], "s", &[]), node("Relu", &["s"], "y", &[])], &[], &[Input { name: "x", int: false, dims: &dims }], &["y"], &[("s", &[1, 4])], WIDE, 17);
    let blocks = dyne_split::fallback::find(&onnx).unwrap();
    let g = OpGraph::from_onnx_with_fallback(&onnx, None, &[], &blocks).unwrap();
    let e = parts::write(&g, &vec![0; g.points()]).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(e.to_json().contains("Sinh"), "{}", e.to_json());
}
