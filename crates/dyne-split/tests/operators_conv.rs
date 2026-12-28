//! Convolution, pooling and the operators that move elements: one device and split, inference and a training
//! step (issue #561).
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
use dyne_split::opgraph::{Format, Kind, Op, OpGraph};
use dyne_split::oprun::{infer, infer_split, sgd_step, sgd_step_split};

#[test]
fn a_convolution_adds_in_the_order_channel_row_column() {
    // 1 sample, 2 channels of 4 x 5, 3 output channels, kernel 3 x 2, stride (1, 2), padding (1, 0, 1, 1), dilation (1, 2)
    let (c_in, h, w, m, kh, kw) = (2usize, 4usize, 5usize, 3usize, 3usize, 2usize);
    let weights = numbers(1, m * c_in * kh * kw);
    let bias = numbers(2, m);
    let x = input(&[1, c_in, h, w], 3, true);
    let attrs = [ints_attr("strides", &[1, 2]), ints_attr("pads", &[1, 0, 1, 1]), ints_attr("dilations", &[1, 2]), ints_attr("kernel_shape", &[3, 2])];
    let bytes = model(&[node("Conv", &["x", "w", "b"], "y", &attrs)], &[tensor("w", &[m, c_in, kh, kw], &weights, true), tensor("b", &[m], &bias, true)], &[1, c_in, h, w], true);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let y = &infer(&g, &[x.clone()]).unwrap()[0];
    // rows: 4 + 1 + 1 - 3 + 1 = 4; columns: (5 + 0 + 1 - ((2 - 1) * 2 + 1)) / 2 + 1 = 2
    assert_eq!(y.dims, [1, m, 4, 2]);
    for o in 0..m {
        for oy in 0..4 {
            for ox in 0..2 {
                let mut sum = 0.0f64;
                for c in 0..c_in {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let (iy, ix) = ((oy + ky) as i64 - 1, (ox * 2 + kx * 2) as i64);
                            if iy < 0 || iy >= h as i64 || ix >= w as i64 {
                                continue;
                            }
                            sum += weights[((o * c_in + c) * kh + ky) * kw + kx] * x.data[(c * h + iy as usize) * w + ix as usize];
                        }
                    }
                }
                sum += bias[o];
                assert_eq!(y.data[(o * 4 + oy) * 2 + ox].to_bits(), sum.to_bits(), "output ({o}, {oy}, {ox})");
            }
        }
    }
    // every output element is a point; the inputs are points too
    assert_eq!(g.points(), c_in * h * w + m * 4 * 2);
    let t = input(&[1, m, 4, 2], 4, true);
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
}

#[test]
fn a_convolution_in_groups_and_the_automatic_padding() {
    // 4 channels in 2 groups, 6 output channels, kernel 3, stride 2, padding chosen so that 7 elements give 4
    for pad in ["SAME_UPPER", "SAME_LOWER"] {
        let weights = numbers(5, 6 * 2 * 3);
        let bytes = model(&[node("Conv", &["x", "w"], "y", &[int_attr("group", 2), ints_attr("strides", &[2]), str_attr("auto_pad", pad)])], &[tensor("w", &[6, 2, 3], &weights, true)], &[2, 4, 7], true);
        let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
        let x = input(&[2, 4, 7], 6, true);
        let y = &infer(&g, &[x.clone()]).unwrap()[0];
        assert_eq!(y.dims, [2, 6, 4]);
        // by hand: output channel o reads the 2 channels of its group; total padding 2, one on each side
        for n in 0..2 {
            for o in 0..6 {
                for p in 0..4usize {
                    let mut sum = 0.0f64;
                    for c in 0..2 {
                        for k in 0..3 {
                            let at = (p * 2 + k) as i64 - 1;
                            if (0..7).contains(&at) {
                                sum += weights[(o * 2 + c) * 3 + k] * x.data[(n * 4 + o / 3 * 2 + c) * 7 + at as usize];
                            }
                        }
                    }
                    assert_eq!(y.data[(n * 6 + o) * 4 + p].to_bits(), sum.to_bits(), "{pad} ({n}, {o}, {p})");
                }
            }
        }
        let t = input(&[2, 6, 4], 7, true);
        check_split(&g, &[x.clone()], &[t.clone()]);
        check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
    }
}

#[test]
fn pooling_by_hand() {
    // 1 x 1 x 4 x 4, the numbers 0..16 with one changed so that a window has its largest element twice
    let mut values: Vec<f64> = (0..16).map(f64::from).collect();
    values[4] = 5.0; // window (0, 0) reads 0, 1, 5, 5: the first 5 is at row 1, column 0
    let x = Tensor::new(Dtype::F64, vec![1, 1, 4, 4], values.clone()).unwrap();
    let pool = |op: &str, attrs: &[Vec<u8>]| OpGraph::from_onnx(&model(&[node(op, &["x"], "y", attrs)], &[], &[1, 1, 4, 4], true), &[]).unwrap();
    let k2 = [ints_attr("kernel_shape", &[2, 2]), ints_attr("strides", &[2, 2])];
    let max = pool("MaxPool", &k2);
    assert_eq!(infer(&max, &[x.clone()]).unwrap()[0].data, [5.0, 7.0, 13.0, 15.0]);
    let avg = pool("AveragePool", &k2);
    // sums in window order (row, column), then one division
    assert_eq!(infer(&avg, &[x.clone()]).unwrap()[0].data, [((0.0 + 1.0) + 5.0 + 5.0) / 4.0, (2.0 + 3.0 + 6.0 + 7.0) / 4.0, (8.0 + 9.0 + 12.0 + 13.0) / 4.0, (10.0 + 11.0 + 14.0 + 15.0) / 4.0]);
    let global = pool("GlobalAveragePool", &[]);
    let all = infer(&global, &[x.clone()]).unwrap();
    assert_eq!(all[0].dims, [1, 1, 1, 1]);
    assert_eq!(all[0].data[0].to_bits(), (values.iter().fold(0.0, |s, v| s + v) / 16.0f64).to_bits());
    // padding: a window partly outside divides by the elements inside, or by the kernel's size if asked
    let padded = [ints_attr("kernel_shape", &[3, 3]), ints_attr("strides", &[3, 3]), ints_attr("pads", &[1, 1, 1, 1])];
    let inside = infer(&pool("AveragePool", &padded), &[x.clone()]).unwrap();
    assert_eq!(inside[0].dims, [1, 1, 2, 2]);
    assert_eq!(inside[0].data[0], (0.0 + 1.0 + 5.0 + 5.0) / 4.0);
    let mut with_pad = padded.to_vec();
    with_pad.push(int_attr("count_include_pad", 1));
    assert_eq!(infer(&pool("AveragePool", &with_pad), &[x.clone()]).unwrap()[0].data[0], (0.0 + 1.0 + 5.0 + 5.0) / 9.0);
    // rounding the output size up: 4 elements, kernel 3, stride 2 give 2 windows instead of 1
    let ceil = pool("MaxPool", &[ints_attr("kernel_shape", &[3, 3]), ints_attr("strides", &[2, 2]), int_attr("ceil_mode", 1)]);
    assert_eq!(infer(&ceil, &[x.clone()]).unwrap()[0].data, [10.0, 11.0, 14.0, 15.0]);

    // the gradient of a largest element goes to the first largest element of the window only
    let t = Tensor::new(Dtype::F64, vec![1, 1, 2, 2], vec![0.0; 4]).unwrap();
    for g in [&max, &avg, &global, &ceil] {
        let target = Tensor::new(Dtype::F64, g.values[g.outputs[0]].dims.clone(), vec![0.0; g.values[g.outputs[0]].len()]).unwrap();
        check_split_without_parameters(g, &x, &target);
    }
    // seen through a weight in front: y = MaxPool(x * s) with s = 1 for every element
    let scaled = OpGraph::from_onnx(&model(&[node("Mul", &["x", "s"], "xs", &[]), node("MaxPool", &["xs"], "y", &k2)], &[tensor("s", &[1, 1, 4, 4], &[1.0; 16], true)], &[1, 1, 4, 4], true), &[]).unwrap();
    let step = sgd_step(&scaled, &[x.clone()], &[t], 0.0).unwrap();
    // loss = mean of y^2: d loss / d s[e] = 2 * y / 4 * x[e] at the chosen elements (4, 7, 13, 15), 0 elsewhere
    let mut want = vec![0.0; 16];
    for (y, e) in [(5.0, 4), (7.0, 7), (13.0, 13), (15.0, 15)] {
        want[e] = 2.0 * y / 4.0 * values[e];
    }
    assert_eq!(step.gradients[0].data, want);
}

/// A model without parameters has nothing to train; its split inference is still checked, and a training step
/// must run and send nothing backward towards the inputs.
fn check_split_without_parameters(g: &OpGraph, x: &Tensor, target: &Tensor) {
    let single = infer(g, &[x.clone()]).unwrap();
    for assign in assignments(g.points()) {
        assert!(same_bits(&infer_split(g, &assign, &[x.clone()]).unwrap().outputs, &single));
        let step = sgd_step_split(g, &assign, &[x.clone()], &[target.clone()], 0.1).unwrap();
        assert!(step.step.gradients.is_empty());
        assert!(step.backward_bytes.iter().all(|&b| b == 0));
    }
}

/// A small residual network of 64-bit (`wide`) or 32-bit numbers: convolution, normalisation, `Relu`, pooling, a
/// block with a skip connection, two branches joined by `Concat`, `Transpose` and `Reshape`, a global average,
/// `Flatten` and a dense layer. Input `[2, 3, 8, 8]`, output `[2, 3]`.
fn residual_network(wide: bool) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), wide);
    let positive = |name: &str, seed: u64| tensor(name, &[4], &numbers_in(seed, 4, 0.5, 1.5), wide);
    let mut constants = vec![w("w1", &[4, 3, 3, 3], 11), w("w2", &[4, 4, 3, 3], 12), w("b2", &[4], 13), w("w3", &[4, 4, 3, 3], 14), w("w4", &[4, 2, 1, 1], 15), w("w5", &[3, 8], 16), w("b5", &[3], 17)];
    for k in 1..=3u64 {
        constants.extend([positive(&format!("s{k}"), 20 + k), w(&format!("o{k}"), &[4], 30 + k), w(&format!("m{k}"), &[4], 40 + k), positive(&format!("v{k}"), 50 + k)]);
    }
    constants.push(int_tensor("shape", &[4], &[2, 8, 4, 1]));
    let pad = ints_attr("pads", &[1, 1, 1, 1]);
    let k2 = [ints_attr("kernel_shape", &[2, 2]), ints_attr("strides", &[2, 2])];
    let nodes = [
        node("Conv", &["x", "w1"], "c1", &[pad.clone()]),
        node("BatchNormalization", &["c1", "s1", "o1", "m1", "v1"], "n1", &[]),
        node("Relu", &["n1"], "r1", &[]),
        node("MaxPool", &["r1"], "p1", &k2),
        node("Conv", &["p1", "w2", "b2"], "c2", &[pad.clone()]),
        node("BatchNormalization", &["c2", "s2", "o2", "m2", "v2"], "n2", &[]),
        node("Relu", &["n2"], "r2", &[]),
        node("Conv", &["r2", "w3"], "c3", &[pad.clone()]),
        node("BatchNormalization", &["c3", "s3", "o3", "m3", "v3"], "n3", &[]),
        node("Add", &["n3", "p1"], "sum", &[]),
        node("Relu", &["sum"], "r3", &[]),
        node("AveragePool", &["r3"], "a", &k2),
        node("Conv", &["r3", "w4"], "c4", &[int_attr("group", 2), ints_attr("strides", &[2, 2])]),
        node("Concat", &["a", "c4"], "cat", &[int_attr("axis", 1)]),
        node("Transpose", &["cat"], "tr", &[ints_attr("perm", &[0, 1, 3, 2])]),
        node("Reshape", &["tr", "shape"], "rs", &[]),
        node("GlobalAveragePool", &["rs"], "gap", &[]),
        node("Flatten", &["gap"], "fl", &[]),
        node("Gemm", &["fl", "w5", "b5"], "y", &[int_attr("transB", 1)]),
    ];
    model(&nodes, &constants, &[2, 3, 8, 8], wide)
}

#[test]
fn a_residual_network_split_has_the_bits_of_one_device() {
    for wide in [true, false] {
        let g = OpGraph::from_onnx(&residual_network(wide), &[]).unwrap();
        assert_eq!(g.format, if wide { Format::F64 } else { Format::F32 });
        // the three normalisations are folded into their convolutions; what moves elements makes no node
        let ops: Vec<&str> = g.nodes.iter().map(|n| n.onnx_op.as_str()).collect();
        assert_eq!(ops, ["Conv", "Relu", "MaxPool", "Conv", "Relu", "Conv", "Add", "Relu", "AveragePool", "Conv", "GlobalAveragePool", "Gemm"]);
        // points: the input, and every node's output except Relu and Add
        assert_eq!(g.points(), 2 * 3 * 64 + 2 * 4 * 64 + 2 * 4 * 16 * 3 + 2 * 4 * 4 * 2 + 16 + 6);
        // parameters: the weights, with one bias per convolution that had a normalisation; no statistics
        let names: Vec<&str> = g.params.iter().map(|&v| g.values[v].name.as_str()).collect();
        assert_eq!(names, ["w1", "w2", "b2", "w3", "w4", "w5", "b5", "c1.folded_bias", "c3.folded_bias"]);
        let x = input(&[2, 3, 8, 8], 60, wide);
        let t = input(&[2, 3], 61, wide);
        let y = check_split(&g, &[x.clone()], &[t.clone()]);
        assert_eq!(y[0].dims, [2, 3]);
        if wide {
            check_gradients(&g, &[x.clone()], &[t.clone()], 1e-6, 1e-6);
        } else {
            // every number of a 32-bit model is a 32-bit number
            let step = sgd_step(&g, &[x.clone()], &[t.clone()], 0.05).unwrap();
            let narrow = |t: &Tensor| t.dtype == Dtype::F32 && t.data.iter().all(|&v| f64::from(v as f32).to_bits() == v.to_bits());
            assert!(y.iter().chain(&step.gradients).chain(&step.updated).all(narrow));
        }
        // a small step lowers the loss
        let step = sgd_step(&g, &[x.clone()], &[t.clone()], 1e-3).unwrap();
        assert!(sgd_step(&step.apply(&g), &[x], &[t], 0.0).unwrap().loss < step.loss);
    }
}

#[test]
fn a_folded_normalisation_computes_what_the_separate_one_computes() {
    // the same convolution and normalisation twice: once alone (folded), once with the convolution's result also
    // read by another node (not folded: an element-by-element node)
    let constants = |wide| {
        vec![
            tensor("w", &[2, 3, 3, 3], &numbers(1, 54), wide),
            tensor("b", &[2], &numbers(2, 2), wide),
            tensor("s", &[2], &numbers_in(3, 2, 0.5, 1.5), wide),
            tensor("o", &[2], &numbers(4, 2), wide),
            tensor("m", &[2], &numbers(5, 2), wide),
            tensor("v", &[2], &numbers_in(6, 2, 0.5, 1.5), wide),
        ]
    };
    let folded = model(&[node("Conv", &["x", "w", "b"], "c", &[]), node("BatchNormalization", &["c", "s", "o", "m", "v"], "y", &[float_attr("epsilon", 1e-3)])], &constants(true), &[1, 3, 5, 5], true);
    let apart = model(
        &[node("Conv", &["x", "w", "b"], "c", &[]), node("BatchNormalization", &["c", "s", "o", "m", "v"], "n", &[float_attr("epsilon", 1e-3)]), node("Sub", &["c", "c"], "zero", &[]), node("Add", &["n", "zero"], "y", &[])],
        &constants(true),
        &[1, 3, 5, 5],
        true,
    );
    let (gf, ga) = (OpGraph::from_onnx(&folded, &[]).unwrap(), OpGraph::from_onnx(&apart, &[]).unwrap());
    assert_eq!(gf.nodes.len(), 1);
    assert!(ga.nodes.iter().any(|n| matches!(n.op, Op::BatchNorm { .. })));
    // folded: the parameters are the scaled weights and the new bias; apart: weights, bias, scale and offset
    assert_eq!(gf.params.len(), 2);
    assert_eq!(ga.params.len(), 4);
    let x = input(&[1, 3, 5, 5], 7, true);
    let (yf, ya) = (infer(&gf, &[x.clone()]).unwrap(), infer(&ga, &[x.clone()]).unwrap());
    let worst = yf[0].data.iter().zip(&ya[0].data).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-12, "folded and separate differ by {worst}");
    // the folded weights by hand, in the stated order: a = scale / sqrt(var + epsilon); W * a; (b - mean) * a + offset
    let c = constants(true);
    let read = |k: usize| Tensor::from_bytes(&c[k]).unwrap().data;
    let (w, b, s, o, m, v) = (read(0), read(1), read(2), read(3), read(4), read(5));
    let eps = f64::from(1e-3f32);
    let Kind::Const { data: wf, .. } = &gf.values[gf.params[0]].kind else { panic!() };
    let Kind::Const { data: bf, .. } = &gf.values[gf.params[1]].kind else { panic!() };
    let (wf, bf) = (wf.held().unwrap(), bf.held().unwrap());
    for ch in 0..2 {
        let a = s[ch] / (v[ch] + eps).sqrt();
        assert_eq!(bf[ch].to_bits(), ((b[ch] - m[ch]) * a + o[ch]).to_bits());
        for e in 0..27 {
            assert_eq!(wf[ch * 27 + e].to_bits(), (w[ch * 27 + e] * a).to_bits());
        }
    }
    // both train: split equals one device, gradients are slopes
    let t = input(&[1, 2, 3, 3], 8, true);
    for g in [&gf, &ga] {
        check_split(g, &[x.clone()], &[t.clone()]);
        check_gradients(g, &[x.clone()], &[t.clone()], 1e-6, 1e-7);
    }
}

#[test]
fn what_a_split_convolution_sends() {
    // 1 channel of 1 x 4, kernel 1 x 2, no padding: 3 outputs; output p reads inputs p and p + 1
    let bytes = model(&[node("Conv", &["x", "w"], "y", &[])], &[tensor("w", &[1, 1, 1, 2], &[0.5, -0.25], true)], &[1, 1, 1, 4], true);
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let x = input(&[1, 1, 1, 4], 1, true);
    let t = input(&[1, 1, 1, 3], 2, true);
    // points 0..4 the inputs, 4..7 the outputs; inputs 0, 1 and output 0 on device 0, the rest on device 1
    let s = sgd_step_split(&g, &[0, 0, 1, 1, 0, 1, 1], &[x.clone()], &[t.clone()], 0.1).unwrap();
    // forward: output 1 (device 1) reads input 1 (device 0): one number of 8 bytes; nothing the other way
    assert_eq!(s.forward_bytes, [0, 8, 0, 0]);
    // backward: nothing goes towards inputs. Both devices read both weights; device 0 reads them first (output 0),
    // so it adds their gradients: device 1 sends 2 outputs x 2 weights terms, and gets the 2 new weights back
    assert_eq!(s.backward_bytes, [0, 0, 32, 0]);
    assert_eq!(s.update_bytes, [0, 16, 0, 0]);
    // device 0 keeps inputs 0, 1, output 0 and the 2 weights; device 1 inputs 2, 3, outputs 1, 2, the copy of input 1 and the 2 weights
    assert_eq!(s.memory_bytes, [5 * 8, 7 * 8]);
    assert!(s.step.same_bits(&sgd_step(&g, &[x], &[t], 0.1).unwrap()));
}

#[test]
fn forms_that_are_not_read_stop_with_a_code() {
    let w = tensor("w", &[2, 3, 3, 3], &numbers(1, 54), false);
    let code = |nodes: &[Vec<u8>], constants: &[Vec<u8>]| OpGraph::from_onnx(&model(nodes, constants, &[1, 3, 5, 5], false), &[]).unwrap_err();
    // operators outside the list: all of them, with counts
    let e = code(&[node("Conv", &["x", "w"], "c", &[]), node("LSTM", &["c"], "l", &[]), node("NonZero", &["l"], "r", &[]), node("LSTM", &["r"], "y", &[])], &[w.clone()]);
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(e.to_json().contains("\"count\":2") && e.to_json().contains("LSTM") && e.to_json().contains("NonZero"), "{}", e.to_json());
    // channels that do not fit, a kernel larger than the padded input, a wrong number of pads
    assert_eq!(code(&[node("Conv", &["x", "w"], "y", &[int_attr("group", 3)])], &[w.clone()]).code, ErrorCode::BadInput);
    assert_eq!(code(&[node("MaxPool", &["x"], "y", &[ints_attr("kernel_shape", &[7, 7])])], &[]).code, ErrorCode::BadInput);
    assert_eq!(code(&[node("Conv", &["x", "w"], "y", &[ints_attr("pads", &[1, 1])])], &[w.clone()]).code, ErrorCode::BadInput);
    // a target shape that is computed, not stored: E_DYNAMIC_SHAPE
    assert_eq!(code(&[node("Reshape", &["x", "x"], "y", &[])], &[]).code, ErrorCode::DynamicShape);
}

#[test]
fn an_open_dimension_is_fixed_by_the_caller() {
    let w = tensor("w", &[2, 3, 3, 3], &numbers(1, 54), false);
    let bytes = model_with(&[node("Conv", &["x", "w"], "y", &[])], &[w], &[Input { name: "x", int: false, dims: &[None, Some(3), Some(5), Some(5)] }], &["y"], false, 20);
    assert_eq!(OpGraph::from_onnx(&bytes, &[]).unwrap_err().code, ErrorCode::DynamicShape);
    let g = OpGraph::from_onnx(&bytes, &[("x", &[4, 3, 5, 5])]).unwrap();
    // the empty name stands for the first input
    assert_eq!(OpGraph::from_onnx(&bytes, &[("", &[4, 3, 5, 5])]).unwrap(), g);
    assert_eq!(g.values[g.outputs[0]].dims, [4, 2, 3, 3]);
    // a shape that contradicts a declared dimension is refused
    assert_eq!(OpGraph::from_onnx(&bytes, &[("x", &[4, 2, 5, 5])]).unwrap_err().code, ErrorCode::BadInput);
}

#[test]
fn weights_kept_in_a_separate_file_are_read() {
    // the same convolution twice: the weights inside the file, and in a file next to it, at an offset
    let weights = numbers(1, 2 * 3 * 3 * 3);
    let inside = model(&[node("Conv", &["x", "w"], "y", &[])], &[tensor("w", &[2, 3, 3, 3], &weights, false)], &[1, 3, 5, 5], false);
    let dir = std::env::temp_dir().join(format!("dyne-operators-external-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut data = vec![0xAAu8; 16];
    data.extend(weights.iter().flat_map(|v| (*v as f32).to_le_bytes()));
    data.extend([0x55u8; 8]);
    std::fs::write(dir.join("weights.bin"), &data).unwrap();
    let outside = model(&[node("Conv", &["x", "w"], "y", &[])], &[external_tensor("w", &[2, 3, 3, 3], "weights.bin", 16, 54 * 4)], &[1, 3, 5, 5], false);
    std::fs::write(dir.join("model.onnx"), &outside).unwrap();
    let x = input(&[1, 3, 5, 5], 2, false);
    let want = infer(&OpGraph::from_onnx(&inside, &[]).unwrap(), &[x.clone()]).unwrap();
    assert_eq!(OpGraph::external_files(&outside).unwrap(), ["weights.bin"]);
    assert!(OpGraph::external_files(&inside).unwrap().is_empty());
    let g = OpGraph::from_onnx_file(dir.join("model.onnx"), &[]).unwrap();
    assert!(same_bits(&infer(&g, &[x.clone()]).unwrap(), &want));
    assert!(same_bits(&dyne_split::onnx_run::Model::from_file(dir.join("model.onnx")).unwrap().run(&[x]).unwrap(), &want));
    // without the directory the weights cannot be found; a file outside the directory, or too short, is refused
    assert_eq!(OpGraph::from_onnx(&outside, &[]).unwrap_err().code, ErrorCode::BadInput);
    for (location, offset) in [("../weights.bin", 16), ("weights.bin", 32)] {
        let bad = model(&[node("Conv", &["x", "w"], "y", &[])], &[external_tensor("w", &[2, 3, 3, 3], location, offset, 54 * 4)], &[1, 3, 5, 5], false);
        std::fs::write(dir.join("bad.onnx"), &bad).unwrap();
        assert_eq!(OpGraph::from_onnx_file(dir.join("bad.onnx"), &[]).unwrap_err().code, ErrorCode::BadInput, "{location} at {offset}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_average_over_a_last_window_that_reaches_beyond_the_padding() {
    // 4 elements 1, 2, 3, 4 with one cell of padding on each side, kernel 3, stride 2, the output size rounded up:
    // windows start at padded positions 0, 2, 4; the last one holds the 4, one cell of padding, and one position
    // beyond the padding, which is no cell
    let x = Tensor::new(Dtype::F64, vec![1, 1, 4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let pool = |attrs: &[Vec<u8>]| infer(&OpGraph::from_onnx(&model(&[node("AveragePool", &["x"], "y", attrs)], &[], &[1, 1, 4], true), &[]).unwrap(), &[x.clone()]).unwrap().remove(0);
    let base = [ints_attr("kernel_shape", &[3]), ints_attr("strides", &[2]), ints_attr("pads", &[1, 1]), int_attr("ceil_mode", 1)];
    // dividing by the elements inside the input
    assert_eq!(pool(&base).data, [(1.0 + 2.0) / 2.0, (2.0 + 3.0 + 4.0) / 3.0, 4.0 / 1.0]);
    // counting the padding: always by the kernel's size (3), also for the last window, as ONNX's own cases
    // for single nodes expect
    let mut counted = base.to_vec();
    counted.push(int_attr("count_include_pad", 1));
    assert_eq!(pool(&counted).data, [(1.0 + 2.0) / 3.0, (2.0 + 3.0 + 4.0) / 3.0, 4.0 / 3.0]);
    // a window that would start beyond the input and its left padding is no window: 3 elements, kernel 1,
    // stride 2, padding (0, 2), rounded up, would give 3 windows by the formula and has 2
    let x3 = Tensor::new(Dtype::F64, vec![1, 1, 3], vec![1.0, 2.0, 3.0]).unwrap();
    let g = OpGraph::from_onnx(&model(&[node("AveragePool", &["x"], "y", &[ints_attr("kernel_shape", &[1]), ints_attr("strides", &[2]), ints_attr("pads", &[0, 2]), int_attr("ceil_mode", 1)])], &[], &[1, 1, 3], true), &[]).unwrap();
    assert_eq!(infer(&g, &[x3]).unwrap()[0].data, [1.0, 3.0]);
}

#[test]
fn a_sum_over_a_tensor_without_elements() {
    // [2, 0, 4] summed over the empty axis: [2, 1, 4] zeros; the mean over nothing is refused; neither panics
    let dims = [Some(2), Some(0), Some(4)];
    let build = |op: &str| OpGraph::from_onnx(&model_with(&[node(op, &["x"], "y", &[ints_attr("axes", &[1])])], &[], &[Input { name: "x", int: false, dims: &dims }], &["y"], true, 12), &[]);
    let g = build("ReduceSum").unwrap();
    let x = Tensor::new(Dtype::F64, vec![2, 0, 4], vec![]).unwrap();
    let y = infer(&g, &[x.clone()]).unwrap();
    assert_eq!((y[0].dims.clone(), y[0].data.clone()), (vec![2, 1, 4], vec![0.0; 8]));
    assert_eq!(build("ReduceMean").unwrap_err().code, ErrorCode::BadInput);
    // the evaluator too
    let bytes = model_with(&[node("ReduceSum", &["x"], "y", &[ints_attr("axes", &[1])])], &[], &[Input { name: "x", int: false, dims: &dims }], &["y"], true, 12);
    assert_eq!(dyne_split::onnx_run::Model::from_bytes(&bytes).unwrap().run(&[x]).unwrap()[0].data, vec![0.0; 8]);
}

#[test]
fn a_transposed_convolution_by_hand() {
    // 2 channels of 3 x 3 to 3 channels, kernel 3 x 2, stride (2, 1), padding (1, 0, 0, 1), one extra row
    let (c_in, m, kh, kw) = (2usize, 3usize, 3usize, 2usize);
    let weights = numbers(1, c_in * m * kh * kw);
    let bias = numbers(2, m);
    let x = input(&[1, c_in, 3, 3], 3, true);
    let attrs = [ints_attr("strides", &[2, 1]), ints_attr("pads", &[1, 0, 0, 1]), ints_attr("output_padding", &[1, 0])];
    let g = OpGraph::from_onnx(&model(&[node("ConvTranspose", &["x", "w", "b"], "y", &attrs)], &[tensor("w", &[c_in, m, kh, kw], &weights, true), tensor("b", &[m], &bias, true)], &[1, c_in, 3, 3], true), &[]).unwrap();
    let y = &infer(&g, &[x.clone()]).unwrap()[0];
    // rows: 2 * (3 - 1) + 1 + (3 - 1) + 1 - 1 - 0 = 7; columns: (3 - 1) + (2 - 1) + 1 - 0 - 1 = 3
    assert_eq!(y.dims, [1, m, 7, 3]);
    // by scattering: every input element adds weight * value to the outputs its kernel covers; the sum of an
    // output element is then taken in the order (input channel, kernel row, kernel column)
    for o in 0..m {
        for oy in 0..7usize {
            for ox in 0..3usize {
                let mut sum = 0.0f64;
                for c in 0..c_in {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            // output row = input row * 2 + kernel row - 1; output column = input column + kernel column
                            let (ry, rx) = (oy as i64 + 1 - ky as i64, ox as i64 - kx as i64);
                            if ry < 0 || ry % 2 != 0 || ry / 2 >= 3 || rx < 0 || rx >= 3 {
                                continue;
                            }
                            sum += weights[((c * m + o) * kh + ky) * kw + kx] * x.data[(c * 3 + ry as usize / 2) * 3 + rx as usize];
                        }
                    }
                }
                sum += bias[o];
                assert_eq!(y.data[(o * 7 + oy) * 3 + ox].to_bits(), sum.to_bits(), "output ({o}, {oy}, {ox})");
            }
        }
    }
    let t = input(&[1, m, 7, 3], 4, true);
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
    // in groups, 32-bit
    let g = OpGraph::from_onnx(&model(&[node("ConvTranspose", &["x", "w"], "y", &[int_attr("group", 2), ints_attr("strides", &[2])])], &[tensor("w", &[4, 3, 2], &numbers(5, 24), false)], &[2, 4, 5], false), &[]).unwrap();
    assert_eq!(g.values[g.outputs[0]].dims, [2, 6, 10]);
    check_split(&g, &[input(&[2, 4, 5], 6, false)], &[input(&[2, 6, 10], 7, false)]);
}

#[test]
fn resizing_by_the_nearest_element_and_by_interpolation() {
    let x = Tensor::new(Dtype::F64, vec![1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let resize = |attrs: &[Vec<u8>], scales: &[f64]| OpGraph::from_onnx(&model(&[node("Resize", &["x", "", "scales"], "y", attrs)], &[tensor("scales", &[4], scales, true)], &[1, 1, 2, 2], true), &[]).unwrap();
    // nearest, twice the size: every element four times; no node
    let near = resize(&[str_attr("mode", "nearest"), str_attr("coordinate_transformation_mode", "asymmetric"), str_attr("nearest_mode", "floor")], &[1.0, 1.0, 2.0, 2.0]);
    assert!(near.nodes.is_empty());
    assert_eq!(infer(&near, &[x.clone()]).unwrap()[0].data, [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0]);
    // linear with the corners kept: 2 -> 3 along both axes; the middle is the mean of its neighbours
    let lin = resize(&[str_attr("mode", "linear"), str_attr("coordinate_transformation_mode", "align_corners")], &[1.0, 1.0, 1.5, 1.5]);
    let y = infer(&lin, &[x.clone()]).unwrap();
    assert_eq!(y[0].dims, [1, 1, 3, 3]);
    assert_eq!(y[0].data, [1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0]);
    // linear at half-pixel positions, 2 -> 4 along the last axis: 1, 1.25, 1.75, 2
    let half = resize(&[str_attr("mode", "linear")], &[1.0, 1.0, 1.0, 2.0]);
    assert_eq!(infer(&half, &[x.clone()]).unwrap()[0].data, [1.0, 1.25, 1.75, 2.0, 3.0, 3.25, 3.75, 4.0]);
    // the size given instead of the scales
    let sized = OpGraph::from_onnx(&model(&[node("Resize", &["x", "", "", "sizes"], "y", &[str_attr("mode", "linear"), str_attr("coordinate_transformation_mode", "align_corners")])], &[int_tensor("sizes", &[4], &[1, 1, 3, 3])], &[1, 1, 2, 2], true), &[]).unwrap();
    assert!(same_bits(&infer(&sized, &[x.clone()]).unwrap(), &y));
    // split and trained behind a weight
    let g = OpGraph::from_onnx(
        &model(&[node("Mul", &["x", "k"], "xk", &[]), node("Resize", &["xk", "", "scales"], "y", &[str_attr("mode", "linear")])], &[tensor("k", &[1, 1, 2, 2], &numbers_in(1, 4, 0.5, 1.5), true), tensor("scales", &[4], &[1.0, 1.0, 2.5, 1.5], true)], &[1, 1, 2, 2], true),
        &[],
    )
    .unwrap();
    let t = input(&[1, 1, 5, 3], 2, true);
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
}

/// The expected values are ONNX Runtime 1.29.0's (CPU, optimisations off, one thread) for the same models.
#[test]
fn resizing_by_cubic_interpolation() {
    let x = Tensor::new(Dtype::F32, vec![1, 1, 3, 4], vec![1.0, 2.0, 4.0, 8.0, 3.0, 5.0, 9.0, 2.0, 0.0, 1.0, 7.0, 6.0]).unwrap();
    let resize = |attrs: &[Vec<u8>], scales: &[f64]| {
        let attrs = [&[str_attr("mode", "cubic")], attrs].concat();
        OpGraph::from_onnx(&model(&[node("Resize", &["x", "", "scales"], "y", &attrs)], &[tensor("scales", &[4], scales, false)], &[1, 1, 3, 4], false), &[]).unwrap()
    };
    let cases: [(OpGraph, &[usize], &[f64]); 4] = [
        (
            resize(&[], &[1.0, 1.0, 1.0, 1.5]),
            &[1, 1, 3, 6],
            &[0.9131949, 1.3125, 2.3044014, 3.3831034, 6.1875, 8.347222, 2.82639, 3.625, 5.8692136, 9.068287, 5.875, 1.3923628, -0.08680558, -0.0625, 1.9652803, 6.243057, 7.0625, 5.9131956],
        ),
        // 4 * 1.05 is 4 again: the size of that axis stays and the positions still move
        (resize(&[], &[1.0, 1.0, 0.7, 1.05]), &[1, 1, 2, 4], &[1.4409288, 2.5018287, 4.665287, 6.5403023, 1.1213641, 2.215883, 7.7208443, 4.896534]),
        (
            resize(&[int_attr("exclude_outside", 1), float_attr("cubic_coeff_a", -0.5)], &[1.0, 1.0, 1.4, 0.8]),
            &[1, 1, 4, 3],
            &[0.94668806, 2.3414085, 6.9317918, 2.4294043, 5.2082515, 5.32168, 2.465677, 6.1773367, 4.816596, 0.041006524, 3.1914063, 6.567789],
        ),
        (
            resize(&[str_attr("coordinate_transformation_mode", "align_corners")], &[1.0, 1.0, 1.0, 1.5]),
            &[1, 1, 3, 6],
            &[1.0, 1.3959997, 2.3520029, 3.2880006, 5.768, 8.0, 3.0, 3.7919986, 6.064002, 9.016001, 6.715998, 2.0, 0.0, -0.03600025, 2.1760025, 6.064, 7.26, 6.0],
        ),
    ];
    for (k, (g, dims, want)) in cases.iter().enumerate() {
        let y = &infer(g, &[x.clone()]).unwrap()[0];
        assert_eq!(y.dims, *dims, "case {k}");
        for (a, b) in y.data.iter().zip(*want) {
            assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "case {k}: {a} and {b}");
        }
    }
}

/// A position embedding of another size than the image's, as vision transformers store it: it is interpolated from
/// the weights alone and then added. A training step reaches it through the interpolation.
#[test]
fn an_interpolated_weight_is_split_and_trained() {
    let of = |wide: bool| {
        let nodes = [
            node("Resize", &["embedding", "", "scales"], "moved", &[str_attr("mode", "cubic")]),
            node("Reshape", &["moved", "tokens"], "rows", &[]),
            node("Transpose", &["rows"], "positions", &[ints_attr("perm", &[1, 0])]),
            node("Add", &["x", "positions"], "h", &[]),
            node("MatMul", &["h", "w"], "y", &[]),
        ];
        let constants = [tensor("embedding", &[1, 2, 5, 5], &numbers(1, 50), wide), tensor("scales", &[4], &[1.0, 1.0, 0.62, 0.62], wide), int_tensor("tokens", &[2], &[2, 9]), tensor("w", &[2, 3], &numbers(2, 6), wide)];
        OpGraph::from_onnx(&model(&nodes, &constants, &[9, 2], wide), &[]).unwrap()
    };
    for wide in [true, false] {
        let g = of(wide);
        let (x, t) = (input(&[9, 2], 3, wide), input(&[9, 3], 4, wide));
        check_split(&g, &[x.clone()], &[t.clone()]);
        if wide {
            check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
        }
    }
    // element by element on weights alone: the stored numbers become points, and training reaches both weights
    for wide in [true, false] {
        let nodes = [node("Mul", &["w", "s"], "scaled", &[]), node("Neg", &["scaled"], "minus", &[]), node("MatMul", &["x", "minus"], "y", &[])];
        let g = OpGraph::from_onnx(&model(&nodes, &[tensor("w", &[2, 3], &numbers(2, 6), wide), tensor("s", &[1], &[1.5], wide)], &[9, 2], wide), &[]).unwrap();
        assert_eq!(g.points(), 9 * 2 + 6 + 9 * 3);
        let (x, t) = (input(&[9, 2], 3, wide), input(&[9, 3], 4, wide));
        check_split(&g, &[x.clone()], &[t.clone()]);
        if wide {
            check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
        }
    }
    // only a part of the result reads weights alone (a class token joined to the input's rows): those elements get points
    let nodes = [node("Concat", &["token", "x"], "all", &[int_attr("axis", 0)]), node("Add", &["all", "p"], "h", &[]), node("MatMul", &["h", "w"], "y", &[])];
    let constants = [tensor("token", &[1, 2], &numbers(1, 2), true), tensor("p", &[4, 2], &numbers(2, 8), true), tensor("w", &[2, 3], &numbers(3, 6), true)];
    let g = OpGraph::from_onnx(&model(&nodes, &constants, &[3, 2], true), &[]).unwrap();
    assert_eq!(g.points(), 3 * 2 + 2 + 4 * 3);
    let (x, t) = (input(&[3, 2], 3, true), input(&[4, 3], 4, true));
    check_split(&g, &[x.clone()], &[t.clone()]);
    check_gradients(&g, &[x], &[t], 1e-6, 1e-7);
}
