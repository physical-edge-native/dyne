//! A small writer of ONNX files and a few helpers, for the tests of the operators (issue #561).
//!
//! The models of these tests are built here, number by number; no model file and no weights are stored.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.
#![allow(dead_code)]

use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::{Kind, OpGraph};

fn varint(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}
fn bytes_field(number: u64, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    varint(number << 3 | 2, &mut out);
    varint(body.len() as u64, &mut out);
    out.extend_from_slice(body);
    out
}
fn int_field(number: u64, v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    varint(number << 3, &mut out);
    varint(v, &mut out);
    out
}

/// A stored tensor of 64-bit (`wide`) or 32-bit floating point.
pub fn tensor(name: &str, dims: &[usize], values: &[f64], wide: bool) -> Vec<u8> {
    assert_eq!(dims.iter().product::<usize>(), values.len(), "tensor {name}");
    let mut t = Vec::new();
    for &d in dims {
        t.extend(int_field(1, d as u64));
    }
    t.extend(int_field(2, if wide { 11 } else { 1 }));
    t.extend(bytes_field(8, name.as_bytes()));
    let raw: Vec<u8> = if wide { values.iter().flat_map(|v| v.to_le_bytes()).collect() } else { values.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect() };
    t.extend(bytes_field(9, &raw));
    t
}

/// A stored tensor of 64-bit whole numbers.
pub fn int_tensor(name: &str, dims: &[usize], values: &[i64]) -> Vec<u8> {
    assert_eq!(dims.iter().product::<usize>(), values.len(), "tensor {name}");
    let mut t = Vec::new();
    for &d in dims {
        t.extend(int_field(1, d as u64));
    }
    t.extend(int_field(2, 7));
    t.extend(bytes_field(8, name.as_bytes()));
    t.extend(bytes_field(9, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
    t
}

pub fn int_attr(name: &str, v: i64) -> Vec<u8> {
    let mut a = bytes_field(1, name.as_bytes());
    a.extend(int_field(3, v as u64));
    a.extend(int_field(20, 2));
    a
}
pub fn ints_attr(name: &str, v: &[i64]) -> Vec<u8> {
    let mut a = bytes_field(1, name.as_bytes());
    for &x in v {
        a.extend(int_field(8, x as u64));
    }
    a.extend(int_field(20, 7));
    a
}
pub fn float_attr(name: &str, v: f32) -> Vec<u8> {
    let mut a = bytes_field(1, name.as_bytes());
    varint(2 << 3 | 5, &mut a);
    a.extend(v.to_le_bytes());
    a.extend(int_field(20, 1));
    a
}
pub fn str_attr(name: &str, v: &str) -> Vec<u8> {
    let mut a = bytes_field(1, name.as_bytes());
    a.extend(bytes_field(4, v.as_bytes()));
    a.extend(int_field(20, 3));
    a
}
pub fn tensor_attr(name: &str, t: &[u8]) -> Vec<u8> {
    let mut a = bytes_field(1, name.as_bytes());
    a.extend(bytes_field(5, t));
    a.extend(int_field(20, 4));
    a
}

/// A node named `<op>_<output>`.
pub fn node(op: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        n.extend(bytes_field(1, i.as_bytes()));
    }
    n.extend(bytes_field(2, output.as_bytes()));
    n.extend(bytes_field(3, format!("{op}_{output}").as_bytes()));
    n.extend(bytes_field(4, op.as_bytes()));
    for a in attrs {
        n.extend(bytes_field(5, a));
    }
    n
}

/// A declared input: its name, whether it holds whole numbers, and its shape (`None`: an open dimension).
pub struct Input<'a> {
    pub name: &'a str,
    pub int: bool,
    pub dims: &'a [Option<usize>],
}

/// A model of the given operator-set version. Floating-point inputs have the width of `wide`.
pub fn model_with(nodes: &[Vec<u8>], constants: &[Vec<u8>], inputs: &[Input<'_>], outputs: &[&str], wide: bool, opset: u64) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        g.extend(bytes_field(1, n));
    }
    for t in constants {
        g.extend(bytes_field(5, t));
    }
    let float_type = if wide { 11 } else { 1 };
    for i in inputs {
        let mut shape = Vec::new();
        for d in i.dims {
            shape.extend(bytes_field(1, &match d {
                Some(n) => int_field(1, *n as u64),
                None => bytes_field(2, b"N"),
            }));
        }
        let mut t = int_field(1, if i.int { 7 } else { float_type });
        t.extend(bytes_field(2, &shape));
        let mut v = bytes_field(1, i.name.as_bytes());
        v.extend(bytes_field(2, &bytes_field(1, &t)));
        g.extend(bytes_field(11, &v));
    }
    for o in outputs {
        let mut v = bytes_field(1, o.as_bytes());
        v.extend(bytes_field(2, &bytes_field(1, &int_field(1, float_type))));
        g.extend(bytes_field(12, &v));
    }
    let mut m = bytes_field(7, &g);
    m.extend(bytes_field(8, &int_field(2, opset)));
    m
}

/// A model with one floating-point input `x` of the given shape and one output `y`, operator set 20.
pub fn model(nodes: &[Vec<u8>], constants: &[Vec<u8>], x_dims: &[usize], wide: bool) -> Vec<u8> {
    let dims: Vec<Option<usize>> = x_dims.iter().map(|&d| Some(d)).collect();
    model_with(nodes, constants, &[Input { name: "x", int: false, dims: &dims }], &["y"], wide, 20)
}

/// Deterministic numbers in (-1, 1) from a seed (a 64-bit linear congruential generator).
pub fn numbers(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// Deterministic numbers in (lo, hi).
pub fn numbers_in(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f64> {
    numbers(seed, n).into_iter().map(|v| lo + (v + 1.0) * 0.5 * (hi - lo)).collect()
}

pub fn input(dims: &[usize], seed: u64, wide: bool) -> Tensor {
    Tensor::new(if wide { Dtype::F64 } else { Dtype::F32 }, dims.to_vec(), numbers(seed, dims.iter().product())).unwrap()
}

pub fn same_bits(a: &[Tensor], b: &[Tensor]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.dims == y.dims && x.data.iter().zip(&y.data).all(|(p, q)| p.to_bits() == q.to_bits()))
}

/// Assignments of `points` points to devices: all on one, two halves, scattered over three (twice), alternating
/// over five, one point per device (if there are at most 200 points).
pub fn assignments(points: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![0; points], (0..points).map(|p| usize::from(p >= points / 2)).collect()];
    for seed in [1u64, 2] {
        out.push(numbers(seed, points).iter().map(|v| ((v + 1.0) * 1.5) as usize % 3).collect());
    }
    out.push((0..points).map(|p| p % 5).collect());
    if points <= 200 {
        out.push((0..points).collect());
    }
    out
}

/// Checks, for every assignment of [`assignments`], that the split inference and the split training step have
/// the bits of one device, and that one device sends nothing. Returns the single-device outputs.
pub fn check_split(g: &OpGraph, inputs: &[Tensor], targets: &[Tensor]) -> Vec<Tensor> {
    use dyne_split::oprun::{infer, infer_split, sgd_step, sgd_step_split};
    let single = infer(g, inputs).unwrap();
    let step = sgd_step(g, inputs, targets, 0.05).unwrap();
    assert!(step.loss.is_finite() && step.gradients.iter().all(|t| t.data.iter().all(|v| v.is_finite())), "the step has numbers that are not finite");
    for (a, assign) in assignments(g.points()).iter().enumerate() {
        let run = infer_split(g, assign, inputs).unwrap();
        assert!(same_bits(&run.outputs, &single), "inference differs, assignment {a}");
        let split = sgd_step_split(g, assign, inputs, targets, 0.05).unwrap();
        assert!(split.step.same_bits(&step), "the training step differs, assignment {a}");
        assert_eq!(split.forward_bytes, run.bytes, "a training step sends forward what inference sends");
        if a == 0 {
            assert!(run.bytes.iter().chain(&split.backward_bytes).chain(&split.update_bytes).all(|&b| b == 0), "one device sends nothing");
        } else if g.nodes.iter().any(|n| !n.op.is_elementwise()) {
            // (a model of element-by-element operators only computes every result where its input is)
            assert!(run.bytes.iter().sum::<u64>() > 0, "assignment {a} sends something");
        }
    }
    single
}

/// Checks every gradient of a training step against the slope of the loss (a central difference with step `h`).
/// For models of 64-bit numbers.
pub fn check_gradients(g: &OpGraph, inputs: &[Tensor], targets: &[Tensor], h: f64, tolerance: f64) {
    use dyne_split::oprun::sgd_step;
    let step = sgd_step(g, inputs, targets, 0.0).unwrap();
    let loss_with = |v: usize, e: usize, delta: f64| {
        let mut bumped = g.clone();
        if let Kind::Const { data, .. } = &mut bumped.values[v].kind {
            data[e] += delta;
        }
        sgd_step(&bumped, inputs, targets, 0.0).unwrap().loss
    };
    let mut checked = 0;
    for (p, &v) in g.params.iter().enumerate() {
        for e in 0..g.values[v].len() {
            let slope = (loss_with(v, e, h) - loss_with(v, e, -h)) / (2.0 * h);
            let got = step.gradients[p].data[e];
            assert!((slope - got).abs() <= tolerance * (1.0 + got.abs()), "parameter {} element {e}: slope {slope}, gradient {got}", g.values[v].name);
            checked += 1;
        }
    }
    assert!(checked > 0, "the model has no parameter");
    assert!(step.gradients.iter().any(|t| t.data.iter().any(|&v| v != 0.0)), "every gradient is zero");
}
