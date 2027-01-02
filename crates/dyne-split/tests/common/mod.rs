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

/// A tensor of 32-bit floating point whose values are in a separate file: `length` bytes at `offset` of
/// `location`, a path relative to the model's directory.
pub fn external_tensor(name: &str, dims: &[usize], location: &str, offset: u64, length: u64) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        t.extend(int_field(1, d as u64));
    }
    t.extend(int_field(2, 1));
    t.extend(bytes_field(8, name.as_bytes()));
    for (key, value) in [("location", location.to_string()), ("offset", offset.to_string()), ("length", length.to_string())] {
        let mut entry = bytes_field(1, key.as_bytes());
        entry.extend(bytes_field(2, value.as_bytes()));
        t.extend(bytes_field(13, &entry));
    }
    t.extend(int_field(14, 1));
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

/// A node with several outputs, named `<op>_<first output>`.
pub fn node_with_outputs(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        n.extend(bytes_field(1, i.as_bytes()));
    }
    for o in outputs {
        n.extend(bytes_field(2, o.as_bytes()));
    }
    n.extend(bytes_field(3, format!("{op}_{}", outputs[0]).as_bytes()));
    n.extend(bytes_field(4, op.as_bytes()));
    for a in attrs {
        n.extend(bytes_field(5, a));
    }
    n
}

/// A stored tensor of ONNX element type `elem_type` given as its raw bytes (6: 32-bit whole numbers, 4 bytes
/// each; 9: conditions, 1 byte each).
pub fn raw_tensor(name: &str, dims: &[usize], elem_type: u64, raw: &[u8]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        t.extend(int_field(1, d as u64));
    }
    t.extend(int_field(2, elem_type));
    t.extend(bytes_field(8, name.as_bytes()));
    t.extend(bytes_field(9, raw));
    t
}

/// [`model_with`] with the ONNX element type of every input given (1 FLOAT, 6 INT32, 7 INT64, 9 BOOL,
/// 11 DOUBLE): `(name, element type, shape)`.
pub fn model_typed(nodes: &[Vec<u8>], constants: &[Vec<u8>], inputs: &[(&str, u64, &[usize])], outputs: &[&str], wide: bool, opset: u64) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        g.extend(bytes_field(1, n));
    }
    for t in constants {
        g.extend(bytes_field(5, t));
    }
    for (name, elem_type, dims) in inputs {
        let mut shape = Vec::new();
        for &d in *dims {
            shape.extend(bytes_field(1, &int_field(1, d as u64)));
        }
        let mut t = int_field(1, *elem_type);
        t.extend(bytes_field(2, &shape));
        let mut v = bytes_field(1, name.as_bytes());
        v.extend(bytes_field(2, &bytes_field(1, &t)));
        g.extend(bytes_field(11, &v));
    }
    for o in outputs {
        let mut v = bytes_field(1, o.as_bytes());
        v.extend(bytes_field(2, &bytes_field(1, &int_field(1, if wide { 11 } else { 1 }))));
        g.extend(bytes_field(12, &v));
    }
    let mut m = bytes_field(7, &g);
    m.extend(bytes_field(8, &int_field(2, opset)));
    m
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

/// [`model_with`] that also declares the shapes of values in between (`value_info`), as ONNX's shape inference
/// writes them.
pub fn model_declaring(nodes: &[Vec<u8>], constants: &[Vec<u8>], inputs: &[Input<'_>], outputs: &[&str], values: &[(&str, &[usize])], wide: bool, opset: u64) -> Vec<u8> {
    let whole = model_with(nodes, constants, inputs, outputs, wide, opset);
    // the graph is the first field (7); append the declarations to it and write the model again
    let mut graph = Vec::new();
    let mut rest = Vec::new();
    let mut i = 0;
    while i < whole.len() {
        let start = i;
        let (mut tag, mut shift) = (0u64, 0);
        loop {
            tag |= u64::from(whole[i] & 0x7f) << shift;
            shift += 7;
            i += 1;
            if whole[i - 1] & 0x80 == 0 {
                break;
            }
        }
        let (mut len, mut shift) = (0usize, 0);
        loop {
            len |= usize::from(whole[i] & 0x7f) << shift;
            shift += 7;
            i += 1;
            if whole[i - 1] & 0x80 == 0 {
                break;
            }
        }
        if tag >> 3 == 7 {
            graph = whole[i..i + len].to_vec();
        } else {
            rest.extend_from_slice(&whole[start..i + len]);
        }
        i += len;
    }
    for (name, dims) in values {
        let mut shape = Vec::new();
        for &d in *dims {
            shape.extend(bytes_field(1, &int_field(1, d as u64)));
        }
        let mut t = int_field(1, if wide { 11 } else { 1 });
        t.extend(bytes_field(2, &shape));
        let mut v = bytes_field(1, name.as_bytes());
        v.extend(bytes_field(2, &bytes_field(1, &t)));
        graph.extend(bytes_field(13, &v));
    }
    let mut m = bytes_field(7, &graph);
    m.extend(rest);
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
    use dyne_split::oprun::{infer, infer_split, sgd_step, sgd_step_split, sgd_step_split_in};
    use dyne_split::train::TrainGuarantee;
    let single = infer(g, inputs).unwrap();
    let step = sgd_step(g, inputs, targets, 0.05).unwrap();
    assert!(step.loss.is_finite() && step.gradients.iter().all(|t| t.data.iter().all(|v| v.is_finite())), "the step has numbers that are not finite");
    for (a, assign) in assignments(g.points()).iter().enumerate() {
        let run = infer_split(g, assign, inputs).unwrap();
        assert!(same_bits(&run.outputs, &single), "inference differs, assignment {a}");
        let split = sgd_step_split(g, assign, inputs, targets, 0.05).unwrap();
        assert!(split.step.same_bits(&step), "the training step differs, assignment {a}");
        assert_eq!(split.forward_bytes, run.bytes, "a training step sends forward what inference sends");
        // every device by itself: the same values, and what they really send is what the split step counts
        let (outputs, _, bytes) = dyne_split::oprun::turns::run_apart(g, assign, inputs).unwrap();
        assert!(same_bits(&outputs, &single) && bytes == run.bytes, "divided inference differs, assignment {a}");
        let (apart, sent) = dyne_split::oprun::apart::sgd_step_apart(g, assign, inputs, targets, 0.05, TrainGuarantee::BitExact).unwrap();
        assert!(apart.same_bits(&step), "the divided training step differs, assignment {a}: {:?}", g.nodes.iter().map(|n| n.onnx_op.to_string()).collect::<Vec<_>>());
        assert_eq!((&sent.forward_bytes, &sent.backward_bytes), (&split.forward_bytes, &split.backward_bytes), "assignment {a}");
        let sums = sgd_step_split_in(g, assign, inputs, targets, 0.05, 0, TrainGuarantee::Deterministic).unwrap();
        let (apart, sent) = dyne_split::oprun::apart::sgd_step_apart(g, assign, inputs, targets, 0.05, TrainGuarantee::Deterministic).unwrap();
        assert!(apart.same_bits(&sums.step), "the divided training step with sums differs, assignment {a}");
        assert_eq!((&sent.forward_bytes, &sent.backward_bytes), (&sums.forward_bytes, &sums.backward_bytes), "sums, assignment {a}");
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
            data.held_mut().unwrap()[e] += delta;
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

/// A transformer encoder layer over `tokens` tokens of 8 numbers with 2 heads, then the mean over the tokens and
/// a dense layer with a `Softmax`: `x` is `[1, tokens, 8]`, `y` is `[1, 3]`. The first normalisation is the
/// operator, the second is written out with `ReduceMean`, `Sub`, `Pow`, `Sqrt` and `Div`; the first activation is
/// `Gelu`, written out with `Erf` if `erf_form`.
pub fn encoder(tokens: usize, wide: bool, erf_form: bool) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.5).collect::<Vec<_>>(), wide);
    let ones = |name: &str, n: usize, seed: u64| tensor(name, &[n], &numbers_in(seed, n, 0.8, 1.2), wide);
    let constant = |name: &str, v: f64| node("Constant", &[], name, &[tensor_attr("value", &tensor("", &[], &[v], wide))]);
    let split_shape = [1, tokens as i64, 2, 4];
    let mut nodes = vec![
        node("Add", &["x", "pos"], "h0", &[]),
        // attention: queries, keys and values of 2 heads of 4 numbers
        node("MatMul", &["h0", "wq"], "q0", &[]),
        node("Add", &["q0", "bq"], "q1", &[]),
        node("MatMul", &["h0", "wk"], "k0", &[]),
        node("Add", &["k0", "bk"], "k1", &[]),
        node("MatMul", &["h0", "wv"], "v0", &[]),
        node("Add", &["v0", "bv"], "v1", &[]),
        node("Reshape", &["q1", "heads"], "q2", &[]),
        node("Reshape", &["k1", "heads"], "k2", &[]),
        node("Reshape", &["v1", "heads"], "v2", &[]),
        node("Transpose", &["q2"], "q", &[ints_attr("perm", &[0, 2, 1, 3])]),
        node("Transpose", &["k2"], "kt", &[ints_attr("perm", &[0, 2, 3, 1])]),
        node("Transpose", &["v2"], "v", &[ints_attr("perm", &[0, 2, 1, 3])]),
        node("MatMul", &["q", "kt"], "s0", &[]),
        constant("scale", 2.0),
        node("Div", &["s0", "scale"], "s1", &[]),
        node("Softmax", &["s1"], "att", &[int_attr("axis", -1)]),
        node("MatMul", &["att", "v"], "c0", &[]),
        node("Transpose", &["c0"], "c1", &[ints_attr("perm", &[0, 2, 1, 3])]),
        node("Reshape", &["c1", "joined"], "c2", &[]),
        node("MatMul", &["c2", "wo"], "o0", &[]),
        node("Add", &["o0", "bo"], "o1", &[]),
        node("Add", &["h0", "o1"], "r1", &[]),
        node("LayerNormalization", &["r1", "g1", "e1"], "n1", &[]),
        // feed-forward
        node("MatMul", &["n1", "w1"], "f0", &[]),
        node("Add", &["f0", "b1"], "f1", &[]),
    ];
    if erf_form {
        nodes.extend([constant("root2", std::f64::consts::SQRT_2), constant("half", 0.5), constant("one", 1.0)]);
        nodes.extend([node("Div", &["f1", "root2"], "g0", &[]), node("Erf", &["g0"], "g1e", &[]), node("Add", &["g1e", "one"], "g2", &[]), node("Mul", &["f1", "g2"], "g3", &[]), node("Mul", &["g3", "half"], "f2", &[])]);
    } else {
        nodes.push(node("Gelu", &["f1"], "f2", &[]));
    }
    nodes.extend([
        node("MatMul", &["f2", "w2"], "f3", &[]),
        node("Add", &["f3", "b2"], "f4", &[]),
        node("Add", &["n1", "f4"], "r2", &[]),
        // the second normalisation, written out
        node("ReduceMean", &["r2"], "m", &[ints_attr("axes", &[-1])]),
        node("Sub", &["r2", "m"], "d", &[]),
        constant("two", 2.0),
        node("Pow", &["d", "two"], "d2", &[]),
        node("ReduceMean", &["d2"], "var", &[ints_attr("axes", &[-1])]),
        constant("eps", 1e-5),
        node("Add", &["var", "eps"], "ve", &[]),
        node("Sqrt", &["ve"], "sd", &[]),
        node("Div", &["d", "sd"], "nd", &[]),
        node("Mul", &["nd", "g2n"], "ng", &[]),
        node("Add", &["ng", "e2"], "n2", &[]),
        // the mean over the tokens, a dense layer, Softmax
        node("ReduceMean", &["n2"], "pooled", &[ints_attr("axes", &[1]), int_attr("keepdims", 0)]),
        node("Gemm", &["pooled", "wc", "bc"], "logits", &[int_attr("transB", 1)]),
        node("Softmax", &["logits"], "y", &[]),
    ]);
    let constants = vec![
        w("pos", &[tokens, 8], 1),
        w("wq", &[8, 8], 2),
        w("bq", &[8], 3),
        w("wk", &[8, 8], 4),
        w("bk", &[8], 5),
        w("wv", &[8, 8], 6),
        w("bv", &[8], 7),
        w("wo", &[8, 8], 8),
        w("bo", &[8], 9),
        ones("g1", 8, 10),
        w("e1", &[8], 11),
        w("w1", &[8, 16], 12),
        w("b1", &[16], 13),
        w("w2", &[16, 8], 14),
        w("b2", &[8], 15),
        ones("g2n", 8, 16),
        w("e2", &[8], 17),
        w("wc", &[3, 8], 18),
        w("bc", &[3], 19),
        int_tensor("heads", &[4], &split_shape),
        int_tensor("joined", &[3], &[1, tokens as i64, 8]),
    ];
    let dims = [Some(1), Some(tokens), Some(8)];
    model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &dims }], &["y"], wide, 17_u64.max(if erf_form { 17 } else { 20 }))
}

/// A graph network: 5 nodes with 4 numbers each, 7 directed edges stored in the model, 2 rounds. In each round
/// every edge computes a message from its two ends, the messages are added at the receiving node in the order of
/// the edges, and every node is updated from its value and its sum. `x` is `[5, 4]`, `y` is `[5, 2]`.
pub fn graph_network(wide: bool) -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.7).collect::<Vec<_>>(), wide);
    let (src, dst) = ([0i64, 1, 2, 3, 4, 0, 2], [1i64, 2, 0, 0, 3, 3, 3]);
    let mut constants = vec![int_tensor("src", &[7], &src), int_tensor("dst", &[7], &dst), int_tensor("at", &[7, 1], &dst), tensor("zero", &[5, 4], &[0.0; 20], wide), w("wr", &[4, 2], 90)];
    let mut nodes = Vec::new();
    let mut h = "x".to_string();
    for round in 0..2u64 {
        let n = |s: &str| format!("{s}{round}");
        constants.extend([w(&n("wm"), &[8, 4], 10 + round), w(&n("bm"), &[4], 20 + round), w(&n("wu"), &[8, 4], 30 + round), w(&n("bu"), &[4], 40 + round)]);
        nodes.extend([
            node("Gather", &[&h, "src"], &n("from"), &[int_attr("axis", 0)]),
            node("Gather", &[&h, "dst"], &n("to"), &[int_attr("axis", 0)]),
            node("Concat", &[&n("from"), &n("to")], &n("ends"), &[int_attr("axis", 1)]),
            node("MatMul", &[&n("ends"), &n("wm")], &n("m0"), &[]),
            node("Add", &[&n("m0"), &n("bm")], &n("m1"), &[]),
            node("Tanh", &[&n("m1")], &n("msg"), &[]),
            node("ScatterND", &["zero", "at", &n("msg")], &n("sum"), &[str_attr("reduction", "add")]),
            node("Concat", &[&h, &n("sum")], &n("both"), &[int_attr("axis", 1)]),
            node("MatMul", &[&n("both"), &n("wu")], &n("u0"), &[]),
            node("Add", &[&n("u0"), &n("bu")], &n("u1"), &[]),
            node("Tanh", &[&n("u1")], &n("h"), &[]),
        ]);
        h = n("h");
    }
    nodes.push(node("MatMul", &[&h, "wr"], "y", &[]));
    model(&nodes, &constants, &[5, 4], wide)
}

/// Holds the traffic a run of a conversion counted against its plan's, class by class, per network and in total, and
/// the load of every network against both.
pub fn assert_traffic_as_planned(plan: &dyne_split::plan::PartitionPlan, run: &dyne_split::commands::RunReport) {
    use dyne_split::rational::Rational;
    let counted = run.traffic.as_ref().unwrap();
    let planned = &plan.traffic;
    assert_eq!((counted.total.interface, counted.total.summary), (planned.total.interface, planned.total.summary));
    assert_eq!(counted.networks.len(), planned.networks.len());
    assert_eq!(planned.networks.len(), plan.networks.len());
    for (((id, c), (planned_id, p)), net) in counted.networks.iter().zip(&planned.networks).zip(&plan.networks) {
        assert_eq!((id, id), (planned_id, &net.id));
        assert_eq!((c.interface, c.summary), (p.interface, p.summary), "{id}");
        let bits = p.interface.checked_add(p.summary).unwrap().checked_mul(Rational::from_int(8)).unwrap();
        assert_eq!(u128::from(net.load_bps), bits.num().div_ceil(bits.den()), "{id}");
    }
}

/// Holds the reasons of every interface against the interface: its number, bytes and way, and that each has one.
/// Returns how many there are.
pub fn decisions_as_interfaces(plan: &dyne_split::plan::PartitionPlan) -> usize {
    let mut count = 0;
    for d in &plan.decisions {
        let Some(i) = d.interface.map(|k| &plan.interfaces[k]) else { continue };
        let said = |name: &str| d.evidence.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone());
        if let Some(there) = said("bytes_a_to_b") {
            assert_eq!((there, said("bytes_b_to_a")), (i.exchange.bytes_a_to_b.to_string(), Some(i.exchange.bytes_b_to_a.to_string())), "{}", d.text);
            assert_eq!(said("path"), Some(i.link.join(" > ")));
            assert!(d.text.starts_with(&format!("Parts {} and {} ", i.a, i.b)), "{}", d.text);
            count += 1;
        }
    }
    assert_eq!(count, plan.interfaces.len());
    count
}

/// Converts a model on `n` devices of mixed number formats, and on `n` 64-bit ones, and checks that the plan and the
/// printed text name the model's own `format`, that every device has a part, and that the plan is verified. `base`: the
/// arguments of `dyne partition` without the devices and the output.
pub fn computes_in_its_own_format(dir: &std::path::Path, base: &[String], n: usize, format: &str) {
    let dyne = |args: &[&str]| dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>());
    for (name, formats) in [("mixed", ["f32", "f64"]), ("wide", ["f64", "f64"])] {
        let (map, out) = (dir.join(format!("{name}.yaml")), dir.join(format!("out-{name}")));
        let ids: Vec<String> = (0..n).map(|k| format!("d{k}")).collect();
        let devices: String = ids.iter().enumerate().map(|(k, id)| format!("  - {{id: {id}, class: cpu, numeric: {}}}\n", formats[k % 2])).collect();
        std::fs::write(&map, format!("version: 1\nnetworks:\n  - {{id: net, kind: wired, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))).unwrap();
        let (map, out) = (map.to_str().unwrap(), out.to_str().unwrap());
        let text = dyne(&[&base.iter().map(String::as_str).collect::<Vec<_>>()[..], &["--devices", map, "-o", out]].concat()).unwrap();
        assert!(text.contains(&format!("computes in {format}, the model's own format")), "{name}: {text}");
        let plan = dyne_split::json::parse(&std::fs::read_to_string(std::path::Path::new(out).join("plan.json")).unwrap()).unwrap();
        let parts = plan.get("parts").unwrap().as_arr().unwrap();
        assert_eq!(parts.len(), n, "{name}: a device is not used");
        for (k, p) in parts.iter().enumerate() {
            assert_eq!(p.get("target").unwrap().get("numeric").unwrap().as_str(), Some(format), "{name}, part {k}");
            let own = dyne_split::json::parse(&std::fs::read_to_string(std::path::Path::new(out).join(format!("parts/part-{k:04}.json"))).unwrap()).unwrap();
            assert_eq!(own.get("format").unwrap().as_str(), Some(format), "{name}, part {k}");
        }
        dyne(&["verify", out]).unwrap();
    }
}

pub fn bits_of(x: &dyne_split::sn::realtime::Numbers) -> Vec<u64> {
    x.iter().flatten().map(|v| v.to_bits()).collect()
}

/// Statements R1 and R2 of docs/design/2027-01-01-converted-models-in-realtime.md for `model`: with every message in time the run is
/// the synchronous one, and the same seed gives the same run. The result is a run with late and lost messages.
pub fn late_messages<M: dyne_split::sn::realtime::Model>(name: &str, model: &M, given: &dyne_split::sn::realtime::Given<'_>) -> dyne_split::sn::realtime::Series {
    use dyne_split::sn::{mailbox::all_late, realtime::series};
    let w = model.workers();
    let run = |late: u64, loss: f64| {
        let mut all = Vec::new();
        let r = series(model, given, 40, all_late(w, late), loss, 5, &mut |_, late, sync| all.push((bits_of(late), bits_of(sync)))).unwrap();
        (r, all)
    };
    let (r, all) = run(0, 0.0);
    assert!(all.iter().all(|(a, b)| a == b) && r.errors.iter().all(|&e| e == 0.0) && r.in_time.iter().all(|&t| t), "{name}: in time");
    assert!(r.counts.sent > 0 && r.counts.older == 0, "{name}: {:?}", r.counts);
    let (late, all) = run(1, 0.1);
    assert_eq!(run(1, 0.1), (late.clone(), all), "{name}: the same seed");
    assert!(late.counts.lost > 0 && late.counts.oldest >= 2 && late.mean_and_most().0 > 0.0, "{name}: {:?}", late.counts);
    late
}
