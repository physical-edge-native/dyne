//! Operators without an implementation of Dyne's own, grouped into the units ONNX Runtime runs (issue #561).
//!
//! The models are built in the tests; the expected groups and bytes are worked out by hand.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

mod common;

use common::{node, tensor};
use dyne_split::error::{ErrorCode, Json};
use dyne_split::fallback::{find, require, Policy};
use dyne_split::onnx_ops::{scan_bytes, status, Status};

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

/// A declared value: 32-bit floating point of the given shape.
fn declared(name: &str, dims: &[u64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        shape.extend(bytes_field(1, &int_field(1, d)));
    }
    let mut t = int_field(1, 1);
    t.extend(bytes_field(2, &shape));
    let mut v = bytes_field(1, name.as_bytes());
    v.extend(bytes_field(2, &bytes_field(1, &t)));
    v
}

/// A model with the input `x` and the output `y`, both of 2 x 3 numbers, and the shapes of the values in
/// `known` declared (2 x 3 each), as ONNX's shape inference would write them.
fn model(nodes: &[Vec<u8>], constants: &[Vec<u8>], known: &[&str]) -> Vec<u8> {
    let mut g = Vec::new();
    for n in nodes {
        g.extend(bytes_field(1, n));
    }
    for t in constants {
        g.extend(bytes_field(5, t));
    }
    g.extend(bytes_field(11, &declared("x", &[2, 3])));
    g.extend(bytes_field(12, &declared("y", &[2, 3])));
    for name in known {
        g.extend(bytes_field(13, &declared(name, &[2, 3])));
    }
    let mut m = bytes_field(7, &g);
    m.extend(bytes_field(8, &int_field(2, 20)));
    m
}

/// The JSON text of a value.
fn js(j: &Json) -> String {
    let mut out = String::new();
    j.write(&mut out);
    out
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn connected_operators_without_an_implementation_are_one_block() {
    // Relu, then Sin and Cos (neither is Dyne's own), then Relu
    let nodes = [node("Relu", &["x"], "a", &[]), node("Sin", &["a"], "b", &[]), node("Cos", &["b"], "c", &[]), node("Relu", &["c"], "y", &[])];
    let blocks = find(&model(&nodes, &[], &["a", "b", "c"])).unwrap();
    assert_eq!(blocks.len(), 1);
    let b = &blocks[0];
    assert_eq!(b.nodes, [1, 2]);
    assert_eq!(b.node_names, names(&["Sin_b", "Cos_c"]));
    assert_eq!(b.operators, names(&["Cos", "Sin"]));
    assert_eq!((b.inputs.clone(), b.outputs.clone()), (names(&["a"]), names(&["c"])));
    // no weights; two values of 6 numbers of 4 bytes; one operation per element computed
    assert_eq!((b.weight_bytes, b.activation_bytes, b.compute, b.memory()), (0, 48, 12, 48));
    assert_eq!(js(&b.to_json()), r#"{"node_names":["Sin_b","Cos_c"],"nodes":[1,2],"operators":["Cos","Sin"]}"#);
    // a model of Dyne's own operators has no block
    assert!(find(&model(&[node("Relu", &["x"], "y", &[])], &[], &[])).unwrap().is_empty());
}

#[test]
fn a_block_keeps_its_weights_and_two_branches_that_meet_are_one_block() {
    // two branches from x, each without an implementation, meet in a Max; PRelu reads a stored slope
    let slope = tensor("slope", &[3], &[0.1, 0.2, 0.3], false);
    let nodes = [node("Sin", &["x"], "a", &[]), node("PRelu", &["x", "slope"], "b", &[]), node("Max", &["a", "b"], "y", &[])];
    let blocks = find(&model(&nodes, &[slope], &["a", "b"])).unwrap();
    assert_eq!(blocks.len(), 1);
    let b = &blocks[0];
    assert_eq!(b.nodes, [0, 1, 2]);
    assert_eq!((b.inputs.clone(), b.outputs.clone(), b.weights.clone()), (names(&["x"]), names(&["y"]), names(&["slope"])));
    // the slope: 3 numbers of 4 bytes; three values of 6 numbers; work 2 per weight and 1 per element computed
    assert_eq!((b.weight_bytes, b.activation_bytes, b.compute), (12, 72, 2 * 3 + 18));
}

#[test]
fn a_value_that_leaves_a_block_and_comes_back_starts_another_block() {
    // Sin; its result goes through Relu (Dyne's own) into Cos, which also reads the Sin directly: one block of
    // both would have to run before and after the Relu
    let nodes = [node("Sin", &["x"], "s", &[]), node("Relu", &["s"], "r", &[]), node("Max", &["s", "r"], "y", &[])];
    let blocks = find(&model(&nodes, &[], &["s", "r"])).unwrap();
    assert_eq!(blocks.iter().map(|b| b.nodes.clone()).collect::<Vec<_>>(), [vec![0], vec![2]]);
    assert_eq!(blocks[1].inputs, names(&["s", "r"]));
    assert_eq!(blocks[0].outputs, names(&["s"]));

    // the same through a third block: Sin -> Relu -> Cos -> Relu -> Tan, and a Max of the Sin and the Tan.
    // The Max cannot join the Sin (the Tan depends on the Sin through the Cos), so it joins the Tan
    let nodes = [
        node("Sin", &["x"], "a", &[]),
        node("Relu", &["a"], "ar", &[]),
        node("Cos", &["ar"], "c", &[]),
        node("Relu", &["c"], "cr", &[]),
        node("Tan", &["cr"], "b", &[]),
        node("Max", &["a", "b"], "y", &[]),
    ];
    let blocks = find(&model(&nodes, &[], &["a", "ar", "c", "cr", "b"])).unwrap();
    assert_eq!(blocks.iter().map(|b| b.nodes.clone()).collect::<Vec<_>>(), [vec![0], vec![2], vec![4, 5]]);
    assert_eq!(blocks[2].inputs, names(&["cr", "a"]));
}

#[test]
fn what_cannot_be_run_or_sized_stops_with_its_code() {
    let nodes = [node("Relu", &["x"], "a", &[]), node("Sin", &["a"], "b", &[]), node("Relu", &["b"], "y", &[])];
    // the shape of the block's output is not declared
    let e = find(&model(&nodes, &[], &["a"])).unwrap_err();
    assert_eq!(e.code, ErrorCode::DynamicShape);
    assert!(e.message.contains('b') && js(&e.details).contains("shape inference"), "{e:?}");
    // forbid: every operator without an implementation is listed, as before
    let bytes = model(&nodes, &[], &["a", "b"]);
    let e = require(&bytes, Policy::Forbid, false).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(js(&e.details).contains(r#""op":"Sin""#) && !js(&e.details).contains("reason"), "{}", js(&e.details));
    // auto: one block; with training it stops, with the reason
    assert_eq!(require(&bytes, Policy::Auto, false).unwrap().len(), 1);
    let e = require(&bytes, Policy::Auto, true).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(matches!(&e.details, Json::Object(m) if m.get("reason").is_some_and(|r| js(r).contains("trained"))), "{}", js(&e.details));
    // a model of Dyne's own operators passes every setting
    let own = model(&[node("Relu", &["x"], "y", &[])], &[], &[]);
    for (policy, training) in [(Policy::Auto, true), (Policy::Forbid, true), (Policy::Forbid, false)] {
        assert!(require(&own, policy, training).unwrap().is_empty());
    }
    // an operator that holds a sub-graph cannot be handed over: it stops under auto too
    let looped = model(&[node("Loop", &["x"], "y", &[])], &[], &[]);
    let e = require(&looped, Policy::Auto, false).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(js(&e.details).contains(r#""op":"Loop""#) && js(&e.details).contains("reason"), "{}", js(&e.details));
    assert_eq!((Policy::from_name("auto"), Policy::from_name("forbid"), Policy::from_name("maybe"), Policy::default().name()), (Some(Policy::Auto), Some(Policy::Forbid), None, "auto"));
}

#[test]
fn every_operator_has_one_status_and_the_coverage_prints_it() {
    assert_eq!(status("", "Relu"), Status::OwnTraining);
    assert_eq!(status("ai.onnx", "Clip"), Status::OwnInference);
    assert_eq!(status("", "Sin"), Status::Fallback);
    assert_eq!(status("", "Loop"), Status::Impossible);
    assert_eq!(status("", "SequenceAt"), Status::Impossible);
    assert_eq!(status("com.example", "Relu"), Status::Impossible);
    let nodes = [node("Relu", &["x"], "a", &[]), node("Sin", &["a"], "b", &[]), node("Clip", &["b"], "c", &[]), node("Loop", &["c"], "y", &[])];
    let coverage = scan_bytes(&model(&nodes, &[], &["a", "b", "c"])).unwrap();
    let text = coverage.to_text_by_status();
    assert_eq!(text, "Clip\t1\tsupported\town (inference)\nLoop\t1\tunsupported\timpossible\nRelu\t1\tsupported\town (training)\nSin\t1\tunsupported\tfallback\nsupported for inference: 2 of 4 kinds; for training: 1 of 4 kinds\n");
    // the first three columns and the last line are the forms that existed before
    let first_three: String = text.lines().take(4).map(|l| l.rsplit_once('\t').unwrap().0.to_string() + "\n").collect();
    assert_eq!(first_three, coverage.to_text());
    assert_eq!(text.lines().last(), coverage.to_text_by_task().lines().last());
    assert_eq!(coverage.impossible().iter().map(|o| o.op.as_str()).collect::<Vec<_>>(), ["Loop"]);
}

/// Only in a build with the feature `onnxruntime`, and it needs a Python with the onnx and onnxruntime packages.
#[cfg(feature = "onnxruntime")]
#[test]
fn onnx_runtime_runs_a_block_and_gives_the_functions_values() {
    use dyne_split::fallback::Runner;
    use dyne_split::fallback_ort::OrtRunner;
    use dyne_split::onnx_run::{Dtype, Tensor};
    let nodes = [node("Relu", &["x"], "a", &[]), node("Sin", &["a"], "b", &[]), node("Cos", &["b"], "c", &[]), node("Relu", &["c"], "y", &[])];
    let bytes = model(&nodes, &[], &["a", "b", "c"]);
    let dir = std::env::temp_dir().join(format!("dyne-fallback-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.onnx"), &bytes).unwrap();
    let block = &find(&bytes).unwrap()[0];
    let a: Vec<f64> = [0.0f32, 0.25, 0.5, 1.0, 2.0, 3.0].iter().map(|&v| f64::from(v)).collect();
    let input = Tensor::new(Dtype::F32, vec![2, 3], a.clone()).unwrap();
    // the tensor's serialised form is read back to the same tensor
    let back = Tensor::from_bytes(&input.to_bytes()).unwrap();
    assert_eq!((back.dims.clone(), back.data.clone()), (input.dims.clone(), input.data.clone()));
    let runner = OrtRunner::new(dir.join("model.onnx"), dir.join("work"));
    let out = runner.run(block, &[input.clone()]).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!((out[0].name.as_str(), out[0].dims.clone()), ("c", vec![2, 3]));
    // cos(sin(a)) in 32-bit arithmetic: within 1e-6 of the 64-bit value
    for (got, a) in out[0].data.iter().zip(&a) {
        assert!((got - a.sin().cos()).abs() < 1e-6, "{got} for {a}");
    }
    // the same inputs give the same bits again, and the versions are reported
    let again = runner.run(block, &[input.clone()]).unwrap();
    assert_eq!(again[0].data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out[0].data.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let versions = runner.versions().unwrap();
    assert!(versions.starts_with("onnx ") && versions.contains(" onnxruntime "), "{versions}");
    // a pinned version that is not the installed one stops the run; a wrong number of inputs too
    let pinned = OrtRunner::new(dir.join("model.onnx"), dir.join("work")).require_version("0.0.0");
    assert!(pinned.run(block, &[input.clone()]).unwrap_err().message.contains("0.0.0"));
    assert!(runner.run(block, &[]).is_err());
    // without the runner, the block is planned but not run
    let e = dyne_split::fallback::NoRunner.run(block, &[input]).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    std::fs::remove_dir_all(&dir).unwrap();
}
