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
    // Relu, then Sinh and Cosh (neither is Dyne's own), then Relu
    let nodes = [node("Relu", &["x"], "a", &[]), node("Sinh", &["a"], "b", &[]), node("Cosh", &["b"], "c", &[]), node("Relu", &["c"], "y", &[])];
    let blocks = find(&model(&nodes, &[], &["a", "b", "c"])).unwrap();
    assert_eq!(blocks.len(), 1);
    let b = &blocks[0];
    assert_eq!(b.nodes, [1, 2]);
    assert_eq!(b.node_names, names(&["Sinh_b", "Cosh_c"]));
    assert_eq!(b.operators, names(&["Cosh", "Sinh"]));
    assert_eq!((b.inputs.clone(), b.outputs.clone()), (names(&["a"]), names(&["c"])));
    // no weights; two values of 6 numbers of 4 bytes; one operation per element computed
    assert_eq!((b.weight_bytes, b.activation_bytes, b.compute, b.memory()), (0, 48, 12, 48));
    assert_eq!(js(&b.to_json()), r#"{"node_names":["Sinh_b","Cosh_c"],"nodes":[1,2],"operators":["Cosh","Sinh"]}"#);
    // a model of Dyne's own operators has no block
    assert!(find(&model(&[node("Relu", &["x"], "y", &[])], &[], &[])).unwrap().is_empty());
}

#[test]
fn a_block_keeps_its_weights_and_two_branches_that_meet_are_one_block() {
    // two branches from x, each without an implementation, meet in a Mean; PRelu reads a stored slope
    let slope = tensor("slope", &[3], &[0.1, 0.2, 0.3], false);
    let nodes = [node("Sinh", &["x"], "a", &[]), node("PRelu", &["x", "slope"], "b", &[]), node("Mean", &["a", "b"], "y", &[])];
    let blocks = find(&model(&nodes, &[slope], &["a", "b"])).unwrap();
    assert_eq!(blocks.len(), 1);
    let b = &blocks[0];
    assert_eq!(b.nodes, [0, 1, 2]);
    assert_eq!((b.inputs.clone(), b.outputs.clone(), b.weights.clone()), (names(&["x"]), names(&["y"]), names(&["slope"])));
    // the slope: 3 numbers of 4 bytes; three values of 6 numbers; work 2 per weight and 1 per element computed
    assert_eq!((b.weight_bytes, b.activation_bytes, b.compute), (12, 72, 2 * 3 + 18));
}

#[test]
fn weights_kept_in_a_separate_file_are_read_from_the_models_directory() {
    use dyne_split::fallback::{find_file, require_file};
    // the slope of the PRelu is in weights.bin next to the model, after 8 other bytes
    let slope = common::external_tensor("slope", &[3], "weights.bin", 8, 12);
    let nodes = [node("PRelu", &["x", "slope"], "y", &[])];
    let bytes = model(&nodes, &[slope], &[]);
    let dir = std::env::temp_dir().join(format!("dyne-fallback-external-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.onnx"), &bytes).unwrap();
    let mut weights = vec![0u8; 8];
    for v in [0.1f32, 0.2, 0.3] {
        weights.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(dir.join("weights.bin"), &weights).unwrap();
    let blocks = find_file(dir.join("model.onnx")).unwrap();
    assert_eq!((blocks.len(), blocks[0].weights.clone(), blocks[0].weight_bytes), (1, names(&["slope"]), 12));
    assert_eq!(require_file(dir.join("model.onnx"), Policy::Auto, false).unwrap(), blocks);
    assert_eq!(require_file(dir.join("model.onnx"), Policy::Forbid, false).unwrap_err().code, ErrorCode::UnsupportedOp);
    // on a map of microcontrollers only, that no device has the runtime is said first, also when the shape of a
    // block's output is not declared; with a cpu in the map the missing shape is what stops it
    let undeclared = [node("Relu", &["x"], "a", &[]), node("Unique", &["a"], "b", &[]), node("Relu", &["b"], "y", &[])];
    std::fs::write(dir.join("undeclared.onnx"), model(&undeclared, &[], &["a"])).unwrap();
    let on = |class: &str| {
        let yaml = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [d0, d1]\ndevices:\n  - id: d0\n    class: mcu\n    memory_bytes: 100000\n  - id: d1\n    class: {class}\n    memory_bytes: 100000\n");
        let graph = dyne_split::device_map::DeviceMapInput::from_yaml(&yaml).unwrap().resource().unwrap().graph();
        dyne_split::fallback::require_file_on(dir.join("undeclared.onnx"), Policy::Auto, false, &graph).unwrap_err()
    };
    let e = on("mcu");
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(js(&e.details).contains(r#""op":"Unique""#) && js(&e.details).contains("no device of the device map runs ONNX Runtime"), "{}", js(&e.details));
    assert_eq!(on("cpu").code, ErrorCode::DynamicShape);
    // the bytes alone do not say where the weights are
    assert!(find(&bytes).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_value_that_leaves_a_block_and_comes_back_starts_another_block() {
    // Sinh; its result goes through Relu (Dyne's own) into Cosh, which also reads the Sinh directly: one block of
    // both would have to run before and after the Relu
    let nodes = [node("Sinh", &["x"], "s", &[]), node("Relu", &["s"], "r", &[]), node("Mean", &["s", "r"], "y", &[])];
    let blocks = find(&model(&nodes, &[], &["s", "r"])).unwrap();
    assert_eq!(blocks.iter().map(|b| b.nodes.clone()).collect::<Vec<_>>(), [vec![0], vec![2]]);
    assert_eq!(blocks[1].inputs, names(&["s", "r"]));
    assert_eq!(blocks[0].outputs, names(&["s"]));

    // the same through a third block: Sinh -> Relu -> Cosh -> Relu -> Softsign, and a Mean of the Sinh and the Softsign.
    // The Mean cannot join the Sinh (the Softsign depends on the Sinh through the Cosh), so it joins the Softsign
    let nodes = [
        node("Sinh", &["x"], "a", &[]),
        node("Relu", &["a"], "ar", &[]),
        node("Cosh", &["ar"], "c", &[]),
        node("Relu", &["c"], "cr", &[]),
        node("Softsign", &["cr"], "b", &[]),
        node("Mean", &["a", "b"], "y", &[]),
    ];
    let blocks = find(&model(&nodes, &[], &["a", "ar", "c", "cr", "b"])).unwrap();
    assert_eq!(blocks.iter().map(|b| b.nodes.clone()).collect::<Vec<_>>(), [vec![0], vec![2], vec![4, 5]]);
    assert_eq!(blocks[2].inputs, names(&["cr", "a"]));
}

#[test]
fn what_cannot_be_run_or_sized_stops_with_its_code() {
    let nodes = [node("Relu", &["x"], "a", &[]), node("Mean", &["a"], "b", &[]), node("Relu", &["b"], "y", &[])];
    // the shape of the block's output is not declared
    let e = find(&model(&nodes, &[], &["a"])).unwrap_err();
    assert_eq!(e.code, ErrorCode::DynamicShape);
    assert!(e.message.contains('b') && js(&e.details).contains("shape inference"), "{e:?}");
    // forbid: every operator without an implementation is listed, as before
    let bytes = model(&nodes, &[], &["a", "b"]);
    let e = require(&bytes, Policy::Forbid, false).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(js(&e.details).contains(r#""op":"Mean""#) && !js(&e.details).contains("reason"), "{}", js(&e.details));
    // auto: one block; with training it stops, with the reason
    assert_eq!(require(&bytes, Policy::Auto, false).unwrap().len(), 1);
    let e = require(&bytes, Policy::Auto, true).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    assert!(matches!(&e.details, Json::Object(m) if m.get("reason").is_some_and(|r| js(r).contains("trained"))), "{}", js(&e.details));
    // training lists the operators also when the block's shapes are not declared
    assert_eq!(require(&model(&nodes, &[], &["a"]), Policy::Auto, true).unwrap_err().code, ErrorCode::UnsupportedOp);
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
    assert_eq!(status("ai.onnx", "Clip"), Status::OwnTraining);
    assert_eq!(status("", "Sinh"), Status::Fallback);
    assert_eq!(status("", "Loop"), Status::Impossible);
    assert_eq!(status("", "SequenceAt"), Status::Impossible);
    assert_eq!(status("com.example", "Relu"), Status::Impossible);
    let nodes = [node("Relu", &["x"], "a", &[]), node("Sinh", &["a"], "b", &[]), node("Clip", &["b"], "c", &[]), node("Loop", &["c"], "y", &[])];
    let coverage = scan_bytes(&model(&nodes, &[], &["a", "b", "c"])).unwrap();
    let text = coverage.to_text_by_status();
    assert_eq!(text, "Clip\t1\tsupported\town (training)\nLoop\t1\tunsupported\timpossible\nRelu\t1\tsupported\town (training)\nSinh\t1\tunsupported\tfallback\nsupported for inference: 2 of 4 kinds; for training: 2 of 4 kinds\n");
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
    let nodes = [node("Relu", &["x"], "a", &[]), node("Sinh", &["a"], "b", &[]), node("Cosh", &["b"], "c", &[]), node("Relu", &["c"], "y", &[])];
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
    // cosh(sinh(a)) in 32-bit arithmetic: within 1e-5 of the 64-bit value's size (an error of sinh, up to 10, is
    // multiplied by about its value)
    for (got, a) in out[0].data.iter().zip(&a) {
        let want = a.sinh().cosh();
        assert!((got - want).abs() < 1e-5 * want, "{got} for {a}");
    }
    // the same inputs give the same bits again, and the versions are reported
    let again = runner.run(block, &[input.clone()]).unwrap();
    assert_eq!(again[0].data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out[0].data.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let versions = runner.versions().unwrap();
    assert!(versions.starts_with("onnx ") && versions.contains(" onnxruntime "), "{versions}");
    // a pinned version that is not the installed one stops the run; a wrong number of inputs too
    let pinned = OrtRunner::new(dir.join("model.onnx"), dir.join("work")).require_version("0.0.0");
    assert!(pinned.run(block, &[input.clone()]).unwrap_err().message.contains("0.0.0"));
    // without being asked for, the version is the one the operators were compared with
    assert!(versions.ends_with(dyne_split::fallback_ort::ORT_VERSION), "{versions}");
    assert_eq!(Runner::versions(&runner), Some(versions));
    assert!(runner.run(block, &[]).is_err());
    // without the runner, the block is planned but not run
    let e = dyne_split::fallback::NoRunner.run(block, &[input]).unwrap_err();
    assert_eq!(e.code, ErrorCode::UnsupportedOp);
    std::fs::remove_dir_all(&dir).unwrap();
}

mod placing {
    use super::js;
    use dyne_split::coupling::{Coupling, CouplingGraph, Field, Kind, Rational, Reach, Timescale, Unit};
    use dyne_split::dcg;
    use dyne_split::device_map::DeviceMapInput;
    use dyne_split::error::ErrorCode;
    use dyne_split::fallback::{partition, FallbackBlock, RUNTIME};
    use dyne_split::matching::Settings;
    use dyne_split::plan::{partition_graph, PartitionPlan, PlanOptions, Provenance};

    /// A chain of 8 units; with `block`, unit 5 stands for a part of the model that ONNX Runtime runs.
    fn chain(block: bool) -> CouplingGraph {
        let mut units: Vec<Unit> = (0..8).map(|u| Unit::new(u, 0, 1000, 64, Rational::new(10, 1).unwrap())).collect();
        if block {
            units[5].requires = Some(RUNTIME.to_string());
            units[5].memory = 4096;
        }
        let couplings = (0..7).map(|u| Coupling::new(u, u + 1, Rational::ONE, Timescale::Inf, Kind::Info, 8)).collect();
        CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap()
    }

    fn the_block() -> FallbackBlock {
        FallbackBlock {
            nodes: vec![7, 8],
            node_names: vec!["Sinh_b".into(), "Cosh_c".into()],
            operators: vec!["Cosh".into(), "Sinh".into()],
            inputs: vec!["a".into()],
            outputs: vec!["c".into()],
            weights: Vec::new(),
            weight_bytes: 0,
            activation_bytes: 4096,
            compute: 1000,
        }
    }

    /// Three small microcontrollers and one device of the given class and memory, on one network.
    fn devices(class: &str, memory_bytes: u64) -> DeviceMapInput {
        let mut yaml = String::from("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [m0, m1, m2, big]\ndevices:\n");
        for i in 0..3 {
            yaml += &format!("  - id: m{i}\n    class: mcu\n    memory_bytes: 100000\n");
        }
        yaml += &format!("  - id: big\n    class: {class}\n    memory_bytes: {memory_bytes}\n");
        DeviceMapInput::from_yaml(&yaml).unwrap()
    }

    fn settings() -> Settings {
        Settings { explain: false, ..Settings::default() }
    }

    #[test]
    fn a_block_goes_to_a_device_that_runs_onnx_runtime_and_the_plan_says_so() {
        let blocks = [(5u64, the_block())];
        let (p, warning) = partition(&chain(true), &blocks, &devices("cpu", 1_000_000), &settings(), &Provenance::default(), &PlanOptions::default()).unwrap();
        // the required rule: the block's unit is on the one device that runs ONNX Runtime
        assert_eq!(p.supply.devices[p.matching.device[5]].id, "big");
        let plan = &p.plan;
        assert_eq!(plan.fallback_blocks.len(), 1);
        let b = &plan.fallback_blocks[0];
        assert_eq!((b.unit, b.nodes.clone(), b.operators.join(" "), b.device.as_str()), (5, vec![7, 8], "Cosh Sinh".to_string(), "big"));
        // equal to one device within a tolerance, not bit for bit
        assert_eq!((plan.guarantees.equivalence.as_str(), plan.guarantees.equivalence_reference.clone()), ("tolerance", None));
        let json = plan.to_json();
        assert!(json.contains(r#""equivalence":{"kind":"tolerance","tolerance":"1/10000"}"#), "{json}");
        assert!(json.contains(r#""fallback_blocks":[{"unit":5,"nodes":[7,8],"node_names":["Sinh_b","Cosh_c"],"operators":["Cosh","Sinh"],"device":"big"}]"#), "{json}");
        // the warning, in the plan's decisions and for the command to print
        assert_eq!(plan.decisions.iter().filter(|d| d.rule == "W_FALLBACK").count(), 1);
        let warning = warning.unwrap();
        assert!(warning.to_json().starts_with(r#"{"code":"W_FALLBACK""#) && js(&warning.details).contains("Sinh"), "{}", warning.to_json());
        // the plan is read back as it was written
        assert_eq!(PartitionPlan::from_json(&json).unwrap().to_json(), json);
        // the same graph without the block: nothing of this in the plan, and bit-exact
        let plain = partition_graph(&chain(false), &devices("cpu", 1_000_000), &settings(), &Provenance::default(), &PlanOptions::default()).unwrap();
        let text = plain.plan.to_json();
        assert!(!text.contains("fallback_blocks") && !text.contains("W_FALLBACK") && text.contains(r#""kind":"bit_exact""#), "{text}");
        let (same, none) = partition(&chain(false), &[], &devices("cpu", 1_000_000), &settings(), &Provenance::default(), &PlanOptions::default()).unwrap();
        assert!(none.is_none() && same.plan.to_json() == text);
        // the unit's requirement is in the graph's text and hash only where it is set
        let with = dcg::to_text(&chain(true));
        assert!(with.contains(r#""requires":"onnxruntime""#) && !dcg::to_text(&chain(false)).contains("requires"));
        assert_eq!(dcg::from_text(&with).unwrap(), chain(true));
    }

    #[test]
    fn the_device_map_says_which_devices_run_onnx_runtime() {
        let blocks = [(5u64, the_block())];
        let with = |big: &str, m2: &str| {
            let mut yaml = String::from("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [m0, m1, m2, big]\ndevices:\n");
            for i in 0..2 {
                yaml += &format!("  - id: m{i}\n    class: mcu\n    memory_bytes: 100000\n");
            }
            yaml += &format!("  - id: m2\n    class: mcu\n    memory_bytes: 100000\n{m2}");
            yaml += &format!("  - id: big\n    class: cpu\n    memory_bytes: 1000000\n{big}");
            DeviceMapInput::from_yaml(&yaml).unwrap()
        };
        let place = |d: &DeviceMapInput| partition(&chain(true), &blocks, d, &settings(), &Provenance::default(), &PlanOptions::default());
        // named on a microcontroller, and taken away from the cpu: the block goes to the microcontroller
        let (p, _) = place(&with("    runtimes: []\n", "    runtimes: [onnxruntime]\n")).unwrap();
        assert_eq!(p.plan.fallback_blocks[0].device, "m2");
        // taken away from the cpu and named nowhere: no device can take it
        let e = place(&with("    runtimes: []\n", "")).map(|_| ()).unwrap_err();
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        // named nowhere: the cpu by default
        let (p, _) = place(&with("", "")).unwrap();
        assert_eq!(p.plan.fallback_blocks[0].device, "big");
    }

    #[test]
    fn a_block_no_device_can_take_stops_with_the_operators_and_the_reason() {
        let blocks = [(5u64, the_block())];
        let run = |devices: &DeviceMapInput, options: &PlanOptions| partition(&chain(true), &blocks, devices, &settings(), &Provenance::default(), options).map(|_| ()).unwrap_err();
        // only microcontrollers: none runs ONNX Runtime
        let e = run(&devices("mcu", 1_000_000), &PlanOptions::default());
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        assert!(js(&e.details).contains(r#""op":"Cosh""#) && js(&e.details).contains("no device of the device map runs ONNX Runtime"), "{}", js(&e.details));
        // the one that does is too small for the block's weights and activations
        let e = run(&devices("gpu", 2000), &PlanOptions::default());
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        assert!(js(&e.details).contains("4096 bytes") && js(&e.details).contains("2000"), "{}", js(&e.details));
        // training
        let e = run(&devices("cpu", 1_000_000), &PlanOptions { task: "train".to_string(), ..PlanOptions::default() });
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        assert!(js(&e.details).contains("trained"), "{}", js(&e.details));
        // a block whose unit does not carry the requirement is a mistake of the caller
        let e = partition(&chain(false), &blocks, &devices("cpu", 1_000_000), &settings(), &Provenance::default(), &PlanOptions::default()).map(|_| ()).unwrap_err();
        assert_eq!(e.code, ErrorCode::BadInput);
        // without the list of blocks the matcher itself still keeps the rule, with its own error
        let e = partition_graph(&chain(true), &devices("mcu", 1_000_000), &settings(), &Provenance::default(), &PlanOptions::default()).map(|_| ()).unwrap_err();
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        assert!(js(&e.details).contains(r#""unit":5"#), "{}", js(&e.details));
    }
}
