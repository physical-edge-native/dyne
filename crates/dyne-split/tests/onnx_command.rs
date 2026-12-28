//! An ONNX model of operators through the command (issue #561): `dyne partition model.onnx`, `dyne run`,
//! `--input-shape`, `--task train`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-onnx-command-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dyne(args: &[&str]) -> (Option<i32>, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap();
    (o.status.code(), String::from_utf8_lossy(&o.stdout).replace('\r', ""), String::from_utf8_lossy(&o.stderr).replace('\r', ""))
}

fn ok(args: &[&str]) -> String {
    let (code, out, err) = dyne(args);
    assert_eq!(code, Some(0), "dyne {args:?}: {err}");
    out
}

fn fails(args: &[&str], code: &str) -> String {
    let (status, out, err) = dyne(args);
    assert_eq!(status, Some(1), "dyne {args:?}: {out}");
    assert!(err.starts_with(&format!("{{\"code\":\"{code}\",")), "dyne {args:?}: {err}");
    err
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap()
}

/// A convolution, a rectifier, a pooling, a global average and a dense layer; the first dimension of the input is
/// open when `open`.
fn small_model(open: bool) -> Vec<u8> {
    let constants = [tensor("w", &[4, 3, 3, 3], &numbers(1, 108), false), tensor("b", &[4], &numbers(2, 4), false), tensor("d", &[2, 4], &numbers(3, 8), false), tensor("e", &[2], &numbers(4, 2), false)];
    let nodes = [
        node("Conv", &["x", "w", "b"], "c", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("Relu", &["c"], "r", &[]),
        node("MaxPool", &["r"], "p", &[ints_attr("kernel_shape", &[2, 2]), ints_attr("strides", &[2, 2])]),
        node("GlobalAveragePool", &["p"], "g", &[]),
        node("Flatten", &["g"], "f", &[]),
        node("Gemm", &["f", "d", "e"], "y", &[int_attr("transB", 1)]),
    ];
    let first = if open { None } else { Some(2) };
    model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[first, Some(3), Some(6), Some(6)] }], &["y"], false, 20)
}

#[test]
fn a_model_of_operators_is_split_run_and_equal_to_one_device() {
    let dir = scratch("split");
    let model = dir.join("net.onnx");
    std::fs::write(&model, small_model(false)).unwrap();
    let out = dir.join("out");
    let text = ok(&["partition", s(&model), "--devices", "3", "-o", s(&out)]);
    assert!(text.contains("3 parts"), "{text}");
    // the output keeps the model, the graph of its points, and a plan whose parts are generated for the model's type
    assert_eq!(std::fs::read(out.join("model").join("net.onnx")).unwrap(), std::fs::read(&model).unwrap());
    let plan = read(&out.join("plan.json"));
    assert_eq!(plan.matches("\"numeric\":\"f32\"").count(), 3, "{plan}");
    assert!(plan.contains("\"task\":\"infer\""));
    ok(&["verify", s(&out)]);
    // analyze gives the same graph as the one the plan was made from
    ok(&["analyze", s(&model), "-o", s(&dir.join("graph.dcg"))]);
    assert_eq!(read(&dir.join("graph.dcg")), read(&out.join("graph.dcg")));
    // one inference on the split: the outputs have the bits of one device, and something crossed between parts
    let report = ok(&["run", s(&out), "--verify-single"]);
    assert!(report.contains("model: one inference of the inputs of seed 1"), "{report}");
    assert!(report.trim_end().ends_with("equal to one device bit for bit: yes"), "{report}");
    assert!(report.contains(" bytes\n") && report.contains("part 0 to part "), "{report}");
    // another input is another result; the same input the same bytes of output
    let sha = |text: &str| text.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    assert_eq!(ok(&["run", s(&out), "--verify-single"]), report);
    assert_ne!(sha(&ok(&["run", s(&out), "--input-seed", "9"])), sha(&report));
    // the split does not change the result: one device gives the same outputs
    let one = dir.join("one");
    ok(&["partition", s(&model), "--devices", "1", "-o", s(&one)]);
    assert_eq!(sha(&ok(&["run", s(&one)])), sha(&report));
    // a model is one inference
    fails(&["run", s(&out), "--steps", "5"], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_open_input_dimension_is_fixed_by_the_option() {
    let dir = scratch("shape");
    let model = dir.join("open.onnx");
    std::fs::write(&model, small_model(true)).unwrap();
    let none = dir.join("none");
    assert!(fails(&["partition", s(&model), "--devices", "2", "-o", s(&none)], "E_DYNAMIC_SHAPE").contains("\"input\":\"x\""));
    assert!(!none.exists());
    // the bare shape is for the model's first input; naming the input is the same
    let (bare, named) = (dir.join("bare"), dir.join("named"));
    ok(&["partition", s(&model), "--devices", "2", "--input-shape", "2,3,6,6", "-o", s(&bare)]);
    ok(&["partition", s(&model), "--devices", "2", "--input-shape", "x=2,3,6,6", "-o", s(&named)]);
    for name in ["plan.json", "graph.dcg", "model.shapes"] {
        assert_eq!(read(&bare.join(name)), read(&named.join(name)), "{name}");
    }
    assert_eq!(read(&bare.join("model.shapes")), "x=2,3,6,6\n");
    // with the dimension fixed to the closed model's, it is the closed model's graph, and the run needs nothing more
    let closed = dir.join("closed.onnx");
    std::fs::write(&closed, small_model(false)).unwrap();
    ok(&["analyze", s(&closed), "-o", s(&dir.join("closed.dcg"))]);
    assert_eq!(read(&dir.join("closed.dcg")), read(&bare.join("graph.dcg")));
    assert!(ok(&["run", s(&bare), "--verify-single"]).trim_end().ends_with("bit for bit: yes"));
    // a larger batch is a larger graph
    let larger = dir.join("larger");
    ok(&["partition", s(&model), "--devices", "2", "--input-shape", "3,3,6,6", "-o", s(&larger)]);
    assert!(read(&larger.join("graph.dcg")).len() > read(&bare.join("graph.dcg")).len());
    // weights kept in a file next to the model go into the output directory with it, and the run finds them
    let weights = numbers(1, 108);
    let mut data = vec![0u8; 8];
    data.extend(weights.iter().flat_map(|v| (*v as f32).to_le_bytes()));
    std::fs::write(dir.join("conv.bin"), &data).unwrap();
    let apart = dir.join("apart.onnx");
    std::fs::write(&apart, common::model(&[node("Conv", &["x", "w"], "y", &[])], &[external_tensor("w", &[4, 3, 3, 3], "conv.bin", 8, 108 * 4)], &[1, 3, 6, 6], false)).unwrap();
    let out_apart = dir.join("out-apart");
    ok(&["partition", s(&apart), "--devices", "2", "-o", s(&out_apart)]);
    assert_eq!(std::fs::read(out_apart.join("model").join("conv.bin")).unwrap(), data);
    assert!(ok(&["run", s(&out_apart), "--verify-single"]).trim_end().ends_with("bit for bit: yes"));
    // wrong shapes
    for shape in ["2,x,6,6", "2,0,6,6", "=2,3,6,6"] {
        fails(&["partition", s(&model), "--devices", "2", "--input-shape", shape, "-o", s(&none)], "E_BAD_INPUT");
    }
    fails(&["partition", s(&model), "--devices", "2", "--input-shape", "x=2,3,6,6", "--input-shape", "x=2,3,6,6", "-o", s(&none)], "E_BAD_INPUT");
    fails(&["partition", s(&model), "--devices", "2", "--input-shape", "2,5,6,6", "-o", s(&none)], "E_BAD_INPUT");
    assert!(!none.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn unsupported_operators_and_the_training_task() {
    let dir = scratch("other");
    // an operator outside the table: every one is listed, nothing is written
    let odd = dir.join("odd.onnx");
    std::fs::write(&odd, model(&[node("Frobnicate", &["x"], "m", &[]), node("Relu", &["m"], "y", &[])], &[], &[1, 4], false)).unwrap();
    let none = dir.join("none");
    let err = fails(&["partition", s(&odd), "--devices", "2", "--fallback", "forbid", "-o", s(&none)], "E_UNSUPPORTED_OP");
    assert!(err.contains("\"op\":\"Frobnicate\""), "{err}");
    // by default such an operator may be handed to another runtime, which needs the shape of what it gives; this
    // file does not declare it, and the error names the node
    let err = fails(&["partition", s(&odd), "--devices", "2", "-o", s(&none)], "E_DYNAMIC_SHAPE");
    assert!(err.contains("Frobnicate"), "{err}");
    assert_eq!(dyne(&["partition", s(&odd), "--devices", "2", "--fallback", "auto", "-o", s(&none)]).2, err);
    // for training nothing is handed over: the operator is listed
    assert!(fails(&["partition", s(&odd), "--devices", "2", "--task", "train", "-o", s(&none)], "E_UNSUPPORTED_OP").contains("Frobnicate"));
    assert!(!none.exists());
    // the training task counts a training step: another graph and another plan than inference, recorded as such
    let model = dir.join("net.onnx");
    std::fs::write(&model, small_model(false)).unwrap();
    let (infer, train) = (dir.join("infer"), dir.join("train"));
    ok(&["partition", s(&model), "--devices", "2", "-o", s(&infer)]);
    ok(&["partition", s(&model), "--devices", "2", "--task", "train", "--optimizer", "adam", "-o", s(&train)]);
    assert_ne!(read(&infer.join("graph.dcg")), read(&train.join("graph.dcg")));
    let plan = read(&train.join("plan.json"));
    assert!(plan.contains("\"task\":\"train\"") && plan.contains("\"training\":\"bit_exact\""), "{plan}");
    ok(&["verify", s(&train)]);
    // the plan for training is run by training steps
    assert!(ok(&["run", s(&train), "--verify-single"]).trim_end().ends_with("equal to one device bit for bit: yes"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_chain_of_dense_layers_is_read_in_a_stream_and_any_other_model_as_operators() {
    let dir = scratch("two-ways");
    // two dense layers with a rectifier between them
    let constants = [tensor("w1", &[5, 4], &numbers(1, 20), false), tensor("b1", &[5], &numbers(2, 5), false), tensor("w2", &[3, 5], &numbers(3, 15), false), tensor("b2", &[3], &numbers(4, 3), false)];
    let nodes = [node("Gemm", &["x", "w1", "b1"], "h", &[int_attr("transB", 1)]), node("Relu", &["h"], "r", &[]), node("Gemm", &["r", "w2", "b2"], "y", &[int_attr("transB", 1)])];
    let dense = dir.join("dense.onnx");
    std::fs::write(&dense, common::model(&nodes, &constants, &[1, 4], false)).unwrap();
    let out = dir.join("dense-out");
    ok(&["partition", s(&dense), "--devices", "2", "-o", s(&out)]);
    // the streamed way: the model under model/, no record of shapes, and a run that reads the weights from the file
    assert!(out.join("model").join("dense.onnx").exists() && !out.join("model.shapes").exists());
    let report = ok(&["run", s(&out), "--verify-single"]);
    assert!(report.contains("the weights read from their file"), "{report}");
    assert!(report.trim_end().ends_with("bit for bit: yes"), "{report}");
    ok(&["verify", s(&out)]);
    // the same file for training is read as operators: the graph counts a training step
    let train = dir.join("dense-train");
    ok(&["partition", s(&dense), "--devices", "2", "--task", "train", "-o", s(&train)]);
    assert!(train.join("model.shapes").exists());
    assert!(read(&train.join("plan.json")).contains("\"task\":\"train\""));
    // a model with a convolution goes the operators' way
    let conv = dir.join("conv.onnx");
    std::fs::write(&conv, small_model(false)).unwrap();
    let out_conv = dir.join("conv-out");
    ok(&["partition", s(&conv), "--devices", "2", "-o", s(&out_conv)]);
    assert!(out_conv.join("model").join("conv.onnx").exists() && out_conv.join("model.shapes").exists());
    assert!(ok(&["run", s(&out_conv), "--verify-single"]).contains("model: one inference"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_models_own_inputs_come_from_tensor_files_and_its_outputs_go_to_tensor_files() {
    use dyne_split::onnx_run::Tensor;
    use dyne_split::opgraph::OpGraph;
    let dir = scratch("inputs");
    let model = dir.join("net.onnx");
    let bytes = small_model(false);
    std::fs::write(&model, &bytes).unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&model), "--devices", "3", "-o", s(&out)]);
    // three inputs, each in a folder of its own (the folder with the largest number last, not "10" before "2")
    let g = OpGraph::from_onnx(&bytes, &[]).unwrap();
    let sets = dir.join("sets");
    let names = ["case-2", "case-10", "case-1"];
    let inputs: Vec<Tensor> = (0..3).map(|k| input(&[2, 3, 6, 6], 40 + k, false)).collect();
    for (name, x) in names.iter().zip(&inputs) {
        std::fs::create_dir_all(sets.join(name)).unwrap();
        std::fs::write(sets.join(name).join("input_0.pb"), x.to_bytes()).unwrap();
    }
    let results = dir.join("results");
    let report = ok(&["run", s(&out), "--inputs", s(&sets), "--outputs", s(&results), "--verify-single"]);
    assert!(report.starts_with("model: 3 inferences of the inputs in "), "{report}");
    assert!(report.trim_end().ends_with("equal to one device bit for bit: yes"), "{report}");
    let order: Vec<&str> = report.lines().filter_map(|l| l.strip_prefix("inputs ")).map(|l| l.split(':').next().unwrap()).collect();
    assert_eq!(order, ["case-1", "case-2", "case-10"]);
    // every output file is the tensor one device computes for that input
    for (name, x) in names.iter().zip(&inputs) {
        let want = dyne_split::oprun::infer(&g, std::slice::from_ref(x)).unwrap();
        let got = Tensor::from_file(results.join(name).join("output_0.pb")).unwrap();
        assert!(same_bits(&[got], &want), "{name}");
    }
    // one folder with the file itself is one inference, with the same output as in the set
    let one = dir.join("one-result");
    let single = ok(&["run", s(&out), "--inputs", s(&sets.join("case-2")), "--outputs", s(&one)]);
    assert!(single.starts_with("model: 1 inferences of the inputs in "), "{single}");
    assert_eq!(std::fs::read(one.join("output_0.pb")).unwrap(), std::fs::read(results.join("case-2").join("output_0.pb")).unwrap());
    // a tensor of another shape, a folder without inputs, and both ways of giving inputs at once
    std::fs::create_dir_all(sets.join("wrong")).unwrap();
    std::fs::write(sets.join("wrong").join("input_0.pb"), input(&[1, 3, 6, 6], 1, false).to_bytes()).unwrap();
    assert!(fails(&["run", s(&out), "--inputs", s(&sets.join("wrong"))], "E_BAD_INPUT").contains("shape"));
    fails(&["run", s(&out), "--inputs", s(&dir.join("results").join("case-1"))], "E_BAD_INPUT");
    fails(&["run", s(&out), "--inputs", s(&sets.join("case-1")), "--input-seed", "3"], "E_BAD_INPUT");
    // the options are for a model of operators
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, "[problem]\nkind = \"heat\"\ngrid = [12]\nspacing = 0.1\ndt = 0.001\nsteps = 5\n\n[coefficients]\nalpha = 1.0\n").unwrap();
    let out_heat = dir.join("out-heat");
    ok(&["partition", s(&heat), "--devices", "2", "-o", s(&out_heat)]);
    fails(&["run", s(&out_heat), "--inputs", s(&sets.join("case-1"))], "E_MODE_UNSUPPORTED");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two convolutions, a pooling, a global average and a dense layer on an image of `side` rows.
fn image_model(side: usize) -> Vec<u8> {
    let constants = [
        tensor("w", &[8, 3, 3, 3], &numbers(1, 216), false),
        tensor("v", &[16, 8, 3, 3], &numbers(2, 1152), false),
        tensor("d", &[4, 16], &numbers(3, 64), false),
    ];
    let nodes = [
        node("Conv", &["x", "w"], "c", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("Relu", &["c"], "r", &[]),
        node("MaxPool", &["r"], "p", &[ints_attr("kernel_shape", &[2, 2]), ints_attr("strides", &[2, 2])]),
        node("Conv", &["p", "v"], "k", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("GlobalAveragePool", &["k"], "g", &[]),
        node("Flatten", &["g"], "f", &[]),
        node("Gemm", &["f", "d"], "y", &[int_attr("transB", 1)]),
    ];
    model(&nodes, &constants, &[1, 3, side, side], false)
}

#[test]
fn a_large_model_is_split_by_rows_and_a_small_one_by_points() {
    let dir = scratch("grain");
    let sha = |text: &str| text.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    // small: the default is one unit per point, as if asked for, and no file names the units
    let small = dir.join("small.onnx");
    std::fs::write(&small, image_model(8)).unwrap();
    let (auto, element, rows) = (dir.join("auto"), dir.join("element"), dir.join("rows"));
    ok(&["partition", s(&small), "--devices", "3", "-o", s(&auto)]);
    ok(&["partition", s(&small), "--devices", "3", "--grain", "element", "-o", s(&element)]);
    assert_eq!(read(&auto.join("plan.json")), read(&element.join("plan.json")));
    assert_eq!(read(&auto.join("graph.dcg")), read(&element.join("graph.dcg")));
    assert!(!auto.join("model.units").exists());
    // the same model by rows: fewer units, the same outputs, and the units' file is checked
    ok(&["partition", s(&small), "--devices", "3", "--grain", "axis:2", "-o", s(&rows)]);
    ok(&["verify", s(&rows)]);
    let plan = read(&rows.join("plan.json"));
    assert!(plan.contains("position along axis 2 of the inputs, "), "{plan}");
    assert!(plan.contains("are in the graph as shared weights"), "{plan}");
    let by_rows = ok(&["run", s(&rows), "--verify-single"]);
    assert!(by_rows.contains("bit for bit: yes") && by_rows.contains("part 0 to part "), "{by_rows}");
    assert_eq!(sha(&by_rows), sha(&ok(&["run", s(&auto)])));
    ok(&["analyze", s(&small), "--grain", "axis:2", "-o", s(&dir.join("rows.dcg"))]);
    assert_eq!(read(&dir.join("rows.dcg")), read(&rows.join("graph.dcg")));
    let units = read(&rows.join("model.units"));
    for wrong in [String::new(), units.replacen("0 ", "x ", 1), format!("{units}0 1\n"), units.replacen("0 ", "99999999 ", 1)] {
        std::fs::write(rows.join("model.units"), &wrong).unwrap();
        fails(&["verify", s(&rows)], "E_BAD_INPUT");
        fails(&["run", s(&rows)], "E_BAD_INPUT");
    }
    // points moved to another unit of the same operator: a possible file, but not the plan's
    let moved = units.replacen("\n1 ", "\n0 ", 1);
    assert_ne!(moved, units);
    std::fs::write(rows.join("model.units"), &moved).unwrap();
    fails(&["verify", s(&rows)], "E_PLAN_INVALID");
    fails(&["run", s(&rows)], "E_PLAN_INVALID");
    // large: rows by default
    let large = dir.join("large.onnx");
    std::fs::write(&large, image_model(48)).unwrap();
    let out = dir.join("large");
    ok(&["partition", s(&large), "--devices", "3", "-o", s(&out)]);
    ok(&["verify", s(&out)]);
    assert!(read(&out.join("plan.json")).contains("one unit per operator and position along axis 2 of the inputs"));
    assert!(ok(&["run", s(&out), "--verify-single"]).contains("bit for bit: yes"));
    // training by rows is planned the same way
    let train = dir.join("train");
    ok(&["partition", s(&large), "--devices", "2", "--task", "train", "-o", s(&train)]);
    ok(&["verify", s(&train)]);
    assert_eq!(read(&train.join("model.units")), read(&out.join("model.units")));
    // what cannot be meant
    let none = dir.join("none");
    for grain in ["axis:4", "axis:", "rows"] {
        fails(&["partition", s(&small), "--devices", "2", "--grain", grain, "-o", s(&none)], "E_BAD_INPUT");
    }
    let dense = dir.join("dense.onnx");
    std::fs::write(&dense, chain(1.0, 3)).unwrap();
    assert!(fails(&["partition", s(&dense), "--devices", "2", "--grain", "axis:1", "-o", s(&none)], "E_BAD_INPUT").contains("--grain"));
    assert!(!none.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Three inputs, a layer that doubles nothing, a rectifier, and `outputs` rows of `gain` times the identity.
fn chain(gain: f64, outputs: usize) -> Vec<u8> {
    let identity = |rows: usize, x: f64| (0..rows * 3).map(|i| if i / 3 == i % 3 { x } else { 0.0 }).collect::<Vec<f64>>();
    let constants = [tensor("a", &[3, 3], &identity(3, 1.0), false), tensor("b", &[outputs, 3], &identity(outputs, gain), false)];
    let nodes = [node("Gemm", &["x", "a"], "h", &[int_attr("transB", 1)]), node("Relu", &["h"], "r", &[]), node("Gemm", &["r", "b"], "y", &[int_attr("transB", 1)])];
    model(&nodes, &constants, &[1, 3], false)
}

#[test]
fn a_network_applied_again_and_again_needs_a_certified_gain() {
    let dir = scratch("recurrent");
    let file = |name: &str, bytes: Vec<u8>| {
        std::fs::write(dir.join(name), bytes).unwrap();
        dir.join(name)
    };
    let (shrinks, grows, narrow) = (file("shrinks.onnx", chain(0.5, 3)), file("grows.onnx", chain(2.0, 3)), file("narrow.onnx", chain(0.5, 2)));
    let out = dir.join("out");
    ok(&["partition", s(&shrinks), "--devices", "2", "--recurrent", "-o", s(&out)]);
    let plan = read(&out.join("plan.json"));
    assert!(plan.contains("\"stability\":{\"status\":\"verified\",\"method\":\"small_gain\""), "{plan}");
    ok(&["verify", s(&out)]);
    assert!(ok(&["run", s(&out), "--verify-single"]).contains("bit for bit: yes"));
    // a bound that is not below 1 stops the split, or is recorded when that is allowed
    let none = dir.join("none");
    fails(&["partition", s(&grows), "--devices", "2", "--recurrent", "-o", s(&none)], "E_STABILITY_UNVERIFIED");
    assert!(!none.exists());
    let allowed = dir.join("allowed");
    ok(&["partition", s(&grows), "--devices", "2", "--recurrent", "--allow-unverified", "-o", s(&allowed)]);
    assert!(read(&allowed.join("plan.json")).contains("\"stability\":{\"status\":\"unverified\",\"method\":\"small_gain\""));
    // without the option the same network has no such record and is split
    let plain = dir.join("plain");
    ok(&["partition", s(&grows), "--devices", "2", "-o", s(&plain)]);
    assert!(!read(&plain.join("plan.json")).contains("small_gain"));
    // an output that cannot be the next input
    fails(&["partition", s(&narrow), "--devices", "2", "--recurrent", "-o", s(&none)], "E_BAD_INPUT");
    // the method does not apply to a model that is not a chain of dense layers
    let branches = file("sum.onnx", model(&[node("Relu", &["x"], "r", &[]), node("Add", &["x", "r"], "y", &[])], &[], &[1, 4], false));
    fails(&["partition", s(&branches), "--devices", "2", "--recurrent", "-o", s(&none)], "E_STABILITY_UNVERIFIED");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_model_of_operators_is_trained_by_the_command_by_points_and_by_rows() {
    let dir = scratch("train-command");
    let model = dir.join("net.onnx");
    std::fs::write(&model, image_model(8)).unwrap();
    let sha = |text: &str| text.split("sha256 of the parameters after the last step ").nth(1).unwrap()[..64].to_string();
    let mut results = Vec::new();
    for (grain, guarantee) in [("element", "bit_exact"), ("axis:2", "bit_exact"), ("axis:2", "deterministic")] {
        let out = dir.join(format!("{}-{guarantee}", grain.replace(':', "")));
        let text = ok(&["train", s(&model), "--devices", "3", "--grain", grain, "--steps", "2", "--optimizer", "momentum", "--train-guarantee", guarantee, "--verify-single", "-o", s(&out)]);
        assert!(text.trim_end().ends_with("bits: yes") || text.trim_end().ends_with("every step): yes"), "{text}");
        assert!(read(&out.join("training.json")).contains("\"verified\":true"));
        assert!(read(&out.join("plan.json")).contains(&format!("\"training\":\"{guarantee}\"")));
        assert_eq!(out.join("model.units").exists(), grain != "element");
        ok(&["verify", s(&out)]);
        results.push(sha(&text));
    }
    // where the points are computed does not change what is learned
    assert!(results.iter().all(|r| *r == results[0]), "{results:?}");
    // an open batch dimension is fixed as for the split
    let open = dir.join("open.onnx");
    std::fs::write(&open, small_model(true)).unwrap();
    fails(&["train", s(&open), "--devices", "2", "-o", s(&dir.join("none"))], "E_DYNAMIC_SHAPE");
    ok(&["train", s(&open), "--devices", "2", "--input-shape", "2,3,6,6", "--verify-single", "-o", s(&dir.join("fixed"))]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_plan_for_training_is_run_by_training_steps() {
    let dir = scratch("run-training");
    let model = dir.join("net.onnx");
    std::fs::write(&model, image_model(8)).unwrap();
    let map = dir.join("device.yaml");
    std::fs::write(&map, "networks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    let stats = dir.join("stats.json");
    let parameters = |text: &str| text.split("sha256 of the parameters after the last step ").nth(1).unwrap()[..64].to_string();
    for (n, (devices, guarantee)) in [("2", "bit_exact"), (s(&map), "deterministic")].into_iter().enumerate() {
        let (out, trained) = (dir.join(format!("out-{n}")), dir.join(format!("trained-{n}")));
        let split = [s(&model), "--devices", devices, "--grain", "axis:2", "--optimizer", "adam", "--train-guarantee", guarantee];
        ok(&[&["partition", "--task", "train", "-o", s(&out)][..], &split].concat());
        ok(&["verify", s(&out)]);
        let steps = ["--steps", "3", "--rate", "1/50", "--input-seed", "5", "--target-seed", "6", "--verify-single"];
        let ran = ok(&[&["run", s(&out), "--stats", s(&stats)][..], &steps].concat());
        // the same steps as `dyne train`, whose directory can be run again too
        let direct = ok(&[&["train", "-o", s(&trained)][..], &split, &steps].concat());
        assert_eq!(parameters(&ran), parameters(&direct));
        assert_eq!(parameters(&ok(&[&["run", s(&trained)][..], &steps].concat())), parameters(&ran));
        let json = read(&stats);
        assert!(json.contains("\"training\":{\"batch\":1,\"difference\":{\"loss_relative\":0.0,\"parameters_relative_l2\":0.0}"), "{json}");
        assert!(json.contains(&format!("\"values_sha256\":\"{}\"", parameters(&ran))) && json.contains("\"steps\":3,"), "{json}");
        // one step without more options; another plan in the directory is found out
        assert_ne!(parameters(&ok(&["run", s(&out)])), parameters(&ran));
        fails(&["run", s(&out), "--inputs", s(&dir)], "E_MODE_UNSUPPORTED");
        let plan = read(&out.join("plan.json"));
        std::fs::write(out.join("task.json"), read(&out.join("task.json")).replace("axis:2", "axis:3")).unwrap();
        fails(&["run", s(&out)], "E_PLAN_INVALID");
        assert_eq!(read(&out.join("plan.json")), plan);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_streamed_chain_takes_its_own_inputs_and_writes_its_outputs() {
    use dyne_split::onnx_run::Tensor;
    let dir = scratch("stream-inputs");
    let model = dir.join("chain.onnx");
    // three numbers, a rectifier, two outputs of half the first two
    std::fs::write(&model, chain(0.5, 2)).unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&model), "--devices", "2", "-o", s(&out)]);
    assert!(!out.join("model.shapes").exists());
    let (one, two) = (dir.join("in").join("one"), dir.join("in").join("two"));
    for (folder, dims, data) in [(&one, vec![1, 3], vec![1.0, -2.0, 3.0]), (&two, vec![2, 3], vec![4.0, 6.0, 1.0, -1.0, 0.25, 8.0])] {
        std::fs::create_dir_all(folder).unwrap();
        std::fs::write(folder.join("input_0.pb"), Tensor { dims, data, ..input(&[1, 3], 1, false) }.to_bytes()).unwrap();
    }
    let results = dir.join("results");
    let report = ok(&["run", s(&out), "--inputs", s(&dir.join("in")), "--outputs", s(&results), "--verify-single"]);
    assert!(report.starts_with("network: 3 inferences") && report.contains("largest absolute value: 3.0\n") && report.trim_end().ends_with("equal to one device bit for bit: yes"), "{report}");
    let got = |name: &str| Tensor::from_file(results.join(name).join("output_0.pb")).unwrap();
    assert_eq!((got("one").dims, got("one").data), (vec![1, 2], vec![0.5, 0.0]));
    assert_eq!((got("two").dims, got("two").data), (vec![2, 2], vec![2.0, 3.0, 0.0, 0.125]));
    // outputs without inputs: the drawn input's
    ok(&["run", s(&out), "--outputs", s(&results)]);
    assert_eq!(Tensor::from_file(results.join("output_0.pb")).unwrap().dims, [1, 2]);
    // rows of another width, and numbers of another type
    std::fs::write(one.join("input_0.pb"), input(&[1, 4], 1, false).to_bytes()).unwrap();
    fails(&["run", s(&out), "--inputs", s(&one)], "E_BAD_INPUT");
    std::fs::write(one.join("input_0.pb"), input(&[1, 3], 1, true).to_bytes()).unwrap();
    fails(&["run", s(&out), "--inputs", s(&one)], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// 301 channels of 9 by 9: a factor per channel, then the largest value in a window that covers the image. One row
/// of all channels is 10 836 bytes, one channel 324.
fn wide_model() -> Vec<u8> {
    let kernel = tensor("w", &[301, 1, 1, 1], &numbers(1, 301), false);
    let window = [ints_attr("kernel_shape", &[9, 9]), ints_attr("pads", &[4, 4, 4, 4])];
    model(&[node("Conv", &["x", "w"], "c", &[int_attr("group", 301)]), node("MaxPool", &["c"], "y", &window)], &[kernel], &[1, 301, 9, 9], false)
}

#[test]
fn where_rows_do_not_fit_the_other_axes_are_tried_in_order() {
    let dir = scratch("axes");
    let model = dir.join("wide.onnx");
    std::fs::write(&model, wide_model()).unwrap();
    let map = |devices: usize, bytes: u64| {
        let ids: Vec<String> = (0..devices).map(|d| format!("d{d:02}")).collect();
        let path = dir.join(format!("device-{devices}-{bytes}.yaml"));
        let list: String = ids.iter().map(|d| format!("  - {{id: {d}, class: cpu, memory_bytes: {bytes}}}\n")).collect();
        std::fs::write(&path, format!("networks:\n  - {{id: lan, kind: wired, devices: [{}]}}\ndevices:\n{list}", ids.join(", "))).unwrap();
        path
    };
    // 90 % of a device's memory may be used: 10 620 bytes of a tight one
    let (roomy, tight, tiny) = (map(3, 4_000_000), map(64, 11_800), map(64, 300));
    let plan = |name: &str| read(&dir.join(name).join("plan.json"));
    // enough memory: rows, and nothing else was tried
    ok(&["partition", s(&model), "--devices", s(&roomy), "-o", s(&dir.join("rows"))]);
    assert!(plan("rows").contains("along axis 2 of the inputs") && !plan("rows").contains("were tried before"));
    // no device holds a row: units along the channels fit
    let rows = fails(&["partition", s(&model), "--devices", s(&tight), "--grain", "axis:2", "-o", s(&dir.join("none"))], "E_INFEASIBLE_MEMORY");
    assert!(!rows.contains("tried"), "{rows}");
    let out = dir.join("channels");
    ok(&["partition", s(&model), "--devices", s(&tight), "-o", s(&out)]);
    assert!(plan("channels").contains("along axis 1 of the inputs") && plan("channels").contains("units along axis:2 were tried before: E_INFEASIBLE_MEMORY"), "{}", plan("channels"));
    ok(&["verify", s(&out)]);
    assert!(ok(&["run", s(&out), "--verify-single"]).contains("bit for bit: yes"));
    // it is the split `--grain axis:1` gives, and the same every time
    let asked = dir.join("asked");
    ok(&["partition", s(&model), "--devices", s(&tight), "--grain", "axis:1", "-o", s(&asked)]);
    for name in ["graph.dcg", "model.units"] {
        assert_eq!(read(&asked.join(name)), read(&out.join(name)), "{name}");
    }
    ok(&["partition", s(&model), "--devices", s(&tight), "-o", s(&dir.join("again"))]);
    assert_eq!(plan("again"), plan("channels"));
    // the fallback plans are over the plan's units
    let few = map(3, 4_000_000);
    let healed = dir.join("healed");
    ok(&["partition", s(&model), "--devices", s(&few), "--recovery", "none", "-o", s(&healed)]);
    assert_eq!(read(&healed.join("model.units")), read(&dir.join("rows").join("model.units")));
    // no axis fits: the error is the first one's and lists all that were tried
    let none = fails(&["partition", s(&model), "--devices", s(&tiny), "-o", s(&dir.join("none"))], "E_INFEASIBLE_MEMORY");
    for grain in ["axis:2", "axis:1", "axis:3"] {
        assert!(none.contains(&format!("\"grain\":\"{grain}\"")), "{none}");
    }
    assert!(!dir.join("none").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
