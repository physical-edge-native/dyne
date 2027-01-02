//! An ONNX model of operators through the command (issue #561): `dyne partition model.onnx`, `dyne run`,
//! `--input-shape`, `--task train`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::*;

/// A network file: 67 inputs, two layers of 48, 8 outputs.
const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-onnx-command-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs `dyne` with these arguments. The tests here are not about the plans for the loss of a device, which
/// `dyne partition` makes without being asked and which take one more split per device, so they turn them off.
fn dyne(args: &[&str]) -> (Option<i32>, String, String) {
    let asked = ["--fallback-plans", "--recovery", "--replicas", "--checkpoint-interval", "--global-replica", "--allow-no-fallback"];
    let never: &[&str] = if args.first() == Some(&"partition") && !args.iter().any(|a| asked.contains(a)) { &["--fallback-plans", "never"] } else { &[] };
    let o = Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).args(never).output().unwrap();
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
    // under events, too, the model computes: it is no graph given directly, whose units only count their steps
    std::fs::write(dir.join("runtime.yaml"), "version: 1\n").unwrap();
    assert!(ok(&["run", s(&infer), "--steps", "2", "--runtime", s(&dir.join("runtime.yaml")), "--verify-single"]).contains("inference 2: sha256 of the outputs"));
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
    assert!(report.contains("each by itself with its own and received values"), "{report}");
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
    let once = read(&plain.join("plan.json"));
    assert!(once.contains("\"stability\":{\"status\":\"not_applicable\",\"method\":\"single_pass\""), "{once}");
    ok(&["verify", s(&plain)]);
    // a record that claims more than is known is refused
    std::fs::write(plain.join("plan.json"), once.replace("\"status\":\"not_applicable\"", "\"status\":\"verified\"")).unwrap();
    fails(&["verify", s(&plain)], "E_PLAN_INVALID");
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
        assert_eq!(text.contains("largest difference from one device: loss "), guarantee == "deterministic", "{text}");
        results.push(sha(&text));
    }
    // where the points are computed does not change what is learned, unless sums of terms are sent
    assert_eq!(results[0], results[1]);
    // an open batch dimension is fixed as for the split
    let open = dir.join("open.onnx");
    std::fs::write(&open, small_model(true)).unwrap();
    fails(&["train", s(&open), "--devices", "2", "-o", s(&dir.join("none"))], "E_DYNAMIC_SHAPE");
    ok(&["train", s(&open), "--devices", "2", "--input-shape", "2,3,6,6", "--verify-single", "-o", s(&dir.join("fixed"))]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The traffic in the statistics of a dense network's training is the plan's, for the bit-exact step and for the
/// deterministic one, which sends sums.
#[test]
fn the_statistics_of_a_dense_networks_training_have_its_traffic() {
    let dir = scratch("training-traffic");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");
    let stats = dir.join("stats.json");
    let total = |json: &str| json.split("\"total\":{").nth(1).unwrap().split("\"interface\":").nth(1).unwrap().split(',').next().unwrap().to_string();
    for guarantee in ["bit_exact", "deterministic"] {
        let out = dir.join(guarantee);
        ok(&["partition", model, "--devices", "3", "--task", "train", "--batch", "4", "--train-guarantee", guarantee, "-o", s(&out)]);
        ok(&["run", s(&out), "--stats", s(&stats)]);
        let sent = read(&stats).split("\"traffic\":").nth(1).unwrap().to_string();
        let planned = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap().traffic.to_json();
        assert!(sent.starts_with(&planned), "{guarantee}: planned {}, sent {}", total(&planned), total(&sent));
    }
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
        // what the steps sent, per second and in the plan's classes: what the plan counts
        let planned = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap().traffic;
        assert!(!planned.total.interface.is_zero());
        assert!(json.contains(&format!("\"traffic\":{}", planned.to_json())), "{} in {json}", planned.to_json());
        // one step without more options; another plan in the directory is found out
        assert_ne!(parameters(&ok(&["run", s(&out)])), parameters(&ran));
        fails(&["run", s(&out), "--outputs", s(&dir)], "E_MODE_UNSUPPORTED");
        let plan = read(&out.join("plan.json"));
        std::fs::write(out.join("task.json"), read(&out.join("task.json")).replace("axis:2", "axis:3")).unwrap();
        fails(&["run", s(&out)], "E_PLAN_INVALID");
        assert_eq!(read(&out.join("plan.json")), plan);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Six token numbers and a mask of whole numbers; each token is a row of a 10 x 4 table, then a layer.
fn token_model() -> Vec<u8> {
    let constants = [tensor("table", &[10, 4], &numbers(1, 40), false), tensor("w", &[4, 2], &numbers(2, 8), false)];
    let nodes = [node("Gather", &["table", "ids:0"], "e", &[]), node("MatMul", &["e", "w"], "h", &[]), node("Cast", &["mask"], "m", &[int_attr("to", 1)]), node("Mul", &["h", "m"], "y", &[])];
    let inputs = [Input { name: "ids:0", int: true, dims: &[Some(1), Some(6)] }, Input { name: "mask", int: true, dims: &[Some(6), Some(1)] }];
    model_with(&nodes, &constants, &inputs, &["y"], false, 20)
}

#[test]
fn whole_number_inputs_and_a_training_batch_are_given_or_drawn_from_a_stated_range() {
    use dyne_split::onnx_run::{Dtype, Tensor};
    let dir = scratch("ranges");
    let model = dir.join("tokens.onnx");
    std::fs::write(&model, token_model()).unwrap();
    let (out, train) = (dir.join("out"), dir.join("train"));
    ok(&["partition", s(&model), "--devices", "2", "-o", s(&out)]);
    ok(&["partition", s(&model), "--devices", "2", "--task", "train", "-o", s(&train)]);
    // without a range the numbers are 0, and the text says so
    let zeros = ok(&["run", s(&out), "--verify-single"]);
    assert!(zeros.contains("input ids:0: whole numbers, all 0 (") && zeros.contains("largest absolute value: 0.0\n"), "{zeros}");
    let ranges = ["--input-range", "ids:0:3:9", "--input-range", "mask:1:1", "--verify-single"];
    let sha = |text: &str| text.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    let run = |dir: &Path, more: &[&str]| ok(&[&["run", s(dir)][..], more].concat());
    let drawn = run(&out, &ranges);
    assert!(drawn.contains("input ids:0: whole numbers drawn from 3 to 9\n") && drawn.contains("input mask: whole numbers drawn from 1 to 1\n") && !drawn.contains("largest absolute value: 0.0\n"), "{drawn}");
    // the same from files: the seed is stated, so the numbers can be written down
    let g = dyne_split::opgraph::OpGraph::from_onnx(&token_model(), &[]).unwrap();
    let parsed = dyne_split::model_inputs::InputRange::parse_all(["ids:0:3:9", "mask:1:1"].into_iter()).unwrap();
    let (batch, _) = dyne_split::model_inputs::drawn_inputs(&g, 1, &parsed).unwrap();
    assert!(batch[0].data.iter().all(|x| (3.0..=9.0).contains(x) && x.fract() == 0.0) && batch[1].data == [1.0; 6], "{batch:?}");
    let folder = dir.join("in").join("a");
    std::fs::create_dir_all(&folder).unwrap();
    for (k, t) in batch.iter().enumerate() {
        std::fs::write(folder.join(format!("input_{k}.pb")), t.to_bytes()).unwrap();
    }
    assert_eq!(sha(&run(&out, &["--inputs", s(&folder)])), sha(&drawn));
    // training steps on both, by `dyne run` and by `dyne train`
    let parameters = |text: &str| text.split("sha256 of the parameters after the last step ").nth(1).unwrap()[..64].to_string();
    let steps = ["--steps", "2", "--verify-single"];
    let by_range = run(&train, &[&ranges[..4], &steps].concat());
    assert!(by_range.trim_end().ends_with("equal to one device bit for bit: yes") && by_range.contains("whole numbers drawn from 3 to 9\n"), "{by_range}");
    assert_ne!(parameters(&by_range), parameters(&run(&train, &steps)));
    for given in [&folder, &dir.join("in")] {
        assert_eq!(parameters(&run(&train, &[&["--inputs", s(given)][..], &steps].concat())), parameters(&by_range));
    }
    for (n, batch) in [&["--inputs", s(&folder)][..], &ranges[..4]].into_iter().enumerate() {
        let made = dir.join(format!("trained-{n}"));
        let text = ok(&[&["train", s(&model), "--devices", "2", "-o", s(&made)][..], batch, &steps].concat());
        assert_eq!(parameters(&text), parameters(&by_range));
        // how the batch was given is not part of the split: the directory runs with another one
        assert_eq!(read(&made.join("task.json")), read(&dir.join("trained-0").join("task.json")));
        ok(&["run", s(&made)]);
    }
    // ranges that are none, inputs that are not there or not whole numbers, both ways at once
    for wrong in ["ids:0", "ids:0:9:3", "ids:0:a:3", ":0:3", "other:0:3", "ids:0:0:99999999999999999"] {
        fails(&["run", s(&out), "--input-range", wrong], "E_BAD_INPUT");
        fails(&["run", s(&train), "--input-range", wrong], "E_BAD_INPUT");
    }
    fails(&["run", s(&out), "--input-range", "mask:0:1", "--input-range", "mask:0:1"], "E_BAD_INPUT");
    fails(&["run", s(&out), "--input-range", "mask:0:1", "--inputs", s(&folder)], "E_BAD_INPUT");
    let none = dir.join("none");
    fails(&["train", s(&model), "--devices", "2", "--inputs", s(&folder), "--input-seed", "2", "-o", s(&none)], "E_BAD_INPUT");
    let image = dir.join("image.onnx");
    std::fs::write(&image, small_model(false)).unwrap();
    let floats = fails(&["train", s(&image), "--devices", "2", "--input-range", "x:0:1", "-o", s(&none)], "E_BAD_INPUT");
    assert!(floats.contains("floating-point"), "{floats}");
    fails(&["train", MODEL, "--devices", "2", "--input-range", "x:0:1", "-o", s(&none)], "E_BAD_INPUT");
    // a batch is one set, of the model's shapes and kinds of numbers
    let other = dir.join("in").join("b");
    std::fs::create_dir_all(&other).unwrap();
    std::fs::write(other.join("input_1.pb"), batch[1].to_bytes()).unwrap();
    std::fs::write(other.join("input_0.pb"), batch[0].to_bytes()).unwrap();
    assert!(fails(&["run", s(&train), "--inputs", s(&dir.join("in"))], "E_BAD_INPUT").contains("2 sets of inputs"));
    std::fs::write(other.join("input_0.pb"), Tensor { dtype: Dtype::F32, ..batch[0].clone() }.to_bytes()).unwrap();
    assert!(fails(&["run", s(&train), "--inputs", s(&other)], "E_BAD_INPUT").contains("floating-point numbers"));
    std::fs::write(other.join("input_0.pb"), Tensor { dims: vec![6, 1], ..batch[0].clone() }.to_bytes()).unwrap();
    assert!(fails(&["run", s(&train), "--inputs", s(&other)], "E_BAD_INPUT").contains("shape"));
    // the option is for these models only
    let chained = dir.join("chain.onnx");
    std::fs::write(&chained, chain(0.5, 2)).unwrap();
    ok(&["partition", s(&chained), "--devices", "2", "-o", s(&none)]);
    fails(&["run", s(&none), "--input-range", "x:0:1"], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_training_step_that_is_not_finite_never_passes() {
    let dir = scratch("not-finite");
    let model = dir.join("chain.onnx");
    // 32-bit weights of 1e30: the output is finite, its square is not
    std::fs::write(&model, chain(1e30, 2)).unwrap();
    for guarantee in ["bit_exact", "deterministic"] {
        let out = dir.join(guarantee);
        let train = ["train", s(&model), "--devices", "2", "--train-guarantee", guarantee, "--steps", "3", "-o", s(&out)];
        // (such a model's split also has warnings on standard error, so the code is looked for)
        let (code, _, err) = dyne(&[&train[..], &["--verify-single"]].concat());
        assert!(code != Some(0) && err.contains("{\"code\":\"E_MODE_UNSUPPORTED\""), "{err}");
        assert!(err.contains("not finite: ") && !err.contains(": yes"), "{err}");
        assert!(read(&out.join("training.json")).contains("\"verified\":false"));
        // without the comparison the text still says so
        assert!(ok(&train).contains("not finite: "));
        fails(&["run", s(&out), "--steps", "3", "--verify-single"], "E_MODE_UNSUPPORTED");
    }
    // the same for a network file
    let out = dir.join("network");
    let err = fails(&["train", MODEL, "--devices", "3", "--steps", "9", "--rate", "1000000000000000000000000000000", "--verify-single", "-o", s(&out)], "E_MODE_UNSUPPORTED");
    assert!(err.contains("not finite: ") && !err.contains(": yes"), "{err}");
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
    // (64 devices and no plans for their loss: this is about the units)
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
    for grain in ["axis:2", "axis:1", "axis:3", "axis:0"] {
        assert!(none.contains(&format!("\"grain\":\"{grain}\"")), "{none}");
    }
    assert!(!dir.join("none").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With one sample the first axis has length 1 and still makes units of its own: every operator is one, so a model
/// whose tokens each need all weights can be divided by layers. It is tried last, also for token numbers.
#[test]
fn one_unit_per_operator_is_tried_last_also_for_one_sample() {
    use dyne_split::opcoupling::Grain::Along;
    use dyne_split::opgrain::{candidates, GrainSetting};
    let dir = scratch("layers");
    // 64 tokens through four layers of 64 x 64 weights: above the limit up to which units are points. (Without the
    // square it would be a chain of dense layers, which is read in a stream.)
    let layers = |first: Vec<Vec<u8>>, inputs: &[Input<'_>], table: bool| {
        let mut constants: Vec<Vec<u8>> = (0..4).map(|k| tensor(&format!("w{k}"), &[64, 64], &numbers(k + 1, 64 * 64), false)).collect();
        if table {
            constants.push(tensor("table", &[30, 64], &numbers(9, 30 * 64), false));
        }
        let mut nodes = first;
        nodes.extend((0..4).map(|k| node("MatMul", &[&format!("h{k}"), &format!("w{k}")], &format!("h{}", k + 1), &[])));
        nodes.push(node("Mul", &["h4", "h4"], "y", &[]));
        model_with(&nodes, &constants, inputs, &["y"], false, 20)
    };
    let values = layers(vec![], &[Input { name: "h0", int: false, dims: &[Some(1), Some(64), Some(64)] }], false);
    let tokens = layers(vec![node("Gather", &["table", "ids"], "h0", &[])], &[Input { name: "ids", int: true, dims: &[Some(1), Some(64)] }], true);
    let tried = |bytes: &[u8]| candidates(&dyne_split::opgraph::OpGraph::from_onnx(bytes, &[]).unwrap(), GrainSetting::Auto).unwrap();
    assert_eq!(tried(&values), [Along { axis: 1 }, Along { axis: 2 }, Along { axis: 0 }]);
    assert_eq!(tried(&tokens), [Along { axis: 1 }, Along { axis: 0 }]);
    // where nothing fits the error says that it was tried
    let (model, map, out) = (dir.join("tokens.onnx"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&model, &tokens).unwrap();
    std::fs::write(&map, "networks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu, memory_bytes: 20000}\n  - {id: b, class: cpu, memory_bytes: 20000}\n").unwrap();
    let e = fails(&["partition", s(&model), "--devices", s(&map), "-o", s(&out)], "E_INFEASIBLE_MEMORY");
    assert!(e.contains("\"grain\":\"axis:1\"") && e.contains("\"grain\":\"axis:0\""), "{e}");
    // and its split runs with the bits of one device
    ok(&["partition", s(&model), "--devices", "2", "--grain", "axis:0", "-o", s(&out)]);
    assert!(ok(&["run", s(&out), "--verify-single"]).contains("bit for bit: yes"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// "Supported" means that a model with the operator goes through `dyne partition` and `dyne run`, and gives on two
/// devices the bits of one: one small model for every operator of the list, so that a new entry needs a model here.
#[test]
fn every_operator_of_the_list_is_split_and_run_by_the_command() {
    let (x, k, p) = ("x", "k", "p");
    let one = |op: &str, inputs: &[&str], attrs: &[Vec<u8>]| vec![node(op, inputs, "y", attrs)];
    let chosen = |op: &str, inputs: &[&str]| vec![node(op, inputs, "c", &[]), node("Where", &["c", x, k], "y", &[])];
    let cases: Vec<(&str, Vec<Vec<u8>>)> = vec![
        ("Add", one("Add", &[x, k], &[])),
        ("And", vec![node("Greater", &[x, "zero"], "a", &[]), node("Greater", &[k, "zero"], "b", &[]), node("And", &["a", "b"], "c", &[]), node("Where", &["c", x, k], "y", &[])]),
        ("AveragePool", one("AveragePool", &[x], &[ints_attr("kernel_shape", &[2, 2])])),
        ("BatchNormalization", one("BatchNormalization", &[x, "two", "two", "two", "two"], &[])),
        ("Cast", vec![node("Greater", &[x, k], "c", &[]), node("Cast", &["c"], "f", &[int_attr("to", 1)]), node("Add", &["f", x], "y", &[])]),
        ("Clip", one("Clip", &[x, "zero", "half"], &[])),
        ("Concat", one("Concat", &[x, k], &[int_attr("axis", 1)])),
        ("Constant", vec![node("Constant", &[], "h", &[float_attr("value_float", 1.5)]), node("Mul", &[x, "h"], "y", &[])]),
        ("ConstantOfShape", vec![node("ConstantOfShape", &["shape"], "z", &[]), node("Add", &[x, "z"], "y", &[])]),
        ("Conv", one("Conv", &[x, "kernel"], &[])),
        ("ConvTranspose", one("ConvTranspose", &[x, "kernel"], &[])),
        ("Cos", one("Cos", &[x], &[])),
        ("CumSum", one("CumSum", &[x, "axis"], &[])),
        ("Div", one("Div", &[x, k], &[])),
        ("Einsum", one("Einsum", &[x, "square"], &[str_attr("equation", "abij,jk->abik")])),
        ("Elu", one("Elu", &[x], &[])),
        ("Equal", chosen("Equal", &[x, k])),
        ("Erf", one("Erf", &[x], &[])),
        ("Exp", one("Exp", &[x], &[])),
        ("Expand", vec![node("Expand", &["half", "shape"], "z", &[]), node("Mul", &[x, "z"], "y", &[])]),
        ("Flatten", vec![node("Flatten", &[x], "f", &[]), node("Tanh", &["f"], "y", &[])]),
        ("Gather", vec![node("Gather", &[x, "picked"], "g", &[int_attr("axis", 3)]), node("Tanh", &["g"], "y", &[])]),
        ("Gelu", one("Gelu", &[x], &[])),
        ("Gemm", vec![node("Flatten", &[x], "f", &[int_attr("axis", 3)]), node("Gemm", &["f", "square"], "y", &[])]),
        ("GlobalAveragePool", one("GlobalAveragePool", &[x], &[])),
        ("Greater", chosen("Greater", &[x, k])),
        ("GreaterOrEqual", chosen("GreaterOrEqual", &[x, k])),
        ("Identity", vec![node("Identity", &[x], "i", &[]), node("Tanh", &["i"], "y", &[])]),
        ("IsNaN", vec![node("Sqrt", &[x], "r", &[]), node("IsNaN", &["r"], "c", &[]), node("Where", &["c", "zero", "r"], "y", &[])]),
        ("LayerNormalization", one("LayerNormalization", &[x, "four"], &[])),
        ("LeakyRelu", one("LeakyRelu", &[x], &[])),
        ("LessOrEqual", chosen("LessOrEqual", &[x, k])),
        ("MatMul", one("MatMul", &[x, "square"], &[])),
        ("Max", one("Max", &[x, k], &[])),
        ("MaxPool", one("MaxPool", &[x], &[ints_attr("kernel_shape", &[2, 2])])),
        ("Min", one("Min", &[x, k], &[])),
        ("Mish", one("Mish", &[x], &[])),
        ("Mul", one("Mul", &[x, k], &[])),
        ("Neg", one("Neg", &[x], &[])),
        ("Pow", one("Pow", &[p, "half"], &[])),
        ("Range", vec![node("Range", &["from", "to", "by"], "r", &[]), node("Mul", &[x, "r"], "y", &[])]),
        ("Reciprocal", one("Reciprocal", &[p], &[])),
        ("ReduceMean", one("ReduceMean", &[x, "last"], &[])),
        ("ReduceMin", one("ReduceMin", &[x, "last"], &[])),
        ("ReduceSum", one("ReduceSum", &[x, "last"], &[])),
        ("ReduceSumSquare", one("ReduceSumSquare", &[x, "last"], &[])),
        ("Relu", one("Relu", &[x], &[])),
        ("Reshape", vec![node("Reshape", &[x, "flat"], "f", &[]), node("Tanh", &["f"], "y", &[])]),
        ("Resize", one("Resize", &[x, "", "scales"], &[])),
        ("ScatterND", vec![node("Tanh", &[x], "t", &[]), node("ScatterND", &["zeros", "places", "t"], "y", &[str_attr("reduction", "add")])]),
        ("Shape", vec![node("Shape", &[x], "d", &[]), node("Cast", &["d"], "f", &[int_attr("to", 1)]), node("Mul", &[x, "f"], "y", &[])]),
        ("Sigmoid", one("Sigmoid", &[x], &[])),
        ("Sin", one("Sin", &[x], &[])),
        ("Slice", vec![node("Slice", &[x, "one", "three", "last"], "z", &[]), node("Tanh", &["z"], "y", &[])]),
        ("Softmax", one("Softmax", &[x], &[])),
        ("Softplus", one("Softplus", &[x], &[])),
        ("Split", vec![node_with_outputs("Split", &[x], &["a", "b"], &[int_attr("axis", 3), int_attr("num_outputs", 2)]), node("Mul", &["a", "b"], "y", &[])]),
        ("Sqrt", one("Sqrt", &[p], &[])),
        ("Squeeze", vec![node("Squeeze", &[x, "first"], "q", &[]), node("Tanh", &["q"], "y", &[])]),
        ("Sub", one("Sub", &[x, k], &[])),
        ("Tan", one("Tan", &[x], &[])),
        ("Tanh", one("Tanh", &[x], &[])),
        ("Transpose", vec![node("Transpose", &[x], "t", &[ints_attr("perm", &[0, 1, 3, 2])]), node("Mul", &["t", k], "y", &[])]),
        ("Unsqueeze", vec![node("Unsqueeze", &[x, "first"], "u", &[]), node("Tanh", &["u"], "y", &[])]),
        ("Where", chosen("Greater", &[k, x])),
    ];
    let tried: Vec<&str> = cases.iter().map(|c| c.0).collect();
    assert_eq!(tried, dyne_split::onnx_ops::SUPPORTED_OPS, "a model for every operator, in the order of the list");
    let float = |name: &str, dims: &[usize], v: &[f64]| tensor(name, dims, v, false);
    let constants = [
        float("k", &[1, 2, 4, 4], &numbers(5, 32)),
        float("kernel", &[2, 2, 2, 2], &numbers(6, 16)),
        float("square", &[4, 4], &numbers(7, 16)),
        float("two", &[2], &[0.5, 1.5]),
        float("four", &[4], &[1.0, 2.0, 0.5, 1.5]),
        float("zero", &[], &[0.0]),
        float("half", &[], &[0.5]),
        float("from", &[], &[1.0]),
        float("to", &[], &[5.0]),
        float("by", &[], &[1.0]),
        float("scales", &[4], &[1.0, 1.0, 2.0, 2.0]),
        float("zeros", &[2, 2, 4, 4], &[0.0; 64]),
        int_tensor("places", &[1, 1], &[1]),
        int_tensor("shape", &[4], &[1, 2, 4, 4]),
        int_tensor("flat", &[2], &[4, 8]),
        int_tensor("picked", &[3], &[3, 0, 0]),
        int_tensor("axis", &[], &[3]),
        int_tensor("last", &[1], &[3]),
        int_tensor("first", &[1], &[0]),
        int_tensor("one", &[1], &[1]),
        int_tensor("three", &[1], &[3]),
    ];
    let dir = scratch("every-operator");
    let mut wrong = Vec::new();
    for (op, mut nodes) in cases {
        nodes.insert(0, node("Sigmoid", &[x], p, &[]));
        // (what no node reads is left out)
        let bytes = model_with(&nodes, &constants, &[Input { name: x, int: false, dims: &[Some(1), Some(2), Some(4), Some(4)] }], &["y"], false, 20);
        let (file, out) = (dir.join(format!("{op}.onnx")), dir.join(op));
        std::fs::write(&file, bytes).unwrap();
        let (code, _, err) = dyne(&["partition", s(&file), "--devices", "2", "--fallback", "forbid", "-o", s(&out)]);
        if code != Some(0) {
            wrong.push(format!("{op}, partition: {err}"));
            continue;
        }
        let (code, text, err) = dyne(&["run", s(&out), "--verify-single"]);
        if code != Some(0) || !text.contains("bit for bit: yes") {
            wrong.push(format!("{op}, run: {text}{err}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// One sum is never divided: when the numbers it adds and their weights fit on no device, the split stops, although
/// all devices together have room for them.
#[test]
fn a_sum_whose_inputs_fit_on_no_device_stops_the_split() {
    let dir = scratch("one-sum");
    let file = dir.join("sum.onnx");
    // 1000 weights and 1000 inputs of 4 bytes
    std::fs::write(&file, model(&[node("MatMul", &["x", "w"], "y", &[])], &[tensor("w", &[1000, 1], &numbers(9, 1000), false)], &[1, 1000], false)).unwrap();
    let devices = |memory: u64| {
        let map = dir.join(format!("{memory}.yaml"));
        let each: String = ["a", "b", "c", "d"].iter().map(|d| format!("  - {{id: {d}, class: cpu, memory_bytes: {memory}, flops: 1000000}}\n")).collect();
        std::fs::write(&map, format!("version: 1\nnetworks:\n  - {{id: n, kind: wired, bandwidth_bps: 1000000000, latency_s: 0.001, devices: [a, b, c, d]}}\ndevices:\n{each}")).unwrap();
        map
    };
    let out = dir.join("out");
    ok(&["partition", s(&file), "--devices", s(&devices(20000)), "-o", s(&out)]);
    let none = dir.join("none");
    fails(&["partition", s(&file), "--devices", s(&devices(6000)), "-o", s(&none)], "E_INFEASIBLE_MEMORY");
    assert!(!none.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

fn load(bytes: &[u8]) -> Box<mlp_core::Mlp> {
    let mut m = Box::new(mlp_core::new_mlp());
    m.load_buf_mut()[..bytes.len()].copy_from_slice(bytes);
    assert_eq!(m.model_load(bytes.len()), mlp_core::LOAD_OK);
    m
}

/// One inference sends every value once, whatever the number of layers, and the statistics count the traffic per
/// inference, as the plan does: for a network file, a chain of dense layers and a model of operators, also when several
/// inputs are given.
#[test]
fn an_inference_sends_what_the_plan_says_once() {
    let dir = scratch("once");
    let dense = dir.join("dense.onnx");
    std::fs::write(&dense, chain(0.5, 3)).unwrap();
    let operators = dir.join("operators.onnx");
    std::fs::write(&operators, small_model(false)).unwrap();
    for (name, model, devices) in [("file", MODEL, "3"), ("dense", s(&dense), "2"), ("operators", s(&operators), "3")] {
        let (out, stats) = (dir.join(name), dir.join(format!("{name}.json")));
        ok(&["partition", model, "--devices", devices, "-o", s(&out)]);
        let plan = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap();
        let planned: u64 = plan.interfaces.iter().map(|i| i.exchange.bytes_a_to_b + i.exchange.bytes_b_to_a).sum();
        assert!(planned > 0, "{name}");
        if name == "file" {
            // the exchanges follow one another as often as the plan's rounds say
            let m = load(&std::fs::read(model).unwrap());
            let network = dyne_split::mlp_model::MlpVertices::new(&m, vec![0.0; m.n_in()]);
            let graph = dyne_split::entries::mlp(&m, dyne_split::rational::Rational::ONE).unwrap();
            let table = network.each_value_once(&plan.exchange_table(&dyne_split::matching::Demand::from_graph(&graph)).unwrap());
            let at: std::collections::BTreeSet<u64> = table.flows.iter().map(|f| f.phase_steps).collect();
            assert_eq!((at.len() as u64, network.steps()), (plan.rounds, 3));
        }
        let mut runs = vec![(1, vec!["run", s(&out), "--verify-single", "--stats", s(&stats)])];
        let folder = dir.join(format!("{name}-in"));
        if name != "file" {
            for set in ["one", "two"] {
                let dims: &[usize] = if name == "dense" { &[1, 3] } else { &[2, 3, 6, 6] };
                let data = numbers(31, dims.iter().product());
                let t = dyne_split::onnx_run::Tensor { name: String::new(), dtype: dyne_split::onnx_run::Dtype::F32, dims: dims.to_vec(), data };
                std::fs::create_dir_all(folder.join(set)).unwrap();
                std::fs::write(folder.join(set).join("input_0.pb"), t.to_bytes()).unwrap();
            }
            runs.push((2, vec!["run", s(&out), "--inputs", s(&folder), "--stats", s(&stats)]));
        }
        for (inferences, args) in runs {
            ok(&args);
            let json = read(&stats);
            // bytes of one exchange times exchanges, over every interface
            let of = |entry: &str, key: &str| entry.split(&format!("\"{key}\":")).nth(1).unwrap().split([',', '}']).next().unwrap().parse::<u64>().unwrap();
            let interfaces = json.split("\"interfaces\":[").nth(1).unwrap().split(']').next().unwrap();
            let sent: u64 = interfaces.split("},").map(|e| of(e, "bytes_per_exchange") * of(e, "exchanges")).sum();
            assert_eq!(sent, planned * inferences, "{name}, {inferences}: {interfaces}");
            assert!(json.contains(&format!("\"traffic\":{}", plan.traffic.to_json())), "{name}, {inferences}: planned {}\n{json}", plan.traffic.to_json());
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
