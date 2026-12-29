//! `--recompute N` of `dyne partition --task train` and `dyne train`: a training step that computes values again instead of
//! keeping them (issue #561). The same bits, less memory in the plan, and splits of devices that are too small otherwise.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::commands::main;
use dyne_split::error::{ErrorCode, SplitError};
use dyne_split::plan::PartitionPlan;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-recompute-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dyne(args: &[&str]) -> Result<String, SplitError> {
    main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

/// Eight residual blocks of one small convolution each: the values of a step are many times the weights.
fn write_model(path: &Path) {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.4).collect::<Vec<_>>(), false);
    let (mut nodes, mut constants, mut last) = (Vec::new(), Vec::new(), "x".to_string());
    for k in 0..8u64 {
        let (c, r, s, kernel) = (format!("c{k}"), format!("r{k}"), format!("s{k}"), format!("w{k}"));
        nodes.extend([node("Conv", &[&last, &kernel], &c, &[ints_attr("pads", &[1, 1, 1, 1])]), node("Tanh", &[&c], &r, &[]), node("Add", &[&r, &last], &s, &[])]);
        constants.push(w(&kernel, &[2, 2, 3, 3], k + 1));
        last = s;
    }
    nodes.push(node("GlobalAveragePool", &[&last], "y", &[]));
    std::fs::write(path, model(&nodes, &constants, &[1, 2, 24, 24], false)).unwrap();
}

fn plan(out: &Path) -> PartitionPlan {
    PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap()
}

fn text(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn a_plan_with_values_computed_again_needs_less_memory_and_trains_with_the_same_bits() {
    let dir = scratch("plan");
    let model = dir.join("m.onnx");
    write_model(&model);
    let split = |out: &Path, more: &[&str]| dyne(&[&["partition", text(&model), "--devices", "2", "--task", "train", "--grain", "axis:2", "-o", text(out)], more].concat());
    let (kept, again) = (dir.join("kept"), dir.join("again"));
    let said = [split(&kept, &[]).unwrap(), split(&again, &["--recompute", "4"]).unwrap()];
    // the split says whether a run under self-healing can go on with it, and gives no advice that would be refused
    let runtime = dir.join("runtime.yaml");
    std::fs::write(&runtime, "version: 1\n").unwrap();
    for (out, said) in [&kept, &again].into_iter().zip(&said) {
        let run = dyne(&["run", text(out), "--runtime", text(&runtime), "--steps", "1"]);
        assert_eq!(said.contains("note: `dyne run --runtime` cannot go on"), run.is_err(), "{said}\n{run:?}");
        assert_eq!(said.contains("(--recovery rollback saves it)"), run.is_ok(), "{said}");
    }
    assert!(said[1].contains("cannot go on"));
    let most = |p: &PartitionPlan| p.parts.iter().map(|x| x.memory_bytes).max().unwrap();
    let (a, b) = (plan(&kept), plan(&again));
    assert!(most(&b) * 10 < most(&a) * 9, "{} and {}", most(&b), most(&a));
    let notes = |out: &Path| std::fs::read_to_string(out.join("plan.json")).unwrap();
    assert!(notes(&again).contains("computes values again in 4 segments") && !notes(&kept).contains("computes values again"));
    // the plan is checked and run with the option it was made with
    for out in [&kept, &again] {
        dyne(&["verify", text(out)]).unwrap();
        let run = dyne(&["run", text(out), "--steps", "2", "--verify-single"]).unwrap();
        assert!(run.contains("equal to one device bit for bit (gradients, parameters, optimizer state, every step): yes"), "{run}");
    }
    // the same parameters after the same steps, whatever is computed again, with every optimizer, on one device and on two.
    // Under `deterministic` the bits are those of a split, and the split may be another one when less memory is needed: so
    // the same parameters for the same split
    let cases = ["bit_exact", "deterministic"].into_iter().flat_map(|g| ["1", "2"].map(|n| (g, n))).flat_map(|(g, n)| ["sgd", "adam"].map(|o| (g, n, o)));
    for (guarantee, devices, optimizer) in cases {
        let ends: Vec<(String, Vec<_>)> = ["0", "2", "5"]
            .iter()
            .map(|n| {
                let out = dir.join(format!("train-{guarantee}-{devices}-{optimizer}-{n}"));
                let said = dyne(&["train", text(&model), "--devices", devices, "--train-guarantee", guarantee, "--grain", "axis:2", "--steps", "2", "--optimizer", optimizer, "--recompute", n, "--verify-single", "-o", text(&out)]).unwrap();
                let split = plan(&out).parts.iter().map(|p| p.units.clone()).collect();
                (said.lines().find(|l| l.starts_with("sha256 of the parameters")).unwrap().to_string(), split)
            })
            .collect();
        for (a, b) in ends.iter().zip(&ends[1..]).chain([(&ends[0], &ends[2])]) {
            assert!(a.0 == b.0 || guarantee == "deterministic" && a.1 != b.1, "{guarantee}, {devices} devices, {optimizer}: {ends:?}");
        }
    }
    // there are no more segments than the operators give room for, and the plan says how many
    let many = dir.join("many");
    split(&many, &["--recompute", "100000"]).unwrap();
    assert!(notes(&many).contains("segments (100000 were asked for"), "{}", notes(&many));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn devices_too_small_to_keep_every_value_take_a_split_that_computes_them_again() {
    let dir = scratch("small");
    let model = dir.join("m.onnx");
    write_model(&model);
    let map = dir.join("small.yaml");
    let device = |id: &str| format!("  - {{id: {id}, class: cpu, memory_bytes: 52000}}\n");
    std::fs::write(&map, format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, devices: [a, b]}}\ndevices:\n{}{}", device("a"), device("b"))).unwrap();
    let split = |out: &str, more: &[&str]| dyne(&[&["partition", text(&model), "--devices", text(&map), "--task", "train", "--grain", "axis:2", "-o", text(&dir.join(out))], more].concat());
    assert_eq!(split("kept", &[]).unwrap_err().code, ErrorCode::InfeasibleMemory);
    split("again", &["--recompute", "4"]).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_option_is_refused_where_it_has_no_meaning() {
    let dir = scratch("refused");
    let model = dir.join("m.onnx");
    write_model(&model);
    let split = |more: &[&str]| dyne(&[&["partition", text(&model), "--devices", "2", "-o", text(&dir.join("out"))], more].concat()).map(|_| ()).map_err(|e| e.code);
    assert_eq!(split(&["--recompute", "4"]), Err(ErrorCode::BadInput));
    assert_eq!(split(&["--task", "train", "--recompute", "1"]), Err(ErrorCode::BadInput));
    assert_eq!(split(&["--task", "train", "--recompute", "many"]), Err(ErrorCode::BadInput));
    assert_eq!(split(&["--task", "train", "--recompute", "4", "--recovery", "rollback"]), Err(ErrorCode::ModeUnsupported));
    assert!(!dir.join("out").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The check of a directory for training makes the graph from the model and compares `graph.dcg` with it. A file that says
/// the same in another form is the same graph; one that says something else, and a model that is another one, are refused.
#[test]
fn a_directory_for_training_is_checked_against_its_model() {
    let dir = scratch("checked");
    let model = dir.join("m.onnx");
    write_model(&model);
    let out = dir.join("out");
    dyne(&["partition", text(&model), "--devices", "2", "--task", "train", "--grain", "axis:2", "-o", text(&out)]).unwrap();
    let verify = || dyne(&["verify", text(&out)]);
    let said = verify().unwrap();
    let path = out.join("graph.dcg");
    let graph = std::fs::read_to_string(&path).unwrap();
    // other white space, and a line more at the end: not the same bytes, the same graph
    for same in [graph.replace("\"src\":", "\"src\": "), format!("{graph}\n")] {
        assert_ne!(same, graph);
        std::fs::write(&path, same).unwrap();
        assert_eq!(verify().unwrap(), said);
    }
    // one unit's work is another, and a file that ends early
    let at = graph.find("\"compute\":").unwrap() + "\"compute\":".len();
    let other = format!("{}9{}", &graph[..at], &graph[at..]);
    for (wrong, code) in [(other, ErrorCode::PlanInvalid), (graph[..graph.len() / 2].to_string(), ErrorCode::BadInput)] {
        std::fs::write(&path, wrong).unwrap();
        assert_eq!(verify().unwrap_err().code, code);
        assert_eq!(dyne(&["run", text(&out)]).unwrap_err().code, code);
    }
    std::fs::write(&path, &graph).unwrap();
    // a model with one weight changed: graph.dcg is not its graph
    let kept = out.join("model").join("m.onnx");
    let mut bytes = std::fs::read(&kept).unwrap();
    let weight = (numbers(3, 36)[5] * 0.4) as f32;
    let place = bytes.windows(4).position(|w| w == weight.to_le_bytes()).expect("a weight of the model");
    bytes[place..place + 4].copy_from_slice(&(weight * 2.0).to_le_bytes());
    std::fs::write(&kept, bytes).unwrap();
    assert_eq!(verify().unwrap_err().code, ErrorCode::PlanInvalid);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `dyne train` writes the split before the first step. A step that fails leaves nothing behind, and an output that was
/// there as it was.
#[test]
fn a_training_that_fails_after_the_split_leaves_no_output() {
    let dir = scratch("fails");
    let model = dir.join("m.onnx");
    write_model(&model);
    let out = dir.join("out");
    let train = |more: &[&str]| dyne(&[&["train", text(&model), "--devices", "2", "--grain", "axis:2", "-o", text(&out)], more].concat());
    let names = |of: &Path| {
        let mut names: Vec<String> = std::fs::read_dir(of).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    };
    let missing = dir.join("no-such-folder");
    assert!(train(&["--inputs", text(&missing)]).is_err());
    assert_eq!(names(&dir), ["m.onnx"]);
    train(&[]).unwrap();
    let (files, before) = (names(&out), std::fs::read(out.join("plan.json")).unwrap());
    for name in ["graph.dcg", "plan.json", "resource.yaml", "device.yaml", "training.json", "task.json", "model.units", "model.shapes"] {
        assert!(files.iter().any(|f| f == name), "{name} is missing among {files:?}");
    }
    assert!(train(&["--steps", "2", "--inputs", text(&missing)]).is_err());
    assert_eq!((names(&dir), names(&out)), (vec!["m.onnx".to_string(), "out".to_string()], files));
    assert_eq!(std::fs::read(out.join("plan.json")).unwrap(), before);
    dyne(&["verify", text(&out)]).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
