//! A model with an operator Dyne does not implement, through `dyne partition` and `dyne run` (issue #561): a dense
//! layer, an `LSTM` whose outputs' shapes the file does not declare, and a dense layer.
//!
//! The model is built in the test. The run needs the feature `onnxruntime` and a Python with the packages onnx
//! and onnxruntime (scripts/ci-check.sh, step 94); without the feature the refusal is tested.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::commands::{self, Input, PartitionSettings, RunSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::ErrorCode;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-fallback-command-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `x` is 4 steps of 1 sample of 3 numbers; the last state of 5 numbers goes into the last layer.
fn write_model(path: &Path) {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let nodes = [
        node("MatMul", &["x", "a"], "d", &[]),
        node("Tanh", &["d"], "t", &[]),
        node("LSTM", &["t", "w", "r"], "all", &[int_attr("hidden_size", 5)]),
        node("MatMul", &["all", "c"], "y", &[]),
    ];
    let constants = [w("a", &[3, 6], 1), w("w", &[1, 20, 6], 2), w("r", &[1, 20, 5], 3), w("c", &[5, 2], 4)];
    std::fs::write(path, model(&nodes, &constants, &[4, 1, 3], false)).unwrap();
}

/// Two nodes for the runtime that make one part with two outputs: `Sinh`, and `Cosh` of its result, both read.
fn write_model_with_two_outputs(path: &Path) {
    let c = tensor("c", &[6, 2], &numbers(4, 12), false);
    let nodes = [
        node("Relu", &["x"], "r", &[]),
        node("Sinh", &["r"], "s", &[]),
        node("Cosh", &["s"], "k", &[]),
        node("Add", &["s", "k"], "sum", &[]),
        node("MatMul", &["sum", "c"], "y", &[]),
    ];
    std::fs::write(path, model(&nodes, &[c], &[1, 4, 6], false)).unwrap();
}

fn split(dir: &Path, devices: &DeviceMapInput, settings: &PartitionSettings) -> Result<PathBuf, dyne_split::error::SplitError> {
    let path = dir.join("model.onnx");
    write_model(&path);
    let input: Input = settings.read_input_on(&path, Some(devices))?;
    let part = commands::partition(&input, devices, settings)?;
    let out = dir.join("out");
    commands::write_output(&out, &input, devices, &part)?;
    Ok(out)
}

#[test]
fn the_command_splits_a_model_with_a_part_for_onnx_runtime() {
    let dir = scratch("split");
    let out = split(&dir, &DeviceMapInput::from_nodes(2).unwrap(), &PartitionSettings::default()).unwrap();
    commands::verify(&out).unwrap();
    let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan.fallback_blocks.len(), 1);
    assert_eq!((plan.fallback_blocks[0].operators.join(" "), plan.fallback_blocks[0].nodes.clone()), ("LSTM".to_string(), vec![2]));
    assert_eq!(plan.guarantees.equivalence, "tolerance");
    let warnings: Vec<String> = commands::plan_warnings(&plan).iter().map(|w| w.to_json()).collect();
    assert_eq!(warnings.iter().filter(|w| w.contains("W_FALLBACK")).count(), 1, "{warnings:?}");
    // a plan that does not say so, or says it of another number of nodes, is refused
    let file = out.join("plan.json");
    let good = std::fs::read_to_string(&file).unwrap();
    for bad in [good.replace("\"W_FALLBACK\"", "\"REQ-OPC-3\""), good.replace("{\"name\":\"nodes\",\"value\":\"1\"}", "{\"name\":\"nodes\",\"value\":\"2\"}")] {
        assert_ne!(good, bad);
        std::fs::write(&file, bad).unwrap();
        assert!(commands::verify(&out).unwrap_err().message.contains("W_FALLBACK"));
    }
    std::fs::write(&file, good).unwrap();
    // the block's unit: 220 weights, used in each of the 4 steps, and the output of 4 steps, 1 direction, 1 sample, 5
    // numbers, in 4 bytes each
    let graph = dyne_split::dcg::read_file(&out.join("graph.dcg")).unwrap();
    let unit = graph.unit(plan.fallback_blocks[0].unit);
    assert_eq!((unit.memory, unit.compute, unit.requires.as_deref()), (4 * (220 + 20), 4 * 2 * 220 + 20, Some("onnxruntime")));

    let run = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() });
    if cfg!(feature = "onnxruntime") {
        let run = run.unwrap();
        assert_eq!(run.equal_to_single, Some(true));
        assert!(run.text.contains("within 1/10000") && run.values.len() == 8, "{}", run.text);
        // the report and the statistics name what ran the part, with its version
        assert!(run.text.contains("were run by onnx ") && run.text.contains(" onnxruntime 1.29.0\n"), "{}", run.text);
        assert!(run.stats_json().contains("\"fallback_runtime\":\"onnx "), "{}", run.stats_json());
    } else {
        let e = run.map(|_| ()).unwrap_err();
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        assert!(e.to_json().contains("built without ONNX Runtime"), "{}", e.to_json());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_part_for_onnx_runtime_is_one_unit_at_every_grain() {
    let dir = scratch("grain");
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let mut results = Vec::new();
    for (k, grain) in ["element", "axis:1", "axis:2"].into_iter().enumerate() {
        let settings = PartitionSettings { grain: dyne_split::opgrain::GrainSetting::parse(grain).unwrap(), ..PartitionSettings::default() };
        let path = dir.join("model.onnx");
        write_model_with_two_outputs(&path);
        let input = settings.read_input_on(&path, Some(&devices)).unwrap();
        let part = commands::partition(&input, &devices, &settings).unwrap();
        assert_eq!(part.plan.fallback_blocks.len(), 1, "{grain}");
        assert_eq!((part.plan.fallback_blocks[0].operators.join(" "), part.plan.fallback_blocks[0].nodes.len()), ("Cosh Sinh".to_string(), 2));
        let out = dir.join(format!("out{k}"));
        commands::write_output(&out, &input, &devices, &part).unwrap();
        commands::verify(&out).unwrap();
        // the units file names one unit for the 2 x 24 points of the part's two outputs
        let units = std::fs::read_to_string(out.join("model.units")).unwrap();
        assert!(units.lines().any(|l| l == format!("{} 48", part.plan.fallback_blocks[0].unit)), "{grain}: {units}");
        let run = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() });
        if cfg!(feature = "onnxruntime") {
            let run = run.unwrap();
            assert_eq!(run.equal_to_single, Some(true), "{grain}");
            results.push(run.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        } else {
            assert_eq!(run.map(|_| ()).unwrap_err().code, ErrorCode::UnsupportedOp);
        }
    }
    assert!(results.windows(2).all(|w| w[0] == w[1]));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn forbid_and_training_still_stop_with_the_operator() {
    let dir = scratch("stop");
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    for settings in [PartitionSettings { fallback: "forbid".to_string(), ..PartitionSettings::default() }, PartitionSettings { task: "train".to_string(), ..PartitionSettings::default() }] {
        let e = split(&dir, &devices, &settings).unwrap_err();
        assert_eq!(e.code, ErrorCode::UnsupportedOp);
        assert!(e.to_json().contains("LSTM") && !dir.join("out").exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
