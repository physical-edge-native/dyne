//! The loss of a device during training (issue #561): `dyne run out/ --runtime …` on a directory of the task `train`.
//! Going back to a save gives the parameters of a run in which nothing was lost, bit for bit.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MAP: &str = "networks:\n  - {id: cable, kind: wired, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n";

/// A network of 6 inputs, 8 rows with tanh and 4 rows as a `.dynm` file in `dir`.
fn dense(dir: &Path) -> String {
    let weights = numbers(9, 8 * 7 + 4 * 9);
    let mut b = b"DYNM".to_vec();
    b.extend(1u16.to_le_bytes());
    b.extend(0u16.to_le_bytes());
    for v in [6u32, 2, weights.len() as u32, 0, 1, 6, 8, mlp_core::ACT_TANH, 1, 8, 4, mlp_core::ACT_NONE] {
        b.extend(v.to_le_bytes());
    }
    b.extend(weights.iter().flat_map(|w| w.to_le_bytes()));
    let path = dir.join("net.dynm");
    std::fs::write(&path, b).unwrap();
    s(&path).to_string()
}

fn dyne(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap()
}

fn ok(args: &[&str]) -> String {
    let o = dyne(args);
    assert!(o.status.success(), "dyne {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).replace('\r', "")
}

fn fails(args: &[&str], code: &str, named: &str) {
    let o = dyne(args);
    let e = String::from_utf8_lossy(&o.stderr).to_string();
    assert!(!o.status.success() && e.contains(code) && e.contains(named), "dyne {args:?}: {e}");
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-heal-train-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    std::fs::write(dir.join("calm.yaml"), "version: 1\n").unwrap();
    // step 7 of 14, saves every 3 steps, 0.1 s a step: noticed four steps later; the device is back before the end
    std::fs::write(dir.join("loss.yaml"), "step_s: 0.1\nevents:\n  - {step: 7, stop_device: b}\n  - {at_s: 1.6, start_device: b}\n").unwrap();
    dir
}

fn parameters(t: &str) -> String {
    t.split("sha256 of the parameters after the last step ").nth(1).unwrap()[..64].to_string()
}

/// Splits `model` with `options`, trains with and without a loss, and compares.
fn a_loss_changes_nothing(dir: &Path, model: &str, name: &str, options: &[&str]) {
    let out = dir.join(name);
    ok(&[&["partition", model, "--devices", s(&dir.join("device.yaml")), "--task", "train", "--recovery", "rollback", "--checkpoint-interval", "3", "-o", s(&out)][..], options].concat());
    ok(&["verify", s(&out)]);
    let stats = dir.join("stats.json");
    let steps = ["--steps", "14", "--rate", "1/50", "--input-seed", "5"];
    let run = |runtime: &str| {
        let t = ok(&[&["run", s(&out), "--runtime", s(&dir.join(runtime)), "--stats", s(&stats), "--verify-single"][..], &steps].concat());
        assert!(t.contains("equal to one device bit for bit: yes"), "{name}: {t}");
        (t, std::fs::read_to_string(&stats).unwrap())
    };
    // every step was compared, and none differed
    let none = "{\"loss_relative\":0.0,\"parameters_relative_l2\":0.0}";
    let figures = |t: &str| (t.contains(&format!("\"difference\":{none}")), t.contains(&format!("\"largest_difference\":{none}")));
    let plain = ok(&[&["run", s(&out)][..], &steps].concat());
    let (calm, calm_stats) = run("calm.yaml");
    let (lost, lost_stats) = run("loss.yaml");
    assert_eq!((parameters(&calm), parameters(&lost)), (parameters(&plain), parameters(&plain)), "{name}");
    for t in [&calm_stats, &lost_stats] {
        assert_eq!(figures(t), (true, true), "{name}: {t}");
    }
    // the same losses, too: the steps that were run again are listed once
    let losses = |t: &str| t.lines().filter(|l| l.contains("loss before the step")).map(str::to_string).collect::<Vec<_>>();
    assert_eq!(losses(&lost), losses(&plain), "{name}");
    assert_eq!(losses(&lost).len(), 14);
    assert!(calm_stats.contains("\"switches\":[]") && calm_stats.contains("\"steps_computed\":14"), "{calm_stats}");
    assert!(lost_stats.contains("\"to\":\"fallback\"") && lost_stats.contains("\"to_step\":6}") && lost_stats.contains("\"cause\":\"device_returned\""), "{name}: {lost_stats}");
    assert!(lost_stats.contains("\"steps_computed\":16"), "{name}: {lost_stats}");
    // what was sent: the plan's figure when nothing happened
    let planned = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap().traffic.to_json();
    assert!(calm_stats.contains(&format!("\"traffic\":{planned}")), "{name}: {planned} in {calm_stats}");
    assert!(!lost_stats.contains(&format!("\"traffic\":{planned}")), "{name}");
}

#[test]
fn a_dense_network_is_trained_through_the_loss_of_a_device() {
    let dir = scratch("dense");
    let net = dense(&dir);
    for optimizer in ["sgd", "momentum", "adam"] {
        a_loss_changes_nothing(&dir, &net, optimizer, &["--optimizer", optimizer, "--batch", "2"]);
    }
    // the weaker guarantee: how far the run was from one device is measured without being asked for
    let (out, stats) = (dir.join("weaker"), dir.join("weaker.json"));
    ok(&["partition", &net, "--devices", s(&dir.join("device.yaml")), "--task", "train", "--train-guarantee", "deterministic", "--recovery", "rollback", "--checkpoint-interval", "3", "-o", s(&out)]);
    let t = ok(&["run", s(&out), "--steps", "14", "--runtime", s(&dir.join("loss.yaml")), "--stats", s(&stats)]);
    let j = std::fs::read_to_string(&stats).unwrap();
    let figures = |key: &str| -> Vec<f64> { j.split(&format!("\"{key}\":{{")).nth(1).unwrap().split('}').next().unwrap().split(',').map(|x| x.split(':').nth(1).unwrap().parse().unwrap()).collect() };
    assert!(figures("difference").iter().zip(&figures("largest_difference")).all(|(a, b)| a <= b && *b < 1e-12), "{j}");
    assert!(t.contains("largest difference from one device: loss ") && j.contains("\"verified\":null"), "{t}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_model_of_operators_is_trained_through_the_loss_of_a_device() {
    let dir = scratch("operators");
    // a convolution, whose weights all parts share, and a dense layer
    let constants = [tensor("k", &[2, 1, 3, 3], &numbers(1, 18), false), tensor("b", &[2], &numbers(2, 2), false), tensor("w", &[2, 2], &numbers(3, 4), false)];
    let nodes = [
        node("Conv", &["x", "k", "b"], "c", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("Relu", &["c"], "r", &[]),
        node("GlobalAveragePool", &["r"], "p", &[]),
        node("Flatten", &["p"], "f", &[]),
        node("MatMul", &["f", "w"], "y", &[]),
    ];
    let file = dir.join("net.onnx");
    std::fs::write(&file, model(&nodes, &constants, &[1, 1, 6, 5], false)).unwrap();
    a_loss_changes_nothing(&dir, s(&file), "adam", &["--grain", "axis:2", "--optimizer", "adam"]);
    a_loss_changes_nothing(&dir, s(&file), "columns", &["--grain", "axis:3"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn what_training_cannot_do_under_events_is_refused_by_name() {
    let dir = scratch("refused");
    let map = dir.join("device.yaml");
    let out = dir.join("out");
    let net = dense(&dir);
    let split = ["partition", &net, "--devices", s(&map), "--task", "train", "-o"];
    fails(&[&split[..], &[s(&dir.join("none")), "--recovery", "reconstruct"]].concat(), "E_MODE_UNSUPPORTED", "made up");
    ok(&[&split[..], &[s(&out), "--recovery", "none"]].concat());
    let runtime = dir.join("runtime.yaml");
    let refused = |yaml: &str, more: &[&str], named: &str| {
        std::fs::write(&runtime, yaml).unwrap();
        fails(&[&["run", s(&out), "--runtime", s(&runtime)][..], more].concat(), "E_", named);
    };
    refused("inputs:\n  - {unit: 0, add: 1}\n", &[], "inputs");
    refused("events:\n  - {step: 1, flip_bit: 0, unit: 1}\n", &[], "flip_bit");
    refused("events:\n  - {step: 1, stop_device: nobody}\n", &[], "nobody");
    refused("version: 1\n", &["--record", s(&dir.join("rec"))], "--record");
    refused("version: 1\n", &["--steps", "0"], "--steps");
    // without saves the steps start again, and end at the same parameters
    let again = ok(&["run", s(&out), "--steps", "14", "--runtime", s(&dir.join("loss.yaml")), "--verify-single"]);
    assert!(again.contains("bit for bit: yes") && again.contains("22 steps computed"), "{again}");
    // the options of training are refused for another directory
    std::fs::write(dir.join("p.toml"), "[problem]\nkind = \"heat\"\ngrid = [8]\nspacing = 0.05\ndt = 0.001\nsteps = 5\n\n[coefficients]\nalpha = 0.5\n").unwrap();
    let heat = dir.join("heat");
    ok(&["partition", s(&dir.join("p.toml")), "--devices", s(&map), "-o", s(&heat)]);
    fails(&["run", s(&heat), "--runtime", s(&dir.join("calm.yaml")), "--rate", "1/10"], "E_BAD_INPUT", "--rate");
    std::fs::remove_dir_all(&dir).unwrap();
}
