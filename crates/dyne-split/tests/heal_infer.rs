//! The loss of a device while a model answers one input after the other (issue #561): `dyne run out/ --runtime …` on a
//! directory with a network or an ONNX model. Every answer has the bits of one device, and no answer is computed twice.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn dyne(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap()
}

fn ok(args: &[&str]) -> String {
    let o = dyne(args);
    assert!(o.status.success(), "dyne {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8_lossy(&o.stdout).replace('\r', "")
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-heal-infer-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("device.yaml"), "networks:\n  - {id: cable, kind: wired, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n").unwrap();
    std::fs::write(dir.join("calm.yaml"), "version: 1\n").unwrap();
    std::fs::write(dir.join("loss.yaml"), "step_s: 0.1\nevents:\n  - {step: 4, stop_device: b}\n  - {at_s: 1.3, start_device: b}\n").unwrap();
    dir
}

/// What the split of a network says about a loss: there is no state to save, whatever was asked for, and a realtime plan
/// has no run that goes on.
#[test]
fn the_split_of_a_network_says_what_a_loss_means() {
    let dir = scratch("said");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");
    let split = |more: &[&str]| ok(&[&["partition", model, "--devices", s(&dir.join("device.yaml")), "-o", s(&dir.join("out"))][..], more].concat());
    for more in [&[][..], &["--recovery", "rollback"][..]] {
        let said = split(more);
        assert!(said.contains("one inference leaves no state to save") && !said.contains("--recovery") && !said.contains("cannot go on"), "{more:?}: {said}");
    }
    let said = split(&["--mode", "realtime", "--set", "latency_factor=1"]);
    let run = dyne(&["run", s(&dir.join("out")), "--runtime", s(&dir.join("loss.yaml"))]);
    assert!(said.contains("note: `dyne run --runtime` cannot go on") && String::from_utf8_lossy(&run.stderr).contains("E_MODE_UNSUPPORTED"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Answers with and without a loss, in directories made with and without a self-healing option.
fn a_loss_changes_no_answer(dir: &Path, model: &str, name: &str, options: &[&str]) {
    let out = dir.join(name);
    ok(&[&["partition", model, "--devices", s(&dir.join("device.yaml")), "--recovery", "rollback", "-o", s(&out)][..], options].concat());
    let stats = dir.join("stats.json");
    let run = |runtime: &str| {
        let t = ok(&["run", s(&out), "--runtime", s(&dir.join(runtime)), "--steps", "12", "--input-seed", "7", "--stats", s(&stats), "--verify-single"]);
        assert!(t.contains("equal to one device bit for bit: yes") && t.contains("12 steps computed"), "{name}: {t}");
        let answers: Vec<String> = t.lines().filter(|l| l.starts_with("inference ")).map(str::to_string).collect();
        assert_eq!(answers.len(), 12);
        (answers, std::fs::read_to_string(&stats).unwrap())
    };
    let (calm, calm_stats) = run("calm.yaml");
    let (lost, lost_stats) = run("loss.yaml");
    assert_eq!(calm, lost, "{name}");
    // every input is another one
    assert_ne!(calm[0].split("outputs ").nth(1), calm[1].split("outputs ").nth(1), "{name}");
    assert!(lost_stats.contains("\"to\":\"fallback\"") && lost_stats.contains("\"cause\":\"device_returned\"") && lost_stats.contains("\"rollbacks\":[]"), "{name}: {lost_stats}");
    // the traffic is the plan's when nothing happened, and another one when a plan of two parts ran for a while
    let planned = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap().traffic.to_json();
    assert!(calm_stats.contains(&format!("\"traffic\":{planned}")), "{name}: {planned} in {calm_stats}");
    assert!(!lost_stats.contains(&format!("\"traffic\":{planned}")), "{name}");
}

#[test]
fn a_dense_network_answers_through_the_loss_of_a_device() {
    let dir = scratch("dense");
    let weights = numbers(9, 8 * 7 + 4 * 9);
    let mut b = b"DYNM".to_vec();
    b.extend(1u16.to_le_bytes());
    b.extend(0u16.to_le_bytes());
    for v in [6u32, 2, weights.len() as u32, 0, 1, 6, 8, mlp_core::ACT_TANH, 1, 8, 4, mlp_core::ACT_NONE] {
        b.extend(v.to_le_bytes());
    }
    b.extend(weights.iter().flat_map(|w| w.to_le_bytes()));
    let file = dir.join("net.dynm");
    std::fs::write(&file, b).unwrap();
    a_loss_changes_no_answer(&dir, s(&file), "out", &[]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_onnx_chain_read_in_a_stream_answers_through_the_loss_of_a_device() {
    let dir = scratch("chain");
    let constants = [tensor("w1", &[9, 6], &numbers(1, 54), false), tensor("b1", &[9], &numbers(2, 9), false), tensor("w2", &[5, 9], &numbers(3, 45), false), tensor("b2", &[5], &numbers(4, 5), false)];
    let nodes = [node("Gemm", &["x", "w1", "b1"], "h", &[int_attr("transB", 1)]), node("Relu", &["h"], "r", &[]), node("Gemm", &["r", "w2", "b2"], "y", &[int_attr("transB", 1)])];
    let file = dir.join("net.onnx");
    std::fs::write(&file, model(&nodes, &constants, &[1, 6], false)).unwrap();
    a_loss_changes_no_answer(&dir, s(&file), "out", &[]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_model_of_operators_answers_through_the_loss_of_a_device() {
    let dir = scratch("operators");
    let constants = [tensor("k", &[2, 1, 3, 3], &numbers(1, 18), false), tensor("w", &[2, 2], &numbers(3, 4), false)];
    let nodes = [
        node("Conv", &["x", "k"], "c", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("Relu", &["c"], "r", &[]),
        node("GlobalAveragePool", &["r"], "p", &[]),
        node("Flatten", &["p"], "f", &[]),
        node("MatMul", &["f", "w"], "y", &[]),
    ];
    let file = dir.join("net.onnx");
    std::fs::write(&file, model(&nodes, &constants, &[1, 1, 6, 5], false)).unwrap();
    a_loss_changes_no_answer(&dir, s(&file), "rows", &["--grain", "axis:2"]);
    // what does not apply is refused by name
    let refused = |more: &[&str], named: &str| {
        let o = dyne(&[&["run", s(&dir.join("rows")), "--runtime", s(&dir.join("calm.yaml"))][..], more].concat());
        assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains(named), "{more:?}: {}", String::from_utf8_lossy(&o.stderr));
    };
    refused(&["--rate", "1/10"], "--rate");
    refused(&["--steps", "0"], "--steps");
    refused(&["--record", s(&dir.join("rec"))], "--record");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A directory that holds a model without a run under self-healing is refused, never run as a graph whose units only
/// count their steps.
#[test]
fn a_model_without_such_a_run_is_refused_and_not_counted() {
    let dir = scratch("refused");
    std::fs::write(
        dir.join("arm.xml"),
        "<mujoco><worldbody><body name=\"base\"><geom type=\"sphere\" size=\"0.1\"/><body name=\"upper\"><joint name=\"shoulder\" type=\"hinge\"/><geom type=\"sphere\" size=\"0.1\"/><body name=\"lower\"><joint name=\"elbow\" type=\"hinge\"/><geom type=\"sphere\" size=\"0.1\"/></body></body></body></worldbody></mujoco>",
    )
    .unwrap();
    let map = dir.join("device.yaml");
    let refused = |out: &Path, named: &str| {
        let o = dyne(&["run", s(out), "--runtime", s(&dir.join("calm.yaml")), "--steps", "3", "--skip-verify"]);
        let e = String::from_utf8_lossy(&o.stderr).to_string();
        assert!(o.status.code() == Some(1) && e.contains("E_MODE_UNSUPPORTED") && e.contains(named), "{named}: {e}{}", String::from_utf8_lossy(&o.stdout));
    };
    let body = dir.join("body");
    ok(&["partition", s(&dir.join("arm.xml")), "--devices", s(&map), "--set", "parts=auto", "-o", s(&body)]);
    refused(&body, "a joint tree");
    // a converted model is known by a file of its own; the graph beside it alone would be run by counting. One that
    // kept its weights needs its model
    std::fs::write(dir.join("p.toml"), "[problem]\nkind = \"heat\"\ngrid = [8]\nspacing = 0.05\ndt = 0.001\nsteps = 5\n\n[coefficients]\nalpha = 0.5\n").unwrap();
    ok(&["analyze", s(&dir.join("p.toml")), "-o", s(&dir.join("graph.dcg"))]);
    let graph = dir.join("graph");
    ok(&["partition", s(&dir.join("graph.dcg")), "--devices", s(&map), "-o", s(&graph)]);
    ok(&["run", s(&graph), "--runtime", s(&dir.join("calm.yaml")), "--steps", "3"]);
    std::fs::write(graph.join("inherit.json"), "{}\n").unwrap();
    let o = dyne(&["run", s(&graph), "--runtime", s(&dir.join("calm.yaml")), "--steps", "3", "--skip-verify"]);
    assert!(!o.status.success() && o.stdout.is_empty(), "{}", String::from_utf8_lossy(&o.stdout));
    std::fs::remove_file(graph.join("inherit.json")).unwrap();
    std::fs::write(graph.join("layout.json"), "{}\n").unwrap();
    assert!(!dyne(&["run", s(&graph), "--runtime", s(&dir.join("calm.yaml")), "--steps", "3", "--skip-verify"]).status.success());
    std::fs::remove_dir_all(&dir).unwrap();
}
