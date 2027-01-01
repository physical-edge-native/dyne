//! Messages that get lost between devices that compute by themselves (issue #663): inference and training of a model of operators. Without a message its
//! receiver cannot go on; sent again until it arrives, it changes no bit.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

#[allow(dead_code)]
mod common;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use common::{input, int_attr, ints_attr, model_with, node, numbers, tensor, Input};
use dyne_split::commands::main;
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::apart::{sgd_step_apart, sgd_step_apart_delivering};
use dyne_split::oprun::turns::{run_apart, run_apart_delivering};
use dyne_split::train::TrainGuarantee;

/// A convolution, a rectifier, a global average and a dense layer on a batch of two.
fn model(name: &str) -> (PathBuf, PathBuf) {
    let constants = [tensor("w", &[3, 2, 3, 3], &numbers(1, 54), false), tensor("b", &[3], &numbers(2, 3), false), tensor("d", &[2, 3], &numbers(3, 6), false), tensor("e", &[2], &numbers(4, 2), false)];
    let nodes = [
        node("Conv", &["x", "w", "b"], "c", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("Relu", &["c"], "r", &[]),
        node("GlobalAveragePool", &["r"], "g", &[]),
        node("Flatten", &["g"], "f", &[]),
        node("Gemm", &["f", "d", "e"], "y", &[int_attr("transB", 1)]),
    ];
    let dir = std::env::temp_dir().join(format!("dyne-lost-messages-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.onnx");
    std::fs::write(&path, model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(2), Some(2), Some(3), Some(3)] }], &["y"], false, 20)).unwrap();
    (dir, path)
}

#[test]
fn a_lost_message_of_a_model_stops_its_receiver() {
    let (dir, path) = model("library");
    let g = OpGraph::from_onnx_file(&path, &[]).unwrap();
    let points: Vec<usize> = (0..g.points()).map(|p| p % 3).collect();
    let (x, t) = (input(&[2, 2, 3, 3], 5, false), input(&[2, 2], 6, false));
    let (x, t) = (std::slice::from_ref(&x), std::slice::from_ref(&t));
    // every message there is, as the devices count them
    let asked: Mutex<std::collections::BTreeSet<(usize, usize, u64)>> = Mutex::default();
    let all = |a: usize, b: usize, n: u64| {
        assert!(asked.lock().unwrap().insert((a, b, n)), "{a} {b} {n} twice");
        Ok(true)
    };
    let take = || std::mem::take(&mut *asked.lock().unwrap()).into_iter().collect::<Vec<_>>();
    let whole = run_apart(&g, &points, x).unwrap();
    let delivered = run_apart_delivering(&g, &points, x, Some(&all)).unwrap();
    assert!(whole.0.iter().zip(&delivered.0).all(|(a, b)| a.data.iter().zip(&b.data).all(|(a, b)| a.to_bits() == b.to_bits())) && whole.2 == delivered.2);
    let messages = take();
    assert!(messages.len() > 3);
    for lost in &messages {
        let e = run_apart_delivering(&g, &points, x, Some(&|a, b, n| Ok((a, b, n) != *lost))).unwrap_err();
        assert!(e.message.contains("did not get"), "{lost:?}: {}", e.message);
    }
    for guarantee in [TrainGuarantee::BitExact, TrainGuarantee::Deterministic] {
        let whole = sgd_step_apart(&g, &points, x, t, 0.05, guarantee).unwrap().0;
        assert!(whole.same_bits(&sgd_step_apart_delivering(&g, &points, x, t, 0.05, guarantee, Some(&all)).unwrap().0));
        let messages = take();
        // (the first, some in between and the last: forward and backward)
        for lost in messages.iter().step_by(messages.len().div_ceil(12)).chain(messages.last()) {
            let e = sgd_step_apart_delivering(&g, &points, x, t, 0.05, guarantee, Some(&|a, b, n| Ok((a, b, n) != *lost))).err().unwrap_or_else(|| panic!("{lost:?} was not missed"));
            assert!(e.message.contains("did not get"), "{lost:?}: {}", e.message);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn inference_and_training_over_losses_keep_their_bits() {
    let (dir, path) = model("command");
    let run = |a: &[&str]| main(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    let (file, stats) = (dir.join("runtime.yaml"), dir.join("stats.json"));
    for task in ["infer", "train"] {
        let out = dir.join(task);
        let more: &[&str] = if task == "train" { &["--recovery", "rollback"] } else { &[] };
        run(&[&["partition", s(&path), "--devices", "3", "--task", task, "-o", s(&out)][..], more].concat()).unwrap();
        let go = |runtime: &str| {
            std::fs::write(&file, runtime).unwrap();
            let t = run(&["run", s(&out), "--runtime", s(&file), "--steps", "6", "--stats", s(&stats), "--verify-single"])?;
            assert!(t.contains("equal to one device bit for bit: yes"), "{task}: {t}");
            let j = std::fs::read_to_string(&stats).unwrap();
            let resent: u64 = j.split("\"resent\":").skip(1).map(|x| x.split(',').next().unwrap().parse::<u64>().unwrap()).sum();
            Ok::<_, dyne_split::error::SplitError>((t.lines().filter(|l| l.contains("sha256")).map(str::to_string).collect::<Vec<_>>(), resent, j))
        };
        let calm = go("step_s: 0.1\n").unwrap();
        let lossy = go("step_s: 0.1\ndrop_rate: 0.4\nseed: 9\n").unwrap();
        assert!(calm.0 == lossy.0 && !calm.0.is_empty() && calm.1 == 0 && lossy.1 > 5, "{task}: {} sent again", lossy.1);
        // what gets lost does not go by which device was faster
        assert_eq!(go("step_s: 0.1\ndrop_rate: 0.4\nseed: 9\n").unwrap().2, lossy.2, "{task}");
        let e = go("step_s: 0.1\ndrop_rate: 1\n").unwrap_err();
        assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains("did not arrive"), "{task}: {}", e.message);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A message that is sent again takes time: the way there and back for every one that was lost, and the messages of a step are under way together.
#[test]
fn sending_again_takes_time() {
    let dir = std::env::temp_dir().join(format!("dyne-lost-messages-{}-time", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let run = |a: &[&str]| main(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    let (out, file, stats) = (dir.join("out"), dir.join("runtime.yaml"), dir.join("stats.json"));
    std::fs::write(dir.join("heat.toml"), "[problem]\nkind = \"heat\"\ngrid = [16]\nspacing = 0.2\ndt = 0.01\nsteps = 30\n[coefficients]\nalpha = 0.5\n[boundary]\nkind = \"insulated\"\n").unwrap();
    std::fs::write(dir.join("map.yaml"), "networks:\n  - {id: cable, kind: wired, latency_s: 0.004, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    run(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("map.yaml")), "--recovery", "rollback", "-o", s(&out)]).unwrap();
    let go = |runtime: &str| {
        std::fs::write(&file, runtime).unwrap();
        let t = run(&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats), "--verify-single"]).unwrap();
        assert!(t.contains("equal to one device bit for bit: yes"), "{t}");
        let j = std::fs::read_to_string(&stats).unwrap();
        let of = |key: &str| j.split(&format!("\"{key}\":")).nth(1).unwrap().split([',', '}']).next().unwrap().parse::<f64>().unwrap();
        (of("resend_wait_s"), j.contains("\"interfaces\":[]").then_some(0.0).unwrap_or_else(|| of("resent")), j)
    };
    assert_eq!(go("step_s: 0.01\n").0, 0.0);
    // every third message of the one interface is lost: two are sent in a step, so the lost one of a step is sent again once, after 2 x 4 ms
    let (wait, resent, _) = go("step_s: 0.01\ndrop_pattern: every_nth\nn: 3\n");
    assert!(resent > 20.0 && (wait - 0.008 * resent).abs() < 1e-9, "{wait} s, {resent} sent again");
    // the clock goes on by as much, in whole rounds: a device that stops at a time stops at an earlier step. The heartbeats go on meanwhile, so
    // no other is taken as lost
    let at = |losses: &str| {
        let j = go(&format!("step_s: 0.004\n{losses}events:\n  - {{at_s: 0.06, stop_device: b}}\n")).2;
        assert_eq!((j.matches("\"noticed_at_s\"").count(), j.matches("\"stopped_at_s\":null").count()), (1, 0), "{j}");
        j.split("\"noticed_at_step\":").nth(1).unwrap().split(',').next().unwrap().parse::<u64>().unwrap()
    };
    let (calm, lossy) = (at(""), at("drop_pattern: every_nth\nn: 3\n"));
    assert!(lossy < calm && lossy * 2 > calm / 2, "step {lossy} with losses, {calm} without");
    std::fs::remove_dir_all(&dir).unwrap();
}
