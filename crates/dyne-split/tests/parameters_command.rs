//! `--parameters FILE` of `dyne partition --task train` and `dyne train` (issue #561): which stored tensors of an ONNX model
//! a training step updates.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

mod common;

use common::*;
use dyne_split::commands::main;
use dyne_split::error::{ErrorCode, SplitError};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun::{sgd_step, sgd_step_split_in};
use dyne_split::plan::PartitionPlan;
use dyne_split::train::TrainGuarantee;
use std::path::{Path, PathBuf};

fn dyne(args: &[&str]) -> Result<String, SplitError> {
    main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-parameters-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn text(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Two convolutions, one with a normalisation that is folded into it, features of the places that were never learned
/// (`places`), a start value of a sum (`start`), and a dense layer.
fn network() -> Vec<u8> {
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()), false);
    let nodes = [
        node("Conv", &["x", "w0"], "c", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("BatchNormalization", &["c", "gamma", "beta", "mean", "var"], "n", &[]),
        node("Relu", &["n"], "r", &[]),
        node("Mul", &["r", "places"], "p", &[]),
        node("Add", &["p", "start"], "q", &[]),
        node("Conv", &["q", "w1", "b1"], "d", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("GlobalAveragePool", &["d"], "g", &[]),
        node("Flatten", &["g"], "f", &[]),
        node("Gemm", &["f", "w2"], "y", &[]),
    ];
    let constants = [
        w("w0", &[4, 2, 3, 3], 1),
        tensor("gamma", &[4], &numbers_in(2, 4, 0.5, 1.5), false),
        w("beta", &[4], 3),
        w("mean", &[4], 4),
        tensor("var", &[4], &numbers_in(5, 4, 0.5, 1.5), false),
        w("places", &[1, 4, 6, 6], 6),
        tensor("start", &[1], &[0.0], false),
        w("w1", &[3, 4, 3, 3], 7),
        w("b1", &[3], 8),
        w("w2", &[3, 2], 9),
        int_tensor("unread", &[2], &[1, 2]),
    ];
    model(&nodes, &constants, &[2, 2, 6, 6], false)
}

const LEARNED: [&str; 6] = ["w0", "gamma", "beta", "w1", "b1", "w2"];

fn names(of: &[&str]) -> Vec<String> {
    of.iter().map(|n| n.to_string()).collect()
}

fn chosen(of: &[&str]) -> Result<OpGraph, SplitError> {
    let mut g = OpGraph::from_onnx(&network(), &[]).unwrap();
    g.train_only(&names(of)).map(|()| g)
}

#[test]
fn only_the_named_tensors_are_updated_with_the_bits_they_had() {
    let all = OpGraph::from_onnx(&network(), &[]).unwrap();
    let of = |g: &OpGraph| g.params.iter().map(|&v| g.values[v].name.clone()).collect::<Vec<_>>();
    assert_eq!(of(&all), ["w0", "places", "start", "w1", "b1", "w2", "c.folded_bias"]);
    let g = chosen(&LEARNED).unwrap();
    // the bias of the folded normalisation follows its own; its scale is in the weights
    assert_eq!(of(&g), ["w0", "w1", "b1", "w2", "c.folded_bias"]);
    assert_eq!(of(&chosen(&["w0", "gamma", "w2"]).unwrap()), ["w0", "w2"]);
    let (x, t) = (input(&[2, 2, 6, 6], 20, false), input(&[2, 2], 21, false));
    let (one, whole) = (sgd_step(&g, &[x.clone()], &[t.clone()], 0.05).unwrap(), sgd_step(&all, &[x.clone()], &[t.clone()], 0.05).unwrap());
    for (k, name) in of(&g).iter().enumerate() {
        let j = of(&all).iter().position(|n| n == name).unwrap();
        assert!(same_bits(&one.gradients[k..k + 1], &whole.gradients[j..j + 1]) && same_bits(&one.updated[k..k + 1], &whole.updated[j..j + 1]), "{name}");
    }
    // the others keep their numbers, and split the step is the same, with fewer bytes than if all were trained
    let after = one.apply(&g);
    for name in ["places", "start"] {
        let v = g.values.iter().position(|v| v.name == name).unwrap();
        assert_eq!(after.values[v], g.values[v]);
    }
    let mut fewer = 0;
    for devices in assignments(g.points()) {
        let run = |g: &OpGraph, guarantee| sgd_step_split_in(g, &devices, &[x.clone()], &[t.clone()], 0.05, 0, guarantee).unwrap();
        let exact = run(&g, TrainGuarantee::BitExact);
        assert!(exact.step.same_bits(&one));
        assert!(run(&g, TrainGuarantee::Deterministic).step.same_bits(&run(&g, TrainGuarantee::Deterministic).step));
        let sent = |s: &dyne_split::oprun::SplitStep| s.backward_bytes.iter().chain(&s.update_bytes).sum::<u64>();
        assert!(sent(&exact) <= sent(&run(&all, TrainGuarantee::BitExact)));
        fewer += u32::from(sent(&exact) < sent(&run(&all, TrainGuarantee::BitExact)));
    }
    assert!(fewer > 0);
}

#[test]
fn a_name_that_cannot_be_trained_is_an_error() {
    for (list, says) in [(&["w0", "w9"][..], "\"w9\""), (&["w0", "w0"], "twice"), (&["unread", "w0"], "whole numbers"), (&["gamma"], "none of the names"), (&["mean", "var"], "none of the names")] {
        let e = chosen(list).unwrap_err();
        assert!(e.code == ErrorCode::BadInput && e.message.contains(says), "{list:?}: {e:?}");
    }
}

#[test]
fn the_list_goes_with_the_plan() {
    let dir = scratch("plan");
    let (model, list) = (dir.join("m.onnx"), dir.join("parameters.txt"));
    std::fs::write(&model, network()).unwrap();
    std::fs::write(&list, format!("# learned\n\n{}\n", LEARNED.join("\n"))).unwrap();
    let make = |command: &str, name: &str, more: &[&str]| -> PathBuf {
        let out = dir.join(name);
        dyne(&[&[command, text(&model), "--devices", "3", "--grain", "axis:2", "-o", text(&out)], more].concat()).unwrap();
        out
    };
    let notes = |out: &Path| std::fs::read_to_string(out.join("plan.json")).unwrap();
    let memory = |out: &Path| PartitionPlan::from_json(&notes(out)).unwrap().parts.iter().map(|p| p.memory_bytes).sum::<u64>();
    let all = make("partition", "all", &["--task", "train"]);
    assert!(notes(&all).contains("updates every stored tensor of floating-point numbers that the model reads, 7 with 338 numbers"), "{}", notes(&all).split("a training step updates").nth(1).unwrap_or("no note"));
    assert!(!all.join("model.parameters").exists());
    let some = make("partition", "some", &["--task", "train", "--parameters", text(&list)]);
    let said = notes(&some);
    assert!(said.contains("updates the 5 stored tensors with 193 numbers that the list of parameters names; 2 other stored tensors with 145 numbers stay as they are; 2 names of the list"), "{}", said.split("a training step updates").nth(1).unwrap_or(&said));
    assert!(memory(&some) < memory(&all), "{} and {}", memory(&some), memory(&all));
    assert_eq!(std::fs::read_to_string(some.join("model.parameters")).unwrap(), format!("{}\n", LEARNED.join("\n")));
    // the same parameters as training by the list on one device, and other ones than training everything
    let end = |t: &str| t.lines().find_map(|l| l.strip_prefix("sha256 of the parameters after the last step ")).unwrap().to_string();
    let trained = |name: &str, devices: &str, more: &[&str]| end(&dyne(&[&["train", text(&model), "--devices", devices, "--grain", "axis:2", "--steps", "2", "--verify-single", "-o", text(&dir.join(name))], more].concat()).unwrap());
    let by_list = trained("t1", "1", &["--parameters", text(&list)]);
    assert_eq!(by_list, trained("t3", "3", &["--parameters", text(&list)]));
    assert_ne!(by_list, trained("t0", "1", &[]));
    // the directories have the list themselves, prepared for the loss of a device or not
    let healing = make("partition", "healing", &["--task", "train", "--recovery", "rollback", "--parameters", text(&list)]);
    std::fs::remove_file(&list).unwrap();
    for out in [&some, &dir.join("t3"), &healing] {
        dyne(&["verify", text(out)]).unwrap();
        let run = dyne(&["run", text(out), "--steps", "2", "--verify-single"]).unwrap();
        assert!(run.contains(&by_list), "{run}");
    }
    // where it has no meaning, or is empty
    std::fs::write(&list, "# nothing\n").unwrap();
    let fails = |args: &[&str], says: &str| {
        let e = dyne(&[args, &["--devices", "2", "-o", text(&dir.join("no"))]].concat()).unwrap_err();
        assert!(e.code == ErrorCode::BadInput && format!("{} {:?}", e.message, e.details).contains(says), "{e:?}");
    };
    fails(&["partition", text(&model), "--parameters", text(&list)], "--task train");
    fails(&["partition", text(&model), "--task", "train", "--parameters", text(&list)], "names no parameter");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--weights-on-disk` of `dyne train` and `dyne run`: the same parameters, a file beside the output directory while it
/// runs, and nothing of it afterwards.
#[test]
fn parameters_are_kept_on_disk_when_asked() {
    let dir = scratch("disk");
    let model = dir.join("m.onnx");
    std::fs::write(&model, network()).unwrap();
    let end = |t: &str| t.lines().find_map(|l| l.strip_prefix("sha256 of the parameters after the last step ")).unwrap().to_string();
    let train = |name: &str, more: &[&str]| dyne(&[&["train", text(&model), "--devices", "3", "--grain", "axis:2", "--steps", "2", "--optimizer", "adam", "--verify-single", "-o", text(&dir.join(name))], more].concat()).unwrap();
    let (memory, disk) = (train("memory", &[]), train("disk", &["--weights-on-disk"]));
    assert_eq!(end(&memory), end(&disk));
    // three times the 338 numbers: Adam keeps two for each
    assert!(disk.contains("the parameters were kept on disk while the steps ran: 4056 bytes a file"), "{disk}");
    // how a run held its parameters is not the split's: the two directories are the same, and either can be run either way
    for file in ["plan.json", "task.json", "training.json"] {
        assert_eq!(std::fs::read(dir.join("memory").join(file)).unwrap(), std::fs::read(dir.join("disk").join(file)).unwrap(), "{file}");
    }
    let run = dyne(&["run", text(&dir.join("memory")), "--steps", "2", "--weights-on-disk"]).unwrap();
    assert!(run.contains(&end(&memory)) && run.contains("kept on disk"), "{run}");
    let mut left: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    left.sort();
    assert_eq!(left, ["disk", "m.onnx", "memory"]);
    // not for inference, nor for a run with events
    let plain = dir.join("plain");
    dyne(&["partition", text(&model), "--devices", "2", "--grain", "axis:2", "-o", text(&plain)]).unwrap();
    for args in [&["run", text(&plain), "--weights-on-disk"][..], &["partition", text(&model), "--devices", "2", "--task", "train", "--weights-on-disk", "-o", text(&dir.join("no"))]] {
        assert_eq!(dyne(args).unwrap_err().code, ErrorCode::BadInput);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
