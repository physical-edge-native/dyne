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

/// Training the last layer needs no backward pass through what comes before it: neither the step nor the graph has work,
/// error terms or messages for it, and the step has the bits it had.
#[test]
fn what_no_trained_tensor_has_a_part_in_costs_nothing() {
    use dyne_split::coupling::Rational;
    use dyne_split::opcoupling::{Grain, Options};
    use dyne_split::optrain::{training_coupling, training_memory};
    use dyne_split::train::Optimizer;
    let all = OpGraph::from_onnx(&network(), &[]).unwrap();
    let (x, t) = (input(&[2, 2, 6, 6], 20, false), input(&[2, 2], 21, false));
    let whole = sgd_step(&all, &[x.clone()], &[t.clone()], 0.05).unwrap();
    let mut last: Option<(u64, u64)> = None;
    // from the last layer to everything
    for (list, graded) in [(&["w2"][..], 1), (&["w1", "w2"], 3), (&["places", "w2"], 5), (&["beta", "w2"], 7), (&["w0", "w2"], 7)] {
        let g = chosen(list).unwrap();
        assert_eq!(g.nodes.iter().filter(|n| g.graded()[n.out]).count(), graded, "{list:?}");
        let step = sgd_step(&g, &[x.clone()], &[t.clone()], 0.05).unwrap();
        for (k, &v) in g.params.iter().enumerate() {
            let j = all.params.iter().position(|&w| w == v).unwrap();
            assert!(same_bits(&step.updated[k..k + 1], &whole.updated[j..j + 1]), "{list:?}");
        }
        for grain in [Grain::Element, Grain::Along { axis: 2 }] {
            for guarantee in [TrainGuarantee::BitExact, TrainGuarantee::Deterministic] {
                let c = training_coupling(&g, &Options { grain, guarantee, ..Options::new(Rational::ONE) }, Optimizer::Sgd).unwrap();
                for parts in [2usize, 3] {
                    let part: Vec<usize> = (0..c.graph.len()).map(|u| u * 7 % parts).collect();
                    let run = sgd_step_split_in(&g, &c.device_of_point(&part).unwrap(), &[x.clone()], &[t.clone()], 0.05, 0, guarantee).unwrap();
                    let counted = dyne_split::train_traffic::bytes_between(&c.graph, &part, parts);
                    let sent: Vec<u64> = (0..parts * parts).map(|k| run.forward_bytes[k] + run.backward_bytes[k] + run.update_bytes[k]).collect();
                    assert_eq!(counted, sent, "{list:?}, {grain:?}, {guarantee:?}, {parts} parts");
                }
                if grain == Grain::Element && guarantee == TrainGuarantee::BitExact {
                    let now = (c.graph.units().iter().map(|u| u.compute).sum::<u64>(), training_memory(&g, Optimizer::Sgd).backward_pass);
                    assert!(last.is_none_or(|l| l.0 <= now.0 && l.1 <= now.1), "{list:?}: {now:?} after {last:?}");
                    last = Some(now);
                }
            }
        }
    }
    let everything = training_coupling(&all, &Options::new(Rational::ONE), Optimizer::Sgd).unwrap().graph.units().iter().map(|u| u.compute).sum::<u64>();
    assert_eq!(last.unwrap().0, everything);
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
        assert!(e.code == ErrorCode::BadInput && format!("{} {:?}", e.message, e.message).contains(says), "{e:?}");
    };
    fails(&["partition", text(&model), "--parameters", text(&list)], "--task train");
    fails(&["partition", text(&model), "--task", "train", "--parameters", text(&list)], "names no parameter");
    std::fs::write(&list, "# learned\nw0\nw9\nw0\n").unwrap();
    fails(&["partition", text(&model), "--task", "train", "--parameters", text(&list)], "parameters.txt, line 3: the model has no stored tensor");
    std::fs::write(&list, "w0\nw1\nw0\n").unwrap();
    fails(&["partition", text(&model), "--task", "train", "--parameters", text(&list)], "parameters.txt, line 3: \\\"w0\\\" is there twice");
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

/// Constants that are not finite, behind a `Where` that never takes them: training them is refused before anything is
/// split, with their names. Not trained they are allowed, and so they are in inference.
#[test]
fn a_tensor_that_is_not_finite_is_not_trained() {
    let dir = scratch("finite");
    let (model_file, list, out) = (dir.join("m.onnx"), dir.join("parameters.txt"), dir.join("out"));
    let mut nodes = vec![node("MatMul", &["x", "w"], "h0", &[]), node("LessOrEqual", &["x", "limit"], "under", &[])];
    let mut constants = vec![tensor("w", &[4, 4], &numbers(1, 16), false), tensor("limit", &[1], &[9.0], false)];
    for k in 0..7 {
        // the odd number stands last or first
        let mut bad = numbers(20 + k, 4);
        bad[if k % 2 == 0 { 3 } else { 0 }] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][k as usize % 3];
        constants.push(tensor(&format!("gap{k}"), &[4], &bad, false));
        nodes.push(node("Where", &["under", &format!("h{k}"), &format!("gap{k}")], &format!("h{}", k + 1), &[]));
    }
    nodes.push(node("Tanh", &["h7"], "y", &[]));
    std::fs::write(&model_file, model(&nodes, &constants, &[2, 4], false)).unwrap();
    let on = [text(&model_file), "--devices", "2", "--grain", "axis:0"];
    let refused = |args: &[&str], says: &str| {
        let e = dyne(&[args, &on, &["-o", text(&out)]].concat()).unwrap_err();
        assert!(e.code == ErrorCode::BadInput && e.message.contains(says) && e.message.contains("--parameters"), "{e:?}");
        assert!(!out.exists());
    };
    let first_five = "7 of the 9 tensors that a training step would update hold numbers that are not finite (NaN or infinite): \"gap0\", \"gap1\", \"gap2\", \"gap3\", \"gap4\" and 2 more";
    refused(&["train", "--steps", "1"], first_five);
    refused(&["partition", "--task", "train"], first_five);
    refused(&["partition", "--task", "train", "--recovery", "rollback"], first_five);
    std::fs::write(&list, "w\ngap3\n").unwrap();
    refused(&["train", "--steps", "1", "--parameters", text(&list)], "1 of the 2 tensors that a training step would update hold numbers that are not finite (NaN or infinite): \"gap3\";");
    // the same constants, not trained: the step is finite and the bits are those of one device
    std::fs::write(&list, "w\n").unwrap();
    let ran = dyne(&[&["train", "--steps", "2", "--verify-single", "--parameters", text(&list)], &on[..], &["-o", text(&out)]].concat()).unwrap();
    assert!(ran.contains("equal to one device bit for bit") && ran.contains("every step): yes"), "{ran}");
    // inference
    let plain = dir.join("infer");
    dyne(&[&["partition"], &on[..], &["-o", text(&plain)]].concat()).unwrap();
    assert!(dyne(&["run", text(&plain), "--verify-single"]).unwrap().contains("yes"));
    std::fs::remove_dir_all(&dir).unwrap();
}
