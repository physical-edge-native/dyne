//! Training a model of operators on the split of a plan (issue #561): the guarantees, the optimizers and what is
//! sent.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use common::*;
use dyne_split::commands::{Input as Source, PartitionSettings, TrainSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::operator_train::{optimizer_state, parameters, train, train_step};
use dyne_split::train::{Hyper, Optimizer};

/// A convolution, a rectifier, a global average and a dense layer on a batch of two.
fn model(name: &str) -> (std::path::PathBuf, Source) {
    let constants = [tensor("w", &[3, 2, 3, 3], &numbers(1, 54), false), tensor("b", &[3], &numbers(2, 3), false), tensor("d", &[2, 3], &numbers(3, 6), false), tensor("e", &[2], &numbers(4, 2), false)];
    let nodes = [
        node("Conv", &["x", "w", "b"], "c", &[ints_attr("pads", &[1, 1, 1, 1])]),
        node("Relu", &["c"], "r", &[]),
        node("GlobalAveragePool", &["r"], "g", &[]),
        node("Flatten", &["g"], "f", &[]),
        node("Gemm", &["f", "d", "e"], "y", &[int_attr("transB", 1)]),
    ];
    let bytes = model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(2), Some(2), Some(3), Some(3)] }], &["y"], false, 20);
    let path = std::env::temp_dir().join(format!("dyne-operator-train-{}-{name}.onnx", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let source = Source::read(&path).unwrap();
    assert!(matches!(source, Source::Operators { .. }));
    (path, source)
}

fn settings(optimizer: &str, guarantee: &str) -> PartitionSettings {
    let mut s = PartitionSettings::default();
    s.optimizer = optimizer.to_string();
    s.train_guarantee = Some(guarantee.to_string());
    s
}

/// Both guarantees with one optimizer on three devices: the bits of one device, or the same bits every time.
fn both_guarantees(optimizer: &str) {
    let (path, source) = model(optimizer);
    let run = TrainSettings { steps: 4, verify_single: true, ..TrainSettings::default() };
    // one device ends with the same parameters
    let one = train(&source, &DeviceMapInput::from_nodes(1).unwrap(), &settings(optimizer, "bit_exact"), &run).unwrap();
    for guarantee in ["bit_exact", "deterministic"] {
        let three = train(&source, &DeviceMapInput::from_nodes(3).unwrap(), &settings(optimizer, guarantee), &run).unwrap();
        assert_eq!(three.verified, Some(true), "{}", three.text);
        assert_eq!(three.losses.len(), 4);
        let plan = &three.partitioned.plan;
        assert_eq!((plan.task.as_str(), plan.guarantees.training.as_deref(), plan.parts.len()), ("train", Some(guarantee), 3));
        // what went forward and back is on the interfaces, and the plan survives its file
        assert!(plan.interfaces.iter().any(|i| i.training.is_some_and(|(f, b)| f > 0 && b > 0)), "{}", three.text);
        assert_eq!(three.text.matches("bytes of gradient terms backward").count(), plan.interfaces.iter().filter(|i| i.training.is_some()).count());
        // and in the plan each way by itself, as the step sends it (which only the split decides)
        let Source::Operators { graph: g, .. } = &source else { unreachable!() };
        let data = |v: usize| dyne_split::onnx_run::Tensor { name: String::new(), dtype: dyne_split::onnx_run::Dtype::F32, dims: g.values[v].dims.clone(), data: vec![0.5; g.values[v].len()] };
        let points = three.partitioned.operators.as_ref().unwrap().device_of_point(&three.partitioned.matching.part).unwrap();
        let step = dyne_split::oprun::sgd_step_split_in(g, &points, &[data(g.inputs[0])], &[data(g.outputs[0])], 0.1, 0, dyne_split::train::TrainGuarantee::from_name(guarantee).unwrap()).unwrap();
        for i in &plan.interfaces {
            let sent = |a: usize, b: usize| [&step.forward_bytes, &step.backward_bytes, &step.update_bytes].iter().map(|m| m[a * step.devices + b]).sum::<u64>();
            assert_eq!((i.exchange.bytes_a_to_b, i.exchange.bytes_b_to_a), (sent(i.a, i.b), sent(i.b, i.a)), "{guarantee}, interface {}", i.id);
        }
        // the split alone says the same as the steps
        let mut wanted = settings(optimizer, guarantee);
        wanted.task = "train".to_string();
        assert_eq!(dyne_split::commands::partition(&source, &DeviceMapInput::from_nodes(3).unwrap(), &wanted).unwrap().plan.interfaces, plan.interfaces);
        assert!(guarantee == "deterministic" || three.difference == three.largest_difference);
        assert_eq!(&dyne_split::plan::PartitionPlan::from_json(&plan.to_json()).unwrap(), plan);
        if guarantee == "deterministic" {
            // sums of sums: near one device (measured: Adam's parameters 1.6e-8, all else 0), and the report says so
            let off = three.largest_difference.unwrap();
            assert!(off.loss_relative < 1e-5 && off.parameters_relative_l2 < 1e-5, "{}", three.text);
            // the bound of the plan is on one step from the same parameters
            assert!(plan.to_json().contains("\"training_step_tolerance\":\"1/1000000\""));
            let step = three.largest_step_difference.unwrap();
            assert!(step.loss_relative <= 1e-6 && step.parameters_relative_l2 <= 1e-6, "{}", three.text);
            assert!(three.text.contains("sends one sum") && three.text.contains("a second split run gave the same bits: yes"), "{}", three.text);
        } else {
            assert_eq!(one.parameters_sha256, three.parameters_sha256);
            assert_eq!(one.losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>(), three.losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>());
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn plain_descent_on_the_split_has_the_bits_of_one_device() {
    both_guarantees("sgd");
}

#[test]
fn momentum_on_the_split_has_the_bits_of_one_device() {
    both_guarantees("momentum");
}

#[test]
fn adam_on_the_split_has_the_bits_of_one_device() {
    both_guarantees("adam");
}

#[test]
fn the_optimizer_changes_the_parameters() {
    let (path, source) = model("differ");
    let run = TrainSettings { steps: 4, ..TrainSettings::default() };
    let end = |o| train(&source, &DeviceMapInput::from_nodes(1).unwrap(), &settings(o, "bit_exact"), &run).unwrap().parameters_sha256;
    let (sgd, momentum, adam) = (end("sgd"), end("momentum"), end("adam"));
    assert!(sgd != momentum && momentum != adam && sgd != adam);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn training_lowers_the_loss_and_the_optimizers_follow_their_rules() {
    let (path, source) = model("rules");
    let run = TrainSettings { steps: 60, rate: dyne_split::rational::Rational::new(1, 10).unwrap(), ..TrainSettings::default() };
    let report = train(&source, &DeviceMapInput::from_nodes(2).unwrap(), &settings("sgd", "bit_exact"), &run).unwrap();
    assert!(report.losses[59] < 0.7 * report.losses[0], "{:?}", report.losses);
    assert_eq!(report.verified, None);
    // units that are groups of points (rows of the image) give the same parameters
    let Source::Operators { path: p, .. } = &source else { unreachable!() };
    let mut rows = settings("sgd", "bit_exact");
    rows.grain = dyne_split::opgrain::GrainSetting::Along(2);
    let grouped = train(&rows.read_input(p).unwrap(), &DeviceMapInput::from_nodes(2).unwrap(), &rows, &run).unwrap();
    assert_eq!(grouped.parameters_sha256, report.parameters_sha256);
    assert!(grouped.partitioned.plan.parts.iter().flat_map(|p| &p.units).map(|(a, b)| b - a + 1).sum::<u64>() < report.partitioned.plan.parts.iter().flat_map(|p| &p.units).map(|(a, b)| b - a + 1).sum::<u64>());

    let Source::Operators { graph: g, .. } = &source else { unreachable!() };
    let data = |v: usize, seed| dyne_split::onnx_run::Tensor { name: String::new(), dtype: dyne_split::onnx_run::Dtype::F32, dims: g.values[v].dims.clone(), data: numbers(seed, g.values[v].len()).iter().map(|&x| x as f32 as f64).collect() };
    let (x, t) = (data(g.inputs[0], 7), data(g.outputs[0], 8));
    let before = parameters(g).unwrap();
    let step = |optimizer| train_step(g, &[x.clone()], &[t.clone()], 0.1, &Hyper::default(), &optimizer_state(g, optimizer).unwrap()).unwrap();
    // plain descent is the operators' own step; momentum's first step is the same, from a velocity of zero
    let (sgd, _) = step(Optimizer::Sgd);
    assert!(sgd.same_bits(&dyne_split::oprun::sgd_step(g, &[x.clone()], &[t.clone()], 0.1).unwrap()));
    let (momentum, state) = step(Optimizer::Momentum);
    assert!(momentum.same_bits(&sgd));
    assert_eq!(state.first.as_ref().unwrap().layers[0].w, sgd.gradients[0].data);
    // Adam's first step moves every parameter by the rate, against the sign of its gradient
    let (adam, _) = step(Optimizer::Adam);
    for (k, b) in before.iter().enumerate() {
        for (i, &p) in b.data.iter().enumerate() {
            let g = adam.gradients[k].data[i];
            if g.abs() > 1e-4 {
                assert!((adam.updated[k].data[i] - (p - 0.1 * g.signum())).abs() < 1e-4, "parameter {k}, element {i}");
            }
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn what_cannot_be_trained_is_an_error() {
    let (path, source) = model("errors");
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let code = |s: &PartitionSettings, r: &TrainSettings| train(&source, &devices, s, r).unwrap_err().code.as_str().to_string();
    let mut batch = settings("sgd", "bit_exact");
    batch.batch = 3;
    assert_eq!(code(&batch, &TrainSettings::default()), "E_BAD_INPUT");
    batch.batch = 2;
    train(&source, &devices, &batch, &TrainSettings::default()).unwrap();
    assert_eq!(code(&settings("sgd", "bit_exact"), &TrainSettings { steps: 0, ..TrainSettings::default() }), "E_BAD_INPUT");
    let small = DeviceMapInput::from_yaml("networks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: mcu, memory_bytes: 512}\n  - {id: b, class: mcu, memory_bytes: 512}\n").unwrap();
    assert_eq!(train(&source, &small, &settings("adam", "bit_exact"), &TrainSettings::default()).unwrap_err().code.as_str(), "E_INFEASIBLE_MEMORY");
    std::fs::remove_file(path).unwrap();
}

/// The split alone (`dyne partition --task train`) counts the batch of the model's input shape: another batch is an
/// error, not a plan for the wrong batch. The memory error says how the amount is made up.
#[test]
fn a_split_for_training_refuses_another_batch_and_itemises_the_memory() {
    use dyne_split::commands::partition;
    use dyne_split::error::Json;
    let (path, source) = model("partition-batch");
    let mut s = settings("adam", "bit_exact");
    s.task = "train".to_string();
    s.batch = 3;
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    assert_eq!(partition(&source, &devices, &s).unwrap_err().code.as_str(), "E_BAD_INPUT");
    s.batch = 2;
    partition(&source, &devices, &s).unwrap();
    // without training the setting has no effect, and is refused
    for unused in [PartitionSettings { batch: 3, ..PartitionSettings::default() }, PartitionSettings { optimizer: "adam".to_string(), ..PartitionSettings::default() }] {
        assert_eq!(partition(&source, &devices, &unused).unwrap_err().code.as_str(), "E_BAD_INPUT");
    }

    let small = DeviceMapInput::from_yaml("networks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: mcu, memory_bytes: 512}\n  - {id: b, class: mcu, memory_bytes: 512}\n").unwrap();
    let e = partition(&source, &small, &s).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_MEMORY");
    let Json::Object(details) = &e.details else { panic!("{:?}", e.details) };
    let bytes = |key: &str| match details.get(key) {
        Some(Json::UInt(v)) => *v,
        other => panic!("{key}: {other:?} in {:?}", e.details),
    };
    // 54 + 3 + 6 + 2 = 65 parameters of 4 bytes; Adam keeps two numbers for each
    assert_eq!([bytes("weights_bytes"), bytes("gradients_bytes"), bytes("optimizer_state_bytes")], [260, 260, 520]);
    assert!(bytes("activations_bytes") > 0);
    let kinds = ["weights_bytes", "gradients_bytes", "optimizer_state_bytes", "activations_bytes", "backward_pass_bytes"];
    assert_eq!(bytes("training_total_bytes"), kinds.iter().map(|k| bytes(k)).sum::<u64>());
    assert_eq!(bytes("batch"), 2);
    std::fs::remove_file(path).unwrap();
}

/// Parameters on disk: the bits, the report and the traffic of parameters in memory, for both guarantees, the three
/// optimizers, with and without values computed again, on several devices; no file is left and the model's is as it was.
#[test]
fn parameters_on_disk_change_nothing_but_where_they_are() {
    let dir = std::env::temp_dir().join(format!("dyne-operator-train-{}-disk", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.onnx");
    // a matrix and a table that are left in the model's file (more than 1 MiB each), the matrix used by two nodes, one of
    // them turned; a bias and a scale, tensors that stay in memory at the first step
    let w = |name: &str, dims: &[usize], seed: u64| tensor(name, dims, &numbers(seed, dims.iter().product()).iter().map(|v| v * 0.1).collect::<Vec<_>>(), false);
    let constants = [w("table", &[4096, 80], 1), w("w", &[80, 4000], 2), w("b", &[4000], 3), w("s", &[80], 5), int_tensor("ids", &[1, 6], &[7, 4000, 7, 0, 4095, 12])];
    let nodes = [
        node("Gather", &["table", "ids"], "e", &[]),
        node("Mul", &["e", "s"], "f", &[]),
        node("Add", &["x", "f"], "h", &[]),
        node("MatMul", &["h", "w"], "m", &[]),
        node("Add", &["m", "b"], "n", &[]),
        node("Tanh", &["n"], "t", &[]),
        node("Transpose", &["w"], "wt", &[]),
        node("MatMul", &["t", "wt"], "y", &[]),
    ];
    std::fs::write(&path, model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(1), Some(6), Some(80)] }], &["y"], false, 17)).unwrap();
    let before = std::fs::read(&path).unwrap();
    let source = Source::read(&path).unwrap();
    let mut cases = 0;
    for (optimizer, guarantee, recompute, devices, steps) in [
        ("sgd", "bit_exact", 0, 1, 1),
        ("sgd", "deterministic", 2, 3, 2),
        ("sgd", "bit_exact", 2, 3, 3),
        ("momentum", "deterministic", 0, 3, 3),
        ("momentum", "bit_exact", 2, 2, 2),
        ("adam", "bit_exact", 0, 3, 2),
        ("adam", "deterministic", 2, 2, 3),
    ] {
        let mut wanted = settings(optimizer, guarantee);
        wanted.recompute = recompute;
        wanted.grain = dyne_split::opgrain::GrainSetting::Along(1);
        let source = wanted.read_input(&path).unwrap();
        let run = |on_disk: bool| {
            let weights_on_disk = on_disk.then(|| dir.join(".out"));
            train(&source, &DeviceMapInput::from_nodes(devices).unwrap(), &wanted, &TrainSettings { steps, verify_single: true, weights_on_disk, ..TrainSettings::default() }).unwrap()
        };
        let (memory, disk) = (run(false), run(true));
        let what = format!("{optimizer}, {guarantee}, {recompute} segments, {devices} devices, {steps} steps");
        assert_eq!(disk.verified, Some(true), "{what}: {}", disk.text);
        assert_eq!((&memory.losses, &memory.parameters_sha256), (&disk.losses, &disk.parameters_sha256), "{what}");
        assert_eq!((memory.difference, memory.largest_difference), (disk.difference, disk.largest_difference), "{what}");
        assert_eq!(memory.partitioned.plan, disk.partitioned.plan, "{what}");
        // the differences in the text: where the parameters were, and that parts are not run by themselves with them on disk
        let own = ["the parameters were kept on disk", "one computation stood for all parts", "every step was taken again by every part by itself"];
        let lines = |t: &str| t.lines().filter(|l| !own.iter().any(|o| l.starts_with(o))).map(str::to_string).collect::<Vec<_>>();
        assert_eq!(lines(&memory.text), lines(&disk.text), "{what}");
        assert!(lines(&disk.text).len() + 2 == disk.text.lines().count() && !memory.text.contains("on disk"), "{}", disk.text);
        // as many files at one time as room was looked for at the start
        let deterministic = guarantee == "deterministic";
        let room = match steps { 1 => 1, 2 if deterministic => 3, 2 => 2, _ if deterministic => 4, _ => 3 };
        assert!(disk.text.contains(&format!("at most {room} at one time")), "{what}: {}", disk.text);
        cases += 1;
    }
    assert_eq!(cases, 7);
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let left: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().file_name()).collect();
    assert_eq!(left, ["m.onnx"]);
    // files that an interrupted run left, with this process's number too, stop nothing: they are named and stay as they are
    let old = [format!(".out.weights-{}-1.tmp", std::process::id()), ".out.weights-1-7.tmp".to_string()].map(|n| dir.join(n));
    old.iter().for_each(|p| std::fs::write(p, b"left").unwrap());
    std::fs::write(dir.join(".outer.weights-1-7.tmp"), b"another output's").unwrap();
    let again = TrainSettings { steps: 2, weights_on_disk: Some(dir.join(".out")), ..TrainSettings::default() };
    let text = train(&source, &DeviceMapInput::from_nodes(1).unwrap(), &settings("sgd", "bit_exact"), &again).unwrap().text;
    assert_eq!(text.matches("(4 bytes) is from a run that was interrupted").count(), 2, "{text}");
    assert!(old.iter().all(|p| text.contains(p.to_str().unwrap()) && std::fs::read(p).unwrap() == b"left"), "{text}");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 4);
    // no room for the file: an error, and nothing left
    let nowhere = TrainSettings { weights_on_disk: Some(dir.join("no-such-directory/.out")), ..TrainSettings::default() };
    assert!(train(&source, &DeviceMapInput::from_nodes(1).unwrap(), &settings("sgd", "bit_exact"), &nowhere).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
