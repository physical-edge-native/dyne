//! The conversion of a whole body's controller into small models of its parts (`dyne_split::sn::limbs`, issue #561).
//!
//! The body and the controller are made up here: a trunk with two legs and two arms, and a small dense network with seeded weights.
//!
//! Written by an AI assistant (Claude Code), 2026-12-31.

#[allow(dead_code)]
mod common;

use std::path::{Path, PathBuf};

use common::{input, model_with, node, tensor, Input};
use dyne_split::plan::PartitionPlan;
use dyne_split::sn::expected::expected_plan;
use dyne_split::sn::limbs::{Limbs, Ready};

/// Trunk (2 joints, above a pelvis without any), legs of 3 joints, arms of 2.
const BODY: &str = r#"<mujoco><worldbody><light name="sun"/>
<body name="pelvis"><freejoint name="root"/>
  <body name="l_thigh"><joint name="l_hip"/><body name="l_shin"><joint name="l_knee"/><body name="l_foot"><joint name="l_ankle"/></body></body></body>
  <body name="r_thigh"><joint name="r_hip"/><body name="r_shin"><joint name="r_knee"/><body name="r_foot"><joint name="r_ankle"/></body></body></body>
  <body name="chest"><joint name="waist_yaw"/><joint name="waist_roll"/>
    <body name="l_upper"><joint name="l_shoulder"/><body name="l_fore"><joint name="l_elbow"/><body name="l_hand"/></body></body>
    <body name="r_upper"><joint name="r_shoulder"/><body name="r_fore"><joint name="r_elbow"/><body name="r_hand"/></body></body>
  </body>
</body></worldbody></mujoco>"#;

/// 12 joints in an order of the controller's own; state: their positions and speeds, the pelvis's tilt, the hands' errors; and a goal per joint.
const LIMBS: &str = "mjcf body.xml   # the body
part left_leg l_hip l_knee l_ankle
part right_leg r_hip r_knee r_ankle
part trunk waist_* pelvis
part left_arm l_shoulder l_elbow
part right_arm r_shoulder r_elbow
joints motors l_hip r_hip waist_yaw l_knee r_knee waist_roll l_ankle r_ankle l_shoulder r_shoulder l_elbow r_elbow
input state 0 joints motors x 2
input state 24 3 at pelvis
input state 27 2 at l_hand
input state 29 2 at r_hand
input goal 0 joints motors
output action 0 joints motors
";
const PARTS: [usize; 12] = [0, 1, 2, 0, 1, 2, 0, 1, 3, 4, 3, 4];

fn ports(list: &[(&str, usize)]) -> Vec<(String, usize)> {
    list.iter().map(|(n, c)| (n.to_string(), *c)).collect()
}

fn read(text: &str) -> Result<Limbs, String> {
    Limbs::read(text, BODY, &ports(&[("state", 31), ("goal", 12)]), &ports(&[("action", 12)])).map_err(|e| {
        assert_eq!(e.code.as_str(), "E_BAD_INPUT");
        e.to_json()
    })
}

#[test]
fn the_parts_are_joined_as_the_body_is_and_every_number_has_one() {
    let l = read(LIMBS).unwrap();
    assert_eq!(l.names, ["left_leg", "right_leg", "trunk", "left_arm", "right_arm"]);
    assert_eq!(l.joined, [vec![2], vec![2], vec![0, 1, 3, 4], vec![2], vec![2]]);
    // (the hands have no joint and are named by no part: they are of the arm they hang on)
    let state: Vec<usize> = PARTS.iter().chain(&PARTS).copied().chain([2, 2, 2, 3, 3, 4, 4]).collect();
    assert_eq!((&l.of_input[..31], &l.of_input[31..], &l.of_output[..]), (&state[..], &PARTS[..], &PARTS[..]));
    // numbers that no line places are listed, all of them
    let e = read(&LIMBS.replace("input state 24 3 at pelvis\n", "input state 25 1 at pelvis\n").replace("input goal 0 joints motors\n", "")).unwrap_err();
    assert!(e.contains("input state 24; input state 26; input goal 0 to 11"), "{e}");
    let e = read(&LIMBS.replace("output action 0 joints motors\n", "")).unwrap_err();
    assert!(e.contains("output action 0 to 11"), "{e}");
    for (from, to, says) in [
        ("part right_arm r_shoulder r_elbow\n", "part right_arm r_shoulder\n", "joints in no part: r_elbow"),
        ("part trunk waist_* pelvis", "part trunk waist_* l_hip pelvis", "in the parts"),
        ("waist_* pelvis", "waist_*", "\\\"pelvis\\\" is in no part"),
        ("at l_hand", "at l_wing", "no body \\\"l_wing\\\""),
        ("motors l_hip", "motors l_hop", "no joint \\\"l_hop\\\""),
        ("input goal", "input aim", "no input \\\"aim\\\""),
        ("state 24 3", "state 23 4", "has a place already"),
        ("state 29 2", "state 29 3", "number 31"),
        ("x 2", "x 3", "more numbers"),
        ("part left_leg l_hip", "part left_leg l_toe l_hip", "no body \\\"l_toe\\\""),
        ("mjcf body.xml", "body body.xml", "line 1"),
        ("joints motors", "sensor tail encoder\njoints motors", "no part \\\"tail\\\""),
        ("joints motors", "sensor trunk tilt\nsensor trunk encoder in back\njoints motors", "has a sensor already"),
    ] {
        assert!(LIMBS.contains(from));
        let e = read(&LIMBS.replacen(from, to, 1)).unwrap_err();
        assert!(e.contains(says), "{from} -> {to}: {e}");
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-limbs-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn main(args: &[&str]) -> Result<String, dyne_split::error::SplitError> {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

/// The controller, the declaration, and 640 samples with the controller's outputs and without.
fn prepared(name: &str) -> PathBuf {
    let dir = scratch(name);
    std::fs::write(dir.join("body.xml"), BODY).unwrap();
    std::fs::write(dir.join("limbs.txt"), LIMBS).unwrap();
    let weights = |seed, dims: [usize; 2], name: &str| tensor(name, &dims, &common::numbers_in(seed, dims[0] * dims[1], -0.4, 0.4), false);
    let nodes = [node("Concat", &["state", "goal"], "x", &[common::int_attr("axis", 1)]), node("MatMul", &["x", "a"], "h", &[]), node("Tanh", &["h"], "t", &[]), node("MatMul", &["t", "b"], "action", &[])];
    let inputs = [Input { name: "state", int: false, dims: &[Some(1), Some(31)] }, Input { name: "goal", int: false, dims: &[Some(1), Some(12)] }];
    std::fs::write(dir.join("m.onnx"), model_with(&nodes, &[weights(1, [43, 24], "a"), weights(2, [24, 12], "b")], &inputs, &["action"], false, 18)).unwrap();
    let g = dyne_split::opgraph::OpGraph::from_onnx_file(dir.join("m.onnx"), &[]).unwrap();
    let (mut with, mut without) = (String::new(), String::new());
    for k in 0..640 {
        let (a, b) = (input(&[1, 31], 100 + k, false), input(&[1, 12], 5000 + k, false));
        let y = dyne_split::oprun::infer(&g, &[a.clone(), b.clone()]).unwrap().remove(0);
        let line = |v: &[f64]| v.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ");
        let x = line(&a.data) + " " + &line(&b.data);
        without += &(x.clone() + "\n");
        with += &(x + " " + &line(&y.data) + "\n");
    }
    std::fs::write(dir.join("with.txt"), with).unwrap();
    std::fs::write(dir.join("without.txt"), without).unwrap();
    dir
}

fn convert(dir: &Path, out: &str, more: &[&str]) -> Result<String, dyne_split::error::SplitError> {
    let (model, limbs, data, out) = (dir.join("m.onnx"), dir.join("limbs.txt"), dir.join("with.txt"), dir.join(out));
    let given = |name: &str| more.contains(&name);
    let mut args = vec!["partition", s(&model), "--ai-mode", "structure-native", "--limbs-file", s(&limbs), "-o", s(&out)];
    for (name, value) in [("--convert-mode", "train"), ("--devices", "5"), ("--data", s(&data)), ("--width", "32"), ("--summary-dim", "6"), ("--message-dim", "5"), ("--batch", "64"), ("--learning-rate", "0.003"), ("--max-steps", "40")] {
        if !given(name) {
            args.extend([name, value]);
        }
    }
    args.extend(more);
    main(&args)
}

#[test]
fn a_controller_is_learnt_by_the_parts_of_the_body_and_runs_divided() {
    let dir = prepared("learnt");
    let text = convert(&dir, "out", &["--max-steps", "600"]).unwrap();
    let out = dir.join("out");
    assert!(text.contains("kind structure_native, 5 small models, 4 neighbour pairs"), "{text}");
    let plan = || PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    let p = plan();
    // the data: 80 of 640 samples were set aside. (A constant answer reaches about 0, and 560 samples of 43 random numbers teach no more)
    let value: f64 = p.guarantees.task_metric.as_ref().unwrap().value.parse().unwrap();
    assert!(value > 0.5 && text.contains("on 560 samples"), "{value} {text}");
    assert!(p.interfaces.iter().all(|i| i.a == 2 || i.b == 2) && p.rounds == 2);
    // 2 rounds of 5 numbers both ways over 4 interfaces; 6 numbers each way for the 4 parts that are not with the global model
    let t = p.traffic.per_inference.unwrap();
    assert_eq!((t.interface, t.summary, t.correction), (4 * 2 * 2 * 5 * 4, 4 * 6 * 4, 4 * 6 * 4));
    // the values that were used are in the plan
    assert!(p.analysis.notes.iter().any(|n| n.contains("width 32, a summary and a correction of 6 numbers per part, 2 exchanges in one use with 5 numbers to each neighbour")));
    main(&["verify", s(&out)]).unwrap();
    assert_eq!(expected_plan(&out, &p).unwrap(), p);
    let r = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { verify_single: true, ..Default::default() }).unwrap();
    assert_eq!(r.equal_to_single, Some(true));
    common::assert_traffic_as_planned(&p, &r);
    // what reaches whom. Without messages and corrections an arm's number moves its own arm only
    let ready = Ready::from_dir(&out).unwrap();
    let x: Vec<f32> = common::numbers_in(7, 43, -1.0, 1.0).iter().map(|&v| v as f32).collect();
    let mut y = x.clone();
    y[27] += 0.5; // the left hand's error
    let moved = |a: &[f32], b: &[f32]| (0..12).filter(|&k| a[k].to_bits() != b[k].to_bits()).map(|k| PARTS[k]).collect::<std::collections::BTreeSet<_>>();
    let alone = moved(&ready.split(&x, true).unwrap().0, &ready.split(&y, true).unwrap().0);
    assert_eq!(alone.into_iter().collect::<Vec<_>>(), [3]);
    let together = moved(&ready.split(&x, false).unwrap().0, &ready.split(&y, false).unwrap().0);
    assert_eq!(together.len(), 5);
    assert_eq!(ready.split(&x, true).unwrap(), (ready.single(&x, true), Default::default()));
    // served: two uses in, two answers out; and an input that is cut off
    let bytes = |v: &[f32]| v.iter().flat_map(|v| f64::from(*v).to_le_bytes()).collect::<Vec<u8>>();
    let serve = |alone: bool, input: &[u8]| {
        let mut answers = Vec::new();
        dyne_split::sn::limbs::serve(&out, alone, true, &mut &input[..], &mut answers).map(|_| answers)
    };
    for alone in [false, true] {
        let want = [ready.single(&x, alone), ready.single(&y, alone)].concat();
        let answered = serve(alone, &[bytes(&x), bytes(&y)].concat()).unwrap();
        let (line, answers) = answered.split_at(answered.iter().position(|&b| b == b'\n').unwrap() + 1);
        assert!(std::str::from_utf8(line).unwrap().starts_with("{\"inputs\":[{\"name\":\"state\",\"elements\":31,\"whole\":false}"));
        assert_eq!(answers, bytes(&want));
    }
    assert!(serve(false, &bytes(&x)[..50]).unwrap_err().message.contains("ends inside"));
    // without a global model and with one exchange: as far as the part it is joined to, and the kind says so
    convert(&dir, "near", &["--global", "forbid", "--rounds", "1", "--devices", "3"]).unwrap();
    let near = Ready::from_dir(&dir.join("near")).unwrap();
    assert_eq!(near.plan.kind, "distributed");
    let reached = moved(&near.split(&x, false).unwrap().0, &near.split(&y, false).unwrap().0);
    assert_eq!(reached.into_iter().collect::<Vec<_>>(), [2, 3]);
    assert_eq!(near.split(&x, false).unwrap().0, near.single(&x, false));
    main(&["verify", s(&dir.join("near"))]).unwrap();
    // a changed weight, and a changed plan
    let (file, good) = (out.join("parts/part-0001.weights.bin"), std::fs::read(out.join("parts/part-0001.weights.bin")).unwrap());
    let mut bad = good.clone();
    bad[40] ^= 1;
    std::fs::write(&file, bad).unwrap();
    assert_eq!(main(&["verify", s(&out)]).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    std::fs::write(&file, good).unwrap();
    let written = p.to_json();
    std::fs::write(out.join("plan.json"), written.replacen("\"rounds\":2", "\"rounds\":1", 1)).unwrap();
    assert_eq!(main(&["verify", s(&out)]).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_part_with_a_sensor_is_computed_where_the_sensor_is() {
    let dir = prepared("sensors");
    // the devices in another order than the parts, and one without a zone
    let device = |id: &str, more: &str| format!("  - {{id: {id}, class: cpu, memory_bytes: 100000000, flops: 1000000000, numeric: f64{more}}}\n");
    let zones = ["right_arm", "left_leg", "left_arm", "right_leg"];
    let ids: Vec<String> = zones.iter().map(|z| format!("at_{z}")).collect();
    let mut map = format!("version: 1\nnetworks:\n  - {{id: bus, kind: wired, bandwidth_bps: 100000000, strength: 1.0, latency_s: 0.001, energy_j_per_bit: 1.0e-9, devices: [middle, {}]}}\ndevices:\n", ids.join(", "));
    map += &device("middle", "");
    zones.iter().zip(&ids).for_each(|(z, id)| map += &device(id, &format!(", zone: {z}, sensors: [encoder]")));
    std::fs::write(dir.join("map.yaml"), map).unwrap();
    let with = |last: &str| zones[..3].iter().chain([&last]).zip(&zones).map(|(zone, part)| format!("sensor {part} encoder in {zone}\n")).collect::<String>();
    let (map, file) = (dir.join("map.yaml"), dir.join("limbs.txt"));
    std::fs::write(&file, LIMBS.to_string() + &with("right_leg")).unwrap();
    convert(&dir, "out", &["--devices", s(&map), "--max-steps", "1"]).unwrap();
    let p = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("out/plan.json")).unwrap()).unwrap();
    let of = p.part_of_units(5).unwrap();
    let on: Vec<&str> = of.iter().map(|&k| p.parts[k].device.as_str()).collect();
    assert_eq!(on, ["at_left_leg", "at_right_leg", "middle", "at_left_arm", "at_right_arm"]);
    main(&["verify", s(&dir.join("out"))]).unwrap();
    // a zone without a device: an error, not another device
    std::fs::write(&file, LIMBS.to_string() + &with("tail")).unwrap();
    assert_eq!(convert(&dir, "none", &["--devices", s(&map)]).unwrap_err().code.as_str(), "E_NO_SENSOR_DEVICE");
    assert!(!dir.join("none").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_training_goes_on_where_it_stopped() {
    let dir = prepared("resumed");
    convert(&dir, "whole", &[]).unwrap();
    convert(&dir, "half", &["--max-steps", "15"]).unwrap();
    let half = dir.join("half");
    let text = convert(&dir, "rest", &["--max-steps", "25", "--resume", s(&half)]).unwrap();
    assert!(text.contains("40 steps (25 now)"), "{text}");
    for k in ["parts/part-0000.weights.bin", "parts/part-0004.weights.bin", "global.weights.bin", "training.bin", "plan.json"] {
        assert_eq!(std::fs::read(dir.join("whole").join(k)).unwrap(), std::fs::read(dir.join("rest").join(k)).unwrap(), "{k}");
    }
    // the processor time of all trainings is limited: 7200 s were spent
    std::fs::write(half.join("training.json"), "{\"steps\":15,\"cpu_seconds\":\"7200.0\"}\n").unwrap();
    let text = convert(&dir, "late", &["--max-steps", "5000", "--max-cpu-hours", "2", "--resume", s(&half)]).unwrap();
    assert!(text.contains("20 steps (5 now)") && text.contains("all trainings: 2.00"), "{text}");
    let e = convert(&dir, "other", &["--resume", s(&half), "--width", "16"]).unwrap_err();
    assert!(e.message.contains("--resume"), "{}", e.message);
    // without the original's outputs in the data Dyne computes them, to the same weights but for rounding
    let data = dir.join("without.txt");
    convert(&dir, "own", &["--data", s(&data)]).unwrap();
    let numbers = |d: &str| std::fs::read(dir.join(d).join("global.weights.bin")).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
    assert!(numbers("own").iter().zip(numbers("whole")).all(|(a, b)| (a - b).abs() < 1e-3));
    // what it does not use, or cannot do
    for more in [["--places", "2x2"], ["--metric-threshold", "0.9"], ["--convert-mode", "inherit"], ["--learning-rate", "0"], ["--width", "0"]] {
        let e = convert(&dir, "no", &more).unwrap_err();
        assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains(more[0]), "{}", e.message);
    }
    assert!(!dir.join("no").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
