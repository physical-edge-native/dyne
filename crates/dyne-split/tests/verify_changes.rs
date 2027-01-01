//! `dyne verify` against every single change of a plan (issue #561, REQ-IN-1): each value of `plan.json` is changed a
//! little, one at a time, with the plan's own form kept, and the check must refuse it. What may be changed unnoticed
//! is on one short list, with the reason.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

mod common;

use dyne_split::commands::{main, verify};
use std::path::{Path, PathBuf};

/// Places a change is accepted at, and why.
const WORDS: &[(&str, &str)] = &[
    ("decisions", "the reasons of the split: their warnings and the figures of an interface are compared (a test of their own below), their words are not"),
    ("analysis.notes", "remarks for the reader"),
    ("fallbacks[].reason", "why there is no plan without the device, in words"),
    ("suspended[].text", "why a unit waits, in words"),
    ("suspended[].reason", "why a unit waits, in one word"),
];

/// Every scalar of a JSON text: its place (`parts[0].device`) and where it stands.
fn scalars(text: &str) -> Vec<(String, std::ops::Range<usize>)> {
    fn string_end(b: &[u8], mut i: usize) -> usize {
        i += 1;
        while b[i] != b'"' {
            i += if b[i] == b'\\' { 2 } else { 1 };
        }
        i + 1
    }
    fn value(b: &[u8], mut i: usize, place: &str, out: &mut Vec<(String, std::ops::Range<usize>)>) -> usize {
        match b[i] {
            b'{' => {
                i += 1;
                while b[i] != b'}' {
                    i += usize::from(b[i] == b',');
                    let end = string_end(b, i);
                    let key = std::str::from_utf8(&b[i + 1..end - 1]).unwrap();
                    let inner = if place.is_empty() { key.to_string() } else { format!("{place}.{key}") };
                    i = value(b, end + 1, &inner, out);
                }
                i + 1
            }
            b'[' => {
                i += 1;
                let mut n = 0;
                while b[i] != b']' {
                    i += usize::from(b[i] == b',');
                    i = value(b, i, &format!("{place}[{n}]"), out);
                    n += 1;
                }
                i + 1
            }
            b'"' => {
                let end = string_end(b, i);
                out.push((place.to_string(), i..end));
                end
            }
            _ => {
                let end = i + b[i..].iter().position(|c| b",]}\n".contains(c)).unwrap();
                out.push((place.to_string(), i..end));
                end
            }
        }
    }
    let mut out = Vec::new();
    value(text.as_bytes(), 0, "", &mut out);
    out
}

/// Another value of the same kind.
fn changed(token: &str) -> String {
    let digit = |s: &str| {
        // the first digit: of a fraction's numerator, a hash, a number
        let i = s.find(|c: char| c.is_ascii_digit()).unwrap();
        let d = s.as_bytes()[i];
        format!("{}{}{}", &s[..i], if d == b'9' { '8' } else { (d + 1) as char }, &s[i + 1..])
    };
    match token {
        "true" => "false".to_string(),
        "false" => "true".to_string(),
        "null" => "\"x\"".to_string(),
        t if t.starts_with('"') && !t[1..t.len() - 1].contains(|c: char| c.is_ascii_digit()) => format!("{}x\"", &t[..t.len() - 1]),
        t => digit(t),
    }
}

fn dyne(args: &[&str]) {
    main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("dyne {args:?}: {}", e.to_json()));
}

/// The places of a plan in `out` where a change is accepted, beside those of [`WORDS`].
fn accepted(out: &Path, file: &str) -> Vec<String> {
    let file = out.join(file);
    let good = std::fs::read_to_string(&file).unwrap();
    verify(out).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let numberless = |p: &str| {
        let mut s = String::new();
        let mut inside = false;
        for c in p.chars() {
            inside = (inside || c == '[') && c != ']';
            if !inside || c == '[' {
                s.push(c);
            }
        }
        s
    };
    let mut bad = Vec::new();
    for (place, at) in scalars(&good) {
        let plain = numberless(&place);
        if WORDS.iter().any(|(w, _)| plain.starts_with(w)) {
            continue;
        }
        let new = changed(&good[at.clone()]);
        std::fs::write(&file, format!("{}{new}{}", &good[..at.start], &good[at.end..])).unwrap();
        let report = verify(out);
        // a directory without settings.txt was split with the defaults, or by a program that did not keep its settings:
        // with another hash than the defaults' the check cannot tell which, and says so
        let said = place == "input.config_sha256" && !out.join("settings.txt").exists() && report.as_ref().is_ok_and(|r| r.contains("not compared: the hash of the settings"));
        if report.is_ok() && !said {
            bad.push(format!("{place}: {} -> {new}", &good[at]));
        }
    }
    std::fs::write(&file, good).unwrap();
    bad
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-verify-changes-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const DEVICES: &str = "version: 1
networks:
  - {id: n, kind: wired, bandwidth_bps: 1000000000, latency_s: 0.0001, energy_j_per_bit: 1.0e-9, devices: [a, b, c]}
  - {id: m, kind: wireless, bandwidth_bps: 100000000, latency_s: 0.001, energy_j_per_bit: 1.0e-8, devices: [a, b, c]}
devices:
  - {id: a, class: cpu, memory_bytes: 1000000, flops: 1000000}
  - {id: b, class: cpu, memory_bytes: 1000000, flops: 2000000}
  - {id: c, class: cpu, memory_bytes: 1000000, flops: 1000000}
";

/// Places a change is accepted at in the plan of a conversion, beside [`WORDS`]: the measure it is judged by needs the
/// data, which are not in the directory.
const NEEDS_THE_DATA: &[&str] = &[
    "guarantees.equivalence.metric",
    "guarantees.equivalence.value",
    "guarantees.equivalence.threshold",
    "guarantees.equivalence.data_sha256",
    "guarantees.equivalence.seed",
    "guarantees.equivalence.batch",
    "guarantees.equivalence.steps",
    "structure_native.matching",
];

fn check(name: &str, file: &str, content: &[u8], more: &[&str]) {
    let dir = scratch(name);
    let (input, devices, out) = (dir.join(file), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&input, content).unwrap();
    std::fs::write(&devices, DEVICES).unwrap();
    let mut args = vec!["partition", input.to_str().unwrap(), "--devices", devices.to_str().unwrap(), "-o", out.to_str().unwrap()];
    args.extend(more);
    dyne(&args);
    let mut bad = accepted(&out, "plan.json");
    if out.join("fallback/without-b.json").exists() {
        bad.extend(accepted(&out, "fallback/without-b.json"));
    }
    if more.contains(&"structure-native") {
        bad.retain(|b| !NEEDS_THE_DATA.iter().any(|w| b.starts_with(w)));
    }
    assert!(bad.is_empty(), "{name}: {} changes accepted:\n{}", bad.len(), bad.join("\n"));
    std::fs::remove_dir_all(&dir).unwrap();
}

fn problem(kind: &str, coefficient: &str) -> Vec<u8> {
    format!("[problem]\nkind = \"{kind}\"\ngrid = [6, 4]\nspacing = 1\ndt = 0.1\nsteps = 4\n\n[coefficients]\n{coefficient}\n").into_bytes()
}

#[test]
fn a_heat_problem() {
    check("heat", "p.toml", &problem("heat", "alpha = 0.2"), &[]);
}

#[test]
fn a_problem_in_realtime_mode() {
    check("realtime", "p.toml", &problem("heat", "alpha = 0.2"), &["--mode", "realtime", "--set", "latency_factor=5"]);
}

/// The tolerance of a solve to one device is a bound, a criterion or absent, and the plan's note says which: another
/// note is refused, and so is every other value.
#[test]
fn what_the_tolerance_of_a_solve_is_cannot_be_changed() {
    let dir = scratch("tolerance");
    let (input, out) = (dir.join("p.toml"), dir.join("out"));
    let is = [("fixed", "1e-6", "is a bound on"), ("fixed", "1e-1", "is null:"), ("insulated", "1e-6", "is a criterion, not a bound")];
    let mut notes = Vec::new();
    for (boundary, tolerance, says) in is {
        std::fs::write(&input, format!("[problem]\nkind = \"poisson\"\ngrid = [12, 8]\nspacing = 1\ndt = 1\nsteps = 1\n\n[boundary]\nkind = \"{boundary}\"\n")).unwrap();
        dyne(&["partition", input.to_str().unwrap(), "--devices", "3", "--fallback-plans", "never", "--set", &format!("solve_tolerance={tolerance}"), "-o", out.to_str().unwrap()]);
        let bad = accepted(&out, "plan.json");
        assert!(bad.is_empty(), "{boundary} {tolerance}: {}", bad.join("\n"));
        let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
        let from = plan.find("\"tolerance_to_plain_single_device is ").unwrap_or_else(|| panic!("{plan}"));
        let note = plan[from..from + 1 + plan[from + 1..].find('"').unwrap() + 1].to_string();
        assert!(note.contains(says), "{note}");
        notes.push((note, plan));
    }
    // (the last directory's plan with the note of each of the others, and without one)
    let (own, plan) = notes.pop().unwrap();
    for note in notes.iter().map(|n| n.0.as_str()).chain(["\"nothing is known of the tolerance\""]) {
        std::fs::write(out.join("plan.json"), plan.replace(&own, note)).unwrap();
        let e = verify(&out).expect_err(note).to_json();
        assert!(e.contains("REQ-EX-2"), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The exchange prepared for a flow that turns round is part of the plan.
#[test]
fn a_problem_whose_flow_turns_round() {
    let flow = "[problem]\nkind = \"advection_upwind\"\ngrid = [12, 4]\nspacing = 1\ndt = 0.05\nsteps = 40\n\n[flow]\nvelocity_schedule = [[0, 5, 2], [20, -5, 2]]\n";
    check("flow", "p.toml", flow.as_bytes(), &["--fallback-plans", "never"]);
}

#[test]
fn a_problem_solved_by_iteration() {
    check("poisson", "p.toml", &problem("poisson", ""), &[]);
}

#[test]
fn a_problem_prepared_for_the_loss_of_a_device() {
    check("healing", "p.toml", &problem("wave", "c = 1"), &["--recovery", "rollback", "--checkpoint-interval", "2"]);
}

/// The bound of a run in fixed point and its guide value are worked out again, and a plan with the names they had
/// before 2026-12-29 is read as what it says.
#[test]
fn a_problem_in_fixed_point() {
    let dir = scratch("fixed");
    let (input, devices, out) = (dir.join("p.toml"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&input, problem("heat", "alpha = 0.2")).unwrap();
    std::fs::write(&devices, DEVICES.replace("class: cpu", "class: cpu, numeric: q15.16")).unwrap();
    dyne(&["partition", input.to_str().unwrap(), "--devices", devices.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    let bad = accepted(&out, "plan.json");
    assert!(bad.is_empty(), "{} changes accepted:\n{}", bad.len(), bad.join("\n"));
    let file = out.join("plan.json");
    let now = std::fs::read_to_string(&file).unwrap();
    let old = now.replace("\"bound\":", "\"bound_worked_out\":").replace("\"bound_guide\":", "\"bound\":");
    assert_ne!(old, now);
    std::fs::write(&file, &old).unwrap();
    verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));
    // the guide value taken for the bound
    let guide = |text: &str, name: &str| text.split(&format!("\"{name}\":\"")).nth(1).unwrap().split('"').next().unwrap().to_string();
    std::fs::write(&file, now.replace(&guide(&now, "bound"), &guide(&now, "bound_guide"))).unwrap();
    assert!(verify(&out).unwrap_err().to_json().contains("guarantees.fixed_point"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What the plan says of the loss of a device in its decisions is compared with its list of fallback plans.
#[test]
fn what_a_plan_says_of_the_loss_of_a_device_is_compared() {
    let dir = scratch("loss");
    let input = dir.join("p.toml");
    std::fs::write(&input, problem("heat", "alpha = 0.2")).unwrap();
    // (devices and options, whether a device has no plan, how many plans were made and for how many devices)
    for (k, (more, single, made, devices)) in [(&["--devices", "1"][..], true, 0, 1), (&["--devices", "3"], false, 3, 3), (&["--devices", "3", "--fallback-plans", "never"], false, 0, 3)].into_iter().enumerate() {
        let out = dir.join(format!("out{k}"));
        dyne(&[&["partition", input.to_str().unwrap(), "-o", out.to_str().unwrap()][..], more].concat());
        let file = out.join("plan.json");
        let good = std::fs::read_to_string(&file).unwrap();
        assert_eq!(good.contains("\"W_NO_FALLBACK\""), single, "{good}");
        verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let counted = format!("{{\"name\":\"fallback_plans\",\"value\":\"{made}\"}},{{\"name\":\"devices\",\"value\":\"{devices}\"}}");
        assert!(good.contains(&counted), "{good}");
        let mut changes = vec![
            good.replace(&counted, &counted.replacen(&format!("\"{made}\""), "\"2\"", 1)),
            good.replace(&counted, &counted.replace(&format!("\"devices\",\"value\":\"{devices}\""), "\"devices\",\"value\":\"7\"")),
        ];
        if single {
            changes.push(good.replace("\"W_NO_FALLBACK\"", "\"REQ-HEAL-2\""));
            changes.push(good.replace("{\"name\":\"count\",\"value\":\"1\"}", "{\"name\":\"count\",\"value\":\"2\"}"));
        } else {
            changes.push(good.replacen("\"rule\":\"REQ-HEAL-1\"", "\"rule\":\"W_NO_FALLBACK\"", 1));
        }
        for bad in changes {
            assert_ne!(bad, good);
            std::fs::write(&file, bad).unwrap();
            let e = verify(&out).expect_err("a changed statement").to_json();
            assert!(e.contains("REQ-HEAL-1") && e.contains("\"decisions\""), "{e}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A network file of the widths 6, 5, 4, with small weights.
fn network() -> Vec<u8> {
    let widths = [6u32, 5, 4];
    let layers: Vec<(u32, u32)> = widths.windows(2).map(|w| (w[0], w[1])).collect();
    let numbers: u32 = layers.iter().map(|(a, b)| (a + 1) * b).sum();
    let mut out = b"DYNM\x01\x00\x00\x00".to_vec();
    let mut head = vec![widths[0], layers.len() as u32, numbers, 0];
    head.extend(layers.iter().flat_map(|&(a, b)| [1, a, b, 1]));
    out.extend(head.iter().flat_map(|x| x.to_le_bytes()));
    out.extend((0..numbers).flat_map(|k| (f64::from(k % 7) / 8.0 - 0.375).to_le_bytes()));
    out
}

#[test]
fn a_network() {
    check("network", "m.dynm", &network(), &[]);
    check("network-healing", "m.dynm", &network(), &["--checkpoint-interval", "2"]);
}

#[test]
fn a_network_for_training() {
    check("training", "m.dynm", &network(), &["--task", "train", "--batch", "2", "--optimizer", "adam"]);
    check("training-healing", "m.dynm", &network(), &["--task", "train", "--batch", "2", "--optimizer", "adam", "--recovery", "rollback"]);
}

/// A chain of units that all exchange with one unit of a field that is the global component, given as a graph.
#[test]
fn a_graph_given_directly_with_a_global_component() {
    use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
    use dyne_split::rational::Rational;
    let r = |n: u128| Rational::new(n, 1).unwrap();
    let info = |s: u64, d: u64, bytes: u64| Coupling::new(s, d, Rational::ONE, Timescale::Seconds(r(1)), Kind::Info, bytes);
    let mut units: Vec<Unit> = (0..12).map(|u| Unit::new(u, 0, 1000, 100, r(100))).collect();
    units.push(Unit::new(12, 1, 1000, 100, r(10)));
    let mut global = Field::new(1, Reach::Global);
    global.role = FieldRole::Global;
    let mut couplings: Vec<Coupling> = (0..11).flat_map(|u| [info(u, u + 1, 8), info(u + 1, u, 8)]).collect();
    couplings.extend((0..12).flat_map(|u| [info(u, 12, 16), info(12, u, 24)]));
    let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 }), global], units, couplings).unwrap();
    check("graph", "g.dcg", dyne_split::dcg::to_text(&graph).as_bytes(), &[]);
}

/// An ONNX model that is not a chain of dense layers, for inference and for training.
#[test]
fn a_model_of_operators() {
    use common::*;
    let nodes = [node("MatMul", &["x", "w"], "h", &[]), node("Tanh", &["h"], "t", &[]), node("Add", &["t", "x"], "s", &[]), node("MatMul", &["s", "v"], "y", &[])];
    let constants = [tensor("w", &[4, 4], &numbers(1, 16), false), tensor("v", &[4, 2], &numbers(2, 8), false)];
    let bytes = model(&nodes, &constants, &[3, 4], false);
    check("operators", "m.onnx", &bytes, &[]);
    check("operators-train", "m.onnx", &bytes, &["--task", "train", "--optimizer", "momentum"]);
}

/// The settings of a training step are part of what the plan was made from: with others in `task.json` it is refused.
#[test]
fn a_training_plan_with_other_settings_of_its_step_is_refused() {
    use common::*;
    let dir = scratch("task");
    // four layers: with 4 segments other values are computed again than with 2
    let names: Vec<String> = (0..8).map(|k| if k == 0 { "x".to_string() } else { format!("v{k}") }).collect();
    let mut nodes: Vec<_> = (0..7).map(|k| if k % 2 == 0 { node("MatMul", &[&names[k], "w"], &names[k + 1], &[]) } else { node("Tanh", &[&names[k]], &names[k + 1], &[]) }).collect();
    nodes.push(node("MatMul", &[&names[7], "v"], "y", &[]));
    let constants = [tensor("w", &[4, 4], &numbers(1, 16), false), tensor("v", &[4, 2], &numbers(2, 8), false)];
    let devices = dir.join("device.yaml");
    std::fs::write(&devices, DEVICES).unwrap();
    let cases = [
        ("m.onnx", model(&nodes, &constants, &[1, 4], false), ["--optimizer", "adam", "--recompute", "4"], ("--recompute", "4", "2")),
        ("n.onnx", model(&nodes, &constants, &[1, 4], false), ["--optimizer", "adam", "--recompute", "4"], ("--optimizer", "adam", "momentum")),
        ("m.dynm", network(), ["--optimizer", "adam", "--batch", "2"], ("--batch", "2", "3")),
    ];
    for (name, bytes, options, (option, was, is)) in cases {
        let (input, out) = (dir.join(name), dir.join(format!("out-{name}")));
        std::fs::write(&input, bytes).unwrap();
        let args = [&["partition", input.to_str().unwrap(), "--devices", devices.to_str().unwrap(), "-o", out.to_str().unwrap(), "--task", "train"][..], &options].concat();
        dyne(&args);
        let said = verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert!(!said.contains("not made again"), "{said}");
        let file = out.join("task.json");
        let task = std::fs::read_to_string(&file).unwrap();
        let at = task.find(option).unwrap_or_else(|| panic!("{task}"));
        std::fs::write(&file, format!("{}{}", &task[..at], task[at..].replacen(&format!("\"{was}\""), &format!("\"{is}\""), 1))).unwrap();
        assert_ne!(std::fs::read_to_string(&file).unwrap(), task);
        let e = verify(&out).expect_err(option).to_json();
        assert!(e.contains("E_PLAN_INVALID") && e.contains("task.json"), "{e}");
    }
    // for inference the graph of an ONNX model is not made again, and the answer says so
    let out = dir.join("infer");
    dyne(&["partition", dir.join("m.onnx").to_str().unwrap(), "--devices", devices.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    assert!(verify(&out).unwrap().contains("graph.dcg was not made again from the ONNX model"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A conversion whose weights are cut out of the problem, and one that is trained.
#[test]
fn a_converted_model() {
    let data = ["--ai-mode", "structure-native", "--data-gen", "seed=1,count=16"];
    check("converted", "p.toml", &problem("heat", "alpha = 0.2"), &data);
    check("converted-trained", "p.toml", &problem("heat", "alpha = 0.2"), &[&data[..], &["--direct-conversion", "forbid", "--max-steps", "2", "--metric-threshold", "none"]].concat());
}

/// Files that belong together by their hashes, but not to this split: every one is refused.
#[test]
fn files_of_another_split_are_refused_though_their_hashes_agree() {
    use dyne_split::sha256::sha256_hex;
    let dir = scratch("files");
    let split = |name: &str, content: &[u8], devices: &str| {
        let (input, map, out) = (dir.join(format!("{name}.toml")), dir.join(format!("{name}.yaml")), dir.join(name));
        std::fs::write(&input, content).unwrap();
        std::fs::write(&map, devices).unwrap();
        dyne(&["partition", input.to_str().unwrap(), "--devices", map.to_str().unwrap(), "-o", out.to_str().unwrap()]);
        verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));
        out
    };
    let mcus = DEVICES.replace("class: cpu", "class: mcu");
    let refused = |out: &Path, change: &dyn Fn(&str) -> String, why: &str| {
        let file = out.join("plan.json");
        let good = std::fs::read_to_string(&file).unwrap();
        let bad = change(&good);
        assert_ne!(good, bad, "{why}");
        std::fs::write(&file, bad).unwrap();
        let e = verify(out).expect_err(why);
        assert!(e.to_json().contains(why), "{}", e.to_json());
        std::fs::write(&file, good).unwrap();
    };
    // (the plan's hash of the graph is that of its canonical text)
    let hash = |file: &str, bytes: &[u8]| match file {
        "graph.dcg" => dyne_split::dcg::sha256_hex(&dyne_split::dcg::from_text(std::str::from_utf8(bytes).unwrap()).unwrap()),
        _ => sha256_hex(bytes),
    };
    // puts `with` in place of `file`, and its hash in place of the old one
    let exchanged = |out: &Path, file: &str, with: &[u8], why: &str| {
        let (path, old) = (out.join(file), std::fs::read(out.join(file)).unwrap());
        assert_ne!(old, with, "{why}");
        std::fs::write(&path, with).unwrap();
        refused(out, &|plan| plan.replace(&hash(file, &old), &hash(file, with)), why);
        std::fs::write(&path, old).unwrap();
    };

    let heat = split("heat", &problem("heat", "alpha = 0.25"), DEVICES);
    // the graph of a problem with another coefficient
    let other = split("other", &problem("heat", "alpha = 0.125"), DEVICES);
    exchanged(&heat, "graph.dcg", &std::fs::read(other.join("graph.dcg")).unwrap(), "graph.dcg is not the graph of problem.toml");
    // a device of another class
    let map = std::fs::read_to_string(heat.join("device.yaml")).unwrap();
    exchanged(&heat, "device.yaml", map.replacen("class: cpu", "class: gpu", 1).as_bytes(), "resource.yaml is not what device.yaml gives");
    // the description of another part, and one that receives another unit
    let second = std::fs::read(heat.join("parts/part-0001.json")).unwrap();
    exchanged(&heat, "parts/part-0000.json", &second, "is not what the plan gives part 0");
    let first = std::fs::read_to_string(heat.join("parts/part-0000.json")).unwrap();
    let at = first.find("\"receive\":[").unwrap() + "\"receive\":[".len();
    exchanged(&heat, "parts/part-0000.json", format!("{}99,{}", &first[..at], &first[at..]).as_bytes(), "`interfaces` in parts/part-0000.json");
    // the part's own, with another solver than the plan's
    exchanged(&heat, "parts/part-0000.json", first.replace("\"solver\":\"classical\"", "\"solver\":\"neural\"").as_bytes(), "names the solver neural, and the plan classical");
    // the module of another part
    let boards = split("boards", &problem("heat", "alpha = 0.25"), &mcus);
    let module = boards.join("parts/part-0001.wasm");
    // (a build without the solver for microcontrollers makes no modules)
    if module.exists() {
        exchanged(&boards, "parts/part-0000.wasm", &std::fs::read(module).unwrap(), "the module is of part 1");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A warning is how a plan says that something is wrong with it: one that is missing, changed or added is refused.
#[test]
fn a_plan_without_its_warnings_is_refused() {
    let dir = scratch("warnings");
    let (input, devices, out) = (dir.join("p.toml"), dir.join("device.yaml"), dir.join("out"));
    // three units on devices whose speeds they cannot follow
    std::fs::write(&input, "[problem]\nkind = \"heat\"\ngrid = [3]\nspacing = 1\ndt = 0.1\nsteps = 4\n\n[coefficients]\nalpha = 0.2\n").unwrap();
    std::fs::write(&devices, DEVICES).unwrap();
    dyne(&["partition", input.to_str().unwrap(), "--devices", devices.to_str().unwrap(), "-o", out.to_str().unwrap()]);
    let file = out.join("plan.json");
    let good = std::fs::read_to_string(&file).unwrap();
    assert!(good.contains("\"W_IMBALANCE\""), "{good}");
    // a reason that states other bytes than its interface
    let at = good.find("{\"name\":\"bytes_a_to_b\",\"value\":\"").unwrap();
    std::fs::write(&file, format!("{}{}", &good[..at], good[at..].replacen("\"value\":\"", "\"value\":\"9", 1))).unwrap();
    let e = verify(&out).expect_err("a reason was changed");
    assert!(e.to_json().contains("REQ-SP-7 at interface 0"), "{}", e.to_json());
    for bad in [good.replace("\"W_IMBALANCE\"", "\"REQ-SP-6\""), good.replacen("\"REQ-SP-7\"", "\"W_STRONG_CUT\"", 1)] {
        std::fs::write(&file, bad).unwrap();
        let e = verify(&out).expect_err("a warning was changed");
        assert!(e.to_json().contains("the plan gives as the next reason"), "{}", e.to_json());
    }
    std::fs::write(&file, good).unwrap();
    verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));
    std::fs::remove_dir_all(&dir).unwrap();
}
