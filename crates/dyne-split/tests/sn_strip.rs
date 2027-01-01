//! A physics solver in place of one part of a message-passing model that keeps its weights (`dyne_split::sn::strip`, issue
//! #606): the other parts keep their bits, the part gives the solver's step, and the plan says what is left of the network.
//!
//! The model has seeded weights, so its answers mean nothing; what a trained one reaches is in
//! `docs/design/2027-01-01-solver-in-a-kept-model.md`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

#[allow(dead_code)]
mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{int_attr, int_tensor, model_with, node, str_attr, tensor, Input};
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::plan::PartitionPlan;
use dyne_split::sn::inherit::read_dir;
use dyne_split::sn::rows::{run, Block, Division, Options};

const SIDE: (usize, usize) = (12, 8);
const WIDTH: usize = 5;
/// The share of every neighbour in a new value.
const SHARE: f64 = 0.2;

/// The places with the coarse ones first: every third in both directions, joined with each other.
fn places() -> Vec<(usize, usize)> {
    let coarse: Vec<(usize, usize)> = (1..SIDE.1).step_by(4).flat_map(|y| (1..SIDE.0).step_by(4).map(move |x| (x, y))).collect();
    let rest = (0..SIDE.1).flat_map(|y| (0..SIDE.0).map(move |x| (x, y))).filter(|p| !coarse.contains(p)).collect::<Vec<_>>();
    coarse.into_iter().chain(rest).collect()
}

const COARSE: usize = 6;

/// `rounds` rounds: one product and `Tanh` per network, two columns in (the field, and one the solver does not know) and one out.
fn model(rounds: usize) -> Vec<u8> {
    let at = places();
    let n = at.len();
    let mut edges: Vec<(i64, i64)> = Vec::new();
    for (to, &(x, y)) in at.iter().enumerate() {
        for (from, &(a, b)) in at.iter().enumerate() {
            let d = x.abs_diff(a) + y.abs_diff(b);
            if d == 1 || (d == 4 && (x == a || y == b) && to < COARSE && from < COARSE) {
                edges.push((from as i64, to as i64));
            }
        }
    }
    let (from, to): (Vec<i64>, Vec<i64>) = edges.into_iter().unzip();
    let mut constants = vec![
        int_tensor("from", &[from.len()], &from),
        int_tensor("to", &[to.len()], &to),
        int_tensor("at", &[to.len(), 1], &to),
        tensor("zeros", &[n, WIDTH], &vec![0.0; n * WIDTH], false),
    ];
    let mut nodes: Vec<Vec<u8>> = Vec::new();
    let mut weights = |dims: [usize; 2]| {
        let name = format!("w{}", constants.len());
        constants.push(tensor(&name, &dims, &common::numbers_in(constants.len() as u64, dims[0] * dims[1], -0.7, 0.7), false));
        name
    };
    let mut op = |kind: &str, inputs: &[&str], attrs: &[Vec<u8>]| {
        let out = format!("v{}", nodes.len());
        nodes.push(node(kind, inputs, &out, attrs));
        out
    };
    let mut h = op("MatMul", &["x", &weights([2, WIDTH])], &[]);
    let axis = |a| [int_attr("axis", a)];
    for _ in 0..rounds {
        let (a, b) = (op("Gather", &[&h, "from"], &axis(0)), op("Gather", &[&h, "to"], &axis(0)));
        let m = op("Concat", &[&a, &b], &axis(1));
        let m = op("MatMul", &[&m, &weights([2 * WIDTH, WIDTH])], &[]);
        let m = op("Tanh", &[&m], &[]);
        let s = op("ScatterND", &["zeros", "at", &m], &[str_attr("reduction", "add")]);
        let u = op("Concat", &[&h, &s], &axis(1));
        let u = op("MatMul", &[&u, &weights([2 * WIDTH, WIDTH])], &[]);
        let u = op("Tanh", &[&u], &[]);
        h = op("Add", &[&h, &u], &[]);
    }
    let y = op("MatMul", &[&h, &weights([WIDTH, 1])], &[]);
    model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(n), Some(2)] }], &[&y], false, 18)
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn dyne(args: &[&str]) -> Result<String, String> {
    let o = Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).replace('\r', "");
    if o.status.success() { Ok(text(&o.stdout)) } else { Err(text(&o.stderr)) }
}

/// The converted model in `dir/out`, and the files that go with the solver.
fn converted(name: &str, rounds: usize, more: &[&str]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-strip-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    std::fs::write(dir.join("m.onnx"), model(rounds)).unwrap();
    let at = places();
    write("places.txt", &at.iter().enumerate().map(|(k, (x, y))| format!("place {k} {} {} 0\n", *x as f64 * 0.1, *y as f64 * 0.1)).collect::<String>());
    write("heat.toml", &format!("[problem]\nkind = \"heat\"\ngrid = [{}, {}]\nspacing = 0.1\ndt = {}\nsteps = 1\n\n[coefficients]\nalpha = 1\n", SIDE.0, SIDE.1, SHARE * 0.01));
    write("values.txt", "input 0 0 0 10 300  # kelvin\noutput 0 0 0 0.5 change\n");
    let sample = |k: u64| common::numbers_in(k, 2 * at.len(), -1.0, 1.0).iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(" ") + "\n";
    write("data.txt", &(0..8).map(sample).collect::<String>());
    let at = |f: &str| dir.join(f).to_str().unwrap().to_string();
    let (m, p, o) = (at("m.onnx"), at("places.txt"), at("out"));
    dyne(&[&["partition", &m, "--ai-mode", "structure-native", "--convert-mode", "inherit", "--places-file", &p, "--representatives", "6", "--devices", "4", "-o", &o][..], more].concat()).unwrap();
    dir
}

fn replace(dir: &Path, part: &str) -> Result<String, String> {
    let at = |f: &str| dir.join(f).to_str().unwrap().to_string();
    dyne(&["replace", &at("out"), "--part", part, "--solver", &at("heat.toml"), "--values", &at("values.txt"), "--data", &at("data.txt")])
}

fn plan(dir: &Path) -> PartitionPlan {
    PartitionPlan::from_json(&std::fs::read_to_string(dir.join("out/plan.json")).unwrap()).unwrap()
}

#[test]
fn the_other_parts_keep_their_bits_and_the_part_gives_the_solvers_step() {
    for part in 0..4usize {
        let dir = converted(&format!("bits-{part}"), 2, &[]);
        let before = plan(&dir);
        let text = replace(&dir, &part.to_string()).unwrap();
        assert!(text.contains("keep their values bit for bit") && text.contains("one_minus_relative_l2: 0.9999") && !text.contains("whole part"), "{text}");
        dyne(&["verify", s(&dir.join("out"))]).unwrap();
        // the plan: the strip is part of the network, the solver is named, one small message more, still all four conditions
        let after = plan(&dir);
        let (strip, sent) = (after.parts[part].strip.unwrap(), |p: &PartitionPlan| p.traffic.per_inference.unwrap());
        assert!(strip.rounds == 2 && strip.work > 0 && strip.work < strip.work_before && after.parts[part].solver == "hybrid");
        assert_eq!((&*after.kind, sent(&after).summary, sent(&after).correction), ("structure_native", sent(&before).summary, sent(&before).correction));
        assert!(after.guarantees.conversion.is_none() && after.guarantees.task_metric.is_some());
        let text = dyne(&["run", s(&dir.join("out")), "--verify-single"]).unwrap();
        assert!(text.contains(&format!("a solver gives the outputs of part {part}")) && text.contains("as without the solver: yes"), "{text}");

        let (_, program, division) = read_dir(&dir.join("out")).unwrap();
        let n = places().len();
        let x = Block { dims: vec![n, 2], data: common::numbers_in(77, 2 * n, -1.0, 1.0).iter().map(|&v| v as f32).collect() };
        let network = Division { solved: Vec::new(), ..division.clone() };
        let (with, counted) = run(&program, &division, std::slice::from_ref(&x), Options::default()).unwrap();
        let (without, _) = run(&program, &network, std::slice::from_ref(&x), Options::default()).unwrap();
        // what the plan counts is what was sent
        assert_eq!(4 * counted.between.values().sum::<u64>(), sent(&after).interface);
        assert!(sent(&after).interface > sent(&before).interface);
        // the step, written out here: insulated edges, and the change of the temperature over 0.5 kelvin
        let at = places();
        let own = &division.parts[part].rows[program.shape_of(0).0];
        let mut differs = 0;
        for (v, &(px, py)) in at.iter().enumerate() {
            if own.binary_search(&(v as u32)).is_err() {
                assert_eq!(with[0].data[v].to_bits(), without[0].data[v].to_bits(), "vertex {v}");
                continue;
            }
            let t = |v: usize| 300.0 + 10.0 * f64::from(x.data[2 * v]);
            let flow: f64 = at.iter().enumerate().filter(|(_, &(a, b))| px.abs_diff(a) + py.abs_diff(b) == 1).map(|(w, _)| SHARE * (t(w) - t(v))).sum();
            // (temperatures near 300 in 32 bits are known to 3e-5)
            assert!((f64::from(with[0].data[v]) - flow / 0.5).abs() < 2e-4, "vertex {v}: {} and {}", with[0].data[v], flow / 0.5);
            differs += usize::from(with[0].data[v] != without[0].data[v]);
        }
        assert!(differs > own.len() / 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn with_many_rounds_the_strip_is_the_whole_part_and_the_command_says_so() {
    let dir = converted("whole", 9, &[]);
    let text = replace(&dir, "0").unwrap();
    let strip = plan(&dir).parts[0].strip.unwrap();
    assert_eq!(strip.vertices as usize, text_number(&text, "of the part's "));
    assert!(strip.work * 100 > strip.work_before * 75, "{strip:?}");
    assert!(text.contains(&format!("reaches the whole part, and only work after the last exchanges is saved: {} of {} operations", strip.work, strip.work_before)), "{text}");
    std::fs::remove_dir_all(&dir).unwrap();
}

fn text_number(text: &str, after: &str) -> usize {
    text.split(after).nth(1).unwrap().split(' ').next().unwrap().parse().unwrap()
}

#[test]
fn two_parts_can_have_solvers() {
    let dir = converted("two", 2, &[]);
    replace(&dir, "0").unwrap();
    replace(&dir, "3").unwrap();
    assert!(replace(&dir, "3").unwrap_err().contains("has a solver already"));
    dyne(&["verify", s(&dir.join("out"))]).unwrap();
    let text = dyne(&["run", s(&dir.join("out")), "--verify-single"]).unwrap();
    assert!(text.contains("of part 0, 3") && text.contains("as without the solver: yes"), "{text}");
    // an input of a file is taken as it is
    let x = Tensor::new(Dtype::F32, vec![places().len(), 2], vec![0.25; 2 * places().len()]).unwrap();
    std::fs::create_dir_all(dir.join("in")).unwrap();
    std::fs::write(dir.join("in/input_0.pb"), x.to_bytes()).unwrap();
    dyne(&["run", s(&dir.join("out")), "--inputs", s(&dir.join("in")), "--outputs", s(&dir.join("res"))]).unwrap();
    // an even field does not change
    let y = Tensor::from_file(dir.join("res/output_0.pb")).unwrap();
    let (_, program, division) = read_dir(&dir.join("out")).unwrap();
    assert!([0, 3].iter().flat_map(|&p: &usize| &division.parts[p].rows[program.shape_of(0).0]).all(|&v| y.data[v as usize].abs() < 2e-4));
    // converted again into the same directory: nothing of the solvers stays
    let at = |f: &str| dir.join(f).to_str().unwrap().to_string();
    dyne(&["partition", &at("m.onnx"), "--ai-mode", "structure-native", "--convert-mode", "inherit", "--places-file", &at("places.txt"), "--representatives", "6", "--devices", "4", "-o", &at("out")]).unwrap();
    assert!(!dir.join("out/replaced.json").exists() && !dir.join("out/replaced").exists());
    dyne(&["verify", &at("out")]).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// In the real-time mode the solver's neighbours can be late like every other message.
#[test]
fn a_part_with_a_solver_goes_on_with_late_messages() {
    let dir = converted("late", 2, &["--mode", "realtime", "--rate-hz", "10"]);
    replace(&dir, "1").unwrap();
    dyne(&["verify", s(&dir.join("out"))]).unwrap();
    let run = |delay: &str| {
        std::fs::write(dir.join("runtime.yaml"), format!("message_delay_s: {delay}\n")).unwrap();
        dyne(&["run", s(&dir.join("out")), "--runtime", s(&dir.join("runtime.yaml")), "--steps", "12"]).unwrap()
    };
    let text = run("0.00001");
    assert!(text.contains("mean 0e0, largest 0e0"), "{text}");
    let text = run("0.15");
    assert!(text.contains("up to 1 steps old") && !text.contains("mean 0e0"), "{text}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn what_does_not_fit_is_refused_and_a_changed_file_is_found() {
    let dir = converted("refused", 2, &[]);
    let out = dir.join("out");
    let untouched = std::fs::read(out.join("plan.json")).unwrap();
    let with = |file: &str, text: &str| {
        let old = std::fs::read_to_string(dir.join(file)).unwrap();
        std::fs::write(dir.join(file), text).unwrap();
        let e = replace(&dir, "1").unwrap_err();
        std::fs::write(dir.join(file), old).unwrap();
        e
    };
    for (text, what) in [
        ("output 0 0 0\n", "starts with `input`"),
        ("input 0 0 0\n", "starts with `output`"),
        ("input 0 0 2\noutput 0 0 0\n", "no column 2 in input 0"),
        ("input 0 0 0 0\noutput 0 0 0\n", "the factor is zero"),
        ("input 1 0 0\n", "has 1 values per place"),
        ("input 0 0 0\ninput 0 0 1\n", "a second time"),
        ("input 0 0 0 1 2 change\n", "expected `input"),
    ] {
        let e = with("values.txt", text);
        assert!(e.contains("E_BAD_INPUT") && e.contains(what), "{text}: {e}");
    }
    let heat = std::fs::read_to_string(dir.join("heat.toml")).unwrap();
    // another grid: as many places elsewhere, and another number of them
    assert!(with("heat.toml", &heat.replace("[12, 8]", "[8, 12]")).contains("E_INTERFACE_MISMATCH"));
    assert!(with("heat.toml", &heat.replace("[12, 8]", "[12, 9]")).contains("E_INTERFACE_MISMATCH"));
    // a wave has two values per place, and the model gives one
    assert!(with("heat.toml", &heat.replace("\"heat\"", "\"wave\"").replace("alpha = 1", "c = 1")).contains("E_BAD_INPUT"));
    let at = |f: &str| dir.join(f).to_str().unwrap().to_string();
    let e = dyne(&["replace", s(&out), "--part", "1", "--solver", &at("heat.toml"), "--values", &at("values.txt")]).unwrap_err();
    assert!(e.contains("--data"), "{e}");
    assert!(replace(&dir, "9").unwrap_err().contains("there are 4 parts"));
    assert_eq!(std::fs::read(out.join("plan.json")).unwrap(), untouched);
    assert!(!out.join("replaced.json").exists());

    replace(&dir, "1").unwrap();
    for (file, from, to) in [("replaced/0000.toml", "alpha = 1", "alpha = 0.5"), ("replaced/0000.values", "0.5", "0.6"), ("replaced.json", "\"part\":1", "\"part\":2")] {
        let good = std::fs::read_to_string(out.join(file)).unwrap();
        assert!(good.contains(from), "{good}");
        std::fs::write(out.join(file), good.replace(from, to)).unwrap();
        for command in ["verify", "run"] {
            let e = dyne(&[command, s(&out)]).unwrap_err();
            assert!(e.contains("E_PLAN_INVALID"), "{command} {file}: {e}");
        }
        std::fs::write(out.join(file), good).unwrap();
    }
    std::fs::remove_file(out.join("replaced.json")).unwrap();
    assert!(dyne(&["run", s(&out)]).unwrap_err().contains("E_PLAN_INVALID"));
    std::fs::remove_dir_all(&dir).unwrap();
}
