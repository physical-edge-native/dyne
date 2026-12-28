//! `dyne partition --ai-mode structure-native` (`dyne_split::sn::command`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::path::{Path, PathBuf};

use dyne_split::commands::main;
use dyne_split::sn::command;

#[allow(dead_code)]
mod common;

const HEAT: &str = "\
[problem]
kind = \"heat\"
grid = [6, 4]
spacing = 0.05
dt = 0.001
steps = 4

[coefficients]
alpha = 0.5
";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-command-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> Result<String, dyne_split::error::SplitError> {
    main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn a_heat_problem_is_converted_by_the_command_and_its_output_is_complete() {
    let dir = scratch("heat");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let out = dir.join("out");
    let base = ["partition", s(&heat), "--devices", "2", "--ai-mode", "structure-native", "--data-gen", "seed=3,count=32,distribution=uniform"];
    let with = |more: &[&str], to: &Path| -> Vec<String> { base.iter().chain(more).chain(&["-o", s(to)]).map(|a| a.to_string()).collect() };
    let text = main(&with(&[], &out)).unwrap();
    assert!(text.contains("kind structure_native") && text.contains("weights cut out of the Jacobian"), "{text}");
    let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
    assert!(plan.contains("\"kind\":\"structure_native\""));
    assert!(plan.contains("\"solver\":\"classical\""));
    assert!(plan.contains("\"equivalence\":{\"kind\":\"task_metric\""));
    for file in ["parts/part-0000.json", "parts/part-0000.weights.json", "parts/part-0001.json", "global.json", "neighbors.json", "resource.yaml", "device.yaml", "graph.dcg", "problem.toml"] {
        assert!(out.join(file).is_file(), "{file}");
    }
    // the same command again gives the same bytes
    let again = dir.join("again");
    main(&with(&[], &again)).unwrap();
    for file in ["plan.json", "parts/part-0001.weights.json", "global.json", "neighbors.json"] {
        assert_eq!(std::fs::read(out.join(file)).unwrap(), std::fs::read(again.join(file)).unwrap(), "{file}");
    }
    // the options of 24.5: each one changes what it names
    let other = dir.join("other");
    let text = main(&with(&["--global", "forbid", "--halo", "1", "--rounds", "1", "--summary-dim", "4", "--metric-threshold", "0.5", "--max-steps", "10", "--direct-conversion", "allow"], &other)).unwrap();
    assert!(text.contains("kind distributed") && text.contains("global model: none"), "{text}");
    let plan = std::fs::read_to_string(other.join("plan.json")).unwrap();
    assert!(plan.contains("\"global\":null") && plan.contains("\"threshold\":\"1/2\"") && plan.contains("\"global_model\":false"));
    assert!(!other.join("global.json").exists());
    // both outputs pass the plan's own check against the files next to it
    for d in [&out, &other] {
        run(&["verify", s(d)]).unwrap();
    }
    // without a threshold the value is recorded and nothing fails on it
    let free = dir.join("free");
    let text = main(&with(&["--direct-conversion", "forbid", "--max-steps", "2", "--metric-threshold", "none"], &free)).unwrap();
    assert!(text.contains("(threshold none), 2 training steps"), "{text}");
    assert!(std::fs::read_to_string(free.join("plan.json")).unwrap().contains("\"threshold\":null"));
    // a threshold out of reach of one training step
    let e = main(&with(&["--direct-conversion", "forbid", "--max-steps", "1", "--metric-threshold", "0.999999999"], &dir.join("no"))).unwrap_err();
    assert_eq!(e.code.as_str(), "E_TASK_METRIC");
    assert!(!dir.join("no").exists());
    // a target that travels two places per step, read by a model that reads one
    let e = main(&with(&["--target", "kind=wave,c=2,dt=1,spacing=1"], &dir.join("no"))).unwrap_err();
    assert_eq!(e.code.as_str(), "E_RECEPTIVE_FIELD");
    // the heat step keeps the total, so fed its own output its gain is not shown to be below 1
    let e = main(&with(&["--recurrent"], &dir.join("no"))).unwrap_err();
    assert_eq!(e.code.as_str(), "E_STABILITY_UNVERIFIED");
    main(&with(&["--recurrent", "--allow-unverified"], &dir.join("unverified"))).unwrap();
    assert!(std::fs::read_to_string(dir.join("unverified/plan.json")).unwrap().contains("\"status\":\"unverified\",\"method\":\"small_gain\""));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wrong_options_are_named() {
    let dir = scratch("wrong");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let out = dir.join("out");
    let sn = ["partition", s(&heat), "--devices", "2", "--ai-mode", "structure-native", "-o", s(&out)];
    for (more, place) in [
        (vec!["--global", "maybe"], "--global"),
        (vec!["--direct-conversion", "yes"], "--direct-conversion"),
        (vec!["--data-gen", "seed=1"], "--data-gen"),
        (vec!["--data-gen", "count=8,colour=red"], "--data-gen"),
        (vec!["--neighbors", "nearest"], "neighbors"),
        (vec!["--halo", "0"], "halo"),
        (vec!["--target", "kind=wave,c=2"], "--target"),
        (vec!["--places", "6x4"], "--places"),
        (vec!["--data", "a.txt", "--data-gen", "count=8"], "--data-gen"),
    ] {
        let args: Vec<&str> = sn.iter().copied().chain(more.iter().copied()).collect();
        let e = run(&args).unwrap_err();
        assert_eq!(e.code.as_str(), "E_BAD_INPUT", "{more:?}");
        assert!(e.to_json().contains(place), "{more:?}: {}", e.to_json());
    }
    // the conversion's options without the conversion
    let e = run(&["partition", s(&heat), "--devices", "2", "--halo", "2", "-o", s(&out)]).unwrap_err();
    assert_eq!(e.code.as_str(), "E_BAD_INPUT");
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stand-in for a model run elsewhere: an image of 1 colour and 4 by 4 pixels in; one value per pixel near 1
/// and one number for the whole image near 500 out. Stored as such a model stores them.
fn recorded(samples: usize) -> String {
    let x = common::numbers_in(5, samples * 16, -1.0, 1.0);
    let mut text = String::new();
    for x in x.chunks_exact(16) {
        let mean = x.iter().sum::<f64>() / 16.0;
        let y = x.iter().map(|v| 1.0 + 0.5 * v.tanh()).chain([500.0 + 40.0 * mean]);
        text += &x.iter().copied().chain(y).map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ");
        text.push('\n');
    }
    text
}

const IMAGE: &str = "input image 1 4 4 2   # 2 by 2 patches\noutput image 1 4 4 2\noutput none 1\n";

/// An ONNX file of one node with an unknown operator, one 32-bit input `x` and one output `y` of these shapes.
fn declaring(x: &[u8], y: Option<&[u8]>) -> Vec<u8> {
    fn field(number: u8, content: &[u8]) -> Vec<u8> {
        assert!(content.len() < 128);
        [&[number << 3 | 2, content.len() as u8], content].concat()
    }
    let value = |name: &str, shape: Option<&[u8]>| {
        let dims: Vec<u8> = shape.unwrap_or(&[]).iter().flat_map(|&d| field(1, &[8, d])).collect();
        let shape = if shape.is_some() { field(2, &dims) } else { Vec::new() };
        [field(1, name.as_bytes()), field(2, &field(1, &[&[8, 1][..], &shape].concat()))].concat()
    };
    let node = common::node("NoSuchOperator", &["x"], "y", &[]);
    field(7, &[field(1, &node), field(11, &value("x", Some(x))), field(12, &value("y", y))].concat())
}

#[test]
fn an_onnx_model_is_converted_by_the_command_from_recorded_pairs() {
    let dir = scratch("onnx");
    // only the file's numbers of inputs and outputs are read: here 16 inputs and 17 outputs
    let join = common::node("Concat", &["x", "c"], "y", &[common::int_attr("axis", 1)]);
    let onnx = common::model_with(&[common::node("Tanh", &["x"], "t", &[]), join], &[common::tensor("c", &[1, 1], &[1.0], false)], &[common::Input { name: "x", int: false, dims: &[Some(1), Some(16)] }], &["y"], false, 17);
    let (model, elements, data, out) = (dir.join("m.onnx"), dir.join("elements.txt"), dir.join("pairs.txt"), dir.join("out"));
    std::fs::write(&model, onnx).unwrap();
    std::fs::write(&elements, IMAGE).unwrap();
    std::fs::write(&data, recorded(40)).unwrap();
    let base = ["partition", s(&model), "--devices", "2", "--ai-mode", "structure-native", "--metric-threshold", "none", "--max-steps", "60", "-o", s(&out)];
    let with = |more: &[&str]| run(&base.iter().chain(more).copied().collect::<Vec<_>>());
    let text = with(&["--places", "2x2", "--elements-file", s(&elements), "--data", s(&data)]).unwrap();
    assert!(text.contains("kind structure_native") && text.contains("threshold none), 60 training steps"), "{text}");
    assert!(std::fs::read_to_string(out.join("plan.json")).unwrap().contains("\"kind\":\"structure_native\""));
    // the same from the declarations of the inputs and outputs alone: an operator nobody knows is no hindrance,
    // and every part gets the same bytes
    let strange = dir.join("strange.onnx");
    std::fs::write(&strange, declaring(&[1, 16], Some(&[17]))).unwrap();
    let settings = dyne_split::commands::PartitionSettings { ai_mode: "structure-native".to_string(), ..Default::default() };
    let devices = dyne_split::device_map::DeviceMapInput::from_nodes(2).unwrap();
    let options = [("--places", "2x2"), ("--elements-file", s(&elements)), ("--data", s(&data)), ("--metric-threshold", "none"), ("--max-steps", "60")];
    let other = dir.join("other");
    let convert = |path: &Path, options: &[(&str, &str)], settings: &dyne_split::commands::PartitionSettings| command::from_onnx_file(path, options, &[], &devices, settings, &other);
    assert!(convert(&strange, &options, &settings).unwrap().unwrap().contains("kind structure_native"));
    for file in ["parts/part-0001.weights.json", "global.json", "layout.json"] {
        assert_eq!(std::fs::read(out.join(file)).unwrap(), std::fs::read(other.join(file)).unwrap(), "{file}");
    }
    assert!(std::fs::read_to_string(other.join("original.json")).unwrap().contains("\"outputs\":17"));
    // not asked for: another way to split, another kind of file, no recorded pairs
    assert_eq!(convert(&strange, &options, &Default::default()).unwrap(), None);
    assert_eq!(convert(&elements, &options, &settings).unwrap(), None);
    assert_eq!(convert(&strange, &options[..2], &settings).unwrap(), None);
    // a file that does not say how many outputs it has, or whose numbers are not the pairs'
    std::fs::write(&strange, declaring(&[1, 16], None)).unwrap();
    assert_eq!(convert(&strange, &options, &settings).unwrap_err().code.as_str(), "E_DYNAMIC_SHAPE");
    std::fs::write(&strange, declaring(&[1, 15], Some(&[17]))).unwrap();
    assert_eq!(convert(&strange, &options, &settings).unwrap_err().code.as_str(), "E_BAD_INPUT");
    // without its places, or without the recorded outputs, it is refused
    for (more, place) in [
        (vec!["--elements-file", s(&elements), "--data", s(&data)], "--places"),
        (vec!["--places", "2x2", "--data", s(&data)], "places"),
        (vec!["--places", "2x2", "--elements-file", s(&elements), "--data-gen", "count=8"], "data"),
    ] {
        let e = with(&more).unwrap_err();
        assert_eq!(e.code.as_str(), "E_BAD_INPUT", "{more:?}");
        assert!(e.to_json().contains(place), "{more:?}: {}", e.to_json());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_recorded_model_needs_no_file_and_its_outputs_may_differ_in_size() {
    use dyne_split::device_map::DeviceMapInput;
    use dyne_split::num::Format;
    use dyne_split::sn::{data::one_minus_relative_l2, train::OutputScale};
    let dir = scratch("recorded");
    let (elements, data) = (dir.join("elements.txt"), dir.join("pairs.txt"));
    std::fs::write(&elements, IMAGE).unwrap();
    std::fs::write(&data, recorded(80)).unwrap();
    let option = |steps: &'static str| {
        let (e, d) = (s(&elements).to_string(), s(&data).to_string());
        move |name: &str| match name {
            "--places" => Some("2x2".to_string()),
            "--elements-file" => Some(e.clone()),
            "--data" => Some(d.clone()),
            "--metric-threshold" => Some("none".to_string()),
            "--max-steps" => Some(steps.to_string()),
            _ => None,
        }
    };
    let devices = DeviceMapInput::from_nodes(2).unwrap();
    let convert = |steps: &'static str| {
        let arguments = command::arguments(&option(steps), &|_| false).unwrap();
        command::partition_recorded(Format::F32, &devices, &arguments, &Default::default()).unwrap()
    };
    let c = convert("300");
    // the output layers start at the training data's means, so the number near 500 is not out of reach, and
    // both kinds of output follow the input better than any constant does
    let held: Vec<Vec<f64>> = recorded(80).lines().skip(70).map(|l| l.split(' ').map(|w| w.parse().unwrap()).collect()).collect();
    let all: Vec<Vec<f64>> = recorded(80).lines().take(70).map(|l| l.split(' ').skip(16).map(|w| w.parse().unwrap()).collect()).collect();
    let got: Vec<Vec<f64>> = held.iter().map(|r| c.run_original(&r[..16]).unwrap()).collect();
    let mean: Vec<f64> = (0..17).map(|o| all.iter().map(|y| y[o]).sum::<f64>() / 70.0).collect();
    for range in [0..16, 16..17] {
        let want: Vec<Vec<f64>> = held.iter().map(|r| r[16..][range.clone()].to_vec()).collect();
        let ours: Vec<Vec<f64>> = got.iter().map(|y| y[range.clone()].to_vec()).collect();
        let constant = vec![mean[range.clone()].to_vec(); want.len()];
        let (a, b) = (one_minus_relative_l2(&ours, &want), one_minus_relative_l2(&constant, &want));
        assert!(1.0 - a < 0.7 * (1.0 - b), "{range:?}: {a} against {b}");
    }
    // the same call gives the same bytes
    assert_eq!(convert("30").artifacts, convert("30").artifacts);
    // the scale: the mean and the deviation of each value of a place over places and samples, and of the rest
    let scale = OutputScale::of(Format::F64, &[vec![1.0, 10.0, 3.0, 10.0, 7.0], vec![1.0, 10.0, 3.0, 10.0, 9.0]], 2, 2);
    assert_eq!((scale.place, scale.free), (vec![(2.0, 1.0), (10.0, 0.0)], vec![(8.0, 1.0)]));
    // what is required is named
    for missing in ["--places", "--elements-file", "--data"] {
        let all = option("1");
        let arguments = command::arguments(&|n: &str| if n == missing { None } else { all(n) }, &|_| false).unwrap();
        let e = command::partition_recorded(Format::F32, &devices, &arguments, &Default::default()).unwrap_err();
        assert!(e.code.as_str() == "E_BAD_INPUT" && e.to_json().contains(missing), "{}", e.to_json());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_places_of_elements_are_read_from_text() {
    use dyne_split::sn::Elements;
    let e = Elements::from_text("# two inputs\ninput image 1 2 4 2\ninput none 1\n\noutput places 0 2 3 # vertices\n").unwrap();
    assert_eq!(e.inputs, [0, 0, 1, 1, 0, 0, 1, 1].map(Some).into_iter().chain([None]).collect::<Vec<_>>());
    assert_eq!(e.outputs, [0, 0, 0, 1, 1, 1].map(Some));
    for wrong in ["x none 1", "input", "input none", "input none -1", "input none 0", "input image 1 3 4 2", "input image 1 4 4", "output places 0 2", "output places 0 99999999 99999999", "input places 18446744073709551615 2 1"] {
        let e = Elements::from_text(&format!("input none 1\n{wrong}\n")).unwrap_err();
        assert!(e.code.as_str() == "E_BAD_INPUT" && e.to_json().contains("line 2"), "{wrong}: {}", e.to_json());
    }
}

/// The output of a conversion holds what it was made from, so `dyne replace` can make it again and put a step of
/// the heat solver in place of a part's small model; replacements add up, and files named by options are kept.
#[test]
fn a_part_of_a_converted_directory_is_replaced_by_the_heat_solver() {
    let dir = scratch("replace-converted");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let out = dir.join("out");
    let options = ["--devices", "2", "--ai-mode", "structure-native", "--data-gen", "seed=3,count=16", "--direct-conversion", "forbid", "--max-steps", "3", "--metric-threshold", "none"];
    let mut args = vec!["partition", s(&heat), "-o", s(&out)];
    args.extend(options);
    run(&args).unwrap();
    let read = |name: &str| std::fs::read_to_string(out.join(name)).unwrap();
    let (plan, other) = (read("plan.json"), read("parts/part-0001.weights.json"));
    // the input's own file need not be there any more
    let solver = dir.join("solver.toml");
    std::fs::rename(&heat, &solver).unwrap();
    let text = run(&["replace", s(&out), "--part", "0", "--solver", s(&solver)]).unwrap();
    assert!(text.starts_with("part 0: the small model replaced"), "{text}");
    assert_ne!(read("plan.json"), plan);
    assert!(read("parts/part-0000.weights.json").contains("\"solver\":\"classical\""));
    assert_eq!(read("parts/part-0001.weights.json"), other);
    run(&["verify", s(&out)]).unwrap();
    // the second replacement builds on the first
    run(&["replace", s(&out), "--part", "1", "--solver", s(&solver)]).unwrap();
    run(&["verify", s(&out)]).unwrap();
    assert!(read("parts/part-0000.weights.json").contains("\"solver\":\"classical\"") && read("parts/part-0001.weights.json").contains("\"solver\":\"classical\""));
    assert!(read("conversion.json").contains("\"replaced\":[[0,\"conversion/solver-0000.toml\"],[1,\"conversion/solver-0001.toml\"]]"), "{}", read("conversion.json"));
    // refused, with nothing changed: another grid, a network, no such part, a plan the options do not give
    let (now, small, net) = (read("plan.json"), dir.join("small.toml"), dir.join("nn.dynm"));
    std::fs::write(&small, "[problem]\nkind = \"heat\"\ngrid = [3]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n[coefficients]\nalpha = 0.5\n").unwrap();
    std::fs::write(&net, b"DYNM").unwrap();
    for (solver, part, code) in [(&small, "0", "E_INTERFACE_MISMATCH"), (&net, "0", "E_MODE_UNSUPPORTED"), (&solver, "2", "E_BAD_INPUT")] {
        assert_eq!(run(&["replace", s(&out), "--part", part, "--solver", s(solver)]).unwrap_err().code.as_str(), code);
        assert_eq!(read("plan.json"), now);
    }
    std::fs::write(out.join("conversion.json"), read("conversion.json").replace("seed=3", "seed=4")).unwrap();
    assert_eq!(run(&["replace", s(&out), "--part", "0", "--solver", s(&solver)]).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    // the files the options name, the data and the device map, are kept: the originals may be gone
    let (map, data) = (dir.join("map.yaml"), dir.join("inputs.txt"));
    let rows: Vec<String> = common::numbers_in(7, 16 * 24, -1.0, 1.0).chunks(24).map(|x| x.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ")).collect();
    std::fs::write(&data, rows.join("\n")).unwrap();
    std::fs::write(&map, "networks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    let from_file = dir.join("from-file");
    let mut args = vec!["partition", s(&solver), "--devices", s(&map), "-o", s(&from_file)];
    args.extend(options[2..].iter().map(|&o| match o {
        "--data-gen" => "--data",
        "seed=3,count=16" => s(&data),
        o => o,
    }));
    run(&args).unwrap();
    std::fs::remove_file(&map).unwrap();
    std::fs::remove_file(&data).unwrap();
    run(&["replace", s(&from_file), "--part", "1", "--solver", s(&solver)]).unwrap();
    run(&["verify", s(&from_file)]).unwrap();
    // the output of an exact split is not a converted model
    let exact = dir.join("exact");
    run(&["partition", s(&solver), "--devices", "2", "-o", s(&exact)]).unwrap();
    assert_eq!(run(&["replace", s(&exact), "--part", "0", "--solver", s(&solver)]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The output of a conversion is read back and run split: every part on its own values and what it received, the
/// global model on the summaries, equal to the model in one memory bit for bit.
#[test]
fn a_converted_directory_is_run_split() {
    let dir = scratch("run-converted");
    let start: Vec<f64> = common::numbers_in(9, 24, 0.0, 1.0);
    let bytes: Vec<u8> = start.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join("start.f64"), &bytes).unwrap();
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, format!("{HEAT}\n[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&bytes))).unwrap();
    let base = ["partition", s(&heat), "--devices", "3", "--ai-mode", "structure-native", "--data-gen", "seed=3,count=16"];
    let difference = |t: &str| t.split("from the original model: ").nth(1).unwrap().lines().next().unwrap().parse::<f64>().unwrap();
    // cut out of the solver; trained and shared; trained with a part replaced by the solver; without a global model
    let trained = ["--direct-conversion", "forbid", "--max-steps", "5", "--metric-threshold", "none"];
    for (name, more) in [("cut", &[][..]), ("trained", &trained[..]), ("replaced", &trained[..]), ("without", &["--global", "forbid"][..])] {
        let out = dir.join(name);
        run(&[&base[..], more, &["-o", s(&out)]].concat()).unwrap();
        if name == "replaced" {
            run(&["replace", s(&out), "--part", "1", "--solver", s(&heat)]).unwrap();
        }
        let stats = dir.join("stats.json");
        let text = run(&["run", s(&out), "--verify-single", "--stats", s(&stats)]).unwrap();
        assert!(text.starts_with("converted model of the problem heat: 4 steps, initial values from the file"), "{text}");
        assert!(text.trim_end().ends_with("equal to one device bit for bit: yes") && text.contains("part 0 to part 1: 4 exchanges"), "{name}: {text}");
        assert_eq!(difference(&text) < 1e-12, name != "trained" && name != "replaced", "{name}: {text}");
        let json = std::fs::read_to_string(&stats).unwrap();
        assert_eq!(json.contains("\"summary\":\"0/1\""), name == "without", "{json}");
        assert_eq!(run(&["run", s(&out), "--steps", "0"]).unwrap().lines().filter(|l| l.contains("exchanges")).count(), 0);
        // a changed weights file is not run
        let weights = out.join("parts/part-0001.weights.json");
        let text = std::fs::read_to_string(&weights).unwrap();
        std::fs::write(&weights, text.replacen("\"0.", "\"1.", 1)).unwrap();
        assert_eq!(run(&["run", s(&out)]).unwrap_err().code.as_str(), "E_PLAN_INVALID", "{name}");
    }
    // a model with elements that have no place, in an order of its own: known through recorded pairs
    let join = common::node("Concat", &["x", "c"], "y", &[common::int_attr("axis", 1)]);
    let onnx = common::model_with(&[common::node("Tanh", &["x"], "t", &[]), join], &[common::tensor("c", &[1, 1], &[1.0], false)], &[common::Input { name: "x", int: false, dims: &[Some(1), Some(16)] }], &["y"], false, 17);
    let (model, elements, data, out) = (dir.join("m.onnx"), dir.join("elements.txt"), dir.join("pairs.txt"), dir.join("image"));
    std::fs::write(&model, onnx).unwrap();
    std::fs::write(&elements, IMAGE).unwrap();
    std::fs::write(&data, recorded(24)).unwrap();
    run(&["partition", s(&model), "--devices", "2", "--ai-mode", "structure-native", "--metric-threshold", "none", "--max-steps", "20", "--places", "2x2", "--elements-file", s(&elements), "--data", s(&data), "-o", s(&out)]).unwrap();
    let text = run(&["run", s(&out), "--verify-single"]).unwrap();
    assert!(text.trim_end().ends_with("equal to one device bit for bit: yes"), "{text}");
    assert_ne!(run(&["run", s(&out), "--input-seed", "2"]).unwrap(), run(&["run", s(&out)]).unwrap());
    // 17 outputs are not 16 inputs
    assert_eq!(run(&["run", s(&out), "--steps", "2"]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let _ = std::fs::remove_dir_all(&dir);
}

/// What is read back is the model that was written, and the split run is the run in one memory: outputs,
/// summaries, corrections and what was exchanged, also for several values per place and several rounds.
#[test]
fn a_converted_model_is_read_back_as_it_was() {
    use dyne_split::sn::{self, stored, Data, Distribution, LinearModel, Original, Places, Settings};
    let dir = scratch("read-back");
    let n = 12;
    let mut rows = vec![Vec::new(); n];
    for (i, row) in rows.iter_mut().enumerate() {
        for j in i.saturating_sub(1)..(i + 2).min(n) {
            row.push((j, if i == j { 0.5 } else { 0.1 + i as f64 / 64.0 }));
        }
    }
    let original = Original::Linear(LinearModel { format: dyne_split::num::Format::F32, inputs: n, rows, constant: (0..n).map(|i| i as f64 / 8.0).collect() });
    let devices = dyne_split::device_map::DeviceMapInput::from_nodes(3).unwrap();
    let base = Settings { data: Data::generated(4, 16, Distribution::Uniform), metric_threshold: None, max_steps: 3, hidden: 4, ..Settings::default() };
    for (k, settings) in [base.clone(), Settings { direct_conversion: false, ..base.clone() }, Settings { share_weights: Some(false), ..base }].into_iter().enumerate() {
        let c = sn::convert(&original, &Places::sequence(n).unwrap(), &devices, &settings).unwrap();
        let out = dir.join(k.to_string());
        sn::command::write_files(&out, &devices, &c, &[]).unwrap();
        let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
        let (mut model, arrangement) = stored::read(&out, &plan).unwrap();
        assert_eq!(arrangement, c.arrangement);
        // the edges only made the neighbours, which are there
        model.places.edges = c.model.places.edges.clone();
        assert_eq!(model, c.model, "{k}");
        for rounds in [1, 3] {
            model.rounds = rounds;
            let x = common::numbers(k as u64 + 1, n);
            assert_eq!(stored::run_split(&model, &x).unwrap(), model.run(&x).unwrap(), "{k} {rounds}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
