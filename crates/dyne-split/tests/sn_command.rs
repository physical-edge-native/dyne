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
    // a step of the model is a step of the problem, and the traffic per second is for that rate, as the exact split's
    let plan_of = |d: &Path| dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(d.join("plan.json")).unwrap()).unwrap();
    let exact = dir.join("exact");
    main(&["partition", s(&heat), "--devices", "2", "-o", s(&exact)].map(str::to_string)).unwrap();
    assert_eq!(plan_of(&out).interfaces[0].rate_hz, plan_of(&exact).interfaces[0].rate_hz);
    assert_ne!(plan_of(&out).interfaces[0].rate_hz, dyne_split::rational::Rational::ONE);
    let slow = dir.join("slow");
    main(&with(&["--rate-hz", "3"], &slow)).unwrap();
    assert_eq!(plan_of(&slow).interfaces[0].rate_hz, dyne_split::rational::Rational::from_int(3));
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
    // small models trained on data are networks
    assert!(plan_of(&free).parts.iter().all(|p| p.solver == "neural"));
    run(&["verify", s(&free)]).unwrap();
    // a threshold out of reach of one training step
    let e = main(&with(&["--direct-conversion", "forbid", "--max-steps", "1", "--metric-threshold", "0.999999999"], &dir.join("no"))).unwrap_err();
    assert_eq!(e.code.as_str(), "E_TASK_METRIC");
    assert!(!dir.join("no").exists());
    // a target that travels two places per step, read by a model that reads one
    let e = main(&with(&["--target", "kind=wave,c=2,dt=1,spacing=1"], &dir.join("no"))).unwrap_err();
    assert_eq!(e.code.as_str(), "E_RECEPTIVE_FIELD");
    // options that would have no effect
    let e = run(&["partition", s(&heat), "--devices", "2", "--uneven-places", "-o", s(&dir.join("none"))]).unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains("--uneven-places"), "{}", e.message);
    for more in [&["--uneven-places"][..], &["--set", "deadline_s=1"]] {
        let e = run(&[&["partition", s(&heat), "--devices", "2", "--ai-mode", "structure-native", "-o", s(&dir.join("none"))][..], more].concat()).unwrap_err();
        assert!(["E_BAD_INPUT", "E_MODE_UNSUPPORTED"].contains(&e.code.as_str()) && e.message.contains(more[more.len() - 1].split('=').next().unwrap()), "{}", e.message);
    }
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
    // no room for a summary: the global model a conversion must have cannot be made (REQ-AI-3)
    let e = run(&sn.iter().copied().chain(["--data-gen", "count=8", "--summary-dim", "0"]).collect::<Vec<_>>()).unwrap_err();
    assert_eq!(e.code.as_str(), "E_GLOBAL_WITHOUT_COARSE", "{}", e.to_json());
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
    use dyne_split::num::Format;
    use dyne_split::sn::Elements;
    let e = Elements::from_text("# two inputs\ninput image 1 2 4 2\ninput none 1\n\noutput places 0 2 3 # vertices\n").unwrap();
    assert_eq!(e.inputs, [0, 0, 1, 1, 0, 0, 1, 1].map(Some).into_iter().chain([None]).collect::<Vec<_>>());
    assert_eq!(e.outputs, [0, 0, 0, 1, 1, 1].map(Some));
    assert_eq!(Elements::from_text("input image 1 2 4 2 5\n").unwrap().inputs, [5, 5, 6, 6, 5, 5, 6, 6].map(Some));
    assert_eq!(dyne_split::sn::train::free_deviations(Format::F64, &[vec![9.0, 1.0, 7.0], vec![8.0, 5.0, 7.0]], 1), [2.0, 0.0]);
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
    // a run that observed the loss of a device writes it into resource.yaml: the plan is still the one for device.yaml
    let written = std::fs::read_to_string(out.join("resource.yaml")).unwrap();
    let calm = run(&["run", s(&out), "--steps", "1", "--verify-single"]).unwrap();
    let mut resource = dyne_split::resource::Resource::parse(&written).unwrap();
    resource.set_alive("node1", false).unwrap();
    std::fs::write(out.join("resource.yaml"), resource.to_yaml()).unwrap();
    assert_eq!(run(&["run", s(&out), "--steps", "1", "--verify-single"]).unwrap(), calm);
    dyne_split::sn::live::Live::from_dir(&out).unwrap();
    std::fs::write(out.join("resource.yaml"), written).unwrap();
    // under events it runs, with the bits of one device; a record is refused by name
    let events = dir.join("runtime.yaml");
    std::fs::write(&events, "step_s: 0.05\nevents:\n  - {step: 1, hold_heartbeat: node0, for_s: 0.1}\n").unwrap();
    let under_events = || run(&["run", s(&out), "--runtime", s(&events), "--steps", "1", "--verify-single"]).unwrap();
    assert!(under_events().contains("bit for bit: yes"));
    let e = run(&["run", s(&out), "--record", s(&dir.join("record"))]).unwrap_err();
    assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains("--record"), "{}", e.message);
    let text = run(&["replace", s(&out), "--part", "0", "--solver", s(&solver)]).unwrap();
    assert!(text.starts_with("part 0: the small model replaced"), "{text}");
    assert_ne!(read("plan.json"), plan);
    assert!(read("parts/part-0000.weights.json").contains("\"solver\":\"classical\""));
    assert_eq!(read("parts/part-0001.weights.json"), other);
    run(&["verify", s(&out)]).unwrap();
    assert!(under_events().contains("bit for bit: yes"));
    // the second replacement builds on the first
    run(&["replace", s(&out), "--part", "1", "--solver", s(&solver)]).unwrap();
    let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    let made = dyne_split::sn::expected::expected_plan(&out, &plan).unwrap();
    assert_eq!((&made.guarantees, &made.parts, &made.interfaces, &made.global), (&plan.guarantees, &plan.parts, &plan.interfaces, &plan.global));
    assert_eq!(made, plan);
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
    // a plan with other words, as another version of the program writes it: the error says what to do
    let words = now.replacen("\"text\":\"", "\"text\":\"Once said otherwise. ", 1);
    assert_ne!(words, now);
    std::fs::write(out.join("plan.json"), &words).unwrap();
    let e = run(&["replace", s(&out), "--part", "0", "--solver", s(&solver)]).unwrap_err();
    assert!(e.code.as_str() == "E_PLAN_INVALID" && e.message.contains("another version of Dyne wrote it") && e.message.contains("Convert the model again"), "{}", e.message);
    assert_eq!(read("plan.json"), words);
    std::fs::write(out.join("plan.json"), &now).unwrap();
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

/// `--batch` is a conversion's own setting (the samples of one training step), and stays refused for a split that
/// trains nothing.
#[test]
fn a_conversion_takes_a_batch() {
    let dir = std::env::temp_dir().join(format!("dyne-sn-batch-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let run = |name: &str, more: &[&str]| {
        let out = dir.join(name);
        let mut args = vec!["partition", heat.to_str().unwrap(), "--devices", "2", "--batch", "4", "-o", out.to_str().unwrap()];
        args.extend(more);
        dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
    };
    run("converted", &["--ai-mode", "structure-native", "--direct-conversion", "forbid", "--max-steps", "2", "--metric-threshold", "none"]).unwrap();
    assert_eq!(run("split", &[]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The plan made again from the directory's files is the plan; what was changed in it, or in a file, is found.
#[test]
fn the_plan_of_a_conversion_is_made_again_from_its_directory() {
    use dyne_split::plan::PartitionPlan;
    use dyne_split::sn::expected::expected_plan;
    let dir = scratch("expected");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let uneven = dir.join("uneven.yaml");
    std::fs::write(&uneven, "version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [big, small]\ndevices:\n  - id: big\n    class: cpu\n  - id: small\n    class: mcu\n    numeric: f64\n").unwrap();
    let plan_of = |d: &Path| PartitionPlan::from_json(&std::fs::read_to_string(d.join("plan.json")).unwrap()).unwrap();
    for (name, more) in [
        ("direct", &[][..]),
        ("trained", &["--direct-conversion", "forbid", "--max-steps", "2", "--metric-threshold", "none"]),
        ("wide", &["--halo", "2", "--rate-hz", "7"]),
        ("alone", &["--global", "forbid"]),
        ("again-and-again", &["--recurrent", "--allow-unverified"]),
        ("settings", &["--set", "memory_share=1/2"]),
        ("uneven", &["--metric-threshold", "none"]),
    ] {
        let out = dir.join(name);
        let on = if name == "uneven" { s(&uneven) } else { "2" };
        let args: Vec<&str> = ["partition", s(&heat), "--devices", on, "--ai-mode", "structure-native", "--data-gen", "seed=3,count=32,distribution=uniform", "-o", s(&out)].iter().chain(more).copied().collect();
        run(&args).unwrap_or_else(|e| panic!("{name}: {}", e.message));
        let plan = plan_of(&out);
        assert_eq!(expected_plan(&out, &plan).unwrap_or_else(|e| panic!("{name}: {}", e.message)), plan, "{name}");
        assert_eq!(out.join("settings.txt").exists(), name == "settings");
        if name == "uneven" {
            // the microcontroller cannot take its share: a warning, which cannot be left out
            let mut other = plan.clone();
            other.decisions.retain(|d| d.rule != "W_IMBALANCE");
            assert_ne!(other, plan);
            assert!(expected_plan(&out, &other).unwrap_err().message.contains("W_IMBALANCE"));
        }
        // figures nobody but the split can know
        let changes: [fn(&mut PartitionPlan); 6] = [
            |p| p.parts[0].memory_bytes -= 1,
            |p| p.parts[1].compute += 1,
            |p| p.networks[0].load_bps /= 2,
            |p| p.traffic.total.interface = p.traffic.total.raw_sensor,
            |p| p.interfaces[0].latency_s = p.interfaces[0].latency_s.checked_add(p.interfaces[0].rate_hz).unwrap(),
            |p| p.guarantees.stability.status = "certain".to_string(),
        ];
        for (k, change) in changes.iter().enumerate() {
            let mut other = plan.clone();
            change(&mut other);
            assert_ne!(expected_plan(&out, &other).unwrap(), other, "{name}, change {k}");
        }
        // a figure in the reasons of an interface, and a warning too many
        let mut other = plan.clone();
        let d = other.decisions.iter_mut().find(|d| d.interface.is_some()).unwrap();
        d.evidence.iter_mut().find(|(k, _)| k == "bytes_a_to_b").unwrap().1 += "0";
        assert!(expected_plan(&out, &other).unwrap_err().message.contains("decisions"), "{name}");
        let mut other = plan.clone();
        other.decisions.push(dyne_split::plan::Decision { interface: None, rule: "W_IMBALANCE".to_string(), source: Vec::new(), evidence: Vec::new(), alternatives: Vec::new(), text: String::new() });
        assert!(expected_plan(&out, &other).unwrap_err().message.contains("W_IMBALANCE"), "{name}");
        // what the plan says of the places the weights come from
        let whole = std::fs::read_to_string(out.join("plan.json")).unwrap();
        std::fs::write(out.join("plan.json"), whole.replace("\"deployed_from_places\":null", "\"deployed_from_places\":7")).unwrap();
        assert!(expected_plan(&out, &plan).unwrap_err().message.contains("weights"), "{name}");
        std::fs::write(out.join("plan.json"), whole).unwrap();
        // a part's file that says another device
        let file = out.join("parts/part-0001.json");
        let text = std::fs::read_to_string(&file).unwrap();
        std::fs::write(&file, text.replace("\"rounds\":1", "\"rounds\":2")).unwrap();
        assert_eq!(expected_plan(&out, &plan).unwrap_err().code.as_str(), "E_PLAN_INVALID", "{name}");
        std::fs::write(&file, text).unwrap();
        // a place that no longer reads its neighbour, with the hash of the changed file in the plan
        let neighbors = std::fs::read_to_string(out.join("neighbors.json")).unwrap();
        let first = neighbors.find("[[").unwrap() + 2;
        let end = first + neighbors[first..].find(']').unwrap();
        let fewer = format!("{}{}", &neighbors[..first], &neighbors[end..]);
        let sha = |t: &str| dyne_split::sha256::sha256_hex(t.as_bytes());
        let json = std::fs::read_to_string(out.join("plan.json")).unwrap();
        std::fs::write(out.join("neighbors.json"), &fewer).unwrap();
        std::fs::write(out.join("plan.json"), json.replace(&sha(&neighbors), &sha(&fewer))).unwrap();
        let e = expected_plan(&out, &plan_of(&out)).unwrap_err();
        assert!(e.code.as_str() == "E_PLAN_INVALID" && e.message.contains("neighbors.json"), "{name}: {}", e.message);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn outputs_of_different_units_count_alike_and_each_has_its_measure() {
    let dir = scratch("units");
    // per place a small number and a large one, in tensors of their own
    let nodes = [common::node("Tanh", &["x"], "small", &[]), common::node("Neg", &["x"], "large", &[])];
    let onnx = common::model_with(&nodes, &[], &[common::Input { name: "x", int: false, dims: &[Some(1), Some(16)] }], &["small", "large"], false, 17);
    let (model, data, out) = (dir.join("m.onnx"), dir.join("pairs.txt"), dir.join("out"));
    std::fs::write(&model, onnx).unwrap();
    std::fs::write(dir.join("elements.txt"), "input image 1 4 4 2\noutput image 1 4 4 2\noutput image 1 4 4 2\n").unwrap();
    let pairs: String = common::numbers(3, 16 * 80)
        .chunks_exact(16)
        .map(|x| x.iter().copied().chain(x.iter().map(|v| 0.001 * (2.0 * v).tanh())).chain(x.iter().map(|v| -3000.0 * v)).map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ") + "\n")
        .collect();
    std::fs::write(&data, pairs).unwrap();
    let text = run(&["partition", s(&model), "--devices", "2", "--ai-mode", "structure-native", "--places", "2x2", "--elements-file", s(&dir.join("elements.txt")), "--data", s(&data), "--metric-threshold", "none", "--max-steps", "400", "-o", s(&out)]).unwrap();
    let plan = dyne_split::json::parse(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    let e = plan.get("guarantees").unwrap().get("equivalence").unwrap();
    let number = |v: &dyne_split::json::Value| v.get("value").unwrap().as_str().unwrap().parse::<f64>().unwrap();
    let groups = e.get("groups").unwrap().as_arr().unwrap();
    assert_eq!(groups.iter().map(|g| g.get("output").unwrap().as_str().unwrap()).collect::<Vec<_>>(), ["small", "large"]);
    // both are learned, and the measure of all lies between the two
    let (small, large, all) = (number(&groups[0]), number(&groups[1]), number(e));
    assert!(small > 0.6 && large > 0.6 && small.min(large) <= all && all <= small.max(large), "{small} {large} {all}\n{text}");
    run(&["verify", s(&out)]).unwrap();
    // the outputs' names are compared: one that is renamed, missing, doubled or exchanged is found
    let path = out.join("plan.json");
    let whole = std::fs::read_to_string(&path).unwrap();
    let from = whole.find("\"groups\":[").unwrap();
    let to = from + whole[from..].find(']').unwrap() + 1;
    let list = &whole[from + 10..to - 1];
    let (first, second) = list.split_at(list.find("},{").unwrap() + 1);
    let second = &second[1..];
    for changed in [list.replace("small", "other"), first.to_string(), format!("{list},{first}"), format!("{second},{first}"), String::new()] {
        std::fs::write(&path, format!("{}\"groups\":[{changed}]{}", &whole[..from], &whole[to..])).unwrap();
        let e = run(&["verify", s(&out)]).unwrap_err();
        assert!(e.message.contains("every output"), "{changed}: {}", e.message);
    }
    // and the member left out altogether
    std::fs::write(&path, format!("{}{}", whole[..from].trim_end_matches(','), &whole[to..])).unwrap();
    assert!(run(&["verify", s(&out)]).unwrap_err().message.contains("every output"));
    std::fs::write(&path, &whole).unwrap();
    run(&["verify", s(&out)]).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_trained_conversion_computes_in_the_models_own_format_on_every_device() {
    let dir = scratch("format");
    let nodes = [common::node("Tanh", &["x"], "y", &[])];
    std::fs::write(dir.join("m.onnx"), common::model_with(&nodes, &[], &[common::Input { name: "x", int: false, dims: &[Some(1), Some(16)] }], &["y"], false, 17)).unwrap();
    let pairs: String = common::numbers(3, 16 * 16).chunks_exact(16).map(|x| x.iter().copied().chain(x.iter().map(|v| v.tanh())).map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ") + "\n").collect();
    std::fs::write(dir.join("pairs.txt"), pairs).unwrap();
    let path = |f: &str| dir.join(f).to_str().unwrap().to_string();
    let base = ["partition", &path("m.onnx"), "--ai-mode", "structure-native", "--places", "4x4", "--data", &path("pairs.txt"), "--metric-threshold", "none", "--max-steps", "2"].map(|a| a.to_string());
    common::computes_in_its_own_format(&dir, &base, 2, "f32");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A converted heat problem computes in its devices' format, as the exact split does: 32-bit devices give a model in f32
/// with 4 bytes per value, devices of one format alone take part, and a format no small model runs in is refused.
#[test]
fn a_converted_heat_problem_computes_in_the_devices_format() {
    let dir = scratch("numeric");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let convert = |formats: &[&str], more: &[&str]| {
        let map = dir.join("map.yaml");
        let ids: Vec<String> = (0..formats.len()).map(|k| format!("d{k}")).collect();
        let devices: String = ids.iter().zip(formats).map(|(id, f)| format!("  - {{id: {id}, class: cpu, numeric: {f}}}\n")).collect();
        std::fs::write(&map, format!("networks:\n  - {{id: net, kind: wired, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))).unwrap();
        let out = dir.join(formats.join("-"));
        let _ = std::fs::remove_dir_all(&out);
        run(&[&["partition", s(&heat), "--devices", s(&map), "-o", s(&out)][..], more].concat()).map(|text| (text, out))
    };
    let converted = |formats: &[&str]| convert(formats, &["--ai-mode", "structure-native"]);
    let plan_of = |d: &Path| dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(d.join("plan.json")).unwrap()).unwrap();
    let values = |d: &Path| -> Vec<f64> {
        let stats = d.join("stats.json");
        run(&["run", s(d), "--stats", s(&stats)]).unwrap();
        let text = std::fs::read_to_string(stats).unwrap();
        text.split("\"values\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|x| x.trim_matches('"').parse().unwrap()).collect()
    };
    for (format, bytes) in [("f32", 4), ("f64", 8)] {
        let (text, out) = converted(&[format; 2]).unwrap();
        assert!(text.contains(&format!("computes in {format}, the devices' number format")), "{text}");
        run(&["verify", s(&out)]).unwrap();
        let plan = plan_of(&out);
        assert!(plan.parts.len() == 2 && plan.parts.iter().all(|p| p.target.1 == format));
        assert!(std::fs::read_to_string(out.join("parts/part-0001.json")).unwrap().contains(&format!("\"format\":\"{format}\"")));
        assert!(plan.interfaces.iter().all(|i| i.bytes == i.variables * bytes));
        // against the synchronous run on one device of the same format: each step may round a few times
        let (_, single) = convert(&[format], &[]).unwrap();
        let (a, b) = (values(&out), values(&single));
        let largest = b.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let steps = 100.0 * if format == "f32" { f64::from(f32::EPSILON) } else { f64::EPSILON };
        assert!(largest > 0.0 && a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 8.0 * steps * largest), "{format}");
        // the plan cannot say another format than the part computes in
        let path = out.join("plan.json");
        let said = std::fs::read_to_string(&path).unwrap();
        let other = if format == "f32" { "f64" } else { "f32" };
        std::fs::write(&path, said.replacen(&format!("\"numeric\":\"{format}\""), &format!("\"numeric\":\"{other}\""), 1)).unwrap();
        let e = run(&["verify", s(&out)]).unwrap_err();
        assert!(e.code.as_str() == "E_PLAN_INVALID" && e.message.contains("REQ-MAP-3") && e.message.contains("parts[0].target"), "{}", e.message);
    }
    // devices of one format only, the same ones as in the exact split, and never one that the model cannot run on
    for formats in [&["f32", "f64", "f64"][..], &["q15.16", "f32", "f32"]] {
        let (text, out) = converted(formats).unwrap();
        run(&["verify", s(&out)]).unwrap();
        let plan = plan_of(&out);
        let left = plan.decisions.iter().find(|d| d.rule == "REQ-DET-2").expect("the reason");
        assert!(text.contains(&left.text) && plan.parts.iter().all(|p| p.target.1 == "f32" && !left.evidence[0].1.contains(&p.device)), "{text}");
        assert!(plan.global.iter().all(|g| !left.evidence[0].1.contains(&g.device)));
        if !formats.contains(&"q15.16") {
            let (_, exact) = convert(formats, &[]).unwrap();
            assert_eq!(plan_of(&exact).parts.iter().map(|p| &p.device).collect::<Vec<_>>(), plan.parts.iter().map(|p| &p.device).collect::<Vec<_>>());
        }
    }
    for formats in [["f16"; 2], ["q15.16"; 2]] {
        let e = converted(&formats).unwrap_err();
        assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains(formats[0]), "{}", e.message);
        assert!(!dir.join(formats.join("-")).exists());
    }
    let e = convert(&["f64"; 2], &["--ai-mode", "structure-native", "--set", "compute_format=f32"]).unwrap_err();
    assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains("compute_format"), "{}", e.message);
    // a solver put in a part's place computes in that format too
    let (_, out) = converted(&["f32", "f32"]).unwrap();
    run(&["replace", s(&out), "--part", "0", "--solver", s(&heat)]).unwrap();
    run(&["verify", s(&out)]).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
