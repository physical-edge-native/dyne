//! `dyne partition --ai-mode structure-native` (`dyne_split::sn::command`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::path::{Path, PathBuf};

use dyne_split::commands::main;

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
