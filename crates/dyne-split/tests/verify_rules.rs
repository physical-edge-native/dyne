//! `dyne verify` checks the mandatory rules on the plan, the graph and the device map (issue #561, REQ-IN-1), and
//! `dyne run` that it sent what the plan says (REQ-EXC-2): every test changes one thing in the plan of a good
//! output directory.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::commands::{main, run, verify, RunSettings};
use dyne_split::plan::PartitionPlan;
use std::path::{Path, PathBuf};

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [16]\nspacing = 1\ndt = 1\nsteps = 4\n\n[coefficients]\nalpha = 0.2\n\n[sensors]\ntemperature = [[0]]\n";
const DEVICES: &str = "version: 1
networks:
  - {id: n, kind: wired, bandwidth_bps: 1000000000, latency_s: 0.001, devices: [a, b, c]}
devices:
  - {id: a, class: cpu, memory_bytes: 1000000, flops: 1000000, sensors: [temperature]}
  - {id: b, class: cpu, memory_bytes: 1000000, flops: 1000000}
  - {id: c, class: cpu, memory_bytes: 1000000, flops: 1000000}
";

fn dyne(args: &[&str]) -> Result<String, String> {
    main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).map_err(|e| e.to_json())
}

/// An output directory of the heat problem, made with the further arguments `more`.
fn made(name: &str, more: &[&str]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-verify-rules-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    std::fs::write(dir.join("device.yaml"), DEVICES).unwrap();
    let (problem, devices, out) = (dir.join("heat.toml"), dir.join("device.yaml"), dir.join("out"));
    let mut args = vec!["partition", problem.to_str().unwrap(), "--devices", devices.to_str().unwrap(), "-o", out.to_str().unwrap()];
    args.extend(more);
    dyne(&args).unwrap();
    out
}

fn edit(file: &Path, change: impl FnOnce(&mut PartitionPlan)) {
    let mut plan = PartitionPlan::from_json(&std::fs::read_to_string(file).unwrap()).unwrap();
    change(&mut plan);
    std::fs::write(file, plan.to_json()).unwrap();
}

/// The rule `dyne verify` names after `change`.
fn rule_after(name: &str, change: impl FnOnce(&mut PartitionPlan)) -> String {
    let out = made(name, &[]);
    verify(&out).unwrap();
    edit(&out.join("plan.json"), change);
    let e = verify(&out).expect_err(name);
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
    let json = e.to_json();
    assert_eq!(e.code.as_str(), "E_PLAN_INVALID", "{json}");
    json.split("\"rule\":\"").nth(1).unwrap_or_else(|| panic!("no rule in {json}")).split('"').next().unwrap().to_string()
}

#[test]
fn a_part_must_be_on_a_device_of_its_own_that_exists() {
    assert_eq!(rule_after("nowhere", |p| p.parts[1].device = "nowhere".to_string()), "REQ-MAP-1");
    assert_eq!(rule_after("twice", |p| p.parts[1].device = p.parts[0].device.clone()), "REQ-SP-7");
}

#[test]
fn a_sensors_unit_must_be_on_a_device_with_the_sensor() {
    assert_eq!(
        rule_after("sensor", |p| {
            let first = p.parts[0].device.clone();
            p.parts[0].device = std::mem::replace(&mut p.parts[1].device, first);
        }),
        "REQ-MAP-9"
    );
}

#[test]
fn the_figures_are_worked_out_again() {
    assert_eq!(rule_after("too-much", |p| p.parts[0].memory_bytes = 1_000_000_000_000), "REQ-SP-5");
    assert_eq!(rule_after("less", |p| p.parts[0].memory_bytes -= 1), "REQ-SP-5");
    assert_eq!(rule_after("bytes", |p| p.interfaces[0].exchange.bytes_a_to_b /= 2), "REQ-EXC-1");
}

#[test]
fn fallback_plans_are_checked_too() {
    let out = made("fallback", &["--checkpoint-interval", "2", "--allow-no-fallback"]);
    verify(&out).unwrap();
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    let (failed, file) = plan.fallbacks.last().unwrap().clone();
    // a fallback plan that uses the device it is the fallback for
    edit(&out.join(&file), |p| p.parts[0].device = failed.clone());
    let e = verify(&out).unwrap_err().to_json();
    assert!(e.contains("REQ-HEAL-1") && e.contains("not alive"), "{e}");
    std::fs::write(out.join(&file), "{}\n").unwrap();
    assert!(verify(&out).unwrap_err().to_json().contains("REQ-HEAL-1"));
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
}

#[test]
fn the_settings_of_the_split_are_kept_and_used() {
    // the defaults are not written: the directory is what it was
    let plain = made("plain", &[]);
    assert!(!plain.join("settings.txt").exists());
    std::fs::remove_dir_all(plain.parent().unwrap()).unwrap();

    let out = made("settings", &["--mode", "realtime", "--set", "deadline_s=1/10", "--set", "memory_share=1/2"]);
    assert!(!verify(&out).unwrap().contains("not checked"));
    let file = out.join("settings.txt");
    let text = std::fs::read_to_string(&file).unwrap();
    // other settings than the plan's are refused; without the file the report says what was left out
    std::fs::write(&file, text.replace("1/10\",\"latency", "1/5\",\"latency")).unwrap();
    assert!(verify(&out).unwrap_err().to_json().contains("config_sha256"));
    std::fs::remove_file(&file).unwrap();
    assert!(verify(&out).unwrap().contains("not checked"));
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
}

#[test]
fn a_run_that_sends_something_else_than_the_plan_says_is_an_error() {
    let out = made("run", &[]);
    run(&out, &RunSettings::default()).unwrap();
    edit(&out.join("plan.json"), |p| p.interfaces[0].exchange.bytes_a_to_b /= 2);
    let e = run(&out, &RunSettings::default()).unwrap_err().to_json();
    assert!(e.contains("REQ-EXC-2"), "{e}");
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
}

/// What the plan promises is worked out again too: a promise made weaker is refused like one made stronger.
#[test]
fn the_guarantees_are_worked_out_again() {
    use dyne_split::rational::Rational;
    let tolerance = |p: &mut PartitionPlan| {
        p.guarantees.equivalence = "tolerance".to_string();
        p.guarantees.equivalence_tolerance = Rational::new(1, 2);
    };
    assert_eq!(rule_after("tolerance", tolerance), "REQ-EX-1");
    assert_eq!(rule_after("neighbours", |p| p.structure_native.neighbor_only = false), "REQ-SN-1");
    assert_eq!(rule_after("status", |p| p.guarantees.stability.status = "unverified".to_string()), "REQ-ST-1");
    assert_eq!(rule_after("evidence", |p| p.guarantees.stability.evidence[0].1 = "1/9".to_string()), "REQ-ST-1");
    assert_eq!(rule_after("conservation", |p| p.guarantees.conservation.clear()), "REQ-SP-3");
    assert_eq!(rule_after("form", |p| p.interfaces[0].exchange.form = dyne_split::plan::Form::Values), "REQ-SP-3");
    assert_eq!(rule_after("halo", |p| p.interfaces[0].exchange.halo_width = 2), "REQ-EXC-1");
    assert_eq!(rule_after("recovery", |p| p.guarantees.recovery = Some("approximate".to_string())), "REQ-HEAL-3");
    assert_eq!(rule_after("target", |p| p.parts[0].target.1 = "f32".to_string()), "REQ-MAP-3");
}

#[test]
fn a_tolerance_is_the_one_of_the_splits_settings() {
    use dyne_split::rational::Rational;
    let out = made("realtime", &["--mode", "realtime", "--set", "tolerance=1/50"]);
    verify(&out).unwrap();
    edit(&out.join("plan.json"), |p| p.guarantees.equivalence_tolerance = Rational::new(1, 2));
    assert!(verify(&out).unwrap_err().to_json().contains("REQ-EX-2"));
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
}

/// Without its settings file a realtime plan is still checked as one of its mode, and the text says what was left
/// out.
#[test]
fn unknown_settings_are_said_and_the_other_claims_are_checked() {
    let out = made("unknown", &["--mode", "realtime", "--set", "deadline_s=1/10"]);
    std::fs::remove_file(out.join("settings.txt")).unwrap();
    assert!(verify(&out).unwrap().contains("not checked"));
    edit(&out.join("plan.json"), |p| p.guarantees.equivalence = "bit_exact".to_string());
    assert!(verify(&out).is_err());
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
}

/// What a realtime plan says about late values is worked out again: verified for heat with its own numbers only.
#[test]
fn a_realtime_plan_claims_only_what_is_shown() {
    let out = made("late", &["--mode", "realtime", "--set", "deadline_s=1/10"]);
    verify(&out).unwrap();
    let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
    assert!(plan.contains("weighted_mean_of_earlier_values"), "{plan}");
    let changes: [(&str, fn(&mut PartitionPlan)); 2] = [
        ("the delay", |p| p.guarantees.stability.evidence.retain(|(k, _)| k != "realtime: not shown")),
        ("the method", |p| p.guarantees.stability.method = "explicit_step_limit".to_string()),
    ];
    for (name, change) in changes {
        edit(&out.join("plan.json"), change);
        let e = verify(&out).expect_err(name).to_json();
        assert!(e.contains("REQ-ST-1"), "{name}: {e}");
        std::fs::write(out.join("plan.json"), &plan).unwrap();
    }
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
}

/// `dyne run` does not compute a plan that `dyne verify` refuses, unless it is told to leave the check out.
#[test]
fn a_run_refuses_a_plan_that_verify_refuses() {
    let out = made("refuse", &["--checkpoint-interval", "2", "--allow-no-fallback"]);
    let dir = out.to_str().unwrap();
    dyne(&["run", dir]).unwrap();
    let record = out.parent().unwrap().join("record");
    dyne(&["run", dir, "--record", record.to_str().unwrap()]).unwrap();
    edit(&out.join("plan.json"), |p| p.guarantees.stability.status = "unverified".to_string());
    let refused = verify(&out).unwrap_err().to_json();
    assert_eq!(dyne(&["run", dir]).unwrap_err(), refused);
    assert_eq!(dyne(&["run", dir, "--record", record.to_str().unwrap()]).unwrap_err(), refused);
    dyne(&["run", dir, "--skip-verify"]).unwrap();
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
}

/// What a self-healing run observed does not make its directory unusable; a resource.yaml changed by hand does.
#[test]
fn a_directory_can_be_run_again_after_a_run_that_lost_a_device() {
    let out = made("again", &["--checkpoint-interval", "2", "--allow-no-fallback"]);
    let dir = out.to_str().unwrap();
    let events = out.parent().unwrap().join("runtime.yaml");
    std::fs::write(&events, "version: 1\nstep_s: 1\nevents:\n  - {step: 1, stop_device: b}\n").unwrap();
    let before = std::fs::read_to_string(out.join("resource.yaml")).unwrap();
    dyne(&["run", dir, "--runtime", events.to_str().unwrap()]).unwrap();
    assert_ne!(std::fs::read_to_string(out.join("resource.yaml")).unwrap(), before);
    dyne(&["run", dir, "--verify-single"]).unwrap();
    // verify is strict, and says which of the two it is
    assert!(verify(&out).unwrap_err().to_json().contains("changed by observation since the split"));
    std::fs::write(out.join("resource.yaml"), before.replacen("1000000", "9000000", 1)).unwrap();
    assert!(dyne(&["run", dir]).unwrap_err().contains("resource.yaml"));
    let e = verify(&out).unwrap_err().to_json();
    assert!(!e.contains("changed by observation"), "{e}");
    std::fs::remove_dir_all(out.parent().unwrap()).unwrap();
}

/// With a part in fixed point the synchronous run still has one flux per cut face, computed by its owner, and the plan
/// says what it says for floating point. The realtime run sends values both ways and each side works out the flux for
/// itself: the plan says that, and claims neither an owner of the flux nor conservation. On this grid the cut has
/// more faces than units beside it, so the two ways of counting differ.
#[test]
fn a_plan_with_a_part_in_fixed_point_says_what_its_run_exchanges() {
    let dir = std::env::temp_dir().join(format!("dyne-verify-rules-{}-fixed", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("heat.toml"), HEAT.replace("[16]", "[10, 6]").replace("[[0]]", "[[0, 0]]")).unwrap();
    let map = |formats: [&str; 3]| {
        let mut text = DEVICES.replace("id: b,", "id: b, sensors: [temperature],").replace("id: c,", "id: c, sensors: [temperature],");
        for (id, format) in ["a", "b", "c"].iter().zip(formats) {
            text = text.replace(&format!("id: {id}, "), &format!("id: {id}, numeric: {format}, "));
        }
        text
    };
    let mut bytes = Vec::new();
    for (name, formats, mode) in [
        ("float", ["f64"; 3], "exact"),
        ("mixed", ["q15.16", "f64", "q7.24"], "realtime"),
        ("one", ["f64", "f64", "q15.16"], "realtime"),
        ("mixed-exact", ["q15.16", "f64", "q7.24"], "exact"),
        ("all-exact", ["q15.16", "q15.16", "q7.24"], "exact"),
    ] {
        std::fs::write(dir.join("device.yaml"), map(formats)).unwrap();
        let out = dir.join(name);
        dyne(&["partition", dir.join("heat.toml").to_str().unwrap(), "--devices", dir.join("device.yaml").to_str().unwrap(), "--mode", mode, "-o", out.to_str().unwrap()]).unwrap();
        verify(&out).unwrap();
        let ran = dyne(&["run", out.to_str().unwrap(), "--verify-single"]).unwrap();
        assert!(ran.trim_end().ends_with("yes"), "{ran}");
        let plan = PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
        let fixed = mode == "realtime";
        for i in &plan.interfaces {
            assert_eq!(i.exchange.form, if fixed { dyne_split::plan::Form::Values } else { dyne_split::plan::Form::Flux }, "{name}");
            assert_eq!(i.owner.is_none(), fixed, "{name}");
        }
        assert_eq!(plan.guarantees.conservation.is_empty(), fixed, "{name}");
        bytes.push(plan.interfaces.iter().map(|i| i.exchange.bytes_a_to_b + i.exchange.bytes_b_to_a).sum::<u64>());
        // a claim of conservation put back is refused
        if fixed {
            edit(&out.join("plan.json"), |p| p.guarantees.conservation = vec![dyne_split::plan::Conservation { quantity: "heat".to_string(), method: "shared_flux".to_string() }]);
            assert!(verify(&out).unwrap_err().to_json().contains("REQ-SP-3"));
        }
    }
    assert!(bytes[1] < bytes[0] && bytes[3] == bytes[0], "{bytes:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}
