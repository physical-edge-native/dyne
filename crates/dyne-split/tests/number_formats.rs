//! The number format of the devices (`numeric` in the device map, requirement REQ-MAP-3 of issue #561) and the
//! runs of the built-in problems: a run never computes in another format than the plan names and calls it equal.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-formats-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dyne(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace('\r', "")
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn problem(kind: &str) -> String {
    let (dt, coefficients) = match kind {
        "heat" => ("0.001", "alpha = 0.5"),
        "wave" => ("0.01", "c = 1.0"),
        "vibration" => ("0.01", "k = 1.0\nm = 1.0"),
        "lbm" => ("1", "tau = 0.8"),
        "poisson" => ("1", ""),
        "advection_upwind" => ("0.01", "u_x = 1.0\nu_y = 0.5"),
        other => panic!("{other}"),
    };
    let grid = if kind == "lbm" { "[8, 6, 4]" } else { "[12, 8]" };
    let spacing = if kind == "lbm" { "1" } else { "0.05" };
    let boundary = if kind == "poisson" { "\n[boundary]\nkind = \"fixed\"\n" } else { "" };
    format!("[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = {spacing}\ndt = {dt}\nsteps = 20\n{boundary}\n[coefficients]\n{coefficients}\n")
}

/// Two processors with the given number formats (`None`: the class's own).
fn devices(class: &str, formats: [Option<&str>; 2]) -> String {
    let one = |id: &str, f: Option<&str>| format!("  - {{id: {id}, class: {class}, flops: 1000000000, memory_bytes: 1000000{}}}\n", f.map_or(String::new(), |f| format!(", numeric: {f}")));
    format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [left, right]}}\ndevices:\n{}{}", one("left", formats[0]), one("right", formats[1]))
}

/// The output directory of a split over both devices.
fn split(dir: &Path, kind: &str, devices: &str, more: &[&str]) -> PathBuf {
    let (model, map, out) = (dir.join("problem.toml"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&model, problem(kind)).unwrap();
    std::fs::write(&map, devices).unwrap();
    let mut args = vec!["partition", s(&model), "--devices", s(&map), "-o", s(&out)];
    args.extend(more);
    let o = dyne(&args);
    assert!(o.status.success(), "{kind}: {}", text(&o.stderr));
    out
}

/// The run stops, and the error names the device and its format.
fn stops(args: &[&str], device: &str, format: &str) {
    let o = dyne(args);
    let error = text(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{args:?} ran: {}", text(&o.stdout));
    assert!(error.contains("E_MODE_UNSUPPORTED") && error.contains(device) && error.contains(format), "{args:?}: {error}");
}

const KINDS: [&str; 6] = ["heat", "wave", "vibration", "lbm", "poisson", "advection_upwind"];

#[test]
fn a_format_a_run_does_not_compute_in_stops_it() {
    for kind in KINDS {
        let dir = scratch(&format!("half-{kind}"));
        let out = split(&dir, kind, &devices("cpu", [Some("f16"), Some("f16")]), &[]);
        stops(&["run", s(&out)], "left", "f16");
        stops(&["run", s(&out), "--verify-single"], "left", "f16");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn different_floating_point_formats_have_no_exact_run() {
    for kind in KINDS {
        let dir = scratch(&format!("mixed-{kind}"));
        let out = split(&dir, kind, &devices("cpu", [None, Some("f32")]), &[]);
        stops(&["run", s(&out), "--verify-single"], "right", "f32");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_self_healing_run_checks_the_formats_too() {
    for kind in KINDS {
        let dir = scratch(&format!("healing-{kind}"));
        let out = split(&dir, kind, &devices("cpu", [None, Some("f32")]), &[]);
        let runtime = dir.join("runtime.yaml");
        std::fs::write(&runtime, "version: 1\nclock: mock\n").unwrap();
        stops(&["run", s(&out), "--runtime", s(&runtime)], "right", "f32");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn the_library_runs_of_a_plan_check_the_formats() {
    use dyne_split::{commands::{self, Input, PartitionSettings}, device_map::DeviceMapInput, error::ErrorCode};
    let dir = scratch("library");
    let model = dir.join("problem.toml");
    std::fs::write(&model, problem("heat")).unwrap();
    let file = dyne_split::problem_file::read_file(&model).unwrap();
    let made = commands::partition(&Input::read(&model).unwrap(), &DeviceMapInput::from_yaml(&devices("cpu", [None, Some("f32")])).unwrap(), &PartitionSettings::default()).unwrap();
    let start = file.initial_state().unwrap();
    let e = dyne_split::builtin_run::run_builtin_plan("heat", &file.instance, &start, &made.plan, &made.demand, 3).err().expect("another format ran");
    assert_eq!(e.code, ErrorCode::ModeUnsupported);
    let e = dyne_split::realtime_run::run_builtin_realtime_plan("heat", &file.instance, &start, &made.plan, &made.demand, 3, &|_, s| Some(s), Some(1e-5)).err().expect("another format ran");
    assert_eq!(e.code, ErrorCode::ModeUnsupported);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run in 64 bits is what it was: naming the format changes nothing.
#[test]
fn devices_in_64_bits_run_as_before() {
    for kind in ["heat", "wave", "vibration", "lbm"] {
        let dir = scratch(&format!("double-{kind}"));
        let out = split(&dir, kind, &devices("gpu", [Some("f64"), Some("f64")]), &[]);
        let o = dyne(&["run", s(&out), "--verify-single"]);
        assert!(o.status.success() && text(&o.stdout).contains("equal to one device bit for bit: yes"), "{kind}: {}", text(&o.stderr));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_realtime_run_checks_the_formats_too() {
    for (kind, format) in [("heat", "q12.3"), ("wave", "q12.3"), ("lbm", "f16"), ("heat", "f16")] {
        let dir = scratch(&format!("realtime-{kind}-{format}"));
        let out = split(&dir, kind, &devices("cpu", [None, Some(format)]), &["--mode", "realtime"]);
        stops(&["run", s(&out)], "right", format);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// The split says at once that its plan has no run here, and what to state for one; a plan with a run says nothing.
#[test]
fn the_split_says_when_its_plan_has_no_run() {
    let dir = scratch("note");
    let printed = |kind: &str, map: &str, more: &[&str]| {
        let (model, path, out) = (dir.join("problem.toml"), dir.join("device.yaml"), dir.join("out"));
        std::fs::write(&model, problem(kind)).unwrap();
        std::fs::write(&path, map).unwrap();
        let o = dyne(&[&["partition", s(&model), "--devices", s(&path), "-o", s(&out)][..], more].concat());
        assert!(o.status.success(), "{}", text(&o.stderr));
        let ran = dyne(&["run", s(&out)]);
        (text(&o.stdout), ran.status.success(), text(&ran.stderr))
    };
    let half = devices("cpu", [Some("f16"), None]);
    let cases = [
        ("heat", half.as_str(), &[][..], false),
        ("heat", half.as_str(), &["--mode", "realtime"][..], false),
        ("wave", &devices("mcu", [Some("q15.16"), None]), &[], false),
        ("heat", &devices("mcu", [Some("q15.16"), None]), &[], true),
        ("wave", &devices("gpu", [Some("f64"), Some("f64")]), &[], true),
    ];
    for (kind, map, more, runs) in cases {
        let (out, ran, error) = printed(kind, map, more);
        assert_eq!((out.contains("note: `dyne run` cannot run this plan: the device `left`"), ran), (!runs, runs), "{kind} {more:?}: {out}{error}");
        assert_eq!(out.contains("state `numeric: f64`") && error.contains("state `numeric: f64`"), !runs, "{kind} {more:?}: {out}{error}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
