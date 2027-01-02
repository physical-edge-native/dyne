//! What `dyne partition` writes is what `dyne verify` accepts, and what stops leaves nothing behind: the cloud rule
//! where a plan uses one number format of several (issue #579), the stability record (#580) and the older command
//! `dyne-split-run` (#593).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-refusals-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dyne(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dyne")).current_dir(dir).args(args).output().unwrap()
}

/// Standard output and standard error of a command that must succeed.
#[track_caller]
fn ok(o: Output) -> (String, String) {
    let (out, err) = (String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap());
    assert!(o.status.success(), "{out}{err}");
    (out, err)
}

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [16, 16]\nspacing = 0.05\ndt = 0.001\nsteps = 10\n\n[coefficients]\nalpha = 0.5\n\n[boundary]\nkind = \"insulated\"\n";

/// Microcontrollers and a computer in f64 on site; the cloud's device in `cloud`.
fn room(cloud: &str) -> String {
    format!(
        "version: 1\nnetworks:\n  - {{id: room-wifi, kind: wireless, bandwidth_bps: 2000000, strength: 0.8, devices: [m0, m1, gw]}}\n  - {{id: uplink, kind: wired, devices: [gw, far]}}\ndevices:\n  - {{id: m0, class: mcu}}\n  - {{id: m1, class: mcu, fpu: false}}\n  - {{id: gw, class: cpu}}\n  - {{id: far, class: gpu, location: cloud, numeric: {cloud}}}\n"
    )
}

/// The devices on site compute in another format than the one in the cloud. They are still the site: the fast units
/// of the problem do not go to the cloud, whichever format is looked at.
#[test]
fn the_cloud_gets_no_fast_unit_when_the_site_computes_in_another_format() {
    let dir = scratch("formats");
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    for format in ["f32", "f64"] {
        std::fs::write(dir.join("map.yaml"), room(format)).unwrap();
        let out = format!("out-{format}");
        let (said, _) = ok(dyne(&dir, &["partition", "heat.toml", "--devices", "map.yaml", "-o", &out]));
        assert!(!said.contains(" on far: "), "{said}");
        ok(dyne(&dir, &["verify", &out]));
    }
}

/// One device on site and one in the cloud: losing the one on site does not move the site. No plan for that loss
/// puts the fast units in the cloud; the plan says that the device cannot be lost.
#[test]
fn a_cloud_device_alone_does_not_take_over_the_site() {
    let dir = scratch("fallback");
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    let map = |second: &str| format!("version: 1\nnetworks:\n  - {{id: uplink, kind: wired, devices: [here, far]}}\ndevices:\n  - {{id: here, class: cpu}}\n  - {{id: far, class: cpu{second}}}\n");
    std::fs::write(dir.join("map.yaml"), map(", location: cloud")).unwrap();
    let (said, _) = ok(dyne(&dir, &["partition", "heat.toml", "--devices", "map.yaml", "-o", "out", "--allow-no-fallback"]));
    assert!(said.contains(" on here: ") && !said.contains(" on far: "), "{said}");
    assert!(!dir.join("out/fallback/without-here.json").exists(), "{said}");
    let plan = std::fs::read_to_string(dir.join("out/plan.json")).unwrap();
    assert!(plan.contains("W_NO_FALLBACK") && plan.contains("\"here\""), "{plan}");
    ok(dyne(&dir, &["verify", "out"]));
    // the same two devices, both on site: the loss is covered
    std::fs::write(dir.join("map.yaml"), map("")).unwrap();
    ok(dyne(&dir, &["partition", "heat.toml", "--devices", "map.yaml", "-o", "near", "--allow-no-fallback", "--fallback-plans", "always"]));
    assert!(dir.join("near/fallback").read_dir().unwrap().count() > 0);
    ok(dyne(&dir, &["verify", "near"]));
}

/// A map of cloud devices alone: the cloud is the site, as before.
#[test]
fn a_map_of_cloud_devices_alone_is_split_as_before() {
    let dir = scratch("cloud-only");
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    std::fs::write(dir.join("map.yaml"), "version: 1\nnetworks: []\ndevices:\n  - {id: far, class: cpu, location: cloud}\n").unwrap();
    let (said, _) = ok(dyne(&dir, &["partition", "heat.toml", "--devices", "map.yaml", "-o", "out"]));
    assert!(said.contains("part 0 on far: 256 units"), "{said}");
    ok(dyne(&dir, &["verify", "out"]));
}

fn stability(out: &Path) -> String {
    let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
    let at = plan.find("\"stability\":{").unwrap();
    plan[at..].split(']').next().unwrap().to_string()
}

/// A joint tree has no update formula: its stability is `not_applicable`, as that of a graph given directly.
#[test]
fn a_joint_tree_has_no_stability_to_verify() {
    let dir = scratch("tree");
    let xml = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/data/quadruped.xml");
    for mode in ["exact", "realtime"] {
        let (_, err) = ok(dyne(&dir, &["partition", xml, "--nodes", "3", "--mode", mode, "-o", mode]));
        let said = stability(&dir.join(mode));
        assert!(said.contains("\"status\":\"not_applicable\"") && said.contains("without an update formula"), "{said}");
        assert!(!err.contains("W_STABILITY_UNVERIFIED"), "{err}");
        ok(dyne(&dir, &["verify", mode]));
    }
}

/// The condition of the lattice Boltzmann method is necessary and not sufficient: the plan is written as
/// `unverified`, and it says so in a warning.
#[test]
fn a_necessary_condition_alone_gives_a_warning() {
    let dir = scratch("lbm");
    std::fs::write(dir.join("lbm.toml"), "[problem]\nkind = \"lbm\"\ngrid = [8, 8, 8]\nspacing = 1\ndt = 1\nsteps = 10\n\n[coefficients]\ntau = 0.8\n\n[boundary]\nkind = \"periodic\"\n").unwrap();
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    for mode in ["exact", "realtime"] {
        let (_, err) = ok(dyne(&dir, &["partition", "lbm.toml", "--nodes", "2", "--mode", mode, "-o", mode]));
        assert!(stability(&dir.join(mode)).contains("\"status\":\"unverified\""));
        assert_eq!(err.matches("W_STABILITY_UNVERIFIED").count(), 1, "{err}");
        assert_eq!(std::fs::read_to_string(dir.join(mode).join("plan.json")).unwrap().matches("W_STABILITY_UNVERIFIED").count(), 1);
        ok(dyne(&dir, &["verify", mode]));
    }
    // a condition that suffices: no warning
    let (_, err) = ok(dyne(&dir, &["partition", "heat.toml", "--nodes", "2", "-o", "heat"]));
    assert!(!err.contains("W_STABILITY_UNVERIFIED"), "{err}");
}

/// `dyne-split-run` into a failure after it began to write: nothing is left beside the output.
#[test]
fn a_failing_dyne_split_run_leaves_nothing() {
    let dir = scratch("split-run");
    std::fs::write(dir.join("small.yaml"), "version: 1\nnetworks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu, memory_bytes: 256}\n  - {id: b, class: cpu, memory_bytes: 256}\n").unwrap();
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench-c5/assets/model_a_f64.dynm");
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_dyne-split-run")).current_dir(&dir).args(args).output().unwrap();
    let o = run(&["--dynm", model, "--devices", "small.yaml", "--out", "c.out"]);
    assert!(!o.status.success());
    assert!(String::from_utf8(o.stderr).unwrap().contains("E_INFEASIBLE_MEMORY"));
    let left: Vec<String> = dir.read_dir().unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    assert_eq!(left, ["small.yaml"]);
    // and into a success: the whole directory, with the record of a network that is applied once
    ok(run(&["--dynm", model, "--devices", "2", "--out", "c.out"]));
    assert!(stability(&dir.join("c.out")).contains("single_pass"));
    assert_eq!(dir.read_dir().unwrap().count(), 2);
}
