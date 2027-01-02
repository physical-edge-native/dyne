//! Nobody takes over what a lost device computed (`on_loss: go_on`, issue #621): the others go on as they are, next to its last values.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::{Path, PathBuf};
use std::process::Command;

use dyne_split::plan::PartitionPlan;

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn dyne(args: &[&str]) -> (bool, String, String) {
    let o = Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap();
    (o.status.success(), String::from_utf8(o.stdout).unwrap(), String::from_utf8(o.stderr).unwrap())
}

fn ok(args: &[&str]) -> (String, String) {
    let (good, out, err) = dyne(args);
    assert!(good, "{args:?}: {err}");
    (out, err)
}

/// A folder with a map of four equal devices on one network.
fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-going-on-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let devices = ["a", "b", "c", "d"].map(|d| format!("  - {{id: {d}, class: cpu}}\n")).concat();
    std::fs::write(dir.join("map.yaml"), format!("networks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [a, b, c, d]}}\ndevices:\n{devices}")).unwrap();
    dir
}

fn problem(kind: &str, steps: u32, more: &str, boundary: &str) -> String {
    format!("[problem]\nkind = \"{kind}\"\ngrid = [12, 8]\nspacing = 0.05\ndt = 0.001\nsteps = {steps}\n{more}\n[boundary]\nkind = \"{boundary}\"\n")
}

struct Case {
    dir: PathBuf,
    out: PathBuf,
}

impl Case {
    fn new(name: &str, text: &str, more: &[&str]) -> Case {
        let dir = folder(name);
        let out = dir.join("out");
        std::fs::write(dir.join("p.toml"), text).unwrap();
        ok(&[&["partition", s(&dir.join("p.toml")), "--devices", s(&dir.join("map.yaml")), "-o", s(&out)], more].concat());
        Case { dir, out }
    }

    fn plan(&self) -> PartitionPlan {
        PartitionPlan::from_json(&std::fs::read_to_string(self.out.join("plan.json")).unwrap()).unwrap()
    }

    /// Statistics, standard output, standard error.
    fn run(&self, settings: &str, events: &[(u32, &str, &str)], more: &[&str]) -> (String, String, String) {
        let events: String = events.iter().map(|(step, what, device)| format!("\n  - {{step: {step}, {what}_device: {device}}}")).collect();
        let file = self.dir.join("runtime.yaml");
        std::fs::write(&file, format!("step_s: 0.05\n{settings}events:{}\n", if events.is_empty() { " []" } else { &events })).unwrap();
        let stats = self.dir.join("stats.json");
        let (out, err) = ok(&[&["run", s(&self.out), "--runtime", s(&file), "--stats", s(&stats)], more].concat());
        (std::fs::read_to_string(stats).unwrap(), out, err)
    }
}

/// The text of a list in the statistics, and a number in an entry.
fn list(t: &str, key: &str) -> Vec<String> {
    let inner = t.split(&format!("\"{key}\":[")).nth(1).unwrap_or_else(|| panic!("{key}: {t}")).split(']').next().unwrap();
    inner.split("},{").filter(|x| !x.is_empty()).map(|x| x.trim_matches(['{', '}']).to_string()).collect()
}

fn number(entry: &str, key: &str) -> u64 {
    entry.split(&format!("\"{key}\":")).nth(1).unwrap_or_else(|| panic!("{key}: {entry}")).split([',', '}']).next().unwrap().parse().unwrap()
}

fn values(t: &str) -> Vec<f64> {
    t.split("\"values\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|v| if v == "null" { f64::NAN } else { v.parse().unwrap() }).collect()
}

#[test]
fn the_others_go_on_as_they_are() {
    for (kind, more, boundary) in [("heat", "[coefficients]\nalpha = 0.5", "insulated"), ("wave", "[coefficients]\nc = 5", "insulated"), ("lbm", "[coefficients]\ntau = 0.8", "periodic"), ("advection_upwind", "[flow]\nvelocity = [2, 1]", "periodic")] {
        for mode in ["exact", "realtime"] {
            let case = Case::new(&format!("{kind}-{mode}"), &problem(kind, 120, more, boundary), &["--mode", mode, "--set", "latency_factor=1", "--allow-unverified", "--on-loss", "go_on"]);
            ok(&["verify", s(&case.out)]);
            let plan = case.plan();
            // nothing is prepared: no plans, no saves
            assert!(plan.fallbacks.is_empty() && plan.single_points.is_empty() && plan.checkpoint.is_none() && !case.out.join("fallback").exists());
            assert!(plan.decisions.iter().any(|d| d.text.contains("nobody takes over")));
            let b = plan.parts.iter().find(|p| p.device == "b").unwrap();
            let places: Vec<usize> = b.units.iter().flat_map(|&(x, y)| x as usize..=y as usize).collect();
            // b stops when step 20 has finished
            let (t, out, err) = case.run("", &[(20, "stop", "b")], &["--record", s(&case.dir.join("record"))]);
            assert!(t.contains("\"switches\":[]") && out.contains("3 of 4 parts ran 120 steps"), "{kind} {mode}: {out}");
            let (first, last) = (places[0], places[places.len() - 1]);
            assert!(out.contains(&format!("not computed from step 21 to the end, and not taken over: places {first} to ")) && out.contains(&format!(" to {last}\n")), "{out}");
            assert!(err.contains("W_DEGRADED") && err.contains(&format!("part {} on b is not computed", b.id)));
            assert!(t.contains("\"from_step\":21,\"until_step\":null,\"reason\":\"not_taken_over\""), "{t}");
            // no part sends more than before in a step, and nothing goes to b any more once its loss is known
            let calm = case.run("", &[], &[]).0;
            let (now, before) = (list(&t, "exchanged"), list(&calm, "exchanged"));
            assert_eq!(now.len(), before.len());
            for (now, before) in now.iter().zip(&before) {
                let (x, y) = (number(now, "exchanges"), number(before, "exchanges"));
                assert_eq!(number(now, "bytes") * y, number(before, "bytes") * x, "the same bytes each time");
                let with_b = [number(now, "from"), number(now, "to")].contains(&(b.id as u64));
                assert!(if with_b { x < 30 } else { x == y }, "{now} {before}");
            }
            assert_eq!(list(&t, "late_steps").iter().filter(|l| number(l, "part") != b.id as u64).map(|l| number(l, "not_computed")).sum::<u64>(), 0);
            // the run is the same again, and its record replays
            assert!(ok(&["replay", s(&case.dir.join("record"))]).0.contains("\"first_difference\":null"));
            // b is back: it computes its own parts again, and the plan is still the one of the start
            let (t, out, _) = case.run("", &[(20, "stop", "b"), (60, "start", "b")], &["--record", s(&case.dir.join("record"))]);
            assert!(t.contains("\"from_step\":21,\"until_step\":61,\"reason\":\"not_taken_over\"") && t.contains("\"switches\":[]"), "{kind} {mode}: {t}");
            assert!(out.contains("4 parts ran 120 steps") && out.contains("not computed from step 21 to step 61"), "{out}");
            assert!(ok(&["replay", s(&case.dir.join("record"))]).0.contains("\"first_difference\":null"));
            std::fs::remove_dir_all(&case.dir).unwrap();
        }
    }
}

/// Heat next to a place that is held at its last value comes to rest at that value: what the neighbours use are the values they got last.
#[test]
fn the_neighbours_keep_to_the_last_values() {
    let text = "[problem]\nkind = \"heat\"\ngrid = [8]\nspacing = 1\ndt = 0.25\nsteps = 4000\n[coefficients]\nalpha = 1\n[boundary]\nkind = \"insulated\"\n";
    let case = Case::new("rest", text, &["--on-loss", "go_on"]);
    let b = case.plan().parts.iter().find(|p| p.device == "b").unwrap().clone();
    assert_eq!(b.units, [(2, 3)]);
    // the values b sent for its last step: those after step 2
    std::fs::write(case.dir.join("runtime.yaml"), "events: []\n").unwrap();
    let stats = case.dir.join("three.json");
    ok(&["run", s(&case.out), "--runtime", s(&case.dir.join("runtime.yaml")), "--steps", "3", "--stats", s(&stats)]);
    let sent = values(&std::fs::read_to_string(stats).unwrap());
    let v = values(&case.run("", &[(3, "stop", "b")], &[]).0);
    assert_eq!((v[2].to_bits(), v[3].to_bits()), (sent[2].to_bits(), sent[3].to_bits()));
    assert!((v[0] - sent[2]).abs() < 1e-9 && (v[1] - sent[2]).abs() < 1e-9 && v[4..].iter().all(|x| (x - sent[3]).abs() < 1e-9), "{v:?} {sent:?}");
    // a file made for taking over can be run this way, and the other way round
    let other = Case::new("other", text, &["--recovery", "rollback"]);
    assert_eq!(values(&other.run("on_loss: go_on\n", &[(3, "stop", "b")], &[]).0), v);
    let (t, out, _) = case.run("on_loss: take_over\n", &[(3, "stop", "b")], &["--verify-single"]);
    assert!(!t.contains("not_taken_over") && out.contains("bit for bit: yes"), "{out}");
    for dir in [case.dir, other.dir] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// The device of the global component stops: the sweeps go on without its corrections, and the solve ends at a small residual of the places that are computed.
#[test]
fn without_the_global_component() {
    for mode in ["exact", "realtime"] {
        let case = Case::new(&format!("solve-{mode}"), &problem("poisson", 1, "", "fixed"), &["--mode", mode, "--set", "latency_factor=1", "--allow-unverified", "--on-loss", "go_on"]);
        let device = case.plan().global.unwrap().device;
        let (t, out, _) = case.run("", &[(20, "stop", &device)], &[]);
        assert!(t.contains("\"until_step\":null,\"reason\":\"no_global\"") && t.contains("\"until_step\":null,\"reason\":\"not_taken_over\"") && t.contains("\"switches\":[]"), "{t}");
        assert!(out.contains("tolerance: yes") && out.contains("3 of 4 parts") && out.contains("the residual is that of the places that were computed"), "{out}");
        let (t, out, _) = case.run("", &[(20, "stop", &device), (60, "start", &device)], &[]);
        assert!(out.contains("tolerance: yes") && !t.contains("\"until_step\":null"), "{out}{t}");
        std::fs::remove_dir_all(&case.dir).unwrap();
    }
}

/// A converted model: the small model of the lost device and, where it is there, the global model are missing until it is back.
#[test]
fn a_converted_model_goes_on_without_a_part() {
    let text = "[problem]\nkind = \"heat\"\ngrid = [6, 4]\nspacing = 1\ndt = 0.1\nsteps = 60\n[coefficients]\nalpha = 1\n";
    let case = Case::new("converted", text, &["--ai-mode", "structure-native"]);
    let global = case.plan().global.unwrap().device;
    let other = ["a", "b", "c", "d"].into_iter().find(|d| *d != global).unwrap();
    for device in [other, &global] {
        let (t, out, err) = case.run("on_loss: go_on\n", &[(10, "stop", device)], &["--steps", "60"]);
        assert!(t.contains("\"switches\":[]") && t.contains("\"until_step\":null,\"reason\":\"not_taken_over\"") && out.contains("to the end, and not taken over: places "), "{out}{t}");
        assert_eq!(t.contains("\"reason\":\"no_global\""), device == global, "{err}");
        // what is not computed is not reached by the others, except for the values they got; the rest went with the device
        let units = t.split("\"reason\":\"not_taken_over\",\"units\":[").nth(1).unwrap().split(']').next().unwrap().split(',').count();
        let gone = values(&t).iter().filter(|v| v.is_nan()).count();
        assert!(gone < units && values(&t).iter().all(|v| v.is_nan() || v.abs() < 10.0), "{gone} of {units}: {t}");
        let (t, _, _) = case.run("on_loss: go_on\n", &[(10, "stop", device), (30, "start", device)], &["--steps", "60"]);
        assert!(!t.contains("\"until_step\":null") && t.contains("\"reason\":\"not_taken_over\"") && t.contains("\"rollbacks\":[]"), "{t}");
        assert!(values(&t).iter().all(|v| v.is_finite() && v.abs() < 10.0), "{t}");
    }
    std::fs::remove_dir_all(&case.dir).unwrap();
}

#[test]
fn what_it_cannot_be_combined_with() {
    let dir = folder("refused");
    let (p, map, out) = (dir.join("p.toml"), dir.join("map.yaml"), dir.join("out"));
    std::fs::write(&p, problem("heat", 5, "[coefficients]\nalpha = 0.5", "insulated")).unwrap();
    let split = |more: &[&str]| dyne(&[&["partition", s(&p), "--devices", s(&map), "-o", s(&out)], more].concat());
    for more in [&["--on-loss", "go_on", "--recovery", "rollback"][..], &["--on-loss", "go_on", "--fallback-plans", "always"], &["--on-loss", "stop"]] {
        let (good, _, err) = split(more);
        assert!(!good && err.contains("E_BAD_INPUT") && err.contains("--on-loss"), "{more:?}: {err}");
    }
    // where it would have no effect it is refused, and a conversion says where the setting goes (#695)
    for convert in [&["--ai-mode", "structure-native"][..], &["--ai-mode", "structure-native", "--convert-mode", "train"]] {
        let (good, _, err) = split(&[convert, &["--on-loss", "go_on"]].concat());
        assert!(!good && err.contains("E_BAD_INPUT") && err.contains("--on-loss") && err.contains("`on_loss: go_on`") && err.contains("--runtime"), "{err}");
        let (good, _, err) = split(&[convert, &["--fallback-plans", "always"]].concat());
        assert!(!good && err.contains("E_BAD_INPUT") && err.contains("--fallback-plans"), "{err}");
    }
    for how in ["go_on", "nonsense"] {
        let (good, _, err) = split(&["--parts", "8", "--on-loss", how]);
        assert!(!good && err.contains("E_MODE_UNSUPPORTED") && err.contains("--on-loss is for a split that gives every device one part"), "{err}");
    }
    assert!(!out.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
