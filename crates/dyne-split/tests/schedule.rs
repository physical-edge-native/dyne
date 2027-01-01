//! `dyne partition --parts`: parts computed in turns, the estimate and the limits on time (issues #570 and #571).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use std::path::{Path, PathBuf};

use common::*;
use dyne_split::commands::main;
use dyne_split::error::SplitError;

fn dyne(args: &[&str]) -> Result<String, SplitError> {
    main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

/// A folder of its own with a model of `layers` matrices of 512 x 512 in 32 bits (1 MiB each, left in the file) and a
/// device map of `devices` with `memory` bytes each.
struct Case {
    dir: PathBuf,
}

const LAYERS: usize = 8;
const WIDTH: usize = 512;

impl Case {
    fn new(name: &str) -> Case {
        let dir = std::env::temp_dir().join(format!("dyne-schedule-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (mut nodes, mut constants, mut cur) = (Vec::new(), Vec::new(), "x".to_string());
        for l in 0..LAYERS {
            let (w, m, r, a) = (format!("w{l}"), format!("m{l}"), format!("r{l}"), format!("a{l}"));
            constants.push(tensor(&w, &[WIDTH, WIDTH], &numbers(l as u64, WIDTH * WIDTH).iter().map(|v| v / 20.0).collect::<Vec<_>>(), false));
            nodes.extend([node("MatMul", &[&cur, &w], &m, &[]), node("Relu", &[&m], &r, &[]), node("Add", &[&cur, &r], &a, &[])]);
            cur = a;
        }
        std::fs::write(dir.join("model.onnx"), model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(6), Some(WIDTH)] }], &[&cur], false, 17)).unwrap();
        Case { dir }
    }

    fn path(&self, name: &str) -> String {
        self.dir.join(name).display().to_string()
    }

    fn devices(&self, count: usize, memory: u64, more: &str) -> String {
        let ids: Vec<String> = (0..count).map(|d| format!("d{d}")).collect();
        let mut text = format!("networks:\n  - {{id: lan, kind: wired, devices: [{}]}}\ndevices:\n", ids.join(", "));
        for id in &ids {
            text += &format!("  - {{id: {id}, class: cpu, memory_bytes: {memory}{more}}}\n");
        }
        let file = self.path(&format!("devices-{count}-{memory}.yaml"));
        std::fs::write(&file, text).unwrap();
        file
    }

    fn partition(&self, devices: &str, more: &[&str], out: &str) -> Result<String, SplitError> {
        let (model, out) = (self.path("model.onnx"), self.path(out));
        dyne(&[&["partition", &model, "--devices", devices, "-o", &out], more].concat())
    }

    fn run(&self, out: &str, more: &[&str]) -> Result<String, SplitError> {
        dyne(&[&["run", &self.path(out)], more].concat())
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn digest(text: &str) -> &str {
    text.split("sha256 of the final values ").nth(1).expect("the digest").split_whitespace().next().unwrap()
}

/// Three matrices fit in this memory and eight do not.
const SMALL: u64 = 5 << 20;

#[test]
fn a_model_that_fits_is_not_split() {
    let c = Case::new("fits");
    let text = c.partition(&c.devices(3, 1 << 30, ""), &["--parts", "auto"], "out").unwrap();
    assert!(text.contains(": 1 parts: 1 device\n") && !text.contains("2 devices"), "{text}");
    assert!(c.run("out", &["--verify-single"]).unwrap().contains("equal to one device bit for bit: yes"));
}

#[test]
fn a_model_that_does_not_fit_stops_with_a_proposal_and_runs_in_turns() {
    let c = Case::new("turns");
    let one = c.devices(1, SMALL, "");
    let e = c.partition(&one, &["--grain", "axis:0"], "none").unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_MEMORY");
    assert!(e.message.contains("give --parts auto") && !Path::new(&c.path("none")).exists(), "{}", e.message);
    let text = c.partition(&one, &["--parts", "auto"], "out").unwrap();
    assert!(text.contains("1 device x ") && text.contains("estimated time: "), "{text}");
    assert!(dyne(&["verify", &c.path("out")]).unwrap().contains("the schedule is valid"));
    let queued = c.run("out", &["--verify-single"]).unwrap();
    assert!(queued.contains("equal to one device bit for bit: yes") && queued.contains("measured time: "), "{queued}");
    // the number of parts is the user's: the same bits with each
    for parts in ["4", "8"] {
        let text = c.partition(&one, &["--parts", parts], "n").unwrap();
        assert!(text.contains(&format!(": {parts} parts: 1 device x {parts} turns")), "{text}");
        assert_eq!(digest(&c.run("n", &[]).unwrap()), digest(&queued));
    }
    let e = c.partition(&one, &["--parts", "2"], "n").unwrap_err();
    assert!(e.code.as_str() == "E_INFEASIBLE_MEMORY" && e.message.contains("2 turns are too few"), "{}", e.message);
}

#[test]
fn devices_in_parallel_and_in_turns() {
    let c = Case::new("mixed");
    let three = c.devices(3, SMALL, "");
    let whole = {
        c.partition(&c.devices(1, 1 << 30, ""), &["--parts", "1"], "one").unwrap();
        c.run("one", &[]).unwrap()
    };
    let text = c.partition(&three, &["--parts", "auto", "--grain", "axis:0"], "auto").unwrap();
    assert!(text.contains("  1 device x ") && text.contains("  2 devices") && text.contains("  3 devices"), "every number of devices is compared: {text}");
    // twelve parts: one device in twelve turns, two in six, three in four; whichever is taken
    for parts in ["6", "12"] {
        let text = c.partition(&three, &["--parts", parts, "--grain", "axis:0"], "mixed").unwrap();
        assert!(text.contains(&format!(": {parts} parts: ")), "{text}");
        let run = c.run("mixed", &["--verify-single"]).unwrap();
        assert!(run.contains("bit for bit: yes") && digest(&run) == digest(&whole), "{run}");
    }
    // devices that are slow share the work of a turn (each has whole rows of the batch, so nothing is sent)
    let slow = c.devices(3, SMALL, ", flops: 1000000, storage_bytes_per_s: 1000000000");
    let text = c.partition(&slow, &["--parts", "auto", "--grain", "axis:0"], "slow").unwrap();
    assert!(text.contains(" parts: 3 devices"), "{text}");
    let run = c.run("slow", &["--verify-single", "--stats", &c.path("stats.json")]).unwrap();
    assert!(run.contains("bit for bit: yes") && digest(&run) == digest(&whole), "{run}");
    assert!(std::fs::read_to_string(c.path("stats.json")).unwrap().contains(digest(&whole)));
}

/// A device that the map says takes no part (`parts: false`) computes nothing, however fast it is.
#[test]
fn a_device_without_parts_is_left_out() {
    let c = Case::new("no-parts");
    let map = |more: &str| {
        let file = c.path("two.yaml");
        std::fs::write(&file, format!("networks:\n  - {{id: lan, kind: wired, devices: [slow, fast]}}\ndevices:\n  - {{id: slow, class: cpu, memory_bytes: {SMALL}}}\n  - {{id: fast, class: gpu, memory_bytes: {}{more}}}\n", 1u64 << 30)).unwrap();
        file
    };
    let text = c.partition(&map(""), &["--parts", "auto"], "out").unwrap();
    assert!(text.contains("fast: "), "{text}");
    // the same directory with the word added: the schedule names a device that takes no part
    let yaml = c.path("out/device.yaml");
    std::fs::write(&yaml, std::fs::read_to_string(&yaml).unwrap().replace("id: fast,", "id: fast, parts: false,")).unwrap();
    let e = dyne(&["verify", &c.path("out")]).unwrap_err();
    assert!(e.code.as_str() == "E_PLAN_INVALID" && e.message.contains("parts: false"), "{}", e.message);
    let text = c.partition(&map(", parts: false"), &["--parts", "auto"], "out").unwrap();
    assert!(text.contains("slow: ") && !text.contains("fast: ") && !text.contains("2 devices"), "{text}");
    dyne(&["verify", &c.path("out")]).unwrap();
}

#[test]
fn a_time_limit_refuses_and_a_fixed_period_needs_one() {
    let c = Case::new("limit");
    let one = c.devices(1, SMALL, "");
    let e = c.partition(&one, &["--parts", "auto", "--time-limit", "0.000001"], "out").unwrap_err();
    assert!(e.code.as_str() == "E_INFEASIBLE_COMPUTE" && e.message.contains("the time limit is"), "{}", e.message);
    assert!(!Path::new(&c.path("out")).exists());
    assert!(c.partition(&one, &["--parts", "auto", "--time-limit", "1000"], "out").is_ok());
    let e = c.partition(&one, &["--parts", "auto", "--periodic"], "out").unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains("needs a time limit"), "{}", e.message);
    assert!(c.partition(&one, &["--parts", "auto", "--periodic", "--time-limit", "1000"], "out").is_ok());
    assert!(c.partition(&one, &["--time-limit", "1"], "out").unwrap_err().message.contains("--parts"));
}

#[test]
fn inferences_that_share_the_loading() {
    let c = Case::new("together");
    let one = c.devices(1, SMALL, "");
    let text = c.partition(&one, &["--parts", "auto", "--inferences", "5"], "out").unwrap();
    assert!(text.contains("inferences share the loading of a part"), "{text}");
    let run = c.run("out", &["--verify-single"]).unwrap();
    assert!(run.contains("model: 5 inferences") && run.contains("bit for bit: yes"), "{run}");
}

#[test]
fn a_schedule_that_was_changed_is_refused() {
    let c = Case::new("changed");
    c.partition(&c.devices(1, SMALL, ""), &["--parts", "4"], "out").unwrap();
    let file = c.path("out/schedule.json");
    let text = std::fs::read_to_string(&file).unwrap();
    let change = |from: &str, to: &str| {
        assert!(text.contains(from), "{from}: {text}");
        std::fs::write(&file, text.replacen(from, to, 1)).unwrap();
        c.run("out", &[]).unwrap_err().code.as_str().to_string()
    };
    assert_eq!(change("\"operators\":[0,", "\"operators\":[1,"), "E_PLAN_INVALID");
    assert_eq!(change("\"load_bytes\":", "\"load_bytes\":1"), "E_PLAN_INVALID");
    assert_eq!(change("\"model_sha256\":\"", "\"model_sha256\":\"0"), "E_PLAN_INVALID");
    // less memory on the device than the parts need
    std::fs::write(&file, &text).unwrap();
    let map = c.path("out/device.yaml");
    std::fs::write(&map, std::fs::read_to_string(&map).unwrap().replace(&SMALL.to_string(), "1000000")).unwrap();
    assert_eq!(c.run("out", &[]).unwrap_err().code.as_str(), "E_PLAN_INVALID");
}

#[test]
fn what_is_not_computed_in_turns_says_so() {
    let c = Case::new("not");
    let one = c.devices(1, SMALL, "");
    for more in [&["--task", "train"][..], &["--mode", "realtime"], &["--recovery", "rollback"]] {
        let e = c.partition(&one, &[&["--parts", "auto"], more].concat(), "out").unwrap_err();
        assert!(["E_MODE_UNSUPPORTED", "E_BAD_INPUT"].contains(&e.code.as_str()), "{more:?}: {}", e.message);
    }
    // (a field that is solved by iteration has no steps to take one after another)
    std::fs::write(c.path("poisson.toml"), "[problem]\nkind = \"poisson\"\ngrid = [16, 16]\nspacing = 1\ndt = 1\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    let e = dyne(&["partition", &c.path("poisson.toml"), "--devices", &one, "--parts", "auto", "-o", &c.path("out")]).unwrap_err();
    assert_eq!(e.code.as_str(), "E_MODE_UNSUPPORTED");
}
