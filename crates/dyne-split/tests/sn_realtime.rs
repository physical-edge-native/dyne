//! Converted models in the real-time mode (issue #590): with every message in time the run is the synchronous one, bit for bit, and a late or lost
//! message is replaced by the last one that came.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use common::late_messages;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::sn::realtime::{distance, moving, Given};
use dyne_split::sn::run::Loaded;
use dyne_split::sn::{self, Data, Distribution, LinearModel, Original, Places, Settings};

/// A step of heat on a line of 24 places, given to 4 devices as trained small models or with the step's own coefficients.
fn line(direct: bool) -> Loaded {
    let n = 24;
    let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().map(|j| (j, if i == j { 0.5 } else { 0.24 })).collect()).collect();
    let step = LinearModel { format: Format::F64, inputs: n, rows, constant: (0..n).map(|i| if i == 0 { 0.1 } else { 0.0 }).collect() };
    let s = Settings { recurrent: true, allow_unverified: true, metric_threshold: None, direct_conversion: direct, max_steps: 60, hidden: 6, data: Data::generated(4, 64, Distribution::Uniform), ..Settings::default() };
    let c = sn::convert(&Original::Linear(step), &Places::sequence(n).unwrap(), &DeviceMapInput::from_nodes(4).unwrap(), &s).unwrap();
    let dir = std::env::temp_dir().join(format!("dyne-sn-realtime-{}-{direct}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    c.write(&dir).unwrap();
    let loaded = Loaded::from_dir(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    loaded
}

#[test]
fn a_model_that_reads_its_own_output_goes_on_with_late_values() {
    let first = vec![(0..24).map(|k| ((k * 5 % 7) as f64 - 3.0) / 3.0).collect()];
    for direct in [true, false] {
        let r = late_messages(if direct { "coefficients" } else { "trained" }, &line(direct), &Given::First(first.clone()));
        assert!(r.errors[0] == 0.0 && r.last.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn drawn_inputs_move_from_one_to_the_next() {
    let x = |s| moving(&[3, 50], 9, s);
    assert!(x(0)[1].len() == 50 && x(4) == x(4));
    let far = distance(&x(0), &x(8));
    assert!((0..8).all(|s| (distance(&x(s), &x(s + 1)) * 8.0 / far - 1.0).abs() < 0.9), "{far}");
}

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [8, 6]\nspacing = 0.1\ndt = 0.001\nsteps = 60\n\n[coefficients]\nalpha = 0.5\n";

fn dyne(args: &[&str]) -> Result<String, String> {
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).replace('\r', "");
    if o.status.success() { Ok(text(&o.stdout)) } else { Err(text(&o.stderr)) }
}

/// The commands: the plan for the realtime mode says what is not shown, and the run measures what late messages cost.
#[test]
fn the_commands_make_and_run_a_conversion_for_the_realtime_mode() {
    let dir = std::env::temp_dir().join(format!("dyne-sn-realtime-{}-commands", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let (problem, map, runtime, stats) = (path("heat.toml"), path("map.yaml"), path("runtime.yaml"), path("stats.json"));
    std::fs::write(&problem, HEAT).unwrap();
    // a way takes 0.4 steps: the summary, the correction and the values in time
    std::fs::write(&map, "networks:\n  - {id: air, kind: wireless, bandwidth_bps: 10000000, latency_s: 0.0004, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n").unwrap();
    let partition = |out: &str, more: &[&str]| dyne(&[&["partition", &problem, "--devices", &map, "--ai-mode", "structure-native", "-o", &path(out)][..], more].concat());
    const TRAINED: &[&str] = &["--direct-conversion", "forbid", "--max-steps", "20", "--metric-threshold", "none", "--data-gen", "seed=3,count=16"];
    let e = partition("no", &[&["--mode", "realtime"][..], TRAINED].concat()).unwrap_err();
    assert!(e.contains("E_STABILITY_UNVERIFIED") && !dir.join("no").exists(), "{e}");
    // (for heat's own coefficients something is shown, and no permission is needed: tests/sn_late.rs)
    for (out, more, record) in [("coefficients", &[][..], "\"status\":\"verified\",\"method\":\"late_values_bounded\""), ("trained", TRAINED, "\"status\":\"unverified\",\"method\":\"late_values\"")] {
        partition(out, &[&["--mode", "realtime", "--allow-unverified"][..], more].concat()).unwrap();
        let plan = std::fs::read_to_string(dir.join(out).join("plan.json")).unwrap();
        assert!(plan.contains("\"mode\":\"realtime\"") && plan.contains("\"kind\":\"structure_native\"") && plan.contains(&format!("\"stability\":{{{record}")), "{plan}");
        dyne(&["verify", &path(out)]).unwrap();
        // in time: no difference, and the outputs of the synchronous plan
        let said = dyne(&["run", &path(out), "--stats", &stats]).unwrap();
        assert!(said.contains("an older one was used 0 times") && said.contains("largest 0e0"), "{said}");
        let sync = format!("{out}-sync");
        partition(&sync, &[&["--allow-unverified"][..], more].concat()).unwrap();
        let hash = |s: &str| s.split("\"values_sha256\":\"").nth(1).unwrap()[..64].to_string();
        let calm = std::fs::read_to_string(&stats).unwrap();
        dyne(&["run", &path(&sync), "--stats", &stats]).unwrap();
        assert_eq!(hash(&calm), hash(&std::fs::read_to_string(&stats).unwrap()), "{out}");
        // late and lost
        std::fs::write(&runtime, "message_delay_s: 0.002\ndrop_rate: 0.1\nseed: 4\n").unwrap();
        let late = |file: &str| {
            dyne(&["run", &path(out), "--runtime", &runtime, "--stats", &path(file)]).unwrap();
            std::fs::read_to_string(path(file)).unwrap()
        };
        let (a, b) = (late("one.json"), late("two.json"));
        assert_eq!(a, b);
        let of = |key: &str| a.split(&format!("\"{key}\":")).nth(1).unwrap().split([',', '}']).next().unwrap().parse::<f64>().unwrap();
        assert!(of("lost") > 0.0 && of("oldest_steps") >= 3.0 && of("mean_error") > 0.0 && of("largest_error") >= of("mean_error"), "{a}");
        assert!(a.contains("\"finite\":true") && hash(&a) != hash(&calm));
        // what has no effect here is refused
        std::fs::write(&runtime, "events:\n  - {step: 3, stop_device: b}\n").unwrap();
        for (args, word) in [(vec!["run", &path(out), "--runtime", &runtime], "events"), (vec!["run", &path(out), "--verify-single"], "--verify-single")] {
            let e = dyne(&args).unwrap_err();
            assert!(e.contains("E_MODE_UNSUPPORTED") && e.contains(word), "{e}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
