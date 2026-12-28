//! A converted model whose devices are lost, come back and join while it is used, through `dyne run --runtime`
//! (`dyne_split::heal_live`, issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [8, 8]\nspacing = 0.05\ndt = 0.001\nsteps = 40\n\n[coefficients]\nalpha = 0.5\n";
const MAP: &str = "networks:\n  - {id: cable, kind: wired, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-heal-live-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn dyne(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace('\r', "")
}

fn ok(args: &[&str]) -> String {
    let o = dyne(args);
    assert!(o.status.success(), "dyne {args:?}: {}", text(&o.stderr));
    text(&o.stdout)
}

fn converted(dir: &Path, more: &[&str]) -> PathBuf {
    let out = dir.join("out");
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    ok(&[&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("device.yaml")), "--ai-mode", "structure-native", "-o", s(&out)][..], more].concat());
    out
}

/// Runs `out` with these events and gives the text, the statistics and what was reported.
fn run(dir: &Path, out: &Path, events: &str) -> (String, String, String) {
    let (file, stats) = (dir.join("runtime.yaml"), dir.join("stats.json"));
    std::fs::write(&file, format!("clock: mock\nstep_s: 0.05\nevents:{}\n", if events.is_empty() { " []" } else { events })).unwrap();
    let args = ["run", s(out), "--runtime", s(&file), "--stats", s(&stats), "--verify-single"];
    let o = dyne(&args);
    let t = text(&o.stdout);
    assert!(o.status.success() && t.contains("every step, bit for bit: yes"), "{events}: {t} {}", text(&o.stderr));
    (t, std::fs::read_to_string(&stats).unwrap(), text(&o.stderr))
}

fn hash(t: &str) -> String {
    t.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string()
}

const JOIN: &str = "\n  - {step: 3, heartbeat: d, declares: {class: cpu}, networks: [cable]}";

/// A lost part moves to a free device with its weights, and the run ends at the values of an undisturbed one; the plan
/// says that it was not made by splitting again.
#[test]
fn a_part_moves_to_a_free_device_and_no_value_changes() {
    let dir = scratch("moves");
    let out = converted(&dir, &["--global", "forbid"]);
    let plain = dir.join("plain.json");
    ok(&["run", s(&out), "--stats", s(&plain)]);
    let (calm, calm_stats, _) = run(&dir, &out, "");
    // with nothing lost it is the ordinary run
    assert!(std::fs::read_to_string(&plain).unwrap().contains(&hash(&calm)));
    assert!(calm_stats.contains("\"switches\":[]") && calm_stats.contains("\"steps_computed\":40"));
    let (moved, stats, warnings) = run(&dir, &out, &format!("{JOIN}\n  - {{step: 10, stop_device: b}}"));
    assert_eq!(hash(&moved), hash(&calm));
    assert!(!warnings.contains("W_DEGRADED") && stats.contains("\"degraded\":[]"), "{warnings}");
    // nothing of the lost part's values was saved: from the start again
    assert!(stats.contains("\"to_step\":0}") && stats.contains("\"devices\":[\"a\",\"c\",\"d\"]"), "{stats}");
    let replan = std::fs::read_dir(out.join("replans")).unwrap().map(|f| f.unwrap().path()).next().unwrap();
    let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(replan).unwrap()).unwrap();
    let first = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan.parts.iter().map(|p| p.device.as_str()).collect::<Vec<_>>(), ["a", "d", "c"]);
    // the same places; the description of the part that moved names its device, the others are the same files
    for (now, before) in plan.parts.iter().zip(&first.parts) {
        assert_eq!((&now.units, now.artifact_sha256 == before.artifact_sha256), (&before.units, now.device == before.device));
    }
    assert!(plan.decisions.iter().any(|d| d.rule == "REQ-HEAL-5" && d.evidence.contains(&("part 1 moved".to_string(), "b to d".to_string()))));
    // the same traffic per step, and the same run a second time in the directory that the first one wrote to
    let traffic = |t: &str| t.split("\"traffic\":").nth(1).unwrap().split("\"strangers\"").next().unwrap().to_string();
    assert_eq!(traffic(&stats), traffic(&calm_stats));
    assert_eq!(hash(&run(&dir, &out, "").0), hash(&calm));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Without a free device the part waits: that is reported, its neighbours go on, and it goes on when a device is there.
#[test]
fn a_part_without_a_free_device_waits_and_goes_on_later() {
    let dir = scratch("waits");
    let out = converted(&dir, &["--global", "forbid"]);
    let (calm, calm_stats, _) = run(&dir, &out, "");
    let field = |t: &str, key: &str| t.split(&format!("\"{key}\":[")).nth(1).unwrap().split("],\"").next().unwrap().to_string();
    let (never, stats, warnings) = run(&dir, &out, "\n  - {step: 10, stop_device: b}");
    assert!(warnings.contains("W_DEGRADED") && field(&stats, "degraded").contains("\"until_step\":null"), "{warnings} {stats}");
    assert_ne!(hash(&never), hash(&calm));
    // the values of the part that waited are the first ones
    let values = |t: &str| field(t, "values").split(',').map(|x| x.parse::<f64>().unwrap()).collect::<Vec<_>>();
    let units: Vec<usize> = field(&stats, "degraded").split("\"units\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|u| u.parse().unwrap()).collect();
    let first = dyne_split::problem_file::parse(HEAT).unwrap().initial_state().unwrap();
    let (stopped, moving) = (values(&stats), values(&calm_stats));
    assert!(units.len() > 10 && units.iter().all(|&u| stopped[u].to_bits() == first[u].to_bits() && moving[u] != first[u]));
    for back in ["\n  - {step: 25, start_device: b}", "\n  - {step: 25, heartbeat: d, declares: {class: cpu}, networks: [cable]}"] {
        let (t, stats, _) = run(&dir, &out, &format!("\n  - {{step: 10, stop_device: b}}{back}"));
        assert!(!field(&stats, "degraded").contains("null"), "{stats}");
        assert!(hash(&t) != hash(&never) && hash(&t) != hash(&calm));
        assert_eq!(stats.matches("\"changed\":true").count(), 2, "{stats}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model that does not read its own outputs has an input per step: only the step that was not finished is computed
/// again. Settings without a meaning here are refused by name.
#[test]
fn a_model_with_an_input_per_step_loses_no_answer() {
    use dyne_split::num::Format;
    use dyne_split::sn::{self, Data, Distribution, LinearModel, Original, Places, Settings};
    let dir = scratch("inputs");
    let n = 12;
    // every place takes two numbers and gives one
    let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().flat_map(|j| [(2 * j, 0.3), (2 * j + 1, -0.1)]).collect()).collect();
    let step = LinearModel { format: Format::F64, inputs: 2 * n, rows, constant: vec![0.0; n] };
    let devices = dyne_split::device_map::DeviceMapInput::from_yaml(MAP).unwrap();
    let settings = Settings { allow_unverified: true, metric_threshold: None, data: Data::generated(4, 16, Distribution::Uniform), ..Settings::default() };
    let c = sn::convert(&Original::Linear(step), &Places::sequence(n).unwrap(), &devices, &settings).unwrap();
    let out = dir.join("out");
    c.write(&out).unwrap();
    std::fs::write(out.join("graph.dcg"), dyne_split::dcg::to_text(&c.coupling)).unwrap();
    std::fs::write(out.join("device.yaml"), MAP).unwrap();
    let file = dir.join("runtime.yaml");
    let stats = dir.join("stats.json");
    let go = |events: &str, more: &[&str]| {
        std::fs::write(&file, format!("clock: mock\nstep_s: 0.05\nevents:{events}\n")).unwrap();
        let o = dyne(&[&["run", s(&out), "--skip-verify", "--runtime", s(&file), "--stats", s(&stats), "--verify-single", "--steps", "30"][..], more].concat());
        (o.status.success(), text(&o.stdout), text(&o.stderr))
    };
    let (fine, calm, e) = go(" []", &[]);
    assert!(fine && calm.contains("every step has an input of its own") && calm.contains("bit for bit: yes"), "{calm} {e}");
    let (fine, lost, e) = go(&format!("{JOIN}\n  - {{step: 10, stop_device: b}}"), &[]);
    assert!(fine && lost.contains("bit for bit: yes") && lost.contains("30 steps computed"), "{lost} {e}");
    assert_eq!(hash(&lost), hash(&calm));
    assert!(std::fs::read_to_string(&stats).unwrap().contains("\"rollbacks\":[]"));
    let (fine, _, e) = go(" []", &["--record", s(&dir.join("rec"))]);
    assert!(!fine && e.contains("E_MODE_UNSUPPORTED") && e.contains("--record"), "{e}");
    let (fine, _, e) = go("\n  - {step: 1, flip_bit: 0, unit: 1}", &[]);
    assert!(!fine && e.contains("flip_bit"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}
