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
    // the same when the user takes the device off the map, and puts it on again
    let without = MAP.replace("[a, b, c]", "[a, c]").replace("  - {id: b, class: cpu}\n", "");
    std::fs::write(dir.join("without.yaml"), without).unwrap();
    std::fs::write(dir.join("again.yaml"), format!("{MAP}# again\n")).unwrap();
    let (off, stats, _) = run(&dir, &out, "\n  - {step: 10, device_yaml: without.yaml}");
    assert!(field(&stats, "degraded").contains("\"until_step\":null") && hash(&off) == hash(&never), "{stats}");
    let (_, stats, _) = run(&dir, &out, "\n  - {step: 10, device_yaml: without.yaml}\n  - {at_s: 1.5, device_yaml: again.yaml}");
    assert!(!field(&stats, "degraded").contains("null"), "{stats}");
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
    // (a model in f32 too: it computes so on these 64-bit devices, and its part moves to a free one of them)
    for format in [dyne_split::num::Format::F64, dyne_split::num::Format::F32] {
        an_input_per_step(format);
    }
}

fn an_input_per_step(format: dyne_split::num::Format) {
    use dyne_split::sn::{self, Data, Distribution, LinearModel, Original, Places, Settings};
    let dir = scratch(&format!("inputs-{}", format.name()));
    let n = 12;
    // every place takes two numbers and gives one
    let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().flat_map(|j| [(2 * j, format.round(0.3)), (2 * j + 1, format.round(-0.1))]).collect()).collect();
    let step = LinearModel { format, inputs: 2 * n, rows, constant: vec![0.0; n] };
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
    let said = std::fs::read_to_string(&stats).unwrap();
    assert!(said.contains("\"rollbacks\":[]") && said.contains("\"degraded\":[]"), "{said}");
    // a device that is back at once had nothing to lose: the step it did not finish is computed again, and nothing else
    let (fine, quick, e) = go("\n  - {at_s: 0.5, stop_device: b}\n  - {at_s: 0.6, start_device: b}", &[]);
    assert!(fine && quick.contains("bit for bit: yes") && quick.contains("30 steps computed") && quick.contains("0 switches"), "{quick} {e}");
    assert_eq!(hash(&quick), hash(&calm));
    assert!(std::fs::read_to_string(&stats).unwrap().contains("\"degraded\":[]"));
    let (fine, _, e) = go(" []", &["--record", s(&dir.join("rec"))]);
    assert!(!fine && e.contains("E_MODE_UNSUPPORTED") && e.contains("--record"), "{e}");
    let (fine, _, e) = go("\n  - {step: 1, flip_bit: 0, unit: 1}", &[]);
    assert!(!fine && e.contains("flip_bit"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With its state saved, a model that reads its own outputs goes back to the last save and not to the start; the plan
/// says what the saves take, and `dyne verify` and `dyne replace` know them.
#[test]
fn a_converted_model_goes_back_to_its_last_save() {
    let dir = scratch("saves");
    let plan_of = |out: &Path| dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    let bare = plan_of(&converted(&dir, &["--global", "forbid"]));
    let out = converted(&dir, &["--global", "forbid", "--recovery", "rollback", "--checkpoint-interval", "8"]);
    ok(&["verify", s(&out)]);
    let plan = plan_of(&out);
    // 64 places of one number of 8 bytes; a keeps the copies of b and c, and b the one of a
    let state: Vec<u64> = plan.parts.iter().map(|p| p.units.iter().map(|&(a, b)| (b - a + 1) * 8).sum()).collect();
    let held = [512, state[0] + state[1], state[2]];
    let c = plan.checkpoint.clone().expect("the saves");
    assert_eq!((c.interval_steps, c.bytes_per_checkpoint), (8, 512));
    assert_eq!(c.held, ["a", "b", "c"].map(str::to_string).into_iter().zip(held).collect::<Vec<_>>());
    for ((p, q), h) in plan.parts.iter().zip(&bare.parts).zip(held) {
        assert_eq!((p.saved_states_bytes, p.memory_bytes), (h, q.memory_bytes + h));
    }
    assert_eq!((&plan.traffic, bare.checkpoint.is_none()), (&bare.traffic, true));
    assert_eq!(dyne_split::sn::expected::expected_plan(&out, &plan).unwrap(), plan);

    let (calm, stats, _) = run(&dir, &out, "");
    assert!(stats.contains("\"checkpoints\":[8,16,24,32],\"checkpoint_bytes\":[512,512,512,512]"), "{stats}");
    // to a free device: the same values, from step 16 on
    let (moved, stats, _) = run(&dir, &out, &format!("{JOIN}\n  - {{step: 20, stop_device: b}}"));
    assert!(stats.contains("\"to_step\":16}") && stats.contains("\"steps_computed\":45"), "{stats}");
    assert_eq!(hash(&moved), hash(&calm));
    // the plan put in place says where the saves are now: not on the lost device
    let replan = std::fs::read_dir(out.join("replans")).unwrap().map(|f| f.unwrap().path()).max().unwrap();
    let after = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(replan).unwrap()).unwrap();
    assert!(after.checkpoint.unwrap().held.iter().all(|h| h.0 != "b") && after.parts.iter().all(|p| !p.checkpoint_on.contains(&"b".to_string())));
    // no free device: the part waits with the values of the save, and no longer with the first ones
    let (_, stats, _) = run(&dir, &out, "\n  - {step: 20, stop_device: b}");
    let value = |t: &str, u: usize| t.split("\"values\":[").nth(1).unwrap().split(']').next().unwrap().split(',').nth(u).unwrap().parse::<f64>().unwrap();
    let u = plan.parts[1].units[0].0 as usize;
    let at_16 = {
        ok(&["run", s(&out), "--steps", "16", "--runtime", s(&{
            std::fs::write(dir.join("calm.yaml"), "version: 1\n").unwrap();
            dir.join("calm.yaml")
        }), "--stats", s(&dir.join("sixteen.json"))]);
        value(&std::fs::read_to_string(dir.join("sixteen.json")).unwrap(), u)
    };
    assert_eq!(value(&stats, u).to_bits(), at_16.to_bits());
    // both devices that held a's values are gone: from the start, with the same values in the end
    let (both, stats, _) = run(&dir, &out, "\n  - {step: 3, heartbeat: d, declares: {class: cpu}, networks: [cable]}\n  - {step: 3, heartbeat: e, declares: {class: cpu}, networks: [cable]}\n  - {step: 20, stop_device: a}\n  - {step: 20, stop_device: b}");
    assert!(stats.contains("\"to_step\":0}"), "{stats}");
    assert_eq!(hash(&both), hash(&calm));

    // with a part replaced it is not shown that the model may be used again and again: nothing is left to save, which
    // is said, also at the second replacement
    for part in ["0", "1"] {
        assert!(ok(&["replace", s(&out), "--part", part, "--solver", s(&dir.join("heat.toml"))]).contains("not saved any more"));
        assert!(plan_of(&out).checkpoint.is_none() && plan_of(&out).parts[0].saved_states_bytes == 0 && !out.join("healing.yaml").exists());
        ok(&["verify", s(&out)]);
    }
    // where repeating it was allowed, the saves stay
    let allowed = converted(&dir, &["--global", "forbid", "--recovery", "rollback", "--allow-unverified"]);
    let before = plan_of(&allowed).checkpoint;
    ok(&["replace", s(&allowed), "--part", "0", "--solver", s(&dir.join("heat.toml"))]);
    assert!(before.is_some() && plan_of(&allowed).checkpoint == before);
    ok(&["verify", s(&allowed)]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A device that stops and is up again before its silence was noticed (0.3 s) has lost what it held all the same: the
/// values of its part, and its copies of the others' saves. The run goes back for them; before it went on with values
/// that no device had.
#[test]
fn a_device_that_is_back_at_once_has_lost_its_state() {
    let dir = scratch("quick");
    let none = converted(&dir, &["--global", "forbid"]);
    let calm = hash(&run(&dir, &none, "").0);
    let quick = |d: &str, at: f64| format!("\n  - {{at_s: {at}, stop_device: {d}}}\n  - {{at_s: {}, start_device: {d}}}", at + 0.1);
    let back = |stats: &str, to: u64| {
        assert_eq!(stats.matches("\"to_step\":").count(), 1, "{stats}");
        assert!(stats.contains(&format!("\"to_step\":{to}}}")) && !stats.contains("\"until_step\":null"), "{stats}");
        assert!(stats.contains("\"cause\":\"device_lost\"") && stats.contains("\"cause\":\"device_returned\""), "{stats}");
    };
    // nothing saved: from the start, to the same values
    let (t, stats, _) = run(&dir, &none, &quick("b", 1.0));
    back(&stats, 0);
    assert_eq!(hash(&t), calm);
    // with saves: from the last one; also a part that a new plan had put on the device
    let saving = converted(&dir, &["--global", "forbid", "--recovery", "rollback", "--checkpoint-interval", "8"]);
    let (t, stats, _) = run(&dir, &saving, &quick("b", 1.0));
    back(&stats, 16);
    assert_eq!(hash(&t), calm);
    let (t, stats, _) = run(&dir, &saving, &format!("{JOIN}\n  - {{step: 10, stop_device: b}}{}", quick("d", 2.0)));
    assert_eq!(stats.matches("\"to_step\":").count(), 2, "{stats}");
    assert_eq!(hash(&t), calm);
    // the device of the global model, which keeps nothing from one step to the next, and of a part, which does
    let whole = converted(&dir, &["--recovery", "rollback", "--checkpoint-interval", "8"]);
    let with_global = hash(&run(&dir, &whole, "").0);
    let device = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(whole.join("plan.json")).unwrap()).unwrap().global.expect("a global model").device;
    let (t, stats, _) = run(&dir, &whole, &quick(&device, 1.0));
    back(&stats, 16);
    assert_eq!(hash(&t), with_global);
    let saving = converted(&dir, &["--global", "forbid", "--recovery", "rollback", "--checkpoint-interval", "8"]);
    // a device without a part (aa joins and keeps the copy of a's values): its copies are gone, so a loss of a before
    // the next save leaves nothing of the last one
    let joined = JOIN.replace("heartbeat: d", "heartbeat: aa");
    let gone = "\n  - {step: 20, stop_device: a}";
    let (t, stats, _) = run(&dir, &saving, &format!("{joined}{gone}"));
    assert!(stats.contains("\"to_step\":16}"), "{stats}");
    assert_eq!(hash(&t), calm);
    let (t, stats, _) = run(&dir, &saving, &format!("{joined}\n  - {{step: 17, stop_device: aa}}\n  - {{step: 18, start_device: aa}}{gone}"));
    assert!(stats.contains("\"to_step\":0}") && !stats.contains("\"to_step\":16}"), "{stats}");
    assert_eq!(hash(&t), calm);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two parts wait and one device is back: its own part goes on there. With every device gone the run waits, and goes on
/// from what is left to the same values when they are back.
#[test]
fn a_device_that_is_back_takes_its_own_part_and_a_run_without_any_waits() {
    let dir = scratch("own");
    for global in [&["--global", "forbid"][..], &[]] {
        let out = converted(&dir, global);
        let calm = hash(&run(&dir, &out, "").0);
        let (_, stats, _) = run(&dir, &out, "\n  - {at_s: 0.51, stop_device: a}\n  - {at_s: 0.51, stop_device: b}\n  - {at_s: 1.2, start_device: b}");
        // (a's part still waits)
        assert!(stats.contains("\"devices\":[\"b\",\"c\"]") && stats.contains("\"until_step\":null"), "{stats}");
        let all: String = ["a", "b", "c"].iter().map(|d| format!("\n  - {{at_s: 0.51, stop_device: {d}}}\n  - {{at_s: 1.5, start_device: {d}}}")).collect();
        let (t, stats, _) = run(&dir, &out, &all);
        assert_eq!(hash(&t), calm, "{stats}");
        assert!(stats.contains("\"to_step\":0}"), "{stats}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// On 32-bit devices the model and its saves are in 32 bits: a lost part goes on from the save on a free device of the same
/// format, and waits when the free one has another.
#[test]
fn a_model_on_32_bit_devices_goes_back_to_its_save_and_stays_in_32_bits() {
    let dir = scratch("single");
    let (heat, map, out) = (dir.join("heat.toml"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&heat, HEAT).unwrap();
    std::fs::write(&map, MAP.replace("class: cpu", "class: cpu, numeric: f32")).unwrap();
    ok(&["partition", s(&heat), "--devices", s(&map), "--ai-mode", "structure-native", "--global", "forbid", "--recovery", "rollback", "--checkpoint-interval", "8", "-o", s(&out)]);
    ok(&["verify", s(&out)]);
    let plan = |path: &Path| dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    // 64 places of one number of 4 bytes
    assert_eq!(plan(&out.join("plan.json")).checkpoint.unwrap().bytes_per_checkpoint, 256);
    let (calm, stats, _) = run(&dir, &out, "");
    assert!(stats.contains("\"checkpoint_bytes\":[256,256,256,256]"), "{stats}");
    let joins = |numeric: &str| format!("\n  - {{step: 3, heartbeat: d, declares: {{class: cpu, numeric: {numeric}}}, networks: [cable]}}\n  - {{step: 20, stop_device: b}}");
    let (moved, stats, _) = run(&dir, &out, &joins("f32"));
    assert!(stats.contains("\"to_step\":16}") && stats.contains("\"degraded\":[]"), "{stats}");
    assert_eq!(hash(&moved), hash(&calm));
    let replan = std::fs::read_dir(out.join("replans")).unwrap().map(|f| f.unwrap().path()).max().unwrap();
    assert!(plan(&replan).parts.iter().all(|p| p.target.1 == "f32"));
    let (_, stats, warnings) = run(&dir, &out, &joins("f64"));
    assert!(warnings.contains("W_DEGRADED") && !stats.contains("\"degraded\":[]"), "{warnings}");
    // the device comes back, and the part with it
    let (_, stats, _) = run(&dir, &out, "\n  - {step: 20, stop_device: b}\n  - {step: 30, start_device: b}");
    assert!(stats.contains("\"to_step\":16}") && !stats.contains("\"until_step\":null"), "{stats}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What cannot be saved is said, and nothing is written.
#[test]
fn a_conversion_without_a_state_has_nothing_to_save() {
    let dir = scratch("nothing");
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    let out = dir.join("out");
    let refused = |more: &[&str], code: &str, named: &str| {
        let o = dyne(&[&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("device.yaml")), "--ai-mode", "structure-native", "-o", s(&out)][..], more].concat());
        let e = text(&o.stderr);
        assert!(!o.status.success() && e.contains(code) && e.contains(named) && !out.exists(), "{more:?}: {e}");
    };
    // trained weights, whose repetition nobody examined or allowed: such a model is used once at a time
    let trained = ["--direct-conversion", "forbid", "--max-steps", "3", "--metric-threshold", "none", "--data-gen", "seed=3,count=16"];
    refused(&[&trained[..], &["--recovery", "rollback"]].concat(), "E_BAD_INPUT", "nothing to save");
    refused(&["--recovery", "reconstruct"], "E_MODE_UNSUPPORTED", "made up");
    refused(&["--recovery", "none", "--replicas", "2"], "E_BAD_INPUT", "no effect");
    refused(&["--checkpoint-interval", "0"], "E_BAD_INPUT", "--checkpoint-interval");
    refused(&["--global-replica"], "E_BAD_INPUT", "--global-replica");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two runs that blow up in the same way have the same bits and are wrong: that is never called equal.
#[test]
fn a_run_that_does_not_stay_finite_is_not_called_equal() {
    use dyne_split::num::Format;
    use dyne_split::sn::{self, Data, Distribution, LinearModel, Original, Places, Settings};
    let dir = scratch("overflow");
    let n = 12;
    let rows = (0..n).map(|i: usize| [i.checked_sub(1), Some(i), Some(i + 1).filter(|&j| j < n)].into_iter().flatten().map(|j| (j, if i == j { 1e200 } else { -1e200 })).collect()).collect();
    let step = LinearModel { format: Format::F64, inputs: n, rows, constant: vec![0.0; n] };
    let devices = dyne_split::device_map::DeviceMapInput::from_yaml(MAP).unwrap();
    let settings = Settings { recurrent: true, allow_unverified: true, metric_threshold: None, data: Data::generated(4, 16, Distribution::Uniform), ..Settings::default() };
    let c = sn::convert(&Original::Linear(step), &Places::sequence(n).unwrap(), &devices, &settings).unwrap();
    let (out, file) = (dir.join("out"), dir.join("runtime.yaml"));
    c.write(&out).unwrap();
    std::fs::write(out.join("graph.dcg"), dyne_split::dcg::to_text(&c.coupling)).unwrap();
    std::fs::write(out.join("device.yaml"), MAP).unwrap();
    let go = |events: &str, steps: &str| {
        std::fs::write(&file, format!("step_s: 0.05\nevents:{events}\n")).unwrap();
        dyne(&["run", s(&out), "--skip-verify", "--runtime", s(&file), "--verify-single", "--steps", steps])
    };
    assert!(text(&go(" []", "1").stdout).contains("bit for bit: yes"));
    // with every part, and with one that waits: its places alone may be without a value
    for events in [" []", "\n  - {at_s: 0, stop_device: b}"] {
        let o = go(events, "6");
        let e = text(&o.stderr);
        assert!(!o.status.success() && e.contains("the run gave a value that is not finite") && e.contains("bit for bit: NO"), "{events}: {e} {}", text(&o.stdout));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that lost a device writes that into `resource.yaml`. The ordinary run of the same directory is for the devices
/// the model was made for, and counts what goes to the global model over their networks.
#[test]
fn an_ordinary_run_after_a_loss_is_the_one_before_it() {
    let dir = scratch("after");
    let out = converted(&dir, &[]);
    let plain = |name: &str| {
        let stats = dir.join(name);
        ok(&["run", s(&out), "--verify-single", "--stats", s(&stats)]);
        std::fs::read_to_string(stats).unwrap()
    };
    let (before, written) = (plain("before.json"), std::fs::read_to_string(out.join("resource.yaml")).unwrap());
    run(&dir, &out, "\n  - {step: 10, stop_device: b}");
    assert_ne!(std::fs::read_to_string(out.join("resource.yaml")).unwrap(), written);
    assert_eq!(plain("after.json"), before);
    std::fs::remove_dir_all(&dir).unwrap();
}
