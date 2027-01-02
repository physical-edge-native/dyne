//! A converted controller in the realtime mode (`dyne run --serve`, `dyne_split::sn::limb_run`, issue #561): late and lost messages, the
//! replay, and devices that stop while the body moves.
//!
//! The body and the controller are made up here, with seeded random weights: a trunk with two arms and a tail.
//!
//! Written by an AI assistant (Claude Code), 2026-12-31.

#[allow(dead_code)]
mod common;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use common::{int_attr, model_with, node, numbers_in, tensor, Input};
use dyne_split::plan::PartitionPlan;
use dyne_split::sn::limbs::Ready;

const BODY: &str = r#"<mujoco><worldbody><body name="hull"><freejoint name="root"/><body name="neck"><joint name="turn"/></body>
<body name="arm_a"><joint name="a1"/><joint name="a2"/></body><body name="arm_b"><joint name="b1"/><joint name="b2"/></body><body name="tail"><joint name="t1"/></body>
</body></worldbody></mujoco>"#;
const LIMBS: &str = "mjcf body.xml
part trunk hull turn
part left a1 a2
part right b1 b2
part tail t1
sensor trunk tilt
sensor left encoder in port
sensor right encoder in starboard
joints all turn a1 a2 b1 b2 t1
input state 0 joints all x 2
input state 12 2 at hull
output action 0 joints all
";
/// The part of the body of every output.
const PARTS: [usize; 6] = [0, 1, 1, 2, 2, 3];
const MAP: &str = "networks:
  - {id: bus, kind: wired, latency_s: 0.0001, bandwidth_bps: 100000000, devices: [hub, port, star, end]}
devices:
  - {id: hub, class: cpu, sensors: [tilt]}
  - {id: port, class: cpu, sensors: [encoder], zone: port}
  - {id: star, class: cpu, sensors: [encoder], zone: starboard}
  - {id: end, class: cpu}
";

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn dyne(args: &[&str], input: &[u8]) -> (bool, Vec<u8>, String) {
    let mut p = Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut pipe = p.stdin.take().unwrap();
    let bytes = input.to_vec();
    let writer = std::thread::spawn(move || pipe.write_all(&bytes).is_ok());
    let o = p.wait_with_output().unwrap();
    let _ = writer.join();
    (o.status.success(), o.stdout, String::from_utf8(o.stderr).unwrap())
}

fn split(dir: &Path, out: &str, more: &[&str]) -> (bool, String) {
    let paths = ["m.onnx", "limbs.txt", "data.txt", "map.yaml", out].map(|n| dir.join(n));
    let [model, limbs, data, map, out] = paths.each_ref().map(|p| s(p));
    let mut args = vec!["partition", model, "--ai-mode", "structure-native", "--convert-mode", "train", "--limbs-file", limbs, "--data", data, "--devices", map, "-o", out, "--width", "16", "--summary-dim", "4", "--message-dim", "3", "--rate-hz", "50"];
    args.extend(more);
    let (ok, _, said) = dyne(&args, &[]);
    (ok, said)
}

/// A directory with the converted controller for the synchronous mode in `exact`, and with the same weights for the realtime mode in `live`.
fn prepared(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-limb-run-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, text) in [("body.xml", BODY), ("limbs.txt", LIMBS), ("map.yaml", MAP)] {
        std::fs::write(dir.join(name), text).unwrap();
    }
    let weights = |seed, dims: [usize; 2], name: &str| tensor(name, &dims, &numbers_in(seed, dims[0] * dims[1], -0.4, 0.4), false);
    let nodes = [node("Concat", &["state"], "x", &[int_attr("axis", 1)]), node("MatMul", &["x", "a"], "h", &[]), node("Tanh", &["h"], "t", &[]), node("MatMul", &["t", "b"], "action", &[])];
    let model = model_with(&nodes, &[weights(1, [14, 12], "a"), weights(2, [12, 6], "b")], &[Input { name: "state", int: false, dims: &[Some(1), Some(14)] }], &["action"], false, 18);
    std::fs::write(dir.join("m.onnx"), model).unwrap();
    let lines: Vec<String> = (0..64).map(|k| numbers_in(100 + k, 14, -1.0, 1.0).iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ")).collect();
    std::fs::write(dir.join("data.txt"), lines.join("\n") + "\n").unwrap();
    let (ok, said) = split(&dir, "exact", &["--max-steps", "30"]);
    assert!(ok, "{said}");
    let (ok, said) = split(&dir, "live", &["--resume", s(&dir.join("exact")), "--max-steps", "0", "--mode", "realtime", "--allow-unverified"]);
    assert!(ok, "{said}");
    dir
}

/// The inputs of `steps` uses, and as bytes.
fn inputs(steps: usize) -> (Vec<Vec<f32>>, Vec<u8>) {
    let x: Vec<Vec<f32>> = (0..steps).map(|k| numbers_in(900 + k as u64, 14, -1.0, 1.0).iter().map(|&v| v as f32).collect()).collect();
    let bytes = x.iter().flatten().flat_map(|v| f64::from(*v).to_le_bytes()).collect();
    (x, bytes)
}

struct Served {
    outputs: Vec<Vec<f32>>,
    stats: String,
    said: String,
}

impl Served {
    fn number(&self, key: &str) -> f64 {
        self.stats.split(&format!("\"{key}\":")).nth(1).unwrap_or_else(|| panic!("{key}: {}", self.stats)).split([',', '}']).next().unwrap().parse().unwrap()
    }
}

fn serve(dir: &Path, runtime: &str, bytes: &[u8]) -> Served {
    std::fs::write(dir.join("runtime.yaml"), runtime).unwrap();
    let (live, file, stats, record) = (dir.join("live"), dir.join("runtime.yaml"), dir.join("stats.json"), dir.join("record"));
    let (ok, out, said) = dyne(&["run", s(&live), "--serve", "--runtime", s(&file), "--stats", s(&stats), "--record", s(&record)], bytes);
    assert!(ok, "{said}");
    let numbers = &out[out.iter().position(|&b| b == b'\n').unwrap() + 1..];
    let all: Vec<f32> = numbers.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32).collect();
    let r = Served { outputs: all.chunks(6).map(<[f32]>::to_vec).collect(), stats: std::fs::read_to_string(stats).unwrap(), said };
    assert_eq!(r.outputs.len(), bytes.len() / (8 * 14), "an answer to every use");
    assert!(r.outputs.iter().flatten().all(|v| v.is_finite()));
    // the record is of this run, and gives it again bit for bit
    let (ok, replayed, said) = dyne(&["replay", s(&record)], &[]);
    assert!(ok && String::from_utf8(replayed).unwrap().contains("\"first_difference\":null"), "{said}");
    r
}

#[test]
fn late_and_lost_messages_do_not_stop_a_controller() {
    let dir = prepared("late");
    let (x, bytes) = inputs(40);
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("live/plan.json")).unwrap()).unwrap();
    assert_eq!((plan.mode.as_str(), plan.guarantees.stability.status.as_str(), plan.parts.len()), ("realtime", "unverified", 4));
    assert!(plan.global.is_some() && plan.kind == "structure_native");
    // in time it is the model on one device, bit for bit
    let ready = Ready::from_dir(&dir.join("exact")).unwrap();
    let calm = serve(&dir, "events: []\n", &bytes);
    assert_eq!(calm.outputs, x.iter().map(|x| ready.single(x, false)).collect::<Vec<_>>());
    assert_eq!((calm.number("stale_values_used"), calm.number("zeros_used"), calm.number("lost_messages")), (0.0, 0.0, 0.0));
    assert!(calm.stats.contains("\"stability\":\"unverified\"") && calm.stats.contains("\"taken_over\":[]"), "{}", calm.stats);
    // a step is 0.02 s. What a part gets from others: per round 1 message for a limb and 3 for the trunk (12 in 2 rounds), and a correction (3
    // of the 4 come from another device); the global model gets 3 summaries from other devices
    let crossing = 12.0 + 3.0 + 3.0;
    let mut before = calm.outputs.clone();
    for steps in [1usize, 2, 4] {
        let r = serve(&dir, &format!("message_delay_s: {}\n", 0.02 * steps as f64), &bytes);
        // every one of them is late, but in the first steps the global model has no summary to use and does not answer
        // (3 uses less), and the part on its own device has no correction either (1 more)
        assert_eq!(r.number("stale_values_used") + r.number("zeros_used"), 40.0 * crossing - 2.0 * steps as f64, "{steps}: {}", r.said);
        assert_ne!(r.outputs, before);
        assert!(r.said.contains("values of an earlier use"), "{}", r.said);
        before = r.outputs;
    }
    // half a step: the first exchange of a use is in time, the later ones are not
    let half = serve(&dir, "message_delay_s: 0.011\n", &bytes);
    assert!(half.number("stale_values_used") > 0.0 && half.number("stale_values_used") < 40.0 * crossing, "{}", half.said);
    // one in ten lost, by the seed
    let lossy = |seed: u32| serve(&dir, &format!("drop_rate: 0.1\nseed: {seed}\n"), &bytes);
    let (a, b, c) = (lossy(3), lossy(3), lossy(4));
    assert_eq!((&a.outputs, a.number("lost_messages")), (&b.outputs, b.number("lost_messages")));
    assert_ne!(a.outputs, c.outputs);
    let (lost, sent) = (a.number("lost_messages"), 40.0 * crossing);
    assert!(lost > 0.05 * sent && lost < 0.15 * sent, "{lost} of {sent}");
    assert!(a.number("stale_values_used") + a.number("zeros_used") >= lost);
    // everything lost: every part goes by its own inputs
    let alone = serve(&dir, "drop_rate: 1\n", &bytes);
    assert_eq!(alone.number("stale_values_used"), 0.0);
    // what is refused
    let fails = |args: &[&str]| {
        let (ok, _, said) = dyne(args, &bytes);
        assert!(!ok, "{args:?}");
        said
    };
    let (exact, live, file) = (dir.join("exact"), dir.join("live"), dir.join("runtime.yaml"));
    assert!(fails(&["run", s(&exact), "--serve", "--runtime", s(&file)]).contains("--mode realtime"));
    assert!(fails(&["run", s(&live), "--serve", "--verify-single"]).contains("E_MODE_UNSUPPORTED"));
    assert!(fails(&["run", s(&live)]).contains("--serve"));
    std::fs::write(&file, "message_delay_s: -1\n").unwrap();
    assert!(fails(&["run", s(&live), "--serve", "--runtime", s(&file)]).contains("message_delay_s"));
    assert!(split(&dir, "no", &["--max-steps", "0", "--mode", "realtime"]).1.contains("E_STABILITY_UNVERIFIED"));
    // a changed weight in the record's copy is noticed
    let weights = dir.join("record/model/parts/part-0001.weights.bin");
    let mut w = std::fs::read(&weights).unwrap();
    w[9] ^= 1;
    std::fs::write(&weights, w).unwrap();
    assert!(fails(&["replay", s(&dir.join("record"))]).contains("SHA-256"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The training on late messages takes the very values of the run: on the answers a model gave in the realtime mode, its own first difference is zero,
/// with the delay of that run and with no other.
#[test]
fn a_training_on_late_messages_uses_the_values_of_the_run() {
    let dir = prepared("learn-late");
    let (x, bytes) = inputs(40);
    let answers = serve(&dir, "message_delay_s: 0.04\n", &bytes).outputs;
    // two recorded runs: the same one twice, so that the second has steps before it that are not its own
    let line = |(x, y): (&Vec<f32>, &Vec<f32>)| x.iter().chain(y).map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ");
    let lines: Vec<String> = x.iter().zip(&answers).map(line).collect();
    std::fs::write(dir.join("data.txt"), [&lines[..], &lines[..]].concat().join("\n") + "\n").unwrap();
    std::fs::write(dir.join("runs.txt"), "40 40\n").unwrap();
    let (from, runs) = (dir.join("exact"), dir.join("runs.txt"));
    let first = |late: &str, lost: &str| -> f64 {
        let out = dir.join("learnt");
        let _ = std::fs::remove_dir_all(&out);
        let paths = ["m.onnx", "limbs.txt", "data.txt", "map.yaml"].map(|n| dir.join(n));
        let [model, limbs, data, map] = paths.each_ref().map(|p| s(p));
        let (ok, said, wrong) = dyne(&["partition", model, "--ai-mode", "structure-native", "--convert-mode", "train", "--limbs-file", limbs, "--data", data, "--devices", map, "-o", s(&out), "--width", "16", "--summary-dim", "4", "--message-dim", "3", "--rate-hz", "50",
            "--resume", s(&from), "--max-steps", "1", "--run-lengths", s(&runs), "--late-steps", late, "--lost-shares", lost], &[]);
        assert!(ok, "{wrong}");
        let said = String::from_utf8(said).unwrap();
        said.split("mean squared difference ").nth(1).unwrap_or_else(|| panic!("{said}")).split(' ').next().unwrap().parse().unwrap()
    };
    assert!(first("2", "0") < 1e-10, "{}", first("2", "0"));
    for (late, lost) in [("0", "0"), ("1", "0"), ("3", "0"), ("2", "0.5"), ("2", "1")] {
        assert!(first(late, lost) > 1e-5, "{late} steps late, {lost} lost: {}", first(late, lost));
    }
    // what is refused
    let refused = |more: &[&str]| {
        let (ok, said) = split(&dir, "no", &[&["--max-steps", "1"], more].concat());
        assert!(!ok && said.contains("E_BAD_INPUT"), "{more:?}: {said}");
        said
    };
    assert!(refused(&["--late-steps", "1"]).contains("--run-lengths"));
    assert!(refused(&["--run-lengths", s(&runs), "--late-steps", "65"]).contains("--late-steps"));
    assert!(refused(&["--run-lengths", s(&runs), "--lost-shares", "1.1"]).contains("--lost-shares"));
    for wrong in ["40 39", "40 41", "forty"] {
        std::fs::write(&runs, wrong).unwrap();
        assert!(refused(&["--run-lengths", s(&runs)]).contains("--run-lengths"));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn others_take_over_when_a_device_stops() {
    let dir = prepared("stop");
    let (x, bytes) = inputs(80);
    let ready = Ready::from_dir(&dir.join("exact")).unwrap();
    let one: Vec<Vec<f32>> = x.iter().map(|x| ready.single(x, false)).collect();
    let same = |r: &Served, k: usize| r.outputs[k] == one[k];
    let global = ready.plan.global.as_ref().unwrap().device.clone();
    let limb = if global == "port" { "star" } else { "port" };
    let of = |device: &str| ["hub", "port", "star", "end"].iter().position(|d| *d == device).unwrap();
    for (device, with_global) in [(limb, false), (global.as_str(), true)] {
        // it stops when step 20 has finished
        let r = serve(&dir, &format!("sensors_from_other_devices: true\nevents:\n  - {{step: 20, stop_device: {device}}}\n"), &bytes);
        let taken = r.stats.split("\"taken_over\":[").nth(1).unwrap().split(']').next().unwrap().to_string();
        let at: usize = taken.split("\"step\":").nth(1).unwrap().split(',').next().unwrap().parse().unwrap();
        assert!((21..50).contains(&at) && taken.contains(&format!("\"from\":\"{device}\"")), "{taken}");
        assert_eq!(taken.contains("global_model"), with_global, "{taken}");
        // until then its outputs stay the last ones, and the others go on
        let own: Vec<usize> = (0..6).filter(|&e| PARTS[e] == of(device)).collect();
        assert!(!own.is_empty() && (21..at).all(|k| own.iter().all(|&e| r.outputs[k][e] == r.outputs[20][e])));
        assert!((0..=20).all(|k| same(&r, k)) && (21..at).all(|k| !same(&r, k)));
        // then everything is computed again, as if nothing had been
        assert!((at + 1..80).all(|k| same(&r, k)), "{device} {at}");
        assert_eq!(r.said.contains("W_DEGRADED") && r.stats.contains("\"reason\":\"no_global\""), with_global, "{}", r.said);
        if with_global {
            assert!(r.stats.contains(&format!("\"from_step\":21,\"until_step\":{at},\"reason\":\"no_global\"")), "{}", r.stats);
        }
        assert!(r.stats.contains("\"sensors_from_other_devices\":true"));
        // the plan that was put in place says what is assumed
        let plan = std::fs::read_to_string(dir.join("live").join(r.stats.split("\"plan\":\"").nth(1).unwrap().split('"').next().unwrap())).unwrap();
        assert!(plan.contains("assumed, as the runtime file says"));
        // the time from the stop to the switch: more than the time without a heartbeat that counts as a loss
        let at_s: f64 = taken.split("\"at_s\":").nth(1).unwrap().split(',').next().unwrap().parse().unwrap();
        assert!(at_s > 21.0 * 0.02 + 0.2 && at_s < 21.0 * 0.02 + 0.5, "{at_s}");
    }
    // the device is back: its part of the body goes home
    let r = serve(&dir, &format!("sensors_from_other_devices: true\nevents:\n  - {{step: 10, stop_device: {limb}}}\n  - {{step: 45, start_device: {limb}}}\n"), &bytes);
    assert!(r.stats.contains(&format!("\"to\":\"{limb}\"")) && same(&r, 79), "{}", r.stats);
    // late messages and a loss together
    serve(&dir, &format!("sensors_from_other_devices: true\nmessage_delay_s: 0.04\ndrop_rate: 0.1\nevents:\n  - {{step: 20, stop_device: {global}}}\n"), &bytes);
    // nobody takes over (`on_loss: go_on`): the outputs of the part stay the last ones, the others go on, and the part is back with its device
    let r = serve(&dir, &format!("on_loss: go_on\nevents:\n  - {{step: 20, stop_device: {global}}}\n  - {{step: 60, start_device: {global}}}\n"), &bytes);
    let own: Vec<usize> = (0..6).filter(|&e| PARTS[e] == of(&global)).collect();
    assert!((21..=60).all(|k| own.iter().all(|&e| r.outputs[k][e] == r.outputs[20][e])) && !same(&r, 60) && same(&r, 79));
    assert!(r.stats.contains("\"taken_over\":[]") && r.stats.contains("\"switches\":[]") && r.said.contains("not computed from step 21 to step 61, and not taken over"), "{}", r.said);
    assert!(r.stats.contains("\"reason\":\"no_global\"") && !r.stats.contains("\"until_step\":null"));
    // without the assumption nobody can take over
    std::fs::write(dir.join("runtime.yaml"), format!("events:\n  - {{step: 20, stop_device: {limb}}}\n")).unwrap();
    let (ok, _, said) = dyne(&["run", s(&dir.join("live")), "--serve", "--runtime", s(&dir.join("runtime.yaml"))], &bytes);
    assert!(!ok && said.contains("E_NO_FALLBACK"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The global model is on a device of its own that the map names (issue #584): when it stops, every part of the body keeps its
/// device, and the controller goes on without corrections.
#[test]
fn a_controller_goes_on_when_the_named_device_of_the_global_model_stops() {
    let dir = prepared("named");
    let server = MAP.replace("star, end]", "star, end, server]").replace("networks:", "global_model: server\nnetworks:") + "  - {id: server, class: cpu, parts: false}\n";
    std::fs::write(dir.join("map.yaml"), &server).unwrap();
    std::fs::remove_dir_all(dir.join("live")).unwrap();
    let (ok, said) = split(&dir, "live", &["--resume", s(&dir.join("exact")), "--max-steps", "0", "--mode", "realtime", "--allow-unverified"]);
    assert!(ok, "{said}");
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("live/plan.json")).unwrap()).unwrap();
    assert!(plan.global.unwrap().device == "server" && plan.parts.len() == 4 && plan.kind == "structure_native");
    let (x, bytes) = inputs(60);
    let ready = Ready::from_dir(&dir.join("exact")).unwrap();
    let r = serve(&dir, "events:\n  - {step: 20, stop_device: server}\n", &bytes);
    let same = |k: usize| r.outputs[k] == ready.single(&x[k], false);
    assert!((0..=20).all(same) && !(22..60).any(same));
    assert!(r.said.contains("W_DEGRADED") && r.stats.contains("\"from_step\":21,\"until_step\":null,\"reason\":\"no_global\""), "{}", r.stats);
    assert!(r.stats.contains("\"taken_over\":[]"), "{}", r.stats);
    // the same bits with another number of steps without it
    let back = serve(&dir, "events:\n  - {step: 20, stop_device: server}\n  - {step: 30, start_device: server}\n", &bytes);
    assert!(back.outputs[59] == ready.single(&x[59], false) && back.outputs[25] == r.outputs[25], "{}", back.stats);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With `heartbeats: messages` a device that stops is noticed after the steps the setting says, and not after three heartbeats (issue #643). Where
/// messages get lost, a device that runs can be taken as lost; the run counts that, and the device is back with its next message.
#[test]
fn a_device_is_missed_by_its_messages_within_a_few_steps() {
    let dir = prepared("missed");
    let (_, bytes) = inputs(60);
    let taken = "sensors_from_other_devices: true\n";
    let stop = "sensors_from_other_devices: true\nevents:\n  - {step: 10, stop_device: port}\n";
    let losses = |r: &Served| r.stats.split("\"losses\":").nth(1).unwrap().split(']').next().unwrap().to_string();
    let after = |r: &Served| (r.number("after_s"), losses(r).matches("\"device\"").count());
    // a step is 0.02 s: silent for longer than 0.3 s
    let own = serve(&dir, stop, &bytes);
    assert!(after(&own).0 > 0.28 && after(&own).0 <= 0.32 && after(&own).1 == 1, "{}", losses(&own));
    for n in [1u32, 2, 3, 8] {
        let r = serve(&dir, &format!("heartbeats: messages\nlost_after_steps: {n}\n{stop}"), &bytes);
        assert_eq!(after(&r), (0.02 * f64::from(n), 1), "{}", losses(&r));
        // nothing is sent more often for it
        assert_eq!(r.outputs[..10], own.outputs[..10]);
    }
    let noisy = |n: u32, rate: &str| serve(&dir, &format!("heartbeats: messages\nlost_after_steps: {n}\ndrop_rate: {rate}\nseed: 5\n{taken}"), &bytes);
    let alarms = |r: &Served| losses(r).matches("\"stopped_at_s\":null").count();
    let (one, many) = (noisy(1, "0.5"), noisy(8, "0.5"));
    assert!(alarms(&one) > 0 && one.said.contains(&format!("{} times a device was taken as lost that was running", alarms(&one))), "{} {}", losses(&one), one.said);
    assert!(one.stats.contains("\"cause\":\"device_returned\""));
    assert_eq!(alarms(&many), 0, "{}", losses(&many));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The record of a controller holds the inputs and which step every used value is of (issue #672). Without one of either, or with another step, the replay differs or
/// stops.
#[test]
fn everything_in_a_controllers_record_is_needed() {
    let dir = prepared("record");
    let (_, bytes) = inputs(20);
    serve(&dir, "message_delay_s: 0.011\ndrop_rate: 0.1\nseed: 3\n", &bytes);
    let record = dir.join("record/record.txt");
    let whole = std::fs::read_to_string(&record).unwrap();
    let lines: Vec<String> = whole.lines().map(str::to_string).collect();
    let step = lines.iter().position(|l| l.starts_with("step 8 ")).unwrap();
    let end = (step..lines.len()).find(|&i| lines[i].starts_with("state ")).unwrap();
    let same = |lines: &[String]| {
        std::fs::write(&record, lines.join("\n") + "\n").unwrap();
        let (ok, said, _) = dyne(&["replay", s(&dir.join("record"))], &[]);
        ok && String::from_utf8(said).unwrap().contains("\"first_difference\":null")
    };
    assert!(same(&lines));
    let inputs: Vec<usize> = (step..end).filter(|&i| lines[i].starts_with("input ")).collect();
    assert_eq!(inputs.len(), 14);
    for i in inputs {
        let mut l = lines.clone();
        l.remove(i);
        assert!(!same(&l), "without {}", lines[i]);
    }
    let arrivals = (step..end).find(|&i| lines[i].starts_with("arrivals ")).unwrap();
    let used: Vec<String> = lines[arrivals][9..].split(',').map(str::to_string).collect();
    assert!(used.contains(&"8".to_string()) && used.contains(&"7".to_string()), "{used:?}");
    let with = |used: &[String]| {
        let mut l = lines.clone();
        l[arrivals] = format!("arrivals {}", used.join(","));
        l
    };
    let mut quiet = 0;
    for k in 0..used.len() {
        let mut less = used.clone();
        less.remove(k);
        assert!(!same(&with(&less)), "without value {k}");
        let with_other = |other: &str| {
            let mut changed = used.clone();
            changed[k] = other.to_string();
            used[k] != other && !same(&with(&changed))
        };
        // (a message of zeros that never came makes no difference: four are such in this step)
        quiet += usize::from(used[k] != "-" && !with_other("-"));
        assert!(with_other(if used[k] == "8" { "7" } else { "8" }), "value {k} is of step {}", used[k]);
    }
    assert!(quiet <= 4, "{quiet}");
    std::fs::remove_dir_all(&dir).unwrap();
}
