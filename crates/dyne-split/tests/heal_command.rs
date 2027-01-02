//! The commands of self-healing and operation (issue #561), through the program `dyne`: fallback plans at the
//! split, a run with a lost device, its statistics and record, the replay, and replacing a part's description.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const HEAT: &str = "\
[problem]
kind = \"heat\"
grid = [18, 12]
spacing = 0.05
dt = 0.001
steps = 40

[coefficients]
alpha = 0.5
";

const MAP: &str = "\
networks:
  - {id: cable, kind: wired, devices: [a, b, c]}
devices:
  - {id: a, class: cpu}
  - {id: b, class: cpu}
  - {id: c, class: cpu}
";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-heal-command-{}-{name}", std::process::id()));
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

fn ok(args: &[&str]) -> String {
    let o = dyne(args);
    assert!(o.status.success(), "dyne {args:?}: {}", text(&o.stderr));
    text(&o.stdout)
}

fn fails(args: &[&str], code: &str) -> String {
    let o = dyne(args);
    assert_eq!(o.status.code(), Some(1), "dyne {args:?}: {}", text(&o.stdout));
    let e = text(&o.stderr);
    assert!(e.contains(&format!("{{\"code\":\"{code}\"")), "{e}");
    e
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap()
}

/// The directory with the problem, the device map and the output of `dyne partition` with fallback plans.
fn prepared(name: &str, more: &[&str]) -> (PathBuf, PathBuf) {
    let dir = scratch(name);
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    let out = dir.join("out");
    let mut args = vec!["partition", "heat.toml", "--devices", "device.yaml", "-o", "out"];
    args.extend_from_slice(more);
    let o = Command::new(env!("CARGO_BIN_EXE_dyne")).current_dir(&dir).args(&args).output().unwrap();
    assert!(o.status.success(), "{}", text(&o.stderr));
    (dir, out)
}

#[test]
fn a_split_with_fallback_plans_a_lost_device_and_the_replay() {
    let (dir, out) = prepared("run", &["--checkpoint-interval", "8"]);
    let plan = read(&out.join("plan.json"));
    assert!(plan.contains("{\"failed_device\":\"b\",\"plan\":\"fallback/without-b.json\"}"), "{plan}");
    assert!(plan.contains("\"checkpoint_on\":[\"a\"]"));
    // the split that takes over has the same guarantee of stability as the one before (REQ-ST-4)
    let stability = |plan: &str| plan.split("\"stability\":").nth(1).unwrap().split("]}").next().unwrap().to_string();
    assert!(stability(&plan).contains("\"status\":\"verified\""), "{plan}");
    for lost in ["a", "b", "c"] {
        let file = out.join("fallback").join(format!("without-{lost}.json"));
        if file.exists() {
            assert_eq!(stability(&read(&file)), stability(&plan), "{lost}");
        }
    }
    assert!(out.join("fallback/without-b.json").exists());
    // the ordinary check, and the check of one fallback plan
    ok(&["verify", s(&out)]);
    let v = ok(&["verify", s(&out), "--plan", "fallback/without-b.json"]);
    assert!(v.contains("the plan without b is valid: 2 parts"), "{v}");
    fails(&["verify", s(&out), "--plan", "fallback/without-z.json"], "E_PLAN_INVALID");
    // a fallback plan for another device map is noticed
    let map = read(&out.join("device.yaml"));
    std::fs::write(out.join("device.yaml"), map.replace("id: c, class: cpu", "id: c, class: cpu, flops: 5")).unwrap();
    assert!(fails(&["verify", s(&out), "--plan", "fallback/without-b.json"], "E_PLAN_INVALID").contains("devices_sha256"));
    std::fs::write(out.join("device.yaml"), map).unwrap();
    // the run without events equals one device
    let plain = ok(&["run", s(&out), "--record", s(&dir.join("plain")), "--stats", s(&dir.join("plain.json")), "--verify-single"]);
    assert!(plain.contains("equal to one device bit for bit: yes"), "{plain}");
    // b stops after step 20 has finished
    std::fs::write(dir.join("runtime.yaml"), "version: 1\nevents:\n  - {step: 20, stop_device: b}\n").unwrap();
    let ran = ok(&["run", s(&out), "--runtime", s(&dir.join("runtime.yaml")), "--stats", s(&dir.join("stats.json")), "--record", s(&dir.join("rec")), "--verify-single"]);
    assert!(ran.contains("2 parts ran 40 steps") && ran.contains("equal to one device bit for bit: yes"), "{ran}");
    assert_eq!(ran.lines().next().unwrap().rsplit(' ').next(), plain.lines().next().unwrap().rsplit(' ').next());
    let stats = read(&dir.join("stats.json"));
    assert!(stats.contains("\"rollbacks\":[{\"noticed_at_step\":21,\"to_step\":16}]"), "{stats}");
    assert!(stats.contains("\"switches\":[{\"step\":16,") && stats.contains("\"cause\":\"device_lost\",\"device\":\"b\",\"to\":\"fallback\",\"revision\":2,\"changed\":true"), "{stats}");
    assert!(stats.contains("\"plan\":\"replans/0001-step-16.json\"") && stats.contains("\"changed\":false"), "{stats}");
    // every device that goes on switched at that step; and the largest value after every step is there
    assert!(stats.contains("\"moved_units\":") && stats.contains("\"devices\":[\"a\",\"c\"]"), "{stats}");
    let maxima = stats.split("\"step_max\":[").nth(1).unwrap().split(']').next().unwrap();
    assert_eq!(maxima.split(',').count(), 40);
    // a wave problem runs under self-healing too
    std::fs::write(dir.join("wave.toml"), "[problem]\nkind = \"wave\"\ngrid = [10, 6]\nspacing = 0.05\ndt = 0.001\nsteps = 20\n\n[coefficients]\nc = 20\n").unwrap();
    let wave = dir.join("wave-out");
    ok(&["partition", s(&dir.join("wave.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&wave), "--checkpoint-interval", "8"]);
    std::fs::write(dir.join("wave-runtime.yaml"), "events:\n  - {step: 12, stop_device: b}\n").unwrap();
    let ran = ok(&["run", s(&wave), "--runtime", s(&dir.join("wave-runtime.yaml")), "--verify-single"]);
    assert!(ran.contains("2 parts ran 20 steps") && ran.contains("equal to one device bit for bit: yes"), "{ran}");
    // the same hash as the plain run prints
    let plain_wave = ok(&["run", s(&wave)]);
    assert_eq!(ran.lines().next().unwrap().rsplit(' ').next(), plain_wave.lines().find(|l| l.contains("sha256 of the final values")).unwrap().rsplit(' ').next());
    // the plan that was put in place is the fallback plan, and resource.yaml says what was observed
    let installed = read(&out.join("replans/0001-step-16.json"));
    assert_eq!(installed, read(&out.join("fallback/without-b.json")));
    let resource = read(&out.join("resource.yaml"));
    assert!(resource.starts_with("version: 1\nrevision: 2\n") && resource.contains("alive: false"), "{resource}");
    assert_eq!(read(&out.join("device.yaml")), MAP);
    // the record replays to the same states; with a flipped bit the replay names the step and the part
    let replayed = ok(&["replay", s(&dir.join("rec"))]);
    assert!(replayed.ends_with("{\"first_difference\":null,\"steps\":40}\n"), "{replayed}");
    let (_, out2) = prepared("run2", &[]);
    let dir2 = out2.parent().unwrap().to_path_buf();
    std::fs::write(dir2.join("runtime.yaml"), "events:\n  - {step: 13, flip_bit: 0, part: 1}\n").unwrap();
    ok(&["run", s(&out2), "--runtime", s(&dir2.join("runtime.yaml")), "--record", s(&dir2.join("rec"))]);
    // (a result, not an error: on standard output without a code, and the exit status 1)
    let differs = |args: &[&str]| {
        let o = dyne(args);
        assert_eq!((o.status.code(), text(&o.stderr).as_str()), (Some(1), ""), "{args:?}");
        text(&o.stdout)
    };
    let found = differs(&["replay", s(&dir2.join("rec/record.txt"))]);
    assert!(found.contains("step 13, part 1") && found.contains("\"first_difference\":{\"step\":13,\"part\":1,\"recorded_sha256\":\"") && found.contains("\"steps\":40"), "{found}");
    // against a clean record of the same run
    ok(&["run", s(&out2), "--record", s(&dir2.join("clean"))]);
    let compared = differs(&["replay", s(&dir2.join("clean")), "--compare", s(&dir2.join("rec"))]);
    assert!(compared.contains("\"first_difference\":{\"step\":13,\"part\":1,"), "{compared}");
    std::fs::remove_dir_all(&dir).unwrap();
    std::fs::remove_dir_all(&dir2).unwrap();
}

#[test]
fn a_device_without_a_fallback_plan_and_the_settings_of_the_split() {
    let dir = scratch("spof");
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    std::fs::write(dir.join("one.yaml"), "networks:\n  - {id: cable, kind: wired, devices: [only]}\ndevices:\n  - {id: only, class: cpu}\n").unwrap();
    let out = dir.join("out");
    let e = fails(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("one.yaml")), "-o", s(&out), "--recovery", "rollback"], "E_NO_FALLBACK");
    assert!(e.contains("\"device\":\"only\""), "{e}");
    assert!(!out.exists());
    ok(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("one.yaml")), "-o", s(&out), "--allow-no-fallback"]);
    let plan = read(&out.join("plan.json"));
    assert!(plan.contains("\"fallbacks\":[{\"failed_device\":\"only\",\"plan\":null,\"reason\":"), "{plan}");
    fails(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("one.yaml")), "-o", s(&dir.join("x")), "--recovery", "sometimes"], "E_BAD_INPUT");
    // made-up state is recorded as approximate in the plan
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    let out3 = dir.join("out3");
    ok(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&out3), "--recovery", "reconstruct"]);
    assert!(read(&out3.join("plan.json")).contains("\"recovery\":\"approximate\""));
    std::fs::write(dir.join("runtime.yaml"), "events:\n  - {step: 20, stop_device: c}\n").unwrap();
    ok(&["run", s(&out3), "--runtime", s(&dir.join("runtime.yaml")), "--stats", s(&dir.join("stats.json"))]);
    let stats = read(&dir.join("stats.json"));
    assert!(stats.contains("\"reconstructed\":[{\"part\":") && stats.contains("\"step\":21}]") && stats.contains("\"code\":\"W_DEGRADED\""), "{stats}");
    assert!(stats.contains("\"rollbacks\":[]"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn replacing_one_parts_description_changes_one_hash_or_nothing() {
    let (dir, out) = prepared("replace", &["--allow-no-fallback"]);
    let before = read(&out.join("plan.json"));
    let part1 = read(&out.join("parts/part-0001.json"));
    let part0 = read(&out.join("parts/part-0000.json"));
    // a network that is not named computes nothing: refused, and nothing changes
    let nameless = part1.replace("\"solver\":\"classical\"", "\"solver\":\"neural\"");
    assert_ne!(nameless, part1);
    std::fs::write(dir.join("nameless.json"), &nameless).unwrap();
    fails(&["replace", s(&out), "--part", "1", "--artifact", s(&dir.join("nameless.json"))], "E_PLAN_INVALID");
    assert_eq!((read(&out.join("plan.json")), read(&out.join("parts/part-0001.json"))), (before.clone(), part1.clone()));
    // the same form in another version
    let new = part1.replacen('{', "{\"note\":\"second version\",", 1);
    std::fs::write(dir.join("new.json"), &new).unwrap();
    let said = ok(&["replace", s(&out), "--part", "1", "--artifact", s(&dir.join("new.json"))]);
    assert!(said.starts_with("part 1: parts/part-0001.json replaced"), "{said}");
    assert_eq!(read(&out.join("parts/part-0001.json")), new);
    assert_eq!(read(&out.join("parts/part-0000.json")), part0);
    let after = read(&out.join("plan.json"));
    let hashes = |t: &str| -> Vec<String> { t.match_indices("\"artifact_sha256\":\"").map(|(i, m)| t[i + m.len()..i + m.len() + 64].to_string()).collect() };
    let (hb, ha) = (hashes(&before), hashes(&after));
    assert_eq!(hb.len(), 3);
    assert_eq!((&hb[0], &hb[2]), (&ha[0], &ha[2]));
    assert_ne!(hb[1], ha[1]);
    ok(&["verify", s(&out)]);
    // another form: refused with both forms, and nothing changes
    let other = part1.replace("\"halo_width\":1", "\"halo_width\":2");
    assert_ne!(other, part1);
    std::fs::write(dir.join("other.json"), &other).unwrap();
    let e = fails(&["replace", s(&out), "--part", "1", "--artifact", s(&dir.join("other.json"))], "E_INTERFACE_MISMATCH");
    assert!(e.contains("\"expected\":") && e.contains("\"actual\":"), "{e}");
    assert_eq!(read(&out.join("plan.json")), after);
    assert_eq!(read(&out.join("parts/part-0001.json")), new);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn healing_yaml_of_another_version_is_refused() {
    let (dir, out) = prepared("version", &["--recovery", "rollback"]);
    std::fs::write(dir.join("calm.yaml"), "version: 1\n").unwrap();
    // settings of a later version are not read as if they were of this one
    let healing = read(&out.join("healing.yaml"));
    for other in ["version: 2", "vers: 1"] {
        std::fs::write(out.join("healing.yaml"), healing.replace("version: 1", other)).unwrap();
        for command in [&["verify", s(&out)][..], &["run", s(&out), "--runtime", s(&dir.join("calm.yaml"))]] {
            assert!(fails(command, "E_BAD_INPUT").contains("version"), "{other} {command:?}");
        }
    }
    std::fs::write(out.join("healing.yaml"), healing).unwrap();
    ok(&["verify", s(&out)]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn observations_rewrite_resource_yaml_and_an_unchanged_plan_is_not_switched() {
    let (dir, out) = prepared("observe", &["--recovery", "none"]);
    // the same content under another name: nothing; lost messages and an observed strength: new revisions
    std::fs::write(dir.join("same.yaml"), MAP).unwrap();
    std::fs::write(
        dir.join("runtime.yaml"),
        "events:\n  - {step: 5, device_yaml: same.yaml}\n  - {step: 10, lose_messages: 20, network: cable}\n  - {step: 20, heartbeat: a, pos: [0, 0, 0], zone: hall}\n  - {step: 25, heartbeat: a, zone: lab}\n",
    )
    .unwrap();
    let ran = ok(&["run", s(&out), "--runtime", s(&dir.join("runtime.yaml")), "--stats", s(&dir.join("stats.json")), "--verify-single"]);
    assert!(ran.contains("equal to one device bit for bit: yes"), "{ran}");
    let resource = read(&out.join("resource.yaml"));
    // twenty misses in a row: the strength was halved twice; then the device was seen in another zone. The run loses no message itself, so after a
    // hundred arrivals in a row the strength is the declared one again, and that is recorded like every other change
    assert!(resource.contains("observed_strength: 1\n"), "{resource}");
    assert!(resource.starts_with("version: 1\nrevision: 5\n"), "{resource}");
    assert!(resource.contains("zone: lab"), "{resource}");
    let stats = read(&dir.join("stats.json"));
    assert_eq!(stats.matches("\"cause\":\"strength_changed\",\"subject\":\"cable\"").count(), 3, "{stats}");
    assert!(stats.contains("\"cause\":\"device_moved\",\"subject\":\"a\""), "{stats}");
    // the plans made again have the same parts and interfaces: recorded, not switched
    assert!(stats.contains("\"changed\":false") && !stats.contains("\"changed\":true"), "{stats}");
    assert!(!out.join("replans").exists());
    // a runtime file with an unknown key is refused
    std::fs::write(dir.join("bad.yaml"), "events:\n  - {step: 1, explode: a}\n").unwrap();
    fails(&["run", s(&out), "--runtime", s(&dir.join("bad.yaml"))], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_global_components_actor_stops_and_the_parts_go_on_without_it() {
    let dir = scratch("global");
    std::fs::write(dir.join("poisson.toml"), "[problem]\nkind = \"poisson\"\ngrid = [10, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&dir.join("poisson.toml")), "--devices", "4", "-o", s(&out)]);
    let count = |stats: &str| stats.split("\"iterations\":").nth(1).unwrap().split(',').next().unwrap().parse::<u64>().unwrap();
    // nothing happens: the plain iteration, with its history
    std::fs::write(dir.join("none.yaml"), "version: 1\n").unwrap();
    ok(&["run", s(&out), "--runtime", s(&dir.join("none.yaml")), "--stats", s(&dir.join("whole.json"))]);
    let whole = read(&dir.join("whole.json"));
    assert!(whole.contains("\"global_lost_after\":null") && whole.contains("\"status\":[]") && whole.contains("\"converged\":true"), "{whole}");
    // the actor stops after 3 iterations: degraded is reported, the solve still converges, in more iterations
    std::fs::write(dir.join("stop.yaml"), "events:\n  - {after_iteration: 3, stop_global_actor: true}\n").unwrap();
    let o = dyne(&["run", s(&out), "--runtime", s(&dir.join("stop.yaml")), "--stats", s(&dir.join("lost.json"))]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert!(text(&o.stderr).contains("\"code\":\"W_DEGRADED\""));
    assert!(text(&o.stdout).contains("stopped after iteration 3") && text(&o.stdout).contains("tolerance: yes"), "{}", text(&o.stdout));
    let lost = read(&dir.join("lost.json"));
    assert!(lost.contains("\"global_lost_after\":3") && lost.contains("\"code\":\"W_DEGRADED\",\"iteration\":3") && lost.contains("\"converged\":true"), "{lost}");
    assert!(lost.contains("\"degraded\":[{\"from_iteration\":3,\"until_iteration\":null,\"reason\":\"no_global\"}]"), "{lost}");
    assert!(count(&lost) > count(&whole), "{} against {}", count(&lost), count(&whole));
    // one residual per iteration, the first three the same as with the global component; sweeps for each of the 4 parts
    let history = |stats: &str| stats.split("\"residual_norm\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(str::to_string).collect::<Vec<_>>();
    assert_eq!(history(&lost).len() as u64, count(&lost));
    assert_eq!(history(&lost)[..3], history(&whole)[..3]);
    assert_eq!(lost.matches("\"sweeps\":").count(), 5);
    // a plan without a global component has no actor to stop
    let alone = dir.join("alone");
    ok(&["partition", s(&dir.join("poisson.toml")), "--devices", "1", "-o", s(&alone)]);
    fails(&["run", s(&alone), "--runtime", s(&dir.join("stop.yaml"))], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_flow_that_reverses_switches_direction_and_one_that_stays_turned_is_split_again() {
    let dir = scratch("flow");
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    // a pipe whose flow reverses half way (any cut crosses the flow): the interfaces exchange the other way from
    // that step; no new split
    std::fs::write(dir.join("back.toml"), "[problem]\nkind = \"advection_upwind\"\ngrid = [24]\nspacing = 0.05\ndt = 0.001\nsteps = 30\n\n[flow]\nvelocity = [10]\nvelocity_schedule = [[15, -10]]\n\n[boundary]\nkind = \"periodic\"\n").unwrap();
    let back = dir.join("back");
    ok(&["partition", s(&dir.join("back.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&back), "--recovery", "none"]);
    let ran = ok(&["run", s(&back), "--record", s(&dir.join("rec")), "--stats", s(&dir.join("back.json")), "--verify-single"]);
    assert!(ran.contains("equal to one device bit for bit: yes"), "{ran}");
    let stats = read(&dir.join("back.json"));
    assert!(stats.contains("\"direction_switches\":[15]") && stats.contains("\"flow_resplits\":0"), "{stats}");
    assert!(ok(&["replay", s(&dir.join("rec"))]).contains("\"first_difference\":null"));
    // the flow turns by about 67 degrees and stays: after 10 turned steps (set in the runtime file) the split is
    // made again for the new direction, once
    std::fs::write(dir.join("turn.toml"), "[problem]\nkind = \"advection_upwind\"\ngrid = [8, 6]\nspacing = 0.05\ndt = 0.001\nsteps = 40\n\n[flow]\nvelocity = [10, 2]\nvelocity_schedule = [[10, 2, 10]]\n\n[boundary]\nkind = \"periodic\"\n").unwrap();
    let turn = dir.join("turn");
    ok(&["partition", s(&dir.join("turn.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&turn), "--recovery", "none"]);
    std::fs::write(dir.join("quick.yaml"), "flow_turn_steps: 10\n").unwrap();
    let ran = ok(&["run", s(&turn), "--runtime", s(&dir.join("quick.yaml")), "--stats", s(&dir.join("turn.json")), "--verify-single"]);
    assert!(ran.contains("equal to one device bit for bit: yes"), "{ran}");
    let stats = read(&dir.join("turn.json"));
    assert!(stats.contains("\"flow_resplits\":1") && stats.contains("\"cause\":\"flow_turned\""), "{stats}");
    assert!(stats.contains("\"direction_switches\":[]"), "{stats}");
    let at = stats.split("\"switches\":[{\"step\":").nth(1).unwrap().split(',').next().unwrap().parse::<u64>().unwrap();
    assert_eq!(at, 19, "{stats}");
    // with the default 100 steps nothing is split again in a run of 40
    std::fs::write(dir.join("slow.yaml"), "version: 1\n").unwrap();
    ok(&["run", s(&turn), "--runtime", s(&dir.join("slow.yaml")), "--stats", s(&dir.join("slow.json"))]);
    assert!(read(&dir.join("slow.json")).contains("\"flow_resplits\":0"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A problem whose initial values come from a file starts from that file under self-healing too: in the run, in
/// the run on one device it is compared with, after a lost device, and in the replay of the record.
#[test]
fn initial_values_from_a_file_are_the_start_under_self_healing() {
    let dir = scratch("initial-file");
    let run_in = |args: &[&str]| {
        let o = Command::new(env!("CARGO_BIN_EXE_dyne")).current_dir(&dir).args(args).output().unwrap();
        assert!(o.status.success(), "{args:?}: {}", text(&o.stderr));
        text(&o.stdout)
    };
    let sha_line = |t: &str| t.lines().find_map(|l| l.split("sha256 of the final values ").nth(1).map(str::to_string)).expect("a hash of the final values");
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    std::fs::write(dir.join("runtime.yaml"), "version: 1\nclock: mock\nstep_s: 0.01\nevents:\n  - {step: 12, stop_device: b}\n").unwrap();
    let start: Vec<u8> = (0..18 * 12).flat_map(|p| (((p * 37 + 11) % 101) as f64 / 101.0).to_le_bytes()).collect();
    std::fs::write(dir.join("start.f64"), &start).unwrap();
    let named = format!("\n[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&start));
    let advection = "[problem]\nkind = \"advection_upwind\"\ngrid = [18, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 40\n[flow]\nvelocity = [1, 0]\n";
    let poisson = "[problem]\nkind = \"poisson\"\ngrid = [18, 12]\nspacing = 0.05\ndt = 1\nsteps = 1\n[boundary]\nkind = \"fixed\"\n";
    for (kind, problem) in [("heat", HEAT), ("wave", &HEAT.replace("\"heat\"", "\"wave\"").replace("alpha", "c")), ("lbm", &HEAT.replace("\"heat\"", "\"lbm\"").replace("alpha = 0.5", "tau = 0.8").replace("[18, 12]", "[18, 4, 3]")), ("flow", advection), ("poisson", poisson)] {
        std::fs::write(dir.join("problem.toml"), format!("{problem}{named}")).unwrap();
        let out = format!("out-{kind}");
        run_in(&["partition", "problem.toml", "--devices", "device.yaml", "--recovery", "rollback", "--checkpoint-interval", "5", "-o", &out]);
        let plain = run_in(&["run", &out]);
        if kind == "poisson" {
            std::fs::write(dir.join("still.yaml"), "version: 1\nclock: mock\n").unwrap();
            assert_eq!(sha_line(&run_in(&["run", &out, "--runtime", "still.yaml"])), sha_line(&plain), "{kind}");
            continue;
        }
        let healed = run_in(&["run", &out, "--runtime", "runtime.yaml", "--record", "record", "--verify-single"]);
        assert!(healed.contains("bit for bit: yes"), "{kind}: {healed}");
        assert!(healed.contains("self-healing: ") && !healed.contains("self-healing: 0 switches"), "{kind}: {healed}");
        assert_eq!(sha_line(&healed), sha_line(&plain), "{kind}");
        // the record is replayed without the file
        std::fs::rename(dir.join("start.f64"), dir.join("away")).unwrap();
        assert!(run_in(&["replay", "record"]).contains("\"first_difference\":null"), "{kind}");
        std::fs::rename(dir.join("away"), dir.join("start.f64")).unwrap();
        // without the file of the output directory there is no run, not one from another start
        std::fs::remove_file(dir.join(&out).join("start.f64")).unwrap();
        fails(&["run", s(&dir.join(&out)), "--runtime", s(&dir.join("runtime.yaml"))], "E_BAD_INPUT");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A problem whose initial values come from a file runs under self-healing from those values, and its record is
/// replayed without the file.
#[test]
fn initial_values_from_a_file_are_used_by_the_self_healing_run() {
    let dir = scratch("initial");
    let bytes: Vec<u8> = (0..24).flat_map(|i| ((i * i % 7) as f64 * 0.125).to_le_bytes()).collect();
    std::fs::write(dir.join("start.f64"), &bytes).unwrap();
    let problem = format!(
        "[problem]\nkind = \"heat\"\ngrid = [24]\nspacing = 0.05\ndt = 0.001\nsteps = 30\n\n[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n\n[coefficients]\nalpha = 0.5\n",
        dyne_split::sha256::sha256_hex(&bytes)
    );
    std::fs::write(dir.join("rod.toml"), problem).unwrap();
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&dir.join("rod.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&out), "--checkpoint-interval", "8"]);
    let plain = ok(&["run", s(&out)]);
    std::fs::write(dir.join("runtime.yaml"), "events:\n  - {step: 12, stop_device: b}\n").unwrap();
    let ran = ok(&["run", s(&out), "--runtime", s(&dir.join("runtime.yaml")), "--record", s(&dir.join("rec")), "--verify-single"]);
    assert!(ran.contains("equal to one device bit for bit: yes"), "{ran}");
    // the plain run of the same directory loads the file too: the same final values
    let hash = |t: &str| t.lines().find(|l| l.contains("sha256 of the final values")).unwrap().rsplit(' ').next().unwrap().to_string();
    assert_eq!(hash(&ran), hash(&plain));
    std::fs::remove_file(out.join("start.f64")).ok();
    assert!(ok(&["replay", s(&dir.join("rec"))]).contains("\"first_difference\":null"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A setting of the runtime file either takes effect or is refused, and the error names it.
#[test]
fn a_runtime_setting_without_effect_is_refused_by_name() {
    let dir = scratch("strict");
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("device.yaml")), "--recovery", "rollback", "-o", s(&out)]);
    let file = dir.join("runtime.yaml");
    let refused = |out: &Path, yaml: &str, named: &str, more: &[&str], code: &str| {
        std::fs::write(&file, yaml).unwrap();
        let mut args = vec!["run", s(out), "--runtime", s(&file)];
        args.extend_from_slice(more);
        let o = dyne(&args);
        let e = text(&o.stderr);
        assert!(!o.status.success() && e.contains(code) && e.contains(named), "{yaml:?} {more:?}: {e} {}", text(&o.stdout));
    };
    for (yaml, named) in [
        ("version: 9\n", "version"),
        ("clock: [mock]\n", "clock"),
        ("clock: system\nstep_s: 0.1\n", "step_s"),
        ("heartbeat_timeout_s: -1\n", "heartbeat_timeout_s"),
        ("drop_rate: 1.5\n", "drop_rate"),
        ("n: 5\n", "drop_pattern"),
        ("seed: 5\n", "seed"),
        ("drop_network: cable\n", "drop_network"),
        ("drop_rate: 0.1\ndrop_network: nowhere\n", "nowhere"),
        ("flow_turn_degrees: 10\n", "flow_turn_degrees"),
        ("inputs: {unit: 0, add: 1}\n", "inputs"),
        ("inputs:\n  - {unit: 9999, add: 1}\n", "9999"),
        ("inputs:\n  - {unit: 0, add: 1, ad: 2}\n", "ad"),
        ("events: {step: 1, stop_device: b}\n", "events"),
        ("events:\n  - {step: 1, hold_heartbeat: b, for_s: 1, foor_s: 3}\n", "foor_s"),
        ("events:\n  - {step: 1, stop_device: b, start_device: b}\n", "start_device"),
        ("events:\n  - {step: 1, at_s: 1, stop_device: b}\n", "at_s"),
        ("events:\n  - {step: 1, stop_device: nobody}\n", "nobody"),
        ("events:\n  - {step: 1, heartbeat: zz, declares: {class: cpu}}\n", "networks"),
        ("events:\n  - {step: 1, heartbeat: zz, networks: [cable]}\n", "declares"),
        ("events:\n  - {step: 1, heartbeat: zz, declares: {class: cpu}, networks: [nowhere]}\n", "nowhere"),
        ("events:\n  - {step: 1, heartbeat: zz, declares: {class: cpu, colour: red}, networks: [cable]}\n", "colour"),
        ("events:\n  - {step: 1, heartbeat: zz, declares: cpu, networks: [cable]}\n", "declares"),
        ("events:\n  - {step: 1, stop_device: [b]}\n", "stop_device"),
        ("events:\n  - {step: 1, flip_bit: 64, unit: 0}\n", "flip_bit"),
        ("events:\n  - {step: 1, device_yaml: missing.yaml}\n", "missing.yaml"),
        ("events:\n  - {step: 1, lose_messages: 2, network: nowhere}\n", "nowhere"),
        ("events:\n  - {after_iteration: 3, stop_global_actor: true}\n", "stop_global_actor"),
        ("events:\n  - {after_iteration: 3, stop_global_actor: false}\n", "stop_global_actor"),
    ] {
        refused(&out, yaml, named, &[], "E_BAD_INPUT");
    }
    // another device map that is not read again before the end is said, too; read sooner, it has its effect
    std::fs::write(dir.join("other.yaml"), MAP.replace("id: c, class: cpu", "id: c, class: cpu, flops: 5000000000")).unwrap();
    for (poll, unread) in [("", 1), ("poll_interval_s: 0.1\n", 0)] {
        std::fs::write(&file, format!("clock: mock\nstep_s: 0.01\n{poll}events:\n  - {{step: 3, device_yaml: other.yaml}}\n")).unwrap();
        let t = ok(&["run", s(&out), "--runtime", s(&file), "--stats", s(&dir.join("unread.json"))]);
        assert_eq!(t.matches("device.yaml is read again").count(), unread, "{poll:?}: {t}");
        assert_eq!(read(&dir.join("unread.json")).contains("\"without_effect\":[]"), unread == 0, "{poll:?}");
    }
    // an event after the end is no error, but it is said
    std::fs::write(&file, "events:\n  - {step: 90000, stop_device: b}\n  - {step: 90001, flip_bit: 1, unit: 0}\n").unwrap();
    let o = dyne(&["run", s(&out), "--runtime", s(&file)]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert!(text(&o.stdout).contains("stop_device after step 90000") && text(&o.stdout).contains("flip_bit after step 90001"), "{}", text(&o.stdout));

    // a solve by iteration refuses by name what it cannot do, and does the rest
    std::fs::write(dir.join("poisson.toml"), "[problem]\nkind = \"poisson\"\ngrid = [10, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    let solve = dir.join("solve");
    ok(&["partition", s(&dir.join("poisson.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&solve)]);
    refused(&solve, "inputs:\n  - {unit: 0, add: 1}\n", "inputs", &[], "E_MODE_UNSUPPORTED");
    refused(&solve, "events:\n  - {step: 1, stop_device: b}\n", "--verify-single", &["--verify-single"], "E_MODE_UNSUPPORTED");
    refused(&solve, "events:\n  - {step: 1, stop_device: nobody}\n", "nobody", &[], "E_BAD_INPUT");
    refused(&solve, "version: 1\n", "--record", &["--record", s(&dir.join("rec"))], "E_MODE_UNSUPPORTED");
    refused(&solve, "version: 1\n", "--steps", &["--steps", "7"], "E_MODE_UNSUPPORTED");
    std::fs::write(&file, "version: 1\n").unwrap();
    let whole = ok(&["run", s(&solve), "--runtime", s(&file), "--verify-single"]);
    assert!(whole.contains("equal to one device bit for bit: yes"), "{whole}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A device is lost during a solve by iteration: the others go on without the correction and say so, the fallback
/// plan takes over, and the solve ends within the tolerance at the same solution.
#[test]
fn a_solve_by_iteration_goes_on_when_a_device_is_lost() {
    let dir = scratch("solve");
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    std::fs::write(dir.join("poisson.toml"), "[problem]\nkind = \"poisson\"\ngrid = [12, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&dir.join("poisson.toml")), "--devices", s(&dir.join("device.yaml")), "--recovery", "rollback", "--checkpoint-interval", "10", "-o", s(&out)]);
    let global = {
        let plan = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap();
        plan.global.expect("a global component").device
    };
    let file = dir.join("runtime.yaml");
    let solve = |yaml: &str| {
        std::fs::write(&file, yaml).unwrap();
        let o = dyne(&["run", s(&out), "--runtime", s(&file), "--stats", s(&dir.join("stats.json"))]);
        assert!(o.status.success(), "{yaml}: {}", text(&o.stderr));
        (text(&o.stdout), read(&dir.join("stats.json")), text(&o.stderr))
    };
    let numbers = |stats: &str, key: &str| -> Vec<f64> { stats.split(&format!("\"{key}\":[")).nth(1).unwrap().split(']').next().unwrap().split(',').map(|x| x.parse().unwrap()).collect() };
    let count = |stats: &str| stats.split("\"iterations\":").nth(1).unwrap().split(',').next().unwrap().parse::<u64>().unwrap();
    let hash = |t: &str| t.split("sha256 of the final values ").nth(1).unwrap().trim().to_string();
    let (whole, whole_stats, _) = solve("version: 1\n");
    let expected = numbers(&whole_stats, "values");
    // with a clock and heartbeats, and nothing lost: the same bits after the same number of iterations
    let (still, still_stats, _) = solve("step_s: 0.01\n");
    assert_eq!((hash(&still), count(&still_stats)), (hash(&whole), count(&whole_stats)));
    assert_eq!(numbers(&still_stats, "residual_norm"), numbers(&whole_stats, "residual_norm"));

    let other = ["a", "b", "c"].into_iter().find(|d| *d != global).unwrap();
    for device in [global.as_str(), other] {
        let (t, stats, warnings) = solve(&format!("step_s: 0.05\nevents:\n  - {{step: 12, stop_device: {device}}}\n"));
        assert!(t.contains("tolerance: yes") && t.contains("2 parts ran"), "{device}: {t}");
        assert!(warnings.contains("W_DEGRADED"), "{device}: {warnings}");
        // degraded from the loss to the switch, then no more
        let degraded = stats.split("\"degraded\":[").nth(1).unwrap().split(']').next().unwrap();
        assert!(degraded.contains("\"from_step\":13") && degraded.contains("\"reason\":\"no_global\"") && !degraded.contains("\"until_step\":null"), "{device}: {degraded}");
        assert!(stats.contains("\"to\":\"fallback\"") && stats.contains("\"to_step\":10"), "{device}: {stats}");
        assert!(count(&stats) > count(&whole_stats));
        let got = numbers(&stats, "values");
        let (d, n) = got.iter().zip(&expected).fold((0.0, 0.0), |(d, n), (x, y)| (d + (x - y) * (x - y), n + y * y));
        assert!((d / n as f64).sqrt() < 1e-4, "{device}: {}", (d / n as f64).sqrt());
    }
    // the actor of the global component alone stops, with a clock: as without one
    let (stopped, stats, _) = solve("events:\n  - {after_iteration: 3, stop_global_actor: true}\n");
    let (with_clock, clock_stats, _) = solve("step_s: 0.01\nevents:\n  - {after_iteration: 3, stop_global_actor: true}\n");
    assert_eq!((hash(&stopped), count(&stats)), (hash(&with_clock), count(&clock_stats)));
    assert!(clock_stats.contains("\"global_lost_after\":3") && clock_stats.contains("\"reason\":\"no_global\""));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What the saves take is in the plan and in the run's statistics; a plan whose figures disagree does not pass, and
/// neither does one that puts more on a device without a part than it has room for.
#[test]
fn the_figures_of_the_saves_are_checked_and_counted() {
    let dir = scratch("saves");
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    // `aside` is next to every device by a fast way and too slow for a part: it keeps every copy
    let map = "networks:\n  - {id: near, kind: wired, latency_s: 0.00001, devices: [aside, b, c]}\n  - {id: far, kind: wired, latency_s: 0.0001, devices: [b, c]}\ndevices:\n  - {id: aside, class: cpu, flops: 10}\n  - {id: b, class: cpu, flops: 1000000}\n  - {id: c, class: cpu, flops: 1000000}\n";
    std::fs::write(dir.join("device.yaml"), map).unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("device.yaml")), "--set", "parts=auto", "--recovery", "rollback", "--checkpoint-interval", "8", "--allow-no-fallback", "-o", s(&out)]);
    ok(&["verify", s(&out)]);
    let text_of_plan = read(&out.join("plan.json"));
    let plan = dyne_split::plan::PartitionPlan::from_json(&text_of_plan).unwrap();
    assert_eq!(plan.parts.iter().map(|p| p.device.as_str()).collect::<Vec<_>>(), ["b", "c"]);
    let c = plan.checkpoint.clone().unwrap();
    assert_eq!((c.bytes_per_checkpoint, &c.held[0]), (18 * 12 * 8, &("aside".to_string(), 18 * 12 * 8)));
    // the statistics: what each save sent
    let (file, stats) = (dir.join("runtime.yaml"), dir.join("stats.json"));
    std::fs::write(&file, "step_s: 0.001\n").unwrap();
    ok(&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats)]);
    let j = read(&stats);
    assert!(j.contains("\"checkpoints\":[8,16,24,32],\"checkpoint_bytes\":[1728,1728,1728,1728]"), "{j}");
    // plans that say something else
    let mut wrong = plan.clone();
    wrong.parts[0].saved_states_bytes += 8;
    wrong.parts[0].memory_bytes += 8;
    std::fs::write(out.join("plan.json"), wrong.to_json()).unwrap();
    assert!(fails(&["verify", s(&out)], "E_PLAN_INVALID").contains("saved_states_bytes"));
    let mut wrong = plan.clone();
    wrong.checkpoint.as_mut().unwrap().held[0].1 = u64::MAX;
    std::fs::write(out.join("plan.json"), wrong.to_json()).unwrap();
    assert!(fails(&["verify", s(&out)], "E_PLAN_INVALID").contains("checkpoint.held[0]"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With a copy of the global component on a second device, the loss of the component's device changes no bit of the
/// solve: the copy has the same summaries and gives the same correction from the next step on.
#[test]
fn a_copy_of_the_global_component_takes_over_without_a_gap() {
    let dir = scratch("replica");
    // the slow hub is in the middle: it gets the component and no part
    let map = "networks:\n  - {id: left, kind: wired, latency_s: 0.00001, devices: [a, hub]}\n  - {id: right, kind: wired, latency_s: 0.00001, devices: [b, hub]}\n  - {id: side, kind: wired, latency_s: 0.0001, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu, flops: 100000}\n  - {id: b, class: cpu, flops: 100000}\n  - {id: hub, class: cpu, flops: 1000}\n";
    std::fs::write(dir.join("device.yaml"), map).unwrap();
    std::fs::write(dir.join("poisson.toml"), "[problem]\nkind = \"poisson\"\ngrid = [12, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    let (out, file, stats) = (dir.join("out"), dir.join("runtime.yaml"), dir.join("stats.json"));
    let split = |out: &Path, more: &[&str]| {
        ok(&[&["partition", s(&dir.join("poisson.toml")), "--devices", s(&dir.join("device.yaml")), "--set", "parts=auto", "--recovery", "rollback", "-o", s(out)][..], more].concat());
        ok(&["verify", s(out)]);
        dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap()
    };
    let plain = split(&dir.join("plain"), &[]);
    let plan = split(&out, &["--global-replica"]);
    let global = plan.global.clone().unwrap();
    let replica = global.replica.expect("a copy");
    assert!(plain.global.unwrap().replica.is_none() && replica.device != global.device);
    assert!(plan.parts.iter().all(|p| p.device != global.device));
    let run = |out: &Path, yaml: &str| {
        std::fs::write(&file, yaml).unwrap();
        let o = dyne(&["run", s(out), "--runtime", s(&file), "--stats", s(&stats)]);
        assert!(o.status.success(), "{yaml}: {}", text(&o.stderr));
        (text(&o.stdout), read(&stats), text(&o.stderr))
    };
    let field = |t: &str, key: &str| t.split(&format!("\"{key}\":")).nth(1).unwrap().split(']').next().unwrap().to_string();
    let lose = format!("step_s: 0.05\nevents:\n  - {{step: 12, stop_device: {}}}\n", global.device);
    let (_, calm, _) = run(&out, "step_s: 0.05\n");
    let (_, lost, warnings) = run(&out, &lose);
    assert!(!warnings.contains("W_DEGRADED") && field(&lost, "degraded") == "[", "{warnings}");
    assert!(lost.contains("\"cause\":\"device_lost\"") && lost.contains("\"rollbacks\":[]"));
    for key in ["residual_norm", "values"] {
        assert_eq!(field(&lost, key), field(&calm, key), "{key}");
    }
    // without the copy the same loss is a stretch without the correction
    let (_, _, warnings) = run(&dir.join("plain"), &lose);
    assert!(warnings.contains("W_DEGRADED"), "{warnings}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Heat in which some places take small steps of their own: whichever device is lost, the one with those places too,
/// and given back later, every step has the bits of the undisturbed run.
#[test]
fn a_device_lost_and_given_back_under_local_time_steps() {
    let dir = scratch("small-steps");
    // six places conduct 15 times better: three small steps there
    let alpha: Vec<&str> = (0..24).map(|p| if (9..15).contains(&p) { "1.5" } else { "0.1" }).collect();
    let problem = format!("[problem]\nkind = \"heat\"\ngrid = [24]\nspacing = 1\ndt = 1\nsteps = 60\nlocal_time_steps = true\n\n[coefficients]\nalpha = {{ values = [{}] }}\n", alpha.join(", "));
    std::fs::write(dir.join("rod.toml"), problem).unwrap();
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    let field = |json: &str, key: &str| json.split(&format!("\"{key}\":[")).nth(1).unwrap().split(']').next().unwrap().to_string();
    let part_with_small_steps = |plan: &str| {
        let at = plan.find("\"substeps\":3").expect("a part takes small steps");
        let before = &plan[..at];
        before[before.rfind("\"device\":\"").unwrap() + 10..].chars().next().unwrap()
    };
    let mut undisturbed: Option<String> = None;
    let mut fast_lost = false;
    for lost in ['a', 'b', 'c'] {
        let out = dir.join(format!("out-{lost}"));
        ok(&["partition", s(&dir.join("rod.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&out), "--checkpoint-interval", "8"]);
        let holder = part_with_small_steps(read(&out.join("plan.json")).split("\"parts\":").nth(1).unwrap());
        fast_lost |= holder == lost;
        std::fs::write(dir.join("none.yaml"), "version: 1\n").unwrap();
        let calm = ok(&["run", s(&out), "--runtime", s(&dir.join("none.yaml")), "--stats", s(&dir.join("calm.json"))]);
        let calm_steps = field(&read(&dir.join("calm.json")), "step_sha256");
        assert_eq!(calm_steps.split(',').count(), 60);
        // the same whatever the output directory, and as the plain run ends
        assert_eq!(*undisturbed.get_or_insert(calm_steps.clone()), calm_steps);
        let plain = ok(&["run", s(&out), "--verify-single"]);
        let hash = |t: &str| t.lines().find(|l| l.contains("sha256 of the final values")).unwrap().rsplit(' ').next().unwrap().to_string();
        assert_eq!(hash(&plain), hash(&calm));
        std::fs::write(dir.join("events.yaml"), format!("events:\n  - {{step: 20, stop_device: {lost}}}\n  - {{step: 35, start_device: {lost}}}\n")).unwrap();
        let ran = ok(&["run", s(&out), "--runtime", s(&dir.join("events.yaml")), "--stats", s(&dir.join("stats.json")), "--record", s(&dir.join("rec")), "--verify-single"]);
        assert!(ran.contains("equal to one device bit for bit: yes"), "{ran}");
        let stats = read(&dir.join("stats.json"));
        assert_eq!(field(&stats, "step_sha256"), calm_steps, "device {lost}");
        // it did go back to a save and put another plan in place, and the device did return
        assert!(stats.contains("\"to_step\":16}") && stats.contains("\"cause\":\"device_lost\""), "{stats}");
        let returned = stats.split("\"cause\":\"device_returned\"").nth(1).unwrap_or_else(|| panic!("{stats}"));
        assert!(returned.contains("\"changed\":true") && returned.contains("\"devices\":[\"a\",\"b\",\"c\"]"), "{stats}");
        assert!(read(&out.join(format!("fallback/without-{lost}.json"))).contains("\"substeps\":3"));
        let largest = field(&stats, "step_max");
        assert!(largest.split(',').all(|x| (0.0..=1.0).contains(&x.parse::<f64>().unwrap())), "{largest}");
        assert!(ok(&["replay", s(&dir.join("rec"))]).contains("\"first_difference\":null"));
    }
    assert!(fast_lost, "the device with the small steps was lost once");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The statistics of a run under self-healing give the traffic in the plan's classes, the same as the ordinary run's
/// when nothing happens.
#[test]
fn the_traffic_of_a_calm_run_is_the_ordinary_runs() {
    let dir = scratch("traffic");
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    std::fs::write(dir.join("calm.yaml"), "version: 1\n").unwrap();
    std::fs::write(dir.join("clock.yaml"), "step_s: 0.01\n").unwrap();
    std::fs::write(dir.join("loss.yaml"), "events:\n  - {step: 20, stop_device: b}\n").unwrap();
    let small = "[problem]\nkind = \"heat\"\ngrid = [12]\nspacing = 1\ndt = 1\nsteps = 20\nlocal_time_steps = true\n\n[coefficients]\nalpha = { values = [0.1, 0.1, 0.1, 0.1, 1.5, 1.5, 1.5, 0.1, 0.1, 0.1, 0.1, 0.1] }\n";
    let poisson = "[problem]\nkind = \"poisson\"\ngrid = [12, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n";
    let traffic = |path: &Path| read(path).split("\"traffic\":").nth(1).unwrap().split("}}").next().unwrap().to_string();
    for (name, problem) in [("heat", HEAT), ("small", small), ("poisson", poisson)] {
        std::fs::write(dir.join("problem.toml"), problem).unwrap();
        let out = dir.join(name);
        ok(&["partition", s(&dir.join("problem.toml")), "--devices", s(&dir.join("device.yaml")), "--recovery", "rollback", "-o", s(&out)]);
        let run = |runtime: Option<&str>| {
            let stats = dir.join("stats.json");
            let runtime = runtime.map(|r| dir.join(r));
            let mut args = vec!["run", s(&out), "--stats", s(&stats)];
            if let Some(r) = &runtime {
                args.extend_from_slice(&["--runtime", s(r)]);
            }
            ok(&args);
            traffic(&stats)
        };
        let ordinary = run(None);
        assert!(ordinary.contains("\"interface\":") && ordinary.contains("\"total\""), "{name}: {ordinary}");
        assert_eq!(run(Some("calm.yaml")), ordinary, "{name}");
        assert_eq!(run(Some("clock.yaml")), ordinary, "{name} with a clock");
        if name == "heat" {
            // two plans ran, with different interfaces
            assert_ne!(run(Some("loss.yaml")), ordinary);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An output directory made with settings and without a self-healing option: a run under self-healing splits again
/// with the settings of its plan, not with the defaults.
#[test]
fn a_run_uses_the_settings_the_directory_was_split_with() {
    let dir = scratch("settings");
    std::fs::write(dir.join("device.yaml"), "networks:\n  - {id: cable, kind: wired, latency_s: 0.0005, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu, flops: 3e9}\n  - {id: c, class: cpu}\n").unwrap();
    let poisson = "[problem]\nkind = \"poisson\"\ngrid = [12, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n";
    let hash = |t: &str| t.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    std::fs::write(dir.join("clock.yaml"), "step_s: 0.01\n").unwrap();
    for (name, problem, options) in [
        ("latency", HEAT, &["--mode", "realtime", "--set", "latency_factor=1", "--set", "tolerance=1/100"][..]),
        ("balance", HEAT, &["--set", "parts=auto", "--set", "memory_share=1/2"]),
        ("solve", poisson, &["--set", "solve_tolerance=1/1000", "--set", "solve_max_exchanges=5000"]),
    ] {
        std::fs::write(dir.join("problem.toml"), problem).unwrap();
        let out = dir.join(name);
        ok(&[&["partition", s(&dir.join("problem.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&out), "--fallback-plans", "never"][..], options].concat());
        assert!(out.join("settings.txt").exists() && !out.join("healing.yaml").exists());
        let plain = ok(&["run", s(&out)]);
        let healed = ok(&["run", s(&out), "--runtime", s(&dir.join("clock.yaml"))]);
        assert_eq!(hash(&healed), hash(&plain), "{name}");
        // settings that are not the plan's are found out
        let file = out.join("settings.txt");
        std::fs::write(&file, read(&file).replace("1/", "2/")).unwrap();
        fails(&["run", s(&out), "--runtime", s(&dir.join("clock.yaml"))], "E_PLAN_INVALID");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Devices that compute in 32 bits: every value of the state is a 32-bit number, also the ones that come from outside
/// a step (inputs, made-up values, faults); a loss, a return and a replay give the bits of one such device.
#[test]
fn a_loss_on_devices_that_compute_in_32_bits() {
    let dir = scratch("narrow");
    let map = |formats: [&str; 3]| {
        let rows: String = ["a", "b", "c"].iter().zip(formats).map(|(d, f)| format!("  - {{id: {d}, class: cpu, numeric: {f}}}\n")).collect();
        format!("networks:\n  - {{id: cable, kind: wired, devices: [a, b, c]}}\ndevices:\n{rows}")
    };
    std::fs::write(dir.join("device.yaml"), map(["f32"; 3])).unwrap();
    let events = "events:\n  - {step: 12, stop_device: b}\n  - {step: 30, start_device: b}\n";
    std::fs::write(dir.join("loss.yaml"), format!("inputs:\n  - {{unit: 5, add: 0.1}}\n{events}")).unwrap();
    let values = |path: &Path| -> Vec<f64> { read(path).split("\"values\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|x| x.parse().unwrap()).collect() };
    let stats = dir.join("stats.json");
    for (kind, problem) in [("heat", HEAT.to_string()), ("wave", HEAT.replace("\"heat\"", "\"wave\"").replace("alpha", "c"))] {
        std::fs::write(dir.join("problem.toml"), problem).unwrap();
        for recovery in ["rollback", "reconstruct"] {
            let out = dir.join(format!("{kind}-{recovery}"));
            ok(&["partition", s(&dir.join("problem.toml")), "--devices", s(&dir.join("device.yaml")), "--recovery", recovery, "--checkpoint-interval", "5", "-o", s(&out)]);
            let mut run = vec!["run", s(&out), "--runtime", s(&dir.join("loss.yaml")), "--record", s(&dir.join("rec")), "--stats", s(&stats)].iter().map(|x| x.to_string()).collect::<Vec<_>>();
            // going back to a save gives the bits of one device; a made-up state is an approximation
            if recovery == "rollback" {
                run.push("--verify-single".to_string());
            }
            let ran = ok(&run.iter().map(String::as_str).collect::<Vec<_>>());
            assert_eq!(ran.contains("bit for bit: yes"), recovery == "rollback", "{kind}, {recovery}: {ran}");
            assert!(values(&stats).iter().all(|&v| f64::from(v as f32) == v), "{kind}, {recovery}");
            assert!(ok(&["replay", s(&dir.join("rec"))]).contains("\"first_difference\":null"), "{kind}, {recovery}");
        }
    }
    // a bit that a 32-bit value has is turned over, another one does not exist
    let out = dir.join("heat-rollback");
    let hash = |t: &str| t.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    let calm = hash(&ok(&["run", s(&out)]));
    std::fs::write(dir.join("flip.yaml"), "events:\n  - {step: 39, flip_bit: 0, unit: 0}\n").unwrap();
    assert_ne!(hash(&ok(&["run", s(&out), "--runtime", s(&dir.join("flip.yaml"))])), calm);
    std::fs::write(dir.join("flip.yaml"), "events:\n  - {step: 39, flip_bit: 40, unit: 0}\n").unwrap();
    assert!(fails(&["run", s(&out), "--runtime", s(&dir.join("flip.yaml"))], "E_BAD_INPUT").contains("32 bits"));
    // the map changes while running and a device computes in another format now: the running plan stays, and it is said
    std::fs::write(dir.join("other.yaml"), map(["f32", "f32", "f64"])).unwrap();
    std::fs::write(dir.join("swap.yaml"), "step_s: 0.1\nevents:\n  - {step: 5, device_yaml: other.yaml}\n").unwrap();
    let o = dyne(&["run", s(&out), "--runtime", s(&dir.join("swap.yaml"))]);
    assert!(o.status.success() && text(&o.stderr).contains("is not taken") && text(&o.stderr).contains("`c`"), "{}", text(&o.stderr));
    assert_eq!(hash(&text(&o.stdout)), calm);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A device that stops and is up again before anyone noticed has lost its part's state all the same: the loss is noticed
/// then, and the run goes on, whether it waits for its devices, goes on without them, or runs in real time.
#[test]
fn a_device_that_is_back_before_its_loss_was_noticed() {
    let dir = scratch("quick");
    std::fs::write(dir.join("device.yaml"), "networks:\n  - {id: cable, kind: wired, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n").unwrap();
    // (a loss is noticed after 0.3 s)
    std::fs::write(dir.join("quick.yaml"), "events:\n  - {at_s: 0.12, stop_device: b}\n  - {at_s: 0.2, start_device: b}\n").unwrap();
    let poisson = "[problem]\nkind = \"poisson\"\ngrid = [12, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n";
    let long = HEAT.replace("steps = 40", "steps = 200");
    assert_ne!(long, HEAT);
    let (file, out, stats) = (dir.join("problem.toml"), dir.join("out"), dir.join("stats.json"));
    for (name, problem, more) in [("heat", long.as_str(), &["--recovery", "rollback", "--checkpoint-interval", "5"][..]), ("solve", poisson, &[]), ("realtime", long.as_str(), &["--mode", "realtime", "--set", "latency_factor=1"])] {
        std::fs::write(&file, problem).unwrap();
        ok(&[&["partition", s(&file), "--devices", s(&dir.join("device.yaml")), "-o", s(&out)][..], more].concat());
        let verify: &[&str] = if name == "heat" { &["--verify-single"] } else { &[] };
        let ran = ok(&[&["run", s(&out), "--runtime", s(&dir.join("quick.yaml")), "--stats", s(&stats)][..], verify].concat());
        assert!(name != "heat" || ran.contains("bit for bit: yes"), "{name}: {ran}");
        assert!(name != "solve" || ran.contains("within the plan's tolerance: yes"), "{name}: {ran}");
        let stats = read(&stats);
        assert!(stats.contains("\"cause\":\"device_lost\"") && stats.contains("\"cause\":\"device_returned\"") && !stats.contains("\"until_step\":null"), "{name}: {stats}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Four devices, and losses that a realtime run answers late or not at all: what it did is said, and a return in between
/// does not call the answer off.
#[test]
fn losses_near_the_end_and_returns_before_the_switch() {
    let dir = scratch("late");
    let ids = ["a", "b", "c", "d"];
    std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [a, b, c, d]}}\ndevices:\n{}", ids.map(|d| format!("  - {{id: {d}, class: cpu}}\n")).concat())).unwrap();
    let (out, stats, file) = (dir.join("out"), dir.join("stats.json"), dir.join("runtime.yaml"));
    let split = |problem: &str, more: &[&str]| {
        std::fs::write(dir.join("problem.toml"), problem).unwrap();
        ok(&[&["partition", s(&dir.join("problem.toml")), "--devices", s(&dir.join("device.yaml")), "--allow-no-fallback", "-o", s(&out)][..], more].concat());
    };
    let run = |settings: &str, events: &[(&str, &str, &str)], more: &[&str]| {
        let events: String = events.iter().map(|(at, what, d)| format!("  - {{{at}, {what}_device: {d}}}\n")).collect();
        std::fs::write(&file, format!("{settings}\nheartbeat_interval_s: 0.1\nevents:\n{events}")).unwrap();
        let o = dyne(&[&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats)][..], more].concat());
        assert!(o.status.success(), "{}", text(&o.stderr));
        (read(&stats), text(&o.stderr), text(&o.stdout))
    };
    let heat = HEAT.replace("[18, 12]", "[12, 8]").replace("steps = 40", "steps = 60");
    let realtime = ["--mode", "realtime", "--set", "latency_factor=1"];
    for recovery in ["reconstruct", "rollback", "none"] {
        split(&heat, &[&realtime[..], &["--recovery", recovery]].concat());
        // the run ends before the loss is noticed
        let (t, e, said) = run("step_s: 0.05\nheartbeat_timeout_s: 0.35", &[("at_s: 2.81", "stop", "b")], &[]);
        assert!(said.contains("3 of 4 parts ran 60 steps") && said.contains("part 1 reached step 57"), "{said}");
        assert!(t.contains("\"reason\":\"ended_before_switch\"") && t.contains("\"from_step\":57") && e.contains("W_DEGRADED") && e.contains("device b"), "{recovery}: {t} {e}");
        // nothing stands still any more in a run that ends in good time
        let (t, _, _) = run("step_s: 0.05\nheartbeat_timeout_s: 0.35", &[("at_s: 1", "stop", "b")], &[]);
        assert!(!t.contains("ended_before_switch") && t.contains("\"changed\":true"), "{recovery}: {t}");
    }
    split(&heat, &[&realtime[..], &["--recovery", "reconstruct"]].concat());
    // two are lost and one is back before the switch: the plan is one for the three that are there, both parts are made up
    let two = [("at_s: 0.8023", "stop", "a"), ("at_s: 0.8023", "stop", "b"), ("at_s: 0.8798", "start", "a")];
    let (t, _, _) = run("step_s: 0.1\nheartbeat_timeout_s: 0.25", &two, &[]);
    assert!(t.contains("\"devices\":[\"a\",\"c\",\"d\"]") && t.matches("{\"part\":").count() == 2 && !t.contains("\"degraded\":[{"), "{t}");
    // one that takes no part any more is back and stops again before the switch to it: there is no switch to it
    split(&heat, &[&realtime[..], &["--recovery", "none"]].concat());
    let quiet = run("step_s: 0.13\nheartbeat_timeout_s: 0.35", &[("at_s: 1", "start", "a")], &[]).0;
    let again = [("at_s: 1.652", "stop", "d"), ("at_s: 2.1759", "stop", "a"), ("at_s: 7.3231", "stop", "b"), ("at_s: 7.7347", "start", "b"), ("at_s: 7.8524", "stop", "b")];
    let (t, _, _) = run("step_s: 0.13\nheartbeat_timeout_s: 0.35", &again, &[]);
    let hash = |t: &str| t.split("\"values_sha256\":\"").nth(1).unwrap()[..64].to_string();
    assert!(hash(&t) == hash(&quiet) && !t.contains("\"devices\":[\"b\",\"c\"],\"plan\":\"replans/0004"), "{t}");
    // a device is lost while the fallback plans of a plan put in place a moment ago are not made yet: one is made then
    let soon = [("at_s: 1", "stop", "b"), ("at_s: 1.4", "start", "b"), ("at_s: 1.5", "stop", "d")];
    let (t, _, _) = run("step_s: 0.05\nheartbeat_timeout_s: 0.25", &soon, &[]);
    assert!(t.contains("\"devices\":[\"a\",\"b\",\"c\"]") && hash(&t) == hash(&quiet), "{t}");
    // a device of the running plan stops just before a switch and is up again: it has no state to hand over
    let before = [("at_s: 3.7068", "stop", "b"), ("at_s: 4.5328", "start", "b"), ("at_s: 5.1735", "stop", "d"), ("at_s: 5.5646", "start", "d"), ("at_s: 5.7686", "stop", "b"), ("at_s: 5.8651", "start", "b")];
    let (t, _, _) = run("step_s: 0.1\nheartbeat_timeout_s: 0.35", &before, &[]);
    assert!(hash(&t) == hash(&quiet) && t.matches("\"to_step\":0}").count() == 3, "{t}");
    // a device is back, gets a part again, and is away at the very moment of the switch
    let moment = [("at_s: 0.8435", "stop", "a"), ("at_s: 0.9425", "start", "a"), ("at_s: 1.4222", "stop", "a"), ("at_s: 1.763", "start", "a")];
    let (t, _, _) = run("step_s: 0.1\nheartbeat_timeout_s: 0.35", &moment, &[]);
    assert!(hash(&t) == hash(&quiet) && t.matches("\"to_step\":0}").count() == 2, "{t}");
    split(&heat, &[&realtime[..], &["--recovery", "reconstruct"]].concat());
    // one is lost and back: its part is made up once, and in the end all four compute
    let one = [("at_s: 0.8023", "stop", "a"), ("at_s: 0.8798", "start", "a")];
    let (t, _, _) = run("step_s: 0.13\nheartbeat_timeout_s: 0.25", &one, &[]);
    // (the return is in the list of rewrites and in that of switches, once each)
    assert_eq!((t.matches("{\"part\":").count(), t.matches("\"cause\":\"device_returned\"").count(), t.matches("\"changed\":true").count()), (1, 2, 2), "{t}");
    // a realtime run is not the run of one device, and the error names its mode
    let e = fails(&["run", s(&out), "--runtime", s(&file), "--verify-single"], "E_MODE_UNSUPPORTED");
    assert!(e.contains("mode realtime cannot be provided"), "{e}");
    // a solve ends
    split("[problem]\nkind = \"poisson\"\ngrid = [12, 8]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n", &[&realtime[..], &["--recovery", "reconstruct"]].concat());
    let (t, _, said) = run("step_s: 0.13\nheartbeat_timeout_s: 0.25", &[("at_s: 0.9403", "stop", "d"), ("at_s: 1.0881", "start", "d")], &[]);
    assert!(said.contains("within the plan's tolerance: yes") && t.matches("{\"part\":").count() == 1, "{said} {t}");
    // before the first save the run goes back to the start, which every device has, however many are lost
    split(&heat, &["--recovery", "rollback"]);
    let (t, _, said) = run("step_s: 0.05", &[("step: 10", "stop", "a"), ("step: 10", "stop", "b")], &["--verify-single"]);
    assert!(said.contains("bit for bit: yes") && t.contains("\"to_step\":0}"), "{said} {t}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The statistics of a realtime run say how many steps every part was behind and what the interfaces carried, for each plan
/// that ran, and in which number format the one device computes that it is compared with.
#[test]
fn the_statistics_say_who_was_late_and_what_was_exchanged() {
    let dir = scratch("late-steps");
    let (out, stats, file) = (dir.join("out"), dir.join("stats.json"), dir.join("runtime.yaml"));
    std::fs::write(dir.join("heat.toml"), HEAT.replace("[18, 12]", "[12, 8]").replace("steps = 40", "steps = 60")).unwrap();
    let list = |t: &str, key: &str| -> Vec<String> { t.split(&format!("\"{key}\":[")).nth(1).unwrap().split(']').next().unwrap().split("},{").map(|x| x.trim_matches(['{', '}']).to_string()).collect() };
    let number = |x: &str, key: &str| x.split(&format!("\"{key}\":")).nth(1).unwrap().split(',').next().unwrap().parse::<u64>().unwrap();
    for format in ["f64", "f32"] {
        let ids = ["a", "b", "c", "d"];
        std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [a, b, c, d]}}\ndevices:\n{}", ids.map(|d| format!("  - {{id: {d}, class: cpu, numeric: {format}}}\n")).concat())).unwrap();
        ok(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("device.yaml")), "--mode", "realtime", "--set", "latency_factor=1", "--recovery", "reconstruct", "--allow-no-fallback", "-o", s(&out)]);
        let run = |yaml: &str| {
            std::fs::write(&file, format!("step_s: 0.05\nheartbeat_interval_s: 0.1\nheartbeat_timeout_s: 0.35\n{yaml}\n")).unwrap();
            let said = ok(&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats)]);
            (said, read(&stats))
        };
        // the plain run says the format in text and statistics
        let plain = ok(&["run", s(&out), "--stats", s(&stats)]);
        assert!(plain.contains(&format!("number format of the one device compared with: {format}\n")) && read(&stats).contains(&format!("\"single_device_format\":\"{format}\",")), "{plain}");
        // b stops when step 20 has finished, the 21st: until the switch it is behind, and its neighbours have its old values
        let (said, t) = run("events:\n  - {step: 20, stop_device: b}");
        assert!(t.contains(&format!("\"single_device_format\":\"{format}\"")));
        let switched = number(&t.split("\"switches\":[").nth(1).unwrap().replace("{\"step\"", "{\"x\":0,\"step\""), "step");
        let late = list(&t, "late_steps");
        let first: Vec<(u64, u64)> = late.iter().filter(|l| number(l, "plan_from_step") == 0).map(|l| (number(l, "not_computed"), number(&format!("{l},"), "on_older_values"))).collect();
        let away = switched - 21;
        assert_eq!(first, [(0, away), (away, 0), (0, 0), (0, away)], "{late:?}");
        assert!(away > 5 && said.contains(&format!("part 1 on b, plan from step 0: {away} steps not computed, 0 steps on an older value")), "{said}");
        assert!(late.iter().filter(|l| number(l, "plan_from_step") > 0).all(|l| l.ends_with("\"not_computed\":0,\"on_older_values\":0")), "{late:?}");
        // what b sent ends with it; over both plans every part exchanged in all 60 steps
        let sent = list(&t, "exchanged");
        let of = |from: u64, plan: bool| sent.iter().filter(|e| number(e, "from") == from && (number(e, "plan_from_step") > 0) == plan).map(|e| (number(e, "exchanges"), number(&format!("{e},"), "bytes"))).collect::<Vec<_>>();
        let value = if format == "f32" { 4 } else { 8 };
        assert!(of(1, false).iter().all(|e| e.0 == 21) && of(0, false).iter().all(|e| e.0 == switched) && of(0, true).iter().all(|e| e.0 == 60 - switched), "{sent:?}");
        assert_eq!(of(0, false).iter().map(|e| e.1).sum::<u64>(), switched * (4 + 6) * value);
        // without a fault nobody is late; with messages lost the receivers are, and `interfaces` counts those
        let (said, t) = run("events: []");
        assert!(list(&t, "late_steps").iter().all(|l| l.ends_with("\"not_computed\":0,\"on_older_values\":0")) && !said.contains("older value"), "{said}");
        assert!(!said.contains("were lost"));
        let (said, t) = run("drop_rate: 0.1\nseed: 3");
        let older: u64 = list(&t, "late_steps").iter().map(|l| number(&format!("{l},"), "on_older_values")).sum();
        let missed: u64 = list(&t, "interfaces").iter().map(|l| number(&format!("{l},"), "missed")).sum();
        assert!(older > 0 && older <= missed && said.contains(&format!("\n{missed} messages were lost and not sent again")), "{older} {missed} {said}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A realtime run without events is the run without self-healing, for every built-in equation and number format: a message
/// arrives after its sender's computation and its path's latency in both, the values are the same bit for bit, and so is the
/// comparison with one device, by the plan's tolerance. The record replays. Transport by a flow that changes has no realtime
/// run, and both say so.
#[test]
fn a_realtime_run_without_events_is_the_plain_run() {
    let dir = scratch("same-lateness");
    let (out, plain_stats, stats, quiet, record) = (dir.join("out"), dir.join("plain.json"), dir.join("stats.json"), dir.join("quiet.yaml"), dir.join("record"));
    std::fs::write(&quiet, "events: []\n").unwrap();
    let file = |kind: &str, steps: u32, boundary: &str, more: &str| format!("[problem]\nkind = \"{kind}\"\ngrid = [9, 6]\nspacing = 0.1\ndt = 0.02\nsteps = {steps}\n{more}\n[boundary]\nkind = \"{boundary}\"\n");
    let split = |text: &str, format: &str, latency: &str, flops: &str, tolerance: &str| {
        std::fs::write(dir.join("p.toml"), text).unwrap();
        let ids = ["a", "b", "c"];
        std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: lan, kind: wired, latency_s: {latency}, devices: [a, b, c]}}\ndevices:\n{}", ids.map(|d| format!("  - {{id: {d}, class: cpu, numeric: {format}, flops: {flops}}}\n")).concat())).unwrap();
        ok(&["partition", s(&dir.join("p.toml")), "--devices", s(&dir.join("device.yaml")), "--mode", "realtime", "--set", "latency_factor=1", "--set", &format!("tolerance={tolerance}"), "--allow-unverified", "-o", s(&out)]);
    };
    // the values, what one device says to them, and the traffic
    let entry = |t: &str, from: &str, to: &str| t.split(from).nth(1).unwrap_or_else(|| panic!("{from}: {t}")).split(to).next().unwrap().to_string();
    let compared = |more: &[&str]| {
        let o = dyne(&[&["run", s(&out), "--verify-single"], more].concat());
        let said = text(&o.stdout) + &text(&o.stderr);
        let line = entry(&said, "relative L2 difference", ": yes").split(": NO").next().unwrap().to_string();
        let number = |x: &str| x.split([' ', ';']).next().unwrap().to_string();
        (o.status.success(), number(&entry(&line, ": ", "#")), entry(&line, "within the tolerance ", "#"))
    };
    let late_enough = [("0.0001", "1000000000", false), ("0.018", "20000", true), ("0.03", "1000000000", true)];
    // (a message of the solve or of the airflow has to be there within a step for the split to be made)
    let within_a_step = |flops: &'static str| [("0.0001", "1000000000", false), ("0.018", flops, true), ("0.019", flops, true)];
    let cells: Vec<u8> = (0..9 * 6).map(|p| u8::from(p % 9 == 4 && p / 9 != 2)).collect();
    std::fs::write(dir.join("room.vox"), &cells).unwrap();
    let walls = format!("\n[geometry]\nkind = \"voxel_file\"\nfile = \"room.vox\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&cells));
    let cases = [
        (file("heat", 30, "periodic", "[coefficients]\nalpha = 0.05"), late_enough),
        (file("wave", 30, "fixed", "[coefficients]\nc = 1"), late_enough),
        (file("vibration", 30, "periodic", "[coefficients]\nk = 100\nm = 1"), late_enough),
        (file("advection_upwind", 30, "periodic", "[flow]\nvelocity = [1, -0.5]"), late_enough),
        (file("lbm", 30, "periodic", "[coefficients]\ntau = 0.8"), within_a_step("300000")),
        (file("poisson", 1, "fixed", ""), within_a_step("40000")),
        // around walls: a voxel file with a wall that has an opening
        (file("heat", 30, "periodic", "[coefficients]\nalpha = 0.05") + &walls, late_enough),
        (file("wave", 30, "fixed", "[coefficients]\nc = 1") + &walls, late_enough),
        (file("vibration", 30, "periodic", "[coefficients]\nk = 100\nm = 1") + &walls, late_enough),
        (file("lbm", 30, "periodic", "[coefficients]\ntau = 0.8") + &walls, within_a_step("300000")),
    ];
    let mut verdicts = std::collections::BTreeSet::new();
    for (problem, times) in &cases {
        let solve = problem.contains("poisson");
        for format in ["f64", "f32"] {
            let mut finals = Vec::new();
            for &(latency, flops, late) in times {
                let tolerance = if latency == "0.018" { "1/2" } else { "1/100000" };
                split(problem, format, latency, flops, tolerance);
                let said = ok(&["run", s(&out), "--stats", s(&plain_stats)]);
                let mut args = vec!["run", s(&out), "--runtime", s(&quiet), "--stats", s(&stats)];
                if !solve {
                    args.extend(["--record", s(&record)]);
                }
                ok(&args);
                let (plain, healing) = (read(&plain_stats), read(&stats));
                for (from, to, other) in [("\"values_sha256\":", ",", ","), ("\"traffic\":", ",\"values\"", ",\"strangers\""), ("\"single_device_format\":", ",", "}")] {
                    assert_eq!(entry(&plain, from, to).trim_end_matches(['}', '\n']), entry(&healing, from, other).trim_end_matches(['}', '\n']), "{from} {format} {latency}: {problem}");
                }
                assert_eq!(said.lines().any(|l| l.contains(" sent, ") && !l.contains(" 0 late, ")), late, "{said}");
                assert_eq!(healing.contains("\"on_older_values\":0}"), !late, "{healing}");
                let (one, other) = (compared(&[]), compared(&["--runtime", s(&quiet)]));
                assert_eq!(one, other, "{format} {latency}: {problem}");
                // (two solves end at a residual each: in time, too, they can be further apart than a small tolerance)
                if !solve {
                    verdicts.insert((late, one.0));
                }
                if !solve {
                    ok(&["replay", s(&record.join("record.txt"))]);
                }
                finals.push(entry(&plain, "\"values_sha256\":\"", "\""));
            }
            assert_ne!(finals[0], finals[2], "{problem}");
        }
    }
    // late and near enough, late and too far, in time
    assert_eq!(verdicts.into_iter().collect::<Vec<_>>(), [(false, true), (true, false), (true, true)]);
    split(&file("advection_upwind", 30, "periodic", "[flow]\nvelocity_schedule = [[0, 1, 0.5], [12, -1, 0.5]]"), "f64", "0.001", "1000000000", "1/100");
    for more in [&[][..], &["--runtime", s(&quiet)]] {
        let e = fails(&[&["run", s(&out)], more].concat(), "E_MODE_UNSUPPORTED");
        assert!(e.contains("a flow that changes during the run has no realtime run yet"), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A device that is back before its loss was noticed has nothing to go on with, and so sends nothing: its neighbours are on
/// older values as long as it does not compute, as if it were still away. And two plans that begin at the same step are
/// told apart by their number.
#[test]
fn a_device_that_is_back_with_nothing_sends_nothing() {
    let dir = scratch("nothing-to-send");
    let (out, stats, file) = (dir.join("out"), dir.join("stats.json"), dir.join("runtime.yaml"));
    std::fs::write(dir.join("heat.toml"), HEAT.replace("[18, 12]", "[12, 8]").replace("steps = 40", "steps = 60")).unwrap();
    std::fs::write(dir.join("device.yaml"), "networks:\n  - {id: lan, kind: wired, latency_s: 0.0001, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    let split = |more: &[&str]| ok(&[&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("device.yaml")), "-o", s(&out)], more].concat());
    let run = |events: &str| {
        std::fs::write(&file, format!("step_s: 0.05\nheartbeat_interval_s: 0.1\nheartbeat_timeout_s: 0.35\nevents:\n{events}\n")).unwrap();
        ok(&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats)]);
        read(&stats)
    };
    let list = |t: &str, key: &str| -> Vec<String> { t.split(&format!("\"{key}\":[")).nth(1).unwrap().split(']').next().unwrap().split("},{").map(|x| x.trim_matches(['{', '}']).to_string()).collect() };
    let number = |x: &str, key: &str| x.split(&format!("\"{key}\":")).nth(1).unwrap().split(',').next().unwrap().parse::<u64>().unwrap();
    split(&["--mode", "realtime", "--set", "latency_factor=1", "--recovery", "reconstruct"]);
    let of_first = |t: &str| {
        let late: Vec<(u64, u64)> = list(t, "late_steps").iter().filter(|l| number(l, "plan") == 0).map(|l| (number(l, "not_computed"), number(l, "on_older_values"))).collect();
        let sent: Vec<u64> = list(t, "exchanged").iter().filter(|e| number(e, "plan") == 0).map(|e| number(e, "exchanges")).collect();
        (late, sent)
    };
    // b stops after 21 steps and is back two steps later, still unnoticed
    let (late, sent) = of_first(&run("  - {step: 20, stop_device: b}\n  - {step: 22, start_device: b}"));
    let away = late[1].0;
    assert!(away > 2 && late == [(0, away), (away, 0)], "{late:?}");
    assert_eq!(sent, [21 + away, 21], "{late:?}");
    // the same without the return, for as long as the plan lasts
    let (late, sent) = of_first(&run("  - {step: 20, stop_device: b}"));
    assert!(late == [(0, late[1].0), (late[1].0, 0)] && sent[1] == 21, "{late:?} {sent:?}");
    // back to the start before anything was saved: the second plan begins at step 0, too
    split(&["--recovery", "rollback", "--checkpoint-interval", "50"]);
    let t = run("  - {step: 10, stop_device: b}");
    let plans: std::collections::BTreeSet<(u64, u64)> = list(&t, "exchanged").iter().chain(&list(&t, "late_steps")).filter(|x| !x.is_empty()).map(|e| (number(e, "plan"), number(e, "plan_from_step"))).collect();
    assert!(plans.contains(&(0, 0)) && t.contains("\"plan\":\"replans/0001-step-0.json\""), "{plans:?} {t}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The same for a device that has no part, only copies of the others' saves: nobody misses it, but its copies are gone. A
/// run that would need one of them is not told that it has it.
#[test]
fn copies_of_a_save_are_gone_with_a_device_that_is_back_at_once() {
    let dir = scratch("copies");
    let map: String = [("a", 1000), ("b", 1_000_000_000), ("c", 1_000_000_000), ("d", 1000)].iter().map(|(d, f)| format!("  - {{id: {d}, class: cpu, flops: {f}}}\n")).collect();
    std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: cable, kind: wired, devices: [a, b, c, d]}}\ndevices:\n{map}")).unwrap();
    std::fs::write(dir.join("heat.toml"), HEAT).unwrap();
    let (out, stats) = (dir.join("out"), dir.join("stats.json"));
    ok(&["partition", s(&dir.join("heat.toml")), "--devices", s(&dir.join("device.yaml")), "--set", "parts=auto", "--recovery", "rollback", "--replicas", "2", "--allow-no-fallback", "--checkpoint-interval", "5", "-o", s(&out)]);
    let plan = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap();
    assert_eq!(plan.parts.iter().map(|p| (p.device.as_str(), p.checkpoint_on.join(" "))).collect::<Vec<_>>(), [("b", "a c".to_string())]);
    // the part's device and one copy are lost; the other copy is on a
    let both = "  - {step: 14, stop_device: b}\n  - {step: 14, stop_device: c}\n";
    let file = dir.join("runtime.yaml");
    let run = ["run", s(&out), "--runtime", s(&file), "--verify-single", "--stats", s(&stats)];
    std::fs::write(&file, format!("events:\n{both}")).unwrap();
    assert!(ok(&run).contains("bit for bit: yes") && read(&stats).contains("\"to_step\":10}"));
    let blink = |stop: u64| format!("events:\n  - {{step: {stop}, stop_device: a}}\n  - {{step: {}, start_device: a}}\n{both}", stop + 1);
    std::fs::write(&file, blink(12)).unwrap();
    assert!(fails(&run, "E_NO_FALLBACK").contains("the save of step 10"));
    // away before the save was made, it has the copy
    std::fs::write(&file, blink(7)).unwrap();
    assert!(ok(&run).contains("bit for bit: yes") && read(&stats).contains("\"to_step\":10}"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The transport and the solve by iteration on devices that compute in 32 bits: under self-healing, with every message
/// in time, they have the bits of the run without it, whose reference is one such device; and a solve that cannot
/// succeed is refused, or says why, in this format as well.
#[test]
fn the_transport_and_the_solve_in_32_bits() {
    let dir = scratch("narrow-solve");
    let map: String = ["a", "b", "c"].iter().map(|d| format!("  - {{id: {d}, class: cpu, numeric: f32}}\n")).collect();
    std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: cable, kind: wired, devices: [a, b, c]}}\ndevices:\n{map}")).unwrap();
    std::fs::write(dir.join("calm.yaml"), "version: 1\nclock: mock\n").unwrap();
    std::fs::write(dir.join("loss.yaml"), "events:\n  - {step: 12, stop_device: b}\n  - {step: 30, start_device: b}\n").unwrap();
    let (stats, out, file) = (dir.join("stats.json"), dir.join("out"), dir.join("problem.toml"));
    let list = |path: &Path, key: &str| -> Vec<f64> { read(path).split(&format!("\"{key}\":[")).nth(1).unwrap().split(']').next().unwrap().split(',').map(|x| x.parse().unwrap()).collect() };
    let split = |more: &[&str]| ok(&[&["partition", s(&file), "--devices", s(&dir.join("device.yaml")), "--recovery", "rollback", "--checkpoint-interval", "5", "-o", s(&out)][..], more].concat());
    let run = |runtime: &str, more: &[&str]| ok(&[&["run", s(&out), "--runtime", s(&dir.join(runtime)), "--stats", s(&stats)][..], more].concat());
    let hash = |t: &str| t.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    // a flow that turns round half way, so that the interfaces switch direction too
    std::fs::write(&file, "[problem]\nkind = \"advection_upwind\"\ngrid = [18, 12]\nspacing = 0.05\ndt = 0.01\nsteps = 40\n\n[flow]\nvelocity = [1.1, 0.3]\nvelocity_schedule = [[20, -1.1, 0.3]]\n").unwrap();
    split(&[]);
    let plain = ok(&["run", s(&out), "--verify-single"]);
    assert!(plain.contains("bit for bit: yes"), "{plain}");
    for runtime in ["calm.yaml", "loss.yaml"] {
        let ran = run(runtime, &["--verify-single", "--record", s(&dir.join("rec"))]);
        assert!(ran.contains("bit for bit: yes") && hash(&ran) == hash(&plain), "{runtime}: {ran}");
        assert!(list(&stats, "values").iter().all(|&v| f64::from(v as f32) == v), "{runtime}");
        assert!(ok(&["replay", s(&dir.join("rec"))]).contains("\"first_difference\":null"), "{runtime}");
    }
    // the solve: the same values and the same residuals at every check, with the global component
    let poisson = |spacing: &str, source: &str| format!("[problem]\nkind = \"poisson\"\ngrid = [12, 10]\nspacing = {spacing}\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n{source}");
    std::fs::write(&file, poisson("0.05", "")).unwrap();
    split(&[]);
    let plain = ok(&["run", s(&out)]);
    // (without a clock or an event it is the plan's own solve, which also lists its residuals)
    std::fs::write(dir.join("still.yaml"), "version: 1\n").unwrap();
    assert_eq!(hash(&run("still.yaml", &[])), hash(&plain));
    let residuals = list(&stats, "residual_norm");
    assert!(residuals.len() > 12 && residuals.iter().all(|&r| f64::from(r as f32) == r));
    let calm = run("calm.yaml", &[]);
    assert!(hash(&calm) == hash(&plain) && calm.contains("within the plan's tolerance: yes"), "{calm}\n{plain}");
    assert_eq!(list(&stats, "residual_norm"), residuals);
    // with a loss the rounds are others; the solve still ends within the tolerance
    let lost = run("loss.yaml", &[]);
    assert!(lost.contains("within the plan's tolerance: yes") && list(&stats, "values").iter().all(|&v| f64::from(v as f32) == v), "{lost}");
    // a tolerance that 32 bits cannot reach: the reason is the one of the run without self-healing
    split(&["--set", "solve_tolerance=1e-12", "--set", "solve_max_exchanges=400"]);
    let reason = |more: &[&str]| fails(&[&["run", s(&out)][..], more].concat(), "E_MODE_UNSUPPORTED").split("the residual that is left").nth(1).unwrap_or_else(|| panic!("{more:?}: no reason")).split(')').next().unwrap().to_string();
    let why = reason(&[]);
    assert!(why.contains("rounding in f32"), "{why}");
    assert_eq!(reason(&["--runtime", s(&dir.join("calm.yaml"))]), why);
    assert!(reason(&["--runtime", s(&dir.join("loss.yaml"))]).contains("rounding in f32"));
    // a source that 64 bits hold and 32 do not
    let source: Vec<u8> = std::iter::repeat_n(1e-45f64.to_le_bytes(), 120).flatten().collect();
    std::fs::write(dir.join("source.f64"), &source).unwrap();
    std::fs::write(&file, poisson("0.05", &format!("\n[initial]\nfile = \"source.f64\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&source)))).unwrap();
    split(&[]);
    let refused = |more: &[&str]| fails(&[&["run", s(&out)][..], more].concat(), "E_BAD_INPUT");
    let plain = refused(&[]);
    for runtime in ["calm.yaml", "loss.yaml"] {
        assert_eq!(refused(&["--runtime", s(&dir.join(runtime))]), plain, "{runtime}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The settings of a solve hold for a plan of one part as well, so two devices can stand in for each other: the
/// fallback plan is one part, and it ends the solve by the same settings.
#[test]
fn a_solve_with_settings_of_its_own_on_two_devices_survives_the_loss_of_one() {
    let dir = scratch("one-part");
    std::fs::write(dir.join("poisson.toml"), "[problem]\nkind = \"poisson\"\ngrid = [10, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    std::fs::write(dir.join("device.yaml"), "networks:\n  - {id: cable, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    std::fs::write(dir.join("loss.yaml"), "step_s: 0.1\nevents:\n  - {step: 9, stop_device: b}\n").unwrap();
    let out = dir.join("out");
    let count = |t: &str| t.split(" iterations").next().unwrap().rsplit([' ', ':']).next().unwrap().parse::<u64>().unwrap();
    let mut ended = Vec::new();
    for tolerance in ["1/100", "1/100000"] {
        let set = format!("solve_tolerance={tolerance}");
        ok(&["partition", s(&dir.join("poisson.toml")), "--devices", s(&dir.join("device.yaml")), "--set", &set, "--set", "solve_max_exchanges=4000", "--checkpoint-interval", "2", "-o", s(&out)]);
        ok(&["verify", s(&out)]);
        let ran = ok(&["run", s(&out), "--runtime", s(&dir.join("loss.yaml"))]);
        assert!(ran.contains("tolerance: yes") && ran.contains("1 parts ran"), "{ran}");
        // a first split with one part, too: the plain run and the run under events end by the same settings
        let one = dir.join("one");
        ok(&["partition", s(&dir.join("poisson.toml")), "--devices", "1", "--set", &set, "-o", s(&one)]);
        let plain = ok(&["run", s(&one), "--verify-single"]);
        std::fs::write(dir.join("clock.yaml"), "step_s: 0.01\n").unwrap();
        assert_eq!(count(&ok(&["run", s(&one), "--runtime", s(&dir.join("clock.yaml"))])), count(&plain));
        ended.push(count(&plain));
        std::fs::remove_dir_all(&out).unwrap();
        std::fs::remove_dir_all(&one).unwrap();
    }
    assert!(ended[0] < ended[1], "{ended:?}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A device nobody listed joins when its heartbeat says what it is and where it is connected: it takes a part at the
/// next split, and the numbers stay those of one device. The user's `device.yaml` stays as it is, and reading it
/// again does not take the device away.
#[test]
fn a_new_device_joins_by_its_own_declaration() {
    let (_, out) = prepared("joins", &[]);
    let dir = out.parent().unwrap().to_path_buf();
    let (file, stats, map) = (dir.join("joins.yaml"), dir.join("joins.json"), read(&dir.join("device.yaml")));
    let run = |events: &str| {
        std::fs::write(&file, format!("clock: mock\nstep_s: 0.05\nevents:\n{events}")).unwrap();
        let t = ok(&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats), "--verify-single"]);
        (t, read(&stats))
    };
    let join = "  - {step: 4, heartbeat: d, declares: {class: cpu, memory_bytes: 100000000}, networks: [cable]}\n";
    let (t, joined) = run(join);
    assert!(t.contains("bit for bit"), "{t}");
    assert!(joined.contains("\"cause\":\"device_joined\"") && joined.contains("\"strangers\":{}"), "{joined}");
    assert_eq!(joined.matches("\"to\":\"rebuilt\"").count(), 1, "{joined}");
    assert!(joined.contains("\"devices\":[\"a\",\"b\",\"c\",\"d\"]"), "{joined}");
    // without the declaration nothing follows
    let (_, silent) = run("  - {step: 4, heartbeat: d}\n");
    assert!(silent.contains("\"strangers\":{\"d\":1}") && silent.contains("\"rewrites\":[]"), "{silent}");
    // the file is read again with another text: d stays; then d is lost like any other device
    std::fs::write(dir.join("again.yaml"), format!("{map}# read again\n")).unwrap();
    let (_, lost) = run(&format!("{join}  - {{step: 12, device_yaml: again.yaml}}\n  - {{step: 20, stop_device: d}}\n"));
    assert_eq!(lost.matches("\"cause\":\"device_lost\",\"subject\":\"d\"").count(), 1, "{lost}");
    assert_eq!(read(&dir.join("device.yaml")), map);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What a run may go back to, and what a device that joined by its own word may change.
#[test]
fn a_joined_device_neither_replaces_a_lost_save_nor_takes_a_plan_away() {
    let dir = scratch("joined-saves");
    std::fs::write(dir.join("device.yaml"), MAP).unwrap();
    std::fs::write(dir.join("m.toml"), "[problem]\nkind = \"heat\"\ngrid = [8]\nspacing = 0.05\ndt = 0.001\nsteps = 40\n\n[coefficients]\nalpha = 0.5\n").unwrap();
    let (out, file, stats) = (dir.join("out"), dir.join("runtime.yaml"), dir.join("stats.json"));
    ok(&["partition", s(&dir.join("m.toml")), "--devices", s(&dir.join("device.yaml")), "--recovery", "rollback", "--checkpoint-interval", "2", "-o", s(&out)]);
    let events = |events: &str| {
        std::fs::write(&file, format!("clock: mock\nstep_s: 0.05\nevents:\n{events}")).unwrap();
        ["run", s(&out), "--runtime", s(&file), "--verify-single", "--stats", s(&stats)].map(str::to_string)
    };
    let run = |list: &str| {
        let args = events(list);
        ok(&args.iter().map(String::as_str).collect::<Vec<_>>())
    };
    let stops = |list: &str| {
        let args = events(list);
        fails(&args.iter().map(String::as_str).collect::<Vec<_>>(), "E_NO_FALLBACK")
    };
    // a's part was saved on a and b alone; a new plan in between, with other places for the saves, changes nothing
    let both = "  - {step: 2, stop_device: a}\n  - {step: 2, stop_device: b}\n";
    assert!(stops(both).contains("save of step 2"));
    let e = stops(&format!("  - {{step: 2, heartbeat: \"0d\", declares: {{class: cpu}}, networks: [cable]}}\n{both}"));
    assert!(e.contains("save of step"), "{e}");
    // once the new plan has made a save of its own, that one counts: nothing it needs is on a and c alone
    let t = run("  - {step: 2, heartbeat: d, declares: {class: cpu}, networks: [cable]}\n  - {step: 20, stop_device: c}\n  - {step: 20, stop_device: d}\n");
    assert!(t.contains("bit for bit"), "{t}");

    // a device of no use, or one that computes in another format, does not make the next loss fatal
    for (word, why) in [("memory_bytes: 1", "the plan for the loss of"), ("numeric: f32", "the plan is made without d")] {
        let args = events(&format!("  - {{step: 0, heartbeat: d, declares: {{class: cpu, {word}}}, networks: [cable]}}\n  - {{step: 1, stop_device: b}}\n  - {{step: 20, stop_device: c}}\n"));
        let o = dyne(&args.iter().map(String::as_str).collect::<Vec<_>>());
        let e = text(&o.stderr);
        assert!(o.status.success() && text(&o.stdout).contains("1 parts ran 40 steps"), "{word}: {e} {}", text(&o.stdout));
        assert!(e.contains("joined by its own word") && e.contains(why), "{word}: {e}");
        assert!(read(&stats).contains("\"to\":\"fallback\""), "{word}");
    }

    // device.yaml takes the device out again once it has listed it
    let with_d = MAP.replace("[a, b, c]", "[a, b, c, d]") + "  - {id: d, class: cpu}\n";
    std::fs::write(dir.join("with.yaml"), with_d).unwrap();
    std::fs::write(dir.join("again.yaml"), format!("{MAP}# without d\n")).unwrap();
    run("  - {step: 4, heartbeat: d, declares: {class: cpu}, networks: [cable]}\n  - {step: 10, device_yaml: with.yaml}\n  - {step: 25, device_yaml: again.yaml}\n");
    let plans = || {
        let mut names: Vec<String> = std::fs::read_dir(out.join("replans")).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    };
    let last = plans().pop().unwrap();
    let plan = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("replans").join(&last))).unwrap();
    assert!(plan.parts.iter().all(|p| p.device != "d"), "{last}");

    // replans/ holds the plans of the last run, and what somebody else put there
    std::fs::write(out.join("replans/notes.json"), "{}").unwrap();
    run("  - {step: 1000, stop_device: a}\n");
    assert_eq!(plans(), ["notes.json"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run whose values overflow is refused for that, though one device overflows in the same way.
#[test]
fn an_overflow_under_events_is_an_error_of_its_own() {
    let (dir, out) = prepared("overflow", &[]);
    let file = dir.join("big.yaml");
    std::fs::write(&file, "inputs:\n  - {unit: 20, add: 1.0e308}\n").unwrap();
    let e = fails(&["run", s(&out), "--runtime", s(&file), "--verify-single"], "E_MODE_UNSUPPORTED");
    assert!(e.contains("the run gave a value that is not finite") && !e.contains("the run does not equal"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Without a word about self-healing a split comes with a plan for the loss of every device and saves nothing; a device
/// whose loss leaves no plan is a warning then, and an error once self-healing is asked for. Above 100 devices, or
/// with `never`, the plan and the text say that none were made.
#[test]
fn fallback_plans_are_made_without_being_asked() {
    let dir = scratch("default");
    let (heat, map, out) = (dir.join("heat.toml"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&heat, HEAT).unwrap();
    std::fs::write(&map, MAP).unwrap();
    let split = |devices: &str, more: &[&str]| {
        let _ = std::fs::remove_dir_all(&out);
        let o = dyne(&[&["partition", s(&heat), "--devices", devices, "-o", s(&out)][..], more].concat());
        assert!(o.status.success(), "{}", text(&o.stderr));
        ok(&["verify", s(&out)]);
        let plan = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap();
        (plan, text(&o.stdout), text(&o.stderr))
    };
    let made = |plan: &dyne_split::plan::PartitionPlan| plan.decisions.iter().filter(|d| d.rule == "REQ-HEAL-1").map(|d| d.evidence[0].1.clone()).collect::<Vec<_>>();
    let (plan, said, warned) = split(s(&map), &[]);
    assert_eq!(plan.fallbacks.iter().map(|f| f.0.as_str()).collect::<Vec<_>>(), ["a", "b", "c"]);
    assert!(plan.checkpoint.is_none() && plan.parts.iter().all(|p| p.checkpoint_on.is_empty() && p.saved_states_bytes == 0));
    assert!(said.contains("3 of 3, in fallback/; no state is saved") && !warned.contains("W_NO_FALLBACK"), "{said} {warned}");
    assert_eq!(made(&plan), ["3"]);
    ok(&["verify", s(&out), "--plan", "fallback/without-b.json"]);
    // it runs as any other plan, and goes on after a loss from the start, since nothing was saved
    std::fs::write(dir.join("loss.yaml"), "step_s: 0.05\nevents:\n  - {step: 12, stop_device: b}\n").unwrap();
    assert!(ok(&["run", s(&out), "--verify-single"]).contains("bit for bit: yes"));
    assert!(ok(&["run", s(&out), "--runtime", s(&dir.join("loss.yaml")), "--verify-single", "--stats", s(&dir.join("s.json"))]).contains("bit for bit: yes"));
    assert!(read(&dir.join("s.json")).contains("\"to_step\":0}"));
    // the same split with the plans left out
    let (bare, said, _) = split(s(&map), &["--fallback-plans", "never"]);
    assert!(bare.same_split(&plan) && bare.fallbacks.is_empty() && bare.single_points.is_empty() && !out.join("fallback").exists());
    assert!(said.contains("no fallback plans were made beforehand (--fallback-plans never)") && made(&bare) == ["0"], "{said}");
    // one device: a warning, and with a setting of self-healing the error
    let (one, said, warned) = split("1", &[]);
    assert_eq!(one.single_points.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), ["node0"]);
    assert!(warned.contains("W_NO_FALLBACK") && warned.contains("\"devices\":\"node0\"") && said.contains("without a plan for node0"), "{said} {warned}");
    fails(&["partition", s(&heat), "--devices", "1", "--recovery", "rollback", "-o", s(&dir.join("no"))], "E_NO_FALLBACK");
    // many devices
    std::fs::write(&heat, HEAT.replace("[18, 12]", "[6]")).unwrap();
    let (many, said, warned) = split("101", &["--set", "parts=auto"]);
    assert!(many.fallbacks.is_empty() && made(&many) == ["0"] && said.contains("101 devices") && !warned.contains("W_NO_FALLBACK"), "{said} {warned}");
    let (asked, _, _) = split("101", &["--set", "parts=auto", "--fallback-plans", "always"]);
    assert_eq!(asked.fallbacks.len(), 101);
    assert_eq!(split("100", &["--set", "parts=auto"]).0.fallbacks.len(), 100);
    assert!(fails(&["partition", s(&heat), "--devices", s(&map), "--fallback-plans", "never", "--recovery", "none", "-o", s(&dir.join("no"))], "E_BAD_INPUT").contains("--fallback-plans"));
    assert!(fails(&["partition", s(&heat), "--devices", s(&map), "--fallback-plans", "maybe", "-o", s(&dir.join("no"))], "E_BAD_INPUT").contains("maybe"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A solve under self-healing that does not converge says why, as one without it does, and a source that vanishes in
/// 64-bit numbers is refused before the solve, with and without events.
#[test]
fn a_solve_that_fails_under_self_healing_says_why() {
    let dir = scratch("solve-why");
    let file = |spacing: &str, source: &str| format!("[problem]\nkind = \"poisson\"\ngrid = [12, 10]\nspacing = {spacing}\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n{source}");
    let (problem, out) = (dir.join("poisson.toml"), dir.join("out"));
    std::fs::write(dir.join("calm.yaml"), "version: 1\n").unwrap();
    std::fs::write(dir.join("loss.yaml"), "events:\n  - {step: 3, stop_device: node1}\n").unwrap();
    std::fs::write(&problem, file("0.05", "")).unwrap();
    ok(&["partition", s(&problem), "--devices", "3", "--set", "solve_max_exchanges=5", "-o", s(&out)]);
    let plain = fails(&["run", s(&out)], "E_MODE_UNSUPPORTED");
    let why = "the residual was still larger than what rounding can make";
    assert!(plain.contains(why), "{plain}");
    for runtime in ["calm.yaml", "loss.yaml"] {
        let e = fails(&["run", s(&out), "--runtime", s(&dir.join(runtime))], "E_MODE_UNSUPPORTED");
        assert!(e.contains(why), "{runtime}: {e}");
    }
    // spacing squared times the source is below what 64 bits hold
    let source: Vec<u8> = std::iter::repeat_n(1e-310f64.to_le_bytes(), 120).flatten().collect();
    std::fs::write(dir.join("source.f64"), &source).unwrap();
    std::fs::write(&problem, file("1e-10", &format!("\n[initial]\nfile = \"source.f64\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&source)))).unwrap();
    ok(&["partition", s(&problem), "--devices", "3", "-o", s(&out)]);
    for runtime in ["calm.yaml", "loss.yaml"] {
        fails(&["run", s(&out), "--runtime", s(&dir.join(runtime))], "E_BAD_INPUT");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The times in the runtime file, and messages that are lost and sent again, are no events: the solve is compared with one
/// device, in each mode as `dyne run` does. A solve that does not converge names the mode of its plan.
#[test]
fn a_solve_with_settings_only_is_compared_with_one_device() {
    let dir = scratch("solve-settings");
    let (problem, out, file) = (dir.join("poisson.toml"), dir.join("out"), dir.join("runtime.yaml"));
    std::fs::write(&problem, "[problem]\nkind = \"poisson\"\ngrid = [9, 7]\nspacing = 0.1\ndt = 0.02\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    for (mode, says) in [("exact", "equal to one device bit for bit: yes"), ("realtime", "; within the tolerance 1e-5: yes")] {
        ok(&["partition", s(&problem), "--devices", "3", "--mode", mode, "--set", "latency_factor=1", "-o", s(&out)]);
        for runtime in ["{}", "step_s: 0.05", "clock: mock\nheartbeat_timeout_s: 0.5", "drop_rate: 0.05\nseed: 4"] {
            std::fs::write(&file, format!("{runtime}\n")).unwrap();
            let said = ok(&["run", s(&out), "--runtime", s(&file), "--verify-single"]);
            assert!(said.contains(says), "{mode} {runtime}: {said}");
        }
        std::fs::write(&file, "events:\n  - {step: 3, stop_device: node1}\n").unwrap();
        fails(&["run", s(&out), "--runtime", s(&file), "--verify-single"], "E_MODE_UNSUPPORTED");
        ok(&["partition", s(&problem), "--devices", "3", "--mode", mode, "--set", "latency_factor=1", "--set", "solve_max_exchanges=5", "-o", s(&out)]);
        let e = fails(&["run", s(&out), "--runtime", s(&file)], "E_MODE_UNSUPPORTED");
        assert!(e.contains(&format!("\"mode\":\"{mode}\"")) && e.contains("did not reach the plan's tolerance"), "{mode}: {e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// How far a device must move to count as moved is a setting; a heartbeat of a device nobody listed changes nothing
/// and is counted.
#[test]
fn a_move_has_a_threshold_and_strangers_are_counted() {
    let (_, out) = prepared("moves", &[]);
    let dir = out.parent().unwrap().to_path_buf();
    let file = dir.join("moves.yaml");
    let run = |threshold: &str| {
        std::fs::write(&file, format!("{threshold}events:\n  - {{step: 2, heartbeat: a, pos: [0, 0, 0]}}\n  - {{step: 4, heartbeat: a, pos: [0.5, 0, 0]}}\n  - {{step: 6, heartbeat: zz}}\n  - {{step: 8, heartbeat: zz, pos: [9, 9, 9]}}\n")).unwrap();
        let text = ok(&["run", s(&out), "--runtime", s(&file), "--stats", s(&dir.join("moves.json"))]);
        assert!(text.contains("2 heartbeats of zz"), "{text}");
        read(&dir.join("moves.json"))
    };
    let standing = run("");
    assert!(standing.contains("\"strangers\":{\"zz\":2}") && standing.contains("\"rewrites\":[]"), "{standing}");
    let moved = run("move_threshold_m: 0.4\n");
    assert!(moved.contains("\"cause\":\"device_moved\"") && moved.contains("\"strangers\":{\"zz\":2}"), "{moved}");
    std::fs::write(&file, "move_threshold_m: 0\n").unwrap();
    assert!(fails(&["run", s(&out), "--runtime", s(&file)], "E_BAD_INPUT").contains("move_threshold_m"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Lost messages in the synchronous mode (issue #626): each is sent again until it arrives, so the result keeps its bits; what never arrives stops
/// the run; and a network that loses most of them is observed to be weak, and as strong as declared again once they arrive.
#[test]
fn lost_messages_are_sent_again_until_they_arrive() {
    let (dir, out) = prepared("again", &["--recovery", "none"]);
    let stats = dir.join("stats.json");
    let run = |runtime: &str| {
        std::fs::write(dir.join("runtime.yaml"), runtime).unwrap();
        let o = Command::new(env!("CARGO_BIN_EXE_dyne")).args(["run", s(&out), "--runtime", s(&dir.join("runtime.yaml")), "--stats", s(&stats), "--verify-single"]).output().unwrap();
        (o.status.success(), text(&o.stdout), text(&o.stderr), std::fs::read_to_string(&stats).unwrap_or_default())
    };
    let resent = |t: &str| t.split("\"resent\":").skip(1).map(|x| x.split(',').next().unwrap().parse::<u64>().unwrap()).sum::<u64>();
    let exchanges = |t: &str| t.split("\"exchanges\":").skip(1).map(|x| x.split(',').next().unwrap().parse::<u64>().unwrap()).sum::<u64>();
    for (rate, low, high) in [("0.5", 0.7, 1.4), ("0.9", 6.0, 13.0)] {
        let (ok, said, _, t) = run(&format!("drop_rate: {rate}\nseed: 3\n"));
        assert!(ok && said.contains("equal to one device bit for bit: yes"), "{said}");
        // rate / (1 - rate) times more sends than messages
        let share = resent(&t) as f64 / exchanges(&t) as f64;
        assert!(share > low && share < high, "{rate}: {share} {t}");
        assert_eq!(t.contains("\"cause\":\"strength_changed\""), rate == "0.9", "{rate}: {t}");
    }
    let (ok, _, said, _) = run("drop_rate: 1\nseed: 3\n");
    assert!(!ok && said.contains("E_MODE_UNSUPPORTED") && said.contains("did not arrive"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// In the synchronous mode the sums for the global component and its corrections can get lost too (issue #663). They are sent again, so a solve takes the
/// same iterations to the same bits; the corrections are what makes it that short.
#[test]
fn lost_sums_of_the_global_component_are_sent_again() {
    let dir = scratch("sums");
    let (problem, out, file, stats) = (dir.join("poisson.toml"), dir.join("out"), dir.join("runtime.yaml"), dir.join("stats.json"));
    std::fs::write(&problem, "[problem]\nkind = \"poisson\"\ngrid = [9, 7]\nspacing = 0.1\ndt = 0.02\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    ok(&["partition", s(&problem), "--devices", "3", "--set", "latency_factor=1", "-o", s(&out)]);
    let run = |runtime: &str| {
        std::fs::write(&file, runtime).unwrap();
        let said = ok(&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats), "--verify-single"]);
        assert!(said.contains("equal to one device bit for bit: yes"), "{runtime}: {said}");
        let t = read(&stats);
        let of = |key: &str| t.split(&format!("\"{key}\":")).nth(1).unwrap().split(',').next().unwrap().to_string();
        (of("iterations"), of("values_sha256"), of("sums_resent").parse::<u64>().unwrap())
    };
    let calm = run("step_s: 0.05\n");
    assert_eq!(calm.2, 0);
    let lossy = run("drop_rate: 0.3\nseed: 4\n");
    assert_eq!((&lossy.0, &lossy.1), (&calm.0, &calm.1));
    // two of the three parts are on other devices than the global component; each sends a sum and gets a correction in every iteration but the first
    let messages = 4.0 * (calm.0.parse::<f64>().unwrap() - 1.0);
    let share = lossy.2 as f64 / messages;
    assert!(share > 0.25 && share < 0.65, "{} of {messages}", lossy.2);
    // where most are lost, a message is lost again and again: 0.8 / 0.2 = 4 times more sends than messages, and not one more at most
    let share = run("drop_rate: 0.8\nseed: 4\n").2 as f64 / messages;
    assert!(share > 3.0 && share < 5.0, "{share}");
    // every third send is lost, so at most one of a part's in a step: the step waits 1 ms there and 1 ms back for the lost sums of the two parts, which
    // are under way at the same time, as long again for the corrections, and for the messages between parts
    assert_eq!(run("drop_pattern: every_nth\nn: 3\n").1, calm.1);
    let t = read(&stats);
    let all = |key: &str| t.split(&format!("\"{key}\":")).skip(1).map(|x| x.split([',', '}']).next().unwrap().parse::<f64>().unwrap()).collect::<Vec<_>>();
    let (between, sums, wait) = (all("resent")[0], all("sums_resent")[0], all("resend_wait_s")[0]);
    assert!(all("resent").iter().all(|&n| n == between) && sums > 100.0, "{t}");
    assert!((wait - 0.002 * (between + sums / 2.0)).abs() < 1e-9, "{wait} s for {between} and {sums}");
    std::fs::write(&file, "drop_pattern: every_nth\nn: 1\n").unwrap();
    assert!(fails(&["run", s(&out), "--runtime", s(&file)], "E_MODE_UNSUPPORTED").contains("did not arrive"));
    std::fs::remove_dir_all(&dir).unwrap();
}
