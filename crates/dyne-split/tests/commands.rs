//! The commands take the device map (issue #561, requirement REQ-MAP-1): `--devices` is a `device.yaml`, or a whole
//! number as the shorthand that generates one; without it nothing is split.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use dyne_split::device_map::DeviceMapInput;
use dyne_split::sha256::sha256_hex;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");

/// Two small boards and a PC on one slow radio network.
const MAP: &str = "\
networks:
  - {id: radio, kind: wireless, bandwidth_bps: 250000, devices: [m0, m1, pc]}
devices:
  - {id: m0, class: mcu}
  - {id: m1, class: mcu}
  - {id: pc, class: cpu}
";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-split-commands-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dyne-split-run")).args(args).output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace('\r', "")
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap()
}

#[test]
fn split_run_needs_a_device_map() {
    let o = run(&["--dynm", MODEL]);
    assert_eq!(o.status.code(), Some(1));
    assert!(o.stdout.is_empty());
    assert_eq!(
        text(&o.stderr),
        "{\"code\":\"E_NO_DEVICE_MAP\",\"message\":\"no device map was given: a split needs a model and a device map (device.yaml)\",\"details\":{}}\n"
    );
    // a device map that cannot be read or is wrong: a structured error, and no output directory
    let dir = scratch("bad");
    let out = dir.join("out");
    let o = run(&["--dynm", MODEL, "--devices", dir.join("missing.yaml").to_str().unwrap(), "--out", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_BAD_INPUT\""));
    let bad = dir.join("bad.yaml");
    std::fs::write(&bad, MAP.replace("class: cpu", "class: mainframe")).unwrap();
    let o = run(&["--dynm", MODEL, "--devices", bad.to_str().unwrap(), "--split", "match", "--out", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_BAD_INPUT\",\"message\":\"bad input at devices[2].class"));
    assert!(!out.exists());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_number_of_devices_generates_a_device_map_and_is_matched_like_any_other() {
    // the shorthand is a device map like a written one: the matched split is the default, and the figures printed
    // are the generated map's
    let o = run(&["--dynm", MODEL, "--devices", "3"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let stdout = text(&o.stdout);
    assert_eq!(stdout.lines().count(), 2, "{stdout}");
    assert!(stdout.lines().next().unwrap().contains("3 devices of the device map generated for that number"), "{stdout}");
    assert!(stdout.lines().nth(1).unwrap().starts_with("  matched against the device map ("), "{stdout}");
    assert!(stdout.contains("within the limits") && stdout.trim_end().ends_with("bit for bit: yes"), "{stdout}");
    // the same map written out gives the same matched line
    let dir = scratch("gen");
    let written = dir.join("three.yaml");
    std::fs::write(&written, DeviceMapInput::from_nodes(3).unwrap().yaml).unwrap();
    let w = text(&run(&["--dynm", MODEL, "--devices", written.to_str().unwrap()]).stdout);
    assert_eq!(w.lines().nth(1), stdout.lines().nth(1));
    // the fixed forms stay by name; the old option for a placeholder memory is refused
    let all = text(&run(&["--dynm", MODEL, "--devices", "3", "--split", "all"]).stdout);
    assert_eq!(all.lines().filter(|l| l.ends_with("bit for bit: yes")).count(), 4, "{all}");
    let o = run(&["--dynm", MODEL, "--devices", "3", "--device-kib", "16"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).contains("memory_bytes"), "{}", text(&o.stderr));

    // with --out, the generated device map is written next to its resource.yaml
    let out = dir.join("out");
    let o = run(&["--dynm", MODEL, "--devices", "3", "--split", "rows", "--out", out.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let generated = DeviceMapInput::from_nodes(3).unwrap();
    assert_eq!(read(&out.join("device.yaml")), generated.yaml);
    assert_eq!(read(&out.join("resource.yaml")), generated.resource().unwrap().to_yaml());
    assert!(!out.join("plan.json").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_matched_split_depends_on_the_device_map_and_stays_bit_exact() {
    let dir = scratch("match");
    let map = dir.join("device.yaml");
    std::fs::write(&map, MAP).unwrap();
    let plan_of = |devices: &str, name: &str| {
        let out = dir.join(name);
        let o = run(&["--dynm", MODEL, "--devices", devices, "--split", "match", "--out", out.to_str().unwrap()]);
        assert!(o.status.success(), "{}", text(&o.stderr));
        let stdout = text(&o.stdout);
        assert_eq!(stdout.lines().count(), 2, "{stdout}");
        assert!(stdout.lines().nth(1).unwrap().starts_with("  matched against the device map ("), "{stdout}");
        assert!(stdout.trim_end().ends_with("equal to the unsplit network bit for bit: yes"), "{stdout}");
        // the plan names the hashes of the two files written next to it
        let plan = read(&out.join("plan.json"));
        assert!(plan.contains(&format!("\"device_yaml_sha256\":\"{}\"", sha256_hex(read(&out.join("device.yaml")).as_bytes()))));
        assert!(plan.contains(&format!("\"devices_sha256\":\"{}\"", sha256_hex(read(&out.join("resource.yaml")).as_bytes()))));
        assert!(out.join("parts").join("part-0000.json").exists());
        plan
    };
    let written = plan_of(map.to_str().unwrap(), "written");
    assert_eq!(read(&dir.join("written").join("device.yaml")), MAP);
    assert!(written.contains("\"device\":\"pc\"") && written.contains("\"networks\":[\"radio\"]"), "{written}");
    // the same command again gives the same bytes
    assert_eq!(plan_of(map.to_str().unwrap(), "again"), written);
    // the same network on three equal devices on a cable is split differently: the parts hold other units
    let equal = plan_of("3", "equal");
    let parts = |plan: &str| plan[plan.find("\"parts\":").unwrap()..plan.find("\"interfaces\":").unwrap()].split("\"units\":").skip(1).map(|p| p[..p.find(",\"memory_bytes\"").unwrap()].to_string()).collect::<Vec<_>>();
    assert_eq!(parts(&written).len(), 3);
    assert_ne!(parts(&written), parts(&equal));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn split_plan_records_the_device_map_it_was_made_for() {
    let dir = scratch("plan");
    let bin = env!("CARGO_BIN_EXE_dyne-split-plan");
    let plan = |args: &[&str]| Command::new(bin).args(args).output().unwrap();
    // the number in --split is the shorthand: the generated device map is written with the boards' files
    let out = dir.join("four");
    let o = plan(&["--out", out.to_str().unwrap(), "--grid", "12x12", "--steps", "5", "--split", "rect:2x2"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let generated = DeviceMapInput::from_nodes(4).unwrap();
    assert_eq!(read(&out.join("device.yaml")), generated.yaml);
    assert_eq!(read(&out.join("resource.yaml")), generated.resource().unwrap().to_yaml());
    let boards = read(&out.join("expected.txt"));
    assert_eq!(boards.lines().count(), 4);
    // the same with --devices 4 and with a written device map of four devices: the same boards
    let written = dir.join("device.yaml");
    std::fs::write(&written, &generated.yaml).unwrap();
    for (name, devices) in [("number", "4"), ("file", written.to_str().unwrap())] {
        let out = dir.join(name);
        let o = plan(&["--out", out.to_str().unwrap(), "--grid", "12x12", "--steps", "5", "--split", "rect:2x2", "--devices", devices]);
        assert!(o.status.success(), "{}", text(&o.stderr));
        assert_eq!(read(&out.join("expected.txt")), boards);
        assert_eq!(read(&out.join("device.yaml")), generated.yaml);
    }
    // a device map that does not have the split's number of devices is refused, and nothing is written
    let three = dir.join("three.yaml");
    std::fs::write(&three, MAP).unwrap();
    let out = dir.join("refused");
    let o = plan(&["--out", out.to_str().unwrap(), "--grid", "12x12", "--steps", "5", "--split", "rect:2x2", "--devices", three.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_BAD_INPUT\",\"message\":\"bad input at --devices: the device map has 3 devices"));
    assert!(!out.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn split_compare_predict_needs_a_device_map() {
    let bin = env!("CARGO_BIN_EXE_dyne-split-compare");
    let predict = |extra: &[&str]| Command::new(bin).args(["--predict", "--grid", "12", "--us-per-point", "67", "--rtt-ms", "4"]).args(extra).output().unwrap();
    let o = predict(&[]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_NO_DEVICE_MAP\""));
    let number = predict(&["--devices", "4"]);
    assert!(number.status.success());
    let dir = scratch("compare");
    let written = dir.join("device.yaml");
    std::fs::write(&written, DeviceMapInput::from_nodes(4).unwrap().yaml).unwrap();
    let file = predict(&["--devices", written.to_str().unwrap()]);
    assert_eq!(text(&file.stdout), text(&number.stdout));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn with_a_written_device_map_the_matched_split_is_the_default() {
    let dir = scratch("default");
    let map = dir.join("device.yaml");
    std::fs::write(&map, MAP).unwrap();
    let default = run(&["--dynm", MODEL, "--devices", map.to_str().unwrap()]);
    let named = run(&["--dynm", MODEL, "--devices", map.to_str().unwrap(), "--split", "match"]);
    assert!(default.status.success(), "{}", text(&default.stderr));
    assert_eq!(text(&default.stdout), text(&named.stdout));
    assert!(text(&default.stdout).contains("matched against the device map"));
    // the fixed forms stay available by name, as baselines
    let all = text(&run(&["--dynm", MODEL, "--devices", map.to_str().unwrap(), "--split", "all"]).stdout);
    assert_eq!(all.lines().filter(|l| l.ends_with("bit for bit: yes")).count(), 4, "{all}");
    assert!(!all.contains("matched against the device map"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_graph_file_is_matched_against_the_device_map_and_needs_one() {
    use dyne_split::coupling::{Coupling, CouplingGraph, Field, Kind, Reach, Timescale, Unit};
    use dyne_split::rational::Rational;
    // a chain of 30 units, each needing its two neighbours
    let n = 30u64;
    let units = (0..n).map(|i| Unit::new(i, 0, 100, 64, Rational::from_int(100))).collect();
    let mut couplings = Vec::new();
    for i in 0..n - 1 {
        for (src, dst) in [(i, i + 1), (i + 1, i)] {
            couplings.push(Coupling::new(src, dst, Rational::new(1, 4).unwrap(), Timescale::Inf, Kind::Flux, 8));
        }
    }
    let cg = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap();
    let dir = scratch("graph");
    let (file, map, out) = (dir.join("chain.dcg"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&file, dyne_split::dcg::to_text(&cg)).unwrap();
    std::fs::write(&map, MAP).unwrap();

    // without a device map: nothing is split
    let o = run(&["--from-graph", file.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_NO_DEVICE_MAP\""));

    let o = run(&["--from-graph", file.to_str().unwrap(), "--devices", map.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let stdout = text(&o.stdout);
    assert!(stdout.contains("30 units, 58 couplings; 3 devices of the device map"), "{stdout}");
    assert_eq!(stdout.lines().filter(|l| l.starts_with("  part ")).count(), 3, "{stdout}");
    let plan = read(&out.join("plan.json"));
    assert!(plan.contains(&format!("\"graph_sha256\":\"{}\"", dyne_split::dcg::sha256_hex(&cg))));
    assert!(plan.contains("\"template_sha256\":null,\"instance_sha256\":null"));
    assert!(plan.contains(&format!("\"devices_sha256\":\"{}\"", sha256_hex(read(&out.join("resource.yaml")).as_bytes()))));
    assert!(plan.contains("\"kind\":\"flux\""), "{plan}");
    assert_eq!(read(&out.join("device.yaml")), MAP);
    // a graph has no update rule: the plan alone, and stability does not apply
    assert!(!out.join("parts").exists());
    assert!(plan.contains("\"status\":\"not_applicable\""), "{plan}");

    // a file that is not a graph: a structured error and no output directory
    let bad = dir.join("bad.dcg");
    std::fs::write(&bad, "not a graph\n").unwrap();
    let out2 = dir.join("out2");
    let o = run(&["--from-graph", bad.to_str().unwrap(), "--devices", "3", "--out", out2.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_BAD_INPUT\""), "{}", text(&o.stderr));
    assert!(!out2.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

const HEAT: &str = "\
[problem]
kind = \"heat\"
grid = [24, 24]
spacing = 0.05
dt = 0.001
steps = 60

[coefficients]
alpha = 0.5

[boundary]
kind = \"insulated\"
";

#[test]
fn a_problem_file_is_matched_planned_run_and_checked_against_one_device() {
    let dir = scratch("problem");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    // no device map: nothing is split
    let o = run(&["--problem", heat.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_NO_DEVICE_MAP\""));

    let go = |problem: &Path, devices: &str, name: &str| {
        let out = dir.join(name);
        let o = run(&["--problem", problem.to_str().unwrap(), "--devices", devices, "--out", out.to_str().unwrap()]);
        assert!(o.status.success(), "{}", text(&o.stderr));
        let stdout = text(&o.stdout);
        assert!(stdout.trim_end().ends_with("equal to one device bit for bit: yes"), "{stdout}");
        let hash = stdout.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
        (read(&out.join("plan.json")), hash, out)
    };
    let (four, hash4, out) = go(&heat, "4", "four");
    assert_eq!(four.matches("\"device\":\"node").count(), 4, "{four}");
    assert!(!four.contains("\"template_sha256\":null") && !four.contains("\"instance_sha256\":null"), "{four}");
    assert!(four.contains("\"kind\":\"flux\"") && four.contains("\"mode\":\"exact\""), "{four}");
    assert!(four.contains(&format!("\"devices_sha256\":\"{}\"", sha256_hex(read(&out.join("resource.yaml")).as_bytes()))));
    // the generated device map is kept as a file, and the plan names its hash
    assert_eq!(read(&out.join("device.yaml")), DeviceMapInput::from_nodes(4).unwrap().yaml);
    assert!(four.contains(&format!("\"device_yaml_sha256\":\"{}\"", sha256_hex(read(&out.join("device.yaml")).as_bytes()))));
    // the same command again: the same plan, byte for byte
    assert_eq!(go(&heat, "4", "again").0, four);

    // another device map: another split, the same final values (where it is cut does not change the result)
    let map = dir.join("device.yaml");
    std::fs::write(&map, "networks:\n  - {id: cable, kind: wired, devices: [big, small]}\ndevices:\n  - {id: big, class: cpu}\n  - {id: small, class: mcu, memory_bytes: 262144}\n").unwrap();
    let (two, hash2, _) = go(&heat, map.to_str().unwrap(), "two");
    assert!(two.contains("\"device\":\"big\"") && two.contains("\"device\":\"small\""), "{two}");
    assert_eq!(hash2, hash4);
    // the small device holds fewer units than the big one: the split follows the device map
    let units = |plan: &str, device: &str| -> u64 {
        let part = &plan[plan.find(&format!("\"device\":\"{device}\"")).unwrap()..];
        let list = &part[part.find("\"units\":[[").unwrap() + 9..part.find("]]").unwrap() + 1];
        list.split("],[").map(|r| r.trim_matches(|c| c == '[' || c == ']')).map(|r| { let (a, b) = r.split_once(',').unwrap(); b.parse::<u64>().unwrap() - a.parse::<u64>().unwrap() + 1 }).sum()
    };
    assert_eq!(units(&two, "big") + units(&two, "small"), 24 * 24);
    assert!(units(&two, "small") < units(&two, "big"), "{two}");

    // the wave equation with a wrapped grid, in one and in three dimensions
    for (grid, name) in [("[40]", "wave1"), ("[10, 8, 6]", "wave3")] {
        let wave = dir.join(format!("{name}.toml"));
        std::fs::write(&wave, HEAT.replace("\"heat\"", "\"wave\"").replace("alpha = 0.5", "c = 20").replace("insulated", "periodic").replace("[24, 24]", grid)).unwrap();
        go(&wave, "3", name);
    }

    // the airflow in two dimensions
    let flat = dir.join("lbm2.toml");
    std::fs::write(&flat, HEAT.replace("\"heat\"", "\"lbm\"").replace("alpha = 0.5", "tau = 0.8")).unwrap();
    go(&flat, "3", "lbm2");

    // a solver this tool has no arithmetic for: a structured error and no output, unless only the plan is asked for
    let lbm = dir.join("lbm.toml");
    std::fs::write(&lbm, HEAT.replace("\"heat\"", "\"lbm\"").replace("alpha = 0.5", "tau = 0.8").replace("[24, 24]", "[576]")).unwrap();
    let out = dir.join("lbm");
    let o = run(&["--problem", lbm.to_str().unwrap(), "--devices", "3", "--out", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    // (after the warning that the method's stability condition does not suffice)
    assert!(text(&o.stderr).lines().last().unwrap().starts_with("{\"code\":\"E_MODE_UNSUPPORTED\""), "{}", text(&o.stderr));
    assert!(!out.exists());
    let o = run(&["--problem", lbm.to_str().unwrap(), "--devices", "3", "--out", out.to_str().unwrap(), "--plan-only", "yes"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert!(text(&o.stdout).contains("not run (--plan-only)"));
    assert!(out.join("plan.json").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn split_plan_writes_the_boards_files_for_the_matched_split() {
    let dir = scratch("planmatch");
    let bin = env!("CARGO_BIN_EXE_dyne-split-plan");
    let plan = |args: &[&str]| Command::new(bin).args(args).output().unwrap();
    // without any device information nothing is split: not by default, not with the cost model's choice
    let none = dir.join("none");
    for split in [vec![], vec!["--split", "best"]] {
        let mut args = vec!["--out", none.to_str().unwrap(), "--grid", "12x12", "--steps", "5"];
        args.extend(split);
        let o = plan(&args);
        assert_eq!(o.status.code(), Some(1));
        assert!(text(&o.stderr).starts_with("{\"code\":\"E_NO_DEVICE_MAP\""));
    }
    let o = plan(&["--out", none.to_str().unwrap(), "--grid", "12x12", "--steps", "5", "--split", "match"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_NO_DEVICE_MAP\""));
    assert!(!none.exists());
    for model in ["heat", "wave"] {
        let out = dir.join(model);
        let o = plan(&["--out", out.to_str().unwrap(), "--model", model, "--grid", "12x12", "--steps", "5", "--split", "match", "--devices", "3"]);
        assert!(o.status.success(), "{}", text(&o.stderr));
        // one configuration per device of the map, and the plan they were made from
        assert_eq!(read(&out.join("expected.txt")).lines().filter(|l| l.starts_with("idx ")).count(), 3);
        let json = read(&out.join("plan.json"));
        assert_eq!(json.matches("\"device\":\"node").count(), 3, "{json}");
        assert!(json.contains("\"kind\":\"flux\""), "{json}");
        assert!(json.contains(&format!("\"devices_sha256\":\"{}\"", sha256_hex(read(&out.join("resource.yaml")).as_bytes()))));
        assert!(out.join("cfg_idx2.json").exists() && out.join("device.yaml").exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn other_equations_and_the_poisson_solve_run_from_a_problem_file() {
    let dir = scratch("equations");
    let write = |name: &str, text: String| {
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        path
    };
    // upwind advection and the one-way pair: run and checked like heat
    let advection = write(
        "advection.toml",
        HEAT.replace("\"heat\"", "\"advection_upwind\"").replace("[coefficients]\nalpha = 0.5\n", "[flow]\nvelocity = [10, -2]\n").replace("insulated", "periodic"),
    );
    let pair = write(
        "pair.toml",
        HEAT.replace("\"heat\"", "\"one_way_pair\"").replace("steps = 60", "steps = 60\nsource_every = 4").replace("alpha = 0.5", "alpha = 0.5\nalpha_source = 0.1\ngamma = 2"),
    );
    for file in [&advection, &pair] {
        let o = run(&["--problem", file.to_str().unwrap(), "--devices", "4"]);
        assert!(o.status.success(), "{}", text(&o.stderr));
        assert!(text(&o.stdout).trim_end().ends_with("equal to one device bit for bit: yes"), "{}", text(&o.stdout));
    }

    // the Poisson equation reaches everywhere in one step: the plan has a global component, and the solve is checked
    let poisson = write("poisson.toml", "[problem]\nkind = \"poisson\"\ngrid = [12, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n".to_string());
    let out = dir.join("poisson");
    let o = run(&["--problem", poisson.to_str().unwrap(), "--devices", "4", "--out", out.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let stdout = text(&o.stdout);
    assert!(stdout.contains("global component: yes"), "{stdout}");
    assert!(stdout.contains("solved by iteration with the global component") && stdout.contains("residual within the plan's tolerance: yes"), "{stdout}");
    assert!(stdout.trim_end().ends_with("with a global component the comparison is the plan's residual tolerance: yes"), "{stdout}");
    let plan = read(&out.join("plan.json"));
    assert!(!plan.contains("\"global\":null") && plan.contains("until_converged"), "{plan}");
    // on one device nothing is split, no global component is placed, and the solve is the one-device iteration
    let one = text(&run(&["--problem", poisson.to_str().unwrap(), "--devices", "1"]).stdout);
    assert!(one.contains("global component: none") && one.trim_end().ends_with("equal to one device bit for bit: yes"), "{one}");
    // a Poisson problem that is not fixed at the edge is not solved here
    let free = write("free.toml", read(&poisson).replace("fixed", "periodic"));
    let o = run(&["--problem", free.to_str().unwrap(), "--devices", "4"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stderr).starts_with("{\"code\":\"E_MODE_UNSUPPORTED\""), "{}", text(&o.stderr));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_mode_that_is_not_implemented_and_a_wrong_command_line_stop_with_the_structured_error() {
    let dir = scratch("mode");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let out = dir.join("out");
    let json_line = |o: &Output, code: &str| {
        assert_eq!(o.status.code(), Some(1));
        assert!(o.stdout.is_empty(), "{}", text(&o.stdout));
        let err = text(&o.stderr);
        assert_eq!(err.trim_end().lines().count(), 1, "{err}");
        assert!(err.starts_with(&format!("{{\"code\":\"{code}\",\"message\":\"")) && err.trim_end().ends_with("}}"), "{err}");
        err
    };
    // the realtime mode is named in the error, and nothing is written
    let o = run(&["--problem", heat.to_str().unwrap(), "--devices", "2", "--mode", "realtime", "--out", out.to_str().unwrap()]);
    assert!(json_line(&o, "E_MODE_UNSUPPORTED").contains("\"mode\":\"realtime\""));
    assert!(!out.exists());
    // the synchronous mode is the default and can be named
    let o = run(&["--problem", heat.to_str().unwrap(), "--devices", "2", "--mode", "exact"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    // wrong command lines
    for args in [vec!["--problem", heat.to_str().unwrap(), "--devices", "2", "--mode", "fast"], vec!["--colour", "red"], vec!["--devices", "2"], vec!["--dynm"], vec!["--dynm", MODEL, "--devices", "2", "--split", "diagonal"]] {
        json_line(&run(&args), "E_BAD_INPUT");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_other_commands_fail_with_the_structured_error_too() {
    let dir = scratch("errors");
    let out = dir.join("out");
    let one_json_line = |o: &Output, code: &str, status: i32| {
        assert_eq!(o.status.code(), Some(status));
        let err = text(&o.stderr);
        assert_eq!(err.trim_end().lines().count(), 1, "{err}");
        assert!(err.starts_with(&format!("{{\"code\":\"{code}\",\"message\":\"")) && err.trim_end().ends_with("}}"), "{err}");
        assert!(!out.exists());
    };
    let plan = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_dyne-split-plan")).args(["--out", out.to_str().unwrap()]).args(args).output().unwrap();
    one_json_line(&plan(&["--mode", "realtime"]), "E_MODE_UNSUPPORTED", 1);
    one_json_line(&plan(&["--mode", "sometimes"]), "E_BAD_INPUT", 1);
    one_json_line(&plan(&["--colour", "red"]), "E_BAD_INPUT", 1);
    one_json_line(&plan(&["--split", "spiral:3"]), "E_BAD_INPUT", 1);
    // a plan the firmware cannot carry keeps its exit status 2: 30 strips of a 200-point-wide grid send more values
    // over a link than a board's message holds
    one_json_line(&plan(&["--grid", "200x90", "--split", "rect:1x30", "--steps", "2"]), "E_MODE_UNSUPPORTED", 2);
    let compare = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_dyne-split-compare")).args(args).output().unwrap();
    one_json_line(&compare(&["--predict", "--grid", "many", "--devices", "4", "--us-per-point", "67", "--rtt-ms", "4"]), "E_BAD_INPUT", 1);
    one_json_line(&compare(&["--predict", "--devices", "4"]), "E_BAD_INPUT", 1);
    one_json_line(&compare(&["--ops-per-point", "lots"]), "E_BAD_INPUT", 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_settings_of_partition_are_written_field_by_field_by_a_caller() {
    use dyne_split::commands::PartitionSettings;
    // struct-update syntax from another crate: every field is public
    let settings = PartitionSettings { task: "infer".to_string(), allow_unverified: true, ..PartitionSettings::default() };
    assert_eq!(settings.mode, "exact");
    let mut by_name = PartitionSettings::default();
    by_name.set("parts", "auto").unwrap();
    assert!(by_name.set("parts", "all").is_err());
    assert_ne!(by_name, settings);
}
