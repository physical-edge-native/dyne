//! The two items of the device map that say where the global model goes and which devices get no part (issue #584):
//! `global_model` and `parts: false`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
use dyne_split::device_map::{DeviceMap, DeviceMapInput};
use dyne_split::error::SplitError;
use dyne_split::matching::{Mode, Settings, Supply};
use dyne_split::plan::{partition_graph, PartitionPlan, Partitioned, PlanOptions, Provenance};
use dyne_split::rational::Rational;
use dyne_split::resource::Resource;

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [8, 8]\nspacing = 0.05\ndt = 0.001\nsteps = 40\n\n[coefficients]\nalpha = 0.5\n";
const POISSON: &str = "[problem]\nkind = \"poisson\"\ngrid = [10, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n";

/// Three boards on a radio network, a PC that is also on a cable, and a machine at the other end of that cable. `top` is
/// put at the head, `pc` and `server` into their lines.
fn map(top: &str, pc: &str, server: &str) -> String {
    format!(
        "{top}networks:\n  - {{id: air, kind: wireless, bandwidth_bps: 10000000, devices: [b0, b1, b2, pc]}}\n  - {{id: cable, kind: wired, devices: [pc, server]}}\ndevices:\n  - {{id: b0, class: cpu, flops: 1000000000}}\n  - {{id: b1, class: cpu, flops: 1000000000}}\n  - {{id: b2, class: cpu, flops: 1000000000}}\n  - {{id: pc, class: cpu, flops: 2000000000{pc}}}\n  - {{id: server, class: cpu, flops: 9000000000{server}}}\n"
    )
}

/// Only the boards have parts, and the server has the global model.
fn demo() -> String {
    map("global_model: server\n", ", parts: false", ", parts: false")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-global-device-{}-{name}", std::process::id()));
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

/// `dyne partition` of `problem` over `devices`.
fn split(dir: &Path, problem: &str, devices: &str, more: &[&str]) -> Result<PathBuf, String> {
    let (file, yaml, out) = (dir.join("problem.toml"), dir.join("device.yaml"), dir.join("out"));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::write(&file, problem).unwrap();
    std::fs::write(&yaml, devices).unwrap();
    let o = dyne(&[&["partition", s(&file), "--devices", s(&yaml), "-o", s(&out)][..], more].concat());
    if o.status.success() { Ok(out) } else { Err(text(&o.stderr)) }
}

fn plan(out: &Path) -> PartitionPlan {
    PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap()
}

fn on(plan: &PartitionPlan) -> Vec<&str> {
    let mut on: Vec<&str> = plan.parts.iter().map(|p| p.device.as_str()).collect();
    on.sort_unstable();
    on
}

const CONVERT: [&str; 2] = ["--ai-mode", "structure-native"];

#[test]
fn the_device_map_says_both_and_the_resource_keeps_them() {
    let with = DeviceMap::parse(&demo()).unwrap();
    assert_eq!((with.global_model.as_slice(), with.devices[3].parts), (&["server".to_string()][..], Some(false)));
    assert_eq!(DeviceMap::parse(&with.to_yaml()).unwrap(), with);
    let resource = Resource::from_device_map(&with).unwrap();
    assert_eq!(Resource::parse(&resource.to_yaml()).unwrap(), resource);
    // without them nothing of them is written
    let plain = Resource::from_device_map(&DeviceMap::parse(&map("", "", "")).unwrap()).unwrap().to_yaml();
    assert!(!plain.contains("global_model") && !plain.contains("parts"), "{plain}");
    // `parts: true` is what a blank means
    let said = Resource::from_device_map(&DeviceMap::parse(&map("", ", parts: true", "")).unwrap()).unwrap();
    assert!(Supply::from_device_graph(&said.graph()).devices.iter().all(|d| d.takes_parts()));
    let several = DeviceMap::parse(&map("global_model: [server, pc]\n", "", "")).unwrap();
    assert_eq!(several.global_model, ["server", "pc"]);
    assert_eq!(DeviceMap::parse(&several.to_yaml()).unwrap(), several);
}

#[test]
fn a_device_map_that_cannot_be_meant_is_refused() {
    for (yaml, words) in [
        (map("global_model: sever\n", "", ""), vec!["global_model", "`sever` is not a declared device", "b0, b1, b2, pc, server"]),
        (map("global_model: [server, server]\n", "", ""), vec!["global_model", "twice"]),
        (map("global_model: []\n", "", ""), vec!["global_model", "at least one"]),
        (map("global_model: {id: server}\n", "", ""), vec!["global_model"]),
        (map("", ", parts: no", ""), vec!["devices[3].parts", "`true` or `false`"]),
        ("devices:\n  - {id: a, class: cpu, parts: false}\n".to_string(), vec!["every device says `parts: false`"]),
    ] {
        let e = DeviceMap::parse(&yaml).unwrap_err();
        assert!(e.code.as_str() == "E_BAD_INPUT" && words.iter().all(|w| e.message.contains(w)), "{words:?}: {}", e.message);
    }
}

/// A device without a part still passes messages on: here the two halves meet over the PC only.
#[test]
fn a_device_without_a_part_gets_none_and_passes_messages_on() {
    let dir = scratch("relay");
    let yaml = "networks:\n  - {id: left, kind: wired, devices: [a, pc]}\n  - {id: right, kind: wired, devices: [b, pc]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: pc, class: cpu, parts: false}\n";
    for parts in ["all", "auto"] {
        let out = split(&dir, HEAT, yaml, &["--set", &format!("parts={parts}")]).unwrap();
        let p = plan(&out);
        assert!(!on(&p).contains(&"pc"), "{:?}", on(&p));
        if parts == "all" {
            assert_eq!(on(&p), ["a", "b"]);
            assert_eq!(p.interfaces[0].networks.len(), 2, "over the PC");
            assert!(p.decisions.iter().any(|d| d.text == "Devices pc get no part: the device map says `parts: false` for them."));
        }
        ok(&["verify", s(&out)]);
        assert!(ok(&["run", s(&out), "--verify-single"]).contains("bit"));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_solvers_global_component_goes_where_the_map_says() {
    let dir = scratch("poisson");
    // without a name it is beside a part, and never on a device that gets none
    let free = plan(&split(&dir, POISSON, &map("", ", parts: false", ", parts: false"), &[]).unwrap());
    assert!(on(&free) == ["b0", "b1", "b2"] && on(&free).contains(&free.global.as_ref().unwrap().device.as_str()));
    let out = split(&dir, POISSON, &demo(), &[]).unwrap();
    let p = plan(&out);
    let g = p.global.as_ref().unwrap();
    assert_eq!((on(&p), g.device.as_str()), (vec!["b0", "b1", "b2"], "server"));
    assert!(g.links.iter().all(|l| l.len() == 3 && l[1] == "pc" && l[2] == "server"), "{:?}", g.links);
    ok(&["verify", s(&out)]);
    ok(&["run", s(&out)]);
    // it may have a part as well
    let both = plan(&split(&dir, POISSON, &map("global_model: server\n", "", ""), &[]).unwrap());
    assert!(both.global.unwrap().device == "server" && both.parts.len() == 5);
    // one that is too small is named, and no other is taken in its place
    let e = split(&dir, POISSON, &map("global_model: server\n", "", ", parts: false, memory_bytes: 8"), &[]).unwrap_err();
    assert!(e.contains("E_INFEASIBLE_MEMORY") && e.contains("`server`") && e.contains("global_model"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A graph that has a global unit of its own.
fn graph_split(yaml: &str) -> Result<Partitioned, SplitError> {
    let rate = Rational::from_int(10);
    let mut units: Vec<Unit> = (0..3).map(|u| Unit::new(u, 0, 1000, 100, rate)).collect();
    units.push(Unit::new(3, 1, 1000, 500, rate));
    let couplings = (0..3u64).flat_map(|u| [(u, 3), (3, u)]).map(|(a, b)| Coupling::new(a, b, Rational::ONE, Timescale::Seconds(rate), Kind::Info, 8)).collect();
    let mut global = Field::new(1, Reach::Global);
    global.role = FieldRole::Global;
    let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 }), global], units, couplings).unwrap();
    partition_graph(&graph, &DeviceMapInput::from_yaml(yaml)?, &Settings { mode: Mode::Realtime, ..Settings::default() }, &Provenance::direct(), &PlanOptions::default())
}

#[test]
fn the_global_units_of_a_graph_go_where_the_map_says() {
    let p = graph_split(&demo()).unwrap().plan;
    assert_eq!((on(&p), p.global.as_ref().unwrap().device.as_str()), (vec!["b0", "b1", "b2"], "server"));
    let p = graph_split(&map("global_model: b1\n", ", parts: false", ", parts: false")).unwrap().plan;
    assert_eq!(p.global.unwrap().device, "b1");
    let e = graph_split(&map("global_model: server\n", "", ", parts: false, memory_bytes: 100")).unwrap_err();
    assert!(e.code.as_str() == "E_INFEASIBLE_MEMORY" && e.message.contains("`server`"), "{}", e.message);
}

#[test]
fn a_named_device_that_a_part_cannot_reach_is_refused() {
    let dir = scratch("unreachable");
    let yaml = demo().replace("devices: [pc, server]", "devices: [pc]");
    let trained = [&CONVERT[..], &["--direct-conversion", "forbid", "--max-steps", "100000000"]].concat();
    for (problem, more) in [(POISSON, &[][..]), (HEAT, &CONVERT[..]), (HEAT, &trained[..])] {
        // (also before a training that would take days)
        let e = split(&dir, problem, &yaml, more).unwrap_err();
        assert!(e.contains("E_BAD_INPUT") && e.contains("global_model") && e.contains("no network leads to it from `b0`"), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_converted_model_has_its_global_model_on_the_named_device() {
    let dir = scratch("converted");
    let out = split(&dir, HEAT, &demo(), &CONVERT).unwrap();
    let p = plan(&out);
    assert_eq!((on(&p), p.global.as_ref().unwrap().device.as_str(), p.kind.as_str()), (vec!["b0", "b1", "b2"], "server", "structure_native"));
    ok(&["verify", s(&out)]);
    assert!(ok(&["run", s(&out), "--verify-single"]).contains("yes"));
    // a plan that puts the global model or a part elsewhere is not the map's
    let written = std::fs::read_to_string(out.join("plan.json")).unwrap();
    for (from, to) in [("\"device\":\"server\"", "\"device\":\"pc\""), ("\"device\":\"b0\"", "\"device\":\"pc\"")] {
        assert!(written.contains(from));
        std::fs::write(out.join("plan.json"), written.replace(from, to)).unwrap();
        let o = dyne(&["verify", s(&out)]);
        assert!(!o.status.success() && text(&o.stderr).contains("E_PLAN_INVALID"), "{to}");
    }
    // the named device has to compute in the model's format
    let e = split(&dir, HEAT, &map("global_model: server\n", "", ", parts: false, numeric: f32").replace("flops: 1000000000", "numeric: f64, flops: 1000000000").replace("flops: 2000000000", "numeric: f64, flops: 2000000000"), &CONVERT).unwrap_err();
    assert!(e.contains("global_model") && e.contains("f32"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The device of the global model is lost while a converted model runs, and comes back: the next one of the list has it in
/// between, or, if there is none, the small models go on without it.
#[test]
fn the_next_of_the_list_takes_over_or_the_small_models_go_on_alone() {
    let dir = scratch("lost");
    for (named, next) in [("[server, pc]", Some("pc")), ("server", None)] {
        let out = split(&dir, HEAT, &map(&format!("global_model: {named}\n"), ", parts: false", ", parts: false"), &CONVERT).unwrap();
        let (file, stats) = (dir.join("runtime.yaml"), dir.join("stats.json"));
        std::fs::write(&file, "clock: mock\nstep_s: 0.05\nevents:\n  - {step: 10, stop_device: server}\n  - {step: 25, start_device: server}\n").unwrap();
        let o = dyne(&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats), "--verify-single"]);
        let (said, warned, stats) = (text(&o.stdout), text(&o.stderr), std::fs::read_to_string(&stats).unwrap());
        assert!(o.status.success() && said.contains("every step, bit for bit: yes"), "{said} {warned}");
        assert_eq!(warned.contains("W_DEGRADED") && stats.contains("\"reason\":\"no_global\""), next.is_none(), "{named}: {warned} {stats}");
        // no part moves, and after the return it is on the first device again
        let switches = stats.split("\"switches\":[").nth(1).unwrap();
        assert!(switches.matches("\"moved_units\":0").count() == 2 && switches.find("device_lost") < switches.find("device_returned"), "{stats}");
        let after: Vec<String> = stats.split("\"plan\":\"").skip(1).map(|p| PartitionPlan::from_json(&std::fs::read_to_string(out.join(p.split('"').next().unwrap())).unwrap()).unwrap().global.unwrap().device).collect();
        assert_eq!(after, [next.unwrap_or("server"), "server"]);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The same for a problem that is solved by iteration: without its global component it goes on more slowly, and ends within
/// the plan's tolerance.
#[test]
fn a_solve_goes_on_without_its_global_component() {
    let dir = scratch("solve");
    for (named, until) in [("[server, pc]", 17), ("server", 26)] {
        let out = split(&dir, POISSON, &map(&format!("global_model: {named}\n"), ", parts: false", ", parts: false"), &[]).unwrap();
        ok(&["verify", s(&out)]);
        let (file, stats) = (dir.join("runtime.yaml"), dir.join("stats.json"));
        std::fs::write(&file, "clock: mock\nstep_s: 0.05\nevents:\n  - {step: 10, stop_device: server}\n  - {step: 25, start_device: server}\n").unwrap();
        let said = ok(&["run", s(&out), "--runtime", s(&file), "--stats", s(&stats)]);
        assert!(said.contains("residual within the plan's tolerance: yes"), "{said}");
        let stats = std::fs::read_to_string(&stats).unwrap();
        assert!(stats.contains(&format!("\"from_step\":11,\"until_step\":{until},\"reason\":\"no_global\"")), "{stats}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
