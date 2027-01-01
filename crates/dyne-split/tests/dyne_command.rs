//! The one command `dyne` (issue #561, requirements REQ-IN-1 and REQ-IN-2): every subcommand through the binary,
//! and the same bytes from the library functions.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

#[path = "common/dense_files.rs"]
#[allow(dead_code)]
mod dense_files;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use dyne_split::commands::{self, Input, PartitionSettings, RunSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::ErrorCode;

const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");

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
  - {id: cable, kind: wired, devices: [big, mid, small]}
devices:
  - {id: big, class: cpu}
  - {id: mid, class: cpu, flops: 4000000000}
  - {id: small, class: mcu, flops: 2000000000}
";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-command-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs `dyne` with these arguments. The tests here are not about the plans for the loss of a device, which
/// `dyne partition` makes without being asked and which take one more split per device, so they turn them off.
fn dyne(args: &[&str]) -> Output {
    let asked = ["--fallback-plans", "--recovery", "--replicas", "--checkpoint-interval", "--global-replica", "--allow-no-fallback"];
    let never: &[&str] = if args.first() == Some(&"partition") && !args.iter().any(|a| asked.contains(a)) { &["--fallback-plans", "never"] } else { &[] };
    Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).args(never).output().unwrap()
}

/// Runs `dyne` with these arguments and no others.
fn as_typed(args: &[&str]) -> Output {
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

/// The command fails with exit status 1 and one line of JSON of the given code.
fn fails(args: &[&str], code: &str) -> String {
    let o = dyne(args);
    assert_eq!(o.status.code(), Some(1), "dyne {args:?}");
    assert!(o.stdout.is_empty(), "{}", text(&o.stdout));
    let err = text(&o.stderr);
    assert_eq!(err.trim_end().lines().count(), 1, "{err}");
    assert!(err.starts_with(&format!("{{\"code\":\"{code}\",\"message\":\"")) && err.trim_end().ends_with("}}"), "dyne {args:?}: {err}");
    err
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap()
}

#[test]
fn a_problem_goes_from_file_to_plan_to_a_checked_run() {
    let dir = scratch("problem");
    let (heat, map, out) = (dir.join("heat.toml"), dir.join("device.yaml"), dir.join("out"));
    std::fs::write(&heat, HEAT).unwrap();
    std::fs::write(&map, MAP).unwrap();

    // (as it is typed, with the plans for the loss of a device)
    let o = as_typed(&["partition", s(&heat), "--devices", s(&map), "-o", s(&out)]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let printed = text(&o.stdout);
    assert!(printed.contains("3 parts") && printed.contains("part 0 on "), "{printed}");
    let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    assert_eq!(names, ["device.yaml", "fallback", "graph.dcg", "healing.yaml", "parts", "plan.json", "problem.toml", "resource.yaml"]);
    assert_eq!(read(&out.join("device.yaml")), MAP);
    assert_eq!(read(&out.join("problem.toml")), HEAT);

    // the library gives the same split as the command, with the plans for the loss of a device
    let input = Input::read(&heat).unwrap();
    let devices = DeviceMapInput::from_yaml(MAP).unwrap();
    let part = commands::partition(&input, &devices, &PartitionSettings::default()).unwrap();
    assert_eq!(part.plan.to_json(), read(&out.join("plan.json")));
    assert_eq!(part.resource_yaml, read(&out.join("resource.yaml")));
    let again = dir.join("again");
    commands::write_output(&again, &input, &devices, &part).unwrap();
    assert_eq!(read(&again.join("plan.json")), read(&out.join("plan.json")));
    for name in ["graph.dcg", "resource.yaml", "parts/part-0000.json"] {
        assert_eq!(read(&again.join(name)), read(&out.join(name)), "{name}");
    }
    // and `analyze` writes the graph the plan was made from
    let graph = dir.join("graph.dcg");
    ok(&["analyze", s(&heat), "-o", s(&graph)]);
    assert_eq!(read(&graph), read(&out.join("graph.dcg")));

    assert!(ok(&["verify", s(&out)]).contains("3 parts"));
    let ran = ok(&["run", s(&out), "--verify-single"]);
    assert!(ran.contains("ran 40 steps") && ran.trim_end().ends_with("equal to one device bit for bit: yes"), "{ran}");
    // the library's run: the same lines, and the values behind the hash
    let report = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
    assert_eq!(report.text, ran);
    assert_eq!((report.steps, report.values.len(), report.equal_to_single), (40, 18 * 12, Some(true)));
    // every interface exchanged once per step, both ways, as the plan's settings say
    assert!(!report.measured.is_empty() && report.measured.iter().all(|m| m.4 == 40));
    // fewer steps on request; without --verify-single nothing is compared
    let short = ok(&["run", s(&out), "--steps", "7"]);
    assert!(short.contains("ran 7 steps") && !short.contains("one device"), "{short}");

    // a plan that no longer fits its graph is refused by verify and by run
    let plan = read(&out.join("plan.json"));
    std::fs::write(out.join("plan.json"), plan.replacen("\"halo_width\":1", "\"halo_width\":0", 1)).unwrap();
    assert!(fails(&["verify", s(&out)], "E_PLAN_INVALID").contains("halo_width"));
    fails(&["run", s(&out)], "E_PLAN_INVALID");
    // so is a description that is not the file the plan names
    std::fs::write(out.join("plan.json"), &plan).unwrap();
    ok(&["verify", s(&out)]);
    std::fs::write(out.join("parts").join("part-0001.json"), "{}").unwrap();
    assert!(fails(&["verify", s(&out)], "E_PLAN_INVALID").contains("parts[1].artifact_sha256"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_network_a_graph_and_a_poisson_problem() {
    let dir = scratch("inputs");
    // a network: one inference, equal to one device and to the library that trained it
    let net = dir.join("net");
    ok(&["partition", MODEL, "--nodes", "3", "-o", s(&net)]);
    assert!(net.join("model.dynm").exists());
    // the shorthand's generated device map is written, and it is what --devices 3 gives too
    assert_eq!(read(&net.join("device.yaml")), DeviceMapInput::from_nodes(3).unwrap().yaml);
    let net2 = dir.join("net2");
    ok(&["partition", MODEL, "--devices", "3", "-o", s(&net2)]);
    assert_eq!(read(&net2.join("plan.json")), read(&net.join("plan.json")));
    let ran = ok(&["run", s(&net), "--verify-single"]);
    assert!(ran.contains("one inference (3 steps)") && ran.trim_end().ends_with("bit for bit: yes"), "{ran}");
    assert_ne!(ok(&["run", s(&net), "--input-seed", "2"]), ok(&["run", s(&net)]));
    fails(&["run", s(&net), "--steps", "5"], "E_BAD_INPUT");

    // a coupling graph given directly: the plan alone, verified, not runnable
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let (graph, from_graph) = (dir.join("g.dcg"), dir.join("from-graph"));
    ok(&["analyze", s(&heat), "-o", s(&graph)]);
    ok(&["partition", s(&graph), "--devices", "2", "--fallback-plans", "always", "-o", s(&from_graph)]);
    assert!(!from_graph.join("parts").exists() && !from_graph.join("problem.toml").exists());
    assert!(read(&from_graph.join("plan.json")).contains("\"status\":\"not_applicable\""));
    // the graph's file as the option of that name gives the same plan; the option takes nothing else, and one input
    let by_option = dir.join("by-option");
    ok(&["partition", "--from-graph", s(&graph), "--devices", "2", "--fallback-plans", "always", "-o", s(&by_option)]);
    assert_eq!(read(&by_option.join("plan.json")), read(&from_graph.join("plan.json")));
    fails(&["partition", "--from-graph", s(&graph), "-o", s(&by_option)], "E_NO_DEVICE_MAP");
    fails(&["partition", "--from-graph", s(&heat), "--devices", "2", "-o", s(&dir.join("none"))], "E_BAD_INPUT");
    fails(&["partition", s(&heat), "--from-graph", s(&graph), "--devices", "2", "-o", s(&dir.join("none"))], "E_BAD_INPUT");
    ok(&["verify", s(&from_graph)]);
    assert!(fails(&["run", s(&from_graph)], "E_MODE_UNSUPPORTED").contains("no arithmetic"));
    // the command and the library's call for a graph given directly write the same plan, byte for byte
    let direct = commands::partition(&Input::Graph { graph: dyne_split::dcg::read_file(&graph).unwrap() }, &DeviceMapInput::from_nodes(2).unwrap(), &PartitionSettings { fallback_plans: Some(true), ..PartitionSettings::default() }).unwrap();
    assert_eq!(read(&from_graph.join("plan.json")), direct.plan.to_json());
    // a plan of a version this code does not read is refused as such
    let versioned = read(&from_graph.join("plan.json")).replacen("\"version\":1", "\"version\":99", 1);
    std::fs::write(from_graph.join("plan.json"), versioned).unwrap();
    fails(&["verify", s(&from_graph)], "E_PLAN_VERSION");
    // and `dyne run` on a rewritten plan of another version stops with the same error, before anything runs
    let rewritten = read(&net.join("plan.json")).replacen("\"version\":1", "\"version\":2", 1);
    std::fs::write(net.join("plan.json"), rewritten).unwrap();
    assert!(fails(&["run", s(&net)], "E_PLAN_VERSION").contains("\"version\":2"));

    // the Poisson equation: a global component, solved by iteration
    let poisson = dir.join("poisson.toml");
    std::fs::write(&poisson, "[problem]\nkind = \"poisson\"\ngrid = [10, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    let solved = dir.join("poisson");
    assert!(ok(&["partition", s(&poisson), "--devices", "4", "-o", s(&solved)]).contains("global component: yes"));
    let ran = ok(&["run", s(&solved), "--verify-single"]);
    assert!(ran.contains("with the global component") && ran.contains("residual within the plan's tolerance: yes"), "{ran}");
    // it is one solve, of a problem whose file states it: other steps and a seed would change nothing
    assert_eq!(ok(&["run", s(&solved), "--steps", "1", "--verify-single"]), ran);
    fails(&["run", s(&solved), "--steps", "5"], "E_BAD_INPUT");
    for option in ["--input-seed", "--rate", "--target-seed"] {
        fails(&["run", s(&solved), option, "3"], "E_BAD_INPUT");
    }
    fails(&["run", s(&solved), "--input-range", "x:0:1"], "E_BAD_INPUT");
    // on one device there is no global component, and the solve is the one-device iteration to the bit
    let alone = dir.join("alone");
    assert!(ok(&["partition", s(&poisson), "--devices", "1", "-o", s(&alone)]).contains("global component: none"));
    assert!(ok(&["run", s(&alone), "--verify-single"]).trim_end().ends_with("equal to one device bit for bit: yes"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn failures_are_structured_and_leave_nothing() {
    let dir = scratch("failures");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let out = dir.join("out");
    // no device map: nothing is split, whatever else is given
    fails(&["partition", s(&heat), "-o", s(&out)], "E_NO_DEVICE_MAP");
    fails(&["resource", "-o", s(&out)], "E_NO_DEVICE_MAP");
    // a conversion that goes on from its own output is not stable for sure when messages are late: where nothing shows that it is, as for
    // a wave, that has to be allowed
    let wave = dir.join("wave.toml");
    std::fs::write(&wave, HEAT.replace("\"heat\"", "\"wave\"").replace("alpha = 0.5", "c = 10")).unwrap();
    assert!(fails(&["partition", s(&wave), "--devices", "2", "--mode", "realtime", "--ai-mode", "structure-native", "-o", s(&out)], "E_STABILITY_UNVERIFIED").contains("--allow-unverified"));
    std::fs::remove_file(&wave).unwrap();
    // a record that is not there
    fails(&["replay", "record.bin"], "E_BAD_INPUT");
    // wrong command lines and inputs
    for args in [
        vec![],
        vec!["frobnicate"],
        vec!["partition", s(&heat), "--devices", "2"],
        vec!["partition", s(&heat), "--devices", "2", "--mode", "fast", "-o", s(&out)],
        vec!["partition", s(&heat), "--devices", "2", "--nodes", "2", "-o", s(&out)],
        vec!["partition", s(&heat), "--nodes", "two", "-o", s(&out)],
        vec!["partition", s(&heat), "--devices", "2", "--colour", "red", "-o", s(&out)],
        vec!["partition", "notes.txt", "--devices", "2", "-o", s(&out)],
        vec!["partition", s(&dir.join("missing.toml")), "--devices", "2", "-o", s(&out)],
        vec!["analyze", s(&heat)],
        vec!["verify", s(&heat), "--steps", "3"],
        vec!["run", s(&dir.join("nowhere"))],
        vec!["run"],
    ] {
        fails(&args, "E_BAD_INPUT");
    }
    assert!(!out.exists());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    // the library returns the same errors as values
    assert_eq!(commands::main(&["partition".to_string(), s(&heat).to_string(), "-o".to_string(), s(&out).to_string()]).unwrap_err().code, ErrorCode::NoDeviceMap);
    assert_eq!(commands::main(&["--help".to_string()]).unwrap(), commands::help_text());
    // the resource command is the library's converter
    let (map, res) = (dir.join("device.yaml"), dir.join("resource.yaml"));
    std::fs::write(&map, MAP).unwrap();
    assert!(ok(&["resource", s(&map), "-o", s(&res)]).contains("3 devices, 1 networks"));
    assert_eq!(read(&res), dyne_split::resource::device_yaml_to_resource_yaml(MAP).unwrap());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn warnings_the_flux_form_and_a_flow_that_reverses() {
    let dir = scratch("stage1");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    // the plan states the form the run exchanges in: heat runs in the flux form
    let out = dir.join("heat");
    let o = dyne(&["partition", s(&heat), "--devices", "2", "-o", s(&out)]);
    assert!(o.status.success() && o.stderr.is_empty(), "{}", text(&o.stderr));
    assert!(read(&out.join("plan.json")).contains("\"form\":\"flux\""));
    // what the run measured on every interface and direction is what the plan says
    let plan = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap();
    let report = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
    assert_eq!(report.equal_to_single, Some(true));
    for (interface, from, _, bytes, exchanges) in &report.measured {
        let i = &plan.interfaces[*interface];
        let planned = if *from == i.a { i.exchange.bytes_a_to_b } else { i.exchange.bytes_b_to_a };
        assert_eq!((*bytes, *exchanges), (planned, 40), "interface {interface} from part {from}");
    }

    // a device too small for its share: the split is still made, and the warning is on standard error as JSON
    let small = dir.join("small.yaml");
    std::fs::write(&small, "networks:\n  - {id: c, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu, memory_bytes: 600}\n").unwrap();
    let warned = dir.join("warned");
    let o = as_typed(&["partition", s(&heat), "--devices", s(&small), "-o", s(&warned)]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let err = text(&o.stderr);
    // (and b cannot hold everything when a is lost)
    assert!(err.trim_end().lines().count() == 2 && err.contains("{\"code\":\"W_NO_FALLBACK\"") && err.contains("\"devices\":\"a\""), "{err}");
    assert!(err.starts_with("{\"code\":\"W_IMBALANCE\",\"message\":\"") && err.contains("\"balance_tolerance\":\"1/10\""), "{err}");
    let plan = dyne_split::plan::PartitionPlan::from_json(&read(&warned.join("plan.json"))).unwrap();
    assert_eq!(commands::plan_warnings(&plan).len(), 2);
    assert!(read(&warned.join("plan.json")).contains("W_IMBALANCE"));

    // upwind advection whose flow reverses half way: every step equals one device
    let flow = dir.join("flow.toml");
    std::fs::write(&flow, "[problem]\nkind = \"advection_upwind\"\ngrid = [24, 6]\nspacing = 0.05\ndt = 0.001\nsteps = 30\n\n[flow]\nvelocity = [10, 0]\nvelocity_schedule = [[15, -10, 0]]\n\n[boundary]\nkind = \"periodic\"\n").unwrap();
    let advected = dir.join("flow");
    ok(&["partition", s(&flow), "--devices", "3", "-o", s(&advected)]);
    let ran = ok(&["run", s(&advected), "--verify-single"]);
    // an interface that carried values one way (down the flow) switches at the step the flow reverses; a cut along
    // the flow has no exchange to switch
    let one_way = read(&advected.join("plan.json")).matches("\"direction\":\"a_to_b\"").count() + read(&advected.join("plan.json")).matches("\"direction\":\"b_to_a\"").count();
    assert_eq!(ran.matches("step 15: parts").count(), one_way, "{ran}");
    assert!(ran.trim_end().ends_with("equal to one device bit for bit: yes"), "{ran}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_room_in_blocks_of_cells_gives_the_digest_of_the_planned_run() {
    let dir = scratch("room");
    let room = dir.join("room.toml");
    std::fs::write(&room, "[problem]\nkind = \"lbm\"\ngrid = [12, 10, 6]\nspacing = 0.05\ndt = 0.001\nsteps = 5\n\n[coefficients]\ntau = 0.8\n").unwrap();
    let printed = ok(&["run", s(&room), "--parts", "2x2x1", "--verify-single"]);
    // the edge of a block is halved from 16 cells until every device has eight to choose from
    assert!(printed.contains("split by the matcher: 90 blocks of at most 2x2x2 cells over 4 devices"), "{printed}");
    assert!(printed.contains("node0 to node3"), "{printed}");
    assert!(printed.trim_end().ends_with("equal to one device bit for bit: yes"), "{printed}");
    let report = commands::run_tiled_lbm(&room, [2, 2, 1], None, false).unwrap();
    assert!(printed.contains(&format!("sha256 of the final populations {}", report.sha256)));
    assert_eq!(report.device_yaml, DeviceMapInput::from_nodes(4).unwrap().yaml);
    // more devices, and the same problem planned cell by cell and run from its plan: the same final state
    assert_eq!(commands::run_tiled_lbm(&room, [1, 2, 3], None, false).unwrap().sha256, report.sha256);
    let out = dir.join("planned");
    ok(&["partition", s(&room), "--devices", "4", "-o", s(&out)]);
    let planned = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
    assert_eq!((planned.values_sha256, planned.equal_to_single), (report.sha256.clone(), Some(true)));
    // what is not an lbm room, or not a tiling
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    fails(&["run", s(&heat), "--parts", "2x2x1"], "E_BAD_INPUT");
    fails(&["run", s(&room), "--parts", "2x2"], "E_BAD_INPUT");
    fails(&["run", s(&room), "--parts", "2x0x1"], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The three levels (a GPU's work on smaller GPUs, on CPUs; a CPU's work on microcontrollers) are one command with
/// another device map: `crates/dyne-split/examples/levels/`.
#[test]
fn the_three_levels_are_the_same_command_with_another_device_map() {
    let levels = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("levels");
    let model = levels.join("heat.toml");
    let dir = scratch("levels");
    let mut final_values = Vec::new();
    for (map, class, parts) in [("one-gpu", "gpu", 1), ("level-1-small-gpus", "gpu", 3), ("level-2-cpus", "cpu", 4), ("level-3-mcus", "mcu", 8)] {
        let (devices, out) = (levels.join(format!("{map}.yaml")), dir.join(map));
        let printed = ok(&["partition", s(&model), "--devices", s(&devices), "-o", s(&out)]);
        assert!(printed.contains(&format!("{parts} parts")), "{map}: {printed}");
        // every device of the map holds a part, within 90 % of its memory
        let plan = dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap();
        let resource = dyne_split::resource::Resource::parse(&read(&out.join("resource.yaml"))).unwrap();
        assert_eq!(plan.parts.len(), resource.devices.len());
        for part in &plan.parts {
            let device = resource.devices.iter().find(|d| d.id == part.device).unwrap();
            assert_eq!(device.class.name(), class);
            assert!(part.memory_bytes * 10 <= device.memory_bytes * 9, "{map}: part {} needs {} of {}", part.id, part.memory_bytes, device.memory_bytes);
        }
        assert_eq!(plan.parts.iter().filter(|p| p.module.is_some()).count(), if class == "mcu" { parts } else { 0 }, "{map}");
        // except on the one large device, no device could hold the model alone
        if parts > 1 {
            let whole: u64 = plan.parts.iter().map(|p| p.units.iter().map(|(a, b)| b - a + 1).sum::<u64>()).sum::<u64>() * 8;
            // (a microcontroller's part is a module, which holds at most 2048 units)
            let most = |d: &dyne_split::resource::ResourceDevice| if class == "mcu" { 2048 * 8 } else { d.memory_bytes * 9 / 10 };
            assert!(resource.devices.iter().all(|d| whole > most(d)), "{map}");
        }
        let report = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
        assert_eq!(report.equal_to_single, Some(true), "{map}");
        final_values.push(report.values_sha256);
    }
    // the same model gives the same result on every level
    assert!(final_values.windows(2).all(|w| w[0] == w[1]), "{final_values:?}");
    // what cannot be done says which limit stops it, and writes nothing
    let out = dir.join("too-few");
    let err = fails(&["partition", s(&model), "--devices", s(&levels.join("too-few-mcus.yaml")), "-o", s(&out)], "E_INFEASIBLE_MEMORY");
    assert!(err.contains("\"required_bytes\":") && err.contains("\"available_bytes\":"), "{err}");
    assert!(!out.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_settings_and_flags_of_partition() {
    let dir = scratch("settings");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let map = dir.join("device.yaml");
    std::fs::write(&map, MAP).unwrap();
    let plan_with = |name: &str, extra: &[&str]| {
        let out = dir.join(name);
        let mut args = vec!["partition", s(&heat), "--devices", s(&map), "-o", s(&out)];
        args.extend_from_slice(extra);
        ok(&args);
        read(&out.join("plan.json"))
    };
    let plain = plan_with("plain", &[]);
    // what states the default changes nothing, byte for byte
    for (k, extra) in [
        &["--task", "infer"][..],
        &["--set", "parts=all"],
        &["--set", "balance_tolerance=0.1"],
        &["--set", "balance_tolerance=1/10", "--set", "energy_weight=0"],
        &["--set", "sharing=wired=pair,wireless=shared"],
        &["--allow-unverified"],
        &["--allow-suspended"],
        // a problem has no operators to hand over, so either promise is kept
        &["--fallback", "auto"],
        &["--fallback", "forbid"],
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(plan_with(&format!("same-{k}"), extra), plain, "{extra:?}");
    }
    // a setting that differs is a different configuration in the plan
    let config = |plan: &str| plan.split("\"config_sha256\":\"").nth(1).unwrap()[..64].to_string();
    let auto = plan_with("auto", &["--set", "parts=auto"]);
    let loose = plan_with("loose", &["--set", "balance_tolerance=0.5"]);
    assert_ne!(config(&auto), config(&plain));
    assert_ne!(config(&loose), config(&plain));
    assert_ne!(config(&loose), config(&auto));
    ok(&["verify", s(&dir.join("auto"))]);
    ok(&["verify", s(&dir.join("loose"))]);

    let out = dir.join("refused");
    let partition = |extra: &[&'static str]| {
        let mut args = vec!["partition".to_string(), s(&heat).to_string(), "--devices".to_string(), s(&map).to_string(), "-o".to_string(), s(&out).to_string()];
        args.extend(extra.iter().map(|x| x.to_string()));
        args
    };
    let refused = |extra: &[&'static str], code: &str| {
        let args = partition(extra);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let err = fails(&args, code);
        assert!(!out.exists(), "{extra:?}");
        err
    };
    // values that are not the setting's, names that are no setting, repeats
    for extra in [
        &["--set", "parts=some"][..],
        &["--set", "balance_tolerance=wide"],
        &["--set", "colour=red"],
        &["--set", "parts"],
        &["--set", "parts=all", "--set", "parts=auto"],
        &["--set", "deadline_s=0"],
        &["--set", "power_budget_w=-1"],
        &["--set", "sharing=wired=sometimes"],
        &["--fallback", "maybe"],
        &["--task", "learn"],
        &["--train-guarantee", "deterministic"],
        &["--task", "train", "--train-guarantee", "roughly"],
        // what this input does not use is refused, not ignored
        &["--input-shape", "1,3,8,8"],
        &["--batch", "4"],
        &["--batch", "1"],
        &["--optimizer", "adam"],
        &["--input-shape", "1,x"],
        &["--input-shape", "1,0,8"],
    ] {
        refused(extra, "E_BAD_INPUT");
    }
    // read and checked, and not implemented: said so, never ignored
    for (extra, named) in [
        (&["--set", "deadline_s=0.01"][..], "deadline_s"),
        // (the settings `sharing`, `power_budget_w` and `energy_weight` are used by the matcher now)
        // training is split for a network; a physics problem has no training step
        (&["--task", "train"], "train"),
        (&["--task", "train", "--train-guarantee", "deterministic"], "train"),
    ] {
        assert!(refused(extra, "E_MODE_UNSUPPORTED").contains(named), "{extra:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn boards_with_a_fixed_point_format_run_within_a_stated_bound() {
    let dir = scratch("fixed");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, "[problem]\nkind = \"heat\"\ngrid = [48]\nspacing = 0.1\ndt = 0.0025\nsteps = 300\n\n[coefficients]\nalpha = 1.0\n").unwrap();
    let map = dir.join("device.yaml");
    std::fs::write(
        &map,
        "version: 1\nnetworks:\n  - {id: radio, kind: wireless, devices: [m0, m1, m2]}\ndevices:\n  - {id: m0, class: mcu, numeric: q15.16}\n  - {id: m1, class: mcu}\n  - {id: m2, class: mcu, numeric: q7.24}\n",
    )
    .unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&heat), "--devices", s(&map), "-o", s(&out)]);
    // the plan says what each part is generated for, and the bound of the fixed-point run with its assumptions
    let plan = read(&out.join("plan.json"));
    for target in ["{\"class\":\"mcu\",\"numeric\":\"q15.16\"}", "{\"class\":\"mcu\",\"numeric\":\"f64\"}", "{\"class\":\"mcu\",\"numeric\":\"q7.24\"}"] {
        assert_eq!(plan.matches(&format!("\"target\":{target}")).count(), 1, "{target}");
    }
    assert!(plan.contains("\"fixed_point\":{\"format\":\"q15.16\",\"steps\":300,\"operations\":3,\"bound\":\""), "{plan}");
    // with it a guide value under a name of its own
    assert!(plan.contains("\",\"bound_guide\":\"") && plan.contains("\",\"magnitude\":\"1/1\""), "{plan}");
    let report = ok(&["run", s(&out), "--verify-single"]);
    assert!(report.contains("number formats: part 0 on m0: q15.16; part 1 on m1: f64; part 2 on m2: q7.24\n"), "{report}");
    assert!(report.contains("equal to the same number formats on one device bit for bit: yes\n"), "{report}");
    assert!(report.trim_end().ends_with("within the bound of the fixed-point conversion: yes"), "{report}");
    // the numbers the report states: the measured difference is not zero and is within the bound
    let number_after = |label: &str| -> f64 {
        let rest = &report[report.find(label).unwrap_or_else(|| panic!("{label}: {report}")) + label.len()..];
        rest.split(|c: char| c == ' ' || c == ';' || c == '\n').next().unwrap().parse().unwrap()
    };
    let bound = number_after("after 300 steps: ");
    let largest = number_after("in 64-bit floating point: ");
    assert!(largest > 0.0 && largest <= bound && bound < 0.02, "{report}");
    // the same bytes every time, and without the comparison the same final values
    assert_eq!(ok(&["run", s(&out), "--verify-single"]), report);
    let sha = |text: &str| text.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    assert_eq!(sha(&ok(&["run", s(&out)])), sha(&report));
    // the same problem on boards that all compute in 64-bit floating point is the bit-exact run, with other values
    let floating = dir.join("floating");
    ok(&["partition", s(&heat), "--devices", "3", "-o", s(&floating)]);
    assert!(!read(&floating.join("plan.json")).contains("\"fixed_point\""));
    let plain = ok(&["run", s(&floating), "--verify-single"]);
    assert!(plain.trim_end().ends_with("equal to one device bit for bit: yes"), "{plain}");
    assert_ne!(sha(&plain), sha(&report));
    // an equation whose error has no bound is not run in fixed point
    let wave = dir.join("wave.toml");
    std::fs::write(&wave, "[problem]\nkind = \"wave\"\ngrid = [48]\nspacing = 0.1\ndt = 0.0025\nsteps = 300\n\n[coefficients]\nc = 1.0\n").unwrap();
    let out_wave = dir.join("out-wave");
    ok(&["partition", s(&wave), "--devices", s(&map), "-o", s(&out_wave)]);
    assert!(fails(&["run", s(&out_wave)], "E_MODE_UNSUPPORTED").contains("fixed-point"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_network_is_split_for_training_with_the_memory_training_needs() {
    let dir = scratch("train");
    let map = dir.join("device.yaml");
    // three boards with 96 KiB each: enough for inference of the 67-48-48-8 network, and for training with one
    // sample; a batch of many samples needs more than they have
    std::fs::write(&map, "version: 1\nnetworks:\n  - {id: cable, kind: wired, devices: [b0, b1, b2]}\ndevices:\n  - {id: b0, class: cpu, memory_bytes: 98304}\n  - {id: b1, class: cpu, memory_bytes: 98304}\n  - {id: b2, class: cpu, memory_bytes: 98304}\n").unwrap();
    let infer = dir.join("infer");
    let train = dir.join("train");
    ok(&["partition", MODEL, "--devices", s(&map), "-o", s(&infer)]);
    ok(&["partition", MODEL, "--devices", s(&map), "--task", "train", "--optimizer", "adam", "--train-guarantee", "bit_exact", "-o", s(&train)]);
    ok(&["verify", s(&train)]);
    // the graph that was split for training has the gradient going back on every coupling, and more memory per unit
    let (g_infer, g_train) = (read(&infer.join("graph.dcg")), read(&train.join("graph.dcg")));
    assert_ne!(g_infer, g_train);
    assert!(g_train.len() > g_infer.len());
    assert_ne!(read(&infer.join("plan.json")), read(&train.join("plan.json")));
    // the same command line gives the same bytes
    let again = dir.join("again");
    ok(&["partition", MODEL, "--devices", s(&map), "--task", "train", "--optimizer", "adam", "--train-guarantee", "bit_exact", "-o", s(&again)]);
    for name in ["plan.json", "graph.dcg", "resource.yaml"] {
        assert_eq!(read(&again.join(name)), read(&train.join(name)), "{name}");
    }
    // a batch too large for the boards' memory stops, and says what the training memory is made of
    let none = dir.join("none");
    let err = fails(&["partition", MODEL, "--devices", s(&map), "--task", "train", "--batch", "4096", "-o", s(&none)], "E_INFEASIBLE_MEMORY");
    assert!(err.contains("\"activations_bytes\":") && err.contains("\"batch\":4096"), "{err}");
    assert!(!none.exists());
    // wrong words
    for extra in [&["--optimizer", "newton"][..], &["--batch", "0"], &["--batch", "many"], &["--train-guarantee", "roughly"]] {
        let mut args = vec!["partition", MODEL, "--devices", s(&map), "--task", "train", "-o", s(&none)];
        args.extend_from_slice(extra);
        fails(&args, "E_BAD_INPUT");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_statistics_of_a_run_as_a_file() {
    let dir = scratch("stats");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&heat), "--devices", "3", "-o", s(&out)]);
    let stats = dir.join("stats.json");
    let printed = ok(&["run", s(&out), "--steps", "7", "--verify-single", "--stats", s(&stats)]);
    let json = read(&stats);
    assert!(json.starts_with("{\"equal_to_single\":true,\"interfaces\":[{\"bytes_per_exchange\":") && json.ends_with("\"}\n"), "{json}");
    assert!(json.contains(",\"steps\":7,\"traffic\":{\"networks\":["));
    // the file states what the command printed: the digest, and every interface's exchanges
    let sha = printed.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    assert!(json.contains(&format!("\"values_sha256\":\"{sha}\"")));
    assert_eq!(json.matches("\"exchanges\":").count(), printed.matches(" exchanges of ").count());
    // the values: 18 x 12 of them, the decimal form reads back to the stated bits, and the bits give the digest
    let list = |key: &str| -> Vec<String> {
        let rest = &json[json.find(&format!("\"{key}\":[")).unwrap() + key.len() + 4..];
        rest[..rest.find(']').unwrap()].split(',').map(|x| x.trim_matches('"').to_string()).collect()
    };
    let (values, bits) = (list("values"), list("values_bits"));
    assert_eq!((values.len(), bits.len()), (18 * 12, 18 * 12));
    for (v, b) in values.iter().zip(&bits) {
        assert_eq!(format!("{:016x}", v.parse::<f64>().unwrap().to_bits()), *b);
    }
    let mut bytes = Vec::new();
    for b in &bits {
        bytes.extend_from_slice(&u64::from_str_radix(b, 16).unwrap().to_le_bytes());
    }
    assert_eq!(dyne_split::sha256::sha256_hex(&bytes), sha);
    // the same run, the same bytes; without the comparison the file says so
    ok(&["run", s(&out), "--steps", "7", "--verify-single", "--stats", s(&dir.join("again.json"))]);
    assert_eq!(read(&dir.join("again.json")), json);
    ok(&["run", s(&out), "--steps", "7", "--stats", s(&dir.join("plain.json"))]);
    assert_eq!(read(&dir.join("plain.json")), json.replace("\"equal_to_single\":true", "\"equal_to_single\":null"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_coverage_list_has_one_line_form() {
    // the smallest ONNX file that names operators: a model (field 7: graph) of nodes (field 1) with an operator
    // type (field 4) each
    let node = |op: &str| {
        let mut n = vec![0x22, op.len() as u8];
        n.extend_from_slice(op.as_bytes());
        let mut wrapped = vec![0x0a, n.len() as u8];
        wrapped.extend(n);
        wrapped
    };
    let graph: Vec<u8> = ["Gemm", "Frobnicate", "Gemm", "Relu"].iter().flat_map(|op| node(op)).collect();
    let mut model = vec![0x3a, graph.len() as u8];
    model.extend(graph);
    let dir = scratch("coverage");
    let path = dir.join("model.onnx");
    std::fs::write(&path, &model).unwrap();
    let text = ok(&["onnx-coverage", s(&path)]);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 5, "{text}");
    // per operator, sorted by name: name, count, the word, and the two tasks
    // an operator of ONNX's own domain that Dyne does not have is one another runtime could be handed
    assert_eq!(lines[0], "Frobnicate\t1\tunsupported\tinference:no\ttraining:no\tfallback");
    assert_eq!(lines[1], "Gemm\t2\tsupported\tinference:yes\ttraining:yes\town_training");
    let relu: Vec<&str> = lines[2].split('\t').collect();
    assert_eq!(relu[..4], ["Relu", "1", "supported", "inference:yes"]);
    assert!(relu[4] == "training:yes" || relu[4] == "training:no");
    for line in &lines[..3] {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 6);
        assert!(["own_training", "own_inference", "decomposed", "fallback", "impossible"].contains(&cols[5]), "{line}");
        assert_eq!(cols[2] == "supported", cols[3] == "inference:yes");
    }
    // the shares: per task on a line of their own, and the last line as it has always been
    let trained = lines[..3].iter().filter(|l| l.contains("\ttraining:yes\t")).count();
    assert_eq!(lines[3], format!("supported for inference: 2 of 3 kinds; for training: {trained} of 3 kinds"));
    assert_eq!(lines[4], "supported kinds: 2/3");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `dyne partition` says at once what its plan does not have: a realtime run of the input, or modules for the parts
/// of a network on microcontrollers. (The refused run gives the same reason.)
#[test]
fn the_split_says_what_its_plan_does_not_have() {
    let dir = scratch("what-is-missing");
    let (advection, boards) = (dir.join("advection.toml"), dir.join("boards.yaml"));
    std::fs::write(&advection, "[problem]\nkind = \"advection_upwind\"\ngrid = [24, 6]\nspacing = 0.05\ndt = 0.001\nsteps = 3\n\n[flow]\nvelocity = [1, 0]\n").unwrap();
    std::fs::write(&boards, "networks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: mcu, memory_bytes: 4194304}\n  - {id: b, class: cpu}\n").unwrap();
    let anisotropic = dir.join("anisotropic.toml");
    std::fs::write(&anisotropic, "[problem]\nkind = \"anisotropic_diffusion\"\ngrid = [12, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[coefficients]\nalpha_x = 0.5\nalpha_y = 0.1\n").unwrap();
    let (no_run, tree) = ("note: `dyne run` cannot run this plan: the realtime run is for", dir.join("body.xml"));
    std::fs::write(&tree, "<mujoco><option timestep=\"0.002\"/><worldbody><body name=\"a\"><joint name=\"j0\" type=\"hinge\"/><geom size=\"0.1\"/><body name=\"b\"><joint name=\"j1\" type=\"hinge\"/><geom size=\"0.1\"/></body></body></worldbody></mujoco>").unwrap();
    for (k, (input, mode, noted)) in [(s(&anisotropic), "realtime", true), (s(&advection), "realtime", false), (s(&advection), "exact", false), (MODEL, "exact", false)].into_iter().enumerate() {
        let out = dir.join(format!("out{k}"));
        let printed = ok(&["partition", input, "--devices", "2", "--mode", mode, "--set", "latency_factor=1", "-o", s(&out)]);
        assert_eq!(printed.contains(no_run), noted, "{input} {mode}: {printed}");
        if noted {
            assert!(fails(&["run", s(&out)], "E_MODE_UNSUPPORTED").contains("the realtime run is for"));
        } else if mode == "realtime" {
            ok(&["run", s(&out)]);
        } else {
            ok(&["run", s(&out), "--verify-single"]);
        }
    }
    let printed = ok(&["partition", MODEL, "--devices", s(&boards), "-o", s(&dir.join("boards"))]);
    assert!(printed.contains("note: the parts on microcontrollers (a) are written as descriptions"), "{printed}");
    // a joint tree and a graph given directly have nothing to compute
    let graph = dir.join("tree.dcg");
    ok(&["analyze", s(&tree), "-o", s(&graph)]);
    for (input, said) in [(&tree, "note: `dyne run` cannot run this plan: a joint tree"), (&graph, "note: `dyne run` cannot compute this plan: a coupling graph")] {
        let out = dir.join("nothing");
        let printed = ok(&["partition", s(input), "--devices", "2", "-o", s(&out)]);
        assert!(printed.contains(said), "{printed}");
        fails(&["run", s(&out)], "E_MODE_UNSUPPORTED");
        std::fs::remove_dir_all(&out).unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_realtime_mode_goes_to_the_matcher() {
    let dir = scratch("realtime");
    // slow diffusion: a coupling's time scale (0.25 s) is long against the generated network's latency
    let slow = dir.join("slow.toml");
    std::fs::write(&slow, HEAT.replace("alpha = 0.5", "alpha = 0.01")).unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&slow), "--devices", "3", "--mode", "realtime", "-o", s(&out)]);
    let plan = read(&out.join("plan.json"));
    assert!(plan.contains("\"mode\":\"realtime\""), "{plan}");
    assert!(!plan.contains("\"mode\":\"exact\""));
    ok(&["verify", s(&out)]);
    // the option and the setting are the same thing, and the synchronous plan of the same input is another plan
    let by_setting = dir.join("by-setting");
    ok(&["partition", s(&slow), "--devices", "3", "--set", "mode=realtime", "-o", s(&by_setting)]);
    assert_eq!(read(&by_setting.join("plan.json")), plan);
    let exact = dir.join("exact");
    ok(&["partition", s(&slow), "--devices", "3", "-o", s(&exact)]);
    assert!(read(&exact.join("plan.json")).contains("\"mode\":\"exact\""));
    // a deadline is the realtime mode's setting: it changes the configuration there, and is refused in synchronous mode
    let config = |plan: &str| plan.split("\"config_sha256\":\"").nth(1).unwrap()[..64].to_string();
    let with_deadline = dir.join("deadline");
    ok(&["partition", s(&slow), "--devices", "3", "--mode", "realtime", "--set", "deadline_s=0.5", "-o", s(&with_deadline)]);
    assert_ne!(config(&read(&with_deadline.join("plan.json"))), config(&plan));
    let none = dir.join("none");
    assert!(fails(&["partition", s(&slow), "--devices", "3", "--set", "deadline_s=0.5", "-o", s(&none)], "E_MODE_UNSUPPORTED").contains("deadline_s"));
    // the matcher's own rules stop a split that cannot hold in real time: fast diffusion against the same network
    let fast = dir.join("fast.toml");
    std::fs::write(&fast, HEAT).unwrap();
    let err = fails(&["partition", s(&fast), "--devices", "3", "--mode", "realtime", "-o", s(&none)], "E_INFEASIBLE_LATENCY");
    assert!(err.contains("\"timescale_s\""), "{err}");
    assert!(!none.exists());
    // the run: messages arrive after the network's latency, and the final state is compared by a tolerance.
    // This problem changes too fast for it: one step late at every interface is outside the tolerance, and
    // the command says so
    let err = fails(&["run", s(&out), "--verify-single"], "E_MODE_UNSUPPORTED");
    assert!(err.contains("\"mode\":\"realtime\"") && err.contains("within the tolerance 1e-5: NO"), "{err}");
    let unchecked = ok(&["run", s(&out)]);
    assert!(unchecked.contains("within the tolerance 1e-5: NO"), "{unchecked}");
    // a problem that changes a thousand times more slowly stays within it
    let slower = dir.join("slower.toml");
    std::fs::write(&slower, HEAT.replace("alpha = 0.5", "alpha = 0.00001")).unwrap();
    let out_slower = dir.join("out-slower");
    ok(&["partition", s(&slower), "--devices", "3", "--mode", "realtime", "-o", s(&out_slower)]);
    let report = ok(&["run", s(&out_slower), "--verify-single"]);
    assert!(report.contains("mode realtime: "), "{report}");
    assert!(report.contains(" late, 0 lost, "), "{report}");
    assert!(report.trim_end().ends_with(": yes"), "{report}");
    let difference: f64 = report.split("from one device: ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    assert!(difference > 0.0 && difference <= 1e-5, "{report}");
    // late values make it another result than the synchronous plan's run, and the same one every time
    let sha = |text: &str| text.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    let exact_slower = dir.join("exact-slower");
    ok(&["partition", s(&slower), "--devices", "3", "-o", s(&exact_slower)]);
    assert_ne!(sha(&report), sha(&ok(&["run", s(&exact_slower)])));
    assert_eq!(ok(&["run", s(&out_slower), "--verify-single"]), report);
    // a slow sender: the same problem and network, devices that need most of a step for their part, so that
    // computation and latency together pass one step and every message comes one step later than from fast ones
    let late = |flops: &str| -> u64 {
        let map = dir.join("speed.yaml");
        std::fs::write(&map, format!("networks:\n  - {{id: lan, kind: wired, devices: [a, b], latency_s: 0.0005}}\ndevices:\n  - {{id: a, class: cpu, flops: {flops}}}\n  - {{id: b, class: cpu, flops: {flops}}}\n")).unwrap();
        let out = dir.join(format!("speed-{flops}"));
        ok(&["partition", s(&slower), "--devices", s(&map), "--mode", "realtime", "--set", "deadline_s=1", "-o", s(&out)]);
        let ran = ok(&["run", s(&out)]);
        between(&ran, " sent, ", " late").parse().unwrap()
    };
    assert_eq!(late("10000000000"), 0);
    assert!(late("1500000") > 0);
    // another kind of input has no realtime run here
    fails(&["partition", s(&slow), "--devices", "3", "--mode", "realtime", "--task", "train", "-o", s(&none)], "E_MODE_UNSUPPORTED");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn training_steps_run_on_the_split_and_agree_with_one_device() {
    let dir = scratch("train-run");
    let plan_of = |name: &str, extra: &[&str]| {
        let out = dir.join(name);
        let mut args = vec!["train", MODEL, "--devices", "3", "-o", s(&out)];
        args.extend_from_slice(extra);
        (ok(&args), out.clone())
    };
    let losses = |json: &str| -> Vec<f64> { json.split("\"losses\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|x| x.parse().unwrap()).collect() };
    let (text, out) = plan_of("sgd", &["--steps", "3", "--batch", "4", "--verify-single"]);
    assert!(text.contains("equal to one device bit for bit (gradients, parameters, optimizer state, every step): yes\n"), "{text}");
    let json = read(&out.join("training.json"));
    assert!(json.starts_with("{\"batch\":4,\"difference\":{\"loss_relative\":0.0,\"parameters_relative_l2\":0.0},\"guarantee\":\"bit_exact\",\"interfaces\":[{\"backward_bytes\":") && json.contains(",\"largest_difference\":{\"loss_relative\":0.0,\"parameters_relative_l2\":0.0},\"largest_step_difference\":null,\"losses\":[") && json.contains("\"optimizer\":\"sgd\"") && json.ends_with("\"steps\":3,\"verified\":true}\n"), "{json}");
    // the bytes of every interface by direction are the bytes by kind
    for i in json.split("{\"backward_bytes\":").skip(1) {
        let n: Vec<u64> = i.split('}').next().unwrap().split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
        // (backward, a to b, b to a, forward, the interface)
        assert!(n.len() == 5 && n[0] > 0 && n[3] > 0 && n[1] + n[2] == n[0] + n[3], "{json}");
    }
    // gradient descent on one fixed batch with a small rate: the loss goes down from step to step
    let l = losses(&json);
    assert!(l.len() == 3 && l[0] > l[1] && l[1] > l[2] && l[2] > 0.0, "{l:?}");
    // the output is a plan for training, with what the last step sent both ways, and it verifies
    let plan = read(&out.join("plan.json"));
    assert!(plan.contains("\"task\":\"train\""));
    assert!(plan.contains("\"training\":\"bit_exact\""));
    assert!(plan.contains("\"forward_bytes\":") && plan.contains("\"backward_bytes\":"), "{plan}");
    assert_eq!(text.matches(" bytes of gradient terms backward in the last step").count(), plan.matches("\"backward_bytes\":").count());
    ok(&["verify", s(&out)]);
    // the same command line gives the same bytes; without the comparison the same parameters
    let (again, out_again) = plan_of("again", &["--steps", "3", "--batch", "4", "--verify-single"]);
    assert_eq!(again.replace("again:", "sgd:"), text);
    for name in ["plan.json", "training.json", "graph.dcg"] {
        assert_eq!(read(&out_again.join(name)), read(&out.join(name)), "{name}");
    }
    let sha = |json: &str| json.split("\"parameters_sha256\":\"").nth(1).unwrap()[..64].to_string();
    let (_, plain) = plan_of("plain", &["--steps", "3", "--batch", "4"]);
    assert_eq!(sha(&read(&plain.join("training.json"))), sha(&json));
    assert!(read(&plain.join("training.json")).ends_with("\"verified\":null}\n"));
    // another optimizer, rate, batch or seed is another result; the first loss depends on the batch alone
    let mut seen = vec![sha(&json)];
    for extra in [&["--optimizer", "adam"][..], &["--rate", "1/50"], &["--target-seed", "7"]] {
        let mut args = vec!["--steps", "3", "--batch", "4", "--verify-single"];
        args.extend_from_slice(extra);
        let (_, o) = plan_of(&format!("v{}", seen.len()), &args);
        let j = read(&o.join("training.json"));
        assert!(j.ends_with("\"verified\":true}\n"), "{extra:?}: {j}");
        assert!(!seen.contains(&sha(&j)), "{extra:?}");
        if !extra[0].ends_with("-seed") {
            assert_eq!(losses(&j)[0].to_bits(), l[0].to_bits(), "{extra:?}");
        }
        seen.push(sha(&j));
    }
    // the weaker guarantee: the same bits when repeated, and the difference from one device is reported
    let (det, _) = plan_of("det", &["--train-guarantee", "deterministic", "--verify-single"]);
    assert!(det.contains("largest difference from one device: loss ") && det.trim_end().ends_with("the same bits when the split run is repeated: yes"), "{det}");
    // it is measured without the comparison too, after the last step and as the largest of the steps
    let (det, out_det) = plan_of("det-plain", &["--train-guarantee", "deterministic", "--steps", "3"]);
    assert!(det.contains("difference from one device after the last step: loss ") && !det.contains("is repeated"), "{det}");
    let json = read(&out_det.join("training.json"));
    let figures = |key: &str| -> Vec<f64> { json.split(&format!("\"{key}\":{{")).nth(1).unwrap().split('}').next().unwrap().split(',').map(|x| x.split(':').nth(1).unwrap().parse().unwrap()).collect() };
    let (last, largest) = (figures("difference"), figures("largest_difference"));
    assert!(last.iter().zip(&largest).all(|(a, b)| a <= b && *b < 1e-12) && json.ends_with("\"verified\":null}\n"), "{json}");
    assert!(read(&plain.join("training.json")).contains("\"difference\":null") && read(&plain.join("training.json")).contains("\"largest_difference\":null"));
    // the split alone already says what a step sends forward and backward, as the steps then do
    for (guarantee, trained) in [("bit_exact", &out), ("deterministic", &out_det)] {
        let split = dir.join(format!("split-{guarantee}"));
        let batch = if guarantee == "bit_exact" { "4" } else { "1" };
        ok(&["partition", MODEL, "--devices", "3", "--task", "train", "--batch", batch, "--train-guarantee", guarantee, "-o", s(&split)]);
        let plan = dyne_split::plan::PartitionPlan::from_json(&read(&split.join("plan.json"))).unwrap();
        assert!(plan.interfaces.iter().any(|i| i.training.is_some_and(|(f, b)| f > 0 && b > 0 && i.bytes == f + b)));
        assert_eq!(plan.interfaces, dyne_split::plan::PartitionPlan::from_json(&read(&trained.join("plan.json"))).unwrap().interfaces, "{guarantee}");
        ok(&["verify", s(&split)]);
    }
    // wrong uses
    let none = dir.join("none");
    fails(&["train", MODEL, "-o", s(&none)], "E_NO_DEVICE_MAP");
    for extra in [&["--steps", "0"][..], &["--rate", "0"], &["--rate", "fast"], &["--optimizer", "newton"], &["--batch", "0"]] {
        let mut args = vec!["train", MODEL, "--devices", "3", "-o", s(&none)];
        args.extend_from_slice(extra);
        fails(&args, "E_BAD_INPUT");
    }
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    fails(&["train", s(&heat), "--devices", "3", "-o", s(&none)], "E_MODE_UNSUPPORTED");
    assert!(!none.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_parts_solver_is_replaced_by_a_network_and_the_mixed_plan_runs() {
    let dir = scratch("replace-solver");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, "[problem]\nkind = \"heat\"\ngrid = [8, 8]\nspacing = 0.05\ndt = 0.001\nsteps = 60\n\n[coefficients]\nalpha = 0.5\n").unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&heat), "--devices", "4", "-o", s(&out)]);
    let before = ok(&["run", s(&out), "--verify-single"]);
    // a network of one layer that gives the flux of a face from the two values beside it: F = 0.2 (a - b), in
    // mlp-core's file format with 64-bit weights
    let mut nn: Vec<u8> = b"DYNM".to_vec();
    nn.extend(1u16.to_le_bytes());
    nn.extend(0u16.to_le_bytes());
    for v in [2u32, 1, 3, 0, 1, 2, 1, 0] {
        nn.extend(v.to_le_bytes());
    }
    for w in [0.2f64, -0.2, 0.0] {
        nn.extend(w.to_le_bytes());
    }
    let solver = dir.join("nn.dynm");
    std::fs::write(&solver, &nn).unwrap();
    let text = ok(&["replace", s(&out), "--part", "2", "--solver", s(&solver)]);
    // the plan no longer claims the original solver's bits: its kind and its reference say what it is now
    let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert_eq!((plan.kind.as_str(), plan.guarantees.equivalence.as_str(), plan.guarantees.equivalence_reference.as_deref()), ("distributed", "bit_exact", Some("same_solvers_single_device")));
    ok(&["verify", s(&out)]);
    assert!(text.contains("stability verified"), "{text}");
    {
        use dyne_split::sn::replace::{claims_from_files, solver_path};
        let plan_of = |d: &std::path::Path| dyne_split::plan::PartitionPlan::from_json(&read(&d.join("plan.json"))).unwrap();
        assert_eq!(claims_from_files(&out, &plan_of(&out)).unwrap(), plan_of(&out));
        // another network under the name of the one that was checked, and none at all
        let file = out.join(solver_path(2));
        let good = std::fs::read(&file).unwrap();
        let mut steep = good.clone();
        let n = steep.len();
        steep[n - 24..n - 8].copy_from_slice(&[5f64.to_le_bytes(), (-5f64).to_le_bytes()].concat());
        for missing in [false, true] {
            if missing { std::fs::remove_file(&file).unwrap() } else { std::fs::write(&file, &steep).unwrap() }
            fails(&["verify", s(&out)], "E_PLAN_INVALID");
            fails(&["run", s(&out), "--skip-verify"], "E_PLAN_INVALID");
        }
        std::fs::write(&file, &good).unwrap();
        // two parts: the record is about both, and a part replaced again has one network
        let bad = dir.join("steep.dynm");
        std::fs::write(&bad, &steep).unwrap();
        fails(&["replace", s(&out), "--part", "1", "--solver", s(&bad)], "E_STABILITY_UNVERIFIED");
        let two = dir.join("two");
        ok(&["partition", s(&heat), "--devices", "4", "-o", s(&two)]);
        let untouched = (read(&two.join("plan.json")), read(&two.join("parts/part-0001.json")));
        ok(&["replace", s(&two), "--part", "1", "--solver", s(&bad), "--allow-unverified"]);
        ok(&["replace", s(&two), "--part", "2", "--solver", s(&solver), "--allow-unverified"]);
        let stability = plan_of(&two).guarantees.stability;
        assert!(stability.status == "unverified" && stability.evidence.iter().any(|(k, v)| k == "part 1: k" && v == "5/1"), "{stability:?}");
        ok(&["replace", s(&two), "--part", "1", "--solver", s(&solver)]);
        assert_eq!(plan_of(&two).guarantees.stability.status, "verified");
        assert_eq!(read(&two.join("parts/part-0001.json")).matches("\"network").count(), 2);
        ok(&["verify", s(&two)]);
        // both first descriptions put back with the command: the plan is that of the split again, after either order
        let undo = dir.join("undo");
        ok(&["partition", s(&heat), "--devices", "4", "-o", s(&undo)]);
        let first_plan = read(&undo.join("plan.json"));
        let firsts = [1, 2].map(|p| {
            let kept = dir.join(format!("first-{p}.json"));
            std::fs::copy(undo.join(format!("parts/part-000{p}.json")), &kept).unwrap();
            kept
        });
        for p in ["1", "2"] {
            ok(&["replace", s(&undo), "--part", p, "--solver", s(&solver)]);
        }
        ok(&["replace", s(&undo), "--part", "1", "--artifact", s(&firsts[0])]);
        assert_eq!(plan_of(&undo).parts.iter().map(|p| p.solver.as_str()).collect::<Vec<_>>(), ["classical", "classical", "neural", "classical"]);
        ok(&["verify", s(&undo)]);
        ok(&["replace", s(&undo), "--part", "2", "--artifact", s(&firsts[1])]);
        assert_eq!(read(&undo.join("plan.json")), first_plan);
        ok(&["run", s(&undo), "--verify-single"]);
        // the first description put back: the claims made again are those of the split
        std::fs::write(two.join("parts/part-0001.json"), &untouched.1).unwrap();
        let mut plan = plan_of(&two);
        plan.parts[1].artifact_sha256 = Some(dyne_split::sha256::sha256_hex(untouched.1.as_bytes()));
        std::fs::write(two.join("plan.json"), plan.to_json()).unwrap();
        fails(&["verify", s(&two)], "E_PLAN_INVALID");
        // the plan and the description name different solvers: nothing is replaced in such a directory
        let by_hand = read(&two.join("plan.json"));
        assert!(fails(&["replace", s(&two), "--part", "0", "--artifact", s(&two.join("parts/part-0000.json"))], "E_PLAN_INVALID").contains("nothing was replaced"));
        assert_eq!(read(&two.join("plan.json")), by_hand);
        plan = claims_from_files(&two, &plan).unwrap();
        assert_eq!((plan.parts[1].solver.as_str(), plan.kind.as_str()), ("classical", "distributed"));
        let first = dyne_split::plan::PartitionPlan::from_json(&untouched.0).unwrap();
        std::fs::remove_file(two.join(solver_path(1))).unwrap();
        ok(&["partition", s(&heat), "--devices", "4", "-o", s(&dir.join("whole"))]);
        assert_eq!(claims_from_files(&dir.join("whole"), &first).unwrap(), first);
        // the run with a network is a synchronous one
        let late = dir.join("late");
        let slow = dir.join("slow.toml");
        std::fs::write(&slow, read(&heat).replace("spacing = 0.05", "spacing = 1.0").replace("alpha = 0.5", "alpha = 0.001")).unwrap();
        ok(&["partition", s(&slow), "--devices", "4", "--mode", "realtime", "-o", s(&late)]);
        fails(&["replace", s(&late), "--part", "1", "--solver", s(&solver)], "E_MODE_UNSUPPORTED");
    }
    let plan = read(&out.join("plan.json"));
    assert_eq!(plan.matches("\"solver\":\"neural\"").count(), 1, "{plan}");
    ok(&["verify", s(&out)]);
    // the run of the mixed plan: the same mix on one device bit for bit, and its statistics as a file
    let stats = dir.join("stats.json");
    let after = ok(&["run", s(&out), "--verify-single", "--stats", s(&stats)]);
    assert_ne!(after, before);
    let json = read(&stats);
    assert!(json.starts_with("{\"equal_to_single\":true,\"interfaces\":[{\"bytes_per_exchange\":") && json.contains("\"steps\":60,"), "{json}");
    assert_eq!(json.split("\"values\":[").nth(1).unwrap().split(']').next().unwrap().split(',').count(), 64);
    // with a file of initial values the mixed run starts from it: insulated walls keep its sum
    let start: Vec<f64> = (0..64).map(|p| ((p * 29 + 5) % 64) as f64 / 8.0).collect();
    let bytes: Vec<u8> = start.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(dir.join("start.f64"), &bytes).unwrap();
    let named = dir.join("named.toml");
    std::fs::write(&named, format!("{}\n[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n", read(&heat), dyne_split::sha256::sha256_hex(&bytes))).unwrap();
    let from_file = dir.join("from-file");
    ok(&["partition", s(&named), "--devices", "4", "-o", s(&from_file)]);
    ok(&["replace", s(&from_file), "--part", "2", "--solver", s(&solver)]);
    ok(&["run", s(&from_file), "--verify-single", "--stats", s(&stats)]);
    let sum: f64 = read(&stats).split("\"values\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|x| x.parse::<f64>().unwrap()).sum();
    assert!((sum - start.iter().sum::<f64>()).abs() < 1e-10, "{sum}");
    // wrong uses
    let artifact = out.join("parts").join("part-0000.json");
    fails(&["replace", s(&out), "--part", "2", "--solver", s(&solver), "--artifact", s(&artifact)], "E_BAD_INPUT");
    fails(&["replace", s(&out), "--part", "2"], "E_BAD_INPUT");
    fails(&["replace", s(&out), "--part", "9", "--solver", s(&solver)], "E_BAD_INPUT");
    fails(&["replace", s(&out), "--part", "0", "--artifact", s(&artifact), "--allow-unverified"], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A room with walls: the shape goes with the problem, and the split runs around the walls in both modes, for every
/// built-in solver that steps in time, on a 2D and a 3D grid. What has no such run says so.
#[test]
fn a_shape_with_walls_goes_with_the_problem_and_runs() {
    let dir = scratch("walls");
    let problem = |kind: &str, grid: &str, coefficients: &str, cells: &[u8], file: &str| {
        let spacing = if kind == "lbm" { "1" } else { "0.05" };
        let text = format!("[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = {spacing}\ndt = 0.001\nsteps = 12\n[coefficients]\n{coefficients}\n[geometry]\nkind = \"voxel_file\"\nfile = \"{file}\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(cells));
        std::fs::write(dir.join("p.toml"), text).unwrap();
    };
    // a wall across the middle with a door (2: an opening is open space) in it
    let flat: Vec<u8> = (0..12 * 9).map(|p| if p % 12 != 6 { 0 } else if p / 12 == 4 { 2 } else { 1 }).collect();
    let deep: Vec<u8> = (0..8 * 5 * 3).map(|p| u8::from(p % 8 == 4 && p / 8 % 5 != 2)).collect();
    let map = |format: &str| {
        let devices: String = ["a", "b", "c"].iter().map(|d| format!("  - {{id: {d}, class: cpu, flops: 1000000000, numeric: {format}}}\n")).collect();
        std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: lan, kind: wired, latency_s: 0.0000001, devices: [a, b, c]}}\ndevices:\n{devices}")).unwrap();
    };
    let (toml, devices, out) = (dir.join("p.toml"), dir.join("device.yaml"), dir.join("out"));
    for (kind, coefficients) in [("heat", "alpha = 0.3"), ("wave", "c = 1"), ("vibration", "k = 1\nm = 1"), ("lbm", "tau = 0.8")] {
        for (grid, cells) in [("[12, 9]", &flat), ("[8, 5, 3]", &deep)] {
            for format in ["f64", "f32"] {
                for mode in ["exact", "realtime"] {
                    // (half of the combinations: every pair of two of them occurs)
                    if (grid.len() < 8) != ((format == "f64") == (mode == "exact")) {
                        continue;
                    }
                    std::fs::write(dir.join("room.vox"), cells).unwrap();
                    problem(kind, grid, coefficients, cells, "room.vox");
                    map(format);
                    let _ = std::fs::remove_dir_all(&out);
                    ok(&["partition", s(&toml), "--devices", s(&devices), "--mode", mode, "-o", s(&out)]);
                    // nothing outside the directory is needed, and the opening is still one
                    std::fs::remove_file(dir.join("room.vox")).unwrap();
                    assert_eq!(&std::fs::read(out.join("room.vox")).unwrap(), cells);
                    ok(&["verify", s(&out)]);
                    let ran = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { verify_single: true, ..Default::default() }).unwrap();
                    let per_cell = if kind != "lbm" { 1 } else if grid.len() < 8 { 9 } else { 19 };
                    let open = cells.iter().filter(|&&c| c != 1).count();
                    assert_eq!((ran.equal_to_single, ran.values.len()), (Some(true), per_cell * open), "{kind} {grid} {format} {mode}: {}", ran.text);
                    assert!(ran.values.iter().any(|&x| x != ran.values[0]));
                }
            }
        }
    }
    // a solver without a run around walls says it, also under self-healing (tests/heal_walls.rs has those with one)
    std::fs::write(dir.join("room.vox"), &flat).unwrap();
    problem("advection_upwind", "[12, 9]", "u_x = 1\nu_y = 0.5", &flat, "room.vox");
    ok(&["partition", s(&toml), "--devices", s(&devices), "-o", s(&out)]);
    assert!(fails(&["run", s(&out)], "E_MODE_UNSUPPORTED").contains("solid cells"));
    std::fs::write(dir.join("runtime.yaml"), "events:\n  - {step: 3, stop_device: b}\n").unwrap();
    let said = ok(&["partition", s(&toml), "--devices", s(&devices), "--fallback-plans", "always", "-o", s(&out)]);
    assert!(!said.contains("note: `dyne run --runtime` cannot go on"), "{said}");
    assert!(fails(&["run", s(&out), "--runtime", s(&dir.join("runtime.yaml"))], "E_MODE_UNSUPPORTED").contains("solid cells"));
    // named by its whole path the file stays where it is; a path upwards is refused
    problem("heat", "[12, 9]", "alpha = 0.3", &flat, &s(&dir.join("room.vox")).replace('\\', "/"));
    let _ = std::fs::remove_dir_all(&out);
    ok(&["partition", s(&toml), "--devices", s(&devices), "-o", s(&out)]);
    assert!(ok(&["run", s(&out), "--verify-single"]).contains("bit for bit: yes") && !out.join("room.vox").exists());
    let below = dir.join("below");
    std::fs::create_dir_all(&below).unwrap();
    problem("heat", "[12, 9]", "alpha = 0.3", &flat, "../room.vox");
    std::fs::rename(&toml, below.join("p.toml")).unwrap();
    assert!(fails(&["partition", s(&below.join("p.toml")), "--devices", s(&devices), "-o", s(&dir.join("no"))], "E_BAD_INPUT").contains("voxel file"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn initial_values_from_a_file_go_with_the_problem() {
    let dir = scratch("initial-file");
    // a start that no pattern gives: a ramp along x on the 18 x 12 grid
    let values: Vec<f64> = (0..18 * 12).map(|p| (p % 18) as f64 / 4.0).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("start.f64"), &bytes).unwrap();
    let sha = dyne_split::sha256::sha256_hex(&bytes);
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, format!("{HEAT}\n[initial]\nfile = \"start.f64\"\nsha256 = \"{sha}\"\n")).unwrap();
    let out = dir.join("out");
    ok(&["partition", s(&heat), "--devices", "3", "-o", s(&out)]);
    // the file is in the output directory, so the run needs nothing else
    assert_eq!(std::fs::read(out.join("start.f64")).unwrap(), bytes);
    std::fs::remove_file(dir.join("start.f64")).unwrap();
    let stats = dir.join("stats.json");
    let report = ok(&["run", s(&out), "--steps", "1", "--verify-single", "--stats", s(&stats)]);
    assert!(report.starts_with("problem: heat, 1 steps, initial values from the file \"start.f64\"\n"), "{report}");
    assert!(report.trim_end().ends_with("bit for bit: yes"), "{report}");
    // one step of diffusion of a ramp with insulated edges: the inner columns stay where they were (the two
    // neighbours along x cancel), the two edge columns move towards their one neighbour
    let json = read(&stats);
    let after: Vec<f64> = json.split("\"values\":[").nth(1).unwrap().split(']').next().unwrap().split(',').map(|x| x.parse().unwrap()).collect();
    for (p, (a, b)) in after.iter().zip(&values).enumerate() {
        match p % 18 {
            0 => assert!(a > b, "{p}"),
            17 => assert!(a < b, "{p}"),
            _ => assert!((a - b).abs() < 1e-12, "{p}: {a} {b}"),
        }
    }
    // the pattern's run is another run
    let plain = dir.join("plain.toml");
    std::fs::write(&plain, HEAT).unwrap();
    let out_plain = dir.join("out-plain");
    ok(&["partition", s(&plain), "--devices", "3", "-o", s(&out_plain)]);
    assert!(ok(&["run", s(&out_plain), "--steps", "1"]).starts_with("problem: heat, 1 steps, initial pattern \""));
    // a file that is not the one the problem states is refused: at the split, and again at the run
    let mut wrong = bytes.clone();
    wrong[0] ^= 1;
    std::fs::write(out.join("start.f64"), &wrong).unwrap();
    fails(&["run", s(&out)], "E_BAD_INPUT");
    std::fs::write(dir.join("start.f64"), &wrong).unwrap();
    let none = dir.join("none");
    fails(&["partition", s(&heat), "--devices", "3", "-o", s(&none)], "E_BAD_INPUT");
    assert!(!none.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The value of `key` in one line of JSON whose keys are in alphabetical order: the text up to the next key.
fn between<'a>(json: &'a str, from: &str, to: &str) -> &'a str {
    json.split(from).nth(1).unwrap_or_else(|| panic!("{from} in {json}")).split(to).next().unwrap()
}

/// The plan bounds the difference between the split solve and the plain one by the condition number of the grid's
/// system, and a run measures it. The tolerance of the solve itself, and ten times it, would not hold.
#[test]
fn an_exact_solve_measures_its_difference_from_the_plain_solve_within_the_plans_bound() {
    let dir = scratch("bound");
    let model = |n: usize, source: &str| {
        let file = dir.join(format!("poisson{n}.toml"));
        std::fs::write(&file, format!("[problem]\nkind = \"poisson\"\ngrid = [{n}, {n}]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n{source}")).unwrap();
        file
    };
    let measured = |file: &Path, name: &str| -> (f64, f64) {
        let out = dir.join(name);
        ok(&["partition", s(file), "--devices", "4", "-o", s(&out)]);
        ok(&["verify", s(&out)]);
        assert!(read(&out.join("plan.json")).contains("a bound on the relative L2 difference of the two solutions: 2 x condition number x solve tolerance"));
        let printed = ok(&["run", s(&out), "--verify-single"]);
        let line = printed.lines().find(|l| l.starts_with("relative L2 difference from the plain solve on one device: ")).unwrap_or_else(|| panic!("{printed}"));
        assert!(line.ends_with(": yes"), "{line}");
        (between(line, "one device: ", ";").parse().unwrap(), between(line, "bound ", ":").parse().unwrap())
    };
    let (error, bound) = measured(&model(20, ""), "block");
    assert!(error > 1e-6 && error <= bound && bound < 1e-3, "{error} {bound}");
    // a source at one point: its solution is small beside what the residual leaves in the smoothest mode
    let n = 32;
    let source: Vec<u8> = (0..n * n).flat_map(|i| if i == n * n / 2 + n / 2 { 1.0f64 } else { 0.0 }.to_le_bytes()).collect();
    std::fs::write(dir.join("point.f64"), &source).unwrap();
    let hash = dyne_split::sha256::sha256_hex(&source);
    let (error, bound) = measured(&model(n, &format!("\n[initial]\nfile = \"point.f64\"\nsha256 = \"{hash}\"\n")), "point");
    assert!(error > 1e-5 && error <= bound && bound < 1e-2, "{error} {bound}");
    // above the bound the run fails, although its bits are those of the same iteration: the plan's bound is made
    // smaller than the difference, and nothing else is changed
    let plan = dir.join("point").join("plan.json");
    let stated = between(&read(&plan), "\"tolerance_to_plain_single_device\":", "}").to_string();
    std::fs::write(&plan, read(&plan).replace(&format!("\"tolerance_to_plain_single_device\":{stated}"), "\"tolerance_to_plain_single_device\":\"1/100000\"")).unwrap();
    let failed = fails(&["run", s(&dir.join("point")), "--verify-single", "--skip-verify"], "E_MODE_UNSUPPORTED");
    assert!(failed.contains("bit for bit: yes") && failed.contains("within the plan's bound 1e-5: NO"), "{failed}");
    // where the bound would not be below 1 the plan states none, and the run says so and does not judge
    let wide = dir.join("wide");
    ok(&["partition", s(&model(12, "")), "--devices", "4", "--set", "solve_tolerance=1/10", "-o", s(&wide)]);
    ok(&["verify", s(&wide)]);
    let text = read(&wide.join("plan.json"));
    assert!(text.contains("\"tolerance_to_plain_single_device\":null") && text.contains("is not below 1 here"), "{text}");
    let printed = ok(&["run", s(&wide), "--verify-single"]);
    assert!(printed.contains("the plan has no bound for it"), "{printed}");
    // one device has no global component, and its plan says nothing of such a tolerance
    let out = dir.join("one");
    ok(&["partition", s(&model(12, "")), "--devices", "1", "-o", s(&out)]);
    assert!(!read(&out.join("plan.json")).contains("tolerance_to_plain_single_device"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_iterative_solve_ends_at_the_tolerance_that_was_set_and_states_its_iterations() {
    let dir = scratch("solve");
    let poisson = dir.join("poisson.toml");
    std::fs::write(&poisson, "[problem]\nkind = \"poisson\"\ngrid = [12, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    let stats = dir.join("stats.json");
    let solve = |name: &str, set: &[&str]| -> (String, String) {
        let out = dir.join(name);
        let mut args = vec!["partition", s(&poisson), "--devices", "4", "-o", s(&out)];
        args.extend(set.iter().flat_map(|x| ["--set", x]));
        ok(&args);
        ok(&["verify", s(&out)]);
        (ok(&["run", s(&out), "--verify-single", "--stats", s(&stats)]), read(&stats))
    };
    let iterations = |json: &str| between(json, "\"iterations\":", ",").parse::<u64>().unwrap();
    let (printed, usual) = solve("usual", &[]);
    assert!(printed.contains(" iterations) bit for bit: yes") && printed.contains("without its correction: "), "{printed}");
    assert!(usual.contains("\"solve\":{\"converged\":true,") && usual.contains("\"global\":true"), "{usual}");
    // the global component saves iterations, and its messages are counted: 4 summaries at every residual check
    let without: u64 = between(&usual, "\"without_global\":{\"converged\":true,\"iterations\":", "}").parse().unwrap();
    assert!(iterations(&usual) < without, "{usual}");
    let sweeps: u64 = between(&usual, "\"sweeps\":", ",").parse().unwrap();
    assert_eq!(sweeps + 1, iterations(&usual));
    assert_eq!(between(&usual, "\"summaries\":", ","), (4 * iterations(&usual)).to_string());
    assert!(between(&usual, "\"traffic\":", ",\"values\":").contains("\"summary\":\"") && !between(&usual, "\"traffic\":", ",\"values\":").ends_with("\"summary\":\"0/1\""), "{usual}");
    // a smaller tolerance takes more iterations and is the plan's; the settings change the plan's settings hash
    let (_, close) = solve("close", &["solve_tolerance=1e-10"]);
    assert!(iterations(&close) > iterations(&usual) && close.contains("\"tolerance\":1e-10"), "{close}");
    let (one, other) = (read(&dir.join("usual").join("plan.json")), read(&dir.join("close").join("plan.json")));
    assert!(other.contains("\"tolerance\":\"1/10000000000\""), "{other}");
    assert_ne!(between(&one, "\"config_sha256\":\"", "\""), between(&other, "\"config_sha256\":\"", "\""));
    // too few exchanges: the run did not converge, and that is an error; what was run is in the statistics
    let few = dir.join("few");
    ok(&["partition", s(&poisson), "--devices", "4", "--set", "solve_max_exchanges=5", "-o", s(&few)]);
    assert!(fails(&["run", s(&few), "--stats", s(&stats)], "E_MODE_UNSUPPORTED").contains("within the plan's tolerance: NO"));
    assert!(read(&stats).contains("\"solve\":{\"converged\":false,"));
    assert!(!dyne(&["run", s(&few), "--verify-single"]).status.success());
    // values that mean nothing, a problem that is not solved by iteration, and a split without an interface
    let none = dir.join("none");
    for set in ["solve_tolerance=0", "solve_tolerance=1", "solve_tolerance=x", "solve_max_exchanges=0"] {
        fails(&["partition", s(&poisson), "--devices", "4", "--set", set, "-o", s(&none)], "E_BAD_INPUT");
    }
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    fails(&["partition", s(&heat), "--devices", "2", "--set", "solve_tolerance=1e-8", "-o", s(&none)], "E_BAD_INPUT");
    let one = dir.join("one");
    ok(&["partition", s(&poisson), "--devices", "1", "--set", "solve_tolerance=1e-8", "-o", s(&one)]);
    let stats = dir.join("one.json");
    ok(&["run", s(&one), "--stats", s(&stats)]);
    assert!(read(&stats).contains("\"tolerance\":1e-8"), "{}", read(&stats));
    // the plan says it in an entry of its own, with one part and with four, and with or without settings
    assert!(read(&one.join("plan.json")).contains("\"solver\":{\"tolerance\":\"1/100000000\",\"max_rounds\":10000}"));
    let usual = dir.join("usual").join("plan.json");
    let stated = "\"solver\":{\"tolerance\":\"1/1000000\",\"max_rounds\":10000}";
    assert!(read(&usual).contains(stated));
    // an entry that says something else than the interfaces is found, also when the settings are not there to compare
    std::fs::write(&usual, read(&usual).replace(stated, &stated.replace("10000}", "9000}"))).unwrap();
    let e = fails(&["verify", s(&dir.join("usual"))], "E_PLAN_INVALID");
    assert!(e.contains("per_step") || e.contains("solver"), "{e}");
    // a heat run in the synchronous mode sends what its plan states, class by class
    let out = dir.join("heat");
    ok(&["partition", s(&heat), "--devices", "3", "-o", s(&out)]);
    assert!(!read(&out.join("plan.json")).contains("\"solver\":{"));
    ok(&["run", s(&out), "--steps", "7", "--stats", s(&stats)]);
    let planned = read(&out.join("plan.json"));
    let measured = read(&stats);
    let measured = between(&measured, "\"traffic\":", ",\"values\":");
    assert!(measured.contains("\"interface\":\"") && planned.contains(&format!("\"traffic\":{measured}")), "{measured}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn places_that_need_small_steps_get_them_in_the_run() {
    let dir = scratch("local-steps");
    let rod = dir.join("rod.toml");
    // six places conduct 15 times better than the rest: a whole step there is three times the stable one
    let alpha: Vec<&str> = (0..24).map(|p| if (9..15).contains(&p) { "1.5" } else { "0.1" }).collect();
    let text = format!("[problem]\nkind = \"heat\"\ngrid = [24]\nspacing = 1\ndt = 1\nsteps = 200\nlocal_time_steps = true\n\n[coefficients]\nalpha = {{ values = [{}] }}\n", alpha.join(", "));
    std::fs::write(&rod, &text).unwrap();
    let (out, stats) = (dir.join("out"), dir.join("stats.json"));
    ok(&["partition", s(&rod), "--devices", "3", "-o", s(&out)]);
    assert!(read(&out.join("plan.json")).contains("multirate-local-cfl"));
    let printed = ok(&["run", s(&out), "--verify-single", "--stats", s(&stats)]);
    assert!(printed.contains("local time steps: 6 of 24 places take 3 small steps within one step"), "{printed}");
    assert!(printed.trim_end().ends_with("bit for bit: yes"), "{printed}");
    let json = read(&stats);
    assert!(json.contains("\"substeps\":3,"), "{json}");
    // insulated ends: the heat stays (8 places started at 1), and a stable step makes no new extreme
    let values: Vec<f64> = between(&json, "\"values\":[", "]").split(',').map(|x| x.parse().unwrap()).collect();
    assert!((values.iter().sum::<f64>() - 8.0).abs() < 1e-12, "{values:?}");
    assert!(values.iter().all(|v| (0.0..=1.0).contains(v)), "{values:?}");
    // the self-healing run takes the small steps too (with a lost device: tests/heal_command.rs)
    std::fs::write(dir.join("runtime.yaml"), "version: 1\n").unwrap();
    let healing = ok(&["run", s(&out), "--runtime", s(&dir.join("runtime.yaml"))]);
    let hash = |t: &str| between(t, "sha256 of the final values ", "\n").to_string();
    assert_eq!(hash(&healing), hash(&printed));
    // without the permission the problem is not split at all
    let plain = dir.join("plain.toml");
    std::fs::write(&plain, text.replace("local_time_steps = true\n", "")).unwrap();
    fails(&["partition", s(&plain), "--devices", "3", "-o", s(&dir.join("none"))], "E_UNSTABLE");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Two runs that leave the range of the numbers in the same way have the same bits. That is not agreement.
#[test]
fn a_run_that_does_not_stay_finite_never_passes_the_comparison() {
    let dir = scratch("finite");
    let heat = dir.join("heat.toml");
    let write = |size: f64| {
        let bytes: Vec<u8> = (0..18 * 12).flat_map(|p| (if p % 2 == 0 { size } else { -size }).to_le_bytes()).collect();
        std::fs::write(dir.join("start.f64"), &bytes).unwrap();
        std::fs::write(&heat, format!("{HEAT}\n[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&bytes))).unwrap();
    };
    let (out, stats) = (dir.join("out"), dir.join("stats.json"));
    std::fs::write(dir.join("runtime.yaml"), "version: 1\n").unwrap();
    // the difference of two neighbours is beyond the largest number
    write(1.5e308);
    ok(&["partition", s(&heat), "--devices", "3", "-o", s(&out)]);
    let e = fails(&["run", s(&out), "--steps", "3", "--verify-single", "--stats", s(&stats)], "E_MODE_UNSUPPORTED");
    assert!(e.contains("the run did not stay finite"), "{e}");
    // the reason is the value, and not a difference to one device
    assert!(e.contains("the run gave a value that is not finite") && !e.contains("does not agree with one device"), "{e}");
    assert!(read(&stats).starts_with("{\"equal_to_single\":false"));
    let e = fails(&["run", s(&out), "--steps", "3", "--runtime", s(&dir.join("runtime.yaml")), "--verify-single"], "E_MODE_UNSUPPORTED");
    assert!(e.contains("the run did not stay finite") && e.contains("bit for bit: NO"), "{e}");
    // an ordinary run states its largest value before the comparison
    write(2.0);
    let fine = dir.join("fine");
    ok(&["partition", s(&heat), "--devices", "3", "-o", s(&fine)]);
    let ran = ok(&["run", s(&fine), "--steps", "1", "--verify-single"]);
    let last: Vec<&str> = ran.lines().rev().take(2).collect();
    assert!(last[0] == "equal to one device bit for bit: yes" && last[1].strip_prefix("largest absolute value: ").is_some_and(|v| v.parse::<f64>().unwrap() > 0.0), "{ran}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A coupling graph given directly runs in the realtime mode with a provisional update: every unit counts its steps,
/// and what the messages carry over whole periods is what the plan states.
#[test]
fn a_graph_given_directly_shows_its_messages_in_real_time() {
    let dir = scratch("graph-realtime");
    let slow = dir.join("slow.toml");
    std::fs::write(&slow, HEAT.replace("\"heat\"", "\"anisotropic_diffusion\"").replace("alpha = 0.5", "alpha_x = 0.01\nalpha_y = 0.01")).unwrap();
    let (graph, out, stats) = (dir.join("graph.dcg"), dir.join("out"), dir.join("stats.json"));
    ok(&["analyze", s(&slow), "-o", s(&graph)]);
    ok(&["partition", s(&graph), "--devices", "3", "--mode", "realtime", "-o", s(&out)]);
    let text = ok(&["run", s(&out), "--stats", s(&stats)]);
    assert!(text.starts_with("coupling graph given directly: 100 steps of 1/1000 s"), "{text}");
    assert!(text.contains(": 100 sent, ") && text.contains(", 0 lost, "), "{text}");
    let (json, plan) = (read(&stats), read(&out.join("plan.json")));
    assert_eq!(between(&json, "\"values\":[", "]").split(',').filter(|v| *v == "100.0").count(), 18 * 12);
    assert!(plan.contains(&format!("\"traffic\":{}", between(&json, "\"traffic\":", ",\"values\":"))), "{json}");
    // the plan says why it names no artifacts
    assert!(plan.contains("no artifacts: a coupling graph given directly"), "{plan}");
    // nothing in it can be compared with one device
    fails(&["run", s(&out), "--verify-single"], "E_MODE_UNSUPPORTED");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A chain of 12 units at 100 Hz, a third on each of three devices, and one unit of a global component at 10 Hz that
/// reads the first unit of every third and is read by it.
fn chain_with_a_global_unit() -> String {
    use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
    use dyne_split::rational::Rational;
    let r = |n: u128| Rational::new(n, 1).unwrap();
    let info = |s: u64, d: u64, hz: u128, bytes: u64| Coupling::new(s, d, Rational::ONE, Timescale::Seconds(r(hz)), Kind::Info, bytes);
    let mut units: Vec<Unit> = (0..12).map(|u| Unit::new(u, 0, 1000, 100, r(100))).collect();
    for (u, unit) in units.iter_mut().enumerate() {
        unit.pin = Some(["a", "b", "c"][u / 4].to_string());
    }
    units.push(Unit::new(12, 1, 1000, 100, r(10)));
    let mut global = Field::new(1, Reach::Global);
    global.role = FieldRole::Global;
    let mut couplings: Vec<Coupling> = (0..11).flat_map(|u| [info(u, u + 1, 100, 8), info(u + 1, u, 100, 8)]).collect();
    couplings.extend([0, 4, 8].into_iter().flat_map(|u| [info(u, 12, 10, 16), info(12, u, 10, 24)]));
    dyne_split::dcg::to_text(&CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 }), global], units, couplings).unwrap())
}

#[test]
fn a_directly_given_graph_exchanges_with_its_global_component_and_its_messages_take_the_plans_paths() {
    let dir = scratch("graph-global");
    let (graph, map, out, stats) = (dir.join("graph.dcg"), dir.join("device.yaml"), dir.join("out"), dir.join("stats.json"));
    std::fs::write(&graph, chain_with_a_global_unit()).unwrap();
    std::fs::write(&map, "networks:\n  - {id: left, kind: wired, latency_s: 0.004, devices: [a, b]}\n  - {id: right, kind: wired, latency_s: 0.012, devices: [b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n").unwrap();
    ok(&["partition", s(&graph), "--devices", s(&map), "--mode", "realtime", "-o", s(&out)]);
    let text = ok(&["run", s(&out), "--stats", s(&stats)]);
    // on b: a's summaries are in time (4 ms of a 10 ms step), c's and the answers to it a step late
    let line = |part: usize| text.lines().find(|l| l.starts_with(&format!("part {part} and the global component on b: "))).unwrap_or_else(|| panic!("{text}"));
    assert!(line(0).contains(" of 16 bytes, ") && line(0).contains(" answers of 24 bytes, 0 late, 0 lost"), "{text}");
    assert!(line(1).contains(", 0 late, 0 lost") && !line(2).contains(", 0 late,") && line(2).contains(", 0 lost"), "{text}");
    let (json, plan) = (read(&stats), read(&out.join("plan.json")));
    assert!(plan.contains("\"global\":{") && between(&json, "\"traffic\":", ",\"values\":").contains("\"summary\":"), "{json}");
    assert!(plan.contains(&format!("\"traffic\":{}", between(&json, "\"traffic\":", ",\"values\":"))), "{json}\n{plan}");

    // two ways between the devices: the fast cable, and a radio that spends less and takes longer. A plan with a power
    // budget only the radio keeps is run with the radio's latency
    std::fs::write(&map, "networks:\n  - {id: cable, kind: wired, latency_s: 0.001, bandwidth_bps: 1000000000, energy_j_per_bit: 1.0e-6, devices: [a, b, c]}\n  - {id: radio, kind: wireless, latency_s: 0.02, bandwidth_bps: 1000000, energy_j_per_bit: 1.0e-9, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n").unwrap();
    for (name, budget, delay) in [("fast", None, "(delay 0.1 steps"), ("frugal", Some("power_budget_w=0.001"), "(delay 2 steps")] {
        let out = dir.join(name);
        let mut args = vec!["partition", s(&graph), "--devices", s(&map), "--mode", "realtime", "-o", s(&out)];
        args.extend(budget.iter().flat_map(|b| ["--set", b]));
        ok(&args);
        let text = ok(&["run", s(&out), "--stats", s(&stats)]);
        assert_eq!(text.matches(delay).count(), text.matches("(delay ").count(), "{name}: {text}");
        assert!(read(&out.join("plan.json")).contains(&format!("\"traffic\":{}", between(&read(&stats), "\"traffic\":", ",\"values\":"))), "{name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The criterion for the realtime run's difference from one device is a setting: the plan records it, a run says
/// whether it is inside, and only a run that is asked to compare fails outside.
#[test]
fn the_realtime_tolerance_is_a_setting_that_the_plan_records() {
    let dir = scratch("tolerance");
    let (heat, map) = (dir.join("heat.toml"), dir.join("device.yaml"));
    std::fs::write(&heat, HEAT).unwrap();
    // a message takes some steps, so the realtime run differs from one device
    std::fs::write(&map, "networks:\n  - {id: lan, kind: wired, latency_s: 0.0035, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    let plan_of = |name: &str, extra: &[&str]| {
        let out = dir.join(name);
        ok(&[&["partition", s(&heat), "--devices", s(&map), "--mode", "realtime", "--set", "latency_factor=1", "-o", s(&out)][..], extra].concat());
        ok(&["verify", s(&out)]);
        out
    };
    let config = |out: &Path| between(&read(&out.join("plan.json")), "\"config_sha256\":\"", "\"").to_string();
    let (plain, wide, narrow) = (plan_of("plain", &[]), plan_of("wide", &["--set", "tolerance=0.5"]), plan_of("narrow", &["--set", "tolerance=1e-12"]));
    assert!(read(&plain.join("plan.json")).contains("1/100000\"") && read(&wide.join("plan.json")).contains("\"1/2\"") && read(&narrow.join("plan.json")).contains("\"1/1000000000000\""));
    assert!(config(&plain) != config(&wide) && config(&wide) != config(&narrow));
    assert!(ok(&["run", s(&wide), "--verify-single"]).trim_end().ends_with("within the tolerance 5e-1: yes"));
    let outside = ok(&["run", s(&narrow)]);
    assert!(outside.trim_end().ends_with("within the tolerance 1e-12: NO"), "{outside}");
    fails(&["run", s(&narrow), "--verify-single"], "E_MODE_UNSUPPORTED");
    // not a number between 0 and 1, and the synchronous mode has no such criterion
    let none = dir.join("none");
    for value in ["tolerance=0", "tolerance=1", "tolerance=small"] {
        fails(&["partition", s(&heat), "--devices", s(&map), "--mode", "realtime", "--set", value, "-o", s(&none)], "E_BAD_INPUT");
    }
    fails(&["partition", s(&heat), "--devices", s(&map), "--set", "tolerance=0.1", "-o", s(&none)], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Nothing computed is nothing compared, in every way of running; and an agreement of zeros says what it is.
#[test]
fn a_run_without_steps_or_of_zeros_alone_does_not_claim_an_agreement() {
    let dir = scratch("nothing");
    let (heat, zero, stats) = (dir.join("heat.toml"), dir.join("zero.toml"), dir.join("stats.json"));
    std::fs::write(&heat, HEAT).unwrap();
    std::fs::write(&zero, format!("{HEAT}\n[initial]\npattern = \"zero\"\n")).unwrap();
    std::fs::write(dir.join("runtime.yaml"), "version: 1\n").unwrap();
    for mode in ["exact", "realtime"] {
        let out = dir.join(mode);
        ok(&["partition", s(&heat), "--devices", "2", "--mode", mode, "--set", "latency_factor=1", "-o", s(&out)]);
        let ran = ok(&["run", s(&out), "--steps", "0", "--verify-single", "--stats", s(&stats)]);
        assert!(ran.ends_with("no step was computed: there is nothing to compare\n") && !ran.contains("yes"), "{ran}");
        assert!(read(&stats).starts_with("{\"equal_to_single\":null"), "{}", read(&stats));
        if mode == "exact" {
            let ran = ok(&["run", s(&out), "--steps", "0", "--verify-single", "--runtime", s(&dir.join("runtime.yaml"))]);
            assert!(ran.ends_with("no step was computed: there is nothing to compare\n") && !ran.contains("yes"), "{ran}");
        }
        let out = dir.join(format!("{mode}-zero"));
        ok(&["partition", s(&zero), "--devices", "2", "--mode", mode, "--set", "latency_factor=1", "-o", s(&out)]);
        let ran = ok(&["run", s(&out), "--steps", "2", "--verify-single"]);
        assert!(ran.contains("every value is 0: that the runs agree proves nothing"), "{ran}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A setting that has no effect on this input is an error that names it.
#[test]
fn settings_without_effect_are_refused() {
    let dir = scratch("no-effect");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, HEAT).unwrap();
    let (out, none) = (dir.join("out"), dir.join("none"));
    for extra in [["--batch", "7"], ["--optimizer", "adam"]] {
        let e = fails(&["partition", s(&heat), "--devices", "2", extra[0], extra[1], "-o", s(&none)], "E_BAD_INPUT");
        assert!(e.contains(extra[0]) && !none.exists(), "{e}");
    }
    ok(&["partition", s(&heat), "--devices", "2", "-o", s(&out)]);
    for extra in [["--input-seed", "5"], ["--target-seed", "5"], ["--rate", "1/7"]] {
        let e = fails(&["run", s(&out), extra[0], extra[1]], "E_BAD_INPUT");
        assert!(e.contains(extra[0]), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A larger grid gets the rounds it needs without a setting, and says so; a number that is set stays.
#[test]
fn a_solve_on_a_larger_grid_converges_with_the_default_settings() {
    let dir = scratch("larger-grid");
    let (poisson, out) = (dir.join("poisson.toml"), dir.join("out"));
    std::fs::write(&poisson, "[problem]\nkind = \"poisson\"\ngrid = [160]\nspacing = 1\ndt = 1\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    for (devices, says) in [("1", "a plan over several devices has a coarse component"), ("3", "the coarse component of this plan can save")] {
        let printed = ok(&["partition", s(&poisson), "--devices", devices, "-o", s(&out)]);
        assert!(printed.contains("note: the largest number of rounds of the solve, 150000, is derived") && printed.contains(says), "{printed}");
        let plan = read(&out.join("plan.json"));
        assert!(plan.contains("\"max_rounds\":150000") && plan.contains("is derived from the grid and the tolerance"), "{plan}");
        ok(&["verify", s(&out)]);
        let ran = ok(&["run", s(&out)]);
        let rounds: u64 = ran.split(" iterations (").next().unwrap().rsplit(' ').next().unwrap().parse().unwrap();
        assert!(ran.contains("within the plan's tolerance: yes") && (devices != "1" || rounds > 10_000), "{ran}");
    }
    // rounds that are counted for a step may be as many as the solve can take
    ok(&["partition", s(&poisson), "--devices", "3", "--set", "solve_rounds=20000", "--fallback-plans", "never", "-o", s(&out)]);
    let printed = ok(&["partition", s(&poisson), "--devices", "3", "--set", "solve_max_exchanges=50", "-o", s(&out)]);
    assert!(!printed.contains("is derived") && read(&out.join("plan.json")).contains("\"max_rounds\":50"), "{printed}");
    fails(&["run", s(&out)], "E_MODE_UNSUPPORTED");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A solve that used up its iterations is not a success, whether or not it is compared with one device.
#[test]
fn a_solve_that_does_not_converge_is_an_error() {
    let dir = scratch("not-converged");
    let (poisson, few, stats) = (dir.join("poisson.toml"), dir.join("few"), dir.join("stats.json"));
    std::fs::write(&poisson, "[problem]\nkind = \"poisson\"\ngrid = [8, 8]\nspacing = 1\ndt = 1\nsteps = 1\n\n[coefficients]\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    std::fs::write(dir.join("runtime.yaml"), "version: 1\n").unwrap();
    ok(&["partition", s(&poisson), "--devices", "3", "--set", "solve_max_exchanges=5", "-o", s(&few)]);
    for more in [&["--stats", s(&stats)][..], &["--verify-single"], &["--runtime", s(&dir.join("runtime.yaml"))]] {
        let e = fails(&[&["run", s(&few)][..], more].concat(), "E_MODE_UNSUPPORTED");
        assert!(e.contains("did not reach the plan's tolerance"), "{e}");
    }
    // in f64 only rounds were missing, in either mode, and the error says so
    let late = dir.join("late");
    ok(&["partition", s(&poisson), "--devices", "3", "--mode", "realtime", "--set", "solve_max_exchanges=5", "-o", s(&late)]);
    for (out, mode, named) in [(&few, "exact", "the synchronous mode (`exact`) cannot"), (&late, "realtime", "mode realtime cannot")] {
        let e = fails(&["run", s(out)], "E_MODE_UNSUPPORTED");
        assert!(e.contains(named) && e.contains(&format!("\"mode\":\"{mode}\"")) && e.contains("split again with more than 5 rounds (--set solve_max_exchanges)") && !e.contains("f32"), "{e}");
    }
    // the statistics of what was run are there all the same
    assert!(read(&stats).contains("\"converged\":false"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The module of a part on a microcontroller is replaced by another one that exchanges in the same form, also one
/// made from another build of the solver; the other parts keep their files and hashes (REQ-OPS-2).
#[test]
fn a_microcontrollers_module_is_replaced_by_one_of_the_same_interface() {
    let dir = scratch("replace-module");
    let (heat, boards, out) = (dir.join("heat.toml"), dir.join("boards.yaml"), dir.join("out"));
    std::fs::write(&heat, HEAT).unwrap();
    std::fs::write(&boards, "networks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: mcu}\n  - {id: b, class: mcu}\n").unwrap();
    ok(&["partition", s(&heat), "--devices", s(&boards), "-o", s(&out)]);
    let module = |p: usize| out.join(format!("parts/part-000{p}.wasm"));
    let (first, second) = (std::fs::read(module(0)).unwrap(), std::fs::read(module(1)).unwrap());
    let replace = |bytes: &[u8]| {
        std::fs::write(dir.join("new.wasm"), bytes).unwrap();
        dyne(&["replace", s(&out), "--part", "1", "--artifact", s(&dir.join("new.wasm"))])
    };
    let refused = |bytes: &[u8], code: &str| {
        let (before, o) = (read(&out.join("plan.json")), replace(bytes));
        assert!(!o.status.success() && text(&o.stderr).contains(code), "{code}: {}", text(&o.stderr));
        assert!(read(&out.join("plan.json")) == before && std::fs::read(module(1)).unwrap() == second, "{code}");
    };
    // another part's module, no module, a module without a part's configuration, and one whose solver is damaged
    refused(&first, "E_INTERFACE_MISMATCH");
    refused(b"{}", "E_BAD_INPUT");
    refused(&second[..8], "E_BAD_INPUT");
    let step = second.windows(9).position(|w| w == b"dyne_step").expect("the solver's function");
    let mut damaged = second.clone();
    damaged[step] = b'x';
    refused(&damaged, "E_BAD_INPUT");
    // another build: a section with a note, which changes the bytes and not the function
    let other = [&second[..8], &[0, 5, 4, b'n', b'o', b't', b'e'], &second[8..]].concat();
    let plan = |out: &Path| dyne_split::plan::PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap();
    let before = plan(&out);
    let o = replace(&other);
    assert!(o.status.success() && text(&o.stdout).starts_with("part 1: parts/part-0001.wasm replaced"), "{}", text(&o.stderr));
    let after = plan(&out);
    assert_eq!(after.parts[0], before.parts[0]);
    assert_ne!(after.parts[1].artifact_sha256, before.parts[1].artifact_sha256);
    assert!(std::fs::read(module(0)).unwrap() == first && std::fs::read(module(1)).unwrap() == other);
    ok(&["verify", s(&out)]);
    // the two builds run together
    assert!(ok(&["run", s(&out), "--verify-single"]).contains("the parts' modules on simulated boards give the same values bit for bit: yes"));
    // a module of another coefficient is refused: both sides of a cut work out its flux, and would get different ones
    let warm = dir.join("warm");
    std::fs::write(&heat, HEAT.replace("alpha = 0.5", "alpha = 0.25")).unwrap();
    ok(&["partition", s(&heat), "--devices", s(&boards), "-o", s(&warm)]);
    let o = replace(&std::fs::read(warm.join("parts/part-0001.wasm")).unwrap());
    assert!(!o.status.success() && text(&o.stderr).contains("E_INTERFACE_MISMATCH"), "{}", text(&o.stderr));
    ok(&["verify", s(&out)]);
    ok(&["run", s(&out), "--verify-single"]);
    // the start values are the problem's: a module with another one is refused with the unit, also when it is put in by
    // hand with its hash
    let start = |name: &str, changed: Option<usize>| {
        let units = plan(&out).parts.iter().flat_map(|p| &p.units).map(|r| r.1 as usize + 1).max().unwrap();
        let bytes: Vec<u8> = (0..units).flat_map(|u| (if changed == Some(u) { 0.75f64 } else { 0.5 }).to_le_bytes()).collect();
        std::fs::write(dir.join("start.f64"), &bytes).unwrap();
        std::fs::write(&heat, format!("{HEAT}\n[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&bytes))).unwrap();
        let to = dir.join(name);
        ok(&["partition", s(&heat), "--devices", s(&boards), "-o", s(&to)]);
        to
    };
    let even = start("even", None);
    let unit = plan(&even).parts[1].units[0].0 as usize + 1;
    let uneven = start("uneven", Some(unit));
    let path = |out: &Path| out.join("parts/part-0001.wasm");
    let named = format!("\"expected\":{{\"start_value\":\"0.5\",\"unit\":{unit}}}");
    let e = fails(&["replace", s(&even), "--part", "1", "--artifact", s(&path(&uneven))], "E_INTERFACE_MISMATCH");
    assert!(e.contains(&named) && e.contains("0.75"), "{e}");
    let hash = |p: &Path| dyne_split::sha256::sha256_hex(&std::fs::read(p).unwrap());
    let changed = read(&even.join("plan.json")).replace(&hash(&path(&even)), &hash(&path(&uneven)));
    std::fs::write(even.join("plan.json"), changed).unwrap();
    std::fs::copy(path(&uneven), path(&even)).unwrap();
    let e = fails(&["verify", s(&even)], "E_PLAN_INVALID");
    assert!(e.contains(&format!("\\\"unit\\\":{unit}")), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A dense network's plan of the realtime mode runs (REQ-EX-2): every part goes on with the newest values, and the
/// result is compared with one device within the plan's tolerance.
#[test]
fn a_network_runs_in_real_time() {
    let dir = scratch("network-realtime");
    let map = |latency: &str| format!("networks:\n  - {{id: lan, kind: wired, latency_s: {latency}, devices: [a, b, c]}}\ndevices:\n  - {{id: a, class: cpu}}\n  - {{id: b, class: cpu}}\n  - {{id: c, class: cpu}}\n");
    let split = |name: &str, latency: &str| {
        let (devices, out) = (dir.join(format!("{name}.yaml")), dir.join(name));
        std::fs::write(&devices, map(latency)).unwrap();
        let said = ok(&["partition", MODEL, "--devices", s(&devices), "--mode", "realtime", "-o", s(&out)]);
        assert!(!said.contains("cannot run this plan"), "{said}");
        out
    };
    let sha = |text: &str| text.split("sha256 of the final values ").nth(1).unwrap()[..64].to_string();
    // in time: the values of the synchronous run, after one step per layer
    let exact = dir.join("exact");
    ok(&["partition", MODEL, "--devices", "3", "-o", s(&exact)]);
    let fast = ok(&["run", s(&split("fast", "0.001")), "--verify-single"]);
    assert!(fast.contains(" 0 late, ") && fast.contains("network: 3 layers, 3 steps"), "{fast}");
    assert_eq!(sha(&fast), sha(&ok(&["run", s(&exact)])));
    // every message late: too short a run is outside the tolerance and says so, the default length is inside it
    let slow = split("slow", "2.5");
    let short = dyne(&["run", s(&slow), "--steps", "3", "--verify-single"]);
    assert!(!short.status.success(), "{}", text(&short.stdout));
    let short = ok(&["run", s(&slow), "--steps", "3"]);
    assert!(short.trim_end().ends_with(": NO") && !short.contains(" 0 late, "), "{short}");
    let whole = ok(&["run", s(&slow), "--verify-single"]);
    assert!(whole.trim_end().ends_with(": yes") && !whole.contains(" 0 late, "), "{whole}");
    assert_eq!(sha(&whole), sha(&fast));
    // a network whose output is tiny against its input (1-1-1, weights 1 and 1e-6): an output that is not there yet is
    // not hidden by the units that are right
    let words = |x: &[u32]| x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let weights: Vec<u8> = [1.0f64, 0.0, 1e-6, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let tiny = dir.join("tiny.dynm");
    std::fs::write(&tiny, [b"DYNM".to_vec(), vec![1, 0, 0, 0], words(&[1, 2, 4, 0, 1, 1, 1, 0, 1, 1, 1, 0]), weights].concat()).unwrap();
    let split_tiny = |name: &str, latency: &str| {
        let (devices, out) = (dir.join(format!("{name}.yaml")), dir.join(name));
        std::fs::write(&devices, format!("networks:\n  - {{id: lan, kind: wired, latency_s: {latency}, devices: [a, b]}}\ndevices:\n  - {{id: a, class: cpu}}\n  - {{id: b, class: cpu}}\n")).unwrap();
        ok(&["partition", s(&tiny), "--devices", s(&devices), "--mode", "realtime", "-o", s(&out)]);
        out
    };
    let late = split_tiny("tiny", "1.5");
    for steps in ["1", "2"] {
        let said = ok(&["run", s(&late), "--steps", steps]);
        assert!(said.trim_end().ends_with(": NO") && said.contains("note: messages arrive up to 1 steps late"), "{said}");
        fails(&["run", s(&late), "--steps", steps, "--verify-single"], "E_MODE_UNSUPPORTED");
    }
    let said = ok(&["run", s(&late), "--verify-single"]);
    assert!(said.contains("network: 2 layers, 4 steps") && said.trim_end().ends_with(": yes") && !said.contains("note:"), "{said}");
    // a run nobody would wait for is not started without being asked for
    assert!(fails(&["run", s(&split_tiny("far", "10000000"))], "E_BAD_INPUT").contains("steps late, so the output needs"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What a user gets wrong most often is answered with what to do, in a line or two.
#[test]
fn likely_mistakes_are_answered_shortly() {
    let dir = scratch("mistakes");
    let (heat, map, out) = (dir.join("heat.toml"), dir.join("map.yaml"), dir.join("out"));
    std::fs::write(&heat, HEAT).unwrap();
    std::fs::write(&map, "devices:\n  - {id: a, class: cpu, memory_bytes: 8GB}\n").unwrap();
    for (args, said) in [
        (&["partition", s(&heat), "--device", "2", "-o", s(&out)][..], "(did you mean --devices?)"),
        (&["partion", s(&heat)][..], "(did you mean partition?)"),
        (&["colour"][..], "unknown command \\\"colour\\\"; `dyne --help`"),
        (&["run", s(&dir)][..], "it has no plan.json"),
        (&["verify", s(&heat)][..], "it has no plan.json"),
        (&["run"][..], "takes one output directory, and 0 were given"),
        (&[][..], "a command is missing: analyze, partition"),
        (&["partition", s(&heat), "--devices", s(&map), "-o", s(&out)][..], "a whole number of bytes, without a unit"),
    ] {
        let error = fails(args, "E_BAD_INPUT");
        assert!(error.contains(said) && error.len() < 700, "{args:?}: {error}");
    }
    // the help names every command on a line of its own and loses no word of the usage
    let help = commands::help_text();
    for command in ["analyze", "partition", "train", "resource", "run", "verify", "onnx-coverage", "replay", "replace"] {
        assert!(help.lines().any(|l| l.starts_with(&format!("dyne {command} "))), "{command}: {help}");
    }
    let words = |t: &str| -> Vec<String> { t.split_whitespace().filter(|w| !["dyne", "|"].contains(w)).map(str::to_string).collect() };
    let (own, conversion) = help.split_once("\nWithout --ai-mode, or with --ai-mode exact, dyne partition is model parallelism").unwrap();
    assert!(conversion.contains("deterministic does not give that guarantee") && conversion.contains("\nWith --ai-mode structure-native"));
    assert_eq!(words(own), words(commands::USAGE));
    assert!(conversion.contains("--representatives"), "{conversion}");
    // devices without a part are named, with the plan's reason
    std::fs::write(&map, "devices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    let said = ok(&["partition", s(&heat), "--devices", s(&map), "-o", s(&out)]);
    assert!(said.contains("note: Devices b get no part: no network joins them"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A second split into the same directory leaves nothing of the first that would be taken for its own, and takes away
/// nothing that Dyne did not write.
#[test]
fn a_second_split_into_a_directory_is_only_the_second() {
    let dir = scratch("again");
    let heat = dir.join("heat.toml");
    std::fs::write(&heat, "[problem]\nkind = \"heat\"\ngrid = [8]\nspacing = 1\ndt = 0.1\nsteps = 4\n\n[coefficients]\nalpha = 0.2\n").unwrap();
    let files = |out: &Path| {
        let mut all: Vec<(String, Vec<u8>)> = Vec::new();
        let mut open = vec![out.to_path_buf()];
        while let Some(d) = open.pop() {
            for e in std::fs::read_dir(d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    open.push(p);
                } else {
                    all.push((p.strip_prefix(out).unwrap().display().to_string().replace('\\', "/"), std::fs::read(&p).unwrap()));
                }
            }
        }
        all.sort();
        all
    };
    let plain = dir.join("plain");
    ok(&["partition", s(&heat), "--devices", "3", "-o", s(&plain)]);
    let firsts: [&[&str]; 3] = [
        &["--recovery", "rollback"],
        &["--set", "latency_factor=5", "--mode", "realtime"],
        &["--ai-mode", "structure-native", "--data-gen", "seed=1,count=16"],
    ];
    for (k, first) in firsts.iter().enumerate() {
        let out = dir.join(format!("out{k}"));
        ok(&[&["partition", s(&heat), "--devices", "3", "-o", s(&out)][..], first].concat());
        assert_ne!(files(&out), files(&plain));
        // a file of the reader's own stays
        std::fs::write(out.join("notes.md"), "mine").unwrap();
        ok(&["partition", s(&heat), "--devices", "3", "-o", s(&out)]);
        assert_eq!(read(&out.join("notes.md")), "mine");
        std::fs::remove_file(out.join("notes.md")).unwrap();
        assert_eq!(files(&out), files(&plain), "{first:?}");
        ok(&["verify", s(&out)]);
    }
    // the input of another split could be the reader's only copy: nothing is changed
    let out = dir.join("out0");
    std::fs::write(out.join("model.dynm"), "another input").unwrap();
    let before = files(&out);
    let e = fails(&["partition", s(&heat), "--devices", "2", "-o", s(&out)], "E_BAD_INPUT");
    assert!(e.contains("the input of another split"), "{e}");
    assert_eq!(files(&out), before);
    // and so could a folder in a directory without a plan
    let own = dir.join("own");
    std::fs::create_dir_all(own.join("parts")).unwrap();
    std::fs::write(own.join("parts/list.txt"), "mine").unwrap();
    let e = fails(&["partition", s(&heat), "--devices", "2", "-o", s(&own)], "E_BAD_INPUT");
    assert!(e.contains("not from a split"), "{e}");
    assert_eq!(files(&own), [("parts/list.txt".to_string(), b"mine".to_vec())]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `solve_rounds`: the plan counts so many rounds of an iterative solve per step, in its traffic, its networks' load, its
/// power and its deadline. With the number the run takes, the plan's interface traffic is what the run measures.
#[test]
fn the_rounds_of_a_solve_are_counted_as_often_as_the_setting_says() {
    use dyne_split::plan::PartitionPlan;
    use dyne_split::rational::Rational;
    let dir = scratch("rounds");
    let (poisson, map) = (dir.join("poisson.toml"), dir.join("device.yaml"));
    std::fs::write(&poisson, "[problem]\nkind = \"poisson\"\ngrid = [12, 12]\nspacing = 0.05\ndt = 1\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    let devices = |flops: u64| format!("networks:\n  - {{id: radio, kind: wireless, bandwidth_bps: 1000000, latency_s: 0.001, energy_j_per_bit: 0.000001, devices: [a, b, c]}}\ndevices:\n{}", ["a", "b", "c"].map(|d| format!("  - {{id: {d}, class: mcu, flops: {flops}, memory_bytes: 1000000}}\n")).concat());
    std::fs::write(&map, devices(1_000_000)).unwrap();
    let split = |name: &str, more: &[&str]| -> (std::path::PathBuf, PartitionPlan) {
        let out = dir.join(name);
        ok(&[&["partition", s(&poisson), "--devices", s(&map), "-o", s(&out)][..], more].concat());
        ok(&["verify", s(&out)]);
        let plan = PartitionPlan::from_json(&read(&out.join("plan.json"))).unwrap();
        assert_eq!(PartitionPlan::from_json(&plan.to_json()).unwrap(), plan);
        (out, plan)
    };
    let basis = |p: &PartitionPlan| p.decisions.iter().find(|d| d.rule == "REQ-TRAF-1").unwrap().evidence.clone();
    let (out, one) = split("one", &[]);
    assert!(one.solver.unwrap().counted_rounds.is_none() && basis(&one)[0].1 == "one_iteration_per_step");
    let stats = dir.join("stats.json");
    ok(&["run", s(&out), "--stats", s(&stats)]);
    let taken: u64 = between(&read(&stats), "\"iterations\":", ",").parse().unwrap();
    let (out, many) = split("many", &["--set", &format!("solve_rounds={taken}")]);
    assert_eq!(many.solver.unwrap().counted_rounds, Some(taken));
    let text = &many.decisions.iter().find(|d| d.rule == "REQ-TRAF-1").unwrap().text;
    assert!(text.contains("estimated step time are those of one round") && text.contains("latency is compared with the time scale of a whole step"), "{text}");
    assert_eq!((basis(&many)[0].1.as_str(), basis(&many)[1].1.clone()), ("counted_rounds_per_step", taken.to_string()));
    // the same parts and exchanges, and `taken` times as much of them per second
    let times = |x: Rational| x.checked_mul(Rational::from_int(taken)).unwrap();
    assert_eq!(many.parts, one.parts);
    assert_eq!((many.traffic.total.interface, many.traffic.total.summary), (times(one.traffic.total.interface), times(one.traffic.total.summary)));
    assert!(one.networks[0].load_bps > 0 && many.networks[0].load_bps.abs_diff(taken * one.networks[0].load_bps) <= taken);
    for (m, o) in many.interfaces.iter().zip(&one.interfaces) {
        assert_eq!((m.exchange, m.bytes, m.power_w), (o.exchange, o.bytes, times(o.power_w)));
    }
    ok(&["run", s(&out), "--stats", s(&stats)]);
    let total = format!("\"interface\":\"{}\"", many.traffic.total.interface.text());
    assert!(between(&read(&stats), "\"traffic\":", ",\"values\":").contains(&total), "{total}: {}", read(&stats));
    // without the file of the settings the plan is checked by what it says itself
    std::fs::remove_file(out.join("settings.txt")).unwrap();
    ok(&["verify", s(&out)]);
    // the power budget, and in realtime mode the deadline (given, or a step) and the network, count the rounds
    let refused = |more: &[&str], code: &str| fails(&[&["partition", s(&poisson), "--devices", s(&map), "-o", s(&dir.join("none"))][..], more].concat(), code);
    let budget = format!("power_budget_w={}", one.interfaces.iter().map(|i| i.power_w.to_f64()).sum::<f64>() * 2.0);
    split("budget", &["--set", &budget]);
    refused(&["--set", &budget, "--set", "solve_rounds=1000"], "E_INFEASIBLE_POWER");
    std::fs::write(&map, devices(20_000)).unwrap();
    let realtime = ["--mode", "realtime", "--set", "latency_factor=1"];
    split("realtime", &[&realtime[..], &["--set", "solve_rounds=10"]].concat());
    split("deadline", &[&realtime[..], &["--set", "solve_rounds=10", "--set", "deadline_s=1"]].concat());
    for more in [&["--set", "solve_rounds=1000"][..], &["--set", "solve_rounds=1000", "--set", "deadline_s=1"]] {
        assert!(refused(&[&realtime[..], more].concat(), "E_INFEASIBLE_COMPUTE").contains("1000 rounds"));
    }
    // more than the solve may take, none, and a problem that is not solved by iteration
    refused(&["--set", "solve_rounds=10001"], "E_BAD_INPUT");
    refused(&["--set", "solve_rounds=0"], "E_BAD_INPUT");
    std::fs::write(&poisson, HEAT).unwrap();
    refused(&["--set", "solve_rounds=3"], "E_BAD_INPUT");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The command is a wrapper: for the default, `always` and `never`, and with self-healing, its plan and its
/// plans for the loss of a device are byte for byte those of the library's function with the same settings.
#[test]
fn the_command_writes_the_plan_of_the_librarys_split() {
    let dir = scratch("library-plan");
    let (heat, graph, map) = (dir.join("heat.toml"), dir.join("heat.dcg"), dir.join("device.yaml"));
    std::fs::write(&heat, HEAT).unwrap();
    std::fs::write(&map, MAP).unwrap();
    let layer = |n_in, n_out, act| dense_files::Layer { n_in, n_out, form: dense_files::Form::MatMul, bias: true, act };
    let onnx = dense_files::write_model(&dir.join("in"), "net.onnx", &[layer(16, 24, Some("Relu")), layer(24, 5, None)], false, 9, dense_files::Place::External { file: "net.bin", pad: 0 });
    ok(&["analyze", s(&heat), "-o", s(&graph)]);
    let devices = DeviceMapInput::from_yaml(MAP).unwrap();
    let healing = dyne_split::heal_cmd::heal_of(Some("rollback"), Some(7), None, false, false).unwrap();
    for (k, input) in [s(&heat), MODEL, s(&onnx), s(&graph)].into_iter().enumerate() {
        for (n, (more, heal, fallback_plans)) in [
            (&[][..], None, None),
            (&["--fallback-plans", "always"][..], None, Some(true)),
            (&["--fallback-plans", "never"][..], None, Some(false)),
            (&["--recovery", "rollback", "--checkpoint-interval", "7"][..], healing.clone(), None),
        ]
        .into_iter()
        .enumerate()
        .filter(|&(n, _)| k == 0 || n < 3)
        {
            let out = dir.join(format!("out-{k}-{n}"));
            let o = as_typed(&[&["partition", input, "--devices", s(&map), "-o", s(&out)][..], more].concat());
            assert!(o.status.success(), "{input} {more:?}: {}", text(&o.stderr));
            let settings = PartitionSettings { heal, fallback_plans, ..PartitionSettings::default() };
            let read_input = settings.read_input(Path::new(input)).unwrap();
            let part = commands::partition(&read_input, &devices, &settings).unwrap();
            assert_eq!(part.plan.to_json(), read(&out.join("plan.json")), "{input} {more:?}");
            assert_eq!(part.fallback_files.is_empty(), fallback_plans == Some(false), "{input} {more:?}");
            // (`healing.yaml` also keeps the options of the command)
            for (name, bytes) in part.fallback_files.iter().filter(|f| f.0 != "healing.yaml") {
                assert_eq!(bytes, &std::fs::read(out.join(name)).unwrap(), "{input} {more:?}: {name}");
            }
            assert!(part.plan.fallbacks.iter().all(|(_, path)| part.fallback_files.iter().any(|(name, _)| name == path)));
            // and the library writes them as well
            let again = dir.join("again");
            commands::write_output(&again, &read_input, &devices, &part).unwrap();
            ok(&["verify", s(&again)]);
            for (_, path) in &part.plan.fallbacks {
                assert_eq!(read(&again.join(path)), read(&out.join(path)));
            }
            std::fs::remove_dir_all(&again).unwrap();
        }
    }
    // a copy of the global component, which the graph names, is placed with the split's own tables
    let (chain, own) = (dir.join("chain.dcg"), dir.join("chain"));
    let free = ["a", "b", "c"].iter().fold(chain_with_a_global_unit(), |g, d| g.replace(&format!("\"pin\":\"{d}\""), "\"pin\":null"));
    std::fs::write(&chain, free).unwrap();
    let o = as_typed(&["partition", s(&chain), "--devices", "4", "--global-replica", "--allow-no-fallback", "-o", s(&own)]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let settings = PartitionSettings { heal: dyne_split::heal_cmd::heal_of(None, None, None, true, true).unwrap(), ..PartitionSettings::default() };
    let part = commands::partition(&Input::read(&chain).unwrap(), &DeviceMapInput::from_nodes(4).unwrap(), &settings).unwrap();
    assert_eq!(part.plan.to_json(), read(&own.join("plan.json")));
    assert!(part.plan.global.as_ref().unwrap().replica.is_some());
    // above 100 devices nothing is made without being asked, and the plan says so
    let part = commands::partition(&Input::read(&heat).unwrap(), &DeviceMapInput::from_nodes(101).unwrap(), &PartitionSettings::default()).unwrap();
    assert!(part.plan.fallbacks.is_empty() && part.fallback_files.is_empty());
    assert!(part.plan.to_json().contains("no fallback plans were made beforehand (101 devices"));
    std::fs::remove_dir_all(&dir).unwrap();
}
