//! Suspended units (issue #561): a unit no alive device can take is left out of the split, its neighbours go on
//! with the last values, and it is taken up again when a device that can take it is back.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::clock::MockClock;
use dyne_split::commands::{partition, Input, PartitionSettings};
use dyne_split::coupling::{Coupling, CouplingGraph, Field, Kind, Reach, Timescale, Unit};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::heal::{partition_with_fallbacks, HealSettings, Recovery};
use dyne_split::heal_run::{CountingStepper, HealRun, Progress};
use dyne_split::matching::Demand;
use dyne_split::rational::Rational;

/// A chain of twelve units; unit 0 reads a thermometer directly, unit 11 is wired to device `c`.
fn chain() -> CouplingGraph {
    let rate = Rational::new(100, 1).unwrap();
    let mut units: Vec<Unit> = (0..12).map(|u| Unit::new(u, 0, 100, 64, rate)).collect();
    units[0].sensor = Some("thermometer".to_string());
    units[11].pin = Some("c".to_string());
    let mut couplings = Vec::new();
    for u in 0..11u64 {
        for (a, b) in [(u, u + 1), (u + 1, u)] {
            couplings.push(Coupling::new(a, b, Rational::new(1, 4).unwrap(), Timescale::Seconds(Rational::new(1, 100).unwrap()), Kind::Info, 8));
        }
    }
    CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap()
}

fn map(sensor_on_a: bool) -> String {
    format!(
        "networks:\n  - {{id: cable, kind: wired, devices: [a, b, c]}}\ndevices:\n  - {{id: a, class: cpu{}}}\n  - {{id: b, class: cpu}}\n  - {{id: c, class: cpu}}\n",
        if sensor_on_a { ", sensors: [thermometer]" } else { "" }
    )
}

#[test]
fn a_first_split_leaves_units_out_only_when_asked() {
    let input = Input::Graph { graph: chain() };
    let devices = DeviceMapInput::from_yaml(&map(false)).unwrap();
    let settings = PartitionSettings::default();
    let heal = HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, ..HealSettings::default() };
    // nobody has a thermometer: the usual error
    let e = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap_err();
    assert_eq!(e.code.as_str(), "E_NO_SENSOR_DEVICE");
    // asked: unit 0 is suspended, the others are split as usual
    let allow = HealSettings { allow_suspended: true, ..heal.clone() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &allow).unwrap();
    let plan = &prepared.partitioned.plan;
    assert_eq!(plan.suspended.len(), 1);
    assert_eq!((plan.suspended[0].0, plan.suspended[0].1.as_str()), (0, "sensor"));
    assert_eq!(prepared.suspended.len(), 1);
    let placed: Vec<u64> = plan.parts.iter().flat_map(|p| p.units.iter().flat_map(|&(a, b)| a..=b)).collect();
    let mut sorted = placed.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (1..12).collect::<Vec<u64>>());
    // unit 11 is where it is wired
    assert!(plan.parts.iter().any(|p| p.device == "c" && p.units.iter().any(|&(a, b)| a <= 11 && 11 <= b)));
    assert!(plan.decisions.iter().any(|d| d.rule == "W_DEGRADED" && d.evidence.contains(&("suspended_units".to_string(), "0".to_string()))));
    let text = plan.to_json();
    assert!(text.contains("\"suspended\":[{\"unit\":0,\"reason\":\"sensor\","), "{text}");
    assert_eq!(&dyne_split::plan::PartitionPlan::from_json(&text).unwrap(), plan);
    // the table a runtime follows: the suspended unit sits on one more part that exchanges nothing
    let table = dyne_split::suspend::exchange_table(plan, &Demand::from_graph(&chain())).unwrap();
    assert_eq!(table.parts, plan.parts.len() + 1);
    assert_eq!(table.part[0], plan.parts.len());
    assert!(table.flows.iter().all(|f| !f.units.contains(&0) && f.from < plan.parts.len() && f.to < plan.parts.len()));
    // the plan of the device map where a has the thermometer has nothing suspended
    let with = DeviceMapInput::from_yaml(&map(true)).unwrap();
    assert!(partition_with_fallbacks(&input, &with, &settings, &allow).unwrap().partitioned.plan.suspended.is_empty());
}

#[test]
fn a_unit_whose_device_is_lost_waits_and_is_taken_up_again() {
    let graph = chain();
    let input = Input::Graph { graph: graph.clone() };
    let devices = DeviceMapInput::from_yaml(&map(true)).unwrap();
    let settings = PartitionSettings::default();
    let heal = HealSettings { allow_no_fallback: true, checkpoint_interval: 5, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    assert!(prepared.partitioned.plan.suspended.is_empty());
    // without suspension, c (unit 11 is wired to it) and a (the only thermometer) have no fallback plan
    let single: Vec<&str> = prepared.single_points.iter().map(|s| s.device.as_str()).collect();
    assert_eq!(single, ["a", "c"]);
    let clock = MockClock::new();
    let stepper = CountingStepper::new(&Demand::from_graph(&graph)).unwrap();
    let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), Box::new(|d| partition(&input, d, &settings)))
        .unwrap()
        .with_suspension(graph.clone(), Box::new(|g, d| partition(&Input::Graph { graph: g.clone() }, d, &settings)));
    let go = |run: &mut HealRun<MockClock, CountingStepper>, until: u64| {
        let mut rounds = 0;
        while run.next_step() < until {
            let _: Progress = run.step().unwrap();
            clock.advance_ms(10);
            rounds += 1;
            assert!(rounds < 5_000, "the run never went on");
        }
    };
    go(&mut run, 12);
    run.lose("c");
    go(&mut run, 40);
    // unit 11 is suspended; everything else was computed for every step
    assert_eq!(run.plan().suspended.len(), 1);
    assert_eq!((run.plan().suspended[0].0, run.plan().suspended[0].1.as_str()), (11, "pinned"));
    assert!(run.plan().parts.iter().all(|p| p.device != "c"));
    let state = run.state().to_vec();
    assert!(state[..11].iter().all(|&x| x == 40.0), "{state:?}");
    let stopped_at = state[11];
    assert!(stopped_at <= 12.0, "{state:?}");
    let open = run.stats().degraded.iter().find(|d| d.reason == "suspended").unwrap().clone();
    assert_eq!((open.until_step, open.units.clone()), (None, vec![11]));
    assert!(run.stats().warnings.iter().any(|w| w.code == "W_DEGRADED"));
    // c is back: unit 11 goes on from where it stopped, and the degraded stretch ends
    run.bring_back("c");
    go(&mut run, 70);
    assert!(run.plan().suspended.is_empty());
    assert!(run.plan().parts.iter().any(|p| p.device == "c"));
    let (stats, _, state) = run.finish();
    assert!(state[..11].iter().all(|&x| x == 70.0), "{state:?}");
    assert!(state[11] > stopped_at && state[11] < 70.0, "{state:?}");
    let closed = stats.degraded.iter().find(|d| d.reason == "suspended").unwrap();
    assert!(closed.until_step.is_some_and(|s| s > open.from_step));
    let causes: Vec<&str> = stats.switches.iter().filter(|s| s.changed).map(|s| s.cause.name()).collect();
    assert_eq!(causes, ["device_lost", "device_returned"]);
}

#[test]
fn the_command_leaves_units_out_with_allow_suspended() {
    let dir = std::env::temp_dir().join(format!("dyne-suspend-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("chain.dcg"), dyne_split::dcg::to_text(&chain())).unwrap();
    std::fs::write(dir.join("device.yaml"), map(false)).unwrap();
    let dyne = |args: &[&str]| std::process::Command::new(env!("CARGO_BIN_EXE_dyne")).current_dir(&dir).args(args).output().unwrap();
    let o = dyne(&["partition", "chain.dcg", "--devices", "device.yaml", "-o", "out"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("E_NO_SENSOR_DEVICE"));
    let o = dyne(&["partition", "chain.dcg", "--devices", "device.yaml", "-o", "out", "--allow-suspended"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    // the warning is on standard error, the units are in the plan
    assert!(String::from_utf8_lossy(&o.stderr).contains("\"code\":\"W_DEGRADED\""));
    let plan = std::fs::read_to_string(dir.join("out/plan.json")).unwrap();
    assert!(plan.contains("\"suspended\":[{\"unit\":0,\"reason\":\"sensor\","), "{plan}");
    // the plan is checked like any other
    let o = dyne(&["verify", "out"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A device that is observed in another zone is used where it is: a unit that needs a sensor of its old zone
/// waits, and goes on when the device is back.
#[test]
fn a_remade_plan_uses_where_a_device_was_observed() {
    use dyne_split::keeper::Heartbeat;
    let mut graph_units = chain();
    // unit 0's thermometer must be in the hall
    let mut units = graph_units.units().to_vec();
    units[0].zone = Some("hall".to_string());
    graph_units = CouplingGraph::new(graph_units.fields().to_vec(), units, graph_units.couplings().to_vec()).unwrap();
    let graph = graph_units;
    let input = Input::Graph { graph: graph.clone() };
    let yaml = map(true).replace("sensors: [thermometer]", "sensors: [thermometer], zone: hall");
    let devices = DeviceMapInput::from_yaml(&yaml).unwrap();
    let settings = PartitionSettings::default();
    let heal = HealSettings { allow_no_fallback: true, recovery: Some(Recovery::None), ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    assert!(prepared.partitioned.plan.parts.iter().any(|p| p.device == "a" && p.units.first().is_some_and(|r| r.0 == 0)));
    let clock = MockClock::new();
    let stepper = CountingStepper::new(&Demand::from_graph(&graph)).unwrap();
    let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), Box::new(|d| partition(&input, d, &settings)))
        .unwrap()
        .with_suspension(graph.clone(), Box::new(|g, d| partition(&Input::Graph { graph: g.clone() }, d, &settings)));
    let go = |run: &mut HealRun<MockClock, CountingStepper>, until: u64| {
        while run.next_step() < until {
            run.step().unwrap();
            clock.advance_ms(10);
        }
    };
    go(&mut run, 10);
    run.heartbeat_from("a", &Heartbeat { pos: None, zone: Some("lab".to_string()) }).unwrap();
    go(&mut run, 30);
    assert_eq!(run.keeper().resource().revision, 2);
    assert_eq!(run.plan().suspended.iter().map(|s| (s.0, s.1.as_str())).collect::<Vec<_>>(), [(0, "sensor")]);
    assert!(run.stats().switches.iter().any(|s| s.changed && s.cause.name() == "device_moved"));
    let stopped = run.state()[0];
    assert!(stopped <= 11.0);
    run.heartbeat_from("a", &Heartbeat { pos: None, zone: Some("hall".to_string()) }).unwrap();
    go(&mut run, 50);
    assert!(run.plan().suspended.is_empty());
    assert!(run.state()[0] > stopped);
    assert_eq!(run.state()[5], 50.0);
}

/// A device that holds the global component and no part: losing it is degraded operation, not a stop.
#[test]
fn losing_the_device_of_the_global_component_alone_is_degraded_not_a_failure() {
    use dyne_split::coupling::FieldRole;
    let rate = Rational::new(100, 1).unwrap();
    let mut units: Vec<Unit> = (0..8).map(|u| Unit::new(u, 0, 100, 64, rate)).collect();
    // one unit of a field with the role global, too heavy for anything but the cloud
    units.push(Unit::new(8, 1, 5_000_000_000, 64, rate));
    let mut couplings = Vec::new();
    for u in 0..7u64 {
        for (a, b) in [(u, u + 1), (u + 1, u)] {
            couplings.push(Coupling::new(a, b, Rational::new(1, 4).unwrap(), Timescale::Seconds(Rational::new(1, 100).unwrap()), Kind::Info, 8));
        }
    }
    let mut global = Field::new(1, Reach::Finite { hops: 1 });
    global.role = FieldRole::Global;
    let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 }), global], units, couplings).unwrap();
    let input = Input::Graph { graph };
    let yaml = "networks:\n  - {id: cable, kind: wired, devices: [a, b, far]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: far, class: gpu, location: cloud}\n";
    let devices = DeviceMapInput::from_yaml(yaml).unwrap();
    let mut settings = PartitionSettings::default();
    settings.matcher.parts = dyne_split::matching::Parts::Auto;
    // a step must be done in a hundredth of a second: only the cloud device is fast enough for the global unit
    settings.mode = "realtime".to_string();
    settings.set("deadline_s", "0.01").unwrap();
    let heal = HealSettings { recovery: Some(Recovery::None), ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let plan = &prepared.partitioned.plan;
    // the global unit is a part of its own on the cloud device
    assert!(plan.parts.iter().any(|p| p.device == "far" && p.units == [(8, 8)]), "{}", plan.to_json());
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "far").expect("a fallback plan for the cloud device");
    let fp = &f.partitioned.plan;
    // the other parts as they are; the global unit waits
    assert!(fp.parts.iter().all(|p| p.device != "far"));
    assert_eq!(fp.parts.iter().map(|p| p.units.clone()).collect::<Vec<_>>(), plan.parts.iter().filter(|p| p.device != "far").map(|p| p.units.clone()).collect::<Vec<_>>());
    assert_eq!(fp.suspended.iter().map(|s| (s.0, s.1.as_str())).collect::<Vec<_>>(), [(8, "global")]);
    assert!(fp.decisions.iter().any(|d| d.rule == "W_DEGRADED" && d.evidence.contains(&("global_component".to_string(), "lost".to_string()))));
    assert!(prepared.single_points.is_empty());
    // a device with ordinary units gets an ordinary fallback plan: nothing waits
    let other = prepared.fallbacks.iter().find(|f| f.failed_device == "a").unwrap();
    assert!(other.partitioned.plan.suspended.is_empty());
    assert!(other.partitioned.plan.parts.iter().all(|p| p.device != "a"));
}
