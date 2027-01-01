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
    run.heartbeat_from("a", &Heartbeat { zone: Some("lab".to_string()), ..Heartbeat::default() }).unwrap();
    go(&mut run, 30);
    assert_eq!(run.keeper().resource().revision, 2);
    assert_eq!(run.plan().suspended.iter().map(|s| (s.0, s.1.as_str())).collect::<Vec<_>>(), [(0, "sensor")]);
    assert!(run.stats().switches.iter().any(|s| s.changed && s.cause.name() == "device_moved"));
    let stopped = run.state()[0];
    assert!(stopped <= 11.0);
    run.heartbeat_from("a", &Heartbeat { zone: Some("hall".to_string()), ..Heartbeat::default() }).unwrap();
    go(&mut run, 50);
    assert!(run.plan().suspended.is_empty());
    assert!(run.state()[0] > stopped);
    assert_eq!(run.state()[5], 50.0);
}

/// A chain of eight units, its ends wired to `a` and `b`, and a ninth unit: a field with the role global that
/// the chain's ends feed and read. Only the cloud device has the memory for it.
fn with_a_global_unit() -> CouplingGraph {
    use dyne_split::coupling::FieldRole;
    let rate = Rational::new(100, 1).unwrap();
    let mut units: Vec<Unit> = (0..8).map(|u| Unit::new(u, 0, 100, 64, rate)).collect();
    units[0].pin = Some("a".to_string());
    units[7].pin = Some("b".to_string());
    units.push(Unit::new(8, 1, 100, 1_000_000_000, rate));
    let mut pairs: Vec<(u64, u64)> = (0..7).map(|u| (u, u + 1)).collect();
    pairs.extend([(0, 8), (7, 8)]);
    let info = |a, b| Coupling::new(a, b, Rational::new(1, 4).unwrap(), Timescale::Seconds(Rational::new(1, 100).unwrap()), Kind::Info, 8);
    let couplings = pairs.iter().flat_map(|&(a, b)| [info(a, b), info(b, a)]).collect();
    let mut global = Field::new(1, Reach::Finite { hops: 1 });
    global.role = FieldRole::Global;
    CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 }), global], units, couplings).unwrap()
}

/// With a copy on a second device, the global unit goes on in every step when the component's device is lost, and so
/// does everything that reads it; the next plan has the component on the copy's device.
#[test]
fn a_copy_of_the_global_component_goes_on_with_its_units() {
    let graph = with_a_global_unit();
    let input = Input::Graph { graph: graph.clone() };
    let yaml = "networks:\n  - {id: cable, kind: wired, devices: [a, b, big, spare]}\ndevices:\n  - {id: a, class: cpu, memory_bytes: 1000000}\n  - {id: b, class: cpu, memory_bytes: 1000000}\n  - {id: big, class: gpu}\n  - {id: spare, class: gpu}\n";
    let devices = DeviceMapInput::from_yaml(yaml).unwrap();
    let mut settings = PartitionSettings::default();
    settings.matcher.parts = dyne_split::matching::Parts::Auto;
    let heal = HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, global_replica: true, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let plan = prepared.partitioned.plan.clone();
    let global = plan.global.clone().expect("a global component");
    let copy = global.replica.clone().expect("a copy").device;
    assert!([global.device.as_str(), copy.as_str()].iter().all(|d| ["big", "spare"].contains(d)) && global.device != copy);
    assert!(plan.parts.iter().all(|p| p.device != global.device));
    let clock = MockClock::new();
    let stepper = CountingStepper::new(&Demand::from_graph(&graph)).unwrap();
    let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), Box::new(|d| partition(&input, d, &settings))).unwrap();
    let (mut rounds, mut computed) = (0, 0);
    while run.next_step() < 100 {
        if run.next_step() == 20 {
            run.lose(&global.device);
        }
        computed += u32::from(matches!(run.step().unwrap(), dyne_split::heal_run::Progress::Computed(_)));
        clock.advance_ms(10);
        rounds += 1;
    }
    // one round is the switch; no round waits, and every unit took part in every step
    assert_eq!((rounds, computed), (101, 100));
    assert!(run.state().iter().all(|&x| x == 100.0), "{:?}", run.state());
    assert_eq!(run.plan().global.as_ref().map(|g| g.device.as_str()), Some(copy.as_str()));
    assert!(run.stats().degraded.is_empty(), "{:?}", run.stats().degraded);
}

/// Losing the device of the global component is degraded operation, not a stop: the parts go on without it, and
/// it is taken up again when the device is back.
#[test]
fn losing_the_global_component_is_degraded_operation_and_ends_when_the_device_is_back() {
    let graph = with_a_global_unit();
    let input = Input::Graph { graph: graph.clone() };
    let yaml = "networks:\n  - {id: cable, kind: wired, devices: [a, b, far]}\ndevices:\n  - {id: a, class: cpu, memory_bytes: 1000000}\n  - {id: b, class: cpu, memory_bytes: 1000000}\n  - {id: far, class: gpu, location: cloud}\n";
    let devices = DeviceMapInput::from_yaml(yaml).unwrap();
    let mut settings = PartitionSettings::default();
    settings.matcher.parts = dyne_split::matching::Parts::Auto;
    // (a and b hold a wired unit each, so their loss has no plan; the cloud device's has)
    let heal = HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let plan = prepared.partitioned.plan.clone();
    let global = plan.global.as_ref().expect("a global component");
    assert_eq!((global.device.as_str(), global.units.as_slice()), ("far", &[(8, 8)][..]));
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "far").unwrap_or_else(|| panic!("{:?}", prepared.single_points));
    let without = &f.partitioned.plan;
    assert_eq!(without.parts, plan.parts);
    assert!(without.global.is_none() && without.global_lost());
    assert_eq!(without.suspended.iter().map(|s| (s.0, s.1.as_str())).collect::<Vec<_>>(), [(8, "global")]);
    // the structure is what it was; the plan passes the ordinary check and survives its file
    assert_eq!((without.kind.as_str(), without.structure_native), (plan.kind.as_str(), plan.structure_native));
    without.verify(&f.partitioned.demand).unwrap();
    assert_eq!(&dyne_split::plan::PartitionPlan::from_json(&without.to_json()).unwrap(), without);
    // nothing goes to the lost device any more, and it is not counted
    assert!(plan.traffic.total.summary > Rational::ZERO && without.traffic.total.summary == Rational::ZERO);
    assert!(without.networks[0].load_bps < plan.networks[0].load_bps);
    // a plan that merely lacks its global component does not pass
    let mut wrong = plan.clone();
    wrong.global = None;
    assert!(wrong.verify(&f.partitioned.demand).is_err());

    let clock = MockClock::new();
    let stepper = CountingStepper::new(&Demand::from_graph(&graph)).unwrap();
    let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), Box::new(|d| partition(&input, d, &settings))).unwrap();
    let go = |run: &mut HealRun<MockClock, CountingStepper>, until: u64| {
        while run.next_step() < until {
            run.step().unwrap();
            clock.advance_ms(10);
        }
    };
    go(&mut run, 10);
    // what was sent is what the plan says, in every class
    let sent = run.traffic(None).unwrap();
    assert!(!sent.total.summary.is_zero());
    assert_eq!((sent.total.interface, sent.total.summary), (plan.traffic.total.interface, plan.traffic.total.summary));
    // with every device there, the global unit is computed like the others
    assert!(run.state().iter().all(|&x| x == 10.0), "{:?}", run.state());
    run.lose("far");
    go(&mut run, 60);
    assert!(run.plan().global_lost());
    // its own unit's value of step 10 went with the device; the parts had got the one of the step before
    assert!(run.state()[..8].iter().all(|&x| x == 60.0) && run.state()[8] == 9.0, "{:?}", run.state());
    assert!(run.stats().warnings.iter().any(|w| w.code == "W_DEGRADED" && w.message.contains("state of the global component went with its device")));
    assert!(run.stats().rollbacks.is_empty());
    assert!(run.stats().degraded.iter().any(|d| d.reason == "no_global" && d.until_step.is_none()));
    run.bring_back("far");
    go(&mut run, 100);
    assert_eq!(run.plan().global.as_ref().map(|g| g.device.as_str()), Some("far"));
    assert!(run.state()[8] > 10.0 && run.state()[0] == 100.0, "{:?}", run.state());
    assert!(run.stats().degraded.iter().all(|d| d.until_step.is_some()), "{:?}", run.stats().degraded);
}

/// A device that holds the global component and no part, and a chain that no rule ties to a device. The way to the
/// cloud device takes 5 ms, and the chain's couplings matter within 10 ms: too fast for the cloud (it needs ten
/// times the latency), so the chain stays on site; only the cloud device has the memory for the global unit.
#[test]
fn losing_the_device_of_the_global_component_alone_is_degraded_not_a_failure() {
    let mut units = with_a_global_unit().units().to_vec();
    units.iter_mut().for_each(|u| u.pin = None);
    let graph = CouplingGraph::new(with_a_global_unit().fields().to_vec(), units, with_a_global_unit().couplings().to_vec()).unwrap();
    let input = Input::Graph { graph };
    let yaml = "networks:\n  - {id: cable, kind: wired, devices: [a, b]}\n  - {id: uplink, kind: wired, latency_s: 0.005, devices: [a, b, far]}\ndevices:\n  - {id: a, class: cpu, memory_bytes: 1000000}\n  - {id: b, class: cpu, memory_bytes: 1000000}\n  - {id: far, class: gpu, location: cloud}\n";
    let devices = DeviceMapInput::from_yaml(yaml).unwrap();
    let mut settings = PartitionSettings::default();
    settings.matcher.parts = dyne_split::matching::Parts::Auto;
    let heal = HealSettings { recovery: Some(Recovery::None), ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let plan = &prepared.partitioned.plan;
    // the cloud device holds the global unit and nothing else
    assert_eq!(plan.global.as_ref().map(|g| (g.device.as_str(), g.units.clone())), Some(("far", vec![(8, 8)])), "{}", plan.to_json());
    assert!(plan.parts.iter().all(|p| p.device != "far"));
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "far").expect("a fallback plan for the cloud device");
    let fp = &f.partitioned.plan;
    // the parts as they are; the global unit waits
    assert!(fp.parts.iter().all(|p| p.device != "far"));
    assert_eq!(fp.parts.iter().map(|p| p.units.clone()).collect::<Vec<_>>(), plan.parts.iter().map(|p| p.units.clone()).collect::<Vec<_>>());
    assert_eq!(fp.suspended.iter().map(|s| (s.0, s.1.as_str())).collect::<Vec<_>>(), [(8, "global")]);
    assert!(fp.decisions.iter().any(|d| d.rule == "W_DEGRADED" && d.evidence.contains(&("global_component".to_string(), "lost".to_string()))));
    assert!(prepared.single_points.is_empty());
    // a device with ordinary units gets an ordinary fallback plan: nothing waits
    let other = prepared.fallbacks.iter().find(|f| f.failed_device == "a").unwrap();
    assert!(other.partitioned.plan.suspended.is_empty());
    assert!(other.partitioned.plan.parts.iter().all(|p| p.device != "a"));
}

/// The device of the global component also holds a part: its units move, the global units wait.
#[test]
fn losing_the_global_components_device_with_a_part_moves_the_part() {
    let mut units = with_a_global_unit().units().to_vec();
    // the chain is free: the plan for all devices puts it on the fastest, the cloud device
    units.iter_mut().for_each(|u| u.pin = None);
    let graph = CouplingGraph::new(with_a_global_unit().fields().to_vec(), units, with_a_global_unit().couplings().to_vec()).unwrap();
    let input = Input::Graph { graph };
    let devices = DeviceMapInput::from_yaml("networks:\n  - {id: cable, kind: wired, devices: [a, far]}\ndevices:\n  - {id: a, class: cpu, memory_bytes: 1000000}\n  - {id: far, class: gpu, location: cloud}\n").unwrap();
    let mut settings = PartitionSettings::default();
    settings.matcher.parts = dyne_split::matching::Parts::Auto;
    let heal = HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let plan = &prepared.partitioned.plan;
    assert!(plan.parts.iter().any(|p| p.device == "far") && plan.global.as_ref().is_some_and(|g| g.device == "far"), "{}", plan.to_json());
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "far").unwrap_or_else(|| panic!("{:?}", prepared.single_points));
    let without = &f.partitioned.plan;
    assert!(without.global_lost());
    assert_eq!(without.parts.iter().map(|p| (p.device.as_str(), p.units.clone())).collect::<Vec<_>>(), [("a", vec![(0, 7)])]);
    assert_eq!(without.kind, plan.kind);
    without.verify(&f.partitioned.demand).unwrap();
}

/// A site with a gateway and a way to the cloud, and a robot that is not there. The first split suspends the
/// robot's units and nothing else, and the slow, heavy unit is where it is when the robot is there: in the cloud.
#[test]
fn an_absent_robot_suspends_its_units_and_leaves_the_cloud_placement_alone() {
    let rate = Rational::new(10, 1).unwrap();
    // 0..4: the site's light chain (unit 0 reads the site's thermometer); 4: slow and heavy; 5..7: the robot
    let mut units: Vec<Unit> = (0..8).map(|u| Unit::new(u, 0, 1_000, 64, rate)).collect();
    units[0].sensor = Some("thermometer".to_string());
    units[4].compute = 10_000_000_000;
    for u in 5..8 {
        units[u].sensor = Some("joint".to_string());
    }
    let both = |a: u64, b: u64, seconds: Rational| {
        [(a, b), (b, a)].map(|(x, y)| Coupling::new(x, y, Rational::new(1, 4).unwrap(), Timescale::Seconds(seconds), Kind::Info, 8))
    };
    let (fast, slow) = (Rational::new(1, 10).unwrap(), Rational::new(10, 1).unwrap());
    let mut couplings = Vec::new();
    for (a, b, t) in [(0, 1, fast), (1, 2, fast), (2, 3, fast), (3, 4, slow), (3, 5, fast), (5, 6, fast), (6, 7, fast)] {
        couplings.extend(both(a, b, t));
    }
    let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap();
    let input = Input::Graph { graph };
    let site = |robot: bool| {
        format!(
            "networks:\n  - {{id: lan, kind: wired, devices: [gate, box{}]}}\n  - {{id: uplink, kind: wired, latency_s: 0.05, devices: [gate, far]}}\ndevices:\n  - {{id: gate, class: cpu}}\n  - {{id: box, class: cpu, sensors: [thermometer]}}\n  - {{id: far, class: gpu, location: cloud}}\n{}",
            if robot { ", arm" } else { "" },
            if robot { "  - {id: arm, class: cpu, location: robot, sensors: [joint]}\n" } else { "" }
        )
    };
    let mut settings = PartitionSettings::default();
    settings.mode = "realtime".to_string();
    // on a site computer the heavy unit alone takes a second
    settings.set("deadline_s", "0.1").unwrap();
    let of = |plan: &dyne_split::plan::PartitionPlan, unit: u64| plan.parts.iter().find(|p| p.units.iter().any(|&(a, b)| a <= unit && unit <= b)).map(|p| p.device.clone());
    let heal = HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, ..HealSettings::default() };
    let there = partition_with_fallbacks(&input, &DeviceMapInput::from_yaml(&site(true)).unwrap(), &settings, &heal).unwrap().partitioned.plan;
    assert_eq!(of(&there, 4).as_deref(), Some("far"));
    assert!(there.suspended.is_empty());
    // the robot is not there: the usual error, or on request the split without its units
    let absent = DeviceMapInput::from_yaml(&site(false)).unwrap();
    assert_eq!(partition_with_fallbacks(&input, &absent, &settings, &heal).unwrap_err().code.as_str(), "E_NO_SENSOR_DEVICE");
    settings.allow_suspended = true;
    let plan = partition_with_fallbacks(&input, &absent, &settings, &heal).unwrap().partitioned.plan;
    assert_eq!(plan.suspended.iter().map(|s| (s.0, s.1.as_str())).collect::<Vec<_>>(), [(5, "sensor"), (6, "sensor"), (7, "sensor")]);
    assert_eq!(of(&plan, 4).as_deref(), Some("far"), "{}", plan.to_json());
    assert_eq!(of(&plan, 0).as_deref(), Some("box"));
    assert!(plan.decisions.iter().any(|d| d.rule == "W_DEGRADED"));
}

/// Units that only the cloud device finishes in time. While it is there, a slow one is on it and a fast one, whose
/// couplings cannot wait for the way, is suspended (`cloud`). When it is lost, the slow one waits too (`deadline`),
/// and the global component is away; when it is back, both go on. The run knows the mode and the deadline from the
/// split it was given.
#[test]
fn units_that_no_device_finishes_in_time_wait_until_one_can() {
    use dyne_split::coupling::FieldRole;
    let rate = Rational::new(10, 1).unwrap();
    // 0..3: the site's light chain; 3: heavy, slow couplings; 4: heavy, fast couplings; 5: the global component
    let mut units: Vec<Unit> = (0..5).map(|u| Unit::new(u, 0, 1_000, 64, rate)).collect();
    units[0].pin = Some("gate".to_string());
    units[3].compute = 10_000_000_000;
    units[4].compute = 10_000_000_000;
    units.push(Unit::new(5, 1, 10_000_000_000, 64, rate));
    let mut couplings = Vec::new();
    for (a, b, tenths) in [(0u64, 1u64, 10u128), (1, 2, 10), (2, 3, 100), (2, 4, 1), (2, 5, 100)] {
        for (x, y) in [(a, b), (b, a)] {
            couplings.push(Coupling::new(x, y, Rational::new(1, 4).unwrap(), Timescale::Seconds(Rational::new(tenths, 10).unwrap()), Kind::Info, 8));
        }
    }
    let mut global = Field::new(1, Reach::Finite { hops: 1 });
    global.role = FieldRole::Global;
    let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 }), global], units, couplings).unwrap();
    let input = Input::Graph { graph: graph.clone() };
    let devices = DeviceMapInput::from_yaml("networks:\n  - {id: uplink, kind: wired, latency_s: 0.05, devices: [gate, far]}\ndevices:\n  - {id: gate, class: cpu}\n  - {id: far, class: gpu, location: cloud}\n").unwrap();
    let mut settings = PartitionSettings::default();
    settings.mode = "realtime".to_string();
    settings.set("deadline_s", "0.1").unwrap();
    settings.allow_suspended = true;
    let heal = HealSettings { recovery: Some(Recovery::None), allow_no_fallback: true, allow_suspended: true, ..HealSettings::default() };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let waiting = |plan: &dyne_split::plan::PartitionPlan| plan.suspended.iter().map(|s| (s.0, s.1.clone())).collect::<Vec<_>>();
    let named = |list: &[(u64, &str)]| list.iter().map(|&(u, r)| (u, r.to_string())).collect::<Vec<_>>();
    let plan = prepared.partitioned.plan.clone();
    assert_eq!(waiting(&plan), named(&[(4, "cloud")]));
    assert_eq!(plan.global.as_ref().map(|g| g.device.as_str()), Some("far"));
    assert!(plan.parts.iter().any(|p| p.device == "far" && p.units == [(3, 3)]), "{}", plan.to_json());
    // prepared for the loss of the cloud device
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "far").unwrap_or_else(|| panic!("{:?}", prepared.single_points));
    let without = &f.partitioned.plan;
    assert_eq!(waiting(without), named(&[(3, "deadline"), (4, "deadline"), (5, "global")]));
    assert!(without.global_lost());
    assert_eq!(without.kind, plan.kind);
    without.verify(&f.partitioned.demand).unwrap();
    assert_eq!(&dyne_split::plan::PartitionPlan::from_json(&without.to_json()).unwrap(), without);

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
    assert_eq!(run.state(), [10.0, 10.0, 10.0, 10.0, 0.0, 10.0]);
    run.lose("far");
    go(&mut run, 80);
    assert_eq!(waiting(run.plan()), named(&[(3, "deadline"), (4, "deadline"), (5, "global")]));
    assert_eq!(&run.state()[..3], [80.0; 3]);
    assert_eq!(run.state()[4], 0.0);
    let held = (run.state()[3], run.state()[5]);
    assert!(run.stats().degraded.iter().any(|d| d.reason == "no_global" && d.until_step.is_none()));
    go(&mut run, 90);
    assert_eq!((run.state()[3], run.state()[5]), held);
    run.bring_back("far");
    go(&mut run, 140);
    assert_eq!(waiting(run.plan()), named(&[(4, "cloud")]));
    assert!(run.state()[3] > held.0 && run.state()[5] > held.1);
    let open: Vec<_> = run.stats().degraded.iter().filter(|d| d.until_step.is_none()).map(|d| (d.reason.as_str(), d.units.clone())).collect();
    assert_eq!(open, [("suspended", vec![4])]);
}

/// A second loss while the global component is away: the run goes on degraded, and a unit that only the second
/// device could take waits too. Everything is taken up again when the devices are back.
#[test]
fn a_second_loss_while_the_global_component_is_away_does_not_stop_the_run() {
    let graph = with_a_global_unit();
    let input = Input::Graph { graph: graph.clone() };
    let yaml = "networks:\n  - {id: cable, kind: wired, devices: [a, b, c, far]}\ndevices:\n  - {id: a, class: cpu, memory_bytes: 1000000}\n  - {id: b, class: cpu, memory_bytes: 1000000}\n  - {id: c, class: cpu, memory_bytes: 1000000}\n  - {id: far, class: gpu, location: cloud}\n";
    let devices = DeviceMapInput::from_yaml(yaml).unwrap();
    let mut settings = PartitionSettings::default();
    settings.matcher.parts = dyne_split::matching::Parts::Auto;
    for (recovery, second) in [(Recovery::None, "b"), (Recovery::Rollback, "b"), (Recovery::Rollback, "a")] {
        let heal = HealSettings { recovery: Some(recovery), checkpoint_interval: 5, allow_no_fallback: true, ..HealSettings::default() };
        let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
        assert_eq!(prepared.partitioned.plan.global.as_ref().map(|g| g.device.as_str()), Some("far"));
        let clock = MockClock::new();
        let stepper = CountingStepper::new(&Demand::from_graph(&graph)).unwrap();
        let mut run = HealRun::new(prepared, devices.clone(), heal, stepper, clock.clone(), Box::new(|d| partition(&input, d, &settings)))
            .unwrap()
            .with_suspension(graph.clone(), Box::new(|g, d| partition(&Input::Graph { graph: g.clone() }, d, &settings)));
        let go = |run: &mut HealRun<MockClock, CountingStepper>, until: u64| {
            for _ in 0..2_000 {
                if run.next_step() >= until {
                    return;
                }
                run.step().unwrap_or_else(|e| panic!("{recovery:?}, then {second}: {}", e.to_json()));
                clock.advance_ms(10);
            }
            panic!("the run never went on");
        };
        go(&mut run, 10);
        run.lose("far");
        go(&mut run, 60);
        assert!(run.plan().global_lost());
        run.lose(second);
        go(&mut run, 120);
        let wired = if second == "b" { 7 } else { 0 };
        let mut waiting: Vec<(u64, &str)> = run.plan().suspended.iter().map(|s| (s.0, s.1.as_str())).collect();
        waiting.sort();
        let mut expected = vec![(wired, "pinned"), (8, "global")];
        expected.sort();
        assert_eq!(waiting, expected, "{recovery:?}, then {second}");
        assert!((0..8).filter(|&u| u != wired as usize).all(|u| run.state()[u] == 120.0), "{:?}", run.state());
        run.plan().verify(&Demand::from_graph(&graph)).unwrap();
        run.bring_back(second);
        run.bring_back("far");
        go(&mut run, 180);
        assert!(run.plan().suspended.is_empty() && run.plan().global.is_some());
        assert!(run.stats().degraded.iter().all(|d| d.until_step.is_some()));
    }
}

/// Two site computers and a cloud device behind a slow way. Units 0..3: a light chain; from 3 on: units with slow
/// couplings to the chain and the given work.
fn site_with_slow_units(work: &[u64]) -> CouplingGraph {
    let rate = Rational::new(10, 1).unwrap();
    let mut units: Vec<Unit> = (0..3).map(|u| Unit::new(u, 0, 1_000, 64, rate)).collect();
    let mut couplings = Vec::new();
    let mut both = |a: u64, b: u64, seconds: u128| {
        for (x, y) in [(a, b), (b, a)] {
            couplings.push(Coupling::new(x, y, Rational::new(1, 4).unwrap(), Timescale::Seconds(Rational::new(seconds, 10).unwrap()), Kind::Info, 8));
        }
    };
    both(0, 1, 1);
    both(1, 2, 1);
    for (i, &w) in work.iter().enumerate() {
        units.push(Unit::new(3 + i as u64, 0, w, 64, rate));
        both(2, 3 + i as u64, 100);
    }
    CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap()
}

const SITE: &str = "networks:\n  - {id: lan, kind: wired, devices: [gate, box]}\n  - {id: uplink, kind: wired, latency_s: 0.05, devices: [UPLINK, far]}\ndevices:\n  - {id: gate, class: cpu}\n  - {id: box, class: cpu}\n  - {id: far, class: gpu, location: cloud}\n";

fn realtime_settings() -> PartitionSettings {
    let mut settings = PartitionSettings::default();
    settings.set("mode", "realtime").unwrap();
    settings.set("deadline_s", "0.1").unwrap();
    settings
}

fn waiting(plan: &dyne_split::plan::PartitionPlan) -> Vec<(u64, &str)> {
    plan.suspended.iter().map(|s| (s.0, s.1.as_str())).collect()
}

/// What was placed in the cloud and no device on site finishes in time waits when the cloud is lost. It is a loss,
/// not a first split: nobody has to allow it, and it is no single point of failure.
#[test]
fn a_slow_heavy_unit_waits_when_the_cloud_is_lost() {
    let input = Input::Graph { graph: site_with_slow_units(&[10_000_000_000]) };
    let settings = realtime_settings();
    let heal = HealSettings::default();
    let devices = DeviceMapInput::from_yaml(&SITE.replace("UPLINK", "gate, box")).unwrap();
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let plan = &prepared.partitioned.plan;
    assert!(plan.suspended.is_empty() && prepared.single_points.is_empty());
    assert!(plan.parts.iter().any(|p| p.device == "far" && p.units == [(3, 3)]), "{}", plan.to_json());
    for f in &prepared.fallbacks {
        let p = &f.partitioned.plan;
        let lost = f.failed_device == "far";
        assert_eq!(waiting(p), if lost { vec![(3, "deadline")] } else { vec![] }, "{}", f.failed_device);
        assert_eq!(p.decisions.iter().any(|d| d.rule == "W_DEGRADED"), lost);
        p.verify(&f.partitioned.demand).unwrap();
    }
    assert_eq!(prepared.fallbacks.len(), 3);
    // the way to the cloud leads over the gateway alone: its loss cuts the cloud off as well
    let behind = DeviceMapInput::from_yaml(&SITE.replace("UPLINK", "gate")).unwrap();
    let prepared = partition_with_fallbacks(&input, &behind, &settings, &heal).unwrap();
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "gate").unwrap();
    assert_eq!(waiting(&f.partitioned.plan), [(3, "deadline")]);
    assert_eq!((f.partitioned.plan.parts.len(), f.unreachable.as_slice()), (1, &["far".to_string()][..]));
    // a first split without the cloud still says what is wrong
    let alone = "networks:\n  - {id: lan, kind: wired, devices: [gate, box]}\ndevices:\n  - {id: gate, class: cpu}\n  - {id: box, class: cpu}\n";
    assert_eq!(partition_with_fallbacks(&input, &DeviceMapInput::from_yaml(alone).unwrap(), &settings, &heal).unwrap_err().code.as_str(), "E_INFEASIBLE_COMPUTE");
}

/// Each of the cloud's units alone would be in time on a site computer, all of them together would not: as few as
/// possible wait, the heaviest first.
#[test]
fn as_few_of_the_clouds_units_as_possible_wait() {
    // a site computer does 10^10 operations per second: 10^9 in 0.1 s
    let input = Input::Graph { graph: site_with_slow_units(&[700_000_000, 800_000_000, 600_000_000, 900_000_000]) };
    let devices = DeviceMapInput::from_yaml(&SITE.replace("UPLINK", "gate, box")).unwrap();
    let mut settings = realtime_settings();
    settings.matcher.parts = dyne_split::matching::Parts::Auto;
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &HealSettings::default()).unwrap();
    assert!(prepared.partitioned.plan.suspended.is_empty());
    let f = prepared.fallbacks.iter().find(|f| f.failed_device == "far").unwrap();
    assert_eq!(waiting(&f.partitioned.plan), [(4, "deadline"), (6, "deadline")], "{}", f.partitioned.plan.to_json());
    f.partitioned.plan.verify(&f.partitioned.demand).unwrap();
}

/// The only way to the cloud has the strength 0: the cloud is out of reach, which is its loss for the devices on
/// site. They go on, the cloud's unit waits, and it is taken up again when the way is back.
#[test]
fn a_way_to_the_cloud_without_strength_is_the_loss_of_the_cloud() {
    let graph = site_with_slow_units(&[10_000_000_000]);
    let input = Input::Graph { graph: graph.clone() };
    let settings = realtime_settings();
    let devices = DeviceMapInput::from_yaml(&SITE.replace("UPLINK", "gate, box")).unwrap();
    let heal = HealSettings::default();
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let clock = MockClock::new();
    let stepper = CountingStepper::new(&Demand::from_graph(&graph)).unwrap();
    let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), Box::new(|d| partition(&input, d, &settings)))
        .unwrap()
        .with_suspension(graph.clone(), Box::new(|g, d| partition(&Input::Graph { graph: g.clone() }, d, &settings)))
        .with_matcher(dyne_split::heal::matcher_of(&settings));
    let go = |run: &mut HealRun<MockClock, CountingStepper>, until: u64| {
        while run.next_step() < until {
            run.step().unwrap();
            clock.advance_ms(1);
        }
    };
    go(&mut run, 10);
    assert_eq!(run.state(), [10.0; 4]);
    run.observe_strength("uplink", Rational::ZERO).unwrap();
    go(&mut run, 30);
    assert_eq!(waiting(run.plan()), [(3, "deadline")]);
    assert_eq!(&run.state()[..3], [30.0; 3]);
    let held = run.state()[3];
    assert!(run.stats().warnings.iter().any(|w| w.code == "W_DEGRADED"));
    assert!(run.stats().degraded.iter().any(|d| d.reason == "suspended" && d.units == [3] && d.until_step.is_none()), "{:?}", run.stats().degraded);
    // the cloud device itself is up: only the way is gone
    assert!(run.stats().rewrites.iter().all(|r| !matches!(r.cause, dyne_split::heal::Cause::DeviceLost(_))));
    go(&mut run, 40);
    assert_eq!(run.state()[3], held);
    run.observe_strength("uplink", Rational::ONE).unwrap();
    go(&mut run, 60);
    assert!(run.plan().suspended.is_empty() && run.state()[3] > held);
    assert!(run.stats().degraded.iter().all(|d| d.until_step.is_some()), "{:?}", run.stats().degraded);
}

/// `--mode realtime` and `--set mode=realtime` are the same request, also for how a lost state is restored.
#[test]
fn both_ways_to_ask_for_the_realtime_mode_prepare_the_same() {
    let input = Input::Graph { graph: site_with_slow_units(&[10_000_000_000]) };
    let devices = DeviceMapInput::from_yaml(&SITE.replace("UPLINK", "gate, box")).unwrap();
    let ask = |options: &[(&str, &str)]| {
        let settings = dyne_split::commands::partition_settings(options, &[]).unwrap();
        partition_with_fallbacks(&input, &devices, &settings, &HealSettings::default()).unwrap()
    };
    let by_set = ask(&[("--set", "mode=realtime"), ("--set", "deadline_s=0.1")]);
    let by_mode = ask(&[("--mode", "realtime"), ("--set", "deadline_s=0.1")]);
    assert_eq!((by_set.recovery, by_mode.recovery), (Recovery::Reconstruct, Recovery::Reconstruct));
    assert_eq!(by_set.partitioned.plan.to_json(), by_mode.partitioned.plan.to_json());
    assert_eq!(by_set.fallback_files(), by_mode.fallback_files());
}

/// Six devices on one cable and a chain of twelve units, in the realtime mode.
fn six_on_a_cable() -> (CouplingGraph, DeviceMapInput, PartitionSettings) {
    let rate = Rational::new(100, 1).unwrap();
    let units = (0..12).map(|u| Unit::new(u, 0, 1_000, 64, rate)).collect();
    let couplings = (0..11)
        .flat_map(|u| [(u, u + 1), (u + 1, u)])
        .map(|(a, b)| Coupling::new(a, b, Rational::new(1, 4).unwrap(), Timescale::Seconds(Rational::ONE), Kind::Info, 8))
        .collect();
    let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap();
    let names = ["a", "b", "c", "d", "e", "f"];
    let list: String = names.iter().map(|n| format!("  - {{id: {n}, class: cpu}}\n")).collect();
    let devices = DeviceMapInput::from_yaml(&format!("networks:\n  - {{id: cable, kind: wired, devices: [{}]}}\ndevices:\n{list}", names.join(", "))).unwrap();
    let mut settings = PartitionSettings::default();
    settings.set("mode", "realtime").unwrap();
    (graph, devices, settings)
}

/// Several devices that go in one round, or one more before the switch for the first: one new plan for all of
/// them, and every lost part is made up.
#[test]
fn several_losses_make_one_new_plan_and_every_lost_part_is_made_up() {
    let (graph, devices, settings) = six_on_a_cable();
    let input = Input::Graph { graph: graph.clone() };
    for apart in [false, true] {
        let heal = HealSettings::default();
        let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
        assert_eq!(prepared.partitioned.plan.parts.len(), 6);
        let clock = MockClock::new();
        let splits = std::cell::Cell::new(0);
        let stepper = CountingStepper::new(&Demand::from_graph(&graph)).unwrap();
        let split = |d: &DeviceMapInput| {
            splits.set(splits.get() + 1);
            partition(&input, d, &settings)
        };
        let mut run = HealRun::new(prepared, devices.clone(), heal, stepper, clock.clone(), Box::new(split)).unwrap();
        let round = |run: &mut HealRun<MockClock, CountingStepper>| {
            run.step().unwrap();
            clock.advance_ms(10);
        };
        (0..10).for_each(|_| round(&mut run));
        run.lose("b");
        if apart {
            // the second goes while the switch for the first is announced
            while run.stats().rewrites.is_empty() {
                round(&mut run);
            }
            run.lose("d");
            run.keeper().tick().unwrap();
        } else {
            run.lose("d");
            run.lose("e");
        }
        (0..80).for_each(|_| round(&mut run));
        let left: Vec<&str> = run.plan().parts.iter().map(|p| p.device.as_str()).collect();
        assert_eq!(left, if apart { vec!["a", "c", "e", "f"] } else { vec!["a", "c", "f"] });
        let made_up = run.stats().reconstructed.len();
        assert_eq!(made_up, if apart { 2 } else { 3 }, "{:?}", run.stats().reconstructed);
        if !apart {
            assert_eq!(run.stats().switches.iter().filter(|s| s.changed).count(), 1, "{:?}", run.stats().switches);
            // the plan for three devices and one for the loss of each of them
            assert_eq!(splits.get(), 4);
        }
    }
}

/// A device that takes no part in the plan: nothing moves when it is lost, and nothing is searched again.
#[test]
fn the_loss_of_an_unused_device_keeps_the_plan() {
    let (graph, devices, mut settings) = six_on_a_cable();
    settings.matcher.parts = dyne_split::matching::Parts::Auto;
    let input = Input::Graph { graph };
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &HealSettings::default()).unwrap();
    let plan = &prepared.partitioned.plan;
    let used: Vec<&str> = plan.parts.iter().map(|p| p.device.as_str()).collect();
    assert!(used.len() < 6, "{used:?}");
    assert_eq!(prepared.fallbacks.len(), 6);
    for f in &prepared.fallbacks {
        let p = &f.partitioned.plan;
        p.verify(&f.partitioned.demand).unwrap();
        assert!(p.parts.iter().all(|x| x.device != f.failed_device));
        assert!(dyne_split::heal::resource_without(&devices, &f.failed_device, &p.input.devices_sha256).unwrap().is_some());
        if !used.contains(&f.failed_device.as_str()) {
            assert_eq!(p.parts.iter().map(|x| (&x.device, &x.units)).collect::<Vec<_>>(), plan.parts.iter().map(|x| (&x.device, &x.units)).collect::<Vec<_>>());
            assert_eq!(p.interfaces, plan.interfaces);
            assert!(p.decisions.iter().any(|d| d.evidence.contains(&("holds".to_string(), "nothing".to_string()))));
        }
    }
}

/// A device that `device.yaml` lists for the first time while running is there, like those listed at the start: it
/// gets a part and keeps it, and the plan is the one of a split with the device from the start.
#[test]
fn a_device_listed_while_running_joins_and_stays() {
    let (graph, six, settings) = six_on_a_cable();
    let five_yaml = six.yaml.replace(", f]", "]").replace("  - {id: f, class: cpu}\n", "");
    let input = Input::Graph { graph: graph.clone() };
    let heal = HealSettings::default();
    let five = DeviceMapInput::from_yaml(&five_yaml).unwrap();
    let prepared = partition_with_fallbacks(&input, &five, &settings, &heal).unwrap();
    let clock = MockClock::new();
    let stepper = CountingStepper::new(&Demand::from_graph(&graph)).unwrap();
    let mut run = HealRun::new(prepared, five, heal.clone(), stepper, clock.clone(), Box::new(|d| partition(&input, d, &settings))).unwrap();
    let text = std::rc::Rc::new(std::cell::RefCell::new(five_yaml));
    let reads = text.clone();
    run.keeper().set_source(Box::new(move || Ok(reads.borrow().clone())));
    for round in 0..400 {
        if round == 20 {
            *text.borrow_mut() = six.yaml.clone();
        }
        run.step().unwrap();
        clock.advance_ms(10);
    }
    let fresh = partition_with_fallbacks(&input, &six, &settings, &heal).unwrap().partitioned.plan;
    assert!(run.plan().parts.iter().any(|p| p.device == "f"));
    assert_eq!((&run.plan().parts, &run.plan().interfaces), (&fresh.parts, &fresh.interfaces));
    assert!(run.stats().rewrites.iter().all(|r| r.cause == dyne_split::heal::Cause::DeviceMapChanged), "{:?}", run.stats().rewrites);
}
