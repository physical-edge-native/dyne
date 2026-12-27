//! The split uses the equation's structure and the device map (issue #561; the instructions' section 21): the same
//! grid and devices with another equation give another split or other exchange settings, and the same equation on
//! another device map gives another split.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Flow, Partitioned, PerStep, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{equations, ProblemInstance, Template};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

/// Four microcontrollers on one wireless network. They are slow enough for the computation to matter next to the
/// network's latency: with fast devices and a small grid the shortest step is to leave nearly everything on one
/// device, which is what the objective then chooses.
const ROOM: &str = "version: 1
networks:
  - id: room-wifi
    kind: wireless
    bandwidth_bps: 2000000
    strength: 0.8
    devices: [mcu-0, mcu-1, mcu-2, mcu-3]
devices:
  - id: mcu-0
    class: mcu
    flops: 20000
  - id: mcu-1
    class: mcu
    flops: 20000
  - id: mcu-2
    class: mcu
    flops: 20000
  - id: mcu-3
    class: mcu
    flops: 20000
";

/// Two pairs of computers, each pair on its own wired network, joined by a thin wireless network.
const TWO_GROUPS: &str = "version: 1
networks:
  - id: left
    kind: wired
    devices: [a-0, a-1]
  - id: right
    kind: wired
    devices: [b-0, b-1]
  - id: thin
    kind: wireless
    bandwidth_bps: 250000
    devices: [a-1, b-0]
devices:
  - id: a-0
    class: cpu
    flops: 200000
  - id: a-1
    class: cpu
    flops: 200000
  - id: b-0
    class: cpu
    flops: 200000
  - id: b-1
    class: cpu
    flops: 200000
";

fn instance(grid: &[u32]) -> ProblemInstance {
    ProblemInstance::new(grid, r(1, 20), r(1, 100))
        .with("alpha", r(1, 20))
        .with("alpha_source", r(1, 100))
        .with("alpha_x", r(1, 20))
        .with("alpha_y", r(1, 2000))
        .with("alpha_z", r(1, 20))
        .with("c", r(1, 1))
        .with("u_x", r(1, 1))
        .with("u_y", r(0, 1))
        .with("u_z", r(0, 1))
        .with("kappa", r(1, 100_000))
        .with("gamma", r(1, 1))
}

fn split(t: &Template, grid: &[u32], yaml: &str) -> Partitioned {
    let devices = DeviceMapInput::from_yaml(yaml).unwrap();
    partition_instance(t, &instance(grid), &devices, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

#[test]
fn seven_equations_on_the_same_grid_and_devices() {
    let grid = [16, 16];
    let heat = split(&equations::heat(), &grid, ROOM);
    assert_eq!(heat.plan.parts.len(), 4);
    for i in &heat.plan.interfaces {
        let x = i.exchange;
        assert_eq!((x.halo_width, x.period_steps, x.per_step, x.direction), (1, 1, PerStep::Times(1), Flow::Both));
        assert_eq!(i.kind, dyne_split::coupling::Kind::Flux);
    }
    assert!(heat.plan.global.is_none());
    assert_eq!(heat.plan.guarantees.stability.status, "verified");

    // the wave equation has the same neighbours: the same cut, but its own hashes and memory
    let wave = split(&equations::wave(), &grid, ROOM);
    assert_ne!(wave.plan.input.template_sha256, heat.plan.input.template_sha256);
    assert_eq!(wave.plan.input.instance_sha256, heat.plan.input.instance_sha256);
    assert_ne!(wave.plan.to_json(), heat.plan.to_json());

    // diffusion that hardly passes along y. In exact mode the strength does not move a cut that costs less time
    // (four blocks still beat four strips), but it decides between cuts of equal time: on two devices the two
    // halvings cost the same, and the cut goes through the weak edges only
    let two = ROOM.replace(", mcu-2, mcu-3]", "]").replace("  - id: mcu-2\n    class: mcu\n    flops: 20000\n  - id: mcu-3\n    class: mcu\n    flops: 20000\n", "");
    let aniso = split(&equations::anisotropic_diffusion(), &grid, &two);
    let weak = r(1, 2000).checked_mul(r(1, 100)).unwrap().checked_div(r(1, 400)).unwrap();
    assert_eq!(aniso.matching.interfaces.len(), 1);
    assert_eq!(aniso.matching.interfaces[0].strength_max, weak);
    // the other way round (weak along x): the cut turns
    let turned = instance(&grid).with("alpha_x", r(1, 2000)).with("alpha_y", r(1, 20));
    let devices = DeviceMapInput::from_yaml(&two).unwrap();
    let other = partition_instance(&equations::anisotropic_diffusion(), &turned, &devices, &Settings::default(), &PlanOptions::default()).unwrap();
    assert_eq!(other.matching.interfaces[0].strength_max, weak);
    assert_ne!(aniso.matching.device, other.matching.device);
    // only the coefficients changed: the template's hash stays, the instance's moves
    assert_eq!(aniso.plan.input.template_sha256, other.plan.input.template_sha256);
    assert_ne!(aniso.plan.input.instance_sha256, other.plan.input.instance_sha256);
    assert!(aniso.plan.decisions.iter().any(|d| d.alternatives.iter().any(|(_, why)| why.contains("stronger"))));

    // transport along x only: rows are independent, nothing is exchanged at all
    let adv = split(&equations::advection_upwind(), &grid, ROOM);
    assert!(adv.plan.interfaces.is_empty());
    // ... and on a single row the values go downstream only
    let adv_row = split(&equations::advection_upwind(), &[64], ROOM);
    assert!(adv_row.plan.interfaces.iter().all(|i| i.exchange.direction == Flow::AToB));
    assert_eq!(adv_row.plan.interfaces.len(), 3);

    // the Poisson equation reaches everywhere: a global component, and exchanges until converged
    let poisson = split(&equations::poisson(), &grid, ROOM);
    let g = poisson.plan.global.as_ref().expect("a global component");
    assert_eq!(g.summary_dimension, 4);
    assert!(poisson.plan.interfaces.iter().all(|i| matches!(i.exchange.per_step, PerStep::UntilConverged { .. })));

    // the fourth-order equation reads two points away: a halo two deep
    let fourth = split(&equations::fourth_order(), &grid, ROOM);
    assert!(fourth.plan.interfaces.iter().any(|i| i.exchange.halo_width == 2));
    assert!(fourth.plan.interfaces.iter().all(|i| i.exchange.halo_width >= 1));

    // two fields coupled one way: the order is recorded
    let pair = split(&equations::one_way_pair(4), &grid, ROOM);
    assert_eq!(pair.plan.order, [(0, 1)]);

    // every plan passes its own check against its graph
    for p in [&heat, &wave, &aniso, &adv, &adv_row, &poisson, &fourth, &pair] {
        p.plan.verify(&p.demand).unwrap();
    }
}

#[test]
fn a_name_changes_nothing_and_another_device_map_changes_the_split() {
    let grid = [16, 8];
    let heat = split(&equations::heat(), &grid, ROOM);
    let mut renamed = equations::heat();
    renamed.fields[0].name = "something else".to_string();
    let other = split(&renamed, &grid, ROOM);
    assert_eq!(other.plan.to_json(), heat.plan.to_json());

    let groups = split(&equations::heat(), &grid, TWO_GROUPS);
    assert_ne!(groups.plan.input.devices_sha256, heat.plan.input.devices_sha256);
    // only the short side (8 values each way) passes the thin network, and every interface records its path
    let thin = groups.plan.networks.iter().find(|n| n.id == "thin").unwrap();
    assert_eq!(thin.load_bps, 8 * 8 * 2 * 8 * 100);
    assert!(thin.load_bps <= thin.capacity_bps);
    for i in &groups.plan.interfaces {
        assert_eq!(i.link.len(), i.networks.len() + 1);
    }
    // the generated map of --nodes is recorded in the plan
    let nodes = DeviceMapInput::from_nodes(4).unwrap();
    let p = partition_instance(&equations::heat(), &instance(&grid), &nodes, &Settings::default(), &PlanOptions::default()).unwrap();
    assert!(p.plan.analysis.notes.iter().any(|n| n.contains("--nodes 4")));
}

/// Prints the decisions of one plan, for the status report (`-- --nocapture print_example`).
#[test]
fn print_example() {
    let p = split(&equations::heat(), &[16, 8], TWO_GROUPS);
    for d in &p.plan.decisions {
        println!("- interface {:?}, rule {}, source {:?}: {}", d.interface, d.rule, d.source, d.text);
        for (k, v) in &d.evidence {
            println!("    {k} = {v}");
        }
        for (c, r) in &d.alternatives {
            println!("    not chosen: {c}: {r}");
        }
    }
    let dir = std::env::temp_dir().join(format!("dyne-plan-example-{}", std::process::id()));
    p.write(&dir).unwrap();
    assert_eq!(std::fs::read_to_string(dir.join("plan.json")).unwrap(), p.plan.to_json());
    assert!(dir.join("resource.yaml").exists() && dir.join("parts/part-0003.json").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
