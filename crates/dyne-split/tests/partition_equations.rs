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

    // diffusion that hardly passes along y. In synchronous mode the strength does not move a cut that costs less time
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
    assert_eq!(p.plan.input.generated_device_yaml.as_deref(), Some(nodes.yaml.as_str()));
    assert!(heat.plan.input.generated_device_yaml.is_none());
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
    // the file reads back as the same plan; another version is refused
    let text = std::fs::read_to_string(dir.join("plan.json")).unwrap();
    let back = dyne_split::plan::PartitionPlan::from_json(&text).unwrap();
    assert_eq!(back, p.plan);
    assert_eq!(back.to_json(), text);
    let e = dyne_split::plan::PartitionPlan::from_json(&text.replacen("\"version\":1", "\"version\":2", 1)).unwrap_err();
    assert_eq!(e.code.as_str(), "E_PLAN_VERSION");
    let poisson = split(&equations::poisson(), &[8, 8], ROOM).plan;
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&poisson.to_json()).unwrap(), poisson);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Heat on a grid, vertex by vertex: the explicit step the template describes.
struct Heat<'a> {
    problem: &'a dyne_split::Problem,
}

impl dyne_split::exec::VertexModel for Heat<'_> {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        if v % 13 == 5 {
            40.0
        } else {
            20.0
        }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, _step: u64, own: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let mut x = *own;
        for &u in &self.problem.inputs[v] {
            x += 0.2 * (input(u) - *own);
        }
        x
    }
}

#[test]
fn a_plan_runs_bit_exact_and_exchanges_what_it_says() {
    use dyne_split::pipeline::run_partitioned;
    for yaml in [ROOM, TWO_GROUPS] {
        let p = split(&equations::heat(), &[16, 8], yaml);
        let problem = p.demand.problem();
        let model = Heat { problem: &problem };
        let out = run_partitioned(&p, &model, 60, None).unwrap();
        assert!(out.bit_exact && out.exchange_matches_plan);
        assert!(!out.expected_exchange.is_empty());
        let net = dyne_split::netrun::NetOptions::new(0.1, 500, 300);
        let lossy = run_partitioned(&p, &model, 60, Some(&net)).unwrap();
        assert!(lossy.bit_exact && lossy.exchange_matches_plan);
    }
    // a field solved by iteration is not advanced this way
    let p = split(&equations::poisson(), &[8, 8], ROOM);
    let problem = p.demand.problem();
    let e = run_partitioned(&p, &Heat { problem: &problem }, 1, None).unwrap_err();
    assert_eq!(e.code.as_str(), "E_MODE_UNSUPPORTED");
}

#[test]
fn a_graph_given_directly_gives_the_plan_only_and_spare_devices_stay_unused() {
    use dyne_split::plan::{partition_graph, Provenance};
    let made = dyne_split::template::instantiate(&equations::fourth_order(), &instance(&[16, 8])).unwrap();
    let devices = DeviceMapInput::from_yaml(ROOM).unwrap();
    let p = partition_graph(&made.graph, &devices, &Settings::default(), &Provenance::direct(), &PlanOptions::default()).unwrap();
    // no update rule: no part descriptions, stability not applicable, distances counted on the graph
    assert!(p.artifacts.is_empty());
    assert!(p.plan.parts.iter().all(|x| x.artifact.is_none() && x.artifact_sha256.is_none()));
    assert_eq!(p.plan.guarantees.stability.status, "not_applicable");
    assert!(p.plan.interfaces.iter().all(|i| i.exchange.halo_width == 1));
    assert!(p.plan.to_json().contains("\"artifact\":null"));
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&p.plan.to_json()).unwrap(), p.plan);
    // three units that can be separated, four devices: one device stays unused and the plan says which
    let small = dyne_split::template::instantiate(&equations::heat(), &instance(&[3])).unwrap();
    let p = partition_graph(&small.graph, &devices, &Settings::default(), &Provenance::direct(), &PlanOptions::default()).unwrap();
    assert_eq!(p.plan.parts.len(), 3);
    assert!(p.plan.decisions.iter().any(|d| d.evidence.iter().any(|(k, v)| k == "unused_devices" && v == "mcu-3")));
}

#[test]
fn a_wall_in_the_box_is_named_as_a_source_of_the_decisions() {
    // a wall across the middle of a 16 by 8 box with a door of two cells
    let mut inst = instance(&[16, 8]);
    let mut solid = vec![false; 16 * 8];
    for y in 0..8 {
        if y != 3 && y != 4 {
            solid[y * 16 + 8] = true;
        }
    }
    inst.solid = Some(solid);
    let two = ROOM.replace(", mcu-2, mcu-3]", "]").replace("  - id: mcu-2\n    class: mcu\n    flops: 20000\n  - id: mcu-3\n    class: mcu\n    flops: 20000\n", "");
    let devices = DeviceMapInput::from_yaml(&two).unwrap();
    let p = partition_instance(&equations::heat(), &inst, &devices, &Settings::default(), &PlanOptions::default()).unwrap();
    assert!(!p.plan.interfaces.is_empty());
    let d = p.plan.decisions.iter().find(|d| d.interface == Some(0) && d.rule == "REQ-SP-7").unwrap();
    assert!(d.source.contains(&"geometry".to_string()), "{:?}", d.source);
    assert!(d.evidence.iter().any(|(k, _)| k.contains("removed by the shape")));
    // the same box without the wall does not name it, and only the instance's hash differs
    let open = partition_instance(&equations::heat(), &instance(&[16, 8]), &devices, &Settings::default(), &PlanOptions::default()).unwrap();
    assert!(open.plan.decisions.iter().all(|d| !d.source.contains(&"geometry".to_string())));
    assert_eq!(open.plan.input.template_sha256, p.plan.input.template_sha256);
    assert_ne!(open.plan.input.instance_sha256, p.plan.input.instance_sha256);
}

/// A field whose stability cannot be verified stops the partition unless the caller allows it; allowed, the plan
/// says `unverified` (REQ-ST-3).
#[test]
fn an_unverifiable_field_stops_unless_allowed() {
    let mut t = equations::heat();
    t.fields[0].stability.clear();
    t.fields[0].unconditional = false;
    let devices = DeviceMapInput::from_yaml(ROOM).unwrap();
    let e = partition_instance(&t, &instance(&[8, 8]), &devices, &Settings::default(), &PlanOptions::default()).err().expect("must stop");
    assert_eq!(e.code, dyne_split::error::ErrorCode::StabilityUnverified);
    let allowed = PlanOptions { allow_unverified: true, ..PlanOptions::default() };
    let p = partition_instance(&t, &instance(&[8, 8]), &devices, &Settings::default(), &allowed).unwrap();
    assert_eq!(p.plan.guarantees.stability.status, "unverified");

    // a second field without a condition is not covered by the first one's
    let mut two = equations::heat();
    let mut second = two.fields[0].clone();
    second.stability.clear();
    two.fields.push(second);
    let p = partition_instance(&two, &instance(&[8, 8]), &devices, &Settings::default(), &allowed).unwrap();
    let st = &p.plan.guarantees.stability;
    assert_eq!(st.status, "unverified", "{st:?}");
    assert!(st.evidence.iter().any(|(k, v)| k == "field 1: condition" && v.starts_with("not known")), "{st:?}");
}

/// A field that needs no step limit is verified, and the record says why instead of `not_checked` (REQ-ST-1).
#[test]
fn a_field_without_a_step_limit_says_so() {
    let p = split(&equations::poisson(), &[8, 8], ROOM);
    let st = &p.plan.guarantees.stability;
    assert_eq!((st.status.as_str(), st.method.as_str()), ("verified", "no_step_limit"));
    assert!(st.evidence.iter().any(|(k, _)| k == "field 0: condition"), "{st:?}");
}

/// With a power budget, the path of least power between two devices is tried before the split is refused for
/// its power (REQ-MAP-6).
#[test]
fn under_a_power_budget_the_path_of_least_power_is_used() {
    // two pairs of devices joined by a fast bridge that spends a thousand times the energy of the slow one
    let yaml = "version: 1
networks:
  - {id: left, kind: wired, bandwidth_bps: 100000000, latency_s: 0.001, energy_j_per_bit: 0.000000001, devices: [a, b]}
  - {id: right, kind: wired, bandwidth_bps: 100000000, latency_s: 0.001, energy_j_per_bit: 0.000000001, devices: [c, d]}
  - {id: fast, kind: wired, bandwidth_bps: 1000000000, latency_s: 0.0001, energy_j_per_bit: 0.000001, devices: [b, c]}
  - {id: slow, kind: wired, bandwidth_bps: 1000000, latency_s: 0.01, energy_j_per_bit: 0.000000001, devices: [b, c]}
devices:
  - {id: a, class: cpu, flops: 200000}
  - {id: b, class: cpu, flops: 200000}
  - {id: c, class: cpu, flops: 200000}
  - {id: d, class: cpu, flops: 200000}
";
    let devices = DeviceMapInput::from_yaml(yaml).unwrap();
    let bridge = |p: &Partitioned| -> Vec<String> { p.plan.interfaces.iter().find(|i| i.link == ["b", "c"]).expect("b and c share an interface").networks.clone() };
    let plain = partition_instance(&equations::heat(), &instance(&[16, 4]), &devices, &Settings::default(), &PlanOptions::default()).unwrap();
    assert_eq!(bridge(&plain), ["fast"]);
    assert!(!plain.resource_yaml.contains("power_paths"));
    // 4 values of 8 bytes each way, 100 times a second: 51 200 bit/s, 51 mW over the fast bridge
    let mut budget = Settings::default();
    budget.set("power_budget_w", "0.001").unwrap();
    let frugal = partition_instance(&equations::heat(), &instance(&[16, 4]), &devices, &budget, &PlanOptions::default()).unwrap();
    assert_eq!(bridge(&frugal), ["slow"]);
    assert!(frugal.resource_yaml.contains("power_paths"));
    // a budget that even the slow bridge does not keep
    budget.set("power_budget_w", "0.00000001").unwrap();
    let e = partition_instance(&equations::heat(), &instance(&[16, 4]), &devices, &budget, &PlanOptions::default()).err().expect("must stop");
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_POWER");
}

/// A graph given directly may say that a field is the global component: its units go to one device together,
/// are in no part and outside the balance, and the plan lists them (24.1 item 8).
#[test]
fn a_field_with_the_role_global_becomes_the_plans_global_component() {
    use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
    use dyne_split::plan::{partition_graph, PartitionPlan, Provenance};
    // a chain of 8 units, and one unit of a global field that reads all of them and is read by all
    let mut global = Field::new(1, Reach::Global);
    global.role = FieldRole::Global;
    let fields = vec![Field::new(0, Reach::Finite { hops: 1 }), global];
    let mut units: Vec<Unit> = (0..8).map(|u| Unit::new(u, 0, 1000, 64, r(100, 1))).collect();
    units.push(Unit::new(8, 1, 50_000, 64, r(100, 1)));
    let mut couplings = Vec::new();
    for u in 0..8u64 {
        if u > 0 {
            couplings.push(Coupling::new(u, u - 1, r(1, 1), Timescale::Inf, Kind::Flux, 8));
        }
        if u < 7 {
            couplings.push(Coupling::new(u, u + 1, r(1, 1), Timescale::Inf, Kind::Flux, 8));
        }
        couplings.push(Coupling::new(u, 8, r(1, 1), Timescale::Inf, Kind::Info, 8));
        couplings.push(Coupling::new(8, u, r(1, 1), Timescale::Inf, Kind::Info, 8));
    }
    let graph = CouplingGraph::new(fields, units, couplings).unwrap();
    let devices = DeviceMapInput::from_yaml(ROOM).unwrap();
    for parts in ["all", "auto"] {
        let mut settings = Settings::default();
        settings.set("parts", parts).unwrap();
        let p = partition_graph(&graph, &devices, &settings, &Provenance::direct(), &PlanOptions::default()).unwrap();
        let g = p.plan.global.clone().expect("a global component");
        assert_eq!((g.kind.as_str(), g.units.clone(), g.fields.clone(), g.summary_dimension), ("global_field", vec![(8, 8)], vec![1], 1));
        // the chain's units are in the parts, the global unit in none; the heavy global unit does not count in the balance
        let in_parts: Vec<u64> = p.plan.parts.iter().flat_map(|x| x.units.iter().flat_map(|&(a, b)| a..=b)).collect();
        assert_eq!(in_parts.len(), 8);
        assert!(!in_parts.contains(&8));
        if parts == "all" {
            assert!(p.plan.parts.iter().all(|x| x.units.iter().map(|&(a, b)| b - a + 1).sum::<u64>() == 2), "{:?}", p.plan.parts);
        }
        assert_eq!(p.plan.kind, "structure_native");
        assert!(p.plan.structure_native.global_model);
        assert!(p.plan.traffic.total.summary > r(0, 1) || p.plan.parts.len() == 1);
        let text = p.plan.to_json();
        assert!(text.contains(r#""units":[[8,8]]"#), "{text}");
        assert_eq!(PartitionPlan::from_json(&text).unwrap(), p.plan);
        p.plan.verify(&p.demand).unwrap();
        // the table exchanges nothing with the global unit: it is on one more part
        let table = p.plan.exchange_table(&p.demand).unwrap();
        assert_eq!(table.part[8], p.plan.parts.len());
        assert!(table.flows.iter().all(|f| !f.units.contains(&8)));
    }
}

/// With local time steps the plan says how many small steps a place takes at most and by what method stability
/// was checked; the exchange stays once per whole step (REQ-ST-5).
#[test]
fn local_time_steps_are_recorded_in_the_plan() {
    use dyne_split::template::Coefficient;
    // a block of the plate conducts five times better: it takes three small steps
    let (nx, ny) = (14usize, 10usize);
    let values = (0..nx * ny).map(|p| if (5..8).contains(&(p % nx)) && (3..7).contains(&(p / nx)) { r(25, 16) } else { r(5, 16) }).collect();
    let mut inst = ProblemInstance::new(&[nx as u32, ny as u32], r(1, 20), r(1, 1000));
    inst.coefficients.insert("alpha".to_string(), Coefficient { reference: r(5, 16), values: Some(values) });
    inst.local_time_steps = true;
    let devices = DeviceMapInput::from_yaml(TWO_GROUPS).unwrap();
    let p = partition_instance(&equations::heat(), &inst, &devices, &Settings::default(), &PlanOptions::default()).unwrap();
    assert_eq!((p.plan.substeps, p.plan.guarantees.stability.method.as_str()), (3, "multirate-local-cfl"));
    assert!(p.plan.interfaces.iter().all(|i| i.exchange.period_steps == 1));
    let text = p.plan.to_json();
    assert!(text.contains(r#""rounds":1,"substeps":3,"global":"#), "{text}");
    // the block is held together: one part takes the small steps, the others say nothing
    let mut per_part: Vec<u64> = p.plan.parts.iter().map(|x| x.substeps).collect();
    per_part.sort_unstable();
    assert_eq!(per_part, [1, 1, 1, 3]);
    assert_eq!(text.matches(r#""substeps":3"#).count(), 2);
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&text).unwrap(), p.plan);
    // without them nothing is written
    inst.local_time_steps = false;
    inst.coefficients.insert("alpha".to_string(), Coefficient { reference: r(5, 16), values: None });
    let p = partition_instance(&equations::heat(), &inst, &devices, &Settings::default(), &PlanOptions::default()).unwrap();
    assert!(p.plan.substeps == 1 && !p.plan.to_json().contains("substeps"));
}

/// Alike devices that stand in a room take the region around them: which device holds which part is decided by
/// the distance once everything else is equal (REQ-MAP-4), in both modes.
#[test]
fn alike_devices_in_a_room_take_the_region_around_them() {
    // 24 x 18 points of 0.1 m; the six devices stand in the middle of a 3 x 2 tiling, listed in no useful order
    let at = [(2.0, 1.35), (0.4, 0.45), (1.2, 1.35), (2.0, 0.45), (0.4, 1.35), (1.2, 0.45)];
    let mut yaml = String::from("version: 1\nnetworks:\n  - {id: air, kind: wireless, devices: [m0, m1, m2, m3, m4, m5]}\ndevices:\n");
    for (i, (x, y)) in at.iter().enumerate() {
        yaml += &format!("  - {{id: m{i}, class: mcu, pos: [{x}, {y}, 0]}}\n");
    }
    let devices = DeviceMapInput::from_yaml(&yaml).unwrap();
    let inst = ProblemInstance::new(&[24, 18], r(1, 10), r(1, 10)).with("alpha", r(1, 50));
    for mode in ["exact", "realtime"] {
        let mut settings = Settings::default();
        settings.set("mode", mode).unwrap();
        settings.set("latency_factor", "1").unwrap();
        let p = partition_instance(&equations::heat(), &inst, &devices, &settings, &PlanOptions::default()).unwrap_or_else(|e| panic!("{mode}: {}", e.to_json()));
        let part = p.plan.part_of_units(24 * 18).unwrap();
        let near = (0..24 * 18)
            .filter(|&u| {
                let (x, y) = ((u % 24) as f64 * 0.1, (u / 24) as f64 * 0.1);
                let d2 = |k: usize| (at[k].0 - x).powi(2) + (at[k].1 - y).powi(2);
                let own: usize = p.plan.parts[part[u]].device[1..].parse().unwrap();
                (0..6).all(|k| d2(own) <= d2(k) + 1e-9)
            })
            .count();
        assert!(near * 10 >= 24 * 18 * 8, "{mode}: {near} of 432 points are on their nearest device ({})", p.matching.label);
    }
}

/// A unit that only one device can finish in time goes there, whether it is split like the others or is the
/// global component; when no device can, the deadline is the error.
#[test]
fn a_heavy_unit_goes_to_the_device_that_finishes_it_in_time() {
    use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
    use dyne_split::plan::{partition_graph, Provenance};
    let mut global = Field::new(1, Reach::Global);
    global.role = FieldRole::Global;
    let fields = vec![Field::new(0, Reach::Finite { hops: 1 }), global];
    // a chain of six light units, a planner that needs 1e10 operations each second, a global unit as heavy
    let mut units: Vec<Unit> = (0..6).map(|u| Unit::new(u, 0, 1000, 64, r(1, 1))).collect();
    units.push(Unit::new(6, 0, 10_000_000_000, 64, r(1, 1)));
    units.push(Unit::new(7, 1, 10_000_000_000, 64, r(1, 1)));
    let slow = Timescale::Seconds(r(10, 1));
    let mut c = Vec::new();
    for u in 0..6u64 {
        if u > 0 {
            c.push(Coupling::new(u, u - 1, r(1, 1), slow, Kind::Flux, 8));
        }
        if u < 5 {
            c.push(Coupling::new(u, u + 1, r(1, 1), slow, Kind::Flux, 8));
        }
        c.push(Coupling::new(u, 7, r(1, 1), slow, Kind::Info, 8));
    }
    c.push(Coupling::new(6, 7, r(1, 1), slow, Kind::Info, 8));
    c.push(Coupling::new(7, 6, r(1, 1), slow, Kind::Info, 8));
    let graph = CouplingGraph::new(fields, units, c).unwrap();
    let map = |cloud: u64| {
        DeviceMapInput::from_yaml(&format!(
            "version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.001, devices: [a, b]}}\n  - {{id: wan, kind: wired, latency_s: 0.05, devices: [b, far]}}\ndevices:\n  - {{id: a, class: cpu, flops: 1000000000}}\n  - {{id: b, class: cpu, flops: 1000000000}}\n  - {{id: far, class: gpu, flops: {cloud}, location: cloud}}\n"
        ))
        .unwrap()
    };
    let mut settings = Settings::default();
    settings.set("mode", "realtime").unwrap();
    let go = |m: &DeviceMapInput| partition_graph(&graph, m, &settings, &Provenance::direct(), &PlanOptions::default());
    let p = go(&map(1_000_000_000_000)).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(p.plan.global.as_ref().unwrap().device, "far");
    let part = p.plan.part_of_units(8).unwrap();
    assert_eq!(p.plan.parts[part[6]].device, "far");
    // on their own: with the cloud every unit can run; without a fast enough device, or when the planner's
    // couplings are too fast for the way to the cloud, the planner is named (the global unit may go there anyway)
    let who = |g: &CouplingGraph, m: &DeviceMapInput, s: &Settings| -> Vec<(u64, &'static str)> {
        let supply = dyne_split::matching::Supply::from_device_graph(&m.resource().unwrap().graph());
        dyne_split::matching::units_out_of_time(g, &supply, s).into_iter().map(|(u, why, _)| (u, why)).collect()
    };
    assert_eq!(who(&graph, &map(1_000_000_000_000), &settings), []);
    assert_eq!(who(&graph, &map(1_000_000_000), &settings), [(6, "deadline"), (7, "deadline")]);
    assert_eq!(who(&graph, &map(1_000_000_000), &Settings::default()), []);
    let quick: Vec<Coupling> = graph.couplings().iter().map(|c| if c.src == 6 || c.dst == 6 { Coupling { timescale_s: Timescale::Seconds(r(1, 10)), ..c.clone() } } else { c.clone() }).collect();
    let quick = CouplingGraph::new(graph.fields().to_vec(), graph.units().to_vec(), quick).unwrap();
    assert_eq!(who(&quick, &map(1_000_000_000_000), &settings), [(6, "cloud")]);
    // a global unit fixed to a device stays there, here on one that cannot finish it in time
    let mut units = graph.units().to_vec();
    units[7].pin = Some("a".to_string());
    let fixed = CouplingGraph::new(graph.fields().to_vec(), units, graph.couplings().to_vec()).unwrap();
    let on = |g: &CouplingGraph, s: &Settings| partition_graph(g, &map(1_000_000_000_000), s, &Provenance::direct(), &PlanOptions::default());
    assert_eq!(on(&fixed, &Settings::default()).unwrap_or_else(|e| panic!("{}", e.to_json())).plan.global.unwrap().device, "a");
    assert_eq!(on(&fixed, &settings).err().expect("must stop").code.as_str(), "E_INFEASIBLE_COMPUTE");
    // the planner fits the cloud device, planner and global unit together do not
    assert_eq!(go(&map(15_000_000_000)).err().expect("must stop").code.as_str(), "E_INFEASIBLE_COMPUTE");
}

/// A realtime split is verified only where late values are shown to do no harm: for heat conduction, whose new values are
/// weighted means of earlier ones. For waves the plan says that it is not, and warns; on one device nothing arrives late.
#[test]
fn a_realtime_split_is_verified_only_where_late_values_do_no_harm() {
    let split = |t: &Template, mode: &str, devices: &str| {
        let mut settings = Settings::default();
        settings.set("mode", mode).unwrap();
        // (a microcontroller here is too slow for the step's own rate)
        settings.set("deadline_s", if mode == "realtime" { "1" } else { "none" }).unwrap();
        partition_instance(t, &instance(&[16, 16]), &DeviceMapInput::from_yaml(devices).unwrap(), &settings, &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json())).plan
    };
    let two = "version: 1\nnetworks:\n  - {id: lan, kind: wired, latency_s: 0.0001, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n";
    let fixed_point = two.replace("{id: b, class: cpu}", "{id: b, class: cpu, numeric: q15.16}");
    let one = "version: 1\nnetworks: []\ndevices:\n  - {id: a, class: cpu}\n";
    let warnings = |p: &dyne_split::plan::PartitionPlan| p.decisions.iter().filter(|d| d.rule == "W_STABILITY_UNVERIFIED").count();
    for (t, devices, verified) in [(equations::heat(), two, true), (equations::wave(), two, false), (equations::heat(), &fixed_point, false)] {
        let exact = split(&t, "exact", two).guarantees.stability;
        let plan = split(&t, "realtime", devices);
        let late = &plan.guarantees.stability;
        assert_eq!((exact.status.as_str(), late.status.as_str()), ("verified", if verified { "verified" } else { "unverified" }), "{devices}");
        assert_eq!(warnings(&plan), usize::from(!verified));
        let said = |key: &str| late.evidence.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str());
        if verified {
            assert_eq!(late.method, "weighted_mean_of_earlier_values");
            assert!(said("realtime: longest delay").unwrap().starts_with("any") && said("realtime: not shown").unwrap().contains("how far"), "{late:?}");
        } else {
            assert_eq!(late.method, exact.method);
            assert!(said("realtime").unwrap().contains("arrive late"), "{late:?}");
        }
        let alone = split(&t, "realtime", one);
        assert_eq!((alone.guarantees.stability.status.as_str(), alone.guarantees.stability.method.as_str(), warnings(&alone)), ("verified", exact.method.as_str(), 0));
    }
}

/// `W_LATENCY_MARGIN`: a cut edge whose time scale is below twice what the latency asks for (10 times the latency).
#[test]
fn a_small_margin_over_the_latency_is_a_warning() {
    use dyne_split::coupling::{Coupling, CouplingGraph, Field, Kind, Reach, Timescale, Unit};
    use dyne_split::plan::{partition_graph, Provenance};
    let made = |timescale: Rational, mode: &str| {
        let units = (0..2u64).map(|u| {
            let mut x = Unit::new(u, 0, 10, 10, r(1, 1));
            x.pin = Some(["a", "b"][u as usize].to_string());
            x
        });
        let c = |s, d| Coupling::new(s, d, r(1, 1), Timescale::Seconds(timescale), Kind::Info, 8);
        let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units.collect(), vec![c(0, 1), c(1, 0)]).unwrap();
        let y = "version: 1\nnetworks:\n  - {id: lan, kind: wired, latency_s: 0.01, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n";
        let mut settings = Settings::default();
        settings.set("mode", mode).unwrap();
        partition_graph(&graph, &DeviceMapInput::from_yaml(y).unwrap(), &settings, &Provenance::direct(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json())).plan
    };
    let warned = |timescale, mode| made(timescale, mode).decisions.iter().filter(|d| d.rule == "W_LATENCY_MARGIN" && d.interface == Some(0)).count();
    assert_eq!(warned(r(1, 10), "realtime"), 1, "0.1 s: just what 10 ms ask for");
    assert_eq!(warned(r(199, 1000), "realtime"), 1);
    assert_eq!(warned(r(2, 10), "realtime"), 0, "twice that");
    assert_eq!(warned(r(1, 10), "exact"), 0, "the synchronous mode waits");
}

/// What a plan says about fluxes is what its run does: conservation by a shared flux only where fluxes are sent and
/// both sides use one in the same step; the text counts fluxes where fluxes go; and a solve by iteration says that
/// its traffic is one iteration's.
#[test]
fn the_plan_claims_a_shared_flux_only_where_one_is_used() {
    let map = DeviceMapInput::from_yaml("version: 1\nnetworks:\n  - {id: n, kind: wired, latency_s: 0.001, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu, flops: 1000000}\n  - {id: b, class: cpu, flops: 1000000}\n  - {id: c, class: cpu, flops: 1000000}\n").unwrap();
    let made = |t: &Template, inst: &ProblemInstance, settings: &Settings| {
        partition_instance(t, inst, &map, settings, &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json())).plan
    };
    let text_of = |p: &dyne_split::plan::PartitionPlan, rule: &str| p.decisions.iter().find(|d| d.rule == rule && d.interface == Some(0)).unwrap().text.clone();
    let mut heat = ProblemInstance::new(&[8, 6], r(1, 1), r(1, 1000));
    heat.coefficients.insert("alpha".to_string(), dyne_split::template::Coefficient { reference: r(1, 10), values: None });
    let t = dyne_split::entries::builtin_template("heat").unwrap();
    let exact = made(&t, &heat, &Settings::default());
    assert_eq!(exact.guarantees.conservation.len(), 1);
    let i = &exact.interfaces[0];
    let cross = text_of(&exact, "REQ-SP-7");
    assert!(cross.contains(&format!("{} fluxes go from part {}", i.variables, i.a)) && cross.contains("values back"), "{cross}");
    assert_eq!(i.exchange.bytes_a_to_b, 8 * i.variables);
    let basis = |p: &dyne_split::plan::PartitionPlan| p.decisions.iter().filter(|d| d.rule == "REQ-TRAF-1").map(|d| d.evidence.clone()).collect::<Vec<_>>();
    assert!(basis(&exact).is_empty());
    let late = made(&t, &heat, &Settings { mode: dyne_split::matching::Mode::Realtime, latency_factor: 1, ..Settings::default() });
    assert!(late.guarantees.conservation.is_empty());
    assert!(!late.interfaces.is_empty() && text_of(&late, "REQ-SP-3").contains("conservation is not guaranteed"));
    // values are sent: no shared flux
    let lbm = made(&dyne_split::entries::builtin_template("lbm").unwrap(), &{
        let mut x = ProblemInstance::new(&[8, 6], r(1, 1), r(1, 1));
        x.coefficients.insert("tau".to_string(), dyne_split::template::Coefficient { reference: r(1, 1), values: None });
        x
    }, &Settings::default());
    assert!(lbm.guarantees.conservation.is_empty() && !text_of(&lbm, "REQ-SP-7").contains("fluxes"));
    let poisson = made(&equations::poisson(), &ProblemInstance::new(&[8, 6], r(1, 1), r(1, 1000)), &Settings::default());
    assert!(text_of(&poisson, "REQ-SP-3").contains("values are sent, not fluxes"));
    let stated = basis(&poisson);
    assert_eq!(stated.len(), 1);
    let value = |k: &str| stated[0].iter().find(|(x, _)| x == k).unwrap().1.clone();
    assert_eq!((value("basis").as_str(), value("max_iterations_per_step").as_str()), ("one_iteration_per_step", "10000"));
    assert_eq!(value("interface_bytes_per_second_at_most"), poisson.traffic.total.interface.checked_mul(r(10_000, 1)).unwrap().text());
}

/// A part on a microcontroller is a module, and modules send values both ways where the plan's own run sends fluxes
/// one way: the plan says so with the bytes, which are what the modules' configurations list.
#[test]
fn the_plan_says_what_a_module_sends() {
    use dyne_wire::abi::split::{CFG_SEND_RUN, RUN_SCALE};
    let file = dyne_split::problem_file::parse("[problem]\nkind = \"heat\"\ngrid = [12, 9]\nspacing = 1\ndt = 1\nsteps = 3\n\n[coefficients]\nalpha = 0.1\n").unwrap();
    let map = "version: 1\nnetworks:\n  - {id: n, kind: wired, latency_s: 0.0001, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu, flops: 20000}\n  - {id: b, class: mcu, flops: 20000, numeric: f64}\n  - {id: c, class: mcu, flops: 20000, numeric: f64}\n";
    let mut p = partition_instance(&file.template(), &file.instance, &DeviceMapInput::from_yaml(map).unwrap(), &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    dyne_split::part_module::add_modules(&mut p, &file, None).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let modules: Vec<_> = p.modules.iter().map(|(_, bytes)| dyne_split::part_module::read_part_module(bytes).unwrap()).collect();
    assert!(!modules.is_empty());
    let (mut said, mut differs) = (0, false);
    for i in &p.plan.interfaces {
        let stated = p.plan.decisions.iter().find(|d| d.rule == "REQ-EXC-2" && d.interface == Some(i.id));
        let ends: Vec<&dyne_split::board::BoardConfig> = modules.iter().filter(|m| m.idx == i.a || m.idx == i.b).collect();
        assert_eq!(stated.is_some(), !ends.is_empty());
        for m in ends {
            let (key, planned) = if m.idx == i.a { ("module_bytes_a_to_b", i.exchange.bytes_a_to_b) } else { ("module_bytes_b_to_a", i.exchange.bytes_b_to_a) };
            let other = i.a + i.b - m.idx;
            let face = m.links.iter().position(|l| l.1 == other).unwrap() as u32;
            // a run of sent values is `length * RUN_SCALE + first`
            let sent: u64 = m.cfg.iter().filter(|(k, _)| *k == CFG_SEND_RUN + face).map(|(_, v)| *v as u64 / RUN_SCALE as u64).sum();
            let evidence = &stated.unwrap().evidence;
            assert_eq!(evidence.iter().find(|(k, _)| k == key).unwrap().1, (8 * sent).to_string());
            differs |= 8 * sent != planned;
            said += 1;
        }
    }
    assert!(said >= 2, "{said}");
    assert!(differs, "a cut with corners: more faces than values");
}

/// A synchronous plan of a model that nothing here computes says that no run has shown its equivalence.
#[test]
fn a_plan_nothing_runs_says_that_its_equivalence_was_not_shown() {
    let graph = dyne_split::entries::builtin("heat", &{
        let mut x = ProblemInstance::new(&[12], r(1, 1), r(1, 1));
        x.coefficients.insert("alpha".to_string(), dyne_split::template::Coefficient { reference: r(1, 10), values: None });
        x
    })
    .unwrap();
    let map = DeviceMapInput::from_nodes(2).unwrap();
    let note = |p: Partitioned| p.plan.analysis.notes.iter().any(|n| n == dyne_split::plan::NOT_RUN);
    let split = |provenance: &dyne_split::plan::Provenance| dyne_split::plan::partition_graph(&graph.graph, &map, &Settings::default(), provenance, &PlanOptions::default()).unwrap();
    assert!(note(split(&dyne_split::plan::Provenance::direct())));
    assert!(!note(split(&dyne_split::plan::Provenance::default())));
}

/// Why a device has no part: too few units for all, or no gain by it.
#[test]
fn the_reason_for_a_device_without_a_part_is_the_right_one() {
    let reason = |cells: u32, flops: u64, parts: dyne_split::matching::Parts| {
        let mut heat = ProblemInstance::new(&[cells], r(1, 1), r(1, 1000));
        heat.coefficients.insert("alpha".to_string(), dyne_split::template::Coefficient { reference: r(1, 10), values: None });
        let map = format!("version: 1\nnetworks:\n  - {{id: n, kind: wired, latency_s: 0.001, devices: [a, b, c]}}\ndevices:\n  - {{id: a, class: cpu, flops: {flops}}}\n  - {{id: b, class: cpu, flops: {flops}}}\n  - {{id: c, class: cpu, flops: {flops}}}\n");
        let p = partition_instance(&dyne_split::entries::builtin_template("heat").unwrap(), &heat, &DeviceMapInput::from_yaml(&map).unwrap(), &Settings { parts, ..Settings::default() }, &PlanOptions::default()).unwrap().plan;
        p.decisions.iter().find(|d| d.text.contains("get no part")).map(|d| d.text.clone()).unwrap_or_default()
    };
    use dyne_split::matching::Parts;
    assert!(reason(2, 1_000_000, Parts::All).contains("too few units"));
    // two cells whose work is long against the latency: both are alone on a device
    assert!(reason(2, 100, Parts::Auto).contains("too few units"));
    assert!(reason(64, 1_000_000_000, Parts::Auto).contains("would not shorten the step"));
    assert_eq!(reason(3, 1_000_000, Parts::All), "");
}
