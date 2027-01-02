//! Upwind advection whose flow reverses during the run: the interfaces concerned switch to both directions at the
//! same step on both sides, and the split run stays bit-exact against one device (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::flow_run::{run_advection, run_advection_single};
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, PlanOptions};
use dyne_split::problem_file::parse;

fn devices(n: usize) -> String {
    let ids: Vec<String> = (0..n).map(|i| format!("pc-{i}")).collect();
    let mut y = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in ids {
        y.push_str(&format!("  - id: {id}\n    class: cpu\n"));
    }
    y
}

fn problem(flow: &str, boundary: &str) -> dyne_split::problem_file::ProblemFile {
    let text = format!(
        "[problem]\nkind = \"advection_upwind\"\ngrid = [16, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 60\n[flow]\n{flow}\n[boundary]\nkind = \"{boundary}\"\n"
    );
    parse(&text).unwrap_or_else(|e| panic!("{e}"))
}

fn start() -> Vec<f64> {
    (0..16 * 12).map(|i| 1.0 + (i % 5) as f64 * 0.25 + if i % 16 > 7 { 0.5 } else { 0.0 }).collect()
}

#[test]
fn a_reversal_switches_the_interfaces_and_keeps_the_bits() {
    for boundary in ["insulated", "fixed", "periodic"] {
        // a flow across both axes, so that every interface carries values one way; x reverses at step 20, y at 40
        let f = problem("velocity_schedule = [[0, 10, 4], [20, -10, 4], [40, -10, -4]]", boundary);
        let map = DeviceMapInput::from_yaml(&devices(4)).unwrap();
        let part = partition_instance(&f.template(), &f.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let table = part.plan.exchange_table(&part.demand).unwrap();
        assert!(!table.flows.is_empty(), "the split has interfaces across the flow");
        // one way only before the reversal (a periodic grid can have both directions around the wrap)
        if boundary != "periodic" {
            for fl in &table.flows {
                assert!(!table.flows.iter().any(|g| g.from == fl.to && g.to == fl.from), "one-way interfaces");
            }
        }
        let initial = start();
        let run = run_advection(&f.instance, &f.velocity_schedule, &initial, &table, f.steps).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let one = run_advection_single(&f.instance, &f.velocity_schedule, &initial, f.steps).unwrap();
        for (s, (a, b)) in run.states.iter().zip(&one).enumerate() {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{boundary}: step {} differs from one device", s + 1);
        }
        // the switches happen exactly at the steps where the schedule turns the flow, never earlier
        assert!(!run.switches.is_empty());
        assert!(run.switches.iter().all(|w| w.step == 20 || w.step == 40), "{:?}", run.switches);
        assert!(run.switches.iter().any(|w| w.step == 20));
        // a pair switches once, and from then on exchanges both ways every step
        for w in &run.switches {
            assert_eq!(run.switches.iter().filter(|x| (x.a, x.b) == (w.a, w.b)).count(), 1);
            for (from, to) in [(w.a, w.b), (w.b, w.a)] {
                let m = run.measured.iter().find(|m| (m.from, m.to) == (from, to)).expect("both directions exchange");
                assert!(m.bytes_per_exchange_both_ways > 0 && m.exchanges >= f.steps - w.step);
            }
        }
        // the flow really turned: the run differs from the one that keeps the first velocity
        let steady = run_advection_single(&f.instance, &Default::default(), &initial, f.steps).unwrap();
        assert_eq!(steady[19], one[19]);
        assert_ne!(steady[59], one[59]);
    }
}

#[test]
fn a_steady_flow_never_switches_and_sends_what_the_plan_says() {
    let f = problem("velocity = [10, 4]", "insulated");
    let map = DeviceMapInput::from_yaml(&devices(4)).unwrap();
    let part = partition_instance(&f.template(), &f.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap();
    let table = part.plan.exchange_table(&part.demand).unwrap();
    let run = run_advection(&f.instance, &f.velocity_schedule, &start(), &table, f.steps).unwrap();
    assert!(run.switches.is_empty());
    assert_eq!(run.measured.len(), table.flows.len());
    for (m, fl) in run.measured.iter().zip(&table.flows) {
        let i = &part.plan.interfaces[fl.interface];
        let planned = if fl.from == i.a { i.exchange.bytes_a_to_b } else { i.exchange.bytes_b_to_a };
        assert_eq!((m.from, m.to, m.exchanges, m.bytes_per_exchange, m.bytes_per_exchange_both_ways), (fl.from, fl.to, f.steps, planned, 0));
    }
    // along x only, cut along the flow: nothing is exchanged at all, until the flow turns across the cut
    let along = problem("velocity_schedule = [[0, 10, 0], [30, 10, 4]]", "insulated");
    let part = partition_instance(&along.template(), &along.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap();
    let table = part.plan.exchange_table(&part.demand).unwrap();
    assert!(table.flows.is_empty());
    let run = run_advection(&along.instance, &along.velocity_schedule, &start(), &table, along.steps).unwrap();
    let one = run_advection_single(&along.instance, &along.velocity_schedule, &start(), along.steps).unwrap();
    assert_eq!(run.states, one);
    assert!(run.switches.iter().all(|w| w.step == 30 && w.interface.is_none()) && !run.switches.is_empty());
    assert!(run.measured.iter().all(|m| m.exchanges == 30));
}

#[test]
fn faults_are_reported() {
    let f = problem("velocity = [10, 4]", "insulated");
    let map = DeviceMapInput::from_yaml(&devices(2)).unwrap();
    let part = partition_instance(&f.template(), &f.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap();
    let mut table = part.plan.exchange_table(&part.demand).unwrap();
    // a table that lost its exchange, with a flow that has not changed
    table.flows.clear();
    let e = run_advection(&f.instance, &f.velocity_schedule, &start(), &table, 5).unwrap_err();
    assert_eq!(e.code.as_str(), "E_PLAN_INVALID");
    // a velocity of the schedule that is too fast: C = 30 * 0.001 / 0.05 = 3/5 > 1/2
    let fast = problem("velocity_schedule = [[0, 10, 4], [10, 30, 4]]", "insulated");
    let e = run_advection_single(&fast.instance, &fast.velocity_schedule, &start(), 60).unwrap_err();
    assert_eq!(e.code.as_str(), "E_UNSTABLE");
    assert_eq!(run_advection_single(&f.instance, &f.velocity_schedule, &[0.0; 3], 1).unwrap_err().code.as_str(), "E_BAD_INPUT");
}

/// With the plan's own table for the switched exchange, the bytes after a switch are the plan's
/// `exchange.if_reversed`, and the bits are still those of one device.
#[test]
fn a_reversal_follows_the_plans_both_ways_table() {
    use dyne_split::flow_run::run_advection_tables;
    for boundary in ["insulated", "fixed"] {
        let f = problem("velocity_schedule = [[0, 10, 4], [20, -10, 4], [40, -10, -4]]", boundary);
        let map = DeviceMapInput::from_yaml(&devices(4)).unwrap();
        let part = partition_instance(&f.template(), &f.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let table = part.plan.exchange_table(&part.demand).unwrap();
        let reversed = part.plan.exchange_table_both_ways(&part.demand).unwrap();
        let initial = start();
        let run = run_advection_tables(&f.instance, &f.velocity_schedule, &initial, &table, Some(&reversed), f.steps).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let one = run_advection_single(&f.instance, &f.velocity_schedule, &initial, f.steps).unwrap();
        for (s, (a, b)) in run.states.iter().zip(&one).enumerate() {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{boundary}: step {} differs from one device", s + 1);
        }
        assert!(!run.switches.is_empty());
        for w in &run.switches {
            let i = &part.plan.interfaces[w.interface.expect("the pair has an interface")];
            assert_eq!((i.a, i.b), (w.a, w.b));
            let r = i.if_reversed.as_ref().expect("a one-way interface says what it switches to");
            let (ab, ba) = (r.bytes_a_to_b, r.bytes_b_to_a);
            let sent = |from: usize, to: usize| run.measured.iter().find(|m| (m.from, m.to) == (from, to)).map_or(0, |m| m.bytes_per_exchange_both_ways);
            assert_eq!((sent(w.a, w.b), sent(w.b, w.a)), (ab, ba), "{boundary}: interface {}", i.id);
        }
        // a table for another split is refused
        let mut other = reversed.clone();
        other.part.swap(0, 16 * 12 - 1);
        let e = run_advection_tables(&f.instance, &f.velocity_schedule, &initial, &table, Some(&other), f.steps).unwrap_err();
        assert_eq!(e.code, dyne_split::error::ErrorCode::PlanInvalid);
    }
    // a flow that starts along an axis where the plan had none: parts cut along the flow have no interface, and start an
    // exchange of their own at that step (it is recorded without one)
    let f = problem("velocity_schedule = [[0, 10, 0], [20, 10, 4]]", "insulated");
    let map = DeviceMapInput::from_yaml(&devices(4)).unwrap();
    let part = partition_instance(&f.template(), &f.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let table = part.plan.exchange_table(&part.demand).unwrap();
    let reversed = part.plan.exchange_table_both_ways(&part.demand).unwrap();
    let crosses_y = (0..16 * 11).any(|p| table.part[p] != table.part[p + 16]);
    let run = run_advection_tables(&f.instance, &f.velocity_schedule, &start(), &table, Some(&reversed), f.steps).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(run.states, run_advection_single(&f.instance, &f.velocity_schedule, &start(), f.steps).unwrap());
    assert!(crosses_y && !run.switches.is_empty() && run.switches.iter().all(|w| w.step == 20 && w.interface.is_none()), "{:?}", run.switches);
}

/// `dyne partition` of a flow with a schedule writes at every interface what it is to switch to: all units next to the
/// other part. The run takes it from there, and `dyne verify` finds a plan that prepares something else. That includes a diagonal flow, where a pair of parts needs values it was not reading before.
#[test]
fn the_run_takes_the_prepared_exchange_from_the_plan() {
    use dyne_split::commands::{self, Input, PartitionSettings, RunSettings};
    use dyne_split::plan::PartitionPlan;
    let dir = std::env::temp_dir().join(format!("dyne-prepared-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut switched = 0;
    for (n, boundary) in ["insulated", "periodic"].into_iter().enumerate() {
        for (k, schedule) in ["[[0, 10, 4], [4, -10, 4], [8, -10, -4]]", "[[0, 10, 0], [4, -10, 4]]", "[[0, 0, 4], [3, 10, -4], [6, 0, 0], [9, -10, 0]]"].into_iter().enumerate() {
            let (file, out) = (dir.join("flow.toml"), dir.join(format!("out-{n}-{k}")));
            std::fs::write(&file, format!("[problem]\nkind = \"advection_upwind\"\ngrid = [16, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 12\n[flow]\nvelocity_schedule = {schedule}\n[boundary]\nkind = \"{boundary}\"\n")).unwrap();
            let input = Input::read(&file).unwrap();
            let map = DeviceMapInput::from_yaml(&devices(5)).unwrap();
            let part = commands::partition(&input, &map, &PartitionSettings::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
            commands::write_output(&out, &input, &map, &part).unwrap();
            commands::verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));
            let run = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap_or_else(|e| panic!("{}", e.to_json()));
            assert_eq!(run.equal_to_single, Some(true), "{}", run.text);
            // every unit next to the other part, both ways
            let of = |u: u64| part.plan.parts.iter().position(|p| p.units.iter().any(|&(a, b)| (a..=b).contains(&u))).unwrap();
            for i in &part.plan.interfaces {
                let Some(r) = &i.if_reversed else { continue };
                let list = |units: &[(u64, u64)]| units.iter().flat_map(|&(a, b)| a..=b).collect::<Vec<u64>>();
                for (units, bytes, from, to) in [(&r.units_a_to_b, r.bytes_a_to_b, i.a, i.b), (&r.units_b_to_a, r.bytes_b_to_a, i.b, i.a)] {
                    let next = |u: u64| {
                        let (x, y) = (u % 16, u / 16);
                        let wrap = boundary == "periodic";
                        [(x > 0 || wrap).then(|| (x + 15) % 16 + 16 * y), (x < 15 || wrap).then(|| (x + 1) % 16 + 16 * y), (y > 0 || wrap).then(|| x + 16 * ((y + 11) % 12)), (y < 11 || wrap).then(|| x + 16 * ((y + 1) % 12))].into_iter().flatten().any(|w| of(w) == to)
                    };
                    let want: Vec<u64> = (0..192).filter(|&u| of(u) == from && next(u)).collect();
                    assert_eq!((list(units), bytes), (want.clone(), 8 * want.len() as u64), "{schedule} {boundary}: interface {}", i.id);
                }
            }
            switched += run.text.matches("exchange both ways from here on").count();
            // a plan that prepares one unit less is not the one of its inputs
            let text = std::fs::read_to_string(out.join("plan.json")).unwrap();
            let mut plan = PartitionPlan::from_json(&text).unwrap();
            if let Some(r) = plan.interfaces.iter_mut().find_map(|i| i.if_reversed.as_mut()) {
                r.units_a_to_b[0].0 += 1;
                if r.units_a_to_b[0].0 > r.units_a_to_b[0].1 {
                    r.units_a_to_b.remove(0);
                }
                std::fs::write(out.join("plan.json"), plan.to_json()).unwrap();
                let e = commands::verify(&out).unwrap_err();
                assert!(e.code.as_str() == "E_PLAN_INVALID" && e.message.contains("if_reversed"), "{}", e.to_json());
            }
        }
    }
    assert!(switched > 5, "{switched}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// On boards (issue #575): every board knows all velocities of the run, and neighbours exchange what any of them needs.
#[test]
fn the_modules_give_the_bits_of_one_device_when_the_flow_turns() {
    use dyne_split::builtin_run::Arithmetic;
    use dyne_split::flow_run::run_advection_single_in;
    use dyne_split::part_module::{flux_part_modules_in, run_part_modules, solver_for};
    for boundary in ["insulated", "fixed", "periodic"] {
        let f = problem("velocity_schedule = [[0, 10, 4], [20, -10, 4], [40, -10, -4], [41, 0, 0], [45, 3, 0]]", boundary);
        let initial = f.initial_state().unwrap();
        let split = dyne_split::Split { device: (0..initial.len()).map(|v| v * 3 / initial.len()).collect() };
        for arithmetic in [Arithmetic::F64, Arithmetic::F32] {
            let modules = flux_part_modules_in(solver_for(1).unwrap(), arithmetic, &f, &split).unwrap_or_else(|e| panic!("{}", e.to_json()));
            let bytes: Vec<&[u8]> = modules.iter().map(|m| m.bytes.as_slice()).collect();
            // (before, at and after every change)
            for steps in [1, 20, 21, 40, 41, 42, 46, 60] {
                let got = run_part_modules(&bytes, steps, &dyne_split::netrun::NetOptions::new(0.2, 1000, 1500)).unwrap().0;
                let want = run_advection_single_in(arithmetic, &f.instance, &f.velocity_schedule, &initial, steps).unwrap();
                assert!(got.iter().zip(want.last().unwrap()).all(|(a, b)| a.to_bits() == b.to_bits()), "{boundary}, {steps} steps");
            }
        }
    }
    // more velocities than a board holds
    let many: Vec<String> = (0..33).map(|s| format!("[{s}, {}, 0]", 1 + s % 2)).collect();
    let f = problem(&format!("velocity_schedule = [{}]", many.join(", ")), "insulated");
    let split = dyne_split::Split { device: vec![0; f.initial_state().unwrap().len()] };
    let e = flux_part_modules_in(solver_for(1).unwrap(), Arithmetic::F64, &f, &split).unwrap_err();
    assert!(e.to_json().contains("33 velocities"), "{}", e.to_json());
}
