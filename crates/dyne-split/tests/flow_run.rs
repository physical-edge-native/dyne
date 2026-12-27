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
