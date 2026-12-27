//! A run's measured traffic in the plan's classes: for the built-in heat run and for a solve with a global
//! component the measured bytes per second equal the plan's (issue #561, REQ-TRAF-1).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::builtin_run::run_builtin;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::global::solve_plan;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{equations, Boundary, ProblemInstance};
use dyne_split::traffic::{measured_traffic, RunCounts};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

/// Two networks in a line: pc-0 and pc-1 on one, pc-1 and pc-2 on the other.
const LINE: &str = "version: 1\nnetworks:\n  - id: left\n    kind: wired\n    devices: [pc-0, pc-1]\n  - id: right\n    kind: wired\n    devices: [pc-1, pc-2]\ndevices:\n  - id: pc-0\n    class: cpu\n  - id: pc-1\n    class: cpu\n  - id: pc-2\n    class: cpu\n";

#[test]
fn a_heat_run_measures_the_plans_interface_traffic() {
    let inst = ProblemInstance::new(&[48], r(1, 20), r(1, 1000)).with("alpha", r(5, 16));
    let map = DeviceMapInput::from_yaml(LINE).unwrap();
    let p = partition_instance(&equations::heat(), &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let table = p.plan.exchange_table(&p.demand).unwrap();
    let initial: Vec<f64> = (0..48).map(|i| 1.0 + (i % 7) as f64 * 0.125).collect();
    let steps = 40;
    let run = run_builtin("heat", &inst, &initial, Some(&table), steps).unwrap();
    let t = measured_traffic(&p.plan, &RunCounts { steps, measured: &run.measured, summaries: 0, corrections: 0 }).unwrap();
    assert!(!t.total.interface.is_zero());
    assert_eq!(t.total.interface, p.plan.traffic.total.interface);
    assert_eq!(t.networks.len(), 2);
    for ((id, row), (planned_id, planned)) in t.networks.iter().zip(&p.plan.traffic.networks) {
        assert_eq!(id, planned_id);
        assert_eq!(row.interface, planned.interface, "{id}");
        assert!(row.raw_sensor.is_zero() && row.summary.is_zero());
        assert_eq!(row.centralized_baseline, planned.centralized_baseline);
    }
    // half the bytes: half the figure
    let mut half = run.measured.clone();
    for m in &mut half {
        m.bytes /= 2;
    }
    let h = measured_traffic(&p.plan, &RunCounts { steps, measured: &half, summaries: 0, corrections: 0 }).unwrap();
    assert_eq!(h.total.interface.checked_add(h.total.interface), Some(t.total.interface));
    assert!(measured_traffic(&p.plan, &RunCounts { steps: 0, measured: &run.measured, summaries: 0, corrections: 0 }).is_err());
}

#[test]
fn a_solve_measures_summaries_and_corrections() {
    let mut inst = ProblemInstance::new(&[48], Rational::ONE, Rational::ONE);
    inst.boundary = Boundary::Fixed;
    let map = DeviceMapInput::from_yaml(LINE).unwrap();
    let p = partition_instance(&equations::poisson(), &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert!(p.plan.global.is_some());
    let run = solve_plan(&p.demand, &p.plan, &[0.5; 48], true).unwrap();
    assert!(run.converged);
    // the plan counts one exchange, one summary and one correction per step; the run did `iterations` exchanges
    // and summaries and one correction fewer in its one step
    let t = measured_traffic(&p.plan, &RunCounts { steps: 1, measured: &run.measured, summaries: run.summaries, corrections: run.corrections }).unwrap();
    let times = |x: Rational, n: u64| x.checked_mul(Rational::from_int(n)).unwrap();
    assert_eq!(t.total.interface, times(p.plan.traffic.total.interface, run.iterations));
    let np = p.plan.parts.len() as u64;
    let (planned, measured) = (p.plan.traffic.total.summary, t.total.summary);
    assert!(!planned.is_zero());
    // per remote part: 16 bytes up per iteration, 8 * np down per correction; the plan: (2 + np) * 8 per step
    let per_part_planned = (2 + np) * 8;
    let per_part_measured = run.iterations * 16 + (run.corrections / np) * np * 8;
    assert_eq!(times(measured, per_part_planned), times(planned, per_part_measured));
    let sum = t.networks.iter().fold(Rational::ZERO, |a, (_, r)| a.checked_add(r.summary).unwrap());
    let planned_sum = p.plan.traffic.networks.iter().fold(Rational::ZERO, |a, (_, r)| a.checked_add(r.summary).unwrap());
    assert_eq!(times(sum, per_part_planned), times(planned_sum, per_part_measured));
}
