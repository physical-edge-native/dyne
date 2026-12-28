//! A scalar carried by the airflow: the airflow's interfaces are both ways at every step, the scalar's exchange
//! follows the airflow's velocity face by face, and the split run equals one device bit for bit (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::builtin_template;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Flow, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{Boundary, ProblemInstance};
use dyne_split::transport_run::{run_transport, run_transport_single};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

fn devices(n: usize) -> String {
    let ids: Vec<String> = (0..n).map(|i| format!("pc-{i}")).collect();
    let mut y = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in ids {
        y.push_str(&format!("  - id: {id}\n    class: cpu\n"));
    }
    y
}

#[test]
fn the_scalar_follows_the_airflow_and_the_split_run_keeps_the_bits() {
    for boundary in [Boundary::Insulated, Boundary::Periodic] {
        let (nx, ny, nz) = (8usize, 6usize, 5usize);
        let mut inst = ProblemInstance::new(&[8, 6, 5], r(1, 1), r(1, 1)).with("tau", r(3, 5));
        inst.boundary = boundary;
        let n = nx * ny * nz;
        // denser air on one side: it sloshes back and forth, so the flow at a face turns during the run
        let density: Vec<f64> = (0..n).map(|i| 1.0 + if i % nx < nx / 2 { 0.05 } else { 0.0 } + 0.01 * ((i / nx) % ny) as f64).collect();
        // a blob of the scalar in one corner region
        let scalar: Vec<f64> = (0..n).map(|i| if i % nx < 3 && (i / nx) % ny < 3 { 1.0 } else { 0.125 }).collect();
        let steps = 60;
        let map = DeviceMapInput::from_yaml(&devices(4)).unwrap();
        let part = partition_instance(&builtin_template("lbm").unwrap(), &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap();
        // the airflow's interfaces are both ways, whatever the flow does
        assert!(!part.plan.interfaces.is_empty());
        assert!(part.plan.interfaces.iter().all(|i| i.exchange.direction == Flow::Both));
        let table = part.plan.exchange_table(&part.demand).unwrap();

        let (one, one_air) = run_transport_single(&inst, &density, &scalar, steps).unwrap();
        let run = run_transport(&inst, &density, &scalar, &table, steps).unwrap_or_else(|e| panic!("{}", e.to_json()));
        for (s, (a, b)) in run.scalar.iter().zip(&one).enumerate() {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{boundary:?}: the scalar differs at step {}", s + 1);
        }
        assert!(run.air.iter().zip(&one_air).all(|(x, y)| x.to_bits() == y.to_bits()));
        // the airflow sends its populations both ways at every step
        for (m, f) in run.measured.iter().zip(&table.flows) {
            assert_eq!((m.exchanges, m.air_bytes_per_exchange), (steps, 152 * f.units.len() as u64));
            assert!(run.measured.iter().any(|o| (o.from, o.to) == (m.to, m.from)));
            // the scalar goes one way per face: never more values than faces could carry, and fewer than both ways
            assert!(m.scalar_bytes_max_per_step <= 8 * f.units.len() as u64);
        }
        // the scalar moved, its total stayed, and the flow turned at some cut face during the run
        assert_ne!(one[59], scalar);
        let (before, after): (f64, f64) = (scalar.iter().sum(), one[59].iter().sum());
        assert!(((after - before) / before).abs() < 1e-12, "{boundary:?}: the scalar's total went from {before} to {after}");
        assert!(run.face_turns > 0, "{boundary:?}: no face turned");
        let sent: u64 = run.measured.iter().map(|m| m.scalar_bytes).sum();
        let both_ways: u64 = table.flows.iter().map(|f| 8 * f.units.len() as u64 * steps).sum();
        assert!(sent > 0 && sent < both_ways);
    }
}

#[test]
fn faults_are_reported() {
    let inst = ProblemInstance::new(&[6, 6, 4], r(1, 1), r(1, 1)).with("tau", r(3, 5));
    let code = |e: dyne_split::error::SplitError| e.code.as_str().to_string();
    assert_eq!(code(run_transport_single(&inst, &[1.0; 3], &[0.0; 144], 1).unwrap_err()), "E_BAD_INPUT");
    // a density jump so large that the air moves faster than the scheme can carry a scalar
    let wild: Vec<f64> = (0..144).map(|i| if i % 6 < 3 { 20.0 } else { 0.05 }).collect();
    assert_eq!(code(run_transport_single(&inst, &wild, &[1.0; 144], 50).unwrap_err()), "E_UNSTABLE");
    let map = DeviceMapInput::from_yaml(&devices(2)).unwrap();
    let part = partition_instance(&builtin_template("lbm").unwrap(), &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap();
    let mut table = part.plan.exchange_table(&part.demand).unwrap();
    table.flows.truncate(1);
    assert_eq!(code(run_transport(&inst, &[1.0; 144], &[1.0; 144], &table, 2).unwrap_err()), "E_PLAN_INVALID");
}

#[test]
fn a_two_dimensional_airflow_carries_a_concentration_in_the_two_field_plan() {
    use dyne_split::template::equations::lbm_with_scalar;
    let (nx, ny) = (16usize, 12usize);
    let inst = ProblemInstance::new(&[16, 12], r(1, 1), r(1, 1)).with("tau", r(3, 5)).with("u_ref", r(1, 10));
    let n = nx * ny;
    let template = lbm_with_scalar(false);
    let map = DeviceMapInput::from_yaml(&devices(4)).unwrap();
    let part = partition_instance(&template, &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    // a cell's airflow unit and its concentration unit share a group, so they are on the same part
    let graph = dyne_split::template::instantiate(&template, &inst).unwrap().graph;
    assert_eq!(graph.len(), 2 * n);
    assert_eq!(graph.groups().len(), n);
    assert!((0..n).all(|v| graph.unit(v as u64).group == Some(v as u64) && graph.unit((n + v) as u64).group == Some(v as u64)));
    assert!((0..n).all(|v| part.matching.part[v] == part.matching.part[n + v]));
    assert!(part.plan.interfaces.iter().all(|i| i.exchange.direction == Flow::Both));
    let table = part.plan.exchange_table(&part.demand).unwrap();
    assert_eq!(table.part.len(), 2 * n);

    let density: Vec<f64> = (0..n).map(|i| 1.0 + if i % nx < nx / 2 { 0.05 } else { 0.0 } + 0.01 * (i / nx) as f64).collect();
    let scalar: Vec<f64> = (0..n).map(|i| if i % nx < 4 && i / nx < 4 { 1.0 } else { 0.125 }).collect();
    let steps = 80;
    let (one, one_air) = run_transport_single(&inst, &density, &scalar, steps).unwrap();
    let run = run_transport(&inst, &density, &scalar, &table, steps).unwrap_or_else(|e| panic!("{}", e.to_json()));
    for (s, (a, b)) in run.scalar.iter().zip(&one).enumerate() {
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "the concentration differs at step {}", s + 1);
    }
    assert_eq!(run.air.len(), 9 * n);
    assert!(run.air.iter().zip(&one_air).all(|(x, y)| x.to_bits() == y.to_bits()));
    let (before, after): (f64, f64) = (scalar.iter().sum(), one[79].iter().sum());
    assert!(((after - before) / before).abs() < 1e-12);
    assert_ne!(one[79], scalar);
    // nine populations per cell both ways every step; the concentration only from the upstream side
    for m in &run.measured {
        assert_eq!(m.exchanges, steps);
        assert_eq!(m.air_bytes_per_exchange % 72, 0);
        assert!(m.scalar_bytes_max_per_step <= m.air_bytes_per_exchange / 9);
    }
    assert!(run.face_turns > 0);
    // the airflow's own plan (one unit per cell) runs the same thing
    let air_only = partition_instance(&dyne_split::template::equations::lbm2d(), &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap();
    let air_table = air_only.plan.exchange_table(&air_only.demand).unwrap();
    assert_eq!(run_transport(&inst, &density, &scalar, &air_table, steps).unwrap().scalar, one);
}

/// The flow the couplings were computed for (`u_ref`) is checked against the flow that comes out, at every step.
#[test]
fn an_airflow_faster_than_the_plan_assumed_stops_the_run() {
    let base = ProblemInstance::new(&[16, 12], r(1, 1), r(1, 1)).with("tau", r(3, 5));
    let n = 16 * 12;
    let density: Vec<f64> = (0..n).map(|i| 1.0 + if i % 16 < 8 { 0.05 } else { 0.0 }).collect();
    let scalar = vec![1.0; n];
    let table = dyne_split::exec::ExchangeTable { part: vec![0; n], parts: 1, flows: Vec::new(), interval: vec![1; n] };
    // without u_ref nothing was assumed; with a large one the run is the same
    let (free, _) = run_transport_single(&base, &density, &scalar, 30).unwrap();
    assert_eq!(run_transport_single(&base.clone().with("u_ref", r(1, 10)), &density, &scalar, 30).unwrap().0, free);
    // the step where the flow first passes a small one, named by both runs alike; before it all is well
    let slow = base.with("u_ref", r(1, 100));
    let e = run_transport_single(&slow, &density, &scalar, 30).unwrap_err();
    assert_eq!(e.code, dyne_split::error::ErrorCode::BadInput);
    let text = e.to_json();
    let after = |key: &str| text.split(key).nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse::<u64>().unwrap();
    let (cell, step) = (after("at cell "), after("in step "));
    assert!(cell < n as u64 && step > 0 && step < 30, "{text}");
    assert_eq!(run_transport_single(&slow, &density, &scalar, step).unwrap().0[..], free[..step as usize]);
    assert_eq!(run_transport(&slow, &density, &scalar, &table, 30).unwrap_err().to_json(), text);
    // the spacing and the time step turn metres per second into lattice units
    let mut finer = slow;
    finer.dt = r(10, 1);
    assert!(run_transport_single(&finer, &density, &scalar, 30).is_ok());
}
