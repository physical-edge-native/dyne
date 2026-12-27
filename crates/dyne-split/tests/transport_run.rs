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
