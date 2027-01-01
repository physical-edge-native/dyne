//! The global component of a classical solver: with it the iteration needs fewer rounds than without, and the
//! count does not grow with the number of parts (issue #561, REQ-GL-2).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::global::{solve_plan, solve_two_level_single};
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{equations, Boundary, ProblemInstance};

fn line(n: usize) -> String {
    let mut y = String::from("version: 1\nnetworks:\n");
    for i in 0..n.saturating_sub(1) {
        y.push_str(&format!("  - id: l{i}\n    kind: wired\n    devices: [pc-{i}, pc-{}]\n", i + 1));
    }
    if n == 1 {
        y.push_str("  - id: l0\n    kind: wired\n    devices: [pc-0]\n");
    }
    y.push_str("devices:\n");
    for i in 0..n {
        y.push_str(&format!("  - id: pc-{i}\n    class: cpu\n"));
    }
    y
}

fn split(points: u32, devices: usize, options: &PlanOptions) -> Partitioned {
    let mut inst = ProblemInstance::new(&[points], Rational::ONE, Rational::ONE);
    inst.boundary = Boundary::Fixed;
    let map = DeviceMapInput::from_yaml(&line(devices)).unwrap();
    partition_instance(&equations::poisson(), &inst, &map, &Settings::default(), options).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

#[test]
fn the_count_does_not_grow_with_the_parts_and_the_correction_helps() {
    let points = 96u32;
    // -u'' = 1 with u = 0 at both ends: c_i = dx² f / 2
    let rhs = vec![0.5f64; points as usize];
    let options = PlanOptions { tolerance: Rational::new(1, 100_000_000).unwrap(), max_exchanges: 2_000_000, ..PlanOptions::default() };
    let mut with = Vec::new();
    for devices in [2usize, 4, 8] {
        let p = split(points, devices, &options);
        assert!(p.plan.global.is_some());
        let run = solve_plan(&p.demand, &p.plan, &rhs, true).unwrap();
        assert!(run.converged, "{devices} devices");
        // the split run is the two-level iteration on one device, bit for bit
        let (single, rounds, ok) = solve_two_level_single(&p.demand, &p.plan, &rhs).unwrap();
        assert!(ok && rounds == run.iterations + 1 || rounds == run.iterations, "{rounds} against {}", run.iterations);
        assert!(run.values.iter().zip(&single).all(|(a, b)| a.to_bits() == b.to_bits()));
        // the solution: u(x) = x (L - x) / 2 on the grid, with L = points + 1
        let worst = run.values.iter().enumerate().fold(0.0f64, |m, (i, u)| {
            let x = (i + 1) as f64;
            m.max((u - x * (points as f64 + 1.0 - x) / 2.0).abs())
        });
        assert!(worst < 1e-4, "{devices} devices: error {worst}");
        let plain = solve_plan(&p.demand, &p.plan, &rhs, false).unwrap();
        assert!(plain.converged);
        assert!(run.iterations < plain.iterations, "{devices} devices: {} with the correction, {} without", run.iterations, plain.iterations);
        with.push(run.iterations);
        println!("{devices} devices: {} rounds with the global component, {} without", run.iterations, plain.iterations);
    }
    assert!(with[2] <= 2 * with[0], "8 devices need {} rounds, 2 devices {}", with[2], with[0]);
}

/// The global component stops answering after some iterations: the parts go on alone and still converge, in
/// more rounds than with it and fewer than without it from the start.
#[test]
fn the_parts_go_on_when_the_global_component_is_lost() {
    use dyne_split::global::{solve_plan_with, GlobalOptions};
    let points = 48u32;
    let rhs = vec![0.5f64; points as usize];
    let options = PlanOptions { tolerance: Rational::new(1, 1_000_000).unwrap(), max_exchanges: 2_000_000, ..PlanOptions::default() };
    let p = split(points, 4, &options);
    let with = solve_plan(&p.demand, &p.plan, &rhs, true).unwrap();
    let without = solve_plan(&p.demand, &p.plan, &rhs, false).unwrap();
    // no loss: the same run as solve_plan
    let same = solve_plan_with(&p.demand, &p.plan, &rhs, &GlobalOptions { use_global: true, global_until: None }).unwrap();
    assert_eq!(same, with);
    assert_eq!(with.global_lost_after, None);
    assert_eq!(with.residual_history.len() as u64, with.iterations);
    assert_eq!(with.residual_history.last().copied(), Some(with.residual_max));
    assert_eq!(with.sweeps_per_part, vec![with.sweeps; 4]);
    let k = with.iterations / 4;
    let lost = solve_plan_with(&p.demand, &p.plan, &rhs, &GlobalOptions { use_global: true, global_until: Some(k) }).unwrap();
    assert!(lost.converged);
    assert_eq!(lost.global_lost_after, Some(k));
    // up to the loss the run is the one with the global component
    assert!(lost.residual_history[..k as usize].iter().zip(&with.residual_history).all(|(a, b)| a.to_bits() == b.to_bits()));
    // no summary or correction after it: one summary per part and check, one correction per part and check but the
    // first, which no sweep precedes
    assert_eq!((lost.summaries, lost.corrections), (4 * k, 4 * (k - 1)));
    assert!(with.iterations < lost.iterations && lost.iterations < without.iterations, "{} < {} < {}", with.iterations, lost.iterations, without.iterations);
    assert_eq!(lost.sweeps_per_part, vec![lost.sweeps; 4]);
    let worst = lost.values.iter().zip(&with.values).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(worst < 1e-2, "the two solutions differ by {worst}");
    // lost from the start: the run without it
    let never = solve_plan_with(&p.demand, &p.plan, &rhs, &GlobalOptions { use_global: true, global_until: Some(0) }).unwrap();
    assert_eq!((never.values, never.iterations, never.summaries), (without.values.clone(), without.iterations, 0));
}
