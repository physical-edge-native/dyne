//! The estimate of the Poisson system's condition number, and the bound a plan makes of it.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use dyne_split::builtin_run::Arithmetic;
use dyne_split::plan::{difference_bound, partition_instance, rounds_allowed, rounds_needed, PlanOptions};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::global::solve_single;
use dyne_split::matching::Settings;
use dyne_split::rational::Rational;
use dyne_split::solvers::poisson_condition;
use dyne_split::template::{equations, Boundary, ProblemInstance};

/// The condition number by the eigenvalues' formula.
fn exact(grid: &[u32]) -> f64 {
    let smallest = grid.iter().map(|&n| 1.0 - (std::f64::consts::PI / (n + 1) as f64).cos()).sum::<f64>() / grid.len() as f64;
    (2.0 - smallest) / smallest
}

#[test]
fn the_estimate_is_not_below_the_condition_number_and_close_to_it() {
    for grid in [&[1u32][..], &[2], &[100], &[1, 1], &[12, 12], &[256, 256], &[7, 300], &[1, 5, 9], &[64, 64, 64], &[100_000]] {
        let (estimate, exact) = (poisson_condition(grid).unwrap().to_f64(), exact(grid));
        assert!(estimate >= exact * (1.0 - 1e-6), "{grid:?}: {estimate} {exact}");
        // the series is cut after its second term: on a side of one point that costs a few percent, on longer ones less
        assert!(estimate <= exact * 1.05, "{grid:?}: {estimate} {exact}");
    }
    // too large for the numbers used: no estimate, not a wrong one
    assert!(poisson_condition(&[u32::MAX]).is_none());
    assert!(poisson_condition(&[]).is_none());
}

#[test]
fn the_bound_is_twice_the_condition_number_times_the_residual_and_what_rounding_adds() {
    let r = |n, d| Rational::new(n, d).unwrap();
    for (k, t, points) in [(r(178, 1), r(1, 1_000_000), 400), (r(677, 3), r(1, 10_000), 1024), (r(1, 1), r(1, 1000), 1)] {
        let bare = 2.0 * k.to_f64() * t.to_f64() / (1.0 - t.to_f64());
        let (wide, single) = (difference_bound(k, t, points, 4, Arithmetic::F64).unwrap().to_f64(), difference_bound(k, t, points, 4, Arithmetic::F32).unwrap().to_f64());
        assert!(wide >= bare * (1.0 - 1e-12) && wide <= bare * 1.013, "{wide} {bare}");
        assert!(single >= wide, "{single} {wide}");
    }
    // in f32 a tolerance near the unit of rounding leaves a bound that rounding decides
    let (k, t) = (r(10, 1), r(1, 100_000_000));
    assert!(difference_bound(k, t, 64, 4, Arithmetic::F32).unwrap().to_f64() > 100.0 * difference_bound(k, t, 64, 4, Arithmetic::F64).unwrap().to_f64());
    // no number where it would say nothing: 1 or more, a tolerance that is not below 1, sums too long for f32
    assert!(difference_bound(r(26_771, 1), r(1, 10_000), 65_536, 4, Arithmetic::F32).is_none());
    assert!(difference_bound(r(5, 1), r(1, 1), 1, 4, Arithmetic::F64).is_none());
    assert!(difference_bound(r(2, 1), r(1, 10_000), 1 << 24, 4, Arithmetic::F32).is_none());
}

/// Without a limit of the user's, a solve may take twice the rounds the plain iteration needs, and 10000 at least.
#[test]
fn the_rounds_follow_from_the_grid_and_the_tolerance() {
    let r = |d| Rational::new(1, d).unwrap();
    let limit = |n: u32, t| rounds_allowed(10_000, poisson_condition(&[n, n]).unwrap(), t);
    // small problems keep the usual number; 128 x 128 points took 46585 rounds with the smooth source
    assert_eq!([12, 20, 40].map(|n| limit(n, r(1_000_000))), [10_000; 3]);
    let needed = rounds_needed(poisson_condition(&[128, 128]).unwrap(), r(1_000_000));
    assert!((46_585..46_700).contains(&needed), "{needed}");
    assert_eq!((limit(128, r(1_000_000)), limit(128, r(10_000))), (94_000, 63_000));
    // the smoothest source, the slowest to solve, takes no more than that and little less
    for n in [5u32, 16, 30] {
        let mut inst = ProblemInstance::new(&[n, n], Rational::ONE, Rational::ONE);
        inst.boundary = Boundary::Fixed;
        let one = DeviceMapInput::from_yaml("version: 1\nnetworks: []\ndevices:\n  - {id: a, class: cpu}\n").unwrap();
        let p = partition_instance(&equations::poisson(), &inst, &one, &Settings::default(), &PlanOptions::default()).unwrap();
        let wave = |i: u32| (std::f64::consts::PI * f64::from(i + 1) / f64::from(n + 1)).sin();
        let rhs: Vec<f64> = (0..n * n).map(|i| wave(i % n) * wave(i / n)).collect();
        let (_, sweeps, ok) = solve_single(&p.demand, &rhs, 1e-6, 100_000);
        let needed = rounds_needed(poisson_condition(&[n, n]).unwrap(), r(1_000_000));
        assert!(ok && sweeps <= needed && needed <= sweeps + sweeps / 5 + 2, "{n}: {sweeps} {needed}");
    }
}
