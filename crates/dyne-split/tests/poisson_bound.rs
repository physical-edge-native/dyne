//! The estimate of the Poisson system's condition number, and the bound a plan makes of it.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use dyne_split::builtin_run::Arithmetic;
use dyne_split::plan::difference_bound;
use dyne_split::rational::Rational;
use dyne_split::solvers::poisson_condition;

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
