//! The estimate of the Poisson system's condition number, and the bound a plan makes of it.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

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
fn the_bound_is_twice_the_condition_number_times_the_residual_rounded_up() {
    let r = |n, d| Rational::new(n, d).unwrap();
    for (k, t) in [(r(178, 1), r(1, 1_000_000)), (r(26_771, 1), r(1, 10_000)), (r(7, 3), r(1, 3)), (r(1, 1), r(1, 1000))] {
        let want = 2.0 * k.to_f64() * t.to_f64() / (1.0 - t.to_f64());
        let got = difference_bound(k, t).unwrap().to_f64();
        assert!(got >= want * (1.0 - 1e-12) && got <= want * 1.021, "{got} {want}");
    }
    assert!(difference_bound(r(5, 1), r(1, 1)).is_none());
}
