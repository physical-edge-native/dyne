//! The global component's correction and residual on the Poisson equation, against a two-level iteration written here
//! (issue #614).
//!
//! The iteration is written from the library's description, on the five-point formula itself and without the coupling
//! graph, the plan's tables or any arithmetic of the library: one Jacobi sweep, then one number per part that makes
//! every part's residuals add up to zero. Each comparison is also made with a correction that is zero, or half of
//! what it should be, which has to disagree. Whether the solve has finished is judged by the residual computed here.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::global::{convergence_of, solve_plan};
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{equations, ProblemInstance};

fn split(grid: [usize; 2], n: usize) -> Partitioned {
    let ids: Vec<String> = (0..n).map(|i| format!("box-{i}")).collect();
    let mut map = format!("version: 1\nnetworks:\n  - id: cable\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in &ids {
        map.push_str(&format!("  - id: {id}\n    class: cpu\n    flops: 20000\n"));
    }
    let inst = ProblemInstance::new(&grid.map(|x| x as u32), Rational::new(1, 20).unwrap(), Rational::new(1, 100).unwrap());
    let map = DeviceMapInput::from_yaml(&map).unwrap();
    partition_instance(&equations::poisson(), &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

/// The neighbours of place `v` on the grid; beyond the edge the value is zero.
fn neighbours([nx, ny]: [usize; 2], v: usize) -> Vec<usize> {
    let (x, y) = (v % nx, v / nx);
    let all = [(x > 0).then(|| v - 1), (x + 1 < nx).then(|| v + 1), (y > 0).then(|| v - nx), (y + 1 < ny).then(|| v + nx)];
    all.into_iter().flatten().collect()
}

/// `c + (the mean of the four neighbours) - u` at every place.
fn residual(grid: [usize; 2], u: &[f64], c: &[f64]) -> Vec<f64> {
    (0..u.len()).map(|v| c[v] + neighbours(grid, v).iter().map(|&w| u[w]).sum::<f64>() / 4.0 - u[v]).collect()
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Solves `a x = b` (Gaussian elimination with the largest pivot).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let pivot = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs())).unwrap();
        a.swap(k, pivot);
        b.swap(k, pivot);
        for i in (0..n).filter(|&i| i != k) {
            let f = a[i][k] / a[k][k];
            let row = a[k].clone();
            a[i].iter_mut().zip(&row).for_each(|(x, y)| *x -= f * y);
            b[i] -= f * b[k];
        }
    }
    (0..n).map(|k| b[k] / a[k][k]).collect()
}

/// The iteration from zero until the residual's 2-norm is within `tolerance` of the right-hand side's: the largest
/// residual at every check, and the values at the end. `share` of the correction is applied (1: all of it).
fn by_hand(grid: [usize; 2], part: &[usize], c: &[f64], tolerance: f64, share: f64) -> (Vec<f64>, Vec<f64>) {
    let parts = part.iter().max().unwrap() + 1;
    // the equations added up within each part, for values that are constant on each part
    let mut coarse = vec![vec![0.0; parts]; parts];
    for v in 0..part.len() {
        coarse[part[v]][part[v]] += 1.0;
        neighbours(grid, v).iter().for_each(|&w| coarse[part[v]][part[w]] -= 0.25);
    }
    let mut u = vec![0.0; part.len()];
    let mut checks = Vec::new();
    loop {
        let r = residual(grid, &u, c);
        checks.push(r.iter().fold(0.0f64, |m, x| m.max(x.abs())));
        if norm(&r) <= tolerance * norm(c) {
            return (checks, u);
        }
        assert!(checks.len() < 20_000);
        // the first round has no sweep behind it and is not corrected
        if checks.len() > 1 {
            let mut sums = vec![0.0; parts];
            r.iter().zip(part).for_each(|(r, &p)| sums[p] += r);
            let correction = solve(coarse.clone(), sums);
            u.iter_mut().zip(part).for_each(|(u, &p)| *u += share * correction[p]);
        }
        let r = residual(grid, &u, c);
        u.iter_mut().zip(&r).for_each(|(u, r)| *u += r);
    }
}

#[test]
fn the_correction_and_the_residual_are_those_of_the_equation() {
    for (grid, n) in [([14, 9], 2), ([14, 9], 3), ([11, 15], 5)] {
        let p = split(grid, n);
        let part = &p.matching.part;
        let (tolerance, _) = convergence_of(&p.plan);
        // no symmetry, and a different load on every part
        let c: Vec<f64> = (0..part.len()).map(|v| 1e-3 * (1.0 + part[v] as f64) + 1e-4 * ((v * v + 3 * v) % 17) as f64).collect();
        let run = solve_plan(&p.demand, &p.plan, &c, true).unwrap();
        assert!(run.converged);

        // finished when the equation says so, and not a round later
        let left = norm(&residual(grid, &run.values, &c)) / norm(&c);
        assert!(left <= tolerance * (1.0 + 1e-9), "{grid:?} over {n}: the residual is {left:e}, the tolerance {tolerance:e}");
        let (checks, values) = by_hand(grid, part, &c, tolerance, 1.0);
        assert_eq!(run.iterations as usize, checks.len(), "{grid:?} over {n}");

        // the same residual at every check and the same values, up to rounding
        let apart = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(apart(&run.residual_history, &checks) <= 1e-12 * checks[0], "{grid:?} over {n}: {:e}", apart(&run.residual_history, &checks));
        assert!(apart(&run.values, &values) <= 1e-12 * values.iter().fold(0.0, |m: f64, x| m.max(x.abs())));

        // no correction, or half of it: another residual from the first corrected round on
        for share in [0.0, 0.5] {
            let (other, _) = by_hand(grid, part, &c, tolerance, share);
            assert_eq!(other[..2], checks[..2]);
            assert!((run.residual_history[2] - other[2]).abs() > 1e-3 * checks[0], "{grid:?} over {n}: {share} of the correction gives the same residual");
            // (half of it may need a few rounds fewer: one number per part corrects coarsely)
            assert!(share > 0.0 || other.len() > checks.len(), "{grid:?} over {n}: {} rounds without the correction, {} with it", other.len(), checks.len());
        }
    }
}
