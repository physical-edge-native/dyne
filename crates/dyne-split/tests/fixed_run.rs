//! Devices of different number formats in one run (issue #561, requirement REQ-MAP-3): the diffusion step on
//! fixed-point devices stays within the worked-out bound of the floating-point run, is the same bits under any
//! split, and what has no bound is refused.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::exec::{run, run_single};
use dyne_split::fixed::Q;
use dyne_split::fixed_run::MixedDiffusion;
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::Split;

fn problem(kind: &str, grid: &str, coefficient: &str, boundary: &str, steps: u64) -> ProblemFile {
    parse(&format!("[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = 0.05\ndt = 0.001\nsteps = {steps}\n\n[coefficients]\n{coefficient}\n\n[boundary]\nkind = \"{boundary}\"\n")).unwrap()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn the_converted_step_stays_within_its_bound() {
    let formats = [Q { int_bits: 15, frac_bits: 16 }, Q { int_bits: 7, frac_bits: 24 }, Q { int_bits: 3, frac_bits: 12 }];
    let mut checked = 0;
    for (grid, alpha) in [("[40]", "alpha = 1.1"), ("[16, 12]", "alpha = 0.6"), ("[8, 6, 5]", "alpha = 0.4")] {
        for boundary in ["insulated", "fixed", "periodic"] {
            let pf = problem("heat", grid, alpha, boundary, 60);
            let units = pf.graph().unwrap().graph.len();
            let p = pf.graph().unwrap().graph.to_problem();
            for format in formats {
                // every unit on a fixed-point device, and every other unit on one (a mixed set of devices)
                for mixed in [false, true] {
                    let per_unit: Vec<Option<Q>> = (0..units).map(|v| (!mixed || v % 2 == 0).then_some(format)).collect();
                    let model = MixedDiffusion::new(&pf, per_unit).unwrap();
                    let fixed = run_single(&p, &model, pf.steps).unwrap().values;
                    let floating = run_single(&p, &model.floating(), pf.steps).unwrap().values;
                    let bound = model.error_bound(pf.steps).unwrap();
                    assert!(bound.is_finite());
                    let measured = largest_difference(&fixed, &floating);
                    assert!(measured <= bound, "{grid} {boundary} q{}.{} mixed {mixed}: measured {measured:e}, bound {bound:e}", format.int_bits, format.frac_bits);
                    // the conversion is real: the two runs are not the same numbers
                    assert!(measured > 0.0, "{grid} {boundary} q{}.{}", format.int_bits, format.frac_bits);
                    // a fixed-point unit's value is a whole number of quanta
                    assert!(fixed.iter().enumerate().all(|(v, x)| mixed && v % 2 == 1 || format.to_fixed(*x).map(|r| format.to_f64(r)).ok() == Some(*x)));
                    // split over three devices the mixed run gives the same bits as on one
                    let split = Split { device: (0..units).map(|v| v * 3 / units).collect() };
                    let over_three = run(&p, &split, &model, pf.steps).unwrap().values;
                    assert!(over_three.iter().zip(&fixed).all(|(a, b)| a.to_bits() == b.to_bits()));
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 54);
    // the bound is not vacuous: for q15.16 and 60 steps in 2D it is below one part in a hundred of the values,
    // and it is at least the short form a plan records
    let pf = problem("heat", "[16, 12]", "alpha = 0.6", "insulated", 60);
    let model = MixedDiffusion::new(&pf, vec![Some(formats[0]); 16 * 12]).unwrap();
    let bound = model.error_bound(60).unwrap();
    assert!(bound < 0.01, "{bound}");
    assert_eq!(model.recorded_bound(60), 60.0 * 5.0 / 131072.0);
    assert!(bound >= model.recorded_bound(60));
    assert!(model.error_bound(120).unwrap() > bound);
}

#[test]
fn what_has_no_bound_is_refused() {
    let q = Some(Q { int_bits: 15, frac_bits: 16 });
    // the wave equation's errors are not damped: no fixed-point run without a bound
    let wave = problem("wave", "[20]", "c = 9", "insulated", 10);
    assert_eq!(MixedDiffusion::new(&wave, vec![q; 20]).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    let heat = problem("heat", "[20]", "alpha = 1.0", "insulated", 8);
    // a format wider than the values are exchanged with
    let wide = Some(Q { int_bits: 20, frac_bits: 40 });
    assert_eq!(MixedDiffusion::new(&heat, vec![wide; 20]).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    // an initial value outside the format, and a wrong number of formats
    let tiny = Some(Q { int_bits: 0, frac_bits: 8 });
    assert_eq!(MixedDiffusion::new(&heat, vec![tiny; 20]).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    assert_eq!(MixedDiffusion::new(&heat, vec![q; 19]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    // with no fixed-point unit there is nothing to bound
    assert_eq!(MixedDiffusion::new(&heat, vec![None; 20]).unwrap().error_bound(1000).unwrap(), 0.0);
}
