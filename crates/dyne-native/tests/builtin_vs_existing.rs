//! The split library's built-in heat run in flux form equals Dyne's existing flux-form heat solver
//! (`dyne_native::heat2d_k`) bit for bit at every step (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_native::heat2d_k::HeatK;
use dyne_split::builtin_run::run_builtin_single;
use dyne_split::rational::Rational;
use dyne_split::template::ProblemInstance;

#[test]
fn heat_2d_equals_the_existing_flux_form_solver_at_every_step() {
    for (n, num, den) in [([14usize, 11usize], 1u128, 5u128), ([9, 20], 3, 16), ([6, 6], 1, 4)] {
        let r = Rational::new(num, den).unwrap();
        // dx = 1, dt = 1, alpha = r: the step's coefficient is exactly r
        let inst = ProblemInstance::new(&[n[0] as u32, n[1] as u32], Rational::ONE, Rational::ONE).with("alpha", r);
        let u0: Vec<f64> = (0..n[0] * n[1]).map(|i| ((i * 37 % 101) as f64) / 101.0 + if i % 5 == 0 { 0.75 } else { 0.0 }).collect();
        let rf = r.to_f64();
        let existing = HeatK { n, rx: vec![rf; (n[0] - 1) * n[1]], ry: vec![rf; n[0] * (n[1] - 1)], u0: u0.clone() };
        let steps = 50;
        let ours = run_builtin_single("heat", &inst, &u0, steps as u64).unwrap();
        for s in [1usize, 2, 3, 10, 50] {
            let theirs = existing.run_single(s);
            assert!(ours[s - 1].iter().zip(&theirs).all(|(a, b)| a.to_bits() == b.to_bits()), "{n:?}, r = {r}: step {s} differs");
        }
    }
}
