//! The digest-only airflow run: the digest of the plain loop, of the run in boxes and of `builtin_run`'s states
//! are the same (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::builtin_run::run_builtin_single;
use dyne_split::lbm_digest::{run_lbm_digest, run_lbm_digest_single, Box3};
use dyne_split::rational::Rational;
use dyne_split::sha256::sha256_hex;
use dyne_split::template::{Boundary, ProblemInstance};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

fn density(c: usize) -> f64 {
    1.0 + 0.01 * ((c * 37 % 101) as f64 / 101.0) + if c % 9 == 0 { 0.02 } else { 0.0 }
}

fn bytes(state: &[f64]) -> Vec<u8> {
    state.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn the_three_runs_give_one_digest() {
    for boundary in [Boundary::Insulated, Boundary::Periodic] {
        let grid = [10usize, 7, 6];
        let mut inst = ProblemInstance::new(&[10, 7, 6], r(1, 1), r(1, 1)).with("tau", r(3, 5));
        inst.boundary = boundary;
        let steps = 12;
        let initial: Vec<f64> = (0..420).map(density).collect();
        let states = run_builtin_single("lbm", &inst, &initial, steps).unwrap();
        let single = run_lbm_digest_single(&inst, &density, steps, 5).unwrap();
        assert_eq!(single.sha256, sha256_hex(&bytes(&states[11])));
        assert_eq!(single.every, vec![(5, sha256_hex(&bytes(&states[4]))), (10, sha256_hex(&bytes(&states[9])))]);
        assert!(single.traffic.is_empty());
        for parts in [[1usize, 1, 1], [2, 1, 1], [2, 2, 2], [3, 2, 1], [10, 1, 1]] {
            let boxes = Box3::tiling(grid, parts);
            assert_eq!(boxes.len(), parts[0] * parts[1] * parts[2]);
            let split = run_lbm_digest(&inst, &density, &boxes, steps, 5).unwrap();
            assert_eq!((&split.sha256, &split.every), (&single.sha256, &single.every), "{boundary:?}, {parts:?}");
            if parts == [2, 1, 1] {
                // one face of 7 x 6 cells each way (and the wrap-around face when periodic), 152 bytes per cell
                let faces = if boundary == Boundary::Periodic { 2 } else { 1 };
                assert_eq!(split.traffic, vec![(0, 1, 42 * 152 * faces), (1, 0, 42 * 152 * faces)]);
            }
            if parts == [1, 1, 1] {
                assert!(split.traffic.is_empty());
            }
        }
        // the same again: the same digest
        assert_eq!(run_lbm_digest(&inst, &density, &Box3::tiling(grid, [2, 2, 2]), steps, 0).unwrap().sha256, single.sha256);
    }
}

#[test]
fn bad_inputs_are_refused() {
    let inst = ProblemInstance::new(&[6, 6, 4], r(1, 1), r(1, 1)).with("tau", r(3, 5));
    let code = |e: dyne_split::error::SplitError| e.code.as_str().to_string();
    let mut boxes = Box3::tiling([6, 6, 4], [2, 1, 1]);
    boxes[1].lo[0] = 2;
    assert_eq!(code(run_lbm_digest(&inst, &density, &boxes, 1, 0).unwrap_err()), "E_BAD_INPUT");
    assert_eq!(code(run_lbm_digest(&inst, &density, &boxes[..1], 1, 0).unwrap_err()), "E_BAD_INPUT");
    let slow = ProblemInstance::new(&[6, 6, 4], r(1, 1), r(1, 1)).with("tau", r(1, 2));
    assert_eq!(code(run_lbm_digest_single(&slow, &density, 1, 0).unwrap_err()), "E_UNSTABLE");
    let flat = ProblemInstance::new(&[6, 6], r(1, 1), r(1, 1)).with("tau", r(3, 5));
    assert_eq!(code(run_lbm_digest_single(&flat, &density, 1, 0).unwrap_err()), "E_MODE_UNSUPPORTED");
}
