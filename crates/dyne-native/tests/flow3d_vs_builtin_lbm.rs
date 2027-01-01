//! The airflow solver of dyne-native (`flow3d`, which the large room runs on) and the split library's built-in
//! lattice Boltzmann run give the same bits on a closed box, on one device and split into regions, with and
//! without a solid block inside (issue #561). So a digest from dyne-native's solver is a digest of the reference
//! arithmetic.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_native::flow3d::{assemble, equilibrium, gather_shell, regions, step_region, Cell, Flow3dProblem, Region, Q};
use dyne_split::builtin_run::run_builtin_single;
use dyne_split::lbm_digest::{run_lbm_digest_single, Box3};
use dyne_split::rational::Rational;
use dyne_split::template::ProblemInstance;

fn density(c: usize) -> f64 {
    1.0 + 0.01 * ((c * 37 % 101) as f64 / 101.0) + if c % 9 == 0 { 0.02 } else { 0.0 }
}

/// dyne-native's solver from a given density field at rest: every step's populations of the whole grid.
fn native(problem: &Flow3dProblem, parts: [usize; 3], steps: usize) -> Vec<Vec<f64>> {
    let n = problem.n;
    let rs: Vec<Region> = regions(n, parts);
    let mut fields: Vec<Vec<f64>> = rs
        .iter()
        .map(|r| {
            let mut f = vec![0.0; r.len() * Q];
            for z in 0..r.n[2] {
                for y in 0..r.n[1] {
                    for x in 0..r.n[0] {
                        let c = (r.lo[0] + x) + n[0] * ((r.lo[1] + y) + n[1] * (r.lo[2] + z));
                        if problem.cells[c] != Cell::Solid {
                            let k = (x + r.n[0] * (y + r.n[1] * z)) * Q;
                            equilibrium(density(c), [0.0; 3], &mut f[k..k + Q]);
                        }
                    }
                }
            }
            f
        })
        .collect();
    let mut states = Vec::new();
    for _ in 0..steps {
        let mut next: Vec<Vec<f64>> = rs.iter().map(|r| vec![0.0; r.len() * Q]).collect();
        for j in 0..rs.len() {
            let halo = gather_shell(problem, &rs, &fields, &rs[j]);
            step_region(problem, &rs[j], &fields[j], &halo, &mut next[j]);
        }
        fields = next;
        states.push(assemble(problem, &rs, &fields));
    }
    states
}

#[test]
fn the_two_solvers_give_the_same_bits_on_a_closed_box() {
    let n = [10usize, 8, 6];
    let cells = n[0] * n[1] * n[2];
    let tau = Rational::new(3, 5).unwrap();
    let steps = 15;
    for with_block in [false, true] {
        let solid: Vec<bool> = (0..cells).map(|c| with_block && (3..6).contains(&(c % n[0])) && (2..5).contains(&(c / n[0] % n[1])) && c / (n[0] * n[1]) < 3).collect();
        let problem = Flow3dProblem {
            n,
            cells: solid.iter().map(|&s| if s { Cell::Solid } else { Cell::Fluid }).collect(),
            tau: tau.to_f64(),
            inlet_velocity: [0.0; 3],
            periodic: [false; 3],
            force: [0.0; 3],
        };
        let mut inst = ProblemInstance::new(&[10, 8, 6], Rational::ONE, Rational::ONE).with("tau", tau);
        if with_block {
            inst.solid = Some(solid.clone());
        }
        // the reference: one value per unit (the cells that are not solid, in grid order)
        let initial: Vec<f64> = (0..cells).filter(|&c| !solid[c]).map(density).collect();
        let reference = run_builtin_single("lbm", &inst, &initial, steps as u64).unwrap();
        for parts in [[1usize, 1, 1], [2, 2, 1], [5, 2, 3]] {
            let got = native(&problem, parts, steps);
            for s in 0..steps {
                // dyne-native keeps (zero) populations for solid cells; the reference has no unit there
                let air: Vec<f64> = (0..cells).filter(|&c| !solid[c]).flat_map(|c| got[s][c * Q..(c + 1) * Q].to_vec()).collect();
                assert_eq!(air.len(), reference[s].len());
                assert!(air.iter().zip(&reference[s]).all(|(a, b)| a.to_bits() == b.to_bits()), "block {with_block}, parts {parts:?}: step {} differs", s + 1);
            }
        }
        // the air moved
        assert_ne!(reference[steps - 1], reference[0]);
        // without solids the digest-only run gives the digest of these bytes
        if !with_block {
            let last = native(&problem, [2, 2, 1], steps).pop().unwrap();
            let bytes: Vec<u8> = last.iter().flat_map(|x| x.to_le_bytes()).collect();
            let d = run_lbm_digest_single(&inst, &density, steps as u64, 0).unwrap();
            assert_eq!(d.sha256, dyne_split::sha256::sha256_hex(&bytes));
            let boxes = Box3::tiling(n, [2, 2, 1]);
            assert_eq!(dyne_split::lbm_digest::run_lbm_digest(&inst, &density, &boxes, steps as u64, 0).unwrap().sha256, d.sha256);
        }
    }
}
