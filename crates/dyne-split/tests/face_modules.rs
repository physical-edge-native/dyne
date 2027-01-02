//! Coefficients per place and solid cells on simulated boards (issue #675): the modules give the bits of the run on one
//! device, with messages lost, in `f64` and `f32`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::builtin_run::{run_builtin_single_in, Arithmetic};
use dyne_split::part_module::{face_solver_for, flux_part_modules_in, module_memory, run_part_modules, FACE_SIZES};
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::rational::Rational;
use dyne_split::{netrun::NetOptions, Split};

fn problem(kind: &str, grid: &str, boundary: &str, coefficients: &str) -> ProblemFile {
    parse(&format!("[problem]\nkind = \"{kind}\"\ngrid = [{grid}]\nspacing = 1\ndt = 0.1\nsteps = 1\n[coefficients]\n{coefficients}\n[boundary]\nkind = \"{boundary}\"\n")).unwrap()
}

fn points(file: &ProblemFile) -> usize {
    file.instance.grid.iter().product::<u32>() as usize
}

/// A wall across the second axis with one opening, and a pillar.
fn walls(file: &mut ProblemFile) {
    let (nx, ny) = (file.instance.grid[0] as usize, file.instance.grid[1] as usize);
    file.instance.solid = Some((0..points(file)).map(|p| { let (x, y) = (p % nx, p / nx % ny); (x == nx / 2 && y != 2) || (x == 1 && y == 1) }).collect());
}

/// A different coefficient at every place, and places that conduct nothing.
fn places(file: &mut ProblemFile) {
    let n = points(file) as u64;
    let alpha = |p: u64| if p % 11 == 5 { Rational::from_int(0) } else { Rational::new(u128::from(p * 7 % 13 + 1), 14).unwrap() };
    file.instance.coefficients.get_mut("alpha").unwrap().values = Some((0..n).map(alpha).collect());
}

fn same_bits(name: &str, file: &ProblemFile, parts: usize, steps: u64) {
    let initial = file.start().unwrap();
    let n = initial.len();
    // (parts of uneven shape: their borders do not follow the axes)
    let split = Split { device: (0..n).map(|v| v * parts / n).collect() };
    for arithmetic in [Arithmetic::F64, Arithmetic::F32] {
        let modules = flux_part_modules_in(face_solver_for(n.div_ceil(parts)).unwrap(), arithmetic, file, &split).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
        let bytes: Vec<&[u8]> = modules.iter().map(|m| m.bytes.as_slice()).collect();
        let (got, _) = run_part_modules(&bytes, steps, &NetOptions::new(0.2, 1000, 1500)).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
        let want = run_builtin_single_in(arithmetic, &file.kind, &file.instance, &initial, steps).unwrap();
        let want = want.last().unwrap();
        assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()) && got.len() == want.len(), "{name}, {arithmetic:?}");
        assert!(want.iter().zip(&initial).any(|(a, b)| a != b), "{name}: something happens");
        println!("{name}, {arithmetic:?}: {n} units on {parts} boards, {steps} steps, files up to {} bytes", bytes.iter().map(|b| b.len()).max().unwrap());
    }
}

#[test]
fn boards_give_the_bits_of_one_device() {
    for boundary in ["insulated", "fixed", "periodic"] {
        let mut heat = problem("heat", "12, 9", boundary, "alpha = 1");
        places(&mut heat);
        same_bits(&format!("heat, a coefficient per place, {boundary}"), &heat, 3, 40);
        walls(&mut heat);
        same_bits(&format!("heat, both, {boundary}"), &heat, 3, 40);
        for (kind, coefficients) in [("heat", "alpha = 1"), ("wave", "c = 1"), ("vibration", "k = 1\nm = 2")] {
            let mut file = problem(kind, "7, 6, 5", boundary, coefficients);
            walls(&mut file);
            same_bits(&format!("{kind}, solid cells in three dimensions, {boundary}"), &file, 4, 30);
        }
    }
}

#[test]
fn the_builds_hold_what_they_say() {
    let memory = FACE_SIZES.map(|n| module_memory(face_solver_for(n).unwrap()).unwrap());
    println!("{memory:?}");
    assert_eq!(memory.map(|m| m.linear), [65536, 131072]);
    // every place another coefficient, at the largest size of each build
    for n in FACE_SIZES {
        let mut file = problem("heat", &format!("32, {}", 2 * n / 32), "insulated", "alpha = 1");
        let places = points(&file) as u64;
        file.instance.coefficients.get_mut("alpha").unwrap().values = Some((0..places).map(|p| Rational::new(u128::from(p + 1), places.into()).unwrap()).collect());
        same_bits(&format!("{n} units a board"), &file, 2, 5);
    }
}
