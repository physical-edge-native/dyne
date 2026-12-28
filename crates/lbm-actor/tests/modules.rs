//! The modules of a split lattice Boltzmann problem on simulated boards, against the PC's run on one device (issue
//! #561). They use the solver as it is built into `dyne-split`, in its three sizes.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::builtin_run::{run_builtin_single_in, Arithmetic};
use dyne_split::netrun::NetOptions;
use dyne_split::part_module::{check_replacement, flux_part_modules_in, lbm_solver_for, module_memory, run_part_modules, PartModule, LBM_SIZES};
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::sha256::sha256_hex;
use dyne_split::Split;

/// A room whose density differs from cell to cell.
fn room(grid: [usize; 3], tau: &str, boundary: &str) -> ProblemFile {
    let density: Vec<u8> = (0..grid.iter().product::<usize>()).flat_map(|i| ((i * i % 11) as f64 / 0.97).to_le_bytes()).collect();
    let text = format!(
        "[problem]\nkind = \"lbm\"\ngrid = [{}, {}, {}]\nspacing = 0.1\ndt = 0.01\nsteps = 1\n[coefficients]\ntau = {tau}\n[boundary]\nkind = \"{boundary}\"\n[initial]\nfile = \"rho.f64\"\nsha256 = \"{}\"\n",
        grid[0], grid[1], grid[2], sha256_hex(&density)
    );
    let mut file = parse(&text).unwrap();
    file.apply_initial(&density).unwrap();
    file
}

/// The densities at the start, as `dyne run` takes them from the problem file.
fn density(file: &ProblemFile) -> Vec<f64> {
    file.initial_state().unwrap().iter().map(|x| 1.0 + 0.01 * x).collect()
}

/// Every cell's part, from its place.
fn split(grid: [usize; 3], part: impl Fn(usize, usize, usize) -> usize) -> Split {
    Split { device: (0..grid.iter().product()).map(|i| part(i % grid[0], i / grid[0] % grid[1], i / (grid[0] * grid[1]))).collect() }
}

fn modules(solver: &[u8], arithmetic: Arithmetic, file: &ProblemFile, split: &Split) -> Vec<PartModule> {
    flux_part_modules_in(solver, arithmetic, file, split).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

fn bytes(modules: &[PartModule]) -> Vec<&[u8]> {
    modules.iter().map(|m| m.bytes.as_slice()).collect()
}

/// In `f64` and in `f32`, with walls and periodic, for slabs, for four pillars that meet along an edge, for parts of
/// scattered cells and on an axis of one cell; over a network that loses, delays and reorders messages.
#[test]
fn the_modules_give_the_bits_of_the_run_on_one_device() {
    let large = lbm_solver_for(LBM_SIZES[2].0, 0).unwrap();
    type Place = fn(usize, usize, usize) -> usize;
    let slabs: Place = |x, _, _| x / 2;
    let pillars: Place = |x, y, _| usize::from(x > 2) + 2 * usize::from(y > 1);
    let scattered: Place = |x, y, z| (x * 5 + y * 3 + z * z) % 3;
    let one: Place = |_, _, _| 0;
    for (name, grid, part) in [("slabs", [6, 5, 4], slabs), ("pillars", [6, 4, 5], pillars), ("scattered", [4, 4, 4], scattered), ("one part", [5, 3, 3], one), ("a thin axis", [6, 1, 3], slabs)] {
        for boundary in ["insulated", "periodic"] {
            // (a periodic axis of one cell is no lattice Boltzmann problem here: two directions would read one cell)
            if boundary == "periodic" && grid.contains(&1) {
                continue;
            }
            let (file, split) = (room(grid, "0.8", boundary), split(grid, part));
            let initial = density(&file);
            let mut last = Vec::new();
            for arithmetic in [Arithmetic::F64, Arithmetic::F32] {
                let parts = modules(large, arithmetic, &file, &split);
                for steps in [1u64, 2, 12] {
                    let reference = run_builtin_single_in(arithmetic, "lbm", &file.instance, &initial, steps).unwrap_or_else(|e| panic!("{}", e.to_json()));
                    let want = reference.last().unwrap();
                    let (got, _) = run_part_modules(&bytes(&parts), steps, &NetOptions::new(0.2, 1000, 1500)).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
                    assert_eq!(got.len(), 19 * initial.len());
                    let same = got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(same && got.len() == want.len(), "{name}, {boundary}, {}, {steps} steps", arithmetic.name());
                    if steps == 12 {
                        last.push(got);
                    }
                }
            }
            assert_ne!(last[0], last[1], "{name}, {boundary}: 32 bits are not 64");
            assert!(last[0].iter().zip(&last[1]).all(|(a, b)| (a - b).abs() < 1e-5), "{name}, {boundary}");
        }
    }
}

/// The three sizes compute the same, each declares the pages it is made for, and each holds as many cells as it says
/// and not one more.
#[test]
fn the_sizes_hold_what_they_say() {
    for (&(cells, _), pages) in LBM_SIZES.iter().zip([1u64, 2, 4]) {
        let solver = lbm_solver_for(cells, 0).unwrap();
        assert_eq!(module_memory(solver).unwrap().linear, pages * 65536, "{cells} cells");
        let layer = cells / 8;
        for (n, fits) in [(layer, true), (layer + 1, false)] {
            let grid = [2, 4, n + 2];
            // the last two layers are another part's
            let split = split(grid, |_, _, z| usize::from(z >= n));
            let file = room(grid, "0.9", "insulated");
            let made = flux_part_modules_in(solver, Arithmetic::F64, &file, &split);
            assert_eq!(made.is_ok(), fits, "{cells} cells, a part of {}", 8 * n);
            let Ok(parts) = made else {
                assert_eq!(made.unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
                continue;
            };
            let got = run_part_modules(&bytes(&parts), 3, &NetOptions::new(0.0, 1000, 0)).unwrap().0;
            let want = run_builtin_single_in(Arithmetic::F64, "lbm", &file.instance, &density(&file), 3).unwrap();
            assert!(got.iter().zip(want.last().unwrap()).all(|(a, b)| a.to_bits() == b.to_bits()), "{cells} cells");
        }
    }
}

/// Parts within the number of cells that receive more than the solver has room for are refused.
#[test]
fn a_part_that_receives_too_much_is_refused() {
    let grid = [8, 8, 8];
    let checkered = split(grid, |x, y, z| (x + y + z) % 2);
    let solver = lbm_solver_for(LBM_SIZES[2].0, 0).unwrap();
    let e = flux_part_modules_in(solver, Arithmetic::F64, &room(grid, "0.8", "insulated"), &checkered).unwrap_err();
    assert_eq!(e.code.as_str(), "E_MODE_UNSUPPORTED", "{}", e.to_json());
    assert_eq!(lbm_solver_for(97, 0).unwrap(), lbm_solver_for(1, 97).unwrap());
    assert!(lbm_solver_for(641, 0).is_err() && lbm_solver_for(1, 257).is_err());
}

/// Both sides of a cut collide the cells that cross it, so a module with another `tau` is no replacement. Nor is one
/// with other initial densities: they belong to the problem file. The part's own module is.
#[test]
fn a_module_with_another_relaxation_time_or_start_is_no_replacement() {
    let grid = [4, 3, 3];
    let halves = split(grid, |x, _, _| x / 2);
    let solver = lbm_solver_for(LBM_SIZES[0].0, 0).unwrap();
    let of = |tau: &str, dense: bool| {
        let mut file = room(grid, tau, "insulated");
        if dense {
            file = parse(&format!("[problem]\nkind = \"lbm\"\ngrid = [4, 3, 3]\nspacing = 0.1\ndt = 0.01\nsteps = 1\n[coefficients]\ntau = {tau}\n[initial]\npattern = \"zero\"\n")).unwrap();
        }
        modules(solver, Arithmetic::F64, &file, &halves).swap_remove(1).bytes
    };
    let ours = of("0.8", false);
    check_replacement(&ours, &of("0.8", false)).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let e = check_replacement(&ours, &of("0.8", true)).unwrap_err();
    assert!(e.code.as_str() == "E_INTERFACE_MISMATCH" && e.to_json().contains("start_value"), "{}", e.to_json());
    assert_eq!(check_replacement(&ours, &of("0.9", false)).unwrap_err().code.as_str(), "E_INTERFACE_MISMATCH");
}

/// The solver of the other problems does not start with this configuration, and the split says so.
#[test]
fn another_solver_is_refused() {
    let grid = [4, 3, 3];
    let other = dyne_split::part_module::solver_for(64).unwrap();
    let e = flux_part_modules_in(other, Arithmetic::F64, &room(grid, "0.8", "insulated"), &split(grid, |x, _, _| x / 2)).unwrap_err();
    assert_eq!(e.code.as_str(), "E_MODE_UNSUPPORTED", "{}", e.to_json());
}
