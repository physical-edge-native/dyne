//! The method in two dimensions (issue #680): the modules of the builds for nine directions on simulated boards, against the PC's
//! run on one device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

use dyne_split::builtin_run::{run_builtin_single_in, Arithmetic};
use dyne_split::netrun::NetOptions;
use dyne_split::part_module::{flux_part_modules_in, lbm_plane_solver_for, lbm_solver_for, module_memory, run_part_modules, LBM_PLANE_SIZES};
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::sha256::sha256_hex;
use dyne_split::Split;

fn room(grid: [usize; 2], boundary: &str) -> ProblemFile {
    let density: Vec<u8> = (0..grid[0] * grid[1]).flat_map(|i| ((i * i % 11) as f64 / 0.97).to_le_bytes()).collect();
    let text = format!(
        "[problem]\nkind = \"lbm\"\ngrid = [{}, {}]\nspacing = 0.1\ndt = 0.01\nsteps = 1\n[coefficients]\ntau = 0.8\n[boundary]\nkind = \"{boundary}\"\n[initial]\nfile = \"rho.f64\"\nsha256 = \"{}\"\n",
        grid[0], grid[1], sha256_hex(&density)
    );
    let mut file = parse(&text).unwrap();
    file.apply_initial(&density).unwrap();
    file
}

fn split(grid: [usize; 2], part: impl Fn(usize, usize) -> usize) -> Split {
    Split { device: (0..grid[0] * grid[1]).map(|i| part(i % grid[0], i / grid[0])).collect() }
}

/// The parts' run over a network that loses, delays and reorders messages; the boards' values.
fn same_bits(name: &str, solver: &[u8], arithmetic: Arithmetic, file: &ProblemFile, split: &Split, steps: u64) -> Vec<f64> {
    let parts = flux_part_modules_in(solver, arithmetic, file, split).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
    let bytes: Vec<&[u8]> = parts.iter().map(|m| m.bytes.as_slice()).collect();
    let (got, _) = run_part_modules(&bytes, steps, &NetOptions::new(0.2, 1000, 1500)).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
    let start = file.start().unwrap();
    let want = run_builtin_single_in(arithmetic, "lbm", &file.instance, &start, steps).unwrap();
    let want = want.last().unwrap();
    assert!(got.len() == 9 * start.len() && got.len() == want.len());
    assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}, {}", arithmetic.name());
    got
}

#[test]
fn the_modules_give_the_bits_of_the_run_on_one_device() {
    let solver = lbm_plane_solver_for(LBM_PLANE_SIZES[2].0, 0).unwrap();
    type Place = fn(usize, usize) -> usize;
    let slabs: Place = |x, _| x / 3;
    let quarters: Place = |x, y| usize::from(x > 3) + 2 * usize::from(y > 2);
    let scattered: Place = |x, y| (x * 5 + y * y) % 3;
    // (the cut of 40 cells needs three messages a step)
    let long: Place = |_, y| y / 2;
    for (name, grid, part) in [("slabs", [9, 7], slabs), ("quarters that meet in a point", [8, 6], quarters), ("scattered", [7, 6], scattered), ("one part", [6, 5], |_, _| 0), ("a long cut", [40, 4], long)] {
        for boundary in ["insulated", "periodic"] {
            let (file, split) = (room(grid, boundary), split(grid, part));
            let name = format!("{name}, {boundary}");
            let [wide, single] = [Arithmetic::F64, Arithmetic::F32].map(|a| same_bits(&name, solver, a, &file, &split, 12));
            assert!(wide != single && wide.iter().zip(&single).all(|(a, b)| (a - b).abs() < 1e-5), "{name}: 32 bits are close to 64 and not the same");
        }
    }
}

/// Each build declares the pages it is made for, and holds as many cells as it says and not one row more.
#[test]
fn the_sizes_hold_what_they_say() {
    for (&(cells, _), pages) in LBM_PLANE_SIZES.iter().zip([1u64, 2, 4]) {
        let solver = lbm_plane_solver_for(cells, 0).unwrap();
        let memory = module_memory(solver).unwrap();
        println!("{cells} cells: {memory:?}");
        assert_eq!(memory.linear, pages * 65536, "{cells} cells");
        for rows in [cells / 16, cells / 16 + 1] {
            // the last two rows are another part's
            let (file, split) = (room([16, rows + 2], "insulated"), split([16, rows + 2], |_, y| usize::from(y >= rows)));
            if rows * 16 <= cells {
                same_bits("as many cells as it holds", solver, Arithmetic::F64, &file, &split, 3);
            } else {
                assert_eq!(flux_part_modules_in(solver, Arithmetic::F64, &file, &split).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
            }
        }
    }
    // the solver for three dimensions refuses a plane
    let (file, halves) = (room([8, 6], "insulated"), split([8, 6], |x, _| x / 4));
    assert!(flux_part_modules_in(lbm_solver_for(96, 0).unwrap(), Arithmetic::F64, &file, &halves).is_err());
}
