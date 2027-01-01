//! Parts with more than four neighbours (issue #594): every solver inside this library takes up to nine links, one without
//! the export `dyne_max_links` takes four as before, and the results are those of one device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::builtin_run::{run_builtin_single_in, Arithmetic};
use dyne_split::netrun::NetOptions;
use dyne_split::part_module::{flux_part_modules_in, lbm_solver_for, module_memory, read_part_module, run_part_modules, solver_for, PartModule, LBM_SIZES};
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::sha256::sha256_hex;
use dyne_split::Split;

fn problem(kind: &str, grid: [usize; 3], coefficients: &str, boundary: &str) -> ProblemFile {
    let start: Vec<u8> = (0..grid.iter().product::<usize>()).flat_map(|i| ((i * i % 11) as f64 / 0.97).to_le_bytes()).collect();
    let mut file = parse(&format!(
        "[problem]\nkind = \"{kind}\"\ngrid = {grid:?}\nspacing = 0.1\ndt = 0.001\nsteps = 1\n[coefficients]\n{coefficients}\n[boundary]\nkind = \"{boundary}\"\n[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n",
        sha256_hex(&start)
    ))
    .unwrap();
    file.apply_initial(&start).unwrap();
    file
}

/// `grid` in boxes, `boxes` of them along each axis.
fn boxes(grid: [usize; 3], boxes: [usize; 3]) -> Split {
    let part = |i: usize| [i % grid[0], i / grid[0] % grid[1], i / (grid[0] * grid[1])].iter().zip(grid).zip(boxes).rev().fold(0, |p, ((&x, n), b)| p * b + x * b / n);
    Split { device: (0..grid.iter().product()).map(part).collect() }
}

fn bytes(modules: &[PartModule]) -> Vec<&[u8]> {
    modules.iter().map(|m| m.bytes.as_slice()).collect()
}

fn most_links(modules: &[PartModule]) -> usize {
    modules.iter().map(|m| read_part_module(&m.bytes).unwrap().links.len()).max().unwrap()
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The solver as one built before issue #594: without the export that says how many links it takes.
fn without_export(solver: &[u8]) -> Vec<u8> {
    let name = b"dyne_max_links";
    let at = solver.windows(name.len()).position(|w| w == name).expect("the solver exports it");
    let mut old = solver.to_vec();
    old[at..at + name.len()].copy_from_slice(b"dyne_not_known");
    old
}

#[test]
fn a_box_in_a_room_has_six_neighbours() {
    for (kind, coefficient, arithmetic) in [("heat", "alpha = 0.5", Arithmetic::F64), ("wave", "c = 1.0", Arithmetic::F32)] {
        let file = problem(kind, [6, 6, 6], coefficient, "insulated");
        let made = flux_part_modules_in(solver_for(8).unwrap(), arithmetic, &file, &boxes([6, 6, 6], [3, 3, 3])).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert_eq!((made.len(), most_links(&made)), (27, 6));
        let got = run_part_modules(&bytes(&made), 12, &NetOptions::new(0.2, 1000, 1500)).unwrap().0;
        let want = run_builtin_single_in(arithmetic, kind, &file.instance, &file.initial_state().unwrap(), 12).unwrap();
        assert!(same(&got, want.last().unwrap()), "{kind}");
    }
}

#[test]
fn a_pillar_of_air_has_eight_neighbours() {
    // periodic, so that every one of the nine has all eight; lists of up to nine cells per link, in two messages
    let file = problem("lbm", [9, 9, 3], "tau = 0.8", "periodic");
    let density: Vec<f64> = file.initial_state().unwrap().iter().map(|x| 1.0 + 0.01 * x).collect();
    for (k, (cells, received)) in LBM_SIZES.into_iter().enumerate() {
        let solver = lbm_solver_for(cells, received).unwrap();
        let made = flux_part_modules_in(solver, Arithmetic::F64, &file, &boxes([9, 9, 3], [3, 3, 1])).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert_eq!((made.len(), most_links(&made)), (9, 8));
        assert_eq!(module_memory(&made[0].bytes).unwrap().linear, [1, 2, 4][k] * 65536);
        let got = run_part_modules(&bytes(&made), 5, &NetOptions::new(0.2, 1000, 1500)).unwrap().0;
        let want = run_builtin_single_in(Arithmetic::F64, "lbm", &file.instance, &density, 5).unwrap();
        assert!(same(&got, want.last().unwrap()), "build {k}");
    }
}

#[test]
fn a_solver_without_the_export_has_four_links_as_before() {
    let file = problem("heat", [6, 6, 6], "alpha = 0.5", "insulated");
    let old = without_export(solver_for(8).unwrap());
    let e = flux_part_modules_in(&old, Arithmetic::F64, &file, &boxes([6, 6, 6], [3, 3, 3])).unwrap_err();
    assert!(e.to_json().contains("links and its solver takes 4"), "{}", e.to_json());
    let four = boxes([6, 6, 6], [3, 3, 1]);
    let (a, b) = (flux_part_modules_in(&old, Arithmetic::F64, &file, &four).unwrap(), flux_part_modules_in(solver_for(8).unwrap(), Arithmetic::F64, &file, &four).unwrap());
    assert_eq!(most_links(&a), 4);
    let run = |m: &[PartModule]| run_part_modules(&bytes(m), 12, &NetOptions::new(0.0, 1000, 0)).unwrap().0;
    assert!(same(&run(&a), &run(&b)));
}

#[test]
fn more_than_a_solver_holds_is_refused_when_the_files_are_made() {
    // every link within its 170 values, and more than the 680 that all links share
    let n = 13usize;
    let inside = |i: usize| [i % n, i / n % n, i / (n * n)];
    let file = problem("heat", [n, n, n], "alpha = 0.5", "insulated");
    // the core in six wedges, every one beside the shell: the shell sends 6 x 121 values
    let part = |i: usize| {
        let c = inside(i);
        if c.iter().any(|&x| x == 0 || x == n - 1) {
            return 0;
        }
        let d = c.map(|x| 2 * x as i64 - (n as i64 - 1));
        let a = (0..3).max_by_key(|&a| (d[a].abs(), a)).unwrap();
        1 + 2 * a + usize::from(d[a] > 0)
    };
    let split = Split { device: (0..n * n * n).map(part).collect() };
    let e = flux_part_modules_in(solver_for(2048).unwrap(), Arithmetic::F64, &file, &split).unwrap_err();
    assert!(e.to_json().contains("does not take part 0 with its 6 links"), "{}", e.to_json());
}
