//! The kernel in the runner of grids in turns (`dyne_split::grid_turns`, issue #600), compiled by a C compiler: the values
//! are, bit for bit, those of Dyne's own arithmetic. On a GPU a tolerance is promised and no more.
//!
//! Only with the Cargo feature `cuda`. Needs a Python with numpy (`DYNE_PYTHON`, or `python3`) and a C compiler.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg(feature = "cuda")]

use dyne_gpu::kernels::{GridRunner, Target};
use dyne_split::builtin_run::Arithmetic;
use dyne_split::commands::{main, main_with};
use dyne_split::engine::{Engine, Engines, Grid, GridEngine};
use dyne_split::error::{SplitError, SplitResult};
use dyne_split::grid_turns::{run, run_with, GridProblem, Slabs};
use dyne_split::num::Format;
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::template::Boundary;

fn problem(kind: &str, grid: &[u32], boundary: Boundary, solid: bool) -> ProblemFile {
    let of = match kind {
        "heat" => "alpha = 0.13",
        "wave" => "c = 0.5",
        "vibration" => "k = 0.2\nm = 1",
        _ => "tau = 0.8",
    };
    let mut pf = parse(&format!("[problem]\nkind = \"{kind}\"\ngrid = {grid:?}\nspacing = 1\ndt = 1\nsteps = 7\n\n[coefficients]\n{of}\n")).unwrap_or_else(|e| panic!("{e:?}"));
    pf.instance.boundary = boundary;
    let points = grid.iter().product::<u32>() as usize;
    if solid {
        pf.instance.solid = Some((0..points).map(|p| p % 5 == 3 || p == 0).collect());
    }
    pf.initial_values = Some((0..points).map(|i| 1.0 + (i % 7) as f64 * 0.125 + if i > points / 3 { 0.5 } else { 0.0 }).collect());
    pf
}

/// The whole grid, one device in turns, three devices of which the first and the last have an engine.
fn ways(layers: usize) -> Vec<Slabs> {
    let (a, b, c) = (layers / 3, layers / 2, layers - 2);
    vec![
        Slabs { slabs: vec![vec![(0, layers)]], block: 1, ahead: false },
        Slabs { slabs: vec![vec![(0, a), (a, c), (c, layers)]], block: 3, ahead: true },
        Slabs { slabs: vec![vec![(0, a)], vec![(a, b)], vec![(b, c), (c, layers)]], block: 2, ahead: false },
    ]
}

fn check(kind: &str, grid: &[u32], boundary: Boundary, solid: bool) {
    let pf = problem(kind, grid, boundary, solid);
    // (walls in 32 bits, without them in 64)
    for arithmetic in [if solid { Arithmetic::F32 } else { Arithmetic::F64 }] {
        let p = GridProblem::new(&pf, arithmetic).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let shape = p.for_engine().unwrap();
        let mut engines: Vec<Option<Box<dyn GridEngine>>> = (0..3).map(|d| (d != 1).then(|| Box::new(GridRunner::new(Target::CCompiler, &shape).unwrap_or_else(|e| panic!("{}", e.to_json()))) as Box<dyn GridEngine>)).collect();
        let dir = std::env::temp_dir().join(format!("dyne-gpu-grid-{}-{kind}-{grid:?}-{boundary:?}-{solid}-{}", std::process::id(), arithmetic.name()).replace([' ', ','], ""));
        std::fs::create_dir_all(&dir).unwrap();
        for slabs in ways(p.layers) {
            let one = run(&pf, arithmetic, &slabs, 7, &dir, usize::MAX, None).unwrap();
            let nd = slabs.slabs.len();
            let got = run_with(&pf, arithmetic, &slabs, 7, &dir, usize::MAX, None, &mut engines[..nd], None).unwrap_or_else(|e| panic!("{}", e.to_json()));
            assert_eq!(got.values, one.values, "{kind} {grid:?} {boundary:?} {solid} {slabs:?}");
            assert_eq!((got.values_sha256, got.bytes), (one.values_sha256, one.bytes));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn slabs_by_the_kernel_have_the_bits_of_dynes_own_arithmetic() {
    for boundary in [Boundary::Insulated, Boundary::Fixed, Boundary::Periodic] {
        for (kind, grid) in [("heat", &[17][..]), ("wave", &[13]), ("heat", &[5, 9]), ("wave", &[6, 8]), ("heat", &[3, 4, 7]), ("vibration", &[4, 3, 8])] {
            for solid in [false, true] {
                check(kind, grid, boundary, solid);
            }
        }
    }
    // an axis of one point, periodic and not
    check("heat", &[1, 6], Boundary::Periodic, false);
    check("wave", &[3, 1, 6], Boundary::Periodic, false);
    check("wave", &[1, 6], Boundary::Fixed, false);
}

struct OnlyGrids(Target);

impl Engines for OnlyGrids {
    fn network(&mut self, _wanted: &str, _format: Format) -> SplitResult<Box<dyn Engine>> {
        Err(SplitError::bad_input("test", "not asked"))
    }
    fn grid(&mut self, _wanted: &str, grid: &Grid) -> SplitResult<Box<dyn GridEngine>> {
        Ok(Box::new(GridRunner::new(self.0, grid)?))
    }
}

#[test]
fn the_command_computes_a_problem_with_the_kernel_and_states_the_tolerance() {
    let dir = std::env::temp_dir().join(format!("dyne-gpu-grid-run-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    std::fs::write(path("device.yaml"), "version: 1\nnetworks: []\ndevices:\n  - {id: card, class: gpu}\n").unwrap();
    for (kind, of) in [("wave", "c = 0.5"), ("lbm", "tau = 0.8")] {
        std::fs::write(path("p.toml"), format!("[problem]\nkind = \"{kind}\"\ngrid = [8, 12]\nspacing = 1\ndt = 1\nsteps = 20\n\n[coefficients]\n{of}\n")).unwrap();
        let (toml, map, out) = (path("p.toml"), path("device.yaml"), path(kind));
        main(&["partition", &toml, "--devices", &map, "--parts", "1", "-o", &out].map(String::from)).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let args = ["run", &out, "--engine", "any", "--verify-single"].map(String::from);
        let done = main_with(&args, &mut OnlyGrids(Target::CCompiler));
        if kind == "lbm" {
            assert!(done.unwrap_err().to_json().contains("no kernel for the lattice Boltzmann method"));
            continue;
        }
        let text = done.unwrap_or_else(|e| panic!("{}", e.to_json()));
        for line in ["card computed with CPU, the kernel compiled by ", "within 1/10000 of (1 + |value|), not bit for bit\n", "compared with one device: within the tolerance of 1/10000\n"] {
            assert!(text.contains(line), "{line}{text}");
        }
        // a gpu that is not there is an error
        let e = main_with(&args, &mut OnlyGrids(Target::Cuda)).expect_err("this test is for a computer without a GPU").to_json();
        assert!(e.contains("a GPU cannot be used"), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
