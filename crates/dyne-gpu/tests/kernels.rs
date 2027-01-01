//! The kernel of the built-in physics solvers without a GPU: the same source, compiled by a C compiler, against Dyne's own
//! solver on one CPU, whole and in parts (issue #585).
//!
//! Only with the Cargo feature `cuda`. Needs a Python with numpy (`DYNE_PYTHON`, or `python3`) and a C compiler.
//! Without a compiler that joins multiplications and additions the operations are the same, so the bits are compared. On a
//! GPU a tolerance is promised and no more.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg(feature = "cuda")]

use dyne_gpu::kernels::{KernelRunner, Target};
use dyne_gpu::models::drawn;
use dyne_gpu::stencil::Stencil;
use dyne_gpu::Agreement;
use dyne_split::builtin_run::{run_builtin_single_in, BuiltinState};
use dyne_split::error::ErrorCode;
use dyne_split::num::Format;
use dyne_split::rational::Rational;
use dyne_split::template::{Boundary, Coefficient, ProblemInstance};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

fn problem(kind: &str, grid: &[u32]) -> ProblemInstance {
    let p = ProblemInstance::new(grid, r(1, 10), r(1, 100));
    match kind {
        "heat" => p.with("alpha", r(13, 100)),
        "wave" => p.with("c", r(37, 10)),
        _ => p.with("k", r(700, 1)).with("m", r(1, 1)),
    }
}

/// Compares the whole problem (32 bits), two slabs along the last axis (64 bits), and units scattered over three parts
/// with the reference.
fn check(kind: &str, inst: &ProblemInstance) {
    for format in [Format::F32, Format::F64] {
        let s = Stencil::of(kind, inst, format).unwrap_or_else(|e| panic!("{kind}: {}", e.to_json()));
        let n = s.units;
        let initial = drawn(9, n, Format::F64);
        let steps = 9;
        let states = run_builtin_single_in(s.arithmetic(), kind, inst, &initial, steps).unwrap_or_else(|e| panic!("{kind}: {}", e.to_json()));
        let scattered: Vec<usize> = (0..n).map(|v| (v * 7 + v / 5) % 3).collect();
        let slabs = if format == Format::F32 { 1 } else { 2 };
        for parts in [(0..n).map(|v| v * slabs / n).collect(), scattered] {
            let mut runner = KernelRunner::new(Target::CCompiler, &s, &s.divide(&parts).unwrap()).unwrap_or_else(|e| panic!("{kind}: {}", e.to_json()));
            assert!(runner.device().starts_with("CPU, the kernel compiled by "), "{}", runner.device());
            assert_eq!(runner.agreement(), Agreement::of_another_runtime(format));
            // in two stretches: a run goes on from any state
            let start = BuiltinState::initial_in(s.arithmetic(), kind, inst, &initial);
            let middle = runner.run(&start, 1).unwrap();
            assert!(Agreement::BitExact.holds(&middle.values, &states[0]), "{kind} {:?} {format:?}: first step", inst.grid);
            let end = runner.run(&middle, steps - 1).unwrap();
            assert_eq!(end.step, steps);
            assert!(Agreement::BitExact.holds(&end.values, states.last().unwrap()), "{kind} {:?} {format:?}", inst.grid);
            if s.leapfrog {
                assert!(Agreement::BitExact.holds(&end.previous, &states[steps as usize - 2]));
            }
        }
    }
}

#[test]
fn heat_wave_and_vibration_in_one_two_and_three_dimensions() {
    for kind in ["heat", "wave", "vibration"] {
        for grid in [&[17][..], &[7, 6], &[5, 4, 3]] {
            // (vibration differs from the wave in its coefficient only)
            let edges = if kind == "vibration" { &[Boundary::Insulated][..] } else { &[Boundary::Insulated, Boundary::Fixed, Boundary::Periodic] };
            for &boundary in edges {
                let mut p = problem(kind, grid);
                if kind != "heat" && grid.len() == 3 {
                    p.dt = r(1, 200);
                }
                p.boundary = boundary;
                check(kind, &p);
            }
        }
    }
}

#[test]
fn walls_and_a_coefficient_per_place() {
    for boundary in [Boundary::Insulated, Boundary::Fixed, Boundary::Periodic] {
        for kind in ["heat", "wave"] {
            let mut p = problem(kind, &[8, 7]);
            p.boundary = boundary;
            p.solid = Some((0..56).map(|i| i % 8 == 3 && i / 8 != 2 || i == 0).collect());
            check(kind, &p);
        }
        let mut p = problem("heat", &[6, 5]);
        p.boundary = boundary;
        // some places conduct nothing
        p.coefficients.insert("alpha".to_string(), Coefficient { reference: r(13, 100), values: Some((0..30).map(|i| r([13, 7, 0, 1, 11][i % 5], 100)).collect()) });
        check("heat", &p);
    }
}

#[test]
fn a_part_receives_each_value_once() {
    let s = Stencil::of("heat", &problem("heat", &[6, 4]), Format::F64).unwrap();
    // two halves, cut along the middle of the second axis: six values each way
    let d = s.divide(&(0..24).map(|v| v / 12).collect::<Vec<_>>()).unwrap();
    assert_eq!(d.links.iter().map(|l| (l.from, l.to, l.sends.len(), l.at)).collect::<Vec<_>>(), [(1, 0, 6, 12), (0, 1, 6, 12)]);
    assert_eq!(s.divide(&[0; 3]).unwrap_err().code, ErrorCode::BadInput);
    assert_eq!(s.divide(&(0..24).map(|v| v % 2 * 2).collect::<Vec<_>>()).unwrap_err().code, ErrorCode::BadInput);
}

#[test]
fn what_has_no_kernel_is_an_error() {
    assert_eq!(Stencil::of("lbm", &problem("heat", &[4, 4, 4]), Format::F64).unwrap_err().code, ErrorCode::ModeUnsupported);
    // not stable
    let mut p = problem("heat", &[8, 8]);
    p.dt = r(1, 1);
    assert_eq!(Stencil::of("heat", &p, Format::F64).unwrap_err().code, ErrorCode::Unstable);
}

#[test]
fn without_a_gpu_it_is_an_error_and_never_the_cpu() {
    let s = Stencil::of("heat", &problem("heat", &[4, 4]), Format::F64).unwrap();
    let whole = s.divide(&[0; 16]).unwrap();
    let e = KernelRunner::new(Target::Cuda, &s, &whole).err().expect("this test is for a computer without cupy or a GPU").to_json();
    assert!(e.contains("a GPU cannot be used"), "{e}");
    let e = KernelRunner::with_python("no-such-python", Target::CCompiler, &s, &whole).err().unwrap().to_json();
    assert!(e.contains("no-such-python cannot be started"), "{e}");
}
