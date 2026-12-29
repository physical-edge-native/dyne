//! A Poisson problem in very small and very large units: the squares of its numbers leave the range of the devices'
//! format although the numbers and the solution do not. A solve must not end before it has solved (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use dyne_split::builtin_run::Arithmetic;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::global::{solve_plan, solve_plan_with, solve_single_in, solve_two_level_single, GlobalOptions, Iteration};
use dyne_split::global_realtime::solve_plan_realtime;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::realtime_run::RealtimeOptions;
use dyne_split::template::{equations, Boundary, ProblemInstance};

fn map(devices: usize, numeric: &str) -> String {
    let ids: Vec<String> = (0..devices).map(|i| format!("pc-{i}")).collect();
    format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [{}]}}\ndevices:\n{}", ids.join(", "), ids.iter().map(|id| format!("  - {{id: {id}, class: cpu, numeric: {numeric}}}\n")).collect::<String>())
}

fn split(devices: usize, numeric: &str) -> Partitioned {
    split_grid(&[12, 12], devices, numeric)
}

fn split_grid(grid: &[u32], devices: usize, numeric: &str) -> Partitioned {
    let mut inst = ProblemInstance::new(grid, Rational::ONE, Rational::ONE);
    inst.boundary = Boundary::Fixed;
    let options = PlanOptions { tolerance: Rational::new(1, 10_000).unwrap(), ..PlanOptions::default() };
    partition_instance(&equations::poisson(), &inst, &DeviceMapInput::from_yaml(&map(devices, numeric)).unwrap(), &Settings::default(), &options).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

/// In units that differ by a power of two, every solve takes the same rounds to the same bits, times that power.
#[test]
fn every_solve_gives_the_same_bits_in_other_units() {
    let source: Vec<f64> = (0..144).map(|i| if (50..95).contains(&i) { 0.25 } else { 0.0 }).collect();
    for (numeric, ar, powers) in [("f32", Arithmetic::F32, &[-96, -70, -45, 45, 70, 100][..]), ("f64", Arithmetic::F64, &[-900, -540, -310, 310, 515, 900])] {
        let (one, p) = (split(1, numeric), split(3, numeric));
        let solve = |rhs: &[f64]| -> Vec<(u64, Vec<f64>)> {
            let exact = solve_plan(&p.demand, &p.plan, rhs, true).unwrap();
            let plain = solve_plan(&p.demand, &p.plan, rhs, false).unwrap();
            let lost = solve_plan_with(&p.demand, &p.plan, rhs, &GlobalOptions { use_global: true, global_until: Some(5) }).unwrap();
            let alone = solve_plan(&one.demand, &one.plan, rhs, false).unwrap();
            let (level, level_rounds, level_ok) = solve_two_level_single(&p.demand, &p.plan, rhs).unwrap();
            let (single, sweeps, single_ok) = solve_single_in(ar, &p.demand, rhs, 1e-4, 10_000);
            let options = RealtimeOptions { tolerance: 1e-2, arrival: &|i, s| Some(s + i as u64 % 2) };
            let late = solve_plan_realtime(&p.demand, &p.plan, rhs, &options, &|_, _, s| Some(s)).unwrap();
            assert!(exact.converged && plain.converged && lost.converged && alone.converged && level_ok && single_ok && late.converged && late.within);
            assert!(exact.values == level && plain.values == single && alone.values == single);
            assert!(late.error > 0.0 && late.error < 1e-2, "{:e}", late.error);
            vec![(exact.iterations, exact.values), (plain.iterations, plain.values), (lost.iterations, lost.values), (alone.iterations, alone.values), (level_rounds, level), (sweeps, single), (late.iterations, late.values)]
        };
        let usual = solve(&source);
        assert!(usual.iter().all(|(rounds, v)| *rounds > 20 && v.iter().all(|&x| x > 0.0)));
        for &power in powers {
            // (in two steps: 2^900 times 2^900 is not a number)
            let unit = 2f64.powi(power);
            let other = solve(&source.iter().map(|c| c * unit).collect::<Vec<_>>());
            for (k, ((rounds, v), (rounds2, v2))) in usual.iter().zip(&other).enumerate() {
                assert_eq!(rounds, rounds2, "{numeric}, 2^{power}, solve {k}");
                assert!(v.iter().zip(v2).all(|(a, b)| (a * unit).to_bits() == b.to_bits()), "{numeric}, 2^{power}, solve {k}");
            }
        }
        // zeros are solved by zeros, at once
        let nothing = solve_plan(&p.demand, &p.plan, &[0.0; 144], true).unwrap();
        assert!(nothing.converged && nothing.sweeps == 0 && nothing.values == [0.0; 144]);
    }
}

/// The rounds of a run that can lose a device ([`Iteration`], in 64 bits).
#[test]
fn the_rounds_of_a_run_that_can_change_its_plan_do_not_end_early_either() {
    let p = split(3, "f64");
    let table = p.plan.exchange_table(&p.demand).unwrap();
    for unit in [1.0, 2f64.powi(-540), 2f64.powi(515)] {
        let it = Iteration::new(&p.demand, (0..144).map(|i| (1 + i % 5) as f64 * unit).collect()).unwrap();
        let (mut state, mut rounds) = (vec![0.0; 144], 0u64);
        while !it.residual(&state, &table.part, table.parts, 1e-4).1 {
            state = it.round(&state, &table, rounds > 0).unwrap();
            rounds += 1;
        }
        assert!(rounds > 20 && state.iter().all(|&x| x > 0.0), "{unit:e}: {rounds}");
    }
    assert!(Iteration::new(&p.demand, vec![1e-310; 144]).is_err());
}

/// One round at a time ([`Iteration`]) and in one go ([`solve_plan`]): the same rounds, residuals and values bit for bit,
/// in both formats, on a plane and in space (where the weight 1/6 is another number in each format), with the global
/// component and without. The source is not a power of two.
#[test]
fn round_by_round_is_the_solve_in_one_go() {
    for grid in [&[12u32, 10][..], &[7, 6, 5]] {
        let n = grid.iter().product::<u32>() as usize;
        let rhs: Vec<f64> = (0..n).map(|i| 0.1 * (1 + i % 7) as f64).collect();
        let mut ends = Vec::new();
        for (numeric, ar) in [("f32", Arithmetic::F32), ("f64", Arithmetic::F64)] {
            let p = split_grid(grid, 3, numeric);
            let table = p.plan.exchange_table(&p.demand).unwrap();
            for use_global in [true, false] {
                let solved = solve_plan(&p.demand, &p.plan, &rhs, use_global).unwrap();
                let it = Iteration::new_in(ar, &p.demand, rhs.clone()).unwrap();
                let (mut state, mut history) = (vec![0.0; n], Vec::new());
                loop {
                    let (_, within, largest) = it.residual(&state, &table.part, table.parts, 1e-4);
                    history.push(largest.to_bits());
                    if within {
                        break;
                    }
                    state = it.round(&state, &table, use_global && history.len() > 1).unwrap();
                }
                assert!(solved.converged && history.len() > 10, "{grid:?}, {numeric}, {use_global}");
                assert_eq!(history, solved.residual_history.iter().map(|r| r.to_bits()).collect::<Vec<_>>(), "{grid:?}, {numeric}, {use_global}");
                assert!(state.iter().zip(&solved.values).all(|(a, b)| a.to_bits() == b.to_bits()), "{grid:?}, {numeric}, {use_global}");
                ends.push(state);
            }
        }
        // (the two formats do not give the same numbers, so the comparison above says something)
        assert!(ends[0] != ends[2] && ends[1] != ends[3]);
        let small = vec![1e-39; n];
        assert!(Iteration::new_in(Arithmetic::F32, &split_grid(grid, 3, "f32").demand, small).is_err());
    }
}

/// What the format cannot hold is an error with a reason in every solve, never zeros called a solution.
#[test]
fn a_source_the_format_cannot_hold_is_refused() {
    for (numeric, ar, sizes) in [("f32", Arithmetic::F32, &[1e39, 1e-39, 1e-60][..]), ("f64", Arithmetic::F64, &[f64::INFINITY, 1e-310])] {
        let p = split(3, numeric);
        for &x in sizes {
            let rhs = vec![x; 144];
            let options = RealtimeOptions { tolerance: 1e-2, arrival: &|_, s| Some(s) };
            for e in [solve_plan(&p.demand, &p.plan, &rhs, true).unwrap_err(), solve_two_level_single(&p.demand, &p.plan, &rhs).unwrap_err(), solve_plan_realtime(&p.demand, &p.plan, &rhs, &options, &|_, _, s| Some(s)).unwrap_err()] {
                assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains(numeric), "{}", e.to_json());
            }
            assert!(!solve_single_in(ar, &p.demand, &rhs, 1e-4, 100).2);
        }
    }
}

fn dyne(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).output().unwrap()
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// The command, in every way to run a solve: the iterations of the problem in ordinary units, or an error.
#[test]
fn the_command_solves_or_refuses_in_every_mode() {
    let dir: PathBuf = std::env::temp_dir().join(format!("dyne-units-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (model, devices, runtime, out) = (dir.join("p.toml"), dir.join("d.yaml"), dir.join("r.yaml"), dir.join("out"));
    std::fs::write(&runtime, "version: 1\n").unwrap();
    // the printed text of a run, or the error
    let run = |numeric: &str, count: usize, spacing: &str, source: Option<f64>, mode: &str, more: &[&str]| -> Result<String, String> {
        let mut text = format!("[problem]\nkind = \"poisson\"\ngrid = [12, 12]\nspacing = {spacing}\ndt = 1\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n");
        if let Some(x) = source {
            let bytes: Vec<u8> = (0..144).flat_map(|i| if (50..95).contains(&i) { x } else { 0.0 }.to_le_bytes()).collect();
            text += &format!("\n[initial]\nfile = \"f.f64\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&bytes));
            std::fs::write(dir.join("f.f64"), bytes).unwrap();
        }
        std::fs::write(&model, text).unwrap();
        std::fs::write(&devices, map(count, numeric)).unwrap();
        let _ = std::fs::remove_dir_all(&out);
        let o = dyne(&["partition", s(&model), "--devices", s(&devices), "--mode", mode, "--fallback-plans", "never", "-o", s(&out)]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let o = dyne(&[&["run", s(&out)][..], more].concat());
        let (printed, error) = (String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned());
        if o.status.success() { Ok(printed) } else { Err(error) }
    };
    let rounds = |text: &str| -> u64 {
        let words: Vec<&str> = text.split_whitespace().collect();
        let at = words.iter().position(|w| w.starts_with("iterations") || *w == "rounds").unwrap_or_else(|| panic!("{text}"));
        words[at - 1].parse().unwrap()
    };
    let ways: [(usize, &str, &[&str]); 4] = [(3, "exact", &["--verify-single"]), (1, "exact", &["--verify-single"]), (3, "realtime", &["--verify-single"]), (3, "exact", &["--runtime", s(&runtime)])];
    for (count, mode, more) in ways {
        let usual32 = rounds(&run("f32", count, "1", None, mode, more).unwrap());
        for spacing in ["1e10", "1e-12"] {
            let text = run("f32", count, spacing, None, mode, more).unwrap_or_else(|e| panic!("{count} {mode} {spacing}: {e}"));
            // (not a power of two: the rounding differs, and with it now and then the last round)
            assert!(rounds(&text).abs_diff(usual32) <= 2 && usual32 > 20, "{count} {mode} {spacing}, {usual32}: {text}");
        }
        // the squares of the residuals alone vanish: that ended after half of the rounds
        let text = run("f32", count, "1e-4", Some(1e-12), mode, more).unwrap();
        let usual = rounds(&run("f32", count, "1", Some(1.0), mode, more).unwrap());
        assert!(rounds(&text).abs_diff(usual) <= 2, "{count} {mode}, {usual}: {text}");
        let usual64 = rounds(&run("f64", count, "1", Some(1.0), mode, more).unwrap());
        for source in [1e155, 1e-160] {
            let text = run("f64", count, "1", Some(source), mode, more).unwrap();
            assert!(rounds(&text).abs_diff(usual64) <= 2 && usual64 > 20, "{count} {mode} {source:e}, {usual64}: {text}");
        }
        // no solution to be had: an error that says why, and no zeros
        for (numeric, spacing, source) in [("f32", "1", 1e-45), ("f32", "1", 1e40)] {
            let e = run(numeric, count, spacing, Some(source), mode, more).unwrap_err();
            assert!(e.contains("E_BAD_INPUT") && e.contains("the right-hand side of the solve") && e.contains("f32"), "{count} {mode} {source:e}: {e}");
        }
        // a source that fits and a solution that does not: it does not converge, and is not called solved
        let e = run("f32", count, "1", Some(1e39), mode, more).unwrap_err();
        assert!(e.contains("did not reach the plan's tolerance"), "{count} {mode}: {e}");
        assert!(more.contains(&"--runtime") || e.contains("the values left the range of f32"), "{count} {mode}: {e}");
        let zeros = run("f32", count, "1", Some(0.0), mode, more).unwrap();
        assert!(zeros.contains("(0 sweeps") || zeros.contains(" 0 sweeps"), "{zeros}");
    }
    // the spacing alone takes the constants out of the range of any format
    for (count, mode) in [(3, "exact"), (1, "exact"), (3, "realtime")] {
        for (spacing, source) in [("1e-15", 1e-300), ("1e15", 1e300)] {
            let e = run("f64", count, spacing, Some(source), mode, &[]).unwrap_err();
            assert!(e.contains("[problem] spacing") && e.contains("choose other units"), "{count} {mode} {spacing}: {e}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
