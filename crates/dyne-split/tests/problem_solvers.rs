//! The equations a problem file can name, run under a matched split and compared bit for bit with one device
//! (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::exec::{run, run_single, run_table, run_table_single};
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, PlanOptions};
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::solvers::{poisson_rhs, GridSolver};
use dyne_split::Split;

fn devices(n: usize) -> String {
    let ids: Vec<String> = (0..n).map(|i| format!("pc-{i}")).collect();
    let mut y = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in ids {
        y.push_str(&format!("  - id: {id}\n    class: cpu\n    flops: 20000\n"));
    }
    y
}

fn file(kind: &str, grid: &str, extra: &str, coefficients: &str, rest: &str) -> ProblemFile {
    let text = format!("[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = 0.05\ndt = 0.001\nsteps = 40\n{extra}\n[coefficients]\n{coefficients}\n{rest}");
    parse(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// Runs `f` under the split the matcher makes for `n` devices, twice: with the plain executor and with the plan's
/// exchange table; both must equal their single-device runs bit for bit. Returns the final values.
fn check(f: &ProblemFile, n: usize) -> Vec<f64> {
    let made = f.graph().unwrap();
    let problem = made.graph.to_problem();
    let solver = GridSolver::new(f).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let map = DeviceMapInput::from_yaml(&devices(n)).unwrap();
    let part = partition_instance(&f.template(), &f.instance, &map, &Settings::default(), &PlanOptions::default())
        .unwrap_or_else(|e| panic!("{}: {}", f.kind, e.to_json()));
    let used: std::collections::BTreeSet<usize> = part.matching.device.iter().copied().collect();
    assert_eq!(used.len(), n, "{}: every device has a part", f.kind);

    let one = run_single(&problem, &solver, f.steps).unwrap();
    let split = run(&problem, &Split { device: part.matching.device.clone() }, &solver, f.steps).unwrap_or_else(|e| panic!("{}: {e:?}", f.kind));
    assert!(one.values.iter().zip(&split.values).all(|(a, b)| a.to_bits() == b.to_bits()), "{}: split differs from one device", f.kind);
    assert!(one.values.iter().all(|x| x.is_finite()), "{}", f.kind);
    // the values moved: the run is not the initial pattern
    let start = run_single(&problem, &solver, 0).unwrap();
    assert_ne!(one.values, start.values, "{}", f.kind);

    // the plan's own exchange settings (halo width, period, direction)
    let table = part.plan.exchange_table(&part.demand).unwrap_or_else(|e| panic!("{}: {}", f.kind, e.to_json()));
    let by_plan = run_table(&problem, &table, &solver, f.steps).unwrap_or_else(|e| panic!("{}: {e:?}", f.kind));
    let by_plan_one = run_table_single(&problem, &table, &solver, f.steps).unwrap();
    assert!(by_plan.run.values.iter().zip(&by_plan_one.values).all(|(a, b)| a.to_bits() == b.to_bits()), "{}: the plan's run differs", f.kind);
    // the solver keeps the executor's update intervals itself, so both executors give the same bits
    assert!(by_plan_one.values.iter().zip(&one.values).all(|(a, b)| a.to_bits() == b.to_bits()), "{}: the two executors differ", f.kind);
    one.values
}

#[test]
fn every_explicit_equation_is_bit_exact_under_a_matched_split() {
    let g = "[12, 9]";
    let cases = [
        file("heat", g, "", "alpha = 0.5", ""),
        file("heat", g, "", "alpha = 0.5", "[boundary]\nkind = \"periodic\"\n"),
        file("wave", g, "", "c = 10", "[boundary]\nkind = \"fixed\"\n"),
        file("vibration", g, "", "k = 40000\nm = 1", ""),
        file("anisotropic_diffusion", g, "", "alpha_x = 0.5\nalpha_y = 0.05", ""),
        file("anisotropic_diffusion", g, "", "alpha_x = 0.5\nalpha_y = 0", ""),
        file("advection_upwind", g, "", "", "[flow]\nvelocity = [10, -4]\n[boundary]\nkind = \"periodic\"\n"),
        file("advection_upwind", g, "", "", "[flow]\nvelocity = [0, 10]\n"),
        file("fourth_order", g, "", "kappa = 0.00000005", ""),
        file("fourth_order", g, "", "kappa = 0.00000005", "[boundary]\nkind = \"periodic\"\n"),
        file("one_way_pair", g, "source_every = 4", "alpha = 0.5\nalpha_source = 0.05\ngamma = 2", ""),
        file("one_way_pair", g, "", "alpha = 0.5\nalpha_source = 0.05\ngamma = 2", ""),
        file("heat", "[30]", "", "alpha = 0.5", ""),
        file("fourth_order", "[30]", "", "kappa = 0.00000005", ""),
        file("heat", "[6, 5, 4]", "", "alpha = 0.3125", ""),
        file("fourth_order", "[6, 6, 5]", "", "kappa = 0.00000002", ""),
        file("advection_upwind", "[6, 5, 4]", "", "", "[flow]\nvelocity = [5, -5, 5]\n"),
    ];
    for f in &cases {
        for n in [2, 4] {
            check(f, n);
        }
    }
}

#[test]
fn the_steps_do_what_their_equations_say() {
    // diffusion with insulated edges keeps the total; so does the fourth-order step and periodic advection
    let total = |v: &[f64]| v.iter().sum::<f64>();
    let block = 4.0 * 3.0;
    for f in [
        file("heat", "[12, 9]", "", "alpha = 0.5", ""),
        file("anisotropic_diffusion", "[12, 9]", "", "alpha_x = 0.5\nalpha_y = 0.05", ""),
        file("fourth_order", "[12, 9]", "", "kappa = 0.00000005", "[boundary]\nkind = \"periodic\"\n"),
        file("advection_upwind", "[12, 9]", "", "", "[flow]\nvelocity = [10, -4]\n[boundary]\nkind = \"periodic\"\n"),
    ] {
        let v = check(&f, 2);
        assert!((total(&v) - block).abs() < 1e-9, "{}: total {}", f.kind, total(&v));
    }
    // upwind advection along +x with speed dx / dt moves the pattern one point per step
    let f = file("advection_upwind", "[12]", "", "", "[flow]\nvelocity = [50]\n[boundary]\nkind = \"periodic\"\n");
    let solver = GridSolver::new(&f).unwrap();
    let problem = f.graph().unwrap().graph.to_problem();
    let moved = run_single(&problem, &solver, 3).unwrap().values;
    let start = run_single(&problem, &solver, 0).unwrap().values;
    assert_eq!(moved, (0..12).map(|i| start[(i + 12 - 3) % 12]).collect::<Vec<_>>());
    // the driven field of the pair differs from plain heat only through the source
    let pair = check(&file("one_way_pair", "[12, 9]", "", "alpha = 0.5\nalpha_source = 0.05\ngamma = 0", ""), 2);
    let heat = check(&file("heat", "[12, 9]", "", "alpha = 0.5", ""), 2);
    assert_eq!(&pair[108..], &heat[..]);
    let driven = check(&file("one_way_pair", "[12, 9]", "", "alpha = 0.5\nalpha_source = 0.05\ngamma = 2", ""), 2);
    assert!(total(&driven[108..]) > total(&heat) + 0.1);
}

#[test]
fn what_has_no_arithmetic_says_so() {
    let lbm = file("lbm", "[12, 9]", "", "tau = 0.8", "");
    assert_eq!(GridSolver::new(&lbm).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    let poisson = file("poisson", "[12, 9]", "", "", "[boundary]\nkind = \"fixed\"\n");
    assert_eq!(GridSolver::new(&poisson).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    assert_eq!(GridSolver::new(&file("heat", "[12, 9]", "", "", "")).unwrap_err().code.as_str(), "E_BAD_INPUT");
    // the right-hand side of the Poisson solve: dx² f / (2 d), f the initial pattern
    let rhs = poisson_rhs(&poisson);
    assert_eq!(rhs.len(), 108);
    assert_eq!((rhs[0], rhs[4 + 12 * 3]), (0.0, 0.05 * 0.05 / 4.0));
}

#[test]
fn a_poisson_problem_file_reaches_the_global_solve() {
    use dyne_split::global::{solve_plan, solve_single};
    let f = file("poisson", "[12, 12]", "", "", "[boundary]\nkind = \"fixed\"\n");
    let map = DeviceMapInput::from_yaml(&devices(4)).unwrap();
    let part = partition_instance(&f.template(), &f.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap();
    assert!(part.plan.global.is_some());
    let rhs = poisson_rhs(&f);
    let (reference, _, ok) = solve_single(&part.demand, &rhs, 1e-6, 100_000);
    assert!(ok);
    let run = solve_plan(&part.demand, &part.plan, &rhs, true).unwrap();
    assert!(run.converged);
    let scale = reference.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(scale > 0.0);
    let worst = run.values.iter().zip(&reference).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(worst <= 1e-3 * scale, "largest difference {worst} against values up to {scale}");
}

/// The right-hand side of a Poisson problem: the source term scaled by dx² / (2 d), from the pattern or from a
/// file of initial values.
#[test]
fn the_poisson_right_hand_side_is_scaled_from_the_source() {
    use dyne_split::solvers::poisson_constants;
    let text = |initial: &str| format!("[problem]\nkind = \"poisson\"\ngrid = [4, 2]\nspacing = 0.5\ndt = 1\nsteps = 1\n[boundary]\nkind = \"fixed\"\n[initial]\n{initial}\n");
    let pattern = dyne_split::problem_file::parse(&text("pattern = \"centre_block\"")).unwrap();
    let f = pattern.initial_state().unwrap();
    assert_eq!(poisson_rhs(&pattern), poisson_constants(&pattern.instance, &f));
    // dx² / (2 d) = 0.25 / 4
    assert_eq!(poisson_constants(&pattern.instance, &[16.0, -8.0]), [1.0, -0.5]);
    let source: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let bytes: Vec<u8> = source.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut file = dyne_split::problem_file::parse(&text(&format!("file = \"f.f64\"\nsha256 = \"{}\"", dyne_split::sha256::sha256_hex(&bytes)))).unwrap();
    file.apply_initial(&bytes).unwrap();
    assert_eq!(poisson_rhs(&file), poisson_constants(&file.instance, &source));
}

/// A setting is used or refused: an equation takes only its own coefficients and flow, and the solver without a
/// changing velocity refuses one.
#[test]
fn settings_the_equation_does_not_use_are_refused() {
    let text = |kind: &str, grid: &str, coefficients: &str, rest: &str| {
        format!("[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = 1\ndt = 0.1\nsteps = 3\n[coefficients]\n{coefficients}\n{rest}\n")
    };
    let parse = dyne_split::problem_file::parse;
    for (kind, grid, own) in [
        ("heat", "[7, 6]", "alpha = 1"),
        ("wave", "[7, 6]", "c = 2"),
        ("vibration", "[7, 6]", "k = 9\nm = 1"),
        ("lbm", "[5, 4, 4]", "tau = 0.8"),
        ("anisotropic_diffusion", "[7, 6]", "alpha_x = 1\nalpha_y = 0.3"),
        ("fourth_order", "[9, 9]", "kappa = 0.1"),
        ("one_way_pair", "[7, 6]", "alpha = 1\nalpha_source = 0.5\ngamma = 0.2"),
        ("poisson", "[7, 6]", ""),
        ("lbm_with_scalar_3d", "[5, 4, 4]", "tau = 0.8\nu_ref = 0.05"),
    ] {
        let good = parse(&text(kind, grid, own, "")).unwrap_or_else(|e| panic!("{kind}: {e}"));
        assert!(good.graph().is_ok(), "{kind}");
        let e = parse(&text(kind, grid, &format!("{own}\nzeta = 3"), "")).unwrap_err();
        assert!(e.reason.contains("does not use `zeta`"), "{kind}: {e}");
        let speeds = if grid.matches(',').count() == 2 { "[1, 1, 1]" } else { "[1, 1]" };
        let e = parse(&text(kind, grid, own, &format!("[flow]\nvelocity = {speeds}"))).unwrap_err();
        assert!(e.reason.contains("no velocity"), "{kind}: {e}");
    }
    // an axis the grid does not have
    assert!(parse(&text("anisotropic_diffusion", "[7, 6]", "alpha_x = 1\nalpha_y = 1\nalpha_z = 1", "")).unwrap_err().reason.contains("alpha_z"));
    assert!(parse(&text("anisotropic_diffusion", "[7, 6, 5]", "alpha_x = 1\nalpha_y = 1\nalpha_z = 1", "")).is_ok());
    // a velocity that changes is flow_run's
    let turning = parse(&text("advection_upwind", "[7, 6]", "", "[flow]\nvelocity_schedule = [[0, 2, 1], [5, -2, 1]]")).unwrap();
    assert_eq!(GridSolver::new(&turning).unwrap_err().code, dyne_split::error::ErrorCode::ModeUnsupported);
}

/// The Poisson solve takes 0 outside the grid: a problem with another boundary or solid cells is refused, not solved
/// as if it had that one.
#[test]
fn a_poisson_problem_with_another_boundary_is_refused() {
    use dyne_split::global::solve_plan;
    use dyne_split::solvers::{poisson_constants, solve_poisson};
    let map = DeviceMapInput::from_yaml("version: 1\nnetworks:\n  - {id: l, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n").unwrap();
    let source = vec![1.0; 20];
    for boundary in ["fixed", "insulated", "periodic"] {
        let f = dyne_split::problem_file::parse(&format!("[problem]\nkind = \"poisson\"\ngrid = [20]\nspacing = 0.5\ndt = 1\nsteps = 1\n[boundary]\nkind = \"{boundary}\"\n")).unwrap();
        let p = partition_instance(&f.template(), &f.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let run = solve_poisson(&f.instance, &p.demand, &p.plan, &source, true);
        if boundary == "fixed" {
            let run = run.unwrap();
            assert!(run.converged);
            assert_eq!(run, solve_plan(&p.demand, &p.plan, &poisson_constants(&f.instance, &source), true).unwrap());
            let mut walled = f.instance.clone();
            walled.solid = Some((0..20).map(|i| i == 9).collect());
            assert!(solve_poisson(&walled, &p.demand, &p.plan, &source, true).is_err());
        } else {
            assert_eq!(run.unwrap_err().code, dyne_split::error::ErrorCode::ModeUnsupported, "{boundary}");
        }
    }
}
