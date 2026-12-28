//! A Poisson problem solved in the realtime mode, with messages late and lost (issue #561, REQ-EX-2 and REQ-GL-1).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::global::solve_plan;
use dyne_split::global_realtime::{solve_plan_realtime, RealtimeSolve};
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::realtime_run::{Drops, RealtimeOptions, SummaryWay};
use dyne_split::template::{equations, Boundary, ProblemInstance};

fn split(grid: &[u32], devices: usize, tolerance: u128) -> Partitioned {
    let mut inst = ProblemInstance::new(grid, Rational::ONE, Rational::ONE);
    inst.boundary = Boundary::Fixed;
    let ids: Vec<String> = (0..devices).map(|i| format!("pc-{i}")).collect();
    let map = format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, devices: [{}]}}\ndevices:\n{}", ids.join(", "), ids.iter().map(|id| format!("  - {{id: {id}, class: cpu}}\n")).collect::<String>());
    let options = PlanOptions { tolerance: Rational::new(1, tolerance).unwrap(), max_exchanges: 200_000, ..PlanOptions::default() };
    partition_instance(&equations::poisson(), &inst, &DeviceMapInput::from_yaml(&map).unwrap(), &Settings::default(), &options).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

fn rhs(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.5 + (i * i % 7) as f64 / 10.0).collect()
}

type Late<'a> = &'a dyn Fn(usize, u64) -> Option<u64>;

/// `border(flow, step)` and `summary(part * 2 + way, step)` say when a message arrives.
fn solve(p: &Partitioned, border: Late<'_>, summary: Late<'_>) -> RealtimeSolve {
    let options = RealtimeOptions { tolerance: 1e-5, arrival: border };
    let way = |part: usize, way: SummaryWay, s: u64| summary(2 * part + usize::from(way == SummaryWay::Down), s);
    solve_plan_realtime(&p.demand, &p.plan, &rhs(p.demand.units.len()), &options, &way).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

/// With every message in time the realtime solve is the exact mode's, bit for bit.
#[test]
fn in_time_it_is_the_exact_solve() {
    for (grid, devices) in [(&[40][..], 3), (&[12, 10], 4), (&[6, 5, 4], 2), (&[9], 1)] {
        let p = split(grid, devices, 100_000_000);
        let exact = solve_plan(&p.demand, &p.plan, &rhs(p.demand.units.len()), p.plan.global.is_some()).unwrap();
        let run = solve(&p, &|_, s| Some(s), &|_, s| Some(s));
        assert!(run.converged && run.within, "{grid:?}: {:e}", run.error);
        assert_eq!((run.iterations, run.sweeps), (exact.iterations, exact.sweeps), "{grid:?}");
        assert!(run.values.iter().zip(&exact.values).all(|(a, b)| a.to_bits() == b.to_bits()), "{grid:?}");
        assert_eq!(run.summaries.iter().map(|s| s.summaries).sum::<u64>(), exact.summaries);
        assert_eq!(run.corrected * p.plan.parts.len() as u64, exact.corrections);
        assert!(run.deliveries.iter().all(|d| d.late + d.lost + d.stale_steps == 0));
    }
}

/// Late by a different number of steps per link, lost with a fixed rate, only the corrections or only the summaries
/// affected: the solve converges to the solution of one device.
#[test]
fn it_converges_with_late_and_lost_messages() {
    let p = split(&[12, 10], 4, 100_000_000);
    let in_time = solve(&p, &|_, s| Some(s), &|_, s| Some(s));
    let (border, summary) = (Drops { rate: Rational::new(1, 5).unwrap(), seed: 7 }, Drops { rate: Rational::new(1, 5).unwrap(), seed: 8 });
    let lost = |d: &Drops, i: usize, s: u64| (!d.lost(i, s, 0)).then_some(s);
    let late = |i: usize, s: u64| s + (i as u64 * 5 + s * s) % 4;
    let cases: [(&str, Late<'_>, Late<'_>); 6] = [
        ("late", &|i, s| Some(late(i, s)), &|i, s| Some(late(i + 1, s))),
        ("always late", &|_, s| Some(s + 3), &|_, s| Some(s + 2)),
        ("lost", &|i, s| lost(&border, i, s), &|i, s| lost(&summary, i, s)),
        ("late and lost", &|i, s| lost(&border, i, s).map(|s| late(i, s)), &|i, s| lost(&summary, i, s).map(|s| late(i, s))),
        ("corrections that reach some parts", &|_, s| Some(s), &|i, s| if i % 2 == 1 { lost(&Drops { rate: Rational::new(1, 2).unwrap(), seed: 9 }, i, s) } else { Some(s) }),
        ("no corrections", &|_, s| Some(s), &|i, s| (i % 2 == 0).then_some(s)),
    ];
    for (name, border, summary) in cases {
        let run = solve(&p, border, summary);
        println!("{name}: {} rounds (in time {}), {} corrections, error {:e}", run.iterations, in_time.iterations, run.corrected, run.error);
        assert!(run.converged && run.within, "{name}: {:e}", run.error);
        assert!(run.iterations >= in_time.iterations, "{name}");
        assert_eq!(run.deliveries.iter().any(|d| d.late > 0), name.contains("late"), "{name}");
        // the same messages give the same bits
        assert_eq!(solve(&p, border, summary), run);
    }
}

/// Without a single residual of the whole field nothing ends the solve: it runs to the plan's limit and says so.
#[test]
fn without_summaries_it_does_not_say_that_it_converged() {
    let mut p = split(&[12], 2, 1000);
    for i in p.plan.interfaces.iter_mut() {
        i.exchange.per_step = dyne_split::plan::PerStep::UntilConverged { tolerance: Rational::new(1, 1000).unwrap(), max_exchanges: 50 };
    }
    let run = solve(&p, &|_, s| Some(s), &|i, s| (i != 0).then_some(s));
    assert!(!run.converged);
    assert_eq!((run.iterations, run.sweeps, run.corrected), (50, 50, 0));
    // a message cannot arrive before it is sent
    let early = RealtimeOptions { tolerance: 1e-5, arrival: &|_, s| s.checked_sub(1) };
    let e = solve_plan_realtime(&p.demand, &p.plan, &rhs(12), &early, &|_, _, s| Some(s)).unwrap_err();
    assert_eq!(e.code.as_str(), "E_BAD_INPUT");
}

/// Through the command, in `f64` and in `f32`, on devices that finish a sweep within the step and on slower ones.
#[test]
fn the_command_splits_and_solves_it() {
    let dir = std::env::temp_dir().join(format!("dyne-poisson-realtime-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let s = |p: &std::path::Path| p.to_str().unwrap().to_string();
    let dyne = |args: &[&str]| dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>());
    let (file, devices) = (dir.join("poisson.toml"), dir.join("devices.yaml"));
    std::fs::write(&file, "[problem]\nkind = \"poisson\"\ngrid = [12, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n").unwrap();
    for (n, (numeric, flops, tolerance)) in [("f64", 1_000_000_000, "1/100000000"), ("f64", 1_600_000, "1/100000000"), ("f32", 1_600_000, "1/100000")].into_iter().enumerate() {
        std::fs::write(&devices, format!("networks:\n  - {{id: lan, kind: wired, latency_s: 0.0008, devices: [a, b]}}\ndevices:\n  - {{id: a, class: cpu, flops: {flops}, numeric: {numeric}}}\n  - {{id: b, class: cpu, flops: {flops}, numeric: {numeric}}}\n")).unwrap();
        let out = dir.join(format!("out-{n}"));
        let text = dyne(&["partition", &s(&file), "--devices", &s(&devices), "--mode", "realtime", "--set", "latency_factor=1", "--set", &format!("solve_tolerance={tolerance}"), "-o", &s(&out)]).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert!(!text.contains("cannot run"), "{text}");
        let plan = std::fs::read_to_string(out.join("plan.json")).unwrap();
        assert!(plan.contains("sweeps with older values converge to the same solution") && !plan.contains("without bound"), "{plan}");
        dyne(&["verify", &s(&out)]).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let ran = dyne(&["run", &s(&out), "--verify-single"]).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert!(ran.contains("residual within the plan's tolerance: yes"), "{ran}");
        assert_eq!(ran.contains(" 0 late, 0 lost, 0 steps on an older value"), flops == 1_000_000_000, "{ran}");
        assert!(ran.trim_end().ends_with(": yes"), "{ran}");
        assert!(dyne(&["run", &s(&out), "--steps", "3"]).is_err());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
