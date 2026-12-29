//! Local time steps: where the heat coefficient is large, the places take several small steps within one step;
//! the split run equals the single run bit for bit (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::{builtin, builtin_template};
use dyne_split::error::ErrorCode;
use dyne_split::exec::{ExchangeTable, Flow};
use dyne_split::matching::Settings;
use dyne_split::multirate_run::{run_heat_multirate, run_heat_multirate_single};
use dyne_split::plan::{partition_instance, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{check_stability, substeps, Boundary, Coefficient, ProblemInstance};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

fn devices(n: usize) -> String {
    let ids: Vec<String> = (0..n).map(|i| format!("pc-{i}")).collect();
    let mut y = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in ids {
        y.push_str(&format!("  - id: {id}\n    class: cpu\n"));
    }
    y
}

/// A 14 x 10 plate with `alpha dt / dx² = 1/8` (the limit in 2D is 1/4), and a 3 x 4 block where the coefficient
/// is five times as large: 5/8 there, so the block needs 3 small steps.
fn plate(boundary: Boundary) -> (ProblemInstance, Vec<bool>) {
    let (nx, ny) = (14usize, 10usize);
    let slow = r(5, 16);
    let block: Vec<bool> = (0..nx * ny).map(|p| (5..8).contains(&(p % nx)) && (3..7).contains(&(p / nx))).collect();
    let values = block.iter().map(|&b| if b { r(25, 16) } else { slow }).collect();
    let mut inst = ProblemInstance::new(&[nx as u32, ny as u32], r(1, 20), r(1, 1000));
    inst.coefficients.insert("alpha".to_string(), Coefficient { reference: slow, values: Some(values) });
    inst.boundary = boundary;
    (inst, block)
}

fn start(n: usize) -> Vec<f64> {
    (0..n).map(|i| 1.0 + (i % 7) as f64 * 0.125 + if i > n / 3 { 0.5 } else { 0.0 }).collect()
}

#[test]
fn without_the_setting_the_problem_is_unstable_and_with_it_the_block_takes_three_small_steps() {
    let (mut inst, block) = plate(Boundary::Insulated);
    let t = builtin_template("heat").unwrap();
    let plain = builtin("heat", &inst).unwrap();
    let e = check_stability(&t, &inst, true).unwrap_err();
    assert_eq!(e.code, ErrorCode::Unstable);
    inst.local_time_steps = true;
    let check = check_stability(&t, &inst, true).unwrap();
    assert_eq!((check.method, check.max_substeps), ("multirate-local-cfl", 3));
    assert!(check.evidence.iter().all(|e| e.holds));
    // 5/8 over 3 small steps: 5/24 <= 1/4
    assert_eq!((check.evidence[0].value, check.evidence[0].limit), (r(5, 24), r(1, 4)));
    let sub = substeps(&t, &inst).unwrap();
    assert!(sub[0].iter().zip(&block).all(|(&m, &b)| m == if b { 3 } else { 1 }));
    // the graph: the block is one group and costs three times as much; the rest is as without the setting
    let made = builtin("heat", &inst).unwrap();
    assert_eq!(made.substeps, sub[0]);
    assert_ne!(made.instance_sha256, plain.instance_sha256);
    let groups: Vec<Option<u64>> = made.graph.units().iter().map(|u| u.group).collect();
    let first = block.iter().position(|&b| b).unwrap();
    for (p, &b) in block.iter().enumerate() {
        assert_eq!(groups[p], if b { groups[first] } else { None });
        assert_eq!(made.graph.units()[p].compute, plain.graph.units()[p].compute * if b { 3 } else { 1 });
    }
    assert!(groups[first].is_some());
    assert_eq!(made.graph.couplings(), plain.graph.couplings());
    // a uniform, stable problem has no fast place, with or without the setting
    let mut even = ProblemInstance::new(&[6, 6], r(1, 20), r(1, 1000)).with("alpha", r(5, 16));
    even.local_time_steps = true;
    let c = check_stability(&t, &even, true).unwrap();
    assert_eq!((c.method, c.max_substeps), ("explicit_step_limit", 1));
    assert!(builtin("heat", &even).unwrap().graph.units().iter().all(|u| u.group.is_none()));
}

#[test]
fn the_split_run_equals_the_single_run_bit_for_bit_and_stays_bounded() {
    for boundary in [Boundary::Insulated, Boundary::Fixed, Boundary::Periodic] {
        let (mut inst, block) = plate(boundary);
        inst.local_time_steps = true;
        let initial = start(block.len());
        let steps = 300;
        let one = run_heat_multirate_single(&inst, &initial, steps).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let (lo, hi) = initial.iter().fold((f64::MAX, f64::MIN), |(l, h), &x| (l.min(x), h.max(x)));
        let (lo, hi) = if boundary == Boundary::Fixed { (0.0, hi) } else { (lo, hi) };
        for s in &one {
            assert!(s.iter().all(|&x| x >= lo - 1e-12 && x <= hi + 1e-12), "the single run leaves the range of its start");
        }
        if boundary != Boundary::Fixed {
            // what leaves one side of a face arrives on the other
            let (a, b): (f64, f64) = (initial.iter().sum(), one[steps as usize - 1].iter().sum());
            assert!((a - b).abs() < 1e-10 * a.abs(), "the total moved from {a} to {b}");
        }
        assert_ne!(one[steps as usize - 1], initial);
        let alone = run_heat_multirate(&inst, &initial, None, steps).unwrap();
        assert!(alone.measured.is_empty() && alone.states == one);
        // two devices from a partition plan (the plan keeps the block on one part), then strips by hand
        let map = DeviceMapInput::from_yaml(&devices(2)).unwrap();
        let part = partition_instance(&builtin_template("heat").unwrap(), &inst, &map, &Settings::default(), &PlanOptions::default())
            .unwrap_or_else(|e| panic!("{}", e.to_json()));
        let planned = part.plan.exchange_table(&part.demand).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let first = block.iter().position(|&b| b).unwrap();
        assert!(block.iter().enumerate().all(|(p, &b)| !b || planned.part[p] == planned.part[first]));
        // three strips along x with the block inside the middle one, and four parts that cut along the block's edges
        let strips = strips_table(&[5, 9], boundary == Boundary::Periodic);
        let tight = strips_table(&[5, 8, 11], boundary == Boundary::Periodic);
        for (name, table) in [("plan", &planned), ("three strips", &strips), ("four strips", &tight)] {
            let run = run_heat_multirate(&inst, &initial, Some(table), steps).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
            for (s, (a, b)) in run.states.iter().zip(&one).enumerate() {
                assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{name}: step {} differs from one device", s + 1);
            }
            assert!(run.measured.iter().any(|m| m.bytes > 0));
            assert!(run.measured.iter().all(|m| m.bytes == m.bytes_per_exchange * steps));
        }
    }
}

/// The 14 x 10 plate cut into strips along x at the given columns: every unit's value goes to the neighbouring
/// strip that reads it.
fn strips_table(cuts: &[usize], periodic: bool) -> ExchangeTable {
    let (nx, ny) = (14usize, 10usize);
    let strip = |x: usize| cuts.iter().filter(|&&c| x >= c).count();
    let part: Vec<usize> = (0..nx * ny).map(|p| strip(p % nx)).collect();
    let mut sends: std::collections::BTreeMap<(usize, usize), std::collections::BTreeSet<usize>> = Default::default();
    for p in 0..nx * ny {
        let x = p % nx;
        let mut reads = Vec::new();
        if x + 1 < nx {
            reads.push(p + 1);
        } else if periodic {
            reads.push(p + 1 - nx);
        }
        if x > 0 {
            reads.push(p - 1);
        } else if periodic {
            reads.push(p + nx - 1);
        }
        for q in reads {
            if part[q] != part[p] {
                sends.entry((part[p], part[q])).or_default().insert(p);
            }
        }
    }
    let flows = sends
        .into_iter()
        .map(|((from, to), units)| Flow { interface: 0, from, to, units: units.into_iter().collect(), period_steps: 1, phase_steps: 0 })
        .collect();
    ExchangeTable { part, parts: cuts.len() + 1, flows, interval: vec![1; nx * ny] }
}

#[test]
fn a_table_that_cuts_the_block_and_an_instance_without_the_setting_are_refused() {
    let (mut inst, block) = plate(Boundary::Insulated);
    let initial = start(block.len());
    let e = run_heat_multirate_single(&inst, &initial, 1).unwrap_err();
    assert_eq!(e.code, ErrorCode::BadInput);
    inst.local_time_steps = true;
    // left and right halves: the cut at x = 7 goes through the block (x = 5..8)
    let nx = 14usize;
    let part: Vec<usize> = (0..block.len()).map(|p| usize::from(p % nx >= 7)).collect();
    let border = |x: usize| (0..block.len()).filter(|p| p % nx == x).collect::<Vec<_>>();
    let flow = |from: usize, to: usize, units: Vec<usize>| dyne_split::exec::Flow { interface: 0, from, to, units, period_steps: 1, phase_steps: 0 };
    let table = dyne_split::exec::ExchangeTable { part, parts: 2, flows: vec![flow(0, 1, border(6)), flow(1, 0, border(7))], interval: vec![1; block.len()] };
    let e = run_heat_multirate(&inst, &initial, Some(&table), 1).unwrap_err();
    assert_eq!(e.code, ErrorCode::PlanInvalid);
}

/// No run computes a problem with fast places in whole steps: the built-in run takes the small steps by itself, and
/// every other run refuses the problem.
/// (With whole steps the values blow up, equally on one device and on several.)
#[test]
fn every_run_takes_the_small_steps_or_refuses() {
    use dyne_split::builtin_run::{run_builtin, run_builtin_from, run_builtin_plan, run_builtin_single, BuiltinState};
    use dyne_split::fixed_run::MixedDiffusion;
    use dyne_split::realtime_run::{run_builtin_realtime, RealtimeOptions};
    use dyne_split::solvers::GridSolver;
    let (mut inst, block) = plate(Boundary::Insulated);
    inst.local_time_steps = true;
    let initial = start(block.len());
    let map = DeviceMapInput::from_yaml(&devices(2)).unwrap();
    let p = partition_instance(&builtin_template("heat").unwrap(), &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap();
    // the plan says what the run for it does
    let fast: Vec<u64> = p.plan.parts.iter().map(|x| x.substeps).collect();
    assert_eq!((fast.iter().copied().max(), fast.iter().filter(|&&m| m == 3).count()), (Some(3), 1));
    assert_eq!(p.plan.guarantees.stability.method, "multirate-local-cfl");
    let table = p.plan.exchange_table(&p.demand).unwrap();
    let in_time = |_: usize, s: u64| Some(s);
    let expected = run_heat_multirate_single(&inst, &initial, 60).unwrap();
    assert!(expected[59].iter().all(|x| x.abs() < 10.0));
    assert_eq!(run_builtin_single("heat", &inst, &initial, 60).unwrap(), expected);
    assert_eq!(run_builtin("heat", &inst, &initial, None, 60).unwrap().states, expected);
    let planned = run_builtin_plan("heat", &inst, &initial, &p.plan, &p.demand, 60).unwrap();
    assert_eq!(planned.states, expected);
    assert!(planned.measured.iter().any(|m| m.bytes > 0));
    // in pieces, under different splits
    let (first, half) = run_builtin_from("heat", &inst, &BuiltinState::initial("heat", &inst, &initial), Some(&table), 25).unwrap();
    assert_eq!(first.states[..], expected[..25]);
    assert_eq!(half.step, 25);
    let (rest, end) = run_builtin_from("heat", &inst, &half, None, 35).unwrap();
    assert_eq!(rest.states[..], expected[25..]);
    assert_eq!((end.step, &end.values), (60, &expected[59]));
    let codes = [
        run_builtin_realtime("heat", &inst, &initial, &table, 5, &RealtimeOptions { tolerance: 1.0, arrival: &in_time }).unwrap_err().code,
    ];
    assert_eq!(codes, [ErrorCode::ModeUnsupported; 1]);
    // uniform coefficients, stable only in small steps
    for (kind, coefficients) in [("heat", "alpha = 0.6"), ("anisotropic_diffusion", "alpha_x = 0.6\nalpha_y = 0.6")] {
        let file = dyne_split::problem_file::parse(&format!(
            "[problem]\nkind = \"{kind}\"\ngrid = [6, 6]\nspacing = 1\ndt = 1\nsteps = 1\nlocal_time_steps = true\n[coefficients]\n{coefficients}\n"
        ))
        .unwrap();
        assert_eq!(GridSolver::new(&file).unwrap_err().code, ErrorCode::ModeUnsupported, "{kind}");
        if kind == "heat" {
            assert_eq!(MixedDiffusion::new(&file, vec![None; 36]).unwrap_err().code, ErrorCode::ModeUnsupported);
        }
    }
}

/// Two blocks that do not touch, one needing two small steps and one three: each takes its own number, the split run
/// equals the single one, and the recorded value is the largest over both. Blocks that touch take the larger one.
#[test]
fn regions_that_do_not_touch_take_small_steps_of_their_own() {
    let (nx, ny) = (16usize, 8usize);
    let made = |second: std::ops::Range<usize>| {
        let kind: Vec<u32> = (0..nx * ny).map(|p| if !(2..5).contains(&(p / nx)) { 1 } else if (2..5).contains(&(p % nx)) { 2 } else if second.contains(&(p % nx)) { 3 } else { 1 }).collect();
        // alpha dt / dx²: 1/8, 15/32 (over two steps 15/64) and 5/8 (over three 5/24); the limit is 1/4
        let values = kind.iter().map(|&k| [r(5, 16), r(75, 64), r(25, 16)][k as usize - 1]).collect();
        let mut inst = ProblemInstance::new(&[nx as u32, ny as u32], r(1, 20), r(1, 1000));
        inst.coefficients.insert("alpha".to_string(), Coefficient { reference: r(5, 16), values: Some(values) });
        inst.boundary = Boundary::Insulated;
        inst.local_time_steps = true;
        (inst, kind)
    };
    let t = builtin_template("heat").unwrap();
    let (inst, kind) = made(9..12);
    assert_eq!(substeps(&t, &inst).unwrap()[0], kind);
    let check = check_stability(&t, &inst, true).unwrap();
    assert_eq!((check.max_substeps, check.evidence[0].value), (3, r(15, 64)));
    let graph = builtin("heat", &inst).unwrap().graph;
    let group = |p: usize| graph.units()[p].group;
    assert!(group(2 * nx + 2).is_some() && group(2 * nx + 9).is_some() && group(2 * nx + 2) != group(2 * nx + 9));
    let initial = start(nx * ny);
    let one = run_heat_multirate_single(&inst, &initial, 200).unwrap();
    let (lo, hi) = initial.iter().fold((f64::MAX, f64::MIN), |(l, h), &x| (l.min(x), h.max(x)));
    assert!(one.iter().flatten().all(|&x| x >= lo - 1e-12 && x <= hi + 1e-12));
    let (a, b): (f64, f64) = (initial.iter().sum(), one[199].iter().sum());
    assert!((a - b).abs() < 1e-10 * a.abs(), "the total moved from {a} to {b}");
    let map = DeviceMapInput::from_yaml(&devices(2)).unwrap();
    let part = partition_instance(&t, &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let table = part.plan.exchange_table(&part.demand).unwrap();
    let split = run_heat_multirate(&inst, &initial, Some(&table), 200).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert!(split.states == one && split.measured.iter().any(|m| m.bytes > 0));
    // the two blocks side by side are one region
    let (inst, kind) = made(5..8);
    assert_eq!(substeps(&t, &inst).unwrap()[0], kind.iter().map(|&k| if k > 1 { 3 } else { 1 }).collect::<Vec<_>>());
}
