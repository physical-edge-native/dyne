//! The global component on the Poisson equation (issue #561, REQ-SP-4 and REQ-GL-1): a field that reaches
//! everywhere, split over parts, is solved with a summary from every part and a coarse correction back.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::global::{GlobalRun, solve_plan, solve_single, solve_two_level_single};
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{equations, ProblemInstance};

fn devices(n: usize) -> String {
    let ids: Vec<String> = (0..n).map(|i| format!("pc-{i}")).collect();
    let mut y = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in ids {
        y.push_str(&format!("  - id: {id}\n    class: cpu\n    flops: 20000\n"));
    }
    y
}

fn poisson(grid: &[u32], n: usize) -> Partitioned {
    let inst = ProblemInstance::new(grid, Rational::new(1, 20).unwrap(), Rational::new(1, 100).unwrap());
    let map = DeviceMapInput::from_yaml(&devices(n)).unwrap();
    partition_instance(&equations::poisson(), &inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

/// A source in one corner region and a sink in the opposite one, plus a uniform load.
fn rhs(n: usize) -> Vec<f64> {
    (0..n).map(|i| 1e-3 + if i % 7 == 0 { 2e-3 } else { 0.0 } - if i % 11 == 0 { 1e-3 } else { 0.0 }).collect()
}

#[test]
fn the_split_poisson_solve_uses_the_global_component_and_reaches_the_single_device_solution() {
    let p = poisson(&[12, 12], 4);
    let g = p.plan.global.as_ref().expect("the plan places a global component");
    assert_eq!((g.summary_dimension, g.summary_per_part, g.correction_per_part), (4, 2, 4));
    assert_eq!(p.plan.guarantees.equivalence, "bit_exact");
    assert_eq!(p.plan.guarantees.equivalence_reference.as_deref(), Some("two_level_single_device"));
    let c = rhs(p.demand.units.len());
    let (reference, sweeps, ok) = solve_single(&p.demand, &c, 1e-6, 100_000);
    assert!(ok);

    // without the correction the split iteration is the single-device Jacobi iteration, bit for bit
    let plain = solve_plan(&p.demand, &p.plan, &c, false).unwrap();
    assert!(plain.converged);
    assert_eq!((plain.sweeps, plain.iterations), (sweeps, sweeps + 1));
    assert!(plain.values.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!((plain.summaries, plain.corrections), (0, 0));

    // with it: the same solution within the tolerance, in fewer iterations
    let two = solve_plan(&p.demand, &p.plan, &c, true).unwrap();
    assert!(two.converged);
    assert!(two.iterations < plain.iterations, "{} sweeps with the global component, {} without", two.iterations, plain.iterations);
    let scale = reference.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let worst = two.values.iter().zip(&reference).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(worst <= 1e-3 * scale, "largest difference {worst} against values up to {scale}");

    // a sweep comes first, then the correction: the first two residuals are the plain iteration's, at the start and
    // after one sweep
    let bits = |r: &GlobalRun, k: usize| r.residual_history[k].to_bits();
    assert_eq!((bits(&two, 0), bits(&two, 1)), (bits(&plain, 0), bits(&plain, 1)));
    assert_ne!(bits(&two, 2), bits(&plain, 2));

    // what was exchanged is what the plan says: every interface once per residual check, both ways, the halo of
    // the plan; every part one summary of two numbers per check and the coarse correction after every sweep but the
    // last, which ends the iteration
    let checks = two.iterations;
    assert_eq!(two.sweeps + 1, checks);
    let table = p.plan.exchange_table(&p.demand).unwrap();
    assert_eq!(two.measured.len(), table.flows.len());
    for (m, f) in two.measured.iter().zip(&table.flows) {
        let i = &p.plan.interfaces[f.interface];
        let bytes = if f.from == i.a { i.exchange.bytes_a_to_b } else { i.exchange.bytes_b_to_a };
        assert_eq!((m.exchanges, m.bytes_per_exchange), (checks, bytes));
    }
    // the plan's figures are those of one iteration, and it says so with the most a step can send
    let rate = dyne_split::traffic::step_rate(&p.demand);
    let per_second = |bytes: u64| rate.checked_mul(Rational::from_int(bytes)).unwrap();
    let sent: u64 = two.measured.iter().map(|m| m.bytes).sum();
    assert_eq!(per_second(sent), p.plan.traffic.total.interface.checked_mul(Rational::from_int(checks)).unwrap());
    let stated = &p.plan.decisions.iter().find(|d| d.rule == "REQ-TRAF-1").expect("the basis").evidence;
    let value = |k: &str| stated.iter().find(|(x, _)| x == k).unwrap().1.clone();
    assert_eq!(value("basis"), "one_iteration_per_step");
    let most = |k: &str| Rational::parse(&value(k)).unwrap();
    assert!(per_second(sent) <= most("interface_bytes_per_second_at_most"));
    let remote = |all: u64| all / 4 * g.links.iter().filter(|l| l.len() > 1).count() as u64;
    assert!(per_second(remote(two.summary_bytes + two.correction_bytes)) <= most("summary_bytes_per_second_at_most"));
    // a part's summary and correction of one iteration
    assert_eq!(g.bytes_per_part, two.summary_bytes / two.summaries + two.correction_bytes / two.corrections);
    assert_eq!(two.summaries, checks * 4);
    assert_eq!(two.summary_bytes, checks * 4 * g.summary_per_part * 8);
    assert_eq!(two.corrections, (two.sweeps - 1) * 4);
    assert_eq!(two.correction_bytes, (two.sweeps - 1) * 4 * g.correction_per_part * 8);

    // the same two-level iteration on one device: the split run equals it bit for bit, iteration for iteration
    let (one, rounds, ok) = solve_two_level_single(&p.demand, &p.plan, &c).unwrap();
    assert!(ok);
    assert_eq!(rounds, two.iterations);
    assert!(two.values.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()));

    // the same plan gives the same bits again
    assert_eq!(solve_plan(&p.demand, &p.plan, &c, true).unwrap(), two);
}

#[test]
fn one_part_needs_no_global_component_and_a_forbidden_one_stops_the_split() {
    let one = poisson(&[8, 8], 1);
    assert!(one.plan.global.is_none());
    assert_eq!(one.plan.guarantees.equivalence, "bit_exact");
    let inst = ProblemInstance::new(&[8, 8], Rational::new(1, 20).unwrap(), Rational::new(1, 100).unwrap());
    let map = DeviceMapInput::from_yaml(&devices(2)).unwrap();
    let no = PlanOptions { allow_global: false, ..PlanOptions::default() };
    let e = partition_instance(&equations::poisson(), &inst, &map, &Settings::default(), &no).unwrap_err();
    assert_eq!(e.code.as_str(), "E_GLOBAL_WITHOUT_COARSE");
}

/// The iterations needed as parts are added (not a requirement yet; printed for the record with `--nocapture`).
#[test]
fn iterations_for_two_four_and_eight_parts() {
    for n in [2usize, 4, 8] {
        let p = poisson(&[16, 16], n);
        let c = rhs(p.demand.units.len());
        let plain = solve_plan(&p.demand, &p.plan, &c, false).unwrap();
        let two = solve_plan(&p.demand, &p.plan, &c, true).unwrap();
        assert!(plain.converged && two.converged);
        assert!(two.iterations <= plain.iterations);
        println!("{n} parts: {} iterations with the global component, {} without", two.iterations, plain.iterations);
    }
}

/// The component needs room on its device next to the part there: with four parts its matrix, right-hand side and
/// summaries are 28 numbers, 224 bytes. A device whose part leaves less does not get it, and with no device left the
/// split stops and says how much is missing.
#[test]
fn the_global_component_needs_room_next_to_the_part_of_its_device() {
    let inst = ProblemInstance::new(&[8, 8], Rational::new(1, 20).unwrap(), Rational::new(1, 100).unwrap());
    let split = |memory: [u64; 4]| {
        let mut y = "version: 1\nnetworks:\n  - {id: n, kind: wired, latency_s: 0.001, devices: [d0, d1, d2, d3]}\ndevices:\n".to_string();
        for (i, m) in memory.iter().enumerate() {
            y += &format!("  - {{id: d{i}, class: cpu, flops: 1000000, memory_bytes: {m}}}\n");
        }
        let settings = Settings { parts: dyne_split::matching::Parts::All, memory_share: (1, 1), ..Settings::default() };
        partition_instance(&equations::poisson(), &inst, &DeviceMapInput::from_yaml(&y).unwrap(), &settings, &PlanOptions::default())
    };
    let plenty = split([1_000_000; 4]).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(plenty.plan.global.as_ref().unwrap().device, "d0");
    let part = |device: &str| plenty.plan.parts.iter().find(|p| p.device == device).unwrap().memory_bytes;
    // exactly enough on the first device, then one byte less
    let tight = |first: u64| split([first, 1_000_000, 1_000_000, 1_000_000]).unwrap_or_else(|e| panic!("{}", e.to_json())).plan;
    assert_eq!(tight(part("d0") + 224).global.unwrap().device, "d0");
    let moved = tight(part("d0") + 223);
    assert_eq!(moved.global.unwrap().device, "d1");
    // the parts stay where they are (their descriptions name the component's device)
    let places = |p: &[dyne_split::plan::PlanPart]| p.iter().map(|x| (x.device.clone(), x.units.clone(), x.memory_bytes)).collect::<Vec<_>>();
    assert_eq!(places(&moved.parts), places(&plenty.plan.parts));
    // no device has the room
    let most = plenty.plan.parts.iter().map(|p| p.memory_bytes).max().unwrap();
    let e = split([most + 100; 4]).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_MEMORY", "{}", e.to_json());
}
