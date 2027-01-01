//! The built-in solvers run from a partition plan's exchange table: the single device's bits at every step, and
//! one shared flux per cut face (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::builtin_run::{run_builtin, run_builtin_single, BuiltinRun};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::builtin_template;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{Boundary, ProblemInstance};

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

fn split(kind: &str, inst: &ProblemInstance, n: usize) -> Partitioned {
    let map = DeviceMapInput::from_yaml(&devices(n)).unwrap();
    partition_instance(&builtin_template(kind).unwrap(), inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

/// A ramp with a step in it: no symmetry that could hide a wrong neighbour.
fn start(n: usize) -> Vec<f64> {
    (0..n).map(|i| 1.0 + (i % 7) as f64 * 0.125 + if i > n / 3 { 0.5 } else { 0.0 }).collect()
}

/// Runs `kind` split over `n` devices and on one device, checks every step bit for bit, and returns the split run.
fn both(kind: &str, inst: &ProblemInstance, n: usize, steps: u64) -> (Partitioned, BuiltinRun) {
    let part = split(kind, inst, n);
    let units = part.demand.units.len();
    let initial = start(units);
    let table = part.plan.exchange_table(&part.demand).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(table.parts, n);
    let run = run_builtin(kind, inst, &initial, Some(&table), steps).unwrap_or_else(|e| panic!("{kind}: {}", e.to_json()));
    // the reference: a plain loop over the grid, no exchange code
    let one = run_builtin_single(kind, inst, &initial, steps).unwrap();
    assert_eq!((run.states.len(), one.len()), (steps as usize, steps as usize));
    for (s, (a, b)) in run.states.iter().zip(&one).enumerate() {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{kind}: step {} differs from one device", s + 1);
    }
    // one part through the run's own code is the same again, and sends nothing
    let alone = run_builtin(kind, inst, &initial, None, steps).unwrap();
    assert!(alone.flux.is_empty() && alone.measured.is_empty() && alone.states == one);
    assert_ne!(run.states[steps as usize - 1][..units.min(run.states[0].len())], initial[..]);
    (part, run)
}

fn heat(grid: &[u32]) -> ProblemInstance {
    // r = alpha dt / dx² = 1/8: stable in 1 to 3 dimensions
    ProblemInstance::new(grid, r(1, 20), r(1, 1000)).with("alpha", r(5, 16))
}

#[test]
fn heat_shares_one_flux_per_cut_face_and_keeps_the_total() {
    for (grid, n) in [(vec![40u32], 2usize), (vec![40], 3), (vec![16, 12], 4), (vec![6, 5, 4], 2)] {
        let inst = heat(&grid);
        let steps = 60;
        let (part, run) = both("heat", &inst, n, steps);
        let interfaces = part.plan.interfaces.len();
        assert!(interfaces > 0);
        // every interface has a shared flux at every step, and what the owner sent is what the other applied
        for i in 0..interfaces {
            for s in 0..steps {
                assert!(run.flux.iter().any(|f| f.interface == i && f.step == s), "interface {i}, step {s}");
            }
        }
        for f in &run.flux {
            assert_eq!(f.owner_bits, f.receiver_bits);
            let (a, b) = (part.matching.part[f.lo as usize], part.matching.part[f.hi as usize]);
            assert_eq!(f.owner, a.min(b));
            assert_ne!(a, b);
        }
        // insulated edges: the total changes only by rounding
        let total0: f64 = start(part.demand.units.len()).iter().sum();
        for state in &run.states {
            let total: f64 = state.iter().sum();
            assert!(((total - total0) / total0).abs() < 1e-12, "total {total0} became {total}");
        }
        // what was sent is what the plan says, each way, every step
        let table = part.plan.exchange_table(&part.demand).unwrap();
        for (m, f) in run.measured.iter().zip(&table.flows) {
            let i = &part.plan.interfaces[f.interface];
            let planned = if f.from == i.a { i.exchange.bytes_a_to_b } else { i.exchange.bytes_b_to_a };
            assert_eq!((m.exchanges, m.bytes_per_exchange), (steps, planned), "{grid:?} over {n}: {} -> {}", f.from, f.to);
        }
    }
}

#[test]
fn every_boundary_and_the_leapfrog_solvers_are_bit_exact() {
    for boundary in [Boundary::Insulated, Boundary::Fixed, Boundary::Periodic] {
        let mut inst = heat(&[12, 10]);
        inst.boundary = boundary;
        both("heat", &inst, 4, 40);
        // (c dt / dx)² = 1/25
        let mut wave = ProblemInstance::new(&[12, 10], r(1, 20), r(1, 1000)).with("c", r(10, 1));
        wave.boundary = boundary;
        let (_, run) = both("wave", &wave, 4, 40);
        assert!(run.flux.iter().all(|f| f.owner_bits == f.receiver_bits) && !run.flux.is_empty());
    }
    both("wave", &ProblemInstance::new(&[48], r(1, 20), r(1, 1000)).with("c", r(10, 1)), 2, 100);
    both("vibration", &ProblemInstance::new(&[10, 8], r(1, 20), r(1, 1000)).with("k", r(40000, 1)).with("m", r(1, 1)), 2, 40);
}

#[test]
fn the_airflow_is_bit_exact_and_keeps_its_mass() {
    let inst = ProblemInstance::new(&[8, 8, 6], r(1, 1), r(1, 1)).with("tau", r(3, 5));
    let (part, run) = both("lbm", &inst, 4, 25);
    assert!(part.plan.global.is_none());
    assert_eq!(run.states[0].len(), 8 * 8 * 6 * 19);
    assert!(run.flux.is_empty());
    assert!(run.measured.iter().all(|m| m.exchanges == 25 && m.bytes_per_exchange == m.values_per_exchange * 8));
    // a closed box: the mass stays
    let mass0: f64 = start(8 * 8 * 6).iter().sum();
    let mass: f64 = run.states[24].iter().sum();
    assert!(((mass - mass0) / mass0).abs() < 1e-12);
    // a wall inside, and a periodic box
    let mut walled = inst.clone();
    walled.solid = Some((0..8 * 8 * 6).map(|p| p % 8 == 4 && (p / 8) % 8 != 3).collect());
    both("lbm", &walled, 2, 15);
    let mut periodic = inst.clone();
    periodic.boundary = Boundary::Periodic;
    both("lbm", &periodic, 2, 15);
}

#[test]
fn what_cannot_be_run_says_so() {
    let inst = heat(&[8, 8]);
    let code = |e: dyne_split::error::SplitError| e.code.as_str().to_string();
    assert_eq!(code(run_builtin("poisson", &inst, &[0.0; 64], None, 1).unwrap_err()), "E_MODE_UNSUPPORTED");
    assert_eq!(code(run_builtin("heat", &inst, &[0.0; 63], None, 1).unwrap_err()), "E_BAD_INPUT");
    let line = ProblemInstance::new(&[64], r(1, 1), r(1, 1)).with("tau", r(3, 5));
    assert_eq!(code(run_builtin("lbm", &line, &[1.0; 64], None, 1).unwrap_err()), "E_MODE_UNSUPPORTED");
    // an unstable problem is not run: r = 2/5 in 2D
    let hot = ProblemInstance::new(&[8, 8], r(1, 20), r(1, 1000)).with("alpha", r(1, 1));
    assert_eq!(code(run_builtin("heat", &hot, &[0.0; 64], None, 1).unwrap_err()), "E_UNSTABLE");
    assert_eq!(code(dyne_split::builtin_run::run_builtin_single("heat", &hot, &[0.0; 64], 1).unwrap_err()), "E_UNSTABLE");
    // a plan counted in another form than the run exchanges in
    let part = split("heat", &inst, 2);
    assert!(part.plan.interfaces.iter().all(|i| i.exchange.form == dyne_split::plan::Form::Flux), "the built-in heat template says flux");
    dyne_split::builtin_run::run_builtin_plan("heat", &inst, &start(64), &part.plan, &part.demand, 2).unwrap();
    let mut as_values = part.plan.clone();
    for i in as_values.interfaces.iter_mut() {
        i.exchange.form = dyne_split::plan::Form::Values;
    }
    assert_eq!(code(dyne_split::builtin_run::run_builtin_plan("heat", &inst, &start(64), &as_values, &part.demand, 2).unwrap_err()), "E_PLAN_INVALID");
    let boxed = ProblemInstance::new(&[6, 6, 4], r(1, 1), r(1, 1)).with("tau", r(3, 5));
    let air = split("lbm", &boxed, 2);
    dyne_split::builtin_run::run_builtin_plan("lbm", &boxed, &vec![1.0; 144], &air.plan, &air.demand, 2).unwrap();
    assert_eq!(code(dyne_split::builtin_run::check_form("heat", &air.plan).unwrap_err()), "E_PLAN_INVALID");
    // a table that does not deliver what a part needs
    let part = split("heat", &inst, 2);
    let mut table = part.plan.exchange_table(&part.demand).unwrap();
    table.flows.retain(|f| f.from < f.to);
    assert_eq!(code(run_builtin("heat", &inst, &start(64), Some(&table), 1).unwrap_err()), "E_PLAN_INVALID");
}

#[test]
fn a_run_continued_from_a_state_gives_the_uninterrupted_runs_bits() {
    use dyne_split::builtin_run::{run_builtin_from, BuiltinState};
    let cases: Vec<(&str, ProblemInstance, usize)> = vec![
        ("heat", heat(&[12, 10]), 120),
        ("wave", ProblemInstance::new(&[12, 10], r(1, 20), r(1, 1000)).with("c", r(10, 1)), 120),
        ("vibration", ProblemInstance::new(&[12, 10], r(1, 20), r(1, 1000)).with("k", r(40000, 1)).with("m", r(1, 1)), 120),
        ("lbm", ProblemInstance::new(&[6, 6, 4], r(1, 1), r(1, 1)).with("tau", r(3, 5)), 144),
    ];
    for (kind, inst, units) in cases {
        let initial = start(units);
        let four = split(kind, &inst, 4);
        let two = split(kind, &inst, 2);
        let t4 = four.plan.exchange_table(&four.demand).unwrap();
        let t2 = two.plan.exchange_table(&two.demand).unwrap();
        let whole = run_builtin(kind, &inst, &initial, Some(&t4), 30).unwrap();
        // 1 step, 10 steps, 0 steps, then the rest under another split, then on one device
        let mut state = BuiltinState::initial(kind, &inst, &initial);
        let mut states = Vec::new();
        let mut flux_steps = Vec::new();
        for (table, steps) in [(Some(&t4), 1u64), (Some(&t4), 10), (Some(&t4), 0), (Some(&t2), 12), (None, 7)] {
            let (run, next) = run_builtin_from(kind, &inst, &state, table, steps).unwrap();
            assert_eq!(next.step, state.step + steps);
            flux_steps.extend(run.flux.iter().map(|f| f.step));
            states.extend(run.states);
            state = next;
        }
        assert_eq!(states.len(), 30);
        for (s, (a, b)) in states.iter().zip(&whole.states).enumerate() {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{kind}: step {} differs after continuing", s + 1);
        }
        assert_eq!(state.values, whole.states[29]);
        if kind != "lbm" {
            // the flux records carry the run's step numbers on
            assert_eq!((flux_steps.iter().min(), flux_steps.iter().max()), (Some(&0), Some(&22)));
        }
    }
}

/// Heat with a coefficient per place: a face takes the harmonic mean of its two places, the split run still
/// equals one device at every step, and the total is kept.
#[test]
fn heat_with_a_coefficient_per_place() {
    use dyne_split::template::Coefficient;
    for (grid, n) in [(vec![40u32], 2usize), (vec![16, 12], 4)] {
        let mut inst = heat(&grid);
        let points: usize = grid.iter().map(|&g| g as usize).product();
        // 5/16 on the left half, a fifth of it on the right, a place of zero in between rows
        let values = (0..points).map(|p| if p % grid[0] as usize >= grid[0] as usize / 2 { r(1, 16) } else if p % 11 == 5 { r(0, 1) } else { r(5, 16) }).collect();
        inst.coefficients.insert("alpha".to_string(), Coefficient { reference: r(5, 16), values: Some(values) });
        let steps = 60;
        let (_, run) = both("heat", &inst, n, steps);
        let initial = start(points);
        let (a, b): (f64, f64) = (initial.iter().sum(), run.states[steps as usize - 1].iter().sum());
        assert!((a - b).abs() < 1e-10 * a.abs(), "the total moved from {a} to {b}");
        // it is another run than the uniform one
        let uniform = run_builtin_single("heat", &heat(&grid), &initial, steps).unwrap();
        assert_ne!(uniform[steps as usize - 1], run.states[steps as usize - 1]);
        // every shared flux was applied as computed
        assert!(run.flux.iter().all(|f| f.owner_bits == f.receiver_bits));
    }
    // the first step of one unit by hand: 1D, unit 19 (5/16) next to unit 20 (1/16), face mean 5/48
    let mut inst = heat(&[40]);
    let values = (0..40).map(|p| if p >= 20 { r(1, 16) } else { r(5, 16) }).collect();
    inst.coefficients.insert("alpha".to_string(), Coefficient { reference: r(5, 16), values: Some(values) });
    let initial = start(40);
    let one = run_builtin_single("heat", &inst, &initial, 1).unwrap();
    // dt / dx² = 0.4
    let (k_in, k_face) = (r(5, 16).checked_mul(r(2, 5)).unwrap().to_f64(), r(5, 48).checked_mul(r(2, 5)).unwrap().to_f64());
    let expect = initial[19] + (-(k_in * (initial[19] - initial[18])) + k_face * (initial[20] - initial[19]));
    assert_eq!(one[0][19].to_bits(), expect.to_bits());
    // wave still refuses a speed per place
    let mut wave = ProblemInstance::new(&[16], r(1, 20), r(1, 1000));
    wave.coefficients.insert("c".to_string(), Coefficient { reference: r(2, 1), values: Some(vec![r(2, 1); 16]) });
    assert!(run_builtin_single("wave", &wave, &start(16), 1).is_err());
}
