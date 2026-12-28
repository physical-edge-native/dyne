//! Devices of different number formats in one run (issue #561, requirement REQ-MAP-3): the diffusion step on
//! fixed-point devices stays within the worked-out bound of the floating-point run, is the same bits under any
//! split, and what has no bound is refused.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::exec::{run, run_single};
use dyne_split::fixed::Q;
use dyne_split::fixed_run::MixedDiffusion;
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::Split;

fn problem(kind: &str, grid: &str, coefficient: &str, boundary: &str, steps: u64) -> ProblemFile {
    parse(&format!("[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = 0.05\ndt = 0.001\nsteps = {steps}\n\n[coefficients]\n{coefficient}\n\n[boundary]\nkind = \"{boundary}\"\n")).unwrap()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

#[test]
fn the_converted_step_stays_within_its_bound() {
    let formats = [Q { int_bits: 15, frac_bits: 16 }, Q { int_bits: 7, frac_bits: 24 }, Q { int_bits: 3, frac_bits: 12 }];
    let mut checked = 0;
    for (grid, alpha) in [("[40]", "alpha = 1.1"), ("[16, 12]", "alpha = 0.6"), ("[8, 6, 5]", "alpha = 0.4")] {
        for boundary in ["insulated", "fixed", "periodic"] {
            let pf = problem("heat", grid, alpha, boundary, 60);
            let units = pf.graph().unwrap().graph.len();
            let p = pf.graph().unwrap().graph.to_problem();
            for format in formats {
                // every unit on a fixed-point device, and every other unit on one (a mixed set of devices)
                for mixed in [false, true] {
                    let per_unit: Vec<Option<Q>> = (0..units).map(|v| (!mixed || v % 2 == 0).then_some(format)).collect();
                    let model = MixedDiffusion::new(&pf, per_unit).unwrap();
                    let fixed = run_single(&p, &model, pf.steps).unwrap().values;
                    let floating = run_single(&p, &model.floating(), pf.steps).unwrap().values;
                    let bound = model.error_bound(pf.steps).unwrap();
                    assert!(bound.is_finite());
                    let measured = largest_difference(&fixed, &floating);
                    assert!(measured <= bound, "{grid} {boundary} q{}.{} mixed {mixed}: measured {measured:e}, bound {bound:e}", format.int_bits, format.frac_bits);
                    // the conversion is real: the two runs are not the same numbers
                    assert!(measured > 0.0, "{grid} {boundary} q{}.{}", format.int_bits, format.frac_bits);
                    // a fixed-point unit's value is a whole number of quanta
                    assert!(fixed.iter().enumerate().all(|(v, x)| mixed && v % 2 == 1 || format.to_fixed(*x).map(|r| format.to_f64(r)).ok() == Some(*x)));
                    // split over three devices the mixed run gives the same bits as on one
                    let split = Split { device: (0..units).map(|v| v * 3 / units).collect() };
                    let over_three = run(&p, &split, &model, pf.steps).unwrap().values;
                    assert!(over_three.iter().zip(&fixed).all(|(a, b)| a.to_bits() == b.to_bits()));
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 54);
    // the bound is not vacuous: for q15.16 and 60 steps in 2D it is below one part in a hundred of the values,
    // and it is at least the short form a plan records
    let pf = problem("heat", "[16, 12]", "alpha = 0.6", "insulated", 60);
    let model = MixedDiffusion::new(&pf, vec![Some(formats[0]); 16 * 12]).unwrap();
    let bound = model.error_bound(60).unwrap();
    assert!(bound < 0.01, "{bound}");
    assert_eq!(model.recorded_bound(60), 60.0 * 5.0 / 131072.0);
    assert!(bound >= model.recorded_bound(60));
    assert!(model.error_bound(120).unwrap() > bound);
}

#[test]
fn what_has_no_bound_is_refused() {
    let q = Some(Q { int_bits: 15, frac_bits: 16 });
    // the wave equation's errors are not damped: no fixed-point run without a bound
    let wave = problem("wave", "[20]", "c = 9", "insulated", 10);
    assert_eq!(MixedDiffusion::new(&wave, vec![q; 20]).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    let heat = problem("heat", "[20]", "alpha = 1.0", "insulated", 8);
    // a format wider than the values are exchanged with
    let wide = Some(Q { int_bits: 20, frac_bits: 40 });
    assert_eq!(MixedDiffusion::new(&heat, vec![wide; 20]).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    // an initial value outside the format, and a wrong number of formats
    let tiny = Some(Q { int_bits: 0, frac_bits: 8 });
    assert_eq!(MixedDiffusion::new(&heat, vec![tiny; 20]).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    assert_eq!(MixedDiffusion::new(&heat, vec![q; 19]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    // with no fixed-point unit there is nothing to bound
    assert_eq!(MixedDiffusion::new(&heat, vec![None; 20]).unwrap().error_bound(1000).unwrap(), 0.0);
}

/// The split run with one flux per cut face: the bits of the model on one device, for splits with corners and parts
/// of different formats. With every part in fixed point the total does not change by a single unit, whatever the
/// formats; a face between two formats has its flux in the coarser one.
#[test]
fn the_owners_flux_is_applied_on_both_sides_and_nothing_is_lost() {
    use dyne_split::builtin_run::run_heat_fixed;
    use dyne_split::exec::ExchangeTable;
    use dyne_split::fixed_run::face_format;
    let (a, b, c) = (Q { int_bits: 15, frac_bits: 16 }, Q { int_bits: 3, frac_bits: 24 }, Q { int_bits: 7, frac_bits: 9 });
    assert_eq!(face_format(Some(a), Some(b)), Some(Q { int_bits: 15, frac_bits: 16 }));
    assert_eq!((face_format(None, Some(b)), face_format(None, None)), (Some(b), None));
    for (grid, dims, alpha) in [("[40]", [40usize, 1], "alpha = 1.1"), ("[16, 12]", [16, 12], "alpha = 0.6")] {
        for boundary in ["insulated", "periodic", "fixed"] {
            let pf = problem("heat", grid, alpha, boundary, 60);
            let p = pf.graph().unwrap().graph.to_problem();
            let units = dims[0] * dims[1];
            // a staircase: cuts with corners
            let device: Vec<usize> = (0..units).map(|v| ((v % dims[0] + v / dims[0]) * 3 / (dims[0] + dims[1])).min(2)).collect();
            for formats in [[Some(a), Some(b), Some(c)], [Some(a); 3], [Some(a), None, Some(c)], [None; 3]] {
                let model = MixedDiffusion::new(&pf, device.iter().map(|&d| formats[d]).collect()).unwrap();
                let table = ExchangeTable::from_split(&p, &Split { device: device.clone() }).unwrap();
                let start = pf.initial_state().unwrap();
                let split = run_heat_fixed(&model, &pf.instance, &start, &table, pf.steps).unwrap();
                let one = run_single(&p, &model, pf.steps).unwrap().values;
                assert!(split.states.last().unwrap().iter().zip(&one).all(|(x, y)| x.to_bits() == y.to_bits()), "{grid} {boundary} {formats:?}");
                // every flux is the same number on both sides
                assert!(!split.flux.is_empty() && split.flux.iter().all(|f| f.owner_bits == f.receiver_bits));
                if formats == [None; 3] {
                    let built_in = dyne_split::builtin_run::run_builtin_single("heat", &pf.instance, &start, pf.steps).unwrap();
                    assert_eq!(&one, built_in.last().unwrap(), "without fixed point it is the built-in step");
                }
                if formats.iter().all(Option::is_some) && boundary != "fixed" {
                    // in units of the finest format, whole numbers
                    let total = |x: &[f64]| x.iter().map(|&x| (x * (1u64 << 24) as f64) as i128).sum::<i128>();
                    let first = total(&split.states[0]);
                    assert!(first != 0 && split.states.iter().all(|s| total(s) == first), "{grid} {boundary} {formats:?}");
                }
            }
        }
    }
}

/// Heat from given initial values, split over `formats.len()` devices as `device` says.
fn from_values(grid: &str, spacing_dt: (&str, &str), alpha: &str, boundary: &str, steps: u64, values: &[f64], device: &[usize], formats: &[Option<Q>]) -> (ProblemFile, MixedDiffusion, dyne_split::exec::ExchangeTable) {
    let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    let text = format!(
        "[problem]\nkind = \"heat\"\ngrid = {grid}\nspacing = {}\ndt = {}\nsteps = {steps}\n[coefficients]\nalpha = {alpha}\n[boundary]\nkind = \"{boundary}\"\n[initial]\nfile = \"x.f64\"\nsha256 = \"{}\"\n",
        spacing_dt.0,
        spacing_dt.1,
        dyne_split::sha256::sha256_hex(&bytes)
    );
    let mut file = parse(&text).unwrap();
    file.apply_initial(&bytes).unwrap();
    let model = MixedDiffusion::new(&file, device.iter().map(|&d| formats[d]).collect()).unwrap();
    let table = dyne_split::exec::ExchangeTable::from_split(&file.graph().unwrap().graph.to_problem(), &Split { device: device.to_vec() }).unwrap();
    (file, model, table)
}

/// A stable coefficient just below 1/6 has its nearest q7.8 number above it (43/256): computed with that, a
/// checkerboard grows. The step takes the largest number that is stable, and the values stay within the first ones.
#[test]
fn a_coefficient_near_the_stability_limit_is_not_rounded_over_it() {
    let start: Vec<f64> = (0..64).map(|v| if (v % 4 + v / 4 % 4 + v / 16) % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let device: Vec<usize> = (0..64).map(|v| v / 32).collect();
    let q = Some(Q { int_bits: 7, frac_bits: 8 });
    let (file, model, table) = from_values("[4, 4, 4]", ("0.1", "0.0025"), "0.6664", "periodic", 250, &start, &device, &[q, q]);
    let run = dyne_split::builtin_run::run_heat_fixed(&model, &file.instance, &start, &table, 250).unwrap();
    assert!(run.states.iter().flatten().all(|x| x.abs() <= 1.0));
    let floating = run_single(&file.graph().unwrap().graph.to_problem(), &model.floating(), 250).unwrap().values;
    assert!(largest_difference(run.states.last().unwrap(), &floating) <= model.error_bound(250).unwrap());
}

/// Two large fluxes that cancel in a unit of a fine format: added as `f64` they lose its last bits. The sum is one of
/// whole numbers, and the total stays what it was.
#[test]
fn large_fluxes_that_cancel_lose_nothing() {
    let big = (1u64 << 30) as f64;
    let start = [0.0, 1.1, big, 0.0, -big, 0.0];
    let (fine, coarse) = (Some(Q { int_bits: 8, frac_bits: 44 }), Some(Q { int_bits: 40, frac_bits: 12 }));
    // units 1 and 5, between the two large values, are on the fine device; 3 has only one of them beside it
    let device = [0, 0, 1, 1, 2, 0];
    let (file, model, table) = from_values("[3, 2]", ("0.1", "0.0025"), "0.4", "insulated", 1, &start, &device, &[fine, coarse, coarse]);
    let run = dyne_split::builtin_run::run_heat_fixed(&model, &file.instance, &start, &table, 1).unwrap();
    let total = |x: &[f64]| x.iter().map(|x| (x * (1u64 << 44) as f64) as i128).sum::<i128>();
    let first: Vec<f64> = (0..6).map(|v| dyne_split::exec::VertexModel::init(&model, v)).collect();
    assert_eq!(total(&run.states[0]), total(&first));
}

/// A value that leaves a format ends the run with an error that says so, in every kind of run; nothing panics.
#[test]
fn a_value_that_leaves_its_format_is_an_error() {
    let q = |i, f| Some(Q { int_bits: i, frac_bits: f });
    let hot: Vec<f64> = (0..12).map(|v| if v < 6 { 100.0 } else { 0.0 }).collect();
    let device: Vec<usize> = (0..12).map(|v| v / 6).collect();
    let full = [7.99975586; 12];
    // beside f64, beside a wider format, and four fluxes that round up to the format's limit
    for (start, alpha, formats) in [(&hot[..], "1.0", [None, q(3, 12)]), (&hot[..], "1.0", [q(15, 16), q(3, 12)]), (&[&full[..6], &[-7.99975586; 6][..]].concat()[..], "1.0", [q(3, 12), q(3, 12)])] {
        let (file, model, table) = from_values("[12]", ("0.1", "0.0025"), alpha, "insulated", 40, start, &device, &formats);
        let arrival = |_: usize, s: u64| Some(s);
        let options = dyne_split::realtime_run::RealtimeOptions { tolerance: 1.0, arrival: &arrival };
        let exact = dyne_split::builtin_run::run_heat_fixed(&model, &file.instance, start, &table, 40).map(|r| r.states);
        let late = dyne_split::realtime_run::run_heat_realtime_fixed(&model, &file.instance, start, &table, 40, &options).map(|r| r.states);
        for run in [exact, late] {
            match run {
                Err(e) => assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains("left a fixed-point format"), "{}", e.to_json()),
                // (values that start inside a format stay inside it when all are in it)
                Ok(states) => assert!(formats == [q(3, 12), q(3, 12)] && states.iter().flatten().all(|x| x.abs() < 8.0)),
            }
        }
    }
}

/// The bound a plan records as worked out is one: the measured difference is within it where it is above the short
/// form. And a problem with a tiny largest value has one too.
#[test]
fn a_plans_worked_out_bound_holds() {
    use dyne_split::commands::{partition, Input, PartitionSettings};
    let map = dyne_split::device_map::DeviceMapInput::from_yaml("networks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu, numeric: q9.8, flops: 1000}\n  - {id: b, class: cpu, numeric: q9.8, flops: 1000}\n").unwrap();
    let start: Vec<f64> = (0..16).map(|v| if v < 8 { 300.0 } else { 20.0 }).collect();
    let q = Some(Q { int_bits: 9, frac_bits: 8 });
    let (file, model, table) = from_values("[16]", ("0.1", "0.0025"), "0.7", "insulated", 20, &start, &(0..16).map(|v| v / 8).collect::<Vec<_>>(), &[q, q]);
    let made = partition(&Input::Problem { file: file.clone(), text: String::new() }, &map, &PartitionSettings::default()).unwrap();
    let recorded = made.plan.guarantees.fixed_point.unwrap();
    let run = dyne_split::builtin_run::run_heat_fixed(&model, &file.instance, &start, &table, 20).unwrap();
    let one = run_single(&file.graph().unwrap().graph.to_problem(), &model.floating(), 20).unwrap().values;
    let measured = largest_difference(run.states.last().unwrap(), &one);
    let bound = recorded.bound_worked_out.unwrap().to_f64();
    assert!(measured > recorded.bound.to_f64() && measured <= bound && bound >= model.error_bound(20).unwrap(), "{measured} {bound}");
    let tiny: Vec<f64> = start.iter().map(|x| x * 1e-25 / 900.0).collect();
    let (file, ..) = from_values("[16]", ("0.1", "0.0025"), "0.7", "insulated", 20, &tiny, &[0; 16], &[q]);
    let made = partition(&Input::Problem { file, text: String::new() }, &map, &PartitionSettings::default()).unwrap();
    let recorded = made.plan.guarantees.fixed_point.unwrap();
    let largest = tiny.iter().fold(0.0f64, |m, x| m.max(*x));
    assert!(recorded.magnitude.to_f64() >= largest && recorded.magnitude.to_f64() < 1.01 * largest && recorded.bound_worked_out.is_some());
}
