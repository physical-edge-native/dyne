//! What crosses an interface matters: heat and wave from a start without any symmetry, against loops written here
//! (issue #612).
//!
//! A field that is symmetric about a cut has the same value on both sides of it, so its flux across the cut is
//! zero, and a run that exchanged nothing would still give the right bits. The starts here have no symmetry, and
//! every comparison is made twice: with the equation as it is, which has to agree to the bit, and with the
//! interfaces closed by walls, which has to disagree. Nothing of the library's arithmetic is used by the loops here.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::builtin_run::{run_builtin, BuiltinRun};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::builtin_template;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::template::{Boundary, ProblemInstance};

const STEPS: usize = 120;

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

/// `n` equal computers on one wired network.
fn split(kind: &str, inst: &ProblemInstance, n: usize) -> Partitioned {
    let ids: Vec<String> = (0..n).map(|i| format!("box-{i}")).collect();
    let mut map = format!("version: 1\nnetworks:\n  - id: cable\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in &ids {
        map.push_str(&format!("  - id: {id}\n    class: cpu\n"));
    }
    let map = DeviceMapInput::from_yaml(&map).unwrap();
    partition_instance(&builtin_template(kind).unwrap(), inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

/// Values between 1 and 2 in no order: no two neighbours are equal, and no cut is an axis of symmetry.
fn uneven(n: usize) -> Vec<f64> {
    let mut x = 12_345u64;
    (0..n)
        .map(|_| {
            x = (x * 1_103_515_245 + 12_345) % (1 << 31);
            1.0 + x as f64 / (1u64 << 31) as f64
        })
        .collect()
}

/// The equation stepped by a plain loop over an `nx` by `ny` grid, in the order the library documents: for each
/// axis the lower face, then the upper. `wave` keeps the step before (at rest at first). `open(v, w)` says whether
/// anything passes between the neighbours `v` and `w`.
fn by_hand(wave: bool, k: f64, (nx, ny): (usize, usize), fixed: bool, start: &[f64], open: impl Fn(usize, usize) -> bool) -> Vec<Vec<f64>> {
    let (mut before, mut now) = (start.to_vec(), start.to_vec());
    let mut states = Vec::new();
    for step in 0..STEPS {
        let k = if wave && step == 0 { 0.5 * k } else { k };
        let mut next = vec![0.0; now.len()];
        for y in 0..ny {
            for x in 0..nx {
                let v = y * nx + x;
                // what the face to `w` brings: k (lower value taken from higher), seen from the lower side
                let from_below = |w: Option<usize>| match w {
                    Some(w) if open(v, w) => -(k * (now[v] - now[w])),
                    None if fixed => -(k * (now[v] - 0.0)),
                    _ => 0.0,
                };
                let from_above = |w: Option<usize>| match w {
                    Some(w) if open(v, w) => k * (now[w] - now[v]),
                    None if fixed => k * (0.0 - now[v]),
                    _ => 0.0,
                };
                let mut gain = from_below((x > 0).then(|| v - 1)) + from_above((x + 1 < nx).then(|| v + 1));
                if ny > 1 {
                    gain = (gain + from_below((y > 0).then(|| v - nx))) + from_above((y + 1 < ny).then(|| v + nx));
                }
                next[v] = if wave && step > 0 { (2.0 * now[v] - before[v]) + gain } else { now[v] + gain };
            }
        }
        before = std::mem::replace(&mut now, next);
        states.push(now.clone());
    }
    states
}

fn first_difference(a: &[Vec<f64>], b: &[Vec<f64>]) -> Option<(usize, usize)> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).enumerate().find_map(|(s, (a, b))| (0..a.len()).find(|&v| a[v].to_bits() != b[v].to_bits()).map(|v| (s, v)))
}

/// Runs the problem split over `n` devices and checks it against the loops above.
fn check(kind: &str, inst: &ProblemInstance, k: f64, n: usize) -> (Partitioned, BuiltinRun) {
    let planned = split(kind, inst, n);
    let part = &planned.matching.part;
    let size = (inst.grid[0] as usize, inst.grid.get(1).map_or(1, |&y| y as usize));
    let start = uneven(size.0 * size.1);
    let table = planned.plan.exchange_table(&planned.demand).unwrap();
    let run = run_builtin(kind, inst, &start, Some(&table), STEPS as u64).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let (wave, fixed) = (kind == "wave", inst.boundary == Boundary::Fixed);

    let whole = by_hand(wave, k, size, fixed, &start, |_, _| true);
    assert_eq!(first_difference(&run.states, &whole), None, "{kind} {size:?} over {n}: the split run against the loop here (step, unit)");

    // the same with a wall at one interface at a time: each one is seen, and in the first step, beside that interface
    assert!(!planned.plan.interfaces.is_empty());
    for i in &planned.plan.interfaces {
        let walled = |v: usize, w: usize| [part[v], part[w]] == [i.a, i.b] || [part[v], part[w]] == [i.b, i.a];
        let closed = by_hand(wave, k, size, fixed, &start, |v, w| !walled(v, w));
        let (step, v) = first_difference(&run.states, &closed).unwrap_or_else(|| panic!("{kind} {size:?}: a wall between parts {} and {} changes nothing", i.a, i.b));
        assert_eq!(step, 0, "{kind} {size:?}: a wall between parts {} and {} is first seen late", i.a, i.b);
        assert!(part[v] == i.a || part[v] == i.b);
        let most = run.states[0].iter().zip(&closed[0]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(most > 1e-3, "{kind} {size:?}: a wall between parts {} and {} changes only {most:e}", i.a, i.b);
    }

    // one flux per cut face and step, not zero, computed by the lower-numbered part and applied by the other as it came
    let faces = (0..part.len()).flat_map(|v| [((v % size.0) + 1 < size.0).then(|| v + 1), (v + size.0 < part.len()).then(|| v + size.0)].map(|w| (v, w)));
    let cut = faces.filter(|&(v, w)| w.is_some_and(|w| part[v] != part[w])).count();
    assert_eq!(run.flux.len(), cut * STEPS);
    for f in &run.flux {
        let (lo, hi) = (f.lo as usize, f.hi as usize);
        assert_eq!(f.owner, part[lo].min(part[hi]));
        assert_eq!(f.owner_bits, f.receiver_bits);
        let before = if f.step == 0 { &start } else { &whole[f.step as usize - 1] };
        let k = if wave && f.step == 0 { 0.5 * k } else { k };
        assert_eq!(f64::from_bits(f.owner_bits), k * (before[hi] - before[lo]), "step {}, face ({lo}, {hi})", f.step);
    }
    assert!(run.flux.iter().filter(|f| f.step == 0).all(|f| f64::from_bits(f.owner_bits) != 0.0));
    (planned, run)
}

#[test]
fn heat_from_an_uneven_start_needs_every_interface() {
    // alpha dt / dx² = 2/5 * 3/1000 * 100 = 3/25
    for (grid, n) in [(vec![37u32], 2), (vec![37], 3), (vec![17, 13], 4), (vec![11, 19], 3)] {
        for boundary in [Boundary::Insulated, Boundary::Fixed] {
            let mut inst = ProblemInstance::new(&grid, r(1, 10), r(3, 1000)).with("alpha", r(2, 5));
            inst.boundary = boundary;
            let (planned, run) = check("heat", &inst, 3.0 / 25.0, n);
            if boundary == Boundary::Fixed {
                continue;
            }
            // insulated: what a part's heat changes by is what the shared fluxes brought it, and it is not nothing
            let part = &planned.matching.part;
            let heat = |state: &[f64], p: usize| -> f64 { state.iter().zip(part).filter(|(_, &q)| q == p).map(|(x, _)| x).sum() };
            let start = uneven(part.len());
            for p in 0..n {
                let brought: f64 = run
                    .flux
                    .iter()
                    .map(|f| match (part[f.lo as usize] == p, part[f.hi as usize] == p) {
                        (true, _) => f64::from_bits(f.receiver_bits),
                        (_, true) => -f64::from_bits(f.receiver_bits),
                        _ => 0.0,
                    })
                    .sum();
                let changed = heat(&run.states[STEPS - 1], p) - heat(&start, p);
                assert!((changed - brought).abs() < 1e-11, "part {p}: its heat changed by {changed}, the fluxes brought {brought}");
                assert!(changed.abs() > 1e-3, "part {p}: no heat came or went ({changed:e})");
            }
        }
    }
}

#[test]
fn a_wave_from_an_uneven_start_needs_every_interface() {
    // (c dt / dx)² = (7/2 * 1/50 * 10)² = 49/100
    for (grid, n) in [(vec![41u32], 2), (vec![41], 3), (vec![13, 17], 4), (vec![19, 11], 3)] {
        for boundary in [Boundary::Insulated, Boundary::Fixed] {
            let mut inst = ProblemInstance::new(&grid, r(1, 10), r(1, 50)).with("c", r(7, 2));
            inst.boundary = boundary;
            check("wave", &inst, 49.0 / 100.0, n);
        }
    }
}
