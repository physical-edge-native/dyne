//! The built-in lattice Boltzmann airflow on a 2D grid (nine directions): split, in realtime mode and under
//! `--runtime` it is the run on one device bit for bit, and its plan counts nine populations (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use std::path::{Path, PathBuf};
use std::process::Command;

use dyne_split::builtin_run::{run_builtin, run_builtin_in, run_builtin_single_in, Arithmetic};
use dyne_split::commands::{self, RunSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::lbm_blocks::{block_graph, plan_blocks, run_blocks, BlockGrid};
use dyne_split::lbm_digest::{run_lbm_digest, run_lbm_digest_single, Box3};
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, Partitioned, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::realtime_run::{run_builtin_realtime_in, RealtimeOptions};
use dyne_split::template::{equations, Boundary, ProblemInstance};
use dyne_split::transport_run::run_transport_single;

const NX: usize = 13;
const NY: usize = 9;
const N: usize = NX * NY;
const STEPS: u64 = 30;

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

fn density(c: usize) -> f64 {
    1.0 + 0.01 * ((c * 37 + 11) % 101) as f64 / 101.0
}

/// The grid points that are units: a solid cell is none.
fn fluid(inst: &ProblemInstance) -> Vec<usize> {
    (0..N).filter(|&p| !inst.solid.as_ref().is_some_and(|s| s[p])).collect()
}

fn start(inst: &ProblemInstance) -> Vec<f64> {
    fluid(inst).into_iter().map(density).collect()
}

fn open_room(boundary: Boundary) -> ProblemInstance {
    let mut i = ProblemInstance::new(&[NX as u32, NY as u32], r(1, 1), r(1, 1)).with("tau", r(3, 5));
    i.boundary = boundary;
    i
}

/// A wall across the room with an opening of two cells.
fn walled(boundary: Boundary) -> ProblemInstance {
    let mut i = open_room(boundary);
    i.solid = Some((0..N).map(|p| p % NX == 6 && !(3..5).contains(&(p / NX))).collect());
    i
}

fn rooms() -> Vec<ProblemInstance> {
    [Boundary::Insulated, Boundary::Periodic].into_iter().flat_map(|b| [open_room(b), walled(b)]).collect()
}

fn split(inst: &ProblemInstance, devices: usize) -> Partitioned {
    let map = DeviceMapInput::from_nodes(devices).unwrap();
    partition_instance(&equations::lbm2d(), inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

fn same(a: &[Vec<f64>], b: &[Vec<f64>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}

#[test]
fn the_split_run_and_the_realtime_run_without_delay_are_one_device_bit_for_bit() {
    for inst in rooms() {
        for devices in [2, 4] {
            let part = split(&inst, devices);
            let table = part.plan.exchange_table(&part.demand).unwrap();
            assert!(!table.flows.is_empty());
            for arithmetic in [Arithmetic::F64, Arithmetic::F32] {
                let one = run_builtin_single_in(arithmetic, "lbm", &inst, &start(&inst), STEPS).unwrap();
                assert_eq!(one[0].len(), 9 * fluid(&inst).len());
                let run = run_builtin_in(arithmetic, "lbm", &inst, &start(&inst), Some(&table), STEPS).unwrap();
                assert!(same(&run.states, &one), "{:?} {arithmetic:?}", inst.boundary);
                for (m, f) in run.measured.iter().zip(&table.flows) {
                    let bytes = if arithmetic == Arithmetic::F32 { 36 } else { 72 };
                    assert_eq!((m.exchanges, m.bytes_per_exchange), (STEPS, bytes * f.units.len() as u64));
                }
                let formats = vec![arithmetic; table.parts];
                let in_time = |_: usize, s: u64| Some(s);
                let live = run_builtin_realtime_in(&formats, "lbm", &inst, &start(&inst), &table, STEPS, &RealtimeOptions { tolerance: 1e-9, arrival: &in_time }).unwrap();
                assert!(same(&live.states, &one) && live.final_error == 0.0);
                assert!(live.deliveries.iter().zip(&table.flows).all(|(d, f)| d.values == 9 * f.units.len() as u64));
                // one step late: another result, near the synchronous one
                let late = |_: usize, s: u64| Some(s + 1);
                let live = run_builtin_realtime_in(&formats, "lbm", &inst, &start(&inst), &table, STEPS, &RealtimeOptions { tolerance: 1e-1, arrival: &late }).unwrap();
                assert!(live.final_error > 0.0 && live.within, "{}", live.final_error);
            }
        }
    }
}

/// The run with a carried scalar computes the same airflow; and the values are those of a D2Q9 room written out here.
#[test]
fn the_airflow_is_that_of_the_two_field_run_and_of_a_plain_loop() {
    const C: [(i64, i64); 9] = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)];
    for inst in rooms() {
        let one = run_builtin("lbm", &inst, &start(&inst), None, STEPS).unwrap().states;
        let (_, air) = run_transport_single(&inst, &start(&inst), &vec![1.0; start(&inst).len()], STEPS).unwrap();
        assert!(same(&[air], &one[STEPS as usize - 1..]), "{:?}", inst.boundary);

        // Independent of the crate's arithmetic: equal to rounding.
        let weight = |i: usize| [4.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0][usize::from(i > 0) + usize::from(i > 4)];
        let solid = |p: usize| inst.solid.as_ref().is_some_and(|s| s[p]);
        let mut f: Vec<[f64; 9]> = (0..N).map(density).map(|d| core::array::from_fn(|i| weight(i) * d)).collect();
        for _ in 0..STEPS {
            let mut next = f.clone();
            let post: Vec<[f64; 9]> = f
                .iter()
                .map(|g| {
                    let rho: f64 = g.iter().sum();
                    let u: f64 = (0..9).map(|i| C[i].0 as f64 * g[i]).sum::<f64>() / rho;
                    let v: f64 = (0..9).map(|i| C[i].1 as f64 * g[i]).sum::<f64>() / rho;
                    core::array::from_fn(|i| {
                        let cu = C[i].0 as f64 * u + C[i].1 as f64 * v;
                        g[i] + (weight(i) * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * (u * u + v * v)) - g[i]) / 0.6
                    })
                })
                .collect();
            for p in (0..N).filter(|&p| !solid(p)) {
                for i in 0..9 {
                    let (mut x, mut y) = ((p % NX) as i64 - C[i].0, (p / NX) as i64 - C[i].1);
                    if inst.boundary == Boundary::Periodic {
                        (x, y) = (x.rem_euclid(NX as i64), y.rem_euclid(NY as i64));
                    }
                    let inside = (0..NX as i64).contains(&x) && (0..NY as i64).contains(&y);
                    let back = if i == 0 { 0 } else if i % 2 == 1 { i + 1 } else { i - 1 };
                    next[p][i] = if inside && !solid(x as usize + NX * y as usize) { post[x as usize + NX * y as usize][i] } else { post[p][back] };
                }
            }
            f = next;
        }
        let last = &one[STEPS as usize - 1];
        for (u, p) in fluid(&inst).into_iter().enumerate() {
            for i in 0..9 {
                assert!((last[9 * u + i] - f[p][i]).abs() < 1e-13, "cell {p}, direction {i}: {} and {}", last[9 * u + i], f[p][i]);
            }
        }
    }
}

#[test]
fn the_mass_stays() {
    for inst in rooms() {
        let before: f64 = start(&inst).iter().sum();
        let after: f64 = run_builtin("lbm", &inst, &start(&inst), None, 200).unwrap().states[199].iter().sum();
        assert!(((after - before) / before).abs() < 1e-12, "{before} {after}");
    }
}

#[test]
fn the_plan_counts_nine_populations() {
    let inst = open_room(Boundary::Insulated);
    let graph = dyne_split::entries::builtin("lbm", &inst).unwrap().graph;
    assert!(graph.units().iter().all(|u| u.memory == 72));
    // a cell inside has eight neighbours, one in a corner three
    assert_eq!((graph.units()[NX + 1].compute, graph.units()[0].compute), (28 + 4 * 8, 28 + 4 * 3));
    assert_eq!(graph.coupling(0, 1).unwrap().bytes, 72);
}

/// A run that keeps only a digest, whole, in boxes and in blocks through the matcher.
#[test]
fn the_digest_runs_have_the_digest_of_the_states() {
    for boundary in [Boundary::Insulated, Boundary::Periodic] {
        let inst = open_room(boundary);
        let last = run_builtin("lbm", &inst, &start(&inst), None, STEPS).unwrap().states.pop().unwrap();
        let bytes: Vec<u8> = last.iter().flat_map(|x| x.to_le_bytes()).collect();
        let sha = dyne_split::sha256::sha256_hex(&bytes);
        assert_eq!(run_lbm_digest_single(&inst, &density, STEPS, 0).unwrap().sha256, sha);
        for parts in [[2, 1, 1], [3, 2, 1], [NX, NY, 1]] {
            let split = run_lbm_digest(&inst, &density, &Box3::tiling([NX, NY, 1], parts), STEPS, 0).unwrap();
            assert_eq!(split.sha256, sha, "{boundary:?} {parts:?}");
            if parts == [2, 1, 1] {
                let sides = if boundary == Boundary::Periodic { 2 } else { 1 };
                assert_eq!(split.traffic, vec![(0, 1, sides * 72 * NY as u64), (1, 0, sides * 72 * NY as u64)]);
            }
        }
        for (edge, devices) in [(2, 3), (4, 2)] {
            let blocks = BlockGrid::new(&inst, edge).unwrap();
            let coarse = block_graph(&inst, &blocks).unwrap();
            let fine = dyne_split::entries::builtin("lbm", &inst).unwrap().graph;
            let total = |g: &dyne_split::coupling::CouplingGraph| g.units().iter().fold((0, 0), |a, u| (a.0 + u.compute, a.1 + u.memory));
            assert_eq!(total(&coarse), total(&fine), "{boundary:?} {edge}");
            // (the run compares the plan's bytes with what it exchanged)
            let (blocks, made) = plan_blocks(&inst, edge, &DeviceMapInput::from_nodes(devices).unwrap(), &Settings::default(), &PlanOptions::default()).unwrap();
            assert_eq!(run_blocks(&inst, &blocks, &made, &density, STEPS, 0).unwrap().sha256, sha);
        }
    }
}

/// The 3D airflow gives the bits it gave before it shared its loops with the 2D one (digests from commit 0f4b61d5).
#[test]
fn the_three_dimensional_run_has_the_bits_it_had() {
    let mut digests = Vec::new();
    for boundary in [Boundary::Insulated, Boundary::Periodic] {
        let mut inst = ProblemInstance::new(&[7, 5, 4], r(1, 1), r(1, 1)).with("tau", r(3, 5));
        inst.boundary = boundary;
        inst.solid = Some((0..140).map(|p| p % 7 == 3 && p / 7 % 5 != 2).collect());
        let rho: Vec<f64> = (0..124).map(density).collect();
        for arithmetic in [Arithmetic::F64, Arithmetic::F32] {
            let last = run_builtin_in(arithmetic, "lbm", &inst, &rho, None, STEPS).unwrap().states.pop().unwrap();
            digests.push(dyne_split::sha256::sha256_hex(&last.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()));
        }
    }
    assert_eq!(digests, PINNED);
}

const PINNED: [&str; 4] = [
    "3175a42208aa592f26e8ab6e9f79770e3572123fa08aa67fd90a07d6e5357771",
    "287be4a1fb117a5b916d4444c3104e0c3ebac341548ca7498561ddad9586a031",
    "b64735b528d6fd1233dce225c48db3c47f64a7347463fdb55c6034a82734c789",
    "2eaeef1e034e257fa155e61a9de7504b38f30d331c5f16737bcf4a89ecb298e1",
];

#[test]
fn what_is_not_run_in_two_dimensions_is_refused_with_the_reason() {
    let refused = |i: &ProblemInstance, why: &str| {
        let e = run_builtin("lbm", i, &vec![1.0; i.grid.iter().product::<u32>() as usize], None, 1).unwrap_err().to_json();
        assert!(e.contains("E_MODE_UNSUPPORTED") && e.contains(why), "{e}");
    };
    refused(&open_room(Boundary::Fixed), "fixed boundary");
    refused(&ProblemInstance::new(&[8], r(1, 1), r(1, 1)).with("tau", r(3, 5)), "2D grids");
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-lbm2d-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dyne(dir: &Path, args: &[&str]) -> Result<String, String> {
    let o = Command::new(env!("CARGO_BIN_EXE_dyne")).current_dir(dir).args(args).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).replace('\r', "");
    if o.status.success() { Ok(text(&o.stdout)) } else { Err(text(&o.stderr)) }
}

/// The command: a plan, its run in both modes and formats, under self-healing with a device lost, and `--parts`.
#[test]
fn the_command_runs_a_two_dimensional_airflow() {
    let dir = scratch("command");
    let problem = |kind: &str| format!("[problem]\nkind = \"{kind}\"\ngrid = [10, 7]\nspacing = 1\ndt = 0.05\nsteps = 40\n[coefficients]\ntau = 0.8\n");
    std::fs::write(dir.join("room.toml"), problem("lbm")).unwrap();
    std::fs::write(dir.join("named.toml"), problem("lbm2d")).unwrap();
    std::fs::write(dir.join("still.yaml"), "version: 1\nclock: mock\n").unwrap();
    std::fs::write(dir.join("loss.yaml"), "version: 1\nclock: mock\nstep_s: 0.01\nevents:\n  - {step: 12, stop_device: b}\n").unwrap();
    let ok = |args: &[&str]| dyne(&dir, args).unwrap_or_else(|e| panic!("{args:?}: {e}"));
    let sha = |t: &str| t.lines().find_map(|l| l.split("sha256 of the final values ").nth(1).map(str::to_string)).expect("a hash of the final values");
    let mut wide = String::new();
    for format in ["f64", "f32"] {
        let device = |id: &str| format!("  - {{id: {id}, class: cpu, flops: 1000000000, memory_bytes: 100000000, numeric: {format}}}\n");
        std::fs::write(dir.join("device.yaml"), format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.0001, devices: [a, b, c]}}\ndevices:\n{}{}{}", device("a"), device("b"), device("c"))).unwrap();
        let mut hashes = Vec::new();
        for mode in ["exact", "realtime"] {
            // (`lbm2d` is another name of the same problem)
            for file in if mode == "exact" { &["room.toml"][..] } else { &["room.toml", "named.toml"] } {
                let out = format!("out-{format}-{mode}-{file}");
                let plans: &[&str] = if mode == "exact" { &["--recovery", "rollback", "--checkpoint-interval", "5"] } else { &["--fallback-plans", "never"] };
                ok(&[&["partition", file, "--devices", "device.yaml", "--mode", mode, "-o", &out][..], plans].concat());
                ok(&["verify", &out]);
                let printed = ok(&["run", &out, "--verify-single"]);
                hashes.push(sha(&printed));
                let ran = commands::run(&dir.join(&out), &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
                assert_eq!(ran.values.len(), 9 * 70);
                hashes.push(sha(&ok(&["run", &out, "--runtime", "still.yaml"])));
                if mode == "exact" {
                    assert_eq!(ran.equal_to_single, Some(true));
                    let healed = ok(&["run", &out, "--runtime", "loss.yaml", "--verify-single", "--record", "record"]);
                    assert!(healed.contains("bit for bit: yes") && !healed.contains("self-healing: 0 switches"), "{healed}");
                    hashes.push(sha(&healed));
                    assert!(ok(&["replay", "record"]).contains("\"first_difference\":null"));
                }
            }
        }
        assert!(hashes.iter().all(|h| h == &hashes[0]), "{format}: {hashes:?}");
        if format == "f64" {
            wide = hashes.remove(0);
        } else {
            assert_ne!(hashes[0], wide);
        }
    }
    for parts in ["2x2", "3x1x1"] {
        let printed = ok(&["run", "room.toml", "--parts", parts, "--verify-single"]);
        assert!(printed.contains("grid 10x7 = 70 cells") && printed.contains(&wide) && printed.trim_end().ends_with("bit for bit: yes"), "{printed}");
    }
    assert!(dyne(&dir, &["run", "room.toml", "--parts", "2x1x2"]).unwrap_err().contains("NxM"));
    std::fs::remove_dir_all(&dir).unwrap();
}
