//! A lattice Boltzmann room split in blocks of cells through the coupling graph and the matcher (issue #561): the
//! block graph says what the cell graph says, and the run of its plan has the digest of the run on one device.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::device_map::DeviceMapInput;
use dyne_split::lbm_blocks::{block_graph, plan_blocks, run_blocks, BlockGrid};
use dyne_split::lbm_digest::run_lbm_digest_single;
use dyne_split::matching::{evaluate_assignment, Demand, Settings, Supply};
use dyne_split::plan::PlanOptions;
use dyne_split::rational::Rational;
use dyne_split::template::{Boundary, ProblemInstance};

fn room(grid: [u32; 3], boundary: Boundary) -> ProblemInstance {
    let mut inst = ProblemInstance::new(&grid, Rational::ONE, Rational::ONE).with("tau", Rational::new(4, 5).unwrap());
    inst.boundary = boundary;
    inst
}

fn density(c: usize) -> f64 {
    1.0 + 0.001 * ((c * 7919) % 13) as f64
}

/// The sums over the cells: compute, memory and, for any split that keeps the blocks whole, the bytes per step.
#[test]
fn the_blocks_say_what_the_cells_say() {
    for (grid, edge) in [([12u32, 9, 7], 4usize), ([8, 8, 8], 3), ([10, 4, 6], 5), ([6, 5, 4], 1)] {
        for boundary in [Boundary::Insulated, Boundary::Periodic] {
            let inst = room(grid, boundary);
            let blocks = BlockGrid::new(&inst, edge).unwrap();
            let coarse = block_graph(&inst, &blocks).unwrap_or_else(|e| panic!("{}", e.to_json()));
            let fine = dyne_split::entries::builtin("lbm", &inst).unwrap().graph;
            let mut block_of = vec![usize::MAX; fine.len()];
            for (b, x) in blocks.boxes.iter().enumerate() {
                for z in x.lo[2]..x.hi[2] {
                    for y in x.lo[1]..x.hi[1] {
                        for c in x.lo[0]..x.hi[0] {
                            block_of[c + grid[0] as usize * (y + grid[1] as usize * z)] = b;
                        }
                    }
                }
            }
            for (b, u) in coarse.units().iter().enumerate() {
                let cells = || fine.units().iter().filter(|c| block_of[c.id as usize] == b);
                assert_eq!(u.compute, cells().map(|c| c.compute).sum::<u64>(), "{grid:?} {edge} {boundary:?} block {b}");
                assert_eq!(u.memory, cells().map(|c| c.memory).sum::<u64>());
            }
            let supply = Supply::uniform(3, 1_000_000_000, 1 << 40, 1_000_000_000, 1000);
            let (cd, fd) = (Demand::from_graph(&coarse), Demand::from_graph(&fine));
            // splits with no geometry in them: every pair of parts meets in many ways
            let settings = Settings { balance_tolerance: (99, 100), ..Settings::default() };
            for seed in 0..6usize {
                let part: Vec<usize> = (0..blocks.boxes.len()).map(|b| if b < 3 { b } else { (b * (seed + 3) / 2 + b / (seed + 2)) % 3 }).collect();
                let cells: Vec<usize> = block_of.iter().map(|&b| part[b]).collect();
                let a = evaluate_assignment(&cd, &supply, &settings, &part).unwrap();
                let b = evaluate_assignment(&fd, &supply, &settings, &cells).unwrap();
                assert_eq!(a.bytes, b.bytes, "{grid:?} {edge} {boundary:?} split {seed}");
                assert_eq!(a.t_as, b.t_as, "the step time");
            }
        }
    }
}

#[test]
fn the_plan_of_blocks_runs_with_the_digest_of_one_device() {
    for (grid, edge, devices) in [([24u32, 16, 8], 8usize, 3usize), ([17, 13, 11], 7, 4), ([16, 16, 8], 4, 2)] {
        for boundary in [Boundary::Insulated, Boundary::Periodic] {
            let inst = room(grid, boundary);
            let map = DeviceMapInput::from_nodes(devices).unwrap();
            let (blocks, made) = plan_blocks(&inst, edge, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
            assert_eq!(made.plan.parts.len(), devices);
            // the condition on the relaxation time is necessary and not sufficient (REQ-ST-2)
            let st = &made.plan.guarantees.stability;
            assert_eq!(st.status, "unverified");
            assert!(st.evidence.iter().any(|(k, v)| k == "field 0: condition" && v == "met; necessary, not sufficient"), "{st:?}");
            // (the run checks its bytes against the plan's)
            let run = run_blocks(&inst, &blocks, &made, &density, 8, 3).unwrap_or_else(|e| panic!("{grid:?}: {}", e.to_json()));
            let one = run_lbm_digest_single(&inst, &density, 8, 3).unwrap();
            assert_eq!((&run.sha256, &run.every), (&one.sha256, &one.every), "{grid:?} {boundary:?}");
            assert!(!run.traffic.is_empty());
            let planned: u64 = made.plan.interfaces.iter().map(|i| i.exchange.bytes_a_to_b + i.exchange.bytes_b_to_a).sum();
            assert_eq!(run.traffic.iter().map(|t| t.2).sum::<u64>(), planned);
        }
    }
}

/// With positions the matcher finds the even tiling where there is one.
#[test]
fn a_room_that_divides_evenly_is_cut_into_equal_boxes() {
    let inst = room([32, 32, 16], Boundary::Insulated);
    let (blocks, made) = plan_blocks(&inst, 4, &DeviceMapInput::from_nodes(8).unwrap(), &Settings::default(), &PlanOptions::default()).unwrap();
    assert_eq!(blocks.counts, [8, 8, 4]);
    assert!(made.plan.parts.iter().all(|p| p.units.iter().map(|&(a, b)| b - a + 1).sum::<u64>() == 32));
    // 2 x 2 x 2 boxes: three cuts of 32 x 16, 32 x 16 and 32 x 32 cells, and the lines where two cuts cross
    let cells = 2 * (32 * 16 + 32 * 16 + 32 * 32);
    let bytes: u64 = made.plan.interfaces.iter().map(|i| i.exchange.bytes_a_to_b + i.exchange.bytes_b_to_a).sum();
    let lines = 4 * (16 + 32 + 32);
    assert_eq!(bytes, 152 * (cells + lines));
    // what cannot be put in blocks
    let mut flat = inst.clone();
    flat.grid = vec![32, 32];
    assert!(BlockGrid::new(&flat, 4).is_err() && BlockGrid::new(&inst, 0).is_err());
    let mut walled = inst.clone();
    walled.solid = Some(vec![false; 32 * 32 * 16]);
    assert!(plan_blocks(&walled, 4, &DeviceMapInput::from_nodes(2).unwrap(), &Settings::default(), &PlanOptions::default()).is_err());
}

/// The large room is computed in 64 bits, so devices of another format stop the run, by name.
#[test]
fn devices_in_another_format_stop_the_run() {
    let inst = room([16, 8, 8], Boundary::Insulated);
    let map = |format: &str| format!("networks:\n  - {{id: lan, kind: wired, devices: [first, second]}}\ndevices:\n  - {{id: first, class: gpu, memory_bytes: 250000{format}}}\n  - {{id: second, class: gpu, memory_bytes: 250000{format}}}\n");
    for (format, runs) in [(", numeric: f64", true), ("", false), (", numeric: q15.16", false)] {
        let devices = DeviceMapInput::from_yaml(&map(format)).unwrap();
        let (blocks, made) = plan_blocks(&inst, 4, &devices, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert_eq!(made.plan.parts.len(), 2);
        let ran = run_blocks(&inst, &blocks, &made, &density, 2, 0);
        match ran {
            Ok(_) => assert!(runs, "{format}"),
            Err(e) => assert!(!runs && e.code == dyne_split::error::ErrorCode::ModeUnsupported && (e.message.contains("`first`") || e.message.contains("`second`")), "{format}: {}", e.to_json()),
        }
    }
}
