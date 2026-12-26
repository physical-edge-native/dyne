//! G1 condition P4, step 3 (issue #543): the coarse room's airflow (32 x 16 x 12 cells) on 16 simulated boards.
//! Each board runs the boards' solver `flow3d-actor.wasm` with the configuration a real board would get, over
//! `dyne_split::boards_sim`'s virtual network, without loss and with 10 % of the attempts lost (lost attempts are
//! sent again). Every board's CRC-32 of its populations must equal the one computed from `flow3d::run` on one
//! region on the PC.
//!
//! Needs the WebAssembly build first: `cd crates/flow3d-actor && cargo build --release --target wasm32-unknown-unknown`
//! (CI step 86).
//!
//! The network figures (latency 2 ms, jitter 0.5 ms) are placeholders; the virtual times show the effect of the
//! resends, not the boards' speed (the boards' compute time is not counted here).
//!
//! Written by an AI assistant (Claude Code), 2026-12-26.

use dyne_native::flow3d::{self, regions, Flow3dProblem, Q};
use dyne_split::board::{crc32, BoardConfig, MAX_CONFIG_BYTES};
use dyne_split::boards_sim::run_boards;
use dyne_split::netrun::NetOptions;
use flow3d_core::board::{self, Room};

const N: [usize; 3] = [32, 16, 12];
const STEPS: u64 = 20;
const TAU: f64 = 0.8;
const SPEED: f64 = 0.04;
/// One datagram's values.
const LINK_MAX: usize = 170;

// The solver's configuration keys (crates/flow3d-actor/src/lib.rs).
const CFG_NX: u32 = 0;
const CFG_NY: u32 = 1;
const CFG_NZ: u32 = 2;
const CFG_PX: u32 = 3;
const CFG_PY: u32 = 4;
const CFG_INDEX: u32 = 5;
const CFG_TAU: u32 = 6;
const CFG_INLET_SPEED: u32 = 7;
const CFG_SUBSTEPS_X: u32 = 8;
const CFG_SUBSTEPS_Y: u32 = 9;
const CFG_LINK: u32 = 10;

/// The firmware steps per phase: the most pieces of at most 170 values any link of the split needs.
fn substeps(room: &Room) -> [usize; 2] {
    let mut k = [1, 1];
    for j in 0..room.regions() {
        let (mut send, mut recv, mut carry_t) =
            (vec![0; 1 << 14], vec![0; 1 << 14], vec![0; 1 << 12]);
        let sp = board::build(room, j, &mut send, &mut recv, &mut carry_t).expect("lists fit");
        for l in 0..4 {
            k[l / 2] = k[l / 2].max(sp.send[l].1.div_ceil(LINK_MAX));
        }
    }
    k
}

/// The boards' configurations for the airflow split `parts`, with each board's expected CRC-32 after `steps`
/// airflow steps (from `single`, the whole grid after `steps` steps on one region).
fn configs(room: &Room, k: [usize; 2], single: &[f64], fw_steps: u64) -> Vec<BoardConfig> {
    let m = room.regions();
    // one link id per pair of neighbours, numbered in pair order
    let mut ids = std::collections::BTreeMap::new();
    for j in 0..m {
        for l in 0..4 {
            if let Some(nb) = room.neighbour(j, l) {
                let key = (j.min(nb), j.max(nb));
                let next = ids.len() as u32;
                ids.entry(key).or_insert(next);
            }
        }
    }
    (0..m)
        .map(|j| {
            let blk = room.block(j);
            let mut cfg: Vec<(u32, f64)> = vec![
                (CFG_NX, room.n[0] as f64),
                (CFG_NY, room.n[1] as f64),
                (CFG_NZ, room.n[2] as f64),
                (CFG_PX, room.parts[0] as f64),
                (CFG_PY, room.parts[1] as f64),
                (CFG_INDEX, j as f64),
                (CFG_TAU, TAU),
                (CFG_INLET_SPEED, SPEED),
                (CFG_SUBSTEPS_X, k[0] as f64),
                (CFG_SUBSTEPS_Y, k[1] as f64),
            ];
            // the links in face order (directions x-, x+, y-, y+ that have a neighbour), each direction's link id
            let mut links = Vec::new();
            for l in 0..4 {
                if let Some(nb) = room.neighbour(j, l) {
                    let id = ids[&(j.min(nb), j.max(nb))];
                    links.push((id, nb));
                    cfg.push((CFG_LINK + l as u32, id as f64));
                }
            }
            let names = ["w", "e", "s", "n"];
            let faces: Vec<String> = (0..4)
                .map(|f| match links.get(f) {
                    Some((id, _)) => format!("{{\"face\":\"{}\",\"key\":\"interface\",\"iface\":{id}}}", names[f]),
                    None => format!("{{\"face\":\"{}\",\"key\":\"zero_grad\"}}", names[f]),
                })
                .collect();
            let cfg_json: Vec<String> = cfg.iter().map(|(key, v)| format!("[{key},{v}]")).collect();
            // peers are placeholders: the real boards' addresses come from the hardware day's setup
            let ifaces: Vec<String> = links.iter().map(|(id, nb)| format!("{{\"id\":{id},\"peer\":\"board-{nb}\"}}")).collect();
            let json = format!(
                "{{\"gen\":1,\"cluster\":{{\"steps\":{fw_steps},\"alpha\":1.0,\"dt\":1.0,\"step_period_ms\":0}},\
                 \"node\":{{\"idx\":{j}}},\
                 \"field2d\":{{\"nx\":1,\"ny\":1,\"ix0\":0,\"iy0\":0,\"h\":1.0,\"faces\":[{}],\"cfg\":[{}]}},\
                 \"ifaces\":[{}],\"mode\":{{\"field_every\":100,\"rt_every\":100}}}}",
                faces.join(","),
                cfg_json.join(","),
                ifaces.join(",")
            );
            let mut mine = Vec::with_capacity(blk.len() * Q);
            for c in 0..blk.len() {
                let (x, y, z) = (c % blk.n[0], (c / blk.n[0]) % blk.n[1], c / (blk.n[0] * blk.n[1]));
                let g = (blk.lo[0] + x) + room.n[0] * ((blk.lo[1] + y) + room.n[1] * (blk.lo[2] + z));
                mine.extend_from_slice(&single[g * Q..(g + 1) * Q]);
            }
            BoardConfig { idx: j, json, expected_crc32: crc32(&mine), own: (0..blk.len() * Q).collect(), links, cfg }
        })
        .collect()
}

fn main() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flow3d-actor/target/wasm32-unknown-unknown/release/flow3d_actor.wasm"
    );
    let wasm =
        std::fs::read(path).expect("build crates/flow3d-actor for wasm32 first (CI step 86)");
    let problem = Flow3dProblem::room(N, TAU, SPEED);
    let single = flow3d::run(&problem, &regions(N, [1, 1, 1]), STEPS, &|_| vec![0]);
    println!("G1 P4 step 3: the airflow on simulated boards running flow3d-actor.wasm, with and without loss (issue #543)");
    println!(
        "room {}x{}x{} cells, {STEPS} airflow steps; network: latency 2 ms, jitter 0.5 ms, lost attempts sent again (placeholders)",
        N[0], N[1], N[2]
    );
    println!(
        "split | boards | firmware steps per airflow step | largest configuration | loss | messages delivered | attempts lost and sent again | virtual finish | every board's CRC-32 as expected"
    );
    let mut all = true;
    for parts in [[4, 4], [8, 2]] {
        let room = Room {
            n: N,
            parts: [parts[0], parts[1], 1],
            tau: TAU,
            inlet: problem.inlet_velocity,
            force: [0.0; 3],
        };
        let k = substeps(&room);
        let fw_steps = STEPS * (k[0] + k[1]) as u64;
        let cfgs = configs(&room, k, &single, fw_steps);
        let largest = cfgs.iter().map(|c| c.json.len()).max().unwrap_or(0);
        assert!(
            largest <= MAX_CONFIG_BYTES,
            "a configuration is {largest} bytes"
        );
        for loss in [0.0, 0.1] {
            let net = NetOptions::new(loss, 2000, 500);
            let r = run_boards(&wasm, &cfgs, fw_steps, &net).expect("the boards run");
            all &= r.all_expected;
            println!(
                "{}x{} | {} | {} ({} x, {} y) | {largest} bytes | {:.0} % | {} | {} | {:.1} ms | {}",
                parts[0],
                parts[1],
                room.regions(),
                k[0] + k[1],
                k[0],
                k[1],
                loss * 100.0,
                r.stats.delivered,
                r.stats.resent,
                r.stats.finish_us as f64 / 1000.0,
                if r.all_expected { "yes" } else { "no" }
            );
        }
    }
    println!(
        "every run bit-exact against one region (CRC-32 of every board): {}",
        if all { "yes" } else { "no" }
    );
}
