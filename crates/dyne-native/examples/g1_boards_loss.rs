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
// Exact values (dyne_wire::abi::split, as split-actor; issue #549): [CFG_BITS_HI, hi] then [CFG_EXACT + key, lo].
const CFG_BITS_HI: u32 = 1999;
const CFG_EXACT: u32 = 4096;

/// The pairs that give `key` the exact bits of `x` (issue #549): the firmware's decimal parsing cannot change them.
fn exact(key: u32, x: f64) -> [(u32, f64); 2] {
    let b = x.to_bits();
    [
        (CFG_BITS_HI, (b >> 32) as f64),
        (CFG_EXACT + key, (b & 0xFFFF_FFFF) as f64),
    ]
}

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
/// airflow steps (from `single`, the whole grid after `steps` steps on one region). `peers[j]` is board `j`'s
/// name in the firmware's configuration (placeholders `board-<j>` when not given). `tau` and the speed are given as
/// exact bits.
fn configs(
    room: &Room,
    k: [usize; 2],
    single: &[f64],
    fw_steps: u64,
    peers: &[String],
) -> Vec<BoardConfig> {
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
                (CFG_SUBSTEPS_X, k[0] as f64),
                (CFG_SUBSTEPS_Y, k[1] as f64),
            ];
            cfg.extend(exact(CFG_TAU, TAU));
            cfg.extend(exact(CFG_INLET_SPEED, SPEED));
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
            let ifaces: Vec<String> =
                links.iter().map(|(id, nb)| format!("{{\"id\":{id},\"peer\":\"{}\"}}", peers[*nb])).collect();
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

/// `--write DIR [--peers FILE] [--split 4x4|8x2]` (issues #549, #551): write the boards' configurations for the
/// hardware day in `dyne-split-plan`'s format, and stop: `cfg_idx<i>.json` and `expected.txt` (one line
/// `idx <i> crc32 0x........ vertices <n> links <id>->idx<j>,... config <bytes> bytes` per board). The peers are the
/// placeholders `<idx i>` unless `--peers` gives a file of names, one per line in board order;
/// `scripts/wave2d_cluster.py run --configs DIR` replaces them with the real boards' addresses.
fn write_configs(args: &[String], problem: &Flow3dProblem, single: &[f64]) {
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let dir = std::path::PathBuf::from(opt("--write").expect("--write DIR"));
    let parts = match opt("--split").as_deref() {
        None | Some("4x4") => [4, 4],
        Some("8x2") => [8, 2],
        Some(other) => panic!("--split {other}: want 4x4 or 8x2"),
    };
    let room = Room {
        n: N,
        parts: [parts[0], parts[1], 1],
        tau: TAU,
        inlet: problem.inlet_velocity,
        force: [0.0; 3],
    };
    let m = room.regions();
    let peers: Vec<String> = match opt("--peers") {
        Some(f) => std::fs::read_to_string(&f)
            .expect("the peers file")
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(String::from)
            .collect(),
        None => (0..m).map(|j| format!("<idx {j}>")).collect(),
    };
    assert_eq!(
        peers.len(),
        m,
        "the peers file must give one name per board, in board order"
    );
    let k = substeps(&room);
    let fw_steps = STEPS * (k[0] + k[1]) as u64;
    let cfgs = configs(&room, k, single, fw_steps, &peers);
    std::fs::create_dir_all(&dir).expect("the output directory");
    // dyne-split-plan's format (issue #551), so scripts/wave2d_cluster.py run --configs DIR sends these unchanged
    let mut expected = String::new();
    for c in &cfgs {
        assert!(
            c.json.len() <= MAX_CONFIG_BYTES,
            "board {}: {} bytes",
            c.idx,
            c.json.len()
        );
        std::fs::write(dir.join(format!("cfg_idx{}.json", c.idx)), &c.json)
            .expect("write a configuration");
        let ids: Vec<String> = c
            .links
            .iter()
            .map(|(id, e)| format!("{id}->idx{e}"))
            .collect();
        expected.push_str(&format!(
            "idx {} crc32 0x{:08X} vertices {} links {} config {} bytes\n",
            c.idx,
            c.expected_crc32,
            c.own.len(),
            if ids.is_empty() {
                "-".to_string()
            } else {
                ids.join(",")
            },
            c.json.len()
        ));
    }
    std::fs::write(dir.join("expected.txt"), expected).expect("write expected.txt");
    let largest = cfgs.iter().map(|c| c.json.len()).max().unwrap_or(0);
    println!(
        "wrote {} configurations ({}x{}, {fw_steps} firmware steps, largest {largest} bytes) and expected.txt to {}",
        cfgs.len(),
        parts[0],
        parts[1],
        dir.display()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flow3d-actor/target/wasm32-unknown-unknown/release/flow3d_actor.wasm"
    );
    let problem = Flow3dProblem::room(N, TAU, SPEED);
    let single = flow3d::run(&problem, &regions(N, [1, 1, 1]), STEPS, &|_| vec![0]);
    if args.iter().any(|a| a == "--write") {
        return write_configs(&args, &problem, &single);
    }
    let wasm =
        std::fs::read(path).expect("build crates/flow3d-actor for wasm32 first (CI step 86)");
    println!("G1 P4 step 3: the airflow on simulated boards running flow3d-actor.wasm, with and without loss (issue #543); tau and the speed as exact bits (issue #549)");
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
        let peers: Vec<String> = (0..room.regions()).map(|j| format!("board-{j}")).collect();
        let cfgs = configs(&room, k, &single, fw_steps, &peers);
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
