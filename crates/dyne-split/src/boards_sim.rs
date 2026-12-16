//! The boards' configurations run on simulated boards: `split-actor.wasm` instances exchanging their wire-format
//! messages over dyne-core's virtual network (issue #405).
//!
//! [`run_boards`] takes what the boards receive, the configurations that [`crate::board::board_configs`] (or
//! [`crate::board::mlp_board_configs`]) writes, and the same WebAssembly file the boards run. For each board it
//! instantiates the module (wasmi), passes its configuration pairs to `dyne_cfg` in order, sets one interface face
//! per neighbouring board with that link's id, and calls `dyne_init2d`. Then, in virtual time:
//!
//! - each board's outbox is read after every step: its messages are framed wire-format messages tagged with the
//!   link id (`src`) and the step. Each one goes to the board at the other end of its link through a
//!   [`VirtNet`]: lost attempts are sent again after [`NetOptions::resend_us`], delivered ones wait latency plus
//!   jitter and may arrive out of order;
//! - the actor accepts only messages of its current step, as the firmware delivers them. So the host keeps a
//!   message for a later step until the board reaches that step, and then writes it to the board's inbox;
//! - a board calls `dyne_step` once it holds every link's message for its current step.
//!
//! At the end each board's values (`dyne_get(0..dyne_len)`) give its CRC-32, which must equal the configuration's
//! `expected_crc32`: the checksum the real board must report, computed from [`crate::exec::run`]. So a split chosen
//! on a PC is checked on the boards' own solver build, with no hardware. Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-16.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use dyne_core::net::VirtNet;
use dyne_wire::abi::field2d::{BC_INTERFACE, INBOX_OK, STEP_OK};

use crate::board::{crc32, BoardConfig};
use crate::netrun::{NetOptions, NetStats};

/// The result of [`run_boards`].
#[derive(Clone, Debug, PartialEq)]
pub struct BoardsRun {
    /// Every board's values at the end, in the order of its own vertices (`BoardConfig::own`).
    pub values: Vec<Vec<f64>>,
    /// Every board's CRC-32 of its values (what the firmware reports).
    pub crc32: Vec<u32>,
    /// Whether every board's CRC-32 equals its configuration's `expected_crc32`.
    pub all_expected: bool,
    /// What the virtual network did.
    pub stats: NetStats,
}

impl BoardsRun {
    /// The whole field: vertex `v`'s value from the board that holds it (`n` vertices in all).
    pub fn field(&self, configs: &[BoardConfig], n: usize) -> Vec<f64> {
        let mut out = vec![f64::NAN; n];
        for (b, c) in configs.iter().enumerate() {
            for (k, &v) in c.own.iter().enumerate() {
                out[v] = self.values[b][k];
            }
        }
        out
    }
}

/// Why [`run_boards`] could not run the boards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoardsError {
    /// The WebAssembly module could not be loaded or lacks an export the boards' firmware calls.
    Module(String),
    /// A board refused its configuration (`dyne_init2d` returned `code`).
    Init { board: usize, code: i32 },
    /// A board refused a message of its current step (`dyne_inbox_write` returned `code`).
    Inbox { board: usize, code: i32 },
    /// A board's step reported a missing link value (`dyne_step` returned `code`).
    Step { board: usize, code: i32 },
    /// A message names a link that no other board has.
    UnknownLink { board: usize, link: u32 },
}

struct Board {
    store: wasmi::Store<()>,
    mem: wasmi::Memory,
    inst: wasmi::Instance,
    buf: u32,
}

impl Board {
    fn call<P: wasmi::WasmParams, R: wasmi::WasmResults>(&mut self, name: &str, p: P) -> Result<R, BoardsError> {
        let f = self.inst.get_typed_func::<P, R>(&self.store, name).map_err(|e| BoardsError::Module(format!("{name}: {e}")))?;
        f.call(&mut self.store, p).map_err(|e| BoardsError::Module(format!("{name}: {e}")))
    }

    /// The outbox as framed messages (`[u32 length][message]`) with their link id and step.
    fn outbox(&mut self) -> Result<Vec<(u32, u64, Vec<u8>)>, BoardsError> {
        let cap: u32 = self.call("dyne_msg_cap", ())?;
        let n: u32 = self.call("dyne_outbox_read", (self.buf, cap))?;
        let mut v = vec![0u8; n as usize];
        self.mem.read(&self.store, self.buf as usize, &mut v).map_err(|e| BoardsError::Module(format!("memory: {e}")))?;
        let mut out = Vec::new();
        let mut pos = 0;
        while pos + 4 <= v.len() {
            let len = u32::from_le_bytes(v[pos..pos + 4].try_into().expect("four bytes")) as usize;
            if len == 0 || pos + 4 + len > v.len() {
                break;
            }
            let (h, _, _) = dyne_wire::decode(&v[pos + 4..pos + 4 + len]).map_err(|e| BoardsError::Module(format!("outbox: {e:?}")))?;
            out.push((h.src, h.step, v[pos..pos + 4 + len].to_vec()));
            pos += 4 + len;
        }
        Ok(out)
    }

    fn inbox(&mut self, framed: &[u8]) -> Result<i32, BoardsError> {
        let buf = self.buf;
        self.mem.write(&mut self.store, buf as usize, framed).map_err(|e| BoardsError::Module(format!("memory: {e}")))?;
        self.call("dyne_inbox_write", (buf, framed.len() as u32))
    }
}

/// A message in the virtual network: (from board, to board, step, framed message, arrived?).
type Msg = (usize, usize, u64, Vec<u8>, bool);

/// Events in (virtual time, sequence number) order.
#[derive(Default)]
struct Queue {
    heap: BinaryHeap<Reverse<(u64, u64)>>,
    events: BTreeMap<u64, Msg>,
    seq: u64,
}

impl Queue {
    fn push(&mut self, t: u64, m: Msg) {
        self.heap.push(Reverse((t, self.seq)));
        self.events.insert(self.seq, m);
        self.seq += 1;
    }
    fn pop(&mut self) -> Option<(u64, Msg)> {
        let Reverse((t, id)) = self.heap.pop()?;
        Some((t, self.events.remove(&id).expect("an event for every queue entry")))
    }
    /// Sends a board's outbox at time `t`: each message to the board at the other end of its link.
    fn route(&mut self, from: usize, t: u64, msgs: Vec<(u32, u64, Vec<u8>)>, ends: &BTreeMap<u32, Vec<usize>>) -> Result<(), BoardsError> {
        for (link, step, msg) in msgs {
            let to = ends
                .get(&link)
                .and_then(|e| e.iter().copied().find(|&x| x != from))
                .ok_or(BoardsError::UnknownLink { board: from, link })?;
            self.push(t, (from, to, step, msg, false));
        }
        Ok(())
    }
}

/// Runs every board of `configs` for `steps` steps as an instance of `wasm` (split-actor), their messages going
/// through a virtual network built from `net`. See the module documentation.
pub fn run_boards(wasm: &[u8], configs: &[BoardConfig], steps: u64, net: &NetOptions) -> Result<BoardsRun, BoardsError> {
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, wasm).map_err(|e| BoardsError::Module(format!("{e}")))?;
    let nb = configs.len();
    let mut boards = Vec::with_capacity(nb);
    // link id -> the boards at its two ends
    let mut ends: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (b, c) in configs.iter().enumerate() {
        let mut store = wasmi::Store::new(&engine, ());
        let linker: wasmi::Linker<()> = wasmi::Linker::new(&engine);
        let inst = linker
            .instantiate(&mut store, &module)
            .and_then(|p| p.start(&mut store))
            .map_err(|e| BoardsError::Module(format!("{e}")))?;
        let mem = inst.get_memory(&store, "memory").ok_or_else(|| BoardsError::Module("no memory export".into()))?;
        let mut board = Board { store, mem, inst, buf: 0 };
        for &(k, v) in &c.cfg {
            board.call::<(u32, f64), ()>("dyne_cfg", (k, v))?;
        }
        for (face, &(id, _)) in c.links.iter().enumerate() {
            board.call::<(u32, u32, u64), ()>("dyne_set_face", (face as u32, BC_INTERFACE, id as u64))?;
            ends.entry(id).or_default().push(b);
        }
        // the firmware passes a 1x1 block: the plan in the configuration sets the real size
        let code: i32 = board.call("dyne_init2d", (1u32, 1u32, 0u32, 0u32, 1.0f64, 1.0f64, 1.0f64))?;
        if code != 0 {
            return Err(BoardsError::Init { board: b, code });
        }
        board.buf = board.call("dyne_msg_buf", ())?;
        boards.push(board);
    }

    let mut vnet = VirtNet::new(net.loss, net.latency_us, net.jitter_us, net.partitions.clone(), net.seed);
    let mut stats = NetStats::default();
    let mut done = vec![0u64; nb];
    // messages that arrived, kept by (board, step) until the board reaches that step
    let mut held: BTreeMap<(usize, u64), Vec<Vec<u8>>> = BTreeMap::new();
    let mut newest: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    let mut q = Queue::default();
    for b in 0..nb {
        let msgs = boards[b].outbox()?;
        q.route(b, 0, msgs, &ends)?;
    }
    // boards to try to step, at a time
    let mut pending: Vec<(usize, u64)> = (0..nb).map(|b| (b, 0)).collect();
    loop {
        for (b, t) in std::mem::take(&mut pending) {
            // step board b as long as it holds every link's message for its current step
            while done[b] < steps {
                let s = done[b];
                if held.get(&(b, s)).map_or(0, Vec::len) < configs[b].links.len() {
                    break;
                }
                for msg in held.remove(&(b, s)).unwrap_or_default() {
                    let code = boards[b].inbox(&msg)?;
                    if code != INBOX_OK {
                        return Err(BoardsError::Inbox { board: b, code });
                    }
                }
                let code: i32 = boards[b].call("dyne_step", ())?;
                if code != STEP_OK {
                    return Err(BoardsError::Step { board: b, code });
                }
                done[b] += 1;
                stats.finish_us = stats.finish_us.max(t);
                if done[b] < steps {
                    let msgs = boards[b].outbox()?;
                    q.route(b, t, msgs, &ends)?;
                }
            }
        }
        let Some((t, (from, to, step, msg, delivered))) = q.pop() else { break };
        if !delivered {
            match vnet.transit(from, to, t) {
                Some(arrival) => q.push(arrival, (from, to, step, msg, true)),
                None => {
                    stats.lost += 1;
                    stats.resent += 1;
                    q.push(t + net.resend_us.max(1), (from, to, step, msg, false));
                }
            }
            continue;
        }
        stats.delivered += 1;
        let n = newest.entry((from, to)).or_insert(0);
        if step < *n {
            stats.reordered += 1;
        }
        *n = (*n).max(step);
        held.entry((to, step)).or_default().push(msg);
        pending.push((to, t));
    }

    let mut values = Vec::with_capacity(nb);
    let mut crcs = Vec::with_capacity(nb);
    for (b, board) in boards.iter_mut().enumerate() {
        if done[b] != steps {
            return Err(BoardsError::Step { board: b, code: -1 });
        }
        let n: u32 = board.call("dyne_len", ())?;
        let mut v = Vec::with_capacity(n as usize);
        for k in 0..n {
            v.push(board.call::<u32, f64>("dyne_get", k)?);
        }
        crcs.push(crc32(&v));
        values.push(v);
    }
    let all_expected = crcs.iter().zip(configs).all(|(c, cfg)| *c == cfg.expected_crc32);
    Ok(BoardsRun { values, crc32: crcs, all_expected, stats })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{board_configs, Floats, HeatGrid};
    use crate::build::rectangles;
    use crate::exec::run;
    use crate::partition::{greedy, GreedyOptions};
    use crate::{Device, Devices, Link};

    /// split-actor's WebAssembly build (CI step 44 builds it; the test is skipped without it).
    fn wasm() -> Option<Vec<u8>> {
        std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm")).ok()
    }

    #[test]
    fn boards_report_the_expected_checksums_under_loss_and_reordering() {
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped (CI step 56+ runs the example instead)");
            return;
        };
        let heat = HeatGrid { nx: 30, ny: 24, r: 0.2, hot: [10, 18, 8, 14], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        let mut d = Devices::default();
        for s in [1.0, 1.0, 2.0] {
            d.devices.push(Device { ops_per_s: 1e7 * s, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
        }
        for a in 0..3 {
            for b in a + 1..3 {
                d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        for split in [rectangles([30, 24], [2, 2]), greedy(&p, &d, GreedyOptions::default())] {
            let nd = split.device.iter().max().unwrap() + 1;
            let peers: Vec<String> = (0..nd).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
            let configs = board_configs(&heat, &split, 40, &peers, 1, Floats::Exact).unwrap();
            let r = run_boards(&wasm, &configs, 40, &NetOptions::new(0.25, 1000, 1500)).unwrap();
            assert!(r.all_expected, "{:?}", r.crc32);
            let want = run(&p, &split, &heat, 40).unwrap().values;
            let got = r.field(&configs, p.len());
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(r.stats.lost > 0 && r.stats.reordered > 0, "{:?}", r.stats);
        }
    }

    #[test]
    fn the_network_boards_report_their_checksums_and_mlp_cores_output() {
        use crate::board::{mlp_board_configs, MlpNet};
        use crate::build::{mlp_offsets, mlp_rows};
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor");
        let (Ok(wasm), Ok(model)) = (
            std::fs::read(format!("{dir}/target-mlp/wasm32-unknown-unknown/release/split_actor.wasm")),
            std::fs::read(format!("{dir}/models/test-67-48-48-8.dynm")),
        ) else {
            std::eprintln!("split-actor's mlp build not built: skipped (CI step 57 runs the example instead)");
            return;
        };
        let x: Vec<f64> = (0..67).map(|i| (i as f64 * 0.13).sin()).collect();
        let net = MlpNet::new(&model, x.clone()).unwrap();
        let widths = net.widths.clone();
        let mut m = std::boxed::Box::new(mlp_core::new_mlp());
        m.load_buf_mut()[..model.len()].copy_from_slice(&model);
        assert_eq!(m.model_load(model.len()), mlp_core::LOAD_OK);
        let mut want = vec![0.0; 8];
        m.eval_point(&x, &mut want);
        let off = mlp_offsets(&widths);
        for split in [mlp_rows(&widths, 3, 0), mlp_rows(&widths, 4, 1)] {
            let nb = split.device.iter().max().unwrap() + 1;
            let peers: Vec<String> = (0..nb).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
            let configs = mlp_board_configs(&net, &split, &peers, 1, crate::board::Floats::Exact).unwrap();
            let r = run_boards(&wasm, &configs, 3, &NetOptions::new(0.3, 1000, 2000)).unwrap();
            assert!(r.all_expected, "{:?}", r.crc32);
            let field = r.field(&configs, net.problem().len());
            let got: Vec<u64> = field[off[3]..off[4]].iter().map(|y| y.to_bits()).collect();
            assert_eq!(got, want.iter().map(|y| y.to_bits()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn the_wave_boards_report_their_checksums() {
        use crate::board::{wave_board_configs, WaveGrid};
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let wave = WaveGrid { nx: 33, ny: 27, nu2: 0.25, h: 1.0 / 32.0, gauss: [0.4, 0.5, 0.08, 1.0] };
        let p = wave.problem();
        for split in [rectangles([33, 27], [2, 2]), rectangles([33, 27], [1, 3])] {
            let nd = split.device.iter().max().unwrap() + 1;
            let peers: Vec<String> = (0..nd).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
            let configs = wave_board_configs(&wave, &split, 50, &peers, 1, Floats::Exact).unwrap();
            let r = run_boards(&wasm, &configs, 50, &NetOptions::new(0.2, 1000, 1500)).unwrap();
            assert!(r.all_expected, "{:?}", r.crc32);
            let want = run(&p, &split, &wave, 50).unwrap().values;
            let got = r.field(&configs, p.len());
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn one_call_from_the_pc_to_the_boards() {
        use crate::pipeline::{split_and_run_on_boards, BoardsStop, Choice, Options};
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 24, ny: 20, r: 0.2, hot: [8, 14, 6, 12], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        let mut d = Devices::default();
        for _ in 0..4 {
            d.devices.push(Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
        }
        for a in 0..4 {
            for b in a + 1..4 {
                d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        let opts = Options::new(Choice::Best(std::vec![rectangles([24, 20], [2, 2]), rectangles([24, 20], [4, 1])]));
        let on = split_and_run_on_boards(&p, &d, &heat, 30, &opts, &wasm).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(on.boards.all_expected && on.outcome.bit_exact && on.configs.len() == 4);
        // a build that is not WebAssembly is refused, not run
        assert!(matches!(split_and_run_on_boards(&p, &d, &heat, 30, &opts, b"not wasm"), Err(BoardsStop::Run(_))));
    }
}
