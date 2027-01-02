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
use crate::exec::Schedule;
use crate::placement::Placement;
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
    /// What the virtual network did. With a [`Timing`], `finish_us` includes the boards' compute time.
    pub stats: NetStats,
    /// With a [`Timing`] (issue #419): every board's instructions executed by its `dyne_step`s (wasmi fuel, the same
    /// on every OS for one compiled build, not across compilers), and the steps it computed. Zeros without.
    pub instructions: Vec<u64>,
    pub steps_computed: Vec<u64>,
    /// With a [`Timing`]: every board's virtual compute time in microseconds (instructions × the time per
    /// instruction). Zeros without.
    pub busy_us: Vec<u64>,
    /// With a [`Timing`] (issue #435): for each step, the virtual time at which the last board present finished it.
    /// Empty without.
    pub step_end_us: Vec<u64>,
    /// With a [`Timing`] (issue #461): for each board, `(step, start_us, end_us)` of every step it computed, in order.
    /// Empty without.
    pub board_steps: Vec<Vec<(u64, u64, u64)>>,
}

/// How far apart the boards ran (issue #461): the boards run in lockstep with their neighbours, so a fast board
/// waits for a slow one, and boards drift apart by at most one step per hop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DelaySummary {
    /// The most steps any board had done beyond another board when it finished a step.
    pub max_skew: u64,
    /// The same between neighbouring boards (at most 1 in lockstep).
    pub max_neighbour_skew: u64,
    /// The time from the end of a neighbour's step that produced a value to the start of the step that used it:
    /// median and largest, in microseconds.
    pub median_value_age_us: u64,
    pub max_value_age_us: u64,
}

/// What a timed run's steps looked like, the figures the hardware day records (issue #435): the median time from
/// one step's end to the next (over all boards), the steps longer than a threshold, and the attempts sent again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepSummary {
    pub median_step_us: u64,
    pub slow_steps: usize,
    pub resends: u64,
}

/// One radio channel shared by all boards (issue #435), as with every board on one Wi-Fi access point: each attempt
/// to send a message holds the channel for `hops × (per_hop_us + bytes / bytes_per_s)`, one attempt at a time over
/// all boards (two hops through an access point), whether it is lost or not; and the receiving board spends
/// `handle_us` on each message it receives, one after another (decoding it and writing it to the solver's inbox),
/// before it can compute. The network's latency and jitter ([`NetOptions`]) come on top, and a lost attempt is sent
/// again [`NetOptions::resend_us`] after it left the channel (100 ms in `node-esp32`). The figures are parameters:
/// [`SharedChannel::placeholder`] gives values to try, not measurements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedChannel {
    pub hops: u32,
    pub per_hop_us: u64,
    pub bytes_per_s: f64,
    pub handle_us: u64,
}

impl SharedChannel {
    /// **Placeholders, not measurements**: two hops (one access point), 200 µs of fixed cost per hop, 1 MB/s,
    /// 50 µs to handle a message.
    pub fn placeholder() -> Self {
        SharedChannel { hops: 2, per_hop_us: 200, bytes_per_s: 1e6, handle_us: 50 }
    }

    /// The channel time of one attempt to send `bytes` bytes.
    pub fn occupancy_us(&self, bytes: usize) -> u64 {
        (self.hops as f64 * (self.per_hop_us as f64 + bytes as f64 * 1e6 / self.bytes_per_s)).round() as u64
    }
}

/// Radios that follow the devices' places (issue #486, step 2), instead of one shared access point: board `b`
/// stands at device `b` of [`MeshRadio::placement`], a message goes along the shortest chain of devices whose
/// radios reach each other ([`Placement::reaches`]; ties to the lower device index), and each hop holds the radios
/// of both its ends for `per_hop_us + bytes / bytes_per_s`, one hop at a time. Hops on different devices overlap; a
/// radio does one hop at a time. The receiving board then spends `handle_us` on the message, as with
/// [`SharedChannel`]. **Placeholders** until the radio is measured (#247): [`MeshRadio::placeholder`].
#[derive(Clone, Debug, PartialEq)]
pub struct MeshRadio {
    pub placement: Placement,
    pub per_hop_us: u64,
    pub bytes_per_s: f64,
    pub handle_us: u64,
}

impl MeshRadio {
    /// The placement with [`SharedChannel::placeholder`]'s figures per hop: 200 µs, 1 MB/s, 50 µs to handle.
    pub fn placeholder(placement: Placement) -> Self {
        MeshRadio { placement, per_hop_us: 200, bytes_per_s: 1e6, handle_us: 50 }
    }

    /// The devices a message from `a` to `b` passes, `a` first and `b` last: a shortest chain by hops (breadth
    /// first, lower indices first); `None` when no chain connects them.
    pub fn path(&self, a: usize, b: usize) -> Option<Vec<usize>> {
        let n = self.placement.len();
        if a >= n || b >= n {
            return None;
        }
        let mut parent = vec![usize::MAX; n];
        parent[a] = a;
        let mut frontier = vec![a];
        while !frontier.is_empty() && parent[b] == usize::MAX {
            let mut next = Vec::new();
            for &u in &frontier {
                for (v, pv) in parent.iter_mut().enumerate() {
                    if *pv == usize::MAX && self.placement.reaches(u, v) {
                        *pv = u;
                        next.push(v);
                    }
                }
            }
            frontier = next;
        }
        if parent[b] == usize::MAX {
            return None;
        }
        let mut path = vec![b];
        while *path.last().expect("non-empty") != a {
            path.push(parent[*path.last().expect("non-empty")]);
        }
        path.reverse();
        Some(path)
    }

    /// The radio time of one hop of `bytes` bytes.
    pub fn hop_us(&self, bytes: usize) -> u64 {
        (self.per_hop_us as f64 + bytes as f64 * 1e6 / self.bytes_per_s).round() as u64
    }
}

/// How the simulated boards' messages take radio time: one shared access point, or radios that follow the devices'
/// places.
#[derive(Clone, Debug, PartialEq)]
pub enum Radio {
    Shared(SharedChannel),
    Mesh(MeshRadio),
}

/// Compute time on the simulated boards (issue #419): each `dyne_step` takes its instruction count (wasmi fuel)
/// times `ns_per_instruction` of virtual time. The instruction count is a property of the compiled build; the time
/// per instruction is not known until a board is measured, so it is a parameter: use [`calibrate`] with a board's
/// measured time per step (the hardware day, #340).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timing {
    pub ns_per_instruction: f64,
}

/// The time per instruction that makes a board computing `instructions_per_step` take `measured_step_s` seconds per
/// step: the inverse of the [`Timing`] model, for calibrating it with a board's measurement.
pub fn calibrate(measured_step_s: f64, instructions_per_step: f64) -> Timing {
    Timing { ns_per_instruction: measured_step_s * 1e9 / instructions_per_step }
}

impl BoardsRun {
    /// The step skew and value age of a timed run (issue #461); `configs` give the boards' neighbours. Zeros for a run
    /// without a [`Timing`].
    pub fn delay_summary(&self, configs: &[BoardConfig]) -> DelaySummary {
        let nb = self.board_steps.len();
        // steps board b had finished by time t (its step ends are increasing)
        let done_by = |b: usize, t: u64| self.board_steps[b].iter().take_while(|x| x.2 <= t).count() as u64;
        let neighbours: Vec<Vec<usize>> = configs.iter().map(|c| c.links.iter().map(|&(_, e)| e).collect()).collect();
        let (mut max_skew, mut max_nb) = (0u64, 0u64);
        for b in 0..nb {
            for (k, &(_, _, end)) in self.board_steps[b].iter().enumerate() {
                let mine = k as u64 + 1;
                for o in 0..nb {
                    if o == b {
                        continue;
                    }
                    let skew = mine.saturating_sub(done_by(o, end));
                    max_skew = max_skew.max(skew);
                    if neighbours.get(b).is_some_and(|n| n.contains(&o)) {
                        max_nb = max_nb.max(skew);
                    }
                }
            }
        }
        let mut ages: Vec<u64> = Vec::new();
        for b in 0..nb {
            for &(s, start, _) in &self.board_steps[b] {
                if s == 0 {
                    continue;
                }
                for &e in neighbours.get(b).map(|n| n.as_slice()).unwrap_or(&[]) {
                    if let Some(&(_, _, made)) = self.board_steps.get(e).and_then(|v| v.iter().find(|x| x.0 == s - 1)) {
                        ages.push(start.saturating_sub(made));
                    }
                }
            }
        }
        ages.sort_unstable();
        let median_value_age_us = if ages.is_empty() { 0 } else { ages[(ages.len() - 1) / 2] };
        DelaySummary { max_skew, max_neighbour_skew: max_nb, median_value_age_us, max_value_age_us: ages.last().copied().unwrap_or(0) }
    }

    /// The step figures of a timed run (issue #435): steps longer than `slow_us` count as slow (for `node-esp32`,
    /// its 100 ms resend timeout). Zeros for a run without a [`Timing`].
    pub fn step_summary(&self, slow_us: u64) -> StepSummary {
        let mut d: Vec<u64> = self.step_end_us.iter().scan(0u64, |prev, &e| {
            let x = e.saturating_sub(*prev);
            *prev = e;
            Some(x)
        }).collect();
        let slow_steps = d.iter().filter(|&&x| x > slow_us).count();
        d.sort_unstable();
        let median_step_us = if d.is_empty() { 0 } else { d[(d.len() - 1) / 2] };
        StepSummary { median_step_us, slow_steps, resends: self.stats.resent }
    }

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
    /// With a [`MeshRadio`], no chain of devices within reach connects two boards that exchange values (or the
    /// placement has fewer devices than there are boards).
    Unreachable { from: usize, to: usize },
}

/// (also one of the devices of [`crate::sn::boards`])
pub(crate) struct Board {
    store: wasmi::Store<()>,
    mem: wasmi::Memory,
    inst: wasmi::Instance,
    buf: u32,
}

impl Board {
    pub(crate) fn call<P: wasmi::WasmParams, R: wasmi::WasmResults>(&mut self, name: &str, p: P) -> Result<R, BoardsError> {
        let f = self.inst.get_typed_func::<P, R>(&self.store, name).map_err(|e| BoardsError::Module(format!("{name}: {e}")))?;
        f.call(&mut self.store, p).map_err(|e| BoardsError::Module(format!("{name}: {e}")))
    }

    /// The outbox as framed messages (`[u32 length][message]`) with their link id and step.
    pub(crate) fn outbox(&mut self) -> Result<Vec<(u32, u64, Vec<u8>)>, BoardsError> {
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

    /// Whether the module takes messages and steps, in the form a run calls.
    fn has_step(&mut self) -> Result<(), BoardsError> {
        self.outbox()?;
        let (store, inst) = (&self.store, &self.inst);
        inst.get_typed_func::<(u32, u32), i32>(store, "dyne_inbox_write")
            .and_then(|_| inst.get_typed_func::<(), i32>(store, "dyne_step"))
            .map(|_| ())
            .map_err(|e| BoardsError::Module(format!("{e}")))
    }

    pub(crate) fn fuel(&self) -> u64 {
        self.store.get_fuel().unwrap_or(0)
    }

    pub(crate) fn inbox(&mut self, framed: &[u8]) -> Result<i32, BoardsError> {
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

/// One board: a fresh instance of the module, configured with `c` and initialised as the firmware does.
fn make_board(engine: &wasmi::Engine, module: &wasmi::Module, c: &BoardConfig, b: usize, fuel: bool) -> Result<Board, BoardsError> {
    let mut store = wasmi::Store::new(engine, ());
    if fuel {
        store.set_fuel(u64::MAX).map_err(|e| BoardsError::Module(format!("fuel: {e}")))?;
    }
    let linker: wasmi::Linker<()> = wasmi::Linker::new(engine);
    let inst = linker
        .instantiate(&mut store, module)
        .and_then(|p| p.start(&mut store))
        .map_err(|e| BoardsError::Module(format!("{e}")))?;
    let mem = inst.get_memory(&store, "memory").ok_or_else(|| BoardsError::Module("no memory export".into()))?;
    let mut board = Board { store, mem, inst, buf: 0 };
    for &(k, v) in &c.cfg {
        board.call::<(u32, f64), ()>("dyne_cfg", (k, v))?;
    }
    // as the firmware: a solver that does not say how many links it takes has four
    let takes = match board.inst.get_typed_func::<(), u32>(&board.store, "dyne_max_links") {
        Ok(_) => board.call::<(), u32>("dyne_max_links", ())? as usize,
        Err(_) => dyne_wire::abi::field2d::LINKS_DEFAULT,
    };
    if c.links.len() > takes {
        return Err(BoardsError::Module(format!("the part has {} links and its solver takes {takes}", c.links.len())));
    }
    for (face, &(id, _)) in c.links.iter().enumerate() {
        board.call::<(u32, u32, u64), ()>("dyne_set_face", (face as u32, BC_INTERFACE, id as u64))?;
    }
    // the firmware passes a 1x1 block: the plan in the configuration sets the real size
    let code: i32 = board.call("dyne_init2d", (1u32, 1u32, 0u32, 0u32, 1.0f64, 1.0f64, 1.0f64))?;
    if code != 0 {
        return Err(BoardsError::Init { board: b, code });
    }
    board.buf = board.call("dyne_msg_buf", ())?;
    Ok(board)
}

/// One board by itself, its instructions counted ([`Board::fuel`]).
pub(crate) fn one_board(wasm: &[u8], config: &BoardConfig) -> Result<Board, BoardsError> {
    let mut c = wasmi::Config::default();
    c.consume_fuel(true);
    let engine = wasmi::Engine::new(&c);
    let module = wasmi::Module::new(&engine, wasm).map_err(|e| BoardsError::Module(format!("{e}")))?;
    make_board(&engine, &module, config, config.idx, true)
}

/// Runs every board of `configs` for `steps` steps as an instance of `wasm` (split-actor), their messages going
/// through a virtual network built from `net`. See the module documentation.
pub fn run_boards(wasm: &[u8], configs: &[BoardConfig], steps: u64, net: &NetOptions) -> Result<BoardsRun, BoardsError> {
    run_boards_schedule(wasm, configs, steps, net, &Schedule::default())
}

/// [`run_boards`] where every board has a module of its own (`wasms[b]` for board `b`), for parts whose solvers are
/// different builds (a part's module that was replaced, REQ-OPS-2).
pub fn run_boards_each(wasms: &[&[u8]], configs: &[BoardConfig], steps: u64, net: &NetOptions) -> Result<BoardsRun, BoardsError> {
    if wasms.len() != configs.len() {
        return Err(BoardsError::Module(format!("{} modules for {} boards", wasms.len(), configs.len())));
    }
    run_boards_of(wasms, configs, steps, net, &Schedule::default(), None, None)
}

/// Starts one board with its configuration, as a run does, and ends there: an error is why `wasm` cannot run it.
pub fn start_board(wasm: &[u8], config: &BoardConfig) -> Result<(), BoardsError> {
    start_values(wasm, config).map(|_| ())
}

/// [`start_board`] with the value of every unit of the board before the first step, in the order of its units.
pub fn start_values(wasm: &[u8], config: &BoardConfig) -> Result<Vec<f64>, BoardsError> {
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, wasm).map_err(|e| BoardsError::Module(format!("{e}")))?;
    let mut board = make_board(&engine, &module, config, config.idx, false)?;
    board.has_step()?;
    (0..config.own.len() as u32).map(|k| board.call::<u32, f64>("dyne_get", k)).collect()
}

/// [`run_boards`] with boards leaving and rejoining by `schedule` (issue #417), the rule of
/// [`crate::exec::run_schedule`]: a board that leaves at step L computes no step from L on and sends nothing tagged
/// L or later, and its neighbours step without its messages for exactly those steps (`split-actor` then uses the
/// last values it received). A board that rejoins at step R is a fresh instance of the module, configured and
/// initialised again, with `dyne_set_step(R)`; messages for the steps it missed are dropped. A board that leaves for
/// good reports the values it had when it left. The configurations' `expected_crc32` must be those of the scheduled
/// run (see [`crate::board::expected_from`]).
pub fn run_boards_schedule(wasm: &[u8], configs: &[BoardConfig], steps: u64, net: &NetOptions, schedule: &Schedule) -> Result<BoardsRun, BoardsError> {
    run_boards_timed(wasm, configs, steps, net, schedule, None)
}

/// [`run_boards_schedule`] with compute time (issue #419): with `Some(timing)`, wasmi counts each board's
/// instructions, each `dyne_step` takes its count × [`Timing::ns_per_instruction`] of virtual time, a board starts a
/// step only after its previous one ended, and its messages leave when its step ends. The results (values,
/// checksums) do not depend on the timing.
pub fn run_boards_timed(
    wasm: &[u8],
    configs: &[BoardConfig],
    steps: u64,
    net: &NetOptions,
    schedule: &Schedule,
    timing: Option<Timing>,
) -> Result<BoardsRun, BoardsError> {
    run_boards_on_channel(wasm, configs, steps, net, schedule, timing, None)
}

/// [`run_boards_timed`] with every board on one shared radio channel (issue #435, see [`SharedChannel`]). The
/// channel applies only with a [`Timing`]; the results (values, checksums) depend on neither. Without a channel this
/// is [`run_boards_timed`].
pub fn run_boards_on_channel(
    wasm: &[u8],
    configs: &[BoardConfig],
    steps: u64,
    net: &NetOptions,
    schedule: &Schedule,
    timing: Option<Timing>,
    channel: Option<SharedChannel>,
) -> Result<BoardsRun, BoardsError> {
    run_boards_on_radio(wasm, configs, steps, net, schedule, timing, channel.map(Radio::Shared))
}

/// [`run_boards_timed`] with the boards' messages taking radio time ([`Radio`]): one shared access point
/// ([`SharedChannel`], as [`run_boards_on_channel`]) or radios that follow the devices' places ([`MeshRadio`], issue
/// #486). The radio applies only with a [`Timing`]; the results (values, checksums) depend on neither.
pub fn run_boards_on_radio(
    wasm: &[u8],
    configs: &[BoardConfig],
    steps: u64,
    net: &NetOptions,
    schedule: &Schedule,
    timing: Option<Timing>,
    radio: Option<Radio>,
) -> Result<BoardsRun, BoardsError> {
    run_boards_of(&std::vec![wasm; configs.len()], configs, steps, net, schedule, timing, radio)
}

/// The run behind all of the above: board `b` is an instance of `wasms[b]`.
fn run_boards_of(
    wasms: &[&[u8]],
    configs: &[BoardConfig],
    steps: u64,
    net: &NetOptions,
    schedule: &Schedule,
    timing: Option<Timing>,
    radio: Option<Radio>,
) -> Result<BoardsRun, BoardsError> {
    let radio = if timing.is_some() { radio } else { None };
    let channel = match &radio {
        Some(Radio::Shared(ch)) => Some(*ch),
        _ => None,
    };
    let mesh = match &radio {
        Some(Radio::Mesh(m)) => Some(m),
        _ => None,
    };
    // The chains of devices between boards that exchange values, found before the run.
    let mut paths: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    if let Some(m) = mesh {
        for (b, c) in configs.iter().enumerate() {
            for &(_, e) in &c.links {
                for (from, to) in [(b, e), (e, b)] {
                    let path = m.path(from, to).ok_or(BoardsError::Unreachable { from, to })?;
                    paths.insert((from, to), path);
                }
            }
        }
    }
    let mut radio_free = vec![0u64; mesh.map(|m| m.placement.len()).unwrap_or(0)];
    let handle_us = match &radio {
        Some(Radio::Shared(ch)) => Some(ch.handle_us),
        Some(Radio::Mesh(m)) => Some(m.handle_us),
        None => None,
    };
    let mut channel_free = 0u64;
    let mut step_end_us: Vec<u64> = Vec::new();
    let mut board_steps: Vec<Vec<(u64, u64, u64)>> = if timing.is_some() { vec![Vec::new(); configs.len()] } else { Vec::new() };
    let fuel = timing.is_some();
    let engine = if fuel {
        let mut c = wasmi::Config::default();
        c.consume_fuel(true);
        wasmi::Engine::new(&c)
    } else {
        wasmi::Engine::default()
    };
    // every different module once, and which one each board runs
    let mut kinds: Vec<(&[u8], wasmi::Module)> = Vec::new();
    let mut kind = Vec::with_capacity(wasms.len());
    for &wasm in wasms {
        kind.push(match kinds.iter().position(|(w, _)| *w == wasm) {
            Some(k) => k,
            None => {
                kinds.push((wasm, wasmi::Module::new(&engine, wasm).map_err(|e| BoardsError::Module(format!("{e}")))?));
                kinds.len() - 1
            }
        });
    }
    let nb = configs.len();
    let mut boards = Vec::with_capacity(nb);
    // link id -> the boards at its two ends
    let mut ends: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (b, c) in configs.iter().enumerate() {
        for &(id, _) in &c.links {
            ends.entry(id).or_default().push(b);
        }
        boards.push(make_board(&engine, &kinds[kind[b]].1, c, b, fuel)?);
    }
    // the steps at which a board needs a link's message: when the board at its other end is present too
    let need = |b: usize, s: u64| configs[b].links.iter().filter(|&&(_, e)| schedule.present(e, s)).count();

    let mut vnet = VirtNet::new(net.loss, net.latency_us, net.jitter_us, net.partitions.clone(), net.seed);
    let mut stats = NetStats::default();
    let mut done = vec![0u64; nb];
    let (mut instructions, mut steps_computed, mut busy_us, mut free_at) = (vec![0u64; nb], vec![0u64; nb], vec![0u64; nb], vec![0u64; nb]);
    // messages that arrived, kept by (board, step) until the board reaches that step
    let mut held: BTreeMap<(usize, u64), Vec<Vec<u8>>> = BTreeMap::new();
    let mut newest: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    let mut q = Queue::default();
    for b in 0..nb {
        if schedule.present(b, 0) {
            let msgs = boards[b].outbox()?;
            q.route(b, 0, msgs, &ends)?;
        }
    }
    // boards to try to step, at a time
    let mut pending: Vec<(usize, u64)> = (0..nb).map(|b| (b, 0)).collect();
    loop {
        for (b, t) in std::mem::take(&mut pending) {
            while done[b] < steps {
                let s = done[b];
                if !schedule.present(b, s) {
                    // away from step s: come back at the rejoin step as a new device, or stay away
                    let back = schedule.absent.iter().filter(|&&(d, l, _)| d == b && l <= s).filter_map(|&(_, _, r)| r).find(|&r| r > s);
                    let Some(r) = back else { break };
                    let mut fresh = make_board(&engine, &kinds[kind[b]].1, &configs[b], b, fuel)?;
                    let code: i32 = fresh.call("dyne_set_step", r)?;
                    if code != 0 {
                        return Err(BoardsError::Init { board: b, code });
                    }
                    boards[b] = fresh;
                    held.retain(|&(to, st), _| to != b || st >= r);
                    done[b] = r;
                    let msgs = boards[b].outbox()?;
                    q.route(b, t, msgs, &ends)?;
                    continue;
                }
                if held.get(&(b, s)).map_or(0, Vec::len) < need(b, s) {
                    break;
                }
                for msg in held.remove(&(b, s)).unwrap_or_default() {
                    let code = boards[b].inbox(&msg)?;
                    if code != INBOX_OK {
                        return Err(BoardsError::Inbox { board: b, code });
                    }
                }
                let before = boards[b].fuel();
                let code: i32 = boards[b].call("dyne_step", ())?;
                // a link whose other end is away is expected to be missing
                if code != STEP_OK && need(b, s) == configs[b].links.len() {
                    return Err(BoardsError::Step { board: b, code });
                }
                // the step starts when its values are in and the board is free, and takes its compute time
                let start = t.max(free_at[b]);
                let end = match timing {
                    Some(tm) => {
                        let used = before - boards[b].fuel();
                        instructions[b] += used;
                        let d = (used as f64 * tm.ns_per_instruction / 1000.0).round() as u64;
                        busy_us[b] += d;
                        start + d
                    }
                    None => start,
                };
                free_at[b] = end;
                if timing.is_some() {
                    let s = s as usize;
                    if step_end_us.len() <= s {
                        step_end_us.resize(s + 1, 0);
                    }
                    step_end_us[s] = step_end_us[s].max(end);
                    board_steps[b].push((s as u64, start, end));
                }
                steps_computed[b] += 1;
                done[b] += 1;
                stats.finish_us = stats.finish_us.max(end);
                if done[b] < steps && schedule.present(b, done[b]) {
                    let msgs = boards[b].outbox()?;
                    q.route(b, end, msgs, &ends)?;
                }
            }
        }
        let Some((t, (from, to, step, msg, delivered))) = q.pop() else { break };
        if !delivered {
            // on a shared channel the attempt first waits for the channel and holds it, lost or not
            let left = match channel {
                Some(ch) => {
                    let start = t.max(channel_free);
                    channel_free = start + ch.occupancy_us(msg.len());
                    channel_free
                }
                None => match mesh {
                    Some(m) => {
                        // each hop waits for the radios at both its ends and holds them
                        let mut time = t;
                        let path = paths.get(&(from, to)).ok_or(BoardsError::Unreachable { from, to })?;
                        for w in path.windows(2) {
                            let start = time.max(radio_free[w[0]]).max(radio_free[w[1]]);
                            time = start + m.hop_us(msg.len());
                            radio_free[w[0]] = time;
                            radio_free[w[1]] = time;
                        }
                        time
                    }
                    None => t,
                },
            };
            match vnet.transit(from, to, left) {
                Some(arrival) => q.push(arrival, (from, to, step, msg, true)),
                None => {
                    stats.lost += 1;
                    stats.resent += 1;
                    q.push(left + net.resend_us.max(1), (from, to, step, msg, false));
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
        // a message for a step at which the receiver is away is dropped
        if schedule.present(to, step) {
            held.entry((to, step)).or_default().push(msg);
            // on a shared channel the receiver handles each message in turn before it can compute
            let ready = match handle_us {
                Some(h) => {
                    free_at[to] = t.max(free_at[to]) + h;
                    free_at[to]
                }
                None => t,
            };
            pending.push((to, ready));
        }
    }

    let mut values = Vec::with_capacity(nb);
    let mut crcs = Vec::with_capacity(nb);
    for (b, board) in boards.iter_mut().enumerate() {
        let finished = done[b] == steps || !schedule.present(b, done[b]);
        if !finished {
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
    Ok(BoardsRun { values, crc32: crcs, all_expected, stats, instructions, steps_computed, busy_us, step_end_us, board_steps })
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

    #[test]
    fn boards_that_leave_and_rejoin_equal_the_schedules_reference() {
        use crate::board::{expected_from, wave_board_configs, WaveGrid};
        use crate::exec::{run_schedule, Schedule};
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 30, ny: 24, r: 0.2, hot: [10, 18, 8, 14], t_hot: 100.0, t_cold: 20.0 };
        let wave = WaveGrid { nx: 30, ny: 24, nu2: 0.25, h: 1.0 / 29.0, gauss: [0.4, 0.5, 0.1, 1.0] };
        let split = rectangles([30, 24], [2, 2]);
        let peers: Vec<String> = (0..4).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        // device 1 away for steps 20..35, device 3 leaves at 50 for good; device 0 away from step 0 to 5
        let schedule = Schedule { absent: std::vec![(1, 20, Some(35)), (3, 50, None), (0, 0, Some(5))] };
        let net = NetOptions::new(0.2, 1000, 2000);
        // heat
        let p = heat.problem();
        assert_eq!(run_schedule(&p, &split, &heat, 60, &Schedule::default()).unwrap(), run(&p, &split, &heat, 60).unwrap());
        let want = run_schedule(&p, &split, &heat, 60, &schedule).unwrap().values;
        assert_ne!(want, run(&p, &split, &heat, 60).unwrap().values, "the absences change the result");
        let configs = expected_from(&board_configs(&heat, &split, 60, &peers, 1, Floats::Exact).unwrap(), &want);
        let r = run_boards_schedule(&wasm, &configs, 60, &net, &schedule).unwrap();
        assert!(r.all_expected, "heat: {:?}", r.crc32);
        assert!(r.field(&configs, p.len()).iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        // waves
        let p = wave.problem();
        let want = run_schedule(&p, &split, &wave, 60, &schedule).unwrap().values;
        let configs = expected_from(&wave_board_configs(&wave, &split, 60, &peers, 1, Floats::Exact).unwrap(), &want);
        let r = run_boards_schedule(&wasm, &configs, 60, &net, &schedule).unwrap();
        assert!(r.all_expected, "wave: {:?}", r.crc32);
        assert!(r.field(&configs, p.len()).iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        // a rejoin not after its leave is refused
        let bad = Schedule { absent: std::vec![(1, 20, Some(20))] };
        assert_eq!(run_schedule(&p, &split, &wave, 60, &bad), Err(crate::exec::ExecError::Malformed));
    }

    #[test]
    fn compute_time_follows_the_instruction_counts() {
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 24, ny: 20, r: 0.2, hot: [8, 14, 6, 12], t_hot: 100.0, t_cold: 20.0 };
        let split = rectangles([24, 20], [2, 1]);
        let peers: Vec<String> = (0..2).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let configs = board_configs(&heat, &split, 30, &peers, 1, Floats::Exact).unwrap();
        let none = Schedule::default();
        let timing = Some(Timing { ns_per_instruction: 10.0 });
        let plain = run_boards(&wasm, &configs, 30, &NetOptions::new(0.0, 1, 0)).unwrap();
        let a = run_boards_timed(&wasm, &configs, 30, &NetOptions::new(0.0, 1, 0), &none, timing).unwrap();
        let b = run_boards_timed(&wasm, &configs, 30, &NetOptions::new(0.3, 2000, 3000), &none, timing).unwrap();
        // the results do not depend on the timing, the instruction counts not on the network
        assert_eq!(a.values, plain.values);
        assert_eq!(a.instructions, b.instructions);
        assert!(a.instructions.iter().all(|&i| i > 0) && a.steps_computed == std::vec![30, 30]);
        assert!(plain.instructions.iter().all(|&i| i == 0), "no counting without a timing");
        // with a near-perfect network (1 us latency) the run takes about 30 steps of the busier board's compute
        let per_step = a.busy_us.iter().copied().max().unwrap() as f64 / 30.0;
        let finish = a.stats.finish_us as f64;
        assert!(finish >= 30.0 * per_step && finish <= 30.0 * (per_step + 3.0), "{finish} vs {per_step} per step");
        assert!(b.stats.finish_us > a.stats.finish_us, "a lossy, slow network takes longer");
        // calibrate is the model's inverse
        let ips = a.instructions[0] as f64 / 30.0;
        let t = calibrate(ips * 10.0 * 1e-9, ips);
        assert!((t.ns_per_instruction - 10.0).abs() < 1e-9);
    }

    /// issue #421: a device whose vertices span more than split-actor's table (SLOT_MAX = 4096) still runs, through the
    /// binary searches: two stripes far apart on one board.
    #[test]
    fn a_board_wider_than_the_slot_table_still_gives_the_same_bits() {
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 100, ny: 100, r: 0.2, hot: [40, 60, 40, 60], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        // board 0: rows 0..10 and 90..100 (range 0..9999); boards 1..4: rows 10..90 in bands of 20
        let device = (0..p.len()).map(|v| {
            let j = v / 100;
            if !(10..90).contains(&j) { 0 } else { 1 + (j - 10) / 20 }
        }).collect();
        let split = crate::Split { device };
        let peers: Vec<String> = (0..5).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let configs = board_configs(&heat, &split, 10, &peers, 1, Floats::Exact).unwrap();
        let r = run_boards(&wasm, &configs, 10, &NetOptions::new(0.1, 1000, 1000)).unwrap();
        assert!(r.all_expected, "{:?}", r.crc32);
        let want = run(&p, &split, &heat, 10).unwrap().values;
        assert!(r.field(&configs, p.len()).iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// issue #423: board::MAX_OWN is what split-actor holds: two boards of exactly MAX_OWN vertices run bit-exact.
    #[test]
    fn boards_of_max_own_vertices_run() {
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 64, ny: 64, r: 0.2, hot: [20, 40, 20, 40], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        let split = crate::Split { device: (0..p.len()).map(|v| v / crate::board::MAX_OWN).collect() };
        let peers: Vec<String> = (0..2).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let configs = board_configs(&heat, &split, 5, &peers, 1, Floats::Exact).unwrap();
        let r = run_boards(&wasm, &configs, 5, &NetOptions::new(0.0, 1000, 1000)).unwrap();
        assert!(r.all_expected, "{:?}", r.crc32);
    }

    /// issue #435: one shared channel. With no compute, latency or handling time, a step takes the channel time of
    /// all its messages: 6 per step for four boards in a row, 8 for a 2x2 split, 2 hops of 1 ms each.
    #[test]
    fn a_shared_channel_serialises_every_boards_messages() {
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 24, ny: 24, r: 0.2, hot: [8, 14, 6, 12], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        let peers: Vec<String> = (0..4).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let ch = SharedChannel { hops: 2, per_hop_us: 1000, bytes_per_s: 1e15, handle_us: 0 };
        let none = Schedule::default();
        let timing = Some(Timing { ns_per_instruction: 0.0 });
        let net = NetOptions::new(0.0, 0, 0);
        for (parts, per_step) in [([1usize, 4usize], 6u64), ([2, 2], 8)] {
            let split = rectangles([24, 24], parts);
            let configs = board_configs(&heat, &split, 20, &peers, 1, Floats::Exact).unwrap();
            let r = run_boards_on_channel(&wasm, &configs, 20, &net, &none, timing, Some(ch)).unwrap();
            assert!(r.all_expected);
            let want = run(&p, &split, &heat, 20).unwrap().values;
            assert!(r.field(&configs, p.len()).iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
            let sum = r.step_summary(100_000);
            assert_eq!(sum.median_step_us, per_step * 2000, "{parts:?}: {:?}", r.step_end_us);
            assert_eq!((sum.slow_steps, sum.resends), (0, 0));
        }
    }

    /// issue #486: radios that follow the devices' places. Four boards in a row exchange with their neighbours; with
    /// every neighbour in reach each message takes one hop and hops on different devices overlap, so a step is
    /// shorter than on one shared access point. Placing board 1 out of board 0's reach makes their messages go
    /// through board 2 (two hops) and the step longer. Out of reach altogether is refused. The bits never change.
    #[test]
    fn mesh_radios_follow_the_placement() {
        use crate::placement::Placement;
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 24, ny: 24, r: 0.2, hot: [8, 14, 6, 12], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        let peers: Vec<String> = (0..4).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let split = rectangles([24, 24], [1, 4]);
        let configs = board_configs(&heat, &split, 20, &peers, 1, Floats::Exact).unwrap();
        let none = Schedule::default();
        let timing = Some(Timing { ns_per_instruction: 0.0 });
        let net = NetOptions::new(0.0, 0, 0);
        let want = run(&p, &split, &heat, 20).unwrap().values;
        let place = |xs: [f64; 4], reach: f64| MeshRadio {
            placement: Placement { positions: xs.iter().map(|&x| [x, 0.0, 1.0]).collect(), zones: vec![0; 4], reach_m: reach },
            per_hop_us: 1000,
            bytes_per_s: 1e15,
            handle_us: 0,
        };
        let go = |radio: Radio| {
            let r = run_boards_on_radio(&wasm, &configs, 20, &net, &none, timing, Some(radio)).unwrap();
            assert!(r.all_expected);
            assert!(r.field(&configs, p.len()).iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
            r.step_summary(100_000).median_step_us
        };
        let shared = go(Radio::Shared(SharedChannel { hops: 2, per_hop_us: 1000, bytes_per_s: 1e15, handle_us: 0 }));
        let in_line = place([0.0, 2.0, 4.0, 6.0], 2.5);
        assert_eq!(in_line.path(0, 1), Some(vec![0, 1]));
        let near = go(Radio::Mesh(in_line));
        // board 1 stands beyond board 2: 0 -> 2 -> 1
        let far_one = place([0.0, 4.0, 2.0, 6.0], 2.5);
        assert_eq!(far_one.path(0, 1), Some(vec![0, 2, 1]));
        let far = go(Radio::Mesh(far_one));
        std::eprintln!("median step: shared {shared} us, mesh in line {near} us, mesh with two hops {far} us");
        assert!(near < shared, "mesh {near} us, shared {shared} us");
        assert!(far > near, "two hops {far} us, one hop {near} us");
        // out of reach altogether
        let apart = place([0.0, 5.0, 10.0, 15.0], 2.5);
        let e = run_boards_on_radio(&wasm, &configs, 20, &net, &none, timing, Some(Radio::Mesh(apart))).unwrap_err();
        assert!(matches!(e, BoardsError::Unreachable { .. }), "{e:?}");
        // the shared channel through either function gives the same timings
        let ch = SharedChannel::placeholder();
        let a = run_boards_on_channel(&wasm, &configs, 20, &net, &none, timing, Some(ch)).unwrap();
        let b = run_boards_on_radio(&wasm, &configs, 20, &net, &none, timing, Some(Radio::Shared(ch))).unwrap();
        assert_eq!(a.step_end_us, b.step_end_us);
    }

    /// issue #435: a lost message is sent again after the 100 ms timeout, so a few steps become slow and the mean
    /// step grows a lot while the median hardly moves; the bits do not change. Without a channel nothing else changes.
    #[test]
    fn losses_on_a_shared_channel_show_as_slow_steps() {
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 24, ny: 24, r: 0.2, hot: [8, 14, 6, 12], t_hot: 100.0, t_cold: 20.0 };
        let split = rectangles([24, 24], [1, 4]);
        let peers: Vec<String> = (0..4).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let configs = board_configs(&heat, &split, 60, &peers, 1, Floats::Exact).unwrap();
        let none = Schedule::default();
        let timing = Some(Timing { ns_per_instruction: 100.0 }); // a placeholder, as elsewhere
        let ch = SharedChannel::placeholder();
        let mut clean = NetOptions::new(0.0, 1000, 0);
        clean.resend_us = 100_000;
        let mut lossy = clean.clone();
        lossy.loss = 0.02;
        let a = run_boards_on_channel(&wasm, &configs, 60, &clean, &none, timing, Some(ch)).unwrap();
        let b = run_boards_on_channel(&wasm, &configs, 60, &lossy, &none, timing, Some(ch)).unwrap();
        assert_eq!(a.values, b.values);
        assert!(a.all_expected && b.all_expected);
        let (sa, sb) = (a.step_summary(100_000), b.step_summary(100_000));
        assert_eq!((sa.slow_steps, sa.resends), (0, 0), "{sa:?}");
        assert!(sb.resends > 0 && sb.slow_steps > 0 && sb.slow_steps as u64 <= sb.resends, "{sb:?}");
        // the median moves little (lost attempts still hold the channel), unlike the mean
        let mean = |r: &BoardsRun| *r.step_end_us.last().unwrap() as f64 / r.step_end_us.len() as f64;
        assert!((sb.median_step_us as f64) < 1.1 * sa.median_step_us as f64, "{sa:?} {sb:?}");
        assert!(mean(&b) > 1.5 * mean(&a), "{} {}", mean(&a), mean(&b));
        // the channel adds time: the same run without it is faster
        let plain = run_boards_timed(&wasm, &configs, 60, &clean, &none, timing).unwrap();
        assert!(plain.step_summary(100_000).median_step_us < sa.median_step_us);
        assert_eq!(plain.values, a.values);
    }

    /// issue #451: split_and_run_on_boards gives Multilevel the boards' limit of 4 neighbours (free it reaches 6 on
    /// 9 devices of a 41x41 grid, which board_configs would refuse), and drops Best candidates over it.
    #[test]
    fn the_one_call_keeps_the_boards_neighbour_limit() {
        use crate::board::{most_neighbours, MAX_LINKS};
        use crate::partition::{multilevel, MultilevelOptions};
        use crate::pipeline::{split_and_run_on_boards, Choice, Options};
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        let mut d = Devices::default();
        for _ in 0..9 {
            d.devices.push(Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
        }
        for a in 0..9 {
            for b in a + 1..9 {
                d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        let free = multilevel(&p, &d, MultilevelOptions::default());
        assert!(most_neighbours(&p, &free) > MAX_LINKS, "the case needs the limit");
        assert!(board_configs(&heat, &free, 10, &(0..9).map(|i| format!("<idx {i}>")).collect::<Vec<_>>(), 1, Floats::Exact).is_err());
        let mut opts = Options::new(Choice::Multilevel(MultilevelOptions::default()));
        opts.network = Some(NetOptions::new(0.1, 1000, 1000));
        let on = split_and_run_on_boards(&p, &d, &heat, 10, &opts, &wasm).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(most_neighbours(&p, &on.outcome.split) <= MAX_LINKS);
        assert!(on.boards.all_expected && on.outcome.bit_exact);
        // Best: the over-limit candidate is dropped even where the cost model would rank it first
        let rect = rectangles([41, 41], [3, 3]);
        let opts = Options::new(Choice::Best(std::vec![free.clone(), rect.clone()]));
        let on = split_and_run_on_boards(&p, &d, &heat, 10, &opts, &wasm).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(on.outcome.split, rect);
    }

    /// issue #457: Choice::Auto picks the cost model's fastest of the caller's shapes and the general partitioners;
    /// on the boards only those within the 4 neighbours, and the run is bit-exact on simulated boards.
    #[test]
    fn auto_picks_the_fastest_and_keeps_the_boards_limit() {
        use crate::board::{most_neighbours, MAX_LINKS};
        use crate::partition::{greedy, multilevel, GreedyOptions, MultilevelOptions};
        use crate::pipeline::{split_and_run, split_and_run_on_boards, Choice, Options};
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [15, 26, 12, 20], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        let mut d = Devices::default();
        for _ in 0..9 {
            d.devices.push(Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
        }
        for a in 0..9 {
            for b in a + 1..9 {
                d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        let rect = rectangles([41, 41], [3, 3]);
        // on the PC: the fastest of everything by the cost model
        let out = split_and_run(&p, &d, &heat, 10, &Options::new(Choice::Auto(std::vec![rect.clone()]))).unwrap();
        let g4 = GreedyOptions { max_neighbours: Some(MAX_LINKS), ..GreedyOptions::default() };
        let m4 = MultilevelOptions { max_neighbours: Some(MAX_LINKS), ..MultilevelOptions::default() };
        let all = [
            rect.clone(),
            greedy(&p, &d, GreedyOptions::default()),
            greedy(&p, &d, g4),
            multilevel(&p, &d, MultilevelOptions::default()),
            multilevel(&p, &d, m4),
        ];
        let fastest = all.iter().map(|s| crate::evaluate(&p, &d, s).step_s).fold(f64::INFINITY, f64::min);
        assert_eq!(out.report.step_s, fastest);
        assert_eq!(out.candidates.len(), 5);
        assert!(out.bit_exact);
        // on the boards: within the limit, bit-exact, every checksum as expected
        let mut opts = Options::new(Choice::Auto(std::vec![rect]));
        opts.network = Some(NetOptions::new(0.1, 1000, 1000));
        let on = split_and_run_on_boards(&p, &d, &heat, 10, &opts, &wasm).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(most_neighbours(&p, &on.outcome.split) <= MAX_LINKS);
        assert!(on.boards.all_expected && on.outcome.bit_exact);
        assert_eq!(on.outcome.candidates.len(), 3, "the rectangles and the two limited general splits");
    }

    /// issue #461: boards in lockstep drift apart by at most one step per hop, and an uneven split makes the fast
    /// boards wait, which shows as the age of the values they use; the bits do not change.
    #[test]
    fn step_skew_and_value_age() {
        use crate::partition::weighted_runs;
        let Some(wasm) = wasm() else {
            std::eprintln!("split_actor.wasm not built: skipped");
            return;
        };
        let heat = HeatGrid { nx: 24, ny: 40, r: 0.2, hot: [8, 14, 10, 20], t_hot: 100.0, t_cold: 20.0 };
        let peers: Vec<String> = (0..4).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let rows = |w: &[f64]| {
            let mut device = Vec::new();
            for (d, &(_, r)) in weighted_runs(40, w).iter().enumerate() {
                device.extend(std::iter::repeat_n(d, r * 24));
            }
            crate::Split { device }
        };
        // (so that a step takes longer than a message, which the ages show only then)
        let timing = Some(Timing { ns_per_instruction: 200.0 });
        let net = NetOptions::new(0.0, 500, 0);
        let none = Schedule::default();
        let mut ages = Vec::new();
        for w in [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 3.0]] {
            let split = rows(&w);
            let configs = board_configs(&heat, &split, 40, &peers, 1, Floats::Exact).unwrap();
            let r = run_boards_timed(&wasm, &configs, 40, &net, &none, timing).unwrap();
            assert!(r.all_expected);
            assert_eq!(r.values, run_boards(&wasm, &configs, 40, &net).unwrap().values);
            let d = r.delay_summary(&configs);
            std::println!("{w:?}: {d:?}");
            assert!(d.max_neighbour_skew <= 1, "{d:?}");
            assert!(d.max_skew <= 3, "a chain of 4 boards: at most 3 hops, {d:?}");
            ages.push(d.median_value_age_us);
        }
        // with the last board three times as loaded, its neighbours' values wait longer before they are used
        assert!(ages[1] > ages[0], "{ages:?}");
    }
}
