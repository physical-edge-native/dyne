//! lbm-actor: one device's cells of a split lattice Boltzmann problem (`dyne-split`'s built-in `lbm` in three
//! dimensions: nineteen populations per cell; with the feature `plane` in two: nine, issue #680), as a WebAssembly solver on the interface of `split-actor`
//! (`dyne_wire::abi::field2d`), so the same hosts run it (issue #561).
//!
//! # Configuration (`dyne_cfg(key, value)`, before `dyne_init2d`)
//!
//! The keys of `split-actor` (`dyne_wire::abi::split`): [`CFG_MODEL`] ([`MODEL_LBM`] or [`MODEL_LBM_SINGLE`]), the grid
//! ([`CFG_NX`], [`CFG_NY`], [`CFG_NZ`]), [`CFG_BOUNDARY`] (0 walls that populations bounce back from, 2 periodic),
//! [`CFG_R`] (here `omega = 1/tau`), the lists of cells ([`CFG_OWN`], [`CFG_SEND`], [`CFG_RECV`] and their runs) and one
//! [`CFG_INIT`] per own cell: its density at the start, at rest. New: [`CFG_SUBSTEPS`].
//!
//! # Steps
//!
//! A border cell travels as its nineteen populations, and a message holds at most [`LBM_CELLS_PER_MESSAGE`] cells. So one step of the
//! method is [`CFG_SUBSTEPS`] calls of `dyne_step`, the same number on every device: before each, every link carries
//! the next [`LBM_CELLS_PER_MESSAGE`] cells of its list (none, when the list has ended), and the last one computes. `dyne_get`
//! gives the populations: `19·k + i` is population `i` of the `k`-th own cell.
//!
//! # Bit-exactness
//!
//! What travels are the populations before the collision, and the receiver collides them itself, as in
//! `dyne_split::builtin_run`. The collision is `flow3d-core`'s, shared with that run, and streaming only copies.
//!
//! `no_std`, static memory. Written by an AI assistant (Claude Code), 2026-12-28.
#![cfg_attr(target_arch = "wasm32", no_std)]

use dyne_wire as wire;
use dyne_wire::abi::field2d::*;
use dyne_wire::abi::split::*;
use flow3d_core::opp;
use scheme::{C, PIECE, Q, WIDE, SINGLE};

/// The most cells one device runs, and the most it receives over all its links, of this build.
const SIZE: (usize, usize) = match (cfg!(feature = "plane"), cfg!(feature = "small"), cfg!(feature = "medium")) {
    (false, true, _) => (96, 96),
    (false, _, true) => (256, 192),
    (false, ..) => (640, 256),
    (true, true, _) => (192, 128),
    (true, _, true) => (512, 256),
    (true, ..) => (1280, 384),
};
/// Most cells one device runs.
pub const CELLS_MAX: usize = SIZE.0;
/// Most cells one device receives, over all its links.
pub const GHOSTS_MAX: usize = SIZE.1;

/// Most cells in the list of one link (as many as `split-actor`'s).
const LINK_MAX: usize = 170;
/// Nineteen directions on a 3D grid. [`PIECE`]: cells in one message, within the 170 values of one datagram of `node-esp32`.
#[cfg(not(feature = "plane"))]
mod scheme {
    pub use dyne_wire::abi::split::{LBM_CELLS_PER_MESSAGE as PIECE, MODEL_LBM as WIDE, MODEL_LBM_SINGLE as SINGLE};
    pub use flow3d_core::{C, Q};

    pub fn at_rest(single: bool, rho: f64, cell: &mut [f64; Q]) {
        if single {
            *cell = flow3d_core::single::equilibrium(rho as f32, [0.0; 3]).map(f64::from);
        } else {
            flow3d_core::equilibrium(rho, [0.0; 3], cell);
        }
    }

    pub fn collide(single: bool, f: &[f64; Q], omega: f64) -> [f64; Q] {
        let mut out = [0.0; Q];
        if single {
            out = flow3d_core::single::post_collision(&f.map(|x| x as f32), omega as f32).map(f64::from);
        } else {
            flow3d_core::post_collision(flow3d_core::Cell::Fluid, f, omega, [0.0; 3], &mut out);
        }
        out
    }
}

/// Nine directions on a 2D grid.
#[cfg(feature = "plane")]
mod scheme {
    pub use dyne_wire::abi::split::{LBM_PLANE_CELLS_PER_MESSAGE as PIECE, MODEL_LBM_PLANE as WIDE, MODEL_LBM_PLANE_SINGLE as SINGLE};
    pub use flow3d_core::d2q9::{C, Q};
    use flow3d_core::d2q9;

    pub fn at_rest(single: bool, rho: f64, cell: &mut [f64; Q]) {
        if single {
            let mut e = [0.0f32; Q];
            d2q9::single::equilibrium(rho as f32, [0.0; 3], &mut e);
            *cell = e.map(f64::from);
        } else {
            d2q9::equilibrium(rho, [0.0; 3], cell);
        }
    }

    pub fn collide(single: bool, f: &[f64; Q], omega: f64) -> [f64; Q] {
        if single {
            let mut out = [0.0f32; Q];
            d2q9::single::post_collision(&f.map(|x| x as f32), omega as f32, &mut out);
            out.map(f64::from)
        } else {
            let mut out = [0.0; Q];
            d2q9::post_collision(f, omega, &mut out);
            out
        }
    }
}

/// Most cells sent, over all links (a cell that two neighbours read counts twice).
const SENT_MAX: usize = 2 * GHOSTS_MAX;
/// The work area for messages: per link frame 4 + header 24 + count 8 + 8 per value, and the end mark.
const SCRATCH_CAP: usize = LINKS_MAX * (4 + 24 + 8 + 8 * Q * PIECE) + 4;

/// The cells of every link, link after link in one array of `N` (issue #594): the room is shared, so a part may have many
/// links with few cells or few with many.
struct Lists<const N: usize> {
    at: [u16; LINKS_MAX + 1],
    cells: [u32; N],
    /// Entries given that had no room, and that made a list longer than one message holds
    refused: bool,
}

impl<const N: usize> Lists<N> {
    const NEW: Self = Lists { at: [0; LINKS_MAX + 1], cells: [0; N], refused: false };

    fn range(&self, f: usize) -> core::ops::Range<usize> {
        self.at[f] as usize..self.at[f + 1] as usize
    }

    fn of(&self, f: usize) -> &[u32] {
        &self.cells[self.range(f)]
    }

    /// Appends to link `f`'s list. The links may be given in any order: what stands behind moves on.
    fn push(&mut self, f: usize, v: u32) {
        let (end, all) = (self.at[f + 1] as usize, self.at[LINKS_MAX] as usize);
        if all >= N || end - self.at[f] as usize >= LINK_MAX {
            self.refused = true;
            return;
        }
        self.cells.copy_within(end..all, end + 1);
        self.cells[end] = v;
        for at in &mut self.at[f + 1..] {
            *at += 1;
        }
    }

    fn clear(&mut self) {
        (self.at, self.refused) = ([0; LINKS_MAX + 1], false);
    }
}

struct State {
    model: u32,
    n: [usize; 3],
    boundary: u32,
    omega: f64,
    substeps: u64,
    bits_hi: u64,
    own: [u32; CELLS_MAX],
    n_own: usize,
    n_init: usize,
    send: Lists<SENT_MAX>,
    recv: Lists<GHOSTS_MAX>,
    kind: [u32; LINKS_MAX],
    param: [u64; LINKS_MAX],
    /// Before the collision, between steps
    f: [[f64; Q]; CELLS_MAX],
    next: [[f64; Q]; CELLS_MAX],
    /// What arrived, after the collision; in the order of `recv`
    ghost: [[f64; Q]; GHOSTS_MAX],
    got: [bool; LINKS_MAX],
    ready: bool,
    stepped: bool,
    /// Calls of `dyne_step`
    step: u64,
    rejected: u64,
    scratch: [u8; SCRATCH_CAP],
}

static mut S: State = State {
    model: 0,
    n: [0; 3],
    boundary: 0,
    omega: 0.0,
    substeps: 0,
    bits_hi: 0,
    own: [0; CELLS_MAX],
    n_own: 0,
    n_init: 0,
    send: Lists::NEW,
    recv: Lists::NEW,
    kind: [BC_DIRICHLET; LINKS_MAX],
    param: [0; LINKS_MAX],
    f: [[0.0; Q]; CELLS_MAX],
    next: [[0.0; Q]; CELLS_MAX],
    ghost: [[0.0; Q]; GHOSTS_MAX],
    got: [false; LINKS_MAX],
    ready: false,
    stepped: false,
    step: 0,
    rejected: 0,
    scratch: [0; SCRATCH_CAP],
};

fn state() -> &'static mut State {
    // SAFETY: a module has one thread, and no export calls another
    unsafe { &mut *core::ptr::addr_of_mut!(S) }
}

/// Appends `v` to a list of `n` entries. One too many is counted and not kept, and `init` refuses the list.
fn push(list: &mut [u32], n: &mut usize, v: u32) {
    if let Some(x) = list.get_mut(*n) {
        *x = v;
    }
    *n = n.saturating_add(1);
}

/// The part of a list of `n` cells that call `substep` of a step carries.
fn piece(n: usize, substep: usize) -> core::ops::Range<usize> {
    let from = substep.saturating_mul(PIECE).min(n);
    from..(from + PIECE).min(n)
}

fn increasing(xs: &[u32]) -> bool {
    xs.windows(2).all(|w| w[0] < w[1])
}

impl State {
    fn cfg(&mut self, key: u32, value: f64) {
        if key == CFG_BITS_HI {
            self.bits_hi = value as u64 & 0xFFFF_FFFF;
            return;
        }
        if (CFG_EXACT..CFG_EXACT + 4096).contains(&key) {
            let bits = (self.bits_hi << 32) | (value as u64 & 0xFFFF_FFFF);
            return self.cfg(key - CFG_EXACT, f64::from_bits(bits));
        }
        self.ready = false;
        let v = value as u32;
        let (first, len) = (value as u64 % RUN_SCALE as u64, value as u64 / RUN_SCALE as u64);
        let run = (first..first + len).map(|x| x as u32);
        match key {
            CFG_MODEL => self.model = v,
            CFG_NX => self.n[0] = v as usize,
            CFG_NY => self.n[1] = v as usize,
            CFG_NZ => self.n[2] = v as usize,
            CFG_BOUNDARY => self.boundary = v,
            CFG_R => self.omega = value,
            CFG_SUBSTEPS => self.substeps = v as u64,
            // the density waits in the cell's first population until `init`
            CFG_INIT => {
                if let Some(cell) = self.f.get_mut(self.n_init) {
                    cell[0] = value;
                }
                self.n_init = self.n_init.saturating_add(1);
            }
            CFG_INIT_REPEAT => {
                let last = self.n_init.checked_sub(1).and_then(|k| self.f.get(k)).map(|cell| cell[0]);
                match last {
                    Some(rho) if v as usize <= CELLS_MAX - self.n_init.min(CELLS_MAX) => {
                        for cell in &mut self.f[self.n_init..self.n_init + v as usize] {
                            cell[0] = rho;
                        }
                        self.n_init += v as usize;
                    }
                    _ => self.n_init = CELLS_MAX + 1, // malformed: refused by `init`
                }
            }
            CFG_OWN => push(&mut self.own, &mut self.n_own, v),
            CFG_OWN_RUN => run.for_each(|x| push(&mut self.own, &mut self.n_own, x)),
            CFG_CLEAR => {
                (self.n_own, self.n_init) = (0, 0);
                self.send.clear();
                self.recv.clear();
            }
            k => {
                for f in 0..LINKS_MAX {
                    let face = f as u32;
                    if k == CFG_SEND + face {
                        self.send.push(f, v);
                    } else if k == CFG_RECV + face {
                        self.recv.push(f, v);
                    } else if k == CFG_SEND_RUN + face {
                        run.clone().for_each(|x| self.send.push(f, x));
                    } else if k == CFG_RECV_RUN + face {
                        run.clone().for_each(|x| self.recv.push(f, x));
                    }
                }
            }
        }
    }

    fn init(&mut self) -> i32 {
        (self.ready, self.stepped, self.step, self.got) = (false, false, 0, [false; LINKS_MAX]);
        if !(self.model == WIDE || self.model == SINGLE) || (cfg!(feature = "plane") && self.n[2] != 1) || self.n.contains(&0) || !(self.boundary == 0 || self.boundary == 2) || self.substeps == 0 {
            return -2;
        }
        if self.n_own > CELLS_MAX || self.send.refused || self.recv.refused {
            return -1;
        }
        let cells = self.n[0] * self.n[1] * self.n[2];
        let own = &self.own[..self.n_own];
        if self.n_init != self.n_own || !increasing(own) || own.iter().any(|&v| v as usize >= cells) {
            return INIT_BAD_PLAN;
        }
        for f in 0..LINKS_MAX {
            let (s, r) = (self.send.of(f), self.recv.of(f));
            let link = self.kind[f] == BC_INTERFACE;
            let long = s.len().max(r.len()).div_ceil(PIECE) as u64 > self.substeps;
            if (!link && !(s.is_empty() && r.is_empty())) || long || !increasing(s) || !increasing(r) {
                return INIT_BAD_PLAN;
            }
            if s.iter().any(|v| own.binary_search(v).is_err()) || r.iter().any(|v| own.binary_search(v).is_ok() || *v as usize >= cells) {
                return INIT_BAD_PLAN;
            }
        }
        for cell in &mut self.f[..self.n_own] {
            let rho = cell[0];
            scheme::at_rest(self.model == SINGLE, rho, cell);
        }
        // (the densities are gone: another start needs them again)
        self.n_init = 0;
        self.ready = true;
        0
    }

    /// The cell's populations after the collision.
    fn collide(&self, f: &[f64; Q]) -> [f64; Q] {
        scheme::collide(self.model == SINGLE, f, self.omega)
    }

    /// Which call of its step the next `dyne_step` is.
    fn substep(&self) -> usize {
        // (0 sub-steps only before `init`)
        (self.step % self.substeps.max(1)) as usize
    }

    fn outbox_read(&mut self, cap: usize) -> usize {
        let cap = cap.min(SCRATCH_CAP);
        let mut used = 0usize;
        let mut band = [0u8; 8 * Q * PIECE];
        for f in 0..LINKS_MAX {
            if !self.ready || self.kind[f] != BC_INTERFACE {
                continue;
            }
            let mut n = 0;
            let list = self.send.of(f);
            for &v in &list[piece(list.len(), self.substep())] {
                let k = self.own[..self.n_own].binary_search(&v).unwrap_or(0);
                for x in self.f[k] {
                    band[8 * n..8 * n + 8].copy_from_slice(&x.to_bits().to_le_bytes());
                    n += 1;
                }
            }
            let hdr = wire::Header { kind: wire::KIND_IFACE_BAND, quantity: wire::QTY_NONE, src: self.param[f] as u32, step: self.step, t_us: 0 };
            let payload = wire::Payload::IfaceBand { data: &band[..8 * n], count: n as u32, per_point: 1 };
            let mut w = wire::MailboxWriter::new(&mut self.scratch[used..cap]);
            let _ = w.push(&hdr, &payload);
            used += w.used();
        }
        if used + 4 <= cap {
            self.scratch[used..used + 4].copy_from_slice(&0u32.to_le_bytes());
        }
        used
    }

    fn inbox_write(&mut self, len: usize) -> i32 {
        let mut result = INBOX_OK;
        let mut pos = 0usize;
        while pos + 4 <= len {
            let mlen = u32::from_le_bytes([self.scratch[pos], self.scratch[pos + 1], self.scratch[pos + 2], self.scratch[pos + 3]]) as usize;
            if mlen == 0 {
                break;
            }
            pos += 4;
            if mlen > len - pos {
                return INBOX_MALFORMED;
            }
            let raw = pos..pos + mlen;
            pos += mlen;
            let (hdr, payload) = match wire::decode(&self.scratch[raw]) {
                Ok((h, p, used)) if used == mlen => (h, p),
                _ => return INBOX_MALFORMED,
            };
            let face = (0..LINKS_MAX).find(|&f| self.kind[f] == BC_INTERFACE && self.param[f] as u32 == hdr.src);
            let (Some(f), true, wire::Payload::IfaceBand { data, count, per_point: 1 }) = (face, self.ready && hdr.step == self.step, payload) else {
                self.rejected += 1;
                result = INBOX_REJECTED;
                continue;
            };
            let cells = piece(self.recv.of(f).len(), self.substep());
            if count as usize != Q * cells.len() {
                self.rejected += 1;
                result = INBOX_REJECTED;
                continue;
            }
            let mut arrived = [[0.0; Q]; PIECE];
            for (k, x) in arrived.iter_mut().flatten().take(count as usize).enumerate() {
                *x = wire::band_get(data, k);
            }
            let at = self.recv.range(f).start;
            for (k, cell) in cells.zip(&arrived) {
                self.ghost[at + k] = self.collide(cell);
            }
            self.got[f] = true;
        }
        result
    }

    /// The populations of cell `v` after the collision: own, or received. (`init` checks that no cell is both.)
    fn collided(&self, v: usize) -> Option<&[f64; Q]> {
        if let Ok(k) = self.own[..self.n_own].binary_search(&(v as u32)) {
            return self.f.get(k);
        }
        (0..LINKS_MAX).find_map(|f| self.recv.of(f).binary_search(&(v as u32)).ok().and_then(|k| self.ghost.get(self.recv.range(f).start + k)))
    }

    /// The cell `v - c` for the lattice velocity `c`; `None` beyond a wall.
    fn upstream(&self, v: usize, c: [i32; 3]) -> Option<usize> {
        let at = [v % self.n[0], v / self.n[0] % self.n[1], v / (self.n[0] * self.n[1])];
        let mut q = [0usize; 3];
        for a in 0..3 {
            let (x, n) = (at[a] as i64 - c[a] as i64, self.n[a] as i64);
            if self.boundary != 2 && (x < 0 || x >= n) {
                return None;
            }
            q[a] = x.rem_euclid(n) as usize;
        }
        Some(q[0] + self.n[0] * (q[1] + self.n[1] * q[2]))
    }

    fn step(&mut self) -> i32 {
        if !self.ready {
            return STEP_MISSING_GHOST;
        }
        let missing = (0..LINKS_MAX).any(|f| self.kind[f] == BC_INTERFACE && !self.got[f]);
        if self.substep() as u64 + 1 == self.substeps {
            for k in 0..self.n_own {
                self.f[k] = self.collide(&self.f[k]);
            }
            for k in 0..self.n_own {
                let v = self.own[k] as usize;
                for i in 0..Q {
                    self.next[k][i] = match self.upstream(v, C[i]) {
                        Some(w) => self.collided(w).map_or(f64::NAN, |pop| pop[i]),
                        // it comes back from the wall
                        None => self.f[k][opp(i)],
                    };
                }
            }
            self.f[..self.n_own].copy_from_slice(&self.next[..self.n_own]);
        }
        self.got = [false; LINKS_MAX];
        self.step += 1;
        self.stepped = true;
        if missing { STEP_MISSING_GHOST } else { STEP_OK }
    }
}

// ---------- WebAssembly exports (the 2D solver interface) ----------

/// Configuration pair (see the module documentation).
#[no_mangle]
pub extern "C" fn dyne_cfg(key: u32, value: f64) {
    state().cfg(key, value)
}

/// One face: `BC_INTERFACE` with the link id for each neighbouring device; other faces are unused.
#[no_mangle]
pub extern "C" fn dyne_set_face(face: u32, kind: u32, param: u64) {
    let s = state();
    if (face as usize) < LINKS_MAX {
        (s.kind[face as usize], s.param[face as usize]) = (kind, param);
        s.ready = false;
    }
}

/// The most links this solver takes (issue #594): more than the four of a solver without this export.
#[no_mangle]
pub extern "C" fn dyne_max_links() -> u32 {
    LINKS_MAX as u32
}

/// Checks the plan and sets the start. 0 = ready, −1 = too many cells, received cells or cells on a link, −2 = a model,
/// grid or boundary this solver does not compute, [`INIT_BAD_PLAN`]. The arguments are not used.
#[no_mangle]
pub extern "C" fn dyne_init2d(_nx: u32, _ny: u32, _ix0: u32, _iy0: u32, _h: f64, _alpha: f64, _dt: f64) -> i32 {
    state().init()
}

#[no_mangle]
pub extern "C" fn dyne_msg_buf() -> u32 {
    core::ptr::addr_of!(state().scratch) as usize as u32
}

#[no_mangle]
pub extern "C" fn dyne_msg_cap() -> u32 {
    SCRATCH_CAP as u32
}

/// One `KIND_IFACE_BAND` message per link, with the next cells of its list.
#[no_mangle]
pub extern "C" fn dyne_outbox_read(ptr: u32, cap: u32) -> u32 {
    let s = state();
    if ptr != core::ptr::addr_of!(s.scratch) as usize as u32 {
        return 0;
    }
    s.outbox_read(cap as usize) as u32
}

/// Messages from the neighbours; returns `INBOX_*`.
#[no_mangle]
pub extern "C" fn dyne_inbox_write(ptr: u32, len: u32) -> i32 {
    let s = state();
    if ptr != core::ptr::addr_of!(s.scratch) as usize as u32 || len as usize > SCRATCH_CAP {
        return INBOX_MALFORMED;
    }
    s.inbox_write(len as usize)
}

/// One of the [`CFG_SUBSTEPS`] calls of a step; `STEP_MISSING_GHOST` if a link's message had not arrived (what it
/// brought last is used).
#[no_mangle]
pub extern "C" fn dyne_step() -> i32 {
    state().step()
}

/// Sets the number of the next call for a device that joins a run, as in `split-actor`; it must begin a step.
#[no_mangle]
pub extern "C" fn dyne_set_step(step: u64) -> i32 {
    let s = state();
    if !s.ready || s.stepped || step % s.substeps != 0 {
        return -1;
    }
    s.step = step;
    0
}

/// Number of values: nineteen per own cell, or nine.
#[no_mangle]
pub extern "C" fn dyne_len() -> u32 {
    (Q * state().n_own) as u32
}

/// Population `k % Q` of the `k / Q`-th own cell (in increasing order).
#[no_mangle]
pub extern "C" fn dyne_get(k: u32) -> f64 {
    let s = state();
    if (k as usize) < Q * s.n_own {
        s.f[k as usize / Q][k as usize % Q]
    } else {
        f64::NAN
    }
}

/// Calls of `dyne_step` done.
#[no_mangle]
pub extern "C" fn dyne_steps_done() -> u64 {
    state().step
}

/// Messages rejected (wrong link, step or count).
#[no_mangle]
pub extern "C" fn dyne_rejected() -> u64 {
    state().rejected
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}
