//! flow3d-actor: one board's region of the room's 3D airflow (G1 condition P4, issue #539 part 2b), as a WebAssembly
//! solver that speaks Dyne's 2D solver interface (`dyne_wire::abi::field2d`), so the hosts of `split-actor` and the
//! boards' firmware drive it the same way.
//!
//! # Configuration (`dyne_cfg(key, value)`, before `dyne_init2d`)
//!
//! The grid ([`CFG_NX`], [`CFG_NY`], [`CFG_NZ`]), the split in the floor plane ([`CFG_PX`], [`CFG_PY`]; one region
//! along z), this board's region index ([`CFG_INDEX`], x fastest), the relaxation time [`CFG_TAU`], the inlet's
//! downward speed [`CFG_INLET_SPEED`], and the firmware steps per phase ([`CFG_SUBSTEPS_X`], [`CFG_SUBSTEPS_Y`]; the
//! same on every board). The board derives everything else, including its send and receive lists, from these
//! (`flow3d_core::board::build`); the lists are too long for a configuration message.
//!
//! Any of these values can be given exactly as the two 32-bit halves of its `f64` bits: [`CFG_BITS_HI`] with the high
//! half, then [`CFG_EXACT`] `+ key` with the low half (as in `split-actor`; issue #549). So the firmware's decimal
//! parsing cannot change `tau` or the speed.
//!
//! Each neighbouring board is one face, set with `dyne_set_face(face, BC_INTERFACE, link id)`. With the keys
//! [`CFG_LINK`] `+ d` the solver finds each direction's face by its link id, so the faces can come in any order;
//! without them face 0 (west) is the lower neighbour along x, 1 (east) the upper one, 2 (south) the lower neighbour
//! along y, 3 (north) the upper one.
//!
//! # Steps
//!
//! One airflow step is `CFG_SUBSTEPS_X + CFG_SUBSTEPS_Y` firmware steps (`dyne_step` calls). In each, the outbox holds
//! one `KIND_IFACE_BAND` message per face. In the x sub-steps the x faces carry the next piece of at most
//! [`LINK_MAX`] values of their list (the other faces carry none), then the same for y. The collision runs before the
//! first sub-step's outbox, and the streaming in the last sub-step's `dyne_step`. A message is accepted only for its
//! face's link id, the current firmware step and the expected count, as in `split-actor`. Between airflow steps,
//! `dyne_get` reads the region's populations.
//!
//! # Bit-exactness
//!
//! The arithmetic is `flow3d-core`'s, shared with `dyne_native::flow3d`, and the exchange only copies values, so the
//! boards together give the PC's bits. The test runs the built `.wasm` on several simulated boards and compares with
//! `flow3d::run` on one region.
//!
//! `no_std`, static memory. Written by an AI assistant (Claude Code), 2026-12-26.
#![cfg_attr(target_arch = "wasm32", no_std)]

use dyne_wire as wire;
use dyne_wire::abi::field2d::*;
pub use dyne_wire::abi::split::{CFG_BITS_HI, CFG_EXACT};
use flow3d_core::board::{self, Room, Spans, CARRY};
use flow3d_core::Q;

/// Configuration key: cells along x.
pub const CFG_NX: u32 = 0;
/// Configuration key: cells along y.
pub const CFG_NY: u32 = 1;
/// Configuration key: cells along z.
pub const CFG_NZ: u32 = 2;
/// Configuration key: regions along x.
pub const CFG_PX: u32 = 3;
/// Configuration key: regions along y.
pub const CFG_PY: u32 = 4;
/// Configuration key: this board's region index (x fastest).
pub const CFG_INDEX: u32 = 5;
/// Configuration key: the BGK relaxation time.
pub const CFG_TAU: u32 = 6;
/// Configuration key: the inlet's downward speed (the inlet velocity is `(0, 0, −speed)`).
pub const CFG_INLET_SPEED: u32 = 7;
/// Configuration key: firmware steps of the x phase per airflow step.
pub const CFG_SUBSTEPS_X: u32 = 8;
/// Configuration key: firmware steps of the y phase per airflow step.
pub const CFG_SUBSTEPS_Y: u32 = 9;
/// Configuration key: the link id of the lower neighbour along x; `+ 1` the upper one along x, `+ 2` and `+ 3` the
/// lower and upper ones along y (issue #543). Optional: the firmware and `dyne_split::boards_sim` number faces in the
/// order of a board's links, so these tell the solver which face is which direction. Without them, face `l` is
/// direction `l` (0 = west, 1 = east, 2 = south, 3 = north).
pub const CFG_LINK: u32 = 10;

/// `dyne_init2d` result: the region has more cells than [`CELLS_MAX`] or a list does not fit.
pub const INIT_TOO_LARGE: i32 = -1;
/// `dyne_init2d` result: the grid or the split is invalid (a split along z, a missing value).
pub const INIT_BAD_ROOM: i32 = -2;
/// `dyne_init2d` result: a neighbouring region has no `BC_INTERFACE` face, or a list needs more sub-steps than given.
pub const INIT_BAD_LINKS: i32 = -3;

/// Most cells of a region: a 4 × 4 or 8 × 2 split of the coarse room (32 × 16 × 12) has 384. Sized so the device
/// build (8 KiB stack) takes 3 pages of 64 KiB; 512 would take 4.
pub const CELLS_MAX: usize = 384;
/// Most values in one message: what `node-esp32` carries in one datagram (`MAX_LINK_VALUES` in `dyne_split::board`).
pub const LINK_MAX: usize = 170;
/// Most entries of the send list and of the receive list (and values pulled from outside the region).
pub const LIST_MAX: usize = 2048;
/// Most carry slots (values passed on for a diagonal neighbour).
pub const CARRY_MAX: usize = 256;
const F_LEN: usize = CELLS_MAX * Q;
/// The work area for messages: 4 faces × (frame 4 + header 24 + count 8 + 8 per value), and the end mark.
const SCRATCH_CAP: usize = 4 * (4 + 24 + 8 + 8 * LINK_MAX) + 4;

pub struct State {
    cfg: [f64; 14],
    /// Which configuration keys were set (bit per key).
    cfg_set: u32,
    /// The high 32 bits of the next exact value ([`CFG_BITS_HI`]).
    bits_hi: u64,
    room: Room,
    index: usize,
    cells: usize,
    substeps: [usize; 2],
    kind: [u32; 4],
    param: [u64; 4],
    /// The face of each direction (x−, x+, y−, y+) that has a neighbour, or 4 for none.
    dir_face: [usize; 4],
    got: [bool; 4],
    ready: bool,
    collided: bool,
    cur: usize,
    fw_step: u64,
    rejected: u64,
    spans: Spans,
    f: [[f64; F_LEN]; 2],
    send: [u32; LIST_MAX],
    recv: [u32; LIST_MAX],
    carry_t: [u32; 2 * CARRY_MAX],
    recv_v: [f64; LIST_MAX],
    carry: [f64; CARRY_MAX],
    scratch: [u8; SCRATCH_CAP],
}

// All zero, so the state takes no space in the .wasm file (no data segment).
static mut STATE: State = State {
    cfg: [0.0; 14],
    cfg_set: 0,
    bits_hi: 0,
    room: Room {
        n: [0; 3],
        parts: [0; 3],
        tau: 0.0,
        inlet: [0.0; 3],
        force: [0.0; 3],
    },
    index: 0,
    cells: 0,
    substeps: [0; 2],
    kind: [BC_DIRICHLET; 4],
    param: [0; 4],
    dir_face: [0; 4],
    got: [false; 4],
    ready: false,
    collided: false,
    cur: 0,
    fw_step: 0,
    rejected: 0,
    spans: Spans {
        send: [(0, 0); board::LINKS],
        recv: [(0, 0); board::LINKS],
        needs: 0,
        carry: 0,
    },
    f: [[0.0; F_LEN]; 2],
    send: [0; LIST_MAX],
    recv: [0; LIST_MAX],
    carry_t: [0; 2 * CARRY_MAX],
    recv_v: [0.0; LIST_MAX],
    carry: [0.0; CARRY_MAX],
    scratch: [0; SCRATCH_CAP],
};

fn state() -> &'static mut State {
    // SAFETY: the solver runs on one thread; the host calls one export at a time.
    unsafe { &mut *core::ptr::addr_of_mut!(STATE) }
}

/// A non-negative integer from a configuration value, or None.
fn int(v: f64) -> Option<usize> {
    if v.is_finite() && v >= 0.0 && v == (v as u64) as f64 {
        Some(v as usize)
    } else {
        None
    }
}

impl State {
    /// The phase (0 = x, 1 = y) and the piece of the current firmware step.
    fn sub(&self) -> (usize, usize) {
        let k = self.substeps[0] + self.substeps[1];
        let s = (self.fw_step % k as u64) as usize;
        if s < self.substeps[0] {
            (0, s)
        } else {
            (1, s - self.substeps[0])
        }
    }

    /// The range, in the list `(start, len)` of face `l`, of the piece sent or received in the current firmware step.
    fn piece(&self, span: (usize, usize), l: usize) -> (usize, usize) {
        let (phase, piece) = self.sub();
        if l / 2 != phase {
            return (span.0, 0);
        }
        let from = (piece * LINK_MAX).min(span.1);
        let to = ((piece + 1) * LINK_MAX).min(span.1);
        (span.0 + from, to - from)
    }

    fn init(&mut self) -> i32 {
        self.ready = false;
        if self.cfg_set & ((1 << 10) - 1) != (1 << 10) - 1 {
            return INIT_BAD_ROOM;
        }
        let c = self.cfg;
        let (Some(nx), Some(ny), Some(nz), Some(px), Some(py), Some(j), Some(kx), Some(ky)) = (
            int(c[CFG_NX as usize]),
            int(c[CFG_NY as usize]),
            int(c[CFG_NZ as usize]),
            int(c[CFG_PX as usize]),
            int(c[CFG_PY as usize]),
            int(c[CFG_INDEX as usize]),
            int(c[CFG_SUBSTEPS_X as usize]),
            int(c[CFG_SUBSTEPS_Y as usize]),
        ) else {
            return INIT_BAD_ROOM;
        };
        let (tau, speed) = (c[CFG_TAU as usize], c[CFG_INLET_SPEED as usize]);
        if nx < 2
            || ny < 2
            || nz < 2
            || px == 0
            || py == 0
            || px > nx
            || py > ny
            || j >= px * py
            || !tau.is_finite()
        {
            return INIT_BAD_ROOM;
        }
        if !speed.is_finite() || kx + ky == 0 {
            return INIT_BAD_ROOM;
        }
        self.room = Room {
            n: [nx, ny, nz],
            parts: [px, py, 1],
            tau,
            inlet: [0.0, 0.0, -speed],
            force: [0.0; 3],
        };
        self.index = j;
        self.substeps = [kx, ky];
        self.cells = self.room.block(j).len();
        if self.cells > CELLS_MAX {
            return INIT_TOO_LARGE;
        }
        match board::build(
            &self.room,
            j,
            &mut self.send,
            &mut self.recv,
            &mut self.carry_t,
        ) {
            Ok(sp) if sp.needs <= LIST_MAX && sp.carry <= CARRY_MAX => self.spans = sp,
            _ => return INIT_TOO_LARGE,
        }
        for l in 0..4 {
            let n = self.spans.send[l].1.max(self.spans.recv[l].1);
            self.dir_face[l] = 4;
            if self.room.neighbour(j, l).is_none() {
                continue;
            }
            let face = if self.cfg_set & (1 << (CFG_LINK as usize + l)) != 0 {
                let Some(id) = int(self.cfg[CFG_LINK as usize + l]) else {
                    return INIT_BAD_LINKS;
                };
                (0..4).find(|&f| self.kind[f] == BC_INTERFACE && self.param[f] == id as u64)
            } else {
                (self.kind[l] == BC_INTERFACE).then_some(l)
            };
            match face {
                Some(f) => self.dir_face[l] = f,
                None => return INIT_BAD_LINKS,
            }
            if n.div_ceil(LINK_MAX) > self.substeps[l / 2] {
                return INIT_BAD_LINKS;
            }
        }
        self.cur = 0;
        board::initial(&self.room, j, &mut self.f[0][..self.cells * Q]);
        self.fw_step = 0;
        self.collided = false;
        self.got = [false; 4];
        self.ready = true;
        0
    }

    fn outbox_read(&mut self, cap: usize) -> usize {
        if !self.ready {
            return 0;
        }
        let n_f = self.cells * Q;
        if !self.collided && self.sub() == (0, 0) {
            board::collide(&self.room, self.index, &mut self.f[self.cur][..n_f]);
            self.collided = true;
        }
        let cap = cap.min(SCRATCH_CAP);
        let mut used = 0usize;
        let mut band = [0u8; 8 * LINK_MAX];
        for l in 0..4 {
            if self.dir_face[l] == 4 {
                continue;
            }
            let (s, n) = self.piece(self.spans.send[l], l);
            for (k, &e) in self.send[s..s + n].iter().enumerate() {
                let v = if e & CARRY != 0 {
                    self.carry[(e & !CARRY) as usize]
                } else {
                    self.f[self.cur][e as usize]
                };
                band[8 * k..8 * k + 8].copy_from_slice(&v.to_bits().to_le_bytes());
            }
            let hdr = wire::Header {
                kind: wire::KIND_IFACE_BAND,
                quantity: wire::QTY_FLOW,
                src: self.param[self.dir_face[l]] as u32,
                step: self.fw_step,
                t_us: 0,
            };
            let payload = wire::Payload::IfaceBand {
                data: &band[..8 * n],
                count: n as u32,
                per_point: 1,
            };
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
        let len = len.min(SCRATCH_CAP);
        let mut result = INBOX_OK;
        let mut pos = 0usize;
        while pos + 4 <= len {
            let mlen = u32::from_le_bytes([
                self.scratch[pos],
                self.scratch[pos + 1],
                self.scratch[pos + 2],
                self.scratch[pos + 3],
            ]) as usize;
            if mlen == 0 {
                break;
            }
            if pos + 4 + mlen > len {
                return INBOX_MALFORMED;
            }
            let (a, b) = (pos + 4, pos + 4 + mlen);
            pos = b;
            let (hdr, data, count, per_point) = match wire::decode(&self.scratch[a..b]) {
                Ok((
                    h,
                    wire::Payload::IfaceBand {
                        data,
                        count,
                        per_point,
                    },
                    used,
                )) if used == mlen => (
                    h,
                    data.as_ptr() as usize - self.scratch.as_ptr() as usize,
                    count as usize,
                    per_point as usize,
                ),
                Ok(_) => {
                    self.rejected += 1;
                    result = INBOX_REJECTED;
                    continue;
                }
                Err(_) => return INBOX_MALFORMED,
            };
            let face = (0..4)
                .find(|&l| self.dir_face[l] < 4 && self.param[self.dir_face[l]] as u32 == hdr.src);
            let Some(l) = face else {
                self.rejected += 1;
                result = INBOX_REJECTED;
                continue;
            };
            let (s, n) = self.piece(self.spans.recv[l], l);
            if !self.ready || hdr.step != self.fw_step || count != n {
                self.rejected += 1;
                result = INBOX_REJECTED;
                continue;
            }
            for k in 0..n {
                let v = wire::band_get(&self.scratch[data..b], k * per_point);
                let e = self.recv[s + k];
                if e & CARRY != 0 {
                    self.carry[(e & !CARRY) as usize] = v;
                } else {
                    self.recv_v[e as usize] = v;
                }
            }
            self.got[l] = true;
        }
        result
    }

    fn step(&mut self) -> i32 {
        if !self.ready {
            return STEP_MISSING_GHOST;
        }
        let missing = (0..4).any(|l| self.dir_face[l] < 4 && !self.got[l]);
        let k = (self.substeps[0] + self.substeps[1]) as u64;
        if self.fw_step % k == k - 1 {
            let n_f = self.cells * Q;
            let (a, b) = self.f.split_at_mut(1);
            let (post, out) = if self.cur == 0 {
                (&a[0], &mut b[0])
            } else {
                (&b[0], &mut a[0])
            };
            board::stream(
                &self.room,
                self.index,
                &post[..n_f],
                &self.recv_v[..self.spans.needs],
                &mut out[..n_f],
            );
            self.cur ^= 1;
            self.collided = false;
        }
        self.got = [false; 4];
        self.fw_step += 1;
        if missing {
            STEP_MISSING_GHOST
        } else {
            STEP_OK
        }
    }
}

// ---------- WebAssembly exports (the 2D solver interface) ----------

/// Configuration pair (see the module documentation).
#[no_mangle]
pub extern "C" fn dyne_cfg(key: u32, value: f64) {
    let s = state();
    // exact values (issue #549), as in split-actor: [CFG_BITS_HI, hi] then [CFG_EXACT + k, lo] set key k to
    // f64::from_bits(hi << 32 | lo), so the firmware's decimal parsing cannot change a parameter's bits
    if key == CFG_BITS_HI {
        s.bits_hi = value as u64 & 0xFFFF_FFFF;
        return;
    }
    if (CFG_EXACT..CFG_EXACT + s.cfg.len() as u32).contains(&key) {
        let bits = (s.bits_hi << 32) | (value as u64 & 0xFFFF_FFFF);
        return dyne_cfg(key - CFG_EXACT, f64::from_bits(bits));
    }
    if (key as usize) < s.cfg.len() {
        s.cfg[key as usize] = value;
        s.cfg_set |= 1 << key;
        s.ready = false;
    }
}

/// One face: `BC_INTERFACE` with the link id for each neighbouring board.
#[no_mangle]
pub extern "C" fn dyne_set_face(face: u32, kind: u32, param: u64) {
    let s = state();
    if face < 4 {
        s.kind[face as usize] = kind;
        s.param[face as usize] = param;
        s.ready = false;
    }
}

/// Derives the plan and sets the initial populations. The block arguments of the 2D interface are not used.
/// 0 = ready, or [`INIT_TOO_LARGE`], [`INIT_BAD_ROOM`], [`INIT_BAD_LINKS`].
#[no_mangle]
pub extern "C" fn dyne_init2d(
    _nx: u32,
    _ny: u32,
    _ix0: u32,
    _iy0: u32,
    _h: f64,
    _alpha: f64,
    _dt: f64,
) -> i32 {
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

/// One `KIND_IFACE_BAND` message per neighbouring board with this firmware step's piece of its send list.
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

/// One firmware step; `STEP_MISSING_GHOST` if a face's piece had not arrived.
#[no_mangle]
pub extern "C" fn dyne_step() -> i32 {
    state().step()
}

/// Number of values `dyne_get` reads: 19 populations per cell of the region.
#[no_mangle]
pub extern "C" fn dyne_len() -> u32 {
    (state().cells * Q) as u32
}

/// Population `k % 19` of the region's cell `k / 19` (x fastest), at the last completed airflow step.
#[no_mangle]
pub extern "C" fn dyne_get(k: u32) -> f64 {
    let s = state();
    if (k as usize) < s.cells * Q {
        s.f[s.cur][k as usize]
    } else {
        f64::NAN
    }
}

/// Firmware steps done.
#[no_mangle]
pub extern "C" fn dyne_steps_done() -> u64 {
    state().fw_step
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
