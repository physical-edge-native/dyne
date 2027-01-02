//! One device's share of a heat, wave or vibration problem that is given as a list of faces (issue #675): for a coefficient
//! per place, where every face has one of its own, and for solid cells, where a unit's neighbours cannot be worked out from
//! its number. `split-actor` computes the other problems of these kinds with less memory.
//!
//! Every own unit has `2 * dimensions` faces, the lower and the upper one of each axis in turn. A step adds what comes in
//! through them in that order: `-(k * (u - x))` through a lower face to a neighbour of value `x`, `k * (x - u)` through an
//! upper one, `0.0` through a face that is closed or not there, and an `x` of zero at a fixed edge. This is, operation for
//! operation, the run on one device (`dyne_split::builtin_run`), in `f64` or `f32`.
//!
//! The configuration uses `split-actor`'s keys for the units, the links and the initial values, and `CFG_COEFFICIENT`,
//! `CFG_FACE` and `CFG_FACE_REPEAT` for the faces (`dyne_wire::abi::split`).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg_attr(target_arch = "wasm32", no_std)]

use dyne_wire as wire;
use wire::abi::field2d::{BC_INTERFACE, INBOX_MALFORMED, INBOX_OK, INBOX_REJECTED, STEP_MISSING_GHOST, STEP_OK};
use wire::abi::split::*;

/// Most units of a part, and most different face coefficients.
#[cfg(not(feature = "small"))]
pub const SIZE: (usize, usize) = (1024, 3072);
#[cfg(feature = "small")]
pub const SIZE: (usize, usize) = (448, 1344);
const OWN_MAX: usize = SIZE.0;
const COEFFICIENTS: usize = SIZE.1;
const LINKS_MAX: usize = 9;
const LINK_MAX: usize = 170;
/// Most values sent, and most received, over all links together.
pub const POOL_MAX: usize = 4 * LINK_MAX;
const SCRATCH_CAP: usize = LINKS_MAX * (4 + 24 + 8) + 8 * POOL_MAX + 4;
/// A neighbour's place: a closed face, a fixed edge, the own units, then the received values.
const CLOSED: u16 = FACE_CLOSED as u16;
const EDGE: u16 = FACE_EDGE as u16;
const FIRST: usize = FACE_UNIT as usize;

#[derive(Clone, Copy)]
struct Face {
    to: u16,
    k: u16,
}

/// The units of every link, link after link in one array.
struct Lists {
    at: [u16; LINKS_MAX + 1],
    units: [u32; POOL_MAX],
}

impl Lists {
    fn range(&self, f: usize) -> core::ops::Range<usize> {
        self.at[f] as usize..self.at[f + 1] as usize
    }

    /// Appends to link `f`'s list; false without room.
    fn push(&mut self, f: usize, v: u32) -> bool {
        let (end, all) = (self.at[f + 1] as usize, self.at[LINKS_MAX] as usize);
        if all >= POOL_MAX || end - self.at[f] as usize >= LINK_MAX {
            return false;
        }
        self.units.copy_within(end..all, end + 1);
        self.units[end] = v;
        self.at[f + 1..].iter_mut().for_each(|at| *at += 1);
        true
    }
}

pub struct State {
    single: bool,
    leapfrog: bool,
    ndim: usize,
    bits_hi: u64,
    /// A list had no room for what was given
    refused: bool,
    own: [u32; OWN_MAX],
    n_own: usize,
    n_init: usize,
    n_faces: usize,
    n_k: usize,
    send: Lists,
    recv: Lists,
    kind: [u32; LINKS_MAX],
    param: [u64; LINKS_MAX],
    faces: [Face; 6 * OWN_MAX],
    k: [f64; COEFFICIENTS],
    u: [f64; OWN_MAX],
    next: [f64; OWN_MAX],
    prev: [f64; OWN_MAX],
    ghost: [f64; POOL_MAX],
    /// Of the received values in the order of their units, where each is in `ghost`
    place: [u16; POOL_MAX],
    got: [bool; LINKS_MAX],
    ready: bool,
    step: u64,
    rejected: u64,
    scratch: [u8; SCRATCH_CAP],
}

/// Zeros where it can: the state then takes no room in the module.
pub const NEW: State = State {
    single: false,
    leapfrog: false,
    ndim: 0,
    bits_hi: 0,
    refused: false,
    own: [0; OWN_MAX],
    n_own: 0,
    n_init: 0,
    n_faces: 0,
    n_k: 0,
    send: Lists { at: [0; LINKS_MAX + 1], units: [0; POOL_MAX] },
    recv: Lists { at: [0; LINKS_MAX + 1], units: [0; POOL_MAX] },
    kind: [0; LINKS_MAX],
    param: [0; LINKS_MAX],
    faces: [Face { to: 0, k: 0 }; 6 * OWN_MAX],
    k: [0.0; COEFFICIENTS],
    u: [0.0; OWN_MAX],
    next: [0.0; OWN_MAX],
    prev: [0.0; OWN_MAX],
    ghost: [0.0; POOL_MAX],
    place: [0; POOL_MAX],
    got: [false; LINKS_MAX],
    ready: false,
    step: 0,
    rejected: 0,
    scratch: [0; SCRATCH_CAP],
};

fn increasing(xs: &[u32]) -> bool {
    xs.windows(2).all(|w| w[0] < w[1])
}

impl State {
    pub fn cfg(&mut self, key: u32, value: f64) {
        if key == CFG_BITS_HI {
            self.bits_hi = value as u64 & 0xFFFF_FFFF;
            return;
        }
        if (CFG_EXACT..CFG_EXACT + 4096).contains(&key) {
            return self.cfg(key - CFG_EXACT, f64::from_bits(self.bits_hi << 32 | (value as u64 & 0xFFFF_FFFF)));
        }
        self.ready = false;
        let whole = value as u64;
        let link = |base: u32| (key.wrapping_sub(base) < LINKS_MAX as u32).then(|| (key - base) as usize);
        match key {
            CFG_CLEAR => {
                (self.n_own, self.n_init, self.n_faces, self.n_k, self.refused, self.ndim) = (0, 0, 0, 0, false, 0);
                self.send.at.fill(0);
                self.recv.at.fill(0);
            }
            CFG_MODEL => match whole as u32 {
                MODEL_FACES => self.single = false,
                MODEL_FACES_SINGLE => self.single = true,
                _ => self.refused = true,
            },
            CFG_LEAPFROG => self.leapfrog = whole != 0,
            CFG_NDIM => self.ndim = whole as usize,
            CFG_INIT => self.start(value, 1),
            CFG_INIT_REPEAT if self.n_init > 0 && self.n_init <= OWN_MAX => self.start(self.u[self.n_init - 1], whole as usize),
            CFG_OWN => self.units(whole, 1, None),
            CFG_OWN_RUN => self.units(whole % RUN_SCALE as u64, whole / RUN_SCALE as u64, None),
            CFG_COEFFICIENT => {
                match self.k.get_mut(self.n_k) {
                    Some(k) => *k = value,
                    None => self.refused = true,
                }
                self.n_k += 1;
            }
            CFG_FACE => self.face(Face { to: (whole % FACE_SCALE) as u16, k: (whole / FACE_SCALE) as u16 }),
            CFG_FACE_REPEAT => {
                let per_unit = 2 * self.ndim;
                if per_unit == 0 || self.n_faces < per_unit {
                    self.refused = true;
                    return;
                }
                for _ in 0..(whole as usize).min(OWN_MAX) * per_unit {
                    if self.refused {
                        return;
                    }
                    let Face { to, k } = self.faces[self.n_faces - per_unit];
                    // the next unit's neighbours are the next ones
                    self.face(Face { to: if to as usize >= FIRST { to + 1 } else { to }, k });
                }
            }
            _ => {
                if let Some(f) = link(CFG_SEND) {
                    self.units(whole, 1, Some((true, f)));
                } else if let Some(f) = link(CFG_SEND_RUN) {
                    self.units(whole % RUN_SCALE as u64, whole / RUN_SCALE as u64, Some((true, f)));
                } else if let Some(f) = link(CFG_RECV) {
                    self.units(whole, 1, Some((false, f)));
                } else if let Some(f) = link(CFG_RECV_RUN) {
                    self.units(whole % RUN_SCALE as u64, whole / RUN_SCALE as u64, Some((false, f)));
                }
            }
        }
    }

    fn start(&mut self, x: f64, times: usize) {
        for _ in 0..times {
            match self.u.get_mut(self.n_init) {
                Some(u) => *u = x,
                None => {
                    self.refused = true;
                    return;
                }
            }
            self.n_init += 1;
        }
    }

    /// Appends `len` units from `first` to the own ones, or to what link `f` sends (`true`) or receives.
    fn units(&mut self, first: u64, len: u64, list: Option<(bool, usize)>) {
        for v in first..first + len {
            let fits = match list {
                Some((true, f)) => self.send.push(f, v as u32),
                Some((false, f)) => self.recv.push(f, v as u32),
                None => {
                    let room = self.n_own < OWN_MAX;
                    if room {
                        self.own[self.n_own] = v as u32;
                        self.n_own += 1;
                    }
                    room
                }
            };
            if !fits {
                self.refused = true;
                return;
            }
        }
    }

    fn face(&mut self, face: Face) {
        match self.faces.get_mut(self.n_faces) {
            Some(f) => *f = face,
            None => self.refused = true,
        }
        self.n_faces += 1;
    }

    /// 0 = ready, -1 = more than this build has room for, [`INIT_BAD_PLAN`] = the lists do not fit each other. A second run needs
    /// the configuration again, from [`CFG_CLEAR`] on.
    pub fn init(&mut self) -> i32 {
        (self.ready, self.step, self.rejected) = (false, 0, 0);
        self.got.fill(false);
        if self.refused {
            return -1;
        }
        let (n, received) = (self.n_own, self.recv.at[LINKS_MAX] as usize);
        let own = &self.own[..n];
        let lists = (0..LINKS_MAX).all(|f| {
            let (s, r) = (&self.send.units[self.send.range(f)], &self.recv.units[self.recv.range(f)]);
            (self.kind[f] == BC_INTERFACE || (s.is_empty() && r.is_empty()))
                && increasing(s)
                && increasing(r)
                && s.iter().all(|v| own.binary_search(v).is_ok())
                && r.iter().all(|v| own.binary_search(v).is_err())
        });
        if !lists || !increasing(own) || !(1..=3).contains(&self.ndim) || self.n_init != n || self.n_faces != 2 * self.ndim * n {
            return INIT_BAD_PLAN;
        }
        let units = &self.recv.units[..received];
        for (i, v) in units.iter().enumerate() {
            let before = units.iter().filter(|w| *w < v).count();
            if units[..i].contains(v) {
                return INIT_BAD_PLAN;
            }
            self.place[before] = i as u16;
        }
        for f in &mut self.faces[..self.n_faces] {
            let to = f.to as usize;
            if to >= FIRST + n + received || (to != CLOSED as usize && f.k as usize >= self.n_k) {
                return INIT_BAD_PLAN;
            }
            if to >= FIRST + n {
                f.to = (FIRST + n) as u16 + self.place[to - FIRST - n];
            }
        }
        if self.single {
            self.u[..n].iter_mut().for_each(|u| *u = *u as f32 as f64);
        }
        self.ready = true;
        0
    }

    pub fn outbox(&mut self, cap: usize) -> usize {
        if !self.ready {
            return 0;
        }
        let (cap, mut used) = (cap.min(SCRATCH_CAP), 0);
        let mut band = [0u8; 8 * LINK_MAX];
        for f in (0..LINKS_MAX).filter(|&f| self.kind[f] == BC_INTERFACE) {
            let list = &self.send.units[self.send.range(f)];
            for (b, v) in band.chunks_exact_mut(8).zip(list) {
                let at = self.own[..self.n_own].binary_search(v).unwrap_or(0);
                b.copy_from_slice(&self.u[at].to_bits().to_le_bytes());
            }
            let n = list.len();
            let head = wire::Header { kind: wire::KIND_IFACE_BAND, quantity: wire::QTY_TEMPERATURE, src: self.param[f] as u32, step: self.step, t_us: 0 };
            let mut w = wire::MailboxWriter::new(&mut self.scratch[used..cap]);
            let _ = w.push(&head, &wire::Payload::IfaceBand { data: &band[..8 * n], count: n as u32, per_point: 1 });
            used += w.used();
        }
        if used + 4 <= cap {
            self.scratch[used..used + 4].fill(0);
        }
        used
    }

    pub fn inbox(&mut self, len: usize) -> i32 {
        if !self.ready || len > SCRATCH_CAP {
            return INBOX_REJECTED;
        }
        let (mut result, mut at) = (INBOX_OK, 0);
        while at + 4 <= len {
            let n = u32::from_le_bytes([self.scratch[at], self.scratch[at + 1], self.scratch[at + 2], self.scratch[at + 3]]) as usize;
            if n == 0 {
                break;
            }
            if n > len - at - 4 {
                return INBOX_MALFORMED;
            }
            let (head, payload) = match wire::decode(&self.scratch[at + 4..at + 4 + n]) {
                Ok((h, p, used)) if used == n => (h, p),
                _ => return INBOX_MALFORMED,
            };
            at += 4 + n;
            let link = (0..LINKS_MAX).find(|&f| self.kind[f] == BC_INTERFACE && self.param[f] as u32 == head.src);
            match (link, payload) {
                (Some(f), wire::Payload::IfaceBand { data, count, .. }) if head.step == self.step && count as usize == self.recv.range(f).len() => {
                    for (i, x) in self.ghost[self.recv.range(f)].iter_mut().enumerate() {
                        *x = wire::band_get(data, i);
                    }
                    self.got[f] = true;
                }
                _ => {
                    self.rejected += 1;
                    result = INBOX_REJECTED;
                }
            }
        }
        result
    }

    /// Nothing is computed while a neighbour's message is missing.
    pub fn step(&mut self) -> i32 {
        if !self.ready || (0..LINKS_MAX).any(|f| self.kind[f] == BC_INTERFACE && !self.got[f]) {
            return STEP_MISSING_GHOST;
        }
        for i in 0..self.n_own {
            self.next[i] = if self.single { self.unit_single(i) as f64 } else { self.unit(i) };
        }
        let n = self.n_own;
        self.prev[..n].copy_from_slice(&self.u[..n]);
        self.u[..n].copy_from_slice(&self.next[..n]);
        self.got.fill(false);
        self.step += 1;
        STEP_OK
    }

    /// The value across a face; `None`: nothing comes through it.
    fn across(&self, f: Face) -> Option<f64> {
        let to = f.to as usize;
        match f.to {
            CLOSED => None,
            EDGE => Some(0.0),
            _ if to < FIRST + self.n_own => Some(self.u[to - FIRST]),
            _ => Some(self.ghost[to - FIRST - self.n_own]),
        }
    }

    fn unit(&self, i: usize) -> f64 {
        let (u, first) = (self.u[i], self.step == 0);
        let mut acc = 0.0f64;
        for a in 0..self.ndim {
            let through = |upper: usize| {
                let f = self.faces[(i * self.ndim + a) * 2 + upper];
                let Some(x) = self.across(f) else { return 0.0 };
                let k = self.k[f.k as usize];
                let k = if self.leapfrog && first { 0.5 * k } else { k };
                if upper == 0 { -(k * (u - x)) } else { k * (x - u) }
            };
            let (low, high) = (through(0), through(1));
            acc = if a == 0 { low + high } else { (acc + low) + high };
        }
        if !self.leapfrog || first { u + acc } else { (2.0 * u - self.prev[i]) + acc }
    }

    /// [`State::unit`] in `f32`.
    fn unit_single(&self, i: usize) -> f32 {
        let (u, first) = (self.u[i] as f32, self.step == 0);
        let mut acc = 0.0f32;
        for a in 0..self.ndim {
            let through = |upper: usize| {
                let f = self.faces[(i * self.ndim + a) * 2 + upper];
                let Some(x) = self.across(f) else { return 0.0 };
                let (x, k) = (x as f32, self.k[f.k as usize] as f32);
                let k = if self.leapfrog && first { 0.5 * k } else { k };
                if upper == 0 { -(k * (u - x)) } else { k * (x - u) }
            };
            let (low, high) = (through(0), through(1));
            acc = if a == 0 { low + high } else { (acc + low) + high };
        }
        if !self.leapfrog || first { u + acc } else { (2.0 * u - self.prev[i] as f32) + acc }
    }
}

#[cfg(target_arch = "wasm32")]
mod module {
    use super::*;

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        core::arch::wasm32::unreachable()
    }

    static mut STATE: State = NEW;

    // (a module has one thread, and no function here calls another with this)
    #[allow(static_mut_refs)]
    fn state() -> &'static mut State {
        unsafe { &mut STATE }
    }

    #[no_mangle]
    pub extern "C" fn dyne_cfg(key: u32, value: f64) {
        state().cfg(key, value)
    }

    #[no_mangle]
    pub extern "C" fn dyne_set_face(face: u32, kind: u32, param: u64) {
        let s = state();
        if (face as usize) < LINKS_MAX {
            (s.kind[face as usize], s.param[face as usize], s.ready) = (kind, param, false);
        }
    }

    #[no_mangle]
    pub extern "C" fn dyne_max_links() -> u32 {
        LINKS_MAX as u32
    }

    /// The arguments are not used: the configuration has everything.
    #[no_mangle]
    pub extern "C" fn dyne_init2d(_nx: u32, _ny: u32, _ix0: u32, _iy0: u32, _h: f64, _alpha: f64, _dt: f64) -> i32 {
        state().init()
    }

    #[no_mangle]
    pub extern "C" fn dyne_msg_buf() -> u32 {
        state().scratch.as_ptr() as u32
    }

    #[no_mangle]
    pub extern "C" fn dyne_msg_cap() -> u32 {
        SCRATCH_CAP as u32
    }

    #[no_mangle]
    pub extern "C" fn dyne_outbox_read(ptr: u32, cap: u32) -> u32 {
        if ptr == dyne_msg_buf() { state().outbox(cap as usize) as u32 } else { 0 }
    }

    #[no_mangle]
    pub extern "C" fn dyne_inbox_write(ptr: u32, len: u32) -> i32 {
        if ptr == dyne_msg_buf() { state().inbox(len as usize) } else { INBOX_MALFORMED }
    }

    #[no_mangle]
    pub extern "C" fn dyne_step() -> i32 {
        state().step()
    }

    #[no_mangle]
    pub extern "C" fn dyne_len() -> u32 {
        let s = state();
        if s.ready { s.n_own as u32 } else { 0 }
    }

    #[no_mangle]
    pub extern "C" fn dyne_get(k: u32) -> f64 {
        if k < dyne_len() { state().u[k as usize] } else { f64::NAN }
    }

    #[no_mangle]
    pub extern "C" fn dyne_steps_done() -> u64 {
        state().step
    }

    #[no_mangle]
    pub extern "C" fn dyne_rejected() -> u64 {
        state().rejected
    }
}
