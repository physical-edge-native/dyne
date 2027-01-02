//! split-actor: one device's share of a split plan (`dyne-split`), as a WebAssembly solver that speaks Dyne's 2D
//! solver interface (`dyne_wire::abi::field2d`), so `node-esp32` and `dyne-sim2d`-style hosts run it unchanged
//! (issue #340).
//!
//! # The plan, as configuration pairs (`dyne_cfg(key, value)`, before `dyne_init2d`)
//!
//! - [`CFG_MODEL`]: the solver of every vertex: [`MODEL_HEAT_GRID`] (explicit heat equation on a global
//!   `nx × ny` grid, five-point stencil, fixed values on the grid's outer edge), [`MODEL_WAVE_GRID`] (the 2D wave
//!   equation on the same grid, edges fixed at 0; issue #350) or [`MODEL_MLP`] (feature `mlp`).
//! - [`MODEL_HEAT_FIXED`] (issue #561): heat conduction with one flux per face, in fixed point or `f64`, on a grid of
//!   one to three dimensions with any boundary, from any initial values: [`CFG_NX`], [`CFG_NY`], [`CFG_NZ`],
//!   [`CFG_NDIM`], [`CFG_BOUNDARY`], [`CFG_R`], [`CFG_INT_BITS`], [`CFG_FRAC_BITS`], the neighbours' formats
//!   ([`CFG_PEER_INT_BITS`], [`CFG_PEER_FRAC_BITS`]), and one initial value per own vertex with [`CFG_INIT`] and
//!   [`CFG_INIT_REPEAT`].
//! - [`MODEL_FLUX`] (issue #561): the built-in heat, wave and vibration solvers of `dyne_split::builtin_run`, with the
//!   same configuration in `f64`, and [`CFG_LEAPFROG`] for the last two. [`MODEL_FLUX_SINGLE`]: the same in `f32`.
//! - [`MODEL_UPWIND`] and, in `f32`, [`MODEL_UPWIND_SINGLE`] (issue #561): transport by a constant flow, with
//!   [`CFG_COURANT`] and [`CFG_FLOW_NEGATIVE`] per axis in place of [`CFG_R`].
//! - [`MODEL_DIFFUSION`] and, in `f32`, [`MODEL_DIFFUSION_SINGLE`] (issue #575): diffusion with a coefficient per axis
//!   ([`CFG_COURANT`]). [`MODEL_FOURTH_ORDER`] and [`MODEL_FOURTH_ORDER_SINGLE`]: the fourth-order equation ([`CFG_R`]).
//!   [`MODEL_PAIR`] and [`MODEL_PAIR_SINGLE`]: a field that drives another one ([`CFG_R`], [`CFG_SOURCE_R`], [`CFG_SOURCE_EVERY`],
//!   [`CFG_DRIVE`]).
//! - [`CFG_NU2`], [`CFG_H`], [`CFG_GAUSS_X0`] … [`CFG_GAUSS_AMP`]: the wave's `ν²` and its initial Gaussian bump
//!   (point `(i, j)` at `(i·h, j·h)`).
//! - [`CFG_NX`], [`CFG_NY`]: the global grid; vertex `v` is point `(v % nx, v / nx)`.
//! - [`CFG_R`]: `r = α·dt/h²` of the heat update `u' = u + r·((u_W − 2u + u_E) + (u_S − 2u + u_N))`.
//! - [`CFG_HOT_I0`] … [`CFG_T_COLD`]: the initial field: `t_hot` inside the box `i0 ≤ i < i1`, `j0 ≤ j < j1`,
//!   `t_cold` elsewhere (from global indices, so every split starts from the same bits).
//! - [`CFG_OWN`]: appends one vertex this device runs (values are vertex numbers, increasing).
//! - [`CFG_SEND`] `+ face`: appends one vertex whose value this device sends over the link on `face` (increasing).
//! - [`CFG_RECV`] `+ face`: appends one vertex whose value arrives over the link on `face` (increasing).
//! - [`CFG_OWN_RUN`], [`CFG_SEND_RUN`] `+ face`, [`CFG_RECV_RUN`] `+ face`: the same, appending a run of
//!   consecutive vertices at once; the value is `length · 2^24 + first` (exact in an `f64`). A plan of
//!   row segments then fits the firmware's 4 KB configuration message.
//! - [`CFG_CLEAR`]: empties the lists.
//! - [`CFG_BITS_HI`] then [`CFG_EXACT`] `+ key`: any of the values above given exactly as the two 32-bit halves of
//!   its `f64` bits (integers, so no decimal parsing is involved; the default of `dyne-split-plan`).
//!
//! Each neighbouring device is one link, set with `dyne_set_face(face, BC_INTERFACE, link id)`; a device has at
//! most nine ([`LINKS_MAX`]), which share the room for 680 values each way. Each step the outbox holds one `KIND_IFACE_BAND` message per link with the values of its send list,
//! in that order; the receiver knows the same order from its receive list, so no vertex numbers travel.
//!
//! # Bit-exactness
//!
//! Every vertex is updated with the same operations in the same order as `dyne_split::exec::run` with the same
//! model, from the values of its four neighbours at the start of the step, whichever device holds it. The tests run
//! the built `.wasm` on several devices, route the messages by link id with loss and delay, and compare with
//! `exec::run` bit for bit.
//!
//! `no_std`, static memory; depends on `dyne-wire`, and on `libm` for the wave's initial bump. Written by an AI assistant (Claude Code),
//! 2026-12-13.
#![cfg_attr(target_arch = "wasm32", no_std)]

use dyne_wire as wire;
use dyne_wire::abi::field2d::*;

pub use dyne_wire::abi::split::*;

/// Most vertices one device runs: 2048 for heat and waves, 256 in the build with the network (issue #437: its
/// network has 171 vertices in all; the smaller arrays bring the device build to 2 pages of linear memory).
#[cfg(not(any(feature = "mlp", feature = "small")))]
pub const OWN_MAX: usize = 2048;
/// See above: the build for small parts, one page of linear memory (issue #561).
#[cfg(all(feature = "small", not(feature = "mlp")))]
pub const OWN_MAX: usize = 1024;
/// See above: the build with the network.
#[cfg(feature = "mlp")]
pub const OWN_MAX: usize = 256;
/// Most vertices sent or received over one link: what `node-esp32` carries in one datagram (`MAX_LINK_VALUES` in
/// `dyne_split::board`; 170 × 8 bytes of values fit in 1436 bytes). Issue #429: was 512, 32 KiB more per build.
pub const LINK_MAX: usize = 170;
/// Most vertices the table from vertex to slot covers (issue #421): the range from the lowest to the highest vertex
/// a device holds or receives. A wider range falls back to binary searches. Sized so that the table (2 bytes per
/// entry) adds no 64 KiB page of linear memory to the device build (8 KiB stack): 8 KiB here, 4 KiB in the build
/// with the network (whose plans span a few hundred vertices).
#[cfg(not(any(feature = "mlp", feature = "small")))]
pub const SLOT_MAX: usize = 4096;
/// See above: the build for small parts.
#[cfg(all(feature = "small", not(feature = "mlp")))]
pub const SLOT_MAX: usize = 2048;
/// See above: the build with the network.
#[cfg(feature = "mlp")]
pub const SLOT_MAX: usize = 2048;
/// Most vertices sent, and most received, over all links together.
pub const POOL_MAX: usize = 4 * LINK_MAX;
/// A table entry for a received value: this bit, and its index among all received values (entries are 16 bits: an own
/// index is at most [`OWN_MAX`] = 2^11, a received one below [`POOL_MAX`] = 680).
const SLOT_GHOST: u16 = 1 << 15;
const _: () = assert!(OWN_MAX < 1 << 15 && POOL_MAX < 1 << 15);
/// The work area for messages: per link frame 4 + header 24 + count 8, and 8 per value.
const SCRATCH_CAP: usize = LINKS_MAX * (4 + 24 + 8) + 8 * POOL_MAX + 4;

/// The vertices of every link, link after link in one array of `N` (issue #594): the room is shared, so a part may have many
/// links with few vertices or few with many.
struct Lists<const N: usize> {
    at: [u16; LINKS_MAX + 1],
    vertices: [u32; N],
    /// Entries given that had no room, and that made a list longer than one message holds
    refused: bool,
}

impl<const N: usize> Lists<N> {
    const NEW: Self = Lists { at: [0; LINKS_MAX + 1], vertices: [0; N], refused: false };

    fn range(&self, f: usize) -> core::ops::Range<usize> {
        self.at[f] as usize..self.at[f + 1] as usize
    }

    fn of(&self, f: usize) -> &[u32] {
        &self.vertices[self.range(f)]
    }

    /// Appends to link `f`'s list. The links may be given in any order: what stands behind moves on.
    fn push(&mut self, f: usize, v: u32) {
        let (end, all) = (self.at[f + 1] as usize, self.at[LINKS_MAX] as usize);
        if all >= N || end - self.at[f] as usize >= LINK_MAX {
            self.refused = true;
            return;
        }
        self.vertices.copy_within(end..all, end + 1);
        self.vertices[end] = v;
        for at in &mut self.at[f + 1..] {
            *at += 1;
        }
    }

    fn clear(&mut self) {
        (self.at, self.refused) = ([0; LINKS_MAX + 1], false);
    }
}

/// A number format: `q<int>.<frac>`, or `f64` when `frac` is 0.
#[derive(Clone, Copy, PartialEq)]
struct Format {
    int: u32,
    frac: u32,
}

impl Format {
    fn ok(self) -> bool {
        self.int <= 52 && self.frac <= 52 && self.int + self.frac <= 52
    }

    /// The whole number of units nearest to `x` (a tie away from zero); `None` outside the format.
    fn to_fixed(self, x: f64) -> Option<i64> {
        // scaling by a power of two is exact, and so is rounding to a whole number
        let k = libm::round(x * (1u64 << self.frac) as f64);
        (libm::fabs(k) < (1u64 << (self.int + self.frac)) as f64).then_some(k as i64)
    }

    fn from_fixed(self, k: i64) -> f64 {
        k as f64 / (1u64 << self.frac) as f64
    }

    /// `a * d` rounded to the nearest unit (a tie upwards), `d` a difference of two values; `None` outside the format.
    fn mul(self, a: i64, d: i64) -> Option<i64> {
        let n = self.frac;
        let k = if self.int + n <= 31 {
            // below 2^31 and 2^32: the product fits in 64 bits
            (a * d + (1i64 << (n - 1))) >> n
        } else {
            let k = (a as i128 * d as i128 + (1i128 << (n - 1))) >> n;
            if k.unsigned_abs() >= 1u128 << 62 {
                return None;
            }
            k as i64
        };
        (k.unsigned_abs() < 1u64 << (self.int + n)).then_some(k)
    }

    /// The format of the flux between two vertices: the coarser one, fixed point before `f64`.
    fn of_face(self, other: Format) -> Format {
        match (self.frac, other.frac) {
            (0, _) => other,
            (_, 0) => self,
            _ => Format { int: self.int.max(other.int), frac: self.frac.min(other.frac) },
        }
    }
}

pub struct State {
    model: u32,
    nx: usize,
    ny: usize,
    r: f64,
    hot: [usize; 4],
    bits_hi: u64,
    t_hot: f64,
    t_cold: f64,
    nu2: f64,
    h: f64,
    gauss: [f64; 4],
    /// [`MODEL_HEAT_FIXED`]: depth, dimensions, boundary, the format's bits, the initial values given
    nz: usize,
    ndim: usize,
    boundary: u32,
    int_bits: u32,
    frac_bits: u32,
    /// The formats of the devices at the links' other ends (`frac` 0: `f64`)
    peer: [Format; LINKS_MAX],
    /// [`MODEL_UPWIND`] and [`MODEL_DIFFUSION`], per axis
    courant: [f64; 3],
    flow_negative: [bool; 3],
    /// The velocities of a flow that changes: from which step, and the two above ([`CFG_FLOW_FROM`])
    flows: [(u64, [f64; 3], [bool; 3]); FLOWS_MAX],
    n_flows: usize,
    /// [`MODEL_PAIR`]: the source's coefficient and interval, and the drive
    source_r: f64,
    source_every: u64,
    drive: f64,
    n_init: usize,
    leapfrog: bool,
    /// A value left the fixed-point format
    out_of_range: bool,
    inputs: [f64; INPUT_MAX],
    own: [u32; OWN_MAX],
    n_own: usize,
    send: Lists<POOL_MAX>,
    recv: Lists<POOL_MAX>,
    kind: [u32; LINKS_MAX],
    param: [u64; LINKS_MAX],
    u: [f64; OWN_MAX],
    next: [f64; OWN_MAX],
    /// The previous level `u^{n-1}` (waves); the initial values as configured ([`MODEL_HEAT_FIXED`])
    prev: [f64; OWN_MAX],
    /// The received values, in the order of `recv`
    ghost: [f64; POOL_MAX],
    got: [bool; LINKS_MAX],
    ready: bool,
    /// From vertex `slot_lo + i` to where its value is: 0 none, `1 + k` own vertex k, [`SLOT_GHOST`] | k
    /// the k-th received value; `slot_len` 0 when the range is wider than [`SLOT_MAX`] (issue #421)
    slot: [u16; SLOT_MAX],
    slot_lo: usize,
    slot_len: usize,
    /// A step has been computed since `dyne_init2d` (then `dyne_set_step` is refused)
    stepped: bool,
    step: u64,
    rejected: u64,
    scratch: [u8; SCRATCH_CAP],
}

static mut S: State = State {
    model: 0,
    nx: 0,
    ny: 0,
    r: 0.0,
    hot: [0; 4],
    bits_hi: 0,
    t_hot: 0.0,
    t_cold: 0.0,
    nu2: 0.0,
    h: 0.0,
    gauss: [0.0; 4],
    nz: 0,
    ndim: 0,
    boundary: 0,
    int_bits: 0,
    frac_bits: 0,
    peer: [Format { int: 0, frac: 0 }; LINKS_MAX],
    courant: [0.0; 3],
    flow_negative: [false; 3],
    flows: [(0, [0.0; 3], [false; 3]); FLOWS_MAX],
    n_flows: 0,
    source_r: 0.0,
    source_every: 0,
    drive: 0.0,
    n_init: 0,
    leapfrog: false,
    out_of_range: false,
    inputs: [0.0; INPUT_MAX],
    own: [0; OWN_MAX],
    n_own: 0,
    send: Lists::NEW,
    recv: Lists::NEW,
    kind: [BC_DIRICHLET; LINKS_MAX], // any kind but BC_INTERFACE: no link (0, so the state starts as zeros)
    param: [0; LINKS_MAX],
    u: [0.0; OWN_MAX],
    next: [0.0; OWN_MAX],
    prev: [0.0; OWN_MAX],
    ghost: [0.0; POOL_MAX],
    got: [false; LINKS_MAX],
    ready: false,
    slot: [0; SLOT_MAX],
    slot_lo: 0,
    slot_len: 0,
    stepped: false,
    step: 0,
    rejected: 0,
    scratch: [0; SCRATCH_CAP],
};

fn state() -> &'static mut State {
    unsafe { &mut *core::ptr::addr_of_mut!(S) }
}

fn increasing(xs: &[u32]) -> bool {
    xs.windows(2).all(|w| w[0] < w[1])
}

impl State {
    fn cfg(&mut self, key: u32, value: f64) {
        // exact values: [CFG_BITS_HI, hi] then [CFG_EXACT + k, lo] set key k to f64::from_bits(hi << 32 | lo)
        if key == CFG_BITS_HI {
            self.bits_hi = value as u64 & 0xFFFF_FFFF;
            return;
        }
        if (CFG_EXACT..CFG_EXACT + 4096).contains(&key) {
            let bits = (self.bits_hi << 32) | (value as u64 & 0xFFFF_FFFF);
            return self.cfg(key - CFG_EXACT, f64::from_bits(bits));
        }
        let v = value as u32;
        match key {
            CFG_MODEL => self.model = v,
            CFG_NX => self.nx = v as usize,
            CFG_NY => self.ny = v as usize,
            CFG_R => self.r = value,
            CFG_HOT_I0..=CFG_HOT_J1 => self.hot[(key - CFG_HOT_I0) as usize] = v as usize,
            CFG_T_HOT => self.t_hot = value,
            CFG_T_COLD => self.t_cold = value,
            CFG_NU2 => self.nu2 = value,
            CFG_H => self.h = value,
            CFG_GAUSS_X0..=CFG_GAUSS_AMP => self.gauss[(key - CFG_GAUSS_X0) as usize] = value,
            CFG_NZ => self.nz = v as usize,
            CFG_NDIM => self.ndim = v as usize,
            CFG_BOUNDARY => self.boundary = v,
            CFG_INT_BITS => self.int_bits = v,
            CFG_FRAC_BITS => self.frac_bits = v,
            CFG_LEAPFROG => self.leapfrog = v != 0,
            CFG_SOURCE_R => self.source_r = value,
            CFG_SOURCE_EVERY => self.source_every = value as u64,
            CFG_DRIVE => self.drive = value,
            CFG_FLOW_FROM => {
                if let Some(f) = self.flows.get_mut(self.n_flows) {
                    *f = (value as u64, self.courant, self.flow_negative);
                }
                self.n_flows += 1;
            }
            k if (CFG_COURANT..CFG_COURANT + 3).contains(&k) => self.courant[(k - CFG_COURANT) as usize] = value,
            k if (CFG_FLOW_NEGATIVE..CFG_FLOW_NEGATIVE + 3).contains(&k) => self.flow_negative[(k - CFG_FLOW_NEGATIVE) as usize] = v != 0,
            k if (CFG_PEER_INT_BITS..CFG_PEER_INT_BITS + LINKS_MAX as u32).contains(&k) => self.peer[(k - CFG_PEER_INT_BITS) as usize].int = v,
            k if (CFG_PEER_FRAC_BITS..CFG_PEER_FRAC_BITS + LINKS_MAX as u32).contains(&k) => self.peer[(k - CFG_PEER_FRAC_BITS) as usize].frac = v,
            CFG_INIT => {
                if self.n_init < OWN_MAX {
                    self.prev[self.n_init] = value;
                }
                self.n_init += 1;
            }
            CFG_INIT_REPEAT => {
                for _ in 0..v {
                    if self.n_init == 0 || self.n_init >= OWN_MAX {
                        self.n_init = OWN_MAX + 1; // malformed: refused by init
                        break;
                    }
                    self.prev[self.n_init] = self.prev[self.n_init - 1];
                    self.n_init += 1;
                }
            }
            CFG_OWN => {
                if self.n_own < OWN_MAX {
                    self.own[self.n_own] = v;
                }
                self.n_own += 1;
            }
            k if (CFG_SEND..CFG_SEND + LINKS_MAX as u32).contains(&k) => {
                self.send.push((k - CFG_SEND) as usize, v);
            }
            k if (CFG_RECV..CFG_RECV + LINKS_MAX as u32).contains(&k) => {
                self.recv.push((k - CFG_RECV) as usize, v);
            }
            CFG_OWN_RUN => {
                let (first, len) = (value as u64 % RUN_SCALE as u64, value as u64 / RUN_SCALE as u64);
                for k in 0..len {
                    self.cfg(CFG_OWN, (first + k) as f64);
                }
            }
            k if (CFG_SEND_RUN..CFG_SEND_RUN + LINKS_MAX as u32).contains(&k) => {
                let (first, len) = (value as u64 % RUN_SCALE as u64, value as u64 / RUN_SCALE as u64);
                for i in 0..len {
                    self.cfg(CFG_SEND + (k - CFG_SEND_RUN), (first + i) as f64);
                }
            }
            k if (CFG_RECV_RUN..CFG_RECV_RUN + LINKS_MAX as u32).contains(&k) => {
                let (first, len) = (value as u64 % RUN_SCALE as u64, value as u64 / RUN_SCALE as u64);
                for i in 0..len {
                    self.cfg(CFG_RECV + (k - CFG_RECV_RUN), (first + i) as f64);
                }
            }
            k if (CFG_INPUT..CFG_INPUT + INPUT_MAX as u32).contains(&k) => self.inputs[(k - CFG_INPUT) as usize] = value,
            CFG_CLEAR => {
                self.n_own = 0;
                self.n_init = 0;
                self.n_flows = 0;
                self.send.clear();
                self.recv.clear();
            }
            _ => {}
        }
        self.ready = false;
    }

    fn init(&mut self) -> i32 {
        self.ready = false;
        self.stepped = false;
        self.step = 0;
        self.got = [false; LINKS_MAX];
        self.out_of_range = false;
        let n = match self.model {
            MODEL_HEAT_FIXED if self.grid_ok() && self.peer.iter().all(|p| p.ok()) => self.nx * self.ny * self.nz,
            MODEL_PAIR | MODEL_PAIR_SINGLE if self.grid_ok() && self.frac_bits == 0 && self.source_every > 0 => 2 * self.nx * self.ny * self.nz,
            MODEL_PAIR | MODEL_PAIR_SINGLE => return -2,
            m if Self::on_a_grid(m) && self.grid_ok() && self.frac_bits == 0 => self.nx * self.ny * self.nz,
            MODEL_HEAT_GRID | MODEL_WAVE_GRID if self.nx >= 3 && self.ny >= 3 => self.nx * self.ny,
            #[cfg(feature = "mlp")]
            MODEL_MLP => match mlp::init() {
                Some(total) => total,
                None => return -2,
            },
            _ => return -2,
        };
        if self.n_own > OWN_MAX || self.n_flows > FLOWS_MAX || self.send.refused || self.recv.refused {
            return -1;
        }
        let flows = &self.flows[..self.n_flows];
        if flows.first().is_some_and(|f| f.0 != 0) || flows.windows(2).any(|w| w[0].0 >= w[1].0) {
            return INIT_BAD_PLAN;
        }
        let own = &self.own[..self.n_own];
        if !increasing(own) || own.iter().any(|&v| v as usize >= n) {
            return INIT_BAD_PLAN;
        }
        for f in 0..LINKS_MAX {
            let (s, r) = (self.send.of(f), self.recv.of(f));
            let link = self.kind[f] == BC_INTERFACE;
            if (!link && (!s.is_empty() || !r.is_empty())) || !increasing(s) || !increasing(r) {
                return INIT_BAD_PLAN;
            }
            if s.iter().any(|v| own.binary_search(v).is_err()) || r.iter().any(|v| own.binary_search(v).is_ok()) {
                return INIT_BAD_PLAN;
            }
            if r.iter().any(|&v| v as usize >= n) {
                return INIT_BAD_PLAN;
            }
        }
        if self.model == MODEL_HEAT_FIXED || Self::on_a_grid(self.model) {
            // one value per own vertex; a leapfrog run has overwritten them, so a new start needs them again
            if self.n_init != self.n_own {
                return INIT_BAD_PLAN;
            }
            for k in 0..self.n_own {
                self.u[k] = if matches!(self.model, MODEL_FLUX_SINGLE | MODEL_UPWIND_SINGLE | MODEL_DIFFUSION_SINGLE | MODEL_FOURTH_ORDER_SINGLE | MODEL_PAIR_SINGLE) {
                    self.prev[k] as f32 as f64
                } else if self.frac_bits == 0 {
                    self.prev[k]
                } else {
                    match self.format().to_fixed(self.prev[k]) {
                        Some(q) => self.format().from_fixed(q),
                        None => return INIT_BAD_PLAN,
                    }
                };
            }
            self.build_slots();
            self.ready = true;
            return 0;
        }
        for k in 0..self.n_own {
            let v = self.own[k] as usize;
            self.prev[k] = 0.0;
            self.u[k] = if self.model == MODEL_WAVE_GRID {
                let (i, j) = (v % self.nx, v / self.nx);
                if i == 0 || j == 0 || i == self.nx - 1 || j == self.ny - 1 {
                    0.0
                } else {
                    // the same expression, in the same order, as dyne-native's Wave2dPatch
                    let x = (i as f64) * self.h;
                    let y = (j as f64) * self.h;
                    let [x0, y0, sigma, amp] = self.gauss;
                    let (dx, dy) = (x - x0, y - y0);
                    amp * libm::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
                }
            } else if self.model == MODEL_HEAT_GRID {
                let (i, j) = (v % self.nx, v / self.nx);
                let [i0, i1, j0, j1] = self.hot;
                if i >= i0 && i < i1 && j >= j0 && j < j1 {
                    self.t_hot
                } else {
                    self.t_cold
                }
            } else if v < INPUT_MAX && mlp_is_input(v) {
                self.inputs[v]
            } else {
                0.0
            };
        }
        self.build_slots();
        self.ready = true;
        0
    }

    fn outbox_read(&mut self, cap: usize) -> usize {
        let cap = cap.min(SCRATCH_CAP);
        let mut used = 0usize;
        let mut band = [0u8; 8 * LINK_MAX];
        for f in 0..LINKS_MAX {
            if self.kind[f] != BC_INTERFACE {
                continue;
            }
            let list = self.send.of(f);
            let n = list.len();
            for (k, v) in list.iter().enumerate() {
                let idx = self.own[..self.n_own].binary_search(v).unwrap_or(0);
                band[8 * k..8 * k + 8].copy_from_slice(&self.u[idx].to_bits().to_le_bytes());
            }
            let hdr = wire::Header {
                kind: wire::KIND_IFACE_BAND,
                quantity: wire::QTY_TEMPERATURE,
                src: self.param[f] as u32,
                step: self.step,
                t_us: 0,
            };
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
        let len = len.min(SCRATCH_CAP);
        let mut result = INBOX_OK;
        let mut pos = 0usize;
        while pos + 4 <= len {
            let mlen = u32::from_le_bytes(self.scratch[pos..pos + 4].try_into().unwrap()) as usize;
            if mlen == 0 {
                break;
            }
            if pos + 4 + mlen > len {
                return INBOX_MALFORMED;
            }
            let raw = pos + 4..pos + 4 + mlen;
            pos += 4 + mlen;
            let (hdr, payload) = match wire::decode(&self.scratch[raw]) {
                Ok((h, p, used)) if used == mlen => (h, p),
                _ => return INBOX_MALFORMED,
            };
            let wire::Payload::IfaceBand { data, count, per_point } = payload else {
                self.rejected += 1;
                result = INBOX_REJECTED;
                continue;
            };
            let face = (0..LINKS_MAX).find(|&f| self.kind[f] == BC_INTERFACE && self.param[f] as u32 == hdr.src);
            let ok = match face {
                Some(f) => hdr.step == self.step && count as usize == self.recv.of(f).len(),
                None => false,
            };
            if !ok {
                self.rejected += 1;
                result = INBOX_REJECTED;
                continue;
            }
            let f = face.unwrap();
            let at = self.recv.range(f).start;
            for k in 0..count as usize {
                self.ghost[at + k] = wire::band_get(data, k * per_point as usize);
            }
            self.got[f] = true;
        }
        result
    }

    /// The value of vertex `v` at the start of the step: own, or received over a link.
    /// The table from vertex to slot over the range of vertices this device holds or receives (issue #421). It
    /// changes where a value is found, never which value: own vertices and received values are disjoint (`init`
    /// checks it), so the table gives what the binary searches give.
    fn build_slots(&mut self) {
        self.slot_len = 0;
        let own = &self.own[..self.n_own];
        let recv = &self.recv.vertices[..self.recv.at[LINKS_MAX] as usize];
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &v in own.iter().chain(recv) {
            lo = lo.min(v as usize);
            hi = hi.max(v as usize);
        }
        if lo == usize::MAX || hi - lo + 1 > SLOT_MAX {
            return;
        }
        let len = hi - lo + 1;
        self.slot[..len].fill(0);
        for (k, &v) in self.own[..self.n_own].iter().enumerate() {
            self.slot[v as usize - lo] = 1 + k as u16;
        }
        for (k, &v) in recv.iter().enumerate() {
            self.slot[v as usize - lo] = SLOT_GHOST | k as u16;
        }
        self.slot_lo = lo;
        self.slot_len = len;
    }

    // (Two functions, neither inlined: with the search inside, and the compiler free to choose, the heat step took half as many
    // instructions again, and more or fewer with every new caller)
    #[inline(never)]
    fn value(&self, v: usize) -> f64 {
        if self.slot_len > 0 {
            let e = match v.checked_sub(self.slot_lo) {
                Some(i) if i < self.slot_len => self.slot[i],
                _ => 0,
            };
            return if e == 0 {
                f64::NAN
            } else if e & SLOT_GHOST == 0 {
                self.u[(e - 1) as usize]
            } else {
                let k = (e & !SLOT_GHOST) as usize;
                // SAFETY: build_slots writes k below the number of received values, at most POOL_MAX (issue #429: the
                // compiler cannot drop this bounds check, which cost about 3 % of a step)
                debug_assert!(k < POOL_MAX);
                unsafe { *self.ghost.get_unchecked(k) }
            };
        }
        self.searched(v)
    }

    /// [`State::value`] without the table.
    #[inline(never)]
    fn searched(&self, v: usize) -> f64 {
        if let Ok(k) = self.own[..self.n_own].binary_search(&(v as u32)) {
            return self.u[k];
        }
        for f in 0..LINKS_MAX {
            if let Ok(k) = self.recv.of(f).binary_search(&(v as u32)) {
                return self.ghost[self.recv.range(f).start + k];
            }
        }
        f64::NAN
    }

    /// [`MODEL_HEAT_FIXED`]: the grid, the boundary and the format are ones this solver computes.
    fn grid_ok(&self) -> bool {
        self.nx >= 1
            && self.ny >= 1
            && self.nz >= 1
            && (1..=3).contains(&self.ndim)
            && (self.ndim > 1 || self.ny == 1)
            && (self.ndim > 2 || self.nz == 1)
            && self.boundary <= 2
            && self.format().ok()
    }

    fn format(&self) -> Format {
        Format { int: self.int_bits, frac: self.frac_bits }
    }

    /// The format of the device that holds vertex `v`: this one's, or that of the link it arrives on.
    fn format_of(&self, v: usize) -> Format {
        if self.own[..self.n_own].binary_search(&(v as u32)).is_ok() {
            return self.format();
        }
        (0..LINKS_MAX).find(|&f| self.recv.of(f).binary_search(&(v as u32)).is_ok()).map_or(self.format(), |f| self.peer[f])
    }

    /// The vertex across the face of `v` along axis `a`; `Err(true)`: a fixed edge, `Err(false)`: no face.
    fn across(&self, v: usize, a: usize, up: bool) -> Result<usize, bool> {
        let n = [self.nx, self.ny, self.nz][a];
        let stride = [1, self.nx, self.nx * self.ny][a];
        let c = v / stride % n;
        match (up, if up { c + 1 == n } else { c == 0 }) {
            (true, false) => Ok(v + stride),
            (false, false) => Ok(v - stride),
            _ if self.boundary == 1 => Err(true),
            (true, true) if self.boundary == 2 && n > 1 => Ok(v - (n - 1) * stride),
            (false, true) if self.boundary == 2 && n > 1 => Ok(v + (n - 1) * stride),
            _ => Err(false),
        }
    }

    /// The new value of the `k`-th own vertex ([`MODEL_FLUX`]).
    fn flux_update(&self, k: usize) -> f64 {
        let (v, u) = (self.own[k] as usize, self.u[k]);
        let first = self.step == 0;
        let r = if self.leapfrog && first { 0.5 * self.r } else { self.r };
        let mut acc = 0.0f64;
        for a in 0..self.ndim {
            let low = match self.across(v, a, false) {
                Ok(w) => -(r * (u - self.value(w))),
                Err(true) => -(r * (u - 0.0)),
                Err(false) => 0.0,
            };
            let high = match self.across(v, a, true) {
                Ok(w) => r * (self.value(w) - u),
                Err(true) => r * (0.0 - u),
                Err(false) => 0.0,
            };
            acc = if a == 0 { low + high } else { (acc + low) + high };
        }
        if !self.leapfrog || first {
            u + acc
        } else {
            (2.0 * u - self.prev[k]) + acc
        }
    }

    /// The models computed in one floating-point format on a grid, from one value per own vertex.
    fn on_a_grid(model: u32) -> bool {
        matches!(model, MODEL_FLUX | MODEL_FLUX_SINGLE | MODEL_UPWIND | MODEL_UPWIND_SINGLE | MODEL_DIFFUSION | MODEL_DIFFUSION_SINGLE | MODEL_FOURTH_ORDER | MODEL_FOURTH_ORDER_SINGLE | MODEL_PAIR | MODEL_PAIR_SINGLE)
    }

    /// The value across the face of vertex `v` along axis `a`, whose own value is `u`.
    fn beside(&self, v: usize, a: usize, up: bool, u: f64) -> f64 {
        match self.across(v, a, up) {
            Ok(w) => self.value(w),
            Err(true) => 0.0,
            Err(false) => u,
        }
    }

    /// The new value of the `k`-th own vertex ([`MODEL_UPWIND`]).
    fn upwind_update(&self, k: usize) -> f64 {
        let (v, u) = (self.own[k] as usize, self.u[k]);
        let mut total = 0.0f64;
        for a in 0..self.ndim {
            if self.courant[a] != 0.0 {
                total += self.courant[a] * (u - self.beside(v, a, self.flow_negative[a], u));
            }
        }
        u - total
    }

    /// [`State::upwind_update`] in `f32` ([`MODEL_UPWIND_SINGLE`]).
    fn upwind_update_single(&self, k: usize) -> f32 {
        let (v, u) = (self.own[k] as usize, self.u[k]);
        let mut total = 0.0f32;
        for a in 0..self.ndim {
            let c = self.courant[a] as f32;
            if c != 0.0 {
                total += c * (u as f32 - self.beside(v, a, self.flow_negative[a], u) as f32);
            }
        }
        u as f32 - total
    }

    /// The new value of the `k`-th own vertex ([`MODEL_DIFFUSION`]).
    fn diffusion_update(&self, k: usize) -> f64 {
        let (v, u) = (self.own[k] as usize, self.u[k]);
        let mut total = 0.0f64;
        for a in 0..self.ndim {
            if self.courant[a] != 0.0 {
                total += self.courant[a] * ((self.beside(v, a, false, u) - u) + (self.beside(v, a, true, u) - u));
            }
        }
        u + total
    }

    /// [`State::diffusion_update`] in `f32` ([`MODEL_DIFFUSION_SINGLE`]).
    fn diffusion_update_single(&self, k: usize) -> f32 {
        let (v, wide) = (self.own[k] as usize, self.u[k]);
        let u = wide as f32;
        let mut total = 0.0f32;
        for a in 0..self.ndim {
            let r = self.courant[a] as f32;
            if r != 0.0 {
                total += r * ((self.beside(v, a, false, wide) as f32 - u) + (self.beside(v, a, true, wide) as f32 - u));
            }
        }
        u + total
    }

    /// The new value of the `k`-th own vertex ([`MODEL_PAIR`]; in `f32` as [`State::fourth_order_update`]).
    #[inline(never)]
    fn pair_update(&self, k: usize) -> f64 {
        let (v, u) = (self.own[k] as usize, self.u[k]);
        let single = self.model == MODEL_PAIR_SINGLE;
        let n = |x: f64| if single { x as f32 as f64 } else { x };
        let points = self.nx * self.ny * self.nz;
        let driven = v >= points;
        if !driven && (self.step + 1) % self.source_every != 0 {
            return u;
        }
        let r = n(if driven { self.r } else { self.source_r });
        let mut total = 0.0f64;
        if r != 0.0 {
            // (`across` counts within a vertex's own grid, whichever of the two it is)
            for a in 0..self.ndim {
                let [lower, upper] = [false, true].map(|up| n(self.beside(v, a, up, u) - u));
                total = n(total + n(r * n(lower + upper)));
            }
        }
        let new = n(u + total);
        let drive = n(self.drive);
        if driven && drive != 0.0 { n(new + n(drive * self.value(v - points))) } else { new }
    }

    /// The value at `steps` along the axes from vertex `v`, whose own value is `u`.
    #[inline(never)]
    fn at(&self, v: usize, steps: &[(usize, isize)], u: f64) -> f64 {
        let mut w = v;
        for &(a, by) in steps {
            for _ in 0..by.unsigned_abs() {
                w = match self.across(w, a, by > 0) {
                    Ok(x) => x,
                    Err(true) => return 0.0,
                    Err(false) if self.boundary == 2 => w, // (an axis of one point)
                    Err(false) => return u,
                };
            }
        }
        if w == v { u } else { self.value(w) }
    }

    /// The new value of the `k`-th own vertex ([`MODEL_FOURTH_ORDER`]; in `f32` every result is rounded to it, which gives the
    /// operations of `f32`).
    #[inline(never)]
    fn fourth_order_update(&self, k: usize) -> f64 {
        let (v, u) = (self.own[k] as usize, self.u[k]);
        let single = self.model == MODEL_FOURTH_ORDER_SINGLE;
        let n = |x: f64| if single { x as f32 as f64 } else { x };
        let r = n(self.r);
        if r == 0.0 {
            return u;
        }
        let (mut near, mut diagonal, mut far) = (0.0f64, 0.0f64, 0.0f64);
        for a in 0..self.ndim {
            let [lower, upper] = [-1, 1].map(|s| n(self.at(v, &[(a, s)], u) - u));
            near = n(near + n(lower + upper));
        }
        for a in 0..self.ndim {
            for b in a + 1..self.ndim {
                for (s, t) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                    diagonal = n(diagonal + n(self.at(v, &[(a, s), (b, t)], u) - u));
                }
            }
        }
        for a in 0..self.ndim {
            for s in [-2, 2] {
                far = n(far + n(self.at(v, &[(a, s)], u) - u));
            }
        }
        let sum = n(n(n(-4.0 * self.ndim as f64 * near) + n(2.0 * diagonal)) + far);
        n(u - n(r * sum))
    }

    /// [`State::flux_update`] in `f32` ([`MODEL_FLUX_SINGLE`]): the state holds `f32` values, kept as `f64`.
    fn flux_update_single(&self, k: usize) -> f32 {
        let (v, u) = (self.own[k] as usize, self.u[k] as f32);
        let first = self.step == 0;
        let r = if self.leapfrog && first { 0.5 * self.r as f32 } else { self.r as f32 };
        let mut acc = 0.0f32;
        for a in 0..self.ndim {
            let low = match self.across(v, a, false) {
                Ok(w) => -(r * (u - self.value(w) as f32)),
                Err(true) => -(r * (u - 0.0)),
                Err(false) => 0.0,
            };
            let high = match self.across(v, a, true) {
                Ok(w) => r * (self.value(w) as f32 - u),
                Err(true) => r * (0.0 - u),
                Err(false) => 0.0,
            };
            acc = if a == 0 { low + high } else { (acc + low) + high };
        }
        if !self.leapfrog || first {
            u + acc
        } else {
            (2.0 * u - self.prev[k] as f32) + acc
        }
    }

    /// The flux from `lo` on the lower side of a face to `hi` on its upper side ([`MODEL_HEAT_FIXED`]).
    fn fixed_flux(&self, q: Format, lo: f64, hi: f64) -> Option<f64> {
        if q.frac == 0 {
            return Some(self.r * (hi - lo));
        }
        // the nearest number, but for a stable step not more than the limit of one
        let (mut r, faces) = (q.to_fixed(self.r)?, 2 * self.ndim as i64);
        if self.r * faces as f64 <= 1.0 {
            r = r.min((1i64 << q.frac) / faces);
        }
        Some(q.from_fixed(q.mul(r, q.to_fixed(hi)? - q.to_fixed(lo)?)?))
    }

    /// The new value of the `k`-th own vertex ([`MODEL_HEAT_FIXED`]); `None` if a value left a format.
    fn fixed_update(&self, k: usize) -> Option<f64> {
        let (v, u, own) = (self.own[k] as usize, self.u[k], self.format());
        // in fixed point a sum of whole numbers of units: one large flux can cancel another
        let units = |x: f64| x * (1u64 << own.frac) as f64;
        let (mut acc, mut sum) = (0.0f64, units(u) as i128);
        for a in 0..self.ndim {
            for up in [false, true] {
                let gained = match self.across(v, a, up) {
                    Err(false) => 0.0,
                    face => {
                        let (x, q) = match face {
                            Ok(w) => (self.value(w), own.of_face(self.format_of(w))),
                            Err(_) => (0.0, own),
                        };
                        if up { self.fixed_flux(q, u, x)? } else { -self.fixed_flux(q, x, u)? }
                    }
                };
                acc = if a == 0 && !up { gained } else { acc + gained };
                if own.frac > 0 {
                    sum += units(gained) as i128;
                }
            }
        }
        if own.frac == 0 {
            return Some(u + acc);
        }
        if sum.unsigned_abs() >= 1u128 << (own.int + own.frac) {
            return None;
        }
        Some(own.from_fixed(sum as i64))
    }

    fn step(&mut self) -> i32 {
        if !self.ready {
            return STEP_MISSING_GHOST;
        }
        if self.out_of_range {
            return STEP_OUT_OF_RANGE;
        }
        if Self::on_a_grid(self.model) {
            if let Some(f) = self.flows[..self.n_flows].iter().rfind(|f| f.0 <= self.step) {
                (self.courant, self.flow_negative) = (f.1, f.2);
            }
            for k in 0..self.n_own {
                self.next[k] = match self.model {
                    MODEL_FLUX => self.flux_update(k),
                    MODEL_FLUX_SINGLE => self.flux_update_single(k) as f64,
                    MODEL_UPWIND => self.upwind_update(k),
                    MODEL_UPWIND_SINGLE => self.upwind_update_single(k) as f64,
                    MODEL_DIFFUSION => self.diffusion_update(k),
                    MODEL_DIFFUSION_SINGLE => self.diffusion_update_single(k) as f64,
                    MODEL_FOURTH_ORDER | MODEL_FOURTH_ORDER_SINGLE => self.fourth_order_update(k),
                    _ => self.pair_update(k),
                };
            }
            if self.leapfrog && matches!(self.model, MODEL_FLUX | MODEL_FLUX_SINGLE) {
                self.prev[..self.n_own].copy_from_slice(&self.u[..self.n_own]);
                self.n_init = 0;
            }
            let missing = (0..LINKS_MAX).any(|f| self.kind[f] == BC_INTERFACE && !self.got[f]);
            return self.finish_step(missing);
        }
        if self.model == MODEL_HEAT_FIXED {
            for k in 0..self.n_own {
                match self.fixed_update(k) {
                    Some(x) => self.next[k] = x,
                    None => {
                        self.out_of_range = true;
                        return STEP_OUT_OF_RANGE;
                    }
                }
            }
            let missing = (0..LINKS_MAX).any(|f| self.kind[f] == BC_INTERFACE && !self.got[f]);
            return self.finish_step(missing);
        }
        let missing = (0..LINKS_MAX).any(|f| self.kind[f] == BC_INTERFACE && !self.got[f]);
        let (nx, ny, r) = (self.nx, self.ny, self.r);
        let (nu2, half_nu2, first) = (self.nu2, 0.5 * self.nu2, self.step == 0);
        for k in 0..self.n_own {
            let v = self.own[k] as usize;
            let u = self.u[k];
            self.next[k] = match self.model {
                #[cfg(feature = "mlp")]
                MODEL_MLP => mlp::update(v, u, &|w| self.value(w)),
                MODEL_WAVE_GRID => {
                    let (i, j) = (v % nx, v / nx);
                    if i == 0 || j == 0 || i == nx - 1 || j == ny - 1 {
                        0.0
                    } else {
                        let lap = (self.value(v - 1) - 2.0 * u + self.value(v + 1))
                            + (self.value(v - nx) - 2.0 * u + self.value(v + nx));
                        if first {
                            u + half_nu2 * lap
                        } else {
                            2.0 * u - self.prev[k] + nu2 * lap
                        }
                    }
                }
                _ => {
                    let (i, j) = (v % nx, v / nx);
                    if i == 0 || j == 0 || i == nx - 1 || j == ny - 1 {
                        u
                    } else {
                        u + r * ((self.value(v - 1) - 2.0 * u + self.value(v + 1))
                            + (self.value(v - nx) - 2.0 * u + self.value(v + nx)))
                    }
                }
            };
        }
        if self.model == MODEL_WAVE_GRID {
            self.prev[..self.n_own].copy_from_slice(&self.u[..self.n_own]);
        }
        self.finish_step(missing)
    }

    fn finish_step(&mut self, missing: bool) -> i32 {
        self.u[..self.n_own].copy_from_slice(&self.next[..self.n_own]);
        self.got = [false; LINKS_MAX];
        self.step += 1;
        self.stepped = true;
        if missing {
            STEP_MISSING_GHOST
        } else {
            STEP_OK
        }
    }
}

/// Whether vertex `v` is a network input (always false without the `mlp` feature).
fn mlp_is_input(v: usize) -> bool {
    #[cfg(feature = "mlp")]
    {
        mlp::is_input(v)
    }
    #[cfg(not(feature = "mlp"))]
    {
        let _ = v;
        false
    }
}

/// The network model (feature `mlp`): `mlp-core`'s `.dynm` file built into the solver
/// (`models/test-67-48-48-8.dynm`, written by `scripts/make_split_test_model.py`; replace the file to run another
/// model). Each row computes `act((Σ_{i ascending} W[j][i]·x_i) + b_j)` from the previous layer's values, the
/// same operations in the same order as `mlp_core::Mlp::eval_point`, then the output clip on the last layer.
#[cfg(feature = "mlp")]
mod mlp {
    use mlp_core::{activate, clip_value, mlp_over, MlpStatic, LAYER_MAX, LOAD_OK};

    /// The model built into this solver.
    pub static MODEL: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/models/test-67-48-48-8.dynm"));

    /// The network, read in place from [`MODEL`] (issue #430: no second copy in a load buffer)
    static mut NET: MlpStatic = mlp_over(MODEL);
    /// First vertex of each layer (layer 0 = the inputs) and the number of vertices.
    static mut OFF: [usize; LAYER_MAX + 2] = [0; LAYER_MAX + 2];
    static mut LAYERS: usize = 0;

    fn net() -> &'static mut MlpStatic {
        unsafe { &mut *core::ptr::addr_of_mut!(NET) }
    }
    fn off() -> &'static mut [usize; LAYER_MAX + 2] {
        unsafe { &mut *core::ptr::addr_of_mut!(OFF) }
    }

    /// Loads the model; returns the number of vertices (inputs and all rows), or None.
    pub fn init() -> Option<usize> {
        let m = net();
        if m.model_load(MODEL.len()) != LOAD_OK {
            return None;
        }
        let o = off();
        o[0] = 0;
        o[1] = m.n_in();
        for l in 0..m.n_layers() {
            o[l + 2] = o[l + 1] + m.layer(l).n_out;
        }
        unsafe { LAYERS = m.n_layers() };
        Some(o[m.n_layers() + 1])
    }

    pub fn is_input(v: usize) -> bool {
        v < off()[1]
    }

    /// The new value of vertex `v` (an input keeps its value).
    pub fn update(v: usize, u: f64, value: &dyn Fn(usize) -> f64) -> f64 {
        let (m, o, layers) = (net(), off(), unsafe { LAYERS });
        if v < o[1] {
            return u;
        }
        let l = (1..=layers).rev().find(|&l| v >= o[l]).unwrap_or(1); // v is a row of layer l (1-based)
        let ly = m.layer(l - 1);
        let j = v - o[l];
        let w_row = ly.w_off + j * ly.n_in;
        let mut acc = 0.0f64;
        for i in 0..ly.n_in {
            acc += m.param(w_row + i) * value(o[l - 1] + i);
        }
        acc += m.param(ly.w_off + ly.n_in * ly.n_out + j);
        let y = activate(ly.act, acc);
        match m.clip() {
            Some((lo, hi)) if l == layers => clip_value(y, lo, hi),
            _ => y,
        }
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
        s.kind[face as usize] = kind;
        s.param[face as usize] = param;
        s.ready = false;
    }
}

/// The most links this solver takes (issue #594): more than the four of a solver without this export.
#[no_mangle]
pub extern "C" fn dyne_max_links() -> u32 {
    LINKS_MAX as u32
}

/// Checks the plan and sets the initial field. The block arguments of the 2D interface are not used: the plan
/// came through `dyne_cfg`. 0 = ready, −1 = a list is too long, −2 = bad model or grid, [`INIT_BAD_PLAN`].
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

/// One `KIND_IFACE_BAND` message per link, with the values of its send list.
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

/// One step; `STEP_MISSING_GHOST` if a link's values had not arrived (their previous values were used).
#[no_mangle]
pub extern "C" fn dyne_step() -> i32 {
    state().step()
}

/// Sets the step number of a device that joins a run as a new device (issue #415): its next `dyne_step` computes
/// step `step`, its messages are tagged with it, and only messages of that step are accepted. Allowed after
/// `dyne_init2d` and before the first `dyne_step` since; returns 0, or −1 otherwise. Only the step number changes: the
/// values stay the initial ones. The wave's start formula is used only at step 0, so a wave block that joins at a
/// later step takes the leapfrog step with `u^{n−1} = 0`, as the PC reference does with the same initial state.
#[no_mangle]
pub extern "C" fn dyne_set_step(step: u64) -> i32 {
    let s = state();
    if !s.ready || s.stepped {
        return -1;
    }
    s.step = step;
    0
}

/// Number of vertices this device runs.
#[no_mangle]
pub extern "C" fn dyne_len() -> u32 {
    state().n_own as u32
}

/// The value of the `k`-th own vertex (in increasing vertex order).
#[no_mangle]
pub extern "C" fn dyne_get(k: u32) -> f64 {
    let s = state();
    if (k as usize) < s.n_own {
        s.u[k as usize]
    } else {
        f64::NAN
    }
}

/// Steps done.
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
