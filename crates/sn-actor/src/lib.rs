//! sn-actor: one small model of a converted model (`dyne partition --ai-mode structure-native`), as a WebAssembly solver
//! on the interface of `split-actor` (`dyne_wire::abi::field2d`), so the firmware `node-esp32` runs it unchanged (issue
//! #574).
//!
//! # What it computes
//!
//! The form of `dyne_split::sn::Model`, for the places of one part: per place the shared function `phi` over every
//! neighbour, the results added in the order of the neighbours' numbers, and `psi` of the place's own values, that sum,
//! the boundary's mark, the values from outside and the global model's correction. Either both are small dense networks,
//! or both are linear. The configuration (`dyne_wire::abi::small_model`) gives the weights, the neighbours and the input.
//!
//! # One use of the model
//!
//! takes `rounds` calls of `dyne_step`, and one more with a global model:
//!
//! 1. first call: the values of border places go to the neighbours, and the part's summary to the global model. Nothing is
//!    computed but the sum of the summary;
//! 2. second call: the correction arrives, and the first round is computed from it and the values that came before;
//! 3. every further call is a further round: border values out, neighbours' values in, compute.
//!
//! Every link carries one message per call; where the list above has nothing for it, the message is empty. The output of
//! one use is the input of the next, for a model with as many outputs as inputs.
//!
//! # New input at every use
//!
//! Between two uses, and before the first, [`dyne_input`] gives the next use's input in place of that output or of the
//! configuration's (issue #608): all values, in order. A model with other numbers of outputs than inputs can only be used again
//! this way.
//!
//! # A linear system solved by iteration
//!
//! The third form (`FORM_ITERATION`, issue #575) is one part of a system `u_i = c_i + sum_j w_ij u_j`, as a Poisson problem gives
//! it, with the global component of `dyne_split::global` on a larger device. What travels when is described at
//! `FORM_ITERATION`; the operations are those of `dyne_split::global::solve_plan`.
//!
//! # Bit-exactness
//!
//! Every operation is that of `dyne_split::sn::Model::place_output` and `summary_of`, in the same order, in `f64` or in
//! `f32`. The mathematical functions are the same source file (`dyne_split::num`).
//!
//! `no_std`, static memory. Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg_attr(target_arch = "wasm32", no_std)]

use dyne_wire as wire;
use dyne_wire::abi::field2d::*;
use dyne_wire::abi::small_model::*;
use dyne_wire::abi::split::{CFG_BITS_HI, CFG_CLEAR, CFG_EXACT, CFG_MODEL, CFG_SUBSTEPS, INIT_BAD_PLAN};

#[allow(dead_code)]
#[path = "../../dyne-split/src/num.rs"]
mod num;

/// Room for everything the configuration gives and a step needs, in words of eight bytes.
#[cfg(not(any(feature = "small", feature = "medium")))]
const WORDS: usize = (16 * 65536 - RESERVED) / 8;
#[cfg(all(feature = "medium", not(feature = "small")))]
const WORDS: usize = (4 * 65536 - RESERVED) / 8;
#[cfg(feature = "small")]
const WORDS: usize = (65536 - RESERVED) / 8;
/// The stack (8 KiB), the message area and the other static data.
const RESERVED: usize = 8192 + 5632 + 2560;

/// Most values over one link: what fits one datagram of `node-esp32`.
pub const LINK_MAX: usize = 170;
/// Most values sent in one call over all links together.
const SENT_MAX: usize = 4 * LINK_MAX;
const SCRATCH_CAP: usize = LINKS_MAX * (4 + 24 + 8) + 8 * SENT_MAX + 4;

/// A number of the model's format. Every operation is one of IEEE 754 in that format.
trait Real: Copy + 'static + core::ops::Add<Output = Self> + core::ops::Sub<Output = Self> + core::ops::Mul<Output = Self> + core::ops::Div<Output = Self> + PartialOrd {
    const FORMAT: num::Format;
    /// The smallest number above 0
    const TINY: f64;
    fn of(x: f64) -> Self;
    fn wide(self) -> f64;
}

impl Real for f64 {
    const FORMAT: num::Format = num::Format::F64;
    const TINY: f64 = f64::from_bits(1);
    fn of(x: f64) -> f64 {
        x
    }
    fn wide(self) -> f64 {
        self
    }
}

impl Real for f32 {
    const FORMAT: num::Format = num::Format::F32;
    const TINY: f64 = f32::from_bits(1) as f64;
    fn of(x: f64) -> f32 {
        x as f32
    }
    fn wide(self) -> f64 {
        f64::from(self)
    }
}

/// The activations as `mlp-core` numbers them, with the formulas of `dyne_split::dense::Arithmetic` and Dyne's own
/// functions: 0 none, 1 tanh, 2 relu, 3 sigmoid, 4 elu, 5 leaky relu.
fn activate<R: Real>(act: u32, z: R) -> R {
    let n = R::FORMAT;
    let positive = z > R::of(0.0);
    match act {
        1 => R::of(n.tanh(z.wide())),
        2 if positive => z,
        2 => R::of(0.0),
        3 => R::of(n.sigmoid(z.wide())),
        4 | 5 if positive => z,
        4 => R::of(n.exp(z.wide())) - R::of(1.0),
        5 => R::of(0.01) * z,
        _ => z,
    }
}

/// A piece of the room: where it starts and how many items it has.
#[derive(Clone, Copy)]
struct Piece {
    at: usize,
    len: usize,
}

const NONE: Piece = Piece { at: 0, len: 0 };

struct State {
    model: u32,
    substeps: u64,
    bits_hi: u64,
    /// The list that is being given; `LISTS` when none is
    list: usize,
    lists: [Piece; LISTS],
    given: [bool; LISTS],
    /// Words in use, and whether the configuration was more than the room or malformed
    used: usize,
    full: bool,
    malformed: bool,
    kind: [u32; LINKS_MAX],
    param: [u64; LINKS_MAX],
    got: [bool; LINKS_MAX],
    ready: bool,
    /// A use of the model has ended: `next` holds its output
    computed: bool,
    /// How many input values [`dyne_input`] gave for the next use
    fresh: usize,
    step: u64,
    rejected: u64,
    /// What the global model said last: the correction; for an iteration the order, and the corrections of this part and of
    /// the neighbour on every face
    correction: f64,
    order: f64,
    beside: [f64; LINKS_MAX],
    /// For an iteration: the sums of the residuals and of their squares
    sums: [f64; 2],
    /// Work space: the values of every slot, the own places' output, the sum of the messages, and two layers
    values: Piece,
    next: Piece,
    sum: Piece,
    a: Piece,
    b: Piece,
    scratch: [u8; SCRATCH_CAP],
}

static mut S: State = State {
    model: 0,
    substeps: 0,
    bits_hi: 0,
    list: LISTS,
    lists: [NONE; LISTS],
    given: [false; LISTS],
    used: 0,
    full: false,
    malformed: false,
    kind: [BC_DIRICHLET; LINKS_MAX],
    param: [0; LINKS_MAX],
    got: [false; LINKS_MAX],
    ready: false,
    computed: false,
    fresh: 0,
    step: 0,
    rejected: 0,
    correction: 0.0,
    order: ORDER_STOP,
    beside: [0.0; LINKS_MAX],
    sums: [0.0; 2],
    values: NONE,
    next: NONE,
    sum: NONE,
    a: NONE,
    b: NONE,
    scratch: [0; SCRATCH_CAP],
};
static mut ROOM: [u64; WORDS] = [0; WORDS];

fn state() -> &'static mut State {
    // SAFETY: a module has one thread, and no export calls another
    unsafe { &mut *core::ptr::addr_of_mut!(S) }
}

/// A piece of the room as items of type `T` (`u32`, `f32` or `f64`).
fn read<T: Copy>(p: Piece) -> &'static [T] {
    debug_assert!(p.at * 8 + p.len * core::mem::size_of::<T>() <= WORDS * 8);
    // SAFETY: every piece was given by `take` or grown by `push` within the room, starts at a whole word, and any bits
    // are a value of these types. Pieces do not overlap, and a piece being written is not read at the same time
    unsafe { core::slice::from_raw_parts((core::ptr::addr_of!(ROOM) as *const u64).add(p.at) as *const T, p.len) }
}

fn write<T: Copy>(p: Piece) -> &'static mut [T] {
    debug_assert!(p.at * 8 + p.len * core::mem::size_of::<T>() <= WORDS * 8);
    // SAFETY: as `read`
    unsafe { core::slice::from_raw_parts_mut((core::ptr::addr_of_mut!(ROOM) as *mut u64).add(p.at) as *mut T, p.len) }
}

fn words(len: usize, size: usize) -> Option<usize> {
    len.checked_mul(size).map(|b| b.div_ceil(8))
}

/// What a configuration says, checked.
#[derive(Clone, Copy)]
struct Shape {
    ci: usize,
    co: usize,
    net: bool,
    iteration: bool,
    global: Option<usize>,
    phi: usize,
    psi: usize,
    sets: usize,
    terms: usize,
    received: [usize; LINKS_MAX],
    own: usize,
    dim: usize,
}

impl State {
    fn shape_list(&self) -> &'static [u32] {
        read(self.lists[LIST_SHAPE as usize])
    }

    fn shape(&self) -> Shape {
        let s = self.shape_list();
        let at = |k: usize| s[k] as usize;
        Shape {
            ci: at(SHAPE_VALUES_IN),
            co: at(SHAPE_VALUES_OUT),
            net: s[SHAPE_FORM] == FORM_NETWORK,
            iteration: s[SHAPE_FORM] == FORM_ITERATION,
            global: Some(at(SHAPE_GLOBAL_FACE)).filter(|&f| f < LINKS_MAX),
            phi: at(SHAPE_PHI_LAYERS),
            psi: at(SHAPE_PSI_LAYERS),
            sets: at(SHAPE_SETS),
            terms: at(SHAPE_TERMS),
            received: core::array::from_fn(|f| at(SHAPE_RECEIVED + f)),
            own: self.lists[LIST_PLACES as usize].len / 3,
            dim: self.lists[LIST_PROJECTION as usize].len / at(SHAPE_VALUES_IN).max(1),
        }
    }

    fn single(&self) -> bool {
        self.model == MODEL_SMALL_SINGLE
    }

    fn push(&mut self, x: f64) {
        if self.list >= LISTS {
            self.malformed = true;
            return;
        }
        let l = self.lists[self.list];
        let whole = self.list < LIST_INPUT as usize;
        let size = if whole || self.single() { 4 } else { 8 };
        match words(l.len + 1, size).map(|w| l.at + w) {
            Some(end) if end <= WORDS => self.used = end,
            _ => {
                self.full = true;
                return;
            }
        }
        let l = Piece { len: l.len + 1, ..l };
        self.lists[self.list] = l;
        if whole {
            self.malformed |= !(0.0..4294967296.0).contains(&x);
            write::<u32>(l)[l.len - 1] = x as u32;
        } else if size == 4 {
            write::<f32>(l)[l.len - 1] = x as f32;
        } else {
            write::<f64>(l)[l.len - 1] = x;
        }
    }

    fn cfg(&mut self, key: u32, value: f64) {
        self.ready = false;
        match key {
            CFG_BITS_HI => self.bits_hi = value as u64 & 0xFFFF_FFFF,
            k if (CFG_EXACT..CFG_EXACT + 4096).contains(&k) => self.cfg(k - CFG_EXACT, f64::from_bits(self.bits_hi << 32 | (value as u64 & 0xFFFF_FFFF))),
            CFG_MODEL => self.model = value as u32,
            CFG_SUBSTEPS => self.substeps = value as u64,
            CFG_CLEAR => {
                (self.lists, self.given, self.list) = ([NONE; LISTS], [false; LISTS], LISTS);
                (self.used, self.full, self.malformed) = (0, false, false);
            }
            CFG_LIST => match value as usize {
                n if n < LISTS && !self.given[n] => {
                    (self.list, self.given[n]) = (n, true);
                    self.lists[n] = Piece { at: self.used, len: 0 };
                }
                _ => (self.list, self.malformed) = (LISTS, true),
            },
            CFG_ITEM => self.push(value),
            _ => self.malformed = true,
        }
    }

    /// `len` numbers of the model's format from the free room.
    fn take(&mut self, len: usize) -> Option<Piece> {
        let p = Piece { at: self.used, len };
        let end = self.used.checked_add(words(len, if self.single() { 4 } else { 8 })?)?;
        if end > WORDS {
            return None;
        }
        self.used = end;
        Some(p)
    }

    /// The layers `from..from + n` of the shape list as `(inputs, outputs, activation)`.
    fn layer(&self, k: usize) -> (usize, usize, u32) {
        let l = &self.shape_list()[SHAPE_LEN + 3 * k..];
        (l[0] as usize, l[1] as usize, l[2])
    }

    /// Whether the lists fit each other, so that no step reads outside them: the numbers of weights, or `None`.
    fn fits(&self) -> Option<()> {
        let all = self.shape_list();
        if self.malformed || all.len() < SHAPE_LEN || all[..SHAPE_LEN].iter().any(|&x| x > 1 << 20) {
            return None;
        }
        let s = self.shape();
        let yes = |b: bool| b.then_some(());
        let rounds = all[SHAPE_ROUNDS] as usize;
        yes(s.ci > 0 && s.co > 0 && s.own > 0 && rounds > 0 && (rounds == 1 || s.ci == s.co) && all[SHAPE_FORM] <= FORM_ITERATION)?;
        yes(!s.iteration || (s.ci == 1 && s.co == 1 && rounds as u64 + 1 == ITERATION_CALLS && s.global.is_some() && s.dim == 1 && s.sets == 0))?;
        yes(all.len() == SHAPE_LEN + 3 * (s.phi + s.psi))?;
        // a call before the rounds, for the global model; a part it does not reach makes it with the others
        let lead = self.substeps.checked_sub(rounds as u64)?;
        yes(lead == 1 || (lead == 0 && s.global.is_none()))?;
        let len = |l: u32| self.lists[l as usize].len;
        yes(len(LIST_PLACES) == 3 * s.own && len(LIST_NEIGHBORS) % 2 == 0)?;
        yes(len(LIST_INPUT) == s.own.checked_mul(s.ci)? && len(LIST_OUTSIDE) == s.own.checked_mul(s.co)?)?;
        yes(len(LIST_PROJECTION) == s.dim * s.ci && (s.dim > 0) == s.global.is_some())?;
        // the weights
        let block = s.ci.checked_mul(s.co)?;
        let mut weights = if s.net { s.terms.checked_mul(3)? } else if s.iteration { s.terms } else { block.checked_mul(s.sets.checked_add(s.terms.checked_mul(2)?)?)? };
        if s.net {
            yes(s.phi > 0 && s.psi > 0)?;
            let message = self.layer(s.phi - 1).1;
            let mut width = 2 * s.ci + 3;
            for k in 0..s.phi + s.psi {
                if k == s.phi {
                    width = s.ci + message + 2 + s.co;
                }
                let (n_in, n_out, act) = self.layer(k);
                yes(n_in == width && n_out > 0 && n_out <= 1 << 20 && act <= 5)?;
                weights = weights.checked_add(n_in.checked_add(1)?.checked_mul(n_out)?)?;
                width = n_out;
            }
            yes(width == s.co)?;
        } else {
            yes(s.phi + s.psi == 0)?;
        }
        yes(weights == len(LIST_WEIGHTS))?;
        // the places, their neighbours, and the links
        let slots = s.own + s.received.iter().sum::<usize>();
        let (places, neighbors) = (read::<u32>(self.lists[LIST_PLACES as usize]), read::<u32>(self.lists[LIST_NEIGHBORS as usize]));
        let mut end = 0;
        for p in places.chunks_exact(3) {
            yes(p[0] >= end && p[0] as usize * 2 <= neighbors.len() && p[2] <= 3 && (s.net || s.iteration || (p[1] as usize) < s.sets))?;
            yes(!s.net || p[2] & PLACE_CLASSICAL == 0)?;
            end = p[0];
        }
        yes(end as usize * 2 == neighbors.len() && neighbors.chunks_exact(2).all(|n| (n[0] as usize) < slots && (n[1] as usize) < s.terms))?;
        let mut sent = s.dim;
        for f in 0..LINKS_MAX {
            let send = read::<u32>(self.lists[LIST_SEND as usize + f]);
            yes(send.iter().all(|&k| (k as usize) < s.own))?;
            let values = send.len().max(s.received[f]).checked_mul(s.ci)?;
            sent += send.len() * s.ci;
            let link = self.kind[f] == BC_INTERFACE;
            yes(values <= LINK_MAX && (link || values == 0))?;
            yes(s.global != Some(f) || (link && values == 0 && s.dim <= LINK_MAX))?;
        }
        yes(sent <= SENT_MAX)?;
        Some(())
    }

    fn init(&mut self) -> i32 {
        (self.ready, self.computed, self.fresh, self.step, self.got, self.correction) = (false, false, 0, 0, [false; LINKS_MAX], 0.0);
        (self.order, self.beside, self.sums) = (ORDER_STOP, [0.0; LINKS_MAX], [0.0; 2]);
        if self.model != MODEL_SMALL && !self.single() {
            return -2;
        }
        if self.full {
            return -1;
        }
        if self.fits().is_none() {
            return INIT_BAD_PLAN;
        }
        let s = self.shape();
        let message = if s.net { self.layer(s.phi - 1).1 } else { s.co };
        let widest = (0..s.phi + s.psi).map(|k| self.layer(k)).map(|(i, o, _)| i.max(o)).max().unwrap_or(0);
        let slots = s.own + s.received.iter().sum::<usize>();
        // (a start again without a new configuration takes the same room again)
        let before = self.used;
        let mut work = || -> Option<[Piece; 5]> { Some([self.take(slots * s.ci)?, self.take(s.own * s.co)?, self.take(message)?, self.take(widest)?, self.take(widest)?]) };
        let Some([values, next, sum, a, b]) = work() else {
            self.used = before;
            return -1;
        };
        self.used = before;
        (self.values, self.next, self.sum, self.a, self.b) = (values, next, sum, a, b);
        if self.single() {
            self.start::<f32>()
        } else {
            self.start::<f64>()
        }
        self.ready = true;
        0
    }

    fn start<R: Real>(&mut self) {
        let input = read::<R>(self.lists[LIST_INPUT as usize]);
        let values = write::<R>(self.values);
        values.fill(R::of(f64::NAN));
        values[..input.len()].copy_from_slice(input);
    }

    /// How many values [`State::input`] takes: none for an iteration, whose values are its state.
    fn input_len(&self) -> usize {
        if !self.ready || self.shape_list()[SHAPE_FORM] == FORM_ITERATION {
            return 0;
        }
        self.lists[LIST_INPUT as usize].len
    }

    /// Input value `k` of the next use.
    fn input(&mut self, k: usize, x: f64) -> i32 {
        let len = self.input_len();
        if k >= len || self.step % self.substeps != 0 || (k != 0 && k != self.fresh) {
            return INPUT_REFUSED;
        }
        self.fresh = k + 1;
        let values = Piece { len, ..self.values };
        if self.single() {
            write::<f32>(values)[k] = x as f32;
        } else {
            write::<f64>(values)[k] = x;
        }
        INPUT_OK
    }

    /// Which call of a use of the model comes next, whether the neighbours' values travel in it, and whether it computes
    /// a round.
    fn call(&self) -> (u64, bool, bool) {
        let c = self.step % self.substeps;
        if self.shape_list()[SHAPE_FORM] == FORM_ITERATION {
            return (c, c == 0, true);
        }
        let lead = self.substeps != u64::from(self.shape_list()[SHAPE_ROUNDS]);
        (c, !lead || c != 1, !lead || c > 0)
    }

    /// Component `k` of the summary: the sum over the own places and values, divided by the number of places.
    fn summary<R: Real>(&self, s: &Shape, k: usize) -> f64 {
        let row = &read::<R>(self.lists[LIST_PROJECTION as usize])[k * s.ci..(k + 1) * s.ci];
        let values = read::<R>(self.values);
        let mut acc = R::of(0.0);
        for place in values[..s.own * s.ci].chunks_exact(s.ci) {
            for (&w, &v) in row.iter().zip(place) {
                acc = acc + w * v;
            }
        }
        (acc / R::of(s.own as f64)).wide()
    }

    fn outbox_read(&mut self, cap: usize) -> usize {
        if !self.ready {
            return 0;
        }
        if self.single() {
            self.outbox::<f32>(cap)
        } else {
            self.outbox::<f64>(cap)
        }
    }

    fn outbox<R: Real>(&mut self, cap: usize) -> usize {
        let (s, (call, neighbors, _)) = (self.shape(), self.call());
        let cap = cap.min(SCRATCH_CAP);
        let mut used = 0;
        let mut band = [0u8; 8 * LINK_MAX];
        for f in 0..LINKS_MAX {
            if self.kind[f] != BC_INTERFACE {
                continue;
            }
            let mut n = 0;
            let mut put = |x: f64| {
                band[8 * n..8 * n + 8].copy_from_slice(&x.to_bits().to_le_bytes());
                n += 1;
            };
            if s.global == Some(f) {
                if s.iteration {
                    if call == 1 {
                        self.sums.iter().for_each(|&x| put(x));
                    }
                } else if call == 0 {
                    (0..s.dim).for_each(|k| put(self.summary::<R>(&s, k)));
                }
            } else if neighbors {
                let values = read::<R>(self.values);
                for &k in read::<u32>(self.lists[LIST_SEND as usize + f]) {
                    values[k as usize * s.ci..][..s.ci].iter().for_each(|v| put(v.wide()));
                }
            }
            let hdr = wire::Header { kind: wire::KIND_IFACE_BAND, quantity: wire::QTY_TEMPERATURE, src: self.param[f] as u32, step: self.step, t_us: 0 };
            let mut w = wire::MailboxWriter::new(&mut self.scratch[used..cap]);
            let _ = w.push(&hdr, &wire::Payload::IfaceBand { data: &band[..8 * n], count: n as u32, per_point: 1 });
            used += w.used();
        }
        if used + 4 <= cap {
            self.scratch[used..used + 4].fill(0);
        }
        used
    }

    fn inbox_write(&mut self, len: usize) -> i32 {
        if !self.ready {
            return INBOX_REJECTED;
        }
        let mut result = INBOX_OK;
        let mut pos = 0usize;
        while pos + 4 <= len {
            let n = u32::from_le_bytes([self.scratch[pos], self.scratch[pos + 1], self.scratch[pos + 2], self.scratch[pos + 3]]) as usize;
            if n == 0 {
                break;
            }
            if pos + 4 + n > len {
                return INBOX_MALFORMED;
            }
            let raw = pos + 4..pos + 4 + n;
            pos += 4 + n;
            let (hdr, payload) = match wire::decode(&self.scratch[raw]) {
                Ok((h, p, used)) if used == n => (h, p),
                _ => return INBOX_MALFORMED,
            };
            let (s, (call, neighbors, _)) = (self.shape(), self.call());
            let face = (0..LINKS_MAX).find(|&f| self.kind[f] == BC_INTERFACE && self.param[f] as u32 == hdr.src);
            let taken = match (face, payload) {
                (Some(f), wire::Payload::IfaceBand { data, count, per_point: 1 }) if hdr.step == self.step => {
                    let want = match s.global {
                        Some(g) if g == f && s.iteration => if call == 2 { 2 + (0..LINKS_MAX).filter(|&b| b != g && self.kind[b] == BC_INTERFACE).count() } else { 0 },
                        Some(g) if g == f => usize::from(call == 1),
                        _ if neighbors => s.received[f] * s.ci,
                        _ => 0,
                    };
                    let good = count as usize == want;
                    if good && s.global == Some(f) {
                        if want == 1 {
                            self.correction = wire::band_get(data, 0);
                        } else if want > 1 {
                            (self.order, self.correction) = (wire::band_get(data, 0), wire::band_get(data, 1));
                            for (k, b) in (0..LINKS_MAX).filter(|&b| b != f && self.kind[b] == BC_INTERFACE).enumerate() {
                                self.beside[b] = wire::band_get(data, 2 + k);
                            }
                        }
                    } else if good {
                        let at = (s.own + s.received[..f].iter().sum::<usize>()) * s.ci;
                        for k in 0..want {
                            let x = wire::band_get(data, k);
                            if self.model == MODEL_SMALL_SINGLE {
                                write::<f32>(self.values)[at + k] = x as f32;
                            } else {
                                write::<f64>(self.values)[at + k] = x;
                            }
                        }
                    }
                    good.then_some(f)
                }
                _ => None,
            };
            match taken {
                Some(f) => self.got[f] = true,
                None => {
                    self.rejected += 1;
                    result = INBOX_REJECTED;
                }
            }
        }
        result
    }

    /// The network of `layers` layers from layer `first`, whose weights start at `weights[at..]`, applied to the numbers
    /// in `a`, in place; the result is in `a` again, and the value is where its weights end.
    fn forward<R: Real>(&self, first: usize, layers: usize, weights: &[R], mut at: usize) -> usize {
        for k in first..first + layers {
            let (n_in, n_out, act) = self.layer(k);
            let (a, b) = (write::<R>(self.a), write::<R>(self.b));
            let (w, bias) = (&weights[at..at + n_in * n_out], &weights[at + n_in * n_out..][..n_out]);
            for (i, row) in w.chunks_exact(n_in).enumerate() {
                let mut acc = R::of(0.0);
                for (&w, &v) in row.iter().zip(a.iter()) {
                    acc = acc + w * v;
                }
                b[i] = activate(act, acc + bias[i]);
            }
            a[..n_out].copy_from_slice(&b[..n_out]);
            at += (n_in + 1) * n_out;
        }
        at
    }

    /// One round: the output of every own place from the values in the slots.
    fn round<R: Real>(&mut self) {
        let s = self.shape();
        let weights = read::<R>(self.lists[LIST_WEIGHTS as usize]);
        let values = read::<R>(self.values);
        let outside = read::<R>(self.lists[LIST_OUTSIDE as usize]);
        let neighbors = read::<u32>(self.lists[LIST_NEIGHBORS as usize]);
        let (next, sum) = (write::<R>(self.next), write::<R>(self.sum));
        let zero = R::of(0.0);
        let block = s.ci * s.co;
        let dot = |w: &[R], v: &[R]| w.iter().zip(v).fold(zero, |acc, (&w, &v)| acc + w * v);
        let mut from = 0;
        for (i, p) in read::<u32>(self.lists[LIST_PLACES as usize]).chunks_exact(3).enumerate() {
            let own = &values[i * s.ci..(i + 1) * s.ci];
            let list = &neighbors[2 * from..2 * p[0] as usize];
            from = p[0] as usize;
            sum.fill(zero);
            let g = R::of(if p[2] & PLACE_CLASSICAL != 0 { 0.0 } else { self.correction });
            let out = &mut next[i * s.co..(i + 1) * s.co];
            let outside = &outside[i * s.co..(i + 1) * s.co];
            if s.net {
                let phi = 3 * s.terms;
                let mut psi = 0;
                for n in list.chunks_exact(2) {
                    let (j, rel) = (n[0] as usize, 3 * n[1] as usize);
                    let a = write::<R>(self.a);
                    a[..s.ci].copy_from_slice(own);
                    a[s.ci..2 * s.ci].copy_from_slice(&values[j * s.ci..(j + 1) * s.ci]);
                    a[2 * s.ci..2 * s.ci + 3].copy_from_slice(&weights[rel..rel + 3]);
                    psi = self.forward(0, s.phi, weights, phi);
                    for (t, &v) in sum.iter_mut().zip(a.iter()) {
                        *t = *t + v;
                    }
                }
                if list.is_empty() {
                    psi = phi + (0..s.phi).map(|k| self.layer(k)).map(|(i, o, _)| (i + 1) * o).sum::<usize>();
                }
                let (a, m) = (write::<R>(self.a), sum.len());
                a[..s.ci].copy_from_slice(own);
                a[s.ci..s.ci + m].copy_from_slice(sum);
                a[s.ci + m] = R::of(f64::from(p[2] & PLACE_BOUNDARY));
                a[s.ci + m + 1..][..s.co].copy_from_slice(outside);
                a[s.ci + m + 1 + s.co] = g;
                self.forward(s.phi, s.psi, weights, psi);
                out.copy_from_slice(&a[..s.co]);
            } else {
                for n in list.chunks_exact(2) {
                    let (j, term) = (n[0] as usize, block * (s.sets + 2 * n[1] as usize));
                    let other = &values[j * s.ci..(j + 1) * s.ci];
                    for (o, t) in sum.iter_mut().enumerate() {
                        let a = dot(&weights[term + o * s.ci..][..s.ci], own);
                        let b = dot(&weights[term + block + o * s.ci..][..s.ci], other);
                        *t = *t + (a + b);
                    }
                }
                let set = &weights[block * p[1] as usize..][..block];
                for (o, y) in out.iter_mut().enumerate() {
                    *y = ((dot(&set[o * s.ci..][..s.ci], own) + sum[o]) + outside[o]) + g;
                }
            }
        }
    }

    /// `c_i + sum_j w_ij u_j` for the constant `c_i` and the place's `list` of slots and weights.
    fn swept<R: Real>(constant: R, list: &[u32], weights: &[R], values: &[R]) -> R {
        list.chunks_exact(2).fold(constant, |x, n| x + weights[n[1] as usize] * values[n[0] as usize])
    }

    /// One call of an iteration ([`FORM_ITERATION`]).
    fn iterate<R: Real>(&mut self, call: u64) {
        let s = self.shape();
        let zero = R::of(0.0);
        let (places, neighbors) = (read::<u32>(self.lists[LIST_PLACES as usize]), read::<u32>(self.lists[LIST_NEIGHBORS as usize]));
        let (weights, constants) = (read::<R>(self.lists[LIST_WEIGHTS as usize]), read::<R>(self.lists[LIST_OUTSIDE as usize]));
        let lists = (0..s.own).map(|i| &neighbors[if i == 0 { 0 } else { 2 * places[3 * i - 3] as usize }..2 * places[3 * i] as usize]);
        if call == 0 {
            let values = read::<R>(self.values);
            let factor = read::<R>(self.lists[LIST_PROJECTION as usize])[0];
            let (mut sum, mut squares, mut largest) = (zero, zero, zero);
            for (i, list) in lists.enumerate() {
                let r = Self::swept(constants[i], list, weights, values) - values[i];
                let scaled = r * factor;
                sum = sum + r;
                squares = squares + scaled * scaled;
                let size = if r < zero { zero - r } else { r };
                if size > largest {
                    largest = size;
                }
            }
            // (every square vanished although a residual is not zero: the smallest number above 0)
            let squares = if squares == zero && largest > zero { R::TINY } else { squares.wide() };
            self.sums = [sum.wide(), squares];
        } else if call == 2 && self.order != ORDER_STOP {
            let values = write::<R>(self.values);
            if self.order == ORDER_CORRECT {
                let mut add = |range: core::ops::Range<usize>, e: f64| values[range].iter_mut().for_each(|x| *x = *x + R::of(e));
                add(0..s.own, self.correction);
                let mut at = s.own;
                for f in 0..LINKS_MAX {
                    add(at..at + s.received[f], self.beside[f]);
                    at += s.received[f];
                }
            }
            let next = write::<R>(self.next);
            for (i, list) in lists.enumerate() {
                next[i] = Self::swept(constants[i], list, weights, values);
            }
            values[..s.own].copy_from_slice(next);
        }
    }

    fn step(&mut self) -> i32 {
        if !self.ready || (0..LINKS_MAX).any(|f| self.kind[f] == BC_INTERFACE && !self.got[f]) {
            return STEP_MISSING_GHOST;
        }
        let s = self.shape();
        let (call, _, computes) = self.call();
        // (either no new input or all of it)
        let given = self.fresh > 0;
        if call == 0 && ((given && self.fresh != self.input_len()) || (!given && self.computed && s.ci != s.co)) {
            return STEP_NO_INPUT;
        }
        if s.iteration {
            if self.single() {
                self.iterate::<f32>(call);
            } else {
                self.iterate::<f64>(call);
            }
        } else if computes {
            if self.single() {
                self.round::<f32>();
            } else {
                self.round::<f64>();
            }
            self.computed = true;
            if s.ci == s.co {
                // (both are lists of numbers of one size, whatever the format)
                let n = s.own * s.co;
                if self.single() {
                    write::<f32>(self.values)[..n].copy_from_slice(read::<f32>(self.next));
                } else {
                    write::<f64>(self.values)[..n].copy_from_slice(read::<f64>(self.next));
                }
            }
        }
        self.got = [false; LINKS_MAX];
        self.fresh = 0;
        self.step += 1;
        STEP_OK
    }

    fn held(&self) -> Piece {
        let s = self.shape();
        if self.computed {
            self.next
        } else {
            Piece { len: s.own * s.ci, ..self.values }
        }
    }
}

// ---------- WebAssembly exports (the 2D solver interface) ----------

/// Configuration pair (see the module documentation).
#[no_mangle]
pub extern "C" fn dyne_cfg(key: u32, value: f64) {
    state().cfg(key, value)
}

/// One face: `BC_INTERFACE` with the link id for every neighbour and for the global model; other faces are unused.
#[no_mangle]
pub extern "C" fn dyne_set_face(face: u32, kind: u32, param: u64) {
    let s = state();
    if (face as usize) < LINKS_MAX {
        (s.kind[face as usize], s.param[face as usize], s.ready) = (kind, param, false);
    }
}

/// The most links this solver takes (issue #594): more than the four of a solver without this export.
#[no_mangle]
pub extern "C" fn dyne_max_links() -> u32 {
    LINKS_MAX as u32
}

/// Checks the configuration. 0 = ready, −1 = more than this build has room for, −2 = not a small model,
/// [`INIT_BAD_PLAN`] = lists that do not fit each other. The arguments are not used.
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

/// One message per link.
#[no_mangle]
pub extern "C" fn dyne_outbox_read(ptr: u32, cap: u32) -> u32 {
    if ptr != dyne_msg_buf() {
        return 0;
    }
    state().outbox_read(cap as usize) as u32
}

/// Messages from the neighbours and the global model; returns `INBOX_*`.
#[no_mangle]
pub extern "C" fn dyne_inbox_write(ptr: u32, len: u32) -> i32 {
    if ptr != dyne_msg_buf() || len as usize > SCRATCH_CAP {
        return INBOX_MALFORMED;
    }
    state().inbox_write(len as usize)
}

/// How many input values one use of the model takes (0 for an iteration).
#[no_mangle]
pub extern "C" fn dyne_input_len() -> u32 {
    state().input_len() as u32
}

/// Input value `k` of the next use. `INPUT_OK`, or `INPUT_REFUSED` within a use or out of order; then nothing changed.
#[no_mangle]
pub extern "C" fn dyne_input(k: u32, value: f64) -> i32 {
    state().input(k as usize, value)
}

/// One call of a use of the model. `STEP_MISSING_GHOST` without a message on every link: nothing is computed then.
#[no_mangle]
pub extern "C" fn dyne_step() -> i32 {
    state().step()
}

/// The number of values [`dyne_get`] gives: the output of the last use, or the input before the first.
#[no_mangle]
pub extern "C" fn dyne_len() -> u32 {
    let s = state();
    if s.ready {
        s.held().len as u32
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn dyne_get(k: u32) -> f64 {
    let s = state();
    if k >= dyne_len() {
        f64::NAN
    } else if s.single() {
        f64::from(read::<f32>(s.held())[k as usize])
    } else {
        read::<f64>(s.held())[k as usize]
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
