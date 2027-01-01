//! [`Board`] behind the interface every solver of Dyne has (`dyne_wire::abi`), so that the boards' firmware runs it like
//! the others. A step of the problem has two calls of `dyne_step`, see `dyne_wire::abi::motion`.
//!
//! A message has the cells, or the shifts, as bytes: six of them in a whole number, which a 64-bit float holds exactly.
//! The wire format stays as it is.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
use dyne_wire as wire;
use wire::abi::field2d::{BC_INTERFACE, INBOX_MALFORMED, INBOX_OK, INBOX_REJECTED, STEP_MISSING_GHOST, STEP_OK};
use wire::abi::motion::*;

use crate::*;

const SCRATCH: usize = 4096;
/// The most bytes of a message's content that are packed, and its values.
const MOST: usize = MAX_CELLS;
const VALUES: usize = MOST / BYTES_PER_VALUE;

/// The configuration, the board, and what is between two calls.
pub struct Solver {
    board: Board,
    set: Setting,
    limit: u32,
    full: bool,
    picture: u32,
    areas: [Area; MAX_LINKS + 1],
    /// Numbers given with `CFG_AREA` so far.
    n_areas: usize,
    /// Per face: an interface, and its link.
    links: [Option<u32>; MAX_LINKS],
    ready: bool,
    begun: bool,
    /// Calls of `dyne_step` done.
    call: u64,
    got: [bool; MAX_LINKS],
    pub rejected: u64,
    input: [u8; MAX_CELLS],
    predicted: [[u8; MAX_CELLS]; AHEAD_MS.len()],
    pub scratch: [u8; SCRATCH],
}

/// Bytes as whole numbers of six, and back.
fn pack(bytes: &[u8], out: &mut [u8]) -> usize {
    let mut n = 0;
    for part in bytes.chunks(BYTES_PER_VALUE) {
        let x = part.iter().rev().fold(0u64, |x, &b| x << 8 | b as u64);
        out[n * 8..n * 8 + 8].copy_from_slice(&(x as f64).to_bits().to_le_bytes());
        n += 1;
    }
    n
}

fn unpack(x: f64, out: &mut [u8]) -> bool {
    let whole = x as u64;
    let bytes = whole.to_le_bytes();
    out.copy_from_slice(&bytes[..out.len()]);
    whole as f64 == x && bytes[out.len()..].iter().all(|&b| b == 0)
}

impl Solver {
    pub const NEW: Solver = Solver {
        board: Board::EMPTY,
        set: Setting { room: (0, 0), back: 0, step_ms: 0, oldest: 0, oldest_shift: 0 },
        limit: 0,
        full: false,
        picture: 0,
        areas: [Area { x: 0, y: 0, w: 0, h: 0 }; MAX_LINKS + 1],
        n_areas: 0,
        links: [None; MAX_LINKS],
        ready: false,
        begun: false,
        call: 0,
        got: [false; MAX_LINKS],
        rejected: 0,
        input: [0; MAX_CELLS],
        predicted: [[0; MAX_CELLS]; AHEAD_MS.len()],
        scratch: [0; SCRATCH],
    };

    pub fn cfg(&mut self, key: u32, value: f64) {
        self.ready = false;
        let v = value as u32;
        match key {
            wire::abi::split::CFG_CLEAR => self.n_areas = 0,
            CFG_ROOM_W => self.set.room.0 = v as usize,
            CFG_ROOM_H => self.set.room.1 = v as usize,
            CFG_BACK => self.set.back = v as usize,
            CFG_STEP_MS => self.set.step_ms = v as i32,
            CFG_OLDEST => self.set.oldest = v,
            CFG_OLDEST_SHIFT => self.set.oldest_shift = v,
            CFG_LIMIT => self.limit = v,
            CFG_FULL => self.full = v != 0,
            CFG_TEST_PICTURE => self.picture = v,
            CFG_AREA => {
                if let Some(a) = self.areas.get_mut(self.n_areas / 4) {
                    *[&mut a.x, &mut a.y, &mut a.w, &mut a.h][self.n_areas % 4] = v as usize;
                }
                self.n_areas += 1;
            }
            _ => {}
        }
    }

    pub fn face(&mut self, face: usize, kind: u32, param: u64) {
        if let Some(l) = self.links.get_mut(face) {
            (*l, self.ready) = ((kind == BC_INTERFACE).then_some(param as u32), false);
        }
    }

    /// 0: ready. -1: something does not fit this build, or the areas are not one for the board and one for every link.
    pub fn init(&mut self) -> i32 {
        let n = self.links.iter().filter(|l| l.is_some()).count();
        // (the links are on the first faces)
        let good = self.links[..n].iter().all(Option::is_some) && self.n_areas == 4 * (n + 1)
            && self.board.start(self.set, self.areas[0], &self.areas[1..=n], 0);
        if good && self.picture != 0 {
            let whole = Area { x: 0, y: 0, w: self.set.room.0, h: self.set.room.1 };
            self.board.recall(|k, cells| test_picture(self.picture, 0u32.wrapping_sub(k), whole, cells));
        }
        (self.ready, self.begun, self.call, self.rejected) = (good, false, 0, 0);
        self.got.fill(false);
        self.input.fill(0);
        self.predicted.iter_mut().for_each(|p| p.fill(0));
        if good { 0 } else { -1 }
    }

    /// Cells one step takes as its input: none if the solver makes its own picture.
    pub fn input_len(&self) -> usize {
        if self.ready && self.picture == 0 { self.board.own_cells() } else { 0 }
    }

    /// Cell `k` of the own area's next picture, 0 to 255. Not while a step is under way.
    pub fn take_input(&mut self, k: usize, value: f64) -> i32 {
        if k >= self.input_len() || self.begun || self.call % 2 == 1 {
            return wire::abi::small_model::INPUT_REFUSED;
        }
        self.input[k] = value.clamp(0.0, 255.0) as u8;
        wire::abi::small_model::INPUT_OK
    }

    fn step_number(&self) -> u32 {
        (self.call / 2) as u32
    }

    /// The step's picture, once, before its first messages.
    fn begin(&mut self) {
        if self.call % 2 == 0 && !self.begun {
            let (step, n) = (self.step_number(), self.board.own_cells());
            if self.picture != 0 {
                test_picture(self.picture, step, self.areas[0], &mut self.input);
            }
            self.board.begin(step, &self.input[..n]);
            self.begun = true;
        }
    }

    /// One message per link into `scratch`; how many bytes.
    pub fn outbox(&mut self, cap: usize) -> usize {
        if !self.ready {
            return 0;
        }
        self.begin();
        let (cap, mut used) = (cap.min(SCRATCH), 0);
        let mut bytes = [0u8; MOST];
        let mut band = [0u8; VALUES * 8];
        for (l, link) in self.links.iter().enumerate() {
            let Some(link) = *link else { break };
            let n = if self.call % 2 == 0 { self.board.cells_for(l, &mut bytes) } else { self.board.shifts_for(l, &mut bytes) };
            let n = pack(&bytes[..n], &mut band);
            let head = wire::Header { kind: wire::KIND_IFACE_BAND, quantity: wire::QTY_NONE, src: link, step: self.call, t_us: 0 };
            let mut w = wire::MailboxWriter::new(&mut self.scratch[used..cap]);
            let _ = w.push(&head, &wire::Payload::IfaceBand { data: &band[..8 * n], count: n as u32, per_point: 1 });
            used += w.used();
        }
        if used + 4 <= cap {
            self.scratch[used..used + 4].fill(0);
        }
        used
    }

    /// Takes the messages in the first `len` bytes of `scratch`.
    pub fn inbox(&mut self, len: usize) -> i32 {
        if !self.ready || len > SCRATCH {
            return INBOX_REJECTED;
        }
        self.begin();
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
            let link = self.links.iter().position(|&l| l == Some(head.src));
            let taken = match (link, payload) {
                (Some(l), wire::Payload::IfaceBand { data, count, per_point: 1 }) if head.step == self.call => {
                    let (cells, step) = (self.call % 2 == 0, self.step_number());
                    let want = if cells { self.board.cells_from(l) } else { self.board.shifts_from(l) };
                    let mut bytes = [0u8; MOST];
                    let good = count as usize == want.div_ceil(BYTES_PER_VALUE)
                        && bytes[..want].chunks_mut(BYTES_PER_VALUE).enumerate().all(|(i, b)| unpack(wire::band_get(data, i), b));
                    // (a message that comes twice was taken the first time)
                    let took = good && (self.got[l]
                        || if cells { self.board.take_cells(l, step, &bytes[..want]) } else { self.board.take_shifts(l, step, &bytes[..want]) });
                    self.got[l] |= took;
                    took
                }
                _ => false,
            };
            if !taken {
                self.rejected += 1;
                result = INBOX_REJECTED;
            }
        }
        result
    }

    /// One call: the shifts, or the predictions. Nothing is computed while a neighbour's message is missing.
    pub fn step(&mut self) -> i32 {
        if !self.ready || self.links.iter().zip(&self.got).any(|(l, got)| l.is_some() && !got) {
            return STEP_MISSING_GHOST;
        }
        self.begin();
        if self.call % 2 == 1 {
            for (p, &ahead) in self.predicted.iter_mut().zip(&AHEAD_MS) {
                self.board.predict(ahead, p);
            }
        } else if self.full {
            self.board.search_full();
        } else {
            self.board.search(if self.limit == 0 { u32::MAX } else { self.limit });
        }
        self.got.fill(false);
        self.begun = false;
        self.call += 1;
        STEP_OK
    }

    pub fn len(&self) -> usize {
        if self.ready { self.board.own_cells() * AHEAD_MS.len() } else { 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, k: usize) -> f64 {
        if k >= self.len() {
            return f64::NAN;
        }
        let n = self.board.own_cells();
        self.predicted[k / n][k % n] as f64
    }
}

#[cfg(target_arch = "wasm32")]
mod module {
    use super::*;

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        core::arch::wasm32::unreachable()
    }

    static mut SOLVER: Solver = Solver::NEW;

    // (a module has one thread, and no function here calls another with this)
    #[allow(static_mut_refs)]
    fn solver() -> &'static mut Solver {
        unsafe { &mut SOLVER }
    }

    #[no_mangle]
    pub extern "C" fn dyne_cfg(key: u32, value: f64) {
        solver().cfg(key, value)
    }

    #[no_mangle]
    pub extern "C" fn dyne_set_face(face: u32, kind: u32, param: u64) {
        solver().face(face as usize, kind, param)
    }

    #[no_mangle]
    pub extern "C" fn dyne_max_links() -> u32 {
        MAX_LINKS as u32
    }

    /// The arguments are not used: the configuration has everything.
    #[no_mangle]
    pub extern "C" fn dyne_init2d(_nx: u32, _ny: u32, _ix0: u32, _iy0: u32, _h: f64, _alpha: f64, _dt: f64) -> i32 {
        solver().init()
    }

    #[no_mangle]
    pub extern "C" fn dyne_msg_buf() -> u32 {
        solver().scratch.as_ptr() as u32
    }

    #[no_mangle]
    pub extern "C" fn dyne_msg_cap() -> u32 {
        SCRATCH as u32
    }

    #[no_mangle]
    pub extern "C" fn dyne_outbox_read(ptr: u32, cap: u32) -> u32 {
        if ptr == dyne_msg_buf() { solver().outbox(cap as usize) as u32 } else { 0 }
    }

    #[no_mangle]
    pub extern "C" fn dyne_inbox_write(ptr: u32, len: u32) -> i32 {
        if ptr == dyne_msg_buf() { solver().inbox(len as usize) } else { INBOX_MALFORMED }
    }

    #[no_mangle]
    pub extern "C" fn dyne_input_len() -> u32 {
        solver().input_len() as u32
    }

    #[no_mangle]
    pub extern "C" fn dyne_input(k: u32, value: f64) -> i32 {
        solver().take_input(k as usize, value)
    }

    #[no_mangle]
    pub extern "C" fn dyne_step() -> i32 {
        solver().step()
    }

    #[no_mangle]
    pub extern "C" fn dyne_len() -> u32 {
        solver().len() as u32
    }

    #[no_mangle]
    pub extern "C" fn dyne_get(k: u32) -> f64 {
        solver().get(k as usize)
    }

    #[no_mangle]
    pub extern "C" fn dyne_rejected() -> u64 {
        solver().rejected
    }
}
