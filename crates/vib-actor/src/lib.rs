//! vib-actor: the vibration field's solver for the devices (issue #202).
//!
//! Design record: `docs/design/2026-12-04-vibration-firmware.md`. The interface is that of the IMU fusion solver
//! (`dyne_wire::abi::imu`): the 2D field entry points plus `dyne_imu_push` and `dyne_imu_need_until_us`, so the
//! firmware's `feed.imu` path runs it unchanged. Constants: `dyne_wire::abi::vib`.
//!
//! 1. Own windows (`vib_core::Bands`): band energies, peak and onset of one accelerometer axis per window, with samples
//!    assigned to windows by time stamp. Window 0 is a warm-up without output (the filters settle after the step of
//!    gravity at the first sample; `AXIS_AUTO` picks the axis closest to gravity).
//! 2. Exchange: every step, each face neighbour gets one `IFACE_BAND` message (`QTY_INERTIAL`) with the device's own
//!    last finished window and the records it last received directly from its neighbours (one hop of relay), so two
//!    steps after a window ends a device holds every device within two grid steps: its 3 × 3 neighbourhood and the
//!    devices two steps away in a straight line (13 inside a large grid, 6 at a corner of a 3 × 3 grid).
//! 3. Fit: two steps after a window ends, the loudest device with an onset locates the source from the records it
//!    holds for that window, with `vib_core::locate_coarse_fine` (design record, Decisions 3 and 4).
//!
//! Written by an AI assistant (Claude Code).

#![cfg_attr(target_arch = "wasm32", no_std)]

use dyne_wire as wire;
use dyne_wire::abi::field2d::{BC_INTERFACE, INBOX_MALFORMED, INBOX_OK, INBOX_REJECTED, STEP_OK};
use dyne_wire::abi::vib::*;
use vib_core::{locate_coarse_fine, Bands, Decay, Window, DEFAULT_BANDS_HZ, MAX_DEVICES};

/// Values of one record (x, y, window, three energies, onset flag).
const PR: usize = PER_RECORD as usize;
/// Records a device keeps from its neighbourhood (12 others per window inside a large grid; the oldest window goes first).
const HELD_CAP: usize = 32;

const SCRATCH_CAP: usize = 1536;

/// The solver's state (one per WebAssembly instance; a fresh value per native test).
pub struct Vib {
    window_steps: u32,
    t0_us: i64,
    fs_hz: f64,
    threshold: f64,
    axis_cfg: u32,
    dt_us: i64,
    ready: bool,
    step: u64,
    /// window currently being filled
    win: i64,
    /// axis in use (−1 while choosing)
    axis: i32,
    /// band filters of the three axes; after window 0 only the one of the axis in use is fed
    bands: [Option<Bands>; 3],
    /// sums of the three axes over window 0, for `AXIS_AUTO`
    axis_sum: [f64; 3],
    /// time stamp of the first sample over the threshold in the current window
    cur_onset_us: i64,
    // output: the last finished window with output
    out_win: i64,
    out: Window,
    out_onset_us: i64,
    late: u64,
    rejected: u64,
    dropped: u64,
    /// step in which `out_win` finished
    fin_step: u64,
    // neighbours and fit settings
    kind: [u32; 4],
    iface: [u32; 4],
    pos: (f64, f64),
    fit_coarse: f64,
    fit_fine: f64,
    fit_r_min: f64,
    fit_decay: f64,
    /// the own record of each face neighbour, as last received (relayed to the other neighbours)
    direct: [[f64; PR]; 4],
    has_direct: [bool; 4],
    /// records received for recent windows (own record not included)
    held: [[f64; PR]; HELD_CAP],
    n_held: usize,
    /// the last window for which the fit was considered, and the last fit
    fit_checked: i64,
    fit_win: i64,
    fit: [f64; 4],
    fit_n: u32,
    band: [u8; 8 * PR * 5],
    scratch: [u8; SCRATCH_CAP],
}

/// A state before configuration (defaults of `abi::vib`).
pub const fn new_state() -> Vib {
    Vib {
        window_steps: 5,
        t0_us: 0,
        fs_hz: 833.0,
        threshold: 0.05,
        axis_cfg: AXIS_AUTO,
        dt_us: 0,
        ready: false,
        step: 0,
        win: 0,
        axis: -1,
        bands: [None, None, None],
        axis_sum: [0.0; 3],
        cur_onset_us: -1,
        out_win: -1,
        out: Window { energy: [0.0; 3], peak: 0.0, onset: None, samples: 0 },
        out_onset_us: -1,
        late: 0,
        rejected: 0,
        dropped: 0,
        fin_step: 0,
        kind: [u32::MAX; 4],
        iface: [0; 4],
        pos: (0.0, 0.0),
        fit_coarse: 0.2,
        fit_fine: 0.05,
        fit_r_min: 0.025,
        fit_decay: 1.0,
        direct: [[0.0; PR]; 4],
        has_direct: [false; 4],
        held: [[0.0; PR]; HELD_CAP],
        n_held: 0,
        fit_checked: -1,
        fit_win: -1,
        fit: [0.0; 4],
        fit_n: 0,
        band: [0; 8 * PR * 5],
        scratch: [0; SCRATCH_CAP],
    }
}

impl Vib {
    pub fn cfg(&mut self, key: u32, val: f64) {
        match key {
            CFG_WINDOW_STEPS => self.window_steps = val as u32,
            CFG_T0_US => self.t0_us = val as i64,
            CFG_FS_HZ => self.fs_hz = val,
            CFG_THRESHOLD => self.threshold = val,
            CFG_AXIS => self.axis_cfg = val as u32,
            CFG_POS_X => self.pos.0 = val,
            CFG_POS_Y => self.pos.1 = val,
            CFG_FIT_COARSE => self.fit_coarse = val,
            CFG_FIT_FINE => self.fit_fine = val,
            CFG_FIT_R_MIN => self.fit_r_min = val,
            CFG_FIT_DECAY => self.fit_decay = val,
            _ => {}
        }
    }

    /// Returns 0, or −1 if the configuration is invalid.
    pub fn init(&mut self, dt: f64) -> i32 {
        if !(dt > 0.0) || self.window_steps == 0 || self.axis_cfg > AXIS_AUTO {
            return -1;
        }
        let Some(b) = Bands::new(&DEFAULT_BANDS_HZ, self.fs_hz, self.threshold) else { return -1 };
        self.bands = [Some(b.clone()), Some(b.clone()), Some(b)];
        self.dt_us = (dt * 1e6 + 0.5) as i64;
        self.step = 0;
        self.win = 0;
        self.axis = if self.axis_cfg == AXIS_AUTO { -1 } else { self.axis_cfg as i32 };
        self.axis_sum = [0.0; 3];
        self.cur_onset_us = -1;
        self.out_win = -1;
        self.out_onset_us = -1;
        self.late = 0;
        self.has_direct = [false; 4];
        self.n_held = 0;
        self.fit_checked = -1;
        self.fit_win = -1;
        self.fit_n = 0;
        self.ready = true;
        0
    }

    /// The work area through which messages are copied (for native hosts and tests).
    pub fn scratch_mut(&mut self) -> &mut [u8] {
        &mut self.scratch
    }

    pub fn set_face(&mut self, face: u32, kind: u32, param: u64) {
        if face < 4 {
            self.kind[face as usize] = kind;
            self.iface[face as usize] = param as u32;
        }
    }

    /// The device's own record of its last finished window (None before window 1 ends).
    fn own_record(&self) -> Option<[f64; PR]> {
        if self.out_win < 1 {
            return None;
        }
        let e = self.out.energy;
        let onset = if self.out.onset.is_some() { 1.0 } else { 0.0 };
        Some([self.pos.0, self.pos.1, self.out_win as f64, e[0], e[1], e[2], onset])
    }

    fn keep(&mut self, r: [f64; PR]) {
        if (r[0], r[1]) == self.pos {
            return;
        }
        if self.held[..self.n_held].iter().any(|h| h[0] == r[0] && h[1] == r[1] && h[2] == r[2]) {
            return;
        }
        if self.n_held < HELD_CAP {
            self.held[self.n_held] = r;
            self.n_held += 1;
        } else {
            // full: replace the first record of the oldest window
            let mut k = 0;
            for i in 1..HELD_CAP {
                if self.held[i][2] < self.held[k][2] {
                    k = i;
                }
            }
            self.held[k] = r;
        }
    }

    /// Writes one message per face neighbour into the work area; returns the bytes used.
    pub fn outbox_read(&mut self, cap: usize) -> usize {
        let cap = cap.min(SCRATCH_CAP);
        let mut n = 0usize;
        if let Some(r) = self.own_record() {
            self.put_band(n, &r);
            n += 1;
        }
        for f in 0..4 {
            if self.kind[f] == BC_INTERFACE && self.has_direct[f] {
                let r = self.direct[f];
                self.put_band(n, &r);
                n += 1;
            }
        }
        let mut used = 0usize;
        for face in 0..4 {
            if self.kind[face] != BC_INTERFACE {
                continue;
            }
            let hdr = wire::Header {
                kind: wire::KIND_IFACE_BAND,
                quantity: wire::QTY_INERTIAL,
                src: self.iface[face],
                step: self.step,
                t_us: 0,
            };
            let payload = wire::Payload::IfaceBand { data: &self.band[..8 * PR * n], count: n as u32, per_point: PER_RECORD };
            let mut w = wire::MailboxWriter::new(&mut self.scratch[used..cap]);
            let _ = w.push(&hdr, &payload);
            used += w.used();
            self.dropped += w.dropped;
        }
        if used + 4 <= cap {
            self.scratch[used..used + 4].copy_from_slice(&0u32.to_le_bytes());
        }
        used
    }

    fn put_band(&mut self, i: usize, r: &[f64; PR]) {
        for (k, v) in r.iter().enumerate() {
            let o = 8 * (i * PR + k);
            self.band[o..o + 8].copy_from_slice(&v.to_bits().to_le_bytes());
        }
    }

    /// Reads the neighbours' messages from the work area (`len` bytes).
    pub fn inbox_write(&mut self, len: usize) -> i32 {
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
            let (hdr, data, count) = match wire::decode(&self.scratch[raw.clone()]) {
                Ok((h, wire::Payload::IfaceBand { data, count, per_point }, used)) if used == mlen && per_point == PER_RECORD => {
                    (h, data.as_ptr() as usize - self.scratch.as_ptr() as usize, count as usize)
                }
                Ok(_) => {
                    self.rejected += 1;
                    result = INBOX_REJECTED;
                    continue;
                }
                Err(_) => return INBOX_MALFORMED,
            };
            let face = (0..4).find(|&f| self.kind[f] == BC_INTERFACE && self.iface[f] == hdr.src);
            if face.is_none() || hdr.step != self.step || count > 5 {
                self.rejected += 1;
                result = INBOX_REJECTED;
                continue;
            }
            for i in 0..count {
                let mut r = [0.0; PR];
                for k in 0..PR {
                    r[k] = wire::band_get(&self.scratch[data..data + 8 * PR * count], i * PR + k);
                }
                if i == 0 {
                    let f = face.unwrap();
                    self.direct[f] = r;
                    self.has_direct[f] = true;
                }
                self.keep(r);
            }
        }
        result
    }

    /// Two steps after a window ends: the fit, if this device is the loudest with an onset.
    fn maybe_fit(&mut self) {
        let Some(own) = self.own_record() else { return };
        if self.fit_checked == self.out_win || self.step < self.fin_step + 2 {
            return;
        }
        self.fit_checked = self.out_win;
        if own[6] == 0.0 {
            return;
        }
        let mut pos = [(0.0, 0.0); MAX_DEVICES];
        let mut en = [0.0; MAX_DEVICES];
        pos[0] = (own[0], own[1]);
        en[0] = own[3] + own[4] + own[5];
        let mut n = 1usize;
        for h in &self.held[..self.n_held] {
            if h[2] != own[2] || n == MAX_DEVICES {
                continue;
            }
            let e = h[3] + h[4] + h[5];
            // a louder record (ties: smaller y, then smaller x) means another device fits
            if e > en[0] || (e == en[0] && (h[1] < own[1] || (h[1] == own[1] && h[0] < own[0]))) {
                return;
            }
            pos[n] = (h[0], h[1]);
            en[n] = e;
            n += 1;
        }
        let decay = if self.fit_decay > 0.0 { Decay::Fixed(self.fit_decay) } else { Decay::Fitted };
        if let Some(f) = locate_coarse_fine(&pos[..n], &en[..n], self.fit_coarse, self.fit_fine, self.fit_r_min, decay) {
            self.fit_win = self.out_win;
            self.fit = [f.x, f.y, f.p, f.residual];
            self.fit_n = n as u32;
        }
    }

    fn held_for_last(&self) -> u32 {
        if self.out_win < 1 {
            return 0;
        }
        1 + self.held[..self.n_held].iter().filter(|h| h[2] == self.out_win as f64).count() as u32
    }

    fn win_end_us(&self, w: i64) -> i64 {
        self.t0_us + (w + 1) * self.window_steps as i64 * self.dt_us
    }

    /// Finishes every window that ends before `t_us` (or at it, if `inclusive`).
    fn advance(&mut self, t_us: i64, inclusive: bool) {
        while if inclusive { t_us >= self.win_end_us(self.win) } else { t_us > self.win_end_us(self.win) } {
            if self.win == 0 {
                // Window 0 is a warm-up: the filters settle after the step of gravity at the first sample, and with
                // AXIS_AUTO the axis is chosen (the largest absolute mean). It gives no output.
                if self.axis < 0 {
                    let mut best = 2usize;
                    for k in [0usize, 1, 2] {
                        if libm_fabs(self.axis_sum[k]) > libm_fabs(self.axis_sum[best]) {
                            best = k;
                        }
                    }
                    self.axis = best as i32;
                }
                for k in 0..3 {
                    if k as i32 != self.axis {
                        self.bands[k] = None;
                    }
                }
                self.bands[self.axis as usize].as_mut().unwrap().finish();
            } else {
                let w = self.bands[self.axis as usize].as_mut().unwrap().finish();
                self.out = w;
                self.out_win = self.win;
                self.out_onset_us = self.cur_onset_us;
                self.fin_step = self.step;
            }
            self.cur_onset_us = -1;
            self.win += 1;
        }
    }

    pub fn push(&mut self, t_us: i64, a: [f64; 3]) -> i32 {
        if !self.ready {
            return PUSH_NOT_READY;
        }
        if t_us <= self.win_end_us(self.win - 1) {
            self.late += 1;
            return PUSH_LATE;
        }
        self.advance(t_us, false);
        if self.win == 0 {
            // warm-up: all three axes are filtered, so the chosen one has settled filters from window 1 on
            for k in 0..3 {
                self.axis_sum[k] += a[k];
                self.bands[k].as_mut().unwrap().push(a[k]);
            }
            return PUSH_OK;
        }
        let b = self.bands[self.axis as usize].as_mut().unwrap();
        let before = b.onset().is_some();
        b.push(a[self.axis as usize]);
        if !before && b.onset().is_some() {
            self.cur_onset_us = t_us;
        }
        PUSH_OK
    }

    /// The host waits for samples up to the end of the current step.
    pub fn need_until(&self) -> i64 {
        if !self.ready {
            return 0;
        }
        self.t0_us + (self.step as i64 + 1) * self.dt_us
    }

    pub fn step(&mut self) -> i32 {
        if !self.ready {
            return STEP_OK;
        }
        let end = self.need_until();
        self.advance(end, true);
        self.maybe_fit();
        self.step += 1;
        STEP_OK
    }

    pub fn get(&self, k: u32) -> f64 {
        match k {
            G_WINDOW => self.out_win as f64,
            k if (G_ENERGY..G_ENERGY + 3).contains(&k) => self.out.energy[(k - G_ENERGY) as usize],
            G_PEAK => self.out.peak,
            G_ONSET => self.out.onset.map_or(-1.0, |o| o as f64),
            G_ONSET_US => self.out_onset_us as f64,
            G_SAMPLES => self.out.samples as f64,
            G_AXIS => self.axis as f64,
            G_LATE => self.late as f64,
            G_FIT_WINDOW => self.fit_win as f64,
            k if (G_FIT_X..G_FIT_X + 4).contains(&k) => self.fit[(k - G_FIT_X) as usize],
            G_FIT_DEVICES => self.fit_n as f64,
            G_HELD => self.held_for_last() as f64,
            _ => 0.0,
        }
    }
}

fn libm_fabs(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

// ---------- entry points (WebAssembly exports) ----------

static mut S: Vib = new_state();

#[allow(static_mut_refs)]
fn state() -> &'static mut Vib {
    // Single-threaded WebAssembly instance: the host calls one entry point at a time.
    unsafe { &mut *core::ptr::addr_of_mut!(S) }
}

#[no_mangle]
pub extern "C" fn dyne_cfg(key: u32, val: f64) {
    state().cfg(key, val);
}

/// A face of kind `BC_INTERFACE` is a neighbour; the low 32 bits of `param` are the border id.
#[no_mangle]
pub extern "C" fn dyne_set_face(face: u32, kind: u32, param: u64) {
    state().set_face(face, kind, param);
}

/// Same form as the 2D field solvers; only `dt` (the step, s) is used. 0 = done, −1 = invalid configuration.
#[no_mangle]
pub extern "C" fn dyne_init2d(_nx: u32, _ny: u32, _ix0: u32, _iy0: u32, _h: f64, _alpha: f64, dt: f64) -> i32 {
    state().init(dt)
}

/// One IMU sample: t_us = synchronised time stamp, acceleration (m/s²), angular rate (rad/s, not used).
#[no_mangle]
pub extern "C" fn dyne_imu_push(t_us: i64, ax: f64, ay: f64, az: f64, _gx: f64, _gy: f64, _gz: f64) -> i32 {
    state().push(t_us, [ax, ay, az])
}

#[no_mangle]
pub extern "C" fn dyne_imu_need_until_us() -> i64 {
    state().need_until()
}

#[no_mangle]
pub extern "C" fn dyne_msg_buf() -> u32 {
    core::ptr::addr_of!(state().scratch) as usize as u32
}

#[no_mangle]
pub extern "C" fn dyne_msg_cap() -> u32 {
    SCRATCH_CAP as u32
}

#[no_mangle]
pub extern "C" fn dyne_outbox_read(ptr: u32, cap: u32) -> u32 {
    let s = state();
    if ptr != core::ptr::addr_of!(s.scratch) as usize as u32 {
        return 0;
    }
    s.outbox_read(cap as usize) as u32
}

#[no_mangle]
pub extern "C" fn dyne_inbox_write(ptr: u32, len: u32) -> i32 {
    let s = state();
    if ptr != core::ptr::addr_of!(s.scratch) as usize as u32 || len as usize > SCRATCH_CAP {
        return INBOX_MALFORMED;
    }
    s.inbox_write(len as usize)
}

#[no_mangle]
pub extern "C" fn dyne_step() -> i32 {
    state().step()
}

#[no_mangle]
pub extern "C" fn dyne_len() -> u32 {
    G_LEN
}

#[no_mangle]
pub extern "C" fn dyne_get(k: u32) -> f64 {
    state().get(k)
}

#[no_mangle]
pub extern "C" fn dyne_steps_done() -> u64 {
    state().step
}

#[no_mangle]
pub extern "C" fn dyne_dropped() -> u64 {
    state().dropped
}

#[no_mangle]
pub extern "C" fn dyne_rejected() -> u64 {
    state().rejected
}

#[no_mangle]
pub extern "C" fn dyne_missing() -> u64 {
    0
}

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}
