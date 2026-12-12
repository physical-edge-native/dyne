//! vib-actor: the vibration field's solver for the devices (issue #202), first part.
//!
//! Design record: `docs/design/2026-12-04-vibration-firmware.md`. The interface is that of the IMU fusion solver
//! (`dyne_wire::abi::imu`): the 2D field entry points plus `dyne_imu_push` and `dyne_imu_need_until_us`, so the
//! firmware's `feed.imu` path runs it unchanged. Constants: `dyne_wire::abi::vib`.
//!
//! This first part computes the device's own windows with `vib_core::Bands`: band energies, peak and onset of one
//! accelerometer axis per window, with samples assigned to windows by time stamp. Window 0 is a warm-up without output
//! (the filters settle after the step of gravity at the first sample; `AXIS_AUTO` picks the axis closest to gravity). It sends no neighbour messages
//! yet (the outbox is empty and inbox messages are accepted and ignored); the one-hop exchange and the fit
//! (`vib_core::locate_coarse_fine`) are the next part.
//!
//! Written by an AI assistant (Claude Code).

#![cfg_attr(target_arch = "wasm32", no_std)]

use dyne_wire::abi::field2d::{INBOX_OK, STEP_OK};
use dyne_wire::abi::vib::*;
use vib_core::{Bands, Window, DEFAULT_BANDS_HZ};

const SCRATCH_CAP: usize = 512;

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
        self.ready = true;
        0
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

/// Neighbours are not used yet (next part); faces are accepted and ignored.
#[no_mangle]
pub extern "C" fn dyne_set_face(_face: u32, _kind: u32, _param: u64) {}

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

/// Nothing to send in this part.
#[no_mangle]
pub extern "C" fn dyne_outbox_read(_ptr: u32, _cap: u32) -> u32 {
    0
}

/// Accepted and ignored in this part (counted in `dyne_rejected` so a host can see it).
#[no_mangle]
pub extern "C" fn dyne_inbox_write(_ptr: u32, _len: u32) -> i32 {
    state().rejected += 1;
    INBOX_OK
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
    state().late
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
