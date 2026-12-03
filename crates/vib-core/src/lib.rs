//! vib-core: the device-side parts of a vibration field (issue #202).
//!
//! Design record: `docs/design/2026-12-03-vibration-field.md`. Two parts, both `no_std`, using only
//! `libm` for maths so that the same inputs give the same bits on a microcontroller and on a PC:
//!
//! 1. [`Bands`]: three second-order band-pass filters (biquads) over accelerometer samples, and per
//!    window the mean square of each band (the band energy), the largest absolute filtered sample,
//!    and the index of the first sample whose magnitude exceeds a threshold (the onset).
//! 2. [`locate`]: the position of a source from the band energies of a device and its neighbours,
//!    by a least-squares fit of `log E = log A − p · log r` over a grid of candidate positions.
//!
//! The band-pass filters reject the constant part of the signal (gravity), so no separate removal
//! of the window's mean is needed.
//!
//! Written by an AI assistant (Claude Code).

#![no_std]

/// Number of frequency bands.
pub const NBANDS: usize = 3;

/// Default band edges in hertz (lower, upper), from the design record.
pub const DEFAULT_BANDS_HZ: [(f64, f64); NBANDS] = [(5.0, 30.0), (30.0, 100.0), (100.0, 350.0)];

/// One second-order section in direct form I, with `a0` normalised to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Biquad {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    /// Band-pass with 0 dB gain at the centre frequency (R. Bristow-Johnson's audio EQ cookbook).
    /// The centre is the geometric mean of the edges and Q = centre / (upper − lower).
    /// Returns `None` unless 0 < lower < upper < fs / 2.
    pub fn band_pass(lower_hz: f64, upper_hz: f64, fs_hz: f64) -> Option<Self> {
        if !(lower_hz > 0.0 && upper_hz > lower_hz && upper_hz < 0.5 * fs_hz) {
            return None;
        }
        let f0 = libm::sqrt(lower_hz * upper_hz);
        let q = f0 / (upper_hz - lower_hz);
        let w0 = 2.0 * core::f64::consts::PI * f0 / fs_hz;
        let alpha = libm::sin(w0) / (2.0 * q);
        let a0 = 1.0 + alpha;
        Some(Biquad {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * libm::cos(w0) / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        })
    }

    /// Filters one sample.
    #[inline]
    pub fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    /// Clears the filter's memory.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }
}

/// What one window gives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    /// Mean square of each band-passed signal over the window.
    pub energy: [f64; NBANDS],
    /// Largest absolute band-passed sample in the window, over all bands.
    pub peak: f64,
    /// Index within the window of the first sample whose band-passed magnitude (any band) exceeds the
    /// threshold, or `None`.
    pub onset: Option<u32>,
    /// Number of samples in the window.
    pub samples: u32,
}

/// Band filters and per-window accumulators for one accelerometer axis.
#[derive(Clone, Debug)]
pub struct Bands {
    filters: [Biquad; NBANDS],
    threshold: f64,
    sum_sq: [f64; NBANDS],
    peak: f64,
    onset: Option<u32>,
    n: u32,
}

impl Bands {
    /// Filters for the given band edges at sample rate `fs_hz`; `threshold` is the onset level in the
    /// same unit as the samples. Returns `None` if any band is invalid (see [`Biquad::band_pass`]).
    pub fn new(edges_hz: &[(f64, f64); NBANDS], fs_hz: f64, threshold: f64) -> Option<Self> {
        let mut filters = [Biquad::band_pass(edges_hz[0].0, edges_hz[0].1, fs_hz)?; NBANDS];
        for (k, f) in filters.iter_mut().enumerate().skip(1) {
            *f = Biquad::band_pass(edges_hz[k].0, edges_hz[k].1, fs_hz)?;
        }
        Some(Bands { filters, threshold, sum_sq: [0.0; NBANDS], peak: 0.0, onset: None, n: 0 })
    }

    /// Adds one sample to the current window.
    pub fn push(&mut self, x: f64) {
        let mut over = false;
        for k in 0..NBANDS {
            let y = self.filters[k].step(x);
            self.sum_sq[k] += y * y;
            let a = libm::fabs(y);
            if a > self.peak {
                self.peak = a;
            }
            if a > self.threshold {
                over = true;
            }
        }
        if over && self.onset.is_none() {
            self.onset = Some(self.n);
        }
        self.n += 1;
    }

    /// Ends the current window and starts the next one. The filters keep their memory across windows,
    /// so a signal split into windows is filtered exactly as one long signal.
    pub fn finish(&mut self) -> Window {
        let n = self.n;
        let mut energy = [0.0; NBANDS];
        if n > 0 {
            for k in 0..NBANDS {
                energy[k] = self.sum_sq[k] / n as f64;
            }
        }
        let w = Window { energy, peak: self.peak, onset: self.onset, samples: n };
        self.sum_sq = [0.0; NBANDS];
        self.peak = 0.0;
        self.onset = None;
        self.n = 0;
        w
    }
}

/// How the decay exponent `p` of `E = A · r^(−p)` is chosen in [`locate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decay {
    /// A fixed exponent (1 for energy in an undamped 2D wave, from geometric spreading).
    Fixed(f64),
    /// Fitted at each candidate position together with `A` (needs at least 3 devices).
    Fitted,
}

/// Result of [`locate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    pub x: f64,
    pub y: f64,
    /// Fitted (or fixed) decay exponent.
    pub p: f64,
    /// Sum of squared residuals of `log E` at the chosen position.
    pub residual: f64,
}

/// Locates a source from devices at `pos[i]` with energies `energy[i]` (> 0), searching a square grid
/// of spacing `step` over the bounding box of the devices (inclusive of both ends). Distances below
/// `r_min` are raised to `r_min`, so a candidate on a device does not give `log 0`.
///
/// The search goes row by row (y outer, x inner) and keeps the first candidate with the smallest
/// residual, so the result is fully determined by the inputs.
/// Returns `None` for fewer than 3 devices, a non-positive energy, or a non-positive `step`/`r_min`.
pub fn locate(pos: &[(f64, f64)], energy: &[f64], step: f64, r_min: f64, decay: Decay) -> Option<Fit> {
    let n = pos.len();
    if n < 3 || energy.len() != n || !(step > 0.0) || !(r_min > 0.0) {
        return None;
    }
    if energy.iter().any(|&e| !(e > 0.0)) {
        return None;
    }
    let (mut x0, mut x1, mut y0, mut y1) = (pos[0].0, pos[0].0, pos[0].1, pos[0].1);
    for &(x, y) in pos {
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    let nx = libm::floor((x1 - x0) / step + 1e-9) as i64 + 1;
    let ny = libm::floor((y1 - y0) / step + 1e-9) as i64 + 1;
    let mut best: Option<Fit> = None;
    for j in 0..ny {
        let cy = y0 + j as f64 * step;
        for i in 0..nx {
            let cx = x0 + i as f64 * step;
            let f = fit_at(pos, energy, cx, cy, r_min, decay);
            if best.map_or(true, |b| f.residual < b.residual) {
                best = Some(f);
            }
        }
    }
    best
}

/// Least-squares fit of `log E_i = c − p · log r_i` at one candidate position.
fn fit_at(pos: &[(f64, f64)], energy: &[f64], cx: f64, cy: f64, r_min: f64, decay: Decay) -> Fit {
    let n = pos.len() as f64;
    // u_i = log r_i, v_i = log E_i
    let (mut su, mut sv, mut suu, mut suv) = (0.0, 0.0, 0.0, 0.0);
    for (k, &(x, y)) in pos.iter().enumerate() {
        let (dx, dy) = (x - cx, y - cy);
        let r = libm::sqrt(dx * dx + dy * dy).max(r_min);
        let u = libm::log(r);
        let v = libm::log(energy[k]);
        su += u;
        sv += v;
        suu += u * u;
        suv += u * v;
    }
    let p = match decay {
        Decay::Fixed(p) => p,
        Decay::Fitted => {
            let den = n * suu - su * su;
            if den > 0.0 {
                -(n * suv - su * sv) / den
            } else {
                0.0
            }
        }
    };
    let c = (sv + p * su) / n;
    let mut res = 0.0;
    for (k, &(x, y)) in pos.iter().enumerate() {
        let (dx, dy) = (x - cx, y - cy);
        let r = libm::sqrt(dx * dx + dy * dy).max(r_min);
        let e = libm::log(energy[k]) - (c - p * libm::log(r));
        res += e * e;
    }
    Fit { x: cx, y: cy, p, residual: res }
}
