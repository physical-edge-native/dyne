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

    /// Index of the first sample over the threshold in the current window so far (`None` if none yet), so a caller
    /// can note that sample's time stamp when it arrives (added for `vib-actor`).
    pub fn onset(&self) -> Option<u32> {
        self.onset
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

/// Largest number of devices [`locate`] and [`locate_coarse_fine`] accept (a device and its neighbourhood).
pub const MAX_DEVICES: usize = 32;

/// Locates a source from devices at `pos[i]` with energies `energy[i]` (> 0), searching a square grid
/// of spacing `step` over the bounding box of the devices (inclusive of both ends). Distances below
/// `r_min` are raised to `r_min`, so a candidate on a device does not give `log 0`.
///
/// The search goes row by row (y outer, x inner) and keeps the first candidate with the smallest
/// residual, so the result is fully determined by the inputs.
/// Returns `None` for fewer than 3 or more than [`MAX_DEVICES`] devices, a non-positive energy, or a
/// non-positive `step`/`r_min`.
pub fn locate(pos: &[(f64, f64)], energy: &[f64], step: f64, r_min: f64, decay: Decay) -> Option<Fit> {
    let prep = Prepared::new(pos, energy, r_min)?;
    if !(step > 0.0) {
        return None;
    }
    let (x0, x1, y0, y1) = prep.bbox;
    Some(prep.search(x0, x1, y0, y1, step, decay))
}

/// [`locate`] in two passes, for devices with little computing power: a grid of spacing `coarse` over
/// the bounding box, then a grid of spacing `fine` over the square of half-width `coarse` around the
/// best coarse candidate (clipped to the bounding box). Needs `0 < fine <= coarse`.
///
/// It evaluates far fewer candidates (for a 3 m square, 0.2 m then 0.05 m: 337 instead of 3,721), and can
/// differ from [`locate`] when two separate minima are close in residual.
pub fn locate_coarse_fine(
    pos: &[(f64, f64)],
    energy: &[f64],
    coarse: f64,
    fine: f64,
    r_min: f64,
    decay: Decay,
) -> Option<Fit> {
    let prep = Prepared::new(pos, energy, r_min)?;
    if !(fine > 0.0 && coarse >= fine) {
        return None;
    }
    let (x0, x1, y0, y1) = prep.bbox;
    let c = prep.search(x0, x1, y0, y1, coarse, decay);
    let (fx0, fx1) = ((c.x - coarse).max(x0), (c.x + coarse).min(x1));
    let (fy0, fy1) = ((c.y - coarse).max(y0), (c.y + coarse).min(y1));
    Some(prep.search(fx0, fx1, fy0, fy1, fine, decay))
}

/// The inputs of a fit with `log E` taken once per device.
struct Prepared<'a> {
    pos: &'a [(f64, f64)],
    log_e: [f64; MAX_DEVICES],
    r_min_sq: f64,
    bbox: (f64, f64, f64, f64),
}

impl<'a> Prepared<'a> {
    fn new(pos: &'a [(f64, f64)], energy: &[f64], r_min: f64) -> Option<Self> {
        let n = pos.len();
        if !(3..=MAX_DEVICES).contains(&n) || energy.len() != n || !(r_min > 0.0) {
            return None;
        }
        let mut log_e = [0.0; MAX_DEVICES];
        for k in 0..n {
            if !(energy[k] > 0.0) {
                return None;
            }
            log_e[k] = libm::log(energy[k]);
        }
        let (mut x0, mut x1, mut y0, mut y1) = (pos[0].0, pos[0].0, pos[0].1, pos[0].1);
        for &(x, y) in pos {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        Some(Prepared { pos, log_e, r_min_sq: r_min * r_min, bbox: (x0, x1, y0, y1) })
    }

    /// Grid search over [x0, x1] × [y0, y1] (both ends inclusive) with spacing `step`.
    fn search(&self, x0: f64, x1: f64, y0: f64, y1: f64, step: f64, decay: Decay) -> Fit {
        let nx = libm::floor((x1 - x0) / step + 1e-9) as i64 + 1;
        let ny = libm::floor((y1 - y0) / step + 1e-9) as i64 + 1;
        let mut best: Option<Fit> = None;
        for j in 0..ny {
            let cy = y0 + j as f64 * step;
            for i in 0..nx {
                let cx = x0 + i as f64 * step;
                let f = self.fit_at(cx, cy, decay);
                if best.map_or(true, |b| f.residual < b.residual) {
                    best = Some(f);
                }
            }
        }
        best.expect("a grid has at least one candidate")
    }

    /// Least-squares fit of `log E_i = c − p · log r_i` at one candidate position, with
    /// `log r = ½ · log r²` (no square root).
    fn fit_at(&self, cx: f64, cy: f64, decay: Decay) -> Fit {
        let n = self.pos.len();
        let mut u = [0.0; MAX_DEVICES];
        let (mut su, mut sv, mut suu, mut suv) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..n {
            let (dx, dy) = (self.pos[k].0 - cx, self.pos[k].1 - cy);
            let uk = 0.5 * libm::log((dx * dx + dy * dy).max(self.r_min_sq));
            let v = self.log_e[k];
            u[k] = uk;
            su += uk;
            sv += v;
            suu += uk * uk;
            suv += uk * v;
        }
        let nf = n as f64;
        let p = match decay {
            Decay::Fixed(p) => p,
            Decay::Fitted => {
                let den = nf * suu - su * su;
                if den > 0.0 {
                    -(nf * suv - su * sv) / den
                } else {
                    0.0
                }
            }
        };
        let c = (sv + p * su) / nf;
        let mut res = 0.0;
        for k in 0..n {
            let e = self.log_e[k] - (c - p * u[k]);
            res += e * e;
        }
        Fit { x: cx, y: cy, p, residual: res }
    }
}
