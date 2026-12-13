//! Time-dependent source terms for Dyne's 2D field solvers (issue #317).
//!
//! A source has a position that may move at constant speed, a strength, a shape (a Gaussian of width `sigma`, or a
//! single grid point when `sigma` is 0), an optional oscillation (frequency `freq`, 0 for a constant strength) and an
//! active interval of steps `[on, off)`. The solvers add the summed density `q` of the active sources to their update:
//! `dt · q` for heat, `dt² · q` for waves.
//!
//! **Bit-exact splitting.** [`Sources::value`] depends only on the global grid indices of the point, the grid spacing,
//! the time step and the global step number, and sums the sources in the order they were added. A point therefore gets
//! the same bits whichever device computes it, so a split run equals the single-domain run bit for bit, as long as
//! every device is given the same sources in the same order.
//!
//! `no_std`, no allocation, `libm` only. Written by an AI assistant (Claude Code).
#![no_std]

/// Most sources one device holds.
pub const MAX_SOURCES: usize = 8;

/// Return codes of [`Sources::add`] (also the return values of the solvers' `dyne_source_add`).
pub const ADD_FULL: i32 = -1;
pub const ADD_INVALID: i32 = -2;

/// One source. Positions and velocities are in the solver's length units (grid point (i, j) is at (i·h, j·h)), times
/// are `step · dt`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    pub x0: f64,
    pub y0: f64,
    pub vx: f64,
    pub vy: f64,
    pub amp: f64,
    pub sigma: f64,
    pub freq: f64,
    pub on: u64,
    pub off: u64,
}

const ZERO: Source = Source { x0: 0.0, y0: 0.0, vx: 0.0, vy: 0.0, amp: 0.0, sigma: 0.0, freq: 0.0, on: 0, off: 0 };

/// The sources of one device, in the order they were added.
pub struct Sources {
    n: usize,
    s: [Source; MAX_SOURCES],
}

impl Default for Sources {
    fn default() -> Self {
        Self::new()
    }
}

impl Sources {
    pub const fn new() -> Self {
        Sources { n: 0, s: [ZERO; MAX_SOURCES] }
    }

    pub fn clear(&mut self) {
        self.n = 0;
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Adds a source; returns its index, [`ADD_FULL`] or [`ADD_INVALID`] (a value not finite, `sigma` or `freq`
    /// negative, or `off < on`).
    pub fn add(&mut self, s: Source) -> i32 {
        let finite = [s.x0, s.y0, s.vx, s.vy, s.amp, s.sigma, s.freq].iter().all(|v| v.is_finite());
        if !finite || s.sigma < 0.0 || s.freq < 0.0 || s.off < s.on {
            return ADD_INVALID;
        }
        if self.n == MAX_SOURCES {
            return ADD_FULL;
        }
        self.s[self.n] = s;
        self.n += 1;
        (self.n - 1) as i32
    }

    /// Summed source density at global grid point (gi, gj) at global step `step`. A Gaussian source contributes
    /// `amp · f(t) · exp(−r² / (2σ²))`; a point source (`sigma` 0) contributes `amp · f(t) / h²` at the grid point
    /// nearest to its position and 0 elsewhere, so its integral over the grid is `amp · f(t)` like a Gaussian's peak
    /// times its area would be. `f(t) = sin(2π·freq·t)` if `freq > 0`, otherwise 1; `t = step · dt`.
    pub fn value(&self, gi: i64, gj: i64, h: f64, dt: f64, step: u64) -> f64 {
        let mut q = 0.0;
        let t = step as f64 * dt;
        let (x, y) = (gi as f64 * h, gj as f64 * h);
        for s in &self.s[..self.n] {
            if step < s.on || step >= s.off {
                continue;
            }
            let ft = if s.freq > 0.0 { libm::sin(2.0 * core::f64::consts::PI * s.freq * t) } else { 1.0 };
            let (xs, ys) = (s.x0 + s.vx * t, s.y0 + s.vy * t);
            let space = if s.sigma > 0.0 {
                let (dx, dy) = (x - xs, y - ys);
                libm::exp(-(dx * dx + dy * dy) / (2.0 * s.sigma * s.sigma))
            } else if gi == libm::round(xs / h) as i64 && gj == libm::round(ys / h) as i64 {
                1.0 / (h * h)
            } else {
                0.0
            };
            q += s.amp * ft * space;
        }
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(x0: f64, y0: f64, sigma: f64, freq: f64, on: u64, off: u64) -> Source {
        Source { x0, y0, vx: 0.0, vy: 0.0, amp: 2.0, sigma, freq, on, off }
    }

    #[test]
    fn add_checks_and_capacity() {
        let mut s = Sources::new();
        assert_eq!(s.add(src(0.5, 0.5, 0.1, 0.0, 0, 10)), 0);
        assert_eq!(s.add(src(0.5, 0.5, -0.1, 0.0, 0, 10)), ADD_INVALID);
        assert_eq!(s.add(src(f64::NAN, 0.5, 0.1, 0.0, 0, 10)), ADD_INVALID);
        assert_eq!(s.add(src(0.5, 0.5, 0.1, 0.0, 10, 5)), ADD_INVALID);
        for k in 1..MAX_SOURCES {
            assert_eq!(s.add(src(0.5, 0.5, 0.1, 0.0, 0, 10)), k as i32);
        }
        assert_eq!(s.add(src(0.5, 0.5, 0.1, 0.0, 0, 10)), ADD_FULL);
        s.clear();
        assert!(s.is_empty());
    }

    #[test]
    fn active_interval_and_shapes() {
        let (h, dt) = (0.1, 0.01);
        let mut s = Sources::new();
        s.add(src(0.5, 0.5, 0.0, 0.0, 3, 6)); // point source at grid point (5, 5), steps 3..6
        assert_eq!(s.value(5, 5, h, dt, 2), 0.0);
        assert_eq!(s.value(5, 5, h, dt, 3), 2.0 / (h * h));
        assert_eq!(s.value(4, 5, h, dt, 3), 0.0);
        assert_eq!(s.value(5, 5, h, dt, 6), 0.0);
        s.clear();
        s.add(src(0.5, 0.5, 0.2, 0.0, 0, u64::MAX)); // Gaussian: peak 2 at the centre, smaller away from it
        assert_eq!(s.value(5, 5, h, dt, 0), 2.0);
        let away = s.value(7, 5, h, dt, 0);
        assert!(away > 0.0 && away < 2.0);
        assert!((away - s.value(3, 5, h, dt, 0)).abs() < 1e-12); // symmetric (up to rounding of 0.3 and 0.7)
    }

    #[test]
    fn moving_and_oscillating() {
        let (h, dt) = (0.1, 0.5);
        let mut s = Sources::new();
        // moves one grid cell (0.1) per step: dt = 0.5, vx = 0.2
        s.add(Source { x0: 0.2, y0: 0.5, vx: 0.2, vy: 0.0, amp: 1.0, sigma: 0.0, freq: 0.0, on: 0, off: 100 });
        assert_eq!(s.value(2, 5, h, dt, 0), 1.0 / (h * h));
        assert_eq!(s.value(3, 5, h, dt, 1), 1.0 / (h * h));
        assert_eq!(s.value(2, 5, h, dt, 1), 0.0);
        s.clear();
        // oscillating at 0.5 Hz with dt = 0.5: sin(0) = 0 at step 0, sin(π/2) = 1 at step 1
        s.add(src(0.5, 0.5, 0.0, 0.5, 0, 100));
        assert_eq!(s.value(5, 5, h, dt, 0), 0.0);
        assert_eq!(s.value(5, 5, h, dt, 1), 2.0 / (h * h));
    }

    #[test]
    fn order_of_sources_is_the_order_of_the_sum() {
        let mut a = Sources::new();
        let mut b = Sources::new();
        let s1 = src(0.3, 0.3, 0.15, 1.3, 0, 99);
        let s2 = src(0.6, 0.4, 0.05, 0.0, 0, 99);
        a.add(s1);
        a.add(s2);
        b.add(s1);
        b.add(s2);
        for gi in 0..10 {
            assert_eq!(a.value(gi, 4, 0.1, 0.01, 7).to_bits(), b.value(gi, 4, 0.1, 0.01, 7).to_bits());
        }
    }
}
