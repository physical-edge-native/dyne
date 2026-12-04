//! A simulated floor for Dyne's vibration field (issue #202, step 3; design record
//! `docs/design/2026-12-03-vibration-field.md`).
//!
//! The floor is the 2D wave equation on 4 m × 4 m (grid spacing 0.02 m, wave speed 100 m/s, absorbing
//! edges). A tap is a Gaussian initial displacement. Nine devices in a 3 × 3 layout, 1.5 m apart, sample
//! the vertical acceleration (the second time difference of the displacement at their grid point) at
//! 833 Hz for one window of 0.25 s, and the device-side parts of `vib-core` turn it into band energies
//! and a tap location.
//!
//! Checks written in the design record before the first run:
//! 1. the samples at every device are identical bit for bit when the floor is split over 1, 4 and 9
//!    patches (and so are the band energies and the located position, which are computed from them);
//! 2. every one of 10 fixed taps inside the devices' hull is located within 0.25 m.
//!
//! The floor is a membrane, not a plate: this checks the computation, not the physics of a real floor.
//! Written by an AI assistant (Claude Code).

use std::sync::{Arc, Mutex};

use dyne_native::decomp::{Block, Decomposition};
use dyne_native::patch::{run_threaded, PatchError, PatchSolver};
use dyne_native::wave2d::{Initial, Outer, Wave2dPatch, Wave2dProblem, MIN_POINTS};
use vib_core::{locate, locate_coarse_fine, Bands, Decay, DEFAULT_BANDS_HZ, NBANDS};

/// Grid: 201 × 201 points, 0.02 m apart (4 m × 4 m).
const POINTS: usize = 201;
const H: f64 = 0.02;
/// Wave speed of the membrane (m/s).
const C: f64 = 100.0;
/// Device sample rate (Hz) and solver steps per sample: dt = 1 / (833 · 10) s, Courant number 0.6.
const FS: f64 = 833.0;
const SUB: u64 = 10;
/// One window of 0.25 s: 208 accelerations, which need 210 displacement samples.
const WINDOW: usize = 208;
/// Width of the tap (m) and its amplitude (m).
const SIGMA: f64 = 0.08;
const AMP: f64 = 1e-3;
/// Location tolerance from the design record (m).
const TOLERANCE: f64 = 0.25;

/// The 3 × 3 device layout, as grid indices (0.5 m, 2.0 m, 3.5 m on each axis).
fn devices() -> Vec<[usize; 2]> {
    let idx = [25, 100, 175];
    let mut d = Vec::new();
    for &j in &idx {
        for &i in &idx {
            d.push([i, j]);
        }
    }
    d
}

/// The 10 fixed taps of the design record (the same list as vib-core's tests).
const TAPS: [(f64, f64); 10] = [
    (1.00, 1.00), (2.10, 0.80), (3.20, 1.30), (0.90, 2.40), (2.00, 2.00),
    (2.75, 2.65), (3.40, 3.10), (1.30, 3.30), (2.45, 3.45), (1.70, 1.55),
];

fn problem(tap: (f64, f64)) -> Wave2dProblem {
    Wave2dProblem {
        points: [POINTS, POINTS],
        h: H,
        c: C,
        dt: 1.0 / (FS * SUB as f64),
        initial: Initial::Gauss { x0: tap.0, y0: tap.1, sigma: SIGMA, amp: AMP },
        outer: [Outer::Absorbing; 4],
    }
}

/// A wave patch that records the displacement at the devices inside it every `SUB` steps.
struct Sampled {
    inner: Wave2dPatch,
    /// (device number, index into the block's field)
    points: Vec<(usize, usize)>,
    done: u64,
    out: Arc<Mutex<Vec<Vec<f64>>>>,
}

impl Sampled {
    fn new(p: &Wave2dProblem, b: &Block<2>, out: Arc<Mutex<Vec<Vec<f64>>>>) -> Result<Self, PatchError> {
        let mut points = Vec::new();
        for (k, d) in devices().iter().enumerate() {
            let (i, j) = (d[0] as isize - b.origin[0] as isize, d[1] as isize - b.origin[1] as isize);
            if i >= 0 && j >= 0 && (i as usize) < b.size[0] && (j as usize) < b.size[1] {
                points.push((k, j as usize * b.size[0] + i as usize));
            }
        }
        let mut s = Sampled { inner: Wave2dPatch::new(p, b)?, points, done: 0, out };
        s.record()?;
        Ok(s)
    }

    fn record(&mut self) -> Result<(), PatchError> {
        if self.points.is_empty() {
            return Ok(());
        }
        let f = self.inner.field()?;
        let mut out = self.out.lock().unwrap();
        for &(k, at) in &self.points {
            out[k].push(f[at]);
        }
        Ok(())
    }
}

impl PatchSolver for Sampled {
    fn outbox(&mut self, out: &mut Vec<u8>) -> Result<(), PatchError> {
        self.inner.outbox(out)
    }
    fn inbox(&mut self, framed: &[u8]) -> Result<(), PatchError> {
        self.inner.inbox(framed)
    }
    fn step(&mut self) -> Result<(), PatchError> {
        self.inner.step()?;
        self.done += 1;
        if self.done % SUB == 0 {
            self.record()?;
        }
        Ok(())
    }
    fn field(&mut self) -> Result<Vec<f64>, PatchError> {
        self.inner.field()
    }
}

/// Displacement samples at every device for one tap, with the floor split into `parts` patches.
fn samples(tap: (f64, f64), parts: [usize; 2]) -> Vec<Vec<f64>> {
    let p = problem(tap);
    let n = devices().len();
    let out = Arc::new(Mutex::new(vec![Vec::new(); n]));
    let d = Decomposition::new(p.points, parts, MIN_POINTS).unwrap();
    let steps = SUB * (WINDOW as u64 + 1);
    run_threaded(&d, steps, |b| Sampled::new(&p, b, out.clone())).unwrap();
    let v = out.lock().unwrap().clone();
    for (k, s) in v.iter().enumerate() {
        assert_eq!(s.len(), WINDOW + 2, "device {k}: number of samples");
    }
    v
}

/// What each device computes from its samples: the band energies of the window.
fn band_energies(u: &[f64]) -> [f64; NBANDS] {
    let ts = 1.0 / FS;
    let mut b = Bands::new(&DEFAULT_BANDS_HZ, FS, f64::INFINITY).unwrap();
    for k in 1..=WINDOW {
        b.push((u[k + 1] - 2.0 * u[k] + u[k - 1]) / (ts * ts));
    }
    b.finish().energy
}

fn device_positions() -> Vec<(f64, f64)> {
    devices().iter().map(|d| (d[0] as f64 * H, d[1] as f64 * H)).collect()
}

/// Located position for the samples of one tap.
fn locate_tap(s: &[Vec<f64>]) -> vib_core::Fit {
    let e: Vec<f64> = s.iter().map(|u| band_energies(u).iter().sum()).collect();
    locate(&device_positions(), &e, 0.05, 0.025, Decay::Fixed(1.0)).unwrap()
}

#[test]
fn floor_split_over_1_4_and_9_patches_gives_the_same_samples() {
    // two taps keep the test short; every tap is also split 3 × 3 in the location test
    for &tap in &TAPS[..2] {
        let one = samples(tap, [1, 1]);
        for parts in [[2, 2], [3, 3]] {
            let split = samples(tap, parts);
            for (k, (a, b)) in one.iter().zip(&split).enumerate() {
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "tap {tap:?}, split {parts:?}, device {k}, sample {i}");
                }
            }
            let (f1, f2) = (locate_tap(&one), locate_tap(&split));
            assert_eq!((f1.x.to_bits(), f1.y.to_bits()), (f2.x.to_bits(), f2.y.to_bits()));
        }
    }
}

#[test]
fn every_tap_is_located_within_tolerance() {
    let mut worst: f64 = 0.0;
    let mut report = String::new();
    for &tap in &TAPS {
        let s = samples(tap, [3, 3]);
        let f = locate_tap(&s);
        let err = ((f.x - tap.0).powi(2) + (f.y - tap.1).powi(2)).sqrt();
        worst = worst.max(err);
        report += &format!("tap ({:.2}, {:.2}) -> ({:.2}, {:.2}), error {:.3} m\n", tap.0, tap.1, f.x, f.y, err);
    }
    println!("{report}worst error {worst:.3} m (tolerance {TOLERANCE} m)");
    assert!(worst <= TOLERANCE, "{report}worst error {worst:.3} m exceeds {TOLERANCE} m");
}

/// The devices of the 3 × 3 layout within one grid step (including diagonals) of device `k`, itself
/// included: what device `k` holds after one hop of relay (design record of the firmware, #263).
fn neighbourhood(k: usize) -> Vec<usize> {
    let (i, j) = ((k % 3) as i64, (k / 3) as i64);
    (0..9).filter(|&m| ((m % 3) as i64 - i).abs() <= 1 && ((m / 3) as i64 - j).abs() <= 1).collect()
}

/// The fit as a device runs it: the loudest device fits its neighbourhood only, coarse to fine.
#[test]
fn every_tap_is_located_by_the_loudest_device_and_its_neighbourhood() {
    let pos = device_positions();
    let mut worst: f64 = 0.0;
    let mut report = String::new();
    for &tap in &TAPS {
        let s = samples(tap, [3, 3]);
        let e: Vec<f64> = s.iter().map(|u| band_energies(u).iter().sum()).collect();
        // the loudest device (the first, if two are equal)
        let mut loud = 0;
        for k in 1..e.len() {
            if e[k] > e[loud] {
                loud = k;
            }
        }
        let nb = neighbourhood(loud);
        let (p, en): (Vec<(f64, f64)>, Vec<f64>) = nb.iter().map(|&k| (pos[k], e[k])).unzip();
        let full = locate(&pos, &e, 0.05, 0.025, Decay::Fixed(1.0)).unwrap();
        let f = locate_coarse_fine(&p, &en, 0.2, 0.05, 0.025, Decay::Fixed(1.0)).unwrap();
        let err = ((f.x - tap.0).powi(2) + (f.y - tap.1).powi(2)).sqrt();
        worst = worst.max(err);
        report += &format!(
            "tap ({:.2}, {:.2}): device {loud}, {} devices -> ({:.2}, {:.2}), error {:.3} m (all 9, full grid: ({:.2}, {:.2}))\n",
            tap.0, tap.1, nb.len(), f.x, f.y, err, full.x, full.y
        );
    }
    println!("{report}worst error {worst:.3} m (tolerance {TOLERANCE} m)");
    assert!(worst <= TOLERANCE, "{report}worst error {worst:.3} m exceeds {TOLERANCE} m");
}
