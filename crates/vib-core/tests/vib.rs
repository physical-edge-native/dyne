//! Tests of vib-core (issue #202). Written by an AI assistant (Claude Code).
use vib_core::*;

const FS: f64 = 833.0;

fn sine_bands(freq: f64, amp: f64, n: usize) -> Window {
    let mut b = Bands::new(&DEFAULT_BANDS_HZ, FS, 1e9).unwrap();
    // let the filters settle for one window, then measure the next
    for i in 0..n {
        b.push(amp * libm::sin(2.0 * core::f64::consts::PI * freq * i as f64 / FS));
    }
    b.finish();
    for i in n..2 * n {
        b.push(amp * libm::sin(2.0 * core::f64::consts::PI * freq * i as f64 / FS));
    }
    b.finish()
}

#[test]
fn band_pass_passes_its_centre_and_rejects_others() {
    // centres: sqrt(5*30)=12.2, sqrt(30*100)=54.8, sqrt(100*350)=187.1 Hz
    let n = 833; // one second
    for (k, f) in [12.247, 54.772, 187.083].iter().enumerate() {
        let w = sine_bands(*f, 1.0, n);
        // mean square of a unit sine is 0.5; 0 dB at the centre
        assert!((w.energy[k] - 0.5).abs() < 0.02, "band {k} at its centre: {}", w.energy[k]);
        for j in 0..NBANDS {
            if j != k {
                assert!(w.energy[j] < 0.5 * 0.5, "band {j} should attenuate {f} Hz: {}", w.energy[j]);
            }
        }
    }
}

#[test]
fn constant_offset_gives_no_energy() {
    let mut b = Bands::new(&DEFAULT_BANDS_HZ, FS, 1e9).unwrap();
    for _ in 0..2000 {
        b.push(1.0); // gravity
    }
    b.finish();
    for _ in 0..208 {
        b.push(1.0);
    }
    let w = b.finish();
    for k in 0..NBANDS {
        assert!(w.energy[k] < 1e-6, "band {k}: {}", w.energy[k]);
    }
}

#[test]
fn windows_split_the_signal_without_changing_it() {
    // filtering in 4 windows of 208 samples gives the same energies, summed, as one window of 832
    let sig: Vec<f64> = (0..832).map(|i| libm::sin(i as f64 * 0.37) + 0.3 * libm::cos(i as f64 * 1.9)).collect();
    let mut a = Bands::new(&DEFAULT_BANDS_HZ, FS, 1e9).unwrap();
    let mut b = a.clone();
    let mut parts = [0.0; NBANDS];
    for c in sig.chunks(208) {
        for &x in c {
            a.push(x);
        }
        let w = a.finish();
        for k in 0..NBANDS {
            parts[k] += w.energy[k] * w.samples as f64;
        }
    }
    for &x in &sig {
        b.push(x);
    }
    let whole = b.finish();
    for k in 0..NBANDS {
        let rel = (parts[k] - whole.energy[k] * 832.0).abs() / (whole.energy[k] * 832.0);
        assert!(rel < 1e-12, "band {k}: {rel}");
    }
}

#[test]
fn onset_and_peak_of_a_tap() {
    let mut b = Bands::new(&DEFAULT_BANDS_HZ, FS, 0.05).unwrap();
    for i in 0..208 {
        b.push(if i == 100 { 1.0 } else { 0.0 });
    }
    let w = b.finish();
    assert_eq!(w.onset, Some(100));
    assert!(w.peak > 0.05 && w.peak < 1.0);
    assert_eq!(w.samples, 208);
    let quiet = b.finish();
    assert_eq!(quiet.onset, None);
    assert_eq!(quiet.samples, 0);
}

#[test]
fn invalid_bands_are_refused() {
    assert!(Biquad::band_pass(0.0, 10.0, FS).is_none());
    assert!(Biquad::band_pass(30.0, 10.0, FS).is_none());
    assert!(Biquad::band_pass(100.0, 450.0, FS).is_none()); // above Nyquist
    assert!(Bands::new(&[(5.0, 30.0), (30.0, 100.0), (100.0, 500.0)], FS, 1.0).is_none());
}

/// The 3 x 3 layout of the design record: devices 1.5 m apart.
fn layout() -> Vec<(f64, f64)> {
    let mut p = Vec::new();
    for j in 0..3 {
        for i in 0..3 {
            p.push((0.5 + 1.5 * i as f64, 0.5 + 1.5 * j as f64));
        }
    }
    p
}

/// Ten fixed tap positions inside the hull of the layout (the same list the simulator check will use).
const TAPS: [(f64, f64); 10] = [
    (1.00, 1.00), (2.10, 0.80), (3.20, 1.30), (0.90, 2.40), (2.00, 2.00),
    (2.75, 2.65), (3.40, 3.10), (1.30, 3.30), (2.45, 3.45), (1.70, 1.55),
];

fn energies(src: (f64, f64), p: f64) -> Vec<f64> {
    layout()
        .iter()
        .map(|&(x, y)| {
            let r = libm::sqrt((x - src.0).powi(2) + (y - src.1).powi(2));
            2.0 * r.max(0.025).powf(-p)
        })
        .collect()
}

#[test]
fn locates_exact_decay_with_fixed_exponent() {
    for &t in &TAPS {
        let f = locate(&layout(), &energies(t, 1.0), 0.05, 0.025, Decay::Fixed(1.0)).unwrap();
        let err = libm::sqrt((f.x - t.0).powi(2) + (f.y - t.1).powi(2));
        // the grid step is 0.05 m, so the nearest candidate is within 0.05 / sqrt(2)
        assert!(err <= 0.036, "tap {t:?} located at ({}, {}), error {err}", f.x, f.y);
    }
}

#[test]
fn locates_exact_decay_with_fitted_exponent() {
    for &t in &TAPS {
        let f = locate(&layout(), &energies(t, 1.6), 0.05, 0.025, Decay::Fitted).unwrap();
        let err = libm::sqrt((f.x - t.0).powi(2) + (f.y - t.1).powi(2));
        assert!(err <= 0.036, "tap {t:?} located at ({}, {}), error {err}", f.x, f.y);
        assert!((f.p - 1.6).abs() < 0.1, "tap {t:?}: fitted p = {}", f.p);
    }
}

#[test]
fn locate_refuses_bad_input() {
    let p = layout();
    let e = energies((2.0, 2.0), 1.0);
    assert!(locate(&p[..2], &e[..2], 0.05, 0.025, Decay::Fixed(1.0)).is_none());
    let mut z = e.clone();
    z[3] = 0.0;
    assert!(locate(&p, &z, 0.05, 0.025, Decay::Fixed(1.0)).is_none());
    assert!(locate(&p, &e, 0.0, 0.025, Decay::Fixed(1.0)).is_none());
}

#[test]
fn same_inputs_same_bits() {
    let e = energies((2.75, 2.65), 1.0);
    let a = locate(&layout(), &e, 0.05, 0.025, Decay::Fitted).unwrap();
    let b = locate(&layout(), &e, 0.05, 0.025, Decay::Fitted).unwrap();
    assert_eq!(a.x.to_bits(), b.x.to_bits());
    assert_eq!(a.residual.to_bits(), b.residual.to_bits());
}

#[test]
fn coarse_to_fine_locates_like_the_full_grid() {
    for &t in &TAPS {
        for decay in [Decay::Fixed(1.0), Decay::Fitted] {
            let p = if decay == Decay::Fitted { 1.6 } else { 1.0 };
            let f = locate_coarse_fine(&layout(), &energies(t, p), 0.2, 0.05, 0.025, decay).unwrap();
            let err = libm::sqrt((f.x - t.0).powi(2) + (f.y - t.1).powi(2));
            assert!(err <= 0.036, "tap {t:?} ({decay:?}) located at ({}, {}), error {err}", f.x, f.y);
        }
    }
}

#[test]
fn too_many_devices_are_refused() {
    let pos: Vec<(f64, f64)> = (0..MAX_DEVICES + 1).map(|k| (k as f64, (k % 3) as f64)).collect();
    let e = vec![1.0; pos.len()];
    assert!(locate(&pos, &e, 0.5, 0.025, Decay::Fixed(1.0)).is_none());
    assert!(locate_coarse_fine(&pos, &e, 0.5, 0.25, 0.025, Decay::Fixed(1.0)).is_none());
    assert!(locate_coarse_fine(&layout(), &energies((2.0, 2.0), 1.0), 0.05, 0.2, 0.025, Decay::Fixed(1.0)).is_none());
}
