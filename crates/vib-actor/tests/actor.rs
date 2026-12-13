//! vib-actor against vib-core called directly, and the WebAssembly build against the native one (issue #202).
//!
//! The WebAssembly test needs the release build first:
//!   cargo build --release --target wasm32-unknown-unknown && cargo test --release
//! (scripts/ci-check.sh does both). Written by an AI assistant (Claude Code).

use dyne_wire::abi::vib::*;
use vib_actor::{new_state, Vib};
use vib_core::{Bands, DEFAULT_BANDS_HZ};

const FS: f64 = 833.0;
const DT: f64 = 0.05;

/// A deterministic test signal: gravity on one axis, small noise, and decaying 60 Hz bursts (taps) at 0.4 s and 1.1 s.
fn sample(i: u64, g_axis: usize) -> (i64, [f64; 3]) {
    let t = i as f64 / FS;
    // time stamps as the firmware gives them: whole microseconds
    let t_us = (t * 1e6) as i64 + 1;
    let mut a = [0.0; 3];
    a[g_axis] = 9.81;
    // xorshift noise, bit-reproducible
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    let noise = ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.004;
    for k in 0..3 {
        a[k] += noise * (k as f64 + 1.0);
    }
    for t_tap in [0.4, 1.1] {
        if t >= t_tap {
            let s = t - t_tap;
            a[2] += 2.0 * libm_exp(-s * 40.0) * libm_sin(2.0 * core::f64::consts::PI * 60.0 * s);
        }
    }
    (t_us, a)
}

fn libm_exp(x: f64) -> f64 {
    // the test only needs the same input for both sides; std is fine here
    x.exp()
}
fn libm_sin(x: f64) -> f64 {
    x.sin()
}

/// Runs the actor natively: pushes the samples up to each step's end, then steps; returns all outputs per step.
fn run_native(axis: u32, g_axis: usize, steps: u64) -> Vec<Vec<f64>> {
    let mut v: Vib = new_state();
    v.cfg(CFG_AXIS, axis as f64);
    assert_eq!(v.init(DT), 0);
    let mut i = 0u64;
    let mut out = Vec::new();
    for _ in 0..steps {
        let until = v.need_until();
        loop {
            let (t, a) = sample(i, g_axis);
            if t > until {
                break;
            }
            assert_eq!(v.push(t, a), PUSH_OK);
            i += 1;
        }
        v.step();
        out.push((0..G_LEN).map(|k| v.get(k)).collect());
    }
    out
}

/// Each window's energies, peak and onset equal vib-core's Bands fed the samples directly (window 0, the warm-up,
/// has no output; it is where the filters' start-up transient after the step of gravity falls).
#[test]
fn windows_equal_vib_core() {
    let steps = 40; // 2 s = 8 windows of 0.25 s
    let out = run_native(AXIS_Z, 2, steps);
    // reference: vib-core over the same partition (t in (w W, (w+1) W], W = 250 000 µs)
    let mut b = Bands::new(&DEFAULT_BANDS_HZ, FS, 0.05).unwrap();
    let mut i = 0u64;
    let mut refs = Vec::new();
    for w in 0..8i64 {
        let end = (w + 1) * 250_000;
        let mut onset_us = -1i64;
        loop {
            let (t, a) = sample(i, 2);
            if t > end {
                break;
            }
            let before = b.onset().is_some();
            b.push(a[2]);
            if !before && b.onset().is_some() {
                onset_us = t;
            }
            i += 1;
        }
        refs.push((b.finish(), onset_us));
    }
    // the actor finishes window w at the step whose end is (w+1) W, i.e. after step 5w+4
    // window 0 is the warm-up (no output); the filters run continuously from the first sample
    assert_eq!(out[4][G_WINDOW as usize], -1.0);
    for (w, (rw, onset_us)) in refs.iter().enumerate().skip(1) {
        let o = &out[5 * w + 4];
        assert_eq!(o[G_WINDOW as usize], w as f64);
        for k in 0..3 {
            assert_eq!(o[(G_ENERGY + k) as usize].to_bits(), rw.energy[k as usize].to_bits(), "window {w} band {k}");
        }
        assert_eq!(o[G_PEAK as usize].to_bits(), rw.peak.to_bits());
        assert_eq!(o[G_ONSET as usize], rw.onset.map_or(-1.0, |x| x as f64));
        assert_eq!(o[G_ONSET_US as usize], *onset_us as f64);
        assert_eq!(o[G_SAMPLES as usize], rw.samples as f64);
    }
    // the taps at 0.4 s and 1.1 s are in windows 1 and 4, and nothing else crosses the threshold
    let onsets: Vec<usize> = (1..8).filter(|&w| out[5 * w + 4][G_ONSET as usize] >= 0.0).collect();
    assert_eq!(onsets, vec![1, 4]);
}

/// AXIS_AUTO picks the axis carrying gravity in window 0 and gives output from window 1, with filters that have run
/// on that axis since the first sample (the same output as a fixed axis).
#[test]
fn auto_axis_picks_gravity() {
    let out = run_native(AXIS_AUTO, 1, 10);
    assert_eq!(out[3][G_AXIS as usize], -1.0);
    assert_eq!(out[4][G_AXIS as usize], 1.0);
    assert_eq!(out[4][G_WINDOW as usize], -1.0);
    assert_eq!(out[9][G_WINDOW as usize], 1.0);
    let fixed = run_native(AXIS_Y, 1, 10);
    for k in [G_WINDOW, G_ENERGY, G_ENERGY + 1, G_ENERGY + 2, G_PEAK, G_ONSET, G_SAMPLES] {
        assert_eq!(out[9][k as usize].to_bits(), fixed[9][k as usize].to_bits());
    }
}

/// A sample in an already finished window is counted as late and dropped.
#[test]
fn late_samples_are_dropped() {
    let mut v: Vib = new_state();
    v.cfg(CFG_AXIS, AXIS_Z as f64);
    assert_eq!(v.init(DT), 0);
    for _ in 0..5 {
        v.step();
    }
    assert_eq!(v.push(100_000, [0.0, 0.0, 9.81]), PUSH_LATE);
    assert_eq!(v.get(G_LATE), 1.0);
    assert_eq!(v.push(250_001, [0.0, 0.0, 9.81]), PUSH_OK);
}

/// The WebAssembly build gives the same bits as the native build, step by step.
#[test]
fn wasm_equals_native() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/vib_actor.wasm");
    let bytes = std::fs::read(path).expect("build the WebAssembly file first (cargo build --release --target wasm32-unknown-unknown)");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let mut store = wasmi::Store::new(&engine, ());
    let linker: wasmi::Linker<()> = wasmi::Linker::new(&engine);
    let inst = linker.instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
    let cfg = inst.get_typed_func::<(u32, f64), ()>(&store, "dyne_cfg").unwrap();
    let init = inst.get_typed_func::<(u32, u32, u32, u32, f64, f64, f64), i32>(&store, "dyne_init2d").unwrap();
    let push = inst.get_typed_func::<(i64, f64, f64, f64, f64, f64, f64), i32>(&store, "dyne_imu_push").unwrap();
    let need = inst.get_typed_func::<(), i64>(&store, "dyne_imu_need_until_us").unwrap();
    let step = inst.get_typed_func::<(), i32>(&store, "dyne_step").unwrap();
    let get = inst.get_typed_func::<u32, f64>(&store, "dyne_get").unwrap();
    let len = inst.get_typed_func::<(), u32>(&store, "dyne_len").unwrap();
    assert_eq!(len.call(&mut store, ()).unwrap(), G_LEN);
    cfg.call(&mut store, (CFG_AXIS, AXIS_AUTO as f64)).unwrap();
    assert_eq!(init.call(&mut store, (1, 1, 0, 0, 1.0, 0.0, DT)).unwrap(), 0);
    let steps = 40;
    let native = run_native(AXIS_AUTO, 2, steps);
    let mut i = 0u64;
    for s in 0..steps as usize {
        let until = need.call(&mut store, ()).unwrap();
        loop {
            let (t, a) = sample(i, 2);
            if t > until {
                break;
            }
            assert_eq!(push.call(&mut store, (t, a[0], a[1], a[2], 0.0, 0.0, 0.0)).unwrap(), PUSH_OK);
            i += 1;
        }
        step.call(&mut store, ()).unwrap();
        for k in 0..G_LEN {
            let w = get.call(&mut store, k).unwrap();
            assert_eq!(w.to_bits(), native[s][k as usize].to_bits(), "step {s} index {k}");
        }
    }
}
