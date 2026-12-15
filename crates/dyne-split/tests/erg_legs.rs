//! erg's per-leg split written as a dyne-split problem, with its costs (issue #367).
//!
//! The robot is erg's quadruped at the commit gauss pins: erg `a8655b5`, `models/quadruped.xml` (SHA-256
//! `879cfb657c53d5764d287746cca65c09a9fd3dc82eaeae5f16861a3dbe553dc9`, MIT OR Apache-2.0). It has 13 bodies and 12
//! hinge joints `{FL,FR,HL,HR}_{hip_abd,hip_flex,knee}`, 3 per leg, each with a position actuator. The sizes are
//! gauss's, read-only from `gauss/env.py` at gauss `72eb720` (SHA-256
//! `d4c27f03a030720968b10af0060390d23216c6976d2488b531a2d43b7c711509`; docstring lines 7–30, `LEG_OBS` at line 105).
//! Nothing of erg or gauss is copied here.
//!
//! - The legs in gauss's ring order FL, FR, RR, RL (`LEGS`; erg's XML calls the hind legs HL, HR). Leg `i` exchanges
//!   with `i ^ 1` (the other leg at the same end) and `3 - i` (the other leg on the same side) (`NEIGHBOURS`).
//! - A directed message per control step is the sender's foot contact and 4 learned values: 5 (`MSG_SIZE`). It is
//!   read one control step later.
//! - A leg's observation, 38 values: its own joint positions, velocities, loads and previous action (4 × 3), its foot
//!   contact (1), the base angular velocity, gravity direction and command (9), a leg identifier (4), the two
//!   messages (2 × 5) (`LEG_OBS` = 36), and the gait clock (2). Its action is 3 joint targets and 4 learned values
//!   (7, `LEG_ACT`). So 19 values are the leg's own, 9 the shared body values, 10 its neighbours'.
//! - The central observation, 63 values: the body values (9), joint positions, velocities and loads (3 × 12), the
//!   previous action (12), foot contacts (4) and the gait clock (2). Each leg sends it 10 values (3 positions,
//!   3 velocities, 3 loads, 1 contact); the previous action and the clock are the controller's own. It sends each leg
//!   its 3 actions.
//! - The body values come from the simulator's body state, the same 9 for every leg: a shared source, here one
//!   device. gauss does not use the per-leg IMU sites of erg's XML (`FL_imu` … on the torso); if each leg computed
//!   the body values from its own IMU, the per-leg split would not need the shared source.
//! - The hidden layers (gauss at erg's size): per leg 2 of equal width, 32 or 64; central 256, 128, 64.
//!
//! Written by an AI assistant (Claude Code), 2026-12-15.

use dyne_split::{check, evaluate, Device, Devices, Link, Problem, Report, Split, Vertex};

const F64: u64 = 8;
const LEGS: usize = 4;
const JOINTS_PER_LEG: u64 = 3;
const BODY_VALUES: u64 = 9;
const MESSAGE_VALUES: u64 = 5;
const LEG_INPUTS: u64 = 38;
const LEG_OUTPUTS: u64 = JOINTS_PER_LEG + MESSAGE_VALUES - 1; // 7: joint targets and learned values
const OWN_VALUES: u64 = LEG_INPUTS - BODY_VALUES - 2 * MESSAGE_VALUES; // 19
const CENTRAL_INPUTS: u64 = 63;
const LEG_TO_CENTRAL: u64 = 3 * JOINTS_PER_LEG + 1; // positions, velocities, loads, contact: 10
const CENTRAL_OWN: u64 = 4 * JOINTS_PER_LEG + 2; // previous action (12) and gait clock (2), kept on the controller
const CENTRAL_HIDDEN: [u64; 3] = [256, 128, 64];

/// gauss's ring: leg `i`'s neighbours.
fn neighbours(i: usize) -> [usize; 2] {
    [i ^ 1, 3 - i]
}

/// A network `inputs → hidden… → outputs`: operations per step (a multiply and an add per weight) and the bytes of
/// its weights and biases.
fn network(inputs: u64, hidden: &[u64], outputs: u64) -> (f64, u64) {
    let mut widths = vec![inputs];
    widths.extend_from_slice(hidden);
    widths.push(outputs);
    let weights: u64 = widths.windows(2).map(|w| w[0] * w[1]).sum();
    let biases: u64 = widths[1..].iter().sum();
    (2.0 * weights as f64, F64 * (weights + biases))
}

/// Five devices, every pair linked (the cost model's placeholder link: 10^6 bytes per second, 1 ms).
fn devices() -> Devices {
    let mut d = Devices::default();
    for _ in 0..=LEGS {
        d.devices.push(Device { ops_per_s: 1e7, memory: 1 << 30, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
    }
    for a in 0..=LEGS {
        for b in a + 1..=LEGS {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

/// The per-leg split: devices 0–3 are the legs (FL, FR, RR, RL), device 4 the body source. Vertices: each leg's own
/// values (staying on the leg), the body values, and each leg's controller, whose value is its 5-value message.
fn per_leg(h: u64) -> (Problem, Split) {
    let mut p = Problem::default();
    let mut device = Vec::new();
    let body = p.add(Vertex { ops: 0.0, memory: F64 * BODY_VALUES, out_bytes: F64 * BODY_VALUES, raw_owner: None });
    device.push(LEGS);
    let own: Vec<usize> = (0..LEGS)
        .map(|l| {
            device.push(l);
            p.add(Vertex { ops: 0.0, memory: F64 * OWN_VALUES, out_bytes: F64 * OWN_VALUES, raw_owner: None })
        })
        .collect();
    let (ops, memory) = network(LEG_INPUTS, &[h, h], LEG_OUTPUTS);
    let ctrl: Vec<usize> = (0..LEGS)
        .map(|l| {
            device.push(l);
            p.add(Vertex { ops, memory, out_bytes: F64 * MESSAGE_VALUES, raw_owner: None })
        })
        .collect();
    for l in 0..LEGS {
        p.need(ctrl[l], own[l]);
        p.need(ctrl[l], body);
        for n in neighbours(l) {
            p.need(ctrl[l], ctrl[n]); // the message sent at step t, read at t + 1
        }
    }
    (p, Split { device })
}

/// The central controller on device 4, with the body values and its own previous action and clock, reading 10 values
/// from each leg and sending each leg its 3 actions.
fn central() -> (Problem, Split) {
    let mut p = Problem::default();
    let mut device = Vec::new();
    assert_eq!(BODY_VALUES + LEGS as u64 * LEG_TO_CENTRAL + CENTRAL_OWN, CENTRAL_INPUTS);
    let sensors: Vec<usize> = (0..LEGS)
        .map(|l| {
            device.push(l);
            p.add(Vertex { ops: 0.0, memory: F64 * LEG_TO_CENTRAL, out_bytes: F64 * LEG_TO_CENTRAL, raw_owner: None })
        })
        .collect();
    let body = p.add(Vertex { ops: 0.0, memory: F64 * BODY_VALUES, out_bytes: F64 * BODY_VALUES, raw_owner: None });
    device.push(LEGS);
    let (ops, memory) = network(CENTRAL_INPUTS, &CENTRAL_HIDDEN, JOINTS_PER_LEG * LEGS as u64);
    // the controller's value is what each leg receives: its 3 actions
    let k = p.add(Vertex { ops, memory: memory + F64 * CENTRAL_OWN, out_bytes: F64 * JOINTS_PER_LEG, raw_owner: None });
    device.push(LEGS);
    for s in sensors {
        p.need(k, s);
    }
    p.need(k, body);
    // each leg's actuators read the controller's output
    for l in 0..LEGS {
        let act = p.add(Vertex { ops: 0.0, memory: F64 * JOINTS_PER_LEG, out_bytes: 0, raw_owner: None });
        device.push(l);
        p.need(act, k);
    }
    (p, Split { device })
}

fn max_neighbours(r: &Report, n: usize) -> usize {
    let mut nb = vec![vec![false; n]; n];
    for t in &r.traffic {
        nb[t.from][t.to] = true;
        nb[t.to][t.from] = true;
    }
    nb.iter().map(|x| x.iter().filter(|&&b| b).count()).max().unwrap()
}

#[test]
fn the_sizes_and_the_ring_are_gausss() {
    // FL–FR, FR–RR, RR–RL, RL–FL: every leg has two neighbours, and the relation is symmetric
    for i in 0..LEGS {
        for n in neighbours(i) {
            assert!(neighbours(n).contains(&i), "{i} {n}");
        }
    }
    assert_eq!(neighbours(0), [1, 3]); // FL: FR (same end), RL (same side)
    assert_eq!(neighbours(2), [3, 1]); // RR: RL, FR
    // LEG_OBS = 4 * 3 + 1 + 9 + 4 + 2 * 5 = 36, plus the 2-value clock
    assert_eq!(4 * JOINTS_PER_LEG + 1 + BODY_VALUES + LEGS as u64 + 2 * MESSAGE_VALUES + 2, LEG_INPUTS);
    // own: positions, velocities, loads, previous action, contact, identifier, clock
    assert_eq!(4 * JOINTS_PER_LEG + 1 + LEGS as u64 + 2, OWN_VALUES);
    assert_eq!(OWN_VALUES, 19);
}

#[test]
fn per_leg_and_central_costs() {
    let d = devices();
    let (pc, sc) = central();
    assert!(check(&pc, &d, &sc, 1.0).is_empty(), "the central split breaks no constraint");
    let rc = evaluate(&pc, &d, &sc);
    assert_eq!(rc.bytes, LEGS as u64 * (LEG_TO_CENTRAL + JOINTS_PER_LEG) * F64); // 320 up, 96 down
    assert_eq!(rc.bytes, 416);
    assert_eq!(max_neighbours(&rc, LEGS + 1), 4);
    for h in [32u64, 64] {
        let (p, s) = per_leg(h);
        assert!(check(&p, &d, &s, 1.0).is_empty(), "the per-leg split breaks no constraint");
        let r = evaluate(&p, &d, &s);
        // 8 directed leg messages of 5 values, and the body values to 4 legs
        assert_eq!(r.bytes, 8 * MESSAGE_VALUES * F64 + LEGS as u64 * BODY_VALUES * F64, "h = {h}");
        assert_eq!(r.bytes, 608);
        for l in 0..LEGS {
            // each leg sends its message to its 2 neighbours, and receives 2 messages and the body values
            assert_eq!(r.devices[l].bytes_out, 2 * MESSAGE_VALUES * F64);
            assert_eq!(r.devices[l].bytes_in, 2 * MESSAGE_VALUES * F64 + BODY_VALUES * F64);
        }
        assert_eq!(max_neighbours(&r, LEGS + 1), 4, "the body source reaches 4 legs; a leg has 3 (within the firmware's 4)");
        // a leg's network is far smaller than the central 256-128-64 one
        let leg_ops = r.devices[..LEGS].iter().map(|c| c.ops).fold(0.0, f64::max);
        assert!(leg_ops * 4.0 < rc.devices[LEGS].ops, "h = {h}");
        println!(
            "h = {h}: per-leg {} B/step, step {:.3} ms, busiest leg {} ops; central {} B/step, step {:.3} ms, {} ops",
            r.bytes,
            r.step_s * 1e3,
            leg_ops,
            rc.bytes,
            rc.step_s * 1e3,
            rc.devices[LEGS].ops
        );
    }
}
