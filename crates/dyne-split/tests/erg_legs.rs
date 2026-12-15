//! erg's per-leg split written as a dyne-split problem, with its costs (issue #367).
//!
//! The robot is erg's quadruped at the commit gauss pins: erg `a8655b5`, `models/quadruped.xml` (SHA-256
//! `879cfb657c53d5764d287746cca65c09a9fd3dc82eaeae5f16861a3dbe553dc9`, MIT OR Apache-2.0). It has 13 bodies and 12
//! hinge joints `{FL,FR,HL,HR}_{hip_abd,hip_flex,knee}`, 3 per leg, each with a position actuator. Nothing of erg is
//! copied here; the sizes below are the ones gauss uses (`gauss/env.py`, as relayed by the coordinator on 2026-12-15):
//!
//! - the legs in ring order FL, FR, RR, RL; leg `i` exchanges with `i ^ 1` (the other leg at the same end) and `3 - i`
//!   (the other leg on the same side);
//! - each directed message per control step is the sender's foot contact (1) and 4 learned values: 5 values;
//! - every leg also reads the shared body values: base angular velocity (3), gravity direction (3), command (3): 9;
//! - a leg's controller has 38 inputs; the central controller has 63.
//!
//! A leg's own sensor values are then 38 − 9 − 2 × 5 = 19 (derived, not read from gauss). How the central
//! controller's 63 inputs divide between the legs is not known here; the central case below takes the 54 that are not
//! body values from the legs as 14, 14, 13, 13 (an assumption, stated), and sends each leg its 3 actions back.
//!
//! The hidden width `H` of the networks is a parameter: the bytes and the neighbour counts do not depend on it.
//!
//! Written by an AI assistant (Claude Code), 2026-12-15.

use dyne_split::{check, evaluate, Device, Devices, Link, Problem, Split, Vertex};

const F64: u64 = 8;
const LEGS: usize = 4;
const BODY_VALUES: u64 = 9;
const MESSAGE_VALUES: u64 = 5;
const LEG_INPUTS: u64 = 38;
const CENTRAL_INPUTS: u64 = 63;
const OWN_VALUES: u64 = LEG_INPUTS - BODY_VALUES - 2 * MESSAGE_VALUES; // 19
const JOINTS_PER_LEG: u64 = 3;

/// The ring of gauss: leg `i`'s neighbours.
fn neighbours(i: usize) -> [usize; 2] {
    [i ^ 1, 3 - i]
}

/// A network `inputs → H → H → outputs`: multiply-adds per step and the bytes of its weights and biases.
fn network(inputs: u64, h: u64, outputs: u64) -> (f64, u64) {
    let weights = inputs * h + h * h + h * outputs;
    let biases = h + h + outputs;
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
/// sensors (staying on the leg), the body values, and each leg's controller, whose value is its 5-value message.
fn per_leg(h: u64) -> (Problem, Split) {
    let mut p = Problem::default();
    let mut device = Vec::new();
    let body = p.add(Vertex { ops: 0.0, memory: F64 * BODY_VALUES, out_bytes: F64 * BODY_VALUES, raw_owner: None });
    device.push(LEGS);
    let sensors: Vec<usize> = (0..LEGS)
        .map(|l| {
            device.push(l);
            p.add(Vertex { ops: 0.0, memory: F64 * OWN_VALUES, out_bytes: F64 * OWN_VALUES, raw_owner: None })
        })
        .collect();
    let (ops, memory) = network(LEG_INPUTS, h, MESSAGE_VALUES - 1 + JOINTS_PER_LEG);
    let ctrl: Vec<usize> = (0..LEGS)
        .map(|l| {
            device.push(l);
            p.add(Vertex { ops, memory, out_bytes: F64 * MESSAGE_VALUES, raw_owner: None })
        })
        .collect();
    for l in 0..LEGS {
        p.need(ctrl[l], sensors[l]);
        p.need(ctrl[l], body);
        for n in neighbours(l) {
            p.need(ctrl[l], ctrl[n]); // the message sent at step t, read at t + 1
        }
    }
    (p, Split { device })
}

/// The central controller on device 4, reading the legs' values and the body values, sending each leg its actions.
fn central(h: u64) -> (Problem, Split) {
    let mut p = Problem::default();
    let mut device = Vec::new();
    let per_leg_values = [14u64, 14, 13, 13]; // 63 − 9 = 54 leg values; this division is an assumption
    assert_eq!(per_leg_values.iter().sum::<u64>() + BODY_VALUES, CENTRAL_INPUTS);
    let sensors: Vec<usize> = (0..LEGS)
        .map(|l| {
            device.push(l);
            p.add(Vertex { ops: 0.0, memory: F64 * per_leg_values[l], out_bytes: F64 * per_leg_values[l], raw_owner: None })
        })
        .collect();
    let body = p.add(Vertex { ops: 0.0, memory: F64 * BODY_VALUES, out_bytes: F64 * BODY_VALUES, raw_owner: None });
    device.push(LEGS);
    let (ops, memory) = network(CENTRAL_INPUTS, h, JOINTS_PER_LEG * LEGS as u64);
    // the controller's value is what each leg receives: its 3 actions
    let k = p.add(Vertex { ops, memory, out_bytes: F64 * JOINTS_PER_LEG, raw_owner: None });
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

fn max_neighbours(r: &dyne_split::Report, n: usize) -> usize {
    let mut nb = vec![vec![false; n]; n];
    for t in &r.traffic {
        nb[t.from][t.to] = true;
        nb[t.to][t.from] = true;
    }
    nb.iter().map(|x| x.iter().filter(|&&b| b).count()).max().unwrap()
}

#[test]
fn the_ring_is_gausss() {
    // FL–FR, FR–RR, RR–RL, RL–FL: every leg has two neighbours, and the relation is symmetric
    for i in 0..LEGS {
        for n in neighbours(i) {
            assert!(neighbours(n).contains(&i), "{i} {n}");
        }
    }
    assert_eq!(neighbours(0), [1, 3]); // FL: FR (same end), RL (same side)
    assert_eq!(neighbours(2), [3, 1]); // RR: RL, FR
    assert_eq!(OWN_VALUES, 19);
}

#[test]
fn per_leg_split_costs_and_constraints() {
    let d = devices();
    for h in [16u64, 32, 64] {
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

        let (pc, sc) = central(h);
        assert!(check(&pc, &d, &sc, 1.0).is_empty());
        let rc = evaluate(&pc, &d, &sc);
        assert_eq!(rc.bytes, 54 * F64 + LEGS as u64 * JOINTS_PER_LEG * F64); // 432 up, 96 down
        assert_eq!(rc.bytes, 528);
        // with the same hidden width, the busiest per-leg device computes less than the central one
        let leg_ops = r.devices[..LEGS].iter().map(|c| c.ops).fold(0.0, f64::max);
        assert!(leg_ops < rc.devices[LEGS].ops, "h = {h}");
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
