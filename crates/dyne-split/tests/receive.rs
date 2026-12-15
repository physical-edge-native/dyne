//! The two receive models of the cost model (issue #361): messages one after another, or overlapping waits with the
//! radio time adding up.

use dyne_split::build::{grid, rectangles, Stencil};
use dyne_split::{evaluate, evaluate_with, Device, Devices, Link, ReceiveModel, Vertex};

const POINT: Vertex = Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None };

fn group(n: usize, ops_per_s: f64, latency_s: f64, loss: f64) -> Devices {
    let mut d = Devices::default();
    for _ in 0..n {
        d.devices.push(Device { ops_per_s, memory: 1 << 30, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
    }
    for a in 0..n {
        for b in a + 1..n {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s, loss, joules_per_bit: 1e-7 });
        }
    }
    d
}

#[test]
fn sequential_is_evaluate_and_overlapped_never_takes_longer() {
    let p = grid([41, 41], Stencil::Axis, POINT);
    for (parts, loss) in [([2, 2], 0.0), ([3, 3], 0.1), ([1, 4], 0.0), ([2, 3], 0.2)] {
        let d = group(parts[0] * parts[1], 1.5e5, 2e-3, loss);
        let s = rectangles([41, 41], parts);
        let seq = evaluate_with(&p, &d, &s, ReceiveModel::Sequential);
        assert_eq!(seq, evaluate(&p, &d, &s), "{parts:?}");
        let ovl = evaluate_with(&p, &d, &s, ReceiveModel::Overlapped);
        assert!(ovl.step_s <= seq.step_s, "{parts:?}");
        // only the receive time differs
        assert_eq!((ovl.bytes, ovl.joules.to_bits(), &ovl.traffic), (seq.bytes, seq.joules.to_bits(), &seq.traffic));
        for (o, q) in ovl.devices.iter().zip(&seq.devices) {
            assert!(o.receive_s <= q.receive_s);
            assert_eq!((o.ops, o.compute_s, o.bytes_in), (q.ops, q.compute_s, q.bytes_in));
        }
    }
}

#[test]
fn one_incoming_link_gives_the_same_time_and_the_formula_holds() {
    // 2 strips: each device has one neighbour, so both models agree
    let p = grid([41, 41], Stencil::Axis, POINT);
    let d = group(2, 1.5e5, 2e-3, 0.1);
    let s = rectangles([41, 41], [1, 2]);
    let (seq, ovl) = (evaluate_with(&p, &d, &s, ReceiveModel::Sequential), evaluate_with(&p, &d, &s, ReceiveModel::Overlapped));
    for (o, q) in ovl.devices.iter().zip(&seq.devices) {
        assert!((o.receive_s - q.receive_s).abs() <= 1e-15 * q.receive_s, "{} {}", o.receive_s, q.receive_s);
    }

    // 2 x 2 on 41 x 41: every block has two neighbours; device 0 (21 x 21) receives one row of 21 points from each
    let d = group(4, 1.5e5, 2e-3, 0.0);
    let s = rectangles([41, 41], [2, 2]);
    let ovl = evaluate_with(&p, &d, &s, ReceiveModel::Overlapped);
    let seq = evaluate_with(&p, &d, &s, ReceiveModel::Sequential);
    let in0 = seq.devices[0].bytes_in as f64;
    let want_seq = 2.0 * 2e-3 + in0 / 1e6;
    let want_ovl = 2e-3 + in0 / 1e6;
    assert!((seq.devices[0].receive_s - want_seq).abs() < 1e-15, "{}", seq.devices[0].receive_s);
    assert!((ovl.devices[0].receive_s - want_ovl).abs() < 1e-15, "{}", ovl.devices[0].receive_s);
}

/// With the boards' figures of docs/research/2026-12-15-grid-split-on-the-boards.md (1.5 × 10^5 operations per
/// second, 2 ms per message), 41 × 41 heat on 4 boards: the models disagree on the faster shape. Sequential: strips
/// 1 × 4 by about 4%. Overlapped: rectangles 2 × 2 by about 2%, because the strips' larger first block (11 rows) then
/// decides. This is what the hardware day measures (issue #340).
#[test]
fn the_two_models_choose_differently_on_the_boards_figures() {
    let p = grid([41, 41], Stencil::Axis, POINT);
    let d = group(4, 1.5e5, 2e-3, 0.0);
    let (rect, strips) = (rectangles([41, 41], [2, 2]), rectangles([41, 41], [1, 4]));
    let t = |s, m| evaluate_with(&p, &d, s, m).step_s;
    let (rs, ss) = (t(&rect, ReceiveModel::Sequential), t(&strips, ReceiveModel::Sequential));
    let (ro, so) = (t(&rect, ReceiveModel::Overlapped), t(&strips, ReceiveModel::Overlapped));
    println!("sequential: 2x2 {:.2} ms, 1x4 {:.2} ms; overlapped: 2x2 {:.2} ms, 1x4 {:.2} ms", rs * 1e3, ss * 1e3, ro * 1e3, so * 1e3);
    assert!(ss < rs, "sequential: strips are faster");
    assert!(ro < so, "overlapped: rectangles are faster");
}
