//! Partitioners on Dyne's cases (issue #332, step 2): structure-aware against general.

use dyne_split::build::{chain, dense, grid, rectangles, rows, runs, Stencil};
use dyne_split::partition::{best_rectangles, greedy, weighted_runs, GreedyOptions};
use dyne_split::{check, evaluate, Device, Devices, Link, Problem, Split, Vertex};

/// The devices here run at a few operations per second (only the ratios matter), so the deadline is generous.
const DEADLINE: f64 = 1e9;

const POINT: Vertex = Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None };

fn group(speeds: &[f64], memory: u64) -> Devices {
    let mut d = Devices::default();
    for &s in speeds {
        d.devices.push(Device { ops_per_s: s, memory, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
    }
    for a in 0..speeds.len() {
        for b in a + 1..speeds.len() {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

fn loads(p: &Problem, s: &Split, nd: usize) -> Vec<f64> {
    let mut l = vec![0.0; nd];
    for (v, &d) in s.device.iter().enumerate() {
        l[d] += p.vertices[v].ops;
    }
    l
}

#[test]
fn weighted_runs_follow_the_speeds() {
    assert_eq!(weighted_runs(10, &[1.0, 1.0]), vec![(0, 5), (5, 5)]);
    assert_eq!(weighted_runs(10, &[3.0, 1.0]), vec![(0, 8), (8, 2)]); // 7.5 / 2.5: tie goes to the first
    assert_eq!(weighted_runs(7, &[1.0, 1.0, 1.0]), vec![(0, 3), (3, 2), (5, 2)]);
    // equal weights give Dyne's own rule (the first n % p runs one longer)
    for (n, p) in [(65, 16), (41, 3), (100, 7)] {
        assert_eq!(weighted_runs(n, &vec![1.0; p]), runs(n, p), "{n} {p}");
    }
    // a PC 50 times faster than three microcontrollers
    let r = weighted_runs(1000, &[50.0, 1.0, 1.0, 1.0]);
    assert_eq!(r.iter().map(|x| x.1).sum::<usize>(), 1000);
    assert_eq!(r[0].1, 943);
}

#[test]
fn best_rectangles_minimise_the_border() {
    assert_eq!(best_rectangles([41, 41], 4, 3), Some([2, 2]));
    assert_eq!(best_rectangles([41, 41], 16, 3), Some([4, 4]));
    assert_eq!(best_rectangles([200, 20], 8, 3), Some([8, 1])); // cut across the long side
    assert_eq!(best_rectangles([25, 23, 21], 8, 3), Some([2, 2, 2]));
    assert_eq!(best_rectangles([5, 5], 16, 3), None); // blocks too small
    // and it is the smallest of all factorisations by the exact traffic too
    let pts = [41usize, 41];
    let pr = grid(pts, Stencil::Axis, POINT);
    let best = best_rectangles(pts, 6, 3).unwrap();
    let d = group(&[1.0; 6], 1 << 30);
    let b = evaluate(&pr, &d, &rectangles(pts, best)).bytes;
    for parts in [[1, 6], [2, 3], [3, 2], [6, 1]] {
        assert!(b <= evaluate(&pr, &d, &rectangles(pts, parts)).bytes, "{parts:?}");
    }
}

#[test]
fn greedy_is_deterministic_and_balanced_on_a_grid() {
    let pts = [41usize, 41];
    let p = grid(pts, Stencil::Axis, POINT);
    let d = group(&[1.0; 4], 1 << 30);
    let s = greedy(&p, &d, GreedyOptions::default());
    assert_eq!(s, greedy(&p, &d, GreedyOptions::default()));
    assert!(check(&p, &d, &s, DEADLINE).is_empty());
    let share = 41.0 * 41.0 * 10.0 / 4.0;
    for l in loads(&p, &s, 4) {
        assert!(l <= share * 1.05 + 10.0 && l >= share * 0.9, "load {l} share {share}");
    }
    // compared with the structure-aware rectangles: at most twice the border traffic
    let rect = evaluate(&p, &d, &rectangles(pts, best_rectangles(pts, 4, 3).unwrap())).bytes;
    let gr = evaluate(&p, &d, &s).bytes;
    println!("41x41 on 4 devices: rectangles {rect} bytes per step, greedy {gr}");
    assert!(gr <= 2 * rect, "greedy {gr} rectangles {rect}");
}

#[test]
fn greedy_follows_device_speeds() {
    let p = chain(400, POINT);
    let d = group(&[3.0, 1.0], 1 << 30);
    let s = greedy(&p, &d, GreedyOptions::default());
    let l = loads(&p, &s, 2);
    assert!((l[0] / (l[0] + l[1]) - 0.75).abs() < 0.03, "{l:?}");
    // a chain should be cut once
    assert_eq!(evaluate(&p, &d, &s).bytes, 16);
}

#[test]
fn greedy_respects_memory() {
    let p = chain(100, POINT); // 1600 bytes in all
    let mut d = group(&[10.0, 1.0], 1 << 30);
    d.devices[0].memory = 800; // the fast device can hold only half
    let s = greedy(&p, &d, GreedyOptions::default());
    assert!(check(&p, &d, &s, DEADLINE).is_empty(), "{:?}", check(&p, &d, &s, DEADLINE));
    assert_eq!(loads(&p, &s, 2)[0], 500.0);
}

#[test]
fn greedy_keeps_raw_data_with_its_owner() {
    // 8 sensors (raw, owner 1) each feeding one of 8 model vertices in a chain; device 0 is the owner's, device 1
    // a central computer of another domain
    let mut p = Problem::default();
    let mut model = Vec::new();
    for _ in 0..8 {
        let s = p.add(Vertex { ops: 1.0, memory: 8, out_bytes: 8, raw_owner: Some(1) });
        let m = p.add(POINT);
        p.need(m, s);
        model.push(m);
    }
    for w in model.windows(2) {
        p.need(w[0], w[1]);
        p.need(w[1], w[0]);
    }
    let mut d = group(&[1.0, 1.0], 1 << 30);
    d.devices[0].domain = 1;
    d.devices[1].central = true;
    let s = greedy(&p, &d, GreedyOptions::default());
    for v in 0..p.len() {
        if p.vertices[v].raw_owner.is_some() {
            assert_eq!(s.device[v], 0);
        }
    }
    // the model vertices next to a sensor stay with it (no raw value is sent to the central computer)
    assert!(check(&p, &d, &s, DEADLINE).is_empty(), "{:?}", check(&p, &d, &s, DEADLINE));
}

#[test]
fn dense_layer_rows_against_greedy() {
    // erg's policy shape, first layer: 67 inputs, 48 rows, 4 devices
    let p = dense(67, 48);
    let d = group(&[1.0; 4], 1 << 30);
    let structured = evaluate(&p, &d, &rows(67, 48, 4, 0)).bytes;
    let g = greedy(&p, &d, GreedyOptions::default());
    let general = evaluate(&p, &d, &g).bytes;
    println!("dense 67x48 on 4 devices: rows {structured} bytes per step, greedy {general}");
    assert!(check(&p, &d, &g, DEADLINE).is_empty());
    // every device needs every input once in either case, so neither can do better than 3 copies of the inputs
    assert!(structured >= 3 * 67 * 8 && general >= 3 * 67 * 8);
}
