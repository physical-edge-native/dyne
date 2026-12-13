//! Dyne's existing splits as instances of the common form (issue #332, step 1).

use dyne_native::decomp::Decomposition;
use dyne_split::build::{chain, dense, grid, rectangles, rows, Stencil};
use dyne_split::{check, evaluate, Device, Devices, Link, Problem, Split, Vertex, Violation};

const POINT: Vertex = Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None };

/// `n` identical devices, all linked to each other.
fn group(n: usize, ops_per_s: f64, memory: u64) -> Devices {
    let mut d = Devices::default();
    for _ in 0..n {
        d.devices.push(Device {
            ops_per_s,
            memory,
            joules_per_op: 1e-9,
            power_w: None,
            domain: 0,
            central: false,
        });
    }
    for a in 0..n {
        for b in a + 1..n {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

fn bytes_between(r: &dyne_split::Report, from: usize, to: usize) -> u64 {
    r.traffic.iter().find(|t| t.from == from && t.to == to).map(|t| t.bytes).unwrap_or(0)
}

/// The rectangles of `rectangles` are dyne-native's blocks, and the traffic of the 5-point (7-point) stencil is
/// exactly one value per border point each way across every interface, and nothing elsewhere.
fn same_as_native<const D: usize>(points: [usize; D], parts: [usize; D]) {
    let dec = Decomposition::new(points, parts, 1).unwrap();
    let p = grid(points, Stencil::Axis, POINT);
    let s = rectangles(points, parts);
    // every block's points are on the block's device
    for b in &dec.blocks {
        let mut owned = 0;
        for (k, &d) in s.device.iter().enumerate() {
            if d == b.index {
                owned += 1;
                let mut c = [0usize; D];
                let mut kk = k;
                for a in 0..D {
                    c[a] = kk % points[a];
                    kk /= points[a];
                }
                for a in 0..D {
                    assert!(c[a] >= b.origin[a] && c[a] < b.origin[a] + b.size[a]);
                }
            }
        }
        assert_eq!(owned, b.len());
    }
    let r = evaluate(&p, &group(dec.blocks.len(), 1e6, 1 << 30), &s);
    let mut expected = 0;
    for b in &dec.blocks {
        for (face, f) in b.faces.iter().enumerate() {
            if let Some(i) = f {
                let axis = face / 2;
                let face_points: usize = (0..D).filter(|&a| a != axis).map(|a| b.size[a]).product();
                assert_eq!(bytes_between(&r, i.neighbour, b.index), 8 * face_points as u64, "{points:?} {parts:?}");
                expected += 8 * face_points as u64;
            }
        }
    }
    assert_eq!(r.bytes, expected, "no traffic outside the interfaces");
}

#[test]
fn rectangles_give_dyne_natives_halo_traffic() {
    same_as_native([41, 41], [1, 1]);
    same_as_native([41, 41], [2, 2]);
    same_as_native([41, 41], [3, 5]);
    same_as_native([41, 41], [8, 8]);
    same_as_native([40, 33], [3, 2]);
    same_as_native([25, 23, 21], [3, 2, 1]);
    same_as_native([25, 23, 21], [4, 4, 2]);
}

#[test]
fn box_stencil_also_reaches_the_diagonal_neighbours() {
    let (points, parts) = ([41usize, 41], [3usize, 3]);
    let dec = Decomposition::new(points, parts, 1).unwrap();
    let r = evaluate(&grid(points, Stencil::Box, POINT), &group(9, 1e6, 1 << 30), &rectangles(points, parts));
    for b in &dec.blocks {
        let mut want: Vec<usize> = b.faces.iter().flatten().map(|i| i.neighbour).collect();
        want.extend(b.diagonals.iter().map(|g| g.neighbour));
        want.sort_unstable();
        let mut got: Vec<usize> = r.traffic.iter().filter(|t| t.to == b.index).map(|t| t.from).collect();
        got.sort_unstable();
        assert_eq!(got, want, "block {}", b.index);
        for g in &b.diagonals {
            assert_eq!(bytes_between(&r, g.neighbour, b.index), 8, "one corner point");
        }
    }
}

#[test]
fn chain_in_intervals_sends_one_value_each_way_per_cut() {
    let p = chain(65, POINT);
    let s = rectangles([65], [16]);
    let r = evaluate(&p, &group(16, 1e6, 1 << 20), &s);
    assert_eq!(r.traffic.len(), 2 * 15);
    assert!(r.traffic.iter().all(|t| t.bytes == 8 && t.from.abs_diff(t.to) == 1));
    // 65 points over 16 devices: the first device has 5 points, the others 4
    assert_eq!(r.devices[0].ops, 50.0);
    assert_eq!(r.devices[15].ops, 40.0);
}

#[test]
fn dense_rows_send_the_inputs_once_per_device() {
    // erg's policy shape: 67 inputs, 48 rows
    let p = dense(67, 48);
    let s = rows(67, 48, 4, 0);
    let r = evaluate(&p, &group(4, 1e6, 1 << 20), &s);
    for d in 1..4 {
        assert_eq!(bytes_between(&r, 0, d), 67 * 8, "each input once, however many rows use it");
    }
    assert_eq!(r.bytes, 3 * 67 * 8);
    assert_eq!(r.devices[1].ops, 12.0 * 2.0 * 67.0);
    assert_eq!(r.devices[1].memory, 12 * 8 * 68);
}

#[test]
fn cost_model_numbers() {
    // two devices, 2 points each of a 4-point chain; device 1 slower, link lossy
    let p = chain(4, POINT);
    let mut d = group(2, 1000.0, 1 << 20);
    d.devices[1].ops_per_s = 500.0;
    d.links[0].loss = 0.5;
    let r = evaluate(&p, &d, &rectangles([4], [2]));
    // compute 20 ops: 0.02 s and 0.04 s; receive 8 bytes: (1e-3 + 8e-6) / 0.5
    let recv = (1e-3 + 8e-6) / 0.5;
    assert_eq!(r.devices[0].compute_s, 0.02);
    assert_eq!(r.devices[1].compute_s, 0.04);
    assert_eq!(r.devices[1].receive_s, recv);
    assert_eq!(r.step_s, 0.04 + recv);
    assert_eq!(r.bytes, 16);
    // energy: 20 ops * 1e-9 + 64 bits * 1e-7 * 2 (resends), per device
    let e = 20.0 * 1e-9 + 64.0 * 1e-7 * 2.0;
    assert!((r.devices[0].joules - e).abs() < 1e-18);
}

#[test]
fn constraints_are_reported() {
    let p = chain(8, POINT);
    let s = rectangles([8], [2]);
    // memory: 4 points * 16 bytes = 64 > 63
    let v = check(&p, &group(2, 1e6, 63), &s, 1.0);
    assert!(v.contains(&Violation::Memory { device: 0, need: 64, have: 63 }));
    // deadline
    let v = check(&p, &group(2, 1e6, 1 << 20), &s, 1e-6);
    assert!(matches!(v.as_slice(), [Violation::Deadline { .. }]));
    // no link
    let mut d = group(2, 1e6, 1 << 20);
    d.links.clear();
    assert_eq!(check(&p, &d, &s, 1.0), vec![Violation::NoLink { a: 0, b: 1 }]);
    // power: 1e-9 J/op is far below; a 1 nW budget is not
    let mut d = group(2, 1e6, 1 << 20);
    d.devices[1].power_w = Some(1e-9);
    assert!(matches!(check(&p, &d, &s, 1.0).as_slice(), [Violation::Power { device: 1, .. }]));
    // malformed
    assert_eq!(check(&p, &group(2, 1e6, 1 << 20), &Split { device: vec![0; 3] }, 1.0), vec![Violation::Malformed]);
    // a good split
    assert!(check(&p, &group(2, 1e6, 1 << 20), &s, 1.0).is_empty());
}

#[test]
fn raw_data_stays_with_its_owner() {
    // a sensor vertex (raw, owner 1) feeding a model vertex; devices: 0 in domain 1, 1 central in domain 0
    let mut p = Problem::default();
    let sensor = p.add(Vertex { ops: 1.0, memory: 8, out_bytes: 8, raw_owner: Some(1) });
    let model = p.add(Vertex { ops: 100.0, memory: 8, out_bytes: 8, raw_owner: None });
    p.need(model, sensor);
    let mut d = group(2, 1e6, 1 << 20);
    d.devices[0].domain = 1;
    d.devices[1].central = true;
    // the model on the central computer would receive raw data
    let v = check(&p, &d, &Split { device: vec![0, 1] }, 1.0);
    assert_eq!(v, vec![Violation::RawSent { vertex: 0, owner: 1, device: 1 }]);
    // the sensor itself on the central computer
    let v = check(&p, &d, &Split { device: vec![1, 1] }, 1.0);
    assert_eq!(v, vec![Violation::RawPlacement { vertex: 0, owner: 1, device: 1 }]);
    // both with the owner
    assert!(check(&p, &d, &Split { device: vec![0, 0] }, 1.0).is_empty());
}
