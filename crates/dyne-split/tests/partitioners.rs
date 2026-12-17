//! Partitioners on Dyne's cases (issue #332, step 2): structure-aware against general.

use dyne_split::build::{chain, dense, grid, mlp, rectangles, rows, runs, Stencil};
use dyne_split::partition::{best_grid_split, best_rectangles, greedy, multilevel, weighted_runs, GreedyOptions, GridShape, MultilevelOptions};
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

/// The cost model chooses the grid split (issue #357): the shortest step among the structured shapes, the same
/// choice every time, and the choices the comparison table shows (docs/research/2026-12-14-partitioner-comparison.md,
/// with its device figures: 10^7 operations per second, links of 10^6 bytes per second and 1 ms latency).
#[test]
fn the_cost_model_chooses_the_grid_split() {
    let speeds = |s: &[f64]| s.iter().map(|x| x * 1e7).collect::<Vec<_>>();
    // 41 x 41 on 9 equal devices: strips (fewer neighbours) beat rectangles 3x3 (fewer bytes)
    let p = grid([41, 41], Stencil::Axis, POINT);
    let d = group(&speeds(&[1.0; 9]), 1 << 30);
    let (s, shape) = best_grid_split(&p, [41, 41], &d, 3).unwrap();
    // with equal devices strips are also rectangles with one block along an axis; [1, 9] (rows) comes first
    assert_eq!(shape, GridShape::Rectangles([1, 9]));
    let rect = evaluate(&p, &d, &rectangles([41, 41], [3, 3]));
    let chosen = evaluate(&p, &d, &s);
    assert!(chosen.step_s < rect.step_s && chosen.bytes > rect.bytes, "the latency of more neighbours outweighs the bytes");
    // the choice is the fastest of every candidate, and the same on a second call
    for parts in [[1, 9], [9, 1], [3, 3]] {
        assert!(chosen.step_s <= evaluate(&p, &d, &rectangles([41, 41], parts)).step_s, "{parts:?}");
    }
    assert_eq!(best_grid_split(&p, [41, 41], &d, 3).unwrap(), (s, shape));

    // 161 x 161 on 4 equal devices: larger messages, so rectangles 2x2 win
    let p = grid([161, 161], Stencil::Axis, POINT);
    let d = group(&speeds(&[1.0; 4]), 1 << 30);
    let (s, shape) = best_grid_split(&p, [161, 161], &d, 3).unwrap();
    assert_eq!(shape, GridShape::Rectangles([2, 2]));
    assert_eq!(s, rectangles([161, 161], [2, 2]));

    // unequal devices: only strips sized to the speeds are candidates, and they follow the speeds
    let d = group(&speeds(&[3.0, 1.0, 1.0, 2.0]), 1 << 30);
    let (s, shape) = best_grid_split(&p, [161, 161], &d, 3).unwrap();
    assert!(matches!(shape, GridShape::Strips(_)));
    let l = loads(&p, &s, 4);
    assert!(l[0] > l[3] && l[3] > l[1], "the fastest device runs the most: {l:?}");

    // nothing fits: 9 devices on a 5 x 5 grid with at least 3 points per block
    let p = grid([5, 5], Stencil::Axis, POINT);
    assert!(best_grid_split(&p, [5, 5], &group(&speeds(&[1.0; 9]), 1 << 30), 3).is_none());
}

/// issue #443: the multilevel partitioner covers every vertex, is deterministic, stays within the imbalance, and on a
/// grid cuts about as little as the structure-aware rectangles.
#[test]
fn multilevel_is_deterministic_balanced_and_cuts_little_on_a_grid() {
    let pts = [161usize, 161];
    let p = grid(pts, Stencil::Axis, POINT);
    for k in [2usize, 4, 9] {
        let d = group(&vec![1.0; k], 1 << 30);
        let s = multilevel(&p, &d, MultilevelOptions::default());
        assert_eq!(s, multilevel(&p, &d, MultilevelOptions::default()));
        assert_eq!(s.device.len(), p.len());
        assert!(s.device.iter().all(|&x| x < k));
        assert!(check(&p, &d, &s, DEADLINE).is_empty());
        let share = 161.0 * 161.0 * 10.0 / k as f64;
        for l in loads(&p, &s, k) {
            assert!(l <= share * 1.06 + 10.0 * 64.0 && l >= share * 0.8, "{k}: load {l} share {share}");
        }
        let rect = evaluate(&p, &d, &rectangles(pts, best_rectangles(pts, k, 3).unwrap())).bytes;
        let ml = evaluate(&p, &d, &s).bytes;
        let scattered = evaluate(&p, &d, &Split { device: (0..p.len()).map(|v| (7919 * v) % k).collect() }).bytes;
        println!("161x161 on {k}: rectangles {rect}, multilevel {ml}, scattered {scattered} bytes per step");
        assert!(ml <= 2 * rect && ml * 20 < scattered, "{k}: multilevel {ml} rectangles {rect} scattered {scattered}");
    }
}

#[test]
fn multilevel_follows_speeds_memory_and_raw_data() {
    // speeds: a chain on a 3:1 pair is cut once, at about three quarters
    let p = chain(400, POINT);
    let d = group(&[3.0, 1.0], 1 << 30);
    let s = multilevel(&p, &d, MultilevelOptions::default());
    let l = loads(&p, &s, 2);
    assert!((l[0] / (l[0] + l[1]) - 0.75).abs() < 0.05, "{l:?}");
    assert_eq!(evaluate(&p, &d, &s).bytes, 16);
    // memory: the fast device can hold only half
    let p = chain(100, POINT);
    let mut d = group(&[10.0, 1.0], 1 << 30);
    d.devices[0].memory = 800;
    let s = multilevel(&p, &d, MultilevelOptions::default());
    assert!(check(&p, &d, &s, DEADLINE).is_empty(), "{:?}", check(&p, &d, &s, DEADLINE));
    // raw data stays in its owner's domain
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
    let s = multilevel(&p, &d, MultilevelOptions::default());
    assert!(check(&p, &d, &s, DEADLINE).is_empty(), "{:?}", check(&p, &d, &s, DEADLINE));
}

/// The most devices one device exchanges with.
fn most_neighbours(p: &Problem, s: &Split, nd: usize) -> usize {
    let mut nb = vec![vec![false; nd]; nd];
    for (to, ins) in p.inputs.iter().enumerate() {
        for &from in ins {
            let (a, b) = (s.device[from], s.device[to]);
            if a != b {
                nb[a][b] = true;
                nb[b][a] = true;
            }
        }
    }
    nb.iter().map(|r| r.iter().filter(|&&x| x).count()).max().unwrap_or(0)
}

/// issue #445: with a neighbour limit of 4 (node-esp32's), multilevel's splits of the compare cases stay within it.
#[test]
fn multilevel_respects_the_neighbour_limit() {
    let opt = MultilevelOptions { max_neighbours: Some(4), ..MultilevelOptions::default() };
    for n in [41usize, 161] {
        let p = grid([n, n], Stencil::Axis, POINT);
        for speeds in [vec![1.0; 6], vec![1.0; 9], vec![3.0, 1.0, 1.0, 2.0]] {
            let d = group(&speeds, 1 << 30);
            let free = multilevel(&p, &d, MultilevelOptions::default());
            let s = multilevel(&p, &d, opt);
            println!("{n}x{n} on {speeds:?}: neighbours {} without the limit, {} with", most_neighbours(&p, &free, speeds.len()), most_neighbours(&p, &s, speeds.len()));
            assert!(most_neighbours(&p, &s, speeds.len()) <= 4, "{n} {speeds:?}");
            assert!(check(&p, &d, &s, DEADLINE).is_empty());
        }
    }
}

/// issue #449: greedy with a neighbour limit of 4 stays within it on 2D and 3D grids; on dense networks, where the
/// limit may be out of reach, it never makes the split worse.
#[test]
fn greedy_respects_the_neighbour_limit() {
    let opt = GreedyOptions { max_neighbours: Some(4), ..GreedyOptions::default() };
    let cases: Vec<(Problem, &str)> = vec![
        (grid([41usize, 41], Stencil::Axis, POINT), "41x41"),
        (grid([161usize, 161], Stencil::Axis, POINT), "161x161"),
        (grid([24usize, 20, 16], Stencil::Axis, POINT), "24x20x16"),
        (grid([41usize, 41], Stencil::Box, POINT), "41x41, 9-point"),
        (mlp(&[67, 48, 48, 8]), "network 67-48-48-8"),
        (mlp(&[32, 32, 32, 32, 32, 32]), "network 32x6"),
    ];
    for (p, name) in &cases {
        for speeds in [vec![1.0; 6], vec![1.0; 9], vec![3.0, 1.0, 1.0, 2.0]] {
            let d = group(&speeds, 1 << 30);
            let free = greedy(p, &d, GreedyOptions::default());
            let s = greedy(p, &d, opt);
            println!("{name} on {} devices: neighbours {} without the limit, {} with", speeds.len(), most_neighbours(p, &free, speeds.len()), most_neighbours(p, &s, speeds.len()));
            let (k_free, k) = (most_neighbours(p, &free, speeds.len()), most_neighbours(p, &s, speeds.len()));
            if name.starts_with("network") {
                // dense layers: every device holding rows of a layer needs the whole layer before it, so with 6 or
                // more devices the limit may not be reachable at all; the limit must never make it worse, and
                // board_configs refuses what is left with a readable reason
                assert!(k <= k_free.max(4), "{name} {speeds:?}: {k} with, {k_free} without");
            } else {
                assert!(k <= 4, "{name} {speeds:?}");
            }
            assert!(check(p, &d, &s, DEADLINE).is_empty());
            assert_eq!(s, greedy(p, &d, opt));
        }
    }
}
