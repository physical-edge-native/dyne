//! #486's comparison on heat with walls, the small rehearsal of G1's three-way table. Hypotheses PP-H1 to PP-H4 and
//! the 25 % threshold were written on #486 before the run and agreed by the coordinator (2026-12-23).
//!
//! A room of 32 x 16 cells of 0.25 m (8 m x 4 m), r = 0.2, with an insulating wall (r = 0) at x = 3 m and a weak
//! wall (r = 0.01) at x = 5.5 m. 16 devices stand at the centres of a 4 x 4 grid; the walls make three zones. A home
//! PC in the household. Three set-ups:
//!
//! 1. **placement and physics**: each cell goes to the nearest device in its zone (`dyne_split::placement`), so the
//!    cuts fall on the walls;
//! 2. **general partitioner**: `dyne_split::partition::multilevel` with at most 4 neighbours, on the grid graph with
//!    the faces' couplings (`Problem::set_couplings` drops the insulating wall's faces); part i runs on device i;
//! 3. **all central**: each device sends one reading (8 bytes) a step to the PC, which steps the room.
//!
//! Splits 1 and 2 run every step and with per-face intervals (k = 8 requested, `min(k, floor(1/(2r)))` per cut face,
//! conservative mode), each equal to its same-schedule single run bit for bit. Bytes are 8 per value, without message
//! headers. Radio hops use the placeholder reach of 3 m; the radio energy is `e_bit` = 1e-7 J per bit sent on each hop,
//! a placeholder until #247.
//!
//! Issue #486. Written by an AI assistant (Claude Code), 2026-12-23.

use dyne_native::heat2d_k::{total, HeatK, Interval, SlowMode};
use dyne_split::partition::{multilevel, MultilevelOptions};
use dyne_split::placement::{radio_cost, Placement};
use dyne_split::{Device, Devices, Problem, Vertex};

const N: [usize; 2] = [32, 16];
const CELL: f64 = 0.25;
const STEPS: usize = 40;
const K: usize = 8;
const E_BIT: f64 = 1e-7; // J per bit, placeholder until #247
const INSULATING_X: usize = 12; // the wall between columns 11 and 12 (x = 3 m)
const WEAK_X: usize = 22; // the wall between columns 21 and 22 (x = 5.5 m)

fn room() -> HeatK {
    let mut p = HeatK::room(N, 0.2, INSULATING_X, 0.0);
    for y in 0..N[1] {
        p.rx[(WEAK_X - 1) + (N[0] - 1) * y] = 0.01;
    }
    p
}

fn zone_of(x_m: f64) -> u32 {
    if x_m < INSULATING_X as f64 * CELL {
        0
    } else if x_m < WEAK_X as f64 * CELL {
        1
    } else {
        2
    }
}

struct Split {
    name: &'static str,
    owner: Vec<usize>,
}

struct Measured {
    every_values: f64,
    slow_values: f64,
    insulating_values: f64,
    bytes: f64,
    byte_hops: f64,
    max_hops: u32,
    slow_byte_hops: f64,
    max_kr: f64,
    max_err: f64,
    drift: f64,
    moved: f64,
    neighbours: usize,
    wall_values: u64,
    exact: bool,
}

fn measure(p: &HeatK, s: &Split, placement: &Placement, nearest: &[usize]) -> Measured {
    let nd = placement.len();
    let nx = N[0];
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mode = SlowMode::Conservative;
    let every = p.run_slow_split_owned(&s.owner, nd, 0.0, Interval::PerFace(1), mode, STEPS).unwrap();
    let every_single = p.run_slow_single_owned(&s.owner, 0.0, Interval::PerFace(1), mode, STEPS).unwrap();
    let slow = p.run_slow_split_owned(&s.owner, nd, 0.2, Interval::PerFace(K), mode, STEPS).unwrap();
    let slow_single = p.run_slow_single_owned(&s.owner, 0.2, Interval::PerFace(K), mode, STEPS).unwrap();
    let plain = p.run_single(STEPS);
    let exact = bits(&every.field) == bits(&every_single)
        && bits(&every.field) == bits(&plain)
        && bits(&slow.field) == bits(&slow_single);
    // what an every-step exchange would add across the insulating wall: each side reads the other side's cell
    let mut insulating = 0usize;
    for y in 0..N[1] {
        let (a, b) = (INSULATING_X - 1 + nx * y, INSULATING_X + nx * y);
        if s.owner[a] != s.owner[b] {
            insulating += 2;
        }
    }
    // the largest k*r over slow faces
    let slow_faces = p.slow_faces_owned(&s.owner, 0.2);
    let ks = p.intervals(&slow_faces, Interval::PerFace(K)).unwrap();
    let mut max_kr = 0.0f64;
    for (f, &is) in slow_faces.iter().enumerate() {
        if is {
            let r = if f < (N[0] - 1) * N[1] { p.rx[f] } else { p.ry[f - (N[0] - 1) * N[1]] };
            max_kr = max_kr.max(ks[f] as f64 * r);
        }
    }
    let per_step = |t: &Vec<Vec<u64>>| -> Vec<Vec<u64>> { t.iter().map(|r| r.iter().map(|v| v * 8).collect()).collect() };
    let every_cost = radio_cost(placement, &per_step(&every.traffic));
    let slow_cost = radio_cost(placement, &per_step(&slow.traffic));
    assert_eq!(every_cost.unreachable_bytes + slow_cost.unreachable_bytes, 0);
    let mut links = vec![Vec::new(); nd];
    for (a, row) in every.traffic.iter().enumerate() {
        for (b, &v) in row.iter().enumerate() {
            if v > 0 && !links[b].contains(&a) {
                links[b].push(a);
            }
        }
    }
    // W: values between regions that share no face of nonzero coupling (across the insulating wall only)
    let mut coupled = vec![vec![false; nd]; nd];
    for y in 0..N[1] {
        for x in 0..nx {
            let c = x + nx * y;
            if x + 1 < nx && p.rx[x + (nx - 1) * y] != 0.0 {
                coupled[s.owner[c]][s.owner[c + 1]] = true;
                coupled[s.owner[c + 1]][s.owner[c]] = true;
            }
            if y + 1 < N[1] && p.ry[c] != 0.0 {
                coupled[s.owner[c]][s.owner[c + nx]] = true;
                coupled[s.owner[c + nx]][s.owner[c]] = true;
            }
        }
    }
    let wall_values: u64 = (0..nd)
        .flat_map(|a| (0..nd).map(move |b| (a, b)))
        .filter(|&(a, b)| a != b && !coupled[a][b])
        .map(|(a, b)| every.traffic[a][b] + slow.traffic[a][b])
        .sum();
    let max_err = slow.field.iter().zip(&plain).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let t0 = total(&p.u0);
    let drift = ((total(&slow.field) - t0) / t0).abs();
    let moved = s.owner.iter().zip(nearest).filter(|(a, b)| a != b).count() as f64 / s.owner.len() as f64;
    Measured {
        every_values: every.values_per_step,
        slow_values: slow.values_per_step,
        insulating_values: insulating as f64,
        bytes: every_cost.bytes as f64 / STEPS as f64,
        byte_hops: every_cost.byte_hops as f64 / STEPS as f64,
        max_hops: every_cost.max_hops,
        slow_byte_hops: slow_cost.byte_hops as f64 / STEPS as f64,
        max_kr,
        max_err,
        drift,
        moved,
        neighbours: links.iter().map(|l| l.len()).max().unwrap_or(0),
        wall_values,
        exact,
    }
}

fn main() {
    let p = room();
    let cells = N[0] * N[1];
    let mut positions = Vec::new();
    let mut zones = Vec::new();
    for j in 0..4 {
        for i in 0..4 {
            let pos = [1.0 + 2.0 * i as f64, 0.5 + j as f64, 1.0];
            zones.push(zone_of(pos[0]));
            positions.push(pos);
        }
    }
    let placement = Placement { positions, zones, reach_m: 3.0 };
    let nd = placement.len();
    let centres: Vec<[f64; 3]> =
        (0..cells).map(|c| [((c % N[0]) as f64 + 0.5) * CELL, ((c / N[0]) as f64 + 0.5) * CELL, 1.0]).collect();
    let cell_zones: Vec<u32> = centres.iter().map(|c| zone_of(c[0])).collect();
    let nearest = placement.assign(&centres, &cell_zones);

    // the general partitioner on the grid graph with the faces' couplings
    let mut graph = Problem::default();
    for _ in 0..cells {
        graph.add(Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None });
    }
    for c in 0..cells {
        let (x, y) = (c % N[0], c / N[0]);
        let mut v = Vec::new();
        if x > 0 {
            v.push(c - 1);
        }
        if x + 1 < N[0] {
            v.push(c + 1);
        }
        if y > 0 {
            v.push(c - N[0]);
        }
        if y + 1 < N[1] {
            v.push(c + N[0]);
        }
        graph.inputs[c] = v;
    }
    let coupling = |to: usize, from: usize| {
        let (a, b) = (to.min(from), to.max(from));
        if b == a + 1 { p.rx[(a % N[0]) + (N[0] - 1) * (a / N[0])] } else { p.ry[a] }
    };
    let dropped = graph.set_couplings(coupling);
    let device = Device { ops_per_s: 1e8, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let devices = Devices { devices: vec![device; nd], links: Vec::new() };
    let general = multilevel(&graph, &devices, MultilevelOptions { max_neighbours: Some(4), ..MultilevelOptions::default() }).device;

    let splits = [Split { name: "1 placement and physics", owner: nearest.clone() }, Split { name: "2 general (multilevel)", owner: general }];
    let m: Vec<Measured> = splits.iter().map(|s| measure(&p, s, &placement, &nearest)).collect();

    println!("#486 comparison on heat with walls (rehearsal of G1's three-way table); radio figures are placeholders");
    println!(
        "room {}x{} cells of {} m, r = 0.2, insulating wall at x = 3 m, weak wall (r = 0.01) at x = 5.5 m, {} steps; {} devices, reach 3 m; the grid graph drops {} inputs across the insulating wall",
        N[0], N[1], CELL, STEPS, nd, dropped
    );
    for (s, r) in splits.iter().zip(&m) {
        println!("{}:", s.name);
        println!(
            "  every step: {:.1} values, {:.1} B, {:.1} byte-hops per step, at most {} hop(s), at most {} neighbours; radio energy {:.3e} J per step",
            r.every_values,
            r.bytes,
            r.byte_hops,
            r.max_hops,
            r.neighbours,
            E_BIT * 8.0 * r.byte_hops
        );
        println!(
            "  per-face intervals (k = {K}): {:.2} values, {:.1} byte-hops per step; largest k*r {:.2}; largest error against every step {:.3e}; total heat drift {:.3e}",
            r.slow_values, r.slow_byte_hops, r.max_kr, r.max_err, r.drift
        );
        println!(
            "  saving of the per-face intervals: {:.1} % over all faces (counting the insulating wall's {} values), {:.1} % without the insulating wall's faces",
            100.0 * (1.0 - r.slow_values / (r.every_values + r.insulating_values)),
            r.insulating_values,
            100.0 * (1.0 - r.slow_values / r.every_values)
        );
        println!(
            "  regions moved from their place (M): {:.3}; bytes across the insulating wall (W): {}; bit-exact: {}",
            r.moved,
            8 * r.wall_values,
            if r.exact { "yes" } else { "no" }
        );
    }
    let central_bytes = (nd * 8) as f64;
    println!(
        "3 all central: {:.1} B and {:.1} byte-hops per step (one reading per device, one hop to the PC); radio energy {:.3e} J per step; the PC steps {} cells; bit-exact: yes (the single run)",
        central_bytes,
        central_bytes,
        E_BIT * 8.0 * central_bytes,
        cells
    );
    let (a, b) = (&m[0], &m[1]);
    let v = |held: bool| if held { "held" } else { "refuted" };
    println!(
        "PP-H1 set-up 1 sends 0 bytes across the insulating wall: {} ({} B; set-up 2 {} B)",
        v(a.wall_values == 0),
        8 * a.wall_values,
        8 * b.wall_values
    );
    println!(
        "PP-H2 set-up 1 needs at most 1 hop and its byte-hops are at most set-up 2's: {} ({} hop(s), {:.1} vs {:.1})",
        v(a.max_hops <= 1 && a.byte_hops <= b.byte_hops),
        a.max_hops,
        a.byte_hops,
        b.byte_hops
    );
    let saving = 1.0 - a.slow_values / (a.every_values + a.insulating_values);
    println!(
        "PP-H3 set-up 1's per-face intervals save at least 25 % of the values over all faces: {} ({:.1} %; set-up 2 saves {:.1} %)",
        v(saving >= 0.25),
        100.0 * saving,
        100.0 * (1.0 - b.slow_values / (b.every_values + b.insulating_values))
    );
    println!("PP-H4 no slow face of either split exceeds its allowed delay (k*r <= 1/2): {}", v(a.max_kr <= 0.5 && b.max_kr <= 0.5));
    let all = m.iter().all(|r| r.exact);
    println!("all runs equal their same-schedule single runs bit for bit: {}", if all { "yes" } else { "NO" });
    if !all {
        std::process::exit(1);
    }
}
