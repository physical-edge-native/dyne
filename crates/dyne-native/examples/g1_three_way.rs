//! G1's three-way comparison at the coarse size, in simulation (issue #487; design record
//! `docs/design/2026-12-18-g1-room-airflow.md`, section 5; placement from #486).
//!
//! The room of `dyne_native::flow3d` at 32 × 24 × 12 cells (6.72 × 4.80 × 2.40 m, cells of about
//! 0.2 m), with its partition wall, doorway, two boxes, ceiling vent and opening, for 60 steps.
//! 16 devices stand at recorded positions: 10 in the larger room, 6 in the smaller. Splits:
//!
//! - **A, walls and places**: each cell goes to the nearest device in its room (`dyne_split::placement`),
//!   so the cuts fall on the partition wall, where nothing is exchanged.
//! - **A', places only**: the nearest device, ignoring the wall (to see what following the wall adds).
//!   With these positions the boundary between the nearest devices already lies inside the wall, so
//!   A' equals A here; a placement with devices nearer the wall on one side would differ.
//! - **B, general**: `dyne_split::partition::multilevel` on the plain grid graph, which sees neither the
//!   walls nor the places; part `i` runs on device `i`.
//! - **C, all central**: one PC computes every cell; each device sends one reading (8 bytes) and
//!   receives the velocity at its place (24 bytes) each step, through the access point.
//!
//! A, A' and B run as devices exchanging messages (`dyne_native::flow3d_parts`) and are checked bit for
//! bit against the single run; C is the single run. Radio hops use a placeholder reach of 3 m between
//! devices (no attenuation by walls) until #247 measures the radio; C's messages take one radio hop
//! each way through the access point. The verdicts on G1-H1 to G1-H4 are printed as the record states
//! them; H4 is about milliseconds on hardware and is not judged here.

use dyne_native::flow3d::{regions, run, Flow3dProblem, Q};
use dyne_native::flow3d_parts::{run_parts, PartsReport};
use dyne_split::partition::{multilevel, MultilevelOptions};
use dyne_split::placement::{radio_cost, Placement};
use dyne_split::{Device, Devices, Problem, Vertex};

const N: [usize; 3] = [32, 24, 12];
const H: [f64; 3] = [6.72 / 32.0, 4.80 / 24.0, 2.40 / 12.0];
const STEPS: u64 = 60;
const REACH_M: f64 = 3.0;

fn centre(c: usize) -> [f64; 3] {
    let p = [c % N[0], (c / N[0]) % N[1], c / (N[0] * N[1])];
    [(p[0] as f64 + 0.5) * H[0], (p[1] as f64 + 0.5) * H[1], (p[2] as f64 + 0.5) * H[2]]
}

struct Row {
    name: &'static str,
    bytes: u64,
    byte_hops: u64,
    max_hops: u32,
    largest_memory: u64,
    most_neighbours: usize,
    bit_exact: bool,
}

fn row(name: &'static str, rep: &PartsReport, placement: &Placement, bit_exact: bool) -> Row {
    let cost = radio_cost(placement, &rep.traffic);
    assert_eq!(cost.unreachable_bytes, 0, "every pair that exchanges is connected");
    Row {
        name,
        bytes: cost.bytes,
        byte_hops: cost.byte_hops,
        max_hops: cost.max_hops,
        largest_memory: *rep.memory.iter().max().unwrap_or(&0),
        most_neighbours: *rep.neighbours.iter().max().unwrap_or(&0),
        bit_exact,
    }
}

fn main() {
    let problem = Flow3dProblem::room(N, 0.8, 0.04);
    let cells = problem.len();
    let wall_x = ((N[0] as f64) * 0.6).round() as usize;
    let zone = |c: usize| u32::from(c % N[0] > wall_x);

    // 16 devices at 1.2 m height: 5 × 2 in the larger room, 3 × 2 in the smaller.
    let mut positions = Vec::new();
    let mut zones = Vec::new();
    for y in [1.2, 3.6] {
        for x in [0.4, 1.2, 2.0, 2.8, 3.6] {
            positions.push([x, y, 1.2]);
            zones.push(0);
        }
    }
    for y in [1.2, 3.6] {
        for x in [4.62, 5.46, 6.30] {
            positions.push([x, y, 1.2]);
            zones.push(1);
        }
    }
    let placement = Placement { positions, zones, reach_m: REACH_M };
    let nd = placement.len();

    let single = run(&problem, &regions(N, [1, 1, 1]), STEPS, &|_| vec![0]);
    let same = |f: &[f64]| f.iter().zip(&single).all(|(a, b)| a.to_bits() == b.to_bits());

    let centres: Vec<[f64; 3]> = (0..cells).map(centre).collect();
    let zones_of: Vec<u32> = (0..cells).map(zone).collect();

    // A: walls and places.
    let a_owner = placement.assign(&centres, &zones_of);
    let (a_f, a_rep) = run_parts(&problem, &a_owner, nd, STEPS);
    // A': places only.
    let mut one_zone = placement.clone();
    one_zone.zones = vec![0; nd];
    let a2_owner = one_zone.assign(&centres, &vec![0; cells]);
    let (a2_f, a2_rep) = run_parts(&problem, &a2_owner, nd, STEPS);
    // B: multilevel on the plain grid graph (no walls, no places).
    let mut graph = Problem::default();
    let vertex = Vertex { ops: 1.0, memory: (2 * Q * 8) as u64, out_bytes: (Q * 8) as u64, raw_owner: None };
    for _ in 0..cells {
        graph.add(vertex);
    }
    let plain = Flow3dProblem { n: N, cells: vec![dyne_native::flow3d::Cell::Fluid; cells], tau: 0.8, inlet_velocity: [0.0; 3], periodic: [false; 3], force: [0.0; 3] };
    for c in 0..cells {
        let p = [c % N[0], (c / N[0]) % N[1], c / (N[0] * N[1])];
        let r = dyne_native::flow3d::Region { lo: p, n: [1, 1, 1] };
        graph.inputs[c] = dyne_native::flow3d::shell(&plain, &r).into_iter().map(|q| q[0] + N[0] * (q[1] + N[1] * q[2])).collect();
    }
    let device = Device { ops_per_s: 1e8, memory: 1 << 30, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    let devices = Devices { devices: vec![device; nd], links: Vec::new() };
    let b_owner = multilevel(&graph, &devices, MultilevelOptions::default()).device;
    let (b_f, b_rep) = run_parts(&problem, &b_owner, nd, STEPS);

    let rows = [
        row("A  walls and places", &a_rep, &placement, same(&a_f)),
        row("A' places only", &a2_rep, &placement, same(&a2_f)),
        row("B  general (multilevel)", &b_rep, &placement, same(&b_f)),
    ];
    // C: all central. Each device sends 8 bytes and receives 24 bytes per step, one radio hop each way.
    let c_bytes = nd as u64 * (8 + 24);
    let c_memory = (cells * 2 * Q * 8) as u64;

    println!("G1 three-way comparison, coarse size, simulation (issue #487)");
    println!(
        "room {}x{}x{} cells ({} cells, {:.2} x {:.2} x {:.2} m), {} steps, {} devices, radio reach {} m (placeholder)",
        N[0],
        N[1],
        N[2],
        cells,
        N[0] as f64 * H[0],
        N[1] as f64 * H[1],
        N[2] as f64 * H[2],
        STEPS,
        nd,
        REACH_M
    );
    println!("split                    | bytes/step | byte-hops/step | most hops | largest device memory | most neighbours | bit-exact");
    for r in &rows {
        println!(
            "{:<24} | {:>10} | {:>14} | {:>9} | {:>15} bytes | {:>15} | {}",
            r.name,
            r.bytes,
            r.byte_hops,
            r.max_hops,
            r.largest_memory,
            r.most_neighbours,
            if r.bit_exact { "yes" } else { "NO" }
        );
    }
    println!(
        "{:<24} | {:>10} | {:>14} | {:>9} | {:>15} bytes | {:>15} | yes (it is the single run)",
        "C  all central",
        c_bytes,
        c_bytes,
        "1 each way",
        c_memory,
        nd
    );
    let (a, b) = (&rows[0], &rows[2]);
    let verdict = |held: bool| if held { "held" } else { "refuted" };
    println!("G1-H1 A sends fewer bytes per step than B: {} ({} vs {})", verdict(a.bytes < b.bytes), a.bytes, b.bytes);
    let mean = |r: &Row| r.byte_hops as f64 / r.bytes.max(1) as f64;
    println!(
        "G1-H2 A's mean hops per byte are no more than B's: {} ({:.3} vs {:.3})",
        verdict(mean(a) <= mean(b)),
        mean(a),
        mean(b)
    );
    println!("G1-H3 C sends more bytes per step through the access point than A over all links: {} ({} vs {})", verdict(c_bytes > a.bytes), c_bytes, a.bytes);
    println!("G1-H4 C's delay from a reading to its use is longer than A's one-step delay: not judged in simulation (milliseconds on hardware)");
    let all = rows.iter().all(|r| r.bit_exact);
    println!("{}", if all { "all splits bit-exact: yes" } else { "all splits bit-exact: NO" });
    if !all {
        std::process::exit(1);
    }
}
