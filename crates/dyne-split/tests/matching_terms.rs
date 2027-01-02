//! Every term of the step time and every tie rule decides some split (issue #613).
//!
//! The best split of each example is found here by trying every assignment, with the step time computed from the
//! formula the library documents, in whole attoseconds and with no code of the library:
//!
//! ```text
//! T = max over devices [ compute / flops + sum over its interfaces (bytes * 8 / bandwidth) + largest latency ]
//! ```
//!
//! then the smaller sum of strength times bytes over the cut edges, then fewer bytes, then the better balance, then
//! the lower device at the first unit that differs. Every example is made for one term: when that term is left out,
//! the best split is another one. The units are numbered without regard to the structure, so that equal blocks in the
//! order of the numbers are never the answer.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::matching::*;

const AS: u128 = 1_000_000_000_000_000_000;
/// Operations per second of every device here, and of a unit per step: one unit takes 10 ms.
const FLOPS: u64 = 1_000_000;
const OPS: u64 = 10_000;

/// A model: undirected links between places, each `(place, place, bytes each way, strength)`. The unit at place `p`
/// has the number `number[p]`.
struct Model {
    number: Vec<usize>,
    links: Vec<(usize, usize, u64, (u128, u128))>,
    /// Places that have to be on a given device.
    fixed: Vec<(usize, usize)>,
}

impl Model {
    /// Place `p` gets the number `p * step + 1`, or `shift` more; `step` and the number of places have no common
    /// divisor.
    fn new(places: usize, step: usize, shift: usize, links: Vec<(usize, usize, u64, (u128, u128))>) -> Model {
        let number: Vec<usize> = (0..places).map(|p| (p * step + 1 + shift) % places).collect();
        let mut sorted = number.clone();
        sorted.sort_unstable();
        assert!(sorted.iter().copied().eq(0..places));
        Model { number, links, fixed: Vec::new() }
    }

    fn demand(&self) -> Demand {
        let unit = DemandUnit { field: 0, compute: OPS, memory: 16, rate_hz: ratio(10, 1), pin: None, group: None, sensor: None, zone: None, pos: None };
        let mut units = vec![unit; self.number.len()];
        for &(place, device) in &self.fixed {
            units[self.number[place]].pin = Some(format!("m{device}"));
        }
        let mut edges: Vec<DemandEdge> = Vec::new();
        for &(a, b, bytes, strength) in &self.links {
            for (src, dst) in [(a, b), (b, a)] {
                edges.push(DemandEdge {
                    src: self.number[src],
                    dst: self.number[dst],
                    kind: Kind::Info,
                    bytes,
                    strength: ratio(strength.0, strength.1),
                    base: None,
                    factor: None,
                    raw: false,
                    timescale_s: dyne_split::coupling::Timescale::Inf,
                    span: 1,
                });
            }
        }
        edges.sort();
        let field = DemandField { id: 0, name: "state".to_string(), reach: Reach::Finite { hops: 1 }, iterative: false, conserved: None, flux_form: false };
        Demand { shared: vec![], sends: vec![], deliveries: vec![], held: vec![], received_in_units: false, values_in_device_format: false, units, edges: edges.into(), fields: vec![field] }
    }
}

/// Wired networks: `(bits per second, latency in nanoseconds, devices)`.
type Nets = Vec<(u64, u64, Vec<usize>)>;

fn supply(devices: usize, nets: &Nets) -> Supply {
    let device = |i: usize| SupplyDevice {
        id: format!("m{i}"),
        flops: FLOPS,
        memory_bytes: 1 << 20,
        cloud: false,
        sensors: vec![],
        class: dyne_split::device_map::DeviceClass::Cpu,
        numeric: dyne_split::device_map::Numeric::F64,
        zone: None,
        pos: None,
        alive: true,
        parts: true,
    };
    let networks = nets.iter().enumerate().map(|(i, n)| SupplyNetwork { id: format!("n{i}"), wireless: false, capacity_bps: n.0, latency_ns: n.1, energy_j_per_bit: ratio(1, 1_000_000_000) });
    let members: Vec<Vec<usize>> = nets.iter().map(|n| n.2.clone()).collect();
    Supply::from_networks((0..devices).map(device).collect(), networks.collect(), &members)
}

/// What the objective counts; leaving one out is the mistake an example is made to show.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Without {
    Nothing,
    Transfer,
    Latency,
    /// Every network of a relayed path after the first is free.
    Relay,
    Strength,
    Bytes,
}

/// What splits are compared by; the smallest is the best.
type Key = (u128, u128, u128, u128, Vec<usize>);

/// The networks on the way between two devices that share one, or through one device in between.
fn way(nets: &Nets, a: usize, b: usize) -> Vec<usize> {
    let joins = |x: usize, y: usize| nets.iter().position(|n| n.2.contains(&x) && n.2.contains(&y));
    if let Some(n) = joins(a, b) {
        return vec![n];
    }
    let devices = nets.iter().flat_map(|n| n.2.iter().copied()).max().unwrap() + 1;
    (0..devices).filter(|&m| m != a && m != b).find_map(|m| Some(vec![joins(a, m)?, joins(m, b)?])).expect("joined directly or through one device")
}

/// The objective of an assignment (`device[place]`), or `None` if it is outside the balance tolerance.
fn objective(m: &Model, nets: &Nets, devices: usize, device: &[usize], tolerance: (u64, u64), without: Without) -> Option<Key> {
    let places = device.len();
    let mut units = vec![0u128; devices];
    device.iter().for_each(|&d| units[d] += 1);
    // |units - places / devices| <= tolerance * places / devices, in whole numbers
    let off = |u: u128| (u * devices as u128).abs_diff(places as u128);
    if units.iter().any(|&u| u == 0 || off(u) * tolerance.1 as u128 > tolerance.0 as u128 * places as u128) {
        return None;
    }
    // what each place sends to each other device: its largest link there, once
    let mut sent = vec![vec![0u128; devices]; devices];
    let mut largest = vec![vec![0u128; devices]; places];
    // strength times bytes in units of 1 / 1000
    let mut strength = 0u128;
    for &(a, b, bytes, s) in &m.links {
        if device[a] != device[b] {
            largest[a][device[b]] = largest[a][device[b]].max(bytes as u128);
            largest[b][device[a]] = largest[b][device[a]].max(bytes as u128);
            assert_eq!(1000 % s.1, 0);
            strength += 2 * bytes as u128 * s.0 * (1000 / s.1);
        }
    }
    for (p, to) in largest.iter().enumerate() {
        for (d, bytes) in to.iter().enumerate() {
            sent[device[p]][d] += bytes;
        }
    }
    let mut t = 0u128;
    for d in 0..devices {
        let (mut transfer, mut latency) = (0u128, 0u128);
        for e in (0..devices).filter(|&e| e != d) {
            let bytes = sent[d][e] + sent[e][d];
            if bytes == 0 {
                continue;
            }
            let way = way(nets, d, e);
            let counted = if without == Without::Relay { &way[..1] } else { &way[..] };
            for &n in counted {
                assert_eq!(bytes * 8 * AS % nets[n].0 as u128, 0, "the example's numbers are whole attoseconds");
                transfer += bytes * 8 * AS / nets[n].0 as u128;
            }
            latency = latency.max(counted.iter().map(|&n| nets[n].1 as u128 * (AS / 1_000_000_000)).sum());
        }
        let compute = units[d] * OPS as u128 * AS / FLOPS as u128;
        t = t.max(compute + if without == Without::Transfer { 0 } else { transfer } + if without == Without::Latency { 0 } else { latency });
    }
    let bytes: u128 = sent.iter().flatten().sum();
    let mut by_number = vec![0; places];
    (0..places).for_each(|p| by_number[m.number[p]] = device[p]);
    let worst = units.iter().map(|&u| off(u)).max().unwrap();
    Some((t, if without == Without::Strength { 0 } else { strength }, if without == Without::Bytes { 0 } else { bytes }, worst, by_number))
}

/// The best assignment by trying all of them, as `device[unit]`, and its step time in attoseconds.
fn best(m: &Model, nets: &Nets, devices: usize, tolerance: (u64, u64), without: Without) -> (Vec<usize>, u128) {
    let places = m.number.len();
    let mut device = vec![0usize; places];
    let mut found: Option<Key> = None;
    loop {
        if m.fixed.iter().all(|&(p, d)| device[p] == d) {
            if let Some(k) = objective(m, nets, devices, &device, tolerance, without) {
                if found.as_ref().is_none_or(|f| k < *f) {
                    found = Some(k);
                }
            }
        }
        let Some(p) = (0..places).find(|&p| device[p] + 1 < devices) else { break };
        device[..p].fill(0);
        device[p] += 1;
    }
    let f = found.expect("a split within the tolerance");
    (f.4, f.0)
}

/// The library's split is the best one, and without any of the `needed` terms another one would be.
fn decided_by(m: &Model, nets: &Nets, devices: usize, tolerance: (u64, u64), needed: &[Without]) -> Vec<usize> {
    let (expected, t) = best(m, nets, devices, tolerance, Without::Nothing);
    for &term in needed {
        assert_ne!(best(m, nets, devices, tolerance, term).0, expected, "the example does not need the term: {term:?}");
    }
    // enough for the library to try every assignment too: its answer is then exact, up to the last tie rule
    let settings = Settings { balance_tolerance: tolerance, exhaustive_limit: 1_000_000, ..Settings::default() };
    let got = match_split(&m.demand(), &supply(devices, nets), &settings).unwrap();
    assert_eq!(got.objective.t_as, t, "the step time ({needed:?})");
    assert_eq!(got.device, expected, "the split ({needed:?})");
    // by place, for the caller
    m.number.iter().map(|&u| expected[u]).collect()
}

/// A ring of `n` places; `link(i)` gives the bytes and the strength of the link from place `i` to the next.
fn ring(n: usize, step: usize, link: impl Fn(usize) -> (u64, (u128, u128))) -> Model {
    Model::new(n, step, 0, (0..n).map(|i| (i, (i + 1) % n, link(i).0, link(i).1)).collect())
}

fn chain(n: usize, step: usize, shift: usize, bytes: impl Fn(usize) -> u64) -> Model {
    Model::new(n, step, shift, (0..n - 1).map(|i| (i, i + 1, bytes(i), (1, 4))).collect())
}

#[test]
fn the_transfer_time_decides_against_the_weaker_links() {
    // a ring is halved at two opposite links: 2 and 7 are strong and carry little, the others weak and carry much
    let m = ring(10, 3, |i| if i % 5 == 2 { (50, (1, 1)) } else { (2000, (1, 100)) });
    let split = decided_by(&m, &vec![(1_000_000, 500_000, vec![0, 1])], 2, (1, 10), &[Without::Transfer]);
    assert!(split[2] != split[3] && split[7] != split[8], "{split:?}");
}

#[test]
fn equal_times_are_decided_by_the_weaker_links_then_by_fewer_bytes() {
    // the same bytes everywhere: the cut goes through the weak pair
    let m = ring(10, 3, |i| (100, if i % 5 == 1 { (1, 100) } else { (1, 2) }));
    let split = decided_by(&m, &vec![(1_000_000, 500_000, vec![0, 1])], 2, (1, 10), &[Without::Strength]);
    assert!(split[1] != split[2] && split[6] != split[7], "{split:?}");

    // device 0 has four units of its own and the longest step, whatever the other two do. The ring on 1 and 2 has the
    // same strength times bytes at every link, and the fewest bytes at links 0 and 3
    let mut links: Vec<(usize, usize, u64, (u128, u128))> = (0..6).map(|i| (i, (i + 1) % 6, if i % 3 == 0 { 100 } else { 200 }, if i % 3 == 0 { (1, 50) } else { (1, 100) })).collect();
    links.extend((6..9).map(|i| (i, i + 1, 100, (1, 4))));
    let mut m = Model::new(10, 3, 0, links);
    m.fixed = (6..10).map(|p| (p, 0)).collect();
    let split = decided_by(&m, &vec![(1_000_000, 500_000, vec![0, 1, 2])], 3, (1, 2), &[Without::Bytes]);
    assert!(split[0] != split[1] && split[3] != split[4], "{split:?}");
}

#[test]
fn the_middle_of_a_chain_goes_to_the_device_with_two_good_networks() {
    // unit 0 is in the middle, which the last tie rule alone would put on device 0
    let m = chain(12, 5, 10, |_| 100);
    let good = (10_000_000, 500_000);
    // every two devices have a network of their own; the one between 0 and 1 is slow to answer, or thin
    for (bad, term) in [((10_000_000, 40_000_000), Without::Latency), ((40_000, 500_000), Without::Transfer)] {
        let nets = vec![(bad.0, bad.1, vec![0, 1]), (good.0, good.1, vec![1, 2]), (good.0, good.1, vec![0, 2])];
        let split = decided_by(&m, &nets, 3, (1, 10), &[term]);
        assert_eq!(split[4..8], [2, 2, 2, 2], "{term:?}");
    }
    // 0 and 1 have no network in common: what they exchange would pass device 2
    let nets = vec![(good.0, good.1, vec![0, 2]), (good.0, good.1, vec![1, 2])];
    let split = decided_by(&m, &nets, 3, (1, 10), &[Without::Relay]);
    assert_eq!(split[4..8], [2, 2, 2, 2]);
}

#[test]
fn a_thin_or_slow_network_moves_the_cut() {
    // 0 and 1 share a fast network; 1 and 2 a worse one. The links carry 250 bytes, but the one after place 8 only 10
    let m = chain(12, 5, 0, |i| if i == 8 { 10 } else { 250 });
    let (fast, half) = ((100_000_000, 100_000), (1, 2));
    let nets = |worse: (u64, u64)| vec![(fast.0, fast.1, vec![0, 1]), (worse.0, worse.1, vec![1, 2])];
    let sizes = |split: &[usize]| (0..3).map(|d| split.iter().filter(|&&x| x == d).count()).collect::<Vec<_>>();

    let even = decided_by(&m, &nets(fast), 3, half, &[]);
    assert_eq!(sizes(&even), [4, 4, 4]);

    // thin: only the small message may pass it, though device 2 then has less to do than the others
    let thin = decided_by(&m, &nets((80_000, 100_000)), 3, half, &[Without::Transfer]);
    assert!(thin[8] != thin[9] && thin[8].max(thin[9]) == 2, "{thin:?}");
    assert_eq!(sizes(&thin)[2], 3);

    // slow to answer: the two devices that exchange over it wait, so the third one takes work from them
    let slow = decided_by(&m, &nets((100_000_000, 25_000_000)), 3, half, &[Without::Latency]);
    let mut slow = sizes(&slow);
    assert_eq!(slow[2], 3);
    slow.sort_unstable();
    assert_eq!(slow, [3, 3, 6]);
}
