//! What a network's bandwidth, power and time mean for a split, worked out by hand.
//!
//! Three devices hold four units each of a ring, so that every two of them exchange one value each way per step. On a
//! wired network two devices have the bandwidth for themselves, on a radio network all share it; where a third device
//! passes the messages on, every network on the way counts. Every number is small enough to be checked on paper, and
//! every limit is tried from both sides.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::coupling::{Coupling, CouplingGraph, Field, Kind, Reach, Timescale, Unit};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::SplitError;
use dyne_split::matching::{Mode, Settings};
use dyne_split::plan::{partition_graph, Partitioned, PlanOptions, Provenance};
use dyne_split::rational::Rational;

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

const MS: u128 = 1_000_000_000_000_000;
/// One value each way between two devices: 100 bytes, ten times a second. In bits per second, both ways together.
const PAIR_BPS: u128 = 2 * 100 * 8 * 10;

/// Units joined one after the other, each link `(strength, time scale in seconds)`; `closed`: the last with the first.
fn graph(links: &[(Rational, Rational)], closed: bool, device: impl Fn(usize) -> Option<&'static str>) -> CouplingGraph {
    let n = links.len() + usize::from(!closed);
    let units = (0..n).map(|u| Unit { pin: device(u).map(String::from), ..Unit::new(u as u64, 0, 10_000, 64, r(10, 1)) }).collect();
    let both = |(u, &(strength, seconds)): (usize, &(Rational, Rational))| {
        let (a, b) = (u as u64, ((u + 1) % n) as u64);
        [(a, b), (b, a)].map(|(src, dst)| Coupling::new(src, dst, strength, Timescale::Seconds(seconds), Kind::Info, 100))
    };
    CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, links.iter().enumerate().flat_map(both).collect()).unwrap()
}

/// The ring of twelve, units 0 to 3 on `a`, 4 to 7 on `b`, 8 to 11 on `c`.
fn ring() -> CouplingGraph {
    graph(&[(r(1, 2), r(1, 1)); 12], true, |u| Some(["a", "b", "c"][u / 4]))
}

/// Networks `(kind, bits per second, joules per bit, devices)`, each 2 ms long, and devices of a million operations
/// per second: four units take one of them 40 ms.
fn devices(networks: &[(&str, u128, &str, &str)], names: &[&str]) -> DeviceMapInput {
    let mut text = "networks:\n".to_string();
    for (i, (kind, bps, energy, members)) in networks.iter().enumerate() {
        text += &format!("  - {{id: n{i}, kind: {kind}, bandwidth_bps: {bps}, strength: 1, latency_s: 0.002, energy_j_per_bit: {energy}, devices: [{members}]}}\n");
    }
    text += "devices:\n";
    names.iter().for_each(|d| text += &format!("  - {{id: {d}, class: cpu, flops: 1000000}}\n"));
    DeviceMapInput::from_yaml(&text).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

fn split(graph: &CouplingGraph, devices: &DeviceMapInput, settings: &Settings) -> Result<Partitioned, SplitError> {
    partition_graph(graph, devices, settings, &Provenance::default(), &PlanOptions::default())
}

fn realtime() -> Settings {
    Settings { mode: Mode::Realtime, ..Settings::default() }
}

fn code(x: Result<Partitioned, SplitError>) -> String {
    x.err().map_or("none".to_string(), |e| e.code.as_str().to_string())
}

#[test]
fn a_radio_network_has_to_carry_all_pairs_and_a_wired_one_each_pair() {
    for (kind, load) in [("wireless", 3 * PAIR_BPS), ("wired", PAIR_BPS)] {
        let on = |bps: u128| split(&ring(), &devices(&[(kind, bps, "1e-9", "a, b, c")], &["a", "b", "c"]), &realtime());
        let p = on(load).unwrap_or_else(|e| panic!("{kind}, exactly enough: {}", e.to_json()));
        assert_eq!(p.plan.interfaces.len(), 3);
        assert_eq!(code(on(load - 1)), "E_INFEASIBLE_BANDWIDTH", "{kind}, one bit per second too few");
    }
}

#[test]
fn the_step_waits_for_everything_on_a_radio_network() {
    // one network of 1 Mbit/s: a device waits for its own two pairs (3.2 ms) or, by radio, for all three (4.8 ms)
    // two networks that meet at b: a and c exchange over both. Wired, a waits for a-b and twice for a-c (4.8 ms); by
    // radio each network carries two pairs, and every device uses both (6.4 ms). The way has twice the latency
    let one = [("a, b, c", 2)];
    let two = [("a, b", 4), ("b, c", 4)];
    for (kind, networks, transfer_us) in [("wired", &one[..], 3200), ("wireless", &one, 4800), ("wired", &two, 4800), ("wireless", &two, 6400)] {
        let map: Vec<_> = networks.iter().map(|n| (kind, 1_000_000, "1e-9", n.0)).collect();
        let p = split(&ring(), &devices(&map, &["a", "b", "c"]), &Settings::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert_eq!(p.matching.objective.t_as, (40 + networks[0].1) * MS + transfer_us * MS / 1000, "{kind}, {} networks", networks.len());
    }
}

#[test]
fn a_message_that_is_passed_on_needs_the_power_of_every_network_on_its_way() {
    // a and c exchange through b: 3 nJ for a bit on the first network, 50 nJ on the second
    for kind in ["wired", "wireless"] {
        let map = devices(&[(kind, 1_000_000, "3e-9", "a, b"), (kind, 1_000_000, "5e-8", "b, c")], &["a", "b", "c"]);
        let p = split(&ring(), &map, &Settings::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let power: Vec<_> = p.plan.interfaces.iter().map(|i| (i.a, i.b, i.networks.len(), i.power_w)).collect();
        let watts = |nano: u128| r(PAIR_BPS * nano, 1_000_000_000);
        assert_eq!(power, [(0, 1, 1, watts(3)), (0, 2, 2, watts(53)), (1, 2, 1, watts(50))], "{kind}");
        // all three together are the power that a budget is compared with
        let within = |budget: Rational| split(&ring(), &map, &Settings { power_budget_w: Some(budget), ..Settings::default() });
        assert!(within(watts(106)).is_ok(), "{kind}: exactly the budget");
        assert_eq!(code(within(r(PAIR_BPS * 106 - 1, 1_000_000_000))), "E_INFEASIBLE_POWER", "{kind}");
    }
}

/// In the realtime mode the link is cut whose strength is smallest for the time it takes to matter: not the weakest
/// one, and not the slowest one.
#[test]
fn the_error_of_a_late_value_is_its_strength_over_its_time_scale() {
    let mut links = [(r(1, 1), r(2, 1)); 11];
    links[3] = (r(1, 10), r(1, 10)); // the weakest: 1 per second
    links[5] = (r(1, 1), r(6, 1)); // the slowest: 1/6 per second
    links[7] = (r(1, 2), r(4, 1)); // neither: 1/8 per second
    let map = devices(&[("wired", 1_000_000, "1e-9", "a, b")], &["a", "b"]);
    let cut = |links: &[(Rational, Rational)]| {
        let m = split(&graph(links, false, |_| None), &map, &Settings { balance_tolerance: (1, 2), ..realtime() }).unwrap_or_else(|e| panic!("{}", e.to_json())).matching;
        let at: Vec<usize> = (0..11).filter(|&u| m.device[u] != m.device[u + 1]).collect();
        // strength over time scale times 2 ms, for the value of either direction, in nanoseconds
        (at, m.objective.e_cut as f64 / 2f64.powi(64))
    };
    for (x, at, error) in [(r(4, 1), 7, 2.0 * 2e6 / 8.0), (r(1, 1), 5, 2.0 * 2e6 / 6.0), (r(1, 4), 5, 2.0 * 2e6 / 6.0)] {
        links[7].1 = x;
        let (place, e) = cut(&links);
        assert_eq!(place, [at], "the link after unit 7 acts within {} s", x.text());
        assert!((e - error).abs() < 1e-6 * error, "{e} and {error}");
    }
    // with one time scale for all, the weakest link is the one
    links.iter_mut().for_each(|l| l.1 = r(2, 1));
    assert_eq!(cut(&links).0, [3]);
}

/// A link that carries a sensor's raw data is never cut, even where every other place is worse.
#[test]
fn a_sensors_raw_data_stays_where_it_is_read() {
    let map = devices(&[("wired", 1_000_000, "1e-9", "a, b")], &["a", "b"]);
    for mode in [Mode::Exact, Mode::Realtime] {
        let cut = |raw: bool| {
            // units 5 and 6 exchange least, and the halves are equal there
            let mut links = [(r(1, 1), r(2, 1)); 11];
            links[5].0 = r(1, 100);
            links[8].0 = r(1, 10);
            let g = graph(&links, false, |_| None);
            let couplings = g.couplings().iter().map(|c| Coupling { raw: raw && (c.src, c.dst) == (5, 6), ..c }).collect();
            let g = CouplingGraph::new(g.fields().to_vec(), g.units().to_vec(), couplings).unwrap();
            let settings = Settings { mode, balance_tolerance: (1, 2), ..Settings::default() };
            let m = split(&g, &map, &settings).unwrap_or_else(|e| panic!("{}", e.to_json())).matching;
            (0..11).filter(|&u| m.device[u] != m.device[u + 1]).collect::<Vec<usize>>()
        };
        assert_eq!(cut(false), [5], "{mode:?}");
        // the halves stay equal (a unit more takes 10 ms, a second cut 3.2 ms and no other latency): the six units in the
        // middle on one device, the weaker link after unit 8 at one of their ends. In the realtime mode the time
        // decides nothing, and that link alone is cut
        assert_eq!(cut(true), if mode == Mode::Exact { vec![2, 8] } else { vec![8] }, "{mode:?}");
    }
}
