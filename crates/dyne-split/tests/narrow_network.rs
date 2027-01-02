//! A network that carries less than any balanced split sends, in the real-time mode, where the bandwidth is a limit and
//! comes before the balance; and the unit numbers of errors about graphs with a global field (issue #646).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::matching::{Mode, Settings};
use dyne_split::plan::{partition_graph, Partitioned, PlanOptions, Provenance};
use dyne_split::rational::Rational;

const SIDE: u64 = 20;
const DEVICES: u64 = 6;
/// 10 exchanges per second of 8 bytes: one value in one direction takes this much, in bit/s.
const ONE: u64 = 640;

/// A plate of `SIDE` x `SIDE` units that each read their four neighbours, 10 times per second. `first`: units of a global field
/// that come before them. The unit `sensor`, if any, needs a sensor of the kind `lidar`.
fn plate(first: u64, sensor: Option<u64>) -> CouplingGraph {
    let rate = Rational::from_int(10);
    let unit = |id: u64, field: u32| Unit { sensor: (sensor == Some(id)).then(|| "lidar".to_string()), ..Unit::new(id, field, 100, 64, rate) };
    let couple = |a: u64, b: u64| Coupling::new(a, b, Rational::new(1, 5).unwrap(), Timescale::Seconds(Rational::from_int(10)), Kind::Info, 8);
    let field = |id: u32, role: FieldRole| {
        let mut f = Field::new(id, Reach::Finite { hops: 1 });
        f.role = role;
        f
    };
    let mut fields = vec![Field::new(0, Reach::Finite { hops: 1 })];
    let mut units: Vec<Unit> = (0..first).map(|u| unit(u, 1)).collect();
    units.extend((0..SIDE * SIDE).map(|k| unit(first + k, 0)));
    let mut couplings = Vec::new();
    for k in 0..SIDE * SIDE {
        for (here, step) in [(k % SIDE + 1 < SIDE, 1), (k / SIDE + 1 < SIDE, SIDE)] {
            if here {
                couplings.extend([couple(first + k, first + k + step), couple(first + k + step, first + k)]);
            }
        }
        for g in 0..first {
            couplings.extend([couple(first + k, g), couple(g, first + k)]);
        }
    }
    if first > 0 {
        fields.push(field(1, FieldRole::Global));
    }
    CouplingGraph::new(fields, units, couplings).unwrap()
}

fn radio(bandwidth_bps: u64) -> DeviceMapInput {
    let ids: Vec<String> = (0..DEVICES).map(|k| format!("m{k}")).collect();
    let devices: String = ids.iter().map(|d| format!("  - {{id: {d}, class: mcu, flops: 20000000}}\n")).collect();
    DeviceMapInput::from_yaml(&format!("version: 1\nnetworks:\n  - {{id: radio, kind: wireless, bandwidth_bps: {bandwidth_bps}, latency_s: 0.001, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))).unwrap()
}

fn split(graph: &CouplingGraph, devices: &DeviceMapInput) -> Result<Partitioned, dyne_split::error::SplitError> {
    partition_graph(graph, devices, &Settings { mode: Mode::Realtime, ..Settings::default() }, &Provenance { given_directly: true, ..Provenance::default() }, &PlanOptions { artifacts: false, ..PlanOptions::default() })
}

fn sizes(p: &Partitioned) -> Vec<u64> {
    p.plan.parts.iter().map(|x| x.units.iter().map(|(a, b)| b - a + 1).sum()).collect()
}

#[test]
fn a_split_out_of_balance_is_taken_when_no_balanced_one_fits_the_network() {
    let graph = plate(0, None);
    let wide = split(&graph, &radio(10_000_000)).unwrap();
    let balanced = wide.plan.networks[0].load_bps;
    let warned = |p: &Partitioned| p.plan.decisions.iter().find(|d| d.rule == "W_IMBALANCE").cloned();
    assert!(warned(&wide).is_none() && sizes(&wide).len() == DEVICES as usize);
    // on a network that carries much less: every device has a part, the network carries the plan, and
    // the plan says that the bandwidth stands in the way
    let share = (SIDE * SIDE) as f64 / DEVICES as f64;
    for (part, most) in [(6, 3.0), (5, 3.0), (3, 5.7)] {
        let capacity = balanced * part / 10;
        let p = split(&graph, &radio(capacity)).unwrap();
        assert_eq!((sizes(&p).len() as u64, sizes(&p).iter().sum::<u64>()), (DEVICES, SIDE * SIDE));
        assert!(p.plan.networks[0].load_bps <= capacity, "{} of {capacity}", p.plan.networks[0].load_bps);
        let d = warned(&p).expect("out of balance");
        assert!(d.text.contains("bandwidth") && d.source == ["capacity"], "{}", d.text);
        // (nearly everything stays on one device only where little fits)
        let largest = *sizes(&p).iter().max().unwrap() as f64 / share;
        assert!(largest < most, "{largest} times its share");
    }
}

#[test]
fn the_error_is_kept_for_a_network_that_carries_no_split_at_all() {
    // The least that six parts of a plate can exchange: one device has all but five units; four are corners (one value
    // out, two in) and one is at a side (one out, three in).
    let least = (4 * 3 + 4) * ONE;
    let p = split(&plate(0, None), &radio(least)).unwrap();
    let mut s = sizes(&p);
    s.sort_unstable();
    assert_eq!((s, p.plan.networks[0].load_bps), (vec![1, 1, 1, 1, 1, SIDE * SIDE - 5], least));
    let e = split(&plate(0, None), &radio(least - 1)).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_BANDWIDTH");
}

#[test]
fn an_error_names_the_units_of_the_graph_that_was_given() {
    // units 0 and 1 are the global field, and no device has the sensor that unit 7 needs
    let e = split(&plate(2, Some(7)), &radio(10_000_000)).unwrap_err();
    assert_eq!(e.code.as_str(), "E_NO_SENSOR_DEVICE");
    assert!(e.message.starts_with("unit 7 needs a sensor"), "{}", e.message);
    let json = e.to_json();
    assert!(json.contains("\"missing\":[{\"sensor\":\"lidar\",\"unit\":7}]") && json.contains("\"unit\":7}"), "{json}");
}
