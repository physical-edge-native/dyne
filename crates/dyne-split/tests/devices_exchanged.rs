//! Units and devices that stand somewhere: no exchange of the devices of a plan's parts is better by the matcher's own
//! rules (issue #597).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::coupling::{Coupling, CouplingGraph, Field, Kind, Reach, Timescale, Unit};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::matching::{match_split, Demand, Settings, Supply};
use dyne_split::rational::Rational;

/// `nx` × `ny` places, 1 apart, each with the work of a small model that reads its neighbours.
fn places(nx: u64, ny: u64) -> CouplingGraph {
    let near = |i: u64| {
        let (x, y) = (i % nx, i / nx);
        [(y > 0).then(|| i - nx), (x > 0).then(|| i - 1), (x + 1 < nx).then(|| i + 1), (y + 1 < ny).then(|| i + nx)].into_iter().flatten()
    };
    let units = (0..nx * ny)
        .map(|i| {
            let mut u = Unit::new(i, 0, 2 * (near(i).count() as u64 * 48 + 160), 4 * (2 + near(i).count() as u64), Rational::ONE);
            u.pos = Some([(i % nx) as f64 + 0.5, (i / nx) as f64 + 0.5, 0.0]);
            u
        })
        .collect();
    let couplings = (0..nx * ny).flat_map(|i| near(i).map(move |j| Coupling::new(j, i, Rational::ONE, Timescale::Inf, Kind::Info, 4))).collect();
    CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap()
}

/// Microcontrollers on one radio network, `across` by `down`, each in the middle of its share of the places.
fn boards(nx: u64, ny: u64, across: u64, down: u64) -> Supply {
    let ids: Vec<String> = (0..across * down).map(|k| format!("b{k}")).collect();
    let mut yaml = format!("networks:\n  - {{id: air, kind: wireless, devices: [{}]}}\ndevices:\n", ids.join(", "));
    for (k, id) in ids.iter().enumerate() {
        let middle = |n: u64, parts: u64, at: u64| n as f64 * (2 * at + 1) as f64 / (2 * parts) as f64;
        yaml += &format!("  - {{id: {id}, class: mcu, pos: [{}, {}, 0]}}\n", middle(nx, across, k as u64 % across), middle(ny, down, k as u64 / across));
    }
    Supply::from_device_graph(&DeviceMapInput::from_yaml(&yaml).unwrap().resource().unwrap().graph())
}

fn orders(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![vec![]];
    }
    orders(n - 1).iter().flat_map(|o| (0..n).map(move |at| [&o[..at], &[n - 1], &o[at..]].concat())).collect()
}

#[test]
fn no_exchange_of_devices_is_better() {
    let mut followed = Vec::new();
    for (nx, ny, across, down) in [(5, 3, 2, 2), (6, 3, 2, 2), (10, 4, 2, 2), (9, 3, 3, 2), (6, 4, 2, 2)] {
        let (demand, supply) = (Demand::from_graph(&places(nx, ny)), boards(nx, ny, across, down));
        let m = match_split(&demand, &supply, &Settings::default()).unwrap();
        let devices = (across * down) as usize;
        let of = |order: &[usize]| {
            let given = m.device.iter().map(|&d| order[d]).collect();
            match_split(&demand, &supply, &Settings { given: Some(std::sync::Arc::new(given)), ..Settings::default() }).unwrap().objective
        };
        let all: Vec<_> = orders(devices).iter().map(|o| of(o)).collect();
        println!("{nx} x {ny} on {devices}: distance {}, the least and the most by an exchange {} and {}", m.objective.distance, all.iter().map(|o| o.distance).min().unwrap(), all.iter().map(|o| o.distance).max().unwrap());
        assert!(all.iter().all(|o| *o >= m.objective), "{nx} x {ny} on {devices}");
        followed.push(m.objective.distance);
    }
    // the example of the issue: 27.0 before, and 19.7 for the best of all 24 exchanges of the same parts
    assert!((19_680_000..19_700_000).contains(&followed[0]), "{}", followed[0]);
}
