//! What a device makes of its own sensor's readings and sends to the device that computes the place seen (issue #597):
//! declared per place, counted in the plan as `sensor_input`, apart from the interfaces and the raw readings.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::PathBuf;

use dyne_split::coupling::{Coupling, CouplingGraph, Delivery, Field, FieldRole, Kind, Reach, Solve, Timescale, Unit};
use dyne_split::dcg;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::matching::Settings;
use dyne_split::num::Format;
use dyne_split::plan::{partition_graph, PartitionPlan, PlanOptions, Provenance, Traffic, TrafficRow};
use dyne_split::rational::Rational;
use dyne_split::sn::{self, LinearModel, Original, Places};

/// Three boards on a radio network and a computer that is on a cable too, the fastest device at the other end of it.
/// Nothing but the boards gets a part.
const MAP: &str = "networks:
  - {id: air, kind: wireless, devices: [a, b, c, pc]}
  - {id: cable, kind: wired, devices: [pc, server]}
devices:
  - {id: a, class: cpu, flops: 1000000000}
  - {id: b, class: cpu, flops: 1000000000}
  - {id: c, class: cpu, flops: 1000000000}
  - {id: pc, class: cpu, flops: 2000000000, parts: false}
  - {id: server, class: cpu, flops: 9000000000, parts: false}
";

fn read(unit: u64, device: &str, bytes: u64) -> Delivery {
    Delivery { unit, device: device.to_string(), bytes }
}

fn int(n: u64) -> Rational {
    Rational::from_int(n)
}

/// A square of 6 × 4 places, by the line.
fn places_text(reads: &[Delivery]) -> String {
    let mut s = String::new();
    for p in 0..24 {
        s += &format!("place {p} {} {} 0\n", p % 6, p / 6);
    }
    for p in 0..24 {
        if p % 6 < 5 {
            s += &format!("edge {p} {}\n", p + 1);
        }
        if p < 18 {
            s += &format!("edge {p} {}\n", p + 6);
        }
    }
    reads.iter().for_each(|r| s += &format!("reads {} {} {} # seen\n", r.unit, r.device, r.bytes));
    s
}

/// The same places as a graph that is updated `rate` times per second.
fn graph(rate: u64, reads: Vec<Delivery>, iterative: bool) -> CouplingGraph {
    let places = Places::from_text(&places_text(&[])).unwrap();
    let units = (0..24).map(|i| Unit::new(i, 0, 100, 8, int(rate))).collect();
    let both = places.edges.iter().flat_map(|&(a, b)| [(a as u64, b as u64), (b as u64, a as u64)]);
    let couplings = both.map(|(a, b)| Coupling::new(a, b, Rational::new(1, 5).unwrap(), Timescale::Inf, Kind::Info, 8)).collect();
    let mut field = Field::new(0, Reach::Finite { hops: 1 });
    if iterative {
        field.solve = Solve::Iterative;
    }
    CouplingGraph::new(vec![field], units, couplings).unwrap().with_deliveries(reads).unwrap()
}

fn plan(g: &CouplingGraph, map: &str, options: &PlanOptions) -> Result<PartitionPlan, dyne_split::error::SplitError> {
    partition_graph(g, &DeviceMapInput::from_yaml(map).unwrap(), &Settings::default(), &Provenance::default(), options).map(|p| p.plan)
}

fn row<'a>(t: &'a Traffic, network: &str) -> &'a TrafficRow {
    &t.networks.iter().find(|n| n.0 == network).unwrap().1
}

/// The bytes per use that the boards send each other, counted from the plan's parts, and those of all the boards.
fn by_hand(plan: &PartitionPlan, reads: &[Delivery]) -> (u64, u64) {
    let owner = |u: u64| plan.parts.iter().find(|p| p.units.iter().any(|&(a, b)| (a..=b).contains(&u))).unwrap().device.clone();
    (reads.iter().filter(|r| owner(r.unit) != r.device).map(|r| r.bytes).sum(), reads.iter().map(|r| r.bytes).sum())
}

/// Every place is seen by two boards, each with another number of bytes, so some of it crosses in any division.
fn seen() -> Vec<Delivery> {
    (0..24).flat_map(|p| [read(p, ["a", "b", "c"][p as usize % 3], 5 + p), read(p, ["a", "b", "c"][(p as usize + 1) % 3], 2)]).collect()
}

#[test]
fn what_sensors_say_is_counted_on_its_way_and_changes_nothing_else() {
    let (without, with) = (graph(10, vec![], false), graph(10, seen(), false));
    let (old, new) = (plan(&without, MAP, &PlanOptions::default()).unwrap(), plan(&with, MAP, &PlanOptions::default()).unwrap());
    // without a declaration the plan does not mention it
    assert!(old.traffic.total.sensor_input.is_none() && !old.to_json().contains("sensor_input"));
    let (crossing, all) = by_hand(&new, &seen());
    assert!(crossing > 0 && crossing < all);
    let t = &new.traffic;
    assert_eq!((t.total.sensor_input, row(t, "air").sensor_input, row(t, "cable").sensor_input), (Some(int(10 * crossing)), Some(int(10 * crossing)), Some(Rational::ZERO)));
    // no reading leaves its board, and one device alone would get the same data, over both networks
    assert_eq!(t.total.raw_sensor, Rational::ZERO);
    for x in [&t.total, row(t, "air"), row(t, "cable")] {
        assert_eq!(x.centralized_baseline, int(10 * all));
    }
    // a network carries it, and the plan file keeps it
    let load = |p: &PartitionPlan, id: &str| p.networks.iter().find(|n| n.id == id).unwrap().load_bps;
    let air = row(t, "air");
    let sent = air.interface.checked_add(air.summary).and_then(|x| x.checked_add(int(10 * crossing))).unwrap();
    assert_eq!((int(load(&new, "air")), load(&new, "cable")), (sent.checked_mul(int(8)).unwrap(), 0));
    assert_eq!(PartitionPlan::from_json(&new.to_json()).unwrap(), new);
}

#[test]
fn a_sensor_is_read_once_in_a_step_of_several_rounds() {
    let options = |rounds| PlanOptions { solve_rounds: rounds, tolerance: Rational::new(1, 1000).unwrap(), ..PlanOptions::default() };
    let g = graph(10, seen(), true);
    let (one, four) = (plan(&g, MAP, &options(None)).unwrap(), plan(&g, MAP, &options(Some(4))).unwrap());
    let crossing = by_hand(&four, &seen()).0;
    assert!(four.traffic.total.interface > one.traffic.total.interface);
    assert_eq!(four.traffic.total.sensor_input, Some(int(10 * crossing)));
}

/// Units of the global model are seen as well: what boards say of them goes to its device.
#[test]
fn what_is_said_of_a_global_unit_goes_to_the_global_models_device() {
    let base = graph(10, vec![], false);
    let mut whole = Field::new(1, Reach::Global);
    whole.role = FieldRole::Global;
    let mut units = base.units().to_vec();
    units.push(Unit::new(24, 1, 100, 8, int(10)));
    let mut couplings = base.couplings().to_vec();
    couplings.extend((0..24).flat_map(|i| [(i, 24), (24, i)]).map(|(a, b)| Coupling::new(a, b, Rational::new(1, 50).unwrap(), Timescale::Inf, Kind::Info, 8)));
    let g = CouplingGraph::new(vec![base.fields()[0].clone(), whole], units, couplings).unwrap().with_deliveries(vec![read(24, "a", 100), read(24, "server", 7)]).unwrap();
    let p = plan(&g, &format!("global_model: server\n{MAP}"), &PlanOptions::default()).unwrap();
    assert_eq!(p.global.as_ref().unwrap().device, "server");
    let t = &p.traffic;
    assert_eq!([&t.total, row(t, "air"), row(t, "cable")].map(|r| r.sensor_input), [Some(int(1000)); 3]);
    let cable = row(t, "cable");
    assert_eq!(int(p.networks[1].load_bps), cable.summary.checked_add(int(1000)).and_then(|x| x.checked_mul(int(8))).unwrap());
}

#[test]
fn a_wrong_declaration_is_refused_with_its_place() {
    let refused = |more: &str| {
        let e = Places::from_text(&(places_text(&[]) + more)).unwrap_err();
        assert_eq!(e.code.as_str(), "E_BAD_INPUT");
        e.message
    };
    assert!(refused("reads 24 a 5\n").contains("there is no place 24"));
    for wrong in ["reads 1 a 0\n", "reads 1 a\n", "reads x a 5\n", "reads 1 a -5\n"] {
        assert!(refused(wrong).contains("reads <place> <device> <bytes>"), "{wrong}");
    }
    assert!(refused("reads 1 a 5\nreads 1 a 6\n").contains("the same place and device"));
    // a device that is not in the map is found when the graph is divided
    let e = plan(&graph(10, vec![read(3, "d", 5)], false), MAP, &PlanOptions::default()).unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains("`d` is not a device of the device map"), "{}", e.message);
    assert!(graph(10, vec![], false).with_deliveries(vec![read(3, "a", 5), read(3, "a", 5)]).is_err());
}

/// The graph's file holds the declaration, and a file without one has the bytes it had.
#[test]
fn the_graph_file_holds_it() {
    let (without, with) = (graph(10, vec![], false), graph(10, seen(), false));
    let text = dcg::to_text(&with);
    assert_eq!(dcg::from_text(&text).unwrap(), with);
    assert!(text.contains("{\"unit\":0,\"device\":\"a\",\"bytes\":5}") && !dcg::to_text(&without).contains("deliveries"));
    assert_ne!(dcg::sha256_hex(&with), dcg::sha256_hex(&without));
}

/// A converted model: the places file's declaration is in the directory's graph, the plan counts it, the directory passes
/// its check, and a plan that says another figure does not.
#[test]
fn a_converted_model_counts_it_and_its_directory_is_checked() {
    let places = Places::from_text(&places_text(&seen())).unwrap();
    let adjacent = |i: usize| places.edges.iter().filter_map(move |&(a, b)| if a == i { Some(b) } else if b == i { Some(a) } else { None });
    let rows = (0..24).map(|i| {
        let mut r: Vec<(usize, f64)> = adjacent(i).map(|j| (j, 0.2)).chain([(i, 0.2)]).collect();
        r.sort_by_key(|x| x.0);
        r
    });
    let step = Original::Linear(LinearModel { format: Format::F64, inputs: 24, rows: rows.collect(), constant: vec![0.0; 24] });
    let settings = sn::Settings { recurrent: true, allow_unverified: true, metric_threshold: None, rate_hz: int(10), ..sn::Settings::default() };
    let devices = DeviceMapInput::from_yaml(MAP).unwrap();
    let c = sn::convert(&step, &places, &devices, &settings).unwrap();
    let (crossing, all) = by_hand(&c.plan, &seen());
    assert_eq!(c.plan.traffic.total.sensor_input, Some(int(10 * crossing)));
    assert_eq!(c.plan.traffic.total.centralized_baseline, int(10 * all));
    assert!(sn::command::summary(std::path::Path::new("out"), &c).contains(&format!("sent to the devices that compute the places seen: {} bytes per second", 10 * crossing)));
    let dir: PathBuf = std::env::temp_dir().join(format!("dyne-sensor-input-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    sn::command::write_files(&dir, &devices, &c, &[]).unwrap();
    dyne_split::commands::verify(&dir).unwrap();
    // everything else is as without the declaration
    let plain = sn::convert(&step, &Places { reads: vec![], ..places.clone() }, &devices, &settings).unwrap();
    assert!(!plain.plan_json().contains("sensor_input"));
    assert_eq!((&plain.plan.parts, &plain.plan.interfaces, plain.plan.traffic.total.interface), (&c.plan.parts, &c.plan.interfaces, c.plan.traffic.total.interface));
    let mut wrong = c.plan.clone();
    wrong.traffic.total.sensor_input = None;
    std::fs::write(dir.join("plan.json"), wrong.to_json()).unwrap();
    assert!(dyne_split::commands::verify(&dir).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
