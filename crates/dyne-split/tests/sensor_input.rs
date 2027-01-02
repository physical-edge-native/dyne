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
fn what_sensors_say_is_counted_on_its_way() {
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
    assert!(sn::command::summary(std::path::Path::new("out"), &c).contains(&format!("{} that devices work out from their sensors and send to the device that owns the place", 10 * crossing)));
    let dir: PathBuf = std::env::temp_dir().join(format!("dyne-sensor-input-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    sn::command::write_files(&dir, &devices, &c, &[]).unwrap();
    dyne_split::commands::verify(&dir).unwrap();
    // without the declaration the plan has no such figure
    let plain = sn::convert(&step, &Places { reads: vec![], ..places.clone() }, &devices, &settings).unwrap();
    assert!(!plain.plan_json().contains("sensor_input"));
    let mut wrong = c.plan.clone();
    wrong.traffic.total.sensor_input = None;
    std::fs::write(dir.join("plan.json"), wrong.to_json()).unwrap();
    assert!(dyne_split::commands::verify(&dir).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A room of 14 × 9 patches of 0.3 m with six boards, three along each long wall, like the one in the issue (not the
/// same: the counts of its simulation are not at hand). Each board has a distance sensor that looks across with 8 rays
/// and says one byte for every cell of 0.1 m a ray passes, from cell row `from` on: 0 for all, 12 for a sensor
/// whose board says something only about the other half. Whole numbers only.
fn room(from: i64) -> Vec<Delivery> {
    let mut seen = std::collections::BTreeMap::new();
    for (k, board) in ["a", "b", "c", "d", "e", "f"].into_iter().enumerate() {
        let at = [7, 21, 35][k % 3];
        let cells: std::collections::BTreeSet<(i64, i64)> = (0..8).flat_map(|ray| (from..27).map(move |row| ((34 * at + (2 * ray - 7) * (2 * row + 1)).div_euclid(34), if k < 3 { row } else { 26 - row }))).collect();
        for (x, y) in cells.into_iter().filter(|c| (0..42).contains(&c.0)) {
            *seen.entry((x / 3 + 14 * (y / 3), board)).or_insert(0) += 1;
        }
    }
    seen.into_iter().map(|((place, board), bytes)| read(place as u64, board, bytes)).collect()
}

/// What is declared decides with the rest where a place is computed: 3 numbers of 4 bytes per place, all boards on one
/// network or a link for every pair that may talk. The best known totals were found apart from this library, by
/// exchanging places between the devices from many starts, or are the least one of its plans had.
#[test]
fn a_rooms_places_go_where_they_are_seen() {
    let places = Places::grid([14, 9, 1], 0.3).unwrap();
    let boards = [("a", 0.7, 0.0), ("b", 2.1, 0.0), ("c", 3.5, 0.0), ("d", 0.7, 2.7), ("e", 2.1, 2.7), ("f", 3.5, 2.7)];
    let devices: String = boards.iter().map(|(id, x, y)| format!("  - {{id: {id}, class: mcu, pos: [{x}, {y}, 0]}}\n")).collect();
    let one = format!("networks:\n  - {{id: air, kind: wireless, devices: [a, b, c, d, e, f]}}\ndevices:\n{devices}");
    let links: String = ["ab", "bc", "de", "ef", "ad", "be", "cf"].iter().map(|l| format!("  - {{id: {l}, kind: wireless, devices: [{}, {}]}}\n", &l[..1], &l[1..])).collect();
    let pairs = format!("networks:\n{links}devices:\n{devices}");
    let adjacent = |i: usize| places.edges.iter().filter_map(move |&(a, b)| if a == i { Some(b) } else if b == i { Some(a) } else { None });
    let rows = (0..3 * 126).map(|o| {
        let mut r: Vec<(usize, f64)> = adjacent(o / 3).chain([o / 3]).map(|j| (3 * j + o % 3, 0.2)).collect();
        r.sort_by_key(|x| x.0);
        r
    });
    // (where a place's neighbour is out of reach the weights are trained: one step, for it is the division that counts here)
    let step = Original::Linear(LinearModel { format: Format::F32, inputs: 3 * 126, rows: rows.collect(), constant: vec![0.0; 3 * 126] });
    let settings = sn::Settings { recurrent: true, allow_unverified: true, metric_threshold: None, rate_hz: int(1), hidden: 2, max_steps: 1, data: sn::Data::generated(1, 8, sn::Distribution::Uniform), ..sn::Settings::default() };
    for (from, [best_one, best_pairs]) in [(0, [1285, 1350]), (12, [894, 904])] {
        let reads = room(from);
        for (map, best, neighbours) in [(&one, best_one, 5), (&pairs, best_pairs, 3)] {
            let convert = |reads: &[Delivery]| sn::convert(&step, &Places { reads: reads.to_vec(), ..places.clone() }, &DeviceMapInput::from_yaml(map).unwrap(), &settings).unwrap();
            let (c, unsaid) = (convert(&reads), convert(&[]));
            let t = &c.plan.traffic.total;
            assert_eq!(t.sensor_input, Some(int(by_hand(&c.plan, &reads).0)));
            let without = unsaid.plan.traffic.total.interface.checked_add(int(by_hand(&unsaid.plan, &reads).0)).unwrap();
            let sent = t.interface.checked_add(t.sensor_input.unwrap()).unwrap();
            println!("from {from}, at most {neighbours} neighbours: {} bytes, {} if nothing is declared", sent.text(), without.text());
            assert!(sent < without, "{} bytes", sent.text());
            assert!(sent.checked_mul(int(10)).unwrap() <= int(11 * best), "{} bytes, best known {best}", sent.text());
            assert_eq!(t.raw_sensor, Rational::ZERO);
            let most = (0..c.plan.parts.len()).map(|p| c.plan.interfaces.iter().filter(|i| i.a == p || i.b == p).count()).max().unwrap();
            assert!(most <= neighbours, "{most}");
        }
    }
}

/// In the real-time mode a network has to carry it, and a split whose network cannot is refused.
#[test]
fn a_network_has_to_carry_it_in_realtime_mode() {
    let map = MAP.replace("kind: wireless,", "kind: wireless, bandwidth_bps: 200000,");
    let settings = Settings { mode: dyne_split::matching::Mode::Realtime, ..Settings::default() };
    let split = |bytes: u64| {
        // every board sees every place: two of three deliveries go over the radio
        let reads = (0..24).flat_map(|p| ["a", "b", "c"].map(|d| read(p, d, bytes))).collect();
        partition_graph(&graph(10, reads, false), &DeviceMapInput::from_yaml(&map).unwrap(), &settings, &Provenance::default(), &PlanOptions::default())
    };
    let p = split(10).unwrap().plan;
    assert_eq!(p.traffic.total.sensor_input, Some(int(10 * 48 * 10)));
    assert!(p.networks[0].load_bps <= 200_000);
    let e = split(100).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_BANDWIDTH", "{}", e.message);
}

/// Four places in a line, 10 updates per second, 8 bytes per value, and what two boards say about them: `a` 5 bytes about
/// place 0 and 3 about place 2, `b` 4 bytes about place 1 and 6 about place 3.
fn line(reads: bool) -> CouplingGraph {
    let units = (0..4).map(|i| Unit::new(i, 0, 100, 8, int(10))).collect();
    let couplings = (0..3).flat_map(|i| [(i, i + 1), (i + 1, i)]).map(|(a, b)| Coupling::new(a, b, Rational::new(1, 5).unwrap(), Timescale::Inf, Kind::Info, 8)).collect();
    let said = if reads { vec![read(0, "a", 5), read(2, "a", 3), read(1, "b", 4), read(3, "b", 6)] } else { vec![] };
    CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap().with_deliveries(said).unwrap()
}

/// Two boards and, unless `a` is the fastest device itself, a computer that gets no part.
fn two_boards(a_is_fastest: bool) -> String {
    let (speed, more, server) = if a_is_fastest { ("1000000001", "", "") } else { ("1000000000", ", server", "  - {id: server, class: cpu, flops: 9000000000, parts: false}\n") };
    format!("networks:\n  - {{id: air, kind: wireless, devices: [a, b{more}]}}\ndevices:\n  - {{id: a, class: cpu, flops: {speed}}}\n  - {{id: b, class: cpu, flops: 1000000000}}\n{server}")
}

/// The two amounts there are to compare, by hand. Divided, `a` has places 0 and 1 and `b` 2 and 3: between them 8 bytes each way
/// (160 bytes per second), and of what the boards say the 3 bytes about place 2 and the 4 about place 1 cross (70). On one
/// device everything that is said elsewhere arrives: 18 bytes per update (180), or only the 10 of `b` if `a` is that device (100).
/// Here dividing sends more.
#[test]
fn the_two_amounts_by_hand() {
    for (a_is_fastest, collected) in [(false, 180), (true, 100)] {
        let p = plan(&line(true), &two_boards(a_is_fastest), &PlanOptions::default()).unwrap();
        assert_eq!(p.parts.iter().map(|x| (x.device.as_str(), x.units.clone())).collect::<Vec<_>>(), [("a", vec![(0, 1)]), ("b", vec![(2, 3)])]);
        let t = &p.traffic.total;
        assert_eq!((t.raw_sensor, t.interface, t.summary, t.sensor_input), (int(0), int(160), int(0), Some(int(70))));
        assert_eq!((t.divided(), t.centralized_baseline), (Some(int(230)), int(collected)));
        assert_eq!(row(&p.traffic, "air").divided(), Some(int(230)));
        assert_eq!(p.networks[0].load_bps, 8 * 230);
    }
    // nothing is known of sensors: the exchange alone
    let p = plan(&line(false), &two_boards(false), &PlanOptions::default()).unwrap();
    assert_eq!((p.traffic.total.divided(), p.traffic.total.centralized_baseline), (Some(int(160)), int(0)));
}

/// `dyne partition` says both amounts where something is known of sensors, and nothing of them elsewhere.
#[test]
fn the_command_says_the_two_amounts() {
    let dir = std::env::temp_dir().join(format!("dyne-two-amounts-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
    std::fs::write(path("map.yaml"), two_boards(false)).unwrap();
    for (name, reads) in [("said", true), ("unsaid", false)] {
        std::fs::write(path(&format!("{name}.dcg")), dcg::to_text(&line(reads))).unwrap();
        let args = ["partition", "--from-graph", &path(&format!("{name}.dcg")), "--devices", &path("map.yaml"), "-o", &path(name)].map(String::from);
        let text = dyne_split::commands::main(&args).unwrap();
        let divided = "traffic when divided: 230 bytes per second (0 of raw sensor data, which is never sent to another device; 160 between parts; 0 to and from the global model; 70 that devices work out from their sensors and send to the device that owns the place)\n";
        let collected = "traffic when collected on one device (calculated): 180 bytes per second\n";
        assert_eq!((text.contains(&format!("{divided}{collected}")), text.contains("traffic when")), (reads, reads), "{text}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// [`line`] with two more units on `a`, of which one reads `bytes` of `a`'s sensor at every update: the raw readings.
fn line_with_readings(bytes: u64) -> CouplingGraph {
    let l = line(true);
    let (mut units, mut couplings) = (l.units().to_vec(), l.couplings().to_vec());
    units.extend([4, 5].map(|i| {
        let mut u = Unit::new(i, 0, 1, 8, int(10));
        u.pin = Some("a".into());
        u
    }));
    let mut read = Coupling::new(4, 5, Rational::new(1, 5).unwrap(), Timescale::Inf, Kind::Info, bytes);
    read.raw = true;
    couplings.push(read);
    CouplingGraph::new(l.fields().to_vec(), units, couplings).unwrap().with_deliveries(l.deliveries().to_vec()).unwrap()
}

/// One device that gets a board's raw readings can work out the rest itself, so of `a` only the readings are collected, and
/// of `b`, whose readings are not declared, the 10 bytes it worked out (100 per second). This also holds where the readings are fewer
/// bytes than the 8 worked out from them. What is sent when divided does not depend on it.
#[test]
fn a_board_with_declared_readings_is_collected_once() {
    for (bytes, a_is_fastest, collected) in [(100, false, 1000 + 100), (2, false, 20 + 100), (100, true, 100)] {
        let p = plan(&line_with_readings(bytes), &two_boards(a_is_fastest), &PlanOptions::default()).unwrap();
        let t = &p.traffic.total;
        assert_eq!((t.raw_sensor, t.interface, t.summary, t.sensor_input), (int(0), int(160), int(0), Some(int(70))));
        assert_eq!((t.centralized_baseline, row(&p.traffic, "air").centralized_baseline), (int(collected), int(collected)), "{bytes} bytes read, `a` is the fastest: {a_is_fastest}");
    }
    // only the values worked out are declared: these are collected from both
    assert_eq!(plan(&line(true), &two_boards(false), &PlanOptions::default()).unwrap().traffic.total.centralized_baseline, int(180));
}

/// The same for what a board says about a unit of the global model.
#[test]
fn readings_count_once_beside_what_is_said_of_a_global_unit() {
    for (readings, collected) in [(None, 80 + 100 + 1000), (Some(100), 1000 + 100)] {
        let base = readings.map_or_else(|| line(true), line_with_readings);
        let mut whole = Field::new(1, Reach::Global);
        whole.role = FieldRole::Global;
        let (mut units, mut couplings) = (base.units().to_vec(), base.couplings().to_vec());
        let last = units.len() as u64;
        units.push(Unit::new(last, 1, 100, 8, int(10)));
        couplings.extend((0..4).flat_map(|i| [(i, last), (last, i)]).map(|(a, b)| Coupling::new(a, b, Rational::new(1, 50).unwrap(), Timescale::Inf, Kind::Info, 8)));
        let said = base.deliveries().iter().cloned().chain([read(last, "a", 100)]).collect();
        let g = CouplingGraph::new(vec![base.fields()[0].clone(), whole], units, couplings).unwrap().with_deliveries(said).unwrap();
        let p = plan(&g, &format!("global_model: server\n{}", two_boards(false)), &PlanOptions::default()).unwrap();
        assert_eq!(p.traffic.total.centralized_baseline, int(collected), "{readings:?}");
    }
}

/// Readings between units of the global model are not among the collected ones, so they do not stand for what its device says.
#[test]
fn readings_of_global_units_do_not_hide_what_is_said() {
    for raw in [false, true] {
        let base = line(true);
        let mut whole = Field::new(1, Reach::Global);
        whole.role = FieldRole::Global;
        let (mut units, mut couplings) = (base.units().to_vec(), base.couplings().to_vec());
        units.extend([4, 5].map(|i| Unit::new(i, 1, 100, 8, int(10))));
        couplings.extend((0..4).flat_map(|i| [(i, 4), (4, i)]).map(|(a, b)| Coupling::new(a, b, Rational::new(1, 50).unwrap(), Timescale::Inf, Kind::Info, 8)));
        let mut read_there = Coupling::new(4, 5, Rational::new(1, 5).unwrap(), Timescale::Inf, Kind::Info, 100);
        read_there.raw = raw;
        couplings.push(read_there);
        let said = base.deliveries().iter().cloned().chain([read(4, "b", 9)]).collect();
        let g = CouplingGraph::new(vec![base.fields()[0].clone(), whole], units, couplings).unwrap().with_deliveries(said).unwrap();
        let p = plan(&g, &format!("global_model: b\n{}", two_boards(false)), &PlanOptions::default()).unwrap();
        assert_eq!(p.traffic.total.centralized_baseline, int(180 + 90), "raw between global units: {raw}");
    }
}
