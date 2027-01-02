//! What leaves the devices' sensors in the plan for the loss of a device that holds no part (issue #689). The parts stay
//! where they are, but the lost device can be the one on which everything would be collected, have a sensor of its own, or
//! hold the global component. Every figure is worked out by hand, and `dyne verify` accepts the directory.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

use std::path::PathBuf;
use std::process::Command;

use dyne_split::coupling::{Coupling, CouplingGraph, Delivery, Field, FieldRole, Kind, Reach, Solve, Timescale, Unit};
use dyne_split::plan::PartitionPlan;
use dyne_split::rational::Rational;

fn int(n: u64) -> Rational {
    Rational::from_int(n)
}

/// Six places updated ten times per second. The places 0 to 3 are a chain: 0 and 1 on `a`, 2 and 3 on `b`. Place 4 is a
/// sensor on `b` whose raw readings, 100 bytes each, place 5 takes, beside it.
fn graph(reads: &[(u64, &str, u64)], global: bool, iterative: bool) -> CouplingGraph {
    let on = ["a", "a", "b", "b", "b", "b"];
    let mut units: Vec<Unit> = (0..6).map(|i| Unit { pin: Some(on[i as usize].to_string()), ..Unit::new(i, 0, 100, 8, int(10)) }).collect();
    let info = |a, b| Coupling::new(a, b, Rational::new(1, 5).unwrap(), Timescale::Inf, Kind::Info, 8);
    let mut couplings: Vec<Coupling> = [(0, 1), (1, 2), (2, 3)].iter().flat_map(|&(a, b)| [info(a, b), info(b, a)]).collect();
    couplings.push(Coupling { raw: true, bytes: 100, ..info(4, 5) });
    let mut fields = vec![Field::new(0, Reach::Finite { hops: 1 })];
    if iterative {
        fields[0] = Field { solve: Solve::Iterative, ..Field::new(0, Reach::Global) };
    }
    if global {
        units.push(Unit::new(6, 1, 100, 8, int(10)));
        couplings.extend([info(0, 6), info(6, 0)]);
        fields.push(Field { role: FieldRole::Global, ..Field::new(1, Reach::Finite { hops: 1 }) });
    }
    let reads = reads.iter().map(|&(unit, device, bytes)| Delivery { unit, device: device.to_string(), bytes }).collect();
    CouplingGraph::new(fields, units, couplings).unwrap().with_deliveries(reads).unwrap()
}

/// `a` and `b` have parts. `s` has a sensor and no part, `server` is the fastest and has none. (`a` is the next fastest.)
fn map(top: &str) -> String {
    format!(
        "{top}networks:
  - {{id: air, kind: wireless, devices: [a, b, s, server]}}
devices:
  - {{id: a, class: cpu, flops: 2000000000}}
  - {{id: b, class: cpu, flops: 1000000000}}
  - {{id: s, class: cpu, flops: 1000000000, parts: false}}
  - {{id: server, class: cpu, flops: 9000000000, parts: false}}
"
    )
}

struct Split(PathBuf);

impl Split {
    /// `dyne partition`, and `dyne verify` on what it wrote.
    fn new(name: &str, graph: &CouplingGraph, map: &str) -> Split {
        let dir = std::env::temp_dir().join(format!("dyne-sensors-after-loss-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("g.dcg"), dyne_split::dcg::to_text(graph)).unwrap();
        std::fs::write(dir.join("m.yaml"), map).unwrap();
        let split = Split(dir);
        split.dyne(&["partition", "--from-graph", "g.dcg", "--devices", "m.yaml", "-o", "out"]);
        split.dyne(&["verify", "out"]);
        split
    }

    fn dyne(&self, args: &[&str]) {
        let o = Command::new(env!("CARGO_BIN_EXE_dyne")).args(args).current_dir(&self.0).output().unwrap();
        assert!(o.status.success(), "dyne {args:?}: {}", String::from_utf8_lossy(&o.stderr));
    }

    fn plan(&self, file: &str) -> PartitionPlan {
        PartitionPlan::from_json(&std::fs::read_to_string(self.0.join("out").join(file)).unwrap()).unwrap()
    }

    /// Of `plan.json` (`None`) or the plan for the loss of a device: what the sensors send to the places' devices, what
    /// would be collected on one device, both in bytes per second, and the network's load in bits per second.
    fn figures(&self, lost: Option<&str>) -> (Option<Rational>, Rational, u64) {
        let p = self.plan(&lost.map_or("plan.json".to_string(), |d| format!("fallback/without-{d}.json")));
        let (net, total) = (&p.traffic.networks[0].1, &p.traffic.total);
        assert_eq!((net.sensor_input, net.centralized_baseline), (total.sensor_input, total.centralized_baseline), "one network: the same as in total");
        if let Some(d) = lost {
            let units = |p: &PartitionPlan| p.parts.iter().map(|x| (x.device.clone(), x.units.clone())).collect::<Vec<_>>();
            assert_eq!(units(&p), units(&self.plan("plan.json")), "{d} holds no part: nothing moves");
        }
        (total.sensor_input, total.centralized_baseline, p.networks[0].load_bps)
    }
}

impl Drop for Split {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Between the places 1 and 2: 8 bytes each way, ten times per second, in bits.
const CHAIN: u64 = 2 * 8 * 10 * 8;

/// The example of the issue: the sensor is on the device that is the fastest one without the server.
#[test]
fn without_the_fastest_device_the_next_one_collects() {
    // b's readings go to the server, or to a: the same amount
    let split = Split::new("raw-b", &graph(&[], false, false), &map(""));
    assert_eq!(split.figures(None), (None, int(1000), CHAIN));
    assert_eq!(split.figures(Some("server")), (None, int(1000), CHAIN));
    // with b the next fastest they stay where they are
    let faster = map("").replace("id: b, class: cpu, flops: 1000000000", "id: b, class: cpu, flops: 3000000000");
    let split = Split::new("raw-b-fast", &graph(&[], false, false), &faster);
    assert_eq!(split.figures(None), (None, int(1000), CHAIN));
    assert_eq!(split.figures(Some("server")), (None, int(0), CHAIN));
    assert_eq!(split.figures(Some("s")), (None, int(1000), CHAIN));
}

/// What devices make of their sensors: `a` says 5 bytes about place 2, which is on `b`, and `s` 7 bytes about place 0.
#[test]
fn a_lost_device_with_a_sensor_sends_nothing() {
    let split = Split::new("deliveries", &graph(&[(0, "s", 7), (2, "a", 5)], false, false), &map(""));
    assert_eq!(split.figures(None), (Some(int(120)), int(1000 + 120), CHAIN + 120 * 8));
    // without the server a collects: its own 5 bytes stay there
    assert_eq!(split.figures(Some("server")), (Some(int(120)), int(1000 + 70), CHAIN + 120 * 8));
    // without s its 7 bytes are gone
    assert_eq!(split.figures(Some("s")), (Some(int(50)), int(1000 + 50), CHAIN + 50 * 8));
}

/// `b` has raw readings and says 3 bytes about place 1 and about the global place too: that is sent when divided, and not
/// collected beside the readings (issue #597), also when a device is lost.
#[test]
fn readings_are_collected_once_after_a_loss_too() {
    let split = Split::new("once", &graph(&[(0, "s", 7), (1, "b", 3), (6, "b", 3)], true, false), &map("global_model: server\n"));
    let summary = 2 * 8 * 10 * 8;
    assert_eq!(split.figures(None), (Some(int(130)), int(1000 + 70), CHAIN + summary + 130 * 8));
    assert_eq!(split.figures(Some("server")), (Some(int(100)), int(1000 + 70), CHAIN + 100 * 8));
    assert_eq!(split.figures(Some("s")), (Some(int(60)), int(1000), CHAIN + summary + 60 * 8));
}

/// The server has the graph's global place, and nothing else may hold it: with the server the place waits, and so does
/// what the sensors say about it.
#[test]
fn what_is_said_about_a_lost_global_place_waits() {
    let split = Split::new("global-place", &graph(&[(0, "s", 7), (6, "a", 3)], true, false), &map("global_model: server\n"));
    let summary = 2 * 8 * 10 * 8;
    assert_eq!(split.figures(None), (Some(int(100)), int(1000 + 100), CHAIN + summary + 100 * 8));
    let lost = split.plan("fallback/without-server.json");
    assert!(lost.global_lost() && lost.suspended.iter().map(|s| s.0).eq([6]), "{}", lost.to_json());
    assert_eq!(split.figures(Some("server")), (Some(int(70)), int(1000 + 70), CHAIN + 70 * 8));
    assert_eq!(split.figures(Some("s")), (Some(int(30)), int(1000 + 30), CHAIN + summary + 30 * 8));
    // the same from a device that is not the next one to collect on and has no raw readings: 11 bytes, which nobody collects
    // while the place waits
    let split = Split::new("global-place-s", &graph(&[(0, "s", 7), (6, "s", 11)], true, false), &map("global_model: server\n"));
    assert_eq!(split.figures(None), (Some(int(180)), int(1000 + 180), CHAIN + summary + 180 * 8));
    assert_eq!(split.figures(Some("server")), (Some(int(70)), int(1000 + 70), CHAIN + 70 * 8));
    assert_eq!(split.figures(Some("s")), (Some(int(0)), int(1000), CHAIN + summary));
}

/// The same where the global component is the one a solve by iteration gets, which has no place of the graph.
#[test]
fn a_solves_global_component_is_lost_with_the_fastest_device() {
    let split = Split::new("global-solve", &graph(&[(0, "s", 7), (2, "a", 5)], false, true), &map("global_model: server\n"));
    let whole = split.plan("plan.json");
    assert_eq!(whole.global.as_ref().map(|g| g.device.as_str()), Some("server"), "{}", whole.to_json());
    let (input, collected, _) = split.figures(None);
    assert_eq!((input, collected), (Some(int(120)), int(1000 + 120)));
    assert!(split.plan("fallback/without-server.json").global_lost());
    assert_eq!(split.figures(Some("server")), (Some(int(120)), int(1000 + 70), CHAIN + 120 * 8));
}
