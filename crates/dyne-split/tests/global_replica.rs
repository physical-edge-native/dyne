//! A second device that gets every part's summary, so that it can go on with the global component (issue #561,
//! REQ-HEAL-4): what the plan states and counts for it, what it refuses, and what `dyne verify` checks.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::commands::{main, verify};
use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::matching::{Mode, Settings};
use dyne_split::plan::{partition_graph, Partitioned, PartitionPlan, PlanOptions, Provenance};
use dyne_split::rational::Rational;
use dyne_split::realtime_run::{run_graph_realtime_with_global, SummaryWay};
use dyne_split::replica::add_global_replica;
use dyne_split::sha256::sha256_hex;
use dyne_split::traffic::{graph_traffic, measured_traffic_at, step_rate, RunCounts};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

/// Units 0, 1 and 2 on the boards a, b and c, 10 times a second, and a global unit that reads 16, 24 and 32 bytes
/// and gives each 8. Board d is free and has `room` bytes; the network d is on carries `bps`.
fn graph_split(room: u64, bps: u64, kind: &str) -> Partitioned {
    let mut units: Vec<Unit> = (0..3).map(|u| Unit::new(u, 0, 1000, 100, r(10, 1))).collect();
    for (u, unit) in units.iter_mut().enumerate() {
        unit.pin = Some(["a", "b", "c"][u].to_string());
    }
    units.push(Unit::new(3, 1, 1000, 500, r(10, 1)));
    let mut couplings = Vec::new();
    for u in 0..3u64 {
        couplings.push(Coupling::new(u, 3, Rational::ONE, Timescale::Seconds(r(10, 1)), Kind::Info, 16 + 8 * u));
        couplings.push(Coupling::new(3, u, Rational::ONE, Timescale::Seconds(r(10, 1)), Kind::Info, 8));
    }
    let mut global = Field::new(1, Reach::Global);
    global.role = FieldRole::Global;
    let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 }), global], units, couplings).unwrap();
    let y = format!(
        "version: 1\nnetworks:\n  - {{id: near, kind: wired, latency_s: 0.001, devices: [a, b, c]}}\n  - {{id: far, kind: {kind}, bandwidth_bps: {bps}, latency_s: 0.004, devices: [c, d]}}\ndevices:\n  - {{id: a, class: cpu}}\n  - {{id: b, class: cpu}}\n  - {{id: c, class: cpu}}\n  - {{id: d, class: cpu, memory_bytes: {room}}}\n"
    );
    let settings = Settings { mode: Mode::Realtime, ..Settings::default() };
    partition_graph(&graph, &DeviceMapInput::from_yaml(&y).unwrap(), &settings, &Provenance::direct(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

#[test]
fn the_replica_of_a_global_field_gets_every_summary_and_the_plan_counts_it() {
    let settings = Settings { mode: Mode::Realtime, ..Settings::default() };
    let before = graph_split(1_000_000, 1_000_000, "wired");
    assert!(!before.plan.to_json().contains("replica"));
    let mut p = before.clone();
    add_global_replica(&mut p, "d", &settings).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let g = p.plan.global.as_ref().unwrap();
    let replica = g.replica.as_ref().unwrap();
    assert_eq!(replica.device, "d");
    let ways: Vec<Vec<&str>> = replica.links.iter().map(|l| l.iter().map(String::as_str).collect()).collect();
    assert_eq!(ways, [vec!["a", "c", "d"], vec!["b", "c", "d"], vec!["c", "d"]]);
    // the summaries alone, ten times a second: 16 and 24 bytes over both networks, 32 over the last
    let more = |id: &str| {
        let row = |p: &Partitioned| p.plan.traffic.networks.iter().find(|(n, _)| n == id).unwrap().1.summary;
        row(&p).checked_sub(row(&before)).unwrap()
    };
    assert_eq!((more("near"), more("far")), (r(400, 1), r(720, 1)));
    assert_eq!(p.plan.traffic.total.summary.checked_sub(before.plan.traffic.total.summary).unwrap(), r(720, 1));
    let load = |p: &Partitioned| p.plan.networks.iter().map(|n| n.load_bps).collect::<Vec<_>>();
    assert_eq!(load(&p).iter().zip(load(&before)).map(|(a, b)| a - b).collect::<Vec<_>>(), [5760, 3200], "the networks are in the order of their identifiers: far, near");
    // written and read back
    let text = p.plan.to_json();
    assert!(text.contains(r#""replica":{"device":"d","links":[["a","c","d"],["b","c","d"],["c","d"]]}"#), "{text}");
    assert_eq!(PartitionPlan::from_json(&text).unwrap(), p.plan);
    // a run's traffic counts the second summaries too
    let run = run_graph_realtime_with_global(&p.plan, &p.demand, 12, &|_, s| Some(s), &|_: usize, _: SummaryWay, s| Some(s)).unwrap();
    assert_eq!(graph_traffic(&p.plan, &run, &p.supply, step_rate(&p.demand)).unwrap(), p.plan.traffic);
}

#[test]
fn a_replica_that_does_not_fit_is_refused_and_the_split_stays_as_it_was() {
    let settings = Settings { mode: Mode::Realtime, ..Settings::default() };
    let refused = |p: Partitioned, device: &str| {
        let mut after = p.clone();
        let e = add_global_replica(&mut after, device, &settings).unwrap_err();
        assert_eq!(after.plan, p.plan);
        e.code.as_str().to_string()
    };
    // the component's unit needs 500 bytes, and the summaries 5760 bit/s
    assert_eq!(refused(graph_split(499, 1_000_000, "wired"), "d"), "E_INFEASIBLE_MEMORY");
    assert_eq!(refused(graph_split(1_000_000, 5_759, "wireless"), "d"), "E_INFEASIBLE_BANDWIDTH");
    // on a wired network every pair has the bandwidth: the largest summary is 2560 bit/s
    assert_eq!(refused(graph_split(1_000_000, 2_559, "wired"), "d"), "E_INFEASIBLE_BANDWIDTH");
    for (kind, bps) in [("wireless", 5_760), ("wired", 2_560)] {
        add_global_replica(&mut graph_split(1_000_000, bps, kind), "d", &settings).unwrap_or_else(|e| panic!("{}", e.to_json()));
    }
    let p = graph_split(1_000_000, 1_000_000, "wired");
    let own = p.plan.global.as_ref().unwrap().device.clone();
    assert_eq!(refused(p.clone(), &own), "E_PLAN_INVALID");
    assert_eq!(refused(p.clone(), "nowhere"), "E_PLAN_INVALID");
    let mut twice = p.clone();
    add_global_replica(&mut twice, "d", &settings).unwrap();
    assert_eq!(refused(twice, "d"), "E_PLAN_INVALID");
    let mut without = p;
    without.plan.global = None;
    assert_eq!(refused(without, "d"), "E_PLAN_INVALID");
}

const POISSON: &str = "[problem]\nkind = \"poisson\"\ngrid = [10, 10]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n";
const DEVICES: &str = "version: 1\nnetworks:\n  - {id: n, kind: wired, bandwidth_bps: 1000000000, latency_s: 0.001, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu, flops: 1000000}\n  - {id: b, class: cpu, flops: 1000000}\n  - {id: c, class: cpu, flops: 1000000}\n";

#[test]
fn the_replica_of_a_coarse_component_is_stated_in_the_plan_and_the_parts_and_verified() {
    let dir = std::env::temp_dir().join(format!("dyne-global-replica-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("p.toml"), POISSON).unwrap();
    std::fs::write(dir.join("device.yaml"), DEVICES).unwrap();
    let path = |x: &str| dir.join(x).to_str().unwrap().to_string();
    main(&["partition".to_string(), path("p.toml"), "--devices".to_string(), path("device.yaml"), "-o".to_string(), path("out")]).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let out = dir.join("out");
    verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));

    // the same split in memory, with a replica, takes the directory's place
    let file = dyne_split::problem_file::parse(POISSON).unwrap();
    let map = DeviceMapInput::from_yaml(DEVICES).unwrap();
    let mut p = dyne_split::plan::partition_instance(&file.template(), &file.instance, &map, &Settings::default(), &PlanOptions::default()).unwrap();
    let first = p.plan.global.as_ref().unwrap().device.clone();
    let second = ["a", "b", "c"].into_iter().find(|d| *d != first).unwrap();
    let np = p.plan.parts.len() as u64;
    let plain = p.plan.clone();
    add_global_replica(&mut p, second, &Settings::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    // two numbers of 8 bytes from each of the other parts, once per step
    let more = p.plan.traffic.total.summary.checked_sub(plain.traffic.total.summary).unwrap();
    assert_eq!(more, step_rate(&p.demand).checked_mul(r((np as u128 - 1) * 16, 1)).unwrap());
    for (path, text) in &p.artifacts {
        let part = p.plan.parts.iter().find(|x| x.artifact.as_ref() == Some(path)).unwrap();
        assert!(text.ends_with(&format!("\"replica\":\"{second}\"}}}}\n")), "{text}");
        dyne_split::json::parse(text.trim_end()).unwrap();
        assert_eq!(part.artifact_sha256.as_deref(), Some(sha256_hex(text.as_bytes()).as_str()));
    }
    // a run that sends every summary twice has the plan's traffic
    let table = p.plan.exchange_table(&p.demand).unwrap();
    let mut counts = RunCounts { steps: 5, measured: &[], summaries: 5 * np, corrections: 5 * np };
    let t = measured_traffic_at(&p.plan, &counts, step_rate(&p.demand)).unwrap();
    assert_eq!(t.total.summary, p.plan.traffic.total.summary);
    assert_eq!(t.networks[0].1.summary, p.plan.traffic.networks[0].1.summary);
    counts.summaries = 0;
    assert!(measured_traffic_at(&p.plan, &counts, step_rate(&p.demand)).unwrap().total.summary < t.total.summary);
    assert!(!table.flows.is_empty());

    // `dyne verify` on the directory's plan with the replica put in, then with one thing wrong
    let plan_file = out.join("plan.json");
    let given = PartitionPlan::from_json(&std::fs::read_to_string(&plan_file).unwrap()).unwrap();
    let write = |plan: &PartitionPlan| std::fs::write(&plan_file, plan.to_json()).unwrap();
    let mut good = given.clone();
    good.global = p.plan.global.clone();
    good.traffic = p.plan.traffic.clone();
    good.networks = p.plan.networks.clone();
    // (the parts' descriptions name the replica too)
    good.parts = p.plan.parts.clone();
    for (path, text) in &p.artifacts {
        std::fs::write(out.join(path), text).unwrap();
    }
    write(&good);
    verify(&out).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let rule = |change: &dyn Fn(&mut PartitionPlan)| {
        let mut wrong = good.clone();
        change(&mut wrong);
        write(&wrong);
        let json = verify(&out).unwrap_err().to_json();
        json.split("\"rule\":\"").nth(1).unwrap_or_else(|| panic!("no rule in {json}")).split('"').next().unwrap().to_string()
    };
    assert_eq!(rule(&|p| p.traffic = plain.traffic.clone()), "REQ-TRAF-1");
    assert_eq!(rule(&|p| p.networks = plain.networks.clone()), "REQ-MAP-7");
    assert_eq!(rule(&|p| p.global.as_mut().unwrap().replica = None), "REQ-TRAF-1");
    assert_eq!(rule(&|p| p.global.as_mut().unwrap().replica.as_mut().unwrap().links[0].clear()), "REQ-MAP-2");
    assert_eq!(rule(&|p| p.global.as_mut().unwrap().replica.as_mut().unwrap().device = first.clone()), "REQ-HEAL-4");
    assert_eq!(rule(&|p| p.global.as_mut().unwrap().replica.as_mut().unwrap().device = "nowhere".to_string()), "REQ-MAP-1");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A part on the replica's own device sends its copy over no network, and one on the component's own device sends
/// only the copy: the plan and the count of a run agree.
#[test]
fn a_part_on_the_replicas_device_sends_nothing_over_a_network() {
    let before = graph_split(1_000_000, 1_000_000, "wired");
    let own = before.plan.global.as_ref().unwrap().device.clone();
    let mut counted = 0;
    for part in &before.plan.parts {
        if part.device == own {
            continue;
        }
        let mut p = before.clone();
        add_global_replica(&mut p, &part.device, &Settings { mode: Mode::Realtime, ..Settings::default() }).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let links = &p.plan.global.as_ref().unwrap().replica.as_ref().unwrap().links;
        assert_eq!(links[part.id], [part.device.clone()]);
        // every part's summary but this one's, ten times a second
        let summaries: u128 = before.plan.parts.iter().filter(|x| x.id != part.id).map(|x| 16 + 8 * x.units[0].0 as u128).sum();
        assert_eq!(p.plan.traffic.total.summary.checked_sub(before.plan.traffic.total.summary).unwrap(), r(10 * summaries, 1));
        let run = run_graph_realtime_with_global(&p.plan, &p.demand, 12, &|_, s| Some(s), &|_: usize, _: SummaryWay, s| Some(s)).unwrap();
        assert_eq!(graph_traffic(&p.plan, &run, &p.supply, step_rate(&p.demand)).unwrap(), p.plan.traffic);
        counted += 1;
    }
    assert!(counted >= 2);
}
