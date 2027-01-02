//! The partition plan (issue #561): canonical JSON, exchange settings per interface, network loads, reasons.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::coupling::{Kind, Reach};
use dyne_split::matching::*;
use dyne_split::plan::*;

fn chain(n: usize, upwind: bool, span2: bool) -> Demand {
    let unit = DemandUnit { field: 0, compute: 100_000, memory: 16, rate_hz: ratio(1000, 1), pin: None, group: None, sensor: None, zone: None, pos: None };
    let mut d = Demand {
        shared: vec![], sends: vec![], held: vec![], received_in_units: false, values_in_device_format: false,
        deliveries: vec![],
        units: vec![unit; n],
        edges: Default::default(),
        fields: vec![DemandField { id: 0, name: "field 0".into(), reach: Reach::Finite { hops: 1 }, iterative: false, conserved: Some("heat".into()), flux_form: false }],
    };
    let e = |src, dst, span| DemandEdge { src, dst, kind: Kind::Flux, bytes: 4, strength: ratio(1, 4), base: Some(ratio(1, 4)), factor: Some(ratio(1, 1)), raw: false, timescale_s: dyne_split::coupling::Timescale::Inf, span };
    for i in 0..n {
        for (off, span) in [(1usize, 1u32), (2, 2)] {
            if span == 2 && !span2 {
                continue;
            }
            if i + off < n {
                d.edges.push(e(i, i + off, span));
                if !upwind {
                    d.edges.push(e(i + off, i, span));
                }
            }
        }
    }
    d.edges.sort();
    d
}

fn plan(d: &Demand, s: &Supply) -> PlanFiles {
    let settings = Settings::default();
    let m = match_split(d, s, &settings).unwrap();
    build_plan(d, s, &settings, &m, &PlanOptions::default()).unwrap()
}

#[test]
fn the_plan_has_the_keys_of_the_instructions_in_order_and_is_the_same_bytes_every_time() {
    // a run in flux form: that is what keeps the heat (REQ-SP-3)
    let mut d = chain(64, false, false);
    d.fields[0].flux_form = true;
    let s = Supply::uniform(2, 20_000_000, 262_144, 2_000_000, 5_000_000);
    let a = plan(&d, &s);
    let text = a.plan.to_json();
    assert_eq!(text, plan(&d, &s).plan.to_json());
    let keys = ["\"version\":1", "\"input\":", "\"mode\":\"exact\"", "\"analysis\":", "\"parts\":", "\"interfaces\":", "\"networks\":", "\"order\":", "\"global\":null", "\"guarantees\":", "\"fallbacks\":", "\"decisions\":", "\"seed\":null"];
    let mut at = 0;
    for k in keys {
        let i = text[at..].find(k).unwrap_or_else(|| panic!("{k} missing or out of order in {text}"));
        at += i;
    }
    assert!(text.contains(r#"{"id":0,"device":"node0","units":[[0,31]],"memory_bytes":516,"compute":3200000,"solver":"classical","target":{"class":"cpu","numeric":"f64"},"artifact":"parts/part-0000.json","#), "{text}");
    assert!(text.contains(r#""kind":"flux","owner":0,"variables":1,"bytes":4,"rate_hz":"1000/1","link":["node0","node1"],"networks":["lan"],"exchange":{"halo_width":1,"period_steps":1,"per_step":1,"direction":"both","#), "{text}");
    assert!(text.contains(r#""conservation":[{"quantity":"heat","method":"shared_flux"}]"#));
    assert!(text.ends_with("}\n") && !text.contains(' ') || text.contains("\"text\""));
    // 4 bytes each way, 1000 times a second
    assert_eq!(a.plan.networks[0].load_bps, 64_000);
    assert_eq!(a.artifacts.len(), 2);
}

#[test]
fn the_exchange_settings_follow_the_equation() {
    let s = Supply::uniform(2, 20_000_000, 262_144, 2_000_000, 5_000_000);
    // neighbours both ways
    let both = plan(&chain(16, false, false), &s).plan.interfaces[0].exchange;
    assert_eq!((both.halo_width, both.direction, both.bytes_a_to_b, both.bytes_b_to_a), (1, Flow::Both, 4, 4));
    // upwind: values go one way only
    let one = plan(&chain(16, true, false), &s).plan.interfaces[0].exchange;
    assert_eq!((one.halo_width, one.direction, one.bytes_a_to_b, one.bytes_b_to_a), (1, Flow::AToB, 4, 0));
    // a stencil that reads the second neighbour: a halo two deep, two values each way
    let wide = plan(&chain(16, false, true), &s).plan.interfaces[0].exchange;
    assert_eq!((wide.halo_width, wide.direction, wide.bytes_a_to_b, wide.bytes_b_to_a, wide.form), (2, Flow::Both, 8, 8, Form::Values));
    // the same field when its run is in flux form: the owner sends one flux per cut pair of units (three), the other
    // side its two values
    let mut fluxed = chain(16, false, true);
    fluxed.fields[0].flux_form = true;
    let wide = plan(&fluxed, &s).plan.interfaces[0].exchange;
    assert_eq!((wide.bytes_a_to_b, wide.bytes_b_to_a, wide.form), (12, 8, Form::Flux));
}

#[test]
fn a_split_field_that_reaches_everywhere_gets_a_global_component_or_stops() {
    let mut d = chain(16, false, false);
    d.fields[0].reach = Reach::Global;
    d.fields[0].iterative = true;
    let s = Supply::uniform(3, 20_000_000, 262_144, 2_000_000, 5_000_000);
    let settings = Settings::default();
    let m = match_split(&d, &s, &settings).unwrap();
    let p = build_plan(&d, &s, &settings, &m, &PlanOptions::default()).unwrap().plan;
    let g = p.global.clone().unwrap();
    assert_eq!((g.summary_dimension, g.summary_per_part, g.correction_per_part, g.period_steps), (3, 2, 3, 1));
    assert_eq!(p.guarantees.equivalence_reference.as_deref(), Some("two_level_single_device"));
    assert!(matches!(p.interfaces[0].exchange.per_step, PerStep::UntilConverged { .. }));
    assert!(p.to_json().contains(r#""global":{"kind":"coarse_space","device":"node0""#));
    let no = PlanOptions { allow_global: false, ..PlanOptions::default() };
    let e = build_plan(&d, &s, &settings, &m, &no).unwrap_err();
    assert_eq!(e.code.as_str(), "E_GLOBAL_WITHOUT_COARSE");
}

/// The plan says what kind of result it is, which of the four conditions of a structure-native model hold, the
/// task, and the traffic in bytes per second (REQ-SN-1, REQ-TASK-1, REQ-TRAF-1).
#[test]
fn the_plan_records_its_kind_its_task_and_its_traffic() {
    let d = chain(64, false, false);
    let s = Supply::uniform(2, 20_000_000, 262_144, 2_000_000, 5_000_000);
    let p = plan(&d, &s).plan;
    assert_eq!((p.kind.as_str(), p.task.as_str()), ("exact_partition", "infer"));
    assert_eq!(p.structure_native, StructureNative { device_mapping: true, matching: true, neighbor_only: true, global_model: false });
    // 4 bytes each way, 1000 times a second, over the one network
    let row = TrafficRow { raw_sensor: ratio(0, 1), interface: ratio(8000, 1), summary: ratio(0, 1), sensor_input: None, centralized_baseline: ratio(0, 1) };
    assert_eq!(p.traffic, Traffic { networks: vec![("lan".to_string(), row.clone())], total: row, per_inference: None });
    let text = p.to_json();
    assert!(text.contains(r#""mode":"exact","kind":"exact_partition","structure_native":{"device_mapping":true,"matching":true,"neighbor_only":true,"global_model":false},"task":"infer","#), "{text}");
    assert!(text.contains(r#""traffic":{"networks":[{"id":"lan","raw_sensor":"0/1","interface":"8000/1","summary":"0/1","centralized_baseline":"0/1"}],"total":{"raw_sensor":"0/1","interface":"8000/1","summary":"0/1","centralized_baseline":"0/1"}},"order":"#), "{text}");
    // one exchange per step: the fields are not computed one after the other
    assert!(p.rounds == 1 && text.contains(r#""rounds":1,"global":null"#), "{text}");
    assert_eq!(PartitionPlan::from_json(&text).unwrap(), p);
    p.verify(&d).unwrap();
    let mut wrong = p.clone();
    wrong.kind = "structure_native".to_string();
    assert_eq!(wrong.verify(&d).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    let train = build_plan(&d, &s, &Settings::default(), &match_split(&d, &s, &Settings::default()).unwrap(), &PlanOptions { task: "train".to_string(), ..PlanOptions::default() }).unwrap().plan;
    assert_eq!(train.task, "train");

    // with a global component all four conditions hold; its summaries and corrections are counted apart
    let mut g = chain(16, false, false);
    g.fields[0].reach = Reach::Global;
    g.fields[0].iterative = true;
    let s3 = Supply::uniform(3, 20_000_000, 262_144, 2_000_000, 5_000_000);
    let p = plan(&g, &s3).plan;
    assert_eq!(p.kind, "structure_native");
    assert!(p.structure_native.global_model);
    let gl = p.global.clone().unwrap();
    // two parts are not on the global component's device: 2 numbers up and 3 back, each step
    assert_eq!(gl.bytes_per_part, 5 * 8, "a summary of 2 numbers and a correction of 3");
    assert_eq!(p.traffic.total.summary, ratio(2 * gl.bytes_per_part as u128 * 1000, 1));
    assert!(p.structure_native.neighbor_only);
    p.verify(&g).unwrap();
    // the same with a third device between the two parts: they are no neighbours (REQ-SN-2)
    let line = "version: 1\nnetworks:\n  - {id: ab, kind: wired, devices: [a, b]}\n  - {id: bc, kind: wired, devices: [b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n";
    let line = dyne_split::device_map::DeviceMapInput::from_yaml(line).unwrap();
    let line = Supply::from_device_graph(&line.resource().unwrap().graph());
    let mut apart = g.clone();
    for (i, u) in apart.units.iter_mut().enumerate() {
        u.pin = Some(if i < 8 { "a" } else { "c" }.to_string());
    }
    let p = plan(&apart, &line).plan;
    assert_eq!((p.interfaces.len(), p.interfaces[0].link.len(), p.interfaces[0].networks.len()), (1, 3, 2));
    assert_eq!(p.structure_native, StructureNative { device_mapping: true, matching: true, neighbor_only: false, global_model: true });
    assert_eq!(p.kind, "distributed");
    p.verify(&apart).unwrap();

    // a sensor's raw data stays on its device; one device alone would have to be sent all of it
    let mut r = chain(8, false, false);
    r.edges.edit(|e| {
        if (e.src, e.dst) == (0, 1) {
            e.raw = true;
            e.bytes = 100;
        }
    });
    r.units[0].pin = Some("node0".to_string());
    let mut fast = Supply::uniform(2, 20_000_000, 262_144, 2_000_000, 5_000_000);
    fast.devices[1].flops *= 2;
    let p = plan(&r, &fast).plan;
    assert_eq!(p.traffic.total.raw_sensor, ratio(0, 1));
    assert_eq!(p.traffic.total.centralized_baseline, ratio(100_000, 1));
    assert_eq!(p.traffic.networks[0].1.centralized_baseline, ratio(100_000, 1));
}

/// Every part says what it is generated for; a plan for training says which guarantee holds; a run on fixed-point
/// devices records its bound; the sharing of a network's bandwidth is a setting (REQ-MAP-3, REQ-TASK-3, REQ-MAP-7).
#[test]
fn the_plan_records_targets_the_training_guarantee_and_the_fixed_point_bound() {
    use dyne_split::device_map::Numeric;
    let d = chain(64, false, false);
    let mut s = Supply::uniform(2, 20_000_000, 262_144, 2_000_000, 5_000_000);
    s.devices[0].numeric = Numeric::Fixed { int_bits: 15, frac_bits: 16 };
    s.devices[1].numeric = Numeric::Fixed { int_bits: 7, frac_bits: 24 };
    let settings = Settings::default();
    let m = match_split(&d, &s, &settings).unwrap();
    let plain = build_plan(&d, &s, &settings, &m, &PlanOptions::default()).unwrap().plan;
    assert_eq!(plain.parts[0].target, ("cpu".to_string(), "q15.16".to_string()));
    assert_eq!(plain.parts[1].target, ("cpu".to_string(), "q7.24".to_string()));
    assert_eq!((plain.guarantees.training.clone(), plain.guarantees.fixed_point.clone()), (None, None));
    assert!(!plain.to_json().contains("\"training\"") && !plain.to_json().contains("fixed_point"));
    // 300 steps of 5 operations in q15.16: 1500 * 2^-17
    let o = PlanOptions { fixed_point_run: Some((300, 5, ratio(4, 1))), fixed_point_bound: Some(ratio(1, 50)), task: "train".to_string(), ..PlanOptions::default() };
    let p = build_plan(&d, &s, &settings, &m, &o).unwrap().plan;
    let f = p.guarantees.fixed_point.clone().unwrap();
    assert_eq!((f.format.as_str(), f.steps, f.operations, f.bound_guide, f.magnitude), ("q15.16", 300, 5, ratio(1500, 1 << 17), ratio(4, 1)));
    assert_eq!(p.guarantees.training.as_deref(), Some("bit_exact"));
    assert_eq!(f.bound, Some(ratio(1, 50)));
    let (now, guide) = (r#""bound":"1/50","bound_guide":"375/32768","magnitude":"4/1""#, r#""bound":"375/32768","magnitude":"4/1""#);
    assert!(p.to_json().contains(now), "{}", p.to_json());
    assert_eq!(PartitionPlan::from_json(&p.to_json()).unwrap(), p);
    // a plan of before 2026-12-29 is read as what it says: its `bound` was the guide value
    let old = p.to_json().replace(now, &format!(r#"{guide},"bound_worked_out":"1/50""#));
    assert_eq!(PartitionPlan::from_json(&old).unwrap(), p);
    let mut without = p.clone();
    without.guarantees.fixed_point.as_mut().unwrap().bound = None;
    assert!(without.to_json().contains(r#""bound":null,"bound_guide""#));
    for text in [without.to_json(), p.to_json().replace(now, guide)] {
        assert_eq!(PartitionPlan::from_json(&text).unwrap(), without);
    }
    // a guide value without the entry `bound` is neither form
    assert!(PartitionPlan::from_json(&p.to_json().replace(r#""bound":"1/50","#, "")).is_err());
    // a floating-point model keeps its own type on every device
    let o = PlanOptions { model_dtype: Some(Numeric::F32), fixed_point_run: Some((300, 5, ratio(4, 1))), train_guarantee: Some("deterministic".to_string()), task: "train".to_string(), ..PlanOptions::default() };
    let p = build_plan(&d, &s, &settings, &m, &o).unwrap().plan;
    assert!(p.parts.iter().all(|x| x.target.1 == "f32"));
    assert_eq!((p.guarantees.fixed_point.clone(), p.guarantees.training.as_deref()), (None, Some("deterministic")));

    let mut shared = Settings::default();
    let before = shared.canonical();
    shared.set("sharing", "wired=shared").unwrap();
    assert!(shared.canonical().contains("\"sharing\":\"wired=shared,wireless=shared\"") && !before.contains("sharing"));
    assert!(shared.set("sharing", "wired=sometimes").is_err());
}

/// An interface says how long one exchange is on the way: the latency and the transfer time of every network it
/// passes (REQ-MAP-2).
#[test]
fn an_interface_records_its_latency_and_transfer_time() {
    let d = chain(64, false, false);
    // 2 Mbit/s and 5 ms: 4 bytes each way are 64 bits
    let s = Supply::uniform(2, 20_000_000, 262_144, 2_000_000, 5_000_000);
    let p = plan(&d, &s).plan;
    assert_eq!((p.interfaces[0].latency_s, p.interfaces[0].transfer_s), (ratio(5, 1000), ratio(64, 2_000_000)));
    let text = p.to_json();
    assert!(text.contains(r#""latency_s":"1/200","transfer_s":"1/31250""#), "{text}");
    assert_eq!(PartitionPlan::from_json(&text).unwrap(), p);
}

/// parts = auto in realtime mode ends on one device because every edge is too fast for the latency: the plan
/// says so, with the time scale and the latency (REQ-SP-2, REQ-SP-8).
#[test]
fn the_plan_says_why_a_split_over_more_devices_was_not_possible() {
    let mut d = chain(8, false, false);
    d.edges.edit(|e| e.timescale_s = dyne_split::coupling::Timescale::Seconds(ratio(1, 100)));
    for u in d.units.iter_mut() {
        u.compute = 1000;
    }
    // 5 ms between the devices: ten times that is more than the edges' 10 ms
    let s = Supply::uniform(2, 20_000_000, 262_144, 2_000_000, 5_000_000);
    let settings = Settings { mode: Mode::Realtime, parts: Parts::Auto, ..Settings::default() };
    let m = match_split(&d, &s, &settings).unwrap();
    let p = build_plan(&d, &s, &settings, &m, &PlanOptions::default()).unwrap().plan;
    assert_eq!(p.parts.len(), 1);
    // the tolerance the run is checked against: 1e-5, or 1e-3 when a part runs in fixed point
    assert_eq!(p.guarantees.equivalence_tolerance, Some(ratio(1, 100_000)));
    let mut fixed = s.clone();
    fixed.devices[0].numeric = dyne_split::device_map::Numeric::Fixed { int_bits: 15, frac_bits: 16 };
    let q = build_plan(&d, &fixed, &settings, &match_split(&d, &fixed, &settings).unwrap(), &PlanOptions::default()).unwrap().plan;
    assert_eq!(q.guarantees.equivalence_tolerance, Some(ratio(1, 1000)));
    let why = p.decisions.iter().find(|x| x.rule == "REQ-SP-2").expect("a decision about the latency rule");
    let get = |k: &str| why.evidence.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    assert_eq!((get("code"), get("timescale_s"), get("latency_s")), (Some("E_INFEASIBLE_LATENCY"), Some("\"1/100\""), Some("\"1/200\"")));
}

/// In realtime mode the exchange with a global component counts against the networks' capacity too: the component
/// goes to a device whose networks can carry it, and without one the split stops.
#[test]
fn the_exchange_with_a_global_component_must_fit_the_networks() {
    use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Timescale, Unit};
    use dyne_split::device_map::DeviceMapInput;
    let one = Ratio::from_int(1);
    let slow = Timescale::Seconds(Ratio::from_int(100));
    // two units on a and b, and a global unit that reads both: 1000 bytes from each, once a second, 8000 bit/s each
    let units = (0..3u64).map(|u| {
        let mut x = Unit::new(u, u32::from(u == 2), 10, 10, one);
        x.pin = [Some("a"), Some("b"), None][u as usize].map(str::to_string);
        x
    });
    let mut global = Field::new(1, Reach::Global);
    global.role = FieldRole::Global;
    let couplings = vec![Coupling::new(0, 2, one, slow, Kind::Info, 1000), Coupling::new(1, 2, one, slow, Kind::Info, 1000)];
    let graph = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 }), global], units.collect(), couplings).unwrap();
    let split = |radio: u64, wire: u64| {
        let y = format!("version: 1\nnetworks:\n  - {{id: radio, kind: wireless, bandwidth_bps: {radio}, latency_s: 0.001, devices: [a, b, c]}}\n  - {{id: wire, kind: wired, bandwidth_bps: {wire}, latency_s: 0.002, devices: [a, b]}}\ndevices:\n  - {{id: a, class: cpu}}\n  - {{id: b, class: cpu}}\n  - {{id: c, class: cpu, flops: 900000000000}}\n");
        let settings = Settings { mode: Mode::Realtime, parts: Parts::Auto, ..Settings::default() };
        partition_graph(&graph, &DeviceMapInput::from_yaml(&y).unwrap(), &settings, &Provenance::direct(), &PlanOptions::default())
    };
    // the radio carries both parts' summaries to c: 16 000 bit/s
    let p = split(16_000, 1_000_000).unwrap_or_else(|e| panic!("{}", e.to_json())).plan;
    let load = |p: &PartitionPlan| p.networks.iter().map(|n| n.load_bps).collect::<Vec<_>>();
    assert!(p.networks.iter().all(|n| n.load_bps <= n.capacity_bps), "{:?} on {}", load(&p), p.global.unwrap().device);
    // one bit less: no device c, but a or b, which get one summary
    let p = split(15_999, 1_000_000).unwrap_or_else(|e| panic!("{}", e.to_json())).plan;
    assert_ne!(p.global.as_ref().unwrap().device, "c");
    assert_eq!(load(&p).iter().sum::<u64>(), 8000);
    // neither network carries even one
    let e = split(7_999, 7_999).unwrap_err();
    assert_eq!(e.code.as_str(), "E_INFEASIBLE_BANDWIDTH", "{}", e.to_json());
    assert!(e.to_json().contains("global_device"), "{}", e.to_json());
}
