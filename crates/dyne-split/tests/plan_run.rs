//! The runtime follows the exchange settings of the partition plan (issue #561, REQ-EXC-2): the halo width, the
//! period and the direction are read from the plan, the result equals the single-device run bit for bit, and the
//! bytes and exchanges measured per interface and direction equal what the plan says.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::coupling::{Kind, Reach};
use dyne_split::exec::{run_table, run_table_single, ExecError, VertexModel};
use dyne_split::matching::*;
use dyne_split::plan::*;

/// Every unit relaxes towards each of its inputs: `u += c * (input - u)`, in input order.
struct Relax<'a> {
    problem: &'a dyne_split::Problem,
}

impl VertexModel for Relax<'_> {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        ((v * 37 + 11) % 101) as f64 * 0.37
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, _step: u64, own: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let mut x = *own;
        for &u in &self.problem.inputs[v] {
            x += 0.07 * (input(u) - *own);
        }
        x
    }
}

fn unit(field: usize, rate: u128) -> DemandUnit {
    DemandUnit { field, compute: 100_000, memory: 16, rate_hz: ratio(rate, 1), pin: None, group: None, sensor: None, zone: None, pos: None }
}

fn field(name: &str) -> DemandField {
    DemandField { id: 0, name: name.into(), reach: Reach::Finite { hops: 1 }, iterative: false, conserved: None, flux_form: false }
}

fn edge(src: usize, dst: usize, kind: Kind, span: u32) -> DemandEdge {
    DemandEdge { src, dst, kind, bytes: 8, strength: ratio(7, 100), base: None, factor: None, raw: false, timescale_s: dyne_split::coupling::Timescale::Inf, span }
}

fn chain(n: usize, upwind: bool, wide: bool) -> Demand {
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: vec![unit(0, 1000); n], edges: Default::default(), fields: vec![field("field 0")] };
    for i in 0..n {
        for (off, span) in [(1usize, 1u32), (2, 2)] {
            if (span == 2 && !wide) || i + off >= n {
                continue;
            }
            d.edges.push(edge(i, i + off, Kind::Flux, span));
            if !upwind {
                d.edges.push(edge(i + off, i, Kind::Flux, span));
            }
        }
    }
    d.edges.sort();
    d
}

fn wired(n: usize) -> Supply {
    Supply::uniform(n, 20_000_000, 1 << 20, 100_000_000, 1_000_000)
}

fn make(d: &Demand, s: &Supply) -> PartitionPlan {
    let settings = Settings::default();
    let m = match_split(d, s, &settings).unwrap();
    build_plan(d, s, &settings, &m, &PlanOptions::default()).unwrap().plan
}

/// Runs the plan, checks bit-exactness against one device and the measured exchange against the plan; returns the
/// measurement as `(from, to, values per exchange, bytes per exchange, exchanges)`.
fn run_and_check(d: &Demand, plan: &PartitionPlan, steps: u64) -> Vec<(usize, usize, u64, u64, u64)> {
    let problem = d.problem();
    let model = Relax { problem: &problem };
    let table = plan.exchange_table(d).unwrap();
    let split = run_table(&problem, &table, &model, steps).unwrap();
    let single = run_table_single(&problem, &table, &model, steps).unwrap();
    assert!(split.run.values.iter().zip(&single.values).all(|(a, b)| a.to_bits() == b.to_bits()), "not bit-exact");
    // one thread per device gives the same values and the same measurement
    let threads = dyne_split::threads::run_threads_table(&problem, &table, &model, steps).unwrap();
    assert!(threads.run.values.iter().zip(&single.values).all(|(a, b)| a.to_bits() == b.to_bits()), "threads not bit-exact");
    assert_eq!(threads.measured, split.measured);
    assert_eq!(threads.run.bytes_per_step, split.run.bytes_per_step);
    // ... and so does a virtual network that loses, delays and reorders messages
    let net = dyne_split::netrun::NetOptions::new(0.2, 800, 600);
    let (lossy, sent) = dyne_split::netrun::run_virtnet_table(&problem, &table, &model, steps, &net).unwrap();
    assert!(lossy.run.values.iter().zip(&single.values).all(|(a, b)| a.to_bits() == b.to_bits()), "virtual network not bit-exact");
    assert_eq!(sent, split.measured);
    assert_eq!(lossy.run.bytes_per_step, split.run.bytes_per_step);
    // this model exchanges values; on a flux interface the plan's bytes are the flux form's (a flux per cut face
    // from the owner), so there the values the plan's halo and direction select are what is compared
    let mut expected = plan.expected_exchange(d, &table, steps);
    for (e, f) in expected.iter_mut().zip(&table.flows) {
        if plan.interfaces[f.interface].exchange.form == Form::Flux {
            e.3 = table.flow_bytes(&problem, f);
        }
    }
    let got: Vec<_> = split.measured.iter().map(|m| (m.interface, m.from, m.to, m.bytes_per_exchange, m.exchanges)).collect();
    assert_eq!(got, expected, "measured exchange differs from the plan");
    split.measured.iter().map(|m| (m.from, m.to, m.values_per_exchange, m.bytes_per_exchange, m.exchanges)).collect()
}

#[test]
fn neighbours_both_ways_one_way_and_a_wide_stencil() {
    let s = wired(2);
    let d = chain(32, false, false);
    assert_eq!(run_and_check(&d, &make(&d, &s), 50), [(0, 1, 1, 8, 50), (1, 0, 1, 8, 50)]);
    let d = chain(32, true, false);
    let up = make(&d, &s);
    assert_eq!(up.part_order, [(0, 1)]);
    assert!(up.to_json().contains(r#""order":[{"kind":"parts","first":0,"then":1}]"#));
    assert_eq!(PartitionPlan::from_json(&up.to_json()).unwrap(), up);
    assert_eq!(run_and_check(&d, &up, 50), [(0, 1, 1, 8, 50)]);
    // the both-ways exchange prepared for a flow that turns round: the planned value down, one value back
    assert_eq!(up.interfaces[0].if_reversed, Some(dyne_split::plan::Prepared { units_a_to_b: vec![(15, 15)], units_b_to_a: vec![(16, 16)], bytes_a_to_b: 8, bytes_b_to_a: 8 }));
    assert!(up.to_json().contains(r#""if_reversed":{"direction":"both","bytes_a_to_b":8,"bytes_b_to_a":8,"units_a_to_b":[[15,15]],"units_b_to_a":[[16,16]]}"#));
    let both = up.exchange_table_both_ways(&d).unwrap();
    assert_eq!(both.flows.iter().map(|f| (f.from, f.to, f.units.clone())).collect::<Vec<_>>(), [(0, 1, vec![15]), (1, 0, vec![16])]);
    // a training step's traffic recorded on the interface
    let mut trained = up.clone();
    trained.set_training(&[(0, 1, 32, 64)]).unwrap();
    assert_eq!((trained.interfaces[0].training, trained.interfaces[0].bytes, trained.interfaces[0].exchange.direction), (Some((32, 64)), 96, Flow::Both));
    assert!(trained.to_json().contains(r#""forward_bytes":32,"backward_bytes":64"#));
    assert_eq!(PartitionPlan::from_json(&trained.to_json()).unwrap(), trained);
    // a ring whose values go round one way: the one-way interfaces form a cycle, so no order of parts
    let mut ring = chain(12, true, false);
    ring.edges.push(edge(11, 0, Kind::Flux, 1));
    ring.edges.sort();
    let round = make(&ring, &wired(3));
    assert!(round.interfaces.len() == 3 && round.interfaces.iter().all(|i| i.exchange.direction != Flow::Both));
    assert!(round.part_order.is_empty());
    let d = chain(32, false, true);
    assert_eq!(run_and_check(&d, &make(&d, &s), 50), [(0, 1, 2, 16, 50), (1, 0, 2, 16, 50)]);
    // four parts
    let d = chain(64, false, true);
    let plan = make(&d, &wired(4));
    // this plan's exchange is the one the boards' solver has fixed, so its parts can go to the boards as a split
    assert_eq!(plan.board_split(&d).unwrap().device, plan.part_of_units(64).unwrap());
    assert_eq!(plan.interfaces.len(), 3);
    assert_eq!(run_and_check(&d, &plan, 40).len(), 6);
}

/// A slow field (updated every fourth step) feeds a fast one, unit by unit, and nothing comes back.
fn one_way_pair(n: usize, pinned: bool) -> Demand {
    let mut units = vec![unit(0, 250); n];
    units.extend(vec![unit(1, 1000); n]);
    if pinned {
        units[..n].iter_mut().for_each(|u| u.pin = Some("node0".into()));
        units[n..].iter_mut().for_each(|u| u.pin = Some("node1".into()));
    }
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units, edges: Default::default(), fields: vec![field("field 0"), DemandField { id: 1, ..field("field 1") }] };
    for i in 0..n {
        d.edges.push(edge(i, n + i, Kind::Info, 1));
        if i + 1 < n {
            for base in [0, n] {
                d.edges.push(edge(base + i, base + i + 1, Kind::Flux, 1));
                d.edges.push(edge(base + i + 1, base + i, Kind::Flux, 1));
            }
        }
    }
    d.edges.sort();
    d
}

#[test]
fn a_slow_field_feeding_a_fast_one_is_exchanged_at_the_slow_fields_interval_one_way() {
    let d = one_way_pair(8, true);
    let plan = make(&d, &wired(2));
    assert_eq!(plan.order, [(0, 1)]);
    let x = plan.interfaces[0].exchange;
    assert_eq!((x.period_steps, x.direction, x.halo_width, x.per_step), (4, Flow::AToB, 1, PerStep::Times(1)));
    // 8 values every fourth step, one way: 10 exchanges in 40 steps
    assert_eq!(run_and_check(&d, &plan, 40), [(0, 1, 8, 64, 10)]);
    // ... which the boards' solver cannot follow: it says so
    assert_eq!(plan.board_split(&d).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    // the same model unpinned: both fields are cut the same way, the slow field's own interface rides along
    let d = one_way_pair(8, false);
    let plan = make(&d, &wired(2));
    let sent = run_and_check(&d, &plan, 40);
    // the slow field's values and the fast field's cross in exchanges of their own: every fourth step and every step
    let table = plan.exchange_table(&d).unwrap();
    assert!(table.flows.iter().all(|f| f.units.iter().all(|&u| (u < 8) == (f.units[0] < 8))), "one field per exchange");
    assert!(table.flows.iter().any(|f| f.units[0] < 8 && f.period_steps == 4));
    assert!(table.flows.iter().any(|f| f.units[0] >= 8 && f.period_steps == 1));
    assert!(sent.iter().any(|m| m.4 == 10) && sent.iter().any(|m| m.4 == 40));
    assert!(plan.to_json().contains(r#""field_periods":[{"from_field":0,"to_field":0,"period_steps":4}"#), "{}", plan.to_json());
    assert_eq!(PartitionPlan::from_json(&plan.to_json()).unwrap(), plan);
}

#[test]
fn a_plan_that_contradicts_the_graph_is_refused_and_the_runtime_sends_nothing_the_table_omits() {
    let s = wired(2);
    let d = chain(32, false, true);
    let good = make(&d, &s);
    good.verify(&d).unwrap();
    // a halo narrower than the stencil
    let mut bad = good.clone();
    bad.interfaces[0].exchange.halo_width = 1;
    let e = bad.verify(&d).unwrap_err();
    assert_eq!(e.code.as_str(), "E_PLAN_INVALID");
    assert!(e.message.contains("halo") || e.to_json().contains("halo_width"), "{}", e.to_json());
    assert!(e.details.to_json().contains("REQ-EXC-1") && e.details.to_json().contains("interfaces[0]"), "{}", e.to_json());
    // units of one group in two parts
    let mut grouped = chain(32, false, false);
    grouped.units[15].group = Some(9);
    grouped.units[16].group = Some(9);
    let kept = make(&grouped, &s);
    kept.verify(&grouped).unwrap();
    let mut cut = kept.clone();
    cut.parts[0].units = vec![(0, 15)];
    cut.parts[1].units = vec![(16, 31)];
    let e2 = cut.verify(&grouped).unwrap_err();
    assert_eq!(e2.code.as_str(), "E_PLAN_INVALID");
    assert!(e2.details.to_json().contains("REQ-SP-1"), "{}", e2.to_json());
    // one way although edges go both ways
    let mut bad = good.clone();
    bad.interfaces[0].exchange.direction = Flow::AToB;
    assert_eq!(bad.verify(&d).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    // a period that delivers too late
    let mut bad = good.clone();
    bad.interfaces[0].exchange.period_steps = 2;
    assert_eq!(bad.verify(&d).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    // the runtime itself: a table without the second layer of the halo stops at the first read of a missing value
    let problem = d.problem();
    let mut table = good.exchange_table(&d).unwrap();
    table.flows[0].units.remove(0);
    let r = run_table(&problem, &table, &Relax { problem: &problem }, 3);
    assert!(matches!(r, Err(ExecError::MissingValue { .. })), "{r:?}");
}

/// Heat in flux form: the flux through a face is `r * (lo - hi)`, and a vertex adds what flows in.
struct FluxHeat;

impl dyne_split::exec::FluxModel for FluxHeat {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        ((v * 37 + 11) % 101) as f64 * 0.37
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn flux(&self, _lo: usize, _hi: usize, a: f64, b: f64) -> f64 {
        0.2 * (a - b)
    }
    fn apply(&self, _v: usize, _step: u64, own: &f64, inflow: &[(usize, f64)]) -> f64 {
        inflow.iter().fold(*own, |x, &(_, f)| x + f)
    }
}

#[test]
fn a_cut_flux_edge_gives_one_shared_flux_computed_by_the_lower_part() {
    use dyne_split::exec::run_flux;
    // an 8 by 6 grid of heat cells
    let (nx, ny) = (8usize, 6usize);
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units: vec![unit(0, 1000); nx * ny], edges: Default::default(), fields: vec![field("field 0")] };
    for j in 0..ny {
        for i in 0..nx {
            let k = j * nx + i;
            if i + 1 < nx {
                d.edges.push(edge(k, k + 1, Kind::Flux, 1));
                d.edges.push(edge(k + 1, k, Kind::Flux, 1));
            }
            if j + 1 < ny {
                d.edges.push(edge(k, k + nx, Kind::Flux, 1));
                d.edges.push(edge(k + nx, k, Kind::Flux, 1));
            }
        }
    }
    d.edges.sort();
    let plan = make(&d, &wired(4));
    let problem = d.problem();
    let part = plan.part_of_units(d.units.len()).unwrap();
    let split = run_flux(&problem, &part, &FluxHeat, 80).unwrap();
    let single = run_flux(&problem, &vec![0; part.len()], &FluxHeat, 80).unwrap();
    assert!(split.values.iter().zip(&single.values).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(single.measured.is_empty());
    // what the plan says about every flux interface is what ran: the owner is the lower part, one flux per face
    assert_eq!(split.measured.len(), plan.interfaces.len());
    for (m, i) in split.measured.iter().zip(&plan.interfaces) {
        assert_eq!((m.a, m.b, Some(m.owner), m.faces, m.exchanges), (i.a, i.b, i.owner, i.variables, 80));
        assert_eq!(i.kind, Kind::Flux);
    }
    // heat is conserved up to rounding: the total moves by far less than one flux
    let before: f64 = (0..nx * ny).map(|v| ((v * 37 + 11) % 101) as f64 * 0.37).sum();
    let after: f64 = split.values.iter().sum();
    assert!((before - after).abs() < 1e-9 * before, "{before} {after}");
}

/// One field with units of two rates: an exchange between units of different rates happens, and is counted in the
/// traffic and in the network's load, at the slower one's rate; the faster unit goes on with the last value.
#[test]
fn units_of_different_rates_exchange_at_the_slower_rate() {
    // node0: a fast unit 0, a fast unit 1 and a slow unit 2; node1: a fast unit 3 and slow units 4 and 5
    let mut units: Vec<DemandUnit> = [1000, 1000, 250, 1000, 250, 250].into_iter().map(|r| unit(0, r)).collect();
    for (u, x) in units.iter_mut().enumerate() {
        x.pin = Some(["node0", "node1"][u / 3].into());
    }
    let mut d = Demand { shared: vec![], sends: vec![], held: vec![], deliveries: vec![], received_in_units: false, values_in_device_format: false, units, edges: Default::default(), fields: vec![field("field 0")] };
    // 0 and 3 both ways every step, and 0 to the slow 4 as well (served by the same message); 1 to the slow 5 only;
    // the slow 2 to the fast 3 and to the slow 4
    for (s, t) in [(0, 3), (3, 0), (0, 4), (1, 5), (2, 3), (2, 4)] {
        d.edges.push(edge(s, t, Kind::Info, 1));
    }
    d.edges.sort();
    let plan = make(&d, &wired(2));
    let table = plan.exchange_table(&d).unwrap();
    let flows: Vec<_> = table.flows.iter().map(|f| (f.from, f.units.clone(), f.period_steps, f.phase_steps)).collect();
    assert_eq!(flows, [(0, vec![0], 1, 0), (0, vec![2], 4, 0), (0, vec![1], 4, 3), (1, vec![3], 1, 0)]);
    assert_eq!(run_and_check(&d, &plan, 40).iter().map(|m| m.4).collect::<Vec<_>>(), [40, 10, 10, 40]);
    // 8 bytes: two values a thousand times a second and two 250 times
    assert_eq!(plan.traffic.total.interface, ratio(8 * (2 * 1000 + 2 * 250), 1));
    assert_eq!(plan.networks[0].load_bps, 8 * 8 * 2500);
}
