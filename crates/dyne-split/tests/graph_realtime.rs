//! A plan whose coupling graph was given directly runs in the realtime mode with the provisional update: every unit
//! puts out the number of its step at its own rate, the messages are sent, arrive late or are lost as the arrival
//! rule says, and the traffic measured is the plan's (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Timescale, Unit};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::matching::{Mode, Settings};
use dyne_split::plan::{partition_graph, Partitioned, PlanOptions, Provenance};
use dyne_split::rational::Rational;
use dyne_split::realtime_run::{arrival_time, run_graph_realtime, run_graph_realtime_with_global, whole_period, whole_period_of, SummaryWay};
use dyne_split::traffic::{graph_traffic, measured_traffic, measured_traffic_at, step_rate, RunCounts};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

/// Twelve units in a chain: 0 to 3 at 100 Hz, 4 to 7 at 20 Hz, 8 to 11 at 10 Hz, each on a named board; unit 12
/// reads a camera whose raw data stays on its device.
fn split() -> Partitioned {
    made(false)
}

/// [`split`]'s graph, and with `global` two units of a global component (10 Hz): the first reads units 0, 3, 5 and 9
/// and is read by 0, 3 and 9, the second is read by 5.
fn made(global: bool) -> Partitioned {
    let rate = |u: u64| [r(100, 1), r(20, 1), r(10, 1), r(10, 1)][(u / 4) as usize];
    let mut units: Vec<Unit> = (0..13).map(|u| Unit::new(u, (u / 4) as u32, 1000, 100, rate(u))).collect();
    for (u, unit) in units.iter_mut().enumerate() {
        unit.pin = Some(["a", "b", "c", "c"][u / 4].to_string());
    }
    let mut couplings = Vec::new();
    for u in 0..11u64 {
        for (s, d) in [(u, u + 1), (u + 1, u)] {
            couplings.push(Coupling::new(s, d, Rational::ONE, Timescale::Seconds(r(10, 1)), Kind::Info, 40 + 8 * (s % 3)));
        }
    }
    let mut raw = Coupling::new(12, 11, Rational::ONE, Timescale::Seconds(r(10, 1)), Kind::Info, 50_000);
    raw.raw = true;
    couplings.push(raw);
    let mut fields: Vec<Field> = (0..4).map(|f| Field::new(f, Reach::Finite { hops: 1 })).collect();
    if global {
        let mut f = Field::new(4, Reach::Global);
        f.role = FieldRole::Global;
        fields.push(f);
        units.push(Unit::new(13, 4, 1000, 100, r(10, 1)));
        units.push(Unit::new(14, 4, 1000, 100, r(10, 1)));
        let info = |s: u64, d: u64, bytes: u64| Coupling::new(s, d, Rational::ONE, Timescale::Seconds(r(10, 1)), Kind::Info, bytes);
        couplings.extend([info(0, 13, 16), info(3, 13, 24), info(5, 13, 32), info(9, 13, 40), info(9, 14, 48)]);
        couplings.extend([info(13, 0, 8), info(13, 3, 8), info(13, 9, 56), info(14, 5, 64), info(13, 14, 1000)]);
    }
    let graph = CouplingGraph::new(fields, units, couplings).unwrap_or_else(|e| panic!("{e}"));
    let y = "version: 1\nnetworks:\n  - {id: left, kind: wired, latency_s: 0.004, devices: [a, b]}\n  - {id: right, kind: wired, latency_s: 0.012, devices: [b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n";
    let map = DeviceMapInput::from_yaml(y).unwrap();
    let settings = Settings { mode: Mode::Realtime, ..Settings::default() };
    partition_graph(&graph, &map, &settings, &Provenance::direct(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

#[test]
fn the_messages_are_the_plans_and_their_traffic_too() {
    let p = split();
    let table = p.plan.exchange_table(&p.demand).unwrap();
    let whole = whole_period(&table).unwrap();
    assert!(whole > 1, "the exchanges have several periods");
    // the step is 1/100 s: 4 ms are in time, 12 ms are one step late
    let delay = |i: usize| if p.plan.interfaces[table.flows[i].interface].networks == ["left"] { r(2, 5) } else { r(6, 5) };
    let arrival = |i: usize, s: u64| Some(arrival_time(delay(i), r(1, 10), s));
    let steps = 7 * whole;
    let run = run_graph_realtime(&p.plan, &p.demand, steps, &arrival).unwrap_or_else(|e| panic!("{}", e.to_json()));
    // every unit put out the number of its last step, at its own rate
    let interval = p.demand.intervals().unwrap();
    assert!(run.values.iter().zip(&interval).all(|(&x, &i)| x == (steps / i) as f64));
    assert!(interval.iter().any(|&i| i == 1) && interval.iter().any(|&i| i == 5) && interval.iter().any(|&i| i == 10));
    // what went over every exchange is what the plan says
    let expected = p.plan.expected_exchange(&p.demand, &table, steps);
    assert_eq!(run.measured.len(), expected.len());
    for (m, e) in run.measured.iter().zip(&expected) {
        assert_eq!((m.interface, m.from, m.to, m.bytes_per_exchange, m.exchanges), *e);
        assert_eq!(m.bytes, m.bytes_per_exchange * m.exchanges);
    }
    let counts = RunCounts { steps, measured: &run.measured, summaries: 0, corrections: 0 };
    assert_eq!(step_rate(&p.demand), r(100, 1));
    let t = measured_traffic_at(&p.plan, &counts, step_rate(&p.demand)).unwrap();
    // no interface here exchanges at every step, so the plan alone does not tell the step rate
    assert!(p.plan.interfaces.iter().all(|i| i.exchange.period_steps > 1));
    assert!(measured_traffic(&p.plan, &counts).is_err());
    assert_eq!(t, p.plan.traffic);
    assert!(!t.total.interface.is_zero() && t.total.raw_sensor.is_zero());
    // the fate of the messages
    for (i, d) in run.deliveries.iter().enumerate() {
        assert_eq!((d.sent, d.lost), (run.measured[i].exchanges, 0));
        assert_eq!(d.late, if delay(i) == r(6, 5) { d.sent } else { 0 });
        assert_eq!(d.stale_steps == 0, d.late == 0);
    }
}

#[test]
fn a_lost_message_leaves_the_older_value_and_is_counted() {
    let p = split();
    let table = p.plan.exchange_table(&p.demand).unwrap();
    let period = table.flows[0].period_steps;
    // the second message of the first exchange is lost
    let arrival = |i: usize, s: u64| (i != 0 || s != table.flows[0].phase_steps + period).then_some(s);
    let run = run_graph_realtime(&p.plan, &p.demand, 6 * period, &arrival).unwrap();
    let d = &run.deliveries[0];
    assert_eq!((d.sent, d.lost, d.late), (6, 1, 0));
    assert_eq!((d.stale_steps, d.longest_stale_run), (period, period));
    // it was sent all the same
    assert_eq!(run.measured[0].exchanges, 6);
    assert!(run.deliveries[1..].iter().all(|d| d.lost == 0 && d.stale_steps == 0));
    let early = |_: usize, s: u64| Some(s.saturating_sub(1));
    assert!(run_graph_realtime(&p.plan, &p.demand, 6 * period, &early).is_err());
}

#[test]
fn the_summaries_of_a_global_component_are_sent_and_counted() {
    let p = made(true);
    let g = p.plan.global.as_ref().expect("the graph names its global component");
    assert_eq!(g.units, [(13, 14)]);
    // the global units are updated ten times a second, the fastest parts' a hundred times: one round every ten steps
    assert_eq!(g.period_steps, 10);
    let table = p.plan.exchange_table(&p.demand).unwrap();
    let whole = whole_period_of(&p.plan, &table).unwrap();
    let steps = 6 * whole;
    let in_time = |_: usize, s: u64| Some(s);
    let summary_in_time = |_: usize, _: SummaryWay, s: u64| Some(s);
    // without the summaries' arrival the run refuses
    assert!(run_graph_realtime(&p.plan, &p.demand, steps, &in_time).is_err());
    let run = run_graph_realtime_with_global(&p.plan, &p.demand, steps, &in_time, &summary_in_time).unwrap_or_else(|e| panic!("{}", e.to_json()));
    // by hand: a part's values that a global unit reads, once each with their largest size, and what comes back
    let bytes: Vec<(u64, u64)> = run.summaries.iter().map(|s| (s.summary_bytes, s.correction_bytes)).collect();
    let on = |unit: u64| p.plan.parts.iter().position(|x| x.units.iter().any(|&(a, b)| (a..=b).contains(&unit))).unwrap();
    let mut expected = vec![(0, 0); 3];
    expected[on(0)] = (16 + 24, 8);
    expected[on(5)] = (32, 64);
    expected[on(9)] = (48, 56);
    assert_eq!(bytes, expected);
    assert_eq!(g.bytes_per_part, 48 + 56);
    let rounds = steps / g.period_steps;
    assert!(run.summaries.iter().all(|s| (s.summaries, s.corrections, s.late, s.lost) == (rounds, rounds, 0, 0)));
    // the traffic is the plan's in every class, on every network
    let t = graph_traffic(&p.plan, &run, &p.supply, step_rate(&p.demand)).unwrap();
    assert_eq!(t, p.plan.traffic);
    assert!(!t.total.summary.is_zero() && !t.total.interface.is_zero());
    assert!(t.networks.iter().all(|(_, row)| !row.summary.is_zero()), "both networks carry summaries");
    // the global units put out the number of the last round, the others their own step's
    assert_eq!((run.values[13], run.values[14]), (rounds as f64, rounds as f64));
    assert_eq!((run.values[0], run.values[5]), (steps as f64, (steps / 5) as f64));
}

#[test]
fn one_part_without_summaries_holds_the_global_component_back() {
    let p = made(true);
    let steps = 60;
    let in_time = |_: usize, s: u64| Some(s);
    for silent in 0..3usize {
        // from step 20 on this part's summaries are lost; before it they are one step late
        let summaries = |part: usize, way: SummaryWay, s: u64| match way {
            SummaryWay::Up if part == silent => (s < 20).then_some(s + 1),
            _ => Some(s),
        };
        let run = run_graph_realtime_with_global(&p.plan, &p.demand, steps, &in_time, &summaries).unwrap();
        let period = p.plan.global.as_ref().unwrap().period_steps;
        let last_round = 19 / period + 1;
        assert_eq!((run.values[13], run.values[14]), (last_round as f64, last_round as f64), "part {silent}");
        assert!(run.summaries.iter().all(|s| s.newest_answer == last_round));
        for (i, s) in run.summaries.iter().enumerate() {
            assert_eq!((s.late, s.lost), if i == silent { (last_round, steps / period - last_round) } else { (0, 0) });
        }
        // the parts' own units do not wait
        assert_eq!(run.values[0], steps as f64);
    }
    // never heard of: no round is complete
    let never = |part: usize, _: SummaryWay, s: u64| (part != 1).then_some(s);
    let run = run_graph_realtime_with_global(&p.plan, &p.demand, steps, &in_time, &never).unwrap();
    assert_eq!(run.values[13], 0.0);
}

/// Two fields on one device, whose units send 8 bytes to the second device, 80 to the third and 800 to each other: a
/// value takes on its way to a part what the couplings into that part carry, in the plan's interfaces, in its traffic
/// and in a run.
#[test]
fn a_value_takes_what_the_couplings_into_the_reading_part_carry() {
    let mut units: Vec<Unit> = (0..4).map(|u| Unit::new(u, u as u32, 1000, 100, r(1, 1))).collect();
    for (unit, device) in units.iter_mut().zip(["a", "a", "b", "c"]) {
        unit.pin = Some(device.to_string());
    }
    let sizes = [(0, 1, 800), (1, 0, 800), (0, 2, 8), (1, 2, 8), (0, 3, 80), (1, 3, 80)];
    let couplings = sizes.map(|(s, d, bytes)| Coupling::new(s, d, Rational::ONE, Timescale::Seconds(r(10, 1)), Kind::Info, bytes)).to_vec();
    let fields = (0..4).map(|f| Field::new(f, Reach::Finite { hops: 1 })).collect();
    let graph = CouplingGraph::new(fields, units, couplings).unwrap();
    let map = DeviceMapInput::from_yaml("version: 1\nnetworks:\n  - {id: n, kind: wired, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n").unwrap();
    let settings = Settings { mode: Mode::Realtime, ..Settings::default() };
    let p = partition_graph(&graph, &map, &settings, &Provenance::direct(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let table = p.plan.exchange_table(&p.demand).unwrap();
    // the two fields' values go in messages of their own
    assert_eq!(table.flows.len(), 4);
    assert_eq!(p.plan.interfaces.iter().map(|i| i.bytes).sum::<u64>(), 2 * (8 + 80));
    assert_eq!(p.plan.traffic.total.interface, r(2 * (8 + 80), 1));
    let run = run_graph_realtime(&p.plan, &p.demand, 3, &|_, s| Some(s)).unwrap();
    let measured: Vec<_> = run.measured.iter().map(|m| (m.interface, m.from, m.to, m.bytes_per_exchange, m.exchanges)).collect();
    assert_eq!(measured, p.plan.expected_exchange(&p.demand, &table, 3));
    assert_eq!(run.measured.iter().map(|m| m.bytes).sum::<u64>(), 3 * 2 * (8 + 80));
}
