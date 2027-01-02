//! The built-in solvers with late and lost messages: the real-time mode goes on with the latest value that has
//! arrived and stays within a tolerance of the single-device run; the synchronous mode sends again and keeps the bits
//! (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::builtin_run::{run_builtin, run_builtin_delivering, run_builtin_single};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::builtin_template;
use dyne_split::exec::ExchangeTable;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, PlanOptions};
use dyne_split::rational::Rational;
use dyne_split::realtime_run::{arrival_after, arrival_time, missed_by_interface, resent_by_interface, run_builtin_realtime, run_builtin_resending, Drops, RealtimeOptions, StrengthObserver, TOLERANCE, TOLERANCE_FIXED_POINT};
use dyne_split::template::ProblemInstance;

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

fn table(kind: &str, inst: &ProblemInstance, n: usize) -> ExchangeTable {
    let ids: Vec<String> = (0..n).map(|i| format!("pc-{i}")).collect();
    let mut y = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
    for id in ids {
        y.push_str(&format!("  - id: {id}\n    class: cpu\n"));
    }
    let map = DeviceMapInput::from_yaml(&y).unwrap();
    let part = partition_instance(&builtin_template(kind).unwrap(), inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
    part.plan.exchange_table(&part.demand).unwrap()
}

/// A smooth bump: the kind of state a late value changes only a little.
fn bump(nx: usize, ny: usize) -> Vec<f64> {
    (0..nx * ny)
        .map(|i| {
            let (x, y) = ((i % nx) as f64 - (nx as f64 - 1.0) / 2.0, (i / nx) as f64 - (ny as f64 - 1.0) / 2.0);
            1.0 + (-(x * x + y * y) / 18.0).exp()
        })
        .collect()
}

fn problems() -> Vec<(&'static str, ProblemInstance, Vec<f64>)> {
    vec![
        ("heat", ProblemInstance::new(&[16, 12], r(1, 20), r(1, 1000)).with("alpha", r(5, 256)), bump(16, 12)),
        ("wave", ProblemInstance::new(&[16, 12], r(1, 20), r(1, 1000)).with("c", r(2, 1)), bump(16, 12)),
        ("lbm", ProblemInstance::new(&[6, 6, 4], r(1, 1), r(1, 1)).with("tau", r(3, 5)), (0..144).map(|i| 1.0 + 0.001 * (i % 7) as f64).collect()),
    ]
}

#[test]
fn messages_in_time_give_the_exact_run() {
    for (kind, inst, initial) in problems() {
        let t = table(kind, &inst, 4);
        let exact = run_builtin(kind, &inst, &initial, Some(&t), 30).unwrap();
        let in_time = |_: usize, s: u64| Some(s);
        let run = run_builtin_realtime(kind, &inst, &initial, &t, 30, &RealtimeOptions { tolerance: TOLERANCE, arrival: &in_time }).unwrap();
        assert!(run.states.iter().flatten().zip(exact.states.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits()), "{kind}");
        assert_eq!((run.worst_error, run.within), (0.0, true), "{kind}");
        assert!(run.deliveries.iter().all(|d| d.late == 0 && d.lost == 0 && d.stale_steps == 0));
        assert!(run.deliveries.iter().any(|d| d.sent == 30));
    }
}

#[test]
fn late_and_lost_messages_stay_within_a_tolerance_and_are_counted() {
    for (kind, inst, initial) in problems() {
        let t = table(kind, &inst, 4);
        let reference = run_builtin_single(kind, &inst, &initial, 40).unwrap();
        // every third message of every exchange is one step late, every seventh is lost
        let arrival = |_: usize, s: u64| if s % 7 == 6 { None } else if s % 3 == 2 { Some(s + 1) } else { Some(s) };
        let run = run_builtin_realtime(kind, &inst, &initial, &t, 40, &RealtimeOptions { tolerance: TOLERANCE_FIXED_POINT, arrival: &arrival }).unwrap();
        // no part waited: every step has a state; it is not the synchronous one, and it is close
        assert_eq!(run.states.len(), 40);
        assert!(run.worst_error > 0.0, "{kind}: a late value changes the result");
        assert!(run.within, "{kind}: worst error {} against {}", run.worst_error, run.tolerance);
        assert_ne!(run.states[39], reference[39]);
        for d in run.deliveries.iter().filter(|d| d.sent > 0) {
            assert_eq!((d.sent, d.lost), (40, 5), "{kind}");
            assert_eq!(d.late, 12, "{kind}");
            // a late or lost message leaves its step without a fresh value
            assert_eq!(d.stale_steps, 17, "{kind}");
            assert!(d.longest_stale_run >= 1 && d.longest_stale_run <= 2);
        }
        // the same run again gives the same bits (the mode is deterministic for a given arrival table)
        let again = run_builtin_realtime(kind, &inst, &initial, &t, 40, &RealtimeOptions { tolerance: TOLERANCE_FIXED_POINT, arrival: &arrival }).unwrap();
        assert_eq!(again, run);
        // a tolerance the run does not meet is reported, not hidden
        let strict = run_builtin_realtime(kind, &inst, &initial, &t, 40, &RealtimeOptions { tolerance: 1e-15, arrival: &arrival }).unwrap();
        assert!(!strict.within);
        // nothing ever arrives: the parts go on with what they had at the start
        let never = |_: usize, _: u64| None;
        let cut_off = run_builtin_realtime(kind, &inst, &initial, &t, 40, &RealtimeOptions { tolerance: TOLERANCE, arrival: &never }).unwrap();
        assert!(cut_off.worst_error > run.worst_error, "{kind}");
        assert!(cut_off.deliveries.iter().filter(|d| d.sent > 0).all(|d| d.longest_stale_run == 40));
    }
    let (kind, inst, initial) = problems().remove(0);
    let t = table(kind, &inst, 2);
    let early = |_: usize, s: u64| Some(s.saturating_sub(1));
    let e = run_builtin_realtime(kind, &inst, &initial, &t, 5, &RealtimeOptions { tolerance: TOLERANCE, arrival: &early }).unwrap_err();
    assert_eq!(e.code.as_str(), "E_BAD_INPUT");
}

#[test]
fn the_exact_mode_sends_again_and_keeps_the_bits() {
    for (kind, inst, initial) in problems() {
        let t = table(kind, &inst, 4);
        let exact = run_builtin(kind, &inst, &initial, Some(&t), 20).unwrap();
        // the first send of every fourth step is lost, and of step 9 the first three sends
        let lost = |_: usize, step: u64, attempt: u64| (step % 4 == 3 && attempt == 0) || (step == 9 && attempt < 3);
        let (run, resends) = run_builtin_resending(kind, &inst, &initial, &t, 20, &lost, 10).unwrap();
        assert_eq!(run, exact, "{kind}");
        for (s, m) in resends.iter().zip(&exact.measured) {
            if m.exchanges > 0 {
                assert_eq!((s.delivered, s.resent, s.longest_miss_run), (20, 5 + 3, 3), "{kind}");
            }
        }
        // a message that never arrives stops the synchronous mode
        let dead = |_: usize, step: u64, _: u64| step == 5;
        assert_eq!(run_builtin_resending(kind, &inst, &initial, &t, 20, &dead, 10).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED");
    }
}

/// What a message carries is at its receiver only if it arrived: with one that is lost and not sent again the synchronous mode cannot compute the step
/// (issue #626).
#[test]
fn a_message_that_is_lost_is_not_there() {
    for (kind, inst, initial) in problems() {
        let t = table(kind, &inst, 4);
        let all = run_builtin_delivering(kind, &inst, &initial, &t, 20, &mut |_, _| Ok(true)).unwrap();
        assert_eq!(all, run_builtin(kind, &inst, &initial, Some(&t), 20).unwrap());
        for flow in (0..t.flows.len()).filter(|&i| all.measured[i].values_per_exchange > 0) {
            let e = run_builtin_delivering(kind, &inst, &initial, &t, 20, &mut |i, step| Ok((i, step) != (flow, 13))).unwrap_err();
            assert_eq!(e.code.as_str(), "E_PLAN_INVALID", "{kind}, flow {flow}: {}", e.message);
        }
    }
}

#[test]
fn drops_by_rate_and_seed_and_the_observed_strength() {
    let (kind, inst, initial) = problems().remove(0);
    let t = table(kind, &inst, 4);
    let drops = Drops { rate: r(1, 5), seed: 7 };
    // real time: a dropped message is missed; computing for 19/20 of a step and a delay of a tenth of a step make
    // every message one step late
    let arrival = |i: usize, s: u64| if drops.lost(i, s, 0) { None } else { Some(arrival_time(r(1, 10), r(19, 20), s)) };
    let run = run_builtin_realtime(kind, &inst, &initial, &t, 200, &RealtimeOptions { tolerance: 1e-2, arrival: &arrival }).unwrap();
    assert!(run.within && run.final_error > 0.0, "final error {}", run.final_error);
    let sent: u64 = run.deliveries.iter().map(|d| d.sent).sum();
    let lost: u64 = run.deliveries.iter().map(|d| d.lost).sum();
    // about a fifth of the messages
    assert!(lost * 100 > sent * 14 && lost * 100 < sent * 26, "{lost} of {sent}");
    assert!(run.deliveries.iter().filter(|d| d.sent > 0).all(|d| d.late + d.lost == d.sent));
    assert_eq!(missed_by_interface(&run.deliveries).iter().map(|s| s.missed).sum::<u64>(), lost);
    // the same seed gives the same run; another seed another one
    let again = run_builtin_realtime(kind, &inst, &initial, &t, 200, &RealtimeOptions { tolerance: 1e-2, arrival: &arrival }).unwrap();
    assert_eq!(again.states, run.states);
    let other = Drops { rate: r(1, 5), seed: 8 };
    assert!((0..200).any(|s| other.lost(0, s, 0) != drops.lost(0, s, 0)));
    // computation time plus delay below one period: in time; from one period on, late by the whole periods
    assert_eq!(arrival_after(Rational::ZERO, 5), 5);
    assert_eq!(arrival_after(r(1, 100), 5), 5);
    assert_eq!(arrival_after(r(5, 2), 5), 7);
    assert_eq!(arrival_time(r(1, 100), r(1, 2), 5), 5);
    assert_eq!(arrival_time(r(1, 100), r(99, 100), 5), 6);
    assert_eq!(arrival_time(r(5, 2), Rational::ONE, 5), 8);
    // exact: the same drops are sent again; the bits stay
    let exact = run_builtin(kind, &inst, &initial, Some(&t), 50).unwrap();
    let (resent_run, resends) = run_builtin_resending(kind, &inst, &initial, &t, 50, &|i, s, a| drops.lost(i, s, a), 64).unwrap();
    assert_eq!(resent_run, exact);
    let total: u64 = resent_by_interface(&resends).iter().map(|s| s.resent).sum();
    assert!(total > 0 && total == resends.iter().map(|x| x.resent).sum::<u64>());
    assert!(!Drops { rate: Rational::ZERO, seed: 1 }.lost(0, 0, 0) && Drops { rate: Rational::ONE, seed: 1 }.lost(0, 0, 0));

    // ten misses in a row halve the observed strength, down to 1/20; a hundred arrivals restore it
    // a strength declared below 1/20 is not raised by misses
    let mut weak = StrengthObserver::new(r(1, 25));
    assert!((0..40).all(|_| weak.record(false).is_none()));
    assert_eq!(weak.observed, r(1, 25));
    let mut near = StrengthObserver::new(r(3, 50));
    assert_eq!((0..40).filter_map(|_| near.record(false)).collect::<Vec<_>>(), [r(1, 20)]);
    let mut o = StrengthObserver::new(r(4, 5));
    for _ in 0..9 {
        assert_eq!(o.record(false), None);
    }
    assert_eq!(o.record(false), Some(r(2, 5)));
    for _ in 0..40 {
        o.record(false);
    }
    assert_eq!(o.observed, r(1, 20));
    for _ in 0..99 {
        assert_eq!(o.record(true), None);
    }
    assert_eq!(o.record(true), Some(r(4, 5)));
}

/// From a plan, the run reports against the tolerance the plan states; an option overrides it; a plan made for
/// the synchronous mode states none and is refused.
#[test]
fn the_tolerance_is_the_plans() {
    use dyne_split::matching::Mode;
    use dyne_split::realtime_run::{plan_tolerance, run_builtin_realtime_plan};
    let (kind, inst, initial) = problems().remove(0);
    let y = "version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [pc-0, pc-1]\ndevices:\n  - id: pc-0\n    class: cpu\n  - id: pc-1\n    class: cpu\n";
    let map = DeviceMapInput::from_yaml(y).unwrap();
    let realtime = Settings { mode: Mode::Realtime, ..Settings::default() };
    let split = |settings: &Settings, options: &PlanOptions| {
        partition_instance(&builtin_template(kind).unwrap(), &inst, &map, settings, options).unwrap_or_else(|e| panic!("{}", e.to_json()))
    };
    let p = split(&realtime, &PlanOptions::default());
    assert_eq!(plan_tolerance(&p.plan).unwrap(), TOLERANCE);
    let late = |_: usize, s: u64| Some(s + 1);
    let run = run_builtin_realtime_plan(kind, &inst, &initial, &p.plan, &p.demand, 40, &late, None).unwrap();
    assert_eq!(run.tolerance, TOLERANCE);
    assert_eq!(run.within, run.final_error <= TOLERANCE);
    // the plan's setting changes what the run reports against, not what it computes
    let loose = split(&realtime, &PlanOptions { realtime_tolerance: Some(r(1, 10)), ..PlanOptions::default() });
    let run2 = run_builtin_realtime_plan(kind, &inst, &initial, &loose.plan, &loose.demand, 40, &late, None).unwrap();
    assert_eq!(run2.tolerance, 0.1);
    assert!(run2.within && run2.final_error > 0.0);
    if loose.plan.parts == p.plan.parts {
        assert_eq!(run2.states, run.states);
    }
    // an override
    let strict = run_builtin_realtime_plan(kind, &inst, &initial, &loose.plan, &loose.demand, 40, &late, Some(1e-15)).unwrap();
    assert!(strict.tolerance == 1e-15 && !strict.within);
    // a plan of the synchronous mode states no tolerance against one device
    let exact = split(&Settings::default(), &PlanOptions::default());
    let e = run_builtin_realtime_plan(kind, &inst, &initial, &exact.plan, &exact.demand, 40, &late, None).unwrap_err();
    assert_eq!(e.code, dyne_split::error::ErrorCode::PlanInvalid);
}

/// Heat with a coefficient per place in the real-time mode: in time it is the synchronous run, late it stays close.
#[test]
fn heat_with_a_coefficient_per_place_runs_in_real_time() {
    use dyne_split::template::Coefficient;
    let (kind, mut inst, initial) = problems().remove(0);
    let values = (0..16 * 12).map(|p| if p % 16 >= 8 { r(1, 256) } else if p % 13 == 4 { r(0, 1) } else { r(5, 256) }).collect();
    inst.coefficients.insert("alpha".to_string(), Coefficient { reference: r(5, 256), values: Some(values) });
    let t = table(kind, &inst, 4);
    let exact = run_builtin(kind, &inst, &initial, Some(&t), 30).unwrap();
    let in_time = |_: usize, s: u64| Some(s);
    let run = run_builtin_realtime(kind, &inst, &initial, &t, 30, &RealtimeOptions { tolerance: TOLERANCE, arrival: &in_time }).unwrap();
    assert_eq!(run.states, exact.states);
    assert_eq!(run.final_error, 0.0);
    let late = |_: usize, s: u64| Some(s + 1);
    let run = run_builtin_realtime(kind, &inst, &initial, &t, 30, &RealtimeOptions { tolerance: TOLERANCE_FIXED_POINT, arrival: &late }).unwrap();
    assert!(run.final_error > 0.0 && run.within, "error {}", run.final_error);
}

/// A real-time run continued from a saved state: with messages in time it is the synchronous run continued, and the
/// state it returns continues again.
#[test]
fn a_real_time_run_goes_on_from_a_saved_state() {
    use dyne_split::builtin_run::{run_builtin_from, BuiltinState};
    use dyne_split::realtime_run::run_builtin_realtime_from;
    for (kind, inst, initial) in problems() {
        let t = table(kind, &inst, 4);
        let whole = run_builtin(kind, &inst, &initial, Some(&t), 30).unwrap();
        let (_, saved) = run_builtin_from(kind, &inst, &BuiltinState::initial(kind, &inst, &initial), Some(&t), 12).unwrap();
        assert_eq!(saved.step, 12);
        let in_time = |_: usize, s: u64| Some(s);
        let options = RealtimeOptions { tolerance: TOLERANCE, arrival: &in_time };
        let (a, mid) = run_builtin_realtime_from(kind, &inst, &saved, &t, 8, &options).unwrap();
        assert_eq!(mid.step, 20);
        assert_eq!(a.states[..], whole.states[12..20], "{kind}");
        let (b, end) = run_builtin_realtime_from(kind, &inst, &mid, &t, 10, &options).unwrap();
        assert_eq!(b.states[..], whole.states[20..30], "{kind}");
        assert_eq!((end.step, &end.values), (30, &whole.states[29]));
        assert_eq!((a.final_error, b.final_error), (0.0, 0.0));
        // late messages: every send step the rule sees is one of this run's
        let seen = std::cell::RefCell::new(Vec::new());
        let late = |_: usize, s: u64| {
            seen.borrow_mut().push(s);
            Some(s + 1)
        };
        let (c, after) = run_builtin_realtime_from(kind, &inst, &saved, &t, 8, &RealtimeOptions { tolerance: 1e-2, arrival: &late }).unwrap();
        assert!(seen.borrow().iter().all(|&s| (12..20).contains(&s)));
        assert!(c.final_error > 0.0 && c.within, "{kind}: error {}", c.final_error);
        assert_eq!((after.step, &after.values), (20, &c.states[7]));
        // no steps: the state comes back
        let (none, same) = run_builtin_realtime_from(kind, &inst, &saved, &t, 0, &options).unwrap();
        assert!(none.states.is_empty() && same == saved);
    }
}

/// A real-time run made one step at a time, with late and lost messages kept between the calls, gives the states
/// of the run made in one call.
#[test]
fn one_step_at_a_time_keeps_the_messages_in_flight() {
    use dyne_split::builtin_run::BuiltinState;
    use dyne_split::realtime_run::{run_builtin_realtime_step, RealtimeState};
    for (kind, inst, initial) in problems() {
        let t = table(kind, &inst, 4);
        let drops = Drops { rate: r(1, 4), seed: 3 };
        // lost by the seed, else two or three steps on the way, by the exchange
        let arrival = |i: usize, s: u64| if drops.lost(i, s, 0) { None } else { Some(s + 2 + (i % 2) as u64) };
        let options = RealtimeOptions { tolerance: 1.0, arrival: &arrival };
        let whole = run_builtin_realtime(kind, &inst, &initial, &t, 25, &options).unwrap();
        let mut state = RealtimeState::new(BuiltinState::initial(kind, &inst, &initial));
        let mut flying = 0;
        let (mut lost, mut sent) = (0, 0);
        for step in 0..25usize {
            let (piece, next) = run_builtin_realtime_step(kind, &inst, &state, &t, 1, &options).unwrap();
            assert_eq!(piece.states[0], whole.states[step], "{kind}: step {}", step + 1);
            flying = flying.max(next.in_flight());
            lost += piece.deliveries.iter().map(|d| d.lost).sum::<u64>();
            sent += piece.deliveries.iter().map(|d| d.sent).sum::<u64>();
            state = next;
        }
        assert_eq!(state.state.step, 25);
        assert!(flying > 0 && lost > 0);
        assert_eq!((lost, sent), (whole.deliveries.iter().map(|d| d.lost).sum(), whole.deliveries.iter().map(|d| d.sent).sum()));
        // the late messages matter: the run is not the synchronous one
        let exact = run_builtin(kind, &inst, &initial, Some(&t), 25).unwrap();
        assert_ne!(whole.states[24], exact.states[24], "{kind}");
        // in pieces of several steps too
        let mut state = RealtimeState::new(BuiltinState::initial(kind, &inst, &initial));
        let mut at = 0;
        for steps in [7u64, 0, 11, 7] {
            let (piece, next) = run_builtin_realtime_step(kind, &inst, &state, &t, steps, &options).unwrap();
            assert_eq!(piece.states[..], whole.states[at..at + steps as usize]);
            at += steps as usize;
            state = next;
        }
        // the messages belong to their table
        let other = table(kind, &inst, 2);
        if other.flows.len() != t.flows.len() {
            let e = run_builtin_realtime_step(kind, &inst, &state, &other, 1, &options).unwrap_err();
            assert_eq!(e.code, dyne_split::error::ErrorCode::PlanInvalid);
        }
    }
}

/// With messages in time the real-time run is the synchronous run whatever the problem sets: every boundary, solid cells,
/// a coefficient per place. (So none of these is accepted and left unused.)
#[test]
fn in_time_it_is_the_exact_run_for_every_setting() {
    use dyne_split::template::{Boundary, Coefficient};
    let in_time = |_: usize, s: u64| Some(s);
    for (kind, base, initial) in problems() {
        let points = initial.len();
        let mut seen: Vec<Vec<f64>> = Vec::new();
        for boundary in [Boundary::Insulated, Boundary::Fixed, Boundary::Periodic] {
            for solid in [false, true] {
                for per_place in [false, true] {
                    let mut inst = base.clone();
                    inst.boundary = boundary;
                    if solid {
                        inst.solid = Some((0..points).map(|i| i % 37 == 20).collect());
                    }
                    if per_place {
                        if kind != "heat" {
                            continue;
                        }
                        let a = inst.coefficients["alpha"].reference;
                        let values = (0..points).map(|i| if i % 4 == 1 { a.checked_div(r(2, 1)).unwrap() } else { a }).collect();
                        inst.coefficients.insert("alpha".to_string(), Coefficient { reference: a, values: Some(values) });
                    }
                    // (a slope on top: a symmetric start would look the same insulated and periodic)
                    let start: Vec<f64> = (0..points).filter(|i| !solid || i % 37 != 20).map(|i| initial[i] + 0.02 * i as f64 / points as f64).collect();
                    let t = table(kind, &inst, 2);
                    let options = RealtimeOptions { tolerance: TOLERANCE, arrival: &in_time };
                    let run = run_builtin_realtime(kind, &inst, &start, &t, 12, &options);
                    if kind == "lbm" && boundary == Boundary::Fixed {
                        assert!(run.is_err());
                        continue;
                    }
                    let run = run.unwrap_or_else(|e| panic!("{kind} {boundary:?} {solid} {per_place}: {}", e.to_json()));
                    assert_eq!(run.states, run_builtin_single(kind, &inst, &start, 12).unwrap(), "{kind} {boundary:?} {solid} {per_place}");
                    // and every setting changed the result
                    let last = run.states[11].clone();
                    assert!(!seen.contains(&last), "{kind} {boundary:?} {solid} {per_place} changes nothing");
                    seen.push(last);
                }
            }
        }
    }
}

/// A solver given unit by unit in the realtime mode: a message in time gives the synchronous run's bits at every length, a
/// lost one leaves the receiver on the value before it, and a table that leaves out a value that is read is refused.
#[test]
fn a_model_given_unit_by_unit_runs_in_real_time() {
    use dyne_split::exec::{run_table, ExchangeTable, VertexModel};
    use dyne_split::realtime_run::run_model_realtime;
    // a ring of eight units, each taking half of itself and half of the one before
    struct Ring;
    impl VertexModel for Ring {
        type State = f64;
        fn init(&self, v: usize) -> f64 {
            1.0 / (v as f64 + 1.0)
        }
        fn value(&self, _: usize, s: &f64) -> f64 {
            *s
        }
        fn update(&self, v: usize, _: u64, own: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
            0.5 * own + 0.5 * input((v + 7) % 8)
        }
    }
    let problem = dyne_split::Problem { vertices: vec![dyne_split::Vertex { ops: 2.0, memory: 8, out_bytes: 8, raw_owner: None }; 8], inputs: (0..8).map(|v| vec![(v + 7) % 8]).collect(), couplings: Vec::new() };
    let split = dyne_split::Split { device: (0..8).map(|v| v / 4).collect() };
    let table = ExchangeTable::from_split(&problem, &split).unwrap();
    let run = |steps: u64, arrival: &dyn Fn(usize, u64) -> Option<u64>| run_model_realtime(&problem, &table, &Ring, steps, &RealtimeOptions { tolerance: 1e-5, arrival }).unwrap();
    for steps in [0, 1, 5, 40] {
        let exact = run_table(&problem, &table, &Ring, steps).unwrap().run.values;
        let r = run(steps, &|_, s| Some(s));
        assert!(r.within && r.worst_error == 0.0 && r.values.iter().zip(&exact).all(|(a, b)| a.to_bits() == b.to_bits()), "{steps}");
    }
    let r = run(5, &|_, s| (s != 3).then_some(s));
    assert!(!r.within && r.final_error > 0.0 && r.deliveries.iter().all(|d| (d.sent, d.lost, d.stale_steps) == (5, 1, 1)), "{r:?}");
    let mut short = table.clone();
    short.flows.pop();
    let e = run_model_realtime(&problem, &short, &Ring, 1, &RealtimeOptions { tolerance: 1e-5, arrival: &|_, s| Some(s) }).unwrap_err();
    assert_eq!(e.code, dyne_split::error::ErrorCode::PlanInvalid);
    let e = run_model_realtime(&problem, &table, &Ring, 3, &RealtimeOptions { tolerance: 1e-5, arrival: &|_, s| Some(s.saturating_sub(1)) }).unwrap_err();
    assert_eq!(e.code, dyne_split::error::ErrorCode::BadInput);
}

/// Heat at the limit of the stable step, every point on a device of its own, every message a step late and some lost: a
/// new value is a mean of values that were there, so none leaves the range of the first ones. (With a flux per face
/// sent by its owner the same run grew beyond 1e6 within 222 steps, question 82.) The total is not kept: that is what the
/// plan says it does not guarantee.
#[test]
fn late_values_of_heat_never_grow() {
    use dyne_split::Split;
    let n = 36;
    let inst = ProblemInstance::new(&[6, 6], r(1, 1), r(1, 4)).with("alpha", r(1, 1));
    let start: Vec<f64> = (0..n).map(|i| if (i % 6 + i / 6) % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let made = dyne_split::entries::builtin("heat", &inst).unwrap();
    let table = ExchangeTable::from_split(&made.graph.to_problem(), &Split { device: (0..n).collect() }).unwrap();
    for (name, arrival) in [("late", (|_, s| Some(s + 1)) as fn(usize, u64) -> Option<u64>), ("late and lost", |i, s| ((s + i as u64) % 5 != 0).then_some(s + 1 + (i as u64 + s) % 3))] {
        let run = run_builtin_realtime("heat", &inst, &start, &table, 600, &RealtimeOptions { tolerance: TOLERANCE, arrival: &arrival }).unwrap();
        assert!(run.states.iter().flatten().all(|x| x.abs() <= 1.0 + 1e-12), "{name}");
        assert!(run.deliveries.iter().all(|d| d.late > 0), "{name}");
    }
    let uneven: Vec<f64> = (0..n).map(|i| (i * i % 7) as f64).collect();
    let run = run_builtin_realtime("heat", &inst, &uneven, &table, 40, &RealtimeOptions { tolerance: TOLERANCE, arrival: &|i, s| Some(s + i as u64 % 3) }).unwrap();
    let total = |x: &[f64]| x.iter().sum::<f64>();
    assert!((total(run.states.last().unwrap()) - total(&uneven)).abs() > 1e-6);
}

/// Both sides of what a realtime plan calls verified (issue #642). Heat at the limit of the stable step: the plan's sum of the
/// neighbours' weights is exactly 1, and the values stay in their range for long delays, for ways that never deliver, and in
/// 32 bits. A step a hundredth longer is refused, and rightly: it grows. Waves are stable when values are in time and grow
/// with one step of delay, so their plan is not verified.
#[test]
fn what_is_verified_about_late_values_and_what_is_not() {
    use dyne_split::builtin_run::Arithmetic;
    use dyne_split::realtime_run::run_builtin_realtime_in;
    let heat = |dt: Rational| ProblemInstance::new(&[6, 6], r(1, 1), dt).with("alpha", r(1, 1));
    let map = DeviceMapInput::from_yaml("networks:\n  - {id: lan, kind: wired, latency_s: 0.0001, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n").unwrap();
    let mut settings = Settings::default();
    settings.set("mode", "realtime").unwrap();
    settings.set("deadline_s", "1").unwrap();
    let split = |kind: &str, inst: &ProblemInstance| partition_instance(&builtin_template(kind).unwrap(), inst, &map, &settings, &PlanOptions::default());
    let limit = heat(r(1, 4));
    let made = split("heat", &limit).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let stability = &made.plan.guarantees.stability;
    assert_eq!(stability.status, "verified");
    assert!(stability.evidence.iter().any(|(k, v)| k.contains("sum of a unit's neighbours' weights") && v == "1/1"), "{stability:?}");
    let table = made.plan.exchange_table(&made.demand).unwrap();
    let start: Vec<f64> = (0..36).map(|i| if (i % 6 + i / 6) % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let ways: [(&str, fn(usize, u64) -> Option<u64>); 4] = [
        ("one step late", |_, s| Some(s + 1)),
        ("fifty steps late", |_, s| Some(s + 50)),
        ("one way never delivers", |i, s| (i != 0).then_some(s + 2)),
        ("changing delays and losses", |i, s| ((s * 7 + i as u64) % 4 != 0).then_some(s + (s * 13 + 5 * i as u64) % 17)),
    ];
    for (name, arrival) in ways {
        for arithmetic in [Arithmetic::F64, Arithmetic::F32] {
            let run = run_builtin_realtime_in(&vec![arithmetic; table.parts], "heat", &limit, &start, &table, 1000, &RealtimeOptions { tolerance: TOLERANCE, arrival: &arrival }).unwrap();
            assert!(run.states.iter().flatten().all(|x| x.abs() <= 1.0 + 1e-4), "{name} {arithmetic:?}");
        }
    }

    // beyond the limit: refused, and the same step written out by hand grows
    assert_eq!(split("heat", &heat(r(101, 400))).unwrap_err().code.as_str(), "E_UNSTABLE");
    let grown = |k: f64| {
        let mut u: Vec<f64> = (0..8).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        for _ in 0..1000 {
            u = (0..8).map(|i| u[i] + k * (u[(i + 1) % 8] - u[i]) + k * (u[(i + 7) % 8] - u[i])).collect();
        }
        u.iter().fold(0.0f64, |m, x| m.max(x.abs()))
    };
    assert!(grown(0.5) <= 1.0 && grown(0.505) > 1e6);

    let wave = ProblemInstance::new(&[6, 6], r(1, 1), r(1, 2)).with("c", r(1, 1));
    let made = split("wave", &wave).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(made.plan.guarantees.stability.status, "unverified");
    let table = made.plan.exchange_table(&made.demand).unwrap();
    let largest = |late: u64| {
        let run = run_builtin_realtime("wave", &wave, &start, &table, 1000, &RealtimeOptions { tolerance: TOLERANCE, arrival: &|_, s| Some(s + late) }).unwrap();
        run.states.last().unwrap().iter().fold(0.0f64, |m, x| m.max(x.abs()))
    };
    assert!(largest(0) < 10.0 && largest(1) > 1e6, "{} {}", largest(0), largest(1));
}
