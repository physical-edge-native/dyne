//! Transport by a flow in realtime mode (issue #561, REQ-EX-2): the synchronous run when every message is in time, values
//! that stay within the first ones when they are not, and the command from the problem file to the report.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::builtin_run::Arithmetic::{F32, F64};
use dyne_split::commands::{self, Input, PartitionSettings, RunSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::exec::ExchangeTable;
use dyne_split::problem_file::parse;
use dyne_split::realtime_run::{run_transport_realtime, RealtimeOptions};
use dyne_split::Split;

fn text(grid: &str, velocity: &str, boundary: &str) -> String {
    format!("[problem]\nkind = \"advection_upwind\"\ngrid = {grid}\nspacing = 1\ndt = 0.25\nsteps = 60\n[flow]\n{velocity}\n[boundary]\nkind = \"{boundary}\"\n")
}

#[test]
fn in_time_it_is_the_exact_run_and_late_it_stays_within_the_first_values() {
    // speeds close to the limit of a stable step: dt / dx times the speed at most 1 / dimensions on every axis
    for (grid, units, velocity) in [("[24]", 24usize, "velocity = [1.5]"), ("[6, 5]", 30, "velocity = [-1, 2]"), ("[4, 3, 4]", 48, "velocity = [1, -1.2, 1.3]")] {
        for boundary in ["insulated", "fixed", "periodic"] {
            let file = parse(&text(grid, velocity, boundary)).unwrap();
            let problem = file.graph().unwrap().graph.to_problem();
            let start = file.initial_state().unwrap();
            let (low, high) = start.iter().fold((0.0f64, 0.0f64), |(l, h), &x| (l.min(x), h.max(x)));
            // every unit a part, and three parts
            for parts in [units, 3] {
                let table = ExchangeTable::from_split(&problem, &Split { device: (0..units).map(|v| v * parts / units).collect() }).unwrap();
                let run = |formats: &[dyne_split::builtin_run::Arithmetic], arrival: &dyn Fn(usize, u64) -> Option<u64>| {
                    run_transport_realtime(formats, &file, &table, 60, &RealtimeOptions { tolerance: 1e-5, arrival }).unwrap_or_else(|e| panic!("{}", e.to_json()))
                };
                for format in [F64, F32] {
                    let in_time = run(&vec![format; parts], &|_, s| Some(s));
                    assert!(in_time.within && in_time.worst_error == 0.0, "{grid} {boundary} {parts}");
                }
                let mixed: Vec<_> = (0..parts).map(|p| if p % 2 == 0 { F64 } else { F32 }).collect();
                let rounding = run(&mixed, &|_, s| Some(s));
                // (by the largest difference: where all flows out, the values go to 0 and a relative error says nothing)
                let exact = run(&vec![F64; parts], &|_, s| Some(s));
                let largest = rounding.states.iter().flatten().zip(exact.states.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(rounding.worst_error > 0.0 && largest > 0.0 && largest < 1e-6 * high, "{grid} {boundary} {parts}: {largest:e}");
                // up to 8 steps late, and every fifth message lost
                let late = run(&vec![F64; parts], &|i, s| ((s + i as u64) % 5 != 0).then_some(s + (s + i as u64) % 9));
                let slack = 1e-12 * high;
                assert!(late.states.iter().flatten().all(|&x| x >= low - slack && x <= high + slack), "{grid} {boundary} {parts}");
                assert!(late.worst_error > 1e-5 && late.deliveries.iter().any(|d| d.lost > 0 && d.late > 0));
            }
        }
    }
    // a table that leaves out what a part needs, and a flow that changes
    let file = parse(&text("[24]", "velocity = [1.5]", "insulated")).unwrap();
    let options = RealtimeOptions { tolerance: 1e-5, arrival: &|_, s| Some(s) };
    let empty = ExchangeTable { part: (0..24).map(|v| v / 12).collect(), parts: 2, flows: Vec::new(), interval: vec![1; 24] };
    assert_eq!(run_transport_realtime(&[F64; 2], &file, &empty, 5, &options).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    let turning = parse(&text("[24]", "velocity_schedule = [[0, 1], [10, -1]]", "insulated")).unwrap();
    let e = run_transport_realtime(&[F64; 2], &turning, &empty, 5, &options).unwrap_err();
    assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains("changes during the run"), "{}", e.to_json());
}

#[test]
fn the_command_splits_and_runs_it() {
    let dir = std::env::temp_dir().join(format!("dyne-transport-realtime-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("p.toml"), text("[24]", "velocity = [1.5]", "insulated")).unwrap();
    let input = Input::read(&dir.join("p.toml")).unwrap();
    // a step is 0.25 s: the quick network delivers in time, over the slow one a message is a step late
    for (latency, in_time) in [("0.0001", true), ("0.3", false)] {
        let devices = DeviceMapInput::from_yaml(&format!("networks:\n  - {{id: lan, kind: wired, latency_s: {latency}, devices: [a, b]}}\ndevices:\n  - {{id: a, class: cpu, flops: 1000000}}\n  - {{id: b, class: cpu, flops: 1000000}}\n")).unwrap();
        let mut settings = PartitionSettings { mode: "realtime".to_string(), ..PartitionSettings::default() };
        settings.matcher.latency_factor = 1;
        let part = commands::partition(&input, &devices, &settings).unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert_eq!(part.plan.parts.len(), 2);
        assert!(part.plan.interfaces.iter().all(|i| i.exchange.form == dyne_split::plan::Form::Values) && part.plan.guarantees.conservation.is_empty());
        assert!(part.plan.guarantees.stability.status == "verified" && part.plan.decisions.iter().any(|d| d.rule == "REQ-ST-3" && d.text.contains("weighted mean of values that were there")));
        let out = dir.join(latency);
        commands::write_output(&out, &input, &devices, &part).unwrap();
        let ran = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
        assert_eq!(ran.equal_to_single, Some(in_time), "{}", ran.text);
        assert_eq!(ran.text.contains("from one device: 0e0 "), in_time, "{}", ran.text);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
