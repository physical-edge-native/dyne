//! The global model of a structure made only of physics solvers (issue #603): with every message in time it changes no
//! bit, and in the real-time mode it gives back what was created or lost between two neighbours.
//!
//! Every error here is against the run on one device, not against the true solution of the equation.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::balance::{Balance, BalanceOptions};
use dyne_split::builtin_run::{run_builtin, Arithmetic};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::entries::builtin_template;
use dyne_split::exec::ExchangeTable;
use dyne_split::matching::Settings;
use dyne_split::plan::{partition_instance, PlanOptions};
use dyne_split::problem_file::{parse, ProblemFile};
use dyne_split::rational::Rational;
use dyne_split::realtime_run::{
    run_builtin_realtime_balanced, run_builtin_realtime_in, run_transport_realtime, run_transport_realtime_balanced, RealtimeOptions, RealtimeRun, SummaryWay, TOLERANCE,
};
use dyne_split::template::{Boundary, ProblemInstance};

fn r(n: u128, d: u128) -> Rational {
    Rational::new(n, d).unwrap()
}

/// A problem, and how it runs.
enum Case {
    Builtin(&'static str, ProblemInstance, Vec<f64>),
    Transport(Box<ProblemFile>),
}

struct Problem {
    name: String,
    case: Case,
    table: ExchangeTable,
    format: Arithmetic,
}

type Arrival<'a> = &'a dyn Fn(usize, u64) -> Option<u64>;
type Summaries<'a> = &'a dyn Fn(usize, SummaryWay, u64) -> Option<u64>;

impl Problem {
    /// Divided over `parts` devices by the partitioner.
    fn new(case: Case, parts: usize) -> Problem {
        let map = DeviceMapInput::from_nodes(parts).unwrap();
        let of = |template: &dyne_split::template::Template, inst: &ProblemInstance| {
            let p = partition_instance(template, inst, &map, &Settings::default(), &PlanOptions::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
            p.plan.exchange_table(&p.demand).unwrap()
        };
        let (name, table) = match &case {
            Case::Builtin(kind, inst, _) => (kind.to_string(), of(&builtin_template(kind).unwrap(), inst)),
            Case::Transport(file) => ("advection_upwind".to_string(), of(&file.template(), &file.instance)),
        };
        Problem { name, case, table, format: Arithmetic::F64 }
    }

    fn run(&self, steps: u64, arrival: Arrival) -> RealtimeRun {
        let (options, formats) = (RealtimeOptions { tolerance: TOLERANCE, arrival }, vec![self.format; self.table.parts]);
        match &self.case {
            Case::Builtin(kind, inst, initial) => run_builtin_realtime_in(&formats, kind, inst, initial, &self.table, steps, &options),
            Case::Transport(file) => run_transport_realtime(&formats, file, &self.table, steps, &options),
        }
        .unwrap_or_else(|e| panic!("{}", e.to_json()))
    }

    fn balanced(&self, steps: u64, arrival: Arrival, every: u64, summaries: Summaries) -> (RealtimeRun, Balance) {
        let (options, formats, balance) = (RealtimeOptions { tolerance: TOLERANCE, arrival }, vec![self.format; self.table.parts], BalanceOptions { every, arrival: summaries });
        match &self.case {
            Case::Builtin(kind, inst, initial) => run_builtin_realtime_balanced(&formats, kind, inst, initial, &self.table, steps, &options, &balance),
            Case::Transport(file) => run_transport_realtime_balanced(&formats, file, &self.table, steps, &options, &balance),
        }
        .unwrap_or_else(|e| panic!("{}", e.to_json()))
    }
}

/// Values that differ from place to place and are not symmetric.
fn hill(nx: usize, ny: usize) -> Vec<f64> {
    (0..nx * ny)
        .map(|i| {
            let (x, y) = ((i % nx) as f64 - 0.3 * nx as f64, (i / nx) as f64 - 0.6 * ny as f64);
            1.0 + (-(x * x + 2.0 * y * y) / 18.0).exp()
        })
        .collect()
}

/// Heat with `alpha dt / dx²` = `share`.
fn heat(nx: usize, ny: usize, share: Rational) -> Case {
    let alpha = share.checked_mul(r(1, 400)).unwrap().checked_mul(r(1000, 1)).unwrap();
    Case::Builtin("heat", ProblemInstance::new(&[nx as u32, ny as u32], r(1, 20), r(1, 1000)).with("alpha", alpha), hill(nx, ny))
}

fn flow(boundary: &str) -> Case {
    let text = format!("[problem]\nkind = \"advection_upwind\"\ngrid = [16, 12]\nspacing = 1\ndt = 0.25\nsteps = 60\n[flow]\nvelocity = [1.2, -0.6]\n[boundary]\nkind = \"{boundary}\"\n");
    Case::Transport(Box::new(parse(&text).unwrap()))
}

fn wave() -> Case {
    Case::Builtin("wave", ProblemInstance::new(&[16, 12], r(1, 20), r(1, 1000)).with("c", r(10, 1)), hill(16, 12))
}

fn vibration() -> Case {
    Case::Builtin("vibration", ProblemInstance::new(&[16, 12], r(1, 20), r(1, 1000)).with("k", r(4000, 1)).with("m", r(1, 50)), hill(16, 12))
}

fn air(grid: &[u32]) -> Case {
    let cells = grid.iter().product::<u32>();
    Case::Builtin("lbm", ProblemInstance::new(grid, r(1, 1), r(1, 1)).with("tau", r(4, 5)), (0..cells).map(|i| 1.0 + 0.01 * (i * 7 % 13) as f64).collect())
}

fn total(states: &[Vec<f64>]) -> f64 {
    states.last().unwrap().iter().sum()
}

#[test]
fn with_every_message_in_time_no_bit_changes() {
    let mut fixed = heat(16, 12, r(1, 5));
    if let Case::Builtin(_, inst, _) = &mut fixed {
        inst.boundary = Boundary::Fixed;
    }
    let all = [heat(16, 12, r(1, 5)), fixed, flow("insulated"), flow("periodic"), wave(), vibration(), air(&[8, 6]), air(&[6, 5, 4])];
    for case in all {
        for (parts, format) in [(4, Arithmetic::F64), (6, Arithmetic::F32)] {
            let case = match &case {
                Case::Builtin(k, i, v) => Case::Builtin(k, i.clone(), v.clone()),
                Case::Transport(f) => Case::Transport(f.clone()),
            };
            let p = Problem { format, ..Problem::new(case, parts) };
            let without = p.run(60, &|_, s| Some(s));
            for every in [1, 7] {
                let (with, b) = p.balanced(60, &|_, s| Some(s), every, &|_, _, s| Some(s));
                assert!(with.states.iter().flatten().zip(without.states.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits()), "{} {parts}", p.name);
                // the bits of one device, and the correction is zero, not only small
                assert_eq!((with.worst_error, b.largest_correction), (0.0, 0.0), "{} {parts}", p.name);
                assert!(b.exchanges.iter().all(|e| (e.summaries, e.corrections, e.late, e.lost) == (60u64.div_ceil(every), 60u64.div_ceil(every), 0, 0)), "{:?}", b.exchanges);
                // it sees the whole as it was when the parts last spoke
                let (seen, spoke) = (b.seen().unwrap(), 59 / every * every);
                assert_eq!(seen.step, spoke);
                if spoke > 0 {
                    let state = &with.states[spoke as usize - 1];
                    let (least, largest) = state.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
                    assert!((seen.total - state.iter().sum::<f64>()).abs() < 1e-6 * seen.total.abs().max(1.0), "{}", p.name);
                    if p.name != "lbm" {
                        assert_eq!((seen.least, seen.largest), (least, largest), "{}", p.name);
                    }
                }
            }
        }
    }
    // (and the same as the synchronous run itself)
    let p = Problem::new(heat(16, 12, r(1, 5)), 4);
    if let Case::Builtin(kind, inst, initial) = &p.case {
        let exact = run_builtin(kind, inst, initial, Some(&p.table), 60).unwrap();
        assert_eq!(p.balanced(60, &|_, s| Some(s), 50, &|_, _, s| Some(s)).0.states, exact.states);
    }
}

/// One message in ten is lost, drawn from the exchange and the step.
fn tenth_lost(i: usize, s: u64) -> Option<u64> {
    (drawn(i, s) % 10 != 0).then_some(s)
}

fn drawn(i: usize, s: u64) -> u64 {
    let mut x = (s * 1000 + i as u64).wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

fn one_late(_: usize, s: u64) -> Option<u64> {
    Some(s + 1)
}

/// The figures of the design record (`--nocapture` prints them). Where a sum is conserved, a long run's error against one
/// device falls to a tenth or less; for waves only the sum is repaired.
#[test]
fn in_the_real_time_mode_the_total_comes_back() {
    println!("error against one device and change of the total, without and with the global model");
    let cases = [(heat(16, 12, r(1, 20)), "heat, share 1/20"), (heat(16, 12, r(1, 4)), "heat, share 1/4"), (flow("periodic"), "flow"), (air(&[16, 12]), "air"), (wave(), "wave"), (vibration(), "vibration")];
    for (case, name) in cases {
        let p = Problem::new(case, 4);
        let conserves = !["wave", "vibration"].contains(&name);
        for steps in [300, 3000] {
            let exact = total(&p.run(steps, &|_, s| Some(s)).states);
            let off = |run: &RealtimeRun| (total(&run.states) - exact) / exact.abs();
            for (what, arrival) in [("one step late", &one_late as Arrival), ("a tenth lost", &tenth_lost)] {
                let summaries = |part: usize, way: SummaryWay, s: u64| arrival(100 + 2 * part + usize::from(way == SummaryWay::Down), s);
                let without = p.run(steps, arrival);
                for every in [1, 50] {
                    let with = p.balanced(steps, arrival, every, &summaries).0;
                    println!("{name}, {steps} steps, {what}, every {every}: {:.1e} -> {:.1e}; total {:+.1e} -> {:+.1e}", without.final_error, with.final_error, off(&without), off(&with));
                    if conserves && steps == 3000 {
                        assert!(with.final_error <= without.final_error / 10.0, "{name}, {what}, every {every}");
                        assert!(off(&with).abs() <= 1e-3 * off(&without).abs(), "{name}, {what}, every {every}");
                    }
                }
            }
        }
    }
}

/// The global model's device away for a while, messages to and from it lost, and a border over which nothing comes any more.
#[test]
fn what_is_lost_is_made_good_later() {
    let p = Problem::new(heat(16, 12, r(1, 4)), 4);
    let steps = 3000;
    let exact = p.run(steps, &|_, s| Some(s));
    let sum = |state: &[f64]| state.iter().sum::<f64>();
    let without = p.run(steps, &one_late);
    // away from step 500 to step 1500: nothing is corrected, and the parts go on; then all of it is
    let away = |_: usize, _: SummaryWay, s: u64| (!(500..1500).contains(&s)).then_some(s + 1);
    let (run, b) = p.balanced(steps, &one_late, 50, &away);
    assert!(b.exchanges.iter().all(|e| e.summaries == 60 && e.lost >= 20), "{:?}", b.exchanges);
    assert!(run.final_error < without.final_error / 1000.0);
    assert!(b.largest_correction > 0.0);
    // half of the messages to and from it are lost
    let (run, b) = p.balanced(steps, &one_late, 50, &|part, way, s| (drawn(2 * part + usize::from(way == SummaryWay::Up), s) % 2 == 0).then_some(s + 4));
    assert!(b.exchanges.iter().all(|e| e.lost >= 40));
    assert!(run.final_error < without.final_error / 1000.0, "{}", run.final_error);
    // one way between two parts is cut for good: the values are wrong there, and the total is right up to what flows wrong
    // in one period
    let cut = |i: usize, s: u64| if i == 0 && s > 100 { None } else { Some(s) };
    let (alone, (run, _)) = (p.run(steps, &cut), p.balanced(steps, &cut, 1, &|_, _, s| Some(s)));
    let off = |run: &RealtimeRun| (sum(&run.states[steps as usize - 1]) - sum(&exact.states[steps as usize - 1])).abs();
    println!("one way cut: error {:.1e} -> {:.1e}, total {:.1e} -> {:.1e}", alone.final_error, run.final_error, off(&alone), off(&run));
    assert!(off(&run) < off(&alone) / 100.0);
    // a message cannot arrive before it is sent
    let e = match &p.case {
        Case::Builtin(kind, inst, initial) => run_builtin_realtime_balanced(
            &[Arithmetic::F64; 4],
            kind,
            inst,
            initial,
            &p.table,
            5,
            &RealtimeOptions { tolerance: TOLERANCE, arrival: &|_, s| Some(s) },
            &BalanceOptions { every: 1, arrival: &|_, _, s| s.checked_sub(1) },
        ),
        _ => unreachable!(),
    };
    assert_eq!(e.unwrap_err().code.as_str(), "E_BAD_INPUT");
}

fn dyne(dir: &std::path::Path, args: &str) -> Result<String, String> {
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_dyne")).current_dir(dir).args(args.split_whitespace()).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).replace('\r', "");
    if o.status.success() {
        Ok(text(&o.stdout))
    } else {
        Err(text(&o.stderr))
    }
}

/// From the problem file to the report, in both modes: the plan's kind, its traffic, the check of its directory and the run.
#[test]
fn the_command_makes_checks_and_runs_it() {
    let dir = std::env::temp_dir().join(format!("dyne-flux-balance-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let problem = |kind: &str, more: &str| format!("[problem]\nkind = \"{kind}\"\ngrid = [16, 12]\nspacing = 0.05\ndt = 0.005\nsteps = 600\n\n{more}\n");
    for (name, text) in [
        ("heat", problem("heat", "[coefficients]\nalpha = 0.05")),
        ("wave", problem("wave", "[coefficients]\nc = 1")),
        ("lbm", problem("lbm", "[coefficients]\ntau = 0.8")),
        ("flow", problem("advection_upwind", "[flow]\nvelocity = [1.2, -0.6]")),
        ("poisson", problem("poisson", "[boundary]\nkind = \"fixed\"").replace("steps = 600", "steps = 1")),
        ("fourth", problem("fourth_order", "[coefficients]\nkappa = 0.000001")),
        ("turning", problem("advection_upwind", "[flow]\nvelocity_schedule = [[0, 1], [10, -1]]").replace("[16, 12]", "[24]")),
    ] {
        std::fs::write(dir.join(format!("{name}.toml")), text).unwrap();
    }
    // three boards, a computer that holds the global model only, and a network that makes messages one step late
    let map = "global_model: pc\nnetworks:\n  - {id: air, kind: wireless, bandwidth_bps: 10000000, latency_s: 0.006, devices: [b0, b1, b2, pc]}\ndevices:\n  - {id: b0, class: cpu, flops: 1000000000}\n  - {id: b1, class: cpu, flops: 1000000000}\n  - {id: b2, class: cpu, flops: 1000000000}\n  - {id: pc, class: cpu, parts: false}\n";
    std::fs::write(dir.join("map.yaml"), map).unwrap();
    let plan = |out: &str| dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(dir.join(out).join("plan.json")).unwrap()).unwrap();
    let solvers = "--ai-mode structure-native --convert-mode solvers";
    for name in ["heat", "wave", "lbm", "flow"] {
        let said = dyne(&dir, &format!("partition {name}.toml --devices map.yaml {solvers} -o {name}")).unwrap();
        assert!(said.contains("kind structure_native: ") && said.contains("the global model on pc balances what they exchange every 50 steps"), "{said}");
        assert!(said.contains("a split without a global model (--ai-mode exact) sends less"), "{said}");
        let p = plan(name);
        let g = p.global.as_ref().unwrap();
        assert_eq!((p.kind.as_str(), p.guarantees.equivalence.as_str(), p.guarantees.equivalence_reference.as_ref()), ("structure_native", "bit_exact", None));
        assert_eq!((g.kind.as_str(), g.device.as_str(), g.period_steps), ("flux_balance", "pc", 50));
        // per part one number for each neighbour, three that describe its values, and one back, every 50 of 200 steps in a second
        let numbers: u64 = (0..3).map(|k| p.interfaces.iter().filter(|i| i.a == k || i.b == k).count() as u64 + 4).sum();
        assert_eq!(p.traffic.total.summary, Rational::from_int(numbers * 8 * 200 / 50), "{name}");
        // the rest of the plan is that of the exact split
        dyne(&dir, &format!("partition {name}.toml --devices map.yaml -o {name}-exact")).unwrap();
        let exact = plan(&format!("{name}-exact"));
        assert!(exact.global.is_none() && exact.kind == "exact_partition");
        assert_eq!((&p.parts.iter().map(|x| &x.units).collect::<Vec<_>>(), p.traffic.total.interface), (&exact.parts.iter().map(|x| &x.units).collect::<Vec<_>>(), exact.traffic.total.interface));
        dyne(&dir, &format!("verify {name}")).unwrap();
        let said = dyne(&dir, &format!("run {name} --verify-single --stats {name}.json")).unwrap();
        assert!(said.contains("0 late, 0 lost; largest change of a cell: 0e0") && said.ends_with("equal to one device bit for bit: yes\n"), "{said}");
        // what the run sent is what the plan says (600 steps, whole periods)
        let stats = std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap();
        assert!(stats.contains(&format!("\"summary\":\"{}\"", p.traffic.total.summary.text())), "{stats}");
    }
    // the real-time mode: closer to one device than without, and waves are warned of
    let realtime = "--mode realtime --set latency_factor=1 --set tolerance=0.01";
    let error = |name: &str, more: &str| {
        dyne(&dir, &format!("partition {name}.toml --devices map.yaml {realtime} {more} -o late")).unwrap();
        dyne(&dir, "verify late").unwrap();
        let said = dyne(&dir, "run late").unwrap();
        let line = said.lines().find(|l| l.starts_with("relative L2 difference of the final state")).unwrap_or_else(|| panic!("{said}"));
        line.split(' ').find_map(|w| w.parse::<f64>().ok()).unwrap()
    };
    let (without, with) = (error("heat", ""), error("heat", &format!("{solvers} --set balance_every=20")));
    assert!(with < without / 5.0, "{without:e} -> {with:e}");
    for (name, warned) in [("wave", true), ("heat", false)] {
        let said = dyne(&dir, &format!("partition {name}.toml --devices map.yaml {realtime} {solvers} -o late")).unwrap();
        assert_eq!(said.contains("warning: when messages are late this equation's values can grow without bound"), warned, "{said}");
    }
    // what it is not for
    let refused = |args: &str, code: &str, why: &str| {
        let e = dyne(&dir, args).unwrap_err();
        assert!(e.contains(code) && e.contains(why), "{args}: {e}");
    };
    refused(&format!("partition poisson.toml --devices 3 {solvers} -o x"), "E_MODE_UNSUPPORTED", "global component of its own");
    refused(&format!("partition fourth.toml --devices 3 {solvers} -o x"), "E_MODE_UNSUPPORTED", "no balance is worked out");
    refused(&format!("partition turning.toml --devices 3 {solvers} -o x"), "E_MODE_UNSUPPORTED", "changes during the run");
    refused(&format!("partition heat.toml --devices 3 {solvers} --halo 2 -o x"), "E_BAD_INPUT", "--halo");
    refused("partition heat.toml --devices 3 --set balance_every=5 -o x", "E_BAD_INPUT", "--convert-mode solvers");
    refused("partition heat.toml --devices 3 --ai-mode structure-native --convert-mode solvers --set balance_every=0 -o x", "E_BAD_INPUT", "above 0");
    refused("partition heat/graph.dcg --devices 3 --ai-mode structure-native --convert-mode solvers -o x", "E_BAD_INPUT", "problem file");
    std::fs::write(dir.join("runtime.yaml"), "version: 1\nevents:\n  - {step: 5, stop_device: b1}\n").unwrap();
    refused("run heat --runtime runtime.yaml", "E_MODE_UNSUPPORTED", "without --runtime only");
    assert!(!dir.join("x").exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Heat with values exchanged stays within its first values whatever arrives (`docs/research/2027-01-01-late-values-stability.md`). The
/// global model adds to the field what was lost at the borders, so that argument ends with it: the plan must not claim it,
/// and a run does leave the range.
#[test]
fn a_plan_with_the_balancing_model_does_not_claim_what_holds_without_it() {
    let dir = std::env::temp_dir().join(format!("dyne-flux-balance-{}-claim", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("heat.toml"), "[problem]\nkind = \"heat\"\ngrid = [12, 8]\nspacing = 0.1\ndt = 0.002\nsteps = 30\n\n[coefficients]\nalpha = 1\n").unwrap();
    let stability = |out: &str| {
        let text = std::fs::read_to_string(dir.join(out).join("plan.json")).unwrap();
        dyne_split::plan::PartitionPlan::from_json(&text).unwrap().guarantees.stability
    };
    dyne(&dir, "partition heat.toml --devices 3 --mode realtime -o plain").unwrap();
    let plain = stability("plain");
    assert_eq!((&*plain.status, &*plain.method), ("verified", "weighted_mean_of_earlier_values"));
    dyne(&dir, "partition heat.toml --devices 3 --mode realtime --ai-mode structure-native --convert-mode solvers --allow-unverified -o balanced").unwrap();
    let balanced = stability("balanced");
    assert_eq!(balanced.status, "unverified", "{balanced:?}");
    dyne(&dir, "verify balanced").unwrap();
    // one half at 1 and the other at 0; of the messages to one side many are lost
    let Case::Builtin(name, instance, _) = heat(12, 8, r(1, 4)) else { unreachable!() };
    let first: Vec<f64> = (0..96).map(|k| if k % 12 < 6 { 1.0 } else { 0.0 }).collect();
    let p = Problem::new(Case::Builtin(name, instance, first), 2);
    let uneven = |i: usize, s: u64| if i == 0 && drawn(i, s) % 10 < 9 { None } else { Some(s) };
    let smallest = |run: &RealtimeRun| run.states.iter().flatten().fold(f64::INFINITY, |m, v| m.min(*v));
    assert_eq!(smallest(&p.run(60, &uneven)), 0.0);
    let left = smallest(&p.balanced(60, &uneven, 5, &|_, _, s| Some(s)).0);
    assert!(left < -0.04, "{left}");
    std::fs::remove_dir_all(&dir).unwrap();
}
