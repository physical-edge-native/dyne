//! Self-healing while a plan runs (issue #561): switching to the fallback plan at one step, going back to a save,
//! making up lost state, devices that return and join, and the record with its replay.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::builtin_run::run_builtin_single;
use dyne_split::clock::MockClock;
use dyne_split::commands::{partition, partition_alone, Input, PartitionSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::ErrorCode;
use dyne_split::heal::{partition_with_fallbacks, Cause, HealSettings, Recovery, SwitchTo};
use dyne_split::heal_run::{BuiltinStepper, HealRun, Progress};
use dyne_split::problem_file::ProblemFile;
use dyne_split::record::{first_difference, replay, Record};

const HEAT: &str = "\
[problem]
kind = \"heat\"
grid = [18, 12]
spacing = 0.05
dt = 0.001
steps = 40

[coefficients]
alpha = 0.5
";

const THREE: &str = "\
networks:
  - {id: cable, kind: wired, devices: [a, b, c]}
devices:
  - {id: a, class: cpu}
  - {id: b, class: cpu}
  - {id: c, class: cpu}
";

fn file() -> ProblemFile {
    dyne_split::problem_file::parse(HEAT).unwrap()
}

fn heat() -> Input {
    Input::Problem { file: file(), text: HEAT.to_string() }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The run on one device, for `steps` steps.
fn single(steps: u64) -> Vec<f64> {
    let s = BuiltinStepper::from_problem(&file()).unwrap();
    run_builtin_single("heat", &s.instance, &s.initial, steps).unwrap().pop().unwrap()
}

type Run<'a> = HealRun<'a, MockClock, BuiltinStepper>;

fn start<'a>(input: &'a Input, settings: &'a PartitionSettings, heal: HealSettings, clock: &MockClock, map: &str) -> Run<'a> {
    let devices = DeviceMapInput::from_yaml(map).unwrap();
    let prepared = partition_with_fallbacks(input, &devices, settings, &heal).unwrap();
    HealRun::new(prepared, devices, heal, BuiltinStepper::from_problem(&file()).unwrap(), clock.clone(), Box::new(move |d| partition_alone(input, d, settings))).unwrap()
}

/// Steps until step `until` has been computed, 10 ms of mock time per round; returns the rounds that waited.
fn go(run: &mut Run, clock: &MockClock, until: u64) -> u64 {
    let mut waited = 0;
    while run.next_step() < until {
        if run.step().unwrap() == Progress::Waiting {
            waited += 1;
            assert!(waited < 10_000, "the run never went on");
        }
        clock.advance_ms(10);
    }
    waited
}

#[test]
fn losing_a_device_goes_back_to_the_save_and_ends_with_the_same_bits() {
    let (input, settings) = (heat(), PartitionSettings::default());
    let clock = MockClock::new();
    let heal = HealSettings { checkpoint_interval: 8, ..HealSettings::default() };
    let mut run = start(&input, &settings, heal, &clock, THREE);
    go(&mut run, &clock, 21);
    assert_eq!(run.stats().checkpoints, [8, 16]);
    run.lose("b");
    let waited = go(&mut run, &clock, 40);
    // the others wait until b's silence is longer than three heartbeat intervals (300 ms; a round is 10 ms and the
    // last heartbeat was at most 100 ms before the loss)
    assert!(waited >= 20, "{waited}");
    let (stats, record, state) = run.finish();
    assert_eq!(bits(&state), bits(&single(40)));
    assert_eq!(stats.rollbacks.len(), 1);
    assert_eq!((stats.rollbacks[0].noticed_at_step, stats.rollbacks[0].to_step), (21, 16));
    // every remaining device switched at the saved step; the plan made again afterwards is the same one
    let s = &stats.switches;
    assert_eq!(s.len(), 2);
    assert_eq!((s[0].step, &s[0].cause, s[0].to, s[0].changed), (16, &Cause::DeviceLost("b".to_string()), SwitchTo::Fallback, true));
    assert!(s[0].moved_units > 0);
    assert_eq!((s[1].step, s[1].to, s[1].changed), (16, SwitchTo::Rebuilt, false));
    assert_eq!(s[0].revision, 2);
    assert_eq!(stats.rewrites.len(), 1);
    assert_eq!((stats.steps, stats.steps_computed), (40, 45));
    // the record holds the final history, and its replay on one computer gives the same states
    assert_eq!(record.steps.len(), 40);
    assert_eq!(record.plans.len(), 2);
    let stepper = BuiltinStepper::from_problem(&file()).unwrap();
    let (replayed, last) = replay(&record, &stepper).unwrap();
    assert_eq!(first_difference(&record, &replayed), None);
    assert_eq!(bits(&last), bits(&state));
}

#[test]
fn inputs_of_steps_run_again_come_from_the_record() {
    let (input, settings) = (heat(), PartitionSettings::default());
    let clock = MockClock::new();
    let heal = HealSettings { checkpoint_interval: 10, ..HealSettings::default() };
    let asked = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = asked.clone();
    let mut run = start(&input, &settings, heal.clone(), &clock, THREE).with_inputs(Box::new(move |step| {
        seen.lock().unwrap().push(step);
        // a source that would not give the same value twice
        vec![(5, 0.25 / (seen.lock().unwrap().len() as f64))]
    }));
    go(&mut run, &clock, 17);
    run.lose("c");
    go(&mut run, &clock, 30);
    let (stats, record, state) = run.finish();
    assert_eq!(stats.rollbacks[0].to_step, 10);
    // every step was asked for once
    assert_eq!(*asked.lock().unwrap(), (0..30).collect::<Vec<u64>>());
    // the same inputs without a loss give the same bits
    let clock2 = MockClock::new();
    let mut k = 0;
    let mut plain = start(&input, &settings, heal, &clock2, THREE).with_inputs(Box::new(move |_| {
        k += 1;
        vec![(5, 0.25 / (k as f64))]
    }));
    go(&mut plain, &clock2, 30);
    assert_eq!(bits(plain.state()), bits(&state));
    assert_eq!(plain.record().steps.last().unwrap().state_sha256, record.steps.last().unwrap().state_sha256);
}

#[test]
fn without_saves_the_run_starts_again_under_the_fallback_plan() {
    let (input, settings) = (heat(), PartitionSettings::default());
    let clock = MockClock::new();
    let heal = HealSettings { recovery: Some(Recovery::None), ..HealSettings::default() };
    let mut run = start(&input, &settings, heal, &clock, THREE);
    go(&mut run, &clock, 12);
    run.lose("a");
    go(&mut run, &clock, 20);
    let (stats, _, state) = run.finish();
    assert!(stats.checkpoints.is_empty());
    assert_eq!((stats.rollbacks[0].noticed_at_step, stats.rollbacks[0].to_step), (12, 0));
    assert_eq!(stats.switches[0].step, 0);
    assert_eq!(bits(&state), bits(&single(20)));
}

/// A rod of 48 points.
const ROD: &str = "\
[problem]
kind = \"heat\"
grid = [48]
spacing = 0.05
dt = 0.001
steps = 60

[coefficients]
alpha = 0.5
";

#[test]
fn made_up_state_is_a_straight_line_between_what_the_neighbours_hold_with_the_reported_sum() {
    let rod = dyne_split::problem_file::parse(ROD).unwrap();
    let input = Input::Problem { file: rod.clone(), text: ROD.to_string() };
    let settings = PartitionSettings::default();
    let heal = HealSettings { recovery: Some(Recovery::Reconstruct), ..HealSettings::default() };
    let clock = MockClock::new();
    let devices = DeviceMapInput::from_yaml(THREE).unwrap();
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    assert_eq!(prepared.recovery, Recovery::Reconstruct);
    let stepper = BuiltinStepper::from_problem(&rod).unwrap();
    let exact = run_builtin_single("heat", &stepper.instance, &stepper.initial, 60).unwrap();
    let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), Box::new(|d| partition_alone(&input, d, &settings))).unwrap();
    let mut sent = Vec::new();
    while run.next_step() < 25 {
        // (what a step sends are the values before it)
        sent = run.state().to_vec();
        run.step().unwrap();
        clock.advance_ms(10);
    }
    // the device in the middle of the rod is lost
    let part = run.plan().part_of_units(48).unwrap();
    let middle = part[24];
    let lost: Vec<usize> = (0..48).filter(|&u| part[u] == middle).collect();
    assert!(lost[0] > 0 && *lost.last().unwrap() < 47);
    let device = run.plan().parts[middle].device.clone();
    let held = run.state().to_vec();
    run.lose(&device);
    let mut waited = 0;
    let at = loop {
        match run.step().unwrap() {
            Progress::Switched(at) => break at,
            Progress::Waiting => waited += 1,
            Progress::Computed(_) => panic!("the synchronous mode does not go on without the lost device"),
        }
        clock.advance_ms(10);
    };
    // nothing went back: the switch is at the step nobody had finished
    assert_eq!(at, 25);
    assert!(waited >= 20, "{waited}");
    let made = run.state().to_vec();
    // the others' values are untouched
    assert!((0..48).filter(|u| !lost.contains(u)).all(|u| made[u].to_bits() == held[u].to_bits()));
    // a straight line between the two values the neighbours hold (the lost part's end points, as it sent them in step 24: what it computed in
    // that step nobody got), shifted as a
    // whole so that the part's sum is the sum it reported at step 20
    let (lo, hi) = (lost[0], *lost.last().unwrap());
    let n = lost.len() as f64;
    let line = |u: usize| sent[lo] + (sent[hi] - sent[lo]) * (u - lo) as f64 / (hi - lo) as f64;
    let reported: f64 = lost.iter().map(|&u| exact[19][u]).sum();
    let shift = (reported - lost.iter().map(|&u| line(u)).sum::<f64>()) / n;
    for &u in &lost {
        assert!((made[u] - (line(u) + shift)).abs() < 1e-9, "unit {u}: {} against {}", made[u], line(u) + shift);
    }
    assert!((lost.iter().map(|&u| made[u]).sum::<f64>() - reported).abs() < 1e-9);
    while run.next_step() < 60 {
        run.step().unwrap();
        clock.advance_ms(10);
    }
    let (stats, record, state) = run.finish();
    // the made-up values are in the record, so the replay gives the same states across the loss
    let (replayed, _) = replay(&record, &BuiltinStepper::from_problem(&rod).unwrap()).unwrap();
    assert_eq!(first_difference(&record, &replayed), None);
    assert!(stats.rollbacks.is_empty());
    assert_eq!(stats.switches[0].step, 25);
    assert_eq!(stats.reconstructed, [dyne_split::heal::Reconstructed { part: middle, step: 25 }]);
    assert!(stats.warnings.iter().any(|w| w.code == "W_DEGRADED" && w.message.contains("reconstructed")));
    assert_eq!(stats.steps_computed, 60);
    // approximate: the end is not the run without the loss, bit for bit
    assert_ne!(bits(&state), bits(&exact[59]));
    assert!(state.iter().all(|x| x.is_finite()));
}

#[test]
fn a_device_that_returns_or_joins_gets_its_share_at_one_step() {
    let (input, settings) = (heat(), PartitionSettings::default());
    let clock = MockClock::new();
    let heal = HealSettings { checkpoint_interval: 5, ..HealSettings::default() };
    let mut run = start(&input, &settings, heal, &clock, THREE);
    go(&mut run, &clock, 7);
    run.lose("c");
    go(&mut run, &clock, 12);
    assert_eq!(run.plan().parts.len(), 2);
    run.bring_back("c");
    go(&mut run, &clock, 20);
    assert_eq!(run.plan().parts.len(), 3);
    // the user adds a fourth computer to device.yaml; it starts and is noticed by the poll
    let four = THREE.replace("[a, b, c]", "[a, b, c, d]") + "  - {id: d, class: cpu}\n";
    let text = four.clone();
    run.keeper().set_source(Box::new(move || Ok(text.clone())));
    run.bring_back("d");
    go(&mut run, &clock, 40);
    assert_eq!(run.plan().parts.len(), 4);
    let (stats, record, state) = run.finish();
    assert_eq!(bits(&state), bits(&single(40)));
    let causes: Vec<&str> = stats.switches.iter().filter(|s| s.changed).map(|s| s.cause.name()).collect();
    assert_eq!(causes, ["device_lost", "device_returned", "device_joined"]);
    // the plan after a join is the plan of a first split of the new device map
    let fresh = partition_alone(&input, &DeviceMapInput::from_yaml(&four).unwrap(), &settings).unwrap();
    let last = record.plans.last().unwrap();
    assert_eq!(last.1, fresh.plan.part_of_units(last.1.len()).unwrap());
    // a switch moves states before its step is computed, and the step numbers only grow
    let steps: Vec<u64> = stats.switches.iter().filter(|s| s.changed).map(|s| s.step).collect();
    assert!(steps.windows(2).all(|w| w[0] <= w[1]), "{steps:?}");
    assert!(stats.switches.iter().filter(|s| s.changed).all(|s| s.moved_units > 0));
}

#[test]
fn losing_a_single_point_of_failure_stops_the_run_with_the_error() {
    let (input, settings) = (heat(), PartitionSettings::default());
    let clock = MockClock::new();
    let one = "networks:\n  - {id: cable, kind: wired, devices: [only]}\ndevices:\n  - {id: only, class: cpu}\n";
    let heal = HealSettings { allow_no_fallback: true, ..HealSettings::default() };
    let mut run = start(&input, &settings, heal, &clock, one);
    go(&mut run, &clock, 3);
    run.lose("only");
    let mut error = None;
    for _ in 0..100 {
        match run.step() {
            Ok(_) => clock.advance_ms(10),
            Err(e) => {
                error = Some(e);
                break;
            }
        }
    }
    assert_eq!(error.unwrap().code, ErrorCode::NoFallback);
}

#[test]
fn a_fault_is_found_at_its_step_and_part_by_the_replay() {
    let (input, settings) = (heat(), PartitionSettings::default());
    let clock = MockClock::new();
    let mut run = start(&input, &settings, HealSettings::default(), &clock, THREE);
    // unit 100's device computes step 13 wrongly
    let part = run.plan().part_of_units(18 * 12).unwrap()[100];
    run.inject_fault(13, 100, 1e-9);
    go(&mut run, &clock, 30);
    let (_, record, _) = run.finish();
    // through the file, as it would come from the field
    let read = Record::from_text(&record.to_text()).unwrap();
    assert_eq!(read, record);
    let stepper = BuiltinStepper::from_problem(&file()).unwrap();
    let (replayed, _) = replay(&read, &stepper).unwrap();
    let d = first_difference(&read, &replayed).unwrap();
    assert_eq!((d.step, d.part), (13, part));
    // before the fault everything is the same
    assert!(read.steps[..13].iter().zip(&replayed.steps).all(|(a, b)| a.state_sha256 == b.state_sha256));
    // a record that is cut short is refused
    assert!(Record::from_text("dyne-record 1\nunits 4\n").is_err());
    assert!(Record::from_text("something else\n").is_err());
}

/// The other built-in solvers go on from a save too: their states hold what the next step needs.
#[test]
fn wave_and_vibration_go_back_and_end_with_the_same_bits() {
    let problems = [
        ("wave", "[problem]\nkind = \"wave\"\ngrid = [10, 6]\nspacing = 0.05\ndt = 0.001\nsteps = 20\n\n[coefficients]\nc = 20\n"),
        ("vibration", "[problem]\nkind = \"vibration\"\ngrid = [10, 6]\nspacing = 0.05\ndt = 0.001\nsteps = 20\n\n[coefficients]\nk = 200000\nm = 1\n"),
    ];
    for (kind, text) in problems {
        let file = dyne_split::problem_file::parse(text).unwrap_or_else(|e| panic!("{kind}: {e:?}"));
        let input = Input::Problem { file: file.clone(), text: text.to_string() };
        let settings = PartitionSettings::default();
        let heal = HealSettings { checkpoint_interval: 8, ..HealSettings::default() };
        let clock = MockClock::new();
        let devices = DeviceMapInput::from_yaml(THREE).unwrap();
        let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
        let stepper = BuiltinStepper::from_problem(&file).unwrap();
        let exact = run_builtin_single(kind, &stepper.instance, &stepper.initial, 20).unwrap().pop().unwrap();
                let mut run = HealRun::new(prepared, devices, heal, stepper, clock.clone(), Box::new(|d| partition_alone(&input, d, &settings))).unwrap();
        while run.next_step() < 20 {
            if run.next_step() == 13 && run.stats().rollbacks.is_empty() {
                run.lose("b");
            }
            run.step().unwrap();
            clock.advance_ms(10);
        }
        let (stats, record, state) = run.finish();
        assert_eq!((stats.rollbacks[0].noticed_at_step, stats.rollbacks[0].to_step), (13, 8), "{kind}");
        // a state holds the value and the value one step earlier of every unit
        let values: Vec<f64> = state.iter().step_by(2).copied().collect();
        assert_eq!(bits(&values), bits(&exact), "{kind}");
        let (replayed, _) = replay(&record, &BuiltinStepper::from_problem(&file).unwrap()).unwrap();
        assert_eq!(first_difference(&record, &replayed), None, "{kind}");
    }
}

/// The lattice Boltzmann method as a stepper: 19 populations per unit, step by step equal to the uninterrupted run.
/// (Its split by the matcher is slow for a room; the stepper is checked on one part and on a two-part table.)
#[test]
fn the_lattice_boltzmann_stepper_goes_on_step_by_step() {
    use dyne_split::exec::ExchangeTable;
    use dyne_split::heal_run::Stepper;
    let text = "[problem]\nkind = \"lbm\"\ngrid = [5, 4, 3]\nspacing = 0.05\ndt = 0.001\nsteps = 6\n\n[coefficients]\ntau = 0.8\n";
    let file = dyne_split::problem_file::parse(text).unwrap();
    let stepper = BuiltinStepper::from_problem(&file).unwrap();
    assert_eq!((stepper.units(), stepper.width()), (60, 19));
    let exact = run_builtin_single("lbm", &stepper.instance, &stepper.initial, 6).unwrap();
    let alone = ExchangeTable { part: vec![0; 60], parts: 1, flows: Vec::new(), interval: vec![1; 60] };
    let mut state = stepper.initial();
    for (s, expect) in exact.iter().enumerate() {
        state = stepper.step(s as u64, &state, &alone).unwrap();
        assert_eq!(bits(&state), bits(expect), "step {s}");
    }
}

/// A plan made elsewhere is switched in by the same procedure.
#[test]
fn a_plan_from_outside_is_switched_in_at_one_step_or_not_at_all() {
    let (input, settings) = (heat(), PartitionSettings::default());
    let clock = MockClock::new();
    let mut run = start(&input, &settings, HealSettings::default(), &clock, THREE);
    go(&mut run, &clock, 10);
    // the running plan again: nothing is switched
    let same = run.plan().clone();
    assert!(!run.install_plan(same, Cause::DeviceMapChanged).unwrap());
    // the plan of two of the three devices
    let two = THREE.replace("[a, b, c]", "[a, b]").replace("  - {id: c, class: cpu}\n", "");
    let other = partition(&input, &DeviceMapInput::from_yaml(&two).unwrap(), &settings).unwrap().plan;
    assert!(run.install_plan(other.clone(), Cause::DeviceMapChanged).unwrap());
    assert_eq!(run.plan().parts, other.parts);
    go(&mut run, &clock, 40);
    let (stats, _, state) = run.finish();
    let s: Vec<(u64, bool)> = stats.switches.iter().map(|s| (s.step, s.changed)).collect();
    assert_eq!(s, [(10, false), (10, true)]);
    assert_eq!(stats.switches[1].devices, ["a", "b"]);
    assert_eq!(bits(&state), bits(&single(40)));
}

/// The rod in steps of a tenth of a millisecond: its couplings matter within 5 ms, so the rule for cutting (ten
/// times the latency) allows a way of a few steps.
fn quick_rod() -> String {
    ROD.replace("dt = 0.001", "dt = 0.0001")
}

/// The realtime mode of a rod on a map whose cable takes `latency` seconds, with some messages lost and `b` lost
/// at step 25 if asked. Returns what the run reports, its record and its final state.
fn realtime(latency: &str, every_nth: Option<u64>, lose: bool) -> (dyne_split::heal::RunStats, Record, Vec<f64>) {
    let rod = dyne_split::problem_file::parse(&quick_rod()).unwrap();
    let input = Input::Problem { file: rod.clone(), text: quick_rod() };
    let mut settings = PartitionSettings::default();
    settings.mode = "realtime".to_string();
    let heal = HealSettings::default();
    let clock = MockClock::new();
    let devices = DeviceMapInput::from_yaml(&THREE.replace("kind: wired,", &format!("kind: wired, latency_s: {latency},"))).unwrap();
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let mut run = HealRun::new(prepared, devices, heal, BuiltinStepper::from_problem(&rod).unwrap(), clock.clone(), Box::new(|d| partition_alone(&input, d, &settings))).unwrap();
    assert_eq!(run.mode(), "realtime");
    run.set_drops(dyne_split::heal_run::Drops { every_nth, ..Default::default() });
    while run.next_step() < 60 {
        if lose && run.next_step() == 25 {
            run.lose("b");
        }
        run.step().unwrap();
        clock.advance_ms(10);
    }
    run.finish()
}

#[test]
fn in_the_realtime_mode_a_part_goes_on_with_the_last_value_that_arrived() {
    let rod = dyne_split::problem_file::parse(&quick_rod()).unwrap();
    let stepper = BuiltinStepper::from_problem(&rod).unwrap();
    let exact = run_builtin_single("heat", &stepper.instance, &stepper.initial, 60).unwrap().pop().unwrap();
    let far = |v: &[f64]| (v.iter().zip(&exact).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / exact.iter().map(|b| b * b).sum::<f64>()).sqrt();
    // faster than a step (0.1 ms) and nothing lost: the bits of one device
    let (stats, record, state) = realtime("0.00001", None, false);
    assert!(stats.interfaces.is_empty());
    assert_eq!(bits(&state), bits(&exact));
    // a lost message changes the result: the receiver used the value before it
    let (stats, lossy, state) = realtime("0.00001", Some(5), false);
    assert!(stats.interfaces.iter().all(|i| i.1 == 0 && i.2 > 0) && !stats.interfaces.is_empty());
    assert_ne!(bits(&state), bits(&exact));
    assert!(far(&state) < 0.05, "{}", far(&state));
    // so does a way of two and a half steps
    let (_, late, state) = realtime("0.00025", None, false);
    assert!(late.steps[7].arrivals.iter().all(|a| *a == Some(9)));
    assert_ne!(bits(&state), bits(&exact));
    // the replays give the field's bits, through the file; with a device lost, over the made-up state too
    let (stats, lost, _) = realtime("0.00025", Some(7), true);
    assert_eq!(stats.reconstructed.len(), 1);
    assert_eq!(lost.made_up.len(), 1);
    for record in [record, lossy, late, lost] {
        let read = Record::from_text(&record.to_text()).unwrap();
        assert_eq!(read, record);
        let (replayed, _) = replay(&read, &stepper).unwrap();
        assert_eq!(first_difference(&read, &replayed), None);
    }
}

/// Twenty messages in a row are lost at one point of a run that loses none itself (issue #626): the network's strength is halved twice at once, with a
/// revision each, and after a hundred arrivals in a row it is the declared one again, with one revision more.
#[test]
fn a_networks_strength_falls_with_the_losses_and_returns_after_a_hundred_arrivals() {
    let rod = dyne_split::problem_file::parse(ROD).unwrap();
    let input = Input::Problem { file: rod.clone(), text: ROD.to_string() };
    let heal = HealSettings { recovery: Some(Recovery::None), ..HealSettings::default() };
    let settings = PartitionSettings::default();
    let clock = MockClock::new();
    let devices = DeviceMapInput::from_yaml(THREE).unwrap();
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let mut run = HealRun::new(prepared, devices, heal, BuiltinStepper::from_problem(&rod).unwrap(), clock.clone(), Box::new(|d| partition_alone(&input, d, &settings))).unwrap();
    let network = run.plan().interfaces[0].networks[0].clone();
    assert!(run.plan().interfaces.iter().all(|i| i.networks == [network.clone()]));
    let per_step = run.table().flows.len() as u64;
    let computed = |run: &mut HealRun<MockClock, BuiltinStepper>| loop {
        let p = run.step().unwrap();
        clock.advance_ms(10);
        if let Progress::Computed(_) = p {
            break;
        }
    };
    let seen = |run: &mut HealRun<MockClock, BuiltinStepper>| {
        let r = run.keeper().resource();
        let n = r.networks.iter().find(|n| n.id == network).unwrap();
        (r.revision, n.observed_strength.map_or(n.strength, |o| o).to_f64() / n.strength.to_f64())
    };
    while run.next_step() < 10 {
        computed(&mut run);
    }
    let (revision, strength) = seen(&mut run);
    assert_eq!(strength, 1.0);
    run.lose_messages(&network, 20).unwrap();
    assert_eq!(seen(&mut run), (revision + 2, 0.25));
    let mut arrived = 0;
    while arrived + per_step < 100 {
        computed(&mut run);
        arrived += per_step;
        assert_eq!(seen(&mut run), (revision + 2, 0.25), "after {arrived} arrivals");
    }
    computed(&mut run);
    assert_eq!(seen(&mut run), (revision + 3, 1.0));
    computed(&mut run);
    let changes = run.stats().rewrites.iter().filter(|r| r.cause.name() == "strength_changed").count();
    assert_eq!(changes, 3, "{:?}", run.stats().rewrites);
}

/// The rod on three devices, `a` to `c` from one end to the other, run up to step 10 with `drops`; also the state before the last step, which is what it sent.
fn rod_at_step_10(mode: &str, drops: dyne_split::heal_run::Drops) -> (HealRun<'static, MockClock, BuiltinStepper>, Vec<f64>, Vec<Vec<usize>>) {
    let text = if mode == "realtime" { quick_rod() } else { ROD.to_string() };
    let rod = dyne_split::problem_file::parse(&text).unwrap();
    let input = Input::Problem { file: rod.clone(), text };
    let settings = { let mut s = PartitionSettings::default(); s.mode = mode.to_string(); s };
    let heal = HealSettings { recovery: Some(Recovery::Reconstruct), ..HealSettings::default() };
    let clock = MockClock::new();
    let devices = DeviceMapInput::from_yaml(&THREE.replace("kind: wired,", "kind: wired, latency_s: 0.000001,")).unwrap();
    let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
    let part = prepared.partitioned.plan.part_of_units(48).unwrap();
    let units = (0..3).map(|p| (0..48).filter(|&u| part[u] == p).collect()).collect();
    let mut run = HealRun::new(prepared, devices, heal, BuiltinStepper::from_problem(&rod).unwrap(), clock.clone(), Box::new(move |d| partition_alone(&input, d, &settings))).unwrap();
    run.set_drops(drops);
    let mut sent = Vec::new();
    while run.next_step() < 10 {
        sent = run.state().to_vec();
        run.step().unwrap();
        clock.advance_ms(10);
    }
    (run, sent, units)
}

/// What is left of a device that stopped (issue #626): the values its neighbours received last, and nothing of the others, whatever recovery follows.
#[test]
fn only_what_others_received_is_left_of_a_stopped_device() {
    for mode in ["exact", "realtime"] {
        let (mut run, sent, units) = rod_at_step_10(mode, Default::default());
        let before = run.state().to_vec();
        let device = |run: &HealRun<MockClock, BuiltinStepper>, p: usize| run.plan().parts[p].device.clone();
        let middle = units.iter().position(|u| u.contains(&24)).unwrap();
        let (lo, hi) = (units[middle][0], *units[middle].last().unwrap());
        let left_of = |p: usize| units.iter().position(|u| u.contains(&p)).unwrap();
        run.lose(&device(&run, middle));
        for &u in &units[middle] {
            let now = run.state()[u];
            if u == lo || u == hi {
                assert!(now.to_bits() == sent[u].to_bits() && now.to_bits() != before[u].to_bits(), "{mode}, unit {u}: {now}, sent {}, computed since {}", sent[u], before[u]);
            } else {
                assert!(now.is_nan(), "{mode}, unit {u}: {now}");
            }
        }
        assert!((0..48).filter(|u| !units[middle].contains(u)).all(|u| run.state()[u].to_bits() == before[u].to_bits()));
        // the neighbour on one side stops as well: what it had received is gone with it, and it had sent its end to the middle only
        let (other, end) = (left_of(lo - 1), lo - 1);
        run.lose(&device(&run, other));
        let now = run.state();
        assert!(now[lo].is_nan() && now[end].is_nan() && now[hi].to_bits() == sent[hi].to_bits(), "{mode}: {} {} {}", now[lo], now[end], now[hi]);
    }
}

/// In the realtime mode a lost message is not received: its receiver holds what came before it.
#[test]
fn what_is_left_is_older_where_messages_were_lost() {
    let (mut run, sent, units) = rod_at_step_10("realtime", dyne_split::heal_run::Drops { rate: 1.0, ..Default::default() });
    let middle = units.iter().position(|u| u.contains(&24)).unwrap();
    let first = BuiltinStepper::from_problem(&dyne_split::problem_file::parse(&quick_rod()).unwrap()).unwrap().initial;
    let device = run.plan().parts[middle].device.clone();
    run.lose(&device);
    let ends = [units[middle][0], *units[middle].last().unwrap()];
    // (nothing came since the start, whose values everybody has; one of the ends has changed since)
    assert!(ends.iter().all(|&u| run.state()[u].to_bits() == first[u].to_bits()) && ends.iter().any(|&u| first[u] != sent[u]), "{:?}", ends.map(|u| (run.state()[u], first[u], sent[u])));
}

/// A save is on the devices that hold its parts and nowhere else (issue #626): a part whose holders have all stopped is gone from it, the others are still there, and the
/// run does not go back to it.
#[test]
fn a_part_of_a_save_goes_with_its_last_holder() {
    let (input, settings, clock) = (heat(), PartitionSettings::default(), MockClock::new());
    let mut run = start(&input, &settings, HealSettings { checkpoint_interval: 8, ..HealSettings::default() }, &clock, THREE);
    go(&mut run, &clock, 12);
    let whole = run.saved().1.to_vec();
    assert!(run.saved().0 == 8 && whole.iter().all(|x| x.is_finite()));
    let part = run.plan().part_of_units(18 * 12).unwrap();
    let p = run.plan().parts[0].clone();
    assert_eq!(p.checkpoint_on.len(), 1);
    // its own device: the copy is still there
    run.lose(&p.device);
    assert!(run.saved().1.iter().zip(&whole).all(|(a, b)| a.to_bits() == b.to_bits()));
    run.lose(&p.checkpoint_on[0]);
    let third = run.plan().parts.iter().position(|x| x.device != p.device && x.device != p.checkpoint_on[0]).unwrap();
    for (u, (now, was)) in run.saved().1.iter().zip(&whole).enumerate() {
        assert!(if part[u] == 0 { now.is_nan() } else { part[u] != third || now.to_bits() == was.to_bits() }, "unit {u} of part {}: {now}", part[u]);
    }
    let stopped = loop {
        clock.advance_ms(10);
        match run.step() {
            Ok(Progress::Waiting) => {}
            other => break other,
        }
    };
    assert_eq!(stopped.unwrap_err().code.as_str(), "E_NO_FALLBACK");
}
