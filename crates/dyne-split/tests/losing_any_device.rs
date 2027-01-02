//! Whichever device is lost, and whenever: the run goes back to the latest save and ends with the bits of a run without a
//! loss.
//!
//! There is a loss after every single save of the run, right after it, in the middle or right before the next one, each time
//! of the next device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

use dyne_split::builtin_run::run_builtin_single;
use dyne_split::clock::MockClock;
use dyne_split::commands::{partition_alone, Input, PartitionSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::heal::{partition_with_fallbacks, HealSettings};
use dyne_split::heal_run::{BuiltinStepper, HealRun, Progress};

const STEPS: u64 = 610;
const SAVE: u64 = 20;

#[test]
fn every_loss_goes_back_to_the_latest_save_and_keeps_the_bits() {
    for (kind, rest) in [("heat", "alpha = 0.3"), ("wave", "c = 2")] {
        let text = format!("[problem]\nkind = \"{kind}\"\ngrid = [11, 9]\nspacing = 0.1\ndt = 0.005\nsteps = {STEPS}\n\n[coefficients]\n{rest}\n");
        let file = dyne_split::problem_file::parse(&text).unwrap_or_else(|e| panic!("{e}"));
        let stepper = || BuiltinStepper::from_problem(&file).unwrap();
        let s = stepper();
        let whole: Vec<u64> = run_builtin_single(kind, &s.instance, &s.initial, STEPS).unwrap().pop().unwrap().iter().map(|x| x.to_bits()).collect();
        let input = Input::Problem { file: file.clone(), text: text.clone() };
        let settings = PartitionSettings::default();
        let devices = DeviceMapInput::from_yaml("networks:\n  - {id: bus, kind: wired, devices: [x, y, z]}\ndevices:\n  - {id: x, class: cpu}\n  - {id: y, class: cpu}\n  - {id: z, class: cpu}\n").unwrap();
        for k in 1..STEPS / SAVE {
            // (the second problem after every fourth save)
            if kind == "heat" || k % 4 == 1 {
                let at = k * SAVE + [1, SAVE / 2, SAVE - 1][(k / 3 % 3) as usize];
                let lost = ["x", "y", "z"][(k % 3) as usize];
                let heal = HealSettings { checkpoint_interval: SAVE, ..HealSettings::default() };
                let clock = MockClock::new();
                let prepared = partition_with_fallbacks(&input, &devices, &settings, &heal).unwrap();
                let mut run = HealRun::new(prepared, devices.clone(), heal, stepper(), clock.clone(), Box::new(|d| partition_alone(&input, d, &settings))).unwrap();
                let mut waited = 0;
                let mut gone = false;
                while run.next_step() < STEPS {
                    if run.next_step() == at && !gone {
                        run.lose(lost);
                        gone = true;
                    }
                    if run.step().unwrap() == Progress::Waiting {
                        waited += 1;
                        assert!(waited < 1000, "the run never went on");
                    }
                    clock.advance_ms(10);
                }
                let (stats, _, state) = run.finish();
                let what = format!("{kind}, {lost} lost at step {at}");
                assert_eq!(stats.rollbacks.iter().map(|r| (r.noticed_at_step, r.to_step)).collect::<Vec<_>>(), [(at, at / SAVE * SAVE)], "{what}");
                // (the wave's state also holds the value one step earlier)
                let values = state.iter().step_by(state.len() / whole.len());
                assert!(values.map(|x| x.to_bits()).eq(whole.iter().copied()), "{what}: other bits than without a loss");
                assert_eq!(stats.steps_computed, STEPS + at % SAVE, "{what}: only the steps since the save are computed again");
            }
        }
    }
}
