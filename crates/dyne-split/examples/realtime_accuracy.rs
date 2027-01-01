//! What late and lost messages cost a converted model, over a grid of delays and losses: the measurements of
//! `docs/design/2027-01-01-converted-models-in-realtime.md` (issue #590).
//!
//! ```text
//! cargo run --release -p dyne-split --example realtime_accuracy -- DIR [STEPS] [--inputs FOLDER] [--once]
//! ```
//!
//! The second table has every message in time but for one or two steps in a row in which something is lost: all messages, or the one
//! that matters most. That is the case of a model used every 0.1 to 0.2 seconds over a radio network, where a message needs
//! milliseconds. It gives the largest error in the steps of the loss and the error after as many steps more.
//!
//! `DIR`: what `dyne partition --ai-mode structure-native` wrote (for either mode). Every message takes the same number of whole
//! steps. `--once`: a problem's model gets a moving input in every step instead of its own output. The error of a step is `|late - synchronous| / |synchronous|` over all outputs. For a model that is used once per input the
//! table also gives the error of the whole synchronous answer, as old as the messages are late. For a model that goes on from
//! its own output it gives the mean error of the last tenth of the steps over that of the tenth before.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::VecDeque;
use std::path::Path;

use dyne_split::error::SplitResult;
use dyne_split::sn::mailbox::{all_late, Loss, Mailboxes};
use dyne_split::sn::realtime::{distance, moving, series, series_with, Given, Model, Numbers, Rows};
use dyne_split::sn::run::Loaded;

const SEEDS: [u64; 3] = [1, 2, 3];

fn table<M: Model>(model: &M, given: &Given<'_>, steps: u64) -> SplitResult<()> {
    let once = matches!(given, Given::Series(_));
    println!("{steps} steps, {} workers, seeds {SEEDS:?} for the losses", model.workers());
    println!("| late (steps) | lost | mean error | largest error | {} |", if once { "whole answer as old: mean error" } else { "last tenth / tenth before" });
    println!("|---:|---:|---:|---:|---:|");
    for late in [0u64, 1, 2, 4] {
        for loss in [0.0, 0.01, 0.1, 0.3] {
            let (mut mean, mut most, mut beside) = (0.0, 0.0f64, 0.0);
            let seeds = if loss > 0.0 { &SEEDS[..] } else { &SEEDS[..1] };
            for &seed in seeds {
                let mut old: VecDeque<Numbers> = VecDeque::new();
                let (mut sum, mut count) = (0.0, 0u64);
                let r = series(model, given, steps, all_late(model.workers(), late), loss, seed, &mut |step, _, sync| {
                    if once && loss == 0.0 {
                        old.push_back(sync.clone());
                        if step > 0 {
                            // (before an answer that old is there, the first one is used, as the first messages are)
                            sum += distance(&old[0], sync);
                            count += 1;
                        }
                        if old.len() as u64 > late {
                            old.pop_front();
                        }
                    }
                })?;
                let (m, x) = r.mean_and_most();
                mean += m / seeds.len() as f64;
                most = if x > most || x.is_nan() { x } else { most };
                beside += if once {
                    sum / count.max(1) as f64
                } else {
                    let tenth = (steps / 10).max(1) as usize;
                    let of = |k: usize| r.errors[r.errors.len() - k * tenth..r.errors.len() - (k - 1) * tenth].iter().sum::<f64>();
                    of(1) / of(2)
                } / seeds.len() as f64;
            }
            let beside = if once && loss > 0.0 { String::new() } else { format!("{beside:.2e}") };
            println!("| {late} | {} % | {mean:.2e} | {most:.2e} | {beside} |", loss * 100.0);
        }
    }
    in_a_row(model, given, steps)
}

/// One or two steps in a row without some messages, begun at several steps in the second half of the run.
fn in_a_row<M: Model>(model: &M, given: &Given<'_>, steps: u64) -> SplitResult<()> {
    const BEGUN: u64 = 8;
    let ways = || all_late(model.workers(), 0);
    let run = |loss: Loss, steps: u64| -> SplitResult<Vec<f64>> { Ok(series_with(model, given, steps, Mailboxes::losing(ways(), loss), &mut |_, _, _| {})?.errors) };
    // the messages of one use
    let boxes = Mailboxes::losing(ways(), Loss::Drawn { share: 0.0, seed: 0 });
    let x = match given {
        Given::First(x) => x.clone(),
        Given::Series(of) => of(0)?,
    };
    model.run(&x, Some(&boxes))?;
    let messages = boxes.messages();
    let first = |k: u64| steps / 2 + k * (steps / 2 - 6) / BEGUN;
    println!("\n{} messages in one use; every message in time but those lost from a step on, begun at {BEGUN} steps", messages.len());
    println!("| lost | steps in a row | largest error while it lasts | mean of it | error 4 steps later, mean |");
    println!("|---|---:|---:|---:|---:|");
    for (what, which) in [("all messages", vec![None]), ("one message, the one that matters most", messages.iter().map(|&m| Some(m)).collect())] {
        for row in [1u64, 2] {
            // per message: the largest and the mean error while it lasts, and after it
            let mut worst = (0.0f64, 0.0f64, 0.0f64);
            for &only in &which {
                let (mut most, mut mean, mut after) = (0.0f64, 0.0, 0.0);
                for k in 0..BEGUN {
                    let at = first(k);
                    let errors = run(Loss::InARow { first: at, steps: row, only }, at + row + 4)?;
                    let here = errors[at as usize..(at + row) as usize].iter().copied().fold(0.0, f64::max);
                    most = most.max(here);
                    mean += here / BEGUN as f64;
                    after += errors[(at + row + 3) as usize] / BEGUN as f64;
                }
                if most > worst.0 {
                    worst = (most, mean, after);
                }
            }
            println!("| {what} | {row} | {:.2e} | {:.2e} | {:.2e} |", worst.0, worst.1, worst.2);
        }
    }
    Ok(())
}

fn main() -> SplitResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let inputs = args.iter().position(|a| a == "--inputs").map(|k| args[k + 1].clone());
    let dir = Path::new(&args[0]);
    let asked: Option<u64> = args.get(1).and_then(|s| s.parse().ok());
    if dir.join("roles.txt").exists() {
        let text = std::fs::read_to_string(dir.join("plan.json")).map_err(|e| dyne_split::error::SplitError::io(&dir.join("plan.json"), &e))?;
        let model = dyne_split::sn::roles::Ready::from_dir(dir, &dyne_split::plan::PartitionPlan::from_json(&text)?)?;
        let given = model.inputs(1)?;
        let sizes: Vec<usize> = given.iter().map(|(d, _)| d.iter().product()).collect();
        let of = |step: u64| Ok(moving(&sizes, 1, step).into_iter().zip(&given).map(|(x, (_, fixed))| fixed.clone().unwrap_or(x)).collect());
        return table(&model, &Given::Series(&of), asked.unwrap_or(64));
    }
    if dir.join("elements.txt").exists() {
        let text = std::fs::read_to_string(dir.join("plan.json")).map_err(|e| dyne_split::error::SplitError::io(&dir.join("plan.json"), &e))?;
        let model = dyne_split::sn::tokens::Ready::from_dir(dir, &dyne_split::plan::PartitionPlan::from_json(&text)?)?;
        let sizes: Vec<usize> = model.shapes().iter().map(|d| d.iter().product()).collect();
        return table(&model, &Given::Series(&|step| Ok(moving(&sizes, 1, step))), asked.unwrap_or(64));
    }
    if dir.join("inherit.json").exists() {
        let (_, program, division) = dyne_split::sn::inherit::read_dir(dir)?;
        let model = Rows { program, division };
        let sizes: Vec<usize> = (0..model.program.inputs).map(|k| model.shape(k).iter().product()).collect();
        let sets: Vec<Numbers> = match inputs {
            Some(folder) => dyne_split::model_inputs::input_sets(Path::new(&folder), sizes.len())?.into_iter().map(|(_, t)| t.into_iter().map(|t| t.data).collect()).collect(),
            None => Vec::new(),
        };
        let steps = asked.unwrap_or(if sets.is_empty() { 64 } else { sets.len() as u64 });
        return table(&model, &Given::Series(&|step| Ok(sets.get(step as usize).cloned().unwrap_or_else(|| moving(&sizes, 1, step)))), steps);
    }
    let model = Loaded::from_dir(dir)?;
    let a = &model.arrangement;
    let problem = dir.join("problem.toml");
    if problem.exists() && !args.iter().any(|a| a == "--once") {
        let file = dyne_split::problem_file::read_file(&problem).map_err(dyne_split::error::SplitError::from)?;
        return table(&model, &Given::First(vec![file.initial_state()?]), asked.unwrap_or(file.steps));
    }
    let sizes = [a.elements_in];
    table(&model, &Given::Series(&|step| Ok(moving(&sizes, 1, step))), asked.unwrap_or(64))
}
