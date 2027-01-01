//! Converts a model that is known through recorded pairs of inputs and outputs into small models that talk only
//! to their neighbours plus one global model, runs the result split, and reports (issue #561).
//!
//! ```text
//! cargo run --release -p dyne-split --example convert_recorded -- --devices device.yaml|N
//!     (--places 16x16 | --places-file mesh_places.txt) --elements-file elements.txt --data pairs.npy
//!     [the options of `dyne partition --ai-mode structure-native`] [--batch SAMPLES] [--report NAME=FIRST..END]... [-o out/]
//! ```
//!
//! The pairs come from the real model, run elsewhere: `python/dyne_export/pairs.py` writes them from an exported
//! ONNX model. No model and no weights are part of this repository.
//!
//! The report gives the measure over all outputs of the data set aside, and for every `--report` range of output
//! elements (in the model's own order) the measure over that range alone, next to the measure of the best
//! constant answer (every output's mean over the training samples). Outputs in different units are otherwise
//! hidden in one number: a converted model that does no better than the constant has learned nothing about its
//! input.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::Path;
use std::time::Instant;

use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::sn::{command, data};

fn main() {
    if let Err(e) = run(&std::env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("{}", e.to_json());
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> SplitResult<()> {
    let bad = |what: &str, reason: String| SplitError::bad_input(what, reason);
    let mut options: Vec<(&str, &str)> = Vec::new();
    let mut flags: Vec<&str> = Vec::new();
    let mut k = 0;
    while k < args.len() {
        let a = args[k].as_str();
        if command::FLAGS.contains(&a) {
            flags.push(a);
            k += 1;
        } else if command::OPTIONS.contains(&a) || ["--devices", "--batch", "--report", "-o"].contains(&a) {
            options.push((a, args.get(k + 1).ok_or_else(|| bad(a, "a value is missing".to_string()))?));
            k += 2;
        } else {
            return Err(bad(a, "not an option of this example".to_string()));
        }
    }
    let option = |name: &str| options.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string());
    let devices = DeviceMapInput::from_arg(option("--devices").as_deref())?;
    let arguments = command::arguments(&option, &|f| flags.contains(&f))?;
    let start = Instant::now();
    let c = command::partition_recorded(Format::F32, &devices, &arguments, &Default::default())?;
    let took = start.elapsed().as_secs_f64();
    let c4 = c.conditions;
    println!("kind {}: device mapping {}, matching {}, neighbours only {}, global model {}", c.kind.name(), c4.device_mapping, c4.matching, c4.neighbor_only, c4.global_model);
    println!("{} places of {} values in and {} out, {} inputs and {} outputs without a place", c.model.len(), c.model.values_in, c.model.values_out, c.arrangement.free_in, c.arrangement.free_out);
    println!("{} = {} on the data set aside, {} training steps, {took:.1} s", c.equivalence.metric, c.equivalence.value, c.equivalence.steps);

    // the split run on the data set aside, in the model's own order of elements
    let all = data::samples(&c.settings.data, c.arrangement.elements_in, c.arrangement.elements_out)?;
    let (Some(train), Some(want)) = (&all.train_answers, &all.held_out_answers) else {
        return Err(bad("--data", "the pairs hold no outputs".to_string()));
    };
    let mut got = Vec::new();
    for x in &all.held_out {
        got.push(c.run_original(x)?);
    }
    let run = c.run(&c.arrangement.input(&all.held_out[0]))?;
    println!("one split run: {} small models; values between neighbours (from, to, count): {:?}", c.plan.parts.len(), run.exchanged);
    println!("every exchange is between neighbours: {}", run.exchanged.iter().all(|&(a, b, _)| c.decided.are_neighbors(a, b)));
    let outputs = c.arrangement.elements_out;
    let mean: Vec<f64> = (0..outputs).map(|o| train.iter().map(|y| y[o]).sum::<f64>() / train.len() as f64).collect();
    let mut ranges = vec![("all outputs".to_string(), 0, outputs)];
    for (_, v) in options.iter().filter(|(k, _)| *k == "--report") {
        let range = v.split_once('=').and_then(|(name, r)| r.split_once("..").and_then(|(a, b)| Some((name.to_string(), a.parse().ok()?, b.parse().ok()?))));
        ranges.push(range.filter(|(_, a, b): &(String, usize, usize)| a < b && *b <= outputs).ok_or_else(|| bad("--report", format!("NAME=FIRST..END within the {outputs} outputs, not {v:?}")))?);
    }
    let mut groups: Vec<(String, Vec<usize>)> = ranges.into_iter().map(|(name, a, b)| (name, (a..b).collect())).collect();
    let placed = c.arrangement.outputs.len() - c.arrangement.free_out;
    if c.arrangement.free_out > 0 {
        let of = |list: &[usize]| list.iter().copied().filter(|&e| e < outputs).collect::<Vec<_>>();
        groups.push(("outputs with a place".to_string(), of(&c.arrangement.outputs[..placed])));
        groups.push(("outputs without a place".to_string(), of(&c.arrangement.outputs[placed..])));
    }
    for (name, list) in groups {
        let cut = |rows: &[Vec<f64>]| rows.iter().map(|y| list.iter().map(|&o| y[o]).collect()).collect::<Vec<Vec<f64>>>();
        let want = cut(want);
        let constant = vec![list.iter().map(|&o| mean[o]).collect::<Vec<f64>>(); want.len()];
        println!("{name}: converted {:.4}, constant answer {:.4}", data::one_minus_relative_l2(&cut(&got), &want), data::one_minus_relative_l2(&constant, &want));
    }
    if let Some(out) = option("-o") {
        command::write_files(Path::new(&out), &devices, &c, &[])?;
        println!("written to {out}");
    }
    Ok(())
}
