//! What is shown of converted models with late and lost values, beside the worst case that runs found (issue #669): the measurements
//! of `docs/research/2027-01-01-late-values-stability.md`.
//!
//! ```text
//! cargo run --release -p dyne-split --example late_bounds -- DIR... [--steps N]
//! ```
//!
//! `DIR`: what `dyne partition --ai-mode structure-native` wrote for a problem. For each: what the plan says, the largest value of any run over
//! the largest first value, and how far two runs from different first values are apart at the end, over their distance at
//! the start. The runs: every message 0, 1, 2, 5 or 9 steps late; none, 30 % or 90 % lost; first values that are drawn, drawn as 1 or -1,
//! alternating from place to place, all 1, and 1 at one place only.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::Path;

use dyne_split::error::SplitResult;
use dyne_split::plan::PartitionPlan;
use dyne_split::sn::mailbox::all_late;
use dyne_split::sn::realtime::{series, Given, Model};
use dyne_split::sn::run::Loaded;

fn main() -> SplitResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let at = args.iter().position(|a| a == "--steps");
    let steps: u64 = at.map_or(300, |k| args[k + 1].parse().expect("a number of steps"));
    println!("| model | measure | plan | bound of the influences | largest value / first | distance of two runs, end / start |\n|---|---:|---|---:|---:|---:|");
    for dir in args.iter().take(at.unwrap_or(args.len())) {
        let dir = Path::new(dir);
        let plan = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("plan.json")).expect("plan.json"))?;
        let model = Loaded::from_dir(dir)?;
        let n = model.arrangement.elements_in;
        let drawn = |seed: u64| dyne_split::sn::realtime::moving(&[n], seed, 0).concat();
        let firsts: Vec<Vec<f64>> = vec![
            drawn(1),
            drawn(2).into_iter().map(f64::signum).collect(),
            (0..n).map(|k| if k % 2 == 0 { 1.0 } else { -1.0 }).collect(),
            vec![1.0; n],
            (0..n).map(|k| if k == n / 2 { 1.0 } else { 0.0 }).collect(),
        ];
        let size = |x: &[f64]| x.iter().fold(0.0f64, |m, v| m.max(if v.is_nan() { f64::INFINITY } else { v.abs() }));
        let (mut most, mut apart) = (0.0f64, 0.0f64);
        for late in [0u64, 1, 2, 5, 9] {
            for loss in [0.0, 0.3, 0.9] {
                let mut ends = Vec::new();
                for first in &firsts {
                    let out = series(&model, &Given::First(vec![first.clone()]), steps, all_late(model.workers(), late), loss, 7, &mut |_, now, _| most = most.max(size(&now.concat()) / size(first)))?;
                    ends.push(out.last.concat());
                }
                for (a, x) in firsts.iter().enumerate() {
                    for (b, y) in firsts.iter().enumerate().skip(a + 1) {
                        let d = |x: &[f64], y: &[f64]| size(&x.iter().zip(y).map(|(a, b)| a - b).collect::<Vec<_>>());
                        apart = apart.max(d(&ends[a], &ends[b]) / d(x, y));
                    }
                }
            }
        }
        let s = &plan.guarantees.stability;
        let find = |key: &str| s.evidence.iter().find(|(k, _)| k.contains(key)).map(|(_, v)| v.clone());
        let bound = find("weighted").or(find("largest sum of the influences")).or(find("no bound")).unwrap_or_default();
        let measure = plan.guarantees.task_metric.as_ref().map_or(String::new(), |m| m.value.chars().take(6).collect());
        println!("| {} | {measure} | {} ({}) | {} | {most:.3e} | {apart:.2e} |", dir.display(), s.status, s.method, bound.chars().take(9).collect::<String>());
    }
    Ok(())
}
