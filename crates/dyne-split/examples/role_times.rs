//! How long each role of a divided vision-language-action model computes, one role at a time in this process, on one
//! thread, with the role's weights in memory (issue #561).
//!
//!     cargo run --release -p dyne-split --example role_times -- OUT [--inputs FOLDER] [--repeat N]
//!
//! `OUT` is an output directory of `dyne partition --convert-mode inherit --roles-file`. Prints one line of JSON per role
//! and device: every measured time in seconds, in order. Nothing is sent over a network; the bytes that would be are in
//! `plan.json`. Run it with nothing else on the computer.
//!
//! Written by an AI assistant (Claude Code), 2026-12-31.

use dyne_split::commands::RunSettings;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| args.iter().position(|a| a == name).map(|k| args[k + 1].clone());
    let dir = std::path::PathBuf::from(args.first().expect("an output directory"));
    let settings = RunSettings { inputs: option("--inputs").map(Into::into), ..Default::default() };
    let repeat: usize = option("--repeat").map_or(1, |n| n.parse().expect("--repeat takes a number"));
    let mut times: Vec<(String, String, Vec<f64>)> = Vec::new();
    for _ in 0..repeat {
        let report = dyne_split::sn::roles::run_dir_timed(&dir, &settings, &mut |role, device, seconds| {
            eprintln!("{role} on {device}: {seconds:.3} s");
            match times.iter_mut().find(|t| t.0 == role) {
                Some(t) => t.2.push(seconds),
                None => times.push((role.to_string(), device.to_string(), vec![seconds])),
            }
        });
        eprintln!("sha256 of the result {}", report.unwrap_or_else(|e| panic!("{e:?}")).values_sha256);
    }
    for (role, device, seconds) in times {
        println!("{{\"role\":\"{role}\",\"device\":\"{device}\",\"seconds\":{seconds:?}}}");
    }
}
