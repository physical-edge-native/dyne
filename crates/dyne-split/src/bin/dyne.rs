//! `dyne`: the one command of Dyne's splitting (issue #561).
//!
//!     dyne analyze <input> -o graph.dcg
//!     dyne partition <input> --devices device.yaml|N [--mode exact|realtime] [--ai-mode exact|structure-native] -o out/
//!     dyne resource device.yaml -o resource.yaml
//!     dyne run out/ [--steps N] [--verify-single] [--input-seed S]
//!     dyne verify out/
//!     dyne onnx-coverage <model.onnx>
//!     dyne replay <record> [--compare <record>]
//!
//! All the work is in `dyne_split::commands`; this file prints what it returns. On failure: one line of JSON
//! `{"code":…,"message":…,"details":{…}}` on the standard error output, exit status 1, and no output files.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dyne_split::commands::main(&args) {
        Ok(text) => {
            print!("{text}");
            // a replay that found a difference, or cannot tell: the result is printed, and the status says it
            if args.first().is_some_and(|a| a == "replay") {
                std::process::exit(dyne_split::heal_cmd::replay_status(&text));
            }
        }
        Err(e) => e.exit(),
    }
}
