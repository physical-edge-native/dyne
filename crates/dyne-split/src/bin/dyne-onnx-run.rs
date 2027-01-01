//! Runs an ONNX model made of supported operators on this computer and compares its outputs (issue #561).
//!
//!     dyne-onnx-run MODEL.onnx [--graph] [--input FILE.pb]... [--expect FILE.pb]... [--rtol 1e-5] [--atol 1e-5]
//!
//! With `--graph` the model is read as the graph of its points and run on one device by `dyne_split::oprun`: the
//! computation a split of the model is compared with. It reads more operators than the evaluation node by node,
//! and it prints the numbers of nodes and points and the seconds taken on standard error. Without `--graph` it is used
//! for a model that the evaluation node by node refuses, and says so on standard error.
//!
//! Each `--input` is a tensor in ONNX's serialised form, in the order of the model's inputs (constants excluded);
//! each `--expect` is the expected value of an output, in the order of the model's outputs. The files of the ONNX
//! project's test data for single nodes (`input_0.pb`, `output_0.pb`) have this form. For every output it prints
//! its shape and, with `--expect`, the largest `|got − expected| / (atol / rtol + |expected|)` over its elements,
//! which must be at most `--rtol` (so `|got − expected| <= atol + rtol × |expected|`; with the defaults this is
//! `|got − expected| <= 1e-5 × (1 + |expected|)`). Without `--expect` it
//! prints the values. The exit status is 0 if every compared output is within the tolerance, 1 if one is not.
//!
//! A model or tensor that cannot be read or run (an unsupported operator, a data type or a form that is not
//! implemented) gives one line of JSON on standard error, `{"code":…,"message":…,"details":…}`, and exit status 1.
//! The evaluation without `--graph` is `dyne_split::onnx_run`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::error::{SplitError, SplitResult};
use dyne_split::onnx_run::{Model, Tensor};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun;

const USAGE: &str = "usage: dyne-onnx-run MODEL.onnx [--graph] [--input FILE.pb]... [--expect FILE.pb]... [--rtol 1e-5] [--atol 1e-5]";

fn run() -> SplitResult<bool> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut inputs, mut expect) = (None, Vec::new(), Vec::new());
    let (mut rtol, mut atol) = (1e-5f64, 1e-5f64);
    let mut graph = false;
    while let Some(a) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| SplitError::bad_input("command line", format!("{name} needs a value; {USAGE}")));
        let number = |name: &str, v: String| v.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.0).ok_or_else(|| SplitError::bad_input("command line", format!("{name} needs a number that is not negative")));
        match a.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(true);
            }
            "--graph" => graph = true,
            "--input" => inputs.push(Tensor::from_file(value("--input")?)?),
            "--expect" => expect.push(Tensor::from_file(value("--expect")?)?),
            "--rtol" => rtol = number("--rtol", value("--rtol")?)?,
            "--atol" => atol = number("--atol", value("--atol")?)?,
            _ if model.is_none() && !a.starts_with("--") => model = Some(a),
            _ => return Err(SplitError::bad_input("command line", format!("unknown argument {a}; {USAGE}"))),
        }
    }
    let path = model.ok_or_else(|| SplitError::bad_input("command line", USAGE))?;
    let by_graph = || -> SplitResult<Vec<Tensor>> {
        let start = std::time::Instant::now();
        let g = OpGraph::from_onnx_file(&path, &[])?;
        let read = start.elapsed();
        eprintln!("{} nodes, {} points, {} trained numbers, read in {:.2} s", g.nodes.len(), g.points(), g.param_count(), read.as_secs_f64());
        if let Some(first) = g.other_format.first() {
            eprintln!("{} node(s) asking for the other floating-point format are computed in the model's, the first: {first}", g.other_format.len());
        }
        let outputs = oprun::infer(&g, &inputs)?;
        eprintln!("run in {:.2} s", (start.elapsed() - read).as_secs_f64());
        Ok(outputs)
    };
    let outputs = if graph {
        by_graph()?
    } else {
        match Model::from_file(&path).and_then(|m| m.run(&inputs)) {
            Ok(outputs) => outputs,
            // a form only the graph of operators reads; if it does not either, the first refusal is the answer
            Err(refused) => {
                let outputs = by_graph().map_err(|_| refused.clone())?;
                eprintln!("run as the graph of operators (--graph): node by node, {}", refused.message);
                outputs
            }
        }
    };
    if !expect.is_empty() && expect.len() != outputs.len() {
        return Err(SplitError::bad_input("command line", format!("the model has {} outputs and {} expected values were given", outputs.len(), expect.len())));
    }
    let mut ok = true;
    for (k, out) in outputs.iter().enumerate() {
        match expect.get(k) {
            None => println!("output {k} ({}): shape {:?}, values {:?}", out.name, out.dims, out.data),
            Some(want) => {
                // |got - want| <= atol + rtol * |want|, written as one ratio against rtol
                let floor = if rtol > 0.0 { atol / rtol } else { 0.0 };
                let worst = if out.dims != want.dims {
                    None
                } else {
                    let mut worst = 0.0f64;
                    for (&a, &b) in out.data.iter().zip(&want.data) {
                        if a == b || (a.is_nan() && b.is_nan()) {
                            continue;
                        }
                        let d = (a - b).abs() / (floor + b.abs());
                        worst = if d.is_nan() { f64::INFINITY } else { worst.max(d) };
                    }
                    Some(worst)
                };
                match worst {
                    Some(d) if d <= rtol => println!("output {k} ({}): shape {:?}, largest relative difference {d:e}: within {rtol:e}", out.name, out.dims),
                    Some(d) => {
                        println!("output {k} ({}): shape {:?}, largest relative difference {d:e}: NOT within {rtol:e}", out.name, out.dims);
                        ok = false;
                    }
                    None => {
                        println!("output {k} ({}): shape {:?}, expected shape {:?}: NOT equal", out.name, out.dims, want.dims);
                        ok = false;
                    }
                }
            }
        }
    }
    Ok(ok)
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => e.exit(),
    }
}
