//! Computes small models on a GPU and compares them with the CPU (issue #569).
//!
//! ```text
//! dyne-gpu-check [--provider auto|cuda|directml|cpu] [--repeat N] [--small] [--out DIR]
//! ```
//!
//! For each model (drawn weights, nothing trained), in 32 and in 64 bits: the whole model as one part, and the model in
//! two parts that take turns on the one device. Printed are the device used, the times and the largest difference from
//! Dyne's own arithmetic on the CPU, `|got - cpu| / (1 + |cpu|)`, against the tolerance. With `--out`, `results.md` and
//! `results.json` are written there. The exit status is 1 if a difference is outside the tolerance or something fails.
//!
//! The times: "Dyne CPU" is Dyne's own arithmetic on one thread, which is written for exactness and not for speed;
//! "ORT CPU" is ONNX Runtime on the CPU with all its threads; "round trip" holds the way of the values to the Python
//! process and back, "computing" is ONNX Runtime's part of it. Both are medians of the runs after the first one.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::PathBuf;
use std::time::Instant;

use dyne_gpu::backend::difference;
use dyne_gpu::models::{self, drawn, Made};
use dyne_gpu::ort::{Choice, OrtBackend, Provider};
use dyne_gpu::parts;
use dyne_gpu::session::Session;
use dyne_gpu::{Agreement, Backend, PieceId};
use dyne_split::error::{Json, SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::onnx_run::{Dtype, Tensor};
use dyne_split::opgraph::OpGraph;
use dyne_split::oprun;

/// Lets a session use a backend that is looked at afterwards.
struct Lent<'a>(&'a mut OrtBackend);

impl Backend for Lent<'_> {
    fn device(&self) -> String {
        self.0.device()
    }
    fn plan_name(&self) -> Option<String> {
        self.0.plan_name()
    }
    fn agreement(&self, format: Format) -> Agreement {
        self.0.agreement(format)
    }
    fn load(&mut self, piece: &parts::Piece) -> SplitResult<PieceId> {
        self.0.load(piece)
    }
    fn run(&mut self, piece: PieceId, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        self.0.run(piece, inputs)
    }
    fn unload(&mut self, piece: PieceId) -> SplitResult<()> {
        self.0.unload(piece)
    }
}

struct Options {
    choice: Choice,
    repeat: usize,
    small: bool,
    out: Option<PathBuf>,
}

fn options() -> SplitResult<Options> {
    let mut o = Options { choice: Choice::Auto, repeat: 10, small: false, out: None };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| SplitError::bad_input(&a, "needs a value"));
        match a.as_str() {
            "--provider" => o.choice = Choice::parse(&value()?)?,
            "--repeat" => o.repeat = value()?.parse().ok().filter(|&n| n > 0).ok_or_else(|| SplitError::bad_input("--repeat", "needs a whole number from 1 on"))?,
            "--small" => o.small = true,
            "--out" => o.out = Some(value()?.into()),
            _ => return Err(SplitError::bad_input(a, "is not an option: dyne-gpu-check [--provider auto|cuda|directml|cpu] [--repeat N] [--small] [--out DIR]")),
        }
    }
    Ok(o)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

struct Measured {
    first: f64,
    round_trip: f64,
    computing: f64,
    difference: f64,
    agrees: bool,
    partly_on_cpu: usize,
}

fn measure(g: &OpGraph, pieces: &parts::Pieces, backend: &mut OrtBackend, inputs: &[Tensor], cpu: &[Tensor], repeat: usize) -> SplitResult<Measured> {
    let partly_before = backend.partly_on_cpu();
    let (mut round_trip, mut computing) = (Vec::new(), Vec::new());
    let (mut first, mut most, mut agrees) = (0.0, 0.0f64, true);
    // the pieces are loaded once; the numbers of the backend are read between the runs
    let mut ids = Vec::new();
    for p in &pieces.pieces {
        ids.push(backend.load(p)?);
    }
    for k in 0..=repeat {
        let before = backend.seconds();
        let start = Instant::now();
        let got = {
            let lent: Box<dyn Backend + '_> = Box::new(Loaded { backend: Lent(backend), ids: ids.clone(), next: 0 });
            Session::new(g, pieces, vec![lent], &vec![0; pieces.devices])?.run(inputs)?
        };
        let took = start.elapsed().as_secs_f64();
        for (a, b) in got.outputs.iter().zip(cpu) {
            most = most.max(difference(&a.data, &b.data));
            agrees &= backend.agreement(g.format).holds(&a.data, &b.data);
        }
        if k == 0 {
            first = took;
        } else {
            round_trip.push(took);
            computing.push(backend.seconds() - before);
        }
    }
    for id in ids {
        backend.unload(id)?;
    }
    Ok(Measured { first, round_trip: median(round_trip), computing: median(computing), difference: most, agrees, partly_on_cpu: backend.partly_on_cpu() - partly_before })
}

/// A backend whose pieces are loaded already: loading gives the numbers they have, in order.
struct Loaded<'a> {
    backend: Lent<'a>,
    ids: Vec<PieceId>,
    next: usize,
}

impl Backend for Loaded<'_> {
    fn device(&self) -> String {
        self.backend.device()
    }
    fn plan_name(&self) -> Option<String> {
        self.backend.plan_name()
    }
    fn agreement(&self, format: Format) -> Agreement {
        self.backend.agreement(format)
    }
    fn load(&mut self, _piece: &parts::Piece) -> SplitResult<PieceId> {
        self.next += 1;
        Ok(self.ids[self.next - 1])
    }
    fn run(&mut self, piece: PieceId, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        self.backend.run(piece, inputs)
    }
    fn unload(&mut self, piece: PieceId) -> SplitResult<()> {
        self.backend.unload(piece)
    }
}

fn models(format: Format, small: bool) -> Vec<Made> {
    if small {
        vec![models::dense(format, 4, 32, 3), models::attention(format, 8, 16, 2), models::convolution(format, 8, 4)]
    } else {
        vec![models::dense(format, 256, 2048, 4), models::attention(format, 512, 768, 12), models::convolution(format, 128, 32)]
    }
}

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => e.exit(),
    }
}

fn run() -> SplitResult<bool> {
    let o = options()?;
    let mut lines: Vec<String> = Vec::new();
    let mut say = |line: String| {
        println!("{line}");
        lines.push(line);
    };
    let (mut cases, mut all_agree, mut device) = (Vec::new(), true, String::new());
    for format in [Format::F32, Format::F64] {
        let mut gpu = OrtBackend::start(o.choice, format)?;
        if format == Format::F32 {
            device = gpu.device();
            say(format!("device used: {device}"));
            say(String::new());
            say("| Model | Format | Parts | Dyne CPU (s) | ORT CPU (s) | First run (s) | Round trip (s) | Computing (s) | Difference from the CPU | Tolerance | Agrees |".to_string());
            say("|---|---|---|---|---|---|---|---|---|---|---|".to_string());
        } else if gpu.provider() == Provider::DirectMl {
            say(String::new());
            say("64 bits: not computed, DirectML has no 64-bit floating point.".to_string());
            continue;
        }
        let mut ort_cpu = OrtBackend::start(Choice::Only(Provider::Cpu), format)?;
        let Agreement::Within(tolerance) = gpu.agreement(format) else { unreachable!("another runtime") };
        for m in models(format, o.small) {
            let g = OpGraph::from_onnx(&m.onnx, &[])?;
            let dtype = if format == Format::F32 { Dtype::F32 } else { Dtype::F64 };
            let inputs = [Tensor::new(dtype, m.input.clone(), drawn(1, m.input.iter().product(), format))?];
            let start = Instant::now();
            let cpu = oprun::infer(&g, &inputs)?;
            let dyne_s = start.elapsed().as_secs_f64();
            let n = g.points();
            for count in [1, 2] {
                let pieces = parts::write(&g, &(0..n).map(|p| p * count / n).collect::<Vec<_>>())?;
                // ONNX Runtime has no 64-bit convolution on the CPU
                let no_kernel = format == Format::F64 && m.name.starts_with("convolution");
                let on_cpu = if no_kernel { None } else { Some(measure(&g, &pieces, &mut ort_cpu, &inputs, &cpu, o.repeat)?) };
                if no_kernel && gpu.provider() == Provider::Cpu {
                    continue;
                }
                let r = measure(&g, &pieces, &mut gpu, &inputs, &cpu, o.repeat)?;
                all_agree &= r.agrees;
                let partly = if r.partly_on_cpu > 0 { format!(" ({} files partly on the CPU)", r.partly_on_cpu) } else { String::new() };
                let cpu_text = on_cpu.as_ref().map_or("no 64-bit Conv".to_string(), |c| format!("{:.6}", c.computing));
                say(format!(
                    "| {} | {} | {count}{partly} | {dyne_s:.3} | {cpu_text} | {:.4} | {:.6} | {:.6} | {:.2e} | {} | {} |",
                    m.name, format.name(), r.first, r.round_trip, r.computing, r.difference, tolerance.text(), if r.agrees { "yes" } else { "NO" }
                ));
                let number = |x: f64| Json::Str(format!("{x:e}"));
                cases.push(Json::object([
                    ("model", Json::Str(m.name.clone())),
                    ("format", Json::Str(format.name().to_string())),
                    ("parts", Json::UInt(count as u64)),
                    ("files", Json::UInt(pieces.pieces.len() as u64)),
                    ("files_partly_on_cpu", Json::UInt(r.partly_on_cpu as u64)),
                    ("bytes_between_parts", Json::UInt(pieces.sent.iter().sum())),
                    ("dyne_cpu_s", number(dyne_s)),
                    ("ort_cpu_s", on_cpu.map_or(Json::Str("no kernel".to_string()), |c| number(c.computing))),
                    ("first_run_s", number(r.first)),
                    ("round_trip_s", number(r.round_trip)),
                    ("computing_s", number(r.computing)),
                    ("difference", number(r.difference)),
                    ("tolerance", Json::Str(tolerance.text())),
                    ("agrees", Json::Bool(r.agrees)),
                ]));
            }
        }
    }
    say(String::new());
    say(format!("{}: every result {} the CPU within the tolerance; not bit for bit, and not promised to be.", if all_agree { "PASS" } else { "FAIL" }, if all_agree { "agrees with" } else { "was to agree with" }));
    if let Some(out) = &o.out {
        std::fs::create_dir_all(out).map_err(|e| SplitError::io(out, &e))?;
        dyne_split::error::write_file_atomic(out.join("results.md"), (lines.join("\n") + "\n").as_bytes())?;
        let json = Json::object([("device", Json::Str(device)), ("repeat", Json::UInt(o.repeat as u64)), ("agrees", Json::Bool(all_agree)), ("cases", Json::Array(cases))]);
        dyne_split::error::write_file_atomic(out.join("results.json"), (json.to_json() + "\n").as_bytes())?;
    }
    Ok(all_agree)
}
