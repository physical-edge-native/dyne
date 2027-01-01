//! Computes heat and wave problems with the kernel on a GPU and compares them with the CPU (issue #585).
//!
//! ```text
//! dyne-gpu-check-physics [--target cuda|c] [--small] [--out DIR]
//! ```
//!
//! Each problem, in 32 and in 64 bits, whole and in two parts that take turns on the one device, against Dyne's own
//! solver on one CPU thread. Printed are the device, the times of all steps and the largest difference in the last state,
//! `|got - cpu| / (1 + |cpu|)`, against the tolerance. "Same bits" says what this run showed; it is not promised.
//! `--target c` runs the same kernel source on the CPU, through a C compiler. With `--out`, `physics.md` and
//! `physics.json` are written there. The exit status is 1 if a difference is outside the tolerance or something fails.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::path::PathBuf;
use std::time::Instant;

use dyne_gpu::backend::difference;
use dyne_gpu::kernels::{KernelRunner, Target};
use dyne_gpu::models::drawn;
use dyne_gpu::stencil::Stencil;
use dyne_gpu::Agreement;
use dyne_split::builtin_run::{run_builtin_single_in, BuiltinState};
use dyne_split::error::{Json, SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::rational::Rational;
use dyne_split::template::ProblemInstance;

fn main() {
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => e.exit(),
    }
}

fn run() -> SplitResult<bool> {
    let (mut target, mut small, mut out) = (Target::Cuda, false, None::<PathBuf>);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| SplitError::bad_input(&a, "needs a value"));
        match a.as_str() {
            "--target" => {
                target = match value()?.as_str() {
                    "cuda" => Target::Cuda,
                    "c" => Target::CCompiler,
                    t => return Err(SplitError::bad_input("--target", format!("{t} is neither cuda nor c"))),
                }
            }
            "--small" => small = true,
            "--out" => out = Some(value()?.into()),
            _ => return Err(SplitError::bad_input(a, "is not an option: dyne-gpu-check-physics [--target cuda|c] [--small] [--out DIR]")),
        }
    }
    let mut lines: Vec<String> = Vec::new();
    let mut say = |line: String| {
        println!("{line}");
        lines.push(line);
    };
    let r = |n: u128, d: u128| Rational::new(n, d).expect("a fraction");
    let (plane, room, steps): (u32, u32, u64) = if small { (24, 8, 20) } else { (512, 64, 100) };
    let (mut cases, mut all_agree, mut device) = (Vec::new(), true, String::new());
    for (kind, grid) in [("heat", vec![plane; 2]), ("wave", vec![plane; 2]), ("heat", vec![room; 3]), ("wave", vec![room; 3])] {
        let inst = ProblemInstance::new(&grid, r(1, 10), r(1, 100));
        let inst = if kind == "heat" { inst.with("alpha", r(13, 100)) } else { inst.with("c", r(37, 10)) };
        for format in [Format::F32, Format::F64] {
            let s = Stencil::of(kind, &inst, format)?;
            let initial = drawn(2, s.units, format);
            let start = Instant::now();
            let states = run_builtin_single_in(s.arithmetic(), kind, &inst, &initial, steps)?;
            let cpu_s = start.elapsed().as_secs_f64();
            let cpu = states.last().expect("a step");
            for parts in [1, 2] {
                let divided = s.divide(&(0..s.units).map(|v| v * parts / s.units).collect::<Vec<_>>())?;
                let mut runner = KernelRunner::new(target, &s, &divided)?;
                if device.is_empty() {
                    device = runner.device().to_string();
                    say(format!("device used: {device}"));
                    say(String::new());
                    say("| Problem | Format | Parts | Steps | Dyne CPU (s) | Kernel (s) | Difference from the CPU | Tolerance | Agrees | Same bits in this run |".to_string());
                    say("|---|---|---|---|---|---|---|---|---|---|".to_string());
                }
                let got = runner.run(&BuiltinState::initial_in(s.arithmetic(), kind, &inst, &initial), steps)?;
                let Agreement::Within(t) = runner.agreement() else { unreachable!("a kernel promises a tolerance") };
                let (agrees, same) = (runner.agreement().holds(&got.values, cpu), Agreement::BitExact.holds(&got.values, cpu));
                let d = difference(&got.values, cpu);
                all_agree &= agrees;
                let name = format!("{kind}, {}", grid.iter().map(u32::to_string).collect::<Vec<_>>().join(" x "));
                let yes = |b: bool| if b { "yes" } else { "no" };
                say(format!("| {name} | {} | {parts} | {steps} | {cpu_s:.3} | {:.4} | {d:.2e} | {} | {} | {} |", format.name(), runner.seconds(), t.text(), if agrees { "yes" } else { "NO" }, yes(same)));
                let number = |x: f64| Json::Str(format!("{x:e}"));
                cases.push(Json::object([
                    ("problem", Json::Str(name)),
                    ("format", Json::Str(format.name().to_string())),
                    ("parts", Json::UInt(parts as u64)),
                    ("steps", Json::UInt(steps)),
                    ("dyne_cpu_s", number(cpu_s)),
                    ("kernel_s", number(runner.seconds())),
                    ("difference", number(d)),
                    ("tolerance", Json::Str(t.text())),
                    ("agrees", Json::Bool(agrees)),
                    ("same_bits", Json::Bool(same)),
                ]));
            }
        }
    }
    say(String::new());
    say(format!("{}: every result {} the CPU within the tolerance, which is all that is promised.", if all_agree { "PASS" } else { "FAIL" }, if all_agree { "agrees with" } else { "was to agree with" }));
    if let Some(out) = &out {
        std::fs::create_dir_all(out).map_err(|e| SplitError::io(out, &e))?;
        dyne_split::error::write_file_atomic(out.join("physics.md"), (lines.join("\n") + "\n").as_bytes())?;
        let json = Json::object([("device", Json::Str(device)), ("agrees", Json::Bool(all_agree)), ("cases", Json::Array(cases))]);
        dyne_split::error::write_file_atomic(out.join("physics.json"), (json.to_json() + "\n").as_bytes())?;
    }
    Ok(all_agree)
}
