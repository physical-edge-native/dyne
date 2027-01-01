//! Running the kernel of the built-in physics solvers on an NVIDIA GPU. Only with the Cargo feature `cuda`, which is off
//! by default.
//!
//! Nothing is linked. [`KernelRunner`] starts a Python interpreter (`python3`, or the value of `DYNE_PYTHON`) with the
//! program `kernel_worker.py`. It compiles `flux_step.cu` at run time with NVIDIA's compiler library through CuPy, without
//! joining multiplications and additions (`--fmad=false`). The values stay on the GPU from the first step to the last; the
//! parts of a divided problem take turns there, and their exchanges are copies on the GPU.
//!
//! [`Target::CCompiler`] runs the same kernel source on the CPU, compiled by the computer's C compiler (`CC`, or `cc`,
//! `gcc`, `clang`). It is for tests and for computers without a GPU; it is never chosen in place of a GPU.

use dyne_split::builtin_run::BuiltinState;
use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;

use crate::stencil::{Divided, Stencil};
use crate::worker::Worker;
use crate::Agreement;

const PROGRAM: &str = include_str!("kernel_worker.py");
const KERNEL: &str = include_str!("flux_step.cu");

/// What computes the kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// An NVIDIA GPU.
    Cuda,
    /// The CPU, through a C compiler.
    CCompiler,
}

impl Target {
    pub const fn name(self) -> &'static str {
        match self {
            Target::Cuda => "cuda",
            Target::CCompiler => "c",
        }
    }
}

fn failed(what: &str, why: impl Into<String>) -> SplitError {
    SplitError::bad_input(format!("kernel ({what})"), why)
}

/// A problem, whole or divided, loaded on a target.
pub struct KernelRunner {
    worker: Worker,
    device: String,
    format: Format,
    leapfrog: bool,
    units: usize,
    own: Vec<Vec<usize>>,
    seconds: f64,
}

fn reals(format: Format, x: impl Iterator<Item = f64>) -> Vec<u8> {
    match format {
        Format::F32 => x.flat_map(|x| (x as f32).to_le_bytes()).collect(),
        Format::F64 => x.flat_map(f64::to_le_bytes).collect(),
    }
}

fn ints(x: &[i32]) -> Vec<u8> {
    x.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl KernelRunner {
    /// Starts the target, compiles the kernel and loads the tables. A GPU that cannot be used is an error.
    pub fn new(target: Target, s: &Stencil, divided: &Divided) -> SplitResult<KernelRunner> {
        let python = std::env::var("DYNE_PYTHON").unwrap_or_else(|_| "python3".to_string());
        KernelRunner::with_python(&python, target, s, divided)
    }

    pub fn with_python(python: &str, target: Target, s: &Stencil, divided: &Divided) -> SplitResult<KernelRunner> {
        let mut worker = Worker::start(python, PROGRAM, "kernel")?;
        let real = match s.format {
            Format::F32 => "float",
            Format::F64 => "double",
        };
        let source = format!("#define REAL {real}\n{KERNEL}");
        let device = worker.ask(&format!("start {} {real} {} {} {}", target.name(), s.faces, u8::from(s.leapfrog), source.len()), &[source.as_bytes()])?;
        let device = device.map_err(|e| failed("start", format!("{} cannot be used: {e}{}", if target == Target::Cuda { "a GPU" } else { "a C compiler" }, said(&worker))))?;
        for p in &divided.parts {
            let answer = worker.ask(&format!("part {} {}", p.own.len(), p.received), &[&ints(&p.neighbour), &reals(s.format, p.k.iter().copied())])?;
            answer.map_err(|e| failed("load", e))?;
        }
        for l in &divided.links {
            let answer = worker.ask(&format!("link {} {} {} {}", l.from, l.to, l.at, l.sends.len()), &[&ints(&l.sends)])?;
            answer.map_err(|e| failed("load", e))?;
        }
        Ok(KernelRunner { worker, device, format: s.format, leapfrog: s.leapfrog, units: s.units, own: divided.parts.iter().map(|p| p.own.clone()).collect(), seconds: 0.0 })
    }

    /// The device and the program, for reports.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// How the result agrees with Dyne's own solver on the CPU: within a tolerance, also where a run shows the same bits.
    pub fn agreement(&self) -> Agreement {
        Agreement::of_another_runtime(self.format)
    }

    /// The time of all steps so far, without the way of the values to the target and back.
    pub fn seconds(&self) -> f64 {
        self.seconds
    }

    /// `steps` steps from `state`; the result can be continued from, here or by
    /// [`dyne_split::builtin_run::run_builtin_from_in`].
    pub fn run(&mut self, state: &BuiltinState, steps: u64) -> SplitResult<BuiltinState> {
        if state.values.len() != self.units || (self.leapfrog && state.previous.len() != self.units) {
            return Err(SplitError::bad_input("state", format!("the problem has {} units", self.units)));
        }
        if steps == 0 {
            return Ok(state.clone());
        }
        let previous = if self.leapfrog { &state.previous } else { &state.values };
        let blocks: Vec<Vec<u8>> = self.own.iter().flat_map(|own| [&state.values, previous].map(|x| reals(self.format, own.iter().map(|&v| x[v])))).collect();
        let answer = self.worker.ask(&format!("run {} {steps}", state.step), &blocks.iter().map(Vec::as_slice).collect::<Vec<_>>())?;
        let seconds = answer.map_err(|e| failed("run", format!("{e}{}", said(&self.worker))))?;
        self.seconds += seconds.parse().unwrap_or(0.0);
        let mut next = BuiltinState { step: state.step + steps, values: vec![0.0; self.units], previous: if self.leapfrog { vec![0.0; self.units] } else { Vec::new() } };
        for own in &self.own {
            for k in 0..2 {
                let raw = self.worker.take(own.len() * self.format.bytes() as usize)?;
                let x: Vec<f64> = match self.format {
                    Format::F32 => raw.chunks_exact(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().expect("4 bytes")))).collect(),
                    Format::F64 => raw.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes"))).collect(),
                };
                if k == 0 {
                    own.iter().zip(x).for_each(|(&v, x)| next.values[v] = x);
                } else if self.leapfrog {
                    own.iter().zip(x).for_each(|(&v, x)| next.previous[v] = x);
                }
            }
        }
        Ok(next)
    }
}

fn said(worker: &Worker) -> String {
    let said = worker.said();
    if said.is_empty() { said } else { format!("; it printed: {said}") }
}
