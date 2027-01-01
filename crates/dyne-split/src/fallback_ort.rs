//! Running a fallback block with ONNX Runtime (issue #561, REQ-OPC-3). Only with the Cargo feature
//! `onnxruntime`, which is off by default.
//!
//! ONNX Runtime is not linked into this crate. [`OrtRunner`] is a [`Runner`] that, for each block, writes the
//! block's inputs as tensor files into a working directory and calls a Python interpreter with a short program
//! (the file `fallback_ort.py` next to this one, compiled into the crate as text). That program cuts the block's
//! nodes out of the model file with the `onnx` package and runs them with the `onnxruntime` package: on the CPU,
//! with one thread (with more, ONNX Runtime 1.29.0 loses terms of a `ScatterND` that adds), with graph optimisations off. The versions of both packages are in
//! [`OrtRunner::versions`] after a run. ONNX Runtime must be [`ORT_VERSION`], the one the operators were compared with:
//! another version can give other numbers. [`OrtRunner::require_version`] asks for another one, and the environment
//! variable `DYNE_ANY_ORT=1` takes any.
//!
//! The values are those of ONNX Runtime: they are equal to another build's or another device's within a
//! tolerance, not bit for bit. A plan with a fallback block says so (`guarantees.equivalence`).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::cell::RefCell;
use std::format;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::error::{SplitError, SplitResult};
use crate::fallback::{FallbackBlock, Runner};
use crate::onnx_run::Tensor;

/// The version of ONNX Runtime that runs fallback blocks (`python/dyne_export/reference.py` has the same number).
pub const ORT_VERSION: &str = "1.29.0";

const PROGRAM: &str = include_str!("fallback_ort.py");

/// Runs fallback blocks of one model file with ONNX Runtime, through a Python interpreter.
pub struct OrtRunner {
    model: PathBuf,
    work: PathBuf,
    python: String,
    required: Option<String>,
    versions: RefCell<Option<String>>,
}

impl OrtRunner {
    /// A runner for the model file `model`, with `work` as its working directory (created if missing; the
    /// block's tensors are written there). The interpreter is `python3`, or the value of the environment
    /// variable `DYNE_PYTHON`.
    pub fn new(model: impl AsRef<Path>, work: impl AsRef<Path>) -> OrtRunner {
        let python = std::env::var("DYNE_PYTHON").unwrap_or_else(|_| "python3".to_string());
        OrtRunner { model: model.as_ref().to_path_buf(), work: work.as_ref().to_path_buf(), python, required: (std::env::var("DYNE_ANY_ORT").as_deref() != Ok("1")).then(|| ORT_VERSION.to_string()), versions: RefCell::new(None) }
    }

    /// Another interpreter than `python3`.
    pub fn with_python(mut self, python: impl Into<String>) -> OrtRunner {
        self.python = python.into();
        self
    }

    /// Runs only with this version of ONNX Runtime, not with [`ORT_VERSION`]; another version is an error.
    pub fn require_version(mut self, version: impl Into<String>) -> OrtRunner {
        self.required = Some(version.into());
        self
    }

    /// What the last run reported: `onnx <version> onnxruntime <version>`; `None` before the first run.
    pub fn versions(&self) -> Option<String> {
        self.versions.borrow().clone()
    }
}

fn failed(what: &str, why: impl Into<String>) -> SplitError {
    SplitError::bad_input(format!("ONNX Runtime ({what})"), why)
}

impl Runner for OrtRunner {
    fn versions(&self) -> Option<String> {
        self.versions.borrow().clone()
    }

    fn run(&self, block: &FallbackBlock, inputs: &[Tensor]) -> SplitResult<Vec<Tensor>> {
        if inputs.len() != block.inputs.len() {
            return Err(failed("inputs", format!("the block reads {} values and {} were given", block.inputs.len(), inputs.len())));
        }
        std::fs::create_dir_all(&self.work).map_err(|e| SplitError::io(&self.work, &e))?;
        for (k, t) in inputs.iter().enumerate() {
            let path = self.work.join(format!("in_{k}.pb"));
            std::fs::write(&path, t.to_bytes()).map_err(|e| SplitError::io(&path, &e))?;
        }
        // an output of an earlier run must not be taken for this one's
        for k in 0..block.outputs.len() {
            let _ = std::fs::remove_file(self.work.join(format!("out_{k}.pb")));
        }
        let mut command = Command::new(&self.python);
        // -I: the interpreter loads nothing from the working directory or the user's settings
        command.arg("-I").arg("-c").arg(PROGRAM).arg(&self.model).arg(&self.work).arg(inputs.len().to_string());
        command.args(&block.inputs).args(&block.outputs);
        let done = command.output().map_err(|e| failed("start", format!("{} cannot be started: {e}", self.python)))?;
        if !done.status.success() {
            let text = String::from_utf8_lossy(&done.stderr);
            let last = text.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no message");
            return Err(failed("run", format!("the block of nodes {:?} failed: {last}", block.node_names)));
        }
        let versions = String::from_utf8_lossy(&done.stdout).trim().to_string();
        if let Some(required) = &self.required {
            if versions.split_whitespace().last() != Some(required.as_str()) {
                return Err(failed("version", format!("version {required} is required and the interpreter has: {versions} (pip install onnxruntime=={required}, or DYNE_ANY_ORT=1 to take any version)")));
            }
        }
        *self.versions.borrow_mut() = Some(versions);
        let mut out = Vec::with_capacity(block.outputs.len());
        for (k, name) in block.outputs.iter().enumerate() {
            let path = self.work.join(format!("out_{k}.pb"));
            let bytes = std::fs::read(&path).map_err(|e| SplitError::io(&path, &e))?;
            let mut t = Tensor::from_bytes(&bytes)?;
            t.name = name.clone();
            out.push(t);
        }
        Ok(out)
    }
}
