//! The inputs a model read as a graph of operators is run or trained on: tensor files of the user (`--inputs`), or
//! numbers drawn from a seed. Floating-point inputs are drawn between −1 and 1. For whole-number inputs (token
//! numbers, masks, indices) no range follows from the model, so none is guessed: they are 0, and the command says
//! so, unless `--input-range NAME:LO:HI` states the range to draw from, both ends included.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::path::Path;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::onnx_run::{Dtype, Tensor};
use crate::opgraph::OpGraph;

/// The range a whole-number input is drawn from (`--input-range NAME:LO:HI`), both ends included.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputRange {
    pub name: String,
    pub lo: i64,
    pub hi: i64,
}

impl InputRange {
    /// `NAME:LO:HI`; the name may itself hold colons. The ends are within ±2^53, where every whole number is exact.
    pub fn parse(text: &str) -> SplitResult<InputRange> {
        let bad = || SplitError::bad_input("--input-range", format!("NAME:LO:HI with whole numbers LO <= HI within 2^53 of 0, not {text:?}"));
        let mut parts = text.rsplitn(3, ':');
        let mut end = || parts.next().and_then(|x| x.parse::<i64>().ok()).filter(|x| x.unsigned_abs() <= 1 << 53);
        let (hi, lo) = (end().ok_or_else(bad)?, end().ok_or_else(bad)?);
        match parts.next() {
            Some(name) if !name.is_empty() && lo <= hi => Ok(InputRange { name: name.to_string(), lo, hi }),
            _ => Err(bad()),
        }
    }

    /// Every `--input-range` of a command line; a name is given once.
    pub fn parse_all<'a>(texts: impl Iterator<Item = &'a str>) -> SplitResult<Vec<InputRange>> {
        let mut out: Vec<InputRange> = Vec::new();
        for text in texts {
            let range = InputRange::parse(text)?;
            if out.iter().any(|r| r.name == range.name) {
                return Err(SplitError::bad_input("--input-range", format!("the input {:?} is given twice", range.name)));
            }
            out.push(range);
        }
        Ok(out)
    }
}

/// The next number of the generator (splitmix64).
fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `n` deterministic numbers in [-1, 1) from a seed.
pub fn numbers(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n).map(|_| (next(&mut s) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0).collect()
}

/// `n` deterministic whole numbers from `lo` to `hi`, both included.
fn whole_numbers(n: usize, seed: u64, lo: i64, hi: i64) -> Vec<f64> {
    let mut s = seed;
    let span = (hi - lo) as u128 + 1;
    (0..n).map(|_| (lo + ((next(&mut s) as u128 * span) >> 64) as i64) as f64).collect()
}

/// The type of the model's floating-point numbers.
pub(crate) fn float_of(g: &OpGraph) -> Dtype {
    if g.format == Format::F32 {
        Dtype::F32
    } else {
        Dtype::F64
    }
}

/// One value of the model (an input, or an output as a target) drawn from `seed`.
pub fn drawn(g: &OpGraph, v: usize, seed: u64, ranges: &[InputRange]) -> Tensor {
    let value = &g.values[v];
    let data = match ranges.iter().find(|r| r.name == value.name) {
        Some(r) if value.int => whole_numbers(value.len(), seed, r.lo, r.hi),
        _ if value.int => vec![0.0; value.len()],
        _ => numbers(value.len(), seed).into_iter().map(|x| g.format.round(x)).collect(),
    };
    Tensor { name: value.name.clone(), dtype: if value.int { Dtype::I64 } else { float_of(g) }, dims: value.dims.clone(), data }
}

/// Every input of the model drawn from `seed` (the `k`-th input from `seed + k`), and a line of text for every
/// whole-number input that says what it holds. `E_BAD_INPUT` for a range of an input the model does not have, or
/// that holds floating-point numbers.
pub fn drawn_inputs(g: &OpGraph, seed: u64, ranges: &[InputRange]) -> SplitResult<(Vec<Tensor>, String)> {
    for r in ranges {
        match g.inputs.iter().find(|&&v| g.values[v].name == r.name) {
            None => {
                let names: Vec<&str> = g.inputs.iter().map(|&v| g.values[v].name.as_str()).collect();
                return Err(SplitError::bad_input("--input-range", format!("the model has no input {:?}; its inputs are {}", r.name, names.join(", "))));
            }
            Some(&v) if !g.values[v].int => {
                return Err(SplitError::bad_input("--input-range", format!("the input {:?} holds floating-point numbers, which are drawn between -1 and 1; give others with --inputs", r.name)));
            }
            Some(_) => {}
        }
    }
    let mut text = String::new();
    for &v in g.inputs.iter().filter(|&&v| g.values[v].int) {
        let name = &g.values[v].name;
        text += &match ranges.iter().find(|r| r.name == *name) {
            Some(r) => format!("input {name}: whole numbers drawn from {} to {}\n", r.lo, r.hi),
            None => format!("input {name}: whole numbers, all 0 (--input-range {name}:LO:HI draws them from a range, --inputs gives them)\n"),
        };
    }
    Ok((g.inputs.iter().enumerate().map(|(k, &v)| drawn(g, v, seed.wrapping_add(k as u64), ranges)).collect(), text))
}

/// The sets of inputs in the folder of `--inputs`: `input_0.pb` to `input_<n-1>.pb` in it (one set, without a name),
/// or else in every folder directly below that has an `input_0.pb`, in the order of their names (numbers by value).
pub fn input_sets(folder: &Path, n: usize) -> SplitResult<Vec<(String, Vec<Tensor>)>> {
    let read = |dir: &Path| (0..n).map(|k| Tensor::from_file(dir.join(format!("input_{k}.pb")))).collect::<Result<Vec<_>, _>>();
    if folder.join("input_0.pb").exists() {
        return Ok(vec![(String::new(), read(folder)?)]);
    }
    let mut names: Vec<String> = std::fs::read_dir(folder)
        .map_err(|e| SplitError::io(folder, &e))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("input_0.pb").exists())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort_by(|a, b| crate::device_map::id_order(a, b));
    if names.is_empty() {
        return Err(SplitError::bad_input(folder.display().to_string(), "no input_0.pb here or in a folder directly below"));
    }
    names.into_iter().map(|name| Ok((name.clone(), read(&folder.join(&name))?))).collect()
}

/// [`input_sets`] for this model: every tensor has the shape of the model's input, and holds whole numbers where
/// the model reads whole numbers. `E_BAD_INPUT` with the file otherwise.
pub fn given_inputs(g: &OpGraph, folder: &Path) -> SplitResult<Vec<(String, Vec<Tensor>)>> {
    let sets = input_sets(folder, g.inputs.len())?;
    for (name, inputs) in &sets {
        for (k, (t, &v)) in inputs.iter().zip(&g.inputs).enumerate() {
            let value = &g.values[v];
            let bad = |reason: String| Err(SplitError::bad_input(folder.join(name).join(format!("input_{k}.pb")).display().to_string(), reason));
            if t.dims != value.dims {
                return bad(format!("the shape {:?} is not the shape {:?} of the model's input {:?}", t.dims, value.dims, value.name));
            }
            if (t.dtype == Dtype::I64) != value.int {
                let kind = |int: bool| if int { "whole numbers" } else { "floating-point numbers" };
                return bad(format!("it holds {}; the model's input {:?} reads {}", kind(!value.int), value.name, kind(value.int)));
            }
        }
    }
    Ok(sets)
}

/// The one set of inputs a training step takes: the folder's own, or the only folder's directly below.
pub fn given_batch(g: &OpGraph, folder: &Path) -> SplitResult<Vec<Tensor>> {
    let mut sets = given_inputs(g, folder)?;
    if sets.len() != 1 {
        return Err(SplitError::bad_input(folder.display().to_string(), format!("{} sets of inputs; a training step takes one batch: name one of the folders", sets.len())));
    }
    Ok(sets.remove(0).1)
}
