//! What a model's outputs depend on, measured before a conversion and without training (issue #561, REQ-SN-7).
//!
//! `dyne sn-diagnose model.onnx --places-file places.txt --devices device.yaml --data FILE|FOLDER [-o out.json]`
//! changes inputs of the original model a little, looks at what changes in the outputs, and gives three figures. It does
//! not say whether a model is suited to a conversion.
//!
//! 1. **The share of influence by distance.** The inputs of one place are changed by random numbers with 0.1 times the
//!    standard deviation of their input; the squares of the changes of every place's outputs are added up by the
//!    distance of that place on the graph of the places. Given is the share within distance 0, 1, 2, … over all places
//!    (or `--probes` places drawn at random).
//! 2. **How many numbers sum up the influence from far away.** For every part of the split: the matrix of the responses
//!    of the part's outputs to the inputs outside the part and more than `--halo` steps from it, and how many singular
//!    values make up 90, 95 and 99 % of the sum of their squares. A column is one input number when there are few
//!    ("every input"); otherwise a random combination of all of them, `--directions` columns. With random columns the
//!    count cannot exceed their number, so a count close to it says "at least".
//! 3. **The share of the inputs without a place**, such as the words of an instruction, in the change of all outputs: all
//!    of them changed at once, against the sum over the places changed one by one. The same for each such input tensor
//!    changed alone.
//!
//! The standard deviation is that of the numbers of one input tensor over all samples of the data; a tensor that never
//! changes and one of whole numbers are left as they are, and the output says so. All differences are taken at one
//! sample (`--sample`, the first by default). Outputs without a place count in 3 and are given separately in 1.
//! Everything drawn comes from `--seed`: the same call gives the same bytes.
//!
//! **The original** is run by Dyne. `--run-with COMMAND` starts a program instead that runs the model, for one that Dyne
//! would take too long for: it first writes one line of JSON, `{"inputs":[{"name":…,"elements":N,"whole":false},…],
//! "outputs":[{"name":…,"elements":N},…]}`, and then answers every sample it reads (all input numbers, one tensor after
//! the other, as 64-bit little-endian floating point) with all output numbers in the same form.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use std::io::{BufRead, Read, Write};
use std::path::Path;
use std::prelude::v1::*;
use std::{format, vec};

use crate::error::{SplitError, SplitResult};
use crate::plan::J;
use crate::sn::data::Rng;
use crate::sn::places::PlaceGraph;

/// One input or output tensor of the original.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Port {
    pub name: String,
    pub elements: usize,
    /// It holds whole numbers (words): it is not changed.
    pub whole: bool,
}

/// The original model: all input numbers in, all output numbers out, each tensor after the other.
pub trait Evaluate {
    fn inputs(&self) -> &[Port];
    fn outputs(&self) -> &[Port];
    /// How many samples are best given at once.
    fn at_once(&self) -> usize {
        1
    }
    fn run(&mut self, samples: &[Vec<f64>]) -> SplitResult<Vec<Vec<f64>>>;
}

/// The original run by Dyne as a graph of operators, several samples side by side.
pub struct ByDyne {
    graph: crate::opgraph::OpGraph,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    threads: usize,
}

impl ByDyne {
    pub fn new(graph: crate::opgraph::OpGraph) -> ByDyne {
        let ports = |ids: &[usize]| -> Vec<Port> { ids.iter().map(|&v| Port { name: graph.values[v].name.clone(), elements: graph.values[v].len(), whole: graph.values[v].int }).collect() };
        let (inputs, outputs) = (ports(&graph.inputs), ports(&graph.outputs));
        ByDyne { inputs, outputs, threads: std::thread::available_parallelism().map_or(1, |n| n.get()), graph }
    }
}

impl Evaluate for ByDyne {
    fn inputs(&self) -> &[Port] {
        &self.inputs
    }
    fn outputs(&self) -> &[Port] {
        &self.outputs
    }
    fn at_once(&self) -> usize {
        self.threads
    }
    fn run(&mut self, samples: &[Vec<f64>]) -> SplitResult<Vec<Vec<f64>>> {
        let g = &self.graph;
        let one = |x: &Vec<f64>| -> SplitResult<Vec<f64>> {
            let mut at = 0;
            let mut tensors = Vec::with_capacity(g.inputs.len());
            for &v in &g.inputs {
                let value = &g.values[v];
                let dtype = match (value.int, g.format) {
                    (true, _) => crate::onnx_run::Dtype::I64,
                    (_, crate::num::Format::F32) => crate::onnx_run::Dtype::F32,
                    _ => crate::onnx_run::Dtype::F64,
                };
                tensors.push(crate::onnx_run::Tensor::new(dtype, value.dims.clone(), x[at..at + value.len()].to_vec())?);
                at += value.len();
            }
            Ok(crate::oprun::infer(g, &tensors)?.into_iter().flat_map(|t| t.data).collect())
        };
        std::thread::scope(|s| {
            let handles: Vec<_> = samples.iter().map(|x| s.spawn(move || one(x))).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(SplitError::bad_input("model", "the run of the original stopped")))).collect()
        })
    }
}

/// The original run by another program ([module description](self)).
pub struct ByProgram {
    child: std::process::Child,
    out: std::io::BufReader<std::process::ChildStdout>,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
}

impl ByProgram {
    /// Starts `command`, its words separated by spaces (none of them quoted).
    pub fn start(command: &str) -> SplitResult<ByProgram> {
        let bad = |reason: String| SplitError::bad_input("--run-with", reason);
        let mut words = command.split_whitespace();
        let program = words.next().ok_or_else(|| bad("a command is needed".to_string()))?;
        let mut child = std::process::Command::new(program)
            .args(words)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| bad(format!("{program:?} does not start: {e}")))?;
        let mut out = std::io::BufReader::new(child.stdout.take().expect("piped"));
        let mut line = String::new();
        let read = out.read_line(&mut line);
        let v = read.ok().and_then(|_| crate::json::parse(&line).ok());
        let ports = |key: &str| -> Option<Vec<Port>> {
            v.as_ref()?
                .get(key)?
                .as_arr()?
                .iter()
                .map(|p| Some(Port { name: p.get("name")?.as_str()?.to_string(), elements: usize::try_from(p.get("elements")?.as_u64()?).ok()?, whole: p.get("whole").and_then(|w| w.as_bool()).unwrap_or(false) }))
                .collect()
        };
        match (ports("inputs"), ports("outputs")) {
            (Some(inputs), Some(outputs)) => Ok(ByProgram { child, out, inputs, outputs }),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                Err(bad(format!("the first line it writes must describe the inputs and outputs, not {:?}", line.chars().take(200).collect::<String>())))
            }
        }
    }
}

impl Drop for ByProgram {
    fn drop(&mut self) {
        // its input ends, and with it the program
        drop(self.child.stdin.take());
        let _ = self.child.wait();
    }
}

impl Evaluate for ByProgram {
    fn inputs(&self) -> &[Port] {
        &self.inputs
    }
    fn outputs(&self) -> &[Port] {
        &self.outputs
    }
    fn run(&mut self, samples: &[Vec<f64>]) -> SplitResult<Vec<Vec<f64>>> {
        let ended = |e: std::io::Error| SplitError::bad_input("--run-with", format!("the program ended before it answered: {e}"));
        let n: usize = self.outputs.iter().map(|p| p.elements).sum();
        let mut all = Vec::with_capacity(samples.len());
        for x in samples {
            let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let to = self.child.stdin.as_mut().expect("piped");
            to.write_all(&bytes).and_then(|()| to.flush()).map_err(ended)?;
            let mut answer = vec![0u8; 8 * n];
            self.out.read_exact(&mut answer).map_err(ended)?;
            all.push(answer.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes"))).collect());
        }
        Ok(all)
    }
}

/// How the measurement is made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub seed: u64,
    /// The steps on the places' graph that do not count as far away from a part.
    pub halo: u32,
    /// The most places changed one by one for the share by distance.
    pub probes: usize,
    /// The columns of the matrix of responses, when they are random combinations.
    pub directions: usize,
    /// The sample at which the differences are taken.
    pub sample: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { seed: 0, halo: 1, probes: 256, directions: 64, sample: 0 }
    }
}

/// Where the model's numbers belong, and the parts.
#[derive(Clone, Debug)]
pub struct Domain {
    pub graph: PlaceGraph,
    /// The place of every input and output number; `None` without one.
    pub place_of_input: Vec<Option<usize>>,
    pub place_of_output: Vec<Option<usize>>,
    pub part_of_place: Vec<usize>,
}

/// The size of a change, in standard deviations of the input.
pub const CHANGE: f64 = 0.1;

/// The influence of the places by distance on some outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct ByDistance {
    /// `within[r]`: the share within distance `r`.
    pub within: Vec<f64>,
    /// The share at places that no way joins to the changed one.
    pub unconnected: f64,
    /// The sum of the squares.
    pub total: f64,
}

/// The responses of one part to what is far away.
#[derive(Clone, Debug, PartialEq)]
pub struct FarResponse {
    pub part: usize,
    /// The numbers of its places, in rising order.
    pub places: Vec<usize>,
    /// The input numbers far away, and those of them that are changed.
    pub far_inputs: usize,
    /// The sum of squares of the responses to far inputs, over that to all inputs with a place.
    pub far_share: f64,
    /// How many singular values make up 90, 95 and 99 % of the sum of their squares.
    pub counts: [usize; 3],
    /// In falling order.
    pub singular_values: Vec<f64>,
}

/// An input tensor and what its numbers without a place do alone.
#[derive(Clone, Debug, PartialEq)]
pub struct Described {
    pub port: Port,
    /// Numbers without a place.
    pub without_place: usize,
    pub deviation: f64,
    /// Not of whole numbers, and not always the same.
    pub changed: bool,
    /// The share of [`Diagnosis::without_place`] when only this tensor's numbers without a place are changed.
    pub share_alone: Option<f64>,
}

/// The result.
#[derive(Clone, Debug, PartialEq)]
pub struct Diagnosis {
    pub inputs: Vec<Described>,
    pub places: usize,
    pub places_changed: usize,
    /// Over all outputs with a place, and per output tensor that has any.
    pub by_distance: ByDistance,
    pub per_output: Vec<(String, ByDistance)>,
    /// The share of the outputs without a place in the change that the places cause.
    pub outputs_without_place: f64,
    /// `None`: a column is one input number.
    pub directions: Option<usize>,
    pub parts: Vec<FarResponse>,
    /// The share of the inputs without a place in the change of all outputs.
    pub without_place: f64,
    /// How often the original was run.
    pub runs: u64,
}

/// The standard deviation of the numbers of every tensor over all samples.
fn deviations(ports: &[Port], samples: &[Vec<f64>]) -> Vec<f64> {
    let mut at = 0;
    ports
        .iter()
        .map(|p| {
            let all = || samples.iter().flat_map(|x| x[at..at + p.elements].iter().copied());
            let count = (samples.len() * p.elements).max(1) as f64;
            let mean = all().sum::<f64>() / count;
            let d = (all().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count).sqrt();
            at += p.elements;
            d
        })
        .collect()
}

/// A stream of random numbers of its own for every use.
fn stream(seed: u64, what: u64, k: u64) -> Rng {
    let mut r = Rng(seed ^ what.wrapping_mul(0xd134_2543_de82_ef95) ^ k.wrapping_mul(0xa076_1d64_78bd_642f));
    r.next_u64();
    r
}

/// Runs the original for the changes `make` gives, a few at a time, and hands every difference to `take`.
struct Differences<'a> {
    model: &'a mut dyn Evaluate,
    x: &'a [f64],
    y: Vec<f64>,
    runs: u64,
}

impl Differences<'_> {
    fn each(&mut self, count: usize, make: &dyn Fn(usize) -> Vec<(usize, f64)>, take: &mut dyn FnMut(usize, &[f64])) -> SplitResult<()> {
        let step = self.model.at_once().max(1);
        let mut from = 0;
        while from < count {
            let to = (from + step).min(count);
            let samples: Vec<Vec<f64>> = (from..to)
                .map(|k| {
                    let mut x = self.x.to_vec();
                    for (e, d) in make(k) {
                        x[e] += d;
                    }
                    x
                })
                .collect();
            for (k, mut y) in self.model.run(&samples)?.into_iter().enumerate() {
                if y.len() != self.y.len() || y.iter().any(|v| !v.is_finite()) {
                    return Err(SplitError::bad_input("model", "the original gave another number of outputs, or one that is not finite"));
                }
                y.iter_mut().zip(&self.y).for_each(|(a, b)| *a -= b);
                take(from + k, &y);
            }
            self.runs += (to - from) as u64;
            from = to;
        }
        Ok(())
    }
}

/// The eigenvalues of a symmetric matrix (`n` by `n`, row by row) in falling order, by rotations (Jacobi's method):
/// only sums, products, quotients and square roots, so every computer gives the same.
fn eigenvalues(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for _ in 0..60 {
        let size: f64 = a.iter().map(|v| v * v).sum();
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j] * a[i * n + j]).sum();
        if off <= size * 1e-32 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = if theta >= 0.0 { 1.0 } else { -1.0 } / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    (a[k * n + p], a[k * n + q]) = (c * x - s * y, s * x + c * y);
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    (a[p * n + k], a[q * n + k]) = (c * x - s * y, s * x + c * y);
                }
            }
        }
    }
    let mut d: Vec<f64> = (0..n).map(|i| a[i * n + i].max(0.0)).collect();
    d.sort_by(|x, y| y.total_cmp(x));
    d
}

/// The singular values of the matrix with these columns, in falling order.
fn singular_values(columns: &[Vec<f64>]) -> Vec<f64> {
    let rows = columns.first().map_or(0, Vec::len);
    let n = columns.len().min(rows);
    let gram = if columns.len() <= rows {
        let mut g = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let v = columns[i].iter().zip(&columns[j]).map(|(a, b)| a * b).sum::<f64>();
                (g[i * n + j], g[j * n + i]) = (v, v);
            }
        }
        g
    } else {
        let mut g = vec![0.0; n * n];
        for c in columns {
            for i in 0..n {
                for j in 0..n {
                    g[i * n + j] += c[i] * c[j];
                }
            }
        }
        g
    };
    eigenvalues(gram, n).into_iter().map(f64::sqrt).collect()
}

/// How many of the values (in falling order) make up this share of the sum of their squares.
fn needed(values: &[f64], share: f64) -> usize {
    let total: f64 = values.iter().map(|v| v * v).sum();
    let mut sum = 0.0;
    if total == 0.0 {
        return 0;
    }
    values.iter().position(|v| {
        sum += v * v;
        sum >= share * total
    }).map_or(values.len(), |k| k + 1)
}

/// Measures the model at one of `samples` ([module description](self)). `E_BAD_INPUT` for samples or a domain that do
/// not fit the model.
pub fn diagnose(model: &mut dyn Evaluate, domain: &Domain, mut samples: Vec<Vec<f64>>, settings: &Settings) -> SplitResult<Diagnosis> {
    let (inputs, outputs) = (model.inputs().to_vec(), model.outputs().to_vec());
    let (n_in, n_out): (usize, usize) = (inputs.iter().map(|p| p.elements).sum(), outputs.iter().map(|p| p.elements).sum());
    let places = domain.graph.len();
    if domain.place_of_input.len() != n_in || domain.place_of_output.len() != n_out || domain.part_of_place.len() != places {
        return Err(SplitError::bad_input("places", format!("the places are for {} inputs and {} outputs; the model has {n_in} and {n_out}", domain.place_of_input.len(), domain.place_of_output.len())));
    }
    if settings.sample >= samples.len() || samples.iter().any(|x| x.len() != n_in) {
        return Err(SplitError::bad_input("--data", format!("{} samples; sample {} is asked for, of {n_in} numbers", samples.len(), settings.sample)));
    }
    if settings.probes == 0 || settings.directions == 0 {
        return Err(SplitError::bad_input("--probes, --directions", "at least 1"));
    }
    let deviation = deviations(&inputs, &samples);
    let sample = samples.swap_remove(settings.sample);
    drop(samples);
    // per input number the size of its change; 0: it is left as it is
    let size: Vec<f64> = inputs.iter().zip(&deviation).flat_map(|(p, d)| core::iter::repeat_n(if p.whole { 0.0 } else { CHANGE * d }, p.elements)).collect();
    let mut of_place: Vec<Vec<usize>> = vec![Vec::new(); places];
    let mut free = Vec::new();
    for (e, p) in domain.place_of_input.iter().enumerate().filter(|(e, _)| size[*e] > 0.0) {
        match p {
            Some(p) => of_place[*p].push(e),
            None => free.push(e),
        }
    }
    let x = &sample;
    let y = model.run(core::slice::from_ref(x))?.pop().ok_or_else(|| SplitError::bad_input("model", "the original gave nothing"))?;
    if y.len() != n_out {
        return Err(SplitError::bad_input("model", format!("{} outputs where {n_out} are declared", y.len())));
    }
    let mut diff = Differences { model, x, y, runs: 1 };
    let at_random = |list: &[usize], rng: &mut Rng| -> Vec<(usize, f64)> { list.iter().map(|&e| (e, size[e] * rng.normal())).collect() };

    // 1. one place at a time
    let with_inputs: Vec<usize> = (0..places).filter(|&p| !of_place[p].is_empty()).collect();
    let mut probes = with_inputs.clone();
    if probes.len() > settings.probes {
        // the first of a random order
        let mut rng = stream(settings.seed, 1, 0);
        for k in 0..settings.probes {
            let j = k + (rng.next_u64() % (probes.len() - k) as u64) as usize;
            probes.swap(k, j);
        }
        probes.truncate(settings.probes);
        probes.sort_unstable();
    }
    let mut output_of = Vec::with_capacity(n_out);
    outputs.iter().enumerate().for_each(|(k, p)| output_of.extend(core::iter::repeat_n(k, p.elements)));
    // per output tensor and distance (the last place: no way); and the outputs without a place
    let mut by: Vec<Vec<f64>> = vec![Vec::new(); outputs.len()];
    let (mut no_way, mut placeless) = (vec![0.0; outputs.len()], 0.0);
    diff.each(probes.len(), &|k| at_random(&of_place[probes[k]], &mut stream(settings.seed, 2, probes[k] as u64)), &mut |k, dy| {
        let distance = domain.graph.distances(probes[k]);
        for (e, d) in dy.iter().enumerate() {
            match domain.place_of_output[e].map(|p| distance[p]) {
                None => placeless += d * d,
                Some(None) => no_way[output_of[e]] += d * d,
                Some(Some(r)) => {
                    let list = &mut by[output_of[e]];
                    if list.len() <= r as usize {
                        list.resize(r as usize + 1, 0.0);
                    }
                    list[r as usize] += d * d;
                }
            }
        }
    })?;
    let shares = |list: &[f64], no_way: f64, reach: usize| -> ByDistance {
        let total = list.iter().sum::<f64>() + no_way;
        let share = |v: f64| if total > 0.0 { v / total } else { 0.0 };
        let mut sum = 0.0;
        let within = (0..reach).map(|r| {
            sum += list.get(r).copied().unwrap_or(0.0);
            share(sum)
        }).collect();
        ByDistance { within, unconnected: share(no_way), total }
    };
    let reach = by.iter().map(Vec::len).max().unwrap_or(0);
    let mut whole = vec![0.0; reach];
    by.iter().for_each(|l| l.iter().zip(&mut whole).for_each(|(v, w)| *w += v));
    let by_distance = shares(&whole, no_way.iter().sum(), reach);
    let placed_outputs: Vec<bool> = {
        let mut has = vec![false; outputs.len()];
        domain.place_of_output.iter().zip(&output_of).filter(|(p, _)| p.is_some()).for_each(|(_, &k)| has[k] = true);
        has
    };
    let per_output = (0..outputs.len()).filter(|&k| placed_outputs[k]).map(|k| (outputs[k].name.clone(), shares(&by[k], no_way[k], reach))).collect();
    let from_places = (by_distance.total + placeless) * if probes.is_empty() { 0.0 } else { with_inputs.len() as f64 / probes.len() as f64 };

    // 2. every part's responses to what is far from it
    let parts = domain.part_of_place.iter().max().map_or(0, |m| m + 1);
    let near = domain.graph.within(settings.halo);
    let far: Vec<Vec<usize>> = (0..parts)
        .map(|q| {
            let mut close: Vec<bool> = domain.part_of_place.iter().map(|&p| p == q).collect();
            for i in (0..places).filter(|&i| domain.part_of_place[i] == q) {
                near.adj[i].iter().for_each(|&j| close[j] = true);
            }
            (0..places).filter(|&i| !close[i]).flat_map(|i| of_place[i].iter().copied()).collect()
        })
        .collect();
    let own_outputs: Vec<Vec<usize>> = (0..parts).map(|q| (0..n_out).filter(|&e| domain.place_of_output[e].is_some_and(|p| domain.part_of_place[p] == q)).collect()).collect();
    let mut all: Vec<usize> = of_place.iter().flatten().copied().collect();
    all.sort_unstable();
    let every_input = all.len() <= (parts + 1) * settings.directions;
    let mut singular: Vec<Vec<f64>> = vec![Vec::new(); parts];
    // the sum of squares of a part's responses to all inputs with a place
    let mut to_all = vec![0.0; parts];
    if every_input {
        let mut columns: Vec<Vec<Vec<f64>>> = vec![Vec::new(); parts];
        let is_far: Vec<std::collections::BTreeSet<usize>> = far.iter().map(|l| l.iter().copied().collect()).collect();
        diff.each(all.len(), &|k| vec![(all[k], size[all[k]])], &mut |k, dy| {
            for q in 0..parts {
                let c: Vec<f64> = own_outputs[q].iter().map(|&e| dy[e] / CHANGE).collect();
                to_all[q] += c.iter().map(|v| v * v).sum::<f64>();
                if is_far[q].contains(&all[k]) {
                    columns[q].push(c);
                }
            }
        })?;
        singular = columns.iter().map(|c| singular_values(c)).collect();
    } else {
        let scale = 1.0 / (CHANGE * (settings.directions as f64).sqrt());
        diff.each(settings.directions, &|k| at_random(&all, &mut stream(settings.seed, 3, k as u64)), &mut |_, dy| {
            for q in 0..parts {
                to_all[q] += own_outputs[q].iter().map(|&e| (dy[e] * scale) * (dy[e] * scale)).sum::<f64>();
            }
        })?;
        for q in (0..parts).filter(|&q| !far[q].is_empty()) {
            let mut columns: Vec<Vec<f64>> = Vec::with_capacity(settings.directions);
            diff.each(settings.directions, &|k| at_random(&far[q], &mut stream(settings.seed, 4 + q as u64, k as u64)), &mut |_, dy| {
                columns.push(own_outputs[q].iter().map(|&e| dy[e] * scale).collect());
            })?;
            // (a part's columns are given back before the next part's: a large model leaves little memory)
            singular[q] = singular_values(&columns);
        }
    }
    let responses = (0..parts)
        .map(|q| {
            let singular = std::mem::take(&mut singular[q]);
            let energy: f64 = singular.iter().map(|v| v * v).sum();
            FarResponse {
                part: q,
                places: domain.part_of_place.iter().enumerate().filter(|(_, &p)| p == q).map(|(i, _)| i).collect(),
                far_inputs: far[q].len(),
                far_share: if to_all[q] > 0.0 { energy / to_all[q] } else { 0.0 },
                counts: [0.90, 0.95, 0.99].map(|s| needed(&singular, s)),
                singular_values: singular,
            }
        })
        .collect();

    // 3. everything without a place at once, and then every such input tensor alone
    let mut at = 0;
    let starts: Vec<usize> = inputs.iter().map(|p| { at += p.elements; at - p.elements }).collect();
    let mut from = |list: &[usize], stream_of: u64| -> SplitResult<f64> {
        let (times, mut sum) = (settings.directions.min(16), 0.0);
        diff.each(times, &|k| at_random(list, &mut stream(settings.seed, stream_of, k as u64)), &mut |_, dy| sum += dy.iter().map(|d| d * d).sum::<f64>() / times as f64)?;
        Ok(if sum + from_places > 0.0 { sum / (sum + from_places) } else { 0.0 })
    };
    let without_place = if free.is_empty() { 0.0 } else { from(&free, 1 << 40)? };
    let mut alone = Vec::with_capacity(inputs.len());
    for (k, p) in inputs.iter().enumerate() {
        let own: Vec<usize> = free.iter().copied().filter(|&e| (starts[k]..starts[k] + p.elements).contains(&e)).collect();
        alone.push(match own.len() {
            0 => None,
            n if n == free.len() => Some(without_place),
            _ => Some(from(&own, (1 << 40) + 1 + k as u64)?),
        });
    }
    let mut at = 0;
    let described = inputs
        .iter()
        .zip(&deviation)
        .zip(alone)
        .map(|((p, &d), alone)| {
            let without = domain.place_of_input[at..at + p.elements].iter().filter(|x| x.is_none()).count();
            at += p.elements;
            Described { port: p.clone(), without_place: without, deviation: d, changed: !p.whole && d > 0.0, share_alone: alone }
        })
        .collect();
    Ok(Diagnosis {
        inputs: described,
        places,
        places_changed: probes.len(),
        outputs_without_place: if by_distance.total + placeless > 0.0 { placeless / (by_distance.total + placeless) } else { 0.0 },
        by_distance,
        per_output,
        directions: (!every_input).then_some(settings.directions),
        parts: responses,
        without_place,
        runs: diff.runs,
    })
}

impl Diagnosis {
    /// The figures as canonical JSON; `about`: what was measured (the model, the data, the settings).
    pub(crate) fn to_json(&self, about: Vec<(&'static str, J)>, devices: &[String]) -> String {
        let n = |v: usize| J::Num(v as u128);
        let f = |v: f64| J::Str(format!("{v:?}"));
        let by = |b: &ByDistance| J::Obj(vec![("share_within", J::Arr(b.within.iter().map(|&v| f(v)).collect())), ("share_unconnected", f(b.unconnected)), ("sum_of_squares", f(b.total))]);
        let mut members = about;
        members.extend([
            ("inputs", J::Arr(self.inputs.iter().map(|i| J::Obj(vec![
                ("name", J::Str(i.port.name.clone())),
                ("elements", n(i.port.elements)),
                ("without_place", n(i.without_place)),
                ("standard_deviation", f(i.deviation)),
                ("changed", J::Bool(i.changed)),
                ("share_without_place_alone", i.share_alone.map_or(J::Null, f)),
            ])).collect())),
            ("influence_by_distance", J::Obj(vec![
                ("places", n(self.places)),
                ("places_changed", n(self.places_changed)),
                ("all_outputs", by(&self.by_distance)),
                ("per_output", J::Arr(self.per_output.iter().map(|(name, b)| J::Obj(vec![("name", J::Str(name.clone())), ("influence", by(b))])).collect())),
                ("share_of_outputs_without_place", f(self.outputs_without_place)),
            ])),
            ("far_response", J::Obj(vec![
                ("columns", self.directions.map_or(J::Str("every_input".to_string()), |_| J::Str("random_directions".to_string()))),
                ("directions", self.directions.map_or(J::Null, n)),
                ("parts", J::Arr(self.parts.iter().map(|r| J::Obj(vec![
                    ("part", n(r.part)),
                    ("device", devices.get(r.part).map_or(J::Null, |d| J::Str(d.clone()))),
                    ("places", n(r.places.len())),
                    ("place_numbers", J::Arr(r.places.iter().map(|&p| n(p)).collect())),
                    ("far_inputs", n(r.far_inputs)),
                    ("far_share", f(r.far_share)),
                    ("singular_values_for_90_percent", n(r.counts[0])),
                    ("singular_values_for_95_percent", n(r.counts[1])),
                    ("singular_values_for_99_percent", n(r.counts[2])),
                    ("singular_values", J::Arr(r.singular_values.iter().map(|&v| f(v)).collect())),
                ])).collect())),
            ])),
            ("share_of_inputs_without_place", f(self.without_place)),
            ("runs_of_the_original", J::Num(u128::from(self.runs))),
        ]);
        let mut s = J::Obj(members).text();
        s.push('\n');
        s
    }

    /// The same for a reader, without the singular values.
    pub fn text(&self) -> String {
        let percent = |v: f64| format!("{:.4} %", 100.0 * v);
        let mut s = format!("influence by distance ({} of {} places changed):", self.places_changed, self.places);
        for (r, v) in self.by_distance.within.iter().enumerate().take(12) {
            s += &format!(" within {r}: {};", percent(*v));
        }
        if self.by_distance.unconnected > 0.0 {
            s += &format!(" at places without a way: {};", percent(self.by_distance.unconnected));
        }
        s += "\n";
        s += &match self.directions {
            None => "responses to far inputs, every input a column:\n".to_string(),
            Some(d) => format!("responses to far inputs, {d} random directions per part (a count close to {d} means at least that):\n"),
        };
        for r in &self.parts {
            s += &format!("part {}: {} places, {} far inputs, {} of its response; singular values for 90/95/99 %: {}/{}/{}\n", r.part, r.places.len(), r.far_inputs, percent(r.far_share), r.counts[0], r.counts[1], r.counts[2]);
        }
        for r in &self.parts {
            let ranges = r.places.chunk_by(|a, b| a + 1 == *b).map(|c| if c.len() == 1 { c[0].to_string() } else { format!("{}-{}", c[0], c[c.len() - 1]) }).collect::<Vec<_>>();
            let more = if ranges.len() > SHOWN { format!(" and {} more ranges (all are in the file of -o)", ranges.len() - SHOWN) } else { String::new() };
            s += &format!("places of part {}: {}{more}\n", r.part, ranges[..ranges.len().min(SHOWN)].join(" "));
        }
        s += &format!("inputs without a place: {} of the change\n", percent(self.without_place));
        for i in &self.inputs {
            if let Some(v) = i.share_alone {
                s += &format!("  of input {} alone: {}\n", i.port.name, percent(v));
            }
            if !i.changed {
                s += &format!("not changed: input {} ({})\n", i.port.name, if i.port.whole { "whole numbers".to_string() } else { format!("its standard deviation is {}", i.deviation) });
            }
        }
        s + &format!("{} runs of the original\n", self.runs)
    }
}

/// `dyne sn-diagnose`: `option` gives the value of an option. Returns the text to print; with `-o` the figures are
/// written there.
pub fn command(model: &Path, option: &dyn Fn(&str) -> Option<String>, devices: &crate::device_map::DeviceMapInput) -> SplitResult<String> {
    let bad = |name: &str, reason: String| SplitError::bad_input(name, reason);
    let whole = |name: &str, default: usize| -> SplitResult<usize> { option(name).map_or(Ok(default), |v| v.parse().map_err(|_| bad(name, format!("a whole number, not {v:?}")))) };
    let text = |path: &str| std::fs::read_to_string(path).map_err(|e| SplitError::io(Path::new(path), &e));
    let base = Settings::default();
    let settings = Settings {
        seed: option("--seed").map_or(Ok(0), |v| v.parse().map_err(|_| bad("--seed", format!("a whole number, not {v:?}"))))?,
        halo: whole("--halo", base.halo as usize)? as u32,
        probes: whole("--probes", base.probes)?,
        directions: whole("--directions", base.directions)?,
        sample: whole("--sample", base.sample)?,
    };
    let mut original: Box<dyn Evaluate> = match option("--run-with") {
        Some(c) => Box::new(ByProgram::start(&c)?),
        None => Box::new(ByDyne::new(crate::opgraph::OpGraph::from_onnx_file(model, &[])?)),
    };
    let total = |ports: &[Port]| ports.iter().map(|p| p.elements).sum::<usize>();
    let (n_in, n_out) = (total(original.inputs()), total(original.outputs()));
    let places = match (option("--places-file"), option("--places")) {
        (Some(_), Some(_)) => return Err(bad("--places-file", "--places and --places-file: give one of the two".to_string())),
        (Some(f), _) => crate::sn::Places::from_text(&text(&f)?)?,
        (_, Some(v)) => crate::sn::Places::grid(crate::sn::command::grid_shape(&v)?, 1.0)?,
        _ => return Err(bad("--places-file", "required: a declaration of the places, or a grid (--places 8x8)".to_string())),
    };
    let n = places.len();
    let elements = match option("--elements-file") {
        Some(f) => crate::sn::Elements::from_text(&text(&f)?)?,
        None => crate::sn::Elements::even(n, n_in, n_out).ok_or_else(|| bad("--elements-file", format!("{n_in} inputs and {n_out} outputs do not stand evenly at {n} places: say where each belongs")))?,
    };
    if elements.inputs.iter().chain(&elements.outputs).flatten().any(|&p| p >= n) {
        return Err(bad("--elements-file", format!("it names a place that is not among the {n}")));
    }
    let data = option("--data").ok_or_else(|| bad("--data", "required: samples of the input (a text or .npy file, or a folder of input_0.pb, input_1.pb, ...)".to_string()))?;
    let (samples, data_sha256) = read_samples(Path::new(&data), original.inputs(), n_out)?;
    // the parts: the places divided as a conversion divides them
    let assignment = option("--division").map(|v| division(&v, option("--places").as_deref(), n, devices.map.devices.len())).transpose()?;
    let by_hand = assignment.is_some();
    let split = crate::sn::Settings { assignment, halo: 1, neighbors: option("--neighbors").map_or(Ok(crate::sn::Neighbors::Coupling), |v| crate::sn::Neighbors::parse(&v))?, ..Default::default() };
    let graph = places.graph(&split.neighbors)?;
    let (part_of_place, device_of_part) = crate::sn::divided(&places, devices, &split)?;
    let domain = Domain { graph, place_of_input: elements.inputs, place_of_output: elements.outputs, part_of_place };
    let count = samples.len();
    let d = diagnose(original.as_mut(), &domain, samples, &settings)?;
    let mut file = std::fs::File::open(model).map_err(|e| SplitError::io(model, &e))?;
    let mut hash = crate::sha256::Sha256::new();
    let mut piece = vec![0u8; 1 << 20];
    loop {
        let k = file.read(&mut piece).map_err(|e| SplitError::io(model, &e))?;
        if k == 0 {
            break;
        }
        hash.update(&piece[..k]);
    }
    let n = |v: usize| J::Num(v as u128);
    let about = vec![
        ("model_sha256", J::Str(hash.finish_hex())),
        ("run_with", option("--run-with").map_or(J::Str("dyne".to_string()), |_| J::Str("another_program".to_string()))),
        ("data_sha256", J::Str(data_sha256)),
        ("samples", n(count)),
        ("sample", n(settings.sample)),
        ("seed", J::Num(u128::from(settings.seed))),
        ("change_in_standard_deviations", J::Str(format!("{CHANGE:?}"))),
        ("halo", J::Num(u128::from(settings.halo))),
        ("division", J::Str(if by_hand { "given" } else { "matched" }.to_string())),
    ];
    if let Some(out) = option("-o").or_else(|| option("--output")) {
        crate::error::write_file_atomic(&out, d.to_json(about, &device_of_part).as_bytes())?;
    }
    Ok(d.text())
}

/// Ranges of places that are shown for a part on the screen.
const SHOWN: usize = 40;

/// The part of every place as `--division` gives it: `4x2` cuts a grid (`--places`) into that many equal blocks along every
/// axis, numbered like the places, along the first axis first; anything else is a file with a line `<place> <part>` for
/// every place. There is one part for every device.
fn division(given: &str, grid: Option<&str>, places: usize, devices: usize) -> SplitResult<Vec<usize>> {
    let bad = |reason: String| SplitError::bad_input("--division", reason);
    let parts: Vec<usize> = if !given.is_empty() && given.chars().all(|c| c.is_ascii_digit() || c == 'x') {
        let blocks = crate::sn::command::grid_shape(given)?;
        let Some(grid) = grid else { return Err(bad("blocks are cut from a grid (--places); for --places-file give a file with a line `<place> <part>` for every place".to_string())) };
        let grid = crate::sn::command::grid_shape(grid)?;
        if (0..3).any(|c| blocks[c] == 0 || grid[c] % blocks[c] != 0) {
            return Err(bad(format!("{given} does not cut {} x {} x {} places into equal blocks", grid[0], grid[1], grid[2])));
        }
        let at = |c: usize, p: usize| p / (grid[c] / blocks[c]);
        (0..places).map(|i| at(0, i % grid[0]) + blocks[0] * (at(1, i / grid[0] % grid[1]) + blocks[1] * at(2, i / (grid[0] * grid[1])))).collect()
    } else {
        let text = std::fs::read_to_string(given).map_err(|e| SplitError::io(Path::new(given), &e))?;
        let mut parts = vec![usize::MAX; places];
        for (k, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let numbers: Option<Vec<usize>> = line.split_whitespace().map(|w| w.parse().ok()).collect();
            match numbers.as_deref() {
                Some(&[place, part]) if place < places && part < devices && parts[place] == usize::MAX => parts[place] = part,
                _ => return Err(bad(format!("line {} of {given:?}: `<place> <part>`, every one of the {places} places once, the parts from 0 to {}", k + 1, devices - 1))),
            }
        }
        if let Some(p) = parts.iter().position(|&p| p == usize::MAX) {
            return Err(bad(format!("{given:?} says nothing about place {p}")));
        }
        parts
    };
    let used = parts.iter().collect::<std::collections::BTreeSet<_>>().len();
    if used != devices {
        return Err(bad(format!("{used} parts for {devices} devices: every device has one part")));
    }
    Ok(parts)
}

/// The input numbers of every sample, and the SHA-256 of what was read.
fn read_samples(data: &Path, ports: &[Port], outputs: usize) -> SplitResult<(Vec<Vec<f64>>, String)> {
    let n: usize = ports.iter().map(|p| p.elements).sum();
    if data.is_dir() {
        let mut samples = Vec::new();
        let mut hash = crate::sha256::Sha256::new();
        for (name, tensors) in crate::model_inputs::input_sets(data, ports.len())? {
            let mut x = Vec::with_capacity(n);
            for (k, (t, p)) in tensors.into_iter().zip(ports).enumerate() {
                if t.data.len() != p.elements {
                    return Err(SplitError::bad_input("--data", format!("input {k} of {name:?} has {} numbers; the model reads {}", t.data.len(), p.elements)));
                }
                hash.update(&t.to_bytes());
                x.extend(t.data);
            }
            samples.push(x);
        }
        return Ok((samples, hash.finish_hex()));
    }
    let bytes = std::fs::read(data).map_err(|e| SplitError::io(data, &e))?;
    match crate::sn::Data::from_bytes(&bytes, n, outputs)? {
        crate::sn::Data::Given { inputs, sha256, .. } => Ok((inputs, sha256)),
        crate::sn::Data::Generated { .. } => unreachable!("read from a file"),
    }
}
