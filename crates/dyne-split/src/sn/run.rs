//! Running the output directory of a conversion, split (issue #561).
//!
//! [`run_dir`] is what `dyne run out/` does for a directory `dyne partition --ai-mode structure-native` wrote. It
//! reads the plan and the files the plan names, and nothing of the original model.
//!
//! **Every small model runs by itself.** Each part has a thread that holds the part's own files and the values of
//! its own places. It sends its neighbours the values the plan's interfaces carry, sends its summary to the global
//! model's thread, waits for the correction, and computes its places. A value it did not compute and was not sent
//! is not a number to it, so a read the plan does not provide for cannot pass unnoticed. A part the global model
//! does not reach (its link in the plan is empty) sends no summary and runs with a correction of zero.
//!
//! **The comparison** (`--verify-single`) is with the same converted model computed on one device by a plain loop
//! over all places ([`Loaded::run_single`]): the bits must be equal. It is not a comparison with the original
//! model; how close the converted model is to that is the measure in the plan.
//!
//! **The input** is in the original model's own order of elements: numbers in `[-1, 1)` from `--input-seed`; or
//! `--inputs FOLDER` with `input_0.pb`, `input_1.pb`, … (ONNX tensor files, one after the other); or, for a
//! converted heat problem, its initial values. `--outputs FOLDER` writes all outputs as one flat tensor,
//! `output_0.pb` (the output's shapes are the original's and are not in the directory). More than one step feeds
//! the output back as the input, for a model with as many outputs as inputs whose stability was verified or which
//! was converted with `--allow-unverified`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::BTreeMap;
use std::path::Path;
use std::prelude::v1::*;
use std::sync::mpsc;
use std::{format, vec};

use crate::commands::{RunReport, RunSettings};
use crate::dense::{DenseLayer, Network};
use crate::error::{SplitError, SplitResult};
use crate::json::Value;
use crate::num::Format;
use crate::plan::{PartitionPlan, J};
use crate::sha256::sha256_hex;
use crate::sn::mailbox::{Mailboxes, Which};
use crate::sn::model::{network, AirWeights, GlobalModel, LinearWeights, Local, Model, NetWeights, Summary, Term, Weights};
use crate::sn::{Arrangement, Places, ABSENT, MARK};

/// The file with the places' positions and the layout of the original's elements.
pub const LAYOUT: &str = "layout.json";

/// The content of [`LAYOUT`]. `inputs` and `outputs` ([`Arrangement`]) are `null` when the elements stand place by
/// place in the model's own order; in them `null` is a value the place does not have and `true` the mark of its
/// kind. `tensors`: the output tensors, by name and how many numbers each has; written only for two or more.
pub(crate) fn layout_text(model: &Model, a: &Arrangement, halo: u32, sharing: &super::Sharing, direct: bool, first_places: Option<usize>, tensors: &[(String, usize)]) -> String {
    let order = |list: &[usize]| if a.is_plain() { J::Null } else { J::Arr(list.iter().map(|&e| match e { ABSENT => J::Null, MARK => J::Bool(true), e => J::Num(e as u128) }).collect()) };
    let mut members = vec![
        ("values_in", J::Num(a.values_in as u128)),
        ("values_out", J::Num(a.values_out as u128)),
        ("inputs_without_place", J::Num(a.free_in as u128)),
        ("outputs_without_place", J::Num(a.free_out as u128)),
        ("elements_in", J::Num(a.elements_in as u128)),
        ("elements_out", J::Num(a.elements_out as u128)),
        ("rounds", J::Num(u128::from(model.rounds))),
        ("halo", J::Num(u128::from(halo))),
        ("weights_shared_because", J::Str(sharing.reason.clone())),
        ("weights_form", sharing.form.clone().map_or(J::Null, J::Str)),
        ("weights_from_coefficients", J::Bool(direct)),
        ("weights_from_places", first_places.map_or(J::Null, |n| J::Num(n as u128))),
        ("positions", J::Arr(model.places.pos.iter().map(|p| super::nums(p)).collect())),
        ("boundary", J::Arr(model.places.boundary.iter().map(|&b| J::Num(u128::from(b))).collect())),
        ("inputs", order(&a.inputs)),
        ("outputs", order(&a.outputs)),
    ];
    if tensors.len() > 1 {
        members.push(("output_tensors", J::Arr(tensors.iter().map(|(name, n)| J::Arr(vec![J::Str(name.clone()), J::Num(*n as u128)])).collect())));
    }
    let mut s = J::Obj(members).text();
    s.push('\n');
    s
}

/// A converted model read back from its directory.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub plan: PartitionPlan,
    pub arrangement: Arrangement,
    /// One model per part, as its device holds it: the weights are the part's own, and only the outputs of the
    /// part's own places can be computed with it.
    pub parts: Vec<Model>,
    /// The global model, held by its device only.
    pub global: Option<GlobalModel>,
    /// Whether the global model reaches the part.
    pub reached: Vec<bool>,
    /// The parts without a device at present ([`crate::sn::live`]): they compute nothing, and the outputs of their
    /// places are not-a-number. What others read of them is what the input of the run says there: their last values,
    /// which every reader holds, so nothing is sent. None in a directory just read.
    pub stopped: Vec<bool>,
    /// How many steps of the places' graph a place reads.
    pub halo: u32,
}

/// What a split run gives.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitOutput {
    /// The outputs in the original model's own order.
    pub outputs: Vec<f64>,
    /// `(from part, to part, values of one exchange)`, as counted by the receivers, in increasing order.
    pub exchanged: Vec<(usize, usize, u64)>,
    /// How many summaries the global model received and how many corrections it sent.
    pub summaries: u64,
    pub corrections: u64,
    /// `(part, values of its summary, values of its correction)`, as counted by the global model.
    pub with_global: Vec<(usize, u64, u64)>,
}

fn read(dir: &Path, name: &str) -> SplitResult<String> {
    std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e))
}

/// Reads members of a JSON object of one of the directory's files; a missing or wrong one is `E_BAD_INPUT` with the
/// file and the key.
struct Obj<'a> {
    file: &'a str,
    v: &'a Value,
}

impl<'a> Obj<'a> {
    fn bad(&self, key: &str) -> SplitError {
        SplitError::bad_input(self.file, format!("{key:?} is missing or not of its form"))
    }

    fn get(&self, key: &str) -> SplitResult<&'a Value> {
        self.v.get(key).ok_or_else(|| self.bad(key))
    }

    fn sub(&self, key: &str) -> SplitResult<Obj<'a>> {
        Ok(Obj { file: self.file, v: self.get(key)? })
    }

    fn list(&self, key: &str) -> SplitResult<&'a [Value]> {
        self.get(key)?.as_arr().ok_or_else(|| self.bad(key))
    }

    fn each(&self, key: &str) -> SplitResult<impl Iterator<Item = Obj<'a>>> {
        let file = self.file;
        Ok(self.list(key)?.iter().map(move |v| Obj { file, v }))
    }

    fn text(&self, key: &str) -> SplitResult<&'a str> {
        self.get(key)?.as_str().ok_or_else(|| self.bad(key))
    }

    fn count(&self, key: &str) -> SplitResult<usize> {
        self.get(key)?.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| self.bad(key))
    }

    fn counts(&self, key: &str) -> SplitResult<Vec<usize>> {
        self.list(key)?.iter().map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| self.bad(key))).collect()
    }

    /// Numbers written as text, `many` of them.
    fn numbers(&self, key: &str, many: usize) -> SplitResult<Vec<f64>> {
        let v = numbers(self.get(key)?).ok_or_else(|| self.bad(key))?;
        if v.len() == many {
            Ok(v)
        } else {
            Err(SplitError::bad_input(self.file, format!("{key:?} holds {} numbers, not {many}", v.len())))
        }
    }

    fn number(&self, key: &str) -> SplitResult<f64> {
        self.text(key)?.parse().ok().filter(|v: &f64| v.is_finite()).ok_or_else(|| self.bad(key))
    }
}

fn numbers(v: &Value) -> Option<Vec<f64>> {
    v.as_arr()?.iter().map(|x| x.as_str()?.parse::<f64>().ok().filter(|v| v.is_finite())).collect()
}

fn read_network(o: &Obj<'_>, key: &str, format: Format, inputs: usize, outputs: Option<usize>) -> SplitResult<Network> {
    let mut layers = Vec::new();
    let mut width = inputs;
    for l in o.each(key)? {
        let (n_in, n_out, act) = (l.count("n_in")?, l.count("n_out")?, l.count("act")? as u32);
        if n_in != width || n_out == 0 || act > mlp_core::ACT_MAX {
            return Err(o.bad(key));
        }
        layers.push(DenseLayer { n_in, n_out, act, w: l.numbers("w", n_in.checked_mul(n_out).ok_or_else(|| o.bad(key))?)?, bias: l.numbers("bias", n_out)? });
        width = n_out;
    }
    if layers.is_empty() || outputs.is_some_and(|o| o != width) {
        return Err(o.bad(key));
    }
    Ok(network(format, layers))
}

fn read_weights(o: &Obj<'_>, format: Format, ci: usize, co: usize) -> SplitResult<Weights> {
    use crate::sn::model::{phi_inputs, psi_extra_inputs};
    match o.text("form")? {
        "linear" => {
            let terms: SplitResult<Vec<Term>> = o
                .each("terms")?
                .map(|t| {
                    let rel = t.numbers("rel", 3)?;
                    Ok(Term { rel: [rel[0], rel[1], rel[2]], own: t.numbers("own", ci * co)?, neighbor: t.numbers("neighbor", ci * co)? })
                })
                .collect();
            Ok(Weights::Linear(LinearWeights { own: o.numbers("own", ci * co)?, terms: terms? }))
        }
        "airflow" => {
            let from: Option<Vec<Option<usize>>> = o.list("from")?.iter().map(|v| if v.is_null() { Some(None) } else { v.as_u64().map(|j| Some(j as usize)) }).collect();
            // (the numbers of the places are held against those there are where the model is put together)
            let from = from.filter(|f| f.len() == ci && ci == co && [9, 19].contains(&ci)).ok_or_else(|| o.bad("from"))?;
            Ok(Weights::Air(AirWeights { tau: o.number("tau")?, from }))
        }
        "network" => {
            let phi = read_network(o, "phi", format, phi_inputs(ci), None)?;
            let message = phi.layers.last().map_or(0, |l| l.n_out);
            let psi = read_network(o, "psi", format, message + psi_extra_inputs(ci, co), Some(co))?;
            Ok(Weights::Net(NetWeights { phi, psi, rel_scale: o.number("rel_scale")? }))
        }
        _ => Err(o.bad("form")),
    }
}

/// Whether `dir` holds the output of a conversion.
pub fn is_converted(dir: &Path) -> bool {
    dir.join(LAYOUT).is_file()
}

impl Loaded {
    /// Reads a directory of `dyne partition --ai-mode structure-native`. A file whose hash is not the one recorded
    /// is `E_PLAN_INVALID`; one that cannot be read or has another form is `E_BAD_INPUT`.
    pub fn from_dir(dir: &Path) -> SplitResult<Loaded> {
        let parse = |name: &str, text: &str| crate::json::parse(text).map_err(|e| SplitError::bad_input(name, format!("{e:?}")));
        let changed = |name: &str| SplitError::plan_invalid("REQ-SN-1", name, "the file is not the one the plan was written with (its SHA-256 differs)");
        let same = |name: &str, text: &str, recorded: Option<&str>| if recorded == Some(sha256_hex(text.as_bytes()).as_str()) { Ok(()) } else { Err(changed(name)) };
        let plan_text = read(dir, "plan.json")?;
        let plan = PartitionPlan::from_json(&plan_text)?;
        let raw = parse("plan.json", &plan_text)?;
        let recorded = Obj { file: "plan.json", v: &raw }.sub("weights")?;
        let (layout, neighbors) = (read(dir, LAYOUT)?, read(dir, "neighbors.json")?);
        same(LAYOUT, &layout, Some(recorded.text("layout_sha256")?))?;
        same("neighbors.json", &neighbors, Some(recorded.text("neighbors_sha256")?))?;

        let v = parse(LAYOUT, &layout)?;
        let o = Obj { file: LAYOUT, v: &v };
        let (ci, co, free_in, free_out) = (o.count("values_in")?, o.count("values_out")?, o.count("inputs_without_place")?, o.count("outputs_without_place")?);
        let rounds = u32::try_from(o.count("rounds")?).map_err(|_| o.bad("rounds"))?;
        let halo = u32::try_from(o.count("halo")?).map_err(|_| o.bad("halo"))?;
        let pos: Option<Vec<[f64; 3]>> = o.list("positions")?.iter().map(|p| numbers(p).and_then(|p| <[f64; 3]>::try_from(p).ok())).collect();
        let pos = pos.ok_or_else(|| o.bad("positions"))?;
        let n = pos.len();
        let boundary: Vec<bool> = o.counts("boundary")?.iter().map(|&b| b != 0).collect();
        let (elements_in, elements_out) = (o.count("elements_in")?, o.count("elements_out")?);
        let order = |key: &str, values: usize, elements: usize| -> SplitResult<Vec<usize>> {
            if o.get(key)?.is_null() {
                return if values == elements { Ok((0..elements).collect()) } else { Err(o.bad(key)) };
            }
            let list: Option<Vec<usize>> = o
                .list(key)?
                .iter()
                .map(|v| match v {
                    Value::Null => Some(ABSENT),
                    Value::Bool(true) if key == "inputs" => Some(MARK),
                    v => v.as_u64().map(|e| e as usize).filter(|&e| e < elements),
                })
                .collect();
            let list = list.filter(|l| l.len() == values).ok_or_else(|| o.bad(key))?;
            // every element of the model once
            let mut seen = vec![false; elements];
            let repeated = list.iter().filter(|&&e| e < MARK).any(|&e| core::mem::replace(&mut seen[e], true));
            if repeated || seen.contains(&false) {
                return Err(o.bad(key));
            }
            Ok(list)
        };
        let arrangement = Arrangement {
            inputs: order("inputs", n * ci + free_in, elements_in)?,
            outputs: order("outputs", n * co + free_out, elements_out)?,
            values_in: ci,
            values_out: co,
            free_in,
            free_out,
            elements_in,
            elements_out,
        };
        let v = parse("neighbors.json", &neighbors)?;
        let adjacent: Option<Vec<Vec<usize>>> = v.get("places").and_then(Value::as_arr).and_then(|l| l.iter().map(|p| p.as_arr()?.iter().map(|j| j.as_u64().map(|j| j as usize).filter(|&j| j < n)).collect()).collect());
        let adjacent = adjacent.filter(|a| a.len() == n && boundary.len() == n).ok_or_else(|| SplitError::bad_input("neighbors.json", "\"places\" is missing or does not fit the layout"))?;
        let part_of_place = plan.part_of_units(n)?;

        let mut parts = Vec::with_capacity(plan.parts.len());
        for part in &plan.parts {
            let name = part.artifact.as_deref().ok_or_else(|| SplitError::plan_invalid("REQ-SN-1", "parts.artifact", "a part of a converted model names no file"))?;
            let text = read(dir, name)?;
            same(name, &text, part.artifact_sha256.as_deref())?;
            let v = parse(name, &text)?;
            let o = Obj { file: name, v: &v };
            let format = match o.text("format")? {
                f if f == Format::F32.name() => Format::F32,
                f if f == Format::F64.name() => Format::F64,
                _ => return Err(o.bad("format")),
            };
            let own: Vec<usize> = (0..n).filter(|&i| part_of_place[i] == part.id).collect();
            let given = o.numbers("outside", own.len() * co)?;
            let mut outside = vec![f64::NAN; n * co];
            for (k, &i) in own.iter().enumerate() {
                outside[i * co..(i + 1) * co].copy_from_slice(&given[k * co..(k + 1) * co]);
            }
            let weights_name = o.text("weights")?;
            let weights_text = read(dir, weights_name)?;
            same(weights_name, &weights_text, Some(o.text("weights_sha256")?))?;
            let v = parse(weights_name, &weights_text)?;
            let w = Obj { file: weights_name, v: &v };
            let local = w.sub("local")?;
            let mut classical = BTreeMap::new();
            let shared = local.get("shared")?.as_bool().ok_or_else(|| local.bad("shared"))?;
            let local = if shared {
                Local::Shared(read_weights(&local.sub("weights")?, format, ci, co)?)
            } else {
                let list: SplitResult<Vec<Weights>> = local.each("weights")?.map(|p| read_weights(&p, format, ci, co)).collect();
                let list = list?;
                if list.len() != own.len() {
                    return Err(w.bad("weights"));
                }
                // the places of the other parts are not this device's: they have no weights here
                let mut all = vec![Weights::Linear(LinearWeights { own: Vec::new(), terms: Vec::new() }); n];
                let solver = local.v.get("solver").and_then(Value::as_str);
                for (&i, p) in own.iter().zip(list) {
                    if solver == Some("classical") {
                        classical.insert(i, p);
                    } else {
                        all[i] = p;
                    }
                }
                Local::PerPlace(all)
            };
            let projection = numbers(w.get("summary")?).filter(|p| ci > 0 && p.len() % ci == 0).ok_or_else(|| w.bad("summary"))?;
            parts.push(Model {
                format,
                places: Places { pos: pos.clone(), edges: Vec::new(), boundary: boundary.clone(), reads: Vec::new() },
                part_of_place: part_of_place.clone(),
                parts: plan.parts.len(),
                values_in: ci,
                values_out: co,
                neighbors: adjacent.clone(),
                outside,
                local,
                classical,
                rounds,
                summary: Summary { dim: projection.len() / ci, projection },
                global: None,
            });
        }
        let global = match &plan.global {
            None => None,
            Some(g) => {
                let name = g.artifact.as_deref().ok_or_else(|| SplitError::plan_invalid("REQ-SN-1", "global.artifact", "the global model names no file"))?;
                let text = read(dir, name)?;
                same(name, &text, g.artifact_sha256.as_deref())?;
                let v = parse(name, &text)?;
                let o = Obj { file: name, v: &v };
                let (dim, h) = (o.count("summary_dimension")?, o.count("hidden")?);
                if (o.count("inputs_without_place")?, o.count("outputs_without_place")?) != (free_in, free_out) || parts.iter().any(|p| p.summary.dim != dim) {
                    return Err(SplitError::bad_input(name, "the global model does not fit the layout or the summaries"));
                }
                Some(GlobalModel {
                    dim,
                    hidden: h,
                    own: o.numbers("own", h * dim)?,
                    mean: o.numbers("mean", h * dim)?,
                    bias: o.numbers("bias", h)?,
                    out: o.numbers("out", h)?,
                    free_in,
                    free_out,
                    extra: o.numbers("extra", h * free_in)?,
                    free_w: o.numbers("free_w", free_out * h)?,
                    free_b: o.numbers("free_b", free_out)?,
                })
            }
        };
        let reached = match &plan.global {
            Some(g) => (0..parts.len()).map(|p| g.links.get(p).is_some_and(|l| !l.is_empty())).collect(),
            None => vec![false; parts.len()],
        };
        if parts.is_empty() || (global.is_none() && (free_in > 0 || free_out > 0)) || (rounds > 1 && ci != co) {
            return Err(SplitError::bad_input(LAYOUT, "the layout does not fit the plan"));
        }
        let stopped = vec![false; parts.len()];
        Ok(Loaded { plan, arrangement, parts, global, reached, stopped, halo })
    }

    pub(crate) fn format(&self) -> Format {
        self.parts[0].format
    }

    fn arranged(&self, x: &[f64]) -> SplitResult<Vec<f64>> {
        if x.len() != self.arrangement.elements_in {
            return Err(SplitError::bad_input("input", format!("{} values for a model of {} inputs", x.len(), self.arrangement.elements_in)));
        }
        Ok(self.arrangement.input(x).iter().map(|&v| self.format().round(v)).collect())
    }

    /// The converted model on one device: a plain loop over all places. `x` and the result are in the original
    /// model's own order.
    pub fn run_single(&self, x: &[f64]) -> SplitResult<Vec<f64>> {
        let all = self.arranged(x)?;
        let first = &self.parts[0];
        let (mut u, free) = (all[..first.len() * first.values_in].to_vec(), &all[first.len() * first.values_in..]);
        let read: Vec<usize> = (0..self.parts.len()).filter(|&p| self.reached[p]).collect();
        let summaries: Vec<Vec<f64>> = read.iter().map(|&p| self.parts[p].summary_of(p, &u)).collect();
        let mut corrections = vec![0.0; self.parts.len()];
        let mut free_outputs = Vec::new();
        if let Some(g) = &self.global {
            for (&p, c) in read.iter().zip(g.corrections(first.format, &summaries, free)) {
                corrections[p] = c;
            }
            free_outputs = g.free_outputs(first.format, &summaries, free);
        }
        let start = u.clone();
        let ci = first.values_in;
        for round in 0..first.rounds {
            u = (0..first.len())
                .flat_map(|i| match first.part_of_place[i] {
                    p if self.stopped[p] => vec![f64::NAN; first.values_out],
                    p => self.parts[p].place_output(i, &u, corrections[p]),
                })
                .collect();
            if round + 1 < first.rounds {
                for i in (0..first.len()).filter(|&i| self.stopped[first.part_of_place[i]]) {
                    u[i * ci..(i + 1) * ci].copy_from_slice(&start[i * ci..(i + 1) * ci]);
                }
            }
        }
        u.extend(free_outputs);
        Ok(self.arrangement.output_back(&u))
    }

    /// The converted model split: one thread per part and one for the global model (see the module's
    /// description).
    pub fn run_split(&self, x: &[f64]) -> SplitResult<SplitOutput> {
        self.run_split_late(x, None)
    }

    /// [`Loaded::run_split`] in which, with `late`, every part and the global model go on with the newest messages that
    /// have arrived ([`crate::sn::mailbox`]); the global model is the last worker. What is counted is what was sent.
    pub fn run_split_late(&self, x: &[f64], late: Option<&Mailboxes<f64>>) -> SplitResult<SplitOutput> {
        let all = self.arranged(x)?;
        let first = &self.parts[0];
        let (n, ci, co) = (first.len(), first.values_in, first.values_out);
        let (placed, free) = all.split_at(n * ci);
        // what part `a` sends part `b`: the places of `a` a place of `b` reads
        let mut reads: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        // the places of stopped parts whose last values a part goes on with
        let mut held: Vec<Vec<usize>> = vec![Vec::new(); self.parts.len()];
        for i in 0..n {
            for &j in &first.neighbors[i] {
                let (from, to) = (first.part_of_place[j], first.part_of_place[i]);
                if from != to && self.stopped[from] {
                    held[to].push(j);
                } else if from != to {
                    reads.entry((from, to)).or_default().push(j);
                }
            }
        }
        for (&(from, to), list) in reads.iter_mut() {
            list.sort_unstable();
            list.dedup();
            if !self.plan.interfaces.iter().any(|i| (i.a, i.b) == (from.min(to), from.max(to))) {
                return Err(SplitError::plan_invalid("REQ-SN-1", "interfaces", format!("part {to} reads values of part {from}, and the plan has no interface between them")));
            }
        }
        type Message = Vec<f64>;
        let mut outgoing: Vec<Vec<(&[usize], mpsc::Sender<Message>)>> = (0..self.parts.len()).map(|_| Vec::new()).collect();
        let mut incoming: Vec<Vec<(usize, &[usize], mpsc::Receiver<Message>)>> = (0..self.parts.len()).map(|_| Vec::new()).collect();
        for (&(from, to), list) in &reads {
            let (tx, rx) = mpsc::channel();
            outgoing[from].push((list, tx));
            incoming[to].push((from, list, rx));
        }
        // the thread ends of the summaries and the corrections
        let mut up = Vec::new();
        let mut down: Vec<Option<(mpsc::Sender<Message>, mpsc::Receiver<f64>)>> = Vec::new();
        for p in 0..self.parts.len() {
            if self.global.is_some() && self.reached[p] {
                let ((s_tx, s_rx), (c_tx, c_rx)) = (mpsc::channel(), mpsc::channel());
                up.push((p, s_rx, c_tx));
                down.push(Some((s_tx, c_rx)));
            } else {
                down.push(None);
            }
        }
        // a thread that ends early closes its channels, and the others stop with this instead of waiting
        let gone = || SplitError::plan_invalid("REQ-EXC-2", "interfaces", "a part stopped before the run ended");
        let format = first.format;
        type PartResult = SplitResult<(Vec<(usize, Vec<f64>)>, Vec<(usize, u64)>)>;
        let (results, global): (Vec<(usize, PartResult)>, SplitResult<(Vec<f64>, Vec<(usize, u64, u64)>)>) = std::thread::scope(|scope| {
            let global = scope.spawn(move || {
                let Some(g) = &self.global else { return Ok((Vec::new(), Vec::new())) };
                let mut summaries = Vec::with_capacity(up.len());
                for (p, rx, _) in &up {
                    let summary = rx.recv().map_err(|_| gone())?;
                    summaries.push(match late {
                        Some(m) => m.exchange(*p, self.parts.len(), Which { number: 0, exchange: 1 }, summary),
                        None => summary,
                    });
                }
                for ((_, _, tx), c) in up.iter().zip(g.corrections(format, &summaries, free)) {
                    tx.send(c).map_err(|_| gone())?;
                }
                let counted = up.iter().zip(&summaries).map(|((p, _, _), s)| (*p, s.len() as u64, 1)).collect();
                Ok((g.free_outputs(format, &summaries, free), counted))
            });
            let mut handles = Vec::new();
            for (p, ((out, inc), link)) in outgoing.into_iter().zip(incoming).zip(down).enumerate() {
                let (model, held) = (&self.parts[p], &held[p]);
                if self.stopped[p] {
                    continue;
                }
                handles.push((p, scope.spawn(move || -> PartResult {
                    let own = model.places_of(p);
                    let mut u = vec![f64::NAN; n * ci];
                    for &i in own.iter().chain(held) {
                        u[i * ci..(i + 1) * ci].copy_from_slice(&placed[i * ci..(i + 1) * ci]);
                    }
                    let g = match &link {
                        Some((tx, rx)) => {
                            tx.send(model.summary_of(p, &u)).map_err(|_| gone())?;
                            let correction = rx.recv().map_err(|_| gone())?;
                            late.map_or(correction, |m| m.exchange(self.parts.len(), p, Which { number: 0, exchange: 2 }, vec![correction])[0])
                        }
                        None => 0.0,
                    };
                    let mut received = Vec::new();
                    let mut y = Vec::new();
                    for round in 0..model.rounds {
                        for (list, tx) in &out {
                            tx.send(list.iter().flat_map(|&j| u[j * ci..(j + 1) * ci].iter().copied()).collect()).map_err(|_| gone())?;
                        }
                        for (from, list, rx) in &inc {
                            let mut values = rx.recv().map_err(|_| gone())?;
                            if let Some(m) = late {
                                // (a later round's message waits for the correction and for the rounds before it)
                                let exchange = u64::from(round) + 1 + u64::from(round > 0 && self.global.is_some());
                                values = m.exchange(*from, p, Which { number: round, exchange }, values);
                            }
                            for (&j, v) in list.iter().zip(values.chunks_exact(ci)) {
                                u[j * ci..(j + 1) * ci].copy_from_slice(v);
                            }
                            if round == 0 {
                                received.push((*from, values.len() as u64));
                            }
                        }
                        y = own.iter().map(|&i| (i, model.place_output(i, &u, g))).collect();
                        if round + 1 < model.rounds {
                            u.fill(f64::NAN);
                            for (i, v) in &y {
                                u[i * ci..(i + 1) * ci].copy_from_slice(v);
                            }
                            for &i in held {
                                u[i * ci..(i + 1) * ci].copy_from_slice(&placed[i * ci..(i + 1) * ci]);
                            }
                        }
                    }
                    Ok((y, received))
                })));
            }
            let join = |r: std::thread::Result<PartResult>| r.unwrap_or_else(|_| Err(gone()));
            (handles.into_iter().map(|(p, h)| (p, join(h.join()))).collect(), global.join().unwrap_or_else(|_| Err(gone())))
        });
        // (what no part computes stays not-a-number)
        let mut u = vec![f64::NAN; n * co];
        let mut exchanged = Vec::new();
        for (p, r) in results {
            let (y, received) = r?;
            for (i, v) in y {
                u[i * co..(i + 1) * co].copy_from_slice(&v);
            }
            exchanged.extend(received.into_iter().map(|(from, values)| (from, p, values)));
        }
        exchanged.sort_unstable();
        let (free_outputs, with_global) = global?;
        u.extend(free_outputs);
        Ok(SplitOutput { outputs: self.arrangement.output_back(&u), exchanged, summaries: with_global.len() as u64, corrections: with_global.len() as u64, with_global })
    }
}

/// The input of a run: `(values, steps, how the text names it)`.
pub(crate) fn input(dir: &Path, loaded: &Loaded, settings: &RunSettings) -> SplitResult<(Vec<f64>, u64, String)> {
    let n = loaded.arrangement.elements_in;
    if let Some(folder) = &settings.inputs {
        let mut x = Vec::with_capacity(n);
        let mut k = 0;
        while k == 0 || folder.join(format!("input_{k}.pb")).is_file() {
            x.extend(crate::onnx_run::Tensor::from_file(folder.join(format!("input_{k}.pb")))?.data);
            k += 1;
        }
        if x.len() != n {
            return Err(SplitError::bad_input("--inputs", format!("{} values in {k} files; the model has {n} inputs", x.len())));
        }
        return Ok((x, settings.steps.unwrap_or(1), format!("inputs from {}", folder.display())));
    }
    let problem = dir.join("problem.toml");
    if problem.is_file() {
        let file = crate::problem_file::read_file(&problem).map_err(SplitError::from)?;
        let x = crate::sn::command::problem_start(&file)?;
        if x.len() == n {
            return Ok((x, settings.steps.unwrap_or(file.steps), "the problem's initial values".to_string()));
        }
        return Err(SplitError::bad_input("problem.toml", format!("{} initial values for a model of {n} inputs", x.len())));
    }
    let mut rng = crate::sn::data::Rng(settings.input_seed);
    Ok(((0..n).map(|_| rng.symmetric()).collect(), settings.steps.unwrap_or(1), format!("input from the seed {}", settings.input_seed)))
}

/// The devices the plan of the directory `dir` was made for: those of `device.yaml`. `resource.yaml` may say what a run
/// observed since (a lost device, a weaker link); it is read only when there is no `device.yaml`.
pub(crate) fn resource_of(dir: &Path) -> SplitResult<crate::resource::Resource> {
    if dir.join("device.yaml").exists() {
        return crate::device_map::DeviceMapInput::from_yaml(&read(dir, "device.yaml")?)?.resource();
    }
    crate::resource::Resource::parse(&read(dir, "resource.yaml")?)
}

/// How often per second the model of the directory `dir` is used.
pub(crate) fn rate_of(dir: &Path, plan: &PartitionPlan) -> SplitResult<crate::rational::Rational> {
    Ok(match plan.interfaces.first() {
        Some(i) => i.rate_hz,
        // the parts only talk to the global model: the graph says how often the model is used
        None => crate::dcg::read_file(&dir.join("graph.dcg"))?.units().iter().map(|u| u.rate_hz).max().unwrap_or(crate::rational::Rational::ZERO),
    })
}

/// The traffic a run of a conversion's directory counted, in the plan's classes and bytes per second: `measured` as in
/// [`RunReport::measured`], and `with_global` the bytes every part sent to and got from the global model, both over
/// `steps` steps. A step is one use of the model.
pub(crate) fn counted_traffic(dir: &Path, plan: &PartitionPlan, measured: &[(usize, usize, usize, u64, u64)], with_global: &[(usize, u128)], steps: u64) -> SplitResult<crate::plan::Traffic> {
    let rate = rate_of(dir, plan)?;
    let resource = resource_of(dir)?;
    traffic_on(&resource, plan, measured, with_global, steps, rate)
}

/// [`counted_traffic`] for the devices of `resource` and `rate` uses of the model per second.
pub(crate) fn traffic_on(resource: &crate::resource::Resource, plan: &PartitionPlan, measured: &[(usize, usize, usize, u64, u64)], with_global: &[(usize, u128)], steps: u64, rate: crate::rational::Rational) -> SplitResult<crate::plan::Traffic> {
    let supply = crate::matching::Supply::from_device_graph(&resource.graph());
    let measured: Vec<crate::exec::Measured> = measured
        .iter()
        .filter(|m| plan.interfaces.get(m.0).is_none_or(|i| !i.networks.is_empty()))
        .map(|&(interface, from, to, bytes, n)| crate::exec::Measured { interface, from, to, bytes_per_exchange: bytes, values_per_exchange: 0, exchanges: n, period_steps: 1, bytes: bytes * n })
        .collect();
    let counts = crate::traffic::RunCounts { steps, measured: &measured, summaries: 0, corrections: 0 };
    let out = crate::traffic::measured_traffic_at(plan, &counts, rate)?;
    crate::traffic::with_summaries(out, plan, with_global, steps, &supply, rate)
}

/// `dyne run out/` for the output of a conversion; `None` for any other directory.
pub fn run_dir(dir: &Path, settings: &RunSettings) -> SplitResult<Option<RunReport>> {
    if crate::sn::realtime::runs(dir)? {
        return crate::sn::realtime::run_dir(dir, settings, &crate::sn::realtime::Trouble::default()).map(Some);
    }
    if crate::sn::inherit::is_inherited(dir) {
        return crate::sn::inherit::run_dir(dir, settings).map(Some);
    }
    if !is_converted(dir) {
        return Ok(None);
    }
    let loaded = Loaded::from_dir(dir)?;
    let a = &loaded.arrangement;
    let (mut x, steps, named) = input(dir, &loaded, settings)?;
    if steps == 0 || (steps > 1 && a.elements_in != a.elements_out) {
        return Err(SplitError::bad_input("--steps", format!("{steps} steps: at least one, and more than one only for a model with as many outputs ({}) as inputs ({})", a.elements_out, a.elements_in)));
    }
    if steps > 1 {
        crate::sn::stability::repeated(&loaded.plan.guarantees.stability)?;
    }
    let mut equal = settings.verify_single.then_some(true);
    let mut last = SplitOutput { outputs: Vec::new(), exchanged: Vec::new(), summaries: 0, corrections: 0, with_global: Vec::new() };
    for _ in 0..steps {
        last = loaded.run_split(&x)?;
        if let Some(e) = &mut equal {
            *e &= loaded.run_single(&x)?.iter().zip(&last.outputs).all(|(a, b)| a.to_bits() == b.to_bits());
        }
        x.clone_from(&last.outputs);
    }
    if let Some(folder) = &settings.outputs {
        let dtype = if loaded.format() == Format::F32 { crate::onnx_run::Dtype::F32 } else { crate::onnx_run::Dtype::F64 };
        let t = crate::onnx_run::Tensor::new(dtype, vec![last.outputs.len()], last.outputs.clone())?;
        std::fs::create_dir_all(folder).map_err(|e| SplitError::io(folder, &e))?;
        crate::error::write_file_atomic(&folder.join("output_0.pb"), &t.to_bytes())?;
    }
    let bytes = loaded.format().bytes();
    let rounds = u64::from(loaded.parts[0].rounds);
    let mut text = format!("converted model ({}): {} small models, {steps} steps, {named}\n", loaded.plan.kind, loaded.parts.len());
    let mut measured = Vec::new();
    for &(from, to, values) in &last.exchanged {
        let id = loaded.plan.interfaces.iter().find(|i| (i.a, i.b) == (from.min(to), from.max(to))).map_or(usize::MAX, |i| i.id);
        measured.push((id, from, to, values * bytes, rounds * steps));
        text += &format!("part {from} to part {to}: {} exchanges of {} bytes\n", rounds * steps, values * bytes);
    }
    if let (Some(g), Some(p)) = (&loaded.global, &loaded.plan.global) {
        // what goes over a network, as the plan and the statistics count it
        let away = last.with_global.iter().filter(|(part, _, _)| loaded.plan.parts[*part].device != p.device).count();
        text += &format!("global model on {}: per step {away} summaries of {} bytes and {away} corrections of {bytes} bytes from and to other devices\n", p.device, g.dim as u64 * bytes);
    }
    if let Some(e) = equal {
        text += &format!("equal to the same converted model on one device, every step, bit for bit: {}\n", if e { "yes" } else { "no" });
    }
    let values_sha256 = sha256_hex(&last.outputs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    // every step sends the same
    let with_global: Vec<(usize, u128)> = last.with_global.iter().map(|&(p, up, down)| (p, u128::from((up + down) * bytes) * u128::from(steps))).collect();
    let traffic = Some(counted_traffic(dir, &loaded.plan, &measured, &with_global, steps)?);
    Ok(Some(RunReport { values: last.outputs, values_sha256, steps, measured, equal_to_single: equal, text, traffic, ..RunReport::default() }))
}
