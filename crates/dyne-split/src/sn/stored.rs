//! A converted model read back from its output directory, and its split run (issue #561).
//!
//! The directory of `dyne partition --ai-mode structure-native` holds the model in pieces: per part a
//! description with its places, its values from outside and the hash of its weights file, `global.json`, and
//! `neighbors.json`. What they do not say is in [`FILE`]: the positions of the places, which lie on the boundary,
//! and how the original model's elements are laid out over the places. [`read`] puts the [`Model`] together and
//! checks every description, every weights file and the global model against the hashes the plan leads to.
//!
//! [`run_split`] runs it the way devices would: every part holds a view of the values in which only its own places
//! and the values it received are numbers; everything else is "not a number", so a part that read further than
//! its neighbours would spoil its result. The global model gets the summaries and nothing else. The result must
//! equal [`Model::run`], the run in one memory, bit for bit.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::BTreeMap;
use std::format;
use std::path::Path;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::dense::{DenseLayer, Network};
use crate::error::{SplitError, SplitResult};
use crate::json::Value;
use crate::num::Format;
use crate::plan::{PartitionPlan, J};
use crate::sha256::sha256_hex;
use crate::sn::model::{network, GlobalModel, LinearWeights, Local, Model, NetWeights, Run, Summary, Term, Weights};
use crate::sn::{Arrangement, Places};

/// The file with what the others do not hold.
pub const FILE: &str = "model.json";

/// The text of [`FILE`].
pub fn text(model: &Model, arrangement: &Arrangement) -> String {
    let list = |v: &[usize]| J::Arr(v.iter().map(|&x| J::Num(x as u128)).collect());
    let mut s = J::Obj(vec![
        ("positions", J::Arr(model.places.pos.iter().map(|p| J::Arr(p.iter().map(|x| J::Str(format!("{x:?}"))).collect())).collect())),
        ("boundary", J::Arr(model.places.boundary.iter().map(|&b| J::Bool(b)).collect())),
        // element `inputs[k]` of the original model is value `k` of the converted one's input; likewise outputs
        ("inputs", list(&arrangement.inputs)),
        ("outputs", list(&arrangement.outputs)),
    ])
    .text();
    s.push('\n');
    s
}

/// One file while it is read: its name for the errors.
struct File<'a> {
    name: &'a str,
}

impl File<'_> {
    fn bad(&self, key: &str) -> SplitError {
        SplitError::bad_input(self.name, format!("`{key}` is missing or not of the form a conversion writes"))
    }
    fn get<'v>(&self, v: &'v Value, key: &str) -> SplitResult<&'v Value> {
        v.get(key).ok_or_else(|| self.bad(key))
    }
    fn list<'v>(&self, v: &'v Value, key: &str) -> SplitResult<&'v [Value]> {
        self.get(v, key)?.as_arr().ok_or_else(|| self.bad(key))
    }
    fn count(&self, v: &Value, key: &str) -> SplitResult<usize> {
        self.get(v, key)?.as_u64().map(|x| x as usize).ok_or_else(|| self.bad(key))
    }
    fn string<'v>(&self, v: &'v Value, key: &str) -> SplitResult<&'v str> {
        self.get(v, key)?.as_str().ok_or_else(|| self.bad(key))
    }
    fn number(&self, v: &Value, key: &str) -> SplitResult<f64> {
        v.as_str().and_then(|s| s.parse::<f64>().ok()).ok_or_else(|| self.bad(key))
    }
    /// A list of numbers, of the length `n` if given.
    fn numbers(&self, v: &Value, key: &str, n: Option<usize>) -> SplitResult<Vec<f64>> {
        let out = self.list(v, key)?.iter().map(|x| self.number(x, key)).collect::<SplitResult<Vec<_>>>()?;
        if n.is_some_and(|n| n != out.len()) {
            return Err(self.bad(key));
        }
        Ok(out)
    }
    fn counts(&self, v: &Value, key: &str) -> SplitResult<Vec<usize>> {
        self.list(v, key)?.iter().map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| self.bad(key))).collect()
    }
    fn format(&self, v: &Value) -> SplitResult<Format> {
        let name = self.string(v, "format")?;
        [Format::F32, Format::F64].into_iter().find(|f| f.name() == name).ok_or_else(|| self.bad("format"))
    }
    fn network(&self, v: &Value, key: &str, format: Format) -> SplitResult<Network> {
        let mut layers = Vec::new();
        for l in self.list(v, key)? {
            let (n_in, n_out) = (self.count(l, "n_in")?, self.count(l, "n_out")?);
            layers.push(DenseLayer { n_in, n_out, act: self.count(l, "act")? as u32, w: self.numbers(l, "w", Some(n_in * n_out))?, bias: self.numbers(l, "bias", Some(n_out))? });
        }
        Ok(network(format, layers))
    }
    /// The weights of a place that reads `ci` and gives `co` values.
    fn weights(&self, v: &Value, format: Format, ci: usize, co: usize) -> SplitResult<Weights> {
        match self.string(v, "form")? {
            "linear" => {
                let terms = self.list(v, "terms")?.iter().map(|t| {
                    let rel = self.numbers(t, "rel", Some(3))?;
                    Ok(Term { rel: [rel[0], rel[1], rel[2]], own: self.numbers(t, "own", Some(ci * co))?, neighbor: self.numbers(t, "neighbor", Some(ci * co))? })
                });
                Ok(Weights::Linear(LinearWeights { own: self.numbers(v, "own", Some(ci * co))?, terms: terms.collect::<SplitResult<_>>()? }))
            }
            "network" => Ok(Weights::Net(NetWeights { phi: self.network(v, "phi", format)?, psi: self.network(v, "psi", format)?, rel_scale: self.number(self.get(v, "rel_scale")?, "rel_scale")? })),
            _ => Err(self.bad("form")),
        }
    }
}

/// Reads the model of a converted output directory. `E_PLAN_INVALID` for a file that is not the one the plan's
/// hashes name; `E_BAD_INPUT` for one that cannot be read.
pub fn read(dir: &Path, plan: &PartitionPlan) -> SplitResult<(Model, Arrangement)> {
    let load = |name: &str, sha: Option<&str>| -> SplitResult<Value> {
        let path = dir.join(name);
        let text = std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?;
        if sha.is_some_and(|s| s != sha256_hex(text.as_bytes())) {
            return Err(SplitError::plan_invalid("REQ-OPS-2", name, "it is not the file whose SHA-256 the plan leads to"));
        }
        crate::json::parse(&text).map_err(|_| SplitError::bad_input(name, "not JSON"))
    };
    let v = load(FILE, None)?;
    let f = File { name: FILE };
    let pos = f
        .list(&v, "positions")?
        .iter()
        .map(|p| match p.as_arr() {
            Some([x, y, z]) => Ok([f.number(x, "positions")?, f.number(y, "positions")?, f.number(z, "positions")?]),
            _ => Err(f.bad("positions")),
        })
        .collect::<SplitResult<Vec<[f64; 3]>>>()?;
    let boundary = f.list(&v, "boundary")?.iter().map(|b| b.as_bool().ok_or_else(|| f.bad("boundary"))).collect::<SplitResult<Vec<bool>>>()?;
    let n = pos.len();
    if boundary.len() != n {
        return Err(f.bad("boundary"));
    }
    let (inputs, outputs) = (f.counts(&v, "inputs")?, f.counts(&v, "outputs")?);
    for (key, order) in [("inputs", &inputs), ("outputs", &outputs)] {
        let mut seen = order.clone();
        seen.sort_unstable();
        if seen.iter().enumerate().any(|(k, &x)| k != x) {
            return Err(f.bad(key));
        }
    }
    let nb = File { name: "neighbors.json" };
    let v = load(nb.name, None)?;
    let neighbors = nb.list(&v, "places")?.iter().map(|l| l.as_arr().ok_or_else(|| nb.bad("places"))?.iter().map(|x| x.as_u64().map(|x| x as usize).filter(|&x| x < n).ok_or_else(|| nb.bad("places"))).collect()).collect::<SplitResult<Vec<Vec<usize>>>>()?;
    if neighbors.len() != n {
        return Err(nb.bad("places"));
    }
    let part_of_place = plan.part_of_units(n)?;
    let mut parts = Vec::new();
    for part in &plan.parts {
        let (Some(name), Some(sha)) = (&part.artifact, &part.artifact_sha256) else {
            return Err(SplitError::plan_invalid("REQ-PLAN-1", format!("parts[{}].artifact", part.id), "a small model has a description"));
        };
        let f = File { name };
        let v = load(name, Some(sha))?;
        let weights = f.string(&v, "weights")?.to_string();
        let w = load(&weights, Some(f.string(&v, "weights_sha256")?))?;
        parts.push((name.clone(), v, weights, w));
    }
    let Some((_, first, first_weights, w)) = parts.first() else {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", "no part"));
    };
    let wf = File { name: first_weights };
    let format = wf.format(w)?;
    let (ci, co) = (wf.count(w, "values_in")?, wf.count(w, "values_out")?);
    let rounds = File { name: FILE }.count(first, "rounds")? as u32;
    let projection = wf.numbers(w, "summary", None)?;
    if ci == 0 || projection.len() % ci != 0 {
        return Err(wf.bad("summary"));
    }
    let mut outside = vec![0.0; n * co];
    let mut shared: Option<Weights> = None;
    let mut per_place: BTreeMap<usize, Weights> = BTreeMap::new();
    let mut classical = BTreeMap::new();
    for (p, (name, v, weights, w)) in parts.iter().enumerate() {
        let own: Vec<usize> = (0..n).filter(|&i| part_of_place[i] == p).collect();
        let f = File { name };
        for (&i, x) in own.iter().zip(f.numbers(v, "outside", Some(own.len() * co))?.chunks(co.max(1))) {
            outside[i * co..(i + 1) * co].copy_from_slice(x);
        }
        let f = File { name: weights };
        if (f.format(w)?, f.count(w, "values_in")?, f.count(w, "values_out")?) != (format, ci, co) || f.numbers(w, "summary", None)? != projection {
            return Err(f.bad("format"));
        }
        let local = f.get(w, "local")?;
        if f.get(local, "shared")?.as_bool() == Some(true) {
            shared = Some(f.weights(f.get(local, "weights")?, format, ci, co)?);
            continue;
        }
        let list = f.list(local, "weights")?;
        if list.len() != own.len() {
            return Err(f.bad("weights"));
        }
        let into = if local.get("solver").and_then(|s| s.as_str()) == Some("classical") { &mut classical } else { &mut per_place };
        for (&i, x) in own.iter().zip(list) {
            into.insert(i, f.weights(x, format, ci, co)?);
        }
    }
    let local = match shared {
        Some(w) if per_place.is_empty() => Local::Shared(w),
        // a place of a classical part never reads `local`: its own weights stand there too
        None => Local::PerPlace((0..n).map(|i| per_place.get(&i).or(classical.get(&i)).cloned().ok_or_else(|| SplitError::bad_input("weights", format!("place {i} has no weights")))).collect::<SplitResult<_>>()?),
        Some(_) => return Err(SplitError::bad_input("weights", "some parts share their weights and others keep them per place")),
    };
    let global = match &plan.global {
        None => None,
        Some(g) => {
            let f = File { name: "global.json" };
            let v = load(f.name, g.artifact_sha256.as_deref())?;
            let (dim, hidden) = (f.count(&v, "summary_dimension")?, f.count(&v, "hidden")?);
            let (free_in, free_out) = (f.count(&v, "inputs_without_place")?, f.count(&v, "outputs_without_place")?);
            Some(GlobalModel {
                dim,
                hidden,
                own: f.numbers(&v, "own", Some(hidden * dim))?,
                mean: f.numbers(&v, "mean", Some(hidden * dim))?,
                bias: f.numbers(&v, "bias", Some(hidden))?,
                out: f.numbers(&v, "out", Some(hidden))?,
                free_in,
                free_out,
                extra: f.numbers(&v, "extra", Some(hidden * free_in))?,
                free_w: f.numbers(&v, "free_w", Some(hidden * free_out))?,
                free_b: f.numbers(&v, "free_b", Some(free_out))?,
            })
        }
    };
    let model = Model {
        format,
        places: Places { pos, edges: Vec::new(), boundary },
        part_of_place,
        parts: plan.parts.len(),
        values_in: ci,
        values_out: co,
        neighbors,
        outside,
        local,
        classical,
        rounds,
        summary: Summary { dim: projection.len() / ci, projection },
        global,
    };
    let (free_in, free_out) = model.free();
    if (inputs.len(), outputs.len()) != (n * ci + free_in, n * co + free_out) {
        return Err(File { name: FILE }.bad("inputs"));
    }
    Ok((model, Arrangement { inputs, outputs, values_in: ci, values_out: co, free_in, free_out }))
}

/// One run of the model with every part on its own values (see the module's description): what [`Model::run`] gives.
pub fn run_split(m: &Model, x: &[f64]) -> SplitResult<Run> {
    let (n, ci, co) = (m.len(), m.values_in, m.values_out);
    if x.len() != n * ci + m.free().0 {
        return Err(SplitError::bad_input("input", format!("{} values for {n} places of {ci} values each and {} inputs without a place", x.len(), m.free().0)));
    }
    if m.rounds > 1 && ci != co {
        return Err(SplitError::bad_input("rounds", "more than one round needs as many output values per place as input values"));
    }
    let own: Vec<Vec<usize>> = (0..m.parts).map(|p| m.places_of(p)).collect();
    // what a part receives: per sender, the places whose values it reads
    let mut wanted: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (p, places) in own.iter().enumerate() {
        for &j in places.iter().flat_map(|&i| &m.neighbors[i]).filter(|&&j| m.part_of_place[j] != p) {
            wanted.entry((m.part_of_place[j], p)).or_default().push(j);
        }
    }
    for list in wanted.values_mut() {
        list.sort_unstable();
        list.dedup();
    }
    let free: Vec<f64> = x[n * ci..].iter().map(|&v| m.format.round(v)).collect();
    let mut held: Vec<Vec<f64>> = own.iter().map(|places| places.iter().flat_map(|&i| &x[i * ci..(i + 1) * ci]).map(|&v| m.format.round(v)).collect()).collect();
    let view_of = |p: usize, held: &[Vec<f64>]| {
        let mut view = vec![f64::NAN; n * ci];
        for (&i, v) in own[p].iter().zip(held[p].chunks(ci.max(1))) {
            view[i * ci..(i + 1) * ci].copy_from_slice(v);
        }
        view
    };
    // the summaries of the input go up, the corrections come down
    let summaries: Vec<Vec<f64>> = (0..m.parts).map(|p| m.summaries(&view_of(p, &held)).swap_remove(p)).collect();
    let (corrections, free_outputs) = match &m.global {
        Some(g) => (g.corrections(m.format, &summaries, &free), g.free_outputs(m.format, &summaries, &free)),
        None => (vec![0.0; m.parts], Vec::new()),
    };
    let mut exchanged: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    for _ in 0..m.rounds {
        let mut views: Vec<Vec<f64>> = (0..m.parts).map(|p| view_of(p, &held)).collect();
        for (&(from, to), places) in &wanted {
            // the message is made from the sender's values only
            let message: Vec<f64> = places.iter().flat_map(|&j| views[from][j * ci..(j + 1) * ci].to_vec()).collect();
            *exchanged.entry((from, to)).or_default() += message.len() as u64;
            for (&j, v) in places.iter().zip(message.chunks(ci.max(1))) {
                views[to][j * ci..(j + 1) * ci].copy_from_slice(v);
            }
        }
        held = (0..m.parts).map(|p| own[p].iter().flat_map(|&i| m.place_output(i, &views[p], corrections[p])).collect()).collect();
    }
    let mut outputs = vec![0.0; n * co];
    for (places, values) in own.iter().zip(&held) {
        for (&i, v) in places.iter().zip(values.chunks(co.max(1))) {
            outputs[i * co..(i + 1) * co].copy_from_slice(v);
        }
    }
    Ok(Run { outputs, free_outputs, summaries, corrections, exchanged: exchanged.into_iter().map(|((a, b), v)| (a, b, v)).collect() })
}
