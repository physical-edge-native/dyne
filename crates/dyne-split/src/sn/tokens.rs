//! `--convert-mode inherit` for a Transformer whose tokens have places: the plan and the files of a model whose
//! Attention was put together anew ([`crate::sn::attention`]), and running it (issue #561).
//!
//! `dyne partition model.onnx --ai-mode structure-native --convert-mode inherit --places 16x16 --elements-file F
//! --devices D [--halo H] [--pool P] [--neighbors RULE] [--data FILE] -o out/`
//!
//! 1. The places are divided as for the other conversions, every place with the same work: what the model as it is takes for
//!    one on average.
//! 2. The model is rewritten for this division, run once with every part by itself, and what it sends goes into the plan: between parts, to the
//!    global model (the means) and back (their keys and values, and those of the tokens without a place). The amounts do
//!    not depend on the input.
//! 3. With `--pool 1` the plan promises the original's result within `1e-4 (1 + |expected|)`; the run of step 2 is compared
//!    and must be within it. With a larger group the result is an approximation: `--data` is required, the measure is
//!    recorded in the plan, and nothing is passed or failed on it.
//!
//! Two parts that exchange numbers must be neighbours: some of their places are at most `halo` steps apart (at least one). A convolution behind the Transformer also reads diagonally: then
//! the declaration has to say that such places are neighbours, `--neighbors radius:1.5` on a grid.
//!
//! **The output directory** holds `plan.json`, the model file as given, `places.txt` and `elements.txt`, `inherit.json`
//! (halo, group and what was found) and a description per part. The rewritten model is made again from these.
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use std::collections::BTreeMap;
use std::path::Path;
use std::prelude::v1::*;
use std::{format, vec};

use crate::commands::{RunReport, RunSettings};
use crate::coupling::{Coupling, CouplingGraph, Field, Kind, Reach as FieldReach, SharedWeights, Timescale, Unit};
use crate::device_map::DeviceMapInput;
use crate::error::{SplitError, SplitResult};
use crate::json::Value;
use crate::onnx_run::{Dtype, Tensor};
use crate::opgraph::OpGraph;
use crate::oprun::turns::{self, Hooks, Received, Trace, Turn, Turns};
use crate::plan::{PartitionPlan, PlanOptions, Provenance, TaskMetric, J};
use crate::rational::Rational;
use crate::sha256::sha256_hex;
use crate::sn::attention::{self, Reach, Rewritten};
use crate::sn::inherit::{self, Facts, FILE, TOLERANCE};
use crate::sn::mailbox::{Mailboxes, Which};
use crate::sn::neighbors;
use crate::sn::places::{PlaceGraph, Places};
use crate::sn::rows::Sent;
use crate::sn::{ranges, Elements, Neighbors, PlanKind};

/// The settings of [`convert_file`].
#[derive(Clone, Debug)]
pub struct Settings {
    pub reach: Reach,
    pub neighbors: Neighbors,
    pub rate_hz: Rational,
    pub matcher: crate::matching::Settings,
}

/// What the conversion starts from: the model, and where its numbers belong.
struct Ground {
    graph: OpGraph,
    places: Places,
    /// The neighbours by the rule, one step.
    near: PlaceGraph,
    elements: Elements,
    reach: Reach,
    coupling: CouplingGraph,
    /// `(name, SHA-256)` of the model's files.
    files: Vec<(String, String)>,
}

/// The converted model.
pub struct Converted {
    pub plan: PartitionPlan,
    pub kind: PlanKind,
    pub rewritten: Rewritten,
    ground: Ground,
    artifacts: Vec<(String, String)>,
    resource_yaml: String,
}

pub(crate) fn hashes(model: &Path) -> SplitResult<Vec<(String, String)>> {
    // (piece by piece: the weights of a large model take as much memory as the computer has)
    let read = |p: &Path| {
        let digest = || -> std::io::Result<String> {
            let (mut file, mut hash, mut piece) = (std::fs::File::open(p)?, crate::sha256::Sha256::new(), vec![0u8; 1 << 20]);
            loop {
                match std::io::Read::read(&mut file, &mut piece)? {
                    0 => return Ok(hash.finish_hex()),
                    n => hash.update(&piece[..n]),
                }
            }
        };
        digest().map_err(|e| SplitError::io(p, &e))
    };
    let mut files = vec![("model.onnx".to_string(), read(model)?)];
    for name in OpGraph::external_files_of(model)? {
        let sha = read(&model.parent().unwrap_or(Path::new(".")).join(&name))?;
        files.push((name, sha));
    }
    Ok(files)
}

pub(crate) fn files_json(files: &[(String, String)]) -> J {
    J::Arr(files.iter().map(|(name, sha)| J::Arr(vec![J::Str(name.clone()), J::Str(sha.clone())])).collect())
}

/// `E_PLAN_INVALID` when one of the model's files is not the one `v` (the text of [`FILE`]) recorded.
pub(crate) fn same_model(v: &Value, files: &[(String, String)]) -> SplitResult<()> {
    let recorded = v.get("model_sha256").and_then(Value::as_arr).unwrap_or(&[]);
    match files.iter().find(|(name, sha)| !recorded.iter().filter_map(|r| r.as_arr()).any(|r| r.iter().map(Value::as_str).eq([Some(name.as_str()), Some(sha.as_str())]))) {
        Some((name, _)) => Err(SplitError::plan_invalid("REQ-SN-5", name, "the model's file is not the one that was converted (its SHA-256 differs)")),
        None => Ok(()),
    }
}

impl Ground {
    fn new(model: &Path, places: Places, near: PlaceGraph, elements: Option<Elements>, reach: Reach, rate_hz: Rational) -> SplitResult<Ground> {
        let graph = OpGraph::from_onnx_file(model, &[])?;
        let count = |list: &[usize]| list.iter().map(|&v| graph.values[v].len()).sum::<usize>();
        let (inputs, outputs) = (count(&graph.inputs), count(&graph.outputs));
        let elements = elements.or_else(|| Elements::even(places.len(), inputs, outputs)).ok_or_else(|| SplitError::bad_input("--elements-file", format!("{inputs} inputs and {outputs} outputs do not stand evenly at {} places: say where each belongs", places.len())))?;
        for (what, declared, is) in [("inputs", &elements.inputs, inputs), ("outputs", &elements.outputs, outputs)] {
            if declared.len() != is || declared.iter().flatten().any(|&p| p >= places.len()) {
                return Err(SplitError::bad_input("--elements-file", format!("it says where {} {what} belong, among {} places; the model has {is}", declared.len(), places.len())));
            }
        }
        let work = attention::work_of_places(&graph, &elements.inputs, &places)?;
        let units = (0..places.len()).map(|i| {
            let mut u = Unit::new(i as u64, 0, work.place.0, work.place.1, rate_hz);
            u.pos = Some(places.pos[i]);
            u
        }).collect();
        // a token goes to the parts beside it; what is sent in the end follows from the division
        let couplings = near.adj.iter().enumerate().flat_map(|(i, adj)| adj.iter().map(|&j| (i, j)).collect::<Vec<_>>()).map(|(i, j)| Coupling::new(j as u64, i as u64, Rational::ONE, Timescale::Inf, Kind::Info, work.token.max(1))).collect();
        let mut field = Field::new(0, FieldReach::Finite { hops: 1 });
        field.label = "places".to_string();
        let coupling = CouplingGraph::new(vec![field], units, couplings)?.with_shared(vec![SharedWeights { bytes: work.stored, units: vec![(0, places.len() as u64 - 1)] }])?.with_deliveries(places.reads.clone())?;
        Ok(Ground { files: hashes(model)?, graph, places, near, elements, reach, coupling })
    }

    fn rewrite(&self, part_of_place: &[usize]) -> SplitResult<Rewritten> {
        attention::rewrite(&self.graph, &self.elements.inputs, &self.places, &self.near, part_of_place, self.reach)?
            .ok_or_else(|| SplitError::mode_unsupported("--convert-mode inherit", "the model is not message passing over a fixed graph, and no Attention joins tokens of different places"))
    }

    fn drawn(&self, seed: u64) -> SplitResult<Vec<Tensor>> {
        let mut rng = crate::sn::data::Rng(seed);
        self.graph.inputs.iter().map(|&v| {
            let value = &self.graph.values[v];
            if value.int {
                return Err(SplitError::mode_unsupported("--convert-mode inherit", format!("the input {:?} is of whole numbers (words); a Transformer over words has no places in space", value.name)));
            }
            Tensor::new(self.dtype(), value.dims.clone(), (0..value.len()).map(|_| f64::from(rng.symmetric() as f32)).collect()).map_err(Into::into)
        }).collect()
    }

    fn dtype(&self) -> Dtype {
        if self.graph.format.bytes() == 8 { Dtype::F64 } else { Dtype::F32 }
    }

}

/// What a plan says of a model that keeps its weights and computes in its own `format` on every device.
pub(crate) fn options(format: crate::num::Format) -> PlanOptions {
    let model_dtype = Some(crate::device_graph::numeric_of(format));
    PlanOptions { solver: "neural".to_string(), artifacts: false, stability: crate::plan::Stability::of_network("infer"), model_dtype, ..PlanOptions::default() }
}

/// What one inference sends, from the bytes between the workers.
fn sent(bytes: &[u64], devices: usize, parts: usize) -> Sent {
    let mut out = Sent::default();
    for from in 0..devices {
        for to in 0..devices {
            let numbers = bytes[from * devices + to] / 4;
            if numbers == 0 || from == to {
                continue;
            }
            match (from == parts, to == parts) {
                (false, false) => out.between.insert((from, to), numbers),
                (false, true) => out.summaries.insert(from, numbers),
                _ => out.corrections.insert(to, numbers),
            };
        }
    }
    out
}

/// The largest `|got − expected| / (1 + |expected|)` and the relative L2 distance, for each output.
pub(crate) fn differences(got: &[Tensor], expected: &[Tensor]) -> Vec<(f64, f64)> {
    got.iter().zip(expected).map(|(g, e)| {
        let mut worst = 0.0f64;
        for (&g, &e) in g.data.iter().zip(&e.data) {
            let d = (g - e).abs();
            worst = if d.is_nan() { f64::INFINITY } else { worst.max(d / (1.0 + e.abs())) };
        }
        let (off, size) = crate::norm::difference_squares(g.data.iter().copied().zip(e.data.iter().copied()));
        (worst, if off == 0.0 { 0.0 } else { libm::sqrt(off / size) })
    }).collect()
}

fn finish(ground: Ground, part_of_place: &[usize], device_of_part: &[String], devices: &DeviceMapInput, matcher: &crate::matching::Settings, rate_hz: Rational) -> SplitResult<Converted> {
    let resource = devices.resource()?;
    let n = ground.places.len();
    let decided = neighbors::decide(&ground.near.within(ground.reach.halo.max(1)), part_of_place, device_of_part, &resource)?;
    let numbers: Option<Vec<usize>> = device_of_part.iter().map(|id| resource.devices.iter().position(|d| &d.id == id)).collect();
    let numbers = numbers.ok_or_else(|| SplitError::bad_input("parts", "a part's device is not in the device map"))?;
    let device_of_unit: Vec<usize> = part_of_place.iter().map(|&q| numbers[q]).collect();
    let reach = ground.reach;
    let mut notes = vec![
        "structure conversion that keeps the original's weights: one unit per place, with the average work of a place in the original model".to_string(),
        format!("Attention: in full to the tokens at most {} steps from the part and to those without a place; beyond, to means over {} places along every axis, whose keys and values the global model computes", reach.halo, reach.pool),
        format!("bytes per second, network loads and power are for {} uses of the model per second (--rate-hz; 1/3600 unless it is given)", rate_hz.text()),
    ];
    if matcher.mode == crate::matching::Mode::Realtime {
        notes.push(crate::sn::stability::LATE_NOTE.to_string());
    }
    let mut part = crate::plan::plan_division(&ground.coupling, devices, matcher, &Provenance { notes, ..Provenance::default() }, &options(ground.graph.format), &device_of_unit)?;
    if part.plan.parts.iter().map(|p| &p.device).ne(device_of_part) {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", "the parts are not in the order of the split"));
    }
    let parts = device_of_part.len();
    let rewritten = ground.rewrite(part_of_place)?;
    let x = ground.drawn(0)?;
    let (outputs, workers, bytes) = turns::run_apart(&rewritten.graph, &rewritten.worker, &x)?;
    if reach.pool == 1 {
        let worst = differences(&outputs, &crate::oprun::infer(&ground.graph, &x)?).iter().map(|d| d.0).fold(0.0, f64::max);
        if worst > TOLERANCE {
            return Err(SplitError::mode_unsupported("--convert-mode inherit", format!("with groups of one token the converted model differs from the original by {worst:e} (1 + |expected|), more than {TOLERANCE:e}")));
        }
    }
    let planned = sent(&bytes, workers, parts);
    // the numbers of two parts that are not neighbours have no way
    let apart: std::collections::BTreeSet<(usize, usize)> = planned.between.keys().map(|&(a, b)| (a.min(b), a.max(b))).filter(|&(a, b)| !decided.parts.iter().any(|p| (p.a, p.b) == (a, b))).collect();
    if !apart.is_empty() {
        let pairs = apart.iter().map(|&(a, b)| format!("{a} ({}) and {b} ({})", device_of_part[a], device_of_part[b])).collect::<Vec<_>>().join(", ");
        return Err(SplitError::mode_unsupported(
            "--convert-mode inherit",
format!("these pairs of parts exchange numbers and are not neighbours: {pairs}. Either no two of their places are neighbours: give a wider rule, on a grid `--neighbors radius:1.5` (a convolution also reads diagonally) or a larger radius; or their devices are not joined directly in the device map"),
        ));
    }
    let facts = Facts { decided: &decided, planned: &planned, part_of_place, rounds: rewritten.attentions as u64, has_global: !planned.corrections.is_empty(), representative: None, number_bytes: 4 };
    let covered = inherit::fill(&mut part.plan, &facts, &part.supply, device_of_part, rate_hz)?;
    let plan = &mut part.plan;
    let g = &mut plan.guarantees;
    g.equivalence_reference = None;
    if reach.pool == 1 {
        g.equivalence = "tolerance".to_string();
        g.equivalence_tolerance = Rational::parse("0.0001");
        g.conversion = Some("inherit".to_string());
        g.sums = Some(ground.graph.format.name().to_string());
    } else {
        g.equivalence = "task_metric".to_string();
        g.equivalence_tolerance = None;
    }
    let mut artifacts = Vec::new();
    let line = |v: J| { let mut s = v.text(); s.push('\n'); s };
    let text = line(J::Obj(vec![
        ("form", J::Str("attention".to_string())),
        ("halo", J::Num(u128::from(reach.halo))),
        ("pool", J::Num(reach.pool as u128)),
        ("attentions", J::Num(rewritten.attentions as u128)),
        ("tokens_without_a_place", J::Num(rewritten.free_tokens as u128)),
        ("model_sha256", files_json(&ground.files)),
    ]));
    if let Some(g) = &mut plan.global {
        g.artifact_sha256 = Some(sha256_hex(text.as_bytes()));
    }
    artifacts.push((FILE.to_string(), text));
    for part in &mut plan.parts {
        let own: Vec<usize> = (0..n).filter(|&i| part_of_place[i] == part.id).collect();
        let (halo, means) = rewritten.seen[part.id];
        let text = line(J::Obj(vec![
            ("part", J::Num(part.id as u128)),
            ("device", J::Str(part.device.clone())),
            ("solver", J::Str(part.solver.clone())),
            ("format", J::Str(ground.graph.format.name().to_string())),
            ("places", ranges(&own)),
            ("tokens_of_others", J::Num(halo as u128)),
            ("means", J::Num(means as u128)),
            ("model", J::Str("model.onnx".to_string())),
        ]));
        let path = format!("parts/part-{:04}.json", part.id);
        part.artifact = Some(path.clone());
        part.artifact_sha256 = Some(sha256_hex(text.as_bytes()));
        artifacts.push((path, text));
    }
    artifacts.push(("places.txt".to_string(), places_text(&ground.places, &ground.near)));
    artifacts.push(("elements.txt".to_string(), elements_text(&ground.elements)));
    let (_, kind) = inherit::conditions(plan, &resource, device_of_part, covered, true);
    Ok(Converted { plan: part.plan, kind, rewritten, ground, artifacts, resource_yaml: resource.to_yaml() })
}

/// The places and who is next to whom, as [`Places::from_text`] reads them.
fn places_text(places: &Places, near: &PlaceGraph) -> String {
    let mut s = String::new();
    for (i, p) in places.pos.iter().enumerate() {
        s += &format!("place {i} {:?} {:?} {:?}\n", p[0], p[1], p[2]);
    }
    for (a, b) in near.edges() {
        s += &format!("edge {a} {b}\n");
    }
    for r in &places.reads {
        s += &format!("reads {} {} {}\n", r.unit, r.device, r.bytes);
    }
    s
}

/// Where every number belongs, as [`Elements::from_text`] reads it.
fn elements_text(e: &Elements) -> String {
    let mut s = String::new();
    for (side, list) in [("input", &e.inputs), ("output", &e.outputs)] {
        for run in list.chunk_by(|a, b| a == b) {
            s += &match run[0] {
                Some(p) => format!("{side} places {p} 1 {}\n", run.len()),
                None => format!("{side} none {}\n", run.len()),
            };
        }
    }
    s
}

/// The measure of a conversion that is an approximation, over all samples of the data: `one_minus_relative_l2` against the
/// answers in the data, or against the original where there are none.
fn measure(c: &Converted, data: &Path) -> SplitResult<TaskMetric> {
    let g = &c.ground.graph;
    let count = |list: &[usize]| list.iter().map(|&v| g.values[v].len()).sum::<usize>();
    let bytes = std::fs::read(data).map_err(|e| SplitError::io(data, &e))?;
    let crate::sn::Data::Given { inputs, answers, sha256, .. } = crate::sn::Data::from_bytes(&bytes, count(&g.inputs), count(&g.outputs))? else { unreachable!("read from a file") };
    let flat = |t: Vec<Tensor>| t.into_iter().flat_map(|t| t.data).collect::<Vec<f64>>();
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for (k, x) in inputs.into_iter().enumerate() {
        let mut at = 0;
        let x = g.inputs.iter().map(|&v| { let n = g.values[v].len(); at += n; Tensor::new(c.ground.dtype(), g.values[v].dims.clone(), x[at - n..at].to_vec()).map_err(Into::into) }).collect::<SplitResult<Vec<_>>>()?;
        got.push(flat(crate::oprun::infer(&c.rewritten.graph, &x)?));
        want.push(match &answers {
            Some(a) => a[k].clone(),
            None => flat(crate::oprun::infer(g, &x)?),
        });
    }
    let ports: Vec<(String, usize)> = g.outputs.iter().map(|&v| (g.values[v].name.clone(), g.values[v].len())).collect();
    let (value, each) = crate::sn::data::by_group(&got, &want, &crate::sn::data::groups(&ports, &want));
    let groups = if each.len() > 1 { each.into_iter().map(|(name, v)| (name, format!("{v:?}"))).collect() } else { Vec::new() };
    Ok(TaskMetric { metric: "one_minus_relative_l2".to_string(), value: format!("{value:?}"), threshold: None, data_sha256: sha256, seed: 0, batch: None, steps: 0, groups, measured_at_revision: None })
}

/// Converts the ONNX file `model` and writes the output directory; returns what `dyne partition` prints.
pub fn convert_file(model: &Path, places: Places, elements: Option<Elements>, devices: &DeviceMapInput, settings: &Settings, data: Option<&Path>, out: &Path) -> SplitResult<(PartitionPlan, String)> {
    if settings.reach.pool > 1 && data.is_none() {
        return Err(SplitError::bad_input("--data", "with --pool above 1 the result is an approximation, and its measure goes into the plan: give samples of the input (with the right outputs, or without: then the original's are taken)"));
    }
    let near = places.graph(&settings.neighbors)?;
    let ground = Ground::new(model, places, near, elements, settings.reach, settings.rate_hz)?;
    let part = crate::plan::partition_graph(&ground.coupling, devices, &settings.matcher, &Provenance::default(), &options(ground.graph.format))?;
    let part_of_place = part.plan.part_of_units(ground.places.len())?;
    let device_of_part: Vec<String> = part.plan.parts.iter().map(|p| p.device.clone()).collect();
    let mut c = finish(ground, &part_of_place, &device_of_part, devices, &settings.matcher, settings.rate_hz)?;
    c.plan.analysis.notes.extend(part.plan.analysis.notes.iter().filter(|n| !c.plan.analysis.notes.contains(n)).cloned().collect::<Vec<_>>());
    c.plan.decisions = crate::plan::follow_interfaces(&part.plan.decisions, &part.plan.interfaces, &c.plan.interfaces, 4);
    if let Some(data) = data.filter(|_| settings.reach.pool > 1) {
        c.plan.guarantees.task_metric = Some(measure(&c, data)?);
    }
    let staged = crate::error::StagedDir::begin(out)?;
    staged.write("plan.json", c.plan.to_json().as_bytes())?;
    for (name, text) in &c.artifacts {
        staged.write(name, text.as_bytes())?;
    }
    staged.write("resource.yaml", c.resource_yaml.as_bytes())?;
    staged.write("device.yaml", devices.yaml.as_bytes())?;
    staged.write("graph.dcg", crate::dcg::to_text(&c.ground.coupling).as_bytes())?;
    super::command::write_settings(&staged, &settings.matcher)?;
    inherit::copy_model(model, &staged)?;
    staged.commit_output()?;
    let text = summary(out, &c);
    Ok((c.plan, text))
}

fn summary(dir: &Path, c: &Converted) -> String {
    let mut text = format!(
        "{}: kind {}, {} small models, {} neighbour pairs, global model: {}\n",
        dir.display(), c.kind.name(), c.plan.parts.len(), c.plan.interfaces.len(),
        c.plan.global.as_ref().map_or("none".to_string(), |g| format!("on {}", g.device))
    );
    text += &super::command::computes_in(c.ground.graph.format.name(), false);
    text += &format!("weights inherited, nothing trained; {} Attentions with a halo of {} and means over {} places along every axis\n", c.rewritten.attentions, c.ground.reach.halo, c.ground.reach.pool);
    text += &match &c.plan.guarantees.task_metric {
        Some(m) => m.groups.iter().fold(format!("an approximation: {} = {} on the given data\n", m.metric, m.value), |s, (output, value)| s + &format!("  of output {output:?}: {value}\n")),
        None => format!("to agree with the original within {TOLERANCE:e} (1 + |expected|)\n"),
    };
    if let Some(t) = c.plan.traffic.per_inference {
        text += &format!("bytes per inference: {} between small models, {} summaries, {} corrections\n", t.interface, t.summary, t.correction);
    }
    text += &c.plan.traffic.sensor_input_line();
    for (p, (halo, means)) in c.plan.parts.iter().zip(&c.rewritten.seen) {
        let units: u64 = p.units.iter().map(|(a, b)| b - a + 1).sum();
        text += &format!("part {} on {}: {units} places, refers to {halo} tokens of others and {means} means\n", p.id, p.device);
    }
    text
}

/// The conversion made again from the files of `dir`, with the division of `plan`.
fn again(dir: &Path, plan: &PartitionPlan, matcher: &crate::matching::Settings) -> SplitResult<Converted> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let v = crate::json::parse(&read(FILE)?).map_err(|e| SplitError::bad_input(FILE, format!("{e:?}")))?;
    let number = |name: &str| v.get(name).and_then(Value::as_u64).ok_or_else(|| SplitError::bad_input(FILE, format!("\"{name}\" is missing")));
    let reach = Reach { halo: u32::try_from(number("halo")?).unwrap_or(u32::MAX), pool: number("pool")? as usize };
    let places = Places::from_text(&read("places.txt")?)?;
    let near = places.graph(&Neighbors::Coupling)?;
    let coupling = crate::dcg::read_file(&dir.join("graph.dcg"))?;
    let rate_hz = coupling.units().iter().map(|u| u.rate_hz).max().unwrap_or(Rational::ONE);
    let ground = Ground::new(&dir.join("model.onnx"), places, near, Some(Elements::from_text(&read("elements.txt")?)?), reach, rate_hz)?;
    if ground.coupling != coupling {
        return Err(SplitError::plan_invalid("REQ-SN-1", "graph.dcg", "it is not the graph of the model with these places"));
    }
    same_model(&v, &ground.files)?;
    let device_of_part: Vec<String> = plan.parts.iter().map(|p| p.device.clone()).collect();
    let part_of_place = plan.part_of_units(ground.places.len())?;
    finish(ground, &part_of_place, &device_of_part, &super::expected::devices(dir, plan)?, matcher, rate_hz)
}

/// The plan the files of an output directory lead to, with the division of `plan`.
pub(crate) fn expected(dir: &Path, plan: &PartitionPlan, matcher: crate::matching::Settings) -> SplitResult<PartitionPlan> {
    let mut made = again(dir, plan, &matcher)?;
    super::expected::same_files(dir, &made.artifacts)?;
    if made.ground.reach.pool > 1 {
        // the data are not in the directory: the measure is what the conversion found
        // (but which outputs it is given for follows from the model)
        let graph = &made.ground.graph;
        let outputs: Vec<&String> = if graph.outputs.len() > 1 { graph.outputs.iter().map(|&v| &graph.values[v].name).collect() } else { Vec::new() };
        if plan.guarantees.task_metric.as_ref().is_none_or(|m| m.groups.iter().map(|g| &g.0).ne(outputs.iter().copied())) {
            return Err(SplitError::plan_invalid("REQ-SN-1", "guarantees.equivalence.groups", format!("the measure is given for every output of the model, in its order: {outputs:?}")));
        }
        made.plan.guarantees.task_metric.clone_from(&plan.guarantees.task_metric);
    }
    Ok(made.plan)
}

/// A converted model that is ready to be used in the realtime mode ([`crate::sn::realtime`]). The workers are threads, each
/// with the values of its own tokens and those it was sent ([`crate::oprun::turns`]); a message is known by the value it is of.
pub struct Ready {
    graph: OpGraph,
    trace: Trace,
    turns: Turns,
    /// Per value: which exchange of a use its messages belong to, from 1: one more than the last one its computation needs.
    exchange: Vec<u64>,
    sent: Sent,
}

impl Ready {
    pub fn from_dir(dir: &Path, plan: &PartitionPlan) -> SplitResult<Ready> {
        let c = again(dir, plan, &crate::matching::Settings::default())?;
        Ready::new(c.rewritten, plan.parts.len())
    }

    fn new(model: Rewritten, parts: usize) -> SplitResult<Ready> {
        let graph = model.graph;
        let trace = turns::trace(&graph, (&model.worker).into())?;
        let mut exchange = vec![1; graph.values.len()];
        for node in &graph.nodes {
            let mut needs = 1;
            for v in node.op.operands() {
                turns::roots_of(&graph, v, &mut |r| needs = needs.max(exchange[r] + u64::from(!trace.sent[r].is_empty())));
            }
            exchange[node.out] = needs;
        }
        let sent = sent(&trace.bytes(&graph), trace.devices, parts);
        let all = Turns { turns: vec![Turn { nodes: (0, graph.nodes.len()), streamed: Vec::new() }], ahead: false, piece: 1 << 20, kept: 1 << 20 };
        Ok(Ready { graph, trace, turns: all, exchange, sent })
    }

    /// What one use sends.
    pub fn sent(&self) -> &Sent {
        &self.sent
    }

    /// The shapes of the inputs.
    pub fn shapes(&self) -> Vec<Vec<usize>> {
        self.graph.inputs.iter().map(|&v| self.graph.values[v].dims.clone()).collect()
    }
}

impl crate::sn::realtime::Model for Ready {
    type Number = f64;
    fn workers(&self) -> usize {
        self.trace.devices
    }
    fn run(&self, x: &crate::sn::realtime::Numbers, late: Option<&Mailboxes<f64>>) -> SplitResult<crate::sn::realtime::Numbers> {
        let g = &self.graph;
        let float = if g.format == crate::num::Format::F32 { Dtype::F32 } else { Dtype::F64 };
        let inputs = g.inputs.iter().zip(x).map(|(&v, x)| Tensor::new(if g.values[v].int { Dtype::I64 } else { float }, g.values[v].dims.clone(), x.clone())).collect::<Result<Vec<_>, _>>()?;
        let newest = |m: Received| match late {
            Some(boxes) => boxes.exchange(m.from, m.to, Which { number: m.value as u32, exchange: self.exchange[m.value] }, m.numbers),
            None => m.numbers,
        };
        let mut hooks = Hooks { received: late.is_some().then_some(&newest), ..Default::default() };
        let run = turns::run_with(g, Some(&self.trace), &self.turns, &[inputs], &mut hooks)?;
        Ok(run.outputs.into_iter().flatten().map(|t| t.data).collect())
    }
}

/// The same numbers, bit for bit, in the same shapes.
fn equal_bits(a: &[Tensor], b: &[Tensor]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.dims == b.dims && a.data.iter().map(|v| v.to_bits()).eq(b.data.iter().map(|v| v.to_bits())))
}

/// `dyne run out/` for this conversion: every part by itself, with only its own numbers and those it was sent
/// ([`turns::run_apart`]). With `verify_single` the outputs must have the bits of the converted model on one device, and are
/// compared with the original's; with groups of one token that is passed or failed too ([`TOLERANCE`]).
pub fn run_dir(dir: &Path, settings: &RunSettings) -> SplitResult<RunReport> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let plan = PartitionPlan::from_json(&read("plan.json")?)?;
    if settings.steps.is_some_and(|s| s != 1) {
        return Err(SplitError::bad_input("--steps", "one inference is run"));
    }
    let c = again(dir, &plan, &crate::matching::Settings::default())?;
    let (g, parts) = (&c.ground.graph, plan.parts.len());
    let sets: Vec<(String, Vec<Tensor>)> = match &settings.inputs {
        Some(folder) => crate::model_inputs::input_sets(folder, g.inputs.len())?,
        None => vec![(String::new(), c.ground.drawn(settings.input_seed)?)],
    };
    let (mut values, mut counted) = (Vec::new(), Sent::default());
    let mut worst: Vec<(f64, f64)> = vec![(0.0, 0.0); g.outputs.len()];
    let mut same_bits = true;
    for (name, inputs) in &sets {
        if let Some((k, t)) = inputs.iter().enumerate().find(|(k, t)| t.dims != g.values[g.inputs[*k]].dims) {
            return Err(SplitError::bad_input("--inputs", format!("input {k} of {name:?} has the shape {:?}; the model reads {:?}", t.dims, g.values[g.inputs[k]].dims)));
        }
        let (outputs, workers, bytes) = turns::run_apart(&c.rewritten.graph, &c.rewritten.worker, inputs)?;
        counted = sent(&bytes, workers, parts);
        if let Some(folder) = &settings.outputs {
            for (k, t) in outputs.iter().enumerate() {
                crate::error::write_file_atomic(folder.join(name).join(format!("output_{k}.pb")), &t.to_bytes())?;
            }
        }
        if settings.verify_single {
            same_bits &= equal_bits(&outputs, &crate::oprun::infer(&c.rewritten.graph, inputs)?);
            let d = differences(&outputs, &crate::oprun::infer(g, inputs)?);
            worst.iter_mut().zip(d).for_each(|(w, d)| *w = (w.0.max(d.0), w.1.max(d.1)));
        }
        values.extend(outputs.iter().flat_map(|t| t.data.iter().copied()));
    }
    let count = sets.len() as u64;
    let mut text = format!("converted model ({}), weights inherited: {parts} small models, {} Attentions, {count} inferences\n", plan.kind, c.rewritten.attentions);
    let mut measured = Vec::new();
    for (&(from, to), &numbers) in &counted.between {
        let id = plan.interfaces.iter().find(|i| (i.a, i.b) == (from.min(to), from.max(to))).map_or(usize::MAX, |i| i.id);
        measured.push((id, from, to, 4 * numbers, count));
        text += &format!("part {from} to part {to}: {} bytes per inference\n", 4 * numbers);
    }
    if let Some(g) = &plan.global {
        let away = |m: &BTreeMap<usize, u64>| 4 * m.iter().filter(|(&p, _)| plan.parts[p].device != g.device).map(|(_, v)| v).sum::<u64>();
        text += &format!("global model on {}: {} bytes of summaries, {} bytes of corrections per inference from and to other devices\n", g.device, away(&counted.summaries), away(&counted.corrections));
    }
    let mut equal = None;
    if settings.verify_single {
        text += &format!("the parts, each with only its own and its received numbers, against the converted model on one device: the same bits: {}\n", if same_bits { "yes" } else { "no" });
        for (&v, (most, l2)) in g.outputs.iter().zip(&worst) {
            text += &format!("output {:?} against the original model on one device: largest |got - expected| / (1 + |expected|) = {most:e}, relative L2 distance = {l2:e}\n", g.values[v].name);
        }
        if c.ground.reach.pool == 1 {
            let within = worst.iter().all(|w| w.0 <= TOLERANCE);
            equal = Some(within && same_bits);
            text += &format!("within {TOLERANCE:e}: {}\n", if within { "yes" } else { "no" });
        } else {
            // against the original there is no limit, but the parts must compute what the converted model computes
            equal = (!same_bits).then_some(false);
            text += "an approximation (--pool above 1): not passed or failed\n";
        }
    }
    let values_sha256 = sha256_hex(&values.iter().flat_map(|v: &f64| v.to_le_bytes()).collect::<Vec<u8>>());
    let of = |m: &BTreeMap<usize, u64>, p: usize| u128::from(m.get(&p).copied().unwrap_or(0));
    let with_global: Vec<(usize, u128)> = (0..parts).map(|p| (p, 4 * u128::from(count) * (of(&counted.summaries, p) + of(&counted.corrections, p)))).collect();
    let traffic = Some(super::run::counted_traffic(dir, &plan, &measured, &with_global, count)?);
    Ok(RunReport { values, values_sha256, steps: count, measured, equal_to_single: equal, text, traffic, ..RunReport::default() })
}
