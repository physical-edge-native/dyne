//! `--convert-mode train` for a controller of a whole body: one small model per part of the body and a global model
//! (issue #561).
//!
//! `dyne partition controller.onnx --ai-mode structure-native --convert-mode train --limbs-file limbs.txt --data pairs.npy --devices D -o out/`
//!
//! The places are the parts of the body. Which joints and bodies a part has is declared by their names, and which numbers of the model belong to
//! which joint or body; who is joined to whom follows from the body's tree in its MJCF file ([`Limbs::read`]):
//!
//! ```text
//! mjcf robot.xml                              # beside this file
//! part left_leg left_hip_* left_knee_*        # joints and bodies by name; * stands for anything
//! part trunk pelvis waist_*
//! joints motors left_hip_pitch_joint ...      # a list of joints, in the order the model numbers them
//! input state 0 joints motors x 10            # a value per joint of the list, ten times over
//! input state 290 3 at pelvis                 # three values that belong to a body or a joint
//! output action 0 joints motors
//! sensor left_leg encoder in left_leg         # (optional) the part's readings are of this kind, in this zone
//! ```
//!
//! A part with a `sensor` line is computed on a device that has that kind of sensor, in the zone if one is named (REQ-MAP-9): where no device has it, the
//! conversion ends with `E_NO_SENSOR_DEVICE`. The other parts go where the matching puts them.
//!
//! A joint is of the part that names it. So is a body; one that no part names is of the part of its joint, or else of the body it hangs on.
//! A number of an input or output that no line gives a place is an error that lists it: no small model gets the whole body's inputs, and nothing is
//! passed around the parts unseen.
//!
//! The small models have weights of their own ([`crate::sn::limb_net`]) and are trained on the original's outputs in the data (or, where the data have
//! none, on those Dyne computes with the original). They keep a state between the rounds of one use, so an exchange is not bound to the
//! number of outputs. `--resume DIR` goes on from an earlier conversion with the same sizes: its weights, the optimiser's state, the scales and the
//! count of processor time, which `--max-cpu-hours` limits over all trainings together.
//!
//! `--run-lengths FILE --late-steps 0,1,2 --lost-shares 0,0.1` trains on messages that come late or are lost ([`crate::sn::limb_late`]). The rows of the data
//! are then consecutive steps of recorded runs, whose numbers of rows the file holds, and every eighth row is set aside instead of the last eighth.
//!
//! `--mode realtime` (with `--allow-unverified`: nothing shows that the closed loop is stable) makes the plan for messages that can be late or lost; `dyne run
//! --serve` then runs it as [`crate::sn::limb_run`] says. `--resume DIR --max-steps 0` takes the weights of `DIR` as they are.
//!
//! **The output directory** holds, besides the plan and the declaration, the weights of every part and of the global model, and `training.bin` with
//! `training.json` for going on. The original is not in it: its SHA-256 is recorded.
//!
//! Written by an AI assistant (Claude Code), 2026-12-31.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::prelude::v1::*;
use std::sync::mpsc;
use std::{format, vec};

use crate::commands::{RunReport, RunSettings};
use crate::coupling::{Coupling, CouplingGraph, Field, Kind, Reach, Timescale, Unit};
use crate::device_map::DeviceMapInput;
use crate::error::{SplitError, SplitResult};
use crate::json::Value;
use crate::onnx_run::{Dtype, Tensor};
use crate::plan::{PartitionPlan, Provenance, TaskMetric, J};
use crate::rational::Rational;
use crate::sha256::sha256_hex;
use crate::sn::inherit::{self, Facts, FILE};
use crate::sn::limb_late::{self, Late, Places, Rows};
use crate::sn::limb_net::{self, Net, Progress, Samples, Shape, Training};
use crate::sn::neighbors::{self, Decided};
use crate::sn::places::PlaceGraph;
use crate::sn::rows::Sent;
use crate::sn::{ranges, tokens, PlanKind};

/// The declaration and the body, kept in the output directory.
pub const LIMBS: &str = "limbs.txt";
const BODY: &str = "robot.xml";
const PROGRESS: &str = "training.json";
const MOMENTS: &str = "training.bin";

/// A stretch of the model's inputs or outputs: its name and how many numbers it has.
pub type Port = (String, usize);

/// What the declaration says, resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limbs {
    pub names: Vec<String>,
    /// The parts each part is joined to, in rising order.
    pub joined: Vec<Vec<usize>>,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
    /// The part of every input and output number, all inputs one after the other.
    pub of_input: Vec<usize>,
    pub of_output: Vec<usize>,
    /// The kind of sensor each part reads, and the zone it is in, if the declaration says them.
    pub sensors: Vec<Option<(String, Option<String>)>>,
}

/// Whether `name` is of the form `pattern`, where `*` stands for anything.
fn matches(pattern: &str, name: &str) -> bool {
    let mut pieces = pattern.split('*');
    let Some(mut rest) = pieces.next().and_then(|first| name.strip_prefix(first)) else { return false };
    let mut last = None;
    for piece in pieces {
        if let Some(p) = last.replace(piece) {
            let Some(at) = rest.find(p) else { return false };
            rest = &rest[at + p.len()..];
        }
    }
    last.map_or(rest.is_empty(), |p| rest.ends_with(p))
}

/// The bodies of an MJCF file with the body each hangs on, and the joints with their bodies.
struct Tree {
    bodies: Vec<(String, Option<usize>)>,
    joints: Vec<(String, usize)>,
}

impl Tree {
    fn read(xml: &str) -> Result<Tree, String> {
        // (its rules on what a body's file must be, in its words)
        let named = crate::structure::Body::from_mjcf(xml)?;
        let tags = crate::structure::tags(xml)?;
        let start = tags.iter().position(|t| t.name == "worldbody" && !t.close).ok_or("no <worldbody>")?;
        let (mut tree, mut open) = (Tree { bodies: Vec::new(), joints: Vec::new() }, Vec::new());
        for t in tags[start + 1..].iter().take_while(|t| !(t.name == "worldbody" && t.close)) {
            match (t.name, t.close) {
                ("body", false) => {
                    tree.bodies.push((t.attr_name.unwrap_or("").to_string(), open.last().copied()));
                    if !t.empty {
                        open.push(tree.bodies.len() - 1);
                    }
                }
                ("body", true) => {
                    open.pop();
                }
                ("joint", false) => {
                    let name = named.joints[tree.joints.len()].clone();
                    tree.joints.push((name, *open.last().ok_or("a <joint> outside any body")?));
                }
                _ => {}
            }
        }
        Ok(tree)
    }
}

impl Limbs {
    /// Reads a declaration ([module description](self)) for a model with these inputs and outputs. `xml` is the body's file.
    ///
    /// `E_BAD_INPUT` names the line that is wrong; the joints that are in no part or in two; or all numbers of the inputs and outputs that no line
    /// gives a place.
    pub fn read(text: &str, xml: &str, inputs: &[Port], outputs: &[Port]) -> SplitResult<Limbs> {
        let tree = Tree::read(xml).map_err(|e| SplitError::bad_input("mjcf", e))?;
        let lines: Vec<(usize, Vec<&str>)> = text.lines().enumerate().map(|(k, l)| (k + 1, l.split('#').next().unwrap_or("").split_whitespace().collect::<Vec<_>>())).filter(|(_, w)| !w.is_empty()).collect();
        let wrong = |line: usize, why: String| SplitError::bad_input(format!("limbs: line {line}"), why);
        let mut parts: Vec<(String, Vec<&str>)> = Vec::new();
        let mut lists: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (k, words) in &lines {
            match words.as_slice() {
                ["part", name, patterns @ ..] if !patterns.is_empty() => {
                    if parts.iter().any(|p| p.0 == *name) {
                        return Err(wrong(*k, format!("there is a part {name:?} already")));
                    }
                    if let Some(p) = patterns.iter().find(|p| !tree.joints.iter().any(|j| matches(p, &j.0)) && !tree.bodies.iter().any(|b| matches(p, &b.0))) {
                        return Err(wrong(*k, format!("the body has no joint and no body {p:?}")));
                    }
                    parts.push((name.to_string(), patterns.to_vec()));
                }
                ["joints", name, joints @ ..] if !joints.is_empty() => {
                    let of = |j: &&str| tree.joints.iter().position(|x| x.0 == **j).ok_or_else(|| wrong(*k, format!("the body has no joint {j:?}")));
                    lists.insert(name, joints.iter().map(of).collect::<SplitResult<_>>()?);
                }
                ["mjcf", _] | ["sensor", _, _] | ["sensor", _, _, "in", _] | ["input" | "output", _, _, "joints", _] | ["input" | "output", _, _, "joints", _, "x", _] | ["input" | "output", _, _, _, "at", _] => {}
                _ => return Err(wrong(*k, "a line is `mjcf <file>`, `part <name> <joint or body> ...`, `joints <list> <joint> ...`, `sensor <part> <kind> [in <zone>]`, `input|output <name> <first> joints <list> [x <times>]` or `input|output <name> <first> <count> at <joint or body>`".to_string())),
            }
        }
        if parts.len() < 2 {
            return Err(SplitError::bad_input("limbs", "at least two parts are needed"));
        }
        let mut sensors = vec![None; parts.len()];
        for (k, words) in lines.iter().filter(|(_, w)| w[0] == "sensor") {
            let p = parts.iter().position(|p| p.0 == words[1]).ok_or_else(|| wrong(*k, format!("there is no part {:?}", words[1])))?;
            if sensors[p].replace((words[2].to_string(), words.get(4).map(|z| z.to_string()))).is_some() {
                return Err(wrong(*k, format!("the part {:?} has a sensor already", words[1])));
            }
        }
        // the part of every joint and body
        let named = |name: &str| parts.iter().enumerate().filter(|(_, p)| p.1.iter().any(|x| matches(x, name))).map(|p| p.0).collect::<Vec<usize>>();
        let one = |what: &str, name: &str| match named(name)[..] {
            [] => Ok(None),
            [p] => Ok(Some(p)),
            [p, q, ..] => Err(SplitError::bad_input("limbs", format!("the {what} {name:?} is in the parts {:?} and {:?}", parts[p].0, parts[q].0))),
        };
        let of_joint = tree.joints.iter().map(|j| one("joint", &j.0)).collect::<SplitResult<Vec<_>>>()?;
        let lost: Vec<&str> = tree.joints.iter().zip(&of_joint).filter(|(_, p)| p.is_none()).map(|(j, _)| j.0.as_str()).collect();
        if !lost.is_empty() {
            return Err(SplitError::bad_input("limbs", format!("joints in no part: {}", lost.join(", "))));
        }
        let mut of_body: Vec<Option<usize>> = Vec::new();
        for (b, (name, above)) in tree.bodies.iter().enumerate() {
            let joint = tree.joints.iter().position(|j| j.1 == b).and_then(|j| of_joint[j]);
            of_body.push(one("body", name)?.or(joint).or(above.and_then(|a| of_body[a])));
        }
        // a trunk that nothing names and nothing moves
        if let Some(b) = of_body.iter().position(Option::is_none) {
            return Err(SplitError::bad_input("limbs", format!("the body {:?} is in no part", tree.bodies[b].0)));
        }
        let mut joined = vec![BTreeSet::new(); parts.len()];
        for (b, (_, above)) in tree.bodies.iter().enumerate() {
            if let (Some(p), Some(q)) = (of_body[b], above.and_then(|a| of_body[a])) {
                if p != q {
                    joined[p].insert(q);
                    joined[q].insert(p);
                }
            }
        }
        // the part of every number
        let mut lost = Vec::new();
        let mut assign = |side: &str, ports: &[Port]| -> SplitResult<Vec<usize>> {
            let mut of: Vec<Vec<Option<usize>>> = ports.iter().map(|p| vec![None; p.1]).collect();
            for (k, words) in lines.iter().filter(|(_, w)| w[0] == side) {
                let port = ports.iter().position(|p| p.0 == words[1]).ok_or_else(|| wrong(*k, format!("the model has no {side} {:?}; it has {}", words[1], ports.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(", "))))?;
                let whole = |w: &str| w.parse::<usize>().ok().filter(|&n| n <= 1 << 30).ok_or_else(|| wrong(*k, format!("a whole number, not {w:?}")));
                let first = whole(words[2])?;
                let given: Vec<usize> = if words[3] == "joints" {
                    let list = lists.get(words[4]).ok_or_else(|| wrong(*k, format!("there is no list of joints {:?}", words[4])))?;
                    let times = words.get(6).map_or(Ok(1), |w| whole(w))?;
                    if times.saturating_mul(list.len()) > of[port].len() {
                        return Err(wrong(*k, format!("more numbers than {:?} has: {}", words[1], of[port].len())));
                    }
                    (0..times).flat_map(|_| list.iter().map(|&j| of_joint[j].expect("every joint has a part"))).collect()
                } else {
                    let name = words[5];
                    let joint = tree.joints.iter().position(|j| j.0 == name).and_then(|j| of_joint[j]);
                    let p = joint.or_else(|| tree.bodies.iter().position(|b| b.0 == name).and_then(|b| of_body[b]));
                    let count = whole(words[3])?.min(of[port].len() + 1);
                    vec![p.ok_or_else(|| wrong(*k, format!("the body has no joint and no body {name:?}")))?; count]
                };
                for (e, p) in (first..).zip(given) {
                    match of[port].get_mut(e) {
                        None => return Err(wrong(*k, format!("number {e} of {:?}, which has {}", words[1], ports[port].1))),
                        Some(Some(_)) => return Err(wrong(*k, format!("number {e} of {:?} has a place already", words[1]))),
                        Some(free) => *free = Some(p),
                    }
                }
            }
            for (port, of) in ports.iter().zip(&of) {
                let mut from = None;
                for (e, p) in of.iter().map(|p| p.is_none()).chain([false]).enumerate() {
                    match (p, from) {
                        (true, None) => from = Some(e),
                        (false, Some(a)) => {
                            lost.push(if a + 1 == e { format!("{side} {} {a}", port.0) } else { format!("{side} {} {a} to {}", port.0, e - 1) });
                            from = None;
                        }
                        _ => {}
                    }
                }
            }
            Ok(of.into_iter().flatten().map(|p| p.unwrap_or(0)).collect())
        };
        let (of_input, of_output) = (assign("input", inputs)?, assign("output", outputs)?);
        if !lost.is_empty() {
            return Err(SplitError::bad_input("limbs", format!("numbers without a part of the body: {}", lost.join("; "))));
        }
        if let Some((p, _)) = parts.iter().enumerate().find(|(p, _)| !of_input.contains(p) && !of_output.contains(p)) {
            return Err(SplitError::bad_input("limbs", format!("the part {:?} has no input and no output", parts[p].0)));
        }
        Ok(Limbs { names: parts.into_iter().map(|p| p.0).collect(), joined: joined.into_iter().map(|s| s.into_iter().collect()).collect(), inputs: inputs.to_vec(), outputs: outputs.to_vec(), of_input, of_output, sensors })
    }

    /// Where the numbers of every part are among all of the model: part 0's first, in their order.
    fn order(of: &[usize], parts: usize) -> Vec<usize> {
        (0..parts).flat_map(|p| of.iter().enumerate().filter(move |x| *x.1 == p).map(|x| x.0)).collect()
    }
}

/// The settings of [`convert_file`].
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub width: usize,
    pub summary: usize,
    pub message: usize,
    pub rounds: usize,
    pub global: bool,
    pub training: Training,
    /// Train on messages that come late or are lost, and the file with the numbers of rows of the recorded runs in the data.
    pub late: Option<(Late, std::path::PathBuf)>,
    pub rate_hz: Rational,
    pub matcher: crate::matching::Settings,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            width: 256,
            summary: 32,
            message: 32,
            rounds: 2,
            global: true,
            training: Training { steps: 1000, batch: 256, rate: 1e-3, seed: 0, cpu_seconds: None },
            late: None,
            rate_hz: Rational::ONE,
            matcher: crate::matching::Settings::default(),
        }
    }
}

/// The converted model as its directory holds it.
struct Converted {
    plan: PartitionPlan,
    kind: PlanKind,
    coupling: CouplingGraph,
    /// `(relative path, content)`: what follows from the declaration, the weights and the plan.
    texts: Vec<(String, String)>,
    weights: Vec<(String, Vec<u8>)>,
    resource_yaml: String,
    /// The split the plan is of.
    part: crate::plan::Partitioned,
}

fn shape_of(limbs: &Limbs, joined: Vec<Vec<usize>>, s: &Settings) -> Shape {
    let count = |of: &[usize]| (0..limbs.names.len()).map(|p| of.iter().filter(|&&q| q == p).count()).collect();
    Shape { inputs: count(&limbs.of_input), outputs: count(&limbs.of_output), joined, width: s.width, summary: s.summary, message: s.message, rounds: s.rounds, has_global: s.global }
}

/// One unit per part of the body, with what one use of its small model computes and holds.
fn graph_of(limbs: &Limbs, shape: &Shape, rate_hz: Rational) -> SplitResult<CouplingGraph> {
    let mut field = Field::new(0, Reach::Finite { hops: 1 });
    field.label = "parts of the body".to_string();
    let scales = |p: usize| 2 * (shape.inputs[p] + shape.outputs[p]) as u64;
    let unit = |p: usize| Unit::new(p as u64, 0, 2 * shape.work(p), 4 * (shape.numbers_of(p).len() as u64 + scales(p) + shape.inputs[p] as u64 + shape.width as u64), rate_hz);
    let units = limbs.sensors.iter().enumerate().map(|(p, s)| Unit { sensor: s.as_ref().map(|s| s.0.clone()), zone: s.as_ref().and_then(|s| s.1.clone()), ..unit(p) }).collect();
    let bytes = 4 * (shape.message * shape.rounds) as u64;
    let couplings = limbs.joined.iter().enumerate().flat_map(|(p, l)| l.iter().map(move |&q| Coupling::new(q as u64, p as u64, Rational::ONE, Timescale::Inf, Kind::Info, bytes))).collect();
    Ok(CouplingGraph::new(vec![field], units, couplings)?)
}

/// What one use sends between the parts of the plan: a message goes once to every device that has a neighbour.
fn planned(shape: &Shape, part_of: &[usize], parts: usize) -> Sent {
    let mut out = Sent::default();
    for (from, to) in crossings(shape, part_of) {
        *out.between.entry((part_of[from], to)).or_default() += (shape.message * shape.rounds) as u64;
    }
    if shape.has_global {
        for part in 0..parts {
            let n = (part_of.iter().filter(|&&q| q == part).count() * shape.summary) as u64;
            out.summaries.insert(part, n);
            out.corrections.insert(part, n);
        }
    }
    out
}

/// `(part of the body, part of the plan that needs its message)`, for other devices than its own.
fn crossings(shape: &Shape, part_of: &[usize]) -> BTreeSet<(usize, usize)> {
    shape.joined.iter().enumerate().flat_map(|(p, l)| l.iter().map(move |&q| (q, p))).filter(|&(q, p)| part_of[q] != part_of[p]).map(|(q, p)| (q, part_of[p])).collect()
}

fn floats(v: impl IntoIterator<Item = f32>) -> Vec<u8> {
    v.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn read_floats(path: &Path, count: usize) -> SplitResult<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
    if bytes.len() != 4 * count {
        return Err(SplitError::plan_invalid("REQ-SN-1", path.display().to_string(), format!("{} bytes; {count} numbers of 32 bits are expected", bytes.len())));
    }
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes"))).collect())
}

/// How the settings of the network stand in [`FILE`].
const SIZES: [&str; 5] = ["width", "summary", "message", "rounds", "global"];

/// The options of the split. In the realtime mode the body feeds the model its own output, and values are late: nothing shows that this is stable.
fn options_of(matcher: &crate::matching::Settings) -> crate::plan::PlanOptions {
    let mut o = tokens::options(crate::num::Format::F32);
    if matcher.mode == crate::matching::Mode::Realtime {
        let why = "the outputs move the body, which gives the next inputs, and values between the parts can be late or lost: neither was examined, try it with the body";
        o.stability = crate::plan::Stability { status: "unverified".to_string(), method: "closed_loop".to_string(), evidence: vec![("note".to_string(), why.to_string())] };
    }
    o
}

/// The plan of `net` with part of the body `p` on the device `device_of[p]`. Everything follows from the arguments, so the check of a directory makes it again.
#[allow(clippy::too_many_arguments)]
fn finish(limbs: &Limbs, texts: (&str, &str), net: &Net, coupling: CouplingGraph, original: &str, metric: TaskMetric, devices: &DeviceMapInput, settings: &Settings, device_of: &[usize]) -> SplitResult<Converted> {
    let resource = devices.resource()?;
    let shape = &net.shape;
    let notes = vec![
        format!("structure conversion by parts of the body: {}; who is joined to whom is the body's tree", limbs.names.join(", ")),
        format!("small models with weights of their own: width {}, a summary and a correction of {} numbers per part, {} exchanges in one use with {} numbers to each neighbour", shape.width, shape.summary, shape.rounds, shape.message),
        "trained on the original's outputs; values and sums are 32-bit".to_string(),
        format!("bytes per second, network loads and power are for {} uses of the model per second (--rate-hz)", settings.rate_hz.text()),
    ];
    let mut part = crate::plan::plan_division(&coupling, devices, &settings.matcher, &Provenance { notes, ..Provenance::default() }, &options_of(&settings.matcher), device_of)?;
    let device_of_part: Vec<String> = part.plan.parts.iter().map(|p| p.device.clone()).collect();
    let part_of = part.plan.part_of_units(limbs.names.len())?;
    let decided = decided(limbs, &part_of, &device_of_part, &resource)?;
    if decided.place != shape.joined {
        return Err(SplitError::plan_invalid("REQ-SN-2", "parts", "the parts of the body that talk to each other are not those the weights were trained with"));
    }
    let sent = planned(shape, &part_of, device_of_part.len());
    let facts = Facts { decided: &decided, planned: &sent, part_of_place: &part_of, rounds: shape.rounds as u64, has_global: shape.has_global, representative: None, number_bytes: 4 };
    let covered = inherit::fill(&mut part.plan, &facts, &part.supply, &device_of_part, settings.rate_hz)?;
    let plan = &mut part.plan;
    plan.guarantees.equivalence = "task_metric".to_string();
    plan.guarantees.equivalence_reference = None;
    plan.guarantees.equivalence_tolerance = None;
    plan.guarantees.task_metric = Some(metric);
    let line = |v: J| v.text() + "\n";
    let ports = |list: &[Port]| J::Arr(list.iter().map(|(n, c)| J::Arr(vec![J::Str(n.clone()), J::Num(*c as u128)])).collect());
    let mut weights = Vec::new();
    let global = floats(net.v[shape.numbers_of(shape.parts())].iter().copied());
    let file = line(J::Obj(vec![
        ("form", J::Str("limbs".to_string())),
        ("parts_of_the_body", J::Arr(limbs.names.iter().map(|n| J::Str(n.clone())).collect())),
        ("inputs", ports(&limbs.inputs)),
        ("outputs", ports(&limbs.outputs)),
        (SIZES[0], J::Num(shape.width as u128)),
        (SIZES[1], J::Num(shape.summary as u128)),
        (SIZES[2], J::Num(shape.message as u128)),
        (SIZES[3], J::Num(shape.rounds as u128)),
        (SIZES[4], J::Num(u128::from(shape.has_global))),
        ("global_weights_sha256", J::Str(sha256_hex(&global))),
        ("original_sha256", J::Str(original.to_string())),
    ]));
    if shape.has_global {
        weights.push(("global.weights.bin".to_string(), global));
    }
    if let Some(g) = &mut plan.global {
        g.artifact_sha256 = Some(sha256_hex(file.as_bytes()));
    }
    let mut out = vec![(FILE.to_string(), file), (LIMBS.to_string(), texts.0.to_string()), (BODY.to_string(), texts.1.to_string())];
    let offsets = |list: &[usize], p: usize| list[..p].iter().sum::<usize>()..list[..=p].iter().sum::<usize>();
    for part in &mut plan.parts {
        let own: Vec<usize> = (0..shape.parts()).filter(|&p| part_of[p] == part.id).collect();
        let bytes = floats(own.iter().flat_map(|&p| {
            let scales = net.input[offsets(&shape.inputs, p)].iter().chain(&net.output[offsets(&shape.outputs, p)]).flat_map(|s| [s.0, s.1]);
            net.v[shape.numbers_of(p)].iter().copied().chain(scales).collect::<Vec<f32>>()
        }));
        let mine = |of: &[usize]| ranges(&of.iter().enumerate().filter(|(_, p)| own.contains(p)).map(|x| x.0).collect::<Vec<_>>());
        let (path, name) = (format!("parts/part-{:04}.json", part.id), format!("parts/part-{:04}.weights.bin", part.id));
        let text = line(J::Obj(vec![
            ("part", J::Num(part.id as u128)),
            ("device", J::Str(part.device.clone())),
            ("solver", J::Str(part.solver.clone())),
            ("format", J::Str("f32".to_string())),
            ("parts_of_the_body", J::Arr(own.iter().map(|&p| J::Str(limbs.names[p].clone())).collect())),
            ("inputs", mine(&limbs.of_input)),
            ("outputs", mine(&limbs.of_output)),
            ("weights", J::Str(name.clone())),
            ("weights_sha256", J::Str(sha256_hex(&bytes))),
        ]));
        part.artifact = Some(path.clone());
        part.artifact_sha256 = Some(sha256_hex(text.as_bytes()));
        out.push((path, text));
        weights.push((name, bytes));
    }
    let (_, kind) = inherit::conditions(plan, &resource, &device_of_part, covered, true);
    Ok(Converted { plan: part.plan.clone(), part, kind, coupling, texts: out, weights, resource_yaml: resource.to_yaml() })
}

fn decided(limbs: &Limbs, part_of: &[usize], device_of_part: &[String], resource: &crate::resource::Resource) -> SplitResult<Decided> {
    neighbors::decide(&PlaceGraph { adj: limbs.joined.clone() }, part_of, device_of_part, resource)
}

/// The original: its inputs and outputs and the hash of its file.
pub struct Original<'a> {
    pub path: &'a Path,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
    pub sha256: String,
}

/// The data as numbers of 32 bits, part of the body by part: the samples to train on and those set aside (the last eighth), and the hash of the file.
struct Pairs {
    x: Vec<f32>,
    y: Vec<f32>,
    train: usize,
    count: usize,
    sha256: String,
}

fn pairs(limbs: &Limbs, original: &Original<'_>, data: &Path) -> SplitResult<Pairs> {
    let (nx, ny) = (limbs.of_input.len(), limbs.of_output.len());
    let bytes = std::fs::read(data).map_err(|e| SplitError::io(data, &e))?;
    let sha256 = sha256_hex(&bytes);
    let (rows, width) = crate::sn::data::rows_f32(&bytes, nx, ny)?;
    drop(bytes);
    let count = rows.len() / width;
    if count < 2 {
        return Err(SplitError::bad_input("data", "at least two samples are needed: one to train on and one to measure on"));
    }
    let n = limbs.names.len();
    let (ox, oy) = (Limbs::order(&limbs.of_input, n), Limbs::order(&limbs.of_output, n));
    let mut x = Vec::with_capacity(count * nx);
    rows.chunks_exact(width).for_each(|r| x.extend(ox.iter().map(|&e| r[e])));
    let mut y = Vec::with_capacity(count * ny);
    if width > nx {
        rows.chunks_exact(width).for_each(|r| y.extend(oy.iter().map(|&e| r[nx + e])));
    } else {
        let g = crate::opgraph::OpGraph::from_onnx_file(original.path, &[])?;
        for r in rows.chunks_exact(width) {
            let mut at = 0;
            let inputs = g.inputs.iter().map(|&v| {
                let len = g.values[v].len();
                at += len;
                Tensor::new(if g.format == crate::num::Format::F32 { Dtype::F32 } else { Dtype::F64 }, g.values[v].dims.clone(), r[at - len..at].iter().map(|&v| v.into()).collect()).map_err(Into::into)
            });
            let out: Vec<f64> = crate::oprun::infer(&g, &inputs.collect::<SplitResult<Vec<_>>>()?)?.into_iter().flat_map(|t| t.data).collect();
            y.extend(oy.iter().map(|&e| out[e] as f32));
        }
    }
    Ok(Pairs { x, y, train: count - (count / 8).max(1), count, sha256 })
}

/// The row at which the recorded run of every row starts, from the numbers of rows of the runs.
fn starts(text: &str, rows: usize) -> SplitResult<Vec<usize>> {
    let wrong = |why: String| SplitError::bad_input("--run-lengths", why);
    let mut out = Vec::with_capacity(rows);
    for word in text.split_whitespace() {
        let n: usize = word.parse().map_err(|_| wrong(format!("a number of rows, not {word:?}")))?;
        let start = out.len();
        if n > rows - start {
            return Err(wrong(format!("the recorded runs have more rows than the {rows} of the data")));
        }
        out.resize(start + n, start);
    }
    if out.len() != rows {
        return Err(wrong(format!("the recorded runs have {} rows, the data {rows}", out.len())));
    }
    Ok(out)
}

/// Trains the small models of the parts of the body and the global model on `data` and writes the output directory; returns the plan and what
/// `dyne partition` prints. `resume`: the directory of an earlier conversion to go on from.
#[allow(clippy::too_many_arguments)]
pub fn convert_file(original: &Original<'_>, limbs_file: &Path, devices: &DeviceMapInput, settings: &Settings, data: &Path, resume: Option<&Path>, out: &Path) -> SplitResult<(PartitionPlan, String)> {
    let read = |p: &Path| std::fs::read_to_string(p).map_err(|e| SplitError::io(p, &e));
    for (name, v) in [("--width", settings.width), ("--summary-dim", settings.summary), ("--message-dim", settings.message), ("--rounds", settings.rounds), ("--batch", settings.training.batch)] {
        if v == 0 || v > 1 << 16 {
            return Err(SplitError::bad_input(name, format!("from 1 to 65536, not {v}")));
        }
    }
    let text = read(limbs_file)?;
    let Some(name) = text.lines().find_map(|l| l.split('#').next()?.trim().strip_prefix("mjcf ")).map(str::trim) else { return Err(SplitError::bad_input("limbs", "a line `mjcf <file>` names the body's file")) };
    let xml = read(&limbs_file.parent().unwrap_or(Path::new(".")).join(name))?;
    let limbs = Limbs::read(&text, &xml, &original.inputs, &original.outputs)?;
    // (in the output directory the body's file has another name)
    let text: String = text.lines().map(|l| if l.split('#').next().unwrap_or("").trim().starts_with("mjcf ") { format!("mjcf {BODY}\n") } else { format!("{l}\n") }).collect();
    // the split first: it says who can talk to whom
    let resource = devices.resource()?;
    let whole = shape_of(&limbs, limbs.joined.clone(), settings);
    let coupling = graph_of(&limbs, &whole, settings.rate_hz)?;
    let split = crate::plan::partition_graph(&coupling, devices, &settings.matcher, &Provenance::default(), &options_of(&settings.matcher))?;
    let part_of = split.plan.part_of_units(limbs.names.len())?;
    let device_of_part: Vec<String> = split.plan.parts.iter().map(|p| p.device.clone()).collect();
    if settings.global {
        super::named_global_does(&split.supply, &device_of_part)?;
    }
    let device_of: Vec<usize> = part_of.iter().map(|&p| resource.devices.iter().position(|d| d.id == device_of_part[p]).expect("a device of the map")).collect();
    let shape = shape_of(&limbs, decided(&limbs, &part_of, &device_of_part, &resource)?.place, settings);
    let pairs = pairs(&limbs, original, data)?;
    let (nx, ny) = (limbs.of_input.len(), limbs.of_output.len());
    let (mut net, mut progress) = match resume {
        Some(dir) => {
            let (net, progress) = (load(dir)?.1, load_progress(dir)?);
            if net.shape != shape || progress.first.len() != net.v.len() {
                return Err(SplitError::bad_input("--resume", "the conversion there has other parts, sizes or neighbours"));
            }
            (net, progress)
        }
        None => {
            let input = limb_net::columns(&pairs.x[..pairs.train * nx], nx).into_iter().map(|(m, d)| (m as f32, if d > 1e-6 { (1.0 / d) as f32 } else { 0.0 })).collect();
            let output = limb_net::columns(&pairs.y[..pairs.train * ny], ny).into_iter().map(|(m, d)| (m as f32, if d > 1e-6 { d as f32 } else { 1.0 })).collect();
            let v = shape.initial(settings.training.seed);
            let zeros = vec![0.0; v.len()];
            (Net { shape, v, input, output }, Progress { steps: 0, cpu_seconds: 0.0, first: zeros.clone(), second: zeros })
        }
    };
    let (before, spent) = (progress.steps, progress.cpu_seconds);
    // with recorded runs the rows stay in their order, and every eighth is set aside
    let runs = settings.late.as_ref().map(|(late, file)| Ok::<_, SplitError>((late, starts(&read(file)?, pairs.count)?))).transpose()?;
    let (targets, aside): (Vec<usize>, Vec<usize>) = if runs.is_some() { (0..pairs.count).partition(|k| k % 8 != 7) } else { (Vec::new(), (pairs.train..pairs.count).collect()) };
    let loss = match &runs {
        Some((late, start)) => {
            // where the global model is, the finished plan says: it is the same one with the weights as they are now
            let metric = TaskMetric { metric: String::new(), value: "0".to_string(), threshold: None, data_sha256: String::new(), seed: 0, batch: None, steps: 0, groups: Vec::new(), measured_at_revision: None };
            let plan = finish(&limbs, (&text, &xml), &net, coupling.clone(), &original.sha256, metric, devices, settings, &device_of)?.plan;
            let global = plan.global.as_ref().and_then(|g| device_of_part.iter().position(|d| *d == g.device)).unwrap_or(device_of_part.len());
            limb_late::fit(&mut net, &mut progress, &Rows { x: &pairs.x, y: &pairs.y, start, targets: &targets }, &Places { part: part_of.clone(), global }, late, &settings.training)
        }
        None => limb_net::fit(&mut net, &mut progress, &Samples { x: &pairs.x[..pairs.train * nx], y: &pairs.y[..pairs.train * ny] }, &settings.training),
    };
    if net.v.iter().any(|v| !v.is_finite()) {
        return Err(SplitError::bad_input("--learning-rate", format!("the weights did not stay finite (mean squared difference {loss:e}): a smaller step is needed")));
    }
    // the measure, on the samples set aside
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for &k in &aside {
        got.push(net.run(&pairs.x[k * nx..(k + 1) * nx], false).into_iter().map(f64::from).collect::<Vec<f64>>());
        want.push(pairs.y[k * ny..(k + 1) * ny].iter().map(|&v| f64::from(v)).collect::<Vec<f64>>());
    }
    let names = Limbs::order(&limbs.of_output, limbs.names.len());
    let ordered: Vec<usize> = { let mut at = vec![0; ny]; names.iter().enumerate().for_each(|(k, &e)| at[e] = k); at };
    let back = |rows: &[Vec<f64>]| rows.iter().map(|r| ordered.iter().map(|&k| r[k]).collect()).collect::<Vec<Vec<f64>>>();
    let (got, want) = (back(&got), back(&want));
    let (value, each) = crate::sn::data::by_group(&got, &want, &crate::sn::data::groups(&limbs.outputs, &want));
    let groups = if limbs.outputs.len() > 1 { each.into_iter().map(|(name, v)| (name, format!("{v:?}"))).collect() } else { Vec::new() };
    let metric = TaskMetric { metric: "one_minus_relative_l2".to_string(), value: format!("{value:?}"), threshold: None, data_sha256: pairs.sha256.clone(), seed: settings.training.seed, batch: Some(settings.training.batch as u64), steps: progress.steps, groups, measured_at_revision: None };
    let c = finish(&limbs, (&text, &xml), &net, coupling, &original.sha256, metric, devices, settings, &device_of)?;
    let staged = crate::error::StagedDir::begin(out)?;
    staged.write("plan.json", c.plan.to_json().as_bytes())?;
    for (name, bytes) in c.texts.iter().map(|(n, t)| (n, t.as_bytes())).chain(c.weights.iter().map(|(n, b)| (n, &b[..]))) {
        staged.write(name, bytes)?;
    }
    staged.write("resource.yaml", c.resource_yaml.as_bytes())?;
    staged.write("device.yaml", devices.yaml.as_bytes())?;
    staged.write("graph.dcg", crate::dcg::to_text(&c.coupling).as_bytes())?;
    super::command::write_settings(&staged, &settings.matcher)?;
    staged.write(MOMENTS, &floats(progress.first.iter().chain(&progress.second).copied()))?;
    staged.write(PROGRESS, format!("{{\"steps\":{},\"cpu_seconds\":\"{:?}\"}}\n", progress.steps, progress.cpu_seconds).as_bytes())?;
    staged.commit_output()?;
    let mut said = format!("{}: kind {}, {} small models, {} neighbour pairs, global model: {}\n", out.display(), c.kind.name(), c.plan.parts.len(), c.plan.interfaces.len(), c.plan.global.as_ref().map_or("none".to_string(), |g| format!("on {}", g.device)));
    said += "computes in f32\n";
    said += &format!("weights trained: {} steps ({} now) on {} samples{}, mean squared difference {loss:.3e} of the outputs' variance; one_minus_relative_l2 = {value:?} on the {} set aside\n", progress.steps, progress.steps - before, pairs.count - aside.len(), settings.late.as_ref().map_or(String::new(), |(l, _)| format!(" with messages {:?} steps late and {:?} of them lost", l.steps, l.drops)), aside.len());
    said += &format!("processor time of all trainings: {:.3} h ({:.3} h now)\n", progress.cpu_seconds / 3600.0, (progress.cpu_seconds - spent) / 3600.0);
    if let Some(t) = c.plan.traffic.per_inference {
        said += &format!("bytes per use: {} between small models, {} summaries, {} corrections\n", t.interface, t.summary, t.correction);
    }
    for (name, p) in limbs.names.iter().zip(&part_of) {
        said += &format!("{name}: part {p} on {}\n", device_of_part[*p]);
    }
    Ok((c.plan, said))
}

fn load_progress(dir: &Path) -> SplitResult<Progress> {
    let path = dir.join(PROGRESS);
    let v = crate::json::parse(&std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?).map_err(|e| SplitError::bad_input(PROGRESS, format!("{e:?}")))?;
    let (Some(steps), Some(cpu_seconds)) = (v.get("steps").and_then(Value::as_u64), v.get("cpu_seconds").and_then(Value::as_str).and_then(|s| s.parse().ok())) else {
        return Err(SplitError::bad_input(PROGRESS, "the steps and the processor time are missing"));
    };
    let path = dir.join(MOMENTS);
    let len = std::fs::metadata(&path).map_err(|e| SplitError::io(&path, &e))?.len() as usize / 4;
    let mut first = read_floats(&path, len)?;
    let second = first.split_off(len / 2);
    Ok(Progress { steps, cpu_seconds, first, second })
}

/// The declaration, the converted model, the plan and the settings in it, from an output directory.
fn load(dir: &Path) -> SplitResult<(Limbs, Net, PartitionPlan, Value)> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let plan = PartitionPlan::from_json(&read("plan.json")?)?;
    let text = read(FILE)?;
    if plan.global.as_ref().is_some_and(|g| g.artifact_sha256.as_deref() != Some(sha256_hex(text.as_bytes()).as_str())) {
        return Err(SplitError::plan_invalid("REQ-SN-1", FILE, "the file is not the one the plan was written with (its SHA-256 differs)"));
    }
    let v = crate::json::parse(&text).map_err(|e| SplitError::bad_input(FILE, format!("{e:?}")))?;
    let wrong = |what: &str| SplitError::bad_input(FILE, format!("{what:?} is missing or not of its form"));
    let ports = |key: &str| -> SplitResult<Vec<Port>> {
        let list = v.get(key).and_then(Value::as_arr).ok_or_else(|| wrong(key))?;
        list.iter().map(|p| match p.as_arr() { Some([n, c]) => Some((n.as_str()?.to_string(), c.as_u64()? as usize)), _ => None }).collect::<Option<_>>().ok_or_else(|| wrong(key))
    };
    let limbs = Limbs::read(&read(LIMBS)?, &read(BODY)?, &ports("inputs")?, &ports("outputs")?)?;
    let size = |k: usize| v.get(SIZES[k]).and_then(Value::as_u64).filter(|&n| n <= 1 << 16).map(|n| n as usize).ok_or_else(|| wrong(SIZES[k]));
    let s = Settings { width: size(0)?, summary: size(1)?, message: size(2)?, rounds: size(3)?, global: size(4)? == 1, ..Settings::default() };
    let part_of = plan.part_of_units(limbs.names.len())?;
    let device_of_part: Vec<String> = plan.parts.iter().map(|p| p.device.clone()).collect();
    let resource = super::run::resource_of(dir)?;
    let shape = shape_of(&limbs, decided(&limbs, &part_of, &device_of_part, &resource)?.place, &s);
    let mut net = Net { v: vec![0.0; shape.numbers()], input: Vec::new(), output: Vec::new(), shape };
    let shape = net.shape.clone();
    let mut scales: BTreeMap<usize, Vec<(f32, f32)>> = BTreeMap::new();
    for k in 0..plan.parts.len() {
        let own: Vec<usize> = (0..shape.parts()).filter(|&p| part_of[p] == k).collect();
        let size = |p: usize| (shape.numbers_of(p).len(), 2 * (shape.inputs[p] + shape.outputs[p]));
        let name = format!("parts/part-{k:04}.weights.bin");
        let all = read_floats(&dir.join(&name), own.iter().map(|&p| size(p).0 + size(p).1).sum())?;
        let said = crate::json::parse(&read(&format!("parts/part-{k:04}.json"))?).ok().and_then(|v| v.get("weights_sha256").and_then(Value::as_str).map(str::to_string));
        if said.as_deref() != Some(sha256_hex(&floats(all.iter().copied())).as_str()) {
            return Err(SplitError::plan_invalid("REQ-SN-1", name, "the weights are not those the part's description names (the SHA-256 differs)"));
        }
        let mut at = 0;
        for p in own {
            let (n, s) = size(p);
            net.v[shape.numbers_of(p)].copy_from_slice(&all[at..at + n]);
            scales.insert(p, all[at + n..at + n + s].chunks_exact(2).map(|c| (c[0], c[1])).collect());
            at += n + s;
        }
    }
    for (p, s) in scales {
        net.input.extend(&s[..shape.inputs[p]]);
        net.output.extend(&s[shape.inputs[p]..]);
    }
    if shape.has_global {
        let g = read_floats(&dir.join("global.weights.bin"), shape.numbers_of(shape.parts()).len())?;
        if v.get("global_weights_sha256").and_then(Value::as_str) != Some(sha256_hex(&floats(g.iter().copied())).as_str()) {
            return Err(SplitError::plan_invalid("REQ-SN-1", "global.weights.bin", "the weights are not those the conversion wrote (the SHA-256 differs)"));
        }
        net.v[shape.numbers_of(shape.parts())].copy_from_slice(&g);
    }
    Ok((limbs, net, plan, v))
}

/// The plan the files of an output directory lead to, with the division of `plan`. The measure is what the training found: the data are not in the directory.
pub(crate) fn expected(dir: &Path, plan: &PartitionPlan, matcher: crate::matching::Settings) -> SplitResult<PartitionPlan> {
    let (limbs, net, _, v) = load(dir)?;
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let given = crate::dcg::read_file(&dir.join("graph.dcg"))?;
    let rate_hz = given.units().iter().map(|u| u.rate_hz).max().unwrap_or(Rational::ONE);
    let whole = Shape { joined: limbs.joined.clone(), ..net.shape.clone() };
    let coupling = graph_of(&limbs, &whole, rate_hz)?;
    if coupling != given {
        return Err(SplitError::plan_invalid("REQ-SN-1", "graph.dcg", "it is not the graph of this body and these sizes"));
    }
    let metric = plan.guarantees.task_metric.clone().ok_or_else(|| SplitError::plan_invalid("REQ-SN-1", "guarantees.equivalence", "the measure of a converted model is missing"))?;
    let named: Vec<&String> = if limbs.outputs.len() > 1 { limbs.outputs.iter().map(|o| &o.0).collect() } else { Vec::new() };
    if metric.groups.iter().map(|g| &g.0).ne(named.iter().copied()) {
        return Err(SplitError::plan_invalid("REQ-SN-1", "guarantees.equivalence.groups", format!("the measure is given for every output of the model, in its order: {named:?}")));
    }
    let devices = super::expected::devices(dir, plan)?;
    let resource = devices.resource()?;
    let number = |p: usize| resource.devices.iter().position(|d| d.id == plan.parts[p].device).ok_or_else(|| SplitError::plan_invalid("REQ-MAP-1", "parts", "a part's device is not in device.yaml"));
    let device_of = plan.part_of_units(limbs.names.len())?.into_iter().map(number).collect::<SplitResult<Vec<_>>>()?;
    let original = v.get("original_sha256").and_then(Value::as_str).unwrap_or("").to_string();
    let made = finish(&limbs, (&read(LIMBS)?, &read(BODY)?), &net, coupling, &original, metric, &devices, &Settings { rate_hz, matcher, ..Settings::default() }, &device_of)?;
    super::expected::same_files(dir, &made.texts)?;
    Ok(made.plan)
}

/// A converted model whose parts of the body can go to other devices while it runs ([`crate::sn::limb_run`]).
pub(crate) struct Moving {
    pub limbs: Limbs,
    pub net: Net,
    pub rate_hz: Rational,
    texts: (String, String),
    coupling: CouplingGraph,
    original: String,
    metric: TaskMetric,
    matcher: crate::matching::Settings,
    /// The device of every part of the body.
    home: Vec<String>,
    /// The sensors and motors of a device that is lost can be used from the device that takes over: an assumption about the body.
    pub reachable: bool,
}

impl Moving {
    pub fn from_dir(dir: &Path, matcher: crate::matching::Settings, reachable: bool) -> SplitResult<Moving> {
        let (limbs, net, plan, v) = load(dir)?;
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
        let coupling = crate::dcg::read_file(&dir.join("graph.dcg"))?;
        let rate_hz = coupling.units().iter().map(|u| u.rate_hz).max().unwrap_or(Rational::ONE);
        let home = plan.part_of_units(limbs.names.len())?.into_iter().map(|p| plan.parts[p].device.clone()).collect();
        let metric = plan.guarantees.task_metric.ok_or_else(|| SplitError::plan_invalid("REQ-SN-1", "guarantees.equivalence", "the measure of a converted model is missing"))?;
        let original = v.get("original_sha256").and_then(Value::as_str).unwrap_or("").to_string();
        Ok(Moving { limbs, net, rate_hz, texts: (read(LIMBS)?, read(BODY)?), coupling, original, metric, matcher, home, reachable })
    }

    /// Between the numbers of the model in its order and part of the body by part.
    pub fn order(&self) -> (Vec<usize>, Vec<usize>) {
        let n = self.limbs.names.len();
        (Limbs::order(&self.limbs.of_input, n), Limbs::order(&self.limbs.of_output, n))
    }

    /// The plan for the devices as they are observed: every part of the body on its own device, or, if that is lost, on the one that then has the least work
    /// for its speed (of equals, the first in the map). `E_NO_FALLBACK` where that is not allowed or no device can take it.
    pub fn split(&self, devices: &DeviceMapInput) -> SplitResult<crate::plan::Partitioned> {
        let resource = devices.resource()?;
        let alive = |d: usize| resource.devices[d].observed.alive;
        let mut device_of: Vec<Option<usize>> = self.home.iter().map(|id| resource.devices.iter().position(|d| &d.id == id).filter(|&d| alive(d))).collect();
        let lost: Vec<usize> = (0..self.home.len()).filter(|&p| device_of[p].is_none()).collect();
        let mut coupling = self.coupling.clone();
        if let Some(&p) = lost.first() {
            if !self.reachable {
                return Err(SplitError::no_fallback(self.home[p].clone(), format!("the sensors and motors of {} are there; `sensors_from_other_devices: true` in the runtime file lets another device use them", self.limbs.names[p])));
            }
            // (a taken-over part asks for no sensor of its new device)
            let units = coupling.units().iter().map(|u| if lost.contains(&(u.id as usize)) { Unit { sensor: None, zone: None, ..u.clone() } } else { u.clone() }).collect();
            coupling = CouplingGraph::new(coupling.fields().to_vec(), units, coupling.couplings().to_vec())?;
        }
        let units = coupling.units().to_vec();
        for &p in &lost {
            let time = |d: usize| {
                let work: u64 = (0..units.len()).filter(|&q| q == p || device_of[q] == Some(d)).map(|q| units[q].compute).sum();
                Rational::from_int(work).checked_div(resource.devices[d].flops).unwrap_or(Rational::from_int(u64::MAX))
            };
            let holds = |d: usize| {
                let bytes: u128 = (0..units.len()).filter(|&q| q == p || device_of[q] == Some(d)).map(|q| u128::from(units[q].memory)).sum();
                bytes * u128::from(self.matcher.memory_share.1) <= u128::from(resource.devices[d].memory_bytes) * u128::from(self.matcher.memory_share.0)
            };
            let mut best: Option<(Rational, usize)> = None;
            for d in (0..resource.devices.len()).filter(|&d| alive(d) && resource.devices[d].parts != Some(false) && holds(d)) {
                let t = time(d);
                if best.as_ref().is_none_or(|b| t < b.0) {
                    best = Some((t, d));
                }
            }
            device_of[p] = Some(best.ok_or_else(|| SplitError::no_fallback(self.home[p].clone(), format!("no device that is left has the memory for {}", self.limbs.names[p])))?.1);
        }
        let division: Vec<usize> = device_of.into_iter().map(|d| d.expect("every part has a device now")).collect();
        let settings = Settings { rate_hz: self.rate_hz, matcher: self.matcher.clone(), ..Settings::default() };
        let mut part = finish(&self.limbs, (&self.texts.0, &self.texts.1), &self.net, coupling, &self.original, self.metric.clone(), devices, &settings, &division)?.part;
        if !lost.is_empty() {
            part.plan.decisions.push(crate::plan::Decision {
                interface: None,
                rule: "REQ-MAP-9".to_string(),
                source: vec!["device".to_string()],
                evidence: lost.iter().map(|&p| (self.limbs.names[p].clone(), format!("{} to {}", self.home[p], resource.devices[division[p]].id))).collect(),
                alternatives: Vec::new(),
                text: "assumed, as the runtime file says: the sensors and motors of a lost device can be used from the device that takes over its parts of the body".to_string(),
            });
        }
        Ok(part)
    }
}

/// The files of `dir` that [`load`] reads, for a record that can be replayed without the directory.
pub(crate) fn copy_model(dir: &Path, to: &Path) -> SplitResult<()> {
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("plan.json")).map_err(|e| SplitError::io(&dir.join("plan.json"), &e))?)?;
    let parts = (0..plan.parts.len()).flat_map(|k| [format!("parts/part-{k:04}.json"), format!("parts/part-{k:04}.weights.bin")]);
    let global = plan.global.iter().map(|_| "global.weights.bin".to_string());
    for name in ["plan.json", FILE, LIMBS, BODY, "resource.yaml", "device.yaml", "graph.dcg"].map(str::to_string).into_iter().chain(parts).chain(global) {
        let bytes = std::fs::read(dir.join(&name)).map_err(|e| SplitError::io(&dir.join(&name), &e))?;
        crate::error::write_file_atomic(to.join(&name), &bytes)?;
    }
    Ok(())
}

/// The network of a directory or of [`copy_model`].
pub(crate) fn net_of(dir: &Path) -> SplitResult<Net> {
    Ok(load(dir)?.1)
}

/// A converted model ready to be used again and again, divided over its devices or on one.
pub struct Ready {
    pub limbs: Limbs,
    pub plan: PartitionPlan,
    net: Net,
    part_of: Vec<usize>,
    /// Per device, and last for the global model: the network with not-a-number wherever the numbers are another's.
    own: Vec<Net>,
    order: (Vec<usize>, Vec<usize>),
}

impl Ready {
    pub fn from_dir(dir: &Path) -> SplitResult<Ready> {
        let (limbs, net, plan, _) = load(dir)?;
        let part_of = plan.part_of_units(limbs.names.len())?;
        let n = limbs.names.len();
        let own = (0..=plan.parts.len())
            .map(|k| {
                let mut mine = net.clone();
                (0..=n).filter(|&p| if p < n { part_of[p] != k } else { k != plan.parts.len() }).for_each(|p| mine.v[net.shape.numbers_of(p)].fill(f32::NAN));
                mine
            })
            .collect();
        let order = (Limbs::order(&limbs.of_input, n), Limbs::order(&limbs.of_output, n));
        Ok(Ready { limbs, plan, net, part_of, own, order })
    }

    /// One use on one device: `x` and the result are the model's numbers in its order. `alone`: no part gets anything from another or from the global model.
    pub fn single(&self, x: &[f32], alone: bool) -> Vec<f32> {
        let x: Vec<f32> = self.order.0.iter().map(|&e| x[e]).collect();
        self.unordered(&self.net.run(&x, alone))
    }

    fn unordered(&self, y: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; y.len()];
        self.order.1.iter().zip(y).for_each(|(&e, &v)| out[e] = v);
        out
    }

    /// One use with every part of the plan and the global model in a thread of its own, which has its own weights and inputs and gets the rest as messages. Also
    /// what was sent, in numbers, counted by who received it.
    pub fn split(&self, x: &[f32], alone: bool) -> SplitResult<(Vec<f32>, Sent)> {
        let s = &self.net.shape;
        let (parts, n) = (self.plan.parts.len(), s.parts());
        let cross: Vec<(usize, usize)> = if alone { Vec::new() } else { crossings(s, &self.part_of).into_iter().collect() };
        type Numbers = (usize, Vec<f32>);
        let stopped = || SplitError::plan_invalid("REQ-EXC-2", "interfaces", "a part stopped before the run ended");
        // a channel for every way: (from, to), the global model being number `parts`
        let mut ways: BTreeMap<(usize, usize), (Option<mpsc::Sender<Numbers>>, Option<mpsc::Receiver<Numbers>>)> = BTreeMap::new();
        let with_global = s.has_global && !alone;
        let global_ways = (0..parts).filter(|_| with_global).flat_map(|p| [(p, parts), (parts, p)]);
        for way in cross.iter().map(|&(q, to)| (self.part_of[q], to)).chain(global_ways) {
            ways.entry(way).or_insert_with(|| { let (a, b) = mpsc::channel(); (Some(a), Some(b)) });
        }
        let mut ends: Vec<(BTreeMap<usize, mpsc::Sender<Numbers>>, BTreeMap<usize, mpsc::Receiver<Numbers>>)> = (0..=parts).map(|_| Default::default()).collect();
        for ((from, to), (a, b)) in ways {
            ends[from].0.extend(a.map(|a| (to, a)));
            ends[to].1.extend(b.map(|b| (from, b)));
        }
        let ends_of: Vec<_> = ends.into_iter().collect();
        type Got = SplitResult<(Vec<(usize, Vec<f32>)>, Sent)>;
        let results: Vec<Got> = std::thread::scope(|scope| {
            let handles: Vec<_> = ends_of
                .into_iter()
                .enumerate()
                .filter(|(me, _)| *me < parts || with_global)
                .map(|(me, (out, inc))| {
                    let (net, cross) = (&self.own[me], &cross);
                    // (what this device's sensors give: its own inputs)
                    let mine: Vec<usize> = (0..n).filter(|&p| self.part_of[p] == me).collect();
                    let at = |p: usize| s.inputs[..p].iter().sum::<usize>();
                    let xs: Vec<Vec<f32>> = mine.iter().map(|&p| self.order.0[at(p)..at(p) + s.inputs[p]].iter().map(|&e| x[e]).collect()).collect();
                    scope.spawn(move || -> Got {
                        let mut sent = Sent::default();
                        let send = |to: usize, what: Numbers| out[&to].send(what).map_err(|_| stopped());
                        let receive = |from: usize| inc[&from].recv().map_err(|_| stopped());
                        if me == parts {
                            let mut all = vec![0.0f32; n * s.summary];
                            for p in 0..n {
                                let (q, v) = receive(self.part_of[p])?;
                                *sent.summaries.entry(self.part_of[p]).or_default() += v.len() as u64;
                                all[q * s.summary..(q + 1) * s.summary].copy_from_slice(&v);
                            }
                            let g = net.corrections(&all);
                            for p in 0..n {
                                send(self.part_of[p], (p, g[p * s.summary..(p + 1) * s.summary].to_vec()))?;
                            }
                            return Ok((Vec::new(), sent));
                        }
                        let mut h: Vec<Vec<f32>> = mine.iter().zip(&xs).map(|(&p, x)| net.encode(p, x)).collect();
                        let mut g: BTreeMap<usize, Vec<f32>> = mine.iter().map(|&p| (p, vec![0.0; s.summary])).collect();
                        if with_global {
                            for (&p, h) in mine.iter().zip(&h) {
                                send(parts, (p, net.summary(p, h)))?;
                            }
                            for _ in &mine {
                                let (p, v) = receive(parts)?;
                                *sent.corrections.entry(me).or_default() += v.len() as u64;
                                g.insert(p, v);
                            }
                        }
                        for r in 0..s.rounds {
                            let mut m: BTreeMap<usize, Vec<f32>> = mine.iter().zip(&h).map(|(&p, h)| (p, net.message(p, r, h))).collect();
                            for &(q, to) in cross.iter().filter(|(q, _)| self.part_of[*q] == me) {
                                send(to, (q, m[&q].clone()))?;
                            }
                            for &(q, _) in cross.iter().filter(|(_, to)| *to == me) {
                                let (from, v) = receive(self.part_of[q])?;
                                *sent.between.entry((self.part_of[q], me)).or_default() += v.len() as u64;
                                m.insert(from, v);
                            }
                            for (&p, h) in mine.iter().zip(&mut h) {
                                let mut sum = vec![0.0f32; s.message];
                                s.joined[p].iter().filter(|_| !alone).for_each(|q| limb_net::add(&mut sum, &m[q]));
                                net.update(p, r, h, &sum, &g[&p]);
                            }
                        }
                        Ok((mine.iter().zip(&h).map(|(&p, h)| (p, net.output(p, h))).collect(), sent))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(stopped()))).collect()
        });
        let (mut y, mut sent) = (vec![Vec::new(); n], Sent::default());
        for r in results {
            let (own, s) = r?;
            own.into_iter().for_each(|(p, v)| y[p] = v);
            sent.between.extend(s.between);
            sent.summaries.extend(s.summaries);
            sent.corrections.extend(s.corrections);
        }
        Ok((self.unordered(&y.concat()), sent))
    }
}

/// `dyne run out/` for this conversion. With `verify_single` every output is compared, bit for bit, with the same converted model on one device.
pub fn run_dir(dir: &Path, settings: &RunSettings) -> SplitResult<RunReport> {
    let ready = Ready::from_dir(dir)?;
    if ready.plan.mode == "realtime" {
        return Err(SplitError::mode_unsupported("realtime", "one use of a controller has no earlier values to go on with; `dyne run --serve` uses it again and again"));
    }
    if settings.steps.is_some_and(|s| s != 1) {
        return Err(SplitError::bad_input("--steps", "one use of the model is run"));
    }
    let ports = &ready.limbs.inputs;
    let sets: Vec<(String, Vec<f32>)> = match &settings.inputs {
        Some(folder) => crate::model_inputs::input_sets(folder, ports.len())?
            .into_iter()
            .map(|(name, tensors)| match tensors.iter().zip(ports).position(|(t, p)| t.data.len() != p.1) {
                Some(k) => Err(SplitError::bad_input("--inputs", format!("input {k} of {name:?} has {} numbers; the model reads {}", tensors[k].data.len(), ports[k].1))),
                None => Ok((name, tensors.iter().flat_map(|t| t.data.iter().map(|&v| v as f32)).collect())),
            })
            .collect::<SplitResult<_>>()?,
        None => {
            let mut rng = crate::sn::data::Rng(settings.input_seed);
            vec![(String::new(), (0..ready.limbs.of_input.len()).map(|_| rng.symmetric() as f32).collect())]
        }
    };
    let (mut values, mut sent, mut equal) = (Vec::new(), Sent::default(), true);
    for (name, x) in &sets {
        let (y, counted) = ready.split(x, false)?;
        sent = counted;
        if let Some(folder) = &settings.outputs {
            let mut at = 0;
            for (k, (_, n)) in ready.limbs.outputs.iter().enumerate() {
                let t = Tensor::new(Dtype::F32, vec![1, *n], y[at..at + n].iter().map(|&v| v.into()).collect())?;
                crate::error::write_file_atomic(folder.join(name).join(format!("output_{k}.pb")), &t.to_bytes())?;
                at += n;
            }
        }
        if settings.verify_single {
            equal &= ready.single(x, false).iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits());
        }
        values.extend(y.into_iter().map(f64::from));
    }
    let (plan, count) = (&ready.plan, sets.len() as u64);
    let mut text = format!("converted model ({}), {} parts of the body: {} small models, {} rounds, {count} uses\n", plan.kind, ready.limbs.names.len(), plan.parts.len(), plan.rounds);
    let mut measured = Vec::new();
    for (&(from, to), &numbers) in &sent.between {
        let id = plan.interfaces.iter().find(|i| (i.a, i.b) == (from.min(to), from.max(to))).map_or(usize::MAX, |i| i.id);
        measured.push((id, from, to, 4 * numbers, count));
        text += &format!("part {from} to part {to}: {} bytes per use\n", 4 * numbers);
    }
    if let Some(g) = &plan.global {
        let away = |m: &BTreeMap<usize, u64>| 4 * m.iter().filter(|(&p, _)| plan.parts[p].device != g.device).map(|(_, v)| v).sum::<u64>();
        text += &format!("global model on {}: {} bytes of summaries, {} bytes of corrections per use from and to other devices\n", g.device, away(&sent.summaries), away(&sent.corrections));
    }
    if settings.verify_single {
        text += &format!("equal to the same converted model on one device, bit for bit: {}\n", if equal { "yes" } else { "NO" });
    }
    let values_sha256 = sha256_hex(&values.iter().flat_map(|v: &f64| v.to_le_bytes()).collect::<Vec<u8>>());
    let of = |p: usize| [&sent.summaries, &sent.corrections].iter().map(|m| u128::from(m.get(&p).copied().unwrap_or(0))).sum::<u128>();
    let with_global: Vec<(usize, u128)> = (0..plan.parts.len()).map(|p| (p, 4 * u128::from(count) * of(p))).collect();
    let traffic = Some(super::run::counted_traffic(dir, plan, &measured, &with_global, count)?);
    Ok(RunReport { values, values_sha256, steps: count, measured, equal_to_single: settings.verify_single.then_some(equal), text, traffic, ..RunReport::default() })
}

/// `dyne run out/ --serve`: the form of `dyne sn-diagnose --run-with` ([`crate::sn::diagnose`]). First one line of JSON with the inputs and outputs, then for
/// every use that is read (all inputs, 64-bit little-endian numbers in the model's order) the outputs of the divided model in the same form,
/// until the input ends. `alone` (`--without-exchange`): every value between parts and every correction is zero, to see what they are good
/// for. `check`: every use is compared with one device, bit for bit, and a difference is an error.
pub fn serve(dir: &Path, alone: bool, check: bool, from: &mut dyn std::io::Read, to: &mut dyn std::io::Write) -> SplitResult<()> {
    if super::roles::form_of(dir).as_deref() != Some("limbs") {
        return Err(SplitError::bad_input("--serve", "it is for a conversion by parts of the body (--limbs-file)"));
    }
    let ready = Ready::from_dir(dir)?;
    answer(&ready.limbs, from, to, &mut |x| {
        let (y, _) = ready.split(x, alone)?;
        if check && ready.single(x, alone).iter().zip(&y).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err(SplitError::mode_unsupported("exact", "the split run does not agree with one device"));
        }
        Ok(y)
    })
}

/// The loop of [`serve`]: `with` gives the outputs for the inputs of one use, both in the model's order.
pub(crate) fn answer(limbs: &Limbs, from: &mut dyn std::io::Read, to: &mut dyn std::io::Write, with: &mut dyn FnMut(&[f32]) -> SplitResult<Vec<f32>>) -> SplitResult<()> {
    let failed = |e: std::io::Error| SplitError::io(Path::new("standard input or output"), &e);
    let ports = |list: &[Port]| J::Arr(list.iter().map(|(n, c)| J::Obj(vec![("name", J::Str(n.clone())), ("elements", J::Num(*c as u128)), ("whole", J::Bool(false))])).collect());
    let first = J::Obj(vec![("inputs", ports(&limbs.inputs)), ("outputs", ports(&limbs.outputs))]).text() + "\n";
    to.write_all(first.as_bytes()).and_then(|_| to.flush()).map_err(failed)?;
    let mut bytes = vec![0u8; 8 * limbs.of_input.len()];
    loop {
        let mut have = 0;
        while have < bytes.len() {
            match from.read(&mut bytes[have..]).map_err(failed)? {
                0 if have == 0 => return Ok(()),
                0 => return Err(SplitError::bad_input("standard input", format!("it ends inside an input of {} bytes", bytes.len()))),
                n => have += n,
            }
        }
        let x: Vec<f32> = bytes.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")) as f32).collect();
        to.write_all(&with(&x)?.into_iter().flat_map(|v| f64::from(v).to_le_bytes()).collect::<Vec<u8>>()).and_then(|_| to.flush()).map_err(failed)?;
    }
}

#[cfg(test)]
mod tests {
    use super::matches;

    #[test]
    fn names_are_matched_with_stars() {
        for (pattern, name, is) in [("a", "a", true), ("a", "ab", false), ("a*", "ab", true), ("*b", "ab", true), ("a*c*e", "abcde", true), ("a*c*e", "abde", false), ("*", "", true), ("ab*ba", "aba", false), ("*x*", "axb", true)] {
            assert_eq!(matches(pattern, name), is, "{pattern} {name}");
        }
    }
}
