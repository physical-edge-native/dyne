//! What the units of a model of operators are in the commands (issue #561): single points, or groups of points
//! along one axis of the model's inputs ([`crate::opcoupling::Grain`]).
//!
//! With one unit per point every reading of an element is an edge, which a model of ordinary size does not
//! survive: a small image network reads some hundred million elements. `dyne partition --grain` says what a unit
//! is:
//!
//! | value | units |
//! |---|---|
//! | `element` | one per point |
//! | `axis:K` | one per operator and position along axis `K` of the inputs (a row of an image, a token, a node) |
//! | `auto` (default) | `element` up to [`EDGE_LIMIT`] readings; above it groups along the axis [`axis_of`] names, or along another when no split fits with that one ([`candidates`]) |
//!
//! A model above the limit whose inputs show no such axis (a plain vector per sample) stays with one unit per
//! point: along another axis its layers would each become one unit that cannot be split.
//!
//! A part of the model that another runtime runs ([`crate::fallback`]) is one unit at every grain.
//!
//! The plan's units are then groups, so the output directory of `dyne partition` also holds [`UNITS_FILE`]: the
//! unit of every point, which `dyne run` reads. Any assignment of points to devices gives the same bits, so
//! this file decides where something is computed, never what the result is. The plan's notes hold its SHA-256,
//! which `dyne run` and `dyne verify` check.
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::string::{String, ToString};
use std::sync::{Arc, Mutex};
use std::vec;
use std::vec::Vec;

use crate::coupling::UnitId;
use crate::error::{SplitError, SplitResult};
use crate::opcoupling::{Grain, OpCoupling, Options};
use crate::opgraph::{Op, OpGraph};
use crate::oprun::NodeOperator;
use crate::rational::Rational;
use crate::run_list::RunList;
use crate::train::Optimizer;

/// The file of an output directory with the unit of every point, when units are groups of points.
pub const UNITS_FILE: &str = "model.units";

/// Up to this many readings `auto` keeps one unit per point: the limit above which the couplings of a dense
/// network are not listed one by one either.
pub const EDGE_LIMIT: u128 = crate::dense_stream::DEFAULT_EDGE_LIMIT as u128;

/// `--grain`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GrainSetting {
    #[default]
    Auto,
    Element,
    Along(usize),
}

impl GrainSetting {
    /// `auto`, `element` or `axis:K`; `E_BAD_INPUT` for anything else.
    pub fn parse(text: &str) -> SplitResult<GrainSetting> {
        match text {
            "auto" => Ok(GrainSetting::Auto),
            "element" => Ok(GrainSetting::Element),
            _ => text
                .strip_prefix("axis:")
                .and_then(|k| k.parse().ok())
                .map(GrainSetting::Along)
                .ok_or_else(|| SplitError::bad_input("--grain", format!("auto, element or axis:K with a whole number K, not {text:?}"))),
        }
    }
}

/// About how many elements the model's operators read in one inference (a product counts its two factors): per
/// operator with points of its own, the readings of its middle element times its elements. With one unit per
/// point the number of couplings is of this size.
pub fn readings(g: &OpGraph) -> u128 {
    let mut sum = 0u128;
    for (k, node) in g.nodes.iter().enumerate() {
        let len = g.values[node.out].len();
        if node.op.is_elementwise() || len == 0 || matches!(node.op, Op::Fallback { .. }) {
            continue;
        }
        let mut one = 0u128;
        NodeOperator { graph: g, node: k }.reads_in_order(len / 2, &mut |_, _| one += 1);
        sum += one * len as u128;
    }
    sum
}

/// The axis of the inputs along which a model is grouped by default: for a graph network (sums by a list of
/// edges) the first, its nodes; for a model of convolutions the longest axis after the channels of its largest
/// input (the first of equals: an image's rows); otherwise the second axis of a sequence: an input with three
/// or more axes, or whole numbers with two (token ids). `None` when no input is of such a form.
pub fn axis_of(g: &OpGraph) -> Option<usize> {
    if g.nodes.iter().any(|n| matches!(n.op, Op::ScatterAdd { .. })) {
        return Some(0);
    }
    if g.nodes.iter().any(|n| matches!(n.op, Op::Conv { .. })) {
        let image = g.inputs.iter().map(|&v| &g.values[v].dims).filter(|d| d.len() > 2).rev().max_by_key(|d| d.iter().product::<usize>())?;
        return (2..image.len()).rev().max_by_key(|&a| image[a]);
    }
    g.inputs.iter().any(|&v| g.values[v].dims.len() >= 3 || (g.values[v].int && g.values[v].dims.len() == 2)).then_some(1)
}

/// What a unit may be for `setting`, in the order in which a split tries them: one answer for `element` and
/// `axis:K`. For `auto` one unit per point up to [`EDGE_LIMIT`] readings; above it the axis of [`axis_of`], then
/// the other axes of the input with the most axes that are longer than 1, from the second (an image's channels)
/// on, and last the first (the samples), of whatever length: with one sample every operator is one unit, a split
/// by layers, which divides the weights where every token or row needs all of them. A split by rows needs the whole kernels on every device, one by channels
/// divides them, so where one does not fit another may. `E_BAD_INPUT` for an axis no input has.
pub fn candidates(g: &OpGraph, setting: GrainSetting) -> SplitResult<Vec<Grain>> {
    match setting {
        GrainSetting::Element => Ok(vec![Grain::Element]),
        GrainSetting::Along(axis) => {
            if g.inputs.iter().all(|&v| g.values[v].dims.len() <= axis) {
                return Err(SplitError::bad_input("--grain", format!("no input of the model has an axis {axis} (axes are counted from 0)")));
            }
            Ok(vec![Grain::Along { axis }])
        }
        GrainSetting::Auto => {
            let Some(first) = (if readings(g) > EDGE_LIMIT { axis_of(g) } else { None }) else {
                return Ok(vec![Grain::Element]);
            };
            let dims = g.inputs.iter().map(|&v| &g.values[v].dims).rev().max_by_key(|d| d.len()).cloned().unwrap_or_default();
            let others = (1..dims.len()).filter(|&a| dims[a] > 1).chain([0]).filter(|&a| a != first);
            Ok(std::iter::once(first).chain(others).map(|axis| Grain::Along { axis }).collect())
        }
    }
}

/// Above this many readings making the units along one axis takes minutes. Up to it every candidate is tried, and an
/// error lists them; above it a split that [`weights_fit`] rules out is refused first.
pub const SLOW_READINGS: u128 = 10_000_000_000;

/// The bytes of the stored tensors that are read whole, whatever the units are: the weights of matrix products and the
/// tables looked up in the run, each once. Every split holds each of them somewhere, so this is less than any split
/// needs in all. Found without making a coupling graph.
pub fn weights_every_split_holds(g: &OpGraph) -> u64 {
    let mut whole = std::collections::BTreeSet::new();
    for node in &g.nodes {
        match &node.op {
            Op::MatMul { a, b, rows, inner, cols, ba, bb, .. } if rows * inner * cols > 0 => {
                for (v, matrix, batches) in [(*a, rows * inner, ba), (*b, inner * cols, bb)] {
                    let used: std::collections::BTreeSet<u32> = batches.iter().copied().collect();
                    if used.len() * matrix == g.values[v].len() {
                        whole.extend(g.whole_stored(v));
                    }
                }
            }
            Op::Lookup { table, .. } if !g.values[node.out].is_empty() => whole.extend(g.whole_stored(*table)),
            _ => {}
        }
    }
    whole.into_iter().map(|v| g.values[v].len() as u64 * g.format.bytes()).sum()
}

/// `E_INFEASIBLE_MEMORY` if [`weights_every_split_holds`] is more than `available`, the memory the `devices` devices
/// may use together: no split exists for any units, and none needs to be tried.
pub fn weights_fit(g: &OpGraph, available: u64, devices: usize) -> SplitResult<()> {
    let need = weights_every_split_holds(g);
    if need <= available {
        return Ok(());
    }
    let mut e = SplitError::infeasible_memory(need, available);
    e.message = format!("{need} bytes are needed by the model's weights alone and {available} are available on the {devices} devices together");
    if let crate::error::Json::Object(o) = &mut e.details {
        o.insert("proved".into(), crate::error::Json::Bool(true));
        o.insert("all_devices_together".into(), crate::error::Json::Bool(true));
    }
    Err(e)
}

/// The name of a grain as `--grain` takes it.
pub fn name(grain: Grain) -> String {
    match grain {
        Grain::Element => "element".to_string(),
        Grain::Along { axis } => format!("axis:{axis}"),
    }
}

/// The error of a split that fits at no grain: the first grain's, with every grain that was tried and its error.
pub fn none_fits(tried: Vec<(Grain, SplitError)>) -> SplitError {
    let list: Vec<crate::error::Json> = tried
        .iter()
        .map(|(g, e)| crate::error::Json::object([("grain", crate::error::Json::from(name(*g))), ("code", crate::error::Json::from(e.code.as_str())), ("message", crate::error::Json::from(e.message.clone()))]))
        .collect();
    let also: Vec<String> = tried.iter().skip(1).map(|(g, e)| format!("{} ({})", name(*g), e.code.as_str())).collect();
    let (grain, mut e) = tried.into_iter().next().expect("a grain was tried");
    if !also.is_empty() {
        e.message += &format!("; units along {}, and no split with {} either", name(grain), also.join(", "));
        if let crate::error::Json::Object(o) = &mut e.details {
            o.insert("tried".into(), crate::error::Json::Array(list));
        }
    }
    e
}

/// What the plan records about its units.
pub fn note(g: &OpGraph, grain: Grain, c: &OpCoupling) -> String {
    let blocks = g.fallback.len();
    let mut text = match grain {
        Grain::Element => format!("ONNX model read as a graph of operators: one unit per point, {} points", g.points()),
        Grain::Along { axis } => format!(
            "ONNX model read as a graph of operators: one unit per operator and position along axis {axis} of the inputs, {} units for {} points (about {} readings)",
            c.graph.len(),
            g.points(),
            readings(g)
        ),
    };
    if blocks > 0 {
        text += &format!("; {blocks} part(s) run by another runtime are one unit each");
    }
    if matches!(grain, Grain::Along { .. }) && !c.shared.is_empty() {
        let bytes: u64 = c.shared.iter().map(|s| s.bytes).sum();
        text += &format!("; {} stored tensors that several units read ({bytes} bytes in all) are in the graph as shared weights, of which a part keeps one copy", c.shared.len());
    }
    if blocks > 0 || grain != Grain::Element {
        text += &format!("; sha256 of {UNITS_FILE} {}", crate::sha256::sha256_hex(units_text(&c.unit_of_point).as_bytes()));
    }
    if let Some(first) = g.other_format.first() {
        text += &format!("; {} node(s) asking for the other floating-point format are computed in the model's ({} bytes a number), the first: {first}", g.other_format.len(), g.format.bytes());
    }
    text
}

/// What a split for training is counted for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Training {
    pub optimizer: Optimizer,
    /// `--recompute`: in how many segments values are computed again ([`crate::optrain::schedule`]); 0 for none.
    pub recompute: usize,
    /// `--train-guarantee`: whether single gradient terms are sent, or sums of them.
    pub guarantee: crate::train::TrainGuarantee,
}

/// The coupling graphs already made of one model, by grain and by the training step (`None`: inference):
/// making one of a large model takes seconds, and a command needs it more than once.
#[derive(Clone, Default)]
pub struct Made(Arc<Mutex<Vec<((Grain, Option<Training>), Arc<OpCoupling>)>>>);

impl std::fmt::Debug for Made {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Made")
    }
}

impl Made {
    /// Whether `c` is the graph made here for `grain` and `training`.
    pub(crate) fn has(&self, grain: Grain, training: Option<Training>, c: &Arc<OpCoupling>) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(k, made)| *k == (grain, training) && Arc::ptr_eq(made, c))
    }

    /// The coupling graph of `g` for one inference, or for one training step.
    pub fn coupling(&self, g: &OpGraph, grain: Grain, training: Option<Training>) -> SplitResult<Arc<OpCoupling>> {
        let mut made = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, c)) = made.iter().find(|(o, _)| *o == (grain, training)) {
            return Ok(c.clone());
        }
        let options = Options { grain, recompute: training.map_or(0, |t| t.recompute), guarantee: training.map_or(crate::train::TrainGuarantee::BitExact, |t| t.guarantee), ..Options::new(Rational::ONE) };
        let c = Arc::new(match training {
            None => crate::opcoupling::coupling_graph(g, &options)?,
            Some(t) => crate::optrain::training_coupling(g, &options, t.optimizer)?,
        });
        made.push(((grain, training), c.clone()));
        Ok(c)
    }
}

/// The text of [`UNITS_FILE`]: the units of the points in order, equal neighbours as one line `UNIT COUNT`.
pub fn units_text(unit_of_point: &RunList<UnitId>) -> String {
    unit_of_point.runs().map(|(unit, n)| format!("{unit} {n}\n")).collect()
}

/// The number of units: one more than the largest.
pub(crate) fn units_in(unit_of_point: &RunList<UnitId>) -> usize {
    unit_of_point.runs().map(|r| *r.0 as usize + 1).max().unwrap_or(0)
}

/// The fallback block whose output a range of points is, if it is one.
fn range_block(g: &OpGraph, range: &crate::opgraph::PointRange) -> Option<usize> {
    match range.node.map(|k| &g.nodes[k].op) {
        Some(Op::Fallback { block, .. }) => Some(*block),
        _ => None,
    }
}

/// Reads [`units_text`] back for the model `g`, and checks it: one unit for every point, every unit from 0 to the
/// largest has a point, and a unit's points are all of one operator, one input, or one part another runtime runs.
pub fn units_from_text(text: &str, g: &OpGraph) -> SplitResult<RunList<UnitId>> {
    let bad = |why: String| SplitError::bad_input(UNITS_FILE, why);
    let points = g.points();
    let mut out: RunList<UnitId> = RunList::new();
    for (k, line) in text.lines().enumerate() {
        let run = line.split_once(' ').and_then(|(u, n)| Some((u.parse::<UnitId>().ok()?, n.parse::<usize>().ok()?)));
        let (unit, n) = run.ok_or_else(|| bad(format!("line {}: UNIT COUNT, not {line:?}", k + 1)))?;
        if n > points - out.len() {
            return Err(bad(format!("line {}: more points than the model's {points}", k + 1)));
        }
        out.push(unit, n);
    }
    if out.len() != points {
        return Err(bad(format!("{} points, and the model has {points}", out.len())));
    }
    let units = units_in(&out);
    if units > points {
        return Err(bad(format!("unit {} is numbered beyond the {points} points", units - 1)));
    }
    let mut range_of_unit = vec![usize::MAX; units];
    let ranges = g.point_ranges();
    for (r, range) in ranges.iter().enumerate() {
        for (&u, _) in out.runs_in(range.first..range.first + range.len) {
            let slot = &mut range_of_unit[u as usize];
            // all outputs of a part another runtime runs are one unit
            let block = |r: usize| range_block(g, &ranges[r]);
            if *slot != usize::MAX && *slot != r && (block(r).is_none() || block(r) != block(*slot)) {
                return Err(bad(format!("unit {u} has points of two operators")));
            }
            *slot = r;
        }
    }
    if let Some(u) = range_of_unit.iter().position(|&r| r == usize::MAX) {
        return Err(bad(format!("unit {} has no point", u.to_string())));
    }
    Ok(out)
}
