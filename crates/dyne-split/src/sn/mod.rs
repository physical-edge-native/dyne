//! Conversion of a model into small models that talk only to their neighbours, plus one global model
//! (issue #561).
//!
//! [`convert`] takes an original model, the places of its inputs and outputs, a device map and settings, and
//! gives a model of another structure with a partition plan for it:
//!
//! 1. **Places** ([`Places`]): every input and output element has a place; the place graph connects places by the
//!    declared couplings, by the nearest places or by a radius ([`Neighbors`]).
//! 2. **Split**: the ordinary partitioner ([`crate::plan::partition_graph`]) matches the place graph against the
//!    device map. One part is one small model on one device.
//! 3. **Neighbours** ([`neighbors::decide`]): two small models are neighbours when places of theirs are connected
//!    and their devices are the same or talk directly. Decided again when the revision of `resource.yaml` goes up
//!    ([`Converted::redecide`]), never per step; the weights are not touched.
//! 4. **The form** ([`Model`]): one shared function over each neighbour, summed in order of the neighbours'
//!    numbers, then an output function; a summary per part; a global model that reads the summaries only and
//!    returns one correction per part.
//! 5. **Weights**: cut out of the Jacobian when the original is linear and local ([`direct`]); otherwise trained
//!    with a fixed optimiser, seed and batch order and ordered sums, so two runs give the same bytes.
//! 6. **The measure** ([`data`]) on data set aside, recorded in the plan's `guarantees.equivalence` as
//!    `task_metric` with the measure's name, the value, the threshold, the data's SHA-256, the seed and the number
//!    of training steps.
//! 7. **The structural check** ([`check`]) by following dependencies, and the plan's `kind`.
//!
//! **What a result is called.** The plan records `kind` and, under `structure_native`, whether each of four
//! conditions holds ([`Conditions`]): every node is on exactly one real device and edges between devices are real
//! links; the split was made by matching the structure against the device map; small models talk to neighbours
//! only and to the global model through summaries and corrections only; there is one global model. A result that
//! does not meet all four is never given the kind `structure_native`; it is `distributed`.
//!
//! This module makes no statement about how such a model compares with running the original on one machine; the
//! measure it records says how close the converted model's outputs are to the original's on the data set aside.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::prelude::v1::*;
use std::{format, vec};

pub mod attention;
pub mod boards;
pub mod check;
pub mod command;
pub mod data;
pub mod diagnose;
pub mod direct;
pub mod expected;
pub mod feed;
pub mod inherit;
pub mod kept;
pub mod late;
pub mod limb_late;
pub mod limb_net;
pub mod limb_run;
pub mod limbs;
pub mod live;
pub mod mailbox;
pub mod realtime;
pub mod model;
pub mod neighbors;
pub mod places;
pub mod replace;
pub mod roles;
pub mod strip;
pub mod rows;
pub mod run;
pub mod stability;
pub mod tokens;
pub mod train;

pub use check::Structure;
pub use data::{Data, Distribution};
pub use direct::LinearModel;
pub use model::{AirModel, AirWeights, GlobalModel, LinearWeights, Local, Model, NetWeights, Run, Summary, Term, Weights};
pub use neighbors::{Decided, Neighbors, PartPair};
pub use places::{PlaceGraph, Places};

use crate::coupling::{Coupling, CouplingGraph, Field, Kind, Reach, Timescale, Unit};
use crate::dense::Network;
use crate::device_map::DeviceMapInput;
use crate::error::{Json, SplitError, SplitResult, Warning, WarningCode};
use crate::num::Format;
use crate::plan::{PartitionPlan, PlanGlobal, PlanNetwork, PlanOptions, Provenance, J};
use crate::rational::Rational;
use crate::resource::Resource;
use crate::sha256::sha256_hex;

/// The model to convert: a function from the values at all places to the values at all places. Every place
/// reads the same number of values and gives the same number of values: input element `p * values_in + c` is
/// value `c` of place `p`, and likewise for outputs.
#[derive(Clone, Debug, PartialEq)]
pub enum Original {
    /// `y = A x + b`.
    Linear(LinearModel),
    /// One step of airflow.
    Air(AirModel),
    /// A dense network.
    Network(Network),
    /// A model that is not evaluated here: it is known through recorded pairs of inputs and outputs (made by
    /// running it elsewhere, for example by the script that exported it). The data of the conversion must then
    /// be given with the outputs ([`Data::Given`] with answers); the converted model is trained on them and
    /// measured against them.
    Recorded { format: Format, inputs: usize, outputs: usize },
}

impl Original {
    /// The numbers of input and output elements. `E_BAD_INPUT` for a model that is not well formed.
    pub fn elements(&self) -> SplitResult<(usize, usize)> {
        match self {
            Original::Linear(m) => {
                if m.constant.len() != m.rows.len() || m.rows.is_empty() || m.inputs == 0 || m.rows.iter().flatten().any(|&(j, _)| j >= m.inputs) {
                    return Err(SplitError::bad_input("model", "a linear model needs one row and one constant per output, and entries that name inputs"));
                }
                Ok((m.inputs, m.rows.len()))
            }
            Original::Air(m) => {
                let (n, q) = (m.from.len(), m.values());
                if ![9, 19].contains(&q) || m.from.iter().any(|f| f.len() != q || f.iter().flatten().any(|&j| j >= n)) {
                    return Err(SplitError::bad_input("model", "a step of airflow has 9 or 19 populations per place, each from a place that there is"));
                }
                Ok((n * q, n * q))
            }
            Original::Network(net) => {
                let w = net.widths();
                match (w.first(), w.last()) {
                    (Some(&a), Some(&b)) if a > 0 && b > 0 => Ok((a, b)),
                    _ => Err(SplitError::bad_input("model", "the model has no input or no output")),
                }
            }
            Original::Recorded { inputs, outputs, .. } if *inputs > 0 && *outputs > 0 => Ok((*inputs, *outputs)),
            Original::Recorded { .. } => Err(SplitError::bad_input("model", "the model has no input or no output")),
        }
    }

    /// The values per place, `(inputs, outputs)`, of the model over `places` places. `E_BAD_INPUT` when its
    /// inputs or its outputs do not divide evenly over the places.
    pub fn values_per_place(&self, places: usize) -> SplitResult<(usize, usize)> {
        let (inputs, outputs) = self.elements()?;
        if places == 0 || inputs % places != 0 || outputs % places != 0 {
            return Err(SplitError::bad_input("places", format!("{places} places for a model of {inputs} inputs and {outputs} outputs: every place needs the same number of values")));
        }
        Ok((inputs / places, outputs / places))
    }

    /// The number format the model computes in.
    pub fn format(&self) -> Format {
        match self {
            Original::Linear(m) => m.format,
            Original::Air(m) => m.format,
            Original::Network(net) => net.arithmetic.format,
            Original::Recorded { format, .. } => *format,
        }
    }

    /// The model as a linear model, if it is one.
    pub fn linear(&self) -> Option<LinearModel> {
        match self {
            Original::Linear(m) => Some(m.clone()),
            Original::Network(net) => LinearModel::of_network(net),
            Original::Air(_) | Original::Recorded { .. } => None,
        }
    }

    /// The model's outputs for one input.
    pub fn eval(&self, x: &[f64]) -> SplitResult<Vec<f64>> {
        match self {
            Original::Linear(m) => {
                if x.len() != m.inputs {
                    return Err(SplitError::bad_input("input", format!("{} values for {} inputs", x.len(), m.inputs)));
                }
                Ok(m.eval(x))
            }
            Original::Air(m) => {
                if x.len() != m.from.len() * m.values() {
                    return Err(SplitError::bad_input("input", format!("{} values for {} inputs", x.len(), m.from.len() * m.values())));
                }
                Ok(m.eval(x))
            }
            Original::Network(net) => Ok(crate::dense::infer(net, core::slice::from_ref(&x.to_vec()))?.remove(0)),
            Original::Recorded { .. } => Err(SplitError::mode_unsupported("structure-native", "a recorded model is not evaluated here; its outputs come with the data")),
        }
    }
}

/// Which place every element of the model's input and output belongs to, in the model's own order, for a model
/// whose elements are not laid out place by place (an image is stored colour by colour, not patch by patch) or
/// that has elements without a place (`None`: the words of an instruction, one answer for the whole domain).
/// Inputs without a place go to the global model and to nothing else; outputs without a place come from it.
/// Every place must hold the same number of input elements and the same number of output elements; within a
/// place they keep the order they have in the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Elements {
    pub inputs: Vec<Option<usize>>,
    pub outputs: Vec<Option<usize>>,
}

impl Elements {
    /// The same count of numbers at every one of `n` places, place by place; `None` if they do not divide evenly.
    pub fn even(n: usize, inputs: usize, outputs: usize) -> Option<Elements> {
        let of = |numbers: usize| (n > 0 && numbers % n == 0).then(|| (0..numbers).map(|e| Some(e / (numbers / n))).collect());
        Some(Elements { inputs: of(inputs)?, outputs: of(outputs)? })
    }

    /// The places of an image stored as `channels × height × width` (rows of pixels, colour by colour), cut into
    /// square patches of `patch` pixels: the patch of a pixel, patches numbered row by row. `E_BAD_INPUT` if the
    /// patches do not tile the image.
    pub fn image(channels: usize, height: usize, width: usize, patch: usize) -> SplitResult<Vec<Option<usize>>> {
        if patch == 0 || height % patch != 0 || width % patch != 0 || channels == 0 {
            return Err(SplitError::bad_input("elements", format!("patches of {patch} pixels do not tile an image of {height} by {width}")));
        }
        let across = width / patch;
        let mut out = Vec::with_capacity(channels * height * width);
        for _ in 0..channels {
            for y in 0..height {
                for x in 0..width {
                    out.push(Some((y / patch) * across + x / patch));
                }
            }
        }
        Ok(out)
    }

    /// Reads a declaration of the elements' places: one run of elements per line, in the order the model has them
    /// (the elements of its first input, row-major, then of the next; the outputs likewise),
    ///
    /// ```text
    /// input image <channels> <height> <width> <patch> [<first>]
    ///                                                   # an image, colour by colour; patches row by row, the first
    ///                                                   # of them place <first> (0 if not given)
    /// input places <first> <count> <values>             # <count> places from <first> on, <values> elements each
    /// input none <count>                                # elements without a place
    /// output ...                                        # the same three forms
    /// ```
    ///
    /// Empty lines and what follows a `#` are skipped. `E_BAD_INPUT` names the line that is wrong. That the
    /// elements fit the model and the places is checked by [`convert`].
    pub fn from_text(text: &str) -> SplitResult<Elements> {
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        for (k, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let wrong = |reason: String| SplitError::bad_input(format!("elements: line {}", k + 1), reason);
            let words: Vec<&str> = line.split_whitespace().collect();
            let side = match words[0] {
                "input" => &mut inputs,
                "output" => &mut outputs,
                other => return Err(wrong(format!("a line starts with input or output, not {other:?}"))),
            };
            let numbers: Option<Vec<usize>> = words.iter().skip(2).map(|w| w.parse().ok()).collect();
            let numbers = numbers.ok_or_else(|| wrong("the counts are whole numbers".to_string()))?;
            // a declaration longer than any model that fits in memory is a mistake in a number
            let size = |factors: &[usize]| factors.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).filter(|&n| n > 0 && n <= 1 << 32).ok_or_else(|| wrong("the counts are above 0 and their product at most 2^32".to_string()));
            match (words.get(1).copied(), numbers.as_slice()) {
                (Some("image"), &[channels, height, width, patch]) => {
                    size(&[channels, height, width])?;
                    side.extend(Elements::image(channels, height, width, patch).map_err(|e| wrong(e.message.clone()))?);
                }
                (Some("image"), &[channels, height, width, patch, first]) => {
                    size(&[channels, height, width])?;
                    first.checked_add(height * width).ok_or_else(|| wrong("the counts are too large".to_string()))?;
                    side.extend(Elements::image(channels, height, width, patch).map_err(|e| wrong(e.message.clone()))?.into_iter().map(|p| p.map(|p| p + first)));
                }
                (Some("places"), &[first, count, values]) => {
                    size(&[count, values])?;
                    let end = first.checked_add(count).ok_or_else(|| wrong("the counts are too large".to_string()))?;
                    side.extend((first..end).flat_map(|p| core::iter::repeat_n(Some(p), values)));
                }
                (Some("none"), &[count]) => {
                    size(&[count])?;
                    side.extend(core::iter::repeat_n(None, count));
                }
                _ => return Err(wrong("a line is `input|output image <channels> <height> <width> <patch> [<first>]`, `... places <first> <count> <values>` or `... none <count>`".to_string())),
            }
        }
        Ok(Elements { inputs, outputs })
    }
}

/// How the model's elements are laid out for the converted model: the values of the places, place by place,
/// then the elements without a place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arrangement {
    /// `inputs[k]`: the model's input element at position `k` of the converted model's input; likewise outputs.
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    /// The values a place reads and gives, and the numbers of inputs and outputs without a place.
    pub values_in: usize,
    pub values_out: usize,
    pub free_in: usize,
    pub free_out: usize,
    /// The numbers of input and output elements of the model.
    pub elements_in: usize,
    pub elements_out: usize,
}

/// In [`Arrangement::inputs`] and [`Arrangement::outputs`]: a value the place does not have
/// ([`Settings::uneven_places`]). It is zero as an input; as an output it is not compared with anything.
pub const ABSENT: usize = usize::MAX;
/// In [`Arrangement::inputs`]: a value that is always one, the mark of the place's kind.
pub const MARK: usize = usize::MAX - 1;

impl Arrangement {
    /// The elements of every place in the model's order, and the elements without one.
    fn side(place_of: &[Option<usize>], places: usize, what: &str) -> SplitResult<(Vec<Vec<usize>>, Vec<usize>)> {
        let mut by_place: Vec<Vec<usize>> = vec![Vec::new(); places];
        let mut free = Vec::new();
        for (k, p) in place_of.iter().enumerate() {
            match p {
                Some(p) if *p < places => by_place[*p].push(k),
                Some(p) => return Err(SplitError::bad_input(format!("elements.{what}[{k}]"), format!("place {p}, and there are {places} places"))),
                None => free.push(k),
            }
        }
        Ok((by_place, free))
    }

    /// The arrangement of a model of `inputs` and `outputs` elements over `places` places: by `elements` if
    /// given, else place by place as the elements stand. With `uneven` the places may hold different numbers of
    /// elements: a place with fewer than the most is filled up ([`ABSENT`]), and when there is more than one kind
    /// of place (a kind is a pair of numbers of inputs and outputs) every place reads one more value per kind, one
    /// for its own ([`MARK`]) and zero for the others, so that the functions all places share can tell them apart.
    pub fn new(elements: Option<&Elements>, places: usize, inputs: usize, outputs: usize, uneven: bool) -> SplitResult<Arrangement> {
        match elements {
            None => {
                if places == 0 || inputs % places != 0 || outputs % places != 0 {
                    return Err(SplitError::bad_input("places", format!("{places} places for a model of {inputs} inputs and {outputs} outputs: every place needs the same number of values")));
                }
                Ok(Arrangement { inputs: (0..inputs).collect(), outputs: (0..outputs).collect(), values_in: inputs / places, values_out: outputs / places, free_in: 0, free_out: 0, elements_in: inputs, elements_out: outputs })
            }
            Some(e) => {
                if e.inputs.len() != inputs || e.outputs.len() != outputs {
                    return Err(SplitError::bad_input("elements", format!("{} input and {} output elements declared for a model of {inputs} inputs and {outputs} outputs", e.inputs.len(), e.outputs.len())));
                }
                if places == 0 {
                    return Err(SplitError::bad_input("places", "a model needs at least one place"));
                }
                let (mut i, free_in) = Arrangement::side(&e.inputs, places, "inputs")?;
                let (mut o, free_out) = Arrangement::side(&e.outputs, places, "outputs")?;
                let most = |l: &[Vec<usize>]| l.iter().map(Vec::len).max().unwrap_or(0);
                let (mut values_in, values_out) = (most(&i), most(&o));
                for (what, list, per) in [("inputs", &i, values_in), ("outputs", &o, values_out)] {
                    if per == 0 || (!uneven && list.iter().any(|l| l.len() != per)) {
                        return Err(SplitError::bad_input(format!("elements.{what}"), "every place needs the same number of elements, at least one"));
                    }
                }
                let mut kinds: Vec<(usize, usize)> = i.iter().zip(&o).map(|(i, o)| (i.len(), o.len())).collect();
                let kind_of = kinds.clone();
                kinds.sort_unstable();
                kinds.dedup();
                for (list, per) in [(&mut i, values_in), (&mut o, values_out)] {
                    list.iter_mut().for_each(|l| l.resize(per, ABSENT));
                }
                if kinds.len() > 1 {
                    for (l, own) in i.iter_mut().zip(&kind_of) {
                        l.extend(kinds.iter().map(|k| if k == own { MARK } else { ABSENT }));
                    }
                    values_in += kinds.len();
                }
                let (free_i, free_o) = (free_in.len(), free_out.len());
                let flat = |l: Vec<Vec<usize>>, free: Vec<usize>| l.into_iter().flatten().chain(free).collect();
                Ok(Arrangement { inputs: flat(i, free_in), outputs: flat(o, free_out), values_in, values_out, free_in: free_i, free_out: free_o, elements_in: inputs, elements_out: outputs })
            }
        }
    }

    /// Whether the model's own order is already the converted model's and nothing is without a place.
    pub fn is_plain(&self) -> bool {
        self.free_in == 0 && self.free_out == 0 && self.inputs.iter().enumerate().all(|(k, &e)| k == e) && self.outputs.iter().enumerate().all(|(k, &e)| k == e)
    }

    /// Whether every value of every place is an element of the model.
    pub fn is_even(&self) -> bool {
        self.inputs.len() == self.elements_in && self.outputs.len() == self.elements_out
    }

    /// A model input laid out for the converted model.
    pub fn input(&self, x: &[f64]) -> Vec<f64> {
        let value = |e: usize| match e {
            ABSENT => 0.0,
            MARK => 1.0,
            e => x[e],
        };
        self.inputs.iter().map(|&e| value(e)).collect()
    }

    /// A model output laid out for the converted model; what a place does not have is not a number.
    pub fn output(&self, y: &[f64]) -> Vec<f64> {
        self.outputs.iter().map(|&e| if e == ABSENT { f64::NAN } else { y[e] }).collect()
    }

    /// The converted model's output put back in the model's own order.
    pub fn output_back(&self, arranged: &[f64]) -> Vec<f64> {
        Arrangement::back(&self.outputs, self.elements_out, arranged)
    }

    fn input_back(&self, arranged: &[f64]) -> Vec<f64> {
        Arrangement::back(&self.inputs, self.elements_in, arranged)
    }

    fn back(order: &[usize], elements: usize, arranged: &[f64]) -> Vec<f64> {
        let mut v = vec![0.0; elements];
        for (&e, &a) in order.iter().zip(arranged).filter(|(&e, _)| e < MARK) {
            v[e] = a;
        }
        v
    }
}

/// The phenomenon a predicting model is for: something that travels at speed `c`, with the model's step `dt` and
/// the places `spacing` apart. Used only for the check of how far the model reads; no solver's stability
/// condition is applied to this description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// For example `wave`.
    pub kind: String,
    pub c: Rational,
    pub dt: Rational,
    pub spacing: Rational,
}

impl Target {
    /// How many places the phenomenon travels in one step: `ceil(c × dt ÷ spacing)`. `E_BAD_INPUT` for a
    /// spacing of zero or numbers too large.
    pub fn required_reach(&self) -> SplitResult<u64> {
        let bad = || SplitError::bad_input("target", "c × dt ÷ spacing must be a number: the spacing is positive and the values fit 128 bits");
        let r = self.c.checked_mul(self.dt).and_then(|v| v.checked_div(self.spacing)).ok_or_else(bad)?;
        u64::try_from(r.num().div_ceil(r.den())).map_err(|_| bad())
    }
}

/// Whether a global model is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GlobalSetting {
    /// One global model, always (the default).
    #[default]
    Required,
    /// No global model. The result is then not a structure-native model: its kind is `distributed`.
    Forbid,
}

/// The settings of [`convert`].
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The rule that connects places (`coupling` by default).
    pub neighbors: Neighbors,
    /// A place reads the places at most `halo` steps away (1 by default).
    pub halo: u32,
    /// How many times the small models exchange and compute (1 by default).
    pub rounds: u32,
    /// The width of the hidden layers of a trained small model (32 by default; tanh).
    pub hidden: usize,
    /// The limit of the summary's dimension (8 by default).
    pub summary_dim: usize,
    pub global: GlobalSetting,
    /// Whether the conversion without training may be used when the original is linear and local (`true` by
    /// default).
    pub direct_conversion: bool,
    /// `Some(true)`: every place uses the same weights; `Some(false)`: every place has its own; `None` (the
    /// default): shared where the stencil and its coefficients are the same at every place, and always shared
    /// for trained weights.
    pub share_weights: Option<bool>,
    pub data: Data,
    /// The measure must reach this (99/100 by default). `None`: no threshold; the conversion runs to the end
    /// (training does all of `max_steps`), and the value is recorded and reported without passing or failing.
    pub metric_threshold: Option<Rational>,
    /// The most training steps (2000 by default).
    pub max_steps: u64,
    /// The seed of the initial weights (0 by default).
    pub seed: u64,
    /// The samples per training step (16 by default); batches are taken in the order of the data, again from the
    /// start after the end.
    pub batch: usize,
    /// The phenomenon the model predicts, for the check of how far the model reads; `None`: no check.
    pub target: Option<Target>,
    /// The converted model's output becomes its next input. Its stability is then checked by a certified bound
    /// of its gain ([`stability`]) and recorded in the plan; a model whose gain is not shown to be below 1 stops
    /// with `E_STABILITY_UNVERIFIED` unless `allow_unverified` is set.
    pub recurrent: bool,
    pub allow_unverified: bool,
    /// While the small models are trained, the sum of all influences on a new value is kept at most this, a number below 1: then
    /// late and lost values are shown to do no harm where the model reads its own output ([`late`]). It costs accuracy.
    pub max_influence: Option<Rational>,
    /// How often the model runs, for the plan's traffic (1 Hz by default).
    pub rate_hz: Rational,
    /// What the plan calls the parts' solver: `neural` (the default), or `classical` when the original is a
    /// classical solver's step and the small models compute that step.
    pub solver: String,
    /// The partitioner's settings.
    pub matcher: crate::matching::Settings,
    /// Which place every element belongs to, when the model's elements are not laid out place by place or some
    /// have no place ([`Elements`]). `None`: place by place, every element with a place.
    pub elements: Option<Elements>,
    /// Places may hold different numbers of elements, and some of them no input or no output at all
    /// ([`Arrangement::new`]). `false` (the default): that is `E_BAD_INPUT`.
    pub uneven_places: bool,
    /// The model's output tensors, by name and how many numbers each has, in their order. With two or more, their units
    /// differ: every error is divided by the standard deviation of its tensor over the training data, in the objective and
    /// in the measure, and the measure of every tensor is given too. Empty: one tensor.
    pub outputs: Vec<(String, usize)>,
    /// The original is a physics problem, which has no number type of its own: the model computes in the devices' format, and
    /// only devices whose `numeric` is the original's format take part ([`command::partition`] chooses it). Any other
    /// original computes in its own type on every device, whatever the device's `numeric`, and the plan's targets name it.
    pub problem: bool,
    /// The part of every place, given by hand instead of by the partitioner (`devices[k]` of the device map, in
    /// the order of its identifiers, gets part `k`). The result then does not meet the matching condition and is
    /// not a structure-native model.
    pub assignment: Option<Vec<usize>>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            neighbors: Neighbors::Coupling,
            halo: 1,
            rounds: 1,
            hidden: 32,
            summary_dim: 8,
            global: GlobalSetting::Required,
            direct_conversion: true,
            share_weights: None,
            data: Data::default(),
            metric_threshold: Some(Rational::new(99, 100).expect("a number")),
            max_steps: 2000,
            seed: 0,
            batch: 16,
            target: None,
            recurrent: false,
            allow_unverified: false,
            max_influence: None,
            rate_hz: Rational::ONE,
            solver: "neural".to_string(),
            matcher: crate::matching::Settings::default(),
            elements: None,
            uneven_places: false,
            outputs: Vec::new(),
            problem: false,
            assignment: None,
        }
    }
}

/// What a plan is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanKind {
    /// All four conditions of [`Conditions`] hold.
    StructureNative,
    /// The original model or solver, not rebuilt, split over devices, with no global model and no global
    /// component: the result equals the single-device run.
    ExactPartition,
    /// Neither.
    Distributed,
}

impl PlanKind {
    pub fn name(self) -> &'static str {
        match self {
            PlanKind::StructureNative => "structure_native",
            PlanKind::ExactPartition => "exact_partition",
            PlanKind::Distributed => "distributed",
        }
    }

    pub fn from_name(s: &str) -> Option<PlanKind> {
        match s {
            "structure_native" => Some(PlanKind::StructureNative),
            "exact_partition" => Some(PlanKind::ExactPartition),
            "distributed" => Some(PlanKind::Distributed),
            _ => None,
        }
    }

    /// The kind of a plan from its conditions: `structure_native` only when all four hold; else
    /// `exact_partition` for an unchanged model or solver without anything global; else `distributed`.
    pub fn of(conditions: &Conditions, rebuilt: bool, has_global: bool) -> PlanKind {
        if conditions.all() {
            PlanKind::StructureNative
        } else if !rebuilt && !has_global {
            PlanKind::ExactPartition
        } else {
            PlanKind::Distributed
        }
    }
}

/// The four conditions, each recorded as it was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conditions {
    /// Every node (small model, global model) is on exactly one real device, and every edge between nodes on
    /// different devices is a real link between those devices.
    pub device_mapping: bool,
    /// The split into nodes was made by matching the structure against the device map.
    pub matching: bool,
    /// Small models talk to their neighbours only; small models and the global model exchange summaries and
    /// corrections only.
    pub neighbor_only: bool,
    /// There is one global model; it receives summaries only and returns corrections.
    pub global_model: bool,
}

impl Conditions {
    pub fn all(&self) -> bool {
        self.device_mapping && self.matching && self.neighbor_only && self.global_model
    }
}

/// What the plan records under `guarantees.equivalence` for a converted model.
#[derive(Clone, Debug, PartialEq)]
pub struct Equivalence {
    /// `task_metric`.
    pub kind: String,
    /// `one_minus_relative_l2` or `score_ratio`.
    pub metric: String,
    /// The value reached on the data set aside.
    pub value: f64,
    /// `None`: no threshold was set.
    pub threshold: Option<Rational>,
    pub data_sha256: String,
    pub seed: u64,
    /// The samples of one training step; `None` when nothing was trained.
    pub batch: Option<u64>,
    /// The number of training steps (0 for a conversion without training).
    pub steps: u64,
    /// The measure of every output tensor, when there are several ([`Settings::outputs`]).
    pub by_output: Vec<(String, f64)>,
    /// `Some(r)`: the value does not hold for the present neighbours ([`crate::plan::TaskMetric::measured_at_revision`]);
    /// [`Converted::measure_again`] gives the one that does.
    pub measured_at_revision: Option<u64>,
}

/// With which neighbours a measure was made: each place's, and the parts the global model did not reach.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MeasuredWith {
    neighbors: Vec<Vec<usize>>,
    degraded: Vec<usize>,
    revision: u64,
}

/// How the weights came to be shared or not, for the plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sharing {
    pub shared: bool,
    /// `same_stencil` (found: the stencil and its coefficients are the same at every place), `setting`
    /// (`share_weights` was given), `trained` (trained weights are shared) or `per_place`.
    pub reason: String,
    /// For a conversion without training with shared weights: `plain` or `difference` ([`direct`]).
    pub form: Option<String>,
    /// SHA-256 of the weights of each part's places, in the order of the parts.
    pub weights_sha256: Vec<String>,
}

/// The result of [`convert`].
#[derive(Clone, Debug, PartialEq)]
pub struct Converted {
    /// The partition plan: one part per small model, the neighbours as `interfaces`, the global model as
    /// `global`. [`Converted::plan_json`] adds what this struct holds besides.
    pub plan: PartitionPlan,
    pub kind: PlanKind,
    pub conditions: Conditions,
    pub model: Model,
    /// The coupling graph of the places that the partitioner split (the output's `graph.dcg`).
    pub coupling: CouplingGraph,
    /// The place graph within the halo, and the neighbours decided from it and the devices.
    pub graph: PlaceGraph,
    pub decided: Decided,
    pub device_of_part: Vec<String>,
    pub equivalence: Equivalence,
    pub structure: Structure,
    pub sharing: Sharing,
    /// `true` when the weights were cut out of a linear model's Jacobian and nothing was trained.
    pub direct: bool,
    /// How the global model serves a domain of another size: `size_free` (its weights apply to a part's summary
    /// and to the mean of all summaries, whatever the number of parts). `None` without a global model.
    pub global_form: Option<String>,
    /// The summary's limit that was in force.
    pub summary_limit: usize,
    /// `(relative path, content)` of every file besides the plan: a description and a weights file per part, the
    /// global model, and the neighbours.
    pub artifacts: Vec<(String, String)>,
    /// The canonical `resource.yaml` the conversion was made against.
    pub resource_yaml: String,
    /// The parts the global model does not reach at present (after neighbours were decided again for devices that
    /// failed or lost their link). They run with a correction of zero, at reduced accuracy, and their summaries
    /// are not read. Empty after [`convert`].
    pub degraded: Vec<usize>,
    /// `W_DEGRADED` while [`Converted::degraded`] is not empty.
    pub warnings: Vec<Warning>,
    /// The settings the conversion was made with.
    pub settings: Settings,
    /// How the model's elements are laid out for the converted model.
    pub arrangement: Arrangement,
    /// `Some(n)` when the weights were trained or cut out on a domain of `n` places and then laid over this one
    /// ([`Converted::deploy`]); the measure in [`Converted::equivalence`] is then the one reached on that domain.
    pub deployed_from_places: Option<usize>,
    /// What [`Converted::equivalence`] was measured with; `None` when that is not known (a directory that was written
    /// after the neighbours had changed).
    measured_with: Option<MeasuredWith>,
}

fn num(v: f64) -> J {
    J::Str(format!("{v:?}"))
}

fn nums(v: &[f64]) -> J {
    J::Arr(v.iter().map(|&x| num(x)).collect())
}

fn network_json(net: &Network) -> J {
    J::Arr(
        net.layers
            .iter()
            .map(|l| J::Obj(vec![("n_in", J::Num(l.n_in as u128)), ("n_out", J::Num(l.n_out as u128)), ("act", J::Num(l.act as u128)), ("w", nums(&l.w)), ("bias", nums(&l.bias))]))
            .collect(),
    )
}

fn weights_json(w: &Weights) -> J {
    match w {
        Weights::Linear(l) => J::Obj(vec![
            ("form", J::Str("linear".to_string())),
            ("own", nums(&l.own)),
            ("terms", J::Arr(l.terms.iter().map(|t| J::Obj(vec![("rel", nums(&t.rel)), ("own", nums(&t.own)), ("neighbor", nums(&t.neighbor))])).collect())),
        ]),
        Weights::Air(a) => J::Obj(vec![
            ("form", J::Str("airflow".to_string())),
            ("tau", num(a.tau)),
            ("from", J::Arr(a.from.iter().map(|f| f.map_or(J::Null, |j| J::Num(j as u128))).collect())),
        ]),
        Weights::Net(n) => J::Obj(vec![("form", J::Str("network".to_string())), ("rel_scale", num(n.rel_scale)), ("phi", network_json(&n.phi)), ("psi", network_json(&n.psi))]),
    }
}

fn ranges(list: &[usize]) -> J {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &v in list {
        match out.last_mut() {
            Some(r) if r.1 + 1 == v => r.1 = v,
            _ => out.push((v, v)),
        }
    }
    J::Arr(out.into_iter().map(|(a, b)| J::Arr(vec![J::Num(a as u128), J::Num(b as u128)])).collect())
}

impl Model {
    /// The weights of part `p`'s places as canonical text: the shared weights, or the weights of each of its
    /// places in order. It does not contain the neighbours, so it does not change when they are decided again.
    pub fn weights_text(&self, p: usize) -> String {
        let own = self.places_of(p);
        let weights = match &self.local {
            // a classical solver in the part's place: its coefficients at each of the part's places
            _ if own.iter().any(|i| self.classical.contains_key(i)) => {
                J::Obj(vec![("shared", J::Bool(false)), ("solver", J::Str("classical".to_string())), ("weights", J::Arr(own.iter().map(|&i| weights_json(self.weights_of(i))).collect()))])
            }
            Local::Shared(w) => J::Obj(vec![("shared", J::Bool(true)), ("weights", weights_json(w))]),
            Local::PerPlace(list) => J::Obj(vec![("shared", J::Bool(false)), ("weights", J::Arr(own.iter().map(|&i| weights_json(&list[i])).collect()))]),
        };
        let mut s = J::Obj(vec![
            ("format", J::Str(self.format.name().to_string())),
            ("values_in", J::Num(self.values_in as u128)),
            ("values_out", J::Num(self.values_out as u128)),
            ("local", weights),
            ("summary", nums(&self.summary.projection)),
        ])
        .text();
        s.push('\n');
        s
    }

    /// The global model as canonical text (`None` without one).
    pub fn global_text(&self) -> Option<String> {
        let g = self.global.as_ref()?;
        let mut s = J::Obj(vec![
            ("format", J::Str(self.format.name().to_string())),
            ("form", J::Str("size_free".to_string())),
            ("summary_dimension", J::Num(g.dim as u128)),
            ("hidden", J::Num(g.hidden as u128)),
            ("own", nums(&g.own)),
            ("mean", nums(&g.mean)),
            ("bias", nums(&g.bias)),
            ("out", nums(&g.out)),
            ("inputs_without_place", J::Num(g.free_in as u128)),
            ("outputs_without_place", J::Num(g.free_out as u128)),
            ("extra", nums(&g.extra)),
            ("free_w", nums(&g.free_w)),
            ("free_b", nums(&g.free_b)),
        ])
        .text();
        s.push('\n');
        Some(s)
    }
}

/// The coupling graph of the places for the partitioner: one unit per place, a coupling each way between
/// connected places carrying one value.
fn place_coupling_graph(places: &Places, graph: &PlaceGraph, format: Format, hidden: usize, rate_hz: Rational, values: (usize, usize)) -> SplitResult<CouplingGraph> {
    let (ci, co) = values;
    let mut field = Field::new(0, Reach::Finite { hops: 1 });
    field.label = "places".to_string();
    let mut units = Vec::with_capacity(graph.len());
    let mut couplings = Vec::new();
    let has_pos = places.pos.iter().any(|p| p != &places.pos[0]);
    for (i, adj) in graph.adj.iter().enumerate() {
        // one phi per neighbour and one psi, each about two operations per weight
        let ops = 2 * (adj.len() * hidden * model::phi_inputs(ci) + hidden * (hidden + model::psi_extra_inputs(ci, co)) + hidden * co) as u64;
        let mut u = Unit::new(i as u64, 0, ops, format.bytes() * (ci + co + adj.len() * ci) as u64, rate_hz);
        if has_pos {
            u.pos = Some(places.pos[i]);
        }
        units.push(u);
        for &j in adj {
            couplings.push(Coupling::new(j as u64, i as u64, Rational::ONE, Timescale::Inf, Kind::Info, format.bytes() * ci as u64));
        }
    }
    Ok(CouplingGraph::new(vec![field], units, couplings)?.with_deliveries(places.reads.clone())?)
}

/// Whether the device that the map names for the global model, if it names one, can be reached from every part.
fn named_global_does(supply: &crate::matching::Supply, device_of_part: &[String]) -> SplitResult<()> {
    let on: Vec<usize> = device_of_part.iter().filter_map(|id| supply.devices.iter().position(|d| &d.id == id)).collect();
    supply.named_global(&on).map(|_| ())
}

/// The device of the global model: the alive device from which the slowest way to a part's device is the
/// fastest; then the fastest device; then the first. `None` if no alive device reaches every part, unless
/// `keep` is given (the device the global model is on already): then that device stays while it is alive, and
/// otherwise the device that reaches the most parts is taken. With `only`, the devices of that number format alone count.
/// Where the device map names devices for the global model, the choice is [`crate::matching::Supply::named_global`]'s; with
/// `keep`, when none of them reaches every part, the first that is there, or else `keep` (the parts it does not reach get a
/// correction of zero).
fn global_device(supply: &crate::matching::Supply, part_devices: &[usize], bytes: u64, keep: Option<usize>, only: Option<crate::device_map::Numeric>) -> SplitResult<usize> {
    let there = |id: &String| supply.devices.iter().position(|d| &d.id == id && d.alive);
    let named = match (supply.named_global(part_devices), keep) {
        (Err(_), Some(k)) => Some(supply.global_model.iter().find_map(there).unwrap_or(k)),
        (found, _) => found?,
    };
    if let Some(d) = named {
        let dev = &supply.devices[d];
        return match only {
            Some(n) if n != dev.numeric => Err(SplitError::bad_input("global_model", format!("`{}` is named for the global model and computes in {}; the model computes in {}", dev.id, dev.numeric.name(), n.name()))),
            _ => Ok(d),
        };
    }
    if let Some(d) = keep {
        if supply.devices[d].alive {
            return Ok(d);
        }
    }
    let mut best: Option<(usize, u128, core::cmp::Reverse<u64>, usize)> = None;
    for (d, dev) in supply.devices.iter().enumerate() {
        if !dev.takes_parts() || only.is_some_and(|n| n != dev.numeric) {
            continue;
        }
        let mut worst = 0u128;
        let mut unreached = 0usize;
        for &p in part_devices {
            if p == d {
                continue;
            }
            match &supply.paths[p][d] {
                None => unreached += 1,
                Some(path) => {
                    let cost: u128 = path
                        .networks
                        .iter()
                        .map(|&n| {
                            let net = &supply.networks[n];
                            (bytes as u128 * 8 * 1_000_000_000_000_000_000) / net.capacity_bps.max(1) as u128 + net.latency_ns as u128 * 1_000_000_000
                        })
                        .sum();
                    worst = worst.max(cost);
                }
            }
        }
        if unreached == 0 || keep.is_some() {
            let key = (unreached, worst, core::cmp::Reverse(dev.flops), d);
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
    }
    best.map(|b| b.3).ok_or_else(|| SplitError::global_without_coarse("places"))
}

/// The initial weights of the global model: small values from the seed, and an output layer of zeros.
fn initial_global(format: Format, dim: usize, hidden: usize, seed: u64, free_in: usize, free_out: usize) -> GlobalModel {
    let mut rng = data::Rng(seed ^ 0x676C_6F62_616C);
    let scale = 1.0 / (dim.max(1) as f64);
    let mut draw = |many: usize| -> Vec<f64> { (0..many).map(|_| format.round(rng.symmetric() * scale)).collect() };
    let own = draw(hidden * dim);
    let mean = draw(hidden * dim);
    let extra_scale = 1.0 / (free_in.max(1) as f64);
    let extra: Vec<f64> = (0..hidden * free_in).map(|_| format.round(rng.symmetric() * extra_scale)).collect();
    GlobalModel { dim, hidden, own, mean, bias: vec![0.0; hidden], out: vec![0.0; hidden], free_in, free_out, extra, free_w: vec![0.0; free_out * hidden], free_b: vec![0.0; free_out] }
}

/// The original's output for an input laid out for the converted model, laid out likewise.
fn eval_arranged(original: &Original, arrangement: &Arrangement, x: &[f64]) -> SplitResult<Vec<f64>> {
    if arrangement.is_plain() {
        return original.eval(x);
    }
    Ok(arrangement.output(&original.eval(&arrangement.input_back(x))?))
}

/// The data, laid out for the converted model (they come in the model's own order).
fn arranged_samples(data: &Data, arrangement: &Arrangement) -> SplitResult<data::Samples> {
    let mut samples = data::samples(data, arrangement.elements_in, arrangement.elements_out)?;
    if !arrangement.is_plain() {
        for list in [&mut samples.train, &mut samples.held_out] {
            for x in list.iter_mut() {
                *x = arrangement.input(x);
            }
        }
        for list in [&mut samples.train_answers, &mut samples.held_out_answers].into_iter().flatten() {
            for y in list.iter_mut() {
                *y = arrangement.output(y);
            }
        }
    }
    Ok(samples)
}

/// The measure, by its name, and of every output tensor when there are several ([`Settings::outputs`]).
type Measured = (String, f64, Vec<(String, f64)>);

/// The output tensors as the converted model lays them out, with their deviations over the training outputs `want`; empty
/// when there is one tensor only.
fn output_groups(outputs: &[(String, usize)], arrangement: &Arrangement, want: &[Vec<f64>]) -> SplitResult<Vec<data::Group>> {
    if outputs.len() < 2 {
        return Ok(Vec::new());
    }
    if outputs.iter().map(|o| o.1).sum::<usize>() != arrangement.elements_out {
        return Err(SplitError::bad_input("outputs", format!("the output tensors have {} numbers together, the model {}", outputs.iter().map(|o| o.1).sum::<usize>(), arrangement.elements_out)));
    }
    let mut first = 0;
    Ok(outputs
        .iter()
        .map(|(name, n)| {
            first += n;
            let numbers = arrangement.outputs.iter().enumerate().filter(|(_, e)| (first - n..first).contains(*e)).map(|(k, _)| k).collect();
            data::Group::of(name, numbers, want)
        })
        .collect())
}

/// The outputs of the original and of the converted model on the data set aside, and the measure. The samples
/// are laid out for the converted model.
fn measure(original: &Original, arrangement: &Arrangement, model: &dyn Fn(&[f64]) -> SplitResult<Run>, samples: &data::Samples, groups: &[data::Group]) -> SplitResult<Measured> {
    let near = |got: &[Vec<f64>], want: &[Vec<f64>]| if groups.is_empty() { (data::one_minus_relative_l2(got, want), Vec::new()) } else { data::by_group(got, want, groups) };
    // a value a place does not have counts for nothing: zero on both sides
    let present = |mut y: Vec<f64>| {
        y.iter_mut().zip(&arrangement.outputs).filter(|(_, &e)| e == ABSENT).for_each(|(v, _)| *v = 0.0);
        y
    };
    let answers: Option<Vec<Vec<f64>>> = samples.held_out_answers.as_ref().map(|a| a.iter().cloned().map(present).collect());
    let mut got = Vec::with_capacity(samples.held_out.len());
    for x in &samples.held_out {
        let run = model(x)?;
        let mut y = run.outputs;
        y.extend(run.free_outputs);
        got.push(present(y));
    }
    if matches!(original, Original::Recorded { .. }) {
        // the recorded outputs are the original's outputs
        let recorded = answers.as_ref().ok_or_else(|| SplitError::bad_input("data", "a recorded model needs data with its outputs"))?;
        let (value, each) = near(&got, recorded);
        return Ok(("one_minus_relative_l2".to_string(), value, each));
    }
    let mut want = Vec::with_capacity(samples.held_out.len());
    for x in &samples.held_out {
        want.push(present(eval_arranged(original, arrangement, x)?));
    }
    Ok(match &answers {
        None => {
            let (value, each) = near(&got, &want);
            ("one_minus_relative_l2".to_string(), value, each)
        }
        Some(answers) => {
            let (ours, each) = near(&got, answers);
            let (theirs, of_original) = near(&want, answers);
            let ratio = |a: f64, b: f64| if b == 0.0 { 0.0 } else { a / b };
            ("score_ratio".to_string(), ratio(ours, theirs), each.into_iter().zip(of_original).map(|((name, a), (_, b))| (name, ratio(a, b))).collect())
        }
    })
}

fn task_metric_error(metric: &str, value: f64, threshold: Rational, steps: u64) -> SplitError {
    SplitError::new(
        crate::error::ErrorCode::TaskMetric,
        format!("the converted model reached {value:?} on the data set aside after {steps} training steps; the threshold is {}", threshold.text()),
        Json::object([("metric", Json::from(metric)), ("value", Json::from(format!("{value:?}"))), ("threshold", Json::from(threshold.text())), ("steps", Json::from(steps))]),
    )
}

/// The places split over the devices, and their neighbours.
struct Layout {
    graph: PlaceGraph,
    coupling: CouplingGraph,
    part: crate::plan::Partitioned,
    part_of_place: Vec<usize>,
    device_of_part: Vec<String>,
    by_hand: bool,
    decided: Decided,
    resource: Resource,
}

/// Steps 1 to 3 of the conversion: the place graph, the split by the partitioner (or by hand), the neighbours.
fn layout(places: &Places, format: Format, devices: &DeviceMapInput, settings: &Settings, values: (usize, usize)) -> SplitResult<Layout> {
    let n = places.len();
    let base = places.graph(&settings.neighbors)?;
    let graph = base.within(settings.halo);
    let resource = devices.resource()?;
    // the split: by the partitioner, or given by hand
    let coupling = place_coupling_graph(places, &graph, format, settings.hidden, settings.rate_hz, values)?;
    let notes = vec![format!("structure conversion: one unit per place, places connected by the rule {} within a halo of {}", settings.neighbors.text(), settings.halo)];
    if !["neural", "classical", "hybrid"].contains(&settings.solver.as_str()) {
        return Err(SplitError::bad_input("solver", format!("neural, classical or hybrid, not {:?}", settings.solver)));
    }
    let options = PlanOptions { solver: settings.solver.clone(), artifacts: false, stability: crate::plan::Stability::of_network("infer"), model_dtype: (!settings.problem).then_some(crate::device_graph::numeric_of(format)), only_format: settings.problem.then_some(crate::device_graph::numeric_of(format)), ..PlanOptions::default() };
    let mut matcher = settings.matcher.clone();
    if settings.assignment.is_some() {
        matcher.explain = false;
    }
    let mut part = crate::plan::partition_graph(&coupling, devices, &matcher, &Provenance { notes, ..Provenance::default() }, &options)?;
    let by_hand = settings.assignment.is_some();
    let (part_of_place, device_of_part): (Vec<usize>, Vec<String>) = match &settings.assignment {
        None => (part.plan.part_of_units(n)?, part.plan.parts.iter().map(|p| p.device.clone()).collect()),
        Some(given) => {
            let parts = given.iter().copied().max().map_or(0, |m| m + 1);
            let taking: Vec<&str> = resource.devices.iter().filter(|d| d.parts != Some(false)).map(|d| d.id.as_str()).collect();
            if given.len() != n || parts > taking.len() || (0..parts).any(|p| !given.contains(&p)) {
                return Err(SplitError::bad_input("assignment", format!("one part per place ({n} places), parts numbered from 0 without gaps, at most one per device ({})", taking.len())));
            }
            (given.clone(), taking.iter().take(parts).map(|d| d.to_string()).collect())
        }
    };
    let parts = device_of_part.len();
    if by_hand {
        // the plan's parts follow the given assignment
        let template = part.plan.parts[0].clone();
        part.plan.parts = (0..parts)
            .map(|p| {
                let own: Vec<usize> = (0..n).filter(|&i| part_of_place[i] == p).collect();
                let mut units: Vec<(u64, u64)> = Vec::new();
                for &v in &own {
                    match units.last_mut() {
                        Some(r) if r.1 + 1 == v as u64 => r.1 = v as u64,
                        _ => units.push((v as u64, v as u64)),
                    }
                }
                crate::plan::PlanPart {
                    id: p,
                    device: device_of_part[p].clone(),
                    units,
                    memory_bytes: own.iter().map(|&i| coupling.unit(i as u64).memory).sum(),
                    compute: own.iter().map(|&i| coupling.unit(i as u64).compute).sum(),
                    ..template.clone()
                }
            })
            .collect();
        part.plan.decisions.clear();
        part.plan.analysis.notes.push("the parts were given by hand, not found by matching".to_string());
    }
    let decided = neighbors::decide(&graph, &part_of_place, &device_of_part, &resource)?;
    Ok(Layout { graph, coupling, part, part_of_place, device_of_part, by_hand, decided, resource })
}

/// The part of every place and the device of every part, as a conversion with these settings divides the places.
pub(crate) fn divided(places: &Places, devices: &DeviceMapInput, settings: &Settings) -> SplitResult<(Vec<usize>, Vec<String>)> {
    let l = layout(places, Format::F64, devices, settings, (1, 1))?;
    Ok((l.part_of_place, l.device_of_part))
}

/// Converts `original` into small models and a global model over the devices of `devices`.
///
/// Errors: `E_BAD_INPUT` when the places cannot be made into a graph or do not fit the model, or a setting is
/// out of range; `E_RECEPTIVE_FIELD` when [`Settings::target`] travels further in one step than the model reads ([`check::reach`]);
/// `E_GLOBAL_WITHOUT_COARSE` when the global model is required and cannot be placed; `E_TASK_METRIC` when the
/// measure does not reach the threshold within [`Settings::max_steps`]; `E_STABILITY_UNVERIFIED` for a
/// [`Settings::recurrent`] model whose gain is not shown to be below 1; and the partitioner's errors.
pub fn convert(original: &Original, places: &Places, devices: &DeviceMapInput, settings: &Settings) -> SplitResult<Converted> {
    let n = places.len();
    let (inputs, outputs) = original.elements()?;
    let arrangement = Arrangement::new(settings.elements.as_ref(), n, inputs, outputs, settings.uneven_places)?;
    let (values_in, values_out) = (arrangement.values_in, arrangement.values_out);
    if (arrangement.free_in > 0 || arrangement.free_out > 0) && settings.global == GlobalSetting::Forbid {
        // elements without a place have nowhere to go but the global model
        return Err(SplitError::global_without_coarse("places"));
    }
    if settings.rounds > 1 && values_in != values_out {
        return Err(SplitError::bad_input("rounds", "more than one round needs as many output values per place as input values"));
    }
    if settings.halo == 0 || settings.rounds == 0 {
        return Err(SplitError::bad_input(if settings.halo == 0 { "halo" } else { "rounds" }, "at least 1"));
    }
    if settings.hidden == 0 || settings.batch == 0 {
        return Err(SplitError::bad_input(if settings.hidden == 0 { "hidden" } else { "batch" }, "at least 1"));
    }
    let format = original.format();
    // how far the model reads in one step, against how far its target travels
    if let Some(target) = &settings.target {
        let required = target.required_reach()?;
        // (the halo and the rounds bound it from above; what the model does read is found below, before any training)
        let most = u64::from(settings.halo) * u64::from(settings.rounds);
        if most < required {
            return Err(SplitError::receptive_field(most, required));
        }
    }
    let Layout { graph, coupling, mut part, part_of_place, device_of_part, by_hand, decided, resource } = layout(places, format, devices, settings, (values_in, values_out))?;
    // (before the training, which can take long)
    crate::board_files::room_for_the_smallest(&part.plan, &resource, settings.matcher.memory_share)?;
    let parts = device_of_part.len();
    if settings.global == GlobalSetting::Required {
        // a device that is named and will not do is said before anything is trained
        named_global_does(&part.supply, &device_of_part)?;
    }
    // the data, for training and for the measure
    let samples = arranged_samples(&settings.data, &arrangement)?;
    // the weights
    let linear = original.linear();
    let mut sharing = Sharing { shared: false, reason: String::new(), form: None, weights_sha256: Vec::new() };
    let mut local: Option<Local> = None;
    if let (true, 1, Some(lin), true) = (settings.direct_conversion, settings.rounds, &linear, arrangement.is_plain()) {
        // the Jacobian must be zero outside the halo, and every entry must join two neighbours as decided
        let kept = PlaceGraph { adj: decided.place.clone() };
        if lin.zero_outside(&graph) && lin.zero_outside(&kept) {
            if let Some((w, form)) = direct::weights(lin, places, &graph, settings.share_weights) {
                sharing.shared = w.is_shared();
                sharing.reason = match (w.is_shared(), settings.share_weights) {
                    (true, Some(true)) => "setting",
                    (true, _) => "same_stencil",
                    (false, _) => "per_place",
                }
                .to_string();
                sharing.form = form.map(|f| if f == direct::SharedForm::Plain { "plain" } else { "difference" }.to_string());
                local = Some(w);
            }
        }
    }
    if let (true, 1, Original::Air(m), true) = (settings.direct_conversion, settings.rounds, original, arrangement.is_plain()) {
        if (0..n).all(|i| m.reads(i).all(|j| decided.place[i].binary_search(&j).is_ok())) {
            sharing.reason = "per_place".to_string();
            local = Some(Local::PerPlace((0..n).map(|i| m.weights(i)).collect()));
        }
    }
    let direct = local.is_some();
    let (realtime, feeds) = (settings.matcher.mode == crate::matching::Mode::Realtime, settings.recurrent || settings.problem);
    if settings.max_influence.is_some_and(|x| x.is_zero() || x >= Rational::ONE) {
        return Err(SplitError::bad_input("--max-influence", "a number above 0 and below 1"));
    }
    if direct && settings.max_influence.is_some() {
        return Err(SplitError::bad_input("--max-influence", "it is for small models that are trained; here the weights are the coefficients of the original model (--direct-conversion forbid trains)"));
    }
    let outside = match (&linear, direct) {
        (Some(lin), true) => lin.constant.clone(),
        _ => vec![0.0; n * values_out],
    };
    // a linear projection of a place's values has no more independent components than the place has values
    let summary_dim = settings.summary_dim.min(values_in);
    let global = match settings.global {
        GlobalSetting::Forbid => None,
        GlobalSetting::Required => {
            if settings.summary_dim == 0 {
                return Err(SplitError::global_without_coarse("places"));
            }
            Some(initial_global(format, summary_dim, settings.hidden, settings.seed, arrangement.free_in, arrangement.free_out))
        }
    };
    let mut model = Model {
        format,
        places: places.clone(),
        part_of_place: part_of_place.clone(),
        parts,
        values_in,
        values_out,
        neighbors: decided.place.clone(),
        outside,
        local: local.unwrap_or(Local::PerPlace(Vec::new())),
        classical: Default::default(),
        rounds: settings.rounds,
        summary: {
            // component k starts as value k of the place
            let dim = if global.is_some() { summary_dim } else { 0 };
            let mut projection = vec![0.0; dim * values_in];
            for k in 0..dim {
                projection[k * values_in + k] = format.round(1.0);
            }
            Summary { dim, projection }
        },
        global,
    };
    if !direct {
        sharing.shared = true;
        sharing.reason = if settings.share_weights == Some(true) { "setting" } else { "trained" }.to_string();
        model.local = Local::Shared(Weights::Net(train::initial(format, settings.hidden, settings.seed, train::rel_scale(places, &graph), values_in, values_out)));
    }
    if let Some(target) = &settings.target {
        // the structure of the model as it is: a wide halo helps only a model that reads that far
        let (reach, required) = (u64::from(check::reach(&model, &places.graph(&settings.neighbors)?)), target.required_reach()?);
        if reach < required {
            return Err(SplitError::receptive_field(reach, required));
        }
    }
    let mut steps = 0u64;
    // without a threshold nothing stops training early and nothing fails
    let threshold = settings.metric_threshold.map_or(f64::INFINITY, |t| t.to_f64());
    let (metric, value, by_output) = if direct {
        measure(original, &arrangement, &|x| model.run(x), &samples, &[])?
    } else {
        if settings.rounds != 1 {
            return Err(SplitError::mode_unsupported("structure-native", "training with more than one round of exchange is not implemented"));
        }
        // (what nothing would show afterwards is said before the training)
        if realtime && feeds && !settings.allow_unverified && settings.max_influence.is_none() {
            return Err(SplitError::stability_unverified("in the realtime mode a model that reads its own output goes on with values that can be late or lost. For a model trained without a limit nothing shows that this is stable: --max-influence X with a number below 1 trains one for which it is shown, at a cost in accuracy; --allow-unverified makes the plan without, which says so"));
        }
        if settings.share_weights == Some(false) {
            return Err(SplitError::mode_unsupported("structure-native", "trained weights are shared by every place; training one set per place is not implemented"));
        }
        let want = match (original, &samples.train_answers) {
            (Original::Recorded { .. }, Some(recorded)) => recorded.clone(),
            (Original::Recorded { .. }, None) => return Err(SplitError::bad_input("data", "a recorded model needs data with its outputs")),
            _ => {
                let mut want = Vec::with_capacity(samples.train.len());
                for x in &samples.train {
                    want.push(eval_arranged(original, &arrangement, x)?);
                }
                want
            }
        };
        let mut last: Measured = Default::default();
        let groups = output_groups(&settings.outputs, &arrangement, &want)?;
        // an error counts in units of its tensor's deviation
        let weight = (!groups.is_empty()).then(|| {
            let mut w = vec![0.0; arrangement.outputs.len()];
            groups.iter().for_each(|g| g.numbers.iter().for_each(|&k| w[k] = format.round(1.0 / g.deviation)));
            w
        });
        // a recorded model's outputs come in whatever units it has
        let scale = matches!(original, Original::Recorded { .. }).then(|| train::OutputScale::of(format, &want, n, values_out));
        let fit = train::fit(&mut model, &samples.train, &want, settings.batch, settings.max_steps, threshold, scale.as_ref(), weight.as_deref(), settings.max_influence.map(|x| x.to_f64()), &mut |m: &Model| {
            last = measure(original, &arrangement, &|x| m.run(x), &samples, &groups)?;
            Ok(last.1)
        })?;
        steps = fit.steps;
        if last.0.is_empty() {
            // no step was allowed: the measure of the initial weights
            measure(original, &arrangement, &|x| model.run(x), &samples, &groups)?
        } else {
            last
        }
    };
    if let Some(wanted) = settings.metric_threshold {
        if value.is_nan() || value < threshold {
            return Err(task_metric_error(&metric, value, wanted, steps));
        }
    }
    if settings.recurrent {
        let record = stability::record(&stability::model_gain(&model));
        // (in the realtime mode what is asked for is shown below, for every delay, none among them)
        if !realtime {
            stability::require(&record, settings.allow_unverified)?;
        }
        part.plan.guarantees.stability = record;
    }
    if settings.allow_unverified {
        stability::allow(&mut part.plan.guarantees.stability);
    }
    if realtime {
        part.plan.analysis.notes.push(stability::LATE_NOTE.to_string());
        if feeds {
            model.neighbors = decided.place.clone();
            part.plan.guarantees.stability = stability::late(&part.plan.guarantees.stability, &model, settings.allow_unverified);
            stability::require_late(&part.plan.guarantees.stability, settings.allow_unverified)?;
        }
    }
    // small models trained on data are networks, whatever the original was
    if !direct && settings.solver == "classical" {
        part.plan.parts.iter_mut().for_each(|p| p.solver = "neural".to_string());
    }
    let equivalence = Equivalence { kind: "task_metric".to_string(), metric, value, threshold: settings.metric_threshold, data_sha256: samples.sha256.clone(), seed: settings.seed, batch: (!direct).then_some(settings.batch as u64), steps, by_output, measured_at_revision: None };
    model.neighbors = decided.place.clone();
    let mut out = Converted {
        plan: part.plan,
        kind: PlanKind::Distributed,
        conditions: Conditions { device_mapping: false, matching: !by_hand, neighbor_only: false, global_model: false },
        model,
        coupling,
        graph,
        decided,
        device_of_part,
        equivalence,
        structure: Structure { own_and_interfaces_only: false, reach_within_rounds: false, summary_of_own_part: false, global_reads_summaries_only: false, summary_dim: 0, summary_limit: settings.summary_dim, violations: Vec::new() },
        sharing,
        direct,
        global_form: None,
        summary_limit: settings.summary_dim,
        artifacts: Vec::new(),
        resource_yaml: resource.to_yaml(),
        degraded: Vec::new(),
        warnings: Vec::new(),
        settings: settings.clone(),
        arrangement,
        deployed_from_places: None,
        measured_with: None,
    };
    out.rebuild(&resource, &part.supply, settings.halo, settings.rate_hz, true)?;
    out.measured_with = Some(out.present());
    Ok(out)
}

impl Converted {
    /// The conversion as its output directory `dir` holds it, `loaded` being what was read from there: the parts'
    /// weights put together again. The settings are those the plan shows; the training data and the options of the
    /// training are not in it.
    /// The bytes of every part's state: the values of its places that the next step reads. `None` for a model that does
    /// not read its own outputs, or that may not be used again and again ([`stability::repeated`]): it keeps nothing
    /// from one use to the next. `E_MODE_UNSUPPORTED` for a model with values that belong to no place, which the
    /// device of the global model alone has.
    pub fn state_bytes(&self) -> SplitResult<Option<Vec<u64>>> {
        let a = &self.arrangement;
        if a.elements_in != a.elements_out || stability::repeated(&self.plan.guarantees.stability).is_err() {
            return Ok(None);
        }
        if a.free_in + a.free_out > 0 {
            return Err(SplitError::mode_unsupported("--recovery rollback", "the model has values without a place, which are with the global model alone and are not saved"));
        }
        let mut out = vec![0; self.plan.parts.len()];
        for (i, &p) in self.model.part_of_place.iter().enumerate() {
            let own = a.inputs[i * a.values_in..(i + 1) * a.values_in].iter().filter(|&&e| e < a.elements_in).count();
            out[p] += own as u64 * self.model.format.bytes();
        }
        Ok(Some(out))
    }

    /// Writes into the plan how the state is saved ([`crate::heal`]); `resource`: the devices the conversion was made
    /// for.
    /// `E_BAD_INPUT` when there is nothing to save, `E_INFEASIBLE_MEMORY` when the saves do not fit.
    pub fn save_state(&mut self, heal: &crate::heal::HealSettings, resource: &Resource) -> SplitResult<()> {
        let bytes = self.state_bytes()?.ok_or_else(|| {
            SplitError::bad_input("--recovery", "there is nothing to save: the model keeps no values from one use to the next (it does not read its own outputs, or repeating it was neither examined with --recurrent nor allowed with --allow-unverified)")
        })?;
        let share = self.settings.matcher.memory_share;
        crate::heal::write_state_saves(&mut self.plan, &bytes, resource, heal, share)
    }

    pub(crate) fn from_loaded(dir: &std::path::Path, loaded: &run::Loaded) -> SplitResult<Converted> {
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
        let wrong = |what: &str| SplitError::bad_input("plan.json", format!("{what} is missing or not of its form"));
        let plan = loaded.plan.clone();
        let m = plan.guarantees.task_metric.clone().ok_or_else(|| wrong("the measure of a converted model"))?;
        let equivalence = Equivalence { kind: "task_metric".to_string(), value: m.value.parse().map_err(|_| wrong("the measure's value"))?, metric: m.metric, threshold: m.threshold, data_sha256: m.data_sha256, seed: m.seed, batch: m.batch, steps: m.steps, by_output: m.groups.iter().map(|(name, v)| Ok((name.clone(), v.parse().map_err(|_| wrong("the measure of an output"))?))).collect::<SplitResult<_>>()?, measured_at_revision: m.measured_at_revision };
        // how the weights came about: from the layout, whose hash was checked, and not from what the plan says of it
        let layout = crate::json::parse(&read(run::LAYOUT)?).map_err(|e| SplitError::bad_input(run::LAYOUT, format!("{e:?}")))?;
        let missing = |key: &str| SplitError::bad_input(run::LAYOUT, format!("{key:?} is missing"));
        let text = |key: &str| layout.get(key).and_then(|v| v.as_str()).map(str::to_string);
        // the measure is given for every output tensor, and which there are is in the layout too
        let outputs: Vec<(String, usize)> = match layout.get("output_tensors") {
            None => Vec::new(),
            Some(list) => list.as_arr().and_then(|l| l.iter().map(|o| match o.as_arr()? { [name, n] => Some((name.as_str()?.to_string(), n.as_u64()? as usize)), _ => None }).collect()).ok_or_else(|| missing("output_tensors"))?,
        };
        if equivalence.by_output.iter().map(|o| &o.0).ne(outputs.iter().map(|o| &o.0)) {
            return Err(SplitError::plan_invalid("REQ-SN-1", "guarantees.equivalence.groups", format!("the measure is given for every output of the model, in its order: {:?}", outputs.iter().map(|o| &o.0).collect::<Vec<_>>())));
        }
        let shared = loaded.parts.iter().any(|p| p.local.is_shared());
        let coupling = crate::dcg::read_file(&dir.join("graph.dcg"))?;
        let resource = run::resource_of(dir)?;
        let resource_yaml = resource.to_yaml();
        // one model again: every place's weights from the part that has them
        let mut model = loaded.parts[0].clone();
        for part in &loaded.parts {
            model.classical.extend(part.classical.iter().map(|(&i, w)| (i, w.clone())));
        }
        model.global = loaded.global.clone();
        let co = model.values_out;
        for i in 0..model.len() {
            let own = &loaded.parts[model.part_of_place[i]];
            model.outside[i * co..(i + 1) * co].copy_from_slice(&own.outside[i * co..(i + 1) * co]);
        }
        if let Some(whole) = loaded.parts.iter().find(|p| p.local.is_shared()) {
            model.local = whole.local.clone();
        } else if let model::Local::PerPlace(list) = &mut model.local {
            for (i, w) in list.iter_mut().enumerate() {
                if let model::Local::PerPlace(own) = &loaded.parts[loaded.parts[0].part_of_place[i]].local {
                    *w = own[i].clone();
                }
            }
        }
        // the places' graph: the couplings the split was made on, both ways
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); model.len()];
        for c in coupling.couplings() {
            let (a, b) = (c.src as usize, c.dst as usize);
            if a.max(b) >= adj.len() {
                return Err(SplitError::plan_invalid("REQ-PLAN-1", "graph.dcg", "the graph has other places than the model"));
            }
            adj[a].push(b);
            adj[b].push(a);
        }
        adj.iter_mut().for_each(|l| {
            l.sort_unstable();
            l.dedup();
        });
        let graph = PlaceGraph { adj };
        let device_of_part: Vec<String> = plan.parts.iter().map(|p| p.device.clone()).collect();
        let decided = neighbors::decide(&graph, &model.part_of_place, &device_of_part, &resource)?;
        if decided.place != model.neighbors {
            return Err(SplitError::plan_invalid("REQ-SN-2", "neighbors.json", "the neighbours are not those graph.dcg and resource.yaml give"));
        }
        let summary_limit = model.summary.dim();
        let settings = Settings {
            halo: loaded.halo,
            rate_hz: coupling.units().iter().map(|u| u.rate_hz).max().unwrap_or(Rational::ONE),
            summary_dim: summary_limit,
            seed: equivalence.seed,
            outputs,
            problem: dir.join("problem.toml").exists(),
            ..Settings::default()
        };
        let c = plan.structure_native;
        // parts on a device that the global model does not reach have no way to it
        let degraded: Vec<usize> = plan.global.as_ref().map_or(Vec::new(), |g| (0..g.links.len()).filter(|&p| g.links[p].is_empty()).collect());
        let measured_with = equivalence.measured_at_revision.is_none().then(|| MeasuredWith { neighbors: model.neighbors.clone(), degraded, revision: decided.revision });
        Ok(Converted {
            measured_with,
            kind: PlanKind::of(&Conditions { device_mapping: c.device_mapping, matching: c.matching, neighbor_only: c.neighbor_only, global_model: c.global_model }, true, plan.global.is_some()),
            conditions: Conditions { device_mapping: c.device_mapping, matching: c.matching, neighbor_only: c.neighbor_only, global_model: c.global_model },
            structure: check::check(&model, &decided.parts.iter().map(|p| (p.a, p.b)).collect::<Vec<_>>(), summary_limit),
            sharing: Sharing { shared, reason: text("weights_shared_because").ok_or_else(|| missing("weights_shared_because"))?, form: text("weights_form"), weights_sha256: Vec::new() },
            direct: layout.get("weights_from_coefficients").and_then(|v| v.as_bool()).ok_or_else(|| missing("weights_from_coefficients"))?,
            global_form: plan.global.as_ref().and_then(|g| g.form.clone()),
            deployed_from_places: layout.get("weights_from_places").and_then(|v| v.as_u64()).map(|n| n as usize),
            arrangement: loaded.arrangement.clone(),
            degraded: Vec::new(),
            warnings: Vec::new(),
            artifacts: Vec::new(),
            plan,
            model,
            coupling,
            graph,
            decided,
            device_of_part,
            equivalence,
            summary_limit,
            resource_yaml,
            settings,
        })
    }

    /// Fills the plan's interfaces, networks and global model, the artifacts, the structural check, the
    /// conditions and the kind from the model, the decided neighbours and the devices.
    fn rebuild(&mut self, resource: &Resource, supply: &crate::matching::Supply, halo: u32, rate_hz: Rational, first: bool) -> SplitResult<()> {
        let bytes = self.model.format.bytes();
        let device_index = |id: &str| supply.devices.iter().position(|d| d.id == id);
        // the interfaces: the neighbouring small models, each over a direct link
        let old = core::mem::take(&mut self.plan.interfaces);
        let mut interfaces = Vec::with_capacity(self.decided.parts.len());
        for (k, pair) in self.decided.parts.iter().enumerate() {
            let template = old.iter().find(|i| (i.a, i.b) == (pair.a, pair.b)).or(old.first()).cloned();
            let per_place = bytes * self.model.values_in as u64;
            let (to_b, to_a) = (pair.a_to_b.len() as u64 * per_place, pair.b_to_a.len() as u64 * per_place);
            let mut i = match template {
                Some(t) => t,
                None => crate::plan::PlanInterface {
                    id: 0,
                    a: 0,
                    b: 0,
                    kind: Kind::Info,
                    owner: None,
                    variables: 0,
                    bytes: 0,
                    rate_hz,
                    link: Vec::new(),
                    networks: Vec::new(),
                    exchange: crate::plan::Exchange {
                        halo_width: halo,
                        period_steps: 1,
                        per_step: crate::plan::PerStep::Times(1),
                        direction: crate::plan::Flow::Both,
                        bytes_a_to_b: 0,
                        bytes_b_to_a: 0,
                        form: crate::plan::Form::Values,
                    },
                    field_periods: vec![(0, 0, 1)],
                    if_reversed: None,
                    training: None,
                    power_w: Rational::ZERO,
                    latency_s: Rational::ZERO,
                    transfer_s: Rational::ZERO,
                },
            };
            i.id = k;
            i.a = pair.a;
            i.b = pair.b;
            i.kind = Kind::Info;
            i.rate_hz = rate_hz;
            i.owner = None;
            i.variables = (pair.a_to_b.len().max(pair.b_to_a.len()) * self.model.values_in) as u64;
            i.bytes = to_b.max(to_a);
            i.link = if self.device_of_part[pair.a] == self.device_of_part[pair.b] {
                vec![self.device_of_part[pair.a].clone()]
            } else {
                vec![self.device_of_part[pair.a].clone(), self.device_of_part[pair.b].clone()]
            };
            i.networks = pair.network.iter().cloned().collect();
            i.exchange.halo_width = halo;
            i.exchange.direction = match (to_b > 0, to_a > 0) {
                (true, false) => crate::plan::Flow::AToB,
                (false, true) => crate::plan::Flow::BToA,
                _ => crate::plan::Flow::Both,
            };
            i.exchange.bytes_a_to_b = to_b;
            i.exchange.bytes_b_to_a = to_a;
            i.if_reversed = None;
            interfaces.push(i);
        }
        self.plan.decisions = crate::plan::follow_interfaces(&self.plan.decisions, &old, &interfaces, bytes);
        self.plan.interfaces = interfaces;
        self.plan.part_order.clear();
        // the global model and its device
        let part_devices: Option<Vec<usize>> = self.device_of_part.iter().map(|id| device_index(id)).collect();
        let part_devices = part_devices.ok_or_else(|| SplitError::bad_input("parts", "a part's device is not in the device map"))?;
        let mut global_ok = false;
        let kept = if first { None } else { self.plan.global.as_ref().and_then(|g| device_index(&g.device)) };
        self.degraded.clear();
        self.warnings.clear();
        self.plan.global = None;
        self.global_form = None;
        if let Some(g) = &self.model.global {
            let only = self.settings.problem.then_some(crate::device_graph::numeric_of(self.model.format));
            let alive_parts: Vec<usize> = part_devices.iter().copied().filter(|&d| supply.devices[d].alive).collect();
            let d = global_device(supply, &alive_parts, g.dim as u64 * bytes, kept, only)?;
            let mut links = Vec::new();
            for (k, &p) in part_devices.iter().enumerate() {
                if p != d && (supply.paths[p][d].is_none() || !supply.devices[p].alive || !supply.devices[d].alive) {
                    self.degraded.push(k);
                    links.push(Vec::new());
                    continue;
                }
                if p == d {
                    links.push(vec![supply.devices[d].id.clone()]);
                } else if let Some(path) = &supply.paths[p][d] {
                    links.push(path.devices.iter().map(|&x| supply.devices[x].id.clone()).collect());
                }
            }
            if !self.degraded.is_empty() {
                self.warnings.push(Warning::new(
                    WarningCode::Degraded,
                    format!("the global model on {} does not reach {} of {} parts; they run with a correction of zero", supply.devices[d].id, self.degraded.len(), part_devices.len()),
                    Json::object([("global_device", Json::from(supply.devices[d].id.clone())), ("parts", Json::uints(self.degraded.iter().map(|&k| k as u64)))]),
                ));
            }
            self.plan.global = Some(PlanGlobal {
                kind: "global_model".to_string(),
                device: supply.devices[d].id.clone(),
                fields: vec![0],
                summary_per_part: g.dim as u64,
                summary_dimension: g.dim as u64,
                correction_per_part: 1,
                period_steps: 1,
                per_step: "each_step".to_string(),
                bytes_per_part: g.dim as u64 * bytes,
                links,
                units: Vec::new(),
                artifact: Some("global.json".to_string()),
                artifact_sha256: self.model.global_text().map(|t| sha256_hex(t.as_bytes())),
                form: Some("size_free".to_string()),
                representative: None,
                replica: None,
                pieces: Vec::new(),
            });
            self.global_form = Some("size_free".to_string());
            global_ok = true;
        }
        // the traffic, and with it the load of every network: the interfaces' values both ways in every round, and a
        // summary up and a correction down for every part on another device than the global model
        let per_step = |bytes: u64| crate::exec::Measured { interface: 0, from: 0, to: 0, bytes_per_exchange: bytes, values_per_exchange: 0, exchanges: 1, period_steps: 1, bytes };
        let measured: Vec<crate::exec::Measured> = self
            .plan
            .interfaces
            .iter()
            // (two parts on one device exchange nothing over a network)
            .filter(|i| !i.networks.is_empty())
            .map(|i| crate::exec::Measured { interface: i.id, from: i.a, to: i.b, ..per_step((i.exchange.bytes_a_to_b + i.exchange.bytes_b_to_a) * u64::from(self.model.rounds)) })
            .collect();
        let sent: Vec<(usize, u128)> = match &self.model.global {
            Some(g) => (0..part_devices.len()).filter(|p| !self.degraded.contains(p)).map(|p| (p, u128::from((g.dim as u64 + 1) * bytes))).collect(),
            None => Vec::new(),
        };
        if self.plan.traffic.networks.len() != supply.networks.len() {
            let none = crate::plan::TrafficRow::ZERO;
            self.plan.traffic.networks = supply.networks.iter().map(|n| (n.id.clone(), none.clone())).collect();
        }
        let raw: Vec<Rational> = self.plan.traffic.networks.iter().map(|(_, r)| r.raw_sensor).collect();
        let raw_total = self.plan.traffic.total.raw_sensor;
        let counts = crate::traffic::RunCounts { steps: 1, measured: &measured, summaries: 0, corrections: 0 };
        let traffic = crate::traffic::measured_traffic_at(&self.plan, &counts, rate_hz)?;
        let mut traffic = crate::traffic::with_summaries(traffic, &self.plan, &sent, 1, supply, rate_hz)?;
        traffic.networks.iter_mut().zip(raw).for_each(|((_, r), raw)| r.raw_sensor = raw);
        traffic.total.raw_sensor = raw_total;
        // what the sensors say goes to where the places are computed now, which a loss may have changed. (What one device
        // alone would get of it is in the figure the plan has: it does not depend on the parts.)
        let baseline: Vec<Rational> = traffic.networks.iter().map(|(_, r)| r).chain([&traffic.total]).map(|r| r.centralized_baseline).collect();
        traffic.networks.iter_mut().map(|(_, r)| r).chain([&mut traffic.total]).for_each(|r| r.sensor_input = None);
        let deliveries = crate::matching::Demand::from_graph(&self.coupling).deliveries;
        traffic.deliver(&deliveries, &|u| Some(part_devices[self.model.part_of_place[u]]).filter(|&d| supply.devices[d].alive), &|_| false, supply)?;
        traffic.networks.iter_mut().map(|(_, r)| r).chain([&mut traffic.total]).zip(baseline).for_each(|(r, b)| r.centralized_baseline = b);
        let load = |r: &crate::plan::TrafficRow| r.load_bps().unwrap_or(u64::MAX);
        self.plan.networks = supply.networks.iter().zip(&traffic.networks).map(|(net, (_, r))| PlanNetwork { id: net.id.clone(), load_bps: load(r), capacity_bps: net.capacity_bps }).collect();
        self.plan.traffic = traffic;
        // the files
        self.artifacts.clear();
        self.sharing.weights_sha256.clear();
        if self.model.classical.len() == self.model.len() {
            // every part has a classical solver now: the coefficients are each place's own
            (self.sharing.shared, self.sharing.reason, self.sharing.form) = (false, "per_place".to_string(), None);
        }
        for p in 0..self.model.parts {
            let weights = self.model.weights_text(p);
            let weights_path = format!("parts/part-{p:04}.weights.json");
            let weights_sha = sha256_hex(weights.as_bytes());
            let own = self.model.places_of(p);
            let mut text = J::Obj(vec![
                ("part", J::Num(p as u128)),
                ("device", J::Str(self.device_of_part[p].clone())),
                ("solver", J::Str(self.plan.parts[p].solver.clone())),
                ("format", J::Str(self.model.format.name().to_string())),
                ("places", ranges(&own)),
                ("rounds", J::Num(u128::from(self.model.rounds))),
                ("outside", nums(&own.iter().flat_map(|&i| self.model.outside[i * self.model.values_out..(i + 1) * self.model.values_out].iter().copied()).collect::<Vec<_>>())),
                ("weights", J::Str(weights_path.clone())),
                ("weights_sha256", J::Str(weights_sha.clone())),
            ])
            .text();
            text.push('\n');
            let path = format!("parts/part-{p:04}.json");
            self.plan.parts[p].artifact = Some(path.clone());
            self.plan.parts[p].artifact_sha256 = Some(sha256_hex(text.as_bytes()));
            self.artifacts.push((path, text));
            self.artifacts.push((weights_path, weights));
            self.sharing.weights_sha256.push(weights_sha);
        }
        if let Some(text) = self.model.global_text() {
            self.artifacts.push(("global.json".to_string(), text));
        }
        let mut neighbors = J::Obj(vec![
            ("revision", J::Num(u128::from(self.decided.revision))),
            ("places", J::Arr(self.decided.place.iter().map(|l| J::Arr(l.iter().map(|&j| J::Num(j as u128)).collect())).collect())),
            ("dropped", J::Arr(self.decided.dropped.iter().map(|&(a, b)| J::Arr(vec![J::Num(a as u128), J::Num(b as u128)])).collect())),
        ])
        .text();
        neighbors.push('\n');
        self.artifacts.push(("neighbors.json".to_string(), neighbors));
        self.artifacts.push((run::LAYOUT.to_string(), run::layout_text(&self.model, &self.arrangement, halo, &self.sharing, self.direct, self.deployed_from_places, &self.settings.outputs)));
        // the guarantees
        self.plan.guarantees.equivalence = "task_metric".to_string();
        self.plan.guarantees.equivalence_reference = None;
        self.plan.guarantees.equivalence_tolerance = None;
        // the measure is of the neighbours it was made with, and holds again when they are back
        self.equivalence.measured_at_revision = match &self.measured_with {
            Some(m) => (m.neighbors != self.model.neighbors || m.degraded != self.degraded).then_some(m.revision),
            None => self.equivalence.measured_at_revision,
        };
        let e = &self.equivalence;
        self.plan.guarantees.task_metric = Some(crate::plan::TaskMetric {
            metric: e.metric.clone(),
            value: format!("{:?}", e.value),
            threshold: e.threshold,
            data_sha256: e.data_sha256.clone(),
            seed: e.seed,
            batch: e.batch,
            steps: e.steps,
            groups: e.by_output.iter().map(|(name, v)| (name.clone(), format!("{v:?}"))).collect(),
            measured_at_revision: e.measured_at_revision,
        });
        // the structure, the conditions and the kind
        let pairs: Vec<(usize, usize)> = self.plan.interfaces.iter().map(|i| (i.a, i.b)).collect();
        self.structure = check::check(&self.model, &pairs, self.summary_limit);
        let devices = resource.graph();
        let on_one_real_device = self.device_of_part.iter().all(|id| devices.device(id).is_some())
            && self.plan.parts.iter().enumerate().all(|(p, part)| part.device == self.device_of_part[p])
            && self.plan.global.as_ref().is_none_or(|g| devices.device(&g.device).is_some());
        let links_are_real = self.plan.interfaces.iter().all(|i| match i.link.as_slice() {
            [_] => true,
            [a, b] => match (devices.device(a), devices.device(b)) {
                (Some(x), Some(y)) => devices.direct(x, y).is_some_and(|k| i.networks == [devices.networks[k].id.clone()]),
                _ => false,
            },
            _ => false,
        });
        // a part the global model does not reach at present is a passing state, reported as W_DEGRADED; the
        // conditions are about the structure
        let global_links_real = self.plan.global.as_ref().is_none_or(|g| g.links.iter().enumerate().all(|(k, l)| !l.is_empty() || self.degraded.contains(&k)));
        self.conditions.device_mapping = on_one_real_device && links_are_real && global_links_real;
        self.conditions.global_model = global_ok && self.structure.global_reads_summaries_only;
        self.conditions.neighbor_only = self.structure.neighbor_only(self.model.global.is_some());
        self.kind = PlanKind::of(&self.conditions, true, self.plan.global.is_some());
        self.plan.kind = self.kind.name().to_string();
        let c = &self.conditions;
        self.plan.structure_native = crate::plan::StructureNative { device_mapping: c.device_mapping, matching: c.matching, neighbor_only: c.neighbor_only, global_model: c.global_model };
        Ok(())
    }

    /// Decides the neighbours again for a newer `resource.yaml` and rebuilds the plan's interfaces from them.
    /// The weights are not touched: the same files, with the same hashes, keep running. Returns `false`, and
    /// changes nothing, when the revision is the one the neighbours were decided for.
    ///
    /// The kind is about the structure, not about a passing state: it is computed again from the same four
    /// conditions, and a part that the global model does not reach at present is reported as `W_DEGRADED`.
    ///
    /// The measure against the original model was made with other neighbours. The plan says so
    /// ([`crate::plan::TaskMetric::measured_at_revision`]) until the same neighbours are back or
    /// [`Converted::measure_again`] is called. The bound that shows a model stable which reads its own output
    /// ([`Settings::recurrent`]) needs no data, and is worked out again here.
    pub fn redecide(&mut self, resource: &Resource) -> SplitResult<bool> {
        let Some(decided) = neighbors::redecide(&self.decided, &self.graph, &self.model.part_of_place, &self.device_of_part, resource)? else {
            return Ok(false);
        };
        self.decided = decided;
        self.model.neighbors = self.decided.place.clone();
        self.resource_yaml = resource.to_yaml();
        let supply = crate::matching::Supply::from_device_graph(&resource.graph());
        let halo = self.settings.halo;
        let rate = self.settings.rate_hz;
        self.plan.input.devices_sha256 = resource.sha256();
        let said = &self.plan.guarantees.stability;
        let allowed = said.evidence.iter().any(|(k, _)| k == stability::ALLOWED);
        let mut record = if stability::synchronous_method(said) == stability::METHOD { stability::record(&stability::model_gain(&self.model)) } else { stability::synchronous(said) };
        if stability::is_late(said) {
            record = stability::late(&record, &self.model, allowed);
        } else if allowed {
            stability::allow(&mut record);
        }
        self.plan.guarantees.stability = record;
        self.rebuild(resource, &supply, halo, rate, false)?;
        Ok(true)
    }

    fn present(&self) -> MeasuredWith {
        MeasuredWith { neighbors: self.model.neighbors.clone(), degraded: self.degraded.clone(), revision: self.decided.revision }
    }

    /// Measures the model with its present neighbours against `original`, on the data set aside of the conversion, and
    /// records the value in the plan; returns it. For use after [`Converted::redecide`]. The weights stay, and a value
    /// below the conversion's threshold is no error here: the devices have changed, and the value says what that costs.
    /// Needs the settings of the conversion ([`Converted::settings`]), which a directory that was read back does not
    /// have (`E_BAD_INPUT` when `original` or the data do not fit).
    pub fn measure_again(&mut self, original: &Original) -> SplitResult<f64> {
        if original.elements()? != (self.arrangement.elements_in, self.arrangement.elements_out) {
            return Err(SplitError::bad_input("model", "not the model this was converted from: it has other numbers of inputs or outputs"));
        }
        let samples = arranged_samples(&self.settings.data, &self.arrangement)?;
        if samples.sha256 != self.equivalence.data_sha256 {
            return Err(SplitError::bad_input("data", "not the data of the conversion"));
        }
        let groups = output_groups(&self.settings.outputs, &self.arrangement, samples.train_answers.as_deref().unwrap_or(&[]))?;
        let (metric, value, by_output) = measure(original, &self.arrangement, &|x| self.run(x), &samples, &groups)?;
        (self.equivalence.metric, self.equivalence.value, self.equivalence.by_output) = (metric, value, by_output);
        self.measured_with = Some(self.present());
        let resource = Resource::parse(&self.resource_yaml)?;
        let supply = crate::matching::Supply::from_device_graph(&resource.graph());
        self.rebuild(&resource, &supply, self.settings.halo, self.settings.rate_hz, false)?;
        Ok(value)
    }

    /// Puts a classical solver in place of the small model of part `part`, and gives the new converted model;
    /// `self` is not changed.
    ///
    /// `solver` is one step of the classical solver over all places, as a linear model laid out place by place
    /// (for a problem [`command::problem_step`], with `format` set to the converted model's); the part takes the
    /// rows of its own places. **The interface stays the same**: the part reads the same values of the same
    /// neighbours and gives the same values, in the same number format, at the same rate. A solver of another
    /// form (numbers of values, format), or one that reads a place the part does not receive, stops with
    /// `E_INTERFACE_MISMATCH`. Every other part and the global model keep their files and hashes. The part still
    /// sends its summary; it does not apply the correction ([`Model::classical`]).
    ///
    /// The plan records the part's solver as `classical`. The result is measured again against `original` on the
    /// data set aside of the conversion, and the plan records the new value: `E_TASK_METRIC` if it is below the
    /// conversion's threshold. For a [`Settings::recurrent`] model the stability is examined again
    /// (`E_STABILITY_UNVERIFIED`). The part's load in the plan stays the one it was split with.
    pub fn replace_solver(&self, part: usize, solver: &LinearModel, original: &Original) -> SplitResult<Converted> {
        self.replace_solver_by(part, &Original::Linear(solver.clone()), original)
    }

    /// [`Converted::replace_solver`] by one step of any solver: a linear equation's or airflow's.
    pub fn replace_solver_by(&self, part: usize, solver: &Original, original: &Original) -> SplitResult<Converted> {
        let model = &self.model;
        let (n, ci, co) = (model.len(), model.values_in, model.values_out);
        if part >= model.parts {
            return Err(SplitError::bad_input("part", format!("part {part}; there are {} parts", model.parts)));
        }
        if !self.arrangement.is_even() {
            return Err(SplitError::mode_unsupported("structure-native", "a part is not replaced by a classical solver in a model whose places hold different numbers of elements"));
        }
        if original.elements()? != (self.arrangement.elements_in, self.arrangement.elements_out) {
            return Err(SplitError::bad_input("model", "not the model this was converted from: it has other numbers of inputs or outputs"));
        }
        let form = |inputs: usize, outputs: usize, format: Format| Json::object([("inputs", Json::from(inputs as u64)), ("outputs", Json::from(outputs as u64)), ("format", Json::from(format.name()))]);
        if !matches!(solver, Original::Linear(_) | Original::Air(_)) {
            return Err(SplitError::bad_input("solver", "one step of a solver, not a network"));
        }
        let (inputs, outputs) = solver.elements()?;
        if (inputs, outputs, solver.format()) != (n * ci, n * co, model.format) {
            return Err(SplitError::interface_mismatch(form(n * ci, n * co, model.format), form(inputs, outputs, solver.format())));
        }
        let kept = PlaceGraph { adj: model.neighbors.clone() };
        let mut out = self.clone();
        for i in model.places_of(part) {
            let reads: Vec<usize> = match solver {
                Original::Linear(s) => s.rows[i * co..(i + 1) * co].iter().flatten().map(|&(j, _)| j / ci).collect(),
                Original::Air(s) => s.reads(i).collect(),
                _ => Vec::new(),
            };
            for from in reads {
                if from != i && kept.adj[i].binary_search(&from).is_err() {
                    return Err(SplitError::interface_mismatch(
                        Json::object([("place", Json::from(i as u64)), ("reads", Json::uints(kept.adj[i].iter().map(|&k| k as u64)))]),
                        Json::object([("place", Json::from(i as u64)), ("reads", Json::from(from as u64))]),
                    ));
                }
            }
            let solver = match solver {
                Original::Linear(s) => s,
                Original::Air(s) => {
                    out.model.classical.insert(i, s.weights(i));
                    continue;
                }
                _ => continue,
            };
            let weights = direct::of_place(solver, &model.places, &kept, i, ci, co)
                .ok_or_else(|| SplitError::bad_input("places", format!("two neighbours of place {i} lie in the same direction at the same distance, so their coefficients cannot be told apart")))?;
            out.model.classical.insert(i, Weights::Linear(weights));
            for o in i * co..(i + 1) * co {
                out.model.outside[o] = model.format.round(solver.constant[o]);
            }
        }
        out.plan.parts[part].solver = "classical".to_string();
        let samples = arranged_samples(&self.settings.data, &self.arrangement)?;
        let groups = output_groups(&self.settings.outputs, &self.arrangement, samples.train_answers.as_deref().unwrap_or(&[]))?;
        let (metric, value, by_output) = measure(original, &self.arrangement, &|x| out.run(x), &samples, &groups)?;
        if let Some(wanted) = self.settings.metric_threshold {
            if value.is_nan() || value < wanted.to_f64() {
                return Err(task_metric_error(&metric, value, wanted, self.equivalence.steps));
            }
        }
        out.equivalence.metric = metric;
        out.equivalence.value = value;
        out.equivalence.by_output = by_output;
        out.measured_with = Some(out.present());
        let realtime = stability::is_late(&self.plan.guarantees.stability);
        let allowed = self.settings.allow_unverified;
        // (without `recurrent`: what was known of the model before says nothing about this one)
        let mut record = if self.settings.recurrent { stability::record(&stability::model_gain(&out.model)) } else { crate::plan::Stability::of_network("infer") };
        if realtime {
            record = stability::late(&record, &out.model, allowed);
            stability::require_late(&record, allowed)?;
        } else {
            if self.settings.recurrent {
                stability::require(&record, allowed)?;
            }
            if allowed {
                stability::allow(&mut record);
            }
        }
        out.plan.guarantees.stability = record;
        let resource = Resource::parse(&self.resource_yaml)?;
        let supply = crate::matching::Supply::from_device_graph(&resource.graph());
        out.rebuild(&resource, &supply, self.settings.halo, self.settings.rate_hz, false)?;
        Ok(out)
    }

    /// Lays the weights over a domain of another size: the same shared weights at every place of `places`, split
    /// over `devices` and with neighbours decided as in [`convert`], with the settings of this conversion. Nothing
    /// is trained and no weight changes: every small model's weights file has the hash it had. The global model
    /// is used as it is, because its form does not depend on the number of parts (`size_free`, recorded in the
    /// plan). The values from outside the domain are zero. The measure the plan records is the one reached where
    /// the weights were made ([`Converted::deployed_from_places`] says where); it was not measured on the new
    /// domain, which has no original model here.
    ///
    /// The stability record is this domain's own: worked out again with `recurrent`, and otherwise none.
    ///
    /// `E_BAD_INPUT` when the weights are not shared: weights of single places belong to those places;
    /// `E_STABILITY_UNVERIFIED` when `recurrent` is set, the gain on this domain is above 1 and unverified results are
    /// not allowed.
    pub fn deploy(&self, places: &Places, devices: &DeviceMapInput) -> SplitResult<Converted> {
        if !self.model.classical.is_empty() {
            return Err(SplitError::bad_input("weights", "a part with a classical solver holds coefficients of single places, which cannot be laid over another domain"));
        }
        if !self.model.local.is_shared() {
            return Err(SplitError::bad_input("weights", "weights kept per place cannot be laid over another domain; convert with shared weights"));
        }
        if !self.arrangement.is_plain() {
            return Err(SplitError::mode_unsupported("structure-native", "a model with its own layout of elements, or with elements without a place, is not laid over another domain"));
        }
        let mut settings = self.settings.clone();
        settings.assignment = None;
        let format = self.model.format;
        let values = (self.model.values_in, self.model.values_out);
        let Layout { graph, coupling, part, part_of_place, device_of_part, by_hand, decided, resource } = layout(places, format, devices, &settings, values)?;
        let parts = device_of_part.len();
        let model = Model {
            format,
            places: places.clone(),
            part_of_place,
            parts,
            values_in: values.0,
            values_out: values.1,
            neighbors: decided.place.clone(),
            outside: vec![0.0; places.len() * values.1],
            local: self.model.local.clone(),
            classical: Default::default(),
            rounds: self.model.rounds,
            summary: self.model.summary.clone(),
            global: self.model.global.clone(),
        };
        let mut out = Converted {
            plan: part.plan,
            kind: PlanKind::Distributed,
            conditions: Conditions { device_mapping: false, matching: !by_hand, neighbor_only: false, global_model: false },
            model,
            coupling,
            graph,
            decided,
            device_of_part,
            equivalence: self.equivalence.clone(),
            structure: self.structure.clone(),
            sharing: self.sharing.clone(),
            direct: self.direct,
            global_form: None,
            summary_limit: self.summary_limit,
            artifacts: Vec::new(),
            resource_yaml: resource.to_yaml(),
            degraded: Vec::new(),
            warnings: Vec::new(),
            settings: settings.clone(),
            arrangement: Arrangement::new(None, places.len(), places.len() * values.0, places.len() * values.1, false)?,
            deployed_from_places: Some(self.deployed_from_places.unwrap_or(self.model.len())),
            measured_with: None,
        };
        // a gain belongs to one domain: more places have more neighbours. What was shown for the first domain is not
        // carried over; for a model that runs on its own output it is worked out again, on this one
        if settings.recurrent {
            let record = stability::record(&stability::model_gain(&out.model));
            stability::require(&record, settings.allow_unverified)?;
            out.plan.guarantees.stability = record;
        }
        if settings.allow_unverified {
            stability::allow(&mut out.plan.guarantees.stability);
        }
        out.rebuild(&resource, &part.supply, settings.halo, settings.rate_hz, true)?;
        out.measured_with = Some(out.present());
        Ok(out)
    }

    /// Runs the model as it stands: [`Model::run`], except that the global model reads the summaries of the
    /// parts it reaches only, and the parts it does not reach ([`Converted::degraded`]) get a correction of zero.
    pub fn run(&self, x: &[f64]) -> SplitResult<Run> {
        if self.degraded.is_empty() {
            return self.model.run(x);
        }
        let placed = self.model.len() * self.model.values_in;
        if x.len() != placed + self.model.free().0 {
            return Err(SplitError::bad_input("input", format!("{} values for {} places of {} values each and {} inputs without a place", x.len(), self.model.len(), self.model.values_in, self.model.free().0)));
        }
        let u: Vec<f64> = x.iter().map(|&v| self.model.format.round(v)).collect();
        let summaries = self.model.summaries(&u[..placed]);
        let reached: Vec<usize> = (0..self.model.parts).filter(|p| !self.degraded.contains(p)).collect();
        let mut corrections = vec![0.0; self.model.parts];
        if let Some(g) = &self.model.global {
            let read: Vec<Vec<f64>> = reached.iter().map(|&p| summaries[p].clone()).collect();
            for (&p, c) in reached.iter().zip(g.corrections(self.model.format, &read, &u[placed..])) {
                corrections[p] = c;
            }
            let mut run = self.model.run_with(x, &corrections)?;
            run.free_outputs = g.free_outputs(self.model.format, &read, &u[placed..]);
            return Ok(run);
        }
        self.model.run_with(x, &corrections)
    }

    /// Runs the model on an input in the original model's own order and gives the output in that order
    /// (elements with a place and without).
    pub fn run_original(&self, x: &[f64]) -> SplitResult<Vec<f64>> {
        if x.len() != self.arrangement.elements_in {
            return Err(SplitError::bad_input("input", format!("{} values for a model of {} inputs", x.len(), self.arrangement.elements_in)));
        }
        let run = self.run(&self.arrangement.input(x))?;
        let mut y = run.outputs;
        y.extend(run.free_outputs);
        Ok(self.arrangement.output_back(&y))
    }

    /// The plan as canonical JSON: [`PartitionPlan::json`] (which holds `kind`, `structure_native` with the four
    /// conditions, the measure under `guarantees.equivalence`, and the global model's file and form) with one
    /// more key, `weights`: how the weights are shared and the hash of each part's weights.
    pub fn plan_json(&self) -> String {
        let hash = |name: &str| self.artifacts.iter().find(|(n, _)| n == name).map_or(J::Null, |(_, t)| J::Str(sha256_hex(t.as_bytes())));
        let J::Obj(mut top) = self.plan.json() else { unreachable!("a plan is an object") };
        top.retain(|(k, _)| *k != "weights");
        let at = top.iter().position(|(k, _)| *k == "structure_native").map_or(0, |p| p + 1);
        top.insert(
            at,
            (
                "weights",
                J::Obj(vec![
                    ("shared", J::Bool(self.sharing.shared)),
                    ("reason", J::Str(self.sharing.reason.clone())),
                    ("form", self.sharing.form.clone().map_or(J::Null, J::Str)),
                    ("direct_conversion", J::Bool(self.direct)),
                    ("deployed_from_places", self.deployed_from_places.map_or(J::Null, |n| J::Num(n as u128))),
                    ("sha256", J::Arr(self.sharing.weights_sha256.iter().map(|s| J::Str(s.clone())).collect())),
                    ("layout_sha256", hash(run::LAYOUT)),
                    ("neighbors_sha256", hash("neighbors.json")),
                ]),
            ),
        );
        let mut s = J::Obj(top).text();
        s.push('\n');
        s
    }

    /// Writes `plan.json`, every artifact and `resource.yaml` under `dir`, all of it or nothing.
    pub fn write(&self, dir: impl AsRef<std::path::Path>) -> SplitResult<()> {
        let staged = crate::error::StagedDir::begin(dir)?;
        staged.write("plan.json", self.plan_json().as_bytes())?;
        for (path, text) in &self.artifacts {
            staged.write(path, text.as_bytes())?;
        }
        staged.write("resource.yaml", self.resource_yaml.as_bytes())?;
        staged.commit()
    }
}
