//! The coupling graph: the one form every entry hands to the partitioner (issue #561).
//!
//! A [`CouplingGraph`] has **units** ([`Unit`]: a grid point, a unit of a network, a joint), directed
//! **couplings** ([`Coupling`]: "`dst`'s next step needs `src`'s value") and **fields** ([`Field`]: units of one
//! kind, with how far one step reaches). The partitioner sees this graph and the device map, never the entry the
//! graph came from (a built-in solver, a [`crate::exec::VertexModel`], a dense network, a body's joint tree).
//!
//! It extends the crate's first form, [`crate::Problem`] with [`crate::Vertex`]: [`CouplingGraph::to_problem`]
//! gives that form back (the same vertices and inputs), so the cost model ([`crate::evaluate`]), the checks and
//! the executors keep working on any coupling graph; [`CouplingGraph::from_problem`] goes the other way.
//!
//! Every number a split is decided on is an integer or an exact [`Rational`]. A graph is kept in one order
//! whatever order its parts were given in: units by `id`, couplings by `(src, dst)`, fields by `id`. So two graphs
//! with the same content are equal, serialise to the same bytes and have the same hash ([`crate::dcg`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub use crate::rational::Rational;
use crate::{Problem, Vertex};

/// A unit's number: unique in the graph, counted from 0 without gaps.
pub type UnitId = u64;
/// A field's number.
pub type FieldId = u32;
/// A constraint group's number.
pub type GroupId = u64;

/// A unit of work and state: the graph's vertex.
#[derive(Clone, Debug, PartialEq)]
pub struct Unit {
    pub id: UnitId,
    /// The field it belongs to.
    pub field: FieldId,
    /// Floating-point operations per step (an estimate).
    pub compute: u64,
    /// Bytes it needs: state, weights and work space.
    pub memory: u64,
    /// How often it is updated, per second.
    pub rate_hz: Rational,
    /// The device it must be on (its `id` in the device map), for a unit wired to a sensor or an actuator.
    pub pin: Option<String>,
    /// Where it is in space, in metres.
    pub pos: Option<[f64; 3]>,
    /// Its constraint group: units of one group go to the same part.
    pub group: Option<GroupId>,
    /// The kind of sensor whose readings this unit's computation uses directly.
    pub sensor: Option<String>,
    /// The zone the unit is in (a room's name, as in the device map's `zone`): a unit with a sensor and a zone
    /// goes to a device of that zone.
    pub zone: Option<String>,
    /// What the device that runs the unit must have besides sensors: the name of a runtime (`onnxruntime` for a
    /// part of a model that ONNX Runtime runs, [`crate::fallback`]). A required rule of the split, like `sensor`.
    /// Written to a `.dcg` file only when set.
    pub requires: Option<String>,
}

impl Unit {
    /// A unit with the required attributes and none of the optional ones.
    pub fn new(id: UnitId, field: FieldId, compute: u64, memory: u64, rate_hz: Rational) -> Unit {
        Unit { id, field, compute, memory, rate_hz, pin: None, pos: None, group: None, sensor: None, zone: None, requires: None }
    }
}

/// What a coupling carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// A flux: a quantity that passes the boundary per unit time (cut it and the interface carries one shared flux).
    Flux,
    /// A constraint: a condition that must always hold (never cut).
    Constraint,
    /// Information: a value read by the other side.
    Info,
}

impl Kind {
    /// The lower-case name used in files: `flux`, `constraint`, `info`.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Flux => "flux",
            Kind::Constraint => "constraint",
            Kind::Info => "info",
        }
    }

    pub fn from_name(s: &str) -> Option<Kind> {
        match s {
            "flux" => Some(Kind::Flux),
            "constraint" => Some(Kind::Constraint),
            "info" => Some(Kind::Info),
            _ => None,
        }
    }
}

/// How long a coupling takes to matter, in seconds: smaller is faster. `Inf` for one that never does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Timescale {
    /// A positive number of seconds.
    Seconds(Rational),
    Inf,
}

impl PartialOrd for Timescale {
    fn partial_cmp(&self, o: &Timescale) -> Option<core::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Timescale {
    fn cmp(&self, o: &Timescale) -> core::cmp::Ordering {
        use core::cmp::Ordering::*;
        match (self, o) {
            (Timescale::Seconds(a), Timescale::Seconds(b)) => a.cmp(b),
            (Timescale::Seconds(_), Timescale::Inf) => Less,
            (Timescale::Inf, Timescale::Seconds(_)) => Greater,
            (Timescale::Inf, Timescale::Inf) => Equal,
        }
    }
}

/// A dependency: computing `dst` needs the value of `src`. Directed; a dependency both ways is two couplings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Coupling {
    pub src: UnitId,
    pub dst: UnitId,
    /// The strength's base value: what the equation's form gives (for example `alpha dt / dx^2` with the
    /// reference coefficient). The strength is [`Coupling::strength`] `= base * factor`.
    pub base: Rational,
    /// The coefficient's multiplier at this place (1 where the coefficient is the reference one, and for graphs
    /// that do not come from an equation template).
    pub factor: Rational,
    /// How long the coupling takes to matter.
    pub timescale_s: Timescale,
    pub kind: Kind,
    /// Bytes sent per exchange.
    pub bytes: u64,
    /// The coupling carries a sensor's raw data (never cut: both ends stay on one device).
    pub raw: bool,
    /// How many units away `src` is from `dst` along the field's structure (1 for a neighbour, 2 for the far point
    /// of a wide stencil). The halo an interface needs is the largest span among the couplings that cross it.
    pub span: u32,
}

/// Couplings in a compact form: reads as a list of [`Coupling`]s by value.
pub type CouplingList = crate::pair_list::PairList<Coupling>;

impl crate::pair_list::Pair for Coupling {
    fn ends(&self) -> (usize, usize) {
        (self.src as usize, self.dst as usize)
    }

    fn with_ends(self, src: usize, dst: usize) -> Coupling {
        Coupling { src: src as UnitId, dst: dst as UnitId, ..self }
    }
}

impl Coupling {
    /// A coupling of strength `strength` (factor 1), not raw, span 1.
    pub fn new(src: UnitId, dst: UnitId, strength: Rational, timescale_s: Timescale, kind: Kind, bytes: u64) -> Coupling {
        Coupling { src, dst, base: strength, factor: Rational::ONE, timescale_s, kind, bytes, raw: false, span: 1 }
    }

    /// The coupling's strength, `|d dst / d src|` of one step: `base * factor`. [`CouplingGraph::new`] has checked
    /// that the product fits.
    pub fn strength(&self) -> Rational {
        self.base.checked_mul(self.factor).expect("checked by CouplingGraph::new")
    }
}

/// How far one step of a field's computation reaches. It is about what one step reads, not about the equation's
/// mathematical type: an explicit heat step reads its neighbours only, so it is `Finite { hops: 1 }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    /// One step affects units at most `hops` away.
    Finite { hops: u32 },
    /// One step affects everything, but little beyond the distance `length` (in units of the field's spacing).
    Decaying { length: Rational },
    /// One step affects everything (a Poisson equation for the pressure, a static balance).
    Global,
}

/// How one step of a field is solved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Solve {
    /// One exchange per step.
    #[default]
    Explicit,
    /// Exchanges repeat within a step until the values converge.
    Iterative,
}

impl Solve {
    pub fn name(self) -> &'static str {
        match self {
            Solve::Explicit => "explicit",
            Solve::Iterative => "iterative",
        }
    }

    pub fn from_name(s: &str) -> Option<Solve> {
        match s {
            "explicit" => Some(Solve::Explicit),
            "iterative" => Some(Solve::Iterative),
            _ => None,
        }
    }
}

/// What a field's run sends over an interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum ExchangeForm {
    /// Each side sends the values the other side reads.
    #[default]
    Values,
    /// Across a cut face the owner (the lower-numbered part) sends one flux and gets the other side's value (the
    /// built-in heat, wave and vibration runs).
    Flux,
}

impl ExchangeForm {
    pub fn name(self) -> &'static str {
        match self {
            ExchangeForm::Values => "values",
            ExchangeForm::Flux => "flux",
        }
    }

    pub fn from_name(s: &str) -> Option<ExchangeForm> {
        match s {
            "values" => Some(ExchangeForm::Values),
            "flux" => Some(ExchangeForm::Flux),
            _ => None,
        }
    }
}

/// What a field is in a split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum FieldRole {
    /// Its units are split over the devices.
    #[default]
    Local,
    /// Its units are the global component: they go to one device together and are not part of the balance.
    Global,
}

impl FieldRole {
    pub fn name(self) -> &'static str {
        match self {
            FieldRole::Local => "local",
            FieldRole::Global => "global",
        }
    }

    pub fn from_name(s: &str) -> Option<FieldRole> {
        match s {
            "local" => Some(FieldRole::Local),
            "global" => Some(FieldRole::Global),
            _ => None,
        }
    }
}

/// Units of one kind of quantity: a temperature field, a pressure field, a layer's outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    pub id: FieldId,
    pub reach: Reach,
    /// How one step is solved (decides how often an interface exchanges within a step).
    pub solve: Solve,
    /// The conserved quantity's name, if the field has one (`"heat"`).
    pub conserved: Option<String>,
    /// A name to show to a person. It is **not** part of the graph's content: it does not enter the canonical
    /// bytes or the hash, and nothing may be decided on it.
    pub label: String,
    /// What the field's run sends over an interface. A plan counts an interface's bytes by it and records it as
    /// `exchange.form`, so it is part of the graph's content (canonical bytes and hash): the same graph always
    /// gives the same plan. A graph given without it means `Values`.
    pub form: ExchangeForm,
    /// Whether the field's units are split (`Local`) or are the global component (`Global`). Part of the graph's
    /// content.
    pub role: FieldRole,
}

impl Field {
    pub fn new(id: FieldId, reach: Reach) -> Field {
        Field { id, reach, solve: Solve::Explicit, conserved: None, label: String::new(), form: ExchangeForm::Values, role: FieldRole::Local }
    }
}

/// Why a set of units, couplings and fields is not a coupling graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphError {
    /// The error code of the maintainer's error contract: always `E_BAD_INPUT` here.
    pub code: &'static str,
    /// Where: for example `units[3]`, `couplings[(2,5)]`, `line 7`.
    pub place: String,
    pub reason: String,
}

impl GraphError {
    pub(crate) fn new(place: impl Into<String>, reason: impl Into<String>) -> GraphError {
        GraphError { code: "E_BAD_INPUT", place: place.into(), reason: reason.into() }
    }
}

impl core::fmt::Display for GraphError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}: {}", self.place, self.reason)
    }
}

/// Weights that several units use (a convolution's kernel): a part keeps them once if one of its units is in the
/// list. They are not in the units' own [`Unit::memory`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedWeights {
    pub bytes: u64,
    /// The units that use them, as inclusive ranges in increasing order that do not touch each other.
    pub units: Vec<(UnitId, UnitId)>,
}

/// Units given in increasing order without repeats, as inclusive ranges that do not touch.
fn ranges_of(units: impl IntoIterator<Item = UnitId>) -> Vec<(UnitId, UnitId)> {
    let mut ranges: Vec<(UnitId, UnitId)> = Vec::new();
    for u in units {
        match ranges.last_mut() {
            Some(r) if r.1 + 1 == u => r.1 = u,
            _ => ranges.push((u, u)),
        }
    }
    // there may be millions of these lists, most with one range
    ranges.shrink_to_fit();
    ranges
}

/// Whether the ranges are at least one, of units below `n`, increasing and not touching.
fn are_ranges(ranges: &[(UnitId, UnitId)], n: u64) -> bool {
    !ranges.is_empty() && ranges.iter().all(|&(a, b)| a <= b && b < n) && ranges.windows(2).all(|r| r[0].1 + 1 < r[1].0)
}

const RANGES: &str = "the units must be ranges of existing units, first no larger than last, increasing and not touching";

impl SharedWeights {
    /// From the units themselves, in increasing order without repeats.
    pub fn of_units(bytes: u64, units: impl IntoIterator<Item = UnitId>) -> SharedWeights {
        SharedWeights { bytes, units: ranges_of(units) }
    }
}

/// Some of the values one unit sends: those that exactly these units read. Needed for a unit that holds several
/// values of which its readers read different ones (`x` and an element-by-element result of `x`): the couplings
/// alone say how much each reader reads, not whether two readers read the same.
///
/// The entries of one unit divide what it sends: each value is in exactly one entry, whose readers are all the units
/// that read it. A part is sent the sum of the entries that have a reader in it, each once. A unit without entries
/// sends a part the largest of its couplings into it, which is right when of any two readers one reads everything
/// the other reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sends {
    pub src: UnitId,
    pub bytes: u64,
    /// The units that read these values, as inclusive ranges in increasing order that do not touch each other.
    pub readers: Vec<(UnitId, UnitId)>,
    /// How many of `bytes` only pass through: the receiver adds them to what it already holds, or replaces it with
    /// them, on arrival (the gradient terms and the updated numbers of a training step). It needs room for the
    /// largest message of such bytes from one unit, or for one piece of it ([`crate::matching::PASSING_PIECE`]), not
    /// for all of them.
    pub passing: u64,
    /// How many of `bytes` go the other way: every part with a reader sends them once to the part of `src`, however many
    /// readers it has (the sums of gradient terms of a training step, [`crate::opcoupling::Sums`]). The couplings from
    /// `src` count them too, so a coupling's bytes are what the two units' parts exchange.
    pub returned: u64,
}

impl Sends {
    /// From the readers themselves, in increasing order without repeats.
    pub fn of_units(src: UnitId, bytes: u64, readers: impl IntoIterator<Item = UnitId>) -> Sends {
        Sends { src, bytes, readers: ranges_of(readers), passing: 0, returned: 0 }
    }

    /// The entry with `passing` of its bytes only passing through.
    pub fn with_passing(self, passing: u64) -> Sends {
        Sends { passing, ..self }
    }

    /// The entry with `returned` of its bytes going the other way.
    pub fn with_returned(self, returned: u64) -> Sends {
        Sends { returned, ..self }
    }

    /// Whether `u` reads these values.
    pub fn read_by(&self, u: UnitId) -> bool {
        let after = self.readers.partition_point(|r| r.0 <= u);
        after > 0 && u <= self.readers[after - 1].1
    }
}

/// The fields and units of a graph in order of their numbers, checked.
fn check_parts(mut fields: Vec<Field>, mut units: Vec<Unit>) -> Result<(Vec<Field>, Vec<Unit>), GraphError> {
    fields.sort_by_key(|f| f.id);
    for w in fields.windows(2) {
        if w[0].id == w[1].id {
            return Err(GraphError::new(format!("fields[{}]", w[0].id), "the field id is used twice"));
        }
    }
    for f in &fields {
        match f.reach {
            Reach::Finite { hops: 0 } => {
                return Err(GraphError::new(format!("fields[{}]", f.id), "a finite reach needs at least 1 hop"))
            }
            Reach::Decaying { length } if length.is_zero() => {
                return Err(GraphError::new(format!("fields[{}]", f.id), "a decaying reach needs a positive length"))
            }
            _ => {}
        }
    }
    // (units mostly come in order: sorting would take as much memory again)
    if !units.is_sorted_by_key(|u| u.id) {
        units.sort_by_key(|u| u.id);
    }
    for (i, u) in units.iter().enumerate() {
        let place = || format!("units[{}]", u.id);
        if u.id != i as u64 {
            return Err(GraphError::new(place(), format!("unit ids must be 0..{} without gaps or repeats", units.len())));
        }
        if fields.binary_search_by_key(&u.field, |f| f.id).is_err() {
            return Err(GraphError::new(place(), format!("field {} is not in the graph", u.field)));
        }
        if u.rate_hz.is_zero() {
            return Err(GraphError::new(place(), "rate_hz must be positive"));
        }
        if let Some(p) = u.pos {
            if p.iter().any(|x| !x.is_finite()) {
                return Err(GraphError::new(place(), "pos must be finite"));
            }
        }
    }
    Ok((fields, units))
}

/// What is wrong with what a coupling says, whatever units it joins.
fn said_wrong(c: &Coupling) -> Option<&'static str> {
    if c.base.checked_mul(c.factor).is_none() {
        Some("base * factor does not fit in an exact rational")
    } else if c.timescale_s == Timescale::Seconds(Rational::ZERO) {
        Some("timescale_s must be positive")
    } else if c.span == 0 {
        Some("span must be at least 1")
    } else {
        None
    }
}

/// The first error among couplings in order of (src, dst), for a graph of `n` units.
fn check_couplings(n: usize, couplings: &mut dyn Iterator<Item = Coupling>) -> Result<(), GraphError> {
    let mut before = None;
    for c in couplings {
        let wrong = if c.src >= n as u64 || c.dst >= n as u64 {
            Some("an end is not a unit of the graph")
        } else if c.src == c.dst {
            Some("a coupling joins a unit to itself")
        } else if before == Some((c.src, c.dst)) {
            Some("the pair (src, dst) is given twice")
        } else {
            said_wrong(&c)
        };
        if let Some(reason) = wrong {
            return Err(GraphError::new(format!("couplings[({},{})]", c.src, c.dst), reason));
        }
        before = Some((c.src, c.dst));
    }
    Ok(())
}

/// The numbers of a model that its units read, named by their content: two models of the same form with different
/// weights have graphs of different hashes also where the couplings hold only the sum of the weights' magnitudes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredNumbers {
    pub count: u64,
    pub dtype: crate::num::Format,
    /// The SHA-256 of the numbers in the model's order, each in `dtype`, little-endian, as 64 hexadecimal digits.
    pub sha256: String,
}

/// Values of a unit that a run holds only for a time: from position `first` to position `last`, both included. A
/// position is an operator's place in the order in which the run computes them; `first` is that of the operator that
/// makes the values (0 for what is given to the model), `last` that of their last reader anywhere (the last
/// position of all for the model's outputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub unit: UnitId,
    pub bytes: u64,
    pub first: u32,
    pub last: u32,
}

/// A global model that is no unit of the graph: every part sends it some numbers and gets some back (a sum over all
/// parts that everybody needs, for example). What is computed from them is up to the program that runs the plan. It is
/// on one device, whatever the division, and the parts' numbers go to nobody else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reduction {
    /// Numbers from every part, and numbers back to every part.
    pub up: u64,
    pub down: u64,
    /// Bytes of one number.
    pub bytes: u64,
    /// Steps between two exchanges.
    pub every: u64,
}

/// Data a unit reads at every update that a device of the map makes: what the device's own sensor says about the
/// unit's place, already worked out there (occupied or free, not the sensor's reading). If another device computes
/// the unit, the data go there over the network; the reading itself stays where the sensor is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delivery {
    pub unit: UnitId,
    /// The device whose sensor sees the unit's place, by its identifier in the device map.
    pub device: String,
    /// Bytes per update of the unit.
    pub bytes: u64,
}

/// The coupling graph. Build it with [`CouplingGraph::new`]; it is then immutable and in canonical order.
#[derive(Clone, Debug)]
pub struct CouplingGraph {
    fields: Vec<Field>,
    units: Vec<Unit>,
    couplings: CouplingList,
    /// `out_start[u]..out_start[u + 1]`: the couplings out of `u` (couplings are sorted by `(src, dst)`).
    out_start: Vec<usize>,
    /// Coupling indices sorted by `(dst, src)`, and `in_start[u]..in_start[u + 1]` into it.
    in_order: Vec<u32>,
    in_start: Vec<usize>,
    /// Couplings held as blocks ([`crate::blocks::Block`]), sorted by `(dst_first, src_first)`. Empty unless the
    /// graph was made with [`CouplingGraph::with_blocks`].
    blocks: Vec<crate::blocks::Block>,
    /// Weights that several units use, sorted. Empty unless set with [`CouplingGraph::with_shared`].
    shared: Vec<SharedWeights>,
    /// What the units that hold several values send, sorted. Empty unless set with [`CouplingGraph::with_sends`].
    sends: Vec<Sends>,
    /// Values that are held only for a time, sorted. Empty unless set with [`CouplingGraph::with_held`].
    held: Vec<Held>,
    /// What devices' sensors say about the units' places, sorted. Empty unless set with
    /// [`CouplingGraph::with_deliveries`].
    deliveries: Vec<Delivery>,
    /// A global model that is no unit. `None` unless set with [`CouplingGraph::with_reduction`].
    reduction: Option<Reduction>,
    /// The stored numbers the units read, in the order of the model. Empty unless set with
    /// [`CouplingGraph::with_weights`].
    weights: Vec<StoredNumbers>,
}

impl PartialEq for CouplingGraph {
    /// Equal content, labels included (the hash ignores labels; see [`crate::dcg`]).
    fn eq(&self, o: &CouplingGraph) -> bool {
        self.fields == o.fields && self.units == o.units && self.couplings == o.couplings && self.blocks == o.blocks && self.shared == o.shared && self.sends == o.sends && self.held == o.held && self.deliveries == o.deliveries && self.reduction == o.reduction && self.weights == o.weights
    }
}

impl CouplingGraph {
    /// Makes a graph from its parts, given in any order. Checks that unit ids are `0..n` without gaps or repeats,
    /// that every unit's field and every coupling's ends exist, that no coupling joins a unit to itself or repeats
    /// a `(src, dst)` pair, that rates and time scales are positive, positions finite, spans at least 1, and that
    /// every strength (`base * factor`) fits.
    pub fn new(fields: Vec<Field>, units: Vec<Unit>, mut couplings: Vec<Coupling>) -> Result<CouplingGraph, GraphError> {
        let n = units.len() as u64;
        if couplings.iter().any(|c| c.src >= n || c.dst >= n) {
            // an end outside the graph cannot be held in the compact form: the errors are looked for here, in the
            // order in which they are reported
            check_parts(fields, units)?;
            couplings.sort_by_key(|c| (c.src, c.dst));
            check_couplings(n as usize, &mut couplings.iter().copied())?;
            unreachable!("an end is outside the graph");
        }
        CouplingGraph::from_list(fields, units, couplings.into())
    }

    /// [`CouplingGraph::new`] from couplings in the compact form, for a caller that makes many: the written-out list
    /// need not exist.
    pub fn from_list(fields: Vec<Field>, units: Vec<Unit>, mut couplings: CouplingList) -> Result<CouplingGraph, GraphError> {
        let (fields, units) = check_parts(fields, units)?;
        let n = units.len();
        couplings.sort();
        // what is said once is looked at once; the whole list only to find the coupling an error is about
        let sound = couplings.said().iter().all(|c| said_wrong(c).is_none())
            && (0..couplings.len()).all(|i| {
                let (src, dst) = (couplings.src(i), couplings.dst(i));
                src < n && dst < n && src != dst && (i == 0 || (couplings.src(i - 1), couplings.dst(i - 1)) != (src, dst))
            });
        if !sound {
            check_couplings(n, &mut couplings.iter())?;
        }
        let mut out_start = vec![0usize; n + 1];
        let mut in_start = vec![0usize; n + 1];
        for i in 0..couplings.len() {
            out_start[couplings.src(i) + 1] += 1;
            in_start[couplings.dst(i) + 1] += 1;
        }
        for u in 0..n {
            out_start[u + 1] += out_start[u];
            in_start[u + 1] += in_start[u];
        }
        // by (dst, src): the list is in order of src, so filing it by dst keeps that order
        let mut next = in_start.clone();
        let mut in_order = vec![0u32; couplings.len()];
        for i in 0..couplings.len() {
            let at = &mut next[couplings.dst(i)];
            in_order[*at] = i as u32;
            *at += 1;
        }
        Ok(CouplingGraph { fields, units, couplings, out_start, in_order, in_start, blocks: Vec::new(), shared: Vec::new(), sends: Vec::new(), held: Vec::new(), deliveries: Vec::new(), reduction: None, weights: Vec::new() })
    }

    /// [`CouplingGraph::new`] with couplings held as blocks besides the single ones: a block stands for every
    /// coupling from its range of sending units to its range of receiving units ([`crate::blocks::Block`]).
    /// Checks that every block's ranges are units of the graph, that it has one sum per receiving unit, that no
    /// two blocks share a pair of units and that no single coupling repeats a pair a block covers.
    ///
    /// [`CouplingGraph::couplings`], [`CouplingGraph::out_edges`], [`CouplingGraph::in_edges`] and the methods
    /// built on them see the single couplings only; [`CouplingGraph::blocks`] gives the blocks. Code that works
    /// edge by edge writes a block out with [`crate::blocks::Block::couplings`] first.
    pub fn with_blocks(fields: Vec<Field>, units: Vec<Unit>, couplings: Vec<Coupling>, mut blocks: Vec<crate::blocks::Block>) -> Result<CouplingGraph, GraphError> {
        let mut g = CouplingGraph::new(fields, units, couplings)?;
        let n = g.units.len() as u64;
        blocks.sort_by_key(|b| (b.dst_first, b.src_first));
        for (i, b) in blocks.iter().enumerate() {
            let place = || format!("blocks[{i}]");
            let inside = |first: u64, count: u64| count > 0 && first.checked_add(count).is_some_and(|end| end <= n);
            if !inside(b.src_first, b.src_count) || !inside(b.dst_first, b.dst_count) {
                return Err(GraphError::new(place(), "a range of the block is empty or names a unit that does not exist"));
            }
            if b.src_first < b.dst_first + b.dst_count && b.dst_first < b.src_first + b.src_count {
                return Err(GraphError::new(place(), "the sending and the receiving range overlap"));
            }
            if let Err(why) = b.check_shape() {
                return Err(GraphError::new(place(), why));
            }
            if b.timescale_s == Timescale::Seconds(Rational::ZERO) {
                return Err(GraphError::new(place(), "timescale_s must be positive"));
            }
            for (j, o) in blocks.iter().enumerate().take(i) {
                let ranges_meet = |a1: u64, c1: u64, a2: u64, c2: u64| a1 < a2 + c2 && a2 < a1 + c1;
                if ranges_meet(b.src_first, b.src_count, o.src_first, o.src_count) && ranges_meet(b.dst_first, b.dst_count, o.dst_first, o.dst_count) {
                    return Err(GraphError::new(place(), format!("the block shares a pair of units with blocks[{j}]")));
                }
            }
        }
        if let Some(c) = g.couplings.iter().find(|c| blocks.iter().any(|b| b.covers(c.src, c.dst))) {
            return Err(GraphError::new(format!("couplings[({},{})]", c.src, c.dst), "the pair is already one of a block's couplings"));
        }
        g.blocks = blocks;
        Ok(g)
    }

    /// The graph with weights that several units use, in any order. Each needs at least one byte and one unit, and
    /// ranges of existing units that increase and do not touch.
    pub fn with_shared(mut self, mut shared: Vec<SharedWeights>) -> Result<CouplingGraph, GraphError> {
        shared.sort_by(|a, b| a.units.cmp(&b.units).then(a.bytes.cmp(&b.bytes)));
        let n = self.units.len() as u64;
        for (i, w) in shared.iter().enumerate() {
            let place = || format!("shared[{i}]");
            if w.bytes == 0 || w.units.is_empty() {
                return Err(GraphError::new(place(), "shared weights need at least one byte and one unit"));
            }
            if !are_ranges(&w.units, n) {
                return Err(GraphError::new(place(), RANGES));
            }
        }
        self.shared = shared;
        Ok(self)
    }

    /// The same graph with other couplings and other entries of what units send; nothing else is copied.
    #[cfg(feature = "std")]
    pub(crate) fn with_couplings(self, couplings: CouplingList, sends: Vec<Sends>) -> Result<CouplingGraph, GraphError> {
        let CouplingGraph { fields, units, couplings: before, shared, held, deliveries, reduction, weights, .. } = self;
        drop(before);
        let g = CouplingGraph::from_list(fields, units, couplings)?;
        // (these name units only, and the units are the same)
        CouplingGraph { shared, held, deliveries, reduction, weights, ..g }.with_sends(sends)
    }

    /// Changes the memory of every unit.
    #[cfg(feature = "std")]
    pub(crate) fn edit_memory(&mut self, memory: impl Fn(&Unit) -> u64) {
        for u in self.units.iter_mut() {
            u.memory = memory(u);
        }
    }

    /// The weights that several units use, sorted by their units.
    pub fn shared(&self) -> &[SharedWeights] {
        &self.shared
    }

    /// The graph with what its units of several values send, in any order: for a listed unit all its entries
    /// ([`Sends`]). Checked: every entry has bytes, readers that are ranges of existing units, and readers unlike
    /// those of the unit's other entries; every reader has a coupling from the unit, single or in a block; every single
    /// coupling out of a listed unit carries the bytes of the entries its receiver reads.
    pub fn with_sends(mut self, mut sends: Vec<Sends>) -> Result<CouplingGraph, GraphError> {
        sends.sort_by(|a, b| a.src.cmp(&b.src).then_with(|| a.readers.cmp(&b.readers)));
        let n = self.units.len() as u64;
        for (i, e) in sends.iter().enumerate() {
            let wrong = |reason: &str| Err(GraphError::new(format!("sends[{i}]"), reason));
            if e.src >= n || e.bytes == 0 {
                return wrong("an entry needs an existing sending unit and at least one byte");
            }
            if !are_ranges(&e.readers, n) {
                return wrong(RANGES);
            }
            if e.passing > e.bytes {
                return wrong("more bytes pass through than are sent");
            }
            if e.returned > e.bytes {
                return wrong("more bytes go the other way than are exchanged");
            }
            if i > 0 && (sends[i - 1].src, &sends[i - 1].readers) == (e.src, &e.readers) {
                return wrong("two entries of one unit have the same readers: they are one entry");
            }
            let coupled = |u: UnitId| self.couplings.find(e.src as usize, u as usize).is_some() || self.blocks.iter().any(|b| b.covers(e.src, u));
            if !e.readers.iter().all(|&(a, b)| (a..=b).all(coupled)) {
                return wrong("a reader has no coupling from the sending unit");
            }
        }
        // what each unit reads of the sender looked at: filled from the entries, emptied again after each sender
        let mut reads = vec![0u64; self.units.len()];
        for of_unit in sends.chunk_by(|a, b| a.src == b.src) {
            let readers = || of_unit.iter().flat_map(|e| e.readers.iter().flat_map(|&(a, b)| a..=b).map(|u| (u as usize, e.bytes)));
            readers().for_each(|(u, bytes)| reads[u] += bytes);
            for c in self.out_edges(of_unit[0].src) {
                let read = reads[c.dst as usize];
                if read != c.bytes {
                    return Err(GraphError::new(format!("couplings[({},{})]", c.src, c.dst), format!("it carries {} bytes and the entries of what unit {} sends give it {read}", c.bytes, c.src)));
                }
            }
            readers().for_each(|(u, _)| reads[u] = 0);
        }
        self.sends = sends;
        Ok(self)
    }

    /// What the units that hold several values send, sorted by the sending unit and then the readers.
    pub fn sends(&self) -> &[Sends] {
        &self.sends
    }

    /// The graph with values that are held only for a time, in any order ([`Held`]). They are in no unit's `memory`.
    /// Checked: existing units, at least one byte, the last position not before the first; rows of one unit over
    /// the same positions are one row.
    pub fn with_held(mut self, mut held: Vec<Held>) -> Result<CouplingGraph, GraphError> {
        held.sort_unstable_by_key(|h| (h.unit, h.first, h.last));
        for (i, h) in held.iter().enumerate() {
            let wrong = |reason: &str| Err(GraphError::new(format!("held[{i}]"), reason));
            if h.unit >= self.units.len() as u64 || h.bytes == 0 {
                return wrong("a row needs an existing unit and at least one byte");
            }
            if h.first > h.last || h.last == u32::MAX {
                return wrong("the last position is not before the first, and below 4294967295");
            }
            if i > 0 && (held[i - 1].unit, held[i - 1].first, held[i - 1].last) == (h.unit, h.first, h.last) {
                return wrong("two rows of one unit over the same positions: they are one row");
            }
        }
        self.held = held;
        Ok(self)
    }

    /// The graph with a global model that is no unit ([`Reduction`]). Checked: every number above zero (a part may get
    /// nothing back), and no field that is the global component already: there is one global model.
    pub fn with_reduction(mut self, reduction: Option<Reduction>) -> Result<CouplingGraph, GraphError> {
        if let Some(r) = reduction {
            if r.up == 0 || r.bytes == 0 || r.every == 0 {
                return Err(GraphError::new("reduction", "\"up\", \"bytes\" and \"every\" are at least 1"));
            }
            if !self.global_fields().is_empty() {
                return Err(GraphError::new("reduction", "the graph has a field of the role \"global\" already, and there is one global model"));
            }
        }
        self.reduction = reduction;
        Ok(self)
    }

    /// The global model that is no unit, if the graph has one.
    pub fn reduction(&self) -> Option<Reduction> {
        self.reduction
    }

    /// The graph with what devices' sensors say about its units' places, in any order ([`Delivery`]). Checked:
    /// existing units, at least one byte, a device's name, and one entry for a unit and a device. Whether a device of
    /// that name exists is checked against the device map, when the graph is divided.
    pub fn with_deliveries(mut self, mut deliveries: Vec<Delivery>) -> Result<CouplingGraph, GraphError> {
        deliveries.sort_unstable_by(|x, y| (x.unit, &x.device).cmp(&(y.unit, &y.device)));
        for (i, d) in deliveries.iter().enumerate() {
            let wrong = |reason: &str| Err(GraphError::new(format!("deliveries[{i}]"), reason));
            if d.unit >= self.units.len() as u64 || d.bytes == 0 || d.device.is_empty() {
                return wrong("an entry needs an existing unit, a device and at least one byte");
            }
            if i > 0 && (deliveries[i - 1].unit, &deliveries[i - 1].device) == (d.unit, &d.device) {
                return wrong("two entries for one unit and one device: they are one entry");
            }
        }
        self.deliveries = deliveries;
        Ok(self)
    }

    /// What devices' sensors say about the units' places, by `(unit, device)`.
    pub fn deliveries(&self) -> &[Delivery] {
        &self.deliveries
    }

    /// The graph with the stored numbers its units read, in the order of the model ([`StoredNumbers`]). They are part
    /// of the content hash and of nothing else. Checked: at least one number, and a hash of 64 hexadecimal digits.
    pub fn with_weights(mut self, weights: Vec<StoredNumbers>) -> Result<CouplingGraph, GraphError> {
        for (i, w) in weights.iter().enumerate() {
            if w.count == 0 || w.sha256.len() != 64 || !w.sha256.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
                return Err(GraphError::new(format!("weights[{i}]"), "an entry needs at least one number and a SHA-256 of 64 hexadecimal digits in lower case"));
            }
        }
        self.weights = weights;
        Ok(self)
    }

    /// The stored numbers the units read.
    pub fn weights(&self) -> &[StoredNumbers] {
        &self.weights
    }

    /// The values that are held only for a time, by `(unit, first, last)`.
    pub fn held(&self) -> &[Held] {
        &self.held
    }

    /// The couplings held as blocks, sorted by `(dst_first, src_first)`.
    pub fn blocks(&self) -> &[crate::blocks::Block] {
        &self.blocks
    }

    /// The fields, by `id`.
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    pub fn field(&self, id: FieldId) -> Option<&Field> {
        self.fields.binary_search_by_key(&id, |f| f.id).ok().map(|i| &self.fields[i])
    }

    /// The field of unit `u`.
    pub fn field_of(&self, u: UnitId) -> &Field {
        self.field(self.units[u as usize].field).expect("checked by new")
    }

    /// The units, by `id` (`units()[i].id == i`).
    pub fn units(&self) -> &[Unit] {
        &self.units
    }

    pub fn unit(&self, u: UnitId) -> &Unit {
        &self.units[u as usize]
    }

    /// The couplings, by `(src, dst)`.
    pub fn couplings(&self) -> &CouplingList {
        &self.couplings
    }

    pub fn len(&self) -> usize {
        self.units.len()
    }

    pub fn is_empty(&self) -> bool {
        self.units.is_empty()
    }

    /// The couplings out of `u` (those with `src == u`), by `dst`.
    pub fn out_edges(&self, u: UnitId) -> impl Iterator<Item = Coupling> + Clone + '_ {
        (self.out_start[u as usize]..self.out_start[u as usize + 1]).map(move |i| self.couplings.get(i))
    }

    /// The couplings into `u` (those with `dst == u`: what `u` needs), by `src`.
    pub fn in_edges(&self, u: UnitId) -> impl Iterator<Item = Coupling> + '_ {
        self.in_order[self.in_start[u as usize]..self.in_start[u as usize + 1]].iter().map(move |&i| self.couplings.get(i as usize))
    }

    /// The coupling `src -> dst`, if there is one.
    pub fn coupling(&self, src: UnitId, dst: UnitId) -> Option<Coupling> {
        self.couplings.find(src as usize, dst as usize).map(|i| self.couplings.get(i))
    }

    /// The units of field `id`, in increasing order.
    pub fn units_of(&self, id: FieldId) -> Vec<UnitId> {
        self.units.iter().filter(|u| u.field == id).map(|u| u.id).collect()
    }

    /// The constraint groups: for each group, its units in increasing order.
    pub fn groups(&self) -> BTreeMap<GroupId, Vec<UnitId>> {
        let mut out: BTreeMap<GroupId, Vec<UnitId>> = BTreeMap::new();
        for u in &self.units {
            if let Some(g) = u.group {
                out.entry(g).or_default().push(u.id);
            }
        }
        out
    }

    /// The pinned units with their devices, in increasing order of unit.
    pub fn pins(&self) -> Vec<(UnitId, &str)> {
        self.units.iter().filter_map(|u| u.pin.as_deref().map(|p| (u.id, p))).collect()
    }

    /// The units that have a zone, with the zone, in increasing order of unit.
    pub fn zones(&self) -> Vec<(UnitId, &str)> {
        self.units.iter().filter_map(|u| u.zone.as_deref().map(|z| (u.id, z))).collect()
    }

    /// The fields whose units are the global component, in increasing order.
    pub fn global_fields(&self) -> Vec<FieldId> {
        self.fields.iter().filter(|f| f.role == FieldRole::Global).map(|f| f.id).collect()
    }

    /// The units that use a sensor directly, with the sensor's kind, in increasing order of unit.
    pub fn sensors(&self) -> Vec<(UnitId, &str)> {
        self.units.iter().filter_map(|u| u.sensor.as_deref().map(|s| (u.id, s))).collect()
    }

    /// The position of unit `u`, if it has one.
    pub fn pos(&self, u: UnitId) -> Option<[f64; 3]> {
        self.units[u as usize].pos
    }

    /// The sets of units that must share a device whatever the device map: units joined, directly or through
    /// others, by a constraint coupling, a raw coupling or a common group. Each set is in increasing order; the
    /// sets are ordered by their smallest unit; units bound to nothing are left out.
    pub fn bound_sets(&self) -> Vec<Vec<UnitId>> {
        let n = self.units.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let join = |a: usize, b: usize, p: &mut Vec<usize>| {
            let (ra, rb) = (find(p, a), find(p, b));
            // the smaller root wins, so a set's root is its smallest unit
            if ra < rb {
                p[rb] = ra;
            } else {
                p[ra] = rb;
            }
        };
        for c in &self.couplings {
            if c.kind == Kind::Constraint || c.raw {
                join(c.src as usize, c.dst as usize, &mut parent);
            }
        }
        for members in self.groups().values() {
            for w in members.windows(2) {
                join(w[0] as usize, w[1] as usize, &mut parent);
            }
        }
        let mut sets: BTreeMap<usize, Vec<UnitId>> = BTreeMap::new();
        for u in 0..n {
            let r = find(&mut parent, u);
            sets.entry(r).or_default().push(u as u64);
        }
        sets.into_values().filter(|s| s.len() > 1).collect()
    }

    /// The pairs of fields coupled one way only: `(x, y)` when some unit of `y` needs a unit of `x` and no unit of
    /// `x` needs a unit of `y` (so `x` is computed first). In increasing order.
    pub fn one_way_fields(&self) -> Vec<(FieldId, FieldId)> {
        let mut pairs: Vec<(FieldId, FieldId)> = Vec::new();
        for c in &self.couplings {
            let (a, b) = (self.units[c.src as usize].field, self.units[c.dst as usize].field);
            if a != b {
                pairs.push((a, b));
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        pairs.iter().copied().filter(|&(a, b)| pairs.binary_search(&(b, a)).is_err()).collect()
    }

    /// (For a grid, the control with only the links between neighbours along the axes is
    /// `template::equations::grid_links`; this one keeps every coupling the graph has, a wide stencil's far and
    /// diagonal ones included.)
    ///
    /// The graph with its attributes taken away, as a control for checking that a split uses the structure: every
    /// coupling goes both ways, has strength 1 (factor 1), kind `Info` and span 1, and every field reaches 1 hop.
    /// Units, bytes, time scales and everything else stay. A split of this graph that equals the split of the
    /// original shows that the attributes were not used.
    pub fn stripped(&self) -> CouplingGraph {
        let fields = self.fields.iter().map(|f| Field { reach: Reach::Finite { hops: 1 }, ..f.clone() }).collect();
        let mut couplings: Vec<Coupling> = Vec::with_capacity(self.couplings.len());
        for c in &self.couplings {
            let plain = |src, dst| Coupling { src, dst, base: Rational::ONE, factor: Rational::ONE, kind: Kind::Info, span: 1, ..c.clone() };
            couplings.push(plain(c.src, c.dst));
            if self.coupling(c.dst, c.src).is_none() {
                couplings.push(plain(c.dst, c.src));
            }
        }
        let mut g = CouplingGraph::new(fields, self.units.clone(), couplings).expect("a valid graph stays valid");
        g.shared = self.shared.clone();
        g.sends = self.sends.clone();
        g.held = self.held.clone();
        g.deliveries = self.deliveries.clone();
        g.reduction = self.reduction;
        g.weights = self.weights.clone();
        g
    }

    /// The same graph in the crate's first form, for the cost model, the checks and the executors: vertex `v` is
    /// unit `v`; `inputs[v]` are the sources of its couplings in increasing order; a vertex's `out_bytes` is the
    /// largest `bytes` among its outgoing couplings (a value is sent once per receiving device). `couplings` is
    /// left empty (the exact strengths stay here). Raw data is described by `raw` couplings in this form and by
    /// owner domains in that one, so `raw_owner` is `None`.
    pub fn to_problem(&self) -> Problem {
        let mut p = Problem::default();
        for u in &self.units {
            let out_bytes = self.out_edges(u.id).map(|c| c.bytes).max().unwrap_or(0);
            p.add(Vertex { ops: u.compute as f64, memory: u.memory, out_bytes, raw_owner: None });
        }
        for u in 0..self.units.len() {
            p.inputs[u] = self.in_edges(u as u64).map(|c| c.src as usize).collect();
        }
        p
    }

    /// A [`Problem`] as a coupling graph of one field: the entry for a [`crate::exec::VertexModel`] whose
    /// attributes the user declares in `declared`. Unit `v` is vertex `v` (`compute` is `ops` rounded up); each
    /// input becomes a coupling. A coupling's strength is `declared.strength(dst, src)` when given, else the
    /// absolute value of the problem's own coupling when it has them (`Problem::couplings`), else 1 (declared as
    /// "not analysed" by the caller's notes). Its bytes are the source vertex's `out_bytes`.
    pub fn from_problem(problem: &Problem, declared: &Declared<'_>) -> Result<CouplingGraph, GraphError> {
        let fid = declared.field.id;
        let mut units = Vec::with_capacity(problem.len());
        for (v, vx) in problem.vertices.iter().enumerate() {
            if !(vx.ops.is_finite() && vx.ops >= 0.0 && vx.ops <= u64::MAX as f64) {
                return Err(GraphError::new(format!("vertices[{v}]"), "ops is not a non-negative finite number"));
            }
            let mut u = Unit::new(v as u64, fid, libm::ceil(vx.ops) as u64, vx.memory, declared.rate_hz);
            if let Some(pos) = declared.pos {
                u.pos = pos(v);
            }
            units.push(u);
        }
        let mut couplings = Vec::new();
        for (dst, ins) in problem.inputs.iter().enumerate() {
            for (k, &src) in ins.iter().enumerate() {
                let strength = match (declared.strength, problem.coupling(dst, k)) {
                    (Some(f), _) => f(dst, src),
                    (None, Some(c)) => Rational::from_f64_abs(c).ok_or_else(|| {
                        GraphError::new(format!("couplings[({src},{dst})]"), "the coupling is not an exact rational of 128 bits")
                    })?,
                    (None, None) => Rational::ONE,
                };
                let bytes = problem.vertices.get(src).map_or(0, |s| s.out_bytes);
                couplings.push(Coupling::new(src as u64, dst as u64, strength, declared.timescale_s, declared.kind, bytes));
            }
        }
        CouplingGraph::new(vec![declared.field.clone()], units, couplings)
    }
}

/// What a user declares about a [`crate::exec::VertexModel`]'s problem, for [`CouplingGraph::from_problem`].
#[derive(Clone)]
pub struct Declared<'a> {
    /// The one field the vertices belong to.
    pub field: Field,
    pub rate_hz: Rational,
    /// The kind of every coupling. The default is `Info`; a model of a conserved quantity declares `Flux`.
    pub kind: Kind,
    pub timescale_s: Timescale,
    /// `strength(dst, src)`, if declared.
    pub strength: Option<&'a dyn Fn(usize, usize) -> Rational>,
    /// `pos(vertex)`, if the vertices have positions.
    pub pos: Option<&'a dyn Fn(usize) -> Option<[f64; 3]>>,
}

impl Declared<'_> {
    /// The defaults: field 0 reaching 1 hop, explicit, one update per second, `Info` couplings with no time scale
    /// of their own (`Inf`). A model with a time scale declares it; a model of a conserved quantity declares
    /// `Flux`.
    pub fn new() -> Self {
        Declared {
            field: Field::new(0, Reach::Finite { hops: 1 }),
            rate_hz: Rational::ONE,
            kind: Kind::Info,
            timescale_s: Timescale::Inf,
            strength: None,
            pos: None,
        }
    }
}

impl Default for Declared<'_> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{grid, Stencil};

    fn r(n: u128, d: u128) -> Rational {
        Rational::new(n, d).unwrap()
    }

    fn chain3() -> (Vec<Field>, Vec<Unit>, Vec<Coupling>) {
        let fields = vec![Field::new(0, Reach::Finite { hops: 1 })];
        let units = (0..3).map(|i| Unit::new(i, 0, 6, 8, Rational::from_int(1000))).collect();
        let t = Timescale::Seconds(r(1, 200));
        let mut cs = Vec::new();
        for (a, b) in [(0, 1), (1, 0), (1, 2), (2, 1)] {
            cs.push(Coupling::new(a, b, r(1, 4), t, Kind::Flux, 8));
        }
        (fields, units, cs)
    }

    #[test]
    fn order_of_registration_does_not_matter() {
        let (f, u, c) = chain3();
        let a = CouplingGraph::new(f.clone(), u.clone(), c.clone()).unwrap();
        let (mut u2, mut c2) = (u, c);
        u2.reverse();
        c2.reverse();
        let b = CouplingGraph::new(f, u2, c2).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.units()[2].id, 2);
        assert_eq!(a.couplings().iter().map(|c| (c.src, c.dst)).collect::<Vec<_>>(), [(0, 1), (1, 0), (1, 2), (2, 1)]);
    }

    #[test]
    fn accessors() {
        let (f, mut u, mut c) = chain3();
        u[0].pin = Some("mcu-0".into());
        u[0].sensor = Some("distance".into());
        u[1].group = Some(7);
        u[2].group = Some(7);
        u[2].pos = Some([0.1, 0.0, 0.0]);
        c[0].raw = true;
        let g = CouplingGraph::new(f, u, c).unwrap();
        assert_eq!(g.out_edges(1).map(|c| c.dst).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(g.in_edges(1).map(|c| c.src).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(g.in_edges(0).map(|c| c.src).collect::<Vec<_>>(), [1]);
        assert_eq!(g.coupling(1, 2).unwrap().strength(), r(1, 4));
        assert!(g.coupling(0, 2).is_none());
        assert_eq!(g.units_of(0), [0, 1, 2]);
        assert_eq!(g.groups().get(&7).unwrap(), &[1, 2]);
        assert_eq!(g.pins(), [(0, "mcu-0")]);
        assert_eq!(g.sensors(), [(0, "distance")]);
        assert_eq!(g.pos(2), Some([0.1, 0.0, 0.0]));
        assert_eq!(g.field_of(1).reach, Reach::Finite { hops: 1 });
        // raw coupling 0 -> 1 binds {0, 1}; the group binds {1, 2}
        assert_eq!(g.bound_sets(), [vec![0, 1, 2]]);
        assert!(g.one_way_fields().is_empty());
    }

    #[test]
    fn bad_graphs_are_refused() {
        let (f, u, c) = chain3();
        let mut u2 = u.clone();
        u2[2].id = 5;
        assert_eq!(CouplingGraph::new(f.clone(), u2, vec![]).unwrap_err().code, "E_BAD_INPUT");
        let mut u3 = u.clone();
        u3[1].field = 9;
        assert!(CouplingGraph::new(f.clone(), u3, vec![]).is_err());
        let mut c2 = c.clone();
        c2.push(c[0].clone());
        assert!(CouplingGraph::new(f.clone(), u.clone(), c2).is_err());
        let mut c3 = c.clone();
        c3[0].dst = 0;
        assert!(CouplingGraph::new(f.clone(), u.clone(), c3).is_err());
        let mut c4 = c.clone();
        c4[0].dst = 3;
        assert!(CouplingGraph::new(f.clone(), u.clone(), c4).is_err());
        let mut c5 = c;
        c5[0].timescale_s = Timescale::Seconds(Rational::ZERO);
        assert!(CouplingGraph::new(f, u, c5).is_err());
    }

    #[test]
    fn stripped_takes_the_attributes_away() {
        let fields = vec![Field::new(0, Reach::Global)];
        let units = (0..3).map(|i| Unit::new(i, 0, 1, 8, Rational::ONE)).collect();
        let mut far = Coupling::new(0, 2, r(1, 9), Timescale::Inf, Kind::Flux, 8);
        far.span = 2;
        let g = CouplingGraph::new(fields, units, vec![Coupling::new(0, 1, r(1, 4), Timescale::Inf, Kind::Flux, 8), far]).unwrap();
        let s = g.stripped();
        assert_eq!(s.couplings().iter().map(|c| (c.src, c.dst)).collect::<Vec<_>>(), [(0, 1), (0, 2), (1, 0), (2, 0)]);
        assert!(s.couplings().iter().all(|c| c.kind == Kind::Info && c.strength() == Rational::ONE && c.span == 1 && c.bytes == 8));
        assert_eq!(s.fields()[0].reach, Reach::Finite { hops: 1 });
        assert_ne!(s, g);
    }

    #[test]
    fn one_way_between_fields() {
        let fields = vec![Field::new(0, Reach::Finite { hops: 1 }), Field::new(1, Reach::Finite { hops: 1 })];
        let units = vec![Unit::new(0, 0, 1, 8, Rational::ONE), Unit::new(1, 1, 1, 8, Rational::ONE)];
        let c = vec![Coupling::new(0, 1, Rational::ONE, Timescale::Inf, Kind::Info, 8)];
        let g = CouplingGraph::new(fields, units, c).unwrap();
        assert_eq!(g.one_way_fields(), [(0, 1)]);
    }

    #[test]
    fn problem_round_trip_keeps_vertices_and_inputs() {
        let v = Vertex { ops: 6.0, memory: 8, out_bytes: 8, raw_owner: None };
        let p = grid([4, 3], Stencil::Axis, v);
        let g = CouplingGraph::from_problem(&p, &Declared::new()).unwrap();
        assert_eq!(g.len(), 12);
        assert!(g.couplings().iter().all(|c| c.kind == Kind::Info && c.bytes == 8 && c.strength() == Rational::ONE));
        let back = g.to_problem();
        assert_eq!(back.vertices, p.vertices);
        let sorted: Vec<Vec<usize>> = p
            .inputs
            .iter()
            .map(|i| {
                let mut i = i.clone();
                i.sort_unstable();
                i
            })
            .collect();
        assert_eq!(back.inputs, sorted);
    }

    #[test]
    fn problem_couplings_become_strengths() {
        let v = Vertex { ops: 6.0, memory: 8, out_bytes: 8, raw_owner: None };
        let mut p = crate::build::chain(3, v);
        p.set_couplings(|to, from| if to + from == 1 { 0.25 } else { -0.5 });
        let g = CouplingGraph::from_problem(&p, &Declared::new()).unwrap();
        assert_eq!(g.coupling(0, 1).unwrap().strength(), r(1, 4));
        assert_eq!(g.coupling(2, 1).unwrap().strength(), r(1, 2));
    }
}

impl From<GraphError> for crate::error::SplitError {
    /// The structured error of the error contract: `E_BAD_INPUT` with the place and the reason.
    fn from(e: GraphError) -> Self {
        crate::error::SplitError::bad_input(e.place, e.reason)
    }
}
