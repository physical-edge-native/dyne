//! Equation templates and per-problem values: the two materials a coupling graph is built from (issue #561).
//!
//! A [`FieldTemplate`] holds what the **equation** decides and no problem changes: which relative positions one
//! step reads (the stencil, with direction), what the couplings carry, how far a step reaches, how strength and
//! time scale follow from the coefficients, the stability condition, how a step is solved, what happens inside
//! solids. A [`ProblemInstance`] holds what the **problem** decides: the grid and its spacing, the time step, the
//! coefficient fields, the shape (solid cells), the boundary condition, the flow's direction.
//! [`instantiate`] puts the two together into a [`CouplingGraph`]; the partitioner sees only that graph.
//!
//! Keeping them apart records where a decision comes from: each coupling's strength is kept as the base value the
//! template's formula gives with the reference coefficients, times the factor of the coefficients at that place.
//! The template and the instance have separate hashes ([`Template::sha256_hex`], [`ProblemInstance::sha256_hex`]):
//! changing only the problem leaves the template's hash as it was. The names shown to people (a field's `name`)
//! are in neither hash and change nothing in the graph.
//!
//! [`equations`] has the templates of Dyne's built-in solvers (heat, wave, mass-spring vibration, lattice
//! Boltzmann) and of the other equations used to check that a split follows the equation: anisotropic diffusion,
//! upwind advection, the Poisson equation, a fourth-order equation with a wide stencil, and two fields coupled one
//! way.
//!
//! All arithmetic is exact ([`Rational`]); the one rounding is the square root in a time scale such as
//! `sqrt(m / k)`, rounded down to a multiple of 2^-32 and reported in [`Instantiated::notes`].
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::coupling::{Coupling, CouplingGraph, CouplingList, ExchangeForm, Field, GraphError, Kind, Reach, Solve, Timescale, Unit};
use crate::json;
use crate::pair_list::Collector;
use crate::rational::Rational;

/// A formula in the problem's values: `scale * product(variable ^ power)`, optionally under a square root.
///
/// Variables are `dt` (the time step, seconds), `dx` (the grid spacing, metres), `ndim` (the number of dimensions
/// of the grid) and the names of the instance's coefficients (`alpha`, `c`, ...).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Formula {
    pub scale: Rational,
    /// `(variable, power)`; a negative power divides.
    pub powers: Vec<(String, i32)>,
    /// The square root of the whole product (rounded down to a multiple of 2^-32).
    pub sqrt: bool,
}

impl Formula {
    /// `scale * product(variable ^ power)`.
    pub fn new(scale: Rational, powers: &[(&str, i32)]) -> Formula {
        Formula { scale, powers: powers.iter().map(|&(v, p)| (v.to_string(), p)).collect(), sqrt: false }
    }

    /// `product(variable ^ power)`.
    pub fn of(powers: &[(&str, i32)]) -> Formula {
        Formula::new(Rational::ONE, powers)
    }

    pub fn constant(c: Rational) -> Formula {
        Formula::new(c, &[])
    }

    /// The same formula under a square root.
    pub fn sqrt(mut self) -> Formula {
        self.sqrt = true;
        self
    }

    /// The value with `var(name)` for each variable. An unknown variable, a division by zero and a result that does
    /// not fit are errors (nothing is approximated but the square root).
    pub fn eval(&self, var: &dyn Fn(&str) -> Option<Rational>) -> Result<Rational, String> {
        let mut r = self.scale;
        for (name, power) in &self.powers {
            let v = var(name).ok_or_else(|| format!("the formula needs \"{name}\", which the problem does not give"))?;
            for _ in 0..power.unsigned_abs() {
                r = if *power > 0 { r.checked_mul(v) } else { r.checked_div(v) }
                    .ok_or_else(|| format!("the formula divides by zero or leaves exact 128-bit rationals at \"{name}\""))?;
            }
        }
        if self.sqrt {
            r = r.sqrt_floor(32).ok_or("the square root in the formula does not fit")?;
        }
        Ok(r)
    }

    fn canonical(&self, o: &mut String) {
        let _ = write!(o, "{{\"scale\":\"{}\",\"powers\":[", self.scale);
        // sorted by variable so that the order of writing does not matter
        let mut p = self.powers.clone();
        p.sort();
        for (i, (v, e)) in p.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            o.push('[');
            json::write_str(o, v);
            let _ = write!(o, ",{e}]");
        }
        let _ = write!(o, "],\"sqrt\":{}}}", self.sqrt);
    }
}

/// One relative position a step reads, with what the coupling from there is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StencilEntry {
    /// Where the source is, relative to the unit being updated, in grid points along x, y, z. An entry that points
    /// along an axis the problem's grid does not have is left out.
    pub offset: [i32; 3],
    /// `Some(axis)`: the entry is on the upstream side of the flow along `axis`. `offset` is written for a flow in
    /// the positive direction and is mirrored when the instance's flow along that axis is negative. This is how a
    /// one-sided (upwind) stencil keeps its direction.
    pub upstream: Option<u8>,
    /// The coupling's strength, `|d new(dst) / d src|`.
    pub strength: Formula,
    /// The coupling's time scale in seconds (`None`: infinite).
    pub timescale: Option<Formula>,
    /// Bytes sent per exchange for this coupling.
    pub bytes: u64,
}

impl StencilEntry {
    pub fn new(offset: [i32; 3], strength: Formula, timescale: Option<Formula>, bytes: u64) -> StencilEntry {
        StencilEntry { offset, upstream: None, strength, timescale, bytes }
    }

    /// How many grid points away the source is (the largest component of the offset).
    pub fn span(&self) -> u32 {
        self.offset.iter().map(|c| c.unsigned_abs()).max().unwrap_or(0)
    }
}

/// What a field does inside solids (walls, furniture).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InSolid {
    /// No units inside solids and no couplings across them: two spaces parted by a wall are joined only through
    /// openings.
    #[default]
    Absent,
    /// Units inside solids too; the couplings there get their strength from the coefficients at that place.
    Coefficient,
}

/// A stability condition `value <= limit` (or `value > limit`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stability {
    /// What the condition is called in reports (`"alpha dt / dx^2"`).
    pub quantity: String,
    pub value: Formula,
    /// The limit (it may use `ndim`).
    pub limit: Formula,
    /// `false`: `value <= limit`. `true`: `value > limit` (the relaxation time of a lattice Boltzmann step).
    pub above: bool,
    /// The condition is necessary but not sufficient; a report must say so.
    pub necessary_only: bool,
    /// `Some(axis)`: the condition belongs to that axis and is left out on a grid that does not have it.
    pub axis: Option<u8>,
}

/// What the equation decides about one field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldTemplate {
    /// A name to show to people. Not hashed; changes nothing.
    pub name: String,
    pub stencil: Vec<StencilEntry>,
    pub kind: Kind,
    pub reach: Reach,
    /// The conserved quantity's name, if any.
    pub conserved: Option<String>,
    /// All must hold, at the strictest place.
    pub stability: Vec<Stability>,
    /// The step is stable for every time step, so there is nothing to check (a field solved by iteration to a
    /// fixed point, links that carry no equation). Without conditions and without this, the stability of a field
    /// cannot be verified.
    pub unconditional: bool,
    pub solve: Solve,
    pub in_solid: InSolid,
    /// The field is updated every `every` steps (1: each step). A slow field coupled one way into a fast one is
    /// exchanged at the slow field's interval.
    pub every: u32,
    /// Operations per step of a unit: `compute_base + compute_per_input * (couplings into the unit)`.
    pub compute_base: u64,
    pub compute_per_input: u64,
    /// Bytes of state per unit.
    pub memory: u64,
    /// What the field's run sends over an interface: the one place that says it. The built-in heat, wave and
    /// vibration solvers run in flux form (`builtin_run`); everything else exchanges values.
    pub form: ExchangeForm,
}

/// A coupling from one field of a template to another, at a relative position (usually the same point).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldLink {
    /// Index of the source field in [`Template::fields`].
    pub from: usize,
    /// Index of the field that reads it.
    pub to: usize,
    pub entry: StencilEntry,
    pub kind: Kind,
}

/// The template of a problem's equations: one [`FieldTemplate`] per field and the couplings between fields.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Template {
    pub fields: Vec<FieldTemplate>,
    pub links: Vec<FieldLink>,
    /// Sets of fields whose units at the same grid point form a constraint group (they stay on one device): a
    /// carried quantity's unit with the flow's unit of the same cell.
    pub groups: Vec<Vec<usize>>,
}

fn canonical_entry(o: &mut String, e: &StencilEntry) {
    let _ = write!(o, "{{\"offset\":[{},{},{}],\"upstream\":", e.offset[0], e.offset[1], e.offset[2]);
    match e.upstream {
        Some(a) => {
            let _ = write!(o, "{a}");
        }
        None => o.push_str("null"),
    }
    o.push_str(",\"strength\":");
    e.strength.canonical(o);
    o.push_str(",\"timescale\":");
    match &e.timescale {
        Some(t) => t.canonical(o),
        None => o.push_str("\"inf\""),
    }
    let _ = write!(o, ",\"bytes\":{}}}", e.bytes);
}

fn reach_text(r: Reach) -> String {
    match r {
        Reach::Finite { hops } => format!("{{\"kind\":\"finite\",\"hops\":{hops}}}"),
        Reach::Decaying { length } => format!("{{\"kind\":\"decaying\",\"length\":\"{length}\"}}"),
        Reach::Global => "{\"kind\":\"global\"}".to_string(),
    }
}

impl Template {
    /// The coefficients the template's formulas read (strengths, time scales, stability conditions), each once in
    /// alphabetical order, on a grid of `ndim` dimensions (entries along other axes are left out, as in
    /// [`instantiate`]): what a problem of this equation can set.
    pub fn coefficient_names(&self, ndim: usize) -> Vec<String> {
        let mut names: Vec<String> = Vec::new();
        let mut take = |f: &Formula| names.extend(f.powers.iter().map(|(n, _)| n.clone()));
        for e in self.fields.iter().flat_map(|f| &f.stencil).chain(self.links.iter().map(|l| &l.entry)).filter(|e| e.offset.iter().skip(ndim).all(|&c| c == 0)) {
            take(&e.strength);
            e.timescale.iter().for_each(&mut take);
        }
        for s in self.fields.iter().flat_map(|f| &f.stability).filter(|s| s.axis.is_none_or(|a| (a as usize) < ndim)) {
            take(&s.value);
            take(&s.limit);
        }
        names.retain(|n| !["dt", "dx", "ndim"].contains(&n.as_str()));
        names.sort();
        names.dedup();
        names
    }

    /// A template of one field.
    pub fn single(field: FieldTemplate) -> Template {
        Template { fields: vec![field], links: Vec::new(), groups: Vec::new() }
    }

    /// The template's canonical bytes: everything but the fields' display names, with stencil entries and links
    /// in a fixed order (so the order they were written in does not matter).
    pub fn canonical(&self) -> String {
        let mut o = String::from("{\"version\":1,\"fields\":[");
        for (i, f) in self.fields.iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            o.push_str("{\"stencil\":[");
            let mut entries: Vec<String> = f
                .stencil
                .iter()
                .map(|e| {
                    let mut s = String::new();
                    canonical_entry(&mut s, e);
                    s
                })
                .collect();
            entries.sort();
            o.push_str(&entries.join(","));
            let _ = write!(o, "],\"kind\":\"{}\",\"reach\":{},\"conserved\":", f.kind.name(), reach_text(f.reach));
            match &f.conserved {
                Some(c) => json::write_str(&mut o, c),
                None => o.push_str("null"),
            }
            o.push_str(",\"stability\":[");
            let mut st: Vec<String> = f
                .stability
                .iter()
                .map(|s| {
                    let mut t = String::from("{\"quantity\":");
                    json::write_str(&mut t, &s.quantity);
                    t.push_str(",\"value\":");
                    s.value.canonical(&mut t);
                    t.push_str(",\"limit\":");
                    s.limit.canonical(&mut t);
                    let _ = write!(t, ",\"above\":{},\"necessary_only\":{},\"axis\":", s.above, s.necessary_only);
                    match s.axis {
                        Some(a) => {
                            let _ = write!(t, "{a}}}");
                        }
                        None => t.push_str("null}"),
                    }
                    t
                })
                .collect();
            st.sort();
            o.push_str(&st.join(","));
            let _ = write!(
                o,
                "],\"unconditional\":{},\"solve\":\"{}\",\"in_solid\":\"{}\",\"every\":{},\"compute_base\":{},\"compute_per_input\":{},\"memory\":{},\"form\":\"{}\"}}",
                f.unconditional,
                f.solve.name(),
                match f.in_solid {
                    InSolid::Absent => "absent",
                    InSolid::Coefficient => "coefficient",
                },
                f.every,
                f.compute_base,
                f.compute_per_input,
                f.memory,
                f.form.name()
            );
        }
        o.push_str("\n],\"links\":[");
        let mut links: Vec<String> = self
            .links
            .iter()
            .map(|l| {
                let mut s = format!("{{\"from\":{},\"to\":{},\"kind\":\"{}\",\"entry\":", l.from, l.to, l.kind.name());
                canonical_entry(&mut s, &l.entry);
                s.push('}');
                s
            })
            .collect();
        links.sort();
        o.push_str(&links.join(","));
        o.push(']');
        // (a template without groups keeps the text it had before groups existed)
        if !self.groups.is_empty() {
            let mut groups: Vec<String> = self
                .groups
                .iter()
                .map(|g| {
                    let mut g = g.clone();
                    g.sort_unstable();
                    format!("[{}]", g.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(","))
                })
                .collect();
            groups.sort();
            let _ = write!(o, ",\"groups\":[{}]", groups.join(","));
        }
        o.push_str("}\n");
        o
    }

    /// The template's content hash (`template_sha256` of a partition plan).
    pub fn sha256_hex(&self) -> String {
        crate::sha256::sha256_hex(self.canonical().as_bytes())
    }
}

/// A coefficient of the problem: a reference value, and optionally its value at every grid point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coefficient {
    /// The value the base strength is computed with (the uniform value when `values` is `None`).
    pub reference: Rational,
    /// The value at each grid point, x fastest (`grid[0] * grid[1] * grid[2]` values, solids included). The value
    /// on the face between two points is the harmonic mean of the two (zero if either is zero), the same from both
    /// sides.
    pub values: Option<Vec<Rational>>,
}

impl Coefficient {
    pub fn uniform(value: Rational) -> Coefficient {
        Coefficient { reference: value, values: None }
    }
}

/// What happens at the edge of the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Boundary {
    /// No flux through the edge: no coupling leaves the grid.
    #[default]
    Insulated,
    /// A fixed value at the edge: no coupling leaves the grid either (the value is a constant, not a unit).
    Fixed,
    /// The grid wraps around: the stencil reaches the far side.
    Periodic,
}

impl Boundary {
    pub fn name(self) -> &'static str {
        match self {
            Boundary::Insulated => "insulated",
            Boundary::Fixed => "fixed",
            Boundary::Periodic => "periodic",
        }
    }

    pub fn from_name(s: &str) -> Option<Boundary> {
        match s {
            "insulated" => Some(Boundary::Insulated),
            "fixed" => Some(Boundary::Fixed),
            "periodic" => Some(Boundary::Periodic),
            _ => None,
        }
    }
}

/// What the problem decides.
#[derive(Clone, Debug, PartialEq)]
pub struct ProblemInstance {
    /// Grid points along x, y, z (1 to 3 numbers).
    pub grid: Vec<u32>,
    /// Grid spacing in metres.
    pub spacing: Rational,
    /// Time step in seconds.
    pub dt: Rational,
    /// The coefficients the template's formulas name.
    pub coefficients: BTreeMap<String, Coefficient>,
    /// `solid[p]`: grid point `p` (x fastest) is inside a wall or furniture. `None`: an empty box. An opening (a
    /// door, a window) is simply a gap in the solid cells.
    pub solid: Option<Vec<bool>>,
    /// The SHA-256 of the voxel file the shape was read from, if it was ([`crate::problem_file`]); part of the
    /// instance's hash then, so that the hash follows the file (which also tells openings from open space).
    pub voxel_sha256: Option<String>,
    pub boundary: Boundary,
    /// `flow_negative[axis]`: the flow along `axis` runs in the negative direction (for upwind stencils; the
    /// speeds themselves are coefficients).
    pub flow_negative: [bool; 3],
    /// The position of grid point (0, 0, 0), in metres.
    pub origin: [f64; 3],
    /// What single grid points carry besides the equation: a sensor, a zone, a device to stay on.
    pub marks: Vec<PointMark>,
    /// Let the places that need a smaller time step take several small steps within one step (see [`substeps`]),
    /// instead of refusing the problem as unstable.
    pub local_time_steps: bool,
    /// A time scale for every coupling the template's stencils make, in place of the template's formula (for a
    /// problem whose couplings act on another time scale than the equation's own).
    pub timescale_s: Option<Timescale>,
}

/// A grid point's unit that uses a sensor, lies in a zone, or must stay on a device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointMark {
    /// Index of the field in the template.
    pub field: usize,
    /// The grid point (x fastest).
    pub point: usize,
    pub sensor: Option<String>,
    pub zone: Option<String>,
    pub pin: Option<String>,
}

impl ProblemInstance {
    /// An empty box of `grid` points with insulated edges and no coefficients yet.
    pub fn new(grid: &[u32], spacing: Rational, dt: Rational) -> ProblemInstance {
        ProblemInstance {
            grid: grid.to_vec(),
            spacing,
            dt,
            coefficients: BTreeMap::new(),
            solid: None,
            voxel_sha256: None,
            boundary: Boundary::Insulated,
            flow_negative: [false; 3],
            origin: [0.0; 3],
            marks: Vec::new(),
            local_time_steps: false,
            timescale_s: None,
        }
    }

    /// Adds a uniform coefficient.
    pub fn with(mut self, name: &str, value: Rational) -> ProblemInstance {
        self.coefficients.insert(name.to_string(), Coefficient::uniform(value));
        self
    }

    pub(crate) fn dims(&self) -> [usize; 3] {
        let g = |i: usize| self.grid.get(i).copied().unwrap_or(1) as usize;
        [g(0), g(1), g(2)]
    }

    pub(crate) fn points(&self) -> usize {
        let d = self.dims();
        d[0] * d[1] * d[2]
    }

    /// The instance's canonical bytes.
    pub fn canonical(&self) -> String {
        let mut o = String::from("{\"version\":1,\"grid\":[");
        for (i, n) in self.grid.iter().enumerate() {
            let _ = write!(o, "{}{n}", if i == 0 { "" } else { "," });
        }
        let _ = write!(o, "],\"spacing\":\"{}\",\"dt\":\"{}\",\"boundary\":\"{}\"", self.spacing, self.dt, self.boundary.name());
        let _ = write!(o, ",\"flow_negative\":[{},{},{}]", self.flow_negative[0], self.flow_negative[1], self.flow_negative[2]);
        let _ = write!(o, ",\"origin\":[{:?},{:?},{:?}]", self.origin[0], self.origin[1], self.origin[2]);
        o.push_str(",\"coefficients\":{");
        for (i, (name, c)) in self.coefficients.iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            json::write_str(&mut o, name);
            let _ = write!(o, ":{{\"reference\":\"{}\",\"values\":", c.reference);
            match &c.values {
                None => o.push_str("null"),
                Some(v) => {
                    o.push('[');
                    for (k, x) in v.iter().enumerate() {
                        let _ = write!(o, "{}\"{x}\"", if k == 0 { "" } else { "," });
                    }
                    o.push(']');
                }
            }
            o.push('}');
        }
        o.push_str("},\n\"solid\":");
        match &self.solid {
            None => o.push_str("null"),
            Some(s) => {
                o.push('"');
                o.extend(s.iter().map(|&b| if b { '1' } else { '0' }));
                o.push('"');
            }
        }
        // (only a shape read from a voxel file has this key: every other problem keeps its text)
        if let Some(h) = &self.voxel_sha256 {
            let _ = write!(o, ",\n\"voxel_sha256\":\"{h}\"");
        }
        if self.local_time_steps {
            o.push_str(",\n\"local_time_steps\":true");
        }
        // (a problem without marks and without a time scale of its own keeps the text it had before these existed)
        if !self.marks.is_empty() || self.timescale_s.is_some() {
            o.push_str(",\n\"marks\":[");
            let mut marks: Vec<String> = self
                .marks
                .iter()
                .map(|m| {
                    let mut t = format!("{{\"field\":{},\"point\":{}", m.field, m.point);
                    for (key, v) in [("sensor", &m.sensor), ("zone", &m.zone), ("pin", &m.pin)] {
                        let _ = write!(t, ",\"{key}\":");
                        match v {
                            Some(x) => json::write_str(&mut t, x),
                            None => t.push_str("null"),
                        }
                    }
                    t.push('}');
                    t
                })
                .collect();
            marks.sort();
            o.push_str(&marks.join(","));
            o.push_str("],\"timescale_s\":");
            match self.timescale_s {
                None => o.push_str("null"),
                Some(Timescale::Inf) => o.push_str("\"inf\""),
                Some(Timescale::Seconds(t)) => {
                    let _ = write!(o, "\"{t}\"");
                }
            }
        }
        o.push_str("}\n");
        o
    }

    /// The instance's content hash (`instance_sha256` of a partition plan).
    pub fn sha256_hex(&self) -> String {
        crate::sha256::sha256_hex(self.canonical().as_bytes())
    }
}

/// How many of a field's couplings the shape and the coefficients took away.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldProvenance {
    pub field: u32,
    /// Couplings into the field's units in an empty box of the same size with the same boundary and uniform
    /// reference coefficients.
    pub possible: u64,
    /// Couplings made.
    pub made: u64,
    /// Not made because an end is inside a solid or the coupling would cross one.
    pub removed_by_geometry: u64,
    /// Not made because the strength at that place is exactly zero (the value is not read).
    pub removed_by_coefficient: u64,
}

/// The result of [`instantiate`].
#[derive(Clone, Debug, PartialEq)]
pub struct Instantiated {
    pub graph: CouplingGraph,
    pub template_sha256: String,
    pub instance_sha256: String,
    /// Per field, in field order.
    pub provenance: Vec<FieldProvenance>,
    /// `unit_of[field][grid point]`: the unit made for that point, if one was.
    pub unit_of: Vec<Vec<Option<u64>>>,
    /// `removed_by_geometry_at[field][grid point]`: how many couplings into the unit at that grid point the shape
    /// took away (a source inside a solid, or a wall in between). A cut that passes units with a count above zero
    /// runs along a wall or through an opening: the place a decision can name `geometry` for.
    pub removed_by_geometry_at: Vec<Vec<u32>>,
    /// `substeps[unit]`: how many small steps the unit takes within one step (1 unless the instance asks for
    /// local time steps and the unit's place needs them).
    pub substeps: Vec<u32>,
    /// What was rounded or assumed, for the plan's `analysis.notes`.
    pub notes: Vec<String>,
}

/// One stability condition evaluated at its strictest place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StabilityEvidence {
    pub field: u32,
    pub quantity: String,
    pub value: Rational,
    pub limit: Rational,
    pub above: bool,
    pub necessary_only: bool,
    pub holds: bool,
}

/// The error of a formula at `place`: a coefficient that is not given is named where it belongs in a problem file.
fn formula_error(place: &str, reason: String) -> GraphError {
    let missing = reason.strip_prefix("the formula needs \"").and_then(|r| r.split_once('"')).filter(|r| r.1 == ", which the problem does not give").map(|r| r.0.to_string());
    match missing {
        Some(name) => GraphError::new(format!("[coefficients] {name}"), format!("the coefficient {name} is required")),
        None => GraphError::new(place, reason),
    }
}

fn bad<T>(place: impl Into<String>, reason: impl Into<String>) -> Result<T, GraphError> {
    Err(GraphError::new(place, reason))
}

/// The harmonic mean of two coefficient values (zero if either is zero).
pub(crate) fn face(a: Rational, b: Rational) -> Option<Rational> {
    if a == b {
        return Some(a);
    }
    if a.is_zero() || b.is_zero() {
        return Some(Rational::ZERO);
    }
    Rational::from_int(2).checked_mul(a)?.checked_mul(b)?.checked_div(a.checked_add(b)?)
}

struct Ctx<'a> {
    inst: &'a ProblemInstance,
    dims: [usize; 3],
    ndim: Rational,
}

impl Ctx<'_> {
    /// The value of variable `name` for a coupling between grid points `a` and `b` (`None`: at the reference).
    fn var(&self, name: &str, at: Option<(usize, usize)>) -> Option<Rational> {
        match name {
            "dt" => Some(self.inst.dt),
            "dx" => Some(self.inst.spacing),
            "ndim" => Some(self.ndim),
            _ => {
                let c = self.inst.coefficients.get(name)?;
                match (at, &c.values) {
                    (Some((a, b)), Some(v)) => face(v[a], v[b]),
                    _ => Some(c.reference),
                }
            }
        }
    }

    /// Whether `f` uses a coefficient that varies from place to place.
    fn varies(&self, f: &Formula) -> bool {
        f.powers.iter().any(|(n, _)| self.inst.coefficients.get(n).is_some_and(|c| c.values.is_some()))
    }

    fn solid(&self, p: usize) -> bool {
        self.inst.solid.as_ref().is_some_and(|s| s[p])
    }

    fn index(&self, c: [usize; 3]) -> usize {
        c[0] + self.dims[0] * (c[1] + self.dims[1] * c[2])
    }

    /// The grid point at `c + k * off`, wrapped when the grid is periodic; `None` outside the grid.
    fn shifted(&self, c: [usize; 3], off: [i32; 3], k: i32) -> Option<[usize; 3]> {
        let mut out = [0usize; 3];
        for a in 0..3 {
            let n = self.dims[a] as i64;
            let mut x = c[a] as i64 + off[a] as i64 * k as i64;
            if x < 0 || x >= n {
                if self.inst.boundary != Boundary::Periodic {
                    return None;
                }
                x = x.rem_euclid(n);
            }
            out[a] = x as usize;
        }
        Some(out)
    }
}

fn check_instance(t: &Template, inst: &ProblemInstance) -> Result<(), GraphError> {
    if inst.grid.is_empty() || inst.grid.len() > 3 || inst.grid.contains(&0) {
        return bad("grid", "the grid needs 1 to 3 sizes, each at least 1");
    }
    if inst.spacing.is_zero() || inst.dt.is_zero() {
        return bad("spacing, dt", "the spacing and the time step must be positive");
    }
    let n = inst.points();
    if inst.solid.as_ref().is_some_and(|s| s.len() != n) {
        return bad("solid", format!("the shape needs one value per grid point ({n})"));
    }
    for (name, c) in &inst.coefficients {
        if c.values.as_ref().is_some_and(|v| v.len() != n) {
            return bad(format!("coefficients.{name}"), format!("a coefficient field needs one value per grid point ({n})"));
        }
    }
    for (i, m) in inst.marks.iter().enumerate() {
        if m.field >= t.fields.len() || m.point >= n {
            return bad(format!("marks[{i}]"), "the mark names a field or a grid point the problem does not have");
        }
    }
    if inst.timescale_s == Some(Timescale::Seconds(Rational::ZERO)) {
        return bad("timescale_s", "the time scale must be positive");
    }
    if !inst.origin.iter().all(|x| x.is_finite()) {
        return bad("origin", "the origin must be finite");
    }
    for (i, f) in t.fields.iter().enumerate() {
        if f.every == 0 {
            return bad(format!("fields[{i}].every"), "a field is updated every 1 or more steps");
        }
        if f.stencil.iter().any(|e| e.offset == [0, 0, 0]) {
            return bad(format!("fields[{i}].stencil"), "a stencil entry must point away from the unit itself");
        }
    }
    for (i, g) in t.groups.iter().enumerate() {
        if g.len() < 2 || g.iter().any(|&f| f >= t.fields.len()) {
            return bad(format!("groups[{i}]"), "a group names two or more fields of the template");
        }
    }
    for (i, l) in t.links.iter().enumerate() {
        if l.from >= t.fields.len() || l.to >= t.fields.len() || l.from == l.to {
            return bad(format!("links[{i}]"), "a link joins two different fields of the template");
        }
    }
    Ok(())
}

/// The entry's offset for this instance: mirrored for a negative flow; `None` when it points along an axis the
/// grid does not have.
fn offset_of(e: &StencilEntry, inst: &ProblemInstance) -> Option<[i32; 3]> {
    let mut off = e.offset;
    if let Some(a) = e.upstream {
        if inst.flow_negative[a as usize % 3] {
            off = [-off[0], -off[1], -off[2]];
        }
    }
    let nd = inst.grid.len();
    if off.iter().enumerate().any(|(a, &c)| a >= nd && c != 0) {
        return None;
    }
    Some(off)
}

/// The units' numbers: field after field, grid points with x fastest, none for a solid point of a field that is
/// absent in solids. Returns the map and the number of units.
fn number_units(template: &Template, ctx: &Ctx<'_>) -> (Vec<Vec<Option<u64>>>, u64) {
    let n = ctx.inst.points();
    let mut unit_of: Vec<Vec<Option<u64>>> = Vec::with_capacity(template.fields.len());
    let mut next = 0u64;
    for f in &template.fields {
        let mut map = vec![None; n];
        for (p, slot) in map.iter_mut().enumerate() {
            if f.in_solid == InSolid::Coefficient || !ctx.solid(p) {
                *slot = Some(next);
                next += 1;
            }
        }
        unit_of.push(map);
    }
    (unit_of, next)
}

/// The couplings into the units at the grid points `only` marks (all points when `None`), with what the shape and
/// the coefficients removed there.
fn couple(
    template: &Template,
    instance: &ProblemInstance,
    ctx: &Ctx<'_>,
    unit_of: &[Vec<Option<u64>>],
    only: Option<&[bool]>,
    notes: &mut Vec<String>,
) -> Result<(CouplingList, Vec<FieldProvenance>, Vec<Vec<u32>>), GraphError> {
    // couplings
    struct Job<'a> {
        from: usize,
        to: usize,
        entry: &'a StencilEntry,
        kind: Kind,
        place: String,
    }
    let mut jobs: Vec<Job<'_>> = Vec::new();
    for (i, f) in template.fields.iter().enumerate() {
        for (k, e) in f.stencil.iter().enumerate() {
            jobs.push(Job { from: i, to: i, entry: e, kind: f.kind, place: format!("fields[{i}].stencil[{k}]") });
        }
    }
    for (k, l) in template.links.iter().enumerate() {
        jobs.push(Job { from: l.from, to: l.to, entry: &l.entry, kind: l.kind, place: format!("links[{k}]") });
    }
    let mut couplings = Collector::after(CouplingList::default(), 0);
    let mut removed_at: Vec<Vec<u32>> = vec![vec![0u32; instance.points()]; template.fields.len()];
    let mut prov: Vec<FieldProvenance> = (0..template.fields.len())
        .map(|i| FieldProvenance { field: i as u32, possible: 0, made: 0, removed_by_geometry: 0, removed_by_coefficient: 0 })
        .collect();
    for job in &jobs {
        let e = job.entry;
        let Some(off) = offset_of(e, instance) else { continue };
        let reference = |f: &Formula| f.eval(&|v| ctx.var(v, None)).map_err(|r| formula_error(&job.place, r));
        let base = reference(&e.strength)?;
        let local_strength = ctx.varies(&e.strength);
        let local_time = e.timescale.as_ref().is_some_and(|t| ctx.varies(t));
        // the reference time scale is needed only where a coupling is made with it: not when the strength is zero
        // everywhere (a speed of zero), and not when the time scale is computed place by place
        let base_time = match &e.timescale {
            Some(t) if !local_time && (local_strength || !base.is_zero()) => Some(reference(t)?),
            _ => None,
        };
        if e.timescale.as_ref().is_some_and(|t| t.sqrt) {
let note = format!("field {}: a time scale has a square root; where it is not exact it is rounded down to a multiple of 2^-32 s", job.to);
            if !notes.contains(&note) {
                notes.push(note);
            }
        }
        let span = e.span().max(1);
        // the straight way from the unit to its source passes grid points when the offset is a multiple of a
        // shorter one
        let g = off.iter().fold(0u32, |g, c| {
            let (mut a, mut b) = (g, c.unsigned_abs());
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        }) as i32;
        let absent = template.fields[job.to].in_solid == InSolid::Absent || template.fields[job.from].in_solid == InSolid::Absent;
        for z in 0..ctx.dims[2] {
            for y in 0..ctx.dims[1] {
                for x in 0..ctx.dims[0] {
                    let c = [x, y, z];
                    let Some(sc) = ctx.shifted(c, off, 1) else { continue };
                    let (dp, sp) = (ctx.index(c), ctx.index(sc));
                    if only.is_some_and(|o| !o[dp]) {
                        continue;
                    }
                    if dp == sp && job.from == job.to {
                        continue; // a periodic grid of one point along the offset: the unit itself
                    }
                    prov[job.to].possible += 1;
                    let (Some(dst), Some(src)) = (unit_of[job.to][dp], unit_of[job.from][sp]) else {
                        prov[job.to].removed_by_geometry += 1;
                        removed_at[job.to][dp] += 1;
                        continue;
                    };
                    if absent && g > 1 {
                        let step = [off[0] / g, off[1] / g, off[2] / g];
                        let blocked = (1..g).any(|k| ctx.shifted(c, step, k).is_some_and(|m| ctx.solid(ctx.index(m))));
                        if blocked {
                            prov[job.to].removed_by_geometry += 1;
                            removed_at[job.to][dp] += 1;
                            continue;
                        }
                    }
                    let local = |f: &Formula| f.eval(&|v| ctx.var(v, Some((dp, sp)))).map_err(|r| formula_error(&job.place, r));
                    let strength = if local_strength { local(&e.strength)? } else { base };
                    if strength.is_zero() {
                        prov[job.to].removed_by_coefficient += 1;
                        continue;
                    }
                    let (b, factor) = if base.is_zero() {
                        (strength, Rational::ONE)
                    } else {
                        match strength.checked_div(base) {
                            Some(f) => (base, f),
                            None => return bad(job.place.clone(), "the coefficient's factor leaves exact 128-bit rationals"),
                        }
                    };
                    let time = match (&e.timescale, local_time) {
                        _ if instance.timescale_s.is_some() => instance.timescale_s.expect("checked"),
                        (None, _) => Timescale::Inf,
                        (Some(t), true) => match local(t) {
                            Ok(v) => Timescale::Seconds(v),
                            // a coefficient of zero in the denominator: the coupling never matters
                            Err(_) => Timescale::Inf,
                        },
                        (Some(_), false) => Timescale::Seconds(base_time.expect("evaluated above")),
                    };
                    if time == Timescale::Seconds(Rational::ZERO) {
                        return bad(job.place.clone(), "the time scale is zero");
                    }
                    if couplings.len() == u32::MAX as usize {
                        return bad("couplings", "too many couplings");
                    }
                    couplings.push(Coupling { src, dst, base: b, factor, timescale_s: time, kind: job.kind, bytes: e.bytes, raw: false, span });
                    prov[job.to].made += 1;
                }
            }
        }
    }
    // two entries (or an entry and a link) that give the same (src, dst) are refused by the graph
    Ok((couplings.finish(), prov, removed_at))
}

/// The graph from the unit numbering and the couplings.
fn finish(
    template: &Template,
    instance: &ProblemInstance,
    ctx: &Ctx<'_>,
    unit_of: Vec<Vec<Option<u64>>>,
    next: u64,
    couplings: CouplingList,
    prov: Vec<FieldProvenance>,
    removed_by_geometry_at: Vec<Vec<u32>>,
    notes: Vec<String>,
) -> Result<Instantiated, GraphError> {
    let mut inputs = vec![0u64; next as usize];
    for c in &couplings {
        inputs[c.dst as usize] += 1;
    }
    let mut units: Vec<Unit> = Vec::with_capacity(next as usize);
    let mut fields: Vec<Field> = Vec::with_capacity(template.fields.len());
    let dx = instance.spacing.to_f64();
    for (i, f) in template.fields.iter().enumerate() {
        let period = instance.dt.checked_mul(Rational::from_int(f.every as u64));
        let Some(rate) = period.and_then(|p| Rational::ONE.checked_div(p)) else {
            return bad(format!("fields[{i}]"), "the update rate leaves exact 128-bit rationals");
        };
        for z in 0..ctx.dims[2] {
            for y in 0..ctx.dims[1] {
                for x in 0..ctx.dims[0] {
                    let Some(id) = unit_of[i][ctx.index([x, y, z])] else { continue };
                    let compute = f.compute_base + f.compute_per_input * inputs[id as usize];
                    let mut u = Unit::new(id, i as u32, compute, f.memory, rate);
                    let o = instance.origin;
                    u.pos = Some([o[0] + x as f64 * dx, o[1] + y as f64 * dx, o[2] + z as f64 * dx]);
                    units.push(u);
                }
            }
        }
        fields.push(Field { id: i as u32, reach: f.reach, solve: f.solve, conserved: f.conserved.clone(), label: f.name.clone(), form: f.form, role: crate::coupling::FieldRole::Local });
    }
    // the units of grouped fields at one grid point share a group, numbered by the first field's unit
    for g in &template.groups {
        for p in 0..instance.points() {
            let members: Vec<u64> = g.iter().filter_map(|&f| unit_of[f][p]).collect();
            if members.len() > 1 {
                let number = *members.iter().min().expect("not empty");
                for u in members {
                    units[u as usize].group = Some(number);
                }
            }
        }
    }
    // local time steps: the units of the places that need them take `m` small steps, cost `m` times as much and
    // stay together (a fast region is one constraint group)
    let mut substeps_of_unit = vec![1u32; units.len()];
    if instance.local_time_steps {
        let per_point = substeps(template, instance)?;
        for (f, map) in unit_of.iter().enumerate() {
            for (p, u) in map.iter().enumerate() {
                if let Some(u) = u {
                    substeps_of_unit[*u as usize] = per_point[f][p];
                }
            }
        }
        let fast = |u: u64| substeps_of_unit[u as usize] > 1;
        let mut parent: Vec<usize> = (0..units.len()).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for c in &couplings {
            if fast(c.src) && fast(c.dst) {
                let (a, b) = (find(&mut parent, c.src as usize), find(&mut parent, c.dst as usize));
                if a < b {
                    parent[b] = a;
                } else {
                    parent[a] = b;
                }
            }
        }
        for u in 0..units.len() {
            if fast(u as u64) {
                let root = find(&mut parent, u);
                units[u].compute *= substeps_of_unit[u] as u64;
                units[u].group = Some(root as u64);
            }
        }
    }
    let substeps = substeps_of_unit;
    for (i, m) in instance.marks.iter().enumerate() {
        let Some(u) = unit_of[m.field][m.point] else {
            return bad(format!("marks[{i}]"), "the grid point is inside a solid and has no unit");
        };
        // units were pushed field after field in increasing number
        let unit = &mut units[u as usize];
        if m.sensor.is_some() {
            unit.sensor = m.sensor.clone();
        }
        if m.zone.is_some() {
            unit.zone = m.zone.clone();
        }
        if m.pin.is_some() {
            unit.pin = m.pin.clone();
        }
    }
    let graph = CouplingGraph::from_list(fields, units, couplings)?;
    Ok(Instantiated {
        graph,
        template_sha256: template.sha256_hex(),
        instance_sha256: instance.sha256_hex(),
        provenance: prov,
        unit_of,
        removed_by_geometry_at,
        substeps,
        notes,
    })
}

/// Builds the coupling graph of `template` for `instance`.
///
/// Units: field after field in template order; within a field the grid points in order (x fastest), leaving out
/// solid points of a field that is `Absent` in solids. A unit's position is the origin plus its grid index times
/// the spacing; its rate is `1 / (dt * every)`.
///
/// Couplings: for every unit and every stencil entry, the source at the entry's offset, if that point is in the
/// grid (wrapped when periodic) and has a unit. For a field `Absent` in solids, a coupling that would pass through
/// a solid point on its straight way (a wide stencil across a thin wall) is not made. A coupling whose strength
/// is exactly zero at that place is not made: the value is not read.
pub fn instantiate(template: &Template, instance: &ProblemInstance) -> Result<Instantiated, GraphError> {
    check_instance(template, instance)?;
    let ctx = Ctx { inst: instance, dims: instance.dims(), ndim: Rational::from_int(instance.grid.len() as u64) };
    let mut notes: Vec<String> = Vec::new();
    let (unit_of, next) = number_units(template, &ctx);
    let (couplings, prov, removed_at) = couple(template, instance, &ctx, &unit_of, None, &mut notes)?;
    finish(template, instance, &ctx, unit_of, next, couplings, prov, removed_at, notes).map_err(|e| {
        // on a periodic axis of two points the neighbour on both sides is the same point
        let two = instance.grid.iter().position(|&n| n == 2).filter(|_| instance.boundary == Boundary::Periodic && e.reason.contains("given twice"));
        match two {
            Some(axis) => GraphError::new(format!("grid[{axis}]"), "a periodic axis of 2 points: the neighbours on its two sides are the same point, and two points can have only one coupling; use 1 point, at least 3, or another boundary"),
            None => e,
        }
    })
}

/// The result of [`rebuild`].
#[derive(Clone, Debug, PartialEq)]
pub struct Rebuilt {
    /// The graph for the new instance: equal to what [`instantiate`] gives for it.
    pub result: Instantiated,
    /// `true` when something other than the shape or a coefficient's values changed (the grid, the spacing, the
    /// time step, the boundary, the flow, a reference value), so everything was built again.
    pub full: bool,
    /// Grid points whose solid flag or coefficient value changed.
    pub changed_points: u64,
    /// Grid points whose couplings were computed again (the changed points and those a stencil away).
    pub recomputed_points: u64,
    /// Couplings taken over from the old graph without computing them again.
    pub reused_couplings: u64,
}

/// Builds the graph for `new_instance` from the graph `old` of `old_instance`, computing again only where the
/// shape (a door opened, furniture moved) or a coefficient's value changed: the couplings into the grid points
/// within one stencil of a changed point. Everything else is taken over from `old`. The result equals
/// [`instantiate`]`(template, new_instance)`; unit numbers are counted again, because they have no gaps.
pub fn rebuild(template: &Template, old_instance: &ProblemInstance, old: &Instantiated, new_instance: &ProblemInstance) -> Result<Rebuilt, GraphError> {
    check_instance(template, new_instance)?;
    let n = new_instance.points();
    let same_frame = old_instance.grid == new_instance.grid
        && old_instance.spacing == new_instance.spacing
        && old_instance.dt == new_instance.dt
        && old_instance.boundary == new_instance.boundary
        && old_instance.flow_negative == new_instance.flow_negative
        && old_instance.origin == new_instance.origin
        && old_instance.marks == new_instance.marks
        && !old_instance.local_time_steps
        && !new_instance.local_time_steps
        && old_instance.timescale_s == new_instance.timescale_s
        && old_instance.coefficients.len() == new_instance.coefficients.len()
        && old_instance.coefficients.iter().zip(&new_instance.coefficients).all(|((an, a), (bn, b))| an == bn && a.reference == b.reference)
        && old.template_sha256 == template.sha256_hex()
        && old.unit_of.len() == template.fields.len()
        && old.unit_of.iter().all(|m| m.len() == n)
        && old.removed_by_geometry_at.len() == template.fields.len()
        && old.removed_by_geometry_at.iter().all(|m| m.len() == n);
    if !same_frame {
        let result = instantiate(template, new_instance)?;
        return Ok(Rebuilt { result, full: true, changed_points: n as u64, recomputed_points: n as u64, reused_couplings: 0 });
    }
    let ctx = Ctx { inst: new_instance, dims: new_instance.dims(), ndim: Rational::from_int(new_instance.grid.len() as u64) };
    let old_ctx = Ctx { inst: old_instance, dims: ctx.dims, ndim: ctx.ndim };
    // where something changed
    let mut changed = vec![false; n];
    for (p, c) in changed.iter_mut().enumerate() {
        *c = ctx.solid(p) != old_ctx.solid(p)
            || old_instance.coefficients.values().zip(new_instance.coefficients.values()).any(|(a, b)| match (&a.values, &b.values) {
                (None, None) => false,
                (Some(x), Some(y)) => x[p] != y[p],
                (Some(x), None) => x[p] != b.reference,
                (None, Some(y)) => y[p] != a.reference,
            });
    }
    // the grid points a stencil away from a change
    let radius = template.fields.iter().flat_map(|f| f.stencil.iter()).chain(template.links.iter().map(|l| &l.entry)).map(|e| e.span()).max().unwrap_or(0) as i32;
    let mut affected = vec![false; n];
    for z in 0..ctx.dims[2] {
        for y in 0..ctx.dims[1] {
            for x in 0..ctx.dims[0] {
                if !changed[ctx.index([x, y, z])] {
                    continue;
                }
                for dz in -radius..=radius {
                    for dy in -radius..=radius {
                        for dx in -radius..=radius {
                            if let Some(q) = ctx.shifted([x, y, z], [dx, dy, dz], 1) {
                                affected[ctx.index(q)] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut notes = old.notes.clone();
    let (unit_of, next) = number_units(template, &ctx);
    let (couplings, added, removed_new) = couple(template, new_instance, &ctx, &unit_of, Some(&affected), &mut notes)?;
    let (_, taken, _) = couple(template, old_instance, &old_ctx, &old.unit_of, Some(&affected), &mut Vec::new())?;
    // the per-place counts: the old ones where nothing was computed again, the new ones elsewhere
    let mut removed_at = old.removed_by_geometry_at.clone();
    for (f, per_point) in removed_at.iter_mut().enumerate() {
        for (p, slot) in per_point.iter_mut().enumerate() {
            if affected[p] {
                *slot = removed_new[f][p];
            }
        }
    }
    // the old couplings into the other points, with the new unit numbers
    let mut place = vec![(0usize, 0usize); old.graph.len()];
    for (f, map) in old.unit_of.iter().enumerate() {
        for (p, u) in map.iter().enumerate() {
            if let Some(u) = u {
                place[*u as usize] = (f, p);
            }
        }
    }
    let mut reused = 0u64;
    let mut couplings = Collector::after(couplings, 0);
    for c in old.graph.couplings() {
        let (df, dp) = place[c.dst as usize];
        if affected[dp] {
            continue;
        }
        let (sf, sp) = place[c.src as usize];
        let (Some(dst), Some(src)) = (unit_of[df][dp], unit_of[sf][sp]) else {
            return bad("rebuild", "the old graph does not belong to the old instance");
        };
        couplings.push(Coupling { src, dst, ..c.clone() });
        reused += 1;
    }
    let mut prov = old.provenance.clone();
    for ((p, a), t) in prov.iter_mut().zip(&added).zip(&taken) {
        let swap = |old: u64, plus: u64, minus: u64| (old + plus).checked_sub(minus);
        let (Some(possible), Some(made), Some(geometry), Some(coefficient)) = (
            swap(p.possible, a.possible, t.possible),
            swap(p.made, a.made, t.made),
            swap(p.removed_by_geometry, a.removed_by_geometry, t.removed_by_geometry),
            swap(p.removed_by_coefficient, a.removed_by_coefficient, t.removed_by_coefficient),
        ) else {
            return bad("rebuild", "the old graph does not belong to the old instance");
        };
        *p = FieldProvenance { field: p.field, possible, made, removed_by_geometry: geometry, removed_by_coefficient: coefficient };
    }
    let result = finish(template, new_instance, &ctx, unit_of, next, couplings.finish(), prov, removed_at, notes)?;
    Ok(Rebuilt {
        result,
        full: false,
        changed_points: changed.iter().filter(|&&c| c).count() as u64,
        recomputed_points: affected.iter().filter(|&&a| a).count() as u64,
        reused_couplings: reused,
    })
}

/// Evaluates every stability condition of `template` at its strictest place of `instance` (the largest value for
/// a `<=` condition, the smallest for a `>` one, over the faces between neighbouring grid points when a
/// coefficient varies).
pub fn stability(template: &Template, instance: &ProblemInstance) -> Result<Vec<StabilityEvidence>, GraphError> {
    check_instance(template, instance)?;
    let ctx = Ctx { inst: instance, dims: instance.dims(), ndim: Rational::from_int(instance.grid.len() as u64) };
    let mut out = Vec::new();
    for (i, f) in template.fields.iter().enumerate() {
        for (k, s) in f.stability.iter().enumerate() {
            if s.axis.is_some_and(|a| a as usize >= instance.grid.len()) {
                continue;
            }
            let place = format!("fields[{i}].stability[{k}]");
            let err = |r: String| GraphError::new(place.clone(), r);
            let limit = s.limit.eval(&|v| ctx.var(v, None)).map_err(err)?;
            let mut value = s.value.eval(&|v| ctx.var(v, None)).map_err(err)?;
            if ctx.varies(&s.value) {
                let mut worst: Option<Rational> = None;
                for p in 0..instance.points() {
                    if f.in_solid == InSolid::Absent && ctx.solid(p) {
                        continue;
                    }
                    // the point's own value: the face rule with itself
                    let v = s.value.eval(&|v| ctx.var(v, Some((p, p)))).map_err(err)?;
                    worst = Some(match worst {
                        None => v,
                        Some(w) if s.above => w.min(v),
                        Some(w) => w.max(v),
                    });
                }
                if let Some(w) = worst {
                    value = w;
                }
            }
            let holds = if s.above { value > limit } else { value <= limit };
            out.push(StabilityEvidence {
                field: i as u32,
                quantity: s.quantity.clone(),
                value,
                limit,
                above: s.above,
                necessary_only: s.necessary_only,
                holds,
            });
        }
    }
    Ok(out)
}

/// The stability check before a split or a run (REQ-ST-2, REQ-ST-3): every condition of every field, at its
/// strictest place.
///
/// - A condition that does not hold stops with `E_UNSTABLE`, naming the condition, the value and the limit (the
///   first such condition in field order).
/// - A field with no condition that is not marked [`FieldTemplate::unconditional`] cannot be verified: it stops
///   with `E_STABILITY_UNVERIFIED` unless `allow_unverified` is set.
///
/// Returns the evidence to record (exact values; the wave equation's in the squared form `(c dt / dx)²` against
/// `1 / d`) and whether the whole template counts as verified. A condition that is necessary but not sufficient
/// (the lattice Boltzmann relaxation time) is evidence, with its flag, and does not stop the run when it holds.
pub fn check_stability(template: &Template, instance: &ProblemInstance, allow_unverified: bool) -> Result<StabilityCheck, crate::error::SplitError> {
    use crate::error::SplitError;
    let mut evidence = stability(template, instance)?;
    let mut method = "explicit_step_limit";
    let mut max_substeps = 1u32;
    if instance.local_time_steps {
        // a condition that the whole step breaks holds for the small steps of the places that take them
        let per_point = substeps(template, instance)?;
        if per_point.iter().flatten().any(|&m| m > 1) {
            let small = with_substeps(template, instance, &per_point)?;
            for (e, v) in evidence.iter_mut().zip(small).filter(|(e, _)| !e.holds && !e.above) {
                let m = per_point[e.field as usize].iter().copied().max().unwrap_or(1);
                if let (true, Some(v)) = (m > 1, v) {
                    e.value = v;
                    e.holds = e.value <= e.limit;
                    method = "multirate-local-cfl";
                    max_substeps = max_substeps.max(m);
                }
            }
        }
    }
    if let Some(e) = evidence.iter().find(|e| !e.holds) {
        let relation = if e.above { ">" } else { "<=" };
        return Err(SplitError::unstable(format!("{} {relation} {}", e.quantity, e.limit), e.value.text(), e.limit.text()));
    }
    let mut verified = true;
    for (i, f) in template.fields.iter().enumerate() {
        if !evidence.iter().any(|e| e.field == i as u32) && !f.unconditional {
            verified = false;
            if !allow_unverified {
                return Err(SplitError::stability_unverified(format!("field {i} has no stability condition and is not marked as stable for every time step")));
            }
        }
    }
    Ok(StabilityCheck { evidence, verified, method, max_substeps })
}

/// The result of [`check_stability`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StabilityCheck {
    pub evidence: Vec<StabilityEvidence>,
    /// Every field has conditions that hold, or needs none. `false` only when `allow_unverified` let a field
    /// without conditions through.
    pub verified: bool,
    /// `explicit_step_limit`, or `multirate-local-cfl` when places take small steps of their own.
    pub method: &'static str,
    /// The most small steps a place takes within one step (1 without local time steps).
    pub max_substeps: u32,
}

/// For a run that takes whole steps everywhere: `E_MODE_UNSUPPORTED` when places of the instance need small steps
/// of their own ([`substeps`]); with whole steps such a run would not be stable. Those problems run with
/// [`crate::multirate_run`].
pub fn whole_steps_only(template: &Template, instance: &ProblemInstance) -> Result<(), crate::error::SplitError> {
    if !instance.local_time_steps {
        return Ok(());
    }
    match check_stability(template, instance, true)?.max_substeps {
        1 => Ok(()),
        m => Err(crate::error::SplitError::mode_unsupported("exact", format!("some places need {m} small steps within one step (local_time_steps), and this run takes whole steps only: multirate_run is for them"))),
    }
}

/// How many small steps each grid point of each field takes within one step when the instance allows local time
/// steps: `substeps[field][grid point]`. A place where a stability condition `value <= limit` does not hold with
/// the whole time step is a fast place. Fast places that touch (one reads the other) take their small steps together
/// and are one region: each takes the same number `m` of steps of `dt / m`, the smallest whole number with which the
/// condition holds at the region's strictest place. Regions that do not touch have numbers of their own; all other
/// places take 1. Defined for conditions whose value is proportional to the time step (explicit diffusion); a condition
/// of another form that does not hold is an error.
pub fn substeps(template: &Template, instance: &ProblemInstance) -> Result<Vec<Vec<u32>>, GraphError> {
    check_instance(template, instance)?;
    let ctx = Ctx { inst: instance, dims: instance.dims(), ndim: Rational::from_int(instance.grid.len() as u64) };
    let n = instance.points();
    let mut out = vec![vec![1u32; n]; template.fields.len()];
    for (i, f) in template.fields.iter().enumerate() {
        // the small steps each place needs for itself
        let mut needs = vec![1u32; n];
        for (k, s) in f.stability.iter().enumerate() {
            if s.above || s.axis.is_some_and(|a| a as usize >= instance.grid.len()) {
                continue;
            }
            let place = format!("fields[{i}].stability[{k}]");
            let err = |r: String| GraphError::new(place.clone(), r);
            let limit = s.limit.eval(&|v| ctx.var(v, None)).map_err(err)?;
            let linear = !s.value.sqrt && s.value.powers.iter().filter(|(v, _)| v == "dt").map(|(_, p)| *p).sum::<i32>() == 1;
            for p in 0..n {
                if f.in_solid == InSolid::Absent && ctx.solid(p) {
                    continue;
                }
                let v = s.value.eval(&|v| ctx.var(v, Some((p, p)))).map_err(err)?;
                if v <= limit {
                    continue;
                }
                if !linear || limit.is_zero() {
                    return bad(place, "local time steps are defined for a condition proportional to the time step");
                }
                // the smallest m with v / m <= limit
                let ratio = v.checked_div(limit).ok_or_else(|| GraphError::new(place.clone(), "the ratio to the limit leaves exact 128-bit rationals"))?;
                let m = ratio.num().div_ceil(ratio.den());
                if m > u32::MAX as u128 {
                    return bad(place, "too many small steps");
                }
                needs[p] = needs[p].max(m as u32);
            }
        }
        // region by region: every fast place reached from this one over the field's stencil, either way
        let offsets: Vec<[i32; 3]> = f.stencil.iter().filter_map(|e| offset_of(e, instance)).collect();
        for first in 0..n {
            if needs[first] == 1 || out[i][first] > 1 {
                continue;
            }
            out[i][first] = needs[first];
            let mut region = vec![first];
            let (mut at, mut m) = (0, needs[first]);
            while at < region.len() {
                let p = region[at];
                at += 1;
                let c = [p % ctx.dims[0], p / ctx.dims[0] % ctx.dims[1], p / (ctx.dims[0] * ctx.dims[1])];
                for q in offsets.iter().flat_map(|&off| [1, -1].map(|way| ctx.shifted(c, off, way))).flatten().map(|c| ctx.index(c)) {
                    if needs[q] > 1 && out[i][q] == 1 {
                        out[i][q] = needs[q];
                        m = m.max(needs[q]);
                        region.push(q);
                    }
                }
            }
            for p in region {
                out[i][p] = m;
            }
        }
    }
    Ok(out)
}

/// The largest value of every stability condition with the small steps of `per_point`, in the order of
/// [`stability`]'s evidence: at every place the value of the whole step over the number of small steps there.
fn with_substeps(template: &Template, instance: &ProblemInstance, per_point: &[Vec<u32>]) -> Result<Vec<Option<Rational>>, GraphError> {
    let ctx = Ctx { inst: instance, dims: instance.dims(), ndim: Rational::from_int(instance.grid.len() as u64) };
    let mut out = Vec::new();
    for (i, f) in template.fields.iter().enumerate() {
        for (k, s) in f.stability.iter().enumerate().filter(|(_, s)| s.axis.is_none_or(|a| (a as usize) < instance.grid.len())) {
            let mut worst: Option<Rational> = None;
            for p in (0..instance.points()).filter(|&p| !(f.in_solid == InSolid::Absent && ctx.solid(p))) {
                let place = || format!("fields[{i}].stability[{k}]");
                let v = s.value.eval(&|v| ctx.var(v, Some((p, p)))).map_err(|r| GraphError::new(place(), r))?;
                let v = v.checked_div(Rational::from_int(per_point[i][p] as u64)).ok_or_else(|| GraphError::new(place(), "the value of a small step leaves exact 128-bit rationals"))?;
                worst = Some(worst.map_or(v, |w| w.max(v)));
            }
            out.push(worst);
        }
    }
    Ok(out)
}

/// The templates of Dyne's built-in solvers and of the equations a split is checked against.
///
/// Every template is written for three dimensions; on a grid of fewer, the entries along the missing axes are left
/// out. Coefficient names are given with each template. A value on the wire is one `f64` (8 bytes) unless said
/// otherwise.
pub mod equations {
    use super::*;

    const AXES: [[i32; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

    fn r(n: u128, d: u128) -> Rational {
        Rational::new(n, d).expect("a constant")
    }

    fn both_ways(strength: impl Fn(usize) -> Formula, timescale: impl Fn(usize) -> Option<Formula>, reach: i32, bytes: u64) -> Vec<StencilEntry> {
        let mut out = Vec::new();
        for (a, e) in AXES.iter().enumerate() {
            for sign in [-1, 1] {
                let off = [e[0] * sign * reach, e[1] * sign * reach, e[2] * sign * reach];
                out.push(StencilEntry::new(off, strength(a), timescale(a), bytes));
            }
        }
        out
    }

    fn field(name: &str, stencil: Vec<StencilEntry>) -> FieldTemplate {
        FieldTemplate {
            name: name.to_string(),
            stencil,
            kind: Kind::Flux,
            reach: Reach::Finite { hops: 1 },
            conserved: None,
            stability: Vec::new(),
            unconditional: false,
            solve: Solve::Explicit,
            in_solid: InSolid::Absent,
            every: 1,
            compute_base: 2,
            compute_per_input: 2,
            memory: 8,
            form: ExchangeForm::Values,
        }
    }

    /// The grid's links and nothing else: every point coupled to its neighbours along the axes, both ways, with
    /// strength 1, kind `Info`, no time scale, reach 1 hop, no conserved quantity, no stability condition. No
    /// coefficients. It carries no information about an equation: a control to compare a split with, to see that
    /// the split of a real equation uses more than the grid's connectivity.
    pub fn grid_links() -> Template {
        let one = Formula::constant(Rational::ONE);
        let mut f = field("grid links", both_ways(|_| one.clone(), |_| None, 1, 8));
        f.kind = Kind::Info;
        f.unconditional = true;
        Template::single(f)
    }

    /// Explicit heat conduction (isotropic). Coefficient `alpha` (m²/s). Strength `alpha dt / dx²`, time scale
    /// `dx² / alpha`, flux couplings, reach 1 hop, stable when `alpha dt / dx² <= 1 / (2 d)`.
    pub fn heat() -> Template {
        let s = Formula::of(&[("alpha", 1), ("dt", 1), ("dx", -2)]);
        let mut f = field("heat", both_ways(|_| s.clone(), |_| Some(Formula::of(&[("dx", 2), ("alpha", -1)])), 1, 8));
        f.form = ExchangeForm::Flux;
        f.conserved = Some("heat".to_string());
        f.stability = vec![Stability {
            quantity: "alpha dt / dx^2".to_string(),
            value: s.clone(),
            limit: Formula::new(r(1, 2), &[("ndim", -1)]),
            above: false,
            necessary_only: false,
            axis: None,
        }];
        Template::single(f)
    }

    /// Explicit wave equation. Coefficient `c` (m/s). Strength `(c dt / dx)²`, time scale `dx / c`, flux
    /// couplings, reach 1 hop, stable when `(c dt / dx)² <= 1 / d`. A unit keeps the current and the previous
    /// value.
    pub fn wave() -> Template {
        let s = Formula::of(&[("c", 2), ("dt", 2), ("dx", -2)]);
        let mut f = field("wave", both_ways(|_| s.clone(), |_| Some(Formula::of(&[("dx", 1), ("c", -1)])), 1, 8));
        f.form = ExchangeForm::Flux;
        f.memory = 16;
        f.stability = vec![Stability {
            quantity: "(c dt / dx)^2".to_string(),
            value: s.clone(),
            limit: Formula::of(&[("ndim", -1)]),
            above: false,
            necessary_only: false,
            axis: None,
        }];
        Template::single(f)
    }

    /// Masses joined by springs (central differences). Coefficients `k` (N/m) and `m` (kg). Strength
    /// `k dt² / m`, time scale `sqrt(m / k)`, flux couplings, stable when `dt <= 2 / omega_max`, that is
    /// `k dt² / m <= 1 / d` on a lattice with springs along each axis.
    pub fn vibration() -> Template {
        let s = Formula::of(&[("k", 1), ("dt", 2), ("m", -1)]);
        let mut f = field("vibration", both_ways(|_| s.clone(), |_| Some(Formula::of(&[("m", 1), ("k", -1)]).sqrt()), 1, 8));
        f.form = ExchangeForm::Flux;
        f.memory = 16;
        f.conserved = Some("momentum".to_string());
        f.stability = vec![Stability {
            quantity: "k dt^2 / m".to_string(),
            value: s.clone(),
            limit: Formula::of(&[("ndim", -1)]),
            above: false,
            necessary_only: false,
            axis: None,
        }];
        Template::single(f)
    }

    /// The lattice Boltzmann method (BGK; nine directions in 2D, nineteen in 3D). Coefficient `tau` (the
    /// relaxation time in steps). A neighbour's populations move in whole (strength 1) within one step (time
    /// scale `dt`). A coupling carries what the solver sends for a unit: all nineteen populations of the cell
    /// (152 bytes), across a face and across an edge alike. Flux couplings, reach 1 hop. `tau > 1/2` is
    /// necessary, not sufficient.
    pub fn lbm() -> Template {
        let one = Formula::constant(Rational::ONE);
        let dt = Some(Formula::of(&[("dt", 1)]));
        let mut stencil = both_ways(|_| one.clone(), |_| dt.clone(), 1, 152);
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            for (sa, sb) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                let mut off = [0; 3];
                off[a] = sa;
                off[b] = sb;
                stencil.push(StencilEntry::new(off, one.clone(), dt.clone(), 152));
            }
        }
        let mut f = field("lattice Boltzmann", stencil);
        f.memory = 19 * 8;
        f.compute_base = 60;
        f.compute_per_input = 4;
        f.conserved = Some("mass".to_string());
        f.stability = vec![Stability {
            quantity: "tau".to_string(),
            value: Formula::of(&[("tau", 1)]),
            limit: Formula::constant(r(1, 2)),
            above: true,
            necessary_only: true,
            axis: None,
        }];
        Template::single(f)
    }

    /// The lattice Boltzmann method on a 2D grid (nine directions): as [`lbm`], with what a 2D solver keeps and
    /// sends: nine populations per cell (72 bytes).
    pub fn lbm2d() -> Template {
        let mut t = lbm();
        let f = &mut t.fields[0];
        f.name = "lattice Boltzmann (2D)".to_string();
        f.memory = 9 * 8;
        // (the collision's work is per population: 60 for nineteen)
        f.compute_base = 28;
        for e in f.stencil.iter_mut() {
            e.bytes = 72;
        }
        t
    }

    /// The airflow with a quantity it carries (a gas concentration, a temperature): field 0 is the lattice
    /// Boltzmann airflow (2D: [`lbm2d`]; on a 3D grid give `three_d = true` for [`lbm`]), field 1 the carried scalar,
    /// moved by the upwind scheme with the airflow's velocity. A cell's two units share a group. The scalar reads
    /// its neighbours along the axes either way (the flow can turn), with strength `u_ref dt / dx` for the
    /// coefficient `u_ref`, the largest speed expected (the real speeds are the airflow's result), and it reads the
    /// airflow's populations of its own cell and of those neighbours (the face velocities). Coefficients: `tau`,
    /// `u_ref`. Run by `transport_run`.
    pub fn lbm_with_scalar(three_d: bool) -> Template {
        let mut t = if three_d { lbm() } else { lbm2d() };
        let air_bytes = t.fields[0].stencil[0].bytes;
        let s = Formula::of(&[("u_ref", 1), ("dt", 1), ("dx", -1)]);
        let mut scalar = field("carried scalar", both_ways(|_| s.clone(), |_| Some(Formula::of(&[("dx", 1), ("u_ref", -1)])), 1, 8));
        scalar.conserved = Some("concentration".to_string());
        scalar.stability = vec![Stability {
            quantity: "u_ref dt / dx".to_string(),
            value: s.clone(),
            limit: Formula::of(&[("ndim", -1)]),
            above: false,
            necessary_only: false,
            axis: None,
        }];
        let one = Formula::constant(Rational::ONE);
        let dt = Some(Formula::of(&[("dt", 1)]));
        let mut links = vec![FieldLink { from: 0, to: 1, entry: StencilEntry::new([0, 0, 0], one.clone(), dt.clone(), air_bytes), kind: Kind::Info }];
        for e in AXES {
            for sign in [-1, 1] {
                links.push(FieldLink { from: 0, to: 1, entry: StencilEntry::new([e[0] * sign, e[1] * sign, e[2] * sign], one.clone(), dt.clone(), air_bytes), kind: Kind::Info });
            }
        }
        t.fields.push(scalar);
        t.links = links;
        t.groups = vec![vec![0, 1]];
        t
    }

    /// Diffusion that passes more easily along some axes. Coefficients `alpha_x`, `alpha_y`, `alpha_z` (m²/s).
    /// As [`heat`], with each axis' own coefficient; stable when every `alpha_a dt / dx² <= 1 / (2 d)`.
    pub fn anisotropic_diffusion() -> Template {
        const NAMES: [&str; 3] = ["alpha_x", "alpha_y", "alpha_z"];
        let s = |a: usize| Formula::of(&[(NAMES[a], 1), ("dt", 1), ("dx", -2)]);
        let mut f = field("anisotropic diffusion", both_ways(s, |a| Some(Formula::of(&[("dx", 2), (NAMES[a], -1)])), 1, 8));
        f.conserved = Some("heat".to_string());
        f.stability = (0..3)
            .map(|a| Stability {
                quantity: format!("{} dt / dx^2", NAMES[a]),
                value: s(a),
                limit: Formula::new(r(1, 2), &[("ndim", -1)]),
                above: false,
                necessary_only: false,
                axis: Some(a as u8),
            })
            .collect();
        Template::single(f)
    }

    /// Advection with the first-order upwind scheme: a unit reads only its upstream neighbour along each axis.
    /// Coefficients `u_x`, `u_y`, `u_z` (the speeds, m/s, without sign; the directions are the instance's
    /// `flow_negative`). Strength `u dt / dx`, time scale `dx / u`, flux couplings, reach 1 hop, stable when every
    /// `u_a dt / dx <= 1 / d`. An axis with speed zero gives no coupling.
    pub fn advection_upwind() -> Template {
        const NAMES: [&str; 3] = ["u_x", "u_y", "u_z"];
        let mut stencil = Vec::new();
        let mut stability = Vec::new();
        for (a, e) in AXES.iter().enumerate() {
            let s = Formula::of(&[(NAMES[a], 1), ("dt", 1), ("dx", -1)]);
            let mut entry = StencilEntry::new([-e[0], -e[1], -e[2]], s.clone(), Some(Formula::of(&[("dx", 1), (NAMES[a], -1)])), 8);
            entry.upstream = Some(a as u8);
            stencil.push(entry);
            stability.push(Stability {
                quantity: format!("{} dt / dx", NAMES[a]),
                value: s,
                limit: Formula::of(&[("ndim", -1)]),
                above: false,
                necessary_only: false,
                axis: Some(a as u8),
            });
        }
        let mut f = field("advection", stencil);
        f.conserved = Some("mass".to_string());
        f.stability = stability;
        Template::single(f)
    }

    /// The Poisson equation, solved by iteration within a step. No coefficients. One sweep reads the neighbours
    /// with weight `1 / (2 d)`; the solution depends on every point, so the reach is global and the step is
    /// iterative. Flux couplings (the gradient through a face); the coupling acts within one step (time scale
    /// `dt`).
    pub fn poisson() -> Template {
        let s = Formula::new(r(1, 2), &[("ndim", -1)]);
        let mut f = field("Poisson", both_ways(|_| s.clone(), |_| Some(Formula::of(&[("dt", 1)])), 1, 8));
        f.reach = Reach::Global;
        f.solve = Solve::Iterative;
        f.unconditional = true;
        Template::single(f)
    }

    /// A fourth-order equation, `du/dt = -kappa * laplacian(laplacian(u))`, explicit. Coefficient `kappa` (m⁴/s).
    /// The stencil is wide: neighbours (weight `4 d`), in-plane diagonals (weight 2) and the points two away along
    /// each axis (weight 1), each times `kappa dt / dx⁴`; time scale `dx⁴ / kappa`; reach 2 hops; stable when
    /// `kappa dt d² / dx⁴ <= 1 / 8`.
    pub fn fourth_order() -> Template {
        let unit = [("kappa", 1), ("dt", 1), ("dx", -4)];
        let time = Some(Formula::of(&[("dx", 4), ("kappa", -1)]));
        let near = Formula::new(Rational::from_int(4), &[("kappa", 1), ("dt", 1), ("dx", -4), ("ndim", 1)]);
        let mut stencil = both_ways(|_| near.clone(), |_| time.clone(), 1, 8);
        stencil.extend(both_ways(|_| Formula::of(&unit), |_| time.clone(), 2, 8));
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            for (sa, sb) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                let mut off = [0; 3];
                off[a] = sa;
                off[b] = sb;
                stencil.push(StencilEntry::new(off, Formula::new(Rational::from_int(2), &unit), time.clone(), 8));
            }
        }
        let mut f = field("fourth order", stencil);
        f.reach = Reach::Finite { hops: 2 };
        f.conserved = Some("mass".to_string());
        f.stability = vec![Stability {
            quantity: "kappa dt d^2 / dx^4".to_string(),
            value: Formula::of(&[("kappa", 1), ("dt", 1), ("dx", -4), ("ndim", 2)]),
            limit: Formula::constant(r(1, 8)),
            above: false,
            necessary_only: false,
            axis: None,
        }];
        Template::single(f)
    }

    /// Two fields coupled one way: a source field (field 0: heat with coefficient `alpha_source`, updated every
    /// `source_every` steps) drives a second field (field 1: heat with coefficient `alpha`) at the same point,
    /// with rate `gamma` (1/s): strength `gamma dt`, time scale `1 / gamma`, an information coupling. Nothing
    /// flows back, so the source is computed first.
    pub fn one_way_pair(source_every: u32) -> Template {
        let heat_with = |name: &str, alpha: &str| {
            let s = Formula::of(&[(alpha, 1), ("dt", 1), ("dx", -2)]);
            let mut f = field(name, both_ways(|_| s.clone(), |_| Some(Formula::of(&[("dx", 2), (alpha, -1)])), 1, 8));
            f.conserved = Some("heat".to_string());
            f.stability = vec![Stability {
                quantity: format!("{alpha} dt / dx^2"),
                value: s.clone(),
                limit: Formula::new(r(1, 2), &[("ndim", -1)]),
                above: false,
                necessary_only: false,
                axis: None,
            }];
            f
        };
        let mut source = heat_with("source", "alpha_source");
        source.every = source_every;
        // the source's own step spans `every` time steps
        if source_every > 1 {
            let k = Rational::from_int(source_every as u64);
            for e in &mut source.stencil {
                e.strength.scale = k;
            }
            for s in &mut source.stability {
                s.value.scale = k;
            }
        }
        let driven = heat_with("driven", "alpha");
        let link = FieldLink {
            from: 0,
            to: 1,
            entry: StencilEntry::new([0, 0, 0], Formula::of(&[("gamma", 1), ("dt", 1)]), Some(Formula::of(&[("gamma", -1)])), 8),
            kind: Kind::Info,
        };
        Template { fields: vec![source, driven], links: vec![link], groups: Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::equations::*;
    use super::*;
    use crate::dcg;

    fn r(n: u128, d: u128) -> Rational {
        Rational::new(n, d).unwrap()
    }

    /// A 8 x 6 grid, spacing 0.05 m, dt 1 ms.
    fn box2d() -> ProblemInstance {
        ProblemInstance::new(&[8, 6], Rational::parse("0.05").unwrap(), Rational::parse("0.001").unwrap())
    }

    #[test]
    fn heat_has_the_analytic_attributes() {
        let inst = box2d().with("alpha", Rational::parse("0.5").unwrap());
        let out = instantiate(&heat(), &inst).unwrap();
        let g = &out.graph;
        assert_eq!(g.len(), 48);
        // 2 * (7 * 6 + 8 * 5) directed couplings
        assert_eq!(g.couplings().len(), 164);
        let c = g.coupling(0, 1).unwrap();
        // r = 0.5 * 0.001 / 0.0025 = 1/5; dx^2 / alpha = 1/200 s
        assert_eq!(c.strength(), r(1, 5));
        assert_eq!((c.base, c.factor), (r(1, 5), Rational::ONE));
        assert_eq!(c.timescale_s, Timescale::Seconds(r(1, 200)));
        assert_eq!((c.kind, c.bytes, c.span, c.raw), (Kind::Flux, 8, 1, false));
        assert_eq!(g.fields()[0].reach, Reach::Finite { hops: 1 });
        assert_eq!(g.fields()[0].conserved.as_deref(), Some("heat"));
        assert_eq!(g.unit(0).rate_hz, Rational::from_int(1000));
        assert_eq!(g.unit(9).pos, Some([0.05, 0.05, 0.0]));
        // a corner reads 2 neighbours, an inner point 4
        assert_eq!((g.unit(0).compute, g.unit(9).compute), (6, 10));
        let st = stability(&heat(), &inst).unwrap();
        assert_eq!((st[0].value, st[0].limit, st[0].holds), (r(1, 5), r(1, 4), true));
        assert!(!stability(&heat(), &box2d().with("alpha", Rational::from_int(1))).unwrap()[0].holds);
    }

    #[test]
    fn wave_vibration_and_lbm() {
        // c dt / dx = 10 * 0.001 / 0.05 = 1/5
        let w = instantiate(&wave(), &box2d().with("c", Rational::from_int(10))).unwrap();
        let c = w.graph.coupling(0, 1).unwrap();
        assert_eq!((c.strength(), c.timescale_s, c.kind), (r(1, 25), Timescale::Seconds(r(1, 200)), Kind::Flux));
        assert_eq!(w.graph.fields()[0].reach, Reach::Finite { hops: 1 });

        // k dt^2 / m = 40000 * 1e-6 / 1 = 1/25; sqrt(m / k) = 1/200
        let inst = box2d().with("k", Rational::from_int(40000)).with("m", Rational::ONE);
        let v = instantiate(&vibration(), &inst).unwrap();
        let c = v.graph.coupling(0, 1).unwrap();
        assert_eq!((c.strength(), c.timescale_s, c.kind), (r(1, 25), Timescale::Seconds(r(1, 200)), Kind::Flux));
        assert_eq!(v.notes.len(), 1);
        assert!(stability(&vibration(), &inst).unwrap()[0].holds);

        let inst = box2d().with("tau", r(4, 5));
        let l = instantiate(&lbm(), &inst).unwrap();
        // an inner point of the nine-direction lattice reads its 8 neighbours
        assert_eq!(l.graph.in_edges(9).count(), 8);
        assert_eq!(l.graph.coupling(0, 9).unwrap().bytes, 152);
        assert_eq!(l.graph.coupling(1, 9).unwrap().bytes, 152);
        assert!(l.graph.couplings().iter().all(|c| c.kind == Kind::Flux));
        let st = &stability(&lbm(), &inst).unwrap()[0];
        assert!(st.holds && st.necessary_only && st.above);
        assert!(!stability(&lbm(), &box2d().with("tau", r(1, 2))).unwrap()[0].holds);
    }

    #[test]
    fn coefficients_that_vary_give_a_factor_per_coupling() {
        let mut inst = box2d().with("alpha", r(1, 2));
        // the right half conducts ten times less
        let values: Vec<Rational> = (0..48).map(|p| if p % 8 < 4 { r(1, 2) } else { r(1, 20) }).collect();
        inst.coefficients.get_mut("alpha").unwrap().values = Some(values);
        let out = instantiate(&heat(), &inst).unwrap();
        let g = &out.graph;
        assert_eq!((g.coupling(0, 1).unwrap().base, g.coupling(0, 1).unwrap().factor), (r(1, 5), Rational::ONE));
        assert_eq!(g.coupling(5, 6).unwrap().factor, r(1, 10));
        assert_eq!(g.coupling(5, 6).unwrap().strength(), r(1, 50));
        // across the change: the harmonic mean 2ab/(a+b) = 1/11, a factor 2/11, the same both ways
        assert_eq!(g.coupling(3, 4).unwrap().factor, r(2, 11));
        assert_eq!(g.coupling(4, 3).unwrap().strength(), g.coupling(3, 4).unwrap().strength());
        assert_eq!(g.coupling(5, 6).unwrap().timescale_s, Timescale::Seconds(r(1, 20)));
        // only the instance changed
        let uniform = instantiate(&heat(), &box2d().with("alpha", r(1, 2))).unwrap();
        assert_eq!(out.template_sha256, uniform.template_sha256);
        assert_ne!(out.instance_sha256, uniform.instance_sha256);
        assert_ne!(dcg::sha256_hex(g), dcg::sha256_hex(&uniform.graph));
    }

    #[test]
    fn a_zero_coefficient_removes_the_coupling() {
        let mut inst = box2d().with("alpha", r(1, 2));
        let values: Vec<Rational> = (0..48).map(|p| if p % 8 == 4 { Rational::ZERO } else { r(1, 2) }).collect();
        inst.coefficients.get_mut("alpha").unwrap().values = Some(values);
        let out = instantiate(&heat(), &inst).unwrap();
        assert!(out.graph.coupling(3, 4).is_none());
        assert!(out.graph.coupling(4, 12).is_none());
        assert!(out.provenance[0].removed_by_coefficient > 0);
        assert_eq!(out.provenance[0].possible, 164);
        assert_eq!(out.provenance[0].made + out.provenance[0].removed_by_coefficient, 164);
    }

    #[test]
    fn the_display_name_changes_nothing() {
        let inst = box2d().with("alpha", r(1, 2));
        let a = instantiate(&heat(), &inst).unwrap();
        let mut renamed = heat();
        renamed.fields[0].name = "something else".into();
        let b = instantiate(&renamed, &inst).unwrap();
        assert_eq!(a.template_sha256, b.template_sha256);
        assert_eq!(dcg::sha256_hex(&a.graph), dcg::sha256_hex(&b.graph));
        assert_eq!(dcg::canonical(&a.graph), dcg::canonical(&b.graph));
    }

    #[test]
    fn the_seven_equations_differ_in_structure() {
        let alpha = r(1, 2);
        // heat: neighbours both ways, span 1
        let heat_g = instantiate(&heat(), &box2d().with("alpha", alpha)).unwrap().graph;

        // anisotropic: the same sparsity, another strength along y
        let an = instantiate(&anisotropic_diffusion(), &box2d().with("alpha_x", alpha).with("alpha_y", r(1, 20))).unwrap().graph;
        assert_eq!(an.couplings().len(), heat_g.couplings().len());
        assert_eq!(an.coupling(0, 1).unwrap().strength(), r(1, 5));
        assert_eq!(an.coupling(0, 8).unwrap().strength(), r(1, 50));

        // advection along +x only: one-directional couplings
        let adv_inst = box2d().with("u_x", Rational::from_int(10)).with("u_y", Rational::ZERO);
        let adv = instantiate(&advection_upwind(), &adv_inst).unwrap().graph;
        assert_eq!(adv.couplings().len(), 7 * 6);
        assert!(adv.coupling(0, 1).is_some() && adv.coupling(1, 0).is_none() && adv.coupling(0, 8).is_none());
        assert_eq!(adv.coupling(0, 1).unwrap().strength(), r(1, 5));
        // the other way when the flow turns
        let mut back = adv_inst.clone();
        back.flow_negative[0] = true;
        let adv_back = instantiate(&advection_upwind(), &back).unwrap().graph;
        assert!(adv_back.coupling(1, 0).is_some() && adv_back.coupling(0, 1).is_none());

        // Poisson: global reach, iterative
        let po = instantiate(&poisson(), &box2d()).unwrap().graph;
        assert_eq!((po.fields()[0].reach, po.fields()[0].solve), (Reach::Global, Solve::Iterative));
        assert_eq!(po.coupling(0, 1).unwrap().strength(), r(1, 4));

        // fourth order: a wide stencil
        let fo_inst = box2d().with("kappa", Rational::parse("0.00000005").unwrap());
        let fo = instantiate(&fourth_order(), &fo_inst).unwrap().graph;
        assert_eq!(fo.fields()[0].reach, Reach::Finite { hops: 2 });
        assert_eq!(fo.coupling(0, 2).unwrap().span, 2);
        assert_eq!(fo.coupling(0, 9).unwrap().span, 1);
        // inner point (3, 3): 4 near + 4 diagonal + 4 far
        assert_eq!(fo.in_edges(3 + 8 * 3).count(), 12);
        // kappa dt / dx^4 = 5e-8 * 1e-3 / 6.25e-6 = 1/125000; near weight 4 d = 8
        assert_eq!(fo.coupling(0, 2).unwrap().strength(), r(1, 125000));
        assert_eq!(fo.coupling(0, 1).unwrap().strength(), r(8, 125000));
        assert!(stability(&fourth_order(), &fo_inst).unwrap()[0].holds);

        // two fields, one way, the source slower
        let pair_inst = box2d().with("alpha", alpha).with("alpha_source", r(1, 20)).with("gamma", Rational::from_int(2));
        let pair = instantiate(&one_way_pair(4), &pair_inst).unwrap();
        let pg = &pair.graph;
        assert_eq!(pg.len(), 96);
        assert_eq!(pg.one_way_fields(), [(0, 1)]);
        let link = pg.coupling(0, 48).unwrap();
        assert_eq!((link.kind, link.strength(), link.timescale_s), (Kind::Info, r(1, 500), Timescale::Seconds(r(1, 2))));
        assert_eq!((pg.unit(0).rate_hz, pg.unit(48).rate_hz), (Rational::from_int(250), Rational::from_int(1000)));

        // all seven graphs are different
        let wave_g = instantiate(&wave(), &box2d().with("c", Rational::from_int(10))).unwrap().graph;
        let mut hashes: Vec<String> = [&heat_g, &wave_g, &an, &adv, &po, &fo, pg].iter().map(|g| dcg::sha256_hex(g)).collect();
        hashes.sort();
        hashes.dedup();
        assert_eq!(hashes.len(), 7);
    }

    #[test]
    fn solids_part_the_room_and_openings_join_it() {
        // a wall at x = 4 with a door at y = 2
        let mut inst = box2d().with("alpha", r(1, 2));
        let wall: Vec<bool> = (0..48).map(|p| p % 8 == 4 && p / 8 != 2).collect();
        inst.solid = Some(wall);
        let out = instantiate(&heat(), &inst).unwrap();
        let g = &out.graph;
        assert_eq!(g.len(), 48 - 5);
        // the only couplings from x = 3 to x = 4 go through the door
        let door = out.unit_of[0][4 + 8 * 2].unwrap();
        let crossing: Vec<_> = g.couplings().iter().filter(|c| c.dst == door).map(|c| c.src).collect();
        assert_eq!(crossing.len(), 2);
        assert!(out.unit_of[0][4].is_none());
        assert!(out.provenance[0].removed_by_geometry > 0);
        assert_eq!(out.provenance[0].possible, 164);
        assert_eq!(out.provenance[0].made + out.provenance[0].removed_by_geometry, 164);
        // the counts per place: only next to the wall, and they add up to the total
        let at = &out.removed_by_geometry_at[0];
        assert_eq!(at.iter().map(|&c| c as u64).sum::<u64>(), out.provenance[0].removed_by_geometry);
        assert_eq!((at[3], at[5], at[0], at[4 + 8 * 2]), (1, 1, 0, 2));
        // the template did not change
        assert_eq!(out.template_sha256, heat().sha256_hex());

        // a field that exists inside solids keeps every point
        let mut inside = heat();
        inside.fields[0].in_solid = InSolid::Coefficient;
        assert_eq!(instantiate(&inside, &inst).unwrap().graph.len(), 48);

        // a wide stencil does not reach across a thin wall
        let mut fo_inst = inst.clone().with("kappa", Rational::parse("0.00000005").unwrap());
        fo_inst.solid = Some((0..48).map(|p| p % 8 == 4).collect());
        let fo = instantiate(&fourth_order(), &fo_inst).unwrap();
        let (a, b) = (fo.unit_of[0][3].unwrap(), fo.unit_of[0][5].unwrap());
        assert!(fo.graph.coupling(a, b).is_none() && fo.graph.coupling(b, a).is_none());
    }

    #[test]
    fn opening_a_door_rebuilds_only_around_it() {
        // a 24 x 10 room with a wall at x = 12, closed, then with a door at y = 4
        let base = ProblemInstance::new(&[24, 10], r(1, 20), r(1, 1000)).with("alpha", r(1, 2));
        let mut closed = base.clone();
        closed.solid = Some((0..240).map(|p| p % 24 == 12).collect());
        let mut open = closed.clone();
        open.solid.as_mut().unwrap()[12 + 24 * 4] = false;
        for template in [heat(), fourth_order(), one_way_pair(2)] {
            let inst = |i: &ProblemInstance| i.clone().with("kappa", Rational::parse("0.00000005").unwrap()).with("alpha_source", r(1, 20)).with("gamma", r(2, 1));
            let (closed, open) = (inst(&closed), inst(&open));
            let old = instantiate(&template, &closed).unwrap();
            let re = rebuild(&template, &closed, &old, &open).unwrap();
            let fresh = instantiate(&template, &open).unwrap();
            assert_eq!(re.result, fresh);
            assert_eq!(dcg::to_text(&re.result.graph), dcg::to_text(&fresh.graph));
            assert!(!re.full);
            assert_eq!(re.changed_points, 1);
            assert!(re.recomputed_points <= 25 && re.reused_couplings > 0);
            assert_eq!(re.result.template_sha256, old.template_sha256);
            assert_ne!(re.result.instance_sha256, old.instance_sha256);
            // and back
            let back = rebuild(&template, &open, &re.result, &closed).unwrap();
            assert_eq!(back.result, old);
        }
    }

    #[test]
    fn a_changed_coefficient_rebuilds_only_around_it_and_a_changed_grid_everything() {
        let mut a = box2d().with("alpha", r(1, 2));
        a.coefficients.get_mut("alpha").unwrap().values = Some(vec![r(1, 2); 48]);
        let mut b = a.clone();
        b.coefficients.get_mut("alpha").unwrap().values.as_mut().unwrap()[20] = r(1, 20);
        let old = instantiate(&heat(), &a).unwrap();
        let re = rebuild(&heat(), &a, &old, &b).unwrap();
        assert_eq!(re.result, instantiate(&heat(), &b).unwrap());
        assert_eq!((re.full, re.changed_points, re.recomputed_points), (false, 1, 9));
        // nothing changed: nothing computed
        let same = rebuild(&heat(), &a, &old, &a).unwrap();
        assert_eq!((same.result == old, same.recomputed_points, same.reused_couplings), (true, 0, 164));
        // another time step: everything
        let mut c = a.clone();
        c.dt = r(1, 2000);
        let full = rebuild(&heat(), &a, &old, &c).unwrap();
        assert!(full.full);
        assert_eq!(full.result, instantiate(&heat(), &c).unwrap());
    }

    #[test]
    fn grid_links_carry_no_equation() {
        let g = instantiate(&grid_links(), &box2d()).unwrap().graph;
        assert_eq!(g.couplings().len(), 164);
        assert!(g.couplings().iter().all(|c| c.kind == Kind::Info && c.strength() == Rational::ONE && c.span == 1 && c.timescale_s == Timescale::Inf));
        assert_eq!((g.fields()[0].reach, g.fields()[0].solve, g.fields()[0].conserved.clone()), (Reach::Finite { hops: 1 }, Solve::Explicit, None));
        // the same links as heat's, other attributes
        let heat_g = instantiate(&heat(), &box2d().with("alpha", r(1, 2))).unwrap().graph;
        let pairs = |g: &CouplingGraph| g.couplings().iter().map(|c| (c.src, c.dst)).collect::<Vec<_>>();
        assert_eq!(pairs(&g), pairs(&heat_g));
        assert_ne!(dcg::sha256_hex(&g), dcg::sha256_hex(&heat_g));
    }

    #[test]
    fn unstable_and_unverifiable_problems_stop() {
        // r = 1/5 on a 2D grid: holds
        let ok = check_stability(&heat(), &box2d().with("alpha", r(1, 2)), false).unwrap();
        assert!(ok.verified && ok.evidence.len() == 1);
        // r = 2/5 > 1/4
        let e = check_stability(&heat(), &box2d().with("alpha", r(1, 1)), false).unwrap_err();
        assert_eq!(e.code.as_str(), "E_UNSTABLE");
        let text = e.to_json();
        assert!(text.contains("alpha dt / dx^2") && text.contains("2/5") && text.contains("1/4"), "{text}");
        // the strictest place decides
        let mut hot = box2d().with("alpha", r(1, 2));
        let mut values = vec![r(1, 2); 48];
        values[20] = r(1, 1);
        hot.coefficients.get_mut("alpha").unwrap().values = Some(values);
        assert_eq!(check_stability(&heat(), &hot, false).unwrap_err().code.as_str(), "E_UNSTABLE");
        // the wave equation in the squared form: (c dt / dx)² = 16/25 against 1/2
        let e = check_stability(&wave(), &box2d().with("c", Rational::from_int(40)), false).unwrap_err();
        assert!(e.to_json().contains("16/25") && e.to_json().contains("1/2"));
        // the relaxation time at its limit; above it the condition is recorded as necessary only
        assert_eq!(check_stability(&lbm(), &box2d().with("tau", r(1, 2)), false).unwrap_err().code.as_str(), "E_UNSTABLE");
        let l = check_stability(&lbm(), &box2d().with("tau", r(3, 5)), false).unwrap();
        assert!(l.verified && l.evidence[0].necessary_only);
        // nothing to check for an iterated field; a field without conditions cannot be verified
        assert!(check_stability(&poisson(), &box2d(), false).unwrap().verified);
        let mut bare = heat();
        bare.fields[0].stability.clear();
        let inst = box2d().with("alpha", r(1, 2));
        assert_eq!(check_stability(&bare, &inst, false).unwrap_err().code.as_str(), "E_STABILITY_UNVERIFIED");
        assert!(!check_stability(&bare, &inst, true).unwrap().verified);
    }

    #[test]
    fn marks_and_a_time_scale_of_the_problem() {
        let plain = box2d().with("alpha", r(1, 2));
        let mut inst = plain.clone();
        inst.marks = vec![
            PointMark { field: 0, point: 9, sensor: Some("temperature".into()), zone: Some("room-a".into()), pin: None },
            PointMark { field: 0, point: 0, sensor: None, zone: None, pin: Some("mcu-0".into()) },
        ];
        inst.timescale_s = Some(Timescale::Seconds(r(3, 1)));
        let out = instantiate(&heat(), &inst).unwrap();
        assert_eq!(out.graph.sensors(), [(9, "temperature")]);
        assert_eq!(out.graph.zones(), [(9, "room-a")]);
        assert_eq!(out.graph.pins(), [(0, "mcu-0")]);
        assert!(out.graph.couplings().iter().all(|c| c.timescale_s == Timescale::Seconds(r(3, 1)) && c.strength() == r(1, 5)));
        // they are part of the problem, not of the equation
        let base = instantiate(&heat(), &plain).unwrap();
        assert_eq!(out.template_sha256, base.template_sha256);
        assert_ne!(out.instance_sha256, base.instance_sha256);
        assert_ne!(dcg::sha256_hex(&out.graph), dcg::sha256_hex(&base.graph));
        // the order of the marks does not matter
        let mut swapped = inst.clone();
        swapped.marks.reverse();
        assert_eq!(swapped.sha256_hex(), inst.sha256_hex());
        // a mark on a point that has no unit
        let mut walled = inst.clone();
        let mut solid = vec![false; 48];
        solid[9] = true;
        walled.solid = Some(solid);
        assert!(instantiate(&heat(), &walled).is_err());
        let mut off = plain.clone();
        off.marks = vec![PointMark { field: 0, point: 48, sensor: None, zone: None, pin: None }];
        assert!(instantiate(&heat(), &off).is_err());
    }

    #[test]
    fn periodic_grids_wrap() {
        let mut inst = box2d().with("alpha", r(1, 2));
        inst.boundary = Boundary::Periodic;
        let g = instantiate(&heat(), &inst).unwrap().graph;
        assert_eq!(g.couplings().len(), 48 * 4);
        assert!(g.coupling(7, 0).is_some());
    }

    #[test]
    fn missing_values_are_errors() {
        let e = instantiate(&heat(), &box2d()).unwrap_err();
        assert_eq!(e.code, "E_BAD_INPUT");
        assert!(e.reason.contains("alpha"));
        let mut inst = box2d().with("alpha", r(1, 2));
        inst.solid = Some(vec![false; 3]);
        assert!(instantiate(&heat(), &inst).is_err());
        assert!(instantiate(&heat(), &ProblemInstance::new(&[], r(1, 1), r(1, 1))).is_err());
    }

    #[test]
    fn one_two_and_three_dimensions() {
        let a = Rational::parse("0.05").unwrap();
        let dt = Rational::parse("0.001").unwrap();
        for (grid, edges) in [(vec![5u32], 8usize), (vec![5, 4], 2 * (4 * 4 + 5 * 3)), (vec![5, 4, 3], 2 * (4 * 12 + 5 * 3 * 3 + 20 * 2))] {
            let inst = ProblemInstance::new(&grid, a, dt).with("alpha", r(1, 5));
            assert_eq!(instantiate(&heat(), &inst).unwrap().graph.couplings().len(), edges);
        }
    }
}
