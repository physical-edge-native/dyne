//! The four entries, each giving a [`CouplingGraph`] (issue #561).
//!
//! Whatever a problem comes in as, the partitioner gets the same form:
//!
//! 1. **Built-in solvers** ([`builtin`]): heat, wave, vibration and the lattice Boltzmann method, from their
//!    equation templates ([`crate::template::equations`]) and the problem's values, with the attributes declared
//!    analytically.
//! 2. **A solver given vertex by vertex** ([`vertex_model`]): a [`Problem`] for a [`crate::exec::VertexModel`], with
//!    the attributes its author declares.
//! 3. **A dense network** ([`dense_network`], and [`mlp`] for a loaded `.dynm` model, which is also what an ONNX
//!    file becomes after `scripts/onnx_import.py`): one unit per input and per neuron; the coupling from unit `j`
//!    of one layer to unit `i` of the next has strength `|W[i][j]|` and kind `Info`; a weight of exactly zero
//!    gives no coupling.
//! 4. **A body in MJCF** ([`mjcf`]): one unit for the trunk and one per joint; parent and child exchange force
//!    and velocity (`Flux`, both ways); joints tied by an `<equality>` element share a constraint group.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::coupling::{Coupling, CouplingGraph, Declared, Field, GraphError, Kind, Reach, Timescale, Unit};
use crate::rational::Rational;
use crate::structure::{attr, tags};
use crate::template::{equations, instantiate, Instantiated, ProblemInstance, Template};
use crate::Problem;

/// The template of a built-in solver by its name in a problem file: `heat`, `wave`, `vibration`, `lbm`.
pub fn builtin_template(kind: &str) -> Option<Template> {
    match kind {
        "heat" => Some(equations::heat()),
        "wave" => Some(equations::wave()),
        "vibration" => Some(equations::vibration()),
        "lbm" => Some(equations::lbm()),
        _ => None,
    }
}

/// The template of `kind` on a grid of `axes` axes: the lattice Boltzmann method keeps and sends nine populations per cell
/// in two dimensions and nineteen in three.
pub fn template_on(kind: &str, axes: usize) -> Option<Template> {
    match (kind, axes) {
        ("lbm", 2) => Some(equations::lbm2d()),
        _ => builtin_template(kind),
    }
}

/// The names [`equation_template`] knows.
pub const EQUATIONS: [&str; 12] = [
    "heat",
    "wave",
    "vibration",
    "lbm",
    "anisotropic_diffusion",
    "advection_upwind",
    "poisson",
    "fourth_order",
    "one_way_pair",
    "lbm2d",
    "lbm_with_scalar",
    "lbm_with_scalar_3d",
];

/// The template of an equation by its name in a problem file: the built-in solvers of [`builtin_template`] and the
/// other templates of [`equations`] (`anisotropic_diffusion`, `advection_upwind`, `poisson`, `fourth_order`,
/// `one_way_pair`). `source_every` is used by `one_way_pair` only.
pub fn equation_template(kind: &str, source_every: u32) -> Option<Template> {
    match kind {
        "anisotropic_diffusion" => Some(equations::anisotropic_diffusion()),
        "advection_upwind" => Some(equations::advection_upwind()),
        "poisson" => Some(equations::poisson()),
        "fourth_order" => Some(equations::fourth_order()),
        "one_way_pair" => Some(equations::one_way_pair(source_every.max(1))),
        "lbm2d" => Some(equations::lbm2d()),
        "lbm_with_scalar" => Some(equations::lbm_with_scalar(false)),
        "lbm_with_scalar_3d" => Some(equations::lbm_with_scalar(true)),
        _ => builtin_template(kind),
    }
}

/// Entry 1: the coupling graph of a built-in solver (`heat` needs the coefficient `alpha`; `wave`: `c`;
/// `vibration`: `k` and `m`; `lbm`: `tau`).
pub fn builtin(kind: &str, instance: &ProblemInstance) -> Result<Instantiated, GraphError> {
    let Some(t) = template_on(kind, instance.grid.len()) else {
        return Err(GraphError::new("problem.kind", format!("\"{kind}\" is not one of \"heat\", \"wave\", \"vibration\", \"lbm\"")));
    };
    instantiate(&t, instance)
}

/// Entry 2: the coupling graph of a problem given vertex by vertex, with the declared attributes
/// ([`CouplingGraph::from_problem`]).
pub fn vertex_model(problem: &Problem, declared: &Declared<'_>) -> Result<CouplingGraph, GraphError> {
    CouplingGraph::from_problem(problem, declared)
}

/// How the strengths of a graph were found, for a plan's `analysis`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Analysis {
    /// `declared` (the user gave them) or `central_difference`.
    pub method: &'static str,
    /// The representative point and the step of the differences, and anything else a reader must know.
    pub notes: Vec<String>,
}

/// Entry 2 without declared strengths: the strengths are measured on the model itself.
///
/// The strength of the coupling `src -> dst` is `|d value(dst after one step) / d value(src)|`, by a central
/// difference with the fixed step `h = 2^-10` (the same on every machine): the update of `dst` is run twice, with
/// `src`'s value raised and lowered by `h`, all other inputs as they are. The representative point is the model's
/// initial state at step 0; for a model that is not linear the strengths depend on that point, and the notes say
/// which one was used. A difference of exactly zero keeps its coupling, with strength 0: the model reads the
/// value even where its slope is zero. Everything but the strength comes from `declared`; if `declared.strength`
/// is given it is used and nothing is measured.
pub fn vertex_model_analysed<M: crate::exec::VertexModel>(
    problem: &Problem,
    model: &M,
    declared: &Declared<'_>,
) -> Result<(CouplingGraph, Analysis), GraphError> {
    if declared.strength.is_some() {
        let g = CouplingGraph::from_problem(problem, declared)?;
        return Ok((g, Analysis { method: "declared", notes: Vec::new() }));
    }
    const H: f64 = 1.0 / 1024.0;
    let states: Vec<M::State> = (0..problem.len()).map(|v| model.init(v)).collect();
    let values: Vec<f64> = states.iter().enumerate().map(|(v, s)| model.value(v, s)).collect();
    let mut measured: Vec<Vec<Rational>> = Vec::with_capacity(problem.len());
    for (dst, ins) in problem.inputs.iter().enumerate() {
        let mut row = Vec::with_capacity(ins.len());
        for &src in ins {
            let run = |shift: f64| {
                let input = |u: usize| if u == src { values[u] + shift } else { values[u] };
                model.value(dst, &model.update(dst, 0, &states[dst], &input))
            };
            let slope = (run(H) - run(-H)) / (2.0 * H);
            let Some(s) = Rational::from_f64_abs(slope) else {
                return Err(GraphError::new(
                    format!("couplings[({src},{dst})]"),
                    "the measured slope is not finite or is not an exact rational of 128 bits",
                ));
            };
            row.push(s);
        }
        measured.push(row);
    }
    let strength = |dst: usize, src: usize| {
        let k = problem.inputs[dst].iter().position(|&u| u == src).expect("an input of dst");
        measured[dst][k]
    };
    let mut d = declared.clone();
    d.strength = Some(&strength);
    let g = CouplingGraph::from_problem(problem, &d)?;
    let notes = vec![
        "strength = |central difference| of one step's update, step h = 1/1024".to_string(),
        "representative point: the model's initial state, step 0".to_string(),
    ];
    Ok((g, Analysis { method: "central_difference", notes }))
}

/// Settings of the dense-network entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseOptions {
    /// How often the network is evaluated.
    pub rate_hz: Rational,
    /// `false` (the default): a weight of exactly zero still gives a coupling, of strength 0, because the model
    /// reads that value. `true`: no coupling for it, and a run must not read the term either
    /// (`MlpVertices::pruned`), on one device as well.
    pub prune_zero_weights: bool,
    /// Bytes of one stored weight or bias, in the model's own data type (4 for 32-bit weights, 8 for 64-bit).
    pub weight_bytes: u64,
}

impl DenseOptions {
    /// Zero weights kept, 64-bit weights.
    pub fn new(rate_hz: Rational) -> DenseOptions {
        DenseOptions { rate_hz, prune_zero_weights: false, weight_bytes: 8 }
    }
}

/// Entry 3: the coupling graph of a dense network with layer widths `widths` (inputs first) and weights
/// `weight(layer, i, j)`: the weight from unit `j` of layer `layer` to unit `i` of layer `layer + 1`. Zero weights
/// keep their couplings and weights count as 64-bit; [`dense_network_with`] takes other settings.
pub fn dense_network(widths: &[usize], weight: &dyn Fn(usize, usize, usize) -> f64, rate_hz: Rational) -> Result<CouplingGraph, GraphError> {
    dense_network_with(widths, weight, &DenseOptions::new(rate_hz))
}

/// [`dense_network`] with the bytes a device needs to keep one weight or bias given (8 for 64-bit weights, 4 for
/// a model whose weights are 32-bit values, [`crate::dense::Network::bytes_per_weight`]): the same as
/// [`dense_network_with`] with `weight_bytes` set. An activation that is exchanged stays 8 bytes, since the runs
/// compute and send 64-bit values.
pub fn dense_network_sized(
    widths: &[usize],
    weight: &dyn Fn(usize, usize, usize) -> f64,
    rate_hz: Rational,
    bytes_per_weight: u64,
) -> Result<CouplingGraph, GraphError> {
    if bytes_per_weight == 0 {
        return Err(GraphError::new("bytes_per_weight", "a weight needs at least one byte"));
    }
    let mut options = DenseOptions::new(rate_hz);
    options.weight_bytes = bytes_per_weight;
    dense_network_with(widths, weight, &options)
}

/// [`dense_network`] with its settings.
///
/// Units are numbered as [`crate::build::mlp`] numbers its vertices: the inputs, then each layer's rows. Layer `l`
/// is field `l`. A row does `2 * n_in` operations and keeps its weights and bias in the model's data type
/// (`weight_bytes * (n_in + 1)` bytes); an input keeps its value (8 bytes). The coupling from unit `j` to unit `i`
/// has strength `|W[i][j]|`, kind `Info`, carries one activation (`f64`, 8 bytes) and has no time scale of its own
/// (`Inf`). A weight of exactly zero gives a coupling of strength 0 unless `prune_zero_weights` is set. A weight
/// that is not finite, or too small or large for an exact 128-bit rational, is an error.
pub fn dense_network_with(widths: &[usize], weight: &dyn Fn(usize, usize, usize) -> f64, options: &DenseOptions) -> Result<CouplingGraph, GraphError> {
    if widths.len() < 2 || widths.contains(&0) {
        return Err(GraphError::new("widths", "a network needs an input width and at least one layer, none of width 0"));
    }
    let off = crate::build::mlp_offsets(widths);
    let mut fields = Vec::with_capacity(widths.len());
    let mut units = Vec::with_capacity(off[widths.len()]);
    let mut couplings = Vec::new();
    for (l, &w) in widths.iter().enumerate() {
        let mut f = Field::new(l as u32, Reach::Finite { hops: 1 });
        f.label = if l == 0 { "inputs".to_string() } else { format!("layer {l}") };
        fields.push(f);
        let n_in = if l == 0 { 0 } else { widths[l - 1] as u64 };
        for i in 0..w {
            let id = (off[l] + i) as u64;
            units.push(Unit::new(id, l as u32, 2 * n_in, if l == 0 { 8 } else { options.weight_bytes * (n_in + 1) }, options.rate_hz));
            if l == 0 {
                continue;
            }
            for j in 0..widths[l - 1] {
                let wv = weight(l - 1, i, j);
                if wv == 0.0 && options.prune_zero_weights {
                    continue;
                }
                let Some(s) = Rational::from_f64_abs(wv) else {
                    return Err(GraphError::new(
                        format!("layers[{}].weight[{i}][{j}]", l - 1),
                        "the weight is not finite or is not an exact rational of 128 bits",
                    ));
                };
                couplings.push(Coupling::new((off[l - 1] + j) as u64, id, s, Timescale::Inf, Kind::Info, 8));
            }
        }
    }
    CouplingGraph::new(fields, units, couplings)
}

/// The note by which a plan says that zero weights have no coupling and that its run leaves their terms out.
pub const PRUNED_NOTE: &str = "weights of exactly zero have no coupling and are not read (prune_zero_weights)";

/// How a dense network's strengths were found, for a plan's `analysis` (REQ-AN-1): the strength is the weight's
/// magnitude, which is the Jacobian of the row's sum; the activation's slope depends on the input and is not
/// included, so no representative point is used.
pub fn dense_network_analysis(options: &DenseOptions) -> Analysis {
    let mut notes = vec![
        "strength = |W[i][j]|: the Jacobian of a row's sum with respect to its input".to_string(),
        "the activation's slope depends on the state and is not included; no representative point is used".to_string(),
    ];
    notes.push(if options.prune_zero_weights {
        PRUNED_NOTE.to_string()
    } else {
        "weights of exactly zero keep a coupling of strength 0: the model reads the value".to_string()
    });
    Analysis { method: "weight_magnitude", notes }
}

/// Entry 3 for a loaded `.dynm` model of mlp-core (what `scripts/onnx_import.py` writes from an ONNX file): zero
/// weights keep their couplings; memory is counted in the model's own weight type.
#[cfg(feature = "std")]
pub fn mlp<B: AsRef<[u8]>>(m: &mlp_core::MlpOn<B>, rate_hz: Rational) -> Result<CouplingGraph, GraphError> {
    mlp_with(m, rate_hz, false)
}

/// [`mlp`] with the choice to leave out the couplings of weights that are exactly zero.
#[cfg(feature = "std")]
pub fn mlp_with<B: AsRef<[u8]>>(m: &mlp_core::MlpOn<B>, rate_hz: Rational, prune_zero_weights: bool) -> Result<CouplingGraph, GraphError> {
    if !m.is_ready() {
        return Err(GraphError::new("model", "the network is not loaded"));
    }
    let mut widths = vec![m.n_in()];
    widths.extend((0..m.n_layers()).map(|l| m.layer(l).n_out));
    let options = DenseOptions { rate_hz, prune_zero_weights, weight_bytes: m.param_bytes() as u64 };
    dense_network_with(
        &widths,
        &|l, i, j| {
            let ly = m.layer(l);
            m.param(ly.w_off + i * ly.n_in + j)
        },
        &options,
    )
}

/// The figures of a body's units, for [`mjcf`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BodyCosts {
    /// Operations per step and bytes of the trunk's unit.
    pub root_compute: u64,
    pub root_memory: u64,
    /// Operations per step and bytes of a joint's unit.
    pub joint_compute: u64,
    pub joint_memory: u64,
    /// Bytes a parent and a child exchange each way per step (force one way, velocity the other).
    pub bytes: u64,
    /// The control rate.
    pub rate_hz: Rational,
    /// The strength of a parent-child coupling. The joint tree alone does not give a Jacobian, so this is a
    /// declared value (1 by default), the same for every pair.
    pub strength: Rational,
    /// The time scale of a parent-child coupling. `None` (the default): ten times the model's time step (the
    /// `timestep` of the file's `<option>`, 0.002 s when the file has none, which is MuJoCo's default).
    pub timescale_s: Option<Timescale>,
}

impl Default for BodyCosts {
    fn default() -> Self {
        BodyCosts {
            root_compute: 100,
            root_memory: 256,
            joint_compute: 50,
            joint_memory: 64,
            bytes: 8,
            rate_hz: Rational::from_int(1000),
            strength: Rational::ONE,
            timescale_s: None,
        }
    }
}

/// Entry 4: the coupling graph of a body in MuJoCo's MJCF format.
///
/// A unit is a joint; a body without a joint makes no unit. When the root body has a `<freejoint>` (it moves
/// freely), unit 0 is the trunk and unit `1 + j` is joint `j` in file order, as [`crate::structure::Body`] numbers
/// them; when it has none (a fixed base), there is no trunk unit and unit `j` is joint `j`. A joint and the joint
/// above it (or the trunk, if there is one) are coupled both ways with kind `Flux`, strength 1 and a time scale of
/// ten times the model's time step unless [`BodyCosts`] declares others. An
/// `<equality>` element ties units into one constraint group: `<joint joint1=".." joint2="..">` ties the two
/// joints; `<connect>` and `<weld>` with `body1` and `body2` tie the units that move those bodies (a body's first
/// own joint, else the one moving its parent, else the trunk; a missing `body2` is the world and ties nothing).
/// The group's number is its smallest unit. A name an `<equality>` element uses but the body does not have is an
/// error.
pub fn mjcf(xml: &str, costs: &BodyCosts) -> Result<CouplingGraph, GraphError> {
    let bad = |reason: String| GraphError::new("mjcf", reason);
    let body = crate::structure::Body::from_mjcf(xml).map_err(bad)?;
    let n = 1 + body.joints.len();
    let mut units: Vec<Unit> = Vec::with_capacity(n);
    units.push(Unit::new(0, 0, costs.root_compute, costs.root_memory, costs.rate_hz));
    for j in 0..body.joints.len() {
        units.push(Unit::new(1 + j as u64, 0, costs.joint_compute, costs.joint_memory, costs.rate_hz));
    }
    let all = tags(xml).map_err(bad)?;
    // the model's time step: <option timestep="...">, MuJoCo's default otherwise
    let timestep = match all.iter().find(|t| t.name == "option" && !t.close).and_then(|t| attr(t.text, "timestep")) {
        Some(text) => Rational::parse(text).filter(|r| !r.is_zero()).ok_or_else(|| bad(format!("<option timestep=\"{text}\"> is not a positive number")))?,
        None => Rational::new(1, 500).expect("a constant"),
    };
    let timescale = match costs.timescale_s {
        Some(t) => t,
        None => Timescale::Seconds(timestep.checked_mul(Rational::from_int(10)).ok_or_else(|| bad("the time step is too large".to_string()))?),
    };
    let mut couplings = Vec::new();
    for (j, &par) in body.parent.iter().enumerate() {
        let (a, b) = (par.map_or(0, |q| 1 + q as u64), 1 + j as u64);
        couplings.push(Coupling::new(a, b, costs.strength, timescale, Kind::Flux, costs.bytes));
        couplings.push(Coupling::new(b, a, costs.strength, timescale, Kind::Flux, costs.bytes));
    }

    // which unit moves each body: the same walk as Body::from_mjcf, keeping the bodies' names
    let mut trunk_moves = false;
    let mut mover: Vec<(String, u64)> = Vec::new();
    // open bodies: (index into `mover`, whether the body has a joint of its own yet, the unit moving its parent)
    let mut stack: Vec<(usize, bool)> = Vec::new();
    let mut joint = 0u64;
    let mut unnamed = 0usize;
    let mut in_world = false;
    for t in &all {
        match (t.name, t.close) {
            ("worldbody", false) => in_world = true,
            ("worldbody", true) => in_world = false,
            ("body", false) if in_world => {
                let name = match t.attr_name {
                    Some(nm) => nm.to_string(),
                    None => {
                        unnamed += 1;
                        format!("body{unnamed}")
                    }
                };
                let above = stack.last().map_or(0, |&(i, _)| mover[i].1);
                mover.push((name, above));
                if !t.empty {
                    stack.push((mover.len() - 1, false));
                }
            }
            ("body", true) if in_world => {
                stack.pop();
            }
            ("freejoint", false) if in_world && stack.len() == 1 => trunk_moves = true,
            ("joint", false) if in_world => {
                joint += 1;
                if let Some(top) = stack.last_mut() {
                    if !top.1 {
                        top.1 = true;
                        mover[top.0].1 = joint;
                    }
                }
            }
            _ => {}
        }
    }

    // constraint groups from <equality>
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let unit_of_joint = |name: &str| body.joints.iter().position(|j| j == name).map(|j| 1 + j);
    let unit_of_body = |name: &str| mover.iter().find(|(b, _)| b == name).map(|&(_, u)| u as usize);
    let mut in_equality = false;
    for t in &all {
        match (t.name, t.close) {
            ("equality", false) => in_equality = !t.empty,
            ("equality", true) => in_equality = false,
            ("joint", false) | ("connect", false) | ("weld", false) if in_equality => {
                let (k1, k2) = if t.name == "joint" { ("joint1", "joint2") } else { ("body1", "body2") };
                let lookup = |key: &str| -> Result<Option<usize>, GraphError> {
                    match attr(t.text, key) {
                        None => Ok(None),
                        Some(name) => {
                            let u = if t.name == "joint" { unit_of_joint(name) } else { unit_of_body(name) };
                            u.map(Some).ok_or_else(|| bad(format!("<equality> names \"{name}\", which the body does not have")))
                        }
                    }
                };
                if let (Some(a), Some(b)) = (lookup(k1)?, lookup(k2)?) {
                    let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                    // the smaller root wins, so a group's number is its smallest unit
                    if ra < rb {
                        parent[rb] = ra;
                    } else {
                        parent[ra] = rb;
                    }
                }
            }
            _ => {}
        }
    }
    let roots: Vec<usize> = (0..n).map(|u| find(&mut parent, u)).collect();
    for u in 0..n {
        if roots.iter().filter(|&&r| r == roots[u]).count() > 1 {
            units[u].group = Some(roots[u] as u64);
        }
    }
    // a root body without a joint of its own (a fixed base) makes no unit: take the trunk out and count again
    if !trunk_moves {
        units.remove(0);
        for u in units.iter_mut() {
            u.id -= 1;
        }
        couplings.retain(|c| c.src != 0 && c.dst != 0);
        for c in couplings.iter_mut() {
            c.src -= 1;
            c.dst -= 1;
        }
        // groups are numbered by their smallest unit
        let mut members: alloc::collections::BTreeMap<u64, Vec<usize>> = alloc::collections::BTreeMap::new();
        for (i, u) in units.iter().enumerate() {
            if let Some(g) = u.group {
                members.entry(g).or_default().push(i);
            }
        }
        for (_, m) in members {
            let number = if m.len() > 1 { Some(m[0] as u64) } else { None };
            for i in m {
                units[i].group = number;
            }
        }
    }
    let mut field = Field::new(0, Reach::Finite { hops: 1 });
    field.label = body.root.clone();
    CouplingGraph::new(vec![field], units, couplings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcg;

    fn r(n: u128, d: u128) -> Rational {
        Rational::new(n, d).unwrap()
    }

    #[test]
    fn built_in_solvers_by_name() {
        let inst = ProblemInstance::new(&[6, 5], r(1, 20), r(1, 1000)).with("alpha", r(1, 2)).with("c", Rational::from_int(10));
        let heat = builtin("heat", &inst).unwrap();
        assert_eq!(heat.graph.coupling(0, 1).unwrap().strength(), r(1, 5));
        assert_eq!(heat.template_sha256, equations::heat().sha256_hex());
        let wave = builtin("wave", &inst).unwrap();
        assert_ne!(dcg::sha256_hex(&heat.graph), dcg::sha256_hex(&wave.graph));
        assert_eq!(builtin("soup", &inst).unwrap_err().code, "E_BAD_INPUT");
        // the graph a file would carry is the same graph
        let again = dcg::from_text(&dcg::to_text(&heat.graph)).unwrap();
        assert_eq!(dcg::sha256_hex(&again), dcg::sha256_hex(&heat.graph));
    }

    #[test]
    fn dense_network_follows_the_weights() {
        // 3 inputs, 2 hidden, 1 output
        let w0 = [[0.5, 0.0, -0.25], [1.0, 2.0, 0.0]];
        let w1 = [[-3.0, 0.125]];
        let weight = |l: usize, i: usize, j: usize| if l == 0 { w0[i][j] } else { w1[i][j] };
        let g = dense_network(&[3, 2, 1], &weight, Rational::ONE).unwrap();
        assert_eq!(g.len(), 6);
        // every weight has its coupling; the two zero weights with strength 0
        assert_eq!(g.couplings().len(), 8);
        assert_eq!(g.coupling(1, 3).unwrap().strength(), Rational::ZERO);
        assert_eq!(g.coupling(2, 4).unwrap().strength(), Rational::ZERO);
        let c = g.coupling(2, 3).unwrap();
        assert_eq!((c.strength(), c.kind, c.bytes), (r(1, 4), Kind::Info, 8));
        assert_eq!(g.coupling(3, 5).unwrap().strength(), Rational::from_int(3));
        assert_eq!(g.units_of(1), [3, 4]);
        assert_eq!((g.unit(0).compute, g.unit(3).compute, g.unit(3).memory), (0, 6, 32));
        // the same numbering, costs and inputs as build::mlp
        let p = crate::build::mlp(&[3, 2, 1]);
        let costs = |p: &Problem| p.vertices.iter().map(|v| (v.ops, v.memory)).collect::<Vec<_>>();
        assert_eq!(costs(&g.to_problem()), costs(&p));
        assert_eq!(g.to_problem().inputs, p.inputs);
        // layers feed forward only
        assert_eq!(g.one_way_fields(), [(0, 1), (1, 2)]);
        assert!(dense_network(&[3, 2], &|_, _, _| f64::NAN, Rational::ONE).is_err());
        assert!(dense_network(&[3], &weight, Rational::ONE).is_err());

        // pruned: no coupling for a zero weight; 32-bit weights: half the memory
        let options = DenseOptions { rate_hz: Rational::ONE, prune_zero_weights: true, weight_bytes: 4 };
        let pruned = dense_network_with(&[3, 2, 1], &weight, &options).unwrap();
        assert_eq!(pruned.couplings().len(), 6);
        assert!(pruned.coupling(1, 3).is_none() && pruned.coupling(2, 4).is_none());
        assert_eq!(pruned.unit(3).memory, 16);
        assert_ne!(dcg::sha256_hex(&pruned), dcg::sha256_hex(&g));
        assert_eq!(dense_network_analysis(&options).method, "weight_magnitude");
    }

    const BODY: &str = r#"<mujoco>
      <worldbody>
        <body name="trunk">
          <freejoint/>
          <body name="left_leg">
            <joint name="left_hip"/>
            <body name="left_shin"><joint name="left_knee"/></body>
          </body>
          <body name="right_leg">
            <joint name="right_hip"/>
            <body name="right_shin"><joint name="right_knee"/>
              <body name="right_foot"/>
            </body>
          </body>
        </body>
      </worldbody>
      <equality>
        <joint joint1="left_knee" joint2="right_knee"/>
        <connect body1="right_foot" body2="left_leg"/>
        <weld body1="trunk"/>
      </equality>
    </mujoco>"#;

    #[test]
    fn mjcf_gives_joints_tree_and_groups() {
        let g = mjcf(BODY, &BodyCosts::default()).unwrap();
        // trunk, left_hip, left_knee, right_hip, right_knee
        assert_eq!(g.len(), 5);
        // strength 1 and ten time steps (no <option>: 0.002 s) unless declared
        let c = g.coupling(0, 1).unwrap();
        assert_eq!((c.strength(), c.timescale_s), (Rational::ONE, Timescale::Seconds(r(1, 50))));
        let stepped = mjcf(&BODY.replace("<worldbody>", "<option timestep=\"0.005\"/><worldbody>"), &BodyCosts::default()).unwrap();
        assert_eq!(stepped.coupling(0, 1).unwrap().timescale_s, Timescale::Seconds(r(1, 20)));
        let declared = BodyCosts { timescale_s: Some(Timescale::Inf), strength: r(1, 3), ..BodyCosts::default() };
        let d = mjcf(BODY, &declared).unwrap();
        assert_eq!((d.coupling(0, 1).unwrap().strength(), d.coupling(0, 1).unwrap().timescale_s), (r(1, 3), Timescale::Inf));
        // a fixed base (no free joint on the root): a body without a joint makes no unit
        let fixed = mjcf(&BODY.replace("<freejoint/>", ""), &BodyCosts::default()).unwrap();
        assert_eq!(fixed.len(), 4);
        assert_eq!(fixed.couplings().iter().map(|c| (c.src, c.dst)).collect::<Vec<_>>(), [(0, 1), (1, 0), (2, 3), (3, 2)]);
        assert_eq!(fixed.groups().get(&0).unwrap(), &[0, 1, 3]);
        assert_eq!(g.couplings().len(), 8);
        assert!(g.couplings().iter().all(|c| c.kind == Kind::Flux));
        assert!(g.coupling(0, 1).is_some() && g.coupling(1, 2).is_some() && g.coupling(2, 1).is_some() && g.coupling(0, 3).is_some());
        assert!(g.coupling(1, 3).is_none());
        // the knees are tied; the right foot (moved by the right knee) is tied to the left leg (left hip)
        assert_eq!(g.groups().get(&1).unwrap(), &[1, 2, 4]);
        assert_eq!((g.unit(0).group, g.unit(3).group), (None, None));
        assert_eq!(g.bound_sets(), [vec![1, 2, 4]]);

        let plain = mjcf(&BODY.replace("<equality>", "<!--").replace("</equality>", "-->"), &BodyCosts::default()).unwrap();
        assert!(plain.groups().is_empty());
        assert!(mjcf(&BODY.replace("joint2=\"right_knee\"", "joint2=\"elbow\""), &BodyCosts::default()).is_err());
        assert!(mjcf("<mujoco/>", &BodyCosts::default()).is_err());
    }

    /// Explicit heat on a chain with r = 1/4, and a model with a square in it.
    struct Chain {
        n: usize,
        square: bool,
    }

    impl crate::exec::VertexModel for Chain {
        type State = f64;
        fn init(&self, v: usize) -> f64 {
            v as f64
        }
        fn value(&self, _v: usize, s: &f64) -> f64 {
            *s
        }
        fn update(&self, v: usize, _step: u64, own: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
            let mut acc = *own;
            for u in [v.wrapping_sub(1), v + 1] {
                if u < self.n {
                    let x = input(u);
                    acc += if self.square { 0.5 * x * x } else { 0.25 * (x - own) };
                }
            }
            acc
        }
    }

    #[test]
    fn strengths_measured_on_the_model() {
        let v = crate::Vertex { ops: 6.0, memory: 8, out_bytes: 8, raw_owner: None };
        let p = crate::build::chain(4, v);
        let (g, a) = vertex_model_analysed(&p, &Chain { n: 4, square: false }, &Declared::new()).unwrap();
        assert_eq!(a.method, "central_difference");
        assert!(g.couplings().iter().all(|c| c.strength() == r(1, 4) && c.kind == Kind::Info));
        // not linear: d(0.5 x^2)/dx = x at the initial state, where unit u holds u
        let (g, a) = vertex_model_analysed(&p, &Chain { n: 4, square: true }, &Declared::new()).unwrap();
        assert_eq!(g.coupling(2, 1).unwrap().strength(), Rational::from_int(2));
        assert_eq!(g.coupling(3, 2).unwrap().strength(), Rational::from_int(3));
        // a slope of zero keeps its coupling
        assert_eq!(g.coupling(0, 1).unwrap().strength(), Rational::ZERO);
        assert!(a.notes.iter().any(|n| n.contains("initial state")));
        // a declared strength is used as it is
        let one = |_: usize, _: usize| Rational::ONE;
        let mut d = Declared::new();
        d.strength = Some(&one);
        assert_eq!(vertex_model_analysed(&p, &Chain { n: 4, square: true }, &d).unwrap().1.method, "declared");
    }

    /// Explicit heat on a chain with r = 1/4, written by hand.
    struct HandHeat(usize);

    impl crate::exec::VertexModel for HandHeat {
        type State = f64;
        fn init(&self, v: usize) -> f64 {
            if v == self.0 / 2 {
                1.0
            } else {
                0.0
            }
        }
        fn value(&self, _v: usize, s: &f64) -> f64 {
            *s
        }
        fn update(&self, v: usize, _step: u64, own: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
            let mut sum = 0.0;
            if v > 0 {
                sum += input(v - 1) - own;
            }
            if v + 1 < self.0 {
                sum += input(v + 1) - own;
            }
            own + 0.25 * sum
        }
    }

    #[test]
    fn a_hand_written_heat_with_everything_declared_is_the_built_in_graph() {
        // the built-in: 40 points, dx = 1/20 m, dt = 1 ms, alpha = 5/8 m²/s: r = 1/4
        let inst = ProblemInstance::new(&[40], r(1, 20), r(1, 1000)).with("alpha", r(5, 8));
        let built = builtin("heat", &inst).unwrap().graph;
        assert_eq!(built.coupling(0, 1).unwrap().strength(), r(1, 4));

        // the same step as a vertex model: its problem, and what its author declares
        let mut p = Problem::default();
        for v in 0..40 {
            let inputs = if v == 0 || v == 39 { 1.0 } else { 2.0 };
            p.add(crate::Vertex { ops: 2.0 + 2.0 * inputs, memory: 8, out_bytes: 8, raw_owner: None });
        }
        for v in 0..39 {
            p.need(v, v + 1);
            p.need(v + 1, v);
        }
        let mut d = Declared::new();
        d.field.conserved = Some("heat".to_string());
        // the built-in heat runs in flux form; declared like it, the graph is the same graph
        d.field.form = crate::coupling::ExchangeForm::Flux;
        d.rate_hz = Rational::from_int(1000);
        d.kind = Kind::Flux;
        d.timescale_s = Timescale::Seconds(r(1, 250)); // dx² / alpha
        let pos = |v: usize| Some([v as f64 * 0.05, 0.0, 0.0]);
        d.pos = Some(&pos);
        // the strength is not declared: it is measured on the model, and comes out as exactly 1/4
        let (hand, analysis) = vertex_model_analysed(&p, &HandHeat(40), &d).unwrap();
        assert_eq!(analysis.method, "central_difference");
        assert_eq!(dcg::sha256_hex(&hand), dcg::sha256_hex(&built));
        assert_eq!(dcg::canonical(&hand), dcg::canonical(&built));
        // declared for a run that exchanges values: another graph, since a plan would count other bytes
        let mut as_values = d.clone();
        as_values.field.form = crate::coupling::ExchangeForm::Values;
        assert_ne!(dcg::sha256_hex(&vertex_model_analysed(&p, &HandHeat(40), &as_values).unwrap().0), dcg::sha256_hex(&built));
        // declared instead of measured: the same graph
        let quarter = |_: usize, _: usize| r(1, 4);
        d.strength = Some(&quarter);
        assert_eq!(dcg::sha256_hex(&vertex_model(&p, &d).unwrap()), dcg::sha256_hex(&built));
    }

    #[test]
    fn vertex_model_entry_declares_flux() {
        let v = crate::Vertex { ops: 6.0, memory: 8, out_bytes: 8, raw_owner: None };
        let p = crate::build::chain(4, v);
        let mut d = Declared::new();
        d.kind = Kind::Flux;
        d.timescale_s = Timescale::Seconds(r(1, 200));
        let strength = |_: usize, _: usize| r(1, 4);
        d.strength = Some(&strength);
        let g = vertex_model(&p, &d).unwrap();
        assert!(g.couplings().iter().all(|c| c.kind == Kind::Flux && c.strength() == r(1, 4)));
        // the default kind is Info
        assert!(vertex_model(&p, &Declared::new()).unwrap().couplings().iter().all(|c| c.kind == Kind::Info));
    }
}
