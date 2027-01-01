//! One part's classical solver replaced by a network, and the mixed run (issue #561).
//!
//! `dyne replace out/ --part N --solver nn.dynm` puts a network in place of the solver of part `N` of a split
//! heat problem. Every other part is left as it is: its description and its hash do not change.
//!
//! **The interface stays the same.** A part of the heat solver exchanges, per cut face, the two values across
//! the face and one flux. The network must therefore take two inputs, `(u_a, u_b)` (the value on the far side of
//! the face in the positive direction of its axis, then the value on the near side), and give one output: the
//! flux of the face, in 64-bit numbers. Anything else stops with `E_INTERFACE_MISMATCH`, which names the expected
//! and the actual form, and nothing is changed.
//!
//! **The network gives fluxes, so the total is kept.** The replaced part's update is the sum of its faces' fluxes
//! with their signs; a flux leaves one unit and enters the other with the same bits, whoever computed it; a face
//! that is insulated has no flux. That is conservation, and it holds for any network.
//!
//! **Stability is a separate matter** and is recorded as verified (`method: "flux_form"`) only when the
//! network's structure shows one of:
//!
//! - `F = k (u_a − u_b)` with `0 ≤ k ≤ 1/(2d)` (`d`: the number of dimensions): one layer without activation
//!   and without bias whose two weights are `k` and `−k`;
//! - `(u_a − u_b) F ≥ 0` with a slope of at most `1/(2d)`: a first layer of `tanh` units without bias that each
//!   read `w (u_a − u_b)`, and an output layer without bias whose weights `v` satisfy `v w ≥ 0` for every
//!   unit; the slope is at most `Σ |v w|`, computed as a certain upper bound in whole numbers.
//!
//! and the plan's own record for the classical parts was verified. Then every unit's new value is a weighted
//! mean of old values, which cannot grow. Otherwise the record says `unverified` and the command stops with
//! `E_STABILITY_UNVERIFIED` unless unverified results are allowed.
//!
//! **The mixed run** ([`run_mixed`]): each face's flux is computed once, by the lower-numbered of the two parts
//! it joins, with that part's solver (the classical `k (u_hi − u_lo)`, or the network). The reference
//! ([`run_mixed_single`]) is the same mixed configuration on one device: a plain loop over the grid, with no
//! exchange. The split run gives its bits.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::collections::BTreeMap;
use std::path::Path;
use std::prelude::v1::*;
use std::{format, vec};

use mlp_core::{ACT_NONE, ACT_TANH};

use crate::builtin_run::{coefficient, Grid, Nb};
use crate::dense::Network;
use crate::error::{Json, SplitError, SplitResult};
use crate::plan::{PartitionPlan, Stability};
use crate::rational::Rational;
use crate::sn::model::forward;
use crate::sn::stability::GRID_BITS;
use crate::template::{Boundary, ProblemInstance};

/// What a network's structure shows about its flux.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FluxForm {
    /// `F = k (u_a − u_b)`; `k` as an exact number.
    Proportional { k: Rational },
    /// `(u_a − u_b) F ≥ 0` with a slope of at most `slope` (an upper bound).
    Passive { slope: Rational },
    /// Neither could be shown; the reason.
    Unknown(String),
}

/// The form of a network's flux, read from its structure (see the module's description).
pub fn flux_form(net: &Network) -> FluxForm {
    let unknown = |why: &str| FluxForm::Unknown(why.to_string());
    if net.clip.is_some() {
        return unknown("the output is clipped");
    }
    let no_bias = |l: &crate::dense::DenseLayer| l.bias.iter().all(|&b| b == 0.0);
    match net.layers.as_slice() {
        [l] if l.act == ACT_NONE && l.n_in == 2 && l.n_out == 1 => {
            if !no_bias(l) {
                return unknown("the layer has a bias, so the flux is not zero between equal values");
            }
            let (k, other) = (l.w[0], l.w[1]);
            if other != -k {
                return unknown("the two weights are not k and -k");
            }
            match Rational::from_f64(k) {
                Some(k) => FluxForm::Proportional { k },
                None => unknown("k is negative or not a finite number: heat would flow from cold to hot"),
            }
        }
        [first, last] if first.act == ACT_TANH && first.n_in == 2 && last.act == ACT_NONE && last.n_out == 1 => {
            if !no_bias(first) || !no_bias(last) {
                return unknown("a layer has a bias, so the flux is not an odd function of the difference");
            }
            let mut slope = 0u128;
            for m in 0..first.n_out {
                let (w, other) = (first.w[m * 2], first.w[m * 2 + 1]);
                if other != -w {
                    return unknown("a hidden unit does not read the difference of the two values alone");
                }
                let v = last.w[m];
                if v * w < 0.0 || (v * w).is_nan() {
                    return unknown("a hidden unit's contribution has the sign against the difference");
                }
                // |v w| rounded up on the grid, from each factor rounded up
                let up = |x: f64| -> Option<u128> {
                    let s = x.abs() * (1u64 << GRID_BITS) as f64;
                    (s.is_finite() && s < 1e30).then(|| s.floor() as u128 + u128::from(s.floor() < s))
                };
                let (Some(a), Some(b)) = (up(v), up(w)) else { return unknown("a weight is too large to bound") };
                let Some(p) = a.checked_mul(b) else { return unknown("a weight is too large to bound") };
                slope += (p >> GRID_BITS) + u128::from(p & ((1u128 << GRID_BITS) - 1) != 0);
            }
            FluxForm::Passive { slope: Rational::new(slope, 1u128 << GRID_BITS).expect("the grid is not zero") }
        }
        _ => unknown("the network is neither one linear layer of two inputs nor one tanh layer of the difference with a linear output"),
    }
}

/// The stability record of a heat problem in `dims` dimensions with a part whose faces' fluxes come from `net`.
/// `classical` is the record of the problem's own solver.
pub fn stability(net: &Network, dims: usize, classical: &Stability) -> Stability {
    stability_of(&[(0, net)], dims, classical)
}

/// [`stability`] for all replaced parts (their numbers and networks) together: verified when every one of them is
/// shown to be stable. With more than one the evidence names the part.
pub fn stability_of(replaced: &[(usize, &Network)], dims: usize, classical: &Stability) -> Stability {
    let limit = Rational::new(1, 2 * dims.max(1) as u128).expect("not zero");
    let mut evidence = vec![("dimensions".to_string(), dims.to_string()), ("limit 1/(2d) (must not exceed)".to_string(), limit.text())];
    let mut shown = true;
    for (part, net) in replaced {
        let mut say = |what: &str, value: String| evidence.push((if replaced.len() > 1 { format!("part {part}: {what}") } else { what.to_string() }, value));
        shown &= match flux_form(net) {
            FluxForm::Proportional { k } => {
                say("form", "F = k (u_a - u_b)".to_string());
                say("k", k.text());
                k <= limit
            }
            FluxForm::Passive { slope } => {
                say("form", "(u_a - u_b) F >= 0".to_string());
                say("slope (upper bound)", slope.text());
                slope <= limit
            }
            FluxForm::Unknown(why) => {
                say("form", "flux form only: the total is kept, stability is not shown".to_string());
                say("reason", why);
                false
            }
        };
    }
    let classical_ok = classical.status == "verified";
    evidence.push(("classical parts".to_string(), format!("{} ({})", classical.status, classical.method)));
    for (k, v) in &classical.evidence {
        evidence.push((format!("classical parts: {k}"), v.clone()));
    }
    Stability { status: if shown && classical_ok { "verified" } else { "unverified" }.to_string(), method: "flux_form".to_string(), evidence }
}

/// What `plan` says of its solvers, made again from the parts' descriptions, the networks and `problem.toml`: every
/// part's solver, the stability of all of them together, the reference the bits equal, and the kind. With no part
/// replaced that is what the split of the problem said. To be called when a part's description was exchanged, and by a
/// check of the plan.
pub fn claims_from_files(dir: &Path, plan: &PartitionPlan) -> SplitResult<PartitionPlan> {
    let text = read_text(&dir.join("problem.toml"))?;
    let file = crate::problem_file::parse(&text).map_err(SplitError::from)?;
    let mut out = plan.clone();
    for (k, p) in out.parts.iter_mut().enumerate() {
        if let Some((solver, _)) = described(dir, plan, k)? {
            p.solver = solver;
        }
    }
    let networks = solvers(dir, &out)?;
    set_claims(&mut out, &file, networks.as_deref().unwrap_or(&[]))?;
    Ok(out)
}

/// The claims of a plan whose part `k` is computed by `networks[k]` (`None`: by the problem's own solver).
fn set_claims(plan: &mut PartitionPlan, file: &crate::problem_file::ProblemFile, networks: &[Option<Network>]) -> SplitResult<()> {
    let classical = crate::plan::instance_stability(&file.template(), &file.instance, true)?.0;
    let replaced: Vec<(usize, &Network)> = networks.iter().enumerate().filter_map(|(k, n)| Some((k, n.as_ref()?))).collect();
    plan.guarantees.stability = if replaced.is_empty() { classical } else { stability_of(&replaced, file.instance.grid.len(), &classical) };
    // with another solver in one part the run equals the same mixture on one device, not the original solver
    plan.guarantees.equivalence_reference = (!replaced.is_empty()).then(|| crate::plan::SAME_SOLVERS.to_string());
    plan.kind = plan.structure_native.kind(plan.keeps_the_original()).to_string();
    Ok(())
}

/// The solver part `k`'s description names, and the SHA-256 of its network when it has one. `None` for a part without
/// a description that can be read (a module). `E_PLAN_INVALID` for a description that is not the plan's.
fn described(dir: &Path, plan: &PartitionPlan, k: usize) -> SplitResult<Option<(String, Option<String>)>> {
    let Some(name) = plan.parts[k].artifact.as_ref().filter(|a| !a.ends_with(".wasm")) else { return Ok(None) };
    let text = read_text(&dir.join(name))?;
    if plan.parts[k].artifact_sha256.as_deref() != Some(crate::sha256::sha256_hex(text.as_bytes()).as_str()) {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", name, "the part's description is not the one the plan was written with (its SHA-256 differs)"));
    }
    let v = crate::json::parse(&text).map_err(|e| SplitError::bad_input(name, format!("{e:?}")))?;
    let member = |key: &str| v.get(key).and_then(|x| x.as_str()).map(str::to_string);
    let Some(solver) = member("solver") else { return Ok(None) };
    let network = match member("network") {
        None => None,
        Some(_) => Some(member("network_sha256").ok_or_else(|| SplitError::bad_input(name, "a network without \"network_sha256\""))?),
    };
    Ok(Some((solver, network)))
}

/// The form a part of the heat solver exchanges in, and the form a network would exchange in, as the details
/// of `E_INTERFACE_MISMATCH`.
fn forms(net: &Network) -> (Json, Json) {
    let expected = Json::object([("kind", Json::from("flux")), ("values_read_per_face", Json::from(2u64)), ("variables_per_face", Json::from(1u64)), ("format", Json::from("f64")), ("period_steps", Json::from(1u64))]);
    let w = net.widths();
    let actual = Json::object([
        ("kind", Json::from("flux")),
        ("values_read_per_face", Json::from(w.first().copied().unwrap_or(0) as u64)),
        ("variables_per_face", Json::from(w.last().copied().unwrap_or(0) as u64)),
        ("format", Json::from(net.arithmetic.format.name())),
        ("period_steps", Json::from(1u64)),
    ]);
    (expected, actual)
}

/// `E_INTERFACE_MISMATCH` unless `net` exchanges in the form of part `part` of `plan` (see the module's
/// description): the part's interfaces are flux interfaces exchanged every step, and the network reads two
/// values per face and gives one flux, in 64-bit numbers.
pub fn check_interface(net: &Network, plan: &PartitionPlan, part: usize) -> SplitResult<()> {
    let (expected, actual) = forms(net);
    if expected != actual {
        return Err(SplitError::interface_mismatch(expected, actual));
    }
    for i in plan.interfaces.iter().filter(|i| i.a == part || i.b == part) {
        if i.kind != crate::coupling::Kind::Flux || i.exchange.form != crate::plan::Form::Flux || i.exchange.period_steps != 1 {
            let planned = Json::object([
                ("kind", Json::from(i.kind.name())),
                ("form", Json::from(i.exchange.form.name())),
                ("period_steps", Json::from(i.exchange.period_steps)),
                ("interface", Json::from(i.id as u64)),
            ]);
            return Err(SplitError::interface_mismatch(planned, actual));
        }
    }
    Ok(())
}

/// The flux of the face between `lo` and `hi` (`hi` in the positive direction) as a part's solver computes it:
/// the classical `k (u_hi − u_lo)`, or the network of `(u_hi, u_lo)`.
fn face_flux(solver: Option<&Network>, k: f64, u_lo: f64, u_hi: f64) -> f64 {
    match solver {
        None => k * (u_hi - u_lo),
        Some(net) => forward(net, &[u_hi, u_lo])[0],
    }
}

struct Layout<'a> {
    grid: Grid<'a>,
    ndim: usize,
    n: usize,
    k: f64,
    fixed: bool,
}

fn layout<'a>(instance: &'a ProblemInstance, made: &'a crate::template::Instantiated) -> SplitResult<Layout<'a>> {
    let n = made.graph.len();
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    let mut point_of = vec![0usize; n];
    for (p, u) in made.unit_of[0].iter().enumerate() {
        if let Some(u) = u {
            point_of[*u as usize] = p;
        }
    }
    Ok(Layout {
        grid: Grid { inst: instance, dims: [g(0), g(1), g(2)], unit_of: &made.unit_of[0], point_of },
        ndim: instance.grid.len(),
        n,
        k: coefficient("heat", instance)?,
        fixed: instance.boundary == Boundary::Fixed,
    })
}

fn check_inputs(n: usize, initial: &[f64], part_of_unit: &[usize], solvers: &[Option<Network>]) -> SplitResult<()> {
    if initial.len() != n || part_of_unit.len() != n {
        return Err(SplitError::bad_input("initial", format!("{} values and {} parts for {n} units", initial.len(), part_of_unit.len())));
    }
    if part_of_unit.iter().any(|&p| p >= solvers.len()) {
        return Err(SplitError::bad_input("parts", "a unit's part has no solver entry"));
    }
    Ok(())
}

/// One step of unit `v` from its faces' fluxes: `flux(lo, hi)` gives the flux of the face between two units,
/// `own` the solver of the unit's part (for a face to the fixed value 0 outside the grid).
fn unit_step(l: &Layout<'_>, v: usize, u: f64, own: Option<&Network>, flux: &mut dyn FnMut(usize, usize, usize) -> f64) -> f64 {
    let mut acc = 0.0f64;
    for a in 0..l.ndim {
        let mut off = [0i32; 3];
        off[a] = -1;
        let low = match l.grid.nb(v, off) {
            Nb::Unit(w) => -flux(w, v, a),
            Nb::None if l.fixed => -face_flux(own, l.k, 0.0, u),
            _ => 0.0,
        };
        off[a] = 1;
        let high = match l.grid.nb(v, off) {
            Nb::Unit(w) => flux(v, w, a),
            Nb::None if l.fixed => face_flux(own, l.k, u, 0.0),
            _ => 0.0,
        };
        acc = if a == 0 { low + high } else { (acc + low) + high };
    }
    u + acc
}

/// The mixed configuration on one device: a plain loop over the grid. `part_of_unit` and `solvers` (`None`: the
/// classical solver; `Some`: the network of a replaced part) only say which solver computes which face: the
/// lower-numbered part of the two the face joins. Returns the state after every step.
pub fn run_mixed_single(instance: &ProblemInstance, initial: &[f64], part_of_unit: &[usize], solvers: &[Option<Network>], steps: u64) -> SplitResult<Vec<Vec<f64>>> {
    let made = crate::entries::builtin("heat", instance)?;
    crate::template::check_stability(&crate::entries::builtin_template("heat").expect("built in"), instance, true)?;
    crate::template::whole_steps_only(&crate::entries::builtin_template("heat").expect("built in"), instance)?;
    let l = layout(instance, &made)?;
    check_inputs(l.n, initial, part_of_unit, solvers)?;
    let mut cur = initial.to_vec();
    let mut states = Vec::with_capacity(steps as usize);
    for _ in 0..steps {
        let mut next = vec![0.0f64; l.n];
        for v in 0..l.n {
            let own = solvers[part_of_unit[v]].as_ref();
            next[v] = unit_step(&l, v, cur[v], own, &mut |lo, hi, _| {
                let owner = part_of_unit[lo].min(part_of_unit[hi]);
                face_flux(solvers[owner].as_ref(), l.k, cur[lo], cur[hi])
            });
        }
        cur = next;
        states.push(cur.clone());
    }
    Ok(states)
}

/// The result of [`run_mixed`].
#[derive(Clone, Debug, PartialEq)]
pub struct MixedRun {
    /// The state after every step.
    pub states: Vec<Vec<f64>>,
    /// What went from one part to another: `(from, to, values per step)`, in increasing order; every value is 8
    /// bytes, and there was one exchange per step.
    pub sent: Vec<(usize, usize, u64)>,
}

/// The mixed configuration split over its parts. Every part holds its own units' values only. In a step, for
/// every cut face the part that does not own it sends the owner its unit's value; the owner computes the flux
/// with its solver and sends it back; then every part advances its units from its own values, the fluxes it
/// computed and the fluxes it received.
pub fn run_mixed(instance: &ProblemInstance, initial: &[f64], part_of_unit: &[usize], solvers: &[Option<Network>], steps: u64) -> SplitResult<MixedRun> {
    let made = crate::entries::builtin("heat", instance)?;
    crate::template::check_stability(&crate::entries::builtin_template("heat").expect("built in"), instance, true)?;
    crate::template::whole_steps_only(&crate::entries::builtin_template("heat").expect("built in"), instance)?;
    let l = layout(instance, &made)?;
    check_inputs(l.n, initial, part_of_unit, solvers)?;
    let parts = solvers.len();
    // the cut faces (lo, hi, axis), by owner
    let mut cut: Vec<(usize, usize, usize)> = Vec::new();
    for v in 0..l.n {
        for a in 0..l.ndim {
            let mut off = [0i32; 3];
            off[a] = 1;
            if let Nb::Unit(w) = l.grid.nb(v, off) {
                if part_of_unit[v] != part_of_unit[w] {
                    cut.push((v, w, a));
                }
            }
        }
    }
    let mut sent: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    for &(lo, hi, _) in &cut {
        let owner = part_of_unit[lo].min(part_of_unit[hi]);
        let other = part_of_unit[lo].max(part_of_unit[hi]);
        *sent.entry((other, owner)).or_insert(0) += 1; // the unit's value
        *sent.entry((owner, other)).or_insert(0) += 1; // the flux
    }
    // every part's own values, by unit
    let mut own: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); parts];
    for v in 0..l.n {
        own[part_of_unit[v]].insert(v, initial[v]);
    }
    let mut states = Vec::with_capacity(steps as usize);
    for _ in 0..steps {
        // values to the owners, fluxes back
        let mut flux_at: Vec<BTreeMap<(usize, usize), f64>> = vec![BTreeMap::new(); parts];
        for &(lo, hi, a) in &cut {
            let (p_lo, p_hi) = (part_of_unit[lo], part_of_unit[hi]);
            let owner = p_lo.min(p_hi);
            let other = p_lo.max(p_hi);
            // the message from `other`: the value of its unit of this face
            let (mine, theirs) = if owner == p_lo { (lo, hi) } else { (hi, lo) };
            let received = own[other][&theirs];
            let held = own[owner][&mine];
            let (u_lo, u_hi) = if mine == lo { (held, received) } else { (received, held) };
            let f = face_flux(solvers[owner].as_ref(), l.k, u_lo, u_hi);
            flux_at[owner].insert((lo, a), f);
            // the message to `other`: the flux
            flux_at[other].insert((lo, a), f);
        }
        let mut next: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); parts];
        for p in 0..parts {
            let solver = solvers[p].as_ref();
            for (&v, &u) in &own[p] {
                let value = unit_step(&l, v, u, solver, &mut |lo, hi, a| match flux_at[p].get(&(lo, a)) {
                    Some(&f) if part_of_unit[lo] != part_of_unit[hi] => f,
                    // a face inside the part: both values are the part's own
                    _ => face_flux(solver, l.k, own[p][&lo], own[p][&hi]),
                });
                next[p].insert(v, value);
            }
        }
        own = next;
        let mut state = vec![0.0f64; l.n];
        for part in &own {
            for (&v, &u) in part {
                state[v] = u;
            }
        }
        states.push(state);
    }
    Ok(MixedRun { states, sent: sent.into_iter().map(|((a, b), n)| (a, b, n)).collect() })
}

/// The file of the network of a replaced part, relative to the output directory.
pub fn solver_path(part: usize) -> String {
    format!("parts/part-{part:04}.solver.dynm")
}

fn read_text(path: &Path) -> SplitResult<String> {
    std::fs::read_to_string(path).map_err(|e| SplitError::io(path, &e))
}

fn load(bytes: &[u8], place: &str) -> SplitResult<Network> {
    Network::from_mlp(&*crate::commands::load_network(bytes, place)?)
}

/// `dyne replace out/ --part N --solver nn.dynm`: see the module's description. Changes, in the output
/// directory: the network is copied to [`solver_path`]; the part's description gets `"solver":"neural"` and
/// the network's file and hash; `plan.json` gets the part's solver, the description's new hash, the
/// stability record, the kind `distributed` (one part no longer computes the original solver's steps) and the
/// reference its bits equal ([`crate::plan::SAME_SOLVERS`]). No other file and no other part's hash changes. Returns the text to print.
///
/// Errors, each leaving the directory as it was: `E_BAD_INPUT` (no such part, a directory that is not a split
/// heat problem's output, a file that is not a network); `E_INTERFACE_MISMATCH`; `E_STABILITY_UNVERIFIED` unless
/// `allow_unverified`.
pub fn replace(dir: &Path, part: usize, solver: &Path, allow_unverified: bool) -> SplitResult<String> {
    let plan_path = dir.join("plan.json");
    let mut plan = PartitionPlan::from_json(&read_text(&plan_path)?)?;
    if plan.mode != "exact" {
        return Err(SplitError::mode_unsupported("replace", "the run with a network in one part is made in the synchronous mode (`exact`); this plan is for the realtime mode"));
    }
    if part >= plan.parts.len() {
        return Err(SplitError::bad_input("--part", format!("the plan has {} parts", plan.parts.len())));
    }
    let problem_path = dir.join("problem.toml");
    if !problem_path.exists() {
        return Err(SplitError::mode_unsupported("replace", "a solver is replaced in the output of a split heat problem (problem.toml is not there)"));
    }
    let file = crate::problem_file::parse(&read_text(&problem_path)?).map_err(SplitError::from)?;
    if file.kind != "heat" {
        return Err(SplitError::mode_unsupported("replace", format!("a network that gives face fluxes replaces a part of the heat solver; this problem is {:?}", file.kind)));
    }
    let bytes = std::fs::read(solver).map_err(|e| SplitError::io(solver, &e))?;
    let net = load(&bytes, &solver.display().to_string())?;
    check_interface(&net, &plan, part)?;
    // together with the parts that were replaced before, and the problem's own record for the others
    let mut networks = solvers(dir, &plan)?.unwrap_or_else(|| vec![None; plan.parts.len()]);
    networks[part] = Some(net);
    set_claims(&mut plan, &file, &networks)?;
    let record = plan.guarantees.stability.clone();
    if record.status != "verified" && !allow_unverified {
        let why = record.evidence.iter().find(|(k, _)| k == "reason").map(|(_, v)| v.clone()).unwrap_or_else(|| {
            "the flux's coefficient or slope exceeds 1/(2d), or the classical parts were not verified".to_string()
        });
        return Err(SplitError::stability_unverified(format!("the network gives fluxes, which keeps the total, but its stability is not shown: {why}")));
    }
    let Some(relative) = plan.parts[part].artifact.clone() else {
        return Err(SplitError::bad_input("--part", "this part has no description in the output directory"));
    };
    if relative.ends_with(".wasm") {
        return Err(SplitError::mode_unsupported("replace", format!("part {part}'s artifact is a module for a microcontroller ({relative}), and a network has no such module")));
    }
    let old = read_text(&dir.join(&relative))?;
    let from = format!("\"solver\":\"{}\"", plan.parts[part].solver);
    if old.matches(&from).count() != 1 {
        return Err(SplitError::bad_input(relative, "the part's description does not name its solver once"));
    }
    let network_sha = crate::sha256::sha256_hex(&bytes);
    // an earlier replacement of this part goes with its solver
    let mut old = old;
    for key in ["network", "network_sha256"] {
        if let Some(at) = old.find(&format!(",\"{key}\":\"")) {
            let value = at + key.len() + 5;
            let end = value + old[value..].find('"').ok_or_else(|| SplitError::bad_input(&relative, "the part's description is not of its form"))? + 1;
            old.replace_range(at..end, "");
        }
    }
    let new = old.replace(&from, &format!("\"solver\":\"neural\",\"network\":\"{}\",\"network_sha256\":\"{network_sha}\"", solver_path(part)));
    let before = plan.parts[part].artifact_sha256.clone().unwrap_or_default();
    let after = crate::sha256::sha256_hex(new.as_bytes());
    plan.parts[part].solver = "neural".to_string();
    plan.parts[part].artifact_sha256 = Some(after.clone());
    std::fs::create_dir_all(dir.join("parts")).map_err(|e| SplitError::io(&dir.join("parts"), &e))?;
    crate::error::write_file_atomic(dir.join(solver_path(part)), &bytes)?;
    crate::error::write_file_atomic(dir.join(&relative), new.as_bytes())?;
    crate::error::write_file_atomic(&plan_path, plan.to_json().as_bytes())?;
    Ok(format!("part {part}: solver neural ({}); {relative} sha256 {before} -> {after}; stability {} ({})\n", solver_path(part), record.status, record.method))
}

/// The solvers of a plan's parts as read from its output directory: `None` for a classical part, the network of
/// a replaced one. `Ok(None)` when no part was replaced, or when the directory is not that of a split problem.
///
/// `E_PLAN_INVALID` when a part's network is not there or not the one its description names, and when the plan and a
/// description do not name the same solver.
pub fn solvers(dir: &Path, plan: &PartitionPlan) -> SplitResult<Option<Vec<Option<Network>>>> {
    if !dir.join("problem.toml").exists() || plan.parts.iter().all(|p| p.solver != "neural" && !dir.join(solver_path(p.id)).exists()) {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(plan.parts.len());
    for (k, p) in plan.parts.iter().enumerate() {
        let wrong = |what: &str| SplitError::plan_invalid("REQ-HY-1", format!("parts[{}].solver", p.id), what);
        let network = match described(dir, plan, k)? {
            Some((solver, _)) if solver != p.solver => return Err(wrong("the part's description names another solver")),
            Some((_, network)) => network,
            None => None,
        };
        let Some(sha) = network else {
            if p.solver == "neural" {
                return Err(wrong("the part's description names no network"));
            }
            out.push(None);
            continue;
        };
        let path = dir.join(solver_path(p.id));
        let bytes = std::fs::read(&path).map_err(|_| wrong("the part's network is not in the directory"))?;
        if crate::sha256::sha256_hex(&bytes) != sha {
            return Err(wrong("the part's network is not the one its description names (its SHA-256 differs)"));
        }
        out.push(Some(load(&bytes, &path.display().to_string())?));
    }
    Ok(out.iter().any(Option::is_some).then_some(out))
}

/// What [`run_dir`] gives: the final values, the exchanges, and whether the split run equalled the same mixed
/// configuration on one device at every step (`None`: not compared).
#[derive(Clone, Debug, PartialEq)]
pub struct MixedReport {
    pub values: Vec<f64>,
    pub steps: u64,
    pub sent: Vec<(usize, usize, u64)>,
    pub equal_to_single: Option<bool>,
    /// The largest relative change of the total over the steps (the total summed with compensation).
    pub total_drift: f64,
    pub text: String,
}

/// The sum with compensation for the rounding of every addition (Kahan's method).
pub fn compensated_sum(values: &[f64]) -> f64 {
    let (mut sum, mut c) = (0.0f64, 0.0f64);
    for &v in values {
        let y = v - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Runs the output directory of a split heat problem in which a part was replaced. `Ok(None)` when no part
/// was replaced (the ordinary run applies).
pub fn run_dir(dir: &Path, steps: Option<u64>, verify_single: bool) -> SplitResult<Option<MixedReport>> {
    let plan = PartitionPlan::from_json(&read_text(&dir.join("plan.json"))?)?;
    let Some(solvers) = solvers(dir, &plan)? else { return Ok(None) };
    crate::formats::check_f64(&plan, "the run with a network in place of a solver")?;
    let file = crate::problem_file::read_file(&dir.join("problem.toml")).map_err(SplitError::from)?;
    let n: usize = file.instance.grid.iter().map(|&g| g as usize).product();
    let made = crate::entries::builtin("heat", &file.instance)?;
    // initial values per grid point, then per unit
    let start = file.initial_state()?;
    let mut initial = vec![0.0f64; made.graph.len()];
    for p in 0..n {
        if let Some(u) = made.unit_of[0][p] {
            initial[u as usize] = start[p];
        }
    }
    let part_of_unit = plan.part_of_units(made.graph.len())?;
    let steps = steps.unwrap_or(file.steps);
    let run = run_mixed(&file.instance, &initial, &part_of_unit, &solvers, steps)?;
    let start_sum = compensated_sum(&initial);
    let mut drift = 0.0f64;
    for s in &run.states {
        let d = (compensated_sum(s) - start_sum).abs();
        drift = drift.max(if start_sum != 0.0 { d / start_sum.abs() } else { d });
    }
    let equal = if verify_single { Some(run_mixed_single(&file.instance, &initial, &part_of_unit, &solvers, steps)?.iter().zip(&run.states).all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()))) } else { None };
    let values = run.states.last().cloned().unwrap_or(initial);
    let replaced: Vec<String> = plan.parts.iter().filter(|p| solvers[p.id].is_some()).map(|p| p.id.to_string()).collect();
    let mut text = format!("problem: heat, {steps} steps; parts with a network in place of the solver: {}\n", replaced.join(", "));
    for &(a, b, count) in &run.sent {
        text += &format!("part {a} to part {b}: {steps} exchanges of {} bytes\n", count * 8);
    }
    text += &format!("largest relative change of the total: {drift:e}\n");
    if let Some(e) = equal {
        text += &format!("equal to the same mixed configuration on one device, every step, bit for bit: {}\n", if e { "yes" } else { "no" });
    }
    Ok(Some(MixedReport { values, steps, sent: run.sent, equal_to_single: equal, total_drift: drift, text }))
}
