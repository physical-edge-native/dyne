//! Explicit heat conduction where some places take several small steps within one step (local time steps,
//! issue #561, REQ-ST-5).
//!
//! Where the heat coefficient is so large that the whole time step `dt` breaks the stability condition, the
//! places concerned (the fast places, [`crate::template::substeps`]) take `m` steps of `dt / m`, each region of
//! touching fast places with a number `m` of its own; every other place
//! (the slow places) takes one step of `dt`. Written by an AI assistant from the rules below.
//!
//! One step:
//!
//! 1. The fast places take `m` small steps. A face between two fast places has the flux
//!    `(k / m) * (u_hi - u_lo)` of the values at the start of the small step, `k` being the face's coefficient
//!    `alpha_face * dt / dx²` and `alpha_face` the harmonic mean of the two places' coefficients. On a face between
//!    a slow and a fast place the slow value stays what it was at the start of the step; the face's fluxes of the
//!    `m` small steps are added up in order (`f_1`, then `+ f_2`, ...).
//! 2. The slow places take one step: a face between two slow places has the flux `k * (u_hi - u_lo)`; a face to
//!    a fast place has the sum of step 1, applied once. So what leaves one side of a face arrives on the other.
//!
//! A unit adds its faces' fluxes as [`crate::builtin_run`] does: per axis the lower then the upper face,
//! `low + high` for the first axis and `(acc + low) + high` for the others.
//!
//! Split: all fast places that touch each other are on one part (the coupling graph gives them one constraint
//! group; a table that cuts between two fast places is refused). On a cut face between a slow and a fast place the
//! slow part sends its value (8 bytes) and the fast part sends the face's summed flux (8 bytes), once per step.
//! On a cut face between two slow places the part with the lower number computes the flux and sends it, and the
//! other part sends its value. The split run and [`run_heat_multirate_single`] do the same additions in the same
//! order, so their states are equal bit for bit.
//!
//! [`crate::builtin_run::run_builtin`] and [`crate::builtin_run::run_builtin_single`] come here by themselves when
//! the instance has fast places; the runs that take whole steps only refuse such an instance
//! ([`crate::template::whole_steps_only`]).
//!
//! Limits: `heat` only; no solid cells; the exchange every step.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::builtin_run::{empty_measured, flow_index, invalid, unsupported, Grid, Nb};
use crate::error::SplitError;
use crate::exec::{ExchangeTable, Measured};
use crate::rational::Rational;
use crate::template::{self, Boundary, ProblemInstance};

/// The result of [`run_heat_multirate`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultirateRun {
    /// The state after every step, one value per unit.
    pub states: Vec<Vec<f64>>,
    /// What went over every exchange of the table.
    pub measured: Vec<Measured>,
    /// `substeps[unit]`: the small steps the unit takes within one step.
    pub substeps: Vec<u32>,
    /// The fluxes sent in the last step.
    pub fluxes: Vec<SentFlux>,
}

/// The flux of the face between the places `lo` and `hi`, as the part that computes it sends it to the other.
#[derive(Clone, Debug, PartialEq)]
pub struct SentFlux {
    pub from: usize,
    pub to: usize,
    pub lo: usize,
    pub hi: usize,
    pub value: f64,
}

/// What both runs compute from the instance: the small steps of every place and the coefficients.
struct Setup {
    sub: Vec<u32>,
    alpha: Vec<Rational>,
    dt_dx2: Rational,
}

fn setup(inst: &ProblemInstance, initial: &[f64]) -> Result<Setup, SplitError> {
    if !inst.local_time_steps {
        return Err(SplitError::bad_input("local_time_steps", "this run is for an instance that allows local time steps"));
    }
    if inst.solid.is_some() {
        return Err(unsupported("local time steps with solid cells"));
    }
    let t = template::equations::heat();
    template::check_stability(&t, inst, false)?;
    let sub = template::substeps(&t, inst)?.remove(0);
    let n = inst.points();
    if initial.len() != n {
        return Err(SplitError::bad_input("initial", format!("{} values for {n} units", initial.len())));
    }
    let c = inst.coefficients.get("alpha").ok_or_else(|| SplitError::bad_input("[coefficients] alpha", "this coefficient is required"))?;
    let alpha = match &c.values {
        Some(v) => v.clone(),
        None => vec![c.reference; n],
    };
    let dt_dx2 = inst
        .dt
        .checked_div(inst.spacing)
        .and_then(|x| x.checked_div(inst.spacing))
        .ok_or_else(|| SplitError::bad_input("problem", "dt / dx² does not fit an exact 128-bit fraction"))?;
    Ok(Setup { sub, alpha, dt_dx2 })
}

impl Setup {
    /// The coefficient of the face between the places `a` and `b` (`a == b`: the face to a fixed edge), for one
    /// small step if either place is fast: exact, then the nearest `f64`.
    fn k(&self, a: usize, b: usize) -> Result<f64, SplitError> {
        let m = self.sub[a].max(self.sub[b]) as u64;
        template::face(self.alpha[a], self.alpha[b])
            .and_then(|x| x.checked_mul(self.dt_dx2))
            .and_then(|x| x.checked_div(Rational::from_int(m)))
            .map(|x| x.to_f64())
            .ok_or_else(|| SplitError::bad_input("problem", "a face's coefficient does not fit an exact 128-bit fraction"))
    }
}

/// The run on one device as a plain loop over the grid, with the same small steps: the reference the split run is
/// compared with. It uses no partitioner, no exchange table and no exchange code. Returns the state after every
/// step.
///
/// Errors: `E_BAD_INPUT` for an instance without `local_time_steps`, a wrong number of initial values or a missing
/// coefficient; `E_UNSTABLE` when a condition does not hold even with the small steps; `E_MODE_UNSUPPORTED` for
/// solid cells.
pub fn run_heat_multirate_single(instance: &ProblemInstance, initial: &[f64], steps: u64) -> Result<Vec<Vec<f64>>, SplitError> {
    let s = setup(instance, initial)?;
    let ndim = instance.grid.len();
    let dims = instance.dims();
    let n = initial.len();
    let stride = [1, dims[0], dims[0] * dims[1]];
    let periodic = instance.boundary == Boundary::Periodic;
    let fixed = instance.boundary == Boundary::Fixed;
    // the neighbour of `v` along `a`, `up` or down; `None` at an edge (or when it is the place itself)
    let nb = |v: usize, a: usize, up: bool| -> Option<usize> {
        let x = v / stride[a] % dims[a];
        let y = if up {
            if x + 1 < dims[a] { x + 1 } else if periodic { 0 } else { return None }
        } else if x > 0 {
            x - 1
        } else if periodic {
            dims[a] - 1
        } else {
            return None;
        };
        (y != x).then(|| v - x * stride[a] + y * stride[a])
    };
    let m = s.sub.iter().copied().max().unwrap_or(1);
    let fast = |v: usize| s.sub[v] > 1;
    // the coefficient of every place's upper face per axis, and of its own (edge) faces
    let mut k_up = vec![[0.0f64; 3]; n];
    let mut k_own = vec![0.0f64; n];
    for v in 0..n {
        k_own[v] = s.k(v, v)?;
        for a in 0..ndim {
            if let Some(w) = nb(v, a, true) {
                k_up[v][a] = s.k(v, w)?;
            }
        }
    }
    let mut cur = initial.to_vec();
    let mut states = Vec::with_capacity(steps as usize);
    for _ in 0..steps {
        // 1. the fast places' small steps; `sum[v][a]`: the summed flux of the upper face of `v` along `a`
        let mut sum = vec![[0.0f64; 3]; n];
        let mut sub = cur.clone();
        for j in 0..m {
            let mut next = sub.clone();
            for v in (0..n).filter(|&v| fast(v) && s.sub[v] > j) {
                let u = sub[v];
                let mut acc = 0.0f64;
                for a in 0..ndim {
                    let low = match nb(v, a, false) {
                        Some(w) => -(k_up[w][a] * (u - if fast(w) { sub[w] } else { cur[w] })),
                        None if fixed => -(k_own[v] * (u - 0.0)),
                        None => 0.0,
                    };
                    let high = match nb(v, a, true) {
                        Some(w) => k_up[v][a] * (if fast(w) { sub[w] } else { cur[w] } - u),
                        None if fixed => k_own[v] * (0.0 - u),
                        None => 0.0,
                    };
                    acc = if a == 0 { low + high } else { (acc + low) + high };
                }
                next[v] = u + acc;
            }
            // the faces between a slow and a fast place add this small step's flux
            for lo in 0..n {
                for a in 0..ndim {
                    let Some(hi) = nb(lo, a, true) else { continue };
                    if fast(lo) != fast(hi) && s.sub[lo].max(s.sub[hi]) > j {
                        let (ulo, uhi) = if fast(lo) { (sub[lo], cur[hi]) } else { (cur[lo], sub[hi]) };
                        let f = k_up[lo][a] * (uhi - ulo);
                        sum[lo][a] = if j == 0 { f } else { sum[lo][a] + f };
                    }
                }
            }
            sub = next;
        }
        // 2. the slow places' step
        let mut next = sub;
        for v in (0..n).filter(|&v| !fast(v)) {
            let u = cur[v];
            let mut acc = 0.0f64;
            for a in 0..ndim {
                let low = match nb(v, a, false) {
                    Some(w) if fast(w) => -sum[w][a],
                    Some(w) => -(k_up[w][a] * (u - cur[w])),
                    None if fixed => -(k_own[v] * (u - 0.0)),
                    None => 0.0,
                };
                let high = match nb(v, a, true) {
                    Some(w) if fast(w) => sum[v][a],
                    Some(w) => k_up[v][a] * (cur[w] - u),
                    None if fixed => k_own[v] * (0.0 - u),
                    None => 0.0,
                };
                acc = if a == 0 { low + high } else { (acc + low) + high };
            }
            next[v] = u + acc;
        }
        cur = next;
        states.push(cur.clone());
    }
    Ok(states)
}

/// Runs explicit heat conduction with local time steps for `instance` from `initial` for `steps` steps, split as
/// `table` says (`None`: one part and no exchange, through the same code). See the module's description.
///
/// Errors: those of [`run_heat_multirate_single`]; `E_PLAN_INVALID` when the table cuts between two fast places or
/// does not deliver a value a part needs; `E_MODE_UNSUPPORTED` for an exchange or update period other than every
/// step.
pub fn run_heat_multirate(instance: &ProblemInstance, initial: &[f64], table: Option<&ExchangeTable>, steps: u64) -> Result<MultirateRun, SplitError> {
    run_received(instance, initial, table, steps, None)
}

/// One step of the parts under `table` from `values`, in which a part that does not compute a face's flux itself uses the one of `received`; one that is
/// not in it is not a number. For a part that is computed again from what it received: the values of its own units are then its own, and the other parts'
/// have no meaning.
pub fn step_heat_multirate_received(instance: &ProblemInstance, values: &[f64], table: &ExchangeTable, received: &[SentFlux]) -> Result<Vec<f64>, SplitError> {
    let of: BTreeMap<(usize, usize), f64> = received.iter().map(|f| ((f.lo, f.hi), f.value)).collect();
    Ok(run_received(instance, values, Some(table), 1, Some(&of))?.states.pop().expect("one step"))
}

fn run_received(instance: &ProblemInstance, initial: &[f64], table: Option<&ExchangeTable>, steps: u64, received: Option<&BTreeMap<(usize, usize), f64>>) -> Result<MultirateRun, SplitError> {
    let s = setup(instance, initial)?;
    let n = initial.len();
    let ndim = instance.grid.len();
    let single;
    let table = match table {
        Some(t) => t,
        None => {
            single = ExchangeTable { part: vec![0; n], parts: 1, flows: Vec::new(), interval: vec![1; n] };
            &single
        }
    };
    if table.part.len() != n || table.part.iter().any(|&p| p >= table.parts) {
        return Err(invalid("parts", "the table does not give every unit a part"));
    }
    if table.flows.iter().any(|f| f.period_steps != 1) || table.interval.iter().any(|&i| i != 1) {
        return Err(unsupported("an exchange or update period other than every step"));
    }
    let part = &table.part;
    let unit_of: Vec<Option<u64>> = (0..n as u64).map(Some).collect();
    let grid = Grid { inst: instance, dims: instance.dims(), unit_of: &unit_of, point_of: (0..n).collect() };
    let m = s.sub.iter().copied().max().unwrap_or(1);
    let fast = |v: usize| s.sub[v] > 1;
    let fixed = instance.boundary == Boundary::Fixed;
    let mut upper = vec![[None::<usize>; 3]; n];
    let mut lower = vec![[None::<usize>; 3]; n];
    let mut k_up = vec![[0.0f64; 3]; n];
    let mut k_own = vec![0.0f64; n];
    for v in 0..n {
        k_own[v] = s.k(v, v)?;
        for a in 0..ndim {
            let mut off = [0i32; 3];
            off[a] = 1;
            if let Nb::Unit(w) = grid.nb(v, off) {
                upper[v][a] = Some(w);
                k_up[v][a] = s.k(v, w)?;
            }
            off[a] = -1;
            if let Nb::Unit(w) = grid.nb(v, off) {
                lower[v][a] = Some(w);
            }
        }
    }
    // the cut faces, in increasing (lo, axis) order
    struct Cut {
        lo: usize,
        axis: usize,
        hi: usize,
        /// The part that computes the face's flux (the fast place's part; between slow places the lower part).
        computes: usize,
        flux_flow: usize,
    }
    let mut cuts: Vec<Cut> = Vec::new();
    // per exchange: the units whose values it carries
    let mut carried: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); table.flows.len()];
    for lo in 0..n {
        for a in 0..ndim {
            let Some(hi) = upper[lo][a] else { continue };
            if part[lo] == part[hi] {
                continue;
            }
            let place = format!("face ({lo},{hi})");
            let computes = match (fast(lo), fast(hi)) {
                (true, true) => return Err(invalid(place, "two places that take small steps together are on different parts")),
                (true, false) => part[lo],
                (false, true) => part[hi],
                (false, false) => part[lo].min(part[hi]),
            };
            let (theirs, other) = if part[lo] == computes { (hi, part[hi]) } else { (lo, part[lo]) };
            let value_flow = flow_index(table, other, computes).filter(|&i| table.flows[i].units.binary_search(&theirs).is_ok()).ok_or_else(|| {
                invalid(place.clone(), format!("part {computes} computes the face's flux and needs the value of unit {theirs}, which the table does not deliver"))
            })?;
            let flux_flow = flow_index(table, computes, other)
                .ok_or_else(|| invalid(place, format!("the table has no exchange from part {computes} to part {other} to carry the face's flux")))?;
            carried[value_flow].insert(theirs);
            cuts.push(Cut { lo, axis: a, hi, computes, flux_flow });
        }
    }
    let mut measured = empty_measured(table);
    for (i, me) in measured.iter_mut().enumerate() {
        me.values_per_exchange = carried[i].len() as u64 + cuts.iter().filter(|c| c.flux_flow == i).count() as u64;
        me.bytes_per_exchange = 8 * me.values_per_exchange;
    }
    let cut_at: BTreeMap<(usize, usize), usize> = cuts.iter().enumerate().map(|(i, c)| ((c.lo, c.axis), i)).collect();
    let mut cur = initial.to_vec();
    let mut states = Vec::with_capacity(steps as usize);
    let mut fluxes = Vec::new();
    for _ in 0..steps {
        fluxes.clear();
        // the values the computing parts need arrive: halo[part][unit]
        let mut halo: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); table.parts];
        for (i, f) in table.flows.iter().enumerate() {
            for &u in &carried[i] {
                halo[f.to].insert(u, cur[u]);
            }
            if measured[i].values_per_exchange > 0 {
                measured[i].exchanges += 1;
                measured[i].bytes += measured[i].bytes_per_exchange;
            }
        }
        // the value of the slow unit `w` at the start of the step, as part `p` has it
        let slow = |w: usize, p: usize, halo: &[BTreeMap<usize, f64>]| -> f64 { if part[w] == p { cur[w] } else { halo[p][&w] } };
        // 1. the fast units' small steps, each on its own part
        let mut sum = vec![[0.0f64; 3]; n];
        let mut sub = cur.clone();
        for j in 0..m {
            let mut next = sub.clone();
            for v in (0..n).filter(|&v| fast(v) && s.sub[v] > j) {
                let u = sub[v];
                let other = |w: usize| if fast(w) { sub[w] } else { slow(w, part[v], &halo) };
                let mut acc = 0.0f64;
                for a in 0..ndim {
                    let low = match lower[v][a] {
                        Some(w) => -(k_up[w][a] * (u - other(w))),
                        None if fixed => -(k_own[v] * (u - 0.0)),
                        None => 0.0,
                    };
                    let high = match upper[v][a] {
                        Some(w) => k_up[v][a] * (other(w) - u),
                        None if fixed => k_own[v] * (0.0 - u),
                        None => 0.0,
                    };
                    acc = if a == 0 { low + high } else { (acc + low) + high };
                }
                next[v] = u + acc;
            }
            for lo in 0..n {
                for a in 0..ndim {
                    let Some(hi) = upper[lo][a] else { continue };
                    if fast(lo) != fast(hi) && s.sub[lo].max(s.sub[hi]) > j {
                        // the fast unit's part adds up
                        let (ulo, uhi) = if fast(lo) { (sub[lo], slow(hi, part[lo], &halo)) } else { (slow(lo, part[hi], &halo), sub[hi]) };
                        let f = k_up[lo][a] * (uhi - ulo);
                        sum[lo][a] = if j == 0 { f } else { sum[lo][a] + f };
                    }
                }
            }
            sub = next;
        }
        // the computing parts write their cut faces' fluxes into the messages; the other parts read them
        let mut wire: Vec<Vec<u8>> = vec![Vec::new(); table.flows.len()];
        let mut at = vec![0usize; cuts.len()];
        for (i, c) in cuts.iter().enumerate() {
            let f = if fast(c.lo) != fast(c.hi) {
                sum[c.lo][c.axis]
            } else {
                k_up[c.lo][c.axis] * (slow(c.hi, c.computes, &halo) - slow(c.lo, c.computes, &halo))
            };
            at[i] = wire[c.flux_flow].len();
            wire[c.flux_flow].extend_from_slice(&f.to_le_bytes());
            fluxes.push(SentFlux { from: c.computes, to: table.flows[c.flux_flow].to, lo: c.lo, hi: c.hi, value: f });
        }
        // the flux of the upper face of `lo` along `a`, as the slow unit `me` has it
        let flux = |lo: usize, a: usize, hi: usize, me: usize| -> f64 {
            match cut_at.get(&(lo, a)) {
                Some(&i) => {
                    let c = &cuts[i];
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&wire[c.flux_flow][at[i]..at[i] + 8]);
                    let sent = f64::from_le_bytes(b);
                    // the computing part uses the value it sent
                    match received {
                        Some(of) if part[me] != c.computes => of.get(&(c.lo, c.hi)).copied().unwrap_or(f64::NAN),
                        _ => sent,
                    }
                }
                None if fast(lo) != fast(hi) => sum[lo][a],
                None => k_up[lo][a] * (cur[hi] - cur[lo]),
            }
        };
        // 2. the slow units' step
        let mut next = sub;
        for v in (0..n).filter(|&v| !fast(v)) {
            let u = cur[v];
            let mut acc = 0.0f64;
            for a in 0..ndim {
                let low = match lower[v][a] {
                    Some(w) => -flux(w, a, v, v),
                    None if fixed => -(k_own[v] * (u - 0.0)),
                    None => 0.0,
                };
                let high = match upper[v][a] {
                    Some(w) => flux(v, a, w, v),
                    None if fixed => k_own[v] * (0.0 - u),
                    None => 0.0,
                };
                acc = if a == 0 { low + high } else { (acc + low) + high };
            }
            next[v] = u + acc;
        }
        cur = next;
        states.push(cur.clone());
    }
    Ok(MultirateRun { states, measured, substeps: s.sub, fluxes })
}
