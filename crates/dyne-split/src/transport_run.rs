//! A quantity carried by the airflow: the lattice Boltzmann run with a scalar field (a gas concentration, a
//! temperature) that takes its velocity from the airflow's result (issue #561).
//!
//! The airflow itself does not use a flow direction: every cell exchanges with all its neighbours every step, so
//! its interfaces carry populations both ways, always. The scalar is moved by the first-order upwind scheme in
//! flux form with the velocity the airflow has at that step. For the face between a cell `lo` and its neighbour
//! `hi` in the positive direction of axis `a`:
//!
//! ```text
//! u_face = 0.5 * (u_lo[a] + u_hi[a])          the two cells' velocities before the step, lattice units
//! F      = u_face * c_lo   if u_face > 0      the upstream cell's value
//!          u_face * c_hi   if u_face < 0
//!          0               if u_face = 0, and at a wall
//! c'     = c + sum over axes of (F_lower - F_upper)      axis by axis, the lower face first
//! ```
//!
//! What one cell loses through a face the other gains, to the bit, so the total is kept up to the rounding of the
//! sums.
//!
//! Split over parts ([`run_transport`]), both sides of a cut face compute the same `u_face`: each has its own
//! cell's populations and, through the airflow's exchange, the neighbour's. So both know, at every step and
//! without any further message, which way the face carries the scalar, and only the upstream side sends its
//! cell's value (8 bytes), to the side that reads it. When the airflow turns at a face, the direction of the
//! scalar's exchange over that face turns with it at the same step on both sides; the run counts those turns.
//! The result equals the run on one device ([`run_transport_single`], a plain loop) bit for bit, before and
//! after any turn.
//!
//! The scheme is stable while every velocity component stays within `1 / 3` (lattice units, three dimensions); the
//! run checks this at every step and stops with `E_UNSTABLE` otherwise, since the velocity is a result and cannot
//! be checked beforehand.
//!
//! A plan of the two-field template was made for a flow no faster than the coefficient `u_ref` (m/s): the couplings'
//! strengths and time scales come from it. When the instance has `u_ref`, the run also checks at every step that no
//! velocity component exceeds `u_ref * dt / dx`, and stops with `E_BAD_INPUT` naming the step and the cell
//! otherwise: the split was then decided for another flow.
//!
//! In three dimensions the airflow is the nineteen-direction scheme of `flow3d-core`; in two dimensions it is the
//! nine-direction scheme written here ([`d2q9`]), with the same fixed order of operations. The exchange table may
//! be the airflow's own plan (one unit per cell) or the plan of the two-field template
//! `template::equations::lbm_with_scalar` (the airflow's units, then the scalar's; a cell's two units share a
//! group, so they are on the same part).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use flow3d_core::{Cell, Q};

use crate::builtin_run::{unsupported, Grid, Nb};
use crate::error::SplitError;
use crate::exec::ExchangeTable;
use crate::template::{Boundary, ProblemInstance};

/// The nine-direction lattice Boltzmann arithmetic in two dimensions (BGK), in a fixed order of operations:
/// `rho = ((f0 + f1) + ...)`, `j` likewise, `u = j / rho`,
/// `feq_i = (w_i * rho) * (((1 + 3 cu) + (4.5 cu) cu) - 1.5 usq)`, `f*_i = f_i - omega * (f_i - feq_i)`.
pub mod d2q9 {
    /// Number of lattice velocities.
    pub const Q: usize = 9;
    /// The velocities: rest, then pairs that point in opposite directions.
    pub const C: [[i32; 3]; Q] = [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]];

    pub fn weights() -> [f64; Q] {
        let mut w = [1.0 / 36.0; Q];
        w[0] = 4.0 / 9.0;
        for wi in w.iter_mut().take(5).skip(1) {
            *wi = 1.0 / 9.0;
        }
        w
    }

    pub const fn opp(i: usize) -> usize {
        if i == 0 {
            0
        } else if i % 2 == 1 {
            i + 1
        } else {
            i - 1
        }
    }

    pub fn equilibrium(rho: f64, u: [f64; 3], out: &mut [f64]) {
        let w = weights();
        let usq = u[0] * u[0] + u[1] * u[1];
        for i in 0..Q {
            let cu = C[i][0] as f64 * u[0] + C[i][1] as f64 * u[1];
            out[i] = (w[i] * rho) * (((1.0 + 3.0 * cu) + (4.5 * cu) * cu) - 1.5 * usq);
        }
    }

    pub fn moments(f: &[f64]) -> (f64, [f64; 3]) {
        let mut rho = f[0];
        for v in &f[1..Q] {
            rho += *v;
        }
        let mut j = [f[0] * C[0][0] as f64, f[0] * C[0][1] as f64];
        for i in 1..Q {
            for a in 0..2 {
                j[a] += f[i] * C[i][a] as f64;
            }
        }
        (rho, [j[0] / rho, j[1] / rho, 0.0])
    }

    pub fn post_collision(f: &[f64], omega: f64, out: &mut [f64]) {
        let (rho, u) = moments(f);
        let mut feq = [0.0; Q];
        equilibrium(rho, u, &mut feq);
        for i in 0..Q {
            out[i] = f[i] - omega * (f[i] - feq[i]);
        }
    }
}

/// The lattice of a run: nineteen directions in 3D, nine in 2D. Populations are kept in arrays of nineteen; in 2D
/// only the first nine are used.
#[derive(Clone, Copy)]
struct Lattice {
    q: usize,
    ndim: usize,
}

impl Lattice {
    fn c(&self, i: usize) -> [i32; 3] {
        if self.ndim == 2 {
            d2q9::C[i]
        } else {
            flow3d_core::C[i]
        }
    }

    fn opp(&self, i: usize) -> usize {
        if self.ndim == 2 {
            d2q9::opp(i)
        } else {
            flow3d_core::opp(i)
        }
    }

    fn rest(&self, rho: f64) -> [f64; Q] {
        let mut e = [0.0; Q];
        if self.ndim == 2 {
            d2q9::equilibrium(rho, [0.0; 3], &mut e);
        } else {
            flow3d_core::equilibrium(rho, [0.0; 3], &mut e);
        }
        e
    }

    fn velocity(&self, f: &[f64; Q]) -> [f64; 3] {
        if self.ndim == 2 {
            d2q9::moments(f).1
        } else {
            flow3d_core::moments(f).1
        }
    }

    fn collide(&self, f: &[f64; Q], omega: f64) -> [f64; Q] {
        let mut o = [0.0; Q];
        if self.ndim == 2 {
            d2q9::post_collision(f, omega, &mut o);
        } else {
            flow3d_core::post_collision(Cell::Fluid, f, omega, [0.0; 3], &mut o);
        }
        o
    }

    /// The largest velocity component the carried scalar's step is stable for: `1 / d`.
    fn limit(&self) -> f64 {
        1.0 / self.ndim as f64
    }
}

/// What went over one directed exchange (one flow of the table).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportMeasured {
    pub interface: usize,
    pub from: usize,
    pub to: usize,
    /// The airflow's populations: bytes of one exchange (every step, both ways).
    pub air_bytes_per_exchange: u64,
    pub exchanges: u64,
    /// The scalar's values sent this way over the whole run, in bytes, and the most in one step.
    pub scalar_bytes: u64,
    pub scalar_bytes_max_per_step: u64,
    /// Steps at which nothing of the scalar went this way.
    pub scalar_silent_steps: u64,
}

/// The result of [`run_transport`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransportRun {
    /// The scalar of every unit after every step.
    pub scalar: Vec<Vec<f64>>,
    /// The airflow's populations after the last step (19 per unit).
    pub air: Vec<f64>,
    pub measured: Vec<TransportMeasured>,
    /// How many times a cut face changed the direction in which it carries the scalar.
    pub face_turns: u64,
}

fn check(instance: &ProblemInstance, density: &[f64], scalar: &[f64], n: usize) -> Result<(f64, Lattice), SplitError> {
    let ndim = instance.grid.len();
    if ndim != 2 && ndim != 3 {
        return Err(unsupported("the lattice Boltzmann arithmetic is for 2D (nine directions) and 3D (nineteen)"));
    }
    if instance.boundary == Boundary::Fixed {
        return Err(unsupported("a fixed boundary for the lattice Boltzmann method"));
    }
    crate::template::check_stability(&crate::template::equations::lbm(), instance, false)?;
    let tau = instance.coefficients.get("tau").ok_or_else(|| SplitError::bad_input("[coefficients] tau", "this coefficient is required"))?;
    if tau.values.is_some() {
        return Err(unsupported("a coefficient given per place"));
    }
    if density.len() != n || scalar.len() != n {
        return Err(SplitError::bad_input("initial", format!("{} densities and {} scalar values for {n} cells", density.len(), scalar.len())));
    }
    Ok((1.0 / tau.reference.to_f64(), Lattice { q: if ndim == 2 { d2q9::Q } else { Q }, ndim }))
}

/// Every cell's neighbours: the upper and lower one along each axis, and the source of every population.
struct Cells {
    n: usize,
    upper: Vec<[Nb; 3]>,
    lower: Vec<[Nb; 3]>,
    source: Vec<[Nb; Q]>,
}

fn cells(instance: &ProblemInstance, lat: Lattice) -> Result<Cells, SplitError> {
    // the airflow's own graph gives the cells (a solid cell has none)
    let made = crate::entries::builtin("lbm", instance)?;
    let n = made.graph.len();
    let g = |a: usize| instance.grid.get(a).copied().unwrap_or(1) as usize;
    let mut point_of = vec![0usize; n];
    for (p, u) in made.unit_of[0].iter().enumerate() {
        if let Some(u) = u {
            point_of[*u as usize] = p;
        }
    }
    let grid = Grid { inst: instance, dims: [g(0), g(1), g(2)], unit_of: &made.unit_of[0], point_of };
    let mut upper = vec![[Nb::None; 3]; n];
    let mut lower = vec![[Nb::None; 3]; n];
    let mut source = vec![[Nb::None; Q]; n];
    for v in 0..n {
        for a in 0..lat.ndim {
            let mut off = [0i32; 3];
            off[a] = 1;
            upper[v][a] = grid.nb(v, off);
            off[a] = -1;
            lower[v][a] = grid.nb(v, off);
        }
        for i in 0..lat.q {
            let c = lat.c(i);
            source[v][i] = if i == 0 { Nb::Itself } else { grid.nb(v, [-c[0], -c[1], -c[2]]) };
        }
    }
    Ok(Cells { n, upper, lower, source })
}

/// The flux through the face `(lo, hi)` in the positive direction of its axis.
fn face_flux(u_lo: f64, u_hi: f64, c_lo: f64, c_hi: f64) -> f64 {
    let uf = 0.5 * (u_lo + u_hi);
    if uf > 0.0 {
        uf * c_lo
    } else if uf < 0.0 {
        uf * c_hi
    } else {
        0.0
    }
}

/// The largest velocity component the plan assumed, in lattice units (`u_ref dt / dx`); `None` without `u_ref`.
fn assumed_speed(instance: &ProblemInstance) -> Result<Option<f64>, SplitError> {
    let Some(u) = instance.coefficients.get("u_ref") else { return Ok(None) };
    if u.values.is_some() {
        return Err(unsupported("a coefficient given per place"));
    }
    let x = u.reference.checked_mul(instance.dt).and_then(|x| x.checked_div(instance.spacing));
    x.map(|x| Some(x.to_f64())).ok_or_else(|| SplitError::bad_input("coefficients.u_ref", "u_ref dt / dx does not fit an exact 128-bit fraction"))
}

/// The two checks of a step's velocities: the scheme's stability, then the plan's assumption.
fn check_speeds(step: u64, u: &[[f64; 3]], lat: Lattice, assumed: Option<f64>) -> Result<(), SplitError> {
    let above = |limit: f64| u.iter().position(|u| u.iter().any(|x| !(x.abs() <= limit)));
    if let Some(v) = above(lat.limit()) {
        return Err(too_fast(step, v, u[v], lat));
    }
    if let Some((limit, v)) = assumed.and_then(|limit| above(limit).map(|v| (limit, v))) {
        let worst = u[v].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        return Err(SplitError::bad_input("coefficients.u_ref", format!("the airflow reached the speed {worst} at cell {v} in step {step}, above u_ref dt / dx = {limit} (lattice units): the couplings were computed for a slower flow; give a larger u_ref")));
    }
    Ok(())
}

fn too_fast(step: u64, v: usize, u: [f64; 3], lat: Lattice) -> SplitError {
    let worst = u.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    SplitError::unstable(format!("|u| <= 1/{} for the carried scalar (cell {v}, step {step})", lat.ndim), format!("{worst}"), format!("1/{}", lat.ndim))
}

/// The run on one device, as a plain loop: the airflow and the scalar it carries. `density` and `scalar` give the
/// initial density and scalar of every cell. Returns the scalar after every step and the last populations (19 per
/// cell in 3D, 9 in 2D).
pub fn run_transport_single(instance: &ProblemInstance, density: &[f64], scalar: &[f64], steps: u64) -> Result<(Vec<Vec<f64>>, Vec<f64>), SplitError> {
    let made_n = crate::entries::builtin("lbm", instance)?.graph.len();
    let (omega, lat) = check(instance, density, scalar, made_n)?;
    let assumed = assumed_speed(instance)?;
    let cl = cells(instance, lat)?;
    let n = cl.n;
    let mut f: Vec<[f64; Q]> = density.iter().map(|&rho| lat.rest(rho)).collect();
    let mut c = scalar.to_vec();
    let mut out = Vec::with_capacity(steps as usize);
    for step in 0..steps {
        let u: Vec<[f64; 3]> = f.iter().map(|p| lat.velocity(p)).collect();
        check_speeds(step, &u, lat, assumed)?;
        let mut next_c = vec![0.0f64; n];
        for v in 0..n {
            let mut acc = 0.0f64;
            for a in 0..lat.ndim {
                let low = match cl.lower[v][a] {
                    Nb::Unit(w) => face_flux(u[w][a], u[v][a], c[w], c[v]),
                    _ => 0.0,
                };
                let high = match cl.upper[v][a] {
                    Nb::Unit(w) => face_flux(u[v][a], u[w][a], c[v], c[w]),
                    _ => 0.0,
                };
                acc = if a == 0 { low - high } else { (acc + low) - high };
            }
            next_c[v] = c[v] + acc;
        }
        let post: Vec<[f64; Q]> = f.iter().map(|p| lat.collide(p, omega)).collect();
        let mut next_f = vec![[0.0f64; Q]; n];
        for v in 0..n {
            for i in 0..lat.q {
                next_f[v][i] = match cl.source[v][i] {
                    Nb::Unit(w) => post[w][i],
                    Nb::Itself => post[v][i],
                    Nb::None => post[v][lat.opp(i)],
                };
            }
        }
        f = next_f;
        c = next_c;
        out.push(c.clone());
    }
    Ok((out, f.iter().flat_map(|p| p[..lat.q].to_vec()).collect()))
}

/// The run split as `table` says: the airflow's plan (one unit per cell), or the plan of the two-field template
/// (the airflow's units, then the scalar's, a cell's two units on the same part). See the module's description.
///
/// Errors: as [`run_transport_single`]; `E_PLAN_INVALID` when a part does not receive the populations of a
/// neighbouring cell it reads, or when a cell's two units are on different parts.
pub fn run_transport(instance: &ProblemInstance, density: &[f64], scalar: &[f64], table: &ExchangeTable, steps: u64) -> Result<TransportRun, SplitError> {
    let made_n = crate::entries::builtin("lbm", instance)?.graph.len();
    let (omega, lat) = check(instance, density, scalar, made_n)?;
    let assumed = assumed_speed(instance)?;
    let cl = cells(instance, lat)?;
    let n = cl.n;
    let two_fields = table.part.len() == 2 * n;
    if (table.part.len() != n && !two_fields) || table.part.iter().any(|&p| p >= table.parts) {
        return Err(SplitError::plan_invalid("REQ-EXC-2", "parts", "the table does not give every cell's units a part"));
    }
    if two_fields && (0..n).any(|v| table.part[v] != table.part[n + v]) {
        return Err(SplitError::plan_invalid("REQ-SP-1", "parts", "a cell's airflow unit and its scalar unit are on different parts"));
    }
    if table.flows.iter().any(|f| f.period_steps != 1) || table.interval.iter().any(|&i| i != 1) {
        return Err(unsupported("an exchange or update period other than every step"));
    }
    let part = &table.part[..n];
    let flow_of = |from: usize, to: usize| table.flows.iter().position(|f| f.from == from && f.to == to);
    // the airflow's cells of every flow
    let air_units: Vec<Vec<usize>> = table.flows.iter().map(|f| f.units.iter().copied().filter(|&u| u < n).collect()).collect();
    let mut measured: Vec<TransportMeasured> = table
        .flows
        .iter()
        .zip(&air_units)
        .map(|(f, units)| TransportMeasured {
            interface: f.interface,
            from: f.from,
            to: f.to,
            air_bytes_per_exchange: (units.len() * lat.q * 8) as u64,
            exchanges: 0,
            scalar_bytes: 0,
            scalar_bytes_max_per_step: 0,
            scalar_silent_steps: 0,
        })
        .collect();
    let mut f: Vec<[f64; Q]> = density.iter().map(|&rho| lat.rest(rho)).collect();
    let mut c = scalar.to_vec();
    let mut out = Vec::with_capacity(steps as usize);
    // the direction every cut face last carried the scalar in: 1 (lo to hi), -1
    let mut last_way: BTreeMap<(usize, usize), i8> = BTreeMap::new();
    let mut face_turns = 0u64;
    let missing = |v: usize, w: usize| {
        SplitError::plan_invalid("REQ-EXC-2", format!("cell {v}"), format!("it reads cell {w} of another part, whose populations the table does not deliver"))
    };
    for step in 0..steps {
        // 1. the airflow's exchange: every part receives the populations of the cells next to it
        let mut air_halo: Vec<BTreeMap<usize, [f64; Q]>> = vec![BTreeMap::new(); table.parts];
        for (i, fl) in table.flows.iter().enumerate() {
            for &w in &air_units[i] {
                air_halo[fl.to].insert(w, f[w]);
            }
            measured[i].exchanges += 1;
        }
        // the populations of `w` as part `p` has them
        let air = |p: usize, v: usize, w: usize| -> Result<[f64; Q], SplitError> {
            if part[w] == p {
                Ok(f[w])
            } else {
                air_halo[p].get(&w).copied().ok_or_else(|| missing(v, w))
            }
        };
        let own_u: Vec<[f64; 3]> = f.iter().map(|p| lat.velocity(p)).collect();
        check_speeds(step, &own_u, lat, assumed)?;
        // 2. the scalar's exchange: over every cut face the upstream side sends its value, decided on both sides
        //    from the same two velocities; a face with no flow sends nothing
        let mut scalar_halo: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); table.parts];
        let mut sent_units: Vec<Vec<usize>> = vec![Vec::new(); table.flows.len()];
        for lo in 0..n {
            for a in 0..lat.ndim {
                let Nb::Unit(hi) = cl.upper[lo][a] else { continue };
                if part[lo] == part[hi] {
                    continue;
                }
                // the velocity of the other cell, from the populations each side received
                let u_hi_at_lo = lat.velocity(&air(part[lo], lo, hi)?)[a];
                let u_lo_at_hi = lat.velocity(&air(part[hi], hi, lo)?)[a];
                let uf_lo = 0.5 * (own_u[lo][a] + u_hi_at_lo);
                let uf_hi = 0.5 * (u_lo_at_hi + own_u[hi][a]);
                debug_assert_eq!(uf_lo.to_bits(), uf_hi.to_bits(), "both sides compute the same face velocity");
                let way: i8 = if uf_lo > 0.0 { 1 } else if uf_hi < 0.0 { -1 } else { 0 };
                let (from, to) = match way {
                    1 => (lo, hi),
                    -1 => (hi, lo),
                    _ => continue,
                };
                let before = last_way.insert((lo, hi), way).unwrap_or(0);
                if before != 0 && before != way {
                    face_turns += 1;
                }
                let i = flow_of(part[from], part[to]).ok_or_else(|| missing(to, from))?;
                sent_units[i].push(from);
                scalar_halo[part[to]].insert(from, c[from]);
            }
        }
        for (i, units) in sent_units.iter_mut().enumerate() {
            units.sort_unstable();
            units.dedup();
            let bytes = 8 * units.len() as u64;
            measured[i].scalar_bytes += bytes;
            measured[i].scalar_bytes_max_per_step = measured[i].scalar_bytes_max_per_step.max(bytes);
            if bytes == 0 {
                measured[i].scalar_silent_steps += 1;
            }
        }
        // 3. the scalar's update: a part reads a value of another part only where the face brings it in
        let mut next_c = vec![0.0f64; n];
        for v in 0..n {
            let p = part[v];
            let flux = |lo: usize, hi: usize, a: usize| -> Result<f64, SplitError> {
                let other = if lo == v { hi } else { lo };
                if part[other] == p {
                    return Ok(face_flux(own_u[lo][a], own_u[hi][a], c[lo], c[hi]));
                }
                let u_other = lat.velocity(&air(p, v, other)?)[a];
                let (u_lo, u_hi) = if lo == v { (own_u[v][a], u_other) } else { (u_other, own_u[v][a]) };
                let uf = 0.5 * (u_lo + u_hi);
                // the other cell's value is needed only when it is the upstream one; then it was received
                let upstream_is_other = (uf > 0.0 && lo == other) || (uf < 0.0 && hi == other);
                let c_other = if upstream_is_other { scalar_halo[p].get(&other).copied().ok_or_else(|| missing(v, other))? } else { 0.0 };
                let (c_lo, c_hi) = if lo == v { (c[v], c_other) } else { (c_other, c[v]) };
                Ok(face_flux(u_lo, u_hi, c_lo, c_hi))
            };
            let mut acc = 0.0f64;
            for a in 0..lat.ndim {
                let low = match cl.lower[v][a] {
                    Nb::Unit(w) => flux(w, v, a)?,
                    _ => 0.0,
                };
                let high = match cl.upper[v][a] {
                    Nb::Unit(w) => flux(v, w, a)?,
                    _ => 0.0,
                };
                acc = if a == 0 { low - high } else { (acc + low) - high };
            }
            next_c[v] = c[v] + acc;
        }
        // 4. the airflow's step: every part collides its own cells and the received ones
        let own: Vec<[f64; Q]> = f.iter().map(|p| lat.collide(p, omega)).collect();
        let mut next_f = vec![[0.0f64; Q]; n];
        for v in 0..n {
            for i in 0..lat.q {
                next_f[v][i] = match cl.source[v][i] {
                    Nb::Itself => own[v][i],
                    Nb::None => own[v][lat.opp(i)],
                    Nb::Unit(w) if part[w] == part[v] => own[w][i],
                    Nb::Unit(w) => lat.collide(&air(part[v], v, w)?, omega)[i],
                };
            }
        }
        f = next_f;
        c = next_c;
        out.push(c.clone());
    }
    Ok(TransportRun { scalar: out, air: f.iter().flat_map(|p| p[..lat.q].to_vec()).collect(), measured, face_turns })
}
