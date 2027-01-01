//! The built-in heat, wave and vibration solvers as tables that one kernel reads, whole or in parts.
//!
//! [`Stencil::of`] turns a problem into two tables: for every unit and every face the neighbour and the coefficient. The
//! shape of the grid, its walls and its edges are in the tables, so the kernel (`flux_step.cu`) is the same for all of
//! them. [`Stencil::divide`] gives every part its own tables and says which values the parts exchange before each step.
//!
//! **Values, not fluxes.** Both parts at a cut face receive the other's value and compute the same flux from the same two
//! numbers. The split run of `dyne-split` sends a value one way and the flux the other way; along a straight cut that is
//! the same number of bytes, and at a corner this sends a value once where the other sends a flux per face.
//!
//! **Limits.** Values before step 0 are at rest. A problem with local time steps that places really take is refused, and so
//! are the other built-in solvers.

use dyne_split::builtin_run::Arithmetic;
use dyne_split::entries::builtin_template;
use dyne_split::error::{SplitError, SplitResult};
use dyne_split::num::Format;
use dyne_split::rational::Rational;
use dyne_split::template::{check_stability, Boundary, ProblemInstance};

/// A face that is not there, and a face to a neighbour that always has the value 0 (`flux_step.cu`).
pub const NO_FACE: i32 = -1;
pub const FIXED: i32 = -2;

/// A problem as the kernel reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Stencil {
    pub kind: String,
    pub format: Format,
    /// The number of units: the grid points that are not solid, x fastest.
    pub units: usize,
    /// Two per axis, the lower one first.
    pub faces: usize,
    /// Wave and vibration: a step needs the values of the step before.
    pub leapfrog: bool,
    /// `neighbour[f * units + v]` and `k[f * units + v]` for face `f` of unit `v`.
    pub neighbour: Vec<i32>,
    pub k: Vec<f64>,
}

/// The values that one part sends another before every step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    pub from: usize,
    pub to: usize,
    /// Their places in the sending part, and the place of the first of them in the receiving one.
    pub sends: Vec<i32>,
    pub at: usize,
}

/// One part: its units, then the received values.
#[derive(Clone, Debug, PartialEq)]
pub struct StencilPart {
    /// The units of the problem it computes, in increasing order.
    pub own: Vec<usize>,
    pub received: usize,
    pub neighbour: Vec<i32>,
    pub k: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Divided {
    pub parts: Vec<StencilPart>,
    pub links: Vec<Link>,
}

fn refused(why: &str) -> SplitError {
    SplitError::mode_unsupported("gpu", format!("there is no kernel for this problem ({why})"))
}

/// The coefficient of a face between places with the coefficients `a` and `b`: their harmonic mean.
fn mean(a: Rational, b: Rational) -> Option<Rational> {
    if a.is_zero() || b.is_zero() {
        return Some(Rational::ZERO);
    }
    if a == b {
        return Some(a);
    }
    Rational::new(2, 1)?.checked_mul(a)?.checked_mul(b)?.checked_div(a.checked_add(b)?)
}

impl Stencil {
    /// The problem `kind` (`heat`, `wave`, `vibration`) on `inst`. An unstable problem is `E_UNSTABLE`.
    pub fn of(kind: &str, inst: &ProblemInstance, format: Format) -> SplitResult<Stencil> {
        if !["heat", "wave", "vibration"].contains(&kind) {
            return Err(refused(&format!("the solver \"{kind}\"; there is one for heat, wave and vibration")));
        }
        let check = check_stability(&builtin_template(kind).expect("one of the three"), inst, false)?;
        if check.max_substeps > 1 {
            return Err(refused("places take small steps of their own"));
        }
        let dims: Vec<usize> = inst.grid.iter().map(|&g| g as usize).collect();
        let points: usize = dims.iter().product();
        let solid = |p: usize| inst.solid.as_ref().is_some_and(|s| s[p]);
        // the units are the free points, in the order of the grid
        let mut unit_of = vec![NO_FACE; points];
        let free: Vec<usize> = (0..points).filter(|&p| !solid(p)).collect();
        if i32::try_from(points).is_err() {
            return Err(refused("more grid points than 2^31"));
        }
        free.iter().enumerate().for_each(|(v, &p)| unit_of[p] = v as i32);

        let wide = || SplitError::bad_input("problem", "a coefficient of the step does not fit an exact 128-bit fraction");
        let (dt, dx) = (inst.dt, inst.spacing);
        let given = |name: &str| inst.coefficients.get(name).ok_or_else(|| SplitError::bad_input(format!("[coefficients] {name}"), "this coefficient is required"));
        let uniform = |name: &str| {
            let c = given(name)?;
            if c.values.is_some() { Err(refused(&format!("{name} is given per place"))) } else { Ok(c.reference) }
        };
        let per_place = if kind == "heat" { given("alpha")?.values.as_ref() } else { None };
        // what multiplies a place's coefficient, or the whole of it where it is uniform; all exact, rounded once
        let scale = dt.checked_div(dx).and_then(|x| x.checked_div(dx));
        let whole = match (kind, per_place) {
            ("heat", Some(_)) => None,
            ("heat", None) => Some(scale.and_then(|x| x.checked_mul(uniform("alpha").ok()?)).ok_or_else(wide)?),
            ("wave", _) => {
                let x = uniform("c")?.checked_mul(dt).and_then(|x| x.checked_div(dx)).ok_or_else(wide)?;
                Some(x.checked_mul(x).ok_or_else(wide)?)
            }
            _ => {
                let (k, m) = (uniform("k")?, uniform("m")?);
                Some(k.checked_mul(dt).and_then(|x| x.checked_mul(dt)).and_then(|x| x.checked_div(m)).ok_or_else(wide)?)
            }
        };
        let of_face = |a: usize, b: usize| -> SplitResult<f64> {
            let exact = match (whole, per_place) {
                (Some(k), _) => k,
                (None, Some(alpha)) => mean(alpha[a], alpha[b]).and_then(|x| x.checked_mul(scale?)).ok_or_else(wide)?,
                (None, None) => unreachable!("heat without one value has values"),
            };
            Ok(format.round(exact.to_f64()))
        };

        let (n, faces) = (free.len(), 2 * dims.len());
        let (mut neighbour, mut k) = (vec![NO_FACE; n * faces], vec![0.0; n * faces]);
        let mut distance = 1;
        for (axis, &len) in dims.iter().enumerate() {
            for (v, &p) in free.iter().enumerate() {
                let c = p / distance % len;
                for up in [0, 1] {
                    let f = (2 * axis + up) * n + v;
                    let at_edge = if up == 1 { c + 1 == len } else { c == 0 };
                    let q = match (at_edge, inst.boundary) {
                        (false, _) => if up == 1 { p + distance } else { p - distance },
                        (true, Boundary::Periodic) => if up == 1 { p - c * distance } else { p + (len - 1) * distance },
                        (true, Boundary::Fixed) => {
                            (neighbour[f], k[f]) = (FIXED, of_face(p, p)?);
                            continue;
                        }
                        (true, _) => continue,
                    };
                    if solid(q) {
                        // a solid cell beside a unit is an edge of the grid to it
                        if inst.boundary == Boundary::Fixed {
                            (neighbour[f], k[f]) = (FIXED, of_face(p, p)?);
                        }
                        continue;
                    }
                    // (a periodic axis of one point: the unit is its own neighbour and gains nothing)
                    if q == p {
                        continue;
                    }
                    let kf = of_face(p, q)?;
                    // a place that conducts nothing closes the face
                    if per_place.is_none() || kf != 0.0 {
                        (neighbour[f], k[f]) = (unit_of[q], kf);
                    }
                }
            }
            distance *= len;
        }
        Ok(Stencil { kind: kind.to_string(), format, units: n, faces, leapfrog: kind != "heat", neighbour, k })
    }

    /// The format as `dyne_split::builtin_run` names it.
    pub fn arithmetic(&self) -> Arithmetic {
        match self.format {
            Format::F32 => Arithmetic::F32,
            Format::F64 => Arithmetic::F64,
        }
    }

    /// The tables of every part: unit `v` is in part `part_of_unit[v]`.
    pub fn divide(&self, part_of_unit: &[usize]) -> SplitResult<Divided> {
        let n = self.units;
        if part_of_unit.len() != n || n == 0 {
            return Err(SplitError::bad_input("part_of_unit", format!("the problem has {n} units and {} parts were given", part_of_unit.len())));
        }
        let count = part_of_unit.iter().max().map_or(0, |p| p + 1);
        let mut own: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut place = vec![0usize; n];
        for (v, &p) in part_of_unit.iter().enumerate() {
            place[v] = own[p].len();
            own[p].push(v);
        }
        if let Some(p) = own.iter().position(Vec::is_empty) {
            return Err(SplitError::bad_input("part_of_unit", format!("part {p} has no unit")));
        }
        let (mut parts, mut links) = (Vec::new(), Vec::new());
        for (to, own) in own.into_iter().enumerate() {
            // what it reads of other parts, by part and then by unit: each part's values lie together
            let mut reads: Vec<(usize, usize)> = Vec::new();
            for f in 0..self.faces {
                reads.extend(own.iter().filter_map(|&v| usize::try_from(self.neighbour[f * n + v]).ok()).filter(|&w| part_of_unit[w] != to).map(|w| (part_of_unit[w], w)));
            }
            reads.sort_unstable();
            reads.dedup();
            for run in reads.chunk_by(|a, b| a.0 == b.0) {
                let at = own.len() + reads.binary_search(&run[0]).expect("listed");
                links.push(Link { from: run[0].0, to, sends: run.iter().map(|&(_, w)| place[w] as i32).collect(), at });
            }
            let (mut neighbour, mut k) = (Vec::with_capacity(own.len() * self.faces), Vec::with_capacity(own.len() * self.faces));
            for f in 0..self.faces {
                for &v in &own {
                    k.push(self.k[f * n + v]);
                    neighbour.push(match usize::try_from(self.neighbour[f * n + v]) {
                        Err(_) => self.neighbour[f * n + v],
                        Ok(w) if part_of_unit[w] == to => place[w] as i32,
                        Ok(w) => (own.len() + reads.binary_search(&(part_of_unit[w], w)).expect("listed")) as i32,
                    });
                }
            }
            parts.push(StencilPart { received: reads.len(), own, neighbour, k });
        }
        Ok(Divided { parts, links })
    }
}
