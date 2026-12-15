//! Choosing a split (issue #332, step 2).
//!
//! Two kinds of partitioner:
//! - **structure-aware** ones that know the shape of the problem: [`best_rectangles`] picks how many blocks to
//!   cut a grid into along each axis, and [`weighted_runs`] cuts a chain, or the rows of a dense layer, into
//!   consecutive runs sized to each device's speed;
//! - a **general** one for any problem graph, [`greedy`]: it grows one region per device from a seed (greedy graph
//!   growing), then moves vertices on region borders while that lowers the cut (a single-vertex refinement in the
//!   spirit of Fiduccia–Mattheyses, without its tie-breaking buckets).
//!
//! Both are deterministic: the same problem and devices give the same split on every platform.
//!
//! None of them changes how a vertex is computed, so a split they choose keeps the bit-exact results of the solver
//! (docs/2026-12-12-bit-exact-conditions.md). METIS is the usual general partitioner; it is not linked here. It is a
//! point of comparison for goal 7 of pena-meta `decisions/2026-12-11-dyne-as-partitioning-library.md`.

use alloc::vec;
use alloc::vec::Vec;

use crate::{Devices, Problem, Split, Vertex};

/// Splits `n` items into `weights.len()` consecutive runs whose sizes are proportional to `weights` (largest
/// remainder; ties go to the earlier run). Returns `(first index, count)` for each run. Every weight must be > 0.
pub fn weighted_runs(n: usize, weights: &[f64]) -> Vec<(usize, usize)> {
    assert!(!weights.is_empty() && weights.iter().all(|&w| w > 0.0), "weights must be positive");
    let total: f64 = weights.iter().sum();
    let mut counts: Vec<usize> = Vec::with_capacity(weights.len());
    let mut rema: Vec<(f64, usize)> = Vec::with_capacity(weights.len());
    for (i, &w) in weights.iter().enumerate() {
        let exact = n as f64 * w / total;
        let floor = exact as usize;
        counts.push(floor);
        rema.push((exact - floor as f64, i));
    }
    let mut left = n - counts.iter().sum::<usize>();
    // largest remainder first; earlier run first on ties
    rema.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(core::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    for &(_, i) in &rema {
        if left == 0 {
            break;
        }
        counts[i] += 1;
        left -= 1;
    }
    let mut out = Vec::with_capacity(counts.len());
    let mut start = 0;
    for c in counts {
        out.push((start, c));
        start += c;
    }
    out
}

/// The numbers of blocks along each axis, with `devices` blocks in all, that give the smallest border traffic for
/// a grid of `points` with the 5-point (2D) or 7-point (3D) stencil, every block keeping at least `min_points`
/// points per axis. Ties go to the first factorisation found (axis 0 varying slowest). `None` if no factorisation
/// fits.
pub fn best_rectangles<const D: usize>(points: [usize; D], devices: usize, min_points: usize) -> Option<[usize; D]> {
    let mut best: Option<([usize; D], u64)> = None;
    let mut parts = [1usize; D];
    factorisations(devices, 0, &mut parts, &mut |p| {
        if (0..D).any(|a| points[a] / p[a] < min_points.max(1)) {
            return;
        }
        // border values crossing per step: each interior cut normal to axis a carries the other axes' points
        // both ways, and there are (p[a] - 1) such cuts
        let mut cut = 0u64;
        for a in 0..D {
            let face: usize = (0..D).filter(|&b| b != a).map(|b| points[b]).product();
            cut += 2 * (p[a] as u64 - 1) * face as u64;
        }
        if best.is_none_or(|(_, c)| cut < c) {
            best = Some((*p, cut));
        }
    });
    best.map(|(p, _)| p)
}

fn factorisations<const D: usize>(n: usize, axis: usize, parts: &mut [usize; D], f: &mut impl FnMut(&[usize; D])) {
    if axis == D - 1 {
        parts[axis] = n;
        f(parts);
        return;
    }
    for d in 1..=n {
        if n.is_multiple_of(d) {
            parts[axis] = d;
            factorisations(n / d, axis + 1, parts, f);
        }
    }
}

/// The shape of a grid split chosen by [`best_grid_split`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridShape<const D: usize> {
    /// `rectangles(points, parts)`: equal blocks, `parts[a]` along axis `a`, block `b` on device `b`.
    Rectangles([usize; D]),
    /// Strips across axis `axis`, one per device in order, sized to the devices' speeds by [`weighted_runs`].
    Strips(usize),
}

/// Strips across `axis` of a grid of `points`, sized to `speeds`; `None` if a strip gets fewer than `min_points`
/// points along `axis`.
fn grid_strips<const D: usize>(points: [usize; D], axis: usize, speeds: &[f64], min_points: usize) -> Option<Split> {
    let runs = weighted_runs(points[axis], speeds);
    if runs.iter().any(|&(_, c)| c < min_points.max(1)) {
        return None;
    }
    let mut which = Vec::with_capacity(points[axis]);
    for (d, &(_, c)) in runs.iter().enumerate() {
        which.extend(core::iter::repeat_n(d, c));
    }
    let n: usize = points.iter().product();
    let stride: usize = points[..axis].iter().product();
    let device = (0..n).map(|k| which[(k / stride) % points[axis]]).collect();
    Some(Split { device })
}

/// The grid split with the shortest step in the cost model ([`crate::evaluate`]) among Dyne's structured shapes
/// (issue #357): every factorisation of the devices into equal blocks per axis (`rectangles`, only when all devices
/// have the same speed), and strips across each axis sized to the devices' speeds. Every block keeps at least
/// `min_points` points per axis. Ties go to fewer bytes, then to the first candidate (rectangles by factorisation
/// order, then strips by axis). `None` if no candidate fits.
///
/// `problem` is the grid's problem graph (for example [`crate::build::grid`] of `points`). The choice optimises the
/// model with the given link figures: more neighbours cost one link latency each, fewer bytes cost less time on the
/// link, so the answer moves with them (docs/research/2026-12-14-partitioner-comparison.md).
pub fn best_grid_split<const D: usize>(
    problem: &Problem,
    points: [usize; D],
    devices: &Devices,
    min_points: usize,
) -> Option<(Split, GridShape<D>)> {
    let nd = devices.devices.len();
    let speeds: Vec<f64> = devices.devices.iter().map(|d| d.ops_per_s).collect();
    let mut cands: Vec<(Split, GridShape<D>)> = Vec::new();
    if nd >= 1 && speeds.iter().all(|&s| s == speeds[0]) {
        let mut parts = [1usize; D];
        factorisations(nd, 0, &mut parts, &mut |p| {
            if (0..D).all(|a| points[a] / p[a] >= min_points.max(1)) {
                cands.push((crate::build::rectangles(points, *p), GridShape::Rectangles(*p)));
            }
        });
    }
    for axis in 0..D {
        if let Some(s) = grid_strips(points, axis, &speeds, min_points) {
            cands.push((s, GridShape::Strips(axis)));
        }
    }
    let mut best: Option<(usize, f64, u64)> = None;
    for (i, (s, _)) in cands.iter().enumerate() {
        let r = crate::evaluate(problem, devices, s);
        let better = match best {
            None => true,
            Some((_, t, b)) => r.step_s < t || (r.step_s == t && r.bytes < b),
        };
        if better {
            best = Some((i, r.step_s, r.bytes));
        }
    }
    best.map(|(i, _, _)| cands.swap_remove(i))
}

/// Undirected neighbours of every vertex (inputs and the vertices it is an input of), sorted, without repeats.
fn neighbours(problem: &Problem) -> Vec<Vec<usize>> {
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); problem.len()];
    for (to, ins) in problem.inputs.iter().enumerate() {
        for &from in ins {
            nb[to].push(from);
            nb[from].push(to);
        }
    }
    for v in nb.iter_mut() {
        v.sort_unstable();
        v.dedup();
    }
    nb
}

/// Whether vertex `v` may run on device `d`: its own raw data, and every raw value it reads, must stay in the
/// owner's domain (the same rule as [`crate::check`]).
fn allowed(problem: &Problem, v: usize, devices: &Devices, d: usize) -> bool {
    let domain = devices.devices[d].domain;
    let ok = |x: &Vertex| x.raw_owner.is_none_or(|o| o == domain);
    ok(&problem.vertices[v]) && problem.inputs[v].iter().all(|&u| ok(&problem.vertices[u]))
}

/// Options for [`greedy`].
#[derive(Clone, Copy, Debug)]
pub struct GreedyOptions {
    /// A device's compute may exceed its share (total operations × its speed / all speeds) by this fraction during
    /// refinement.
    pub imbalance: f64,
    /// Refinement passes over all vertices (it stops earlier when a pass moves nothing).
    pub passes: usize,
}

impl Default for GreedyOptions {
    fn default() -> Self {
        GreedyOptions { imbalance: 0.05, passes: 8 }
    }
}

/// A split of any problem graph over the devices: regions grown one per device, then refined.
///
/// Growing: device `d` takes its share of the operations (proportional to its speed). It starts from the
/// lowest-numbered free vertex it may hold and repeatedly takes the free vertex with the most neighbours already
/// in its region (lowest number on ties), within its memory. The last device takes what is left. A vertex that
/// holds or reads raw data is only taken by a device of the owner's domain.
///
/// Refining: in vertex order, a vertex on a region border moves to a neighbouring region if that lowers the number
/// of neighbours in other regions (weighted by the neighbours' value sizes), the receiving device stays within
/// `1 + imbalance` of its share and within its memory, and the vertex may live there.
///
/// The result may still break constraints (for example a deadline); check it with [`crate::check`].
pub fn greedy(problem: &Problem, devices: &Devices, opt: GreedyOptions) -> Split {
    let n = problem.len();
    let nd = devices.devices.len();
    assert!(nd > 0, "no devices");
    let nb = neighbours(problem);
    let total_ops: f64 = problem.vertices.iter().map(|v| v.ops).sum();
    let total_speed: f64 = devices.devices.iter().map(|d| d.ops_per_s).sum();
    let share: Vec<f64> = devices.devices.iter().map(|d| total_ops * d.ops_per_s / total_speed).collect();

    const FREE: usize = usize::MAX;
    let mut dev = vec![FREE; n];
    let mut ops = vec![0.0f64; nd];
    let mut mem = vec![0u64; nd];
    // count[v]: neighbours of v already in the region being grown
    let mut count = vec![0usize; n];
    for d in 0..nd {
        let last = d == nd - 1;
        count.iter_mut().for_each(|c| *c = 0);
        loop {
            if !last && ops[d] >= share[d] {
                break;
            }
            // the free vertex with the most neighbours in the region; else the lowest free one (a new seed)
            let mut pick: Option<usize> = None;
            for v in 0..n {
                if dev[v] != FREE || !allowed(problem, v, devices, d) {
                    continue;
                }
                if mem[d] + problem.vertices[v].memory > devices.devices[d].memory {
                    continue;
                }
                match pick {
                    None => pick = Some(v),
                    Some(p) if count[v] > count[p] => pick = Some(v),
                    _ => {}
                }
            }
            let Some(v) = pick else { break };
            dev[v] = d;
            ops[d] += problem.vertices[v].ops;
            mem[d] += problem.vertices[v].memory;
            for &u in &nb[v] {
                count[u] += 1;
            }
        }
    }
    // anything left (memory or ownership stopped every device): the first device allowed to hold it, else 0
    for v in 0..n {
        if dev[v] == FREE {
            let d = (0..nd).find(|&d| allowed(problem, v, devices, d)).unwrap_or(0);
            dev[v] = d;
            ops[d] += problem.vertices[v].ops;
            mem[d] += problem.vertices[v].memory;
        }
    }

    // refinement
    let weight = |u: usize| problem.vertices[u].out_bytes.max(1);
    for _ in 0..opt.passes {
        let mut moved = false;
        for v in 0..n {
            let from = dev[v];
            // weight of v's neighbours per device
            let mut best: Option<(usize, i64)> = None;
            let own: i64 = nb[v].iter().filter(|&&u| dev[u] == from).map(|&u| weight(u) as i64).sum();
            let mut seen: Vec<usize> = Vec::new();
            for &u in &nb[v] {
                let to = dev[u];
                if to == from || seen.contains(&to) {
                    continue;
                }
                seen.push(to);
                let there: i64 = nb[v].iter().filter(|&&w| dev[w] == to).map(|&w| weight(w) as i64).sum();
                let gain = there - own;
                let vx = &problem.vertices[v];
                let fits = ops[to] + vx.ops <= share[to] * (1.0 + opt.imbalance)
                    && mem[to] + vx.memory <= devices.devices[to].memory
                    && allowed(problem, v, devices, to);
                if gain > 0 && fits && best.is_none_or(|(_, g)| gain > g) {
                    best = Some((to, gain));
                }
            }
            if let Some((to, _)) = best {
                let vx = &problem.vertices[v];
                ops[from] -= vx.ops;
                mem[from] -= vx.memory;
                ops[to] += vx.ops;
                mem[to] += vx.memory;
                dev[v] = to;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    Split { device: dev }
}
