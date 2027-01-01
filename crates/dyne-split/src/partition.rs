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

/// Equal blocks of a grid of `points`, `parts[a]` along axis `a`: point `k` (axis 0 fastest) is on the block whose
/// number is its block coordinates read the same way. `n` points in `p` runs give every run `n / p` points and the
/// first `n % p` runs one more. This module keeps its own copy so that a partitioner depends on no solver's graph
/// builder; the builders' own equal blocks are the same split.
fn equal_blocks<const D: usize>(points: [usize; D], parts: [usize; D]) -> Split {
    let run_of = |n: usize, p: usize, c: usize| -> usize {
        let (base, extra) = (n / p, n % p);
        let long = extra * (base + 1);
        if c < long {
            c / (base + 1)
        } else {
            extra + (c - long) / base.max(1)
        }
    };
    let n: usize = points.iter().product();
    let device = (0..n)
        .map(|mut k| {
            let (mut block, mut stride) = (0, 1);
            for a in 0..D {
                let c = k % points[a];
                k /= points[a];
                block += run_of(points[a], parts[a], c) * stride;
                stride *= parts[a];
            }
            block
        })
        .collect();
    Split { device }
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
                cands.push((equal_blocks(points, *p), GridShape::Rectangles(*p)));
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
    /// The most devices one device may exchange with (issue #449; `node-esp32` allows 4). `None`: no limit.
    pub max_neighbours: Option<usize>,
}

impl Default for GreedyOptions {
    fn default() -> Self {
        GreedyOptions { imbalance: 0.05, passes: 8, max_neighbours: None }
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
/// With a neighbour limit (`max_neighbours`, issue #449) the regions are grown instead along a breadth-first order,
/// one consecutive run per device, and refined as [`multilevel`] refines: no move raises the devices' neighbours
/// over the limit, and moves that lower the excess are taken. Without a limit nothing changes.
///
/// The result may still break constraints (for example a deadline); check it with [`crate::check`].
pub fn greedy(problem: &Problem, devices: &Devices, opt: GreedyOptions) -> Split {
    if let Some(limit) = opt.max_neighbours {
        let level = finest_level(problem);
        let share = shares(&level, devices);
        let fits_domain = |dom: Option<u32>, d: usize| dom.is_none_or(|o| o == devices.devices[d].domain);
        let mut dev = grow_in_order(&level, devices, &share, &fits_domain);
        let ml = MultilevelOptions { imbalance: opt.imbalance, passes: opt.passes, coarse_per_device: 0, max_neighbours: Some(limit) };
        refine(&level, devices, &share, &fits_domain, &mut dev, ml);
        return Split { device: dev };
    }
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

/// Options for [`multilevel`].
#[derive(Clone, Copy, Debug)]
pub struct MultilevelOptions {
    /// A device's compute may exceed its share by this fraction during refinement (as in [`GreedyOptions`]).
    pub imbalance: f64,
    /// Refinement passes at each level (it stops earlier when a pass moves nothing).
    pub passes: usize,
    /// Coarsening stops when the graph has at most this many vertices per device.
    pub coarse_per_device: usize,
    /// The most devices one device may exchange with (issue #445; `node-esp32` allows 4, `board::MAX_LINKS`).
    /// `None`: no limit.
    pub max_neighbours: Option<usize>,
}

impl Default for MultilevelOptions {
    fn default() -> Self {
        MultilevelOptions { imbalance: 0.05, passes: 8, coarse_per_device: 16, max_neighbours: None }
    }
}

/// One level of the coarsening: vertex weights (operations, memory), the raw-data domain a vertex must stay in
/// (`None`: any), and weighted undirected edges (sorted by neighbour).
struct Level {
    ops: Vec<f64>,
    mem: Vec<u64>,
    domain: Vec<Option<u32>>,
    adj: Vec<Vec<(usize, u64)>>,
}

/// A split of any problem graph in the way of the usual general graph partitioners (METIS, KaHIP, Scotch): the
/// graph is coarsened by heavy-edge matching, the coarsest graph is split by growing one region per device, and the
/// split is projected back level by level, with boundary refinement at each level. Issue #443.
///
/// - **Edges** join a vertex and each of its inputs; the weight of an edge is the bytes both ends send
///   (`out_bytes`, at least 1 each), so a cut edge costs about what crossing it sends.
/// - **Coarsening**: in vertex order, an unmatched vertex is merged with the unmatched neighbour of the heaviest edge
///   (the lowest number on ties), if both may live in the same domain. It stops at
///   `coarse_per_device × devices` vertices, or when a level shrinks by less than a tenth.
/// - **Initial split**: device `d` grows a region by its share of the operations (proportional to its speed), from
///   the lowest free vertex, taking the free vertex most strongly connected to the region (as [`greedy`] does,
///   weighted), within its memory and domain. The last device takes what is left.
/// - **Refinement**, at every level from the coarsest to the problem itself: in vertex order, a vertex moves to the
///   neighbouring device it is most strongly connected to if that lowers the cut weight, the receiving device stays
///   within `1 + imbalance` of its share and within its memory, and the vertex may live there. A device over
///   `1 + imbalance` of its share also gives vertices to a neighbouring device below its share, gain or not.
/// - **Neighbour limit** (`max_neighbours`, issue #445): the coarsest graph is split instead into consecutive runs
///   of a breadth-first order, so each region borders about two others; no move may raise the excess (the devices' neighbours over
///   the limit, summed over devices); while the split is over the limit, moves that lower the excess are taken even
///   without a gain. A split still over the limit at the end (when no such move exists) is refused by
///   `board::board_configs` with a readable [`crate::board::BoardError`].
///
/// Deterministic. The raw-data rule is that of [`crate::check`]: a vertex that holds or reads raw data stays on a
/// device of the owner's domain. The result may still break constraints (a deadline, for example); check it with
/// [`crate::check`].
pub fn multilevel(problem: &Problem, devices: &Devices, opt: MultilevelOptions) -> Split {
    let nd = devices.devices.len();
    assert!(nd > 0, "no devices");
    let mut levels = vec![finest_level(problem)];
    // maps[k][v]: the vertex of level k + 1 that vertex v of level k became
    let mut maps: Vec<Vec<usize>> = Vec::new();
    let target = (opt.coarse_per_device * nd).max(nd);
    loop {
        let fine = levels.last().expect("a level");
        let m = fine.ops.len();
        if m <= target {
            break;
        }
        let (map, coarse) = coarsen(fine);
        if coarse.ops.len() * 10 > m * 9 {
            break;
        }
        maps.push(map);
        levels.push(coarse);
    }

    let share = shares(&levels[0], devices);
    let fits_domain = |dom: Option<u32>, d: usize| dom.is_none_or(|o| o == devices.devices[d].domain);
    // initial split of the coarsest level
    let coarsest = levels.last().expect("a level");
    let mut dev = match opt.max_neighbours {
        // with a neighbour limit: consecutive runs of a breadth-first order (each region touches about the one
        // before and the one after), which refinement then keeps within the limit
        Some(_) => grow_in_order(coarsest, devices, &share, &fits_domain),
        None => grow(coarsest, devices, &share, &fits_domain),
    };
    refine(coarsest, devices, &share, &fits_domain, &mut dev, opt);
    // project back and refine at every level
    for k in (0..maps.len()).rev() {
        dev = maps[k].iter().map(|&c| dev[c]).collect();
        refine(&levels[k], devices, &share, &fits_domain, &mut dev, opt);
    }
    Split { device: dev }
}

/// Each device's share of the operations (proportional to its speed).
fn shares(level: &Level, devices: &Devices) -> Vec<f64> {
    let total_speed: f64 = devices.devices.iter().map(|d| d.ops_per_s).sum();
    let total_ops: f64 = level.ops.iter().sum();
    devices.devices.iter().map(|d| total_ops * d.ops_per_s / total_speed).collect()
}

/// The finest level: the problem itself, with an edge between a vertex and each of its inputs weighted by the bytes
/// both ends send, and the raw-data domain each vertex must stay in.
fn finest_level(problem: &Problem) -> Level {
    let n = problem.len();
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    let w = |u: usize| problem.vertices[u].out_bytes.max(1);
    for (to, ins) in problem.inputs.iter().enumerate() {
        for &from in ins {
            let e = w(from) + w(to);
            adj[to].push((from, e));
            adj[from].push((to, e));
        }
    }
    for a in adj.iter_mut() {
        merge_edges(a);
    }
    let domain: Vec<Option<u32>> = (0..n)
        .map(|v| {
            let own = problem.vertices[v].raw_owner;
            own.or_else(|| problem.inputs[v].iter().find_map(|&u| problem.vertices[u].raw_owner))
        })
        .collect();
    Level {
        ops: problem.vertices.iter().map(|v| v.ops).collect(),
        mem: problem.vertices.iter().map(|v| v.memory).collect(),
        domain,
        adj,
    }
}

/// Sums the weights of repeated neighbours and sorts by neighbour.
fn merge_edges(a: &mut Vec<(usize, u64)>) {
    a.sort_unstable();
    let mut out: Vec<(usize, u64)> = Vec::with_capacity(a.len());
    for &(u, e) in a.iter() {
        match out.last_mut() {
            Some(last) if last.0 == u => last.1 += e,
            _ => out.push((u, e)),
        }
    }
    *a = out;
}

/// One coarsening step by heavy-edge matching.
fn coarsen(fine: &Level) -> (Vec<usize>, Level) {
    let m = fine.ops.len();
    const NONE: usize = usize::MAX;
    let mut mate = vec![NONE; m];
    for v in 0..m {
        if mate[v] != NONE {
            continue;
        }
        let mut best: Option<(usize, u64)> = None;
        for &(u, e) in &fine.adj[v] {
            let same_domain = match (fine.domain[v], fine.domain[u]) {
                (Some(a), Some(b)) => a == b,
                _ => true,
            };
            if u != v && mate[u] == NONE && same_domain && best.is_none_or(|(_, b)| e > b) {
                best = Some((u, e));
            }
        }
        match best {
            Some((u, _)) => {
                mate[v] = u;
                mate[u] = v;
            }
            None => mate[v] = v,
        }
    }
    let mut map = vec![NONE; m];
    let mut next = 0usize;
    for v in 0..m {
        if map[v] == NONE {
            map[v] = next;
            map[mate[v]] = next;
            next += 1;
        }
    }
    let mut coarse = Level { ops: vec![0.0; next], mem: vec![0; next], domain: vec![None; next], adj: vec![Vec::new(); next] };
    for v in 0..m {
        let c = map[v];
        coarse.ops[c] += fine.ops[v];
        coarse.mem[c] += fine.mem[v];
        coarse.domain[c] = coarse.domain[c].or(fine.domain[v]);
        for &(u, e) in &fine.adj[v] {
            if map[u] != c {
                coarse.adj[c].push((map[u], e));
            }
        }
    }
    for a in coarse.adj.iter_mut() {
        merge_edges(a);
    }
    (map, coarse)
}

/// Region growing on a level: device `d` takes its share of the operations, the last device what is left.
fn grow(level: &Level, devices: &Devices, share: &[f64], fits_domain: &dyn Fn(Option<u32>, usize) -> bool) -> Vec<usize> {
    let m = level.ops.len();
    let nd = devices.devices.len();
    const FREE: usize = usize::MAX;
    let mut dev = vec![FREE; m];
    let mut ops = vec![0.0f64; nd];
    let mut mem = vec![0u64; nd];
    let mut conn = vec![0u64; m];
    for d in 0..nd {
        let last = d == nd - 1;
        conn.iter_mut().for_each(|c| *c = 0);
        loop {
            if !last && ops[d] >= share[d] {
                break;
            }
            let mut pick: Option<usize> = None;
            for v in 0..m {
                if dev[v] != FREE || !fits_domain(level.domain[v], d) || mem[d] + level.mem[v] > devices.devices[d].memory {
                    continue;
                }
                match pick {
                    None => pick = Some(v),
                    Some(p) if conn[v] > conn[p] => pick = Some(v),
                    _ => {}
                }
            }
            let Some(v) = pick else { break };
            // a coarse vertex can be large: stop before it would overshoot the share by more than half of it
            if !last && ops[d] > 0.0 && ops[d] + level.ops[v] / 2.0 > share[d] {
                break;
            }
            dev[v] = d;
            ops[d] += level.ops[v];
            mem[d] += level.mem[v];
            for &(u, e) in &level.adj[v] {
                conn[u] += e;
            }
        }
    }
    for v in 0..m {
        if dev[v] == FREE {
            dev[v] = (0..nd).find(|&d| fits_domain(level.domain[v], d)).unwrap_or(0);
        }
    }
    dev
}

/// Region growing along a breadth-first order of the level (from vertex 0; every unreached vertex starts a new
/// search): device `d` takes the next consecutive run of that order up to its share, so a region borders mostly
/// the region before and the one after it. Issue #445.
fn grow_in_order(level: &Level, devices: &Devices, share: &[f64], fits_domain: &dyn Fn(Option<u32>, usize) -> bool) -> Vec<usize> {
    let m = level.ops.len();
    let nd = devices.devices.len();
    let mut order = Vec::with_capacity(m);
    let mut seen = vec![false; m];
    for start in 0..m {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut head = order.len();
        order.push(start);
        while head < order.len() {
            let v = order[head];
            head += 1;
            for &(u, _) in &level.adj[v] {
                if !seen[u] {
                    seen[u] = true;
                    order.push(u);
                }
            }
        }
    }
    let mut dev = vec![0usize; m];
    let mut ops = vec![0.0f64; nd];
    let mut mem = vec![0u64; nd];
    let mut d = 0usize;
    for &v in &order {
        // move on when this vertex would overshoot the share by more than half of it
        while d + 1 < nd && ops[d] > 0.0 && ops[d] + level.ops[v] / 2.0 > share[d] {
            d += 1;
        }
        let fits = |x: usize| fits_domain(level.domain[v], x) && mem[x] + level.mem[v] <= devices.devices[x].memory;
        let to = if fits(d) { d } else { (0..nd).find(|&x| fits(x)).unwrap_or(d) };
        dev[v] = to;
        ops[to] += level.ops[v];
        mem[to] += level.mem[v];
    }
    dev
}

/// Boundary refinement on a level: moves that lower the cut weight within the balance, memory and domain.
fn refine(
    level: &Level,
    devices: &Devices,
    share: &[f64],
    fits_domain: &dyn Fn(Option<u32>, usize) -> bool,
    dev: &mut [usize],
    opt: MultilevelOptions,
) {
    let m = level.ops.len();
    let nd = devices.devices.len();
    let mut ops = vec![0.0f64; nd];
    let mut mem = vec![0u64; nd];
    for v in 0..m {
        ops[dev[v]] += level.ops[v];
        mem[dev[v]] += level.mem[v];
    }
    let mut to_dev = vec![0u64; nd];
    // pairs[a][b]: edges between devices a and b (a != b), for the neighbour limit
    let mut pairs = vec![vec![0u64; nd]; nd];
    if opt.max_neighbours.is_some() {
        for v in 0..m {
            for &(u, _) in &level.adj[v] {
                if dev[u] != dev[v] {
                    pairs[dev[v]][dev[u]] += 1;
                }
            }
        }
    }
    for _ in 0..opt.passes {
        let mut moved = false;
        for v in 0..m {
            let from = dev[v];
            for &(u, e) in &level.adj[v] {
                to_dev[dev[u]] += e;
            }
            let own = to_dev[from];
            // an overloaded device gives vertices away even without a gain, to a device below its share
            let over = ops[from] > share[from] * (1.0 + opt.imbalance);
            let excess_now = opt.max_neighbours.map_or(0, |k| excess(&pairs, k));
            let mut best: Option<(usize, u64)> = None;
            let mut best_excess = excess_now;
            for &(u, _) in &level.adj[v] {
                let to = dev[u];
                let there = to_dev[to];
                if to == from {
                    continue;
                }
                // the neighbour limit: never raise the excess; while over it, a lower excess is worth a move
                let ex = match opt.max_neighbours {
                    Some(k) => {
                        shift(&mut pairs, &level.adj[v], dev, v, from, to);
                        let e = excess(&pairs, k);
                        shift(&mut pairs, &level.adj[v], dev, v, to, from);
                        e
                    }
                    None => 0,
                };
                let fixes = ex < best_excess;
                if ex > excess_now || (!fixes && ((!over && there <= own) || best.is_some_and(|(_, b)| there <= b))) {
                    continue;
                }
                // an overloaded device only gives to a device below its share, unless the move lowers the excess
                let room = if over && !fixes { share[to] } else { share[to] * (1.0 + opt.imbalance) };
                let fits = ops[to] + level.ops[v] <= room
                    && mem[to] + level.mem[v] <= devices.devices[to].memory
                    && fits_domain(level.domain[v], to);
                if fits {
                    best = Some((to, there));
                    best_excess = ex;
                }
            }
            for &(u, _) in &level.adj[v] {
                to_dev[dev[u]] = 0;
            }
            if let Some((to, _)) = best {
                if opt.max_neighbours.is_some() {
                    shift(&mut pairs, &level.adj[v], dev, v, from, to);
                }
                ops[from] -= level.ops[v];
                mem[from] -= level.mem[v];
                ops[to] += level.ops[v];
                mem[to] += level.mem[v];
                dev[v] = to;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
}

/// The devices' neighbours over `limit`, summed over the devices.
fn excess(pairs: &[Vec<u64>], limit: usize) -> usize {
    pairs.iter().map(|row| row.iter().filter(|&&c| c > 0).count().saturating_sub(limit)).sum()
}

/// Updates `pairs` as if vertex `v` (whose neighbours are `adj`, on devices `dev`) moved from device `a` to `b`.
fn shift(pairs: &mut [Vec<u64>], adj: &[(usize, u64)], dev: &[usize], v: usize, a: usize, b: usize) {
    for &(u, _) in adj {
        let du = if u == v { b } else { dev[u] };
        if du != a {
            pairs[a][du] -= 1;
            pairs[du][a] -= 1;
        }
        if du != b {
            pairs[b][du] += 1;
            pairs[du][b] += 1;
        }
    }
}
