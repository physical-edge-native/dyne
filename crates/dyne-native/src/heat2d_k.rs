//! 2D heat with a conductivity on each face, split into regions, bit-exact (issue #486, step 2 of the design record
//! `docs/design/2026-12-22-coupling-time-scales-slow-exchange.md`).
//!
//! # Method
//!
//! Explicit heat in flux form on an `nx × ny` grid of cells (row-major, x fastest). The face between cells `i` and
//! `j` carries a coefficient `r_ij = k_ij Δt / h²`; a face of coefficient zero is an insulating wall, and the grid's
//! outer faces are insulating. One step:
//!
//! ```text
//! F_ij  = r_ij · (u_j − u_i)                                  one flux per face, from the cell on its low side
//! u_i' = u_i + (((F_west + F_east) + F_south) + F_north)       each F taken with the sign seen from cell i
//! ```
//!
//! where the flux of the face to the west of `i` is `−F` of the face to the east of its neighbour, and likewise for
//! south. IEEE subtraction is antisymmetric and multiplying by `r` keeps the sign, so `r·(u_i − u_j)` and
//! `−(r·(u_j − u_i))` are the same bits: the two cells of a face see exact negatives, and the total heat changes only
//! by rounding in the sums. The scheme is stable when every cell's coefficients add up to at most 1/2.
//!
//! # Split
//!
//! A region holds its cells and, each step, reads the previous step's values of the cells just outside it (its
//! one-cell border, faces only). Every cell performs the same operations in the same order wherever it lies, so a
//! split run equals the single run bit for bit. A face of coefficient exactly zero is never read across, so a region
//! whose cut lies on an insulating wall needs nothing from the other side (CT-H1 in the design record).

/// The problem: the grid, the face coefficients and the initial field.
#[derive(Clone, Debug, PartialEq)]
pub struct HeatK {
    /// Cells along x and y.
    pub n: [usize; 2],
    /// `rx[x + (nx − 1)·y]`: the face between cells `(x, y)` and `(x + 1, y)`.
    pub rx: Vec<f64>,
    /// `ry[x + nx·y]`: the face between cells `(x, y)` and `(x, y + 1)`.
    pub ry: Vec<f64>,
    /// The initial temperatures (row-major).
    pub u0: Vec<f64>,
}

/// A rectangle of cells: `x0..x1`, `y0..y1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// First column.
    pub x0: usize,
    /// One past the last column.
    pub x1: usize,
    /// First row.
    pub y0: usize,
    /// One past the last row.
    pub y1: usize,
}

/// The grid split into `parts[0] × parts[1]` rectangles, x fastest.
pub fn rects(n: [usize; 2], parts: [usize; 2]) -> Vec<Rect> {
    let xs = crate::decomp::split(n[0], parts[0]);
    let ys = crate::decomp::split(n[1], parts[1]);
    let mut out = Vec::new();
    for &(y, ly) in &ys {
        for &(x, lx) in &xs {
            out.push(Rect { x0: x, x1: x + lx, y0: y, y1: y + ly });
        }
    }
    out
}

impl HeatK {
    /// A room of `nx × ny` cells: coefficient `r` everywhere, a wall of coefficient `wall_r` along the face between
    /// columns `wall_x − 1` and `wall_x` (0 for an insulating wall), and a warm square in the left part.
    pub fn room(n: [usize; 2], r: f64, wall_x: usize, wall_r: f64) -> Self {
        let [nx, ny] = n;
        let mut rx = vec![r; (nx - 1) * ny];
        for y in 0..ny {
            rx[(wall_x - 1) + (nx - 1) * y] = wall_r;
        }
        let ry = vec![r; nx * (ny - 1)];
        let mut u0 = vec![0.0; nx * ny];
        for y in ny / 4..ny / 2 {
            for x in nx / 8..nx / 4 + 1 {
                u0[x + nx * y] = 1.0;
            }
        }
        HeatK { n, rx, ry, u0 }
    }

    /// The flux into cell `(x, y)` through its four faces, in the fixed order west, east, south, north, read from
    /// `u` (any field that holds the cell and the neighbours it reads).
    fn inflow(&self, u: &dyn Fn(usize, usize) -> f64, x: usize, y: usize) -> f64 {
        let [nx, ny] = self.n;
        let here = u(x, y);
        let west = if x > 0 {
            let r = self.rx[(x - 1) + (nx - 1) * y];
            if r == 0.0 { 0.0 } else { -(r * (here - u(x - 1, y))) }
        } else {
            0.0
        };
        let east = if x + 1 < nx {
            let r = self.rx[x + (nx - 1) * y];
            if r == 0.0 { 0.0 } else { r * (u(x + 1, y) - here) }
        } else {
            0.0
        };
        let south = if y > 0 {
            let r = self.ry[x + nx * (y - 1)];
            if r == 0.0 { 0.0 } else { -(r * (here - u(x, y - 1))) }
        } else {
            0.0
        };
        let north = if y + 1 < ny {
            let r = self.ry[x + nx * y];
            if r == 0.0 { 0.0 } else { r * (u(x, y + 1) - here) }
        } else {
            0.0
        };
        ((west + east) + south) + north
    }

    /// Run `steps` steps on one region holding the whole grid.
    pub fn run_single(&self, steps: usize) -> Vec<f64> {
        let nx = self.n[0];
        let mut u = self.u0.clone();
        for _ in 0..steps {
            let old = u.clone();
            let get = |x: usize, y: usize| old[x + nx * y];
            for y in 0..self.n[1] {
                for x in 0..nx {
                    u[x + nx * y] = old[x + nx * y] + self.inflow(&get, x, y);
                }
            }
        }
        u
    }

    /// Run `steps` steps split into `regions`: each region keeps only its own cells and, each step, receives the
    /// previous step's values of the outside cells its cells read (faces of nonzero coefficient only). Returns the
    /// whole field and the values received per step, summed over the regions.
    pub fn run_split(&self, regions: &[Rect], steps: usize) -> (Vec<f64>, u64) {
        let [nx, ny] = self.n;
        let owner = |x: usize, y: usize| regions.iter().position(|r| x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1);
        // the outside cells each region reads: across faces of nonzero coefficient
        let reads: Vec<Vec<(usize, usize)>> = regions
            .iter()
            .enumerate()
            .map(|(k, r)| {
                let mut v = Vec::new();
                for y in r.y0..r.y1 {
                    for x in r.x0..r.x1 {
                        let mut near = Vec::new();
                        if x > 0 && self.rx[(x - 1) + (nx - 1) * y] != 0.0 {
                            near.push((x - 1, y));
                        }
                        if x + 1 < nx && self.rx[x + (nx - 1) * y] != 0.0 {
                            near.push((x + 1, y));
                        }
                        if y > 0 && self.ry[x + nx * (y - 1)] != 0.0 {
                            near.push((x, y - 1));
                        }
                        if y + 1 < ny && self.ry[x + nx * y] != 0.0 {
                            near.push((x, y + 1));
                        }
                        for c in near {
                            if owner(c.0, c.1) != Some(k) && !v.contains(&c) {
                                v.push(c);
                            }
                        }
                    }
                }
                v
            })
            .collect();
        let per_step: u64 = reads.iter().map(|v| v.len() as u64).sum();
        // each region's own copy: its cells, and the outside cells it received (everything else stays NaN, so a
        // read of anything not received would poison the result)
        let mut own: Vec<Vec<f64>> = regions
            .iter()
            .map(|r| {
                let mut v = vec![f64::NAN; nx * ny];
                for y in r.y0..r.y1 {
                    for x in r.x0..r.x1 {
                        v[x + nx * y] = self.u0[x + nx * y];
                    }
                }
                v
            })
            .collect();
        for _ in 0..steps {
            // exchange: each region receives its outside cells from their owners
            for k in 0..regions.len() {
                for &(x, y) in &reads[k] {
                    let o = owner(x, y).expect("every cell has a region");
                    own[k][x + nx * y] = own[o][x + nx * y];
                }
            }
            for (k, r) in regions.iter().enumerate() {
                let old = own[k].clone();
                let get = |x: usize, y: usize| old[x + nx * y];
                for y in r.y0..r.y1 {
                    for x in r.x0..r.x1 {
                        own[k][x + nx * y] = old[x + nx * y] + self.inflow(&get, x, y);
                    }
                }
            }
        }
        let mut out = vec![0.0; nx * ny];
        for (k, r) in regions.iter().enumerate() {
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    out[x + nx * y] = own[k][x + nx * y];
                }
            }
        }
        (out, per_step)
    }
}

/// How values across slow faces are used between exchanges (design record
/// `docs/design/2026-12-22-coupling-time-scales-slow-exchange.md`, section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlowMode {
    /// Each side uses the neighbour's value from the face's last exchange with its own current value: the two sides
    /// of a face no longer see exact negatives, so the total heat can drift.
    Naive,
    /// Both sides use the face's flux computed from the same pair of values, the snapshot of the face's last
    /// exchange: `F = r · (u_high − u_low)`, added by the low cell and subtracted by the high cell. Exact negatives,
    /// so the delay does not change the total heat.
    Conservative,
}

/// How often slow faces are exchanged (design record, change of 2026-12-22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interval {
    /// Every slow face once every `k` steps. Refused when a slow face has `k · r > 1/2`.
    Uniform(usize),
    /// Each slow face once every `min(k, ⌊1 / (2 r)⌋)` steps, at least 1.
    PerFace(usize),
}

impl HeatK {
    /// Face index of the face between `(x, y)` and `(x + 1, y)` (x faces first).
    fn xface(&self, x: usize, y: usize) -> usize {
        x + (self.n[0] - 1) * y
    }

    /// Face index of the face between `(x, y)` and `(x, y + 1)`.
    fn yface(&self, x: usize, y: usize) -> usize {
        (self.n[0] - 1) * self.n[1] + x + self.n[0] * y
    }

    /// The coefficient and the low and high cells of face `f`.
    fn face_cells(&self, f: usize) -> (f64, (usize, usize), (usize, usize)) {
        let [nx, ny] = self.n;
        if f < (nx - 1) * ny {
            let (x, y) = (f % (nx - 1), f / (nx - 1));
            (self.rx[f], (x, y), (x + 1, y))
        } else {
            let g = f - (nx - 1) * ny;
            let (x, y) = (g % nx, g / nx);
            (self.ry[g], (x, y), (x, y + 1))
        }
    }

    /// The slow faces for `regions`: faces of coefficient `0 < r <= threshold` whose two cells lie in different
    /// regions.
    pub fn slow_faces(&self, regions: &[Rect], threshold: f64) -> Vec<bool> {
        self.slow_faces_owned(&owners(self.n, regions), threshold)
    }

    /// [`Self::slow_faces`] for any assignment of cells to regions: `owner[x + nx·y]` is the region of cell (x, y)
    /// (issue #486, for splits that are not rectangles).
    pub fn slow_faces_owned(&self, owner: &[usize], threshold: f64) -> Vec<bool> {
        let nx = self.n[0];
        let faces = (self.n[0] - 1) * self.n[1] + self.n[0] * (self.n[1] - 1);
        (0..faces)
            .map(|f| {
                let (r, a, b) = self.face_cells(f);
                r > 0.0 && r <= threshold && owner[a.0 + nx * a.1] != owner[b.0 + nx * b.1]
            })
            .collect()
    }

    /// Each slow face's exchange interval (0 for faces that are not slow), or the first slow face a uniform interval
    /// would make unstable, named.
    pub fn intervals(&self, slow: &[bool], interval: Interval) -> Result<Vec<usize>, String> {
        let mut out = vec![0usize; slow.len()];
        for (f, &is_slow) in slow.iter().enumerate() {
            if !is_slow {
                continue;
            }
            let (r, a, b) = self.face_cells(f);
            out[f] = match interval {
                Interval::Uniform(k) => {
                    if k as f64 * r > 0.5 {
                        return Err(format!(
                            "refused: the face between cells ({}, {}) and ({}, {}) has r = {r}, and k = {k} gives k*r = {} > 1/2",
                            a.0,
                            a.1,
                            b.0,
                            b.1,
                            k as f64 * r
                        ));
                    }
                    k.max(1)
                }
                Interval::PerFace(k) => k.min((0.5 / r).floor() as usize).max(1),
            };
        }
        Ok(out)
    }

    /// The flux into `(x, y)` with slow faces: `cur` gives current values; `held(f)` the face's last exchanged pair
    /// `(u_low, u_high)`.
    fn inflow_slow(
        &self,
        cur: &dyn Fn(usize, usize) -> f64,
        held: &dyn Fn(usize) -> (f64, f64),
        slow: &[bool],
        mode: SlowMode,
        x: usize,
        y: usize,
    ) -> f64 {
        let [nx, ny] = self.n;
        let here = cur(x, y);
        // the flux into (x, y) across face f to (a, b); `low` says whether (x, y) is the face's low cell
        let face = |r: f64, f: usize, a: usize, b: usize, low: bool| -> f64 {
            if r == 0.0 {
                return 0.0;
            }
            if !slow[f] {
                return if low { r * (cur(a, b) - here) } else { -(r * (here - cur(a, b))) };
            }
            let (lo, hi) = held(f);
            match (mode, low) {
                (SlowMode::Naive, true) => r * (hi - here),
                (SlowMode::Naive, false) => -(r * (here - lo)),
                (SlowMode::Conservative, true) => r * (hi - lo),
                (SlowMode::Conservative, false) => -(r * (hi - lo)),
            }
        };
        let west = if x > 0 { face(self.rx[(x - 1) + (nx - 1) * y], self.xface(x - 1, y), x - 1, y, false) } else { 0.0 };
        let east = if x + 1 < nx { face(self.rx[x + (nx - 1) * y], self.xface(x, y), x + 1, y, true) } else { 0.0 };
        let south = if y > 0 { face(self.ry[x + nx * (y - 1)], self.yface(x, y - 1), x, y - 1, false) } else { 0.0 };
        let north = if y + 1 < ny { face(self.ry[x + nx * y], self.yface(x, y), x, y + 1, true) } else { 0.0 };
        ((west + east) + south) + north
    }

    /// One machine with the slow faces of `regions` exchanged at their intervals (face f at steps 0, k_f, 2k_f, …):
    /// the reference the split run must equal bit for bit.
    pub fn run_slow_single(
        &self,
        regions: &[Rect],
        threshold: f64,
        interval: Interval,
        mode: SlowMode,
        steps: usize,
    ) -> Result<Vec<f64>, String> {
        self.run_slow_single_owned(&owners(self.n, regions), threshold, interval, mode, steps)
    }

    /// [`Self::run_slow_single`] for any assignment of cells to regions (`owner[x + nx·y]`).
    pub fn run_slow_single_owned(
        &self,
        owner: &[usize],
        threshold: f64,
        interval: Interval,
        mode: SlowMode,
        steps: usize,
    ) -> Result<Vec<f64>, String> {
        let nx = self.n[0];
        let slow = self.slow_faces_owned(owner, threshold);
        let ks = self.intervals(&slow, interval)?;
        let mut u = self.u0.clone();
        let mut held = vec![(0.0, 0.0); slow.len()];
        for n in 0..steps {
            for (f, (h, (&is_slow, &k))) in held.iter_mut().zip(slow.iter().zip(&ks)).enumerate() {
                if is_slow && n % k == 0 {
                    let (_, a, b) = self.face_cells(f);
                    *h = (u[a.0 + nx * a.1], u[b.0 + nx * b.1]);
                }
            }
            let old = u.clone();
            let cur = |x: usize, y: usize| old[x + nx * y];
            let h = |f: usize| held[f];
            for y in 0..self.n[1] {
                for x in 0..nx {
                    u[x + nx * y] = old[x + nx * y] + self.inflow_slow(&cur, &h, &slow, mode, x, y);
                }
            }
        }
        Ok(u)
    }

    /// Split into `regions`: slow faces exchanged at their intervals, the others every step. Each region keeps its
    /// own copy of every slow face's pair: its own side from its own values, the other side received. Returns the
    /// whole field and the values received, summed over the regions and averaged per step.
    pub fn run_slow_split(
        &self,
        regions: &[Rect],
        threshold: f64,
        interval: Interval,
        mode: SlowMode,
        steps: usize,
    ) -> Result<(Vec<f64>, f64), String> {
        let run = self.run_slow_split_owned(&owners(self.n, regions), regions.len(), threshold, interval, mode, steps)?;
        Ok((run.field, run.values_per_step))
    }

    /// [`Self::run_slow_split`] for any assignment of cells to `parts` regions (`owner[x + nx·y]`), with the values
    /// each region received from each other region over the run (issue #486).
    pub fn run_slow_split_owned(
        &self,
        owner: &[usize],
        parts: usize,
        threshold: f64,
        interval: Interval,
        mode: SlowMode,
        steps: usize,
    ) -> Result<SlowRun, String> {
        let [nx, ny] = self.n;
        let slow = self.slow_faces_owned(owner, threshold);
        let ks = self.intervals(&slow, interval)?;
        let own_of = |x: usize, y: usize| owner[x + nx * y];
        // per region: outside cells read every step, and the slow faces it touches
        let mut fast: Vec<Vec<(usize, usize)>> = vec![Vec::new(); parts];
        let mut faces: Vec<Vec<usize>> = vec![Vec::new(); parts];
        for (f, &is_slow) in slow.iter().enumerate() {
            let (r, a, b) = self.face_cells(f);
            if r == 0.0 {
                continue;
            }
            let (oa, ob) = (own_of(a.0, a.1), own_of(b.0, b.1));
            if oa == ob {
                continue;
            }
            if is_slow {
                faces[oa].push(f);
                faces[ob].push(f);
            } else {
                if !fast[oa].contains(&b) {
                    fast[oa].push(b);
                }
                if !fast[ob].contains(&a) {
                    fast[ob].push(a);
                }
            }
        }
        let mut own: Vec<Vec<f64>> = (0..parts)
            .map(|kr| {
                let mut v = vec![f64::NAN; nx * ny];
                for (c, &o) in owner.iter().enumerate() {
                    if o == kr {
                        v[c] = self.u0[c];
                    }
                }
                v
            })
            .collect();
        let mut held: Vec<Vec<(f64, f64)>> = (0..parts).map(|_| vec![(f64::NAN, f64::NAN); slow.len()]).collect();
        let mut traffic = vec![vec![0u64; parts]; parts];
        let mut received = 0u64;
        for n in 0..steps {
            for kr in 0..parts {
                for &(x, y) in &fast[kr] {
                    let o = own_of(x, y);
                    own[kr][x + nx * y] = own[o][x + nx * y];
                    traffic[o][kr] += 1;
                    received += 1;
                }
            }
            for kr in 0..parts {
                for &f in &faces[kr] {
                    if n % ks[f] != 0 {
                        continue;
                    }
                    let (_, a, b) = self.face_cells(f);
                    let (oa, ob) = (own_of(a.0, a.1), own_of(b.0, b.1));
                    // own side from own values, the other side received
                    held[kr][f] = (own[oa][a.0 + nx * a.1], own[ob][b.0 + nx * b.1]);
                    traffic[if oa == kr { ob } else { oa }][kr] += 1;
                    received += 1;
                }
            }
            for kr in 0..parts {
                let old = own[kr].clone();
                let hs = &held[kr];
                let cur = |x: usize, y: usize| old[x + nx * y];
                let h = |f: usize| hs[f];
                for y in 0..ny {
                    for x in 0..nx {
                        if owner[x + nx * y] == kr {
                            own[kr][x + nx * y] = old[x + nx * y] + self.inflow_slow(&cur, &h, &slow, mode, x, y);
                        }
                    }
                }
            }
        }
        let field = (0..nx * ny).map(|c| own[owner[c]][c]).collect();
        Ok(SlowRun { field, values_per_step: received as f64 / steps.max(1) as f64, traffic })
    }
}

/// A split run with slow faces ([`HeatK::run_slow_split_owned`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SlowRun {
    /// The whole field after the run.
    pub field: Vec<f64>,
    /// Values received, summed over the regions and averaged per step.
    pub values_per_step: f64,
    /// `traffic[from][to]`: values region `to` received from region `from` over the whole run.
    pub traffic: Vec<Vec<u64>>,
}

/// The region of each cell (`x + nx·y`) for `regions` that cover the grid.
pub fn owners(n: [usize; 2], regions: &[Rect]) -> Vec<usize> {
    let mut o = vec![usize::MAX; n[0] * n[1]];
    for (k, r) in regions.iter().enumerate() {
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                o[x + n[0] * y] = k;
            }
        }
    }
    assert!(o.iter().all(|&v| v != usize::MAX), "the regions cover the grid");
    o
}

/// One region's summary for the central device in #473's split set-up: its cells, its total heat summed in index
/// order (plain f64), its mean, and its exact total ([`crate::exact_sum::ExactSum`]).
#[derive(Clone, Debug, PartialEq)]
pub struct RegionSummary {
    /// Cells in the region.
    pub cells: usize,
    /// The region's total heat, summed in index order (rows, then columns).
    pub plain_total: f64,
    /// `plain_total / cells`.
    pub mean: f64,
    /// The region's total heat, exactly.
    pub exact: crate::exact_sum::ExactSum,
}

/// The summary of each region of `field` (row-major, `nx` columns), computed from the region's own cells only.
pub fn summaries(field: &[f64], nx: usize, regions: &[Rect]) -> Vec<RegionSummary> {
    regions
        .iter()
        .map(|r| {
            let mut plain = 0.0;
            let mut exact = crate::exact_sum::ExactSum::new();
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    plain += field[x + nx * y];
                    exact.add(field[x + nx * y]);
                }
            }
            let cells = (r.x1 - r.x0) * (r.y1 - r.y0);
            RegionSummary { cells, plain_total: plain, mean: plain / cells as f64, exact }
        })
        .collect()
}

/// The room's total from the regions' summaries, as the central device computes it: the plain totals folded in region
/// order, and the exact totals merged (the same bits for every partitioning).
pub fn room_total(s: &[RegionSummary]) -> (f64, f64) {
    let mut plain = 0.0;
    let mut exact = crate::exact_sum::ExactSum::new();
    for r in s {
        plain += r.plain_total;
        exact.merge(&r.exact);
    }
    (plain, exact.value())
}

/// The total heat, summed in cell order.
pub fn total(u: &[f64]) -> f64 {
    let mut s = 0.0;
    for v in u {
        s += *v;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn split_equals_single_bit_for_bit() {
        for wall_r in [0.0, 0.005, 0.2] {
            let p = HeatK::room([24, 16], 0.2, 12, wall_r);
            let single = p.run_single(200);
            for parts in [[2, 1], [1, 2], [3, 2], [4, 4], [24, 1]] {
                let (split, _) = p.run_split(&rects(p.n, parts), 200);
                assert_eq!(bits(&split), bits(&single), "wall {wall_r}, parts {parts:?}");
            }
        }
    }

    /// issue #486: a split that is not made of rectangles (cells dealt out in a checker of stripes) equals its
    /// same-schedule single run bit for bit, and the traffic matrix adds up to the values received.
    #[test]
    fn any_owner_map_equals_its_single_run() {
        let p = HeatK::room([16, 8], 0.2, 8, 0.01);
        let owner: Vec<usize> = (0..16 * 8).map(|c| ((c % 16) / 3 + 2 * ((c / 16) % 2)) % 5).collect();
        for (threshold, interval) in [(0.0, Interval::PerFace(1)), (0.2, Interval::PerFace(8))] {
            for mode in [SlowMode::Naive, SlowMode::Conservative] {
                let single = p.run_slow_single_owned(&owner, threshold, interval, mode, 40).unwrap();
                let run = p.run_slow_split_owned(&owner, 5, threshold, interval, mode, 40).unwrap();
                assert_eq!(bits(&run.field), bits(&single), "{threshold} {mode:?}");
                let total: u64 = run.traffic.iter().flatten().sum();
                assert_eq!(total as f64 / 40.0, run.values_per_step);
                assert!((0..5).all(|k| run.traffic[k][k] == 0));
            }
        }
    }

    #[test]
    fn an_insulating_wall_is_read_across_by_nobody() {
        // CT-H1 on the solver: cut on the insulating wall, nothing is received; cut on a coupled face, values are
        let p = HeatK::room([24, 16], 0.2, 12, 0.0);
        let (_, on_wall) = p.run_split(&rects(p.n, [2, 1]), 10);
        assert_eq!(on_wall, 0);
        let q = HeatK::room([24, 16], 0.2, 12, 0.005);
        let (_, thin) = q.run_split(&rects(q.n, [2, 1]), 10);
        assert_eq!(thin, 2 * 16);
        // and heat stays on its side of an insulating wall
        let u = p.run_single(500);
        assert!(u.iter().enumerate().filter(|(c, _)| c % 24 >= 12).all(|(_, v)| *v == 0.0));
    }

    #[test]
    fn slow_exchange_split_equals_single_with_the_same_schedule() {
        for (wall_r, threshold) in [(0.01, 0.01), (0.2, 0.2)] {
            let p = HeatK::room([24, 16], 0.2, 12, wall_r);
            let rs = rects(p.n, [2, 2]);
            for mode in [SlowMode::Naive, SlowMode::Conservative] {
                for iv in [Interval::Uniform(1), Interval::Uniform(2), Interval::PerFace(4), Interval::PerFace(8)] {
                    let single = p.run_slow_single(&rs, threshold, iv, mode, 300).unwrap();
                    let (split, _) = p.run_slow_split(&rs, threshold, iv, mode, 300).unwrap();
                    assert_eq!(bits(&split), bits(&single), "wall {wall_r}, {mode:?}, {iv:?}");
                }
            }
        }
        // with k = 1 the slow run is the every-step run
        let p = HeatK::room([24, 16], 0.2, 12, 0.01);
        let rs = rects(p.n, [2, 1]);
        let one = p.run_slow_single(&rs, 0.01, Interval::Uniform(1), SlowMode::Naive, 200).unwrap();
        assert_eq!(bits(&one), bits(&p.run_single(200)));
    }

    #[test]
    fn an_unstable_uniform_interval_is_refused_and_per_face_intervals_are_capped() {
        let p = HeatK::room([24, 16], 0.2, 12, 0.2);
        let rs = rects(p.n, [2, 1]);
        let e = p.run_slow_single(&rs, 0.2, Interval::Uniform(8), SlowMode::Conservative, 10).unwrap_err();
        assert!(e.contains("(11, 0) and (12, 0)") && e.contains("k*r = 1.6"), "{e}");
        let slow = p.slow_faces(&rs, 0.2);
        let ks = p.intervals(&slow, Interval::PerFace(8)).unwrap();
        // r = 0.2: floor(1 / 0.4) = 2
        assert!(ks.iter().zip(&slow).all(|(&k, &s)| if s { k == 2 } else { k == 0 }));
        let q = HeatK::room([24, 16], 0.2, 12, 0.01);
        let ks = q.intervals(&q.slow_faces(&rs, 0.01), Interval::PerFace(8)).unwrap();
        assert!(ks.iter().all(|&k| k == 0 || k == 8));
    }

    #[test]
    fn total_heat_is_kept_up_to_rounding() {
        let p = HeatK::room([24, 16], 0.2, 12, 0.005);
        let t0 = total(&p.u0);
        let t = total(&p.run_single(1000));
        assert!(((t - t0) / t0).abs() < 1e-12, "{t0} -> {t}");
    }
}
