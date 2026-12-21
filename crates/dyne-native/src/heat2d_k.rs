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
    fn total_heat_is_kept_up_to_rounding() {
        let p = HeatK::room([24, 16], 0.2, 12, 0.005);
        let t0 = total(&p.u0);
        let t = total(&p.run_single(1000));
        assert!(((t - t0) / t0).abs() < 1e-12, "{t0} -> {t}");
    }
}
