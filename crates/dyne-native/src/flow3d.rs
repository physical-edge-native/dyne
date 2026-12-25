//! A room's 3D airflow: a lattice Boltzmann solver (D3Q19, BGK) split into regions, bit-exact
//! however it is split (issue #487, G1; design record `docs/design/2026-12-18-g1-room-airflow.md`).
//!
//! # Method
//!
//! Each cell holds 19 populations `f_i` (f64), one per lattice velocity `c_i` of the D3Q19 lattice:
//! the rest velocity, the 6 face directions and the 12 edge directions (no corner directions). One
//! step is a collision on every cell followed by streaming:
//!
//! - **collision** (BGK, one relaxation time `tau`): `f*_i = f_i − ω (f_i − feq_i)`, `ω = 1 / tau`;
//! - **streaming** (pull): `f_i(x, n+1) = f*_i(x − c_i)`; when `x − c_i` is a wall or outside the
//!   domain, half-way bounce-back gives `f_i(x, n+1) = f*_{opp(i)}(x)`.
//!
//! Cell kinds ([`Cell`]): fluid; solid (walls and obstacles; their populations stay zero); inlet
//! (populations held at the equilibrium of density 1 and the inlet velocity: no collision); outlet
//! (populations set to the equilibrium of density 1 and the cell's own velocity of the previous step).
//! Outside the domain counts as solid, so the room is closed except for its inlet and outlet.
//!
//! The flow is laminar, with a viscosity raised for the stability of BGK (`tau` well above 0.5).
//! It shows the solver's scale and its splitting, **not** a validated prediction of indoor air.
//!
//! # Fixed operation order (the contract for bit-exact results)
//!
//! For one cell, with `f` its 19 populations in the index order of [`C`]:
//!
//! ```text
//! rho = ((f0 + f1) + f2) + … + f18                 (left to right, index order)
//! jx  = ((f0·cx0 + f1·cx1) + f2·cx2) + … ; likewise jy, jz   (cx_i is 0.0, 1.0 or −1.0: exact)
//! ux = jx / rho ; uy = jy / rho ; uz = jz / rho
//! usq = (ux·ux + uy·uy) + uz·uz
//! cu  = (cx_i·ux + cy_i·uy) + cz_i·uz
//! feq_i = (w_i · rho) · (((1.0 + 3.0·cu) + (4.5·cu)·cu) − 1.5·usq)
//! f*_i  = f_i − omega · (f_i − feq_i)
//! ```
//!
//! Rust does not fuse multiplications and additions unless asked to, so every cell performs exactly
//! these operations wherever it lies. A region's step reads only its own cells and a shell of one
//! cell from its neighbours (the previous step's populations, collided again by the region itself),
//! so a split run gives the same bits as the single run, and the order in which regions are
//! computed within a step does not matter.

use crate::decomp::split;

/// Number of lattice velocities.
pub const Q: usize = 19;

/// The D3Q19 lattice velocities, in index order. `opp(i)` is `i` with its partner: 0 is the rest
/// velocity, then pairs `(2k−1, 2k)` that point in opposite directions.
pub const C: [[i32; 3]; Q] = [
    [0, 0, 0],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
    [1, 1, 0],
    [-1, -1, 0],
    [1, -1, 0],
    [-1, 1, 0],
    [1, 0, 1],
    [-1, 0, -1],
    [1, 0, -1],
    [-1, 0, 1],
    [0, 1, 1],
    [0, -1, -1],
    [0, 1, -1],
    [0, -1, 1],
];

/// The lattice weights `w_i`: 1/3 at rest, 1/18 along faces, 1/36 along edges.
pub fn weights() -> [f64; Q] {
    let mut w = [1.0 / 36.0; Q];
    w[0] = 1.0 / 3.0;
    for wi in w.iter_mut().take(7).skip(1) {
        *wi = 1.0 / 18.0;
    }
    w
}

/// The index of the opposite velocity.
pub const fn opp(i: usize) -> usize {
    if i == 0 {
        0
    } else if i % 2 == 1 {
        i + 1
    } else {
        i - 1
    }
}

/// What a cell is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cell {
    /// Air, computed by collision and streaming.
    Fluid = 0,
    /// A wall or an obstacle: populations stay zero, neighbours bounce back from it.
    Solid = 1,
    /// The inlet (a vent): held at the equilibrium of density 1 and [`Flow3dProblem::inlet_velocity`].
    Inlet = 2,
    /// An opening: the equilibrium of density 1 and the cell's own previous velocity.
    Outlet = 3,
}

/// A flow problem: the grid, the cell kinds, the relaxation time and the inlet velocity.
#[derive(Debug, Clone)]
pub struct Flow3dProblem {
    /// Cells along x, y, z.
    pub n: [usize; 3],
    /// Cell kinds, x fastest then y then z (`index = x + n0·(y + n1·z)`).
    pub cells: Vec<Cell>,
    /// The BGK relaxation time (lattice units). Stable for laminar flow well above 0.5.
    pub tau: f64,
    /// The inlet velocity (lattice units; keep its magnitude at or below about 0.05).
    pub inlet_velocity: [f64; 3],
    /// Axes that wrap around (periodic). A region must then span the whole axis: the split never
    /// cuts a periodic axis. All `false` for the room.
    pub periodic: [bool; 3],
    /// A body force per unit volume on the air (lattice units), applied with Guo's forcing scheme.
    /// Zero for the room; when it is zero the collision performs exactly the operations above.
    pub force: [f64; 3],
}

/// A block of cells: the lower corner and the size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    /// Lower corner (inclusive).
    pub lo: [usize; 3],
    /// Cells along x, y, z.
    pub n: [usize; 3],
}

impl Region {
    /// Number of cells.
    pub fn len(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    /// Whether the region has no cells.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the cell at global coordinates `p` is inside the region.
    pub fn contains(&self, p: [usize; 3]) -> bool {
        (0..3).all(|a| p[a] >= self.lo[a] && p[a] < self.lo[a] + self.n[a])
    }
}

/// Split the grid into `parts[0] × parts[1] × parts[2]` regions as evenly as possible, x fastest.
pub fn regions(n: [usize; 3], parts: [usize; 3]) -> Vec<Region> {
    let s: Vec<Vec<(usize, usize)>> = (0..3).map(|a| split(n[a], parts[a])).collect();
    let mut out = Vec::new();
    for &(z0, nz) in &s[2] {
        for &(y0, ny) in &s[1] {
            for &(x0, nx) in &s[0] {
                out.push(Region {
                    lo: [x0, y0, z0],
                    n: [nx, ny, nz],
                });
            }
        }
    }
    out
}

impl Flow3dProblem {
    /// Number of cells.
    pub fn len(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    /// Whether the grid has no cells.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes of state for the whole grid: 19 f64 populations in two copies (old and new) per cell.
    pub fn state_bytes(&self) -> u64 {
        self.len() as u64 * (Q as u64) * 8 * 2
    }

    fn idx(&self, p: [usize; 3]) -> usize {
        p[0] + self.n[0] * (p[1] + self.n[1] * p[2])
    }

    /// `p` with its periodic coordinates wrapped into the grid; other coordinates unchanged.
    pub fn wrap(&self, p: [isize; 3]) -> [isize; 3] {
        let mut q = p;
        for a in 0..3 {
            if self.periodic[a] {
                q[a] = p[a].rem_euclid(self.n[a] as isize);
            }
        }
        q
    }

    /// The kind of the cell at `p`; outside the grid is solid, except along periodic axes, which wrap.
    pub fn cell(&self, p: [isize; 3]) -> Cell {
        let p = self.wrap(p);
        if (0..3).any(|a| p[a] < 0 || p[a] as usize >= self.n[a]) {
            return Cell::Solid;
        }
        self.cells[self.idx([p[0] as usize, p[1] as usize, p[2] as usize])]
    }

    /// A room scaled to the grid `n` (x and y across the floor, z up): an interior partition wall at
    /// 60 % of x with a doorway, two box obstacles, a ceiling vent (inlet blowing down) above the
    /// larger part and an opening (outlet) low in the far wall of the smaller part. Every size is a
    /// fraction of the grid, so the same room exists at every resolution (G1's coarse and large runs).
    pub fn room(n: [usize; 3], tau: f64, inlet_speed: f64) -> Self {
        let [nx, ny, nz] = n;
        let f = |len: usize, frac: f64| -> usize { ((len as f64) * frac).round() as usize };
        let mut cells = vec![Cell::Fluid; nx * ny * nz];
        let mut set =
            |x0: usize, x1: usize, y0: usize, y1: usize, z0: usize, z1: usize, c: Cell| {
                for z in z0..z1.min(nz) {
                    for y in y0..y1.min(ny) {
                        for x in x0..x1.min(nx) {
                            cells[x + nx * (y + ny * z)] = c;
                        }
                    }
                }
            };
        // Partition wall at 60 % of x, one cell thick at least, with a doorway (y 40-55 %, z below 80 %).
        let wx = f(nx, 0.6);
        let wt = f(nx, 0.02).max(1);
        set(wx, wx + wt, 0, ny, 0, nz, Cell::Solid);
        set(
            wx,
            wx + wt,
            f(ny, 0.40),
            f(ny, 0.55).max(f(ny, 0.40) + 1),
            0,
            f(nz, 0.8).max(1),
            Cell::Fluid,
        );
        // Two boxes on the floor (furniture).
        set(
            f(nx, 0.15),
            f(nx, 0.30),
            f(ny, 0.10),
            f(ny, 0.30),
            0,
            f(nz, 0.30),
            Cell::Solid,
        );
        set(
            f(nx, 0.30),
            f(nx, 0.45),
            f(ny, 0.65),
            f(ny, 0.85),
            0,
            f(nz, 0.40),
            Cell::Solid,
        );
        // Ceiling vent above the larger part: the top layer, x 20-35 %, y 40-60 %.
        set(
            f(nx, 0.20),
            f(nx, 0.35).max(f(nx, 0.20) + 1),
            f(ny, 0.40),
            f(ny, 0.60).max(f(ny, 0.40) + 1),
            nz - 1,
            nz,
            Cell::Inlet,
        );
        // Opening low in the far wall (x = nx − 1) of the smaller part: y 30-70 %, z 10-40 %.
        set(
            nx - 1,
            nx,
            f(ny, 0.30),
            f(ny, 0.70).max(f(ny, 0.30) + 1),
            f(nz, 0.10),
            f(nz, 0.40).max(f(nz, 0.10) + 1),
            Cell::Outlet,
        );
        Flow3dProblem {
            n,
            cells,
            tau,
            inlet_velocity: [0.0, 0.0, -inlet_speed],
            periodic: [false; 3],
            force: [0.0; 3],
        }
    }
}

/// The equilibrium populations for density `rho` and velocity `u`, in the fixed operation order.
pub fn equilibrium(rho: f64, u: [f64; 3], out: &mut [f64]) {
    let w = weights();
    let usq = (u[0] * u[0] + u[1] * u[1]) + u[2] * u[2];
    for i in 0..Q {
        let c = C[i];
        let cu = (c[0] as f64 * u[0] + c[1] as f64 * u[1]) + c[2] as f64 * u[2];
        out[i] = (w[i] * rho) * (((1.0 + 3.0 * cu) + (4.5 * cu) * cu) - 1.5 * usq);
    }
}

/// Density and velocity of one cell's populations, in the fixed operation order.
pub fn moments(f: &[f64]) -> (f64, [f64; 3]) {
    let mut rho = f[0];
    for v in &f[1..Q] {
        rho += *v;
    }
    let mut j = [
        f[0] * C[0][0] as f64,
        f[0] * C[0][1] as f64,
        f[0] * C[0][2] as f64,
    ];
    for i in 1..Q {
        for a in 0..3 {
            j[a] += f[i] * C[i][a] as f64;
        }
    }
    (rho, [j[0] / rho, j[1] / rho, j[2] / rho])
}

/// The velocity of a cell's populations under a body force `force` (Guo's scheme: half the force
/// is added to the momentum before dividing by the density). With no force it is [`moments`]'s.
pub fn velocity(f: &[f64], force: [f64; 3]) -> [f64; 3] {
    if force == [0.0; 3] {
        return moments(f).1;
    }
    let (rho, j) = sums(f);
    [(j[0] + 0.5 * force[0]) / rho, (j[1] + 0.5 * force[1]) / rho, (j[2] + 0.5 * force[2]) / rho]
}

/// Density and momentum, in the order of [`moments`].
fn sums(f: &[f64]) -> (f64, [f64; 3]) {
    let mut rho = f[0];
    for v in &f[1..Q] {
        rho += *v;
    }
    let mut j = [f[0] * C[0][0] as f64, f[0] * C[0][1] as f64, f[0] * C[0][2] as f64];
    for i in 1..Q {
        for a in 0..3 {
            j[a] += f[i] * C[i][a] as f64;
        }
    }
    (rho, j)
}

/// The post-collision populations of one cell of kind `kind` with populations `f`. With a body force,
/// Guo's scheme (Guo, Zheng and Shi, Phys. Rev. E 65, 046308, 2002): the velocity is
/// `(j + F/2) / rho` and each population gains
/// `S_i = (1 − omega/2) · w_i · (3 (c_i − u)·F + 9 (c_i·u)(c_i·F))`.
pub(crate) fn post_collision(kind: Cell, f: &[f64], omega: f64, force: [f64; 3], out: &mut [f64]) {
    match kind {
        Cell::Solid => out[..Q].fill(0.0),
        Cell::Inlet | Cell::Outlet => out[..Q].copy_from_slice(&f[..Q]),
        Cell::Fluid if force != [0.0; 3] => {
            let (rho, j) = sums(f);
            let u = [(j[0] + 0.5 * force[0]) / rho, (j[1] + 0.5 * force[1]) / rho, (j[2] + 0.5 * force[2]) / rho];
            let mut feq = [0.0; Q];
            equilibrium(rho, u, &mut feq);
            let w = weights();
            let k = 1.0 - 0.5 * omega;
            for i in 0..Q {
                let c = [C[i][0] as f64, C[i][1] as f64, C[i][2] as f64];
                let cu = (c[0] * u[0] + c[1] * u[1]) + c[2] * u[2];
                let cf = (c[0] * force[0] + c[1] * force[1]) + c[2] * force[2];
                let cmu_f = ((c[0] - u[0]) * force[0] + (c[1] - u[1]) * force[1]) + (c[2] - u[2]) * force[2];
                let s_i = (k * w[i]) * (3.0 * cmu_f + (9.0 * cu) * cf);
                out[i] = (f[i] - omega * (f[i] - feq[i])) + s_i;
            }
        }
        Cell::Fluid => {
            let (rho, u) = moments(f);
            let mut feq = [0.0; Q];
            equilibrium(rho, u, &mut feq);
            for i in 0..Q {
                out[i] = f[i] - omega * (f[i] - feq[i]);
            }
        }
    }
}

/// The initial populations of a region: density 1 and rest everywhere, the inlet at its velocity,
/// zero in solid cells. Laid out cell by cell (x fastest, then y, then z), 19 values per cell.
pub fn initial(problem: &Flow3dProblem, r: &Region) -> Vec<f64> {
    let mut out = vec![0.0; r.len() * Q];
    let mut rest = [0.0; Q];
    equilibrium(1.0, [0.0; 3], &mut rest);
    let mut vent = [0.0; Q];
    equilibrium(1.0, problem.inlet_velocity, &mut vent);
    for z in 0..r.n[2] {
        for y in 0..r.n[1] {
            for x in 0..r.n[0] {
                let g = [
                    (r.lo[0] + x) as isize,
                    (r.lo[1] + y) as isize,
                    (r.lo[2] + z) as isize,
                ];
                let k = (x + r.n[0] * (y + r.n[1] * z)) * Q;
                match problem.cell(g) {
                    Cell::Solid => {}
                    Cell::Inlet => out[k..k + Q].copy_from_slice(&vent),
                    Cell::Fluid | Cell::Outlet => out[k..k + Q].copy_from_slice(&rest),
                }
            }
        }
    }
    out
}

/// The cells of the one-cell shell around `r` that a step of `r` reads (faces and edges, no corners:
/// D3Q19 has no corner velocities), inside the grid, in a fixed order. This is what a region
/// receives from its neighbours each step.
pub fn shell(problem: &Flow3dProblem, r: &Region) -> Vec<[usize; 3]> {
    let lo = [
        r.lo[0] as isize - 1,
        r.lo[1] as isize - 1,
        r.lo[2] as isize - 1,
    ];
    let hi = [
        (r.lo[0] + r.n[0]) as isize,
        (r.lo[1] + r.n[1]) as isize,
        (r.lo[2] + r.n[2]) as isize,
    ];
    let mut out = Vec::new();
    for z in lo[2]..=hi[2] {
        for y in lo[1]..=hi[1] {
            for x in lo[0]..=hi[0] {
                let p = [x, y, z];
                let outside = (0..3).filter(|&a| p[a] == lo[a] || p[a] == hi[a]).count();
                if outside == 0 || outside == 3 {
                    continue;
                }
                if (0..3).any(|a| p[a] < 0 || p[a] as usize >= problem.n[a]) {
                    continue;
                }
                out.push([x as usize, y as usize, z as usize]);
            }
        }
    }
    out
}

/// One step of region `r`: `own` holds its populations at step n, `halo` the populations at step n
/// of the cells of [`shell`] (in that order, 19 values each); `out` receives its populations at step
/// n + 1. The result depends only on these inputs, so regions can be computed in any order.
pub fn step_region(
    problem: &Flow3dProblem,
    r: &Region,
    own: &[f64],
    halo: &[f64],
    out: &mut [f64],
) {
    let omega = 1.0 / problem.tau;
    for a in 0..3 {
        assert!(
            !problem.periodic[a] || (r.lo[a] == 0 && r.n[a] == problem.n[a]),
            "a region must span a periodic axis"
        );
    }
    // Padded post-collision buffer: the region plus a one-cell shell (corners unused).
    let pn = [r.n[0] + 2, r.n[1] + 2, r.n[2] + 2];
    let pidx = |p: [isize; 3]| -> usize {
        let q = [
            (p[0] - r.lo[0] as isize + 1) as usize,
            (p[1] - r.lo[1] as isize + 1) as usize,
            (p[2] - r.lo[2] as isize + 1) as usize,
        ];
        (q[0] + pn[0] * (q[1] + pn[1] * q[2])) * Q
    };
    let mut post = vec![0.0; pn[0] * pn[1] * pn[2] * Q];
    for z in 0..r.n[2] {
        for y in 0..r.n[1] {
            for x in 0..r.n[0] {
                let g = [
                    (r.lo[0] + x) as isize,
                    (r.lo[1] + y) as isize,
                    (r.lo[2] + z) as isize,
                ];
                let k = (x + r.n[0] * (y + r.n[1] * z)) * Q;
                let o = pidx(g);
                post_collision(problem.cell(g), &own[k..k + Q], omega, problem.force, &mut post[o..o + Q]);
            }
        }
    }
    for (s, p) in shell(problem, r).iter().enumerate() {
        let g = [p[0] as isize, p[1] as isize, p[2] as isize];
        let o = pidx(g);
        post_collision(
            problem.cell(g),
            &halo[s * Q..(s + 1) * Q],
            omega,
            problem.force,
            &mut post[o..o + Q],
        );
    }
    stream(problem, r, own, &post, out);
}

/// The index in a region's padded buffer (the region plus a one-cell shell) of global cell `p`.
pub(crate) fn padded_index(r: &Region, p: [isize; 3]) -> usize {
    let pn = [r.n[0] + 2, r.n[1] + 2, r.n[2] + 2];
    let q = [
        (p[0] - r.lo[0] as isize + 1) as usize,
        (p[1] - r.lo[1] as isize + 1) as usize,
        (p[2] - r.lo[2] as isize + 1) as usize,
    ];
    (q[0] + pn[0] * (q[1] + pn[1] * q[2])) * Q
}

/// The streaming half of a region's step: `post` is the padded buffer of post-collision populations
/// (see [`padded_index`]), filled for the region's cells and for every shell value they pull; `own`
/// holds the region's populations at step n (for the outlet), `out` receives step n + 1.
pub(crate) fn stream(problem: &Flow3dProblem, r: &Region, own: &[f64], post: &[f64], out: &mut [f64]) {
    let pidx = |p: [isize; 3]| padded_index(r, p);
    let mut vent = [0.0; Q];
    equilibrium(1.0, problem.inlet_velocity, &mut vent);
    for z in 0..r.n[2] {
        for y in 0..r.n[1] {
            for x in 0..r.n[0] {
                let g = [
                    (r.lo[0] + x) as isize,
                    (r.lo[1] + y) as isize,
                    (r.lo[2] + z) as isize,
                ];
                let k = (x + r.n[0] * (y + r.n[1] * z)) * Q;
                let dst = &mut out[k..k + Q];
                match problem.cell(g) {
                    Cell::Solid => dst.fill(0.0),
                    Cell::Inlet => dst.copy_from_slice(&vent),
                    Cell::Outlet => {
                        let (_, u) = moments(&own[k..k + Q]);
                        equilibrium(1.0, u, dst);
                    }
                    Cell::Fluid => {
                        let here = pidx(g);
                        for i in 0..Q {
                            let src = [
                                g[0] - C[i][0] as isize,
                                g[1] - C[i][1] as isize,
                                g[2] - C[i][2] as isize,
                            ];
                            let src = problem.wrap(src);
                            dst[i] = if problem.cell(src) == Cell::Solid {
                                post[here + opp(i)]
                            } else {
                                post[pidx(src) + i]
                            };
                        }
                    }
                }
            }
        }
    }
}

/// Gather the shell of region `r` from the regions' populations (`fields[j]` belongs to
/// `regions[j]`). This is the border exchange: the values a region receives from its neighbours.
pub fn gather_shell(
    problem: &Flow3dProblem,
    regions: &[Region],
    fields: &[Vec<f64>],
    r: &Region,
) -> Vec<f64> {
    let cells = shell(problem, r);
    let mut out = vec![0.0; cells.len() * Q];
    for (s, p) in cells.iter().enumerate() {
        let j = regions
            .iter()
            .position(|q| q.contains(*p))
            .expect("every cell belongs to a region");
        let q = &regions[j];
        let k = ((p[0] - q.lo[0]) + q.n[0] * ((p[1] - q.lo[1]) + q.n[1] * (p[2] - q.lo[2]))) * Q;
        out[s * Q..(s + 1) * Q].copy_from_slice(&fields[j][k..k + Q]);
    }
    out
}

/// Run `steps` steps over `regions` (which must tile the grid), computing the regions of each step
/// in the order `order(step)` gives (a permutation of the region indices), and return the whole
/// grid's populations (x fastest, then y, then z; 19 values per cell).
pub fn run(
    problem: &Flow3dProblem,
    regions: &[Region],
    steps: u64,
    order: &dyn Fn(u64) -> Vec<usize>,
) -> Vec<f64> {
    let mut fields: Vec<Vec<f64>> = regions.iter().map(|r| initial(problem, r)).collect();
    for n in 0..steps {
        let mut next: Vec<Vec<f64>> = regions.iter().map(|r| vec![0.0; r.len() * Q]).collect();
        for j in order(n) {
            let halo = gather_shell(problem, regions, &fields, &regions[j]);
            step_region(problem, &regions[j], &fields[j], &halo, &mut next[j]);
        }
        fields = next;
    }
    assemble(problem, regions, &fields)
}

/// The whole grid's populations from the regions' (x fastest, then y, then z; 19 values per cell).
pub fn assemble(problem: &Flow3dProblem, regions: &[Region], fields: &[Vec<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; problem.len() * Q];
    for (r, f) in regions.iter().zip(fields) {
        for z in 0..r.n[2] {
            for y in 0..r.n[1] {
                let src = (r.n[0] * (y + r.n[1] * z)) * Q;
                let dst = problem.idx([r.lo[0], r.lo[1] + y, r.lo[2] + z]) * Q;
                out[dst..dst + r.n[0] * Q].copy_from_slice(&f[src..src + r.n[0] * Q]);
            }
        }
    }
    out
}

/// Total mass (the sum of all populations of fluid cells), in cell order.
pub fn mass(problem: &Flow3dProblem, f: &[f64]) -> f64 {
    let mut m = 0.0;
    for (c, cell) in problem.cells.iter().enumerate() {
        if *cell == Cell::Fluid {
            for v in &f[c * Q..(c + 1) * Q] {
                m += *v;
            }
        }
    }
    m
}


/// G1's condition P0 (design record, section 1): fully developed flow in a square duct of `n × n`
/// cells (walls by half-way bounce-back, the duct axis z periodic and one cell long), driven by a body
/// force along z chosen so the centre speed is about 0.01, run to steady state, against the series
/// solution (for example White, *Viscous Fluid Flow*, square-duct Poiseuille flow). Returns the
/// relative L2 error of the axial velocity over the cross-section.
pub fn duct_error(n: usize, tau: f64) -> f64 {
    let nu = (tau - 0.5) / 3.0;
    let a = n as f64 / 2.0;
    // Centre speed of the square duct: about 0.2947 · G a² / mu (with rho = 1, mu = nu).
    let g = 0.01 * nu / (0.2947 * a * a);
    let problem = Flow3dProblem {
        n: [n, n, 1],
        cells: vec![Cell::Fluid; n * n],
        tau,
        inlet_velocity: [0.0; 3],
        periodic: [false, false, true],
        force: [0.0, 0.0, g],
    };
    let r = Region { lo: [0, 0, 0], n: problem.n };
    let mut f = initial(&problem, &r);
    let mut next = vec![0.0; f.len()];
    let steps = (6.0 * a * a / nu).ceil() as u64;
    for _ in 0..steps {
        step_region(&problem, &r, &f, &[], &mut next);
        std::mem::swap(&mut f, &mut next);
    }
    let analytic = |x: f64, y: f64| -> f64 {
        let mut sum = 0.0;
        let pi = std::f64::consts::PI;
        for k in 0..200 {
            let m = (2 * k + 1) as f64;
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            sum += sign * (1.0 - libm::cosh(m * pi * y / (2.0 * a)) / libm::cosh(m * pi / 2.0)) * libm::cos(m * pi * x / (2.0 * a))
                / (m * m * m);
        }
        16.0 * a * a * g / (nu * pi * pi * pi) * sum
    };
    let (mut num, mut den) = (0.0, 0.0);
    for y in 0..n {
        for x in 0..n {
            let c = (x + n * y) * Q;
            let u = velocity(&f[c..c + Q], problem.force)[2];
            let ua = analytic(x as f64 + 0.5 - a, y as f64 + 0.5 - a);
            num += (u - ua) * (u - ua);
            den += ua * ua;
        }
    }
    (num / den).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn in_order(k: usize) -> impl Fn(u64) -> Vec<usize> {
        move |_| (0..k).collect()
    }

    #[test]
    fn duct_flow_is_second_order_accurate() {
        // P0: the observed order over 8, 16 and 32 cells must lie in [1.8, 2.2].
        let e: Vec<f64> = [8, 16, 32].iter().map(|&n| duct_error(n, 0.8)).collect();
        let orders: Vec<f64> = e.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
        assert!(e.iter().all(|x| x.is_finite() && *x < 0.05), "errors {e:?}");
        for o in &orders {
            assert!((1.8..=2.2).contains(o), "errors {e:?}, orders {orders:?}");
        }
    }

    #[test]
    fn zero_force_and_no_periodic_axis_change_nothing() {
        // The room's bits must not depend on the forcing code: a zero force takes the old path.
        let n = [10, 8, 6];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let mut q = p.clone();
        q.force = [0.0; 3];
        q.periodic = [false; 3];
        let a = run(&p, &regions(n, [2, 2, 1]), 15, &|_| vec![0, 1, 2, 3]);
        let b = run(&q, &regions(n, [2, 2, 1]), 15, &|_| vec![0, 1, 2, 3]);
        assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn lattice_is_consistent() {
        let w = weights();
        let sum: f64 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-15);
        for i in 0..Q {
            assert_eq!(opp(opp(i)), i);
            assert_eq!(C[opp(i)].map(|v| -v), C[i]);
        }
        // The equilibrium reproduces its density and velocity.
        let mut f = [0.0; Q];
        equilibrium(1.1, [0.02, -0.01, 0.03], &mut f);
        let (rho, u) = moments(&f);
        assert!((rho - 1.1).abs() < 1e-14);
        assert!(
            (u[0] - 0.02).abs() < 1e-14
                && (u[1] + 0.01).abs() < 1e-14
                && (u[2] - 0.03).abs() < 1e-14
        );
    }

    #[test]
    fn closed_box_keeps_its_mass_and_stays_at_rest() {
        let n = [6, 5, 4];
        let p = Flow3dProblem {
            n,
            cells: vec![Cell::Fluid; 120],
            tau: 0.8,
            inlet_velocity: [0.0; 3], periodic: [false; 3], force: [0.0; 3],
        };
        let r = regions(n, [1, 1, 1]);
        let f0 = run(&p, &r, 0, &in_order(1));
        let f = run(&p, &r, 50, &in_order(1));
        let (m0, m) = (mass(&p, &f0), mass(&p, &f));
        assert!(((m - m0) / m0).abs() < 1e-13, "mass {m0} -> {m}");
        for c in 0..120 {
            let (_, u) = moments(&f[c * Q..(c + 1) * Q]);
            assert!(
                u.iter().all(|v| v.abs() < 1e-14),
                "rest stays at rest: {u:?}"
            );
        }
    }

    #[test]
    fn closed_room_conserves_mass() {
        let n = [12, 10, 8];
        let mut p = Flow3dProblem::room(n, 0.7, 0.0);
        // Close the inlet and the outlet: bounce-back walls conserve mass up to rounding.
        for c in p.cells.iter_mut() {
            if *c != Cell::Solid {
                *c = Cell::Fluid;
            }
        }
        // Stir the initial state so that something moves.
        let r = regions(n, [1, 1, 1]);
        let mut f = initial(&p, &r[0]);
        for (c, cell) in p.cells.iter().enumerate() {
            if *cell == Cell::Fluid {
                let mut e = [0.0; Q];
                equilibrium(
                    1.0,
                    [0.03 * ((c % 7) as f64 / 7.0 - 0.5), 0.02, -0.01],
                    &mut e,
                );
                f[c * Q..(c + 1) * Q].copy_from_slice(&e);
            }
        }
        let m0 = mass(&p, &f);
        let mut next = vec![0.0; f.len()];
        for _ in 0..100 {
            step_region(&p, &r[0], &f, &[], &mut next);
            std::mem::swap(&mut f, &mut next);
        }
        let m = mass(&p, &f);
        assert!(((m - m0) / m0).abs() < 1e-12, "mass {m0} -> {m}");
    }

    #[test]
    fn room_flows_and_stays_finite() {
        let n = [20, 14, 10];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let f = run(&p, &regions(n, [1, 1, 1]), 200, &in_order(1));
        assert!(f.iter().all(|v| v.is_finite()));
        // Air moves below the vent.
        let x = (20.0 * 0.27) as usize;
        let y = 7;
        let z = 8;
        let c = x + 20 * (y + 14 * z);
        let (_, u) = moments(&f[c * Q..(c + 1) * Q]);
        assert!(u[2] < -1e-3, "downward flow under the vent, got {u:?}");
    }

    #[test]
    fn split_equals_single_bit_for_bit() {
        let n = [16, 12, 10];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let single = run(&p, &regions(n, [1, 1, 1]), 40, &in_order(1));
        for parts in [
            [2, 1, 1],
            [1, 2, 1],
            [2, 2, 2],
            [3, 3, 3],
            [4, 3, 2],
            [16, 1, 1],
        ] {
            let r = regions(n, parts);
            let k = r.len();
            let split_run = run(&p, &r, 40, &in_order(k));
            assert_eq!(bits(&split_run), bits(&single), "parts {parts:?}");
        }
    }

    #[test]
    fn region_order_within_a_step_does_not_matter() {
        let n = [12, 10, 8];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let r = regions(n, [3, 2, 2]);
        let k = r.len();
        let forward = run(&p, &r, 30, &in_order(k));
        let reversed = run(&p, &r, 30, &move |_| (0..k).rev().collect());
        let shuffled = run(&p, &r, 30, &move |s| {
            let mut v: Vec<usize> = (0..k).collect();
            v.rotate_left((s as usize * 5) % k);
            v
        });
        assert_eq!(bits(&forward), bits(&reversed));
        assert_eq!(bits(&forward), bits(&shuffled));
    }

    #[test]
    fn g1_sizes() {
        // The design record's numbers: the large grid's state is above the 6144 MiB (6 GiB) of the GPU at hand.
        let big = Flow3dProblem {
            n: [448, 320, 160],
            cells: Vec::new(),
            tau: 0.8,
            inlet_velocity: [0.0; 3], periodic: [false; 3], force: [0.0; 3],
        };
        assert_eq!(big.len(), 22_937_600);
        assert_eq!(big.state_bytes(), 6_973_030_400);
        assert!(big.state_bytes() > 6 * (1u64 << 30));
    }

    #[test]
    fn shell_has_faces_and_edges_but_no_corners() {
        let n = [10, 10, 10];
        let p = Flow3dProblem {
            n,
            cells: vec![Cell::Fluid; 1000],
            tau: 0.8,
            inlet_velocity: [0.0; 3], periodic: [false; 3], force: [0.0; 3],
        };
        let r = Region {
            lo: [3, 3, 3],
            n: [2, 3, 4],
        };
        let s = shell(&p, &r);
        // Faces: 2·(3·4 + 2·4 + 2·3) = 52; edges: 4·(2 + 3 + 4) = 36.
        assert_eq!(s.len(), 52 + 36);
    }
}
