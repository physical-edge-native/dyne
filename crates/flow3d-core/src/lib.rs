//! The arithmetic of a room's 3D airflow: the D3Q19 lattice Boltzmann collision (BGK, with Guo's forcing),
//! the equilibrium, the moments, and the room's cells as a formula (issue #539, G1 condition P4).
//!
//! `dyne_native::flow3d` (the PC) and the boards' solver both use this crate. Streaming only copies values,
//! so a step's bits come from these functions alone, and the two give the same bits by construction.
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
//!
//! `no_std`, no allocation. Moved from `dyne_native::flow3d` unchanged. Written by an AI assistant (Claude Code), 2026-12-26.
#![cfg_attr(not(test), no_std)]

pub mod board;
pub mod single;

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
pub fn post_collision(kind: Cell, f: &[f64], omega: f64, force: [f64; 3], out: &mut [f64]) {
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

/// The kind of cell `p` of the room on grid `n` (see `dyne_native::flow3d::Flow3dProblem::room`), computed
/// from the formula instead of read from an array, so a board needs no table of cells. Every size is a fraction
/// of the grid: an interior partition wall at 60 % of x with a doorway, two boxes on the floor, a ceiling vent
/// (inlet) and an opening (outlet) low in the far wall. Where parts overlap, the later one in this list wins:
/// wall, doorway, boxes, vent, opening.
pub fn room_cell(n: [usize; 3], p: [usize; 3]) -> Cell {
    let [nx, ny, nz] = n;
    let f = |len: usize, frac: f64| -> usize { libm::round((len as f64) * frac) as usize };
    let inside = |lo: [usize; 3], hi: [usize; 3]| (0..3).all(|a| p[a] >= lo[a] && p[a] < hi[a]);
    let wx = f(nx, 0.6);
    let wt = f(nx, 0.02).max(1);
    let opening = inside(
        [nx - 1, f(ny, 0.30), f(nz, 0.10)],
        [nx, f(ny, 0.70).max(f(ny, 0.30) + 1), f(nz, 0.40).max(f(nz, 0.10) + 1)],
    );
    if opening {
        return Cell::Outlet;
    }
    let vent = inside(
        [f(nx, 0.20), f(ny, 0.40), nz - 1],
        [f(nx, 0.35).max(f(nx, 0.20) + 1), f(ny, 0.60).max(f(ny, 0.40) + 1), nz],
    );
    if vent {
        return Cell::Inlet;
    }
    let boxes = inside([f(nx, 0.30), f(ny, 0.65), 0], [f(nx, 0.45), f(ny, 0.85), f(nz, 0.40)])
        || inside([f(nx, 0.15), f(ny, 0.10), 0], [f(nx, 0.30), f(ny, 0.30), f(nz, 0.30)]);
    if boxes {
        return Cell::Solid;
    }
    let doorway = inside([wx, f(ny, 0.40), 0], [wx + wt, f(ny, 0.55).max(f(ny, 0.40) + 1), f(nz, 0.8).max(1)]);
    if doorway {
        return Cell::Fluid;
    }
    if inside([wx, 0, 0], [wx + wt, ny, nz]) {
        return Cell::Solid;
    }
    Cell::Fluid
}

// (at the end, so that no line above moves: the boards' solver carries line numbers of its panics)
pub mod d2q9;
