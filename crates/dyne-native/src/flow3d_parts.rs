//! [`crate::flow3d`] over any assignment of cells to devices, with the messages between devices
//! counted (issue #487, G1's three-way comparison; design record
//! `docs/design/2026-12-18-g1-room-airflow.md`, section 5).
//!
//! [`crate::flow3d_queue`] splits the grid into boxes. A split by the devices' places, or one made by
//! a general graph partitioner, gives each device any set of cells. Here every device keeps its own
//! cells and, each step, receives from the other devices the previous step's populations of the cells
//! its cells read (the one-cell shell of faces and edges, [`crate::flow3d::shell`]). Solid cells
//! (walls and obstacles) are never sent and never read anything: their populations are zero and
//! every device knows the room, so a cut along a wall carries nothing. Only air cells read their
//! neighbours (the inlet is fixed, the outlet reads only itself). Each cell is advanced by the same
//! [`crate::flow3d::step_region`] as a 1 × 1 × 1 region, so the result is the single run's bits.

use crate::flow3d::{initial, shell, step_region, Cell, Flow3dProblem, Region, Q};

/// What a run over devices sent and held.
#[derive(Debug, Clone, PartialEq)]
pub struct PartsReport {
    /// `traffic[a][b]`: bytes device `a` sends device `b` each step (the same every step).
    pub traffic: Vec<Vec<u64>>,
    /// Bytes each device holds: its cells' populations in two copies and the cells it receives.
    pub memory: Vec<u64>,
    /// Cells each device owns.
    pub cells: Vec<usize>,
    /// For each device, the number of other devices it receives from.
    pub neighbours: Vec<usize>,
}

/// Run `steps` steps with cell `c` on device `owner[c]` (cells in grid order, x fastest), `devices`
/// devices. Returns the whole grid's populations and what was sent and held.
pub fn run_parts(problem: &Flow3dProblem, owner: &[usize], devices: usize, steps: u64) -> (Vec<f64>, PartsReport) {
    let n = problem.n;
    let cells = problem.len();
    assert_eq!(owner.len(), cells, "one owner per cell");
    let coord = |c: usize| [c % n[0], (c / n[0]) % n[1], c / (n[0] * n[1])];
    let index = |p: [usize; 3]| p[0] + n[0] * (p[1] + n[1] * p[2]);
    // Each cell's shell, as global indices.
    let shells: Vec<Vec<usize>> =
        (0..cells).map(|c| shell(problem, &Region { lo: coord(c), n: [1, 1, 1] }).into_iter().map(index).collect()).collect();
    // recv[d]: the cells, owned elsewhere and not solid, that device d's cells read (ascending).
    let mut recv: Vec<Vec<usize>> = vec![Vec::new(); devices];
    // Only air cells read their neighbours: solid cells stay zero, the inlet is fixed and the outlet
    // reads only itself.
    for (c, s) in shells.iter().enumerate().filter(|(c, _)| problem.cells[*c] == Cell::Fluid) {
        for &g in s {
            if owner[g] != owner[c] && problem.cells[g] != Cell::Solid {
                recv[owner[c]].push(g);
            }
        }
    }
    let mut traffic = vec![vec![0u64; devices]; devices];
    for (d, r) in recv.iter_mut().enumerate() {
        r.sort_unstable();
        r.dedup();
        for &g in r.iter() {
            traffic[owner[g]][d] += (Q * 8) as u64;
        }
    }
    let mut owned = vec![0usize; devices];
    for &o in owner {
        owned[o] += 1;
    }
    let memory: Vec<u64> = (0..devices).map(|d| ((2 * owned[d] + recv[d].len()) * Q * 8) as u64).collect();
    let neighbours: Vec<usize> = (0..devices).map(|d| traffic.iter().filter(|row| row[d] > 0).count()).collect();

    // Each device's view: its own cells and what it received; the rest stays zero (solid cells are
    // zero in every copy, so not sending them changes nothing).
    let whole = Region { lo: [0, 0, 0], n };
    let init = initial(problem, &whole);
    let mut views: Vec<Vec<f64>> = vec![vec![0.0; cells * Q]; devices];
    for (c, &o) in owner.iter().enumerate() {
        views[o][c * Q..(c + 1) * Q].copy_from_slice(&init[c * Q..(c + 1) * Q]);
    }
    let mut halo = Vec::new();
    for _ in 0..steps {
        // Messages: every device's received cells, from their owners' views.
        for d in 0..devices {
            for &g in &recv[d] {
                let o = owner[g];
                let v: [f64; Q] = views[o][g * Q..(g + 1) * Q].try_into().expect("19 values");
                views[d][g * Q..(g + 1) * Q].copy_from_slice(&v);
            }
        }
        // Each device advances its own cells from its view.
        let mut next: Vec<Vec<f64>> = vec![vec![0.0; cells * Q]; devices];
        for (c, &o) in owner.iter().enumerate() {
            let view = &views[o];
            halo.clear();
            for &g in &shells[c] {
                halo.extend_from_slice(&view[g * Q..(g + 1) * Q]);
            }
            let r = Region { lo: coord(c), n: [1, 1, 1] };
            step_region(problem, &r, &view[c * Q..(c + 1) * Q], &halo, &mut next[o][c * Q..(c + 1) * Q]);
        }
        views = next;
    }
    let mut out = vec![0.0; cells * Q];
    for (c, &o) in owner.iter().enumerate() {
        out[c * Q..(c + 1) * Q].copy_from_slice(&views[o][c * Q..(c + 1) * Q]);
    }
    (out, PartsReport { traffic, memory, cells: owned, neighbours })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow3d::{regions, run};

    #[test]
    fn any_assignment_equals_single() {
        let n = [10, 8, 6];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let single = run(&p, &regions(n, [1, 1, 1]), 20, &|_| vec![0]);
        // A scattered assignment: cell c on device (c * 7) % 5.
        let owner: Vec<usize> = (0..p.len()).map(|c| (c * 7) % 5).collect();
        let (got, rep) = run_parts(&p, &owner, 5, 20);
        assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), single.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(rep.cells.iter().sum::<usize>(), p.len());
    }

    #[test]
    fn a_cut_along_a_solid_wall_sends_nothing() {
        // A box with a full solid wall at x = 3: devices on either side exchange nothing.
        let n = [7, 4, 4];
        let mut p = Flow3dProblem::room(n, 0.8, 0.0);
        for c in p.cells.iter_mut() {
            *c = Cell::Fluid;
        }
        for z in 0..4 {
            for y in 0..4 {
                p.cells[3 + 7 * (y + 4 * z)] = Cell::Solid;
            }
        }
        let owner: Vec<usize> = (0..p.len()).map(|c| usize::from(c % 7 > 3)).collect();
        let (_, rep) = run_parts(&p, &owner, 2, 3);
        assert_eq!(rep.traffic[0][1] + rep.traffic[1][0], 0);
        // The same cut one cell into the air sends values both ways.
        let owner2: Vec<usize> = (0..p.len()).map(|c| usize::from(c % 7 > 4)).collect();
        let (_, rep2) = run_parts(&p, &owner2, 2, 3);
        assert!(rep2.traffic[0][1] > 0 && rep2.traffic[1][0] > 0);
    }
}
