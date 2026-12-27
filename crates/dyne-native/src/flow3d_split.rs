//! The room airflow ([`crate::flow3d`], the D3Q19 lattice Boltzmann method) as a problem of dyne-split's common
//! form, and its run under a split made there (issue #561).
//!
//! [`instance`] describes a [`Flow3dProblem`] as the per-problem values of dyne-split's lattice Boltzmann template
//! (`dyne_split::template::equations::lbm`): the grid, the solid cells as the shape, the relaxation time as the
//! coefficient `tau`. [`graph`] builds the coupling graph: one unit per cell that is not solid, coupled to its
//! face and edge neighbours, the one-cell shell a step reads. A partitioner splits that graph against a device
//! map; [`run_split`] then runs the airflow with every cell on the device its unit was given, by
//! [`crate::flow3d_parts::run_parts`], whose result is the single run's bits ([`run_single`]).
//!
//! The graph has a coupling for every pair of neighbouring cells that are not solid. The solver reads a little
//! less (an inlet cell is fixed, an outlet cell reads only itself); the graph says what may be needed, the run
//! sends what is.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::coupling::GraphError;
use dyne_split::rational::Rational;
use dyne_split::template::{Boundary, Instantiated, ProblemInstance};

use crate::flow3d::{run, Cell, Flow3dProblem, Region};
use crate::flow3d_parts::{run_parts, PartsReport};

/// The per-problem values of `problem` for dyne-split's lattice Boltzmann template. `tau` is the relaxation time
/// as an exact number; its nearest `f64` must be `problem.tau`. `spacing` (metres) and `dt` (seconds) give the
/// units' positions and rate. The grid's axes must be all periodic or none (outside the grid is then solid).
pub fn instance(problem: &Flow3dProblem, tau: Rational, spacing: Rational, dt: Rational) -> Result<ProblemInstance, GraphError> {
    let bad = |place: &str, reason: &str| GraphError { code: "E_BAD_INPUT", place: place.into(), reason: reason.into() };
    if tau.to_f64() != problem.tau {
        return Err(bad("tau", "the exact relaxation time is not the problem's"));
    }
    let boundary = match problem.periodic {
        [false, false, false] => Boundary::Insulated,
        [true, true, true] => Boundary::Periodic,
        _ => return Err(bad("periodic", "a grid that wraps along some axes only has no boundary kind in the common form")),
    };
    let mut grid = [0u32; 3];
    for a in 0..3 {
        grid[a] = u32::try_from(problem.n[a]).map_err(|_| bad("n", "a grid size must fit in 32 bits"))?;
    }
    let mut inst = ProblemInstance::new(&grid, spacing, dt).with("tau", tau);
    inst.boundary = boundary;
    if problem.cells.iter().any(|&c| c == Cell::Solid) {
        inst.solid = Some(problem.cells.iter().map(|&c| c == Cell::Solid).collect());
    }
    Ok(inst)
}

/// The coupling graph of `problem`: dyne-split's `lbm` entry on [`instance`].
pub fn graph(problem: &Flow3dProblem, tau: Rational, spacing: Rational, dt: Rational) -> Result<Instantiated, GraphError> {
    dyne_split::entries::builtin("lbm", &instance(problem, tau, spacing, dt)?)
}

/// The device of every cell (grid order, x fastest) from the device of every unit of `made`. A solid cell has no
/// unit; it is never sent or read and is given device 0.
pub fn owners(made: &Instantiated, device_of_unit: &[usize]) -> Vec<usize> {
    made.unit_of[0].iter().map(|u| u.map_or(0, |u| device_of_unit[u as usize])).collect()
}

/// Runs `steps` steps of `problem` with every unit of `made` on the device `device_of_unit` gives it, `devices`
/// devices. Returns the whole grid's populations (19 per cell, grid order) and what was sent and held.
pub fn run_split(problem: &Flow3dProblem, made: &Instantiated, device_of_unit: &[usize], devices: usize, steps: u64) -> (Vec<f64>, PartsReport) {
    assert_eq!(device_of_unit.len(), made.graph.len(), "one device per unit");
    run_parts(problem, &owners(made, device_of_unit), devices, steps)
}

/// The run on one device: the whole grid as one region. Returns the populations as [`run_split`] does.
pub fn run_single(problem: &Flow3dProblem, steps: u64) -> Vec<f64> {
    run(problem, &[Region { lo: [0, 0, 0], n: problem.n }], steps, &|_| vec![0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyne_split::coupling::{Kind, Reach};
    use dyne_split::device_map::DeviceMapInput;
    use dyne_split::matching::Settings;
    use dyne_split::plan::{partition_instance, PlanOptions};
    use dyne_split::template::equations;

    fn devices(n: usize) -> String {
        let ids: Vec<String> = (0..n).map(|i| format!("pc-{i}")).collect();
        let mut y = format!("version: 1\nnetworks:\n  - id: lan\n    kind: wired\n    devices: [{}]\ndevices:\n", ids.join(", "));
        for id in ids {
            y.push_str(&format!("  - id: {id}\n    class: cpu\n"));
        }
        y
    }

    #[test]
    fn the_room_split_by_matching_gives_the_single_runs_bits() {
        let n = [12, 12, 6];
        let tau = Rational::new(3, 5).unwrap();
        let problem = Flow3dProblem::room(n, tau.to_f64(), 0.03);
        let (dx, dt) = (Rational::new(1, 4).unwrap(), Rational::new(1, 100).unwrap());
        let made = graph(&problem, tau, dx, dt).unwrap();
        let air = problem.cells.iter().filter(|&&c| c != Cell::Solid).count();
        assert_eq!(made.graph.len(), air);
        assert_eq!(made.graph.fields()[0].reach, Reach::Finite { hops: 1 });
        assert!(made.graph.couplings().iter().all(|c| c.kind == Kind::Flux));
        // every cell the solver reads from another cell is a coupling of the graph
        for (c, &kind) in problem.cells.iter().enumerate() {
            if kind != Cell::Fluid {
                continue;
            }
            let lo = [c % n[0], c / n[0] % n[1], c / (n[0] * n[1])];
            for p in crate::flow3d::shell(&problem, &Region { lo, n: [1, 1, 1] }) {
                let g = p[0] + n[0] * (p[1] + n[1] * p[2]);
                if let (Some(src), Some(dst)) = (made.unit_of[0][g], made.unit_of[0][c]) {
                    assert!(made.graph.coupling(src, dst).is_some(), "cell {c} reads cell {g}");
                }
            }
        }

        let inst = instance(&problem, tau, dx, dt).unwrap();
        let map = DeviceMapInput::from_yaml(&devices(4)).unwrap();
        let part = partition_instance(&equations::lbm(), &inst, &map, &Settings::default(), &PlanOptions::default())
            .unwrap_or_else(|e| panic!("{}", e.to_json()));
        assert!(part.plan.global.is_none());
        let single = run_single(&problem, 30);
        let (split, report) = run_split(&problem, &made, &part.matching.device, 4, 30);
        assert!(report.cells.iter().all(|&c| c > 0));
        assert!(report.traffic.iter().flatten().any(|&b| b > 0));
        assert_eq!(single.len(), split.len());
        assert!(single.iter().zip(&split).all(|(a, b)| a.to_bits() == b.to_bits()));
        // the air moved
        assert_ne!(single, run_single(&problem, 0));
    }

    #[test]
    fn what_the_common_form_cannot_say_is_refused() {
        let tau = Rational::new(3, 5).unwrap();
        let one = Rational::ONE;
        let mut p = Flow3dProblem::room([8, 8, 4], tau.to_f64(), 0.03);
        assert!(instance(&p, Rational::new(2, 3).unwrap(), one, one).is_err());
        p.periodic = [true, false, false];
        assert!(instance(&p, tau, one, one).is_err());
    }
}
