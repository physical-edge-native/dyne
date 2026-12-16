//! Instructions per step of Dyne's 2D solvers, measured (issue #379).
//!
//! The numbers here are **counts of WebAssembly instructions**, taken from wasmi's fuel: `dyne-sim2d --perf-log`
//! records the fuel that each `dyne_step` of a solver uses (issue #375). Fuel is deterministic, and for one compiled
//! `.wasm` file it is the same on every OS. It is **not the same across compilers**: another rustc can compile the
//! same solver to other instructions (issue #386). The constants below hold for the solvers built by the rustc named
//! in the data file (1.97.0), and `scripts/ci-check.sh` builds them with that toolchain. It is **not time and not
//! energy**. To get a time or an energy, divide by a device's speed
//! ([`crate::Device::ops_per_s`]) or multiply by its energy per operation. Those figures depend on the board and the
//! runtime (an interpreter, ahead-of-time compiled code, native code), so they are measured on the boards
//! (issues #340 and #308–#311) and kept apart from this module.
//!
//! What a count covers:
//! - one `dyne_step` only: the step itself, with the faces' values already in place. Packing and unpacking the
//!   messages between devices is not counted;
//! - a block whose four faces are outer Dirichlet faces. A block with interface faces costs a few per cent
//!   differently: a 16×16 heat block of a 2×2 split takes 20,710 instructions per step, against 21,788 alone;
//! - the full build of each solver (`f64`, the simulator's capacity). The `small` builds for microcontrollers run
//!   the same arithmetic.
//!
//! The counts fit `per_block + per_point·nx·ny + per_column·nx + per_row·ny` ([`BlockInstructions`]). The
//! measurements are in `crates/dyne-split/data/instructions.txt`. A unit test checks that the constants reproduce
//! them, and `scripts/ci-check.sh` step 50 checks that the solvers still give them.
//!
//! The shape solver (`crates/sdf2d-grid-actor`) has no constant here. Its cost per step depends on the scene and
//! the sensors: over 120 steps of the reference scenes, one step takes between 0.4 and 5.1 million instructions on
//! a grid of 4,000 to 6,600 points. Measure it on the case at hand with `--perf-log`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-16.

/// Instructions that one step of a solver takes on one block of `nx × ny` points: see the module documentation for
/// what is counted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockInstructions {
    /// Fixed cost per step and block.
    pub per_block: f64,
    /// Cost per grid point (the stencil and the swap of the two time levels).
    pub per_point: f64,
    /// Cost per point along axis 0 (`nx`): the south and north faces.
    pub per_column: f64,
    /// Cost per point along axis 1 (`ny`): the west and east faces, and the start of each row.
    pub per_row: f64,
}

impl BlockInstructions {
    /// Instructions of one step on a block of `nx × ny` points.
    pub fn block(&self, nx: usize, ny: usize) -> f64 {
        let (x, y) = (nx as f64, ny as f64);
        self.per_block + self.per_point * x * y + self.per_column * x + self.per_row * y
    }

    /// Instructions per point of one step on a block of `nx × ny` points, faces and fixed cost included: a value for
    /// [`crate::Vertex::ops`] when every point of the grid is one vertex.
    pub fn per_point_of_block(&self, nx: usize, ny: usize) -> f64 {
        self.block(nx, ny) / (nx * ny) as f64
    }
}

/// The 2D heat solver (`crates/heat2d-actor`, explicit 5-point stencil). Least-squares fit; it reproduces every
/// measurement within 0.01 %.
pub const HEAT2D: BlockInstructions = BlockInstructions { per_block: 704.05, per_point: 53.1258, per_column: 175.90, per_row: 291.97 };

/// The 2D wave solver (`crates/wave2d-actor`, leapfrog 5-point stencil). The fit is exact: integers that reproduce
/// every measurement.
pub const WAVE2D: BlockInstructions = BlockInstructions { per_block: 944.0, per_point: 82.0, per_column: 244.0, per_row: 363.0 };

#[cfg(test)]
mod tests {
    use super::*;

    const DATA: &str = include_str!("../data/instructions.txt");

    /// Every measurement in the data file is reproduced by the constants: within 0.01 % for heat, exactly for waves.
    #[test]
    fn the_constants_reproduce_the_measurements() {
        let mut seen = [0usize; 2];
        for line in DATA.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
            let f: alloc::vec::Vec<&str> = line.split_whitespace().collect();
            assert_eq!(f.len(), 5, "line {line:?}");
            let (nx, ny, steps): (usize, usize, f64) = (f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap());
            let measured: f64 = f[4].parse().unwrap();
            let (c, tol, i) = match f[0] {
                "heat2d" => (HEAT2D, 1e-4, 0),
                "wave2d" => (WAVE2D, 0.0, 1),
                other => panic!("unknown solver {other}"),
            };
            let fit = c.block(nx, ny) * steps;
            assert!((fit - measured).abs() <= tol * measured, "{line}: fit {fit}");
            seen[i] += 1;
        }
        assert!(seen.iter().all(|&n| n >= 6), "both solvers over several block shapes: {seen:?}");
    }

    #[test]
    fn per_point_falls_towards_the_stencil_cost_on_large_blocks() {
        assert!(WAVE2D.per_point_of_block(16, 16) > 120.0);
        assert!((WAVE2D.per_point_of_block(190, 190) - 82.0).abs() < 4.0);
        assert!(HEAT2D.per_point_of_block(190, 190) < 57.0);
    }
}
