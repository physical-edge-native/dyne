//! A lattice Boltzmann room of millions of cells through the coupling graph and the matcher: cells gathered into
//! blocks (issue #561; the maintainer's instructions, 28.2 item 5).
//!
//! The graph of one unit per cell of a 448 x 320 x 160 room has 23 million units and 400 million couplings. Here a
//! unit is a block of cells ([`BlockGrid`]), and the graph says exactly what the cell graph would say about any split
//! that keeps the blocks whole:
//!
//! - a block's compute and memory are the sums over its cells, with the figures of
//!   `template::equations::lbm` (a cell at a wall has fewer inputs);
//! - a block is coupled to the blocks whose cells its cells read: across its faces and its edges (a corner is read by
//!   none of the nineteen directions);
//! - the bytes are 152 per cell that is read, and a cell read by several blocks of one part goes there once: the
//!   graph lists which cells which blocks read ([`crate::coupling::Sends`]), so the bytes the plan counts for an
//!   interface are the bytes of its border cells.
//!
//! What is lost is only the choice of cuts inside a block. [`plan_blocks`] splits the graph over a device map, and
//! [`run_blocks`] runs the plan with the
//! arithmetic of [`crate::lbm_digest`]: every part computes its blocks, and the digest of the state is that of the run
//! on one device.
//!
//! Limits: those of [`crate::lbm_digest`] (three dimensions, no solid cells, no fixed boundary, one `tau`).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::coupling::{Coupling, CouplingGraph, Field, Reach, Sends, Timescale, Unit};
use crate::error::SplitError;
use crate::lbm_digest::Box3;
use crate::rational::Rational;
use crate::template::{Boundary, ProblemInstance};

/// Bytes of one cell's nineteen populations.
const CELL_BYTES: u64 = 19 * 8;

/// The blocks of a grid: `counts[a]` along axis `a`, numbered with x fastest, as even as the sizes allow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockGrid {
    pub grid: [usize; 3],
    pub counts: [usize; 3],
    /// The cells of every block.
    pub boxes: Vec<Box3>,
}

impl BlockGrid {
    /// Blocks of at most `edge` cells along every axis.
    pub fn new(instance: &ProblemInstance, edge: usize) -> Result<BlockGrid, SplitError> {
        if instance.grid.len() != 3 {
            return Err(SplitError::mode_unsupported("exact", "blocks of cells are for the three-dimensional lattice Boltzmann method"));
        }
        if edge == 0 {
            return Err(SplitError::bad_input("block edge", "a block has at least one cell along every axis"));
        }
        let grid = [instance.grid[0] as usize, instance.grid[1] as usize, instance.grid[2] as usize];
        let counts = grid.map(|n| n.div_ceil(edge));
        Ok(BlockGrid { grid, counts, boxes: Box3::tiling(grid, counts) })
    }

    /// The block at `offset` from block `b`; `None` outside the room, or when it is `b` itself (a periodic axis with
    /// one block).
    fn neighbour(&self, b: usize, offset: [i64; 3], periodic: bool) -> Option<usize> {
        let at = [b % self.counts[0], b / self.counts[0] % self.counts[1], b / (self.counts[0] * self.counts[1])];
        let mut q = [0usize; 3];
        for a in 0..3 {
            let (x, n) = (at[a] as i64 + offset[a], self.counts[a] as i64);
            if !periodic && (x < 0 || x >= n) {
                return None;
            }
            q[a] = x.rem_euclid(n) as usize;
        }
        let w = q[0] + self.counts[0] * (q[1] + self.counts[1] * q[2]);
        (w != b).then_some(w)
    }
}

/// The offsets a cell's populations travel along: faces and edges.
fn directions() -> Vec<[i64; 3]> {
    let mut out = Vec::new();
    for z in -1..=1i64 {
        for y in -1..=1i64 {
            for x in -1..=1i64 {
                if (1..=2).contains(&(x.abs() + y.abs() + z.abs())) {
                    out.push([x, y, z]);
                }
            }
        }
    }
    out
}

/// The coupling graph of `instance` (the built-in `lbm` in three dimensions) with one unit per block of `blocks`.
/// See the module's description.
pub fn block_graph(instance: &ProblemInstance, blocks: &BlockGrid) -> Result<CouplingGraph, SplitError> {
    crate::lbm_digest::check(instance)?;
    let periodic = instance.boundary == Boundary::Periodic;
    let template = crate::template::equations::lbm();
    let f = &template.fields[0];
    let rate = Rational::ONE.checked_div(instance.dt).ok_or_else(|| SplitError::bad_input("dt", "1 / dt does not fit an exact 128-bit fraction"))?;
    let dirs = directions();
    let mut units = Vec::with_capacity(blocks.boxes.len());
    let mut couplings: Vec<Coupling> = Vec::new();
    let mut sends: Vec<Sends> = Vec::new();
    for (b, cells) in blocks.boxes.iter().enumerate() {
        let m = cells.n();
        // inputs of the block's cells: per direction the cells whose neighbour that way is in the room
        let mut inputs = 0u64;
        for d in &dirs {
            let along = |a: usize| {
                let outside = !periodic && ((d[a] < 0 && cells.lo[a] == 0) || (d[a] > 0 && cells.hi[a] == blocks.grid[a]));
                (m[a] - usize::from(outside)) as u64
            };
            // (a periodic axis of one cell reads itself, which is no input)
            if (0..3).all(|a| d[a] == 0 || blocks.grid[a] == 1) && periodic {
                continue;
            }
            inputs += along(0) * along(1) * along(2);
        }
        let n = cells.cells() as u64;
        // the block's middle, in metres (a cell's position is its grid point's, as in `template::instantiate`)
        let dx = instance.spacing.to_f64();
        let middle = |a: usize| instance.origin[a] + (cells.lo[a] + cells.hi[a] - 1) as f64 / 2.0 * dx;
        let mut unit = Unit::new(b as u64, 0, f.compute_base * n + f.compute_per_input * inputs, f.memory * n, rate);
        unit.pos = Some([middle(0), middle(1), middle(2)]);
        units.push(unit);
        // the cells by their place in the block, per axis: at the low side, at the high side, both (one cell), neither
        let sides = |a: usize| -> Vec<(bool, bool, u64)> {
            match m[a] {
                1 => vec![(true, true, 1)],
                2 => vec![(true, false, 1), (false, true, 1)],
                k => vec![(true, false, 1), (false, true, 1), (false, false, k as u64 - 2)],
            }
        };
        let mut by_readers: BTreeMap<Vec<u64>, u64> = BTreeMap::new();
        for x in sides(0) {
            for y in sides(1) {
                for z in sides(2) {
                    let at = [x, y, z];
                    let mut readers: Vec<u64> = dirs
                        .iter()
                        .filter(|d| (0..3).all(|a| d[a] == 0 || (d[a] < 0 && at[a].0) || (d[a] > 0 && at[a].1)))
                        .filter_map(|&d| blocks.neighbour(b, d, periodic).map(|w| w as u64))
                        .collect();
                    readers.sort_unstable();
                    readers.dedup();
                    if !readers.is_empty() {
                        *by_readers.entry(readers).or_insert(0) += x.2 * y.2 * z.2 * CELL_BYTES;
                    }
                }
            }
        }
        let mut to: BTreeMap<u64, u64> = BTreeMap::new();
        for (readers, bytes) in by_readers {
            for &w in &readers {
                *to.entry(w).or_insert(0) += bytes;
            }
            sends.push(Sends::of_units(b as u64, bytes, readers));
        }
        couplings.extend(to.into_iter().map(|(w, bytes)| Coupling::new(b as u64, w, Rational::ONE, Timescale::Seconds(instance.dt), f.kind, bytes)));
    }
    let mut field = Field::new(0, Reach::Finite { hops: 1 });
    field.form = f.form;
    field.conserved = f.conserved.clone();
    field.label = format!("{} in blocks", f.name);
    CouplingGraph::new(vec![field], units, couplings).and_then(|g| g.with_sends(sends)).map_err(SplitError::from)
}

/// The edge of a block, in cells, when none is given: a room of 448 x 320 x 160 cells has 5600 blocks of it.
pub const BLOCK_EDGE: usize = 16;

/// Splits the room in blocks of at most `edge` cells along every axis over `devices`, through the coupling graph and
/// the matcher like every other problem. Returns the blocks and the plan's parts; the plan's units are blocks.
#[cfg(feature = "std")]
pub fn plan_blocks(
    instance: &ProblemInstance,
    edge: usize,
    devices: &crate::device_map::DeviceMapInput,
    settings: &crate::matching::Settings,
    options: &crate::plan::PlanOptions,
) -> Result<(BlockGrid, crate::plan::Partitioned), SplitError> {
    let blocks = BlockGrid::new(instance, edge)?;
    let graph = block_graph(instance, &blocks)?;
    let check = crate::template::check_stability(&crate::template::equations::lbm(), instance, options.allow_unverified)?;
    let mut stability = crate::plan::Stability { status: if check.verified { "verified" } else { "unverified" }.into(), method: "explicit_step_limit".into(), evidence: Vec::new() };
    for e in &check.evidence {
        stability.evidence.push((format!("field {}: {}", e.field, e.quantity), e.value.text()));
        stability.evidence.push((format!("field {}: limit ({})", e.field, if e.above { "must be above" } else { "must not exceed" }), e.limit.text()));
    }
    let [x, y, z] = blocks.counts;
    let note = format!("a unit is a block of at most {edge} x {edge} x {edge} cells: {x} x {y} x {z} blocks for {} x {} x {} cells", blocks.grid[0], blocks.grid[1], blocks.grid[2]);
    let provenance = crate::plan::Provenance {
        template_sha256: Some(crate::template::equations::lbm().sha256_hex()),
        instance_sha256: Some(instance.sha256_hex()),
        notes: vec![note],
        stability,
        given_directly: false,
    };
    // (a description per part would list blocks as if they were cells)
    let options = crate::plan::PlanOptions { artifacts: false, ..options.clone() };
    let made = crate::plan::partition_graph(&graph, devices, settings, &provenance, &options)?;
    Ok((blocks, made))
}

/// Joins a part's blocks into larger boxes: along x, then rows along y, then sheets along z.
#[cfg(feature = "std")]
fn joined(mut boxes: Vec<Box3>) -> Vec<Box3> {
    for a in 0..3 {
        let others = [(1, 2), (0, 2), (0, 1)][a];
        boxes.sort_by_key(|b| (b.lo[others.0], b.hi[others.0], b.lo[others.1], b.hi[others.1], b.lo[a]));
        let mut out: Vec<Box3> = Vec::with_capacity(boxes.len());
        for b in boxes {
            match out.last_mut() {
                Some(l) if l.hi[a] == b.lo[a] && [others.0, others.1].iter().all(|&o| l.lo[o] == b.lo[o] && l.hi[o] == b.hi[o]) => l.hi[a] = b.hi[a],
                _ => out.push(b),
            }
        }
        boxes = out;
    }
    boxes
}

/// Runs the plan `made` of [`plan_blocks`] for `steps` steps: every part computes the cells of its blocks and receives
/// the border cells of the others. The digest is that of [`crate::lbm_digest::run_lbm_digest_single`], and
/// [`crate::lbm_digest::LbmDigest::traffic`] is what went from part to part in one step. `density` and `every` as there.
///
/// `E_PLAN_INVALID` when the plan's bytes per step between two parts are not those the run needs.
#[cfg(feature = "std")]
pub fn run_blocks(
    instance: &ProblemInstance,
    blocks: &BlockGrid,
    made: &crate::plan::Partitioned,
    density: &dyn Fn(usize) -> f64,
    steps: u64,
    every: u64,
) -> Result<crate::lbm_digest::LbmDigest, SplitError> {
    crate::formats::check_f64(&made.plan, "the run of a large lattice Boltzmann room")?;
    let table = made.plan.exchange_table(&made.demand)?;
    if table.part.len() != blocks.boxes.len() {
        return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", format!("the plan has {} units and the room {} blocks", table.part.len(), blocks.boxes.len())));
    }
    let (mut boxes, mut part) = (Vec::new(), Vec::new());
    for p in 0..table.parts {
        let mine = joined(blocks.boxes.iter().zip(&table.part).filter(|(_, &q)| q == p).map(|(b, _)| b.clone()).collect());
        part.extend(vec![p; mine.len()]);
        boxes.extend(mine);
    }
    let run = crate::lbm_digest::run_boxes(instance, density, &boxes, &part, steps, every)?;
    if steps > 0 {
        let mut planned: Vec<(usize, usize, u64)> = made.plan.expected_exchange(&made.demand, &table, 1).into_iter().map(|(_, from, to, bytes, _)| (from, to, bytes)).collect();
        planned.sort_unstable();
        if planned != run.traffic {
            let differs = planned.iter().find(|x| !run.traffic.contains(x)).or_else(|| run.traffic.iter().find(|x| !planned.contains(x)));
            return Err(SplitError::plan_invalid("REQ-EXC-2", "interfaces", format!("the plan's bytes per step are not what the run exchanged, for one {differs:?} (from, to, bytes)")));
        }
    }
    Ok(run)
}
