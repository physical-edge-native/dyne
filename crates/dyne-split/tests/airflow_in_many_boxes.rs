//! The airflow over a grid of more than a million cells in 32 boxes: the digest of one device, and the one it had.
//!
//! The other tests of this run have a few hundred cells and at most ten boxes. What goes wrong only with large numbers, a
//! cell's number that no longer fits or a box that is left out, needs a large grid.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

use dyne_split::lbm_digest::{run_lbm_digest, run_lbm_digest_single, Box3};
use dyne_split::rational::Rational;
use dyne_split::template::ProblemInstance;

const GRID: [usize; 3] = [130, 97, 86];

#[test]
fn a_million_cells_in_thirty_two_boxes_have_the_digest_of_one_device() {
    assert!(GRID.iter().product::<usize>() > 1 << 20);
    let one = Rational::new(1, 1).unwrap();
    let inst = ProblemInstance::new(&GRID.map(|n| n as u32), one, one).with("tau", Rational::new(4, 5).unwrap());
    // no two cells of a row, a column or a box alike
    let density = |c: usize| 1.0 + 0.03 * ((c % 9973) as f64 / 9973.0) + 0.01 * ((c >> 16) as f64 / 17.0);
    let single = run_lbm_digest_single(&inst, &density, 3, 1).unwrap();
    let boxes = Box3::tiling(GRID, [4, 4, 2]);
    assert_eq!(boxes.len(), 32);
    let split = run_lbm_digest(&inst, &density, &boxes, 3, 1).unwrap();
    assert_eq!((&split.every, &split.sha256), (&single.every, &single.sha256));
    // every box sends to the boxes at its sides and edges, and to no other
    let touching = |a: &Box3, b: &Box3| {
        let apart: Vec<bool> = (0..3).map(|k| a.hi[k] < b.lo[k] || b.hi[k] < a.lo[k]).collect();
        let beside = (0..3).filter(|&k| a.hi[k] == b.lo[k] || b.hi[k] == a.lo[k]).count();
        !apart.contains(&true) && (1..=2).contains(&beside)
    };
    let pairs: Vec<(usize, usize)> = (0..32).flat_map(|a| (0..32).map(move |b| (a, b))).filter(|&(a, b)| a != b && touching(&boxes[a], &boxes[b])).collect();
    assert_eq!(split.traffic.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), pairs);
    assert_eq!(single.sha256, PINNED, "the result itself has changed");
}

/// The digest at commit a8b087d0.
const PINNED: &str = "dc13bc2c40aa4f7043f67bf10d1e4c4e5d26d51ef5341675ce7113616e495f26";
