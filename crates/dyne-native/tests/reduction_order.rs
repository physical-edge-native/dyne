//! Where bit-exactness breaks, and how Dyne keeps it (issue #327; docs/2026-12-12-bit-exact-conditions.md).
//!
//! A global quantity (here the sum of the field, as a total energy or a mean would need) depends on the order of the
//! additions, because floating-point addition is not associative. Summing each block first and then adding the
//! block sums, as a reduction across devices would, gives different bits for different splits. Gathering the values
//! by global index and summing them in that fixed order gives the same bits for every split. Dyne's step has no
//! global reduction; any future one must use a fixed order.

use dyne_native::decomp::Decomposition;
use dyne_native::patch::run_single;
use dyne_native::wave2d::{Initial, Outer, Wave2dPatch, Wave2dProblem, MIN_POINTS};

/// A wave field after some steps: 41 × 41 points, a Gaussian bump, fixed edges.
fn field() -> Vec<f64> {
    let p = Wave2dProblem {
        points: [41, 41],
        h: 1.0 / 40.0,
        c: 1.0,
        dt: 0.0125,
        initial: Initial::Gauss { x0: 0.3, y0: 0.6, sigma: 0.06, amp: 1.0 },
        outer: [Outer::Fixed(0.0); 4],
    };
    let d = Decomposition::whole(p.points, MIN_POINTS).unwrap();
    let mut s = Wave2dPatch::new(&p, &d.blocks[0]).unwrap();
    run_single(&mut s, 150).unwrap()
}

/// Sum of each block in its own row order, then the block sums in block order: what a reduction tree over the
/// devices computes.
fn sum_by_blocks(u: &[f64], parts: [usize; 2]) -> f64 {
    let d = Decomposition::new([41, 41], parts, MIN_POINTS).unwrap();
    let mut total = 0.0;
    for b in &d.blocks {
        let mut part = 0.0;
        for j in 0..b.size[1] {
            for i in 0..b.size[0] {
                part += u[(b.origin[1] + j) * 41 + (b.origin[0] + i)];
            }
        }
        total += part;
    }
    total
}

/// The values gathered by global index from the blocks, then summed in global row-major order.
fn sum_gathered(u: &[f64], parts: [usize; 2]) -> f64 {
    let d = Decomposition::new([41, 41], parts, MIN_POINTS).unwrap();
    let mut g = vec![f64::NAN; u.len()];
    for b in &d.blocks {
        for j in 0..b.size[1] {
            for i in 0..b.size[0] {
                let k = (b.origin[1] + j) * 41 + (b.origin[0] + i);
                g[k] = u[k];
            }
        }
    }
    g.iter().fold(0.0, |s, v| s + v)
}

#[test]
fn a_reduction_by_blocks_depends_on_the_split() {
    let u = field();
    let whole = u.iter().fold(0.0, |s, v| s + v);
    let splits = [[1, 1], [2, 2], [3, 5], [4, 4], [8, 8]];
    let by_blocks: Vec<u64> = splits.iter().map(|&p| sum_by_blocks(&u, p).to_bits()).collect();
    // one block is the whole field in the same order
    assert_eq!(by_blocks[0], whole.to_bits());
    // at least one split changes the bits of the sum
    assert!(by_blocks.iter().any(|&b| b != whole.to_bits()), "expected a split to change the sum's bits: {by_blocks:x?}");
    // the values are close; only the last bits differ
    for &p in &splits {
        assert!((sum_by_blocks(&u, p) - whole).abs() <= 1e-12 * whole.abs().max(1.0));
    }
}

#[test]
fn a_reduction_in_a_fixed_global_order_does_not() {
    let u = field();
    let whole = u.iter().fold(0.0, |s, v| s + v);
    for p in [[1, 1], [2, 2], [3, 5], [4, 4], [8, 8]] {
        assert_eq!(sum_gathered(&u, p).to_bits(), whole.to_bits(), "split {p:?}");
    }
}
