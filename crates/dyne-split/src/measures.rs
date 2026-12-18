//! Counted measures of a split besides bytes and memory (issue #472; design record
//! `docs/design/2026-12-18-structure-aware-split-measures.md`): the delay of one step in message hops (L) and the
//! reach of one device stopping (K). The other counted measures are elsewhere: computation and data by
//! [`crate::evaluate`], neighbours by `board::most_neighbours`, the fit to the boards' solver interface and the
//! configuration size by `board::board_configs` / `board::mlp_board_configs` (their refusals and their JSON).
//!
//! Both measures read only the problem's graph and the split, so they are exact and the same on every machine.
//!
//! - **Acyclic problems** (a network evaluated layer by layer): a value travels from the inputs to the outputs within
//!   one evaluation. L is the largest number of device boundaries on a path from an input to an output, and a device
//!   reaches an output when the output or anything it depends on is on that device.
//! - **Problems with cycles** (a field, a body's joints exchanging both ways): every value uses its inputs' values of
//!   the previous step. L is 1 when some vertex reads a value from another device and 0 otherwise, and a device
//!   reaches a vertex when the vertex is on it or reads one of its values in the next step.

use alloc::vec;
use alloc::vec::Vec;

use crate::{Problem, Split};

/// The vertices in an order where every vertex comes after its inputs, or `None` when the graph has a cycle.
fn topological(problem: &Problem) -> Option<Vec<usize>> {
    let n = problem.len();
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut pending: Vec<usize> = vec![0; n];
    for (v, ins) in problem.inputs.iter().enumerate() {
        pending[v] = ins.len();
        for &u in ins {
            users[u].push(v);
        }
    }
    let mut order: Vec<usize> = (0..n).filter(|&v| pending[v] == 0).collect();
    let mut i = 0;
    while i < order.len() {
        let v = order[i];
        for &w in &users[v] {
            pending[w] -= 1;
            if pending[w] == 0 {
                order.push(w);
            }
        }
        i += 1;
    }
    (order.len() == n).then_some(order)
}

/// L: the delay of one step in message hops (see the module's description).
pub fn delay_hops(problem: &Problem, split: &Split) -> usize {
    let cross = |v: usize, u: usize| usize::from(split.device[v] != split.device[u]);
    match topological(problem) {
        Some(order) => {
            let mut hops = vec![0usize; problem.len()];
            for v in order {
                hops[v] = problem.inputs[v].iter().map(|&u| hops[u] + cross(v, u)).max().unwrap_or(0);
            }
            hops.into_iter().max().unwrap_or(0)
        }
        None => usize::from((0..problem.len()).any(|v| problem.inputs[v].iter().any(|&u| cross(v, u) == 1))),
    }
}

/// K: for the device whose stopping reaches the most outputs, (that device, the share of outputs it reaches). The
/// outputs are the vertices nothing reads, for an acyclic problem, and every vertex otherwise.
pub fn reach(problem: &Problem, split: &Split) -> (usize, f64) {
    let n = problem.len();
    let devices = split.device.iter().max().map_or(0, |&d| d + 1);
    // per vertex, the set of devices it depends on (as a bit set over devices, in words of 64)
    let words = devices.div_ceil(64).max(1);
    let mut dep = vec![vec![0u64; words]; n];
    let set = |s: &mut Vec<u64>, d: usize| s[d / 64] |= 1 << (d % 64);
    let outputs: Vec<usize>;
    match topological(problem) {
        Some(order) => {
            for v in order {
                let mut s = vec![0u64; words];
                set(&mut s, split.device[v]);
                for &u in &problem.inputs[v] {
                    for (a, b) in s.iter_mut().zip(&dep[u]) {
                        *a |= *b;
                    }
                }
                dep[v] = s;
            }
            let mut read = vec![false; n];
            for ins in &problem.inputs {
                for &u in ins {
                    read[u] = true;
                }
            }
            outputs = (0..n).filter(|&v| !read[v]).collect();
        }
        None => {
            for v in 0..n {
                set(&mut dep[v], split.device[v]);
                for &u in &problem.inputs[v] {
                    let d = split.device[u];
                    set(&mut dep[v], d);
                }
            }
            outputs = (0..n).collect();
        }
    }
    let mut best = (0, 0.0);
    for d in 0..devices {
        let hit = outputs.iter().filter(|&&v| dep[v][d / 64] >> (d % 64) & 1 == 1).count();
        let share = hit as f64 / outputs.len().max(1) as f64;
        if share > best.1 {
            best = (d, share);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{grid, mlp, mlp_rows, Stencil};
    use crate::structure::mlp_layers;
    use crate::Vertex;

    #[test]
    fn a_network_crosses_one_boundary_per_layer_split() {
        let w = [4, 6, 6, 2];
        let p = mlp(&w);
        let one = Split { device: vec![0; p.len()] };
        assert_eq!(delay_hops(&p, &one), 0);
        assert_eq!(reach(&p, &one), (0, 1.0));
        // rows: every layer needs every device's rows, so each layer is one hop, and every device reaches every output
        let rows = mlp_rows(&w, 2, 0);
        assert_eq!(delay_hops(&p, &rows), 3);
        assert_eq!(reach(&p, &rows).1, 1.0);
        // three layers on three devices (inputs with the first): two hops, and every device still reaches the outputs
        let layers = mlp_layers(&w, 3);
        assert_eq!(delay_hops(&p, &layers), 2);
        assert_eq!(reach(&p, &layers).1, 1.0);
    }

    #[test]
    fn a_field_is_one_hop_and_a_block_reaches_its_neighbourhood() {
        let p = grid([8, 8], Stencil::Axis, Vertex { ops: 1.0, memory: 8, out_bytes: 8, raw_owner: None });
        // two halves (columns 0-3 and 4-7)
        let halves = Split { device: (0..64).map(|v| usize::from(v % 8 >= 4)).collect() };
        assert_eq!(delay_hops(&p, &halves), 1);
        // a half stopping reaches its 32 points and the 8 points of the other half next to it
        assert_eq!(reach(&p, &halves).1, 40.0 / 64.0);
        assert_eq!(delay_hops(&p, &Split { device: vec![0; 64] }), 0);
    }
}
