//! G1 condition P4, step 1 (issue #537): the coarse room's airflow (32 x 16 x 12 cells, the design
//! record's board size) stepped with the boards' border exchange. Each region sends only the populations
//! that stream into its neighbours. The exchange goes in phases through face neighbours only, and
//! messages carry at most 170 values. The result is compared bit for bit with the run on one region,
//! and the traffic is set against the shell exchange that `flow3d::step_region` uses.
//!
//! Native only: the boards' WebAssembly solver and the simulated boards come next (#537's follow-ups).
//!
//! Written by an AI assistant (Claude Code), 2026-12-26.

use dyne_native::flow3d::{self, regions, Flow3dProblem, Q};
use dyne_native::flow3d_push::{run, shell_exchange, Plan, MAX_LINKS, MAX_LINK_VALUES};
use sha2::{Digest, Sha256};

const N: [usize; 3] = [32, 16, 12];
const STEPS: u64 = 60;

fn digest(f: &[f64]) -> String {
    let mut h = Sha256::new();
    for v in f {
        h.update(v.to_le_bytes());
    }
    h.finalize()
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn main() {
    let problem = Flow3dProblem::room(N, 0.8, 0.04);
    let single = flow3d::run(&problem, &regions(N, [1, 1, 1]), STEPS, &|_| vec![0]);
    println!("G1 P4 step 1: the boards' border exchange for the airflow, native (issue #537)");
    println!(
        "room {}x{}x{} cells, {STEPS} steps; one region: SHA-256 {}...; limits: {MAX_LINKS} neighbours, {MAX_LINK_VALUES} values per message",
        N[0], N[1], N[2], digest(&single)
    );
    println!(
        "split | regions | most neighbours, shell -> pushed | values received by a region, most, shell -> pushed | messages/step, all | messages/step, most from one region | largest message | state per region, largest | bit-exact"
    );
    let mut all = true;
    for parts in [[2, 2, 1], [4, 2, 1], [4, 4, 1], [8, 2, 1]] {
        let plan = Plan::new(&problem, parts);
        let (got, t) = run(&problem, &plan, STEPS);
        let same = got
            .iter()
            .zip(&single)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        all &= same;
        let m = plan.regions.len();
        let shell: Vec<(usize, usize)> =
            (0..m).map(|j| shell_exchange(&problem, &plan, j)).collect();
        let pushed_in = (0..m).map(|j| plan.needs[j].len()).max().unwrap_or(0);
        let shell_in = shell.iter().map(|s| s.0).max().unwrap_or(0);
        let shell_nb = shell.iter().map(|s| s.1).max().unwrap_or(0);
        let push_nb = (0..m).map(|j| plan.neighbours(j).len()).max().unwrap_or(0);
        let state = plan
            .regions
            .iter()
            .map(|r| r.len() * Q * 8 * 2)
            .max()
            .unwrap_or(0);
        println!(
            "{}x{}x{} | {m} | {shell_nb} -> {push_nb} | {shell_in} -> {pushed_in} | {} | {} | {} | {state} bytes | {}",
            parts[0],
            parts[1],
            parts[2],
            plan.links.iter().map(|l| l.messages()).sum::<usize>(),
            t.messages_sent.iter().max().unwrap_or(&0),
            t.largest_message,
            if same { "yes" } else { "no" }
        );
    }
    println!(
        "every split bit-exact against one region: {}",
        if all { "yes" } else { "no" }
    );
    println!(
        "values received count each value once at its final receiver (values passed on to a diagonal neighbour are in the messages); state per region is two copies of 19 f64 per cell, without the received values and the program"
    );
}
