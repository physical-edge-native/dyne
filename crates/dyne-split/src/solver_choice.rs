//! Classical or learned solver per region, as part of the split decision (issue #474).
//!
//! Each region of a split may run one of several solvers: the classical update, or a learned one (a trained model
//! of the same equation). The error bound of the mixed chain (`theory/guarantee/residual_bound.py`, #159; 2D and 3D
//! in #197) says, for the heat equation with the explicit update stable (`||Phi||_inf <= 1`):
//!
//! ```text
//! ||u_n - v_n||_inf <= ||u_0 - v_0||_inf + sum_{k<n} ||rho_k||_inf <= n * max over learned regions of delta_r
//! ```
//!
//! where `delta_r` bounds region `r`'s per-step defect. The norm is the maximum over points, so the regions do not
//! add up: a region may use a learned solver when `n * delta_r <= target`, independently of the others. Among the
//! options each region is allowed, [`choose`] takes the one the cost model finds fastest (then the cheapest in
//! energy), region by region, and reports the bound. One time step holds for the whole split: the classical points
//! set it (`r <= 1/(2d)`), which the caller ensures when it gives the options.

use alloc::string::String;
use alloc::vec::Vec;

use crate::{evaluate, Devices, Problem, Report, Split};

/// One solver a region may run.
#[derive(Clone, Debug, PartialEq)]
pub struct SolverOption {
    pub name: String,
    /// Operations and memory per vertex of the region with this solver.
    pub ops_per_vertex: f64,
    pub memory_per_vertex: u64,
    /// The largest one-step defect it leaves (0 for the classical update, which is the reference).
    pub defect_per_step: f64,
    /// Whether it needs a device with at least this many operations per second (a GPU-class device), or `None`.
    pub needs_ops_per_s: Option<f64>,
}

/// What [`choose`] decided.
#[derive(Clone, Debug, PartialEq)]
pub struct SolverChoice {
    /// The option index per region (`None` when no option is allowed: the region keeps its vertices' figures).
    pub option: Vec<Option<usize>>,
    /// `steps * max defect` over the chosen options: the bound on the distance from the classical solution.
    pub bound: f64,
    /// Per region, the options refused, with the reason: `"accuracy"` or `"device"`.
    pub refused: Vec<Vec<(usize, &'static str)>>,
    /// The cost model's report for the problem with the chosen options.
    pub report: Report,
}

/// `problem` with region `r`'s vertices set to `options[r][choice[r]]`.
fn apply(problem: &Problem, regions: &[usize], options: &[Vec<SolverOption>], choice: &[Option<usize>]) -> Problem {
    let mut p = problem.clone();
    for (v, &r) in regions.iter().enumerate() {
        if let Some(k) = choice[r] {
            p.vertices[v].ops = options[r][k].ops_per_vertex;
            p.vertices[v].memory = options[r][k].memory_per_vertex;
        }
    }
    p
}

/// Chooses a solver for every region: `regions[v]` is vertex `v`'s region, `options[r]` the solvers region `r` may
/// run. An option is refused when `steps * defect_per_step > target` (accuracy) or when the region's device is
/// slower than it needs (device). Among the rest, each region in turn takes the option that gives the shortest step
/// by the cost model, then the least energy, then the earliest in its list.
pub fn choose(
    problem: &Problem,
    split: &Split,
    devices: &Devices,
    regions: &[usize],
    options: &[Vec<SolverOption>],
    steps: u64,
    target: f64,
) -> SolverChoice {
    assert_eq!(regions.len(), problem.len(), "one region per vertex");
    let n_regions = options.len();
    // the device of each region (its first vertex's)
    let device_of: Vec<usize> = (0..n_regions)
        .map(|r| regions.iter().position(|&x| x == r).map_or(0, |v| split.device[v]))
        .collect();
    let mut refused = alloc::vec![Vec::new(); n_regions];
    let mut allowed: Vec<Vec<usize>> = alloc::vec![Vec::new(); n_regions];
    for r in 0..n_regions {
        for (k, o) in options[r].iter().enumerate() {
            if steps as f64 * o.defect_per_step > target {
                refused[r].push((k, "accuracy"));
            } else if o.needs_ops_per_s.is_some_and(|need| devices.devices[device_of[r]].ops_per_s < need) {
                refused[r].push((k, "device"));
            } else {
                allowed[r].push(k);
            }
        }
    }
    let mut choice: Vec<Option<usize>> = allowed.iter().map(|a| a.first().copied()).collect();
    for r in 0..n_regions {
        let mut best: Option<(f64, f64, usize)> = None;
        for &k in &allowed[r] {
            let mut c = choice.clone();
            c[r] = Some(k);
            let rep = evaluate(&apply(problem, regions, options, &c), devices, split);
            let better = match best {
                None => true,
                Some((t, j, _)) => rep.step_s < t || (rep.step_s == t && rep.joules < j),
            };
            if better {
                best = Some((rep.step_s, rep.joules, k));
            }
        }
        if let Some((_, _, k)) = best {
            choice[r] = Some(k);
        }
    }
    let bound = choice
        .iter()
        .enumerate()
        .filter_map(|(r, c)| c.map(|k| options[r][k].defect_per_step))
        .fold(0.0, f64::max)
        * steps as f64;
    let report = evaluate(&apply(problem, regions, options, &choice), devices, split);
    SolverChoice { option: choice, bound, refused, report }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, Link, Vertex};
    use alloc::string::ToString;

    fn chain(n: usize, d: usize) -> (Problem, Split, Vec<usize>) {
        let mut p = Problem::default();
        for _ in 0..n {
            p.add(Vertex { ops: 5.0, memory: 16, out_bytes: 8, raw_owner: None });
        }
        for v in 1..n {
            p.need(v, v - 1);
            p.need(v - 1, v);
        }
        let device: Vec<usize> = (0..n).map(|v| v * d / n).collect();
        (p, Split { device: device.clone() }, device)
    }

    fn devices(fast: &[usize], d: usize) -> Devices {
        let slow = Device { ops_per_s: 1e6, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
        let mut ds = Devices { devices: alloc::vec![slow; d], links: Vec::new() };
        for &f in fast {
            ds.devices[f].ops_per_s = 1e9;
        }
        for a in 0..d - 1 {
            ds.links.push(Link { a, b: a + 1, bytes_per_s: 1e6, latency_s: 1e-4, loss: 0.0, joules_per_bit: 1e-9 });
        }
        ds
    }

    fn opts() -> Vec<SolverOption> {
        alloc::vec![
            SolverOption { name: "classical".to_string(), ops_per_vertex: 50.0, memory_per_vertex: 16, defect_per_step: 0.0, needs_ops_per_s: None },
            SolverOption { name: "learned".to_string(), ops_per_vertex: 5.0, memory_per_vertex: 64, defect_per_step: 1e-5, needs_ops_per_s: Some(1e8) },
        ]
    }

    #[test]
    fn accuracy_and_device_decide_what_is_allowed() {
        let (p, s, regions) = chain(40, 4);
        let ds = devices(&[1, 3], 4);
        let options = alloc::vec![opts(); 4];
        // strict target: learned refused everywhere for accuracy
        let c = choose(&p, &s, &ds, &regions, &options, 100, 1e-4);
        assert_eq!(c.option, [Some(0); 4]);
        assert_eq!(c.bound, 0.0);
        assert!(c.refused.iter().all(|r| r.contains(&(1, "accuracy"))));
        // looser target: learned allowed on the fast devices only, and chosen there (fewer operations)
        let c = choose(&p, &s, &ds, &regions, &options, 100, 1e-2);
        assert_eq!(c.option, [Some(0), Some(1), Some(0), Some(1)]);
        assert_eq!(c.refused[0], [(1, "device")]);
        assert!((c.bound - 1e-3).abs() < 1e-15);
    }
}
