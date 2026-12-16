//! One call to split a problem, run it and check it bit for bit (issue #381).
//!
//! [`split_and_run`] puts the crate's pieces together in the order a new user needs them:
//!
//! 1. **choose a split** ([`Choice`]): a split you give, the best of several candidates by the cost model, or
//!    [`crate::partition::greedy`];
//! 2. **check it** against the hard constraints ([`crate::check`]: memory, deadline, power, raw data, links) and
//!    stop if it breaks one, unless [`Options::allow_violations`] is set;
//! 3. **run it**, one thread per device exchanging only messages ([`crate::threads::run_threads`]);
//! 4. **run the single-device reference** ([`crate::exec::run_single`]) and compare the two results bit for bit,
//!    and the bytes actually sent with the cost model's.
//!
//! The pieces stay public; this module only composes them. The costs in the [`Outcome`] come from the cost model
//! ([`crate::evaluate`]), not from timing the threads. They are only as good as the figures you give for the
//! vertices and devices.
//!
//! ```
//! use dyne_split::build::{chain, rectangles};
//! use dyne_split::exec::VertexModel;
//! use dyne_split::pipeline::{split_and_run, Choice, Options};
//! use dyne_split::{Device, Devices, Link, Vertex};
//!
//! // A 1D heat chain of 40 points with fixed ends.
//! struct Heat;
//! impl VertexModel for Heat {
//!     type State = f64;
//!     fn init(&self, v: usize) -> f64 { if v == 20 { 100.0 } else { 0.0 } }
//!     fn value(&self, _v: usize, s: &f64) -> f64 { *s }
//!     fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
//!         if v == 0 || v == 39 { return *u; }
//!         *u + 0.25 * (input(v - 1) - 2.0 * *u + input(v + 1))
//!     }
//! }
//!
//! let problem = chain(40, Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None });
//! let dev = Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
//! let devices = Devices {
//!     devices: vec![dev, dev],
//!     links: vec![Link { a: 0, b: 1, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 }],
//! };
//! let options = Options::new(Choice::Given(rectangles([40], [2])));
//! let out = split_and_run(&problem, &devices, &Heat, 100, &options).unwrap();
//! assert!(out.bit_exact && out.traffic_matches_model);
//! ```
//!
//! Needs the `std` feature (on by default).
//!
//! Written by an AI assistant (Claude Code), 2026-12-16.

use core::fmt;
use std::vec::Vec;

use crate::exec::{run_single, ExecError, Run, VertexModel};
use crate::partition::{greedy, GreedyOptions};
use crate::threads::run_threads;
use crate::{check, evaluate, Devices, Problem, Report, Split, Violation};

/// How [`split_and_run`] chooses the split.
#[derive(Clone, Debug)]
pub enum Choice {
    /// Use this split.
    Given(Split),
    /// The best of these candidates: first the ones that break no hard constraint, then the shortest step time
    /// by the cost model, then the fewest bytes per step, then the earliest in the list.
    Best(Vec<Split>),
    /// Grow one region per device and refine it ([`crate::partition::greedy`]); works on any problem graph.
    Greedy(GreedyOptions),
}

/// Options of [`split_and_run`].
#[derive(Clone, Debug)]
pub struct Options {
    /// How to choose the split.
    pub choice: Choice,
    /// The step deadline in seconds for [`crate::check`] (`f64::INFINITY`: none).
    pub deadline_s: f64,
    /// Run the split even if it breaks a hard constraint (the [`Outcome`] still lists them).
    pub allow_violations: bool,
}

impl Options {
    /// The given choice, no deadline, stop on a broken constraint.
    pub fn new(choice: Choice) -> Self {
        Options { choice, deadline_s: f64::INFINITY, allow_violations: false }
    }
}

/// What [`split_and_run`] found.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The split that was run.
    pub split: Split,
    /// Its costs per step by the cost model ([`crate::evaluate`]).
    pub report: Report,
    /// The hard constraints it breaks (empty unless [`Options::allow_violations`] was set).
    pub violations: Vec<Violation>,
    /// The run over the devices (one thread each).
    pub split_run: Run,
    /// The single-device reference run.
    pub single_run: Run,
    /// Every vertex's final value has the same bits in both runs.
    pub bit_exact: bool,
    /// The bytes sent between devices in every step equal the cost model's bytes per step.
    pub traffic_matches_model: bool,
}

/// Why [`split_and_run`] stopped.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// [`Choice::Best`] was given no candidates.
    NoCandidate,
    /// The chosen split breaks these hard constraints (set [`Options::allow_violations`] to run it anyway).
    Violations(Split, Vec<Violation>),
    /// A run failed: the split does not cover every vertex, or the model read a value that is not an input.
    Exec(ExecError),
}

impl From<ExecError> for Error {
    fn from(e: ExecError) -> Self {
        Error::Exec(e)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NoCandidate => write!(f, "no candidate split was given"),
            Error::Violations(_, v) => write!(f, "the split breaks {} hard constraint(s): {:?}", v.len(), v),
            Error::Exec(e) => write!(f, "the run failed: {e:?}"),
        }
    }
}

impl std::error::Error for Error {}

fn choose(problem: &Problem, devices: &Devices, choice: &Choice, deadline_s: f64) -> Result<Split, Error> {
    match choice {
        Choice::Given(s) => Ok(s.clone()),
        Choice::Greedy(opt) => Ok(greedy(problem, devices, *opt)),
        Choice::Best(cands) => {
            let mut best: Option<(bool, f64, u64, &Split)> = None;
            for s in cands {
                let broken = !check(problem, devices, s, deadline_s).is_empty();
                // a malformed split cannot be evaluated: rank it last
                let (step_s, bytes) = if s.device.len() == problem.len()
                    && s.device.iter().all(|&d| d < devices.devices.len())
                {
                    let r = evaluate(problem, devices, s);
                    (r.step_s, r.bytes)
                } else {
                    (f64::INFINITY, u64::MAX)
                };
                let better = match best {
                    None => true,
                    // strictly better only, so the earliest candidate wins ties
                    Some((b_broken, b_step, b_bytes, _)) => (broken, step_s, bytes) < (b_broken, b_step, b_bytes),
                };
                if better {
                    best = Some((broken, step_s, bytes, s));
                }
            }
            best.map(|b| b.3.clone()).ok_or(Error::NoCandidate)
        }
    }
}

/// Chooses a split of `problem` over `devices`, checks it, runs `model` on it for `steps` steps (one thread per
/// device) and on one device, and compares the two bit for bit. See the module documentation.
pub fn split_and_run<M>(problem: &Problem, devices: &Devices, model: &M, steps: u64, options: &Options) -> Result<Outcome, Error>
where
    M: VertexModel + Sync,
    M::State: Send,
{
    let split = choose(problem, devices, &options.choice, options.deadline_s)?;
    let violations = check(problem, devices, &split, options.deadline_s);
    if violations.contains(&Violation::Malformed) {
        return Err(Error::Exec(ExecError::Malformed));
    }
    if !violations.is_empty() && !options.allow_violations {
        return Err(Error::Violations(split, violations));
    }
    let report = evaluate(problem, devices, &split);
    let split_run = run_threads(problem, &split, model, steps)?;
    let single_run = run_single(problem, model, steps)?;
    let bit_exact = split_run.values.len() == single_run.values.len()
        && split_run.values.iter().zip(&single_run.values).all(|(a, b)| a.to_bits() == b.to_bits());
    let traffic_matches_model = split_run.bytes_per_step.iter().all(|&b| b == report.bytes);
    Ok(Outcome { split, report, violations, split_run, single_run, bit_exact, traffic_matches_model })
}

impl Outcome {
    /// Vertices per device, in device order.
    pub fn vertices_per_device(&self) -> Vec<usize> {
        let nd = self.report.devices.len();
        let mut n = std::vec![0usize; nd];
        for &d in &self.split.device {
            n[d] += 1;
        }
        n
    }
}

impl fmt::Display for Outcome {
    /// A short summary: the split, its modelled costs, and the verdicts.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "vertices per device: {:?}", self.vertices_per_device())?;
        writeln!(
            f,
            "cost model, per step: {:.3} ms, {} bytes between devices, {:.3e} J",
            self.report.step_s * 1e3,
            self.report.bytes,
            self.report.joules
        )?;
        for (d, c) in self.report.devices.iter().enumerate() {
            writeln!(
                f,
                "  device {d}: compute {:.3} ms, receive {:.3} ms, sends {} B, receives {} B",
                c.compute_s * 1e3,
                c.receive_s * 1e3,
                c.bytes_out,
                c.bytes_in
            )?;
        }
        if !self.violations.is_empty() {
            writeln!(f, "broken constraints (run anyway): {:?}", self.violations)?;
        }
        writeln!(f, "bytes sent match the cost model: {}", if self.traffic_matches_model { "yes" } else { "no" })?;
        write!(f, "bit-exact with the single-device run: {}", if self.bit_exact { "yes" } else { "no" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{chain, rectangles};
    use crate::{Device, Link, Vertex};

    struct Heat;
    impl VertexModel for Heat {
        type State = f64;
        fn init(&self, v: usize) -> f64 {
            if (10..14).contains(&v) {
                100.0
            } else {
                0.0
            }
        }
        fn value(&self, _v: usize, s: &f64) -> f64 {
            *s
        }
        fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
            if v == 0 || v == 29 {
                return *u;
            }
            *u + 0.25 * (input(v - 1) - 2.0 * *u + input(v + 1))
        }
    }

    fn devices(speeds: &[f64], memory: u64) -> Devices {
        let mut d = Devices::default();
        for &s in speeds {
            d.devices.push(Device { ops_per_s: s, memory, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
        }
        for a in 0..speeds.len() {
            for b in a + 1..speeds.len() {
                d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        d
    }

    fn problem() -> Problem {
        chain(30, Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None })
    }

    fn split_of(counts: &[usize]) -> Split {
        let mut device = Vec::new();
        for (d, &c) in counts.iter().enumerate() {
            device.extend(core::iter::repeat_n(d, c));
        }
        Split { device }
    }

    #[test]
    fn every_choice_runs_bit_exact() {
        let (p, d) = (problem(), devices(&[1e6, 1e6, 4e6], 1 << 20));
        for choice in [
            Choice::Given(rectangles([30], [3])),
            Choice::Greedy(GreedyOptions::default()),
            Choice::Best(std::vec![rectangles([30], [3]), split_of(&[5, 5, 20])]),
        ] {
            let out = split_and_run(&p, &d, &Heat, 50, &Options::new(choice)).unwrap();
            assert!(out.bit_exact && out.traffic_matches_model, "{out}");
            assert_eq!(out.split_run.values.len(), 30);
        }
    }

    #[test]
    fn best_prefers_the_shorter_step() {
        // device 2 is four times faster: giving it more points shortens the step
        let (p, d) = (problem(), devices(&[1e6, 1e6, 4e6], 1 << 20));
        let even = rectangles([30], [3]);
        let weighted = split_of(&[5, 5, 20]);
        let out = split_and_run(&p, &d, &Heat, 5, &Options::new(Choice::Best(std::vec![even, weighted.clone()]))).unwrap();
        assert_eq!(out.split, weighted);
        assert_eq!(out.vertices_per_device(), std::vec![5, 5, 20]);
    }

    #[test]
    fn a_broken_constraint_stops_unless_allowed() {
        // 16 bytes per vertex, 100 bytes per device: ten vertices do not fit
        let (p, d) = (problem(), devices(&[1e6, 1e6, 1e6], 100));
        let choice = Choice::Given(rectangles([30], [3]));
        match split_and_run(&p, &d, &Heat, 5, &Options::new(choice.clone())) {
            Err(Error::Violations(_, v)) => assert!(matches!(v[0], Violation::Memory { .. }), "{v:?}"),
            other => panic!("expected a memory violation, got {other:?}"),
        }
        let mut opt = Options::new(choice);
        opt.allow_violations = true;
        let out = split_and_run(&p, &d, &Heat, 5, &opt).unwrap();
        assert!(out.bit_exact && !out.violations.is_empty());
    }

    #[test]
    fn errors_are_reported() {
        let (p, d) = (problem(), devices(&[1e6, 1e6], 1 << 20));
        assert_eq!(split_and_run(&p, &d, &Heat, 1, &Options::new(Choice::Best(Vec::new()))).unwrap_err(), Error::NoCandidate);
        let short = Split { device: std::vec![0; 10] };
        assert_eq!(
            split_and_run(&p, &d, &Heat, 1, &Options::new(Choice::Given(short))).unwrap_err(),
            Error::Exec(ExecError::Malformed)
        );
    }
}
