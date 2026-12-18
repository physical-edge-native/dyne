//! Sharing with a central machine in the split decision (issue #473): the three ways to place a problem when a
//! central computer (a PC with a GPU, at home or in the cloud) sits next to the devices.
//!
//! - **all central**: every vertex on the central device, except the sensor readings, which exist on the device that
//!   measures them and are sent to the central device each step;
//! - **all edge**: a split over the devices only;
//! - **shared**: the vertices the caller marks stay where the edge split puts them, the rest go to the central device.
//!
//! [`crate::check`] then decides what is allowed: memory, links, and the raw-data rules. A reading owned by a domain
//! ([`crate::Vertex::raw_owner`]) may not be sent to a device of another domain, so sending readings to a cloud
//! computer is refused while a home PC in the owner's domain may take them. [`crate::pipeline::Choice::Best`] over the
//! three candidates picks the fastest that breaks no constraint: "evaluate and choose" among these three. It is not a
//! search over every placement. PENA keeps a central computer for what it is good at (the 2026-11-16 decision, the
//! central-load design record `docs/design/2026-12-02-central-load.md`, issue #246); this makes that a choice the
//! cost model and the constraints can weigh.

use alloc::vec::Vec;

use crate::{Problem, Split};

/// The three candidates of a central device next to the edge devices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CentralEdge {
    /// Every vertex on the central device, except the vertices holding raw data, which stay where `all_edge` puts them.
    pub all_central: Split,
    /// The edge split as given.
    pub all_edge: Split,
    /// The vertices `on_edge` marks where `all_edge` puts them, the others on the central device; vertices holding raw
    /// data always stay on the edge.
    pub shared: Split,
}

impl CentralEdge {
    /// The candidates for `problem`, with the central device `central`, the edge split `all_edge` (over the other
    /// devices) and the vertices to keep on the edge in the shared candidate.
    pub fn new(problem: &Problem, central: usize, all_edge: Split, on_edge: impl Fn(usize) -> bool) -> Self {
        assert_eq!(all_edge.device.len(), problem.len(), "the edge split covers every vertex");
        let raw = |v: usize| problem.vertices[v].raw_owner.is_some();
        let pick = |keep: &dyn Fn(usize) -> bool| Split {
            device: (0..problem.len()).map(|v| if keep(v) { all_edge.device[v] } else { central }).collect::<Vec<_>>(),
        };
        let all_central = pick(&raw);
        let shared = pick(&|v| raw(v) || on_edge(v));
        CentralEdge { all_central, all_edge, shared }
    }

    /// The three candidates in the order all central, all edge, shared (for [`crate::pipeline::Choice::Best`]).
    pub fn candidates(&self) -> Vec<Split> {
        alloc::vec![self.all_central.clone(), self.all_edge.clone(), self.shared.clone()]
    }

    /// The names of [`Self::candidates`], in the same order.
    pub const NAMES: [&'static str; 3] = ["all central", "all edge", "shared"];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{check, Device, Devices, Link, Vertex, Violation};

    fn devices(central_domain: u32) -> Devices {
        let edge = Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 1, central: false };
        let pc = Device { ops_per_s: 1e11, domain: central_domain, central: true, ..edge };
        let mut d = Devices { devices: alloc::vec![edge, edge, pc], links: Vec::new() };
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
        d
    }

    /// A reading (raw, owned by domain 1) on each edge device, and two vertices computed from both.
    fn problem() -> Problem {
        let mut p = Problem::default();
        let reading = Vertex { ops: 0.0, memory: 8, out_bytes: 8, raw_owner: Some(1) };
        let work = Vertex { ops: 1e4, memory: 8, out_bytes: 8, raw_owner: None };
        let (r0, r1) = (p.add(reading), p.add(reading));
        let (a, b) = (p.add(work), p.add(work));
        p.need(a, r0);
        p.need(a, r1);
        p.need(b, a);
        p
    }

    #[test]
    fn candidates_keep_readings_on_the_edge() {
        let p = problem();
        let edge = Split { device: alloc::vec![0, 1, 0, 1] };
        let c = CentralEdge::new(&p, 2, edge.clone(), |v| v == 2);
        assert_eq!(c.all_central.device, [0, 1, 2, 2]);
        assert_eq!(c.all_edge, edge);
        assert_eq!(c.shared.device, [0, 1, 0, 2]);
    }

    #[test]
    fn readings_may_go_to_a_home_pc_but_not_to_the_cloud() {
        let p = problem();
        let c = CentralEdge::new(&p, 2, Split { device: alloc::vec![0, 1, 0, 1] }, |v| v == 2);
        // a home PC in the owner's domain may take the readings
        assert!(check(&p, &devices(1), &c.all_central, f64::INFINITY).is_empty());
        // a cloud computer in another domain may not
        let v = check(&p, &devices(2), &c.all_central, f64::INFINITY);
        assert!(v.iter().any(|x| matches!(x, Violation::RawSent { device: 2, .. })));
        // shared: the readings are combined on the edge, only the result goes to the cloud
        assert!(check(&p, &devices(2), &c.shared, f64::INFINITY).is_empty());
    }
}
