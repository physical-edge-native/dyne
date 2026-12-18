//! Where devices are, which devices their radios reach, and a split that follows the devices' places
//! (issue #486, first step; pena-meta `decisions/2026-12-18-dyne-structure-and-placement-goals.md`,
//! section 1).
//!
//! Under PENA the problem's space and the devices' space are one physical space. This module gives
//! the devices positions (metres, Z up, the frame of pena-meta's environment export contract), a
//! radio reach, the number of radio hops between two devices (through other devices when they are
//! out of reach of each other), a communication cost that grows with distance (bytes × hops), and
//! the default split of the problem's space: each point goes to the nearest device **in the same
//! zone**. A zone is a part of the space that walls separate (a room); a split by zones puts its cuts
//! on the walls, where the physics exchanges little or nothing.
//!
//! The reach and the hop model are placeholders until the radio is measured on hardware (#247):
//! a fixed reach in metres, no attenuation by walls, every hop the same cost.

use alloc::vec;
use alloc::vec::Vec;

/// Devices' positions and their radios' reach.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// Each device's position in metres (x, y, z; z up).
    pub positions: Vec<[f64; 3]>,
    /// Each device's zone (the room it stands in).
    pub zones: Vec<u32>,
    /// How far a radio reaches, in metres (a placeholder until measured, #247).
    pub reach_m: f64,
}

/// Straight-line distance between two points, in metres.
pub fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    libm::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2])
}

impl Placement {
    /// Number of devices.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether there are no devices.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Whether device `a`'s radio reaches device `b` directly.
    pub fn reaches(&self, a: usize, b: usize) -> bool {
        a != b && distance(self.positions[a], self.positions[b]) <= self.reach_m
    }

    /// Radio hops between every pair of devices (breadth-first over direct reach); `None` when no
    /// chain of devices connects them. `hops[a][a]` is `Some(0)`.
    pub fn hops(&self) -> Vec<Vec<Option<u32>>> {
        let n = self.len();
        let mut out = vec![vec![None; n]; n];
        for (s, row) in out.iter_mut().enumerate() {
            row[s] = Some(0);
            let mut frontier = vec![s];
            let mut h = 0;
            while !frontier.is_empty() {
                h += 1;
                let mut next = Vec::new();
                for &u in &frontier {
                    for (v, slot) in row.iter_mut().enumerate() {
                        if slot.is_none() && self.reaches(u, v) {
                            *slot = Some(h);
                            next.push(v);
                        }
                    }
                }
                frontier = next;
            }
        }
        out
    }

    /// The device each point goes to: the nearest device in the point's zone (ties to the lower
    /// index); the nearest device of any zone when its zone has none.
    pub fn assign(&self, points: &[[f64; 3]], point_zones: &[u32]) -> Vec<usize> {
        assert!(!self.is_empty(), "no devices");
        points
            .iter()
            .zip(point_zones)
            .map(|(p, z)| {
                let nearest = |same_zone: bool| {
                    (0..self.len())
                        .filter(|&d| !same_zone || self.zones[d] == *z)
                        .map(|d| (distance(*p, self.positions[d]), d))
                        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                        .map(|(_, d)| d)
                };
                nearest(true).or_else(|| nearest(false)).expect("at least one device")
            })
            .collect()
    }
}

/// Bytes sent per step between pairs of devices, summed with their hop counts: what one step costs
/// the radios. Unreachable pairs are counted in `unreachable_bytes`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RadioCost {
    /// Bytes sent per step over all pairs.
    pub bytes: u64,
    /// Bytes × hops: each hop sends the bytes again.
    pub byte_hops: u64,
    /// The most hops between two devices that exchange values: one step waits at least this long.
    pub max_hops: u32,
    /// Bytes between devices that no chain of devices connects.
    pub unreachable_bytes: u64,
}

/// The radio cost of `traffic[a][b]` bytes per step from device `a` to device `b`.
pub fn radio_cost(placement: &Placement, traffic: &[Vec<u64>]) -> RadioCost {
    let hops = placement.hops();
    let mut c = RadioCost::default();
    for (a, row) in traffic.iter().enumerate() {
        for (b, &bytes) in row.iter().enumerate() {
            if bytes == 0 || a == b {
                continue;
            }
            c.bytes += bytes;
            match hops[a][b] {
                Some(h) => {
                    c.byte_hops += bytes * h as u64;
                    c.max_hops = c.max_hops.max(h);
                }
                None => c.unreachable_bytes += bytes,
            }
        }
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(n: usize, gap: f64, reach: f64) -> Placement {
        Placement { positions: (0..n).map(|i| [i as f64 * gap, 0.0, 1.0]).collect(), zones: vec![0; n], reach_m: reach }
    }

    #[test]
    fn hops_along_a_line() {
        let p = line(5, 2.0, 2.5);
        let h = p.hops();
        assert_eq!(h[0][1], Some(1));
        assert_eq!(h[0][4], Some(4));
        assert_eq!(h[3][3], Some(0));
        let far = line(3, 3.0, 2.5).hops();
        assert_eq!(far[0][1], None);
    }

    #[test]
    fn cost_grows_with_distance() {
        let p = line(4, 2.0, 2.5);
        let mut t = vec![vec![0u64; 4]; 4];
        t[0][1] = 100;
        let near = radio_cost(&p, &t);
        let mut t2 = vec![vec![0u64; 4]; 4];
        t2[0][3] = 100;
        let far = radio_cost(&p, &t2);
        assert_eq!((near.bytes, near.byte_hops, near.max_hops), (100, 100, 1));
        assert_eq!((far.bytes, far.byte_hops, far.max_hops), (100, 300, 3));
    }

    #[test]
    fn assignment_stays_in_the_zone() {
        // Two rooms split by a wall at x = 3; the device at x = 2.9 is nearest to a point at x = 3.1,
        // but that point is in the other room.
        let p = Placement { positions: vec![[2.9, 0.0, 1.0], [5.0, 0.0, 1.0]], zones: vec![0, 1], reach_m: 10.0 };
        let a = p.assign(&[[3.1, 0.0, 1.0], [1.0, 0.0, 1.0]], &[1, 0]);
        assert_eq!(a, vec![1, 0]);
        // A zone without devices falls back to the nearest device.
        assert_eq!(p.assign(&[[3.1, 0.0, 1.0]], &[7]), vec![0]);
    }
}
