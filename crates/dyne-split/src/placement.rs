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

/// The log-distance path-loss model that turns received signal strength into distance (issue #486, step 6):
/// `rssi = p0 − 10 · n · log10(d / 1 m)`. **Placeholders** until the radio is measured (#247):
/// [`PathLoss::placeholder`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathLoss {
    /// Received strength at 1 m, in dBm.
    pub p0_dbm: f64,
    /// Path-loss exponent (2 in free space, larger indoors).
    pub exponent: f64,
}

impl PathLoss {
    /// **Placeholders, not measurements**: −40 dBm at 1 m, exponent 2.5 (a typical indoor value).
    pub fn placeholder() -> Self {
        PathLoss { p0_dbm: -40.0, exponent: 2.5 }
    }

    /// The distance, in metres, that a received strength `rssi_dbm` means under the model.
    pub fn distance(&self, rssi_dbm: f64) -> f64 {
        libm::pow(10.0, (self.p0_dbm - rssi_dbm) / (10.0 * self.exponent))
    }

    /// The received strength, in dBm, at `d` metres under the model.
    pub fn rssi(&self, d: f64) -> f64 {
        self.p0_dbm - 10.0 * self.exponent * libm::log10(d)
    }
}

/// Estimate the positions of devices from the signal strengths they receive from anchors, devices whose positions are
/// known (injected from a PC). `rssi[u][a]` is device `u`'s received strength from anchor `a` in dBm, or `None` when
/// it is not heard. Each device's position is the least-squares fit of its distances to the anchors it hears
/// (Gauss–Newton, a fixed 50 iterations from the centroid of those anchors, so the result is deterministic); a device
/// that hears fewer than three anchors gets `None`. `z` is kept at the anchors' mean height (devices on a floor
/// plan); the fit is in x and y.
pub fn positions_from_rssi(anchors: &[[f64; 3]], rssi: &[Vec<Option<f64>>], model: PathLoss) -> Vec<Option<[f64; 3]>> {
    rssi.iter()
        .map(|row| {
            let heard: Vec<([f64; 3], f64)> = row
                .iter()
                .zip(anchors)
                .filter_map(|(r, a)| r.map(|v| (*a, model.distance(v))))
                .collect();
            if heard.len() < 3 {
                return None;
            }
            let k = heard.len() as f64;
            let mut p = [0.0; 3];
            for (a, _) in &heard {
                for i in 0..3 {
                    p[i] += a[i];
                }
            }
            for v in p.iter_mut() {
                *v /= k;
            }
            for _ in 0..50 {
                // normal equations of the 2-parameter fit: J^T J dp = −J^T r
                let (mut a11, mut a12, mut a22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for (a, d) in &heard {
                    let (dx, dy, dz) = (p[0] - a[0], p[1] - a[1], p[2] - a[2]);
                    let dist = libm::sqrt((dx * dx + dy * dy) + dz * dz);
                    if dist == 0.0 {
                        continue;
                    }
                    let (jx, jy) = (dx / dist, dy / dist);
                    let r = dist - d;
                    a11 += jx * jx;
                    a12 += jx * jy;
                    a22 += jy * jy;
                    b1 -= jx * r;
                    b2 -= jy * r;
                }
                let det = a11 * a22 - a12 * a12;
                if det.abs() < 1e-12 {
                    break;
                }
                p[0] += (a22 * b1 - a12 * b2) / det;
                p[1] += (a11 * b2 - a12 * b1) / det;
            }
            Some(p)
        })
        .collect()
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

    #[test]
    fn positions_come_back_from_noise_free_signal_strengths() {
        let model = PathLoss::placeholder();
        let anchors = [[0.0, 0.0, 1.0], [6.0, 0.0, 1.0], [0.0, 4.0, 1.0], [6.0, 4.0, 1.0]];
        let truth = [[1.5, 1.0, 1.0], [4.2, 3.1, 1.0], [3.0, 2.0, 1.0]];
        let rssi: Vec<Vec<Option<f64>>> =
            truth.iter().map(|t| anchors.iter().map(|a| Some(model.rssi(distance(*t, *a)))).collect()).collect();
        let est = positions_from_rssi(&anchors, &rssi, model);
        for (e, t) in est.iter().zip(&truth) {
            let e = e.expect("heard four anchors");
            assert!(distance(e, *t) < 1e-9, "{e:?} vs {t:?}");
        }
    }

    #[test]
    fn noisy_signal_strengths_give_a_stated_error_and_too_few_anchors_give_none() {
        let model = PathLoss::placeholder();
        let anchors = [[0.0, 0.0, 1.0], [6.0, 0.0, 1.0], [0.0, 4.0, 1.0], [6.0, 4.0, 1.0]];
        let t = [2.0, 1.5, 1.0];
        // +-2 dB on each reading, a fixed pattern
        let noise = [2.0, -2.0, -2.0, 2.0];
        let row: Vec<Option<f64>> =
            anchors.iter().zip(noise).map(|(a, n)| Some(model.rssi(distance(t, *a)) + n)).collect();
        let e = positions_from_rssi(&anchors, &[row], model)[0].expect("four anchors");
        // 2 dB at exponent 2.5 is a distance factor of 10^(2/25), about 20 %: the error stays within a metre here
        assert!(distance(e, t) < 1.0, "{e:?}");
        let few = vec![Some(-50.0), None, None, Some(-55.0)];
        assert_eq!(positions_from_rssi(&anchors, &[few], model), vec![None]);
    }
}
