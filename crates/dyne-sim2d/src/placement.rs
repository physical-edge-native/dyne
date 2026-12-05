//! Device placement planner for the room-shape computation (issue #200, step 1). Simulator-side tool.
//!
//! Given a room (a scene file's walls and furniture), the sensor's reach and N devices, it proposes where to put the
//! devices and which way to face them so that the distance sensors see as much of the surfaces as possible, and it
//! reports the coverage it expects.
//!
//! The model is geometric, on purpose simpler than the simulated sensor:
//! - A device is a pan servo with a distance sensor. It sees the half plane in front of it: [`PAN_OFFSETS_DEG`] are
//!   its four pan positions around its heading, each with a 45-degree field of view, as in the 2026-11-21 hardware
//!   run. Headings are multiples of 45 degrees.
//! - Each pan position casts `zones` rays across its field of view, like dyne-sim2d's simulated sensor. A surface point
//!   (the scoring points of [`Scene::surface_samples`]) is seen when one of these rays hits a surface within
//!   `max_range`, at most `radius` from the point, at an angle to the surface normal of at most `max_incidence`. This
//!   follows the coverage score of dyne-sim2d (a scoring point is covered when a computed surface point lies within
//!   h of it), so the planner's coverage can be compared with a shape run on the planned scene.
//! - Candidate positions are the points of a square grid with spacing `grid` that are at least `clearance` from every
//!   surface.
//!
//! The choice is greedy: each new device is the candidate (position, heading) that adds the most unseen points; among
//! equal gains, the one that adds the most points seen a second time, then a third time (so that devices beyond full
//! coverage give second views, which fill holes left by noise or missed returns on hardware). Remaining ties go to
//! the first candidate in grid order (x fastest, then y, then heading), so the plan is deterministic. Greedy coverage
//! is within a factor (1 - 1/e) of the best for the same N (the usual bound for maximum coverage); it is not claimed
//! to be optimal. When one more device would add nothing, the plan stops, so it can hold fewer than N devices.

use crate::scene::Scene;

/// Pan positions of one device, relative to its heading (degrees). Each covers 45 degrees, so together they cover the
/// half plane in front of the device. The same layout as the 2026-11-21 run (22.5, 67.5, 112.5, 157.5 degrees for a
/// device facing 90 degrees).
pub const PAN_OFFSETS_DEG: [f64; 4] = [-67.5, -22.5, 22.5, 67.5];
/// Field of view of one pan position (degrees), split into `zones` rays as in dyne-sim2d's simulated sensor.
pub const PAN_FOV_DEG: f64 = 45.0;

/// Settings of the planner.
#[derive(Clone, Debug)]
pub struct PlanCfg {
    /// spacing of the scoring points on the surfaces (m); the shape run's grid spacing h
    pub step: f64,
    /// sensor reach (m)
    pub max_range: f64,
    /// largest angle between the ray and the surface normal that still counts (rad)
    pub max_incidence: f64,
    /// rays across one pan position (dyne-sim2d's --zones)
    pub zones: u32,
    /// a scoring point counts as seen when a ray hits the surface within this distance of it (m)
    pub radius: f64,
    /// spacing of the candidate positions (m)
    pub grid: f64,
    /// smallest distance from a candidate position to any surface (m)
    pub clearance: f64,
}

/// One placed device.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    pub x: f64,
    pub y: f64,
    /// heading in degrees (a multiple of 45)
    pub heading_deg: f64,
    /// scoring points seen by the devices placed so far, this one included
    pub covered: usize,
    /// scoring points seen by at least two of the devices placed so far
    pub covered2: usize,
}

/// The result of [`plan`].
#[derive(Clone, Debug)]
pub struct Plan {
    pub devices: Vec<Placed>,
    /// number of scoring points
    pub samples: usize,
    /// scoring points that at least one candidate can see (the most any placement can cover in this model)
    pub reachable: usize,
}

/// The scoring points that a device at (x, y) facing `heading` (rad) sees: every zone ray of every pan position
/// (`zones` rays across each 45-degree pan) is cast; a hit within `max_range` whose angle to the surface normal is at
/// most `max_incidence` marks the scoring points within `radius` of the hit point.
fn seen_by(sc: &Scene, cfg: &PlanCfg, pts: &[((f64, f64), (f64, f64))], x: f64, y: f64, heading: f64) -> Vec<usize> {
    let mut seen = vec![false; pts.len()];
    let cos_max = libm::cos(cfg.max_incidence);
    for off in PAN_OFFSETS_DEG {
        for c in 0..cfg.zones {
            let th = heading + off.to_radians() + dyne_wire::zone_angle_offset(c, cfg.zones, PAN_FOV_DEG.to_radians());
            let (vx, vy) = (libm::cos(th), libm::sin(th));
            let Some(t) = sc.raycast(x, y, vx, vy) else { continue };
            if t > cfg.max_range {
                continue;
            }
            let (hx, hy) = (x + t * vx, y + t * vy);
            for (k, &((px, py), (nx, ny))) in pts.iter().enumerate() {
                let (dx, dy) = (px - hx, py - hy);
                if dx * dx + dy * dy <= cfg.radius * cfg.radius && -(vx * nx + vy * ny) >= cos_max {
                    seen[k] = true;
                }
            }
        }
    }
    (0..pts.len()).filter(|&k| seen[k]).collect()
}

/// Plan `n` devices in the room `sc` (its sensors are ignored).
pub fn plan(sc: &Scene, cfg: &PlanCfg, n: usize) -> Plan {
    let pts = sc.surface_samples_normals(cfg.step);
    let (x0, y0, x1, y1) = sc.bounds();
    let nx = ((x1 - x0) / cfg.grid).floor() as i64;
    let ny = ((y1 - y0) / cfg.grid).floor() as i64;
    // every candidate with the set of points it sees
    let mut cands: Vec<(f64, f64, f64, Vec<usize>)> = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            let (x, y) = (x0 + i as f64 * cfg.grid, y0 + j as f64 * cfg.grid);
            if sc.signed_distance(x, y) < cfg.clearance {
                continue;
            }
            for h in 0..8 {
                let hd = 45.0 * h as f64;
                let seen = seen_by(sc, cfg, &pts, x, y, hd.to_radians());
                if !seen.is_empty() {
                    cands.push((x, y, hd, seen));
                }
            }
        }
    }
    let mut reach = vec![false; pts.len()];
    for c in &cands {
        for &k in &c.3 {
            reach[k] = true;
        }
    }
    let mut views = vec![0u32; pts.len()];
    let mut devices = Vec::new();
    for _ in 0..n {
        // gain = (first views, second views, third views) added, compared in that order
        let mut best: Option<(usize, [usize; 3])> = None;
        for (ci, c) in cands.iter().enumerate() {
            let mut gain = [0usize; 3];
            for &k in &c.3 {
                if views[k] < 3 {
                    gain[views[k] as usize] += 1;
                }
            }
            if best.map_or(true, |(_, g)| gain > g) {
                best = Some((ci, gain));
            }
        }
        // stop when one more device adds nothing (every reachable point already has three views)
        let Some((ci, gain)) = best else { break };
        if gain == [0; 3] {
            break;
        }
        let c = &cands[ci];
        for &k in &c.3 {
            views[k] += 1;
        }
        devices.push(Placed {
            x: c.0,
            y: c.1,
            heading_deg: c.2,
            covered: views.iter().filter(|&&v| v >= 1).count(),
            covered2: views.iter().filter(|&&v| v >= 2).count(),
        });
    }
    Plan { devices, samples: pts.len(), reachable: reach.iter().filter(|&&r| r).count() }
}

/// A scene file for dyne-sim2d with the room of `room_text` (its `sensor` lines dropped) and the planned devices, four
/// sensor ids per device (one per pan position), so the plan can be checked with the shape computation.
pub fn scene_text(room_text: &str, p: &Plan, height: f64) -> String {
    let mut out = String::new();
    for line in room_text.lines() {
        if line.split('#').next().unwrap().split_whitespace().next() == Some("sensor") {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("# devices placed by dyne-place (issue #200): one device = 4 pan positions\n");
    for (d, dev) in p.devices.iter().enumerate() {
        for (j, off) in PAN_OFFSETS_DEG.iter().enumerate() {
            out.push_str(&format!(
                "sensor {} {:.3} {:.3} {} {}\n",
                4 * d + j,
                dev.x,
                dev.y,
                dev.heading_deg + off,
                height
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> PlanCfg {
        PlanCfg { step: 0.1, max_range: 4.0, max_incidence: 90f64.to_radians(), zones: 8, radius: 0.15, grid: 0.1, clearance: 0.2 }
    }

    /// One device in an empty square room sees at most the walls in its half plane; two facing ways see them all.
    #[test]
    fn empty_room_two_devices_see_everything() {
        let sc = Scene::parse("room 0 0 2 2\n");
        let p = plan(&sc, &cfg(), 3);
        assert_eq!(p.reachable, p.samples);
        assert!(p.devices[0].covered < p.samples);
        assert_eq!(p.devices[1].covered, p.samples);
        // the third device adds second views, not nothing
        assert!(p.devices[2].covered2 > p.devices[1].covered2);
        // the plan is deterministic
        assert_eq!(p.devices, plan(&sc, &cfg(), 3).devices);
    }

    /// A surface that no candidate can see (the faces of a box pushed into a corner) is not reachable.
    #[test]
    fn hidden_faces_are_not_reachable() {
        let sc = Scene::parse("room 0 0 3 2\nbox 0 0 1 1\n");
        let p = plan(&sc, &cfg(), 6);
        assert!(p.reachable < p.samples);
        assert_eq!(p.devices.last().unwrap().covered, p.reachable);
    }
}
