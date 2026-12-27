//! When the flow as a whole has turned, the split is made again (issue #561).
//!
//! A split of a transported quantity follows the direction of the flow at the time of the split. One interface
//! whose flow reverses is handled where it is (it starts to exchange both ways). This file watches the other
//! case: the **mean** direction of the whole flow moves away from the direction the split was made for, and stays
//! away. [`FlowTurn::observe`] is told the mean velocity over all units once per step and says when the split is
//! to be made again:
//!
//! - the angle is the one between the mean velocity now and the mean velocity at the time of the split;
//! - it counts as turned at 45 degrees or more (by default);
//! - the split is made again when it stayed turned for 100 steps in a row (by default). A smaller angle, or a
//!   shorter stretch, does nothing;
//! - after that the direction at that moment is the new reference.
//!
//! A mean velocity of zero has no direction: such a step is not counted as turned.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use crate::heal::HealSettings;

/// The mean of the velocities of all units.
pub fn mean_velocity(velocities: impl IntoIterator<Item = [f64; 3]>) -> [f64; 3] {
    let (mut sum, mut n) = ([0.0f64; 3], 0usize);
    for v in velocities {
        for k in 0..3 {
            sum[k] += v[k];
        }
        n += 1;
    }
    if n == 0 {
        return sum;
    }
    [sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64]
}

/// The angle between two velocities in degrees (0 to 180); `None` if one of them is zero.
pub fn angle_degrees(a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (na, nb) = (libm::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), libm::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]));
    if na == 0.0 || nb == 0.0 || !na.is_finite() || !nb.is_finite() {
        return None;
    }
    let c = (dot / (na * nb)).clamp(-1.0, 1.0);
    Some(libm::acos(c) * 180.0 / core::f64::consts::PI)
}

/// Watches the mean direction of a flow. See the module's description.
#[derive(Clone, Debug, PartialEq)]
pub struct FlowTurn {
    /// The mean velocity the running split was made for.
    pub reference: [f64; 3],
    /// At this angle or more the flow counts as turned.
    pub degrees: f64,
    /// After this many turned steps in a row the split is made again.
    pub steps: u64,
    /// The turned steps in a row so far.
    pub turned_for: u64,
    /// How many times the split was to be made again.
    pub resplits: u64,
}

impl FlowTurn {
    /// `reference`: the mean velocity at the time of the split.
    pub fn new(reference: [f64; 3], settings: &HealSettings) -> FlowTurn {
        FlowTurn { reference, degrees: settings.flow_turn_degrees, steps: settings.flow_turn_steps.max(1), turned_for: 0, resplits: 0 }
    }

    /// One step's mean velocity. `true`: make the split again now; the reference is then this velocity.
    pub fn observe(&mut self, mean: [f64; 3]) -> bool {
        let turned = angle_degrees(self.reference, mean).is_some_and(|a| a >= self.degrees);
        if !turned {
            self.turned_for = 0;
            return false;
        }
        self.turned_for += 1;
        if self.turned_for < self.steps {
            return false;
        }
        self.reference = mean;
        self.turned_for = 0;
        self.resplits += 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(degrees: f64) -> [f64; 3] {
        let r = degrees * core::f64::consts::PI / 180.0;
        [libm::cos(r), libm::sin(r), 0.0]
    }

    #[test]
    fn the_angle_is_between_the_mean_now_and_the_mean_at_the_split() {
        assert_eq!(mean_velocity([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 2.0, 0.0]]), [1.0, 1.0, 0.0]);
        assert!((angle_degrees([1.0, 0.0, 0.0], [1.0, 1.0, 0.0]).unwrap() - 45.0).abs() < 1e-12);
        assert!((angle_degrees([2.0, 0.0, 0.0], [-0.5, 0.0, 0.0]).unwrap() - 180.0).abs() < 1e-12);
        assert_eq!(angle_degrees([0.0; 3], [1.0, 0.0, 0.0]), None);
    }

    #[test]
    fn a_lasting_turn_makes_the_split_again_and_a_small_or_short_one_does_not() {
        let mut w = FlowTurn::new(at(0.0), &HealSettings::default());
        // a small turn, for long: nothing
        for _ in 0..500 {
            assert!(!w.observe(at(44.0)));
        }
        // a large turn, for 99 steps, then back: nothing
        for _ in 0..99 {
            assert!(!w.observe(at(90.0)));
        }
        assert!(!w.observe(at(10.0)));
        assert_eq!(w.turned_for, 0);
        // a flow at rest has no direction
        for _ in 0..300 {
            assert!(!w.observe([0.0; 3]));
        }
        // a large turn that stays: at the hundredth step, once
        for k in 0..100 {
            assert_eq!(w.observe(at(60.0)), k == 99, "step {k}");
        }
        assert_eq!(w.resplits, 1);
        // the reference is now the new direction: staying there does nothing more
        for _ in 0..300 {
            assert!(!w.observe(at(60.0)));
        }
        // 45 degrees from the new reference counts
        for k in 0..100 {
            assert_eq!(w.observe(at(105.5)), k == 99);
        }
        assert_eq!(w.resplits, 2);
        // the limits can be set
        let quick = HealSettings { flow_turn_degrees: 20.0, flow_turn_steps: 3, ..HealSettings::default() };
        let mut w = FlowTurn::new(at(0.0), &quick);
        assert_eq!([w.observe(at(25.0)), w.observe(at(25.0)), w.observe(at(25.0))], [false, false, true]);
    }
}
