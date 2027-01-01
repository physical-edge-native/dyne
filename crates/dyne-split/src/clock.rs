//! The clock of the running system, replaceable for tests (issue #561).
//!
//! Everything that depends on time while a plan runs (heartbeats and their silence, the polling of `device.yaml`,
//! the times written into `resource.yaml`) reads the time through [`Clock`]. A real run uses [`SystemClock`]; a
//! test uses [`MockClock`] and moves the time itself, so that "detected within two polling intervals" is a
//! statement about numbers and not about how fast the test machine is.
//!
//! Time is a whole number of nanoseconds since the run began.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

#[cfg(feature = "std")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "std")]
use std::sync::Arc;

use crate::rational::Rational;

/// Nanoseconds in one second.
pub const NS_PER_S: u64 = 1_000_000_000;
/// Nanoseconds in one millisecond.
pub const NS_PER_MS: u64 = 1_000_000;

/// Where the running system reads the time.
pub trait Clock {
    /// Nanoseconds since the run began. Never goes back.
    fn now_ns(&self) -> u64;
}

/// A time in nanoseconds as the exact number of seconds `resource.yaml` records.
pub fn seconds(ns: u64) -> Rational {
    Rational::new(ns as u128, NS_PER_S as u128).expect("the denominator is not zero")
}

/// A clock that only moves when it is told to. Clones share the same time, so a test keeps one handle and gives
/// the runtime another.
#[cfg(feature = "std")]
#[derive(Clone, Debug, Default)]
pub struct MockClock {
    now: Arc<AtomicU64>,
}

#[cfg(feature = "std")]
impl MockClock {
    /// A clock at time 0.
    pub fn new() -> MockClock {
        MockClock::default()
    }

    /// Moves the time forward by `ns`.
    pub fn advance_ns(&self, ns: u64) {
        self.now.fetch_add(ns, Ordering::SeqCst);
    }

    /// Moves the time forward by `ms` milliseconds.
    pub fn advance_ms(&self, ms: u64) {
        self.advance_ns(ms * NS_PER_MS);
    }

    /// Sets the time. A time before the current one is ignored: the clock never goes back.
    pub fn set_ns(&self, ns: u64) {
        self.now.fetch_max(ns, Ordering::SeqCst);
    }
}

#[cfg(feature = "std")]
impl Clock for MockClock {
    fn now_ns(&self) -> u64 {
        self.now.load(Ordering::SeqCst)
    }
}

/// The machine's monotonic clock, counted from when this value was made.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug)]
pub struct SystemClock {
    start: std::time::Instant,
}

#[cfg(feature = "std")]
impl SystemClock {
    pub fn new() -> SystemClock {
        SystemClock { start: std::time::Instant::now() }
    }
}

#[cfg(feature = "std")]
impl Default for SystemClock {
    fn default() -> Self {
        SystemClock::new()
    }
}

#[cfg(feature = "std")]
impl Clock for SystemClock {
    fn now_ns(&self) -> u64 {
        self.start.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn a_mock_clock_moves_only_when_told_and_never_back() {
        let clock = MockClock::new();
        let other = clock.clone();
        assert_eq!(clock.now_ns(), 0);
        other.advance_ms(250);
        assert_eq!(clock.now_ns(), 250 * NS_PER_MS);
        clock.set_ns(100);
        assert_eq!(clock.now_ns(), 250 * NS_PER_MS);
        clock.set_ns(NS_PER_S);
        assert_eq!(other.now_ns(), NS_PER_S);
        assert_eq!(seconds(250 * NS_PER_MS), Rational::new(1, 4).unwrap());
    }

    #[cfg(feature = "std")]
    #[test]
    fn the_system_clock_does_not_go_back() {
        let clock = SystemClock::new();
        let a = clock.now_ns();
        let b = clock.now_ns();
        assert!(b >= a);
    }
}
