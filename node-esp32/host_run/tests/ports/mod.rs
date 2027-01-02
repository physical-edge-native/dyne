//! Ports for the boards of a test. A board opens its ports itself, so the test can only look for free ones and must let them go
//! first. They come from below the range from which a system gives ports to sockets that ask for any (Linux 32768, macOS and Windows
//! 49152): otherwise the socket of another test could get one in between, and a board would never answer (issue #697).
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.
use std::net::UdpSocket;
use std::sync::atomic::{AtomicU32, Ordering};

/// The first ports of `n` blocks of `width` free ports next to each other; no two calls in a process give the same.
pub fn blocks(n: usize, width: u16) -> Vec<u16> {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    const FIRST: u32 = 10_000;
    const SLOTS: u32 = 5_000;
    let mut found = Vec::new();
    while found.len() < n {
        // (processes that run at the same time begin at different places)
        let k = NEXT.fetch_add(1, Ordering::Relaxed);
        assert!(k < SLOTS, "no free ports");
        let first = (FIRST + std::process::id().wrapping_mul(977).wrapping_add(k) % SLOTS * 4) as u16;
        assert!(width <= 4);
        if (0..width).all(|i| UdpSocket::bind(("127.0.0.1", first + i)).is_ok()) {
            found.push(first);
        }
    }
    found
}
