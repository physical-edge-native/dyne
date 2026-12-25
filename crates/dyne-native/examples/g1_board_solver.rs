//! G1 condition P4, step 2a (issue #539): the coarse room's airflow (32 x 16 x 12 cells) run region by region the
//! way a board runs it (`flow3d_core::board`). Each region derives its own plan from the grid, the split and its
//! index, collides in place, exchanges only what streams across (in phases through face neighbours), and streams
//! into a second array. The regions' messages are passed here in memory. The result is compared bit for bit with
//! `flow3d::run` on one region, and the memory each board needs is counted.
//!
//! Native only: the same code as a WebAssembly solver on simulated boards is the next step (#539, part 2b).
//!
//! Written by an AI assistant (Claude Code), 2026-12-26.

use dyne_native::flow3d::{self, regions, Flow3dProblem, Q};
use flow3d_core::board::{self, Room, Spans, LINKS};
use sha2::{Digest, Sha256};

const N: [usize; 3] = [32, 16, 12];
const STEPS: u64 = 60;
const TAU: f64 = 0.8;
const INLET: f64 = 0.04;
/// One datagram's values (`board::MAX_LINK_VALUES` in dyne-split).
const MAX_LINK_VALUES: usize = 170;

struct Board {
    f: Vec<f64>,
    g: Vec<f64>,
    send: Vec<u32>,
    recv: Vec<u32>,
    carry_t: Vec<u32>,
    spans: Spans,
    recv_v: Vec<f64>,
    carry: Vec<f64>,
}

struct Stats {
    messages_per_step: usize,
    largest_message: usize,
    most_links: usize,
    largest_memory: usize,
    largest_parts: [usize; 4],
}

fn run_boards(room: &Room, steps: u64) -> (Vec<f64>, Stats) {
    let m = room.regions();
    let mut boards: Vec<Board> = (0..m)
        .map(|j| {
            let cells = room.block(j).len();
            let (mut send, mut recv, mut carry_t) =
                (vec![0; 1 << 14], vec![0; 1 << 14], vec![0; 1 << 12]);
            let spans = board::build(room, j, &mut send, &mut recv, &mut carry_t)
                .expect("buffers large enough");
            let ns = (0..LINKS).map(|l| spans.send[l].1).sum::<usize>();
            let nr = (0..LINKS).map(|l| spans.recv[l].1).sum::<usize>();
            send.truncate(ns);
            recv.truncate(nr);
            carry_t.truncate(2 * spans.carry);
            let mut f = vec![0.0; cells * Q];
            board::initial(room, j, &mut f);
            Board {
                g: vec![0.0; cells * Q],
                f,
                send,
                recv,
                carry_t,
                recv_v: vec![f64::NAN; spans.needs],
                carry: vec![f64::NAN; spans.carry],
                spans,
            }
        })
        .collect();
    let mut stats = Stats {
        messages_per_step: 0,
        largest_message: 0,
        most_links: 0,
        largest_memory: 0,
        largest_parts: [0; 4],
    };
    for b in &boards {
        let state = 2 * b.f.len() * 8;
        let received = (b.recv_v.len() + b.carry.len()) * 8;
        let lists = (b.send.len() + b.recv.len() + b.carry_t.len()) * 4;
        let message = MAX_LINK_VALUES * 8;
        let total = state + received + lists + message;
        if total > stats.largest_memory {
            stats.largest_memory = total;
            stats.largest_parts = [state, received, lists, message];
        }
        let links = (0..LINKS)
            .filter(|&l| b.spans.send[l].1 + b.spans.recv[l].1 > 0)
            .count();
        stats.most_links = stats.most_links.max(links);
    }
    let mut buf = vec![0.0; 1 << 14];
    for step in 0..steps {
        for (j, b) in boards.iter_mut().enumerate() {
            board::collide(room, j, &mut b.f);
        }
        let mut messages = 0;
        for a in 0..3 {
            for j in 0..m {
                for l in [2 * a, 2 * a + 1] {
                    let Some(nb) = room.neighbour(j, l) else {
                        continue;
                    };
                    let n = boards[j].spans.send[l].1;
                    assert_eq!(
                        n,
                        boards[nb].spans.recv[l ^ 1].1,
                        "sender and receiver agree on the link's length"
                    );
                    if n == 0 {
                        continue;
                    }
                    {
                        let b = &boards[j];
                        board::pack(&b.send, &b.spans, l, &b.f, &b.carry, &mut buf[..n]);
                    }
                    messages += n.div_ceil(MAX_LINK_VALUES);
                    stats.largest_message = stats.largest_message.max(n.min(MAX_LINK_VALUES));
                    let r = &mut boards[nb];
                    board::unpack(
                        &r.recv,
                        &r.spans,
                        l ^ 1,
                        &buf[..n],
                        &mut r.recv_v,
                        &mut r.carry,
                    );
                }
            }
        }
        if step == 0 {
            stats.messages_per_step = messages;
        }
        for (j, b) in boards.iter_mut().enumerate() {
            board::stream(room, j, &b.f, &b.recv_v, &mut b.g);
            std::mem::swap(&mut b.f, &mut b.g);
        }
    }
    let mut whole = vec![0.0; N[0] * N[1] * N[2] * Q];
    for (j, b) in boards.iter().enumerate() {
        let blk = room.block(j);
        for z in 0..blk.n[2] {
            for y in 0..blk.n[1] {
                for x in 0..blk.n[0] {
                    let gi = (blk.lo[0] + x) + N[0] * ((blk.lo[1] + y) + N[1] * (blk.lo[2] + z));
                    let li = x + blk.n[0] * (y + blk.n[1] * z);
                    whole[gi * Q..(gi + 1) * Q].copy_from_slice(&b.f[li * Q..(li + 1) * Q]);
                }
            }
        }
    }
    (whole, stats)
}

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
    let problem = Flow3dProblem::room(N, TAU, INLET);
    let single = flow3d::run(&problem, &regions(N, [1, 1, 1]), STEPS, &|_| vec![0]);
    println!(
        "G1 P4 step 2a: the airflow run region by region as the boards run it, native (issue #539)"
    );
    println!(
        "room {}x{}x{} cells, {STEPS} steps; one region (flow3d::run): SHA-256 {}...",
        N[0],
        N[1],
        N[2],
        digest(&single)
    );
    println!(
        "split | boards | most links | messages/step (all, at most {MAX_LINK_VALUES} values) | largest message | memory of the largest board: state + received + lists + one message = total | bit-exact"
    );
    let mut all = true;
    for parts in [[2, 2, 1], [4, 2, 1], [4, 4, 1], [8, 2, 1], [2, 2, 2]] {
        let room = Room {
            n: N,
            parts,
            tau: TAU,
            inlet: problem.inlet_velocity,
            force: [0.0; 3],
        };
        for j in 0..room.regions() {
            let b = room.block(j);
            let r = regions(N, parts)[j];
            assert_eq!((b.lo, b.n), (r.lo, r.n), "the board's region is the PC's");
        }
        let (got, s) = run_boards(&room, STEPS);
        let same = got
            .iter()
            .zip(&single)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        all &= same;
        let [st, rc, li, me] = s.largest_parts;
        println!(
            "{}x{}x{} | {} | {} | {} | {} | {st} + {rc} + {li} + {me} = {} bytes | {}",
            parts[0],
            parts[1],
            parts[2],
            room.regions(),
            s.most_links,
            s.messages_per_step,
            s.largest_message,
            s.largest_memory,
            if same { "yes" } else { "no" }
        );
    }
    println!(
        "every split bit-exact against one region: {}",
        if all { "yes" } else { "no" }
    );
    println!("memory counts the data only (two copies of 19 f64 per cell, received and passed-on values, the u32 lists, one message buffer), not the program or the firmware");
}
