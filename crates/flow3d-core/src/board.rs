//! One board's share of the room's airflow (issue #539, part 2a): the plan derived on the board, and the step in
//! two arrays with the pushed exchange of issue #537. No allocation: the caller gives every buffer.
//!
//! # The step
//!
//! 1. [`collide`]: every cell of the region is collided in place. Inlet and outlet cells keep their populations
//!    ([`post_collision`] copies them), so the outlet's moments can still be read from the collided array.
//! 2. The exchange, one phase per axis (x, y, z). On each link of the phase, [`pack`] gives the values to send and
//!    [`unpack`] takes them in. A link joins face neighbours only; a value for a diagonal neighbour arrives at a
//!    face neighbour in an earlier phase (into its *carry* slots) and is sent on in a later one.
//! 3. [`stream`]: the populations of the next step, into the second array. The values received from outside the
//!    region are read in the order in which streaming meets them, which is the order of [`for_each_need`], so
//!    the board needs no padded buffer.
//!
//! The arithmetic is [`post_collision`], [`equilibrium`] and [`moments`] on the same inputs as the PC's
//! `dyne_native::flow3d`, and everything else is copying, so a split run gives the PC's bits (checked by
//! `dyne-native`'s example `g1_board_solver`).
//!
//! # The plan
//!
//! A board knows only the grid, the split and its own index ([`Room`]). From these it derives which values it
//! receives and sends on each link and in which order, the same way on every board ([`build`]). The order on a link
//! is by final receiver (region index), then by the receiver's [`for_each_need`] order.
//!
//! Written by an AI assistant (Claude Code), 2026-12-26.

use crate::{equilibrium, moments, opp, post_collision, room_cell, Cell, C, Q};

/// Number of links of a region: two per axis (the lower and the upper neighbour). Link `l` is on axis `l / 2`,
/// towards the lower neighbour when `l` is even. The link from the other side is `l ^ 1`.
pub const LINKS: usize = 6;
/// Marks a list entry that refers to a carry slot (a value passed on for a diagonal neighbour).
pub const CARRY: u32 = 1 << 31;

/// The room split into regions, as a board knows it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Room {
    /// Cells along x, y, z.
    pub n: [usize; 3],
    /// Regions along x, y, z (regions are numbered x fastest).
    pub parts: [usize; 3],
    /// The BGK relaxation time.
    pub tau: f64,
    /// The inlet velocity.
    pub inlet: [f64; 3],
    /// The body force (zero for the room).
    pub force: [f64; 3],
}

/// A region: its lower corner and size in cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    /// Lower corner (inclusive).
    pub lo: [usize; 3],
    /// Cells along x, y, z.
    pub n: [usize; 3],
}

impl Block {
    /// Number of cells.
    pub fn len(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    /// Whether the block has no cells.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether global cell `p` is inside.
    pub fn contains(&self, p: [usize; 3]) -> bool {
        (0..3).all(|a| p[a] >= self.lo[a] && p[a] < self.lo[a] + self.n[a])
    }

    /// The local index of global cell `p` (x fastest).
    pub fn local(&self, p: [usize; 3]) -> usize {
        (p[0] - self.lo[0]) + self.n[0] * ((p[1] - self.lo[1]) + self.n[1] * (p[2] - self.lo[2]))
    }
}

/// The run of `n` cells split into `p` runs that holds run `r`: `(first, count)`. The first `n % p` runs get one
/// cell more (the rule of `dyne_split::build::runs`).
fn run(n: usize, p: usize, r: usize) -> (usize, usize) {
    let (base, extra) = (n / p, n % p);
    (r * base + r.min(extra), base + usize::from(r < extra))
}

/// The run that holds cell `x`.
fn run_of(n: usize, p: usize, x: usize) -> usize {
    let (base, extra) = (n / p, n % p);
    let big = extra * (base + 1);
    if x < big {
        x / (base + 1)
    } else {
        extra + (x - big) / base
    }
}

impl Room {
    /// Number of regions.
    pub fn regions(&self) -> usize {
        self.parts[0] * self.parts[1] * self.parts[2]
    }

    /// The region's position in the split.
    pub fn coord(&self, j: usize) -> [usize; 3] {
        [
            j % self.parts[0],
            (j / self.parts[0]) % self.parts[1],
            j / (self.parts[0] * self.parts[1]),
        ]
    }

    /// The region at position `c`.
    pub fn index(&self, c: [usize; 3]) -> usize {
        c[0] + self.parts[0] * (c[1] + self.parts[1] * c[2])
    }

    /// Region `j`'s cells.
    pub fn block(&self, j: usize) -> Block {
        let c = self.coord(j);
        let mut b = Block {
            lo: [0; 3],
            n: [0; 3],
        };
        for (a, &ca) in c.iter().enumerate() {
            (b.lo[a], b.n[a]) = run(self.n[a], self.parts[a], ca);
        }
        b
    }

    /// The region that holds cell `p`.
    pub fn owner(&self, p: [usize; 3]) -> usize {
        self.index([
            run_of(self.n[0], self.parts[0], p[0]),
            run_of(self.n[1], self.parts[1], p[1]),
            run_of(self.n[2], self.parts[2], p[2]),
        ])
    }

    /// The kind of cell `p`; outside the grid is solid.
    pub fn cell(&self, p: [isize; 3]) -> Cell {
        if (0..3).any(|a| p[a] < 0 || p[a] as usize >= self.n[a]) {
            return Cell::Solid;
        }
        room_cell(self.n, [p[0] as usize, p[1] as usize, p[2] as usize])
    }

    /// The neighbour of region `j` over link `l`, if there is one.
    pub fn neighbour(&self, j: usize, l: usize) -> Option<usize> {
        let (a, up) = (l / 2, l % 2 == 1);
        let mut c = self.coord(j);
        if up {
            if c[a] + 1 >= self.parts[a] {
                return None;
            }
            c[a] += 1;
        } else {
            if c[a] == 0 {
                return None;
            }
            c[a] -= 1;
        }
        Some(self.index(c))
    }

    /// The hop on axis `a` of a value going from region `from` to region `to`: `Some((sender, receiver))` when its
    /// route crosses axis `a`. A route changes the coordinates in axis order, one step each.
    pub fn hop(&self, from: usize, to: usize, a: usize) -> Option<(usize, usize)> {
        let (mut cur, dst) = (self.coord(from), self.coord(to));
        for b in 0..3 {
            if cur[b] != dst[b] {
                let mut next = cur;
                next[b] = dst[b];
                if b == a {
                    return Some((self.index(cur), self.index(next)));
                }
                cur = next;
            }
        }
        None
    }
}

/// Calls `f(k, owner, cell, dir)` for each value region `t` pulls from outside itself, in order: its fluid cells x
/// fastest, then y, then z; for each cell the directions in index order; `k` counts from 0. The source cell is
/// `cell`, owned by region `owner`; the value is its post-collision population `dir`.
pub fn for_each_need(room: &Room, t: usize, mut f: impl FnMut(usize, usize, [usize; 3], usize)) {
    let b = room.block(t);
    let mut k = 0;
    for z in 0..b.n[2] {
        for y in 0..b.n[1] {
            for x in 0..b.n[0] {
                let g = [
                    (b.lo[0] + x) as isize,
                    (b.lo[1] + y) as isize,
                    (b.lo[2] + z) as isize,
                ];
                if room.cell(g) != Cell::Fluid {
                    continue;
                }
                for (i, c) in C.iter().enumerate() {
                    let s = [
                        g[0] - c[0] as isize,
                        g[1] - c[1] as isize,
                        g[2] - c[2] as isize,
                    ];
                    if room.cell(s) == Cell::Solid {
                        continue;
                    }
                    let p = [s[0] as usize, s[1] as usize, s[2] as usize];
                    if b.contains(p) {
                        continue;
                    }
                    f(k, room.owner(p), p, i);
                    k += 1;
                }
            }
        }
    }
}

/// The regions whose values cross link `(from, to)` on axis `a`, in increasing index: `to` itself, and its
/// neighbours along later axes (the diagonal receivers reached through `to`). At most 5; unused entries are
/// `usize::MAX`.
fn receivers(room: &Room, to: usize, a: usize) -> [usize; 5] {
    let mut out = [usize::MAX; 5];
    out[0] = to;
    let mut m = 1;
    for b in a + 1..3 {
        for l in [2 * b, 2 * b + 1] {
            if let Some(t) = room.neighbour(to, l) {
                out[m] = t;
                m += 1;
            }
        }
    }
    out[..m].sort_unstable();
    out
}

/// Where each list of a region starts and how long it is, per link.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Spans {
    /// `send[l] = (start, len)` in the send list.
    pub send: [(usize, usize); LINKS],
    /// `recv[l] = (start, len)` in the receive list.
    pub recv: [(usize, usize); LINKS],
    /// Values region `j` pulls from outside itself (the length of its receive buffer).
    pub needs: usize,
    /// Carry slots used.
    pub carry: usize,
}

/// A buffer given to [`build`] is too small: which one, and the length it needs at least.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TooSmall {
    /// The send list.
    Send(usize),
    /// The receive list.
    Recv(usize),
    /// The carry slots' table (two entries per slot).
    Carry(usize),
}

fn push(
    buf: &mut [u32],
    len: &mut usize,
    v: u32,
    err: fn(usize) -> TooSmall,
) -> Result<(), TooSmall> {
    if *len >= buf.len() {
        return Err(err(*len + 1));
    }
    buf[*len] = v;
    *len += 1;
    Ok(())
}

/// Region `j`'s send and receive lists for every link, written into `send` and `recv`; `carry_t` records each
/// carry slot's final receiver and need index (two entries per slot), so a slot is found by both: values for one
/// diagonal receiver can arrive over two links, so their slots are not in need order. An entry is a post-collision index of the region (`cell · 19 + dir`) or, in the
/// receive list, a need index `k`; with [`CARRY`] set it is a carry slot instead.
pub fn build(
    room: &Room,
    j: usize,
    send: &mut [u32],
    recv: &mut [u32],
    carry_t: &mut [u32],
) -> Result<Spans, TooSmall> {
    let me = room.block(j);
    let mut sp = Spans::default();
    for_each_need(room, j, |_, _, _, _| sp.needs += 1);
    let (mut ns, mut nr) = (0, 0);
    for a in 0..3 {
        for side in 0..2 {
            let l = 2 * a + side;
            let Some(nb) = room.neighbour(j, l) else {
                continue;
            };
            // What arrives from `nb` on this link, in the sender's order.
            let start = nr;
            let mut err = None;
            for t in receivers(room, j, a) {
                if t == usize::MAX {
                    break;
                }
                for_each_need(room, t, |k, owner, _, _| {
                    if err.is_some() || room.hop(owner, t, a) != Some((nb, j)) {
                        return;
                    }
                    let v = if t == j {
                        k as u32
                    } else {
                        if 2 * sp.carry + 1 >= carry_t.len() {
                            err = Some(TooSmall::Carry(2 * sp.carry + 2));
                            return;
                        }
                        carry_t[2 * sp.carry] = t as u32;
                        carry_t[2 * sp.carry + 1] = k as u32;
                        sp.carry += 1;
                        CARRY | (sp.carry - 1) as u32
                    };
                    if let Err(e) = push(recv, &mut nr, v, TooSmall::Recv) {
                        err = Some(e);
                    }
                });
            }
            if let Some(e) = err {
                return Err(e);
            }
            sp.recv[l] = (start, nr - start);
            // What goes to `nb` on this link: values this region owns, and values that arrived for `nb`'s
            // diagonal neighbours in earlier phases (in the order they arrived).
            let start = ns;
            for t in receivers(room, nb, a) {
                if t == usize::MAX {
                    break;
                }
                for_each_need(room, t, |k, owner, cell, dir| {
                    if err.is_some() || room.hop(owner, t, a) != Some((j, nb)) {
                        return;
                    }
                    let v = if owner == j {
                        (me.local(cell) * Q + dir) as u32
                    } else {
                        let slot = (0..sp.carry).find(|&s| {
                            carry_t[2 * s] == t as u32 && carry_t[2 * s + 1] == k as u32
                        });
                        match slot {
                            Some(s) => CARRY | s as u32,
                            None => {
                                err = Some(TooSmall::Carry(sp.carry + 1));
                                return;
                            }
                        }
                    };
                    if let Err(e) = push(send, &mut ns, v, TooSmall::Send) {
                        err = Some(e);
                    }
                });
            }
            if let Some(e) = err {
                return Err(e);
            }
            sp.send[l] = (start, ns - start);
        }
    }
    Ok(sp)
}

/// Step 1: collide every cell of region `j` in place (`f`: its populations, cell by cell x fastest, 19 each).
pub fn collide(room: &Room, j: usize, f: &mut [f64]) {
    let b = room.block(j);
    let omega = 1.0 / room.tau;
    let mut tmp = [0.0; Q];
    for z in 0..b.n[2] {
        for y in 0..b.n[1] {
            for x in 0..b.n[0] {
                let g = [
                    (b.lo[0] + x) as isize,
                    (b.lo[1] + y) as isize,
                    (b.lo[2] + z) as isize,
                ];
                let k = (x + b.n[0] * (y + b.n[1] * z)) * Q;
                post_collision(room.cell(g), &f[k..k + Q], omega, room.force, &mut tmp);
                f[k..k + Q].copy_from_slice(&tmp);
            }
        }
    }
}

/// Step 2, sending: the values for link `l`, in order, into `out` (which must hold `spans.send[l].1` values).
pub fn pack(send: &[u32], spans: &Spans, l: usize, post: &[f64], carry: &[f64], out: &mut [f64]) {
    let (s, n) = spans.send[l];
    for (o, &e) in out[..n].iter_mut().zip(&send[s..s + n]) {
        *o = if e & CARRY != 0 {
            carry[(e & !CARRY) as usize]
        } else {
            post[e as usize]
        };
    }
}

/// Step 2, receiving: the values that arrived on link `l` (`values`, in the sender's order) into the receive
/// buffer `recv_v` (one per need) and the carry slots.
pub fn unpack(
    recv: &[u32],
    spans: &Spans,
    l: usize,
    values: &[f64],
    recv_v: &mut [f64],
    carry: &mut [f64],
) {
    let (s, n) = spans.recv[l];
    for (&v, &e) in values[..n].iter().zip(&recv[s..s + n]) {
        if e & CARRY != 0 {
            carry[(e & !CARRY) as usize] = v;
        } else {
            recv_v[e as usize] = v;
        }
    }
}

/// Step 3: region `j`'s populations of the next step into `out`, from its collided populations `post` and the
/// received values `recv_v` (in [`for_each_need`] order).
pub fn stream(room: &Room, j: usize, post: &[f64], recv_v: &[f64], out: &mut [f64]) {
    let b = room.block(j);
    let mut vent = [0.0; Q];
    equilibrium(1.0, room.inlet, &mut vent);
    let mut k = 0;
    for z in 0..b.n[2] {
        for y in 0..b.n[1] {
            for x in 0..b.n[0] {
                let g = [
                    (b.lo[0] + x) as isize,
                    (b.lo[1] + y) as isize,
                    (b.lo[2] + z) as isize,
                ];
                let here = (x + b.n[0] * (y + b.n[1] * z)) * Q;
                let dst = &mut out[here..here + Q];
                match room.cell(g) {
                    Cell::Solid => dst.fill(0.0),
                    Cell::Inlet => dst.copy_from_slice(&vent),
                    Cell::Outlet => {
                        // The outlet keeps its populations through the collision: these are step n's.
                        let (_, u) = moments(&post[here..here + Q]);
                        equilibrium(1.0, u, dst);
                    }
                    Cell::Fluid => {
                        for (i, c) in C.iter().enumerate() {
                            let s = [
                                g[0] - c[0] as isize,
                                g[1] - c[1] as isize,
                                g[2] - c[2] as isize,
                            ];
                            dst[i] = if room.cell(s) == Cell::Solid {
                                post[here + opp(i)]
                            } else {
                                let p = [s[0] as usize, s[1] as usize, s[2] as usize];
                                if b.contains(p) {
                                    post[b.local(p) * Q + i]
                                } else {
                                    k += 1;
                                    recv_v[k - 1]
                                }
                            };
                        }
                    }
                }
            }
        }
    }
}

/// Region `j`'s populations at step 0 (density 1 at rest, the inlet at its velocity, zero in solid cells).
pub fn initial(room: &Room, j: usize, f: &mut [f64]) {
    let b = room.block(j);
    let mut rest = [0.0; Q];
    equilibrium(1.0, [0.0; 3], &mut rest);
    let mut vent = [0.0; Q];
    equilibrium(1.0, room.inlet, &mut vent);
    for z in 0..b.n[2] {
        for y in 0..b.n[1] {
            for x in 0..b.n[0] {
                let g = [
                    (b.lo[0] + x) as isize,
                    (b.lo[1] + y) as isize,
                    (b.lo[2] + z) as isize,
                ];
                let k = (x + b.n[0] * (y + b.n[1] * z)) * Q;
                match room.cell(g) {
                    Cell::Solid => f[k..k + Q].fill(0.0),
                    Cell::Inlet => f[k..k + Q].copy_from_slice(&vent),
                    Cell::Fluid | Cell::Outlet => f[k..k + Q].copy_from_slice(&rest),
                }
            }
        }
    }
}
