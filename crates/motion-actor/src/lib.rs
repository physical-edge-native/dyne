//! Constant-velocity prediction of what moves in a room, for one area of it (issues #656 and #666).
//!
//! A room is a grid of cells, and a cell's occupancy is one byte: 0 is certainly free, 255 certainly occupied. Three by three cells are a patch. Every patch with something in it gets the shift, up to [`REACH`] cells
//! along x and y, that maps the picture of some steps ago best on the present one, in the 9 by 9 cells around it. The
//! prediction moves the patch's cells on with that shift, [`FAR`] cells at most.
//!
//! A room may be divided among boards, a [`Board`] each. In a step a board
//!
//! 1. takes the present picture of its own area ([`Board::begin`]),
//! 2. gives every neighbour the cells near it, and takes theirs,
//! 3. looks for the shifts of its own patches ([`Board::search`]), with a limit on the work,
//! 4. gives every neighbour the shifts near it, and takes theirs,
//! 5. predicts ([`Board::predict`]).
//!
//! If all exchange in step and the limit is not reached, the boards together give the bits of one board that has the whole
//! room. If a neighbour's values are late, its newest ones are used, moved on by their age; if they are older than a limit,
//! nothing comes from its area, and [`Board::age`] says so. The limit on the work is counted in rows of cells compared, not
//! in time, so that a step that was recorded can be computed again. Patches the limit leaves over keep their last shift
//! and come first in the next step; one whose shift is too old stays where it is, and [`Board::waiting`] counts it.
//!
//! Whole numbers only: the same bits on every machine, and no mathematical functions. No heap.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg_attr(target_arch = "wasm32", no_std)]

/// Cells of the largest room.
pub const MAX_CELLS: usize = 1296;
const MAX_PATCHES: usize = MAX_CELLS / 9;
/// Pictures kept: the present one and up to eight steps back.
pub const PICTURES: usize = 9;
/// Largest shift along x or y between the two pictures, in cells.
pub const REACH: i32 = 6;
/// Nothing is moved on farther than this along x or y, in cells. So far into its neighbours a board must see.
pub const FAR: i32 = 12;
/// Neighbours of a board.
pub const MAX_LINKS: usize = 8;
/// What a cell nothing is known about counts as when two pictures are compared. It is never given out as a prediction.
pub const UNKNOWN: u8 = 127;
/// A patch has something in it if one of its cells is above this (0.3).
pub const SOMETHING: u8 = 76;

const SIDE: i32 = 2 * REACH + 1;
const SHIFTS: usize = (SIDE * SIDE) as usize;
/// As a step, and as an age in a message: no shift was found.
const NEVER: u32 = u32::MAX;
const NO_AGE: u8 = u8::MAX;
const NO_SHIFT: u8 = (SHIFTS / 2) as u8;

/// An area in patches: its first column and row, its width and height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Area {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// What a run keeps the same.
#[derive(Clone, Copy, Debug)]
pub struct Setting {
    /// The room, in patches.
    pub room: (usize, usize),
    /// Steps between the two pictures compared, 1 to [`PICTURES`] - 1.
    pub back: usize,
    /// Length of a step (ms).
    pub step_ms: i32,
    /// A neighbour's values that are older than so many steps are not used.
    pub oldest: u32,
    /// A shift that was found longer ago than so many steps is not used.
    pub oldest_shift: u32,
}

#[derive(Clone, Copy)]
struct Link {
    area: Area,
    /// The step of the newest cells and of the newest shifts, or none yet.
    cells: Option<u32>,
    shifts: Option<u32>,
}

/// One board's part of the work.
pub struct Board {
    set: Setting,
    own: Area,
    links: [Link; MAX_LINKS],
    n_links: usize,
    step: u32,
    /// Pictures of the room, as far as known here; `PICTURES` of them in turn.
    picture: [[u8; MAX_CELLS]; PICTURES],
    /// Shift of every patch, by its number: row * SIDE + column, [`NO_SHIFT`] = it stays.
    shift: [u8; MAX_PATCHES],
    /// The step each was found in, [`NEVER`] = not yet.
    found: [u32; MAX_PATCHES],
    /// The first step: before `back` more, there is nothing to compare with.
    began: u32,
    /// The own patch the next search starts with.
    first: usize,
    /// The shifts from the nearest to the farthest, and what each costs per cell.
    order: [u8; SHIFTS],
    cost: [u32; SHIFTS],
}

fn root(x: u64) -> u64 {
    // Newton's steps from above
    if x < 2 {
        return x;
    }
    let mut r = 1 << (32 - x.leading_zeros() / 2);
    loop {
        let next = (r + x / r) / 2;
        if next >= r {
            return r;
        }
        r = next;
    }
}

fn squares(a: &[u8]) -> u32 {
    a.iter().map(|&a| a as u32 * a as u32).sum()
}

fn of_shift(k: u8) -> (i32, i32) {
    (k as i32 % SIDE - REACH, k as i32 / SIDE - REACH)
}

/// The cells of `a` that are within [`FAR`] cells of `b`: first column and row, and the ones after the last. A multiple of
/// three each.
fn near(a: Area, b: Area) -> (usize, usize, usize, usize) {
    let far = FAR as usize;
    ((a.x * 3).max((b.x * 3).saturating_sub(far)), (a.y * 3).max((b.y * 3).saturating_sub(far)),
     ((a.x + a.w) * 3).min((b.x + b.w) * 3 + far), ((a.y + a.h) * 3).min((b.y + b.h) * 3 + far))
}

/// The place of every row of a rectangle in a picture `width` cells wide.
fn for_rows(width: usize, (x0, y0, x1, y1): (usize, usize, usize, usize), mut f: impl FnMut(usize)) {
    if x1 > x0 {
        (y0..y1.max(y0)).for_each(|y| f(y * width + x0));
    }
}

impl Board {
    pub const EMPTY: Board = Board {
        set: Setting { room: (0, 0), back: 1, step_ms: 1, oldest: 0, oldest_shift: 0 },
        own: Area { x: 0, y: 0, w: 0, h: 0 },
        links: [Link { area: Area { x: 0, y: 0, w: 0, h: 0 }, cells: None, shifts: None }; MAX_LINKS],
        n_links: 0,
        step: 0,
        picture: [[0; MAX_CELLS]; PICTURES],
        shift: [0; MAX_PATCHES],
        found: [NEVER; MAX_PATCHES],
        began: 0,
        first: 0,
        order: [0; SHIFTS],
        cost: [0; SHIFTS],
    };

    /// Prepares the board that has `own`; false if something does not fit. Its first step is `step`.
    pub fn start(&mut self, set: Setting, own: Area, neighbours: &[Area], step: u32) -> bool {
        let inside = |a: &Area| a.w > 0 && a.h > 0 && a.x + a.w <= set.room.0 && a.y + a.h <= set.room.1;
        if set.room.0 * set.room.1 > MAX_PATCHES || set.back == 0 || set.back >= PICTURES || set.step_ms <= 0
            || neighbours.len() > MAX_LINKS || !inside(&own) || !neighbours.iter().all(inside)
        {
            return false;
        }
        (self.set, self.own, self.n_links, self.step, self.first) = (set, own, neighbours.len(), step, 0);
        for (l, &area) in self.links.iter_mut().zip(neighbours) {
            *l = Link { area, cells: None, shifts: None };
        }
        // (each in its place: a board's stack is small)
        self.picture.iter_mut().for_each(|p| p.fill(UNKNOWN));
        self.shift.fill(NO_SHIFT);
        self.found.fill(NEVER);
        self.began = step;
        for k in 0..SHIFTS {
            let (x, y) = of_shift(k as u8);
            // 0.0002 per cell of length, in squares of occupancy of 255 * 255
            self.cost[k] = (root(13_005 * 13_005 * (x * x + y * y) as u64) / 1000) as u32;
            self.order[k] = k as u8;
        }
        for i in 1..SHIFTS {
            let mut j = i;
            while j > 0 && self.cost[self.order[j - 1] as usize] > self.cost[self.order[j] as usize] {
                self.order.swap(j, j - 1);
                j -= 1;
            }
        }
        true
    }

    /// Bytes of the own area's picture, and of a prediction.
    pub fn own_cells(&self) -> usize {
        self.own.w * self.own.h * 9
    }

    fn slot(&self, step: u32) -> usize {
        step as usize % PICTURES
    }

    /// Starts step `step` with the present picture of the own area, row by row. Steps that were left out keep the picture
    /// before them.
    pub fn begin(&mut self, step: u32, cells: &[u8]) -> bool {
        if cells.len() != self.own_cells() || step < self.step {
            return false;
        }
        let missed = (step - self.step).min(PICTURES as u32);
        for s in step - missed..step {
            self.picture[(s as usize + 1) % PICTURES] = self.picture[s as usize % PICTURES];
        }
        self.step = step;
        let (at, w) = (self.slot(step), self.own.w * 3);
        let own = (self.own.x * 3, self.own.y * 3, self.own.x * 3 + w, (self.own.y + self.own.h) * 3);
        let width = self.set.room.0 * 3;
        let picture = &mut self.picture[at];
        let mut rows = cells.chunks_exact(w);
        for_rows(width, own, |i| picture[i..i + w].copy_from_slice(rows.next().unwrap_or(&[])));
        for l in &self.links[..self.n_links] {
            if l.cells.is_none_or(|s| step.saturating_sub(s) > self.set.oldest) {
                let r = near(l.area, self.own);
                for_rows(width, r, |i| picture[i..i + r.2 - r.0].fill(UNKNOWN));
            }
        }
        true
    }

    /// The cells neighbour `link` needs, into `out`; how many. To be called after [`Board::begin`].
    pub fn cells_for(&self, link: usize, out: &mut [u8]) -> usize {
        let r = near(self.own, self.links[link].area);
        let (picture, w, mut n) = (&self.picture[self.slot(self.step)], r.2 - r.0, 0);
        for_rows(self.set.room.0 * 3, r, |i| {
            out[n..n + w].copy_from_slice(&picture[i..i + w]);
            n += w;
        });
        n
    }

    /// The step of values that are taken: newer than `last`, and not from before the limit. A neighbour whose clock is
    /// ahead counts as being in the same step.
    fn taken(&self, last: Option<u32>, step: u32) -> bool {
        last.is_none_or(|l| step > l) && self.step.saturating_sub(step) <= self.set.oldest
    }

    /// Takes the cells neighbour `link` sent in its step `step`; false if they are not used.
    pub fn take_cells(&mut self, link: usize, step: u32, cells: &[u8]) -> bool {
        let r = near(self.links[link].area, self.own);
        let w = r.2.saturating_sub(r.0);
        if !self.taken(self.links[link].cells, step) || w == 0 || cells.len() != w * r.3.saturating_sub(r.1) {
            return false;
        }
        self.links[link].cells = Some(step);
        // into the picture of their step, and until something newer comes into those after it
        let age = self.step.saturating_sub(step).min(PICTURES as u32 - 1).min(self.step);
        for s in self.step - age..=self.step {
            let at = self.slot(s);
            for (y, row) in cells.chunks_exact(w).enumerate() {
                let i = (r.1 + y) * self.set.room.0 * 3 + r.0;
                self.picture[at][i..i + w].copy_from_slice(row);
            }
        }
        true
    }

    /// Finds the shifts of the own patches with something in them, comparing at most about `limit` rows of cells: a patch
    /// that is begun gets the best shift found until then. Returns the rows compared and the patches left over. In the
    /// first steps there is no earlier picture, and everything stays.
    pub fn search(&mut self, limit: u32) -> (u32, u32) {
        let (n, mut rows, mut left) = (self.own.w * self.own.h, 0, 0);
        if self.step - self.began < self.set.back as u32 {
            return (0, 0);
        }
        let start = self.first;
        for i in 0..n {
            let q = (start + i) % n;
            let (px, py) = (self.own.x + q % self.own.w, self.own.y + q / self.own.w);
            let p = py * self.set.room.0 + px;
            if !self.something(px, py) {
                (self.shift[p], self.found[p]) = (NO_SHIFT, self.step);
            } else if rows >= limit {
                if left == 0 {
                    self.first = q;
                }
                left += 1;
            } else {
                (self.shift[p], self.found[p]) = (self.best(px, py, self.shift[p], limit, &mut rows), self.step);
            }
        }
        (rows, left)
    }

    /// The shift that is used for patch `p`: none if it is too old.
    fn used(&self, p: usize) -> u8 {
        if self.found[p] == NEVER || self.step.saturating_sub(self.found[p]) > self.set.oldest_shift {
            NO_SHIFT
        } else {
            self.shift[p]
        }
    }

    /// Own patches with something in them that stay where they are because their shift is too old, or not found yet.
    pub fn waiting(&self) -> u32 {
        let o = self.own;
        let late = |p: usize| self.found[p] == NEVER || self.step - self.found[p] > self.set.oldest_shift;
        (o.y..o.y + o.h).flat_map(|y| (o.x..o.x + o.w).map(move |x| (x, y)))
            .filter(|&(x, y)| late(y * self.set.room.0 + x) && self.something(x, y))
            .count() as u32
    }

    fn something(&self, px: usize, py: usize) -> bool {
        let (now, width) = (&self.picture[self.slot(self.step)], self.set.room.0 * 3);
        (0..3).any(|y| {
            let i = (py * 3 + y) * width + px * 3;
            now[i..i + 3].iter().any(|&v| v > SOMETHING)
        })
    }

    /// The shift with the smallest sum of squares and cost, of equal ones the smallest number. It begins with the last
    /// one, then from the nearest outwards; a shift is given up as soon as it is worse than the best.
    fn best(&self, px: usize, py: usize, last: u8, limit: u32, rows: &mut u32) -> u8 {
        let (width, height) = (self.set.room.0 * 3, self.set.room.1 * 3);
        let now = &self.picture[self.slot(self.step)];
        let old = &self.picture[(self.step as usize + PICTURES * 2 - self.set.back) % PICTURES];
        let (x0, x1) = ((px * 3).saturating_sub(3), (px * 3 + 6).min(width));
        let (y0, y1) = ((py * 3).saturating_sub(3), (py * 3 + 6).min(height));
        let n = ((x1 - x0) * (y1 - y0)) as u32;
        let (mut best, mut at) = (u32::MAX, last);
        for o in 0..=SHIFTS {
            let k = if o == 0 { last } else { self.order[o - 1] };
            let mut e = self.cost[k as usize] * n;
            if o > 0 && (e > best || *rows >= limit) {
                break;
            }
            let (sx, sy) = of_shift(k);
            // the middle rows first: they differ most
            for i in 0..9usize {
                let h = i.div_ceil(2);
                let y = if i % 2 == 1 { py * 3 + 1 + h } else { (py * 3 + 1).wrapping_sub(h) };
                if y < y0 || y >= y1 {
                    continue;
                }
                *rows += 1;
                let a = &now[y * width + x0..y * width + x1];
                let from = y as i32 - sy;
                // the columns of `a` whose earlier place is inside the room; outside it nothing was
                let c0 = (sx - x0 as i32).clamp(0, a.len() as i32) as usize;
                let c1 = (width as i32 + sx - x0 as i32).clamp(0, a.len() as i32) as usize;
                if from < 0 || from >= height as i32 {
                    e += squares(a);
                } else {
                    let b = from as usize * width + (x0 as i32 - sx + c0 as i32) as usize;
                    for (&a, &b) in a[c0..c1].iter().zip(&old[b..b + c1 - c0]) {
                        let d = a as i32 - b as i32;
                        e += (d * d) as u32;
                    }
                    e += squares(&a[..c0]) + squares(&a[c1..]);
                }
                if e > best {
                    break;
                }
            }
            if e < best || (e == best && k < at) {
                (best, at) = (e, k);
            }
        }
        at
    }

    /// The shifts neighbour `link` needs, into `out`: two bytes per patch, the shift and the steps since it was found.
    /// How many bytes. To be called after [`Board::search`].
    pub fn shifts_for(&self, link: usize, out: &mut [u8]) -> usize {
        let (x0, y0, x1, y1) = near(self.own, self.links[link].area);
        let mut n = 0;
        for y in y0 / 3..y1 / 3 {
            for x in x0 / 3..x1 / 3 {
                let p = y * self.set.room.0 + x;
                out[n] = self.shift[p];
                out[n + 1] = if self.found[p] == NEVER { NO_AGE } else { (self.step - self.found[p]).min(NO_AGE as u32) as u8 };
                n += 2;
            }
        }
        n
    }

    /// Takes the shifts neighbour `link` sent in its step `step`; false if they are not used.
    pub fn take_shifts(&mut self, link: usize, step: u32, shifts: &[u8]) -> bool {
        let (x0, y0, x1, y1) = near(self.links[link].area, self.own);
        let (w, h) = (x1.saturating_sub(x0) / 3, y1.saturating_sub(y0) / 3);
        if !self.taken(self.links[link].shifts, step) || shifts.len() != 2 * w * h
            || shifts.chunks_exact(2).any(|s| s[0] as usize >= SHIFTS)
        {
            return false;
        }
        self.links[link].shifts = Some(step);
        for (i, s) in shifts.chunks_exact(2).enumerate() {
            let p = (y0 / 3 + i / w) * self.set.room.0 + x0 / 3 + i % w;
            self.shift[p] = s[0];
            self.found[p] = if s[1] == NO_AGE { NEVER } else { step.saturating_sub(s[1] as u32) };
        }
        true
    }

    /// Steps since neighbour `link` sent its newest cells, or none within the limit.
    pub fn age(&self, link: usize) -> Option<u32> {
        self.links[link].cells.map(|s| self.step.saturating_sub(s)).filter(|&a| a <= self.set.oldest)
    }

    /// The occupancy of the own area `ahead_ms` from now, row by row into `out`.
    pub fn predict(&self, ahead_ms: i32, out: &mut [u8]) {
        out[..self.own_cells()].fill(0);
        let o = self.own;
        self.move_on((o.x * 3, o.y * 3, (o.x + o.w) * 3, (o.y + o.h) * 3), ahead_ms, out);
        for l in 0..self.n_links {
            if let Some(age) = self.age(l) {
                self.move_on(near(self.links[l].area, o), ahead_ms + age as i32 * self.set.step_ms, out);
            }
        }
    }

    fn move_on(&self, (x0, y0, x1, y1): (usize, usize, usize, usize), ms: i32, out: &mut [u8]) {
        let (now, width) = (&self.picture[self.slot(self.step)], self.set.room.0 * 3);
        let between = self.set.back as i32 * self.set.step_ms;
        // to the nearest cell, halves away from zero
        let far = |s: i32| ((2 * s.abs() * ms + between) / (2 * between)).min(FAR) * s.signum();
        let (left, top, w, h) = ((self.own.x * 3) as i32, (self.own.y * 3) as i32, (self.own.w * 3) as i32, (self.own.h * 3) as i32);
        for py in y0 / 3..y1 / 3 {
            for px in x0 / 3..x1 / 3 {
                let (sx, sy) = of_shift(self.used(py * self.set.room.0 + px));
                // the patch's new place in the own area, and the part of it that is inside
                let (x, y) = ((px * 3) as i32 + far(sx) - left, (py * 3) as i32 + far(sy) - top);
                let (c0, c1) = ((-x).max(0), (w - x).min(3));
                if c0 >= c1 {
                    continue;
                }
                for r in (-y).max(0)..(h - y).min(3) {
                    let from = (py * 3 + r as usize) * width + px * 3 + c0 as usize;
                    let (to, n) = (((y + r) * w + x + c0) as usize, (c1 - c0) as usize);
                    for (cell, &v) in out[to..to + n].iter_mut().zip(&now[from..from + n]) {
                        *cell = (*cell).max(v);
                    }
                }
            }
        }
    }
}

/// The bare functions of the module, for counting its instructions. The interface the boards' firmware uses comes with its
/// realtime mode (issue #656).
#[cfg(target_arch = "wasm32")]
mod module {
    use super::*;

    #[panic_handler]
    fn panic(_: &core::panic::PanicInfo) -> ! {
        core::arch::wasm32::unreachable()
    }

    static mut BOARD: Board = Board::EMPTY;
    static mut BUFFER: [u8; MAX_CELLS] = [0; MAX_CELLS];

    // (a module has one thread, and no function here calls another)
    #[allow(static_mut_refs)]
    fn parts() -> (&'static mut Board, &'static mut [u8]) {
        unsafe { (&mut BOARD, &mut BUFFER) }
    }

    #[no_mangle]
    pub extern "C" fn buffer() -> *mut u8 {
        parts().1.as_mut_ptr()
    }

    /// The buffer holds the areas, four bytes each, the own one first.
    #[no_mangle]
    pub extern "C" fn start(room_w: u32, room_h: u32, back: u32, step_ms: i32, oldest: u32, oldest_shift: u32, areas: u32) -> i32 {
        let (board, b) = parts();
        let area = |i: usize| Area { x: b[i * 4] as usize, y: b[i * 4 + 1] as usize, w: b[i * 4 + 2] as usize, h: b[i * 4 + 3] as usize };
        let mut near = [area(0); MAX_LINKS];
        let n = (areas as usize).saturating_sub(1).min(MAX_LINKS);
        (0..n).for_each(|i| near[i] = area(i + 1));
        let set = Setting { room: (room_w as usize, room_h as usize), back: back as usize, step_ms, oldest, oldest_shift };
        board.start(set, area(0), &near[..n], 0) as i32
    }

    #[no_mangle]
    pub extern "C" fn begin(step: u32) -> i32 {
        let (board, b) = parts();
        let n = board.own_cells();
        board.begin(step, &b[..n]) as i32
    }

    #[no_mangle]
    pub extern "C" fn cells_for(link: u32) -> u32 {
        let (board, b) = parts();
        board.cells_for(link as usize, b) as u32
    }

    #[no_mangle]
    pub extern "C" fn take_cells(link: u32, step: u32, n: u32) -> i32 {
        let (board, b) = parts();
        board.take_cells(link as usize, step, &b[..n as usize]) as i32
    }

    #[no_mangle]
    pub extern "C" fn search(limit: u32) -> u32 {
        parts().0.search(limit).0
    }

    #[no_mangle]
    pub extern "C" fn shifts_for(link: u32) -> u32 {
        let (board, b) = parts();
        board.shifts_for(link as usize, b) as u32
    }

    #[no_mangle]
    pub extern "C" fn take_shifts(link: u32, step: u32, n: u32) -> i32 {
        let (board, b) = parts();
        board.take_shifts(link as usize, step, &b[..n as usize]) as i32
    }

    #[no_mangle]
    pub extern "C" fn predict(ahead_ms: i32) {
        let (board, b) = parts();
        board.predict(ahead_ms, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWN: Area = Area { x: 0, y: 0, w: 4, h: 3 };
    const NEXT: Area = Area { x: 4, y: 0, w: 2, h: 3 };
    const SET: Setting = Setting { room: (6, 3), back: 2, step_ms: 100, oldest: 3, oldest_shift: 2 };

    fn board(neighbours: &[Area]) -> Box<Board> {
        let mut b = Box::new(Board::EMPTY);
        assert!(b.start(SET, OWN, neighbours, 0));
        b
    }

    #[test]
    fn every_patch_has_its_turn() {
        // all patches have a wrong shift in a picture that stands still, and the work is enough for one of them
        let mut b = board(&[]);
        let cells: Vec<u8> = (0..108).map(|i| 100 + i as u8 * 37 % 100).collect();
        (0..3).for_each(|step| assert!(b.begin(step, &cells)));
        b.shift = [0; MAX_PATCHES];
        b.found = [2; MAX_PATCHES];
        for step in 3..15 {
            assert!(b.begin(step, &cells));
            assert_eq!(b.search(11).1, 11, "patches left over in step {step}");
            // a shift lasts two steps: three patches have a fresh one, the others wait
            assert_eq!(b.waiting(), if step < 5 { 0 } else { 9 }, "step {step}");
        }
        for p in (0..3).flat_map(|y| (0..4).map(move |x| y * 6 + x)) {
            assert_eq!(b.shift[p], NO_SHIFT, "patch {p}");
        }
    }

    #[test]
    fn of_equal_shifts_the_smallest_number_is_taken() {
        // one column now, and the same one two cells to the left and to the right before
        let mut b = board(&[]);
        let columns = |on: &[usize]| -> Vec<u8> { (0..108).map(|i| if on.contains(&(i % 12)) { 200 } else { 0 }).collect() };
        for (step, on) in [[2, 6], [2, 6], [4, 4]].iter().enumerate() {
            assert!(b.begin(step as u32, &columns(on)));
        }
        for last in [NO_SHIFT, NO_SHIFT - 2, NO_SHIFT + 2] {
            b.shift = [last; MAX_PATCHES];
            b.search(u32::MAX);
            assert_eq!(b.shift[7], NO_SHIFT - 2, "begun with {last}");
        }
    }

    #[test]
    fn cells_of_a_neighbour_that_is_silent_become_unknown() {
        let mut b = board(&[NEXT]);
        let place = 12; // the first cell of the neighbour's area
        for step in 0..8 {
            assert!(b.begin(step, &[9; 108]));
            if step == 2 {
                assert!(b.take_cells(0, step, &[50; 54]));
            }
            let want = if (2..=5).contains(&step) { 50 } else { UNKNOWN };
            assert_eq!(b.picture[b.slot(step)][place], want, "step {step}");
        }
        assert!(!b.take_cells(0, 3, &[50; 54]), "too old by now");
    }
}
