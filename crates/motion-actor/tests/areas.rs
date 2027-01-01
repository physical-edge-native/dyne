//! Six boards against one that has the whole room, the search against its definition, the limit, and late neighbours.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
use motion_actor::*;

const ROOM: (usize, usize) = (14, 9);
const W: usize = ROOM.0 * 3;
const H: usize = ROOM.1 * 3;
const SET: Setting = Setting { room: ROOM, back: 5, step_ms: 100, oldest: 10, oldest_shift: 3 };
const AHEAD: [i32; 4] = [500, 1000, 1500, 2000];
const NO_LIMIT: u32 = u32::MAX;

fn areas() -> Vec<Area> {
    [(0, 5), (5, 4)].iter().flat_map(|&(y, h)| [(0, 5), (5, 4), (9, 5)].map(|(x, w)| Area { x, y, w, h })).collect()
}

/// Two people on straight lines, noise, and a wall that stays; the same for the same number.
struct Room {
    random: u32,
    people: Vec<[i32; 4]>,
}

impl Room {
    fn new(seed: u32) -> Room {
        let mut r = Room { random: seed.wrapping_mul(2_654_435_761) | 1, people: Vec::new() };
        for _ in 0..2 {
            let p = [r.next(W as u32 * 10), r.next(H as u32 * 10), r.next(25) - 12, r.next(25) - 12];
            r.people.push(p);
        }
        r
    }

    fn next(&mut self, below: u32) -> i32 {
        self.random ^= self.random << 13;
        self.random ^= self.random >> 17;
        self.random ^= self.random << 5;
        (self.random % below) as i32
    }

    /// The picture of the next step: people of five cells across that move up to 1.2 cells per step.
    fn step(&mut self) -> Vec<u8> {
        let mut cells = vec![0u8; W * H];
        for p in &mut self.people {
            p[0] = (p[0] + p[2]).rem_euclid(W as i32 * 10);
            p[1] = (p[1] + p[3]).rem_euclid(H as i32 * 10);
        }
        for (i, c) in cells.iter_mut().enumerate() {
            let (x, y) = ((i % W) as i32 * 10 + 5, (i / W) as i32 * 10 + 5);
            let d = self.people.iter().map(|p| (x - p[0]).pow(2) + (y - p[1]).pow(2)).min().unwrap();
            *c = (255 - d / 4).max(if i % W == 20 && i / W < 6 { 200 } else { 0 }) as u8;
        }
        for c in &mut cells {
            *c = (*c as i32 + self.next(9)).min(255) as u8;
        }
        cells
    }
}

fn cut(cells: &[u8], a: Area) -> Vec<u8> {
    (a.y * 3..(a.y + a.h) * 3).flat_map(|y| cells[y * W + a.x * 3..y * W + (a.x + a.w) * 3].to_vec()).collect()
}

fn board(own: Area, neighbours: &[Area]) -> Box<Board> {
    let mut b = Box::new(Board::EMPTY);
    assert!(b.start(SET, own, neighbours, 0));
    b
}

/// Six boards, and who is a neighbour of whom: those whose areas touch, corners too.
struct Six {
    areas: Vec<Area>,
    links: Vec<Vec<usize>>,
    boards: Vec<Box<Board>>,
}

impl Six {
    fn new() -> Six {
        let areas = areas();
        let touch = |a: Area, b: Area| a != b && a.x <= b.x + b.w && b.x <= a.x + a.w && a.y <= b.y + b.h && b.y <= a.y + a.h;
        let links: Vec<Vec<usize>> = areas.iter().map(|&a| (0..6).filter(|&j| touch(a, areas[j])).collect()).collect();
        let boards = (0..6).map(|i| board(areas[i], &links[i].iter().map(|&j| areas[j]).collect::<Vec<_>>())).collect();
        Six { areas, links, boards }
    }

    /// One exchange: every board's message to every neighbour for which `arrives` is true.
    fn exchange(&mut self, step: u32, arrives: &mut impl FnMut(usize, usize) -> bool) {
        for from in 0..6 {
            for to in self.links[from].clone() {
                let link = self.links[from].iter().position(|&j| j == to).unwrap();
                let mut m = [0u8; MAX_CELLS];
                let b = &self.boards[from];
                let n = b.cells_for(link, &mut m);
                if arrives(from, to) {
                    let link = self.links[to].iter().position(|&j| j == from).unwrap();
                    let b = &mut self.boards[to];
                    assert!(b.take_cells(link, step, &m[..n]));
                }
            }
        }
    }

    fn step(&mut self, step: u32, cells: &[u8], limit: u32, on: &[bool; 6], mut arrives: impl FnMut(usize, usize) -> bool) -> Vec<(u32, u32)> {
        let on = *on;
        for i in (0..6).filter(|&i| on[i]) {
            assert!(self.boards[i].begin(step, &cut(cells, self.areas[i])));
        }
        self.exchange(step, &mut |a, b| on[a] && on[b] && arrives(a, b));
        (0..6).map(|i| if on[i] { self.boards[i].search(limit) } else { (0, 0) }).collect()
    }

    /// All boards' predictions in one picture, as the computer does that puts them together.
    fn predict(&self, ahead: i32) -> Vec<u8> {
        let mut all = vec![0u8; W * H];
        self.boards.iter().for_each(|b| b.predict(ahead, &mut all));
        all
    }
}

/// The definition: every shift in full, the smallest mean square plus 0.0002 per cell, no early end.
fn by_definition(now: &[u8], old: &[u8], px: usize, py: usize) -> (i32, i32) {
    let (mut best, mut at) = (u64::MAX, (0, 0));
    for sy in -REACH..=REACH {
        for sx in -REACH..=REACH {
            let (mut e, mut n) = (0u64, 0u64);
            for y in (py as i32 * 3 - 3).max(0)..(py as i32 * 3 + 6).min(H as i32) {
                for x in (px as i32 * 3 - 3).max(0)..(px as i32 * 3 + 6).min(W as i32) {
                    let (ox, oy) = (x - sx, y - sy);
                    let inside = ox >= 0 && oy >= 0 && ox < W as i32 && oy < H as i32;
                    let o = if inside { old[oy as usize * W + ox as usize] as i64 } else { 0 };
                    e += (now[y as usize * W + x as usize] as i64 - o).pow(2) as u64;
                    n += 1;
                }
            }
            e += n * (0.0002 * 65025.0 * f64::from(sx * sx + sy * sy).sqrt()) as u64;
            if e < best {
                (best, at) = (e, (sx, sy));
            }
        }
    }
    at
}

#[test]
fn six_boards_give_the_bits_of_one() {
    let whole = Area { x: 0, y: 0, w: ROOM.0, h: ROOM.1 };
    let mut moved = 0;
    for seed in 0..6 {
        let (mut room, mut one, mut six) = (Room::new(seed), board(whole, &[]), Six::new());
        for step in 0..40 {
            let cells = room.step();
            assert!(one.begin(step, &cells));
            one.search(NO_LIMIT);
            six.step(step, &cells, NO_LIMIT, &[true; 6], |_, _| true);
            for ahead in AHEAD {
                let mut want = vec![0u8; W * H];
                one.predict(ahead, &mut want);
                assert!(six.predict(ahead) == want, "seed {seed}, step {step}, {ahead} ms");
                moved += u32::from(step > 5 && want != cells);
            }
        }
    }
    assert!(moved > 100, "something moves: {moved}");
}

#[test]
fn the_shifts_are_those_of_the_definition() {
    let whole = Area { x: 0, y: 0, w: ROOM.0, h: ROOM.1 };
    let (mut compared, mut moving) = (0, 0);
    for seed in 10..14 {
        let (mut room, mut one, mut past) = (Room::new(seed), board(whole, &[]), Vec::new());
        for step in 0..30u32 {
            past.push(room.step());
            assert!(one.begin(step, past.last().unwrap()));
            one.search(NO_LIMIT);
            if step < 5 {
                continue;
            }
            // the prediction for the time between the two pictures moves a patch by its shift: read it from there
            let (now, old) = (&past[step as usize], &past[step as usize - 5]);
            let mut want = vec![0u8; W * H];
            for p in 0..ROOM.0 * ROOM.1 {
                let (px, py) = (p % ROOM.0, p / ROOM.0);
                let inside = |i: usize| ((py * 3 + i / 3) * W + px * 3 + i % 3, (px * 3 + i % 3) as i32, (py * 3 + i / 3) as i32);
                let something = (0..9).any(|i| now[inside(i).0] > SOMETHING);
                let (sx, sy) = if something { by_definition(now, old, px, py) } else { (0, 0) };
                compared += u32::from(something);
                moving += u32::from((sx, sy) != (0, 0));
                for i in 0..9 {
                    let (at, x, y) = inside(i);
                    if (0..W as i32).contains(&(x + sx)) && (0..H as i32).contains(&(y + sy)) {
                        let to = &mut want[(y + sy) as usize * W + (x + sx) as usize];
                        *to = (*to).max(now[at]);
                    }
                }
            }
            let mut got = vec![0u8; W * H];
            one.predict(500, &mut got);
            assert!(got == want, "seed {seed}, step {step}");
        }
    }
    println!("{compared} patches compared, {moving} of them moving");
    assert!(moving > 100);
}

#[test]
fn the_limit_holds_and_no_patch_waits_for_ever() {
    const LIMIT: u32 = 100;
    let (mut room, mut six) = (Room::new(3), Six::new());
    let mut left_over = 0;
    for step in 0..60 {
        for (rows, left) in six.step(step, &room.step(), LIMIT, &[true; 6], |_, _| true) {
            // a shift that is begun is compared to its end: eight rows more at most
            assert!(rows <= LIMIT + 8, "{rows}");
            left_over += left;
        }
    }
    assert!(left_over > 100, "the limit is reached: {left_over}");
    // everything stands still: all patches have their turn after some steps, and nothing moves any more
    let cells = room.step();
    for step in 60..120 {
        six.step(step, &cells, LIMIT, &[true; 6], |_, _| true);
    }
    assert!(six.predict(2000) == cells);
}

#[test]
fn nothing_vanishes_at_a_border_when_cells_come_a_step_late() {
    // something of 4 by 4 cells goes through the upper three areas at half a cell per step; all messages come one step late
    let picture = |step: u32| -> Vec<u8> {
        let x0 = step as usize / 2;
        (0..W * H).map(|i| if (x0..x0 + 4).contains(&(i % W)) && (6..10).contains(&(i / W)) { 230 } else { 0 }).collect()
    };
    let (mut six, mut late) = (Six::new(), Vec::new());
    for step in 0..50u32 {
        let cells = picture(step);
        for (b, &a) in six.boards.iter_mut().zip(&six.areas) {
            assert!(b.begin(step, &cut(&cells, a)));
        }
        for (to, link, from, m) in std::mem::take(&mut late) {
            let (to, link, from, m): (usize, usize, u32, Vec<u8>) = (to, link, from, m);
            assert!(six.boards[to].take_cells(link, from, &m) && !six.boards[to].take_cells(link, from, &m), "a second copy is not used");
            assert_eq!(six.boards[to].age(link), Some(1));
        }
        for from in 0..6 {
            for (l, &to) in six.links[from].iter().enumerate() {
                let mut m = [0u8; MAX_CELLS];
                let n = six.boards[from].cells_for(l, &mut m);
                late.push((to, six.links[to].iter().position(|&j| j == from).unwrap(), step, m[..n].to_vec()));
            }
        }
        six.boards.iter_mut().for_each(|b| { b.search(NO_LIMIT); });
        if step < 8 {
            continue;
        }
        for ahead in AHEAD {
            // where it will be, give or take the rounding of half a cell in five steps
            let want = (step as i32 + ahead / 100) / 2;
            let found: Vec<i32> = six.predict(ahead).iter().enumerate().filter(|(_, &v)| v == 230).map(|(i, _)| (i % W) as i32).collect();
            assert!(found.len() >= 12 || want + 4 > W as i32, "step {step}, {ahead} ms: {} cells", found.len());
            assert!(found.iter().all(|x| (want - 4..want + 8).contains(x)), "step {step}, {ahead} ms: {found:?}, expected from {want}");
        }
    }
}

#[test]
fn a_neighbour_that_is_off_counts_as_unknown_and_the_others_go_on() {
    let (mut room, mut six, mut all) = (Room::new(5), Six::new(), Six::new());
    let mut on = [true; 6];
    for step in 0..40 {
        on[5] = step < 15;
        let cells = room.step();
        six.step(step, &cells, NO_LIMIT, &on, |_, _| true);
        all.step(step, &cells, NO_LIMIT, &[true; 6], |_, _| true);
        for i in 0..5 {
            for (l, &j) in six.links[i].iter().enumerate() {
                let want = if j != 5 || step < 15 { Some(0) } else { Some(step - 14).filter(|&a| a <= SET.oldest) };
                assert_eq!(six.boards[i].age(l), want, "board {i}, step {step}");
            }
        }
    }
    // areas 0 and 3 do not touch area 5: the same bits as with all boards on
    for i in [0, 3] {
        let (mut a, mut b) = (vec![0; W * H], vec![0; W * H]);
        six.boards[i].predict(2000, &mut a);
        all.boards[i].predict(2000, &mut b);
        assert!(a == b, "area {i}");
    }
    // it comes back, with a new run of its own that begins at the others' step
    let links: Vec<Area> = six.links[5].iter().map(|&j| areas()[j]).collect();
    assert!(six.boards[5].start(SET, areas()[5], &links, 40));
    for step in 40..60 {
        let cells = room.step();
        six.step(step, &cells, NO_LIMIT, &[true; 6], |_, _| true);
        all.step(step, &cells, NO_LIMIT, &[true; 6], |_, _| true);
    }
    assert!(six.predict(2000) == all.predict(2000), "as if it had never been off");
}

#[test]
fn what_does_not_fit_is_refused() {
    let mut b = Box::new(Board::EMPTY);
    let own = Area { x: 0, y: 0, w: 5, h: 5 };
    assert!(!b.start(Setting { back: PICTURES, ..SET }, own, &[], 0));
    assert!(!b.start(Setting { room: (20, 20), ..SET }, own, &[], 0));
    assert!(!b.start(SET, Area { x: 10, ..own }, &[], 0));
    assert!(b.start(SET, own, &[areas()[1]], 0));
    assert!(!b.begin(0, &[0; 10]) && b.begin(0, &[0; 225]));
    assert!(!b.take_cells(0, 0, &[0; 3]));
}
