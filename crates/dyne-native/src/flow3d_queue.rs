//! A work queue for [`crate::flow3d`]: regions kept in memory or on disk, advanced one step at a
//! time by worker threads in any order their dependencies allow (issue #487, G1 step b; design
//! record `docs/design/2026-12-18-g1-room-airflow.md`, section 2).
//!
//! # How it runs
//!
//! Each region's populations are kept in a [`Store`] in two copies, one per parity of the step
//! number. One task advances one region by one step: it reads the region's copy for step `n` and the
//! one-cell shell from its neighbours' copies for step `n`, and writes the region's copy for step
//! `n + 1` over its copy for step `n − 1`. A task for region `j` at step `n` is **ready** when every
//! neighbour of `j` has completed `n` or `n + 1` steps: then the neighbours' step-`n` copies exist and
//! no neighbour still needs `j`'s step-`n − 1` copy. The region with the fewest completed steps is
//! always ready, so the queue never stalls.
//!
//! Worker threads take ready tasks; which ready task is taken next is drawn from a seeded random
//! sequence ([`QueueOptions::seed`]), and thread timing changes the order further. Every task is a
//! pure function of what it reads ([`crate::flow3d::step_region`]), so **the result is the same bits
//! whatever the order, the number of workers or the split** — this is what the tests and G1's large
//! run check.
//!
//! With a [`DiskStore`], only the regions being worked on are in memory, so a state larger than the
//! PC's memory runs. Each step reads and writes the whole state once; temporal blocking (several
//! steps per load, design record section 2) is a later step.

use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, RwLock};
use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::decomp::split;
use crate::flow3d::{initial, shell, step_region, Flow3dProblem, Region, Q};

/// A split of the grid into `parts[0] × parts[1] × parts[2]` regions (x fastest, as
/// [`crate::flow3d::regions`]), with the owner of every cell.
#[derive(Debug, Clone)]
pub struct Tiling {
    n: [usize; 3],
    parts: [usize; 3],
    bounds: [Vec<(usize, usize)>; 3],
    regions: Vec<Region>,
}

impl Tiling {
    /// Split a grid of `n` cells into `parts` regions per axis, as evenly as possible.
    pub fn new(n: [usize; 3], parts: [usize; 3]) -> Self {
        let bounds = [split(n[0], parts[0]), split(n[1], parts[1]), split(n[2], parts[2])];
        let regions = crate::flow3d::regions(n, parts);
        Tiling { n, parts, bounds, regions }
    }

    /// The regions, in index order.
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }

    /// The index of the region that holds cell `p`.
    pub fn owner(&self, p: [usize; 3]) -> usize {
        let i: Vec<usize> = (0..3).map(|a| self.bounds[a].partition_point(|&(lo, len)| lo + len <= p[a])).collect();
        i[0] + self.parts[0] * (i[1] + self.parts[1] * i[2])
    }

    /// The local cell index of global cell `p` inside region `j`.
    fn local(&self, j: usize, p: [usize; 3]) -> usize {
        let r = &self.regions[j];
        (p[0] - r.lo[0]) + r.n[0] * ((p[1] - r.lo[1]) + r.n[1] * (p[2] - r.lo[2]))
    }
}

/// Where the regions' populations are kept between steps: two copies per region (`parity` 0 and 1).
pub trait Store: Sync {
    /// Store region `j`'s populations for the given parity.
    fn put(&self, j: usize, parity: usize, data: &[f64]) -> io::Result<()>;
    /// Region `j`'s populations for the given parity.
    fn get(&self, j: usize, parity: usize) -> io::Result<Vec<f64>>;
    /// The populations of some of region `j`'s cells (local indices, ascending), `Q` values each.
    fn get_cells(&self, j: usize, parity: usize, cells: &[usize]) -> io::Result<Vec<f64>>;
}

/// Regions kept in memory.
pub struct MemStore {
    slots: Vec<[RwLock<Vec<f64>>; 2]>,
}

impl MemStore {
    /// Room for `regions` regions.
    pub fn new(regions: usize) -> Self {
        MemStore { slots: (0..regions).map(|_| [RwLock::new(Vec::new()), RwLock::new(Vec::new())]).collect() }
    }
}

impl Store for MemStore {
    fn put(&self, j: usize, parity: usize, data: &[f64]) -> io::Result<()> {
        let mut s = self.slots[j][parity].write().map_err(|_| io::Error::other("lock poisoned"))?;
        s.clear();
        s.extend_from_slice(data);
        Ok(())
    }

    fn get(&self, j: usize, parity: usize) -> io::Result<Vec<f64>> {
        Ok(self.slots[j][parity].read().map_err(|_| io::Error::other("lock poisoned"))?.clone())
    }

    fn get_cells(&self, j: usize, parity: usize, cells: &[usize]) -> io::Result<Vec<f64>> {
        let s = self.slots[j][parity].read().map_err(|_| io::Error::other("lock poisoned"))?;
        let mut out = Vec::with_capacity(cells.len() * Q);
        for &c in cells {
            out.extend_from_slice(&s[c * Q..(c + 1) * Q]);
        }
        Ok(out)
    }
}

/// Regions kept on disk, one file per region and parity (`r<j>_<parity>.f64`, little-endian f64).
pub struct DiskStore {
    dir: PathBuf,
}

impl DiskStore {
    /// Keep the regions in directory `dir` (created if missing).
    pub fn new(dir: &Path) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        Ok(DiskStore { dir: dir.to_path_buf() })
    }

    fn path(&self, j: usize, parity: usize) -> PathBuf {
        self.dir.join(format!("r{j}_{parity}.f64"))
    }
}

fn to_bytes(data: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(data.len() * 8);
    for v in data {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn from_bytes(b: &[u8], out: &mut Vec<f64>) {
    for c in b.chunks_exact(8) {
        out.push(f64::from_le_bytes(c.try_into().expect("8 bytes")));
    }
}

impl Store for DiskStore {
    fn put(&self, j: usize, parity: usize, data: &[f64]) -> io::Result<()> {
        fs::write(self.path(j, parity), to_bytes(data))
    }

    fn get(&self, j: usize, parity: usize) -> io::Result<Vec<f64>> {
        let b = fs::read(self.path(j, parity))?;
        let mut out = Vec::with_capacity(b.len() / 8);
        from_bytes(&b, &mut out);
        Ok(out)
    }

    fn get_cells(&self, j: usize, parity: usize, cells: &[usize]) -> io::Result<Vec<f64>> {
        let mut f = fs::File::open(self.path(j, parity))?;
        let mut out = Vec::with_capacity(cells.len() * Q);
        let mut buf = Vec::new();
        let mut i = 0;
        while i < cells.len() {
            // One read per run of consecutive cells.
            let mut k = i + 1;
            while k < cells.len() && cells[k] == cells[k - 1] + 1 {
                k += 1;
            }
            f.seek(SeekFrom::Start((cells[i] * Q * 8) as u64))?;
            buf.resize((k - i) * Q * 8, 0);
            f.read_exact(&mut buf)?;
            from_bytes(&buf, &mut out);
            i = k;
        }
        Ok(out)
    }
}

/// How the queue runs.
#[derive(Debug, Clone, Copy)]
pub struct QueueOptions {
    /// Worker threads.
    pub workers: usize,
    /// Seed of the sequence that picks the next ready task.
    pub seed: u64,
    /// Steps per task (temporal blocking, at least 1). With `block = k` a task reads its region and a
    /// band of `k` cells around it once, advances `k` steps on a shrinking box, and writes its region
    /// once: the store is read and written `k` times less often, for some repeated work in the band.
    pub block: u64,
    /// Print the progress to standard error, about every 5 % of the steps.
    pub progress: bool,
}

impl Default for QueueOptions {
    fn default() -> Self {
        QueueOptions { workers: 1, seed: 1, block: 1, progress: false }
    }
}

/// What a queue run did. The time is recorded, not compared.
#[derive(Debug, Clone, Default)]
pub struct QueueReport {
    /// Tasks run (regions × blocks of steps).
    pub tasks: u64,
    /// Bytes read from the store.
    pub bytes_read: u64,
    /// Bytes written to the store (the initial state included).
    pub bytes_written: u64,
    /// The largest sum, over tasks running at the same time, of the bytes a task holds (its box of
    /// cells, twice): the memory the queue needs beyond the store.
    pub peak_task_bytes: u64,
    /// The parity of the store that holds the final state.
    pub parity: usize,
    /// Wall-clock seconds.
    pub elapsed_s: f64,
}

/// For one region and a block of `kk` steps: the regions it reads from, and for each the local cells
/// it reads, ascending, with where each goes (in the shell order of [`shell`] when `kk` is 1, in the
/// region's box grown by `kk` otherwise).
struct Plan {
    neighbours: Vec<usize>,
    reads: Vec<(usize, Vec<usize>, Vec<usize>)>,
    held: usize,
}

/// Region `r` grown by `a` cells on every side, clipped to the grid.
fn grow(problem: &Flow3dProblem, r: &Region, a: usize) -> Region {
    let mut lo = [0; 3];
    let mut n = [0; 3];
    for ax in 0..3 {
        lo[ax] = r.lo[ax].saturating_sub(a);
        n[ax] = (r.lo[ax] + r.n[ax] + a).min(problem.n[ax]) - lo[ax];
    }
    Region { lo, n }
}

fn box_index(b: &Region, p: [usize; 3]) -> usize {
    (p[0] - b.lo[0]) + b.n[0] * ((p[1] - b.lo[1]) + b.n[1] * (p[2] - b.lo[2]))
}

fn plan(problem: &Flow3dProblem, tiling: &Tiling, j: usize, kk: u64) -> Plan {
    let r = &tiling.regions[j];
    let (cells, held): (Vec<([usize; 3], usize)>, usize) = if kk == 1 {
        let s = shell(problem, r);
        let len = s.len();
        (s.into_iter().enumerate().map(|(i, p)| (p, i)).collect(), 2 * r.len() + len)
    } else {
        let b = grow(problem, r, kk as usize);
        let mut v = Vec::new();
        for z in b.lo[2]..b.lo[2] + b.n[2] {
            for y in b.lo[1]..b.lo[1] + b.n[1] {
                for x in b.lo[0]..b.lo[0] + b.n[0] {
                    let p = [x, y, z];
                    if !r.contains(p) {
                        v.push((p, box_index(&b, p)));
                    }
                }
            }
        }
        (v, 2 * b.len())
    };
    let mut by_owner: Vec<(usize, usize, usize)> =
        cells.iter().map(|(p, s)| (tiling.owner(*p), tiling.local(tiling.owner(*p), *p), *s)).collect();
    by_owner.sort_unstable();
    let mut reads: Vec<(usize, Vec<usize>, Vec<usize>)> = Vec::new();
    for (o, c, s) in by_owner {
        match reads.last_mut() {
            Some((lo, cs, ss)) if *lo == o => {
                cs.push(c);
                ss.push(s);
            }
            _ => reads.push((o, vec![c], vec![s])),
        }
    }
    Plan { neighbours: reads.iter().map(|r| r.0).collect(), reads, held }
}

/// Advance region `j` by `kk` steps from the store's copy `p`, returning its new populations and the
/// bytes read.
fn advance(
    problem: &Flow3dProblem,
    tiling: &Tiling,
    store: &dyn Store,
    plan: &Plan,
    j: usize,
    p: usize,
    kk: u64,
) -> io::Result<(Vec<f64>, u64)> {
    let r = &tiling.regions[j];
    let own = store.get(j, p)?;
    let mut read = (own.len() * 8) as u64;
    if kk == 1 {
        let mut halo = vec![0.0; (plan.held - 2 * r.len()) * Q];
        for (o, cells, slots) in &plan.reads {
            let v = store.get_cells(*o, p, cells)?;
            read += (v.len() * 8) as u64;
            for (t, &s) in slots.iter().enumerate() {
                halo[s * Q..(s + 1) * Q].copy_from_slice(&v[t * Q..(t + 1) * Q]);
            }
        }
        let mut out = vec![0.0; own.len()];
        step_region(problem, r, &own, &halo, &mut out);
        return Ok((out, read));
    }
    // The box grown by kk: the region's own cells and the band read from the neighbours.
    let mut b = grow(problem, r, kk as usize);
    let mut cur = vec![0.0; b.len() * Q];
    for z in 0..r.n[2] {
        for y in 0..r.n[1] {
            let src = (r.n[0] * (y + r.n[1] * z)) * Q;
            let dst = box_index(&b, [r.lo[0], r.lo[1] + y, r.lo[2] + z]) * Q;
            cur[dst..dst + r.n[0] * Q].copy_from_slice(&own[src..src + r.n[0] * Q]);
        }
    }
    for (o, cells, slots) in &plan.reads {
        let v = store.get_cells(*o, p, cells)?;
        read += (v.len() * 8) as u64;
        for (t, &s) in slots.iter().enumerate() {
            cur[s * Q..(s + 1) * Q].copy_from_slice(&v[t * Q..(t + 1) * Q]);
        }
    }
    // kk steps, each on the box shrunk by one cell: the same step_region, so the same bits.
    for t in 0..kk {
        let inner = grow(problem, r, (kk - t - 1) as usize);
        let mut own_i = vec![0.0; inner.len() * Q];
        for z in 0..inner.n[2] {
            for y in 0..inner.n[1] {
                let dst = (inner.n[0] * (y + inner.n[1] * z)) * Q;
                let src = box_index(&b, [inner.lo[0], inner.lo[1] + y, inner.lo[2] + z]) * Q;
                own_i[dst..dst + inner.n[0] * Q].copy_from_slice(&cur[src..src + inner.n[0] * Q]);
            }
        }
        let sh = shell(problem, &inner);
        let mut halo = vec![0.0; sh.len() * Q];
        for (s, c) in sh.iter().enumerate() {
            let k = box_index(&b, *c) * Q;
            halo[s * Q..(s + 1) * Q].copy_from_slice(&cur[k..k + Q]);
        }
        let mut next = vec![0.0; own_i.len()];
        step_region(problem, &inner, &own_i, &halo, &mut next);
        cur = next;
        b = inner;
    }
    Ok((cur, read))
}

struct Sched {
    level: Vec<u64>,
    running: Vec<bool>,
    rng: u64,
    task_bytes: u64,
    shown: u64,
    report: QueueReport,
    error: Option<io::Error>,
}

fn next_rand(s: &mut u64) -> u64 {
    // splitmix64
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Put the initial state of every region in `store`, then advance all regions `steps` steps with the
/// work queue, `opts.block` steps per task (the last block shorter if needed). A region's copies
/// alternate per block, so the final state is in parity [`QueueReport::parity`] of the store
/// (the number of blocks modulo 2). A task for region `j` and block `b` is ready when every region
/// within the band of a full block (a symmetric relation, also for a shorter last block) has
/// completed `b` or `b + 1` blocks.
pub fn run_queue(
    problem: &Flow3dProblem,
    tiling: &Tiling,
    store: &dyn Store,
    steps: u64,
    opts: QueueOptions,
) -> io::Result<QueueReport> {
    run_queue_from(problem, tiling, store, None, steps, opts)
}

/// As [`run_queue`], but when `start` is `Some(parity)` the store already holds every region's state
/// in that parity (all regions at the same step, for example after an earlier run), and the run
/// continues from it instead of writing the initial state. The final state is in parity
/// [`QueueReport::parity`]. Within one block a task reads one parity and writes only the other, so
/// when a run of a single block is interrupted, the parity it started from is still intact: running
/// one block at a time is what makes a long run resumable (`dyne-native-flow3d --resume`).
pub fn run_queue_from(
    problem: &Flow3dProblem,
    tiling: &Tiling,
    store: &dyn Store,
    start: Option<usize>,
    steps: u64,
    opts: QueueOptions,
) -> io::Result<QueueReport> {
    let t0 = Instant::now();
    let p0 = start.unwrap_or(0);
    let k = tiling.regions.len();
    let block = opts.block.max(1);
    let blocks = steps.div_ceil(block);
    let last = steps - block * blocks.saturating_sub(1);
    let plans: Vec<Plan> = (0..k).map(|j| plan(problem, tiling, j, block)).collect();
    let last_plans: Vec<Plan> =
        if last != block && blocks > 0 { (0..k).map(|j| plan(problem, tiling, j, last)).collect() } else { Vec::new() };
    let plan_for = |j: usize, b: u64| -> (&Plan, u64) {
        if b + 1 == blocks && !last_plans.is_empty() {
            (&last_plans[j], last)
        } else {
            (&plans[j], block)
        }
    };
    let mut written = 0u64;
    if start.is_none() {
        for (j, r) in tiling.regions.iter().enumerate() {
            let f = initial(problem, r);
            store.put(j, 0, &f)?;
            written += (f.len() * 8) as u64;
        }
    }
    let sched = Mutex::new(Sched {
        level: vec![0; k],
        running: vec![false; k],
        rng: opts.seed,
        task_bytes: 0,
        shown: 0,
        report: QueueReport { bytes_written: written, parity: ((p0 as u64 + blocks) % 2) as usize, ..Default::default() },
        error: None,
    });
    let cv = Condvar::new();
    std::thread::scope(|scope| {
        for _ in 0..opts.workers.max(1) {
            scope.spawn(|| loop {
                // Take a ready task.
                let (j, b, bytes) = {
                    let mut s = sched.lock().expect("scheduler lock");
                    loop {
                        if s.error.is_some() || s.level.iter().all(|&l| l == blocks) {
                            cv.notify_all();
                            return;
                        }
                        let ready: Vec<usize> = (0..k)
                            .filter(|&j| {
                                let b = s.level[j];
                                !s.running[j]
                                    && b < blocks
                                    && plans[j].neighbours.iter().all(|&o| s.level[o] == b || s.level[o] == b + 1)
                            })
                            .collect();
                        if ready.is_empty() {
                            s = cv.wait(s).expect("scheduler lock");
                            continue;
                        }
                        let pick = (next_rand(&mut s.rng) % ready.len() as u64) as usize;
                        let j = ready[pick];
                        s.running[j] = true;
                        let b = s.level[j];
                        let bytes = (plan_for(j, b).0.held * Q * 8) as u64;
                        s.task_bytes += bytes;
                        s.report.peak_task_bytes = s.report.peak_task_bytes.max(s.task_bytes);
                        break (j, b, bytes);
                    }
                };
                // Run it outside the lock.
                let (pl, kk) = plan_for(j, b);
                let p = ((p0 as u64 + b) % 2) as usize;
                let result =
                    advance(problem, tiling, store, pl, j, p, kk).and_then(|(out, read)| store.put(j, 1 - p, &out).map(|_| read));
                let mut s = sched.lock().expect("scheduler lock");
                s.running[j] = false;
                s.task_bytes -= bytes;
                match result {
                    Ok(read) => {
                        s.level[j] += 1;
                        s.report.tasks += 1;
                        s.report.bytes_read += read;
                        s.report.bytes_written += (tiling.regions[j].len() * Q * 8) as u64;
                        if opts.progress && steps > 0 {
                            let done = (s.level.iter().min().copied().unwrap_or(0) * block).min(steps);
                            if done * 20 / steps > s.shown {
                                s.shown = done * 20 / steps;
                                eprintln!("step {done} of {steps}, {:.0} s", t0.elapsed().as_secs_f64());
                            }
                        }
                    }
                    Err(e) => s.error = Some(e),
                }
                cv.notify_all();
            });
        }
    });
    let mut s = sched.into_inner().expect("scheduler lock");
    if let Some(e) = s.error.take() {
        return Err(e);
    }
    s.report.elapsed_s = t0.elapsed().as_secs_f64();
    Ok(s.report)
}

/// Visit the whole grid's populations in cell order (x fastest, then y, then z), one row segment at a
/// time, reading only one segment into memory.
pub fn for_each_row(
    tiling: &Tiling,
    store: &dyn Store,
    parity: usize,
    mut visit: impl FnMut(&[f64]),
) -> io::Result<()> {
    let n = tiling.n;
    for z in 0..n[2] {
        for y in 0..n[1] {
            let mut x = 0;
            while x < n[0] {
                let j = tiling.owner([x, y, z]);
                let r = &tiling.regions[j];
                let end = r.lo[0] + r.n[0];
                let cells: Vec<usize> = (x..end).map(|xx| tiling.local(j, [xx, y, z])).collect();
                visit(&store.get_cells(j, parity, &cells)?);
                x = end;
            }
        }
    }
    Ok(())
}

/// The whole grid's populations gathered from the store (for sizes that fit in memory).
pub fn gather(tiling: &Tiling, store: &dyn Store, parity: usize) -> io::Result<Vec<f64>> {
    let mut out = Vec::new();
    for_each_row(tiling, store, parity, |v| out.extend_from_slice(v))?;
    Ok(out)
}

/// SHA-256 of the whole grid's populations as little-endian f64 in cell order, read row by row from
/// the store. Two runs with the same digest have the same bits in every cell, however they were split.
pub fn digest(tiling: &Tiling, store: &dyn Store, parity: usize) -> io::Result<[u8; 32]> {
    let mut h = Sha256::new();
    for_each_row(tiling, store, parity, |v| h.update(to_bytes(v)))?;
    Ok(h.finalize().into())
}

/// SHA-256 of a whole grid's populations held in memory, as [`digest`] computes it.
pub fn digest_of(f: &[f64]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(to_bytes(f));
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow3d::{regions, run};

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn single(p: &Flow3dProblem, steps: u64) -> Vec<f64> {
        run(p, &regions(p.n, [1, 1, 1]), steps, &|_| vec![0])
    }

    #[test]
    fn owner_matches_the_regions() {
        let t = Tiling::new([13, 7, 5], [3, 2, 2]);
        for (j, r) in t.regions().iter().enumerate() {
            for z in r.lo[2]..r.lo[2] + r.n[2] {
                for y in r.lo[1]..r.lo[1] + r.n[1] {
                    for x in r.lo[0]..r.lo[0] + r.n[0] {
                        assert_eq!(t.owner([x, y, z]), j);
                    }
                }
            }
        }
    }

    #[test]
    fn queue_in_memory_equals_single_for_any_split_workers_and_order() {
        let n = [14, 10, 8];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let steps = 25;
        let want = single(&p, steps);
        for (parts, workers, seed) in
            [([1, 1, 1], 1, 0), ([2, 2, 2], 1, 1), ([2, 2, 2], 4, 2), ([3, 2, 2], 3, 3), ([7, 1, 1], 8, 4), ([2, 5, 4], 4, 5)]
        {
            let t = Tiling::new(n, parts);
            let s = MemStore::new(t.regions().len());
            let rep = run_queue(&p, &t, &s, steps, QueueOptions { workers, seed, ..Default::default() }).unwrap();
            assert_eq!(rep.tasks, steps * t.regions().len() as u64);
            let got = gather(&t, &s, rep.parity).unwrap();
            assert_eq!(bits(&got), bits(&want), "parts {parts:?} workers {workers} seed {seed}");
            assert_eq!(digest(&t, &s, rep.parity).unwrap(), digest_of(&want));
        }
    }

    #[test]
    fn temporal_blocking_equals_single() {
        let n = [14, 10, 8];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let steps = 23;
        let want = single(&p, steps);
        // Blocks that divide the steps and that do not (a shorter last block), bands wider than a region.
        for (parts, workers, block) in [([2, 2, 2], 4, 2), ([3, 2, 2], 3, 4), ([7, 5, 4], 4, 5), ([1, 1, 1], 1, 23), ([2, 1, 1], 2, 30)] {
            let t = Tiling::new(n, parts);
            let s = MemStore::new(t.regions().len());
            let rep = run_queue(&p, &t, &s, steps, QueueOptions { workers, seed: block, block, progress: false }).unwrap();
            let got = gather(&t, &s, rep.parity).unwrap();
            assert_eq!(bits(&got), bits(&want), "parts {parts:?} block {block}");
        }
    }

    #[test]
    fn continuing_block_by_block_equals_one_run() {
        let n = [12, 9, 7];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let want = single(&p, 20);
        let t = Tiling::new(n, [3, 2, 2]);
        let s = MemStore::new(t.regions().len());
        let opts = QueueOptions { workers: 3, seed: 5, block: 4, progress: false };
        // 4 steps, then 4 + 4 + 4 + 4 more, each continuing from where the store is.
        let mut rep = run_queue(&p, &t, &s, 4, opts).unwrap();
        for _ in 0..4 {
            rep = run_queue_from(&p, &t, &s, Some(rep.parity), 4, opts).unwrap();
        }
        assert_eq!(bits(&gather(&t, &s, rep.parity).unwrap()), bits(&want));
    }

    #[test]
    fn queue_on_disk_equals_single() {
        let n = [12, 9, 7];
        let p = Flow3dProblem::room(n, 0.8, 0.04);
        let steps = 15;
        let want = single(&p, steps);
        let dir = std::env::temp_dir().join(format!("dyne-flow3d-queue-{}", std::process::id()));
        let t = Tiling::new(n, [3, 2, 2]);
        let s = DiskStore::new(&dir).unwrap();
        let rep = run_queue(&p, &t, &s, steps, QueueOptions { workers: 3, seed: 7, block: 1, progress: false }).unwrap();
        let got = gather(&t, &s, rep.parity).unwrap();
        assert_eq!(bits(&got), bits(&want));
        // Only the running tasks are in memory: at most 3 regions' worth plus shells.
        assert!(rep.peak_task_bytes < p.state_bytes(), "{} >= {}", rep.peak_task_bytes, p.state_bytes());
        // Temporal blocking on disk (a shorter last block: 15 = 4 + 4 + 4 + 3).
        let rep = run_queue(&p, &t, &s, steps, QueueOptions { workers: 3, seed: 8, block: 4, progress: false }).unwrap();
        let got = gather(&t, &s, rep.parity).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(bits(&got), bits(&want));
    }
}
