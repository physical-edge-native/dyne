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
}

/// What a queue run did. The time is recorded, not compared.
#[derive(Debug, Clone, Default)]
pub struct QueueReport {
    /// Tasks run (regions × steps).
    pub tasks: u64,
    /// Bytes read from the store.
    pub bytes_read: u64,
    /// Bytes written to the store (the initial state included).
    pub bytes_written: u64,
    /// The largest sum, over tasks running at the same time, of the bytes a task holds (its region
    /// at steps `n` and `n + 1` and its shell): the memory the queue needs beyond the store.
    pub peak_task_bytes: u64,
    /// Wall-clock seconds.
    pub elapsed_s: f64,
}

/// For one region: its neighbours, and for each neighbour the local cells of its shell, ascending,
/// with where each goes in the shell order of [`shell`].
struct Plan {
    neighbours: Vec<usize>,
    reads: Vec<(usize, Vec<usize>, Vec<usize>)>,
    shell_len: usize,
}

fn plan(problem: &Flow3dProblem, tiling: &Tiling, j: usize) -> Plan {
    let cells = shell(problem, &tiling.regions[j]);
    let mut by_owner: Vec<(usize, usize, usize)> =
        cells.iter().enumerate().map(|(s, p)| (tiling.owner(*p), tiling.local(tiling.owner(*p), *p), s)).collect();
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
    Plan { neighbours: reads.iter().map(|r| r.0).collect(), reads, shell_len: cells.len() }
}

struct Sched {
    level: Vec<u64>,
    running: Vec<bool>,
    rng: u64,
    task_bytes: u64,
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
/// work queue. The final state is in parity `steps % 2` of the store.
pub fn run_queue(
    problem: &Flow3dProblem,
    tiling: &Tiling,
    store: &dyn Store,
    steps: u64,
    opts: QueueOptions,
) -> io::Result<QueueReport> {
    let t0 = Instant::now();
    let k = tiling.regions.len();
    let plans: Vec<Plan> = (0..k).map(|j| plan(problem, tiling, j)).collect();
    let mut written = 0u64;
    for (j, r) in tiling.regions.iter().enumerate() {
        let f = initial(problem, r);
        store.put(j, 0, &f)?;
        written += (f.len() * 8) as u64;
    }
    let sched = Mutex::new(Sched {
        level: vec![0; k],
        running: vec![false; k],
        rng: opts.seed,
        task_bytes: 0,
        report: QueueReport { bytes_written: written, ..Default::default() },
        error: None,
    });
    let cv = Condvar::new();
    std::thread::scope(|scope| {
        for _ in 0..opts.workers.max(1) {
            scope.spawn(|| loop {
                // Take a ready task.
                let (j, n, bytes) = {
                    let mut s = sched.lock().expect("scheduler lock");
                    loop {
                        if s.error.is_some() || s.level.iter().all(|&l| l == steps) {
                            cv.notify_all();
                            return;
                        }
                        let ready: Vec<usize> = (0..k)
                            .filter(|&j| {
                                let n = s.level[j];
                                !s.running[j]
                                    && n < steps
                                    && plans[j].neighbours.iter().all(|&o| s.level[o] == n || s.level[o] == n + 1)
                            })
                            .collect();
                        if ready.is_empty() {
                            s = cv.wait(s).expect("scheduler lock");
                            continue;
                        }
                        let pick = (next_rand(&mut s.rng) % ready.len() as u64) as usize;
                        let j = ready[pick];
                        s.running[j] = true;
                        let r = &tiling.regions[j];
                        let bytes = ((2 * r.len() + plans[j].shell_len) * Q * 8) as u64;
                        s.task_bytes += bytes;
                        s.report.peak_task_bytes = s.report.peak_task_bytes.max(s.task_bytes);
                        break (j, s.level[j], bytes);
                    }
                };
                // Run it outside the lock.
                let result = (|| -> io::Result<u64> {
                    let p = (n % 2) as usize;
                    let own = store.get(j, p)?;
                    let mut halo = vec![0.0; plans[j].shell_len * Q];
                    let mut read = (own.len() * 8) as u64;
                    for (o, cells, slots) in &plans[j].reads {
                        let v = store.get_cells(*o, p, cells)?;
                        read += (v.len() * 8) as u64;
                        for (t, &s) in slots.iter().enumerate() {
                            halo[s * Q..(s + 1) * Q].copy_from_slice(&v[t * Q..(t + 1) * Q]);
                        }
                    }
                    let mut out = vec![0.0; own.len()];
                    step_region(problem, &tiling.regions[j], &own, &halo, &mut out);
                    store.put(j, 1 - p, &out)?;
                    Ok(read)
                })();
                let mut s = sched.lock().expect("scheduler lock");
                s.running[j] = false;
                s.task_bytes -= bytes;
                match result {
                    Ok(read) => {
                        s.level[j] += 1;
                        s.report.tasks += 1;
                        s.report.bytes_read += read;
                        s.report.bytes_written += (tiling.regions[j].len() * Q * 8) as u64;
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
            let rep = run_queue(&p, &t, &s, steps, QueueOptions { workers, seed }).unwrap();
            assert_eq!(rep.tasks, steps * t.regions().len() as u64);
            let got = gather(&t, &s, (steps % 2) as usize).unwrap();
            assert_eq!(bits(&got), bits(&want), "parts {parts:?} workers {workers} seed {seed}");
            assert_eq!(digest(&t, &s, (steps % 2) as usize).unwrap(), digest_of(&want));
        }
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
        let rep = run_queue(&p, &t, &s, steps, QueueOptions { workers: 3, seed: 7 }).unwrap();
        let got = gather(&t, &s, (steps % 2) as usize).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(bits(&got), bits(&want));
        // Only the running tasks are in memory: at most 3 regions' worth plus shells.
        assert!(rep.peak_task_bytes < p.state_bytes(), "{} >= {}", rep.peak_task_bytes, p.state_bytes());
    }
}
