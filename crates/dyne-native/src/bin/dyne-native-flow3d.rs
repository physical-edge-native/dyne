//! dyne-native-flow3d: a room's 3D airflow (lattice Boltzmann, D3Q19) advanced by the work queue,
//! with the regions in memory or on disk (issue #487, G1; design record
//! `docs/design/2026-12-18-g1-room-airflow.md`).
//!
//! ```text
//! dyne-native-flow3d [--grid 448x320x160] [--parts 4x4x2] [--steps 2000] [--workers N] [--seed S]
//!                    [--disk DIR] [--block K] [--tau 0.8] [--speed 0.04]
//! ```
//!
//! It prints the grid, the bytes of state (19 f64 populations in two copies per cell), the split,
//! then, after the run, the SHA-256 of the final populations in cell order (the same for every split,
//! region count, worker count and seed: G1's condition P3b), the tasks run, the bytes read and
//! written, the memory the running tasks held, and the time taken (recorded, not a condition).
//! Without `--disk` the regions stay in memory; with it they are kept in `DIR`, one file per region
//! and parity, so only the running tasks are in memory. The final state is checked to be finite
//! (G1's condition P2); a non-finite value gives exit code 1.
//!
//! `--block K` advances each region `K` steps per task (temporal blocking): the store is read and
//! written `K` times less often, for some repeated work in a band of `K` cells around each region.
//! The bits do not change. Progress goes to standard error. On Linux the tool also prints its peak
//! resident memory (`VmHWM`), and with `--disk` the bytes the store's files take.

use std::process::ExitCode;

use dyne_native::flow3d::Flow3dProblem;
use dyne_native::flow3d_queue::{digest, for_each_row, run_queue, DiskStore, MemStore, QueueOptions, Store, Tiling};

fn triple(s: &str) -> Result<[usize; 3], String> {
    let v: Vec<usize> = s.split('x').map(|t| t.parse::<usize>().map_err(|e| format!("{s}: {e}"))).collect::<Result<_, _>>()?;
    if v.len() != 3 || v.contains(&0) {
        return Err(format!("{s}: want AxBxC with positive numbers"));
    }
    Ok([v[0], v[1], v[2]])
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn main() -> ExitCode {
    let mut grid = [448, 320, 160];
    let mut parts = [4, 4, 2];
    let mut steps = 2000u64;
    let mut workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut seed = 1u64;
    let mut disk: Option<String> = None;
    let mut tau = 0.8;
    let mut speed = 0.04;
    let mut block = 1u64;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let parsed = (|| -> Result<(), String> {
        while i < args.len() {
            let v = args.get(i + 1).ok_or(format!("{} needs a value", args[i]))?;
            match args[i].as_str() {
                "--grid" => grid = triple(v)?,
                "--parts" => parts = triple(v)?,
                "--steps" => steps = v.parse().map_err(|e| format!("--steps: {e}"))?,
                "--workers" => workers = v.parse().map_err(|e| format!("--workers: {e}"))?,
                "--seed" => seed = v.parse().map_err(|e| format!("--seed: {e}"))?,
                "--disk" => disk = Some(v.clone()),
                "--block" => block = v.parse().map_err(|e| format!("--block: {e}"))?,
                "--tau" => tau = v.parse().map_err(|e| format!("--tau: {e}"))?,
                "--speed" => speed = v.parse().map_err(|e| format!("--speed: {e}"))?,
                other => return Err(format!("unknown option {other}")),
            }
            i += 2;
        }
        Ok(())
    })();
    if let Err(e) = parsed {
        eprintln!("dyne-native-flow3d: {e}");
        return ExitCode::from(2);
    }
    let problem = Flow3dProblem::room(grid, tau, speed);
    let tiling = Tiling::new(grid, parts);
    println!("grid {}x{}x{} = {} cells, tau {tau}, inlet speed {speed}", grid[0], grid[1], grid[2], problem.len());
    println!("state {} bytes (19 f64 populations, two copies per cell)", problem.state_bytes());
    println!(
        "split {}x{}x{} = {} regions, {workers} workers, seed {seed}, {block} steps per task, store {}",
        parts[0],
        parts[1],
        parts[2],
        tiling.regions().len(),
        disk.as_deref().map(|d| format!("disk ({d})")).unwrap_or("memory".into())
    );
    let mem;
    let dsk;
    let store: &dyn Store = match &disk {
        None => {
            mem = MemStore::new(tiling.regions().len());
            &mem
        }
        Some(d) => match DiskStore::new(std::path::Path::new(d)) {
            Ok(s) => {
                dsk = s;
                &dsk
            }
            Err(e) => {
                eprintln!("dyne-native-flow3d: {d}: {e}");
                return ExitCode::from(2);
            }
        },
    };
    let rep = match run_queue(&problem, &tiling, store, steps, QueueOptions { workers, seed, block, progress: true }) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("dyne-native-flow3d: {e}");
            return ExitCode::from(1);
        }
    };
    let parity = rep.parity;
    let mut finite = true;
    if let Err(e) = for_each_row(&tiling, store, parity, |v| finite &= v.iter().all(|x| x.is_finite())) {
        eprintln!("dyne-native-flow3d: {e}");
        return ExitCode::from(1);
    }
    let d = match digest(&tiling, store, parity) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("dyne-native-flow3d: {e}");
            return ExitCode::from(1);
        }
    };
    println!("steps {steps}, tasks {}", rep.tasks);
    println!("sha256 {}", hex(&d));
    println!("read {} bytes, written {} bytes, running tasks held at most {} bytes", rep.bytes_read, rep.bytes_written, rep.peak_task_bytes);
    println!("time {:.1} s ({:.1} million cell updates per second)", rep.elapsed_s, (problem.len() as f64 * steps as f64) / rep.elapsed_s / 1e6);
    match std::fs::read_to_string("/proc/self/status") {
        Ok(st) => {
            if let Some(l) = st.lines().find(|l| l.starts_with("VmHWM:")) {
                println!("peak resident memory {}", l["VmHWM:".len()..].trim());
            }
        }
        Err(_) => println!("peak resident memory: not available on this OS"),
    }
    if let Some(d) = &disk {
        let used: u64 = std::fs::read_dir(d)
            .map(|it| it.filter_map(|e| e.ok()).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum())
            .unwrap_or(0);
        println!("disk used {used} bytes in {d}");
    }
    if finite {
        println!("finite: yes");
        ExitCode::SUCCESS
    } else {
        println!("finite: NO");
        ExitCode::from(1)
    }
}
