//! dyne-native-flow3d: a room's 3D airflow (lattice Boltzmann, D3Q19) advanced by the work queue,
//! with the regions in memory or on disk (issue #487, G1; design record
//! `docs/design/2026-12-18-g1-room-airflow.md`).
//!
//! ```text
//! dyne-native-flow3d --parts 4x4x2 [--grid 448x320x160] [--steps 2000] [--workers N] [--seed S]
//!                    [--disk DIR [--resume]] [--block K] [--tau 0.8] [--speed 0.04]
//!                    [--devices N|device.yaml] [--device-map-out FILE]
//! ```
//!
//! **The device map** (issue #561). `--parts` is required (without it the tool stops with `E_NO_DEVICE_MAP`; there
//! is no silent number of regions). It is a shorthand: its regions stand for that many identical devices on
//! one wired network, and that device map is generated. `--devices` takes a `device.yaml` (or the same whole
//! number); it must have as many devices as `--parts` has regions, and is otherwise not used by this tool, which
//! runs the regions on the PC's worker threads. `--device-map-out FILE` writes the device map of the run (the one
//! given, or the generated one). A wrong device map or command line is one line of JSON on the standard error output
//! (`{"code":"E_BAD_INPUT",…}`), exit code 1.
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
//!
//! With `--disk`, the run goes one block of `K` steps at a time, and after each block every region
//! is at the same step; `DIR/progress.txt` then records the step and which copy holds it. Within a
//! block a task reads one copy and writes only the other, so the recorded copy is intact if the run
//! is stopped (Ctrl+C, a reboot). `--resume` continues from `DIR/progress.txt` (the grid, split,
//! block, `tau` and speed must be the same) and gives the same bits as an uninterrupted run. The
//! time printed is that of this invocation.

use std::process::ExitCode;

use dyne_native::flow3d::Flow3dProblem;
use dyne_native::flow3d_queue::{
    digest, for_each_row, run_queue, run_queue_from, DiskStore, MemStore, QueueOptions, QueueReport, Store, Tiling,
};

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

type Setup = ([usize; 3], [usize; 3], f64, f64);

fn progress_line(setup: Setup, block: u64, step: u64, parity: usize) -> String {
    let (g, p, tau, speed) = setup;
    format!(
        "grid {}x{}x{} parts {}x{}x{} block {block} tau {tau} speed {speed} step {step} parity {parity}\n",
        g[0], g[1], g[2], p[0], p[1], p[2]
    )
}

/// Run on disk one block at a time, recording the step after each block in `dir/progress.txt`, and
/// continuing from it with `resume`.
#[allow(clippy::too_many_arguments)]
fn run_blocks(
    problem: &Flow3dProblem,
    tiling: &Tiling,
    store: &dyn Store,
    dir: &std::path::Path,
    steps: u64,
    opts: QueueOptions,
    resume: bool,
    setup: Setup,
) -> std::io::Result<QueueReport> {
    let file = dir.join("progress.txt");
    let block = opts.block.max(1);
    let (mut step, mut parity) = (0u64, None);
    if resume {
        let text = std::fs::read_to_string(&file)?;
        let words: Vec<&str> = text.split_whitespace().collect();
        let field = |k: &str| words.iter().position(|w| *w == k).and_then(|i| words.get(i + 1)).copied();
        let (s, p) = (field("step"), field("parity"));
        let (Some(s), Some(p)) = (s.and_then(|v| v.parse().ok()), p.and_then(|v| v.parse().ok())) else {
            return Err(std::io::Error::other(format!("{}: no step and parity", file.display())));
        };
        if progress_line(setup, block, s, p) != text {
            return Err(std::io::Error::other(format!("{}: recorded for another set-up: {}", file.display(), text.trim())));
        }
        println!("resume from step {s}");
        (step, parity) = (s, Some(p));
    }
    let t0 = std::time::Instant::now();
    let mut total = QueueReport { parity: parity.unwrap_or(0), ..Default::default() };
    let mut shown = 0;
    while step < steps {
        let k = block.min(steps - step);
        let r = run_queue_from(problem, tiling, store, parity, k, opts)?;
        step += k;
        parity = Some(r.parity);
        let tmp = dir.join("progress.tmp");
        std::fs::write(&tmp, progress_line(setup, block, step, r.parity))?;
        std::fs::rename(&tmp, &file)?;
        total.tasks += r.tasks;
        total.bytes_read += r.bytes_read;
        total.bytes_written += r.bytes_written;
        total.peak_task_bytes = total.peak_task_bytes.max(r.peak_task_bytes);
        total.parity = r.parity;
        if step * 20 / steps > shown {
            shown = step * 20 / steps;
            eprintln!("step {step} of {steps}, {:.0} s", t0.elapsed().as_secs_f64());
        }
    }
    total.elapsed_s = t0.elapsed().as_secs_f64();
    Ok(total)
}

fn main() -> ExitCode {
    let mut grid = [448, 320, 160];
    let mut parts = [4, 4, 2];
    let mut parts_given = false;
    let mut steps = 2000u64;
    let mut workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut seed = 1u64;
    let mut disk: Option<String> = None;
    let mut tau = 0.8;
    let mut speed = 0.04;
    let mut block = 1u64;
    let mut resume = false;
    let (mut devices, mut device_map_out): (Option<String>, Option<String>) = (None, None);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let parsed = (|| -> Result<(), String> {
        while i < args.len() {
            if args[i] == "--resume" {
                resume = true;
                i += 1;
                continue;
            }
            let v = args.get(i + 1).ok_or(format!("{} needs a value", args[i]))?;
            match args[i].as_str() {
                "--grid" => grid = triple(v)?,
                "--parts" => {
                    parts = triple(v)?;
                    parts_given = true;
                }
                "--steps" => steps = v.parse().map_err(|e| format!("--steps: {e}"))?,
                "--workers" => workers = v.parse().map_err(|e| format!("--workers: {e}"))?,
                "--seed" => seed = v.parse().map_err(|e| format!("--seed: {e}"))?,
                "--disk" => disk = Some(v.clone()),
                "--block" => block = v.parse().map_err(|e| format!("--block: {e}"))?,
                "--tau" => tau = v.parse().map_err(|e| format!("--tau: {e}"))?,
                "--speed" => speed = v.parse().map_err(|e| format!("--speed: {e}"))?,
                "--devices" => devices = Some(v.clone()),
                "--device-map-out" => device_map_out = Some(v.clone()),
                other => return Err(format!("unknown option {other}")),
            }
            i += 2;
        }
        Ok(())
    })();
    if let Err(e) = parsed {
        eprintln!("{}", dyne_split::error::SplitError::bad_input("command line", e).to_json());
        return ExitCode::from(1);
    }
    if !parts_given {
        // no silent number of devices: the regions are the device information of this tool
        eprintln!("{}", dyne_split::error::SplitError::no_device_map().to_json());
        return ExitCode::from(1);
    }
    let problem = Flow3dProblem::room(grid, tau, speed);
    let tiling = Tiling::new(grid, parts);
    // the device map: the one given, or the one the regions of --parts stand for
    let map = (|| {
        use dyne_split::device_map::DeviceMapInput;
        use dyne_split::error::SplitError;
        let number = match devices.as_deref() {
            Some(v) if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) => {
                Some(v.parse::<usize>().map_err(|_| SplitError::bad_input("--devices", "the number of devices is too large"))?)
            }
            _ => None,
        };
        let text = match (&devices, number) {
            (Some(path), None) => Some(std::fs::read_to_string(path).map_err(|e| SplitError::bad_input(path.clone(), e.to_string()))?),
            _ => None,
        };
        let map = DeviceMapInput::for_count(number, text.as_deref(), Some(tiling.regions().len()))?;
        if let Some(path) = &device_map_out {
            std::fs::write(path, &map.yaml).map_err(|e| SplitError::bad_input(path.clone(), e.to_string()))?;
        }
        Ok::<_, SplitError>(map)
    })();
    if let Err(e) = map {
        eprintln!("{}", e.to_json());
        return ExitCode::from(1);
    }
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
                eprintln!("{}", dyne_split::error::SplitError::bad_input(d.clone(), e.to_string()).to_json());
                return ExitCode::from(1);
            }
        },
    };
    if resume && disk.is_none() {
        eprintln!("{}", dyne_split::error::SplitError::bad_input("command line", "--resume needs --disk").to_json());
        return ExitCode::from(1);
    }
    let opts = QueueOptions { workers, seed, block, progress: disk.is_none() };
    let result = match &disk {
        None => run_queue(&problem, &tiling, store, steps, opts),
        Some(d) => run_blocks(&problem, &tiling, store, std::path::Path::new(d), steps, opts, resume, (grid, parts, tau, speed)),
    };
    let rep = match result {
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
