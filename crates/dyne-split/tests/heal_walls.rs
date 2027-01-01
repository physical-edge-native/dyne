//! A room with walls from a voxel file under `dyne run --runtime`: heat, wave, vibration and the lattice Boltzmann
//! method go on after a loss, a return and a new device map with the bits of the calm run, in both modes and formats,
//! and the record is replayed without any other file (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-29.

use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-heal-walls-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dyne(dir: &Path, args: &[&str]) -> Result<String, String> {
    let o = Command::new(env!("CARGO_BIN_EXE_dyne")).current_dir(dir).args(args).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).replace('\r', "");
    if o.status.success() { Ok(text(&o.stdout)) } else { Err(text(&o.stdout) + &text(&o.stderr)) }
}

fn ok(dir: &Path, args: &[&str]) -> String {
    dyne(dir, args).unwrap_or_else(|e| panic!("{args:?}: {e}"))
}

fn sha(text: &str) -> String {
    text.lines().find_map(|l| l.split("sha256 of the final values ").nth(1).map(str::to_string)).unwrap_or_else(|| panic!("{text}"))
}

/// A wall across the room with an opening (2) in it, and a piece of furniture.
fn cells(nx: usize, ny: usize, nz: usize) -> Vec<u8> {
    let mut c: Vec<u8> = (0..nx * ny * nz).map(|p| if p % nx != nx / 2 { 0 } else if p / nx % ny == 2 { 2 } else { 1 }).collect();
    c[nx + 1] = 1;
    c
}

fn problem(kind: &str, grid: &str, coefficients: &str, cells: &[u8]) -> String {
    format!(
        "[problem]\nkind = \"{kind}\"\ngrid = {grid}\nspacing = 0.05\ndt = 0.001\nsteps = 36\n[coefficients]\n{coefficients}\n[geometry]\nkind = \"voxel_file\"\nfile = \"room.vox\"\nsha256 = \"{}\"\n",
        dyne_split::sha256::sha256_hex(cells)
    )
}

fn map(format: &str, devices: &[&str]) -> String {
    let list: String = devices.iter().map(|d| format!("  - {{id: {d}, class: cpu, flops: 1000000000, memory_bytes: 100000000, numeric: {format}}}\n")).collect();
    format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, latency_s: 0.0000001, devices: [{}]}}\ndevices:\n{list}", devices.join(", "))
}

const SOLVERS: [(&str, &str); 4] = [("heat", "alpha = 0.3"), ("wave", "c = 10"), ("vibration", "k = 40000\nm = 1"), ("lbm", "tau = 0.8")];

/// A device is lost and comes back, and later another device map takes one away for good.
const EVENTS: &str = "version: 1\nclock: mock\nstep_s: 0.01\npoll_interval_s: 0.05\nevents:\n  - {step: 6, stop_device: b}\n  - {step: 18, start_device: b}\n  - {step: 26, device_yaml: fewer.yaml}\n";

#[test]
fn a_room_with_walls_heals_with_the_bits_of_the_calm_run() {
    let dir = scratch("exact");
    std::fs::write(dir.join("runtime.yaml"), EVENTS).unwrap();
    for (i, (kind, coefficients)) in SOLVERS.into_iter().enumerate() {
        for (grid, room, format) in [("[9, 7]", cells(9, 7, 1), "f64"), ("[6, 4, 3]", cells(6, 4, 3), "f32")] {
            // (the flat room in f64 and the deep one in f32; the other way round for every second solver)
            let format = if i % 2 == 0 { format } else if format == "f64" { "f32" } else { "f64" };
            let what = format!("{kind} {grid} {format}");
            std::fs::write(dir.join("room.vox"), &room).unwrap();
            std::fs::write(dir.join("p.toml"), problem(kind, grid, coefficients, &room)).unwrap();
            std::fs::write(dir.join("device.yaml"), map(format, &["a", "b", "c"])).unwrap();
            std::fs::write(dir.join("fewer.yaml"), map(format, &["a", "b"])).unwrap();
            let _ = std::fs::remove_dir_all(dir.join("out"));
            let said = ok(&dir, &["partition", "p.toml", "--devices", "device.yaml", "--recovery", "rollback", "--checkpoint-interval", "5", "-o", "out"]);
            assert!(!said.contains("cannot go on"), "{said}");
            let calm = sha(&ok(&dir, &["run", "out", "--verify-single"]));
            // the directory has the shape
            std::fs::remove_file(dir.join("room.vox")).unwrap();
            let healed = ok(&dir, &["run", "out", "--runtime", "runtime.yaml", "--record", "rec", "--stats", "stats.json", "--verify-single"]);
            assert_eq!(sha(&healed), calm, "{what}");
            assert!(healed.contains("bit for bit: yes"), "{what}: {healed}");
            let switches: usize = healed.split("self-healing: ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
            assert!(switches >= 3, "{what}: the loss, the return and the new map: {healed}");
            // the record is enough by itself
            let record = std::fs::read_to_string(dir.join("rec/record.txt")).unwrap();
            let _ = std::fs::remove_dir_all(dir.join("away"));
            std::fs::create_dir_all(dir.join("away")).unwrap();
            std::fs::write(dir.join("away/record.txt"), &record).unwrap();
            assert!(ok(&dir.join("away"), &["replay", "."]).ends_with("{\"first_difference\":null,\"steps\":36}\n"), "{what}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_room_with_walls_heals_in_realtime_mode() {
    let dir = scratch("realtime");
    std::fs::write(dir.join("still.yaml"), "version: 1\nclock: mock\nstep_s: 0.01\n").unwrap();
    std::fs::write(dir.join("runtime.yaml"), EVENTS).unwrap();
    for (i, (kind, coefficients)) in SOLVERS.into_iter().enumerate() {
        let (grid, room) = if i % 2 == 0 { ("[9, 7]", cells(9, 7, 1)) } else { ("[6, 4, 3]", cells(6, 4, 3)) };
        let format = if i < 2 { "f64" } else { "f32" };
        std::fs::write(dir.join("room.vox"), &room).unwrap();
        std::fs::write(dir.join("p.toml"), problem(kind, grid, coefficients, &room)).unwrap();
        std::fs::write(dir.join("device.yaml"), map(format, &["a", "b", "c"])).unwrap();
        std::fs::write(dir.join("fewer.yaml"), map(format, &["a", "b"])).unwrap();
        let _ = std::fs::remove_dir_all(dir.join("out"));
        ok(&dir, &["partition", "p.toml", "--devices", "device.yaml", "--mode", "realtime", "-o", "out"]);
        // every message is in time: the run without events is the plain one
        let calm = sha(&ok(&dir, &["run", "out", "--verify-single"]));
        assert_eq!(sha(&ok(&dir, &["run", "out", "--runtime", "still.yaml"])), calm, "{kind}");
        let healed = ok(&dir, &["run", "out", "--runtime", "runtime.yaml", "--record", "rec"]);
        assert!(!healed.contains("self-healing: 0 switches"), "{kind}: {healed}");
        assert!(ok(&dir, &["replay", "rec"]).ends_with("{\"first_difference\":null,\"steps\":36}\n"), "{kind}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The cells in a record are checked like the file: against the grid and against the hash the problem states.
#[test]
fn a_record_with_other_walls_is_refused() {
    let dir = scratch("record");
    let room = cells(9, 7, 1);
    std::fs::write(dir.join("room.vox"), &room).unwrap();
    std::fs::write(dir.join("p.toml"), problem("heat", "[9, 7]", "alpha = 0.3", &room)).unwrap();
    std::fs::write(dir.join("device.yaml"), map("f64", &["a", "b", "c"])).unwrap();
    std::fs::write(dir.join("still.yaml"), "version: 1\nclock: mock\n").unwrap();
    ok(&dir, &["partition", "p.toml", "--devices", "device.yaml", "-o", "out"]);
    ok(&dir, &["run", "out", "--runtime", "still.yaml", "--record", "rec"]);
    let record = std::fs::read_to_string(dir.join("rec/record.txt")).unwrap();
    assert!(record.contains("problem walls 4x0,1x1,5x0,1x1,"), "{record}");
    for (from, to) in [("walls 4x0,1x1,", "walls 5x0,0x1,"), ("walls 4x0,", "walls 3x0,"), ("walls 4x0,", "walls 9999999999999x0,"), ("walls 4x0,", "walls 4-0,")] {
        // (the same length: the record states that of its model)
        let other = record.replacen(from, to, 1);
        let (old, new) = (record.lines().find(|l| l.starts_with("model ")).unwrap(), other.len() - record.len());
        let length: usize = old[6..].parse().unwrap();
        std::fs::write(dir.join("other.txt"), other.replacen(old, &format!("model {}", length + new), 1)).unwrap();
        let e = dyne(&dir, &["replay", "other.txt"]).unwrap_err();
        assert!(e.contains("E_BAD_INPUT"), "{to}: {e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
