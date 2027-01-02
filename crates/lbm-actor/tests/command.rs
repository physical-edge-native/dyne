//! A lattice Boltzmann problem on microcontrollers through `dyne partition`, `dyne verify` and `dyne run` (issue #561):
//! every part has a module of its own, the plan counts the memory it declares, and the modules on simulated boards
//! give the run's values.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::{Path, PathBuf};

use dyne_split::plan::PartitionPlan;

fn dyne(args: &[&str]) -> Result<String, String> {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).map_err(|e| e.to_json())
}

fn ok(args: &[&str]) -> String {
    dyne(args).unwrap_or_else(|e| panic!("dyne {args:?}: {e}"))
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn problem(grid: &str) -> String {
    format!("[problem]\nkind = \"lbm\"\ngrid = {grid}\nspacing = 0.1\ndt = 0.01\nsteps = 6\n[coefficients]\ntau = 0.8\n")
}

/// `n` equal microcontrollers with `memory` bytes that compute in `format`.
fn boards(n: usize, memory: u64, format: &str) -> String {
    let ids: Vec<String> = (0..n).map(|i| format!("m{i}")).collect();
    let devices: Vec<String> = ids.iter().map(|id| format!("  - {{id: {id}, class: mcu, flops: 1000000, memory_bytes: {memory}, numeric: {format}}}\n")).collect();
    format!("networks:\n  - {{id: radio, kind: wireless, devices: [{}]}}\ndevices:\n{}", ids.join(", "), devices.concat())
}

#[test]
fn a_room_on_microcontrollers() {
    let dir: PathBuf = std::env::temp_dir().join(format!("dyne-lbm-command-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (file, devices, out) = (dir.join("room.toml"), dir.join("boards.yaml"), dir.join("out"));
    std::fs::write(&file, problem("[8, 6, 6]")).unwrap();
    for format in ["f64", "f32"] {
        let _ = std::fs::remove_dir_all(&out);
        std::fs::write(&devices, boards(3, 400_000, format)).unwrap();
        let text = ok(&["partition", s(&file), "--devices", s(&devices), "-o", s(&out)]);
        assert!(text.contains(".wasm (") && !text.contains("no artifact"), "{text}");
        let plan = PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
        assert!(plan.parts.len() > 1, "{text}");
        for part in &plan.parts {
            let cells: u64 = part.units.iter().map(|(a, b)| b - a + 1).sum();
            let memory = part.module.as_ref().expect("the plan counts the module");
            let declared = memory.total() - memory.code;
            assert!(declared >= if cells <= 96 { 65536 } else { 131072 } && part.memory_bytes <= 400_000, "{cells} cells: {declared}");
        }
        ok(&["verify", s(&out)]);
        let ran = ok(&["run", s(&out), "--verify-single"]);
        assert!(ran.contains("the parts' modules on simulated boards give the same values bit for bit: yes\n"), "{ran}");
        assert!(ran.trim_end().ends_with(": yes"), "{ran}");
    }
    // more cells than the boards' solvers hold, however much memory they have
    std::fs::write(&devices, boards(2, 4_000_000, "f64")).unwrap();
    std::fs::write(&file, problem("[4, 24, 24]")).unwrap();
    let e = dyne(&["partition", s(&file), "--devices", s(&devices), "-o", s(&dir.join("large"))]).unwrap_err();
    assert!(e.contains("\"code\":\"E_INFEASIBLE_MEMORY\"") && e.contains("at most 640 units"), "{e}");
    // in two dimensions another build, which holds more cells (issue #680)
    std::fs::write(&file, problem("[30, 24]")).unwrap();
    let flat = dir.join("flat");
    ok(&["partition", s(&file), "--devices", s(&devices), "-o", s(&flat)]);
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(flat.join("plan.json")).unwrap()).unwrap();
    for part in &plan.parts {
        let cells: u64 = part.units.iter().map(|(a, b)| b - a + 1).sum();
        let memory = part.module.as_ref().expect("the plan counts the module");
        assert_eq!(memory.total() - memory.code, if cells <= 192 { 65536 } else { 131072 }, "{cells} cells");
    }
    ok(&["verify", s(&flat)]);
    let ran = ok(&["run", s(&flat), "--verify-single"]);
    assert!(ran.contains("the parts' modules on simulated boards give the same values bit for bit: yes\n"), "{ran}");
    std::fs::remove_dir_all(&dir).unwrap();
}
