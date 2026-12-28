//! What a microcontroller's module asks for (issue #561): the memory it declares is the least that holds its part,
//! and fits the default microcontroller, and the two builds of the solver give the same values.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::commands::{self, Input, PartitionSettings, RunSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::part_module::{flux_part_modules, memory_for, module_memory, run_part_modules, solver_for, SMALL_OWN};
use dyne_split::{netrun::NetOptions, problem_file::parse, Split};

const PAGE: u64 = 65536;

#[test]
fn a_module_declares_the_least_memory_that_holds_its_part() {
    let small = memory_for(SMALL_OWN).unwrap().unwrap();
    let large = memory_for(SMALL_OWN + 1).unwrap().unwrap();
    assert_eq!((small.linear, large.linear), (PAGE, 2 * PAGE));
    // the stack and the static data are inside, and the larger build does not fit in one page
    assert!(0 < small.used && small.used <= PAGE && PAGE < large.used && large.used <= 2 * PAGE, "{small:?} {large:?}");
    assert_eq!(memory_for(2048).unwrap(), Some(large));
    assert_eq!(memory_for(2049).unwrap(), None);
    // with its code it fits 90 % of the default microcontroller's 262144 bytes
    assert!(large.total() * 10 <= 262_144 * 9 && small.total() < large.total());
    assert!(module_memory(b"not a module").is_err());
}

/// The same parts from either build: the same bits. A part beyond the small build's arrays is refused by it.
#[test]
fn both_builds_compute_the_same() {
    let problem = |n: usize| parse(&format!("[problem]\nkind = \"wave\"\ngrid = [{n}]\nspacing = 1\ndt = 0.5\nsteps = 1\n[coefficients]\nc = 1\n")).unwrap();
    let run = |n: usize, units: usize| {
        let split = Split { device: (0..n).map(|v| v * 2 / n).collect() };
        let modules = flux_part_modules(solver_for(units).unwrap(), &problem(n), &split).unwrap();
        run_part_modules(&modules.iter().map(|m| m.bytes.as_slice()).collect::<Vec<_>>(), 30, &NetOptions::new(0.1, 1000, 1500)).map(|r| r.0)
    };
    let bits = |x: Vec<f64>| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(run(2 * SMALL_OWN, SMALL_OWN).unwrap()), bits(run(2 * SMALL_OWN, 2048).unwrap()));
    assert!(run(2 * SMALL_OWN + 2, SMALL_OWN).is_err() && run(2 * SMALL_OWN + 2, 2048).is_ok());
}

/// A split over two boards of the default size, one much faster: each part gets the build of its size, and the
/// modules give the run's values.
#[test]
fn every_part_gets_the_build_of_its_size() {
    let dir = std::env::temp_dir().join(format!("dyne-module-memory-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("p.toml"), "[problem]\nkind = \"heat\"\ngrid = [2000]\nspacing = 1\ndt = 1\nsteps = 20\n[coefficients]\nalpha = 0.2\n").unwrap();
    let map = "networks:\n  - {id: radio, kind: wireless, latency_s: 0.000001, devices: [fast, slow]}\ndevices:\n  - {id: fast, class: mcu, flops: 3000000}\n  - {id: slow, class: mcu, flops: 1000000}\n";
    let input = Input::read(&dir.join("p.toml")).unwrap();
    let devices = DeviceMapInput::from_yaml(map).unwrap();
    let mut part = commands::partition(&input, &devices, &PartitionSettings::default()).unwrap();
    let Input::Problem { file, .. } = &input else { panic!() };
    dyne_split::part_module::add_modules(&mut part, file, None).unwrap();
    let units = |p: &dyne_split::plan::PlanPart| p.units.iter().map(|(a, b)| b - a + 1).sum::<u64>() as usize;
    let mut sizes = Vec::new();
    for p in &part.plan.parts {
        let (_, bytes) = part.modules.iter().find(|(name, _)| Some(name) == p.artifact.as_ref()).unwrap();
        let (is, before) = (module_memory(bytes).unwrap(), memory_for(units(p)).unwrap().unwrap());
        // known before the module exists, up to its configuration
        assert_eq!((is.linear, is.used), (before.linear, before.used));
        assert!(is.code > before.code);
        sizes.push(is.linear / PAGE);
    }
    sizes.sort();
    assert_eq!(sizes, [1, 2], "{:?}", part.plan.parts.iter().map(units).collect::<Vec<_>>());
    let out = dir.join("out");
    commands::write_output(&out, &input, &devices, &part).unwrap();
    let ran = commands::run(&out, &RunSettings { verify_single: true, ..RunSettings::default() }).unwrap();
    assert!(ran.equal_to_single == Some(true) && ran.text.contains("the parts' modules on simulated boards give the same values bit for bit: yes"), "{}", ran.text);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The matcher and the plan count a module, not its units: a board holds 2048 units, 1024 where only the smaller
/// build fits, or none; and the plan says what the bytes are.
#[test]
fn the_split_counts_modules() {
    let split = |grid: usize, boards: &[u64], cpu: bool| {
        let dir = std::env::temp_dir().join(format!("dyne-module-count-{}-{grid}-{}-{cpu}", std::process::id(), boards.iter().sum::<u64>()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("p.toml"), format!("[problem]\nkind = \"heat\"\ngrid = [{grid}]\nspacing = 1\ndt = 1\nsteps = 3\n[coefficients]\nalpha = 0.2\n")).unwrap();
        let mut names: Vec<String> = (0..boards.len()).map(|i| format!("b{i}")).collect();
        let mut devices: String = boards.iter().enumerate().map(|(i, m)| format!("  - {{id: b{i}, class: mcu, memory_bytes: {m}}}\n")).collect();
        if cpu {
            names.push("pc".to_string());
            devices += "  - {id: pc, class: cpu}\n";
        }
        let map = DeviceMapInput::from_yaml(&format!("networks:\n  - {{id: lan, kind: wired, devices: [{}]}}\ndevices:\n{devices}", names.join(", "))).unwrap();
        let made = commands::partition(&Input::read(&dir.join("p.toml")).unwrap(), &map, &PartitionSettings::default());
        std::fs::remove_dir_all(&dir).unwrap();
        made
    };
    let units = |p: &dyne_split::plan::PlanPart| p.units.iter().map(|(a, b)| b - a + 1).sum::<u64>();
    // two boards hold two full modules, and not one unit more
    let full = split(4096, &[262_144; 2], false).unwrap();
    for p in &full.plan.parts {
        let m = p.module.unwrap();
        assert_eq!((units(p), m.state, m.buffers, m.stack), (2048, 2048 * 8, 8, 8192));
        assert_eq!((m.total(), m.total() - m.code), (p.memory_bytes, 2 * PAGE));
        assert!(m.code % 4096 == 0 && m.code >= memory_for(2048).unwrap().unwrap().code);
    }
    let text = full.plan.to_json();
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&text).unwrap(), full.plan);
    let e = split(4097, &[262_144; 2], false).unwrap_err();
    assert!(e.code.as_str() == "E_INFEASIBLE_MEMORY" && e.message.contains("at most 2048 units"), "{}", e.to_json());
    // 100000 bytes: 90 % of it holds the build of one page
    let half = split(2048, &[100_000; 2], false).unwrap();
    assert!(half.plan.parts.iter().all(|p| units(p) == 1024 && p.module.unwrap().total() < 90_000));
    assert!(split(2049, &[100_000; 2], false).is_err());
    // 64000 bytes hold no module: the board gets no part, and the plan says why
    let without = split(64, &[64_000], true).unwrap();
    assert!(without.plan.parts.iter().all(|p| p.device == "pc" && p.module.is_none()));
    assert!(without.plan.analysis.notes.iter().any(|n| n.contains("no module fits") && n.contains("b0")), "{:?}", without.plan.analysis.notes);
    let e = split(64, &[64_000; 3], false).unwrap_err();
    assert!(e.code.as_str() == "E_INFEASIBLE_MEMORY" && e.message.starts_with("a part on a microcontroller is a module, and not every device has room for one: ") && e.message.contains("the smallest module needs"), "{}", e.to_json());
}
