//! Every file a written plan names is there with the hash the plan gives, whichever writer wrote it (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::commands::{partition, write_output_with, Input, PartitionSettings};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::plan::PartitionPlan;
use dyne_split::sha256::sha256_hex;
use std::path::Path;

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [24]\nspacing = 0.1\ndt = 0.0025\nsteps = 20\n\n[coefficients]\nalpha = 1.0\n";

fn check(dir: &Path, parts: usize, ending: &str) {
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan.parts.len(), parts);
    for p in &plan.parts {
        let name = p.artifact.as_ref().unwrap_or_else(|| panic!("part {} names no artifact", p.id));
        assert!(name.ends_with(ending), "{name}");
        let bytes = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(Some(sha256_hex(&bytes)), p.artifact_sha256, "{name}");
    }
    assert!(dir.join("resource.yaml").exists());
}

#[test]
fn the_library_and_the_command_write_every_file_the_plan_names() {
    let dir = std::env::temp_dir().join(format!("dyne-written-plan-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("heat.toml");
    std::fs::write(&file, HEAT).unwrap();
    let input = Input::read(&file).unwrap();
    // computers get descriptions, microcontrollers modules
    for (class, ending) in [("cpu", ".json"), ("mcu", ".wasm")] {
        let yaml = format!("version: 1\nnetworks:\n  - {{id: lan, kind: wired, devices: [a, b]}}\ndevices:\n  - {{id: a, class: {class}}}\n  - {{id: b, class: {class}}}\n");
        let devices = DeviceMapInput::from_yaml(&yaml).unwrap();
        let part = partition(&input, &devices, &PartitionSettings::default()).unwrap_or_else(|e| panic!("{}", e.to_json()));
        let (library, command) = (dir.join(format!("{class}-library")), dir.join(format!("{class}-command")));
        part.write(&library).unwrap();
        check(&library, 2, ending);
        write_output_with(&command, &input, &devices, &part, &[]).unwrap();
        check(&command, 2, ending);
        // the command adds what a run needs
        assert!(command.join("problem.toml").exists() && !library.join("problem.toml").exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
