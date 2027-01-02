//! The split of a model with very many units does not depend on how many cores the computer has.
//!
//! From 20 000 blocks on the matcher works with threads, as many as the process has cores. Here `dyne partition` runs
//! once with all cores and once held to a single one (`taskset`, Linux only), and the plans have to be the same byte
//! for byte. The devices are four, because halves are also found in other ways that use no
//! threads; and the cut may not be longer than that of four equal rectangles, so that two equally wrong plans would show.
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.
#![cfg(target_os = "linux")]

use std::path::Path;
use std::process::Command;

const NX: usize = 160;
const NY: usize = 131;

fn plan(dir: &Path, name: &str, one_core: bool) -> String {
    let dyne = env!("CARGO_BIN_EXE_dyne");
    let mut command = if one_core { Command::new("taskset") } else { Command::new(dyne) };
    if one_core {
        // the first core this process may use: a container need not have core 0
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let allowed = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).unwrap().trim();
        command.args(["-c", allowed.split([',', '-']).next().unwrap(), dyne]);
    }
    let out = dir.join(name);
    let run = command.args(["partition", "heat.toml", "--nodes", "4", "-o"]).arg(&out).current_dir(dir).output().unwrap_or_else(|e| panic!("{name}: {e}"));
    assert!(run.status.success(), "{name}: {}{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
    std::fs::read_to_string(out.join("plan.json")).unwrap()
}

#[test]
fn one_core_and_all_cores_give_the_same_plan() {
    const { assert!(NX * NY > 20_000) }
    if std::thread::available_parallelism().map_or(1, |n| n.get()) < 2 {
        println!("not checked: this computer has one core");
        return;
    }
    let dir = std::env::temp_dir().join(format!("dyne-many-units-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("heat.toml"), format!("[problem]\nkind = \"heat\"\ngrid = [{NX}, {NY}]\nspacing = 0.1\ndt = 0.01\nsteps = 2\n\n[coefficients]\nalpha = 0.1\n")).unwrap();
    let (all, one) = (plan(&dir, "all", false), plan(&dir, "one", true));
    assert!(all == one, "the plan depends on the number of cores");
    let plan = dyne_split::plan::PartitionPlan::from_json(&all).unwrap_or_else(|e| panic!("{}", e.to_json()));
    // two by two: one cut of 160 faces and one of 131, with a step where the halves of the odd side cannot be equal
    let faces: u64 = plan.interfaces.iter().map(|i| i.variables).sum();
    assert!(plan.parts.len() == 4 && faces <= (NX + NY + 2) as u64, "{} parts, {faces} faces", plan.parts.len());
    std::fs::remove_dir_all(&dir).unwrap();
}
