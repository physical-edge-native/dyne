//! `dyne partition` writes the files for microcontrollers of a converted model and of a Poisson problem (issue #628): they
//! are those the boards' run needs, `dyne verify` checks them, and `dyne replace` renews them.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use dyne_split::commands::RunSettings;
use dyne_split::part_boards::{poisson_run, small_model_boards};

fn run(args: &[&str]) -> Result<String, String> {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).map_err(|e| e.to_json())
}

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [6, 4]\nspacing = 0.05\ndt = 0.001\nsteps = 1\n\n[coefficients]\nalpha = 0.5\n";
const POISSON: &str = "[problem]\nkind = \"poisson\"\ngrid = [6, 5]\nspacing = 0.1\ndt = 1\nsteps = 1\n[boundary]\nkind = \"fixed\"\n";
const TRAINED: [&str; 10] = ["--ai-mode", "structure-native", "--direct-conversion", "forbid", "--metric-threshold", "none", "--max-steps", "5", "--data-gen", "seed=3,count=16"];

/// `problem` split over `boards` microcontrollers and, if `pc`, a computer: the folder and what the command printed.
fn split(name: &str, problem: &str, boards: usize, pc: bool, more: &[&str]) -> (PathBuf, String) {
    let dir = std::env::temp_dir().join(format!("dyne-board-files-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let printed = again(&dir, problem, boards, pc, more);
    (dir, printed)
}

fn again(dir: &Path, problem: &str, boards: usize, pc: bool, more: &[&str]) -> String {
    std::fs::write(dir.join("problem.toml"), problem).unwrap();
    let ids: Vec<String> = (0..boards).map(|i| format!("m{i}")).chain(pc.then(|| "pc".to_string())).collect();
    let devices: String = ids.iter().map(|id| format!("  - {{id: {id}, class: {}}}\n", if id == "pc" { "cpu" } else { "mcu" })).collect();
    std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: radio, kind: wireless, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))).unwrap();
    let path = |p: &str| dir.join(p).to_str().unwrap().to_string();
    run(&[&["partition", &path("problem.toml"), "--devices", &path("device.yaml"), "--allow-unverified", "-o", &path("out")][..], more].concat()).unwrap_or_else(|e| panic!("{e}"))
}

fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let Ok(list) = std::fs::read_dir(dir.join("out/boards")) else { return BTreeMap::new() };
    list.map(|e| e.unwrap()).map(|e| (e.file_name().into_string().unwrap(), std::fs::read(e.path()).unwrap())).collect()
}

fn addresses(boards: usize) -> BTreeMap<String, String> {
    (0..boards).map(|i| format!("m{i}")).chain(["pc".to_string(), "global".to_string()]).enumerate().map(|(k, id)| (id, format!("127.0.0.1:{}", 4210 + 10 * k))).collect()
}

/// The files are, byte for byte, those of the run that was compared with one device (`dyne_split::part_boards`).
#[test]
fn the_files_are_those_whose_run_has_the_bits_of_one_device() {
    let (dir, printed) = split("model", HEAT, 2, true, &TRAINED);
    let want = small_model_boards(&dir.join("out"), &addresses(2), &RunSettings::default(), 1).unwrap();
    let written = files(&dir);
    // (the computer's part is no file for a board)
    assert!(written.len() == 2 && want.boards.len() == 3, "{printed}");
    for b in want.boards.iter().filter(|b| b.on_board) {
        let name = format!("part-{:04}.wasm", b.part);
        assert!(written[&name] == want.models.modules[b.part].bytes && printed.contains(&format!("part {} on {}: boards/{name} (", b.part, b.device)), "{printed}");
    }
    std::fs::remove_dir_all(dir).unwrap();

    let (dir, printed) = split("poisson", POISSON, 3, false, &[]);
    let want = poisson_run(&dir.join("out"), &addresses(3), 1).unwrap();
    let written: Vec<Vec<u8>> = files(&dir).into_values().collect();
    assert_eq!(written, want.models.modules.iter().map(|m| m.bytes.clone()).collect::<Vec<_>>(), "{printed}");
    assert!(printed.contains("run together with its global component"), "{printed}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_changed_file_is_found_and_a_replaced_part_gets_a_new_one() {
    let (dir, _) = split("changed", HEAT, 2, false, &TRAINED);
    let (out, first) = (dir.join("out"), dir.join("out/boards/part-0000.wasm"));
    let out = out.to_str().unwrap();
    run(&["verify", out]).unwrap();
    let before = files(&dir);
    // one digit of a weight; another part's file; no file
    let mut wrong = before["part-0000.wasm"].clone();
    let digit = wrong.iter().rposition(|b| b.is_ascii_digit()).unwrap();
    wrong[digit] = if wrong[digit] == b'1' { b'2' } else { b'1' };
    for bytes in [Some(&wrong), Some(&before["part-0001.wasm"]), None] {
        match bytes {
            Some(b) => std::fs::write(&first, b).unwrap(),
            None => std::fs::remove_file(&first).unwrap(),
        }
        let e = run(&["verify", out]).unwrap_err();
        assert!(e.contains("E_PLAN_INVALID") && e.contains("boards/part-0000.wasm"), "{e}");
    }
    std::fs::write(&first, &before["part-0000.wasm"]).unwrap();
    // the problem's own step in place of a small model
    let printed = run(&["replace", out, "--part", "0", "--solver", dir.join("problem.toml").to_str().unwrap()]).unwrap_or_else(|e| panic!("{e}"));
    assert!(printed.contains("boards/part-0000.wasm") && files(&dir)["part-0000.wasm"] != before["part-0000.wasm"], "{printed}");
    run(&["verify", out]).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_split_that_boards_cannot_take_says_why_and_leaves_no_old_files() {
    // (a map without a microcontroller says nothing about boards)
    let (dir, printed) = split("refused", HEAT, 0, true, &TRAINED);
    assert!(!printed.contains("for the board") && !printed.contains("no files for") && files(&dir).is_empty(), "{printed}");
    assert!(again(&dir, HEAT, 2, false, &TRAINED).contains("boards/part-0001.wasm"));
    assert_eq!(files(&dir).len(), 2);
    // the boards have no realtime mode
    let printed = again(&dir, &HEAT.replace("alpha = 0.5", "alpha = 0.001").replace("dt = 0.001", "dt = 0.5"), 2, false, &[&TRAINED[..], &["--mode", "realtime"]].concat());
    assert!(printed.contains("note: no files for the parts on microcontrollers") && printed.contains("the synchronous mode only") && files(&dir).is_empty(), "{printed}");
    run(&["verify", dir.join("out").to_str().unwrap()]).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}
