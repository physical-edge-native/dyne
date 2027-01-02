//! `dyne partition` writes the files for microcontrollers of a converted model and of a Poisson problem (issue #628): they
//! are those the boards' run needs, `dyne verify` checks them, and `dyne replace` renews them.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use dyne_split::commands::RunSettings;
use dyne_split::part_boards::{poisson_run, small_model_boards};
use dyne_split::part_module::{module_memory, read_part_module};
use dyne_split::plan::PartitionPlan;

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

fn plan(dir: &Path) -> PartitionPlan {
    PartitionPlan::from_json(&std::fs::read_to_string(dir.join("out/plan.json")).unwrap()).unwrap()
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
        assert!(written[&name] == want.models.modules[b.part].bytes && printed.contains(&format!("part {} on {}: boards/{name} for the board, which needs ", b.part, b.device)), "{printed}");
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
    // the plan's own words about the file
    let path = dir.join("out/plan.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let at = text.rfind("\"board_file\":").unwrap();
    for (from, to) in [("\"links\":11904", "\"links\":11905"), ("\"declared\":65536", "\"declared\":65537"), ("boards/part-0001.wasm", "boards/part-0000.wasm"), ("\"board_file\":", "\"another\":")] {
        let changed = text[at..].replacen(from, to, 1);
        assert_ne!(changed, text[at..], "{from}");
        // (the total follows, so that the plan can be read)
        let total = |by: u64| changed.split_once("\"total\":").map(|(a, b)| { let n: String = b.chars().take_while(char::is_ascii_digit).collect(); format!("{a}\"total\":{}{}", n.parse::<u64>().unwrap() + by, &b[n.len()..]) }).unwrap();
        std::fs::write(&path, format!("{}{}", &text[..at], total(u64::from(from.contains("links\"") || from.contains("declared"))))).unwrap();
        let e = run(&["verify", out]).unwrap_err();
        assert!(e.contains("E_PLAN_INVALID") && e.contains("parts[1].board_file"), "{from}: {e}");
    }
    std::fs::write(&path, text).unwrap();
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

/// What the plan states is what the file declares, its code and the firmware's buffers, and a board that has not that much
/// (a split may use nine tenths of it) stops the split before anything is written. These device maps passed before the files were counted.
#[test]
fn a_file_that_its_board_cannot_load_stops_the_split() {
    let trained = &TRAINED[..];
    let large = HEAT.replace("[6, 4]", "[40, 32]");
    // (the problem, the options, bytes of memory per board, what the largest file declares, whether it fits)
    let cases: [(&str, &str, &[&str], u64, u64, bool); 7] = [
        ("small-default", HEAT, trained, 262_144, 65_536, true),
        ("small-112k", HEAT, trained, 114_688, 65_536, false),
        ("small-128k", HEAT, trained, 131_072, 65_536, true),
        ("large-default", &large, trained, 262_144, 262_144, false),
        ("large-512k", &large, trained, 524_288, 262_144, true),
        ("poisson-64k", POISSON, &[], 65_536, 65_536, false),
        ("poisson-default", POISSON, &[], 262_144, 65_536, true),
    ];
    // (less than the smallest file of any model: this is said before the training, which here could not end)
    let endless = [&["--ai-mode", "structure-native", "--direct-conversion", "forbid", "--metric-threshold", "0.999", "--max-steps", "1000000000", "--data-gen", "seed=3,count=16"][..]].concat();
    let cases = [&cases[..], &[("before-training", HEAT, &endless[..], 65_536, 65_536, false)]].concat();
    for (name, problem, more, memory, declared, fits) in cases {
        let dir = std::env::temp_dir().join(format!("dyne-board-files-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("problem.toml"), problem).unwrap();
        let boards: String = ["m0", "m1"].map(|id| format!("  - {{id: {id}, class: mcu, memory_bytes: {memory}}}\n")).concat();
        std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: radio, kind: wireless, devices: [m0, m1]}}\ndevices:\n{boards}")).unwrap();
        let path = |p: &str| dir.join(p).to_str().unwrap().to_string();
        let got = run(&[&["partition", &path("problem.toml"), "--devices", &path("device.yaml"), "--allow-unverified", "-o", &path("out")][..], more].concat());
        if !fits {
            let e = got.unwrap_err();
            assert!(e.contains("E_INFEASIBLE_MEMORY") && e.contains(&format!("{declared} that its solver declares")) && e.contains(&format!("may use {}", memory * 9 / 10)), "{name}: {e}");
            assert!(!dir.join("out").exists(), "{name}");
        } else {
            got.unwrap_or_else(|e| panic!("{name}: {e}"));
            for p in plan(&dir).parts {
                let f = p.board_file.unwrap();
                let bytes = std::fs::read(dir.join("out").join(&f.path)).unwrap();
                let asks = module_memory(&bytes).unwrap();
                let links = read_part_module(&bytes).unwrap().links.len() as u64;
                assert!(links == 2 && (f.declared, f.links) == (asks.linear, links * dyne_split::board_files::LINK_BYTES) && f.declared == declared, "{name}: {f:?}");
                assert!(f.code % 4096 == 0 && f.code > 0 && f.total() <= memory * 9 / 10, "{name}: {f:?}");
            }
            run(&["verify", &path("out")]).unwrap();
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
