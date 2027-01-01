//! The small models of a converted model on boards, with the global model on a computer (issue #574): the firmware's own C code,
//! one process per board, and `dyne_split::part_boards::join` for the devices that are not boards. They talk over UDP with
//! the same messages, and every device ends with the bits of the converted model on one device. The same for a Poisson problem,
//! whose global component is on the computer (issue #575).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::net::UdpSocket;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use dyne_split::board::crc32;
use dyne_split::commands::RunSettings;
use dyne_split::part_boards::{join, poisson_run, small_model_boards, SharedRun};
use dyne_split::peer::Waits;

fn dyne(args: &[&str]) -> String {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("dyne {args:?}: {}", e.to_json()))
}

fn waits() -> Waits {
    Waits { give_up: Duration::from_secs(30), drain: Duration::from_millis(1500), ..Waits::default() }
}

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [6, 4]\nspacing = 0.05\ndt = 0.001\nsteps = 4\n\n[coefficients]\nalpha = 0.5\n";
const POISSON: &str = "[problem]\nkind = \"poisson\"\ngrid = [6, 5]\nspacing = 0.1\ndt = 1\nsteps = 1\n[boundary]\nkind = \"fixed\"\n";

/// `problem` split by `dyne partition` with the options `more` for `boards` microcontrollers, and a computer if it is to be
/// converted into small models.
fn convert(name: &str, problem: &str, boards: usize, more: &[&str]) -> (PathBuf, SharedRun, Vec<u16>) {
    let dir = std::env::temp_dir().join(format!("dyne-small-models-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("problem.toml"), problem).unwrap();
    let models = problem == HEAT;
    let ids: Vec<String> = (0..boards).map(|i| format!("m{i}")).chain(models.then(|| "pc".to_string())).collect();
    let devices: String = ids.iter().map(|id| if id == "pc" { "  - {id: pc, class: cpu}\n".to_string() } else { format!("  - {{id: {id}, class: mcu}}\n") }).collect();
    std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: radio, kind: wireless, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))).unwrap();
    let path = |p: &str| dir.join(p).to_str().unwrap().to_string();
    let (file, map, out) = (path("problem.toml"), path("device.yaml"), path("out"));
    dyne(&[&["partition", &file, "--devices", &map, "--ai-mode", if models { "structure-native" } else { "exact" }, "-o", &out][..], more].concat());
    // an address per device, and one of its own for the global model
    let held: Vec<UdpSocket> = (0..ids.len() + 1).map(|_| UdpSocket::bind("127.0.0.1:0").unwrap()).collect();
    let ports: Vec<u16> = held.iter().map(|s| s.local_addr().unwrap().port()).collect();
    let addresses: BTreeMap<String, String> = ids.iter().map(String::as_str).chain(["global"]).zip(&ports).map(|(id, p)| (id.to_string(), format!("127.0.0.1:{p}"))).collect();
    let out = dir.join("out");
    let run = if models { small_model_boards(&out, &addresses, &RunSettings::default(), 5) } else { poisson_run(&out, &addresses, 5) }.unwrap_or_else(|e| panic!("{}", e.to_json()));
    drop(held);
    let of_parts = run.boards.iter().map(|b| ports[ids.iter().position(|id| *id == b.device).unwrap()]).collect();
    (dir, run, of_parts)
}

/// Runs every part on a microcontroller as a process of the firmware's code, and the other parts and the global model here.
fn run_mixed(name: &str, problem: &str, boards: usize, more: &[&str], loss: &str) {
    let (dir, run, ports) = convert(name, problem, boards, more);
    assert!(run.uses > 1);
    let started: Vec<_> = run
        .boards
        .iter()
        .filter(|b| b.on_board)
        .map(|b| {
            let (file, message) = (dir.join(format!("{}.wasm", b.part)), dir.join(format!("{}.json", b.part)));
            std::fs::write(&file, &run.models.modules[b.part].bytes).unwrap();
            std::fs::write(&message, b.message.replace("\"mode\":{", &format!("\"mode\":{{{loss}"))).unwrap();
            let child = Command::new(env!("CARGO_BIN_EXE_board")).arg(file).arg(message).arg(ports[b.part].to_string()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
            (b, child)
        })
        .collect();
    // microcontrollers and a computer in one run: the computer has a small model of its own too
    assert!(started.len() == boards && started.len() + usize::from(problem == HEAT) == run.boards.len(), "{name}: {:?}", run.boards);
    let here: Vec<usize> = run.boards.iter().filter(|b| !b.on_board).map(|b| b.part).collect();
    std::thread::scope(|scope| {
        let global = scope.spawn(|| join(&run, None, &waits()));
        let parts: Vec<_> = here.iter().map(|&p| { let run = &run; (p, scope.spawn(move || join(run, Some(p), &waits()))) }).collect();
        for (p, t) in parts {
            let joined = t.join().unwrap().unwrap_or_else(|e| panic!("{name}, part {p} here: {}", e.to_json()));
            assert_eq!(crc32(&joined.values), run.boards[p].expected_crc32, "{name}, part {p} here");
        }
        let joined = global.join().unwrap().unwrap_or_else(|e| panic!("{name}, the global model: {}", e.to_json()));
        assert_eq!(joined.values, run.free_outputs);
        assert_eq!(joined.traffic.sent, run.uses * run.models.calls * run.boards.len() as u64);
        assert!(loss.is_empty() || joined.traffic.resent > 0);
    });
    for (b, child) in started {
        let text = String::from_utf8(child.wait_with_output().unwrap().stdout).unwrap();
        let want = format!("\"state\":\"done\",\"wire\":2,\"crc32\":\"0x{:08X}\"", b.expected_crc32);
        assert!(text.contains(&want), "{name}, part {}: expected {want} in\n{text}", b.part);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

const TRAINED: [&str; 9] = ["--direct-conversion", "forbid", "--metric-threshold", "none", "--max-steps", "5", "--data-gen", "seed=3,count=16", "--allow-unverified"];

#[test]
fn trained_small_models_on_boards_with_the_global_model_on_a_computer() {
    run_mixed("trained", HEAT, 3, &TRAINED, "");
}

#[test]
fn the_same_when_a_third_of_the_datagrams_is_lost() {
    run_mixed("lossy", HEAT, 3, &TRAINED, "\"test_drop\":0.3,");
}

#[test]
fn small_models_with_the_problems_own_coefficients() {
    run_mixed("linear", HEAT, 2, &[], "");
}

#[test]
fn a_poisson_problem_with_its_global_component_on_a_computer() {
    let fewer = ["--set", "solve_tolerance=1/100"];
    run_mixed("poisson", POISSON, 3, &fewer, "");
    run_mixed("poisson-lossy", POISSON, 2, &fewer, "\"test_drop\":0.1,");
}
