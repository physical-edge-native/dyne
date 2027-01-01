//! A run on several computers in which another computer's device has an engine (issue #625): the process that has the plan
//! has none, and `dyne-gpu node` computes the device of the class `gpu`. Needs no GPU: ONNX Runtime on the CPU
//! (feature `onnxruntime`), and the kernel compiled by a C compiler (feature `cuda`).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg(any(feature = "onnxruntime", feature = "cuda"))]

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

use dyne_split::commands::main;

/// A process of `dyne-gpu node`, and the line for the list of computers that names it.
struct Node(Child, String);

impl Node {
    fn start() -> Node {
        let mut child = Command::new(env!("CARGO_BIN_EXE_dyne-gpu")).args(["node", "--listen", "127.0.0.1:0"]).stdout(Stdio::piped()).spawn().unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let mut line = |start: &str| lines.next().unwrap().unwrap().strip_prefix(start).unwrap().to_string();
        let place = format!("{} {}", line("listening on "), line("key "));
        Node(child, place)
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn dyne(words: &[&str]) -> String {
    main(&words.iter().map(|w| w.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

/// The input split over a cpu here and a gpu elsewhere, in several turns, and run with `--engine cpu`.
fn run(name: &str, file: &str, input: &[u8], more: &[&str]) -> String {
    let dir: PathBuf = std::env::temp_dir().join(format!("dyne-gpu-computers-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |name: &str| dir.join(name).display().to_string();
    std::fs::write(path(file), input).unwrap();
    std::fs::write(path("device.yaml"), "version: 1\nnetworks:\n  - {id: lan, kind: wired, devices: [a, b]}\ndevices:\n  - {id: a, class: cpu, flops: 1e6}\n  - {id: b, class: gpu, flops: 1e6}\n").unwrap();
    dyne(&[&["partition", &path(file), "--devices", &path("device.yaml"), "--parts", "4", "-o", &path("out")], more].concat());
    let node = Node::start();
    std::fs::write(path("computers.txt"), format!("a here\nb {}\n", node.1)).unwrap();
    let text = dyne(&["run", &path("out"), "--on", &path("computers.txt"), "--engine", "cpu", "--verify-single"]);
    std::fs::remove_dir_all(&dir).unwrap();
    text
}

#[cfg(feature = "onnxruntime")]
#[test]
fn a_model_with_onnx_runtime_on_another_computer() {
    let text = run("onnx", "m.onnx", &dyne_gpu::models::dense(dyne_split::num::Format::F32, 4, 32, 4).onnx, &[]);
    for line in ["a computed with Dyne's own arithmetic\n", "b computed with CPU, onnxruntime", "on another computer: b (127.0.0.1:", "compared with one device: within the tolerance of 1/10000\n"] {
        assert!(text.contains(line), "{line}{text}");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn a_problem_with_the_kernel_on_another_computer() {
    let text = run("heat", "heat.toml", b"[problem]\nkind = \"heat\"\ngrid = [12, 10, 32]\nspacing = 1\ndt = 1\nsteps = 11\n\n[coefficients]\nalpha = 0.15\n", &["--set", "compute_format=f32"]);
    for line in ["a computed with Dyne's own arithmetic\n", "b computed with ", "on another computer: b (127.0.0.1:"] {
        assert!(text.contains(line), "{line}{text}");
    }
    assert!(text.contains("compared with one device: within the tolerance of") || text.contains("bit for bit: yes"), "{text}");
}
