//! A run on several computers (issue #625): here every computer is a process of `dyne node` on 127.0.0.1, in part behind a
//! proxy that breaks the connections. The pass conditions C1 to C4 are those of
//! `docs/design/2027-01-01-several-computers.md`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use dyne_split::commands::main;
use dyne_split::error::SplitError;

fn dyne(args: &[&str]) -> Result<String, SplitError> {
    main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>())
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let dir = std::env::temp_dir().join(format!("dyne-computers-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("nodes")).unwrap();
        Folder(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }

    /// Devices that are slow, so that all of them get work.
    fn devices(&self, count: usize, memory: u64) -> String {
        let ids: Vec<String> = (0..count).map(|d| format!("d{d}")).collect();
        let mut text = format!("networks:\n  - {{id: lan, kind: wired, devices: [{}]}}\ndevices:\n", ids.join(", "));
        for id in &ids {
            text += &format!("  - {{id: {id}, class: cpu, memory_bytes: {memory}, flops: 1000000, storage_bytes_per_s: 1000000000}}\n");
        }
        let file = self.path(&format!("devices-{count}-{memory}.yaml"));
        std::fs::write(&file, text).unwrap();
        file
    }

    /// A dense network in which every layer reads all of the one before, for one input: devices exchange values.
    fn model(&self, wide: bool) -> String {
        const WIDTH: usize = 96;
        let (mut nodes, mut constants, mut cur) = (Vec::new(), Vec::new(), "x".to_string());
        for l in 0..6 {
            let (w, m, r, a) = (format!("w{l}"), format!("m{l}"), format!("r{l}"), format!("a{l}"));
            constants.push(tensor(&w, &[WIDTH, WIDTH], &numbers(l as u64, WIDTH * WIDTH).iter().map(|v| v / 20.0).collect::<Vec<_>>(), wide));
            nodes.extend([node("MatMul", &[&cur, &w], &m, &[]), node("Relu", &[&m], &r, &[]), node("Add", &[&cur, &r], &a, &[])]);
            cur = a;
        }
        let file = self.path(&format!("model-{wide}.onnx"));
        std::fs::write(&file, model_with(&nodes, &constants, &[Input { name: "x", int: false, dims: &[Some(1), Some(WIDTH)] }], &[&cur], wide, 17)).unwrap();
        file
    }

    fn heat(&self, boundary: &str, steps: u64) -> String {
        let file = self.path(&format!("heat-{boundary}-{steps}.toml"));
        std::fs::write(&file, format!("[problem]\nkind = \"heat\"\ngrid = [20, 48]\nspacing = 1\ndt = 1\nsteps = {steps}\n\n[coefficients]\nalpha = 0.15\n\n[boundary]\nkind = \"{boundary}\"\n")).unwrap();
        file
    }

    fn split(&self, input: &str, devices: &str, parts: usize, more: &[&str], out: &str) -> String {
        let out = self.path(out);
        let _ = std::fs::remove_dir_all(&out);
        dyne(&[&["partition", input, "--devices", devices, "--parts", &parts.to_string(), "-o", &out], more].concat()).unwrap()
    }

    /// The list of computers: `d0` is here unless there are as many nodes as devices.
    fn list(&self, devices: usize, nodes: &[(String, String)]) -> String {
        let here = devices - nodes.len();
        let mut text = String::from("# device  address  key\n");
        (0..here).for_each(|d| text += &format!("d{d} here\n"));
        nodes.iter().enumerate().for_each(|(i, (address, key))| text += &format!("d{} {address} {key}\n", here + i));
        let file = self.path("computers.txt");
        std::fs::write(&file, text).unwrap();
        file
    }

    /// The folders that nodes made for their runs and did not delete.
    fn left(&self) -> usize {
        std::fs::read_dir(self.0.join("nodes")).unwrap().count()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A process of `dyne node`.
struct Node {
    child: Child,
    out: BufReader<std::process::ChildStdout>,
    address: String,
    key: String,
}

impl Node {
    fn start(dir: &Folder) -> Node {
        let mut child = Command::new(env!("CARGO_BIN_EXE_dyne")).args(["node", "--listen", "127.0.0.1:0", "--folder", &dir.path("nodes")]).stdout(Stdio::piped()).spawn().unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut line = |start: &str| {
            let mut text = String::new();
            out.read_line(&mut text).unwrap();
            text.trim().strip_prefix(start).unwrap_or_else(|| panic!("{text:?}")).to_string()
        };
        let (address, key) = (line("listening on "), line("key "));
        Node { child, out, address, key }
    }

    fn place(&self) -> (String, String) {
        (self.address.clone(), self.key.clone())
    }

    /// The node's lines up to one that holds `text`.
    fn until(&mut self, text: &str) -> String {
        loop {
            let mut line = String::new();
            assert!(self.out.read_line(&mut line).unwrap() > 0, "the node ended before it said {text:?}");
            if line.contains(text) {
                return line;
            }
        }
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Passes connections on to `to` and breaks each after a number of bytes that differs from one to the next, with a short
/// delay now and then.
struct Proxy {
    address: String,
    broken: Arc<AtomicU64>,
    /// Nothing passes any more, and nobody is told.
    silent: Arc<AtomicBool>,
}

impl Proxy {
    fn start(to: &str, seed: u64, most: u64) -> Proxy {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let (broken, silent, to) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)), to.to_string());
        let (b, quiet) = (broken.clone(), silent.clone());
        std::thread::spawn(move || {
            let mut state = seed;
            for a in listener.incoming() {
                let (Ok(a), Ok(z)) = (a, TcpStream::connect(&to)) else { continue };
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let left = Arc::new(AtomicU64::new(400 + (state >> 33) % most));
                for (mut from, mut to) in [(a.try_clone().unwrap(), z.try_clone().unwrap()), (z, a)] {
                    let (left, broken, silent) = (left.clone(), b.clone(), quiet.clone());
                    std::thread::spawn(move || {
                        let mut buffer = [0u8; 1500];
                        while let Ok(n @ 1..) = from.read(&mut buffer) {
                            while silent.load(Ordering::SeqCst) {
                                std::thread::sleep(Duration::from_millis(50));
                            }
                            let have = left.load(Ordering::SeqCst);
                            // (a part of what was read still passes: frames are cut in the middle)
                            let pass = (n as u64).min(have) as usize;
                            left.store(have - pass as u64, Ordering::SeqCst);
                            if to.write_all(&buffer[..pass]).is_err() {
                                break;
                            }
                            if pass < n {
                                broken.fetch_add(1, Ordering::SeqCst);
                                break;
                            }
                            if have % 13 == 0 {
                                std::thread::sleep(Duration::from_millis(3));
                            }
                        }
                        let _ = (from.shutdown(Shutdown::Both), to.shutdown(Shutdown::Both));
                    });
                }
            }
        });
        Proxy { address, broken, silent }
    }
}

fn digest(text: &str) -> &str {
    text.split("sha256 of the final values ").nth(1).expect("the digest").split_whitespace().next().unwrap()
}

/// `N` of "sent between the computers: N values".
fn sent(text: &str) -> u64 {
    text.split("sent between the computers: ").nth(1).expect("the count").split(' ').next().unwrap().parse().unwrap()
}

fn run(dir: &Folder, out: &str, more: &[&str]) -> Result<String, SplitError> {
    dyne(&[&["run", &dir.path(out)], more].concat())
}

#[test]
fn c1_processes_have_the_bits_of_one_device() {
    let dir = Folder::new("c1");
    let nodes: Vec<Node> = (0..2).map(|_| Node::start(&dir)).collect();
    let mut cases = Vec::new();
    for wide in [false, true] {
        for devices in [2, 3] {
            for turns in [1, 3] {
                cases.push((dir.model(wide), vec![], devices, turns, format!("onnx, 64 bits: {wide}")));
                cases.push((dir.heat(if turns == 1 { "periodic" } else { "insulated" }, 25), if wide { vec![] } else { vec!["--set", "compute_format=f32"] }, devices, turns, format!("heat, 64 bits: {wide}")));
            }
        }
    }
    for (input, more, devices, turns, name) in cases {
        let memory = if turns == 1 { 1 << 30 } else if input.ends_with("toml") { 12_000 } else { 600 << 10 };
        let plan = dir.split(&input, &dir.devices(devices, memory), devices * turns, &more, "out");
        assert!(plan.contains(&format!("{devices} devices")), "{name}: {plan}");
        let alone = run(&dir, "out", &["--verify-single"]).unwrap();
        for elsewhere in [devices - 1, devices] {
            // (three devices elsewhere: two of them on one computer)
            let places: Vec<_> = (0..elsewhere).map(|i| nodes[i % 2].place()).collect();
            let text = run(&dir, "out", &["--on", &dir.list(devices, &places), "--verify-single"]).unwrap();
            assert!(text.contains("bit for bit: yes") && digest(&text) == digest(&alone), "{name}: {text}");
            assert!(text.contains(&format!("on another computer: d{}", devices - elsewhere)), "{name}: {text}");
            assert!(sent(&text) > 0, "{name}: {text}");
        }
    }
    // (a node deletes a run's folder after the run has ended here, so it is not ended before that)
    let ended = Instant::now();
    while dir.left() > 0 && ended.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(dir.left(), 0, "the nodes delete what they were sent");
    drop(nodes);
}

#[test]
fn a_problem_of_one_device_on_another_computer() {
    let dir = Folder::new("whole");
    let node = Node::start(&dir);
    for input in [dir.heat("fixed", 9), dir.model(false)] {
        dir.split(&input, &dir.devices(1, 1 << 30), 1, &[], "out");
        let alone = run(&dir, "out", &[]).unwrap();
        let text = run(&dir, "out", &["--on", &dir.list(1, &[node.place()]), "--verify-single"]).unwrap();
        assert!(text.contains("bit for bit: yes") && digest(&text) == digest(&alone), "{text}");
        assert!(text.contains("on this computer: nothing but this report"), "{text}");
    }
}

#[test]
fn c2_broken_connections_change_nothing() {
    let dir = Folder::new("c2");
    let nodes: Vec<Node> = (0..2).map(|_| Node::start(&dir)).collect();
    let direct: Vec<_> = nodes.iter().map(Node::place).collect();
    for (input, parts, memory, most) in [(dir.model(false), 9, 600 << 10, 100_000), (dir.heat("periodic", 120), 6, 12_000, 12_000)] {
        dir.split(&input, &dir.devices(3, memory), parts, &[], "out");
        let good = run(&dir, "out", &["--on", &dir.list(3, &direct)]).unwrap();
        assert!(good.contains("; 0 connections were made again"), "{good}");
        for seed in 1..4 {
            let proxies: Vec<Proxy> = nodes.iter().enumerate().map(|(i, n)| Proxy::start(&n.address, seed * 10 + i as u64, most)).collect();
            let through: Vec<_> = nodes.iter().zip(&proxies).map(|(n, p)| (p.address.clone(), n.key.clone())).collect();
            let text = run(&dir, "out", &["--on", &dir.list(3, &through), "--verify-single"]).unwrap();
            let broken: u64 = proxies.iter().map(|p| p.broken.load(Ordering::SeqCst)).sum();
            assert!(broken > 3, "the proxies broke {broken} connections only");
            println!("{broken} connections broken");
            assert!(text.contains("bit for bit: yes") && digest(&text) == digest(&good), "{text}");
            assert_eq!(sent(&text), sent(&good), "{text}");
            assert!(!text.contains("; 0 connections were made again"), "{text}");
        }
    }
}

/// A problem that takes some seconds on three devices.
fn long_run(dir: &Folder, places: &[(String, String)]) -> std::thread::JoinHandle<Result<String, SplitError>> {
    dir.split(&dir.heat("periodic", 2_000_000), &dir.devices(3, 12_000), 6, &[], "out");
    let (out, list) = (dir.path("out"), dir.list(3, places));
    std::thread::spawn(move || dyne(&["run", &out, "--on", &list]))
}

#[test]
fn c3_a_computer_that_ends_ends_the_run() {
    let dir = Folder::new("c3");
    let mut nodes: Vec<Node> = (0..2).map(|_| Node::start(&dir)).collect();
    let run = long_run(&dir, &nodes.iter().map(Node::place).collect::<Vec<_>>());
    nodes.iter_mut().for_each(|n| drop(n.until("begins")));
    std::thread::sleep(Duration::from_secs(1));
    let killed = Instant::now();
    nodes[1].child.kill().unwrap();
    let e = run.join().unwrap().unwrap_err();
    let line = nodes[0].until("failed");
    assert!(killed.elapsed() < Duration::from_secs(15), "{:?}", killed.elapsed());
    for text in [&e.message, &line] {
        assert!(text.contains("the computer of d2") && text.contains("is lost"), "{text}");
    }
    // the node that is left takes the next run
    dir.split(&dir.heat("periodic", 20), &dir.devices(2, 1 << 30), 2, &[], "next");
    let list = dir.list(2, &[nodes[0].place()]);
    assert!(dyne(&["run", &dir.path("next"), "--on", &list, "--verify-single"]).unwrap().contains("bit for bit: yes"));
}

#[test]
fn c3_a_computer_that_falls_silent_ends_the_run() {
    let dir = Folder::new("c3-silent");
    let mut nodes: Vec<Node> = (0..2).map(|_| Node::start(&dir)).collect();
    let proxy = Proxy::start(&nodes[1].address, 1, 1 << 30);
    let run = long_run(&dir, &[nodes[0].place(), (proxy.address.clone(), nodes[1].key.clone())]);
    nodes.iter_mut().for_each(|n| drop(n.until("begins")));
    std::thread::sleep(Duration::from_secs(1));
    let quiet = Instant::now();
    proxy.silent.store(true, Ordering::SeqCst);
    let e = run.join().unwrap().unwrap_err();
    let line = nodes[0].until("failed");
    assert!(quiet.elapsed() < Duration::from_secs(15), "{:?}", quiet.elapsed());
    for text in [&e.message, &line] {
        assert!(text.contains("the computer of d2") && text.contains("is lost"), "{text}");
    }
}

#[test]
fn c4_what_is_refused() {
    let dir = Folder::new("c4");
    let node = Node::start(&dir);
    dir.split(&dir.model(false), &dir.devices(2, 1 << 30), 2, &[], "out");
    let fails = |text: &str| {
        let file = dir.path("list.txt");
        std::fs::write(&file, text).unwrap();
        run(&dir, "out", &["--on", &file]).unwrap_err().message
    };
    // another key, in either direction of the proof
    let wrong = "00".repeat(32);
    assert!(fails(&format!("d0 here\nd1 {} {wrong}\n", node.address)).contains("the key is wrong"));
    // lists that do not fit the plan
    assert!(fails("d0 here\n").contains("no line for the device d1"));
    assert!(fails("d0 here\nd1 here\nd7 here\n").contains("d7 is not a device"));
    assert!(fails(&format!("d0 here\nd1 {} 12\n", node.address)).contains("line 2"));
    assert!(fails("d0 here\nd1 somewhere 1234567890123456789012345678901234\n").contains("ip:port"));
    // nobody there
    assert!(fails(&format!("d0 here\nd1 127.0.0.1:1 {wrong}\n")).contains("no connection to the computer of d1"));
    // an address that the whole world may reach
    let e = dyne(&["node", "--listen", "0.0.0.0:0"]).unwrap_err();
    assert!(e.message.contains("--allow-any-address"), "{}", e.message);
    assert!(dyne(&["node"]).unwrap_err().message.contains("192.168.1.20:4700"));
    // noise, and a caller that says nothing, disturb no run
    let mut noise = TcpStream::connect(&node.address).unwrap();
    noise.write_all(&[0xff; 4096]).unwrap();
    let _quiet = TcpStream::connect(&node.address).unwrap();
    let good = dir.list(2, &[node.place()]);
    assert!(run(&dir, "out", &["--on", &good, "--verify-single"]).unwrap().contains("bit for bit: yes"));
    // what several computers do not do yet
    assert!(run(&dir, "out", &["--on", &good, "--save", &dir.path("saves")]).unwrap_err().message.contains("not saved yet"));
    // simulated losses belong to devices inside one computer
    std::fs::write(dir.path("runtime.yaml"), "step_s: 0.1\ndrop_rate: 0.1\nseed: 3\n").unwrap();
    let e = run(&dir, "out", &["--on", &good, "--runtime", &dir.path("runtime.yaml")]).unwrap_err();
    assert!(e.message.contains("leave out --runtime or --on"), "{}", e.message);
    // a file that is not the plan's
    let model = std::fs::read_dir(dir.path("out/model")).unwrap().next().unwrap().unwrap().path();
    let mut bytes = std::fs::read(&model).unwrap();
    let at = bytes.windows(4).position(|w| w == b"Relu").unwrap();
    bytes[at..at + 4].copy_from_slice(b"Tanh");
    std::fs::write(&model, bytes).unwrap();
    assert!(run(&dir, "out", &["--on", &good]).unwrap_err().message.contains("not the one the schedule was made for"));
}
