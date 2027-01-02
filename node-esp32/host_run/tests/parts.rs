//! The parts of a plan through the firmware's own C code: one process per board, UDP between them, and the bits of the
//! run on one device (issue #573). `dyne partition` writes the parts, `dyne_split::part_boards` the boards' messages and
//! the checksum each must report.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use dyne_split::part_boards::{part_boards, PartBoard};
use dyne_split::sha256::sha256_hex;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-host-run-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dyne(args: &[&str]) -> String {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("dyne {args:?}: {}", e.to_json()))
}

/// `n` ports nobody listens on now.
fn ports(n: usize) -> Vec<u16> {
    let held: Vec<UdpSocket> = (0..n).map(|_| UdpSocket::bind("127.0.0.1:0").unwrap()).collect();
    held.iter().map(|s| s.local_addr().unwrap().port()).collect()
}

/// A split problem: its directory, a port per part, and the boards' messages.
struct Split {
    dir: PathBuf,
    ports: Vec<u16>,
    boards: Vec<PartBoard>,
}

/// `problem` from `units` initial values, on one microcontroller per number format in `formats`.
fn split(name: &str, problem: &str, units: usize, scale: f64, formats: &[&str]) -> Split {
    let dir = scratch(name);
    let start: Vec<u8> = (0..units).flat_map(|p| (scale * ((p * 7 + 3) % 11) as f64 / 11.0).to_le_bytes()).collect();
    std::fs::write(dir.join("start.f64"), &start).unwrap();
    std::fs::write(dir.join("problem.toml"), format!("{problem}[initial]\nfile = \"start.f64\"\nsha256 = \"{}\"\n", sha256_hex(&start))).unwrap();
    if problem.contains("room.vox") {
        std::fs::write(dir.join("room.vox"), walls()).unwrap();
    }
    let ids: Vec<String> = (0..formats.len()).map(|i| format!("m{i}")).collect();
    let devices: String = ids.iter().zip(formats).map(|(id, f)| format!("  - {{id: {id}, class: mcu, numeric: {f}}}\n")).collect();
    std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: radio, kind: wireless, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))).unwrap();
    let out = dir.join("out");
    dyne(&["partition", dir.join("problem.toml").to_str().unwrap(), "--devices", dir.join("device.yaml").to_str().unwrap(), "-o", out.to_str().unwrap()]);
    let ports = ports(formats.len());
    let addresses: BTreeMap<String, String> = ids.iter().zip(&ports).map(|(id, p)| (id.clone(), format!("127.0.0.1:{p}"))).collect();
    let boards = part_boards(&out, &addresses, None, 7).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!(boards.len(), formats.len());
    // the addresses are by device; `ports` by part from here on
    let ports = boards.iter().map(|b| ports[ids.iter().position(|id| *id == b.device).unwrap()]).collect();
    Split { dir: out, ports, boards }
}

/// Runs every board; what each printed. `change` edits a board's message before it gets it.
fn run(s: &Split, runs: u32, change: impl Fn(&PartBoard) -> String) -> Vec<String> {
    let started: Vec<_> = s
        .boards
        .iter()
        .map(|b| {
            let message = s.dir.join(format!("message-{}.json", b.part));
            std::fs::write(&message, change(b)).unwrap();
            board(&s.dir.join(&b.file), &message, s.ports[b.part], runs)
        })
        .collect();
    started.into_iter().map(|c| String::from_utf8(c.wait_with_output().unwrap().stdout).unwrap()).collect()
}

fn board(file: &Path, message: &Path, port: u16, runs: u32) -> std::process::Child {
    Command::new(env!("CARGO_BIN_EXE_board")).arg(file).arg(message).arg(port.to_string()).arg(runs.to_string()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap()
}

/// Every board's run ended `times` times with the checksum of the run on one device.
fn bits_of_one_device(name: &str, s: &Split, printed: &[String], times: usize) {
    for (b, text) in s.boards.iter().zip(printed) {
        let want = format!("\"state\":\"done\",\"wire\":2,\"crc32\":\"0x{:08X}\"", b.expected_crc32);
        assert_eq!(text.matches(&want).count(), times, "{name}, part {}: expected {want} in\n{text}", b.part);
        assert!(text.contains(&format!("\"part\":{}", b.part)) && !text.contains("\"state\":\"error\""), "{name}: {text}");
    }
}

fn lossy(b: &PartBoard) -> String {
    b.message.replace("\"mode\":{", "\"mode\":{\"test_drop\":0.3,")
}

fn grid(kind: &str, coefficients: &str) -> String {
    format!("[problem]\nkind = \"{kind}\"\ngrid = [10, 6]\nspacing = 0.1\ndt = 0.0025\nsteps = 40\n[coefficients]\n{coefficients}\n")
}

#[test]
fn heat_wave_vibration_diffusion_and_transport_have_the_bits_of_one_device() {
    let cases: [(&str, &str, &[&str]); 9] = [
        ("heat", "alpha = 0.5", &["f64"; 3]),
        ("wave", "c = 1.0", &["f64"; 3]),
        ("vibration", "k = 1000\nm = 1", &["f32"; 3]),
        ("advection_upwind", "u_x = 1.5\nu_y = 0.5", &["f64"; 3]),
        ("anisotropic_diffusion", "alpha_x = 0.9\nalpha_y = 0.1", &["f32"; 3]),
        ("fourth_order", "kappa = 0.0005", &["f32"; 3]),
        ("one_way_pair", "alpha = 0.5\nalpha_source = 0.3\ngamma = 2", &["f64"; 3]),
        ("heat", "alpha = 0.5", &["f32"; 4]),
        ("heat", "alpha = 0.5", &["q15.16", "f64", "q7.24"]),
    ];
    for (n, (kind, coefficients, formats)) in cases.into_iter().enumerate() {
        let s = split(&format!("grid-{n}"), &grid(kind, coefficients), 60, 1.0, formats);
        bits_of_one_device(kind, &s, &run(&s, 1, |b| b.message.clone()), 1);
        std::fs::remove_dir_all(s.dir.parent().unwrap()).unwrap();
    }
}

/// A flow that turns twice, along both axes (issue #575).
#[test]
fn a_flow_that_changes_has_the_bits_of_one_device() {
    for (n, (boundary, format)) in [("periodic", "f64"), ("insulated", "f32"), ("fixed", "f64")].into_iter().enumerate() {
        let problem = format!("[problem]\nkind = \"advection_upwind\"\ngrid = [10, 6]\nspacing = 0.1\ndt = 0.0025\nsteps = 40\n[flow]\nvelocity = [10, 3]\nvelocity_schedule = [[12, -10, 0], [25, 0, -8.5], [31, 7, 7]]\n[boundary]\nkind = \"{boundary}\"\n");
        let s = split(&format!("flow-{n}"), &problem, 60, 1.0, &[format; 3]);
        bits_of_one_device(boundary, &s, &run(&s, 2, lossy), 2);
        std::fs::remove_dir_all(s.dir.parent().unwrap()).unwrap();
    }
}

/// A room of 10 by 6 cells: a wall with a door, and a pillar.
fn walls() -> Vec<u8> {
    (0..60).map(|p| { let (x, y) = (p % 10, p / 10); u8::from((x == 5 && y != 2) || (x == 2 && y == 4)) }).collect()
}

/// Solid cells (issue #675): another solver, with a list of faces. Lost datagrams, and a second run of the same boards.
#[test]
fn rooms_with_walls_have_the_bits_of_one_device() {
    for (kind, coefficients, format) in [("heat", "alpha = 0.5", "f64"), ("wave", "c = 1.0", "f32"), ("vibration", "k = 1000\nm = 1", "f64")] {
        let problem = format!("{}[geometry]\nkind = \"voxel_file\"\nfile = \"room.vox\"\nsha256 = \"{}\"\n", grid(kind, coefficients), sha256_hex(&walls()));
        let s = split(&format!("walls-{kind}"), &problem, 60, 1.0, &[format; 3]);
        bits_of_one_device(kind, &s, &run(&s, 2, lossy), 2);
        std::fs::remove_dir_all(s.dir.parent().unwrap()).unwrap();
    }
}

#[test]
fn a_second_run_and_lost_datagrams_change_nothing() {
    let s = split("again", &grid("wave", "c = 1.0"), 60, 1.0, &["f64"; 3]);
    let printed = run(&s, 2, lossy);
    bits_of_one_device("wave", &s, &printed, 2);
    assert!(printed.iter().all(|t| t.contains("\"test_dropped\":") && !t.contains("\"test_dropped\":0}")), "{printed:?}");
    std::fs::remove_dir_all(s.dir.parent().unwrap()).unwrap();
}

#[test]
fn the_airflow_has_the_bits_of_one_device() {
    let room = "[problem]\nkind = \"lbm\"\ngrid = [8, 6, 6]\nspacing = 0.1\ndt = 0.01\nsteps = 6\n[coefficients]\ntau = 0.8\n";
    // (a plane has a build of its own, issue #680)
    let plane = room.replace("[8, 6, 6]", "[20, 12]");
    for (name, room, cells, format) in [("room-64", room, 288, "f64"), ("room-32", room, 288, "f32"), ("plane-64", &plane, 240, "f64"), ("plane-32", &plane, 240, "f32")] {
        let s = split(name, room, cells, 1.0, &[format; 3]);
        // a border cell's populations need several messages per step
        bits_of_one_device(name, &s, &run(&s, 1, lossy), 1);
        std::fs::remove_dir_all(s.dir.parent().unwrap()).unwrap();
    }
}

#[test]
fn a_board_refuses_what_is_not_its_part_and_stops_at_an_error() {
    let s = split("refused", &grid("heat", "alpha = 0.5"), 60, 1.0, &["f64"; 3]);
    let said = |file: &Path, message: &str| {
        let m = s.dir.join("message.json");
        std::fs::write(&m, message).unwrap();
        String::from_utf8(board(file, &m, 9, 1).wait_with_output().unwrap().stdout).unwrap()
    };
    let (own, b) = (s.dir.join(&s.boards[0].file), &s.boards[0]);
    // the file of another part; a file of another plan (here: a changed checksum); a solver without a part
    assert!(said(&s.dir.join(&s.boards[1].file), &b.message).contains("this board holds part 1 with crc32"));
    assert!(said(&own, &b.message.replace("\"crc32\":", "\"crc32\":1")).contains("this board holds part 0 with crc32"));
    let solver = s.dir.join("solver.wasm");
    std::fs::write(&solver, dyne_split::part_module::solver_for(10).unwrap()).unwrap();
    assert!(said(&solver, &b.message).contains("holds no part of a plan"));
    // a neighbour without an address, and both forms of configuration in one message
    let alone = format!("{}\"peers\":[]}},\"mode\":{{}}}}", b.message.split("\"peers\"").next().unwrap());
    assert!(said(&own, &alone).contains("no address for part"));
    assert!(said(&own, &b.message.replace("\"mode\":", "\"field2d\":{},\"mode\":")).contains("\"ok\":false"));
    // a file with a changed configuration that is still a WebAssembly file
    let (damaged, mut bytes) = (s.dir.join("damaged.wasm"), std::fs::read(&own).unwrap());
    let at = bytes.len() - 3;
    bytes[at] = b'x';
    std::fs::write(&damaged, bytes).unwrap();
    assert!(said(&damaged, &b.message).contains("cannot be read"));
    std::fs::remove_dir_all(s.dir.parent().unwrap()).unwrap();

    // one part alone, so that no neighbour waits: the message of a plan whose values stay in the format, and a file
    // whose first step leaves it (the same part with a larger r)
    let s = split("range", &grid("heat", "alpha = 0.5"), 60, 7.0, &["q3.20"]);
    bits_of_one_device("one part", &s, &run(&s, 1, |b| b.message.clone()), 1);
    let (file, mut bytes) = (s.dir.join(&s.boards[0].file), std::fs::read(s.dir.join(&s.boards[0].file)).unwrap());
    let section = dyne_split::part_module::section_of(&bytes).unwrap().to_vec();
    let text = String::from_utf8(section.clone()).unwrap();
    // CFG_R = 3 given exactly: its high half stands before it
    let low = text.find("[4099,").expect("r is given exactly");
    let high = text[..low].rfind("[1999,").unwrap() + 6;
    let end = high + text[high..].find(']').unwrap();
    let bits: u64 = text[high..end].parse::<u64>().unwrap() + (6 << 20); // 2^6 times r
    let changed = format!("{}{bits}{}", &text[..high], &text[end..]);
    assert_eq!(changed.len(), text.len());
    let at = bytes.len() - section.len();
    bytes[at..].copy_from_slice(changed.as_bytes());
    std::fs::write(&file, &bytes).unwrap();
    let crc = |t: &str| dyne_split_crc(t.as_bytes());
    let printed = run(&s, 1, |b| b.message.replace(&format!("\"crc32\":{}", crc(&text)), &format!("\"crc32\":{}", crc(&changed))));
    assert!(printed[0].contains("dyne_step returned 2 at call 0") && printed[0].contains("\"state\":\"error\""), "{}", printed[0]);
    std::fs::remove_dir_all(s.dir.parent().unwrap()).unwrap();
}

#[test]
fn six_neighbours_and_a_solver_that_takes_four() {
    use dyne_split::{builtin_run, part_module as pm};
    let dir = scratch("links");
    let n = 6usize;
    let problem = dyne_split::problem_file::parse("[problem]\nkind = \"heat\"\ngrid = [6, 6, 6]\nspacing = 0.1\ndt = 0.001\nsteps = 9\n[coefficients]\nalpha = 0.5\n").unwrap();
    let boxes = |b: [usize; 3]| dyne_split::Split { device: (0..n * n * n).map(|i| i % n * b[0] / n + b[0] * (i / n % n * b[1] / n + b[1] * (i / (n * n) * b[2] / n))).collect() };
    let want = builtin_run::run_builtin_single("heat", &problem.instance, &problem.initial_state().unwrap(), 9).unwrap().pop().unwrap();
    // the solver as one built before it could say how many links it takes
    let solver = pm::solver_for(8).unwrap();
    let mut old = solver.to_vec();
    let at = old.windows(14).position(|w| w == b"dyne_max_links").unwrap();
    old[at..at + 14].copy_from_slice(b"dyne_not_known");
    for (name, solver, split, links) in [("new", solver, boxes([3, 3, 3]), 6), ("old", &old[..], boxes([3, 3, 1]), 4)] {
        let parts = pm::flux_part_modules(solver, &problem, &split).unwrap();
        let ports = ports(parts.len());
        let boards: Vec<PartBoard> = parts
            .iter()
            .map(|m| {
                let config = pm::read_part_module(&m.bytes).unwrap();
                let peers: Vec<String> = config.links.iter().map(|l| format!("{{\"part\":{},\"peer\":\"127.0.0.1:{}\"}}", l.1, ports[l.1])).collect();
                let crc = dyne_split_crc(pm::section_of(&m.bytes).unwrap());
                std::fs::write(dir.join(format!("{}.wasm", m.part)), &m.bytes).unwrap();
                PartBoard {
                    part: m.part,
                    device: String::new(),
                    on_board: true,
                    file: format!("{}.wasm", m.part),
                    message: format!("{{\"gen\":1,\"cluster\":{{\"steps\":9}},\"node\":{{\"idx\":{}}},\"part\":{{\"crc32\":{crc},\"peers\":[{}]}},\"mode\":{{\"field_every\":0}}}}", m.part, peers.join(",")),
                    expected_crc32: dyne_split::board::crc32(&config.own.iter().map(|&u| want[u]).collect::<Vec<_>>()),
                }
            })
            .collect();
        assert_eq!(parts.iter().map(|m| pm::read_part_module(&m.bytes).unwrap().links.len()).max(), Some(links), "{name}");
        let s = Split { dir: dir.clone(), ports, boards };
        bits_of_one_device(name, &s, &run(&s, 1, |b| b.message.clone()), 1);
        if name == "new" {
            // the same file with the older solver is refused, not computed
            let (file, message) = (dir.join("13.wasm"), dir.join("message-13.json"));
            let section = pm::section_of(&parts[13].bytes).unwrap().len();
            let solver_end = parts[13].bytes.len() - section;
            let mut bytes = old.clone();
            bytes.extend_from_slice(&parts[13].bytes[solver.len()..solver_end]);
            bytes.extend_from_slice(&parts[13].bytes[solver_end..]);
            std::fs::write(&file, bytes).unwrap();
            let said = String::from_utf8(board(&file, &message, 9, 1).wait_with_output().unwrap().stdout).unwrap();
            assert!(said.contains("the part has 6 links and its solver takes 4"), "{said}");
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Configurations in the message itself, not in a part's file, as `dyne-split-plan` writes them (issue #687): a split
/// that is not strips has more values than the 32 the firmware used to take.
#[test]
fn a_configuration_may_have_as_many_values_as_its_message_holds() {
    use dyne_split::board::{board_configs, Floats, HeatGrid, MAX_OWN};
    let dir = scratch("values");
    let solver = dir.join("solver.wasm");
    std::fs::write(&solver, dyne_split::part_module::solver_for(MAX_OWN).unwrap()).unwrap();
    let heat = HeatGrid { nx: 41, ny: 41, r: 0.2, hot: [10, 20, 5, 30], t_hot: 1.0, t_cold: 0.0 };
    let place = |v: usize| (v % 41, v / 41);
    let splits: [(&str, usize, &dyn Fn(usize) -> usize); 3] = [
        ("strips", 0, &|v| place(v).1 * 4 / 41),
        ("rectangles", 32, &|v| place(v).0 / 21 + 2 * (place(v).1 / 21)),
        ("diagonal bands", 100, &|v| (place(v).0 + place(v).1) * 4 / 81),
    ];
    for (name, more_than, device) in splits {
        let ports = ports(4);
        let peers: Vec<String> = ports.iter().map(|p| format!("127.0.0.1:{p}")).collect();
        let split = dyne_split::Split { device: (0..41 * 41).map(device).collect() };
        let configs = board_configs(&heat, &split, 20, &peers, 1, Floats::Exact).unwrap();
        assert!(configs.iter().map(|c| c.cfg.len()).max().unwrap() > more_than, "{name}");
        let started: Vec<_> = configs
            .iter()
            .map(|c| {
                let message = dir.join(format!("message-{}.json", c.idx));
                assert!(c.json.contains("\"mode\":{"), "{}", c.json);
                std::fs::write(&message, c.json.replace("\"mode\":{", "\"mode\":{\"test_drop\":0.3,")).unwrap();
                board(&solver, &message, ports[c.idx], 2)
            })
            .collect();
        for (c, p) in configs.iter().zip(started) {
            let text = String::from_utf8(p.wait_with_output().unwrap().stdout).unwrap();
            let want = format!("\"crc32\":\"0x{:08X}\"", c.expected_crc32);
            assert_eq!(text.lines().filter(|l| l.contains("\"state\":\"done\"") && l.contains(&want)).count(), 2, "{name}, board {}: {want} in\n{text}", c.idx);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// CRC-32 (IEEE 802.3), as the firmware's.
fn dyne_split_crc(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |c, &b| (0..8).fold(c ^ u32::from(b), |c, _| if c & 1 == 1 { c >> 1 ^ 0xEDB8_8320 } else { c >> 1 }))
}
