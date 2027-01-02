//! New input at every use of a converted model on boards (issue #608): the firmware's own C code, one process per board,
//! the global model on this computer, and values that come over UDP while they run. Nobody knows before which values a use
//! takes, so the boards' records are computed again on one device, which must give their outputs bit for bit.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg(unix)]

use std::collections::{BTreeMap, BTreeSet};
use std::net::UdpSocket;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use dyne_split::commands::RunSettings;
use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::part_boards::{join, live_boards, replay_records, PartBoard, SharedRun};
use dyne_split::peer::Waits;
use dyne_split::sn::feed::{datagram, Feed, Record};
use dyne_split::sn::{self, Data, Distribution, Elements, LinearModel, Original, Places, Settings};

/// A model of 3 inputs and 2 outputs per place for `boards` boards, its directory, the run and a port per part.
fn prepare(name: &str, boards: usize, feed: Feed) -> (PathBuf, SharedRun, Vec<u16>) {
    let dir = std::env::temp_dir().join(format!("dyne-live-input-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (inputs, outputs) = (24, 16);
    let a: Vec<f64> = (0..inputs * outputs).map(|k| ((k * 7 % 23) as f64 - 11.0) / 100.0).collect();
    let original = Original::Linear(LinearModel::from_matrix(Format::F32, outputs, inputs, &a, &vec![0.25; outputs]));
    let settings = Settings { elements: Some(Elements::from_text("input places 0 8 3\noutput places 0 8 2\n").unwrap()), allow_unverified: true, metric_threshold: None, max_steps: 5, hidden: 4, batch: 4, data: Data::generated(4, 16, Distribution::Uniform), ..Settings::default() };
    let ids: Vec<String> = (0..boards).map(|i| format!("m{i}")).collect();
    let devices: String = ids.iter().map(|id| format!("  - {{id: {id}, class: mcu, numeric: f32}}\n")).collect();
    let map = DeviceMapInput::from_yaml(&format!("networks:\n  - {{id: radio, kind: wireless, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))).unwrap();
    let converted = sn::convert(&original, &Places::grid([4, 2, 1], 1.0).unwrap(), &map, &settings).unwrap();
    sn::command::write_files(&dir.join("out"), &map, &converted, &[]).unwrap();
    // three ports next to each other per board: the exchange, the input, and one for an application's own messages
    let mut held = Vec::new();
    while held.len() < boards + 1 {
        let one = UdpSocket::bind("127.0.0.1:0").unwrap();
        let after = |k| one.local_addr().unwrap().port().checked_add(k).and_then(|p| UdpSocket::bind(("127.0.0.1", p)).ok());
        if let (Some(a), Some(b)) = (after(1), after(2)) {
            held.push((one, a, b));
        }
    }
    let ports: Vec<u16> = held.iter().map(|s| s.0.local_addr().unwrap().port()).collect();
    let addresses: BTreeMap<String, String> = ids.iter().map(String::as_str).chain(["global"]).zip(&ports).map(|(id, p)| (id.to_string(), format!("127.0.0.1:{p}"))).collect();
    let run = live_boards(&dir.join("out"), &addresses, &RunSettings::default(), 5, feed).unwrap_or_else(|e| panic!("{}", e.to_json()));
    drop(held);
    let of_parts = run.boards.iter().map(|b| ports[ids.iter().position(|id| *id == b.device).unwrap()]).collect();
    (dir, run, of_parts)
}

fn start(dir: &std::path::Path, file: &[u8], b: &PartBoard, message: &str, port: u16) -> Child {
    let (path, json) = (dir.join(format!("{}.wasm", b.part)), dir.join(format!("{}.json", b.part)));
    std::fs::write(&path, file).unwrap();
    std::fs::write(&json, message).unwrap();
    Command::new(env!("CARGO_BIN_EXE_board")).arg(path).arg(json).arg(port.to_string()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap()
}

#[test]
fn boards_take_what_comes_while_they_run_and_their_records_have_the_bits_of_one_device() {
    let feed = Feed { uses: 30, period_ms: 20 };
    let (dir, run, ports) = prepare("run", 3, feed);
    let began = Instant::now();
    // a tenth of the exchange is lost; the input has a socket of its own
    let boards: Vec<Child> = run.boards.iter().map(|b| start(&dir, &run.models.modules[b.part].bytes, b, &b.message.replace("\"mode\":{", "\"mode\":{\"test_drop\":0.1,"), ports[b.part])).collect();
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // (never for the last place of part 0; whether a board is up yet is not known, so everything is sent again and again)
            let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
            let mut count = 0;
            while !done.load(Ordering::Relaxed) {
                for p in 0..3 {
                    let to = run.input_address(p).unwrap();
                    let (places, per_place) = run.models.input_size(p).unwrap();
                    assert_eq!(per_place, 3);
                    for first in 0..places - usize::from(p == 0) {
                        let v = [count as f64 / 64.0, first as f64, p as f64 + 0.5];
                        socket.send_to(&datagram(9, count, first as u32, 3, 0, &v).unwrap(), to).unwrap();
                    }
                    // what does not fit the model changes nothing: a place too many, two values, a broken datagram
                    socket.send_to(&datagram(9, 0, places as u32, 3, 0, &[-7.0; 3]).unwrap(), to).unwrap();
                    socket.send_to(&datagram(9, 0, 0, 2, 0, &[-7.0; 2]).unwrap(), to).unwrap();
                    let mut broken = datagram(9, 0, 0, 3, 0, &[-7.0; 3]).unwrap();
                    broken[40] ^= 1;
                    socket.send_to(&broken, to).unwrap();
                }
                count += 1;
                std::thread::sleep(Duration::from_millis(15));
            }
        });
        let joined = join(&run, None, &Waits { give_up: Duration::from_secs(30), drain: Duration::from_millis(1500), ..Waits::default() });
        done.store(true, Ordering::Relaxed);
        joined.unwrap_or_else(|e| panic!("{}", e.to_json()));
    });
    assert!(began.elapsed() >= Duration::from_millis(29 * 20), "a use no sooner than its period allows");
    let texts: Vec<String> = boards.into_iter().map(|c| String::from_utf8(c.wait_with_output().unwrap().stdout).unwrap()).collect();
    for (p, t) in texts.iter().enumerate() {
        // every board knows where all of them are
        assert!(ports.iter().enumerate().all(|(q, at)| t.contains(&format!("board of part {q}: 127.0.0.1:{at}\n"))), "part {p}:\n{t}");
        assert!(t.contains("\"state\":\"done\"") && t.contains("\"refused\":") && !t.contains("\"refused\":0,"), "part {p}:\n{t}");
    }
    let lines: String = texts.iter().flat_map(|t| t.lines()).filter(|l| l.starts_with("node/") && l.contains("/use ")).map(|l| format!("dyne/{l}\n")).collect();
    let r = replay_records(&dir.join("out"), &RunSettings::default(), &lines).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!((r.uses, r.incomplete), (30, 0));
    // one place of part 0 never got a value
    assert!(r.from_file == 30 && r.oldest_ms.is_some());
    let records: Vec<Record> = lines.lines().map(|l| Record::from_line(l).unwrap()).collect();
    for p in 0..3 {
        let own: Vec<&Record> = records.iter().filter(|r| r.part == p).collect();
        assert_eq!(own[29].from_file, u64::from(p == 0), "{:?}", own[29]);
        assert!(own.iter().all(|r| !r.input.contains(&-7.0)));
        let inputs: BTreeSet<Vec<u64>> = own.iter().map(|r| r.input.iter().map(|v| v.to_bits()).collect()).collect();
        assert!(inputs.len() > 5, "part {p} took {} different inputs", inputs.len());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_solver_that_takes_no_new_input_is_refused_before_the_run() {
    let (dir, run, ports) = prepare("old", 2, Feed { uses: 2, period_ms: 0 });
    let b = &run.boards[0];
    let mut old = run.models.modules[0].bytes.clone();
    let at = old.windows(14).position(|w| w == b"dyne_input_len").unwrap();
    old[at] = b'x';
    let refused = start(&dir, &old, b, &b.message, ports[0]).wait_with_output().unwrap();
    assert!(String::from_utf8(refused.stdout).unwrap().contains("live input needs a part whose solver takes it"));
    std::fs::remove_dir_all(dir).unwrap();
}

/// An application's own task beside the run (issue #697): `node-esp32/app_example` takes the sensor's frames, gives the model its
/// input and sends the other boards messages of its own. Runs when the build has it: `DYNE_APP_DIR=../app_example cargo test`.
#[cfg(dyne_app)]
#[test]
fn an_applications_task_gives_the_input_and_the_records_have_the_bits_of_one_device() {
    let feed = Feed { uses: 60, period_ms: 25 };
    let (dir, run, ports) = prepare("app", 3, feed);
    // 20 frames, one every 50 ms; frame k measures k * 100 mm in every zone but the first, which is not measured
    let frames: String = (0..20).map(|k| format!("F,{},{k},64,31,{}{}0\n", 1000 + 50 * k, "9000,".to_string() + &format!("{},", k * 100).repeat(63), "255,".to_string() + &"5,".repeat(63))).collect();
    // (a line cut off, as at the end of a recording, and one that is no frame)
    std::fs::write(dir.join("frames.csv"), format!("#BOOT\n{frames}F,9999,20,64,31,5,5,5\n")).unwrap();
    let boards: Vec<Child> = run
        .boards
        .iter()
        .map(|b| {
            let (path, json) = (dir.join(format!("{}.wasm", b.part)), dir.join(format!("{}.json", b.part)));
            std::fs::write(&path, &run.models.modules[b.part].bytes).unwrap();
            std::fs::write(&json, &b.message).unwrap();
            let gain = format!("{{\"cmd\":\"example\",\"gain\":{}}}", b.part + 1);
            Command::new(env!("CARGO_BIN_EXE_board")).args([&path, &json]).arg(ports[b.part].to_string()).env("DYNE_HOST_FRAMES", dir.join("frames.csv")).env("DYNE_HOST_CTL", gain).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap()
        })
        .collect();
    join(&run, None, &Waits { give_up: Duration::from_secs(30), drain: Duration::from_millis(1500), ..Waits::default() }).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let texts: Vec<String> = boards.into_iter().map(|c| String::from_utf8(c.wait_with_output().unwrap().stdout).unwrap()).collect();
    let lines: String = texts.iter().flat_map(|t| t.lines()).filter(|l| l.starts_with("node/") && l.contains("/use ")).map(|l| format!("dyne/{l}\n")).collect();
    let r = replay_records(&dir.join("out"), &RunSettings::default(), &lines).unwrap_or_else(|e| panic!("{}", e.to_json()));
    assert_eq!((r.uses, r.incomplete), (60, 0));
    let records: Vec<Record> = lines.lines().map(|l| Record::from_line(l).unwrap()).collect();
    for (p, t) in texts.iter().enumerate() {
        // what the application computes from a frame: gain * (metres + place)
        let allowed: Vec<f64> = (0..20).map(|k| f64::from((p + 1) as f32 * (f64::from(k * 100) / 1000.0) as f32)).collect();
        let mut seen = BTreeSet::new();
        for r in records.iter().filter(|r| r.part == p && r.from_file == 0) {
            seen.insert(allowed.iter().position(|a| *a == r.input[0]).unwrap_or_else(|| panic!("part {p}: {}", r.input[0])));
            let step = (r.input[3] - r.input[0]) / (p + 1) as f64;
            assert!((step - 1.0).abs() < 1e-5, "the second place: {step}");
        }
        assert!(seen.len() > 10, "part {p} used {} different frames", seen.len());
        let report = t.lines().rfind(|l| l.contains("/example ")).unwrap_or_else(|| panic!("no report:\n{t}"));
        assert!(report.contains(&format!("\"gain\":{}.000", p + 1)) && !report.contains("\"heard\":0,") && !report.contains("\"given\":0,"), "{report}");
        assert!(!t.contains("did not take its command"));
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// The solver for what moves takes the cells of an application at every step, by the clock (issue #697).
#[cfg(dyne_app)]
#[test]
fn an_applications_task_gives_the_motion_solver_its_cells() {
    use dyne_split::motion::{trial, Clock, Trial};
    let dir = std::env::temp_dir().join(format!("dyne-live-motion-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("frames.csv"), format!("F,0,0,64,31,{}{}0\n", "500,".repeat(64), "5,".repeat(64))).unwrap();
    let port = loop {
        let one = UdpSocket::bind("127.0.0.1:0").unwrap();
        let p = one.local_addr().unwrap().port();
        if p < 65533 && (1..3).all(|k| UdpSocket::bind(("127.0.0.1", p + k)).is_ok()) {
            break p;
        }
    };
    let names = ["m0".to_string()];
    let addresses = BTreeMap::from([("m0".to_string(), format!("127.0.0.1:{port}"))]);
    let t0_us = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_micros() as u64 + 1_000_000;
    let made = trial(&names, &addresses, Trial { steps: 20, limit: Some(700), clock: Some(Clock { period_ms: 50, wait_ms: 5, t0_us }), live: true }, 1).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let (path, json) = (dir.join("0.wasm"), dir.join("0.json"));
    std::fs::write(&path, &made.modules[0].bytes).unwrap();
    std::fs::write(&json, &made.boards[0].message).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_board")).args([&path, &json]).arg(port.to_string()).env("DYNE_HOST_FRAMES", dir.join("frames.csv")).stderr(Stdio::null()).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("\"state\":\"done\"") && !text.contains("\"state\":\"error\""), "{text}");
    // the example gives place k the value k + 0.5, and a cell holds whole numbers: nothing moves, so the prediction is what was given
    assert!(text.contains("\"min\":0,\"max\":24}") && text.contains("\"from_file\":0,"), "{text}");
    std::fs::remove_dir_all(dir).unwrap();
}
