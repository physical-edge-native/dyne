//! Steps by the clock (issue #656): six boards run the firmware's own C code, one process per board, with the areas of the
//! demonstration. Between them a part of the messages is lost and the others come up to one and a half steps late; one corner
//! board is switched off and comes back. Nobody knows before which messages a step uses, so the boards' records are
//! computed again here, which must give their checksums.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use dyne_split::motion::{replay, trial, Clock, Made, Record, Trial};

const PERIOD_MS: u32 = 100;

fn now_us() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_micros() as u64
}

fn directory(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-clock-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct Board {
    process: Child,
    out: std::thread::JoinHandle<Vec<String>>,
}

fn start(dir: &Path, made: &Made, p: usize, message: &str, port: u16) -> Board {
    let (path, json) = (dir.join(format!("{p}.wasm")), dir.join(format!("{p}.json")));
    std::fs::write(&path, &made.modules[p].bytes).unwrap();
    std::fs::write(&json, message).unwrap();
    let mut process = Command::new(env!("CARGO_BIN_EXE_board")).arg(path).arg(json).arg(port.to_string()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let out: ChildStdout = process.stdout.take().unwrap();
    Board { process, out: std::thread::spawn(move || BufReader::new(out).lines().map_while(Result::ok).collect()) }
}

/// The records a board printed, and its last status.
fn read(board: Board) -> (Vec<Record>, String) {
    let Board { mut process, out } = board;
    let lines = out.join().unwrap();
    process.wait().unwrap();
    let records = lines.iter().filter_map(|l| l.split_once("/step ")).map(|(_, j)| Record::from_json(j).unwrap()).collect();
    (records, lines.iter().rfind(|l| l.starts_with("status ")).cloned().unwrap_or_default())
}

fn number(status: &str, key: &str) -> u64 {
    let at = status.find(&format!("\"{key}\":")).unwrap_or_else(|| panic!("{key} in {status}")) + key.len() + 3;
    status[at..].chars().take_while(char::is_ascii_digit).collect::<String>().parse().unwrap()
}

/// Says at the end of its life that it is over, also when a check fails.
struct Over<'a>(&'a AtomicBool);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Passes datagrams on: a fraction `lost` never, the others after up to `late`. `ways`: a socket of its own and the receiver, for every
/// direction of every link.
fn pass_on(ways: &[(UdpSocket, u16)], lost: u32, late: Duration, done: &AtomicBool) -> (u64, u64) {
    let (mut held, mut random, mut passed, mut gone): (Vec<(Instant, usize, Vec<u8>)>, u32, u64, u64) = (Vec::new(), 1, 0, 0);
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random % 100
    };
    let mut buffer = [0u8; 2048];
    while !done.load(Ordering::Relaxed) {
        for (w, (socket, _)) in ways.iter().enumerate() {
            while let Ok(n) = socket.recv(&mut buffer) {
                if next() < lost {
                    gone += 1;
                } else {
                    held.push((Instant::now() + late * next() / 100, w, buffer[..n].to_vec()));
                }
            }
        }
        let now = Instant::now();
        held.retain(|(at, w, d)| {
            if *at <= now {
                // (a receiver that is switched off)
                let _ = ways[*w].0.send_to(d, ("127.0.0.1", ways[*w].1));
                passed += 1;
            }
            *at > now
        });
        std::thread::sleep(Duration::from_micros(500));
    }
    (passed, gone)
}

/// `n` boards with a port each, and the messages they start with: every board sends to a socket that passes its datagrams on.
fn prepare(n: usize, steps: u64, limit: u32) -> (Made, Vec<String>, Vec<u16>, Vec<(UdpSocket, u16)>, u64) {
    let free = || UdpSocket::bind("127.0.0.1:0").unwrap();
    let held: Vec<UdpSocket> = (0..n).map(|_| free()).collect();
    let ports: Vec<u16> = held.iter().map(|s| s.local_addr().unwrap().port()).collect();
    let names: Vec<String> = (0..n).map(|i| format!("m{i}")).collect();
    let addresses: BTreeMap<String, String> = names.iter().zip(&ports).map(|(d, p)| (d.clone(), format!("127.0.0.1:{p}"))).collect();
    // (the first step a while from now: the processes have to start)
    let clock = Clock { period_ms: PERIOD_MS, wait_ms: 10, t0_us: now_us() + 2_500_000 };
    let made = trial(&names, &addresses, Trial { steps, limit: Some(limit), clock: Some(clock), live: false }, 1).unwrap_or_else(|e| panic!("{}", e.to_json()));
    let mut ways = Vec::new();
    let messages = made.boards.iter().map(|b| {
        ports.iter().fold(b.message.clone(), |m, &to| {
            let (from, way) = (format!("127.0.0.1:{to}\""), free());
            way.set_nonblocking(true).unwrap();
            let m2 = m.replace(&from, &format!("127.0.0.1:{}\"", way.local_addr().unwrap().port()));
            if m2 != m {
                ways.push((way, to));
            }
            m2
        })
    });
    let messages = messages.collect();
    (made, messages, ports, ways, clock.t0_us)
}

#[test]
fn six_boards_step_by_the_clock_with_messages_lost_and_late_and_a_corner_switched_off() {
    const STEPS: u64 = 60;
    let dir = directory("six");
    let (made, messages, ports, ways, t0) = prepare(6, STEPS, 700);
    assert_eq!(ways.len(), 22, "eleven links, both ways");
    let begin = Instant::now();
    let mut boards: Vec<Option<Board>> = (0..6).map(|p| Some(start(&dir, &made, p, &messages[p], ports[p]))).collect();
    let done = AtomicBool::new(false);
    let mut early = Vec::new();
    std::thread::scope(|scope| {
        let passing = scope.spawn(|| pass_on(&ways, 20, Duration::from_millis(150), &done));
        let over = Over(&done);
        // off right after step 20 has begun, so that it has sent its cells and not yet said what it took; on again about step 40
        let wait_until = |us: u64| std::thread::sleep(Duration::from_micros((t0 + us).saturating_sub(now_us())));
        wait_until(20 * 100_000 + 5_000);
        let mut off = boards[5].take().unwrap();
        off.process.kill().unwrap();
        early = read(off).0;
        wait_until(39 * 100_000 + 50_000);
        boards[5] = Some(start(&dir, &made, 5, &messages[5], ports[5]));
        let ended: Vec<(Vec<Record>, String)> = boards.iter_mut().map(|b| read(b.take().unwrap())).collect();
        drop(over);
        let (passed, gone) = passing.join().unwrap();
        let took = ended[0].0.iter().map(|r| r.step).max().unwrap();
        assert!(begin.elapsed() < Duration::from_secs(12) && took + 1 >= STEPS as u32, "the run keeps to the clock: {:?}", begin.elapsed());

        let mut records: Vec<Vec<Record>> = ended.iter().map(|e| e.0.clone()).collect();
        let back = records[5][0].step;
        assert!(early.len() > 5 && early.last().unwrap().step + 5 < back, "off from step {} to {back}", early.last().unwrap().step);
        records[5].splice(0..0, early.clone());
        for (p, (r, status)) in ended.iter().enumerate() {
            let (steps, skipped) = (number(status, "steps"), number(status, "skipped"));
            println!("board {p}: {steps} steps, {skipped} left out, {} us at most for one; {status}", number(status, "busy_us_max"));
            assert!(status.contains("\"state\":\"done\"") && steps == r.len() as u64, "{status}");
            assert!(steps + skipped + if p == 5 { u64::from(back) } else { 0 } == STEPS, "{status}");
            // (a busy computer may be late now and then)
            assert!(p == 5 || steps > STEPS * 3 / 4, "{status}");
        }
        // some messages came one step or more after they were sent, some never
        let late = records[0].iter().flat_map(|r| r.took.iter().flatten().map(move |m| r.step.saturating_sub(m.1))).filter(|&a| a > 0).count();
        println!("{passed} messages passed on, {gone} lost; board 0 took {late} from an earlier step");
        assert!(gone > 100 && late > 20);
        let r = replay(&made.modules, &records).unwrap();
        println!("computed again: {r:?}");
        assert_eq!(r.different, 0, "{r:?}");
        // (also those after the step in which the corner board was switched off)
        assert!(r.unknown == 0 && r.equal > 300, "{r:?}");
        // records that leave out what a board took are found (those of one step need not change a shift)
        records[1].iter_mut().flat_map(|r| &mut r.took).for_each(Vec::clear);
        let without = replay(&made.modules, &records).unwrap();
        println!("without the messages board 1 took: {without:?}");
        assert!(without.different > 0);
    });
    std::fs::remove_dir_all(dir).unwrap();
}
