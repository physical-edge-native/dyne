//! The devices of a run on several computers: connections, who may connect, and what goes through them (issue #625;
//! `docs/design/2027-01-01-several-computers.md`).
//!
//! # Who talks to whom
//!
//! One process has the plan and starts the run (number 0); the others are nodes ([`serve`]) and have a number each. Every
//! two processes have one connection, made by the one with the lower number. So process 0 never listens. A process computes
//! some of the plan's devices ([`Computers::away`] gives the runner its channels to the others).
//!
//! # A connection
//!
//! ```text
//! opening   -> "DYNE RUN 1\n", 32 random bytes        <- 32 random bytes
//!           -> proof, length, hello                   <- 1, proof, length, hello   or   0, length, why it is refused
//! then      frames: kind (1 byte), length (4 bytes), content
//! ```
//!
//! A hello says the version, the run, who it is and how many frames have arrived; a proof is the HMAC-SHA-256 of everything said
//! so far under the key, so neither side shows the key. The kinds of frames:
//!
//! - `D`: an envelope of `dyne-wire` with values for a device, as the boards exchange them;
//! - `C`: a line of text, and bytes: the files of the plan, the job, results;
//! - `E`: the run has failed, and why;
//! - `A`: how many `D`, `C` and `E` frames have arrived (8 bytes);
//! - `B`: a sign of life.
//!
//! `D`, `C` and `E` are kept by the sender until they are confirmed. After a break the connection is made again and goes on
//! with the first frame that has not arrived: none is lost or comes twice.
//!
//! **Envelopes.** A message of the runner is as many envelopes as it needs, [`PIECE`] values each. An envelope's `sender` is the
//! device the values come from, its border number the device they go to and the number of the piece, its step the number of
//! the message between the two devices. The format is that of `dyne-wire`, unchanged.
//!
//! **Not encrypted**: see the design record.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::boxed::Box;
use std::collections::{BTreeMap, VecDeque};
use std::format;
use std::io::{BufReader, BufWriter, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::string::{String, ToString};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::time::{Duration, Instant};
use std::vec;
use std::vec::Vec;

use dyne_wire::envelope::{decode_envelope, encode_envelope, EnvHeader, ENV_MAX_DATAGRAM, ENV_MAX_PAYLOAD};

use crate::engine::Engines;
use crate::error::{SplitError, SplitResult};
use crate::peer::{framed, unframed};
use crate::sha256::{sha256, Sha256};

/// Values in one envelope: what is left of it beside the frame, the header and the count of the message.
pub const PIECE: usize = (ENV_MAX_PAYLOAD - 4 - dyne_wire::HDR_LEN - 8) / 8;
/// The bits of a border number that count the pieces of a message; those above are the device it goes to.
const PIECE_BITS: u32 = 20;

/// Between two signs of life.
const BEAT: Duration = Duration::from_secs(1);
/// So many missed ones, and the connection is given up.
const MISSED: u32 = 3;
/// Without a connection for so long, and the computer is lost.
pub const LOST: Duration = Duration::from_secs(10);
/// The longest a frame may be (files go in pieces of [`CHUNK`]).
const MOST: usize = 1 << 24;
const CHUNK: usize = 1 << 15;
const OPENING: &[u8; 11] = b"DYNE RUN 1\n";

type Key = [u8; 32];

/// The longest hello: what is taken from a caller before the proof that it knows the key.
const HELLO: usize = 256;
/// A wrong proof holds its caller's place for so long, and there are [`CALLERS`] places.
const WRONG: Duration = Duration::from_secs(1);
const CALLERS: u64 = 8;

/// A connection, how many frames the other side had when it was made, and how many it was told that there are here.
type Socket = (TcpStream, u64, u64);

/// The devices that are computed elsewhere, as a runner sees them.
pub struct Away<'a> {
    /// The numbers of the devices that this process computes.
    pub here: Vec<usize>,
    /// Sends values from one of them to a device elsewhere. It does not wait.
    pub send: &'a (dyn Fn(usize, usize, &[f64]) -> SplitResult<()> + Sync),
    /// By the two devices, from and to: what comes, in pieces.
    pub receive: &'a mut BTreeMap<(usize, usize), Receiver<Vec<f64>>>,
}

/// The next `n` values of a channel, which come in pieces. `None` if the sender is gone.
pub(crate) fn gather(from: &Receiver<Vec<f64>>, n: usize) -> Option<Vec<f64>> {
    let mut all = Vec::with_capacity(n);
    while all.len() < n {
        all.extend(from.recv().ok()?);
    }
    Some(all)
}

// ---- keys ----

fn hmac(key: &[u8], parts: &[&[u8]]) -> Key {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        block[..32].copy_from_slice(&sha256(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let pad = |with: u8| block.iter().map(|b| b ^ with).collect::<Vec<u8>>();
    let mut inner = pad(0x36);
    parts.iter().for_each(|p| inner.extend_from_slice(p));
    let mut outer = pad(0x5c);
    outer.extend_from_slice(&sha256(&inner));
    sha256(&outer)
}

/// Whether two proofs are equal, in a time that does not say where they differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

fn random() -> SplitResult<Key> {
    let mut out = [0u8; 32];
    getrandom::fill(&mut out).map_err(|e| SplitError::bad_input("random numbers", format!("the system gives none: {e}")))?;
    Ok(out)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Option<Vec<u8>> {
    (s.len() % 2 == 0 && s.is_ascii()).then(|| (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).ok()).collect())?
}

// ---- the list of computers ----

/// Where a device of the plan is computed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    Here,
    At { address: SocketAddr, key: Vec<u8> },
}

/// Reads the list of computers: a line per device, its name in the device map and `here` or `ip:port key`; `#` starts a
/// comment. Several devices can be on one computer.
pub fn read_computers(text: &str) -> SplitResult<BTreeMap<String, Place>> {
    let mut out = BTreeMap::new();
    for (n, line) in text.lines().enumerate() {
        let bad = |why: &str| SplitError::bad_input(format!("computers, line {}", n + 1), why);
        let words: Vec<&str> = line.split('#').next().unwrap_or("").split_whitespace().collect();
        let (device, place) = match words[..] {
            [] => continue,
            [device, "here"] => (device, Place::Here),
            [device, address, key] => {
                let address = address.parse().map_err(|_| bad("the address is not ip:port"))?;
                let key = unhex(key).filter(|k| k.len() >= 16).ok_or_else(|| bad("the key is not the one that `dyne node` prints"))?;
                (device, Place::At { address, key })
            }
            _ => return Err(bad("expected a device and `here`, or a device, its address ip:port and its key")),
        };
        if out.insert(device.to_string(), place).is_some() {
            return Err(bad("this device is there already"));
        }
    }
    Ok(out)
}

/// Whether an address belongs to this computer or to a private network.
pub fn is_private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(a) => a.is_loopback() || a.is_private() || a.is_link_local(),
        IpAddr::V6(a) => match a.to_ipv4_mapped() {
            Some(a) => is_private(IpAddr::V4(a)),
            None => a.is_loopback() || a.segments()[0] & 0xfe00 == 0xfc00 || a.segments()[0] & 0xffc0 == 0xfe80,
        },
    }
}

// ---- one connection ----

/// Frames to be sent and what has arrived.
#[derive(Default)]
struct Queue {
    /// Frames that the other side has not confirmed; the first one is number `first`.
    frames: VecDeque<(u8, Vec<u8>)>,
    first: u64,
    /// Nothing more will be sent: the connection ends when all is confirmed.
    closing: bool,
    over: bool,
}

struct Line {
    /// The other process's number, and its name for errors.
    peer: usize,
    name: String,
    queue: Mutex<Queue>,
    wake: Condvar,
    received: AtomicU64,
}

/// What a hello says.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Hello {
    version: String,
    run: String,
    from: usize,
    to: usize,
    received: u64,
}

impl Hello {
    fn text(&self) -> String {
        format!("{} {} {} {} {}", self.version, self.run, self.from, self.to, self.received)
    }
    fn parse(text: &[u8]) -> Option<Hello> {
        let text = core::str::from_utf8(text).ok()?;
        let [version, run, from, to, received] = text.split(' ').collect::<Vec<_>>()[..] else { return None };
        Some(Hello { version: version.to_string(), run: run.to_string(), from: from.parse().ok()?, to: to.parse().ok()?, received: received.parse().ok()? })
    }
}

fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Why no connection was made: it can be tried again, or not.
enum Refused {
    Later(String),
    Never(SplitError),
}

impl From<std::io::Error> for Refused {
    fn from(e: std::io::Error) -> Refused {
        Refused::Later(e.to_string())
    }
}

fn read_short(s: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut n = [0u8; 2];
    s.read_exact(&mut n)?;
    let n = u16::from_le_bytes(n) as usize;
    if n > HELLO {
        return Err(std::io::Error::other("too long"));
    }
    let mut out = vec![0u8; n];
    s.read_exact(&mut out)?;
    Ok(out)
}

fn write_short(out: &mut Vec<u8>, x: &[u8]) {
    let x = &x[..x.len().min(HELLO)];
    out.extend_from_slice(&(x.len() as u16).to_le_bytes());
    out.extend_from_slice(x);
}

/// Opens a connection as the one that calls, `within` a time. Gives what the other side has received.
fn open(address: SocketAddr, key: &[u8], mine: &Hello, within: Duration) -> Result<Socket, Refused> {
    let until = Instant::now() + within;
    let left = || until.saturating_duration_since(Instant::now()).clamp(Duration::from_millis(50), Duration::from_secs(5));
    let mut s = TcpStream::connect_timeout(&address, left().min(Duration::from_secs(3)))?;
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(left()))?;
    s.set_write_timeout(Some(left()))?;
    let a = random().map_err(Refused::Never)?;
    let mut out = OPENING.to_vec();
    out.extend_from_slice(&a);
    s.write_all(&out)?;
    let mut b = [0u8; 32];
    s.read_exact(&mut b)?;
    let hello = mine.text();
    let mut out = hmac(key, &[b"calls", &a, &b, hello.as_bytes()]).to_vec();
    write_short(&mut out, hello.as_bytes());
    s.write_all(&out)?;
    let mut answer = [0u8; 1];
    s.set_read_timeout(Some(left()))?;
    s.read_exact(&mut answer)?;
    if answer[0] != 1 {
        let why = String::from_utf8_lossy(&read_short(&mut s)?).into_owned();
        // (a run it does not know yet: its own instructions are still on the way)
        return Err(if answer[0] == 2 { Refused::Later(why) } else { Refused::Never(SplitError::bad_input(address.to_string(), format!("it refuses: {why}"))) });
    }
    let mut proof = [0u8; 32];
    s.read_exact(&mut proof)?;
    let theirs = read_short(&mut s)?;
    if !same(&proof, &hmac(key, &[b"answers", &a, &b, &theirs])) {
        return Err(Refused::Never(SplitError::bad_input(address.to_string(), "what answers there does not know the key")));
    }
    let hello = Hello::parse(&theirs).ok_or_else(|| Refused::Later("an answer that is not a hello".to_string()))?;
    Ok((s, hello.received, mine.received))
}

impl Line {
    fn new(peer: usize, name: String) -> Arc<Line> {
        Arc::new(Line { peer, name, queue: Mutex::new(Queue::default()), wake: Condvar::new(), received: AtomicU64::new(0) })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn push(&self, kind: u8, content: Vec<u8>) {
        let mut q = self.lock();
        if !q.closing {
            q.frames.push_back((kind, content));
        }
        drop(q);
        self.wake.notify_all();
    }

    /// What is in the queue still goes out, and nothing after it.
    fn close(&self) {
        self.lock().closing = true;
        self.wake.notify_all();
    }

    fn ended(&self) -> bool {
        let q = self.lock();
        q.over || q.closing && q.frames.is_empty()
    }

    fn confirmed(&self, upto: u64) {
        let mut q = self.lock();
        while q.first < upto && q.frames.pop_front().is_some() {
            q.first += 1;
        }
        drop(q);
        self.wake.notify_all();
    }

    /// Carries frames over one connection until it breaks or all is done. `arrive` takes every frame; an error of it ends the
    /// connection too.
    fn carry(&self, (stream, they_have, told): &Socket, arrive: &(dyn Fn(u8, Vec<u8>) -> bool + Sync)) {
        let they_have = *they_have;
        self.confirmed(they_have);
        let broken = AtomicBool::new(false);
        let fail = || {
            broken.store(true, Ordering::SeqCst);
            let _ = stream.shutdown(Shutdown::Both);
            // (under the lock: whoever looked a moment ago is waiting by now, and is woken)
            drop(self.lock());
            self.wake.notify_all();
        };
        let _ = stream.set_read_timeout(Some(BEAT * MISSED));
        let _ = stream.set_write_timeout(Some(BEAT * MISSED));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut from = BufReader::with_capacity(1 << 16, stream);
                // (what still came over the connection before, after the other side was told, comes again)
                let mut again = self.received.load(Ordering::SeqCst) - told;
                while let Some((kind, content)) = read_frame(&mut from) {
                    match kind {
                        b'A' => match content.try_into() {
                            Ok(n) => self.confirmed(u64::from_le_bytes(n)),
                            Err(_) => break,
                        },
                        b'B' => {}
                        _ if again > 0 => again -= 1,
                        _ => {
                            // (counted once it is taken: one that is not comes again)
                            if !arrive(kind, content) {
                                break;
                            }
                            self.received.fetch_add(1, Ordering::SeqCst);
                            drop(self.lock());
                            self.wake.notify_all();
                        }
                    }
                }
                fail();
            });
            let mut to = BufWriter::with_capacity(1 << 16, stream);
            let (mut next, mut said, mut last) = (they_have, 0u64, Instant::now());
            let done = loop {
                if broken.load(Ordering::SeqCst) {
                    break false;
                }
                let have = self.received.load(Ordering::SeqCst);
                let frame = {
                    let q = self.lock();
                    if q.over || q.closing && q.frames.is_empty() && said == have {
                        break true;
                    }
                    let at = next.saturating_sub(q.first) as usize;
                    match q.frames.get(at) {
                        Some(f) => Some(f.clone()),
                        None if said != have || last.elapsed() >= BEAT => None,
                        None => {
                            // (what is written goes out before waiting)
                            drop(q);
                            if to.flush().is_err() {
                                break false;
                            }
                            let q = self.lock();
                            if q.frames.len() <= at && self.received.load(Ordering::SeqCst) == said && !q.closing && !broken.load(Ordering::SeqCst) {
                                let _ = self.wake.wait_timeout(q, BEAT / 4);
                            } else if q.closing {
                                let _ = self.wake.wait_timeout(q, Duration::from_millis(5));
                            }
                            continue;
                        }
                    }
                };
                let sent = match &frame {
                    Some((kind, content)) => {
                        next += 1;
                        write_frame(&mut to, *kind, content)
                    }
                    None if said != have => {
                        said = have;
                        write_frame(&mut to, b'A', &have.to_le_bytes())
                    }
                    None => write_frame(&mut to, b'B', &[]),
                };
                // (arrivals are confirmed also while there is always something to send)
                let sent = sent.and_then(|()| if have >= said + 64 { said = have; write_frame(&mut to, b'A', &have.to_le_bytes()) } else { Ok(()) });
                if sent.is_err() {
                    break false;
                }
                last = Instant::now();
            };
            if done {
                let _ = to.flush();
            }
            drop(to);
            fail();
        });
    }
}

fn write_frame(to: &mut impl Write, kind: u8, content: &[u8]) -> std::io::Result<()> {
    to.write_all(&[kind])?;
    to.write_all(&(content.len() as u32).to_le_bytes())?;
    to.write_all(content)
}

fn read_frame(from: &mut impl Read) -> Option<(u8, Vec<u8>)> {
    let mut head = [0u8; 5];
    from.read_exact(&mut head).ok()?;
    let n = u32::from_le_bytes(head[1..].try_into().expect("four bytes")) as usize;
    if n > MOST {
        return None;
    }
    let mut content = vec![0u8; n];
    from.read_exact(&mut content).ok()?;
    Some((head[0], content))
}

// ---- all connections of a process in a run ----

/// A line of text and bytes from another process.
type Said = (String, Vec<u8>);

/// Where what arrives goes. Taken away when the run has failed, so that everyone who waits is told.
struct Sinks {
    values: BTreeMap<(usize, usize), (Sender<Vec<f64>>, (u64, u32))>,
    said: BTreeMap<usize, Sender<Said>>,
}

struct Shared {
    lines: RwLock<Vec<Arc<Line>>>,
    sinks: Mutex<Option<Sinks>>,
    /// Why the run failed.
    cause: Mutex<Option<SplitError>>,
    /// Messages sent between two devices, for their numbers.
    sent: Mutex<BTreeMap<(usize, usize), u64>>,
    /// The process of every device.
    process_of: RwLock<Vec<usize>>,
    /// This process's number, which a node learns with its instructions.
    me: AtomicUsize,
    /// How often a connection was made again.
    again: AtomicU64,
    values: AtomicU64,
}

/// A lock that another thread gave up in a panic is as good as before: the values are single words and lists.
fn hold<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    fn lines(&self) -> Vec<Arc<Line>> {
        self.lines.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn line(&self, process: usize) -> Option<Arc<Line>> {
        self.lines.read().unwrap_or_else(|e| e.into_inner()).iter().find(|l| l.peer == process).cloned()
    }

    fn process_of(&self, device: usize) -> Option<usize> {
        self.process_of.read().unwrap_or_else(|e| e.into_inner()).get(device).copied()
    }

    fn failed(&self) -> bool {
        hold(&self.cause).is_some()
    }

    /// The run has failed: everyone here and elsewhere is told.
    fn fail(&self, why: SplitError) {
        let mut cause = hold(&self.cause);
        if cause.is_some() {
            return;
        }
        let text = why.to_json();
        *cause = Some(why);
        drop(cause);
        hold(&self.sinks).take();
        for l in self.lines() {
            l.push(b'E', text.clone().into_bytes());
            l.close();
        }
    }

    /// Takes a frame of process `peer`; `false` if it is not one that can come now.
    fn arrive(&self, peer: usize, kind: u8, content: Vec<u8>) -> bool {
        if kind == b'E' {
            let text = String::from_utf8_lossy(&content).into_owned();
            let name = self.line(peer).map_or(String::new(), |l| l.name.clone());
            self.fail(told(&name, &text));
            return true;
        }
        let mut sinks = hold(&self.sinks);
        // (a run that is over takes everything and does nothing with it)
        let Some(sinks) = sinks.as_mut() else { return true };
        match kind {
            b'C' => {
                let at = content.iter().position(|&b| b == b'\n').unwrap_or(content.len());
                let text = String::from_utf8_lossy(&content[..at]).into_owned();
                let rest = content.get(at + 1..).unwrap_or(&[]).to_vec();
                sinks.said.get(&peer).is_some_and(|s| s.send((text, rest)).is_ok())
            }
            b'D' => {
                let Ok((h, payload)) = decode_envelope(&content) else { return false };
                let (from, to, piece) = (h.sender as usize, (h.iface >> PIECE_BITS) as usize, h.iface & ((1 << PIECE_BITS) - 1));
                if self.process_of(from) != Some(peer) {
                    return false;
                }
                let (Some((sink, next)), Ok(values)) = (sinks.values.get_mut(&(from, to)), unframed(h.iface, h.step, payload)) else { return false };
                // the next piece of the message, or the first one of the next
                if (h.step, piece) != *next && (h.step, piece) != (next.0 + 1, 0) {
                    return false;
                }
                *next = (h.step, piece + 1);
                let _ = sink.send(values);
                true
            }
            _ => false,
        }
    }

    fn send(&self, from: usize, to: usize, values: &[f64]) -> SplitResult<()> {
        let line = self.process_of(to).and_then(|p| self.line(p)).ok_or_else(|| SplitError::bad_input("computers", "no connection to this device"))?;
        let step = {
            let mut sent = hold(&self.sent);
            let n = sent.entry((from, to)).or_insert(0);
            *n += 1;
            *n - 1
        };
        if values.len().div_ceil(PIECE) >= 1 << PIECE_BITS {
            return Err(SplitError::mode_unsupported("several computers", format!("one message of {} values", values.len())));
        }
        self.values.fetch_add(values.len() as u64, Ordering::SeqCst);
        let mut buffer = vec![0u8; ENV_MAX_DATAGRAM];
        for (k, piece) in values.chunks(PIECE).enumerate() {
            let iface = (to as u32) << PIECE_BITS | k as u32;
            let hdr = EnvHeader { sender: from as u32, seq: (step as u32).wrapping_add(1), iface, step };
            let n = encode_envelope(&mut buffer, &hdr, &framed(iface, step, piece)?).map_err(|e| SplitError::bad_input("message", format!("{e:?}")))?;
            line.push(b'D', buffer[..n].to_vec());
        }
        Ok(())
    }
}

/// An error that another process sent, with its name.
fn told(name: &str, json: &str) -> SplitError {
    let message = crate::json::parse(json).ok().and_then(|v| v.get("message").and_then(|m| m.as_str()).map(String::from)).unwrap_or_else(|| json.to_string());
    if message.contains("the computer of ") {
        return SplitError::bad_input("computers", message);
    }
    SplitError::bad_input(name.to_string(), message)
}

/// How a connection is made, and made again.
enum Way {
    Call { address: SocketAddr, key: Vec<u8>, run: String },
    /// The listener hands over what was accepted for this run.
    Wait(Receiver<Socket>),
}

/// Keeps one connection alive until the run is over or the other computer is lost.
fn keep(shared: &Shared, line: &Line, way: &Way) {
    let mut without = Instant::now();
    let mut made = false;
    while !line.ended() {
        let got = match way {
            Way::Call { address, key, run } => open(*address, key, &Hello { version: version(), run: run.clone(), from: shared.me.load(Ordering::SeqCst), to: line.peer, received: line.received.load(Ordering::SeqCst) }, LOST.saturating_sub(without.elapsed())),
            Way::Wait(r) => r.recv_timeout(Duration::from_millis(100)).map_err(|_| Refused::Later("it did not connect".to_string())),
        };
        match got {
            Ok(socket) => {
                if made {
                    shared.again.fetch_add(1, Ordering::SeqCst);
                }
                made = true;
                line.carry(&socket, &|kind, content| shared.arrive(line.peer, kind, content));
                without = Instant::now();
            }
            Err(Refused::Never(e)) => {
                shared.fail(e);
                break;
            }
            Err(Refused::Later(e)) => {
                let failed = shared.failed();
                // (after a failure nobody waits long for the last word)
                if without.elapsed() > if failed { Duration::from_secs(1) } else { LOST } {
let (name, s) = (&line.name, LOST.as_secs());
                    shared.fail(SplitError::bad_input("computers", if made { format!("the computer of {name} is lost: no connection for {s} s ({e})") } else { format!("no connection to the computer of {name} within {s} s: {e}") }));
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    line.lock().over = true;
}

/// This process's part in a run on several computers.
pub struct Computers {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    receive: BTreeMap<(usize, usize), Receiver<Vec<f64>>>,
    said: BTreeMap<usize, Receiver<Said>>,
    here: Vec<usize>,
    send: Box<dyn Fn(usize, usize, &[f64]) -> SplitResult<()> + Send + Sync>,
}

impl Computers {
    fn new() -> Computers {
        let shared = Arc::new(Shared { lines: RwLock::default(), sinks: Mutex::new(Some(Sinks { values: BTreeMap::new(), said: BTreeMap::new() })), cause: Mutex::new(None), sent: Mutex::default(), process_of: RwLock::default(), me: AtomicUsize::new(usize::MAX), again: AtomicU64::new(0), values: AtomicU64::new(0) });
        let sender = shared.clone();
        Computers { shared, threads: Vec::new(), receive: BTreeMap::new(), said: BTreeMap::new(), here: Vec::new(), send: Box::new(move |from, to, x| sender.send(from, to, x)) }
    }

    /// This process is number `me`; the process of every device. Before anything is connected that sends values.
    fn divide(&mut self, me: usize, process_of: Vec<usize>) {
        self.shared.me.store(me, Ordering::SeqCst);
        let of = |mine: bool| process_of.iter().enumerate().filter(move |(_, &p)| (p == me) == mine).map(|(d, _)| d).collect::<Vec<_>>();
        self.here = of(true);
        if let Some(sinks) = hold(&self.shared.sinks).as_mut() {
            for from in of(false) {
                for &to in &self.here {
                    let (tx, rx) = channel();
                    self.receive.insert((from, to), rx);
                    sinks.values.insert((from, to), (tx, (0, 0)));
                }
            }
        }
        *self.shared.process_of.write().unwrap_or_else(|e| e.into_inner()) = process_of;
    }

    /// Keeps a connection to another process from now on.
    fn connect(&mut self, line: Arc<Line>, way: Way) {
        let (tx, rx) = channel();
        self.said.insert(line.peer, rx);
        if let Some(sinks) = hold(&self.shared.sinks).as_mut() {
            sinks.said.insert(line.peer, tx);
        }
        self.shared.lines.write().unwrap_or_else(|e| e.into_inner()).push(line.clone());
        let shared = self.shared.clone();
        self.threads.push(std::thread::spawn(move || keep(&shared, &line, &way)));
    }

    /// The channels of the runner.
    pub fn away(&mut self) -> Away<'_> {
        Away { here: self.here.clone(), send: &*self.send, receive: &mut self.receive }
    }

    /// The devices computed here.
    pub fn here(&self) -> &[usize] {
        &self.here
    }

    /// Whether this is the process that has the plan.
    pub fn leads(&self) -> bool {
        self.shared.me.load(Ordering::SeqCst) == 0
    }

    /// The other processes, with their names.
    pub fn others(&self) -> Vec<(usize, String)> {
        self.shared.lines().iter().map(|l| (l.peer, l.name.clone())).collect()
    }

    /// The devices of a process.
    pub fn devices_of(&self, process: usize) -> Vec<usize> {
        self.shared.process_of.read().unwrap_or_else(|e| e.into_inner()).iter().enumerate().filter(|(_, &p)| p == process).map(|(d, _)| d).collect()
    }

    /// Connections that broke and were made again.
    pub fn again(&self) -> u64 {
        self.shared.again.load(Ordering::SeqCst)
    }

    /// The values this process sent to devices elsewhere, each counted once.
    pub fn values_sent(&self) -> u64 {
        self.shared.values.load(Ordering::SeqCst)
    }

    /// Says what this process's devices compute with, and waits until all computers are ready.
    pub fn ready(&self, answers: &[String]) -> SplitResult<()> {
        self.tell(0, &format!("ready {}", answers.iter().map(|a| word(a)).collect::<Vec<_>>().join(" ")), &[]);
        match self.hear(0)?.0.as_str() {
            "go" => Ok(()),
            t => Err(SplitError::bad_input("computers", format!("{t:?} came instead of `go`"))),
        }
    }

    /// Process 0: all results are here, and the others may end.
    pub fn finish_all(self) {
        self.others().iter().for_each(|(p, _)| self.tell(*p, "end", &[]));
        self.finish();
    }

    pub fn tell(&self, process: usize, text: &str, bytes: &[u8]) {
        if let Some(l) = self.shared.line(process) {
            let mut content = Vec::with_capacity(text.len() + 1 + bytes.len());
            content.extend_from_slice(text.as_bytes());
            content.push(b'\n');
            content.extend_from_slice(bytes);
            l.push(b'C', content);
        }
    }

    /// Values for another process, in pieces, which [`Computers::take_values`] puts together.
    pub fn tell_values(&self, process: usize, what: &str, values: &[f64]) {
        self.tell(process, &format!("{what} {}", values.len()), &[]);
        for piece in values.chunks(CHUNK / 8) {
            self.tell(process, "values", &piece.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        }
    }

    /// The next words of a process; the cause if the run has failed.
    pub fn hear(&self, process: usize) -> SplitResult<Said> {
        self.said.get(&process).and_then(|r| r.recv().ok()).ok_or_else(|| self.cause())
    }

    pub fn take_values(&self, process: usize, what: &str) -> SplitResult<Vec<f64>> {
        let wrong = |got: &str| SplitError::bad_input("computers", format!("{what} was expected and {got:?} came"));
        let (text, _) = self.hear(process)?;
        let n: usize = text.strip_prefix(what).and_then(|t| t.trim().parse().ok()).ok_or_else(|| wrong(&text))?;
        let mut out = Vec::new();
        while out.len() < n {
            let (text, bytes) = self.hear(process)?;
            if text != "values" || bytes.is_empty() || bytes.len() % 8 != 0 {
                return Err(wrong(&text));
            }
            out.extend(bytes.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("eight bytes"))));
        }
        Ok(out)
    }

    /// Why the run failed.
    pub fn cause(&self) -> SplitError {
        hold(&self.shared.cause).clone().unwrap_or_else(|| SplitError::bad_input("computers", "the run was ended"))
    }

    /// Ends the run everywhere with an error; gives the one that came first.
    pub fn fail(&self, e: SplitError) -> SplitError {
        // (the runner only knows that a channel ended; why is known here)
        self.shared.fail(e);
        self.cause()
    }

    /// The end of a run that went well, or of one that failed: waits until the others know.
    pub fn finish(mut self) {
        self.end();
    }

    fn end(&mut self) {
        self.shared.lines().iter().for_each(|l| l.close());
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Drop for Computers {
    fn drop(&mut self) {
        if !self.threads.is_empty() {
            self.shared.fail(SplitError::bad_input("computers", "the run was ended"));
            self.end();
        }
    }
}

// ---- the process that has the plan ----

/// What a node is to do besides what the plan says: words without blanks.
pub type Job = Vec<(String, String)>;

/// A text as one word without blanks.
fn word(s: &str) -> String {
    format!("x{}", hex(s.as_bytes()))
}

fn unword(s: &str) -> Option<String> {
    String::from_utf8(unhex(s.strip_prefix('x')?)?).ok()
}

/// Starts a run: connects to the computers of `places`, sends the plan's files (`files`, by their names below `dir`), and
/// waits until every computer has read and checked them. Gives what each device elsewhere answered.
pub fn lead(dir: &Path, files: &[PathBuf], devices: &[String], places: &BTreeMap<String, Place>, job: &Job) -> SplitResult<(Computers, BTreeMap<usize, String>)> {
    if let Some(d) = places.keys().find(|d| !devices.contains(d)) {
        return Err(SplitError::bad_input("computers", format!("{d} is not a device that computes a part of this plan, which are {}", devices.join(", "))));
    }
    if devices.len() > 1 << (32 - PIECE_BITS) {
        return Err(SplitError::mode_unsupported("several computers", format!("{} devices", devices.len())));
    }
    // a process per address
    let mut nodes: Vec<(SocketAddr, Vec<u8>, String)> = Vec::new();
    let mut process_of = Vec::new();
    for d in devices {
        match places.get(d) {
            None => return Err(SplitError::bad_input("computers", format!("there is no line for the device {d}"))),
            Some(Place::Here) => process_of.push(0),
            Some(Place::At { address, key }) => match nodes.iter_mut().position(|n| n.0 == *address) {
                Some(n) if nodes[n].1 == *key => {
                    nodes[n].2 += &format!(", {d}");
                    process_of.push(n + 1);
                }
                Some(_) => return Err(SplitError::bad_input("computers", format!("two keys for {address}"))),
                None => {
                    nodes.push((*address, key.clone(), d.clone()));
                    process_of.push(nodes.len());
                }
            },
        }
    }
    let run = hex(&random()?[..16]);
    let name = |n: &(SocketAddr, Vec<u8>, String)| format!("{} ({})", n.2, n.0);
    let mut computers = Computers::new();
    computers.divide(0, process_of.clone());
    for (i, n) in nodes.iter().enumerate() {
        computers.connect(Line::new(i + 1, name(n)), Way::Call { address: n.0, key: n.1.clone(), run: run.clone() });
    }
    let started = || -> SplitResult<BTreeMap<usize, String>> {
        for (i, n) in nodes.iter().enumerate() {
            let p = i + 1;
            for f in files {
                send_file(&computers, p, dir, f)?;
            }
            // whom it talks to: those before it call, it calls those after it, with a key that is good for this run only
            let others: Vec<String> = nodes
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(j, m)| {
                    let key = hmac(&m.1, &[b"run", run.as_bytes()]);
                    let cover = hmac(&n.1, &[b"cover", run.as_bytes(), &[j as u8, (j >> 8) as u8]]);
                    format!("{} {} {} {}", j + 1, m.0, hex(&key.iter().zip(cover).map(|(a, b)| a ^ b).collect::<Vec<u8>>()), word(&name(m)))
                })
                .collect();
            let of: Vec<String> = process_of.iter().map(ToString::to_string).collect();
            let job: Vec<String> = job.iter().map(|(k, v)| format!("{k} {}", word(v))).collect();
            computers.tell(p, &format!("start {p}"), format!("{}\n{}\n\n{}\n", of.join(" "), others.join("\n"), job.join("\n")).as_bytes());
        }
        let mut answers = BTreeMap::new();
        for p in 1..=nodes.len() {
            let (text, _) = computers.hear(p)?;
            let words: Vec<String> = text.strip_prefix("ready").map(|t| t.split_whitespace().filter_map(unword).collect()).ok_or_else(|| SplitError::bad_input("computers", format!("{text:?} came instead of `ready`")))?;
            for (d, w) in computers.devices_of(p).into_iter().zip(words) {
                answers.insert(d, w);
            }
        }
        for p in 1..=nodes.len() {
            computers.tell(p, "go", &[]);
        }
        Ok(answers)
    };
    match started() {
        Ok(answers) => Ok((computers, answers)),
        Err(e) => Err(computers.fail(e)),
    }
}

fn send_file(c: &Computers, process: usize, dir: &Path, name: &Path) -> SplitResult<()> {
    let path = dir.join(name);
    let io = |e: std::io::Error| SplitError::io(&path, &e);
    let mut file = std::fs::File::open(&path).map_err(io)?;
    let text = name.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/");
    c.tell(process, &format!("file {}", word(&text)), &[]);
    let (mut hash, mut buffer) = (Sha256::new(), vec![0u8; CHUNK]);
    loop {
        let n = file.read(&mut buffer).map_err(io)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        c.tell(process, "piece", &buffer[..n]);
        // (a large file is not read into the queue faster than it goes out)
        while c.shared.line(process).is_some_and(|l| l.lock().frames.len() > 256) {
            if c.shared.failed() {
                return Err(c.cause());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    c.tell(process, &format!("sha256 {}", hash.finish_hex()), &[]);
    Ok(())
}

// ---- a node ----

/// How a node waits for runs.
#[derive(Clone, Debug)]
pub struct NodeSettings {
    pub listen: SocketAddr,
    /// Listen on, and take connections from, any address.
    pub any_address: bool,
    /// Where the folders of runs are made; the system's folder for temporary files by default.
    pub folder: Option<PathBuf>,
    /// Stop after one run.
    pub once: bool,
}

/// The runs a node knows: what the listener does with a connection.
#[derive(Default)]
struct Runs {
    /// by run and process
    lines: BTreeMap<(String, usize), (Arc<Line>, Sender<Socket>)>,
    /// the key of the connections between nodes, by run
    keys: BTreeMap<String, Key>,
    /// The run that goes on.
    busy: Option<String>,
}

/// A new run that the listener hands over: its name, the connection to process 0, and where its sockets come.
struct Begin {
    run: String,
    line: Arc<Line>,
    sockets: Receiver<Socket>,
}

/// Answers a caller. Everything before the proof is a fixed number of bytes, and nothing is kept of a caller without it.
fn answer(mut s: TcpStream, key: &[u8], runs: &Mutex<Runs>, begin: &Sender<Begin>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    s.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut opening = [0u8; 43];
    s.read_exact(&mut opening)?;
    if &opening[..11] != OPENING {
        return Ok(());
    }
    let a: Key = opening[11..].try_into().expect("32 bytes");
    let b = random().map_err(|e| std::io::Error::other(e.to_json()))?;
    s.write_all(&b)?;
    let mut proof = [0u8; 32];
    s.read_exact(&mut proof)?;
    let said = read_short(&mut s)?;
    let refuse = |s: &mut TcpStream, code: u8, why: &str| {
        let mut out = vec![code];
        write_short(&mut out, why.as_bytes());
        s.write_all(&out)
    };
    let Some(hello) = Hello::parse(&said).filter(|h| h.run.len() == 32 && h.run.bytes().all(|b| b.is_ascii_hexdigit())) else { return refuse(&mut s, 0, "this is not a hello") };
    let mut known = hold(runs);
    // process 0 knows the node's key; the other nodes have one for this run
    let with: Option<Key> = if hello.from == 0 { None } else { known.keys.get(&hello.run).copied() };
    if hello.from != 0 && with.is_none() {
        return refuse(&mut s, 2, "the run is not known here yet");
    }
    let with: &[u8] = with.as_ref().map_or(key, |k| &k[..]);
    if !same(&proof, &hmac(with, &[b"calls", &a, &b, &said])) {
        drop(known);
        std::thread::sleep(WRONG);
        return refuse(&mut s, 0, "the key is wrong");
    }
    if hello.version != version() {
        return refuse(&mut s, 0, &format!("it has dyne {} and this computer {}: both need the same version", version(), hello.version));
    }
    let id = (hello.run.clone(), hello.from);
    if !known.lines.contains_key(&id) {
        if hello.from != 0 {
            return refuse(&mut s, 2, "the run is not known here yet");
        }
        if known.busy.is_some() {
            // (it may be about to end)
            return refuse(&mut s, 2, "another run is going on there");
        }
        if hello.received != 0 {
            return refuse(&mut s, 0, "the run it speaks of is over there");
        }
        known.busy = Some(hello.run.clone());
        let line = Line::new(0, "the computer that has the plan".to_string());
        let (tx, rx) = channel();
        known.lines.insert(id.clone(), (line.clone(), tx));
        let _ = begin.send(Begin { run: hello.run.clone(), line, sockets: rx });
    }
    let (line, to) = &known.lines[&id];
    let have = line.received.load(Ordering::SeqCst);
    let mine = Hello { version: version(), run: hello.run.clone(), from: hello.to, to: hello.from, received: have }.text();
    let mut out = vec![1u8];
    out.extend_from_slice(&hmac(with, &[b"answers", &a, &b, mine.as_bytes()]));
    write_short(&mut out, mine.as_bytes());
    s.write_all(&out)?;
    let _ = to.send((s, hello.received, have));
    Ok(())
}

/// A file's name from the network as a path below the run's folder; nothing if it could be a place elsewhere, or means
/// something else on some system.
fn below(name: &str) -> Option<PathBuf> {
    let parts: Vec<&str> = name.split('/').collect();
    let plain = |p: &&str| !p.is_empty() && !p.starts_with('.') && !p.ends_with(['.', ' ']) && !p.contains(['\\', ':', '*', '?', '"', '<', '>', '|']) && !p.chars().any(char::is_control);
    (parts.len() <= 16 && parts.iter().all(plain)).then(|| parts.iter().collect())
}

/// The folder of a run, which goes with it.
struct Folder(PathBuf);

impl Folder {
    /// (only a folder that was made here is deleted; two nodes of one computer have one each)
    fn new(parent: &Path, run: &str) -> SplitResult<Folder> {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let path = parent.join(format!("dyne-node-{}-{}-{run}", std::process::id(), MADE.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir(&path).map_err(|e| SplitError::io(&path, &e))?;
        Ok(Folder(path))
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Waits for runs on `settings.listen` and computes this computer's part of each. `said` gets the lines for the user: the
/// address, the key, and what happened to each run. It returns only with `once` or an error of the socket.
pub fn serve(settings: &NodeSettings, make: &mut dyn Engines, said: &mut dyn FnMut(&str)) -> SplitResult<()> {
    let bad = |why: String| SplitError::bad_input("--listen", why);
    if !settings.any_address && !is_private(settings.listen.ip()) {
        return Err(bad(format!("{} is not an address of a private network or of this computer. What a run sends is not encrypted; with --allow-any-address it listens there all the same", settings.listen.ip())));
    }
    let listener = TcpListener::bind(settings.listen).map_err(|e| bad(format!("{}: {e}", settings.listen)))?;
    let address = listener.local_addr().map_err(|e| bad(e.to_string()))?;
    let key = random()?;
    said(&format!("listening on {address}\nkey {}\nnot encrypted: use it in a network of your own. Ctrl-C ends it.\n", hex(&key)));
    let runs = Arc::new(Mutex::new(Runs::default()));
    let (begin, begun) = channel();
    {
        let (runs, any) = (runs.clone(), settings.any_address);
        std::thread::spawn(move || {
            let open = Arc::new(AtomicU64::new(0));
            for s in listener.incoming() {
                let Ok(s) = s else {
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                };
                // (few callers at a time may be without a proof yet)
                let private = s.peer_addr().is_ok_and(|a| any || is_private(a.ip()));
                if !private || open.load(Ordering::SeqCst) >= CALLERS {
                    continue;
                }
                open.fetch_add(1, Ordering::SeqCst);
                let (runs, begin, open) = (runs.clone(), begin.clone(), open.clone());
                std::thread::spawn(move || {
                    let _ = answer(s, &key, &runs, &begin);
                    open.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
    }
    while let Ok(b) = begun.recv() {
        let run = b.run.clone();
        said(&format!("run {} begins\n", &run[..run.len().min(8)]));
        let end = one_run(b, &key, &runs, settings, make);
        let mut known = hold(&runs);
        known.lines.retain(|k, _| k.0 != run);
        known.keys.remove(&run);
        known.busy = None;
        drop(known);
        said(&match &end {
            Ok(text) => format!("run {} is done: {text}\n", &run[..run.len().min(8)]),
            Err(e) => format!("run {} failed: {}\n", &run[..run.len().min(8)], e.message),
        });
        if settings.once {
            return end.map(drop);
        }
    }
    Ok(())
}

/// Another node, as the instructions name it: its number, address, the covered key for this run, and its devices.
type Other = (usize, SocketAddr, Vec<u8>, String);

/// The plan's files, which are written below `folder`, and then the instructions: this process's number, the process of
/// every device, the other nodes, and the job.
fn receive(c: &Computers, folder: &Path) -> SplitResult<(usize, Vec<usize>, Vec<Other>, Job)> {
    let wrong = |what: &str| SplitError::bad_input("computers", format!("instructions that make no sense ({what})"));
    loop {
        let (text, bytes) = c.hear(0)?;
        match text.split_once(' ').unwrap_or((&text, "")) {
            ("file", name) => {
                let name = unword(name).ok_or_else(|| wrong("a file's name"))?;
                let path = folder.join(below(&name).ok_or_else(|| wrong(&format!("the file name {name:?}")))?);
                let io = |e: std::io::Error| SplitError::io(&path, &e);
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent).map_err(io)?;
                }
                let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(io)?;
                let mut hash = Sha256::new();
                loop {
                    let (text, bytes) = c.hear(0)?;
                    if text == "piece" {
                        hash.update(&bytes);
                        file.write_all(&bytes).map_err(io)?;
                    } else if text.strip_prefix("sha256 ") == Some(hash.finish_hex().as_str()) {
                        break;
                    } else {
                        return Err(SplitError::bad_input(name, "the file did not arrive as it was sent"));
                    }
                }
            }
            ("start", me) => {
                let me: usize = me.parse().map_err(|_| wrong("a number"))?;
                let text = String::from_utf8(bytes).map_err(|_| wrong("not a text"))?;
                let mut lines = text.lines();
                let process_of = lines.next().unwrap_or("").split(' ').map(|p| p.parse().map_err(|_| wrong("the devices"))).collect::<SplitResult<Vec<usize>>>()?;
                let mut others = Vec::new();
                for line in lines.by_ref().take_while(|l| !l.is_empty()) {
                    let [p, address, key, name] = line.split(' ').collect::<Vec<_>>()[..] else { return Err(wrong("another computer")) };
                    let (Ok(p), Ok(address), Some(key), Some(name)) = (p.parse(), address.parse(), unhex(key).filter(|k| k.len() == 32), unword(name)) else { return Err(wrong("another computer")) };
                    others.push((p, address, key, name));
                }
                let job = lines.filter(|l| !l.is_empty()).map(|l| l.split_once(' ').and_then(|(k, v)| Some((k.to_string(), unword(v)?))).ok_or_else(|| wrong("the job"))).collect::<SplitResult<Job>>()?;
                return Ok((me, process_of, others, job));
            }
            _ => return Err(wrong(&text)),
        }
    }
}

fn one_run(b: Begin, key: &Key, runs: &Mutex<Runs>, settings: &NodeSettings, make: &mut dyn Engines) -> SplitResult<String> {
    let mut c = Computers::new();
    c.connect(b.line, Way::Wait(b.sockets));
    let parent = settings.folder.clone().unwrap_or_else(std::env::temp_dir);
    match Folder::new(&parent, &b.run).and_then(|folder| work(&mut c, &b.run, key, runs, &folder.0, make)) {
        Ok(text) => {
            c.finish();
            Ok(text)
        }
        Err(e) => Err(c.fail(e)),
    }
}

fn work(c: &mut Computers, run: &str, key: &Key, runs: &Mutex<Runs>, folder: &Path, make: &mut dyn Engines) -> SplitResult<String> {
    let (me, process_of, others, job) = receive(c, folder)?;
    c.divide(me, process_of);
    // those before it call
    {
        let mut known = hold(runs);
        known.keys.insert(run.to_string(), hmac(key, &[b"run", run.as_bytes()]));
        for (p, _, _, name) in others.iter().filter(|o| o.0 < me) {
            let (tx, rx) = channel();
            let line = Line::new(*p, name.clone());
            known.lines.insert((run.to_string(), *p), (line.clone(), tx));
            c.connect(line, Way::Wait(rx));
        }
    }
    for (p, address, covered, name) in others.into_iter().filter(|o| o.0 > me) {
        let n = p - 1;
        let cover = hmac(key, &[b"cover", run.as_bytes(), &[n as u8, (n >> 8) as u8]]);
        let key = covered.iter().zip(cover).map(|(a, b)| a ^ b).collect();
        c.connect(Line::new(p, name), Way::Call { address, key, run: run.to_string() });
    }
    let text = crate::schedule::take_part(folder, c, &job, make)?;
    // the others may still need what was sent: the computer with the plan says when all is done
    match c.hear(0)?.0.as_str() {
        "end" => Ok(text),
        t => Err(SplitError::bad_input("computers", format!("{t:?} came instead of `end`"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::NoEngines;

    #[test]
    fn hmac_is_that_of_rfc_4231() {
        let of = |key: &[u8], text: &[u8]| hex(&hmac(key, &[&text[..3], &text[3..]]));
        assert_eq!(of(&[0x0b; 20], b"Hi There"), "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
        assert_eq!(of(b"Jefe", b"what do ya want for nothing?"), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
        assert_eq!(of(&[0xaa; 131], b"Test Using Larger Than Block-Size Key - Hash Key First"), "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
    }

    #[test]
    fn names_of_files_stay_below_the_folder() {
        for good in ["plan.json", "model/a b.onnx", "model/weights/x.bin"] {
            assert!(below(good).is_some(), "{good}");
        }
        for bad in ["", "/etc/passwd", "../x", "model/../../x", "a//b", "C:\\x", "C:x", "a\\b", ".ssh/x", "x.", "x ", "a\nb", "model/"] {
            assert!(below(bad).is_none(), "{bad:?}");
        }
    }

    #[test]
    fn private_addresses() {
        for (ip, private) in [("127.0.0.1", true), ("192.168.1.20", true), ("10.1.2.3", true), ("172.31.0.1", true), ("172.32.0.1", false), ("169.254.1.1", true), ("8.8.8.8", false), ("0.0.0.0", false), ("::1", true), ("fd00::1", true), ("fe80::1", true), ("2001:db8::1", false), ("::ffff:8.8.8.8", false), ("::", false)] {
            assert_eq!(is_private(ip.parse().unwrap()), private, "{ip}");
        }
    }

    /// A node as a thread of this test, for one run; its address and key.
    fn node() -> (SocketAddr, Vec<u8>) {
        node_marking(0)
    }

    /// The same with [`crate::grid_turns::MARK_MISSING`].
    fn node_marking(mark: u8) -> (SocketAddr, Vec<u8>) {
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            crate::grid_turns::MARK_MISSING.set(mark);
            let settings = NodeSettings { listen: "127.0.0.1:0".parse().unwrap(), any_address: false, folder: None, once: true };
            let _ = serve(&settings, &mut NoEngines, &mut |text| {
                let _ = tx.send(text.to_string());
            });
        });
        let text = rx.recv().unwrap();
        let line = |start: &str| text.lines().find_map(|l| l.strip_prefix(start)).unwrap().to_string();
        (line("listening on ").parse().unwrap(), unhex(&line("key ")).unwrap())
    }

    fn refused(r: Result<Socket, Refused>) -> String {
        match r {
            Err(Refused::Never(e)) => e.message,
            Err(Refused::Later(e)) => format!("later: {e}"),
            Ok(_) => "taken".to_string(),
        }
    }

    #[test]
    fn a_node_refuses_other_keys_and_versions() {
        let (address, key) = node();
        let hello = |version: &str, from: usize| Hello { version: version.to_string(), run: "ab".repeat(16), from, to: 1, received: 0 };
        let started = Instant::now();
        assert!(refused(open(address, &[7; 32], &hello(&version(), 0), LOST)).contains("the key is wrong"));
        assert!(started.elapsed() >= WRONG, "a wrong proof has to wait");
        let other = refused(open(address, &key, &hello("0.0.1", 0), LOST));
        assert!(other.contains("both need the same version"), "{other}");
        // another node of a run that this one was not told of, and a run that it has forgotten
        assert!(refused(open(address, &key, &hello(&version(), 2), LOST)).starts_with("later: "));
        assert!(refused(open(address, &key, &Hello { received: 3, ..hello(&version(), 0) }, LOST)).contains("is over there"));
        assert_eq!(refused(open(address, &key, &hello(&version(), 0), LOST)), "taken");
    }

    #[test]
    fn what_answers_has_to_know_the_key_too() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            s.read_exact(&mut [0u8; 43]).unwrap();
            s.write_all(&[1; 32]).unwrap();
            s.read_exact(&mut [0u8; 32]).unwrap();
            read_short(&mut s).unwrap();
            let mut out = vec![1u8];
            out.extend_from_slice(&[9; 32]);
            write_short(&mut out, b"0.3.0 ab 1 0 0");
            s.write_all(&out).unwrap();
        });
        let mine = Hello { version: version(), run: "ab".repeat(16), from: 0, to: 1, received: 0 };
        assert!(refused(open(address, &[7; 32], &mine, LOST)).contains("does not know the key"));
    }

    /// What a node says to instructions that are not those of a plan.
    fn said_to(tell: impl Fn(&Computers)) -> String {
        let (address, key) = node();
        let mut c = Computers::new();
        c.divide(0, vec![1]);
        c.connect(Line::new(1, "d0".to_string()), Way::Call { address, key, run: hex(&random().unwrap()[..16]) });
        tell(&c);
        let e = c.hear(1).map(|s| s.0).unwrap_err();
        drop(c);
        e.message
    }

    #[test]
    fn files_that_did_not_arrive_whole_or_go_elsewhere() {
        let file = |name: &str, sha: &str| {
            let (name, sha) = (word(name), sha.to_string());
            said_to(move |c| {
                c.tell(1, &format!("file {name}"), &[]);
                c.tell(1, "piece", b"abc");
                c.tell(1, &format!("sha256 {sha}"), &[]);
            })
        };
        let e = file("problem.toml", &"0".repeat(64));
        assert!(e.contains("did not arrive as it was sent"), "{e}");
        let e = file("../problem.toml", &"0".repeat(64));
        assert!(e.contains("the file name"), "{e}");
        let e = said_to(|c| c.tell(1, "format the disk", &[]));
        assert!(e.contains("make no sense"), "{e}");
    }

    #[test]
    fn values_are_taken_only_from_the_computer_that_has_the_device() {
        let mut c = Computers::new();
        c.divide(0, vec![0, 1, 2]);
        for (p, name) in [(1, "one"), (2, "two")] {
            c.shared.lines.write().unwrap().push(Line::new(p, name.to_string()));
        }
        let envelope = |from: u32, to: u32, piece: u32, step: u64| {
            let iface = to << PIECE_BITS | piece;
            let mut buffer = vec![0u8; ENV_MAX_DATAGRAM];
            let n = encode_envelope(&mut buffer, &EnvHeader { sender: from, seq: 1, iface, step }, &framed(iface, step, &[1.5]).unwrap()).unwrap();
            buffer[..n].to_vec()
        };
        assert!(c.shared.arrive(1, b'D', envelope(1, 0, 0, 0)));
        assert!(!c.shared.arrive(2, b'D', envelope(1, 0, 1, 0)), "device 1 is not of process 2");
        assert!(!c.shared.arrive(1, b'D', envelope(1, 2, 0, 0)), "device 2 is not here");
        assert!(!c.shared.arrive(1, b'D', envelope(1, 0, 0, 0)), "a piece comes once");
        assert!(!c.shared.arrive(1, b'D', envelope(1, 0, 3, 0)), "a piece is missing");
        let mut damaged = envelope(1, 0, 1, 0);
        *damaged.last_mut().unwrap() ^= 1;
        assert!(!c.shared.arrive(1, b'D', damaged), "the checksum of the envelope");
        assert!(c.shared.arrive(1, b'D', envelope(1, 0, 1, 0)) && c.shared.arrive(1, b'D', envelope(1, 0, 0, 1)));
        let mut two = vec![0.0; 0];
        let away = c.away();
        two.extend(gather(&away.receive[&(1, 0)], 2).unwrap());
        assert_eq!(two, [1.5, 1.5]);
    }

    /// A computer reads only the layers it computed and those it was sent (issue #636): all others are NaN here, and the bits are
    /// those of one device. When a computer does not take in the last layer of its messages, that shows.
    #[test]
    fn a_computer_reads_no_layer_that_it_was_not_sent() {
        let dir = std::env::temp_dir().join(format!("dyne-computers-layers-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = |name: &str| dir.join(name).display().to_string();
        let dyne = |args: &[&str]| crate::commands::main(&args.iter().map(ToString::to_string).collect::<Vec<_>>());
        let map: String = ["a", "b", "c"].iter().map(|d| format!("  - {{id: {d}, class: cpu, memory_bytes: 12000, flops: 1000000, storage_bytes_per_s: 1000000000}}\n")).collect();
        std::fs::write(path("device.yaml"), format!("networks:\n  - {{id: lan, kind: wired, devices: [a, b, c]}}\ndevices:\n{map}")).unwrap();
        for (kind, coefficient, boundary) in [("heat", "alpha = 0.15", "periodic"), ("heat", "alpha = 0.15", "insulated"), ("wave", "c = 0.5", "periodic")] {
            std::fs::write(path("p.toml"), format!("[problem]\nkind = \"{kind}\"\ngrid = [12, 48]\nspacing = 1\ndt = 1\nsteps = 31\n\n[coefficients]\n{coefficient}\n\n[boundary]\nkind = \"{boundary}\"\n")).unwrap();
            let _ = std::fs::remove_dir_all(dir.join("out"));
            dyne(&["partition", &path("p.toml"), "--devices", &path("device.yaml"), "--parts", "9", "-o", &path("out")]).unwrap();
            for (here, there, same) in [(1, 1, true), (1, 2, false), (2, 1, false)] {
                let places: String = ["b", "c"].iter().map(|d| (node_marking(there), d)).map(|((address, key), d)| format!("{d} {address} {}\n", hex(&key))).collect();
                std::fs::write(path("computers.txt"), format!("a here\n{places}")).unwrap();
                crate::grid_turns::MARK_MISSING.set(here);
                let r = dyne(&["run", &path("out"), "--on", &path("computers.txt"), "--verify-single"]);
                crate::grid_turns::MARK_MISSING.set(0);
                match r {
                    Ok(text) => assert!(same && text.contains("bit for bit: yes"), "{kind} {boundary} {here} {there}: {text}"),
                    Err(e) => assert!(!same && e.message.contains("does not agree with one device"), "{kind} {boundary} {here} {there}: {}", e.message),
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
