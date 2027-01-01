//! A larger device that takes part in a run of microcontrollers (issue #574).
//!
//! The boards of `node-esp32` exchange one message per link and call of `dyne_step`, over UDP, and wait for each other.
//! [`take_part`] is the other side of those links on a computer: anything that is a [`Node`] (the global model of a
//! converted model, or a part's own WebAssembly file run here) joins the run with the firmware's messages and the
//! firmware's rules for lost ones (`node-esp32/main/dyne_sync_core.h`):
//!
//! - its message of the current step is sent again after 100 ms without an answer on that link;
//! - a message of the step before means that the other side did not get ours: the one of that step is sent again;
//! - a message of the next step is kept until then, and older or damaged ones are dropped;
//! - after its last step it goes on answering for a while.
//!
//! A computer has as many links as it needs; the limit of four is the boards'.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::format;
use std::net::{SocketAddr, UdpSocket};
use std::string::String;
use std::time::{Duration, Instant};
use std::vec;
use std::vec::Vec;

use dyne_wire::envelope::{decode_envelope, encode_envelope, EnvHeader, ENV_MAX_DATAGRAM};

use crate::error::{SplitError, SplitResult};

/// One device of a run, by its messages: each is framed (`[u32 length][message]`), one per link and step.
pub trait Node {
    /// The messages of the current step: link, message. One for every link.
    fn outbox(&mut self) -> SplitResult<Vec<(u32, Vec<u8>)>>;
    /// A message of the current step.
    fn inbox(&mut self, link: u32, framed: &[u8]) -> SplitResult<()>;
    /// Computes the step, once a message has come on every link.
    fn step(&mut self) -> SplitResult<()>;
}

/// How long [`take_part`] waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waits {
    /// Until a message is sent again.
    pub resend: Duration,
    /// The shortest time between two answers to the same repeated message.
    pub answer: Duration,
    /// Without any progress: then the run has failed.
    pub give_up: Duration,
    /// How long to go on answering after the last step.
    pub drain: Duration,
}

impl Default for Waits {
    fn default() -> Self {
        let ms = Duration::from_millis;
        Waits { resend: ms(100), answer: ms(20), give_up: ms(60_000), drain: ms(3000) }
    }
}

/// What a run on a [`Node`] sent and received.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Datagrams sent for the first time, and their bytes with the envelope.
    pub sent: u64,
    pub sent_bytes: u64,
    /// Datagrams sent again.
    pub resent: u64,
}

struct Link {
    id: u32,
    peer: SocketAddr,
    /// The datagrams of the last two steps, by the step's parity
    last: [Option<(u64, Vec<u8>)>; 2],
    held: Option<(u64, Vec<u8>)>,
    got: bool,
    sent_at: Instant,
    answered_at: Option<Instant>,
}

/// Runs `node` for `steps` steps with the devices at the other ends of `links` (link number and address). `sender` is this
/// device's number in its messages.
pub fn take_part(node: &mut dyn Node, socket: &UdpSocket, links: &[(u32, SocketAddr)], sender: u32, steps: u64, waits: &Waits) -> SplitResult<Traffic> {
    let failed = |what: &str, e: std::io::Error| SplitError::bad_input("socket", format!("{what}: {e}"));
    socket.set_read_timeout(Some(Duration::from_millis(5))).map_err(|e| failed("a timeout", e))?;
    let now = Instant::now();
    let mut links: Vec<Link> = links.iter().map(|&(id, peer)| Link { id, peer, last: [None, None], held: None, got: false, sent_at: now, answered_at: None }).collect();
    let mut traffic = Traffic::default();
    let mut buffer = vec![0u8; ENV_MAX_DATAGRAM + 1];
    // (a board that is not there yet: on some systems its refusal comes back as an error of the next call; what is lost
    // is sent again)
    let send = |link: &Link, step: u64| {
        if let Some((_, d)) = link.last[(step & 1) as usize].as_ref().filter(|(s, _)| *s == step) {
            let _ = socket.send_to(d, link.peer);
            return 1;
        }
        0
    };
    for step in 0..steps {
        let out = node.outbox()?;
        for link in links.iter_mut() {
            let message = out.iter().find(|(id, _)| *id == link.id).ok_or_else(|| SplitError::bad_input("links", format!("nothing to send on link {}", link.id)))?;
            let mut d = vec![0u8; ENV_MAX_DATAGRAM];
            let hdr = EnvHeader { sender, seq: step as u32 + 1, iface: link.id, step };
            let n = encode_envelope(&mut d, &hdr, &message.1).map_err(|e| SplitError::bad_input("links", format!("the message on link {}: {e:?}", link.id)))?;
            d.truncate(n);
            link.last[(step & 1) as usize] = Some((step, d));
            (link.got, link.answered_at, link.sent_at) = (false, None, Instant::now());
            traffic.sent += send(link, step);
            traffic.sent_bytes += n as u64;
        }
        for link in links.iter_mut() {
            if let Some((_, m)) = link.held.take_if(|(s, _)| *s == step) {
                node.inbox(link.id, &m)?;
                link.got = true;
            }
        }
        let mut progress = Instant::now();
        while let Some(missing) = links.iter().find(|l| !l.got).map(|l| l.id) {
            if progress.elapsed() > waits.give_up {
                return Err(SplitError::bad_input("links", format!("no message on link {missing} in step {step} for {} s", waits.give_up.as_secs())));
            }
            for link in links.iter_mut().filter(|l| !l.got && l.sent_at.elapsed() >= waits.resend) {
                traffic.resent += send(link, step);
                link.sent_at = Instant::now();
            }
            let Ok((n, _)) = socket.recv_from(&mut buffer) else { continue };
            let Ok((h, payload)) = decode_envelope(&buffer[..n]) else { continue };
            let Some(link) = links.iter_mut().find(|l| l.id == h.iface) else { continue };
            if h.step == step && !link.got {
                node.inbox(link.id, payload)?;
                link.got = true;
                progress = Instant::now();
            } else if h.step == step {
                if link.answered_at.is_none_or(|t| t.elapsed() >= waits.answer) {
                    traffic.resent += send(link, step);
                    link.answered_at = Some(Instant::now());
                }
            } else if h.step == step + 1 {
                link.held = Some((h.step, payload.to_vec()));
            } else if h.step < step {
                traffic.resent += send(link, h.step);
            }
        }
        node.step()?;
    }
    let end = Instant::now();
    while end.elapsed() < waits.drain {
        let Ok((n, _)) = socket.recv_from(&mut buffer) else { continue };
        let Ok((h, _)) = decode_envelope(&buffer[..n]) else { continue };
        if let Some(link) = links.iter().find(|l| l.id == h.iface) {
            traffic.resent += send(link, h.step);
        }
    }
    Ok(traffic)
}

/// A framed message that carries `values` on `link` in `step`.
pub(crate) fn framed(link: u32, step: u64, values: &[f64]) -> SplitResult<Vec<u8>> {
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let hdr = dyne_wire::Header { kind: dyne_wire::KIND_IFACE_BAND, quantity: dyne_wire::QTY_TEMPERATURE, src: link, step, t_us: 0 };
    let mut out = vec![0u8; 4 + 24 + 8 + data.len()];
    let mut w = dyne_wire::MailboxWriter::new(&mut out);
    w.push(&hdr, &dyne_wire::Payload::IfaceBand { data: &data, count: values.len() as u32, per_point: 1 }).map_err(|e| SplitError::bad_input("message", format!("{e:?}")))?;
    let n = w.used();
    out.truncate(n);
    Ok(out)
}

/// The values of a framed message, which must be one of `link` in `step`.
pub(crate) fn unframed(link: u32, step: u64, framed: &[u8]) -> SplitResult<Vec<f64>> {
    let bad = |why: String| SplitError::bad_input(format!("message on link {link} in step {step}"), why);
    let raw = framed.get(4..).ok_or_else(|| bad("too short".into()))?;
    match dyne_wire::decode(raw).map_err(|e| bad(format!("{e:?}")))? {
        (h, dyne_wire::Payload::IfaceBand { data, count, per_point: 1 }, n) if n == raw.len() && h.src == link && h.step == step => Ok((0..count as usize).map(|k| dyne_wire::band_get(data, k)).collect()),
        _ => Err(bad(String::from("not one message of this link and step"))),
    }
}
