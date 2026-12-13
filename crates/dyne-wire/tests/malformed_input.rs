//! Malformed-input checks for the decoders (issue #230, step 2).
//!
//! The decoders read bytes that arrive over the network, so for any input they must return
//! `Ok` or `Err` and never panic. When they return `Ok`, the payload slices must have exactly
//! the length that the counts in the message declare, so that the accessors (`band_get`,
//! `range_zone`, `ray_get`) stay inside them.
//!
//! The inputs come from a fixed-seed generator (no extra dependencies, same inputs on every
//! platform): random bytes, valid messages with bytes changed, and hand-written edge cases for
//! the length fields.

use dyne_wire::envelope::{
    check_unit, decode_envelope, encode_envelope, EnvHeader, ENV_HDR_LEN, ENV_MAX_DATAGRAM,
};
use dyne_wire::{
    band_get, decode, encode, range_zone, ray_get, Header, MailboxReader, Payload, HDR_LEN,
    KIND_HEARSAY, KIND_IFACE_BAND, KIND_IFACE_SCALAR, KIND_POSITION, KIND_RANGE_FRAME, KIND_RAYS,
    QTY_NONE, RAY_LEN, VERSION, ZONE_LEN,
};

/// xorshift64*: a small deterministic generator, enough to spread inputs.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

/// Decode `buf` and, if it is accepted, check the payload against its declared counts and
/// read every element through the accessors.
fn decode_and_touch(buf: &[u8]) {
    let Ok((_, payload, used)) = decode(buf) else { return };
    assert!(used <= buf.len(), "consumed more bytes than given");
    match payload {
        Payload::IfaceBand { data, count, per_point } => {
            let n = count as usize * per_point as usize;
            assert_eq!(data.len(), 8 * n);
            for i in 0..n {
                let _ = band_get(data, i);
            }
        }
        Payload::RangeFrame { data, count, cols } => {
            assert!(cols != 0 && count % cols == 0);
            assert_eq!(data.len(), ZONE_LEN * count as usize);
            for i in 0..count as usize {
                let _ = range_zone(data, i);
            }
        }
        Payload::Rays { data, count } => {
            assert_eq!(data.len(), RAY_LEN * count as usize);
            for i in 0..count as usize {
                let _ = ray_get(data, i);
            }
        }
        _ => {}
    }
}

fn read_mailbox(buf: &[u8]) {
    // At most one message per 4 bytes, so the reader must stop within that many items.
    let limit = buf.len() / 4 + 1;
    let mut n = 0;
    for _ in MailboxReader::new(buf) {
        n += 1;
        assert!(n <= limit, "mailbox reader did not stop");
    }
}

/// A header of `kind` with a payload area of `plen` bytes whose first 8 bytes are `a`, `b`.
fn raw_message(kind: u8, a: u32, b: u32, plen: usize) -> Vec<u8> {
    let mut m = vec![0u8; HDR_LEN + plen.max(8)];
    m[0] = VERSION;
    m[1] = kind;
    m[2] = QTY_NONE;
    m[HDR_LEN..HDR_LEN + 4].copy_from_slice(&a.to_le_bytes());
    m[HDR_LEN + 4..HDR_LEN + 8].copy_from_slice(&b.to_le_bytes());
    m.truncate(HDR_LEN + plen);
    m
}

/// One valid message of every kind.
fn valid_messages() -> Vec<Vec<u8>> {
    let band = [0u8; 8 * 6];
    let zones = [0u8; ZONE_LEN * 4];
    let rays = [0u8; RAY_LEN * 3];
    let cases: [(u8, Payload); 6] = [
        (KIND_IFACE_SCALAR, Payload::IfaceScalar { value: 1.5, grad: -2.0 }),
        (KIND_IFACE_BAND, Payload::IfaceBand { data: &band, count: 3, per_point: 2 }),
        (KIND_POSITION, Payload::Position { x: 1.0, y: 2.0, temp: 3.0, gx: 4.0, gy: 5.0 }),
        (KIND_HEARSAY, Payload::Hearsay { x: 1.0, y: 2.0, score: 0.5, age_steps: 9 }),
        (KIND_RANGE_FRAME, Payload::RangeFrame { data: &zones, count: 4, cols: 2 }),
        (KIND_RAYS, Payload::Rays { data: &rays, count: 3 }),
    ];
    cases
        .iter()
        .map(|(kind, p)| {
            let mut b = vec![0u8; 512];
            let hdr = Header { kind: *kind, quantity: QTY_NONE, src: 5, step: 42, t_us: 7 };
            let n = encode(&mut b, &hdr, p).unwrap();
            b.truncate(n);
            b
        })
        .collect()
}

#[test]
fn length_fields_at_their_limits() {
    let big = [u32::MAX, u32::MAX / 2 + 1, 1 << 29, 1 << 28, 1 << 16, 0x0400_0001];
    for &kind in &[KIND_IFACE_BAND, KIND_RANGE_FRAME, KIND_RAYS] {
        for &a in big.iter().chain([0u32, 1, 2].iter()) {
            for &b in big.iter().chain([0u32, 1, 2].iter()) {
                for plen in [8usize, 16, 64] {
                    decode_and_touch(&raw_message(kind, a, b, plen));
                }
            }
        }
    }
}

#[test]
fn every_truncation_of_valid_messages() {
    for m in valid_messages() {
        assert!(decode(&m).is_ok());
        for cut in 0..m.len() {
            assert!(decode(&m[..cut]).is_err(), "a truncated message was accepted");
        }
    }
}

#[test]
fn random_bytes() {
    let mut rng = Rng(0x5EED_0230);
    for _ in 0..20_000 {
        let n = rng.below(200);
        let mut b = rng.bytes(n);
        if n > 1 && rng.below(2) == 0 {
            b[0] = VERSION; // get past the version check more often
            b[1] = rng.below(8) as u8;
        }
        decode_and_touch(&b);
        read_mailbox(&b);
        let _ = check_unit(&b, rng.below(8) as u32, rng.below(64) as u64);
        let _ = decode_envelope(&b);
    }
}

#[test]
fn mutated_valid_messages() {
    let msgs = valid_messages();
    let mut rng = Rng(0xD1E5_0230);
    for _ in 0..20_000 {
        let mut m = msgs[rng.below(msgs.len())].clone();
        for _ in 0..1 + rng.below(4) {
            let i = rng.below(m.len());
            m[i] = rng.next() as u8;
        }
        decode_and_touch(&m);
        // The same message framed in a mailbox, with a length prefix that may lie.
        let mut mb = Vec::new();
        let len = if rng.below(4) == 0 { rng.next() as u32 } else { m.len() as u32 };
        mb.extend_from_slice(&len.to_le_bytes());
        mb.extend_from_slice(&m);
        read_mailbox(&mb);
        let _ = check_unit(&mb, 5, 42);
    }
}

#[test]
fn mutated_envelopes() {
    // A valid datagram: one band message for border 5, step 42.
    let data = [0u8; 16];
    let hdr = Header { kind: KIND_IFACE_BAND, quantity: QTY_NONE, src: 5, step: 42, t_us: 0 };
    let mut m = [0u8; 64];
    let n = encode(&mut m, &hdr, &Payload::IfaceBand { data: &data, count: 2, per_point: 1 }).unwrap();
    let mut unit = (n as u32).to_le_bytes().to_vec();
    unit.extend_from_slice(&m[..n]);
    let mut d = vec![0u8; ENV_MAX_DATAGRAM];
    let env = EnvHeader { sender: 3, seq: 7, iface: 5, step: 42 };
    let dn = encode_envelope(&mut d, &env, &unit).unwrap();
    d.truncate(dn);
    assert!(decode_envelope(&d).is_ok());

    let mut rng = Rng(0xE7E1_0230);
    for _ in 0..20_000 {
        let mut x = d.clone();
        for _ in 0..1 + rng.below(4) {
            let i = rng.below(x.len());
            x[i] = rng.next() as u8;
        }
        if rng.below(4) == 0 {
            // A forged length field (the CRC then usually fails, but must not panic first).
            let plen = rng.next() as u32;
            x[20..24].copy_from_slice(&plen.to_le_bytes());
        }
        let cut = if rng.below(4) == 0 { rng.below(x.len() + 1) } else { x.len() };
        let _ = decode_envelope(&x[..cut]);
        // The payload area alone, as check_unit sees it after the CRC.
        if x.len() > ENV_HDR_LEN + 4 {
            let _ = check_unit(&x[ENV_HDR_LEN..x.len() - 4], 5, 42);
        }
    }
}
