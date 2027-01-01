//! New input at every use of a converted model on microcontrollers (issue #608): the datagram that carries it, the record
//! a board keeps of every use, and the check of such records on one device.
//!
//! A board takes its input from its own sensor code or from datagrams ([`datagram`]): numbers derived from a sensor, for
//! some of the places of its part. At the start of a use it takes the newest it has, without waiting, and reports their age. So
//! the input of a run is known only from the boards' records, one line per use and part:
//!
//! ```text
//! {"use":U,"part":P,"from_file":n,"age_ms":[newest,oldest],"bits":32,"in":"3f800000...","out":"..."}
//! ```
//!
//! `in` and `out` are the bits of the part's input and output values in hexadecimal, place by place; `from_file` counts
//! the places that still had the value of the part's file, and the ages (ms, -1 without any) are of the others.
//!
//! [`replay`] computes the recorded uses with the converted model on one device and compares the outputs bit for bit.
//! Every use stands for itself, because every use gets a whole new input.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use dyne_wire::envelope::{encode_envelope, EnvHeader, ENV_MAX_DATAGRAM};
use dyne_wire::{Header, MailboxWriter, Payload, KIND_IFACE_BAND, QTY_NONE};

use crate::error::{SplitError, SplitResult};
use crate::json::Value;
use crate::sn::boards::{one_use, placed};
use crate::sn::run::Loaded;

/// A run in which every board takes new input at every use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Feed {
    /// How often the model is used.
    pub uses: u64,
    /// The shortest time from one use to the next, in ms; 0: as fast as the boards can.
    pub period_ms: u32,
}

/// A datagram with the values of some places for the board that computes them: `per_place` values for each place from
/// `first` on (counted within the board's part), sampled at `t_us` on the devices' common clock (0: not known). `sender` and
/// `count` say who sends and how many datagrams it has sent.
pub fn datagram(sender: u32, count: u64, first: u32, per_place: usize, t_us: u64, values: &[f64]) -> SplitResult<Vec<u8>> {
    let bad = |why: String| SplitError::bad_input("input values", why);
    if per_place == 0 || values.is_empty() || values.len() % per_place != 0 || values.iter().any(|v| !v.is_finite()) {
        return Err(bad(format!("{} finite values, {per_place} for every place", values.len())));
    }
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    let hdr = Header { kind: KIND_IFACE_BAND, quantity: QTY_NONE, src: first, step: count, t_us };
    let mut unit = vec![0u8; 4 + 24 + 8 + data.len()];
    let mut w = MailboxWriter::new(&mut unit);
    w.push(&hdr, &Payload::IfaceBand { data: &data, count: (values.len() / per_place) as u32, per_point: per_place as u32 }).map_err(|e| bad(format!("{e:?}")))?;
    let mut out = vec![0u8; ENV_MAX_DATAGRAM];
    let n = encode_envelope(&mut out, &EnvHeader { sender, seq: count as u32, iface: first, step: count }, &unit).map_err(|e| bad(format!("{} values do not fit one datagram: {e:?}", values.len())))?;
    out.truncate(n);
    Ok(out)
}

/// What a board recorded of one use.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// Which use, from 0.
    pub index: u64,
    pub part: usize,
    /// Places with the value of the part's file.
    pub from_file: u64,
    /// The newest and the oldest of the other places' values, in ms; `None` if there are none.
    pub age_ms: Option<(u64, u64)>,
    pub input: Vec<f64>,
    pub output: Vec<f64>,
}

impl Record {
    /// Reads a line; what stands before the first brace (a topic, as `mosquitto_sub -v` prints it) is skipped.
    pub fn from_line(line: &str) -> SplitResult<Record> {
        let bad = |why: &str| SplitError::bad_input("record", why);
        let v = crate::json::parse(&line[line.find('{').ok_or_else(|| bad("no object in this line"))?..]).map_err(|e| bad(&format!("{e:?}")))?;
        let number = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| bad(&format!("no `{k}`")));
        let bits = number("bits")?;
        let numbers = |k: &str| {
            let text = v.get(k).and_then(Value::as_str).ok_or_else(|| bad(&format!("no `{k}`")))?;
            let digits = bits as usize / 4;
            if !matches!(bits, 32 | 64) || text.len() % digits != 0 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(bad(&format!("`{k}` is not a row of numbers in hexadecimal")));
            }
            let one = |k: usize| u64::from_str_radix(&text[k * digits..(k + 1) * digits], 16).expect("hexadecimal digits");
            Ok((0..text.len() / digits).map(|k| if bits == 32 { f64::from(f32::from_bits(one(k) as u32)) } else { f64::from_bits(one(k)) }).collect())
        };
        let ages = v.get("age_ms").and_then(Value::as_arr).unwrap_or(&[]);
        let age_ms = match ages {
            [a, b] => a.as_u64().zip(b.as_u64()), // (-1 is not one)
            _ => return Err(bad("no `age_ms`")),
        };
        Ok(Record { index: number("use")?, part: number("part")? as usize, from_file: number("from_file")?, age_ms, input: numbers("in")?, output: numbers("out")? })
    }
}

/// What [`replay`] found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Replayed {
    /// Uses recorded by every part, computed again with the same bits.
    pub uses: u64,
    /// Uses that some part has no record of; nothing can be said about them.
    pub incomplete: u64,
    /// The oldest value any use took, in ms.
    pub oldest_ms: Option<u64>,
    /// Uses in which some place still had the value of the part's file.
    pub from_file: u64,
}

/// Computes every recorded use of `loaded` on one device and compares. `start` is the input the run was prepared with; only
/// its values without a place are used, which go to the global model at every use.
///
/// `E_PLAN_INVALID` (REQ-SN-1) at the first use and part whose output has other bits; `E_BAD_INPUT` for a record that does not
/// fit the model, two different records of one use and part, or no use recorded by every part.
pub fn replay(loaded: &Loaded, start: &[f64], records: impl IntoIterator<Item = Record>) -> SplitResult<Replayed> {
    let first = &loaded.parts[0];
    let (ci, co, parts) = (first.values_in, first.values_out, loaded.parts.len());
    let own: Vec<Vec<usize>> = (0..parts).map(|p| first.places_of(p)).collect();
    let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let mut uses: BTreeMap<u64, BTreeMap<usize, Record>> = BTreeMap::new();
    for r in records {
        let bad = |why: &str| SplitError::bad_input(format!("record of use {}, part {}", r.index, r.part), why);
        let places = own.get(r.part).ok_or_else(|| bad("the model has no such part"))?.len();
        if r.input.len() != places * ci || r.output.len() != places * co {
            return Err(bad(&format!("{} inputs and {} outputs, and the part has {} and {}", r.input.len(), r.output.len(), places * ci, places * co)));
        }
        let of_use = uses.entry(r.index).or_default();
        // (the broker may deliver a record twice)
        match of_use.get(&r.part) {
            Some(old) if !same(&old.input, &r.input) || !same(&old.output, &r.output) => return Err(bad("two different records, perhaps of two runs")),
            Some(_) => {}
            None => {
                of_use.insert(r.part, r);
            }
        }
    }
    let (_, free) = placed(loaded, start);
    let mut out = Replayed::default();
    for (index, of_use) in &uses {
        if of_use.len() < parts {
            out.incomplete += 1;
            continue;
        }
        let mut all = vec![0.0; first.len() * ci];
        for (p, r) in of_use {
            for (k, &i) in own[*p].iter().enumerate() {
                for c in 0..ci {
                    all[i * ci + c] = first.format.round(r.input[k * ci + c]);
                }
            }
        }
        let (result, _) = one_use(loaded, all, &free);
        for (p, r) in of_use {
            let want: Vec<f64> = own[*p].iter().flat_map(|&i| result[i * co..(i + 1) * co].iter().copied()).collect();
            if !same(&want, &r.output) {
                return Err(SplitError::plan_invalid("REQ-SN-1", format!("use {index}, parts[{p}]"), "the recorded output is not that of the recorded input on one device"));
            }
        }
        out.uses += 1;
        out.from_file += u64::from(of_use.values().any(|r| r.from_file > 0));
        out.oldest_ms = out.oldest_ms.max(of_use.values().filter_map(|r| r.age_ms).map(|a| a.1).max());
    }
    if out.uses == 0 {
        return Err(SplitError::bad_input("records", format!("no use is recorded by all {parts} parts")));
    }
    Ok(out)
}
