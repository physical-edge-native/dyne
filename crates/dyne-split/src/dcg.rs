//! The coupling graph as a file (`.dcg`), its canonical bytes and its content hash (issue #561).
//!
//! A `.dcg` file is JSON with a fixed layout: the keys in a fixed order, units by `id`, couplings by `(src, dst)`,
//! fields by `id`, one unit, coupling or field per line, no other white space. [`to_text`] writes it and
//! [`from_text`] reads it; writing what was read gives the same bytes. Exact numbers are strings `"n/d"`:
//!
//! ```json
//! {"version":1,
//! "fields":[
//! {"id":0,"reach":{"kind":"finite","hops":1},"solve":"explicit","conserved":"heat","form":"flux","role":"local","label":"temperature"}
//! ],
//! "units":[
//! {"id":0,"field":0,"compute":6,"memory":8,"rate_hz":"1000/1","pin":null,"pos":[0.0,0.0,0.0],"group":null,"sensor":null,"zone":null},
//! {"id":1,"field":0,"compute":6,"memory":8,"rate_hz":"1000/1","pin":null,"pos":[0.05,0.0,0.0],"group":null,"sensor":null,"zone":null}
//! ],
//! "couplings":[
//! {"src":0,"dst":1,"strength":"1/5","base":"1/5","factor":"1/1","timescale_s":"1/200","kind":"flux","bytes":8,"raw":false,"span":1},
//! {"src":1,"dst":0,"strength":"1/5","base":"1/5","factor":"1/1","timescale_s":"1/200","kind":"flux","bytes":8,"raw":false,"span":1}
//! ]}
//! ```
//!
//! A graph that holds couplings as blocks ([`crate::blocks::Block`]) has a fourth list after `"couplings"`, one
//! block per line, sorted by the first receiving and then the first sending unit:
//!
//! ```json
//! "blocks":[
//! {"src":[0,3],"dst":[3,4],"kind":"info","bytes":4,"timescale_s":"inf","weights":{"file":"model.onnx","offset":128,"shape":[4,3],"dtype":"f32","sha256":"…"},"row_abs_sum":["3/2","1/4","7/8","1/1"]}
//! ]}
//! ```
//!
//! The key is written only when there are blocks, so a graph without blocks has the bytes and the hash it always
//! had. In the canonical form the weights' `file` and `offset` are left out: where a model's weights are stored
//! is not part of the model, their SHA-256 is.
//!
//! Weights that several units use (a convolution's kernel, [`crate::coupling::SharedWeights`]) are in a last list,
//! written only when there are any: `"shared":[{"bytes":B,"units":[[first,last],…]}]`. A part keeps them once if
//! it has one of the units; they are not in the units' `memory`. After it, also only when there are any, comes what
//! the units that hold several values send ([`crate::coupling::Sends`]):
//! `"sends":[{"src":U,"bytes":B,"readers":[[first,last],…]}]`, for such a unit one entry per set of values with the
//! same readers, with `"passing":B` after the readers when B of its bytes only pass through the receiver,
//! and then `"returned":B` when B of its bytes go from the readers' parts to the unit's.
//! Last, only when there are any, the values that a run holds only for a time ([`crate::coupling::Held`]):
//! `"held":[{"unit":U,"bytes":B,"first":P,"last":Q}]`, from position P to position Q of the run, both included. They
//! are not in the units' `memory` either.
//! After it, also only when there are any, what devices' sensors say about the units' places
//! ([`crate::coupling::Delivery`]): `"deliveries":[{"unit":U,"device":"a","bytes":B}]`, B bytes per update of the unit.
//! After it, for a graph with a global model that is no unit ([`crate::coupling::Reduction`]), one entry:
//! `"reduction":[{"up":3,"down":2,"bytes":4,"every":1}]`: every part sends it 3 numbers of 4 bytes at every step and gets 2
//! back.
//! After it, for an ONNX model read as a graph of operators, the numbers stored in the model that its units read, in
//! the model's order ([`crate::coupling::StoredNumbers`]):
//! `"weights":[{"count":N,"dtype":"f32","sha256":"…"}]`. So models with different weights have different hashes also
//! where a unit is a token and a coupling holds only the sum of the weights' magnitudes.
//!
//! `reach` is `{"kind":"finite","hops":N}`, `{"kind":"decaying","length":"n/d"}` or `{"kind":"global"}`;
//! `timescale_s` is `"n/d"` or `"inf"`; `kind` is `flux`, `constraint` or `info`.
//!
//! The reader is more forgiving than the writer: keys may come in any order, lists in any order; a number may be
//! written as a JSON number or a decimal string (`0.2` is read as exactly `1/5`); `pin`, `pos`, `group`, `sensor`,
//! `conserved`, `label`, `form` (values), `role` (local), `zone`, `raw` (false), `span` (1), `solve` (explicit), `base` and `factor` may be left out. Of
//! `strength`, `base` and `factor`, `strength` alone means `base = strength`, `factor = 1`; when all are given they
//! must agree. An unknown key is an error.
//!
//! The **content hash** ([`sha256_hex`]) is the SHA-256 of [`canonical`]: the same text without the fields'
//! `label`s, because a name shown to people is not part of the graph. A field's `form` (`"values"` or `"flux"`: what
//! its run sends over an interface) is part of it: a plan counts an interface's bytes by it, and what changes a
//! plan must be covered by the hash the plan records. A file without the key means `"values"`. So the hash does not depend on the order in
//! which the graph was built or on the names.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::coupling::{Coupling, CouplingGraph, ExchangeForm, Field, FieldRole, GraphError, Kind, Reach, Solve, Timescale, Unit};
use crate::json::{self, Value};
use crate::rational::Rational;

/// The file format's version.
pub const VERSION: u64 = 1;

fn write_opt_str(out: &mut String, s: &Option<String>) {
    match s {
        Some(s) => json::write_str(out, s),
        None => out.push_str("null"),
    }
}

fn write(g: &CouplingGraph, labels: bool) -> String {
    write_in_pieces(g, labels, &mut |_| {})
}

/// Writes the text; after every row of a list that may be long `written` may take what is there and empty the string. Gives back
/// what is left at the end.
fn write_in_pieces(g: &CouplingGraph, labels: bool, written: &mut dyn FnMut(&mut String)) -> String {
    let mut o = String::new();
    // write! to a String cannot fail
    let _ = write!(o, "{{\"version\":{VERSION},\n\"fields\":[");
    for (i, f) in g.fields().iter().enumerate() {
        o.push_str(if i == 0 { "\n" } else { ",\n" });
        let _ = write!(o, "{{\"id\":{},\"reach\":", f.id);
        match f.reach {
            Reach::Finite { hops } => {
                let _ = write!(o, "{{\"kind\":\"finite\",\"hops\":{hops}}}");
            }
            Reach::Decaying { length } => {
                let _ = write!(o, "{{\"kind\":\"decaying\",\"length\":\"{length}\"}}");
            }
            Reach::Global => o.push_str("{\"kind\":\"global\"}"),
        }
        let _ = write!(o, ",\"solve\":\"{}\",\"conserved\":", f.solve.name());
        write_opt_str(&mut o, &f.conserved);
        let _ = write!(o, ",\"form\":\"{}\",\"role\":\"{}\"", f.form.name(), f.role.name());
        if labels && !f.label.is_empty() {
            o.push_str(",\"label\":");
            json::write_str(&mut o, &f.label);
        }
        o.push('}');
    }
    o.push_str("\n],\n\"units\":[");
    for (i, u) in g.units().iter().enumerate() {
        o.push_str(if i == 0 { "\n" } else { ",\n" });
        let _ = write!(
            o,
            "{{\"id\":{},\"field\":{},\"compute\":{},\"memory\":{},\"rate_hz\":\"{}\",\"pin\":",
            u.id, u.field, u.compute, u.memory, u.rate_hz
        );
        write_opt_str(&mut o, &u.pin);
        match u.pos {
            // {:?} of an f64 is its shortest text that reads back to the same bits, the same on every platform
            Some(p) => {
                let _ = write!(o, ",\"pos\":[{:?},{:?},{:?}]", p[0], p[1], p[2]);
            }
            None => o.push_str(",\"pos\":null"),
        }
        match u.group {
            Some(gr) => {
                let _ = write!(o, ",\"group\":{gr}");
            }
            None => o.push_str(",\"group\":null"),
        }
        o.push_str(",\"sensor\":");
        write_opt_str(&mut o, &u.sensor);
        o.push_str(",\"zone\":");
        write_opt_str(&mut o, &u.zone);
        // only when set: a graph without such units keeps the bytes and the hash it always had
        if u.requires.is_some() {
            o.push_str(",\"requires\":");
            write_opt_str(&mut o, &u.requires);
        }
        o.push('}');
        written(&mut o);
    }
    o.push_str("\n],\n\"couplings\":[");
    for (i, c) in g.couplings().iter().enumerate() {
        o.push_str(if i == 0 { "\n" } else { ",\n" });
        let _ = write!(
            o,
            "{{\"src\":{},\"dst\":{},\"strength\":\"{}\",\"base\":\"{}\",\"factor\":\"{}\",\"timescale_s\":",
            c.src,
            c.dst,
            c.strength(),
            c.base,
            c.factor
        );
        match c.timescale_s {
            Timescale::Seconds(t) => {
                let _ = write!(o, "\"{t}\"");
            }
            Timescale::Inf => o.push_str("\"inf\""),
        }
        let _ = write!(o, ",\"kind\":\"{}\",\"bytes\":{},\"raw\":{},\"span\":{}}}", c.kind.name(), c.bytes, c.raw, c.span);
        written(&mut o);
    }
    // the blocks, only when there are any: a graph without blocks keeps the bytes it always had. The file form
    // says where the weights are; the canonical form (the hash) does not: a path is not part of a model
    if !g.blocks().is_empty() {
        o.push_str("\n],\n\"blocks\":[");
        for (i, b) in g.blocks().iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            o.push_str(&b.text(labels));
        }
    }
    // likewise the weights that several units use
    if !g.shared().is_empty() {
        o.push_str("\n],\n\"shared\":[");
        for (i, w) in g.shared().iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            let _ = write!(o, "{{\"bytes\":{},\"units\":[{}]}}", w.bytes, ranges_text(&w.units));
            written(&mut o);
        }
    }
    // and what the units that hold several values send
    if !g.sends().is_empty() {
        o.push_str("\n],\n\"sends\":[");
        for (i, e) in g.sends().iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            let _ = write!(o, "{{\"src\":{},\"bytes\":{},\"readers\":[{}]", e.src, e.bytes, ranges_text(&e.readers));
            // only when there are any, as every later addition
            if e.passing > 0 {
                let _ = write!(o, ",\"passing\":{}", e.passing);
            }
            if e.returned > 0 {
                let _ = write!(o, ",\"returned\":{}", e.returned);
            }
            o.push('}');
            written(&mut o);
        }
    }
    // and the values that are held only for a time
    if !g.held().is_empty() {
        o.push_str("\n],\n\"held\":[");
        for (i, h) in g.held().iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            let _ = write!(o, "{{\"unit\":{},\"bytes\":{},\"first\":{},\"last\":{}}}", h.unit, h.bytes, h.first, h.last);
            written(&mut o);
        }
    }
    // and what devices' sensors say about the units' places
    if !g.deliveries().is_empty() {
        o.push_str("\n],\n\"deliveries\":[");
        for (i, d) in g.deliveries().iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            let _ = write!(o, "{{\"unit\":{},\"device\":{},\"bytes\":{}}}", d.unit, crate::error::Json::Str(d.device.clone()).to_json(), d.bytes);
            written(&mut o);
        }
    }
    // and a global model that is no unit
    if let Some(r) = g.reduction() {
        let _ = write!(o, "\n],\n\"reduction\":[\n{{\"up\":{},\"down\":{},\"bytes\":{},\"every\":{}}}", r.up, r.down, r.bytes, r.every);
    }
    // and which numbers the model stores
    if !g.weights().is_empty() {
        o.push_str("\n],\n\"weights\":[");
        for (i, w) in g.weights().iter().enumerate() {
            o.push_str(if i == 0 { "\n" } else { ",\n" });
            let _ = write!(o, "{{\"count\":{},\"dtype\":\"{}\",\"sha256\":\"{}\"}}", w.count, w.dtype.name(), w.sha256);
        }
    }
    o.push_str("\n]}\n");
    o
}

fn ranges_text(ranges: &[(u64, u64)]) -> String {
    ranges.iter().map(|&(a, b)| format!("[{a},{b}]")).collect::<Vec<_>>().join(",")
}

/// The `.dcg` text of a graph (with the fields' labels).
pub fn to_text(g: &CouplingGraph) -> String {
    write(g, true)
}

/// [`to_text`] piece by piece, for a graph whose text is not to be held in memory: it is several times the graph.
pub fn text_in_pieces(g: &CouplingGraph, out: &mut dyn FnMut(&str)) {
    pieces(g, true, out);
}

/// Hands the text over in pieces of about 64 KiB.
fn pieces(g: &CouplingGraph, labels: bool, out: &mut dyn FnMut(&str)) {
    let rest = write_in_pieces(g, labels, &mut |o| {
        if o.len() >= 1 << 16 {
            out(o);
            o.clear();
        }
    });
    out(&rest);
}

/// The canonical bytes of a graph's content: [`to_text`] without labels.
pub fn canonical(g: &CouplingGraph) -> String {
    write(g, false)
}

/// The content hash: SHA-256 of [`canonical`], as 64 hexadecimal digits.
pub fn sha256_hex(g: &CouplingGraph) -> String {
    let mut hash = crate::sha256::Sha256::new();
    pieces(g, false, &mut |text| hash.update(text.as_bytes()));
    hash.finish_hex()
}

fn bad<T>(place: &str, reason: impl Into<String>) -> Result<T, GraphError> {
    Err(GraphError::new(place, reason))
}

/// The members of an object, after checking that every key is one of `known`.
fn members<'a>(v: &'a Value, place: &str, known: &[&str]) -> Result<&'a [(String, Value)], GraphError> {
    let Value::Obj(m) = v else { return bad(place, "expected an object") };
    for (k, _) in m {
        if !known.contains(&k.as_str()) {
            return bad(place, format!("unknown key \"{k}\""));
        }
    }
    Ok(m)
}

fn need<'a>(v: &'a Value, place: &str, key: &str) -> Result<&'a Value, GraphError> {
    match v.get(key) {
        Some(x) => Ok(x),
        None => bad(place, format!("the key \"{key}\" is missing")),
    }
}

fn int(v: &Value, place: &str, key: &str) -> Result<u64, GraphError> {
    match need(v, place, key)?.as_u64() {
        Some(n) => Ok(n),
        None => bad(place, format!("\"{key}\" must be a whole number that fits in 64 bits")),
    }
}

fn rational_of(x: &Value, place: &str, key: &str) -> Result<Rational, GraphError> {
    let r = match x {
        Value::Str(s) => Rational::parse(s),
        Value::Num(s) => Rational::parse(s),
        _ => None,
    };
    match r {
        Some(r) => Ok(r),
        None => bad(place, format!("\"{key}\" must be a non-negative exact number: \"n/d\" or a decimal")),
    }
}

fn opt_str(v: &Value, place: &str, key: &str) -> Result<Option<String>, GraphError> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Str(s)) => Ok(Some(s.clone())),
        Some(_) => bad(place, format!("\"{key}\" must be a string or null")),
    }
}

fn field_of(v: &Value, i: usize) -> Result<Field, GraphError> {
    let place = format!("fields[{i}]");
    members(v, &place, &["id", "reach", "solve", "conserved", "label", "form", "role"])?;
    let id = int(v, &place, "id")?;
    let Ok(id) = u32::try_from(id) else { return bad(&place, "\"id\" must fit in 32 bits") };
    let rv = need(v, &place, "reach")?;
    let rplace = format!("{place}.reach");
    let reach = match rv.get("kind").and_then(Value::as_str) {
        Some("finite") => {
            members(rv, &rplace, &["kind", "hops"])?;
            match u32::try_from(int(rv, &rplace, "hops")?) {
                Ok(hops) => Reach::Finite { hops },
                Err(_) => return bad(&rplace, "\"hops\" must fit in 32 bits"),
            }
        }
        Some("decaying") => {
            members(rv, &rplace, &["kind", "length"])?;
            Reach::Decaying { length: rational_of(need(rv, &rplace, "length")?, &rplace, "length")? }
        }
        Some("global") => {
            members(rv, &rplace, &["kind"])?;
            Reach::Global
        }
        _ => return bad(&rplace, "\"kind\" must be \"finite\", \"decaying\" or \"global\""),
    };
    let solve = match v.get("solve") {
        None => Solve::Explicit,
        Some(s) => match s.as_str().and_then(Solve::from_name) {
            Some(s) => s,
            None => return bad(&place, "\"solve\" must be \"explicit\" or \"iterative\""),
        },
    };
    let form = match v.get("form") {
        None => ExchangeForm::Values,
        Some(s) => match s.as_str().and_then(ExchangeForm::from_name) {
            Some(f) => f,
            None => return bad(&place, "\"form\" must be \"values\" or \"flux\""),
        },
    };
    let role = match v.get("role") {
        None => FieldRole::Local,
        Some(s) => match s.as_str().and_then(FieldRole::from_name) {
            Some(r) => r,
            None => return bad(&place, "\"role\" must be \"local\" or \"global\""),
        },
    };
    Ok(Field { id, reach, solve, conserved: opt_str(v, &place, "conserved")?, label: opt_str(v, &place, "label")?.unwrap_or_default(), form, role })
}

fn unit_of(v: &Value, i: usize) -> Result<Unit, GraphError> {
    let place = format!("units[{i}]");
    members(v, &place, &["id", "field", "compute", "memory", "rate_hz", "pin", "pos", "group", "sensor", "zone", "requires"])?;
    let Ok(field) = u32::try_from(int(v, &place, "field")?) else { return bad(&place, "\"field\" must fit in 32 bits") };
    let pos = match v.get("pos") {
        None | Some(Value::Null) => None,
        Some(Value::Arr(a)) if a.len() == 3 => {
            let mut p = [0.0f64; 3];
            for (k, x) in a.iter().enumerate() {
                let Value::Num(s) = x else { return bad(&place, "\"pos\" must be three numbers") };
                match s.parse::<f64>() {
                    Ok(f) if f.is_finite() => p[k] = f,
                    _ => return bad(&place, "\"pos\" must be three finite numbers"),
                }
            }
            Some(p)
        }
        Some(_) => return bad(&place, "\"pos\" must be three numbers or null"),
    };
    let group = match v.get("group") {
        None | Some(Value::Null) => None,
        Some(_) => Some(int(v, &place, "group")?),
    };
    Ok(Unit {
        id: int(v, &place, "id")?,
        field,
        compute: int(v, &place, "compute")?,
        memory: int(v, &place, "memory")?,
        rate_hz: rational_of(need(v, &place, "rate_hz")?, &place, "rate_hz")?,
        pin: opt_str(v, &place, "pin")?,
        pos,
        group,
        sensor: opt_str(v, &place, "sensor")?,
        zone: opt_str(v, &place, "zone")?,
        requires: opt_str(v, &place, "requires")?,
    })
}

fn coupling_of(v: &Value, i: usize) -> Result<Coupling, GraphError> {
    let place = format!("couplings[{i}]");
    members(v, &place, &["src", "dst", "strength", "base", "factor", "timescale_s", "kind", "bytes", "raw", "span"])?;
    let get = |key: &str| v.get(key).map(|x| rational_of(x, &place, key)).transpose();
    let (strength, base, factor) = (get("strength")?, get("base")?, get("factor")?);
    let (base, factor) = match (strength, base, factor) {
        (Some(s), None, None) => (s, Rational::ONE),
        (s, Some(b), f) => {
            let f = f.unwrap_or(Rational::ONE);
            if s.is_some() && b.checked_mul(f) != s {
                return bad(&place, "\"strength\" is not \"base\" times \"factor\"");
            }
            (b, f)
        }
        (Some(_), None, Some(_)) => return bad(&place, "\"factor\" needs \"base\""),
        (None, None, _) => return bad(&place, "the key \"strength\" is missing"),
    };
    let tv = need(v, &place, "timescale_s")?;
    let timescale_s = if tv.as_str() == Some("inf") { Timescale::Inf } else { Timescale::Seconds(rational_of(tv, &place, "timescale_s")?) };
    let Some(kind) = need(v, &place, "kind")?.as_str().and_then(Kind::from_name) else {
        return bad(&place, "\"kind\" must be \"flux\", \"constraint\" or \"info\"");
    };
    let raw = match v.get("raw") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return bad(&place, "\"raw\" must be true or false"),
    };
    let span = match v.get("span") {
        None => 1,
        Some(_) => match u32::try_from(int(v, &place, "span")?) {
            Ok(s) => s,
            Err(_) => return bad(&place, "\"span\" must fit in 32 bits"),
        },
    };
    Ok(Coupling { src: int(v, &place, "src")?, dst: int(v, &place, "dst")?, base, factor, timescale_s, kind, bytes: int(v, &place, "bytes")?, raw, span })
}

fn block_of(v: &Value, i: usize) -> Result<crate::blocks::Block, GraphError> {
    use crate::blocks::{Block, WeightRef};
    let place = format!("blocks[{i}]");
    members(v, &place, &["src", "dst", "kind", "bytes", "timescale_s", "weights", "row_abs_sum", "conv", "nonzero"])?;
    let pair = |key: &str| -> Result<(u64, u64), GraphError> {
        match need(v, &place, key)?.as_arr() {
            Some([a, b]) => match (a.as_u64(), b.as_u64()) {
                (Some(a), Some(b)) => Ok((a, b)),
                _ => bad(&place, format!("\"{key}\" must be [first unit, count]")),
            },
            _ => bad(&place, format!("\"{key}\" must be [first unit, count]")),
        }
    };
    let ((src_first, src_count), (dst_first, dst_count)) = (pair("src")?, pair("dst")?);
    let Some(kind) = need(v, &place, "kind")?.as_str().and_then(Kind::from_name) else {
        return bad(&place, "\"kind\" must be \"flux\", \"constraint\" or \"info\"");
    };
    let tv = need(v, &place, "timescale_s")?;
    let timescale_s = if tv.as_str() == Some("inf") { Timescale::Inf } else { Timescale::Seconds(rational_of(tv, &place, "timescale_s")?) };
    let w = need(v, &place, "weights")?;
    let wplace = format!("{place}.weights");
    members(w, &wplace, &["file", "offset", "shape", "dtype", "sha256"])?;
    let shape = match need(w, &wplace, "shape")?.as_arr() {
        Some([a, b]) => match (a.as_u64(), b.as_u64()) {
            (Some(a), Some(b)) => [a, b],
            _ => return bad(&wplace, "\"shape\" must be [receiving units, sending units]"),
        },
        _ => return bad(&wplace, "\"shape\" must be [receiving units, sending units]"),
    };
    let dtype = match need(w, &wplace, "dtype")?.as_str() {
        Some("f32") => crate::num::Format::F32,
        Some("f64") => crate::num::Format::F64,
        _ => return bad(&wplace, "\"dtype\" must be \"f32\" or \"f64\""),
    };
    let sha256 = match need(w, &wplace, "sha256")?.as_str() {
        Some(s) if s.len() == 64 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) => s.into(),
        _ => return bad(&wplace, "\"sha256\" must be 64 hexadecimal digits in lower case"),
    };
    let file = opt_str(w, &wplace, "file")?.unwrap_or_default();
    let offset = if w.get("offset").is_some() { int(w, &wplace, "offset")? } else { 0 };
    let Some(sums) = need(v, &place, "row_abs_sum")?.as_arr() else {
        return bad(&place, "\"row_abs_sum\" must be a list");
    };
    let row_abs_sum = sums.iter().map(|x| rational_of(x, &place, "row_abs_sum")).collect::<Result<Vec<_>, _>>()?;
    // a convolution's window: whole numbers, and a list per dimension
    let conv = match v.get("conv") {
        None => None,
        Some(c) => {
            let cplace = format!("{place}.conv");
            members(c, &cplace, &["in_channels", "out_channels", "group", "in_spatial", "out_spatial", "kernel", "strides", "pads", "dilations"])?;
            let numbers = |key: &str| -> Result<Vec<u64>, GraphError> {
                match need(c, &cplace, key)?.as_arr().map(|a| a.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>()) {
                    Some(Some(list)) => Ok(list),
                    _ => bad(&cplace, format!("\"{key}\" must be a list of whole numbers")),
                }
            };
            Some(crate::blocks::ConvWindow {
                in_channels: int(c, &cplace, "in_channels")?,
                out_channels: int(c, &cplace, "out_channels")?,
                group: int(c, &cplace, "group")?,
                in_spatial: numbers("in_spatial")?,
                out_spatial: numbers("out_spatial")?,
                kernel: numbers("kernel")?,
                strides: numbers("strides")?,
                pads: numbers("pads")?,
                dilations: numbers("dilations")?,
            })
        }
    };
    // which weights are not zero, when the others have no coupling
    let nonzero = match v.get("nonzero") {
        None => None,
        Some(m) => {
            let mplace = format!("{place}.nonzero");
            members(m, &mplace, &["count", "marks"])?;
            let marks = need(m, &mplace, "marks")?.as_str().and_then(|t| crate::blocks::WeightMarks::parse(shape[0], shape[1], t));
            match marks {
                Some(marks) if marks.count() == int(m, &mplace, "count")? => Some(marks),
                _ => return bad(&mplace, "\"marks\" must be 16 hexadecimal digits per 64 columns, row by row, for the weights' shape, with \"count\" bits set"),
            }
        }
    };
    Ok(Block { src_first, src_count, dst_first, dst_count, kind, bytes: int(v, &place, "bytes")?, timescale_s, weights: WeightRef { file, offset, shape, dtype, sha256 }, row_abs_sum, conv, nonzero })
}

fn ranges_in(v: &Value, place: &str, key: &str) -> Result<Vec<(u64, u64)>, GraphError> {
    let expected = "expected a list of ranges [first, last]";
    let Some(ranges) = need(v, place, key)?.as_arr() else {
        return bad(&format!("{place}.{key}"), expected);
    };
    let mut out = Vec::with_capacity(ranges.len());
    for r in ranges {
        match r.as_arr().map(|a| a.iter().map(|x| x.as_u64()).collect::<Vec<_>>()).as_deref() {
            Some([Some(a), Some(b)]) => out.push((*a, *b)),
            _ => return bad(&format!("{place}.{key}"), expected),
        }
    }
    Ok(out)
}

fn shared_of(v: &Value, i: usize) -> Result<crate::coupling::SharedWeights, GraphError> {
    let place = format!("shared[{i}]");
    members(v, &place, &["bytes", "units"])?;
    Ok(crate::coupling::SharedWeights { bytes: int(v, &place, "bytes")?, units: ranges_in(v, &place, "units")? })
}

fn sends_of(v: &Value, i: usize) -> Result<crate::coupling::Sends, GraphError> {
    let place = format!("sends[{i}]");
    members(v, &place, &["src", "bytes", "readers", "passing", "returned"])?;
    let passing = if v.get("passing").is_some() { int(v, &place, "passing")? } else { 0 };
    let returned = if v.get("returned").is_some() { int(v, &place, "returned")? } else { 0 };
    Ok(crate::coupling::Sends { src: int(v, &place, "src")?, bytes: int(v, &place, "bytes")?, readers: ranges_in(v, &place, "readers")?, passing, returned })
}

fn held_of(v: &Value, i: usize) -> Result<crate::coupling::Held, GraphError> {
    let place = format!("held[{i}]");
    members(v, &place, &["unit", "bytes", "first", "last"])?;
    let position = |key: &str| u32::try_from(int(v, &place, key)?).or_else(|_| bad(&place, format!("\"{key}\" must fit in 32 bits")));
    Ok(crate::coupling::Held { unit: int(v, &place, "unit")?, bytes: int(v, &place, "bytes")?, first: position("first")?, last: position("last")? })
}

fn reduction_of(v: &Value, i: usize) -> Result<crate::coupling::Reduction, GraphError> {
    let place = format!("reduction[{i}]");
    members(v, &place, &["up", "down", "bytes", "every"])?;
    if i > 0 {
        return bad(&place, "there is one global model");
    }
    Ok(crate::coupling::Reduction { up: int(v, &place, "up")?, down: int(v, &place, "down")?, bytes: int(v, &place, "bytes")?, every: int(v, &place, "every")? })
}

fn delivery_of(v: &Value, i: usize) -> Result<crate::coupling::Delivery, GraphError> {
    let place = format!("deliveries[{i}]");
    members(v, &place, &["unit", "device", "bytes"])?;
    let device = opt_str(v, &place, "device")?.unwrap_or_default();
    Ok(crate::coupling::Delivery { unit: int(v, &place, "unit")?, device, bytes: int(v, &place, "bytes")? })
}

fn weights_of(v: &Value, i: usize) -> Result<crate::coupling::StoredNumbers, GraphError> {
    let place = format!("weights[{i}]");
    members(v, &place, &["count", "dtype", "sha256"])?;
    let dtype = match need(v, &place, "dtype")?.as_str() {
        Some("f32") => crate::num::Format::F32,
        Some("f64") => crate::num::Format::F64,
        _ => return bad(&place, "\"dtype\" must be \"f32\" or \"f64\""),
    };
    Ok(crate::coupling::StoredNumbers { count: int(v, &place, "count")?, dtype, sha256: opt_str(v, &place, "sha256")?.unwrap_or_default() })
}

/// Reads a `.dcg` text. Every failure is an `E_BAD_INPUT` with the place and the reason.
pub fn from_text(text: &str) -> Result<CouplingGraph, GraphError> {
    let v = match json::parse(text) {
        Ok(v) => v,
        Err(e) => return bad(&format!("line {}", e.line), e.reason),
    };
    members(&v, "the graph", &["version", "fields", "units", "couplings", "blocks", "shared", "sends", "held", "deliveries", "reduction", "weights"])?;
    let version = int(&v, "the graph", "version")?;
    if version != VERSION {
        return bad("version", format!("version {version} is not supported (this reader reads version {VERSION})"));
    }
    let list = |key: &str| match need(&v, "the graph", key)?.as_arr() {
        Some(a) => Ok(a),
        None => bad(key, "expected a list"),
    };
    let fields = list("fields")?.iter().enumerate().map(|(i, x)| field_of(x, i)).collect::<Result<Vec<_>, _>>()?;
    let units = list("units")?.iter().enumerate().map(|(i, x)| unit_of(x, i)).collect::<Result<Vec<_>, _>>()?;
    let couplings = list("couplings")?.iter().enumerate().map(|(i, x)| coupling_of(x, i)).collect::<Result<Vec<_>, _>>()?;
    let g = if v.get("blocks").is_none() {
        CouplingGraph::new(fields, units, couplings)?
    } else {
        let blocks = list("blocks")?.iter().enumerate().map(|(i, x)| block_of(x, i)).collect::<Result<Vec<_>, _>>()?;
        CouplingGraph::with_blocks(fields, units, couplings, blocks)?
    };
    let mut g = g;
    if v.get("shared").is_some() {
        g = g.with_shared(list("shared")?.iter().enumerate().map(|(i, x)| shared_of(x, i)).collect::<Result<Vec<_>, _>>()?)?;
    }
    if v.get("sends").is_some() {
        g = g.with_sends(list("sends")?.iter().enumerate().map(|(i, x)| sends_of(x, i)).collect::<Result<Vec<_>, _>>()?)?;
    }
    if v.get("held").is_some() {
        g = g.with_held(list("held")?.iter().enumerate().map(|(i, x)| held_of(x, i)).collect::<Result<Vec<_>, _>>()?)?;
    }
    if v.get("deliveries").is_some() {
        g = g.with_deliveries(list("deliveries")?.iter().enumerate().map(|(i, x)| delivery_of(x, i)).collect::<Result<Vec<_>, _>>()?)?;
    }
    if v.get("reduction").is_some() {
        let rows = list("reduction")?.iter().enumerate().map(|(i, x)| reduction_of(x, i)).collect::<Result<Vec<_>, _>>()?;
        g = g.with_reduction(rows.first().copied())?;
    }
    if v.get("weights").is_some() {
        g = g.with_weights(list("weights")?.iter().enumerate().map(|(i, x)| weights_of(x, i)).collect::<Result<Vec<_>, _>>()?)?;
    }
    Ok(g)
}

/// The top level of a `.dcg` text read piece by piece: a large graph's file has gigabytes, and ten times that as a
/// tree of JSON values.
#[cfg(feature = "std")]
struct TopLevel<R> {
    from: R,
    piece: Vec<u8>,
    /// What of `piece` is read and not taken yet.
    left: core::ops::Range<usize>,
}

#[cfg(feature = "std")]
impl<R: std::io::Read> TopLevel<R> {
    fn next(&mut self) -> Option<u8> {
        if self.left.is_empty() {
            self.left = 0..self.from.read(&mut self.piece).ok()?;
        }
        self.left.next().map(|at| self.piece[at])
    }

    /// The next character that is not white space.
    fn mark(&mut self) -> Option<u8> {
        loop {
            match self.next()? {
                b' ' | b'\n' | b'\r' | b'\t' => {}
                c => return Some(c),
            }
        }
    }

    /// The value that starts with `first`, and the character after it that is not white space.
    fn value(&mut self, first: u8, text: &mut Vec<u8>) -> Option<(Value, u8)> {
        text.clear();
        let (mut c, mut depth, mut quoted) = (first, 0usize, false);
        loop {
            match c {
                b'\\' if quoted => {
                    text.push(c);
                    c = self.next()?;
                }
                b'"' => quoted = !quoted,
                _ if quoted => {}
                b'[' | b'{' => depth += 1,
                b',' | b':' | b']' | b'}' if depth == 0 => break,
                b']' | b'}' => depth -= 1,
                _ => {}
            }
            text.push(c);
            c = self.next()?;
        }
        Some((json::parse(core::str::from_utf8(text).ok()?).ok()?, c))
    }
}

/// [`from_text`] of a text read piece by piece, every row turned into its part of the graph as it comes. `None` for a
/// text with anything wrong in it: what, [`from_text`] says.
#[cfg(feature = "std")]
fn from_pieces(from: impl std::io::Read) -> Option<CouplingGraph> {
    let mut r = TopLevel { from, piece: alloc::vec![0; 1 << 16], left: 0..0 };
    let mut text = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let (mut fields, mut units, mut couplings) = (Vec::new(), Vec::new(), crate::pair_list::Collector::after(Default::default(), 0));
    let mut reduction = None;
    let (mut blocks, mut shared, mut sends, mut held, mut deliveries, mut weights) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    if r.mark()? != b'{' {
        return None;
    }
    loop {
        let quote = r.mark()?;
        let (Value::Str(key), b':') = r.value(quote, &mut text)? else { return None };
        if seen.contains(&key) {
            return None;
        }
        let first = r.mark()?;
        let after = if key == "version" {
            let (version, after) = r.value(first, &mut text)?;
            if version.as_u64() != Some(VERSION) {
                return None;
            }
            after
        } else {
            if first != b'[' {
                return None;
            }
            let mut c = r.mark()?;
            let mut i = 0;
            while c != b']' {
                let (row, after) = r.value(c, &mut text)?;
                match key.as_str() {
                    "fields" => fields.push(field_of(&row, i).ok()?),
                    "units" => units.push(unit_of(&row, i).ok()?),
                    "couplings" => {
                        let row = coupling_of(&row, i).ok()?;
                        if row.src.max(row.dst) > u64::from(u32::MAX) {
                            return None;
                        }
                        couplings.push(row);
                    }
                    "blocks" => blocks.push(block_of(&row, i).ok()?),
                    "shared" => shared.push(shared_of(&row, i).ok()?),
                    "sends" => sends.push(sends_of(&row, i).ok()?),
                    "held" => held.push(held_of(&row, i).ok()?),
                    "deliveries" => deliveries.push(delivery_of(&row, i).ok()?),
                    "reduction" => reduction = Some(reduction_of(&row, i).ok()?),
                    "weights" => weights.push(weights_of(&row, i).ok()?),
                    _ => return None,
                }
                i += 1;
                c = match after {
                    b',' => match r.mark()? {
                        // a comma with nothing after it
                        b']' => return None,
                        c => c,
                    },
                    b']' => b']',
                    _ => return None,
                };
            }
            r.mark()?
        };
        seen.push(key);
        match after {
            b',' => {}
            b'}' => break,
            _ => return None,
        }
    }
    // nothing after it, and nothing left out
    if r.mark().is_some() || !["version", "fields", "units", "couplings"].iter().all(|k| seen.iter().any(|s| s == k)) {
        return None;
    }
    let couplings = couplings.finish();
    let g = if blocks.is_empty() { CouplingGraph::from_list(fields, units, couplings) } else { CouplingGraph::with_blocks(fields, units, couplings.to_vec(), blocks) };
    g.and_then(|g| g.with_shared(shared)).and_then(|g| g.with_sends(sends)).and_then(|g| g.with_held(held)).and_then(|g| g.with_deliveries(deliveries)).and_then(|g| g.with_reduction(reduction)).and_then(|g| g.with_weights(weights)).ok()
}

/// Whether the file holds [`to_text`] of `g`, byte for byte. Nothing of it is kept: a graph that is there already need not
/// be read a second time to be compared.
#[cfg(feature = "std")]
pub(crate) fn file_is(path: &std::path::Path, g: &CouplingGraph) -> bool {
    use std::io::Read;
    let Ok(file) = std::fs::File::open(path) else { return false };
    let mut file = std::io::BufReader::new(file);
    let (mut same, mut there) = (true, Vec::new());
    text_in_pieces(g, &mut |text| {
        if same {
            there.resize(text.len(), 0);
            same = file.read_exact(&mut there).is_ok() && there == text.as_bytes();
        }
    });
    // and nothing after it
    same && matches!(file.read(&mut [0]), Ok(0))
}

/// Reads a `.dcg` file (`--from-graph`). A file that cannot be read is an `E_BAD_INPUT` too. The file is read piece by
/// piece; a file with an error is read again as one text, which names the place.
#[cfg(feature = "std")]
pub fn read_file(path: &std::path::Path) -> Result<CouplingGraph, GraphError> {
    if let Some(g) = std::fs::File::open(path).ok().and_then(from_pieces) {
        return Ok(g);
    }
    match std::fs::read_to_string(path) {
        Ok(text) => from_text(&text),
        Err(e) => bad(&format!("{}", path.display()), format!("cannot read the file: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn r(n: u128, d: u128) -> Rational {
        Rational::new(n, d).unwrap()
    }

    fn sample() -> (Vec<Field>, Vec<Unit>, Vec<Coupling>) {
        let mut heat = Field::new(0, Reach::Finite { hops: 1 });
        heat.conserved = Some("heat".into());
        heat.label = "temperature \"T\"".into();
        heat.form = ExchangeForm::Flux;
        let mut p = Field::new(1, Reach::Global);
        p.solve = Solve::Iterative;
        p.role = FieldRole::Global;
        let d = Field::new(2, Reach::Decaying { length: r(7, 2) });
        let mut units: Vec<Unit> = (0..4).map(|i| Unit::new(i, (i / 2) as u32, 6 + i, 8, r(1000, 1))).collect();
        units[0].pin = Some("mcu-0".into());
        units[0].sensor = Some("distance".into());
        units[0].zone = Some("room-a".into());
        units[1].pos = Some([0.05, -0.0, 1.0e-7]);
        units[2].group = Some(3);
        units[3].group = Some(3);
        units.push(Unit::new(4, 2, 1, 1, r(1, 3)));
        let mut c = vec![
            Coupling::new(0, 1, r(1, 5), Timescale::Seconds(r(1, 200)), Kind::Flux, 8),
            Coupling::new(1, 0, r(1, 5), Timescale::Seconds(r(1, 200)), Kind::Flux, 8),
            Coupling::new(2, 3, Rational::ONE, Timescale::Inf, Kind::Constraint, 4),
            Coupling::new(1, 2, r(1, 3), Timescale::Inf, Kind::Info, 8),
        ];
        c[0].factor = r(1, 2);
        c[0].raw = true;
        c[3].span = 2;
        (vec![heat, p, d], units, c)
    }

    /// Read piece by piece a text gives the graph the whole text gives, however it is written, and nothing where the
    /// whole text is refused.
    #[test]
    fn a_text_read_in_pieces_is_the_text_read_whole() {
        // hands out a few bytes at a time
        struct Slow<'a>(&'a [u8]);
        impl std::io::Read for Slow<'_> {
            fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
                let n = self.0.len().min(7).min(out.len());
                out[..n].copy_from_slice(&self.0[..n]);
                self.0 = &self.0[n..];
                Ok(n)
            }
        }
        let (f, u, c) = sample();
        let g = CouplingGraph::new(f, u, c)
            .and_then(|g| g.with_shared(vec![crate::coupling::SharedWeights::of_units(12, [0, 1, 3])]))
            .and_then(|g| g.with_held(vec![crate::coupling::Held { unit: 2, bytes: 5, first: 0, last: 3 }]))
            .and_then(|g| g.with_deliveries(vec![crate::coupling::Delivery { unit: 1, device: "a \"b\"".into(), bytes: 6 }]))
            .and_then(|g| g.with_weights(vec![crate::coupling::StoredNumbers { count: 3, dtype: crate::num::Format::F32, sha256: "0a".repeat(32) }]))
            .unwrap();
        let text = to_text(&g);
        let both = |text: &str| (from_pieces(Slow(text.as_bytes())), from_text(text).ok());
        assert_eq!(both(&text), (Some(g.clone()), Some(g.clone())));
        // (a graph with a global model that is no unit has no field of that role)
        let units = (0..2).map(|i| crate::coupling::Unit::new(i, 0, 1, 4, crate::rational::Rational::ONE)).collect();
        let other = CouplingGraph::new(vec![crate::coupling::Field::new(0, crate::coupling::Reach::Finite { hops: 1 })], units, vec![])
            .and_then(|g| g.with_reduction(Some(crate::coupling::Reduction { up: 3, down: 2, bytes: 4, every: 5 })))
            .unwrap();
        assert_eq!(both(&to_text(&other)), (Some(other.clone()), Some(other.clone())));
        assert_eq!(both(&to_text(&other).replace("\"up\":3", "\"up\":0")), (None, None));
        // white space anywhere, and a name with every sign that has a meaning outside a string
        let spaced = text.replace(',', " ,\n\t").replace(':', " : ").replace('[', "[ ").replace("temperature", "a \\\\ ]}, [{ \\\"");
        let (pieces, whole) = both(&spaced);
        assert!(pieces.is_some() && pieces == whole && pieces != Some(g.clone()));
        // every text that is cut off, and texts with one sign changed: both refuse them, or both read the same
        let mut refused = 0;
        for at in 0..text.trim_end().len() {
            let mut cut = String::from(&text[..at]);
            assert_eq!(both(&cut), (None, None), "cut at {at}");
            for sign in [",", "]", "}", "\"", "x", "7"] {
                cut.truncate(at);
                cut += sign;
                cut += &text[at + 1..];
                let (pieces, whole) = both(&cut);
                assert_eq!(pieces, whole, "{sign} at {at}");
                refused += usize::from(whole.is_none());
            }
        }
        assert!(refused > text.len());
        for (from, to) in [("\"units\"", "\"fields\""), ("\"version\":1", "\"version\":2"), ("\"shared\"", "\"other\"")] {
            assert!(text.contains(from));
            assert_eq!(both(&text.replace(from, to)), (None, None));
        }
        assert_eq!(both(&(text.clone() + "x")), (None, None));
        // and a file is compared with a graph byte for byte
        let path = std::env::temp_dir().join(format!("dyne-dcg-{}.dcg", std::process::id()));
        for (there, same) in [(text.clone(), true), (text.clone() + "\n", false), (text[..text.len() - 1].into(), false), (text.replacen("\"hops\":1", "\"hops\":2", 1), false)] {
            std::fs::write(&path, there).unwrap();
            assert_eq!(file_is(&path, &g), same);
        }
        std::fs::remove_file(&path).unwrap();
        assert!(!file_is(&path, &g));
    }

    #[test]
    fn round_trip_is_byte_identical() {
        let (f, u, c) = sample();
        let g = CouplingGraph::new(f, u, c).unwrap();
        let text = to_text(&g);
        let back = from_text(&text).unwrap();
        assert_eq!(back, g);
        assert_eq!(to_text(&back), text);
        assert_eq!(canonical(&back), canonical(&g));
        assert!(text.contains("\"strength\":\"1/10\",\"base\":\"1/5\",\"factor\":\"1/2\""));
        assert!(text.contains("\"pos\":[0.05,-0.0,1e-7]"));
        assert!(text.contains("\"zone\":\"room-a\"") && text.contains("\"role\":\"global\""));
        assert_eq!((back.zones(), back.global_fields()), (vec![(0, "room-a")], vec![1]));
    }

    #[test]
    fn hash_ignores_registration_order_and_labels() {
        let (f, u, c) = sample();
        let g = CouplingGraph::new(f.clone(), u.clone(), c.clone()).unwrap();
        let (mut f2, mut u2, mut c2) = (f, u, c);
        f2.reverse();
        u2.reverse();
        c2.rotate_left(2);
        f2[0].label = "another name".into();
        let g2 = CouplingGraph::new(f2, u2, c2).unwrap();
        assert_eq!(sha256_hex(&g), sha256_hex(&g2));
        assert_ne!(to_text(&g), to_text(&g2));
        assert!(!canonical(&g).contains("label"));
        assert!(canonical(&g).contains("\"form\":\"flux\"") && canonical(&g).contains("\"form\":\"values\""));
    }

    #[test]
    fn damaged_text_is_an_error_never_a_panic() {
        let (f, u, c) = sample();
        let text = to_text(&CouplingGraph::new(f, u, c).unwrap());
        // cut anywhere
        for end in 0..text.len() - 2 {
            if text.is_char_boundary(end) {
                assert_eq!(from_text(&text[..end]).unwrap_err().code, "E_BAD_INPUT");
            }
        }
        // one character replaced anywhere: read or refused, and what is read writes back canonically
        for (i, _) in text.char_indices().step_by(3) {
            for repl in ["0", "\"", "}", "-", "x"] {
                let mut t = String::from(&text[..i]);
                t.push_str(repl);
                t.push_str(&text[i + text[i..].chars().next().unwrap().len_utf8()..]);
                if let Ok(g) = from_text(&t) {
                    assert_eq!(to_text(&from_text(&to_text(&g)).unwrap()), to_text(&g));
                }
            }
        }
    }

    #[test]
    fn hash_sees_every_attribute() {
        let (f, u, c) = sample();
        let h = sha256_hex(&CouplingGraph::new(f.clone(), u.clone(), c.clone()).unwrap());
        let mut c2 = c.clone();
        c2[1].bytes = 4;
        assert_ne!(h, sha256_hex(&CouplingGraph::new(f.clone(), u.clone(), c2).unwrap()));
        let mut u2 = u.clone();
        u2[4].memory = 2;
        assert_ne!(h, sha256_hex(&CouplingGraph::new(f.clone(), u2, c.clone()).unwrap()));
        let mut f3 = f.clone();
        f3[0].form = ExchangeForm::Values;
        assert_ne!(h, sha256_hex(&CouplingGraph::new(f3, u.clone(), c.clone()).unwrap()));
        let mut f2 = f;
        f2[1].reach = Reach::Finite { hops: 1 };
        assert_ne!(h, sha256_hex(&CouplingGraph::new(f2, u, c).unwrap()));
    }

    #[test]
    fn the_reader_is_forgiving_about_form_and_strict_about_content() {
        let text = r#"{
            "couplings": [ {"dst": 0, "src": 1, "strength": 0.2, "timescale_s": "inf", "kind": "info", "bytes": 8} ],
            "units": [ {"id": 1, "field": 0, "compute": 1, "memory": 8, "rate_hz": 1000},
                       {"id": 0, "field": 0, "compute": 1, "memory": 8, "rate_hz": "1000/1"} ],
            "fields": [ {"id": 0, "reach": {"kind": "finite", "hops": 1}} ],
            "version": 1 }"#;
        let g = from_text(text).unwrap();
        assert_eq!(g.coupling(1, 0).unwrap().strength(), r(1, 5));
        assert_eq!(g.coupling(1, 0).unwrap().span, 1);
        // the same graph, written canonically, reads back to the same hash
        assert_eq!(sha256_hex(&from_text(&to_text(&g)).unwrap()), sha256_hex(&g));

        let e = from_text(&text.replace("\"bytes\": 8", "\"bytes\": 8, \"colour\": 1")).unwrap_err();
        assert_eq!((e.code, e.place.as_str()), ("E_BAD_INPUT", "couplings[0]"));
        assert!(from_text(&text.replace("\"version\": 1", "\"version\": 2")).is_err());
        assert!(from_text(&text.replace("0.2", "-0.2")).is_err());
        assert!(from_text(&text.replace("\"strength\": 0.2", "\"strength\": 0.2, \"base\": 0.3")).is_err());
        assert!(from_text(&text.replace("\"kind\": \"info\"", "\"kind\": \"heat\"")).is_err());
        assert!(from_text(&text.replace("\"id\": 1", "\"id\": 2")).is_err());
        assert!(from_text("{").unwrap_err().place.starts_with("line "));
    }

    #[test]
    fn weights_that_several_units_use_are_written_read_and_hashed_only_when_there_are_any() {
        use crate::coupling::{Coupling, Field, Kind, Reach, SharedWeights, Timescale, Unit};
        use crate::rational::Rational;
        let units = (0..6).map(|u| Unit::new(u, 0, 1, 8, Rational::ONE)).collect::<Vec<_>>();
        let plain = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, vec![Coupling::new(0, 5, Rational::ONE, Timescale::Inf, Kind::Info, 8)]).unwrap();
        let text = to_text(&plain);
        assert!(!text.contains("shared"));
        assert_eq!(to_text(&plain.clone().with_shared(Vec::new()).unwrap()), text);
        let w = SharedWeights::of_units(100, [1, 2, 3, 5]);
        assert_eq!(w.units, [(1, 3), (5, 5)]);
        let small = SharedWeights { bytes: 7, units: vec![(0, 0)] };
        let g = plain.clone().with_shared(vec![w.clone(), small.clone()]).unwrap();
        assert_eq!(g.shared(), [small.clone(), w.clone()]);
        assert!(to_text(&g).ends_with("\"shared\":[\n{\"bytes\":7,\"units\":[[0,0]]},\n{\"bytes\":100,\"units\":[[1,3],[5,5]]}\n]}\n"), "{}", to_text(&g));
        assert_eq!(from_text(&to_text(&g)).unwrap(), g);
        // part of the content, whatever order it is given in
        assert_ne!(sha256_hex(&g), sha256_hex(&plain));
        assert_eq!(sha256_hex(&g), sha256_hex(&plain.clone().with_shared(vec![small, w]).unwrap()));
        assert_eq!(g.stripped().shared(), g.shared());
        for wrong in [(0, vec![(0, 1)]), (8, vec![]), (8, vec![(2, 1)]), (8, vec![(4, 6)]), (8, vec![(0, 1), (2, 3)]), (8, vec![(3, 3), (0, 1)])] {
            assert!(plain.clone().with_shared(vec![SharedWeights { bytes: wrong.0, units: wrong.1.clone() }]).is_err(), "{wrong:?}");
        }
        assert!(from_text(&to_text(&g).replace("[1,3]", "[1]")).is_err());
    }

    #[test]
    fn what_a_unit_of_several_values_sends_is_written_read_and_checked() {
        use crate::coupling::{Coupling, Field, Kind, Reach, Sends, Timescale, Unit};
        use crate::rational::Rational;
        // unit 0 holds two values of 4 bytes: units 1 and 2 read the first, 2 and 3 the second
        let units = (0..4).map(|u| Unit::new(u, 0, 1, 8, Rational::ONE)).collect::<Vec<_>>();
        let c = |dst, bytes| Coupling::new(0, dst, Rational::ONE, Timescale::Inf, Kind::Info, bytes);
        let plain = CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, vec![c(1, 4), c(2, 8), c(3, 4)]).unwrap();
        assert!(!to_text(&plain).contains("sends"));
        let (first, second) = (Sends::of_units(0, 4, [1, 2]), Sends::of_units(0, 4, [2, 3]));
        assert!(first.read_by(2) && !first.read_by(3) && !first.read_by(0));
        let g = plain.clone().with_sends(vec![second.clone(), first.clone()]).unwrap();
        assert_eq!(g.sends(), [first.clone(), second.clone()]);
        assert!(to_text(&g).ends_with("\"sends\":[\n{\"src\":0,\"bytes\":4,\"readers\":[[1,2]]},\n{\"src\":0,\"bytes\":4,\"readers\":[[2,3]]}\n]}\n"), "{}", to_text(&g));
        assert_eq!(from_text(&to_text(&g)).unwrap(), g);
        assert_ne!(sha256_hex(&g), sha256_hex(&plain));
        assert_eq!(g.stripped().sends(), g.sends());
        let refused = |sends: Vec<Sends>| plain.clone().with_sends(sends).unwrap_err().reason;
        // the entries must divide what every coupling of the unit carries
        assert!(refused(vec![first.clone()]).contains("carries 8 bytes"));
        assert!(refused(vec![Sends::of_units(0, 4, [1, 2, 3])]).contains("carries 8 bytes"));
        assert!(refused(vec![first.clone(), first.clone(), second.clone()]).contains("same readers"));
        assert!(refused(vec![Sends::of_units(1, 4, [2])]).contains("no coupling"));
        assert!(refused(vec![Sends::of_units(9, 4, [2])]).contains("existing sending unit"));
        assert!(refused(vec![first.clone().with_passing(5), second.clone()]).contains("pass through"));
        let part = plain.clone().with_sends(vec![first.clone().with_passing(3), second.clone()]).unwrap();
        assert!(to_text(&part).contains("\"readers\":[[1,2]],\"passing\":3}"), "{}", to_text(&part));
        assert!(refused(vec![first.clone().with_returned(5), second.clone()]).contains("the other way"));
        let back = plain.clone().with_sends(vec![first.clone().with_returned(3), second.clone()]).unwrap();
        assert!(to_text(&back).contains("\"readers\":[[1,2]],\"returned\":3}"), "{}", to_text(&back));
        assert_eq!(from_text(&to_text(&back)).unwrap(), back);
        assert_eq!(from_text(&to_text(&part)).unwrap(), part);
        assert!(refused(vec![Sends { src: 0, bytes: 4, readers: vec![(1, 1), (2, 2)], passing: 0, returned: 0 }]).contains("not touching"));
    }

    #[test]
    fn values_held_for_a_time_are_written_last_and_read_back() {
        use crate::coupling::Held;
        let base = "{\"version\":1";
        let units: Vec<crate::coupling::Unit> = (0..3).map(|u| crate::coupling::Unit::new(u, 0, 1, 0, crate::rational::Rational::ONE)).collect();
        let plain = CouplingGraph::new(vec![crate::coupling::Field::new(0, crate::coupling::Reach::Finite { hops: 1 })], units, vec![]).unwrap();
        assert!(to_text(&plain).starts_with(base) && !to_text(&plain).contains("held"));
        let row = |unit, bytes, first, last| Held { unit, bytes, first, last };
        let g = plain.clone().with_held(vec![row(2, 8, 1, 4), row(0, 16, 0, 0)]).unwrap();
        assert!(to_text(&g).ends_with("\"held\":[\n{\"unit\":0,\"bytes\":16,\"first\":0,\"last\":0},\n{\"unit\":2,\"bytes\":8,\"first\":1,\"last\":4}\n]}\n"), "{}", to_text(&g));
        assert_eq!(from_text(&to_text(&g)).unwrap(), g);
        assert_ne!(sha256_hex(&g), sha256_hex(&plain));
        for wrong in [vec![row(3, 8, 0, 1)], vec![row(0, 0, 0, 1)], vec![row(0, 8, 2, 1)], vec![row(0, 8, 0, 1), row(0, 4, 0, 1)]] {
            assert!(plain.clone().with_held(wrong.clone()).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn stored_numbers_are_written_last_and_change_the_hash() {
        use crate::coupling::StoredNumbers;
        let units: Vec<crate::coupling::Unit> = (0..2).map(|u| crate::coupling::Unit::new(u, 0, 1, 0, crate::rational::Rational::ONE)).collect();
        let plain = CouplingGraph::new(vec![crate::coupling::Field::new(0, crate::coupling::Reach::Finite { hops: 1 })], units, vec![]).unwrap();
        let of = |count, digit: &str| StoredNumbers { count, dtype: crate::num::Format::F32, sha256: digit.repeat(64) };
        let g = plain.clone().with_weights(vec![of(6, "b"), of(2, "0")]).unwrap();
        assert!(to_text(&g).ends_with(&format!("\n],\n\"weights\":[\n{{\"count\":6,\"dtype\":\"f32\",\"sha256\":\"{}\"}},\n{{\"count\":2,\"dtype\":\"f32\",\"sha256\":\"{}\"}}\n]}}\n", "b".repeat(64), "0".repeat(64))));
        assert_eq!(from_text(&to_text(&g)).unwrap(), g);
        assert_eq!(g.stripped().weights(), g.weights());
        let hashes = [&plain, &g, &plain.clone().with_weights(vec![of(6, "b"), of(2, "1")]).unwrap()].map(sha256_hex);
        assert!(hashes[0] != hashes[1] && hashes[1] != hashes[2]);
        for wrong in [of(0, "a"), of(1, "A"), StoredNumbers { sha256: "a".into(), ..of(1, "a") }] {
            assert!(plain.clone().with_weights(vec![wrong]).is_err());
        }
    }

    #[test]
    fn the_hash_is_that_of_the_whole_canonical_text() {
        // long enough for several pieces
        let units: Vec<crate::coupling::Unit> = (0..3000).map(|u| crate::coupling::Unit::new(u, 0, 1, u, crate::rational::Rational::ONE)).collect();
        let links = (0..2999).map(|u| Coupling::new(u, u + 1, crate::rational::Rational::new(1, 3 + u as u128).unwrap(), Timescale::Inf, Kind::Info, 8)).collect();
        let g = CouplingGraph::new(vec![crate::coupling::Field::new(0, crate::coupling::Reach::Finite { hops: 1 })], units, links).unwrap();
        let row = |u: u64| crate::coupling::Held { unit: u, bytes: 9, first: 0, last: 2 };
        let sent = |u: u64| crate::coupling::Sends::of_units(u, 8, [u + 1]);
        let g = g.with_sends((0..2999).map(sent).collect()).and_then(|g| g.with_held((0..3000).map(row).collect())).unwrap();
        assert!(canonical(&g).len() > 8 << 16);
        assert_eq!(sha256_hex(&g), crate::sha256::sha256_hex(canonical(&g).as_bytes()));
        {
            let mut written = String::new();
            text_in_pieces(&g, &mut |t| {
                // no list is one piece
                assert!(t.len() < (1 << 16) + 1000);
                written.push_str(t);
            });
            assert_eq!(written, to_text(&g));
        }
    }
}
