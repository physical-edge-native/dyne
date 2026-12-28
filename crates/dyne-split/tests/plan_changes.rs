//! `dyne verify` against plans in which one value is not what the split wrote (issue #561, REQ-IN-1).
//!
//! Every value of `plan.json` is changed a little, one at a time: a whole number by 1, a fraction by a hundredth, a
//! hash in one digit, a word by one letter, true and false exchanged, null to a number. `dyne verify` must refuse the
//! plan, unless the value is listed in [`ACCEPTED`]. Of the entries of a list the first and the middle one are
//! changed. A listed value that is refused in every plan fails the test too, so that the list stays as short as it can.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dyne_split::commands;
use dyne_split::json::{parse, Value};
use dyne_split::rational::Rational;

/// The values `dyne verify` does not compare, by the plan's kind (`*`: all), with the reason. Path parts below an
/// entry are covered by it.
const ACCEPTED: &[(&str, &str, &str)] = &[
    ("*", "analysis", "words: how the split was found"),
    ("*", "decisions", "words: the reasons"),
    ("*", "seed", "no split draws random numbers yet"),
    ("healing", "checkpoint.bytes_per_checkpoint", "not compared yet"),
    ("healing", "checkpoint.interval_steps", "not compared yet"),
    ("*", "decisions[].alternatives[].candidate", "not compared yet"),
    ("*", "decisions[].alternatives[].reason", "not compared yet"),
    ("*", "decisions[].evidence[].name", "not compared yet"),
    ("*", "decisions[].evidence[].value", "not compared yet"),
    ("*", "decisions[].interface", "not compared yet"),
    ("*", "decisions[].rule", "not compared yet"),
    ("*", "decisions[].source[]", "not compared yet"),
    ("*", "decisions[].text", "not compared yet"),
    ("converted", "global.artifact", "not compared yet"),
    ("converted", "global.artifact_sha256", "not compared yet"),
    ("poisson", "global.bytes_per_part", "not compared yet"),
    ("converted", "global.bytes_per_part", "not compared yet"),
    ("converted", "global.correction_per_part", "not compared yet"),
    ("poisson", "global.fields[]", "not compared yet"),
    ("converted", "global.fields[]", "not compared yet"),
    ("converted", "global.form", "not compared yet"),
    ("poisson", "global.kind", "not compared yet"),
    ("converted", "global.kind", "not compared yet"),
    ("poisson", "global.links[][]", "not compared yet"),
    ("converted", "global.links[][]", "not compared yet"),
    ("poisson", "global.per_step", "not compared yet"),
    ("converted", "global.per_step", "not compared yet"),
    ("converted", "global.period_steps", "not compared yet"),
    ("poisson", "global.summary_dimension", "not compared yet"),
    ("converted", "global.summary_dimension", "not compared yet"),
    ("converted", "global.summary_per_part", "not compared yet"),
    ("converted", "guarantees.equivalence.data_sha256", "not compared yet"),
    ("converted", "guarantees.equivalence.metric", "not compared yet"),
    ("converted", "guarantees.equivalence.seed", "not compared yet"),
    ("converted", "guarantees.equivalence.steps", "not compared yet"),
    ("converted", "guarantees.equivalence.value", "not compared yet"),
    ("converted", "guarantees.stability.evidence[].name", "not compared yet"),
    ("converted", "guarantees.stability.evidence[].value", "not compared yet"),
    ("converted", "guarantees.stability.method", "not compared yet"),
    ("converted", "guarantees.stability.status", "not compared yet"),
    ("*", "input.config_sha256", "not compared yet"),
    ("heat", "input.instance_sha256", "not compared yet"),
    ("poisson", "input.instance_sha256", "not compared yet"),
    ("realtime", "input.instance_sha256", "not compared yet"),
    ("healing", "input.instance_sha256", "not compared yet"),
    ("heat", "input.template_sha256", "not compared yet"),
    ("poisson", "input.template_sha256", "not compared yet"),
    ("realtime", "input.template_sha256", "not compared yet"),
    ("healing", "input.template_sha256", "not compared yet"),
    ("training", "interfaces[].backward_bytes", "not compared yet"),
    ("training", "interfaces[].bytes", "not compared yet"),
    ("converted", "interfaces[].bytes", "not compared yet"),
    ("training", "interfaces[].exchange.bytes_a_to_b", "not compared yet"),
    ("converted", "interfaces[].exchange.bytes_a_to_b", "not compared yet"),
    ("training", "interfaces[].exchange.bytes_b_to_a", "not compared yet"),
    ("converted", "interfaces[].exchange.bytes_b_to_a", "not compared yet"),
    ("*", "interfaces[].exchange.field_periods[].from_field", "not compared yet"),
    ("*", "interfaces[].exchange.field_periods[].to_field", "not compared yet"),
    ("converted", "interfaces[].exchange.halo_width", "not compared yet"),
    ("converted", "interfaces[].exchange.per_step", "not compared yet"),
    ("training", "interfaces[].forward_bytes", "not compared yet"),
    ("*", "interfaces[].latency_s", "not compared yet"),
    ("converted", "interfaces[].link[]", "not compared yet"),
    ("converted", "interfaces[].networks[]", "not compared yet"),
    ("converted", "interfaces[].owner", "not compared yet"),
    ("training", "interfaces[].power_w", "not compared yet"),
    ("converted", "interfaces[].power_w", "not compared yet"),
    ("converted", "interfaces[].rate_hz", "not compared yet"),
    ("*", "interfaces[].transfer_s", "not compared yet"),
    ("converted", "interfaces[].variables", "not compared yet"),
    ("poisson", "mode", "not compared yet"),
    ("converted", "mode", "not compared yet"),
    ("*", "networks[].capacity_bps", "not compared yet"),
    ("*", "networks[].id", "not compared yet"),
    ("*", "networks[].load_bps", "not compared yet"),
    ("healing", "parts[].checkpoint_on[]", "not compared yet"),
    ("converted", "parts[].compute", "not compared yet"),
    ("converted", "parts[].memory_bytes", "not compared yet"),
    ("converted", "parts[].solver", "not compared yet"),
    ("converted", "parts[].target.class", "not compared yet"),
    ("converted", "parts[].target.numeric", "not compared yet"),
    ("converted", "rounds", "not compared yet"),
    ("*", "traffic.networks[].centralized_baseline", "not compared yet"),
    ("*", "traffic.networks[].id", "not compared yet"),
    ("*", "traffic.networks[].interface", "not compared yet"),
    ("*", "traffic.networks[].raw_sensor", "not compared yet"),
    ("*", "traffic.networks[].summary", "not compared yet"),
    ("*", "traffic.total.centralized_baseline", "not compared yet"),
    ("*", "traffic.total.interface", "not compared yet"),
    ("*", "traffic.total.raw_sensor", "not compared yet"),
    ("*", "traffic.total.summary", "not compared yet"),
    ("converted", "weights.deployed_from_places", "not compared yet"),
    ("converted", "weights.direct_conversion", "not compared yet"),
    ("converted", "weights.form", "not compared yet"),
    ("converted", "weights.layout_sha256", "not compared yet"),
    ("converted", "weights.neighbors_sha256", "not compared yet"),
    ("converted", "weights.reason", "not compared yet"),
    ("converted", "weights.sha256[]", "not compared yet"),
    ("converted", "weights.shared", "not compared yet"),
];

const HEAT: &str = "[problem]\nkind = \"heat\"\ngrid = [16, 12]\nspacing = 0.1\ndt = 0.001\nsteps = 10\n\n[coefficients]\nalpha = 0.5\n";
const POISSON: &str = "[problem]\nkind = \"poisson\"\ngrid = [12, 12]\nspacing = 0.05\ndt = 1\nsteps = 1\n\n[boundary]\nkind = \"fixed\"\n";
const NETWORK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm");
const MAP: &str = "networks:\n  - {id: lan, kind: wired, devices: [a, b, c]}\ndevices:\n  - {id: a, class: cpu}\n  - {id: b, class: cpu}\n  - {id: c, class: cpu}\n";

/// The plan as a tree in which single values can be exchanged, written with the keys in the file's order.
fn write(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => *out += if *b { "true" } else { "false" },
        Value::Num(n) => *out += n,
        Value::Str(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Value::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                *out += if i > 0 { "," } else { "" };
                write(x, out);
            }
            out.push(']');
        }
        Value::Obj(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                *out += &format!("{}\"{k}\":", if i > 0 { "," } else { "" });
                write(x, out);
            }
            out.push('}');
        }
    }
}

/// Every value that is no list and no object: its path, and the way to it.
fn leaves(v: &Value, path: &str, way: &mut Vec<usize>, out: &mut BTreeMap<String, Vec<Vec<usize>>>) {
    let mut below = |i: usize, x: &Value, path: String| {
        way.push(i);
        leaves(x, &path, way, out);
        way.pop();
    };
    match v {
        Value::Arr(a) => a.iter().enumerate().for_each(|(i, x)| below(i, x, format!("{path}[]"))),
        Value::Obj(o) => o.iter().enumerate().for_each(|(i, (k, x))| below(i, x, if path.is_empty() { k.to_string() } else { format!("{path}.{k}") })),
        _ => out.entry(path.to_string()).or_default().push(way.clone()),
    }
}

fn at<'a>(v: &'a mut Value, way: &[usize]) -> &'a mut Value {
    let Some((&i, rest)) = way.split_first() else { return v };
    match v {
        Value::Arr(a) => at(&mut a[i], rest),
        Value::Obj(o) => at(&mut o[i].1, rest),
        _ => unreachable!("a way goes through lists and objects"),
    }
}

fn changed(v: &Value) -> Value {
    match v {
        Value::Null => Value::Num("7".to_string()),
        Value::Bool(b) => Value::Bool(!b),
        Value::Num(n) => Value::Num(n.parse::<u64>().map_or("7".to_string(), |x| (x + 1).to_string())),
        Value::Str(s) => {
            let hash = s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit());
            let fraction = s.contains('/').then(|| Rational::parse(s)).flatten();
            Value::Str(match fraction {
                Some(f) if f.is_zero() => "1/7".to_string(),
                Some(f) => f.checked_mul(Rational::new(101, 100).unwrap()).unwrap().text(),
                None if hash => format!("{}{}", if s.starts_with('0') { '1' } else { '0' }, &s[1..]),
                None => format!("{s}x"),
            })
        }
        Value::Arr(_) | Value::Obj(_) => unreachable!("not a single value"),
    }
}

/// The paths whose change `dyne verify` accepts in the plan of `dir`.
fn accepted(dir: &Path) -> BTreeSet<String> {
    let file = dir.join("plan.json");
    let text = std::fs::read_to_string(&file).unwrap();
    let mut plan = parse(&text).unwrap();
    let mut same = String::new();
    write(&plan, &mut same);
    assert_eq!(same, text.trim_end(), "the test writes a plan as it was");
    commands::verify(dir).unwrap();
    let mut ways = BTreeMap::new();
    leaves(&plan, "", &mut Vec::new(), &mut ways);
    let mut out = BTreeSet::new();
    for (path, ways) in ways {
        for k in BTreeSet::from([0, ways.len() / 2]) {
            let place = at(&mut plan, &ways[k]);
            let before = place.clone();
            *place = changed(&before);
            let mut new = String::new();
            write(&plan, &mut new);
            new += &text[text.trim_end().len()..];
            std::fs::write(&file, new).unwrap();
            if commands::verify(dir).is_ok() {
                out.insert(path.clone());
            }
            *at(&mut plan, &ways[k]) = before;
        }
    }
    std::fs::write(&file, &text).unwrap();
    out
}

#[test]
fn every_changed_value_is_refused_or_listed() {
    let dir = std::env::temp_dir().join(format!("dyne-plan-changes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, text) in [("heat.toml", HEAT), ("poisson.toml", POISSON), ("map.yaml", MAP)] {
        std::fs::write(dir.join(name), text).unwrap();
    }
    let file = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let plans: [(&str, String, &[&str]); 7] = [
        ("heat", file("heat.toml"), &[]),
        ("poisson", file("poisson.toml"), &[]),
        ("realtime", file("heat.toml"), &["--mode", "realtime", "--set", "latency_factor=1"]),
        ("network", NETWORK.to_string(), &[]),
        ("training", NETWORK.to_string(), &["--task", "train", "--batch", "4"]),
        ("healing", file("heat.toml"), &["--recovery", "rollback"]),
        ("converted", file("heat.toml"), &["--ai-mode", "structure-native", "--max-steps", "2", "--metric-threshold", "none"]),
    ];
    let map = file("map.yaml");
    let (mut wrong, mut used) = (Vec::new(), BTreeSet::new());
    for (kind, input, more) in plans {
        let out = file(kind);
        let args = [&["partition", &input, "--devices", &map, "-o", &out][..], more].concat();
        commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{kind}: {}", e.to_json()));
        for path in accepted(Path::new(&out)) {
            let covers = |entry: &str| path == entry || path.strip_prefix(entry).is_some_and(|rest| rest.starts_with(['.', '[']));
            let listed: Vec<usize> = ACCEPTED.iter().enumerate().filter(|(_, (of, entry, _))| (*of == "*" || *of == kind) && covers(entry)).map(|x| x.0).collect();
            if listed.is_empty() {
                wrong.push(format!("{kind}: {path}"));
            }
            used.extend(listed);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(wrong.is_empty(), "accepted by `dyne verify` with another value:\n{}", wrong.join("\n"));
    let idle: Vec<_> = ACCEPTED.iter().enumerate().filter(|(i, _)| !used.contains(i)).map(|(_, e)| (e.0, e.1)).collect();
    assert!(idle.is_empty(), "listed as accepted and refused: {idle:?}");
}
