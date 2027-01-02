//! The modules that partition and assign see only the coupling graph and the device map: they do not refer to any
//! entry, to the problem graphs of `build`, or to a solver's arithmetic (issue #561, INV-1).
//!
//! What they may refer to is listed, not what they may not: a new entry then needs no line here, and a name that is
//! brought in with others between braces is seen as well (issue #681).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27; the list of what is allowed 2027-01-02.

use std::path::{Path, PathBuf};

/// The graph, the devices, numbers, errors, and each other.
const ALLOWED: [&str; 20] = [
    "Device", "Devices", "Link", "Problem", "Split", "Vertex", "check", "coupling", "device_graph", "device_map", "error", "evaluate", "json", "matching", "num", "pair_list", "partition",
    "planted", // (faults for the crate's own tests, in code that only they compile)
    "rational", "resource",
];

/// The code of a module without comments and without its unit tests (which may build inputs with `build`).
fn code(text: &str) -> String {
    let end = text.match_indices("#[cfg(test)]").find(|(at, _)| text[at + "#[cfg(test)]".len()..].trim_start().starts_with("mod ")).map_or(text.len(), |(at, _)| at);
    text[..end].lines().map(|l| if l.trim_start().starts_with("//") { "" } else { l.split(" // ").next().unwrap() }).collect::<Vec<_>>().join("\n")
}

/// Whether the character ends a name.
fn ends(c: char) -> bool {
    !(c.is_alphanumeric() || c == '_')
}

/// The names of this crate that `code` refers to directly below the crate's root, with the line of each. A reference whose
/// name cannot be told is given as it stands.
fn named(code: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (at, _) in code.match_indices("crate") {
        let (before, after) = (code[..at].chars().next_back(), &code[at + "crate".len()..]);
        // (`pub(crate)` and words that contain these letters)
        if before.is_some_and(|c| !ends(c)) || after.starts_with(|c| !ends(c)) || (before == Some('(') && after.starts_with(')')) {
            continue;
        }
        let line = code[..at].matches('\n').count() + 1;
        let Some(rest) = after.trim_start().strip_prefix("::").map(str::trim_start) else {
            out.push((line, format!("crate{}", &after[..after.len().min(12)])));
            continue;
        };
        if let Some(list) = rest.strip_prefix('{') {
            // the first name of every item, at the first level of the braces
            let (mut depth, mut start) = (0, true);
            for (k, c) in list.char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' if depth == 0 => break,
                    '}' => depth -= 1,
                    ',' if depth == 0 => start = true,
                    c if start && !c.is_whitespace() => {
                        out.push((line, list[k..].split(ends).next().unwrap().to_string()));
                        start = false;
                    }
                    _ => {}
                }
            }
        } else {
            out.push((line, rest.split(ends).next().unwrap().to_string()));
        }
    }
    out
}

/// What a module refers to and may not. `below`: how many levels it lies below the crate's root.
fn refused(text: &str, below: usize, others: &[String]) -> Vec<String> {
    let code = code(text);
    let mut found: Vec<String> = named(&code).into_iter().filter(|(_, n)| !ALLOWED.contains(&n.as_str())).map(|(l, n)| format!("line {l}: {n}")).collect();
    // upwards out of the module, and other crates
    let up = "super::".repeat(below);
    for (k, line) in code.lines().enumerate() {
        let other = |name: &String| line.match_indices(&format!("{name}::")).any(|(at, _)| line[..at].chars().next_back().is_none_or(ends));
        found.extend(others.iter().filter(|n| other(n)).chain(line.contains(&up).then_some(&up)).map(|n| format!("line {}: {n}", k + 1)));
    }
    found
}

fn modules() -> Vec<(PathBuf, usize)> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut all: Vec<(PathBuf, usize)> = ["partition.rs", "matching.rs", "placement.rs", "device_graph.rs"].map(|m| (src.join(m), 1)).to_vec();
    for (m, _) in all.clone() {
        if let Ok(inside) = std::fs::read_dir(m.with_extension("")) {
            all.extend(inside.map(|f| (f.unwrap().path(), 2)));
        }
    }
    all
}

/// A file's text with the line ends of every other system (a checkout on Windows may have its own).
fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n")
}

/// The crates this one depends on, without the one that gives square roots and the like.
fn others() -> Vec<String> {
    let text = read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"));
    let of = text.split("\n[dependencies]\n").nth(1).expect("the dependencies").split("\n[").next().unwrap();
    of.lines().filter(|l| l.starts_with(|c: char| c.is_ascii_alphabetic())).map(|l| l.split([' ', '=', '.']).next().unwrap().replace('-', "_")).filter(|n| n != "libm").collect()
}

#[test]
fn partitioning_and_assignment_do_not_refer_to_entries_or_solvers() {
    let (modules, others) = (modules(), others());
    assert!(modules.len() > 4 && others.iter().any(|o| o == "mlp_core"), "{modules:?} {others:?}");
    for (m, below) in modules {
        let found = refused(&read(&m), below, &others);
        assert!(found.is_empty(), "{}:\n{}", m.display(), found.join("\n"));
    }
}

#[test]
fn a_reference_is_seen_however_it_is_written() {
    let others = ["mlp_core".to_string()];
    let count = |text: &str, below: usize| refused(text, below, &others).len();
    for text in [
        "use crate::entries;",
        "use crate::{coupling::Kind, entries as en, error::{SplitError, SplitResult}, template as t};",
        "use crate::{\n    coupling,\n    opgraph::{OpGraph, Kind},\n};",
        "fn f() { crate::dense::run() }",
        "use crate as all;",
        "use super::entries;",
        "fn f(x: mlp_core::Net) {}",
        "#[cfg(test)]\nlet x = crate::planted::y();\nfn f() { crate::sn::run() }",
    ] {
        assert!(count(text, 1) > 0, "{text}");
    }
    assert_eq!(count("use crate::{coupling::Kind, entries as en, error::{SplitError, SplitResult}, template as t};", 1), 2);
    for text in ["use crate::{coupling, error::{SplitError, SplitResult}};", "/// [`crate::entries`]\npub(crate) fn f() {}", "let x = 1; // crate::entries", "#[cfg(test)]\nmod tests { use crate::build; }"] {
        assert_eq!(count(text, 1), 0, "{text}");
    }
    // a module inside one of them refers to that one with one `super`, and to the crate with two
    assert_eq!((count("use super::lists;", 2), count("use super::super::entries;", 2)), (0, 1));
}
