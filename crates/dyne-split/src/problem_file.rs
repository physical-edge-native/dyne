//! A built-in solver's problem as a TOML file (issue #561).
//!
//! ```toml
//! [problem]
//! kind = "heat"            # "heat" | "wave" | "vibration" | "lbm"
//! grid = [64, 64]
//! spacing = 0.05           # metres
//! dt = 0.001               # seconds
//! steps = 1000
//!
//! [coefficients]
//! alpha = 0.5              # uniform
//!
//! [boundary]
//! kind = "insulated"       # "insulated" | "fixed" | "periodic"
//!
//! [geometry]
//! kind = "box"
//! ```
//!
//! [`parse`] reads it into a [`ProblemInstance`]; numbers are read exactly as written (`0.05` is `1/20`), so the
//! coupling graph ([`ProblemFile::graph`]) is the same graph, with the same hash, as one built from the same values
//! in code. `[boundary]` and `[geometry]` may be left out (insulated, a box).
//!
//! Not read yet, and refused with `E_BAD_INPUT` rather than ignored: a coefficient given as a file (values per
//! place) and `geometry.kind = "voxel_file"`. Build the [`ProblemInstance`] in code for those.
//!
//! The reader knows only the part of TOML this file needs: tables, `key = value` with a string, a number, or a
//! list of numbers on one line, and `#` comments.
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::coupling::GraphError;
use crate::rational::Rational;
use crate::template::{Boundary, Instantiated, ProblemInstance};

/// What a problem file says.
#[derive(Clone, Debug, PartialEq)]
pub struct ProblemFile {
    /// The built-in solver: `heat`, `wave`, `vibration` or `lbm`.
    pub kind: String,
    pub instance: ProblemInstance,
    /// How many steps to run.
    pub steps: u64,
}

impl ProblemFile {
    /// The problem's coupling graph ([`crate::entries::builtin`]).
    pub fn graph(&self) -> Result<Instantiated, GraphError> {
        crate::entries::builtin(&self.kind, &self.instance)
    }
}

enum Val {
    Str(String),
    Num(String),
    List(Vec<String>),
}

fn bad<T>(line: usize, reason: impl Into<String>) -> Result<T, GraphError> {
    Err(GraphError::new(format!("line {line}"), reason))
}

/// The line without its comment (a `#` outside a string).
fn strip_comment(s: &str) -> &str {
    let mut in_str = false;
    for (i, c) in s.char_indices() {
        match c {
            '"' => in_str = !in_str,
            '#' if !in_str => return &s[..i],
            _ => {}
        }
    }
    s
}

fn is_number(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-' | b'_'))
}

fn value(s: &str, line: usize) -> Result<Val, GraphError> {
    if let Some(rest) = s.strip_prefix('"') {
        return match rest.strip_suffix('"') {
            Some(inner) if !inner.contains(['"', '\\']) => Ok(Val::Str(inner.to_string())),
            _ => bad(line, "a string is written \"like this\", without escapes"),
        };
    }
    if let Some(rest) = s.strip_prefix('[') {
        let Some(inner) = rest.strip_suffix(']') else { return bad(line, "a list must close on the same line") };
        let mut out = Vec::new();
        for item in inner.split(',').map(str::trim) {
            if item.is_empty() {
                continue; // a trailing comma
            }
            if !is_number(item) {
                return bad(line, "a list holds numbers");
            }
            out.push(item.replace('_', ""));
        }
        return Ok(Val::List(out));
    }
    if is_number(s) {
        return Ok(Val::Num(s.replace('_', "")));
    }
    bad(line, format!("cannot read the value `{s}`"))
}

fn rational(v: &Val, line: usize, key: &str) -> Result<Rational, GraphError> {
    match v {
        Val::Num(s) => match Rational::parse(s) {
            Some(r) => Ok(r),
            None => bad(line, format!("`{key}` must be a non-negative number")),
        },
        _ => bad(line, format!("`{key}` must be a number")),
    }
}

fn whole(s: &str, line: usize, key: &str) -> Result<u64, GraphError> {
    match s.parse::<u64>() {
        Ok(n) => Ok(n),
        Err(_) => bad(line, format!("`{key}` must be a whole number")),
    }
}

fn string<'a>(v: &'a Val, line: usize, key: &str) -> Result<&'a str, GraphError> {
    match v {
        Val::Str(s) => Ok(s),
        _ => bad(line, format!("`{key}` must be a string")),
    }
}

/// Reads a problem file. Every failure is an `E_BAD_INPUT` with the line and the reason.
pub fn parse(text: &str) -> Result<ProblemFile, GraphError> {
    let mut table = String::new();
    let mut seen: Vec<(String, String)> = Vec::new();
    let (mut kind, mut grid, mut spacing, mut dt, mut steps) = (None, None, None, None, None);
    let mut coefficients: Vec<(String, Rational)> = Vec::new();
    let mut boundary = Boundary::Insulated;
    for (i, raw) in text.lines().enumerate() {
        let line = i + 1;
        let s = strip_comment(raw).trim();
        if s.is_empty() {
            continue;
        }
        if let Some(rest) = s.strip_prefix('[') {
            let Some(name) = rest.strip_suffix(']') else { return bad(line, "a table is written [name]") };
            table = name.trim().to_string();
            if !["problem", "coefficients", "boundary", "geometry"].contains(&table.as_str()) {
                return bad(line, format!("unknown table [{table}]"));
            }
            continue;
        }
        let Some((key, val)) = s.split_once('=') else { return bad(line, "expected `key = value`") };
        let key = key.trim();
        if key.is_empty() || !key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-') {
            return bad(line, "a key is letters, digits, `_` and `-`");
        }
        if seen.iter().any(|(t, k)| *t == table && k == key) {
            return bad(line, format!("`{key}` is given twice"));
        }
        seen.push((table.clone(), key.to_string()));
        let v = value(val.trim(), line)?;
        match (table.as_str(), key) {
            ("problem", "kind") => kind = Some(string(&v, line, key)?.to_string()),
            ("problem", "grid") => {
                let Val::List(items) = &v else { return bad(line, "`grid` must be a list of sizes") };
                let mut g = Vec::new();
                for it in items {
                    match u32::try_from(whole(it, line, key)?) {
                        Ok(n) => g.push(n),
                        Err(_) => return bad(line, "a grid size must fit in 32 bits"),
                    }
                }
                grid = Some(g);
            }
            ("problem", "spacing") => spacing = Some(rational(&v, line, key)?),
            ("problem", "dt") => dt = Some(rational(&v, line, key)?),
            ("problem", "steps") => match &v {
                Val::Num(s) => steps = Some(whole(s, line, key)?),
                _ => return bad(line, "`steps` must be a whole number"),
            },
            ("coefficients", name) => match &v {
                Val::Str(_) => return bad(line, format!("the coefficient `{name}` names a file; values per place are not read from files yet")),
                _ => coefficients.push((name.to_string(), rational(&v, line, name)?)),
            },
            ("boundary", "kind") => match Boundary::from_name(string(&v, line, key)?) {
                Some(b) => boundary = b,
                None => return bad(line, "`kind` must be \"insulated\", \"fixed\" or \"periodic\""),
            },
            ("geometry", "kind") => match string(&v, line, key)? {
                "box" => {}
                "voxel_file" => return bad(line, "geometry from a voxel file is not read yet"),
                _ => return bad(line, "`kind` must be \"box\" or \"voxel_file\""),
            },
            ("", _) => return bad(line, "a key before the first table"),
            _ => return bad(line, format!("unknown key `{key}` in [{table}]")),
        }
    }
    let missing = |key: &str| GraphError::new("[problem]", format!("`{key}` is missing"));
    let mut instance = ProblemInstance::new(
        &grid.ok_or_else(|| missing("grid"))?,
        spacing.ok_or_else(|| missing("spacing"))?,
        dt.ok_or_else(|| missing("dt"))?,
    );
    instance.boundary = boundary;
    for (name, value) in coefficients {
        instance = instance.with(&name, value);
    }
    let kind = kind.ok_or_else(|| missing("kind"))?;
    if crate::entries::builtin_template(&kind).is_none() {
        return Err(GraphError::new("[problem]", format!("`kind` \"{kind}\" is not one of \"heat\", \"wave\", \"vibration\", \"lbm\"")));
    }
    Ok(ProblemFile { kind, instance, steps: steps.ok_or_else(|| missing("steps"))? })
}

/// Reads a problem file from disk. A file that cannot be read is an `E_BAD_INPUT` too.
#[cfg(feature = "std")]
pub fn read_file(path: &std::path::Path) -> Result<ProblemFile, GraphError> {
    match std::fs::read_to_string(path) {
        Ok(text) => parse(&text),
        Err(e) => Err(GraphError::new(format!("{}", path.display()), format!("cannot read the file: {e}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcg;

    const FILE: &str = r#"
[problem]
kind = "heat"            # "heat" | "wave" | "vibration" | "lbm"
grid = [16, 12]
spacing = 0.05           # metres
dt = 0.001               # seconds
steps = 1000

[coefficients]
alpha = 0.5              # uniform

[boundary]
kind = "insulated"       # "insulated" | "fixed" | "periodic"

[geometry]
kind = "box"             # "box" | "voxel_file"
"#;

    #[test]
    fn the_file_gives_the_same_graph_as_the_same_values_in_code() {
        let f = parse(FILE).unwrap();
        assert_eq!((f.kind.as_str(), f.steps), ("heat", 1000));
        let from_file = f.graph().unwrap();
        let inst = ProblemInstance::new(&[16, 12], Rational::new(1, 20).unwrap(), Rational::new(1, 1000).unwrap())
            .with("alpha", Rational::new(1, 2).unwrap());
        let from_code = crate::entries::builtin("heat", &inst).unwrap();
        assert_eq!(dcg::sha256_hex(&from_file.graph), dcg::sha256_hex(&from_code.graph));
        assert_eq!(from_file.instance_sha256, from_code.instance_sha256);
        assert_eq!(from_file.template_sha256, from_code.template_sha256);
        // the tables that may be left out
        let short = parse(&FILE[..FILE.find("[boundary]").unwrap()]).unwrap();
        assert_eq!(short, f);
    }

    #[test]
    fn other_kinds_and_boundaries() {
        let wave = FILE.replace("\"heat\"", "\"wave\"").replace("alpha = 0.5", "c = 10").replace("\"insulated\"", "\"periodic\"");
        let f = parse(&wave).unwrap();
        assert_eq!(f.instance.boundary, Boundary::Periodic);
        assert_eq!(f.graph().unwrap().graph.couplings().len(), 16 * 12 * 4);
    }

    #[test]
    fn bad_files_are_refused_with_the_line() {
        let e = parse(&FILE.replace("steps = 1000", "steps = many")).unwrap_err();
        assert_eq!((e.code, e.place.as_str()), ("E_BAD_INPUT", "line 7"));
        assert!(parse(&FILE.replace("\"heat\"", "\"soup\"")).is_err());
        assert!(parse(&FILE.replace("dt = 0.001", "")).unwrap_err().reason.contains("dt"));
        assert!(parse(&FILE.replace("dt = 0.001", "dt = -0.001")).is_err());
        assert!(parse(&FILE.replace("[geometry]", "[weather]")).is_err());
        assert!(parse(&FILE.replace("\"box\"", "\"voxel_file\"")).unwrap_err().reason.contains("not read yet"));
        assert!(parse(&FILE.replace("alpha = 0.5", "alpha = \"alpha.csv\"")).unwrap_err().reason.contains("not read from files yet"));
        assert!(parse(&FILE.replace("alpha = 0.5", "alpha = 0.5\nalpha = 0.6")).is_err());
        assert!(parse(&FILE.replace("spacing = 0.05", "colour = 3")).is_err());
        // the solver's coefficient is missing: the graph cannot be made
        assert!(parse(&FILE.replace("alpha = 0.5", "")).unwrap().graph().is_err());
    }
}
