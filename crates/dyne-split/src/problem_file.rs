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
//! `kind` names a template of [`crate::template::equations`]. Each needs its coefficients:
//!
//! | `kind` | `[coefficients]` | also |
//! |---|---|---|
//! | `heat` | `alpha` | |
//! | `wave` | `c` | |
//! | `vibration` | `k`, `m` | |
//! | `lbm` | `tau` | nine directions on a 2D grid (`lbm2d` is another name for that), nineteen on a 3D one |
//! | `anisotropic_diffusion` | `alpha_x`, `alpha_y`, `alpha_z` (those of the grid's axes) | |
//! | `advection_upwind` | none | `[flow] velocity = [10, -2]`: metres per second along each axis, with sign |
//! | `poisson` | none | `[boundary] kind = "fixed"` for a solve (the value outside the grid is 0) |
//! | `fourth_order` | `kappa` | |
//! | `one_way_pair` | `alpha`, `alpha_source`, `gamma` | `[problem] source_every = 4` (1 if left out) |
//!
//! A coefficient or a velocity that the equation does not use on this grid is an error, not ignored. Two settings
//! are required although some equations do not use them: `lbm` and its kinds compute in lattice units, so `spacing`
//! and `dt` do not change their run (only `tau` does); `vibration` does not use `spacing`, and `poisson` not `dt`.
//!
//! **A coefficient per place**: `alpha = { values = [0.5, 0.5, 0.01, ...] }`, one value per grid point, x fastest
//! (the value on a face is the harmonic mean of its two points). `reference = 0.5` may be added: the value the
//! base strength of the couplings is computed with (left out: the largest value). Values from a file are not read
//! yet. `[problem] local_time_steps = true` lets the places where such a coefficient breaks the stability
//! condition take several small steps within one step ([`crate::template::substeps`]) instead of stopping the
//! problem as unstable.
//!
//! `[flow] velocity` becomes the speeds `u_x`, `u_y`, `u_z` and the instance's flow directions.
//! `[flow] velocity_schedule = [[0, 10, 0], [50, -10, 0]]` gives a velocity that changes during the run: each row
//! is a step and the velocity from that step on ([`ProblemFile::velocity_schedule`], run by
//! [`crate::flow_run::run_advection`]). The row of step 0, if there is one, is also the instance's velocity, and
//! must agree with `velocity` when both are written. `source_every` is
//! part of the template (how often the source field is updated), not of the instance.
//!
//! **Sensors, zones and a time scale** (all optional). `[sensors] temperature = [[3, 4], [10, 2]]`: the units at
//! those grid points (of the first field) use a sensor of that kind. `[zones] room-a = [[0, 0, 7, 11]]`: the units
//! in that box of grid points (lower corner, then upper corner, both included) are in that zone.
//! `[couplings] timescale_s = 0.5` (or `"inf"`): the time scale of every coupling, in place of the equation's.
//!
//! **Initial values**: `[initial] pattern = "centre_block"` (1 in the central third of the grid along every axis,
//! 0 elsewhere; this is also what a file without `[initial]` means) or `"zero"`. The pattern is kept in
//! [`ProblemFile::initial`]; it is not part of the instance or of any hash, because it does not change the graph.
//! For `poisson` the pattern is the right-hand side `f`. In place of a pattern, `file = "initial.f64"` with
//! `sha256 = "…"` names a file of one `f64` per grid point (8 bytes each, least significant byte first, x varies
//! fastest); [`read_file`] loads and checks it, and [`ProblemFile::initial_state`] gives the values either way.
//!
//! **A shape from a file.** `[geometry] kind = "voxel_file"` with `file = "room.vox"` and `sha256 = "…"`: one
//! byte per grid cell, cell `(x, y, z)` at `x + nx * (y + ny * z)`; 0 open space, 1 solid, 2 an opening. The
//! file's length must be the number of grid points and its SHA-256 the stated one, else `E_BAD_INPUT`. The
//! instance's hash contains the file's SHA-256. [`read_file`] loads it (a relative path is relative to the
//! problem file); [`parse`] alone only records it ([`ProblemFile::apply_voxels`] takes the bytes).
//!
//! Not read yet, and refused with `E_BAD_INPUT` rather than ignored: a coefficient given as a file (values per
//! place) and initial values from a file. Build the [`ProblemInstance`] in code
//! for those.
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
use crate::template::{instantiate, Boundary, Instantiated, ProblemInstance, Template};

/// What a problem file says.
#[derive(Clone, Debug, PartialEq)]
pub struct ProblemFile {
    /// The equation: a name [`crate::entries::equation_template`] knows.
    pub kind: String,
    pub instance: ProblemInstance,
    /// How many steps to run.
    pub steps: u64,
    /// For `one_way_pair`: the source field is updated every this many steps (1 otherwise).
    pub source_every: u32,
    /// The values before the first step.
    pub initial: Initial,
    /// The velocity over the steps, for a flow that changes during the run (empty: it does not).
    pub velocity_schedule: crate::flow_run::FlowSchedule,
    /// The voxel file of the shape, when `[geometry] kind = "voxel_file"`: its path as written and its SHA-256.
    /// [`read_file`] loads it; after [`parse`] alone, give its bytes to [`ProblemFile::apply_voxels`].
    pub voxel: Option<VoxelFile>,
    /// The file of the values before the first step, when `[initial] file = "…"`: its path as written and its
    /// SHA-256. [`read_file`] loads it; after [`parse`] alone, give its bytes to [`ProblemFile::apply_initial`].
    pub initial_file: Option<VoxelFile>,
    /// The values of that file once loaded, one per grid point.
    pub initial_values: Option<Vec<f64>>,
    /// The bytes of the voxel file [`ProblemFile::voxel`] names, once they were applied.
    pub voxel_bytes: Option<Vec<u8>>,
}

/// A voxel file named by a problem file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoxelFile {
    /// The path as written in the problem file (relative paths are relative to the problem file).
    pub file: String,
    /// The SHA-256 the problem file states, 64 hexadecimal digits in lower case.
    pub sha256: String,
}

impl ProblemFile {
    /// Sets the values before the first step from the bytes of the file `[initial] file` names: one `f64` per
    /// grid point, 8 bytes each, least significant byte first, point `(x, y, z)` at `x + nx * (y + ny * z)`. The
    /// length must be 8 times the number of grid points, every value finite, and the SHA-256 the one the problem
    /// file states; anything else is `E_BAD_INPUT`. The values are not part of the instance or of any hash.
    pub fn apply_initial(&mut self, bytes: &[u8]) -> Result<(), GraphError> {
        let Some(v) = &self.initial_file else {
            return Err(GraphError::new("[initial]", "the problem does not name a file of initial values"));
        };
        let points: usize = self.instance.grid.iter().map(|&n| n as usize).product();
        if bytes.len() != 8 * points {
            return Err(GraphError::new(v.file.clone(), format!("the file has {} bytes and the grid has {points} points of 8 bytes", bytes.len())));
        }
        let found = crate::sha256::sha256_hex(bytes);
        if found != v.sha256 {
            return Err(GraphError::new(v.file.clone(), format!("the file's SHA-256 is {found}, the problem file states {}", v.sha256)));
        }
        let values: Vec<f64> = bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes"))).collect();
        if let Some(i) = values.iter().position(|x| !x.is_finite()) {
            return Err(GraphError::new(v.file.clone(), format!("the value of grid point {i} is not a finite number")));
        }
        self.initial_values = Some(values);
        Ok(())
    }

    /// The values before the first step, one per grid point (x fastest): the file's when `[initial] file` is
    /// given (it must have been loaded), the pattern's otherwise. For a problem with solid cells that have no
    /// unit, pick the values of the grid points that have one.
    pub fn initial_state(&self) -> Result<Vec<f64>, GraphError> {
        if let Some(v) = &self.initial_values {
            return Ok(v.clone());
        }
        if self.initial_file.is_some() {
            return Err(GraphError::new("[initial]", "the file of initial values is named but was not loaded: read the problem with read_file, or give its bytes to apply_initial"));
        }
        let g = |a: usize| self.instance.grid.get(a).map_or(1, |&n| n as usize);
        let points = g(0) * g(1) * g(2);
        Ok((0..points).map(|p| self.initial.value(&self.instance.grid, [p % g(0), p / g(0) % g(1), p / (g(0) * g(1))])).collect())
    }

    /// The values the built-in solver of the problem starts from, one per unit: those of [`ProblemFile::initial_state`]
    /// where the shape leaves a unit (a solid cell has none), as densities `1 + 0.01 x` for `lbm`.
    pub fn start(&self) -> Result<Vec<f64>, GraphError> {
        self.shape_is_loaded()?;
        let solid = self.instance.solid.as_deref();
        let open = self.initial_state()?.into_iter().enumerate().filter(|(p, _)| !solid.is_some_and(|s| s[*p])).map(|(_, x)| x);
        Ok(if self.kind == "lbm" { open.map(|x| 1.0 + 0.01 * x).collect() } else { open.collect() })
    }

    /// Sets the shape from the bytes of the voxel file: one byte per grid cell, cell `(x, y, z)` at
    /// `x + nx * (y + ny * z)` (x varies fastest); 0 is open space, 1 is solid, 2 is an opening (a door, a
    /// window: open like 0, kept apart in the file). The length must be the number of grid points and the
    /// SHA-256 the one the problem file states; anything else is `E_BAD_INPUT`. The instance's hash then
    /// contains the file's SHA-256.
    pub fn apply_voxels(&mut self, bytes: &[u8]) -> Result<(), GraphError> {
        let Some(v) = &self.voxel else {
            return Err(GraphError::new("[geometry]", "the problem does not name a voxel file"));
        };
        let cells: usize = self.instance.grid.iter().map(|&n| n as usize).product();
        if bytes.len() != cells {
            return Err(GraphError::new(v.file.clone(), format!("the voxel file has {} bytes and the grid has {cells} points", bytes.len())));
        }
        if let Some(at) = bytes.iter().position(|&b| b > 2) {
            return Err(GraphError::new(v.file.clone(), format!("byte {at} is {}: a cell is 0 (open), 1 (solid) or 2 (opening)", bytes[at])));
        }
        let found = crate::sha256::sha256_hex(bytes);
        if found != v.sha256 {
            return Err(GraphError::new(v.file.clone(), format!("the voxel file's SHA-256 is {found}, the problem file states {}", v.sha256)));
        }
        self.instance.solid = Some(bytes.iter().map(|&b| b == 1).collect());
        self.instance.voxel_sha256 = Some(found);
        self.voxel_bytes = Some(bytes.to_vec());
        Ok(())
    }
}

/// A named pattern of initial values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Initial {
    /// 1 in the central third of the grid along every axis (at least one point), 0 elsewhere.
    #[default]
    CentreBlock,
    /// 0 everywhere.
    Zero,
}

impl Initial {
    pub fn name(self) -> &'static str {
        match self {
            Initial::CentreBlock => "centre_block",
            Initial::Zero => "zero",
        }
    }

    pub fn from_name(s: &str) -> Option<Initial> {
        match s {
            "centre_block" => Some(Initial::CentreBlock),
            "zero" => Some(Initial::Zero),
            _ => None,
        }
    }

    /// The value at the grid point `coords` of a grid of `grid` points (1 to 3 sizes).
    pub fn value(self, grid: &[u32], coords: [usize; 3]) -> f64 {
        match self {
            Initial::Zero => 0.0,
            Initial::CentreBlock => {
                let inside = grid.iter().enumerate().all(|(a, &n)| {
                    let n = n as usize;
                    let (lo, hi) = (n / 3, (2 * n / 3).max(n / 3 + 1));
                    coords[a] >= lo && coords[a] < hi
                });
                if inside {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }
}

impl ProblemFile {
    /// The equation's template.
    pub fn template(&self) -> Template {
        if self.kind == "lbm" {
            return crate::entries::template_on("lbm", self.instance.grid.len()).expect("a built-in equation");
        }
        crate::entries::equation_template(&self.kind, self.source_every).expect("checked by parse")
    }

    /// The problem's coupling graph: [`instantiate`] of the template and the instance.
    pub fn graph(&self) -> Result<Instantiated, GraphError> {
        self.shape_is_loaded()?;
        instantiate(&self.template(), &self.instance)
    }

    fn shape_is_loaded(&self) -> Result<(), GraphError> {
        if self.voxel.is_some() && self.instance.voxel_sha256.is_none() {
            return Err(GraphError::new("[geometry]", "the voxel file is named but was not loaded: read the problem with read_file, or give its bytes to apply_voxels"));
        }
        Ok(())
    }
}

enum Val {
    Str(String),
    Num(String),
    List(Vec<String>),
    /// A list of lists of numbers.
    Rows(Vec<Vec<String>>),
    /// `{ key = value, ... }` on one line.
    Table(Vec<(String, Val)>),
    Bool(bool),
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
    if s == "true" || s == "false" {
        return Ok(Val::Bool(s == "true"));
    }
    if let Some(rest) = s.strip_prefix('{') {
        let Some(inner) = rest.strip_suffix('}') else { return bad(line, "a table in braces must close on the same line") };
        // the entries, split at the commas outside lists
        let mut entries = Vec::new();
        let (mut depth, mut from) = (0i32, 0usize);
        for (i, c) in inner.char_indices().chain([(inner.len(), ',')]) {
            match c {
                '[' => depth += 1,
                ']' => depth -= 1,
                ',' if depth == 0 => {
                    let entry = inner[from..i].trim();
                    from = i + 1;
                    if entry.is_empty() {
                        continue;
                    }
                    let Some((k, v)) = entry.split_once('=') else { return bad(line, "a table in braces holds `key = value` entries") };
                    let k = k.trim();
                    if entries.iter().any(|(e, _)| e == k) {
                        return bad(line, format!("`{k}` is given twice"));
                    }
                    match value(v.trim(), line)? {
                        Val::Table(_) => return bad(line, "a table in braces does not hold another"),
                        v => entries.push((k.to_string(), v)),
                    }
                }
                _ => {}
            }
        }
        return Ok(Val::Table(entries));
    }
    if let Some(rest) = s.strip_prefix('[') {
        let Some(inner) = rest.strip_suffix(']') else { return bad(line, "a list must close on the same line") };
        if inner.trim_start().starts_with('[') {
            // rows: [a, b], [c, d]
            let mut rows = Vec::new();
            let mut rest = inner.trim();
            while !rest.is_empty() {
                let Some(body) = rest.strip_prefix('[') else { return bad(line, "a list of lists holds lists") };
                let Some(end) = body.find(']') else { return bad(line, "a list must close on the same line") };
                match value(&format!("[{}]", &body[..end]), line)? {
                    Val::List(row) => rows.push(row),
                    _ => return bad(line, "a row holds numbers"),
                }
                rest = body[end + 1..].trim_start();
                rest = rest.strip_prefix(',').unwrap_or(rest).trim_start();
            }
            return Ok(Val::Rows(rows));
        }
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
    // (name, the uniform or reference value, the values per grid point, line)
    let mut coefficients: Vec<(String, Option<Rational>, Option<Vec<Rational>>, usize)> = Vec::new();
    let mut local_time_steps = false;
    let mut boundary = Boundary::Insulated;
    let (mut source_every, mut initial) = (1u32, Initial::default());
    let (mut voxel_kind, mut voxel_path, mut voxel_hash): (bool, Option<String>, Option<String>) = (false, None, None);
    let (mut initial_path, mut initial_hash, mut initial_pattern): (Option<String>, Option<String>, bool) = (None, None, false);
    // (kind or zone name, rows of whole numbers, line)
    let mut sensors: Vec<(String, Vec<Vec<u64>>, usize)> = Vec::new();
    let mut zones: Vec<(String, Vec<Vec<u64>>, usize)> = Vec::new();
    let mut timescale: Option<crate::coupling::Timescale> = None;
    // the flow's velocity along each axis: (speed, negative)
    let mut velocity: Option<Vec<(Rational, bool)>> = None;
    let mut schedule: Vec<(u64, Vec<(Rational, bool)>)> = Vec::new();
    let signed = |it: &str, line: usize| -> Result<(Rational, bool), GraphError> {
        let (negative, magnitude) = match it.strip_prefix('-') {
            Some(m) => (true, m),
            None => (false, it),
        };
        match Rational::parse(magnitude) {
            Some(r) => Ok((r, negative && !r.is_zero())),
            None => bad(line, "a speed must be a number"),
        }
    };
    for (i, raw) in text.lines().enumerate() {
        let line = i + 1;
        let s = strip_comment(raw).trim();
        if s.is_empty() {
            continue;
        }
        if let Some(rest) = s.strip_prefix('[') {
            let Some(name) = rest.strip_suffix(']') else { return bad(line, "a table is written [name]") };
            table = name.trim().to_string();
            if !["problem", "coefficients", "boundary", "geometry", "flow", "initial", "sensors", "zones", "couplings"].contains(&table.as_str()) {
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
            ("problem", "local_time_steps") => match &v {
                Val::Bool(b) => local_time_steps = *b,
                _ => return bad(line, "`local_time_steps` must be true or false"),
            },
            ("problem", "spacing") => spacing = Some(rational(&v, line, key)?),
            ("problem", "dt") => dt = Some(rational(&v, line, key)?),
            ("problem", "steps") => match &v {
                Val::Num(s) => steps = Some(whole(s, line, key)?),
                _ => return bad(line, "`steps` must be a whole number"),
            },
            ("problem", "source_every") => match &v {
                Val::Num(s) => match u32::try_from(whole(s, line, key)?) {
                    Ok(n) if n >= 1 => source_every = n,
                    _ => return bad(line, "`source_every` must be at least 1 and fit in 32 bits"),
                },
                _ => return bad(line, "`source_every` must be a whole number"),
            },
            ("flow", "velocity") => {
                let Val::List(items) = &v else { return bad(line, "`velocity` must be a list of speeds, one per axis") };
                let mut out = Vec::new();
                for it in items {
                    out.push(signed(it, line)?);
                }
                velocity = Some(out);
            }
            ("flow", "velocity_schedule") => {
                let Val::Rows(rows) = &v else { return bad(line, "`velocity_schedule` must be a list of rows [step, vx, ...]") };
                for row in rows {
                    let Some((step, speeds)) = row.split_first() else { return bad(line, "a row of `velocity_schedule` is [step, vx, ...]") };
                    let step = whole(step, line, "step")?;
                    if schedule.last().is_some_and(|(s, _)| *s >= step) {
                        return bad(line, "the steps of `velocity_schedule` must increase");
                    }
                    let mut out = Vec::new();
                    for it in speeds {
                        out.push(signed(it, line)?);
                    }
                    schedule.push((step, out));
                }
            }
            ("sensors", name) | ("zones", name) => {
                let Val::Rows(rows) = &v else { return bad(line, format!("`{name}` must be a list of rows of grid indices")) };
                let mut out = Vec::new();
                for row in rows {
                    let mut r = Vec::new();
                    for it in row {
                        r.push(whole(it, line, name)?);
                    }
                    out.push(r);
                }
                if table == "sensors" { &mut sensors } else { &mut zones }.push((name.to_string(), out, line));
            }
            ("couplings", "timescale_s") => {
                timescale = Some(match &v {
                    Val::Str(s) if s == "inf" => crate::coupling::Timescale::Inf,
                    Val::Num(_) => {
                        let t = rational(&v, line, key)?;
                        if t.is_zero() {
                            return bad(line, "`timescale_s` must be positive");
                        }
                        crate::coupling::Timescale::Seconds(t)
                    }
                    _ => return bad(line, "`timescale_s` must be a positive number or \"inf\""),
                });
            }
            ("initial", "pattern") => match Initial::from_name(string(&v, line, key)?) {
                Some(i) => {
                    initial = i;
                    initial_pattern = true;
                }
                None => return bad(line, "`pattern` must be \"centre_block\" or \"zero\""),
            },
            ("initial", "file") => initial_path = Some(string(&v, line, key)?.to_string()),
            ("initial", "sha256") => {
                let h = string(&v, line, key)?;
                if h.len() != 64 || !h.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
                    return bad(line, "`sha256` must be 64 hexadecimal digits in lower case");
                }
                initial_hash = Some(h.to_string());
            }
            ("coefficients", name) => match &v {
                Val::Str(_) => return bad(line, format!("the coefficient `{name}` names a file; values per place are not read from files yet")),
                Val::Table(entries) => {
                    let (mut reference, mut values) = (None, None);
                    for (k, e) in entries {
                        match (k.as_str(), e) {
                            ("reference", e) => reference = Some(rational(e, line, "reference")?),
                            ("values", Val::List(items)) => {
                                let mut out = Vec::with_capacity(items.len());
                                for it in items {
                                    match Rational::parse(it) {
                                        Some(r) => out.push(r),
                                        None => return bad(line, "`values` holds non-negative numbers"),
                                    }
                                }
                                values = Some(out);
                            }
                            ("values", _) => return bad(line, "`values` must be a list of numbers, one per grid point"),
                            _ => return bad(line, format!("the coefficient `{name}` has the unknown entry `{k}` (`values`, `reference`)")),
                        }
                    }
                    if values.is_none() {
                        return bad(line, format!("the coefficient `{name}` needs `values`, one number per grid point"));
                    }
                    coefficients.push((name.to_string(), reference, values, line));
                }
                _ => coefficients.push((name.to_string(), Some(rational(&v, line, name)?), None, line)),
            },
            ("boundary", "kind") => match Boundary::from_name(string(&v, line, key)?) {
                Some(b) => boundary = b,
                None => return bad(line, "`kind` must be \"insulated\", \"fixed\" or \"periodic\""),
            },
            ("geometry", "kind") => match string(&v, line, key)? {
                "box" => {}
                "voxel_file" => voxel_kind = true,
                _ => return bad(line, "`kind` must be \"box\" or \"voxel_file\""),
            },
            ("geometry", "file") => voxel_path = Some(string(&v, line, key)?.to_string()),
            ("geometry", "sha256") => {
                let h = string(&v, line, key)?;
                if h.len() != 64 || !h.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
                    return bad(line, "`sha256` must be 64 hexadecimal digits in lower case");
                }
                voxel_hash = Some(h.to_string());
            }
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
    instance.local_time_steps = local_time_steps;
    let points: usize = instance.grid.iter().map(|&n| n as usize).product();
    for (name, reference, values, line) in coefficients {
        match values {
            None => instance = instance.with(&name, reference.expect("a uniform coefficient has its value")),
            Some(values) => {
                if values.len() != points {
                    return bad(line, format!("the coefficient `{name}` has {} values for {points} grid points", values.len()));
                }
                // without a reference of its own: the largest value
                let reference = reference.unwrap_or_else(|| values.iter().copied().max().expect("a grid has a point"));
                instance.coefficients.insert(name, crate::template::Coefficient { reference, values: Some(values) });
            }
        }
    }
    if schedule.iter().any(|(_, v)| v.len() != instance.grid.len()) {
        return Err(GraphError::new("[flow]", "a row of `velocity_schedule` needs a step and one speed per axis of the grid"));
    }
    if let Some((0, first)) = schedule.first() {
        match &velocity {
            Some(v) if v != first => return Err(GraphError::new("[flow]", "`velocity` and the row of step 0 of `velocity_schedule` differ")),
            _ => velocity = Some(first.clone()),
        }
    }
    let mut velocity_schedule = crate::flow_run::FlowSchedule::default();
    for (step, v) in &schedule {
        let mut at = crate::flow_run::Velocity { speed: [Rational::ZERO; 3], negative: [false; 3] };
        for (a, (speed, negative)) in v.iter().enumerate() {
            at.speed[a] = *speed;
            at.negative[a] = *negative;
        }
        velocity_schedule.entries.push((*step, at));
    }
    if let Some(v) = velocity {
        if v.len() != instance.grid.len() {
            return Err(GraphError::new("[flow]", "`velocity` needs one speed per axis of the grid"));
        }
        for (a, (speed, negative)) in v.into_iter().enumerate() {
            instance = instance.with(["u_x", "u_y", "u_z"][a], speed);
            instance.flow_negative[a] = negative;
        }
    }
    // sensors and zones on grid points of the first field
    {
        let nd = instance.grid.len();
        let g: Vec<u64> = instance.grid.iter().map(|&x| x as u64).collect();
        let index = |c: &[u64]| -> Option<usize> {
            if c.len() != nd || c.iter().zip(&g).any(|(x, n)| x >= n) {
                return None;
            }
            let (x, y, z) = (c[0], c.get(1).copied().unwrap_or(0), c.get(2).copied().unwrap_or(0));
            Some((x + g[0] * (y + g.get(1).copied().unwrap_or(1) * z)) as usize)
        };
        let mut marks: alloc::collections::BTreeMap<usize, crate::template::PointMark> = alloc::collections::BTreeMap::new();
        let blank = |point: usize| crate::template::PointMark { field: 0, point, sensor: None, zone: None, pin: None };
        for (kind, rows, line) in &sensors {
            for row in rows {
                let Some(p) = index(row) else { return bad(*line, "a sensor's place is one index per axis, inside the grid") };
                marks.entry(p).or_insert_with(|| blank(p)).sensor = Some(kind.clone());
            }
        }
        for (name, rows, line) in &zones {
            for row in rows {
                if row.len() != 2 * nd || (0..nd).any(|a| row[a] > row[nd + a] || row[nd + a] >= g[a]) {
                    return bad(*line, "a zone's box is a lower and an upper corner inside the grid");
                }
                let range = |a: usize| if a < nd { row[a]..=row[nd + a] } else { 0..=0 };
                for z in range(2) {
                    for y in range(1) {
                        for x in range(0) {
                            let p = index(&[x, y, z][..nd]).expect("inside the grid");
                            marks.entry(p).or_insert_with(|| blank(p)).zone = Some(name.clone());
                        }
                    }
                }
            }
        }
        instance.marks = marks.into_values().collect();
        instance.timescale_s = timescale;
    }
    let kind = kind.ok_or_else(|| missing("kind"))?;
    if crate::entries::equation_template(&kind, source_every).is_none() {
        return Err(GraphError::new("[problem]", format!("`kind` \"{kind}\" is not one of {}", crate::entries::EQUATIONS.join(", "))));
    }
    // what the equation does not read would be accepted and change nothing: a misspelled name, or a setting of
    // another equation
    let names = crate::entries::equation_template(&kind, source_every).expect("checked above").coefficient_names(instance.grid.len());
    if let Some(name) = instance.coefficients.keys().find(|n| !names.contains(n)) {
        if ["u_x", "u_y", "u_z"].contains(&name.as_str()) {
            return Err(GraphError::new("[flow]", format!("the equation \"{kind}\" has no velocity to give")));
        }
        let known = if names.is_empty() { "none".to_string() } else { names.join(", ") };
        return Err(GraphError::new("[coefficients]", format!("the equation \"{kind}\" on this grid does not use `{name}` (it uses: {known})")));
    }
    if source_every != 1 && kind != "one_way_pair" {
        return Err(GraphError::new("[problem]", "`source_every` belongs to the kind \"one_way_pair\""));
    }
    if !velocity_schedule.entries.is_empty() && kind != "advection_upwind" {
        return Err(GraphError::new("[flow]", "`velocity_schedule` belongs to the kind \"advection_upwind\""));
    }
    let voxel = match (voxel_kind, voxel_path, voxel_hash) {
        (true, Some(file), Some(sha256)) => Some(VoxelFile { file, sha256 }),
        (true, _, _) => return Err(GraphError::new("[geometry]", "`kind = \"voxel_file\"` needs `file` and `sha256`")),
        (false, None, None) => None,
        (false, _, _) => return Err(GraphError::new("[geometry]", "`file` and `sha256` belong to `kind = \"voxel_file\"`")),
    };
    let initial_file = match (initial_path, initial_hash) {
        (Some(_), _) if initial_pattern => return Err(GraphError::new("[initial]", "give `pattern` or `file`, not both")),
        (Some(file), Some(sha256)) => Some(VoxelFile { file, sha256 }),
        (None, None) => None,
        _ => return Err(GraphError::new("[initial]", "`file` and `sha256` go together")),
    };
    // `lbm` on a 2D grid is the nine-direction method: the two names are one problem, which the runs know as `lbm`
    let kind = if kind == "lbm2d" && instance.grid.len() == 2 { "lbm".to_string() } else { kind };
    Ok(ProblemFile { kind, instance, steps: steps.ok_or_else(|| missing("steps"))?, source_every, initial, velocity_schedule, voxel, initial_file, initial_values: None, voxel_bytes: None })
}

/// Reads a problem file from disk. A file that cannot be read is an `E_BAD_INPUT` too.
#[cfg(feature = "std")]
pub fn read_file(path: &std::path::Path) -> Result<ProblemFile, GraphError> {
    let mut problem = match std::fs::read_to_string(path) {
        Ok(text) => parse(&text)?,
        Err(e) => return Err(GraphError::new(format!("{}", path.display()), format!("cannot read the file: {e}"))),
    };
    if let Some(v) = problem.voxel.clone() {
        // a relative path is relative to the problem file
        let at = path.parent().map_or_else(|| std::path::PathBuf::from(&v.file), |dir| dir.join(&v.file));
        let bytes = std::fs::read(&at).map_err(|e| GraphError::new(format!("{}", at.display()), format!("cannot read the voxel file: {e}")))?;
        problem.apply_voxels(&bytes)?;
    }
    if let Some(v) = problem.initial_file.clone() {
        let at = path.parent().map_or_else(|| std::path::PathBuf::from(&v.file), |dir| dir.join(&v.file));
        let bytes = std::fs::read(&at).map_err(|e| GraphError::new(format!("{}", at.display()), format!("cannot read the file of initial values: {e}")))?;
        problem.apply_initial(&bytes)?;
    }
    Ok(problem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcg;
    use alloc::vec;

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

    /// A coefficient per place and the local time steps: the same instance as in code.
    #[test]
    fn a_coefficient_per_place() {
        let r = |n, d| Rational::new(n, d).unwrap();
        let text = "[problem]\nkind = \"heat\"\ngrid = [6]\nspacing = 1\ndt = 1\nsteps = 1\nlocal_time_steps = true\n\n[coefficients]\nalpha = { values = [0.25, 0.25, 0.25, 2, 0.125, 0.125], reference = 0.25 }\n";
        let f = parse(text).unwrap();
        let mut inst = ProblemInstance::new(&[6], r(1, 1), r(1, 1));
        inst.local_time_steps = true;
        let values = vec![r(1, 4), r(1, 4), r(1, 4), r(2, 1), r(1, 8), r(1, 8)];
        inst.coefficients.insert("alpha".to_string(), crate::template::Coefficient { reference: r(1, 4), values: Some(values) });
        assert_eq!(f.instance, inst);
        let made = f.graph().unwrap();
        assert_eq!(made.substeps, [1, 1, 1, 4, 1, 1]);
        // the face between 1/4 and 2: the harmonic mean 4/9
        assert_eq!(made.graph.coupling(2, 3).unwrap().strength(), r(4, 9));
        // without a reference: the largest value
        let plain = parse(&text.replace(", reference = 0.25", "").replace("local_time_steps = true\n", "")).unwrap();
        assert_eq!(plain.instance.coefficients["alpha"].reference, r(2, 1));
        assert!(!plain.instance.local_time_steps);
        for (wrong, why) in [
            ("alpha = { values = [0.25, 0.25] }", "6 grid points"),
            ("alpha = { reference = 1 }", "needs `values`"),
            ("alpha = { values = [1, 1, 1, 1, 1, 1], other = 2 }", "unknown entry"),
            ("alpha = { values = [1, 1, 1, 1, 1, 1]", "close on the same line"),
        ] {
            let t = format!("[problem]\nkind = \"heat\"\ngrid = [6]\nspacing = 1\ndt = 1\nsteps = 1\n[coefficients]\n{wrong}\n");
            let e = parse(&t).unwrap_err();
            assert!(e.place == "line 8" && e.reason.contains(why), "{wrong}: {e}");
        }
    }

    /// Initial values from a file: checked by length, hash and finiteness.
    #[test]
    fn initial_values_from_a_file() {
        let values: Vec<f64> = (0..6).map(|i| 0.5 + i as f64).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        let hash = crate::sha256::sha256_hex(&bytes);
        let text = |initial: &str| format!("[problem]\nkind = \"heat\"\ngrid = [3, 2]\nspacing = 1\ndt = 0.1\nsteps = 1\n[coefficients]\nalpha = 1\n[initial]\n{initial}\n");
        let mut f = parse(&text(&format!("file = \"start.f64\"\nsha256 = \"{hash}\""))).unwrap();
        assert!(f.initial_state().unwrap_err().reason.contains("not loaded"));
        assert!(f.apply_initial(&bytes[..40]).unwrap_err().reason.contains("40 bytes"));
        let mut other = bytes.clone();
        other[0] ^= 1;
        assert!(f.apply_initial(&other).unwrap_err().reason.contains("SHA-256"));
        f.apply_initial(&bytes).unwrap();
        assert_eq!(f.initial_state().unwrap(), values);
        // the values are not part of the instance: the same graph as with a pattern
        let plain = parse(&text("pattern = \"zero\"")).unwrap();
        assert_eq!(f.instance, plain.instance);
        assert_eq!(plain.initial_state().unwrap(), vec![0.0; 6]);
        assert_eq!(parse(&text("")).unwrap().initial_state().unwrap(), [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        // a value that is not finite
        let nan: Vec<u8> = (0..6).flat_map(|i| if i == 4 { f64::NAN } else { 1.0 }.to_le_bytes()).collect();
        let mut g = parse(&text(&format!("file = \"start.f64\"\nsha256 = \"{}\"", crate::sha256::sha256_hex(&nan)))).unwrap();
        assert!(g.apply_initial(&nan).unwrap_err().reason.contains("grid point 4"));
        assert!(parse(&text("file = \"start.f64\"")).unwrap_err().reason.contains("go together"));
        assert!(parse(&text(&format!("pattern = \"zero\"\nfile = \"start.f64\"\nsha256 = \"{hash}\""))).unwrap_err().reason.contains("not both"));
        assert!(plain.clone().apply_initial(&bytes).is_err());
    }

    /// Every equation by name: the same graph and hashes from the file as from the same values in code.
    #[test]
    fn every_equation_can_be_named() {
        use crate::template::equations;
        let r = |n, d| Rational::new(n, d).unwrap();
        let base = || ProblemInstance::new(&[16, 12], r(1, 20), r(1, 1000));
        let file = |kind: &str, extra_problem: &str, coefficients: &str, rest: &str| {
            format!("[problem]\nkind = \"{kind}\"\ngrid = [16, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 10\n{extra_problem}\n[coefficients]\n{coefficients}\n{rest}")
        };
        let mut back = base().with("u_x", r(10, 1)).with("u_y", r(2, 1));
        back.flow_negative[1] = true;
        let mut fixed = base();
        fixed.boundary = Boundary::Fixed;
        let cases: Vec<(String, Template, ProblemInstance)> = vec![
            (file("vibration", "", "k = 40000\nm = 1", ""), equations::vibration(), base().with("k", r(40000, 1)).with("m", r(1, 1))),
            (file("lbm", "", "tau = 0.8", ""), equations::lbm2d(), base().with("tau", r(4, 5))),
            (
                file("anisotropic_diffusion", "", "alpha_x = 0.5\nalpha_y = 0.05", ""),
                equations::anisotropic_diffusion(),
                base().with("alpha_x", r(1, 2)).with("alpha_y", r(1, 20)),
            ),
            (file("advection_upwind", "", "", "[flow]\nvelocity = [10, -2]\n"), equations::advection_upwind(), back),
            (file("poisson", "", "", "[boundary]\nkind = \"fixed\"\n"), equations::poisson(), fixed),
            (file("fourth_order", "", "kappa = 0.00000005", ""), equations::fourth_order(), base().with("kappa", r(1, 20_000_000))),
            (
                file("one_way_pair", "source_every = 4", "alpha = 0.5\nalpha_source = 0.05\ngamma = 2", ""),
                equations::one_way_pair(4),
                base().with("alpha", r(1, 2)).with("alpha_source", r(1, 20)).with("gamma", r(2, 1)),
            ),
        ];
        let mut hashes = Vec::new();
        for (text, template, inst) in cases {
            let f = parse(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            let from_file = f.graph().unwrap();
            let from_code = crate::template::instantiate(&template, &inst).unwrap();
            assert_eq!(dcg::sha256_hex(&from_file.graph), dcg::sha256_hex(&from_code.graph), "{}", f.kind);
            assert_eq!(from_file.instance_sha256, from_code.instance_sha256, "{}", f.kind);
            assert_eq!(from_file.template_sha256, from_code.template_sha256, "{}", f.kind);
            hashes.push(dcg::sha256_hex(&from_file.graph));
        }
        hashes.sort();
        hashes.dedup();
        assert_eq!(hashes.len(), 7);
    }

    #[test]
    fn initial_patterns_and_extras() {
        let f = parse(FILE).unwrap();
        assert_eq!((f.initial, f.source_every), (Initial::CentreBlock, 1));
        // 16 x 12: the block is x in 5..10, y in 4..8
        assert_eq!(f.initial.value(&[16, 12], [5, 4, 0]), 1.0);
        assert_eq!(f.initial.value(&[16, 12], [4, 4, 0]), 0.0);
        assert_eq!(f.initial.value(&[16, 12], [9, 8, 0]), 0.0);
        assert_eq!(Initial::CentreBlock.value(&[2], [0, 0, 0]), 1.0);
        let zero = parse(&format!("{FILE}\n[initial]\npattern = \"zero\"\n")).unwrap();
        assert_eq!(zero.initial, Initial::Zero);
        // the pattern does not change the graph or the instance
        assert_eq!(zero.graph().unwrap(), f.graph().unwrap());
        assert!(parse(&format!("{FILE}\n[initial]\npattern = \"waves\"\n")).is_err());
        assert!(parse(&format!("{FILE}\n[initial]\nfile = \"u0.bin\"\n")).unwrap_err().reason.contains("go together"));
        assert!(parse(&FILE.replace("steps = 1000", "steps = 1000\nsource_every = 2")).is_err());
        assert!(parse(&format!("{FILE}\n[flow]\nvelocity = [1]\n")).is_err());
    }

    #[test]
    fn a_velocity_schedule_is_read() {
        let text = "[problem]\nkind = \"advection_upwind\"\ngrid = [16, 12]\nspacing = 0.05\ndt = 0.001\nsteps = 100\n[flow]\nvelocity_schedule = [[0, 10, 0], [50, -10, 2.5]]\n";
        let f = parse(text).unwrap();
        let s = &f.velocity_schedule.entries;
        assert_eq!(s.len(), 2);
        assert_eq!((s[1].0, s[1].1.speed[0], s[1].1.negative, s[1].1.speed[1]), (50, Rational::from_int(10), [true, false, false], Rational::new(5, 2).unwrap()));
        // the row of step 0 is the instance's velocity: the graph is that of `velocity = [10, 0]`
        let plain = parse(&text.replace("velocity_schedule = [[0, 10, 0], [50, -10, 2.5]]", "velocity = [10, 0]")).unwrap();
        assert_eq!(dcg::sha256_hex(&f.graph().unwrap().graph), dcg::sha256_hex(&plain.graph().unwrap().graph));
        assert!(plain.velocity_schedule.entries.is_empty());
        assert!(parse(&text.replace("[50, -10, 2.5]", "[50, -10]")).is_err());
        assert!(parse(&text.replace("[50,", "[0,")).is_err());
        assert!(parse(&text.replace("[flow]", "[flow]\nvelocity = [5, 0]")).is_err());
        assert!(parse(&text.replace("advection_upwind", "heat")).is_err());
    }

    #[test]
    fn sensors_zones_and_a_time_scale_are_read() {
        let text = format!("{FILE}\n[sensors]\ntemperature = [[3, 4], [10, 2]]\n[zones]\nroom-a = [[0, 0, 7, 11]]\nroom-b = [[8, 0, 15, 11]]\n[couplings]\ntimescale_s = 0.5\n");
        let f = parse(&text).unwrap();
        let g = f.graph().unwrap().graph;
        assert_eq!(g.sensors(), [(10 + 16 * 2, "temperature"), (3 + 16 * 4, "temperature")]);
        assert_eq!(g.zones().len(), 16 * 12);
        assert_eq!((g.unit(0).zone.as_deref(), g.unit(8).zone.as_deref()), (Some("room-a"), Some("room-b")));
        assert!(g.couplings().iter().all(|c| c.timescale_s == crate::coupling::Timescale::Seconds(Rational::new(1, 2).unwrap())));
        // the same marks in code give the same hashes
        let mut inst = parse(FILE).unwrap().instance;
        inst.marks = f.instance.marks.clone();
        inst.timescale_s = f.instance.timescale_s;
        assert_eq!(inst.sha256_hex(), f.instance.sha256_hex());
        assert!(parse(&text.replace("[10, 2]", "[16, 2]")).is_err());
        assert!(parse(&text.replace("[0, 0, 7, 11]", "[0, 0, 7]")).is_err());
        assert!(parse(&text.replace("timescale_s = 0.5", "timescale_s = 0")).is_err());
        assert_eq!(parse(&text.replace("timescale_s = 0.5", "timescale_s = \"inf\"")).unwrap().instance.timescale_s, Some(crate::coupling::Timescale::Inf));
    }

    #[test]
    fn bad_files_are_refused_with_the_line() {
        let e = parse(&FILE.replace("steps = 1000", "steps = many")).unwrap_err();
        assert_eq!((e.code, e.place.as_str()), ("E_BAD_INPUT", "line 7"));
        assert!(parse(&FILE.replace("\"heat\"", "\"soup\"")).is_err());
        assert!(parse(&FILE.replace("dt = 0.001", "")).unwrap_err().reason.contains("dt"));
        assert!(parse(&FILE.replace("dt = 0.001", "dt = -0.001")).is_err());
        assert!(parse(&FILE.replace("[geometry]", "[weather]")).is_err());
        assert!(parse(&FILE.replace("\"box\"", "\"voxel_file\"")).unwrap_err().reason.contains("needs `file` and `sha256`"));
        assert!(parse(&FILE.replace("alpha = 0.5", "alpha = \"alpha.csv\"")).unwrap_err().reason.contains("not read from files yet"));
        assert!(parse(&FILE.replace("alpha = 0.5", "alpha = 0.5\nalpha = 0.6")).is_err());
        assert!(parse(&FILE.replace("spacing = 0.05", "colour = 3")).is_err());
        // the solver's coefficient is missing: the graph cannot be made
        assert!(parse(&FILE.replace("alpha = 0.5", "")).unwrap().graph().is_err());
    }
}
