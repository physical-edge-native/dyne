//! `dyne replace` on a message-passing model that keeps its weights: a physics solver in place of one part of it
//! (issue #606; `docs/design/2027-01-01-solver-in-a-kept-model.md`).
//!
//! Neighbouring parts of such a model exchange vectors that the network made, and a solver has none to give. So the
//! part goes on computing the network in a **strip**: the rows that the other parts' results depend on. With `R` rounds these
//! are the vertices up to `R` edges from the border, and those around the vertices that the global model reads. The solver gives
//! the part's outputs. So
//!
//! - **the other parts keep their bits**: they get the messages they would get without the solver, for the same inputs. Where
//!   the outputs become the next inputs (outside Dyne: `dyne run` runs one inference), that holds for the first use; from
//!   the second on the inputs are others, and with the global model that reaches every part;
//! - the solver reads the physical values next to its border, which the neighbours send once per use, besides the vectors;
//! - what is saved is the network's work outside the strip. With many rounds or a small part the strip is the whole part: then
//!   only the work after the last exchanges is saved, and the command says so.
//!
//! A solver works in physical units and a model in its own. The file `--values` says which number of a vertex is which value
//! of the solver, a line each (`#` starts a comment):
//!
//! ```text
//! # value, input, column [factor offset]: value = factor x number + offset
//! input 0 0 0 10 300
//! # value, output, column [factor offset], or with `change`: value after - value before = factor x number
//! output 0 0 0 0.5 change
//! ```
//!
//! Every value of the solver is read once, and every number of the model's outputs is written once. The vertices are the
//! solver's places: one set of vertices for all inputs and outputs, at the positions of the problem's grid, in any order.
//!
//! The result is another one than the original model's, so its measure on data goes into the plan, as for a conversion
//! that exchanges less.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::{BTreeMap, BTreeSet};
use std::format;
use std::path::Path;
use std::prelude::v1::*;

use crate::commands::Input;
use crate::error::{Json, SplitError, SplitResult};
use crate::plan::PartStrip;
use crate::sn::rows::{self, Division, Number, Program, Solved};
use crate::sn::{command, inherit, Original};

/// The list of the replaced parts in the output directory, and the files of the k-th of them.
pub const FILE: &str = "replaced.json";

fn files(k: usize) -> (String, String) {
    (format!("replaced/{k:04}.toml"), format!("replaced/{k:04}.values"))
}

/// One part's solver: the text of its problem, and of the file that says which numbers of the model are its values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replacement {
    pub part: usize,
    pub problem: String,
    pub values: String,
}

type Numbers = (Vec<Number>, Vec<(Number, bool)>);

/// The lines of a `--values` file for a solver of `count` values per place; see the module's description.
fn numbers(text: &str, count: usize) -> SplitResult<Numbers> {
    let (mut reads, mut writes) = (vec![None; count], vec![None; count]);
    for (k, line) in text.lines().enumerate() {
        let bad = |why: &str| SplitError::bad_input("--values", format!("line {}: {why}", k + 1));
        let mut words: Vec<&str> = line.split('#').next().unwrap_or("").split_whitespace().collect();
        if words.is_empty() {
            continue;
        }
        let change = words.last() == Some(&"change");
        if change {
            words.pop();
        }
        let input = words[0] == "input";
        if !(input || words[0] == "output") || (input && change) || words.len() < 4 || words.len() > if change { 5 } else { 6 } {
            return Err(bad("expected `input VALUE INPUT COLUMN [FACTOR [OFFSET]]`, `output VALUE OUTPUT COLUMN [FACTOR [OFFSET]]` or `output VALUE OUTPUT COLUMN [FACTOR] change`"));
        }
        let whole = |w: &str| w.parse::<usize>().map_err(|_| bad(&format!("{w:?} is no number of a value, an input, an output or a column")));
        let real = |w: Option<&&str>, or: f64| w.map_or(Ok(or), |w| w.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| bad(&format!("{w:?} is not a number"))));
        let (value, n) = (whole(words[1])?, Number { of: whole(words[2])?, column: whole(words[3])?, factor: real(words.get(4), 1.0)?, offset: real(words.get(5), 0.0)? });
        if n.factor == 0.0 {
            return Err(bad("the factor is zero"));
        }
        if value >= count {
            return Err(bad(&format!("the solver has {count} values per place, numbered from 0")));
        }
        let twice = if input { reads[value].replace(n).is_some() } else { writes[value].replace((n, change)).is_some() };
        if twice {
            return Err(bad(&format!("value {value} a second time")));
        }
    }
    let missing = |what: &str| SplitError::bad_input("--values", format!("every value of the solver (there are {count} per place) needs a line that starts with `{what}`"));
    let reads = reads.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| missing("input"))?;
    let writes = writes.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| missing("output"))?;
    Ok((reads, writes))
}

/// The vertex at every place: the same positions, each once.
fn at_places(vertices: &[[f64; 3]], places: &[[f64; 3]]) -> SplitResult<Vec<u32>> {
    // in the same order both lists agree one by one: cells far smaller than the distance of two places, whose edges no usual
    // position lies on
    let extent = places.iter().flatten().fold(0.0f64, |m, c| m.max(c.abs())).max(f64::MIN_POSITIVE);
    let cell = |p: &[f64; 3]| p.map(|c| (c / extent * 1e7 + 0.381_966).floor() as i64);
    let sorted = |list: &[[f64; 3]]| {
        let mut order: Vec<usize> = (0..list.len()).collect();
        order.sort_by_key(|&k| cell(&list[k]));
        order
    };
    let mut out = vec![0u32; places.len()];
    for (v, k) in sorted(vertices).into_iter().zip(sorted(places)) {
        if vertices[v].iter().zip(&places[k]).any(|(a, b)| (a - b).abs() > 1e-6 * extent) {
            let at = |x: &[f64; 3]| Json::Array(x.iter().map(|c| Json::from(format!("{c:?}"))).collect());
            return Err(SplitError::interface_mismatch(Json::object([("vertex", Json::from(v as u64)), ("position", at(&vertices[v]))]), Json::object([("place", Json::from(k as u64)), ("position", at(&places[k]))])));
        }
        out[k] = v as u32;
    }
    Ok(out)
}

/// The solver of `r` for the program `p`, divided as `d` says. `positions`: those of all places, the sets of vertices one after the
/// other (empty: the model was converted without them, and only the number of vertices is compared). `neighbours`: whether
/// two parts talk to each other directly.
pub(crate) fn solved(p: &Program, d: &Division, positions: &[[f64; 3]], r: &Replacement, neighbours: &dyn Fn(usize, usize) -> bool) -> SplitResult<Solved> {
    let part = r.part;
    if part >= d.parts.len() {
        return Err(SplitError::bad_input("--part", format!("part {part}; there are {} parts", d.parts.len())));
    }
    if !d.sending.is_full() {
        return Err(SplitError::mode_unsupported("replace", "a conversion that does not exchange everything in every round (--exchange-every, --global-exchange-every, --exchange-format f16)"));
    }
    let file = crate::problem_file::parse(&r.problem).map_err(SplitError::from)?;
    let (original, places, _) = command::original(&Input::Problem { file, text: r.problem.clone() }, None, None)?;
    let Original::Linear(step) = original else {
        return Err(SplitError::mode_unsupported("replace", "in a model that keeps its weights a part is computed by the solver of a linear equation; airflow is none"));
    };
    let of_places = || SplitError::bad_input("--solver", "a step of the problem does not have the same values before and after it");
    let (count, after) = step.values_per_place(places.len()).ok_or_else(of_places)?;
    if count != after {
        return Err(of_places());
    }
    let (reads, writes) = numbers(&r.values, count)?;
    // one set of vertices for everything that goes in and comes out
    let space = p.shape_of(0).0;
    let all: Vec<usize> = (0..p.inputs).chain(p.outputs.iter().copied()).collect();
    if all.iter().any(|&v| p.shape_of(v).0 != space) {
        return Err(SplitError::mode_unsupported("replace", "the model's inputs and outputs are at different sets of vertices"));
    }
    let width = |v: usize| p.shape_of(v).1.iter().product::<usize>();
    let outside = |what: &str, n: &Number| SplitError::bad_input("--values", format!("the model has no column {} in {what} {}", n.column, n.of));
    if let Some(n) = reads.iter().find(|n| n.of >= p.inputs || n.column >= width(n.of)) {
        return Err(outside("input", n));
    }
    if let Some((n, _)) = writes.iter().find(|(n, _)| n.of >= p.outputs.len() || n.column >= width(p.outputs[n.of])) {
        return Err(outside("output", n));
    }
    let written: BTreeSet<(usize, usize)> = writes.iter().map(|(n, _)| (n.of, n.column)).collect();
    let columns: usize = p.outputs.iter().map(|&v| width(v)).sum();
    if written.len() != columns || writes.len() != columns {
        return Err(SplitError::bad_input("--values", format!("the outputs of the model have {columns} numbers per vertex, and the solver has to give each of them once; the file names {} different ones in {} lines", written.len(), writes.len())));
    }
    // a vertex is a place of the solver
    let rows = p.spaces[space].rows;
    if rows != places.len() {
        return Err(SplitError::interface_mismatch(Json::object([("vertices", Json::from(rows as u64))]), Json::object([("places", Json::from(places.len() as u64))])));
    }
    // (by their positions; a model that was converted without them has its vertices in the solver's order)
    let vertex_of = if positions.is_empty() {
        (0..rows as u32).collect()
    } else {
        let first: usize = p.vertex_spaces().iter().take_while(|&&s| s != space).map(|&s| p.spaces[s].rows).sum();
        at_places(&positions[first..first + rows], &places.pos)?
    };
    let mut place_of = vec![0usize; rows];
    vertex_of.iter().enumerate().for_each(|(k, &v)| place_of[v as usize] = k);
    let own = &d.parts[part].rows[space];
    let step = own
        .iter()
        .flat_map(|&v| (0..count).map(move |c| (v, c)))
        .map(|(v, c)| place_of[v as usize] * count + c)
        .map(|e| (step.constant[e], step.rows[e].iter().map(|&(from, a)| (vertex_of[from / count], from % count, a)).collect()))
        .collect();
    let made = Solved { part, space, reads, writes, step };
    if let Some(q) = made.needs(d).into_keys().find(|&q| !neighbours(part.min(q), part.max(q))) {
        return Err(SplitError::interface_mismatch(Json::object([("part", Json::from(part as u64)), ("neighbours", Json::from("those whose devices talk to each other directly"))]), Json::object([("reads_part", Json::from(q as u64))])));
    }
    Ok(made)
}

/// What is left of the network in a replaced part, for the plan.
pub(crate) fn of_plan(p: &Program, d: &Division, s: &Solved) -> SplitResult<PartStrip> {
    let strip = rows::strip(p, d, s.part)?;
    let (work, work_before) = rows::strip_work(p, d, s.part, &strip);
    let mut vertices: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    for (v, rows) in strip.iter().enumerate() {
        let space = p.shape_of(v).0;
        if p.vertex_spaces().contains(&space) {
            vertices.entry(space).or_default().extend(rows);
        }
    }
    Ok(PartStrip { rounds: p.rounds() as u64, vertices: vertices.values().map(|v| v.len() as u64).sum(), work, work_before })
}

/// The files of the replacements for the output directory.
pub(crate) fn artifacts(list: &[Replacement]) -> Vec<(String, String)> {
    if list.is_empty() {
        return Vec::new();
    }
    let json = Json::Array(list.iter().enumerate().map(|(k, r)| Json::object([("part", Json::from(r.part as u64)), ("solver", Json::from(files(k).0)), ("values", Json::from(files(k).1))])).collect());
    let mut out = vec![(FILE.to_string(), format!("{}\n", json.to_json()))];
    for (k, r) in list.iter().enumerate() {
        out.push((files(k).0, r.problem.clone()));
        out.push((files(k).1, r.values.clone()));
    }
    out
}

/// The replacements an output directory holds; none for a directory without [`FILE`].
pub(crate) fn read(dir: &Path) -> SplitResult<Vec<Replacement>> {
    if !dir.join(FILE).exists() {
        return Ok(Vec::new());
    }
    let text = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let bad = || SplitError::bad_input(FILE, "a list of objects with `part`, `solver` and `values`");
    let v = crate::json::parse(&text(FILE)?).map_err(|_| bad())?;
    v.as_arr()
        .ok_or_else(bad)?
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let part = r.get("part").and_then(|p| p.as_u64()).ok_or_else(bad)? as usize;
            Ok(Replacement { part, problem: text(&files(k).0)?, values: text(&files(k).1)? })
        })
        .collect()
}

/// `dyne replace out/ --part N --solver problem.toml --values FILE --data FILE`. Nothing is changed when it fails.
pub fn replace(dir: &Path, part: usize, solver: &Path, values: Option<&str>, data: Option<&str>) -> SplitResult<String> {
    if inherit::other_form(dir) {
        return Err(SplitError::mode_unsupported("replace", "of the conversions that keep the original's weights, only a message-passing model can have a solver in place of a part"));
    }
    let text = |p: &Path| std::fs::read_to_string(p).map_err(|e| SplitError::io(p, &e));
    let values = values.ok_or_else(|| SplitError::bad_input("--values", "a solver works in physical units and the model in its own: give a file that says which input and output number of a vertex is which value of the solver"))?;
    let data = data.ok_or_else(|| SplitError::bad_input("--data", "with a solver in place of a part the result is another one than the original model's, and its measure goes into the plan: give samples of the input (with the right outputs, or without: then the original's are taken)"))?;
    let mut list = read(dir)?;
    if list.iter().any(|r| r.part == part) {
        return Err(SplitError::bad_input("--part", format!("part {part} has a solver already")));
    }
    let before = inherit::again(dir, &list)?;
    let was = inherit::measure(&before, Path::new(data))?;
    list.push(Replacement { part, problem: text(solver)?, values: text(Path::new(values))? });
    let mut after = inherit::again(dir, &list)?;
    let now = inherit::measure(&after, Path::new(data))?;
    after.plan.guarantees.task_metric = Some(now.clone());
    let staged = crate::error::StagedDir::begin(dir)?;
    staged.write("plan.json", after.plan.to_json().as_bytes())?;
    for (name, text) in &after.artifacts {
        staged.write(name, text.as_bytes())?;
    }
    staged.commit()?;
    let s = after.plan.parts[part].strip.expect("a replaced part has a strip");
    let own = after.part_of_place.iter().filter(|&&q| q == part).count();
    let share = 100.0 * s.work as f64 / s.work_before.max(1) as f64;
    let left = format!("{} of {} operations of the network are left ({share:.0} %), besides the solver's", s.work, s.work_before);
    // (what follows the last exchange is never needed by others, so a little is left out with any number of rounds)
    let saved = if s.vertices == own as u64 { format!("the strip reaches the whole part, and only work after the last exchanges is saved: {left}") } else { left };
    Ok(format!(
        "part {part}: its outputs come from one step of the solver of {}\nthe network goes on in a strip for the other parts, which keep their values bit for bit: {} of the part's {own} vertices ({} rounds); {saved}\n{}: {} -> {}\n",
        solver.display(),
        s.vertices,
        s.rounds,
        now.metric,
        was.value,
        now.value
    ))
}
