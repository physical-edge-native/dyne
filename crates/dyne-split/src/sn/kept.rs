//! What a conversion's output directory keeps so that it can be made again, and `dyne replace` on it (issue #561).
//!
//! A conversion is deterministic: the same input, device map and options give the same bytes. So the directory
//! need not hold the converted model in a form that can be read back; it holds what the model is made from.
//! [`FILE`] keeps the command's options, and `conversion/` the files they named. [`replace`] makes the conversion
//! again, checks that it gives the directory's `plan.json` byte for byte, puts the classical solver in place
//! ([`Converted::replace_solver`]) and writes the directory. Replacements are kept too and made again in their
//! order. Making a conversion again takes as long as it did, training included.
//!
//! Of an ONNX model that was converted from recorded pairs the directory has the pairs, and the model's form in
//! `original.json`; the model itself is not needed to make the conversion again. Nothing is kept of a conversion that keeps an
//! ONNX model's weights ([`crate::sn::inherit`] can be made again from its own files).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::format;
use std::path::Path;
use std::string::{String, ToString};
use std::vec::Vec;

use crate::commands::Input;
use crate::device_map::DeviceMapInput;
use crate::error::{Json, SplitError, SplitResult};
use crate::sn::{command, Converted, Original};

/// The options of the conversion, in its output directory.
pub const FILE: &str = "conversion.json";

/// The options that name a file, and the file's name under `conversion/`.
const FILES: [(&str, &str); 3] = [("--data", "conversion/data"), ("--places-file", "conversion/places"), ("--elements-file", "conversion/elements")];

/// Everything [`FILE`] and `conversion/` hold.
struct Kept {
    options: Vec<(String, String)>,
    flags: Vec<String>,
    /// The parts whose solver was replaced, in order, each with the text of the problem that gives the solver.
    replaced: Vec<(usize, String)>,
    /// The copies of the files the options name.
    copies: Vec<(String, Vec<u8>)>,
}

fn bad(why: impl Into<String>) -> SplitError {
    SplitError::bad_input(FILE, why)
}

fn solver_file(k: usize) -> String {
    format!("conversion/solver-{k:04}.toml")
}

impl Kept {
    /// The files to write into the output directory.
    fn files(&self) -> Vec<(String, Vec<u8>)> {
        let text = |s: &str| Json::Str(s.to_string());
        let json = Json::object([
            ("options", Json::Array(self.options.iter().map(|(k, v)| Json::Array([text(k), text(v)].into())).collect())),
            ("flags", Json::Array(self.flags.iter().map(|f| text(f)).collect())),
            ("replaced", Json::Array(self.replaced.iter().enumerate().map(|(k, (part, _))| Json::Array([Json::UInt(*part as u64), text(&solver_file(k))].into())).collect())),
        ]);
        let mut files = self.copies.clone();
        files.push((FILE.to_string(), format!("{}\n", json.to_json()).into_bytes()));
        files.extend(self.replaced.iter().enumerate().map(|(k, (_, problem))| (solver_file(k), problem.clone().into_bytes())));
        files
    }

    fn read(dir: &Path) -> SplitResult<Kept> {
        let path = dir.join(FILE);
        let text = std::fs::read_to_string(&path).map_err(|e| SplitError::io(&path, &e))?;
        let v = crate::json::parse(&text).map_err(|_| bad("not JSON"))?;
        let list = |key: &str| v.get(key).and_then(|x| x.as_arr()).ok_or_else(|| bad(format!("{key:?} is a list")));
        let string = |x: &crate::json::Value| x.as_str().map(str::to_string).ok_or_else(|| bad("a text is expected"));
        let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
        let mut kept = Kept { options: Vec::new(), flags: list("flags")?.iter().map(string).collect::<SplitResult<_>>()?, replaced: Vec::new(), copies: Vec::new() };
        for pair in list("options")? {
            let [k, x] = pair.as_arr().unwrap_or(&[]) else { return Err(bad("options holds pairs")) };
            kept.options.push((string(k)?, string(x)?));
        }
        for (k, pair) in list("replaced")?.iter().enumerate() {
            let part = pair.as_arr().and_then(|p| p.first()).and_then(|p| p.as_u64()).ok_or_else(|| bad("replaced holds pairs of a part and a file"))?;
            let problem = String::from_utf8(read(&solver_file(k))?).map_err(|_| SplitError::bad_input(solver_file(k), "not text"))?;
            kept.replaced.push((part as usize, problem));
        }
        for (option, name) in FILES {
            if kept.options.iter().any(|(k, _)| k == option) {
                kept.copies.push((name.to_string(), read(name)?));
            }
        }
        Ok(kept)
    }
}

/// The options and flags of a command as the text of a file: a device map given as a file is left out (it is the
/// directory's device.yaml), and so is the output.
pub(crate) fn options_text(options: &[(&str, &str)], flags: &[&str]) -> String {
    let text = |s: &str| Json::Str(s.to_string());
    let json = Json::object([
        ("options", Json::Array(options.iter().filter(|(k, v)| keeps(k, v)).map(|(k, v)| Json::Array([text(k), text(v)].into())).collect())),
        ("flags", Json::Array(flags.iter().map(|f| text(f)).collect())),
    ]);
    format!("{}\n", json.to_json())
}

/// Reads [`options_text`] back; `file` is its name, for the errors.
pub(crate) fn options_of(file: &str, text: &str) -> SplitResult<(Vec<(String, String)>, Vec<String>)> {
    let bad = || SplitError::bad_input(file, "an object with `options`, a list of pairs of texts, and `flags`, a list of texts");
    let v = crate::json::parse(text).map_err(|_| bad())?;
    let string = |x: &crate::json::Value| x.as_str().map(str::to_string).ok_or_else(bad);
    let list = |key: &str| v.get(key).and_then(|x| x.as_arr()).ok_or_else(bad);
    let options = list("options")?.iter().map(|p| match p.as_arr() { Some([k, x]) => Ok((string(k)?, string(x)?)), _ => Err(bad()) }).collect::<SplitResult<_>>()?;
    Ok((options, list("flags")?.iter().map(string).collect::<SplitResult<_>>()?))
}

/// Whether an option is kept: not the output, and a device map only as a number of devices.
pub(crate) fn keeps(k: &str, v: &str) -> bool {
    !["-o", "--output"].contains(&k) && (!["--devices", "--nodes"].contains(&k) || (!v.is_empty() && v.bytes().all(|c| c.is_ascii_digit())))
}

/// The files that keep a conversion made with these options; none for an input the directory does not hold.
pub fn files_of(options: &[(&str, &str)], flags: &[&str], input: &Input) -> SplitResult<Vec<(String, Vec<u8>)>> {
    if !matches!(input, Input::Problem { .. } | Input::Network { .. } | Input::Operators { .. }) {
        return Ok(Vec::new());
    }
    files_for(options, flags)
}

/// [`files_of`] for a conversion that is made again from its options and the files they name.
pub(crate) fn files_for(options: &[(&str, &str)], flags: &[&str]) -> SplitResult<Vec<(String, Vec<u8>)>> {
    let mut kept = Kept { options: Vec::new(), flags: flags.iter().map(|f| f.to_string()).collect(), replaced: Vec::new(), copies: Vec::new() };
    // the output is the directory itself, and a device map given as a file is its device.yaml; a map generated
    // from a number of devices is another input in the plan, so the number is kept
    for &(k, v) in options.iter().filter(|(k, v)| keeps(k, v)) {
        match FILES.iter().find(|(option, _)| *option == k) {
            Some((_, name)) => {
                kept.copies.push((name.to_string(), std::fs::read(v).map_err(|e| SplitError::io(Path::new(v), &e))?));
                kept.options.push((k.to_string(), name.to_string()));
            }
            None => kept.options.push((k.to_string(), v.to_string())),
        }
    }
    Ok(kept.files())
}

/// One step of the problem in `text` ([`command::problem_step`]), in the number format of `c`, and the name of its equation.
fn solver_of(text: &str, place: &str, c: &Converted) -> SplitResult<(Original, String)> {
    let file = crate::problem_file::parse(text).map_err(SplitError::from)?;
    let mut step = command::problem_model(&file).map_err(|mut e| {
        e.message = format!("{place}: {}", e.message);
        e
    })?;
    command::in_format(&mut step, c.model.format);
    Ok((step, file.kind))
}

/// What was converted: an input of the command, or a model known through recorded pairs with the names and sizes of its outputs.
enum Converting {
    Given(Input),
    Recorded(Original, Vec<(String, usize)>),
}

/// The recorded model that `original.json` describes.
fn recorded(text: &str) -> SplitResult<Converting> {
    let wrong = || SplitError::bad_input("original.json", "`format`, `inputs`, `outputs` and `output_tensors` of the converted model are expected (a directory that an older version of Dyne wrote lacks some: convert the model again)");
    let v = crate::json::parse(text).map_err(|_| wrong())?;
    let number = |x: Option<&crate::json::Value>| x.and_then(|x| x.as_u64()).map(|n| n as usize).ok_or_else(wrong);
    let format = v.get("format").and_then(|f| f.as_str()).and_then(|f| [crate::num::Format::F32, crate::num::Format::F64].into_iter().find(|x| x.name() == f)).ok_or_else(wrong)?;
    let tensors = v.get("output_tensors").and_then(|t| t.as_arr()).ok_or_else(wrong)?;
    let tensors = tensors.iter().map(|t| match t.as_arr() { Some([name, n]) => Ok((name.as_str().ok_or_else(wrong)?.to_string(), number(Some(n))?)), _ => Err(wrong()) }).collect::<SplitResult<_>>()?;
    Ok(Converting::Recorded(Original::Recorded { format, inputs: number(v.get("inputs"))?, outputs: number(v.get("outputs"))? }, tensors))
}

/// `dyne replace out/ --part N --solver problem.toml` on the output of a conversion: part `N`'s small model is
/// replaced by one step of the problem's solver behind the same interface. See the module's description;
/// the errors are [`Converted::replace_solver`]'s, `E_BAD_INPUT` for a directory without [`FILE`], and
/// `E_PLAN_INVALID` when the conversion made again is not the one in the directory. Nothing is changed then.
pub fn replace(dir: &Path, part: usize, solver: &Path) -> SplitResult<String> {
    if !dir.join(FILE).exists() {
        return Err(SplitError::bad_input("--solver", format!("a problem file as the solver is for the output of a conversion (--ai-mode structure-native) that is made again from its own files, which has {FILE}; {} has none", dir.display())));
    }
    let mut kept = Kept::read(dir)?;
    let text = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| SplitError::io(&dir.join(name), &e));
    let input = if dir.join("problem.toml").exists() {
        let text = text("problem.toml")?;
        // one step of the problem is what was converted: its initial values are not needed
        let file = crate::problem_file::parse(&text).map_err(SplitError::from)?;
        if file.voxel.is_some() {
            return Err(SplitError::mode_unsupported("replace", "the directory does not hold the problem's voxel file"));
        }
        Converting::Given(Input::Problem { file, text })
    } else if dir.join("original.json").exists() {
        recorded(&text("original.json")?)?
    } else {
        Converting::Given(Input::Network { bytes: std::fs::read(dir.join("model.dynm")).map_err(|e| SplitError::io(&dir.join("model.dynm"), &e))? })
    };
    let devices = match kept.options.iter().find(|(k, _)| k == "--devices" || k == "--nodes") {
        Some((_, n)) => DeviceMapInput::from_arg(Some(n))?,
        None => DeviceMapInput::from_yaml(&text("device.yaml")?)?,
    };
    let at: Vec<(String, String)> = kept
        .options
        .iter()
        .map(|(k, v)| (k.clone(), if FILES.iter().any(|(option, _)| option == k) { dir.join(v).display().to_string() } else { v.clone() }))
        .collect();
    let options: Vec<(&str, &str)> = at.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let flags: Vec<&str> = kept.flags.iter().map(String::as_str).collect();
    let settings = crate::commands::partition_settings(&options, &flags)?;
    let mut arguments = command::arguments(&|name| options.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string()), &|name| flags.contains(&name))?;
    let (mut converted, mut original) = match input {
        Converting::Given(input) => {
            let converted = command::partition(&input, &devices, &arguments, &settings.matcher)?;
            let declared = arguments.places_file.as_ref().map(|p| std::fs::read_to_string(p).map_err(|e| SplitError::io(Path::new(p), &e)).and_then(|t| crate::sn::Places::from_text(&t))).transpose()?;
            (converted, command::original(&input, arguments.places, declared)?.0)
        }
        Converting::Recorded(original, outputs) => {
            arguments.settings.outputs = outputs;
            (command::from_recorded(&original, &devices, &arguments, &settings.matcher)?.0, original)
        }
    };
    if converted.settings.problem {
        command::in_format(&mut original, converted.model.format);
    }
    for (k, (part, problem)) in kept.replaced.iter().enumerate() {
        converted = converted.replace_solver_by(*part, &solver_of(problem, &solver_file(k), &converted)?.0, &original)?;
    }
    let (mut again, _) = command::with_saves(converted.clone(), &options, &flags, !kept.replaced.is_empty())?;
    let said = text("plan.json")?;
    // (the records of files for boards are made when the directory is written)
    crate::board_files::taken_over(&crate::plan::PartitionPlan::from_json(&said)?, &mut again.plan);
    if again.plan_json() != said {
        return Err(SplitError::plan_invalid("REQ-DET-1", "plan.json", format!("converting the model again with the settings in {FILE} gives another plan: this one was changed, or another version of Dyne wrote it. Convert the model again with `dyne partition` into a new directory, and replace the part there")));
    }
    let problem = std::fs::read_to_string(solver).map_err(|e| SplitError::io(solver, &e))?;
    let (step, kind) = solver_of(&problem, &solver.display().to_string(), &converted)?;
    let after = converted.replace_solver_by(part, &step, &original)?;
    kept.replaced.push((part, problem));
    let (after, healing) = command::with_saves(after, &options, &flags, true)?;
    let unsaved = if command::saving(&options)?.is_some() && healing.is_none() {
        "its state is not saved any more: that the model may read its own outputs again and again is not shown with this part, so it is used once at a time\n"
    } else {
        ""
    };
    let mut files = kept.files();
    files.extend(healing);
    let more: Vec<(&str, &[u8])> = files.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice())).collect();
    command::update_files(dir, &devices, &after, &more)?;
    // (writing the directory leaves a file alone that is not written again)
    let old = dir.join("healing.yaml");
    if !files.iter().any(|(name, _)| name == "healing.yaml") && old.exists() {
        std::fs::remove_file(&old).map_err(|e| SplitError::io(&old, &e))?;
    }
    Ok(format!(
        "part {part}: the small model replaced by one step of the {kind} solver of {}; {} {:?} -> {:?}\n{unsaved}",
        solver.display(),
        after.equivalence.metric,
        converted.equivalence.value,
        after.equivalence.value
    ))
}
