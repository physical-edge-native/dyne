//! `dyne partition <input> --ai-mode structure-native`: the conversion as a command (issue #561).
//!
//! ```text
//! dyne partition <input> --devices device.yaml|N --ai-mode structure-native -o out/
//!      [--places NXxNYxNZ | --places-file FILE] [--elements-file FILE [--uneven-places]] [--neighbors coupling|knn:K|radius:R] [--halo H] [--pool P] [--rounds R]
//!      [--data FILE | --data-gen seed=S,count=N[,held_out=M][,distribution=normal|uniform]]
//!      [--metric-threshold X] [--max-steps N] [--max-influence X] [--summary-dim D] [--seed S]
//!      [--global require|forbid] [--direct-conversion allow|forbid] [--share-weights true|false]
//!      [--target kind=wave,c=C,dt=T,spacing=S] [--recurrent] [--allow-unverified]
//! ```
//!
//! **Inputs.** A network (`.dynm`) with as many outputs as inputs: its places are the grid `--places` names
//! (x fastest) or the places a declaration file gives (`--places-file`, [`Places::from_text`]: the vertices of
//! a mesh with their edges, the positions of an image's patches, or any other places); one of the two is
//! required. A problem (`.toml`) of a linear equation ([`LINEAR`]): the original model is one explicit step of the
//! solver, read off by running the single-device solver on unit inputs (a place of a `wave` or a `vibration` has two values,
//! the one now and the one a step earlier); the places, their positions and their
//! couplings are the problem's coupling graph; it computes in the number format of its devices, f32 or f64. Airflow
//! (`lbm`) is no linear equation: a place holds its 9 or 19 populations, and its small model is the solver's own step ([`AirModel`]), or a
//! trained network with `--direct-conversion forbid`; data that are generated are air near rest. An ONNX model (`.onnx`) with places like a network's: it is known
//! through recorded pairs, so `--data` must name a file with its inputs and outputs (`python -m
//! dyne_export.pairs` writes one by running the model in ONNX Runtime).
//!
//! **`--convert-mode solvers`** is for a problem file (`heat`, `advection_upwind`, `lbm`, `wave`, `vibration`) and converts
//! nothing: every part computes with the equation's own solver, and one global model balances what the parts exchange
//! ([`crate::balance`]). In the synchronous mode the result is that of one device, bit for bit. The command line splits such
//! a problem with [`crate::commands::partition`]; the only option is the setting `balance_every`.
//!
//! **`--convert-mode inherit`** keeps the trained weights and formulas of a message-passing model (a graph network
//! over constant lists of edges, `.onnx`) and only divides the work anew ([`crate::sn::inherit`]); it is the default
//! for such a model, and `train` for every other. `--representatives N`: the first N vertices of the mesh are its
//! coarse ones, whose edges the global model computes; at most `--representative-limit` (1/10) of all vertices.
//! To send less, at the price of another result: `--exchange-every N` (neighbours exchange in every Nth round on the mesh and
//! use the last values in between), `--global-exchange-every N` (the same for the global model), `--exchange-format f16`
//! (every number in 16 bits); with any of them `--data` is required, and the plan records the measure on it.
//! `--places-file` gives the position of every vertex, set after set, when there are several sets. `--rate-hz`: how
//! often the model runs, for the plan's traffic (default: 1/3600 with the weights kept; a problem's own step rate; otherwise a neutral 1. The plan's notes say which).
//!
//! **`--limbs-file FILE`** converts the controller of a whole body: a small model per part of the body, trained on the original's
//! outputs ([`crate::sn::limbs`]). Its small models are 256 wide with summaries of 32 numbers and 2 exchanges unless `--width`,
//! `--summary-dim`, `--message-dim` and `--rounds` say otherwise; `--resume DIR` goes on with an earlier training and `--max-cpu-hours` limits all of them.
//!
//! **`--mode realtime`** makes the plan for the real-time mode ([`crate::sn::realtime`]), for trained small models, for a message-passing
//! model that keeps its weights, and for a conversion by roles. A model that goes on from its own output (a problem, or `--recurrent`) needs `--allow-unverified`
//! for it. `--rate-hz` matters there: one over it is the time a use of the model has.
//!
//! **Which place an element belongs to.** Without `--elements-file` the elements stand place by place. The file
//! says otherwise for a model that stores an image colour by colour, or that has inputs or outputs without a place
//! ([`Elements::from_text`]). With `--uneven-places` the places may hold different numbers of elements: a robot's joint
//! and a patch of its camera's image, for example ([`crate::sn::Arrangement::new`]).
//!
//! **The data file** is text or a NumPy array file, by its content ([`Data::from_bytes`]).
//!
//! **`--recovery rollback`**, `--checkpoint-interval N`, `--replicas N`: the values of a model that reads its own
//! outputs are saved every `N` steps on other devices, for `dyne run --runtime` ([`crate::heal_live`]); the plan counts
//! them. A model that keeps nothing from one use to the next has nothing to save, which is an error.
//!
//! **The output directory** holds `plan.json` ([`Converted::plan_json`]), a description and a weights file per
//! part, `global.json` (unless the global model was forbidden), `neighbors.json`, `resource.yaml`, `device.yaml`,
//! `graph.dcg` (the places' coupling graph the split was made from), a copy of the input, and for a network or a
//! problem the options (`conversion.json`, `conversion/`), from which `dyne replace` makes the conversion again
//! ([`crate::sn::kept`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use std::path::Path;
use std::prelude::v1::*;
use std::{format, vec};

use crate::commands::Input;
use crate::device_map::DeviceMapInput;
use crate::error::{Json, SplitError, SplitResult, StagedDir};
use crate::num::Format;
use crate::rational::Rational;
use crate::sn::{convert, inherit, AirModel, Converted, Data, Distribution, Elements, GlobalSetting, LinearModel, Neighbors, Original, Places, Settings, Target};

/// The options of the conversion that take a value, and its flag.
pub const OPTIONS: [&str; 35] =
    ["--convert-mode", "--representatives", "--representative-limit", "--exchange-every", "--global-exchange-every", "--exchange-format", "--limbs-file", "--width", "--message-dim", "--learning-rate", "--resume", "--max-cpu-hours", "--run-lengths", "--late-steps", "--lost-shares", "--rate-hz", "--places-file", "--roles-file", "--elements-file", "--places", "--neighbors", "--halo", "--pool", "--rounds", "--data", "--data-gen", "--metric-threshold", "--max-steps", "--max-influence", "--summary-dim", "--seed", "--global", "--direct-conversion", "--share-weights", "--target"];
pub const FLAGS: [&str; 2] = ["--recurrent", "--uneven-places"];

/// The options as text for the usage line.
pub const USAGE: &str = "[--convert-mode inherit|train|solvers] [--representatives N] [--representative-limit X] [--exchange-every N] [--global-exchange-every N] [--exchange-format f32|f16] [--rate-hz X] [--roles-file FILE] [--limbs-file FILE [--width N] [--message-dim N] [--learning-rate X] [--resume DIR] [--max-cpu-hours X]] [--places NXxNYxNZ | --places-file FILE] [--elements-file FILE [--uneven-places]] [--neighbors coupling|knn:K|radius:R] [--halo H] [--pool P] [--rounds R] [--data FILE | --data-gen seed=S,count=N[,held_out=M][,distribution=normal|uniform]] [--metric-threshold X|none] [--max-steps N] [--max-influence X] [--summary-dim D] [--seed S] [--global require|forbid] [--direct-conversion allow|forbid] [--share-weights true|false] [--target kind=K,c=C,dt=T,spacing=S] [--recurrent]";

fn bad(option: &str, reason: impl Into<String>) -> SplitError {
    SplitError::bad_input(option, reason)
}

fn whole<T: core::str::FromStr>(option: &str, value: &str) -> SplitResult<T> {
    value.parse::<T>().map_err(|_| bad(option, format!("a whole number, not {value:?}")))
}

/// `key=value` pairs separated by commas.
fn pairs<'a>(option: &str, value: &'a str, keys: &[&str]) -> SplitResult<Vec<(&'a str, &'a str)>> {
    let mut out: Vec<(&str, &str)> = Vec::new();
    for item in value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (k, v) = item.split_once('=').ok_or_else(|| bad(option, format!("KEY=VALUE pairs separated by commas, not {item:?}")))?;
        let (k, v) = (k.trim(), v.trim());
        if !keys.contains(&k) {
            return Err(bad(option, format!("{k:?} is not one of {}", keys.join(", "))));
        }
        if out.iter().any(|(seen, _)| *seen == k) {
            return Err(bad(option, format!("{k} is given twice")));
        }
        out.push((k, v));
    }
    Ok(out)
}

/// `--places 8x8` or `--places 8x8x2`: the grid of the places.
pub fn grid_shape(value: &str) -> SplitResult<[usize; 3]> {
    let dims: Vec<&str> = value.split('x').collect();
    if dims.is_empty() || dims.len() > 3 {
        return Err(bad("--places", format!("one to three whole numbers joined by x, not {value:?}")));
    }
    let mut shape = [1usize; 3];
    for (k, d) in dims.iter().enumerate() {
        shape[k] = d.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| bad("--places", format!("one to three whole numbers above 0 joined by x, not {value:?}")))?;
    }
    Ok(shape)
}

/// `--data-gen seed=S,count=N[,held_out=M][,distribution=normal|uniform]`.
pub fn data_gen(value: &str) -> SplitResult<Data> {
    let (mut seed, mut count, mut held_out, mut distribution) = (0u64, None, None, Distribution::Normal);
    for (k, v) in pairs("--data-gen", value, &["seed", "count", "held_out", "distribution"])? {
        match k {
            "seed" => seed = whole("--data-gen seed", v)?,
            "count" => count = Some(whole::<usize>("--data-gen count", v)?),
            "held_out" => held_out = Some(whole::<usize>("--data-gen held_out", v)?),
            _ => distribution = Distribution::from_name(v).ok_or_else(|| bad("--data-gen distribution", format!("normal or uniform, not {v:?}")))?,
        }
    }
    let count = count.ok_or_else(|| bad("--data-gen", "count is required"))?;
    Ok(Data::Generated { seed, count, held_out: held_out.unwrap_or((count / 8).max(1)), distribution })
}

/// `--target kind=wave,c=2,dt=1,spacing=1`.
pub fn target(value: &str) -> SplitResult<Target> {
    let (mut kind, mut c, mut dt, mut spacing) = (None, None, None, None);
    for (k, v) in pairs("--target", value, &["kind", "c", "dt", "spacing"])? {
        let number = || Rational::parse(v).ok_or_else(|| bad("--target", format!("{k} is a number, not {v:?}")));
        match k {
            "kind" => kind = Some(v.to_string()),
            "c" => c = Some(number()?),
            "dt" => dt = Some(number()?),
            _ => spacing = Some(number()?),
        }
    }
    match (kind, c, dt, spacing) {
        (Some(kind), Some(c), Some(dt), Some(spacing)) => Ok(Target { kind, c, dt, spacing }),
        _ => Err(bad("--target", "kind, c, dt and spacing are all required")),
    }
}

/// What the command line gives besides the input and the device map.
#[derive(Clone, Debug, PartialEq)]
pub struct Arguments {
    pub settings: Settings,
    /// `--places`.
    pub places: Option<[usize; 3]>,
    /// The path of `--places-file`: a declaration of places ([`Places::from_text`]).
    pub places_file: Option<String>,
    /// The path of `--elements-file`: the place of every element ([`Elements::from_text`]).
    pub elements_file: Option<String>,
    /// The path of `--data`, read by [`partition`] once the number of places is known.
    pub data_file: Option<String>,
    /// `--rate-hz`: how often the model is used. Without it, once per time step for a problem, and 1 Hz as a neutral
    /// value for a model that says nothing about time; the plan's notes say which.
    pub rate_hz: Option<Rational>,
}

/// Reads the conversion's options: `option(name)` gives the value of an option that was given, `flag(name)`
/// whether a flag was. `E_BAD_INPUT` names the option that is wrong.
pub fn arguments(option: &dyn Fn(&str) -> Option<String>, flag: &dyn Fn(&str) -> bool) -> SplitResult<Arguments> {
    let mut s = Settings::default();
    if let Some(v) = option("--neighbors") {
        s.neighbors = Neighbors::parse(&v)?;
    }
    if let Some(v) = option("--halo") {
        s.halo = whole("--halo", &v)?;
    }
    if let Some(v) = option("--rounds") {
        s.rounds = whole("--rounds", &v)?;
    }
    if let Some(v) = option("--metric-threshold") {
        s.metric_threshold = if v == "none" { None } else { Some(Rational::parse(&v).ok_or_else(|| bad("--metric-threshold", format!("a number or none, not {v:?}")))?) };
    }
    if let Some(v) = option("--max-influence") {
        s.max_influence = Some(Rational::parse(&v).ok_or_else(|| bad("--max-influence", format!("a number above 0 and below 1, not {v:?}")))?);
    }
    if let Some(v) = option("--max-steps") {
        s.max_steps = whole("--max-steps", &v)?;
    }
    if let Some(v) = option("--batch") {
        s.batch = whole("--batch", &v)?;
    }
    if let Some(v) = option("--summary-dim") {
        s.summary_dim = whole("--summary-dim", &v)?;
    }
    if let Some(v) = option("--seed") {
        s.seed = whole("--seed", &v)?;
    }
    s.global = global_setting(option)?;
    let rate_hz = option("--rate-hz").map(|v| Rational::parse(&v).ok_or_else(|| bad("--rate-hz", format!("a number, not {v:?}")))).transpose()?;
    if let Some(r) = rate_hz {
        s.rate_hz = r;
    }
    if let Some(v) = option("--direct-conversion") {
        s.direct_conversion = match v.as_str() {
            "allow" => true,
            "forbid" => false,
            _ => return Err(bad("--direct-conversion", format!("allow or forbid, not {v:?}"))),
        };
    }
    if let Some(v) = option("--share-weights") {
        s.share_weights = Some(match v.as_str() {
            "true" => true,
            "false" => false,
            _ => return Err(bad("--share-weights", format!("true or false, not {v:?}"))),
        });
    }
    if let Some(v) = option("--target") {
        s.target = Some(target(&v)?);
    }
    let data_file = option("--data");
    if let Some(v) = option("--data-gen") {
        if data_file.is_some() {
            return Err(bad("--data-gen", "--data and --data-gen: give one of the two"));
        }
        s.data = data_gen(&v)?;
    }
    s.recurrent = flag("--recurrent");
    s.uneven_places = flag("--uneven-places");
    if s.uneven_places && option("--elements-file").is_none() {
        return Err(bad("--uneven-places", "it is for --elements-file, which says how many elements every place has"));
    }
    s.allow_unverified = flag("--allow-unverified");
    let places = option("--places").map(|v| grid_shape(&v)).transpose()?;
    let places_file = option("--places-file");
    if places.is_some() && places_file.is_some() {
        return Err(bad("--places-file", "--places and --places-file: give one of the two"));
    }
    Ok(Arguments { settings: s, places, places_file, elements_file: option("--elements-file"), data_file, rate_hz })
}

/// One explicit step of the built-in heat solver as a linear model: the single-device solver run for one step on
/// zero (the constant term: what the fixed boundary adds) and on each unit input.
pub fn heat_step(instance: &crate::template::ProblemInstance) -> SplitResult<LinearModel> {
    let n: usize = instance.grid.iter().map(|&g| g as usize).product();
    let step = |x: &[f64]| -> SplitResult<Vec<f64>> {
        let mut states = crate::builtin_run::run_builtin_single("heat", instance, x, 1)?;
        states.pop().ok_or_else(|| SplitError::bad_input("problem", "the solver gave no state"))
    };
    let constant = step(&vec![0.0; n])?;
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut x = vec![0.0; n];
    for j in 0..n {
        x[j] = 1.0;
        let y = step(&x)?;
        x[j] = 0.0;
        for i in 0..n {
            let a = y[i] - constant[i];
            if a != 0.0 {
                rows[i].push((j, a));
            }
        }
    }
    Ok(LinearModel { format: Format::F64, inputs: n, rows, constant })
}

/// The equations whose step is a linear model ([`problem_step`]).
pub const LINEAR: [&str; 6] = ["heat", "wave", "vibration", "anisotropic_diffusion", "advection_upwind", "fourth_order"];

/// The values a place has in the step of the equation `kind`: for `wave` and `vibration` the value now and the one a step
/// earlier, in this order; else one.
pub fn values_of(kind: &str) -> usize {
    if matches!(kind, "wave" | "vibration") { 2 } else { 1 }
}

/// One explicit step of a problem as a linear model, place by place ([`values_of`]). It is read off the solver: of every place
/// with every value it reads set to one, the others zero. `wave` and `vibration` take the step they take after the first;
/// [`problem_start`] gives the values that make the first step the one from rest.
///
/// `E_MODE_UNSUPPORTED` for an equation that is not in [`LINEAR`], for solid cells, and for a flow that changes; for every equation
/// but heat also for coefficients per place. `E_UNSTABLE` when the step does not meet the equation's condition.
pub fn problem_step(file: &crate::problem_file::ProblemFile) -> SplitResult<LinearModel> {
    use crate::exec::VertexModel;
    if !LINEAR.contains(&file.kind.as_str()) {
        return Err(SplitError::mode_unsupported("structure-native", format!("a small model is made from, or replaced by, one step of a linear equation ({}); {:?} is none of them", LINEAR.join(", "), file.kind)));
    }
    if file.voxel.is_some() || file.instance.solid.is_some() {
        return Err(SplitError::mode_unsupported("structure-native", "a problem with solid cells is not taken"));
    }
    if file.kind == "heat" {
        return heat_step(&file.instance);
    }
    let solver = crate::solvers::GridSolver::new(file)?;
    let n: usize = file.instance.grid.iter().map(|&g| g as usize).product();
    let values = values_of(&file.kind);
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n * values);
    for i in 0..n {
        let read = core::cell::RefCell::new(std::collections::BTreeSet::new());
        solver.update(i, 1, &(0.0, 0.0), &|j| {
            read.borrow_mut().insert(j);
            0.0
        });
        let mut row: Vec<(usize, f64)> = read.into_inner().into_iter().map(|j| (j * values, solver.update(i, 1, &(0.0, 0.0), &|k| f64::from(u8::from(k == j))).0)).collect();
        row.push((i * values, solver.update(i, 1, &(1.0, 0.0), &|_| 0.0).0));
        if values == 2 {
            row.push((i * values + 1, solver.update(i, 1, &(0.0, 1.0), &|_| 0.0).0));
        }
        row.retain(|&(_, a)| a != 0.0);
        row.sort_unstable_by_key(|&(j, _)| j);
        rows.push(row);
        if values == 2 {
            // the value now is the one a step earlier of the next step
            rows.push(vec![(i * values, 1.0)]);
        }
    }
    Ok(LinearModel { format: Format::F64, inputs: n * values, constant: vec![0.0; rows.len()], rows })
}

/// One explicit step of a problem as a model of its places: [`problem_step`] of a linear equation, or one step of airflow
/// ([`AirModel`], `lbm`), whose places hold 9 populations on a 2D grid and 19 on a 3D one.
pub fn problem_model(file: &crate::problem_file::ProblemFile) -> SplitResult<Original> {
    if file.kind != "lbm" {
        return problem_step(file).map(Original::Linear);
    }
    if file.voxel.is_some() || file.instance.solid.is_some() {
        return Err(SplitError::mode_unsupported("structure-native", "a problem with solid cells is not taken"));
    }
    crate::plan::instance_stability(&file.template(), &file.instance, false)?;
    let (lattice, tau) = crate::lattice::Lattice::of(&file.instance, &|why| SplitError::mode_unsupported("structure-native", why))?;
    let dims = [0, 1, 2].map(|a| file.instance.grid.get(a).map_or(1, |&g| i64::from(g)));
    let periodic = file.instance.boundary == crate::template::Boundary::Periodic;
    let n = dims.iter().product::<i64>();
    let from = (0..n).map(|v| {
        let at = [v % dims[0], v / dims[0] % dims[1], v / (dims[0] * dims[1])];
        (0..lattice.q).map(|k| {
            let c = lattice.from(k);
            let mut q = [0i64; 3];
            for a in 0..3 {
                let x = at[a] + i64::from(c[a]);
                q[a] = if periodic { x.rem_euclid(dims[a]) } else { x };
                if q[a] < 0 || q[a] >= dims[a] {
                    return None;
                }
            }
            Some((q[0] + dims[0] * (q[1] + dims[1] * q[2])) as usize)
        }).collect()
    }).collect();
    Ok(Original::Air(AirModel { format: Format::F64, tau, from }))
}

/// The step of a problem in the number format its small models compute in.
pub(crate) fn in_format(model: &mut Original, format: Format) {
    match model {
        Original::Linear(m) => m.round_to(format),
        Original::Air(m) => m.format = format,
        _ => {}
    }
}

/// Inputs for a step of airflow from generated numbers: air at rest of the density 1 whose populations are changed by up to
/// about a twentieth. (Any numbers would be no air: a density of zero or less has no next step.)
fn of_air(data: Data, values: usize, places: usize) -> SplitResult<Data> {
    if !matches!(data, Data::Generated { .. }) {
        return Ok(data);
    }
    let axes = if values == 19 { 3 } else { 2 };
    let rest = crate::lattice::Lattice::for_axes(axes).expect("2 or 3 axes").at_rest(crate::builtin_run::Arithmetic::F64, 1.0);
    let drawn = crate::sn::data::samples(&data, values * places, values * places)?;
    let held_out = drawn.held_out.len();
    let inputs: Vec<Vec<f64>> = drawn.train.into_iter().chain(drawn.held_out).map(|x| x.iter().enumerate().map(|(k, v)| rest[k % values] * (1.0 + 0.05 * v.clamp(-3.0, 3.0))).collect()).collect();
    let sha256 = crate::sha256::sha256_hex(&inputs.iter().flatten().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    Ok(Data::Given { inputs, answers: None, held_out, sha256 })
}

/// The values the steps of [`problem_step`] start from: the problem's initial values, and for `wave` and `vibration`, which start from
/// rest, the values a step earlier with which the first step is the solver's own (up to rounding).
pub fn problem_start(file: &crate::problem_file::ProblemFile) -> SplitResult<Vec<f64>> {
    use crate::exec::VertexModel;
    if file.kind == "lbm" {
        // air at rest of the given densities
        return Ok(crate::builtin_run::BuiltinState::initial("lbm", &file.instance, &file.start()?).values);
    }
    let u = file.initial_state().map_err(SplitError::from)?;
    if values_of(&file.kind) == 1 {
        return Ok(u);
    }
    let solver = crate::solvers::GridSolver::new(file)?;
    // the first step gives u + half, every other one 2 u - earlier + 2 half: they agree for earlier = u + half
    Ok(u.iter().enumerate().flat_map(|(i, &v)| [v, solver.update(i, 0, &(v, 0.0), &|j| u[j]).0]).collect())
}

/// The original model and the places of an input (see the module's description). `E_MODE_UNSUPPORTED` for an
/// input that has neither.
pub fn original(input: &Input, grid: Option<[usize; 3]>, declared: Option<Places>) -> SplitResult<(Original, Places, &'static str)> {
    let given = || match (declared.clone(), grid) {
        (Some(p), _) => Ok(p),
        (None, Some(shape)) => Places::grid(shape, 1.0),
        (None, None) => Err(bad("--places", "a network's places are not in its file: give a grid (--places 8x8) or a declaration of places (--places-file FILE)")),
    };
    match input {
        Input::Network { bytes } => {
            let net = crate::dense::Network::from_mlp(&*crate::commands::load_network(bytes, "model")?)?;
            Ok((Original::Network(net), given()?, "neural"))
        }
        // known through the pairs in the data; only the numbers of its inputs and outputs are read here
        Input::Operators { graph, .. } => {
            let count = |ids: &[usize]| ids.iter().map(|&v| graph.values[v].len()).sum();
            Ok((Original::Recorded { format: graph.format, inputs: count(&graph.inputs), outputs: count(&graph.outputs) }, given()?, "neural"))
        }
        Input::Problem { file, .. } if file.kind == "lbm" || LINEAR.contains(&file.kind.as_str()) => {
            if grid.is_some() || declared.is_some() {
                return Err(bad("--places", "a problem's places are its grid; --places is for a network"));
            }
            let graph = file.graph().map_err(SplitError::from)?.graph;
            Ok((problem_model(file)?, Places::from_coupling_graph(&graph)?, "classical"))
        }
        Input::Problem { file, .. } => Err(SplitError::mode_unsupported("structure-native", format!("the conversion reads the original model off the solver of a linear equation ({}) or of airflow (lbm), or a network; the equation {:?} is not converted", LINEAR.join(", "), file.kind))),
        _ => Err(SplitError::mode_unsupported("structure-native", "the conversion needs a model that can be run: a network (.dynm), an ONNX model with recorded pairs (.onnx) or a problem (.toml)")),
    }
}

/// `dyne partition --ai-mode structure-native`, without writing anything. `base` is the directory `--data` is
/// relative to.
pub fn partition(input: &Input, devices: &DeviceMapInput, arguments: &Arguments, matcher: &crate::matching::Settings) -> SplitResult<Converted> {
    let declared = arguments.places_file.as_ref().map(|path| Places::from_text(&read_text(path)?)).transpose()?;
    let (mut model, places, solver) = original(input, arguments.places, declared)?;
    // one use of a problem's converted step is one time step of the problem
    let own_rate = match input {
        Input::Problem { file, .. } => file.graph().map_err(SplitError::from)?.graph.units().iter().map(|u| u.rate_hz).max(),
        _ => None,
    };
    let outputs = match input {
        Input::Operators { graph, .. } => graph.outputs.iter().map(|&v| (graph.values[v].name.clone(), graph.values[v].len())).collect(),
        _ => Vec::new(),
    };
    let mut timed = Arguments { settings: Settings { outputs, problem: matches!(input, Input::Problem { .. }), rate_hz: arguments.rate_hz.or(own_rate).unwrap_or(arguments.settings.rate_hz), ..arguments.settings.clone() }, ..arguments.clone() };
    if let Input::Problem { .. } = input {
        let values = model.values_per_place(places.len())?;
        if matches!(model, Original::Air(_)) {
            timed.settings.data = of_air(timed.settings.data, values.0, places.len())?;
        }
        let settings = Settings { matcher: matcher.clone(), solver: solver.to_string(), ..timed.settings.clone() };
        in_format(&mut model, devices_format(&places, devices, &settings, values)?);
    }
    let mut converted = convert_given(&model, &places, solver, devices, &timed, matcher)?;
    if arguments.rate_hz.is_none() {
        let rate = timed.settings.rate_hz.text();
        converted.plan.analysis.notes.push(match own_rate {
            Some(_) => format!("one use of the model is one time step of the problem: {rate} per second"),
            None => neutral_rate(&rate),
        });
    }
    // one step of a problem whose step limit was checked when the step was read off, with its own coefficients
    if matches!(input, Input::Problem { .. }) && converted.direct && !arguments.settings.recurrent {
        converted.plan.guarantees.stability = if matcher.mode == crate::matching::Mode::Realtime { super::stability::late(&own_step(), &converted.model, arguments.settings.allow_unverified) } else { own_step() };
    }
    Ok(converted)
}

/// The number format a converted problem computes in: that of its devices, of which only those of one format take part
/// (REQ-DET-2), as in the exact split ([`crate::matching::match_one_format`]): of several formats the one whose split
/// has the shortest step.
///
/// `E_MODE_UNSUPPORTED` when no device computes in 32- or 64-bit floating point, the formats a small model runs in.
fn devices_format(places: &Places, devices: &DeviceMapInput, settings: &Settings, values: (usize, usize)) -> SplitResult<Format> {
    use crate::device_graph::numeric_of;
    let resource = devices.resource()?;
    let alive = || resource.devices.iter().filter(|d| d.observed.alive);
    let mut formats: Vec<Format> = Vec::new();
    for d in alive() {
        formats.extend([Format::F32, Format::F64].into_iter().find(|&f| numeric_of(f) == d.numeric && !formats.contains(&f)));
    }
    match (formats.as_slice(), alive().next()) {
        // (without any device the split says so)
        ([], None) => return Ok(Format::F64),
        ([], Some(d)) => {
            return Err(SplitError::mode_unsupported(
                "structure-native",
                format!("a converted problem computes in its devices' number format, and its small models run in f32 or f64; no device computes in one of them (`{}`: {}). Give devices with `numeric: f32` or `f64`, or split the problem as it is (--ai-mode exact)", d.id, d.numeric.name()),
            ))
        }
        ([one], _) => return Ok(*one),
        _ => {}
    }
    let mut best = None;
    let mut failed = None;
    for f in formats {
        match super::layout(places, f, devices, settings, values) {
            Ok(l) => {
                let o = l.part.matching.objective;
                let key = (o.weighted, o.t_exact.clone(), o);
                if best.as_ref().is_none_or(|(k, _)| key < *k) {
                    best = Some((key, f));
                }
            }
            Err(mut e) => {
                e.message += &format!(" (with the devices that compute in {} alone: a converted problem computes in one format)", f.name());
                failed.get_or_insert(e);
            }
        }
    }
    match (best, failed) {
        (Some((_, f)), _) => Ok(f),
        (None, Some(e)) => Err(e),
        (None, None) => unreachable!("there are two formats"),
    }
}

pub(crate) const STEP_LIMIT: &str = "explicit_step_limit";

/// The stability record of a model whose weights are the coefficients of a problem's step, for one step.
pub(crate) fn own_step() -> crate::plan::Stability {
    crate::plan::Stability {
        status: "verified".to_string(),
        method: STEP_LIMIT.to_string(),
        evidence: vec![("inherited".to_string(), "the weights are the coefficients of the problem's own step, which meets its stability condition".to_string())],
    }
}

/// The plan's note when nobody said how often the model is used.
pub(crate) fn neutral_rate(rate: &str) -> String {
    format!("{rate} uses of the model per second is a neutral value, not a measured one: the plan's bytes per second, network loads and power are for it (--rate-hz sets another)")
}

/// The conversion with the files `--elements-file` and `--data` name.
fn convert_given(model: &Original, places: &Places, solver: &str, devices: &DeviceMapInput, arguments: &Arguments, matcher: &crate::matching::Settings) -> SplitResult<Converted> {
    let mut settings = arguments.settings.clone();
    settings.matcher = matcher.clone();
    settings.solver = solver.to_string();
    if let Some(path) = &arguments.elements_file {
        settings.elements = Some(Elements::from_text(&read_text(path)?)?);
    }
    if let Some(path) = &arguments.data_file {
        let (inputs, outputs) = model.elements()?;
        settings.data = read_data(path, inputs, outputs)?;
    }
    convert(model, places, devices, &settings)
}

/// The places `--places-file` or `--places` gives.
fn given_places(arguments: &Arguments) -> SplitResult<Places> {
    match (&arguments.places_file, arguments.places) {
        (Some(path), _) => Places::from_text(&read_text(path)?),
        (None, Some(shape)) => Places::grid(shape, 1.0),
        (None, None) => Err(bad("--places", "a network's places are not in its file: give a grid (--places 8x8) or a declaration of places (--places-file FILE)")),
    }
}

fn read_text(path: &str) -> SplitResult<String> {
    std::fs::read_to_string(path).map_err(|e| SplitError::io(Path::new(path), &e))
}

fn read_data(path: &str, inputs: usize, outputs: usize) -> SplitResult<Data> {
    Data::from_bytes(&std::fs::read(path).map_err(|e| SplitError::io(Path::new(path), &e))?, inputs, outputs)
}

/// The conversion of a model that is known through recorded pairs alone, without its file: the places
/// (`--places` or `--places-file`), the elements' places (`--elements-file`, which also says how many inputs and
/// outputs the model has) and the pairs (`--data`) are all required; the model computes in `format`.
pub fn partition_recorded(format: Format, devices: &DeviceMapInput, arguments: &Arguments, matcher: &crate::matching::Settings) -> SplitResult<Converted> {
    let places = given_places(arguments)?;
    let elements = arguments.elements_file.as_ref().ok_or_else(|| bad("--elements-file", "required: it says which place every input and output of the recorded model belongs to"))?;
    let elements = Elements::from_text(&read_text(elements)?)?;
    let data = arguments.data_file.as_ref().ok_or_else(|| bad("--data", "required: the recorded inputs and outputs"))?;
    let (inputs, outputs) = (elements.inputs.len(), elements.outputs.len());
    let mut settings = arguments.settings.clone();
    settings.matcher = matcher.clone();
    settings.data = read_data(data, inputs, outputs)?;
    settings.elements = Some(elements);
    convert(&Original::Recorded { format, inputs, outputs }, &places, devices, &settings)
}

/// The numbers of input and output elements an ONNX file declares, and the format it computes in, as an original
/// known through recorded pairs. Only the declarations of the graph's inputs and outputs are read: no operator and
/// no weight, so a model Dyne cannot run (or could not hold in memory as a graph of operators) can still be
/// converted. `E_DYNAMIC_SHAPE` for an open dimension, `E_UNSUPPORTED_DTYPE` when no output is floating point of
/// 32 or 64 bits.
pub fn declared_original(onnx: &[u8]) -> SplitResult<Original> {
    declared(onnx).map(|d| d.0)
}

/// [`declared_original`], and the output and the input tensors by name and how many numbers each has.
#[allow(clippy::type_complexity)]
fn declared(onnx: &[u8]) -> SplitResult<(Original, Vec<(String, usize)>, Vec<(String, usize)>)> {
    use crate::onnx_run::{Pb, Val};
    let mut graph: Option<&[u8]> = None;
    let mut p = Pb::new(onnx);
    while let Some((field, val)) = p.next()? {
        if let (7, Val::Bytes(b)) = (field, val) {
            graph = Some(b);
        }
    }
    let mut p = Pb::new(graph.ok_or_else(|| bad("ONNX file", "the file has no graph"))?);
    let (mut inputs, mut outputs, mut constants) = (Vec::new(), Vec::new(), Vec::new());
    while let Some((field, val)) = p.next()? {
        match (field, val) {
            (11, Val::Bytes(b)) => inputs.push(crate::onnx_ops::value_info(b)?),
            (12, Val::Bytes(b)) => outputs.push(crate::onnx_ops::value_info(b)?),
            // a stored tensor: its name is field 8
            (5, Val::Bytes(b)) => {
                let mut t = Pb::new(b);
                while let Some((field, val)) = t.next()? {
                    if let (8, Val::Bytes(name)) = (field, val) {
                        constants.push(crate::onnx_run::text(name));
                    }
                }
            }
            _ => {}
        }
    }
    inputs.retain(|v| !constants.contains(&v.name));
    let count = |list: &[crate::onnx_ops::ValueInfo]| -> SplitResult<usize> {
        list.iter().try_fold(0usize, |sum, v| {
            let dims: Option<Vec<usize>> = v.shape.as_ref().and_then(|s| s.iter().map(|d| d.and_then(|d| usize::try_from(d).ok())).collect());
            let dims = dims.ok_or_else(|| SplitError::dynamic_shape(v.name.clone()))?;
            dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).and_then(|n| sum.checked_add(n)).ok_or_else(|| bad("ONNX file", format!("{:?} is too large", v.name)))
        })
    };
    let has = |wanted: u64| outputs.iter().any(|v| v.elem_type == wanted);
    let format = match (has(1), has(11)) {
        (_, true) => Format::F64,
        (true, _) => Format::F32,
        _ => return Err(SplitError::unsupported_dtype("no floating-point output", "the model's outputs")),
    };
    let each = |list: &[crate::onnx_ops::ValueInfo]| list.iter().map(|o| Ok((o.name.clone(), count(std::slice::from_ref(o))?))).collect::<SplitResult<_>>();
    Ok((Original::Recorded { format, inputs: count(&inputs)?, outputs: count(&outputs)? }, each(&outputs)?, each(&inputs)?))
}

/// Whether an ONNX file has the operators of a message-passing model: values gathered and added up again, and no
/// attention. Only the names of its operators are read.
fn may_pass_messages(path: &Path) -> SplitResult<bool> {
    let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
    let used = crate::onnx_ops::scan_bytes(&bytes)?;
    let has = |op: &str| used.ops.iter().any(|o| o.op == op);
    Ok(has("ScatterND") && has("Gather") && !has("Softmax"))
}

/// What a conversion that keeps the weights reads, besides the files and the devices.
const INHERIT: [&str; 17] = [
    "-o", "--output", "--devices", "--nodes", "--mode", "--ai-mode", "--task", "--set", "--convert-mode", "--representatives", "--representative-limit", "--rate-hz", "--places-file", "--exchange-every", "--global-exchange-every",
    "--exchange-format", "--data",
];

/// The same for a model divided by roles ([`crate::sn::roles`]).
const INHERIT_ROLES: [&str; 11] = ["-o", "--output", "--devices", "--nodes", "--mode", "--ai-mode", "--task", "--set", "--convert-mode", "--rate-hz", "--roles-file"];

/// The same for a Transformer whose tokens have places ([`crate::sn::tokens`]).
const INHERIT_TOKENS: [&str; 18] = [
    "-o", "--output", "--devices", "--nodes", "--mode", "--ai-mode", "--task", "--set", "--convert-mode", "--rate-hz", "--places-file", "--places", "--elements-file", "--neighbors", "--halo", "--pool", "--data", "--global",
];

/// `E_BAD_INPUT` with the name of an option or flag that no conversion reads: the parts of a conversion have no
/// fallback plans, and are not made of operators or for a problem's own solver.
fn refuse_for_all(options: &[(&str, &str)], flags: &[&str]) -> SplitResult<()> {
    if options.iter().any(|(k, _)| *k == "--on-loss") {
        return Err(bad("--on-loss", "a conversion makes no plans for the loss of a device, so this is said when the model runs: the line `on_loss: go_on` in the file of `dyne run --runtime` (for a model converted by training; one that keeps its weights needs every part)"));
    }
    // (`never` is what a conversion does)
    if options.iter().any(|(k, v)| *k == "--fallback-plans" && *v != "never") {
        return Err(bad("--fallback-plans", "a conversion makes no plans for the loss of a device: only never is possible with --ai-mode structure-native"));
    }
    let unread = ["--allow-no-fallback", "--global-replica", "--fallback", "--grain", "--actor", "--train-guarantee", "--optimizer", "--allow-suspended"];
    match options.iter().map(|(k, _)| k).chain(flags).find(|k| unread.contains(k)) {
        Some(k) => Err(bad(k, "it has no effect with --ai-mode structure-native")),
        None => Ok(()),
    }
}

/// The same for the way the conversion is made: with the weights kept (`keeps`), or by training.
fn refuse_for(keeps: bool, options: &[(&str, &str)], flags: &[&str]) -> SplitResult<()> {
    let mut given = options.iter().map(|(k, _)| k).chain(flags);
    if keeps {
        return match given.find(|k| !INHERIT.contains(k) && **k != "--global") {
            Some(k) => Err(bad(k, "it has no effect on a conversion that keeps the weights (--convert-mode inherit, the default for a model of message passing); it may be for --convert-mode train")),
            None => Ok(()),
        };
    }
    match given.find(|k| ["--representatives", "--representative-limit", "--exchange-every", "--global-exchange-every", "--exchange-format"].contains(k)) {
        Some(k) => Err(bad(k, "it is for a conversion that keeps the weights of a model of message passing (--convert-mode inherit)")),
        None => match options.iter().map(|(k, _)| k).find(|k| ["--width", "--message-dim", "--learning-rate", "--resume", "--max-cpu-hours", "--run-lengths", "--late-steps", "--lost-shares"].contains(k)) {
            Some(k) => Err(bad(k, "it is for a conversion by parts of the body (--limbs-file)")),
            None => Ok(()),
        },
    }
}

/// How the state of a converted model is saved, from the options of the command; `None` if none asks for it.
/// `E_MODE_UNSUPPORTED` for making a state up.
pub(crate) fn saving(options: &[(&str, &str)]) -> SplitResult<Option<crate::heal::HealSettings>> {
    let option = |name: &str| options.iter().find(|(k, _)| *k == name).map(|x| x.1);
    let number = |name: &str| option(name).map(|v| whole(name, v).map(|n: usize| n as u64)).transpose();
    let given = crate::heal_cmd::heal_of(option("--recovery"), number("--checkpoint-interval")?, number("--replicas")?, false, false)?;
    let Some(mut heal) = given else { return Ok(None) };
    match heal.recovery {
        Some(crate::heal::Recovery::Reconstruct) => Err(SplitError::mode_unsupported("--recovery reconstruct", "the values of a converted model's part cannot be made up from what it sends; rollback goes back to saved ones")),
        Some(crate::heal::Recovery::None) if option("--checkpoint-interval").or(option("--replicas")).is_some() => Err(bad("--recovery", "with none nothing is saved, so --checkpoint-interval and --replicas have no effect")),
        Some(crate::heal::Recovery::None) => Ok(None),
        _ => {
            heal.recovery = Some(crate::heal::Recovery::Rollback);
            Ok(Some(heal))
        }
    }
}

/// `converted` with its state saved as `options` ask for, and the file that says so. `replaced`: a part has another
/// solver than the conversion gave it; if the model may then no longer be used again and again, nothing is saved.
pub(crate) fn with_saves(mut converted: Converted, options: &[(&str, &str)], flags: &[&str], replaced: bool) -> SplitResult<(Converted, Option<(String, Vec<u8>)>)> {
    let Some(heal) = saving(options)? else { return Ok((converted, None)) };
    if replaced && converted.state_bytes()?.is_none() {
        return Ok((converted, None));
    }
    let resource = crate::resource::Resource::parse(&converted.resource_yaml)?;
    converted.save_state(&heal, &resource)?;
    Ok((converted, Some(("healing.yaml".to_string(), crate::heal_cmd::healing_yaml(&heal, options, flags).into_bytes()))))
}

/// Whether `--convert-mode solvers` goes with the other options: nothing is converted, so none of the conversion's apply.
pub(crate) fn only_solvers(options: &[(&str, &str)], flags: &[&str]) -> SplitResult<()> {
    match options.iter().map(|(k, _)| *k).chain(flags.iter().copied()).find(|k| *k != "--convert-mode" && (OPTIONS.contains(k) || FLAGS.contains(k))) {
        Some(k) => Err(bad(k, "--convert-mode solvers keeps the equation's own solver in every part and converts nothing, so this option has no effect (--set balance_every=N sets how often the global model balances)")),
        None => Ok(()),
    }
}

fn global_setting(option: &dyn Fn(&str) -> Option<String>) -> SplitResult<GlobalSetting> {
    match option("--global").as_deref() {
        None | Some("require") => Ok(GlobalSetting::Required),
        Some("forbid") => Ok(GlobalSetting::Forbid),
        Some(v) => Err(bad("--global", format!("require or forbid, not {v:?}"))),
    }
}

fn inherit_settings(option: &dyn Fn(&str) -> Option<String>, settings: &crate::commands::PartitionSettings) -> SplitResult<inherit::Settings> {
    let mut s = inherit::Settings { matcher: settings.matcher.clone(), global: global_setting(option)?, ..Default::default() };
    let number = |name: &str, v: &str| Rational::parse(v).ok_or_else(|| bad(name, format!("a number, not {v:?}")));
    if let Some(v) = option("--representatives") {
        s.representatives = whole("--representatives", &v)?;
    }
    if let Some(v) = option("--representative-limit") {
        s.representative_limit = number("--representative-limit", &v)?;
    }
    if let Some(v) = option("--rate-hz") {
        s.rate_hz = number("--rate-hz", &v)?;
    }
    let every = |name: &str| option(name).map_or(Ok(1), |v| whole(name, &v).and_then(|n: u64| if n > 0 { Ok(n) } else { Err(bad(name, "at least 1: every round")) }));
    s.sending.neighbors = every("--exchange-every")?;
    s.sending.global = every("--global-exchange-every")?;
    s.sending.half = match option("--exchange-format").as_deref() {
        None | Some("f32") => false,
        Some("f16") => true,
        Some(v) => return Err(bad("--exchange-format", format!("f32 or f16, not {v:?}"))),
    };
    Ok(s)
}

/// `--convert-mode inherit` of a model with Attention: `Ok(None)` for a model that has none.
fn inherit_tokens(path: &Path, options: &[(&str, &str)], flags: &[&str], devices: &DeviceMapInput, settings: &crate::commands::PartitionSettings, out: &Path) -> SplitResult<Option<String>> {
    let option = |name: &str| options.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string());
    let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
    if !crate::onnx_ops::scan_bytes(&bytes)?.ops.iter().any(|o| o.op == "Softmax") {
        return Ok(None);
    }
    if let Some(k) = options.iter().map(|(k, _)| k).chain(flags).find(|k| !INHERIT_TOKENS.contains(k)) {
        return Err(bad(k, "it has no effect on a conversion that keeps the weights of a model with Attention (--convert-mode inherit)"));
    }
    if global_setting(&option)? == GlobalSetting::Forbid {
        return Err(bad("--global", "forbid, and the global model holds the tokens without a place and computes the keys and values of the means"));
    }
    let places = match (option("--places-file"), option("--places")) {
        (Some(_), Some(_)) => return Err(bad("--places-file", "--places and --places-file: give one of the two")),
        (Some(f), _) => Places::from_text(&read_text(&f)?)?,
        (_, Some(v)) => Places::grid(grid_shape(&v)?, 1.0)?,
        _ => return Err(bad("--places", "where a model's tokens are is not in its file: give a grid (--places 16x16) or a declaration of places (--places-file FILE)")),
    };
    let elements = option("--elements-file").map(|p| crate::sn::Elements::from_text(&read_text(&p)?)).transpose()?;
    let settings = crate::sn::tokens::Settings {
        reach: crate::sn::attention::Reach { halo: option("--halo").map_or(Ok(1), |v| whole("--halo", &v))?, pool: option("--pool").map_or(Ok(1), |v| whole("--pool", &v))? },
        neighbors: option("--neighbors").map_or(Ok(crate::sn::Neighbors::Coupling), |v| crate::sn::Neighbors::parse(&v))?,
        rate_hz: option("--rate-hz").map_or(Ok(inherit::Settings::default().rate_hz), |v| Rational::parse(&v).ok_or_else(|| bad("--rate-hz", format!("a number, not {v:?}"))))?,
        matcher: settings.matcher.clone(),
    };
    let (plan, text) = crate::sn::tokens::convert_file(path, places, elements, devices, &settings, option("--data").as_deref().map(Path::new), out)?;
    for w in crate::commands::plan_warnings(&plan) {
        std::eprintln!("{}", w.to_json());
    }
    Ok(Some(text))
}

/// `dyne partition model.onnx --ai-mode structure-native … --data PAIRS`, to be asked before the model is read as
/// a graph of operators: the conversion of an ONNX model from its recorded pairs ([`declared_original`]), written
/// to `out`, and the text to print. `None` when it is another input or another way to split, or when `--data` was
/// not given.
pub fn from_onnx_file(path: &Path, options: &[(&str, &str)], flags: &[&str], devices: &DeviceMapInput, settings: &crate::commands::PartitionSettings, out: &Path) -> SplitResult<Option<String>> {
    let option = |name: &str| options.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string());
    if settings.ai_mode == "structure-native" {
        refuse_for_all(options, flags)?;
    }
    if settings.ai_mode != "structure-native" || path.extension().and_then(|e| e.to_str()) != Some("onnx") {
        return Ok(None);
    }
    let mode = option("--convert-mode");
    if let Some(m) = mode.as_deref().filter(|m| !["inherit", "train"].contains(m)) {
        return Err(bad("--convert-mode", format!("inherit or train, not {m:?}")));
    }
    if let Some(limbs) = option("--limbs-file") {
        return by_limbs(path, &limbs, options, flags, devices, settings, out).map(Some);
    }
    if mode.as_deref() != Some("train") && (mode.is_some() || option("--roles-file").is_some() || may_pass_messages(path)?) {
        let settings = &for_mode(settings)?;
        if let Some(roles) = option("--roles-file") {
            if let Some(k) = options.iter().map(|(k, _)| k).chain(flags).find(|k| !INHERIT_ROLES.contains(k)) {
                return Err(bad(k, "it has no effect on a conversion by roles (--roles-file)"));
            }
            let rate_hz = inherit_settings(&option, settings)?.rate_hz;
            let (plan, text) = crate::sn::roles::convert_file(path, &read_text(&roles)?, devices, &crate::sn::roles::Settings { rate_hz, matcher: settings.matcher.clone() }, out)?;
            for w in crate::commands::plan_warnings(&plan) {
                std::eprintln!("{}", w.to_json());
            }
            return Ok(Some(text));
        }
        if mode.is_some() && !may_pass_messages(path)? {
            if let Some(text) = inherit_tokens(path, options, flags, devices, settings, out)? {
                return Ok(Some(text));
            }
        }
        let s = inherit_settings(&option, settings)?;
        let positions = option("--places-file").map(|p| Places::from_text(&read_text(&p)?)).transpose()?;
        if let Some(c) = inherit::convert_file(path, positions.as_ref(), devices, &s, option("--data").as_deref().map(Path::new), mode.is_some(), &|| refuse_for(true, options, flags), out)? {
            for w in crate::commands::plan_warnings(&c.plan) {
                std::eprintln!("{}", w.to_json());
            }
            return Ok(Some(inherit::summary(out, &c)));
        }
    }
    if option("--data").is_none() {
        return Ok(None);
    }
    refuse_for(false, options, flags)?;
    let settings = &for_mode(settings)?;
    let mut arguments = arguments(&option, &|name| flags.contains(&name))?;
    let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
    let (model, tensors, _) = declared(&bytes)?;
    arguments.settings.outputs = tensors.clone();
    let (converted, _) = from_recorded(&model, devices, &arguments, &settings.matcher)?;
    let original = original_json(path, &bytes, &model, &tensors)?;
    let (converted, healing) = with_saves(converted, options, flags, false)?;
    // with the options and the recorded pairs, so that the conversion can be made again (`dyne replace`)
    let kept = crate::sn::kept::files_for(options, flags)?;
    let mut more = vec![("original.json", original.as_bytes())];
    more.extend(kept.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice())));
    more.extend(healing.iter().map(|(name, text)| (name.as_str(), text.as_slice())));
    write_files(out, devices, &converted, &more)?;
    Ok(Some(finished(out, &converted)))
}

/// The text of `original.json`: the file `path` (its `bytes`) that was converted from recorded pairs, and the form of the model in it.
fn original_json(path: &Path, bytes: &[u8], model: &Original, tensors: &[(String, usize)]) -> SplitResult<String> {
    let (inputs, outputs) = model.elements()?;
    let json = Json::object([
        ("file", Json::from(path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned()))),
        ("inputs", Json::from(inputs as u64)),
        ("outputs", Json::from(outputs as u64)),
        ("format", Json::from(model.format().name())),
        ("output_tensors", Json::Array(tensors.iter().map(|(name, n)| Json::Array([Json::from(name.clone()), Json::from(*n as u64)].into())).collect())),
        ("sha256", Json::from(crate::sha256::sha256_hex(bytes))),
    ]);
    Ok(format!("{}\n", json.to_json()))
}

/// The conversion of a model known through recorded pairs, and its places.
pub(crate) fn from_recorded(model: &Original, devices: &DeviceMapInput, arguments: &Arguments, matcher: &crate::matching::Settings) -> SplitResult<(Converted, Places)> {
    let places = given_places(arguments)?;
    let mut converted = convert_given(model, &places, "neural", devices, arguments, matcher)?;
    if arguments.rate_hz.is_none() {
        converted.plan.analysis.notes.push(neutral_rate(&arguments.settings.rate_hz.text()));
    }
    Ok((converted, places))
}

/// What a conversion by parts of the body reads ([`crate::sn::limbs`]).
const LIMBS: [&str; 27] = [
    "-o", "--output", "--devices", "--nodes", "--mode", "--ai-mode", "--task", "--set", "--convert-mode", "--limbs-file", "--data", "--width", "--summary-dim", "--message-dim", "--rounds", "--global", "--batch", "--learning-rate",
    "--max-steps", "--max-cpu-hours", "--seed", "--resume", "--rate-hz", "--metric-threshold", "--run-lengths", "--late-steps", "--lost-shares",
];

/// `--run-lengths FILE --late-steps 0,1,2 --lost-shares 0,0.1`: how messages come while a body's controller is trained.
fn late(option: &dyn Fn(&str) -> Option<String>) -> SplitResult<Option<(crate::sn::limb_late::Late, std::path::PathBuf)>> {
    let Some(runs) = option("--run-lengths") else {
        return match ["--late-steps", "--lost-shares"].into_iter().find(|n| option(n).is_some()) {
            Some(name) => Err(bad(name, "needs --run-lengths FILE: the numbers of rows of the recorded runs in the data, whose rows are then in their order")),
            None => Ok(None),
        };
    };
    let list = |name: &str| option(name).unwrap_or_else(|| "0".to_string());
    let steps = list("--late-steps").split(',').map(|v| v.trim().parse().ok().filter(|n| *n <= 64)).collect::<Option<Vec<usize>>>();
    let drops = list("--lost-shares").split(',').map(|v| v.trim().parse().ok().filter(|d| (0.0..=1.0).contains(d))).collect::<Option<Vec<f64>>>();
    let steps = steps.ok_or_else(|| bad("--late-steps", "delays in steps from 0 to 64, with commas between them"))?;
    let drops = drops.ok_or_else(|| bad("--lost-shares", "shares from 0 to 1, with commas between them"))?;
    Ok(Some((crate::sn::limb_late::Late { steps, drops }, runs.into())))
}

/// `--limbs-file`: the conversion of a body's controller by training.
fn by_limbs(path: &Path, limbs: &str, options: &[(&str, &str)], flags: &[&str], devices: &DeviceMapInput, settings: &crate::commands::PartitionSettings, out: &Path) -> SplitResult<String> {
    use crate::sn::limbs;
    let option = |name: &str| options.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string());
    let realtime = settings.mode == "realtime" || settings.matcher.mode == crate::matching::Mode::Realtime;
    if let Some(k) = options.iter().map(|(k, _)| k).chain(flags).find(|k| !LIMBS.contains(k) && !(realtime && **k == "--allow-unverified")) {
        return Err(bad(k, "it has no effect on a conversion by parts of the body (--limbs-file)"));
    }
    exact_inference(&crate::commands::PartitionSettings { mode: if realtime { "exact".to_string() } else { settings.mode.clone() }, ..settings.clone() })?;
    if realtime && !flags.contains(&"--allow-unverified") {
        return Err(SplitError::stability_unverified("a controller in the realtime mode moves a body with values that can be late or lost, and nothing shows that this is stable; --allow-unverified makes the plan, which says so"));
    }
    if option("--convert-mode").is_some_and(|m| m != "train") {
        return Err(bad("--convert-mode", "train: the units of a fully connected model have no place in the body, so its weights cannot be kept"));
    }
    if option("--metric-threshold").is_some_and(|v| v != "none") {
        return Err(bad("--metric-threshold", "none: the measure is recorded, and what counts for a controller is how the body moves with it"));
    }
    let data = option("--data").ok_or_else(|| bad("--data", "required: inputs of the original, with its outputs or without"))?;
    let real = |name: &str| option(name).map(|v| v.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| bad(name, format!("a number above 0, not {v:?}")))).transpose();
    let mut s = limbs::Settings { matcher: crate::heal::matcher_of(settings), global: global_setting(&option)? == GlobalSetting::Required, ..Default::default() };
    for (name, to) in [("--width", &mut s.width), ("--summary-dim", &mut s.summary), ("--message-dim", &mut s.message), ("--rounds", &mut s.rounds), ("--batch", &mut s.training.batch)] {
        *to = option(name).map_or(Ok(*to), |v| whole(name, &v))?;
    }
    s.training.steps = option("--max-steps").map_or(Ok(s.training.steps), |v| whole("--max-steps", &v))?;
    s.training.seed = option("--seed").map_or(Ok(0), |v| whole("--seed", &v))?;
    s.training.rate = real("--learning-rate")?.unwrap_or(s.training.rate);
    s.training.cpu_seconds = real("--max-cpu-hours")?.map(|h| h * 3600.0);
    s.rate_hz = option("--rate-hz").map_or(Ok(s.rate_hz), |v| Rational::parse(&v).ok_or_else(|| bad("--rate-hz", format!("a number, not {v:?}"))))?;
    s.late = late(&option)?;
    let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
    let (inputs, outputs) = match declared(&bytes) {
        Ok((_, outputs, inputs)) => (inputs, outputs),
        // (a file that does not say its outputs' shapes: the graph gives them)
        Err(e) if e.code == crate::error::ErrorCode::DynamicShape => {
            let g = crate::opgraph::OpGraph::from_onnx_file(path, &[])?;
            let of = |list: &[usize]| list.iter().map(|&v| (g.values[v].name.clone(), g.values[v].len())).collect::<Vec<_>>();
            (of(&g.inputs), of(&g.outputs))
        }
        Err(e) => return Err(e),
    };
    let original = limbs::Original { path, inputs, outputs, sha256: crate::sha256::sha256_hex(&bytes) };
    let (plan, text) = limbs::convert_file(&original, Path::new(limbs), devices, &s, Path::new(&data), option("--resume").as_deref().map(Path::new), out)?;
    for w in crate::commands::plan_warnings(&plan) {
        std::eprintln!("{}", w.to_json());
    }
    Ok(text)
}

/// The settings of a conversion for either mode: for the realtime mode the matcher's mode is set, the deadline is allowed, and the
/// rest is checked as for the synchronous mode. A model that goes on from its own output (`feeds`) needs
/// `--allow-unverified` there: nothing shows what late values do to it in the long run.
fn for_mode(settings: &crate::commands::PartitionSettings) -> SplitResult<crate::commands::PartitionSettings> {
    let mut s = settings.clone();
    if settings.mode != "realtime" && settings.matcher.mode != crate::matching::Mode::Realtime {
        exact_inference(&s)?;
        return Ok(s);
    }
    s.mode = "exact".to_string();
    s.matcher.deadline_s = None;
    exact_inference(&s)?;
    (s.matcher.mode, s.matcher.deadline_s) = (crate::matching::Mode::Realtime, settings.matcher.deadline_s);
    Ok(s)
}

fn exact_inference(settings: &crate::commands::PartitionSettings) -> SplitResult<()> {
    if settings.mode != "exact" || settings.task != "infer" {
        return Err(SplitError::mode_unsupported("structure-native", "the conversion is made for the synchronous mode (--mode exact) and --task infer"));
    }
    if settings.matcher.deadline_s.is_some() {
        return Err(SplitError::mode_unsupported("--set deadline_s", "a deadline is for the realtime mode, and a conversion is made for the synchronous mode (--mode exact)"));
    }
    if settings.prune_zero_weights {
        return Err(SplitError::mode_unsupported("--set prune_zero_weights", "the conversion does not leave out single weights"));
    }
    if settings.compute_format.is_some() {
        return Err(SplitError::mode_unsupported("--set compute_format", "a converted problem computes in the number format its devices have (`numeric` in the device map), and any other model in its own"));
    }
    Ok(())
}

/// Prints the warnings on the standard error output and gives the text to print.
fn finished(out: &Path, converted: &Converted) -> String {
    for w in crate::commands::plan_warnings(&converted.plan).iter().chain(&converted.warnings) {
        std::eprintln!("{}", w.to_json());
    }
    summary(out, converted)
}

/// Writes the output directory (see the module's description), all of it or nothing.
pub fn write_output(dir: &Path, input: &Input, devices: &DeviceMapInput, converted: &Converted) -> SplitResult<()> {
    match input {
        Input::Problem { text, .. } => write_files(dir, devices, converted, &[("problem.toml", text.as_bytes())]),
        Input::Network { bytes } => write_files(dir, devices, converted, &[("model.dynm", bytes)]),
        _ => write_files(dir, devices, converted, &[]),
    }
}

/// [`write_output`] with the files to put beside the conversion's own: `(name, content)`.
pub fn write_files(dir: &Path, devices: &DeviceMapInput, converted: &Converted, more: &[(&str, &[u8])]) -> SplitResult<()> {
    staged_files(dir, devices, converted, more, false)?.commit_output()
}

/// [`write_files`] into the directory of the same conversion after a change of one part: its other files, as the copy
/// of the input, stay.
pub(crate) fn update_files(dir: &Path, devices: &DeviceMapInput, converted: &Converted, more: &[(&str, &[u8])]) -> SplitResult<()> {
    staged_files(dir, devices, converted, more, true)?.commit()
}

/// Copies what `from` has and `to` has not, but not the folders `but`.
fn copy_missing(from: &Path, to: &Path, but: &[&str]) -> SplitResult<()> {
    for entry in std::fs::read_dir(from).map_err(|e| SplitError::io(from, &e))? {
        let name = entry.map_err(|e| SplitError::io(from, &e))?.file_name();
        let (a, b) = (from.join(&name), to.join(&name));
        if a.is_dir() && !but.iter().any(|n| name == *n) {
            std::fs::create_dir_all(&b).map_err(|e| SplitError::io(&b, &e))?;
            copy_missing(&a, &b, &[])?;
        } else if a.is_file() && !b.exists() {
            std::fs::copy(&a, &b).map_err(|e| SplitError::io(&a, &e))?;
        }
    }
    Ok(())
}

/// `update`: the other files of `dir` stay, and are staged too, because the files for boards are made from some of them.
fn staged_files(dir: &Path, devices: &DeviceMapInput, converted: &Converted, more: &[(&str, &[u8])], update: bool) -> SplitResult<StagedDir> {
    let staged = StagedDir::begin(dir)?;
    staged.write("plan.json", converted.plan_json().as_bytes())?;
    for (name, text) in &converted.artifacts {
        staged.write(name, text.as_bytes())?;
    }
    staged.write("resource.yaml", converted.resource_yaml.as_bytes())?;
    staged.write("device.yaml", devices.yaml.as_bytes())?;
    staged.write("graph.dcg", crate::dcg::to_text(&converted.coupling).as_bytes())?;
    write_settings(&staged, &converted.settings.matcher)?;
    for (name, bytes) in more {
        staged.write(name, bytes)?;
    }
    if update {
        copy_missing(dir, staged.path(), &["parts", crate::board_files::FOLDER])?;
    }
    if let Some(files) = crate::board_files::place(&staged, &converted.plan)? {
        let mut with = converted.clone();
        files.into_iter().zip(&mut with.plan.parts).for_each(|(f, p)| p.board_file = f);
        staged.write("plan.json", with.plan_json().as_bytes())?;
    }
    Ok(staged)
}

/// The settings of the split when they are not the defaults, for `dyne verify`.
pub(crate) fn write_settings(staged: &StagedDir, matcher: &crate::matching::Settings) -> SplitResult<()> {
    let mode = if matcher.mode == crate::matching::Mode::Realtime { "realtime" } else { "exact" };
    let settings = crate::commands::PartitionSettings { matcher: matcher.clone(), mode: mode.to_string(), ..Default::default() };
    match crate::verify_rules::settings_file(&settings) {
        Some((name, text)) => staged.write(&name, text.as_bytes()),
        None => Ok(()),
    }
}

/// The line that says in which number format a converted model computes.
pub(crate) fn computes_in(format: &str, problem: bool) -> String {
    if problem {
        return format!("computes in {format}, the devices' number format\n");
    }
    format!("computes in {format}, the model's own format, whatever the devices' numeric\n")
}

/// What `dyne partition` prints for a conversion.
pub fn summary(dir: &Path, c: &Converted) -> String {
    let mut text = format!(
        "{}: kind {}, {} small models, {} neighbour pairs, global model: {}\n",
        dir.display(),
        c.kind.name(),
        c.plan.parts.len(),
        c.plan.interfaces.len(),
        c.plan.global.as_ref().map_or("none".to_string(), |g| format!("on {}", g.device))
    );
    text += &computes_in(c.model.format.name(), c.settings.problem);
    for d in c.plan.decisions.iter().filter(|d| d.rule == "REQ-DET-2") {
        text += &format!("note: {}\n", d.text);
    }
    text += &format!(
        "{}: {} = {:?} on the data set aside (threshold {}), {} training steps\n",
        match &c.model.local {
            _ if !c.direct => "weights trained",
            crate::sn::model::Local::PerPlace(w) if matches!(w.first(), Some(crate::sn::model::Weights::Air(_))) => "the solver's own step",
            _ => "weights cut out of the Jacobian",
        },
        c.equivalence.metric,
        c.equivalence.value,
        c.equivalence.threshold.map_or("none".to_string(), |t| t.text()),
        c.equivalence.steps
    );
    text += &c.plan.traffic.two_amounts();
    for p in &c.plan.parts {
        let units: u64 = p.units.iter().map(|(a, b)| b - a + 1).sum();
        text += &format!("part {} on {}: {units} places\n", p.id, p.device);
    }
    text
}

/// The one call from the command line's `partition`: `None` when the conversion was not asked for (and then an
/// option of the conversion is refused with `E_BAD_INPUT`); otherwise the conversion is made, its output
/// directory written, its warnings printed on the standard error output, and the text to print returned.
/// `options` are the options with their values and `flags` the flags that were given.
pub fn from_command_line(
    options: &[(&str, &str)],
    flags: &[&str],
    input: &Input,
    devices: &DeviceMapInput,
    settings: &crate::commands::PartitionSettings,
    out: &Path,
) -> SplitResult<Option<String>> {
    if settings.ai_mode != "structure-native" {
        // the flag `--recurrent` is the exact split's too: `commands::partition` reads it
        return match options.iter().map(|(k, _)| *k).chain(flags.iter().copied()).find(|k| OPTIONS.contains(k) || *k == "--uneven-places") {
            Some(k) => Err(bad(k, "an option of --ai-mode structure-native")),
            None => Ok(None),
        };
    }
    refuse_for_all(options, flags)?;
    refuse_for(false, options, flags)?;
    if let Some(m) = options.iter().find(|(k, v)| *k == "--convert-mode" && *v != "train") {
        return Err(bad("--convert-mode", format!("train, not {:?}: only an ONNX model of message passing, or one with Attention, can keep its weights", m.1)));
    }
    let settings = &for_mode(settings)?;
    let option = |name: &str| options.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string());
    let arguments = arguments(&option, &|name| flags.contains(&name))?;
    // (what cannot be saved is said before the conversion is made)
    saving(options)?;
    let converted = partition(input, devices, &arguments, &settings.matcher)?;
    let (converted, healing) = with_saves(converted, options, flags, false)?;
    // with the options, so that the conversion can be made again (`dyne replace`)
    let mut files = crate::sn::kept::files_of(options, flags, input)?;
    files.extend(healing);
    match input {
        Input::Problem { text, file } => {
            files.push(("problem.toml".to_string(), text.clone().into_bytes()));
            if let (Some(named), Some(values)) = (&file.initial_file, &file.initial_values) {
                crate::commands::below(&named.file)?;
                files.push((named.file.clone(), values.iter().flat_map(|v| v.to_le_bytes()).collect()));
            }
        }
        Input::Network { bytes } => files.push(("model.dynm".to_string(), bytes.clone())),
        // (a file whose outputs have no declared shape: the graph gave them)
        Input::Operators { path, graph, .. } => {
            let tensors: Vec<(String, usize)> = graph.outputs.iter().map(|&v| (graph.values[v].name.clone(), graph.values[v].len())).collect();
            let bytes = std::fs::read(path).map_err(|e| SplitError::io(path, &e))?;
            files.push(("original.json".to_string(), original_json(path, &bytes, &crate::sn::Original::Recorded { format: graph.format, inputs: graph.inputs.iter().map(|&v| graph.values[v].len()).sum(), outputs: tensors.iter().map(|t| t.1).sum() }, &tensors)?.into_bytes()));
        }
        _ => {}
    }
    let more: Vec<(&str, &[u8])> = files.iter().map(|(name, bytes)| (name.as_str(), bytes.as_slice())).collect();
    write_files(out, devices, &converted, &more)?;
    Ok(Some(finished(out, &converted)))
}
