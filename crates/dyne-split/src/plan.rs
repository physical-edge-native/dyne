//! The partition plan, `plan.json` (issue #561; the maintainer's instructions of 2026-12-27, sections 8 and 9.1).
//!
//! [`build_plan`] turns the matcher's result ([`crate::matching::Matching`]) into a [`PartitionPlan`]: the parts and
//! their devices, the interfaces with the path they take and their **exchange settings**, the load of every
//! network, the order of one-way coupled fields, the global component, the guarantees and the reasons of the
//! decisions. [`PartitionPlan::to_json`] writes it as canonical JSON: keys in the fixed order of the
//! instructions, no spaces, no floating-point numbers (rationals are `"n/d"` strings), one line end at the end.
//!
//! The exchange settings are what the runtime follows (`crate::exec::run_plan`), not a note:
//!
//! | setting | meaning | how it is derived |
//! |---|---|---|
//! | `halo_width` | how many units deep the receiving side keeps copies of the other side | the largest, over the units sent, of the unit's distance behind the border: the smallest `span` of its cut edges |
//! | `period_steps` | steps between exchanges | the update intervals of the units on both ends of the cut edges (the smallest over the interface) |
//! | `per_step` | exchanges within one step | 1, or `until_converged` for a field solved iteratively |
//! | `direction` | which way values go | `both`, `a_to_b` or `b_to_a` from the directions of the cut edges |
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::coupling::Kind;
use crate::error::SplitError;
use crate::matching::{ratio, Demand, InterfaceInfo, Matching, Ratio, Settings, Supply};
use crate::sha256::sha256_hex;

/// The plan's version this code writes and reads.
pub const PLAN_VERSION: u64 = 1;

/// A JSON value whose objects keep their keys in the order given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum J {
    Null,
    Bool(bool),
    Num(u128),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(&'static str, J)>),
}

impl J {
    fn s(x: impl Into<String>) -> J {
        J::Str(x.into())
    }

    fn opt(x: &Option<String>) -> J {
        x.as_ref().map_or(J::Null, |s| J::Str(s.clone()))
    }

    /// Appends the value's text: no spaces, keys in the order given.
    pub fn write(&self, out: &mut String) {
        match self {
            J::Null => out.push_str("null"),
            J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Num(n) => out.push_str(&n.to_string()),
            J::Str(s) => crate::error::write_json_string(s, out),
            J::Arr(items) => {
                out.push('[');
                for (i, x) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    x.write(out);
                }
                out.push(']');
            }
            J::Obj(members) => {
                out.push('{');
                for (i, (k, v)) in members.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    crate::error::write_json_string(k, out);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }

    pub fn text(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }
}

/// The hashes of what the plan was made from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanInput {
    pub graph_sha256: String,
    /// `None` when the graph did not come from a template (for example a graph file).
    pub template_sha256: Option<String>,
    pub instance_sha256: Option<String>,
    /// The hash of `device.yaml` as the user wrote it (or as generated from `--nodes`).
    pub device_yaml_sha256: Option<String>,
    /// The hash of `resource.yaml`.
    pub devices_sha256: String,
    pub config_sha256: String,
    /// The text of the device map when it was generated from `--nodes` (REQ-MAP-1); `None` for a written one.
    pub generated_device_yaml: Option<String>,
}

/// How the edge attributes were obtained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Analysis {
    /// `analytic` for declared attributes.
    pub method: String,
    pub notes: Vec<String>,
}

impl Default for Analysis {
    fn default() -> Self {
        Analysis { method: "analytic".to_string(), notes: Vec::new() }
    }
}

/// The stack of a microcontroller's module (`build.rs` builds the solver with it).
pub const MODULE_STACK: u64 = 8192;

/// One part of the plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanPart {
    pub id: usize,
    /// The device's identifier.
    pub device: String,
    /// Inclusive ranges of consecutive unit numbers.
    pub units: Vec<(u64, u64)>,
    /// What the part needs of its device's memory, the saved states it holds included (REQ-SP-5).
    pub memory_bytes: u64,
    /// Of `memory_bytes`: the saved states on the part's device, its own last one and those of other parts
    /// ([`PlanCheckpoint`]). Written only when there are any.
    pub saved_states_bytes: u64,
    pub compute: u64,
    /// `classical`, `neural` or `hybrid`.
    pub solver: String,
    /// What the part is generated for (REQ-MAP-3): the device's class (`gpu`, `cpu`, `mcu`) and the number format
    /// (`f64`, `f32`, `f16`, `q15.16`, ...); a floating-point model's data type wins over the device's format.
    pub target: (String, String),
    /// The most small steps one of its places takes within one step (local time steps, REQ-ST-5); 1 without, and
    /// then not written.
    pub substeps: u64,
    /// The part's description for its device, relative to the plan (`parts/part-0000.json`), and its hash.
    /// `None` for a graph given directly: it has no update rule, so only the plan is written (REQ-IR-6).
    pub artifact: Option<String>,
    pub artifact_sha256: Option<String>,
    /// The devices that keep copies of this part's state for going back after a loss, nearest first
    /// ([`crate::heal`]). Written only when there are any.
    pub checkpoint_on: Vec<String>,
    /// For a part that is a module of its own (a microcontroller's): what `memory_bytes` is made of. Written only
    /// then.
    pub module: Option<PartModuleMemory>,
    /// For a part of a model with kept weights whose outputs a solver gives: what it still computes of the network, for the
    /// other parts ([`crate::sn::strip`]). Written only then.
    pub strip: Option<PartStrip>,
    /// For a small model or a part of a Poisson problem on a microcontroller: its file for the board, which stands beside
    /// the part's description ([`crate::board_files`]). Written only then.
    pub board_file: Option<BoardFile>,
}

/// The rest of the network in a part whose outputs a solver gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartStrip {
    /// The rounds of message passing: the strip is that many edges deep.
    pub rounds: u64,
    /// The part's vertices that are computed in at least one round.
    pub vertices: u64,
    /// The operations of the network in one use, and what they were without the solver (whose own are not in them).
    pub work: u64,
    pub work_before: u64,
}

/// A part's file for a microcontroller, and the memory it needs there in bytes, besides `memory_bytes`, which are the units'
/// values alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoardFile {
    /// Relative to the plan's directory.
    pub path: String,
    pub sha256: String,
    /// What the solver in the file declares: its stack, the weights, lists and values.
    pub declared: u64,
    /// The solver's code, rounded up to 4096 bytes. The part's configuration in the file stays in flash and is not counted.
    pub code: u64,
    /// The firmware's buffers for the part's links.
    pub links: u64,
}

impl BoardFile {
    pub fn total(&self) -> u64 {
        self.declared + self.code + self.links
    }
}

/// What a part's module asks of its device, in bytes; the sum is the part's `memory_bytes`, without saved states. The first four fill the
/// linear memory the module declares, which is whole pages of 65536 bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartModuleMemory {
    /// The units' values.
    pub state: u64,
    /// The values that arrive from the neighbouring parts.
    pub buffers: u64,
    pub stack: u64,
    /// The rest of the pages: tables, message areas, arrays for more units than the part has, and what is unused.
    pub static_data: u64,
    /// The module's code and constants, rounded up to 4096 bytes. The part's configuration, which the module's file
    /// carries too, is not counted: it is read once and not kept.
    pub code: u64,
}

impl PartModuleMemory {
    pub fn total(&self) -> u64 {
        self.state + self.buffers + self.stack + self.static_data + self.code
    }
}

impl PlanPart {
    /// The part as the split alone gives it: without the saved states and where they are kept.
    pub fn without_saves(&self) -> PlanPart {
        PlanPart { memory_bytes: self.memory_bytes.saturating_sub(self.saved_states_bytes), saved_states_bytes: 0, checkpoint_on: Vec::new(), ..self.clone() }
    }
}

/// The saved states a recovery goes back to (REQ-HEAL-3, `rollback`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanCheckpoint {
    /// Steps between two saves.
    pub interval_steps: u64,
    /// Bytes sent between devices for one save of all parts: every part's state, once per device that keeps a copy.
    /// It is in none of the classes of [`Traffic`].
    pub bytes_per_checkpoint: u64,
    /// What every device holds of saves, in the order of the device map. A device can hold saves and no part.
    pub held: Vec<(String, u64)>,
}

/// Which way values go on an interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Both,
    AToB,
    BToA,
}

impl Flow {
    pub fn name(self) -> &'static str {
        match self {
            Flow::Both => "both",
            Flow::AToB => "a_to_b",
            Flow::BToA => "b_to_a",
        }
    }

    pub fn from_name(s: &str) -> Option<Flow> {
        match s {
            "both" => Some(Flow::Both),
            "a_to_b" => Some(Flow::AToB),
            "b_to_a" => Some(Flow::BToA),
            _ => None,
        }
    }

    pub fn a_to_b(self) -> bool {
        self != Flow::BToA
    }

    pub fn b_to_a(self) -> bool {
        self != Flow::AToB
    }
}

/// Exchanges within one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerStep {
    /// A fixed number (1 for a field advanced explicitly).
    Times(u64),
    /// Until the values converge: the relative tolerance and the most exchanges.
    UntilConverged { tolerance: Ratio, max_exchanges: u64 },
}

/// The exchange settings of one interface (REQ-EXC-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exchange {
    pub halo_width: u32,
    pub period_steps: u64,
    pub per_step: PerStep,
    pub direction: Flow,
    /// Bytes of one exchange in each direction (0 for a direction that sends nothing).
    pub bytes_a_to_b: u64,
    pub bytes_b_to_a: u64,
    /// What the run sends here, which the bytes are counted by: values both ways, or (a flux interface of a
    /// field run in flux form) one flux per cut face from the owner and the other side's values back.
    pub form: Form,
}

/// What a run sends over an interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Values,
    Flux,
}

impl Form {
    pub fn name(self) -> &'static str {
        match self {
            Form::Values => "values",
            Form::Flux => "flux",
        }
    }
}

/// An exchange both ways that is prepared for a change at run time: the units whose values are sent, as inclusive ranges,
/// and their bytes. For a problem whose flow changes by a schedule these are all units next to the other part; otherwise
/// the planned direction as it is, and back the units that read across.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub units_a_to_b: Vec<(u64, u64)>,
    pub units_b_to_a: Vec<(u64, u64)>,
    pub bytes_a_to_b: u64,
    pub bytes_b_to_a: u64,
}

/// One interface of the plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanInterface {
    pub id: usize,
    pub a: usize,
    pub b: usize,
    pub kind: Kind,
    /// The part that computes the shared flux of a flux interface (the lower-numbered one).
    pub owner: Option<usize>,
    pub variables: u64,
    /// Bytes of one exchange in one direction (the larger direction when they differ; the two are in
    /// [`Exchange`]).
    pub bytes: u64,
    pub rate_hz: Ratio,
    /// The devices passed, by identifier, and the networks used.
    pub link: Vec<String>,
    pub networks: Vec<String>,
    pub exchange: Exchange,
    /// Steps between exchanges for every pair of fields that crosses the interface (REQ-EXC-1): `(field of the
    /// sending units, field of the receiving units, period)`, field numbers. `exchange.period_steps` is the
    /// shortest of them. In `plan.json` it is `exchange.field_periods`.
    pub field_periods: Vec<(u64, u64, u64)>,
    /// The both-ways exchange to switch to when the dependence turns round at run time (a flow that reverses,
    /// REQ-FLOW-3): the run takes it from here. `None` for an interface that exchanges both ways already and needs
    /// nothing more. In `plan.json` it is `exchange.if_reversed`.
    pub if_reversed: Option<Prepared>,
    /// One training step's traffic over the interface, when the plan is for training (REQ-AI-2): bytes of unit
    /// values and bytes of gradient terms, each both ways together. `None` for a plan that is not for training.
    /// In `plan.json` they are `forward_bytes` and `backward_bytes`.
    pub training: Option<(u64, u64)>,
    /// The power of the communication in watts (REQ-MAP-6).
    pub power_w: Ratio,
    /// The time one exchange takes on the way (REQ-MAP-2): the latency of every network passed, and the bytes of
    /// both directions over every network's bandwidth, in seconds. An interface between devices that share no
    /// network passes several.
    pub latency_s: Ratio,
    pub transfer_s: Ratio,
}

/// One network's load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanNetwork {
    pub id: String,
    /// Bits per second through it, rounded up to a whole number.
    pub load_bps: u64,
    pub capacity_bps: u64,
}

/// The global component (REQ-GL-1): where it runs, how large the summary is, and how often it exchanges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanGlobal {
    /// `coarse_space` for a classical solver, `global_model` for a converted model, [`crate::balance::KIND`] for one that
    /// balances what solvers exchange, [`REDUCTION`] for one that a graph names besides its units.
    pub kind: String,
    pub device: String,
    /// The fields it serves (field numbers).
    pub fields: Vec<u64>,
    /// Numbers each part sends each time (the sum of its residuals and their largest magnitude), the size of the
    /// coarse problem (one unknown per part), and the numbers each part gets back (the whole coarse correction).
    pub summary_per_part: u64,
    pub summary_dimension: u64,
    pub correction_per_part: u64,
    pub period_steps: u64,
    /// `each_iteration`: one summary up and one correction down per iteration of the field's solve. `each_step`: one
    /// of each every `period_steps` steps, at the slower rate of the units on the two sides.
    pub per_step: String,
    /// For a classical solver: the bytes of the summary and the correction of the part that exchanges most, together
    /// and for one exchange (every part's of a `coarse_space`).
    pub bytes_per_part: u64,
    /// The path from each part's device to the global component's device, by identifiers.
    pub links: Vec<Vec<String>>,
    /// For a graph whose fields say `role: global` themselves: the units of those fields, as inclusive ranges.
    /// They are on `device`, in no part, and outside the balance. Empty otherwise; written only when not empty.
    pub units: Vec<(u64, u64)>,
    /// For a global model that is a file of its own ([`crate::sn`]): the file, its hash, and how it serves a
    /// domain of another size (`size_free` or `retrained`). `None` otherwise; written only when present.
    pub artifact: Option<String>,
    pub artifact_sha256: Option<String>,
    pub form: Option<String>,
    /// For a global model that computes edges of a message-passing model with the original's weights
    /// ([`crate::sn::inherit`]): what it computes. The summaries are then the values of these vertices as they are
    /// (`summary: {"mode":"representative"}`). `None` otherwise; written only when present.
    pub representative: Option<Representative>,
    /// A second device that gets the summaries as well and can go on with the component
    /// ([`crate::replica::add_global_replica`]). `None` without one; written only when present.
    pub replica: Option<GlobalReplica>,
    /// For a global model that no single device can hold: the devices that compute it one after another, `device` first
    /// ([`crate::sn::roles`]). It is cut as it is, so nothing it computes changes. Empty otherwise; written only when not
    /// empty.
    pub pieces: Vec<GlobalPiece>,
}

/// One device's piece of a global model that is cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalPiece {
    pub device: String,
    /// What the piece takes there: its weights and the most numbers it holds at one time. A small model on the same device
    /// takes its own memory besides.
    pub memory_bytes: u64,
}

pub use crate::replica::add_global_replica;

/// What a converted model of message passing sends in the rounds inside one set of vertices ([`crate::sn::rows::Sending`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundExchange {
    /// Neighbouring small models exchange every so many rounds, the first included; in between they use the last values.
    pub neighbors_every: u64,
    /// The same for the summaries and the corrections of the global model.
    pub global_every: u64,
    /// The format of every number that is sent: `f32` or `f16` (IEEE binary16).
    pub numbers: String,
}

impl PlanGlobal {
    /// Bytes of one number of a summary or a correction of a `coarse_space`: 8, or 4 when the parts and the
    /// component's device compute in 32-bit floating point.
    pub fn bytes_per_number(&self) -> u64 {
        self.bytes_per_part / (self.summary_per_part + self.correction_per_part).max(1)
    }
}

/// The replica of the global component (REQ-HEAL-4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalReplica {
    pub device: String,
    /// The path from each part's device to the replica's device, by identifiers.
    pub links: Vec<Vec<String>>,
}

/// The vertices whose values the global model reads as they are, and the edges it computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Representative {
    pub vertices: u64,
    pub edges: u64,
}

/// A conserved quantity and how its conservation is kept across the split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conservation {
    pub quantity: String,
    pub method: String,
}

/// The stability record (REQ-ST-1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stability {
    /// `verified` (there is an argument, and `evidence` gives it), `unverified`, or `not_applicable` when nothing is
    /// applied again and again to its own result.
    pub status: String,
    pub method: String,
    /// Named values as text.
    pub evidence: Vec<(String, String)>,
}

impl Default for Stability {
    fn default() -> Self {
        Stability { status: "unverified".to_string(), method: "not_checked".to_string(), evidence: Vec::new() }
    }
}

impl Stability {
    /// The record of a network that is applied once to each input (`task` `infer`), or trained (`train`): no value
    /// goes round again, so there is no step whose stability could be asked for. A network applied to its own output
    /// has a record of its own ([`crate::sn::stability::record`]).
    pub fn of_network(task: &str) -> Stability {
        let (method, note) = match task {
            "train" => ("training", "whether the training converges was not examined"),
            _ => ("single_pass", "each input goes through the network once; feeding it its own output was not examined"),
        };
        Stability { status: "not_applicable".to_string(), method: method.to_string(), evidence: vec![("note".to_string(), note.to_string())] }
    }

    /// The record of a joint tree (an MJCF file): like a graph given directly it comes without an update formula, so
    /// Dyne has nothing whose stability it could examine.
    pub fn of_joint_tree() -> Stability {
        let note = "a joint tree comes without an update formula; the program that runs the plan answers for its stability";
        Stability { status: "not_applicable".to_string(), method: "none".to_string(), evidence: vec![("note".to_string(), note.to_string())] }
    }
}

/// The plan's guarantees.
/// [`Guarantees::equivalence_reference`] of a plan with a global component.
const TWO_LEVEL: &str = "two_level_single_device";

/// What a plan with a global component says of its tolerance to the plain single-device solution where the condition
/// number of the system is not known. Two runs that both end at a relative residual of at most `r`, for the same
/// right-hand side, have residuals that differ by at most `2r`; how far the solutions then differ depends on the
/// problem ([`difference_bound`]).
const TOLERANCE_IS_A_CRITERION: &str = "tolerance_to_plain_single_device is a criterion, not a bound: the solver bounds each run's residual, not the difference of the two solutions; a run with --verify-single measures that difference, where `dyne run` can run the problem";
/// The same where it is known ([`PlanOptions::condition_bound`]).
const TOLERANCE_IS_A_BOUND: &str = "tolerance_to_plain_single_device is a bound on the relative L2 difference of the two solutions: 2 x condition number x solve tolerance, with an allowance for rounding in it. The difference is usually far smaller: `dyne run` with --verify-single measures it, and fails above the bound";
/// The same where the bound would not be below 1.
const NO_BOUND_BELOW_ONE: &str = "tolerance_to_plain_single_device is null: the bound, 2 x condition number x solve tolerance with an allowance for rounding, is not below 1 here and would say nothing. The condition number grows with the square of the grid's side; a smaller solve_tolerance, or f64, gives a bound";

/// An upper bound on the relative L2 difference of two solves of one symmetric positive definite system
/// `u = c + W u` (weights not negative, their sum per row at most 1; at most `terms` of them) with `points` unknowns
/// and a condition number of at most `condition`, computed in `arithmetic`, that both end when the residual they
/// compute is at most `tolerance` times the right-hand side. Rounded up to three digits.
///
/// With `l`, `L` the smallest and largest eigenvalue and true residuals of at most `r |c|`:
/// `|u1 - u2| <= 2 r |c| / l` and `|c| <= L |u2| + r |c|`, so the relative difference is at most `2 k r / (1 - r)`.
/// The true residual can be larger than the computed one. With `e` the unit of rounding: the two sums of `points`
/// squares are each right to a factor `1 + (points + 2) e`, which together changes the ratio of the norms by at most
/// `1 + 2 (points + 2) e`; and each value of the residual, a sum of `terms + 2` numbers, is off by at most
/// `(terms + 3) e` times their magnitudes, in the norm `|c| + 2 |u|`, which over both solves is at most
/// `10 (terms + 3) e |u2|` while the bound is below 1. `None` when it is not, or when a number does not fit.
pub fn difference_bound(condition: Ratio, tolerance: Ratio, points: u64, terms: u64, arithmetic: crate::builtin_run::Arithmetic) -> Option<Ratio> {
    let bits = if arithmetic == crate::builtin_run::Arithmetic::F32 { 24 } else { 53 };
    let e = Ratio::new(1, 1 << bits)?;
    let of_sums = e.checked_mul(Ratio::from_int(points.checked_add(2)?.checked_mul(2)?))?;
    if of_sums >= Ratio::ONE {
        return None;
    }
    let of_terms = e.checked_mul(Ratio::from_int(terms.checked_add(3)?.checked_mul(5)?))?;
    let r = round_up(tolerance.checked_mul(Ratio::ONE.checked_add(of_sums)?)?.checked_add(of_terms)?, 1000)?;
    let of_residual = Ratio::new(r.num(), r.den().checked_sub(r.num())?)?;
    let bound = round_up(round_up(condition, 1000)?.checked_mul(Ratio::from_int(2))?.checked_mul(of_residual)?, 100)?;
    (bound < Ratio::ONE).then_some(bound)
}

/// The rounds within which the plain iteration brings the residual to `tolerance` times the right-hand side, for a
/// system `u = c + W u` with a symmetric `W` whose eigenvalues lie between `-(1 - l)` and `1 - l`, and whose condition
/// number `(2 - l) / l` is at most `condition`: a round multiplies the residual's norm by at most `1 - l`, so
/// `ln(1 / tolerance) / l` rounds are enough. Rounding, and messages that come late, are not in it.
pub fn rounds_needed(condition: Ratio, tolerance: Ratio) -> u64 {
    libm::ceil(-libm::log(tolerance.to_f64()) * (condition.to_f64() + 1.0) / 2.0) as u64
}

/// The largest number of rounds a plan allows when the user has set none: `usual`, or twice [`rounds_needed`], rounded up
/// to two digits, if that is more.
pub fn rounds_allowed(usual: u64, condition: Ratio, tolerance: Ratio) -> u64 {
    let twice = rounds_needed(condition, tolerance).saturating_mul(2);
    if twice <= usual {
        return usual;
    }
    round_up(Ratio::from_int(twice), 10).and_then(|x| u64::try_from(x.num()).ok()).unwrap_or(twice)
}

/// How the note begins that says a plan's largest number of rounds was derived.
pub(crate) const ROUNDS_DERIVED: &str = "the largest number of rounds of the solve, ";

/// The smallest decimal number that is not below `x` and has as many digits as `least`, a power of ten (100: three).
fn round_up(x: Ratio, least: u128) -> Option<Ratio> {
    let (mut num, mut den, mut up, mut down) = (x.num(), x.den(), 1u128, 1u128);
    if num == 0 {
        return Some(Ratio::ZERO);
    }
    while num / den < least {
        num = num.checked_mul(10)?;
        down = down.checked_mul(10)?;
    }
    while num / den >= 10 * least {
        den = den.checked_mul(10)?;
        up = up.checked_mul(10)?;
    }
    Ratio::new(num.div_ceil(den).checked_mul(up)?, down)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Guarantees {
    /// `bit_exact` in synchronous mode (`exact`); `tolerance` in realtime mode, with the relative L2 error allowed against one
    /// device in `equivalence_tolerance` and no reference (REQ-EX-2).
    pub equivalence: String,
    /// With a global component: what the split run equals bit for bit (`two_level_single_device`: the same
    /// iteration with the same parts, summaries and coarse solve, run on one device), and the tolerance by which
    /// its difference from the solution of the plain single-device iteration is judged: a bound on it where the
    /// condition number of the system is known ([`difference_bound`]; `None` where that is not below 1), a criterion otherwise, because the solver
    /// bounds the residual of each run and not the difference of two solutions. With a part whose solver was replaced by
    /// a network: [`SAME_SOLVERS`], and no tolerance to the solver it had. `None` otherwise.
    pub equivalence_reference: Option<String>,
    pub equivalence_tolerance: Option<Ratio>,
    /// For a model that was rebuilt and is compared by a measure (`equivalence` is `task_metric`): the measure.
    /// `None` otherwise; written only when present.
    pub task_metric: Option<TaskMetric>,
    /// `inherit` for a model divided anew with its trained weights and formulas unchanged
    /// ([`crate::sn::inherit`]). `None` otherwise; written only when present.
    pub conversion: Option<String>,
    /// The number format every sum is taken in (`f64`), rounded once to the format of the values. `None` when sums are in the format of the values; written only when present.
    pub sums: Option<String>,
    /// What computes parts of the model in place of Dyne's own arithmetic (`onnxruntime-cuda`: the crate `dyne-gpu`). The
    /// equivalence is then a tolerance. `None` otherwise; written only when present.
    pub backend: Option<String>,
    pub conservation: Vec<Conservation>,
    pub stability: Stability,
    /// `approximate` when lost state is made up from the neighbours' values instead of restored exactly
    /// ([`crate::heal::Recovery::Reconstruct`]). Written only when set.
    pub recovery: Option<String>,
    /// For the task `train`: `bit_exact` or `deterministic` (REQ-TASK-3). Written only when present.
    pub training: Option<String>,
    /// With a part on a fixed-point device and a run stated: the error bound of rounding to nearest. Written only
    /// when present.
    pub fixed_point: Option<FixedPoint>,
}

/// What a run in fixed point can differ by from 64-bit floating point (REQ-MAP-3), for the format with the fewest
/// fraction bits among the parts, and the magnitude the values were assumed to have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedPoint {
    pub format: String,
    pub steps: u64,
    pub operations: u64,
    /// The bound worked out from the equation and the formats, for the run's own arithmetic: the difference is never
    /// larger ([`crate::fixed_run::MixedDiffusion::error_bound`]). `None` (`null`) where there is none: it is not
    /// finite, the fixed-point run refuses the problem, or the plan was built without the problem.
    pub bound: Option<Ratio>,
    /// A guide value and no bound: `steps * operations * 2^-(fraction bits + 1)`. It leaves out the conversion of the
    /// coefficients, and a run can be further off than it.
    pub bound_guide: Ratio,
    pub magnitude: Ratio,
}

/// The measure of a rebuilt model against its original, on data set aside ([`crate::sn`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskMetric {
    /// The measure's name, for example `one_minus_relative_l2`.
    pub metric: String,
    /// The value reached, as the shortest text that reads back to the same 64-bit number.
    pub value: String,
    /// The value the measure had to reach; `None` when none was set: the value is recorded and reported, and
    /// nothing is passed or failed on it (`null` in the JSON).
    pub threshold: Option<Ratio>,
    pub data_sha256: String,
    pub seed: u64,
    /// The samples of one training step, which change the value as the seed does. `None` without training; written only
    /// when present.
    pub batch: Option<u64>,
    /// Training steps (0 for a conversion without training).
    pub steps: u64,
    /// For a model with several outputs, whose units differ: the measure of each, by its name. `value` is then the measure
    /// of all with every output divided by its standard deviation over the data. Written only when there are any.
    pub groups: Vec<(String, String)>,
    /// `Some(r)`: **the value does not hold for this plan.** It was measured with the neighbours of revision `r` of
    /// `resource.yaml`; the neighbours, or the parts that the global model reaches, have changed since, and nothing was
    /// measured with the present ones. Written only then.
    pub measured_at_revision: Option<u64>,
}

/// The reasons of one decision (REQ-SP-8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    /// The interface the decision is about; `None` for one about the whole plan.
    pub interface: Option<usize>,
    /// The rule applied (`REQ-SP-7`, ...) or a warning code (`W_STRONG_CUT`).
    pub rule: String,
    /// Where the decision comes from: `equation`, `coefficient`, `geometry`, `device`, `capacity`.
    pub source: Vec<String>,
    pub evidence: Vec<(String, String)>,
    /// Candidates that lost: a description and why.
    pub alternatives: Vec<(String, String)>,
    pub text: String,
}

/// The decisions of a plan whose interfaces were `old` and are `new` now (a conversion settles them after the split):
/// each with its interface's new number, and the bytes, the way and the text of an interface's reasons as the interface
/// has them, in numbers of `number_bytes`. Those of an interface that is gone are left out; one that came to be later
/// gets a reason of its own.
pub(crate) fn follow_interfaces(decisions: &[Decision], old: &[PlanInterface], new: &[PlanInterface], number_bytes: u64) -> Vec<Decision> {
    const MEET: &str = " meet here: ";
    let mut out = Vec::with_capacity(decisions.len());
    for d in decisions {
        let mut d = d.clone();
        if let Some(k) = d.interface {
            let Some(i) = old.get(k).and_then(|o| new.iter().find(|i| (i.a, i.b) == (o.a, o.b))) else { continue };
            d.interface = Some(i.id);
            for (name, value) in &mut d.evidence {
                match name.as_str() {
                    "bytes_a_to_b" => *value = i.exchange.bytes_a_to_b.to_string(),
                    "bytes_b_to_a" => *value = i.exchange.bytes_b_to_a.to_string(),
                    "path" => *value = i.link.join(" > "),
                    _ => {}
                }
            }
            // "Parts a and b meet here: ... (mean of all edges x); V values go from ... over NETWORK. Its ..."
            if let Some(end) = d.text.contains(MEET).then(|| d.text.find("); ")).flatten() {
                let note = d.text.find(" Its coefficient factor").map_or("", |at| &d.text[at..]);
                let numbers = |bytes: u64| bytes / number_bytes.max(1);
                let way = if i.networks.is_empty() { "on one device".to_string() } else { format!("over {}", i.networks.join(" > ")) };
                d.text = format!("{}); {} values go from part {} to part {} and {} back, {way}.{note}", &d.text[..end], numbers(i.exchange.bytes_a_to_b), i.a, i.b, numbers(i.exchange.bytes_b_to_a));
            }
        }
        out.push(d);
    }
    for i in new.iter().filter(|i| !old.iter().any(|o| (o.a, o.b) == (i.a, i.b))) {
        out.push(Decision {
            interface: Some(i.id),
            rule: "REQ-SN-2".to_string(),
            source: vec!["device".to_string()],
            evidence: vec![("bytes_a_to_b".to_string(), i.exchange.bytes_a_to_b.to_string()), ("bytes_b_to_a".to_string(), i.exchange.bytes_b_to_a.to_string()), ("path".to_string(), i.link.join(" > "))],
            alternatives: Vec::new(),
            text: format!("Parts {} and {} are neighbours: places of theirs are connected, and their devices talk to each other directly.", i.a, i.b),
        });
    }
    out
}

/// How a field that is solved by iteration ends (REQ-EXC-1): a round is one exchange and one residual check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanSolver {
    /// The residual, relative to the right-hand side (2-norms), at which the solve ends.
    pub tolerance: Ratio,
    /// The most rounds it may take.
    pub max_rounds: u64,
    /// The rounds of one step the plan's load, deadline, power and traffic are counted for (the setting
    /// `solve_rounds`). `None`: one round; written only when present.
    pub counted_rounds: Option<u64>,
}

/// The partition plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionPlan {
    pub version: u64,
    pub input: PlanInput,
    /// `exact`.
    pub mode: String,
    /// `structure_native`, `exact_partition` or `distributed` (REQ-SN-1), from `structure_native`.
    pub kind: String,
    pub structure_native: StructureNative,
    /// `infer` or `train` (REQ-TASK-1).
    pub task: String,
    pub analysis: Analysis,
    pub parts: Vec<PlanPart>,
    pub interfaces: Vec<PlanInterface>,
    pub networks: Vec<PlanNetwork>,
    pub traffic: Traffic,
    /// One-way couplings: the first field is computed before the second (field numbers).
    pub order: Vec<(u64, u64)>,
    /// Upstream and downstream parts (REQ-FLOW-2): for every interface whose values go one way, the sending part
    /// before the receiving one, as `(first, then)` pairs in interface order. The pairs have no cycle; when the
    /// one-way interfaces do form a cycle (a flow that circulates) the list is empty and only each interface's
    /// `direction` holds. Parts that are neither upstream nor downstream of each other are simply not paired.
    pub part_order: Vec<(usize, usize)>,
    /// The exchanges that follow one another within one step: 1, or for a model whose fields are computed one
    /// after the other (the layers of a network) the most cut links between them on any path. The latency
    /// counts this many times in the step time.
    pub rounds: u64,
    /// For a converted model of message passing that sends less than every value of every round: what it sends. Written only
    /// when present.
    pub round_exchange: Option<RoundExchange>,
    /// The most small steps a place takes within one step (local time steps); 1 without, and then not written.
    pub substeps: u64,
    /// For a plan with a field solved by iteration: how the solve ends, also when the plan has one part and no
    /// interface. The interfaces' `per_step` says the same. `None` otherwise; written only when present.
    pub solver: Option<PlanSolver>,
    pub global: Option<PlanGlobal>,
    pub guarantees: Guarantees,
    /// Failed device and the plan to switch to; empty until the fallback plans exist.
    pub fallbacks: Vec<(String, String)>,
    /// Devices whose loss leaves no valid plan, with the reason (single points of failure; [`crate::heal`]).
    /// Written among `fallbacks` with `plan: null`.
    pub single_points: Vec<(String, String)>,
    /// Units no alive, reachable device can take: the unit, the reason in a word and in a sentence. They are in
    /// no part. Written only when there are any.
    pub suspended: Vec<(u64, String, String)>,
    /// The saved states of the recovery `rollback`. `None` without saves; written only when present.
    pub checkpoint: Option<PlanCheckpoint>,
    /// The parts of the model that ONNX Runtime runs ([`crate::fallback`]). Written only when there are any; the
    /// guarantee of equivalence is then a tolerance.
    pub fallback_blocks: Vec<FallbackRecord>,
    pub decisions: Vec<Decision>,
    pub seed: Option<u64>,
}

/// One part of the model that has no implementation of Dyne's own: the unit that stands for it, its nodes (their
/// positions in the model file and their names), their operators, and the device it was placed on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FallbackRecord {
    pub unit: u64,
    pub nodes: Vec<u64>,
    pub node_names: Vec<String>,
    pub operators: Vec<String>,
    pub device: String,
}

/// Bytes per second of one network, or of all together (REQ-TRAF-1), exact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrafficRow {
    /// Raw sensor data that leaves the device of its sensor (0: the units that read a sensor are on its device).
    pub raw_sensor: Ratio,
    /// The interfaces' exchanges, both directions, one exchange per step counted for a field solved by iteration.
    pub interface: Ratio,
    /// Summaries to the global component and corrections back, one of each per step counted.
    pub summary: Ratio,
    /// What a device makes of its own sensor's readings and sends to the device that computes the place the sensor
    /// sees ([`crate::coupling::Delivery`]). `None`, and not written, when the input says nothing of such data: no
    /// traffic of this kind is known then.
    pub sensor_input: Option<Ratio>,
    /// The traffic when everything is collected on one device, calculated and never sent: every sensor's raw data goes to the
    /// fastest device over the path of the smallest transfer time, and the data of `sensor_input` by the same rule, as that
    /// device owns every place. Of a device whose raw data is declared only that is counted, and not also what is worked out from
    /// it: who has the raw data can do that alone. To be compared with [`TrafficRow::divided`].
    pub centralized_baseline: Ratio,
}

impl TrafficRow {
    pub(crate) const ZERO: TrafficRow = TrafficRow { raw_sensor: Ratio::ZERO, interface: Ratio::ZERO, summary: Ratio::ZERO, sensor_input: None, centralized_baseline: Ratio::ZERO };

    /// The traffic when divided: `raw_sensor` (0: never sent to another device), `interface`, `summary`, and `sensor_input`
    /// where it is known. The other amount, for the comparison, is [`TrafficRow::centralized_baseline`]. `None` if the sum
    /// leaves exact 128-bit fractions.
    pub fn divided(&self) -> Option<Ratio> {
        self.raw_sensor.checked_add(self.interface)?.checked_add(self.summary)?.checked_add(self.sensor_input.unwrap_or(Ratio::ZERO))
    }

    /// [`TrafficRow::divided`] in bits per second: the load of a network.
    pub(crate) fn load(&self) -> Option<Ratio> {
        self.divided()?.checked_mul(Ratio::from_int(8))
    }

    /// [`TrafficRow::load`] as the plan states it, rounded up.
    pub(crate) fn load_bps(&self) -> Option<u64> {
        self.load().map(|bits| bits.num().div_ceil(bits.den()).min(u64::MAX as u128) as u64)
    }
}

/// The plan's traffic per network (by identifier, in the device map's order) and in total. A value that passes
/// several networks counts in each of them and once in the total.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Traffic {
    pub networks: Vec<(String, TrafficRow)>,
    pub total: TrafficRow,
    /// For a converted model that is run once per inference: the bytes of one. Written only when present.
    pub per_inference: Option<PerInference>,
}

/// The bytes sent in one inference: between small models, to the global model and back from it. The part on the global
/// model's own device exchanges with it without a network and does not count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerInference {
    pub interface: u64,
    pub summary: u64,
    pub correction: u64,
}

/// Which of the four conditions of a structure-native model hold (REQ-SN-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StructureNative {
    /// Every part and the global component are on exactly one device each; interfaces are real links.
    pub device_mapping: bool,
    /// The parts come from matching the model's structure against the device map.
    pub matching: bool,
    /// Parts exchange with their neighbours only: no interface passes a third device (REQ-SN-2). With the global
    /// component, on whatever path, there are only summaries and corrections.
    pub neighbor_only: bool,
    /// There is a global component.
    pub global_model: bool,
}

impl StructureNative {
    /// `structure_native` when all four hold; else `exact_partition` for a plan in synchronous mode without a global
    /// component, and `distributed` for anything else.
    pub fn kind(&self, exact: bool) -> &'static str {
        if self.device_mapping && self.matching && self.neighbor_only && self.global_model {
            "structure_native"
        } else if exact && !self.global_model {
            "exact_partition"
        } else {
            "distributed"
        }
    }
}

/// What the caller knows beyond the matcher's result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanOptions {
    pub input: PlanInput,
    pub analysis: Analysis,
    pub stability: Stability,
    /// `classical`, `neural` or `hybrid`, for every part.
    pub solver: String,
    /// The number of each field in the graph, by position (`None`: the position itself).
    pub field_ids: Option<Vec<u64>>,
    /// Whether a global component may be placed (REQ-SP-4).
    pub allow_global: bool,
    /// A global model that gathers numbers from the parts, where no field needs a component of its own.
    pub gathering: Option<Gathering>,
    /// Convergence of an iteratively solved field: relative tolerance and the most exchanges per step.
    pub tolerance: Ratio,
    pub max_exchanges: u64,
    /// The fields' run exchanges in flux form (the built-in heat, wave and vibration runs do): a flux interface is
    /// then counted as one flux per cut face from the owner and the other side's values back. Off: values both
    /// ways, which is what the generic executors send. The caller states it; it is recorded per interface as
    /// `exchange.form`.
    pub flux_form: bool,
    /// Bytes of one number of a summary or a correction.
    pub summary_value_bytes: u64,
    /// Write a description per part ([`PlanFiles::artifacts`]). Off for a graph given directly (REQ-IR-6).
    pub artifacts: bool,
    /// Per field (by position): the couplings an empty box of the same size would have, and how many of them the
    /// shape (solid cells) and zero coefficients took away. Empty when not known (no template).
    pub shape: Vec<(u64, u64, u64)>,
    /// How far a cut edge's strength or coefficient factor must be from the mean to be named: 2 means twice or half.
    pub notable_ratio: u64,
    /// The data type of the model, if it has one of its own (a network's weights): a floating-point type wins
    /// over a device's number format in `parts[].target`.
    pub model_dtype: Option<crate::device_map::Numeric>,
    /// For a plan with the task `train`: `bit_exact` or `deterministic` (REQ-TASK-3), recorded as
    /// `guarantees.training`.
    pub train_guarantee: Option<String>,
    /// What a run on fixed-point devices will do, for the bound recorded in `guarantees.fixed_point` when a part's
    /// target is a fixed-point format: `(steps, operations of one update, assumed magnitude of the values)`.
    pub fixed_point_run: Option<(u64, u64, Ratio)>,
    /// The realtime run exchanges values where the synchronous one exchanges fluxes (heat conduction, the exception to REQ-SP-3
    /// decided on 2026-12-28): the plan of a realtime split counts values both ways and says that conservation is not
    /// guaranteed.
    pub values_in_realtime: bool,
    /// The model's values are in the format of the device that computes them, 8 bytes each in the graph (a problem's
    /// are; [`partition_instance`] sets this): see [`Demand::values_in_device_format`]. With `model_dtype` as well,
    /// every device computes in that format, whatever its own (`--set compute_format=f32`).
    pub values_in_device_format: bool,
    /// Only devices of this number format get parts; the others are recorded as in
    /// [`crate::matching::match_one_format`]. `None`: any device.
    pub only_format: Option<crate::device_map::Numeric>,
    /// [`PlanOptions::tolerance`] for a plan whose parts all compute in 32-bit floating point, where rounding can keep
    /// a residual above a smaller one however long the solve runs.
    pub single_tolerance: Ratio,
    /// For a field solved by iteration: an upper estimate of the condition number of its system
    /// ([`crate::solvers::poisson_condition`]), from which the plan bounds the difference between the split solve and
    /// the plain one. `None`: not known.
    pub condition_bound: Option<Ratio>,
    /// Take the largest number of rounds of such a solve from [`PlanOptions::condition_bound`] and the tolerance where that
    /// is more than [`PlanOptions::max_exchanges`] ([`rounds_allowed`]): for a user who has set no number.
    pub rounds_from_condition: bool,
    /// The largest sum of the neighbours' weights, for a problem whose every new value is a weighted mean of the unit's own
    /// value and its neighbours' (`neighbour_weights` in this file; [`partition_instance`] sets it). With values exchanged none of them can
    /// then leave the range of the first ones, also in realtime mode, and a realtime split is verified (`late_values`).
    pub neighbour_weights: Option<crate::rational::Rational>,
    /// For a field solved by iteration: the rounds of one step that the load, the deadline, the power and the traffic are
    /// counted for. `None`: one.
    pub solve_rounds: Option<u64>,
    /// For a problem whose flow changes by a schedule: the pairs of units next to each other, whichever way the flow
    /// runs. The exchange prepared at an interface ([`Prepared`]) then covers every unit next to the other part.
    pub next_to: Vec<(usize, usize)>,
    /// The parts on microcontrollers are modules that ask for this ([`crate::part_module`]); `None`: the model has
    /// no modules, and a part needs what its units need.
    pub modules: Option<crate::matching::ModuleSizes>,
    /// Parts in fixed point are modules too, on any kind of device, and can be on microcontrollers.
    pub fixed_point_modules: bool,
    /// The bound of that run ([`FixedPoint::bound`]).
    pub fixed_point_bound: Option<Ratio>,
    /// Realtime mode: the relative L2 error allowed against one device (REQ-EX-2). `None`: 1/100000, or 1/1000
    /// when a part's target is a fixed-point format, or for an iterative solve whose parts all compute in f32.
    pub realtime_tolerance: Option<Ratio>,
    /// The most small steps a place takes within one step (local time steps, REQ-ST-5); 1 without. The exchange
    /// stays once per whole step. Recorded as the plan's `substeps` when above 1.
    pub substeps: u64,
    /// The same per unit, for each part's `substeps`; empty without local time steps.
    pub unit_substeps: Vec<u32>,
    /// The units' memory in the graph already holds what they receive of values the graph lists (`sends`), as in
    /// [`crate::train::training_graph`]: see [`Demand::received_in_units`].
    pub received_in_units: bool,
    /// `infer` (the default) or `train` (REQ-TASK-1), recorded as the plan's `task`.
    pub task: String,
    /// Go on when a field's stability cannot be verified (REQ-ST-3): the plan then says `unverified`. `false`
    /// stops with `E_STABILITY_UNVERIFIED`.
    pub allow_unverified: bool,
}

/// A global model beside parts that reach only their neighbours: every part sends it some numbers every so many steps, and
/// it sends some back to each. What the numbers are and what it does with them is its kind's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gathering {
    /// The steps between two summaries, at least 1.
    pub every: u64,
    /// The numbers a part sends: so many, and so many more for each of its neighbours.
    pub up: u64,
    pub up_per_neighbour: u64,
    /// The numbers every part gets back.
    pub down: u64,
    /// Bytes of one number.
    pub number_bytes: u64,
    pub kind: GatheringKind,
}

/// What a [`Gathering`] is for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GatheringKind {
    /// It balances what the parts exchange ([`crate::balance`]), for a problem computed by classical solvers only.
    FluxBalance {
        /// What it balances, in words.
        quantity: String,
        /// Whether late values can make the run grow without bound: balancing does not prevent that.
        can_grow: bool,
    },
    /// What the graph says of it ([`crate::coupling::Reduction`]): the numbers are known, and what is computed from them is
    /// up to the program that runs the plan.
    Reduction,
}

/// `plan.global.kind` of [`GatheringKind::Reduction`].
pub const REDUCTION: &str = "reduction";

impl Gathering {
    /// The global model that a graph names besides its units.
    pub fn reduction(r: crate::coupling::Reduction) -> Gathering {
        Gathering { every: r.every, up: r.up, up_per_neighbour: 0, down: r.down, number_bytes: r.bytes, kind: GatheringKind::Reduction }
    }

    /// The global model that balances `quantity`.
    pub fn flux_balance(every: u64, quantity: &str, can_grow: bool) -> Gathering {
        let (up_per_neighbour, up) = (1, crate::balance::WATCHED);
        Gathering { every, up, up_per_neighbour, down: 1, number_bytes: 8, kind: GatheringKind::FluxBalance { quantity: quantity.to_string(), can_grow } }
    }

    /// The numbers of a part with so many neighbours: sent, and got back.
    pub fn numbers(&self, neighbours: u64) -> (u64, u64) {
        (self.up + self.up_per_neighbour * neighbours, self.down)
    }

    /// `plan.global.kind`.
    fn kind_name(&self) -> &'static str {
        match self.kind {
            GatheringKind::FluxBalance { .. } => crate::balance::KIND,
            GatheringKind::Reduction => REDUCTION,
        }
    }

    fn evidence(&self, device: &str) -> Vec<(String, String)> {
        let quantity = match &self.kind {
            GatheringKind::FluxBalance { quantity, .. } => quantity,
            GatheringKind::Reduction => "not known here",
        };
        [("kind", self.kind_name()), ("device", device), ("period_steps", &self.every.to_string()), ("quantity", quantity)].map(|(k, v)| (k.to_string(), v.to_string())).to_vec()
    }

    fn text(&self, device: &str, realtime: bool) -> String {
        let GatheringKind::FluxBalance { quantity, can_grow } = &self.kind else {
            return format!("A global model on {device} gathers from all parts: every {} steps each part sends it {} numbers and gets {} back, {} bytes each. What it computes from them is up to the program that runs this plan.", self.every, self.up, self.down, self.number_bytes);
        };
        let mut text = format!("A global model on {device} balances what neighbouring parts exchange ({}): every {} steps each part sends the sums of what flowed over its borders as it reckoned them, and gets back half of what does not agree with its neighbours' sums.", quantity, self.every);
        text += if realtime {
            " It repairs totals that late and lost messages change, not the values' distribution, and it does not make the real-time mode stable."
        } else {
            " In the synchronous mode the sums agree to the bit and nothing is given back: the result is that of one device."
        };
        if realtime && *can_grow {
            text += " This equation can grow without bound when messages are late, with this global model and without.";
        }
        text
    }
}

impl Default for PlanOptions {
    fn default() -> Self {
        PlanOptions {
            input: PlanInput::default(),
            analysis: Analysis::default(),
            stability: Stability::default(),
            solver: "classical".to_string(),
            field_ids: None,
            allow_global: true,
            gathering: None,
            tolerance: ratio(1, 1_000_000),
            max_exchanges: 10_000,
            summary_value_bytes: 8,
            flux_form: false,
            artifacts: true,
            shape: Vec::new(),
            notable_ratio: 2,
            model_dtype: None,
            train_guarantee: None,
            fixed_point_run: None,
            fixed_point_bound: None,
            values_in_realtime: false,
            values_in_device_format: false,
            only_format: None,
            single_tolerance: ratio(1, 10_000),
            condition_bound: None,
            rounds_from_condition: false,
            neighbour_weights: None,
            solve_rounds: None,
            next_to: Vec::new(),
            modules: None,
            fixed_point_modules: false,
            realtime_tolerance: None,
            substeps: 1,
            unit_substeps: Vec::new(),
            received_in_units: false,
            task: "infer".to_string(),
            allow_unverified: false,
        }
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Attoseconds as seconds in decimal, exactly (trailing zeros dropped).
fn seconds(attoseconds: u128) -> String {
    let (whole, frac) = (attoseconds / 1_000_000_000_000_000_000, attoseconds % 1_000_000_000_000_000_000);
    let digits = format!("{frac:018}");
    let digits = digits.trim_end_matches('0');
    if digits.is_empty() {
        format!("{whole}")
    } else {
        format!("{whole}.{digits}")
    }
}

/// A 64.64 fixed-point value in decimal with nine digits after the point, rounded down.
fn fixed_text(x: u128) -> String {
    let (whole, frac) = (x >> 64, x & ((1u128 << 64) - 1));
    format!("{whole}.{:09}", (frac * 1_000_000_000) >> 64)
}

/// The description of one part for its device: what it computes and what it exchanges. Its hash changes only when
/// the part's own units or exchanges change (REQ-OPS-2).
fn part_artifact(part: &PlanPart, interfaces: &[PlanInterface], sent: &[(Vec<usize>, Vec<usize>)], global: Option<&PlanGlobal>) -> String {
    let mut mine = Vec::new();
    for (i, s) in interfaces.iter().zip(sent) {
        if i.a != part.id && i.b != part.id {
            continue;
        }
        let (out, inn) = if i.a == part.id { (&s.0, &s.1) } else { (&s.1, &s.0) };
        mine.push(J::Obj(vec![
            ("interface", J::Num(i.id as u128)),
            ("peer", J::Num(if i.a == part.id { i.b } else { i.a } as u128)),
            ("kind", J::s(i.kind.name())),
            ("owner", J::Bool(i.owner == Some(part.id))),
            ("halo_width", J::Num(i.exchange.halo_width as u128)),
            ("period_steps", J::Num(i.exchange.period_steps as u128)),
            ("per_step", per_step_json(i.exchange.per_step)),
            ("send", J::Arr(out.iter().map(|&u| J::Num(u as u128)).collect())),
            ("receive", J::Arr(inn.iter().map(|&u| J::Num(u as u128)).collect())),
        ]));
    }
    let g = match global {
        None => J::Null,
        Some(g) => J::Obj(vec![
            ("device", J::s(g.device.clone())),
            ("summary_per_part", J::Num(g.summary_per_part as u128)),
            ("period_steps", J::Num(g.period_steps as u128)),
        ]),
    };
    let mut text = J::Obj(vec![
        ("version", J::Num(PLAN_VERSION as u128)),
        ("part", J::Num(part.id as u128)),
        ("solver", J::s(part.solver.clone())),
        ("units", ranges_json(&part.units)),
        ("interfaces", J::Arr(mine)),
        ("global", g),
    ])
    .text();
    text.push('\n');
    text
}

fn ranges_json(r: &[(u64, u64)]) -> J {
    J::Arr(r.iter().map(|&(a, b)| J::Arr(vec![J::Num(a as u128), J::Num(b as u128)])).collect())
}

fn per_step_json(p: PerStep) -> J {
    match p {
        PerStep::Times(n) => J::Num(n as u128),
        PerStep::UntilConverged { tolerance, max_exchanges } => J::Obj(vec![
            ("kind", J::s("until_converged")),
            ("tolerance", J::s(tolerance.text())),
            ("max_exchanges", J::Num(max_exchanges as u128)),
        ]),
    }
}

impl PlanOptions {
    /// Whether device `d` computes a problem's values in 32-bit floating point.
    fn computes_single(&self, supply: &Supply, d: usize) -> bool {
        self.values_in_device_format && crate::device_graph::target_numeric(supply.devices[d].numeric, self.model_dtype) == crate::device_map::Numeric::F32
    }

    /// The tolerance of an iterative solve over the parts of `m`.
    pub(crate) fn tolerance_of(&self, supply: &Supply, m: &Matching) -> Ratio {
        if m.parts.iter().all(|p| self.computes_single(supply, p.device)) {
            self.single_tolerance
        } else {
            self.tolerance
        }
    }
}

/// The both-ways exchange prepared at interface `i` ([`Prepared`]).
fn prepared(i: &crate::matching::InterfaceInfo, direction: Flow, m: &Matching, options: &PlanOptions) -> Option<Prepared> {
    let ranges = |units: &[usize]| crate::suspend::ranges(units.iter().map(|&u| u as u64).collect());
    // (nothing in a neural network can turn round)
    if options.solver == "neural" {
        return None;
    }
    if options.next_to.is_empty() {
        return match direction {
            Flow::AToB => Some(Prepared { units_a_to_b: ranges(&i.a_to_b.units), units_b_to_a: ranges(&i.a_to_b.readers), bytes_a_to_b: i.a_to_b.bytes, bytes_b_to_a: i.a_to_b.reader_bytes }),
            Flow::BToA => Some(Prepared { units_a_to_b: ranges(&i.b_to_a.readers), units_b_to_a: ranges(&i.b_to_a.units), bytes_a_to_b: i.b_to_a.reader_bytes, bytes_b_to_a: i.b_to_a.bytes }),
            Flow::Both => None,
        };
    }
    // the flow has a schedule: every unit next to the other part, whichever way it comes to run
    let border = |from: usize, to: usize| -> Vec<usize> {
        let mut units: Vec<usize> = options.next_to.iter().flat_map(|&(u, w)| [(u, w), (w, u)]).filter(|&(u, w)| m.part[u] == from && m.part[w] == to).map(|x| x.0).collect();
        units.sort_unstable();
        units.dedup();
        units
    };
    let (ab, ba) = (border(i.a, i.b), border(i.b, i.a));
    if direction == Flow::Both && ab == i.a_to_b.units && ba == i.b_to_a.units {
        return None;
    }
    // (one value per unit, of the size of those the plan sends)
    let sent = if i.a_to_b.units.is_empty() { &i.b_to_a } else { &i.a_to_b };
    let value = sent.bytes / (sent.units.len() as u64).max(1);
    Some(Prepared { bytes_a_to_b: value * ab.len() as u64, bytes_b_to_a: value * ba.len() as u64, units_a_to_b: ranges(&ab), units_b_to_a: ranges(&ba) })
}

/// The plan and the files that go with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanFiles {
    pub plan: PartitionPlan,
    /// `(relative path, content)` of every part's description, in part order.
    pub artifacts: Vec<(String, String)>,
}

/// Builds the plan from the matcher's result. Places the global component when a field that reaches everywhere in
/// one step is split (REQ-SP-4); `E_GLOBAL_WITHOUT_COARSE` if that is not allowed or no device reaches every part.
pub fn build_plan(demand: &Demand, supply: &Supply, settings: &Settings, m: &Matching, options: &PlanOptions) -> Result<PlanFiles, SplitError> {
    build_plan_with_means(demand, supply, settings, m, options, None)
}

/// [`build_plan`] for a demand whose edges are not listed one by one (couplings held as blocks, read in a stream:
/// [`crate::dense_stream`]): `edge_means` gives what the decisions' evidence needs of all the edges, the mean of
/// their strengths and of their coefficient factors as 64.64 fixed point. `None`: computed from `demand.edges`.
pub fn build_plan_with_means(
    demand: &Demand,
    supply: &Supply,
    settings: &Settings,
    m: &Matching,
    options: &PlanOptions,
    edge_means: Option<(u128, Option<u128>)>,
) -> Result<PlanFiles, SplitError> {
    let field_id = |f: usize| -> u64 { options.field_ids.as_ref().map_or(f as u64, |ids| ids[f]) };
    let dev_id = |d: usize| supply.devices[d].id.clone();
    let step = m.step_rate_hz;
    let tolerance = options.tolerance_of(supply, m);
    let max_exchanges = match options.condition_bound.filter(|_| options.rounds_from_condition) {
        Some(k) => rounds_allowed(options.max_exchanges, k, tolerance).max(options.solve_rounds.unwrap_or(0)),
        None => options.max_exchanges,
    };
    // the difference from the plain solve: a bound where the condition number is known (none if it is not below 1),
    // otherwise the solve's tolerance as a criterion
    let to_plain = match options.condition_bound {
        Some(k) => {
            let single = m.parts.iter().all(|p| options.computes_single(supply, p.device));
            let mut terms = vec![0u64; demand.units.len()];
            demand.edges.iter().for_each(|x| terms[x.dst] += 1);
            let arithmetic = if single { crate::builtin_run::Arithmetic::F32 } else { crate::builtin_run::Arithmetic::F64 };
            difference_bound(k, tolerance, demand.units.len() as u64, terms.into_iter().max().unwrap_or(0), arithmetic)
        }
        None => Some(tolerance),
    };
    // interfaces
    let mut interfaces: Vec<PlanInterface> = Vec::with_capacity(m.interfaces.len());
    let both_compute = options.values_in_realtime && settings.mode == crate::matching::Mode::Realtime;
    for i in &m.interfaces {
        let direction = match (i.a_to_b.bytes > 0, i.b_to_a.bytes > 0) {
            (true, false) => Flow::AToB,
            (false, true) => Flow::BToA,
            _ => Flow::Both,
        };
        // one period for the interface: one that suits both directions
        let mut period = 0u64;
        let mut halo = 0;
        for d in [&i.a_to_b, &i.b_to_a] {
            if d.bytes > 0 {
                period = gcd(period, d.period_steps);
                halo = halo.max(d.halo_width);
            }
        }
        let period = period.max(1);
        let per_step = if i.iterative {
            PerStep::UntilConverged { tolerance, max_exchanges }
        } else {
            PerStep::Times(1)
        };
        // watts = bytes * 8 * exchanges per second * joules per bit summed over the path (REQ-MAP-6), one exchange
        // per step counted for an iterative field
        let energy = i.networks.iter().fold(Ratio::ZERO, |e, &n| e.checked_add(supply.networks[n].energy_j_per_bit).unwrap_or(e));
        let power_w = i.bytes_per_second.checked_mul(Ratio::from_int(8)).and_then(|x| x.checked_mul(energy)).unwrap_or(Ratio::ZERO);
        let add = |x: Ratio, y: Ratio| x.checked_add(y).unwrap_or(x);
        let latency_s = i.networks.iter().fold(Ratio::ZERO, |l, &n| add(l, ratio(supply.networks[n].latency_ns as u128, 1_000_000_000)));
        let transfer_s = i.networks.iter().fold(Ratio::ZERO, |t, &n| add(t, ratio(i.bytes() as u128 * 8, supply.networks[n].capacity_bps.max(1) as u128)));
        interfaces.push(PlanInterface {
            id: i.id,
            a: i.a,
            b: i.b,
            kind: i.kind,
            // (where values are exchanged each side computes the flux for itself: no owner)
            owner: if both_compute { None } else { i.owner },
            variables: i.variables,
            bytes: i.a_to_b.bytes.max(i.b_to_a.bytes),
            rate_hz: i.rate_hz,
            link: i.link.iter().map(|&d| dev_id(d)).collect(),
            networks: i.networks.iter().map(|&n| supply.networks[n].id.clone()).collect(),
            exchange: Exchange {
                halo_width: halo,
                period_steps: period,
                per_step,
                direction,
                bytes_a_to_b: i.a_to_b.bytes,
                bytes_b_to_a: i.b_to_a.bytes,
                form: if i.kind == Kind::Flux && i.fields.iter().any(|&f| demand.fields[f].flux_form) { Form::Flux } else { Form::Values },
            },
            field_periods: i.field_periods.iter().map(|&(a, b, p)| (field_id(a), field_id(b), p)).collect(),
            if_reversed: prepared(i, direction, m, options),
            training: None,
            power_w,
            latency_s,
            transfer_s,
        });
    }
    // the global component
    let mut net_bits: Vec<Ratio> = m.networks.iter().map(|n| n.load_bps).collect();
    let mut summary_net = vec![Ratio::ZERO; supply.networks.len()];
    let mut summary_total = Ratio::ZERO;
    let global = if m.global_fields.is_empty() {
        None
    } else {
        let name = |f: usize| field_id(f).to_string();
        if !options.allow_global {
            return Err(SplitError::global_without_coarse(name(m.global_fields[0])));
        }
        // one device that reaches every part: the smallest worst path (time for one summary plus latency), then the
        // fastest, then the lowest number
        // (4 bytes per number when the parts and the component's device compute in 32 bits)
        let single = m.parts.iter().all(|p| options.computes_single(supply, p.device));
        let bytes_on = |d: usize| crate::matching::sent_bytes(options.summary_value_bytes, single && options.computes_single(supply, d));
        let chosen = device_of_global(supply, settings, m, &bytes_on, &|d| coarse_memory(m.parts.len() as u64, 2, bytes_on(d)))?;
        let d = match chosen {
            Ok(d) => d,
            Err(Some((needed, limit))) => return Err(on_named(supply, SplitError::infeasible_memory(needed, limit))),
            Err(None) => return Err(SplitError::global_without_coarse(name(m.global_fields[0]))),
        };
        let bytes = bytes_on(d);
        let mut links = Vec::new();
        for p in &m.parts {
            if p.device == d {
                links.push(vec![dev_id(d)]);
                continue;
            }
            let path = supply.paths[p.device][d].as_ref().unwrap();
            links.push(path.devices.iter().map(|&x| dev_id(x)).collect());
            // one summary up and one correction down per step at least
            let add = ratio((2 + m.parts.len() as u128) * bytes as u128 * 8 * step.num(), step.den());
            let add_bytes = ratio((2 + m.parts.len() as u128) * bytes as u128 * step.num(), step.den());
            summary_total = summary_total.checked_add(add_bytes).unwrap_or(summary_total);
            for &n in &path.networks {
                net_bits[n] = net_bits[n].checked_add(add).unwrap_or(net_bits[n]);
                summary_net[n] = summary_net[n].checked_add(add_bytes).unwrap_or(summary_net[n]);
            }
        }
        Some(PlanGlobal {
            kind: "coarse_space".to_string(),
            device: dev_id(d),
            fields: m.global_fields.iter().map(|&f| field_id(f)).collect(),
            summary_per_part: 2,
            summary_dimension: m.parts.len() as u64,
            correction_per_part: m.parts.len() as u64,
            period_steps: 1,
            per_step: "each_iteration".to_string(),
            bytes_per_part: (2 + m.parts.len() as u64) * bytes,
            links,
            units: Vec::new(),
            artifact: None,
            artifact_sha256: None,
            form: None,
            representative: None,
            replica: None,
            pieces: Vec::new(),
        })
    };
    // without one, where the structure is to have a global model all the same
    let mut gathers = None;
    if let (None, Some(b)) = (&global, options.gathering.as_ref().filter(|_| demand.fields.iter().all(|f| !f.iterative))) {
        let numbers = |p: usize| b.numbers(m.interfaces.iter().filter(|i| i.a == p || i.b == p).count() as u64);
        let both = |p: usize| numbers(p).0 + numbers(p).1;
        let most = (0..m.parts.len()).map(both).max().unwrap_or(0);
        // it holds the newest summaries of all parts and what it answers them
        let memory = b.number_bytes * (0..m.parts.len()).map(both).sum::<u64>();
        let d = match device_of_global(supply, settings, m, &|_| b.number_bytes * most, &|_| memory)? {
            Ok(d) => d,
            Err(Some((needed, limit))) => return Err(on_named(supply, SplitError::infeasible_memory(needed, limit))),
            Err(None) => return Err(SplitError::global_without_coarse(b.kind_name().to_string())),
        };
        let mut links = Vec::new();
        for (p, at) in m.parts.iter().enumerate() {
            let path = supply.paths[at.device][d].as_ref().filter(|_| at.device != d);
            links.push(path.map_or(vec![dev_id(d)], |path| path.devices.iter().map(|&x| dev_id(x)).collect()));
            let Some(path) = path else { continue };
            let per_second = ratio((b.number_bytes * both(p)) as u128 * step.num(), step.den() * b.every.max(1) as u128);
            summary_total = summary_total.checked_add(per_second).unwrap_or(summary_total);
            for &n in &path.networks {
                summary_net[n] = summary_net[n].checked_add(per_second).unwrap_or(summary_net[n]);
                net_bits[n] = per_second.checked_mul(Ratio::from_int(8)).and_then(|x| net_bits[n].checked_add(x)).unwrap_or(net_bits[n]);
            }
        }
        gathers = Some(PlanGlobal {
            kind: b.kind_name().to_string(),
            device: dev_id(d),
            fields: (0..demand.fields.len()).map(field_id).collect(),
            summary_per_part: (0..m.parts.len()).map(|p| numbers(p).0).max().unwrap_or(0),
            summary_dimension: m.parts.len() as u64,
            correction_per_part: b.down,
            period_steps: b.every,
            per_step: "each_period".to_string(),
            bytes_per_part: b.number_bytes * most,
            links,
            units: Vec::new(),
            artifact: None,
            artifact_sha256: None,
            form: None,
            representative: None,
            replica: None,
            pieces: Vec::new(),
        });
    }
    let networks: Vec<PlanNetwork> = supply
        .networks
        .iter()
        .zip(&net_bits)
        .map(|(n, load)| PlanNetwork { id: n.id.clone(), load_bps: load.num().div_ceil(load.den()).min(u64::MAX as u128) as u64, capacity_bps: n.capacity_bps })
        .collect();
    // parts and their descriptions
    let sent: Vec<(Vec<usize>, Vec<usize>)> = m.interfaces.iter().map(|i| (i.a_to_b.units.clone(), i.b_to_a.units.clone())).collect();
    let mut parts: Vec<PlanPart> = m
        .parts
        .iter()
        .map(|p| PlanPart {
            id: p.id,
            device: dev_id(p.device),
            units: p.units.iter().map(|&(a, b)| (a as u64, b as u64)).collect(),
            memory_bytes: p.memory_bytes,
            saved_states_bytes: 0,
            compute: p.compute,
            solver: options.solver.clone(),
            target: {
                let d = &supply.devices[p.device];
                (d.class.name().to_string(), crate::device_graph::target_numeric(d.numeric, options.model_dtype).name())
            },
            substeps: p.units.iter().flat_map(|&(a, b)| a..=b).filter_map(|u| options.unit_substeps.get(u)).copied().max().unwrap_or(1).max(1) as u64,
            artifact: options.artifacts.then(|| format!("parts/part-{:04}.json", p.id)),
            artifact_sha256: None,
            checkpoint_on: Vec::new(),
            module: {
                let units = p.units.iter().flat_map(|&(a, b)| a..=b);
                supply.module(p.device, units.clone().count() as u64).map(|(_, linear, code)| {
                    let state = units.map(|u| demand.units[u].memory).sum::<u64>();
                    let buffers = m.interfaces.iter().map(|i| if i.a == p.id { i.b_to_a.bytes } else if i.b == p.id { i.a_to_b.bytes } else { 0 }).sum::<u64>();
                    PartModuleMemory { state, buffers, stack: MODULE_STACK, static_data: linear.saturating_sub(state + buffers + MODULE_STACK), code }
                })
            },
            strip: None,
            board_file: None,
        })
        .collect();
    let mut artifacts = Vec::with_capacity(parts.len());
    for p in parts.iter_mut() {
        if let Some(path) = p.artifact.clone() {
            let text = part_artifact(p, &interfaces, &sent, global.as_ref().or(gathers.as_ref()));
            p.artifact_sha256 = Some(sha256_hex(text.as_bytes()));
            artifacts.push((path, text));
        }
    }
    // guarantees
    let realtime = settings.mode == crate::matching::Mode::Realtime;
    // a shared flux keeps a quantity only where a flux is what is sent, and where both sides use it in the same step
    let mut conservation: Vec<Conservation> = Vec::new();
    for (i, _) in m.interfaces.iter().zip(&interfaces).filter(|(_, p)| !realtime && p.exchange.form == Form::Flux) {
        for &f in i.fields.iter().filter(|&&f| demand.fields[f].flux_form) {
            if let Some(q) = &demand.fields[f].conserved {
                if !conservation.iter().any(|c| c.quantity == *q) {
                    conservation.push(Conservation { quantity: q.clone(), method: "shared_flux".to_string() });
                }
            }
        }
    }
    conservation.sort_by(|a, b| a.quantity.cmp(&b.quantity));
    // late values do no harm if each side computes with values (not the other's flux), in floating point, and nothing else acts on the field
    let mean_of_earlier = options.neighbour_weights.filter(|_| {
        let values = interfaces.iter().all(|i| i.exchange.form == Form::Values);
        values && global.is_none() && gathers.is_none() && options.next_to.is_empty() && !m.parts.iter().any(|p| in_fixed_point(supply, p.device, options))
    });
    let guarantees = Guarantees {
        equivalence: if realtime { "tolerance" } else { "bit_exact" }.to_string(),
        equivalence_reference: if realtime { None } else { global.as_ref().map(|_| TWO_LEVEL.to_string()) },
        equivalence_tolerance: if realtime {
            let fixed = m.parts.iter().any(|p| in_fixed_point(supply, p.device, options));
            // a solve in f32 ends at a larger residual, and two such solves agree to about that: ten times it, as in f64
            let coarse = global.is_some() && m.parts.iter().all(|p| options.computes_single(supply, p.device));
            Some(options.realtime_tolerance.unwrap_or(if fixed || coarse { ratio(1, 1000) } else { ratio(1, 100_000) }))
        } else {
            global.as_ref().and(to_plain)
        },
        task_metric: None,
        conversion: None,
        sums: None,
        backend: None,
        conservation,
        stability: if realtime && (!interfaces.is_empty() || global.is_some()) { late_values(&options.stability, mean_of_earlier) } else { options.stability.clone() },
        recovery: None,
        training: if options.task == "train" { Some(options.train_guarantee.clone().unwrap_or_else(|| "bit_exact".to_string())) } else { None },
        fixed_point: options.fixed_point_run.and_then(|(steps, operations, magnitude)| {
            // the coarsest fixed-point format among the parts
            let mut coarsest: Option<(u8, String)> = None;
            for p in &m.parts {
                let d = &supply.devices[p.device];
                if let crate::device_map::Numeric::Fixed { frac_bits, .. } = crate::device_graph::target_numeric(d.numeric, options.model_dtype) {
                    if coarsest.as_ref().is_none_or(|(f, _)| frac_bits < *f) {
                        coarsest = Some((frac_bits, crate::device_graph::target_numeric(d.numeric, options.model_dtype).name()));
                    }
                }
            }
            coarsest.map(|(frac, format)| FixedPoint {
                format,
                steps,
                operations,
                bound: options.fixed_point_bound,
                bound_guide: ratio(steps as u128 * operations as u128, 1u128 << (frac as u32 + 1).min(127)),
                magnitude,
            })
        }),
    };
    let mut decisions = decisions(demand, supply, settings, m, &interfaces, global.as_ref(), options, edge_means, &guarantees.stability);
    if let (Some(g), Some(b)) = (&gathers, &options.gathering) {
        decisions.push(Decision {
            interface: None,
            rule: "REQ-SP-4".to_string(),
            source: vec!["user".to_string(), if b.kind == GatheringKind::Reduction { "model" } else { "equation" }.to_string()],
            evidence: b.evidence(&g.device),
            alternatives: Vec::new(),
            text: b.text(&g.device, realtime),
        });
    }
    let mut analysis = options.analysis.clone();
    analysis.notes.push(format!("the chosen split was found by: {}", m.label));
    if let (true, Some(format)) = (options.values_in_device_format, options.model_dtype) {
        analysis.notes.push(format!("every device computes in {}, as the setting compute_format asks, whatever its own format", format.name()));
    }
    if !realtime && global.is_some() {
        let what = match (options.condition_bound, to_plain) {
            (None, _) => TOLERANCE_IS_A_CRITERION,
            (Some(_), Some(_)) => TOLERANCE_IS_A_BOUND,
            (Some(_), None) => NO_BOUND_BELOW_ONE,
        };
        analysis.notes.push(what.to_string());
    }
    if let Some(k) = options.condition_bound.filter(|_| max_exchanges > options.max_exchanges) {
        analysis.notes.push(format!(
            "{ROUNDS_DERIVED}{max_exchanges}, is derived from the grid and the tolerance: the plain iteration needs up to about {} (solve_max_exchanges sets another limit); {}",
            rounds_needed(k, tolerance),
            if global.is_some() { "the coarse component of this plan can save some of them" } else { "a plan over several devices has a coarse component, which can save some of them" }
        ));
    }
    // what the bytes of values in f32 are
    let module = |p: usize| supply.modules.get(m.parts[p].device).is_some_and(Option::is_some);
    let single: Vec<usize> = (0..m.parts.len()).filter(|&p| options.computes_single(supply, m.parts[p].device)).collect();
    let between = |of: &dyn Fn(usize) -> bool| m.interfaces.iter().any(|i| [i.a, i.b].iter().all(|p| single.contains(p)) && of(i.a) | of(i.b));
    if m.interfaces.iter().any(|i| [i.a, i.b].iter().all(|&p| single.contains(&p) && !module(p))) {
        analysis.notes.push("values between two parts that both compute in f32 are sent and counted with 4 bytes each, all others with 8".to_string());
    }
    if between(&module) {
        analysis.notes.push("a part that is a WebAssembly module sends and receives 64-bit numbers also where it computes in f32: 8 bytes per value are counted there".to_string());
    }
    if !single.is_empty() {
        analysis.notes.push("memory_bytes counts a part's own values, saved states included, with 8 bytes each also where a part computes in f32: the runs of this library keep them in 64-bit numbers, rounded to f32".to_string());
    }
    if demand.sends.chunk_by(|x, y| x.src == y.src).any(|of| of.iter().map(|x| x.passing).sum::<u64>() > crate::matching::PASSING_PIECE) {
        analysis.notes.push(format!(
            "memory_bytes counts gradient terms and updated numbers from other parts as they arrive, at most {} bytes at one time: a transport must hand them over in pieces of that size or smaller",
            crate::matching::PASSING_PIECE
        ));
    }
    let parts_in_order = part_order(&interfaces, m.parts.len());
    // the four conditions of a structure-native model: the parts are on one device each and come from the matcher;
    // they exchange along the model's own couplings, and two parts are neighbours only when their devices talk
    // directly (REQ-SN-2): over one network, with no third device between them
    let neighbor_only = interfaces.iter().all(|i| i.networks.len() <= 1);
    let structure_native = StructureNative { device_mapping: true, matching: true, neighbor_only, global_model: global.is_some() || gathers.is_some() };
    let mut plan = PartitionPlan {
        version: PLAN_VERSION,
        input: options.input.clone(),
        mode: if realtime { "realtime" } else { "exact" }.to_string(),
        kind: structure_native.kind(!realtime).to_string(),
        structure_native,
        task: options.task.clone(),
        traffic: Traffic { networks: supply.networks.iter().map(|n| (n.id.clone(), TrafficRow::ZERO)).collect(), total: TrafficRow::ZERO, per_inference: None },
        analysis,
        parts,
        interfaces,
        networks,
        order: m.order.iter().map(|&(a, b)| (field_id(a), field_id(b))).collect(),
        part_order: parts_in_order,
        rounds: m.objective.rounds,
        round_exchange: None,
        substeps: options.substeps.max(1),
        solver: demand.fields.iter().any(|f| f.iterative).then_some(PlanSolver { tolerance, max_rounds: max_exchanges, counted_rounds: options.solve_rounds }),
        global: global.or(gathers),
        guarantees,
        fallbacks: Vec::new(),
        single_points: Vec::new(),
        suspended: Vec::new(),
        checkpoint: None,
        fallback_blocks: Vec::new(),
        decisions,
        seed: None,
    };
    // traffic (REQ-TRAF-1)
    let plus = |x: &mut Ratio, y: Ratio| *x = x.checked_add(y).unwrap_or(*x);
    let table = plan.exchange_table(demand)?;
    let mut sent: Vec<(usize, Ratio)> = Vec::new(); // (interface, bytes per second)
    if demand.sends.iter().any(|x| x.returned > 0) {
        // A training step whose parts send sums: one can go between two parts against the direction of every value
        // between them, and the table lists values. The matcher's count, which the load and the step time are from, has it
        sent.extend(m.interfaces.iter().map(|i| (i.id, i.bytes_per_second)));
    } else {
        for (f, (interface, _, _, bytes, _)) in table.flows.iter().zip(plan.expected_exchange(demand, &table, 1)) {
            sent.push((interface, ratio(bytes as u128 * step.num(), step.den() * f.period_steps.max(1) as u128)));
        }
    }
    for (interface, per_second) in sent {
        plus(&mut plan.traffic.total.interface, per_second);
        for &n in &m.interfaces[interface].networks {
            plus(&mut plan.traffic.networks[n].1.interface, per_second);
        }
    }
    plan.traffic.total.summary = summary_total;
    for (n, x) in summary_net.into_iter().enumerate() {
        plan.traffic.networks[n].1.summary = x;
    }
    // every raw edge's data, from the device of its sensor to the fastest device
    let fastest = supply.fastest();
    for e in demand.edges.iter().filter(|e| e.raw) {
        let (Some(to), from) = (fastest, m.device[e.src]) else { continue };
        let rate = demand.units[e.src].rate_hz;
        let per_second = ratio(e.bytes as u128 * rate.num(), rate.den());
        // raw edges are never cut: nothing of them is between devices in this plan
        if m.device[e.dst] != from {
            plus(&mut plan.traffic.total.raw_sensor, per_second);
        }
        if from != to {
            if let Some(path) = &supply.paths[from][to] {
                plus(&mut plan.traffic.total.centralized_baseline, per_second);
                for &n in &path.networks {
                    plus(&mut plan.traffic.networks[n].1.centralized_baseline, per_second);
                }
            }
        }
    }
    let raw: alloc::collections::BTreeSet<usize> = demand.edges.iter().filter(|e| e.raw).map(|e| m.device[e.src]).collect();
    plan.traffic.deliver(&demand.deliveries, &|u| Some(m.device[u]), &|d| raw.contains(&d), supply)?;
    if !demand.deliveries.is_empty() {
        for (net, (_, row)) in plan.networks.iter_mut().zip(&plan.traffic.networks) {
            net.load_bps = row.load_bps().unwrap_or(net.load_bps);
        }
    }
    // (without the couplings one by one the caller counts the traffic, and holds it against the interfaces)
    debug_assert!(edge_means.is_some() || traffic_disagrees(&plan, m).is_none(), "{:?}", traffic_disagrees(&plan, m));
    state_iteration_basis(&mut plan);
    Ok(PlanFiles { plan, artifacts })
}

/// Whether the traffic of a plan is not what the matcher counted for its interfaces, or the load of a network not its
/// traffic: then the two figures in words. Every plan is held against it in a debug build.
pub(crate) fn traffic_disagrees(plan: &PartitionPlan, m: &Matching) -> Option<String> {
    let mut total = Ratio::ZERO;
    for i in &m.interfaces {
        total = total.checked_add(i.bytes_per_second)?;
    }
    if total != plan.traffic.total.interface {
        return Some(format!("the interfaces carry {} bytes per second and the traffic says {}", total.text(), plan.traffic.total.interface.text()));
    }
    plan.networks.iter().zip(&plan.traffic.networks).find_map(|(net, (_, row))| {
        let bits = row.load()?;
        (bits.num().div_ceil(bits.den()) != net.load_bps as u128).then(|| format!("network {} has a load of {} bits per second and a traffic of {}", net.id, net.load_bps, bits.text()))
    })
}

/// The device of a global component: of those that reach every part and have room, the one with the smallest worst path
/// (`bytes(device)` sent and the latency), then the fastest, then the first. `memory(device)`: what the component holds
/// there, next to the part the device has (REQ-SP-5). `Err` inside: none reaches every part, or none of those has room:
/// then the least that is missing, as what is needed and what there is.
#[allow(clippy::type_complexity)]
fn device_of_global(supply: &Supply, settings: &Settings, m: &Matching, bytes: &dyn Fn(usize) -> u64, memory: &dyn Fn(usize) -> u64) -> Result<Result<usize, Option<(u64, u64)>>, SplitError> {
    let mut best: Option<(u128, core::cmp::Reverse<u64>, usize)> = None;
    let mut no_room: Option<(u64, u64)> = None;
    let named = supply.named_global(&m.parts.iter().map(|p| p.device).collect::<Vec<_>>())?;
    for (d, dev) in supply.devices.iter().enumerate() {
        if !supply.may_hold_global(d, named) {
            continue;
        }
        let mut worst = 0u128;
        let mut ok = true;
        for p in m.parts.iter().filter(|p| p.device != d) {
            match &supply.paths[p.device][d] {
                None => ok = false,
                Some(path) => {
                    let time = |n: usize| {
                        let net = &supply.networks[n];
                        (bytes(d) as u128 * 8 * 1_000_000_000_000_000_000) / net.capacity_bps.max(1) as u128 + net.latency_ns as u128 * 1_000_000_000
                    };
                    worst = worst.max(path.networks.iter().map(|&n| time(n)).sum());
                }
            }
        }
        let limit = (dev.memory_bytes as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128) as u64;
        let needed = m.parts.iter().filter(|p| p.device == d).fold(memory(d), |x, p| x.saturating_add(p.memory_bytes));
        if ok && needed > limit {
            if no_room.is_none_or(|(n, l)| needed.saturating_sub(limit) < n.saturating_sub(l)) {
                no_room = Some((needed, limit));
            }
        } else if ok {
            let key = (worst, core::cmp::Reverse(dev.flops), d);
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
    }
    Ok(best.map(|b| b.2).ok_or(no_room))
}

/// The bytes a coarse component of `parts` parts holds: the coarse problem's matrix and right-hand side, and the
/// summaries it is made of, `summary` numbers from every part.
pub(crate) fn coarse_memory(parts: u64, summary: u64, value_bytes: u64) -> u64 {
    value_bytes * (parts * parts + parts + summary * parts)
}

/// The name of the basis of the figures of a plan whose field is solved by iteration (decision `REQ-TRAF-1`), and that
/// of one that counts the rounds of the setting `solve_rounds`.
pub const ONE_ITERATION: &str = "one_iteration_per_step";
pub const COUNTED_ROUNDS: &str = "counted_rounds_per_step";

/// For a plan with a field solved by iteration: states on what basis its figures per second are (one iteration per
/// step, or as many as the setting `solve_rounds` says), and what the traffic is at most, with the largest number of rounds. A statement
/// that is there already is replaced. Other plans stay as they are.
pub(crate) fn state_iteration_basis(plan: &mut PartitionPlan) {
    plan.decisions.retain(|d| !(d.rule == "REQ-TRAF-1" && d.evidence.first().is_some_and(|(k, v)| k == "basis" && (v == ONE_ITERATION || v == COUNTED_ROUNDS))));
    let Some(solver) = plan.solver.filter(|s| !plan.interfaces.is_empty() || s.counted_rounds.is_some()) else { return };
    let (most, counted) = (solver.max_rounds, solver.counted_rounds);
    let more = ratio(most as u128, counted.unwrap_or(1) as u128);
    let at_most = |x: Ratio| x.checked_mul(more).map_or("too large to state".to_string(), |x| x.text());
    let mut evidence = vec![("basis".to_string(), if counted.is_some() { COUNTED_ROUNDS } else { ONE_ITERATION }.to_string())];
    evidence.extend(counted.map(|n| ("rounds_per_step".to_string(), n.to_string())));
    evidence.extend([
        ("max_iterations_per_step".to_string(), most.to_string()),
        ("interface_bytes_per_second_at_most".to_string(), at_most(plan.traffic.total.interface)),
        ("summary_bytes_per_second_at_most".to_string(), at_most(plan.traffic.total.summary)),
    ]);
    plan.decisions.push(Decision {
        interface: None,
        rule: "REQ-TRAF-1".to_string(),
        source: vec![if counted.is_some() { "user" } else { "equation" }.to_string()],
        evidence,
        alternatives: Vec::new(),
        text: match counted {
            Some(n) => format!("A field is solved by iteration. The traffic, the networks' load, the power and the deadline in this plan count {n} rounds per step, as the setting solve_rounds says; the bytes of an exchange, a part's work and the estimated step time are those of one round, and in realtime mode the latency is compared with the time scale of a whole step. The solve ends at its tolerance: it can take fewer rounds, or more, {most} at most."),
            None => format!("A field is solved by iteration. The traffic, the networks' load, the power and the estimated step time in this plan are those of one iteration per step; a step takes as many as the tolerance needs, {most} at most, and each sends at most as much again."),
        },
    });
}

impl Traffic {
    /// The table as the plan's JSON writes it (`{"networks":[…],"total":{…}}`), for the statistics of a run.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        J::Obj(vec![("networks", J::Arr(self.networks.iter().map(|(id, r)| traffic_row(Some(id), r)).collect())), ("total", traffic_row(None, &self.total))]).write(&mut out);
        out
    }
}

fn traffic_row(id: Option<&String>, r: &TrafficRow) -> J {
    let mut o = Vec::new();
    if let Some(id) = id {
        o.push(("id", J::s(id.clone())));
    }
    o.push(("raw_sensor", J::s(r.raw_sensor.text())));
    o.push(("interface", J::s(r.interface.text())));
    o.push(("summary", J::s(r.summary.text())));
    if let Some(x) = r.sensor_input {
        o.push(("sensor_input", J::s(x.text())));
    }
    o.push(("centralized_baseline", J::s(r.centralized_baseline.text())));
    J::Obj(o)
}

/// The upstream and downstream pairs of parts from the one-way interfaces; empty if they form a cycle.
fn part_order(interfaces: &[PlanInterface], parts: usize) -> Vec<(usize, usize)> {
    let pairs: Vec<(usize, usize)> = interfaces
        .iter()
        .filter_map(|i| match i.exchange.direction {
            Flow::AToB => Some((i.a, i.b)),
            Flow::BToA => Some((i.b, i.a)),
            Flow::Both => None,
        })
        .collect();
    // a cycle is left when parts without a part before them are taken away again and again
    let mut left: Vec<(usize, usize)> = pairs.clone();
    let mut alive = vec![true; parts];
    loop {
        let free: Vec<usize> = (0..parts).filter(|&p| alive[p] && !left.iter().any(|&(_, then)| then == p)).collect();
        if free.is_empty() {
            break;
        }
        for p in free {
            alive[p] = false;
            left.retain(|&(first, _)| first != p);
        }
    }
    if left.is_empty() {
        pairs
    } else {
        Vec::new()
    }
}

/// A strength as 64.64 fixed point, rounded down, as the means of the decisions count it.
pub(crate) fn strength_fixed(r: Ratio) -> u128 {
    let whole = r.num() / r.den();
    let (mut rest, mut den) = (r.num() % r.den(), r.den());
    while rest > (u128::MAX >> 64) {
        rest >>= 1;
        den >>= 1;
    }
    (whole.min(u64::MAX as u128) << 64) | ((rest << 64) / den.max(1)).min(u64::MAX as u128)
}

/// The mean of the edges' strengths and of their coefficient factors, as 64.64 fixed point.
fn means(demand: &Demand) -> (u128, Option<u128>) {
    let fx = strength_fixed;
    let n = demand.edges.len().max(1) as u128;
    // sum of (value / n) keeps the sum inside 128 bits
    let strength: u128 = demand.edges.iter().map(|e| fx(e.strength) / n).sum();
    let with: Vec<u128> = demand.edges.iter().filter_map(|e| e.factor).map(fx).collect();
    let factor = (!with.is_empty()).then(|| with.iter().map(|f| f / with.len() as u128).sum());
    (strength, factor)
}

fn decisions(
    demand: &Demand,
    supply: &Supply,
    settings: &Settings,
    m: &Matching,
    interfaces: &[PlanInterface],
    global: Option<&PlanGlobal>,
    options: &PlanOptions,
    edge_means: Option<(u128, Option<u128>)>,
    stability: &Stability,
) -> Vec<Decision> {
    let fx = |r: Ratio| -> u128 {
        let whole = r.num() / r.den();
        let (mut rest, mut den) = (r.num() % r.den(), r.den());
        while rest > (u128::MAX >> 64) {
            rest >>= 1;
            den >>= 1;
        }
        (whole.min(u64::MAX as u128) << 64) | ((rest << 64) / den.max(1)).min(u64::MAX as u128)
    };
    let k = options.notable_ratio.max(1) as u128;
    let (mean_strength, mean_factor) = edge_means.unwrap_or_else(|| means(demand));
    let alternatives: Vec<(String, String)> = m
        .alternatives
        .iter()
        .map(|a| (format!("{} (step time {} s, {} bytes per step between devices)", a.label, seconds(a.objective.t_as), a.objective.bytes), a.reason.clone()))
        .collect();
    let mut out = Vec::new();
    // the whole plan: the objective and how many devices are used
    let slowest = m.parts.iter().max_by_key(|p| (p.compute_as + p.transfer_as + p.latency_as, core::cmp::Reverse(p.id)));
    let mut evidence = vec![
        ("objective".to_string(), "T = max over devices of compute / flops + sum of interface bytes * 8 / bandwidth + largest interface latency".to_string()),
        ("T_s".to_string(), seconds(m.objective.t_as)),
    ];
    match &m.objective.t_exact {
        crate::matching::StepTime::Common((high, low)) => {
            evidence.push(("T_exact_numerator_high_low".to_string(), format!("{high}:{low}")));
            evidence.push(("T_exact_denominator".to_string(), m.t_denominator.to_string()));
        }
        // the speeds and bandwidths have no common denominator within 128 bits
        crate::matching::StepTime::Sum(x) => evidence.push(("T_exact_sum".to_string(), x.iter().map(|(n, d)| format!("{n}/{d}")).collect::<Vec<_>>().join(" + "))),
    }
    evidence.extend([
        ("largest_relative_deviation_from_share_per_1e9".to_string(), m.objective.deviation.to_string()),
        ("cut_strength_times_bytes".to_string(), fixed_text(m.objective.cut_strength_bytes)),
        ("bytes_per_step".to_string(), m.objective.bytes.to_string()),
        ("parts".to_string(), match settings.parts {
            crate::matching::Parts::All => "all".to_string(),
            crate::matching::Parts::Auto => "auto".to_string(),
        }),
    ]);
    if let Some(p) = slowest {
        evidence.push(("slowest_device".to_string(), supply.devices[p.device].id.clone()));
        evidence.push(("slowest_device_compute_s".to_string(), seconds(p.compute_as)));
        evidence.push(("slowest_device_transfer_s".to_string(), seconds(p.transfer_as)));
        evidence.push(("slowest_device_latency_s".to_string(), seconds(p.latency_as)));
    }
    let mut source = vec!["equation".to_string()];
    if m.device_dependent == Some(true) {
        source.push("device".to_string());
    }
    if m.capacity_dependent == Some(true) {
        source.push("capacity".to_string());
    }
    if let Some(d) = m.device_dependent {
        evidence.push(("same_split_on_identical_devices_on_one_wired_network".to_string(), (!d).to_string()));
    }
    if let Some(c) = m.capacity_dependent {
        evidence.push(("same_split_without_memory_limits".to_string(), (!c).to_string()));
    }
    let realtime = settings.mode == crate::matching::Mode::Realtime;
    if realtime {
        // strength * latency in nanoseconds / time scale, summed over the cut edges
        evidence.push(("error_estimate_ns".to_string(), fixed_text(m.objective.e_cut)));
    }
    out.push(Decision {
        interface: None,
        rule: "REQ-SP-7".to_string(),
        source: source.clone(),
        evidence,
        alternatives: alternatives.clone(),
        text: if realtime {
            format!(
                "{} parts on {} devices: among the candidates that keep the deadlines, the latency rule and the bandwidths, the estimated error of cutting is the smallest; the estimated step time is {} s.",
                m.parts.len(),
                supply.devices.len(),
                seconds(m.objective.t_as)
            )
        } else {
            format!(
                "{} parts on {} devices: the estimated step time is {} s, the smallest among the candidates tried.",
                m.parts.len(),
                supply.devices.len(),
                seconds(m.objective.t_as)
            )
        },
    });
    if m.objective.excess > 0 {
        let (n, d) = m.balance_tolerance.unwrap_or((1, 10));
        // which rule stands in the way: memory, units that must share a device, fixed units or sensors; with none
        // of them, the units themselves are too coarse for the shares
        let bound = demand.units.iter().any(|u| u.pin.is_some() || u.sensor.is_some() || u.group.is_some());
        let memory = m.capacity_dependent == Some(true);
        let (source, why) = if crate::matching::bandwidth_in_the_way(demand, supply, settings, &m.device) {
            // (the bandwidth is a mandatory rule in the real-time mode, and comes before the balance)
            (vec!["capacity".to_string()], "No split was found that the networks carry (their bandwidth is a limit in the real-time mode) and that leaves")
        } else if memory || bound {
            let mut source = Vec::new();
            if bound {
                source.push("equation".to_string());
            }
            if memory || !bound {
                source.push("capacity".to_string());
            }
            (source, "No split that keeps the mandatory rules (memory, units that must share a device, fixed units, sensors) leaves")
        } else {
            (
                vec!["equation".to_string(), "device".to_string()],
                "The units are too coarse for the devices' shares: no way of dividing them leaves",
            )
        };
        out.push(Decision {
            interface: None,
            rule: "W_IMBALANCE".to_string(),
            source,
            evidence: vec![
                ("balance_tolerance".to_string(), format!("{n}/{d}")),
                ("largest_relative_deviation_per_1e9".to_string(), m.objective.excess.to_string()),
            ],
            alternatives: Vec::new(),
            text: format!(
                "{why} every device within {n}/{d} of its share of the compute by speed; the split with the smallest largest deviation ({} parts per 10^9) was taken.",
                m.objective.excess
            ),
        });
    }
    if !m.ruled_out_devices.is_empty() {
        let ids: Vec<String> = m.ruled_out_devices.iter().map(|&d| supply.devices[d].id.clone()).collect();
        out.push(Decision {
            interface: None,
            rule: "REQ-SP-7".to_string(),
            source: vec!["device".to_string(), "equation".to_string()],
            evidence: vec![("ruled_out_devices".to_string(), ids.join(","))],
            alternatives: Vec::new(),
            text: format!("Devices {} get no part: the mandatory rules leave them no unit (for a device in the cloud: every unit has a coupling too fast for the way there).", ids.join(", ")),
        });
    }
    if !m.other_format_devices.is_empty() {
        let ids: Vec<String> = m.other_format_devices.iter().map(|&d| supply.devices[d].id.clone()).collect();
        let used = m.parts.first().map_or("", |p| supply.devices[p.device].id.as_str());
        out.push(Decision {
            interface: None,
            rule: "REQ-DET-2".to_string(),
            source: vec!["device".to_string()],
            evidence: vec![("other_format_devices".to_string(), ids.join(","))],
            alternatives: Vec::new(),
            text: format!("Devices {} get no part: they compute in another number format than the devices used (such as {used}), and a run in the synchronous mode (`exact`) over both would not give the bits of one device.", ids.join(", ")),
        });
    }
    for (code, message, evidence) in &m.refused {
        // the rule behind the error: the latency rule, the deadline and memory, the bandwidth, the power budget
        let (rule, source) = match code.as_str() {
            "E_INFEASIBLE_LATENCY" => ("REQ-SP-2", vec!["equation", "device"]),
            "E_INFEASIBLE_COMPUTE" | "E_INFEASIBLE_MEMORY" => ("REQ-SP-5", vec!["capacity"]),
            "E_INFEASIBLE_BANDWIDTH" => ("REQ-MAP-7", vec!["device"]),
            "E_INFEASIBLE_POWER" => ("REQ-MAP-6", vec!["device"]),
            _ => ("REQ-SP-7", vec!["device"]),
        };
        let mut evidence = evidence.clone();
        evidence.insert(0, ("code".to_string(), code.clone()));
        out.push(Decision {
            interface: None,
            rule: rule.to_string(),
            source: source.into_iter().map(String::from).collect(),
            evidence,
            alternatives: Vec::new(),
            text: format!("A split over another number of devices was not possible: {message}."),
        });
    }
    let spare: Vec<String> = m.unused_devices.iter().filter(|&&d| supply.devices[d].parts).filter(|d| !m.unreachable_devices.contains(d) && !m.ruled_out_devices.contains(d) && !m.other_format_devices.contains(d)).map(|&d| supply.devices[d].id.clone()).collect();
    let without: Vec<String> = supply.devices.iter().filter(|d| !d.parts).map(|d| d.id.clone()).collect();
    if !without.is_empty() {
        out.push(Decision {
            interface: None,
            rule: "REQ-MAP-1".to_string(),
            source: vec!["device".to_string()],
            evidence: vec![("devices_without_parts".to_string(), without.join(","))],
            alternatives: Vec::new(),
            text: format!("Devices {} get no part: the device map says `parts: false` for them.", without.join(", ")),
        });
    }
    if !spare.is_empty() {
        out.push(Decision {
            interface: None,
            rule: "REQ-SP-7".to_string(),
            source: vec!["device".to_string()],
            evidence: vec![("unused_devices".to_string(), spare.join(","))],
            alternatives: Vec::new(),
            // (with `parts = all` every device gets a part as long as there are units for it)
            text: if settings.parts == crate::matching::Parts::All || m.parts.len() == demand.units.len() {
                format!("Devices {} get no part: there are too few units that can be on different devices (units that must share a device count as one) for more than {} parts.", spare.join(", "), m.parts.len())
            } else {
                format!("Devices {} get no part: using them would not shorten the step.", spare.join(", "))
            },
        });
    }
    if !m.unreachable_devices.is_empty() {
        let ids: Vec<String> = m.unreachable_devices.iter().map(|&d| supply.devices[d].id.clone()).collect();
        out.push(Decision {
            interface: None,
            rule: "REQ-SP-7".to_string(),
            source: vec!["device".to_string()],
            evidence: vec![("unreachable_devices".to_string(), ids.join(","))],
            alternatives: Vec::new(),
            text: format!("Devices {} get no part: no network joins them to the devices in use, the group with the largest sum of speeds.", ids.join(", ")),
        });
    }
    for (pi, i) in interfaces.iter().zip(&m.interfaces) {
        let info: &InterfaceInfo = i;
        let mut source = vec!["equation".to_string()];
        let mut evidence = vec![
            ("cut_edges".to_string(), info.cut_edges.to_string()),
            ("strength_min".to_string(), info.strength_min.text()),
            ("strength_max".to_string(), info.strength_max.text()),
            ("strength_mean_all_edges".to_string(), fixed_text(mean_strength)),
            ("cut_strength_times_bytes".to_string(), fixed_text(info.cut_strength_bytes)),
            ("bytes_a_to_b".to_string(), info.a_to_b.bytes.to_string()),
            ("bytes_b_to_a".to_string(), info.b_to_a.bytes.to_string()),
            ("path".to_string(), pi.link.join(" > ")),
        ];
        if let Some((lo, hi)) = info.base_range {
            evidence.push(("base_strength_min".to_string(), lo.text()));
            evidence.push(("base_strength_max".to_string(), hi.text()));
        }
        let mut coefficient_note = String::new();
        if let (Some((lo, hi)), Some(mean)) = (info.factor_range, mean_factor) {
            evidence.push(("coefficient_factor_min".to_string(), lo.text()));
            evidence.push(("coefficient_factor_max".to_string(), hi.text()));
            evidence.push(("coefficient_factor_mean_all_edges".to_string(), fixed_text(mean)));
            // named when the cut edges' factor is at least k times, or at most 1/k of, the mean
            if fx(hi) / k >= mean && fx(hi) != mean {
                source.push("coefficient".to_string());
                coefficient_note = format!(" Its coefficient factor reaches {}, at least {k} times the mean.", hi.text());
            } else if fx(lo).saturating_mul(k) <= mean && fx(lo) != mean {
                source.push("coefficient".to_string());
                coefficient_note = format!(" Its coefficient factor is as low as {}, at most 1/{k} of the mean.", lo.text());
            }
        }
        // the share of couplings the shape removed, for the fields that meet here (known per field, not per
        // interface); `geometry` is named when the shape removed any
        for &f in &info.fields {
            if let Some(&(possible, by_shape, by_coefficient)) = options.shape.get(f) {
                evidence.push((format!("field {f}: couplings possible in an empty box"), possible.to_string()));
                evidence.push((format!("field {f}: couplings removed by the shape"), by_shape.to_string()));
                evidence.push((format!("field {f}: couplings removed by zero coefficients"), by_coefficient.to_string()));
                if by_shape > 0 && !source.contains(&"geometry".to_string()) {
                    source.push("geometry".to_string());
                }
            }
        }
        if m.device_dependent == Some(true) {
            source.push("device".to_string());
        }
        if m.capacity_dependent == Some(true) {
            source.push("capacity".to_string());
        }
        let way = match pi.exchange.direction {
            Flow::Both => "both ways",
            Flow::AToB => "from the lower to the higher part only",
            Flow::BToA => "from the higher to the lower part only",
        };
        // in flux form the owner sends one flux per face and gets values; else both send values
        let sends = |part: usize, values: usize| match pi.exchange.form {
            Form::Flux if pi.owner == Some(part) => format!("{} fluxes", pi.variables),
            _ => format!("{values} values"),
        };
        let text = format!(
            "Parts {} and {} meet here: {} cut edges of strength {} to {} (mean of all edges {}); {} go from part {} to part {} and {} back ({}), over {}.{}",
            pi.a,
            pi.b,
            info.cut_edges,
            info.strength_min.text(),
            info.strength_max.text(),
            fixed_text(mean_strength),
            sends(pi.a, info.a_to_b.units.len()),
            pi.a,
            pi.b,
            sends(pi.b, info.b_to_a.units.len()),
            way,
            pi.networks.join(" > "),
            coefficient_note
        );
        out.push(Decision { interface: Some(pi.id), rule: "REQ-SP-7".to_string(), source, evidence, alternatives: alternatives.clone(), text });
        if pi.kind == Kind::Flux && pi.owner.is_none() {
            out.push(Decision {
                interface: Some(pi.id),
                rule: "REQ-SP-3".to_string(),
                source: vec!["equation".to_string()],
                evidence: vec![("faces".to_string(), pi.variables.to_string()), ("owner".to_string(), "none".to_string()), ("conservation".to_string(), "not_guaranteed".to_string())],
                alternatives: Vec::new(),
                text: format!("Flux edges are cut here ({} faces). In realtime mode values go both ways, and each side works out the flux from the newest values it has: a value that is late or lost then cannot make the result grow. The two sides can use values of different ages, so conservation is not guaranteed.", pi.variables),
            });
        } else if pi.kind == Kind::Flux {
            out.push(Decision {
                interface: Some(pi.id),
                rule: "REQ-SP-3".to_string(),
                source: vec!["equation".to_string()],
                evidence: vec![("faces".to_string(), pi.variables.to_string()), ("owner".to_string(), pi.a.to_string())],
                alternatives: Vec::new(),
                text: match (pi.exchange.form, pi.owner) {
                    (Form::Flux, Some(owner)) if realtime => format!("Flux edges are cut here: each of the {} faces has one flux, computed by part {owner}. In realtime mode the other side can use it in a later step, or miss it, so conservation is not claimed.", pi.variables),
                    (Form::Flux, Some(owner)) => format!("Flux edges are cut here: each of the {} faces has one flux, computed by part {owner}; one side subtracts it and the other adds the same value.", pi.variables),
                    _ => format!("Flux edges are cut here ({} faces) and values are sent, not fluxes: each side works out what crosses a face for itself, so no conservation by a shared flux is claimed.", pi.variables),
                },
            });
        }
        // realtime mode: the fastest cut edge against the latency of the way (REQ-SP-2 asks for `latency_factor` times)
        let needed = pi.latency_s.checked_mul(Ratio::from_int(settings.latency_factor.max(1)));
        let ample = needed.and_then(|x| x.checked_mul(Ratio::from_int(LATENCY_MARGIN)));
        if let (true, Some(t), Some(needed), Some(ample)) = (settings.mode == crate::matching::Mode::Realtime, info.timescale_min, needed, ample) {
            if t < ample {
                out.push(Decision {
                    interface: Some(pi.id),
                    rule: "W_LATENCY_MARGIN".to_string(),
                    source: vec!["equation".to_string(), "device".to_string()],
                    evidence: vec![("timescale_min_s".to_string(), t.text()), ("latency_s".to_string(), pi.latency_s.text()), ("required_s".to_string(), needed.text())],
                    alternatives: Vec::new(),
                    text: format!("The fastest edge cut here has a time scale of {} s; the latency of the way asks for at least {} s, and less than {LATENCY_MARGIN} times that is a small margin.", t.to_f64(), needed.to_f64()),
                });
            }
        }
        if fx(info.strength_max) / k >= mean_strength && fx(info.strength_max) != mean_strength && mean_strength > 0 {
            out.push(Decision {
                interface: Some(pi.id),
                rule: "W_STRONG_CUT".to_string(),
                source: vec!["equation".to_string()],
                evidence: vec![("strength_max".to_string(), info.strength_max.text()), ("strength_mean_all_edges".to_string(), fixed_text(mean_strength))],
                alternatives: Vec::new(),
                text: format!("An edge of strength {} is cut, at least {k} times the mean {}. In the synchronous mode (`exact`) this does not change the result.", info.strength_max.text(), fixed_text(mean_strength)),
            });
        }
    }
    if stability.method == WEIGHTED_MEAN {
        out.push(Decision {
            interface: None,
            rule: "REQ-ST-3".to_string(),
            source: vec!["equation".to_string()],
            evidence: vec![("method".to_string(), stability.method.clone())],
            alternatives: Vec::new(),
            text: "The realtime run cannot grow without bound: the parts exchange values, and every new value is a weighted mean of values that were there before, however late they arrive and whichever are lost, so the values stay within the initial ones (and 0 at a fixed edge), apart from rounding. How far the run is from that of the synchronous mode (`exact`) is not bounded by that.".to_string(),
        });
    } else if settings.mode == crate::matching::Mode::Realtime && options.stability.status == "verified" && (!interfaces.is_empty() || global.is_some()) {
        out.push(Decision {
            interface: None,
            rule: "W_STABILITY_UNVERIFIED".to_string(),
            source: vec!["equation".to_string()],
            evidence: vec![("method".to_string(), options.stability.method.clone())],
            alternatives: Vec::new(),
            text: if !interfaces.is_empty() && interfaces.iter().all(|i| matches!(i.exchange.per_step, PerStep::UntilConverged { .. })) {
                format!("The stability of the realtime run is not verified: {LATE_VALUES}. The field is solved by iteration: sweeps with older values converge to the same solution in more rounds, and the run says at its end whether the residual is within the tolerance.")
            } else {
                format!("The stability of the realtime run is not verified: {LATE_VALUES}. The run can move away from that of the synchronous mode (`exact`) without bound.")
            },
        });
    }
    // a condition that is necessary and not enough (lattice Boltzmann), or a split the user let through
    if options.stability.status == "unverified" && options.stability.method != Stability::default().method {
        let necessary = options.stability.evidence.iter().any(|(_, v)| v == NECESSARY_ONLY);
        out.push(Decision {
            interface: None,
            rule: "W_STABILITY_UNVERIFIED".to_string(),
            source: vec!["equation".to_string()],
            evidence: vec![("method".to_string(), options.stability.method.clone())],
            alternatives: Vec::new(),
            text: if necessary {
                "The stability of the run is not verified: the condition that was checked is met, and it is necessary, not sufficient. The values can still grow without bound.".to_string()
            } else {
                "The stability of the run is not verified: no condition is known that would show it. The values can grow without bound.".to_string()
            },
        });
    }
    for &(a, b) in &m.order {
        let id = |f: usize| options.field_ids.as_ref().map_or(f as u64, |ids| ids[f]);
        out.push(Decision {
            interface: None,
            rule: "REQ-SP-9".to_string(),
            source: vec!["equation".to_string()],
            evidence: vec![("first".to_string(), id(a).to_string()), ("then".to_string(), id(b).to_string())],
            alternatives: Vec::new(),
            text: format!("Field {} feeds field {} and nothing comes back: {} is computed first.", id(a), id(b), id(a)),
        });
    }
    let one_way = interfaces.iter().filter(|i| i.exchange.direction != Flow::Both).count();
    if one_way > 0 {
        let pairs = part_order(interfaces, m.parts.len());
        out.push(Decision {
            interface: None,
            rule: "REQ-FLOW-2".to_string(),
            source: vec!["equation".to_string()],
            evidence: vec![
                ("one_way_interfaces".to_string(), one_way.to_string()),
                ("pairs".to_string(), pairs.iter().map(|(a, b)| format!("{a}>{b}")).collect::<Vec<_>>().join(",")),
            ],
            alternatives: Vec::new(),
            text: if pairs.is_empty() {
                "Values go one way over some interfaces, but those directions form a cycle of parts, so no order of parts is recorded; each interface's direction holds.".to_string()
            } else {
                format!("Values go one way over {one_way} interfaces: the sending part of each is upstream of the receiving one, and these pairs have no cycle.")
            },
        });
    }
    if let Some(g) = global {
        out.push(Decision {
            interface: None,
            rule: "REQ-SP-4".to_string(),
            source: vec!["equation".to_string(), "device".to_string()],
            evidence: vec![
                ("fields".to_string(), g.fields.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(",")),
                ("device".to_string(), g.device.clone()),
                ("summary_dimension".to_string(), g.summary_dimension.to_string()),
            ],
            alternatives: Vec::new(),
            text: format!(
                "A field that reaches everywhere in one step is split over {} parts, so a global component runs on {}: every part sends {} numbers each iteration and gets the coarse correction back.",
                g.summary_dimension,
                g.device,
                g.summary_per_part
            ),
        });
    }
    out
}

/// The reference of a split with a replaced solver: the same solvers at the same units, run on one device.
pub const SAME_SOLVERS: &str = "same_solvers_single_device";

impl PartitionPlan {
    /// Whether the parts compute the original's own steps with one device's result: an exact split of a model or
    /// solver that was not made anew, in no part (REQ-SN-1).
    pub fn keeps_the_original(&self) -> bool {
        let g = &self.guarantees;
        self.mode == "exact" && g.task_metric.is_none() && g.conversion.is_none() && g.equivalence_reference.as_deref() != Some(SAME_SOLVERS)
    }

    /// The plan as a JSON value with the keys in the order of the instructions.
    pub fn json(&self) -> J {
        let pairs = |v: &[(String, String)]| J::Arr(v.iter().map(|(a, b)| J::Obj(vec![("name", J::s(a.clone())), ("value", J::s(b.clone()))])).collect());
        let input = J::Obj(vec![
            ("graph_sha256", J::s(self.input.graph_sha256.clone())),
            ("template_sha256", J::opt(&self.input.template_sha256)),
            ("instance_sha256", J::opt(&self.input.instance_sha256)),
            ("device_yaml_sha256", J::opt(&self.input.device_yaml_sha256)),
            ("devices_sha256", J::s(self.input.devices_sha256.clone())),
            ("config_sha256", J::s(self.input.config_sha256.clone())),
            ("generated_device_yaml", J::opt(&self.input.generated_device_yaml)),
        ]);
        let parts = self
            .parts
            .iter()
            .map(|p| {
                let mut keys = vec![
                    ("id", J::Num(p.id as u128)),
                    ("device", J::s(p.device.clone())),
                    ("units", ranges_json(&p.units)),
                    ("memory_bytes", J::Num(p.memory_bytes as u128)),
                    ("compute", J::Num(p.compute as u128)),
                    ("solver", J::s(p.solver.clone())),
                    ("target", J::Obj(vec![("class", J::s(p.target.0.clone())), ("numeric", J::s(p.target.1.clone()))])),
                    ("artifact", J::opt(&p.artifact)),
                    ("artifact_sha256", J::opt(&p.artifact_sha256)),
                ];
                if let Some(x) = &p.module {
                    let figures = [("state", x.state), ("buffers", x.buffers), ("stack", x.stack), ("static_data", x.static_data), ("code", x.code)];
                    keys.push(("memory", J::Obj(figures.map(|(k, v)| (k, J::Num(v as u128))).to_vec())));
                }
                if let Some(f) = &p.board_file {
                    let figures = [("declared", f.declared), ("code", f.code), ("links", f.links), ("total", f.total())];
                    keys.push(("board_file", J::Obj(vec![("path", J::s(f.path.clone())), ("sha256", J::s(f.sha256.clone())), ("memory", J::Obj(figures.map(|(k, v)| (k, J::Num(v as u128))).to_vec()))])));
                }
                if p.substeps > 1 {
                    keys.push(("substeps", J::Num(p.substeps as u128)));
                }
                if p.saved_states_bytes > 0 {
                    keys.push(("saved_states_bytes", J::Num(p.saved_states_bytes as u128)));
                }
                if !p.checkpoint_on.is_empty() {
                    keys.push(("checkpoint_on", J::Arr(p.checkpoint_on.iter().map(|d| J::s(d.clone())).collect())));
                }
                if let Some(s) = &p.strip {
                    let n = |v: u64| J::Num(v as u128);
                    keys.push(("strip", J::Obj(vec![("rounds", n(s.rounds)), ("vertices", n(s.vertices)), ("work", n(s.work)), ("work_before", n(s.work_before))])));
                }
                J::Obj(keys)
            })
            .collect();
        let interfaces = self
            .interfaces
            .iter()
            .map(|i| {
                J::Obj(vec![
                    ("id", J::Num(i.id as u128)),
                    ("a", J::Num(i.a as u128)),
                    ("b", J::Num(i.b as u128)),
                    ("kind", J::s(i.kind.name())),
                    ("owner", i.owner.map_or(J::Null, |o| J::Num(o as u128))),
                    ("variables", J::Num(i.variables as u128)),
                    ("bytes", J::Num(i.bytes as u128)),
                    ("rate_hz", J::s(i.rate_hz.text())),
                    ("link", J::Arr(i.link.iter().map(|d| J::s(d.clone())).collect())),
                    ("networks", J::Arr(i.networks.iter().map(|n| J::s(n.clone())).collect())),
                    (
                        "exchange",
                        J::Obj(vec![
                            ("halo_width", J::Num(i.exchange.halo_width as u128)),
                            ("period_steps", J::Num(i.exchange.period_steps as u128)),
                            ("per_step", per_step_json(i.exchange.per_step)),
                            ("direction", J::s(i.exchange.direction.name())),
                            ("bytes_a_to_b", J::Num(i.exchange.bytes_a_to_b as u128)),
                            ("bytes_b_to_a", J::Num(i.exchange.bytes_b_to_a as u128)),
                            ("form", J::s(i.exchange.form.name())),
                            (
                                "if_reversed",
                                i.if_reversed.as_ref().map_or(J::Null, |r| {
                                    J::Obj(vec![
                                        ("direction", J::s("both")),
                                        ("bytes_a_to_b", J::Num(r.bytes_a_to_b as u128)),
                                        ("bytes_b_to_a", J::Num(r.bytes_b_to_a as u128)),
                                        ("units_a_to_b", ranges_json(&r.units_a_to_b)),
                                        ("units_b_to_a", ranges_json(&r.units_b_to_a)),
                                    ])
                                }),
                            ),
                            (
                                "field_periods",
                                J::Arr(
                                    i.field_periods
                                        .iter()
                                        .map(|&(a, b, p)| J::Obj(vec![("from_field", J::Num(a as u128)), ("to_field", J::Num(b as u128)), ("period_steps", J::Num(p as u128))]))
                                        .collect(),
                                ),
                            ),
                        ]),
                    ),
                    ("power_w", J::s(i.power_w.text())),
                    ("latency_s", J::s(i.latency_s.text())),
                    ("transfer_s", J::s(i.transfer_s.text())),
                    // after the keys of the instructions' section 8, so that their order stays as written
                    ("forward_bytes", i.training.map_or(J::Null, |t| J::Num(t.0 as u128))),
                    ("backward_bytes", i.training.map_or(J::Null, |t| J::Num(t.1 as u128))),
                ])
            })
            .collect();
        let networks = self
            .networks
            .iter()
            .map(|n| J::Obj(vec![("id", J::s(n.id.clone())), ("load_bps", J::Num(n.load_bps as u128)), ("capacity_bps", J::Num(n.capacity_bps as u128))]))
            .collect();
        // fields first, then parts; `kind` keeps the two apart
        let order = self
            .order
            .iter()
            .map(|&(a, b)| J::Obj(vec![("kind", J::s("fields")), ("first", J::Num(a as u128)), ("then", J::Num(b as u128))]))
            .chain(self.part_order.iter().map(|&(a, b)| J::Obj(vec![("kind", J::s("parts")), ("first", J::Num(a as u128)), ("then", J::Num(b as u128))])))
            .collect();
        let global = match &self.global {
            None => J::Null,
            Some(g) => J::Obj({
                let mut members = vec![
                ("kind", J::s(g.kind.clone())),
                ("device", J::s(g.device.clone())),
                ("fields", J::Arr(g.fields.iter().map(|&f| J::Num(f as u128)).collect())),
                ("summary_per_part", J::Num(g.summary_per_part as u128)),
                ("summary_dimension", J::Num(g.summary_dimension as u128)),
                ("correction_per_part", J::Num(g.correction_per_part as u128)),
                ("period_steps", J::Num(g.period_steps as u128)),
                ("per_step", J::s(g.per_step.clone())),
                ("bytes_per_part", J::Num(g.bytes_per_part as u128)),
                ("links", J::Arr(g.links.iter().map(|l| J::Arr(l.iter().map(|d| J::s(d.clone())).collect())).collect())),
                ];
                if !g.units.is_empty() {
                    members.push(("units", ranges_json(&g.units)));
                }
                for (key, value) in [("artifact", &g.artifact), ("artifact_sha256", &g.artifact_sha256), ("form", &g.form)] {
                    if let Some(v) = value {
                        members.push((key, J::s(v.clone())));
                    }
                }
                if let Some(r) = &g.representative {
                    members.push(("summary", J::Obj(vec![("mode", J::s("representative"))])));
                    members.push(("representative", J::Obj(vec![("vertices", J::Num(r.vertices as u128)), ("edges", J::Num(r.edges as u128))])));
                }
                if !g.pieces.is_empty() {
                    members.push(("pieces", J::Arr(g.pieces.iter().map(|p| J::Obj(vec![("device", J::s(p.device.clone())), ("memory_bytes", J::Num(p.memory_bytes as u128))])).collect())));
                }
                if let Some(r) = &g.replica {
                    let links = r.links.iter().map(|l| J::Arr(l.iter().map(|d| J::s(d.clone())).collect())).collect();
                    members.push(("replica", J::Obj(vec![("device", J::s(r.device.clone())), ("links", J::Arr(links))])));
                }
                members
            }),
        };
        let st = &self.guarantees.stability;
        let mut guarantees = vec![
            (
                "equivalence",
                match (&self.guarantees.equivalence_reference, self.guarantees.equivalence_tolerance) {
                    _ if self.guarantees.task_metric.is_some() => {
                        let m = self.guarantees.task_metric.as_ref().expect("checked");
                        let mut members = vec![
                            ("kind", J::s(self.guarantees.equivalence.clone())),
                            ("metric", J::s(m.metric.clone())),
                            ("value", J::s(m.value.clone())),
                            ("threshold", m.threshold.map_or(J::Null, |t| J::s(t.text()))),
                            ("data_sha256", J::s(m.data_sha256.clone())),
                            ("seed", J::Num(u128::from(m.seed))),
                            ("steps", J::Num(u128::from(m.steps))),
                        ];
                        members.extend(m.batch.map(|b| ("batch", J::Num(u128::from(b)))));
                        members.extend(m.measured_at_revision.map(|r| ("measured_at_revision", J::Num(u128::from(r)))));
                        if !m.groups.is_empty() {
                            members.push(("groups", J::Arr(m.groups.iter().map(|(output, value)| J::Obj(vec![("output", J::s(output.clone())), ("value", J::s(value.clone()))])).collect())));
                        }
                        J::Obj(members)
                    }
                    (Some(r), Some(t)) => J::Obj(vec![
                        ("kind", J::s(self.guarantees.equivalence.clone())),
                        ("reference", J::s(r.clone())),
                        ("tolerance_to_plain_single_device", J::s(t.text())),
                    ]),
                    (Some(r), None) if r == TWO_LEVEL => J::Obj(vec![
                        ("kind", J::s(self.guarantees.equivalence.clone())),
                        ("reference", J::s(r.clone())),
                        ("tolerance_to_plain_single_device", J::Null),
                    ]),
                    (Some(r), None) => J::Obj(vec![("kind", J::s(self.guarantees.equivalence.clone())), ("reference", J::s(r.clone()))]),
                    (None, Some(t)) => {
                        let mut members = vec![("kind", J::s(self.guarantees.equivalence.clone())), ("tolerance", J::s(t.text()))];
                        members.extend(self.guarantees.conversion.as_ref().map(|c| ("conversion", J::s(c.clone()))));
                        members.extend(self.guarantees.sums.as_ref().map(|f| ("sums", J::s(f.clone()))));
                        members.extend(self.guarantees.backend.as_ref().map(|b| ("backend", J::s(b.clone()))));
                        J::Obj(members)
                    }
                    _ => J::Obj(vec![("kind", J::s(self.guarantees.equivalence.clone()))]),
                },
            ),
            (
                "conservation",
                J::Arr(self.guarantees.conservation.iter().map(|c| J::Obj(vec![("quantity", J::s(c.quantity.clone())), ("method", J::s(c.method.clone()))])).collect()),
            ),
            ("stability", J::Obj(vec![("status", J::s(st.status.clone())), ("method", J::s(st.method.clone())), ("evidence", pairs(&st.evidence))])),
        ];
        if let Some(r) = &self.guarantees.recovery {
            guarantees.push(("recovery", J::s(r.clone())));
        }
        if let Some(t) = &self.guarantees.training {
            guarantees.push(("training", J::s(t.clone())));
            if let Some(tolerance) = crate::train::TrainGuarantee::from_name(t).and_then(|t| t.step_tolerance()) {
                guarantees.push(("training_step_tolerance", J::s(tolerance)));
            }
        }
        if let Some(f) = &self.guarantees.fixed_point {
            guarantees.push((
                "fixed_point",
                J::Obj(vec![
                    ("format", J::s(f.format.clone())),
                    ("steps", J::Num(f.steps as u128)),
                    ("operations", J::Num(f.operations as u128)),
                    ("bound", f.bound.map_or(J::Null, |b| J::s(b.text()))),
                    ("bound_guide", J::s(f.bound_guide.text())),
                    ("magnitude", J::s(f.magnitude.text())),
                ]),
            ));
        }
        let guarantees = J::Obj(guarantees);
        let mut fallbacks: Vec<J> = self.fallbacks.iter().map(|(d, p)| J::Obj(vec![("failed_device", J::s(d.clone())), ("plan", J::s(p.clone()))])).collect();
        // a device without a fallback plan: no plan, and why
        fallbacks.extend(self.single_points.iter().map(|(d, r)| J::Obj(vec![("failed_device", J::s(d.clone())), ("plan", J::Null), ("reason", J::s(r.clone()))])));
        let decisions = self
            .decisions
            .iter()
            .map(|d| {
                J::Obj(vec![
                    ("interface", d.interface.map_or(J::Null, |i| J::Num(i as u128))),
                    ("rule", J::s(d.rule.clone())),
                    ("source", J::Arr(d.source.iter().map(|s| J::s(s.clone())).collect())),
                    ("evidence", pairs(&d.evidence)),
                    ("alternatives", J::Arr(d.alternatives.iter().map(|(c, r)| J::Obj(vec![("candidate", J::s(c.clone())), ("reason", J::s(r.clone()))])).collect())),
                    ("text", J::s(d.text.clone())),
                ])
            })
            .collect();
        let mut keys = vec![
            ("version", J::Num(self.version as u128)),
            ("input", input),
            ("mode", J::s(self.mode.clone())),
            ("kind", J::s(self.kind.clone())),
            (
                "structure_native",
                J::Obj(vec![
                    ("device_mapping", J::Bool(self.structure_native.device_mapping)),
                    ("matching", J::Bool(self.structure_native.matching)),
                    ("neighbor_only", J::Bool(self.structure_native.neighbor_only)),
                    ("global_model", J::Bool(self.structure_native.global_model)),
                ]),
            ),
            ("task", J::s(self.task.clone())),
            ("analysis", J::Obj(vec![("method", J::s(self.analysis.method.clone())), ("notes", J::Arr(self.analysis.notes.iter().map(|n| J::s(n.clone())).collect()))])),
            ("parts", J::Arr(parts)),
            ("interfaces", J::Arr(interfaces)),
            ("networks", J::Arr(networks)),
            ("traffic", {
                let mut members = vec![
                    ("networks", J::Arr(self.traffic.networks.iter().map(|(id, r)| traffic_row(Some(id), r)).collect())),
                    ("total", traffic_row(None, &self.traffic.total)),
                ];
                members.extend(self.traffic.per_inference.map(|t| {
                    let bytes = |v: u64| J::Num(u128::from(v));
                    ("per_inference", J::Obj(vec![("interface_bytes", bytes(t.interface)), ("summary_bytes", bytes(t.summary)), ("correction_bytes", bytes(t.correction))]))
                }));
                J::Obj(members)
            }),
            ("order", J::Arr(order)),
            ("rounds", J::Num(self.rounds as u128)),
            ("global", global),
            ("guarantees", guarantees),
            ("fallbacks", J::Arr(fallbacks)),
            ("decisions", J::Arr(decisions)),
            ("seed", self.seed.map_or(J::Null, |s| J::Num(s as u128))),
        ];
        if let Some(r) = &self.round_exchange {
            let at = keys.iter().position(|k| k.0 == "global").expect("just written");
            keys.insert(at, ("round_exchange", J::Obj(vec![("neighbors_every", J::Num(r.neighbors_every as u128)), ("global_every", J::Num(r.global_every as u128)), ("numbers", J::s(r.numbers.clone()))])));
        }
        if self.substeps > 1 {
            let at = keys.iter().position(|k| k.0 == "global").expect("just written");
            keys.insert(at, ("substeps", J::Num(self.substeps as u128)));
        }
        if let Some(s) = &self.solver {
            let at = keys.iter().position(|k| k.0 == "global").expect("just written");
            let counted = s.counted_rounds.map(|n| ("counted_rounds", J::Num(n as u128)));
            keys.insert(at, ("solver", J::Obj([("tolerance", J::s(s.tolerance.text())), ("max_rounds", J::Num(s.max_rounds as u128))].into_iter().chain(counted).collect())));
        }
        if !self.suspended.is_empty() {
            let at = keys.iter().position(|k| k.0 == "decisions").expect("just written");
            let list = self.suspended.iter().map(|(u, r, t)| J::Obj(vec![("unit", J::Num(*u as u128)), ("reason", J::s(r.clone())), ("text", J::s(t.clone()))])).collect();
            keys.insert(at, ("suspended", J::Arr(list)));
        }
        if let Some(c) = &self.checkpoint {
            let at = keys.iter().position(|k| k.0 == "decisions").expect("just written");
            let held = c.held.iter().map(|(d, b)| J::Obj(vec![("device", J::s(d.clone())), ("bytes", J::Num(*b as u128))])).collect();
            keys.insert(at, ("checkpoint", J::Obj(vec![("interval_steps", J::Num(c.interval_steps as u128)), ("bytes_per_checkpoint", J::Num(c.bytes_per_checkpoint as u128)), ("held", J::Arr(held))])));
        }
        if !self.fallback_blocks.is_empty() {
            let at = keys.iter().position(|k| k.0 == "decisions").expect("just written");
            let strings = |v: &[String]| J::Arr(v.iter().map(|s| J::s(s.clone())).collect());
            let list = self
                .fallback_blocks
                .iter()
                .map(|b| {
                    J::Obj(vec![
                        ("unit", J::Num(b.unit as u128)),
                        ("nodes", J::Arr(b.nodes.iter().map(|&n| J::Num(n as u128)).collect())),
                        ("node_names", strings(&b.node_names)),
                        ("operators", strings(&b.operators)),
                        ("device", J::s(b.device.clone())),
                    ])
                })
                .collect();
            keys.insert(at, ("fallback_blocks", J::Arr(list)));
        }
        J::Obj(keys)
    }

    /// Whether this is a plan for going on while the global component's device is lost ([`crate::heal`]): it has
    /// no global component and a `W_DEGRADED` decision says that it was lost.
    pub fn global_lost(&self) -> bool {
        self.global.is_none() && self.decisions.iter().any(|d| d.rule == "W_DEGRADED" && d.evidence.iter().any(|(k, v)| k == "global_component" && v == "lost"))
    }

    /// Whether `other` splits the model the same way: the same parts and the same interfaces, apart from what
    /// only describes the networks on the way (an interface's latency and transfer time). A plan made again
    /// after a network's strength changed is the same split when only those differ, and need not be switched to.
    pub fn same_split(&self, other: &PartitionPlan) -> bool {
        self.parts == other.parts
            && self.interfaces.len() == other.interfaces.len()
            && self.interfaces.iter().zip(&other.interfaces).all(|(a, b)| {
                let mut b = b.clone();
                b.latency_s = a.latency_s;
                b.transfer_s = a.transfer_s;
                *a == b
            })
    }

    /// The canonical bytes of `plan.json`: one line, a line end at the end.
    pub fn to_json(&self) -> String {
        let mut out = self.json().text();
        out.push('\n');
        out
    }

    /// The part of every unit, for `units` units in all.
    pub fn part_of_units(&self, units: usize) -> Result<Vec<usize>, SplitError> {
        let mut part = vec![usize::MAX; units];
        for p in &self.parts {
            for &(a, b) in &p.units {
                for u in a..=b {
                    let u = u as usize;
                    if u >= units || part[u] != usize::MAX {
                        return Err(SplitError::plan_invalid("REQ-PLAN-1", format!("parts[{}].units", p.id), format!("unit {u} is outside the graph or in two parts")));
                    }
                    part[u] = p.id;
                }
            }
        }
        // a suspended unit is in no part: it gets the number after the last part's (crate::suspend)
        for (u, _, _) in &self.suspended {
            let u = *u as usize;
            if u >= units || part[u] != usize::MAX {
                return Err(SplitError::plan_invalid("REQ-PLAN-1", "suspended", format!("the suspended unit {u} is outside the graph or in a part")));
            }
            part[u] = self.parts.len();
        }
        // so do the units of a global component that the graph names itself
        for &(a, b) in self.global.iter().flat_map(|g| g.units.iter()) {
            for u in a..=b {
                let u = u as usize;
                if u >= units || part[u] != usize::MAX {
                    return Err(SplitError::plan_invalid("REQ-PLAN-1", "global.units", format!("the global unit {u} is outside the graph or in a part")));
                }
                part[u] = self.parts.len();
            }
        }
        if let Some(u) = part.iter().position(|&p| p == usize::MAX) {
            return Err(SplitError::plan_invalid("REQ-PLAN-1", "parts", format!("unit {u} is in no part")));
        }
        Ok(part)
    }

    /// The part of every unit, `usize::MAX` for a unit that is in none.
    pub(crate) fn part_of_units_partial(&self, units: usize) -> Vec<usize> {
        let mut part = vec![usize::MAX; units];
        for p in &self.parts {
            for &(a, b) in &p.units {
                for u in a..=b {
                    if (u as usize) < units {
                        part[u as usize] = p.id;
                    }
                }
            }
        }
        part
    }

    /// Whether some units are in no part: suspended ones, or those of a global component the graph names.
    pub fn has_units_outside_parts(&self) -> bool {
        !self.suspended.is_empty() || self.global.as_ref().is_some_and(|g| !g.units.is_empty())
    }
}

impl PartitionPlan {
    /// The exchange table the runtime follows, read from this plan's interfaces: for every interface and every
    /// direction its `direction` allows, the units of the sending part that the other part reads and that lie
    /// within `halo_width` of the border, sent every `period_steps` steps.
    ///
    /// The plan is checked against the graph on the way (REQ-EXC-2, `E_PLAN_INVALID`): every edge between two
    /// parts must be served by an interface whose direction allows it, whose halo is wide enough for it, and whose
    /// period delivers the value before it is read.
    pub fn exchange_table(&self, demand: &Demand) -> Result<crate::exec::ExchangeTable, SplitError> {
        use crate::exec::{ExchangeTable, Flow as TableFlow};
        if self.has_units_outside_parts() {
            // the table of the units that are computed, with the suspended ones (and those of a global component
            // the graph names) on one more part that exchanges nothing
            return crate::suspend::exchange_table(self, demand);
        }
        let n = demand.units.len();
        let part = self.part_of_units(n)?;
        let interval = demand.intervals()?;
        let invalid = |rule: &str, place: String, reason: String| SplitError::plan_invalid(rule, place, reason);
        // interface of every pair of parts
        let mut of_pair: alloc::collections::BTreeMap<(usize, usize), usize> = Default::default();
        for (k, i) in self.interfaces.iter().enumerate() {
            if i.a >= i.b || i.b >= self.parts.len() || of_pair.insert((i.a, i.b), k).is_some() {
                return Err(invalid("REQ-PLAN-1", format!("interfaces[{k}]"), "an interface joins two different parts, lower first, once".to_string()));
            }
            if i.exchange.period_steps == 0 {
                return Err(invalid("REQ-EXC-1", format!("interfaces[{k}].exchange.period_steps"), "the period is at least one step".to_string()));
            }
        }
        // the interface's period is the shortest that suits all its pairs of fields
        for (k, i) in self.interfaces.iter().enumerate() {
            let shortest = i.field_periods.iter().fold(0u64, |g, &(_, _, p)| gcd(g, p));
            if shortest != 0 && shortest != i.exchange.period_steps {
                return Err(invalid(
                    "REQ-EXC-1",
                    format!("interfaces[{k}].exchange.period_steps"),
                    format!("the period {} is not the one its pairs of fields give ({shortest})", i.exchange.period_steps),
                ));
            }
        }
        // units of one group share a part (REQ-SP-1)
        let mut part_of_group: alloc::collections::BTreeMap<u64, (usize, usize)> = Default::default();
        for (u, x) in demand.units.iter().enumerate() {
            if let Some(g) = x.group {
                match part_of_group.get(&g) {
                    Some(&(first, p)) if p != part[u] => {
                        return Err(invalid("REQ-SP-1", format!("parts[{}].units", part[u]), format!("units {first} and {u} of group {g} are in parts {p} and {}", part[u])));
                    }
                    Some(_) => {}
                    None => {
                        part_of_group.insert(g, (u, part[u]));
                    }
                }
            }
        }
        // The period that suits all edges of a pair of fields, per interface. Where the plan states it, every edge is
        // exchanged at its own period, the slower of its two units' rates; where the plan states a shorter one, the
        // plan's is followed.
        let mut natural: alloc::collections::BTreeMap<(usize, usize, usize), u64> = Default::default();
        for e in &demand.edges {
            let (ps, pd) = (part[e.src], part[e.dst]);
            if let (true, Some(&k)) = (ps != pd, of_pair.get(&(ps.min(pd), ps.max(pd)))) {
                let g = natural.entry((k, demand.units[e.src].field, demand.units[e.dst].field)).or_insert(0);
                *g = gcd(*g, interval[e.src].max(interval[e.dst]));
            }
        }
        // per (interface, direction, sending unit): the period that serves all its readers there, whether one of them
        // reads it in the first step of its period, and the smallest span of its cut edges
        let mut sent: alloc::collections::BTreeMap<(usize, usize, usize), (u64, bool, u32)> = Default::default();
        // per (interface, direction, field of the sending units, period, phase): unit -> smallest span of its cut
        // edges. Values that share the sending field, the period and the phase travel in one exchange.
        let mut groups: alloc::collections::BTreeMap<(usize, usize, usize, u64, u64), alloc::collections::BTreeMap<usize, u32>> = Default::default();
        for e in &demand.edges {
            let (ps, pd) = (part[e.src], part[e.dst]);
            if ps == pd {
                continue;
            }
            let place = format!("edge ({}, {})", e.src, e.dst);
            if e.kind == Kind::Constraint || e.raw {
                return Err(invalid("REQ-SP-1", place, "a constraint or raw-data edge is cut".to_string()));
            }
            let Some(&k) = of_pair.get(&(ps.min(pd), ps.max(pd))) else {
                return Err(invalid("REQ-EXC-2", place, format!("parts {ps} and {pd} have an edge between them and no interface")));
            };
            let i = &self.interfaces[k];
            let dir = usize::from(ps > pd);
            let allowed = if dir == 0 { i.exchange.direction.a_to_b() } else { i.exchange.direction.b_to_a() };
            if !allowed {
                return Err(invalid(
                    "REQ-EXC-1",
                    format!("interfaces[{k}].exchange.direction"),
                    format!("the setting is one way ({}) but edge ({}, {}) goes the other way", i.exchange.direction.name(), e.src, e.dst),
                ));
            }
            if e.span.max(1) > i.exchange.halo_width {
                return Err(invalid(
                    "REQ-EXC-1",
                    format!("interfaces[{k}].exchange.halo_width"),
                    format!("a halo of {} is narrower than the reach of the edge from unit {} to unit {}, which spans {}", i.exchange.halo_width, e.src, e.dst, e.span.max(1)),
                ));
            }
            let (fs, fd) = (demand.units[e.src].field, demand.units[e.dst].field);
            let (ids, idd) = (demand.fields[fs].id, demand.fields[fd].id);
            let period = i.field_periods.iter().find(|&&(a, b, _)| (a, b) == (ids, idd)).map_or(i.exchange.period_steps, |&(_, _, p)| p);
            let (is, id) = (interval[e.src], interval[e.dst]);
            if period == 0 || is.max(id) % period != 0 {
                return Err(invalid(
                    "REQ-EXC-1",
                    format!("interfaces[{k}].exchange.period_steps"),
                    format!("a period of {period} steps does not deliver edge ({}, {}) in time (its units update every {is} and {id} steps)", e.src, e.dst),
                ));
            }
            let period = if natural.get(&(k, fs, fd)) == Some(&period) { is.max(id) } else { period };
            let s = sent.entry((k, dir, e.src)).or_insert((0, false, u32::MAX));
            *s = (gcd(s.0, period), s.1 || is >= id, s.2.min(e.span.max(1)));
        }
        for ((k, dir, u), (period, first, span)) in sent {
            // a faster unit feeding slower ones is read in the last step of the period; a reader as fast as the unit
            // gets every new value in the step after it was made, which serves the slower ones too
            let phase = if first { 0 } else { period - 1 };
            groups.entry((k, dir, demand.units[u].field, period, phase)).or_default().insert(u, span);
        }
        let mut flows: Vec<TableFlow> = Vec::new();
        for ((k, dir, _, period, phase), units) in groups {
            let i = &self.interfaces[k];
            let (from, to) = if dir == 0 { (i.a, i.b) } else { (i.b, i.a) };
            flows.push(TableFlow { interface: i.id, from, to, units: units.keys().copied().collect(), period_steps: period, phase_steps: phase });
        }
        flows.sort_by_key(|f| (f.from, f.to));
        Ok(ExchangeTable { part, parts: self.parts.len(), flows, interval })
    }

    /// Checks the plan against the graph (the part of `dyne verify` that concerns the exchange settings):
    /// `E_PLAN_INVALID` with the rule broken and the place.
    pub fn verify(&self, demand: &Demand) -> Result<(), SplitError> {
        if self.version != PLAN_VERSION {
            return Err(SplitError::plan_version(self.version));
        }
        let invalid = |place: &str, reason: &str| SplitError::plan_invalid("REQ-SN-1", place, reason);
        // while the global component's device is lost the plan has none, and stays what it is by its structure
        if self.structure_native.global_model != (self.global.is_some() || self.global_lost()) {
            return Err(invalid("structure_native.global_model", "it must say whether the plan has a global component"));
        }
        // a rebuilt model (one compared by a measure) is never an exact partition
        if self.kind != self.structure_native.kind(self.keeps_the_original()) {
            return Err(invalid("kind", "it does not follow from the four conditions in structure_native and the mode"));
        }
        if self.task != "infer" && self.task != "train" {
            return Err(SplitError::plan_invalid("REQ-TASK-1", "task", "infer or train is expected"));
        }
        self.exchange_table(demand).map(|_| ())
    }

    /// What the plan says a run of `steps` steps exchanges: `(interface, from part, to part, bytes of one
    /// exchange, exchanges)`, in the order of [`Self::exchange_table`]'s flows. The runtime's measurement must equal
    /// this (REQ-EXC-2). Where one direction of an interface is one exchange, its bytes are the plan's bytes of
    /// that direction; where pairs of fields with different periods make it several exchanges, each one's bytes
    /// are those of the values it carries (a unit's value has the largest `bytes` of its edges into the reading part).
    pub fn expected_exchange(&self, demand: &Demand, table: &crate::exec::ExchangeTable, steps: u64) -> Vec<(usize, usize, usize, u64, u64)> {
        let largest = demand.largest_into(&table.part, &|_| true);
        let full = |f: &crate::exec::Flow| -> u64 { f.units.iter().map(|&u| demand.listed_bytes(u, f.to, &|w| table.part[w]).unwrap_or_else(|| largest.get(&(u, f.to)).copied().unwrap_or(0))).sum() };
        table
            .flows
            .iter()
            .map(|f| {
                let i = &self.interfaces[f.interface];
                let alone = table.flows.iter().filter(|g| (g.interface, g.from) == (f.interface, f.from)).count() == 1;
                let bytes = if !alone {
                    // (the interface states them together: with 4 bytes per value where both sides compute in f32)
                    let single = demand.values_in_device_format && [f.from, f.to].iter().all(|&p| self.parts[p].target.1 == "f32" && self.parts[p].module.is_none());
                    crate::matching::sent_bytes(full(f), single)
                } else if f.from == i.a {
                    i.exchange.bytes_a_to_b
                } else {
                    i.exchange.bytes_b_to_a
                };
                // the steps s < steps with s % period == phase
                let exchanges = if steps > f.phase_steps { (steps - f.phase_steps).div_ceil(f.period_steps) } else { 0 };
                (f.interface, f.from, f.to, bytes, exchanges)
            })
            .collect()
    }
}

/// Everything one partitioning produces.
#[derive(Clone, Debug, PartialEq)]
pub struct Partitioned {
    pub plan: PartitionPlan,
    /// `(relative path, content)` of every part's description.
    pub artifacts: Vec<(String, String)>,
    /// `(relative path, bytes)` of the modules that are the artifacts of parts on microcontrollers
    /// ([`crate::part_module::add_modules`]).
    pub modules: Vec<(String, Vec<u8>)>,
    /// The files of the plans for the loss of a device, `(relative path, content)`: the plans the plan's `fallbacks`
    /// name, their parts' descriptions and modules, and the settings they were made with (`healing.yaml`). Filled by [`crate::commands::partition`].
    pub fallback_files: Vec<(String, Vec<u8>)>,
    /// For a model of operators: the coupling graph that was split, with the unit of every point.
    #[cfg(feature = "std")]
    pub operators: Option<std::sync::Arc<crate::opcoupling::OpCoupling>>,
    /// The coupling graph that was split, where making it again would read the whole model again (a dense network
    /// read in a stream); `None` otherwise.
    pub graph: Option<alloc::sync::Arc<crate::coupling::CouplingGraph>>,
    /// The canonical `resource.yaml` the split was made against.
    pub resource_yaml: String,
    pub matching: Matching,
    /// The matcher's view of the graph and of the devices, for running the plan.
    /// Shared: the fallback plans of a split are plans of the same graph ([`crate::heal`]).
    pub demand: alloc::sync::Arc<Demand>,
    pub supply: Supply,
}

/// The note of a plan for the synchronous mode whose model nothing here computes.
pub const NOT_RUN: &str = "guarantees.equivalence is what a run gives that follows this plan's exchange: dyne has no solver for this model, so no run has shown it";

/// What comes with a graph besides the graph: where it came from and what is known about its stability.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Provenance {
    pub template_sha256: Option<String>,
    pub instance_sha256: Option<String>,
    pub notes: Vec<String>,
    pub stability: Stability,
    /// The graph was given directly (a graph file), without the model it describes: there is no update rule, so
    /// only the plan is written, no description per part; stability is recorded as not applicable; and distances
    /// are counted on the graph, where every edge is one step, so every halo is one wide (REQ-IR-6, REQ-EXC-1).
    pub given_directly: bool,
}

impl Provenance {
    /// The provenance of a graph given directly (see [`Provenance::given_directly`]).
    pub fn direct() -> Provenance {
        Provenance { given_directly: true, ..Provenance::default() }
    }
}

/// Splits a coupling graph over a device map: the device map is filled in and turned into `resource.yaml`, the
/// graph is matched against it ([`crate::matching::match_split`]) and the plan is written. The device map is
/// required (`devices` exists only when one was given or generated from `--nodes`); the result depends on both
/// inputs.
pub fn partition_graph(
    graph: &crate::coupling::CouplingGraph,
    devices: &crate::device_map::DeviceMapInput,
    settings: &Settings,
    provenance: &Provenance,
    options: &PlanOptions,
) -> Result<Partitioned, SplitError> {
    partition_or_describe(graph, devices, settings, provenance, options, None)
}

/// What [`partition_graph`] would give had the matcher chosen this division: unit `u` on the device number
/// `division[u]` of the device map. For a division that was changed after the matching, or read from a plan. The
/// errors are the hard rules the division breaks. Not for a graph with fields of the role `global`.
pub fn plan_division(
    graph: &crate::coupling::CouplingGraph,
    devices: &crate::device_map::DeviceMapInput,
    settings: &Settings,
    provenance: &Provenance,
    options: &PlanOptions,
    division: &[usize],
) -> Result<Partitioned, SplitError> {
    if !graph.global_fields().is_empty() || division.len() != graph.len() {
        return Err(SplitError::bad_input("division", "one device per unit, for a graph without a global field"));
    }
    partition_or_describe(graph, devices, settings, provenance, options, Some(division))
}

/// The devices as a problem that states one format for all of them sees them (`--set compute_format`): every device
/// computes in that format, whatever its own.
fn in_one_format(mut supply: Supply, options: &PlanOptions) -> Supply {
    if let (true, Some(format)) = (options.values_in_device_format, options.model_dtype) {
        supply.devices.iter_mut().for_each(|d| d.numeric = format);
    }
    supply
}

fn partition_or_describe(
    graph: &crate::coupling::CouplingGraph,
    devices: &crate::device_map::DeviceMapInput,
    settings: &Settings,
    provenance: &Provenance,
    options: &PlanOptions,
    given: Option<&[usize]>,
) -> Result<Partitioned, SplitError> {
    // the observed state if the split is made again while running, else the map with its blanks filled
    // fields that say `role: global` are the global component: their units go to one device together, are in
    // no part and outside the balance; the rest is split as usual
    let global_ids = graph.global_fields();
    let global_units: Vec<u64> = graph.units().iter().filter(|u| global_ids.contains(&u.field)).map(|u| u.id).collect();
    if !global_units.is_empty() {
        return partition_with_global_units(graph, devices, settings, provenance, options, &global_ids, &global_units);
    }
    // with a power budget or a weight on energy, the paths of least power are recorded and may be used
    let power = settings.power_budget_w.is_some() || !settings.energy_weight.is_zero();
    let resource = devices.resource()?.with_power_paths(power);
    let device_graph = resource.graph_with(&settings.sharing);
    let resource_yaml = resource.to_yaml_with(&device_graph);
    let supply = with_modules(in_one_format(Supply::from_device_graph(&device_graph), options), options);
    let mut demand = Demand::from_graph(graph);
    demand.received_in_units = options.received_in_units;
    demand.values_in_device_format = options.values_in_device_format;
    for f in demand.fields.iter_mut() {
        // the graph's field says the form of its run; the option can only add to it (an older way to state it)
        f.flux_form = f.flux_form || options.flux_form;
    }
    // a solve that takes `n` rounds in a step computes and exchanges at `n` times the step's rate, and has the `n`-th part
    // of a deadline for each: so every figure per second counts them
    let counted;
    let settings_of_plan = settings;
    let settings = match options.solve_rounds.filter(|&n| n > 1) {
        Some(n) if demand.fields.iter().any(|f| f.iterative) => {
            demand.count_rounds(n)?;
            let share = |t: Ratio| t.checked_div(Ratio::from_int(n)).ok_or_else(|| SplitError::bad_input("--set solve_rounds", "the deadline of one round does not fit an exact 128-bit fraction"));
            counted = Settings { deadline_s: settings.deadline_s.map(share).transpose()?, ..settings.clone() };
            &counted
        }
        _ => settings,
    };
    let direct = provenance.given_directly;
    if direct {
        demand.edges.edit(|e| e.span = 1);
    }
    // a model with a format of its own is computed in that; a graph given directly has no arithmetic
    let search = if options.model_dtype.is_some() || direct { crate::matching::match_split } else { crate::matching::match_one_format };
    let split = |demand: &Demand, supply: &Supply, settings: &Settings| match given {
        Some(division) => crate::matching::describe_assignment(demand, supply, settings, division),
        None => match options.only_format {
            None => search(demand, supply, settings),
            Some(format) => {
                let mut only = supply.clone();
                only.devices.iter_mut().for_each(|d| d.parts &= d.numeric == format);
                let mut m = search(demand, &only, settings)?;
                m.other_format_devices = (0..supply.devices.len()).filter(|&d| supply.devices[d].takes_parts() && !only.devices[d].parts).collect();
                Ok(m)
            }
        },
    };
    let matched = |demand: &Demand| -> Result<(Matching, Supply), SplitError> {
        let matching = split(demand, &supply, settings);
        if power {
            // the same matching over the paths of least power; the better of the two is taken (the fastest paths
            // when equal), and its failure is reported only if both fail
            let frugal = with_modules(in_one_format(Supply::from_device_graph_least_power(&device_graph), options), options);
            if frugal != supply {
                let other = split(demand, &frugal, settings);
                let take = match (&matching, &other) {
                    (Ok(a), Ok(b)) => b.objective < a.objective,
                    (Err(_), Ok(_)) => true,
                    _ => false,
                };
                if take {
                    return Ok((other?, frugal));
                }
            }
        }
        Ok((matching?, supply.clone()))
    };
    // the built-in heat conduction, however it came here (`dyne verify` comes with its graph and its template's hash)
    let mut options = options.clone();
    options.values_in_realtime |= provenance.template_sha256.as_ref().is_some_and(|t| *t == crate::template::equations::heat().sha256_hex());
    if options.values_in_realtime && settings.mode == crate::matching::Mode::Realtime {
        exchange_values(&mut demand);
    }
    // a device that no build of the module fits, or a problem too large for the modules: say so
    let limit = |d: &crate::matching::SupplyDevice| (d.memory_bytes as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128) as u64;
    let least = |s: &crate::matching::ModuleSizes| s.builds.iter().map(|b| b.1 + b.2).min().unwrap_or(0);
    let too_small: Vec<String> = supply
        .devices
        .iter()
        .zip(&supply.modules)
        .filter_map(|(d, m)| m.as_ref().filter(|m| d.alive && m.room(limit(d)) == 0).map(|m| format!("{} may use {} bytes and the smallest module needs {}", d.id, limit(d), least(m))))
        .collect();
    let explained = |mut e: SplitError| {
        if let (crate::error::ErrorCode::InfeasibleCompute, Some(n)) = (e.code, options.solve_rounds.filter(|&n| n > 1)) {
            e.message += &format!(" (each of the {n} rounds that are counted for a step, setting solve_rounds, has that part of its time)");
        }
        if e.code == crate::error::ErrorCode::InfeasibleMemory && supply.modules.iter().any(Option::is_some) {
            let most = supply.modules.iter().flatten().flat_map(|m| m.builds.iter().map(|b| b.0)).max().unwrap_or(0);
            e.message = if too_small.is_empty() {
                format!("{} (these are bytes of the units' values; a part on a microcontroller is a module that holds at most {most} units)", e.message)
            } else {
                format!("a part on a microcontroller is a module, and not every device has room for one: {}. In bytes of the units' values: {}", too_small.join("; "), e.message)
            };
        }
        e
    };
    // the hash of a large graph takes as long as a part of the matching: beside it, on a thread of its own
    let (found, graph_sha256) = if graph.len() + graph.couplings().len() > 200_000 {
        std::thread::scope(|scope| {
            let hash = scope.spawn(|| crate::dcg::sha256_hex(graph));
            let found = matched(&demand);
            (found, hash.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
        })
    } else {
        (matched(&demand), String::new())
    };
    let (matching, supply_used) = found.map_err(explained)?;
    let supply = supply_used;
    // (a division that was given is checked where it is described)
    if given.is_none() {
        crate::matching::check_placed(&demand, &supply, settings, &matching)?;
    }
    let mut options = options.clone();
    options.input = PlanInput {
        graph_sha256: if graph_sha256.is_empty() { crate::dcg::sha256_hex(graph) } else { graph_sha256 },
        template_sha256: provenance.template_sha256.clone(),
        instance_sha256: provenance.instance_sha256.clone(),
        device_yaml_sha256: Some(devices.device_yaml_sha256.clone()),
        devices_sha256: resource.sha256(),
        config_sha256: sha256_hex(settings_of_plan.canonical().as_bytes()),
        generated_device_yaml: devices.generated_from_nodes.map(|_| devices.yaml.clone()),
    };
    if !too_small.is_empty() {
        options.analysis.notes.push(format!("left out, because no module fits: {}", too_small.join("; ")));
    }
    options.field_ids = Some(graph.fields().iter().map(|f| f.id as u64).collect());
    if let Some(r) = graph.reduction() {
        options.gathering = Some(Gathering::reduction(r));
    }
    if provenance.stability != Stability::default() {
        options.stability = provenance.stability.clone();
    }
    if direct {
        options.artifacts = false;
        options.analysis.notes.push("no artifacts: a coupling graph given directly comes without the model they would be made from".to_string());
        if settings.mode == crate::matching::Mode::Exact {
            options.analysis.notes.push(NOT_RUN.to_string());
        }
        options.stability = Stability { status: "not_applicable".to_string(), method: "none".to_string(), evidence: Vec::new() };
    }
    options.analysis.notes.extend(provenance.notes.iter().cloned());
    let files = build_plan(&demand, &supply, settings, &matching, &options)?;
    Ok(Partitioned { plan: files.plan, artifacts: files.artifacts, modules: Vec::new(), fallback_files: Vec::new(), #[cfg(feature = "std")] operators: None, graph: None, resource_yaml, matching, demand: alloc::sync::Arc::new(demand), supply })
}

/// `e`, which the choice of the global component's device ended in, with the devices the map names for it, if it names any.
pub(crate) fn on_named(supply: &Supply, mut e: SplitError) -> SplitError {
    if !supply.global_model.is_empty() {
        let named: Vec<String> = supply.global_model.iter().map(|d| format!("`{d}`")).collect();
        e.message = format!("the global component has no room on {}, which the device map names for it (`global_model`): {}", named.join(", "), e.message);
    }
    e
}

/// [`partition_graph`] for a graph with fields of the role `global` (24.1 item 8): the other units are split as
/// usual; the global units are placed together on the device where a round is shortest (their compute there plus
/// the largest latency to a part's device; then the fastest device, then the first), which must have the memory
/// for them and, in realtime mode, finish them within the deadline (`E_INFEASIBLE_COMPUTE` if none does). The plan lists them in `global.units`; what the parts send them and get back is the
/// summary and the correction. `matching` in the result is the matching of the other units, in their own
/// numbering; `demand` is the whole graph's.
fn partition_with_global_units(
    graph: &crate::coupling::CouplingGraph,
    devices: &crate::device_map::DeviceMapInput,
    settings: &Settings,
    provenance: &Provenance,
    options: &PlanOptions,
    global_ids: &[crate::coupling::FieldId],
    global_units: &[u64],
) -> Result<Partitioned, SplitError> {
    let leave: Vec<crate::heal::Suspended> = global_units.iter().map(|&u| crate::heal::Suspended { unit: u, reason: "global".to_string(), text: String::new() }).collect();
    let (rest, old) = crate::suspend::without(graph, &leave)?;
    // (an error names the units by their numbers in the graph that was given)
    let mut out = partition_graph(&rest, devices, settings, provenance, options).map_err(|e| crate::suspend::numbered(e, graph, &old))?;
    crate::suspend::lift_plan(&mut out.plan, &old, &[], graph);
    let supply = &out.supply;
    let nparts = out.plan.parts.len();
    let part_device: Vec<usize> = out.matching.parts.iter().map(|p| p.device).collect();
    // the memory the global units need, and what each part sends them and reads from them (a unit once)
    let is_global = |u: u64| global_units.binary_search(&u).is_ok();
    // a synchronous run stays with the parts' number format ([`crate::matching::match_one_format`])
    let one_format = settings.mode != crate::matching::Mode::Realtime && options.model_dtype.is_none() && !provenance.given_directly;
    let same_format = |d: &crate::matching::SupplyDevice| !one_format || part_device.iter().all(|&p| crate::matching::formats_go_together(supply.devices[p].numeric, d.numeric));
    let needed: u64 = global_units.iter().map(|&u| graph.unit(u).memory).sum::<u64>()
        + graph.shared().iter().filter(|w| w.units.iter().any(|&(a, b)| global_units.iter().any(|u| (a..=b).contains(u)))).map(|w| w.bytes).sum::<u64>();
    let part = out.plan.part_of_units_partial(graph.len());
    let mut up: Vec<alloc::collections::BTreeMap<u64, u64>> = vec![Default::default(); nparts];
    let mut down: Vec<alloc::collections::BTreeMap<u64, u64>> = vec![Default::default(); nparts];
    for c in graph.couplings() {
        match (is_global(c.src), is_global(c.dst)) {
            (false, true) => {
                let e = up[part[c.src as usize]].entry(c.src).or_insert(0);
                *e = (*e).max(c.bytes);
            }
            (true, false) => {
                let e = down[part[c.dst as usize]].entry(c.src).or_insert(0);
                *e = (*e).max(c.bytes);
            }
            _ => {}
        }
    }
    // compute per second, for the deadline of realtime mode, and per update, for the time a device takes
    let per_second = |units: &mut dyn Iterator<Item = u64>| -> Ratio {
        units.fold(Ratio::ZERO, |x, u| {
            let u = graph.unit(u);
            Ratio::from_int(u.compute).checked_mul(u.rate_hz).and_then(|y| x.checked_add(y)).unwrap_or(x)
        })
    };
    let global_per_second = per_second(&mut global_units.iter().copied());
    let global_compute: u128 = global_units.iter().map(|&u| graph.unit(u).compute as u128).sum();
    let realtime = settings.mode == crate::matching::Mode::Realtime;
    let step = out.matching.step_rate_hz;
    // one period for the whole exchange with the global units, the longest that suits every coupling with them: a
    // coupling between units of different rates is exchanged at the slower one's
    let mut period = 0u64;
    for c in graph.couplings().iter().filter(|c| is_global(c.src) != is_global(c.dst)) {
        let (a, b) = (graph.unit(c.src).rate_hz, graph.unit(c.dst).rate_hz);
        let slower = if a < b { a } else { b };
        let (num, den) = (step.num() * slower.den(), step.den() * slower.num());
        // a rate that the step rate is no multiple of (a global unit faster than every part's): the step's
        period = gcd(period, if den != 0 && num % den == 0 { (num / den) as u64 } else { 1 });
    }
    let period = period.max(1);
    let exchanges = ratio(step.num(), step.den() * period as u128);
    // what the exchange of part `k` with a global component on device `d` adds to a network, in bits per second
    let bits_of = |k: usize| ratio((up[k].values().sum::<u64>() + down[k].values().sum::<u64>()) as u128 * 8 * exchanges.num(), exchanges.den());
    // realtime mode: a network that would carry more than it can (REQ-MAP-7), counted as the matcher counts: on a
    // wireless network everything, on a wired one what two devices exchange
    let overloaded = |d: usize| -> Option<SplitError> {
        let sum = |x: Ratio, y: Ratio| x.checked_add(y).unwrap_or(x);
        for (n, net) in supply.networks.iter().enumerate() {
            let through = |k: &usize| part_device[*k] != d && supply.paths[part_device[*k]][d].as_ref().is_some_and(|p| p.networks.contains(&n));
            let parts: Vec<usize> = (0..nparts).filter(through).collect();
            let loads: Vec<Ratio> = if net.wireless {
                let more = parts.iter().fold(Ratio::ZERO, |x, &k| sum(x, bits_of(k)));
                if more.is_zero() { Vec::new() } else { vec![sum(out.matching.networks[n].load_bps, more)] }
            } else {
                parts
                    .iter()
                    .map(|&k| {
                        let between = out.matching.interfaces.iter().filter(|i| i.networks.contains(&n) && [(i.a, i.b), (i.b, i.a)].iter().any(|&(x, y)| x == k && part_device[y] == d));
                        between.fold(bits_of(k), |x, i| sum(x, i.bytes_per_second.checked_mul(Ratio::from_int(8)).unwrap_or(Ratio::ZERO)))
                    })
                    .collect()
            };
            if let Some(load) = loads.into_iter().find(|l| *l > Ratio::from_int(net.capacity_bps)) {
                let needed = load.num().div_ceil(load.den()).min(u64::MAX as u128) as u64;
                let mut e = SplitError::infeasible_bandwidth(0, net.id.clone(), needed, net.capacity_bps);
                // no interface of two parts: the parts' exchange with the global component
                e.message = format!("with the global component on device {} network {} carries {needed} bit/s and offers {}", supply.devices[d].id, net.id, net.capacity_bps);
                if let crate::error::Json::Object(details) = &mut e.details {
                    details.remove("interface");
                    details.insert("global_device".to_string(), crate::error::Json::Str(supply.devices[d].id.clone()));
                }
                return Some(e);
            }
        }
        None
    };
    let named = supply.named_global(&part_device)?;
    let mut too_slow: Option<SplitError> = None;
    let mut best: Option<(u128, core::cmp::Reverse<u64>, usize)> = None;
    for (d, dev) in supply.devices.iter().enumerate() {
        let limit = (dev.memory_bytes as u128 * settings.memory_share.0 as u128 / settings.memory_share.1.max(1) as u128) as u64;
        let held: u64 = out.matching.parts.iter().filter(|p| p.device == d).map(|p| p.memory_bytes).sum();
        // the rules of the global units themselves: a device they are fixed to, a sensor, a runtime
        let allowed = global_units.iter().map(|&u| graph.unit(u)).all(|u| {
            u.pin.as_ref().is_none_or(|p| *p == dev.id)
                && u.sensor.as_ref().is_none_or(|x| dev.sensors.contains(x) && (u.zone.is_none() || u.zone == dev.zone))
                && u.requires.as_ref().is_none_or(|x| dev.sensors.contains(&crate::matching::runtime_capability(x)))
        });
        if !supply.may_hold_global(d, named) {
            continue;
        }
        if named.is_some() {
            // (the device is given: say what stands in the way)
            if !allowed || !same_format(dev) {
                let why = if allowed { format!("it computes in {}, and the parts do not", dev.numeric.name()) } else { "the global units are tied to another device, a sensor or a runtime".to_string() };
                return Err(SplitError::bad_input("global_model", format!("`{}` cannot have the global units: {why}", dev.id)));
            }
            if held.saturating_add(needed) > limit {
                return Err(on_named(supply, SplitError::infeasible_memory(held.saturating_add(needed), limit)));
            }
        }
        if !allowed || !same_format(dev) || held.saturating_add(needed) > limit {
            continue;
        }
        let mut worst = 0u128;
        let mut reached = true;
        for &pd in &part_device {
            if pd != d {
                match &supply.paths[pd][d] {
                    None => reached = false,
                    Some(path) => worst = worst.max(path.networks.iter().map(|&n| supply.networks[n].latency_ns as u128).sum()),
                }
            }
        }
        let seconds = ratio(global_compute, dev.flops.max(1) as u128);
        if realtime {
            let in_time = match settings.deadline_s {
                Some(deadline) => seconds <= deadline,
                None => {
                    // with the units of the part the device already holds
                    let here = per_second(&mut out.plan.parts.iter().filter(|p| p.device == dev.id).flat_map(|p| p.units.iter().flat_map(|&(a, b)| a..=b)));
                    here.checked_add(global_per_second).is_some_and(|x| x <= Ratio::from_int(dev.flops))
                }
            };
            if !in_time {
                let fastest = global_units.iter().map(|&u| graph.unit(u).rate_hz).fold(Ratio::ZERO, |m, r| if r > m { r } else { m });
                let deadline = settings.deadline_s.unwrap_or(ratio(fastest.den(), fastest.num().max(1)));
                too_slow.get_or_insert(SplitError::infeasible_compute(dev.id.clone(), seconds.text(), deadline.text()));
                continue;
            }
            if let Some(e) = overloaded(d).filter(|_| reached) {
                // the later rule is the one to name: this device keeps the ones before it
                if too_slow.as_ref().is_none_or(|x| x.code == crate::error::ErrorCode::InfeasibleCompute) {
                    too_slow = Some(e);
                }
                continue;
            }
        }
        // the time of one round: the global units' compute there and the longest way to a part
        let worst = worst.saturating_add(global_compute.saturating_mul(1_000_000_000) / dev.flops.max(1) as u128);
        let key = (worst, core::cmp::Reverse(dev.flops), d);
        if reached && best.is_none_or(|b| key < b) {
            best = Some(key);
        }
    }
    let Some((_, _, d)) = best else {
        if let Some(e) = too_slow {
            return Err(e);
        }
        return Err(SplitError::global_without_coarse(global_ids.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(",")));
    };
    let mut links = Vec::new();
    let mut bytes_per_part = 0u64;
    for k in 0..nparts {
        let both: u64 = up[k].values().sum::<u64>() + down[k].values().sum::<u64>();
        bytes_per_part = bytes_per_part.max(both);
        if part_device[k] == d {
            links.push(vec![supply.devices[d].id.clone()]);
            continue;
        }
        let path = supply.paths[part_device[k]][d].as_ref().expect("checked above");
        links.push(path.devices.iter().map(|&x| supply.devices[x].id.clone()).collect());
        // one summary up and one correction down per period
        let per_second = ratio(both as u128 * exchanges.num(), exchanges.den());
        let plus = |x: &mut Ratio, y: Ratio| *x = x.checked_add(y).unwrap_or(*x);
        plus(&mut out.plan.traffic.total.summary, per_second);
        for &n in &path.networks {
            plus(&mut out.plan.traffic.networks[n].1.summary, per_second);
            let bits = ratio(both as u128 * 8 * exchanges.num(), exchanges.den());
            out.plan.networks[n].load_bps = out.plan.networks[n].load_bps.saturating_add(bits.num().div_ceil(bits.den()).min(u64::MAX as u128) as u64);
        }
    }
    // what sensors say about the global units (the other units' is counted with their parts)
    let mut deliveries = Demand::from_graph(graph).deliveries;
    deliveries.retain(|x| is_global(x.unit as u64));
    let device_of = |u: u64| out.plan.parts.iter().position(|p| p.units.iter().any(|&(a, b)| (a..=b).contains(&u))).map_or(d, |k| part_device[k]);
    let raw: Vec<usize> = graph.couplings().iter().filter(|c| c.raw).map(|c| device_of(c.src)).collect();
    out.plan.traffic.deliver(&deliveries, &|_| Some(d), &|x| raw.contains(&x), supply)?;
    if !deliveries.is_empty() {
        for (net, (_, row)) in out.plan.networks.iter_mut().zip(&out.plan.traffic.networks) {
            net.load_bps = row.load_bps().unwrap_or(net.load_bps);
        }
    }
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for &u in global_units {
        match ranges.last_mut() {
            Some(last) if last.1 + 1 == u => last.1 = u,
            _ => ranges.push((u, u)),
        }
    }
    out.plan.global = Some(PlanGlobal {
        kind: "global_field".to_string(),
        device: supply.devices[d].id.clone(),
        fields: global_ids.iter().map(|&f| f as u64).collect(),
        summary_per_part: up.iter().map(|m| m.len() as u64).max().unwrap_or(0),
        summary_dimension: global_units.len() as u64,
        correction_per_part: down.iter().map(|m| m.len() as u64).max().unwrap_or(0),
        period_steps: period,
        per_step: "each_step".to_string(),
        bytes_per_part,
        links,
        units: ranges,
        artifact: None,
        artifact_sha256: None,
        form: None,
        representative: None,
            replica: None,
            pieces: Vec::new(),
    });
    out.plan.structure_native.global_model = true;
    out.plan.kind = out.plan.structure_native.kind(out.plan.mode == "exact").to_string();
    out.plan.decisions.push(Decision {
        interface: None,
        rule: "REQ-SP-4".to_string(),
        source: vec!["equation".to_string(), "device".to_string()],
        evidence: vec![("global_units".to_string(), global_units.len().to_string()), ("device".to_string(), supply.devices[d].id.clone())],
        alternatives: Vec::new(),
        text: format!(
            "The {} units of the fields with the role global are the global component: together on device {}, in no part and outside the balance.",
            global_units.len(),
            supply.devices[d].id
        ),
    });
    out.demand = alloc::sync::Arc::new(Demand::from_graph(graph));
    Ok(out)
}

/// [`partition_graph`] for a graph that holds couplings as blocks ([`crate::blocks::Block`]): every block is
/// written out as single couplings with `weight(block, row, column)` (the weight from the block's sending unit
/// `column` to its receiving unit `row`; checked against the block's SHA-256), the resulting graph is split, and
/// the plan records the hash of the graph as given, with its blocks. A graph without blocks goes to
/// [`partition_graph`] unchanged. The matcher still works edge by edge here, so this is for models whose
/// couplings fit in memory.
pub fn partition_graph_with_weights(
    graph: &crate::coupling::CouplingGraph,
    devices: &crate::device_map::DeviceMapInput,
    settings: &Settings,
    provenance: &Provenance,
    options: &PlanOptions,
    weight: &dyn Fn(usize, u64, u64) -> f64,
) -> Result<Partitioned, SplitError> {
    if graph.blocks().is_empty() {
        return partition_graph(graph, devices, settings, provenance, options);
    }
    let plain = crate::blocks::expand(graph, weight)?;
    let mut p = partition_graph(&plain, devices, settings, provenance, options)?;
    p.plan.input.graph_sha256 = crate::dcg::sha256_hex(graph);
    Ok(p)
}

/// The supply with what the parts on it ask for as modules ([`PlanOptions::modules`]).
pub(crate) fn with_modules(mut supply: Supply, options: &PlanOptions) -> Supply {
    use crate::device_map::{DeviceClass, Numeric};
    if let Some(sizes) = &options.modules {
        supply.modules = supply
            .devices
            .iter()
            .map(|d| {
                let runs = match crate::device_graph::target_numeric(d.numeric, options.model_dtype) {
                    Numeric::Fixed { .. } => options.fixed_point_modules,
                    Numeric::F16 => false,
                    _ => d.class == DeviceClass::Mcu,
                };
                runs.then(|| sizes.clone())
            })
            .collect();
    }
    supply
}

/// Whether device `d` computes its part in fixed point.
pub(crate) fn in_fixed_point(supply: &Supply, d: usize, options: &PlanOptions) -> bool {
    matches!(crate::device_graph::target_numeric(supply.devices[d].numeric, options.model_dtype), crate::device_map::Numeric::Fixed { .. })
}

/// The demand of heat conduction in realtime mode. Its run ([`crate::realtime_run`]) sends values both ways, and each
/// side works out the flux of a cut face from the newest value it has: for a stable step a new value is then a weighted
/// mean of values that were there, however late the messages are. With one flux per face from its owner, late
/// messages can make the values grow without bound. The two sides can use values of different ages, so nothing is
/// claimed to be conserved. (In synchronous mode the owner computes one flux per face, REQ-SP-3.)
pub(crate) fn exchange_values(demand: &mut Demand) {
    for f in demand.fields.iter_mut().filter(|f| f.flux_form) {
        f.flux_form = false;
        f.conserved = None;
    }
}

/// For an equation whose new value is `(1 - w) u + sum of w_j × (a neighbour's value)` with `w = sum of w_j` and every `w_j >= 0`: an
/// upper bound of the largest `w` of any unit, if it is at most 1. Heat conduction has two neighbours per axis, each
/// with at most the largest `alpha dt / dx²` (a face between two places has the harmonic mean of theirs, which is no
/// larger than the larger one); transport by a flow has one per axis, with `u_a dt / dx`. `None` for every other
/// equation (the wave equation's new value takes the unit's own with the weight 2 and the one before with -1), and for a
/// problem some places of which take small steps of their own.
pub(crate) fn neighbour_weights(template: &crate::template::Template, instance: &crate::template::ProblemInstance) -> Option<crate::rational::Rational> {
    use crate::template::equations;
    let sha = template.sha256_hex();
    let per_axis = if sha == equations::heat().sha256_hex() { 2 * instance.grid.len() as u64 } else if sha == equations::advection_upwind().sha256_hex() { 1 } else { return None };
    let check = crate::template::check_stability(template, instance, true).ok()?;
    if check.max_substeps > 1 {
        return None;
    }
    let mut sum = crate::rational::Rational::from_int(0);
    for e in &check.evidence {
        sum = sum.checked_add(e.value)?;
    }
    sum.checked_mul(crate::rational::Rational::from_int(per_axis)).filter(|w| *w <= crate::rational::Rational::from_int(1))
}

/// The method of a realtime split's stability record that is verified.
pub(crate) const WEIGHTED_MEAN: &str = "weighted_mean_of_earlier_values";

/// The stability record of a split that runs in realtime mode (REQ-ST-3): the condition was checked for a step that
/// uses its neighbours' newest values. Here they can arrive late, and with that the same step can grow without bound
/// (the wave equation does), so nothing is verified.
///
/// The exception is `weights`, the largest sum of the neighbours' weights ([`neighbour_weights`]) of a split that exchanges values: with at
/// most 1, every new value is a weighted mean of values that were there before, whichever they are, so none
/// leaves their range. That holds for every delay and for lost messages, in exact arithmetic; each step's rounding can add its own
/// error. It bounds the values, not their difference from the run on one device. The argument and its sources are in
/// `docs/research/2027-01-01-late-values-stability.md`.
pub(crate) fn late_values(exact: &Stability, weights: Option<crate::rational::Rational>) -> Stability {
    let mut s = exact.clone();
    if s.status != "verified" {
        return s;
    }
    if let Some(w) = weights {
        s.method = WEIGHTED_MEAN.to_string();
        for (k, v) in [
            ("realtime: largest sum of a unit's neighbours' weights", w.text()),
            ("realtime: limit (must not exceed)", "1".to_string()),
            ("realtime: longest delay", "any; messages may also be lost".to_string()),
            ("realtime: what holds", "no value leaves the range of the first ones (and 0 at a fixed edge), apart from rounding".to_string()),
            ("realtime: not shown", "how far the run is from that of one device".to_string()),
        ] {
            s.evidence.push((k.to_string(), v));
        }
    } else {
        s.status = "unverified".to_string();
        s.evidence.push(("realtime".to_string(), LATE_VALUES.to_string()));
    }
    s
}

/// The evidence of a stability condition that is met and does not suffice.
const NECESSARY_ONLY: &str = "met; necessary, not sufficient";

/// Why a realtime split's stability is not verified.
pub(crate) const LATE_VALUES: &str = "neighbours' values arrive late; the condition was checked for a step with their newest values";

/// A cut edge's time scale is close to what the latency allows when it is below this many times the required
/// `latency_factor` times the latency (`W_LATENCY_MARGIN`).
const LATENCY_MARGIN: u64 = 2;

/// What a template's stability conditions give for a problem's values, and the most small steps a place takes
/// within one step (REQ-ST-5; 1 without). `E_UNSTABLE` when a condition does not hold, `E_STABILITY_UNVERIFIED`
/// when one cannot be verified and that is not allowed.
pub(crate) fn instance_stability(template: &crate::template::Template, instance: &crate::template::ProblemInstance, allow_unverified: bool) -> Result<(Stability, u64), SplitError> {
    // stops with E_UNSTABLE when a condition does not hold (REQ-ST-2)
    let check = crate::template::check_stability(template, instance, allow_unverified)?;
    // local time steps: places that take `m` small steps within one step (REQ-ST-5)
    let substeps = check.max_substeps.max(1) as u64;
    let evidence = check.evidence;
    let mut stability = Stability::default();
    // every field has a condition or needs none, and every condition holds and is enough
    if check.verified && evidence.iter().all(|e| e.holds && !e.necessary_only) {
        stability.status = "verified".to_string();
    }
    if !evidence.is_empty() {
        stability.method = if substeps > 1 { "multirate-local-cfl" } else { "explicit_step_limit" }.to_string();
        if substeps > 1 {
            stability.evidence.push(("substeps".to_string(), substeps.to_string()));
        }
        for e in &evidence {
            stability.evidence.push((format!("field {}: {}", e.field, e.quantity), e.value.text()));
            stability.evidence.push((format!("field {}: limit ({})", e.field, if e.above { "must be above" } else { "must not exceed" }), e.limit.text()));
            if !e.holds {
                stability.evidence.push((format!("field {}: condition", e.field), "not met".to_string()));
            } else if e.necessary_only {
                stability.evidence.push((format!("field {}: condition", e.field), NECESSARY_ONLY.to_string()));
            }
        }
    } else if check.verified {
        stability.method = "no_step_limit".to_string();
    }
    for (i, f) in template.fields.iter().enumerate() {
        if !evidence.iter().any(|e| e.field as usize == i) {
            let why = if f.unconditional { "none: its equation is stable for every time step" } else { "not known: not verified" };
            stability.evidence.push((format!("field {i}: condition"), why.to_string()));
        }
    }
    Ok((stability, substeps))
}

/// [`partition_graph`] for a template and a problem's values: the graph is instantiated, the template's and the
/// instance's hashes are recorded apart, and the template's stability conditions are evaluated and recorded (they
/// are recorded, not enforced, at this stage).
pub fn partition_instance(
    template: &crate::template::Template,
    instance: &crate::template::ProblemInstance,
    devices: &crate::device_map::DeviceMapInput,
    settings: &Settings,
    options: &PlanOptions,
) -> Result<Partitioned, SplitError> {
    let graph_error = |e: crate::coupling::GraphError| SplitError::bad_input(e.place.clone(), e.reason.clone());
    let made = crate::template::instantiate(template, instance).map_err(graph_error)?;
    let (stability, substeps) = instance_stability(template, instance, options.allow_unverified)?;
    let provenance = Provenance {
        template_sha256: Some(made.template_sha256.clone()),
        instance_sha256: Some(made.instance_sha256.clone()),
        notes: made.notes.clone(),
        stability,
        given_directly: false,
    };
    let mut options = options.clone();
    options.shape = made.provenance.iter().map(|p| (p.possible, p.removed_by_geometry, p.removed_by_coefficient)).collect();
    options.values_in_device_format = true;
    options.neighbour_weights = neighbour_weights(template, instance);
    options.substeps = substeps;
    if substeps > 1 {
        options.unit_substeps = made.substeps.clone();
    }
    partition_graph(&made.graph, devices, settings, &provenance, &options)
}

impl Partitioned {
    /// Writes `plan.json`, every file the plan names (the parts' descriptions and modules) and `resource.yaml` under
    /// `dir`. Everything is written to a staging directory first and moved into place at the end, so a failure
    /// leaves nothing behind (REQ-ERR-2).
    #[cfg(feature = "std")]
    pub fn write(&self, dir: impl AsRef<std::path::Path>) -> Result<(), SplitError> {
        let staged = crate::error::StagedDir::begin(dir)?;
        self.write_into(&staged)?;
        staged.commit()
    }

    /// The files of [`Partitioned::write`], into a directory that a caller adds more to
    /// ([`crate::commands::write_output_files`]): the one place that knows which files a plan names.
    #[cfg(feature = "std")]
    pub fn write_into(&self, staged: &crate::error::StagedDir) -> Result<(), SplitError> {
        self.write_parts_into(staged)?;
        staged.write("plan.json", self.plan.to_json().as_bytes())
    }

    /// [`Partitioned::write_into`] without `plan.json`: a directory is none of a split until it has its plan.
    #[cfg(feature = "std")]
    pub(crate) fn write_parts_into(&self, staged: &crate::error::StagedDir) -> Result<(), SplitError> {
        for (path, text) in &self.artifacts {
            staged.write(path, text.as_bytes())?;
        }
        for (path, bytes) in &self.modules {
            staged.write(path, bytes)?;
        }
        staged.write("resource.yaml", self.resource_yaml.as_bytes())
    }
}

impl PartitionPlan {
    /// Reads a plan from the text of `plan.json`. `E_PLAN_VERSION` for a version this code does not read
    /// (REQ-PLAN-2), `E_BAD_INPUT` for text that is not a plan. Reading what [`Self::to_json`] wrote gives the same
    /// plan back.
    pub fn from_json(text: &str) -> Result<PartitionPlan, SplitError> {
        use crate::json::Value;
        let bad = |place: &str, reason: &str| SplitError::bad_input(format!("plan.json: {place}"), reason.to_string());
        let root = crate::json::parse(text).map_err(|e| SplitError::bad_input(format!("plan.json: line {}", e.line), e.reason.clone()))?;
        let version = root.get("version").and_then(Value::as_u64).ok_or_else(|| bad("version", "a whole number is expected"))?;
        if version != PLAN_VERSION {
            return Err(SplitError::plan_version(version));
        }
        fn get<'a>(v: &'a Value, place: &str, key: &'static str) -> Result<&'a Value, SplitError> {
            v.get(key).ok_or_else(|| SplitError::bad_input(format!("plan.json: {place}.{key}"), "the key is missing".to_string()))
        }
        fn num(v: &Value, place: &str, key: &'static str) -> Result<u64, SplitError> {
            get(v, place, key)?.as_u64().ok_or_else(|| SplitError::bad_input(format!("plan.json: {place}.{key}"), "a whole number is expected".to_string()))
        }
        fn text_of(v: &Value, place: &str, key: &'static str) -> Result<String, SplitError> {
            Ok(get(v, place, key)?.as_str().ok_or_else(|| SplitError::bad_input(format!("plan.json: {place}.{key}"), "a string is expected".to_string()))?.to_string())
        }
        fn opt_text(v: &Value, place: &str, key: &'static str) -> Result<Option<String>, SplitError> {
            let x = get(v, place, key)?;
            if x.is_null() {
                return Ok(None);
            }
            Ok(Some(x.as_str().ok_or_else(|| SplitError::bad_input(format!("plan.json: {place}.{key}"), "a string or null is expected".to_string()))?.to_string()))
        }
        /// A string of a key that may be missing (or null).
        fn opt_key(v: &Value, place: &str, key: &'static str) -> Result<Option<String>, SplitError> {
            match v.get(key) {
                None => Ok(None),
                Some(_) => opt_text(v, place, key),
            }
        }
        fn list<'a>(v: &'a Value, place: &str, key: &'static str) -> Result<&'a [Value], SplitError> {
            get(v, place, key)?.as_arr().ok_or_else(|| SplitError::bad_input(format!("plan.json: {place}.{key}"), "a list is expected".to_string()))
        }
        fn ranges_of(v: &Value, place: &str, key: &'static str) -> Result<Vec<(u64, u64)>, SplitError> {
            let bad = |why: &str| SplitError::bad_input(format!("plan.json: {place}.{key}"), why.to_string());
            list(v, place, key)?
                .iter()
                .map(|r| match r.as_arr() {
                    Some([a, b]) => a.as_u64().zip(b.as_u64()).filter(|(a, b)| a <= b).ok_or_else(|| bad("a range is two whole numbers, first no larger than last")),
                    _ => Err(bad("a range is a list of two numbers")),
                })
                .collect()
        }
        fn strings(v: &Value, place: &str, key: &'static str) -> Result<Vec<String>, SplitError> {
            list(v, place, key)?
                .iter()
                .map(|x| x.as_str().map(|s| s.to_string()).ok_or_else(|| SplitError::bad_input(format!("plan.json: {place}.{key}"), "strings are expected".to_string())))
                .collect()
        }
        fn rational(v: &Value, place: &str, key: &'static str) -> Result<Ratio, SplitError> {
            let s = text_of(v, place, key)?;
            Ratio::parse(&s).ok_or_else(|| SplitError::bad_input(format!("plan.json: {place}.{key}"), "a rational \"n/d\" is expected".to_string()))
        }
        fn pairs(v: &Value, place: &str, key: &'static str, a: &'static str, b: &'static str) -> Result<Vec<(String, String)>, SplitError> {
            list(v, place, key)?.iter().map(|x| Ok((text_of(x, place, a)?, text_of(x, place, b)?))).collect()
        }
        let input = get(&root, "", "input")?;
        let input = PlanInput {
            graph_sha256: text_of(input, "input", "graph_sha256")?,
            template_sha256: opt_text(input, "input", "template_sha256")?,
            instance_sha256: opt_text(input, "input", "instance_sha256")?,
            device_yaml_sha256: opt_text(input, "input", "device_yaml_sha256")?,
            devices_sha256: text_of(input, "input", "devices_sha256")?,
            config_sha256: text_of(input, "input", "config_sha256")?,
            generated_device_yaml: opt_text(input, "input", "generated_device_yaml")?,
        };
        let analysis = get(&root, "", "analysis")?;
        let analysis = Analysis { method: text_of(analysis, "analysis", "method")?, notes: strings(analysis, "analysis", "notes")? };
        let mut parts = Vec::new();
        for p in list(&root, "", "parts")? {
            let units = ranges_of(p, "parts[]", "units")?;
            parts.push(PlanPart {
                id: num(p, "parts[]", "id")? as usize,
                device: text_of(p, "parts[]", "device")?,
                units,
                memory_bytes: num(p, "parts[]", "memory_bytes")?,
                saved_states_bytes: if p.get("saved_states_bytes").is_some() { num(p, "parts[]", "saved_states_bytes")? } else { 0 },
                compute: num(p, "parts[]", "compute")?,
                solver: text_of(p, "parts[]", "solver")?,
                target: {
                    let t = get(p, "parts[]", "target")?;
                    (text_of(t, "parts[].target", "class")?, text_of(t, "parts[].target", "numeric")?)
                },
                substeps: match p.get("substeps") {
                    None => 1,
                    Some(_) => num(p, "parts[]", "substeps")?,
                },
                artifact: opt_text(p, "parts[]", "artifact")?,
                artifact_sha256: opt_text(p, "parts[]", "artifact_sha256")?,
                checkpoint_on: match p.get("checkpoint_on") {
                    None => Vec::new(),
                    Some(_) => strings(p, "parts[]", "checkpoint_on")?,
                },
                module: match p.get("memory") {
                    None => None,
                    Some(x) => {
                        let n = |key: &'static str| num(x, "parts[].memory", key);
                        Some(PartModuleMemory { state: n("state")?, buffers: n("buffers")?, stack: n("stack")?, static_data: n("static_data")?, code: n("code")? })
                    }
                },
                strip: match p.get("strip") {
                    None => None,
                    Some(x) => {
                        let n = |key: &'static str| num(x, "parts[].strip", key);
                        Some(PartStrip { rounds: n("rounds")?, vertices: n("vertices")?, work: n("work")?, work_before: n("work_before")? })
                    }
                },
                board_file: match p.get("board_file") {
                    None => None,
                    Some(x) => {
                        let place = "parts[].board_file";
                        let memory = get(x, place, "memory")?;
                        let n = |key: &'static str| num(memory, "parts[].board_file.memory", key);
                        let f = BoardFile { path: text_of(x, place, "path")?, sha256: text_of(x, place, "sha256")?, declared: n("declared")?, code: n("code")?, links: n("links")? };
                        if [f.declared, f.code, f.links].iter().try_fold(0u64, |t, &v| t.checked_add(v)) != Some(n("total")?) {
                            return Err(bad("parts[].board_file.memory.total", "not the sum of the others"));
                        }
                        Some(f)
                    }
                },
            });
        }
        if parts.iter().enumerate().any(|(k, p)| p.id != k) {
            return Err(bad("parts", "parts are numbered from 0 in order"));
        }
        let mut interfaces = Vec::new();
        for i in list(&root, "", "interfaces")? {
            let x = get(i, "interfaces[]", "exchange")?;
            let place = "interfaces[].exchange";
            let per = get(x, place, "per_step")?;
            let per_step = match per.as_u64() {
                Some(n) => PerStep::Times(n),
                None => {
                    if per.get("kind").and_then(Value::as_str) != Some("until_converged") {
                        return Err(bad("interfaces[].exchange.per_step", "a number, or an object of kind until_converged"));
                    }
                    PerStep::UntilConverged { tolerance: rational(per, "interfaces[].exchange.per_step", "tolerance")?, max_exchanges: num(per, "interfaces[].exchange.per_step", "max_exchanges")? }
                }
            };
            let direction = Flow::from_name(&text_of(x, place, "direction")?).ok_or_else(|| bad("interfaces[].exchange.direction", "both, a_to_b or b_to_a"))?;
            let halo_width = u32::try_from(num(x, place, "halo_width")?).map_err(|_| bad("interfaces[].exchange.halo_width", "too large"))?;
            let exchange =
                Exchange {
                halo_width,
                period_steps: num(x, place, "period_steps")?,
                per_step,
                direction,
                bytes_a_to_b: num(x, place, "bytes_a_to_b")?,
                bytes_b_to_a: num(x, place, "bytes_b_to_a")?,
                form: match text_of(x, place, "form")?.as_str() {
                    "values" => Form::Values,
                    "flux" => Form::Flux,
                    _ => return Err(bad("interfaces[].exchange.form", "values or flux")),
                },
            };
            let mut field_periods = Vec::new();
            for fp in list(x, place, "field_periods")? {
                field_periods.push((num(fp, "interfaces[].exchange.field_periods[]", "from_field")?, num(fp, "interfaces[].exchange.field_periods[]", "to_field")?, num(fp, "interfaces[].exchange.field_periods[]", "period_steps")?));
            }
            let rev = get(x, place, "if_reversed")?;
            let if_reversed = if rev.is_null() {
                None
            } else {
                let place = "interfaces[].exchange.if_reversed";
                if text_of(rev, place, "direction")? != "both" {
                    return Err(bad("interfaces[].exchange.if_reversed.direction", "it is \"both\": the exchange of a flow that can run either way"));
                }
                Some(Prepared { units_a_to_b: ranges_of(rev, place, "units_a_to_b")?, units_b_to_a: ranges_of(rev, place, "units_b_to_a")?, bytes_a_to_b: num(rev, place, "bytes_a_to_b")?, bytes_b_to_a: num(rev, place, "bytes_b_to_a")? })
            };
            let (fwd, bwd) = (get(i, "interfaces[]", "forward_bytes")?, get(i, "interfaces[]", "backward_bytes")?);
            let training = match (fwd.as_u64(), bwd.as_u64()) {
                (Some(f), Some(b)) => Some((f, b)),
                _ if fwd.is_null() && bwd.is_null() => None,
                _ => return Err(bad("interfaces[].forward_bytes", "both forward_bytes and backward_bytes, or both null")),
            };
            let owner = get(i, "interfaces[]", "owner")?;
            interfaces.push(PlanInterface {
                id: num(i, "interfaces[]", "id")? as usize,
                a: num(i, "interfaces[]", "a")? as usize,
                b: num(i, "interfaces[]", "b")? as usize,
                kind: Kind::from_name(&text_of(i, "interfaces[]", "kind")?).ok_or_else(|| bad("interfaces[].kind", "flux, constraint or info"))?,
                owner: if owner.is_null() { None } else { Some(owner.as_u64().ok_or_else(|| bad("interfaces[].owner", "a part number or null"))? as usize) },
                variables: num(i, "interfaces[]", "variables")?,
                bytes: num(i, "interfaces[]", "bytes")?,
                rate_hz: rational(i, "interfaces[]", "rate_hz")?,
                link: strings(i, "interfaces[]", "link")?,
                networks: strings(i, "interfaces[]", "networks")?,
                exchange,
                field_periods,
                if_reversed,
                training,
                power_w: rational(i, "interfaces[]", "power_w")?,
                latency_s: rational(i, "interfaces[]", "latency_s")?,
                transfer_s: rational(i, "interfaces[]", "transfer_s")?,
            });
        }
        if interfaces.iter().enumerate().any(|(k, i)| i.id != k) {
            return Err(bad("interfaces", "interfaces are numbered from 0 in order"));
        }
        let mut networks = Vec::new();
        for n in list(&root, "", "networks")? {
            networks.push(PlanNetwork { id: text_of(n, "networks[]", "id")?, load_bps: num(n, "networks[]", "load_bps")?, capacity_bps: num(n, "networks[]", "capacity_bps")? });
        }
        let mut order = Vec::new();
        let mut part_order = Vec::new();
        for o in list(&root, "", "order")? {
            let pair = (num(o, "order[]", "first")?, num(o, "order[]", "then")?);
            match text_of(o, "order[]", "kind")?.as_str() {
                "fields" => order.push(pair),
                "parts" => part_order.push((pair.0 as usize, pair.1 as usize)),
                _ => return Err(bad("order[].kind", "fields or parts")),
            }
        }
        let g = get(&root, "", "global")?;
        let global = if g.is_null() {
            None
        } else {
            let links_of = |of: &Value, place: &str| -> Result<Vec<Vec<String>>, SplitError> {
                let mut links = Vec::new();
                for l in list(of, place, "links")? {
                    let l = l.as_arr().ok_or_else(|| bad(&format!("{place}.links"), "lists of device identifiers"))?;
                    links.push(l.iter().map(|d| d.as_str().map(|s| s.to_string()).ok_or_else(|| bad(&format!("{place}.links"), "device identifiers"))).collect::<Result<Vec<_>, _>>()?);
                }
                Ok(links)
            };
            let links = links_of(g, "global")?;
            Some(PlanGlobal {
                kind: text_of(g, "global", "kind")?,
                device: text_of(g, "global", "device")?,
                fields: list(g, "global", "fields")?.iter().map(|f| f.as_u64().ok_or_else(|| bad("global.fields", "field numbers"))).collect::<Result<Vec<_>, _>>()?,
                summary_per_part: num(g, "global", "summary_per_part")?,
                summary_dimension: num(g, "global", "summary_dimension")?,
                correction_per_part: num(g, "global", "correction_per_part")?,
                period_steps: num(g, "global", "period_steps")?,
                per_step: text_of(g, "global", "per_step")?,
                bytes_per_part: num(g, "global", "bytes_per_part")?,
                links,
                units: {
                    let mut units = Vec::new();
                    if g.get("units").is_some() {
                        for r in list(g, "global", "units")? {
                            match r.as_arr() {
                                Some([a, b]) => match (a.as_u64(), b.as_u64()) {
                                    (Some(a), Some(b)) if a <= b => units.push((a, b)),
                                    _ => return Err(bad("global.units", "a range is two whole numbers, first no larger than last")),
                                },
                                _ => return Err(bad("global.units", "a range is a list of two numbers")),
                            }
                        }
                    }
                    units
                },
                artifact: g.get("artifact").and_then(Value::as_str).map(str::to_string),
                artifact_sha256: g.get("artifact_sha256").and_then(Value::as_str).map(str::to_string),
                form: g.get("form").and_then(Value::as_str).map(str::to_string),
                representative: match g.get("representative") {
                    None => None,
                    Some(r) => Some(Representative { vertices: num(r, "global.representative", "vertices")?, edges: num(r, "global.representative", "edges")? }),
                },
                replica: match g.get("replica") {
                    None => None,
                    Some(r) => Some(GlobalReplica { device: text_of(r, "global.replica", "device")?, links: links_of(r, "global.replica")? }),
                },
                pieces: match g.get("pieces") {
                    None => Vec::new(),
                    Some(_) => list(g, "global", "pieces")?.iter().map(|p| Ok(GlobalPiece { device: text_of(p, "global.pieces[]", "device")?, memory_bytes: num(p, "global.pieces[]", "memory_bytes")? })).collect::<Result<_, SplitError>>()?,
                },
            })
        };
        let gu = get(&root, "", "guarantees")?;
        let eq = get(gu, "guarantees", "equivalence")?;
        let st = get(gu, "guarantees", "stability")?;
        let mut conservation = Vec::new();
        for c in list(gu, "guarantees", "conservation")? {
            conservation.push(Conservation { quantity: text_of(c, "guarantees.conservation[]", "quantity")?, method: text_of(c, "guarantees.conservation[]", "method")? });
        }
        let guarantees = Guarantees {
            equivalence: text_of(eq, "guarantees.equivalence", "kind")?,
            equivalence_reference: match eq.get("reference") {
                None => None,
                Some(_) => Some(text_of(eq, "guarantees.equivalence", "reference")?),
            },
            equivalence_tolerance: match eq.get("tolerance_to_plain_single_device") {
                None if eq.get("tolerance").is_some() => Some(rational(eq, "guarantees.equivalence", "tolerance")?),
                None | Some(Value::Null) => None,
                Some(_) => Some(rational(eq, "guarantees.equivalence", "tolerance_to_plain_single_device")?),
            },
            conversion: match eq.get("conversion") {
                None => None,
                Some(_) => Some(text_of(eq, "guarantees.equivalence", "conversion")?),
            },
            sums: match eq.get("sums") {
                None => None,
                Some(_) => Some(text_of(eq, "guarantees.equivalence", "sums")?),
            },
            backend: match eq.get("backend") {
                None => None,
                Some(_) => Some(text_of(eq, "guarantees.equivalence", "backend")?),
            },
            task_metric: match eq.get("metric") {
                None => None,
                Some(_) => Some(TaskMetric {
                    metric: text_of(eq, "guarantees.equivalence", "metric")?,
                    value: text_of(eq, "guarantees.equivalence", "value")?,
                    threshold: match eq.get("threshold") {
                        Some(t) if !t.is_null() => Some(rational(eq, "guarantees.equivalence", "threshold")?),
                        _ => None,
                    },
                    data_sha256: text_of(eq, "guarantees.equivalence", "data_sha256")?,
                    seed: num(eq, "guarantees.equivalence", "seed")?,
                    batch: match eq.get("batch") {
                        None => None,
                        Some(_) => Some(num(eq, "guarantees.equivalence", "batch")?),
                    },
                    steps: num(eq, "guarantees.equivalence", "steps")?,
                    groups: match eq.get("groups") {
                        None => Vec::new(),
                        Some(_) => list(eq, "guarantees.equivalence", "groups")?.iter().map(|g| Ok((text_of(g, "guarantees.equivalence.groups[]", "output")?, text_of(g, "guarantees.equivalence.groups[]", "value")?))).collect::<Result<_, SplitError>>()?,
                    },
                    measured_at_revision: match eq.get("measured_at_revision") {
                        None => None,
                        Some(_) => Some(num(eq, "guarantees.equivalence", "measured_at_revision")?),
                    },
                }),
            },
            conservation,
            stability: Stability {
                status: text_of(st, "guarantees.stability", "status")?,
                method: text_of(st, "guarantees.stability", "method")?,
                evidence: pairs(st, "guarantees.stability", "evidence", "name", "value")?,
            },
            recovery: opt_key(gu, "guarantees", "recovery")?,
            training: match gu.get("training") {
                None => None,
                Some(_) => {
                    let name = text_of(gu, "guarantees", "training")?;
                    // (the bound goes with the guarantee; a plan from before it has none)
                    let bound = crate::train::TrainGuarantee::from_name(&name).and_then(|t| t.step_tolerance());
                    if gu.get("training_step_tolerance").is_some() && Some(text_of(gu, "guarantees", "training_step_tolerance")?.as_str()) != bound {
                        return Err(SplitError::plan_invalid("REQ-TASK-3", "guarantees.training_step_tolerance", format!("it is not the bound of the guarantee `{name}`")));
                    }
                    Some(name)
                }
            },
            fixed_point: match gu.get("fixed_point") {
                None => None,
                Some(f) => {
                    // a plan of before 2026-12-29 has the guide value as `bound`, and the bound, where it has one, as
                    // `bound_worked_out`
                    let (bound, guide) = if f.get("bound_guide").is_some() { ("bound", "bound_guide") } else { ("bound_worked_out", "bound") };
                    Some(FixedPoint {
                        format: text_of(f, "guarantees.fixed_point", "format")?,
                        steps: num(f, "guarantees.fixed_point", "steps")?,
                        operations: num(f, "guarantees.fixed_point", "operations")?,
                        bound: match f.get(bound) {
                            None if guide == "bound" => None,
                            Some(b) if b.is_null() => None,
                            _ => Some(rational(f, "guarantees.fixed_point", bound)?),
                        },
                        bound_guide: rational(f, "guarantees.fixed_point", guide)?,
                        magnitude: rational(f, "guarantees.fixed_point", "magnitude")?,
                    })
                }
            },
        };
        let (mut fallbacks, mut single_points) = (Vec::new(), Vec::new());
        for f in list(&root, "", "fallbacks")? {
            let device = text_of(f, "fallbacks[]", "failed_device")?;
            match opt_text(f, "fallbacks[]", "plan")? {
                Some(plan) => fallbacks.push((device, plan)),
                None => single_points.push((device, opt_key(f, "fallbacks[]", "reason")?.unwrap_or_default())),
            }
        }
        let mut suspended = Vec::new();
        if root.get("suspended").is_some() {
            for x in list(&root, "", "suspended")? {
                suspended.push((num(x, "suspended[]", "unit")?, text_of(x, "suspended[]", "reason")?, text_of(x, "suspended[]", "text")?));
            }
        }
        let checkpoint = match root.get("checkpoint") {
            None => None,
            Some(c) => Some(PlanCheckpoint {
                interval_steps: num(c, "checkpoint", "interval_steps")?,
                bytes_per_checkpoint: num(c, "checkpoint", "bytes_per_checkpoint")?,
                held: list(c, "checkpoint", "held")?.iter().map(|x| Ok((text_of(x, "checkpoint.held[]", "device")?, num(x, "checkpoint.held[]", "bytes")?))).collect::<Result<Vec<_>, SplitError>>()?,
            }),
        };
        let mut fallback_blocks = Vec::new();
        if root.get("fallback_blocks").is_some() {
            for x in list(&root, "", "fallback_blocks")? {
                let mut nodes = Vec::new();
                for n in list(x, "fallback_blocks[]", "nodes")? {
                    nodes.push(n.as_u64().ok_or_else(|| bad("fallback_blocks[].nodes", "whole numbers"))?);
                }
                fallback_blocks.push(FallbackRecord {
                    unit: num(x, "fallback_blocks[]", "unit")?,
                    nodes,
                    node_names: strings(x, "fallback_blocks[]", "node_names")?,
                    operators: strings(x, "fallback_blocks[]", "operators")?,
                    device: text_of(x, "fallback_blocks[]", "device")?,
                });
            }
        }
        let mut decisions = Vec::new();
        for d in list(&root, "", "decisions")? {
            let i = get(d, "decisions[]", "interface")?;
            decisions.push(Decision {
                interface: if i.is_null() { None } else { Some(i.as_u64().ok_or_else(|| bad("decisions[].interface", "an interface number or null"))? as usize) },
                rule: text_of(d, "decisions[]", "rule")?,
                source: strings(d, "decisions[]", "source")?,
                evidence: pairs(d, "decisions[]", "evidence", "name", "value")?,
                alternatives: pairs(d, "decisions[]", "alternatives", "candidate", "reason")?,
                text: text_of(d, "decisions[]", "text")?,
            });
        }
        let seed = get(&root, "", "seed")?;
        let sn = get(&root, "", "structure_native")?;
        let flag = |key: &'static str| -> Result<bool, SplitError> {
            match get(sn, "structure_native", key)? {
                Value::Bool(b) => Ok(*b),
                _ => Err(bad("structure_native", "true or false for each condition")),
            }
        };
        let structure_native = StructureNative { device_mapping: flag("device_mapping")?, matching: flag("matching")?, neighbor_only: flag("neighbor_only")?, global_model: flag("global_model")? };
        let tr = get(&root, "", "traffic")?;
        let row = |v: &Value, place: &str| -> Result<TrafficRow, SplitError> {
            let one = |key: &'static str| -> Result<Ratio, SplitError> { Ratio::parse(&text_of(v, place, key)?).ok_or_else(|| bad(place, "bytes per second as an exact number in text")) };
            Ok(TrafficRow { raw_sensor: one("raw_sensor")?, interface: one("interface")?, summary: one("summary")?, sensor_input: v.get("sensor_input").map(|_| one("sensor_input")).transpose()?, centralized_baseline: one("centralized_baseline")? })
        };
        let mut traffic = Traffic { networks: Vec::new(), total: row(get(tr, "traffic", "total")?, "traffic.total")?, per_inference: None };
        if let Some(t) = tr.get("per_inference") {
            let one = |key: &'static str| num(t, "traffic.per_inference", key);
            traffic.per_inference = Some(PerInference { interface: one("interface_bytes")?, summary: one("summary_bytes")?, correction: one("correction_bytes")? });
        }
        for v in list(tr, "traffic", "networks")? {
            traffic.networks.push((text_of(v, "traffic.networks[]", "id")?, row(v, "traffic.networks[]")?));
        }
        Ok(PartitionPlan {
            version,
            input,
            mode: text_of(&root, "", "mode")?,
            kind: text_of(&root, "", "kind")?,
            structure_native,
            task: text_of(&root, "", "task")?,
            traffic,
            analysis,
            parts,
            interfaces,
            networks,
            order,
            part_order,
            rounds: match root.get("rounds") {
                None => 1,
                Some(_) => num(&root, "", "rounds")?,
            },
            round_exchange: match root.get("round_exchange") {
                None => None,
                Some(r) => Some(RoundExchange { neighbors_every: num(r, "round_exchange", "neighbors_every")?, global_every: num(r, "round_exchange", "global_every")?, numbers: text_of(r, "round_exchange", "numbers")? }),
            },
            substeps: match root.get("substeps") {
                None => 1,
                Some(_) => num(&root, "", "substeps")?,
            },
            solver: match root.get("solver") {
                None => None,
                Some(s) => Some(PlanSolver { tolerance: rational(s, "solver", "tolerance")?, max_rounds: num(s, "solver", "max_rounds")?, counted_rounds: s.get("counted_rounds").map(|_| num(s, "solver", "counted_rounds")).transpose()? }),
            },
            global,
            guarantees,
            fallbacks,
            single_points,
            suspended,
            checkpoint,
            fallback_blocks,
            decisions,
            seed: if seed.is_null() { None } else { Some(seed.as_u64().ok_or_else(|| bad("seed", "a whole number or null"))?) },
        })
    }
}

impl PartitionPlan {
    /// The plan's parts as a [`crate::Split`] for the boards' solver (`split-actor`, [`crate::board`],
    /// [`crate::boards_sim`]), whose exchange is fixed: every value a neighbouring board reads, once per step. The
    /// plan's exchange must be exactly that (the table read from the plan equals
    /// [`crate::exec::ExchangeTable::from_split`]); a plan with another period, a field solved by iteration or a
    /// global component stops with `E_MODE_UNSUPPORTED`, because the boards' solver cannot follow it yet.
    pub fn board_split(&self, demand: &Demand) -> Result<crate::Split, SplitError> {
        let table = self.exchange_table(demand)?;
        let split = crate::Split { device: table.part.clone() };
        let unsupported = |reason: &str| SplitError::mode_unsupported(self.mode.clone(), format!("the boards' solver cannot follow this plan: {reason}"));
        if self.global.is_some() {
            return Err(unsupported("it has a global component"));
        }
        if self.interfaces.iter().any(|i| i.exchange.per_step != PerStep::Times(1)) {
            return Err(unsupported("an interface exchanges until converged"));
        }
        if table.interval.iter().any(|&k| k != 1) {
            return Err(unsupported("a field is updated less often than every step"));
        }
        let fixed = crate::exec::ExchangeTable::from_split(&demand.problem(), &split)
            .map_err(|_| SplitError::plan_invalid("REQ-PLAN-1", "parts", "the plan does not give every unit a part"))?;
        if fixed != table {
            return Err(unsupported("its exchange is not one value per reading neighbour per step"));
        }
        Ok(split)
    }
}

impl PartitionPlan {
    /// Records one training step's traffic on the plan's interfaces (REQ-AI-2): for each pair of parts, the bytes
    /// of unit values and of gradient terms, each both ways together. An interface's `bytes` then holds their sum,
    /// and its direction is both (the gradient goes back). A pair that is not listed sends nothing. All that follows from
    /// the bytes follows with them: the interface's power and transfer time, the plan's traffic and the networks' load.
    /// (Where the plan counted the same bytes nothing else changes.) A pair of parts that has no interface in the plan is
    /// `E_PLAN_INVALID`.
    pub fn set_training(&mut self, traffic: &[(usize, usize, u64, u64)]) -> Result<(), SplitError> {
        let wide = || SplitError::plan_invalid("REQ-TRAF-1", "traffic", "a figure leaves exact 128-bit fractions");
        let mut given: alloc::collections::BTreeMap<(usize, usize), (u64, u64)> = Default::default();
        for &(a, b, forward, backward) in traffic {
            let pair = (a.min(b), a.max(b));
            if !self.interfaces.iter().any(|i| (i.a, i.b) == pair) {
                return Err(SplitError::plan_invalid("REQ-AI-2", "interfaces", format!("parts {} and {} exchange in training and have no interface", pair.0, pair.1)));
            }
            given.insert(pair, (forward, backward));
        }
        for i in &mut self.interfaces {
            let before = i.training.map_or(i.exchange.bytes_a_to_b + i.exchange.bytes_b_to_a, |(f, b)| f + b);
            let (forward, backward) = match given.get(&(i.a, i.b)) {
                Some(&x) => x,
                // nothing was to be sent, and nothing is
                None if before == 0 => continue,
                None => (0, 0),
            };
            i.training = Some((forward, backward));
            i.bytes = forward + backward;
            i.exchange.direction = Flow::Both;
            i.if_reversed = None;
            if i.bytes != before {
                // the power is in proportion to the bytes, and so is the time on every network
                i.power_w = if before == 0 { Ratio::ZERO } else { i.power_w.checked_mul(ratio(i.bytes as u128, before as u128)).ok_or_else(wide)? };
                i.transfer_s = Ratio::ZERO;
                for id in &i.networks {
                    let capacity = self.networks.iter().find(|n| n.id == *id).map_or(1, |n| n.capacity_bps.max(1));
                    i.transfer_s = i.transfer_s.checked_add(ratio(i.bytes as u128 * 8, capacity as u128)).ok_or_else(wide)?;
                }
            }
        }
        // the traffic and the networks' load: the sums over the interfaces. Every unit is updated once a step
        self.traffic.total.interface = Ratio::ZERO;
        self.traffic.networks.iter_mut().for_each(|(_, row)| row.interface = Ratio::ZERO);
        for i in &self.interfaces {
            let per_second = Ratio::from_int(i.training.map_or(0, |(f, b)| f + b)).checked_mul(i.rate_hz).ok_or_else(wide)?;
            self.traffic.total.interface = self.traffic.total.interface.checked_add(per_second).ok_or_else(wide)?;
            for (_, row) in self.traffic.networks.iter_mut().filter(|(id, _)| i.networks.contains(id)) {
                row.interface = row.interface.checked_add(per_second).ok_or_else(wide)?;
            }
        }
        for net in &mut self.networks {
            let Some((_, row)) = self.traffic.networks.iter().find(|(id, _)| *id == net.id) else { continue };
            net.load_bps = row.load_bps().ok_or_else(wide)?;
        }
        Ok(())
    }

    /// The exchange table with every one-way interface switched to both ways (REQ-FLOW-3): besides the planned
    /// flows, each unit that reads across a one-way interface sends its own value back, at the same period. What
    /// a run switches to, at the same step on both sides, when the dependence across an interface turns round.
    pub fn exchange_table_both_ways(&self, demand: &Demand) -> Result<crate::exec::ExchangeTable, SplitError> {
        let mut table = self.exchange_table(demand)?;
        for i in &self.interfaces {
            let Some(r) = &i.if_reversed else { continue };
            table.flows.retain(|f| f.interface != i.id);
            for (from, to, units) in [(i.a, i.b, &r.units_a_to_b), (i.b, i.a, &r.units_b_to_a)] {
                let units: Vec<usize> = units.iter().flat_map(|&(a, b)| a as usize..=b as usize).collect();
                if let Some(&u) = units.iter().find(|&&u| table.part.get(u) != Some(&from)) {
                    return Err(SplitError::plan_invalid("REQ-FLOW-3", format!("interfaces[{}].exchange.if_reversed", i.id), format!("unit {u} is not of part {from}, which is to send it")));
                }
                if !units.is_empty() {
                    table.flows.push(crate::exec::Flow { interface: i.id, from, to, units, period_steps: i.exchange.period_steps, phase_steps: 0 });
                }
            }
        }
        table.flows.sort_by_key(|f| (f.from, f.to));
        Ok(table)
    }
}
