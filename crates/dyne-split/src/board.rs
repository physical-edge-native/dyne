//! Each board's configuration for `node-esp32` from a split plan, and the checksum each board should report
//! (issue #340, the hardware day).
//!
//! The boards run `split-actor` (its keys are `dyne_wire::abi::split`). For each device of a [`Split`],
//! [`board_configs`] writes the JSON configuration that `node-esp32`'s wire-v2 path reads from `dyne/cfg/<id>`
//! (the same layout as `scripts/wave2d_expected.py`'s `node_cfg`): the plan as run-encoded `dyne_cfg` pairs, one
//! interface face and one `ifaces` entry per neighbouring device, and the peers' addresses. It also runs the plan
//! with [`crate::exec::run`] and gives the CRC-32 each board must report when the run is done (the firmware's
//! `state_crc`: CRC-32 of the little-endian bytes of `dyne_get(0..len)`, the device's own vertices in increasing
//! order).
//!
//! The firmware's limits are checked: at most 4 neighbouring devices, at most 170 values per link (one 1436-byte
//! datagram), a configuration of at most 4096 bytes (one MQTT message), and at most [`MAX_OWN`] vertices per
//! device (split-actor's `OWN_MAX`, issue #423).
//!
//! **Memory on a board** (issue #423). `split-actor` holds its whole state in fixed arrays: a board's share of the
//! field lives inside them, so it costs no memory beyond the solver's own linear memory ([`Build::memory`]), and the
//! share is limited by vertex count instead ([`Build::max_own`]). [`board_memory`] turns a board's free
//! memory into the [`crate::Device::memory`] that makes dyne-split's memory check ([`crate::check`],
//! [`crate::Violation::Memory`]) say exactly that: a board too small for the solver holds nothing, any other holds
//! at most [`MAX_OWN`] vertices. A plan that would not fit is then refused on the PC instead of failing on a board.

use std::collections::BTreeMap;
use std::format;
use std::string::String;
use std::vec::Vec;

use dyne_wire::abi::split::*;

use crate::build::{grid, Stencil};
use crate::exec::{run, VertexModel};
use crate::{Problem, Split, Vertex};

/// The heat model of `split-actor` ([`MODEL_HEAT_GRID`]), also as a [`VertexModel`] for the expected result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatGrid {
    pub nx: usize,
    pub ny: usize,
    /// `r = α·dt/h²`
    pub r: f64,
    /// The hot box `[i0, i1, j0, j1]` (ends exclusive).
    pub hot: [usize; 4],
    pub t_hot: f64,
    pub t_cold: f64,
}

impl HeatGrid {
    /// The problem graph: the grid with the five-point stencil.
    pub fn problem(&self) -> Problem {
        grid([self.nx, self.ny], Stencil::Axis, Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None })
    }
}

impl VertexModel for HeatGrid {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        let (i, j) = (v % self.nx, v / self.nx);
        let [i0, i1, j0, j1] = self.hot;
        if i >= i0 && i < i1 && j >= j0 && j < j1 {
            self.t_hot
        } else {
            self.t_cold
        }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let (nx, ny) = (self.nx, self.ny);
        let (i, j) = (v % nx, v / nx);
        if i == 0 || j == 0 || i == nx - 1 || j == ny - 1 {
            return *u;
        }
        let u = *u;
        u + self.r * ((input(v - 1) - 2.0 * u + input(v + 1)) + (input(v - nx) - 2.0 * u + input(v + nx)))
    }
}

/// The wave model of `split-actor` ([`MODEL_WAVE_GRID`], issue #411), also as a [`VertexModel`] for the expected
/// result: the 2D wave equation on an `nx × ny` grid with fixed (zero) outer edge, leapfrog in time, a Gaussian bump
/// at rest as the initial condition. The state of a point is `(u^n, u^{n-1})`; the same arithmetic as the actor and
/// as dyne-native's `Wave2dPatch`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveGrid {
    pub nx: usize,
    pub ny: usize,
    /// `ν² = (c·dt/h)²`
    pub nu2: f64,
    /// Grid spacing (the bump's coordinates are `i·h`, `j·h`).
    pub h: f64,
    /// The initial bump: centre `x0`, `y0`, width `sigma` and amplitude.
    pub gauss: [f64; 4],
}

impl WaveGrid {
    /// The problem graph: the grid with the five-point stencil.
    pub fn problem(&self) -> Problem {
        grid([self.nx, self.ny], Stencil::Axis, Vertex { ops: 10.0, memory: 24, out_bytes: 8, raw_owner: None })
    }

    fn edge(&self, v: usize) -> bool {
        let (i, j) = (v % self.nx, v / self.nx);
        i == 0 || j == 0 || i == self.nx - 1 || j == self.ny - 1
    }
}

impl VertexModel for WaveGrid {
    type State = (f64, f64);
    fn init(&self, v: usize) -> (f64, f64) {
        if self.edge(v) {
            return (0.0, 0.0);
        }
        let (i, j) = (v % self.nx, v / self.nx);
        let (x, y) = ((i as f64) * self.h, (j as f64) * self.h);
        let [x0, y0, sigma, amp] = self.gauss;
        let (dx, dy) = (x - x0, y - y0);
        (amp * libm::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)), 0.0)
    }
    fn value(&self, _v: usize, s: &(f64, f64)) -> f64 {
        s.0
    }
    fn update(&self, v: usize, step: u64, own: &(f64, f64), input: &dyn Fn(usize) -> f64) -> (f64, f64) {
        if self.edge(v) {
            return (0.0, own.0);
        }
        let nx = self.nx;
        let u = own.0;
        let lap = (input(v - 1) - 2.0 * u + input(v + 1)) + (input(v - nx) - 2.0 * u + input(v + nx));
        let new = if step == 0 { u + (0.5 * self.nu2) * lap } else { 2.0 * u - own.1 + self.nu2 * lap };
        (new, u)
    }
}

/// How floating-point values travel in a configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Floats {
    /// As the two 32-bit halves of their bits (`CFG_BITS_HI`, `CFG_EXACT + key`): integers only, read exactly by
    /// any JSON reader (the default; decided 2026-12-13, #340).
    #[default]
    Exact,
    /// As decimal numbers in the shortest form that reads back exactly: readable, but the board's reader must round
    /// correctly.
    Decimal,
}

/// A model value: an integer (exact as a decimal) or a float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Val {
    Int(u64),
    Float(f64),
}

/// The JSON pairs of `vals` in the chosen form.
pub(crate) fn pairs(vals: &[(u32, Val)], floats: Floats) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    let mut hi: Option<u64> = None;
    for &(k, v) in vals {
        match (v, floats) {
            (Val::Int(i), _) => out.push((k, format!("{i}"))),
            (Val::Float(x), Floats::Decimal) => out.push((k, format!("{x:?}"))),
            (Val::Float(x), Floats::Exact) => {
                let (h, l) = (x.to_bits() >> 32, x.to_bits() & 0xFFFF_FFFF);
                if hi != Some(h) {
                    out.push((CFG_BITS_HI, format!("{h}")));
                    hi = Some(h);
                }
                out.push((CFG_EXACT + k, format!("{l}")));
            }
        }
    }
    out
}

/// One board's configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardConfig {
    /// The device's index in the plan (`node.idx` in the configuration).
    pub idx: usize,
    /// The JSON configuration for `dyne/cfg/<id>`.
    pub json: String,
    /// The CRC-32 the board must report when the run is done.
    pub expected_crc32: u32,
    /// The device's vertices, increasing.
    pub own: Vec<usize>,
    /// Its neighbouring devices, in face order: (link id, neighbour's index).
    pub links: Vec<(u32, usize)>,
    /// The configuration pairs as the numbers the board passes to `dyne_cfg`, in order (the `cfg` array of the
    /// JSON); used to run the configuration on simulated boards ([`crate::boards_sim`], issue #405).
    pub cfg: Vec<(u32, f64)>,
}

/// A plan the firmware cannot carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoardError {
    /// Device `device` has `neighbours` neighbouring devices (at most `most`).
    TooManyNeighbours { device: usize, neighbours: usize, most: usize },
    /// A link of device `device` carries `values` values (at most 170).
    LinkTooLong { device: usize, values: usize },
    /// The configuration of device `device` is `bytes` bytes (at most 4096).
    ConfigTooLarge { device: usize, bytes: usize },
    /// `peers` does not give one address per device.
    Peers,
    /// Device `device` runs `vertices` vertices (at most [`MAX_OWN`], [`MAX_OWN_NETWORK`] for the network).
    TooManyVertices { device: usize, vertices: usize },
}

impl core::fmt::Display for BoardError {
    /// A readable reason (issue #445), for example "board 3 would exchange with 6 boards; node-esp32 allows at most 4".
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            BoardError::TooManyNeighbours { device, neighbours, most } => write!(
                f,
                "board {device} would exchange with {neighbours} boards; node-esp32 allows at most {most} \
                 (split with fewer neighbours, for example multilevel with max_neighbours: Some({most}))"
            ),
            BoardError::LinkTooLong { device, values } => write!(
                f,
                "a link of board {device} carries {values} values; one datagram carries at most {MAX_LINK_VALUES}"
            ),
            BoardError::ConfigTooLarge { device, bytes } => write!(
                f,
                "the configuration of board {device} is {bytes} bytes; one MQTT message carries at most {MAX_CONFIG_BYTES}"
            ),
            BoardError::Peers => write!(f, "the peers do not give one address per board"),
            BoardError::TooManyVertices { device, vertices } => {
                write!(f, "board {device} would run {vertices} vertices, more than the solver build holds")
            }
        }
    }
}

/// The most devices one device of `split` exchanges values with (issue #451): what [`MAX_LINKS`] limits.
pub fn most_neighbours(problem: &Problem, split: &Split) -> usize {
    let nd = split.device.iter().copied().max().map_or(0, |m| m + 1);
    let mut nb = std::vec![std::collections::BTreeSet::new(); nd];
    for (to, ins) in problem.inputs.iter().enumerate() {
        for &from in ins {
            let (a, b) = (split.device[from], split.device[to]);
            if a != b {
                nb[a].insert(b);
                nb[b].insert(a);
            }
        }
    }
    nb.iter().map(|x| x.len()).max().unwrap_or(0)
}

/// Most neighbouring devices of a board (`V2_MAX_IFACES` in `node-esp32`).
///
/// This is the limit of the configurations this module writes, whose faces have names of directions. A part's own file
/// ([`crate::part_module`]) may have up to [`MAX_PART_LINKS`].
pub const MAX_LINKS: usize = 4;
/// Most neighbouring devices of a part with a file of its own, the global model's device among them (issue #594): for a solver
/// that exports `dyne_max_links`, as those inside this library do.
pub const MAX_PART_LINKS: usize = dyne_wire::abi::field2d::LINKS_MAX;
/// Most values per link: one datagram of at most 1436 bytes.
pub const MAX_LINK_VALUES: usize = 170;
/// Most bytes of a configuration: one MQTT message of `node-esp32`.
pub const MAX_CONFIG_BYTES: usize = 4096;
/// Most vertices one board runs in `split-actor`'s build for heat and waves: its `OWN_MAX` (its fixed arrays are
/// this long).
pub const MAX_OWN: usize = 2048;
/// Most vertices one board runs in the build with the network (issue #437: its `OWN_MAX` there).
pub const MAX_OWN_NETWORK: usize = 256;
/// Linear memory of `split-actor`'s device build for heat and waves (8 KiB stack): 2 pages of 64 KiB. CI step 44
/// checks the page count (issue #421). The runtime that loads it on a board needs more on top; that is not counted.
pub const FIELDS_BUILD_MEMORY: u64 = 2 << 16;
/// Linear memory of `split-actor`'s device build with the network (`--features mlp`, 8 KiB stack): 2 pages (4 before
/// issue #430 read the built-in model in place, 3 before #437 sized its arrays to the network).
pub const NETWORK_BUILD_MEMORY: u64 = 2 << 16;

/// The two device builds of `split-actor` (issue #437).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Build {
    /// Heat and waves (the default build).
    Fields,
    /// The built-in network (`--features mlp`).
    Network,
}

impl Build {
    /// Its linear memory: [`FIELDS_BUILD_MEMORY`] or [`NETWORK_BUILD_MEMORY`].
    pub fn memory(self) -> u64 {
        match self {
            Build::Fields => FIELDS_BUILD_MEMORY,
            Build::Network => NETWORK_BUILD_MEMORY,
        }
    }
    /// The most vertices one board runs: [`MAX_OWN`] or [`MAX_OWN_NETWORK`].
    pub fn max_own(self) -> usize {
        match self {
            Build::Fields => MAX_OWN,
            Build::Network => MAX_OWN_NETWORK,
        }
    }
}

/// The [`crate::Device::memory`] of a board that has `free` bytes for the solver, running `build`, for `problem`:
/// 0 if the build does not fit (any share is refused), else room for [`Build::max_own`] vertices of the problem's
/// largest declared memory (a network's vertices declare their weights, so they differ). The vertex limit itself is
/// enforced by [`board_configs`] and [`mlp_board_configs`]. Issues #423, #437, #441.
pub fn board_memory(free: u64, build: Build, problem: &Problem) -> u64 {
    if free < build.memory() {
        0
    } else {
        build.max_own() as u64 * problem.vertices.iter().map(|v| v.memory).max().unwrap_or(0)
    }
}

/// Consecutive runs of an increasing list, each as `length · 2^24 + first`.
fn runs(xs: &[usize]) -> Vec<u64> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < xs.len() {
        let mut j = i + 1;
        while j < xs.len() && xs[j] == xs[j - 1] + 1 {
            j += 1;
        }
        out.push((j - i) as u64 * RUN_SCALE as u64 + xs[i] as u64);
        i = j;
    }
    out
}

/// CRC-32 (IEEE 802.3) of the little-endian bytes of `values`, as the firmware reports it.
pub fn crc32(values: &[f64]) -> u32 {
    let mut c: u32 = 0xFFFF_FFFF;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            c ^= b as u32;
            for _ in 0..8 {
                let m = (c & 1).wrapping_neg();
                c = (c >> 1) ^ (0xEDB8_8320 & m);
            }
        }
    }
    !c
}

/// Each board's configuration for running `heat` split by `split` for `steps` steps. `peers[d]` is device `d`'s
/// `ip:port`; `gen` is the configuration generation the boards echo in their acknowledgement; `floats` how the
/// model's floating-point values travel ([`Floats::Exact`] unless the configuration is to be read by people).
pub fn board_configs(
    heat: &HeatGrid,
    split: &Split,
    steps: u64,
    peers: &[String],
    gen: u64,
    floats: Floats,
) -> Result<Vec<BoardConfig>, BoardError> {
    let p = heat.problem();
    let values = run(&p, split, heat, steps).expect("the plan runs").values;
    configs(&p, split, steps, &values, &|_, _| pairs(&vec_cfg(heat), floats), peers, gen, MAX_OWN, MAX_CONFIG_BYTES)
}

/// Each board's configuration for running `wave` split by `split` for `steps` steps (as [`board_configs`] for heat;
/// issue #411).
pub fn wave_board_configs(
    wave: &WaveGrid,
    split: &Split,
    steps: u64,
    peers: &[String],
    gen: u64,
    floats: Floats,
) -> Result<Vec<BoardConfig>, BoardError> {
    let p = wave.problem();
    let values = run(&p, split, wave, steps).expect("the plan runs").values;
    let vals = Vec::from([
        (CFG_MODEL, Val::Int(MODEL_WAVE_GRID as u64)),
        (CFG_NX, Val::Int(wave.nx as u64)),
        (CFG_NY, Val::Int(wave.ny as u64)),
        (CFG_NU2, Val::Float(wave.nu2)),
        (CFG_H, Val::Float(wave.h)),
        (CFG_GAUSS_X0, Val::Float(wave.gauss[0])),
        (CFG_GAUSS_Y0, Val::Float(wave.gauss[1])),
        (CFG_GAUSS_SIGMA, Val::Float(wave.gauss[2])),
        (CFG_GAUSS_AMP, Val::Float(wave.gauss[3])),
    ]);
    configs(&p, split, steps, &values, &|_, _| pairs(&vals, floats), peers, gen, MAX_OWN, MAX_CONFIG_BYTES)
}

/// The shared part: links, plan lists, faces, the JSON and the firmware's limits, for any model. `model_cfg(d, own)`
/// gives device `d`'s model pairs (before the plan lists); `values` are every vertex's values after `steps` steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn configs(
    p: &Problem,
    split: &Split,
    steps: u64,
    values: &[f64],
    model_cfg: &dyn Fn(usize, &[usize]) -> Vec<(u32, String)>,
    peers: &[String],
    gen: u64,
    max_own: usize,
    max_json: usize,
) -> Result<Vec<BoardConfig>, BoardError> {
    let nd = split.device.iter().copied().max().map_or(0, |m| m + 1);
    if peers.len() != nd {
        return Err(BoardError::Peers);
    }
    // needs[(from, to)]: vertices of device `from` that device `to` needs, increasing
    let mut needs: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (to, ins) in p.inputs.iter().enumerate() {
        for &from in ins {
            let (df, dt) = (split.device[from], split.device[to]);
            if df != dt {
                needs.entry((df, dt)).or_default().push(from);
            }
        }
    }
    for vs in needs.values_mut() {
        vs.sort_unstable();
        vs.dedup();
    }
    // one link id per unordered pair of neighbouring devices, numbered in pair order
    let mut link_id: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for &(a, b) in needs.keys() {
        let n = link_id.len() as u32;
        link_id.entry((a.min(b), a.max(b))).or_insert(n);
    }
    let mut out = Vec::with_capacity(nd);
    for d in 0..nd {
        let own: Vec<usize> = (0..p.len()).filter(|&v| split.device[v] == d).collect();
        if own.len() > max_own {
            return Err(BoardError::TooManyVertices { device: d, vertices: own.len() });
        }
        let links: Vec<(u32, usize, Vec<usize>, Vec<usize>)> = link_id
            .iter()
            .filter(|((a, b), _)| *a == d || *b == d)
            .map(|(&(a, b), &id)| {
                let e = if a == d { b } else { a };
                let send = needs.get(&(d, e)).cloned().unwrap_or_default();
                let recv = needs.get(&(e, d)).cloned().unwrap_or_default();
                (id, e, send, recv)
            })
            .collect();
        // (a configuration without a limit on its length is that of a part's file)
        let most = if max_json == usize::MAX { MAX_PART_LINKS } else { MAX_LINKS };
        if links.len() > most {
            return Err(BoardError::TooManyNeighbours { device: d, neighbours: links.len(), most });
        }
        if let Some(n) = links.iter().map(|l| l.2.len().max(l.3.len())).find(|&n| n > MAX_LINK_VALUES) {
            return Err(BoardError::LinkTooLong { device: d, values: n });
        }
        let mut cfg: Vec<(u32, String)> = model_cfg(d, &own);
        if max_json != usize::MAX {
            // the lists of a run before this one (issue #687); for a part's file the firmware says so itself
            cfg.insert(0, (CFG_CLEAR, "0".into()));
        }
        cfg.extend(runs(&own).into_iter().map(|r| (CFG_OWN_RUN, format!("{r}"))));
        for (face, (_, _, send, recv)) in links.iter().enumerate() {
            cfg.extend(runs(send).into_iter().map(|r| (CFG_SEND_RUN + face as u32, format!("{r}"))));
            cfg.extend(runs(recv).into_iter().map(|r| (CFG_RECV_RUN + face as u32, format!("{r}"))));
        }
        let names = ["w", "e", "s", "n"];
        let faces: Vec<String> = (0..4)
            .map(|f| match links.get(f) {
                Some((id, ..)) => format!("{{\"face\":\"{}\",\"key\":\"interface\",\"iface\":{id}}}", names[f]),
                None => format!("{{\"face\":\"{}\",\"key\":\"zero_grad\"}}", names[f]),
            })
            .collect();
        let cfg_json: Vec<String> = cfg.iter().map(|(k, v)| format!("[{k},{v}]")).collect();
        let ifaces: Vec<String> =
            links.iter().map(|(id, e, ..)| format!("{{\"id\":{id},\"peer\":\"{}\"}}", peers[*e])).collect();
        let json = format!(
            "{{\"gen\":{gen},\"cluster\":{{\"steps\":{steps},\"alpha\":1.0,\"dt\":1.0,\"step_period_ms\":0}},\
             \"node\":{{\"idx\":{d}}},\
             \"field2d\":{{\"nx\":1,\"ny\":1,\"ix0\":0,\"iy0\":0,\"h\":1.0,\"faces\":[{}],\"cfg\":[{}]}},\
             \"ifaces\":[{}],\"mode\":{{\"field_every\":100,\"rt_every\":100}}}}",
            faces.join(","),
            cfg_json.join(","),
            ifaces.join(",")
        );
        if json.len() > max_json {
            return Err(BoardError::ConfigTooLarge { device: d, bytes: json.len() });
        }
        let mine: Vec<f64> = own.iter().map(|&v| values[v]).collect();
        let cfg_numbers = cfg.iter().map(|(k, v)| (*k, v.parse::<f64>().expect("a configuration value is a number"))).collect();
        out.push(BoardConfig {
            cfg: cfg_numbers,
            idx: d,
            json,
            expected_crc32: crc32(&mine),
            own,
            links: links.iter().map(|(id, e, ..)| (*id, *e)).collect(),
        });
    }
    Ok(out)
}

/// The model's configuration values.
fn vec_cfg(heat: &HeatGrid) -> Vec<(u32, Val)> {
    Vec::from([
        (CFG_MODEL, Val::Int(MODEL_HEAT_GRID as u64)),
        (CFG_NX, Val::Int(heat.nx as u64)),
        (CFG_NY, Val::Int(heat.ny as u64)),
        (CFG_R, Val::Float(heat.r)),
        (CFG_HOT_I0, Val::Int(heat.hot[0] as u64)),
        (CFG_HOT_I1, Val::Int(heat.hot[1] as u64)),
        (CFG_HOT_J0, Val::Int(heat.hot[2] as u64)),
        (CFG_HOT_J1, Val::Int(heat.hot[3] as u64)),
        (CFG_T_HOT, Val::Float(heat.t_hot)),
        (CFG_T_COLD, Val::Float(heat.t_cold)),
    ])
}

/// A network for the boards: `mlp-core`'s `.dynm` model (the one built into `split-actor`'s `mlp` build) and the
/// inputs.
pub struct MlpNet {
    net: std::boxed::Box<mlp_core::Mlp>,
    /// Layer widths: the inputs, then each layer's outputs.
    pub widths: Vec<usize>,
    /// First vertex of each layer and the number of vertices (as `crate::build::mlp_offsets`).
    off: Vec<usize>,
    pub inputs: Vec<f64>,
}

impl MlpNet {
    /// Reads a `.dynm` model; `inputs` must have the model's input width.
    pub fn new(dynm: &[u8], inputs: Vec<f64>) -> Option<MlpNet> {
        let mut net = std::boxed::Box::new(mlp_core::new_mlp());
        if dynm.len() > net.load_buf_mut().len() {
            return None;
        }
        net.load_buf_mut()[..dynm.len()].copy_from_slice(dynm);
        if net.model_load(dynm.len()) != mlp_core::LOAD_OK || inputs.len() != net.n_in() {
            return None;
        }
        let mut widths = Vec::from([net.n_in()]);
        widths.extend((0..net.n_layers()).map(|l| net.layer(l).n_out));
        let off = crate::build::mlp_offsets(&widths);
        Some(MlpNet { net, widths, off, inputs })
    }

    /// The problem graph of the network (`crate::build::mlp`).
    pub fn problem(&self) -> Problem {
        crate::build::mlp(&self.widths)
    }
}

impl VertexModel for MlpNet {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        if v < self.widths[0] {
            self.inputs[v]
        } else {
            0.0
        }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    /// The same operations, in the same order, as `split-actor`'s `mlp` model and `mlp_core::Mlp::eval_point`.
    fn update(&self, v: usize, _step: u64, own: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let o = &self.off;
        if v < o[1] {
            return *own;
        }
        let layers = self.widths.len() - 1;
        let l = (1..=layers).rev().find(|&l| v >= o[l]).unwrap_or(1);
        let m = &self.net;
        let ly = m.layer(l - 1);
        let j = v - o[l];
        let w_row = ly.w_off + j * ly.n_in;
        let mut acc = 0.0f64;
        for i in 0..ly.n_in {
            acc += m.param(w_row + i) * input(o[l - 1] + i);
        }
        acc += m.param(ly.w_off + ly.n_in * ly.n_out + j);
        let y = mlp_core::activate(ly.act, acc);
        match m.clip() {
            Some((lo, hi)) if l == layers => mlp_core::clip_value(y, lo, hi),
            _ => y,
        }
    }
}

/// Each board's configuration for running `net` split by `split` on `split-actor`'s `mlp` build (which must be
/// built with the same model), and the CRC-32 each board must report. The run takes as many steps as the network
/// has layers; each device that holds inputs receives their values.
pub fn mlp_board_configs(
    net: &MlpNet,
    split: &Split,
    peers: &[String],
    gen: u64,
    floats: Floats,
) -> Result<Vec<BoardConfig>, BoardError> {
    let p = net.problem();
    let steps = (net.widths.len() - 1) as u64;
    let values = run(&p, split, net, steps).expect("the plan runs").values;
    let n_in = net.widths[0];
    let model_cfg = |_d: usize, own: &[usize]| -> Vec<(u32, String)> {
        let mut c = Vec::from([(CFG_MODEL, Val::Int(MODEL_MLP as u64))]);
        c.extend(own.iter().filter(|&&v| v < n_in).map(|&v| (CFG_INPUT + v as u32, Val::Float(net.inputs[v]))));
        pairs(&c, floats)
    };
    configs(&p, split, steps, &values, &model_cfg, peers, gen, MAX_OWN_NETWORK, MAX_CONFIG_BYTES)
}

/// A model the boards' `split-actor` can run (issue #413): its board configurations for a split, and the number of
/// steps a run takes. Implemented for [`HeatGrid`], [`WaveGrid`] and [`MlpNet`].
pub trait BoardModel: VertexModel {
    /// Each board's configuration and expected checksum for running the model split by `split` for `steps` steps.
    fn board_configs(&self, split: &Split, steps: u64, peers: &[String], gen: u64, floats: Floats) -> Result<Vec<BoardConfig>, BoardError>;
    /// The steps a run takes when `requested` are asked for: the grids take what is asked, the network one per layer.
    fn steps(&self, requested: u64) -> u64 {
        requested
    }
}

impl BoardModel for HeatGrid {
    fn board_configs(&self, split: &Split, steps: u64, peers: &[String], gen: u64, floats: Floats) -> Result<Vec<BoardConfig>, BoardError> {
        board_configs(self, split, steps, peers, gen, floats)
    }
}

impl BoardModel for WaveGrid {
    fn board_configs(&self, split: &Split, steps: u64, peers: &[String], gen: u64, floats: Floats) -> Result<Vec<BoardConfig>, BoardError> {
        wave_board_configs(self, split, steps, peers, gen, floats)
    }
}

impl BoardModel for MlpNet {
    fn board_configs(&self, split: &Split, _steps: u64, peers: &[String], gen: u64, floats: Floats) -> Result<Vec<BoardConfig>, BoardError> {
        mlp_board_configs(self, split, peers, gen, floats)
    }
    fn steps(&self, _requested: u64) -> u64 {
        (self.widths.len() - 1) as u64
    }
}

/// The configurations with their expected checksums taken from `values`, every vertex's value at the end of a run
/// (issue #417): for a run with devices leaving and rejoining, `values` come from [`crate::exec::run_schedule`].
pub fn expected_from(configs: &[BoardConfig], values: &[f64]) -> Vec<BoardConfig> {
    configs
        .iter()
        .map(|c| {
            let mine: Vec<f64> = c.own.iter().map(|&v| values[v]).collect();
            BoardConfig { expected_crc32: crc32(&mine), ..c.clone() }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{check, Device, Devices, Violation};

    fn boards(n: usize, memory: u64) -> Devices {
        let b = Device { ops_per_s: 1e7, memory, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
        let mut links = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                links.push(crate::Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        Devices { devices: std::vec![b; n], links }
    }

    /// issue #423: a board without room for the solver holds nothing; one with room holds at most MAX_OWN vertices.
    #[test]
    fn board_memory_refuses_what_the_boards_cannot_hold() {
        let heat = HeatGrid { nx: 64, ny: 64, r: 0.2, hot: [20, 40, 20, 40], t_hot: 100.0, t_cold: 20.0 };
        let p = heat.problem();
        let vm = p.vertices[0].memory;
        let halves = Split { device: (0..p.len()).map(|v| v / (p.len() / 2)).collect() }; // 2048 each
        let thirds = Split { device: (0..p.len()).map(|v| (v * 3 / p.len()).min(2)).collect() };
        let one = Split { device: std::vec![0; p.len()] }; // 4096
        // the placeholder budget of split_on_small_ram: 25% of 520 KiB
        let peers = |n: usize| (0..n).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect::<Vec<_>>();
        let ok = board_memory(520 * 1024 / 4, Build::Fields, &p);
        assert!(check(&p, &boards(2, ok), &halves, f64::INFINITY).is_empty());
        assert!(check(&p, &boards(3, ok), &thirds, f64::INFINITY).is_empty());
        assert!(matches!(check(&p, &boards(1, ok), &one, f64::INFINITY)[..], [Violation::Memory { device: 0, .. }]));
        // a board below the build's memory holds nothing: every share is refused
        let none = board_memory(100 * 1024, Build::Fields, &p);
        assert_eq!(none, 0);
        assert_eq!(check(&p, &boards(2, none), &halves, f64::INFINITY).len(), 2);
        // issue #437: the network build fits the placeholder budget too, for at most 256 vertices per board
        assert_eq!(board_memory(520 * 1024 / 4, Build::Network, &p), 256 * vm);
        // and the plan writer refuses a network board over MAX_OWN_NETWORK: a 250-20 network (270 vertices)
        let (n_in, n_out) = (250usize, 20usize);
        let mut m = Vec::new();
        m.extend_from_slice(&mlp_core::MAGIC);
        m.extend_from_slice(&mlp_core::VERSION.to_le_bytes());
        m.extend_from_slice(&0u16.to_le_bytes());
        for x in [n_in as u32, 1, (n_in * n_out + n_out) as u32, 0, mlp_core::OP_DENSE, n_in as u32, n_out as u32, mlp_core::ACT_NONE] {
            m.extend_from_slice(&x.to_le_bytes());
        }
        for k in 0..n_in * n_out + n_out {
            m.extend_from_slice(&((k % 7) as f64 * 0.01).to_le_bytes());
        }
        let net = MlpNet::new(&m, std::vec![0.0; n_in]).expect("a valid model");
        let all = Split { device: std::vec![0; n_in + n_out] };
        assert_eq!(
            mlp_board_configs(&net, &all, &peers(1), 1, Floats::Exact).err(),
            Some(BoardError::TooManyVertices { device: 0, vertices: 270 })
        );
        let two = Split { device: (0..n_in + n_out).map(|v| usize::from(v >= 135)).collect() };
        let r = mlp_board_configs(&net, &two, &peers(2), 1, Floats::Exact);
        assert!(r.is_ok(), "{:?}", r.err());
        // issue #441: the network's first vertex (an input) declares far less memory than a neuron with its
        // weights. Room for 256 of the first vertex refused every split; board_memory now uses the largest vertex
        let np = net.problem();
        assert!(np.vertices[0].memory < np.vertices.iter().map(|v| v.memory).max().unwrap());
        let small = 256 * np.vertices[0].memory;
        assert!(!check(&np, &boards(2, small), &two, f64::INFINITY).is_empty(), "the old call refuses this split");
        let mem = board_memory(520 * 1024 / 4, Build::Network, &np);
        assert!(check(&np, &boards(2, mem), &two, f64::INFINITY).is_empty());
        // the plan writer refuses the same share
        assert!(board_configs(&heat, &halves, 1, &peers(2), 1, Floats::Exact).is_ok());
        assert_eq!(
            board_configs(&heat, &one, 1, &peers(1), 1, Floats::Exact).err(),
            Some(BoardError::TooManyVertices { device: 0, vertices: 4096 })
        );
        // issue #445: a split with too many neighbouring boards is refused with a readable reason
        // 8x8 blocks of the 64x64 grid on 9 boards, board 0 bordering 8 others
        let blocks = Split { device: (0..p.len()).map(|v| ((v % 64 / 8) * 5 + (v / 64 / 8) * (v / 64 / 8) * 2) % 9).collect() };
        let e = board_configs(&heat, &blocks, 1, &peers(9), 1, Floats::Exact).err().expect("refused");
        assert!(matches!(e, BoardError::TooManyNeighbours { .. }), "{e:?}");
        assert!(format!("{e}").contains("node-esp32 allows at most 4"), "{e}");
    }
}
