//! The small models of a converted model on microcontrollers, and the global model on a larger device (issue #574).
//!
//! [`BoardModels::new`] takes a converted model ([`Loaded`]) and an input and makes, for every part, a file for the firmware
//! `node-esp32`: the solver `crates/sn-actor` with the part's weights, places, neighbours and input in the section that
//! parts of a physics problem have too ([`crate::part_module`]). The firmware leaves that section in flash and the solver
//! keeps in RAM what a step reads. The firmware itself is unchanged.
//!
//! The global model has no file. It runs on a larger device that takes part in the boards' run with the same messages
//! ([`BoardModels::global_node`], [`crate::peer`]). A small model that the plan puts on a larger device runs its file there
//! ([`BoardModels::part_node`]).
//!
//! **One use of the model** is `rounds + 1` exchanges: first the border values and the summaries, then the corrections,
//! then the border values of every further round. Every message is there in every exchange, if need be empty, because a
//! board steps when it has one on each link. Values travel as `f64`, 8 bytes each, also those of an `f32` model, where the
//! plan counts 4.
//!
//! **Limits**: a board has nine links, so a small model beside the global model has at most eight neighbours; 170 values on a
//! link and 680 on all links together; weights, lists and values within 1 MiB. The input is in the part's file; a run can
//! give the boards new input at every use instead ([`crate::sn::feed`]). Not
//! covered: models converted with their weights kept (`--convert-mode inherit`) and the parts of a body (`--limbs-file`).
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::format;
use std::string::String;
use std::vec;
use std::vec::Vec;

use dyne_wire::abi::field2d::{BC_INTERFACE, INBOX_OK, STEP_OK};
use dyne_wire::abi::small_model::*;
use dyne_wire::abi::split::{CFG_MODEL, CFG_SUBSTEPS};

use crate::board::{pairs, BoardConfig, Floats, Val};
use crate::boards_sim::{one_board, Board, BoardsError};
use crate::error::{SplitError, SplitResult};
use crate::num::Format;
use crate::part_module::{module_with, read_part_module, small_model_solvers, PartModule};
use crate::peer::{framed, unframed, Node};
use crate::sn::model::{GlobalModel, LinearWeights, Model, NetWeights, Weights};
use crate::sn::run::Loaded;

/// Most links of a board and most values on one.
use crate::board::{MAX_PART_LINKS, MAX_LINK_VALUES};

/// The small models of a converted model as files for boards, and what the global model's device needs.
#[derive(Clone, Debug)]
pub struct BoardModels {
    /// One file per part, in order.
    pub modules: Vec<PartModule>,
    /// Calls of `dyne_step` in one use of the model.
    pub calls: u64,
    /// The link of every part the global model reaches: `(link, part)`, in the parts' order.
    pub global_links: Vec<(u32, usize)>,
    /// The number the global model has in the parts' files: the one after the last part's.
    pub global_part: usize,
    /// The global model as it starts
    pub(crate) global: Option<GlobalNode>,
}

fn no(why: String) -> SplitError {
    SplitError::mode_unsupported("exact", format!("the small models cannot run on microcontrollers: {why}"))
}

/// The lists of one part's configuration, as they are given to the solver.
#[derive(Default)]
pub(crate) struct Lists(pub Vec<(u32, Val)>);

impl Lists {
    /// As the pairs of a part's configuration.
    pub fn pairs(&self) -> Vec<(u32, f64)> {
        pairs(&self.0, Floats::Exact).into_iter().map(|(k, v)| (k, v.parse().expect("a whole number"))).collect()
    }

    pub fn whole(&mut self, list: u32, items: impl IntoIterator<Item = usize>) {
        self.0.push((CFG_LIST, Val::Int(u64::from(list))));
        self.0.extend(items.into_iter().map(|x| (CFG_ITEM, Val::Int(x as u64))));
    }

    pub fn numbers(&mut self, list: u32, items: impl IntoIterator<Item = f64>) {
        self.0.push((CFG_LIST, Val::Int(u64::from(list))));
        self.0.extend(items.into_iter().map(|x| (CFG_ITEM, Val::Float(x))));
    }
}

/// The weights of a part, in the order the solver reads them, and what its places and neighbours say about them.
enum Form<'a> {
    Linear(Vec<&'a LinearWeights>),
    Net(&'a NetWeights),
}

/// What part `p` sends to and receives from every other part: the places, in increasing order.
type Borders = BTreeMap<(usize, usize), Vec<usize>>;

fn borders(model: &Model) -> Borders {
    let mut out: Borders = BTreeMap::new();
    for i in 0..model.len() {
        for &j in &model.neighbors[i] {
            let (from, to) = (model.part_of_place[j], model.part_of_place[i]);
            if from != to {
                out.entry((from, to)).or_default().push(j);
            }
        }
    }
    for places in out.values_mut() {
        places.sort_unstable();
        places.dedup();
    }
    out
}

impl BoardModels {
    /// The files of every part of `loaded` for the input `x`, which is in the original model's order.
    ///
    /// `E_MODE_UNSUPPORTED`, with the part and the reason, for a model beyond the limits above.
    pub fn new(loaded: &Loaded, x: &[f64]) -> SplitResult<BoardModels> {
        let first = &loaded.parts[0];
        let (n, ci) = (first.len(), first.values_in);
        if x.len() != loaded.arrangement.elements_in {
            return Err(SplitError::bad_input("input", format!("{} values for a model of {} inputs", x.len(), loaded.arrangement.elements_in)));
        }
        if let Some(p) = loaded.stopped.iter().position(|&s| s) {
            return Err(no(format!("part {p} has no device")));
        }
        let u: Vec<f64> = loaded.arrangement.input(x).iter().map(|&v| first.format.round(v)).collect();
        let borders = borders(first);
        let lead = u64::from(loaded.global.is_some());
        let calls = u64::from(first.rounds) + lead;
        // one link per pair of neighbours, then one per part the global model reaches
        let mut link: BTreeMap<(usize, usize), u32> = BTreeMap::new();
        for &(a, b) in borders.keys() {
            let next = link.len() as u32;
            link.entry((a.min(b), a.max(b))).or_insert(next);
        }
        let global_part = loaded.parts.len();
        let global_links: Vec<(u32, usize)> = if loaded.global.is_some() { (0..global_part).filter(|&p| loaded.reached[p]).enumerate().map(|(k, p)| ((link.len() + k) as u32, p)).collect() } else { Vec::new() };
        let mut modules = Vec::with_capacity(global_part);
        for (p, model) in loaded.parts.iter().enumerate() {
            let mut links: Vec<(u32, usize)> = link.iter().filter(|((a, b), _)| *a == p || *b == p).map(|(&(a, b), &id)| (id, if a == p { b } else { a })).collect();
            links.extend(global_links.iter().filter(|(_, q)| *q == p).map(|&(id, _)| (id, global_part)));
            if links.len() > MAX_PART_LINKS {
                return Err(no(format!("part {p} has {} neighbours{}, and a board has {MAX_PART_LINKS} links", links.len() - usize::from(loaded.reached[p]), if loaded.reached[p] { " and the global model" } else { "" })));
            }
            let config = config(model, p, &links, global_part, &borders, calls, &u[..n * ci])?;
            modules.push(smallest(&config)?);
        }
        let parts = global_links.len();
        let global = loaded.global.clone().map(|model| GlobalNode::Model(ModelNode { model, format: first.format, links: global_links.iter().map(|l| l.0).collect(), free: u[n * ci..].to_vec(), calls, step: 0, summaries: vec![Vec::new(); parts], corrections: vec![0.0; parts], free_outputs: Vec::new() }));
        Ok(BoardModels { modules, calls, global_links, global_part, global })
    }

    /// The global model as a device of the run; `None` without one.
    pub fn global_node(&self) -> Option<GlobalNode> {
        self.global.clone()
    }

    /// Part `p`'s places, and how many input values each has.
    pub fn input_size(&self, p: usize) -> SplitResult<(usize, usize)> {
        let config = read_part_module(&self.modules[p].bytes)?;
        let mut numbers = config.cfg.iter().skip_while(|c| **c != (CFG_LIST, f64::from(LIST_SHAPE))).skip(1 + SHAPE_VALUES_IN);
        let values = numbers.next().ok_or_else(|| SplitError::bad_input(format!("part {p}"), "its file has no shape"))?.1;
        Ok((config.own.len(), values as usize))
    }

    /// Part `p`'s file run here, as a device of the run.
    pub fn part_node(&self, p: usize) -> SplitResult<PartNode> {
        PartNode::new(&self.modules[p].bytes)
    }

    /// Runs every part and the global model here, `uses` uses of the model, every message delivered once. Returns the
    /// outputs of every part's places and the outputs without a place.
    pub fn run(&self, uses: u64) -> SplitResult<BoardsOutput> {
        self.run_with(uses, &mut |_, _| None, &mut |_, _| {})
    }

    /// [`run`](Self::run) with new input: `input(use, part)` gives the values of the part's places for that use, and `None` lets
    /// the model go on as without. `output(use, values per part)` sees what every use gave.
    pub fn run_with(&self, uses: u64, input: &mut dyn FnMut(u64, usize) -> Option<Vec<f64>>, output: &mut dyn FnMut(u64, &[Vec<f64>])) -> SplitResult<BoardsOutput> {
        let mut parts: Vec<PartNode> = (0..self.modules.len()).map(|p| self.part_node(p)).collect::<SplitResult<_>>()?;
        let mut global = self.global_node();
        let mut bytes = vec![0u64; self.modules.len() + 1];
        for call in 0..uses * self.calls {
            if call % self.calls == 0 {
                for (p, part) in parts.iter_mut().enumerate() {
                    if let Some(x) = input(call / self.calls, p) {
                        part.input(&x)?;
                    }
                }
            }
            let mut nodes: Vec<&mut dyn Node> = parts.iter_mut().map(|p| p as &mut dyn Node).collect();
            nodes.extend(global.as_mut().map(|g| g as &mut dyn Node));
            let mut sent = Vec::new();
            for (k, node) in nodes.iter_mut().enumerate() {
                for (link, m) in node.outbox()? {
                    // (the envelope of a datagram: 36 bytes)
                    bytes[k] += m.len() as u64 + 36;
                    sent.push((k, link, m));
                }
            }
            // the order in which messages arrive is not the order in which they were sent
            for (from, link, m) in sent.into_iter().rev() {
                let to = self.other_end(from, link)?;
                nodes[to].inbox(link, &m)?;
            }
            for node in nodes {
                node.step()?;
            }
            if (call + 1) % self.calls == 0 {
                let values: Vec<Vec<f64>> = parts.iter_mut().map(PartNode::values).collect::<SplitResult<_>>()?;
                output(call / self.calls, &values);
            }
        }
        let instructions = parts.iter().map(|p| p.instructions).collect();
        let values = parts.iter_mut().map(PartNode::values).collect::<SplitResult<_>>()?;
        Ok(BoardsOutput { values, free_outputs: global.map_or_else(Vec::new, |g| g.values().to_vec()), instructions, bytes_sent: bytes })
    }

    fn other_end(&self, from: usize, link: u32) -> SplitResult<usize> {
        let missing = || SplitError::bad_input("links", format!("link {link} of part {from} leads nowhere"));
        if from == self.global_part {
            return self.global_links.iter().find(|l| l.0 == link).map(|l| l.1).ok_or_else(missing);
        }
        read_part_module(&self.modules[from].bytes)?.links.iter().find(|l| l.0 == link).map(|l| l.1).ok_or_else(missing)
    }
}

/// A converted model of a given size with untrained weights, for measuring what such a model costs on boards before there is a
/// trained one: `grid` places of `values` inputs and outputs each, small models of width `width` in `f32`, on `devices`. Its
/// outputs mean nothing; its time and traffic are those of any model of this size.
pub fn untrained(grid: [usize; 2], values: usize, width: usize, devices: &crate::device_map::DeviceMapInput) -> SplitResult<crate::sn::Converted> {
    use crate::sn::{Data, Distribution, LinearModel, Original, Places, Settings};
    let n = grid[0].checked_mul(grid[1]).and_then(|p| p.checked_mul(values)).filter(|&n| n > 0 && width > 0).ok_or_else(|| SplitError::bad_input("size", "places, values and width are at least 1"))?;
    let original = Original::Linear(LinearModel { format: Format::F32, inputs: n, rows: (0..n).map(|i| vec![(i, 0.9)]).collect(), constant: vec![0.0; n] });
    let settings = Settings { direct_conversion: false, metric_threshold: None, allow_unverified: true, max_steps: 1, batch: 1, hidden: width, data: Data::generated(4, 2, Distribution::Uniform), ..Settings::default() };
    crate::sn::convert(&original, &Places::grid([grid[0], grid[1], 1], 1.0)?, devices, &settings)
}

/// What [`BoardModels::run`] gives.
#[derive(Clone, Debug, PartialEq)]
pub struct BoardsOutput {
    /// Per part the output values of its places, in increasing order of the places.
    pub values: Vec<Vec<f64>>,
    pub free_outputs: Vec<f64>,
    /// WebAssembly instructions of every part's steps, all uses together (as `wasmi` counts them).
    pub instructions: Vec<u64>,
    /// Bytes every part sent, and last the global model, with the headers and envelopes of the datagrams.
    pub bytes_sent: Vec<u64>,
}

/// The configuration of part `p`. `links`: its links in the order of the faces.
fn config(model: &Model, p: usize, links: &[(u32, usize)], global_part: usize, borders: &Borders, calls: u64, u: &[f64]) -> SplitResult<BoardConfig> {
    let (ci, co, n) = (model.values_in, model.values_out, model.format);
    let own = model.places_of(p);
    let empty = Vec::new();
    let border = |from: usize, to: usize| borders.get(&(from, to)).unwrap_or(&empty);
    // a slot per place whose values the part holds: its own, then what every link brings
    let mut slot: BTreeMap<usize, usize> = own.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    for &(_, q) in links {
        for &j in border(q, p) {
            let next = slot.len();
            slot.insert(j, next);
        }
        let most = border(q, p).len().max(border(p, q).len()) * ci;
        if most > MAX_LINK_VALUES {
            return Err(no(format!("part {p} exchanges {most} values with part {q}, and a message holds {MAX_LINK_VALUES}")));
        }
    }
    let classical = own.iter().filter(|i| model.classical.contains_key(i)).count();
    let mut form = match model.weights_of(own[0]) {
        Weights::Linear(_) => Form::Linear(Vec::new()),
        Weights::Air(_) => return Err(no(format!("part {p} computes airflow, for which the boards have no small model yet"))),
        Weights::Net(w) => Form::Net(w),
    };
    let (mut places, mut neighbors, mut weights, mut terms) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut known: Vec<[u64; 3]> = Vec::new();
    let (mut set_start, mut term_count) = (Vec::new(), 0usize);
    for &i in &own {
        let mut set = 0;
        let listed = &model.neighbors[i];
        match (&mut form, model.weights_of(i)) {
            (Form::Linear(sets), Weights::Linear(w)) => {
                set = sets.iter().position(|s| *s == w).unwrap_or_else(|| {
                    sets.push(w);
                    weights.extend_from_slice(&w.own);
                    set_start.push(term_count);
                    for t in &w.terms {
                        terms.extend_from_slice(&t.own);
                        terms.extend_from_slice(&t.neighbor);
                    }
                    term_count += w.terms.len();
                    sets.len() - 1
                });
                for &j in listed {
                    // (a neighbour at a place no term names adds nothing)
                    let rel = model.places.relative(i, j);
                    if let Some(t) = w.terms.iter().position(|t| t.rel.iter().zip(&rel).all(|(a, b)| a == b)) {
                        neighbors.extend([slot[&j], set_start[set] + t]);
                    }
                }
            }
            (Form::Net(shared), Weights::Net(w)) if *shared == w => {
                for &j in listed {
                    let rel = model.places.relative(i, j).map(|r| n.div(n.round(r), w.rel_scale));
                    let key = rel.map(f64::to_bits);
                    let at = known.iter().position(|k| *k == key).unwrap_or_else(|| {
                        known.push(key);
                        weights.extend(rel);
                        known.len() - 1
                    });
                    neighbors.extend([slot[&j], at]);
                }
            }
            _ => return Err(no(format!("part {p} computes its places with different networks"))),
        }
        let flags = if model.places.boundary[i] { PLACE_BOUNDARY } else { 0 } | if model.classical.contains_key(&i) { PLACE_CLASSICAL } else { 0 };
        places.extend([neighbors.len() / 2, set, flags as usize]);
    }
    if classical > 0 && matches!(form, Form::Net(_)) {
        return Err(no(format!("part {p} mixes a classical solver and networks")));
    }
    let mut layers = Vec::new();
    let (mut phi, mut psi, mut sets) = (0, 0, 0);
    let linear = matches!(form, Form::Linear(_));
    match form {
        Form::Linear(list) => {
            sets = list.len();
            weights.append(&mut terms);
        }
        Form::Net(w) => {
            (phi, psi, term_count) = (w.phi.layers.len(), w.psi.layers.len(), known.len());
            for net in [&w.phi, &w.psi] {
                if net.arithmetic != crate::dense::Arithmetic::of(n) || net.clip.is_some() {
                    return Err(no(format!("part {p}'s networks compute in another way than the model")));
                }
                for ly in &net.layers {
                    layers.extend([ly.n_in, ly.n_out, ly.act as usize]);
                    weights.extend_from_slice(&ly.w);
                    weights.extend_from_slice(&ly.bias);
                }
            }
        }
    }
    let face = links.iter().position(|l| l.1 == global_part);
    let mut shape = vec![0; SHAPE_LEN];
    shape[SHAPE_VALUES_IN] = ci;
    shape[SHAPE_VALUES_OUT] = co;
    shape[SHAPE_ROUNDS] = model.rounds as usize;
    shape[SHAPE_FORM] = if linear { FORM_LINEAR } else { FORM_NETWORK } as usize;
    shape[SHAPE_GLOBAL_FACE] = face.unwrap_or(NO_GLOBAL as usize);
    shape[SHAPE_PHI_LAYERS] = phi;
    shape[SHAPE_PSI_LAYERS] = psi;
    shape[SHAPE_SETS] = sets;
    shape[SHAPE_TERMS] = term_count;
    for (f, &(_, q)) in links.iter().enumerate() {
        shape[SHAPE_RECEIVED + f] = border(q, p).len();
    }
    shape.extend(layers);
    let mut lists = Lists(vec![(CFG_MODEL, Val::Int(u64::from(if n == Format::F32 { MODEL_SMALL_SINGLE } else { MODEL_SMALL }))), (CFG_SUBSTEPS, Val::Int(calls))]);
    lists.whole(LIST_SHAPE, shape);
    lists.whole(LIST_PLACES, places);
    lists.whole(LIST_NEIGHBORS, neighbors);
    for (f, &(_, q)) in links.iter().enumerate() {
        lists.whole(LIST_SEND + f as u32, border(p, q).iter().map(|j| slot[j]));
    }
    lists.numbers(LIST_INPUT, own.iter().flat_map(|&i| u[i * ci..(i + 1) * ci].iter().copied()));
    lists.numbers(LIST_WEIGHTS, weights);
    lists.numbers(LIST_OUTSIDE, own.iter().flat_map(|&i| model.outside[i * co..(i + 1) * co].iter().copied()));
    if face.is_some() {
        lists.numbers(LIST_PROJECTION, model.summary.projection.iter().copied());
    }
    Ok(BoardConfig { idx: p, json: String::new(), expected_crc32: 0, own, links: links.to_vec(), cfg: lists.pairs() })
}

/// The file of a part with the smallest build of the solver that takes it.
pub(crate) fn smallest(config: &BoardConfig) -> SplitResult<PartModule> {
    for solver in small_model_solvers()? {
        match one_board(solver, config) {
            Ok(_) => return Ok(module_with(solver, config)),
            Err(BoardsError::Init { code: -1, .. }) => {}
            Err(e) => return Err(no(format!("part {}: {e:?}", config.idx))),
        }
    }
    Err(no(format!("part {} needs more than the 1 MiB of the largest build", config.idx)))
}

/// The global model or component as a device of the boards' run.
#[derive(Clone, Debug)]
pub enum GlobalNode {
    /// Of a converted model.
    Model(ModelNode),
    /// Of a linear system solved by iteration ([`crate::poisson_boards`]).
    Coarse(crate::poisson_boards::CoarseNode),
}

impl GlobalNode {
    /// The outputs without a place, which a converted model's global model gives.
    pub fn values(&self) -> &[f64] {
        match self {
            GlobalNode::Model(n) => &n.free_outputs,
            GlobalNode::Coarse(_) => &[],
        }
    }

    fn node(&mut self) -> &mut dyn Node {
        match self {
            GlobalNode::Model(n) => n,
            GlobalNode::Coarse(n) => n,
        }
    }
}

impl Node for GlobalNode {
    fn outbox(&mut self) -> SplitResult<Vec<(u32, Vec<u8>)>> {
        self.node().outbox()
    }
    fn inbox(&mut self, link: u32, message: &[u8]) -> SplitResult<()> {
        self.node().inbox(link, message)
    }
    fn step(&mut self) -> SplitResult<()> {
        self.node().step()
    }
}

/// The global model of a converted model as a device of the boards' run.
#[derive(Clone, Debug)]
pub struct ModelNode {
    model: GlobalModel,
    format: Format,
    links: Vec<u32>,
    free: Vec<f64>,
    calls: u64,
    step: u64,
    summaries: Vec<Vec<f64>>,
    corrections: Vec<f64>,
    /// The outputs without a place, of the last use.
    pub free_outputs: Vec<f64>,
}

impl Node for ModelNode {
    fn outbox(&mut self) -> SplitResult<Vec<(u32, Vec<u8>)>> {
        let now = self.step % self.calls == 1;
        self.links.iter().zip(&self.corrections).map(|(&l, c)| Ok((l, framed(l, self.step, if now { core::slice::from_ref(c) } else { &[] })?))).collect()
    }

    fn inbox(&mut self, link: u32, message: &[u8]) -> SplitResult<()> {
        let values = unframed(link, self.step, message)?;
        let want = if self.step % self.calls == 0 { self.model.dim } else { 0 };
        let k = self.links.iter().position(|&l| l == link).filter(|_| values.len() == want);
        let k = k.ok_or_else(|| SplitError::bad_input(format!("message on link {link} in step {}", self.step), format!("{} values, and a summary has {want}", values.len())))?;
        if want > 0 {
            self.summaries[k] = values;
        }
        Ok(())
    }

    fn step(&mut self) -> SplitResult<()> {
        if self.step % self.calls == 0 {
            self.corrections = self.model.corrections(self.format, &self.summaries, &self.free);
            self.free_outputs = self.model.free_outputs(self.format, &self.summaries, &self.free);
        }
        self.step += 1;
        Ok(())
    }
}

/// A part's file run on this computer, as a device of the boards' run.
pub struct PartNode {
    part: usize,
    board: Board,
    /// WebAssembly instructions of the steps so far.
    pub instructions: u64,
}

fn stopped(part: usize, e: BoardsError) -> SplitError {
    SplitError::mode_unsupported("exact", format!("part {part}: {e:?}"))
}

impl PartNode {
    /// The file of any part ([`crate::part_module`]), started as the firmware starts it.
    pub fn new(file: &[u8]) -> SplitResult<PartNode> {
        let config = read_part_module(file)?;
        // (a WebAssembly runtime skips the section)
        let board = one_board(file, &config).map_err(|e| stopped(config.idx, e))?;
        Ok(PartNode { part: config.idx, board, instructions: 0 })
    }

    /// [`PartNode::new`] for steps by the clock: [`PartNode::set_step`] says which call is next, and messages of every step are taken.
    pub fn by_clock(file: &[u8]) -> SplitResult<PartNode> {
        let mut node = PartNode::new(file)?;
        let part = node.part;
        let code: i32 = node.board.call("dyne_by_clock", ()).map_err(|e| stopped(part, e))?;
        if code == 0 { Ok(node) } else { Err(SplitError::bad_input(format!("part {part}"), "its solver refuses steps by the clock")) }
    }

    /// The next call of `dyne_step` is number `call`.
    pub fn set_step(&mut self, call: u64) -> SplitResult<()> {
        let part = self.part;
        let code: i32 = self.board.call("dyne_set_step", call).map_err(|e| stopped(part, e))?;
        if code == 0 { Ok(()) } else { Err(SplitError::bad_input(format!("part {part}"), format!("the solver refuses call {call}"))) }
    }

    /// New input for the next use: the values of the part's places, in the order of its units.
    pub fn input(&mut self, x: &[f64]) -> SplitResult<()> {
        let part = self.part;
        let n: u32 = self.board.call("dyne_input_len", ()).map_err(|e| stopped(part, e))?;
        if n as usize != x.len() {
            return Err(SplitError::bad_input(format!("input of part {part}"), format!("{} values, and it takes {n}", x.len())));
        }
        for (k, &v) in x.iter().enumerate() {
            let code: i32 = self.board.call("dyne_input", (k as u32, v)).map_err(|e| stopped(part, e))?;
            if code != INPUT_OK {
                return Err(SplitError::bad_input(format!("input of part {part}"), "a use of the model has begun"));
            }
        }
        Ok(())
    }

    /// The values the part holds, in the order of its units.
    pub fn values(&mut self) -> SplitResult<Vec<f64>> {
        let part = self.part;
        let n: u32 = self.board.call("dyne_len", ()).map_err(|e| stopped(part, e))?;
        (0..n).map(|k| self.board.call::<u32, f64>("dyne_get", k).map_err(|e| stopped(part, e))).collect()
    }
}

impl Node for PartNode {
    fn outbox(&mut self) -> SplitResult<Vec<(u32, Vec<u8>)>> {
        Ok(self.board.outbox().map_err(|e| stopped(self.part, e))?.into_iter().map(|(link, _, m)| (link, m)).collect())
    }

    fn inbox(&mut self, _: u32, message: &[u8]) -> SplitResult<()> {
        match self.board.inbox(message).map_err(|e| stopped(self.part, e))? {
            INBOX_OK => Ok(()),
            code => Err(stopped(self.part, BoardsError::Inbox { board: self.part, code })),
        }
    }

    fn step(&mut self) -> SplitResult<()> {
        let before = self.board.fuel();
        let code: i32 = self.board.call("dyne_step", ()).map_err(|e| stopped(self.part, e))?;
        self.instructions += before - self.board.fuel();
        if code == STEP_OK { Ok(()) } else { Err(stopped(self.part, BoardsError::Step { board: self.part, code })) }
    }
}

/// The converted model on one device, `uses` uses: the output values of every place and the outputs without one. A plain
/// loop over all places; the values are [`Loaded::run_single`]'s, but in the places' order.
pub fn one_device(loaded: &Loaded, x: &[f64], uses: u64) -> SplitResult<(Vec<f64>, Vec<f64>)> {
    let a = &loaded.arrangement;
    if uses == 0 || (uses > 1 && (a.inputs != a.outputs || a.free_in + a.free_out > 0 || !a.is_even())) {
        return Err(SplitError::bad_input("steps", format!("{uses} uses of the model: at least one, and more than one only when every output of a place is the input at the same position")));
    }
    if uses > 1 {
        crate::sn::stability::repeated(&loaded.plan.guarantees.stability)?;
    }
    let (mut all, free) = placed(loaded, x);
    let mut free_outputs = Vec::new();
    for _ in 0..uses {
        (all, free_outputs) = one_use(loaded, all, &free);
    }
    Ok((all, free_outputs))
}

/// The model's input `x` as the values of every place, in the places' order, and the values without a place.
pub(crate) fn placed(loaded: &Loaded, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let first = &loaded.parts[0];
    let mut all: Vec<f64> = loaded.arrangement.input(x).iter().map(|&v| first.format.round(v)).collect();
    let free = all.split_off(first.len() * first.values_in);
    (all, free)
}

/// One use of the converted model on one device, from and to the values of every place.
pub(crate) fn one_use(loaded: &Loaded, mut all: Vec<f64>, free: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let first = &loaded.parts[0];
    let reached: Vec<usize> = (0..loaded.parts.len()).filter(|&p| loaded.reached[p]).collect();
    let summaries: Vec<Vec<f64>> = reached.iter().map(|&p| loaded.parts[p].summary_of(p, &all)).collect();
    let mut g = vec![0.0; loaded.parts.len()];
    let mut free_outputs = Vec::new();
    if let Some(model) = &loaded.global {
        for (&p, c) in reached.iter().zip(model.corrections(first.format, &summaries, free)) {
            g[p] = c;
        }
        free_outputs = model.free_outputs(first.format, &summaries, free);
    }
    for _ in 0..first.rounds {
        all = (0..first.len()).flat_map(|i| loaded.parts[first.part_of_place[i]].place_output(i, &all, g[first.part_of_place[i]])).collect();
    }
    (all, free_outputs)
}

const _: () = assert!(BC_INTERFACE == 1 && MAX_PART_LINKS == NO_GLOBAL as usize);
