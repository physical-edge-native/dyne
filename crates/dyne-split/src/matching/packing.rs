//! The second search, for models whose memory is the difficulty. The first search ([`super::search`]) sizes parts by
//! the devices' speeds; when none of its splits keeps every device within its memory, the devices are filled here
//! one after the other, each up to the same share of its memory, along several orders of the groups of units and of
//! the devices. A split that exists can still be missed, so its failure says "no split was found"; that none exists
//! is said only where a bound proves it ([`proof`]).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use super::*;
use crate::error::Json;

/// A share of the devices' memory is a number of these.
const FULL: u64 = 1024;

/// What the filling reads again and again: every unit's incoming edges, as `start[u]..start[u + 1]` of `(sending
/// unit, bytes)`.
struct Incoming {
    start: Vec<usize>,
    from: Vec<(u32, u64)>,
    /// the first entry of every unit in `Demand::sends`, when a device needs room for exactly what is sent
    entries: Vec<usize>,
}

impl Incoming {
    fn new(ctx: &Ctx) -> Incoming {
        let n = ctx.block_of.len();
        let edges = &ctx.demand.edges;
        let mut start = vec![0usize; n + 1];
        for i in 0..edges.len() {
            start[edges.dst(i) + 1] += 1;
        }
        for u in 0..n {
            start[u + 1] += start[u];
        }
        let mut at = start.clone();
        let mut from = vec![(0u32, 0u64); edges.len()];
        let all_single = !ctx.single.is_empty() && ctx.used.iter().all(|&d| ctx.single[d]);
        for i in 0..edges.len() {
            let u = edges.dst(i);
            // (counted full where devices of several formats are in use: which two exchange is not known yet)
            from[at[u]] = (edges.src(i) as u32, sent_bytes(edges.what(i).bytes, all_single));
            at[u] += 1;
        }
        let mut entries = Vec::new();
        if !ctx.demand.sends.is_empty() && !ctx.demand.received_in_units {
            entries = vec![0usize; n + 1];
            for x in &ctx.demand.sends {
                entries[x.src + 1] += 1;
            }
            for u in 0..n {
                entries[u + 1] += entries[u];
            }
        }
        Incoming { start, from, entries }
    }
}

/// What one device holds while it is filled. A value that a unit of the device reads is counted until the unit that
/// sends it is on the device too.
struct Load {
    /// this device's number in the stamps
    stamp: u32,
    /// the groups' own memory and the shared weights
    kept: u64,
    /// the values from units that are not on the device
    received: u64,
    /// at least the largest message that only passes through (a unit added later can make it too large, never too
    /// small)
    passing: u64,
    /// The device's part is a module, with room of its own for what arrives.
    module: bool,
}

/// Storage of the filling, kept between fillings. A stamp says for which device's load an item is valid.
struct Stamps {
    next: u32,
    shared: Vec<u32>,
    /// per sending unit: the bytes counted for it
    counted: Vec<(u32, u64)>,
    entry: Vec<u32>,
    /// per sending unit: the bytes of it that only pass through
    passing: Vec<(u32, u64)>,
    here: Vec<u32>,
    /// values held for a time: the device's own, and with those it receives
    own: memory::Peak,
    all: memory::Peak,
}

impl Load {
    fn new(s: &mut Stamps, module: bool) -> Load {
        s.next += 1;
        s.own.clear();
        s.all.clear();
        Load { stamp: s.next, kept: 0, received: 0, passing: 0, module }
    }

    /// What the device needs at least, whatever is added to it.
    fn least(&self, s: &Stamps) -> u64 {
        self.kept.saturating_add(s.own.most())
    }

    /// What the device needs as it is.
    fn now(&self, s: &Stamps) -> u64 {
        if self.module {
            return self.least(s);
        }
        self.kept.saturating_add(self.received).saturating_add(self.passing).saturating_add(s.all.most())
    }

    /// `bytes` more (or fewer) are received from unit `from`.
    fn receive(&mut self, ctx: &Ctx, s: &mut Stamps, from: usize, bytes: i128) {
        match ctx.spans.of_unit(from).map(|k| ctx.spans.span(k)) {
            Some((first, last)) => s.all.add(bytes, first, last),
            _ => self.received = (self.received as i128 + bytes) as u64,
        }
    }

    fn add(&mut self, ctx: &Ctx, inc: &Incoming, uses: &[Vec<usize>], s: &mut Stamps, b: usize) {
        let t = self.stamp;
        s.here[b] = t;
        self.kept = self.kept.saturating_add(ctx.block_memory[b]);
        for h in ctx.blocks[b].iter().flat_map(|&u| ctx.held_by(u)) {
            s.own.add(h.bytes as i128, h.first, h.last);
            s.all.add(h.bytes as i128, h.first, h.last);
        }
        for &w in uses.get(b).into_iter().flatten() {
            if s.shared[w] != t {
                s.shared[w] = t;
                self.kept = self.kept.saturating_add(ctx.shared[w].0);
            }
        }
        for &u in &ctx.blocks[b] {
            // what the device was to receive from this unit is now its own
            if s.counted[u].0 == t {
                let bytes = core::mem::take(&mut s.counted[u].1);
                self.receive(ctx, s, u, -(bytes as i128));
            }
        }
        for &u in &ctx.blocks[b] {
            let flux = ctx.demand.fields[ctx.demand.units[u].field].flux_form;
            for &(from, bytes) in &inc.from[inc.start[u]..inc.start[u + 1]] {
                let from = from as usize;
                if s.here[ctx.block_of[from]] == t {
                    continue;
                }
                let before = if s.counted[from].0 == t { s.counted[from].1 } else { 0 };
                let listed = if inc.entries.is_empty() { 0..0 } else { inc.entries[from]..inc.entries[from + 1] };
                let now = if !listed.is_empty() {
                    let mut sum = before;
                    for k in listed {
                        let x = &ctx.demand.sends[k];
                        let place = x.readers.partition_point(|&(_, last)| last < u);
                        if s.entry[k] != t && x.readers.get(place).is_some_and(|&(first, _)| first <= u) {
                            s.entry[k] = t;
                            sum += x.bytes - x.passing;
                            let all = if s.passing[from].0 == t { s.passing[from].1 } else { 0 } + x.passing;
                            s.passing[from] = (t, all);
                            self.passing = self.passing.max(all.min(PASSING_PIECE));
                        }
                    }
                    sum
                } else if flux {
                    // a flux per cut face: at most this
                    before + bytes
                } else {
                    before.max(bytes)
                };
                s.counted[from] = (t, now);
                self.receive(ctx, s, from, (now - before) as i128);
            }
        }
    }
}

/// Fills the devices of `devs` in that order with the groups of units in `order`, each device up to `share` of
/// [`FULL`] of its memory. `None` when something is left over.
#[allow(clippy::too_many_arguments)]
fn fill(ctx: &Ctx, inc: &Incoming, uses: &[Vec<usize>], placed: &[usize], order: &[usize], devs: &[usize], share: u64, s: &mut Stamps) -> Option<Vec<usize>> {
    let nb = ctx.blocks.len();
    let mut a = placed.to_vec();
    let mut left = order.iter().filter(|&&b| a[b] == usize::MAX).count();
    // everything in `order` before this place has a device
    let mut first = 0;
    for &d in devs {
        let room = (ctx.mem_limit[d] as u128 * share as u128 / FULL as u128) as u64;
        let mut load = Load::new(s, ctx.is_module(d));
        for b in 0..nb {
            if placed[b] == d {
                load.add(ctx, inc, uses, s, b);
            }
        }
        while first < nb && a[order[first]] != usize::MAX {
            first += 1;
        }
        let mut taken: Vec<usize> = Vec::new();
        let mut fits = 0;
        for &b in &order[first..] {
            if a[b] != usize::MAX || !ctx.allowed(b, d) {
                continue;
            }
            load.add(ctx, inc, uses, s, b);
            // what is received can become the device's own again, what it holds only grows
            if load.least(s) > room {
                break;
            }
            taken.push(b);
            if load.now(s) <= room {
                fits = taken.len();
            }
        }
        for &b in &taken[..fits] {
            a[b] = d;
        }
        left -= fits;
    }
    if left > 0 {
        return None;
    }
    if ctx.all_used {
        // a device that got nothing takes the last group of the device with the most groups, if it may
        let mut count = vec![0usize; ctx.supply.devices.len()];
        for &d in &a {
            count[d] += 1;
        }
        for &d in devs.iter().filter(|&&d| placed.iter().all(|&p| p != d)) {
            if count[d] == 0 {
                let give = order.iter().rev().copied().filter(|&b| placed[b] == usize::MAX && count[a[b]] > 1 && ctx.allowed(b, d) && ctx.block_alone[b] <= ctx.mem_limit[d]).max_by_key(|&b| count[a[b]])?;
                count[a[give]] -= 1;
                count[d] = 1;
                a[give] = d;
            }
        }
    }
    Some(a)
}

/// The groups of units, one connected piece of the model after the other, each breadth first from its lowest
/// number: pieces that exchange nothing are not divided more than needed.
fn by_piece(ctx: &Ctx) -> Vec<usize> {
    let nb = ctx.blocks.len();
    let mut out = Vec::with_capacity(nb);
    let mut seen = vec![false; nb];
    for b in 0..nb {
        if seen[b] {
            continue;
        }
        seen[b] = true;
        let mut at = out.len();
        out.push(b);
        while at < out.len() {
            for &o in &ctx.block_nb[out[at]] {
                if !seen[o] {
                    seen[o] = true;
                    out.push(o);
                }
            }
            at += 1;
        }
    }
    out
}

/// The candidates of the second search and what was tried, in words.
pub(super) fn pack(ctx: &Ctx) -> (Vec<Candidate>, Vec<String>) {
    let (nb, nd) = (ctx.blocks.len(), ctx.supply.devices.len());
    let inc = Incoming::new(ctx);
    let mut uses: Vec<Vec<usize>> = vec![Vec::new(); if ctx.shared.is_empty() { 0 } else { nb }];
    for (w, (_, users)) in ctx.shared.iter().enumerate() {
        for &b in users {
            uses[b].push(w);
        }
    }
    // groups that only some devices may hold go first, the largest first, each to the device with the most room
    let mut placed = vec![usize::MAX; nb];
    let mut room: Vec<i128> = ctx.mem_limit.iter().map(|&x| x as i128).collect();
    let mut bound: Vec<usize> = (0..nb).filter(|&b| ctx.block_pin[b].is_some() || ctx.block_devices.contains_key(&b) || ctx.block_fits.contains_key(&b)).collect();
    bound.sort_by(|&x, &y| (ctx.block_pin[y].is_some(), ctx.memory_of(y)).cmp(&(ctx.block_pin[x].is_some(), ctx.memory_of(x))).then(x.cmp(&y)));
    for b in bound {
        let Some(d) = ctx.used.iter().copied().filter(|&d| ctx.allowed(b, d)).max_by(|&x, &y| room[x].cmp(&room[y]).then(y.cmp(&x))) else {
            return (Vec::new(), Vec::new());
        };
        placed[b] = d;
        room[d] -= ctx.memory_of(b) as i128;
    }
    let mut all: Vec<(String, Vec<usize>)> = vec![("unit number".to_string(), (0..nb).collect()), ("connected piece".to_string(), by_piece(ctx))];
    for (name, o) in orders(ctx) {
        if !all.iter().any(|x| x.1 == o) {
            all.push((name, o));
        }
    }
    let mut dev_orders: Vec<(&str, Vec<usize>)> = vec![("devices along the networks", device_chain(ctx))];
    let mut large = ctx.used.clone();
    large.sort_by(|&x, &y| ctx.mem_limit[y].cmp(&ctx.mem_limit[x]).then(x.cmp(&y)));
    for (name, o) in [("devices in map order", ctx.used.clone()), ("devices with the most memory first", large)] {
        if !dev_orders.iter().any(|x| x.1 == o) {
            dev_orders.push((name, o));
        }
    }
    let mut s = Stamps {
        next: 0,
        shared: vec![0; ctx.shared.len()],
        counted: vec![(0, 0); ctx.block_of.len()],
        entry: vec![0; if inc.entries.is_empty() { 0 } else { ctx.demand.sends.len() }],
        passing: vec![(0, 0); if inc.entries.is_empty() { 0 } else { ctx.block_of.len() }],
        here: vec![0; nb],
        own: memory::Peak::new(ctx.positions),
        all: memory::Peak::new(ctx.positions),
    };
    // bounded work: a filling visits every edge a few times
    let work = (inc.from.len() + ctx.block_of.len()).max(1) as u64;
    let mut budget = (400_000_000 / work).clamp(48, 4000);
    let mut cands: Vec<Candidate> = Vec::new();
    let mut tried: Vec<String> = Vec::new();
    'search: for (oname, order) in &all {
        for back in [false, true] {
            let mut o = order.clone();
            if back {
                o.reverse();
            }
            for (dname, devs) in &dev_orders {
                if budget == 0 {
                    break 'search;
                }
                let label = format!("devices filled up to a share of their memory along {oname}{}, {dname}", if back { ", backwards" } else { "" });
                tried.push(label.clone());
                let mut at = |share: u64, budget: &mut u64| {
                    *budget = budget.saturating_sub(1);
                    fill(ctx, &inc, &uses, &placed, &o, devs, share, &mut s)
                };
                if at(FULL, &mut budget).is_none() {
                    continue;
                }
                // the smallest share with which everything still finds a place: the most even use of the memory
                let (mut lo, mut hi) = (0, FULL);
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    if at(mid, &mut budget).is_some() {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                // the other rules decide between it and larger ones
                for k in 0..=4 {
                    if let Some(a) = at(hi + (FULL - hi) * k / 4, &mut budget) {
                        if !cands.iter().any(|c| c.assign == a) && (0..nb).all(|b| ctx.allowed(b, a[b])) {
                            if let Some(e) = ctx.eval(&a) {
                                cands.push(Candidate { label: label.clone(), assign: a, objective: e.objective });
                            }
                        }
                    }
                }
            }
        }
    }
    debug_assert!(cands.iter().all(|c| c.assign.iter().all(|&d| d < nd)));
    (cands, tried)
}

/// What keeps the units of a group on one device, in words.
fn reason(ctx: &Ctx, b: usize) -> &'static str {
    let us = &ctx.blocks[b];
    if us.len() == 1 {
        return "one unit";
    }
    let inside = |f: &dyn Fn(&DemandEdge) -> bool| {
        us.iter().any(|&u| (ctx.edge_start[u]..ctx.edge_start[u + 1]).any(|i| ctx.edge_block[i] as usize == b && f(&ctx.demand.edges.get(i))))
    };
    if us.iter().any(|&u| ctx.demand.units[u].group.is_some()) {
        "units of one group share a device"
    } else if inside(&|e| e.kind == Kind::Constraint) {
        "a constraint coupling is not cut"
    } else if inside(&|e| e.raw) {
        "raw data stays on its device"
    } else {
        "couplings too fast for the latency between the devices"
    }
}

/// `E_INFEASIBLE_MEMORY` where a bound proves that no split exists: a group of units that must share a device needs
/// more than any device that may hold it has, or everything together needs more than all devices have. `ctx` has all
/// the devices that could be used.
pub(super) fn proof(ctx: &Ctx) -> Option<MatchError> {
    let mut worst: Option<(u64, u64, usize)> = None;
    for b in 0..ctx.blocks.len() {
        let Some(most) = ctx.used.iter().filter(|&&d| ctx.may_hold(b, d)).map(|&d| ctx.mem_limit[d]).max() else { continue };
        if ctx.block_alone[b] > most && worst.is_none_or(|(need, _, _)| ctx.block_alone[b] > need) {
            worst = Some((ctx.block_alone[b], most, b));
        }
    }
    let mut e;
    let details: Vec<(&str, Json)>;
    if let Some((need, most, b)) = worst {
        let us = &ctx.blocks[b];
        e = SplitError::infeasible_memory(need, most);
        e.message = format!(
            "{need} bytes are needed on one device by {} and {most} are available on the device with the most memory that may hold {}",
            if us.len() == 1 { format!("unit {}", us[0]) } else { format!("a group of {} units (the first is unit {}; {})", us.len(), us[0], reason(ctx, b)) },
            if us.len() == 1 { "it" } else { "them" },
        );
        details = vec![
            ("group_first_unit", Json::UInt(us[0] as u64)),
            ("group_units", Json::UInt(us.len() as u64)),
            ("group_rule", Json::Str(reason(ctx, b).to_string())),
        ];
    } else {
        // (of the values held for a time: those alive at one moment are all somewhere)
        let alive = memory::peak(ctx.demand.held.iter().map(|h| (h.bytes, h.first, h.last)));
        let need = ctx.block_memory.iter().chain(ctx.shared.iter().filter(|w| !w.1.is_empty()).map(|w| &w.0)).fold(alive, |x, &y| x.saturating_add(y));
        let have = ctx.used.iter().fold(0u64, |x, &d| x.saturating_add(ctx.mem_limit[d]));
        if need <= have {
            return None;
        }
        e = SplitError::infeasible_memory(need, have);
        e.message = format!("{need} bytes are needed by all units together and {have} are available on the {} devices together", ctx.used.len());
        details = vec![("all_devices_together", Json::Bool(true))];
    }
    if let Json::Object(d) = &mut e.details {
        d.insert("proved".to_string(), Json::Bool(true));
        d.extend(details.into_iter().map(|(k, v)| (k.to_string(), v)));
    }
    Some(e)
}

/// The memory error of a search that found nothing, saying that this is no proof, and what was tried.
pub(super) fn not_found(mut e: MatchError, tried: &[String]) -> MatchError {
    if e.code != crate::error::ErrorCode::InfeasibleMemory {
        return e;
    }
    e.message = format!("no split was found that keeps every device within its memory (in one of those tried, {}); this does not prove that none exists", e.message);
    if let Json::Object(d) = &mut e.details {
        d.insert("proved".to_string(), Json::Bool(false));
        d.insert("tried".to_string(), Json::Array(tried.iter().cloned().map(Json::Str).collect()));
    }
    e
}

/// What [`not_found`] wrote down as tried.
pub(super) fn tried(e: &MatchError) -> Vec<String> {
    let first = "parts sized to the devices' speeds, halving and single moves".to_string();
    let second = match &e.details {
        Json::Object(d) => match d.get("tried") {
            Some(Json::Array(x)) => x.iter().filter_map(|x| if let Json::Str(t) = x { Some(t.clone()) } else { None }).collect(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    core::iter::once(first).chain(second).collect()
}
