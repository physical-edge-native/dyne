//! Splits over all devices for a network that carries less than any balanced split sends (issue #646).
//!
//! In the real-time mode a network's bandwidth is a limit (REQ-MAP-7), and it comes before the balance: when no split
//! within the balance tolerance keeps it, the one with the smallest excess that does is wanted (REQ-SP-7), not an
//! error. The other builders size the parts by the devices' speeds, so all their splits may be refused.
//!
//! Here one device keeps the bulk of the units, or a few divide it evenly among them, and every other one gets a region
//! grown around a unit at the edge of the model. The smaller the regions are, the less crosses their borders. For each
//! choice of who keeps the bulk the largest regions that the network carries are looked for; the search then moves single groups from there as it
//! does from any other split, towards the balance and never over the bandwidth.
//!
//! This is a search, not a proof: a split with a smaller excess may exist, and so may one where this finds none.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::{bfs, bisect, Candidate, Ctx, Halving};

/// The devices that are tried as the one with the bulk, the fastest first; and the numbers of devices that divide it.
const HOSTS: usize = 16;
/// The sizes of the regions between one group of units and a device's whole share.
const SIZES: u128 = 64;
/// The moves that [`in_the_way`] evaluates at most.
const TRIED: u32 = 1000;

/// `count` groups far from each other, of those that `of` allows: the first is the farthest from group 0, and each
/// next one has the largest distance to all before it (the lowest number among equals).
fn far_apart(ctx: &Ctx, count: usize, of: &dyn Fn(usize) -> bool) -> Vec<usize> {
    let nb = ctx.blocks.len();
    let mut least = bfs(&ctx.block_nb, 0);
    let mut out: Vec<usize> = Vec::new();
    while out.len() < count {
        // (a group that no way leads to is as far as can be)
        let Some(b) = (0..nb).filter(|&b| of(b) && !out.contains(&b)).max_by(|&x, &y| least[x].cmp(&least[y]).then(y.cmp(&x))) else { break };
        let d = bfs(&ctx.block_nb, b);
        if out.is_empty() {
            least = d;
        } else {
            least.iter_mut().zip(d).for_each(|(l, d)| *l = (*l).min(d));
        }
        out.push(b);
    }
    out
}

/// The assignment `bulk` but for one region per pair of `seeds` (device, group), grown outwards from its group to
/// `size / SIZES` of the device's share by speed.
fn regions(ctx: &Ctx, bulk: &[usize], seeds: &[(usize, usize)], size: u128) -> Vec<usize> {
    let nb = ctx.blocks.len();
    let flops = |d: usize| ctx.supply.devices[d].flops.max(1) as u128;
    let speed: u128 = ctx.used.iter().map(|&d| flops(d)).sum();
    let total: u128 = (0..nb).map(|b| ctx.size(b)).sum();
    let want: Vec<u128> = seeds.iter().map(|&(d, _)| total.saturating_mul(size).saturating_mul(flops(d)) / (SIZES * speed)).collect();
    let mut a = bulk.to_vec();
    let mut taken = vec![false; nb];
    let mut has = vec![0u128; seeds.len()];
    let mut queue: Vec<VecDeque<usize>> = vec![VecDeque::new(); seeds.len()];
    for (k, &(d, b)) in seeds.iter().enumerate() {
        (a[b], taken[b], has[k]) = (d, true, ctx.size(b));
        queue[k].extend(ctx.block_nb[b].iter().copied());
    }
    // one layer of one region after the other, so that none encloses another
    let mut grew = true;
    while grew {
        grew = false;
        for (k, &(d, _)) in seeds.iter().enumerate() {
            for _ in 0..queue[k].len() {
                let Some(b) = queue[k].pop_front() else { break };
                if taken[b] || !ctx.allowed(b, d) {
                    continue;
                }
                let more = has[k].saturating_add(ctx.size(b));
                if more > want[k] {
                    continue;
                }
                (a[b], taken[b], has[k]) = (d, true, more);
                queue[k].extend(ctx.block_nb[b].iter().copied().filter(|&x| !taken[x]));
                grew = true;
            }
        }
    }
    ctx.repair(&mut a);
    a
}

/// The splits described above that keep all mandatory rules; empty when none was found.
pub(super) fn candidates(ctx: &Ctx, orders: &[(String, Vec<usize>)], chain: &[usize]) -> Vec<Candidate> {
    let nb = ctx.blocks.len();
    let mut out: Vec<Candidate> = Vec::new();
    if ctx.used.len() < 2 || ctx.used.len() > nb {
        return out;
    }
    let degree = |b: usize| ctx.block_nb[b].len();
    let most = (0..nb).map(degree).max().unwrap_or(0);
    // groups with fewer neighbours than others are at the edge of the model, where a region has the shortest border
    let edge = far_apart(ctx, ctx.used.len() - 1, &|b| degree(b) < most);
    let any = far_apart(ctx, ctx.used.len() - 1, &|_| true);
    let mut hosts = ctx.used.clone();
    hosts.sort_by(|&x, &y| ctx.supply.devices[y].flops.cmp(&ctx.supply.devices[x].flops).then(x.cmp(&y)));
    let ids = |of: &[usize]| of.iter().map(|&d| ctx.supply.devices[d].id.as_str()).collect::<Vec<_>>().join(", ");
    let mut bulks: Vec<(Vec<usize>, Vec<usize>)> = hosts.iter().take(HOSTS).map(|&h| (vec![h], vec![h; nb])).collect();
    // the fastest two, three and so on divide the whole model first, by halving along the orders of the groups
    let tables = Halving::of(ctx);
    let mut pos = vec![vec![0usize; nb]; orders.len()];
    for (p, (_, o)) in pos.iter_mut().zip(orders) {
        o.iter().enumerate().for_each(|(i, &b)| p[b] = i);
    }
    let weight: Vec<u128> = ctx.supply.devices.iter().map(|d| d.flops.max(1) as u128).collect();
    for count in 2..ctx.used.len().min(HOSTS + 2) {
        let with: Vec<usize> = chain.iter().copied().filter(|d| hosts[..count].contains(d)).collect();
        bulks.extend(bisect(&tables, &pos, &with, &weight, None, false, &mut false).map(|a| (with, a)));
    }
    for (with, bulk) in &bulks {
        for (name, marks) in [("at the edge of the model", &edge), ("far from each other", &any)] {
            if marks.len() + 1 < ctx.used.len() || (name.starts_with("far") && edge == any) {
                continue;
            }
            // a device whose units are fixed or need its sensor starts from one of those
            let mut free: Vec<usize> = marks.clone();
            let mut seeds: Vec<(usize, usize)> = Vec::new();
            for &d in ctx.used.iter().filter(|d| !with.contains(d)) {
                let b = match free.iter().position(|&b| ctx.allowed(b, d)) {
                    Some(k) => Some(free.remove(k)),
                    None => (0..nb).find(|&b| ctx.allowed(b, d) && !marks.contains(&b) && seeds.iter().all(|s| s.1 != b)),
                };
                seeds.extend(b.map(|b| (d, b)));
            }
            if seeds.len() + with.len() < ctx.used.len() {
                continue;
            }
            let attempt = |size: u128| {
                let a = regions(ctx, bulk, &seeds, size);
                let kept = (0..nb).all(|b| ctx.allowed(b, a[b]));
                ctx.eval(&a).filter(|_| kept).map(|e| (a, e.objective))
            };
            let Some(mut best) = attempt(0) else { continue };
            // the largest size that is carried (more units in the regions, more traffic: nearly always so)
            let (mut low, mut high) = (0, SIZES + 1);
            while high - low > 1 {
                let middle = (low + high) / 2;
                match attempt(middle) {
                    Some(x) => (low, best) = (middle, x),
                    None => high = middle,
                }
            }
            if !out.iter().any(|c| c.assign == best.0) {
                out.push(Candidate { label: format!("most units on {}, and a region {name} for each other device, as large as the networks carry", ids(with)), assign: best.0, objective: best.1 });
            }
        }
    }
    out
}

/// Whether the bandwidth is what keeps the split `a` from a better balance: some group of units could go to a device
/// of one of its neighbours with a smaller deviation from the shares, and a network would not carry what the parts
/// then exchange.
pub(super) fn in_the_way(ctx: &Ctx, a: &[usize]) -> bool {
    let mut comp = vec![0u128; ctx.supply.devices.len()];
    a.iter().enumerate().for_each(|(b, &d)| comp[d] = comp[d].saturating_add(ctx.block_compute[b]));
    let balance = |comp: &[u128]| {
        let (excess, deviations, _) = ctx.balance_of(comp);
        (excess, deviations)
    };
    let here = balance(&comp);
    let mut left = TRIED;
    let mut moved = a.to_vec();
    for b in 0..a.len() {
        let mut to: Vec<usize> = ctx.block_nb[b].iter().map(|&x| a[x]).filter(|&d| d != a[b] && ctx.allowed(b, d)).collect();
        to.sort_unstable();
        to.dedup();
        for d in to {
            let size = ctx.block_compute[b];
            let mut after = comp.clone();
            after[a[b]] = after[a[b]].saturating_sub(size);
            after[d] = after[d].saturating_add(size);
            if balance(&after) >= here {
                continue;
            }
            if left == 0 {
                return false;
            }
            left -= 1;
            moved[b] = d;
            if ctx.eval_why(&moved).is_err_and(|e| e.code == crate::error::ErrorCode::InfeasibleBandwidth) {
                return true;
            }
        }
        moved[b] = a[b];
    }
    false
}
