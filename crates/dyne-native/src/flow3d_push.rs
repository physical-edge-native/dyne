//! The airflow's border exchange as the boards do it (issue #537, G1 condition P4, step 1): each
//! region sends only the post-collision populations that stream into its neighbours, through its face
//! neighbours only, in messages of at most [`MAX_LINK_VALUES`] values.
//!
//! [`flow3d::step_region`](crate::flow3d::step_region) receives each region's whole one-cell shell
//! (19 populations per cell, collided again by the receiver). The receiver reads only the
//! populations that stream into it: one value for each fluid cell `g` of the region and each direction
//! `i` with `g − c_i` outside the region and not solid. Here the owner of `g − c_i` sends exactly that
//! value, after its own collision. That collision is the same function on the same inputs as the
//! receiver's would be, so the streamed values are the same bits ([`step_region_pushed`] equals
//! `step_region`).
//!
//! **Routing.** D3Q19 streams along edges, so a region pulls from its diagonal neighbours too, while
//! a board talks to at most [`MAX_LINKS`] others (`board::MAX_LINKS` in dyne-split, `V2_MAX_IFACES`
//! in node-esp32). The exchange runs in phases, one per axis (x, then y, then z). A value whose owner
//! differs from its receiver along x and y goes to the face neighbour along x in phase 0, which passes
//! it on along y in phase 1. Messages therefore travel only between face neighbours. In a split of the
//! floor plane, that is at most 4 per region. Values are copied, never combined, so the routing cannot
//! change a bit.
//!
//! **Messages.** On each link and in each phase the values go in a fixed order (by final receiver, then
//! by the receiver's [`needs`] order) and are cut into messages of at most [`MAX_LINK_VALUES`] values
//! (`board::MAX_LINK_VALUES` in dyne-split: one datagram of at most 1436 bytes). Both ends derive the
//! order from the [`Plan`], so a message carries values only.
//!
//! Written by an AI assistant (Claude Code), 2026-12-26.

use crate::flow3d::{
    initial, padded_index, post_collision, regions, shell, stream, Cell, Flow3dProblem, Region, C,
    Q,
};
use std::collections::{BTreeMap, HashMap};

/// Most neighbouring devices of a board (`board::MAX_LINKS` in dyne-split; `V2_MAX_IFACES` in node-esp32).
pub const MAX_LINKS: usize = 4;
/// Most values in one message (`board::MAX_LINK_VALUES` in dyne-split: one datagram of at most 1436 bytes).
pub const MAX_LINK_VALUES: usize = 170;

/// One value a region pulls from outside itself: the region that owns the source cell, the source
/// cell (global coordinates) and the direction that streams from it into the region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Need {
    /// The region that owns `cell`.
    pub owner: usize,
    /// The source cell, outside the receiving region.
    pub cell: [usize; 3],
    /// The direction `i` (index into [`C`]): the receiver's cell is `cell + c_i`.
    pub dir: usize,
}

/// The values one link carries in one phase, in order: `(receiver, index into the receiver's needs)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Link {
    /// The axis of the phase (0 = x, 1 = y, 2 = z).
    pub phase: usize,
    /// Sender and next region (face neighbours along `phase`).
    pub from: usize,
    /// The region the values go to in this phase.
    pub to: usize,
    /// `(final receiver, index into its needs)` for each value, in the order sent.
    pub entries: Vec<(usize, usize)>,
}

impl Link {
    /// Messages on this link per step: the values cut into pieces of at most [`MAX_LINK_VALUES`].
    pub fn messages(&self) -> usize {
        self.entries.len().div_ceil(MAX_LINK_VALUES)
    }
}

/// The exchange plan of a split: what each region needs and the links of each phase.
#[derive(Debug, Clone)]
pub struct Plan {
    /// The regions, x fastest (as [`regions`] gives them).
    pub regions: Vec<Region>,
    /// The split along x, y, z.
    pub parts: [usize; 3],
    /// For each region, the values it pulls, in its cells' order (x fastest) and then by direction.
    pub needs: Vec<Vec<Need>>,
    /// Every link, ordered by phase, then sender, then receiver.
    pub links: Vec<Link>,
}

/// The values region `j` pulls from outside itself, in a fixed order: its fluid cells in order (x
/// fastest, then y, then z), and for each cell the directions in index order.
pub fn needs(problem: &Flow3dProblem, regs: &[Region], j: usize) -> Vec<Need> {
    let r = &regs[j];
    let mut out = Vec::new();
    for z in 0..r.n[2] {
        for y in 0..r.n[1] {
            for x in 0..r.n[0] {
                let g = [
                    (r.lo[0] + x) as isize,
                    (r.lo[1] + y) as isize,
                    (r.lo[2] + z) as isize,
                ];
                if problem.cell(g) != Cell::Fluid {
                    continue;
                }
                for (i, c) in C.iter().enumerate() {
                    let src = problem.wrap([
                        g[0] - c[0] as isize,
                        g[1] - c[1] as isize,
                        g[2] - c[2] as isize,
                    ]);
                    if problem.cell(src) == Cell::Solid {
                        continue;
                    }
                    let p = [src[0] as usize, src[1] as usize, src[2] as usize];
                    if r.contains(p) {
                        continue;
                    }
                    let owner = regs
                        .iter()
                        .position(|q| q.contains(p))
                        .expect("every cell belongs to a region");
                    out.push(Need {
                        owner,
                        cell: p,
                        dir: i,
                    });
                }
            }
        }
    }
    out
}

impl Plan {
    /// The plan for `problem` split into `parts[0] × parts[1] × parts[2]` regions.
    pub fn new(problem: &Flow3dProblem, parts: [usize; 3]) -> Self {
        let regs = regions(problem.n, parts);
        let at = |c: [usize; 3]| c[0] + parts[0] * (c[1] + parts[1] * c[2]);
        let coord = |j: usize| {
            [
                j % parts[0],
                (j / parts[0]) % parts[1],
                j / (parts[0] * parts[1]),
            ]
        };
        let needs: Vec<Vec<Need>> = (0..regs.len()).map(|j| needs(problem, &regs, j)).collect();
        let mut links: BTreeMap<(usize, usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for (t, nt) in needs.iter().enumerate() {
            for (k, n) in nt.iter().enumerate() {
                let (mut cur, dst) = (coord(n.owner), coord(t));
                for a in 0..3 {
                    if cur[a] != dst[a] {
                        assert_eq!(
                            cur[a].abs_diff(dst[a]),
                            1,
                            "a value comes from a neighbouring region"
                        );
                        let mut next = cur;
                        next[a] = dst[a];
                        links
                            .entry((a, at(cur), at(next)))
                            .or_default()
                            .push((t, k));
                        cur = next;
                    }
                }
            }
        }
        let links = links
            .into_iter()
            .map(|((phase, from, to), entries)| Link {
                phase,
                from,
                to,
                entries,
            })
            .collect();
        Plan {
            regions: regs,
            parts,
            needs,
            links,
        }
    }

    /// The regions each region exchanges messages with (sent or received), in either direction.
    pub fn neighbours(&self, j: usize) -> Vec<usize> {
        let mut n: Vec<usize> = self
            .links
            .iter()
            .filter_map(|l| {
                if l.from == j {
                    Some(l.to)
                } else if l.to == j {
                    Some(l.from)
                } else {
                    None
                }
            })
            .collect();
        n.sort_unstable();
        n.dedup();
        n
    }
}

/// Region `r`'s post-collision populations, cell by cell (x fastest), 19 per cell.
pub fn collide(problem: &Flow3dProblem, r: &Region, own: &[f64]) -> Vec<f64> {
    let omega = 1.0 / problem.tau;
    let mut post = vec![0.0; own.len()];
    for z in 0..r.n[2] {
        for y in 0..r.n[1] {
            for x in 0..r.n[0] {
                let g = [
                    (r.lo[0] + x) as isize,
                    (r.lo[1] + y) as isize,
                    (r.lo[2] + z) as isize,
                ];
                let k = (x + r.n[0] * (y + r.n[1] * z)) * Q;
                post_collision(
                    problem.cell(g),
                    &own[k..k + Q],
                    omega,
                    problem.force,
                    &mut post[k..k + Q],
                );
            }
        }
    }
    post
}

/// One step of region `r` from its own populations `own` (step n), its post-collision populations
/// `post` ([`collide`]) and the pushed values `recv` (one per entry of `needs`, in that order).
/// Writes step n + 1 to `out`, the same bits as [`flow3d::step_region`](crate::flow3d::step_region).
pub fn step_region_pushed(
    problem: &Flow3dProblem,
    r: &Region,
    own: &[f64],
    post: &[f64],
    needs: &[Need],
    recv: &[f64],
    out: &mut [f64],
) {
    let pn = [r.n[0] + 2, r.n[1] + 2, r.n[2] + 2];
    let mut padded = vec![0.0; pn[0] * pn[1] * pn[2] * Q];
    for z in 0..r.n[2] {
        for y in 0..r.n[1] {
            let k = (r.n[0] * (y + r.n[1] * z)) * Q;
            let o = padded_index(
                r,
                [
                    r.lo[0] as isize,
                    (r.lo[1] + y) as isize,
                    (r.lo[2] + z) as isize,
                ],
            );
            padded[o..o + r.n[0] * Q].copy_from_slice(&post[k..k + r.n[0] * Q]);
        }
    }
    for (n, v) in needs.iter().zip(recv) {
        let o = padded_index(
            r,
            [n.cell[0] as isize, n.cell[1] as isize, n.cell[2] as isize],
        );
        padded[o + n.dir] = *v;
    }
    stream(problem, r, own, &padded, out);
}

/// What one step of the exchange moved.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Values sent per region (all phases).
    pub values_sent: Vec<usize>,
    /// Messages sent per region (all phases).
    pub messages_sent: Vec<usize>,
    /// The largest message, in values.
    pub largest_message: usize,
}

/// One step of every region with the pushed exchange of `plan`. Returns the regions' populations at
/// step n + 1 and the traffic of the step.
pub fn step(problem: &Flow3dProblem, plan: &Plan, fields: &[Vec<f64>]) -> (Vec<Vec<f64>>, Traffic) {
    let m = plan.regions.len();
    let posts: Vec<Vec<f64>> = plan
        .regions
        .iter()
        .zip(fields)
        .map(|(r, f)| collide(problem, r, f))
        .collect();
    let mut recv: Vec<Vec<f64>> = plan.needs.iter().map(|n| vec![f64::NAN; n.len()]).collect();
    let mut carry: Vec<HashMap<(usize, usize), f64>> = vec![HashMap::new(); m];
    let mut t = Traffic {
        values_sent: vec![0; m],
        messages_sent: vec![0; m],
        largest_message: 0,
    };
    for link in &plan.links {
        let values: Vec<f64> = link
            .entries
            .iter()
            .map(|&(dst, k)| {
                let n = &plan.needs[dst][k];
                if n.owner == link.from {
                    let r = &plan.regions[link.from];
                    let c = n.cell;
                    let local =
                        (c[0] - r.lo[0]) + r.n[0] * ((c[1] - r.lo[1]) + r.n[1] * (c[2] - r.lo[2]));
                    posts[link.from][local * Q + n.dir]
                } else {
                    carry[link.from]
                        .remove(&(dst, k))
                        .expect("an earlier phase brought this value")
                }
            })
            .collect();
        for chunk in values.chunks(MAX_LINK_VALUES) {
            t.messages_sent[link.from] += 1;
            t.largest_message = t.largest_message.max(chunk.len());
        }
        t.values_sent[link.from] += values.len();
        for (&(dst, k), v) in link.entries.iter().zip(values) {
            if dst == link.to {
                recv[dst][k] = v;
            } else {
                carry[link.to].insert((dst, k), v);
            }
        }
    }
    assert!(
        carry.iter().all(|c| c.is_empty()),
        "every forwarded value reached its receiver"
    );
    let next = (0..m)
        .map(|j| {
            let r = &plan.regions[j];
            let mut out = vec![0.0; r.len() * Q];
            step_region_pushed(
                problem,
                r,
                &fields[j],
                &posts[j],
                &plan.needs[j],
                &recv[j],
                &mut out,
            );
            out
        })
        .collect();
    (next, t)
}

/// Run `steps` steps with the pushed exchange and return the whole grid's populations (as
/// [`flow3d::run`](crate::flow3d::run) does) and the traffic of the last step.
pub fn run(problem: &Flow3dProblem, plan: &Plan, steps: u64) -> (Vec<f64>, Traffic) {
    let mut fields: Vec<Vec<f64>> = plan.regions.iter().map(|r| initial(problem, r)).collect();
    let mut traffic = Traffic::default();
    for _ in 0..steps {
        let (next, t) = step(problem, plan, &fields);
        fields = next;
        traffic = t;
    }
    (
        crate::flow3d::assemble(problem, &plan.regions, &fields),
        traffic,
    )
}

/// The shell exchange of [`flow3d::step_region`](crate::flow3d::step_region), for comparison: values
/// received per region per step (19 per shell cell) and the regions they come from.
pub fn shell_exchange(problem: &Flow3dProblem, plan: &Plan, j: usize) -> (usize, usize) {
    let cells = shell(problem, &plan.regions[j]);
    let mut from: Vec<usize> = cells
        .iter()
        .map(|p| {
            plan.regions
                .iter()
                .position(|q| q.contains(*p))
                .expect("owned")
        })
        .collect();
    from.sort_unstable();
    from.dedup();
    (cells.len() * Q, from.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow3d;

    #[test]
    fn pushed_equals_single_and_stays_within_the_boards_limits() {
        let problem = Flow3dProblem::room([16, 8, 6], 0.8, 0.04);
        let single = flow3d::run(&problem, &regions(problem.n, [1, 1, 1]), 12, &|_| vec![0]);
        for parts in [[2, 2, 1], [4, 2, 1], [4, 4, 1], [2, 2, 2]] {
            let plan = Plan::new(&problem, parts);
            let (got, t) = run(&problem, &plan, 12);
            assert!(
                got.iter()
                    .zip(&single)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{parts:?}"
            );
            assert!(t.largest_message <= MAX_LINK_VALUES);
            if parts[2] == 1 {
                assert!(
                    (0..plan.regions.len()).all(|j| plan.neighbours(j).len() <= MAX_LINKS),
                    "{parts:?}"
                );
            }
        }
    }

    #[test]
    fn pushed_step_equals_shell_step() {
        let problem = Flow3dProblem::room([12, 8, 4], 0.8, 0.04);
        let plan = Plan::new(&problem, [3, 2, 1]);
        let fields: Vec<Vec<f64>> = plan.regions.iter().map(|r| initial(&problem, r)).collect();
        let (mut fields2, _) = step(&problem, &plan, &fields);
        for _ in 0..3 {
            fields2 = step(&problem, &plan, &fields2).0;
        }
        let mut f = fields;
        for _ in 0..4 {
            let mut next: Vec<Vec<f64>> = plan
                .regions
                .iter()
                .map(|r| vec![0.0; r.len() * Q])
                .collect();
            for j in 0..plan.regions.len() {
                let halo = flow3d::gather_shell(&problem, &plan.regions, &f, &plan.regions[j]);
                flow3d::step_region(&problem, &plan.regions[j], &f[j], &halo, &mut next[j]);
            }
            f = next;
        }
        for (a, b) in f.iter().zip(&fields2) {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
}
