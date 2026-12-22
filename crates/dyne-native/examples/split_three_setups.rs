//! #473's three set-ups for a heat field, costed side by side with the same measures: **all central** (the boards only
//! measure and send their readings; the central device steps the whole room), **all on site** (the boards step the
//! room split in regions and exchange the cells at their cuts; no central device), and **split** (as all on site,
//! plus one summary per region to the central device every k steps: its mean and its exact total, `split_summary`).
//!
//! Measures, per step: bytes the boards send (to each other and to the central device, each message with wire v2's
//! 24-byte header), operations per board and on the central device, how many steps old the central device's
//! whole-room view is, and the boards' energy. Constraints: the readings belong to the household (raw data stays in
//! its domain), cells per board (`split-actor`'s limit of 2048), at most 4 neighbouring boards, and whether the set-up
//! gives the central device a whole-room view. Among the allowed set-ups, the one with the least boards' energy is
//! chosen: "evaluate and choose" among three candidates, not a search over every placement.
//!
//! **Every device figure is a placeholder.** `e_bit` = 1e-7 J per bit and `e_op` = 1e-9 J per operation (the same as
//! `raw_or_summary`, to be replaced by the measurement of #247). One thermometer per board is an assumption. A message
//! is assumed to arrive within one step. Operations are counted from `HeatK::inflow`: 2 per face of nonzero
//! coefficient with a neighbour (a difference and a product; the negation of the west and south flux counted as one
//! more), 3 to add the four fluxes and 1 to update the cell. An exact accumulator add is counted as one operation,
//! which undercounts it. The field here does not use the readings (no assimilation), so the readings' traffic is the
//! cost of sending them, not of using them.
//!
//! Issue #473. Written by an AI assistant (Claude Code), 2026-12-23.

use dyne_native::heat2d_k::{rects, room_total, summaries, HeatK, Rect};

const E_BIT: f64 = 1e-7; // J per bit, placeholder until #247
const E_OP: f64 = 1e-9; // J per operation, placeholder until #247
const HEADER: usize = 24; // wire v2 header
const MAX_OWN: usize = 2048; // split-actor's cells per board
const MAX_LINKS: usize = 4; // node-esp32's neighbouring boards

/// Operations of one step of cell (x, y), counted from `HeatK::inflow`.
fn cell_ops(p: &HeatK, x: usize, y: usize) -> u64 {
    let [nx, ny] = p.n;
    let mut ops = 4; // three adds of the fluxes and the update
    if x > 0 && p.rx[(x - 1) + (nx - 1) * y] != 0.0 {
        ops += 3;
    }
    if x + 1 < nx && p.rx[x + (nx - 1) * y] != 0.0 {
        ops += 2;
    }
    if y > 0 && p.ry[x + nx * (y - 1)] != 0.0 {
        ops += 3;
    }
    if y + 1 < ny && p.ry[x + nx * y] != 0.0 {
        ops += 2;
    }
    ops
}

/// For each region, the regions it reads from (across faces of nonzero coefficient) and the values read from each.
fn reads(p: &HeatK, rs: &[Rect]) -> Vec<Vec<(usize, usize)>> {
    let [nx, ny] = p.n;
    let owner = |x: usize, y: usize| rs.iter().position(|r| x >= r.x0 && x < r.x1 && y >= r.y0 && y < r.y1).unwrap();
    rs.iter()
        .enumerate()
        .map(|(k, r)| {
            let mut cells: Vec<(usize, usize)> = Vec::new();
            for y in r.y0..r.y1 {
                for x in r.x0..r.x1 {
                    let mut near = Vec::new();
                    if x > 0 && p.rx[(x - 1) + (nx - 1) * y] != 0.0 {
                        near.push((x - 1, y));
                    }
                    if x + 1 < nx && p.rx[x + (nx - 1) * y] != 0.0 {
                        near.push((x + 1, y));
                    }
                    if y > 0 && p.ry[x + nx * (y - 1)] != 0.0 {
                        near.push((x, y - 1));
                    }
                    if y + 1 < ny && p.ry[x + nx * y] != 0.0 {
                        near.push((x, y + 1));
                    }
                    for c in near {
                        if owner(c.0, c.1) != k && !cells.contains(&c) {
                            cells.push(c);
                        }
                    }
                }
            }
            let mut from: Vec<(usize, usize)> = Vec::new();
            for c in cells {
                let o = owner(c.0, c.1);
                match from.iter_mut().find(|e| e.0 == o) {
                    Some(e) => e.1 += 1,
                    None => from.push((o, 1)),
                }
            }
            from
        })
        .collect()
}

struct Row {
    name: String,
    bytes: f64,
    board_ops: f64,
    central_ops: f64,
    view: Option<f64>,
    energy: f64,
    refused: Vec<String>,
    exact: bool,
}

fn main() {
    let n = [32, 16];
    let steps = 40;
    let p = HeatK::room(n, 0.2, 16, 0.01);
    let rs = rects(n, [4, 4]);
    let boards = rs.len();
    let single = p.run_single(steps);
    let (split, values) = p.run_split(&rs, steps);
    let field_exact = split.iter().zip(&single).all(|(a, b)| a.to_bits() == b.to_bits());
    let rd = reads(&p, &rs);
    let messages: usize = rd.iter().map(|v| v.len()).sum();
    let most_links = rd.iter().map(|v| v.len()).max().unwrap();
    let halo_bytes = (messages * HEADER) as f64 + values as f64 * 8.0;
    let ops: Vec<u64> = rs
        .iter()
        .map(|r| (r.y0..r.y1).flat_map(|y| (r.x0..r.x1).map(move |x| (x, y))).map(|(x, y)| cell_ops(&p, x, y)).sum())
        .collect();
    let all_ops: u64 = (0..n[1]).flat_map(|y| (0..n[0]).map(move |x| (x, y))).map(|(x, y)| cell_ops(&p, x, y)).sum();
    let most_board_ops = *ops.iter().max().unwrap() as f64;
    let most_cells = rs.iter().map(|r| (r.x1 - r.x0) * (r.y1 - r.y0)).max().unwrap();
    let cells = n[0] * n[1];
    let readings_bytes = (boards * (HEADER + 8)) as f64;
    // a summary at the step's field: the exact accumulator's size from the run (the largest over its summary steps)
    let summary_bytes = |k: usize| -> (f64, bool) {
        let mut most = 0usize;
        let mut same = true;
        for s in (k..=steps).step_by(k) {
            let dev = summaries(&p.run_split(&rs, s).0, n[0], &rs);
            let one = summaries(&p.run_single(s), n[0], &rs);
            same &= room_total(&dev).1.to_bits() == room_total(&one).1.to_bits();
            most = most.max(dev.iter().map(|r| HEADER + 8 + r.exact.wire_bytes()).sum());
        }
        (most as f64 / k as f64, same)
    };
    let energy = |bytes: f64, ops_total: f64| E_BIT * 8.0 * bytes + E_OP * ops_total;

    println!("three set-ups for a heat field (#473); every figure is a placeholder (e_bit 1e-7 J/bit, e_op 1e-9 J/op)");
    println!(
        "room {}x{} cells, r = 0.2, a wall of r = 0.01, {} steps; {} boards of {} cells (4x4 regions), one thermometer each",
        n[0], n[1], steps, boards, most_cells
    );
    println!(
        "boards' exchange at the cuts: {} messages, {} values per step; at most {} neighbouring boards; the split field equals the one-device field bit for bit: {}",
        messages,
        values,
        most_links,
        if field_exact { "yes" } else { "no" }
    );
    for (central, in_domain) in [("a home PC in the household", true), ("a cloud machine outside the household", false)] {
        println!("next to {central}:");
        let mut rows = Vec::new();
        let limits = |own: usize, links: usize| {
            let mut v = Vec::new();
            if own > MAX_OWN {
                v.push(format!("{own} cells on one board, more than {MAX_OWN}"));
            }
            if links > MAX_LINKS {
                v.push(format!("{links} neighbouring boards, more than {MAX_LINKS}"));
            }
            v
        };
        // all central: the boards send their readings; the central device steps the whole room
        let mut refused = limits(0, 0);
        if !in_domain {
            refused.push(format!("{boards} readings would leave the household's domain"));
        }
        rows.push(Row {
            name: "all central".into(),
            bytes: readings_bytes,
            board_ops: 0.0,
            central_ops: all_ops as f64,
            view: Some(1.0),
            energy: energy(readings_bytes, 0.0),
            refused,
            exact: true,
        });
        // all on site: the boards step the room; no whole-room view
        let mut refused = limits(most_cells, most_links);
        refused.push("the central device gets no whole-room view".into());
        rows.push(Row {
            name: "all on site".into(),
            bytes: halo_bytes,
            board_ops: most_board_ops,
            central_ops: 0.0,
            view: None,
            energy: energy(halo_bytes, all_ops as f64),
            refused,
            exact: field_exact,
        });
        // split: all on site plus summaries every k steps (summaries are derived values, not readings)
        for k in [1usize, 4, 8] {
            let (sb, same) = summary_bytes(k);
            let bytes = halo_bytes + sb;
            let sum_ops = (2 * cells) as f64 / k as f64; // a plain and an exact add per cell
            rows.push(Row {
                name: format!("split, summaries every {k} steps"),
                bytes,
                board_ops: most_board_ops + (2 * most_cells) as f64 / k as f64,
                central_ops: (boards * 2) as f64 / k as f64,
                view: Some(k as f64),
                energy: energy(bytes, all_ops as f64 + sum_ops),
                refused: limits(most_cells, most_links),
                exact: field_exact && same,
            });
        }
        for r in &rows {
            println!(
                "  {}: boards send {:.1} B, {:.1} ops on the busiest board, {:.1} ops on the central device, whole-room view {}, boards' energy {:.3e} J per step; {}; bit-exact: {}",
                r.name,
                r.bytes,
                r.board_ops,
                r.central_ops,
                match r.view {
                    Some(s) => format!("at most {s} step{} old", if s == 1.0 { "" } else { "s" }),
                    None => "none".into(),
                },
                r.energy,
                if r.refused.is_empty() { "allowed".into() } else { format!("refused: {}", r.refused.join("; ")) },
                if r.exact { "yes" } else { "no" }
            );
        }
        let best = rows
            .iter()
            .filter(|r| r.refused.is_empty())
            .min_by(|a, b| a.energy.total_cmp(&b.energy))
            .map(|r| r.name.as_str())
            .unwrap_or("none");
        println!("  chosen by the boards' energy among the allowed: {best}");
    }
}
