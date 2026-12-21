//! Coupling per input (issue #486, design record `docs/design/2026-12-22-coupling-time-scales-slow-exchange.md`):
//! inputs of zero coupling are dropped, so a split whose cut lies on an insulating wall sends nothing across it
//! (CT-H1, by construction), while a cut through the coupled interior does.

use dyne_split::build::{grid, Stencil};
use dyne_split::{evaluate, Device, Devices, Link, Split, Vertex};

const NX: usize = 8;
const NY: usize = 4;
const WALL: usize = 4; // the insulating face lies between columns 3 and 4

fn devices() -> Devices {
    let d = Device { ops_per_s: 1e7, memory: 1 << 20, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
    Devices {
        devices: vec![d; 2],
        links: vec![Link { a: 0, b: 1, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 }],
    }
}

fn split_at(column: usize) -> Split {
    Split { device: (0..NX * NY).map(|v| usize::from(v % NX >= column)).collect() }
}

#[test]
fn zero_coupling_drops_the_inputs_across_a_wall() {
    let point = Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None };
    let mut p = grid([NX, NY], Stencil::Axis, point);
    let before: usize = p.inputs.iter().map(|i| i.len()).sum();
    let across = |a: usize, b: usize| (a % NX < WALL) != (b % NX < WALL);
    // r = 0.2 inside, exactly 0 across the wall
    let dropped = p.set_couplings(|to, from| if across(to, from) { 0.0 } else { 0.2 });
    let after: usize = p.inputs.iter().map(|i| i.len()).sum();
    // every row has one face on the wall, read from both sides
    assert_eq!(dropped, 2 * NY);
    assert_eq!(before - after, dropped);
    assert!(p.couplings.iter().flatten().all(|&c| c == 0.2));
    assert_eq!(p.coupling(0, 0), Some(0.2));

    let d = devices();
    // CT-H1: the cut on the wall sends nothing; a cut one column into the coupled interior does
    let on_wall = evaluate(&p, &d, &split_at(WALL));
    let inside = evaluate(&p, &d, &split_at(WALL - 1));
    assert_eq!(on_wall.bytes, 0);
    assert_eq!(inside.bytes, (2 * NY * 8) as u64);
}

#[test]
fn without_couplings_nothing_changes() {
    let point = Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None };
    let p = grid([NX, NY], Stencil::Axis, point);
    assert!(p.couplings.is_empty());
    assert_eq!(p.coupling(0, 0), None);
    // the same cut through the wall's place costs bytes when the wall is not described
    assert_eq!(evaluate(&p, &devices(), &split_at(WALL)).bytes, (2 * NY * 8) as u64);
}
