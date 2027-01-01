//! The conversion on a mesh of the shape a global weather model's message passing uses: the vertices of an
//! icosahedron refined several times, with the edges of every level of refinement kept (`dyne_split::sn`,
//! issue #561).
//!
//! The mesh here is built by this test (the same construction, not a published model's own numbering), and the
//! "original" is a stand-in defined below, known to the conversion only through recorded pairs of inputs and
//! outputs, the way a model evaluated outside Dyne is. No weights of any published model are used.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::collections::BTreeMap;

use dyne_split::device_map::DeviceMapInput;
use dyne_split::num::Format;
use dyne_split::sn::{self, Conditions, Data, Original, Places, PlanKind, Settings};

/// The declaration of a refined icosahedron's places: the vertices of the finest level on the unit sphere, and
/// the edges of every level from 0 to `levels`, each both ways (sender, receiver).
fn refined_icosahedron(levels: u32) -> String {
    let phi = (1.0 + 5f64.sqrt()) / 2.0;
    let unit = |p: [f64; 3]| {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        [p[0] / r, p[1] / r, p[2] / r]
    };
    let mut v: Vec<[f64; 3]> = Vec::new();
    for s1 in [-1.0, 1.0] {
        for s2 in [-1.0, 1.0] {
            v.push(unit([0.0, s1, s2 * phi]));
            v.push(unit([s1, s2 * phi, 0.0]));
            v.push(unit([s1 * phi, 0.0, s2]));
        }
    }
    let d2 = |a: [f64; 3], b: [f64; 3]| (0..3).map(|c| (a[c] - b[c]) * (a[c] - b[c])).sum::<f64>();
    let shortest = (1..12).map(|b| d2(v[0], v[b])).fold(f64::MAX, f64::min);
    let near = |a: usize, b: usize, v: &[[f64; 3]]| (d2(v[a], v[b]) - shortest).abs() < 1e-9;
    let mut faces: Vec<[usize; 3]> = Vec::new();
    for a in 0..12 {
        for b in a + 1..12 {
            for c in b + 1..12 {
                if near(a, b, &v) && near(b, c, &v) && near(a, c, &v) {
                    faces.push([a, b, c]);
                }
            }
        }
    }
    assert_eq!(faces.len(), 20);
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut keep = |faces: &[[usize; 3]]| {
        for f in faces {
            for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                edges.push((a, b));
                edges.push((b, a));
            }
        }
    };
    keep(&faces);
    for _ in 0..levels {
        let mut middle: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut mid = |a: usize, b: usize, v: &mut Vec<[f64; 3]>| {
            *middle.entry((a.min(b), a.max(b))).or_insert_with(|| {
                v.push(unit([v[a][0] + v[b][0], v[a][1] + v[b][1], v[a][2] + v[b][2]]));
                v.len() - 1
            })
        };
        let mut next = Vec::with_capacity(faces.len() * 4);
        for f in &faces {
            let (ab, bc, ca) = (mid(f[0], f[1], &mut v), mid(f[1], f[2], &mut v), mid(f[2], f[0], &mut v));
            next.extend([[f[0], ab, ca], [f[1], bc, ab], [f[2], ca, bc], [ab, bc, ca]]);
        }
        faces = next;
        keep(&faces);
    }
    edges.sort_unstable();
    edges.dedup();
    let mut text = String::new();
    for (k, p) in v.iter().enumerate() {
        text += &format!("place {k} {} {} {}\n", p[0], p[1], p[2]);
    }
    for (a, b) in edges {
        text += &format!("edge {a} {b}\n");
    }
    text
}

/// The stand-in original: `rounds` rounds of message passing over the places' edges. Every vertex holds
/// `width` values; in a round it takes the tanh of a mix of its own values and the mean of its neighbours'.
fn message_passing(places: &Places, width: usize, rounds: usize, x: &[f64]) -> Vec<f64> {
    let n = places.len();
    let mut adj = vec![Vec::new(); n];
    for &(a, b) in &places.edges {
        adj[a].push(b);
        adj[b].push(a);
    }
    let mut u = x.to_vec();
    for _ in 0..rounds {
        let mut next = vec![0.0; n * width];
        for i in 0..n {
            for c in 0..width {
                let mean: f64 = adj[i].iter().map(|&j| u[j * width + (c + 1) % width]).sum::<f64>() / adj[i].len() as f64;
                next[i * width + c] = (0.6 * u[i * width + c] + 0.5 * mean - 0.1 * u[i * width + (c + 1) % width]).tanh();
            }
        }
        u = next;
    }
    u
}

/// Recorded pairs of the stand-in, as the text of a data file: inputs, then outputs, per line.
fn recorded(places: &Places, width: usize, rounds: usize, samples: usize) -> String {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut text = String::new();
    for _ in 0..samples {
        let x: Vec<f64> = (0..places.len() * width)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            })
            .collect();
        let y = message_passing(places, width, rounds, &x);
        let line: Vec<String> = x.iter().chain(&y).map(|v| format!("{v:?}")).collect();
        text += &line.join(" ");
        text.push('\n');
    }
    text
}

fn convert_mesh(levels: u32, width: usize, devices: usize, samples: usize, steps: u64, hidden: usize) -> (Places, sn::Converted) {
    let places = Places::from_text(&refined_icosahedron(levels)).unwrap();
    let n = places.len();
    let data = Data::from_text(&recorded(&places, width, 1, samples), n * width, n * width).unwrap();
    let original = Original::Recorded { format: Format::F32, inputs: n * width, outputs: n * width };
    let s = Settings { metric_threshold: None, max_steps: steps, hidden, batch: 2, data, ..Settings::default() };
    let c = sn::convert(&original, &places, &DeviceMapInput::from_nodes(devices).unwrap(), &s).unwrap();
    (places, c)
}

fn check(places: &Places, c: &sn::Converted, width: usize, devices: usize, steps: u64) {
    // the procedure ran to the end, whatever the measure; the measure is recorded
    assert_eq!(c.equivalence.steps, steps);
    assert_eq!(c.equivalence.threshold, None);
    assert!(c.equivalence.value.is_finite());
    assert_eq!(c.equivalence.metric, "one_minus_relative_l2");
    // what it is called follows from the structure
    assert_eq!(c.kind, PlanKind::StructureNative);
    assert_eq!(c.conditions, Conditions { device_mapping: true, matching: true, neighbor_only: true, global_model: true });
    assert_eq!(c.plan.parts.len(), devices);
    assert_eq!((c.model.values_in, c.model.values_out), (width, width));
    assert!(c.plan.global.as_ref().unwrap().summary_dimension <= 8);
    // it runs split: values cross between neighbouring small models only
    let x: Vec<f64> = (0..places.len() * width).map(|k| ((k * 7 % 13) as f64 - 6.0) / 6.0).collect();
    let run = c.run(&x).unwrap();
    assert_eq!(run.outputs.len(), places.len() * width);
    assert!(run.outputs.iter().all(|v| v.is_finite()));
    assert!(!run.exchanged.is_empty() && run.exchanged.iter().all(|&(a, b, _)| c.decided.are_neighbors(a, b)));
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&c.plan.to_json()).unwrap(), c.plan);
}

#[test]
fn a_recorded_model_on_a_refined_icosahedron_is_converted_to_the_end_and_runs_split() {
    // one refinement: 42 vertices, the edges of levels 0 and 1
    let (places, c) = convert_mesh(1, 3, 4, 10, 4, 6);
    assert_eq!(places.len(), 42);
    assert_eq!(places.edges.len(), 30 + 120);
    check(&places, &c, 3, 4, 4);
    // a recorded model without recorded outputs cannot be converted
    let original = Original::Recorded { format: Format::F32, inputs: 42 * 3, outputs: 42 * 3 };
    let e = sn::convert(&original, &places, &DeviceMapInput::from_nodes(4).unwrap(), &Settings { metric_threshold: None, max_steps: 1, ..Settings::default() }).unwrap_err();
    assert_eq!(e.code.as_str(), "E_BAD_INPUT");
}

/// The full size of the mesh: five refinements, 10,242 vertices. A second or two in a release build, as `ci-check.sh`
/// makes it.
#[test]
#[cfg_attr(debug_assertions, ignore = "slow in a debug build: cargo test --release -p dyne-split --test sn_mesh")]
fn the_procedure_runs_at_the_size_of_five_refinements() {
    let (places, c) = convert_mesh(5, 2, 8, 3, 1, 4);
    assert_eq!(places.len(), 10_242);
    assert_eq!(places.edges.len() * 2, 81_900);
    check(&places, &c, 2, 8, 1);
}
