//! The conversion of a message-passing model that keeps its weights (`dyne_split::sn::inherit`, issue #561).
//!
//! The models here are generated: seeded weights on the vertices of an octahedron refined three times, with the edges of
//! every level, alone or with a second set of points that only exchanges with the mesh. The reference is Dyne's
//! run of the same ONNX file as a graph of operators, which shares no code with the run by rows.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

#[allow(dead_code)]
mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::{float_attr, input, int_attr, int_tensor, model_with, node, str_attr, tensor, Input};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::onnx_run::Tensor;
use dyne_split::rational::Rational;
use dyne_split::sn::inherit::{self, convert, worst_difference, Settings, TOLERANCE};
use dyne_split::sn::rows::{self, Block, Division, Options, Program, Rows, Sending};
use dyne_split::sn::expected::expected_plan;
use dyne_split::sn::{Conditions, GlobalSetting, PlanKind};

const WIDTH: usize = 10;

/// The vertices of an octahedron refined three times (coarse ones first) and the edges of all four levels, both ways.
fn mesh() -> (Vec<[f64; 3]>, Vec<(i64, i64)>) {
    let unit = |p: [f64; 3]| {
        let r = p.iter().map(|c| c * c).sum::<f64>().sqrt();
        p.map(|c| c / r)
    };
    let mut v: Vec<[f64; 3]> = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    let d2 = |a: [f64; 3], b: [f64; 3]| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>();
    let near = |a: usize, b: usize| d2(v[a], v[b]) < 3.0;
    let mut faces = Vec::new();
    for a in 0..6 {
        for b in a + 1..6 {
            faces.extend((b + 1..6).filter(|&c| near(a, b) && near(b, c) && near(a, c)).map(|c| [a, b, c]));
        }
    }
    let mut edges = std::collections::BTreeSet::new();
    for level in 0..4 {
        for f in &faces {
            for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                edges.extend([(a as i64, b as i64), (b as i64, a as i64)]);
            }
        }
        if level == 3 {
            break;
        }
        let mut middle: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut next = Vec::new();
        for f in &faces {
            let mut mid = |a: usize, b: usize| {
                *middle.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    v.push(unit([v[a][0] + v[b][0], v[a][1] + v[b][1], v[a][2] + v[b][2]]));
                    v.len() - 1
                })
            };
            let (x, y, z) = (mid(f[0], f[1]), mid(f[1], f[2]), mid(f[2], f[0]));
            next.extend([[f[0], x, z], [f[1], y, x], [f[2], z, y], [x, y, z]]);
        }
        faces = next;
    }
    (v, edges.into_iter().collect())
}

/// `n` points spread over the unit sphere.
fn points(n: usize) -> Vec<[f64; 3]> {
    (0..n)
        .map(|k| {
            let z = 1.0 - (2 * k + 1) as f64 / n as f64;
            let (r, a) = ((1.0 - z * z).sqrt(), k as f64 * 2.399_963_229_728_653);
            [r * a.cos(), r * a.sin(), z]
        })
        .collect()
}

/// Builds the ONNX graph: every network is a product, a bias, `Sigmoid(x) * x`, a product and a normalisation.
#[derive(Default)]
struct Graph {
    nodes: Vec<Vec<u8>>,
    constants: Vec<Vec<u8>>,
    seed: u64,
}

impl Graph {
    fn op(&mut self, op: &str, inputs: &[&str], attrs: &[Vec<u8>]) -> String {
        let out = format!("v{}", self.nodes.len());
        self.nodes.push(node(op, inputs, &out, attrs));
        out
    }

    fn weights(&mut self, dims: &[usize], scale: f64) -> String {
        self.seed += 1;
        let name = format!("c{}", self.constants.len());
        let values: Vec<f64> = common::numbers_in(self.seed, dims.iter().product(), -scale, scale);
        self.constants.push(tensor(&name, dims, &values, false));
        name
    }

    fn network(&mut self, x: &str, n_in: usize, n_out: usize, norm: bool) -> String {
        let (w, b) = (self.weights(&[n_in, WIDTH], 0.6), self.weights(&[WIDTH], 0.3));
        let h = self.op("MatMul", &[x, &w], &[]);
        let h = self.op("Add", &[&h, &b], &[]);
        let s = self.op("Sigmoid", &[&h], &[]);
        let h = self.op("Mul", &[&h, &s], &[]);
        let w = self.weights(&[WIDTH, n_out], 0.6);
        let h = self.op("MatMul", &[&h, &w], &[]);
        if !norm {
            return h;
        }
        let (s, b) = (self.weights(&[n_out], 1.0), self.weights(&[n_out], 0.2));
        self.op("LayerNormalization", &[&h, &s, &b], &[int_attr("axis", -1), float_attr("epsilon", 1e-5)])
    }

    /// One round over edges: the edges' new values and the vertices' sums.
    fn round(&mut self, edges: &str, from: &str, to: &str, lists: &str, count: usize) -> (String, String) {
        let a = self.op("Gather", &[from, &format!("{lists}_from")], &[int_attr("axis", 0)]);
        let b = self.op("Gather", &[to, &format!("{lists}_to")], &[int_attr("axis", 0)]);
        let x = self.op("Concat", &[edges, &a, &b], &[int_attr("axis", 1)]);
        let new = self.network(&x, 3 * WIDTH, WIDTH, true);
        let sum = self.op("ScatterND", &[&format!("zero{count}"), &format!("{lists}_at"), &new], &[str_attr("reduction", "add")]);
        (new, sum)
    }

    fn update(&mut self, old: &str, sum: &str) -> String {
        let x = self.op("Concat", &[old, sum], &[int_attr("axis", 1)]);
        let new = self.network(&x, 2 * WIDTH, WIDTH, true);
        self.op("Add", &[old, &new], &[])
    }

    fn lists(&mut self, name: &str, edges: &[(i64, i64)]) {
        let (a, b): (Vec<i64>, Vec<i64>) = edges.iter().copied().unzip();
        self.constants.push(int_tensor(&format!("{name}_from"), &[a.len()], &a));
        self.constants.push(int_tensor(&format!("{name}_to"), &[b.len()], &b));
        self.constants.push(int_tensor(&format!("{name}_at"), &[b.len(), 1], &b));
    }

    fn zeros(&mut self, count: usize) {
        self.constants.push(tensor(&format!("zero{count}"), &[count, WIDTH], &vec![0.0; count * WIDTH], false));
    }
}

/// `rounds` rounds on the mesh alone: 4 values in and 3 out per vertex. With `keep_edges` the edges' values go on
/// from round to round; without, every round starts from its own features of the edges.
fn on_the_mesh(rounds: usize, keep_edges: bool) -> Vec<u8> {
    let (v, edges) = mesh();
    let mut g = Graph::default();
    g.lists("mesh", &edges);
    g.zeros(v.len());
    let mut x = g.network("x", 4, WIDTH, true);
    let features = g.weights(&[edges.len(), 4], 1.0);
    let mut e = g.network(&features, 4, WIDTH, true);
    for _ in 0..rounds {
        let (new, sum) = g.round(&e, &x, &x, "mesh", v.len());
        x = g.update(&x, &sum);
        if keep_edges {
            e = g.op("Add", &[&e, &new], &[]);
        } else {
            let features = g.weights(&[edges.len(), WIDTH], 1.0);
            e = g.op("Tanh", &[&features], &[]);
        }
    }
    let y = g.network(&x, WIDTH, 3, false);
    model_with(&g.nodes, &g.constants, &[Input { name: "x", int: false, dims: &[Some(v.len()), Some(4)] }], &[&y], false, 18)
}

/// [`on_the_mesh`] with `keep_edges`, written out as a division computes it that does not exchange in every round:
/// `owner` is the part of every vertex, `worker` that of every edge (`parts`: the global model). The values of the last
/// exchange are tables of their own in the graph, so its run needs no division and no exchange.
fn with_older_values(rounds: usize, owner: &[usize], worker: &[usize], parts: usize, neighbors: usize, global: usize) -> Vec<u8> {
    let (v, edges) = mesh();
    let mut g = Graph::default();
    g.lists("mesh", &edges);
    g.zeros(v.len());
    let mut mask = |name: &str, of: &dyn Fn(usize) -> bool| g.constants.push(tensor(name, &[edges.len(), 1], &(0..edges.len()).map(|e| f64::from(u8::from(of(e)))).collect::<Vec<_>>(), false));
    let from = |e: usize| owner[edges[e].0 as usize];
    mask("own", &|e| worker[e] == from(e));
    mask("others", &|e| worker[e] != from(e) && worker[e] != parts);
    mask("small", &|e| worker[e] != parts);
    mask("global", &|e| worker[e] == parts);
    let mut x = g.network("x", 4, WIDTH, true);
    let features = g.weights(&[edges.len(), 4], 1.0);
    let mut e = g.network(&features, 4, WIDTH, true);
    let (mut for_neighbors, mut for_global, mut correction) = (String::new(), String::new(), String::new());
    for round in 0..rounds {
        if round % neighbors == 0 {
            for_neighbors = x.clone();
        }
        if round % global == 0 {
            for_global = x.clone();
        }
        let mut read = |list: &str, tables: &[(&str, &str)]| {
            let mut sum = String::new();
            for (table, mask) in tables {
                let a = g.op("Gather", &[table, list], &[int_attr("axis", 0)]);
                let a = g.op("Mul", &[&a, mask], &[]);
                sum = if sum.is_empty() { a } else { g.op("Add", &[&sum, &a], &[]) };
            }
            sum
        };
        let a = read("mesh_from", &[(&x, "own"), (&for_neighbors, "others"), (&for_global, "global")]);
        let b = read("mesh_to", &[(&x, "small"), (&for_global, "global")]);
        let joined = g.op("Concat", &[&e, &a, &b], &[int_attr("axis", 1)]);
        let new = g.network(&joined, 3 * WIDTH, WIDTH, true);
        let mut add = |mask: &str| {
            let part = g.op("Mul", &[&new, mask], &[]);
            g.op("ScatterND", &[&format!("zero{}", v.len()), "mesh_at", &part], &[str_attr("reduction", "add")])
        };
        let small = add("small");
        if round % global == 0 {
            correction = add("global");
        }
        let sum = g.op("Add", &[&small, &correction], &[]);
        x = g.update(&x, &sum);
        e = g.op("Add", &[&e, &new], &[]);
    }
    let y = g.network(&x, WIDTH, 3, false);
    model_with(&g.nodes, &g.constants, &[Input { name: "x", int: false, dims: &[Some(v.len()), Some(4)] }], &[&y], false, 18)
}

/// 410 points around the mesh, 4 values in and 3 out each: to the mesh, two rounds on it, and back.
fn with_points() -> (Vec<u8>, Vec<[f64; 3]>) {
    let ((v, edges), p) = (mesh(), points(410));
    let d2 = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>();
    let mut there = Vec::new();
    for (k, q) in p.iter().enumerate() {
        let mut order: Vec<usize> = (0..v.len()).collect();
        order.sort_by(|&a, &b| d2(q, &v[a]).total_cmp(&d2(q, &v[b])));
        there.extend(order[..3].iter().map(|&m| (k as i64, m as i64)));
    }
    let back: Vec<(i64, i64)> = there.iter().map(|&(a, b)| (b, a)).collect();
    let mut g = Graph::default();
    g.lists("mesh", &edges);
    g.lists("there", &there);
    g.lists("back", &back);
    g.zeros(v.len());
    g.zeros(p.len());
    let mut q = g.network("x", 4, WIDTH, true);
    let own = g.weights(&[v.len(), 3], 1.0);
    let mut x = g.network(&own, 3, WIDTH, true);
    let f = g.weights(&[there.len(), 4], 1.0);
    let e = g.network(&f, 4, WIDTH, true);
    let (_, sum) = g.round(&e, &q, &x, "there", v.len());
    x = g.update(&x, &sum);
    let f = g.weights(&[edges.len(), 4], 1.0);
    let mut e = g.network(&f, 4, WIDTH, true);
    for _ in 0..2 {
        let (new, sum) = g.round(&e, &x, &x, "mesh", v.len());
        x = g.update(&x, &sum);
        e = g.op("Add", &[&e, &new], &[]);
    }
    let f = g.weights(&[back.len(), 4], 1.0);
    let e = g.network(&f, 4, WIDTH, true);
    let (_, sum) = g.round(&e, &x, &q, "back", p.len());
    q = g.update(&q, &sum);
    let y = g.network(&q, WIDTH, 3, false);
    let bytes = model_with(&g.nodes, &g.constants, &[Input { name: "x", int: false, dims: &[Some(p.len()), Some(4)] }], &[&y], false, 18);
    (bytes, p.into_iter().chain(v).collect())
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-sn-inherit-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn block(t: &Tensor) -> Block {
    Block { dims: t.dims.clone(), data: t.data.iter().map(|&v| v as f32).collect() }
}

/// The model's output as Dyne's run of the graph of operators gives it.
fn original(path: &Path, x: &Tensor) -> Vec<Block> {
    let g = dyne_split::opgraph::OpGraph::from_onnx_file(path, &[]).unwrap();
    dyne_split::oprun::infer(&g, core::slice::from_ref(x)).unwrap().iter().map(block).collect()
}

#[test]
fn a_model_on_a_mesh_keeps_its_output_with_the_coarse_edges_at_the_global_model() {
    let dir = scratch("mesh");
    let path = dir.join("m.onnx");
    std::fs::write(&path, on_the_mesh(3, true)).unwrap();
    let program = Program::from_onnx(&path).unwrap();
    let (vertices, edges) = (program.vertex_spaces(), program.edge_spaces());
    assert_eq!((vertices.len(), edges.len(), program.rounds()), (1, 1, 3));
    assert_eq!((program.spaces[vertices[0]].rows, program.spaces[edges[0]].rows), (258, 2040));
    let x = input(&[258, 4], 21, false);
    let want = original(&path, &x);
    let single = rows::run(&program, &Division::single(&program), &[block(&x)], Options::default()).unwrap().0;
    assert!(worst_difference(&single, &want) < 1e-5, "{}", worst_difference(&single, &want));

    let s = Settings { representatives: 18, ..Settings::default() };
    let c = convert(program.clone(), &[], &DeviceMapInput::from_nodes(4).unwrap(), &s).unwrap();
    assert_eq!((c.kind, c.conditions), (PlanKind::StructureNative, Conditions { device_mapping: true, matching: true, neighbor_only: true, global_model: true }));
    let global = c.plan.global.as_ref().unwrap();
    assert_eq!(global.representative.map(|r| (r.vertices, r.edges)), Some((18, 120)));
    assert_eq!((c.plan.guarantees.equivalence.as_str(), c.plan.guarantees.conversion.as_deref()), ("tolerance", Some("inherit")));
    assert_eq!(c.plan.guarantees.sums.as_deref(), Some("f64"));
    assert_eq!((c.plan.guarantees.stability.status.as_str(), c.plan.guarantees.stability.method.as_str()), ("not_applicable", "single_pass"));
    let (got, sent) = c.run(&[block(&x)], Options::default()).unwrap();
    assert!(worst_difference(&got, &want) <= TOLERANCE, "{}", worst_difference(&got, &want));
    common::decisions_as_interfaces(&c.plan);
    // what was sent is what the plan says, and only between its interfaces
    assert_eq!(sent, c.planned);
    assert!(sent.between.keys().all(|&(a, b)| c.plan.interfaces.iter().any(|i| (i.a, i.b) == (a.min(b), a.max(b)))));
    let t = c.plan.traffic.per_inference.unwrap();
    // the values up and the sums down of the coarse vertices that are not on the global model's device, in each of
    // the 3 rounds
    let away = (0..18).filter(|&v| c.plan.parts[c.part_of_place[v]].device != global.device).count() as u64;
    assert!(away > 0);
    assert_eq!((t.summary, t.correction), (3 * away * WIDTH as u64 * 4, 3 * away * WIDTH as u64 * 4));
    assert_eq!(t.interface, 4 * sent.between.values().sum::<u64>());
    // the structural check, on this division and on wrong ones
    let pairs: Vec<(usize, usize)> = c.plan.interfaces.iter().map(|i| (i.a, i.b)).collect();
    let wiring = |d: &Division, pairs: &[(usize, usize)], r: &[usize]| inherit::wiring(&c.program, d, &c.part_of_place, pairs, r);
    assert_eq!(wiring(&c.division, &pairs, &c.representatives), None);
    assert!(wiring(&c.division, &pairs[1..], &c.representatives).unwrap().contains("no interface"));
    assert!(wiring(&c.division, &pairs, &c.representatives[1..]).unwrap().contains("not a representative"));
    let mut wrong = c.division.clone();
    let moved = wrong.parts[0].rows[edges[0]].pop().unwrap();
    assert!(wiring(&wrong, &pairs, &c.representatives).unwrap().contains("by no one"));
    wrong.parts[1].rows[edges[0]].push(moved);
    assert!(wiring(&wrong, &pairs, &c.representatives).unwrap().contains("which goes into part 0"));
    // the same division gives the same bits; without the corrections the output is another one
    assert_eq!(c.run(&[block(&x)], Options::default()).unwrap().0, got);
    let without = c.run(&[block(&x)], Options { without_corrections: true }).unwrap().0;
    assert!(worst_difference(&without, &want) > 100.0 * TOLERANCE);
    assert_eq!(dyne_split::plan::PartitionPlan::from_json(&c.plan.to_json()).unwrap(), c.plan);

    // too many representatives; and none at all: that is refused unless the global model is forbidden, and then the
    // kind says so
    let limit = Settings { representative_limit: Rational::new(1, 15).unwrap(), ..s.clone() };
    let e = convert(program.clone(), &[], &DeviceMapInput::from_nodes(4).unwrap(), &limit).unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.to_json().contains("representative_limit"));
    let e = convert(program.clone(), &[], &DeviceMapInput::from_nodes(4).unwrap(), &Settings::default()).unwrap_err();
    assert_eq!(e.code.as_str(), "E_GLOBAL_WITHOUT_COARSE");
    let forbid = Settings { global: GlobalSetting::Forbid, ..Settings::default() };
    let e = convert(program.clone(), &[], &DeviceMapInput::from_nodes(4).unwrap(), &Settings { representatives: 18, ..forbid.clone() }).unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains("--global"), "{}", e.message);
    let c = convert(program, &[], &DeviceMapInput::from_nodes(4).unwrap(), &forbid).unwrap();
    assert_eq!((c.kind, c.conditions.global_model, c.plan.global.is_none()), (PlanKind::Distributed, false, true));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Fewer exchanges on the mesh: the values are those of the same model written out with the last exchange's values, and
/// what is sent falls as the plan says.
/// The coarse edges are computed on the device that the map names, which has no small model (issue #584).
#[test]
fn the_global_model_is_on_the_device_the_map_names() {
    let path = scratch("named").join("m.onnx");
    std::fs::write(&path, on_the_mesh(3, true)).unwrap();
    let program = Program::from_onnx(&path).unwrap();
    let yaml = "global_model: big\nnetworks:\n  - {id: lan, kind: wired, devices: [n0, n1, n2, big, screen]}\ndevices:\n  - {id: n0, class: cpu}\n  - {id: n1, class: cpu}\n  - {id: n2, class: cpu}\n  - {id: big, class: gpu, parts: false}\n  - {id: screen, class: cpu, parts: false}\n";
    let s = Settings { representatives: 18, ..Settings::default() };
    let c = convert(program.clone(), &[], &DeviceMapInput::from_yaml(yaml).unwrap(), &s).unwrap();
    assert_eq!((c.kind, c.plan.global.as_ref().unwrap().device.as_str()), (PlanKind::StructureNative, "big"));
    assert!(c.plan.parts.len() == 3 && c.plan.parts.iter().all(|p| p.device.starts_with('n')));
    // the same division on three devices without the two: only where the global model is differs
    let three = convert(program, &[], &DeviceMapInput::from_yaml(&yaml.replace(", big, screen", "").replace("global_model: big\n", "").lines().filter(|l| !l.contains("id: big") && !l.contains("id: screen")).map(|l| format!("{l}\n")).collect::<String>()).unwrap(), &s).unwrap();
    assert_eq!(c.plan.parts.iter().map(|p| &p.units).collect::<Vec<_>>(), three.plan.parts.iter().map(|p| &p.units).collect::<Vec<_>>());
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

#[test]
fn in_a_round_without_an_exchange_the_last_values_are_used() {
    let dir = scratch("every");
    let (path, other) = (dir.join("m.onnx"), dir.join("written-out.onnx"));
    std::fs::write(&path, on_the_mesh(5, true)).unwrap();
    let program = Program::from_onnx(&path).unwrap();
    let (x, devices) = (input(&[258, 4], 24, false), DeviceMapInput::from_nodes(4).unwrap());
    let of = |sending: Sending| convert(program.clone(), &[], &devices, &Settings { representatives: 18, sending, ..Settings::default() }).unwrap();
    let full = of(Sending::default());
    let edges = program.edge_spaces()[0];
    let mut worker = vec![4; program.spaces[edges].rows];
    full.division.parts.iter().enumerate().for_each(|(p, w)| w.rows[edges].iter().for_each(|&e| worker[e as usize] = p));
    let (whole, _) = full.run(&[block(&x)], Options::default()).unwrap();
    let mut seen = vec![whole.clone()];
    // (5 rounds: an exchange in rounds 1, 3 and 5, or in 1 and 5, or in the first alone)
    for (neighbors, global, counts) in [(1, 1, (5, 5)), (2, 1, (3, 5)), (4, 1, (2, 5)), (2, 2, (3, 3)), (4, 4, (2, 2)), (1, 2, (5, 3)), (9, 9, (1, 1))] {
        let c = of(Sending { neighbors, global, half: false });
        let (got, sent) = c.run(&[block(&x)], Options::default()).unwrap();
        assert_eq!((&sent, c.part_of_place == full.part_of_place), (&c.planned, true));
        std::fs::write(&other, with_older_values(5, &full.part_of_place, &worker, 4, neighbors as usize, global as usize)).unwrap();
        let want = original(&other, &x);
        assert!(worst_difference(&got, &want) < 2e-5, "{neighbors} {global}: {}", worst_difference(&got, &want));
        if (neighbors, global) != (1, 1) {
            assert!(seen.iter().all(|s| worst_difference(&got, s) > 1e-3), "{neighbors} {global}: the values of another row");
            seen.push(got);
        }
        let (now, all) = (c.plan.traffic.per_inference.unwrap(), full.plan.traffic.per_inference.unwrap());
        assert_eq!((5 * now.interface, 5 * now.summary, 5 * now.correction), (counts.0 * all.interface, counts.1 * all.summary, counts.1 * all.correction));
        // in 16 bits: half the bytes, nearly the same values, and the same conditions of the kind
        let h = of(Sending { neighbors, global, half: true });
        let (rounded, sent) = h.run(&[block(&x)], Options::default()).unwrap();
        let t = h.plan.traffic.per_inference.unwrap();
        assert_eq!((2 * t.interface, 2 * t.summary, 2 * t.correction, sent.clipped), (now.interface, now.summary, now.correction, 0));
        let off = worst_difference(&rounded, &c.run(&[block(&x)], Options::default()).unwrap().0);
        assert!(off > 1e-6 && off < 1e-2, "{off}");
        assert_eq!((h.kind, h.conditions), (full.kind, full.conditions));
        let r = h.plan.round_exchange.as_ref().unwrap();
        assert_eq!((r.neighbors_every, r.global_every, r.numbers.as_str()), (neighbors, global, "f16"));
        assert_eq!((h.plan.guarantees.equivalence.as_str(), h.plan.guarantees.equivalence_tolerance), ("task_metric", None));
        common::decisions_as_interfaces(&h.plan);
    }
    assert_eq!((full.plan.round_exchange.is_none(), full.plan.to_json().contains("round_exchange")), (true, false));
    // rounds with rows of their own for the edges are rounds of the same edges
    std::fs::write(&path, on_the_mesh(3, false)).unwrap();
    let c = convert(Program::from_onnx(&path).unwrap(), &[], &devices, &Settings { representatives: 18, sending: Sending { neighbors: 2, global: 2, half: false }, ..Settings::default() }).unwrap();
    let (_, sent) = c.run(&[block(&x)], Options::default()).unwrap();
    assert_eq!((sent.by_edges.values().filter(|&&n| n > 0).count(), &sent), (2, &c.planned));
    assert!(convert(program, &[], &devices, &Settings { representatives: 18, sending: Sending { neighbors: 0, ..Default::default() }, ..Settings::default() }).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The same by the command: it asks for data, records the measure, and the directory is verified and run.
#[test]
fn a_conversion_that_sends_less_records_its_measure() {
    let dir = scratch("less");
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let (path, places, out) = (dir.join("m.onnx"), dir.join("places.txt"), dir.join("out"));
    let (bytes, positions) = with_points();
    std::fs::write(&path, bytes).unwrap();
    std::fs::write(&places, positions.iter().enumerate().map(|(k, p)| format!("place {k} {} {} {}\n", p[0], p[1], p[2])).collect::<String>()).unwrap();
    let main = |a: &[&str]| dyne_split::commands::main(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    let convert = |more: &[&str], out: &Path| main(&[&["partition", &s(&path), "--devices", "4", "--ai-mode", "structure-native", "--representatives", "18", "--places-file", &s(&places), "-o", &s(out)][..], more].concat());
    // two samples, with the right outputs and without
    let xs = [input(&[410, 4], 25, false), input(&[410, 4], 26, false)];
    let line = |v: &[f64]| v.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(" ");
    let with: String = xs.iter().map(|x| line(&x.data) + " " + &line(&original(&path, x)[0].data.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()) + "\n").collect();
    let without: String = xs.iter().map(|x| line(&x.data) + "\n").collect();
    std::fs::write(dir.join("one.txt"), with.lines().next().unwrap()).unwrap();
    std::fs::write(dir.join("with.txt"), with).unwrap();
    std::fs::write(dir.join("without.txt"), without).unwrap();
    let less = ["--exchange-every", "2", "--global-exchange-every", "2", "--exchange-format", "f16"];
    let e = convert(&less, &out).unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains("--data"), "{}", e.message);
    let value = |data: &str| {
        let printed = convert(&[&less[..], &["--data", &s(&dir.join(data))]].concat(), &out).unwrap();
        assert!(printed.contains("neighbours exchange every 2 and the global model every 2 rounds, numbers sent in f16") && printed.contains("an approximation"), "{printed}");
        let plan = inherit::read_dir(&out).unwrap().0;
        assert_eq!(expected_plan(&out, &plan).unwrap(), plan);
        main(&["verify", &s(&out)]).unwrap();
        plan.guarantees.task_metric.unwrap().value.parse::<f64>().unwrap()
    };
    // (a single sample is enough: nothing is trained)
    assert!(value("one.txt") > 0.5);
    let (a, b) = (value("with.txt"), value("without.txt"));
    assert!(a < 0.99999 && a > 0.5 && (a - b).abs() < 1e-5, "{a} {b}");
    // the run sends what the plan says, tells the encoder, the mesh and the decoder apart, and does not claim to agree
    std::fs::write(dir.join("input_0.pb"), xs[0].to_bytes()).unwrap();
    let r = dyne_split::commands::run(&out, &dyne_split::commands::RunSettings { inputs: Some(dir.clone()), verify_single: true, ..Default::default() }).unwrap();
    let plan = inherit::read_dir(&out).unwrap().0;
    common::assert_traffic_as_planned(&plan, &r);
    assert!(r.equal_to_single.is_none() && r.text.contains("an approximation: not everything is sent") && r.text.contains("sent as the largest one: 0"), "{}", r.text);
    let sets: Vec<u64> = r.text.lines().filter(|l| l.starts_with("of the bytes between small models")).map(|l| l.rsplit(' ').next().unwrap().parse().unwrap()).collect();
    assert_eq!((sets.len(), sets.iter().sum::<u64>()), (3, plan.traffic.per_inference.unwrap().interface));
    // a plan that says it sends otherwise than the files do, or that claims to agree with the original
    let good = std::fs::read_to_string(out.join("plan.json")).unwrap();
    for (from, to) in [("\"neighbors_every\":2", "\"neighbors_every\":1"), ("\"numbers\":\"f16\"", "\"numbers\":\"f32\"")] {
        assert!(good.contains(from));
        std::fs::write(out.join("plan.json"), good.replacen(from, to, 1)).unwrap();
        assert_eq!(main(&["verify", &s(&out)]).unwrap_err().code.as_str(), "E_PLAN_INVALID", "{from}");
    }
    std::fs::write(out.join("plan.json"), good).unwrap();
    // the defaults, written out, are the conversion without these options
    let (plain, same) = (dir.join("plain"), dir.join("same"));
    convert(&[], &plain).unwrap();
    convert(&["--exchange-every", "1", "--global-exchange-every", "1", "--exchange-format", "f32"], &same).unwrap();
    for file in ["plan.json", inherit::FILE, "parts/part-0000.json"] {
        assert_eq!(std::fs::read(plain.join(file)).unwrap(), std::fs::read(same.join(file)).unwrap());
    }
    for more in [["--exchange-every", "0"], ["--exchange-format", "f64"], ["--global-exchange-every", "x"], ["--data", "with.txt"]] {
        let e = convert(&more, &plain).unwrap_err();
        assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains(more[0]), "{}", e.message);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A device map of four devices in a row, each wired to the next.
fn row() -> String {
    let mut yaml = "version: 1\nnetworks:\n".to_string();
    (0..3).for_each(|k| yaml += &format!("  - id: w{k}\n    kind: wired\n    devices: [d{k}, d{}]\n", k + 1));
    yaml += "devices:\n";
    (0..4).for_each(|k| yaml += &format!("  - id: d{k}\n    class: cpu\n"));
    yaml
}

#[test]
fn edges_between_devices_that_do_not_talk_go_to_the_global_model() {
    let dir = scratch("row");
    let path = dir.join("m.onnx");
    std::fs::write(&path, on_the_mesh(2, false)).unwrap();
    let yaml = row();
    // the limit is one on the declared vertices: 18 of 258, whatever the devices add
    let s = Settings { representatives: 18, ..Settings::default() };
    let c = convert(Program::from_onnx(&path).unwrap(), &[], &DeviceMapInput::from_yaml(&yaml).unwrap(), &s).unwrap();
    let x = input(&[258, 4], 22, false);
    let (got, sent) = c.run(&[block(&x)], Options::default()).unwrap();
    assert!(worst_difference(&got, &original(&path, &x)) <= TOLERANCE);
    let beyond = c.plan.global.as_ref().unwrap().representative.unwrap();
    // each round has rows of its own for the edges, and an edge still counts once
    assert_eq!(c.program.edge_spaces().len(), 2);
    let apart: usize = c.decided.dropped.len();
    assert!(beyond.edges <= 120 + 2 * apart as u64 && beyond.edges >= 120, "{} edges, {apart} pairs apart", beyond.edges);
    assert_eq!(c.kind, PlanKind::StructureNative);
    assert!(sent.between.keys().all(|&(a, b)| c.decided.are_neighbors(a, b)));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn two_sets_of_vertices_are_converted_by_the_command_and_run_from_the_directory() {
    let dir = scratch("points");
    let (path, places, out) = (dir.join("m.onnx"), dir.join("places.txt"), dir.join("out"));
    let (bytes, positions) = with_points();
    std::fs::write(&path, bytes).unwrap();
    let text: String = positions.iter().enumerate().map(|(k, p)| format!("place {k} {} {} {}\n", p[0], p[1], p[2])).collect();
    std::fs::write(&places, text).unwrap();
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let command = |more: &[&str]| {
        let args = ["partition", &s(&path), "--devices", "4", "--ai-mode", "structure-native", "--representatives", "18", "-o", &s(&out)].iter().chain(more).map(|a| a.to_string()).collect::<Vec<_>>();
        dyne_split::commands::main(&args)
    };
    // the positions say which vertex of the mesh a point is nearest to
    assert_eq!(command(&[]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let printed = command(&["--places-file", &s(&places)]).unwrap();
    assert!(printed.contains("kind structure_native") && printed.contains("120 edges between 18 vertices"), "{printed}");
    let (plan, program, division) = inherit::read_dir(&out).unwrap();
    assert_eq!(program.vertex_spaces().iter().map(|&s| program.spaces[s].rows).collect::<Vec<_>>(), [410, 258]);
    // every point is where its nearest vertex is
    let part = plan.part_of_units(668).unwrap();
    let d2 = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|c| (a[c] - b[c]).powi(2)).sum::<f64>();
    for k in 0..410 {
        let near = (410..668).min_by(|&a, &b| d2(&positions[k], &positions[a]).total_cmp(&d2(&positions[k], &positions[b]))).unwrap();
        assert_eq!(part[k], part[near], "point {k}");
    }
    // the graph beside the plan holds every vertex of both sets, and the plan passes the check of its directory
    let graph = dyne_split::dcg::read_file(&out.join("graph.dcg")).unwrap();
    assert_eq!(graph.units().len(), 668);
    let checked = dyne_split::commands::main(&["verify", &s(&out)].map(str::to_string)).unwrap();
    assert!(checked.contains("4 parts") && checked.contains("the split keeps the mandatory rules") && !checked.contains("not evaluated"), "{checked}");
    // so does one whose devices do not all talk to each other: the edges the global model takes are not in its graph
    let (map, in_row) = (dir.join("row.yaml"), dir.join("in-row"));
    std::fs::write(&map, row()).unwrap();
    let main = |a: &[&str]| dyne_split::commands::main(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    main(&["partition", &s(&path), "--devices", &s(&map), "--ai-mode", "structure-native", "--representatives", "18", "--places-file", &s(&places), "-o", &s(&in_row)]).unwrap();
    main(&["verify", &s(&in_row)]).unwrap();
    // what a device's sensor says of a vertex that another device computes is counted, 11 bytes in one of the inferences
    let (owner, other) = (plan.parts[part[500]].device.clone(), plan.parts[(part[500] + 1) % 4].device.clone());
    std::fs::write(&places, format!("{}reads 500 {other} 11\nreads 500 {owner} 90\n", std::fs::read_to_string(&places).unwrap())).unwrap();
    let seen = dir.join("seen");
    let printed = main(&["partition", &s(&path), "--devices", "4", "--ai-mode", "structure-native", "--representatives", "18", "--places-file", &s(&places), "--rate-hz", "1", "-o", &s(&seen)]).unwrap();
    assert!(printed.contains("; 11 that devices work out from their sensors"), "{printed}");
    main(&["verify", &s(&seen)]).unwrap();
    // a place in no part and a device twice are found
    let good = std::fs::read_to_string(out.join("plan.json")).unwrap();
    for change in [|p: &mut dyne_split::plan::PartitionPlan| p.parts[0].units[0].0 += 1, |p: &mut dyne_split::plan::PartitionPlan| p.parts[1].device = p.parts[0].device.clone()] {
        let mut wrong = plan.clone();
        change(&mut wrong);
        std::fs::write(out.join("plan.json"), wrong.to_json()).unwrap();
        assert!(dyne_split::commands::verify(&out).is_err());
    }
    // and so is a graph that does not hold the vertices the plan divides
    let (whole, other) = (std::fs::read(out.join("graph.dcg")).unwrap(), dyne_split::entries::dense_network(&[2, 3], &|_, _, _| 1.0, Rational::ONE).unwrap());
    std::fs::write(out.join("graph.dcg"), dyne_split::dcg::to_text(&other)).unwrap();
    let mut wrong = plan.clone();
    wrong.input.graph_sha256 = dyne_split::dcg::sha256_hex(&other);
    std::fs::write(out.join("plan.json"), wrong.to_json()).unwrap();
    assert_eq!(dyne_split::commands::verify(&out).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    std::fs::write(out.join("graph.dcg"), whole).unwrap();
    std::fs::write(out.join("plan.json"), good).unwrap();
    // every edge is computed once
    for e in program.edge_spaces() {
        let mut all: Vec<u32> = division.parts.iter().chain(&division.global).flat_map(|w| w.rows[e].iter().copied()).collect();
        all.sort_unstable();
        assert_eq!(all, (0..program.spaces[e].rows as u32).collect::<Vec<_>>());
        assert!(matches!(program.spaces[e].kind, Rows::Edges { .. }));
    }
    let x = input(&[410, 4], 23, false);
    std::fs::write(dir.join("input_0.pb"), x.to_bytes()).unwrap();
    let printed = dyne_split::commands::main(&["run", &s(&out), "--inputs", &s(&dir), "--outputs", &s(&dir), "--verify-single"].map(str::to_string)).unwrap();
    assert!(printed.contains("weights inherited: 4 small models, 4 rounds") && printed.trim_end().ends_with("yes"), "{printed}");
    let got = block(&Tensor::from_file(dir.join("output_0.pb")).unwrap());
    assert!(worst_difference(&[got], &original(&path, &x)) <= TOLERANCE);
    // a folder of folders of inputs
    for name in ["2", "10"] {
        std::fs::create_dir_all(dir.join("sets").join(name)).unwrap();
        std::fs::copy(dir.join("input_0.pb"), dir.join("sets").join(name).join("input_0.pb")).unwrap();
    }
    let printed = dyne_split::commands::main(&["run", &s(&out), "--inputs", &s(&dir.join("sets")), "--outputs", &s(&dir.join("res"))].map(str::to_string)).unwrap();
    assert!(printed.contains("2 inferences"), "{printed}");
    // the traffic of two inferences, per second, is that of one: the plan's, on both device maps
    for d in [&out, &in_row] {
        let two = dyne_split::commands::RunSettings { inputs: Some(dir.join("sets")), ..Default::default() };
        let plan = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(d.join("plan.json")).unwrap()).unwrap();
        common::decisions_as_interfaces(&plan);
        common::assert_traffic_as_planned(&plan, &dyne_split::commands::run(d, &two).unwrap());
        assert!(!plan.traffic.total.summary.is_zero());
    }
    assert_eq!(std::fs::read(dir.join("res/10/output_0.pb")).unwrap(), std::fs::read(dir.join("output_0.pb")).unwrap());
    // the realtime mode: the inputs in the folders are those of the steps; the first step waits for everybody
    let live = dir.join("live");
    main(&["partition", &s(&path), "--devices", "4", "--ai-mode", "structure-native", "--representatives", "18", "--places-file", &s(&places), "--mode", "realtime", "--rate-hz", "10", "-o", &s(&live)]).unwrap();
    main(&["verify", &s(&live)]).unwrap();
    let plan = std::fs::read_to_string(live.join("plan.json")).unwrap();
    assert!(plan.contains("\"mode\":\"realtime\"") && plan.contains("\"status\":\"not_applicable\"") && plan.contains("are about the synchronous mode"), "{plan}");
    let printed = main(&["run", &s(&live), "--inputs", &s(&dir.join("sets")), "--outputs", &s(&dir.join("live-res"))]).unwrap();
    assert!(printed.contains("2 steps, 10 per second") && printed.contains("largest 0e0"), "{printed}");
    assert_eq!(Tensor::from_file(dir.join("live-res/output_0.pb")).unwrap().data, Tensor::from_file(dir.join("output_0.pb")).unwrap().data);
    std::fs::write(dir.join("runtime.yaml"), "message_delay_s: 0.15\n").unwrap();
    let printed = main(&["run", &s(&live), "--runtime", &s(&dir.join("runtime.yaml"))]).unwrap();
    assert!(printed.contains("32 steps") && printed.contains("up to 1 steps old") && !printed.contains("mean 0e0"), "{printed}");
    // the parts compute with the model's own weights: only a physics solver can give a part's outputs (tests/sn_strip.rs), and it
    // needs to know which number is which value
    let e = main(&["replace", &s(&out), "--part", "0", "--solver", "heat.toml"]).unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains("--values"), "{}", e.message);
    for option in [["--solver", "net.dynm"], ["--artifact", "part.json"]] {
        let e = main(&["replace", &s(&out), "--part", "0", option[0], option[1]]).unwrap_err();
        assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.message.contains("inherit"), "{}", e.message);
    }
    // drawn inputs, by the seed (their statistics hold the values)
    let values = |seed: &str| {
        let stats = dir.join("stats.json");
        main(&["run", &s(&out), "--input-seed", seed, "--stats", &s(&stats)]).unwrap();
        std::fs::read_to_string(stats).unwrap()
    };
    assert_ne!(values("2"), values("3"));
    // without a global model, when that is asked for: a distributed model, and its directory passes the check
    let alone = dir.join("alone");
    main(&["partition", &s(&path), "--devices", "4", "--ai-mode", "structure-native", "--global", "forbid", "--places-file", &s(&places), "-o", &s(&alone)]).unwrap();
    main(&["verify", &s(&alone)]).unwrap();
    assert_eq!(inherit::read_dir(&alone).unwrap().0.kind, "distributed");
    // the plan made again from the files is the plan, with all devices joined, in a row and without a global model
    for d in [&out, &in_row, &alone] {
        let plan = inherit::read_dir(d).unwrap().0;
        assert_eq!(expected_plan(d, &plan).unwrap(), plan, "{}", d.display());
        let mut other = plan.clone();
        other.parts[0].memory_bytes -= 1;
        assert_ne!(expected_plan(d, &other).unwrap(), other);
        let d_of = d;
        if let Some(d) = plan.decisions.iter().position(|d| d.interface.is_some()) {
            let mut other = plan.clone();
            other.decisions[d].evidence[0].1 += "0";
            assert!(expected_plan(d_of, &other).is_err());
        }
        // a file of a part, which no run reads
        let file = d.join("parts/part-0002.json");
        let text = std::fs::read_to_string(&file).unwrap();
        std::fs::write(&file, text.replace("f32", "f16")).unwrap();
        assert_eq!(expected_plan(d, &plan).unwrap_err().code.as_str(), "E_PLAN_INVALID");
        std::fs::write(&file, text).unwrap();
    }
    // a device that was observed to be lost since does not stop an ordinary run
    let written = std::fs::read_to_string(out.join("resource.yaml")).unwrap();
    let mut resource = dyne_split::resource::Resource::parse(&written).unwrap();
    resource.set_alive("node3", false).unwrap();
    std::fs::write(out.join("resource.yaml"), resource.to_yaml()).unwrap();
    main(&["run", &s(&out)]).unwrap();
    std::fs::write(out.join("resource.yaml"), written).unwrap();
    // another model in the place of the one that was converted
    let model = std::fs::read(out.join("model.onnx")).unwrap();
    std::fs::write(&path, on_the_mesh(2, true)).unwrap();
    std::fs::copy(&path, out.join("model.onnx")).unwrap();
    assert!(inherit::read_dir(&out).is_err());
    let mut touched = model.clone();
    let at = touched.windows(4).rposition(|w| w == 0.5f32.to_le_bytes() || w[3] == 0x3e).unwrap();
    touched[at] ^= 1;
    std::fs::write(out.join("model.onnx"), &touched).unwrap();
    let e = inherit::read_dir(&out).unwrap_err();
    assert!(e.code.as_str() == "E_PLAN_INVALID" && e.message.contains("model.onnx"), "{}", e.message);
    std::fs::write(out.join("model.onnx"), model).unwrap();
    // a global model that would read a vertex that is not a representative one, with a fresh hash in the plan
    let (text, json) = (std::fs::read_to_string(out.join(inherit::FILE)).unwrap(), std::fs::read_to_string(out.join("plan.json")).unwrap());
    let fewer = text.replacen("\"representatives\":[[410,427]]", "\"representatives\":[[411,427]]", 1);
    assert_ne!(fewer, text);
    let sha = |t: &str| dyne_split::sha256::sha256_hex(t.as_bytes());
    std::fs::write(out.join(inherit::FILE), &fewer).unwrap();
    std::fs::write(out.join("plan.json"), json.replace(&sha(&text), &sha(&fewer))).unwrap();
    assert!(inherit::read_dir(&out).unwrap_err().message.contains("not a representative"));
    std::fs::write(out.join(inherit::FILE), &text).unwrap();
    std::fs::write(out.join("plan.json"), json).unwrap();
    // a changed division stops the run; training instead of inheriting asks for data
    std::fs::write(out.join(inherit::FILE), std::fs::read_to_string(out.join(inherit::FILE)).unwrap() + " ").unwrap();
    assert_eq!(inherit::read_dir(&out).unwrap_err().code.as_str(), "E_PLAN_INVALID");
    // what a conversion that keeps the weights does not read is refused by its name, and so is what the other one
    // does not read
    for more in [&["--target", "kind=wave,c=1,dt=1,spacing=1"][..], &["--data", "pairs.txt"], &["--recurrent"], &["--allow-unverified"], &["--max-steps", "3"], &["--recovery", "none"], &["--replicas", "2"], &["--fallback", "auto"]] {
        let e = command(&[more, &["--places-file", &s(&places)]].concat()).unwrap_err();
        assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains(more[0]), "{}", e.message);
    }
    let e = command(&["--convert-mode", "train", "--data", "pairs.txt", "--places-file", &s(&places)]).unwrap_err();
    assert!(e.code.as_str() == "E_BAD_INPUT" && e.message.contains("--representatives"), "{}", e.message);
    assert!(command(&["--convert-mode", "train", "--places-file", &s(&places)]).is_err());
    assert_eq!(command(&["--convert-mode", "other"]).unwrap_err().code.as_str(), "E_BAD_INPUT");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_graph_of_another_form_is_refused_with_its_node() {
    let dir = scratch("other");
    let path = dir.join("m.onnx");
    let refuse = |nodes: &[Vec<u8>], constants: &[Vec<u8>], reason: &str| {
        std::fs::write(&path, model_with(nodes, constants, &[Input { name: "x", int: false, dims: &[Some(4), Some(3)] }], &["y"], false, 18)).unwrap();
        let e = Program::from_onnx(&path).unwrap_err();
        assert!(e.code.as_str() == "E_MODE_UNSUPPORTED" && e.to_json().contains(reason), "{}", e.to_json());
    };
    let w = tensor("w", &[3, 3], &[0.5; 9], false);
    refuse(&[node("MatMul", &["x", "w"], "y", &[])], core::slice::from_ref(&w), "no edges are added up");
    refuse(&[node("ReduceSum", &["x", "a"], "y", &[])], &[int_tensor("a", &[1], &[0])], "along the rows");
    refuse(&[node("Softmax", &["x"], "y", &[])], &[], "Softmax");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn it_computes_in_the_models_own_format_on_every_device() {
    let dir = scratch("format");
    let (path, places) = (dir.join("m.onnx"), dir.join("places.txt"));
    let (bytes, positions) = with_points();
    std::fs::write(&path, bytes).unwrap();
    std::fs::write(&places, positions.iter().enumerate().map(|(k, p)| format!("place {k} {} {} {}\n", p[0], p[1], p[2])).collect::<String>()).unwrap();
    let base = ["partition", path.to_str().unwrap(), "--ai-mode", "structure-native", "--representatives", "18", "--places-file", places.to_str().unwrap()].map(str::to_string);
    common::computes_in_its_own_format(&dir, &base, 4, "f32");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The real-time mode (issue #590): late and lost messages are replaced by the last ones of the same round, and a use in which
/// everything came is the synchronous one again.
#[test]
fn late_messages_are_replaced_by_the_last_ones() {
    use dyne_split::sn::{mailbox::all_late, realtime::{moving, series, Given, Model, Rows}};
    let path = scratch("late").join("m.onnx");
    std::fs::write(&path, on_the_mesh(3, true)).unwrap();
    let program = Program::from_onnx(&path).unwrap();
    for sending in [rows::Sending::default(), rows::Sending { neighbors: 2, ..Default::default() }] {
        let c = convert(program.clone(), &[], &DeviceMapInput::from_nodes(4).unwrap(), &Settings { representatives: 18, sending, ..Settings::default() }).unwrap();
        let model = Rows { program: c.program, division: c.division };
        let of = |step: u64| Ok(moving(&[258 * 4], 3, step));
        common::late_messages("mesh", &model, &Given::Series(&of));
        // (only losses)
        let mut same = Vec::new();
        let r = series(&model, &Given::Series(&of), 60, all_late(model.workers(), 0), 0.01, 2, &mut |_, a, b| same.push(common::bits_of(a) == common::bits_of(b))).unwrap();
        assert!([true, false].iter().all(|w| r.in_time.iter().skip(1).filter(|t| *t == w).count() > 3), "{:?}", r.in_time);
        assert_eq!(same, r.in_time);
    }
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
}

/// A device is lost while the conversion is used and comes back later (issue #629): the devices that are left divide the
/// same weights again and go on, the answers stay those of the original model within the tolerance, and with the device
/// back the plan and the answers' bits are those of a run in which nothing happened.
#[test]
fn a_lost_device_changes_the_division_and_not_the_answers() {
    let dir = scratch("lost");
    let (path, out, stats) = (dir.join("m.onnx"), dir.join("out"), dir.join("stats.json"));
    std::fs::write(&path, on_the_mesh(3, true)).unwrap();
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let main = |a: &[&str]| dyne_split::commands::main(&a.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    let map = dir.join("device.yaml");
    std::fs::write(&map, "global_model: [big, n2]\nnetworks:\n  - {id: lan, kind: wired, devices: [n0, n1, n2, big]}\ndevices:\n  - {id: n0, class: cpu}\n  - {id: n1, class: cpu}\n  - {id: n2, class: cpu}\n  - {id: big, class: gpu, parts: false}\n").unwrap();
    main(&["partition", &s(&path), "--devices", &s(&map), "--ai-mode", "structure-native", "--representatives", "18", "-o", &s(&out)]).unwrap();
    let planned = dyne_split::plan::PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    assert_eq!(planned.global.as_ref().unwrap().device, "big");
    let run = |runtime: &str, more: &[&str]| {
        std::fs::write(dir.join("runtime.yaml"), runtime).unwrap();
        let (out, rt, stats) = (s(&out), s(&dir.join("runtime.yaml")), s(&stats));
        main(&[&["run", &out, "--runtime", &rt, "--steps", "9", "--input-seed", "5", "--stats", &stats, "--verify-single"][..], more].concat())
    };
    let answers = |t: &str| t.lines().filter(|l| l.starts_with("use ")).map(str::to_string).collect::<Vec<_>>();
    let calm = run("step_s: 0.1\n", &[]).unwrap();
    assert!(calm.contains("within the tolerance") && calm.contains(": yes") && calm.contains("self-healing: 0 switches"), "{calm}");
    assert!(std::fs::read_to_string(&stats).unwrap().contains(&format!("\"traffic\":{}", planned.traffic.to_json())));
    assert_eq!(answers(&calm).len(), 9);
    // a device with a small model, and the one with the global model
    for lost in ["n1", "big"] {
        let t = run(&format!("step_s: 0.1\nevents:\n  - {{step: 3, stop_device: {lost}}}\n  - {{at_s: 1.0, start_device: {lost}}}\n"), &[]).unwrap();
        assert!(t.contains(": yes") && !t.contains(": NO") && t.contains("self-healing: 2 switches") && t.contains("9 steps computed"), "{lost}: {t}");
        let (a, b) = (answers(&t), answers(&calm));
        assert_eq!((a.len(), &a[..3], a.last()), (9, &b[..3], b.last()), "{lost}: {t}");
        let json = std::fs::read_to_string(&stats).unwrap();
        assert!(json.contains("\"cause\":\"device_lost\"") && json.contains("\"cause\":\"device_returned\""), "{json}");
    }
    // where the map names no other device for the global model, the others wait for the one that has it
    std::fs::write(&map, std::fs::read_to_string(&map).unwrap().replace("[big, n2]", "big")).unwrap();
    main(&["partition", &s(&path), "--devices", &s(&map), "--ai-mode", "structure-native", "--representatives", "18", "-o", &s(&out)]).unwrap();
    let t = run("step_s: 0.1\nevents:\n  - {step: 3, stop_device: big}\n  - {at_s: 2.0, start_device: big}\n", &[]).unwrap();
    assert!(t.contains("self-healing: 0 switches") && answers(&t) == answers(&calm), "{t}");
    assert!(!std::fs::read_to_string(&stats).unwrap().contains("no_global"));
    // what such a run cannot do is said
    for (runtime, more) in [("step_s: 0.1\n", &["--record", "r"][..]), ("on_loss: go_on\n", &[][..])] {
        assert_eq!(run(runtime, more).unwrap_err().code.as_str(), "E_MODE_UNSUPPORTED", "{runtime} {more:?}");
    }
    std::fs::write(out.join("replaced.json"), "{}\n").unwrap();
    assert!(run("step_s: 0.1\n", &[]).unwrap_err().message.contains("solver"));
    std::fs::remove_dir_all(&dir).unwrap();
}
