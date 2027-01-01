//! A graph whose global model is no unit (issue #603): every part sends it a few numbers and gets a few back, as a sum
//! over all parts that everybody needs. First use: every board predicts its own places with constant velocity, and the one
//! global model adds up three numbers per board and returns a position to all of them.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use dyne_split::coupling::{Coupling, CouplingGraph, Field, FieldRole, Kind, Reach, Reduction, Timescale, Unit};
use dyne_split::dcg;
use dyne_split::plan::PartitionPlan;
use dyne_split::rational::Rational;

/// 14 × 9 patches, each predicted from its own values and its neighbours', four times a second.
fn patches() -> CouplingGraph {
    let (nx, ny) = (14u64, 9u64);
    let rate = Rational::from_int(4);
    let units = (0..nx * ny)
        .map(|i| {
            let mut u = Unit::new(i, 0, 2000, 72, rate);
            u.pos = Some([0.3 * ((i % nx) as f64 + 0.5), 0.3 * ((i / nx) as f64 + 0.5), 0.0]);
            u
        })
        .collect();
    let near = |i: u64| [(i >= nx).then(|| i - nx), (i % nx > 0).then(|| i - 1), (i % nx + 1 < nx).then(|| i + 1), (i + nx < nx * ny).then(|| i + nx)].into_iter().flatten();
    let couplings = (0..nx * ny).flat_map(|i| near(i).map(move |j| Coupling::new(j, i, Rational::ONE, Timescale::Inf, Kind::Info, 9))).collect();
    CouplingGraph::new(vec![Field::new(0, Reach::Finite { hops: 1 })], units, couplings).unwrap()
}

const SUMS: Reduction = Reduction { up: 3, down: 2, bytes: 4, every: 1 };

#[test]
fn six_boards_and_one_global_model_are_a_structure_native_model() {
    let dir = std::env::temp_dir().join(format!("dyne-reduction-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let dyne = |args: &str| {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_dyne")).current_dir(&dir).args(args.split_whitespace()).output().unwrap();
        let text = |b: &[u8]| String::from_utf8_lossy(b).replace('\r', "");
        if o.status.success() { Ok(text(&o.stdout)) } else { Err(text(&o.stderr)) }
    };
    std::fs::write(dir.join("with.dcg"), dcg::to_text(&patches().with_reduction(Some(SUMS)).unwrap())).unwrap();
    std::fs::write(dir.join("without.dcg"), dcg::to_text(&patches())).unwrap();
    let board = |id: &str, x: f64, y: f64| format!("  - {{id: {id}, class: mcu, pos: [{x}, {y}, 0]}}\n");
    let boards: String = [("a", 0.7, 0.0), ("b", 2.1, 0.0), ("c", 3.5, 0.0), ("d", 0.7, 2.7), ("e", 2.1, 2.7), ("f", 3.5, 2.7)].map(|(id, x, y)| board(id, x, y)).concat();
    let map = |networks: &str| format!("global_model: pc\nnetworks:\n{networks}devices:\n{boards}  - {{id: pc, class: cpu, parts: false}}\n");
    std::fs::write(dir.join("one.yaml"), map("  - {id: air, kind: wireless, devices: [a, b, c, d, e, f, pc]}\n")).unwrap();
    for mode in ["exact", "realtime --set latency_factor=1"] {
        for (graph, global) in [("with", true), ("without", false)] {
            dyne(&format!("partition --from-graph {graph}.dcg --devices one.yaml --mode {mode} --allow-unverified -o out")).unwrap();
            let p = PartitionPlan::from_json(&std::fs::read_to_string(dir.join("out/plan.json")).unwrap()).unwrap();
            // the four conditions of a Structure-Native Model, and the check of the directory finds the same
            let s = p.structure_native;
            assert!(s.device_mapping && s.matching && s.neighbor_only && s.global_model == global, "{s:?}");
            assert_eq!(p.kind == "structure_native", global);
            dyne("verify out").unwrap();
            assert_eq!(p.parts.len(), 6);
            let Some(g) = &p.global else { continue };
            assert_eq!((g.kind.as_str(), g.device.as_str(), g.summary_per_part, g.correction_per_part, g.bytes_per_part), ("reduction", "pc", 3, 2, 20));
            // 20 bytes for each of the 6 boards, 4 times in a second
            assert_eq!(p.traffic.total.summary, Rational::from_int(480));
            if mode == "exact" {
                continue;
            }
            // the messages and their times, without arithmetic
            let said = dyne("run out --stats stats.json").unwrap();
            assert_eq!(said.matches("the global component on pc: 100 summaries of 12 bytes, 100 answers of 8 bytes").count(), 6, "{said}");
            let stats = std::fs::read_to_string(dir.join("stats.json")).unwrap();
            assert!(stats.contains("\"summary\":\"480/1\""), "{stats}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_graph_has_one_global_model_and_its_file_keeps_it() {
    let (plain, with) = (patches(), patches().with_reduction(Some(SUMS)).unwrap());
    let text = dcg::to_text(&with);
    assert!(text.contains("\"reduction\":[\n{\"up\":3,\"down\":2,\"bytes\":4,\"every\":1}"));
    assert_eq!(dcg::from_text(&text).unwrap(), with);
    assert!(!dcg::to_text(&plain).contains("reduction") && dcg::sha256_hex(&plain) != dcg::sha256_hex(&with));
    let wrong = |from: &str, to: &str| dcg::from_text(&text.replace(from, to)).unwrap_err().reason;
    assert!(wrong("\"up\":3", "\"up\":0").contains("at least 1"));
    assert!(wrong("\"every\":1}", "\"every\":1},\n{\"up\":1,\"down\":1,\"bytes\":4,\"every\":1}").contains("one global model"));
    let mut field = Field::new(0, Reach::Global);
    field.role = FieldRole::Global;
    let g = CouplingGraph::new(vec![field], vec![Unit::new(0, 0, 1, 4, Rational::ONE)], vec![]).unwrap();
    assert!(g.with_reduction(Some(SUMS)).unwrap_err().reason.contains("one global model"));
}
