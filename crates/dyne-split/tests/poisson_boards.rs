//! A Poisson problem's parts as files for microcontrollers, with the global component as one more device of the run
//! (`dyne_split::poisson_boards`, issue #575): the bits of the same iteration on one device.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::path::PathBuf;

use dyne_split::matching::Demand;
use dyne_split::part_boards::poisson_run;
use dyne_split::plan::PartitionPlan;
use dyne_split::poisson_boards::PoissonBoards;

fn dyne(args: &[&str]) -> String {
    dyne_split::commands::main(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("dyne {args:?}: {}", e.to_json()))
}

/// The directory of `dyne partition` for a source of `scale` times an uneven pattern on `grid`, over `parts` microcontrollers.
fn split(name: &str, grid: &[usize], parts: usize, format: &str, scale: f64, more: &[&str]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-poisson-boards-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let source: Vec<u8> = (0..grid.iter().product::<usize>()).flat_map(|p| (scale * (((p * 7 + 3) % 11) as f64 / 11.0 - 0.3)).to_le_bytes()).collect();
    std::fs::write(dir.join("source.f64"), &source).unwrap();
    std::fs::write(dir.join("problem.toml"), format!("[problem]\nkind = \"poisson\"\ngrid = {grid:?}\nspacing = 0.1\ndt = 1\nsteps = 1\n[boundary]\nkind = \"fixed\"\n[initial]\nfile = \"source.f64\"\nsha256 = \"{}\"\n", dyne_split::sha256::sha256_hex(&source))).unwrap();
    let ids: Vec<String> = (0..parts).map(|i| format!("m{i}")).collect();
    let devices: String = ids.iter().map(|id| format!("  - {{id: {id}, class: mcu, numeric: {format}}}\n")).collect();
    std::fs::write(dir.join("device.yaml"), format!("networks:\n  - {{id: radio, kind: wireless, devices: [{}]}}\ndevices:\n{devices}", ids.join(", "))).unwrap();
    let path = |p: &str| dir.join(p).to_str().unwrap().to_string();
    dyne(&[&["partition", &path("problem.toml"), "--devices", &path("device.yaml"), "-o", &path("out")][..], more].concat());
    dir
}

fn read(dir: &std::path::Path) -> PoissonBoards {
    let out = dir.join("out");
    let plan = PartitionPlan::from_json(&std::fs::read_to_string(out.join("plan.json")).unwrap()).unwrap();
    let demand = Demand::from_graph(&dyne_split::dcg::read_file(&out.join("graph.dcg")).unwrap());
    PoissonBoards::new(&dyne_split::problem_file::read_file(&out.join("problem.toml")).unwrap(), &demand, &plan).unwrap_or_else(|e| panic!("{}", e.to_json()))
}

#[test]
fn the_parts_and_the_global_component_give_the_bits_of_one_device() {
    // (the last two in units whose squares an f32 cannot hold, so that the residuals are scaled before they are squared)
    let cases: [(&str, &[usize], usize, &str, f64); 6] = [
        ("line", &[24], 3, "f64", 1.0),
        ("plane", &[9, 8], 3, "f64", 1.0),
        ("plane-32", &[9, 8], 3, "f32", 1.0),
        ("room", &[5, 4, 4], 2, "f64", 1.0),
        ("tiny", &[9, 8], 2, "f32", 1e-20),
        ("huge", &[9, 8], 2, "f64", 1e160),
    ];
    for (name, grid, parts, format, scale) in cases {
        let dir = split(name, grid, parts, format, scale, &[]);
        let solve = read(&dir);
        assert!(solve.iterations > 3 && solve.values.iter().any(|x| *x != 0.0), "{name}: {} iterations", solve.iterations);
        // as many iterations as the solve takes, and more: the boards then keep their values
        for iterations in [solve.iterations, solve.iterations + 4] {
            let run = solve.models.run(iterations).unwrap_or_else(|e| panic!("{name}: {}", e.to_json()));
            for (p, own) in solve.own.iter().enumerate() {
                let same = own.iter().zip(&run.values[p]).all(|(&u, x)| solve.values[u].to_bits() == x.to_bits());
                assert!(same && run.values[p].len() == own.len(), "{name}, part {p}, {iterations} iterations");
            }
        }
        // one iteration less is not the solution yet: the comparison can fail
        let early = solve.models.run(solve.iterations - 2).unwrap();
        assert!(solve.own.iter().zip(&early.values).any(|(own, v)| own.iter().zip(v).any(|(&u, x)| solve.values[u].to_bits() != x.to_bits())), "{name}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn the_messages_and_what_is_refused() {
    let dir = split("messages", &[9, 8], 3, "f64", 1.0, &[]);
    let out = dir.join("out");
    let mut addresses: BTreeMap<String, String> = (0..3).map(|i| (format!("m{i}"), format!("127.0.0.1:{}", 4210 + i))).collect();
    // the global component is on a board that has a part too, and needs an address of its own
    let e = poisson_run(&out, &addresses, 1).unwrap_err();
    assert!(e.to_json().contains("global ip:port"), "{}", e.to_json());
    addresses.insert("global".to_string(), "127.0.0.1:4300".to_string());
    let run = poisson_run(&out, &addresses, 1).unwrap();
    assert_eq!((run.boards.len(), run.models.calls), (3, 3));
    assert!(run.boards.iter().all(|b| b.on_board && b.message.contains("127.0.0.1:4300") && b.message.contains(&format!("\"steps\":{}", run.uses))));
    std::fs::remove_dir_all(dir).unwrap();
    // a solve that may not take the iterations it needs
    let dir = split("rounds", &[9, 8], 3, "f64", 1.0, &["--set", "solve_max_exchanges=3"]);
    let e = poisson_run(&dir.join("out"), &addresses, 1).unwrap_err();
    assert!(e.to_json().contains("does not reach the tolerance"), "{}", e.to_json());
    std::fs::remove_dir_all(dir).unwrap();
}
