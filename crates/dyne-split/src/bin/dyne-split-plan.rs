//! dyne-split-plan: each board's configuration for running a split heat plan on node-esp32 with split-actor, and
//! the checksum each board must report (issue #340).
//!
//! ```text
//! dyne-split-plan --out DIR [--grid 41x41] [--split rect:2x2 | greedy:4 | greedy:3,1,1,2 | multilevel:9] [--steps 200]
//!                 [--r 0.2] [--hot 15,26,12,20] [--temps 100,20] [--peers ip:port,ip:port,...] [--gen G]
//! dyne-split-plan --model wave --out DIR [--grid 41x41] [--split ...] [--steps 200] [--nu2 0.25] [--h 0.025]
//!                 [--gauss 0.3,0.6,0.08,1.0]
//! dyne-split-plan --model mlp --out DIR [--dynm FILE] [--input-seed 1] [--split rows:4 | greedy:3] [--peers ...]
//! ```
//!
//! With `--model wave` (issue #411) the boards run `split-actor`'s 2D wave equation: `--nu2` is `(c·dt/h)²`, `--h` the
//! grid spacing and `--gauss` the initial bump (centre, width, amplitude); the defaults are those of `split-actor`'s
//! tests. It takes the same `--split` forms as heat.
//!
//! With `--model mlp` the boards run `split-actor`'s `mlp` build, which must be built with the same `.dynm`
//! (default `crates/split-actor/models/test-67-48-48-8.dynm`); the inputs are deterministic from `--input-seed`
//! (the generator of `crates/split-actor/tests/mlp.rs`), the run takes as many steps as the network has layers, and
//! `rows:N` splits every layer's rows into N blocks with the inputs on device 0.
//!
//! `greedy:N`, `greedy:s1,s2,...` and `multilevel:N` / `multilevel:s1,s2,...` (issue #453) split any of the models
//! for N equal devices or devices of those speeds, keeping every board within `node-esp32`'s limit of 4 neighbouring
//! boards (`dyne_split::board::MAX_LINKS`).
//!
//! `--split best` (issue #409) chooses the split with `dyne_split::pipeline::split_and_run` (`Choice::Best`) among
//! the tool's candidates for `--devices N` equal devices (default 4; placeholder figures for the cost model): every
//! rectangle shape, greedy regions and multilevel regions for heat (the last two within the neighbour limit), rows
//! over N devices and the same regions for the network. The choice is
//! printed and checked bit for bit against one device.
//!
//! `--check-wasm FILE [--net loss,latency_us,jitter_us]` (issue #409) runs the configurations before writing them:
//! each board as an instance of FILE (split-actor's build: the default one for heat, the `mlp` build for the network)
//! on simulated boards over a virtual network (default `0.1,2000,2000`; `dyne_split::boards_sim::run_boards`). If
//! every board reports its expected checksum, the files are written and `expected.txt` gets a line saying so;
//! otherwise the boards that differ are printed, nothing is written, and the tool exits with code 3.
//!
//! `--floats exact` (the default) writes floating-point values as the two 32-bit halves of their bits, integers that
//! every JSON reader reads exactly; `--floats decimal` writes readable decimals, which need a correctly rounding
//! reader on the board.
//!
//! **The device map** (issue #561). `--devices` takes a `device.yaml`, or a whole number as the shorthand that
//! generates the device map of that many identical devices on one wired network. The number of devices in `--split`
//! (`rect:PXxPY`, `rows:N`, `greedy:N`, a list of speeds) is the same shorthand when `--devices` is not given, and
//! must agree with the device map when it is (`E_BAD_INPUT` otherwise). `--split best` takes its devices and links
//! for the cost model from a written device map; with the shorthand, and without `--devices` (4 devices, as before
//! the device map existed), it keeps its placeholder figures. The device map the plan was made for is written to
//! `DIR/device.yaml` (the text given, or the generated one) with its canonical `DIR/resource.yaml`. Errors of the
//! device map are one line of JSON on the standard error output (exit status 1). `--mode exact` is the default and
//! the only mode; `--mode realtime` stops with `E_MODE_UNSUPPORTED`. Every failure is that one line of JSON: a wrong
//! command line is `E_BAD_INPUT` (exit status 1); a plan the firmware cannot carry is `E_MODE_UNSUPPORTED` with
//! exit status 2 and simulated boards that differ are `E_PLAN_INVALID` with exit status 3 (the two statuses are
//! the ones this tool always had, and the regression check tests them). The splits themselves are the
//! fixed forms above, or **`--split match`**: the model's graph (a grid point exchanges a flux of strength `r` or
//! `(c·dt/h)²` with its neighbours; a network's rows read values) is matched against the device map
//! (`dyne_split::plan::partition_graph`), the boards' files are written for that split (device `i` is the device
//! map's `i`-th device in increasing order of id), and `DIR` also gets the partition plan `plan.json` with its
//! parts' descriptions. `--split match` needs `--devices`; without it the tool stops with `E_NO_DEVICE_MAP`.
//!
//! Writes `DIR/cfg_idx<i>.json` (publish to `dyne/cfg/<node id>` of the board that runs device `i`) and
//! `DIR/expected.txt` (one line per device: `idx <i> crc32 0x........ vertices <n> links <ids>`). Without `--peers`
//! the addresses are placeholders `<idx i>` to be replaced. Exits 2 if the firmware cannot carry the plan
//! (more than 4 neighbouring devices, more than 170 values per link, or a configuration over 4096 bytes), and 3 if
//! the simulated boards do not report the expected checksums.

use std::process::exit;

use dyne_split::board::{board_configs, mlp_board_configs, wave_board_configs, Floats, HeatGrid, MlpNet, WaveGrid};
use dyne_split::boards_sim::run_boards;
use dyne_split::build::{mlp_rows, rectangles};
use dyne_split::device_map::DeviceMapInput;
use dyne_split::error::{write_file_atomic, SplitError};
use dyne_split::netrun::NetOptions;
use dyne_split::pipeline::{split_and_run, Choice, Options};
use dyne_split::Split;
use dyne_split::board::MAX_LINKS;
use dyne_split::partition::{greedy, multilevel, GreedyOptions, MultilevelOptions};
use dyne_split::{Device, Devices, Link};

fn nums<T: std::str::FromStr>(s: &str, sep: char) -> Vec<T> {
    s.split(sep).map(|x| x.trim().parse().unwrap_or_else(|_| die(&format!("bad number in {s:?}")))).collect()
}

/// A wrong command line or input: the structured error `E_BAD_INPUT` (one line of JSON on the standard error
/// output, exit status 1).
fn die(msg: &str) -> ! {
    SplitError::bad_input("command line", msg).exit()
}

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut out, mut grid, mut split, mut steps, mut r) = (None, "41x41".to_string(), "greedy:4".to_string(), 200u64, 0.2);
    let (mut hot, mut temps, mut peers, mut gen) = ("15,26,12,20".to_string(), "100,20".to_string(), None, 1u64);
    let (mut model, mut dynm, mut seed) =
        ("heat".to_string(), "crates/split-actor/models/test-67-48-48-8.dynm".to_string(), 1u64);
    let mut floats = Floats::Exact;
    let mut mode = "exact".to_string();
    let (mut devices_arg, mut check_wasm, mut net_opt) = (None::<String>, None::<String>, "0.1,2000,2000".to_string());
    let (mut nu2, mut h_wave, mut gauss) = (0.25f64, 0.025f64, "0.3,0.6,0.08,1.0".to_string());
    while let Some(k) = a.next() {
        let v = a.next().unwrap_or_else(|| die(&format!("{k} needs a value")));
        match k.as_str() {
            "--out" => out = Some(v),
            "--grid" => grid = v,
            "--split" => split = v,
            "--steps" => steps = v.parse().unwrap_or_else(|_| die("bad --steps")),
            "--r" => r = v.parse().unwrap_or_else(|_| die("bad --r")),
            "--hot" => hot = v,
            "--temps" => temps = v,
            "--peers" => peers = Some(v),
            "--gen" => gen = v.parse().unwrap_or_else(|_| die("bad --gen")),
            "--model" => model = v,
            "--dynm" => dynm = v,
            "--nu2" => nu2 = v.parse().unwrap_or_else(|_| die("bad --nu2")),
            "--h" => h_wave = v.parse().unwrap_or_else(|_| die("bad --h")),
            "--gauss" => gauss = v,
            "--devices" => devices_arg = Some(v),
            "--mode" => mode = v,
            "--check-wasm" => check_wasm = Some(v),
            "--net" => net_opt = v,
            "--input-seed" => seed = v.parse().unwrap_or_else(|_| die("bad --input-seed")),
            "--floats" => {
                floats = match v.as_str() {
                    "exact" => Floats::Exact,
                    "decimal" => Floats::Decimal,
                    _ => die("--floats exact or decimal"),
                }
            }
            _ => die(&format!("unknown option {k}")),
        }
    }
    let out = out.unwrap_or_else(|| die("--out DIR is required"));
    // the mode (issue #561): the boards advance in step (`exact`); `realtime` is not implemented and stops
    match mode.as_str() {
        "exact" => {}
        "realtime" => SplitError::mode_unsupported("realtime", "only the exact mode is implemented: every board advances in step, and the result equals one device bit for bit").exit(),
        other => die(&format!("--mode: exact or realtime (not {other})")),
    }
    // the device map (issue #561): a device.yaml, or a whole number as the shorthand that generates one
    let given = devices_arg.as_deref().map(|v| DeviceMapInput::from_arg(Some(v)).unwrap_or_else(|e| e.exit()));
    let given_resource = given.as_ref().map(|m| m.resource().unwrap_or_else(|e| e.exit()));
    // --split best without --devices keeps its 4 equal devices (see the note at the top)
    let devices_n = given.as_ref().map_or(4, |m| m.map.devices.len());
    let g: Vec<usize> = nums(&grid, 'x');
    let h: Vec<usize> = nums(&hot, ',');
    let t: Vec<f64> = nums(&temps, ',');
    if g.len() != 2 || h.len() != 4 || t.len() != 2 {
        die("--grid NXxNY, --hot i0,i1,j0,j1, --temps hot,cold");
    }
    let heat = HeatGrid { nx: g[0], ny: g[1], r, hot: [h[0], h[1], h[2], h[3]], t_hot: t[0], t_cold: t[1] };
    let net = if model == "mlp" {
        let bytes = std::fs::read(&dynm).unwrap_or_else(|e| die(&format!("{dynm}: {e}")));
        // the input width is in the .dynm header (bytes 8..12); mlp-core checks the rest below
        let n_in = bytes
            .get(8..12)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
            .unwrap_or_else(|| die(&format!("{dynm}: not a .dynm model")));
        let mut st = seed.wrapping_add(100);
        let x: Vec<f64> = (0..n_in)
            .map(|_| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((st >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * 2.0
            })
            .collect();
        Some(MlpNet::new(&bytes, x).unwrap_or_else(|| die(&format!("{dynm}: mlp-core refuses the model"))))
    } else if model == "heat" || model == "wave" {
        None
    } else {
        die("--model heat, wave or mlp")
    };
    let gs: Vec<f64> = nums(&gauss, ',');
    if gs.len() != 4 {
        die("--gauss x0,y0,sigma,amp");
    }
    let wave = (model == "wave").then_some(WaveGrid { nx: g[0], ny: g[1], nu2, h: h_wave, gauss: [gs[0], gs[1], gs[2], gs[3]] });
    let problem = match (&net, &wave) {
        (Some(n), _) => n.problem(),
        (None, Some(w)) => w.problem(),
        (None, None) => heat.problem(),
    };
    // equal devices for the cost model of --split best (placeholder figures)
    let equal = |n: usize| {
        let mut d = Devices::default();
        for _ in 0..n {
            d.devices.push(Device { ops_per_s: 1e7, memory: 1 << 30, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
        }
        for i in 0..n {
            for j in i + 1..n {
                d.links.push(Link { a: i, b: j, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
            }
        }
        d
    };
    let mut matched = None;
    let s = if split == "match" {
        // the model's graph matched against the device map (issue #561); a device map is required
        let map = given.as_ref().unwrap_or_else(|| SplitError::no_device_map().exit());
        let part = (|| {
            use dyne_split::coupling::{Declared, Kind};
            use dyne_split::rational::Rational;
            // the boards' models as graphs with declared attributes: a grid point exchanges a flux with its
            // neighbours, of strength r (heat) or (c dt / h)² (wave); a network's rows read values
            let strength = match (&net, &wave) {
                (Some(_), _) => None,
                (None, Some(w)) => Some(w.nu2),
                (None, None) => Some(heat.r),
            };
            let exact = match strength {
                Some(x) => Some(Rational::from_f64(x).ok_or_else(|| SplitError::bad_input("--r or --nu2", "not a non-negative number that fits an exact 128-bit fraction"))?),
                None => None,
            };
            let by_face = |_: usize, _: usize| exact.unwrap_or(Rational::ONE);
            let mut declared = Declared::new();
            let mut notes = vec!["the boards' model as a graph with declared attributes; no time scale is declared (the options give none)".to_string()];
            if exact.is_some() {
                declared.kind = Kind::Flux;
                declared.strength = Some(&by_face);
            } else {
                notes.push("dense network: strengths not analysed (all 1)".to_string());
            }
            let cg = dyne_split::entries::vertex_model(&problem, &declared).map_err(SplitError::from)?;
            let provenance = dyne_split::plan::Provenance { notes, ..Default::default() };
            let options = dyne_split::plan::PlanOptions { solver: if net.is_some() { "neural" } else { "classical" }.to_string(), ..Default::default() };
            dyne_split::plan::partition_graph(&cg, map, &dyne_split::matching::Settings::default(), &provenance, &options)
        })()
        .unwrap_or_else(|e: SplitError| e.exit());
        println!("split match: {}", part.matching.label);
        let s = Split { device: part.matching.device.clone() };
        matched = Some(part);
        s
    } else if split == "best" {
        // a written device map gives the cost model its devices and links; the shorthand keeps the placeholders
        let d = match (&given, &given_resource) {
            (Some(m), Some(r)) if m.generated_from_nodes.is_none() => r.graph().to_devices(),
            _ => equal(devices_n),
        };
        let mut cands: Vec<(String, Split)> = Vec::new();
        match &net {
            None => {
                for px in 1..=devices_n {
                    if devices_n % px == 0 && heat.nx / px >= 3 && heat.ny / (devices_n / px) >= 3 {
                        cands.push((format!("rect:{px}x{}", devices_n / px), rectangles([heat.nx, heat.ny], [px, devices_n / px])));
                    }
                }
            }
            Some(n) => cands.push((format!("rows:{devices_n}"), mlp_rows(&n.widths, devices_n, 0))),
        }
        cands.push((format!("greedy:{devices_n}"), greedy(&problem, &d, limited_greedy())));
        cands.push((format!("multilevel:{devices_n}"), multilevel(&problem, &d, limited_multilevel())));
        let choice = Choice::Best(cands.iter().map(|c| c.1.clone()).collect());
        let out = match (&net, &wave) {
            (Some(n), _) => split_and_run(&problem, &d, n, (n.widths.len() - 1) as u64, &Options::new(choice)),
            (None, Some(w)) => split_and_run(&problem, &d, w, steps.min(50), &Options::new(choice)),
            (None, None) => split_and_run(&problem, &d, &heat, steps.min(50), &Options::new(choice)),
        }
        .unwrap_or_else(|e| die(&format!("--split best: {e}")));
        let name = &cands.iter().find(|c| c.1 == out.split).expect("one of the candidates").0;
        println!(
            "split best: {name} ({:.3} ms per step by the cost model, {} bytes; bit-exact with one device: {})",
            out.report.step_s * 1e3,
            out.report.bytes,
            if out.bit_exact { "yes" } else { "no" }
        );
        out.split
    } else {
        match split.split_once(':') {
        Some(("rect", p)) if net.is_none() => {
            let p: Vec<usize> = nums(p, 'x');
            rectangles([heat.nx, heat.ny], [p[0], p[1]])
        }
        Some(("rows", p)) if net.is_some() => {
            let parts: usize = p.parse().unwrap_or_else(|_| die("bad rows:N"));
            mlp_rows(&net.as_ref().unwrap().widths, parts, 0)
        }
        Some((kind @ ("greedy" | "multilevel"), sp)) => {
            let speeds: Vec<f64> = if sp.contains(',') { nums(sp, ',') } else { vec![1.0; sp.parse().unwrap_or(4)] };
            let mut d = Devices::default();
            for &ops_per_s in &speeds {
                d.devices.push(Device { ops_per_s, memory: 1 << 30, joules_per_op: 0.0, power_w: None, domain: 0, central: false });
            }
            for i in 0..speeds.len() {
                for j in i + 1..speeds.len() {
                    d.links.push(Link { a: i, b: j, bytes_per_s: 1e6, latency_s: 0.0, loss: 0.0, joules_per_bit: 0.0 });
                }
            }
            if kind == "greedy" {
                greedy(&problem, &d, limited_greedy())
            } else {
                multilevel(&problem, &d, limited_multilevel())
            }
        }
        _ => die("--split match, rect:PXxPY (heat), rows:N (mlp), greedy:N, greedy:s1,s2,..., multilevel:N, multilevel:s1,s2,... or best"),
        }
    };
    let nd = match &given {
        Some(m) if matched.is_some() => m.map.devices.len(),
        _ => s.device.iter().max().map_or(0, |m| m + 1),
    };
    // The split's number of devices and the device map must agree. Without --devices, the number in --split
    // (rect:PXxPY, rows:N, greedy:N, a list of speeds) is the shorthand that generates the map.
    let (map, resource) = match (given, given_resource) {
        (Some(m), Some(r)) => {
            if m.map.devices.len() != nd {
                SplitError::bad_input("--devices", format!("the device map has {} devices and --split {split} uses {nd}", m.map.devices.len())).exit()
            }
            (m, r)
        }
        _ => {
            let m = DeviceMapInput::from_nodes(nd).unwrap_or_else(|e| e.exit());
            let r = m.resource().unwrap_or_else(|e| e.exit());
            (m, r)
        }
    };
    let peers: Vec<String> = match peers {
        Some(p) => p.split(',').map(|x| x.trim().to_string()).collect(),
        None => (0..nd).map(|i| format!("<idx {i}>")).collect(),
    };
    let made = match (&net, &wave) {
        (Some(n), _) => mlp_board_configs(n, &s, &peers, gen, floats),
        (None, Some(w)) => wave_board_configs(w, &s, steps, &peers, gen, floats),
        (None, None) => board_configs(&heat, &s, steps, &peers, gen, floats),
    };
    let boards = match made {
        Ok(b) => b,
        Err(e) => {
            SplitError::mode_unsupported("exact", format!("the firmware cannot carry this plan: {e}")).report();
            exit(2)
        }
    };
    let mut checked = None;
    if let Some(path) = &check_wasm {
        let wasm = std::fs::read(path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
        let n: Vec<f64> = nums(&net_opt, ',');
        if n.len() != 3 {
            die("--net loss,latency_us,jitter_us");
        }
        let net_o = NetOptions::new(n[0], n[1] as u64, n[2] as u64);
        let run_steps = match &net {
            Some(m) => (m.widths.len() - 1) as u64,
            None => steps,
        };
        let r = match run_boards(&wasm, &boards, run_steps, &net_o) {
            Ok(r) => r,
            Err(e) => {
                SplitError::plan_invalid("simulated boards", path.clone(), format!("the simulated boards could not run the plan: {e:?}")).report();
                exit(3)
            }
        };
        if !r.all_expected {
            let differing: Vec<String> = boards
                .iter()
                .zip(&r.crc32)
                .filter(|(b, crc)| **crc != b.expected_crc32)
                .map(|(b, crc)| format!("idx {} reports 0x{crc:08X}, expected 0x{:08X}", b.idx, b.expected_crc32))
                .collect();
            SplitError::plan_invalid(
                "simulated boards",
                path.clone(),
                format!("the simulated boards differ from the plan ({}); nothing written", differing.join("; ")),
            )
            .report();
            exit(3)
        }
        let line = format!(
            "# checked on simulated boards: every board reports its expected checksum ({path}, network loss {} latency {} us jitter {} us: {} messages delivered, {} attempts lost, {} out of order)\n",
            n[0], n[1] as u64, n[2] as u64, r.stats.delivered, r.stats.lost, r.stats.reordered
        );
        print!("{line}");
        checked = Some(line);
    }
    std::fs::create_dir_all(&out).unwrap_or_else(|e| die(&format!("{out}: {e}")));
    // what the plan was made for: the device map as given or generated, and its canonical resource.yaml
    write_file_atomic(format!("{out}/device.yaml"), map.yaml.as_bytes()).unwrap_or_else(|e| e.exit());
    write_file_atomic(format!("{out}/resource.yaml"), resource.to_yaml().as_bytes()).unwrap_or_else(|e| e.exit());
    if let Some(part) = &matched {
        // the partition plan of the matched split, and its parts' descriptions
        part.write(&out).unwrap_or_else(|e| e.exit());
    }
    let mut expected = String::new();
    for b in &boards {
        std::fs::write(format!("{out}/cfg_idx{}.json", b.idx), &b.json).unwrap_or_else(|e| die(&format!("{e}")));
        let ids: Vec<String> = b.links.iter().map(|(id, e)| format!("{id}->idx{e}")).collect();
        let line = format!(
            "idx {} crc32 0x{:08X} vertices {} links {} config {} bytes\n",
            b.idx,
            b.expected_crc32,
            b.own.len(),
            if ids.is_empty() { "-".to_string() } else { ids.join(",") },
            b.json.len()
        );
        print!("{line}");
        expected.push_str(&line);
    }
    if let Some(line) = checked {
        expected.push_str(&line);
    }
    std::fs::write(format!("{out}/expected.txt"), expected).unwrap_or_else(|e| die(&format!("{e}")));
}

/// `greedy` within the boards' neighbour limit (issue #453).
fn limited_greedy() -> GreedyOptions {
    GreedyOptions { max_neighbours: Some(MAX_LINKS), ..GreedyOptions::default() }
}

/// `multilevel` within the boards' neighbour limit (issue #453).
fn limited_multilevel() -> MultilevelOptions {
    MultilevelOptions { max_neighbours: Some(MAX_LINKS), ..MultilevelOptions::default() }
}
