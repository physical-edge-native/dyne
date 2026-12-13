//! dyne-split-plan: each board's configuration for running a split heat plan on node-esp32 with split-actor, and
//! the checksum each board must report (issue #340).
//!
//! ```text
//! dyne-split-plan --out DIR [--grid 41x41] [--split rect:2x2 | greedy:4 | greedy:3,1,1,2] [--steps 200]
//!                 [--r 0.2] [--hot 15,26,12,20] [--temps 100,20] [--peers ip:port,ip:port,...] [--gen G]
//! dyne-split-plan --model mlp --out DIR [--dynm FILE] [--input-seed 1] [--split rows:4 | greedy:3] [--peers ...]
//! ```
//!
//! With `--model mlp` the boards run `split-actor`'s `mlp` build, which must be built with the same `.dynm`
//! (default `crates/split-actor/models/test-67-48-48-8.dynm`); the inputs are deterministic from `--input-seed`
//! (the generator of `crates/split-actor/tests/mlp.rs`), the run takes as many steps as the network has layers, and
//! `rows:N` splits every layer's rows into N blocks with the inputs on device 0.
//!
//! `--floats exact` (the default) writes floating-point values as the two 32-bit halves of their bits, integers that
//! every JSON reader reads exactly; `--floats decimal` writes readable decimals, which need a correctly rounding
//! reader on the board.
//!
//! Writes `DIR/cfg_idx<i>.json` (publish to `dyne/cfg/<node id>` of the board that runs device `i`) and
//! `DIR/expected.txt` (one line per device: `idx <i> crc32 0x........ vertices <n> links <ids>`). Without `--peers`
//! the addresses are placeholders `<idx i>` to be replaced. Exits 2 if the firmware cannot carry the plan
//! (more than 4 neighbouring devices, more than 170 values per link, or a configuration over 4096 bytes).

use std::process::exit;

use dyne_split::board::{board_configs, mlp_board_configs, Floats, HeatGrid, MlpNet};
use dyne_split::build::{mlp_rows, rectangles};
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::{Device, Devices, Link};

fn nums<T: std::str::FromStr>(s: &str, sep: char) -> Vec<T> {
    s.split(sep).map(|x| x.trim().parse().unwrap_or_else(|_| die(&format!("bad number in {s:?}")))).collect()
}

fn die(msg: &str) -> ! {
    eprintln!("dyne-split-plan: {msg}");
    exit(1)
}

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut out, mut grid, mut split, mut steps, mut r) = (None, "41x41".to_string(), "greedy:4".to_string(), 200u64, 0.2);
    let (mut hot, mut temps, mut peers, mut gen) = ("15,26,12,20".to_string(), "100,20".to_string(), None, 1u64);
    let (mut model, mut dynm, mut seed) =
        ("heat".to_string(), "crates/split-actor/models/test-67-48-48-8.dynm".to_string(), 1u64);
    let mut floats = Floats::Exact;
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
    } else if model == "heat" {
        None
    } else {
        die("--model heat or mlp")
    };
    let problem = match &net {
        Some(n) => n.problem(),
        None => heat.problem(),
    };
    let s = match split.split_once(':') {
        Some(("rect", p)) if net.is_none() => {
            let p: Vec<usize> = nums(p, 'x');
            rectangles([heat.nx, heat.ny], [p[0], p[1]])
        }
        Some(("rows", p)) if net.is_some() => {
            let parts: usize = p.parse().unwrap_or_else(|_| die("bad rows:N"));
            mlp_rows(&net.as_ref().unwrap().widths, parts, 0)
        }
        Some(("greedy", sp)) => {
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
            greedy(&problem, &d, GreedyOptions::default())
        }
        _ => die("--split rect:PXxPY (heat), rows:N (mlp), greedy:N or greedy:s1,s2,..."),
    };
    let nd = s.device.iter().max().map_or(0, |m| m + 1);
    let peers: Vec<String> = match peers {
        Some(p) => p.split(',').map(|x| x.trim().to_string()).collect(),
        None => (0..nd).map(|i| format!("<idx {i}>")).collect(),
    };
    let made = match &net {
        Some(n) => mlp_board_configs(n, &s, &peers, gen, floats),
        None => board_configs(&heat, &s, steps, &peers, gen, floats),
    };
    let boards = match made {
        Ok(b) => b,
        Err(e) => {
            eprintln!("dyne-split-plan: the firmware cannot carry this plan: {e:?}");
            exit(2)
        }
    };
    std::fs::create_dir_all(&out).unwrap_or_else(|e| die(&format!("{out}: {e}")));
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
    std::fs::write(format!("{out}/expected.txt"), expected).unwrap_or_else(|e| die(&format!("{e}")));
}
