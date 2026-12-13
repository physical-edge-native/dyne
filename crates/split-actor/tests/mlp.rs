//! The `mlp` build of split-actor.wasm (a 67-48-48-8 network built in) on several simulated devices, configured from
//! dyne-split plans of the network, gives the same output bits as mlp-core's own inference on the same model file
//! (issue #340).
//!
//! Needs the WebAssembly build first:
//! `cargo build --release --target wasm32-unknown-unknown --features mlp --target-dir target-mlp`.

use std::collections::BTreeMap;

use dyne_split::build::{mlp, mlp_offsets, mlp_rows};
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::{Device, Devices, Link, Problem, Split};
use dyne_wire::abi::field2d::{BC_INTERFACE, INBOX_OK, STEP_OK};
use mlp_core::{new_mlp, LOAD_OK};
use split_actor::*;

const WIDTHS: [usize; 4] = [67, 48, 48, 8];
const MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/test-67-48-48-8.dynm");
const WASM: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/target-mlp/wasm32-unknown-unknown/release/split_actor.wasm");

fn inputs(seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..WIDTHS[0])
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * 2.0
        })
        .collect()
}

fn devices(n: usize) -> Devices {
    let mut d = Devices::default();
    for _ in 0..n {
        d.devices.push(Device { ops_per_s: 1e6, memory: 1 << 30, joules_per_op: 0.0, power_w: None, domain: 0, central: false });
    }
    for a in 0..n {
        for b in a + 1..n {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 0.0, loss: 0.0, joules_per_bit: 0.0 });
        }
    }
    d
}

/// Per device: own vertices and, per neighbouring device in order, (link id, neighbour, send list, receive list).
fn plans(p: &Problem, s: &Split) -> Vec<(Vec<usize>, Vec<(u32, usize, Vec<usize>, Vec<usize>)>)> {
    let nd = s.device.iter().max().unwrap() + 1;
    let mut needs: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (to, ins) in p.inputs.iter().enumerate() {
        for &from in ins {
            let (df, dt) = (s.device[from], s.device[to]);
            if df != dt {
                needs.entry((df, dt)).or_default().push(from);
            }
        }
    }
    for vs in needs.values_mut() {
        vs.sort_unstable();
        vs.dedup();
    }
    let mut link_id: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for &(a, b) in needs.keys() {
        let n = link_id.len() as u32;
        link_id.entry((a.min(b), a.max(b))).or_insert(n);
    }
    (0..nd)
        .map(|d| {
            let own = (0..p.len()).filter(|&v| s.device[v] == d).collect();
            let links = link_id
                .iter()
                .filter(|((a, b), _)| *a == d || *b == d)
                .map(|(&(a, b), &id)| {
                    let e = if a == d { b } else { a };
                    (id, e, needs.get(&(d, e)).cloned().unwrap_or_default(), needs.get(&(e, d)).cloned().unwrap_or_default())
                })
                .collect();
            (own, links)
        })
        .collect()
}

struct Wasm {
    store: wasmi::Store<()>,
    mem: wasmi::Memory,
    buf: u32,
    f: wasmi::Instance,
}

impl Wasm {
    fn call<P: wasmi::WasmParams, R: wasmi::WasmResults>(&mut self, name: &str, p: P) -> R {
        self.f.get_typed_func::<P, R>(&self.store, name).unwrap().call(&mut self.store, p).unwrap()
    }
}

/// Runs the network split by `s` on the .wasm devices for as many steps as it has layers; returns every vertex's
/// final value.
fn run_wasm(p: &Problem, s: &Split, x: &[f64]) -> Vec<f64> {
    let bytes = std::fs::read(WASM).expect("build split-actor with --features mlp --target-dir target-mlp first");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let plans = plans(p, s);
    let mut devs = Vec::new();
    let mut ends: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (d, (own, links)) in plans.iter().enumerate() {
        assert!(links.len() <= 4, "device {d}: {} neighbours", links.len());
        let mut store = wasmi::Store::new(&engine, ());
        let linker: wasmi::Linker<()> = wasmi::Linker::new(&engine);
        let f = linker.instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
        let mem = f.get_memory(&store, "memory").unwrap();
        let mut w = Wasm { store, mem, buf: 0, f };
        w.call::<(u32, f64), ()>("dyne_cfg", (CFG_MODEL, MODEL_MLP as f64));
        for &v in own {
            w.call::<(u32, f64), ()>("dyne_cfg", (CFG_OWN, v as f64));
            if v < WIDTHS[0] {
                w.call::<(u32, f64), ()>("dyne_cfg", (CFG_INPUT + v as u32, x[v]));
            }
        }
        for (face, (id, _, send, recv)) in links.iter().enumerate() {
            for &v in send {
                w.call::<(u32, f64), ()>("dyne_cfg", (CFG_SEND + face as u32, v as f64));
            }
            for &v in recv {
                w.call::<(u32, f64), ()>("dyne_cfg", (CFG_RECV + face as u32, v as f64));
            }
            w.call::<(u32, u32, u64), ()>("dyne_set_face", (face as u32, BC_INTERFACE, *id as u64));
            ends.entry(*id).or_default().push(d);
        }
        assert_eq!(w.call::<(u32, u32, u32, u32, f64, f64, f64), i32>("dyne_init2d", (1, 1, 0, 0, 1.0, 1.0, 1.0)), 0);
        w.buf = w.call::<(), u32>("dyne_msg_buf", ());
        devs.push(w);
    }
    let nd = devs.len();
    for _ in 0..WIDTHS.len() - 1 {
        let mut mail: Vec<Vec<u8>> = vec![Vec::new(); nd];
        for d in 0..nd {
            let dev = &mut devs[d];
            let (buf, cap): (u32, u32) = (dev.buf, dev.call("dyne_msg_cap", ()));
            let n: u32 = dev.call("dyne_outbox_read", (buf, cap));
            let mut v = vec![0u8; n as usize];
            dev.mem.read(&dev.store, buf as usize, &mut v).unwrap();
            let mut pos = 0;
            while pos + 4 <= v.len() {
                let len = u32::from_le_bytes(v[pos..pos + 4].try_into().unwrap()) as usize;
                if len == 0 {
                    break;
                }
                let (h, _, _) = dyne_wire::decode(&v[pos + 4..pos + 4 + len]).unwrap();
                let to = *ends[&h.src].iter().find(|&&e| e != d).unwrap();
                mail[to].extend_from_slice(&v[pos..pos + 4 + len]);
                pos += 4 + len;
            }
        }
        for to in 0..nd {
            let dev = &mut devs[to];
            let buf = dev.buf;
            dev.mem.write(&mut dev.store, buf as usize, &mail[to]).unwrap();
            let r: i32 = dev.call("dyne_inbox_write", (buf, mail[to].len() as u32));
            assert_eq!(r, INBOX_OK, "device {to}");
            assert_eq!(dev.call::<(), i32>("dyne_step", ()), STEP_OK, "device {to}");
        }
    }
    let mut values = vec![f64::NAN; p.len()];
    for (d, (own, _)) in plans.iter().enumerate() {
        for (k, &v) in own.iter().enumerate() {
            values[v] = devs[d].call::<u32, f64>("dyne_get", k as u32);
        }
    }
    values
}

#[test]
fn wasm_devices_give_mlp_cores_output_bits() {
    let bytes = std::fs::read(MODEL).unwrap();
    let p = mlp(&WIDTHS);
    let off = mlp_offsets(&WIDTHS);
    let splits: Vec<(&str, Split)> = vec![
        ("one device", Split { device: vec![0; p.len()] }),
        ("rows in 2 blocks", mlp_rows(&WIDTHS, 2, 0)),
        ("rows in 4 blocks", mlp_rows(&WIDTHS, 4, 0)),
        ("greedy over 3", greedy(&p, &devices(3), GreedyOptions::default())),
    ];
    for seed in [1u64, 2, 3] {
        let x = inputs(100 + seed);
        let mut m = Box::new(new_mlp());
        m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
        assert_eq!(m.model_load(bytes.len()), LOAD_OK);
        let mut want = vec![0.0; WIDTHS[3]];
        assert_eq!(m.eval_point(&x, &mut want), WIDTHS[3] as i32);
        let want: Vec<u64> = want.iter().map(|y| y.to_bits()).collect();
        for (name, s) in &splits {
            let got = run_wasm(&p, s, &x);
            let got: Vec<u64> = got[off[3]..off[4]].iter().map(|y| y.to_bits()).collect();
            assert_eq!(got, want, "{name}, seed {seed}");
        }
    }
}

#[test]
fn the_built_in_model_is_the_generated_one() {
    // scripts/make_split_test_model.py writes the same bytes (checked in CI by regenerating); here: the header
    let b = std::fs::read(MODEL).unwrap();
    assert_eq!(&b[..4], b"DYNM");
    assert_eq!(b.len(), 24 + 16 * 3 + 8 * (67 * 48 + 48 + 48 * 48 + 48 + 48 * 8 + 8));
}

/// The boards' network configurations from `dyne_split::board::mlp_board_configs` (what `dyne-split-plan --model
/// mlp` writes), read field by field as node-esp32 reads them, drive the mlp .wasm devices to the CRC-32 the tool
/// gives, and the output rows equal mlp-core's own inference.
///
/// The inputs travel as the two 32-bit halves of their bits (`Floats::Exact`, the default): the JSON is read here
/// with serde_json's default number parser, which does not round decimals correctly, and the checksums still
/// match, so the board's reader (cJSON's `strtod`) is no longer a variable.
#[test]
fn board_configurations_of_the_network_give_the_expected_checksums() {
    use dyne_split::board::{crc32, mlp_board_configs, Floats, MlpNet};
    let bytes = std::fs::read(MODEL).unwrap();
    let x = inputs(101);
    let net = MlpNet::new(&bytes, x.clone()).unwrap();
    let p = net.problem();
    let off = mlp_offsets(&WIDTHS);
    let wasm = std::fs::read(WASM).expect("build split-actor with --features mlp --target-dir target-mlp first");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &wasm[..]).unwrap();
    let mut m = Box::new(new_mlp());
    m.load_buf_mut()[..bytes.len()].copy_from_slice(&bytes);
    assert_eq!(m.model_load(bytes.len()), LOAD_OK);
    let mut want = vec![0.0; WIDTHS[3]];
    m.eval_point(&x, &mut want);
    for (name, s) in [("rows in 4 blocks", mlp_rows(&WIDTHS, 4, 0)), ("greedy over 3", greedy(&p, &devices(3), GreedyOptions::default()))] {
        let nd = s.device.iter().max().unwrap() + 1;
        let peers: Vec<String> = (0..nd).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let boards = mlp_board_configs(&net, &s, &peers, 3, Floats::Exact).unwrap();
        let mut devs = Vec::new();
        let mut ends: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for b in &boards {
            let j: serde_json::Value = serde_json::from_str(&b.json).unwrap();
            let mut store = wasmi::Store::new(&engine, ());
            let linker: wasmi::Linker<()> = wasmi::Linker::new(&engine);
            let f = linker.instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
            let mem = f.get_memory(&store, "memory").unwrap();
            let mut w = Wasm { store, mem, buf: 0, f };
            for kv in j["field2d"]["cfg"].as_array().unwrap() {
                w.call::<(u32, f64), ()>("dyne_cfg", (kv[0].as_u64().unwrap() as u32, kv[1].as_f64().unwrap()));
            }
            for (face, fc) in j["field2d"]["faces"].as_array().unwrap().iter().enumerate() {
                if fc["key"] == "interface" {
                    let id = fc["iface"].as_u64().unwrap();
                    w.call::<(u32, u32, u64), ()>("dyne_set_face", (face as u32, BC_INTERFACE, id));
                    ends.entry(id as u32).or_default().push(b.idx);
                }
            }
            assert_eq!(w.call::<(u32, u32, u32, u32, f64, f64, f64), i32>("dyne_init2d", (1, 1, 0, 0, 1.0, 1.0, 1.0)), 0);
            w.buf = w.call::<(), u32>("dyne_msg_buf", ());
            devs.push(w);
        }
        let steps = j_steps(&boards[0].json);
        assert_eq!(steps, WIDTHS.len() as u64 - 1);
        for _ in 0..steps {
            let mut mail: Vec<Vec<u8>> = vec![Vec::new(); nd];
            for d in 0..nd {
                let dev = &mut devs[d];
                let (buf, cap): (u32, u32) = (dev.buf, dev.call("dyne_msg_cap", ()));
                let n: u32 = dev.call("dyne_outbox_read", (buf, cap));
                let mut v = vec![0u8; n as usize];
                dev.mem.read(&dev.store, buf as usize, &mut v).unwrap();
                let mut pos = 0;
                while pos + 4 <= v.len() {
                    let len = u32::from_le_bytes(v[pos..pos + 4].try_into().unwrap()) as usize;
                    if len == 0 {
                        break;
                    }
                    let (h, _, _) = dyne_wire::decode(&v[pos + 4..pos + 4 + len]).unwrap();
                    let to = *ends[&h.src].iter().find(|&&e| e != d).unwrap();
                    mail[to].extend_from_slice(&v[pos..pos + 4 + len]);
                    pos += 4 + len;
                }
            }
            for to in 0..nd {
                let dev = &mut devs[to];
                let buf = dev.buf;
                dev.mem.write(&mut dev.store, buf as usize, &mail[to]).unwrap();
                assert_eq!(dev.call::<(u32, u32), i32>("dyne_inbox_write", (buf, mail[to].len() as u32)), INBOX_OK);
                assert_eq!(dev.call::<(), i32>("dyne_step", ()), STEP_OK);
            }
        }
        let mut out = vec![f64::NAN; p.len()];
        for (d, b) in boards.iter().enumerate() {
            let n = devs[d].call::<(), u32>("dyne_len", ());
            let vals: Vec<f64> = (0..n).map(|k| devs[d].call::<u32, f64>("dyne_get", k)).collect();
            assert_eq!(crc32(&vals), b.expected_crc32, "{name}, device {d}");
            for (k, &v) in b.own.iter().enumerate() {
                out[v] = vals[k];
            }
        }
        let got: Vec<u64> = out[off[3]..off[4]].iter().map(|y| y.to_bits()).collect();
        assert_eq!(got, want.iter().map(|y| y.to_bits()).collect::<Vec<_>>(), "{name}: mlp-core's outputs");
    }
}

fn j_steps(json: &str) -> u64 {
    let j: serde_json::Value = serde_json::from_str(json).unwrap();
    j["cluster"]["steps"].as_u64().unwrap()
}
