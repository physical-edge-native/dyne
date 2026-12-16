//! The built split-actor.wasm on several simulated devices, configured from a dyne-split plan, with its messages
//! routed by link id (shuffled, with stale and duplicated deliveries), gives the same bits as
//! `dyne_split::exec::run` (issue #340, step 1).
//!
//! Needs the WebAssembly build first: `cargo build --release --target wasm32-unknown-unknown`.

use std::collections::BTreeMap;

use dyne_split::build::{grid, rectangles, Stencil};
use dyne_split::exec::{run, VertexModel};
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::{Device, Devices, Link, Problem, Split, Vertex};
use dyne_wire::abi::field2d::{BC_INTERFACE, INBOX_OK, STEP_OK};
use split_actor::*;

const NX: usize = 41;
const NY: usize = 41;
const R: f64 = 0.2;
const HOT: [usize; 4] = [15, 26, 12, 20];
const T_HOT: f64 = 100.0;
const T_COLD: f64 = 20.0;

/// The same heat model as the actor, vertex by vertex, for the reference run.
struct Heat;
impl VertexModel for Heat {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        let (i, j) = (v % NX, v / NX);
        if i >= HOT[0] && i < HOT[1] && j >= HOT[2] && j < HOT[3] {
            T_HOT
        } else {
            T_COLD
        }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        let (i, j) = (v % NX, v / NX);
        if i == 0 || j == 0 || i == NX - 1 || j == NY - 1 {
            return *u;
        }
        let u = *u;
        u + R * ((input(v - 1) - 2.0 * u + input(v + 1)) + (input(v - NX) - 2.0 * u + input(v + NX)))
    }
}

/// The heat model's configuration (the values of [`Heat`]).
fn heat_cfg() -> Vec<(u32, f64)> {
    vec![
        (CFG_MODEL, MODEL_HEAT_GRID as f64),
        (CFG_NX, NX as f64),
        (CFG_NY, NY as f64),
        (CFG_R, R),
        (CFG_HOT_I0, HOT[0] as f64),
        (CFG_HOT_I1, HOT[1] as f64),
        (CFG_HOT_J0, HOT[2] as f64),
        (CFG_HOT_J1, HOT[3] as f64),
        (CFG_T_HOT, T_HOT),
        (CFG_T_COLD, T_COLD),
    ]
}

/// The wave: grid spacing 1/40, speed 1, dt 0.0125 (Courant number 0.5), a Gaussian bump at (0.3, 0.6).
const H: f64 = 1.0 / 40.0;
const C: f64 = 1.0;
const DT: f64 = 0.0125;
const GAUSS: [f64; 4] = [0.3, 0.6, 0.08, 1.0];

fn nu2() -> f64 {
    let nu = C * DT / H;
    nu * nu
}

/// The same wave model as the actor (and as dyne-native's `Wave2dPatch`), vertex by vertex: the state is
/// (u^n, u^{n-1}).
struct Wave {
    nu2: f64,
    half_nu2: f64,
}
impl VertexModel for Wave {
    type State = (f64, f64);
    fn init(&self, v: usize) -> (f64, f64) {
        let (i, j) = (v % NX, v / NX);
        if i == 0 || j == 0 || i == NX - 1 || j == NY - 1 {
            return (0.0, 0.0);
        }
        let (x, y) = ((i as f64) * H, (j as f64) * H);
        let [x0, y0, sigma, amp] = GAUSS;
        let (dx, dy) = (x - x0, y - y0);
        (amp * libm::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)), 0.0)
    }
    fn value(&self, _v: usize, s: &(f64, f64)) -> f64 {
        s.0
    }
    fn update(&self, v: usize, step: u64, own: &(f64, f64), input: &dyn Fn(usize) -> f64) -> (f64, f64) {
        let (i, j) = (v % NX, v / NX);
        if i == 0 || j == 0 || i == NX - 1 || j == NY - 1 {
            return (0.0, own.0);
        }
        let u = own.0;
        let lap = (input(v - 1) - 2.0 * u + input(v + 1)) + (input(v - NX) - 2.0 * u + input(v + NX));
        let new = if step == 0 { u + self.half_nu2 * lap } else { 2.0 * u - own.1 + self.nu2 * lap };
        (new, u)
    }
}

/// The wave model's configuration (the values of [`Wave`]).
fn wave_cfg() -> Vec<(u32, f64)> {
    vec![
        (CFG_MODEL, MODEL_WAVE_GRID as f64),
        (CFG_NX, NX as f64),
        (CFG_NY, NY as f64),
        (CFG_NU2, nu2()),
        (CFG_H, H),
        (CFG_GAUSS_X0, GAUSS[0]),
        (CFG_GAUSS_Y0, GAUSS[1]),
        (CFG_GAUSS_SIGMA, GAUSS[2]),
        (CFG_GAUSS_AMP, GAUSS[3]),
    ]
}

fn problem() -> Problem {
    grid([NX, NY], Stencil::Axis, Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None })
}

fn devices(speeds: &[f64]) -> Devices {
    let mut d = Devices::default();
    for &s in speeds {
        d.devices.push(Device { ops_per_s: s, memory: 1 << 30, joules_per_op: 1e-9, power_w: None, domain: 0, central: false });
    }
    for a in 0..speeds.len() {
        for b in a + 1..speeds.len() {
            d.links.push(Link { a, b, bytes_per_s: 1e6, latency_s: 1e-3, loss: 0.0, joules_per_bit: 1e-7 });
        }
    }
    d
}

/// One device's configuration from the plan: its vertices, and per neighbouring device (one link, one face)
/// the vertices it sends and receives.
struct DevicePlan {
    own: Vec<usize>,
    /// (link id, neighbour device, send list, receive list), in neighbour order; face = position
    links: Vec<(u32, usize, Vec<usize>, Vec<usize>)>,
}

fn plans(p: &Problem, s: &Split) -> Vec<DevicePlan> {
    let nd = s.device.iter().max().unwrap() + 1;
    // needs[(from, to)]: vertices of device `from` needed by device `to`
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
    // one link id per unordered pair of neighbouring devices
    let mut link_id: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for &(a, b) in needs.keys() {
        let key = (a.min(b), a.max(b));
        let n = link_id.len() as u32;
        link_id.entry(key).or_insert(n);
    }
    (0..nd)
        .map(|d| {
            let own = (0..p.len()).filter(|&v| s.device[v] == d).collect();
            let links = link_id
                .iter()
                .filter(|((a, b), _)| *a == d || *b == d)
                .map(|(&(a, b), &id)| {
                    let e = if a == d { b } else { a };
                    let send = needs.get(&(d, e)).cloned().unwrap_or_default();
                    let recv = needs.get(&(e, d)).cloned().unwrap_or_default();
                    (id, e, send, recv)
                })
                .collect();
            DevicePlan { own, links }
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
    fn new(engine: &wasmi::Engine, module: &wasmi::Module, plan: &DevicePlan, runs_cfg: bool, model: &[(u32, f64)]) -> Self {
        let mut store = wasmi::Store::new(engine, ());
        let linker: wasmi::Linker<()> = wasmi::Linker::new(engine);
        let f = linker.instantiate(&mut store, module).unwrap().start(&mut store).unwrap();
        let mem = f.get_memory(&store, "memory").unwrap();
        let mut w = Wasm { store, mem, buf: 0, f };
        let mut cfg = model.to_vec();
        if runs_cfg {
            cfg.extend(runs(&plan.own).into_iter().map(|r| (CFG_OWN_RUN, r)));
            for (face, (_, _, send, recv)) in plan.links.iter().enumerate() {
                cfg.extend(runs(send).into_iter().map(|r| (CFG_SEND_RUN + face as u32, r)));
                cfg.extend(runs(recv).into_iter().map(|r| (CFG_RECV_RUN + face as u32, r)));
            }
        } else {
            cfg.extend(plan.own.iter().map(|&v| (CFG_OWN, v as f64)));
            for (face, (_, _, send, recv)) in plan.links.iter().enumerate() {
                cfg.extend(send.iter().map(|&v| (CFG_SEND + face as u32, v as f64)));
                cfg.extend(recv.iter().map(|&v| (CFG_RECV + face as u32, v as f64)));
            }
        }
        for (k, v) in cfg {
            w.call::<(u32, f64), ()>("dyne_cfg", (k, v));
        }
        for (face, (id, ..)) in plan.links.iter().enumerate() {
            w.call::<(u32, u32, u64), ()>("dyne_set_face", (face as u32, BC_INTERFACE, *id as u64));
        }
        assert_eq!(w.call::<(u32, u32, u32, u32, f64, f64, f64), i32>("dyne_init2d", (0, 0, 0, 0, 0.0, 0.0, 0.0)), 0);
        w.buf = w.call::<(), u32>("dyne_msg_buf", ());
        w
    }
    fn call<P: wasmi::WasmParams, R: wasmi::WasmResults>(&mut self, name: &str, p: P) -> R {
        self.f.get_typed_func::<P, R>(&self.store, name).unwrap().call(&mut self.store, p).unwrap()
    }
    /// The outbox as separate framed messages (`[u32 length][message]`) with their link id.
    fn outbox(&mut self) -> Vec<(u32, Vec<u8>)> {
        let cap: u32 = self.call("dyne_msg_cap", ());
        let n: u32 = self.call("dyne_outbox_read", (self.buf, cap));
        let mut v = vec![0u8; n as usize];
        self.mem.read(&self.store, self.buf as usize, &mut v).unwrap();
        let mut out = Vec::new();
        let mut pos = 0;
        while pos + 4 <= v.len() {
            let len = u32::from_le_bytes(v[pos..pos + 4].try_into().unwrap()) as usize;
            if len == 0 {
                break;
            }
            let msg = v[pos..pos + 4 + len].to_vec();
            let (h, _, _) = dyne_wire::decode(&msg[4..]).unwrap();
            out.push((h.src, msg));
            pos += 4 + len;
        }
        out
    }
    fn inbox(&mut self, framed: &[u8]) -> i32 {
        self.mem.write(&mut self.store, self.buf as usize, framed).unwrap();
        self.call("dyne_inbox_write", (self.buf, framed.len() as u32))
    }
}

/// Consecutive runs of an increasing list, each encoded as `length · 2^24 + first`.
fn runs(xs: &[usize]) -> Vec<f64> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < xs.len() {
        let mut j = i + 1;
        while j < xs.len() && xs[j] == xs[j - 1] + 1 {
            j += 1;
        }
        out.push(((j - i) as u64 * RUN_SCALE as u64 + xs[i] as u64) as f64);
        i = j;
    }
    out
}

/// A small deterministic generator for the shuffles.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Runs the plan on the WebAssembly devices for `steps` steps. Each step every device's messages are delivered in
/// a shuffled order; with `faults`, stale copies of the previous step's messages and duplicates are delivered too
/// (the actor must reject the stale ones by step number and take a duplicate without harm). Returns every vertex's
/// final value.
fn run_wasm(p: &Problem, s: &Split, steps: u64, faults: bool, model: &[(u32, f64)]) -> Vec<f64> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/split_actor.wasm");
    let bytes = std::fs::read(path).expect("build split-actor for wasm32 first");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let plans = plans(p, s);
    for (d, pl) in plans.iter().enumerate() {
        assert!(pl.links.len() <= 4, "device {d} has {} neighbouring devices (at most 4)", pl.links.len());
    }
    // the plan by single vertices without faults, by runs with faults: both encodings are exercised
    let mut devs: Vec<Wasm> = plans.iter().map(|pl| Wasm::new(&engine, &module, pl, faults, model)).collect();
    // link id -> the two devices
    let mut ends: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    for (d, pl) in plans.iter().enumerate() {
        for &(id, e, ..) in &pl.links {
            ends.insert(id, (d.min(e), d.max(e)));
        }
    }
    let mut rng = Lcg(340);
    let mut previous: Vec<Vec<Vec<u8>>> = vec![Vec::new(); devs.len()];
    for _ in 0..steps {
        let mut mail: Vec<Vec<Vec<u8>>> = vec![Vec::new(); devs.len()];
        for d in 0..devs.len() {
            for (id, msg) in devs[d].outbox() {
                let (a, b) = ends[&id];
                let to = if a == d { b } else { a };
                mail[to].push(msg);
            }
        }
        for to in 0..devs.len() {
            let mut msgs = mail[to].clone();
            if faults {
                msgs.extend(previous[to].iter().cloned()); // stale: last step's messages again
                if let Some(m) = mail[to].first() {
                    msgs.push(m.clone()); // a duplicate of this step's message
                }
            }
            for i in (1..msgs.len()).rev() {
                let j = (rng.next() as usize) % (i + 1);
                msgs.swap(i, j);
            }
            for m in &msgs {
                let r = devs[to].inbox(m);
                assert!(r == INBOX_OK || faults, "device {to}: inbox {r}");
            }
            assert_eq!(devs[to].call::<(), i32>("dyne_step", ()), STEP_OK, "device {to}: a link's values were missing");
        }
        previous = mail;
    }
    let mut values = vec![f64::NAN; p.len()];
    for (d, pl) in plans.iter().enumerate() {
        assert_eq!(devs[d].call::<(), u32>("dyne_len", ()) as usize, pl.own.len());
        for (k, &v) in pl.own.iter().enumerate() {
            values[v] = devs[d].call::<u32, f64>("dyne_get", k as u32);
        }
    }
    values
}

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn wasm_devices_equal_exec_run_on_splits_with_up_to_four_neighbours() {
    let p = problem();
    let steps = 200;
    let cases: Vec<(&str, Split)> = vec![
        ("rectangles 2x2", rectangles([NX, NY], [2, 2])),
        ("rectangles 3x3", rectangles([NX, NY], [3, 3])),
        ("greedy, 4 equal devices", greedy(&p, &devices(&[1.0; 4]), GreedyOptions::default())),
        ("greedy, speeds 3:1:1:2", greedy(&p, &devices(&[3.0, 1.0, 1.0, 2.0]), GreedyOptions::default())),
    ];
    for (name, s) in cases {
        let want = run(&p, &s, &Heat, steps).unwrap().values;
        assert_eq!(bits(&run_wasm(&p, &s, steps, false, &heat_cfg())), bits(&want), "{name}");
        assert_eq!(bits(&run_wasm(&p, &s, steps, true, &heat_cfg())), bits(&want), "{name}, stale and duplicated messages");
    }
}

/// Waves on the devices (issue #350, step 4): the same splits give the bits of `exec::run` with the same model,
/// which equal dyne-native's own wave solver on one patch (the reference of the existing wave checks).
#[test]
fn wave_on_the_devices_equals_exec_run_and_dyne_natives_solver() {
    use dyne_native::decomp::Decomposition;
    use dyne_native::wave2d::{Initial, Outer, Wave2dPatch, Wave2dProblem};
    let p = problem();
    let steps = 150;
    let model = Wave { nu2: nu2(), half_nu2: 0.5 * nu2() };
    let single = dyne_split::exec::run_single(&p, &model, steps).unwrap().values;
    let wp = Wave2dProblem {
        points: [NX, NY],
        h: H,
        c: C,
        dt: DT,
        initial: Initial::Gauss { x0: GAUSS[0], y0: GAUSS[1], sigma: GAUSS[2], amp: GAUSS[3] },
        outer: [Outer::Fixed(0.0); 4],
    };
    let dec = Decomposition::new([NX, NY], [1, 1], 3).unwrap();
    let mut patch = Wave2dPatch::new(&wp, &dec.blocks[0]).unwrap();
    let native = dyne_native::patch::run_single(&mut patch, steps).unwrap();
    assert_eq!(bits(&single), bits(&native), "exec::run on one device = dyne-native's solver");
    assert!(single.iter().any(|&x| x.abs() > 0.05), "the wave has moved, not vanished");
    let cases: Vec<(&str, Split)> = vec![
        ("rectangles 2x2", rectangles([NX, NY], [2, 2])),
        ("rectangles 3x3", rectangles([NX, NY], [3, 3])),
        ("greedy, speeds 3:1:1:2", greedy(&p, &devices(&[3.0, 1.0, 1.0, 2.0]), GreedyOptions::default())),
    ];
    for (name, s) in cases {
        let want = run(&p, &s, &model, steps).unwrap().values;
        assert_eq!(bits(&want), bits(&single), "{name}: exec::run");
        assert_eq!(bits(&run_wasm(&p, &s, steps, false, &wave_cfg())), bits(&want), "{name}");
        assert_eq!(bits(&run_wasm(&p, &s, steps, true, &wave_cfg())), bits(&want), "{name}, stale and duplicated messages");
    }
}

#[test]
fn a_malformed_plan_is_refused() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/split_actor.wasm");
    let bytes = std::fs::read(path).expect("build split-actor for wasm32 first");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let mut store = wasmi::Store::new(&engine, ());
    let linker: wasmi::Linker<()> = wasmi::Linker::new(&engine);
    let f = linker.instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
    let cfg = f.get_typed_func::<(u32, f64), ()>(&store, "dyne_cfg").unwrap();
    let init = f.get_typed_func::<(u32, u32, u32, u32, f64, f64, f64), i32>(&store, "dyne_init2d").unwrap();
    for (k, v) in [(CFG_MODEL, 1.0), (CFG_NX, 5.0), (CFG_NY, 5.0), (CFG_R, 0.2), (CFG_OWN, 3.0), (CFG_OWN, 2.0)] {
        cfg.call(&mut store, (k, v)).unwrap();
    }
    // own vertices not increasing
    assert_eq!(init.call(&mut store, (0, 0, 0, 0, 0.0, 0.0, 0.0)).unwrap(), INIT_BAD_PLAN);
    cfg.call(&mut store, (CFG_CLEAR, 0.0)).unwrap();
    for (k, v) in [(CFG_OWN, 2.0), (CFG_OWN, 3.0), (CFG_SEND, 2.0)] {
        cfg.call(&mut store, (k, v)).unwrap();
    }
    // a send list on a face that is not a link
    assert_eq!(init.call(&mut store, (0, 0, 0, 0, 0.0, 0.0, 0.0)).unwrap(), INIT_BAD_PLAN);
}

/// What the firmware can carry: the run-encoded plan fits the 4096-byte configuration message (leaving room for
/// the rest of the configuration), and every link's values fit one datagram (at most 1436 bytes: about 170 values).
#[test]
fn plans_fit_the_firmwares_limits() {
    let p = problem();
    let cases: Vec<(&str, Split)> = vec![
        ("rectangles 2x2", rectangles([NX, NY], [2, 2])),
        ("rectangles 3x3", rectangles([NX, NY], [3, 3])),
        ("greedy, 4 equal devices", greedy(&p, &devices(&[1.0; 4]), GreedyOptions::default())),
        ("greedy, speeds 3:1:1:2", greedy(&p, &devices(&[3.0, 1.0, 1.0, 2.0]), GreedyOptions::default())),
    ];
    for (name, s) in cases {
        for (d, pl) in plans(&p, &s).iter().enumerate() {
            let mut pairs: Vec<(u32, f64)> = runs(&pl.own).into_iter().map(|r| (CFG_OWN_RUN, r)).collect();
            for (face, (_, _, send, recv)) in pl.links.iter().enumerate() {
                assert!(send.len() <= 170 && recv.len() <= 170, "{name}, device {d}: a link carries more than 170 values");
                pairs.extend(runs(send).into_iter().map(|r| (CFG_SEND_RUN + face as u32, r)));
                pairs.extend(runs(recv).into_iter().map(|r| (CFG_RECV_RUN + face as u32, r)));
            }
            let json: usize = pairs.iter().map(|(k, v)| format!("[{k},{v}],").len()).sum();
            println!("{name}, device {d}: {} pairs, {json} bytes of cfg", pairs.len());
            assert!(json <= 3000, "{name}, device {d}: {json} bytes of plan (limit 3000 of the 4096-byte message)");
        }
    }
}

/// The boards' configurations from `dyne_split::board` (what `dyne-split-plan` writes), read field by field as
/// node-esp32 reads them (field2d.cfg, field2d.faces, ifaces), drive the .wasm devices; every device ends with the
/// CRC-32 the tool says the board must report.
#[test]
fn board_configurations_give_the_expected_checksums() {
    use dyne_split::board::{board_configs, crc32, Floats, HeatGrid};
    let heat = HeatGrid { nx: NX, ny: NY, r: R, hot: HOT, t_hot: T_HOT, t_cold: T_COLD };
    let p = heat.problem();
    let steps = 200;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/split_actor.wasm");
    let bytes = std::fs::read(path).expect("build split-actor for wasm32 first");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let cases: Vec<(&str, Split)> = vec![
        ("rectangles 3x3", rectangles([NX, NY], [3, 3])),
        ("greedy, speeds 3:1:1:2", greedy(&p, &devices(&[3.0, 1.0, 1.0, 2.0]), GreedyOptions::default())),
    ];
    for (name, s) in cases {
        let nd = s.device.iter().max().unwrap() + 1;
        let peers: Vec<String> = (0..nd).map(|i| format!("10.0.0.{}:4210", 10 + i)).collect();
        let boards = board_configs(&heat, &s, steps, &peers, 7, Floats::Exact).unwrap();
        let mut devs = Vec::new();
        let mut ends: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for b in &boards {
            let j: serde_json::Value = serde_json::from_str(&b.json).unwrap();
            assert_eq!(j["node"]["idx"], b.idx);
            let mut store = wasmi::Store::new(&engine, ());
            let linker: wasmi::Linker<()> = wasmi::Linker::new(&engine);
            let f = linker.instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
            let mem = f.get_memory(&store, "memory").unwrap();
            let mut w = Wasm { store, mem, buf: 0, f };
            for kv in j["field2d"]["cfg"].as_array().unwrap() {
                let (k, v) = (kv[0].as_u64().unwrap() as u32, kv[1].as_f64().unwrap());
                w.call::<(u32, f64), ()>("dyne_cfg", (k, v));
            }
            let faces = j["field2d"]["faces"].as_array().unwrap();
            for (face, fc) in faces.iter().enumerate() {
                if fc["key"] == "interface" {
                    let id = fc["iface"].as_u64().unwrap();
                    w.call::<(u32, u32, u64), ()>("dyne_set_face", (face as u32, BC_INTERFACE, id));
                    ends.entry(id as u32).or_default().push(b.idx);
                }
            }
            // every interface face has an ifaces entry with the neighbour's address, as the firmware checks
            let ifaces = j["ifaces"].as_array().unwrap();
            assert_eq!(ifaces.len(), faces.iter().filter(|f| f["key"] == "interface").count());
            for (e, (id, nb)) in ifaces.iter().zip(&b.links) {
                assert_eq!(e["id"].as_u64().unwrap() as u32, *id);
                assert_eq!(e["peer"].as_str().unwrap(), peers[*nb]);
            }
            assert_eq!(w.call::<(u32, u32, u32, u32, f64, f64, f64), i32>("dyne_init2d", (1, 1, 0, 0, 1.0, 1.0, 1.0)), 0);
            w.buf = w.call::<(), u32>("dyne_msg_buf", ());
            devs.push(w);
        }
        for _ in 0..steps {
            let mut mail: Vec<Vec<Vec<u8>>> = vec![Vec::new(); nd];
            for d in 0..nd {
                for (id, msg) in devs[d].outbox() {
                    let to = *ends[&id].iter().find(|&&e| e != d).unwrap();
                    mail[to].push(msg);
                }
            }
            for to in 0..nd {
                for m in &mail[to] {
                    assert_eq!(devs[to].inbox(m), INBOX_OK);
                }
                assert_eq!(devs[to].call::<(), i32>("dyne_step", ()), STEP_OK);
            }
        }
        for (d, b) in boards.iter().enumerate() {
            let n = devs[d].call::<(), u32>("dyne_len", ());
            let vals: Vec<f64> = (0..n).map(|k| devs[d].call::<u32, f64>("dyne_get", k)).collect();
            assert_eq!(crc32(&vals), b.expected_crc32, "{name}, device {d}");
        }
    }
}

/// issue #415: a device that joins as a new device sets its step number once, before its first step; its messages
/// are tagged with that step and only messages of that step are accepted.
#[test]
fn set_step_moves_the_step_number_before_the_first_step_only() {
    use dyne_wire::abi::field2d::{INBOX_REJECTED, STEP_MISSING_GHOST};
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/split_actor.wasm");
    let bytes = std::fs::read(path).expect("build split-actor for wasm32 first");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let p = problem();
    let s = rectangles([NX, NY], [2, 1]);
    let pl = plans(&p, &s);
    // before init: refused
    {
        let mut store = wasmi::Store::new(&engine, ());
        let linker: wasmi::Linker<()> = wasmi::Linker::new(&engine);
        let f = linker.instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
        let set = f.get_typed_func::<u64, i32>(&store, "dyne_set_step").unwrap();
        assert_eq!(set.call(&mut store, 5).unwrap(), -1, "refused before dyne_init2d");
    }
    let mut a = Wasm::new(&engine, &module, &pl[0], false, &heat_cfg());
    let mut b = Wasm::new(&engine, &module, &pl[1], false, &heat_cfg());
    assert_eq!(a.call::<u64, i32>("dyne_set_step", 37), 0);
    assert_eq!(a.call::<u64, i32>("dyne_set_step", 37), 0, "allowed again before the first step");
    assert_eq!(b.call::<u64, i32>("dyne_set_step", 37), 0);
    let (ma, mb) = (a.outbox(), b.outbox());
    for (_, m) in ma.iter().chain(&mb) {
        let (h, _, _) = dyne_wire::decode(&m[4..]).unwrap();
        assert_eq!(h.step, 37, "messages are tagged with the step set");
    }
    // a step-0 message from a device that did not move is refused; the step-37 one is taken
    let mut c = Wasm::new(&engine, &module, &pl[1], false, &heat_cfg());
    let (_, stale) = &c.outbox()[0];
    assert_eq!(a.inbox(stale), INBOX_REJECTED);
    assert_eq!(a.inbox(&mb[0].1), INBOX_OK);
    assert_eq!(a.call::<(), i32>("dyne_step", ()), STEP_OK);
    assert_eq!(a.call::<(), u64>("dyne_steps_done", ()), 38);
    assert_eq!(a.call::<u64, i32>("dyne_set_step", 3), -1, "refused after a step");
    // a device stepping without its neighbour's message reports it (the host decides whether that is expected)
    assert_eq!(b.call::<(), i32>("dyne_step", ()), STEP_MISSING_GHOST);
}
