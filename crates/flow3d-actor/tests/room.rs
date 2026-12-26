//! The built flow3d-actor.wasm on several simulated boards, its messages routed by link id (shuffled, with stale
//! copies and duplicates), gives the same bits as `dyne_native::flow3d::run` on one region (issue #539, part 2b).
//!
//! Needs the WebAssembly build first: `cargo build --release --target wasm32-unknown-unknown`.

use std::collections::BTreeMap;

use dyne_native::flow3d::{self, regions, Flow3dProblem, Q};
use dyne_wire::abi::field2d::{BC_INTERFACE, INBOX_OK, INBOX_REJECTED, STEP_OK};
use flow3d_actor::*;
use flow3d_core::board::{self, Room};

const TAU: f64 = 0.8;
const SPEED: f64 = 0.04;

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

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// The firmware steps per phase: the most pieces of at most `LINK_MAX` values any link of the split needs.
fn substeps(room: &Room) -> [usize; 2] {
    let mut k = [1, 1];
    for j in 0..room.regions() {
        let (mut send, mut recv, mut carry_t) = (vec![0; 1 << 14], vec![0; 1 << 14], vec![0; 1 << 12]);
        let sp = board::build(room, j, &mut send, &mut recv, &mut carry_t).unwrap();
        for l in 0..4 {
            k[l / 2] = k[l / 2].max(sp.send[l].1.div_ceil(LINK_MAX));
        }
    }
    k
}

/// Runs the room on one simulated board per region for `steps` airflow steps and returns the whole grid's
/// populations, and the firmware steps per airflow step.
fn run_wasm(n: [usize; 3], parts: [usize; 2], steps: u64, faults: bool) -> (Vec<f64>, usize) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/flow3d_actor.wasm");
    let bytes = std::fs::read(path).expect("build flow3d-actor for wasm32 first");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let room = Room { n, parts: [parts[0], parts[1], 1], tau: TAU, inlet: [0.0, 0.0, -SPEED], force: [0.0; 3] };
    let k = substeps(&room);
    let m = room.regions();
    // one link id per pair of neighbours; ends[id] = (lower region, upper region)
    let id = |a: usize, b: usize| (a.min(b) * 1000 + a.max(b)) as u32;
    let mut ends: BTreeMap<u32, (usize, usize)> = BTreeMap::new();
    let mut devs: Vec<Wasm> = (0..m)
        .map(|j| {
            let mut store = wasmi::Store::new(&engine, ());
            let linker: wasmi::Linker<()> = wasmi::Linker::new(&engine);
            let f = linker.instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
            let mem = f.get_memory(&store, "memory").unwrap();
            let mut w = Wasm { store, mem, buf: 0, f };
            let cfg = [
                (CFG_NX, n[0] as f64),
                (CFG_NY, n[1] as f64),
                (CFG_NZ, n[2] as f64),
                (CFG_PX, parts[0] as f64),
                (CFG_PY, parts[1] as f64),
                (CFG_INDEX, j as f64),
                (CFG_TAU, TAU),
                (CFG_INLET_SPEED, SPEED),
                (CFG_SUBSTEPS_X, k[0] as f64),
                (CFG_SUBSTEPS_Y, k[1] as f64),
            ];
            for (key, v) in cfg {
                w.call::<(u32, f64), ()>("dyne_cfg", (key, v));
            }
            for l in 0..4 {
                if let Some(nb) = room.neighbour(j, l) {
                    w.call::<(u32, u32, u64), ()>("dyne_set_face", (l as u32, BC_INTERFACE, id(j, nb) as u64));
                    ends.insert(id(j, nb), (j.min(nb), j.max(nb)));
                }
            }
            assert_eq!(w.call::<(u32, u32, u32, u32, f64, f64, f64), i32>("dyne_init2d", (0, 0, 0, 0, 0.0, 0.0, 0.0)), 0);
            w.buf = w.call::<(), u32>("dyne_msg_buf", ());
            w
        })
        .collect();
    let mut rng = Lcg(539);
    let mut stale: Vec<Vec<Vec<u8>>> = vec![Vec::new(); m];
    let fw_steps = steps * (k[0] + k[1]) as u64;
    for _ in 0..fw_steps {
        let mut inbox: Vec<Vec<Vec<u8>>> = vec![Vec::new(); m];
        for j in 0..m {
            for (link, msg) in devs[j].outbox() {
                let (a, b) = ends[&link];
                let to = if a == j { b } else { a };
                inbox[to].push(msg);
            }
        }
        for j in 0..m {
            let mut msgs = inbox[j].clone();
            if faults {
                if let Some(d) = msgs.first().cloned() {
                    msgs.push(d); // a duplicate
                }
                msgs.extend(stale[j].iter().cloned()); // last step's messages again
            }
            for i in (1..msgs.len()).rev() {
                msgs.swap(i, (rng.next() as usize) % (i + 1));
            }
            for msg in &msgs {
                let mut framed = msg.clone();
                framed.extend_from_slice(&0u32.to_le_bytes());
                let r = devs[j].inbox(&framed);
                assert!(r == INBOX_OK || (faults && r == INBOX_REJECTED), "inbox result {r}");
            }
            stale[j] = inbox[j].clone();
        }
        for d in devs.iter_mut() {
            assert_eq!(d.call::<(), i32>("dyne_step", ()), STEP_OK);
        }
    }
    let mut whole = vec![0.0; n[0] * n[1] * n[2] * Q];
    for (j, d) in devs.iter_mut().enumerate() {
        let blk = room.block(j);
        assert_eq!(d.call::<(), u32>("dyne_len", ()) as usize, blk.len() * Q);
        for c in 0..blk.len() {
            let (x, y, z) = (c % blk.n[0], (c / blk.n[0]) % blk.n[1], c / (blk.n[0] * blk.n[1]));
            let g = (blk.lo[0] + x) + n[0] * ((blk.lo[1] + y) + n[1] * (blk.lo[2] + z));
            for i in 0..Q {
                whole[g * Q + i] = d.call::<u32, f64>("dyne_get", (c * Q + i) as u32);
            }
        }
    }
    (whole, k[0] + k[1])
}

fn single(n: [usize; 3], steps: u64) -> Vec<f64> {
    let problem = Flow3dProblem::room(n, TAU, SPEED);
    flow3d::run(&problem, &regions(n, [1, 1, 1]), steps, &|_| vec![0])
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn boards_equal_one_region_on_the_coarse_room() {
    let n = [32, 16, 12];
    let want = single(n, 20);
    for parts in [[4, 4], [8, 2], [4, 2], [2, 2]] {
        if room_cells(n, parts) > CELLS_MAX {
            continue;
        }
        let (got, k) = run_wasm(n, parts, 20, false);
        assert!(same(&got, &want), "{parts:?} ({k} firmware steps per airflow step)");
    }
}

#[test]
fn boards_take_shuffled_stale_and_duplicated_messages() {
    let n = [16, 8, 6];
    let want = single(n, 10);
    for parts in [[4, 2], [2, 2], [3, 2]] {
        let (got, _) = run_wasm(n, parts, 10, true);
        assert!(same(&got, &want), "{parts:?}");
    }
}

/// The cells of the largest region of a split.
fn room_cells(n: [usize; 3], parts: [usize; 2]) -> usize {
    let room = Room { n, parts: [parts[0], parts[1], 1], tau: TAU, inlet: [0.0; 3], force: [0.0; 3] };
    (0..room.regions()).map(|j| room.block(j).len()).max().unwrap()
}
