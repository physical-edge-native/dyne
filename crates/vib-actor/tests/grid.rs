//! Nine vib-actor devices on a 3 × 3 grid, exchanging through their mailboxes as a host would (issue #202): a tap is
//! located by the loudest device from its neighbourhood, and the WebAssembly devices give the same bits as the
//! native ones. The WebAssembly part needs the release build first (scripts/ci-check.sh builds it).
//! Written by an AI assistant (Claude Code).

use dyne_wire as wire;
use dyne_wire::abi::field2d::{BC_INTERFACE, BC_ZERO_GRAD, FACE_E, FACE_N, FACE_S, FACE_W, INBOX_OK};
use dyne_wire::abi::vib::*;
use vib_actor::{new_state, Vib};
use vib_core::{locate_coarse_fine, Decay};

const FS: f64 = 833.0;
const DT: f64 = 0.05;
const SPACING: f64 = 1.5;
const TAP_T: f64 = 0.6; // in window 2 (0.5–0.75 s)
const STEPS: usize = 30;

fn dev_pos(d: usize) -> (f64, f64) {
    ((d % 3) as f64 * SPACING, (d / 3) as f64 * SPACING)
}

/// Faces of device d: (face, kind, border id). Borders: 100 + 2j + i between (i, j) and (i+1, j); 200 + 3j + i
/// between (i, j) and (i, j+1).
fn faces(d: usize) -> [(u32, u32, u64); 4] {
    let (i, j) = (d % 3, d / 3);
    let f = |ok: bool, id: usize| if ok { (BC_INTERFACE, id as u64) } else { (BC_ZERO_GRAD, 0) };
    let w = f(i > 0, 100 + 2 * j + i.saturating_sub(1));
    let e = f(i < 2, 100 + 2 * j + i);
    let s = f(j > 0, 200 + 3 * j.saturating_sub(1) + i);
    let n = f(j < 2, 200 + 3 * j + i);
    [(FACE_W, w.0, w.1), (FACE_E, e.0, e.1), (FACE_S, s.0, s.1), (FACE_N, n.0, n.1)]
}

/// Device d's sample i: gravity on z, small noise, and a 60 Hz burst from a tap at `src`, with amplitude
/// ∝ r^(−1/2) (energy ∝ 1/r, the decay the fit assumes).
fn sample(d: usize, i: u64, src: (f64, f64)) -> (i64, [f64; 3]) {
    let t = i as f64 / FS;
    let t_us = (t * 1e6) as i64 + 1;
    let mut x = (i ^ ((d as u64) << 40)).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    let noise = ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.002;
    let (px, py) = dev_pos(d);
    let r = ((px - src.0).powi(2) + (py - src.1).powi(2)).sqrt().max(0.1);
    let mut az = 9.81 + noise;
    if t >= TAP_T {
        let s = t - TAP_T;
        az += 3.0 / r.sqrt() * (-s * 30.0).exp() * (2.0 * std::f64::consts::PI * 60.0 * s).sin();
    }
    (t_us, [noise, -noise, az])
}

/// What a host needs from a device.
trait Device {
    fn push(&mut self, t: i64, a: [f64; 3]) -> i32;
    fn need(&mut self) -> i64;
    fn outbox(&mut self) -> Vec<u8>;
    fn inbox(&mut self, bytes: &[u8]) -> i32;
    fn step(&mut self);
    fn get(&mut self, k: u32) -> f64;
}

impl Device for Vib {
    fn push(&mut self, t: i64, a: [f64; 3]) -> i32 {
        Vib::push(self, t, a)
    }
    fn need(&mut self) -> i64 {
        self.need_until()
    }
    fn outbox(&mut self) -> Vec<u8> {
        let n = self.outbox_read(usize::MAX);
        self.scratch_mut()[..n].to_vec()
    }
    fn inbox(&mut self, bytes: &[u8]) -> i32 {
        self.scratch_mut()[..bytes.len()].copy_from_slice(bytes);
        self.inbox_write(bytes.len())
    }
    fn step(&mut self) {
        Vib::step(self);
    }
    fn get(&mut self, k: u32) -> f64 {
        Vib::get(self, k)
    }
}

fn native(d: usize) -> Vib {
    let mut v = new_state();
    let (x, y) = dev_pos(d);
    v.cfg(CFG_AXIS, AXIS_Z as f64);
    v.cfg(CFG_POS_X, x);
    v.cfg(CFG_POS_Y, y);
    for (f, k, id) in faces(d) {
        v.set_face(f, k, id);
    }
    assert_eq!(v.init(DT), 0);
    v
}

/// Splits a mailbox into messages and returns (border id, message with its length prefix).
fn split(bytes: &[u8]) -> Vec<(u32, Vec<u8>)> {
    let mut out = Vec::new();
    let mut p = 0;
    while p + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        if len == 0 {
            break;
        }
        let (h, _, _) = wire::decode(&bytes[p + 4..p + 4 + len]).unwrap();
        out.push((h.src, bytes[p..p + 4 + len].to_vec()));
        p += 4 + len;
    }
    out
}

/// Runs the grid; returns every device's outputs after every step.
fn run(devs: &mut [Box<dyn Device>], src: (f64, f64)) -> Vec<Vec<Vec<f64>>> {
    let mut next = vec![0u64; 9];
    let mut hist = Vec::new();
    for _ in 0..STEPS {
        for d in 0..9 {
            let until = devs[d].need();
            loop {
                let (t, a) = sample(d, next[d], src);
                if t > until {
                    break;
                }
                assert_eq!(devs[d].push(t, a), PUSH_OK);
                next[d] += 1;
            }
        }
        // outboxes first, then deliver each message to the other device on its border
        let mut inboxes: Vec<Vec<u8>> = vec![Vec::new(); 9];
        for d in 0..9 {
            for (id, msg) in split(&devs[d].outbox()) {
                let to = (0..9).find(|&e| e != d && faces(e).iter().any(|f| f.1 == BC_INTERFACE && f.2 == id as u64));
                inboxes[to.unwrap()].extend_from_slice(&msg);
            }
        }
        for d in 0..9 {
            let mut b = inboxes[d].clone();
            b.extend_from_slice(&0u32.to_le_bytes());
            assert_eq!(devs[d].inbox(&b), INBOX_OK);
        }
        let mut row = Vec::new();
        for d in 0..9 {
            devs[d].step();
            row.push((0..G_LEN).map(|k| devs[d].get(k)).collect::<Vec<f64>>());
        }
        hist.push(row);
    }
    hist
}

fn natives() -> Vec<Box<dyn Device>> {
    (0..9).map(|d| Box::new(native(d)) as Box<dyn Device>).collect()
}

/// A tap is located by the loudest device from the records it holds, within 0.25 m, for taps near the centre and
/// near two corners; the result equals vib-core's fit on the same records.
#[test]
fn tap_is_located_by_the_loudest_device() {
    for src in [(1.7, 1.2), (0.4, 0.3), (2.6, 2.9)] {
        let h = run(&mut natives(), src);
        // window 2 ends at step 14; its fit runs two steps later
        let last = &h[16];
        let fitted: Vec<usize> = (0..9).filter(|&d| last[d][G_FIT_WINDOW as usize] == 2.0).collect();
        assert_eq!(fitted.len(), 1, "source {src:?}: exactly one device fits");
        let d = fitted[0];
        let o = &last[d];
        let (x, y) = (o[G_FIT_X as usize], o[G_FIT_Y as usize]);
        let err = ((x - src.0).powi(2) + (y - src.1).powi(2)).sqrt();
        assert!(err <= 0.25, "source {src:?}: located ({x}, {y}), error {err}");
        // one hop of relay: the device holds every device within two grid steps (its 3 × 3 neighbourhood, and the
        // devices two steps away in a straight line)
        let (i, j) = ((d % 3) as i64, (d / 3) as i64);
        let nb: Vec<usize> = (0..9).filter(|&m| ((m % 3) as i64 - i).abs() + ((m / 3) as i64 - j).abs() <= 2).collect();
        assert_eq!(o[G_FIT_DEVICES as usize], nb.len() as f64);
        assert_eq!(o[G_HELD as usize], nb.len() as f64);
        // vib-core directly, on the window-2 energies of the same devices (window 2 ends at step 14)
        let pos: Vec<(f64, f64)> = nb.iter().map(|&m| dev_pos(m)).collect();
        let en: Vec<f64> = nb
            .iter()
            .map(|&m| h[14][m][G_ENERGY as usize] + h[14][m][G_ENERGY as usize + 1] + h[14][m][G_ENERGY as usize + 2])
            .collect();
        let f = locate_coarse_fine(&pos, &en, 0.2, 0.05, 0.025, Decay::Fixed(1.0)).unwrap();
        assert_eq!((f.x, f.y), (x, y), "source {src:?}");
        assert!((f.residual - o[G_FIT_RESIDUAL as usize]).abs() <= 1e-12 * f.residual.abs().max(1e-300));
    }
}

struct Wasm {
    store: wasmi::Store<()>,
    mem: wasmi::Memory,
    buf: u32,
    f: wasmi::Instance,
}

impl Wasm {
    fn new(engine: &wasmi::Engine, module: &wasmi::Module, d: usize) -> Self {
        let mut store = wasmi::Store::new(engine, ());
        let linker: wasmi::Linker<()> = wasmi::Linker::new(engine);
        let f = linker.instantiate(&mut store, module).unwrap().start(&mut store).unwrap();
        let mem = f.get_memory(&store, "memory").unwrap();
        let mut w = Wasm { store, mem, buf: 0, f };
        let (x, y) = dev_pos(d);
        for (k, v) in [(CFG_AXIS, AXIS_Z as f64), (CFG_POS_X, x), (CFG_POS_Y, y)] {
            w.call::<(u32, f64), ()>("dyne_cfg", (k, v));
        }
        for (face, kind, id) in faces(d) {
            w.call::<(u32, u32, u64), ()>("dyne_set_face", (face, kind, id));
        }
        assert_eq!(w.call::<(u32, u32, u32, u32, f64, f64, f64), i32>("dyne_init2d", (1, 1, 0, 0, 1.0, 0.0, DT)), 0);
        w.buf = w.call::<(), u32>("dyne_msg_buf", ());
        w
    }
    fn call<P: wasmi::WasmParams, R: wasmi::WasmResults>(&mut self, name: &str, p: P) -> R {
        self.f.get_typed_func::<P, R>(&self.store, name).unwrap().call(&mut self.store, p).unwrap()
    }
}

impl Device for Wasm {
    fn push(&mut self, t: i64, a: [f64; 3]) -> i32 {
        self.call("dyne_imu_push", (t, a[0], a[1], a[2], 0.0, 0.0, 0.0))
    }
    fn need(&mut self) -> i64 {
        self.call("dyne_imu_need_until_us", ())
    }
    fn outbox(&mut self) -> Vec<u8> {
        let cap: u32 = self.call("dyne_msg_cap", ());
        let n: u32 = self.call("dyne_outbox_read", (self.buf, cap));
        let mut v = vec![0u8; n as usize];
        self.mem.read(&self.store, self.buf as usize, &mut v).unwrap();
        v
    }
    fn inbox(&mut self, bytes: &[u8]) -> i32 {
        self.mem.write(&mut self.store, self.buf as usize, bytes).unwrap();
        self.call("dyne_inbox_write", (self.buf, bytes.len() as u32))
    }
    fn step(&mut self) {
        let _: i32 = self.call("dyne_step", ());
    }
    fn get(&mut self, k: u32) -> f64 {
        self.call("dyne_get", k)
    }
}

/// Nine WebAssembly devices give the same bits as nine native ones, every output at every step.
#[test]
fn wasm_grid_equals_native_grid() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/vib_actor.wasm");
    let bytes = std::fs::read(path).expect("build the WebAssembly file first (cargo build --release --target wasm32-unknown-unknown)");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let src = (1.7, 1.2);
    let mut wasm: Vec<Box<dyn Device>> = (0..9).map(|d| Box::new(Wasm::new(&engine, &module, d)) as Box<dyn Device>).collect();
    let hw = run(&mut wasm, src);
    let hn = run(&mut natives(), src);
    for s in 0..STEPS {
        for d in 0..9 {
            for k in 0..G_LEN as usize {
                assert_eq!(hw[s][d][k].to_bits(), hn[s][d][k].to_bits(), "step {s} device {d} index {k}");
            }
        }
    }
    assert!(hn[16].iter().any(|o| o[G_FIT_WINDOW as usize] == 2.0));
}

