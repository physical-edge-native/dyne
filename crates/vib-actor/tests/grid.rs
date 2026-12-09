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

/// Device d's sample i with nothing happening: gravity on z and small noise.
fn quiet(d: usize, i: u64) -> (i64, [f64; 3]) {
    let t = i as f64 / FS;
    let t_us = (t * 1e6) as i64 + 1;
    let mut x = (i ^ ((d as u64) << 40)).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    let noise = ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.002;
    (t_us, [noise, -noise, 9.81 + noise])
}

/// Device d's sample i: quiet, plus a 60 Hz burst from a tap at `src`, with amplitude ∝ r^(−1/2) (energy ∝ 1/r, the
/// decay the fit assumes).
fn sample(d: usize, i: u64, src: (f64, f64)) -> (i64, [f64; 3]) {
    let (t_us, [ax, ay, mut az]) = quiet(d, i);
    let t = i as f64 / FS;
    let (px, py) = dev_pos(d);
    let r = ((px - src.0).powi(2) + (py - src.1).powi(2)).sqrt().max(0.1);
    if t >= TAP_T {
        let s = t - TAP_T;
        az += 3.0 / r.sqrt() * (-s * 30.0).exp() * (2.0 * std::f64::consts::PI * 60.0 * s).sin();
    }
    (t_us, [ax, ay, az])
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
    run_with(devs, &|d, i| sample(d, i, src))
}

/// Runs the grid on any samples (device, sample index) -> (time stamp in µs, acceleration).
fn run_with(devs: &mut [Box<dyn Device>], sample: &dyn Fn(usize, u64) -> (i64, [f64; 3])) -> Vec<Vec<Vec<f64>>> {
    let mut next = vec![0u64; 9];
    let mut hist = Vec::new();
    for _ in 0..STEPS {
        for d in 0..9 {
            let until = devs[d].need();
            loop {
                let (t, a) = sample(d, next[d]);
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


// ==== The simulated floor through the devices (issue #202) ====
//
// The floor of crates/dyne-native/tests/vibration_floor.rs (the 2D wave equation on 4 m × 4 m, spacing 0.02 m, wave
// speed 100 m/s, absorbing edges, a Gaussian tap) gives the vertical acceleration at the nine devices, which sit at
// 0.5, 2.0 and 3.5 m on each axis: the same 3 × 3 grid as above, moved by (0.5, 0.5) m. The tap starts at the first
// sample of window 2. The devices get two windows of the floor's response on top of `quiet`, and only `quiet` after
// that (the absorbing edges have taken the wave out by then). Checks written before the first run: the loudest device
// locates every one of the design record's 10 taps within 0.25 m (the design record's tolerance), its fit equals
// vib-core's on the same records, and the WebAssembly devices give the same bits as the native ones on one tap.

mod floor {
    use std::sync::{Arc, Mutex};

    use dyne_native::decomp::{Block, Decomposition};
    use dyne_native::patch::{run_threaded, PatchError, PatchSolver};
    use dyne_native::wave2d::{Initial, Outer, Wave2dPatch, Wave2dProblem, MIN_POINTS};

    pub const POINTS: usize = 201;
    pub const H: f64 = 0.02;
    const C: f64 = 100.0;
    const SUB: u64 = 10;
    const SIGMA: f64 = 0.08;
    const AMP: f64 = 1e-3;
    /// The devices' offset on the floor: device d sits at dev_pos(d) + (OFFSET, OFFSET).
    pub const OFFSET: f64 = 0.5;
    /// Accelerations given to the devices: two windows of 208 samples.
    pub const K: usize = 2 * 208;
    /// The 10 fixed taps of the design record, in floor coordinates.
    pub const TAPS: [(f64, f64); 10] = [
        (1.00, 1.00), (2.10, 0.80), (3.20, 1.30), (0.90, 2.40), (2.00, 2.00),
        (2.75, 2.65), (3.40, 3.10), (1.30, 3.30), (2.45, 3.45), (1.70, 1.55),
    ];

    fn grid_index(d: usize) -> [usize; 2] {
        let idx = [25, 100, 175];
        [idx[d % 3], idx[d / 3]]
    }

    struct Sampled {
        inner: Wave2dPatch,
        points: Vec<(usize, usize)>,
        done: u64,
        out: Arc<Mutex<Vec<Vec<f64>>>>,
    }

    impl Sampled {
        fn new(p: &Wave2dProblem, b: &Block<2>, out: Arc<Mutex<Vec<Vec<f64>>>>) -> Result<Self, PatchError> {
            let mut points = Vec::new();
            for d in 0..9 {
                let g = grid_index(d);
                let (i, j) = (g[0] as isize - b.origin[0] as isize, g[1] as isize - b.origin[1] as isize);
                if i >= 0 && j >= 0 && (i as usize) < b.size[0] && (j as usize) < b.size[1] {
                    points.push((d, j as usize * b.size[0] + i as usize));
                }
            }
            let mut s = Sampled { inner: Wave2dPatch::new(p, b)?, points, done: 0, out };
            s.record()?;
            Ok(s)
        }
        fn record(&mut self) -> Result<(), PatchError> {
            if self.points.is_empty() {
                return Ok(());
            }
            let f = self.inner.field()?;
            let mut out = self.out.lock().unwrap();
            for &(d, at) in &self.points {
                out[d].push(f[at]);
            }
            Ok(())
        }
    }

    impl PatchSolver for Sampled {
        fn outbox(&mut self, out: &mut Vec<u8>) -> Result<(), PatchError> {
            self.inner.outbox(out)
        }
        fn inbox(&mut self, framed: &[u8]) -> Result<(), PatchError> {
            self.inner.inbox(framed)
        }
        fn step(&mut self) -> Result<(), PatchError> {
            self.inner.step()?;
            self.done += 1;
            if self.done % SUB == 0 {
                self.record()?;
            }
            Ok(())
        }
        fn field(&mut self) -> Result<Vec<f64>, PatchError> {
            self.inner.field()
        }
    }

    /// Vertical acceleration at every device: a[d][k] for k = 0..K, the second difference of the displacement around
    /// sample k + 1 (sample 0 is the tap's initial displacement, as in vibration_floor.rs).
    pub fn accelerations(tap: (f64, f64)) -> Vec<Vec<f64>> {
        let p = Wave2dProblem {
            points: [POINTS, POINTS],
            h: H,
            c: C,
            dt: 1.0 / (super::FS * SUB as f64),
            initial: Initial::Gauss { x0: tap.0, y0: tap.1, sigma: SIGMA, amp: AMP },
            outer: [Outer::Absorbing; 4],
        };
        let out = Arc::new(Mutex::new(vec![Vec::new(); 9]));
        let d = Decomposition::new(p.points, [3, 3], MIN_POINTS).unwrap();
        run_threaded(&d, SUB * (K as u64 + 1), |b| Sampled::new(&p, b, out.clone())).unwrap();
        let u = out.lock().unwrap().clone();
        let ts = 1.0 / super::FS;
        u.iter()
            .map(|u| {
                assert_eq!(u.len(), K + 2);
                (1..=K).map(|k| (u[k + 1] - 2.0 * u[k] + u[k - 1]) / (ts * ts)).collect()
            })
            .collect()
    }
}

/// The first sample of window 2 (time stamps (0.5, 0.75] s, see `quiet`).
const FLOOR_I0: u64 = 417;

fn floor_samples(acc: &[Vec<f64>]) -> impl Fn(usize, u64) -> (i64, [f64; 3]) + '_ {
    move |d, i| {
        let (t, mut a) = quiet(d, i);
        if i >= FLOOR_I0 && ((i - FLOOR_I0) as usize) < floor::K {
            a[2] += acc[d][(i - FLOOR_I0) as usize];
        }
        (t, a)
    }
}

/// Every tap of the design record is located within 0.25 m by the loudest device, through the devices' own windows,
/// the exchange and the fit; the fit equals vib-core's on the same records.
#[test]
fn floor_taps_are_located_by_the_devices() {
    let mut worst: f64 = 0.0;
    let mut report = String::new();
    for tap in floor::TAPS {
        let acc = floor::accelerations(tap);
        let h = run_with(&mut natives(), &floor_samples(&acc));
        let last = &h[16];
        let fitted: Vec<usize> = (0..9).filter(|&d| last[d][G_FIT_WINDOW as usize] == 2.0).collect();
        assert_eq!(fitted.len(), 1, "tap {tap:?}: exactly one device fits");
        let d = fitted[0];
        let o = &last[d];
        let (x, y) = (o[G_FIT_X as usize] + floor::OFFSET, o[G_FIT_Y as usize] + floor::OFFSET);
        let err = ((x - tap.0).powi(2) + (y - tap.1).powi(2)).sqrt();
        worst = worst.max(err);
        report += &format!("tap ({:.2}, {:.2}): device {d} -> ({x:.3}, {y:.3}), error {err:.3} m\n", tap.0, tap.1);
        let (i, j) = ((d % 3) as i64, (d / 3) as i64);
        let nb: Vec<usize> = (0..9).filter(|&m| ((m % 3) as i64 - i).abs() + ((m / 3) as i64 - j).abs() <= 2).collect();
        let pos: Vec<(f64, f64)> = nb.iter().map(|&m| dev_pos(m)).collect();
        let en: Vec<f64> = nb
            .iter()
            .map(|&m| h[14][m][G_ENERGY as usize] + h[14][m][G_ENERGY as usize + 1] + h[14][m][G_ENERGY as usize + 2])
            .collect();
        let f = locate_coarse_fine(&pos, &en, 0.2, 0.05, 0.025, Decay::Fixed(1.0)).unwrap();
        assert_eq!((f.x, f.y), (o[G_FIT_X as usize], o[G_FIT_Y as usize]), "tap {tap:?}");
    }
    println!("{report}worst error {worst:.3} m (tolerance 0.25 m)");
    assert!(worst <= 0.25, "{report}worst error {worst:.3} m exceeds 0.25 m");
}

/// On the simulated floor too, nine WebAssembly devices give the same bits as nine native ones.
#[test]
fn floor_wasm_grid_equals_native_grid() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/vib_actor.wasm");
    let bytes = std::fs::read(path).expect("build the WebAssembly file first (cargo build --release --target wasm32-unknown-unknown)");
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, &bytes[..]).unwrap();
    let acc = floor::accelerations(floor::TAPS[4]);
    let mut wasm: Vec<Box<dyn Device>> = (0..9).map(|d| Box::new(Wasm::new(&engine, &module, d)) as Box<dyn Device>).collect();
    let hw = run_with(&mut wasm, &floor_samples(&acc));
    let hn = run_with(&mut natives(), &floor_samples(&acc));
    for s in 0..STEPS {
        for d in 0..9 {
            for k in 0..G_LEN as usize {
                assert_eq!(hw[s][d][k].to_bits(), hn[s][d][k].to_bits(), "step {s} device {d} index {k}");
            }
        }
    }
    assert!(hn[16].iter().any(|o| o[G_FIT_WINDOW as usize] == 2.0));
}
