//! One executor for heat and waves from any split, bit-exact against the single-device run and against
//! dyne-native's own wave solver (issue #332, step 3).

use dyne_native::decomp::Decomposition;
use dyne_native::patch::run_single as native_single;
use dyne_native::wave2d::{Initial, Outer, Wave2dPatch, Wave2dProblem};
use dyne_split::build::{grid, rectangles, Stencil};
use dyne_split::exec::{run, run_single, ExecError, VertexModel};
use dyne_split::partition::{greedy, GreedyOptions};
use dyne_split::{evaluate, Device, Devices, Link, Problem, Split, Vertex};

const NX: usize = 41;
const NY: usize = 41;

fn problem() -> Problem {
    grid([NX, NY], Stencil::Axis, Vertex { ops: 10.0, memory: 16, out_bytes: 8, raw_owner: None })
}

fn edge(v: usize) -> bool {
    let (i, j) = (v % NX, v / NX);
    i == 0 || j == 0 || i == NX - 1 || j == NY - 1
}

/// The 2D wave equation with fixed edges (value 0), the same operations as dyne-native's `Wave2dPatch` and
/// Dyne's `wave2d-actor`: lap = (W − 2u + E) + (S − 2u + N); first step u + (ν²/2)·lap, then 2u − u_prev + ν²·lap.
struct Wave {
    h: f64,
    nu2: f64,
    half_nu2: f64,
    x0: f64,
    y0: f64,
    sigma: f64,
    amp: f64,
}

impl Wave {
    fn new(h: f64, c: f64, dt: f64) -> Self {
        let nu = c * dt / h;
        let nu2 = nu * nu;
        Wave { h, nu2, half_nu2: 0.5 * nu2, x0: 0.3, y0: 0.6, sigma: 0.08, amp: 1.0 }
    }
}

impl VertexModel for Wave {
    type State = (f64, f64); // (u^n, u^{n-1})
    fn init(&self, v: usize) -> (f64, f64) {
        if edge(v) {
            return (0.0, 0.0);
        }
        let x = ((v % NX) as f64) * self.h;
        let y = ((v / NX) as f64) * self.h;
        let (dx, dy) = (x - self.x0, y - self.y0);
        (self.amp * libm::exp(-(dx * dx + dy * dy) / (2.0 * self.sigma * self.sigma)), 0.0)
    }
    fn value(&self, _v: usize, s: &(f64, f64)) -> f64 {
        s.0
    }
    fn update(&self, v: usize, step: u64, own: &(f64, f64), input: &dyn Fn(usize) -> f64) -> (f64, f64) {
        if edge(v) {
            return (0.0, own.0);
        }
        let u = own.0;
        let lap = (input(v - 1) - 2.0 * u + input(v + 1)) + (input(v - NX) - 2.0 * u + input(v + NX));
        let new = if step == 0 { u + self.half_nu2 * lap } else { 2.0 * u - own.1 + self.nu2 * lap };
        (new, u)
    }
}

/// Explicit heat equation with fixed edges: u + r·((W − 2u + E) + (S − 2u + N)), a hot square in the middle.
struct Heat {
    r: f64,
}

impl VertexModel for Heat {
    type State = f64;
    fn init(&self, v: usize) -> f64 {
        let (i, j) = (v % NX, v / NX);
        if (15..26).contains(&i) && (12..20).contains(&j) {
            100.0
        } else {
            20.0
        }
    }
    fn value(&self, _v: usize, s: &f64) -> f64 {
        *s
    }
    fn update(&self, v: usize, _step: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
        if edge(v) {
            return *u;
        }
        let u = *u;
        u + self.r * ((input(v - 1) - 2.0 * u + input(v + 1)) + (input(v - NX) - 2.0 * u + input(v + NX)))
    }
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

/// Splits of the 41 × 41 grid: rectangles, greedy regions for equal and unequal devices, and a scattered one
/// that no partitioner would choose (every vertex on device (7919·v) mod 5).
fn splits(p: &Problem) -> Vec<(&'static str, Split, Devices)> {
    let mut out = Vec::new();
    out.push(("rectangles 2x2", rectangles([NX, NY], [2, 2]), devices(&[1.0; 4])));
    out.push(("rectangles 3x5", rectangles([NX, NY], [3, 5]), devices(&[1.0; 15])));
    let d = devices(&[1.0; 4]);
    out.push(("greedy, 4 equal devices", greedy(p, &d, GreedyOptions::default()), d));
    let d = devices(&[8.0, 1.0, 1.0, 2.0]);
    out.push(("greedy, speeds 8:1:1:2", greedy(p, &d, GreedyOptions::default()), d));
    let scattered = Split { device: (0..p.len()).map(|v| (7919 * v) % 5).collect() };
    out.push(("scattered over 5", scattered, devices(&[1.0; 5])));
    out
}

#[test]
fn wave_equals_dyne_natives_solver_bit_for_bit() {
    let (h, c, dt) = (1.0 / 40.0, 1.0, 0.0125); // Courant number 0.5
    let model = Wave::new(h, c, dt);
    let steps = 150;
    let p = problem();
    let single = run_single(&p, &model, steps).unwrap();

    // dyne-native's wave solver on the whole grid, the reference the existing checks use
    let wp = Wave2dProblem {
        points: [NX, NY],
        h,
        c,
        dt,
        initial: Initial::Gauss { x0: 0.3, y0: 0.6, sigma: 0.08, amp: 1.0 },
        outer: [Outer::Fixed(0.0); 4],
    };
    let dec = Decomposition::new([NX, NY], [1, 1], 3).unwrap();
    let mut patch = Wave2dPatch::new(&wp, &dec.blocks[0]).unwrap();
    let native = native_single(&mut patch, steps).unwrap();
    let bits = |f: &[f64]| f.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&single.values), bits(&native), "executor, single device = dyne-native's solver");
    assert!(single.values.iter().any(|&x| x.abs() > 0.05), "the wave has moved, not vanished");

    for (name, s, d) in splits(&p) {
        let r = run(&p, &s, &model, steps).unwrap();
        assert_eq!(bits(&r.values), bits(&single.values), "{name}");
        let cost = evaluate(&p, &d, &s).bytes;
        assert!(r.bytes_per_step.iter().all(|&b| b == cost), "{name}: bytes sent = cost model");
    }
}

#[test]
fn heat_is_bit_exact_on_every_split() {
    let model = Heat { r: 0.2 };
    let p = problem();
    let single = run_single(&p, &model, 300).unwrap();
    assert!(single.bytes_per_step.iter().all(|&b| b == 0));
    for (name, s, d) in splits(&p) {
        let r = run(&p, &s, &model, 300).unwrap();
        let same = r.values.iter().zip(&single.values).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "{name}");
        assert_eq!(r.bytes_per_step[0], evaluate(&p, &d, &s).bytes, "{name}");
        println!("heat, {name}: {} bytes per step", r.bytes_per_step[0]);
    }
}

#[test]
fn reading_a_value_that_is_not_an_input_is_an_error() {
    // a model that reads two points to the east, which the 5-point grid does not provide
    struct Wrong;
    impl VertexModel for Wrong {
        type State = f64;
        fn init(&self, _: usize) -> f64 {
            0.0
        }
        fn value(&self, _: usize, s: &f64) -> f64 {
            *s
        }
        fn update(&self, v: usize, _: u64, u: &f64, input: &dyn Fn(usize) -> f64) -> f64 {
            if edge(v) || edge(v + 1) {
                *u
            } else {
                input(v + 2)
            }
        }
    }
    let p = problem();
    let r = run(&p, &rectangles([NX, NY], [2, 2]), &Wrong, 1);
    assert!(matches!(r, Err(ExecError::NotAnInput { .. })), "{r:?}");
    // with threads the error is reported too, after every device finished its steps (none is left waiting)
    let r = dyne_split::threads::run_threads(&p, &rectangles([NX, NY], [2, 2]), &Wrong, 5);
    assert!(matches!(r, Err(ExecError::NotAnInput { .. })), "{r:?}");
}

/// The executor with real messages, one thread per device, gives the same bits as the simulated executor on every
/// split, run after run (the threads' timing differs each time).
#[test]
fn threads_give_the_same_bits() {
    use dyne_split::threads::run_threads;
    let p = problem();
    let wave = Wave::new(1.0 / 40.0, 1.0, 0.0125);
    let heat = Heat { r: 0.2 };
    for (name, s, _) in splits(&p) {
        let w = run(&p, &s, &wave, 150).unwrap();
        let h = run(&p, &s, &heat, 300).unwrap();
        for _ in 0..3 {
            assert_eq!(run_threads(&p, &s, &wave, 150).unwrap(), w, "wave, {name}");
            assert_eq!(run_threads(&p, &s, &heat, 300).unwrap(), h, "heat, {name}");
        }
    }
}
