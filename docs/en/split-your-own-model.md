# Guide: split your own model with dyne-split

This guide takes a model that Dyne does not ship and that is not a grid, splits it over a few devices of
different speed, and checks that the split gives exactly the same bits as one device. Everything runs on a PC.
It needs no boards and no WebAssembly.

The model is a ring of 60 coupled oscillators (masses joined by springs), with a few springs across the ring.
The finished code is
[`crates/dyne-split/examples/split_ring_oscillators.rs`](../../crates/dyne-split/examples/split_ring_oscillators.rs),
and CI runs it and compares its output with the outputs quoted here.

```sh
cargo run -p dyne-split --example split_ring_oscillators
```

You need Rust ([installation](installation.md), step 1). The library is the `dyne-split` crate in this
repository. Its API documentation is built with `cargo doc -p dyne-split --open`.

## The idea in one paragraph

You describe your model as a **graph**. Each vertex is a unit of work and state: here one mass. Each edge `u -> v`
says that `v`'s next step needs `u`'s current value. You say what one vertex does in one step. You list the
**devices** at hand: their speed, memory and links. dyne-split chooses which device runs which vertex (a
**split**), estimates what that split costs per step, runs it with one thread per device exchanging only
messages, runs the same model on one device, and compares the two results bit for bit.

## 1. The problem graph

Every mass needs the positions of its two neighbours on the ring. Every sixth mass is also tied to the mass
opposite it. The graph is written by hand:

```rust
let mass = Vertex { ops: 12.0, memory: 16, out_bytes: 8, raw_owner: None };
let mut p = Problem::default();
for _ in 0..N {
    p.add(mass);
}
for v in 0..N {
    p.need(v, (v + N - 1) % N); // left neighbour on the ring
    p.need(v, (v + 1) % N); // right neighbour
    if v % CHORD == 0 {
        p.need(v, (v + N / 2) % N); // the mass across the ring
    }
}
```

`Vertex` holds the figures the cost model uses:

- `ops`: operations per step;
- `memory`: bytes of state;
- `out_bytes`: bytes of the value sent to other devices;
- `raw_owner`: set it if the vertex holds raw sensor data that must stay with its owner.

For grids, `dyne_split::build::grid` writes the graph for you, as in the
[heat example](../../crates/dyne-split/examples/split_heat_on_pc.rs).

## 2. What one vertex does: `VertexModel`

```rust
impl VertexModel for Oscillators {
    type State = (f64, f64); // position, velocity
    fn init(&self, v: usize) -> (f64, f64) { ... }          // the state before the first step
    fn value(&self, _v: usize, s: &(f64, f64)) -> f64 {     // what other vertices see
        s.0
    }
    fn update(&self, v: usize, step: u64, s: &(f64, f64), input: &dyn Fn(usize) -> f64) -> (f64, f64) {
        let (x, vel) = *s;
        let mut force = 0.0;
        for u in ties(v) {                 // always the same order, on any device
            force += self.k * (input(u) - x);
        }
        let vel = vel + self.dt * force;
        (x + self.dt * vel, vel)
    }
}
```

The one rule: **`update` may depend only on its arguments**. These are the vertex, the step, its own state, and
the values of the inputs you declared in the graph (`input(u)`). It must use them in an order that does not
depend on where the vertex runs. Follow that rule and every split gives the same bits as one device, because a
split changes where a vertex is computed, never how. Reading an input you did not declare is reported as an error.

## 3. The devices at hand

```rust
let slow = Device { ops_per_s: 1e6, memory: 64 << 10, joules_per_op: 1e-9, power_w: None, domain: 0, central: false };
let fast = Device { ops_per_s: 4e6, ..slow };
let devices = Devices { devices: vec![slow, slow, fast], links: vec![link(0, 1), link(0, 2), link(1, 2)] };
```

The figures in this example are placeholders, not measurements of real boards. Use your own: a device's
sustained operations per second, its memory for vertices, its energy per operation, an optional power budget,
and for each link its bandwidth, latency, loss rate and energy per bit.

## 4. One call

```rust
let arcs = Split { device: (0..N).map(|v| v / (N / 3)).collect() };
let regions = greedy(&problem, &devices, GreedyOptions::default());
let out = split_and_run(&problem, &devices, &model, 400, &Options::new(Choice::Best(vec![arcs, regions])))?;
println!("{out}");
```

`Choice::Best` takes candidate splits and picks:

1. the ones that break no hard constraint (memory, deadline, power, raw data leaving its owner, devices that must
   talk but have no link);
2. among those, the shortest step by the cost model;
3. then the fewest bytes.

`Choice::Given(split)` runs one split, and `Choice::Greedy(options)` grows regions on any graph. Here the
candidates are equal arcs of 20 masses, and regions grown in proportion to device speed. The output:

```
ring of 60 masses, a chord at every 6th, 3 devices (speeds 1, 1, 4), 400 steps
  candidate equal arcs: 2.720 ms per step, 128 bytes between devices
  candidate greedy regions: 2.523 ms per step, 96 bytes between devices
chosen split: greedy regions
vertices per device: [9, 10, 41]
cost model, per step: 2.523 ms, 96 bytes between devices, 7.752e-5 J
  device 0: compute 0.108 ms, receive 2.240 ms, sends 24 B, receives 24 B
  device 1: compute 0.120 ms, receive 2.320 ms, sends 32 B, receives 32 B
  device 2: compute 0.123 ms, receive 2.400 ms, sends 40 B, receives 40 B
bytes sent match the cost model: yes
bit-exact with the single-device run: yes
```

How to read it:

- **The split.** The fast device gets about four times as many masses as each slow one, and fewer springs cross
  between devices (96 bytes per step against 128).
- **The costs** come from the cost model, not from timing the threads. Here the step is dominated by receiving:
  2.2–2.4 ms of a link's latency and bandwidth against about 0.1 ms of computing. With these figures, splitting
  only pays if the links get faster or the work per mass grows.
- **"bytes sent match the cost model"** compares the bytes the threads actually sent with the model's bytes per
  step.
- **"bit-exact"** compares every mass's final position, bit for bit, with the run on one device.

## 5. When the answer is "no"

Run the example with `--broken`:

```sh
cargo run -p dyne-split --example split_ring_oscillators -- --broken
```

The broken model adds a damping term computed from a running sum over the masses updated before this one in
the same step. It keeps that sum in a variable shared by the masses on one thread. That breaks the rule of
section 2: the sum depends on which masses share a device and in what order they are visited, as a sum over a
whole block of a grid does. The last lines become:

```
bytes sent match the cost model: yes
first difference: after step 8, vertex 0 on device 2 (split 0x3c650c17cca958e9, single 0x3c650c1b49c1af17), inputs from other devices [1]
bit-exact with the single-device run: no
```

The **first difference** names:

- the first step after which any value differs;
- the lowest-numbered vertex that differs then, and its device;
- both values as bits;
- which of its inputs arrived from other devices.

Start looking there. dyne-split finds it by replaying the split and the single run step by step on one thread,
so it adds no cost to a run that is bit-exact. If the replay cannot reproduce the difference, the output says
that the model depends on more than its arguments, such as state shared between vertices or the threads' timing.

The usual causes and their fixes are listed in
[`docs/2026-12-12-bit-exact-conditions.md`](../2026-12-12-bit-exact-conditions.md) (section B, in English). The
most common one: a sum, mean or norm over many vertices computed per device and then combined. Floating-point
addition is not associative, so the result depends on the split. Gather the values by vertex number and add them
in that fixed order instead.

## 6. Limits

- **The costs are a model, not a measurement.** They are as good as the figures you give. For Dyne's own 2D heat
  and wave solvers, `dyne_split::instructions` gives measured instructions per point and step. Those are counts
  of WebAssembly instructions for one compiler, not time or energy; a device's speed and energy per operation
  have to be measured on the device.
- **The run here is on a PC.** Threads stand in for devices, and messages never get lost or delayed. Dyne's
  simulators (`dyne-sim`, `dyne-sim2d`) add loss, delay and devices leaving and rejoining, for solvers built as
  WebAssembly modules ([tutorial](tutorial.md)). Running dyne-split plans on ESP32 boards is a separate,
  hardware-dependent step.
- **Bit-exact is checked for the steps you run**, against the same model on one device. It says nothing about
  whether the model itself is accurate.

---

_Written by an AI assistant (Claude Code), 2026-12-16, for issue #383. The outputs quoted above are checked in CI
(`scripts/ci-check.sh`, step 52)._
