//! The training of [`crate::sn::limb_net`] on messages that come late or are lost.
//!
//! In the realtime mode ([`crate::sn::limb_run`]) nobody waits: a part uses the newest value that has reached it. Here the model is trained as it
//! runs there. A sample is one step of a recorded run of the body, and the values that other parts sent at earlier steps are computed
//! from the inputs of those steps, back to the values that use nothing older. The gradient goes back the same way, so what a part sends is
//! trained to be of use when it arrives.
//!
//! **How late.** Every piece of [`PIECE`] samples has one delay, drawn from [`Late::steps`], and one share of lost messages, drawn from [`Late::drops`]. As in
//! the run, a delay holds for every message between devices, a message is there or not for all its receivers on one device, the newest that arrived
//! is used, and zeros are used where nothing has come since the start of the recorded run.
//!
//! **Bits.** The samples of a piece are computed together, with the sums in one fixed order that depends on neither the processor nor the number of
//! threads. It is another order than [`limb_net::fit`]'s, so the two give other bits.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

use std::collections::BTreeMap;
use std::prelude::v1::*;
use std::vec;

use crate::products::add_products;
use crate::sn::data::Rng;
use crate::sn::limb_net::{self, add, Layer, Layers, Net, Progress, Training, PIECE};

/// An older value than this many steps behind the delay is not looked for: zeros are used.
const OLDEST: usize = 8;

/// How messages come while the model is trained.
#[derive(Clone, Debug, PartialEq)]
pub struct Late {
    /// The delays in steps, one of which every piece draws.
    pub steps: Vec<usize>,
    /// The shares of lost messages, one of which every piece draws.
    pub drops: Vec<f64>,
}

/// Recorded runs: `x` and `y` as in [`limb_net::Samples`], a row per step, in their order.
pub struct Rows<'a> {
    pub x: &'a [f32],
    pub y: &'a [f32],
    /// The row at which the recorded run of each row starts.
    pub start: &'a [usize],
    /// The rows that are trained on. The others are only the past of these.
    pub targets: &'a [usize],
}

/// Where the parts of the body and the global model are computed: numbers of devices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Places {
    pub part: Vec<usize>,
    pub global: usize,
}

/// A value of the model, `back` steps before the sample's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum What {
    /// The state of a part after this many rounds.
    State(usize, usize),
    Summary(usize),
    /// The corrections of all parts, with what the global model computes on the way.
    Corrections,
    /// What a part sends in a round.
    Message(usize, usize),
}

type Key = (What, usize);

/// One computed value of all samples of a piece, and what its way back needs.
struct Node {
    key: Key,
    value: Vec<f32>,
    /// What the layer took in, and for the global model what is between its two layers.
    taken: Vec<f32>,
    between: Vec<f32>,
    /// Whether the value exists, per sample: 1 or 0.
    there: Vec<f32>,
    /// The values it was computed from: the node, and where it is in `taken`.
    from: Vec<(usize, usize)>,
}

struct Piece<'a> {
    net: &'a Net,
    l: &'a Layers,
    /// The weights the other way round, for the way back.
    turned: &'a [f32],
    rows: &'a Rows<'a>,
    places: &'a Places,
    samples: &'a [usize],
    delay: usize,
    drop: f64,
    seed: u64,
    nodes: Vec<Node>,
    at: BTreeMap<Key, usize>,
}

fn turn(from: &[f32], rows: usize, cols: usize, to: &mut [f32]) {
    const SIDE: usize = 16;
    for r0 in (0..rows).step_by(SIDE) {
        for c0 in (0..cols).step_by(SIDE) {
            for r in r0..(r0 + SIDE).min(rows) {
                for c in c0..(c0 + SIDE).min(cols) {
                    to[c * rows + r] = from[r * cols + c];
                }
            }
        }
    }
}

fn relu(y: &mut [f32]) {
    y.iter_mut().for_each(|v| *v = if *v > 0.0 { *v } else { 0.0 });
}

fn through(dy: &mut [f32], y: &[f32]) {
    dy.iter_mut().zip(y).for_each(|(d, y)| *d = if *y > 0.0 { *d } else { 0.0 });
}

impl Piece<'_> {
    fn count(&self) -> usize {
        self.samples.len()
    }

    /// `W x + b` of every sample.
    fn forward(&self, l: Layer, x: &[f32]) -> Vec<f32> {
        let (w, b) = self.net.v[l.at..l.at + l.len()].split_at(l.n_in * l.n_out);
        let mut y = b.repeat(self.count());
        add_products(x, l.n_in, 0, w, l.n_out, &mut y, l.n_out, 0);
        y
    }

    /// Adds to the gradient what the layer's outputs ask for, and gives what its inputs ask for.
    fn backward(&self, grad: &mut [f32], l: Layer, x: &[f32], dy: &[f32], wanted: bool) -> Vec<f32> {
        let n = self.count();
        let (gw, gb) = grad[l.at..l.at + l.len()].split_at_mut(l.n_in * l.n_out);
        dy.chunks_exact(l.n_out).for_each(|d| add(gb, d));
        let mut columns = vec![0.0; x.len()];
        turn(x, n, l.n_in, &mut columns);
        add_products(&columns, n, 0, dy, l.n_out, gw, l.n_out, 0);
        let mut dx = vec![0.0; if wanted { x.len() } else { 0 }];
        if wanted {
            add_products(dy, l.n_out, 0, &self.turned[l.at..l.at + l.n_in * l.n_out], l.n_in, &mut dx, l.n_in, 0);
        }
        dx
    }

    /// How many steps before `back` the newest value was sent that has come from one device to another by then; `None` if there is none.
    fn age(&self, kind: usize, of: usize, from: usize, to: usize, back: usize) -> Option<usize> {
        if from == to {
            return Some(0);
        }
        let lost = |sent: usize| {
            let mut rng = Rng(self.seed);
            for v in [kind, of, to, sent] {
                rng = Rng(rng.next_u64().wrapping_add((v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            }
            rng.unit() < self.drop
        };
        (self.delay..self.delay + OLDEST).find(|a| !lost(back + a))
    }

    /// 1 for every sample whose recorded run had begun `back` steps earlier.
    fn begun(&self, back: usize) -> Vec<f32> {
        self.samples.iter().map(|&t| if t >= back + self.rows.start[t] { 1.0 } else { 0.0 }).collect()
    }

    /// Puts the value of `node` into columns `at..` of `taken`, zeros where it does not exist.
    fn put(&self, taken: &mut [f32], width: usize, at: usize, node: usize) {
        let node = &self.nodes[node];
        let n = node.value.len() / self.count();
        for ((to, v), there) in taken.chunks_exact_mut(width).zip(node.value.chunks_exact(n)).zip(&node.there) {
            if *there > 0.0 {
                add(&mut to[at..at + n], v);
            }
        }
    }

    /// The node of a value, computed if it is not there yet.
    fn node(&mut self, key: Key) -> usize {
        if let Some(&k) = self.at.get(&key) {
            return k;
        }
        let net = self.net;
        let (s, n) = (&net.shape, self.count());
        let (w, k, d) = (s.width, s.message, s.summary);
        let back = key.1;
        let mut there = self.begun(back);
        let (mut between, mut from) = (Vec::new(), Vec::new());
        let (taken, value) = match key.0 {
            What::State(p, 0) => {
                let range = Net::offsets(&s.inputs, p);
                let nx: usize = s.inputs.iter().sum();
                let mut x = Vec::with_capacity(n * range.len());
                for &t in self.samples {
                    let row = t.saturating_sub(back).max(self.rows.start[t]);
                    x.extend(net.scaled(p, &self.rows.x[row * nx..(row + 1) * nx][range.clone()]));
                }
                let mut h = self.forward(self.l.parts[p].encoder, &x);
                relu(&mut h);
                (x, h)
            }
            What::State(p, r) => {
                let before = self.node((What::State(p, r - 1), back));
                let all = w + k + d;
                from.push((before, 0));
                for &q in &s.joined[p] {
                    if let Some(age) = self.age(2 + r - 1, q, self.places.part[q], self.places.part[p], back) {
                        from.push((self.node((What::Message(q, r - 1), back + age)), w));
                    }
                }
                let mut taken = vec![0.0; n * all];
                if let Some(age) = self.age(1, p, self.places.global, self.places.part[p], back).filter(|_| s.has_global) {
                    let g = self.node((What::Corrections, back + age));
                    from.push((g, w + k));
                    let g = &self.nodes[g];
                    for ((to, v), there) in taken.chunks_exact_mut(all).zip(g.value.chunks_exact(d * s.parts())).zip(&g.there) {
                        if *there > 0.0 {
                            to[w + k..].copy_from_slice(&v[p * d..(p + 1) * d]);
                        }
                    }
                }
                for &(node, at) in from.iter().filter(|f| f.1 < w + k) {
                    self.put(&mut taken, all, at, node);
                }
                let mut u = self.forward(self.l.parts[p].rounds[r - 1].1, &taken);
                relu(&mut u);
                let mut h = self.nodes[before].value.clone();
                add(&mut h, &u);
                between = u;
                (taken, h)
            }
            What::Summary(p) => {
                let h = self.node((What::State(p, 0), back));
                from.push((h, 0));
                (Vec::new(), self.forward(self.l.parts[p].summary, &self.nodes[h].value))
            }
            What::Message(p, r) => {
                let h = self.node((What::State(p, r), back));
                from.push((h, 0));
                let mut m = self.forward(self.l.parts[p].rounds[r].0, &self.nodes[h].value);
                relu(&mut m);
                (Vec::new(), m)
            }
            What::Corrections => {
                let (a, b) = self.l.global.expect("there is a global model");
                let mut taken = vec![0.0; n * d * s.parts()];
                for p in 0..s.parts() {
                    let Some(age) = self.age(0, p, self.places.part[p], self.places.global, back) else {
                        there.fill(0.0);
                        continue;
                    };
                    let node = self.node((What::Summary(p), back + age));
                    from.push((node, p * d));
                    self.put(&mut taken, d * s.parts(), p * d, node);
                    // (it answers once it has a summary of every part)
                    there.iter_mut().zip(&self.nodes[node].there).for_each(|(a, b)| *a *= b);
                }
                let mut g = self.forward(a, &taken);
                relu(&mut g);
                let out = self.forward(b, &g);
                between = g;
                (taken, out)
            }
        };
        self.nodes.push(Node { key, value, taken, between, there, from });
        self.at.insert(key, self.nodes.len() - 1);
        self.nodes.len() - 1
    }

    /// The sum of squared differences in units of the outputs' deviations, with its gradient added to `grad`.
    fn loss(&mut self, grad: &mut [f32]) -> f64 {
        let net = self.net;
        let s = &net.shape;
        let (n, w, d) = (self.count(), s.width, s.summary);
        let ny: usize = s.outputs.iter().sum();
        let last: Vec<usize> = (0..s.parts()).map(|p| self.node((What::State(p, s.rounds), 0))).collect();
        let mut asked: Vec<Vec<f32>> = self.nodes.iter().map(|_| Vec::new()).collect();
        let mut loss = 0.0f64;
        for p in 0..s.parts() {
            let o = self.l.parts[p].output;
            let range = Net::offsets(&s.outputs, p);
            let mut y = self.forward(o, &self.nodes[last[p]].value);
            for (y, &t) in y.chunks_exact_mut(o.n_out.max(1)).zip(self.samples) {
                for ((y, want), (mean, deviation)) in y.iter_mut().zip(&self.rows.y[t * ny..(t + 1) * ny][range.clone()]).zip(&net.output[range.clone()]) {
                    *y -= (want - mean) / deviation;
                    loss += f64::from(*y) * f64::from(*y);
                    *y *= 2.0;
                }
            }
            asked[last[p]] = self.backward(grad, o, &self.nodes[last[p]].value, &y, true);
        }
        // a node was made after those it is computed from
        for i in (0..self.nodes.len()).rev() {
            let mut dy = std::mem::take(&mut asked[i]);
            if dy.is_empty() {
                continue;
            }
            let node = &self.nodes[i];
            let mut ask = |to: usize, of: &[f32], width: usize, at: usize, part: Option<usize>| {
                let to_node = &self.nodes[to];
                let len = to_node.value.len() / n;
                let list = &mut asked[to];
                if list.is_empty() {
                    *list = vec![0.0; n * len];
                }
                let (begin, many) = part.map_or((0, len), |p| (p * d, d));
                for ((to, v), there) in list.chunks_exact_mut(len).zip(of.chunks_exact(width)).zip(&to_node.there) {
                    if *there > 0.0 {
                        add(&mut to[begin..begin + many], &v[at..at + many]);
                    }
                }
            };
            match node.key.0 {
                What::State(p, 0) => {
                    through(&mut dy, &node.value);
                    self.backward(grad, self.l.parts[p].encoder, &node.taken, &dy, false);
                }
                What::State(p, r) => {
                    ask(node.from[0].0, &dy, w, 0, None);
                    through(&mut dy, &node.between);
                    let l = self.l.parts[p].rounds[r - 1].1;
                    let dz = self.backward(grad, l, &node.taken, &dy, true);
                    for &(to, at) in &node.from {
                        ask(to, &dz, l.n_in, at, (self.nodes[to].key.0 == What::Corrections).then_some(p));
                    }
                }
                What::Summary(p) => {
                    let h = node.from[0].0;
                    let dh = self.backward(grad, self.l.parts[p].summary, &self.nodes[h].value, &dy, true);
                    ask(h, &dh, w, 0, None);
                }
                What::Message(p, r) => {
                    through(&mut dy, &node.value);
                    let h = node.from[0].0;
                    let dh = self.backward(grad, self.l.parts[p].rounds[r].0, &self.nodes[h].value, &dy, true);
                    ask(h, &dh, w, 0, None);
                }
                What::Corrections => {
                    let (a, b) = self.l.global.expect("there is a global model");
                    let mut dg = self.backward(grad, b, &node.between, &dy, true);
                    through(&mut dg, &node.between);
                    let ds = self.backward(grad, a, &node.taken, &dg, true);
                    for &(to, at) in &node.from {
                        ask(to, &ds, a.n_in, at, None);
                    }
                }
            }
        }
        loss
    }
}

/// All weights with the two sides of every layer exchanged, at the same places.
fn turned(net: &Net, l: &Layers) -> Vec<f32> {
    let mut out = vec![0.0; net.v.len()];
    let mut one = |l: Layer| {
        let range = l.at..l.at + l.n_in * l.n_out;
        turn(&net.v[range.clone()], l.n_in, l.n_out, &mut out[range]);
    };
    for p in &l.parts {
        one(p.summary);
        one(p.output);
        p.rounds.iter().for_each(|(a, b)| {
            one(*a);
            one(*b);
        });
    }
    if let Some((a, b)) = l.global {
        one(a);
        one(b);
    }
    out
}

/// The loss and the gradient of one piece of the samples of a step.
#[allow(clippy::too_many_arguments)]
fn piece(net: &Net, l: &Layers, turned: &[f32], rows: &Rows<'_>, places: &Places, late: &Late, samples: &[usize], seed: u64) -> (f64, Vec<f32>) {
    let mut rng = Rng(seed);
    let mut one_of = |n: usize| ((rng.unit() * n as f64) as usize).min(n - 1);
    let (delay, drop) = (late.steps[one_of(late.steps.len())], late.drops[one_of(late.drops.len())]);
    let mut p = Piece { net, l, turned, rows, places, samples, delay, drop, seed: rng.next_u64(), nodes: Vec::new(), at: BTreeMap::new() };
    let mut grad = vec![0.0; l.len];
    let loss = p.loss(&mut grad);
    (loss, grad)
}

/// Trains `net` as [`limb_net::fit`] does, on messages that come as `late` says.
pub fn fit(net: &mut Net, progress: &mut Progress, rows: &Rows<'_>, places: &Places, late: &Late, how: &Training) -> f64 {
    let ny: usize = net.shape.outputs.iter().sum();
    limb_net::steps(net, progress, how, |net, layers, step, threads| {
        let samples: Vec<usize> = limb_net::drawn(how.seed, step, how.batch, rows.targets.len()).map(|k| rows.targets[k]).collect();
        let turned = turned(net, layers);
        let pieces: Vec<&[usize]> = samples.chunks(PIECE).collect();
        // (a stream of its own, apart from the one that draws the samples)
        let seed = |k: usize| Rng(Rng(how.seed ^ 0x6C61_7465).next_u64() ^ (step << 16 | k as u64)).next_u64();
        let out = limb_net::side_by_side(pieces.len(), threads, |k| piece(net, layers, &turned, rows, places, late, pieces[k], seed(k)));
        (out, 1.0 / (how.batch * ny).max(1) as f64)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sn::limb_net::Shape;

    const NX: usize = 9;
    const NY: usize = 4;

    fn small(seed: u64) -> Net {
        let shape = Shape { inputs: vec![3, 2, 4], outputs: vec![1, 2, 1], joined: vec![vec![1], vec![0, 2], vec![1]], width: 5, summary: 2, message: 3, rounds: 2, has_global: true };
        let mut rng = Rng(seed);
        let mut scale = |n: usize| (0..n).map(|_| (rng.symmetric() as f32 * 0.3, 1.0 + rng.symmetric() as f32 * 0.4)).collect::<Vec<_>>();
        let (input, output) = (scale(NX), scale(NY));
        let mut net = Net { v: shape.initial(seed), shape, input, output };
        // (away from the corners of `relu`, which a difference would step over)
        net.v.iter_mut().for_each(|v| *v = *v * 0.7 + 0.11);
        net
    }

    fn draw(seed: u64, n: usize) -> Vec<f32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| rng.symmetric() as f32).collect()
    }

    /// The model written down as its definition reads, one value of one step after the other, every message `late` steps old except those on one device.
    struct Plain<'a> {
        net: &'a Net,
        x: &'a [f32],
        places: &'a Places,
        late: usize,
    }

    impl Plain<'_> {
        fn sent(&self, t: i64, from: usize, to: usize) -> i64 {
            t - if from == to { 0 } else { self.late as i64 }
        }
        fn state(&self, p: usize, r: usize, t: i64) -> Vec<f32> {
            let s = &self.net.shape;
            if r == 0 {
                return self.net.encode(p, &self.x[t as usize * NX..][Net::offsets(&s.inputs, p)]);
            }
            let mut h = self.state(p, r - 1, t);
            let mut sum = vec![0.0; s.message];
            for &q in &s.joined[p] {
                let at = self.sent(t, self.places.part[q], self.places.part[p]);
                if at >= 0 {
                    add(&mut sum, &self.net.message(q, r - 1, &self.state(q, r - 1, at)));
                }
            }
            let g = self.corrections(self.sent(t, self.places.global, self.places.part[p])).map_or(vec![0.0; s.summary], |g| g[p * s.summary..(p + 1) * s.summary].to_vec());
            self.net.update(p, r - 1, &mut h, &sum, &g);
            h
        }
        fn corrections(&self, t: i64) -> Option<Vec<f32>> {
            let at: Vec<i64> = self.places.part.iter().map(|&d| self.sent(t, d, self.places.global)).collect();
            (t >= 0 && at.iter().all(|&a| a >= 0)).then(|| self.net.corrections(&at.iter().enumerate().flat_map(|(p, &a)| self.net.summary(p, &self.state(p, 0, a))).collect::<Vec<_>>()))
        }
        fn loss(&self, y: &[f32], t: usize) -> f64 {
            let out: Vec<f32> = (0..self.net.shape.parts()).flat_map(|p| self.net.output(p, &self.state(p, self.net.shape.rounds, t as i64))).collect();
            out.iter().zip(&y[t * NY..]).zip(&self.net.output).map(|((a, b), (_, d))| f64::from((a - b) / d).powi(2)).sum()
        }
    }

    fn of(net: &Net, rows: &Rows<'_>, places: &Places, late: &Late, samples: &[usize], seed: u64) -> (f64, Vec<f32>) {
        let layers = net.shape.layers();
        piece(net, &layers, &turned(net, &layers), rows, places, late, samples, seed)
    }

    #[test]
    fn late_values_are_those_of_the_definition() {
        let net = small(3);
        let (x, y) = (draw(5, NX * 12), draw(6, NY * 12));
        // two recorded runs of 12 rows would share nothing: the second is the first with other rows before it
        let (two, both) = ([draw(8, NX * 7), x.clone()].concat(), [draw(9, NY * 7), y.clone()].concat());
        let start: Vec<usize> = (0..19).map(|k| if k < 7 { 0 } else { 7 }).collect();
        for places in [Places { part: vec![0, 1, 2], global: 1 }, Places { part: vec![0, 0, 1], global: 5 }] {
            for late in 0..4 {
                let plain = Plain { net: &net, x: &x, places: &places, late };
                let rows = Rows { x: &two, y: &both, start: &start, targets: &[] };
                for t in 0..12 {
                    let want = plain.loss(&y, t);
                    let got = of(&net, &rows, &places, &Late { steps: vec![late], drops: vec![0.0] }, &[t + 7], 1).0;
                    assert!((got - want).abs() < 1e-5 * (1.0 + want), "{late} steps late, step {t}: {got} against {want}");
                }
            }
        }
    }

    #[test]
    fn the_gradient_agrees_with_differences() {
        let mut net = small(4);
        let (x, y) = (draw(5, NX * 20), draw(6, NY * 20));
        let (start, places) = ([0; 20], Places { part: vec![0, 1, 2], global: 0 });
        let samples = [1, 4, 9, 19, 15];
        for (late, drop) in [(0, 0.0), (1, 0.0), (2, 0.3), (0, 0.5)] {
            let rows = Rows { x: &x, y: &y, start: &start, targets: &[] };
            let how = Late { steps: vec![late], drops: vec![drop] };
            let grad = of(&net, &rows, &places, &how, &samples, 7).1;
            for k in 0..net.v.len() {
                let (old, eps) = (net.v[k], 2e-3f32);
                net.v[k] = old + eps;
                let up = of(&net, &rows, &places, &how, &samples, 7).0;
                net.v[k] = old - eps;
                let down = of(&net, &rows, &places, &how, &samples, 7).0;
                net.v[k] = old;
                let numeric = (up - down) / (2.0 * f64::from(eps));
                assert!((numeric - f64::from(grad[k])).abs() < 0.02 * (1.0 + numeric.abs()), "{late} late, {drop} lost, number {k}: {numeric} against {}", grad[k]);
            }
        }
    }

    #[test]
    fn a_share_of_the_messages_is_lost_and_an_older_one_used() {
        let net = small(4);
        let layers = net.shape.layers();
        let rows = Rows { x: &[], y: &[], start: &[], targets: &[] };
        let places = Places { part: vec![0, 1, 2], global: 0 };
        let ages: Vec<Option<usize>> = (0..20_000)
            .map(|seed| {
                let p = Piece { net: &net, l: &layers, turned: &[], rows: &rows, places: &places, samples: &[], delay: 2, drop: 0.25, seed, nodes: Vec::new(), at: BTreeMap::new() };
                assert_eq!(p.age(0, 1, 3, 3, 5), Some(0));
                // the same message is there or not, whatever step asks for it
                let (now, next) = (p.age(0, 1, 1, 2, 5), p.age(0, 1, 1, 2, 4));
                assert!(next == Some(2) || next == now.map(|a| a + 1) || next.is_none() || now.is_none(), "{now:?} {next:?}");
                now
            })
            .collect();
        let share = |a: usize| ages.iter().filter(|&&b| b == Some(a)).count() as f64 / ages.len() as f64;
        assert!((share(2) - 0.75).abs() < 0.015 && (share(3) - 0.1875).abs() < 0.015, "{} {}", share(2), share(3));
    }

    #[test]
    fn with_every_message_lost_each_part_goes_by_its_own_inputs() {
        let net = small(3);
        let (x, y) = (draw(5, NX * 12), draw(6, NY * 12));
        let rows = Rows { x: &x, y: &y, start: &[0; 12], targets: &[] };
        let places = Places { part: vec![0, 1, 2], global: 0 };
        let got = of(&net, &rows, &places, &Late { steps: vec![0], drops: vec![1.0] }, &[11], 1).0;
        let want: f64 = net.run(&x[11 * NX..], true).iter().zip(&y[11 * NY..]).zip(&net.output).map(|((a, b), (_, d))| f64::from((a - b) / d).powi(2)).sum();
        assert!((got - want).abs() < 1e-5 * (1.0 + want), "{got} against {want}");
    }

    #[test]
    fn a_training_goes_on_where_it_stopped_and_learns_with_late_messages() {
        let teacher = small(9);
        let x = draw(10, NX * 400);
        let y: Vec<f32> = x.chunks(NX).flat_map(|x| teacher.run(x, false)).collect();
        let start: Vec<usize> = (0..400).map(|k| k / 100 * 100).collect();
        let targets: Vec<usize> = (0..400).collect();
        let (rows, places) = (Rows { x: &x, y: &y, start: &start, targets: &targets }, Places { part: vec![0, 1, 2], global: 0 });
        let late = Late { steps: vec![0, 1], drops: vec![0.0, 0.1] };
        let fresh = || (Net { v: teacher.shape.initial(1), ..teacher.clone() }, Progress { steps: 0, cpu_seconds: 0.0, first: vec![0.0; teacher.v.len()], second: vec![0.0; teacher.v.len()] });
        let how = |steps| Training { steps, batch: 80, rate: 0.01, seed: 2, cpu_seconds: None };
        let (mut a, mut pa) = fresh();
        let early = fit(&mut a, &mut pa, &rows, &places, &late, &how(10));
        let later = fit(&mut a, &mut pa, &rows, &places, &late, &how(190));
        assert!(later < 0.5 * early, "{early} {later}");
        let (mut b, mut pb) = fresh();
        fit(&mut b, &mut pb, &rows, &places, &late, &how(200));
        assert_eq!((&a.v, pa.steps, &pa.first), (&b.v, pb.steps, &pb.first));
    }
}
