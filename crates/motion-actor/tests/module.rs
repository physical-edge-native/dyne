//! The built module on `wasmi`: the bits of the native code, its memory, and its instructions against the limit.
//! Needs `cargo build --release --target wasm32-unknown-unknown` first; without the module it is skipped.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
use dyne_wire::abi::{field2d, motion::*, split};
use motion_actor::{solver::Solver, *};
use wasmi::{Config, Engine, Linker, Memory, Module, Store, Val};

const MODULE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/motion_actor.wasm");

/// The calls of the interface, to the module or to the native code.
trait Calls {
    fn cfg(&mut self, key: u32, value: u32);
    fn face(&mut self, face: usize, link: u32);
    fn init(&mut self) -> i32;
    fn input(&mut self, cells: &[u8]);
    fn outbox(&mut self) -> Vec<u8>;
    fn inbox(&mut self, m: &[u8]) -> i32;
    fn step(&mut self) -> i32;
    fn values(&mut self) -> Vec<f64>;
}

impl Calls for Box<Solver> {
    fn cfg(&mut self, key: u32, value: u32) {
        Solver::cfg(self, key, value.into())
    }
    fn face(&mut self, face: usize, link: u32) {
        Solver::face(self, face, field2d::BC_INTERFACE, link.into())
    }
    fn init(&mut self) -> i32 {
        Solver::init(self)
    }
    fn input(&mut self, cells: &[u8]) {
        assert_eq!(self.input_len(), cells.len());
        cells.iter().enumerate().for_each(|(k, &c)| assert_eq!(self.take_input(k, c.into()), 0));
        assert_eq!(self.take_input(cells.len(), 0.0), 1, "no more");
    }
    fn outbox(&mut self) -> Vec<u8> {
        let n = Solver::outbox(self, usize::MAX);
        self.scratch[..n].to_vec()
    }
    fn inbox(&mut self, m: &[u8]) -> i32 {
        self.scratch[..m.len()].copy_from_slice(m);
        Solver::inbox(self, m.len())
    }
    fn step(&mut self) -> i32 {
        Solver::step(self)
    }
    fn values(&mut self) -> Vec<f64> {
        (0..self.len()).map(|k| self.get(k)).collect()
    }
}

struct Built {
    store: Store<()>,
    memory: Memory,
    instance: wasmi::Instance,
    buffer: usize,
    /// Instructions of each function since this was emptied.
    used: std::collections::BTreeMap<String, u64>,
}

impl Built {
    fn new(bytes: &[u8]) -> Built {
        let mut config = Config::default();
        config.consume_fuel(true);
        let engine = Engine::new(&config);
        let mut store = Store::new(&engine, ());
        store.set_fuel(u64::MAX / 2).unwrap();
        let module = Module::new(&engine, bytes).unwrap();
        let instance = Linker::new(&engine).instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
        let memory = instance.get_memory(&store, "memory").unwrap();
        let mut b = Built { store, memory, instance, buffer: 0, used: Default::default() };
        b.buffer = b.number("dyne_msg_buf", &[]) as usize;
        b
    }

    fn call(&mut self, name: &str, a: &[Val]) -> Option<Val> {
        let before = self.store.get_fuel().unwrap();
        let f = self.instance.get_func(&self.store, name).unwrap();
        let mut out = vec![Val::I32(0); f.ty(&self.store).results().len()];
        f.call(&mut self.store, a, &mut out).unwrap();
        *self.used.entry(name.into()).or_default() += before - self.store.get_fuel().unwrap();
        out.into_iter().next()
    }

    fn number(&mut self, name: &str, a: &[Val]) -> i32 {
        self.call(name, a).and_then(|v| v.i32()).unwrap()
    }
}

impl Calls for Built {
    fn cfg(&mut self, key: u32, value: u32) {
        self.call("dyne_cfg", &[Val::I32(key as i32), Val::F64(f64::from(value).into())]);
    }
    fn face(&mut self, face: usize, link: u32) {
        self.call("dyne_set_face", &[Val::I32(face as i32), Val::I32(field2d::BC_INTERFACE as i32), Val::I64(link.into())]);
    }
    fn init(&mut self) -> i32 {
        let x = || Val::F64(1.0.into());
        self.number("dyne_init2d", &[Val::I32(1), Val::I32(1), Val::I32(0), Val::I32(0), x(), x(), x()])
    }
    fn input(&mut self, cells: &[u8]) {
        assert_eq!(self.number("dyne_input_len", &[]) as usize, cells.len());
        for (k, &c) in cells.iter().enumerate() {
            assert_eq!(self.number("dyne_input", &[Val::I32(k as i32), Val::F64(f64::from(c).into())]), 0);
        }
    }
    fn outbox(&mut self) -> Vec<u8> {
        let n = self.number("dyne_outbox_read", &[Val::I32(self.buffer as i32), Val::I32(4096)]) as usize;
        self.memory.data(&self.store)[self.buffer..self.buffer + n].to_vec()
    }
    fn inbox(&mut self, m: &[u8]) -> i32 {
        self.memory.write(&mut self.store, self.buffer, m).unwrap();
        self.number("dyne_inbox_write", &[Val::I32(self.buffer as i32), Val::I32(m.len() as i32)])
    }
    fn step(&mut self) -> i32 {
        self.number("dyne_step", &[])
    }
    fn values(&mut self) -> Vec<f64> {
        let n = self.number("dyne_len", &[]);
        (0..n).map(|k| self.call("dyne_get", &[Val::I32(k)]).unwrap().f64().unwrap().into()).collect()
    }
}

/// The room of the demonstration: 14 by 9 patches, six areas, and who is beside whom.
const AREAS: [[u32; 4]; 6] = [[0, 0, 5, 5], [5, 0, 4, 5], [9, 0, 5, 5], [0, 5, 5, 4], [5, 5, 4, 4], [9, 5, 5, 4]];

fn beside(i: usize) -> Vec<usize> {
    let column = |k: usize| k % 3;
    (0..6).filter(|&j| j != i && column(i).abs_diff(column(j)) <= 1).collect()
}

/// A link's number is the same at both ends.
fn link(i: usize, j: usize) -> u32 {
    (i.min(j) * 10 + i.max(j)) as u32
}

fn start(s: &mut impl Calls, i: usize, picture: u32, limit: u32, full: bool) {
    s.cfg(split::CFG_CLEAR, 0);
    for (key, value) in [(CFG_ROOM_W, 14), (CFG_ROOM_H, 9), (CFG_BACK, 5), (CFG_STEP_MS, 100), (CFG_OLDEST, 10), (CFG_OLDEST_SHIFT, 3), (CFG_LIMIT, limit), (CFG_FULL, full.into()), (CFG_TEST_PICTURE, picture)] {
        s.cfg(key, value);
    }
    for a in std::iter::once(i).chain(beside(i)) {
        AREAS[a].iter().for_each(|&n| s.cfg(CFG_AREA, n));
    }
    beside(i).iter().enumerate().for_each(|(f, &j)| s.face(f, link(i, j)));
    assert_eq!(s.init(), 0);
}

/// One call of all boards: every message to its receiver. The boards' numbers are their places in the list.
fn exchange(boards: &mut [Box<Solver>]) -> Vec<Vec<u8>> {
    let mut to: Vec<Vec<u8>> = vec![Vec::new(); boards.len()];
    for i in 0..boards.len() {
        let all = boards[i].outbox();
        let mut at = 0;
        for j in beside(i) {
            let n = 4 + u32::from_le_bytes(all[at..at + 4].try_into().unwrap()) as usize;
            to[j].extend_from_slice(&all[at..at + n]);
            at += n;
        }
        assert_eq!(at, all.len());
    }
    to.iter_mut().for_each(|m| m.extend([0; 4]));
    to
}

#[test]
fn six_solvers_give_the_bits_of_one_board_with_the_whole_room() {
    let whole = Area { x: 0, y: 0, w: 14, h: 9 };
    let mut one = Box::new(Board::EMPTY);
    assert!(one.start(Setting { room: (14, 9), back: 5, step_ms: 100, oldest: 10, oldest_shift: 3 }, whole, &[], 0));
    let mut six: Vec<Box<Solver>> = (0..6).map(|_| Box::new(Solver::NEW)).collect();
    six.iter_mut().enumerate().for_each(|(i, s)| start(s, i, 0, 0, false));
    for step in 0..12 {
        let cells = |a: Area| { let mut c = vec![0; a.w * a.h * 9]; test_picture(3, step, a, &mut c); c };
        assert!(one.begin(step, &cells(whole)));
        one.search(u32::MAX);
        for (s, a) in six.iter_mut().zip(AREAS) {
            // patch after patch
            let (w, c) = (a[2] as usize * 3, cells(Area { x: a[0] as usize, y: a[1] as usize, w: a[2] as usize, h: a[3] as usize }));
            s.input(&(0..c.len()).map(|k| c[(k / 9 / (w / 3) * 3 + k % 9 / 3) * w + k / 9 % (w / 3) * 3 + k % 3]).collect::<Vec<_>>());
        }
        {
            let messages = exchange(&mut six);
            for (s, m) in six.iter_mut().zip(&messages) {
                assert_eq!(Calls::step(s), field2d::STEP_MISSING_GHOST, "before the messages");
                assert_eq!(Calls::inbox(s, m), field2d::INBOX_OK);
                assert_eq!(Calls::inbox(s, m), field2d::INBOX_OK, "the same again changes nothing");
                assert_eq!(Calls::step(s), field2d::STEP_OK);
            }
        }
        // the numbers the interface gives, put into one picture
        for (k, &ahead) in AHEAD_MS.iter().enumerate() {
            let (mut want, mut got) = (vec![0; 14 * 9 * 9], vec![0; 14 * 9 * 9]);
            one.predict(ahead, &mut want);
            for (s, [x, y, w, _]) in six.iter_mut().zip(AREAS) {
                for (q, v) in s.values().chunks(PER_PATCH).enumerate() {
                    let (x, y) = ((x as usize + q % w as usize) * 3, (y as usize + q / w as usize) * 3);
                    for c in 0..9 {
                        let (cx, cy) = ((x + c % 3) as f64 + v[9 + 2 * k], (y + c / 3) as f64 + v[10 + 2 * k]);
                        if (0.0..42.0).contains(&cx) && (0.0..27.0).contains(&cy) {
                            let to: &mut u8 = &mut got[cy as usize * 42 + cx as usize];
                            *to = (*to).max(v[c] as u8);
                        }
                    }
                }
            }
            assert!(got == want, "step {step}, {ahead} ms");
        }
    }
}

#[test]
fn by_the_clock_a_step_takes_what_there_is() {
    // two boards side by side: one gives its first messages, then is silent
    let both = || {
        let mut s: Vec<Box<Solver>> = (0..2).map(|_| Box::new(Solver::NEW)).collect();
        for (i, s) in s.iter_mut().enumerate() {
            for (key, value) in [(CFG_ROOM_W, 10), (CFG_ROOM_H, 5), (CFG_BACK, 5), (CFG_STEP_MS, 100), (CFG_OLDEST, 10), (CFG_OLDEST_SHIFT, 3), (CFG_TEST_PICTURE, 1)] {
                Calls::cfg(s, key, value);
            }
            for a in [i, 1 - i] {
                [5 * a as u32, 0, 5, 5].iter().for_each(|&n| Calls::cfg(s, CFG_AREA, n));
            }
            Calls::face(s, 0, 7);
            assert_eq!(Calls::init(s), 0);
            assert!(s.by_clock());
        }
        s
    };
    // (the picture moves to the right: the left one's values matter to the right one)
    let (mut s, mut alone) = (both(), both());
    let mut differs = 0;
    for step in [0u64, 1, 2, 5, 6, 16, 17] {
        assert_eq!((s[1].set_step(step), alone[1].set_step(step)), (0, 0));
        {
            let _ = (Calls::outbox(&mut s[1]), Calls::outbox(&mut alone[1]));
            if step < 3 {
                assert_eq!(s[0].set_step(step), 0);
                let m = Calls::outbox(&mut s[0]);
                assert_eq!(Calls::step(&mut s[0]), 0);
                assert_eq!((Calls::inbox(&mut s[1], &m), Calls::inbox(&mut s[1], &m)), (0, 0), "a second copy is no fault");
            }
            assert_eq!((Calls::step(&mut s[1]), Calls::step(&mut alone[1])), (0, 0));
        }
        let (with, without) = (Calls::values(&mut s[1]), Calls::values(&mut alone[1]));
        if step == 17 {
            // the neighbour's last values are 15 steps old and nothing comes from them
            assert_eq!(s[1].age(0), None);
        } else {
            differs += u32::from(with != without);
        }
    }
    // (only patches near the border are compared with its cells)
    assert!(differs >= 1, "the neighbour's values change the prediction: {differs}");
    assert_eq!(s[1].set_step(10), -1, "not back");
    assert_eq!(s[1].rejected, 0);
}

#[test]
fn the_module_has_the_bits_of_the_native_code() {
    let Ok(bytes) = std::fs::read(MODULE) else {
        println!("skipped: {MODULE} is not built");
        return;
    };
    let mut ends = Vec::new();
    for (name, limit, full, steps) in [("limit 700", 700, false, 30), ("limit 300", 300, false, 30), ("no limit", 0, false, 8), ("in full", 0, true, 8)] {
        let mut native: Vec<Box<Solver>> = (0..6).map(|_| Box::new(Solver::NEW)).collect();
        native.iter_mut().enumerate().for_each(|(i, s)| start(s, i, 1, limit, full));
        // the busiest area: five neighbours
        let mut built = Built::new(&bytes);
        start(&mut built, 1, 1, limit, full);
        let (mut most, mut each) = (0, String::new());
        for step in 0..steps {
            built.used.clear();
            {
                let messages = exchange(&mut native);
                assert!(Calls::outbox(&mut built) == Calls::outbox(&mut native[1]), "{name}, step {step}: the messages");
                assert_eq!(built.inbox(&messages[1]), field2d::INBOX_OK);
                assert_eq!(built.step(), field2d::STEP_OK);
                for (s, m) in native.iter_mut().zip(&messages) {
                    assert_eq!((Calls::inbox(s, m), Calls::step(s)), (field2d::INBOX_OK, field2d::STEP_OK));
                }
            }
            let used = built.used.values().sum();
            if used > most {
                (most, each) = (used, format!("{:?}", built.used));
            }
            assert!(built.values() == native[1].values(), "{name}, step {step}");
        }
        println!("{name}: at most {most} instructions a step; {each}");
        assert!(limit != 700 || most < 150_000, "{most}");
        ends.push(native[1].values());
    }
    assert!(ends[2] == ends[3], "the short search finds the shifts of the full one");
    let size = Built::new(&bytes);
    println!("module: {} bytes, memory {} bytes", bytes.len(), size.memory.data_size(&size.store));
    assert_eq!(size.memory.data_size(&size.store), 65_536);
}
