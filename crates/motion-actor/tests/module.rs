//! The built module on `wasmi`: the bits of the native code, its memory, and its instructions against the limit.
//! Needs `cargo build --release --target wasm32-unknown-unknown` first; without the module it is skipped.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.
use motion_actor::*;
use wasmi::{Config, Engine, Linker, Memory, Module, Store};

const MODULE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/motion_actor.wasm");

struct Run {
    store: Store<()>,
    memory: Memory,
    instance: wasmi::Instance,
    buffer: usize,
    used: u64,
    /// Instructions of each function in this step.
    each: std::collections::BTreeMap<String, u64>,
}

impl Run {
    fn new(bytes: &[u8]) -> Run {
        let mut config = Config::default();
        config.consume_fuel(true);
        let engine = Engine::new(&config);
        let mut store = Store::new(&engine, ());
        store.set_fuel(u64::MAX / 2).unwrap();
        let module = Module::new(&engine, bytes).unwrap();
        let instance = Linker::new(&engine).instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
        let memory = instance.get_memory(&store, "memory").unwrap();
        let mut r = Run { store, memory, instance, buffer: 0, used: 0, each: Default::default() };
        r.buffer = r.call("buffer", &[]) as usize;
        r
    }

    fn call(&mut self, name: &str, a: &[i32]) -> i32 {
        let before = self.store.get_fuel().unwrap();
        let f = self.instance.get_func(&self.store, name).unwrap();
        let mut out = vec![wasmi::Val::I32(0); f.ty(&self.store).results().len()];
        f.call(&mut self.store, &a.iter().map(|&x| wasmi::Val::I32(x)).collect::<Vec<_>>(), &mut out).unwrap();
        let used = before - self.store.get_fuel().unwrap();
        self.used += used;
        *self.each.entry(name.into()).or_default() += used;
        out.first().and_then(|v| v.i32()).unwrap_or(0)
    }

    fn put(&mut self, bytes: &[u8]) {
        self.memory.write(&mut self.store, self.buffer, bytes).unwrap();
    }

    fn get(&self, n: usize) -> Vec<u8> {
        self.memory.data(&self.store)[self.buffer..self.buffer + n].to_vec()
    }
}

#[test]
fn the_module_has_the_bits_of_the_native_code() {
    let Ok(bytes) = std::fs::read(MODULE) else {
        println!("skipped: {MODULE} is not built");
        return;
    };
    let set = Setting { room: (14, 9), back: 5, step_ms: 100, oldest: 10, oldest_shift: 3 };
    // the middle area of the upper row, with its five neighbours
    let areas: Vec<Area> = [(5, 0, 4, 5), (0, 0, 5, 5), (9, 0, 5, 5), (0, 5, 5, 4), (5, 5, 4, 4), (9, 5, 5, 4)]
        .map(|(x, y, w, h)| Area { x, y, w, h })
        .to_vec();
    for limit in [300, i32::MAX as u32] {
        let (mut m, mut b) = (Run::new(&bytes), Box::new(Board::EMPTY));
        m.put(&areas.iter().flat_map(|a| [a.x as u8, a.y as u8, a.w as u8, a.h as u8]).collect::<Vec<_>>());
        assert_eq!(m.call("start", &[14, 9, 5, 100, 10, 3, 6]), 1);
        assert!(b.start(set, areas[0], &areas[1..], 0));
        let (mut most, mut per_row, mut each) = (0, 0, String::new());
        for step in 0..60u32 {
            // a disc that crosses the area, and a pattern
            let cell = |x: usize, y: usize| {
                let d = (x as i32 - 2 - step as i32 * 3 / 5).pow(2) + (y as i32 - 7).pow(2);
                if d < 9 { 250 } else { ((x * 7 + y * 5 + step as usize) % 11) as u8 }
            };
            let cut = |a: Area| -> Vec<u8> { (a.y * 3..(a.y + a.h) * 3).flat_map(|y| (a.x * 3..(a.x + a.w) * 3).map(move |x| cell(x, y))).collect() };
            (m.used, m.each) = (0, Default::default());
            m.put(&cut(areas[0]));
            assert_eq!(m.call("begin", &[step as i32]), 1);
            assert!(b.begin(step, &cut(areas[0])));
            for l in 0..5 {
                let (mut a, mut out) = (Box::new(Board::EMPTY), [0u8; MAX_CELLS]);
                assert!(a.start(set, areas[l + 1], &[areas[0]], step) && a.begin(step, &cut(areas[l + 1])));
                let n = a.cells_for(0, &mut out);
                if (step as usize + l).is_multiple_of(7) {
                    continue; // lost
                }
                m.put(&out[..n]);
                assert_eq!(m.call("take_cells", &[l as i32, step as i32, n as i32]), 1);
                assert!(b.take_cells(l, step, &out[..n]));
                let n = a.shifts_for(0, &mut out);
                m.put(&out[..n]);
                assert_eq!(m.call("take_shifts", &[l as i32, step as i32, n as i32]), 1);
                assert!(b.take_shifts(l, step, &out[..n]));
            }
            let before = m.used;
            let rows = m.call("search", &[limit as i32]) as u32;
            per_row = per_row.max((m.used - before) / u64::from(rows.max(100)));
            assert_eq!(rows, b.search(limit).0);
            for l in 0..5 {
                let mut out = [0u8; MAX_CELLS];
                let n = b.cells_for(l, &mut out);
                assert_eq!((m.call("cells_for", &[l as i32]) as usize, m.get(n)), (n, out[..n].to_vec()));
                let n = b.shifts_for(l, &mut out);
                assert_eq!((m.call("shifts_for", &[l as i32]) as usize, m.get(n)), (n, out[..n].to_vec()));
            }
            for ahead in [500, 1000, 1500, 2000] {
                let mut want = vec![0u8; b.own_cells()];
                b.predict(ahead, &mut want);
                m.call("predict", &[ahead]);
                assert!(m.get(want.len()) == want, "step {step}, {ahead} ms");
            }
            if m.used > most {
                most = m.used;
                each = format!("{:?}", m.each);
            }
        }
        println!("limit {limit} rows: at most {most} instructions a step, {per_row} per row compared; {each}");
        assert!(limit != 300 || most < 190_000, "{most}");
    }
    let pages = { let m = Run::new(&bytes); m.memory.data_size(&m.store) };
    println!("module: {} bytes, memory {pages} bytes", bytes.len());
    assert_eq!(pages, 65_536);
}
