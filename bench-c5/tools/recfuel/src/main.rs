//! recfuel: bench-c5 の記録 (.rec) を wasmi で再生し、実行した命令の数 (wasmi の燃料) を数える。
//! (2026-11-11、docs/2026-11-11-shape-speedup.md)
//!
//! 使い方: recfuel [--mix] <actor.wasm> <record.rec> [<record.rec> ...]
//!         recfuel [--mix] --mlp <mlp_actor.wasm> <model.dynm> <rows>
//!
//! --mlp (issue #295): loads a .dynm model into mlp-actor, evaluates `rows` inputs in one batch with the same inputs
//! as bench-c5 (bench_ref.py bench_input), and prints the fuel, the output CRC (compare with bench-c5/expected.txt)
//! and, with --mix, the shares of the evaluation alone.
//!
//! --mix (issue #295): the solver is rewritten (walrus) so that every executed WebAssembly instruction is counted
//! by kind, and the shares are printed after each record (`recmix` line). The counting does not change what the
//! solver computes: the CRCs must still match the record.
//!
//! 出力 (記録ごとに1行): 1ステップあたりの燃料の平均・最大、内訳 (アクターが dyne_step_part を
//! 持てば 反復 / 取り込み / 減衰と統合)、送信・受信メールボックスの燃料、最後の CRC の一致。
//! 記録の書式は crates/dyne-sim2d/src/main.rs の REC_* と bench-c5/main/bench.c に合わせる。
//!
//! 注意: 燃料は「インタプリタが実行する命令の数」の目安で、ESP32 の時間とは比例しない
//! (f64 の加減乗除・floor・sqrt は ESP32 ではソフトウェアの関数呼び出しで、1命令が重い)。
//! 実機の時間は bench-c5 で測る。

use wasmi::{Config, Engine, Linker, Module, Store, TypedFunc};

fn rd32(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
}
fn rd64(b: &[u8], p: usize) -> u64 {
    u64::from_le_bytes(b[p..p + 8].try_into().unwrap())
}

fn crc32(d: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &x in d {
        c ^= x as u32;
        for _ in 0..8 {
            let m = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0xEDB8_8320 & m);
        }
    }
    !c
}

const FUEL0: u64 = u64::MAX / 2;

struct Acc {
    n: u64,
    sum: u64,
    max: u64,
}
impl Acc {
    fn new() -> Self {
        Acc { n: 0, sum: 0, max: 0 }
    }
    fn add(&mut self, v: u64) {
        self.n += 1;
        self.sum += v;
        self.max = self.max.max(v);
    }
    fn mean(&self) -> f64 {
        if self.n == 0 { 0.0 } else { self.sum as f64 / self.n as f64 }
    }
}

/// Kinds of instruction counted by --mix.
const MIX_NAMES: [&str; 8] = ["f64_arith", "f64_cmp", "f64_bits", "f32", "int", "mem", "local_const", "control"];

fn mix_kind(i: &walrus::ir::Instr) -> usize {
    use walrus::ir::Instr;
    let fp = |name: String| -> Option<usize> {
        if name.contains("F64") {
            if ["Neg", "Abs", "Copysign", "Reinterpret"].iter().any(|k| name.contains(k)) {
                Some(2)
            } else if ["Eq", "Ne", "Lt", "Gt", "Le", "Ge"].iter().any(|k| name.ends_with(k)) {
                Some(1)
            } else {
                Some(0)
            }
        } else if name.contains("F32") {
            Some(3)
        } else {
            None
        }
    };
    match i {
        Instr::Binop(b) => fp(format!("{:?}", b.op)).unwrap_or(4),
        Instr::Unop(u) => fp(format!("{:?}", u.op)).unwrap_or(4),
        Instr::Load(_) | Instr::Store(_) | Instr::MemorySize(_) | Instr::MemoryGrow(_) | Instr::MemoryCopy(_)
        | Instr::MemoryFill(_) => 5,
        Instr::LocalGet(_) | Instr::LocalSet(_) | Instr::LocalTee(_) | Instr::GlobalGet(_) | Instr::GlobalSet(_)
        | Instr::Const(_) => 6,
        _ => 7,
    }
}

/// Adds one exported i64 counter per kind (`mix_<k>`) and an increment before every instruction.
fn instrument(bin: &[u8]) -> Vec<u8> {
    use walrus::ir::{BinaryOp, Instr, InstrSeqId, Value};
    let mut m = walrus::Module::from_buffer(bin).expect("wasm の読み込み (walrus)");
    let gs: Vec<walrus::GlobalId> = (0..MIX_NAMES.len())
        .map(|k| {
            let g = m.globals.add_local(walrus::ValType::I64, true, false, walrus::ConstExpr::Value(Value::I64(0)));
            m.exports.add(&format!("mix_{k}"), g);
            g
        })
        .collect();
    for f in m.funcs.iter_local_mut() {
        let lf = f.1;
        let mut todo: Vec<InstrSeqId> = vec![lf.entry_block()];
        while let Some(id) = todo.pop() {
            let old = std::mem::take(&mut lf.block_mut(id).instrs);
            let mut new = Vec::with_capacity(old.len() * 5);
            for (ins, loc) in old {
                match &ins {
                    Instr::Block(b) => todo.push(b.seq),
                    Instr::Loop(l) => todo.push(l.seq),
                    Instr::IfElse(e) => {
                        todo.push(e.consequent);
                        todo.push(e.alternative);
                    }
                    _ => {}
                }
                let g = gs[mix_kind(&ins)];
                new.push((Instr::GlobalGet(walrus::ir::GlobalGet { global: g }), loc));
                new.push((Instr::Const(walrus::ir::Const { value: Value::I64(1) }), loc));
                new.push((Instr::Binop(walrus::ir::Binop { op: BinaryOp::I64Add }), loc));
                new.push((Instr::GlobalSet(walrus::ir::GlobalSet { global: g }), loc));
                new.push((ins, loc));
            }
            lf.block_mut(id).instrs = new;
        }
    }
    m.emit_wasm()
}

fn print_mix(store: &mut Store<()>, inst: &wasmi::Instance, name: &str) {
    let v: Vec<u64> = (0..MIX_NAMES.len())
        .map(|k| match inst.get_global(&*store, &format!("mix_{k}")).map(|g| g.get(&*store)) {
            Some(wasmi::Val::I64(x)) => x as u64,
            _ => 0,
        })
        .collect();
    let total: u64 = v.iter().sum();
    print!("recmix item={name} total={total}");
    for (k, n) in v.iter().enumerate() {
        print!(" {}={:.1}%", MIX_NAMES[k], 100.0 * *n as f64 / total.max(1) as f64);
    }
    println!();
}

fn mix_counts(store: &Store<()>, inst: &wasmi::Instance) -> Option<Vec<u64>> {
    inst.get_global(store, "mix_0")?;
    Some(
        (0..MIX_NAMES.len())
            .map(|k| match inst.get_global(store, &format!("mix_{k}")).unwrap().get(store) {
                wasmi::Val::I64(x) => x as u64,
                _ => 0,
            })
            .collect(),
    )
}

/// mlp-actor: one batch of `rows` inputs, as bench-c5 runs it.
fn run_mlp(engine: &Engine, module: &Module, dynm: &[u8], rows: u32, name: &str) {
    let mut store = Store::new(engine, ());
    store.set_fuel(FUEL0).unwrap();
    let inst = Linker::<()>::new(engine).instantiate(&mut store, module).unwrap().start(&mut store).unwrap();
    let mem = inst.get_memory(&store, "memory").unwrap();
    let call0 = |store: &mut Store<()>, f: &str| -> u32 {
        inst.get_typed_func::<(), u32>(&*store, f).unwrap().call(store, ()).unwrap()
    };
    let lb = call0(&mut store, "dyne_load_buf");
    mem.write(&mut store, lb as usize, dynm).unwrap();
    let rc = inst.get_typed_func::<u32, i32>(&store, "dyne_model_load").unwrap().call(&mut store, dynm.len() as u32).unwrap();
    assert_eq!(rc, 0, "dyne_model_load");
    let n_in = call0(&mut store, "dyne_model_n_in");
    let n_out = call0(&mut store, "dyne_model_n_out");
    let mut x = Vec::with_capacity((rows * n_in) as usize * 8);
    for r in 0..rows as i64 {
        for i in 0..n_in as i64 {
            x.extend_from_slice(&((((37 * r + 11 * i) % 201) - 100) as f64 / 64.0).to_le_bytes());
        }
    }
    let ib = call0(&mut store, "dyne_in_buf");
    mem.write(&mut store, ib as usize, &x).unwrap();
    let before = mix_counts(&store, &inst);
    let f0 = FUEL0 - store.get_fuel().unwrap();
    let r = inst.get_typed_func::<u32, i32>(&store, "dyne_model_eval_batch").unwrap().call(&mut store, rows).unwrap();
    let fuel = FUEL0 - store.get_fuel().unwrap() - f0;
    assert_eq!(r, n_out as i32, "dyne_model_eval_batch");
    let ob = call0(&mut store, "dyne_out_buf");
    let mut out = vec![0u8; (rows * n_out) as usize * 8];
    mem.read(&store, ob as usize, &mut out).unwrap();
    println!("recfuel item={name} rows={rows} n_in={n_in} n_out={n_out} fuel_per_row={:.0} crc=0x{:08X}", fuel as f64 / rows as f64, crc32(&out));
    if let (Some(b), Some(a)) = (before, mix_counts(&store, &inst)) {
        let v: Vec<u64> = a.iter().zip(&b).map(|(a, b)| a - b).collect();
        let total: u64 = v.iter().sum();
        print!("recmix item={name} per_row={:.0}", total as f64 / rows as f64);
        for (k, n) in v.iter().enumerate() {
            print!(" {}={:.1}%", MIX_NAMES[k], 100.0 * *n as f64 / total.max(1) as f64);
        }
        println!();
    }
}

fn replay(engine: &Engine, module: &Module, rec: &[u8], name: &str) {
    let mut store = Store::new(engine, ());
    store.set_fuel(FUEL0).unwrap();
    let linker: Linker<()> = Linker::new(engine);
    let inst = linker.instantiate(&mut store, module).unwrap().start(&mut store).unwrap();
    let mem = inst.get_memory(&store, "memory").unwrap();
    let f_cfg: TypedFunc<(u32, f64), ()> = inst.get_typed_func(&store, "dyne_cfg").unwrap();
    let f_face: TypedFunc<(u32, u32, u64), ()> = inst.get_typed_func(&store, "dyne_set_face").unwrap();
    let f_init: TypedFunc<(u32, u32, u32, u32, f64, f64, f64), i32> = inst.get_typed_func(&store, "dyne_init2d").unwrap();
    let f_mbuf: TypedFunc<(), u32> = inst.get_typed_func(&store, "dyne_msg_buf").unwrap();
    let f_in: TypedFunc<(u32, u32), i32> = inst.get_typed_func(&store, "dyne_inbox_write").unwrap();
    let f_out: TypedFunc<(u32, u32), u32> = inst.get_typed_func(&store, "dyne_outbox_read").unwrap();
    let f_mcap: TypedFunc<(), u32> = inst.get_typed_func(&store, "dyne_msg_cap").unwrap();
    let f_step: TypedFunc<(), i32> = inst.get_typed_func(&store, "dyne_step").unwrap();
    let f_part: Option<TypedFunc<u32, i32>> = inst.get_typed_func(&store, "dyne_step_part").ok();
    let f_get: TypedFunc<u32, f64> = inst.get_typed_func(&store, "dyne_get").unwrap();
    // wave2d has no auxiliary fields (its records end with CRC 0 for them)
    let f_aux: Option<TypedFunc<(u32, u32), f64>> = inst.get_typed_func(&store, "dyne_get_aux").ok();
    let f_len: TypedFunc<(), u32> = inst.get_typed_func(&store, "dyne_len").unwrap();
    let f_ovf: Option<TypedFunc<(), u64>> = inst.get_typed_func(&store, "dyne_overflow").ok();
    let mbuf = f_mbuf.call(&mut store, ()).unwrap();
    let mcap = f_mcap.call(&mut store, ()).unwrap();
    assert_eq!(&rec[..8], b"DYNEREC1");
    let mut p = 8;
    let (mut step, mut parts, mut inb, mut outb) = (Acc::new(), [Acc::new(), Acc::new(), Acc::new()], Acc::new(), Acc::new());
    let mut cur_io = 0u64;
    let mut total = Acc::new();
    let mut exp = None;
    let used = |s: &Store<()>| FUEL0 - s.get_fuel().unwrap();
    while p < rec.len() {
        let tag = rec[p];
        p += 1;
        match tag {
            1 => {
                f_cfg.call(&mut store, (rd32(rec, p), f64::from_bits(rd64(rec, p + 4)))).unwrap();
                p += 12;
            }
            2 => {
                f_face.call(&mut store, (rd32(rec, p), rd32(rec, p + 4), rd64(rec, p + 8))).unwrap();
                p += 16;
            }
            3 => {
                let v = |k: usize| f64::from_bits(rd64(rec, p + 16 + 8 * k));
                let rc = f_init
                    .call(&mut store, (rd32(rec, p), rd32(rec, p + 4), rd32(rec, p + 8), rd32(rec, p + 12), v(0), v(1), v(2)))
                    .unwrap();
                assert_eq!(rc, 0, "dyne_init2d");
                p += 40;
            }
            4 => {
                let len = rd32(rec, p) as usize;
                p += 4;
                assert!(len <= mcap as usize);
                mem.write(&mut store, mbuf as usize, &rec[p..p + len]).unwrap();
                let f0 = used(&store);
                let rc = f_in.call(&mut store, (mbuf, len as u32)).unwrap();
                let d = used(&store) - f0;
                inb.add(d);
                cur_io += d;
                assert_eq!(rc, 0, "dyne_inbox_write");
                p += len;
            }
            5 => {
                let f0 = used(&store);
                f_out.call(&mut store, (mbuf, mcap)).unwrap();
                let d = used(&store) - f0;
                outb.add(d);
                cur_io += d;
            }
            6 => {
                let f0 = used(&store);
                if let Some(fp) = f_part {
                    for (k, acc) in parts.iter_mut().enumerate() {
                        let a = used(&store);
                        fp.call(&mut store, k as u32).unwrap();
                        acc.add(used(&store) - a);
                    }
                } else {
                    f_step.call(&mut store, ()).unwrap();
                }
                let d = used(&store) - f0;
                step.add(d);
                total.add(d + cur_io);
                cur_io = 0;
            }
            7 => {
                exp = Some((rd32(rec, p), [rd32(rec, p + 4), rd32(rec, p + 8), rd32(rec, p + 12)]));
                p += 16;
                break;
            }
            t => panic!("未知の記録の種別 {t} at {p}"),
        }
    }
    let n = f_len.call(&mut store, ()).unwrap();
    let mut crcs = [0u32; 3];
    for (q, c) in crcs.iter_mut().enumerate() {
        let mut b = Vec::with_capacity(n as usize * 8);
        for k in 0..n {
            let v = match (q, f_aux) {
                (0, _) => f_get.call(&mut store, k).unwrap(),
                (_, Some(fa)) => fa.call(&mut store, (q as u32, k)).unwrap(),
                (_, None) => break,
            };
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        *c = if q > 0 && f_aux.is_none() { 0 } else { crc32(&b) };
    }
    let ovf = f_ovf.map(|f| f.call(&mut store, ()).unwrap()).unwrap_or(0);
    let ok = exp == Some((n, crcs));
    let pages = mem.size(&store);
    // スタックの使用の目安: 線形メモリの先頭 (スタックは先頭から下へ伸びる) で最初に0でないバイトの位置
    let low = mem.data(&store).iter().position(|&b| b != 0).unwrap_or(0);
    print!(
        "recfuel item={name} steps={} step_mean={:.0} step_max={} total_mean={:.0} inbox_mean={:.0} outbox_mean={:.0}",
        step.n,
        step.mean(),
        step.max,
        total.mean(),
        inb.mean(),
        outb.mean()
    );
    if f_part.is_some() {
        print!(" sweep_mean={:.0} intake_mean={:.0} fuse_mean={:.0}", parts[0].mean(), parts[1].mean(), parts[2].mean());
    }
    println!(" pages={pages} stack_low={low} overflow={ovf} crc={:08x}/{:08x}/{:08x} match={}", crcs[0], crcs[1], crcs[2], ok as u8);
    if inst.get_global(&store, "mix_0").is_some() {
        print_mix(&mut store, &inst, name);
    }
}

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    let mix = args.iter().any(|a| a == "--mix");
    let mlp = args.iter().any(|a| a == "--mlp");
    args.retain(|a| a != "--mix" && a != "--mlp");
    if args.len() < 3 {
        eprintln!("使い方: recfuel [--mix] <actor.wasm> <record.rec> ...");
        std::process::exit(2);
    }
    let mut cfg = Config::default();
    cfg.consume_fuel(true);
    let engine = Engine::new(&cfg);
    let mut bin = std::fs::read(&args[1]).expect("wasm の読み込み");
    if mix {
        bin = instrument(&bin);
    }
    let module = Module::new(&engine, &bin[..]).expect("wasm のコンパイル");
    if mlp {
        let dynm = std::fs::read(&args[2]).expect(".dynm の読み込み");
        let rows: u32 = args.get(3).map(|r| r.parse().expect("rows")).unwrap_or(1);
        let name = std::path::Path::new(&args[2]).file_stem().unwrap().to_string_lossy().to_string();
        run_mlp(&engine, &module, &dynm, rows, &name);
        return;
    }
    for r in &args[2..] {
        let rec = std::fs::read(r).expect("記録の読み込み");
        let name = std::path::Path::new(r).file_stem().unwrap().to_string_lossy().to_string();
        replay(&engine, &module, &rec, &name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// f(a, b) = a * b + a: three local.get, two f64 arithmetic instructions.
    fn tiny() -> Vec<u8> {
        use walrus::{FunctionBuilder, ValType};
        let mut m = walrus::Module::default();
        let a = m.locals.add(ValType::F64);
        let b = m.locals.add(ValType::F64);
        let mut fb = FunctionBuilder::new(&mut m.types, &[ValType::F64, ValType::F64], &[ValType::F64]);
        fb.func_body()
            .local_get(a)
            .local_get(b)
            .binop(walrus::ir::BinaryOp::F64Mul)
            .local_get(a)
            .binop(walrus::ir::BinaryOp::F64Add);
        let f = fb.finish(vec![a, b], &mut m.funcs);
        m.exports.add("f", f);
        m.emit_wasm()
    }

    #[test]
    fn mix_counts_each_executed_instruction_once_and_keeps_the_result() {
        let bin = instrument(&tiny());
        let engine = Engine::default();
        let module = Module::new(&engine, &bin[..]).unwrap();
        let mut store = Store::new(&engine, ());
        let inst = Linker::<()>::new(&engine).instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
        let f: TypedFunc<(f64, f64), f64> = inst.get_typed_func(&store, "f").unwrap();
        assert_eq!(f.call(&mut store, (2.0, 3.0)).unwrap(), 8.0);
        assert_eq!(f.call(&mut store, (0.5, 4.0)).unwrap(), 2.5);
        let count = |k: usize| match inst.get_global(&store, &format!("mix_{k}")).unwrap().get(&store) {
            wasmi::Val::I64(x) => x,
            _ => panic!(),
        };
        let want = [4, 0, 0, 0, 0, 0, 6, 0]; // two calls: 2 f64 arithmetic and 3 local.get each
        for (k, w) in want.iter().enumerate() {
            assert_eq!(count(k), *w, "{}", MIX_NAMES[k]);
        }
    }

    #[test]
    fn kinds_of_floating_point_instructions() {
        use walrus::ir::{Binop, BinaryOp, Instr, Unop, UnaryOp};
        let b = |op| mix_kind(&Instr::Binop(Binop { op }));
        let u = |op| mix_kind(&Instr::Unop(Unop { op }));
        assert_eq!(b(BinaryOp::F64Div), 0);
        assert_eq!(u(UnaryOp::F64Sqrt), 0);
        assert_eq!(u(UnaryOp::F64PromoteF32), 0);
        assert_eq!(b(BinaryOp::F64Lt), 1);
        assert_eq!(b(BinaryOp::F64Ne), 1);
        assert_eq!(u(UnaryOp::F64Nearest), 0);
        assert_eq!(u(UnaryOp::F64Neg), 2);
        assert_eq!(b(BinaryOp::F64Copysign), 2);
        assert_eq!(b(BinaryOp::F32Mul), 3);
        assert_eq!(b(BinaryOp::I32Add), 4);
    }
}
