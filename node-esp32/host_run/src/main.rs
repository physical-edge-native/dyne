//! One board as a process: see README.md. This file is the WebAssembly runtime the firmware's C code calls, with the
//! names of WAMR's functions, on `wasmi`.
//!
//! Written by an AI assistant (Claude Code), 2027-01-01.

#[cfg(unix)]
mod board {
    use std::cell::RefCell;
    use std::ffi::{c_char, c_int, c_void, CStr, CString};

    use wasmi::{Engine, Func, Instance, Linker, Memory, Module, Store, Val};

    /// `wasm_val_t` of WAMR: the kind (0 i32, 1 i64, 2 f32, 3 f64) and the value.
    #[repr(C)]
    pub struct WasmVal {
        kind: u8,
        pad: [u8; 7],
        of: u64,
    }

    struct Loaded {
        store: Store<()>,
        instance: Instance,
        memory: Memory,
        functions: Vec<Func>,
    }

    thread_local!(static LOADED: RefCell<Option<Loaded>> = const { RefCell::new(None) });

    fn with<T>(f: impl FnOnce(&mut Loaded) -> T) -> T {
        LOADED.with(|l| f(l.borrow_mut().as_mut().expect("a solver is loaded")))
    }

    /// A function's handle is its number in `functions`, from 1; 0 (NULL) is none.
    #[no_mangle]
    extern "C" fn wasm_runtime_lookup_function(_: *const c_void, name: *const c_char) -> *mut c_void {
        let name = unsafe { CStr::from_ptr(name) }.to_str().unwrap_or("");
        with(|l| match l.instance.get_func(&l.store, name) {
            Some(f) => {
                l.functions.push(f);
                l.functions.len() as *mut c_void
            }
            None => std::ptr::null_mut(),
        })
    }

    #[no_mangle]
    extern "C" fn wasm_runtime_call_wasm_a(_: *mut c_void, f: *mut c_void, n_results: u32, results: *mut WasmVal, n_args: u32, args: *const WasmVal) -> bool {
        let args: Vec<Val> = (0..n_args as usize)
            .map(|i| {
                let a = unsafe { &*args.add(i) };
                match a.kind {
                    0 => Val::I32(a.of as u32 as i32),
                    1 => Val::I64(a.of as i64),
                    2 => Val::F32(f32::from_bits(a.of as u32).into()),
                    _ => Val::F64(f64::from_bits(a.of).into()),
                }
            })
            .collect();
        with(|l| {
            let f = l.functions[f as usize - 1];
            let mut out = vec![Val::I32(0); f.ty(&l.store).results().len()];
            if out.len() != n_results as usize && n_results != 0 {
                return false;
            }
            if let Err(e) = f.call(&mut l.store, &args, &mut out) {
                eprintln!("E wasm: {e}");
                return false;
            }
            for (i, v) in out.iter().enumerate().take(n_results as usize) {
                let (kind, of) = match v {
                    Val::I32(x) => (0, u64::from(*x as u32)),
                    Val::I64(x) => (1, *x as u64),
                    Val::F32(x) => (2, u64::from(x.to_bits())),
                    Val::F64(x) => (3, x.to_bits()),
                    _ => return false,
                };
                unsafe { results.add(i).write(WasmVal { kind, pad: [0; 7], of }) };
            }
            true
        })
    }

    #[no_mangle]
    extern "C" fn wasm_runtime_validate_app_addr(_: *mut c_void, at: u64, size: u64) -> bool {
        with(|l| at.checked_add(size).is_some_and(|end| end <= l.memory.data_size(&l.store) as u64))
    }

    #[no_mangle]
    extern "C" fn wasm_runtime_addr_app_to_native(_: *mut c_void, at: u64) -> *mut c_void {
        // (the solvers never grow their memory, so it stays where it is)
        with(|l| unsafe { l.memory.data_mut(&mut l.store).as_mut_ptr().add(at as usize) as *mut c_void })
    }

    extern "C" {
        fn dyne_part_find(file: *const u8, len: u32, text: *mut *const u8, text_len: *mut u32, solver_len: *mut u32) -> c_int;
        fn host_board(part: *const u8, part_len: u32, message: *const c_char, port: c_int, runs: c_int) -> c_int;
    }

    pub fn main() -> i32 {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let (file, message, port, runs) = match &args[..] {
            [f, m, p] => (f, m, p, "1"),
            [f, m, p, r] => (f, m, p, r.as_str()),
            _ => {
                eprintln!("usage: board PART.wasm MESSAGE.json PORT [RUNS]");
                return 1;
            }
        };
        let bytes = std::fs::read(file).expect("the part's file");
        let message = CString::new(std::fs::read(message).expect("the message")).expect("text");
        let (mut text, mut text_len, mut solver_len) = (std::ptr::null(), 0u32, 0u32);
        // as the firmware does when it loads a file: the solver without the section, the section where it lies
        let found = unsafe { dyne_part_find(bytes.as_ptr(), bytes.len() as u32, &mut text, &mut text_len, &mut solver_len) };
        let solver = if found == 0 { &bytes[..solver_len as usize] } else { &bytes[..] };
        let engine = Engine::default();
        let module = Module::new(&engine, solver).expect("a WebAssembly module");
        let mut store = Store::new(&engine, ());
        let instance = Linker::new(&engine).instantiate(&mut store, &module).and_then(|i| i.start(&mut store)).expect("the solver starts");
        let memory = instance.get_memory(&store, "memory").expect("the solver's memory");
        LOADED.with(|l| *l.borrow_mut() = Some(Loaded { store, instance, memory, functions: Vec::new() }));
        unsafe { host_board(text, text_len, message.as_ptr(), port.parse().expect("a port"), runs.parse().expect("a number")) }
    }
}

fn main() {
    #[cfg(unix)]
    std::process::exit(board::main());
    #[cfg(not(unix))]
    {
        eprintln!("board: the firmware's code uses POSIX sockets, and this system has none");
        std::process::exit(1);
    }
}
