//! The solver's older models keep their bits and their memory when a model is added (issue #561). The expected
//! values were taken from the build of commit 5974e1e, before `MODEL_HEAT_LINEAR` was added.
//!
//! Needs the WebAssembly build first: `cargo build --release --target wasm32-unknown-unknown`.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use dyne_split::board::{board_configs, wave_board_configs, Floats, HeatGrid, WaveGrid};
use dyne_split::boards_sim::run_boards;
use dyne_split::netrun::NetOptions;
use dyne_split::Split;
use dyne_wire::abi::split::*;

fn actor() -> Vec<u8> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/wasm32-unknown-unknown/release/split_actor.wasm");
    std::fs::read(path).expect("build the solver first: cargo build --release --target wasm32-unknown-unknown")
}

/// The CRC-32 of every board's values for heat and for the wave, three boards of rows on a 21 x 18 grid.
fn checksums() -> (Vec<u32>, Vec<u32>) {
    let wasm = actor();
    let split = Split { device: (0..21 * 18).map(|v| v / 21 / 6).collect() };
    let peers = vec![String::new(); 3];
    let net = NetOptions::new(0.1, 1000, 1500);
    let heat = HeatGrid { nx: 21, ny: 18, r: 0.2, hot: [7, 14, 5, 11], t_hot: 100.0, t_cold: 20.0 };
    let wave = WaveGrid { nx: 21, ny: 18, nu2: 0.25, h: 0.05, gauss: [0.3, 0.5, 0.08, 1.0] };
    let h = run_boards(&wasm, &board_configs(&heat, &split, 150, &peers, 0, Floats::Exact).unwrap(), 150, &net).unwrap();
    let w = run_boards(&wasm, &wave_board_configs(&wave, &split, 150, &peers, 0, Floats::Exact).unwrap(), 150, &net).unwrap();
    assert!(h.all_expected && w.all_expected);
    (h.crc32, w.crc32)
}

#[test]
fn heat_and_wave_keep_their_bits() {
    let got = checksums();
    assert_eq!(got, (vec![1337147033, 3914189675, 3002161618], vec![3755236870, 3993291843, 3109289172]), "{got:?}");
}

/// The linear memory the module declares, in pages of 64 KiB, with the stack of 8 KiB that `.cargo/config.toml` sets
/// (18 pages with the linker's default of 1 MiB, until 2026-12-28).
#[test]
fn the_module_declares_the_same_memory() {
    let engine = wasmi::Engine::default();
    let module = wasmi::Module::new(&engine, actor()).unwrap();
    let mut store = wasmi::Store::new(&engine, ());
    let instance = wasmi::Linker::<()>::new(&engine).instantiate(&mut store, &module).unwrap().start(&mut store).unwrap();
    assert_eq!(instance.get_memory(&store, "memory").unwrap().size(&store), 2);
}

/// The numbers other repositories and configurations already written rely on.
#[test]
fn the_older_keys_keep_their_numbers() {
    let models = [MODEL_HEAT_GRID, MODEL_MLP, MODEL_WAVE_GRID];
    assert_eq!(models, [1, 2, 3]);
    let scalars = [
        CFG_MODEL, CFG_NX, CFG_NY, CFG_R, CFG_HOT_I0, CFG_HOT_I1, CFG_HOT_J0, CFG_HOT_J1, CFG_T_HOT, CFG_T_COLD, CFG_NU2, CFG_H, CFG_GAUSS_X0, CFG_GAUSS_Y0,
        CFG_GAUSS_SIGMA, CFG_GAUSS_AMP,
    ];
    assert!(scalars.iter().enumerate().all(|(i, &k)| k == i as u32));
    let lists = [CFG_OWN, CFG_OWN_RUN, CFG_SEND, CFG_RECV, CFG_SEND_RUN, CFG_RECV_RUN, CFG_CLEAR, CFG_INPUT, CFG_BITS_HI, CFG_EXACT, RUN_SCALE];
    assert_eq!(lists, [100, 101, 110, 120, 130, 140, 199, 1000, 1999, 4096, 1 << 24]);
    assert_eq!(INIT_BAD_PLAN, -3);
    // the numbers added with MODEL_HEAT_LINEAR
    assert_eq!([MODEL_HEAT_LINEAR, CFG_NZ, CFG_NDIM, CFG_BOUNDARY, CFG_INT_BITS, CFG_FRAC_BITS, CFG_INIT, CFG_INIT_REPEAT], [4, 16, 17, 18, 19, 20, 102, 103]);
    assert_eq!(STEP_OUT_OF_RANGE, 2);
    assert_eq!([MODEL_FLUX, CFG_LEAPFROG], [5, 21]);
}
