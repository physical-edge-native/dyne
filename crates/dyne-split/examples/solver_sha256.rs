//! Prints the SHA-256 and the size of the builds of the microcontrollers' solvers that this library carries (`build.rs` builds them
//! from `crates/split-actor`, two sizes, `crates/lbm-actor`, three and three more for two dimensions, `crates/sn-actor`, three, `crates/motion-actor`, and `crates/face-actor`, two). scripts/ci-check.sh compares it, built with a pinned compiler, on every system.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

fn main() {
    // the builds for parts of up to 2048 units and up to 1024, then the lattice Boltzmann solver's, largest first,
    // then that for small models, smallest first, then that for moving things, then the one with a list of faces, then the lattice Boltzmann solver's for two dimensions, both largest first
    use dyne_split::part_module::{face_solver_for, lbm_plane_solver_for, lbm_solver_for, motion_solver, small_model_solvers, solver_for, FACE_SIZES, LBM_PLANE_SIZES, LBM_SIZES};
    let fluid = LBM_SIZES.iter().rev().map(|&(cells, received)| lbm_solver_for(cells, received));
    let small: Vec<_> = small_model_solvers().map_or_else(|e| vec![Err(e)], |s| s.map(Ok).to_vec());
    for wasm in [2048, 1024].map(solver_for).into_iter().chain(fluid).chain(small).chain([motion_solver()]).chain(FACE_SIZES.iter().rev().map(|&units| face_solver_for(units))).chain(LBM_PLANE_SIZES.iter().rev().map(|&(cells, received)| lbm_plane_solver_for(cells, received))) {
        match wasm {
            Ok(wasm) => println!("{} {} bytes", dyne_split::sha256::sha256_hex(wasm), wasm.len()),
            Err(e) => {
                eprintln!("{}", e.to_json());
                std::process::exit(1);
            }
        }
    }
}
