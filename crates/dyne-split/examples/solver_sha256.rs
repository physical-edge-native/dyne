//! Prints the SHA-256 and the size of the microcontrollers' solver that this library carries (`build.rs` builds it
//! from `crates/split-actor`). scripts/ci-check.sh compares it, built with a pinned compiler, on every system.
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

fn main() {
    match dyne_split::part_module::solver(None) {
        Ok(wasm) => println!("{} {} bytes", dyne_split::sha256::sha256_hex(wasm), wasm.len()),
        Err(e) => {
            eprintln!("{}", e.to_json());
            std::process::exit(1);
        }
    }
}
