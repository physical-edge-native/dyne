//! Builds `crates/split-actor`, the solver for microcontrollers, for `wasm32-unknown-unknown`, so that it is part
//! of this library and `dyne partition` can write a module for every part on a microcontroller without being told
//! where the solver is (issue #561).
//!
//! The bytes depend on the source and the compiler only: the locked version of its one outside dependency is
//! used, no setting of the outer build is passed on, and no path of this machine gets into it. When the solver cannot be built (the target is not
//! installed, or the source is not beside this crate) the library still builds; the reason is kept, and a split
//! that needs the solver stops with it (`dyne_split::part_module::solver`).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Copies the `.rs` files of `from` to `to`.
fn copy_sources(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let path = entry?.path();
        let name = path.file_name().expect("an entry has a name");
        if path.is_dir() {
            copy_sources(&path, &to.join(name))?;
        } else if path.extension().is_some_and(|e| e == "rs") {
            // the same bytes on every system, whatever line ends the checkout has
            let text = std::fs::read_to_string(&path)?.replace("\r\n", "\n");
            std::fs::write(to.join(name), text)?;
        }
    }
    Ok(())
}

/// The solver and the one crate of this repository it uses, laid out as a workspace of their own under `stage`.
/// Cargo puts the absolute path of a crate outside the workspace into its symbols' names, and with it the order
/// of the functions depends on where the repository is; in one workspace the paths are relative.
fn lay_out(crates: &Path, stage: &Path) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let lock_path = crates.join("split-actor").join("Cargo.lock");
    let lock = std::fs::read_to_string(&lock_path).map_err(|e| format!("{}: {e}", lock_path.display()))?.replace("\r\n", "\n");
    let libm = lock.split("[[package]]\n").find(|p| p.starts_with("name = \"libm\"\n")).map(str::trim_end).ok_or("crates/split-actor/Cargo.lock has no libm")?;
    let version = libm.lines().find_map(|l| l.strip_prefix("version = \"")?.strip_suffix('"')).ok_or("crates/split-actor/Cargo.lock: libm has no version")?;
    copy_sources(&crates.join("split-actor").join("src"), &stage.join("split-actor").join("src")).map_err(io)?;
    copy_sources(&crates.join("dyne-wire").join("src"), &stage.join("dyne-wire").join("src")).map_err(io)?;
    let write = |name: &str, text: String| std::fs::write(stage.join(name), text).map_err(io);
    // the dependencies and the release profile of crates/split-actor/Cargo.toml, without the feature mlp
    write("Cargo.toml", "[workspace]\nresolver = \"2\"\nmembers = [\"split-actor\", \"dyne-wire\"]\n\n[profile.release]\npanic = \"abort\"\nopt-level = \"z\"\nlto = true\nstrip = \"symbols\"\n".to_string())?;
    write("split-actor/Cargo.toml", format!("[package]\nname = \"split-actor\"\nversion = \"0.0.0\"\nedition = \"2021\"\n\n[features]\nsmall = []\n\n[lib]\ncrate-type = [\"cdylib\"]\n\n[dependencies]\ndyne-wire = {{ path = \"../dyne-wire\" }}\nlibm = \"={version}\"\n"))?;
    write("dyne-wire/Cargo.toml", "[package]\nname = \"dyne-wire\"\nversion = \"0.0.0\"\nedition = \"2021\"\n".to_string())?;
    let head = lock.split("[[package]]").next().unwrap_or("");
    write("Cargo.lock", format!("{head}[[package]]\nname = \"dyne-wire\"\nversion = \"0.0.0\"\n\n[[package]]\n{libm}\n\n[[package]]\nname = \"split-actor\"\nversion = \"0.0.0\"\ndependencies = [\n \"dyne-wire\",\n \"libm\",\n]\n"))
}

/// The solver with (`small`) or without the smaller arrays for parts of at most 1024 units.
fn build(crates: &Path, out: &Path, small: bool) -> Result<Vec<u8>, String> {
    if !crates.join("split-actor").join("Cargo.toml").exists() {
        return Err("its source, crates/split-actor, is not beside crates/dyne-split".to_string());
    }
    let (stage, target) = (out.join("solver"), out.join("solver-target"));
    lay_out(crates, &stage)?;
    let mut cargo = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    // settings of the build this one runs in would change the bytes
    for (name, _) in std::env::vars_os() {
        let n = name.to_string_lossy();
        let prefixes = ["CARGO_PROFILE_", "CARGO_BUILD_", "CARGO_TARGET_", "CARGO_FEATURE_", "CARGO_CFG_"];
        let names = ["TARGET", "HOST", "OPT_LEVEL", "DEBUG", "PROFILE", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"];
        if prefixes.iter().any(|p| n.starts_with(p)) || names.contains(&&*n) || n.contains("RUSTFLAGS") {
            cargo.env_remove(&name);
        }
    }
    let home = std::env::var_os("CARGO_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(|h| PathBuf::from(h).join(".cargo")));
    let mut flags = vec![format!("--remap-path-prefix={}=solver", stage.display())];
    // the solver calls nothing deep: 8 KiB of stack instead of the linker's 1 MiB, as in the boards' own builds;
    // the end of the stack and the static data is exported, for `part_module::module_memory`
    flags.extend(["-Clink-arg=-zstack-size=8192", "-Clink-arg=--export=__heap_base"].map(String::from));
    flags.extend(home.map(|home| format!("--remap-path-prefix={}=cargo", home.display())));
    let run = cargo
        .current_dir(&stage)
        .env("CARGO_ENCODED_RUSTFLAGS", flags.join("\u{1f}"))
        .args(["build", "--release", "--locked", "-p", "split-actor", "--target", "wasm32-unknown-unknown", "--target-dir"])
        .arg(&target)
        .args(if small { &["--features", "small"][..] } else { &[] })
        .output()
        .map_err(|e| format!("cargo could not be started: {e}"))?;
    if !run.status.success() {
        let text = String::from_utf8_lossy(&run.stderr);
        return Err(text.lines().find(|l| l.starts_with("error")).unwrap_or("the build failed").to_string());
    }
    let wasm = target.join("wasm32-unknown-unknown").join("release").join("split_actor.wasm");
    std::fs::read(&wasm).map_err(|e| format!("{}: {e}", wasm.display()))
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("set by cargo"));
    let crates = here.parent().unwrap_or(&here).to_path_buf();
    println!("cargo:rerun-if-changed=build.rs");
    for path in ["split-actor/src", "split-actor/Cargo.toml", "split-actor/Cargo.lock", "dyne-wire/src", "dyne-wire/Cargo.toml"] {
        println!("cargo:rerun-if-changed={}", crates.join(path).display());
    }
    // the library without `std` is for microcontrollers, which make no modules
    let (bytes, small, why) = if std::env::var_os("CARGO_FEATURE_STD").is_none() {
        (Vec::new(), Vec::new(), "this library was built without the feature std".to_string())
    } else {
        match build(&crates, &out, false).and_then(|large| Ok((large, build(&crates, &out, true)?))) {
            Ok((large, small)) => (large, small, String::new()),
            Err(why) => (Vec::new(), Vec::new(), why),
        }
    };
    std::fs::write(out.join("split_actor.wasm"), bytes).expect("OUT_DIR can be written");
    std::fs::write(out.join("split_actor_small.wasm"), small).expect("OUT_DIR can be written");
    println!("cargo:rustc-env=DYNE_SOLVER_MISSING={}", why.replace('\n', " "));
}
