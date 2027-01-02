//! Builds `crates/split-actor`, `crates/lbm-actor`, `crates/sn-actor`, `crates/motion-actor` and `crates/face-actor`, the solvers for microcontrollers, for `wasm32-unknown-unknown`, so that they are part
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

/// The solver `name` and the crates of this repository it uses, laid out as a workspace of their own under `stage`.
/// Cargo puts the absolute path of a crate outside the workspace into its symbols' names, and with it the order
/// of the functions depends on where the repository is; in one workspace the paths are relative.
fn lay_out(crates: &Path, stage: &Path, name: &str) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let lock_path = crates.join("split-actor").join("Cargo.lock");
    let lock = std::fs::read_to_string(&lock_path).map_err(|e| format!("{}: {e}", lock_path.display()))?.replace("\r\n", "\n");
    let libm = lock.split("[[package]]\n").find(|p| p.starts_with("name = \"libm\"\n")).map(str::trim_end).ok_or("crates/split-actor/Cargo.lock has no libm")?;
    let version = libm.lines().find_map(|l| l.strip_prefix("version = \"")?.strip_suffix('"')).ok_or("crates/split-actor/Cargo.lock: libm has no version")?;
    // per crate: what it depends on, of this repository's and of the others
    let fluid = name == "lbm-actor";
    if name == "sn-actor" {
        // it compiles one file of this crate as a module of its own, by the path it has in the repository
        let (from, to) = (crates.join("dyne-split/src/num.rs"), stage.join("dyne-split/src"));
        std::fs::create_dir_all(&to).map_err(io)?;
        std::fs::write(to.join("num.rs"), std::fs::read_to_string(&from).map_err(io)?.replace("\r\n", "\n")).map_err(io)?;
    }
    let moving = name == "motion-actor" || name == "face-actor"; // (neither needs libm)
    let packages: Vec<(&str, Vec<&str>)> = if moving { vec![("dyne-wire", vec![]), (name, vec!["dyne-wire"])] } else if fluid { vec![("dyne-wire", vec![]), ("flow3d-core", vec!["libm"]), (name, vec!["dyne-wire", "flow3d-core"])] } else { vec![("dyne-wire", vec![]), (name, vec!["dyne-wire", "libm"])] };
    let write = |name: &str, text: String| std::fs::write(stage.join(name), text).map_err(io);
    let head = lock.split("[[package]]").next().unwrap_or("");
    let mut locked = if moving { vec![] } else { vec![("libm", format!("[[package]]\n{libm}\n"))] };
    for (package, uses) in &packages {
        copy_sources(&crates.join(package).join("src"), &stage.join(package).join("src")).map_err(io)?;
        let mut text = format!("[package]\nname = \"{package}\"\nversion = \"0.0.0\"\nedition = \"2021\"\n");
        if *package == name {
            text += if fluid { "\n[features]\nsmall = []\nmedium = []\nplane = []\nplane-small = [\"plane\", \"small\"]\nplane-medium = [\"plane\", \"medium\"]\n" } else if name != "split-actor" { "\n[features]\nsmall = []\nmedium = []\n" } else { "\n[features]\nsmall = []\n" };
            text += "\n[lib]\ncrate-type = [\"cdylib\"]\n";
        }
        let mut entry = format!("[[package]]\nname = \"{package}\"\nversion = \"0.0.0\"\n");
        if !uses.is_empty() {
            text += "\n[dependencies]\n";
            entry += "dependencies = [\n";
            for d in uses {
                text += &if *d == "libm" { format!("libm = \"={version}\"\n") } else { format!("{d} = {{ path = \"../{d}\" }}\n") };
                entry += &format!(" \"{d}\",\n");
            }
            entry += "]\n";
        }
        write(&format!("{package}/Cargo.toml"), text)?;
        locked.push((package, entry));
    }
    // the release profile of the solvers' own Cargo.toml
    let members: Vec<String> = packages.iter().map(|(p, _)| format!("{p:?}")).collect();
    write("Cargo.toml", format!("[workspace]\nresolver = \"2\"\nmembers = [{}]\n\n[profile.release]\npanic = \"abort\"\nopt-level = \"{}\"\nlto = true\nstrip = \"symbols\"\n", members.join(", "), if name == "motion-actor" { "s" } else { "z" }))?;
    locked.sort_unstable();
    write("Cargo.lock", format!("{head}{}", locked.into_iter().map(|(_, text)| text).collect::<Vec<_>>().join("\n")))
}

/// Set for the build of a solver, where this program stands between cargo and the compiler ([`compile`]).
const COMPILING: &str = "DYNE_SOLVER_COMPILING";

/// Calls the compiler with a crate's name in place of the number cargo gives it (`-C metadata`). That number depends on the
/// system the compiler runs on, and the compiler orders some functions by names that contain it, so the same source gave
/// other bytes on Windows (issue #581).
fn compile() -> std::process::ExitCode {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let name = args.iter().position(|a| a == "--crate-name").and_then(|i| args.get(i + 1)).map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let Some((rustc, rest)) = args.split_first() else { return std::process::ExitCode::FAILURE };
    let rest = rest.iter().map(|a| if a.to_string_lossy().starts_with("metadata=") { format!("metadata={name}").into() } else { a.clone() });
    match Command::new(rustc).args(rest).status() {
        Ok(s) if s.success() => std::process::ExitCode::SUCCESS,
        Ok(_) => std::process::ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {}: {e}", rustc.to_string_lossy());
            std::process::ExitCode::FAILURE
        }
    }
}

/// One build of the solver `name`, with the arrays its `size` (a feature, or none for the largest) asks for.
fn build(crates: &Path, out: &Path, name: &str, size: Option<&str>) -> Result<Vec<u8>, String> {
    if !crates.join(name).join("Cargo.toml").exists() {
        return Err(format!("its source, crates/{name}, is not beside crates/dyne-split"));
    }
    let (stage, target) = (out.join(format!("solver-{name}")), out.join("solver-target"));
    lay_out(crates, &stage, name)?;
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
        .env("RUSTC_WRAPPER", std::env::current_exe().map_err(|e| format!("this program's path: {e}"))?)
        .env(COMPILING, "1")
        .args(["build", "--release", "--locked", "-p", name, "--target", "wasm32-unknown-unknown", "--target-dir"])
        .arg(&target)
        .args(size.iter().flat_map(|size| ["--features", *size]))
        .output()
        .map_err(|e| format!("cargo could not be started: {e}"))?;
    if !run.status.success() {
        let text = String::from_utf8_lossy(&run.stderr);
        return Err(text.lines().find(|l| l.starts_with("error")).unwrap_or("the build failed").to_string());
    }
    let wasm = target.join("wasm32-unknown-unknown").join("release").join(format!("{}.wasm", name.replace('-', "_")));
    std::fs::read(&wasm).map_err(|e| format!("{}: {e}", wasm.display()))
}

/// The modules whose code `dyne partition` never or hardly ever calls: runs, trainings, the operators' kernels, the
/// structure-native mode. ([`keep_apart`])
const APART: [&str; 34] = [
    "boards_sim", "builtin_run", "flow_run", "flow_turn", "global_realtime", "grid_schedule", "grid_turns", "heal_infer", "heal_live", "heal_run",
    "heal_train", "keeper", "measures", "multirate_run", "netrun", "operator_train", "oprun", "optrain", "part_boards", "part_module", "peer",
    "pipeline", "poisson_boards", "realtime_run", "record", "replica", "saves", "schedule", "sn", "suspend", "threads", "train",
    "train_traffic", "transport_run",
];

/// Puts the code of [`APART`] and of the WebAssembly interpreter into a section of its own in the programs of this crate
/// (Linux, optimized builds). The system maps a program in windows of 64 KiB and more around what is called, so mixed
/// with the rest, this code counted in the memory of `dyne partition` (issue #658). Only the place of the functions in the
/// file changes. A function belongs to a module when its symbol names the module, which includes the generic functions
/// made for it; one that no pattern finds stays where it was.
fn keep_apart(here: &Path, out: &Path) {
    let is = |name: &str, value: &str| std::env::var(name).is_ok_and(|v| v == value);
    if !is("CARGO_CFG_TARGET_OS", "linux") || is("OPT_LEVEL", "0") || std::env::var_os("CARGO_FEATURE_STD").is_none() {
        return;
    }
    let mut script = String::from("SECTIONS {\n  .text.apart : {\n");
    for m in APART {
        let src = here.join("src");
        assert!(src.join(format!("{m}.rs")).exists() || src.join(m).join("mod.rs").exists(), "build.rs: APART names the module {m}, which is not in src/");
        script += &format!("    *(.text.*10dyne_split{}{m}*)\n", m.len());
    }
    for m in ["5wasmi", "10wasmparser", "8wasmi_ir", "5gimli"] {
        script += &format!("    *(.text.*{m}*)\n");
    }
    script += "  }\n}\nINSERT AFTER .text;\n";
    let file = out.join("apart.ld");
    std::fs::write(&file, script).expect("OUT_DIR can be written");
    println!("cargo:rustc-link-arg-bins=-Wl,-T,{}", file.display());
}

fn main() -> std::process::ExitCode {
    if std::env::var_os(COMPILING).is_some() {
        return compile();
    }
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("set by cargo"));
    let crates = here.parent().unwrap_or(&here).to_path_buf();
    println!("cargo:rerun-if-changed=build.rs");
    keep_apart(&here, &out);
    for path in ["split-actor/src", "split-actor/Cargo.toml", "split-actor/Cargo.lock", "lbm-actor/src", "lbm-actor/Cargo.toml", "flow3d-core/src", "flow3d-core/Cargo.toml", "dyne-wire/src", "dyne-wire/Cargo.toml", "sn-actor/src", "sn-actor/Cargo.toml", "motion-actor/src", "motion-actor/Cargo.toml", "face-actor/src", "face-actor/Cargo.toml", "dyne-split/src/num.rs"] {
        println!("cargo:rerun-if-changed={}", crates.join(path).display());
    }
    // the library without `std` is for microcontrollers, which make no modules
    // (the file in `OUT_DIR`, the solver, its size)
    let builds = [
        ("split_actor.wasm", "split-actor", None),
        ("split_actor_small.wasm", "split-actor", Some("small")),
        ("lbm_actor.wasm", "lbm-actor", None),
        ("lbm_actor_medium.wasm", "lbm-actor", Some("medium")),
        ("lbm_actor_small.wasm", "lbm-actor", Some("small")),
        ("lbm_plane.wasm", "lbm-actor", Some("plane")),
        ("lbm_plane_medium.wasm", "lbm-actor", Some("plane-medium")),
        ("lbm_plane_small.wasm", "lbm-actor", Some("plane-small")),
        ("sn_actor.wasm", "sn-actor", None),
        ("sn_actor_medium.wasm", "sn-actor", Some("medium")),
        ("sn_actor_small.wasm", "sn-actor", Some("small")),
        ("motion_actor.wasm", "motion-actor", None),
        ("face_actor.wasm", "face-actor", None),
        ("face_actor_small.wasm", "face-actor", Some("small")),
    ];
    let made = if std::env::var_os("CARGO_FEATURE_STD").is_none() {
        Err("this library was built without the feature std".to_string())
    } else {
        builds.iter().map(|&(_, name, size)| build(&crates, &out, name, size)).collect::<Result<Vec<_>, _>>()
    };
    // all of them or none: an empty file says that there is no solver
    let (files, why) = match made {
        Ok(files) => (files, String::new()),
        Err(why) => (vec![Vec::new(); builds.len()], why),
    };
    for ((file, ..), bytes) in builds.iter().zip(files) {
        std::fs::write(out.join(file), bytes).expect("OUT_DIR can be written");
    }
    println!("cargo:rustc-env=DYNE_SOLVER_MISSING={}", why.replace('\n', " "));
    std::process::ExitCode::SUCCESS
}
