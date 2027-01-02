//! What runs on a board does not contain the splitter: no crate that is built into a WebAssembly solver depends on
//! `dyne-split`, itself or through another crate of this repository. (For its tests it may.)
//!
//! Written by an AI assistant (Claude Code), 2027-01-02.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The crates of this repository a manifest names among its dependencies, without those for tests, and whether the
/// crate is built into a module.
fn read(manifest: &Path) -> (Vec<String>, bool) {
    let text = std::fs::read_to_string(manifest).unwrap_or_else(|e| panic!("{}: {e}", manifest.display()));
    let (mut section, mut found) = (String::new(), Vec::new());
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') {
            section = line.trim_matches(['[', ']']).to_string();
            // [dependencies.name]
            if let Some((kind, name)) = section.rsplit_once('.') {
                if kind.ends_with("dependencies") && !kind.ends_with("dev-dependencies") {
                    found.push(name.to_string());
                }
            }
        } else if section.ends_with("dependencies") && !section.ends_with("dev-dependencies") && !line.starts_with('#') {
            found.extend(line.split_once('=').map(|(name, _)| name.trim().trim_end_matches(".workspace").to_string()));
        }
    }
    (found, text.lines().any(|l| l.starts_with("crate-type") && l.contains("cdylib")))
}

#[test]
fn no_solver_for_a_board_depends_on_the_splitter() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let manifest = |name: &str| -> Option<PathBuf> { Some(crates.join(name).join("Cargo.toml")).filter(|m| m.is_file()) };
    let names: Vec<String> = std::fs::read_dir(crates).unwrap().map(|d| d.unwrap().file_name().into_string().unwrap()).collect();
    let mut solvers = Vec::new();
    for name in names {
        let Some(m) = manifest(&name) else { continue };
        if !read(&m).1 {
            continue;
        }
        let (mut seen, mut open) = (BTreeSet::new(), vec![name.clone()]);
        while let Some(next) = open.pop() {
            if let Some(m) = manifest(&next).filter(|_| seen.insert(next.clone())) {
                open.extend(read(&m).0);
            }
        }
        assert!(!seen.contains("dyne-split"), "{name} contains the splitter: {seen:?}");
        solvers.push((name, seen.len()));
    }
    // the two that run a plan's parts are among them, and their own crates were followed
    for name in ["split-actor", "lbm-actor"] {
        assert!(solvers.iter().any(|(n, crates)| n == name && *crates >= 2), "{name}: {solvers:?}");
    }
}
