//! The modules that partition and assign see only the coupling graph and the device map: they do not refer to any
//! entry, to the problem graphs of `build`, or to a solver's arithmetic (issue #561, INV-1).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

#[test]
fn partitioning_and_assignment_do_not_refer_to_entries_or_solvers() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let modules = ["partition.rs", "matching.rs", "placement.rs", "device_graph.rs"];
    let entries = [
        "crate::build",
        "crate::entries",
        "crate::template",
        "crate::problem_file",
        "crate::structure",
        "crate::mlp_model",
        "crate::solvers",
        "crate::builtin_run",
        "crate::flow_run",
        "flow3d_core",
        "mlp_core",
    ];
    let mut found = Vec::new();
    for m in modules {
        let text = std::fs::read_to_string(src.join(m)).unwrap();
        // the module's own unit tests may build inputs with `build`
        let code = text.split("#[cfg(test)]").next().unwrap();
        for (n, line) in code.lines().enumerate() {
            let line = line.trim_start();
            if line.starts_with("//") {
                continue;
            }
            for e in entries {
                if line.contains(e) {
                    found.push(format!("{m}:{}: {e}", n + 1));
                }
            }
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}
