//! The guide docs/2026-12-31-split-with-dyne.md, carried out: its files are written, its commands run, and what they print is
//! compared with what the guide quotes (`...` in a quoted line stands for anything).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

/// Whether `line` is `quoted`, in which `...` stands for anything.
fn fits(line: &str, quoted: &str) -> bool {
    match quoted.split_once("...") {
        Some((before, after)) => line.starts_with(before) && line.ends_with(after) && line.len() >= before.len() + after.len(),
        None => line == quoted,
    }
}

#[test]
fn the_guides_commands_print_what_it_quotes() {
    let guide = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/2026-12-31-split-with-dyne.md")).unwrap().replace("\r\n", "\n");
    let dir = std::env::temp_dir().join(format!("dyne-guide-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (mut files, mut commands) = (0, 0);
    // every second piece between the fences is a block: its first line says what it is
    for block in guide.split("\n```").skip(1).step_by(2) {
        let (kind, content) = block.split_once('\n').unwrap();
        if let Some((_, name)) = kind.split_once(' ') {
            std::fs::write(dir.join(name), format!("{content}\n")).unwrap();
            files += 1;
        } else if kind == "console" {
            for run in format!("\n{content}").split("\n$ dyne ").skip(1) {
                let (line, quoted) = run.split_once('\n').unwrap();
                let done = std::process::Command::new(env!("CARGO_BIN_EXE_dyne")).args(line.split_whitespace()).current_dir(&dir).output().unwrap();
                let printed = String::from_utf8(done.stdout).unwrap();
                assert!(done.status.success(), "dyne {line}: {}", String::from_utf8_lossy(&done.stderr));
                let (printed, quoted): (Vec<&str>, Vec<&str>) = (printed.lines().collect(), quoted.lines().collect());
                assert!(printed.len() == quoted.len() && printed.iter().zip(&quoted).all(|(p, q)| fits(p, q)), "dyne {line} prints\n{}\nand the guide quotes\n{}", printed.join("\n"), quoted.join("\n"));
                commands += 1;
            }
        }
    }
    assert_eq!((files, commands), (4, 5), "files and commands of the guide");
    for name in ["plan.json", "parts", "resource.yaml", "graph.dcg", "problem.toml", "device.yaml"] {
        assert!(dir.join("out").join(name).exists(), "{name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
