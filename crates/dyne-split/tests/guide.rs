//! The guide docs/en/split-with-dyne.md, carried out: its files are written, its commands run, and what they print is
//! compared with what the guide quotes (`...` in a quoted line stands for anything). The same for the example in
//! README.md and README.ja.md, and for the pages Quickstart and Modes of the documentation site in both languages (the
//! commands there that need a model made with Python are run by scripts/docs_modes_check.py).
//!
//! Written by an AI assistant (Claude Code), 2026-12-28.

/// Whether `line` is `quoted`, in which `...` stands for anything.
fn fits(line: &str, quoted: &str) -> bool {
    match quoted.split_once("...") {
        Some((before, after)) => line.starts_with(before) && line.ends_with(after) && line.len() >= before.len() + after.len(),
        None => line == quoted,
    }
}

/// Writes the files of the document at `path` (from the root of the repository) into `dir` and runs its commands there;
/// the numbers of files and commands.
fn carry_out(path: &str, dir: &std::path::Path) -> (usize, usize) {
    let text = std::fs::read_to_string(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).join(path)).unwrap().replace("\r\n", "\n");
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    // the small network the documentation has the reader copy
    std::fs::copy(concat!(env!("CARGO_MANIFEST_DIR"), "/../split-actor/models/test-67-48-48-8.dynm"), dir.join("policy.dynm")).unwrap();
    let (mut files, mut commands) = (0, 0);
    // every second piece between the fences is a block: its first line says what it is
    for block in text.split("\n```").skip(1).step_by(2) {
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
                assert!(printed.len() == quoted.len() && printed.iter().zip(&quoted).all(|(p, q)| fits(p, q)), "dyne {line} prints\n{}\nand {path} quotes\n{}", printed.join("\n"), quoted.join("\n"));
                commands += 1;
            }
        }
    }
    (files, commands)
}

/// A folder of this test's own.
fn folder(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("dyne-{name}-{}", std::process::id()))
}

#[test]
fn the_guides_commands_print_what_it_quotes() {
    let dir = folder("guide");
    assert_eq!(carry_out("docs/en/split-with-dyne.md", &dir), (4, 5), "files and commands of the guide");
    for name in ["plan.json", "parts", "resource.yaml", "graph.dcg", "problem.toml", "device.yaml"] {
        assert!(dir.join("out").join(name).exists(), "{name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_example_of_the_readme_prints_what_it_quotes_in_both_languages() {
    for (name, path) in [("readme", "README.md"), ("readme-ja", "README.ja.md")] {
        let dir = folder(name);
        assert_eq!(carry_out(path, &dir), (2, 2), "files and commands of {path}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn the_commands_of_the_documentation_site_print_what_it_quotes_in_both_languages() {
    std::thread::scope(|threads| {
        for (page, counts) in [("quickstart", (4, 3)), ("modes", (6, 29))] {
            for language in ["", ".ja"] {
                threads.spawn(move || {
                    let dir = folder(&format!("{page}{language}"));
                    assert_eq!(carry_out(&format!("docs-site/{page}{language}.md"), &dir), counts, "files and commands of {page}{language}");
                    std::fs::remove_dir_all(&dir).unwrap();
                });
            }
        }
    });
}
