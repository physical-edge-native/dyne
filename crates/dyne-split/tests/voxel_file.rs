//! A room's shape read from a voxel file named by the problem file (issue #561).
//!
//! Written by an AI assistant (Claude Code), 2026-12-27.

use dyne_split::dcg;
use dyne_split::problem_file::{parse, read_file};
use dyne_split::sha256::sha256_hex;

/// An 8 x 6 room: a wall across at x = 4 with an opening (a door) at y = 2 and 3.
fn room() -> Vec<u8> {
    let (nx, ny) = (8usize, 6usize);
    let mut cells = vec![0u8; nx * ny];
    for y in 0..ny {
        cells[4 + nx * y] = if y == 2 || y == 3 { 2 } else { 1 };
    }
    cells
}

fn problem(file: &str, sha256: &str) -> String {
    format!(
        "[problem]\nkind = \"heat\"\ngrid = [8, 6]\nspacing = 0.05\ndt = 0.001\nsteps = 10\n\n[coefficients]\nalpha = 0.5\n\n[geometry]\nkind = \"voxel_file\"\nfile = \"{file}\"\nsha256 = \"{sha256}\"\n"
    )
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("dyne-voxel-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn the_shape_of_a_voxel_file_is_the_shape_given_in_code() {
    let dir = scratch("ok");
    let cells = room();
    std::fs::write(dir.join("room.vox"), &cells).unwrap();
    std::fs::write(dir.join("problem.toml"), problem("room.vox", &sha256_hex(&cells))).unwrap();
    // the path in the problem file is relative to the problem file
    let from_file = read_file(&dir.join("problem.toml")).unwrap();
    assert_eq!(from_file.instance.voxel_sha256.as_deref(), Some(sha256_hex(&cells).as_str()));
    let solid = from_file.instance.solid.clone().unwrap();
    // cell (x, y) is at x + nx * y; the wall is solid, the opening and the rooms are not
    assert!(solid[4] && solid[4 + 8 * 5] && !solid[4 + 8 * 2] && !solid[4 + 8 * 3] && !solid[0]);
    assert_eq!(solid.iter().filter(|&&s| s).count(), 4);

    // the same shape written in code: the same coupling graph, bit for bit
    let mut in_code = parse(&problem("room.vox", &sha256_hex(&cells)).replace("kind = \"voxel_file\"\nfile = \"room.vox\"\n", "kind = \"box\"\n").replace(&format!("sha256 = \"{}\"\n", sha256_hex(&cells)), "")).unwrap();
    in_code.instance.solid = Some(solid.clone());
    let (a, b) = (from_file.graph().unwrap(), in_code.graph().unwrap());
    assert_eq!(dcg::sha256_hex(&a.graph), dcg::sha256_hex(&b.graph));
    // the wall takes couplings away: fewer than in the empty box
    let empty = parse(&problem("x", &sha256_hex(&cells)).replace("kind = \"voxel_file\"\nfile = \"x\"\n", "kind = \"box\"\n").replace(&format!("sha256 = \"{}\"\n", sha256_hex(&cells)), "")).unwrap();
    assert!(a.graph.couplings().len() < empty.graph().unwrap().graph.couplings().len());
    // the instance's hash follows the file: with the file's hash it differs from the shape given in code
    assert_ne!(a.instance_sha256, b.instance_sha256);
    // and it follows the file's content: the opening closed is another file, another hash, another graph
    let mut closed = cells.clone();
    closed[4 + 8 * 2] = 1;
    closed[4 + 8 * 3] = 1;
    std::fs::write(dir.join("closed.vox"), &closed).unwrap();
    std::fs::write(dir.join("closed.toml"), problem("closed.vox", &sha256_hex(&closed))).unwrap();
    let c = read_file(&dir.join("closed.toml")).unwrap().graph().unwrap();
    assert_ne!(c.instance_sha256, a.instance_sha256);
    assert_ne!(dcg::sha256_hex(&c.graph), dcg::sha256_hex(&a.graph));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_voxel_file_that_does_not_fit_stops() {
    let dir = scratch("bad");
    let cells = room();
    let hash = sha256_hex(&cells);
    let try_with = |bytes: &[u8], stated: &str| {
        std::fs::write(dir.join("room.vox"), bytes).unwrap();
        std::fs::write(dir.join("problem.toml"), problem("room.vox", stated)).unwrap();
        read_file(&dir.join("problem.toml")).map(|_| ()).map_err(|e| e.reason)
    };
    assert!(try_with(&cells, &hash).is_ok());
    // one byte short, a value that is not a cell, another hash than stated, a missing file
    assert!(try_with(&cells[1..], &sha256_hex(&cells[1..])).unwrap_err().contains("47 bytes"));
    let mut odd = cells.clone();
    odd[3] = 7;
    assert!(try_with(&odd, &sha256_hex(&odd)).unwrap_err().contains("byte 3"));
    assert!(try_with(&cells, &sha256_hex(b"other")).unwrap_err().contains("SHA-256"));
    std::fs::write(dir.join("gone.toml"), problem("gone.vox", &hash)).unwrap();
    assert!(read_file(&dir.join("gone.toml")).unwrap_err().reason.contains("cannot read the voxel file"));
    // the problem file itself: both keys are needed, and they belong to the kind
    assert!(parse(&problem("room.vox", &hash).replace(&format!("sha256 = \"{hash}\"\n"), "")).is_err());
    assert!(parse(&problem("room.vox", "ABC")).is_err());
    assert!(parse(&problem("room.vox", &hash).replace("voxel_file", "box")).is_err());
    // parsed without loading the file, the problem has no graph yet
    let mut p = parse(&problem("room.vox", &hash)).unwrap();
    assert!(p.graph().is_err());
    p.apply_voxels(&cells).unwrap();
    assert!(p.graph().is_ok());
    std::fs::remove_dir_all(&dir).unwrap();
}
