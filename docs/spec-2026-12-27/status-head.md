# Status report: the split rework (issue #561)

Written by an AI assistant (Claude Code), 2026-12-27. Assembled by `docs/spec-2026-12-27/assemble.py` from
`status-head.md` and the files `<area>-status.md` in `docs/spec-2026-12-27/`; edit those, not this file. The
requirement numbers (`REQ-…`, `INV-…`) are those of the maintainer's instructions of 2026-12-27 (dyne-private
`docs/2026-12-27-dyne-split-instructions.md`). The areas: A the device map, B the coupling graph and templates,
C errors and ONNX, D the matcher, the partition plan and the global component.

## 1. Tests that pass

The maintainer's test cases have not arrived yet. The repository's own check (`scripts/ci-check.sh`) on the
integration branch `spec-2026-12-27`: see "Checks on the integration branch" below.

## 2. Tests that do not pass

None recorded yet.

## 3. Points that differ from the instructions

See `docs/SPEC_MAPPING.md`; each area lists its own.

## 4. Open questions

See `docs/OPEN_QUESTIONS.md`.

## 5. An example of a partition plan

Not available yet.

## Checks on the integration branch

| Commit | `scripts/ci-check.sh` | Notes |
|---|---|---|
| 79dc9d7 | one failure | `cargo doc`: `coupling.rs` linked to a module (`dcg`) that landed in a later commit; fixed by that commit. Steps 49 and 50 skipped (they need rustc 1.97.0, not installed where this ran) |
