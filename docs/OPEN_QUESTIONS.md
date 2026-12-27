# Open questions for the maintainer (issue #561)

Written by an AI assistant (Claude Code), 2026-12-27. Assembled from `docs/spec-2026-12-27/<area>-questions.md`
of the four areas. Each question says what was done in the meantime.

## Errors and ONNX — area C

1. **Key names inside `details`.** Section 16 of the instructions says what each error's `details` contains, not
   the names of the keys. The names chosen are in `docs/SPEC_MAPPING.md`. If the test cases expect other names, the
   constructors in `crates/dyne-split/src/error.rs` are the one place to change. *In the meantime:* the chosen names
   are used.
2. **A node without a name in `E_UNSUPPORTED_OP`.** ONNX allows nodes with an empty name, and exporters produce
   them. *In the meantime:* `first_node` is then the empty string and an added key `first_node_index` gives the
   node's position. Is an added key acceptable, or should the name be replaced by something else (for example the
   node's first output)?
3. **Exit status.** The instructions ask for "non-zero". The new commands use 1; the existing commands use 1 or 2
   for their own plain-text errors and were not changed. Should one value be fixed for all?
4. **Existing plain-text errors.** The existing commands (`dyne-split-run`, `dyne-split-plan`,
   `dyne-split-compare`, the simulators) still report failures as plain text. Converting them is not in today's
   seven points; REQ-ERR-1 says "every failure". *In the meantime:* only the new paths use the JSON form.
5. **The ONNX importer is still Python** apart from the operator check (see `docs/SPEC_MAPPING.md`). Is moving the
   whole importer to Rust wanted before stage 5?
