# Open questions for the maintainer (issue #561)

Written by an AI assistant (Claude Code), 2026-12-27. Assembled by `docs/spec-2026-12-27/assemble.py` from the files `<area>-questions.md` in `docs/spec-2026-12-27/`; edit those, not this file. Each question says what was done in the meantime.

## Area A (the device map): open questions

Written by an AI assistant (Claude Code), 2026-12-27. Part of #561; agent C assembles `docs/OPEN_QUESTIONS.md`
from this file. Each question says what the code does now, so that work did not stop.

**A-1. The defaults per class of device.** Section 7.2 leaves `flops`, `memory_bytes`, `fpu` and `numeric` per
`class` to the mapping document. The code uses gpu 1e12 / 8 GiB / fpu / `f32`; cpu 1e10 / 4 GiB / fpu / `f64`;
mcu 2e7 / 256 KiB / no fpu / `q15.16` (the last from the example in section 7.2). These are round figures, not
measurements. Which values should they be? In particular: should a blank `mcu` be without a floating-point unit?
REQ-MAP-3 then asks for fixed-point output for every microcontroller whose `fpu` is blank, while Dyne's boards
today run the 64-bit solvers in software and match a PC bit for bit.

**A-2. `numeric: f64`.** Section 7.2 lists `f32`, `f16` and fixed-point formats. Dyne's built-in solvers compute
in 64-bit floating point, and that is what the bit-exact checks compare. The code accepts `f64` as well and uses
it as the default of `cpu`. Keep it, or should `f64` be refused?

**A-3. A `device.yaml` without `version`.** Read as version 1. A `version` other than 1 is `E_BAD_INPUT`. Should a
missing `version` be an error instead?

**A-4. Keys that section 7.2 does not list.** `E_BAD_INPUT` ("unknown key"), so that nothing a user writes is
dropped silently. If the test cases' device maps carry other keys, those keys need a meaning first.

**A-5. The order of devices.** The canonical `resource.yaml` orders devices and networks by `id`, so the order in
`device.yaml` changes neither the bytes nor the hash, and with them not the split. If the order in the file
should matter (for example "the first device gets part 0"), the canonical order has to be the file's order
instead.

**A-6. "The path with the shortest transfer time" (section 7.3).** The code takes transfer time without latency
(`size × 8 / effective bandwidth`, summed), as section 6.2 names the two separately, and uses latency only to
decide ties. A path with less bandwidth but much less latency is therefore not chosen. Should the recorded path
minimise transfer time plus latency for some message size instead? The matcher could then need a path per
interface size.

**A-7. `--devices` already means a number.** `dyne-split-run --devices N` and `dyne-split-plan --devices N` take a
count; section 15.1 gives `dyne partition --devices device.yaml` a file. Nothing was changed. When the commands are
unified, should the old commands keep `--devices N` (as the shorthand that generates a device map) and take the
file under another name, or switch?

**A-8. A device observed as not alive stays in `resource.yaml`.** It keeps its entry (`alive: false`) and takes
no part in any path. REQ-HEAL-8 reads that way to me; noted because it decides what "the same bytes as a split of
the changed device map from the start" (REQ-HEAL-5) compares: a `resource.yaml` with a stopped device differs
from one made from a `device.yaml` without that device (the entry, and the revision).

**A-9. Devices with no way between them.** A device map whose devices do not all reach each other is read
without error; `E_TOPOLOGY_DISCONNECTED` is raised when a split needs two such devices (`require_connected`), as
REQ-MAP-2 words it ("when the split does not fit in one connected component"). Should the device map itself be
refused instead?

## Area C (errors and ONNX): open questions

**C-1. Key names inside `details`.** Section 16 of the instructions says what each error's `details` contains, not
the names of the keys. The names chosen are in `docs/SPEC_MAPPING.md`. If the test cases expect other names, the
constructors in `crates/dyne-split/src/error.rs` are the one place to change. *In the meantime:* the chosen names
are used.

**C-2. A node without a name in `E_UNSUPPORTED_OP`.** ONNX allows nodes with an empty name, and exporters produce
them. *In the meantime:* `first_node` is then the empty string and an added key `first_node_index` gives the
node's position. Is an added key acceptable, or should the name be replaced by something else (for example the
node's first output)?

**C-3. Exit status.** The instructions ask for "non-zero". The new commands use 1; the existing commands use 1 or 2
for their own plain-text errors and were not changed. Should one value be fixed for all?

**C-4. Existing plain-text errors.** The existing commands (`dyne-split-run`, `dyne-split-plan`,
`dyne-split-compare`, the simulators) still report failures as plain text. Converting them is not in today's
seven points; REQ-ERR-1 says "every failure". *In the meantime:* only the new paths use the JSON form.

**C-5. The ONNX importer is still Python** apart from the operator check (see `docs/SPEC_MAPPING.md`). Is moving the
whole importer to Rust wanted before stage 5?
