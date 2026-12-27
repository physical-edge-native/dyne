# Mapping from the instructions to the code (issue #561)

Written by an AI assistant (Claude Code), 2026-12-27. Assembled from `docs/spec-2026-12-27/<area>-mapping.md` of
the four areas. It records which existing or new names play the roles named in the maintainer's instructions of
2026-12-27, the choices the instructions leave to the implementation, and the points that differ from them.

## Errors (REQ-ERR-1, REQ-ERR-2) — area C

| In the instructions | In the code |
|---|---|
| The error type "with the same information" | `dyne_split::error::SplitError { code, message, details }` (`crates/dyne-split/src/error.rs`), `SplitResult<T>` |
| The codes of section 16 | `ErrorCode` (24 variants; `as_str()` gives `E_…`), one constructor per code on `SplitError` |
| The warnings `W_…` | `WarningCode`, `Warning` (same JSON form) |
| JSON on standard error, non-zero exit | `SplitError::to_json()`, `report()`, `exit()`; exit status `EXIT_FAILURE` = 1 |
| No partial output | `StagedDir` (a directory of outputs) and `write_file_atomic` (one file) |

Choices made here (the instructions name what `details` contains, not the key names):

| Code | Keys of `details` |
|---|---|
| `E_BAD_INPUT` | `location`, `reason` |
| `E_NO_DEVICE_MAP` | none (`{}`) |
| `E_NO_SENSOR_DEVICE` | `unit`, `sensor` |
| `E_UNSUPPORTED_OP` | `ops`: a list, sorted by `op`, of `{ "op", "count", "first_node", "first_node_index" }` |
| `E_UNSUPPORTED_OPSET` | `version`, `supported`: `{ "min", "max" }` |
| `E_UNSUPPORTED_DTYPE` | `dtype`, `location` |
| `E_DYNAMIC_SHAPE` | `input` |
| `E_CONSTRAINT_TOO_LARGE` | `group`, `required_bytes`, `largest_device_bytes` |
| `E_PINNED_CONFLICT` | `units` (list), `devices` (list) |
| `E_INFEASIBLE_MEMORY` | `required_bytes`, `available_bytes` |
| `E_INFEASIBLE_COMPUTE` | `device`, `required_s`, `deadline_s` |
| `E_INFEASIBLE_LATENCY` | `edge`: `[src, dst]`, `timescale_s`, `latency_s` |
| `E_INFEASIBLE_BANDWIDTH` | `interface`, `network`, `required_bps`, `network_bps` |
| `E_TOPOLOGY_DISCONNECTED` | `components`: a list of lists of device ids |
| `E_GLOBAL_WITHOUT_COARSE` | `field` |
| `E_UNSTABLE` | `condition`, `actual`, `limit` |
| `E_STABILITY_UNVERIFIED` | `reason` |
| `E_RECEPTIVE_FIELD` | `reach`, `required` |
| `E_INTERFACE_MISMATCH` | `expected`, `actual` |
| `E_NO_FALLBACK` | `device`, `reason` |
| `E_MODE_UNSUPPORTED` | `mode`, `reason` |
| `E_PLAN_VERSION` | `version` |
| `E_PLAN_INVALID` | `rule`, `location`, `reason` |
| `E_INFEASIBLE_POWER` | `required_w`, `limit_w` |

- **Canonical JSON of an error.** The top-level keys are always `code`, `message`, `details` in that order; keys
  inside `details` are sorted by bytes; no white space; one line. Quantities that are not whole numbers are strings
  with exact text (for example `"1/4"`), never floating-point numbers.
- **`first_node_index`** is added to what section 16 lists for `E_UNSUPPORTED_OP`: an ONNX node may have no name,
  and then `first_node` is the empty string; the index (the count of nodes before it in the graph) still identifies
  the node.
- **An operator outside the default ONNX domain** is written `domain::Op` and is always unsupported.
- **Exit status.** The instructions ask for a non-zero status; the new commands use 1.
- **`StagedDir::commit` into an existing directory** replaces the entries of the same names one by one and keeps
  the others. Every output is complete before the first one appears, but the replacement of several files is not
  one atomic step. Into a new directory it is one rename.

## ONNX operators (REQ-IN-5, today's part) — area C

| In the instructions | In the code |
|---|---|
| Stop on unsupported operators, listing all of them | `dyne_split::onnx_ops::check_supported`, `Coverage::require_supported` (`crates/dyne-split/src/onnx_ops.rs`) |
| The list of supported operators | `onnx_ops::SUPPORTED_OPS` (Rust; the one that decides) |
| `dyne onnx-coverage <model.onnx>` (REQ-IN-1, not in today's scope) | its core exists as the command `dyne-onnx-ops MODEL.onnx` (one line per operator: name, count, supported or not) |

- **Route chosen (INV-6).** The importer that converts an ONNX file to Dyne's model file is still the Python script
  `scripts/onnx_import.py`. The decision "is every operator supported?" moved to Rust: a reader of the ONNX file's
  node list, written by hand (Protocol Buffers wire format, a few field numbers), with no new dependency. The
  script, run as a command, calls `dyne-onnx-ops` first and passes its JSON and exit status through unchanged;
  `scripts/dyne_split_onnx.py` does the same. The reader seeks past the weights, so its memory does not grow with
  the model.
- **What remains in Python, differing from INV-6.** The conversion itself (folding of input normalisation, layer
  extraction) and its refusals of supported operators in unsupported positions are still Python and still plain
  text with exit status 2. `onnx_import.convert()` called as a library still raises its own error for unsupported
  operators (existing callers and checks depend on it). The script's own operator list is checked against the Rust
  list in `scripts/onnx_unsupported_check.py` (CI step 90). Moving the importer to Rust belongs to stage 5.
- **Changed behaviour of an existing command.** `scripts/onnx_import.py model.onnx` on a model with unsupported
  operators: before, Japanese text and exit status 2; now the JSON line and exit status 1. It also needs the Rust
  tool (built with cargo if missing). The output file is now written under a temporary name and renamed.
