# Brief for all agents (dyne#561, 2026-12-27)

Written by the coordinating agent (an AI assistant, Claude Code).

You are one of four parallel agents reworking physical-edge-native/dyne today (2026-12-27, urgent; the maintainer needs a working state by 21:00 JST). The coordinator (session_01299EmZcXgk1gQSzvZfc84v) assigns the work; report to it with the claude-code-remote send_message tool. Nobody answers questions quickly: decide small things yourself, write them down, keep going.

READ FIRST
1. dyne's CLAUDE.md, and tracking issue dyne#561.
2. The maintainer's instructions: private repository physical-edge-native/dyne-private, file docs/2026-12-27-dyne-split-instructions.md (Japanese, 837 lines, requirement numbers REQ-…). Attach it read-only (add_repo owner physical-edge-native, repo dyne-private, access read) and clone it next to dyne. If attaching fails, tell the coordinator at once and it will send the text. Read all of it; your part is below. Never copy that file, or the private results-report story next to it, into the public repository.
3. The maintainer's test cases (DYNE_TEST_CASES.md, dyne_test_cases.toml) arrive later through the coordinator. Never change the test cases. If you think a test is wrong, stop that item and report; do not edit it.

RULES FOR TODAY (they override the usual flow where they differ)
- Base everything on the integration branch `spec-2026-12-27` (created from main 5371ce5). Your branch: `561-<your area>` as named below. Open ONE pull request from it against `spec-2026-12-27` (not main), body "Part of #561". Push small commits often (at least every 30 minutes) so the others can build on them. The coordinator merges into `spec-2026-12-27`; you then `git fetch` and merge `origin/spec-2026-12-27` into your branch. Nothing goes to main today. Never push to main, never merge yourself.
- Stay inside the files of your area (below). If you must touch a file of another area (for example crates/dyne-split/src/lib.rs to add a `pub mod` line), keep the edit to the few lines needed and say so in the pull request.
- From the instructions, section 0.2: break no existing behaviour (no existing test weakened, removed or disabled); no code that branches on test inputs or hard-codes expected values; do not change public forms (input and output formats, CLI arguments, error codes) from what the instructions say — if you must, stop that item and write the question in docs/OPEN_QUESTIONS.md; prefer existing types and record name mappings in docs/SPEC_MAPPING.md; never approximate silently; deterministic output byte for byte (no HashMap iteration order, no floats in decisions: integers, rationals or fixed point).
- Invariants INV-1 to INV-7 always hold. All split, analysis and assignment logic is Rust.
- docs/STATUS_REPORT.md, docs/SPEC_MAPPING.md and docs/OPEN_QUESTIONS.md are shared: add your part as its own file under docs/spec-2026-12-27/<your area>-{status,mapping,questions}.md; agent C assembles the three shared files from them.
- Run `cargo test -p dyne-split` (and the crates you touch) before each push, and `bash scripts/ci-check.sh` before you call a milestone done. New dependencies: avoid them where a small hand-written parser will do; if you add one, it must build on Linux, macOS and Windows and keep the no_std crates no_std.
- Commit messages in English, with the Co-Authored-By trailer. Public text is English and says it was written by an AI assistant. No secrets, personal information, MAC addresses, prices or company names.
- When a milestone of your area is pushed, send the coordinator a short message: what is in, what is not, what the others can now use. Then continue with the next item without waiting. If you are woken by an hourly check-in message and you are idle, continue from your branch's state.
