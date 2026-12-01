# What Dyne lacks for security, and when each item becomes necessary

Research note for GitHub issue #230. Written by an AI assistant (Claude Code) on 2026-12-01 in a scheduled run.

**Scope.** On 2026-12-01 the maintainer narrowed #230 (option A of pena-meta#39) to two items:
- finish the malformed-input tests;
- write this short note.

The note is input to the single organisation-wide table in pena-meta#39; there is no separate threat-model document. It lists gaps at the level that `SECURITY.md` already states publicly, and deliberately gives no attack recipes. Concrete vulnerabilities go to private vulnerability reporting (`SECURITY.md`).

**Starting point (public, `SECURITY.md`).** Dyne is a research prototype:
- the network protocol has no authentication or encryption;
- the firmware accepts configuration from any host on the same network;
- it is meant only for isolated test networks.

Nothing in this note changes that statement. The note claims no comparison with other designs.

## Already done

| Item | Where |
|---|---|
| Decoders reject malformed input instead of crashing or reading out of bounds: wire format v2 (Rust and the firmware's C), `.dynm` model files, batch and training row counts | #231 (Rust wire decoder), #232 (merged), #233 (C decoder); fixed-seed malformed-input tests in `scripts/ci-check.sh` |
| A solver runs inside a WebAssembly sandbox: it can touch only its own memory and the functions the host grants | `docs-site/concepts.md` §3 |
| Wi-Fi credentials are kept out of the repository (`node-esp32/sdkconfig.local` is not tracked) | `CLAUDE.md`, the hardware guide |
| Main branch protection; CodeQL runs on every pull request | pena-meta `contracts.md` (organisation settings); the checks of each pull request |

## Gaps, and when each becomes necessary

"Trigger" is the first situation in which leaving the gap open would be unreasonable. "Cost" uses the sizes of #205: S = 1–2 days, M = 3–5 days, L = 1–2 weeks, as an estimate (*guess*) for the cloud side only. "Contract" says whether the change touches a pena-meta contract (wire format, solver interface, `.dynm`). Such a change is proposed in pena-meta first.

| # | Gap | Trigger | Cost (guess) | Contract | Related |
|---|---|---|---|---|---|
| 1 | **Configuration and control commands are not authenticated.** The MQTT broker accepts any client, and the devices act on any command on their topics. | Devices on a network that also carries hosts the operator does not control, for example a demonstration on a venue's Wi-Fi rather than a dedicated access point. | S–M: broker user names and passwords, then TLS to the broker; ESP-IDF's MQTT client supports both. | No (transport only). | #230; event at the end of December 2026 |
| 2 | **Border messages between devices are not authenticated** (wire format v2 has no sequence number, CRC or tag; the envelope adds a CRC against corruption, not against forgery). | Devices of different owners sharing one space, the architecture's long-term case. Also needed before gap 1 alone is enough, if untrusted hosts share the network. | M–L: a message authentication code in the outer envelope with a per-run key, plus key distribution. | Yes (envelope; proposed in pena-meta first). | #78 |
| 3 | **Solver modules and firmware sent over the air are not signed.** The device trusts whoever sends the update command (see gap 1). | Updates sent from anything other than the operator's own PC, or devices left where others can reach the network. | M: signatures checked on the device before loading; ESP-IDF offers secure boot and signed application images for the firmware. | Yes for solver modules (deployment format); no for firmware. | #78 |
| 4 | **Values received from neighbours are not checked for plausibility.** The guarantees (bit-exact results, error bounds) assume honest devices. | Same as gap 2. With authentication alone, a faulty but authenticated device can still send wrong values. | L, research: bounds from the physics (for example a maximum principle or an energy bound) and what the guarantees become with a dishonest device. | Possibly (solver interface). | #78 |
| 5 | **Secrets on the device are stored unencrypted in flash** (Wi-Fi settings, and keys once gaps 1–3 add them). | Devices left unattended where others can handle them, or keys from gaps 1–3 that protect more than one room. | S–M: ESP-IDF flash encryption, plus the procedure to provision devices with it. | No. | — |
| 6 | **The PC tools read device data without a stated trust boundary.** `scripts/` parse MQTT messages and records from devices. | Same as gap 1: only matters once untrusted hosts can publish. | S: treat device data as untrusted input, with the same kind of malformed-input tests as #231–#233 for the parsers that run unattended. | No. | #230 |
| 7 | **A PC joining temporarily to forecast is not authenticated.** It would receive the assimilated field state, and hand results back. | When the forecast hand-over (#55) is implemented beyond the simulator. | M: shares the mechanism of gap 2. | Yes (same as gap 2). | #55 |
| 8 | **Dependencies are not audited in CI** (`cargo audit` or `cargo deny`, and a Python audit). | Before a public release that others are invited to deploy, for example the JOSS submission planned after mid-May 2027. Not now, by the maintainer's decision of 2026-12-01. | S. | No. | #230 |

## Order, if the triggers arrive together (*guess*)

1. **Gap 1 first.** It is the cheapest, needs no contract change, and also closes the easiest path to gaps 3 and 6. A dedicated access point for demonstrations is a cheaper stopgap with the same effect.
2. **Gap 5 with gap 1**, because the broker password then sits in flash.
3. **Gaps 2, 3 and 7 together.** They share key distribution and need one pena-meta proposal, best made once #78 has a design record.
4. **Gap 4 as research**, after gap 2.
5. **Gap 8** before the public release.

## Open questions for the table in pena-meta#39

- **Demonstration networks.** Will December's event use a dedicated access point? If so, gap 1 stays outside the 2027-02-21 plan; if not, it becomes the one security item inside it.
- **Wording.** Does the table record gaps 2–4 as "research" (the architecture's open question) rather than "missing feature"? That is closer to how `docs-site/status.md` frames the guarantees.
