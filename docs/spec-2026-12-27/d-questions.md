# Area D: open questions

Written by an AI assistant (Claude Code), 2026-12-27. Part of #561; agent C assembles `docs/OPEN_QUESTIONS.md` from
this file. Each item says what was done in the meantime.

1. **The exact-mode objective prefers very uneven splits when communication dominates.** `T` is the largest, over the
   devices, of compute + transfer + latency. With `parts = all`, a fast device, a small grid and a network latency of
   milliseconds, the smallest `T` is reached by leaving nearly everything on one device and one unit on each other
   device (fewer bytes, the same latency, slightly more compute). Example: heat on 16 by 16 points, two
   microcontrollers of the default class on a wireless network: 255 units and 1 unit. This is what REQ-SP-7 states,
   and it is what the matcher returns. Is it intended? Alternatives: (a) keep it; (b) `parts = all` also asks for
   compute in proportion to the devices' speeds within a stated margin; (c) add the other devices' times as a
   further tie-break only (changes nothing here, because `T` itself differs). *Done meanwhile: (a).*
2. **`interfaces[].bytes` and `networks[].load_bps`.** The example in section 8 has one variable, `bytes: 4`,
   `direction: both`, 1000 exchanges per second and `load_bps: 32000`, which is one direction. With values going both
   ways the network carries 64000. *Done meanwhile:* `bytes` is one exchange in one direction (the larger),
   `exchange.bytes_a_to_b` and `exchange.bytes_b_to_a` are added, and `load_bps` counts both directions.
3. **Flux interfaces at run time (REQ-SP-3).** With one shared flux per face computed by the owner, the owner needs
   the other side's values and sends the fluxes back: the traffic is values one way and fluxes the other. Dyne's
   built-in solvers exchange values both ways and compute the same face term on each side from the same two numbers,
   which is what today's bit-exact reference results rest on. *Done meanwhile:* the plan records the shared flux, its
   owner and the faces; `exec::run_flux` runs a solver written in flux form that way; the built-in solvers are
   unchanged. Should they be rewritten in flux form, with new reference results? And should a flux interface's
   `bytes` then be the flux-form traffic?
4. **Keys the instructions leave open.** `per_step` for an iterative field
   (`{"kind":"until_converged","tolerance","max_exchanges"}`); `order` entries (`{"first","then"}` with field
   numbers); `global` (`kind`, `device`, `fields`, `summary_per_part`, `summary_dimension`, `correction_per_part`,
   `period_steps`, `per_step`, `bytes_per_part`, `links`); `evidence` (a list of `{"name","value"}`);
   `alternatives` (`{"candidate","reason"}`); `guarantees.stability.evidence` (the same list form);
   `guarantees.equivalence` with a global component (`{"kind":"tolerance","value"}`); where the generated device map
   of `--nodes` is recorded (`analysis.notes`); `parts[].artifact` (a JSON description of the part,
   `parts/part-0000.json`, since no per-part WASM is generated yet). *Done meanwhile: as listed.*
5. **`E_INFEASIBLE_BANDWIDTH` in exact mode.** REQ-MAP-7 forbids more traffic on a wireless network than its
   effective bandwidth. In exact mode the devices wait for each other, so a step simply takes longer; the rate
   `rate_hz` is only met in real-time mode. A room-sized heat grid at 1000 steps per second on one 1.6 Mbit/s network
   is refused today. *Done meanwhile:* the rule is applied as written, in both modes.
6. **Equivalence with a global component.** INV-2 asks for bit-exact results in exact mode. A two-level iteration
   with a coarse correction is another iteration than the single-device one; it reaches the same solution within the
   tolerance. *Done meanwhile:* the plan states `tolerance` when a global component is placed.
7. **Fewer separable groups of units than devices with `parts = all`** stops with `E_BAD_INPUT` (place
   `settings.parts`). The instructions name no code for it.
8. **Positions.** The matcher uses unit positions only to order units along the axes; device positions and zones
   (REQ-MAP-4) are not used yet.
