# Area A (the device map): open questions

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

**A-7. `--devices` already means a number.** `dyne-split-run --devices N` and `dyne-split-plan --devices N` took
a count; section 15.1 gives `dyne partition --devices device.yaml` a file. For today (the coordinating agent's
decision): the existing commands keep `--devices`; a whole number is the shorthand that generates a device map,
anything else is the path of a `device.yaml`. A file whose name is only digits can therefore not be given without
a `./` in front. Is this the form to keep when the commands are unified?

**A-8. A device observed as not alive stays in `resource.yaml`.** It keeps its entry (`alive: false`) and takes
no part in any path. REQ-HEAL-8 reads that way to me; noted because it decides what "the same bytes as a split of
the changed device map from the start" (REQ-HEAL-5) compares: a `resource.yaml` with a stopped device differs
from one made from a `device.yaml` without that device (the entry, and the revision).

**A-9. Devices with no way between them.** A device map whose devices do not all reach each other is read
without error; `E_TOPOLOGY_DISCONNECTED` is raised when a split needs two such devices (`require_connected`), as
REQ-MAP-2 words it ("when the split does not fit in one connected component"). Should the device map itself be
refused instead?

**A-10. `dyne-split-plan` without any number of devices.** `dyne-split-plan --split best` without `--devices` used
4 equal devices, and the regression check calls it that way. REQ-MAP-1 reads as "stop with `E_NO_DEVICE_MAP`";
section 0.2 forbids breaking existing behaviour. The code keeps the 4 devices and writes the generated
`device.yaml` to the output directory. Likewise the default `--split greedy:4`. Should these stop instead (the
regression check's invocations would then name `--devices 4`)?

**A-11. The matched split is not yet the default everywhere.** In `dyne-split-run`, the split matched against
the device map is the default when `--devices` is a `device.yaml`; `rows`, `layers`, `greedy`, `multilevel` (and
`all`, those four) stay available by name as baselines. With the shorthand `--devices N` the default is still `all`,
because these compare that output:

- `crates/dyne-split/examples/dyne_split_run.txt` (the whole output of `--devices 3`, compared byte for byte by
  step 80 of `scripts/ci-check.sh`);
- step 80 of `scripts/ci-check.sh` itself, which also counts exactly 4 lines ending in `bit for bit: yes` from
  `scripts/dyne_split_onnx.py --devices 2`;
- `scripts/dyne_split_onnx.py`, whose `--split` choices and default (`all`) mirror the tool's.

Making the matched split the default for the shorthand too means changing those three. They were left as they are
(section 0.2: no existing check is changed). `dyne-split-plan` has `--split match` by name; its default is still `greedy:4`. Should the three be updated so that the default is the matched split
in every case?

**A-12. The shorthand's two sets of figures.** For `dyne-split-run --devices N`, the generated device map says
class `cpu` (4 GiB, 1e10 operations per second, a 100 Mbit/s cable), while the printed cost model keeps the tool's
old placeholders (16 KiB, 1e7 operations per second, 1 MB/s) so that its output is unchanged. With `--split match`
the matcher uses the device map and the printed line the placeholders; the line can then report a memory limit as
broken that the matcher never had. Which figures should the shorthand stand for?

**A-13. Initial values of a problem file.** The format of section 15.2 has no initial values, and a run needs
some. `dyne-split-run --problem` starts from 1 in the central third of the grid and 0 elsewhere (at rest for the
wave equation), and prints that. With a `fixed` boundary the value outside the grid is 0. Where should initial
values and the fixed boundary's value come from?

**A-14. Solvers a problem file can name but `dyne-split-run` cannot run.** `vibration` and `lbm` have templates
(a plan can be made) but no arithmetic in dyne-split (the airflow's is in dyne-native, the vibration field's in
vib-core). `--problem` stops with `E_MODE_UNSUPPORTED` for them unless `--plan-only yes` is given. The same holds
for coefficients per place and solid cells.
