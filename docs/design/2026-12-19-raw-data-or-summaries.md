# Raw data or summaries: where sending a summary starts to cost fewer bytes and less energy

> **Goal labels retired (2026-12-27, #567).** The goals G1 to G7 of #205 were retired; this work now belongs to stage 2 of the dyne-split rework (#561: sensors, power and traffic records). The text below is unchanged.

- Date: 2026-12-19
- Issues: #503 (this question), part of goal G3 (#205, the effect study); #247 (radio and computation energy on the
  ESP32, measured on 2026-12-23); context #494 and #470
- Status: design, written **before any number**, as #503 requires. The method is level 0 and the hypotheses' thresholds are level 1. The coordinator reviews them; the maintainer can overrule.
- Written by an AI assistant (Claude Code).

## Question

When each device's raw data per step is heavy, does processing on the device and sending only a summary send fewer
bytes, and use less energy, than sending all raw data to a central machine? Two earlier results found the central
set-up sent fewer bytes:
- #494, the airflow table: 512 bytes per step against 690 840;
- #470, the network ladder.

In both, each device's raw data was **one reading**, while the split side exchanged field borders every step. They
are the light end of a range, not the whole answer. This record states how the whole range is computed and what is
expected, before computing it.

## The model (one parameter swept)

**Swept parameter:** R, the raw bytes per device per step. It is swept on a log scale from 8 bytes to 1 MB.

**Per device and per step:**

| Symbol | Meaning |
|---|---|
| R | raw bytes the device's sensors produce (the sweep) |
| S | bytes of the summary the device would send instead; fixed per scene |
| k | operations per raw byte to make the summary; fixed per scene |
| k0 | operations per summary that do not depend on R, such as a small network run once per summary; fixed per scene |
| h_c | radio hops to the central machine: 1 through the access point; one hop is one transmission by the device |
| h_s | radio hops for the summary: h_c when the summary goes to the central machine; the reach graph's hops (#501) when it goes to neighbours |
| e_bit | energy per bit sent by the device's radio (#247) |
| e_op | energy per operation on the device (#247) |

**The two set-ups:**
- (a) **All raw data to the central machine.** Device bytes: R. Device energy: `E_a = e_bit · 8R · h_c`.
- (b) **A summary from each device.** Device bytes: S. Device energy: `E_b = e_bit · 8S · h_s + e_op · (k · R + k0)`.

**Totals** are summed over the scene's devices. The central machine's computation is on mains power. It is reported
as operations, not added to the devices' energy, because no agreed figure exists for a PC's energy per operation (gal's
P and B are not used).

**The crossovers:**
- **In bytes:** at R = S.
- **In energy:** where `E_a = E_b`, which is `R*_E = (8 e_bit S h_s + e_op k0) / (8 e_bit h_c − e_op k)`. This crossover exists
  only when sending a raw byte costs more than summarising it, that is `8 e_bit h_c > e_op k`. Otherwise sending raw
  data always uses less device energy, and that is reported as the result.

**Energy figures:** until #247's measurements of 2026-12-23, e_bit and e_op are **placeholders**, labelled as such on
the figure and in the table. They are replaced by #247's values, with their uncertainty, by 2027-01-24. Every line of
the table also shows bytes, which do not depend on them.

## Scenes (where each sits on the sweep)

1. **The light end, from dyne's own results:**
   - #494, the airflow: R = 8 bytes (one reading). The "summary" side is the split exchanging borders, 690 840 bytes
     per step over 16 devices.
   - #470, the network ladder: R = the input vector's bytes per device. The split side's bytes come from its table.

   These sit as points. They are **not** summaries of raw data: the split side computes the whole model on the
   devices. The figure marks them apart.
2. **phot's room** (phot#85): R, S, k and the summary's estimation error, taken from phot#85's measurements. They are
   supplied through the coordinator; this session cannot read phot.
3. **erg's leg sensors** (no erg code change):
   - raw data: IMU and joint angles at 50 Hz, 200 Hz and 1 kHz;
   - summary: a per-leg state;
   - R and S from erg's firmware design record, supplied through the coordinator;
   - k counted from the summary's operations, once they are written down.

## Hypotheses (thresholds proposed for the coordinator's review)

- **RS-H1, bytes:** for every scene with R > S, the summary sends fewer bytes per device. This holds by construction;
  it is stated so that the figure shows it, not as a finding.
- **RS-H2, energy crossover exists:** with #247's values, `8 e_bit h_c > e_op k` for phot's room and for erg's scene.
  Summarising a byte then costs less than sending it, so R*_E exists for both.
- **RS-H3, placement:** #494 and #470 lie below R*_E, where raw data to the central machine uses less device energy.
  erg's 1 kHz scene lies above it.
- **RS-H4, phot's room:** the summary uses less total device energy than raw data, at phot#85's measured R.

Each is reported as held or refuted, as it comes out. Which set-up is better is not a pass condition.

## Accuracy

What the summary loses is reported as the error of what the central machine knows against the true values:
- for phot's room, from phot#85;
- for erg's scene, stated as **not measured**, unless gal's measures give it;
- for #494 and #470, it is zero: the split computes the same bits.

## Pass conditions

1. This record is merged before any figure.
2. A dyne example computes the sweep and the scenes from the model above. A CI step pins its table, first with the
   placeholder energy and then with #247's values.
3. The analytic crossovers equal the sweep's, within one sweep step.
4. One figure: bytes and device energy against R, with both set-ups, the crossovers marked, #494 and #470 at their
   places, and the placeholder status shown while it holds.
5. Every hypothesis is reported as held or refuted.

## Alternatives considered

- **Measuring each scene on hardware.** Only #247 is measured, on 2026-12-23; no equipment is added in December and
  January. The model turns that one measurement into every scene.
- **Adding the central machine's energy.** It needs a PC energy per operation that nobody has agreed. It is left out
  and reported as operations.
- **Using gal's E only.** gal's E is defined for the ESP32. That is what e_bit and e_op are, so the model uses gal's E
  for the devices.

## Inputs still needed (through the coordinator)

- From phot#85: R, S, k and the estimation error, per device per step, for the room scene.
- From erg's firmware design record: the leg sensors' bytes per sample and rates, and the per-leg summary's bytes.
- From #247 (2026-12-23): e_bit and e_op, with their uncertainty.
