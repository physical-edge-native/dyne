# Locating taps and footsteps from floor vibration: what the literature says, and what it means for #202

- Date: 2026-12-04
- Issue: #202 (vibration field). Related design records: `docs/design/2026-12-03-vibration-field.md`,
  `docs/design/2026-12-04-vibration-firmware.md` (#263).
- Written by an AI assistant (Claude Code) during a scheduled night run, from web search results. The papers below
  were found through their abstracts and repository pages; their full texts were **not** read, so the summaries are
  short and should be checked before they are cited in anything public.

## Question

#202 chose to locate taps from **energy** (an energy-decay fit among neighbouring devices) and to treat **time of
arrival** as secondary, before reading the literature. Does published work on floor-vibration localization support
that choice, and what does it suggest for the hardware run (step 4)?

## What the literature says

1. **Floors are dispersive, which hurts time-of-arrival methods.** A Virginia Tech dissertation on energy-based
   footstep localization (Alajlouni) states that a floor is a dispersive waveguide, so the wave from an impact changes
   shape as it travels and conventional time-of-flight localization becomes inaccurate. A second Virginia Tech
   dissertation (Ambarkutuk) builds parametric models of dispersion, attenuation and material inhomogeneity in floors.
2. **Energy-based localization is an established alternative.** The same dissertation locates footsteps from the
   attenuation of wave energy with distance, which is the principle of `vib-core::locate`.
3. **Time difference of arrival has been used with sparse accelerometers**, in work from Carnegie Mellon (Mirshekari
   et al., IPSN). A later paper by the same group (Mirshekari et al., 2021, *Mechanical Systems and Signal Processing*)
   reports that obstructions change the propagation velocity and can greatly reduce localization accuracy, and
   proposes a method that is insensitive to them.
4. **A framework for occupancy tracking from structural vibration** was published by Poston, Buehrer and Tarazaga
   (*Frontiers in Built Environment*, 2017).
5. **Recent work reports sub-metre accuracy** with distributed accelerometers in realistic buildings (an arXiv preprint
   from 2026), with both physics-based and data-driven approaches.
6. **Energy-decay localization comes from acoustic sensor networks.** Sheng and Hu (IPSN 2003) fit an energy-decay
   model in which acoustic energy falls with the inverse square of distance in free space, using maximum likelihood
   and nonlinear least squares. A 2017 survey (Meng and Xiao) reviews maximum-likelihood, least-squares and weighted
   least-squares methods for this problem.

## What it means for #202

| Point | Consequence |
|---|---|
| Dispersion makes time of arrival unreliable on floors (1, 3) | Supports the record's choice: **energy first, time of arrival only reported**. No change. |
| Energy attenuation is used as the localization principle (2) | Supports `locate`. The simulator membrane has no damping; a real floor has both geometric spreading and material damping. |
| Damping adds an exponential term to geometric spreading | Candidate model for step 4: `E = A · r^(−p) · exp(−2αr)`. With 4–9 devices per fit, fitting both `p` and `α` risks overfitting. **Proposal (level 0, for the step-4 analysis):** fit `p` only (already supported as `Decay::Fitted`) and report how much `α` would change the result, before adding a parameter to the device code. |
| Weighted least squares is the usual refinement (6) | Devices far from the tap have energies near the noise floor, and in the log domain their errors are large. **Proposal:** weight each device by its signal-to-noise ratio in the step-4 analysis on the PC first. Add it to `vib-core` only if it clearly helps; it would change the fit and must be re-checked against the simulator tolerance. |
| Sub-metre accuracy is reported in real buildings (5) | The proposed hardware pass statement in the record (within half the device spacing, about 0.75 m for 1.5 m spacing, at 8 of 10 points) is in the same range as published results. It is still the maintainer's to confirm. |
| Obstructions (furniture, walls) change propagation (3) | Step 4 should record what stands on the floor near the devices, and include at least one tap with an obstruction between tap and devices, reported separately. |

## Open items found while writing this note

- **Sensor noise of the LSM6DSOX.** The search did not find the accelerometer's noise density. The authoritative
  value is in the "Accelerometer characteristics" table of ST's datasheet DS12814. Step 4's still-floor record will
  measure the noise floor directly, which is what the onset threshold uses anyway. The datasheet value should be added
  to the design record's risks section when someone reads it.
- **Floor type.** The literature mostly studies building floors (concrete and wood). The hardware run should note the
  floor's construction, since dispersion and damping depend on it.

## Sources

- Alajlouni, S. *Energy-based Footstep Localization using Floor Vibration Measurements from Accelerometers*, Virginia
  Tech dissertation: https://vtechworks.lib.vt.edu/handle/10919/103466
- Ambarkutuk, M., Virginia Tech dissertation (dispersion and attenuation models for floor localization):
  https://vtechworks.lib.vt.edu/server/api/core/bitstreams/424736df-fedb-4348-ba2f-a6fc5305b0bd/content
- Mirshekari, M. et al., IPSN paper on footstep localization with sparse accelerometers:
  https://www.microsoft.com/en-us/research/wp-content/uploads/2014/10/ipsn_mmirshek.pdf
- Mirshekari, M. et al., 2021, *Mechanical Systems and Signal Processing* (obstruction-invariant localization):
  https://par.nsf.gov/servlets/purl/10251575
- Poston, J. D., Buehrer, R. M., Tarazaga, P. A., 2017, *Frontiers in Built Environment*:
  https://www.frontiersin.org/journals/built-environment/articles/10.3389/fbuil.2017.00065/pdf
- arXiv preprint (2026) on vibration-based footstep localization: https://arxiv.org/pdf/2603.04610.pdf
- Sheng, X., Hu, Y. H., *Energy Based Acoustic Source Localization*, IPSN 2003:
  https://unpaywall.org/10.1007%2F3-540-36978-3_19
- Meng, W., Xiao, W., *Energy-Based Acoustic Source Localization Methods: A Survey*, Sensors, 2017:
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5336128/
- ST, LSM6DSOX product page (datasheet DS12814 linked there): https://st.com/en/product/lsm6dsox
