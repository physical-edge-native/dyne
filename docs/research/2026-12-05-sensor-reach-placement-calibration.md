# Sensor reach, device placement and angle calibration: notes for #200 and #153

Written by an AI assistant (Claude Code) in a scheduled night run on 2026-12-05, from web searches and the repository.
These are working notes, not checked against the full datasheets. Statements marked *(snippet)* come only from search
results and should be checked in the full text before they are used in any public text.

## Why

- #275 (placement planner for #200, step 1) shows that in the simulated sensor, 3–4 well-placed devices cover 96–99 % of
  the 2026-11-21 room. The hardware run with six devices recovered 83 %. So the gap is likely not geometry but the
  sensor: its useful reach, its behaviour at grazing angles, and its angle errors.
- The planner has `--max-range` and `--max-incidence-deg` (defaults 4 m and 90° = no limit). These notes collect what is
  known about realistic values, and how to measure them on a hardware day.
- #274 (angle calibration for #153, step 2) assumes the calibration target is known exactly. The notes list what prior
  work says about calibrating a 2D range sensor against planes.

## 1. The distance sensor (VL53L5CX)

| Quantity | What the sources say | Used in dyne-sim2d now |
|---|---|---|
| Maximum distance | "up to 400 cm" in the datasheet summary *(snippet)*; an ST slide deck gives 400 cm in the dark but 170 cm under ambient light *(snippet)*; an ST flyer gives 3.5 m in 8×8 mode at 15 Hz and 4 m in 4×4 mode at 60 Hz *(snippet)* | `--max-range 4.0` |
| Field of view | 63–65° diagonal; a 45° × 45° square *(snippet, sources differ by 2°)* | `--fov-deg 45` |
| Zones | 4×4 or 8×8; 8×8 at up to 15 Hz | `--zones 8` (one row) |
| Reflectance | "largely independent of target colour and reflectance" *(snippet)*; no curve found | not modelled |
| Incidence angle | no derating data found in the search results | not modelled |

What follows for the planner (level 0 reading):
- The default `--max-range 4` matches the dark-room figure. A room lit by daylight could be nearer 1.7 m. With
  `--max-range 2 --max-incidence-deg 60`, the planner needs 4 devices for full coverage of the measured room and 9 for
  third views (#275), against 2 and 5 with the defaults. **The device count recommended for #200 depends mostly on this
  one number**, so it should be measured, not taken from the datasheet.
- The datasheet's detection-range section (DS13754, the full PDF on ST's product page) should hold the curves by
  reflectance and ambient light. It was not read here.

### How to measure it on the hardware day (a proposal for #200 step 2, ~20 min)

The public records of the 2026-11-21 run (`measured/2026-11-21-siteA-shape/`) hold the computed shape over time
(`frames/*/shape.csv`) and the devices' status messages (`run3/events.jsonl`), but not each zone's distance and status,
so the effective reach cannot be estimated from them after the fact (checked on 2026-12-05). Two ways to get it:
- On the hardware day, record the raw zone frames as well (distance and status per zone, with the step),
  then bin the share of valid zones by the expected distance and incidence angle from the measured room and the device
  poses. This is analysis on a PC after the run.
- Or a short sweep (one device, a wall at 1, 2, 3 and 3.5 m, at 0°, 30° and 60° to the wall, about 20 minutes) in the
  lighting of the room.

## 2. Device placement

- The planner's problem (choose N sensor positions from a finite grid to cover as many surface points as possible) is
  *maximum coverage*. For it, greedy choice is within a factor 1 − 1/e of the best for the same N. That is the standard
  result for maximising a monotone submodular function under a cardinality constraint (Nemhauser, Wolsey and Fisher,
  1978). This is textbook material and was not re-checked here.
- The related problem of covering *everything* with the fewest sensors is the art gallery problem, which is APX-hard in
  general. With candidates restricted to a finite set (a grid, as in #275), greedy set cover gives an O(log n)
  approximation *(snippet: [Optimally guarding perimeters and regions with mobile range sensors](https://arxiv.org/pdf/2002.08477.pdf))*.
- Coverage from several angles (seeing a surface from more than one direction) has its own approximation results
  *(snippet: [CCCG 2016](https://www.cs.umd.edu/~samir/grant/CCCG2016.pdf))*. "Seen twice" in #275 is a simple
  stand-in; an angle-diversity term could be added if hardware shows that second views from the same side do not help.
- Multiple coverage as a design goal: [Optimizing Sensor Network Design for Multiple Coverage](https://arxiv.org/html/2405.09096v2)
  *(snippet)*.

## 3. Angle calibration against planes

- Calibrating a 2D range sensor against planar surfaces in an ordinary room, without a marker, is an established
  approach: [2D lidar to kinematic chain calibration using planar features of indoor scenes](https://doi.org/10.1108/ir-09-2019-0201)
  *(snippet)*. #274 is the simplest case: one rotation offset per device, known position, known walls.
- Methods that use several planes note that accuracy depends on the planes being truly orthogonal *(snippet:
  [2D laser–camera calibration, ICRA 2013](https://www-users.cse.umn.edu/~stergios/papers/ICRA_2013_2D_Laser_Camera_Calibration_Chao.pdf))*.
  The same applies to #274: if the room's corners are not square, or the wall positions are mis-measured, the offset
  absorbs the error. The next simulator step for #153 (a "believed" target that differs from the true one) would show
  how large that bias is.
- A dual-lidar method using three planes of a wall corner reports about 0.037 rad (2.1°) rotation error before
  refinement *(snippet: [A Novel Dual-Lidar Calibration Algorithm Using Planar Surfaces](https://arxiv.org/pdf/1904.12116))*.
  That is a different setting, but it suggests that sub-degree accuracy needs care with the target.
- Observability: with one wall in view, a rotation offset and a position error along the wall cannot be fully separated.
  #274 fixes the position (placed by tape measure) and estimates only the rotation. Each device sees two to three walls
  in the measured room, which helps.

## Suggested next steps (for the coordinator to order; none started)

1. Under #200 step 2 (hands-on): record the zone frames on the hardware day, or run the short wall sweep, and estimate
   the effective reach and incidence limit; then re-run the planner with them before placing the devices.
2. Under #153: the "believed versus true target" simulator check (tape-measure error of a few centimetres).
3. Before any public text: read the full VL53L5CX datasheet (DS13754) for the range-by-reflectance and ambient-light
   curves, and replace the *(snippet)* entries above.

## Sources

- [VL53L5CX datasheet (SparkFun mirror)](https://cdn.sparkfun.com/assets/6/e/3/0/6/vl53l5cx-datasheet.pdf)
- [ST VL53L5CX product page](https://www.st.com/en/imaging-and-photonics-solutions/vl53l5cx.html)
- [ST time-of-flight sensor presentation, October 2023](https://st.com/resource/en/application_presentation/oct24th-2023-latest-time-of-flight-sensor-solutions-and-applications.pdf)
- [ST VL53L5CX flyer](https://www.st.com/resource/zh/flyer/vl53l5cx_flyer.pdf)
- [UM2884, VL53L5CX ultra lite driver user manual](https://st.com/resource/en/user_manual/um2884-a-guide-to-using-the-vl53l5cx-multizone-timeofflight-ranging-sensor-with-a-wide-field-of-view-ultra-lite-driver-uld-stmicroelectronics.pdf)
- [Optimally guarding perimeters and regions with mobile range sensors](https://arxiv.org/pdf/2002.08477.pdf)
- [CCCG 2016, angular coverage with sensors](https://www.cs.umd.edu/~samir/grant/CCCG2016.pdf)
- [Optimizing Sensor Network Design for Multiple Coverage](https://arxiv.org/html/2405.09096v2)
- [2D lidar to kinematic chain calibration using planar features of indoor scenes](https://doi.org/10.1108/ir-09-2019-0201)
- [2D laser–camera calibration, ICRA 2013](https://www-users.cse.umn.edu/~stergios/papers/ICRA_2013_2D_Laser_Camera_Calibration_Chao.pdf)
- [A Novel Dual-Lidar Calibration Algorithm Using Planar Surfaces](https://arxiv.org/pdf/1904.12116)
