#!/usr/bin/env bash
# Portable regression check used by CI (Linux / macOS / Windows Git Bash).
# Runs without any hardware: everything goes through the deterministic simulators.
#
#   1. unit tests of the native workspace; wave2d-actor (WebAssembly) is built first, because the
#      dyne-native tests compare the native 2D wave solver with it bit for bit and byte for byte (issue #40)
#      The dyne-native tests also check the convergence order of the native 2D and 3D wave solvers against
#      analytic standing waves (every observed order in [1.9, 2.1]; crates/dyne-native/tests/convergence.rs;
#      run only here, not again as a separate step) (issue #43)
#   2. build the WebAssembly actors (heat1d, heat1d-pinn, heat2d)
#   3. 1D: a 16-node split solution must match the single-node solution bit for bit; with --steps 0 neither
#      side computes a step, so both keep the initial field (issue #138); the per-device solver option --wasm-node,
#      given the same solver, must stay bit-exact too (issue #197); runs of uneven size from dyne-split's weighted
#      runs (--weights, issue #350) match bit for bit, also with message loss
#   4. 2D: several partitions with packet loss / latency / pauses must match bit for bit; a device leaving and
#      rejoining (--leave/--rejoin, issue #142) must match the same blocks run in lockstep with the same steps; in the
#      detection mode (--fail/--return) the schedule a run produces is pinned as well;
#      a ring of waiting nodes (2x2, heavy loss) finishes within a time limit (issue #26); --steps 0
#      computes no step on either side (issue #138); blocks of uneven size from dyne-split's weighted runs
#      (--weights-x/--weights-y, issue #350) match bit for bit too, for heat and waves
#   5. determinism: two runs with the same arguments produce identical output
#   6. firmware host tests, built with the host C compiler: the node id selection of node-esp32, and the
#      step sync replies (a same-step duplicate is answered, so a ring of nodes cannot deadlock; issue #29),
#      the per-face schedule of a device that loses a neighbour and gets it back (issue #143), the
#      cooperative-run log kept on the devices (records, JSON, batches; issue #167), and the C decoder
#      of wire format v2: golden bytes and malformed input (issue #230)
#   7. hardware-input replay: synthetic records (range frames, IMU samples) replay bit for bit;
#      a one-bit change in an input is detected (needs Python 3.8+, standard library only); the PC side of a device
#      leaving and rejoining (scripts/rejoin_announcer.py --self-test, issue #143)
#   8. 1D baseline: all outputs of the 12 regression scenarios match the stored hashes of the
#      reference build byte for byte (scripts/check-baseline12.sh, scripts/baseline12.sha256)
#   9. wave2d on a cluster, rehearsed without hardware: the runbook's PC commands (OTA of the actor, 2D
#      configuration, start, collection of per-node hashes) against fake nodes and an in-process MQTT broker;
#      every node's hash must equal dyne-sim2d's, also with 30% datagram loss; a silent node must produce
#      stall reports (scripts/wave2d_rehearsal.py; Python 3.8+, standard library only; issue #4)
#  10. native 2D wave solver on a PC (crates/dyne-native): a 41x41 grid split 1x1, 2x2, 4x4, 8x8 and 3x5
#      (uneven), one thread per patch: every split must print "PASS (bit-exact)", and the field hash must
#      be the one of the wave scenario of wave2d-actor (18e44331) (issue #38)
#  11. wider borders on the native solvers (k layers exchanged once every k steps, also with edge and
#      corner neighbours): 2D 41x41, even and uneven splits, k = 1, 2, 3, 4, with fixed, zero-gradient
#      and absorbing outer faces: every run must print "PASS (bit-exact)"; a width larger than a patch
#      must be rejected with an error naming the halo width (issue #38)
#  12. native 3D wave solver on a PC: a 25x23x21 grid (100 steps) split 1x1x1, 2x2x2, 3x2x1, 4x4x2 and
#      1x3x5 (uneven), one thread per patch: every split must print "PASS (bit-exact)", and the field hash
#      must be the pinned one (2ca26bb5), the same on every OS; then wider borders as in step 11, k = 1..4,
#      splits 2x2x2, 3x2x1, 4x4x2, 1x3x5, three outer face types: every run "PASS (bit-exact)" (issue #41)
#  13. field export to VTK ImageData (.vti, crates/dyne-export): the native 2D and 3D wave solvers and
#      dyne-sim2d (heat, 2x2 split) write their final field with --vti; dyne-vti reads each file back, and
#      the CRC-32 of the array must equal the hash the run printed (for the wave solvers also the pinned
#      hashes of steps 10 and 12): the field was written and read back bit for bit. The unit tests of
#      dyne-export also cover NaN (with payloads), infinities, -0.0 and subnormal values (issue #57)
#  14. OpenFOAM cases (crates/dyne-export; OpenFOAM itself is not run): the .vti fields of step 13
#      (dyne-sim2d heat 2D, native wave 3D) are written as scalarTransportFoam cases with dyne-foam; reading
#      each case back (every file checked against the others) must give the same cell counts and the same
#      CRC-32 of T as the run. A synthetic OpenFOAM velocity field (crates/dyne-export/tests/fixtures/
#      openfoam-velocity, hand-written in OpenFOAM's layout) is imported onto Dyne's grid: the CRC-32 of each
#      component must be the pinned one, also after writing it to .vti and reading it back (issue #57)
#  15. tutorial solver (examples/decay1d-actor, docs/en/tutorial.md): built as written in the tutorial, it must
#      give "RESULT: PASS (bit-exact)" split over 4 devices, and over 8 devices with 10% loss, delay and one
#      device replaced while running (issue #7)
#      Also (issue #269): the tutorial's step-5 variant with the left border's terms reordered must FAIL, and
#      scripts/field1d_compare.py (the 1D device-vs-simulator comparison) must PASS on a record made from a 4-device
#      simulator run and FAIL when one value of it is changed by one unit in the last place.
#  16. API documentation of the core crates (dyne-wire, dyne-core, dyne-native, dyne-export, dyne-split): cargo doc with
#      warnings as errors, so broken links and undocumented public items fail (issue #7)
#  17. OpenFOAM case with the walls of a room (crates/dyne-export; OpenFOAM itself is not run here): the
#      shape grid solver builds the furnished room of crates/dyne-sim2d/scenes/room6.txt from simulated
#      distance sensors (dyne-sim2d, 2x2 split), and dyne-foam writes a case without the cells inside walls
#      and furniture (patch "walls"). The mesh check without OpenFOAM must pass with one region, and the
#      cell count, wall face count and CRC-32 of T must be the pinned ones; the same shape read from the
#      CSV file must give byte-identical mesh files. The small case of crates/dyne-export/tests/fixtures/
#      foam-walls-4x3 (checked once with OpenFOAM's checkMesh) is compared byte for byte by the unit tests
#      of step 1 (issue #91)
#  18. initial temperature from point sensors (crates/dyne-export/src/sensors.rs, inverse-distance weighting;
#      OpenFOAM not run here): five dummy readings (crates/dyne-export/tests/fixtures/sensors-room6.csv) give
#      the initial T of the walled room of step 17, on the grid of the CSV shape and on the grid of the .vti
#      file; both must give the pinned CRC-32 of T, and T must stay within the range of the readings
#      (20.9 to 23.1) (issue #92)
#  19. room tutorial, simulator part (scripts/tutorial_room.sh --sim-only, docs/en/tutorial-room.md): the shape of
#      the dummy room on 32 simulated devices and the 2D heat model nudged to the 12 dummy thermometer readings
#      (crates/dyne-sim2d/scenes/room6_temp.csv) must both print "PASS (bit-exact)" with the pinned CRC-32
#      (shape phi fb9361d4 d ba49ba95 w fc4d6fa3, temperature b9bf5cb8), and the OpenFOAM case written from the
#      temperature must carry the same CRC-32; OpenFOAM and Isaac Lab are not run (issue #96).
#  20. IMU analysis on a low-rate record (scripts/imu_analyze_check.py): a deterministic synthetic record at
#      12.5 Hz with per-device zero offsets, mounting yaw up to 10 degrees, dropped samples and an empty
#      imu_fused.csv; scripts/imu_analyze.py must pick a 1 s epoch, reduce the static noise by about sqrt(4)
#      on every accelerometer axis once offsets are removed, and estimate a 10-degree tilt within 0.2 degrees.
#      Needs numpy and matplotlib: skipped locally when they are missing, required when REQUIRE_NUMPY=1 (CI)
#      (issue #121).
#  20b. the 2026-11-21 IMU hardware record (measured/2026-11-21-siteA-imu) replayed through the IMU fusion solver,
#      seven devices in a ring, first 120 s (scripts/imu_record_replay.py): the WebAssembly solver and its Python
#      reference agree bit for bit on every output and message, each fused mean equals the one-place mean within 1e-6,
#      and the CRC-32 of outputs 0..21 is pinned (unchanged by the output added in issue #194). Then the same replay with
#      per-device zero offsets removed (CFG_OFFSET_EPOCHS = 10, issue #194): bit-exact against the reference, the
#      device count of every fused window equals the record's, the fused gyroscope mean is near zero, gravity is kept,
#      the fused noise is at least 2x lower than one device's, and the CRC-32 is pinned. Needs numpy and wasmtime:
#      skipped locally when they are missing, required when REQUIRE_ONNX=1 (CI) (issues #158, #194).
#  21. learned-solver path (ONNX -> .dynm -> crates/mlp-actor): unit tests of mlp-core, mlp-actor and
#      mlp-train-actor; their WebAssembly modules (full, and --features small for mlp-actor); then
#      scripts/onnx_check.py: onnxruntime, a same-order reference and the WebAssembly actor agree (tanh and sigmoid
#      models within 1e-14, from libm differences in the last digit); a ReLU-only model must match the reference in
#      every output and give the pinned CRC-32 of its .dynm file and outputs; full and small builds agree bit for
#      bit; truncated files and unsupported operators are rejected. Networks laid out exactly as torch.onnx.export
#      (opset 17, dynamo=False) writes erg's policy (Linear/ReLU, 67->48->48->8; float64 without and with input
#      normalisation (x - mean) / std folded into the first layer, and float32) must match the reference of the
#      folded network in every output, give pinned CRC-32 values, and stay within relative 1e-12 (float64) / 1e-5
#      (float32) of onnxruntime running the unfolded graph; other normalisation forms, single-row Flatten/Reshape,
#      and the rejection of forms that cannot be folded are checked too (issue #201). Needs numpy, onnx, onnxruntime and wasmtime:
#      skipped locally when they are missing, required when REQUIRE_ONNX=1 (CI). The PyTorch steps of
#      scripts/check-onnx.ps1 are not run here (issue #155). Also: the values the ESP32 benchmark firmware must report
#      (bench-c5/tools/bench_ref.py expect), with the committed assets and with the mlp-actor rebuilt from this tree,
#      equal bench-c5/expected.txt, including networks of erg's policy shapes on the full mlp-actor, whose outputs
#      also equal the Python reference bit for bit (bench_ref.py check-ref; issue #156).
#  22. how the room twin grows (issue #157): the shape grid solver with panning distance sensors
#      (crates/dyne-sim2d/scenes/room6_move_pan4h.txt, 2x2 split, 64 steps) with --growth-csv and --snapshot-every;
#      the split solution must be bit-exact, the surfaces covered and the free points without a distance yet must be
#      the pinned values at steps 20, 40 and 64 (195 / 507, 262 / 0, 299 / 0), the last row must equal the final
#      report, and 8 snapshots must be written; their field columns are pinned. With device 3 failing at step 40 the
#      snapshots come from the split run, labelled source=split, equal to the single-node ones up to step 40 (#425).
#      scripts/twin_growth.py draws the figures when matplotlib is there (required when REQUIRE_NUMPY=1, CI).
#  23. error bound when learned regions leave a residual (theory/guarantee/residual_bound.py, issue #159): on the
#      idealised map of mixed classical and learned regions (r = 0.1, 0.3, 0.5; fixed-value and zero-gradient ends;
#      nudging), ||Phi||_inf <= 1 and 200 steps with defects up to delta keep the error under initial error + n·delta,
#      and a constant defect reaches it; then the learned solver (heat1d-pinn-actor) on one and on four devices in
#      dyne-sim, and on two of four devices mixed with the classical solver (--wasm-node; issue #197; the classical
#      devices must match the idealised map up to rounding): its
#      distance from the exact backward-Euler sequence stays under the sum of its one-step defects, and each defect is
#      at most the end deviation plus the grid residual (per device). The same synthetic check in 2D and 3D (theory/guarantee/heat_nd.py,
#      issue #197; r up to 1/4 and 1/6), and a classical grid just above that limit must have ||Phi||_inf > 1.
#      Needs numpy (required when REQUIRE_NUMPY=1, CI).
#  23b. the same kind of bound for the wave equation, in its discrete energy (theory/guarantee/wave_residual_bound.py,
#      issue #329): defects on a block of a 40x40 grid stay under the energy bound for three Courant numbers and both
#      fixed-value and zero-gradient edges; the worst case and the limit are sharp. numpy only.
#  24. cooperative-run log (issue #167): dyne-sim2d --perf-log on a 2x2 heat run with 5 ms latency, 10 ms jitter and
#      10 % loss (300 steps, seed 42); the split result must stay bit-exact, scripts/coop_perf.py --check-sim must find
#      the latency inside the configured range with the expected median, and the counts of messages sent and received
#      must be the pinned ones (3552 / 3204). Standard library only. Device side: the batches written by the host test of
#      step 6 with the firmware's C code (node-esp32/main/dyne_perf_core.c) must be put back into one log by
#      coop_perf.py --from-mqtt and give the latency the test used (median 5 ms, 3..7 ms).
#  25. room shape as MJCF for MuJoCo (dyne-mjcf, crates/dyne-export/src/mjcf.rs, issue #193): from the shape of the
#      room tutorial (step 19), the .vti file and the CSV file must give the same bytes with the pinned CRC-32 (MJCF
#      158 geoms, crc32 3fbbe905; spawn JSON 10968 points, crc32 39f2dcfa); from the 2026-11-21 real room
#      (docs/demo/siteA-openfoam/shape.csv) the files must equal docs/demo/siteA-mujoco/ byte for byte (line ends
#      aside). If the mujoco package is installed, scripts/mjcf_room_check.py loads both rooms (geom count, static boxes
#      on the floor, spawn points outside every box, a dropped ball rests on the floor); skipped with a note when it is
#      missing, required when REQUIRE_MUJOCO=1 (CI).
#  26. the boundary figure (scripts/boundary_figure.py, issue #195): the geometry of the tutorial room's regions,
#      interfaces and boundary (counts and the boundary's length, with and without four regions) equals fixed values;
#      the picture itself is not compared (needs numpy).
#  27. IMU fusion run on the devices (scripts/imu_fusion_run.py selftest, issue #194): the 7-device chain's
#      configurations on fixed values, and the documented hw_replay.py check command on a simulated record whose
#      actor_setup has the firmware's form of those configurations (ALL PASS, no setup difference).
#  28. noise of the fused angular rate against the number of devices (scripts/imu_noise_vs_devices.py, issue #240):
#      from the 2026-11-21 record, the mean noise of all sets of 1-7 devices equals pinned values (needs numpy).
#  29. central load against the number of devices (scripts/central_load.py, issue #246): for N = 4 and 16 devices
#      of the 2D heat solver in dyne-sim2d, the per-device neighbour traffic and the PC's monitoring traffic of PENA's
#      form, and the PC's traffic of the central form, equal pinned values (wall times are not checked).
#  30. time until the hardware room shape is complete (scripts/room_shape_completion.py, issue #161): the 67 shape
#      exports of the 2026-11-21 run are scored against the measured room; the complete export, its time from the start
#      and the final coverage equal pinned values (needs numpy).
#  31. host compile check of the bench firmware (bench-c5/main/bench.c, issue #156): the host C compiler with
#      -fsyntax-only against the stub ESP-IDF and WAMR headers in scripts/fw-stubs/, with ESP-IDF's error flags
#      (-Werror=all, unused code only warned), for the Kconfig defaults, AOT on, and the optional parts off. Catches
#      errors such as a function used before it is defined; it does not replace idf.py build. Skipped when no C
#      compiler is found (required on Linux in CI) and on Windows.
#  32. layouts for the nodes' small wave2d actor (scripts/wave2d_cluster.py check-layout, issue #83): 2x2, 4x2 and 4x4
#      fit; 1x1, 2x1 and 3x1 are refused with exit code 2 and a message naming the 48-point limit; the limits in the
#      script equal SIDE_MAX and PAD_MAX of the small build in crates/wave2d-actor/src/lib.rs. Standard library only.
#  33. Windows console encoding of scripts/isaaclab_go2_room.py (issue #120): with PYTHONIOENCODING=cp932, main()
#      with --check-only must print "m²" without a UnicodeEncodeError (the USD check itself is replaced by a stub,
#      because CI has no pxr). Standard library only.
#  34. the first-flashing tool's tests (scripts/tests/test_first_flash.py, issues #1 and #84): synthetic boot logs
#      and esptool outputs, including the internal-RAM check after the services start and the CSV with the added
#      columns. Standard library only.
#  35. vibration field, device-side parts (crates/vib-core, issue #202): unit tests of the band filters, window
#      energies, onset, and the tap-location fit (10 fixed taps on a 3 x 3 layout, located within the 0.05 m grid);
#      the crate also builds for wasm32. The simulated floor that drives it (crates/dyne-native/tests/vibration_floor.rs:
#      samples identical over 1, 4 and 9 patches, 10 taps located within 0.25 m) runs with the unit tests of step 1.
#  36. angle errors of the simulated distance sensors (dyne-sim2d --yaw-error-sigma-deg, scripts/yaw_error_sweep.py --check,
#      issue #153): on the measured 2026-11-21 room (seed 1, 300 steps) the error without angle errors equals pinned values,
#      and a 3-degree sigma raises it; with the angle calibration (--calibrate-yaw, step 2 of the issue) the 3-degree case
#      comes back to pinned values within 0.2 mm of the baseline's mean, with a residual angle error below 0.05 deg.
#      The unit tests run in step 1.
#  37. device placement planner (dyne-place, issue #200, step 1): on the measured 2026-11-21 room and the tutorial
#      room the planned coverage for 2, 4 and 6 devices equals pinned lines, and the shape computation on the planned
#      4-device scene of the measured room covers the pinned share of the surfaces (the planner's ray model against
#      the simulator's own score). Step 36 is in pull request #273.
#  38. the vibration solver (crates/vib-actor, issue #202): builds the WebAssembly file, then its tests compare every
#      window's band energies, peak and onset with vib-core called directly, and the WebAssembly build with the
#      native one, bit for bit (through wasmi). Nine devices on a 3 x 3 grid exchange through their mailboxes: three taps
#      are each located by exactly one device within 0.25 m, equal to vib-core's fit, and nine WebAssembly devices
#      give the same bits as nine native ones. The simulated floor of step 35 also drives the nine devices: its 10
#      taps are each located within 0.25 m, and WebAssembly equals native. Steps 36 and 37 are in pull requests #273 and #275.
#  39. slide-size figures from published records (scripts/report_figures.py, issue #204): the script makes its three
#      figures from the 2026-11-21 records and the boundary geometry without error. Needs numpy and matplotlib
#      (required when REQUIRE_NUMPY=1, CI). Steps 36-38 are in pull requests #273, #275 and #277.
#  44. one device's share of a split plan on the devices' solver interface (crates/split-actor, issue #340): the
#      .wasm builds; on several simulated devices configured from dyne-split plans (rectangles, greedy regions, at
#      most 4 neighbouring devices each) with messages routed by link id, shuffled, stale and duplicated, the heat
#      field equals dyne_split::exec::run bit for bit, for heat and for waves (issue #350; the wave also equals
#      dyne-native's own solver); a malformed plan is refused. The device builds (8 KiB stack) need 2 pages of
#      linear memory, also with the network (#430, #437) (issue #421: the table from vertex to slot adds none). The boards' configurations
#      written by dyne-split-plan (dyne_split::board) drive the devices to the checksums the tool gives, and
#      scripts/wave2d_cluster.py --configs reads them into each board's payload (scripts/tests/check_cluster_configs.py).
#      The mlp build (a 67-48-48-8 network built in, models/ written by scripts/make_split_test_model.py) on the
#      devices gives mlp-core's output bits on row and greedy splits of the network.
#      dyne-split-plan --split best --check-wasm (issue #409) runs the heat, wave (#411) and network plans on simulated boards
#      (split-actor.wasm over a lossy network) before writing them, and refuses a plan for another build (exit 3).
#      dyne-split-plan --split multilevel:9 (issue #453) keeps all 9 boards within node-esp32's 4 neighbours, checked on
#      simulated boards.
#  40. export of the digital twin for biot (scripts/biot-export.sh, issue #331): the moved directories keep their
#      history (git subtree split) and every moved directory and file equals dyne's at HEAD; then the export, with
#      the workspace, CI and README of scripts/biot-skeleton/, builds and passes biot's own check (Dyne's crates
#      taken from this checkout instead of the git pin). Needs the full history
#      (skipped in a shallow clone; required when REQUIRE_HISTORY=1, as in CI).
#  41. PPS recorder (pps-recorder/, issue #291), the parts that need no hardware: the host test of its core (32 to
#      64-bit unwrapping, the offset between the two capture timers, ticks to ns), a host syntax check of its
#      firmware with stub headers, and scripts/pps_analyze.py --selftest (logic-analyzer VCD and CSV, one recorder,
#      and three recorders merged on a shared reference device; issue #154).
#  43. the learned solver's device build (heat1d-pinn-actor --features small, issue #203): its linear memory is one
#      64 KB page, and at its defaults (1 training iteration, width 8) its fields equal the full build's told the same
#      settings (--pinn iters=1,width=8), bit for bit, on the mixed chain (classical, learned, learned, classical) and on
#      four learned devices (dyne-sim --field-csv). Steps 36-39 are in pull requests #273, #275, #277 and
#      #280.
#  42. instruction mix of a solver (bench-c5/tools/recfuel --mix, issue #295): unit tests that the walrus rewrite counts
#      every executed instruction once, by kind, and leaves the result unchanged. Steps 36-41 are in pull requests.
#  45. a diverged run is its own outcome (issue #76): with the time step past the stability limit (--allow-unstable,
#      test only), dyne-sim (1D heat, 4 devices) and dyne-sim2d (2D heat, 2 x 2) print "DIVERGED" and exit with 2,
#      not "FAIL" (a NaN only appears in a run that has already diverged), and no value differs where neither run
#      has a NaN; a few unstable steps before the overflow still give "PASS (bit-exact)".
#  46. structure-aware and general partitioners compared on Dyne's cases (dyne-split-compare, issue #355): the tool's
#      table (bytes, step time, load, energy and neighbours per partitioner, from dyne_split::evaluate with placeholder
#      device figures, and a bit check of every split against one device; the multilevel partitioner of issue #443 has
#      a row in every case, and so do multilevel and greedy with node-esp32's limit of 4 neighbours, issues #445, #449; a 3D grid case, issue
#      #447) equals crates/dyne-split/tests/compare.md, and the research note
#      docs/research/2026-12-14-partitioner-comparison.md carries the same table.
#      --predict (issue #363) with the boards' figures of docs/research/2026-12-15-grid-split-on-the-boards.md (41x41 on
#      4 boards, 67 us per point, 4 ms round trip) puts rect:1x4 first in the sequential model; in the overlapped one
#      greedy:4 within the boards' 4 neighbours (issue #455) now comes before rect:2x2, which the note and the
#      hardware-day plan (#340) compared with rect:1x4.
#      The table with measured instructions per point (--ops-per-point heat2d, issue #395) equals
#      crates/dyne-split/tests/compare-heat2d.md.
#  47. the bit-exact conditions document (docs/2026-12-12-bit-exact-conditions.md, issue #365): every row of its
#      tables names what backs it, and every CI step a row cites exists in this script
#      (scripts/tests/check_bit_exact_doc.py).
#  48. distance sensors that move per step (movesensor in a scene, issue #369, for phot): the shape solver fed by sensors
#      carried across the devices' borders (crates/dyne-sim2d/scenes/room6_movesensor.txt) equals the single-device run
#      bit for bit, on 2x2 and on 3x2 with loss and latency, and its shape score is like a static scene's (mean error
#      below 0.02 m: free cells left by a moving sensor are not surfaces, issue #370). A device leaving (--leave) or
#      failing (--fail) with the shape solver, with static and moving sensors, equals the same blocks run in lockstep
#      with the same schedule (issue #373). Part of the twin, so biot's own check runs it too.
#  49. instruction count per node and step (dyne-sim2d --perf-log, "fuel", issue #375): wasmi fuel of each dyne_step;
#      two runs give the same per-step counts, other loss and latency give the same counts, and the totals are pinned
#      (the same on Linux, macOS and Windows for one compiled .wasm; the solvers are built by the pinned rustc
#      FUEL_TOOLCHAIN, because fuel differs between compilers, issue #386). The wave solver's count on a 32x32 block is pinned too: it swaps only
#      the block it uses, not its whole fixed-capacity arrays (issue #377).
#  50. instructions per step of the 2D heat and wave solvers for dyne-split (issue #379): dyne-sim2d gives every count in
#      crates/dyne-split/data/instructions.txt, from which dyne_split::instructions is fitted (wasmi fuel: instructions,
#      not time or energy), built by the same pinned rustc, which the data file names (issue #386).
#  51. one call to split a problem, run it and check it bit for bit (dyne_split::pipeline, issue #381): the PC-only
#      example split_heat_on_pc prints exactly crates/dyne-split/examples/split_heat_on_pc.txt, ending in a bit-exact
#      verdict. Its second run goes over a virtual network with loss, delay and reordering (issue #397) and must be
#      bit-exact too.
#  52. the guide "split your own model" (docs/en/split-your-own-model.md, issue #383): its example, a ring of
#      oscillators with chords, prints exactly the two outputs the guide quotes: bit-exact, and with the model broken
#      on purpose, not bit-exact with the first difference named.
#  53. a small control network split with dyne-split (issue #391): the example split_leg_policy (erg's leg-policy
#      shape, 67-48-48-8) prints exactly crates/dyne-split/examples/split_leg_policy.txt, in which every run is bit-exact
#      and equals mlp-core's unsplit inference bit for bit.
#  54. a 3D grid through split_and_run (issue #393): the example split_heat3d_on_pc prints exactly
#      crates/dyne-split/examples/split_heat3d_on_pc.txt; the best split and a split cut along z are both bit-exact.
#  55. splits that must fit in small memories (issue #399): the example split_on_small_ram prints exactly
#      crates/dyne-split/examples/split_on_small_ram.txt, naming the memory each rejected candidate lacks, and the
#      chosen split is bit-exact.
#  56. a graph split by body structure (issue #401): the example split_by_body (erg's per-leg graph, #367, with a
#      stand-in gait model) prints exactly crates/dyne-split/examples/split_by_body.txt: 608 bytes per step for the
#      per-leg split, bit-exact with threads and over a lossy virtual network.
#  57. a split chosen on the PC run on simulated boards (dyne_split::boards_sim, issue #405): the boards'
#      configurations from dyne_split::board run as split-actor.wasm (built in step 44) over a lossy, reordering
#      virtual network; every board reports its expected checksum and the field equals the PC run bit for bit
#      (crates/dyne-split/examples/split_on_simulated_boards.txt). The same for a 67-48-48-8 network on split-actor's
#      mlp build (issue #407): every board's checksum as expected, and the output equals mlp-core's unsplit inference.
#      And the whole path in one call, split_and_run_on_boards, for the wave model (issue #413).
#      dyne-split's boards_sim tests run here with the .wasm builds, none skipped, including devices that leave and
#      rejoin against the reference with the same schedule (exec::run_schedule, issue #417).
#      The example boards_quickstart (issue #439) runs heat and the network through split_and_run_on_boards and
#      prints the bit checks, the memory per board and the step summaries; its key lines are checked.
#      The example runtime_compare (issue #459) runs one board's heat plan as native Rust (exec::run) and as
#      split-actor.wasm under wasmi, and scripts/runtime_compare_wasmtime.py under wasmtime: all three give the plan's
#      expected CRC-32 (times printed, not checked; wasmtime required when REQUIRE_NUMPY=1).
#  58. compute time on simulated boards (dyne_split::boards_sim::run_boards_timed, issue #419): split-actor built with
#      the pinned toolchain of step 49; its instructions per step by board (wasmi fuel) and the step time predicted
#      at a placeholder time per instruction equal crates/dyne-split/examples/predict_board_steps.txt, and so do the
#      median step, slow steps and resends of each shape on one shared radio channel (issue #435, placeholder figures),
#      and the step skew between boards and the age of the values they use (issue #461).
#      The boards_sim tests of step 57 check the channel model itself.
#  60. a network too big for one small device, split across smaller ones (issue #469): the example split_ladder prints
#      exactly crates/dyne-split/examples/split_ladder.txt: two networks (48-48-48-16 and erg's 67-48-48-8) on four
#      sets of devices with placeholder figures, each on the fewest devices that hold the structure-aware layer-row
#      split, greedy and multilevel as the baseline, and a central GPU PC with three boards (all central, all edge,
#      shared); all 18 runs equal mlp-core's unsplit inference bit for bit, and a heat sanity line.
#
# Usage (from the repository root):  bash scripts/ci-check.sh
set -euo pipefail

EXE=""
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXE=".exe" ;; esac

echo "== [1] unit tests =="
# The WebAssembly wave solver is built first: the dyne-native tests compare the native 2D wave solver
# with it bit for bit (crates/dyne-native/tests/wasm_actor.rs; a missing file fails when CI=true).
(cd crates/wave2d-actor && cargo build --release --target wasm32-unknown-unknown)
cargo test --release --workspace

echo "== [2] build WebAssembly actors =="
(cd crates/heat1d-actor && cargo build --release --target wasm32-unknown-unknown)
(cd crates/heat1d-pinn-actor && cargo build --release --target wasm32-unknown-unknown)
(cd crates/heat2d-actor && cargo build --release --target wasm32-unknown-unknown)
cargo build --release -p dyne-sim -p dyne-sim2d

SIM1="target/release/dyne-sim${EXE}"
SIM2="target/release/dyne-sim2d${EXE}"
W1="crates/heat1d-actor/target/wasm32-unknown-unknown/release/heat1d_actor.wasm"
W2="crates/heat2d-actor/target/wasm32-unknown-unknown/release/heat2d_actor.wasm"

fail=0
# wave2d-actor's own unit tests (not in the workspace): dyne_set_step keeps the start formula of the first step (issue #142)
if ! (cd crates/wave2d-actor && cargo test --release --quiet > /dev/null 2>&1); then echo "wave2d-actor unit tests FAIL"; fail=1; fi
expect_pass() { # name, command...
  local name="$1"; shift
  local line
  line="$("$@" | grep -E "PASS|FAIL" | tail -n 1 || true)"
  printf '%-16s %s\n' "$name" "$line"
  case "$line" in *"PASS (bit-exact)"*) ;; *) fail=1 ;; esac
}

echo "== [3] 1D split vs single node (bit-exact) =="
expect_pass "1d-16nodes" "$SIM1" --wasm "$W1" --nodes 16 --points 65 --steps 2000
expect_pass "1d-steps0"  "$SIM1" --wasm "$W1" --nodes 16 --points 65 --steps 0
# --wasm-node (issue #197): the per-device solver path, here with the same solver, must stay bit-exact
expect_pass "1d-wasm-node" "$SIM1" --wasm "$W1" --wasm-node 3="$W1" --wasm-node 9="$W1" --nodes 16 --points 65 --steps 2000
# runs of uneven size (dyne_split::partition::weighted_runs, issue #350): 65 points as 9 + 28 + 9 + 19
expect_pass "1d-uneven"    "$SIM1" --wasm "$W1" --weights 1,3,1,2 --points 65 --steps 2000 --loss 0.2

echo "== [4] 2D partitions under loss/latency/pause (bit-exact) =="
expect_pass "basic2x2"   "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 500
# blocks of uneven size (dyne_split::partition::weighted_runs, issue #350): 41 points as 31 + 10 and 10 + 21 + 10
expect_pass "uneven-heat"  "$SIM2" --wasm "$W2" --quiet --weights-x 3,1 --weights-y 1,2,1 --steps 500 --loss 0.2 --seed 3
expect_pass "uneven-wave"  "$SIM2" --wasm "crates/wave2d-actor/target/wasm32-unknown-unknown/release/wave2d_actor.wasm" --quiet --weights-x 2,1,1 --weights-y 1,3 --steps 300
expect_pass "2d-steps0"  "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 0
expect_pass "loss10_lat" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 500 --loss 0.1 --lat-ms 5 --lat-jitter-ms 3
expect_pass "3x2_uneven" "$SIM2" --wasm "$W2" --quiet --px 3 --py 2 --nx 40 --ny 33 --steps 400 --loss 0.15 --lat-ms 5 --lat-jitter-ms 10
expect_pass "pause_part" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 500 --loss 0.1 --pause 3@2000:6000 --partition 0-1@10000:15000 --partition 1-3@12000:20000
# Issue #142: a device leaves and rejoins as a new device (continue mode); the reference is the same blocks in lockstep
# with the same leave and rejoin steps. 2x2 and 3x2 (one device rejoins, one stays away), also with loss and delay.
expect_pass "leave_2x2"  "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 500 --leave 1@100 --rejoin 1@300
expect_pass "leave_2x2_loss" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 500 --leave 1@100 --rejoin 1@300 --loss 0.2 --lat-ms 5 --lat-jitter-ms 3 --seed 7
expect_pass "leave_3x2_loss" "$SIM2" --wasm "$W2" --quiet --px 3 --py 2 --nx 40 --ny 33 --steps 400 --leave 4@120 --rejoin 4@260 --leave 2@200 --loss 0.15 --lat-ms 5 --lat-jitter-ms 10
expect_pass "leave_wave_2x2" "$SIM2" --wasm "crates/wave2d-actor/target/wasm32-unknown-unknown/release/wave2d_actor.wasm" --quiet --px 2 --py 2 --steps 300 --leave 2@50 --rejoin 2@150 --loss 0.1 --lat-ms 3
# Issue #317: source terms (moving and switching Gaussian, switching point source, oscillating point source) keep the
# split run bit-exact with the single-node run, also with loss and delay, and they change the result.
WWAV="crates/wave2d-actor/target/wasm32-unknown-unknown/release/wave2d_actor.wasm"
SRC_HEAT="--source 0.3,0.3,0.002,0.001,50,0.05,0,20,250 --source 0.7,0.6,0,0,30,0,0,100,300"
SRC_WAVE="--source 0.4,0.5,0,0,1,0,3,0,200 --source 0.6,0.3,0,0,0.5,0.04,5,50,300"
# shellcheck disable=SC2086
expect_pass "source_heat_3x2" "$SIM2" --wasm "$W2" --quiet --px 3 --py 2 --nx 40 --ny 33 --steps 300 $SRC_HEAT --loss 0.15 --lat-ms 5
# shellcheck disable=SC2086
expect_pass "source_wave_2x2" "$SIM2" --wasm "$WWAV" --quiet --px 2 --py 2 --steps 300 --cfg 7=15 $SRC_WAVE --loss 0.1 --lat-ms 3
crc_of() { "$@" | grep -o "single [0-9a-f]*" | tail -n 1; }
# shellcheck disable=SC2086
if [ "$(crc_of "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 300)" != "$(crc_of "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 300 $SRC_HEAT)" ] \
   && [ "$(crc_of "$SIM2" --wasm "$WWAV" --quiet --px 2 --py 2 --steps 300 --cfg 7=15)" != "$(crc_of "$SIM2" --wasm "$WWAV" --quiet --px 2 --py 2 --steps 300 --cfg 7=15 $SRC_WAVE)" ]; then
  echo "source_effect    PASS (the sources change the heat and wave results)"
else
  echo "source_effect    FAIL (a source left the result unchanged)"; fail=1
fi
# Issue #318: --field-every writes the split and single-node fields as .npy every N steps; every split file must equal
# its single-node file byte for byte (heat 3x2 with loss and delay, waves 2x2 with absorbing edges).
FDIR=target/ci-field-every; rm -rf "$FDIR"
"$SIM2" --wasm "$W2" --quiet --px 3 --py 2 --nx 40 --ny 33 --steps 300 --loss 0.15 --lat-ms 5 \
  --field-every 50 --field-dir "$FDIR/heat" > /dev/null 2>&1 || true
"$SIM2" --wasm "crates/wave2d-actor/target/wasm32-unknown-unknown/release/wave2d_actor.wasm" --quiet --px 2 --py 2 \
  --steps 300 --cfg 7=15 --loss 0.1 --lat-ms 3 --field-every 100 --field-dir "$FDIR/wave" > /dev/null 2>&1 || true
fe_n=0; fe_bad=0
for f in "$FDIR"/heat/split_*.npy "$FDIR"/wave/split_*.npy; do
  [ -f "$f" ] || continue
  fe_n=$((fe_n + 1))
  cmp -s "$f" "${f/split_/single_}" || fe_bad=$((fe_bad + 1))
done
if [ "$fe_n" = "9" ] && [ "$fe_bad" = "0" ]; then
  echo "field_every      PASS (9 split .npy files equal their single-node files byte for byte)"
else
  echo "field_every      FAIL ($fe_n split files, $fe_bad differ; want 9 and 0)"; fail=1
fi
# Detection mode (issue #142): a device fails and the PC, missing its heartbeat for --detect-ms, announces the
# leave to its neighbours; the device returns and joins at the neighbours' latest step + 10. The run must match the
# lockstep run of the schedule it produced, and that schedule (closed faces, device/face:from-to) is pinned, so the
# leave and join steps are the same on every OS. --detect neighbour shows why the PC decides: a neighbour that only
# waits for another waiting device looks failed, and the closures cascade (pinned too).
expect_sched() { # name, expected schedule, command...
  local name="$1" want="$2"; shift 2
  local out; out="$("$@" 2>&1 || true)"
  local got; got="$(printf '%s\n' "$out" | sed -n 's/^schedule: closed faces (device\/face:from-to) //p')"
  if printf '%s\n' "$out" | grep -q "^PASS (bit-exact)" && [ "$got" = "$want" ]; then printf '%-16s PASS (bit-exact), schedule %s\n' "$name" "$got"
  else printf '%-16s FAIL (schedule "%s", expected "%s")\n' "$name" "$got" "$want"; printf '%s\n' "$out" | tail -n 5; fail=1; fi
}
expect_sched "detect_2x2_loss" "0/1:100-110 3/2:100-110" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 500 --fail 1@100 --return 1@20000 --detect-ms 2000 --loss 0.2 --lat-ms 5 --lat-jitter-ms 3 --seed 7
expect_sched "detect_3x2_loss" "1/0:200-end 1/3:120-130 3/1:120-130 3/2:199-end 5/0:120-130" "$SIM2" --wasm "$W2" --quiet --px 3 --py 2 --nx 40 --ny 33 --steps 400 --fail 4@120 --return 4@25000 --fail 0@200 --detect-ms 3000 --loss 0.15 --lat-ms 5 --lat-jitter-ms 10
expect_sched "detect_cascade" "0/1:100-211 0/3:102-end 2/1:101-end 2/2:101-end 3/0:102-end 3/2:100-211" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 500 --fail 1@100 --return 1@20000 --detect-ms 2000 --detect neighbour

# Issue #26: in a 2x2 partition the four nodes form a ring. Each node could wait at the same step for exactly
# one neighbour while that neighbour ignored its resends, and the run never finished. Both cases must end
# within a time limit: the lossy ring passes, and total loss stops with exit code 2 and a STALL message.
echo "== [4b] 2D ring of waiting nodes finishes within a time limit (issue #26) =="
RL="target/ci-ring"
rm -rf "$RL"; mkdir -p "$RL"
expect_within() { # name, seconds, expected exit code, regex the output must contain, command...
  local name="$1" limit="$2" want="$3" pat="$4"; shift 4
  "$@" > "$RL/$name.log" 2>&1 &
  local pid=$! waited=0 got=0
  while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt "$limit" ]; do sleep 1; waited=$((waited + 1)); done
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    printf '%-16s FAIL (still running after %s s)\n' "$name" "$limit"; fail=1; return
  fi
  wait "$pid" || got=$?
  if [ "$got" -eq "$want" ] && grep -qE "$pat" "$RL/$name.log"; then printf '%-16s OK (exit %s)\n' "$name" "$got"
  else printf '%-16s FAIL (exit %s, expected %s and /%s/; see %s)\n' "$name" "$got" "$want" "$pat" "$RL/$name.log"; fail=1; fi
}
expect_within "ring_loss30" 60 0 "^PASS \(bit-exact\)" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 200 --loss 0.3 --lat-jitter-ms 20
expect_within "stall_loss1" 60 2 "^STALL" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 50 --loss 1.0

echo "== [5] determinism =="
a="$("$SIM2" --wasm "$W2" --px 2 --py 2 --steps 500 --loss 0.1 --pause 3@2000:6000 | cksum)"
b="$("$SIM2" --wasm "$W2" --px 2 --py 2 --steps 500 --loss 0.1 --pause 3@2000:6000 | cksum)"
if [ "$a" = "$b" ]; then echo "identical output: OK"; else echo "outputs differ: FAIL"; fail=1; fi

# Firmware logic that does not depend on ESP-IDF, compiled with the host C compiler (issues #19, #29).
# Set CC to choose the compiler (e.g. CC="zig cc"); skipped if no C compiler is found.
#   node_id: node id selection (issue #19)
#   sync:    how a node answers messages while it waits for a step, including the reply to a same-step duplicate
#            that keeps a ring of nodes from deadlocking (issue #29; same rule as dyne-sim2d, issue #26)
echo "== [6] firmware host tests: node id selection, step sync replies =="
cc_bin="${CC:-}"
if [ -z "$cc_bin" ]; then
  for c in cc gcc clang; do
    if command -v "$c" >/dev/null 2>&1; then cc_bin="$c"; break; fi
  done
fi
host_test() { # name, test source, core source
  local name="$1" src="$2" core="$3" line
  # shellcheck disable=SC2086 # CC may hold a command with arguments
  $cc_bin -std=c11 -Wall -Wextra -O2 -Inode-esp32/main "$src" "$core" -o "$tdir/${name}_test${EXE}"
  line="$("$tdir/${name}_test${EXE}" | tail -n 1 || true)"
  printf '%-16s %s\n' "$name" "$line"
  [ "$line" = "PASS" ] || fail=1
}
if [ -z "$cc_bin" ]; then
  echo "node_id          SKIP (no C compiler)"
  echo "sync             SKIP (no C compiler)"
  echo "member           SKIP (no C compiler)"
  echo "perf             SKIP (no C compiler)"
  echo "wire2            SKIP (no C compiler)"
  echo "wire2_malformed  SKIP (no C compiler)"
  echo "energy           SKIP (no C compiler)"
else
  tdir="$(mktemp -d)"
  host_test node_id node-esp32/host_test/node_id_test.c node-esp32/main/dyne_node_id_core.c
  host_test sync node-esp32/host_test/sync_test.c node-esp32/main/dyne_sync_core.c
  # issue #143: a device leaving and rejoining, the per-face schedule and the PC's leave/join announcements
  host_test member node-esp32/host_test/member_test.c node-esp32/main/dyne_member_core.c
  host_test perf node-esp32/host_test/perf_test.c node-esp32/main/dyne_perf_core.c
  # the device log's batches, put back together on the PC side in step 24 (issue #167)
  "$tdir/perf_test${EXE}" --emit > target/ci-perf-mqtt.jsonl || fail=1
  # issue #230: the firmware's C decoder of wire format v2 (golden bytes, and malformed input)
  host_test wire2 node-esp32/host_test/wire2_selftest.c node-esp32/main/dyne_wire2.c
  host_test wire2_malformed node-esp32/host_test/wire2_malformed_test.c node-esp32/main/dyne_wire2.c
  # issue #310: schedule of the energy measurement's sending state (rate exact over time, request limits)
  host_test energy node-esp32/host_test/energy_test.c node-esp32/main/dyne_energy_core.c
  rm -rf "$tdir"
fi

echo "== [7] hardware-input replay on synthetic records (issue #2) =="
# A recorded run (range frames + node hashes, same format the firmware publishes over MQTT) must replay
# bit for bit even with a different seed and network loss; flipping one bit of one input must fail.
# Same for the IMU fusion actor with a synthetic IMU record.
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in .venv/Scripts/python.exe .venv/bin/python python3 python; do
    if "$c" -c "import sys; sys.exit(sys.version_info < (3, 8))" > /dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then echo "no Python 3.8+ found (set PYTHON=...): FAIL"; fail=1; else
  (cd crates/sdf2d-grid-actor && cargo build --release --target wasm32-unknown-unknown)
  (cd crates/imu-fusion-actor && cargo build --release --target wasm32-unknown-unknown)
  WS="crates/sdf2d-grid-actor/target/wasm32-unknown-unknown/release/sdf2d_grid_actor.wasm"
  WI="crates/imu-fusion-actor/target/wasm32-unknown-unknown/release/imu_fusion_actor.wasm"
  RT="target/ci-replay"
  rm -rf "$RT"; mkdir -p "$RT"
  expect_code() { # name, expected exit code, regex the output must contain, command...
    local name="$1" want="$2" pat="$3"; shift 3
    local got=0
    "$@" > "$RT/$name.log" 2>&1 || got=$?
    if [ "$got" -eq "$want" ] && grep -qE "$pat" "$RT/$name.log"; then printf '%-16s OK (exit %s)\n' "$name" "$got"
    else printf '%-16s FAIL (exit %s, expected %s and /%s/; see %s)\n' "$name" "$got" "$want" "$pat" "$RT/$name.log"; fail=1; fi
  }
  SHAPE=(--scene crates/dyne-sim2d/scenes/empty.txt --px 2 --py 2 --steps 120 --quiet)
  expect_code "range-record" 0 "^PASS \(bit-exact\)" "$SIM2" --wasm "$WS" "${SHAPE[@]}" --loss 0.1 --replay-record "$RT/range.jsonl" --replay-hash-every 10
  expect_code "range-replay" 0 "^ALL PASS" "$PY" scripts/hw_replay.py check "$RT/range.jsonl" --wasm "$WS" --sim "$SIM2" --out "$RT/r1" -- "${SHAPE[@]}" --seed 7 --loss 0.2 --lat-ms 5
  "$PY" scripts/hw_replay.py corrupt "$RT/range.jsonl" "$RT/range_bad.jsonl" --node 1 --kind range --step 30 > /dev/null
  expect_code "range-1bit" 1 "^FAIL[[:space:]]*$" "$PY" scripts/hw_replay.py check "$RT/range_bad.jsonl" --wasm "$WS" --sim "$SIM2" --out "$RT/r2" -- "${SHAPE[@]}"
  IMU=(--px 2 --py 2 --nx 6 --ny 6 --dt 0.02 --steps 120 --quiet)
  "$PY" scripts/hw_replay.py synth-imu "$RT/imu_synth.jsonl" --nodes 4 --steps 120 --dt 0.02 > /dev/null
  "$PY" scripts/hw_replay.py convert "$RT/imu_synth.jsonl" --out "$RT/imu_synth.txt" --steps 120 > /dev/null
  expect_code "imu-record" 0 "^REPLAY: no node hashes" "$SIM2" --wasm "$WI" "${IMU[@]}" --replay "$RT/imu_synth.txt" --replay-record "$RT/imu.jsonl" --replay-hash-every 10
  expect_code "imu-replay" 0 "^ALL PASS" "$PY" scripts/hw_replay.py check "$RT/imu.jsonl" --wasm "$WI" --sim "$SIM2" --out "$RT/i1" -- "${IMU[@]}" --seed 7 --loss 0.2
  "$PY" scripts/hw_replay.py corrupt "$RT/imu.jsonl" "$RT/imu_bad.jsonl" --node 2 --kind imu --step 30 > /dev/null
  expect_code "imu-1bit" 1 "^FAIL[[:space:]]*$" "$PY" scripts/hw_replay.py check "$RT/imu_bad.jsonl" --wasm "$WI" --sim "$SIM2" --out "$RT/i2" -- "${IMU[@]}"
  # issue #143: the PC side of a device leaving and rejoining (leave on the last will, join step), scripted 2x2 run
  expect_code "rejoin-announce" 0 "^PASS$" "$PY" scripts/rejoin_announcer.py --self-test
fi

echo "== [8] 1D baseline: 12 scenarios vs stored hashes of the reference build (issue #25) =="
bash scripts/check-baseline12.sh || fail=1

echo "== [9] wave2d cluster flow on fake nodes over MQTT (issue #4) =="
if [ -z "$PY" ]; then echo "no Python 3.8+ found (set PYTHON=...): FAIL"; fail=1; else
  (cd crates/wave2d-actor && RUSTFLAGS="-C link-arg=-zstack-size=8192" \
    cargo build --release --target wasm32-unknown-unknown --features small --target-dir target-small)
  "$PY" scripts/wave2d_rehearsal.py --sim "$SIM2" --out target/ci-wave2d || fail=1
fi

echo "== [10] native 2D wave solver: split = single patch (bit-exact) (issue #38) =="
cargo build --release -p dyne-native
NW2="target/release/dyne-native-wave2d${EXE}"
out=$("$NW2" check --grid 41x41 --steps 400 --splits 1x1,2x2,4x4,8x8,3x5) || true
echo "$out"
passes=$(printf '%s\n' "$out" | grep -c "PASS (bit-exact)" || true)
if [ "$passes" -eq 5 ] && printf '%s\n' "$out" | grep -q "single patch      crc32 18e44331"; then
  echo "wave2d split     OK"
else
  echo "wave2d split     FAIL"; fail=1
fi

echo "== [11] native solvers, wider borders: k layers every k steps = single patch (bit-exact) (issue #38) =="
for outer in fixed zero-gradient absorbing; do
  out=$("$NW2" check --grid 41x41 --steps 101 --splits 2x2,4x4,8x8,3x5 --halo 1,2,3,4 --outer "$outer") || true
  passes=$(printf '%s\n' "$out" | grep -c "PASS (bit-exact)" || true)
  printf '%s\n' "$out" | sed -n 2p
  if [ "$passes" -eq 16 ]; then
    echo "wave2d halo $outer: 16 of 16 bit-exact  OK"
  else
    echo "$out"; echo "wave2d halo $outer  FAIL"; fail=1
  fi
done
# 8x8 patches of a 41x41 grid have 5 or 6 points per axis: a width of 6 must be refused.
if out=$("$NW2" check --grid 41x41 --steps 10 --splits 8x8 --halo 6 2>&1); then
  echo "$out"; echo "halo too wide    FAIL (accepted)"; fail=1
elif printf '%s\n' "$out" | grep -q "halo width 6 is larger than the patch"; then
  echo "halo too wide    OK (rejected)"
else
  echo "$out"; echo "halo too wide    FAIL (wrong error)"; fail=1
fi

echo "== [12] native 3D wave solver: split and wider borders = single patch (bit-exact) (issue #41) =="
NW3="target/release/dyne-native-wave3d${EXE}"
out=$("$NW3" check --grid 25x23x21 --steps 100 --splits 1x1x1,2x2x2,3x2x1,4x4x2,1x3x5) || true
echo "$out"
passes=$(printf '%s\n' "$out" | grep -c "PASS (bit-exact)" || true)
if [ "$passes" -eq 5 ] && printf '%s\n' "$out" | grep -q "single patch         crc32 2ca26bb5"; then
  echo "wave3d split     OK"
else
  echo "wave3d split     FAIL"; fail=1
fi
for outer in fixed zero-gradient absorbing; do
  out=$("$NW3" check --grid 25x23x21 --steps 41 --splits 2x2x2,3x2x1,4x4x2,1x3x5 --halo 1,2,3,4 --outer "$outer") || true
  passes=$(printf '%s\n' "$out" | grep -c "PASS (bit-exact)" || true)
  printf '%s\n' "$out" | sed -n 2p
  if [ "$passes" -eq 16 ]; then
    echo "wave3d halo $outer: 16 of 16 bit-exact  OK"
  else
    echo "$out"; echo "wave3d halo $outer  FAIL"; fail=1
  fi
done

echo "== [13] field export to VTK ImageData: write, read back, same CRC-32 (issue #57) =="
cargo build --release -p dyne-export
VTI="target/release/dyne-vti${EXE}"
VD="target/ci-vti"
rm -rf "$VD"; mkdir -p "$VD"
vti_check() { # name, file, array, expected crc32 (8 hex digits), expected points (NXxNYxNZ)
  local name="$1" file="$2" arr="$3" crc="$4" pts="$5" info
  if info=$("$VTI" info "$file" 2>&1) \
     && printf '%s\n' "$info" | grep -q "^$file: $pts points" \
     && printf '%s\n' "$info" | grep -q "^array $arr: .* crc32 $crc\$"; then
    printf '%-16s OK (array %s, %s points, crc32 %s)\n' "$name" "$arr" "$pts" "$crc"
  else
    echo "$info"; printf '%-16s FAIL (expected array %s, %s points, crc32 %s)\n' "$name" "$arr" "$pts" "$crc"; fail=1
  fi
}
out=$("$NW2" check --grid 41x41 --steps 400 --splits 2x2 --vti "$VD/wave2d.vti") || true
if printf '%s\n' "$out" | grep -q "single patch      crc32 18e44331"; then
  vti_check "vti wave2d" "$VD/wave2d.vti" u 18e44331 41x41x1
else
  echo "$out"; echo "vti wave2d       FAIL (run)"; fail=1
fi
out=$("$NW3" check --grid 25x23x21 --steps 100 --splits 2x2x2 --vti "$VD/wave3d.vti") || true
if printf '%s\n' "$out" | grep -q "single patch         crc32 2ca26bb5"; then
  vti_check "vti wave3d" "$VD/wave3d.vti" u 2ca26bb5 25x23x21
else
  echo "$out"; echo "vti wave3d       FAIL (run)"; fail=1
fi
out=$("$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --nx 33 --ny 25 --steps 200 --vti "$VD/heat2d.vti") || true
crc=$(printf '%s\n' "$out" | sed -n 's/^crc32: split \([0-9a-f]\{8\}\) .*/\1/p')
if [ -n "$crc" ] && printf '%s\n' "$out" | grep -q "PASS (bit-exact)"; then
  vti_check "vti sim2d heat" "$VD/heat2d.vti" u "$crc" 33x25x1
else
  echo "$out"; echo "vti sim2d heat   FAIL (run)"; fail=1
fi

echo "== [14] OpenFOAM case export and velocity import (OpenFOAM not run) (issue #57) =="
FOAM="target/release/dyne-foam${EXE}"
FD="target/ci-foam"
rm -rf "$FD"; mkdir -p "$FD"
foam_check() { # name, case dir, expected cells (NXxNYxNZ), expected crc32 of T
  local name="$1" dir="$2" cells="$3" crc="$4" info
  if info=$("$FOAM" info "$dir" 2>&1) \
     && printf '%s\n' "$info" | grep -q "^$dir: .* case, $cells cells," \
     && printf '%s\n' "$info" | grep -q "^T: .* crc32 $crc\$"; then
    printf '%-16s OK (%s cells, T crc32 %s)\n' "$name" "$cells" "$crc"
  else
    echo "$info"; printf '%-16s FAIL (expected %s cells, T crc32 %s)\n' "$name" "$cells" "$crc"; fail=1
  fi
}
if [ -n "${crc:-}" ] && "$FOAM" case --vti "$VD/heat2d.vti" --out "$FD/heat2d" --diffusivity 1e-3 --velocity 0.05,0.02,0 \
     --faces fixed:0,fixed:0,zero-gradient,inlet-outlet:0 --end-time 10 --delta-t 0.01 --write-interval 1 > /dev/null; then
  foam_check "foam sim2d heat" "$FD/heat2d" 33x25x1 "$crc"
else
  echo "foam sim2d heat  FAIL (export)"; fail=1
fi
if "$FOAM" case --vti "$VD/wave3d.vti" --out "$FD/wave3d" > /dev/null; then
  foam_check "foam wave3d" "$FD/wave3d" 25x23x21 2ca26bb5
else
  echo "foam wave3d      FAIL (export)"; fail=1
fi
FX="crates/dyne-export/tests/fixtures/openfoam-velocity"
U_CRC="ux 488e48e0 uy 1c058935 uz bca80f3a"
u_ok() { # output of dyne-foam velocity or dyne-vti info
  local out="$1" a c
  set -- $U_CRC
  while [ $# -gt 0 ]; do
    a="$1"; c="$2"; shift 2
    printf '%s\n' "$out" | grep -q "^array $a: 12 values, crc32 $c\$" || return 1
  done
}
if out=$("$FOAM" velocity "$FX" 0 --vti "$FD/velocity.vti" 2>&1) && u_ok "$out" \
   && out2=$("$VTI" info "$FD/velocity.vti" 2>&1) && u_ok "$out2"; then
  echo "foam velocity    OK (3x2x2 fixture, $U_CRC)"
else
  echo "$out"; echo "${out2:-}"; echo "foam velocity    FAIL (expected $U_CRC)"; fail=1
fi

echo "== [15] tutorial solver: decay1d (docs/en/tutorial.md) =="
(cd examples/decay1d-actor && cargo build --release --target wasm32-unknown-unknown)
WT="examples/decay1d-actor/target/wasm32-unknown-unknown/release/decay1d_actor.wasm"
expect_pass "tutorial-4" "$SIM1" --wasm "$WT" --nodes 4 --points 65 --steps 2000
expect_pass "tutorial-faults" "$SIM1" --wasm "$WT" --nodes 8 --points 65 --steps 2000 --loss 0.1 --lat-ms 5 --lat-jitter-ms 3 --handover 3@30000:60000
# The tutorial's step 5 (issue #269): the same three border terms added in another order must FAIL the check.
TB="target/ci-decay1d-broken"
rm -rf "$TB"; mkdir -p "$TB"; cp -r examples/decay1d-actor/Cargo.toml examples/decay1d-actor/Cargo.lock examples/decay1d-actor/src \
  examples/decay1d-actor/.cargo "$TB"/
sed -i.bak 's/BC_INTERFACE => update(s.u\[0\], s.ghost\[0\], s.u\[1\], k, s.dt),/BC_INTERFACE => s.u[0] + k * (s.u[1] - 2.0 * s.u[0] + s.ghost[0]) - s.dt * K * s.u[0],/' "$TB/src/lib.rs"
if grep -q 's.u\[1\] - 2.0 \* s.u\[0\] + s.ghost\[0\]' "$TB/src/lib.rs" \
   && (cd "$TB" && cargo build --release --quiet --target wasm32-unknown-unknown) \
   && line="$("$SIM1" --wasm "$TB/target/wasm32-unknown-unknown/release/decay1d_actor.wasm" --nodes 4 --points 65 --steps 2000 | grep -E "RESULT" | tail -n 1 || true)" \
   && case "$line" in *"FAIL"*) true ;; *) false ;; esac; then
  echo "tutorial-broken  FAIL as expected (reordered border terms are caught)"
else
  echo "tutorial-broken  FAIL: the reordered variant was not caught (or did not build)"; fail=1
fi
# The 1D hardware comparison (scripts/field1d_compare.py, issue #269) on a record made from a 4-device simulator run:
# it must PASS as recorded and FAIL when one value is changed by one unit in the last place.
if [ -n "$PY" ]; then
  FD="target/ci-field1d"; rm -rf "$FD"; mkdir -p "$FD"
  "$SIM1" --wasm "$WT" --nodes 4 --points 65 --steps 2000 --field-csv "$FD/sim4.csv" --field-every 1000 --quiet > /dev/null 2>&1 || true
  f1_ok=1
  "$PY" scripts/field1d_compare.py record-from-sim --field-csv "$FD/sim4.csv" --out "$FD/rec.csv" > /dev/null || f1_ok=0
  "$PY" scripts/field1d_compare.py record-from-sim --field-csv "$FD/sim4.csv" --out "$FD/rec_flip.csv" --flip 2:1000:5 > /dev/null || f1_ok=0
  "$PY" scripts/field1d_compare.py compare --record "$FD/rec.csv" --wasm "$WT" --points 65 --steps 2000 --sim "$SIM1" \
    > "$FD/pass.log" 2>&1 || { cat "$FD/pass.log"; f1_ok=0; }
  if "$PY" scripts/field1d_compare.py compare --record "$FD/rec_flip.csv" --wasm "$WT" --points 65 --steps 2000 --sim "$SIM1" \
    > "$FD/flip.log" 2>&1; then cat "$FD/flip.log"; f1_ok=0; fi
  if [ "$f1_ok" = "1" ]; then
    echo "field1d-compare  PASS (simulated 4-device record bit-exact; one changed bit caught)"
  else
    echo "field1d-compare  FAIL"; fail=1
  fi
else
  echo "field1d-compare  SKIP (no Python)"
fi
# A mixed chain (issue #203): classical devices with the learned solver on devices 1 and 2. It has no single-device
# equivalent, so the comparison is against the split run of the same chain (--nodes, --wasm-node). It must PASS as
# recorded, FAIL when one value is changed, and FAIL when the reference is given the wrong solvers (all classical).
if [ -n "$PY" ]; then
  (cd crates/heat1d-pinn-actor && cargo build --release --target wasm32-unknown-unknown) > /dev/null 2>&1
  WPC="crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm"
  FM="target/ci-field1d-mixed"; rm -rf "$FM"; mkdir -p "$FM"
  MIX="--wasm-node 1=$WPC --wasm-node 2=$WPC --pinn iters=1,width=8"
  # shellcheck disable=SC2086
  "$SIM1" --wasm "$W1" $MIX --nodes 4 --points 65 --steps 40 --dt 1e-05 --field-csv "$FM/sim4.csv" --field-every 1 \
    --quiet > /dev/null 2>&1 || true
  fm_ok=1
  "$PY" scripts/field1d_compare.py record-from-sim --field-csv "$FM/sim4.csv" --out "$FM/rec.csv" > /dev/null || fm_ok=0
  "$PY" scripts/field1d_compare.py record-from-sim --field-csv "$FM/sim4.csv" --out "$FM/rec_flip.csv" --flip 1:39:3 \
    > /dev/null || fm_ok=0
  CMP="scripts/field1d_compare.py compare --wasm $W1 --points 65 --steps 40 --dt 1e-05 --sim $SIM1 --nodes 4"
  # shellcheck disable=SC2086
  "$PY" $CMP $MIX --record "$FM/rec.csv" > "$FM/pass.log" 2>&1 || { cat "$FM/pass.log"; fm_ok=0; }
  # shellcheck disable=SC2086
  if "$PY" $CMP $MIX --record "$FM/rec_flip.csv" > "$FM/flip.log" 2>&1; then cat "$FM/flip.log"; fm_ok=0; fi
  # shellcheck disable=SC2086
  if "$PY" $CMP --record "$FM/rec.csv" > "$FM/wrong.log" 2>&1; then cat "$FM/wrong.log"; fm_ok=0; fi
  if [ "$fm_ok" = "1" ]; then
    echo "field1d-mixed    PASS (mixed 4-device chain bit-exact with its split run; changed bit and wrong solvers caught)"
  else
    echo "field1d-mixed    FAIL"; fail=1
  fi
else
  echo "field1d-mixed    SKIP (no Python)"
fi

echo "== [16] API documentation of the core crates (no warnings) =="
if RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p dyne-wire -p dyne-core -p dyne-native -p dyne-export -p dyne-split; then
  echo "cargo doc        OK"
else
  echo "cargo doc        FAIL (warnings in the API documentation)"; fail=1
fi
# Issue #332: the common form of splitting builds without the standard library, so a device can carry a plan
if cargo build -q -p dyne-split --no-default-features --target wasm32-unknown-unknown; then
  echo "dyne-split       OK (no_std build for wasm32)"
else
  echo "dyne-split       FAIL (no_std build for wasm32)"; fail=1
fi

echo "== [17] OpenFOAM case with the walls of a simulated room (OpenFOAM not run) (issue #91) =="
(cd crates/sdf2d-grid-actor && cargo build --release --target wasm32-unknown-unknown)
WS="crates/sdf2d-grid-actor/target/wasm32-unknown-unknown/release/sdf2d_grid_actor.wasm"
RD="target/ci-foam-room"
rm -rf "$RD"; mkdir -p "$RD"
ROOM_CELLS=2711; ROOM_WALL_FACES=387; ROOM_T_CRC=1e8f4034
out=$("$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6.txt --px 2 --py 2 --steps 120 --quiet \
      --vti "$RD/room6.vti" --field-csv "$RD/room6.csv") || true
if ! printf '%s\n' "$out" | grep -q "PASS (bit-exact)"; then
  echo "$out"; echo "foam room walls  FAIL (dyne-sim2d run)"; fail=1
elif ! "$FOAM" case --vti "$RD/room6.vti" --array truth --shape "$RD/room6.vti" --out "$RD/vti" > "$RD/vti.log" 2>&1 \
     || ! "$FOAM" case --vti "$RD/room6.vti" --array truth --shape "$RD/room6.csv" --out "$RD/csv" > "$RD/csv.log" 2>&1; then
  cat "$RD/vti.log" "$RD/csv.log"; echo "foam room walls  FAIL (export)"; fail=1
elif info=$("$FOAM" info "$RD/vti" 2>&1) \
     && printf '%s\n' "$info" | grep -q "^T: $ROOM_CELLS values, crc32 $ROOM_T_CRC\$" \
     && printf '%s\n' "$info" | grep -q "^mesh (constant/polyMesh): $ROOM_CELLS cells, .* 1 region(s); .*walls $ROOM_WALL_FACES," \
     && (for f in points faces owner neighbour boundary; do cmp -s "$RD/vti/constant/polyMesh/$f" "$RD/csv/constant/polyMesh/$f" || exit 1; done); then
  echo "foam room walls  OK ($ROOM_CELLS cells, $ROOM_WALL_FACES wall faces, T crc32 $ROOM_T_CRC; CSV shape gives the same mesh)"
else
  echo "${info:-}"; echo "foam room walls  FAIL (expected $ROOM_CELLS cells, $ROOM_WALL_FACES wall faces, T crc32 $ROOM_T_CRC, same mesh from CSV)"; fail=1
fi

echo "== [18] initial temperature from point sensors in the walled room (OpenFOAM not run) (issue #92) =="
SENS="crates/dyne-export/tests/fixtures/sensors-room6.csv"
SENS_T_CRC=15d3b993
if [ ! -f "$RD/room6.csv" ]; then
  echo "foam sensors     FAIL (no shape from step 17)"; fail=1
elif out=$("$FOAM" case --sensors "$SENS" --shape "$RD/room6.csv" --out "$RD/sensors" 2>&1) \
     && printf '%s\n' "$out" | grep -q "^$RD/sensors: 2D case, 73x55x1 cells, T from 5 readings of $SENS (crc32 $SENS_T_CRC)\$" \
     && printf '%s\n' "$out" | grep -q "^initial T (inverse-distance weighting): $ROOM_CELLS cells, min 20.9, max 23.1\$" \
     && ! printf '%s\n' "$out" | grep -q "WARNING" \
     && out2=$("$FOAM" case --sensors "$SENS" --vti "$RD/room6.vti" --shape "$RD/room6.vti" --out "$RD/sensors-vti" 2>&1) \
     && printf '%s\n' "$out2" | grep -q "(crc32 $SENS_T_CRC)\$" \
     && info2=$("$FOAM" info "$RD/sensors" 2>&1) \
     && printf '%s\n' "$info2" | grep -q "^T: $ROOM_CELLS values, crc32 $SENS_T_CRC\$"; then
  echo "foam sensors     OK (5 readings, $ROOM_CELLS cells, T in [20.9, 23.1], crc32 $SENS_T_CRC on both grids)"
else
  echo "$out"; echo "${out2:-}"; echo "foam sensors     FAIL (expected T crc32 $SENS_T_CRC, range 20.9 to 23.1)"; fail=1
fi

echo "== [19] room tutorial, simulator part: shape and nudged temperature, pinned bits (issue #96) =="
TL="target/ci-tutorial-room"
rm -rf "$TL"; mkdir -p "$TL"
if bash scripts/tutorial_room.sh --sim-only --out "$TL/out" > "$TL/run.log" 2>&1; then
  tut_ok=1
  for pat in "^crc32: split phi fb9361d4 d ba49ba95 w fc4d6fa3 \| single phi fb9361d4 d ba49ba95 w fc4d6fa3$" \
             "^crc32: split b9bf5cb8 single b9bf5cb8$" \
             "^PASS \(bit-exact\): 15805 points$" \
             "^PASS \(bit-exact\): 1036 points$" \
             "^T: 1036 values, crc32 b9bf5cb8$"; do
    grep -qE "$pat" "$TL/run.log" || { echo "tutorial-room    missing /$pat/"; tut_ok=0; }
  done
  if [ "$tut_ok" -eq 1 ]; then
    echo "tutorial-room    OK (shape phi fb9361d4, temperature b9bf5cb8, OpenFOAM case T b9bf5cb8)"
  else
    echo "tutorial-room    FAIL (see $TL/run.log)"; fail=1
  fi
else
  tail -n 20 "$TL/run.log"; echo "tutorial-room    FAIL (run)"; fail=1
fi

echo "== [20] IMU analysis on a low-rate synthetic record (issue #121) =="
if [ -n "$PY" ] && "$PY" -c "import numpy, matplotlib" > /dev/null 2>&1; then
  if "$PY" scripts/imu_analyze_check.py target/ci-imu-analyze > target/ci-imu-analyze.log 2>&1; then
    cat target/ci-imu-analyze.log
  else
    cat target/ci-imu-analyze.log; echo "imu-analyze      FAIL"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "imu-analyze      FAIL (numpy and matplotlib are required here: pip install numpy matplotlib)"; fail=1
else
  echo "imu-analyze      SKIP (numpy or matplotlib not installed)"
fi

echo "== [20b] IMU hardware record replayed through the fusion solver (issue #158) =="
if [ -n "$PY" ] && "$PY" -c "import numpy, wasmtime" > /dev/null 2>&1; then
  (cd crates/imu-fusion-actor && cargo build --release --target wasm32-unknown-unknown)
  if "$PY" scripts/imu_record_replay.py --check > target/ci-imu-record.log 2>&1; then
    tail -n 7 target/ci-imu-record.log
  else
    cat target/ci-imu-record.log; echo "imu-record       FAIL"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "imu-record       FAIL (needs: pip install numpy wasmtime)"; fail=1
else
  echo "imu-record       SKIP (numpy or wasmtime not installed)"
fi

echo "== [21] learned-solver path: ONNX -> .dynm -> mlp-actor (issues #155, #201) =="
for c in mlp-core mlp-actor mlp-train-actor; do
  if ! (cd "crates/$c" && cargo test --release --quiet > /dev/null 2>&1); then
    echo "$c unit tests  FAIL"; fail=1
  fi
done
(cd crates/mlp-actor && cargo build --release --target wasm32-unknown-unknown \
  && cargo build --release --target wasm32-unknown-unknown --features small --target-dir target/small)
(cd crates/mlp-train-actor && cargo build --release --target wasm32-unknown-unknown)
if [ -n "$PY" ] && "$PY" -c "import numpy, onnx, onnxruntime, wasmtime" > /dev/null 2>&1; then
  if PYTHONIOENCODING=utf-8 "$PY" scripts/onnx_check.py --out target/ci-onnx-check > target/ci-onnx-check.log 2>&1; then
    grep -E "^\[|全件|フル版と縮小版|PASS" target/ci-onnx-check.log
  else
    cat target/ci-onnx-check.log; echo "onnx-check       FAIL"; fail=1
  fi
  # erg's policy shapes in the benchmark firmware (issue #156): the mlp-actor output equals the Python reference
  if ! PYTHONIOENCODING=utf-8 "$PY" bench-c5/tools/bench_ref.py check-ref; then
    echo "bench-ref        FAIL"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "onnx-check       FAIL (needs: pip install numpy onnx onnxruntime wasmtime)"; fail=1
else
  echo "onnx-check       SKIP (numpy, onnx, onnxruntime or wasmtime not installed)"
fi
# ESP32 benchmark firmware (bench-c5, issue #156): the values the boards must report, computed on the PC with the
# committed assets and with the mlp-actor rebuilt from this tree, must equal bench-c5/expected.txt
if [ -n "$PY" ] && "$PY" -c "import numpy, wasmtime" > /dev/null 2>&1; then
  MLPS="crates/mlp-actor/target/small/wasm32-unknown-unknown/release/mlp_actor.wasm"
  MLPF="crates/mlp-actor/target/wasm32-unknown-unknown/release/mlp_actor.wasm"
  # (carriage returns removed: Python on Windows prints CRLF)
  if diff -q <("$PY" bench-c5/tools/bench_ref.py expect | tr -d '\r') <(tr -d '\r' < bench-c5/expected.txt) > /dev/null \
     && diff -q <("$PY" bench-c5/tools/bench_ref.py expect --mlp-wasm "$MLPS" --mlp-full-wasm "$MLPF" | tr -d '\r') \
                <(tr -d '\r' < bench-c5/expected.txt) > /dev/null; then
    echo "bench-expected   PASS ($(wc -l < bench-c5/expected.txt | tr -d ' ') values, committed and rebuilt mlp-actor)"
  else
    "$PY" bench-c5/tools/bench_ref.py expect --mlp-wasm "$MLPS" --mlp-full-wasm "$MLPF" | diff - bench-c5/expected.txt
    echo "bench-expected   FAIL (bench-c5/expected.txt)"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "bench-expected   FAIL (needs: pip install numpy wasmtime)"; fail=1
else
  echo "bench-expected   SKIP (numpy or wasmtime not installed)"
fi

echo "== [22] how the room twin grows: coverage per step and snapshots (issue #157) =="
GD=target/ci-twin-growth
rm -rf "$GD"; mkdir -p "$GD"
out=$("$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6_move_pan4h.txt --px 2 --py 2 --steps 64 --quiet \
      --growth-csv "$GD/growth.csv" --snapshot-every 8 --snapshot-dir "$GD/snaps") || true
# columns: steps_done, coverage_pct, covered, ..., no_distance_yet (10th)
got=$(awk -F, '$1==20||$1==40||$1==64 {printf "%s:%s/%s ", $1, $3, $10}' "$GD/growth.csv" 2>/dev/null || true)
want="20:195/515 40:262/0 64:299/0 "
last=$(tail -n 1 "$GD/growth.csv" 2>/dev/null | awk -F, '{printf "coverage %.1f%% (%s / %s", $2, $3, $4}')
nsnap=$(ls "$GD/snaps"/shape_step*.csv 2>/dev/null | wc -l | tr -d ' ')
if ! printf '%s\n' "$out" | grep -q "PASS (bit-exact)"; then
  echo "$out"; echo "twin-growth      FAIL (split run)"; fail=1
elif [ "$got" != "$want" ]; then
  echo "twin-growth      FAIL (covered/no-distance at steps 20,40,64: got '$got', want '$want')"; fail=1
elif ! printf '%s\n' "$out" | grep -qF "shape: $last"; then
  echo "twin-growth      FAIL (last growth row '$last' differs from the final report)"; fail=1
elif [ "$nsnap" != "8" ]; then
  echo "twin-growth      FAIL ($nsnap snapshots, want 8)"; fail=1
else
  echo "twin-growth      PASS (covered/no-distance $got; $nsnap snapshots)"
fi
# issue #425: the snapshots without --leave/--fail are the single-node field, pinned (grid, position, phi, d, w; the
# truth column comes from the scene's geometry); with --fail they come from the split run, labelled `source` = split,
# and equal the single-node snapshots bit for bit up to the failure step (device 3 fails at step 40)
snap_sum=$(cat "$GD/snaps"/shape_step*.csv 2>/dev/null | tr -d '\r' | cut -d, -f1-7 | cksum | tr -d '\n')
"$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6_move_pan4h.txt --px 2 --py 2 --steps 64 --quiet \
  --fail 3@40 --snapshot-every 8 --snapshot-dir "$GD/snaps-fail" > "$GD/fail.txt" 2>&1 || true
snap_ok=1
for st in 00008 00016 00024 00032 00040; do
  cut -d, -f1-8 "$GD/snaps-fail/shape_step$st.csv" 2>/dev/null | tr -d '\r' | cmp -s - <(tr -d '\r' < "$GD/snaps/shape_step$st.csv") || snap_ok=0
done
nfail=$(ls "$GD/snaps-fail"/shape_step*.csv 2>/dev/null | wc -l | tr -d ' ')
labels=$(cat "$GD/snaps-fail"/shape_step*.csv 2>/dev/null | tr -d '\r' | awk -F, 'NR>0 {print $NF}' | sort -u | tr '\n' ' ')
if [ "$snap_sum" != "3924324136 1927500" ]; then
  echo "twin-snapshots   FAIL (single-node snapshots changed: cksum '$snap_sum'; issue #425)"; fail=1
elif ! grep -q "PASS (bit-exact)" "$GD/fail.txt" || [ "$nfail" != "8" ] || [ "$labels" != "source split " ] || [ "$snap_ok" != 1 ]; then
  cat "$GD/fail.txt"; echo "twin-snapshots   FAIL (with --fail: $nfail snapshots, labels '$labels', equal before the failure: $snap_ok)"; fail=1
else
  echo "twin-snapshots   PASS (single-node snapshots unchanged; with --fail 8 split snapshots, labelled, bit-exact with the single-node ones up to the failure)"
fi
if [ -n "$PY" ] && "$PY" -c "import numpy, matplotlib" > /dev/null 2>&1; then
  if ! "$PY" scripts/twin_growth.py --growth "$GD/growth.csv" --snapshots "$GD/snaps" --out "$GD/fig" > "$GD/fig.log" 2>&1 \
     || [ ! -s "$GD/fig/growth.png" ] || [ ! -s "$GD/fig/snapshots.png" ]; then
    cat "$GD/fig.log"; echo "twin-growth-fig  FAIL"; fail=1
  else
    echo "twin-growth-fig  PASS ($(head -n 1 "$GD/fig.log"))"
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "twin-growth-fig  FAIL (numpy and matplotlib are required here)"; fail=1
else
  echo "twin-growth-fig  SKIP (numpy or matplotlib not installed)"
fi

echo "== [23] error bound with residuals of the learned solver (issue #159) =="
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  (cd crates/heat1d-pinn-actor && cargo build --release --target wasm32-unknown-unknown)
  WP="crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm"
  if "$PY" theory/guarantee/residual_bound.py --sim "$SIM1" --wasm "$WP" --fd-wasm "$W1" > target/ci-residual-bound.log 2>&1; then
    grep -E "worst case|just above the limit|learned solver on|defect <=|classical devices|PASS" target/ci-residual-bound.log
  else
    cat target/ci-residual-bound.log; echo "residual-bound   FAIL"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "residual-bound   FAIL (numpy is required here)"; fail=1
else
  echo "residual-bound   SKIP (numpy not installed)"
fi

echo "== [23b] error bound for the wave equation, energy norm (issue #329) =="
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  if "$PY" theory/guarantee/wave_residual_bound.py > target/ci-wave-bound.log 2>&1; then
    grep -E "worst case|just above the limit|PASS" target/ci-wave-bound.log
  else
    cat target/ci-wave-bound.log; echo "wave-bound       FAIL"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "wave-bound       FAIL (numpy is required here)"; fail=1
else
  echo "wave-bound       SKIP (numpy not installed)"
fi

echo "== [24] cooperative-run log: latency, jitter, throughput (issue #167) =="
PL=target/ci-perf.jsonl
out=$("$SIM2" --wasm "$W2" --px 2 --py 2 --steps 300 --quiet --lat-ms 5 --lat-jitter-ms 10 --loss 0.1 --seed 42 \
      --perf-log "$PL") || true
if ! printf '%s\n' "$out" | grep -q "PASS (bit-exact)"; then
  echo "$out"; echo "coop-perf        FAIL (split run)"; fail=1
elif [ -z "$PY" ]; then
  echo "coop-perf        FAIL (no Python 3.8+ found)"; fail=1
elif ! "$PY" scripts/coop_perf.py "$PL" --check-sim > target/ci-perf.log 2>&1; then
  cat target/ci-perf.log; echo "coop-perf        FAIL (analysis)"; fail=1
elif ! grep -q "3552 messages sent, 3204 received" target/ci-perf.log; then
  head -n 1 target/ci-perf.log; echo "coop-perf        FAIL (counts differ from the pinned 3552 / 3204)"; fail=1
else
  head -n 3 target/ci-perf.log; tail -n 1 target/ci-perf.log
fi
# Device side (firmware stage of #167): the batches the firmware publishes (written by the host test of step 6 with the
# same C code) must be put back into one log and give the latency the test used (3..7 ms, median 5 ms)
if [ -z "$cc_bin" ]; then
  echo "coop-perf-mqtt   SKIP (no C compiler, see step 6)"
elif [ -n "$PY" ] && "$PY" scripts/coop_perf.py target/ci-perf-mqtt.jsonl --from-mqtt > target/ci-perf-mqtt.log 2>&1 \
     && grep -q "devices: 2 devices, 9.93 s, 200 messages sent, 200 received" target/ci-perf-mqtt.log \
     && grep -q "latency ms: median 5.000 p95 7.000 p99 7.000 max 7.000 min 3.000" target/ci-perf-mqtt.log; then
  echo "coop-perf-mqtt   PASS ($(head -n 1 target/ci-perf-mqtt.log))"
else
  cat target/ci-perf-mqtt.log 2>/dev/null; echo "coop-perf-mqtt   FAIL"; fail=1
fi

echo "== [25] room shape as MJCF for MuJoCo, tutorial room and 2026-11-21 real room (issue #193) =="
MJ="target/release/dyne-mjcf${EXE}"
MD="target/ci-mjcf"
rm -rf "$MD"; mkdir -p "$MD"
MJ_TUT_XML=3fbbe905; MJ_TUT_SPAWN=39f2dcfa; MJ_TUT_GEOMS=158; MJ_REAL_GEOMS=56
mj_ok=1
if [ ! -f "$TL/out/shape.vti" ] || [ ! -f "$TL/out/shape.csv" ]; then
  echo "mjcf room        FAIL (no tutorial shape from step 19)"; mj_ok=0
elif ! "$MJ" --shape "$TL/out/shape.vti" --out "$MD/tut_vti.xml" > "$MD/tut_vti.log" 2>&1 \
     || ! "$MJ" --shape "$TL/out/shape.csv" --out "$MD/tut_csv.xml" > "$MD/tut_csv.log" 2>&1 \
     || ! "$MJ" --shape docs/demo/siteA-openfoam/shape.csv --out "$MD/real.xml" > "$MD/real.log" 2>&1; then
  cat "$MD"/*.log; echo "mjcf room        FAIL (export)"; mj_ok=0
elif ! grep -q "tut_vti.xml: $MJ_TUT_GEOMS geoms .* crc32 $MJ_TUT_XML\$" "$MD/tut_vti.log" \
     || ! grep -q "tut_vti_spawn.json: 10968 spawn points .* crc32 $MJ_TUT_SPAWN\$" "$MD/tut_vti.log" \
     || ! cmp -s "$MD/tut_vti.xml" "$MD/tut_csv.xml" || ! cmp -s "$MD/tut_vti_spawn.json" "$MD/tut_csv_spawn.json"; then
  cat "$MD/tut_vti.log"; echo "mjcf room        FAIL (expected $MJ_TUT_GEOMS geoms, crc32 $MJ_TUT_XML / $MJ_TUT_SPAWN, same files from .vti and CSV)"; mj_ok=0
elif ! diff -q <(tr -d '\r' < docs/demo/siteA-mujoco/room.xml) "$MD/real.xml" > /dev/null \
     || ! diff -q <(tr -d '\r' < docs/demo/siteA-mujoco/room_spawn.json) "$MD/real_spawn.json" > /dev/null; then
  cat "$MD/real.log"; echo "mjcf room        FAIL (real room differs from docs/demo/siteA-mujoco/)"; mj_ok=0
else
  echo "mjcf room        OK (tutorial: $MJ_TUT_GEOMS geoms, crc32 $MJ_TUT_XML, spawn $MJ_TUT_SPAWN, same from .vti and CSV; real room equals docs/demo/siteA-mujoco/)"
fi
[ "$mj_ok" -eq 1 ] || fail=1
if [ "$mj_ok" -eq 1 ] && [ -n "$PY" ] && "$PY" -c "import mujoco, numpy" > /dev/null 2>&1; then
  if "$PY" scripts/mjcf_room_check.py "$MD/tut_vti.xml" "$MD/tut_vti_spawn.json" --geoms "$MJ_TUT_GEOMS" \
     && "$PY" scripts/mjcf_room_check.py "$MD/real.xml" "$MD/real_spawn.json" --geoms "$MJ_REAL_GEOMS"; then
    :
  else
    echo "mjcf-mujoco      FAIL"; fail=1
  fi
elif [ "$mj_ok" -eq 1 ] && [ "${REQUIRE_MUJOCO:-0}" = "1" ]; then
  echo "mjcf-mujoco      FAIL (the mujoco package is required here: pip install mujoco)"; fail=1
elif [ "$mj_ok" -eq 1 ]; then
  echo "mjcf-mujoco      SKIP (the mujoco Python package is not installed; pip install mujoco to load the rooms in MuJoCo)"
fi

echo "== [26] the boundary figure: regions, interfaces and boundary of the tutorial room (issue #195) =="
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  if ! "$PY" scripts/boundary_figure.py --check; then
    echo "boundary-figure  FAIL"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "boundary-figure  FAIL (needs: pip install numpy)"; fail=1
else
  echo "boundary-figure  SKIP (numpy not installed)"
fi

echo "== [27] IMU fusion run on the devices: configurations and the replay check command (issue #194) =="
WI="crates/imu-fusion-actor/target/wasm32-unknown-unknown/release/imu_fusion_actor.wasm"
if [ -n "$PY" ] && [ -f "$WI" ]; then
  if ! "$PY" scripts/imu_fusion_run.py selftest --sim "target/release/dyne-sim2d${EXE}" --wasm "$WI" \
       --work target/ci-imu-fusion-run; then
    echo "imu-fusion-run   FAIL"; fail=1
  fi
else
  echo "imu-fusion-run   SKIP (no Python, or the fusion solver was not built in step 7)"
fi

echo "== [28] noise of the fused angular rate against the number of devices, 2026-11-21 record (issue #240) =="
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  if ! "$PY" scripts/imu_noise_vs_devices.py --check > target/ci-imu-noise.log 2>&1; then
    cat target/ci-imu-noise.log; echo "imu-noise-vs-n   FAIL"; fail=1
  else
    echo "imu-noise-vs-n   PASS (127 sets of 1-7 devices, pinned means)"
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "imu-noise-vs-n   FAIL (needs: pip install numpy)"; fail=1
else
  echo "imu-noise-vs-n   SKIP (numpy not installed)"
fi

echo "== [29] central load against the number of devices: neighbour exchange vs one central computer (issue #246) =="
HEAT2D="crates/heat2d-actor/target/wasm32-unknown-unknown/release/heat2d_actor.wasm"
if [ -n "$PY" ] && [ -f "$HEAT2D" ]; then
  if ! "$PY" scripts/central_load.py --check > target/ci-central-load.log 2>&1; then
    cat target/ci-central-load.log; echo "central-load     FAIL"; fail=1
  else
    echo "central-load     PASS (N = 4, 16: per-device and central message and byte counts pinned)"
  fi
else
  echo "central-load     SKIP (no Python, or the heat2d actor was not built)"
fi

echo "== [30] time until the hardware room shape is complete, 2026-11-21 shape exports (issue #161) =="
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  if ! "$PY" scripts/room_shape_completion.py --check --quiet > target/ci-room-complete.log 2>&1; then
    cat target/ci-room-complete.log; echo "room-complete    FAIL"; fail=1
  else
    echo "room-complete    PASS (67 exports, complete export and time pinned)"
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "room-complete    FAIL (needs: pip install numpy)"; fail=1
else
  echo "room-complete    SKIP (numpy not installed)"
fi

echo "== [31] host compile check of the bench firmware with stub headers (issue #156) =="
HCC=""
for c in cc gcc clang; do if command -v "$c" > /dev/null 2>&1; then HCC="$c"; break; fi; done
if [ -n "$EXE" ]; then
  echo "fw-compile       SKIP (Windows: checked on Linux and macOS)"
elif [ -n "$HCC" ]; then
  FW_FLAGS="-std=gnu11 -fsyntax-only -Wall -Wextra -Werror=all -Wno-error=unused-function -Wno-error=unused-variable
    -Wno-error=unused-but-set-variable -Wno-error=deprecated-declarations -Wno-error=unused-const-variable -Wno-unused-parameter -Wno-sign-compare"
  fw_ok=1
  for v in "" "-DCONFIG_BENCH_USE_AOT=1" "-DCONFIG_BENCH_RUN_LEGACY=0 -DCONFIG_BENCH_RUN_ERG=0"; do
    # shellcheck disable=SC2086
    if ! "$HCC" $FW_FLAGS -Iscripts/fw-stubs $v bench-c5/main/bench.c > target/ci-fw-compile.log 2>&1; then
      cat target/ci-fw-compile.log; echo "fw-compile       FAIL ($HCC, options: ${v:-defaults})"; fw_ok=0; fail=1
    fi
  done
  [ "$fw_ok" = "1" ] && echo "fw-compile       PASS ($HCC; bench-c5 bench.c, 3 option sets)"
elif [ "${CI:-}" = "true" ] && [ "$(uname -s)" = "Linux" ]; then
  echo "fw-compile       FAIL (no C compiler)"; fail=1
else
  echo "fw-compile       SKIP (no C compiler)"
fi

echo "== [32] layouts for the nodes' small wave2d actor: blocks of at most 48 points per side (issue #83) =="
if [ -n "$PY" ]; then
  lay_ok=1
  for l in 2x2 4x2 4x4; do
    if ! "$PY" scripts/wave2d_cluster.py check-layout --layout "$l" > target/ci-layout.log 2>&1; then
      cat target/ci-layout.log; echo "wave2d-layout    FAIL ($l should fit)"; lay_ok=0
    fi
  done
  for l in 1x1 2x1 3x1; do
    set +e
    "$PY" scripts/wave2d_cluster.py check-layout --layout "$l" > target/ci-layout.log 2>&1
    rc=$?
    set -e
    if [ "$rc" -ne 2 ] || ! grep -q "at most 48 points per side" target/ci-layout.log; then
      cat target/ci-layout.log; echo "wave2d-layout    FAIL ($l should be refused with exit code 2, got $rc)"; lay_ok=0
    fi
  done
  if ! "$PY" - <<'PYEOF'
import re, sys
sys.path.insert(0, "scripts")
import wave2d_cluster as w
src = open("crates/wave2d-actor/src/lib.rs", encoding="utf-8").read()
small = dict(re.findall(r'#\[cfg\(feature = "small"\)\]\s*const (SIDE_MAX|PAD_MAX): usize = ([0-9 *_]+);', src))
got = {k: eval(v.replace("_", "")) for k, v in small.items()}
want = {"SIDE_MAX": w.SMALL_SIDE_MAX, "PAD_MAX": w.SMALL_PAD_MAX}
if got != want:
    sys.exit(f"small actor limits {got} differ from scripts/wave2d_cluster.py {want}")
PYEOF
  then
    echo "wave2d-layout    FAIL (limits differ from the actor)"; lay_ok=0
  fi
  if [ "$lay_ok" = "1" ]; then
    echo "wave2d-layout    PASS (2x2, 4x2, 4x4 fit; 1x1, 2x1, 3x1 refused; limits equal the small actor's)"
  else
    fail=1
  fi
else
  echo "wave2d-layout    SKIP (no Python)"
fi

echo "== [33] scripts/isaaclab_go2_room.py prints on a cp932 console (issue #120) =="
if [ -n "$PY" ]; then
  if PYTHONIOENCODING=cp932 "$PY" - > target/ci-go2-console.log 2>&1 <<'PYEOF'
import sys
sys.path.insert(0, "scripts")
import isaaclab_go2_room as m
m.check = lambda args: print("[dyne] stub check: 1.00 m\u00b2, \u00b10.05 m") or True
sys.exit(m.main(["--usd", "unused.usda", "--check-only"]))
PYEOF
  then
    echo "go2-console      PASS (cp932 console, --check-only)"
  else
    cat target/ci-go2-console.log; echo "go2-console      FAIL"; fail=1
  fi
else
  echo "go2-console      SKIP (no Python)"
fi

echo "== [34] first-flashing tool: synthetic boot logs, internal RAM after the services start (issue #84) =="
if [ -n "$PY" ]; then
  if "$PY" -m unittest scripts/tests/test_first_flash.py > target/ci-first-flash.log 2>&1; then
    echo "first-flash      PASS ($(grep -o 'Ran [0-9]* tests' target/ci-first-flash.log))"
  else
    cat target/ci-first-flash.log; echo "first-flash      FAIL"; fail=1
  fi
else
  echo "first-flash      SKIP (no Python)"
fi

echo "== [35] vibration field: band energies and tap location on the devices (issue #202) =="
if (cd crates/vib-core && cargo test --release --quiet > ../../target/ci-vib-core.log 2>&1 \
    && cargo build --release --quiet --target wasm32-unknown-unknown >> ../../target/ci-vib-core.log 2>&1); then
  echo "vib-core         PASS ($(grep -o '[0-9]* passed' target/ci-vib-core.log | awk '{s+=$1} END {print s}') tests; wasm32 build)"
else
  cat target/ci-vib-core.log; echo "vib-core         FAIL"; fail=1
fi

echo "== [36] room shape with angle errors of the distance sensors (issue #153) =="
if [ -n "$PY" ]; then
  if "$PY" scripts/yaw_error_sweep.py --check > target/ci-yaw-error.log 2>&1; then
    echo "yaw-error        PASS ($(head -n 1 target/ci-yaw-error.log))"
  else
    cat target/ci-yaw-error.log; echo "yaw-error        FAIL"; fail=1
  fi
else
  echo "yaw-error        SKIP (no Python)"
fi

echo "== [37] device placement planner (issue #200) =="
PLACE="target/release/dyne-place$EXE"
PD="target/ci-place"; rm -rf "$PD"; mkdir -p "$PD"
place_ok=1
p1=$("$PLACE" --scene measured/2026-11-21-siteA-shape/scene/room1120_meas.txt --devices 2,4,6 | grep -E '^place: [0-9]+ devices') \
  || place_ok=0
p2=$("$PLACE" --scene crates/dyne-sim2d/scenes/room6.txt --devices 2,4,6 | grep -E '^place: [0-9]+ devices') || place_ok=0
want1='place: 2 devices, coverage 99.3% (135 / 136), seen twice 28.7%, reachable 100.0% (136 / 136)
place: 4 devices, coverage 100.0% (136 / 136), seen twice 99.3%, reachable 100.0% (136 / 136)
place: 6 devices, coverage 100.0% (136 / 136), seen twice 100.0%, reachable 100.0% (136 / 136)'
want2='place: 2 devices, coverage 52.4% (129 / 246), seen twice 0.0%, reachable 58.5% (144 / 246)
place: 4 devices, coverage 58.5% (144 / 246), seen twice 45.1%, reachable 58.5% (144 / 246)
place: 6 devices, coverage 58.5% (144 / 246), seen twice 57.7%, reachable 58.5% (144 / 246)'
[ "$p1" = "$want1" ] || { echo "$p1"; place_ok=0; }
[ "$p2" = "$want2" ] || { echo "$p2"; place_ok=0; }
# the shape run on the 4-device plan (--out-scene writes the plan of the largest N given)
"$PLACE" --scene measured/2026-11-21-siteA-shape/scene/room1120_meas.txt --devices 4 --out-scene "$PD/room1120_4.txt" > /dev/null || place_ok=0
cov=$("$SIM2" --wasm "$WS" --scene "$PD/room1120_4.txt" --px 1 --py 1 --h 0.1 --steps 300 --seed 1 --quiet \
      | grep -E '^shape: coverage') || place_ok=0
[ "$cov" = "shape: coverage 98.5% (134 / 136 surface samples at h)" ] || { echo "$cov"; place_ok=0; }
if [ "$place_ok" -eq 1 ]; then
  echo "place            PASS (planned 2/4/6 devices on two rooms; 4-device plan covers 98.5% in the shape run)"
else
  echo "place            FAIL"; fail=1
fi

echo "== [38] vibration solver: own windows, exchange and fit (crates/vib-actor, issue #202) =="
if (cd crates/vib-actor && cargo build --release --quiet --target wasm32-unknown-unknown > ../../target/ci-vib-actor.log 2>&1 \
    && cargo test --release --quiet >> ../../target/ci-vib-actor.log 2>&1); then
  echo "vib-actor        PASS ($(grep -o '[0-9]* passed' target/ci-vib-actor.log | awk '{s+=$1} END {print s}') tests; wasm equals native and vib-core; 3 x 3 grid locates taps, also the 10 taps of the simulated floor)"
else
  cat target/ci-vib-actor.log; echo "vib-actor        FAIL"; fail=1
fi

echo "== [39] slide-size figures from published records (issue #204) =="
if [ -n "$PY" ] && "$PY" -c "import numpy, matplotlib" > /dev/null 2>&1; then
  rm -rf target/ci-report
  # the error-bound figure (#197) runs the learned solver in dyne-sim; its WebAssembly is built in step 23
  WPF="crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm"
  (cd crates/heat1d-pinn-actor && cargo build --release --target wasm32-unknown-unknown) > /dev/null 2>&1
  if "$PY" scripts/report_figures.py --out target/ci-report --sim "$SIM1" --wasm "$WPF" --fd-wasm "$W1" \
       > target/ci-report.log 2>&1 \
     && [ -s target/ci-report/room-completion-2026-11-21.png ] && [ -s target/ci-report/imu-noise-2026-11-21.png ] \
     && [ -s target/ci-report/boundary.png ] && [ -s target/ci-report/error-bound-mixed-chain.png ] \
     && [ -s target/ci-report/twin-growth-2026-11-21.png ]; then
    echo "report-figures   PASS ($(tail -n 1 target/ci-report.log))"
  else
    cat target/ci-report.log; echo "report-figures   FAIL"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "report-figures   FAIL (numpy and matplotlib are required here: pip install numpy matplotlib)"; fail=1
else
  echo "report-figures   SKIP (numpy or matplotlib not installed)"
fi

echo "== [40] export of the digital twin for biot, with history (scripts/biot-export.sh, issue #331) =="
# (git subtree is a script in git's exec path; `git subtree --help` fails where no man page is installed, e.g. macOS)
if [ "$(git rev-parse --is-shallow-repository 2>/dev/null)" = "false" ] && [ -e "$(git --exec-path)/git-subtree" ]; then
  rm -rf target/ci-biot-export
  if bash scripts/biot-export.sh target/ci-biot-export HEAD > target/ci-biot-export.log 2>&1; then
    echo "biot-export      PASS ($(tail -1 target/ci-biot-export.log | grep -o '[0-9]* commits'); moved paths equal dyne's)"
    # biot builds and passes its own check (scripts/ci-check.sh in the export), with Dyne's crates taken from this
    # checkout instead of the git pin (the pinned commit of a pull request is not fetchable)
    B=target/ci-biot-export; DR=$(pwd -W 2>/dev/null || pwd)
    for dep in dyne-core dyne-wire dyne-split; do
      for f in "$B/Cargo.toml" "$B/crates/sdf2d-grid-actor/Cargo.toml"; do
        sed -i.bak -E "s#^$dep = \{ git = \"https://github.com/physical-edge-native/dyne\", rev = \"[0-9a-f]+\"#$dep = { path = \"$DR/crates/$dep\"#" "$f"
        rm -f "$f.bak"
      done
    done
    if (cd "$B" && DYNE_SRC="$DR" bash scripts/ci-check.sh) > target/ci-biot-check.log 2>&1; then
      echo "biot-check       PASS ($(grep -E '^foam room walls' target/ci-biot-check.log | cut -c18-))"
    else
      tail -40 target/ci-biot-check.log; echo "biot-check       FAIL (biot's own check on the export)"; fail=1
    fi
  else
    cat target/ci-biot-export.log; echo "biot-export      FAIL"; fail=1
  fi
elif [ "${REQUIRE_HISTORY:-0}" = "1" ]; then
  echo "biot-export      FAIL (needs the full history and git subtree)"; fail=1
else
  echo "biot-export      SKIP (shallow clone or no git subtree)"
fi

echo "== [41] PPS recorder: core host test, firmware syntax check, pps_analyze self-test (issues #154, #291) =="
PCC=""
for c in ${CC:-} cc gcc clang; do if command -v "$c" > /dev/null 2>&1; then PCC="$c"; break; fi; done
if [ -n "$PCC" ]; then
  mkdir -p target/ci-pps
  if "$PCC" -std=c11 -Wall -Wextra -O2 -Ipps-recorder/main pps-recorder/host_test/pps_core_test.c \
      pps-recorder/main/pps_core.c -o "target/ci-pps/pps_core_test${EXE}" > target/ci-pps/build.log 2>&1 \
      && [ "$("target/ci-pps/pps_core_test${EXE}" | tail -n 1)" = "PASS" ]; then
    echo "pps-core         PASS"
  else
    cat target/ci-pps/build.log; "target/ci-pps/pps_core_test${EXE}" || true; echo "pps-core         FAIL"; fail=1
  fi
  if [ -n "$EXE" ]; then
    echo "pps-fw-compile   SKIP (Windows: checked on Linux and macOS)"
  elif "$PCC" -std=gnu11 -fsyntax-only -Wall -Wextra -Werror -Wno-unused-parameter -Iscripts/fw-stubs \
      -Ipps-recorder/main pps-recorder/main/main.c > target/ci-pps/fw.log 2>&1; then
    echo "pps-fw-compile   PASS ($PCC; pps-recorder main.c with stub headers)"
  else
    cat target/ci-pps/fw.log; echo "pps-fw-compile   FAIL"; fail=1
  fi
else
  echo "pps-core         SKIP (no C compiler)"
fi
if [ -n "$PY" ]; then
  if "$PY" scripts/pps_analyze.py --selftest > target/ci-pps-analyze.log 2>&1; then
    echo "pps-analyze      PASS (VCD, CSV, one recorder, three recorders merged)"
  else
    cat target/ci-pps-analyze.log; echo "pps-analyze      FAIL"; fail=1
  fi
else
  echo "pps-analyze      SKIP (no Python)"
fi

echo "== [43] learned solver, device build: one memory page, same bits as the full build (issue #203) =="
(cd crates/heat1d-pinn-actor && cargo build --release --quiet --target wasm32-unknown-unknown \
  && RUSTFLAGS="-C link-arg=-zstack-size=8192" cargo build --release --quiet --target wasm32-unknown-unknown \
     --features small --target-dir target-small)
WPF="crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm"
WPS="crates/heat1d-pinn-actor/target-small/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm"
PD="target/ci-pinn-small"; rm -rf "$PD"; mkdir -p "$PD"
pinn_ok=1
if [ -n "$PY" ]; then
  pages=$("$PY" scripts/wasm_memory_pages.py "$WPS") || pinn_ok=0
  [ "$pages" = "1" ] || { echo "device build needs $pages pages"; pinn_ok=0; }
fi
# the device build defaults to 1 training iteration and width 8; the full build is told the same with --pinn,
# the device build runs at its defaults (as on the devices, whose 1D path does not call dyne_cfg)
for v in full small; do
  if [ "$v" = full ]; then WP="$WPF"; PC="--pinn iters=1,width=8"; else WP="$WPS"; PC=""; fi
  "$SIM1" --wasm "$W1" --wasm-node "1=$WP" --wasm-node "2=$WP" $PC --nodes 4 --points 65 --steps 40 --dt 1e-05 \
    --alpha 1.0 --ram-cap-kb 100000 --quiet --field-csv "$PD/mixed_$v.csv" --field-every 1 > /dev/null || pinn_ok=0
  "$SIM1" --wasm "$WP" $PC --nodes 4 --points 65 --steps 40 --dt 1e-05 --alpha 1.0 \
    --ram-cap-kb 100000 --quiet --field-csv "$PD/learned_$v.csv" --field-every 1 > /dev/null || pinn_ok=0
done
cmp -s "$PD/mixed_full.csv" "$PD/mixed_small.csv" || { echo "mixed chain: device build differs"; pinn_ok=0; }
cmp -s "$PD/learned_full.csv" "$PD/learned_small.csv" || { echo "learned chain: device build differs"; pinn_ok=0; }
if [ "$pinn_ok" -eq 1 ]; then
  echo "pinn-small       PASS (1 page; at iters=1, width=8 the mixed and learned chains equal the full build bit for bit)"
else
  echo "pinn-small       FAIL"; fail=1
fi

echo "== [42] instruction mix of a solver: recfuel --mix unit tests (issue #295) =="
if (cd bench-c5/tools/recfuel && cargo test --release --quiet > ../../../target/ci-recfuel.log 2>&1); then
  echo "recfuel-mix      PASS ($(grep -o '[0-9]* passed' target/ci-recfuel.log | awk '{s+=$1} END {print s}') tests)"
else
  cat target/ci-recfuel.log; echo "recfuel-mix      FAIL"; fail=1
fi

echo "== [44] split plans on the devices' solver interface: split-actor.wasm vs exec::run (issue #340) =="
if (cd crates/split-actor && cargo build --release --quiet --target wasm32-unknown-unknown > ../../target/ci-split-actor.log 2>&1 \
    && cargo build --release --quiet --target wasm32-unknown-unknown --features mlp --target-dir target-mlp \
       >> ../../target/ci-split-actor.log 2>&1 \
    && cargo test --release --quiet >> ../../target/ci-split-actor.log 2>&1); then
  echo "split-actor      PASS (heat and waves: rectangles and greedy regions, shuffled/stale/duplicated messages, bit-exact against exec::run, plans fit the firmware; network 67-48-48-8: mlp-core's output bits on row and greedy splits)"
else
  cat target/ci-split-actor.log; echo "split-actor      FAIL"; fail=1
fi
# issue #421: the table from vertex to slot must not add a 64 KiB page to the device builds (8 KiB stack): 2 pages
# (128 KiB) for heat and waves, and 2 with the network since issue #437 (3 after #430, 4 before: the model was copied).
# Issue #429: the bytes the stack and static data take (__heap_base) are printed too, so savings inside a page show
if [ -n "$PY" ]; then
  sa_pages=""; sa_used=""
  for f in "" "--features mlp"; do
    SAW=target/split-actor-small/wasm32-unknown-unknown/release/split_actor.wasm
    (cd crates/split-actor && RUSTFLAGS="-C link-arg=-zstack-size=8192 -C link-arg=--export=__heap_base" cargo build \
       --release --quiet --target wasm32-unknown-unknown $f --target-dir ../../target/split-actor-small) \
      && sa_pages="$sa_pages $("$PY" scripts/wasm_memory_pages.py "$SAW")" \
      && sa_used="$sa_used $(( $("$PY" scripts/wasm_memory_pages.py --used "$SAW" | tr -d '\r') / 1024 ))"
  done
  set -- $sa_used
  if [ "$sa_pages" = " 2 2" ]; then
    echo "split-actor-mem  PASS (device builds with an 8 KiB stack: 2 pages ($1 KiB used), 2 pages with the network ($2 KiB used))"
  else
    echo "split-actor-mem  FAIL (pages:$sa_pages, used KiB:$sa_used, want 2 and 2 pages; issues #421, #429, #430, #437)"; fail=1
  fi
else
  echo "split-actor-mem  SKIP (no Python)"
fi
# the network built into split-actor's mlp build is the one the script writes (the same bytes)
if [ -n "$PY" ]; then
  if "$PY" scripts/make_split_test_model.py target/ci-split-model.dynm > /dev/null \
     && cmp -s target/ci-split-model.dynm crates/split-actor/models/test-67-48-48-8.dynm; then
    echo "split-model      PASS (models/test-67-48-48-8.dynm = scripts/make_split_test_model.py)"
  else
    echo "split-model      FAIL (the committed model differs from the script's output)"; fail=1
  fi
fi
# the boards' configurations for the hardware day (dyne-split-plan): four devices, one file each and the checksums
PL=target/ci-split-plan; rm -rf "$PL"
if cargo run -q --release -p dyne-split --bin dyne-split-plan -- --out "$PL" --split greedy:3,1,1,2 > "$PL.log" 2>&1 \
   && [ "$(ls "$PL"/cfg_idx*.json | wc -l)" -eq 4 ] && [ "$(grep -c '^idx .* crc32 0x' "$PL/expected.txt")" -eq 4 ]; then
  echo "split-plan       PASS (4 board configurations and their expected checksums)"
  if cargo run -q --release -p dyne-split --bin dyne-split-plan -- --model mlp --out "$PL-mlp" --split rows:4 > "$PL-mlp.log" 2>&1 \
     && [ "$(grep -c '^idx .* crc32 0x' "$PL-mlp/expected.txt")" -eq 4 ]; then
    echo "split-plan-mlp   PASS (the network over 4 boards: configurations and expected checksums)"
  else
    cat "$PL-mlp.log"; echo "split-plan-mlp   FAIL"; fail=1
  fi
  if [ -n "$PY" ]; then
    "$PY" scripts/tests/check_cluster_configs.py "$PL" || { echo "cluster-configs  FAIL"; fail=1; }
  fi
  # issue #453: multilevel regions on 9 boards, within node-esp32's 4 neighbours, checked on simulated boards
  rm -rf "$PL-ml9"
  if cargo run -q --release -p dyne-split --bin dyne-split-plan -- --out "$PL-ml9" --split multilevel:9 \
       --check-wasm crates/split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm > "$PL-ml9.log" 2>&1 \
     && [ "$(grep -c '^idx .* crc32 0x' "$PL-ml9/expected.txt")" -eq 9 ] \
     && grep -q '^# checked on simulated boards: every board reports its expected checksum' "$PL-ml9/expected.txt" \
     && [ "$(grep '^idx ' "$PL-ml9/expected.txt" | awk '{print $8}' | awk -F, '{print NF}' | sort -n | tail -1)" -le 4 ]; then
    echo "split-plan-ml    PASS (multilevel:9 on 41x41: 9 boards, at most 4 neighbours each, every checksum as expected on simulated boards)"
  else
    cat "$PL-ml9.log"; echo "split-plan-ml    FAIL (issue #453)"; fail=1
  fi
  # issue #409: the plan checked on simulated boards (split-actor.wasm over a lossy network) before it is written
  SAW=crates/split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm
  SAWM=crates/split-actor/target-mlp/wasm32-unknown-unknown/release/split_actor.wasm
  rm -rf "$PL-best" "$PL-wrong" "$PL-mlpbest" "$PL-wave"
  if cargo run -q --release -p dyne-split --bin dyne-split-plan -- --out "$PL-best" --split best --check-wasm "$SAW" > "$PL-best.log" 2>&1 \
     && grep -q '^split best: .*bit-exact with one device: yes' "$PL-best.log" \
     && grep -q '^# checked on simulated boards: every board reports its expected checksum' "$PL-best/expected.txt" \
     && cargo run -q --release -p dyne-split --bin dyne-split-plan -- --model mlp --out "$PL-mlpbest" --split best --check-wasm "$SAWM" > "$PL-mlpbest.log" 2>&1 \
     && grep -q '^# checked on simulated boards' "$PL-mlpbest/expected.txt" \
     && cargo run -q --release -p dyne-split --bin dyne-split-plan -- --model wave --out "$PL-wave" --split best --check-wasm "$SAW" > "$PL-wave.log" 2>&1 \
     && grep -q '^# checked on simulated boards' "$PL-wave/expected.txt" && [ "$(grep -c '^idx .* crc32 0x' "$PL-wave/expected.txt")" -eq 4 ]; then
    set +e
    cargo run -q --release -p dyne-split --bin dyne-split-plan -- --model mlp --out "$PL-wrong" --split rows:3 --check-wasm "$SAW" > "$PL-wrong.log" 2>&1
    rc=$?
    set -e
    if [ "$rc" -eq 3 ] && [ ! -e "$PL-wrong" ]; then
      echo "split-plan-check PASS (--split best and --check-wasm: heat, wave (issue #411) and network plans run on simulated boards before they are written; a plan for another build is refused, exit 3, nothing written)"
    else
      cat "$PL-wrong.log"; echo "split-plan-check FAIL (a network plan on the heat build must be refused with exit 3; got $rc)"; fail=1
    fi
  else
    cat "$PL-best.log" "$PL-mlpbest.log" "$PL-wave.log" 2>/dev/null; echo "split-plan-check FAIL (issue #409)"; fail=1
  fi
else
  cat "$PL.log"; echo "split-plan       FAIL"; fail=1
fi

echo "== [45] a diverged run is its own outcome (issue #76) =="
expect_diverged() { # name, command... (exit code 2, a DIVERGED line, no value differing where neither is a NaN)
  local name="$1"; shift
  local out code=0
  out="$("$@" 2>/dev/null)" || code=$?
  local line; line="$(printf '%s\n' "$out" | grep -E "DIVERGED" | tail -n 1 || true)"
  printf '%-16s exit %s, %s\n' "$name" "$code" "$line"
  case "$code:$line" in 2:*"; 0 values differ where neither is a NaN"*) ;; *) fail=1 ;; esac
}
expect_diverged "1d-diverged" "$SIM1" --wasm "$W1" --nodes 4 --points 33 --steps 400 --dt 0.01 --allow-unstable --quiet
expect_diverged "2d-diverged" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 600 --dt 0.01 --allow-unstable
expect_pass "2d-unstable-20" "$SIM2" --wasm "$W2" --quiet --px 2 --py 2 --steps 20 --dt 0.01 --allow-unstable

echo "== [46] partitioners compared on Dyne's cases (dyne-split-compare, issue #355) =="
if cargo run -q --release -p dyne-split --bin dyne-split-compare > target/ci-split-compare.md 2> target/ci-split-compare.log \
   && diff -u <(tr -d '\r' < crates/dyne-split/tests/compare.md) <(tr -d '\r' < target/ci-split-compare.md) > target/ci-split-compare.diff; then
  # (a Windows checkout may give the pinned files CRLF line ends)
  if diff -q <(grep '^|' docs/research/2026-12-14-partitioner-comparison.md | tr -d '\r') <(tr -d '\r' < crates/dyne-split/tests/compare.md) > /dev/null \
     && diff -q <(target/release/dyne-split-compare${EXE} --ops-per-point heat2d | tr -d '\r') \
                <(tr -d '\r' < crates/dyne-split/tests/compare-heat2d.md) > /dev/null; then
    echo "split-compare    PASS ($(grep -c '^| [gn]' target/ci-split-compare.md) rows, $(grep -c '| yes |$' target/ci-split-compare.md) bit-exact, equal the pinned table and the research note; the table with measured instructions per point (heat2d, issue #395) equals its pinned copy)"
  else
    echo "split-compare    FAIL (the research note's table differs from crates/dyne-split/tests/compare.md)"; fail=1
  fi
else
  cat target/ci-split-compare.log target/ci-split-compare.diff; echo "split-compare    FAIL (the table changed)"; fail=1
fi
PRED=$(cargo run -q --release -p dyne-split --bin dyne-split-compare -- --predict --grid 41 --devices 4 --us-per-point 67 --rtt-ms 4 2>&1 || true)
# issue #455: greedy:4 and multilevel:4 within the boards' neighbour limit are predicted too; under the overlapped
# model greedy's diagonal cut comes first, under the sequential one rect:1x4
if printf '%s\n' "$PRED" | grep -q '^fastest, sequential: rect:1x4 ' && printf '%s\n' "$PRED" | grep -q '^fastest, overlapped: greedy:4 ' \
   && printf '%s\n' "$PRED" | grep -q '^| rect:2x2 ' && printf '%s\n' "$PRED" | grep -q '^| multilevel:4 '; then
  echo "split-predict    PASS (boards' figures: sequential puts rect:1x4 first, overlapped greedy:4; rect:2x2 and multilevel:4 listed)"
else
  printf '%s\n' "$PRED"; echo "split-predict    FAIL (the order of the shapes changed)"; fail=1
fi

echo "== [47] the bit-exact conditions document cites existing checks (issue #365) =="
if [ -n "$PY" ]; then
  if OUT=$("$PY" scripts/tests/check_bit_exact_doc.py 2>&1); then
    echo "bit-exact-doc    PASS ($OUT)"
  else
    printf '%s\n' "$OUT"; echo "bit-exact-doc    FAIL"; fail=1
  fi
else
  echo "bit-exact-doc    SKIP (no Python)"
fi

echo "== [48] distance sensors that move per step, split = single (issue #369) =="
WS="crates/sdf2d-grid-actor/target/wasm32-unknown-unknown/release/sdf2d_grid_actor.wasm"
expect_pass "movesensor-2x2" "$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6_movesensor.txt --px 2 --py 2 --steps 120 --quiet
expect_pass "movesensor-3x2" "$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6_movesensor.txt --px 3 --py 2 --steps 120 --loss 0.15 --lat-ms 5 --seed 4 --quiet
# issue #373: a device leaving or failing with the shape solver, with static and with moving sensors, equals the same
# blocks run in lockstep with the same schedule (frames and sensor poses fed by owner in both)
expect_pass "shape-leave"      "$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6.txt --px 3 --py 2 --steps 120 --leave 4@40 --loss 0.1 --lat-ms 3 --seed 2 --quiet
expect_pass "movesensor-leave" "$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6_movesensor.txt --px 2 --py 2 --steps 120 --leave 1@50 --quiet
expect_pass "movesensor-fail"  "$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6_movesensor.txt --px 2 --py 2 --steps 120 --fail 3@60 --quiet
# issue #370: free cells left by a moving sensor are not counted as surface; the score is like the static scene's
MEAN=$("$SIM2" --wasm "$WS" --scene crates/dyne-sim2d/scenes/room6_movesensor.txt --px 2 --py 2 --steps 120 --quiet \
       | sed -n 's/^shape: surface points [0-9]* | |phi-truth| mean \([0-9.]*\) m.*/\1/p')
if [ -n "$MEAN" ] && awk -v m="$MEAN" 'BEGIN { exit !(m < 0.02) }'; then
  echo "movesensor-score PASS (mean |phi-truth| $MEAN m < 0.02 m)"
else
  echo "movesensor-score FAIL (mean |phi-truth| '$MEAN' m, want < 0.02 m; issue #370)"; fail=1
fi

echo "== [49] instruction count per node and step: wasmi fuel in the perf log (issue #375) =="
FD=target/ci-fuel; rm -rf "$FD"; mkdir -p "$FD"
# issue #386: fuel counts the instructions of the compiled .wasm, so it depends on the compiler (phot#59). The fuel
# checks build the heat and wave solvers with one pinned toolchain into their own directory; the rest of the
# repository keeps the default toolchain. CI installs it (.github/workflows/ci.yml) and sets REQUIRE_FUEL_TOOLCHAIN=1.
FUEL_TOOLCHAIN=1.97.0
FUEL_CARGO=()
if rustup run "$FUEL_TOOLCHAIN" rustc --version >/dev/null 2>&1; then
  FUEL_CARGO=(rustup run "$FUEL_TOOLCHAIN" cargo)
elif rustc --version 2>/dev/null | grep -q "^rustc $FUEL_TOOLCHAIN "; then
  FUEL_CARGO=(cargo)
fi
FUEL_OK=0
if [ "${#FUEL_CARGO[@]}" -gt 0 ]; then
  FUEL_OK=1
  for c in heat2d wave2d; do
    if ! (cd "crates/${c}-actor" && "${FUEL_CARGO[@]}" build -q --release --target wasm32-unknown-unknown \
          --target-dir "../../target/fuel-wasm/$c"); then FUEL_OK=0; fi
  done
fi
FW_HEAT=target/fuel-wasm/heat2d/wasm32-unknown-unknown/release/heat2d_actor.wasm
FW_WAVE=target/fuel-wasm/wave2d/wasm32-unknown-unknown/release/wave2d_actor.wasm
if [ "$FUEL_OK" -eq 0 ]; then
  if [ "${REQUIRE_FUEL_TOOLCHAIN:-0}" = "1" ]; then
    echo "fuel-toolchain   FAIL (rustc $FUEL_TOOLCHAIN with wasm32-unknown-unknown is required; issue #386)"; fail=1
  else
    echo "fuel-toolchain   SKIP (rustc $FUEL_TOOLCHAIN not installed: rustup toolchain install $FUEL_TOOLCHAIN --target wasm32-unknown-unknown; steps 49 and 50 skipped)"
  fi
else
  FUEL_WANT="fuel (wasmi, dyne_step): split 6246650 (per node [1626750, 1563950, 1558050, 1497900]) | single 5459300"
  f1=$("$SIM2" --wasm "$FW_HEAT" --quiet --px 2 --py 2 --steps 50 --loss 0.1 --seed 3 --perf-log "$FD/a.jsonl" | grep '^fuel (wasmi' || true)
  f2=$("$SIM2" --wasm "$FW_HEAT" --quiet --px 2 --py 2 --steps 50 --loss 0.1 --seed 3 --perf-log "$FD/b.jsonl" | grep '^fuel (wasmi' || true)
  f3=$("$SIM2" --wasm "$FW_HEAT" --quiet --px 2 --py 2 --steps 50 --loss 0.3 --lat-ms 7 --seed 9 --perf-log "$FD/c.jsonl" | grep '^fuel (wasmi' || true)
  fc=$("$SIM2" --wasm "$FW_HEAT" --quiet --px 2 --py 2 --steps 1 --perf-log "$FD/d.jsonl" | grep '^fuel compiler' | tr -d '\r' || true)
  steps_fuel() { grep '"k":"step"' "$1" | sed -E 's/"t0".*"fuel"/"fuel"/' | sort; }
  if [ "$f1" = "$FUEL_WANT" ] && [ "$f2" = "$FUEL_WANT" ] && [ "$f3" = "$FUEL_WANT" ] \
     && [ "$(steps_fuel "$FD/a.jsonl")" = "$(steps_fuel "$FD/b.jsonl")" ] \
     && [ "$(steps_fuel "$FD/a.jsonl")" = "$(steps_fuel "$FD/c.jsonl")" ] \
     && [ "$(grep -c '"fuel":' "$FD/a.jsonl")" -eq 200 ] \
     && case "$fc" in "fuel compiler: rustc $FUEL_TOOLCHAIN "*) true ;; *) false ;; esac \
     && head -1 "$FD/a.jsonl" | grep -q "\"wasm_rustc\":\"$FUEL_TOOLCHAIN "; then
    echo "perf-fuel        PASS (rustc $FUEL_TOOLCHAIN; 200 step lines; repeatable, independent of loss and latency; split 6246650, single 5459300; compiler named in the report and the log)"
  else
    printf '%s\n%s\n%s\n%s\n' "$f1" "$f2" "$f3" "$fc"; echo "perf-fuel        FAIL (want: $FUEL_WANT, built by rustc $FUEL_TOOLCHAIN)"; fail=1
  fi
  # issue #377: the wave solver swaps only the block it uses, so a 32x32 block costs about 0.1 M instructions per
  # step, not 0.9 M (the whole fixed-capacity arrays were swapped before)
  WF=$("$SIM2" --wasm "$FW_WAVE" --quiet --nx 32 --ny 32 --px 1 --py 1 --steps 20 --perf-log "$FD/w.jsonl" \
       | grep '^fuel (wasmi' || true)
  if [ "$WF" = "fuel (wasmi, dyne_step): split 2086720 (per node [2086720]) | single 2086720" ]; then
    echo "perf-fuel-wave   PASS (32x32, 20 steps: 2086720 instructions; no whole-array swap)"
  else
    echo "$WF"; echo "perf-fuel-wave   FAIL (want 2086720 instructions; issue #377)"; fail=1
  fi
fi

echo "== [50] instructions per step of the heat and wave solvers, for dyne-split (issue #379) =="
IDATA=crates/dyne-split/data/instructions.txt
if [ "$FUEL_OK" -eq 0 ]; then
  echo "instructions     SKIP (needs rustc $FUEL_TOOLCHAIN, see step 49)"
elif ! grep -q "^# compiler: rustc $FUEL_TOOLCHAIN " "$IDATA"; then
  echo "instructions     FAIL ($IDATA names another compiler than rustc $FUEL_TOOLCHAIN; re-measure; issue #386)"; fail=1
else
  ibad=0; irows=0
  while read -r solver nx ny steps want; do
    case "$solver" in ''|'#'*) continue ;; esac
    want=${want%$'\r'}  # a checkout with CRLF line ends (Windows)
    extra=""; [ "$solver" = heat2d ] && extra="--alpha 0.0001"
    # shellcheck disable=SC2086
    got=$("$SIM2" --wasm "target/fuel-wasm/${solver}/wasm32-unknown-unknown/release/${solver}_actor.wasm" --quiet \
          --nx "$nx" --ny "$ny" $extra --px 1 --py 1 --steps "$steps" --perf-log "$FD/i.jsonl" | sed -n 's/.*| single //p' | tr -d '\r')
    irows=$((irows + 1))
    if [ "$got" != "$want" ]; then echo "  $solver ${nx}x${ny}: got '$got', want $want"; ibad=1; fi
  done < "$IDATA"
  if [ "$ibad" -eq 0 ] && [ "$irows" -ge 12 ]; then
    echo "instructions     PASS (rustc $FUEL_TOOLCHAIN; $irows block shapes give the counts in $IDATA)"
  else
    echo "instructions     FAIL (a solver's instruction count changed: re-measure $IDATA and refit dyne_split::instructions; issue #379)"; fail=1
  fi
fi

echo "== [51] one call to split, run and check a problem: the PC-only example (issue #381) =="
EX_WANT=crates/dyne-split/examples/split_heat_on_pc.txt
EX_GOT=$(cargo run -q -p dyne-split --example split_heat_on_pc 2>&1 | tr -d '\r' || true)
if [ "$EX_GOT" = "$(tr -d '\r' < "$EX_WANT")" ] \
   && [ "$(printf '%s\n' "$EX_GOT" | grep -c 'bit-exact with the single-device run: yes')" -eq 2 ] \
   && printf '%s\n' "$EX_GOT" | grep -q '^virtual network: .* [1-9][0-9]* attempts lost .* [1-9][0-9]* arrived out of order'; then
  echo "split-and-run    PASS (example output equals $EX_WANT; bit-exact: yes, with threads and over a lossy, reordering virtual network)"
else
  printf '%s\n' "$EX_GOT"; echo "split-and-run    FAIL (want the output in $EX_WANT; issue #381)"; fail=1
fi

echo "== [52] guide: split your own model, a ring of oscillators (issue #383) =="
RW=crates/dyne-split/examples/split_ring_oscillators.txt
RB=crates/dyne-split/examples/split_ring_oscillators_broken.txt
R_GOT=$(cargo run -q -p dyne-split --example split_ring_oscillators 2>&1 | tr -d '\r' || true)
B_GOT=$(cargo run -q -p dyne-split --example split_ring_oscillators -- --broken 2>&1 | tr -d '\r' || true)
if [ "$R_GOT" = "$(tr -d '\r' < "$RW")" ] && [ "$B_GOT" = "$(tr -d '\r' < "$RB")" ] \
   && printf '%s\n' "$R_GOT" | tail -1 | grep -q 'single-device run: yes' \
   && printf '%s\n' "$B_GOT" | grep -q '^first difference: after step' \
   && printf '%s\n' "$B_GOT" | tail -1 | grep -q 'single-device run: no'; then
  echo "guide-ring       PASS (outputs equal $RW and $RB: bit-exact, and the broken model's first difference named)"
else
  printf '%s\n----\n%s\n' "$R_GOT" "$B_GOT"; echo "guide-ring       FAIL (want the outputs in $RW and $RB; issue #383)"; fail=1
fi

echo "== [53] a small control network split with dyne-split: erg's leg-policy shape (issue #391) =="
LW=crates/dyne-split/examples/split_leg_policy.txt
L_GOT=$(cargo run -q -p dyne-split --example split_leg_policy 2>&1 | tr -d '\r' || true)
if [ "$L_GOT" = "$(tr -d '\r' < "$LW")" ] \
   && [ "$(printf '%s\n' "$L_GOT" | grep -c "inference bit for bit: yes")" -eq 2 ] \
   && ! printf '%s\n' "$L_GOT" | grep -q 'single-device run: no'; then
  echo "leg-policy       PASS (output equals $LW; both runs equal mlp-core's unsplit inference bit for bit)"
else
  printf '%s\n' "$L_GOT"; echo "leg-policy       FAIL (want the output in $LW; issue #391)"; fail=1
fi

echo "== [54] a 3D grid through split_and_run (issue #393) =="
H3=crates/dyne-split/examples/split_heat3d_on_pc.txt
H3_GOT=$(cargo run -q -p dyne-split --example split_heat3d_on_pc 2>&1 | tr -d '\r' || true)
if [ "$H3_GOT" = "$(tr -d '\r' < "$H3")" ] \
   && [ "$(printf '%s\n' "$H3_GOT" | grep -c 'single-device run: yes')" -eq 2 ]; then
  echo "split-heat3d     PASS (output equals $H3; both runs bit-exact, including a split along z)"
else
  printf '%s\n' "$H3_GOT"; echo "split-heat3d     FAIL (want the output in $H3; issue #393)"; fail=1
fi

echo "== [55] splits that must fit in small memories (issue #399) =="
SR=crates/dyne-split/examples/split_on_small_ram.txt
SR_GOT=$(cargo run -q --release -p dyne-split --example split_on_small_ram 2>&1 | tr -d '\r' || true)
if [ "$SR_GOT" = "$(tr -d '\r' < "$SR")" ] \
   && printf '%s\n' "$SR_GOT" | grep -q '^candidate 0 rejected: device 0 needs 300.0 KiB of memory and has 130.0 KiB$' \
   && printf '%s\n' "$SR_GOT" | tail -1 | grep -q 'single-device run: yes'; then
  echo "small-ram        PASS (output equals $SR; rejected candidates named with the memory they lack; bit-exact)"
else
  printf '%s\n' "$SR_GOT"; echo "small-ram        FAIL (want the output in $SR; issue #399)"; fail=1
fi

echo "== [56] a graph split by body structure: per-leg control (issue #401) =="
SB=crates/dyne-split/examples/split_by_body.txt
SB_GOT=$(cargo run -q -p dyne-split --example split_by_body 2>&1 | tr -d '\r' || true)
if [ "$SB_GOT" = "$(tr -d '\r' < "$SB")" ] \
   && printf '%s\n' "$SB_GOT" | grep -q 'candidate per leg (each controller on its leg): .* 608 bytes between devices' \
   && [ "$(printf '%s\n' "$SB_GOT" | grep -c 'single-device run: yes')" -eq 2 ]; then
  echo "split-by-body    PASS (output equals $SB; per leg 608 bytes per step, as #367; bit-exact with threads and over a lossy network)"
else
  printf '%s\n' "$SB_GOT"; echo "split-by-body    FAIL (want the output in $SB; issue #401)"; fail=1
fi

echo "== [57] a split chosen on the PC, run as split-actor.wasm on simulated boards (issue #405) =="
# the library's own tests of the simulated boards need the .wasm builds of step 44: run them here, none skipped
# (heat, waves and the network; leave and rejoin against run_schedule, issue #417)
if BT=$(cargo test -q -p dyne-split --lib boards_sim 2>&1) && printf '%s\n' "$BT" | grep -q 'test result: ok' \
   && ! printf '%s\n' "$BT" | grep -q 'not built: skipped'; then
  echo "boards-sim-tests PASS ($(printf '%s\n' "$BT" | grep -o '[0-9]* passed' | head -1); none skipped: heat, waves, network, one call, leave and rejoin)"
else
  printf '%s\n' "$BT"; echo "boards-sim-tests FAIL (issue #417)"; fail=1
fi
SS=crates/dyne-split/examples/split_on_simulated_boards.txt
SS_GOT=$(cargo run -q -p dyne-split --example split_on_simulated_boards 2>&1 | tr -d '\r' || true)
if [ "$SS_GOT" = "$(tr -d '\r' < "$SS")" ] \
   && printf '%s\n' "$SS_GOT" | grep -q '^every board reports its expected checksum: yes$' \
   && printf '%s\n' "$SS_GOT" | grep -q '^the boards. field equals the PC run bit for bit: yes$' \
   && [ "$(printf '%s\n' "$SS_GOT" | grep -c '^every board reports its expected checksum: yes$')" -eq 2 ] \
   && printf '%s\n' "$SS_GOT" | grep -q "^the boards' output equals mlp-core's unsplit inference bit for bit: yes$" \
   && printf '%s\n' "$SS_GOT" | grep -q "^the wave's boards report their expected checksums and equal the PC run: yes$"; then
  echo "simulated-boards PASS (output equals $SS; heat, a network, and waves in one call (split_and_run_on_boards, #413): every board's checksum as expected over a lossy network; bit-exact with the PC and mlp-core)"
else
  printf '%s\n' "$SS_GOT"; echo "simulated-boards FAIL (want the output in $SS; issue #405)"; fail=1
fi
# issue #439: the small example for a first user (heat and the network, one call each): its bit checks, the memory
# per board and the step summaries. The step times depend on the compiler, so only these lines are checked
QS_GOT=$(cargo run -q --release -p dyne-split --example boards_quickstart 2>&1 | tr -d '\r' || true)
if [ "$(printf '%s\n' "$QS_GOT" | grep -c "bit check: every board's checksum as expected: yes; the boards' field equals the PC run: yes")" -eq 2 ] \
   && [ "$(printf '%s\n' "$QS_GOT" | grep -c '^  memory: 128 KiB per board for the solver (130 KiB free, placeholder)$')" -eq 2 ] \
   && [ "$(printf '%s\n' "$QS_GOT" | grep -c '^  steps (shared channel, 1 % loss, placeholders): median ')" -eq 2 ] \
   && ! printf '%s\n' "$QS_GOT" | grep -q 'panicked'; then
  echo "boards-quickstart PASS (heat and the network in one call each: bit checks, memory per board, step summaries)"
else
  printf '%s\n' "$QS_GOT"; echo "boards-quickstart FAIL (issue #439)"; fail=1
fi
# issue #463: the hardware day's one command per split run. Its summary of a run directory (the boards' MQTT perf
# batches, result.json, the plan) must equal the summary of the same records as one log (step 24's log, step 44's plan),
# and --dry-run must name the plan, boards and summary steps
HW=target/ci-hwday
if [ -z "$PY" ]; then
  echo "hwday-split      FAIL (no Python 3.8+ found)"; fail=1
elif [ ! -f target/ci-perf.jsonl ] || [ ! -f target/ci-split-plan/expected.txt ]; then
  echo "hwday-split      FAIL (needs the logs of steps 24 and 44)"; fail=1
elif "$PY" scripts/tests/check_hwday_split.py target/ci-perf.jsonl target/ci-split-plan "$HW" > "$HW.log" 2>&1 \
     && "$PY" scripts/hwday_split.py run --split rect:2x2 --nodes 1,2,3,4 --broker 127.0.0.1 --out "$HW-dry" --dry-run \
        > "$HW-dry.log" 2>&1 \
     && grep -q 'dyne-split-plan' "$HW-dry.log" && grep -q 'wave2d_cluster.py' "$HW-dry.log"; then
  echo "hwday-split      PASS ($(tail -n 1 "$HW.log"))"
else
  cat "$HW.log" "$HW-dry.log" 2>/dev/null; echo "hwday-split      FAIL (issue #463)"; fail=1
fi

# issue #459: one board's heat plan as native Rust, under wasmi and under wasmtime: the same CRC-32 (the times are
# printed, not checked)
RT_GOT=$(cargo run -q --release -p dyne-split --example runtime_compare -- target/ci-runtime-cfg.json 2>&1 | tr -d '\r' || true)
if printf '%s\n' "$RT_GOT" | grep -q '^native and wasmi give the expected CRC-32: yes$'; then
  if [ -n "$PY" ] && "$PY" -c "import wasmtime" > /dev/null 2>&1; then
    if RT_WT=$("$PY" scripts/runtime_compare_wasmtime.py target/ci-runtime-cfg.json crates/split-actor/target/wasm32-unknown-unknown/release/split_actor.wasm 2>&1); then
      echo "runtime-compare  PASS (native Rust, wasmi and wasmtime give the expected CRC-32; times on this machine: $(printf '%s\n' "$RT_GOT" "$RT_WT" | grep -o '[0-9.]* us per step' | tr '\n' ' '))"
    else
      printf '%s\n' "$RT_WT"; echo "runtime-compare  FAIL (wasmtime; issue #459)"; fail=1
    fi
  elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
    echo "runtime-compare  FAIL (wasmtime is required here)"; fail=1
  else
    echo "runtime-compare  PASS (native Rust and wasmi give the expected CRC-32; wasmtime not installed, skipped)"
  fi
else
  printf '%s\n' "$RT_GOT"; echo "runtime-compare  FAIL (issue #459)"; fail=1
fi

echo "== [58] compute time on simulated boards from instruction counts (issue #419) =="
# the instruction counts are pinned for split-actor built with the fuel checks' toolchain (step 49, issue #386)
PB=crates/dyne-split/examples/predict_board_steps.txt
if [ "$FUEL_OK" -eq 0 ]; then
  echo "predict-steps    SKIP (needs rustc $FUEL_TOOLCHAIN, see step 49)"
elif (cd crates/split-actor && "${FUEL_CARGO[@]}" build -q --release --target wasm32-unknown-unknown --target-dir ../../target/fuel-wasm/split-actor) \
   && PB_GOT=$(cargo run -q -p dyne-split --example predict_board_steps -- target/fuel-wasm/split-actor/wasm32-unknown-unknown/release/split_actor.wasm 2>&1 | tr -d '\r') \
   && [ "$PB_GOT" = "$(tr -d '\r' < "$PB")" ]; then
  echo "predict-steps    PASS (rustc $FUEL_TOOLCHAIN; instructions per step by board and the predicted step time equal $PB)"
else
  printf '%s\n' "${PB_GOT:-}"; echo "predict-steps    FAIL (want the output in $PB; issue #419)"; fail=1
fi

echo "== [60] a network too big for one small device, split across smaller ones (issue #469) =="
LD=crates/dyne-split/examples/split_ladder.txt
LD_GOT=$(cargo run -q --release -p dyne-split --example split_ladder 2>&1 | tr -d '\r' || true)
if [ "$LD_GOT" = "$(tr -d '\r' < "$LD")" ] \
   && [ "$(printf '%s\n' "$LD_GOT" | grep -c 'bit-exact: yes$')" -eq 18 ] \
   && printf '%s\n' "$LD_GOT" | grep -q 'heat .*bit for bit: yes$'; then
  echo "split-ladder     PASS (output equals $LD; 18 runs: structure-aware splits, baselines, central/edge/shared; all equal mlp-core's unsplit inference bit for bit)"
else
  printf '%s\n' "$LD_GOT"; echo "split-ladder     FAIL (want the output in $LD; issue #469)"; fail=1
fi

if [ "$fail" -ne 0 ]; then echo "CI CHECK FAILED"; exit 1; fi
echo "ALL CHECKS PASSED"
