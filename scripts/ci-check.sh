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
#   7. hardware-input replay: a synthetic IMU record replays bit for bit (the range-frame replay with the shape grid
#      solver moved to biot with the digital twin, issue #331);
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
#  15. tutorial solver (examples/decay1d-actor, docs/en/tutorial.md): built as written in the tutorial, it must
#      give "RESULT: PASS (bit-exact)" split over 4 devices, and over 8 devices with 10% loss, delay and one
#      device replaced while running (issue #7)
#      Also (issue #269): the tutorial's step-5 variant with the left border's terms reordered must FAIL, and
#      scripts/field1d_compare.py (the 1D device-vs-simulator comparison) must PASS on a record made from a 4-device
#      simulator run and FAIL when one value of it is changed by one unit in the last place.
#  16. API documentation of the core crates (dyne-wire, dyne-core, dyne-native, dyne-export, dyne-split): cargo doc with
#      warnings as errors, so broken links and undocumented public items fail (issue #7)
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
#  27. IMU fusion run on the devices (scripts/imu_fusion_run.py selftest, issue #194): the 7-device chain's
#      configurations on fixed values, and the documented hw_replay.py check command on a simulated record whose
#      actor_setup has the firmware's form of those configurations (ALL PASS, no setup difference).
#  28. noise of the fused angular rate against the number of devices (scripts/imu_noise_vs_devices.py, issue #240):
#      from the 2026-11-21 record, the mean noise of all sets of 1-7 devices equals pinned values (needs numpy).
#  29. central load against the number of devices (scripts/central_load.py, issue #246): for N = 4 and 16 devices
#      of the 2D heat solver in dyne-sim2d, the per-device neighbour traffic and the PC's monitoring traffic of PENA's
#      form, and the PC's traffic of the central form, equal pinned values (wall times are not checked).
#  31. host compile check of the bench firmware (bench-c5/main/bench.c, issue #156): the host C compiler with
#      -fsyntax-only against the stub ESP-IDF and WAMR headers in scripts/fw-stubs/, with ESP-IDF's error flags
#      (-Werror=all, unused code only warned), for the Kconfig defaults, AOT on, and the optional parts off. Catches
#      errors such as a function used before it is defined; it does not replace idf.py build. Skipped when no C
#      compiler is found (required on Linux in CI) and on Windows.
#  32. layouts for the nodes' small wave2d actor (scripts/wave2d_cluster.py check-layout, issue #83): 2x2, 4x2 and 4x4
#      fit; 1x1, 2x1 and 3x1 are refused with exit code 2 and a message naming the 48-point limit; the limits in the
#      script equal SIDE_MAX and PAD_MAX of the small build in crates/wave2d-actor/src/lib.rs. Standard library only.
#  34. the first-flashing tool's tests (scripts/tests/test_first_flash.py, issues #1 and #84): synthetic boot logs
#      and esptool outputs, including the internal-RAM check after the services start and the CSV with the added
#      columns. Standard library only.
#  35. vibration field, device-side parts (crates/vib-core, issue #202): unit tests of the band filters, window
#      energies, onset, and the tap-location fit (10 fixed taps on a 3 x 3 layout, located within the 0.05 m grid);
#      the crate also builds for wasm32. The simulated floor that drives it (crates/dyne-native/tests/vibration_floor.rs:
#      samples identical over 1, 4 and 9 patches, 10 taps located within 0.25 m) runs with the unit tests of step 1.
#  38. the vibration solver (crates/vib-actor, issue #202): builds the WebAssembly file, then its tests compare every
#      window's band energies, peak and onset with vib-core called directly, and the WebAssembly build with the
#      native one, bit for bit (through wasmi). Nine devices on a 3 x 3 grid exchange through their mailboxes: three taps
#      are each located by exactly one device within 0.25 m, equal to vib-core's fit, and nine WebAssembly devices
#      give the same bits as nine native ones. The simulated floor of step 35 also drives the nine devices: its 10
#      taps are each located within 0.25 m, and WebAssembly equals native. Steps 36 and 37 are in pull requests #273 and #275.
#  39. slide-size figures from published records (scripts/report_figures.py, issue #204): the script makes the IMU
#      noise figure from the 2026-11-21 record and the error-bound figure without error (the room twin's figures moved
#      to biot, issue #331). Needs numpy and matplotlib (required when REQUIRE_NUMPY=1, CI).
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
#      dyne-split-plan --split best --devices 4 --check-wasm (issue #409; --devices since #561) runs the heat, wave (#411) and network plans on simulated boards
#      (split-actor.wasm over a lossy network) before writing them, and refuses a plan for another build (exit 3).
#      dyne-split-plan --split multilevel:9 (issue #453) keeps all 9 boards within node-esp32's 4 neighbours, checked on
#      simulated boards.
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
#  59. heat solver nudged toward point readings (--temp-sensors, issue #96, kept in dyne after the room tutorial moved
#      to biot, issue #331): five readings on the plain 33x33 grid, a 3x2 split with loss and latency, nudged every
#      5 steps, equals the single-device run bit for bit with the pinned CRC-32 43d29ef2 (A4 and A6 of
#      docs/2026-12-12-bit-exact-conditions.md).
#  60. a network too big for one small device, split across smaller ones (issue #469): the example split_ladder prints
#      exactly crates/dyne-split/examples/split_ladder.txt: two networks (48-48-48-16 and erg's 67-48-48-8) on four
#      sets of devices with placeholder figures, each on the fewest devices that hold the structure-aware layer-row
#      split, greedy and multilevel as the baseline, and a central GPU PC with three boards (all central, all edge,
#      shared); all 18 runs equal mlp-core's unsplit inference bit for bit, and a heat sanity line.
#  61. splits read from a model's own structure (issue #472): the example split_from_structure prints exactly
#      crates/dyne-split/examples/split_from_structure.txt: a quadruped's joint tree read from MJCF and erg's leg
#      network read from its .dynm, each split by its structure (per limb; rows, and whole layers) and by greedy and
#      multilevel as the baseline, every run bit-exact; the MJCF reader's own tests are in step 1.
#  62. sharing with a central machine in the split decision (issue #473): the example split_central_edge prints exactly
#      crates/dyne-split/examples/split_central_edge.txt: a network and a heat field whose sensor readings belong to a
#      household, each all central, all edge and shared, next to a home PC (in the household) and a cloud GPU
#      (outside it); sending readings to the cloud is refused, the cost model chooses among the allowed, every run is
#      bit-exact. The candidates' own tests are in step 1 (dyne_split::central).
#  63. classical or learned solver per region in the split decision (issue #474): the example split_solver_choice prints
#      exactly crates/dyne-split/examples/split_solver_choice.txt: with the learned solver's defect measured in step 23,
#      a strict accuracy target refuses it in every region and a looser one allows it; the module's tests (step 1)
#      cover a region where it is chosen.
#  64. structure-aware splits against greedy and multilevel, judged by the design record
#      docs/design/2026-12-18-structure-aware-split-measures.md (issue #472): the example split_compare_structure prints
#      exactly crates/dyne-split/examples/split_compare_structure.txt: five cases on boards (heat, waves, a quadruped,
#      two networks), every split bit-exact, the counted measures, the verdicts on H1-H4, and robustness (R) under
#      30 % loss over 5 seeds, reported without a hypothesis.
#  65. G1's 3D airflow split into regions (issue #487, design record docs/design/2026-12-18-g1-room-airflow.md,
#      condition P3a): dyne-native-flow3d on the room at 64x48x32 for 60 steps, as 1, 2, 8 and 27 regions with
#      different worker counts and queue seeds (the last with the regions on disk), gives the same SHA-256 of the
#      final state every time, equal to the pinned 49c526e5..., and every value is finite; a disk run stopped at
#      step 30 and continued with --resume gives the same digest.
#  66. G1's three-way comparison at the coarse size in simulation (issue #487 with #486's placement): the example
#      g1_three_way prints exactly crates/dyne-native/examples/g1_three_way.txt: the room at 32x24x12 split by
#      walls and places, by places only, by multilevel, and all central, with bytes, byte-hops, hops, memory and
#      neighbours; every split that runs as devices is bit-exact against the single run.
#  67. G1's condition P0 (issue #487): the example g1_duct_order prints exactly
#      crates/dyne-native/examples/g1_duct_order.txt: the airflow solver against fully developed square-duct flow
#      (body force, periodic duct axis) at 8, 16 and 32 cells, with observed orders in [1.8, 2.2].
#  68. raw data or summaries (issue #503, design record docs/design/2026-12-19-raw-data-or-summaries.md): the example
#      raw_or_summary prints exactly crates/dyne-split/examples/raw_or_summary.txt: device bytes and energy against the
#      raw size per device, erg's leg and phot's room placed, the analytic crossovers equal to the swept ones, and the
#      verdicts on RS-H1 to RS-H4 with placeholder energy until #247.
#  69. G7's small split training (issue #502): the example g7_split_train prints exactly
#      crates/dyne-native/examples/g7_split_train.txt: a learned heat stencil trained over 1, 2, 4 and 8 threads with
#      the gradient folded along the chain of devices in region order; the parameters' SHA-256 is the same for every
#      device count (T-H1), and the bytes counted from the messages equal the formula (T-H2).
#  70. the slower exchange across weak cut faces (issue #486, design record
#      docs/design/2026-12-22-coupling-time-scales-slow-exchange.md): the example slow_exchange prints exactly
#      crates/dyne-native/examples/slow_exchange.txt: naive and conservative stale exchanges, k = 4 and 8, weak and strong
#      walls, uniform intervals (refused when k*r > 1/2) and per-face intervals (min(k, floor(1/(2r)))), every run that
#      is not refused equal to its same-schedule single run, and the verdict on CT-H4.
#  71. the split set-up's summaries (issue #473): the example split_summary prints exactly
#      crates/dyne-native/examples/split_summary.txt: per-region summaries (mean, plain and exact totals) every k
#      steps for 1x1, 2x1, 2x2 and 4x4 regions, the devices' summaries equal one machine's (SU-H1), the exact room total
#      the same bits for every partitioning (SU-H2), and the drift under the slower exchange (SU-H4).
#  72. #473's three set-ups costed side by side: the example split_three_setups prints exactly
#      crates/dyne-native/examples/split_three_setups.txt: all central, all on site and split (summaries every 1, 4, 8
#      steps) for a heat room next to a home PC and next to a cloud machine, with bytes, operations, the age of the
#      central device's view, the boards' energy (placeholders), the constraints, and the choice among the allowed.
#  73. #486's comparison on heat with walls: the example walls_comparison prints exactly
#      crates/dyne-native/examples/walls_comparison.txt: placement and physics, multilevel and all central on a room
#      with an insulating and a weak wall, every step and with per-face intervals, the measures H, DH, M, W, A, SM, X,
#      the verdicts on PP-H1 to PP-H4, and every run equal to its same-schedule single run bit for bit.
#  74. classical and learned regions mixed in 2D (issue #474, step 2): the example mixed_solver_2d prints exactly
#      crates/dyne-native/examples/mixed_solver_2d.txt: G7's trained stencil on some regions of a 2D heat run, the
#      mixed run within the sum of its measured defects at every step (MX-H1), the split run equal to the one-machine
#      run bit for bit (MX-H2), and the per-region test against the measured bound (MX-H3, reported).
#  75. the stability limit of a mixed classical and learned chain in dyne-sim (issue #520, goal G4): L31 | F3 | L31
#      (theory/guarantee/mixed_limit_sim.py bracket, 2000 steps) is bounded at r = 0.55 and unstable at r = 0.58, the
#      bracket observed in the simulator. The checker predicts r* = 0.540, so r = 0.55 being bounded is the
#      refutation of G4-H1 for k = 3, kept as a regression check.
#  76. is the learned step linear? (issue #522): the example learned_linearity (dyne-core) drives one heat1d-pinn-actor
#      region against the checker's idealised step and prints exactly crates/dyne-core/examples/learned_linearity.txt:
#      homogeneity (LIN-H1), the interface response (LIN-H2) and the dependence on history (LIN-H3). Its inputs use
#      libm, not the host's sin, so that the output is the same on every OS (issue #524).
#  77. the learned actor's runs are the same bits on every OS (issue #524): a mixed and a learned 40-step dyne-sim run
#      with heat1d-pinn-actor give the pinned SHA-256 on Linux, macOS and Windows. It also prints the toolchain and the
#      wasm's sections: their bytes differ between hosts in the name and data sections, the code is the same.
#  78. does the learned step's measured interface response explain the gap in the stability limits? (issue #526):
#      theory/guarantee/measured_interface.py reproduces the checker's r* with c = 1 (FIT-H0) and moves every r*
#      toward the measured limit with the measured c (FIT-H1); the residuals and the best single c are printed.
#      Needs numpy (required when REQUIRE_NUMPY=1, CI). About two minutes.
#  79. G2 (issue #528): stokes's A2 heat model split into regions that exchange only with their neighbours; the
#      example g2_a2_split prints exactly crates/dyne-native/examples/g2_a2_split.txt: split equals one machine bit for
#      bit with the direct and the relayed halo schedules (L-H1), the relayed one within 4 neighbours (L-H2), the
#      traffic and the memory per device (L-H3, L-H4). Fixed-seed weights until stokes's trained model arrives.
#  80. from a trained network to a split run in one command (issue #531, G5): dyne-split-run on
#      crates/split-actor/models/test-67-48-48-8.dynm over 3 devices (the shorthand that generates a device map) prints
#      exactly crates/dyne-split/examples/dyne_split_run.txt, the split matched against that map, bit-exact; and
#      scripts/dyne_split_onnx.py runs an ONNX network built with onnx_check.py's helper through the same path, the
#      matched split and with --split all the four older forms, bit-exact (needs numpy and onnx; required when
#      REQUIRE_ONNX=1, CI). Issue #561 made the matched split the default.
#  81. G2 (issue #528) with stokes's trained A2 heat model: the example g2_a2_handoff prints exactly
#      crates/dyne-native/examples/g2_a2_handoff.txt: the handoff files (crates/dyne-native/tests/data/a2-heat/, from
#      stokes 80b5c0f, the corrected handoff with the fitted scales, #545) match their SHA-256, dyne's one step equals
#      stokes's output.f64 within 1e-12, and the split run
#      equals the one-machine run bit for bit with both halo schedules (L-H1, L-H2).
#  82. Dyne's splits against today's set-ups (issue #475): the example baselines_today prints exactly
#      crates/dyne-split/examples/baselines_today.txt: a network and a heat field, each with all to a cloud GPU, all on
#      the robot's GPU, and two structure-aware splits; bytes, delay, energy, GPU share, readings leaving the owner's
#      domain, and bit-exactness (8 runs bit-exact). Every device figure is a placeholder.
#  83. G1 P4 step 1, the airflow's border exchange for boards (issue #537): the example g1_board_exchange prints exactly
#      crates/dyne-native/examples/g1_board_exchange.txt: the coarse room (32x16x12) split 2x2, 4x2, 4x4 and 8x2, each
#      region sending only the populations that stream into its neighbours, through face neighbours only (at most 4),
#      in messages of at most 170 values; every split bit-exact against one region.
#  84. G1 P4 step 2, part 1 (issue #539): flow3d-core, the airflow's collision arithmetic and room shared by
#      dyne-native and the boards' solver, builds for wasm32-unknown-unknown without std (steps 65-67 and 83 check that
#      dyne-native's bits did not change; the workspace tests check room_cell against the room painted box by box).
#  85. G1 P4 step 2a (issue #539): the example g1_board_solver prints exactly
#      crates/dyne-native/examples/g1_board_solver.txt: the coarse room (32x16x12) run region by region the way a
#      board runs it (flow3d_core::board: plan derived on the board, collision in place, pushed exchange in phases,
#      streaming into a second array), split 2x2, 4x2, 4x4, 8x2 and 2x2x2, every split bit-exact against one region;
#      with the memory of the largest board.
#  86. G1 P4 step 2b (issue #539): crates/flow3d-actor, one board's region of the airflow as a WebAssembly solver on the
#      2D solver interface (the plan derived on the board, one airflow step as several firmware steps of at most 170
#      values per link): its tests run the built .wasm on simulated boards (4x4 and 8x2 of the coarse room 32x16x12,
#      and a smaller room with shuffled, stale and duplicated messages) and compare with flow3d::run bit for bit; the
#      device build (8 KiB stack) takes 3 pages of linear memory.
#  87. G1 P4 step 3 (issue #543): the example g1_boards_loss prints exactly
#      crates/dyne-native/examples/g1_boards_loss.txt: the coarse room (32x16x12) split 4x4 and 8x2 on 16 simulated
#      boards running flow3d-actor.wasm (built in step 86) over dyne_split::boards_sim's virtual network, without loss
#      and with 10 % of the attempts lost and sent again; every board's CRC-32 equals the one from flow3d::run.
#      Since issue #549 tau and the speed go as exact bits (CFG_BITS_HI, CFG_EXACT + key), and --write writes the 16
#      boards' configurations and expected.txt for the hardware day (#548): 16 files of at most 4096 bytes, in
#      dyne-split-plan's format, read back by wave2d_cluster.py, and scripts/hwday_airflow.py --dry-run prints the
#      day's three steps (issue #551).
#  88. G2's extra case, K layers per exchange (issue #553): the example g2_a2_klayers prints exactly
#      crates/dyne-native/examples/g2_a2_klayers.txt: stokes's trained A2 on the handoff field (128x128), 2x2, 4x4 and
#      8x8 regions, K = 1, 2, 3 (a K-wide halo exchanged once every K steps), the split equal to one machine bit for
#      bit after 1, 20 and 21 steps, with the exchanges, values, messages, neighbours and extra points reported.
#  89. G4 (issue #555): the learned step's measured linearisation (crates/dyne-core/examples/learned_jacobian.rs, its
#      table pinned in theory/guarantee/learned_jacobian.txt; one line is recomputed here and must equal the pin) in
#      theory/guarantee/measured_jacobian.py: the assembly with the idealised block gives the checker's r* (MJ-H0
#      held), and the fresh-start linearisation does not predict the simulator's limits (MJ-H1 refuted: it is
#      unstable at every r measured). The result is pinned: a change that flips either fails here.
#
# Usage (from the repository root):  bash scripts/ci-check.sh
#  90. unsupported ONNX operators stop with a structured error (issue #561): scripts/onnx_unsupported_check.py runs
#      scripts/onnx_import.py on a model with three unsupported operators and wants exit status 1, one line of JSON
#      on standard error with the code E_UNSUPPORTED_OP that lists every operator with its count and first node, and
#      no output file; the check itself is Rust (dyne-onnx-ops, crates/dyne-split/src/onnx_ops.rs). Needs numpy and
#      onnx; required when REQUIRE_ONNX=1 (CI).
#  91. dyne-core without the standard library (issue #561): `cargo build -p dyne-core --no-default-features` for
#      wasm32-unknown-unknown (the target this check already needs; a microcontroller target such as
#      thumbv7em-none-eabihf builds the same way).
#  92. the supported ONNX operators against the ONNX project's test data for single nodes (issue #561):
#      scripts/onnx_node_check.py runs dyne-onnx-run (crates/dyne-split/src/onnx_run.rs) on every node case of a
#      supported operator that the onnx package builds; none may fail, and the plain 32-bit cases of Gemm, MatMul,
#      Add, Relu, Tanh and Sigmoid must pass. Needs numpy and onnx; required when REQUIRE_ONNX=1 (CI).
#      On Linux also scripts/onnx_operator_audit.py: models of one node of every supported operator, for all number types and
#      many attributes, against ONNX Runtime on random inputs: equal or refused with an error code, never different.
#      And the same node cases through `dyne partition` and `dyne run --verify-single` on two devices (issue #648):
#      scripts/onnx_node_split.py compares every case's result with scripts/onnx_node_split.txt.
#  93. the one command and its Python package (issue #561): python/tests/test_dyne.py drives `dyne` through
#      python/dyne (partition, resource, analyze, run with the one-device check, verify) and compares the files with
#      those of the command itself; the errors arrive as DyneError with the command's code. Needs Python only.
#  94. a part of a model without an implementation of Dyne's own (issue #561): tests/fallback_{blocks,command}.rs with the
#      Cargo feature onnxruntime, which runs a block of two operators through ONNX Runtime (CPU, optimisations
#      off) by way of a Python that has numpy, onnx and onnxruntime; skipped without them unless REQUIRE_ONNX=1
#  95. a large dense ONNX model with its weights in a separate file (issue #561): the test
#      crates/dyne-split/tests/dense_stream_memory.rs writes a model of 225 MiB of weights to the temporary
#      directory, reads it in a stream, splits it over two devices and runs it, and counts every allocation: the
#      peak must stay under 24 MiB (one layer is 64 MiB) and the split run must have the bits of the run on one
#      device. Release build; the model is generated, nothing is downloaded.
#  96. the export helpers and the reference from ONNX Runtime (python/dyne_export, issue #561): the rule
#      |got - expected| <= 1e-4 * (1 + |expected|) on written examples, the operator table, and, with onnx and
#      onnxruntime installed (required when REQUIRE_ONNX=1), the export of a model made in the test (fixed shapes,
#      weights in a separate file, check against the original, the record) and dyne-onnx-run against a reference
#      made by ONNX Runtime with graph optimisations off. Nothing is downloaded.
#  97. the microcontrollers' solver that dyne-split's build puts into the library (crates/dyne-split/build.rs, issue
#      #561), built with the pinned toolchain of step 49: its SHA-256 and size equal
#      crates/dyne-split/data/solver_sha256.txt (a line per build: parts of up to 2048 units, up to 1024, then
#      the lattice Boltzmann solver for up to 640, 256 and 96 cells, then the solver for small models in 1, 4 and 16
#      pages) on every system and from every directory. A change of
#      crates/split-actor, crates/lbm-actor, crates/sn-actor, dyne-split/src/num.rs, flow3d-core or dyne-wire changes the file: write the new line with
#      `cargo +1.97.0 run -q -p dyne-split --example solver_sha256 > crates/dyne-split/data/solver_sha256.txt`;
#      a difference between systems is a fault of the build
#  98. a split lattice Boltzmann problem on microcontrollers (crates/lbm-actor, issue #561): its modules on simulated
#      boards over a lossy, reordering network against the run on one device, in f64 and f32, bit for bit; its three
#      builds hold the cells they say in 1, 2 and 4 pages; and `dyne partition`, `verify`, `run --verify-single`
#  99. the unit tests of the actors outside the workspace that no other step runs: heat1d-pinn-actor,
#      heat2d-mlp-actor, imu-fusion-actor and swarm-agent-actor (issue #561)
# 100. the parts of a plan through the firmware's own C code (node-esp32/host_run, issue #573): node_v2.c and the files
#      it uses, compiled here, one process per board, UDP between them. Heat, waves, vibration, transport and the 3D
#      airflow, in f64, f32 and mixed fixed point, with and without 30 % of the datagrams dropped: the checksum of the
#      run on one device. And the small models of a converted model (crates/sn-actor, issue #574) on such boards, with the
#      global model and one small model on a computer that takes part over the same messages; and a Poisson problem with its
#      global component there (issue #575). Then boards that get new input over UDP while they run (issue #608): their
#      records of every use, computed again on one device, have the same bits. And heat split into strips, rectangles and
#      diagonal bands, sent as configurations (dyne-split-plan, issue #687), two runs in a row. Linux and macOS
# 101. the command of the hardware day for these parts (scripts/hwday_parts.py, issue #581), rehearsed on three fake
#      boards over MQTT that run the firmware's C code of step 100: its nine cases pass, and a wrong checksum, a board
#      that refuses and one that is off are told apart. On Windows, where the day takes place, the fake boards run the
#      parts' files without the C code
# 102. the commands with an ONNX model on the documentation's page "Modes" (issue #578): scripts/docs_modes_check.py makes
#      the two small models of examples/structure-native, runs the commands in both languages and compares what they
#      print. Needs numpy and onnx; required when REQUIRE_ONNX=1 (CI).
# 103. the route to a GPU without a GPU (crates/dyne-gpu with its feature onnxruntime, issue #569): the choice of ONNX
#      Runtime's provider with a stand-in for a GPU, the parts of divided models through its CPU provider within the
#      tolerance, the error when a GPU is asked for and there is none, and the check command; skipped without numpy
#      and onnxruntime unless REQUIRE_ONNX=1. That the parts have the bits is in step 1 (tests/parts.rs)
# 104. the CUDA kernel of heat, wave and vibration without a GPU (crates/dyne-gpu with its feature cuda, issue #585): its
#      source compiled by a C compiler against the solver on one CPU, bit for bit, whole and in parts; the calls of a GPU
#      with a stand-in for CuPy; the error when there is no GPU; and the check command. Needs numpy and a C compiler
# 105. G4 (issue #559): the warm learned actor's linearisation along the chain's trajectory
#      (crates/dyne-core/examples/learned_warm_jacobian.rs; its table reduced and pinned in
#      theory/guarantee/warm_jacobian.txt by theory/guarantee/warm_jacobian.py). The harness: a restored memory
#      snapshot continues bit-identically (WJ-H0a), and the in-process chain equals dyne-sim's field bit for bit after
#      101 steps (WJ-H0b). One line (L31 | F3 | L31, r = 0.55, 2000 steps) is recomputed and must equal
#      theory/guarantee/warm_jacobian_line.txt, and the pinned result must stay: the frozen-history radius is not below 1 at r = 0.50 for every chain
#      (WJ-H1 refuted) and its crossing does not predict the limits (WJ-H2 refuted).
# 130. the operators of a model (issue #623): the results of 20 small models made by a script have pinned bits, those of the
#      operators before they were made faster (python/dyne_export/operator_times.py --bits). Needs numpy and onnx.
# 150. the parts of a plan on several computers (issue #625), here as processes on 127.0.0.1: scripts/two_computers.py
#      --practice, and another process's device with ONNX Runtime and with the kernel of the physics solvers. Broken
#      connections, lost computers and what is refused are in step 1 (crates/dyne-split/tests/computers.rs)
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
host_test() { # name, test source, core sources
  local name="$1" src="$2" line
  shift 2
  # shellcheck disable=SC2086 # CC may hold a command with arguments
  $cc_bin -std=c11 -Wall -Wextra -O2 -Inode-esp32/main "$src" "$@" -o "$tdir/${name}_test${EXE}"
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
  echo "part             SKIP (no C compiler)"
  echo "input            SKIP (no C compiler)"
  echo "buf              SKIP (no C compiler)"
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
  # issue #573: the part of a split plan in a solver's file, whole and damaged
  host_test part node-esp32/host_test/part_test.c node-esp32/main/dyne_part_core.c
  # issue #608: new input at every use of a small model: the newest per place, its age, the message and the record
  host_test input node-esp32/host_test/input_test.c node-esp32/main/dyne_input_core.c node-esp32/main/dyne_wire2.c
  # issue #594: text and checksums in pieces stay inside their buffers; with the address sanitizer where there is one
  asan="-g -fsanitize=address,undefined -fno-sanitize-recover=all"
  printf 'int main(void) { return 0; }\n' > "$tdir/asan.c"
  # shellcheck disable=SC2086 # several arguments
  { $cc_bin $asan "$tdir/asan.c" -o "$tdir/asan${EXE}" && "$tdir/asan${EXE}"; } > /dev/null 2>&1 || asan=""
  # shellcheck disable=SC2086 # several arguments, or none
  host_test buf node-esp32/host_test/buf_test.c $asan
  rm -rf "$tdir"
fi

echo "== [7] hardware-input replay on synthetic records (issue #2) =="
# A recorded run of the IMU fusion actor (IMU samples + node hashes, same format the firmware publishes over MQTT)
# must replay bit for bit even with a different seed and network loss; flipping one bit of one input must fail.
# The same check with range frames and the shape grid solver runs in biot (issue #331).
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in .venv/Scripts/python.exe .venv/bin/python python3 python; do
    if "$c" -c "import sys; sys.exit(sys.version_info < (3, 8))" > /dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then echo "no Python 3.8+ found (set PYTHON=...): FAIL"; fail=1; else
  (cd crates/imu-fusion-actor && cargo build --release --target wasm32-unknown-unknown)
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
     && [ -s target/ci-report/imu-noise-2026-11-21.png ] && [ -s target/ci-report/error-bound-mixed-chain.png ]; then
    echo "report-figures   PASS ($(tail -n 1 target/ci-report.log))"
  else
    cat target/ci-report.log; echo "report-figures   FAIL"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "report-figures   FAIL (numpy and matplotlib are required here: pip install numpy matplotlib)"; fail=1
else
  echo "report-figures   SKIP (numpy or matplotlib not installed)"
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
  echo "split-actor      PASS (heat and waves: rectangles and greedy regions, shuffled/stale/duplicated messages, bit-exact against exec::run, plans fit the firmware; network 67-48-48-8: mlp-core's output bits on row and greedy splits; one module per part: heat in fixed point and f64 bit-exact against MixedDiffusion, heat, wave and vibration in f64 and in f32 bit-exact against run_builtin_single_in; transport by a flow in both against GridSolver)"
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
  if cargo run -q --release -p dyne-split --bin dyne-split-plan -- --out "$PL-best" --split best --devices 4 --check-wasm "$SAW" > "$PL-best.log" 2>&1 \
     && grep -q '^split best: .*bit-exact with one device: yes' "$PL-best.log" \
     && grep -q '^# checked on simulated boards: every board reports its expected checksum' "$PL-best/expected.txt" \
     && cargo run -q --release -p dyne-split --bin dyne-split-plan -- --model mlp --out "$PL-mlpbest" --split best --devices 4 --check-wasm "$SAWM" > "$PL-mlpbest.log" 2>&1 \
     && grep -q '^# checked on simulated boards' "$PL-mlpbest/expected.txt" \
     && cargo run -q --release -p dyne-split --bin dyne-split-plan -- --model wave --out "$PL-wave" --split best --devices 4 --check-wasm "$SAW" > "$PL-wave.log" 2>&1 \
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
# issue #467: the hardware day's energy measurement, one command per state. summarise on a synthetic day gives the
# energies computed by hand; --dry-run names the commands of the sending and the radio-off states
HE=target/ci-hwday-energy
if [ -z "$PY" ]; then
  echo "hwday-energy     FAIL (no Python 3.8+ found)"; fail=1
elif "$PY" scripts/tests/check_hwday_energy.py "$HE" > "$HE.log" 2>&1 \
     && "$PY" scripts/hwday_energy.py state S1a --run "$HE-dry" --broker 127.0.0.1 --node 1 --pc-ip 127.0.0.1 --dry-run > "$HE-dry.log" 2>&1 \
     && "$PY" scripts/hwday_energy.py state S3 --run "$HE-dry" --broker 127.0.0.1 --node 1 --dry-run >> "$HE-dry.log" 2>&1 \
     && grep -q '"cmd": "energy_send"' "$HE-dry.log" && grep -q '"cmd": "energy_radio"' "$HE-dry.log" \
     && grep -q 'rect:1x1' "$HE-dry.log"; then
  echo "hwday-energy     PASS ($(tail -n 1 "$HE.log"))"
else
  cat "$HE.log" "$HE-dry.log" 2>/dev/null; echo "hwday-energy     FAIL (issue #467)"; fail=1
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

echo "== [59] heat solver nudged toward point readings, split = single, pinned bits (issue #96) =="
ND=target/ci-nudge; rm -rf "$ND"; mkdir -p "$ND"
printf 'id,x,y,T\nt1,0.25,0.25,21.5\nt2,0.75,0.25,23.0\nt3,0.5,0.5,22.0\nt4,0.25,0.75,20.5\nt5,0.75,0.75,24.0\n' > "$ND/readings.csv"
ND_GOT=$("$SIM2" --wasm "$W2" --px 3 --py 2 --nx 33 --ny 33 --dt 1e-4 --steps 400 --init-value 20 --outer-bc 'dirichlet(20)' \
         --temp-sensors "$ND/readings.csv" --nudge-gamma 0.5 --obs-period 5 --loss 0.1 --lat-ms 3 --quiet 2>&1 | tr -d '\r' || true)
if printf '%s\n' "$ND_GOT" | grep -q '^crc32: split 43d29ef2 single 43d29ef2$' \
   && printf '%s\n' "$ND_GOT" | grep -q '^PASS (bit-exact): 1089 points$'; then
  echo "nudge-readings   PASS (bit-exact): 5 readings, 3x2 split with loss, crc32 43d29ef2"
else
  printf '%s\n' "$ND_GOT"; echo "nudge-readings   FAIL (issue #96)"; fail=1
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

echo "== [61] splits read from a model's own structure: MJCF body, .dynm network (issue #472) =="
SF=crates/dyne-split/examples/split_from_structure.txt
SF_GOT=$(cargo run -q --release -p dyne-split --example split_from_structure 2>&1 | tr -d '\r' || true)
if [ "$SF_GOT" = "$(tr -d '\r' < "$SF")" ] && [ "$(printf '%s\n' "$SF_GOT" | grep -c 'bit-exact: yes$')" -eq 8 ]; then
  echo "split-structure  PASS (output equals $SF; 8 runs from the MJCF joint tree and the .dynm graph, all bit-exact)"
else
  printf '%s\n' "$SF_GOT"; echo "split-structure  FAIL (want the output in $SF; issue #472)"; fail=1
fi

echo "== [62] sharing with a central machine: all central, all edge, shared (issue #473) =="
CE=crates/dyne-split/examples/split_central_edge.txt
CE_GOT=$(cargo run -q --release -p dyne-split --example split_central_edge 2>&1 | tr -d '\r' || true)
if [ "$CE_GOT" = "$(tr -d '\r' < "$CE")" ] && [ "$(printf '%s\n' "$CE_GOT" | grep -c 'bit-exact: yes$')" -eq 12 ] \
   && [ "$(printf '%s\n' "$CE_GOT" | grep -c "refused: .* readings would leave the household's domain")" -eq 2 ]; then
  echo "central-edge     PASS (output equals $CE; 12 runs bit-exact; readings to the cloud refused in both problems)"
else
  printf '%s\n' "$CE_GOT"; echo "central-edge     FAIL (want the output in $CE; issue #473)"; fail=1
fi

echo "== [63] classical or learned solver per region (issue #474) =="
SC=crates/dyne-split/examples/split_solver_choice.txt
SC_GOT=$(cargo run -q --release -p dyne-split --example split_solver_choice 2>&1 | tr -d '\r' || true)
if [ "$SC_GOT" = "$(tr -d '\r' < "$SC")" ]; then
  echo "solver-choice    PASS (output equals $SC: the measured defect refuses the learned solver under a strict target)"
else
  printf '%s\n' "$SC_GOT"; echo "solver-choice    FAIL (want the output in $SC; issue #474)"; fail=1
fi

echo "== [64] structure-aware splits against the baseline partitioners, H1-H4 (issue #472) =="
CS=crates/dyne-split/examples/split_compare_structure.txt
CS_GOT=$(cargo run -q --release -p dyne-split --example split_compare_structure 2>&1 | tr -d '\r' || true)
if [ "$CS_GOT" = "$(tr -d '\r' < "$CS")" ] && [ "$(printf '%s\n' "$CS_GOT" | grep -c '^H[1-4] ')" -eq 4 ]; then
  echo "structure-compare PASS (output equals $CS; $(printf '%s\n' "$CS_GOT" | grep -c ': held$') of 4 hypotheses held)"
else
  printf '%s\n' "$CS_GOT"; echo "structure-compare FAIL (want the output in $CS; issue #472)"; fail=1
fi

echo "== [65] G1 3D airflow: same SHA-256 for 1, 2, 8, 27 regions and any queue order (issue #487) =="
F3_WANT=49c526e550fc313d65c73c8c7a85f6ddc98af1c80f176611b09e117b8547aaee
F3_DIR=$(mktemp -d)
F3_OK=1
F3_N=0
cargo build -q --release -p dyne-native --bin dyne-native-flow3d
for F3_ARGS in "--parts 1x1x1 --workers 1 --seed 1" "--parts 2x1x1 --workers 2 --seed 2" \
               "--parts 2x2x2 --workers 4 --seed 3" "--parts 3x3x3 --workers 3 --seed 4 --disk $F3_DIR"; do
  # shellcheck disable=SC2086
  F3_GOT=$(target/release/dyne-native-flow3d --grid 64x48x32 --steps 60 $F3_ARGS 2>&1 | tr -d '\r' || true)
  if [ "$(printf '%s\n' "$F3_GOT" | sed -n 's/^sha256 //p')" = "$F3_WANT" ] && printf '%s\n' "$F3_GOT" | grep -q '^finite: yes$'; then
    F3_N=$((F3_N + 1))
  else
    printf '%s\n' "$F3_GOT"; F3_OK=0
  fi
done
# Resume (issue #487): 30 steps on disk in blocks of 6, then --resume to 60, gives the same digest.
F3_DIR2=$(mktemp -d)
target/release/dyne-native-flow3d --grid 64x48x32 --steps 30 --parts 4x3x2 --workers 3 --block 6 --disk "$F3_DIR2" > /dev/null 2>&1 || true
F3_GOT=$(target/release/dyne-native-flow3d --grid 64x48x32 --steps 60 --parts 4x3x2 --workers 3 --block 6 --disk "$F3_DIR2" --resume 2>&1 | tr -d '\r' || true)
if [ "$(printf '%s\n' "$F3_GOT" | sed -n 's/^sha256 //p')" = "$F3_WANT" ] && printf '%s\n' "$F3_GOT" | grep -q '^resume from step 30$'; then
  F3_N=$((F3_N + 1))
else
  printf '%s\n' "$F3_GOT"; F3_OK=0
fi
rm -rf "$F3_DIR" "$F3_DIR2"
if [ "$F3_OK" -eq 1 ]; then
  echo "flow3d-split    PASS ($F3_N runs with 1, 2, 8 and 27 regions, memory and disk, one resumed at step 30, all sha256 ${F3_WANT:0:16}...)"
else
  echo "flow3d-split    FAIL (want sha256 $F3_WANT in every run; issue #487)"; fail=1
fi

echo "== [66] G1 three-way comparison: walls and places, multilevel, all central (issue #487) =="
TW=crates/dyne-native/examples/g1_three_way.txt
TW_GOT=$(cargo run -q --release -p dyne-native --example g1_three_way 2>&1 | tr -d '\r' || true)
if [ "$TW_GOT" = "$(tr -d '\r' < "$TW")" ] && printf '%s\n' "$TW_GOT" | grep -q '^all splits bit-exact: yes$'; then
  echo "three-way       PASS (output equals $TW; every split bit-exact)"
else
  printf '%s\n' "$TW_GOT"; echo "three-way       FAIL (want the output in $TW; issue #487)"; fail=1
fi

echo "== [67] G1 P0: order of accuracy against square-duct flow (issue #487) =="
DO=crates/dyne-native/examples/g1_duct_order.txt
DO_GOT=$(cargo run -q --release -p dyne-native --example g1_duct_order 2>&1 | tr -d '\r' || true)
if [ "$DO_GOT" = "$(tr -d '\r' < "$DO")" ] && printf '%s\n' "$DO_GOT" | grep -q '^P0 holds'; then
  echo "duct-order      PASS (output equals $DO; orders $(printf '%s\n' "$DO_GOT" | sed -n 's/^order [0-9>-]*: //p' | tr '\n' ' '))"
else
  printf '%s\n' "$DO_GOT"; echo "duct-order      FAIL (want the output in $DO; issue #487)"; fail=1
fi

echo "== [68] raw data or summaries: crossover in bytes and energy (issue #503) =="
RS=crates/dyne-split/examples/raw_or_summary.txt
RS_GOT=$(cargo run -q --release -p dyne-split --example raw_or_summary 2>&1 | tr -d '\r' || true)
if [ "$RS_GOT" = "$(tr -d '\r' < "$RS")" ] && printf '%s\n' "$RS_GOT" | grep -q '^analytic and swept crossovers agree within one step: yes$'; then
  echo "raw-or-summary  PASS (output equals $RS; $(printf '%s\n' "$RS_GOT" | grep -c ': held') of 4 hypotheses held, placeholder energy)"
else
  printf '%s\n' "$RS_GOT"; echo "raw-or-summary  FAIL (want the output in $RS; issue #503)"; fail=1
fi

echo "== [69] G7 split training: the same parameters for 1, 2, 4 and 8 devices (issue #502) =="
ST=crates/dyne-native/examples/g7_split_train.txt
ST_GOT=$(cargo run -q --release -p dyne-native --example g7_split_train 2>&1 | tr -d '\r' || true)
if [ "$ST_GOT" = "$(tr -d '\r' < "$ST")" ] && printf '%s\n' "$ST_GOT" | grep -q '^T-H1 .*: held$'; then
  echo "split-train     PASS (output equals $ST; parameters bit-identical for 1, 2, 4 and 8 devices)"
else
  printf '%s\n' "$ST_GOT"; echo "split-train     FAIL (want the output in $ST; issue #502)"; fail=1
fi

echo "== [70] slower exchange across weak cut faces: naive and conservative (issue #486) =="
SE=crates/dyne-native/examples/slow_exchange.txt
SE_GOT=$(cargo run -q --release -p dyne-native --example slow_exchange 2>&1 | tr -d '\r' || true)
if [ "$SE_GOT" = "$(tr -d '\r' < "$SE")" ] && [ "$(printf '%s\n' "$SE_GOT" | grep -c 'split = same-schedule single: yes$')" -eq 12 ]; then
  echo "slow-exchange   PASS (output equals $SE; 12 runs equal their same-schedule single runs, 4 refused)"
else
  printf '%s\n' "$SE_GOT"; echo "slow-exchange   FAIL (want the output in $SE; issue #486)"; fail=1
fi

echo "== [71] split set-up summaries: exact room total the same for every partitioning (issue #473) =="
SU=crates/dyne-native/examples/split_summary.txt
SU_GOT=$(cargo run -q --release -p dyne-native --example split_summary 2>&1 | tr -d '\r' || true)
if [ "$SU_GOT" = "$(tr -d '\r' < "$SU")" ] && printf '%s\n' "$SU_GOT" | grep -q '^SU-H2 .*: held$'; then
  echo "split-summary   PASS (output equals $SU; exact room total bit-identical across partitionings)"
else
  printf '%s\n' "$SU_GOT"; echo "split-summary   FAIL (want the output in $SU; issue #473)"; fail=1
fi

echo "== [72] three set-ups for a heat field: all central, all on site, split (issue #473) =="
TS=crates/dyne-native/examples/split_three_setups.txt
TS_GOT=$(cargo run -q --release -p dyne-native --example split_three_setups 2>&1 | tr -d '\r' || true)
if [ "$TS_GOT" = "$(tr -d '\r' < "$TS")" ] && ! printf '%s\n' "$TS_GOT" | grep -q 'bit-exact: no'; then
  echo "three-setups    PASS (output equals $TS; every set-up bit-exact)"
else
  printf '%s\n' "$TS_GOT"; echo "three-setups    FAIL (want the output in $TS; issue #473)"; fail=1
fi

echo "== [73] heat with walls: placement and physics, multilevel, all central (issue #486) =="
WC=crates/dyne-native/examples/walls_comparison.txt
WC_GOT=$(cargo run -q --release -p dyne-native --example walls_comparison 2>&1 | tr -d '\r' || true)
if [ "$WC_GOT" = "$(tr -d '\r' < "$WC")" ] && printf '%s\n' "$WC_GOT" | grep -q 'bit for bit: yes$'; then
  echo "walls-compare   PASS (output equals $WC; every run bit-exact)"
else
  printf '%s\n' "$WC_GOT"; echo "walls-compare   FAIL (want the output in $WC; issue #486)"; fail=1
fi

echo "== [74] classical and learned regions mixed in 2D (issue #474) =="
MX=crates/dyne-native/examples/mixed_solver_2d.txt
MX_GOT=$(cargo run -q --release -p dyne-native --example mixed_solver_2d 2>&1 | tr -d '\r' || true)
if [ "$MX_GOT" = "$(tr -d '\r' < "$MX")" ] && printf '%s\n' "$MX_GOT" | grep -q '^MX-H2 .*: held$'; then
  echo "mixed-2d        PASS (output equals $MX; bound holds and split is bit-exact)"
else
  printf '%s\n' "$MX_GOT"; echo "mixed-2d        FAIL (want the output in $MX; issue #474)"; fail=1
fi

echo "== [75] stability limit of a mixed classical and learned chain in dyne-sim (issue #520) =="
if [ -n "$PY" ]; then
  (cd crates/heat1d-pinn-actor && cargo build -q --release --target wasm32-unknown-unknown)
  WP="crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm"
  ML_GOT=$("$PY" theory/guarantee/mixed_limit_sim.py bracket --sim "$SIM1" --fd "$W1" --learned "$WP" --weights 31,3,31 --steps 2000 --r 0.55 0.58 2>&1 | tr -d '\r' || true)
  printf '%s\n' "$ML_GOT"
  if printf '%s\n' "$ML_GOT" | grep -q 'r = 0.5500: .*: bounded$' && printf '%s\n' "$ML_GOT" | grep -q 'r = 0.5800: .*: unstable$'; then
    echo "mixed-limit     PASS (L31 | F3 | L31: bounded at 0.55, unstable at 0.58)"
  else
    echo "mixed-limit     FAIL (want bounded at 0.55 and unstable at 0.58; issue #520)"; fail=1
  fi
else
  echo "mixed-limit     SKIP (python not found)"
fi

echo "== [76] is the learned step linear? (issue #522) =="
(cd crates/heat1d-pinn-actor && cargo build -q --release --target wasm32-unknown-unknown)
LL=crates/dyne-core/examples/learned_linearity.txt
LL_GOT=$(cargo run -q --release -p dyne-core --example learned_linearity -- crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm 2>&1 | tr -d '\r' || true)
if [ "$LL_GOT" = "$(tr -d '\r' < "$LL")" ]; then
  echo "learned-linear  PASS (output equals $LL)"
else
  printf '%s\n' "$LL_GOT"
  cargo run -q --release -p dyne-core --example learned_linearity -- crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm --diag 2>&1 | grep '^diag:' || true
  echo "learned-linear  FAIL (want the output in $LL; issue #522)"; fail=1
fi

echo "== [77] the learned actor's runs are the same bits on every OS (issue #524) =="
WPL="crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm"
XD="target/ci-524"; rm -rf "$XD"; mkdir -p "$XD"
"$SIM1" --wasm "$W1" --wasm-node "1=$WPL" --wasm-node "2=$WPL" --nodes 4 --points 65 --steps 40 --dt 1e-05 --alpha 1.0 \
  --ram-cap-kb 100000 --quiet --field-csv "$XD/mixed.csv" --field-every 1 > /dev/null 2>&1 || true
"$SIM1" --wasm "$WPL" --nodes 4 --points 65 --steps 40 --dt 1e-05 --alpha 1.0 \
  --ram-cap-kb 100000 --quiet --field-csv "$XD/learned.csv" --field-every 1 > /dev/null 2>&1 || true
if [ -n "$PY" ]; then
  XS=$("$PY" -c "import hashlib,sys; print(' '.join(hashlib.sha256(open(f,'rb').read().replace(b'\r\n',b'\n')).hexdigest() for f in sys.argv[1:]))" "$XD/mixed.csv" "$XD/learned.csv" 2>/dev/null || echo none)
  # the build facts, printed for #524 (the wasm's bytes differ between hosts in its name and data sections; its code
  # section is the same for the same compiler)
  rustc -vV | grep -E '^(release|host)' | sed 's/^/  rustc /'
  "$PY" scripts/wasm_functions.py "$WPL" | grep -E '^section (code|data|custom:name)|^functions' | sed 's/^/  /' || true
  if [ "$XS" = "bb744099e3f9ff1cd9187429bb05f544c3f03b9857158363f24c908c4dea531c 1e4524606681d0cf23d5850d555258a2c7b3ca3743c693a37cf0616e8fec536c" ]; then
    echo "learned-cross-os PASS (a mixed and a learned 40-step run: the pinned SHA-256 on this OS)"
  else
    echo "  got: $XS"; echo "learned-cross-os FAIL (the learned actor's runs differ from the pinned bits; issue #524)"; fail=1
  fi
else
  echo "learned-cross-os SKIP (python not found)"
fi

echo "== [78] the measured interface response against the stability limits (issue #526) =="
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  MI_GOT=$("$PY" theory/guarantee/measured_interface.py 2>&1 | tr -d '\r' || true)
  printf '%s\n' "$MI_GOT" | grep -E '^(FIT-H|  c = 0)'
  if printf '%s\n' "$MI_GOT" | grep -q '^FIT-H0 .*: held$' && printf '%s\n' "$MI_GOT" | grep -q '^FIT-H1 .*: held$'; then
    echo "measured-iface  PASS (FIT-H0 and FIT-H1 held)"
  else
    printf '%s\n' "$MI_GOT"; echo "measured-iface  FAIL (want FIT-H0 and FIT-H1 held; issue #526)"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "measured-iface  FAIL (numpy is required here)"; fail=1
else
  echo "measured-iface  SKIP (numpy not installed)"
fi

echo "== [79] G2: stokes's A2 model split with neighbour exchange only (issue #528) =="
A2T=crates/dyne-native/examples/g2_a2_split.txt
A2_GOT=$(cargo run -q --release -p dyne-native --example g2_a2_split 2>&1 | tr -d '\r' || true)
if [ "$A2_GOT" = "$(tr -d '\r' < "$A2T")" ] && printf '%s\n' "$A2_GOT" | grep -q '^L-H2 .*: held$'; then
  echo "g2-a2-split     PASS (output equals $A2T; both schedules bit-exact, relayed within 4 neighbours)"
else
  printf '%s\n' "$A2_GOT"; echo "g2-a2-split     FAIL (want the output in $A2T; issue #528)"; fail=1
fi

echo "== [80] from a trained network to a split run in one command (issue #531) =="
cargo build -q --release -p dyne-split --bin dyne-split-run
DSR="target/release/dyne-split-run${EXE}"
DR=crates/dyne-split/examples/dyne_split_run.txt
DR_GOT=$("$DSR" --dynm crates/split-actor/models/test-67-48-48-8.dynm --devices 3 2>&1 | tr -d '\r' || true)
if [ "$DR_GOT" = "$(tr -d '\r' < "$DR")" ]; then
  echo "split-run       PASS (output equals $DR; every split bit-exact)"
else
  printf '%s\n' "$DR_GOT"; echo "split-run       FAIL (want the output in $DR; issue #531)"; fail=1
fi
if [ -n "$PY" ] && "$PY" -c "import numpy, onnx, onnxruntime, wasmtime" > /dev/null 2>&1; then  # onnx_check.py, loaded for its model, imports all four
  OD="target/ci-531"; rm -rf "$OD"; mkdir -p "$OD"
  "$PY" -c "import sys, numpy as np, onnx; sys.path.insert(0, 'scripts'); import onnx_check; from onnx import TensorProto; onnx.save(onnx_check.model_gemm_tanh(np.random.default_rng(531), [12, 32, 32, 4], np.float64, TensorProto.DOUBLE), sys.argv[1])" "$OD/net.onnx"
  if OX=$("$PY" scripts/dyne_split_onnx.py "$OD/net.onnx" --devices 2 --bin "$DSR" 2>&1) \
     && [ "$(printf '%s\n' "$OX" | grep -c '^  matched against the device map .*bit for bit: yes$')" = "1" ] \
     && OXA=$("$PY" scripts/dyne_split_onnx.py "$OD/net.onnx" --devices 2 --split all --bin "$DSR" 2>&1) \
     && [ "$(printf '%s\n' "$OXA" | grep -c 'bit for bit: yes$')" = "4" ]; then
    echo "split-run-onnx  PASS (an ONNX network to a split run in one command: the matched split and the four baselines, bit-exact)"
  else
    printf '%s\n' "$OX" "${OXA:-}"; echo "split-run-onnx  FAIL (issue #531)"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "split-run-onnx  FAIL (needs: pip install numpy onnx onnxruntime wasmtime)"; fail=1
else
  echo "split-run-onnx  SKIP (numpy, onnx, onnxruntime or wasmtime not installed)"
fi

echo "== [81] G2: stokes's trained A2 model, against stokes and split (issue #528) =="
HT=crates/dyne-native/examples/g2_a2_handoff.txt
HT_GOT=$(cargo run -q --release -p dyne-native --example g2_a2_handoff 2>&1 | tr -d '\r' || true)
if [ "$HT_GOT" = "$(tr -d '\r' < "$HT")" ] && printf '%s\n' "$HT_GOT" | grep -q 'within 1e-12: yes' && printf '%s\n' "$HT_GOT" | grep -q '^L-H2 .*: held$'; then
  echo "g2-a2-handoff   PASS (output equals $HT; within 1e-12 of stokes, split bit-exact)"
else
  printf '%s\n' "$HT_GOT"; echo "g2-a2-handoff   FAIL (want the output in $HT; issue #528)"; fail=1
fi

echo "== [82] Dyne's splits against today's set-ups: cloud GPU, robot GPU (issue #475) =="
BT=crates/dyne-split/examples/baselines_today.txt
BT_GOT=$(cargo run -q --release -p dyne-split --example baselines_today 2>&1 | tr -d '\r' || true)
if [ "$BT_GOT" = "$(tr -d '\r' < "$BT")" ] && [ "$(printf '%s\n' "$BT_GOT" | grep -c 'bit-exact: yes$')" -eq 8 ]; then
  echo "baselines       PASS (output equals $BT; 8 runs bit-exact)"
else
  printf '%s\n' "$BT_GOT"; echo "baselines       FAIL (want the output in $BT; issue #475)"; fail=1
fi

echo "== [83] G1 P4 step 1: the airflow's border exchange for boards (issue #537) =="
BX=crates/dyne-native/examples/g1_board_exchange.txt
BX_GOT=$(cargo run -q --release -p dyne-native --example g1_board_exchange 2>&1 | tr -d '\r' || true)
if [ "$BX_GOT" = "$(tr -d '\r' < "$BX")" ] && printf '%s\n' "$BX_GOT" | grep -q 'every split bit-exact against one region: yes$'; then
  echo "board-exchange  PASS (output equals $BX; every split bit-exact, at most 4 neighbours, messages within 170 values)"
else
  printf '%s\n' "$BX_GOT"; echo "board-exchange  FAIL (want the output in $BX; issue #537)"; fail=1
fi

echo "== [84] G1 P4 step 2: flow3d-core builds for the boards without std (issue #539) =="
if cargo build -q --release -p flow3d-core --target wasm32-unknown-unknown; then
  echo "flow3d-core     PASS (no_std build for wasm32; dyne-native's airflow digests checked in steps 65-67 and 83)"
else
  echo "flow3d-core     FAIL (no_std build for wasm32; issue #539)"; fail=1
fi

echo "== [85] G1 P4 step 2a: the airflow run as the boards run it (issue #539) =="
BS=crates/dyne-native/examples/g1_board_solver.txt
BS_GOT=$(cargo run -q --release -p dyne-native --example g1_board_solver 2>&1 | tr -d '\r' || true)
if [ "$BS_GOT" = "$(tr -d '\r' < "$BS")" ] && printf '%s\n' "$BS_GOT" | grep -q 'every split bit-exact against one region: yes$'; then
  echo "board-solver    PASS (output equals $BS; every split bit-exact)"
else
  printf '%s\n' "$BS_GOT"; echo "board-solver    FAIL (want the output in $BS; issue #539)"; fail=1
fi

echo "== [86] G1 P4 step 2b: the airflow's board solver as .wasm on simulated boards (issue #539) =="
if (cd crates/flow3d-actor && cargo build --release --quiet --target wasm32-unknown-unknown > ../../target/ci-flow3d-actor.log 2>&1 \
    && cargo test --release --quiet >> ../../target/ci-flow3d-actor.log 2>&1); then
  echo "flow3d-actor    PASS (built .wasm on simulated boards: 4x4 and 8x2 of 32x16x12, shuffled/stale/duplicated messages, bit-exact against flow3d::run)"
else
  cat target/ci-flow3d-actor.log; echo "flow3d-actor    FAIL (issue #539)"; fail=1
fi
if [ -n "$PY" ]; then
  FA=target/flow3d-actor-small/wasm32-unknown-unknown/release/flow3d_actor.wasm
  (cd crates/flow3d-actor && RUSTFLAGS="-C link-arg=-zstack-size=8192 -C link-arg=--export=__heap_base" cargo build \
     --release --quiet --target wasm32-unknown-unknown --target-dir ../../target/flow3d-actor-small) > /dev/null 2>&1 || true
  fa_pages=$("$PY" scripts/wasm_memory_pages.py "$FA" 2>/dev/null || echo "?")
  fa_used=$("$PY" scripts/wasm_memory_pages.py --used "$FA" 2>/dev/null || echo "?")
  if [ "$fa_pages" = "3" ]; then
    echo "flow3d-actor-mem PASS (device build with an 8 KiB stack: 3 pages, $fa_used bytes used)"
  else
    echo "flow3d-actor-mem FAIL (pages: $fa_pages, want 3; issue #539)"; fail=1
  fi
else
  echo "flow3d-actor-mem SKIP (no Python)"
fi

echo "== [87] G1 P4 step 3: the airflow on 16 simulated boards, with 10 % loss (issue #543) =="
BL=crates/dyne-native/examples/g1_boards_loss.txt
BL_GOT=$(cargo run -q --release -p dyne-native --example g1_boards_loss 2>&1 | tr -d '\r' || true)
if [ "$BL_GOT" = "$(tr -d '\r' < "$BL")" ] && printf '%s\n' "$BL_GOT" | grep -q 'CRC-32 of every board): yes$'; then
  echo "boards-loss     PASS (output equals $BL; every board's CRC-32 as expected, 4x4 and 8x2, 0 % and 10 % loss)"
else
  printf '%s\n' "$BL_GOT"; echo "boards-loss     FAIL (want the output in $BL; issue #543)"; fail=1
fi
BW="target/ci-549"; rm -rf "$BW"
cargo run -q --release -p dyne-native --example g1_boards_loss -- --write "$BW" > /dev/null 2>&1 || true
# (each count tolerates no match: under set -euo pipefail a failing test inside a pipeline would end the script)
bw_n=0; bw_big=0
for f in "$BW"/cfg_idx*.json; do
  [ -f "$f" ] || continue
  bw_n=$((bw_n + 1))
  if [ "$(wc -c < "$f")" -gt 4096 ]; then bw_big=$((bw_big + 1)); fi
done
bw_e=$(grep -c '^idx ' "$BW/expected.txt" 2>/dev/null || true)
if [ "$bw_n" = "16" ] && [ "$bw_e" = "16" ] && [ "$bw_big" = "0" ]; then
  echo "boards-configs  PASS (16 configurations of at most 4096 bytes and expected.txt written for the hardware day; issue #549)"
else
  echo "boards-configs  FAIL (files: $bw_n, expected lines: $bw_e, over 4096 bytes: $bw_big; issue #549)"; fail=1
fi
# issue #551: the files are in dyne-split-plan's format, so wave2d_cluster.py reads them as the hardware day will;
# and the day's command prints its steps (configurations, solver, boards) without running them
if [ -n "$PY" ]; then
  if "$PY" -c "import sys; sys.path.insert(0, 'scripts'); import wave2d_cluster as w; e, s = w.read_plan(sys.argv[1]); \
assert len(e['nodes']) == 16 and all(s.get((o, i)) == j for (j, i), o in s.items()); \
c = w.plan_payload(sys.argv[1], 5, ['n%d' % k for k in range(16)], {}, 1); assert all(p['peer'].startswith('n') for p in c['ifaces'])" "$BW" \
     && "$PY" scripts/hwday_airflow.py run --nodes 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 --broker 127.0.0.1 \
          --test-drop 0.1 --out target/ci-551 --dry-run | grep -c '^configurations: \|^solver: \|^boards: .*--test-drop 0.1' | grep -q '^3$'; then
    echo "hwday-airflow   PASS (the configurations read back with wave2d_cluster.py: 16 boards, both ends of every link, peers filled; the day's command prints its 3 steps)"
  else
    echo "hwday-airflow   FAIL (issue #551)"; fail=1
  fi
else
  echo "hwday-airflow   SKIP (no Python)"
fi

echo "== [88] G2 extra case: K layers per exchange, split bit-exact (issue #553) =="
KL=crates/dyne-native/examples/g2_a2_klayers.txt
KL_GOT=$(cargo run -q --release -p dyne-native --example g2_a2_klayers 2>&1 | tr -d '\r' || true)
if [ "$KL_GOT" = "$(tr -d '\r' < "$KL")" ] && printf '%s\n' "$KL_GOT" | grep -q 'every case bit-exact against one machine: yes$'; then
  echo "a2-klayers      PASS (output equals $KL; K = 1, 2, 3 with 2x2, 4x4, 8x8 regions, bit-exact after 1, 20, 21 steps)"
else
  printf '%s\n' "$KL_GOT"; echo "a2-klayers      FAIL (want the output in $KL; issue #553)"; fail=1
fi

echo "== [89] G4: the learned step's measured linearisation against the limits (issue #555) =="
LJW=crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm
LJ_ONE=$(cargo run -q --release -p dyne-core --example learned_jacobian -- "$LJW" --only left 0 31 0.55 2>&1 | tr -d '\r' || true)
if [ -n "$LJ_ONE" ] && [ "$LJ_ONE" = "$(grep '^jac left 0 31 0.55 ' theory/guarantee/learned_jacobian.txt | tr -d '\r')" ]; then
  echo "learned-jac     PASS (the recomputed line equals theory/guarantee/learned_jacobian.txt)"
else
  printf '%s\n' "$LJ_ONE" | cut -c1-200; echo "learned-jac     FAIL (want the pinned line of theory/guarantee/learned_jacobian.txt; issue #555)"; fail=1
fi
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  MJ_GOT=$("$PY" theory/guarantee/measured_jacobian.py 2>&1 | tr -d '\r' || true)
  printf '%s\n' "$MJ_GOT" | grep -E '^MJ-H' || true
  if printf '%s\n' "$MJ_GOT" | grep -q '^MJ-H0 .*: held$' && printf '%s\n' "$MJ_GOT" | grep -q '^MJ-H1 .*: refuted$'; then
    echo "measured-jac    PASS (MJ-H0 held; MJ-H1 refuted, as recorded in docs/2026-12-24-g4-mixed-limit-sim.md)"
  else
    printf '%s\n' "$MJ_GOT"; echo "measured-jac    FAIL (want MJ-H0 held and MJ-H1 refuted; issue #555)"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "measured-jac    FAIL (numpy is required here)"; fail=1
else
  echo "measured-jac    SKIP (numpy not installed)"
fi

echo "== [90] unsupported ONNX operators stop with a structured error (issue #561) =="
cargo build -q --release -p dyne-split --bin dyne-onnx-ops
if [ -n "$PY" ] && "$PY" -c "import numpy, onnx" > /dev/null 2>&1; then
  UO="target/ci-561-onnx"; rm -rf "$UO"; mkdir -p "$UO"
  if UO_GOT=$("$PY" scripts/onnx_unsupported_check.py --out "$UO" --ops-bin "target/release/dyne-onnx-ops${EXE}" 2>&1) \
     && ! printf '%s\n' "$UO_GOT" | grep -q '^FAIL'; then
    echo "onnx-unsupported PASS (E_UNSUPPORTED_OP as JSON, every operator listed, no partial output)"
  else
    printf '%s\n' "$UO_GOT"; echo "onnx-unsupported FAIL (issue #561)"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "onnx-unsupported FAIL (needs: pip install numpy onnx)"; fail=1
else
  echo "onnx-unsupported SKIP (numpy or onnx not installed)"
fi

echo "== [91] dyne-core without the standard library (issue #561) =="
if cargo build -q -p dyne-core --no-default-features --target wasm32-unknown-unknown; then
  echo "dyne-core no_std PASS (builds for wasm32-unknown-unknown without the std feature)"
else
  echo "dyne-core no_std FAIL (issue #561)"; fail=1
fi

echo "== [92] supported ONNX operators against the ONNX project's node test data (issue #561) =="
cargo build -q --release -p dyne-split --bin dyne-onnx-run
if [ -n "$PY" ] && "$PY" -c "import numpy, onnx" > /dev/null 2>&1; then
  NC="target/ci-561-node"; rm -rf "$NC"; mkdir -p "$NC"
  if NC_GOT=$("$PY" scripts/onnx_node_check.py --out "$NC" ${REQUIRE_ONNX:+--require-ort} --run-bin "target/release/dyne-onnx-run${EXE}" 2>&1); then
    echo "onnx-node-cases  PASS ($(printf '%s\n' "$NC_GOT" | tail -1))"
  else
    printf '%s\n' "$NC_GOT"; echo "onnx-node-cases  FAIL (issue #561)"; fail=1
  fi
  cargo build -q --release -p dyne-split --bin dyne
  if NC_GOT=$("$PY" scripts/onnx_node_split.py --out target/ci-648-node --dyne "target/release/dyne${EXE}" --ops-bin "target/release/dyne-onnx-ops${EXE}" 2>&1); then
    echo "onnx-node-split  PASS ($(printf '%s\n' "$NC_GOT" | tail -1))"
  else
    printf '%s\n' "$NC_GOT"; echo "onnx-node-split  FAIL (issue #648)"; fail=1
  fi
  if [ "$(uname -s)" != "Linux" ]; then
    echo "onnx-audit       SKIP (compared with ONNX Runtime on Linux only)"
  elif "$PY" -c "import onnxruntime" > /dev/null 2>&1; then
    if NC_GOT=$("$PY" scripts/onnx_operator_audit.py --out target/ci-561-audit --run-bin "target/release/dyne-onnx-run" 2>&1); then
      echo "onnx-audit       PASS (equal, refused, wrong, no reference: $(printf '%s\n' "$NC_GOT" | tail -1 | tr -s ' '))"
    else
      printf '%s\n' "$NC_GOT"; echo "onnx-audit       FAIL (issue #561)"; fail=1
    fi
  elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
    echo "onnx-audit       FAIL (needs: pip install onnxruntime)"; fail=1
  else
    echo "onnx-audit       SKIP (onnxruntime not installed)"
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "onnx-node-cases  FAIL (needs: pip install numpy onnx)"; fail=1
else
  echo "onnx-node-cases  SKIP (numpy or onnx not installed)"
fi

echo "== [93] the one command dyne and its Python package (issue #561) =="
cargo build -q --release -p dyne-split --bin dyne
if [ -n "$PY" ]; then
  if DY_GOT=$(DYNE_BIN="target/release/dyne${EXE}" "$PY" -m unittest python/tests/test_dyne.py 2>&1); then
    echo "dyne-python      PASS (the Python package gives the command's bytes; errors carry the command's code)"
  else
    printf '%s\n' "$DY_GOT"; echo "dyne-python      FAIL (issue #561)"; fail=1
  fi
else
  echo "dyne-python      SKIP (no Python 3.8 or later)"
fi

echo "== [94] a part of a model without an implementation of Dyne's own, run by ONNX Runtime (issue #561) =="
if [ -n "$PY" ] && "$PY" -c "import numpy, onnx, onnxruntime" > /dev/null 2>&1; then
  if FB_GOT=$(DYNE_PYTHON="$PY" cargo test -q -p dyne-split --features onnxruntime --test fallback_blocks --test fallback_command 2>&1); then
    echo "onnx-fallback    PASS (the blocks are found and sized; ONNX Runtime runs one through the optional feature)"
  else
    printf '%s\n' "$FB_GOT"; echo "onnx-fallback    FAIL (issue #561)"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "onnx-fallback    FAIL (needs: pip install numpy onnx onnxruntime)"; fail=1
else
  echo "onnx-fallback    SKIP (numpy, onnx or onnxruntime not installed; the default build's tests of the blocks ran with cargo test)"
fi

echo "== [95] a dense ONNX model of 225 MiB of weights in a separate file, within 24 MiB (issue #561) =="
if LM_GOT=$(cargo test -q --release -p dyne-split --test dense_stream_memory -- --ignored --nocapture 2>&1); then
  echo "onnx-large       PASS ($(printf '%s\n' "$LM_GOT" | grep '^memory-large:' | head -1))"
else
  printf '%s\n' "$LM_GOT"; echo "onnx-large       FAIL (issue #561)"; fail=1
fi

echo "== [96] export helpers and the reference from ONNX Runtime (issue #561) =="
cargo build -q --release -p dyne-split --bin dyne-onnx-run
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  if DE_GOT=$(cd python && "$PY" -m unittest tests/test_dyne_export.py 2>&1) \
     && DE_REF=$(cd python && "$PY" -m dyne_export.reference selftest --out ../target/ci-561-reference --run-bin "../target/release/dyne-onnx-run${EXE}" ${REQUIRE_ONNX:+--require-ort} 2>&1); then
    echo "dyne-export      PASS ($(printf '%s\n' "$DE_GOT" | grep -E '^(Ran|OK)' | tr '\n' ' '); $(printf '%s\n' "$DE_REF" | sed -n 2p))"
  else
    printf '%s\n%s\n' "${DE_GOT:-}" "${DE_REF:-}"; echo "dyne-export      FAIL (issue #561)"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "dyne-export      FAIL (needs: pip install numpy onnx onnxruntime)"; fail=1
else
  echo "dyne-export      SKIP (numpy not installed)"
fi

echo "== [97] the solver inside dyne-split has the same bytes on every system (issue #561) =="
SV_WANT=$(tr -d '\r' < crates/dyne-split/data/solver_sha256.txt)
if [ "$FUEL_OK" -eq 0 ]; then
  echo "solver-bytes     SKIP (needs rustc $FUEL_TOOLCHAIN, see step 49)"
elif SV_GOT=$("${FUEL_CARGO[@]}" run -q -p dyne-split --target-dir target/fuel-lib --example solver_sha256 2>&1 | tr -d '\r') \
   && [ "$SV_GOT" = "$SV_WANT" ]; then
  echo "solver-bytes     PASS (rustc $FUEL_TOOLCHAIN: $SV_GOT, as in crates/dyne-split/data/solver_sha256.txt)"
else
  printf '%s\n' "${SV_GOT:-}"; echo "solver-bytes     FAIL (want $SV_WANT; issue #561)"; fail=1
fi

echo "== [98] a split lattice Boltzmann problem as modules on simulated boards (issue #561) =="
if (cd crates/lbm-actor && cargo test --release --quiet > ../../target/ci-lbm-actor.log 2>&1); then
  echo "lbm-actor        PASS (two and three dimensions, f64 and f32, walls and periodic, slabs, pillars and scattered parts, 20 % loss: the bits of the run on one device)"
else
  cat target/ci-lbm-actor.log; echo "lbm-actor        FAIL (issue #561)"; fail=1
fi

echo "== [99] unit tests of the actors outside the workspace (issue #561) =="
for c in heat1d-pinn-actor heat2d-mlp-actor imu-fusion-actor swarm-agent-actor; do
  if (cd "crates/$c" && cargo test --release --quiet > "../../target/ci-$c.log" 2>&1) \
     && N=$(sed -n 's/^test result: ok\. \([0-9]*\) passed.*/\1/p' "target/ci-$c.log" | awk '{n+=$1}END{print n+0}') && [ "$N" -gt 0 ]; then
    printf '%-16s PASS (%s unit tests)\n' "$c" "$N"
  else
    cat "target/ci-$c.log"; echo "$c FAIL (unit tests; issue #561)"; fail=1
  fi
done

echo "== [100] the parts of a plan through the firmware's own C code, one process per board (issues #573 to #575) =="
if [ -n "$EXE" ]; then
  echo "host-run         SKIP (Windows: the firmware's code uses POSIX sockets; checked on Linux and macOS)"
elif (cd node-esp32/host_run && cargo test --quiet > ../../target/ci-host-run.log 2>&1); then
  echo "host-run         PASS (heat, wave, vibration, transport, airflow, rooms with walls; 30 % loss; a second run; refusals; small models and a Poisson problem with the global part on a computer: the bits of the run on one device; six boards by the clock, messages lost and late, one board off: every recorded step computed again)"
else
  cat target/ci-host-run.log; echo "host-run         FAIL (issue #573)"; fail=1
fi

echo "== [101] the hardware day's command for the parts of a plan, rehearsed on fake boards (issue #581) =="
HWB=node-esp32/host_run/target/debug/board
if [ -n "$EXE" ]; then HWB="-"; fi
if [ -z "$PY" ]; then
  echo "hwday-parts      FAIL (no Python 3.8+ found)"; fail=1
elif { [ "$HWB" = "-" ] || (cd node-esp32/host_run && cargo build --quiet); } > target/ci-hwday-parts.log 2>&1 \
     && cargo build --release --quiet -p dyne-split --bins >> target/ci-hwday-parts.log 2>&1 \
     && "$PY" scripts/tests/check_hwday_parts.py "$HWB" target/release target/ci-hwday-parts \
          >> target/ci-hwday-parts.log 2>&1; then
  echo "hwday-parts      PASS ($(tail -n 1 target/ci-hwday-parts.log))"
else
  cat target/ci-hwday-parts.log; echo "hwday-parts      FAIL (issue #581)"; fail=1
fi

echo "== [102] the documentation's commands with an ONNX model (issue #578) =="
cargo build -q --release -p dyne-split --bin dyne
if [ -n "$PY" ] && "$PY" -c "import numpy, onnx" > /dev/null 2>&1; then
  "$PY" scripts/docs_modes_check.py "target/release/dyne${EXE}" || { echo "docs-modes FAIL (issue #578)"; fail=1; }
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "docs-modes FAIL (needs: pip install numpy onnx)"; fail=1
else
  echo "docs-modes SKIP (numpy or onnx not installed)"
fi

echo "== [103] the parts of a model computed by ONNX Runtime, the route to a GPU, without a GPU (issue #569) =="
if [ -n "$PY" ] && "$PY" -c "import numpy, onnxruntime" > /dev/null 2>&1; then
  if GP_GOT=$("$PY" crates/dyne-gpu/tests/test_ort_worker.py 2>&1) \
     && GP_GOT=$(DYNE_PYTHON="$PY" cargo test -q -p dyne-gpu --features onnxruntime --test ort --test agreement --test engine --test turns 2>&1) \
     && GP_GOT=$(DYNE_PYTHON="$PY" cargo run -q -p dyne-gpu --features onnxruntime --bin dyne-gpu-check -- --provider cpu --small --repeat 1 2>&1); then
    echo "gpu-route        PASS (within the tolerance of Dyne's own arithmetic; a GPU that is asked for and missing is an error)"
  else
    printf '%s\n' "$GP_GOT"; echo "gpu-route        FAIL (issue #569)"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "gpu-route        FAIL (needs: pip install numpy onnxruntime)"; fail=1
else
  echo "gpu-route        SKIP (numpy or onnxruntime not installed; the parts' bits are checked by cargo test)"
fi

echo "== [104] the kernel of the physics solvers for a GPU, without a GPU (issue #585) =="
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  if KN_GOT=$("$PY" crates/dyne-gpu/tests/test_kernel_worker.py 2>&1) \
     && KN_GOT=$(DYNE_PYTHON="$PY" cargo test -q -p dyne-gpu --features cuda --test kernels --test grid 2>&1) \
     && KN_GOT=$(DYNE_PYTHON="$PY" cargo run -q -p dyne-gpu --features cuda --bin dyne-gpu-check-physics -- --target c --small 2>&1); then
    echo "gpu-kernel       PASS (compiled by a C compiler: the bits of the solver on one CPU; a missing GPU is an error)"
  else
    printf '%s\n' "$KN_GOT"; echo "gpu-kernel       FAIL (issue #585)"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "gpu-kernel       FAIL (needs: pip install numpy)"; fail=1
else
  echo "gpu-kernel       SKIP (numpy not installed)"
fi

echo "== [105] G4: the warm learned actor's linearisation along the trajectory (issue #559) =="
WJ_FD=crates/heat1d-actor/target/wasm32-unknown-unknown/release/heat1d_actor.wasm
WJ_LW=crates/heat1d-pinn-actor/target/wasm32-unknown-unknown/release/heat1d_pinn_actor.wasm
cargo build -q --release -p dyne-core --example learned_warm_jacobian
WJ_EX="target/release/examples/learned_warm_jacobian${EXE}"
WJ_TMP=$(mktemp -d)
WJ_DT=$("$PY" -c "print(repr(0.55 / 64 / 64))" || true)
if "$WJ_EX" "$WJ_FD" "$WJ_LW" --field 31 3 31 0.55 101 > "$WJ_TMP/me.txt" 2> "$WJ_TMP/h0a.txt" \
   && grep -q '^WJ-H0a holds' "$WJ_TMP/h0a.txt" \
   && "$SIM1" --wasm "$WJ_FD" --wasm-node "0=$WJ_LW" --wasm-node "2=$WJ_LW" --nodes 3 --weights 31,3,31 --points 65 \
        --steps 101 --dt "$WJ_DT" --alpha 1 --ram-cap-kb 100000 --allow-unstable --quiet \
        --field-csv "$WJ_TMP/sim.csv" --field-every 100 > /dev/null 2>&1 \
   && "$PY" - "$WJ_TMP/sim.csv" "$WJ_TMP/me.txt" <<'PYEOF'
import struct, sys
sim = [float(l.split(',')[4]) for l in open(sys.argv[1]).read().split('\n')[1:] if l and l.split(',')[1] == '100']
me = [struct.unpack('>d', bytes.fromhex(l))[0] for l in open(sys.argv[2]).read().split()]
sys.exit(0 if len(sim) == 65 and len(me) == 65 and all(a == b for a, b in zip(sim, me)) else 1)
PYEOF
then
  echo "warm-jac-h0     PASS (WJ-H0a: a restored snapshot continues bit-identically; WJ-H0b: the in-process chain equals dyne-sim after 101 steps)"
else
  cat "$WJ_TMP/h0a.txt"; echo "warm-jac-h0     FAIL (want WJ-H0a and WJ-H0b; issue #559)"; fail=1
fi
"$WJ_EX" "$WJ_FD" "$WJ_LW" --only 31 3 31 0.55 2000 2> /dev/null | tr -d '\r' > "$WJ_TMP/line.txt" || true
if [ -s "$WJ_TMP/line.txt" ] && cmp -s "$WJ_TMP/line.txt" <(tr -d '\r' < theory/guarantee/warm_jacobian_line.txt); then
  echo "warm-jac-line   PASS (the recomputed line equals theory/guarantee/warm_jacobian_line.txt)"
else
  cut -c1-200 "$WJ_TMP/line.txt"; echo "warm-jac-line   FAIL (want theory/guarantee/warm_jacobian_line.txt; issue #559)"; fail=1
fi
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  WJ_GOT=$("$PY" theory/guarantee/warm_jacobian.py 2>&1 | tr -d '\r' || true)
  printf '%s\n' "$WJ_GOT" | grep -E '^WJ-H' || true
  if printf '%s\n' "$WJ_GOT" | grep -q '^WJ-H1 .*: refuted$' && printf '%s\n' "$WJ_GOT" | grep -q '^WJ-H2 .*: refuted$'; then
    echo "warm-jac        PASS (WJ-H1 and WJ-H2 refuted, as recorded in docs/2026-12-24-g4-mixed-limit-sim.md)"
  else
    printf '%s\n' "$WJ_GOT"; echo "warm-jac        FAIL (want WJ-H1 refuted and WJ-H2 refuted; issue #559)"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "warm-jac        FAIL (numpy is required here)"; fail=1
else
  echo "warm-jac        SKIP (numpy not installed)"
fi
rm -rf "$WJ_TMP"

echo "== [120] constant-velocity prediction of one board's area: six boards against one, the module's bits and instructions (issue #666) =="
if (cd crates/motion-actor && cargo build --release --quiet --target wasm32-unknown-unknown && cargo test --release -- --nocapture) > target/ci-motion.log 2>&1 \
     && grep -q '^module: .* memory 65536 bytes' target/ci-motion.log; then
  echo "motion          PASS ($(grep '^limit 700' target/ci-motion.log | cut -d';' -f1))"
else
  tail -n 40 target/ci-motion.log; echo "motion          FAIL (issue #666)"; fail=1
fi

echo "== [130] the operators of a model have the same bits on every system (issue #623) =="
# 20 small models made by a script, one operator each and a whole transformer layer; the value is that of the operators
# before they were made faster, and of x86-64 and aarch64
OPB_WANT="20 models, sha256 469d77933a8ea2dafe5683d96f90ce3a31bcd2e40e346842922070d2d9eec7dd"
if [ -n "$PY" ] && "$PY" -c "import numpy, onnx" > /dev/null 2>&1; then
  cargo build -q --release -p dyne-split --example operator_times
  OPB_GOT=$(cd python && "$PY" -m dyne_export.operator_times --out ../target/ci-operators --bin "../target/release/examples/operator_times${EXE}" --bits 2>&1 | tr -d '\r') || true
  if [ "$OPB_GOT" = "$OPB_WANT" ]; then
    echo "operator-bits    PASS ($OPB_GOT)"
  else
    printf '%s\n' "$OPB_GOT"; echo "operator-bits    FAIL (want $OPB_WANT; issue #623)"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "operator-bits    FAIL (needs: pip install numpy onnx)"; fail=1
else
  echo "operator-bits    SKIP (numpy or onnx not installed)"
fi

echo "== [140] a device stops and nobody takes over: the others go on, and say which places are not computed (issue #621) =="
GO_TMP=$(mktemp -d)
cat > "$GO_TMP/heat.toml" <<'EOF'
[problem]
kind = "heat"
grid = [12, 8]
spacing = 0.05
dt = 0.001
steps = 60
[coefficients]
alpha = 0.5
[boundary]
kind = "insulated"
EOF
printf 'step_s: 0.05\nevents:\n  - {step: 20, stop_device: node1}\n  - {step: 40, start_device: node1}\n' > "$GO_TMP/runtime.yaml"
if cargo build -q --release -p dyne-split --bin dyne \
   && "target/release/dyne${EXE}" partition "$GO_TMP/heat.toml" --devices 4 --on-loss go_on -o "$GO_TMP/out" > "$GO_TMP/split.txt" \
   && [ ! -e "$GO_TMP/out/fallback" ] \
   && "target/release/dyne${EXE}" run "$GO_TMP/out" --runtime "$GO_TMP/runtime.yaml" --record "$GO_TMP/record" > "$GO_TMP/run.txt" 2> "$GO_TMP/err.txt" \
   && grep -q '^not computed from step 21 to step 41, and not taken over: places ' "$GO_TMP/run.txt" \
   && grep -q 'W_DEGRADED' "$GO_TMP/err.txt" && grep -q 'self-healing: 0 switches' "$GO_TMP/run.txt" \
   && "target/release/dyne${EXE}" replay "$GO_TMP/record" | grep -q '"first_difference":null'; then
  echo "going-on         PASS ($(grep '^not computed' "$GO_TMP/run.txt" | tr -d '\r'))"
else
  cat "$GO_TMP/split.txt" "$GO_TMP/run.txt" "$GO_TMP/err.txt" 2>/dev/null || true; echo "going-on         FAIL (issue #621)"; fail=1
fi
rm -rf "$GO_TMP"

echo "== [150] the parts of a plan on several computers, here as processes (issue #625) =="
# (broken connections, lost computers and refusals are in crates/dyne-split/tests/computers.rs, which cargo test ran)
cargo build -q --release -p dyne-split --bin dyne
if [ -n "$PY" ]; then
  if SC_GOT=$("$PY" scripts/two_computers.py --practice --small 2>&1); then
    echo "computers       PASS (heat and a dense ONNX model on two processes: the bits of one device)"
  else
    printf '%s\n' "$SC_GOT"; echo "computers       FAIL (issue #625)"; fail=1
  fi
else
  echo "computers       SKIP (no Python)"
fi
if [ -n "$PY" ] && "$PY" -c "import numpy, onnxruntime" > /dev/null 2>&1; then
  if SC_GOT=$(DYNE_PYTHON="$PY" cargo test -q -p dyne-gpu --features onnxruntime,cuda --test computers 2>&1); then
    echo "computers-eng   PASS (another computer's device computes with ONNX Runtime, and with the kernel: within the tolerance)"
  else
    printf '%s\n' "$SC_GOT"; echo "computers-eng   FAIL (issue #625)"; fail=1
  fi
elif [ "${REQUIRE_ONNX:-0}" = "1" ]; then
  echo "computers-eng   FAIL (needs: pip install numpy onnxruntime)"; fail=1
else
  echo "computers-eng   SKIP (numpy or onnxruntime not installed)"
fi

if [ "$fail" -ne 0 ]; then echo "CI CHECK FAILED"; exit 1; fi
echo "ALL CHECKS PASSED"
