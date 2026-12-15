#!/usr/bin/env bash
# biot's check without hardware (moved from dyne's scripts/ci-check.sh, dyne#331).
#   1. unit tests of the workspace (biot-export, biot-sim2d)
#   2. the room-shape solver (crates/sdf2d-grid-actor) builds for wasm32; its own unit tests pass
#   3. a split room-shape run on the simulated room equals the single-device run bit for bit (2x2 devices, loss);
#      also with distance sensors that move per step across the devices' borders (movesensor, dyne#369; 2x2, and 3x2
#      with loss); and a device leaving or failing, with static and moving sensors, against the lockstep run (dyne#373)
#   4. (dyne's step 17) OpenFOAM case with the walls of the room: the shape run's field written as .vti and as CSV,
#      then as an OpenFOAM case; cell and wall-face counts and the CRC-32 of T are pinned (OpenFOAM is not run)
#   then dyne's steps that use the room tools, moved here with their pinned values (headers "[dyne N]"):
#   14 (velocity import), 17 (OpenFOAM room walls, step 4 above), 18 (sensors to initial temperature), 19 (room
#   tutorial), 22 (twin growth), 25 (MJCF), 26 (boundary figure), 30 (shape completion), 33 (cp932 console),
#   36 (sensor angle errors), 37 (placement planner).
# The room tutorial's temperature uses Dyne's 2D heat solver (crates/heat2d-actor), built from a Dyne checkout at
# the pinned commit (file DYNE_REV): DYNE_SRC=<path to it>, or fetched into target/dyne-src when DYNE_SRC is unset.
# Python 3.8+ with numpy and matplotlib (REQUIRE_NUMPY=1 makes them required) and mujoco (REQUIRE_MUJOCO=1).
set -euo pipefail
EXE=""
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXE=".exe" ;; esac
fail=0
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in .venv/Scripts/python.exe .venv/bin/python python3 python; do
    if "$c" -c "import sys; sys.exit(sys.version_info < (3, 8))" > /dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "${DYNE_SRC:-}" ]; then
  DYNE_SRC="target/dyne-src"
  if [ ! -d "$DYNE_SRC/.git" ]; then
    git init -q "$DYNE_SRC"
    git -C "$DYNE_SRC" fetch -q --depth 1 https://github.com/physical-edge-native/dyne "$(cat DYNE_REV)"
    git -C "$DYNE_SRC" checkout -q FETCH_HEAD
  fi
fi
export DYNE_SRC

echo "== [1] unit tests =="
cargo build --release --workspace
cargo test --release --workspace

echo "== [2] room-shape solver (wasm32) =="
(cd crates/sdf2d-grid-actor && cargo test --release --quiet && cargo build --release --target wasm32-unknown-unknown)
WS="crates/sdf2d-grid-actor/target/wasm32-unknown-unknown/release/sdf2d_grid_actor.wasm"
SIM2="target/release/dyne-sim2d${EXE}"
FOAM="target/release/dyne-foam${EXE}"

echo "== [3] split room-shape run equals the single-device run (bit-exact) =="
line=$("$SIM2" --wasm "$WS" --scene crates/biot-sim2d/scenes/room6.txt --px 2 --py 2 --steps 120 --loss 0.1 --quiet \
       | grep -E "PASS|FAIL" | tail -n 1 || true)
printf '%-16s %s\n' "shape-2x2-loss" "$line"
case "$line" in *"PASS (bit-exact)"*) ;; *) fail=1 ;; esac
for args in "--px 2 --py 2" "--px 3 --py 2 --loss 0.15 --lat-ms 5 --seed 4"; do
  # shellcheck disable=SC2086
  line=$("$SIM2" --wasm "$WS" --scene crates/biot-sim2d/scenes/room6_movesensor.txt $args --steps 120 --quiet \
         | grep -E "PASS|FAIL" | tail -n 1 || true)
  printf '%-16s %s\n' "shape-movesensor" "$line"
  case "$line" in *"PASS (bit-exact)"*) ;; *) fail=1 ;; esac
done
# dyne#373: a device leaving or failing with the shape solver equals the same blocks run in lockstep
for args in "--scene crates/biot-sim2d/scenes/room6.txt --px 3 --py 2 --leave 4@40 --loss 0.1 --lat-ms 3 --seed 2" \
            "--scene crates/biot-sim2d/scenes/room6_movesensor.txt --px 2 --py 2 --leave 1@50" \
            "--scene crates/biot-sim2d/scenes/room6_movesensor.txt --px 2 --py 2 --fail 3@60"; do
  # shellcheck disable=SC2086
  line=$("$SIM2" --wasm "$WS" $args --steps 120 --quiet | grep -E "PASS|FAIL" | tail -n 1 || true)
  printf '%-16s %s\n' "shape-leave" "$line"
  case "$line" in *"PASS (bit-exact)"*) ;; *) fail=1 ;; esac
done
# dyne#370: free cells left by a moving sensor are not counted as surface; the score is like the static scene's
MEAN=$("$SIM2" --wasm "$WS" --scene crates/biot-sim2d/scenes/room6_movesensor.txt --px 2 --py 2 --steps 120 --quiet \
       | sed -n 's/^shape: surface points [0-9]* | |phi-truth| mean \([0-9.]*\) m.*/\1/p')
if [ -n "$MEAN" ] && awk -v m="$MEAN" 'BEGIN { exit !(m < 0.02) }'; then
  echo "movesensor-score PASS (mean |phi-truth| $MEAN m < 0.02 m)"
else
  echo "movesensor-score FAIL (mean |phi-truth| '$MEAN' m, want < 0.02 m; dyne#370)"; fail=1
fi

echo "== [4] OpenFOAM case with the walls of the room (OpenFOAM not run) =="
RD="target/ci-foam-room"
rm -rf "$RD"; mkdir -p "$RD"
ROOM_CELLS=2711; ROOM_WALL_FACES=387; ROOM_T_CRC=1e8f4034
out=$("$SIM2" --wasm "$WS" --scene crates/biot-sim2d/scenes/room6.txt --px 2 --py 2 --steps 120 --quiet \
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
  echo "${info:-}"; echo "foam room walls  FAIL (expected $ROOM_CELLS cells, $ROOM_WALL_FACES wall faces, T crc32 $ROOM_T_CRC)"; fail=1
fi

echo "== [dyne 14] OpenFOAM velocity import (OpenFOAM not run) =="
FD="target/ci-foam"; rm -rf "$FD"; mkdir -p "$FD"
VTI="target/release/dyne-vti${EXE}"
FX="crates/biot-export/tests/fixtures/openfoam-velocity"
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

echo "== [dyne 18] initial temperature from point sensors in the walled room (OpenFOAM not run) (issue #92) =="
SENS="crates/biot-export/tests/fixtures/sensors-room6.csv"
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

echo "== [dyne 19] room tutorial, simulator part: shape and nudged temperature, pinned bits (issue #96) =="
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

echo "== [dyne 22] how the room twin grows: coverage per step and snapshots (issue #157) =="
GD=target/ci-twin-growth
rm -rf "$GD"; mkdir -p "$GD"
out=$("$SIM2" --wasm "$WS" --scene crates/biot-sim2d/scenes/room6_move_pan4h.txt --px 2 --py 2 --steps 64 --quiet \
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

echo "== [dyne 25] room shape as MJCF for MuJoCo, tutorial room and 2026-11-21 real room (issue #193) =="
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

echo "== [dyne 26] the boundary figure: regions, interfaces and boundary of the tutorial room (issue #195) =="
if [ -n "$PY" ] && "$PY" -c "import numpy" > /dev/null 2>&1; then
  if ! "$PY" scripts/boundary_figure.py --check; then
    echo "boundary-figure  FAIL"; fail=1
  fi
elif [ "${REQUIRE_NUMPY:-0}" = "1" ]; then
  echo "boundary-figure  FAIL (needs: pip install numpy)"; fail=1
else
  echo "boundary-figure  SKIP (numpy not installed)"
fi

echo "== [dyne 30] time until the hardware room shape is complete, 2026-11-21 shape exports (issue #161) =="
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

echo "== [dyne 33] scripts/isaaclab_go2_room.py prints on a cp932 console (issue #120) =="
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

echo "== [dyne 36] room shape with angle errors of the distance sensors (issue #153) =="
if [ -n "$PY" ]; then
  if "$PY" scripts/yaw_error_sweep.py --check > target/ci-yaw-error.log 2>&1; then
    echo "yaw-error        PASS ($(head -n 1 target/ci-yaw-error.log))"
  else
    cat target/ci-yaw-error.log; echo "yaw-error        FAIL"; fail=1
  fi
else
  echo "yaw-error        SKIP (no Python)"
fi

echo "== [dyne 37] device placement planner (issue #200) =="
PLACE="target/release/dyne-place$EXE"
PD="target/ci-place"; rm -rf "$PD"; mkdir -p "$PD"
place_ok=1
p1=$("$PLACE" --scene measured/2026-11-21-siteA-shape/scene/room1120_meas.txt --devices 2,4,6 | grep -E '^place: [0-9]+ devices') \
  || place_ok=0
p2=$("$PLACE" --scene crates/biot-sim2d/scenes/room6.txt --devices 2,4,6 | grep -E '^place: [0-9]+ devices') || place_ok=0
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


if [ "$fail" -ne 0 ]; then echo "CI CHECK FAILED"; exit 1; fi
echo "ALL CHECKS PASSED"
