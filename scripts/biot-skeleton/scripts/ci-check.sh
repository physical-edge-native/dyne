#!/usr/bin/env bash
# biot's check without hardware (moved from dyne's scripts/ci-check.sh, dyne#331).
#   1. unit tests of the workspace (biot-export, biot-sim2d)
#   2. the room-shape solver (crates/sdf2d-grid-actor) builds for wasm32; its own unit tests pass
#   3. a split room-shape run on the simulated room equals the single-device run bit for bit (2x2 devices, loss)
#   4. (dyne's step 17) OpenFOAM case with the walls of the room: the shape run's field written as .vti and as CSV,
#      then as an OpenFOAM case; cell and wall-face counts and the CRC-32 of T are pinned (OpenFOAM is not run)
# Steps of dyne's check that use the room tools are moved here in follow-up pull requests.
set -euo pipefail
EXE=""
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXE=".exe" ;; esac
fail=0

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

if [ "$fail" -ne 0 ]; then echo "CI CHECK FAILED"; exit 1; fi
echo "ALL CHECKS PASSED"
