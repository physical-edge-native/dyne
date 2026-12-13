#!/usr/bin/env bash
# Export the digital twin's files from dyne into a new git repository for physical-edge-native/biot (issue #331).
#
#   bash scripts/biot-export.sh OUT_DIR [REV]
#
# REV defaults to origin/main. dyne must have its full history (git fetch --unshallow).
#
# History (decided by the coordinator, 2026-12-13, in #331): every directory that moves whole is exported with
# `git subtree split`, which keeps its full history, and added to OUT_DIR under its new path with `git subtree add`.
# Files that move one by one are copied without history, in one commit that names the dyne commit they came from.
# Stock git only. The commits the script makes carry REV's commit date, so the same REV gives the same tree.
#
# Nothing is removed from dyne here. dyne removes the moved paths only after biot's CI is green (#331, step 3).
#
# Written by an AI assistant (Claude Code), 2026-12-13.
set -euo pipefail

OUT=${1:?usage: biot-export.sh OUT_DIR [REV]}
REV=${2:-origin/main}
SRC=$(git rev-parse --show-toplevel)
cd "$SRC"
[ "$(git rev-parse --is-shallow-repository)" = "false" ] || { echo "dyne is a shallow clone: git fetch --unshallow" >&2; exit 1; }
SHA=$(git rev-parse --verify "$REV^{commit}")
DATE=$(git show -s --format=%cI "$SHA")
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 1; }

# Directories that move whole: "path in dyne:path in biot"
DIRS=(
  "crates/sdf2d-grid-actor:crates/sdf2d-grid-actor"
  "crates/dyne-export:crates/biot-export"
  "crates/dyne-sim2d:crates/biot-sim2d"
  "vl53-eval:vl53-eval"
  "measured/2026-11-21-siteA-shape:measured/2026-11-21-siteA-shape"
  "measured/2026-10-11-vl53l5cx:measured/2026-10-11-vl53l5cx"
  "docs/demo/siteA-mujoco:docs/demo/siteA-mujoco"
  "docs/demo/siteA-openfoam:docs/demo/siteA-openfoam"
)

# Files that move one by one (same path in biot), copied without history
FILES=(
  scripts/twin_demo.py scripts/twin_demo.ps1 scripts/twin_demo_view.html scripts/twin_fake_nodes.py
  scripts/twin_growth.py scripts/twin_live.py scripts/twin_live_demo.ps1 scripts/twin_physics.py
  scripts/room_shape_completion.py scripts/room_temp_learn_walls.py scripts/room_temp_model_error.py
  scripts/tutorial_room.py scripts/tutorial_room.sh scripts/tutorial_room.ps1
  scripts/coverage_study.py scripts/dynamic_shape_sweep.py scripts/shape_speedup_sweep.py scripts/dyne_shape_msg.py
  scripts/boundary_figure.py scripts/usd_check.py scripts/mjcf_check.py scripts/mjcf_room_check.py
  scripts/isaac_sim_room.py scripts/isaaclab_room.py scripts/isaaclab_go2_room.py scripts/isaaclab_nav_task.py
  scripts/rl_room_env.py scripts/rl_train_ppo.py scripts/vl53_log.py scripts/yaw_error_sweep.py
  docs/en/tutorial-room.md docs-site/tutorials/real-room.md
  docs-site/results/twin-growth.md docs-site/results/room-twin-cost.md
  docs-site/img/twin-growth-curve.png docs-site/img/twin-growth-snapshots.png docs-site/img/twin-growth.gif
)

export GIT_AUTHOR_DATE="$DATE" GIT_COMMITTER_DATE="$DATE"
export GIT_AUTHOR_NAME="${GIT_AUTHOR_NAME:-$(git config user.name || echo biot-export)}"
export GIT_AUTHOR_EMAIL="${GIT_AUTHOR_EMAIL:-$(git config user.email || echo noreply@github.com)}"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"

git init -q -b main "$OUT"
cat > "$OUT/EXPORTED_FROM_DYNE.md" <<EOF
# Exported from dyne

This repository's first commits were exported from https://github.com/physical-edge-native/dyne at commit
\`$SHA\` by \`scripts/biot-export.sh\` (dyne issue #331).

- Directories that moved whole keep their history (\`git subtree split\`):
$(for p in "${DIRS[@]}"; do echo "  - \`${p%%:*}\` → \`${p##*:}\`"; done)
- Files that moved one by one were copied without history; their history is in dyne up to that commit:
$(for f in "${FILES[@]}"; do echo "  - \`$f\`"; done)
EOF
git -C "$OUT" add EXPORTED_FROM_DYNE.md
git -C "$OUT" commit -q -m "Start biot: exported from physical-edge-native/dyne at $SHA (dyne#331)"

for pair in "${DIRS[@]}"; do
  from=${pair%%:*}; to=${pair##*:}
  [ -n "$(git ls-tree "$SHA" -- "$from")" ] || { echo "missing in dyne at $SHA: $from" >&2; exit 1; }
  split=$(git subtree split -q --prefix="$from" "$SHA")
  git -C "$OUT" fetch -q "$SRC" "$split"
  git -C "$OUT" subtree add -q --prefix="$to" FETCH_HEAD -m "Add $to with its history from dyne's $from at $SHA (dyne#331)"
  echo "moved with history: $from -> $to ($(git rev-list --count "$split") commits)"
done

for f in "${FILES[@]}"; do
  git cat-file -e "$SHA:$f" 2>/dev/null || { echo "missing in dyne at $SHA: $f" >&2; exit 1; }
  mkdir -p "$OUT/$(dirname "$f")"
  git cat-file blob "$SHA:$f" > "$OUT/$f"
  # keep the executable bit
  if [ "$(git ls-tree "$SHA" -- "$f" | cut -c1-6)" = "100755" ]; then chmod +x "$OUT/$f"; fi
done
git -C "$OUT" add -A
git -C "$OUT" commit -q -F - <<EOF
Copy the twin's single files from dyne at $SHA (dyne#331)

Moved from physical-edge-native/dyne at $SHA; history is in dyne. Files:
$(printf '%s\n' "${FILES[@]}")
EOF
echo "copied without history: ${#FILES[@]} files"

# The exported tree must equal dyne's at SHA: every moved directory and file, bit for bit
for pair in "${DIRS[@]}"; do
  [ "$(git -C "$OUT" rev-parse "HEAD:${pair##*:}")" = "$(git rev-parse "$SHA:${pair%%:*}")" ] \
    || { echo "tree differs: ${pair%%:*}" >&2; exit 1; }
done
for f in "${FILES[@]}"; do
  [ "$(git -C "$OUT" rev-parse "HEAD:$f")" = "$(git rev-parse "$SHA:$f")" ] || { echo "file differs: $f" >&2; exit 1; }
done
echo "checked: every moved directory and file equals dyne's at $SHA"
echo "exported dyne $SHA to $OUT: $(git -C "$OUT" rev-list --count HEAD) commits, head $(git -C "$OUT" rev-parse HEAD)"
