#!/usr/bin/env python3
"""Check docs/2026-12-12-bit-exact-conditions.md against scripts/ci-check.sh (issue #365).

Every row of the document's tables (A1, A2, ..., B1, ...) must say what backs it (its last cell is not empty), and every
CI step it cites ("step 4", "steps 3, 4, 10-12", "step 4b") must exist as a "== [N]" section of scripts/ci-check.sh.
A row that is not tested says why ("not claimed", "not planned", "no test yet"), and those are listed.

Written by an AI assistant (Claude Code), 2026-12-15.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "2026-12-12-bit-exact-conditions.md"
CI = ROOT / "scripts" / "ci-check.sh"

STEP = re.compile(r"\bsteps? (\d+[a-z]?(?:\s*[–-]\s*\d+)?(?:\s*(?:,|and)\s*\d+[a-z]?(?:\s*[–-]\s*\d+)?)*)")


def cited_steps(cell):
    out = []
    for m in STEP.finditer(cell):
        for part in re.split(r"\s*(?:,|and)\s*", m.group(1)):
            r = re.fullmatch(r"(\d+)\s*[–-]\s*(\d+)", part)
            if r:
                out += [str(k) for k in range(int(r.group(1)), int(r.group(2)) + 1)]
            elif part:
                out.append(part)
    return out


def main():
    sections = set(re.findall(r"== \[([0-9]+[a-z]?)\]", CI.read_text(encoding="utf-8")))
    rows = [l for l in DOC.read_text(encoding="utf-8").splitlines() if re.match(r"\| [AB]\d+ \|", l)]
    bad, untested, n_steps = [], [], 0
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        name, backed = cells[0], cells[-1]
        if not backed:
            bad.append(f"{name}: names nothing that backs it")
            continue
        steps = cited_steps(backed)
        n_steps += len(steps)
        for s in steps:
            if s not in sections:
                bad.append(f"{name}: cites step {s}, which scripts/ci-check.sh does not have")
        if not steps and re.search(r"not claimed|not planned|no test yet", backed):
            untested.append(name)
    if len(rows) < 10:
        bad.append(f"only {len(rows)} rows found; the tables' format changed")
    for b in bad:
        print("FAIL", b)
    if bad:
        return 1
    print(f"{len(rows)} rows, {n_steps} cited CI steps all exist; not tested by design: {', '.join(untested) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
