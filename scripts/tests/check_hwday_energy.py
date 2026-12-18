#!/usr/bin/env python3
"""Check scripts/hwday_energy.py summarise on a synthetic day (issue #467). Exit 1 on a difference.

  python scripts/tests/check_hwday_energy.py WORK_DIR

The readings are constant within each state, so the energies have closed forms: with 5.0 V,
  S0 100 mA, S1a 150 mA at 200 messages/s (256 B), S1b 140 mA at 50 messages/s (1024 B), S2 180 mA at 100 steps/s,
  S0off 60 mA, S3 130 mA at 100 steps/s,
E_msg(S1a) = 5 * 0.050 / 200 = 1.25e-3 J, E_msg(S1b) = 5 * 0.040 / 50 = 4e-3 J, b = (4e-3 - 1.25e-3) / (8192 - 2048),
E_step = 5 * 0.080 / 100 = 4e-3 J, E_step(radio off) = 5 * 0.070 / 100 = 3.5e-3 J. A difference under three
resolutions is an upper bound. Standard library only. Written by an AI assistant (Claude Code), 2026-12-18.
"""
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import hwday_energy as H  # noqa: E402


def line(state, ma, board=None, rep=1):
    return {"state": state, "rep": rep, "readings_mA": [ma] * 12, "range": "200mA", "resolution_mA": 0.1,
            "voltage_V": 5.0, "board": board or {}}


def main():
    work = sys.argv[1]
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    lines = [
        line("S0", 100.0), line("S0", 100.0, rep=2),
        line("S1a", 150.0, {"energy_send": {"sent": 12000, "elapsed_ms": 60000}}),
        line("S1b", 140.0, {"energy_send": {"sent": 3000, "elapsed_ms": 60000}}),
        line("S2", 180.0, {"field2d": [[0.0, 0], [10.0, 1000]]}),
        line("S0off", 60.0, {"energy_radio": {"radio": "back", "running": False, "step_off": -1, "step_on": -1, "off_ms": 65000}}),
        line("S3", 130.0, {"energy_radio": {"radio": "back", "running": True, "step_off": 0, "step_on": 6500, "off_ms": 65000}}),
    ]
    with open(os.path.join(work, "readings.jsonl"), "w", encoding="utf-8") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    s = H.summarise(work, 1.0, 3.0, 400000)
    e = {x["name"]: x for x in s["energies"]}
    b = (4e-3 - 1.25e-3) / (8192 - 2048)
    want = {
        "E_msg (S1a, 256 B)": 1.25e-3, "E_msg (S1b, 1024 B)": 4e-3, "E_bit (S1a, 256 B)": 1.25e-3 / 2048,
        "E_bit (S1b, 1024 B)": 4e-3 / 8192, "E_step (S2)": 4e-3, "E_step, radio off (S3)": 3.5e-3,
        "b (energy per bit sent, from E_msg = a + b bits)": b,
        "a (energy per message, from E_msg = a + b bits)": 1.25e-3 - b * 2048, "E_instr": 4e-3 / 400000,
    }
    bad = []
    for k, v in want.items():
        got = e.get(k, {}).get("value_J")
        if got is None or not math.isclose(got, v, rel_tol=1e-12):
            bad.append(f"{k}: got {got}, want {v}")
    if not math.isclose(s["ratios"]["bits_per_step"], 4e-3 / b, rel_tol=1e-12):
        bad.append(f"bits_per_step {s['ratios']['bits_per_step']}")
    # every state's uncertainty includes the meter: 1 % + 3 counts of 0.1 mA, / sqrt(3), with no spread
    if not math.isclose(s["states"]["S0"]["u_mA"], (1.0 + 0.3) / math.sqrt(3), rel_tol=1e-12):
        bad.append(f"S0 uncertainty {s['states']['S0']['u_mA']}")
    # a difference under three resolutions is an upper bound
    ub = H.energy("t", (100.2, 0.1, 0.1), (100.0, 0.1, 0.1), (5.0, 0.01, False), 100.0, "step")
    if "upper_bound_J" not in ub or not math.isclose(ub["upper_bound_J"], 5.0 * 0.3e-3 / 100.0, rel_tol=1e-12):
        bad.append(f"upper bound {ub}")
    md = H.markdown(s)
    if "| E_step (S2) | 0.004 J per step" not in md:
        bad.append("markdown")
    for x in bad:
        print("FAIL " + x)
    print("hwday energy: " + ("FAIL" if bad else "E_msg, E_bit, a + b bits, E_step (radio on and off), E_instr, ratio and upper bound as computed by hand"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
