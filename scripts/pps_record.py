#!/usr/bin/env python3
"""Log a PPS recorder's serial output with the PC's time on each line (issue #291).

The recorder (pps-recorder/) prints one line per edge. This writes each line as "<PC time in s> <line>", so that
scripts/pps_analyze.py --recorder can merge several recorders by second. Run one per recorder, at the same time,
on the PC that serves the devices' time (its clock is the time the devices sync to).

    python scripts/pps_record.py --port COM5 --out rec1.txt
    python scripts/pps_record.py --port COM6 --out rec2.txt --seconds 900

Needs pyserial (installed with ESP-IDF's Python environment; otherwise: pip install pyserial).
Stop with Ctrl+C. Written with an AI assistant (Claude Code).
"""
import argparse
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="serial port of the recorder (COM5, /dev/ttyUSB0, ...)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", required=True, help="log file to write")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this many seconds (default: until Ctrl+C)")
    a = ap.parse_args()
    try:
        import serial
    except ImportError:
        print("pyserial is needed: pip install pyserial", file=sys.stderr)
        return 2
    end = time.time() + a.seconds if a.seconds > 0 else None
    n_edges = 0
    with serial.Serial(a.port, a.baud, timeout=0.5) as ser, open(a.out, "w", encoding="utf-8") as out:
        ser.dtr = False  # do not hold the board in reset or boot mode
        ser.rts = False
        buf = b""
        last_report = time.time()
        try:
            while end is None or time.time() < end:
                chunk = ser.read(ser.in_waiting or 1)
                now = time.time()
                if not chunk:
                    continue
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    text = line.decode("utf-8", "replace").strip()
                    if not text:
                        continue
                    out.write(f"{now:.6f} {text}\n")
                    if text.startswith("E,"):
                        n_edges += 1
                    elif text.startswith("#"):
                        print(text)
                if now - last_report >= 10:
                    out.flush()
                    print(f"{n_edges} edges so far")
                    last_report = now
        except KeyboardInterrupt:
            pass
    print(f"wrote {a.out}: {n_edges} edges")
    return 0


if __name__ == "__main__":
    sys.exit(main())
