"""Photographs of Open Images V4 for measuring a depth model and its conversions (issue #561).

    python -m dyne_export.photographs list --csv validation-images-with-rotation.csv --count 200 --out list.json --table pictures.md
    python -m dyne_export.photographs inputs --list list.json --model model.onnx --pictures DIR --out DIR2
    python -m dyne_export.photographs measure --list list.json --inputs DIR2 --outputs NAME=DIR3 ...

`list` takes the rows whose licence is CC BY 2.0 in rising order of ImageID and writes a table with authors. `inputs` fetches the
pictures, turns one by the list's `Rotation` (degrees against the clock) if it is given and not 0, scales the shorter
side to the model's (bicubic), cuts out the middle, normalises as `dyne_export.pairs` does, and runs the original in ONNX
Runtime with one thread. The first half of the pictures is for the baselines, the second for the measures. `measure` compares what `dyne run --inputs DIR2/measure
--outputs DIR3` wrote with the original's outputs and prints a table. No picture is passed on.

Written by an AI assistant (Claude Code), 2026-12-29.
"""

import argparse
import csv
import json
import os
import sys
import urllib.request

import numpy as np

from . import common, pairs

LICENCE = "https://creativecommons.org/licenses/by/2.0/"
PLACE = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"


def choose(path, count):
    with open(path, encoding="utf-8", newline="") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["License"] == LICENCE), key=lambda r: r["ImageID"])
    return [{k: r[k] for k in ("ImageID", "Author", "License", "Rotation", "OriginalLandingURL")} for r in rows[:count]]


def table(rows):
    clean = lambda s: " ".join(s.replace("|", "/").split())
    half = len(rows) // 2
    lines = ["| ImageID | author | licence | page | used for |", "|---|---|---|---|---|"]
    lines += [f"| {r['ImageID']} | {clean(r['Author'])} | CC BY 2.0 | {r['OriginalLandingURL']} | {'baselines' if k < half else 'measures'} |" for k, r in enumerate(rows)]
    return "\n".join(lines) + "\n"


def prepared(path, rotation, height, width):
    """The middle of a picture as the model reads it, (3, height, width)."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        if rotation:
            image = image.rotate(rotation, expand=True)
        scale = max(width / image.width, height / image.height)
        w, h = width / scale, height / scale
        left, top = (image.width - w) / 2, (image.height - h) / 2
        piece = image.resize((width, height), Image.Resampling.BICUBIC, box=(max(left, 0), max(top, 0), min(left + w, image.width), min(top + h, image.height)))
    values = np.asarray(piece, dtype=np.float32) / 255
    return ((values - np.asarray(pairs.MEAN, np.float32)) / np.asarray(pairs.DEVIATION, np.float32)).transpose(2, 0, 1)


def write(path, array):
    from onnx import numpy_helper

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(numpy_helper.from_array(np.ascontiguousarray(array)).SerializeToString())


def read(path):
    import onnx
    from onnx import numpy_helper

    with open(path, "rb") as f:
        return numpy_helper.to_array(onnx.TensorProto.FromString(f.read())).astype(np.float64).ravel()


def inputs(a):
    rows = json.load(open(a.list, encoding="utf-8"))
    session = common.open_session(a.model)
    port = session.get_inputs()[0]
    height, width = port.shape[-2:]
    os.makedirs(a.pictures, exist_ok=True)
    for k, r in enumerate(rows):
        file = os.path.join(a.pictures, r["ImageID"] + ".jpg")
        if not os.path.exists(file):
            urllib.request.urlretrieve(PLACE.format(r["ImageID"]), file + ".part")
            os.replace(file + ".part", file)
        x = prepared(file, float(r["Rotation"] or 0), height, width).reshape(port.shape)
        folder = os.path.join(a.out, "baselines" if k < len(rows) // 2 else "measure", f"{k:04}")
        write(os.path.join(folder, "input_0.pb"), x)
        for i, y in enumerate(session.run(None, {port.name: x})):
            write(os.path.join(a.out, "original", f"{k:04}", f"output_{i}.pb"), y)
    with open(os.path.join(a.out, "outputs.json"), "w", encoding="utf-8") as f:
        json.dump([o.name for o in session.get_outputs()], f)
    print(f"{len(rows)} pictures")


def score(got, want):
    """1 minus the relative L2 distance over all numbers."""
    return 1 - float(np.sqrt(((got - want) ** 2).sum() / (want ** 2).sum()))


def measure(a):
    names = json.load(open(os.path.join(a.inputs, "outputs.json"), encoding="utf-8"))
    total = len(json.load(open(a.list, encoding="utf-8")))
    half = total // 2
    load = lambda root, k: [read(os.path.join(root, f"{k:04}", f"output_{i}.pb")) for i in range(len(names))]
    stack = lambda root, ks: [np.stack(v) for v in zip(*(load(root, k) for k in ks))]
    first, want = stack(os.path.join(a.inputs, "original"), range(half)), stack(os.path.join(a.inputs, "original"), range(half, total))
    n = total - half
    picture = lambda y: y.shape[1] > 100  # a picture; the others are a camera's few numbers
    answers = {
        # of the camera, whose numbers have places of their own, every number's own mean
        "a constant (mean over the first pictures)": [np.full_like(w, f.mean()) if picture(f) else np.repeat(f.mean(0)[None], n, 0) for f, w in zip(first, want)],
        "the mean picture of the first pictures": [np.repeat(f.mean(0)[None], n, 0) for f in first],
        "the output for the picture before": [np.concatenate([f[-1:], w[:-1]]) for f, w in zip(first, want)],
        "KNOWS THE ANSWER: the picture's own mean": [np.repeat(w.mean(1, keepdims=True), w.shape[1], 1) for w in want],
    }
    known = {}
    for name in list(answers)[:3]:
        for i in range(2):
            each = [score(g, w) for g, w in zip(answers[name][i], want[i])]
            if i not in known or score(answers[name][i], want[i]) > known[i][0]:
                known[i] = (score(answers[name][i], want[i]), name, each)
    for spec in a.outputs:
        name, root = spec.split("=", 1)
        answers[name] = stack(root, range(half, total))
    deviation = [w.std() for w in want]
    joined = lambda y: np.concatenate([v / d for v, d in zip(y, deviation)], axis=1)
    print("best baseline: " + "; ".join(f"{names[i]}: {known[i][1]}" for i in known))
    print("| answer | all | " + " | ".join(names) + " | " + " | ".join(f"{names[i]}: median | 10th percentile | worst | pictures lost to the best baseline" for i in known) + " |")
    print("|---|" + "---:|" * (1 + len(names) + 4 * len(known)))
    for name, y in answers.items():
        cells = [f"{score(joined(y), joined(want)):.3f}"] + [f"{score(g, w):.3f}" for g, w in zip(y, want)]
        for i in known:
            each = [score(g, w) for g, w in zip(y[i], want[i])]
            cells += [f"{np.median(each):.3f}", f"{np.percentile(each, 10):.3f}", f"{min(each):.3f}", str(sum(e < b for e, b in zip(each, known[i][2])))]
        print(f"| {name} | " + " | ".join(cells) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["list", "inputs", "measure"])
    for name in ("--csv", "--list", "--model", "--pictures", "--inputs", "--out", "--table"):
        p.add_argument(name)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--outputs", nargs="*", default=[])
    a = p.parse_args()
    if a.what == "list":
        rows = choose(a.csv, a.count)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(rows, f)
        with open(a.table, "w", encoding="utf-8", newline="\n") as f:
            f.write(table(rows))
        return
    sys.exit(inputs(a) if a.what == "inputs" else measure(a))


if __name__ == "__main__":
    main()
