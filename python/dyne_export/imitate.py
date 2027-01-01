"""Train a converted controller in the closed loop: move the body with it, ask the original what it would have answered, train on (issue #561).

    python -m dyne_export.imitate --model controller.onnx --limbs-file limbs.txt --devices device.yaml --body module:name --out DIR
        [--body-arg TEXT]... [--rolls 4] [--first-rolls 4] [--noise 0.1] [--steps 2000] [--max-rounds N] [--max-cpu-hours H] [--seed 0] [-- options of dyne partition]

A model trained only on the states the original passes through leaves them after a few small errors, and has never seen what comes then. So the states
the converted model itself comes to are added, each with the original's answer to it, and the training goes on (the method called DAgger, Ross, Gordon
and Bagnell, 2011).

**The body** is the caller's: `name(*body_args)` of `module` gives an object with

    roll(answer) -> dict    moves the body once from its start; `answer(row)` takes all input numbers of the controller, one input after the
                            other, and gives all its outputs. The dict has `score` (a number, larger is better: how long the body kept going) and `completed`
                            (whether it went to the end), and may have more, which is written down.

It must do the same every time it gets the same answers. The original runs in ONNX Runtime.

**Round 0**: `--first-rolls` rolls with the original, the first undisturbed, the others with a disturbance added to what moves the body (`--noise` standard
deviations of each output); then a training. **Every other round**: one roll with the converted model alone, divided over its devices (`dyne run DIR --serve`),
which is the test. If it goes to the end, the work is done. If not, `--rolls` - 1 more rolls in which the converted model and the original move the body
in turns, for 10 to 100 uses each, so that states from all of the motion are found; then the training goes on with `--steps` more steps on all states so far,
the last quarter with a tenth of the learning rate. Every eighth state is never trained on.

**Late and lost messages**: with `-- --late-steps 0,1,2 --lost-shares 0,0.1` the training takes the states in their order, with the messages of earlier steps
as they come late or not at all (`dyne partition` needs the lengths of the rolls for that, and gets them). The rolls themselves are on time.

**DIR** holds `rolls-NNNN.npy` (states with the original's answers) and `.json` (what the rolls gave), `model-NNNN` (the last model and the best one), `spent.json` and
`log.txt`, a line per round. The same command goes on where it stopped, and gives the same models as without the stop. The processor time counts everything: rolls, the original,
the trainings, also of what was interrupted (to about 10 s); `--max-cpu-hours` ends the work (the last model is still tested, one roll). Only a training that this limit cuts short depends on the machine's speed.

**The files hold what the original answered**: what its licence says of copies and derived models holds for them.

Needs NumPy and ONNX Runtime, and a system that reports the processor time of child processes (Linux, macOS). Written by an AI assistant (Claude Code), 2026-12-31.
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np


class Clock:
    """The processor time of this program and its children, over all its runs."""

    def __init__(self, path):
        self.path = path
        self.before = 0.0
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.before = json.load(f)["cpu_seconds"]
        self.start = sum(os.times()[:4])

    def spent(self, child=None):
        now = self.before + sum(os.times()[:4]) - self.start
        try:
            with open(f"/proc/{child}/stat", encoding="ascii") as f:
                # (user and system time of a child that still runs; elsewhere it is counted once it has ended)
                now += sum(int(v) for v in f.read().rsplit(")", 1)[1].split()[11:13]) / os.sysconf("SC_CLK_TCK")
        except OSError:
            pass
        return now

    def write(self, child=None):
        replace(self.path, json.dumps({"cpu_seconds": self.spent(child)}) + "\n")


def replace(path, text):
    with open(path + ".part", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(path + ".part", path)


def original(path):
    """`answer(row)` of an ONNX model, and the names and lengths of its inputs."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    ports = session.get_inputs()
    if any(p.type != "tensor(float)" or not all(isinstance(d, int) for d in p.shape) for p in ports):
        raise SystemExit("E_BAD_INPUT: inputs of 32-bit numbers with fixed shapes are expected")
    ends = np.cumsum([int(np.prod(p.shape)) for p in ports])

    def answer(row):
        given = {p.name: x.reshape(p.shape) for p, x in zip(ports, np.split(np.asarray(row, np.float32), ends[:-1]))}
        return np.concatenate([y.ravel() for y in session.run(None, given)])

    return answer, int(ends[-1])


class Served:
    """`answer(row)` of a converted model, by `dyne run DIR --serve`."""

    def __init__(self, dyne, directory):
        self.process = subprocess.Popen([dyne, "run", directory, "--serve", "--skip-verify"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        line = self.process.stdout.readline()
        if not line:
            raise SystemExit(f"dyne run {directory} --serve ended with {self.process.wait()}")
        self.outputs = sum(p["elements"] for p in json.loads(line)["outputs"])

    def __call__(self, row):
        self.process.stdin.write(row.astype("<f8").tobytes())
        self.process.stdin.flush()
        data = self.process.stdout.read(8 * self.outputs)
        if len(data) != 8 * self.outputs:
            raise SystemExit(f"dyne run --serve ended with {self.process.wait()}")
        return np.frombuffer(data, "<f8").astype(np.float32)

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def roll(body, teacher, moves):
    """One roll in which `moves(step, row, the original's answer)` moves the body: the rows with the original's answers, and what the body says."""
    rows = []

    def answer(row):
        row = np.asarray(row, dtype=np.float32).ravel()
        right = teacher(row)
        rows.append(np.concatenate([row, right]))
        return moves(len(rows) - 1, row, right)

    said = dict(body.roll(answer))
    kept = np.array(rows, dtype=np.float32)
    kept = kept[np.isfinite(kept).all(axis=1)]
    return kept, {"score": float(said.pop("score")), "completed": bool(said.pop("completed")), "uses": len(rows), "rows": len(kept), **said}


def first_rolls(body, teacher, inputs, count, noise, seed):
    """The rolls of round 0."""
    rows, said = [], []
    size = None
    for k in range(count):
        rng = np.random.default_rng([seed, 0, k])
        moves = (lambda _, row, right: right) if k == 0 else (lambda _, row, right: (right + noise * size * rng.standard_normal(len(right))).astype(np.float32))
        got, what = roll(body, teacher, moves)
        rows.append(got)
        said.append(what)
        if k == 0:
            size = got[:, inputs:].std(axis=0)
    return rows, said


def turns(rng):
    """Whose turn it is at every step: True for the converted model."""
    who = bool(rng.integers(2))
    while True:
        for _ in range(int(rng.integers(10, 101))):
            yield who
        who = not who


def next_rolls(body, teacher, student, count, seed, number):
    """The rolls of a later round: the converted model alone, then in turns with the original."""
    rows, said = [], []
    for k in range(count):
        who = turns(np.random.default_rng([seed, number, k]))
        got, what = roll(body, teacher, lambda _, row, right: student(row) if k == 0 or next(who) else right)
        rows.append(got)
        said.append(what)
        if what["completed"] and k == 0:
            break
    return rows, said


def in_order(files, path):
    """All rows in one file in their order, and beside it how many rows every roll has."""
    np.save(path, np.concatenate([np.load(f) for f in files]))
    lengths = [x["rows"] for f in files for x in json.load(open(f[: -len(".npy")] + ".json", encoding="utf-8"))]
    replace(path + ".lengths", " ".join(map(str, lengths)) + "\n")


def write_pairs(files, path):
    """All rows in one file, every eighth at its end: `dyne partition` sets the last eighth aside, so it is always the same rows and some of every round."""
    all_rows = np.concatenate([np.load(f) for f in files])
    aside = np.arange(len(all_rows)) % 8 == 7
    np.save(path, np.concatenate([all_rows[~aside], all_rows[aside]]))
    return len(all_rows)


def train(args, clock, more, out, resume):
    """One training: its last quarter with a tenth of the learning rate. `False` if the limit of processor time does not allow it."""
    small = max(args.steps // 4, 1)
    pairs, middle = os.path.join(args.out, "pairs.npy"), out + ".first"
    if os.path.exists(pairs + ".lengths"):
        more = ["--run-lengths", pairs + ".lengths"] + more
    for steps, rate, to in [(max(args.steps - small, 1), args.learning_rate, middle), (small, args.learning_rate / 10, out)]:
        shutil.rmtree(to, ignore_errors=True)
        command = [args.dyne, "partition", args.model, "--ai-mode", "structure-native", "--convert-mode", "train", "--limbs-file", args.limbs_file, "--devices", args.devices]
        command += ["--data", pairs, "--metric-threshold", "none", "--seed", str(args.seed), "--max-steps", str(steps), "--learning-rate", repr(rate), "-o", to] + more
        if resume:
            command += ["--resume", resume]
        if args.max_cpu_hours:
            left = args.max_cpu_hours * 3600 - clock.spent()
            if left <= 0:
                if resume != middle:
                    return False
                shutil.rmtree(out, ignore_errors=True)
                os.replace(middle, out)
                return True
            # (its limit is over all trainings of this model)
            done = json.load(open(os.path.join(resume, "training.json"), encoding="utf-8"))["cpu_seconds"] if resume else 0.0
            command += ["--max-cpu-hours", repr((float(done) + left) / 3600)]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        while True:
            try:
                text = process.communicate(timeout=10)[0]
                break
            except subprocess.TimeoutExpired:
                clock.write(process.pid)
        clock.write()
        if process.returncode:
            raise SystemExit(f"dyne partition ended with {process.returncode}")
        resume = to
    shutil.rmtree(middle)
    print(text, end="", file=sys.stderr)
    return True


def imitate(args, body, teacher, inputs, more):
    """The rounds. Returns `(directory of the best model or None, what its roll alone gave)`."""
    os.makedirs(args.out, exist_ok=True)
    at = lambda name: os.path.join(args.out, name)
    clock = Clock(at("spent.json"))
    limit = args.max_cpu_hours * 3600 if args.max_cpu_hours else float("inf")
    best = (None, None)
    for number in range(args.max_rounds + 1):
        rolls, last, out = at(f"rolls-{number:04}"), at(f"model-{number - 1:04}"), at(f"model-{number:04}")
        new = not os.path.exists(rolls + ".json")
        if new:
            before = clock.spent()
            if number:
                student = Served(args.dyne, last)
                try:
                    # (past the limit, the last model is still tested)
                    got, said = next_rolls(body, teacher, student, args.rolls if before < limit else 1, args.seed, number)
                finally:
                    student.close()
            else:
                got, said = first_rolls(body, teacher, inputs, args.first_rolls, args.noise, args.seed)
            np.save(rolls + ".npy", np.concatenate(got))
            replace(rolls + ".json", json.dumps(said, indent=1) + "\n")
            clock.write()
            line = f"round {number}: {'converted, alone' if number else 'the original'}: score {said[0]['score']:g}, completed {said[0]['completed']}; {sum(x['uses'] for x in said)} states in {len(said)} rolls"
            line += f"; processor time {(clock.spent() - before) / 3600:.4f} h for the rolls, {clock.spent() / 3600:.4f} h in all"
            with open(at("log.txt"), "a", encoding="utf-8") as f:
                f.write(line + "\n")
            print(line, flush=True)
        with open(rolls + ".json", encoding="utf-8") as f:
            said = json.load(f)
        if number == 0 and not said[0]["completed"]:
            raise SystemExit(f"the original itself does not go to the end: {said[0]}")
        if number and (best[0] is None or said[0]["completed"] or said[0]["score"] > best[1]["score"]):
            if best[0]:
                shutil.rmtree(best[0], ignore_errors=True)
            best = (last, said[0])
        if number and said[0]["completed"] or number == args.max_rounds:
            break
        if not os.path.exists(at(f"rolls-{number + 1:04}.json")) and not os.path.exists(os.path.join(out, "plan.json")):
            late = any(o in more for o in ("--late-steps", "--lost-shares"))
            (in_order if late else write_pairs)([at(f"rolls-{k:04}.npy") for k in range(number + 1)], at("pairs.npy"))
            if not train(args, clock, more, out, last if number else None):
                break
        if number and last != best[0]:
            shutil.rmtree(last, ignore_errors=True)
    clock.write()
    return best


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the original controller, ONNX")
    ap.add_argument("--limbs-file", required=True)
    ap.add_argument("--devices", required=True)
    ap.add_argument("--body", required=True, help="module:name")
    ap.add_argument("--body-arg", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rolls", type=int, default=4, help="per round, the test included")
    ap.add_argument("--first-rolls", type=int, default=4)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=2000, help="of training, per round")
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--max-rounds", type=int, default=1000)
    ap.add_argument("--max-cpu-hours", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dyne", help="the dyne binary (default: as the package `dyne` finds it)")
    args = ap.parse_args(argv[:cut])
    if min(args.rolls, args.first_rolls, args.steps, args.max_rounds) < 1:
        ap.error("--rolls, --first-rolls, --steps and --max-rounds are at least 1")
    if args.dyne is None:
        import dyne

        args.dyne = dyne.binary()
    module, name = args.body.split(":")
    sys.path.insert(0, os.getcwd())
    body = getattr(importlib.import_module(module), name)(*args.body_arg)
    teacher, inputs = original(args.model)
    where, said = imitate(args, body, teacher, inputs, argv[cut + 1:])
    print(json.dumps({"model": where, "alone": said}))
    return 0 if said and said["completed"] else 1


if __name__ == "__main__":
    sys.exit(main())
