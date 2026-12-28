"""Dyne's splitting from Python: a thin wrapper over the `dyne` command (issue #561).

Every function here starts the `dyne` binary (crates/dyne-split, `cargo build --release -p dyne-split --bin dyne`)
and returns what it wrote. Nothing is decided in Python: the split, the analysis and the assignment are the Rust
code's, so the command line, a Rust caller and this package give the same bytes for the same input.

    import dyne
    out = dyne.partition("heat.toml", "device.yaml", "out")   # or devices=4 for four identical devices
    plan = out.plan                                             # plan.json, parsed
    print(dyne.run("out", verify_single=True))
    dyne.verify("out")

A failure of the command is a `DyneError` with the command's `code` (for example "E_NO_DEVICE_MAP"), `message`
and `details`.

The binary is the one named by the environment variable DYNE_BIN, else `target/release/dyne` (or
`target/debug/dyne`) of the repository this file is in, else `dyne` on the PATH.

Only the standard library is used. Written by an AI assistant (Claude Code), 2026-12-27.
"""

import json
import os
import shutil
import subprocess

__all__ = ["DyneError", "Partitioned", "binary", "analyze", "partition", "resource", "run", "verify", "onnx_coverage"]


class DyneError(Exception):
    """A failure of the `dyne` command: its structured error."""

    def __init__(self, code, message, details=None):
        super().__init__("%s: %s" % (code, message))
        self.code = code
        self.message = message
        self.details = details if details is not None else {}


class Partitioned:
    """The output directory of `dyne.partition`."""

    def __init__(self, directory, text):
        self.directory = os.fspath(directory)
        #: what the command printed
        self.text = text

    def path(self, name):
        return os.path.join(self.directory, name)

    @property
    def plan_json(self):
        """The bytes of plan.json."""
        with open(self.path("plan.json"), "rb") as f:
            return f.read()

    @property
    def plan(self):
        """plan.json, parsed."""
        return json.loads(self.plan_json.decode("utf-8"))

    @property
    def resource_yaml(self):
        """The text of resource.yaml."""
        with open(self.path("resource.yaml"), "r", encoding="utf-8", newline="") as f:
            return f.read()


def binary():
    """The path of the `dyne` binary (see the module's description). Raises DyneError if there is none."""
    named = os.environ.get("DYNE_BIN")
    if named:
        return named
    exe = "dyne.exe" if os.name == "nt" else "dyne"
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for build in ("release", "debug"):
        candidate = os.path.join(root, "target", build, exe)
        if os.path.isfile(candidate):
            return candidate
    found = shutil.which("dyne")
    if found:
        return found
    raise DyneError("E_BAD_INPUT", "the dyne binary was not found: build it (cargo build --release -p dyne-split --bin dyne) or set DYNE_BIN")


def _call(*args):
    """Runs `dyne` with the arguments and returns its standard output; a failure becomes a DyneError."""
    done = subprocess.run([binary()] + [os.fspath(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = done.stdout.decode("utf-8").replace("\r\n", "\n")
    if done.returncode == 0:
        return out
    err = done.stderr.decode("utf-8", "replace").strip()
    try:
        last = json.loads(err.splitlines()[-1])
        raise DyneError(last["code"], last["message"], last.get("details"))
    except (ValueError, KeyError, IndexError, TypeError):
        raise DyneError("E_BAD_INPUT", "dyne ended with status %d: %s" % (done.returncode, err)) from None


def analyze(input, output):
    """`dyne analyze <input> -o <output>`: writes the input's coupling graph. Returns what the command printed."""
    return _call("analyze", input, "-o", output)


def partition(input, devices, output, mode=None, ai_mode=None, task=None, train_guarantee=None, input_shape=None,
              allow_unverified=False, allow_suspended=False, settings=None, grain=None, recurrent=False):
    """`dyne partition <input> --devices <devices> -o <output>`: `devices` is the path of a device.yaml, or a whole
    number for that many identical devices on one wired network. `None` is passed on as "no device map", which the
    command refuses with E_NO_DEVICE_MAP. `settings` is a dict of the command's `--set KEY=VALUE` settings (for
    example `{"parts": "auto", "balance_tolerance": "0.2"}`), `input_shape` a sequence of whole numbers; the other
    arguments are the command's options of the same name. Returns the output directory as a `Partitioned`."""
    args = ["partition", input, "-o", output]
    if devices is not None:
        args += ["--devices", str(devices) if isinstance(devices, int) else devices]
    if mode is not None:
        args += ["--mode", mode]
    if ai_mode is not None:
        args += ["--ai-mode", ai_mode]
    if task is not None:
        args += ["--task", task]
    if train_guarantee is not None:
        args += ["--train-guarantee", train_guarantee]
    if input_shape is not None:
        args += ["--input-shape", ",".join(str(d) for d in input_shape)]
    if grain is not None:
        args += ["--grain", grain]
    if recurrent:
        args += ["--recurrent"]
    if allow_unverified:
        args += ["--allow-unverified"]
    if allow_suspended:
        args += ["--allow-suspended"]
    for key, value in (settings or {}).items():
        args += ["--set", "{}={}".format(key, value)]
    return Partitioned(output, _call(*args))


def train(model, devices, output, steps=None, rate=None, batch=None, optimizer=None, train_guarantee=None,
          input_seed=None, target_seed=None, verify_single=False, settings=None, inputs=None, input_ranges=None):
    """`dyne train <model.dynm> --devices <devices> -o <output>`: splits the network for training and runs
    training steps on the split (the mean of the squared errors on one batch drawn from the two seeds). Returns the
    output directory as a `Partitioned`; its `training.json` holds the losses and the hash of the parameters. With
    `verify_single`, a run that does not keep its guarantee, or is not finite, is a DyneError. For an ONNX model,
    `inputs` is a folder with the batch's `input_<i>.pb`; without it `input_ranges`, a dict `{name: (lo, hi)}`, gives
    the ranges its whole-number inputs are drawn from (0 without a range)."""
    args = ["train", model, "-o", output]
    if devices is not None:
        args += ["--devices", str(devices) if isinstance(devices, int) else devices]
    for name, value in (("--steps", steps), ("--rate", rate), ("--batch", batch), ("--optimizer", optimizer),
                        ("--train-guarantee", train_guarantee), ("--input-seed", input_seed), ("--target-seed", target_seed)):
        if value is not None:
            args += [name, str(value)]
    args += _batch(inputs, input_ranges)
    if verify_single:
        args += ["--verify-single"]
    for key, value in (settings or {}).items():
        args += ["--set", "{}={}".format(key, value)]
    return Partitioned(output, _call(*args))


def _batch(inputs, input_ranges):
    args = [] if inputs is None else ["--inputs", inputs]
    for name, (lo, hi) in (input_ranges or {}).items():
        args += ["--input-range", "{}:{}:{}".format(name, lo, hi)]
    return args


def resource(device_yaml, output):
    """`dyne resource <device.yaml> -o <output>`: writes the canonical resource.yaml and returns its text."""
    _call("resource", device_yaml, "-o", output)
    with open(output, "r", encoding="utf-8", newline="") as f:
        return f.read()


def run(directory, steps=None, verify_single=False, input_seed=None, stats=None, inputs=None, input_ranges=None):
    """`dyne run <directory>`: runs the plan of an output directory. Returns what the command printed; with
    `verify_single`, a run that does not equal one device is a DyneError. `stats` is the path of a JSON file the
    command writes: the final value of every unit and what every interface exchanged. `inputs` and `input_ranges`
    are for an ONNX model, as in `train`."""
    args = ["run", directory]
    if steps is not None:
        args += ["--steps", str(steps)]
    if verify_single:
        args += ["--verify-single"]
    if input_seed is not None:
        args += ["--input-seed", str(input_seed)]
    args += _batch(inputs, input_ranges)
    if stats is not None:
        args += ["--stats", stats]
    return _call(*args)


def verify(directory):
    """`dyne verify <directory>`: checks the plan against its graph and files. Returns what the command printed."""
    return _call("verify", directory)


def onnx_coverage(model):
    """`dyne onnx-coverage <model.onnx>`: the operators the model uses as a list of
    `(operator, count, supported)`: whether a split runs the operator's inference."""
    return [(op, count, supported) for op, count, supported, _ in onnx_coverage_by_task(model)]


def onnx_coverage_by_task(model):
    """`dyne onnx-coverage <model.onnx>` with both tasks: a list of `(operator, count, inference, training)`:
    whether a split runs the operator's inference, and whether it also runs its training."""
    rows = []
    for line in _call("onnx-coverage", model).splitlines():
        if "\t" in line:  # the last lines are the shares of supported kinds
            op, count, state, _, training = line.split("\t")[:5]  # a sixth column says how it is carried out
            rows.append((op, int(count), state == "supported", training == "training:yes"))
    return rows
