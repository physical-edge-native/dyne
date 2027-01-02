"""Dyne's splitting from Python: a thin wrapper over the `dyne` command (issue #561).

Every function here starts the `dyne` binary (crates/dyne-split, `cargo build --release -p dyne-split --bin dyne`)
and returns what it wrote. Nothing is decided in Python: the split, the analysis and the assignment are the Rust
code's, so the command line, a Rust caller and this package give the same bytes for the same input.

    import dyne
    out = dyne.partition("heat.toml", "device.yaml", "out")   # or devices=4 for four identical devices
    plan = out.plan                                             # plan.json, parsed
    print(dyne.run("out", verify_single=True))
    dyne.verify("out")

    # an ONNX model: a training step on given inputs; a message-passing model divided with its weights unchanged
    dyne.train("model.onnx", 4, "trained", inputs="batch", verify_single=True)
    dyne.partition("mesh.onnx", 4, "converted", ai_mode="structure-native", convert_mode="inherit", representatives=12)

Options have the command's names with `_` for `-` (`dyne --help`); `--global` is `global_model`. What the command
refuses, such as an option the input does not use, is refused here in the same words.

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

__all__ = ["DyneError", "Partitioned", "binary", "analyze", "partition", "train", "resource", "run", "verify", "replay", "replace", "onnx_coverage",
           "onnx_coverage_by_task", "CONVERSION"]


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


def _call(*args, results=(0,)):
    """Runs `dyne` with the arguments and returns its standard output; a failure becomes a DyneError. An exit status
    in `results` other than 0 is a result when the command printed no error."""
    done = subprocess.run([binary()] + [os.fspath(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = done.stdout.decode("utf-8").replace("\r\n", "\n")
    if done.returncode == 0 or (done.returncode in results and out and not done.stderr.strip()):
        return out
    err = done.stderr.decode("utf-8", "replace").strip()
    try:
        last = json.loads(err.splitlines()[-1])
        raise DyneError(last["code"], last["message"], last.get("details"))
    except (ValueError, KeyError, IndexError, TypeError):
        raise DyneError("E_BAD_INPUT", "dyne ended with status %d: %s" % (done.returncode, err)) from None


def analyze(input, output, grain=None, input_shape=None):
    """`dyne analyze <input> -o <output>`: writes the input's coupling graph. Returns what the command printed.
    `grain` and `input_shape` are for an ONNX model, as in `partition`."""
    return _call("analyze", input, "-o", output, *_options([("grain", grain)] + _shapes(input_shape)))


def _shapes(input_shape):
    if isinstance(input_shape, dict):
        shapes = ["{}={}".format(name, ",".join(str(d) for d in dims)) for name, dims in input_shape.items()]
    else:
        shapes = [] if input_shape is None else [",".join(str(d) for d in input_shape)]
    return [("input_shape", shape) for shape in shapes]


def partition(input, devices, output, mode=None, ai_mode=None, task=None, train_guarantee=None, input_shape=None,
              allow_unverified=False, allow_suspended=False, settings=None, grain=None, recurrent=False,
              fallback=None, batch=None, optimizer=None, actor=None, tolerance=None, recovery=None,
              checkpoint_interval=None, replicas=None, global_replica=False, fallback_plans=None,
              allow_no_fallback=False, recompute=None, parameters=None, **conversion):
    """`dyne partition <input> --devices <devices> -o <output>`: `devices` is the path of a device.yaml, or a whole
    number for that many identical devices on one wired network. `None` is passed on as "no device map", which the
    command refuses with E_NO_DEVICE_MAP. Returns the output directory as a `Partitioned`.

    - `settings`: a dict of the command's `--set KEY=VALUE` settings, for example
      `{"parts": "auto", "balance_tolerance": "0.2"}`; `tolerance` is short for the setting of that name (mode
      realtime: the relative L2 difference from one device that still counts as inside).
    - `input_shape`: a sequence of whole numbers for the model's first input, or a dict `{name: sequence}`.
    - `fallback`: "auto" or "forbid", whether another runtime may run operators Dyne does not have.
    - `recovery`, `checkpoint_interval`, `replicas`, `global_replica`, `allow_no_fallback`: the split also prepares
      for the loss of every device. `global_replica=True` keeps a copy of the global component on a second device.
    - `fallback_plans`: "always" or "never", whether plans for the loss of every device are made without those
      settings (default: up to 100 devices).
    - `parameters`: with `task="train"`, the path of a file with the names of the stored tensors that are trained (the
      scripts of `dyne_export` write one, `parameters.txt`); without it all are.
    - `conversion`: with `ai_mode="structure-native"`, the options of the conversion (`CONVERSION`), for example
      `convert_mode="inherit"`, `places_file="places.txt"`, `representatives=16`; `uneven_places=True` is a flag.
    - the other arguments are the command's options of the same name."""
    args = ["partition", input, "-o", output]
    if devices is not None:
        args += ["--devices", str(devices) if isinstance(devices, int) else devices]
    args += _options([("mode", mode), ("ai_mode", ai_mode), ("task", task), ("train_guarantee", train_guarantee)])
    args += _options(_shapes(input_shape))
    args += _options([("grain", grain), ("recurrent", recurrent), ("allow_unverified", allow_unverified),
                      ("allow_suspended", allow_suspended), ("fallback", fallback), ("batch", batch),
                      ("optimizer", optimizer), ("recompute", recompute), ("parameters", parameters),
                      ("actor", actor), ("recovery", recovery),
                      ("checkpoint_interval", checkpoint_interval), ("replicas", replicas),
                      ("global_replica", global_replica), ("fallback_plans", fallback_plans), ("allow_no_fallback", allow_no_fallback)])
    for name in conversion:
        if name not in CONVERSION:
            raise TypeError("partition() got an unexpected keyword argument {!r}".format(name))
    # these two take the words true and false; the others that are true or false are flags
    words = {"share_weights"}
    args += _options([(n, str(v).lower() if n in words and isinstance(v, bool) else v) for n, v in conversion.items()])
    settings = dict(settings or {})
    if tolerance is not None:
        if "tolerance" in settings:
            raise TypeError("the tolerance is given twice, as an argument and in settings")
        settings["tolerance"] = tolerance
    for key, value in settings.items():
        args += ["--set", "{}={}".format(key, value)]
    return Partitioned(output, _call(*args))


#: The options of the conversion (`ai_mode="structure-native"`) that `partition` takes by keyword.
CONVERSION = ("convert_mode", "representatives", "representative_limit", "rate_hz", "places_file", "elements_file",
              "places", "neighbors", "halo", "rounds", "data", "data_gen", "metric_threshold", "max_steps", "summary_dim",
              "seed", "global_model", "direct_conversion", "share_weights", "target", "uneven_places")


def _options(pairs):
    """The command line of options by their Python names: `None` and `False` are left out, `True` is a flag."""
    args = []
    for name, value in pairs:
        # `global` is a word of the language
        option = "--global" if name == "global_model" else "--" + name.replace("_", "-")
        if value is True:
            args += [option]
        elif value is not None and value is not False:
            args += [option, str(value)]
    return args


def train(model, devices, output, steps=None, rate=None, batch=None, optimizer=None, train_guarantee=None,
          input_seed=None, target_seed=None, verify_single=False, settings=None, inputs=None, input_ranges=None, grain=None,
          recompute=None, parameters=None, weights_on_disk=False):
    """`dyne train <model.dynm> --devices <devices> -o <output>`: splits the network for training and runs
    training steps on the split (the mean of the squared errors on one batch drawn from the two seeds). Returns the
    output directory as a `Partitioned`; its `training.json` holds the losses and the hash of the parameters. With
    `verify_single`, a run that does not keep its guarantee, or is not finite, is a DyneError. For an ONNX model,
    `inputs` is a folder with the batch's `input_<i>.pb`; without it `input_ranges`, a dict `{name: (lo, hi)}`, gives
    the ranges its whole-number inputs are drawn from (0 without a range), and `recompute`, 2 or more, makes a step
    compute values again in that many segments instead of keeping them. `weights_on_disk=True` keeps the parameters of an
    ONNX model in a file beside the output directory while the steps run, for a model that does not fit into memory;
    a run that is interrupted leaves that file (`.<output>.weights-*.tmp`), and it can be deleted."""
    args = ["train", model, "-o", output]
    if devices is not None:
        args += ["--devices", str(devices) if isinstance(devices, int) else devices]
    for name, value in (("--steps", steps), ("--rate", rate), ("--batch", batch), ("--optimizer", optimizer),
                        ("--train-guarantee", train_guarantee), ("--input-seed", input_seed), ("--target-seed", target_seed)):
        if value is not None:
            args += [name, str(value)]
    args += _batch(inputs, input_ranges) + _options([("grain", grain), ("recompute", recompute), ("parameters", parameters),
                                                     ("weights_on_disk", weights_on_disk)])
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


def run(directory, steps=None, verify_single=False, input_seed=None, stats=None, inputs=None, input_ranges=None,
        outputs=None, target_seed=None, rate=None, runtime=None, record=None):
    """`dyne run <directory>`: runs the plan of an output directory. Returns what the command printed; with
    `verify_single`, a run that does not equal one device is a DyneError. `stats` is the path of a JSON file the
    command writes: the final value of every unit and what every interface exchanged. `inputs` and `input_ranges`
    are for an ONNX model, as in `train`; `outputs` is a folder for the outputs of an ONNX model's inference. `rate` and
    `target_seed` are for a plan of the task train, `runtime` (a runtime.yaml) and `record` (a folder) for a run
    under self-healing."""
    args = ["run", directory]
    if steps is not None:
        args += ["--steps", str(steps)]
    if verify_single:
        args += ["--verify-single"]
    if input_seed is not None:
        args += ["--input-seed", str(input_seed)]
    args += _batch(inputs, input_ranges)
    args += _options([("outputs", outputs), ("target_seed", target_seed), ("rate", rate), ("runtime", runtime), ("record", record)])
    if stats is not None:
        args += ["--stats", stats]
    return _call(*args)


def verify(directory, plan=None):
    """`dyne verify <directory>`: checks the plan against its graph and files. Returns what the command printed.
    `plan` is the path, inside the directory, of one of its fallback plans to check instead."""
    return _call("verify", directory, *_options([("plan", plan)]))


def replay(record, compare=None, stats=None, old_record=False):
    """`dyne replay <record>`: computes a recorded run again on this computer and compares its states with the
    record's own, or with those of the record `compare`. Returns the result as a dict: `steps`, and
    `first_difference`, `None` or a dict with the `step`, the `part` and both hashes. A difference is a result, not
    a DyneError. A record of version 1 does not hold all that the parts received and is a DyneError; with
    `old_record` it is replayed, and `first_difference` is `"not_known"` where no difference shows."""
    args = ["replay", record] + _options([("compare", compare), ("stats", stats), ("old_record", old_record)])
    return json.loads(_call(*args, results=(0, 1, 3)).splitlines()[-1])


def replace(directory, part, artifact=None, solver=None, allow_unverified=False):
    """`dyne replace <directory> --part <part>`: puts another description (`artifact`) or another solver (`solver`)
    in a part's place; give one of the two. Returns what the command printed."""
    return _call("replace", directory, *_options([("part", part), ("artifact", artifact), ("solver", solver),
                                                  ("allow_unverified", allow_unverified)]))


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
