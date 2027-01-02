"""The Python package against the `dyne` command (issue #561): the same bytes, and errors as DyneError.

    python3 -m unittest python/tests/test_dyne.py        (after: cargo build --release -p dyne-split --bin dyne)

Written by an AI assistant (Claude Code), 2026-12-27.
"""

import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import dyne  # noqa: E402

HEAT = """[problem]
kind = "heat"
grid = [16, 10]
spacing = 0.05
dt = 0.001
steps = 30

[coefficients]
alpha = 0.5
"""

MAP = """networks:
  - {id: cable, kind: wired, devices: [big, small]}
devices:
  - {id: big, class: cpu}
  - {id: small, class: cpu, flops: 2500000000}
"""


def read(path):
    with open(path, "rb") as f:
        return f.read()


def onnx_model(ops, width):
    """A chain of operators with one input of `width` 32-bit numbers, in ONNX's file format."""
    def number(field, value):
        return bytes([field << 3, value])

    def block(field, content):
        assert len(content) < 128
        return bytes([field << 3 | 2, len(content)]) + content

    def value(name):
        shape = block(1, number(1, 1)) + block(1, number(1, width))
        return block(1, name) + block(2, block(1, number(1, 1) + block(2, shape)))

    names = [b"v%d" % i for i in range(len(ops) + 1)]
    nodes = b"".join(block(1, block(1, a) + block(2, b) + block(4, op.encode())) for a, b, op in zip(names, names[1:], ops))
    graph = nodes + block(2, b"g") + block(11, value(names[0])) + block(12, value(names[-1]))
    return number(1, 8) + block(7, graph) + block(8, number(2, 17))


class DyneFromPython(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.heat = os.path.join(self.dir, "heat.toml")
        self.map = os.path.join(self.dir, "device.yaml")
        with open(self.heat, "w", newline="") as f:
            f.write(HEAT)
        with open(self.map, "w", newline="") as f:
            f.write(MAP)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_same_bytes_as_the_command(self):
        by_python = dyne.partition(self.heat, self.map, os.path.join(self.dir, "py"))
        by_command = os.path.join(self.dir, "cli")
        subprocess.run([dyne.binary(), "partition", self.heat, "--devices", self.map, "-o", by_command], check=True, stdout=subprocess.DEVNULL)
        for name in ("plan.json", "resource.yaml", "graph.dcg", "device.yaml"):
            self.assertEqual(read(by_python.path(name)), read(os.path.join(by_command, name)), name)
        self.assertEqual(by_python.plan_json, read(os.path.join(by_command, "plan.json")))
        plan = by_python.plan
        self.assertEqual(plan["mode"], "exact")
        self.assertEqual(sorted(p["device"] for p in plan["parts"]), ["big", "small"])
        # resource.yaml alone is the same text
        self.assertEqual(dyne.resource(self.map, os.path.join(self.dir, "resource.yaml")), by_python.resource_yaml)
        # analyze writes the graph the plan was made from
        dyne.analyze(self.heat, os.path.join(self.dir, "graph.dcg"))
        self.assertEqual(read(os.path.join(self.dir, "graph.dcg")), read(by_python.path("graph.dcg")))

    def test_run_and_verify(self):
        out = dyne.partition(self.heat, 3, os.path.join(self.dir, "out"))
        self.assertEqual(len(out.plan["parts"]), 3)
        self.assertIn("3 parts", dyne.verify(out.directory))
        text = dyne.run(out.directory, verify_single=True)
        self.assertIn("ran 30 steps", text)
        self.assertTrue(text.rstrip().endswith("equal to one device bit for bit: yes"), text)
        self.assertIn("ran 5 steps", dyne.run(out.directory, steps=5))
        stats_path = os.path.join(self.dir, "stats.json")
        dyne.run(out.directory, steps=5, stats=stats_path)
        import json
        import struct
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        self.assertEqual((stats["steps"], stats["equal_to_single"], len(stats["values"])), (5, None, 16 * 10))
        # the decimal numbers read back to the bits the file states
        self.assertEqual([struct.pack(">d", v).hex() for v in stats["values"]], stats["values_bits"])
        self.assertEqual(sum(i["exchanges"] for i in stats["interfaces"]) % 5, 0)

    def test_errors_carry_the_code(self):
        missing = os.path.join(self.dir, "nothing")
        with self.assertRaises(dyne.DyneError) as e:
            dyne.partition(self.heat, None, missing)
        self.assertEqual((e.exception.code, e.exception.details), ("E_NO_DEVICE_MAP", {}))
        # late values in a model that reads its own output: for a wave nothing shows that this is stable
        wave = os.path.join(self.dir, "wave.toml")
        with open(wave, "w", encoding="utf-8") as f:
            f.write(HEAT.replace('"heat"', '"wave"').replace("alpha = 0.5", "c = 10"))
        with self.assertRaises(dyne.DyneError) as e:
            dyne.partition(wave, self.map, missing, mode="realtime", ai_mode="structure-native")
        self.assertEqual(e.exception.code, "E_STABILITY_UNVERIFIED")
        self.assertIn("--allow-unverified", e.exception.details["reason"])
        with self.assertRaises(dyne.DyneError) as e:
            dyne.partition(os.path.join(self.dir, "no-such.toml"), 2, missing)
        self.assertEqual(e.exception.code, "E_BAD_INPUT")
        self.assertFalse(os.path.exists(missing))

    def test_the_list_of_operators(self):
        model = os.path.join(self.dir, "chain.onnx")
        with open(model, "wb") as f:
            f.write(onnx_model(["Relu", "Frobnicate", "Relu"], 4))
        self.assertEqual(dyne.onnx_coverage(model), [("Frobnicate", 1, False), ("Relu", 2, True)])
        self.assertEqual(dyne.onnx_coverage_by_task(model), [("Frobnicate", 1, False, False), ("Relu", 2, True, True)])
        printed = subprocess.run([dyne.binary(), "onnx-coverage", model], check=True, stdout=subprocess.PIPE).stdout.decode()
        self.assertEqual([len(line.split("\t")) for line in printed.splitlines() if "\t" in line], [6, 6])

    def test_settings_are_the_commands(self):
        by_python = dyne.partition(self.heat, self.map, os.path.join(self.dir, "py"), task="infer", allow_unverified=True,
                                   allow_suspended=True, settings={"parts": "auto", "balance_tolerance": "0.25"})
        by_command = os.path.join(self.dir, "cli")
        subprocess.run([dyne.binary(), "partition", self.heat, "--devices", self.map, "-o", by_command, "--set", "parts=auto",
                        "--set", "balance_tolerance=0.25"], check=True, stdout=subprocess.DEVNULL)
        self.assertEqual(by_python.plan_json, read(os.path.join(by_command, "plan.json")))
        plain = dyne.partition(self.heat, self.map, os.path.join(self.dir, "plain"))
        self.assertNotEqual(by_python.plan["input"]["config_sha256"], plain.plan["input"]["config_sha256"])
        with self.assertRaises(dyne.DyneError) as e:
            dyne.partition(self.heat, self.map, os.path.join(self.dir, "no"), settings={"colour": "red"})
        self.assertEqual(e.exception.code, "E_BAD_INPUT")
        with self.assertRaises(dyne.DyneError) as e:
            dyne.partition(self.heat, self.map, os.path.join(self.dir, "no"), task="train", train_guarantee="deterministic")
        self.assertEqual(e.exception.code, "E_MODE_UNSUPPORTED")
        # what the input does not use is refused: a problem states its shape and its initial values
        with self.assertRaises(dyne.DyneError) as e:
            dyne.partition(self.heat, self.map, os.path.join(self.dir, "no"), input_shape=[1, 8])
        self.assertEqual(e.exception.code, "E_BAD_INPUT")
        with self.assertRaises(dyne.DyneError) as e:
            dyne.run(plain.directory, input_ranges={"ids": (0, 9)})
        self.assertIn("--input-range", str(e.exception))
        with self.assertRaises(dyne.DyneError) as e:
            dyne.run(plain.directory, inputs=self.dir)
        self.assertEqual(e.exception.code, "E_MODE_UNSUPPORTED")

    def test_every_option_reaches_the_command(self):
        # an option the command does not know is "unknown option"; anything else is said about the missing input
        missing = os.path.join(self.dir, "no-such.toml")
        known = dict({name: "1" for name in dyne.CONVERSION}, uneven_places=True, share_weights=True)
        plain = {"fallback": "auto", "recovery": "rollback", "checkpoint_interval": 5, "replicas": 1, "global_replica": True, "fallback_plans": "never", "allow_no_fallback": True, "recompute": 2,
                 "parameters": "names.txt",
                 "grain": "auto", "recurrent": True, "tolerance": 0.5, "input_shape": {"x": [1, 8]}}
        for name, value in list(known.items()) + list(plain.items()):
            with self.assertRaises(dyne.DyneError) as e:
                dyne.partition(missing, 2, os.path.join(self.dir, "no"), **{name: value})
            self.assertNotIn("unknown option", e.exception.message, name)
            self.assertNotIn("is not an option of", e.exception.message, name)
            self.assertNotIn("needs a value", e.exception.message, name)
        with self.assertRaises(TypeError):
            dyne.partition(self.heat, 2, os.path.join(self.dir, "no"), colour="red")
        with self.assertRaises(TypeError):
            dyne.partition(self.heat, 2, os.path.join(self.dir, "no"), tolerance=0.5, settings={"tolerance": "0.1"})

    def test_options_give_the_bytes_of_the_command(self):
        cases = [
            (dict(mode="realtime", tolerance="1/2", settings={"latency_factor": 1}),
             ["--mode", "realtime", "--set", "latency_factor=1", "--set", "tolerance=1/2"]),
            (dict(recovery="rollback", checkpoint_interval=5), ["--recovery", "rollback", "--checkpoint-interval", "5"]),
            (dict(ai_mode="structure-native", global_model="require", seed=3, share_weights=True, metric_threshold="none"),
             ["--ai-mode", "structure-native", "--global", "require", "--seed", "3", "--share-weights", "true",
              "--metric-threshold", "none"]),
        ]
        for k, (named, words) in enumerate(cases):
            by_command = os.path.join(self.dir, "cli%d" % k)
            done = subprocess.run([dyne.binary(), "partition", self.heat, "--devices", self.map, "-o", by_command] + words,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            by_python = os.path.join(self.dir, "py%d" % k)
            self.assertEqual(done.returncode, 0, done.stderr.decode())
            made = dyne.partition(self.heat, self.map, by_python, **named)
            self.assertEqual(made.plan_json, read(os.path.join(by_command, "plan.json")), words)
        self.assertEqual(sorted(os.listdir(by_python)), sorted(os.listdir(by_command)))

    def test_replay_replace_and_a_fallback_plan(self):
        out, record = os.path.join(self.dir, "healing"), os.path.join(self.dir, "record")
        made = dyne.partition(self.heat, self.map, out, recovery="rollback", checkpoint_interval=2)
        fallback = made.plan["fallbacks"][0]
        self.assertIn("is valid", dyne.verify(out, plan=fallback["plan"]))
        with self.assertRaises(dyne.DyneError) as e:
            dyne.verify(out, plan="fallback/none.json")
        self.assertEqual(e.exception.code, "E_PLAN_INVALID")
        dyne.run(out, steps=4, record=record)
        again = dyne.replay(record)
        self.assertEqual((again["first_difference"], again["steps"]), (None, 4))
        # a record of version 1 is refused; asked for, its replay does not say that it is equal
        file = os.path.join(record, "record.txt")
        with open(file, encoding="utf-8", newline="") as f:
            whole = f.read()
        with open(file, "w", encoding="utf-8", newline="") as f:
            f.write(whole.replace("dyne-record 2", "dyne-record 1", 1))
        with self.assertRaises(dyne.DyneError) as e:
            dyne.replay(record)
        self.assertEqual(e.exception.code, "E_MODE_UNSUPPORTED")
        self.assertEqual(dyne.replay(record, old_record=True), {"first_difference": "not_known", "steps": 4})
        with open(file, "w", encoding="utf-8", newline="") as f:
            f.write(whole)
        # another problem's record: the difference is the result, not an error
        other, other_record = os.path.join(self.dir, "other.toml"), os.path.join(self.dir, "other-record")
        with open(self.heat, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("alpha = 0.5", text)
        with open(other, "w", encoding="utf-8", newline="\n") as f:
            f.write(text.replace("alpha = 0.5", "alpha = 0.25"))
        dyne.partition(other, self.map, os.path.join(self.dir, "other"), recovery="rollback")
        dyne.run(os.path.join(self.dir, "other"), steps=4, record=other_record)
        found = dyne.replay(record, compare=other_record)["first_difference"]
        self.assertEqual(found["step"], 0)
        self.assertNotEqual(found["recorded_sha256"], found["replayed_sha256"])
        with self.assertRaises(dyne.DyneError):
            dyne.replay(os.path.join(self.dir, "no-record"))
        with self.assertRaises(dyne.DyneError) as e:
            dyne.replace(out, 0)
        self.assertEqual(e.exception.code, "E_BAD_INPUT")

    def test_analyze_at_a_grain(self):
        model = os.path.join(self.dir, "chain.onnx")
        with open(model, "wb") as f:
            f.write(onnx_model(["Relu", "Neg"], 4))
        graph = os.path.join(self.dir, "chain.dcg")
        fine = dyne.analyze(model, graph, grain="element", input_shape={"v0": [1, 4]})
        self.assertNotEqual(fine, dyne.analyze(model, graph, grain="axis:0", input_shape={"v0": [1, 4]}))

    def test_outputs_and_inputs_of_a_model(self):
        model, out = os.path.join(self.dir, "chain.onnx"), os.path.join(self.dir, "out")
        with open(model, "wb") as f:
            f.write(onnx_model(["Relu", "Neg"], 4))
        dyne.partition(model, 2, out, grain="element", input_shape={"v0": [1, 4]})
        first, second = os.path.join(self.dir, "first"), os.path.join(self.dir, "second")
        text = dyne.run(out, input_seed=4, outputs=first, verify_single=True)
        self.assertTrue(text.rstrip().endswith("yes"), text)
        # the output of the run as the input of the next: every value is 0 or below, so the rectifier gives zeros
        os.rename(os.path.join(first, "output_0.pb"), os.path.join(first, "input_0.pb"))
        self.assertIn("largest absolute value: 0.0", dyne.run(out, inputs=first, outputs=second, verify_single=True))
        self.assertEqual(os.listdir(second), ["output_0.pb"])
        for named in ({"rate": "1/50"}, {"target_seed": 3}):
            with self.assertRaises(dyne.DyneError) as e:
                dyne.run(out, **named)
            self.assertIn("task `train`", e.exception.message)


if __name__ == "__main__":
    unittest.main()
