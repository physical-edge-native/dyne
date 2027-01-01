"""SmolVLA or pi0 on recordings of a real robot, for `dyne sn-diagnose --run-with` (issue #561).

    python -m dyne_export.serve_robot samples --policy smolvla --checkpoint DIR --tokenizer tokenizer.json \\
        --dataset DIR --cameras up,side --out DIR [--samples 8] [--seed 0] [--body 0-1,1-2,2-3,3-4,4-5]
    dyne sn-diagnose DIR/model.safetensors --places-file OUT/places.txt --elements-file OUT/elements.txt --devices 6 \\
        --data OUT/samples --run-with "python -m dyne_export.serve_robot run --policy smolvla --checkpoint DIR --shapes OUT/shapes.json"

`--policy pi0`: the same with a pi0 checkpoint (its weights are mapped from the file, see `dyne_export.pi0`) and
PaliGemma's `tokenizer.model`.

**The model** is one denoising step, as in `dyne_export.smolvla`, with two differences that make it measurable: the words
enter as the numbers of the embedding table (whole numbers cannot be changed a little), without the padding, and the
values that belong to the robot's joints are tensors of their own. What a call has in common with the call before
it (the pictures' tokens, the keys and values of the prefix) is not computed again; the result is the same.

    images   (CAMERAS, 3, H, W)   resized and padded by the policy's own function, in [-1, 1]
    words    (TOKENS, WIDTH)      rows of the embedding table
    state    (JOINTS)             normalised
    x_joints (STEPS, JOINTS), x_rest (STEPS, ACTION - JOINTS)      the noisy actions
    time     (1)
      -> v_joints (STEPS, JOINTS), v_rest (STEPS, ACTION - JOINTS)

**The samples** are frames of a dataset in lerobot's format 3 (one data file, one video per camera), spread evenly over
it: the pictures, the state and the next STEPS actions of the frame, normalised with the dataset's own mean and standard
deviation, and the task's words. The noisy actions are `t * noise + (1 - t) * actions` with noise from the seed and
the times 0.5, 1.0, 0.2, 0.8, 0.4, 0.9, 0.1, 0.7, … **Places**: one per joint, connected as `--body` says; pictures,
words, time and the values that only fill the model's width have none.

**The joints alone**: `run --joints-only K` keeps the filling values (`x_rest`) at those of sample K and gives the velocities
of the joints only. Under `--out`, `joints/` has the samples and the declaration for it; measure at `--sample K`.

Written by an AI assistant (Claude Code), 2026-12-29.
"""

import argparse
import contextlib
import json
import os
import sys

TIMES = (0.5, 1.0, 0.2, 0.8, 0.4, 0.9, 0.1, 0.7, 0.3, 0.6)


class Step:
    """One denoising step of a policy, with what stays the same between two calls kept."""

    def __init__(self, policy, checkpoint):
        import torch

        self.pi0 = policy == "pi0"
        if self.pi0:
            from . import pi0

            module, self.cfg, _, _ = pi0.one_denoising_step(checkpoint)
            self.model = module.m
            self.joint = self.model.paligemma_with_expert
        else:
            from . import smolvla

            loaded, self.cfg, _ = smolvla.load(checkpoint)
            self.model = loaded.model
            self.joint = self.model.vlm_with_expert
        self.torch = torch
        self.embed_image, self.embed_words = self.joint.embed_image, self.joint.embed_language_tokens
        self.pictures, self.prefix = (None, None), (None, None)

    def table(self, tokens):
        """The rows of the embedding table of these words, as the model reads them."""
        with self.torch.no_grad():
            return self.embed_words(self.torch.tensor([tokens]))[0].float().numpy()

    def picture_tokens(self, image):
        key = image.numpy().tobytes()
        if self.pictures[0] != key:
            self.pictures = (key, self.embed_image(image))
        return self.pictures[1]

    def the_prefix(self, images, state, tokens, masks):
        from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d

        torch, m = self.torch, self.model
        pictures = [images[k:k + 1] for k in range(len(images))]
        seen = [torch.ones(1, dtype=torch.bool) for _ in pictures]
        more = {} if self.pi0 else {"state": state}
        embedded, padding, blocks = m.embed_prefix(pictures, seen, tokens, masks, **more)
        attention = make_att_2d_masks(padding, blocks)
        if self.pi0:
            attention = prepare_attention_masks_4d(attention)
            self.joint.paligemma.model.language_model.config._attn_implementation = "eager"
        _, kept = self.joint.forward(attention_mask=attention, position_ids=torch.cumsum(padding, dim=1) - 1, past_key_values=None,
                                     inputs_embeds=[embedded, None], use_cache=True)
        return padding, kept

    def denoise(self, padding, kept, state, x, time):
        more = {"state": state} if self.pi0 else {}
        return self.model.denoise_step(prefix_pad_masks=padding, past_key_values=kept, x_t=x, timestep=time, **more)

    def widened(self, state, joints, rest):
        import numpy as np

        torch = self.torch
        full = np.zeros((1, self.cfg.max_state_dim), np.float32)
        full[0, :len(state)] = state
        return torch.from_numpy(full), torch.from_numpy(np.concatenate([joints, rest], axis=1)[None])

    def __call__(self, images, words, state, joints, rest, time):
        torch, robot = self.torch, len(state)
        full, x = self.widened(state, joints, rest)
        key = (images.tobytes(), words.tobytes(), b"" if self.pi0 else state.tobytes())
        with torch.no_grad():
            if self.prefix[0] != key:
                self.joint.embed_language_tokens = lambda _: torch.from_numpy(words)[None]
                self.joint.embed_image = self.picture_tokens if self.pi0 else self.each_picture
                self.turn = 0
                ones = torch.ones((1, len(words)), dtype=torch.long)
                self.prefix = (key, self.the_prefix(torch.from_numpy(images), full, ones, ones.bool()))
                self.joint.embed_language_tokens, self.joint.embed_image = self.embed_words, self.embed_image
            v = self.denoise(*self.prefix[1], full, x, torch.from_numpy(time))[0].numpy()
        return [v[:, :robot], v[:, robot:]]

    def each_picture(self, image):
        """`picture_tokens` for a model that asks for one picture after the other."""
        kept = self.__dict__.setdefault("each", {})
        key = image.numpy().tobytes()
        k, self.turn = self.turn, self.turn + 1
        if kept.get(k, (None,))[0] != key:
            kept[k] = (key, self.embed_image(image))
        return kept[k][1]

    def plain(self, images, tokens, state, joints, rest, time):
        """The same step with nothing kept and the words as numbers."""
        torch = self.torch
        full, x = self.widened(state, joints, rest)
        tokens = torch.tensor([tokens])
        with torch.no_grad():
            return self.denoise(*self.the_prefix(torch.from_numpy(images), full, tokens, torch.ones_like(tokens).bool()), full, x, torch.from_numpy(time))[0].numpy()


def frames(path, wanted):
    """The pictures (3, H, W) in [0, 1] with these numbers (in rising order) of a video."""
    import av
    import numpy as np

    found, wanted = {}, set(wanted)
    with av.open(path) as video:
        for k, frame in enumerate(video.decode(video=0)):
            if k in wanted:
                found[k] = np.moveaxis(frame.to_ndarray(format="rgb24"), 2, 0).astype(np.float32) / 255
                if len(found) == len(wanted):
                    break
    return found


def samples(a):
    import numpy as np
    import onnx
    import pyarrow.parquet as pq
    import torch

    read = lambda *names: os.path.join(a.dataset, *names)
    with open(read("meta", "info.json"), encoding="utf-8") as f:
        info = json.load(f)
    with open(read("meta", "stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    if info["total_tasks"] != 1:
        sys.exit("a dataset of one task is expected")
    task = pq.read_table(read("meta", "tasks.parquet")).to_pylist()[0]["__index_level_0__"] + "\n"
    table = pq.read_table(read("data", "chunk-000", "file-000.parquet"))
    column = lambda name: np.array(table[name].to_pylist())
    normal = lambda name: ((column(name) - np.array(stats[name]["mean"])) / (np.array(stats[name]["std"]) + 1e-8)).astype(np.float32)
    state, action, episode = normal("observation.state"), normal("action"), column("episode_index")
    robot = state.shape[1]
    if a.policy == "pi0":
        import sentencepiece

        spelled = sentencepiece.SentencePieceProcessor(model_file=a.tokenizer)
        tokens = [spelled.bos_id()] + spelled.encode(task)
        from lerobot.policies.common.vla_utils import resize_with_pad_torch as resize
        options = {}
    else:
        import tokenizers

        tokens = tokenizers.Tokenizer.from_file(a.tokenizer).encode(task).ids
        from lerobot.policies.common.vla_utils import resize_with_pad as resize
        options = {"pad_value": 0}
    step = Step(a.policy, a.checkpoint)
    only = os.path.join(a.out, "joints")
    height, width = step.cfg.image_resolution if a.policy == "pi0" else step.cfg.resize_imgs_with_padding[::-1]
    chosen = [int((k + 0.5) * len(state) / a.samples) for k in range(a.samples)]
    pictures = [frames(read("videos", f"observation.images.{c}", "chunk-000", "file-000.mp4"), chosen) for c in a.cameras.split(",")]
    rng, words = np.random.default_rng(a.seed), step.table(tokens)
    steps, wide = step.cfg.chunk_size, step.cfg.max_action_dim
    for k, at in enumerate(chosen):
        images = np.concatenate([resize(torch.from_numpy(p[at])[None], height, width, **options).numpy() for p in pictures]) * 2 - 1
        ahead = [min(at + j, int(np.flatnonzero(episode == episode[at])[-1])) for j in range(steps)]
        clean = np.zeros((steps, wide), np.float32)
        clean[:, :robot] = action[ahead]
        noise, time = rng.standard_normal((steps, wide)).astype(np.float32), TIMES[k % len(TIMES)]
        x = (time * noise + (1 - time) * clean).astype(np.float32)
        given = [images.astype(np.float32), words, state[at], x[:, :robot], x[:, robot:], np.array([time], np.float32)]
        for root, tensors in ((a.out, given), (only, given[:4] + given[5:])):
            folder = os.path.join(root, "samples", str(k))
            os.makedirs(folder, exist_ok=True)
            for i, t in enumerate(tensors):
                with open(os.path.join(folder, f"input_{i}.pb"), "wb") as f:
                    f.write(onnx.numpy_helper.from_array(np.ascontiguousarray(t)).SerializeToString())
        np.save(os.path.join(only, f"x_rest_{k}.npy"), given[4])
        if k < a.check:
            v = np.concatenate(step(*given), axis=1)
            apart = float(np.abs(v - step.plain(given[0], tokens, *given[2:])).max())
            error = lambda guess: float(np.sqrt(np.mean((guess - (noise - clean)[:, :robot]) ** 2)))
            print(f"sample {k}: frame {at}, episode {episode[at]}, time {time}; differs from the step with nothing kept by at most {apart:.2e}; "
                  f"error of the velocity of the joints {error(v[:, :robot]):.3f} (of zero {error(0):.3f})", flush=True)
    rest, count = wide - robot, len(a.cameras.split(","))
    with open(os.path.join(a.out, "places.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines([f"place {j} {j} 0 0\n" for j in range(robot)] + ["edge {} {}\n".format(*e.split("-")) for e in a.body.split(",")])
    by_joint = lambda side: f"{side} places 0 {robot} 1\n" * steps + f"{side} none {steps * rest}\n"
    with open(os.path.join(a.out, "elements.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"input none {count * 3 * height * width}\ninput none {words.size}\ninput places 0 {robot} 1\n{by_joint('input')}input none 1\n{by_joint('output')}")
    placed = f"places 0 {robot} 1\n"
    with open(os.path.join(only, "elements.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"input none {count * 3 * height * width}\ninput none {words.size}\ninput {placed}" + f"input {placed}" * steps + "input none 1\n" + f"output {placed}" * steps)
    shapes = {"images": [count, 3, height, width], "words": list(words.shape), "state": [robot], "x_joints": [steps, robot], "x_rest": [steps, rest], "time": [1]}
    with open(os.path.join(a.out, "shapes.json"), "w", encoding="utf-8") as f:
        json.dump(shapes, f)
    print(f"{a.samples} samples of {info['robot_type']}, {len(tokens)} words: {task!r}")


def run(a):
    import numpy as np

    from .serve import serve

    with open(a.shapes, encoding="utf-8") as f:
        shapes = json.load(f)
    with contextlib.redirect_stdout(sys.stderr):  # lerobot prints while it builds a model
        step = Step(a.policy, a.checkpoint)
    if a.joints_only is not None:
        filling = np.load(os.path.join(os.path.dirname(os.path.abspath(a.shapes)), "joints", f"x_rest_{a.joints_only}.npy"))
        given = {n: s for n, s in shapes.items() if n != "x_rest"}
        return serve([(n, s, np.float32) for n, s in given.items()], [("v_joints", shapes["x_joints"], np.float32)], lambda x: step(*x[:4], filling, x[4])[:1])
    serve([(n, s, np.float32) for n, s in shapes.items()], [("v_joints", shapes["x_joints"], np.float32), ("v_rest", shapes["x_rest"], np.float32)], lambda given: step(*given))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["samples", "run"])
    p.add_argument("--policy", choices=["smolvla", "pi0"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--shapes", help="run: shapes.json written by samples")
    p.add_argument("--joints-only", type=int, metavar="K", help="run: the filling values stay those of sample K; the joints' velocities only")
    p.add_argument("--tokenizer")
    p.add_argument("--dataset")
    p.add_argument("--cameras")
    p.add_argument("--body", default="0-1,1-2,2-3,3-4,4-5", help="the connected joints")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--check", type=int, default=2, help="samples on which the kept parts are compared with a plain run")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    a = p.parse_args()
    samples(a) if a.what == "samples" else run(a)


if __name__ == "__main__":
    main()
