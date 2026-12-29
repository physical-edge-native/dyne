"""One denoising step of pi0 (lerobot) to ONNX, on a computer with less memory than the weights (issue #561).

    python -m dyne_export.pi0 --checkpoint pi0_base-dir --out exported/pi0 [--opset 17] [--max-anon-gib 11]
        [--check-piece-gib 3 | --skip-check] [--layers N] [--vision-layers N] [--cameras N] [--name "pi0"] [--revision REV]

Download yourself: `config.json` and `model.safetensors` (about 14 GB, 32-bit) of the checkpoint (Hugging Face
`lerobot/pi0_base`) into one directory, and install lerobot with its pi0 extra. No file of the base model's own
repository is needed: lerobot builds it from a built-in configuration, and the graph takes token numbers. **The
weights come under the terms of use of their base model (licence tag `gemma` at the time of writing): read
them; the exported file inherits them.**

What is exported, as ONE graph, in the same form as `dyne_export.smolvla`: the prefix (camera images through
the vision tower, language token numbers through the embedding table) through the vision-language model, then
ONE flow-matching denoising step of the action part. Inputs `images` float32 (1, CAMERAS, 3, H, W),
`lang_tokens` int64 (1, TOKENS), `lang_mask` bool (1, TOKENS), `state` float32 (1, STATE), `x_t` float32
(1, STEPS, ACTION), `timestep` float32 (1,); output `v_t` float32 (1, STEPS, ACTION). The sampling loop (the
repetition), the tokenizer, the image resizing and the normalisation stay outside.

Memory. Nothing here copies the checkpoint into memory:
1. the model is built with empty parameters (`accelerate.init_empty_weights`);
2. the checkpoint is mapped read-only and its tensors become the parameters;
3. `torch.onnx.export` runs with `export_params=False`: it writes the graph only, the parameters appear as
   graph inputs;
4. those inputs are turned into initializers that point into one separate file, written by streaming the
   mapped tensors.
Because of 3 the exporter cannot fold constants: every dense layer keeps a `Transpose` of its weight in front
of `MatMul`. `--max-anon-gib` limits the memory that is not backed by a file (Linux) until the export is
written, so that a mistake fails instead of exhausting the computer.

**The check.** ONNX Runtime 1.29.0 keeps the separate weights as private memory (about 12 GiB here) before it
runs anything; on a computer of 15 GiB it failed to load the model. With `--check-piece-gib G` the exported model
is run in pieces, one after another, each with at most G GiB of weights (`common.run_onnx_in_pieces`): every node
is computed as in the whole model. With `--skip-check` nothing is run, the inputs and PyTorch's output are written,
and `export.json` says that the export is not checked.

**A cut.** `--layers` (of the language model and the action part, which work layer by layer together),
`--vision-layers` and `--cameras` keep only the first ones, with their published weights. It is a smaller model for
tests, **not pi0**: its output means nothing, and its name and record say that it is a cut.

Tool: `torch.onnx.export` with the TorchScript-based exporter (`dynamo=False`). Written and run with Python 3.12, torch 2.12.1 (CPU), lerobot 0.7.1, transformers 5.22.2, accelerate 1.16.0.
One exporter defect is worked around as in `dyne_export.smolvla` (a `Cast` in front of `CumSum` on a boolean
mask), and the checkpoint's names of the vision tower's weights are mapped to the names the installed
transformers uses (same tensors, same shapes).

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import importlib.metadata
import json
import os
import struct
import sys
import tempfile

from . import common, parameters as learned
from .smolvla import cast_boolean_cumsum_inputs


def one_denoising_step(checkpoint):
    """The model of a checkpoint directory with its weights mapped from the file, as a module of one denoising
    step; its configuration, the number of cameras and the number of values in the checkpoint."""
    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d
    from lerobot.policies.pi0.configuration_pi0 import PI0Config
    from lerobot.policies.pi0.modeling_pi0 import PI0Pytorch

    # the model with empty parameters
    with open(os.path.join(checkpoint, 'config.json'), encoding='utf-8') as f:
        raw = json.load(f)
    simple = ('paligemma_variant', 'action_expert_variant', 'chunk_size', 'n_action_steps', 'max_action_dim', 'max_state_dim',
              'num_inference_steps', 'min_period', 'max_period', 'tokenizer_max_length')
    cfg = PI0Config(**{k: raw[k] for k in simple}, image_resolution=tuple(raw['image_resolution']), device='cpu')
    with init_empty_weights():
        model = PI0Pytorch(cfg).eval()

    # the checkpoint, mapped (safetensors: 8 bytes of header length, a JSON header, then the tensors)
    weights_path = os.path.join(checkpoint, 'model.safetensors')
    with open(weights_path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(header_len))
    aliases = header.pop('__metadata__', None) or {}
    if not all(v['dtype'] == 'F32' for v in header.values()):
        sys.exit('this script maps a 32-bit checkpoint; widen a 16-bit one first')
    mapped = np.memmap(weights_path, dtype=np.uint8, mode='r', offset=8 + header_len)
    state = {}
    for key, info in header.items():
        begin, end = info['data_offsets']
        state[key] = torch.from_numpy(mapped[begin:end].view('<f4').reshape(info['shape']))  # shares the mapping
    for alias, stored in aliases.items():  # tensors stored once under another name (tied weights)
        if alias not in state and stored in state:
            state[alias] = state[stored]
    wanted = set(model.state_dict().keys())
    for key in list(state):
        new_key = key.replace('.vision_tower.vision_model.', '.vision_tower.')
        if key not in wanted and new_key in wanted:
            state[new_key] = state.pop(key)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        sys.exit(f'the checkpoint does not fit the model: missing {list(missing)[:5]}, unexpected {list(unexpected)[:5]}')
    values = sum(int(np.prod(v['shape'])) for v in header.values())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    cameras = sum(1 for v in raw['input_features'].values() if v['type'] == 'VISUAL')
    height, width = cfg.image_resolution

    class OneDenoisingStep(torch.nn.Module):
        """The prefix and one denoising step: the body of the model's sampling without its loop."""

        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, images, lang_tokens, lang_mask, state, x_t, timestep):
            m = self.m
            imgs = [images[:, i] for i in range(images.shape[1])]
            img_masks = [torch.ones(images.shape[0], dtype=torch.bool) for _ in imgs]
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(imgs, img_masks, lang_tokens, lang_mask)
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            prefix_att_2d_masks_4d = prepare_attention_masks_4d(prefix_att_2d_masks)
            m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = 'eager'
            _, past_key_values = m.paligemma_with_expert.forward(
                attention_mask=prefix_att_2d_masks_4d, position_ids=prefix_position_ids, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True)
            return m.denoise_step(state=state, prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, x_t=x_t, timestep=timestep)

    return OneDenoisingStep(model).eval(), cfg, cameras, values


def cut(module, cameras, layers=0, vision_layers=0, wanted_cameras=0):
    """Keeps only the first layers and cameras of the module of `one_denoising_step`, in place (0: all). Returns
    the number of cameras and what was cut, in words; anything cut makes it another model than pi0."""
    joint, words = module.m.paligemma_with_expert, []
    tower = next(m for m in joint.paligemma.model.vision_tower.modules() if hasattr(m, 'layers'))
    for wanted, what, parts in ((layers, 'layers of the language model and the action part', (joint.paligemma.model.language_model, joint.gemma_expert.model)),
                                (vision_layers, 'layers of the vision tower', (tower,))):
        if wanted:
            words.append(f'{wanted} of {len(parts[0].layers)} {what}')
            for part in parts:
                part.layers = part.layers[:wanted]
                part.config.num_hidden_layers = wanted
    if wanted_cameras:
        words.append(f'{wanted_cameras} of {cameras} cameras')
        cameras = wanted_cameras
    return cameras, words


def limit_memory(gib):
    """Limits the memory that is not backed by a file (Linux), if `gib` is above 0. Returns a function that lifts the
    limit again."""
    if gib <= 0:
        return lambda: None
    import resource

    before = resource.getrlimit(resource.RLIMIT_DATA)
    resource.setrlimit(resource.RLIMIT_DATA, (int(gib * 2**30), before[1]))
    return lambda: resource.setrlimit(resource.RLIMIT_DATA, before)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True, help='directory with config.json and model.safetensors')
    p.add_argument('--out', required=True)
    p.add_argument('--opset', type=int, default=17)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--real-tokens', type=int, default=12)
    p.add_argument('--max-anon-gib', type=float, default=11.0, help='limit of memory not backed by a file (RLIMIT_DATA); 0: none')
    p.add_argument('--skip-check', action='store_true', help='do not run the exported model in ONNX Runtime')
    p.add_argument('--check-piece-gib', type=float, default=0, help='run the check in pieces with at most this much of weights; 0: whole')
    p.add_argument('--layers', type=int, default=0, help='a cut: only the first N layers of the language model and the action part')
    p.add_argument('--vision-layers', type=int, default=0, help='a cut: only the first N layers of the vision tower')
    p.add_argument('--cameras', type=int, default=0, help='a cut: only N cameras')
    p.add_argument('--name', default='pi0')
    p.add_argument('--revision', default='not given', help="the checkpoint's revision, for the record")
    a = p.parse_args()
    lift_limit = limit_memory(a.max_anon_gib)

    import numpy as np
    import onnx
    import torch

    wrapper, cfg, cameras, values = one_denoising_step(a.checkpoint)
    cameras, what = cut(wrapper, cameras, a.layers, a.vision_layers, a.cameras)
    if what:
        a.name += ' CUT (' + ', '.join(what) + '), not the published model'
    height, width = cfg.image_resolution
    # step 1: the fixed input shapes, with one seeded input for the check
    rng = np.random.default_rng(a.seed)
    tokens, real = cfg.tokenizer_max_length, a.real_tokens
    feeds = {
        'images': rng.uniform(-1, 1, (1, cameras, 3, height, width)).astype(np.float32),
        'lang_tokens': np.concatenate([rng.integers(1000, 30000, (1, real)), np.zeros((1, tokens - real), dtype=np.int64)], axis=1).astype(np.int64),
        'lang_mask': np.concatenate([np.ones((1, real), dtype=bool), np.zeros((1, tokens - real), dtype=bool)], axis=1),
        'state': rng.standard_normal((1, cfg.max_state_dim)).astype(np.float32),
        'x_t': rng.standard_normal((1, cfg.chunk_size, cfg.max_action_dim)).astype(np.float32),
        'timestep': np.array([0.7], dtype=np.float32),
    }
    args = tuple(torch.from_numpy(v) for v in feeds.values())
    with torch.no_grad():
        expected = wrapper(*args).numpy().copy()

    # step 2 is the wrapper (one step); the graph alone is exported
    os.makedirs(a.out, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out) as tmp, torch.no_grad():
        path = os.path.join(tmp, 'graph.onnx')
        torch.onnx.export(wrapper, args, path, opset_version=a.opset, input_names=list(feeds), output_names=['v_t'], dynamo=False, export_params=False, do_constant_folding=False)
        proto = onnx.load(path)
    casts = cast_boolean_cumsum_inputs(proto)

    # step 3: the parameters, graph inputs so far, become initializers in one separate file, written in a stream
    parameters = dict(wrapper.state_dict())
    model_path = os.path.join(a.out, 'model.onnx')
    data_path = os.path.join(a.out, common.WEIGHTS_FILE)
    for path in (model_path, data_path):
        if os.path.exists(path):
            os.remove(path)
    kept, written, offset = [], 0, 0
    with open(data_path, 'wb') as data:
        for value in proto.graph.input:
            if value.name in feeds:
                kept.append(value)
                continue
            tensor = parameters[value.name]
            pad = (-offset) % 4096  # positions at page borders, for runtimes that map the file
            data.write(b'\0' * pad)
            offset += pad
            array = np.ascontiguousarray(tensor.numpy())
            data.write(memoryview(array).cast('B'))
            init = proto.graph.initializer.add()
            init.name = value.name
            init.data_type = onnx.TensorProto.FLOAT
            init.dims.extend(tensor.shape)
            init.data_location = onnx.TensorProto.EXTERNAL
            for k, v in (('location', common.WEIGHTS_FILE), ('offset', str(offset)), ('length', str(array.nbytes))):
                entry = init.external_data.add()
                entry.key, entry.value = k, v
            offset += array.nbytes
            written += tensor.numel()
    used = {v.name for v in kept}
    del proto.graph.input[:]
    proto.graph.input.extend(kept)
    onnx.save(proto, model_path)
    del proto
    # the names of the graph are those of the state, which also has what was not learned
    names = learned.write(a.out, ((name, p.detach().numpy()) for name, p in wrapper.named_parameters()))
    del parameters, wrapper

    # the limit guards the export; ONNX Runtime's memory is bounded by the size of the pieces
    lift_limit()
    # step 4: the check against PyTorch (or its inputs and expected output, for a larger computer) and the record
    record = common.check_and_record(
        a.out, a.name, 'checkpoint as downloaded', f"checkpoint {a.revision}, lerobot {importlib.metadata.version('lerobot')}", [expected],
        {k: v for k, v in feeds.items() if k in used}, f'PyTorch {torch.__version__}',
        [f'torch.onnx.export(dynamo=False, export_params=False), torch {torch.__version__}, opset {a.opset}; constants not folded',
         f'{cameras} cameras of {height} x {width}, {tokens} language tokens, {cfg.chunk_size} action steps of {cfg.max_action_dim} values',
         f'Cast put in front of {casts} CumSum nodes with a boolean input', f'{written} of the checkpoint\'s {values} values are in the graph',
         'the weights come under the terms of their base model: read them before passing this file on'],
        skip_check=a.skip_check, piece_bytes=int(a.check_piece_gib * 2**30), parameters=names)
    sys.exit(common.report(record))


if __name__ == '__main__':
    main()
