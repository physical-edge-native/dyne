"""One denoising step of SmolVLA (lerobot) from its PyTorch checkpoint to ONNX, as one graph (issue #561).

    python -m dyne_export.smolvla --checkpoint smolvla_base-dir --out exported/smolvla [--opset 17]
        [--name "SmolVLA"] [--revision REV]

Download yourself: `config.json` and `model.safetensors` of the checkpoint (Hugging Face `lerobot/smolvla_base`)
into one directory, and install lerobot with its SmolVLA extra. While it builds the model, lerobot fetches the
configuration files (no weights) of the base vision-language model the checkpoint names. Mind the licences as
stated on the model pages.

What is exported, as ONE graph: the prefix (the camera images through the vision encoder, the language token
numbers through the embedding table, the robot's state) through the vision-language model, then ONE
flow-matching denoising step of the action part:

    images      float32 (1, CAMERAS, 3, H, W)   already resized and padded, values in [-1, 1]
    lang_tokens int64   (1, TOKENS)             token numbers (the tokenizer stays outside)
    lang_mask   bool    (1, TOKENS)             true where a token is real
    state       float32 (1, STATE)              normalised, zero-padded
    x_t         float32 (1, STEPS, ACTION)      the noisy chunk of actions
    timestep    float32 (1,)                    the flow-matching time in [0, 1]
      -> v_t    float32 (1, STEPS, ACTION)      the velocity; the caller does x_t += dt * v_t

**The repetition stays outside**: the sampling loop (ten such steps by default), and with it the tokenizer,
the image resizing, the normalisation of state and actions, and the queue of actions. In this one graph the
prefix is computed again in every call; running it once and keeping its result is a matter for the runtime.

Tool: `torch.onnx.export` with the TorchScript-based exporter (`dynamo=False`). Written and run with Python
3.12, torch 2.12.1 (CPU), lerobot 0.7.1, transformers 5.22.2. The checkpoint stores part of its weights in 16
bits (bfloat16): everything is widened to 32 bits before the export.

Two exporter defects are worked around; neither changes a value:
1. The vision encoder computes the position number of every image patch in a way the exporter writes as an
   invalid `ScatterND` (it mixes floating point and whole numbers). For a fixed image size those numbers are a
   constant: they are recorded in a run of the unchanged model and then used as a constant (the script checks
   that the output is the same).
2. `torch.cumsum` of a boolean mask is written as `CumSum` with a boolean input, which ONNX does not allow: a
   `Cast` to 64-bit whole numbers is put in front (PyTorch's result is 64-bit whole numbers too).

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import dataclasses
import importlib.metadata
import json
import os
import sys
import tempfile

from . import common, parameters


def cast_boolean_cumsum_inputs(proto):
    """Puts Cast(to=INT64) in front of every CumSum whose input is boolean, in place; returns how many."""
    import onnx

    boolean = {n.output[0] for n in proto.graph.node
               if n.op_type == 'Constant' and any(x.name == 'value' and x.t.data_type == onnx.TensorProto.BOOL for x in n.attribute)}
    boolean |= {t.name for t in proto.graph.initializer if t.data_type == onnx.TensorProto.BOOL}
    boolean |= {v.name for v in list(onnx.shape_inference.infer_shapes(proto).graph.value_info) + list(proto.graph.input)
                if v.type.tensor_type.elem_type == onnx.TensorProto.BOOL}
    nodes, casts = [], 0
    for node in proto.graph.node:
        if node.op_type == 'CumSum' and node.input[0] in boolean:
            as_int = node.input[0] + '_as_int64'
            nodes.append(onnx.helper.make_node('Cast', [node.input[0]], [as_int], to=onnx.TensorProto.INT64, name=node.name + '_input_cast'))
            node.input[0] = as_int
            casts += 1
        nodes.append(node)
    del proto.graph.node[:]
    proto.graph.node.extend(nodes)
    return casts


def load(checkpoint):
    """The policy of a checkpoint directory in 32 bits, its configuration and the number of cameras."""
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_file

    # the policy from the checkpoint's own configuration, with its weights, in 32 bits
    with open(os.path.join(checkpoint, 'config.json'), encoding='utf-8') as f:
        raw = json.load(f)
    raw.pop('type', None)
    known = {f.name for f in dataclasses.fields(SmolVLAConfig)}
    cfg = SmolVLAConfig(**{k: v for k, v in raw.items() if k in known and k not in ('input_features', 'output_features', 'normalization_mapping')})
    cfg.device = 'cpu'
    cfg.load_vlm_weights = False  # the checkpoint holds every weight: the base model's weights are not fetched
    policy = SmolVLAPolicy(cfg).eval()
    missing, unexpected = policy.load_state_dict(load_file(os.path.join(checkpoint, 'model.safetensors')), strict=False)
    if missing:
        sys.exit(f'the checkpoint lacks weights of the model: {list(missing)[:5]}')
    policy = policy.float()
    return policy, cfg, sum(1 for v in raw['input_features'].values() if v['type'] == 'VISUAL')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True, help='directory with config.json and model.safetensors')
    p.add_argument('--out', required=True)
    p.add_argument('--opset', type=int, default=17)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--real-tokens', type=int, default=12, help="how many of the check's language tokens are real (the rest is padding)")
    p.add_argument('--name', default='SmolVLA')
    p.add_argument('--revision', default='not given', help="the checkpoint's revision, for the record")
    a = p.parse_args()

    import numpy as np
    import onnx
    import torch
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    policy, cfg, cameras = load(a.checkpoint)
    model = policy.model
    height, width = cfg.resize_imgs_with_padding

    class OneDenoisingStep(torch.nn.Module):
        """The prefix and one denoising step, tensors in and one tensor out."""

        def __init__(self, model):
            super().__init__()
            self.m = model

        def forward(self, images, lang_tokens, lang_mask, state, x_t, timestep):
            m = self.m
            imgs = [images[:, i] for i in range(images.shape[1])]
            img_masks = [torch.ones(images.shape[0], dtype=torch.bool) for _ in imgs]
            prefix_embs, prefix_pad_masks, prefix_att_masks = m.embed_prefix(imgs, img_masks, lang_tokens, lang_mask, state=state)
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            _, past_key_values = m.vlm_with_expert.forward(
                attention_mask=prefix_att_2d_masks, position_ids=prefix_position_ids, past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=m.config.use_cache)
            return m.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values, x_t=x_t, timestep=timestep)

    wrapper = OneDenoisingStep(model).eval()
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

    torch.set_num_threads(1)  # with several, two runs of the same model can differ in the last bits
    # work-around 1: the patch positions, recorded in a run of the unchanged model, as a constant
    vision_embeddings = model.vlm_with_expert.get_vlm_model().vision_model.embeddings
    recorded = []
    hook = vision_embeddings.position_embedding.register_forward_pre_hook(lambda mod, inp: recorded.append(inp[0].clone()))
    with torch.no_grad():
        expected = wrapper(*args).numpy().copy()  # the unchanged model's output: what the export is checked against
    hook.remove()
    if len(recorded) != cameras or not all(torch.equal(r, recorded[0]) for r in recorded):
        sys.exit('the patch positions are not the same constant for every camera; the work-around does not apply')
    position_ids = recorded[0]

    def embeddings_with_constant_positions(pixel_values, patch_attention_mask=None):
        patches = vision_embeddings.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        return patches + vision_embeddings.position_embedding(position_ids)

    vision_embeddings.forward = embeddings_with_constant_positions
    with torch.no_grad():
        if not torch.equal(wrapper(*args), torch.from_numpy(expected)):
            sys.exit('with constant patch positions the output differs; the work-around does not apply')

    # step 2 is the wrapper above (one step); step 3: export, then the weights to a separate file
    os.makedirs(a.out, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out) as tmp, torch.no_grad():
        path = os.path.join(tmp, 'model.onnx')
        torch.onnx.export(wrapper, args, path, opset_version=a.opset, input_names=list(feeds), output_names=['v_t'], dynamo=False, do_constant_folding=True)
        proto = onnx.load(path)
    casts = cast_boolean_cumsum_inputs(proto)  # work-around 2
    common.widen_float16(proto)
    common.save_with_external_weights(proto, a.out)
    used = {v.name for v in proto.graph.input}
    del proto
    names = parameters.write(a.out, ((name, p.detach().numpy()) for name, p in wrapper.named_parameters()))
    # step 4: the check against PyTorch and the record
    record = common.check_and_record(
        a.out, a.name, 'checkpoint as downloaded', f"checkpoint {a.revision}, lerobot {importlib.metadata.version('lerobot')}", [expected],
        {k: v for k, v in feeds.items() if k in used}, f'PyTorch {torch.__version__}',
        [f'torch.onnx.export(dynamo=False), torch {torch.__version__}, opset {a.opset}', f'{cameras} cameras of {height} x {width}, {tokens} language tokens, {cfg.chunk_size} action steps of {cfg.max_action_dim} values',
         f'Cast put in front of {casts} CumSum nodes with a boolean input', f'{sum(p.numel() for p in policy.parameters())} parameters in the policy'], parameters=names)
    sys.exit(common.report(record))


if __name__ == '__main__':
    main()
