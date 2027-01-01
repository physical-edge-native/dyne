"""Depth Anything 3 (one forward pass, fixed image size) from its PyTorch checkpoint to ONNX (issue #561).

    python -m dyne_export.depth_anything_3 --code-src Depth-Anything-3/src --config config.json \
        --weights model.safetensors --out exported/da3-small [--size 224] [--views 1] [--opset 17]
        [--name "Depth Anything 3 small"] [--revision REV] [--code-revision COMMIT]

Download yourself: the code (github.com/ByteDance-Seed/Depth-Anything-3) and, from the model's repository on
Hugging Face (for example depth-anything/DA3-SMALL), `config.json` and `model.safetensors`. Mind the licence of
the weights you take: DA3-SMALL is published under Apache 2.0, the larger models under a non-commercial licence;
weights under a non-commercial licence, and anything made from them, are not to be passed on.

What is exported: `DepthAnything3Net.forward(x)` with x = float32 (1, VIEWS, 3, SIZE, SIZE), SIZE a multiple of
the patch size 14, without a camera input and without the Gaussian-splat branch. Outputs: depth, depth_conf,
extrinsics, intrinsics. Resizing and normalising the image stay outside the graph. `elements.txt` beside the
model declares which image patch every element of the inputs and outputs belongs to, for Dyne's conversion (one
view: the places are the grid of SIZE/14 x SIZE/14 patches; the camera's numbers have no place).

Tool: `torch.onnx.export` with the TorchScript-based exporter (`dynamo=False`). It needs a PyTorch that still
has TorchScript: written and run with torch 2.8.0 (CPU). The exporter based on `torch.export` (`dynamo=True`)
failed on this model in torch 2.8.0 and 2.16.0 (a data-dependent `int()` in the rotary position code).
Also needed: omegaconf, safetensors, einops, addict (what the model's code imports).

Two exporter work-arounds, neither changes a value:
1. `torch.cartesian_prod` (the patch positions) has no ONNX mapping. For a fixed image size the positions are a
   constant, so the model's position helper is replaced by a function returning the same values.
2. `Tensor.mT` (swap the last two axes) has no ONNX mapping: it is mapped to `Transpose`.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import json
import os
import sys
import tempfile

from . import common, parameters

OUTPUTS = ('depth', 'depth_conf', 'extrinsics', 'intrinsics')
PATCH = 14


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--code-src', required=True, help="the 'src' directory of the Depth-Anything-3 checkout")
    p.add_argument('--config', required=True, help='config.json of the model')
    p.add_argument('--weights', required=True, help='model.safetensors of the model')
    p.add_argument('--out', required=True)
    p.add_argument('--size', type=int, default=224, help='image height = width, a multiple of 14')
    p.add_argument('--views', type=int, default=1)
    p.add_argument('--opset', type=int, default=17)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--name', default='Depth Anything 3')
    p.add_argument('--revision', default='not given', help="the weights' revision, for the record")
    p.add_argument('--code-revision', default='not given', help="the code's commit, for the record")
    a = p.parse_args()
    if a.size % PATCH:
        sys.exit(f'--size must be a multiple of the patch size {PATCH}')
    sys.path.insert(0, a.code_src)  # only the model's definition is imported from the checkout

    import numpy as np
    import onnx
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from torch.onnx import symbolic_helper

    from depth_anything_3.cfg import create_object

    # the network from the repository's own configuration, with the weights (32-bit; 16-bit ones are widened)
    with open(a.config, encoding='utf-8') as f:
        net = create_object(OmegaConf.create(json.load(f)['config'])).eval()
    state = {(k[len('model.'):] if k.startswith('model.') else k): v.float() for k, v in load_file(a.weights).items()}
    missing, unexpected = net.load_state_dict(state, strict=False)
    # the published checkpoints lack a few weights of an auxiliary head whose output forward() discards
    if unexpected or not all('.output_conv2_aux.' in k for k in missing):
        sys.exit(f'the weights do not fit the configuration: missing {list(missing)}, unexpected {list(unexpected)}')
    del state

    # work-around 1: the patch positions as a constant of the fixed size
    grid = a.size // PATCH
    positions = torch.cartesian_prod(torch.arange(grid), torch.arange(grid)).view(1, grid * grid, 2)
    for module in net.modules():
        if getattr(module, 'position_getter', None) is not None:
            module.position_getter = lambda batch, height, width, device=None: positions.expand(a.views, -1, -1).clone()

    # work-around 2: Tensor.mT as Transpose
    def mt_to_transpose(g, x):
        perm = list(range(symbolic_helper._get_tensor_rank(x)))
        perm[-1], perm[-2] = perm[-2], perm[-1]
        return g.op('Transpose', x, perm_i=perm)

    torch.onnx.register_custom_op_symbolic('aten::mT', mt_to_transpose, a.opset)

    class OnePass(torch.nn.Module):
        """The network's dictionary of results as a tuple of tensors."""

        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, image):
            out = self.net(image)
            return tuple(out[k] for k in OUTPUTS)

    model = OnePass(net).eval()
    # step 1: the fixed input shape
    x = torch.from_numpy(np.random.default_rng(a.seed).standard_normal((1, a.views, 3, a.size, a.size)).astype(np.float32))
    with torch.no_grad():
        expected = [t.numpy().copy() for t in model(x)]
    # step 2 does not apply (one pass is the whole model); step 3: the weights to a separate file
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        path = os.path.join(tmp, 'model.onnx')
        torch.onnx.export(model, (x,), path, opset_version=a.opset, input_names=['image'], output_names=list(OUTPUTS), dynamo=False, do_constant_folding=True)
        proto = onnx.load(path)
    common.widen_float16(proto)
    common.save_with_external_weights(proto, a.out)
    names = parameters.write(a.out, ((name, p.detach().numpy()) for name, p in model.named_parameters()))
    if a.views == 1:
        with open(os.path.join(a.out, 'elements.txt'), 'w', encoding='utf-8', newline='\n') as f:
            f.write(f'input image 3 {a.size} {a.size} {PATCH}  # {grid} x {grid} places\n')
            for name, value in zip(OUTPUTS, expected):
                f.write(f'output image 1 {a.size} {a.size} {PATCH}  # {name}\n' if value.size == a.size * a.size else f'output none {value.size}  # {name}\n')
    # step 4: the check against PyTorch and the record
    record = common.check_and_record(
        a.out, a.name, 'weights and code as downloaded', f'weights {a.revision}, code {a.code_revision}', expected, {'image': x.numpy()},
        f'PyTorch {torch.__version__}', [f'torch.onnx.export(dynamo=False), torch {torch.__version__}, opset {a.opset}', f'{a.views} view(s) of {a.size} x {a.size}'], parameters=names)
    sys.exit(common.report(record))


if __name__ == '__main__':
    main()
