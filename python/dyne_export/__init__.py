"""Export scripts that bring public models into the form Dyne reads (issue #561).

Dyne reads ONNX. This package holds one small script per public model that turns the model, as its authors
publish it, into an ONNX file Dyne can take. The scripts only call existing tools (`torch.onnx.export`, the
`onnx` package, ONNX Runtime); nothing here is part of Dyne's Rust code, and nothing is decided here about a
split. Each script does four things:

1. fixes the input shapes (image size, number of images, number of tokens);
2. takes repetition out: one pass of the model is one graph (a loop around it stays outside);
3. writes the weights to a separate file next to `model.onnx` (ONNX external data), 16-bit weights widened
   to 32 bits;
4. runs the exported file in ONNX Runtime (a fixed version, CPU, graph optimisations off) and compares the
   result with the original framework's on the same input, every element by
   `|got - expected| <= 1e-4 * (1 + |expected|)`; then writes `export.json` with the model's name, its version,
   the SHA-256 of the files, the opset, the input shapes and the count of every operator kind.

You download the model yourself and pass its path; the scripts download nothing and no weights are stored in
this repository. Mind each model's licence: some weights are for non-commercial use only and must not be
passed on. The scripts are meant as examples to adapt to your own model.

    cd python
    python -m dyne_export.resnet18 --source resnet18-v1-7.onnx --out exported/resnet18
    python -m dyne_export.distilbert --source model.onnx --out exported/distilbert --tokens 16

Shared pieces: `dyne_export.common` (fix shapes, external weights, operator count, the record) and
`dyne_export.reference` (the reference run in ONNX Runtime and the comparison rule).

Needs: numpy, onnx, onnxruntime (the version `dyne_export.reference.ORT_VERSION`); a script that starts from a
framework's checkpoint also needs that framework.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
