"""ResNet-18 as the ONNX Model Zoo publishes it (resnet18-v1-7.onnx), in the form Dyne reads (issue #561).

    python -m dyne_export.resnet18 --source resnet18-v1-7.onnx --out exported/resnet18 [--batch 1]

Download the file yourself (Hugging Face repository onnxmodelzoo/legacy_models, path
validated/vision/classification/resnet/model/resnet18-v1-7.onnx; SHA-256
4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c at revision 2f03d3e5) and mind its licence as
stated there. The script fixes the batch size (the image size 3 x 224 x 224 is fixed in the file), writes the
weights to model.onnx.data, the parameters' names to parameters.txt (dyne_export.parameters), checks the result against the published file and writes export.json.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import sys

from . import common, from_onnx

SHA256 = '4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c'
#: The learned numbers of a ResNet-18 with 1000 classes (without the running statistics of its normalisations).
PARAMETERS = 11689512


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True, help='the downloaded resnet18-v1-7.onnx')
    p.add_argument('--out', required=True)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    sha = common.sha256_file(a.source)
    notes = [] if sha == SHA256 else [f'the source file has SHA-256 {sha}, not the one this script was written for']
    record = from_onnx.export(a.source, a.out, 'ResNet-18 (ONNX Model Zoo, resnet18-v1-7)', f'sha256 {sha}',
                              {'data': [a.batch, 3, 224, 224]}, seed=a.seed, notes=notes, learned=PARAMETERS)
    sys.exit(common.report(record))


if __name__ == '__main__':
    main()
