"""DistilBERT fine-tuned on SST-2, as published in ONNX, in the form Dyne reads (issue #561).

    python -m dyne_export.distilbert --source model.onnx --out exported/distilbert [--tokens 16] [--fold-constants]

Download the file yourself (Hugging Face repository optimum/distilbert-base-uncased-finetuned-sst-2-english,
model.onnx; SHA-256 d59a5577be6a248acf73055c5c81a7a05fc436548f302c7847a6cd1164b0c216 at revision 4fddcd23) and
mind its licence as stated there. The file was made by its publishers with PyTorch's exporter; this script
fixes the two inputs (`input_ids` and `attention_mask`, whole numbers, batch 1 by `--tokens`), writes the weights
to model.onnx.data, the parameters' names to parameters.txt (dyne_export.parameters), checks the result against the published file and writes export.json. The check's input has
token numbers below the vocabulary size and a mask of ones and zeros.

`--fold-constants`: the published graph computes shapes at run time (`Shape` and what hangs on it). With the
shapes fixed these are constants; the option lets ONNX Runtime's basic optimisation compute them ahead (see
`dyne_export.from_onnx`). The operators that read the attention mask (`Equal`, `Where`, `Expand`) remain, since
the mask is an input.

Written by an AI assistant (Claude Code), 2026-12-28.
"""
import argparse
import sys

from . import common, from_onnx

SHA256 = 'd59a5577be6a248acf73055c5c81a7a05fc436548f302c7847a6cd1164b0c216'
VOCABULARY = 30522
#: The learned numbers of DistilBERT with a head of two classes.
PARAMETERS = 66955010


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True, help='the downloaded model.onnx')
    p.add_argument('--out', required=True)
    p.add_argument('--tokens', type=int, default=16)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--fold-constants', action='store_true')
    a = p.parse_args()
    sha = common.sha256_file(a.source)
    notes = [] if sha == SHA256 else [f'the source file has SHA-256 {sha}, not the one this script was written for']
    shape = [1, a.tokens]
    record = from_onnx.export(a.source, a.out, 'DistilBERT SST-2 (optimum/distilbert-base-uncased-finetuned-sst-2-english)', f'sha256 {sha}',
                              {'input_ids': shape, 'attention_mask': shape}, int_ranges={'input_ids': (0, VOCABULARY), 'attention_mask': (0, 2)},
                              seed=a.seed, fold_constants=a.fold_constants, notes=notes, learned=PARAMETERS)
    sys.exit(common.report(record))


if __name__ == '__main__':
    main()
