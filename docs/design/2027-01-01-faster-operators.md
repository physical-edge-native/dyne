# Faster operators with the same bits

Issue #623. Written by an AI assistant (Claude Code), 2027-01-01. Written before the code, except where it says
"added".

## The question

One update of a large public robot model took 475 s with Dyne's operators and 43 s with ONNX Runtime on one thread of a CPU
(`docs/2026-12-31-pi0-by-roles.md`). Is that the price of the fixed order of the sums?

**No.** Dyne fixes the order of the terms *inside* one sum. A fast matrix product computes many *different* sums side by
side, which the order allows. What is not allowed is the fused multiply-add, which rounds once instead of twice. In the
same kernel it would save a factor of 1.3.

## Measured

Intel Xeon at 2.3 GHz with AVX-512 (a cloud machine shared with others), one thread, 32-bit numbers, times in
milliseconds, the shortest of two runs, against ONNX Runtime 1.32.0. The models are made by
`python -m dyne_export.operator_times`; nothing is fetched.

| model | Dyne | ONNX Runtime | ratio |
|---|---:|---:|---:|
| a transformer layer, 256 tokens of 512 | 256 | 12.8 | 20 |
| 256x512 by a stored 512x2048 | 29.4 | 3.34 | 9 |
| 1x512 by a stored 512x2048 | 7.9 | 0.16 | 48 |
| 8 times 256x64 by 64x256 | 4.4 | 0.52 | 9 |
| first convolution of a picture encoder | 11.9 | 1.11 | 11 |
| convolution 3x3 | 18.1 | 1.36 | 13 |
| Softmax, 8x256x256 | 27.9 | 0.19 | 146 |
| LayerNormalization, 256x512 | 9.9 | 0.07 | 149 |
| Gelu (with Erf), 256x2048 | 99 | 0.36 | 273 |
| Tanh, Sigmoid, Exp, 256x2048 | 23.5, 14.2, 20.8 | 0.25, 0.21, 0.16 | 94, 69, 131 |
| Add, Mul, Sqrt, 256x2048 | 10.2, 8.7, 11.5 | 0.25, 0.19, 0.16 | 40, 45, 71 |
| ReduceMean, 256x2048 | 2.9 | 0.07 | 40 |
| 256 rows of a stored 4096x512 | 4.5 | 0.03 | 148 |

What it goes to:

| cause | evidence |
|---|---|
| **No wide vector instructions.** The program is built for every x86-64 processor, so 4 numbers at a time. | The kernel alone takes 19 ms of the 29 |
| **Sums go to memory and back** every 4 terms instead of staying in registers. | A kernel that keeps 6 rows by 64 columns in registers: 6.0 ms with AVX-512, 8.3 ms (6 by 16) with AVX2, same bits. With a fused multiply-add, which is not allowed: 4.5 ms |
| **Copying one number at a time**, each looked up through the views and the reader of stored weights. | The product of a single row takes 7.9 ms, nearly all of it copying a million weights |
| **Element by element through the general path**: which device, which view, which operator, for every number. | 17 to 19 ns for one addition |
| **Dyne's `exp` and `erf`** divide for every term of their series. | `exp` alone 4.5 ms of the 20.8; with its constants computed once and 16 arguments side by side 1.0 ms, same bits for 8 million arguments, every kind of bit pattern among them |

## What keeps the bits and what does not

Built, because no result can change:

- **Blocking, packing and registers**: which sums are computed side by side, and where numbers lie. Each sum keeps its order,
  each product and each sum its own rounding.
- **Wider vector instructions chosen when the program runs** (AVX2, AVX-512). Addition, multiplication, division, square
  root and conversion are fixed by IEEE 754, whatever the width. The code is the portable code, compiled several times; Rust
  never fuses a multiplication and an addition by itself. So no fixed number of lanes is needed.
- **Copying in stretches**, and the element-by-element operators over stretches.
- **Dyne's functions over several arguments at once**, with the same operations in the same order for each.
- **Another formula for `erf` in 32 bits, with a proof for every result** (added). A polynomial gives a 64-bit number whose
  distance from Dyne's `erf` is bounded. If all numbers within the bound round to the same 32-bit number, that is the result;
  if not, Dyne's `erf` itself is computed. The series needs up to 80 divisions, which wide instructions hardly speed up.
- **Several threads over different rows.** Not built here: how many threads a device has belongs to the device map and the
  runners.

Not built, because results would change:

- **A fused multiply-add.** Another rounding; aarch64 and newer x86-64 have it, older x86-64 has not.
- **Splitting one sum into partial sums** (several lanes of one dot product). It would be the same everywhere if the number of
  lanes were fixed, but it is another order than today's. It would help where one sum is long and stands alone
  (`ReduceMean`, the sum in `Softmax`).
- **Other approximations** of `exp`, `tanh` or `erf` without such a proof, and the processor's approximate reciprocals.

Not-a-number: which not-a-number comes out of two of them depends on the order of the operands, as before. The checks compare
that it is one, not its bits.

## Order of the work

1. Matrix products and convolutions, with copying in stretches. They are most of a large model's work: 9 of the 9 to 20
   times.
2. Element-by-element operators, `Softmax`, and Dyne's functions. They are more than half of the small layer above.

Each step: the SHA-256 of every model's result above stays as it is, on x86-64 at every width and on aarch64; a test
compares each width with the plain loop; every existing check passes unchanged.

Limits of these measurements: small models that fit in the processor's caches, one machine, one thread. The large model
was not run again.

## Results (added after the code)

The same machine, one thread, the shortest of 7 runs, before and after in one session. The machine is shared: single operators
varied by up to a factor of 1.6 between sessions (Gelu before: 97 to 155 ms), the layer by 2 %.

| model | before [ms] | after [ms] | faster | ONNX Runtime [ms] | still slower than it |
|---|---:|---:|---:|---:|---:|
| a transformer layer | 259 | 36.7 | 7.1 | 12.0 | 3.1 |
| 256x512 by a stored 512x2048 | 27.5 | 9.0 | 3.0 | 3.1 | 2.9 |
| 1x512 by a stored 512x2048 | 7.5 | 0.73 | 10 | 0.15 | 4.8 |
| 8 times 256x64 by 64x256 | 4.4 | 2.1 | 2.1 | 0.47 | 4.4 |
| the same through a Transpose | 5.3 | 2.2 | 2.4 | 0.43 | 5.2 |
| first convolution of a picture encoder | 16.5 | 5.6 | 2.9 | 1.1 | 5.2 |
| convolution 3x3 | 14.9 | 6.2 | 2.4 | 1.3 | 4.6 |
| Softmax | 40 | 4.2 | 9.5 | 0.16 | 26 |
| LayerNormalization | 10.0 | 1.1 | 9.3 | 0.06 | 18 |
| Gelu (with Erf) | 155 | 6.3 | 24 | 0.35 | 18 |
| Tanh | 14.9 | 4.4 | 3.4 | 0.18 | 25 |
| Sigmoid | 20.7 | 3.2 | 6.4 | 0.16 | 20 |
| Exp | 21.9 | 3.1 | 7.2 | 0.16 | 19 |
| Sqrt | 8.1 | 2.6 | 3.1 | 0.16 | 17 |
| Add | 9.1 | 2.5 | 3.7 | 0.23 | 11 |
| Mul by a row | 11.2 | 1.6 | 7.2 | 0.15 | 10 |
| Add of a column | 18.1 | 1.9 | 9.7 | 0.15 | 12 |
| ReduceMean | 3.1 | 0.45 | 6.8 | 0.05 | 9 |
| heads and tokens exchanged, and a sum | 2.7 | 0.72 | 3.7 | 0.08 | 9 |
| rows of a stored table | 4.1 | 1.4 | 2.9 | 0.03 | 46 |

**Every operator is still slower than ONNX Runtime's.** A model of one operator also pays for turning the input and the result
into the 64-bit numbers of Dyne's interface, which a large model pays once; the small models overstate what is left.

The table is from before the merge with the work on parts computed in turns (#570). After it, on a busier machine and against the
same build from before: the layer is as fast (40 ms in both), the product through a `Transpose` slower (3.5 against 2.6 ms) and the
3x3 convolution a little (7.7 against 7.0 ms), where the code shared with that work was taken. In exchange weights in memory are no
longer copied, and a part of a split that is computed by itself uses these operators too.

On 2027-01-02, merged with the later work on parts computed apart (#636) and measured once more, without a new run of the build from
before: the layer 38.5 ms, the product through a `Transpose` 3.4 ms (1.6 times faster than the 5.3 ms of the table), the 3x3 convolution
7.2 ms. The bits of all 20 models are still the same, on x86-64 and on aarch64 under qemu.

The program `dyne` grew by 2 % (0.28 MB); the peak memory of `dyne partition` on three of these models did not change.

The bits: the results of all 20 models are the same before and after, on x86-64 and on aarch64 (under qemu, not on a real
aarch64 processor; CI runs macOS on one). CI step 130 pins them. The kernels are tested against plain loops at every width.
`erf` was compared for every 32-bit number from 0 to 8 and every third one from -8 to 0.

Not done:

- The large model was not run again. Its matrix products should gain most; how much is not known, since its weights do not fit
  in any cache and are read from a file.
- Training: the backward pass got the faster products, but its element-by-element operators are as before.
- When all parts of a split are computed in one process to count what is sent, who reads which number is still noted one by one.
- Operators on whole numbers and conditions, `Where`, `Pow`, pooling, and a `Softmax` or mean over another axis than the last.
