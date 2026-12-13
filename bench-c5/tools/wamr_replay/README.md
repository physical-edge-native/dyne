# wamr_replay: compare WAMR's execution modes on a PC

`wamr_replay.c` replays bench-c5's recordings, and mlp-actor batches, through WAMR's embedding API on a PC. It checks
the result CRCs and prints the time per step or per inference. Build it once against each WAMR library (classic
interpreter, fast interpreter, and later ahead-of-time). The ratios between modes then show what each mode would
give the devices, before anything is flashed (issue #299).

PC times are not ESP32 times. Only the ratios between modes are meant to carry over, and even that is unverified on
Xtensa until the hardware day measures `bench-c5 -Mode fast`.

## Build (Linux)

```
git clone --depth 1 --branch WAMR-2.4.6 https://github.com/bytecodealliance/wasm-micro-runtime wamr
for m in classic fast; do
  F=$([ $m = fast ] && echo 1 || echo 0)
  cmake -S wamr/product-mini/platforms/linux -B build-$m -DCMAKE_BUILD_TYPE=Release \
    -DWAMR_BUILD_INTERP=1 -DWAMR_BUILD_FAST_INTERP=$F -DWAMR_BUILD_AOT=0 -DWAMR_BUILD_JIT=0 \
    -DWAMR_BUILD_LIBC_WASI=0 -DWAMR_BUILD_LIBC_BUILTIN=1 -DWAMR_BUILD_REF_TYPES=1
  make -C build-$m -j iwasm
  gcc -O2 -Iwamr/core/iwasm/include bench-c5/tools/wamr_replay/wamr_replay.c build-$m/libiwasm.a \
    -lm -lpthread -ldl -o replay-$m
done
```

## Ahead-of-time (issue #301)

`wamrc` builds against the distribution's LLVM: on Ubuntu, `apt-get install llvm-18-dev zlib1g-dev libzstd-dev`.

```
cmake -S wamr/wamr-compiler -B build-wamrc -DCMAKE_BUILD_TYPE=Release \
  -DWAMR_BUILD_WITH_CUSTOM_LLVM=1 -DLLVM_DIR=/usr/lib/llvm-18/lib/cmake/llvm
make -C build-wamrc -j
cmake -S wamr/product-mini/platforms/linux -B build-aot -DCMAKE_BUILD_TYPE=Release \
  -DWAMR_BUILD_INTERP=0 -DWAMR_BUILD_AOT=1 -DWAMR_BUILD_JIT=0 -DWAMR_BUILD_LIBC_WASI=0 -DWAMR_BUILD_LIBC_BUILTIN=1
make -C build-aot -j iwasm
gcc -O2 -Iwamr/core/iwasm/include bench-c5/tools/wamr_replay/wamr_replay.c build-aot/libiwasm.a -lm -lpthread -ldl \
  -o replay-aot
build-wamrc/wamrc --opt-level=3 -o wave.aot <solver.wasm>      # then: replay-aot wave.aot <record.rec>
```

- **Version.** The `.aot` format depends on WAMR's version (format 4 in 2.4.0, 5 in 2.4.6). A device only loads
  files made by the same version as its runtime.
- **Xtensa.** With Ubuntu's LLVM 18, `wamrc --target=xtensa` crashes.
- **RISC-V.** `--target=riscv32 --target-abi=ilp32 --cpu=generic-rv32 --cpu-features=+m,+a,+c` works.

## Run

```
replay-classic <solver.wasm> <record.rec> [repeats]
replay-fast    --mlp bench-c5/assets/mlp_actor_full.wasm bench-c5/assets/erg_leg_f64.dynm 8 [repeats]
```

- **Recordings.** Make them with `dyne-sim2d --dump-node <i> --dump-file <path>`, using the arguments in
  `bench-c5/tools/interp_bench.py`.
- **2D output.** A 2D line ends with `match=1` when the CRCs equal the recording's.
- **mlp output.** An mlp line prints `crc=`, which must equal `bench-c5/expected.txt`.
- **Timing.** The best of `repeats` runs is reported.

*Written by an AI assistant (Claude Code).*
