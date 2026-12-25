# Ferrite

[![CI](https://github.com/AaravGupta17/Ferrite/actions/workflows/ci.yml/badge.svg)](https://github.com/AaravGupta17/Ferrite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Website](https://img.shields.io/badge/site-ferrite--c11.github.io-a51c30)](https://ferrite-c11.github.io/FerriteWebsite/)

> **This is Ferrite-DocScanner**, a fork of [Ferrite](https://github.com/AaravGupta17/Ferrite)
> extended to run the two models in [FlatDocScanner](https://github.com/ogshrug/FlatDocScanner):
> DocAligner LCNet-100 (page corners) and UVDoc (curved-page flattening). Both load and
> match ONNX Runtime. The fork also adds a NEON backend for 64-bit ARM and optional
> multithreading; see [What the fork adds](#what-the-fork-adds) below.

**A neural-network inference runtime in 222 KB of C11, with zero dependencies.**

It parses ONNX protobufs with its own wire parser, plans activation memory with its
own lifetime-aware allocator, and runs hand-written kernels. No BLAS. No protobuf
library. No SIMD wrapper. Nothing but libc.

|  | Ferrite | ONNX Runtime |
|---|---|---|
| Binary | **222 KB** stripped | 18.4 MB (`onnxruntime.dll`) |
| Dependencies | **none** | many |
| MNIST accuracy | **97.52%** (9752/10000) | same model, same weights |
| Latency, 1 thread | 2.42 ms | 1.06 ms |
| Agreement | `max_abs ≈ 1e-8`, 3 of 7 models **bit-exact** | reference |

**83× smaller. 2.3× slower. Numerically identical.** Those numbers are measured, not
estimated, and every one of them has a command below that reproduces it.

---

## See it work

```sh
cmake -S . -B build -G Ninja
cmake --build build --target demo_mnist
./build/demo_mnist
```

```
                        ++@@##..
                      ..@@@@@@==
                    ..##@@@@@@==
                  ==##@@@@@@@@**==::
                  @@@@@@@@@@@@@@@@%%::
                **@@@@@@@@@@%%%%@@@@@@
              ::%%@@@@@@@@++--::++@@@@==
            ..%%@@@@@@%%++      ..%%@@@@==
            ..@@@@@@##..          ==@@@@@@..
            ..@@@@##..            ..##@@@@..

    Ferrite says: 0   (100.0% confident)   truth: 0  OK
    0.286 ms

---------------------------------------------
  10/10 correct on the embedded samples
  0.286 ms/inference (mean of 10)

  model load    0.6 ms
  weights       398 KB
  activations   1.5 KB peak
  dependencies  none
```

That model was trained in PyTorch, exported to ONNX, and is executed here by C code
that shares nothing with PyTorch or ONNX Runtime. **1.5 KB of activation memory** for
the whole forward pass.

Reproduce it end to end — train, export, run, and score the full test set:

```sh
pip install torch                    # torchvision not required
python tools/train_mnist.py          # trains, reports 97.52%, writes tests/mnist.onnx
cmake --build build --target mnist_eval
./build/mnist_eval tests/mnist.onnx build/mnist-data/test_images.bin build/mnist-data/test_labels.bin
```

```
Ferrite MNIST accuracy: 97.52% (9752/10000)
  0.303 ms/image over the full test set
  3300 images/s single-threaded
  activations 1.5 KB peak
```

Ferrite's accuracy matches PyTorch's to the image. That is the claim, and it is
Ferrite's own measurement over all 10,000 test images — not a number copied from the
training script.

---

## Build and test

```sh
cmake -S . -B build -G Ninja                  # GCC or Clang; C11
cmake --build build                           # 18 test binaries
ctest --test-dir build --output-on-failure    # 19 entries
```

Default flags are `-Wall -Wextra -fsanitize=address,undefined`. Sanitizer availability
is probed, and a dedicated CI leg fails the build if they are ever silently dropped.

> **Windows/MinGW:** binaries land as `*.exe` in `build/` and copy
> `libwinpthread-1.dll` beside themselves. Run through CTest or from `build/`.

---

## How it works

An `.onnx` file goes in; a flat array of kernel calls comes out.

1. **Parse** — a hand-rolled protobuf wire reader builds the graph. Unsupported ops
   fail loudly; a truncated or over-rank tensor is refused, never quietly reshaped.
2. **Optimize** — shape inference → simplify → constant-fold → Conv+BN fusion → CSE →
   dead-code elimination.
3. **Plan** — lifetime analysis assigns every activation an offset into one buffer.
   AcousticLeakNet's 32 MB of weights run in **896 KB** of activations, 22% below a
   naive allocation.
4. **Execute** — every node is resolved to a kernel pointer once. A same-shape rerun
   does *zero* re-analysis: no dispatch switch, no re-planning, just a walk down a
   flat array.

| Layer | Contents |
|---|---|
| `core/` | strided tensors, arena allocator, serialization, FP16/BF16, platform seam |
| `graph/` | computation-graph IR, tensor registry, Kahn topological sort |
| `ops/` | matmul/linear, elementwise, activations, GEMM, conv1d/conv2d (im2col), norms, pooling, attention |
| `simd/` | AVX2 tiled matmul + elementwise behind runtime CPUID, scalar fallback |
| `planner/` | tensor-lifetime analysis + greedy buffer reuse |
| `optim/` | shape inference, folding, fusion, CSE, DCE |
| `runtime/` | the engine and its static execution plan |
| `importer/` | the ONNX protobuf parser |
| `quantization/` | symmetric INT8/INT16, per-tensor and per-channel, dynamic and static |
| `compiler/`, `parallel/` | linear IR; thread pool + row-parallel GEMM (both opt-in) |

Dependencies point downward only.

---

## Correctness

Being small is worthless if the numbers are wrong. Ferrite is checked against ONNX
Runtime on every push:

```sh
pip install onnxruntime onnx numpy
python tools/golden_gen.py
python tools/golden_compare.py --run-model build/run_model
```

Seven models — MLP, mini-CNN, Conv+BN fusion, LayerNorm MLP, MNIST, and a real 32 MB
1D-CNN — run through both runtimes with identical seeded input. Worst observed
disagreement is `max_abs ≈ 1e-8`; three models are **bit-exact**.

Also guarding the code: mandatory ASan/UBSan, libFuzzer against the ONNX parser with a
persistent corpus, a coverage floor, and a perf gate diffing against a per-CPU
baseline.

---

## Performance, honestly

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DFERRITE_SANITIZE=OFF
cmake --build build-release --target bench_model
./build-release/bench_model
python tools/bench_onnxruntime.py     # the same model, same input, same timing
```

On AcousticLeakNet (AMD Ryzen 5 5600, single-threaded):

| | Ferrite | ONNX Runtime |
|---|---|---|
| Latency | 2.42 ms | **1.06 ms** |
| Binary | **222 KB** | 18.4 MB |

**ONNX Runtime is faster, and that is the expected result** — it is a mature runtime
with years of kernel tuning behind it. Ferrite's claim is that you can get within
~2.3× of it, numerically identical, in 1/83rd the binary and with no dependencies at
all.

Where the hand-written SIMD does pay off, against Ferrite's own scalar reference:

| Kernel | naive | AVX2 | ratio |
|---|---|---|---|
| MatMul 256³ | 6.92 ms | 1.45 ms | **4.78×** |
| Elementwise add, 1M floats | 0.75 ms | 0.19 ms | **3.92×** |
| GEMM base vs scalar transB | 22.09 ms | 1.41 ms | **15.65×** |

And where it does not: on the `[1 × 65536 × 128]` GEMV in AcousticLeakNet, the tiled
AVX2 kernel is **0.4×** — *slower* than scalar, because a single output row gives the
packing cost nothing to amortize against. The dispatcher routes `M == 1` to scalar for
exactly this reason. Full numbers and methodology: [`docs/benchmarks.md`](docs/benchmarks.md).

---

## It runs on hardware you have lying around

- **Raspberry Pi Zero W** — ARMv6 hard-float cross build; the full test suite runs
  under QEMU in CI. See [`docs/pi-zero-w-port.md`](docs/pi-zero-w-port.md).
- **ESP32** — an ESP-IDF component compiling the *device runtime* only: scalar kernels,
  planner, engine, quantization. The ONNX parser is compiled out; models are loaded
  from a pre-compiled FEMD artifact. Compile-gated in CI.
  See [`docs/esp32-port.md`](docs/esp32-port.md).

---

## Honest limitations

- **ONNX Runtime is ~2.3× faster.** Ferrite trades speed for size and simplicity.
- The ONNX surface is the 20+ mapped ops. Anything else fails loudly with
  `FE_ERR_SHAPE` — never silently.
- AVX2 only. No NEON, no AVX-512. NEON waits for a Pi Zero 2 W+ target.
- Capacities are fixed but configurable: 512 nodes / 1024 tensors / 8 dims by default,
  raised with `-DFE_MAX_NODES=`, `-DFE_MAX_TENSORS=`, `-DFERRITE_MAX_DIMS=`. Exceeding
  one is a loud load-time error naming the knob, never a truncated shape.
- The engine hot path is deliberately single-threaded. The thread pool and the linear
  IR compiler exist and are tested, but are opt-in.
- Calibration collects raw `max(|x|)` activation ranges; percentile smoothing is not
  built.
- ESP32 hardware validation is a documented manual step; CI is a compile gate.

---

## What the fork adds

Everything below keeps Ferrite's rules: libc only, kernels that don't allocate (the
im2col scratch excepted, as before), and loud failure on anything unsupported.

**Operators**

- `Conv` with `group` and `dilations`. Depthwise convolutions (`group == C_in`) run a
  direct kernel with no scratch buffer; 1x1 stride-1 convolutions skip im2col and go
  straight to GEMM. Asymmetric padding and `auto_pad` are refused.
- `MaxPool` / `AveragePool` with symmetric `pads` (previously ignored with a warning).
- `Concat`, `Resize` (linear with half_pixel / align_corners / asymmetric, and nearest
  with asymmetric), `Clip`, `PRelu`, `Pad` (constant / reflect / edge, on H and W), and
  `GlobalAveragePool` (also reached as `ReduceMean` over axes 2 and 3).
- `Add`, `Sub`, `Mul`, `Div` broadcast with NumPy rules.

**Importer**

- INT32 / INT64 initializers (shapes, pads, axes) and scalars load, converted to float32.
- `Resize`, `Pad` and `Clip` read their sizes, pads and bounds from constant inputs,
  and an omitted optional input (an empty name) no longer shifts the ones after it.

**Fixes to existing behaviour**

- ONNX `Add` of two same-shaped tensors ran as a bias add over the last dimension,
  which gives wrong results; it is now an element-wise add.
- `float_data` was read from TensorProto field 7, which is `int64_data`; it is field 4.
  Fixed32 values in field 7 still load, so files written against the old reading keep
  working.
- A node with more than 8 inputs silently dropped the extras; it is now refused.
- The FEMD artifact writer refuses nodes whose new attributes it has no field for,
  rather than dropping them.

**Faster GEMM, on x86 and ARM**

The old AVX2 kernel kept a 64-row tile of accumulators "in registers"; AVX2 has 16, so
most lived in memory and every FMA also paid a load and a store. GEMM is now a 6x16
register-blocked micro-kernel over packed 16-column panels of B, with the blocking loop
shared between two backends (`simd/gemm_driver.h`):

- **AVX2** (`simd/matmul_avx2.c`): 12 ymm accumulators.
- **NEON** (`simd/matmul_neon.c`, new): 24 q-register accumulators on AArch64, plus NEON
  add, multiply and ReLU. NEON is part of the 64-bit ARM base architecture, so there is
  no run-time check; CMake picks the backend from the target (AVX2 on x86-64, NEON on
  AArch64). 32-bit ARM and the Pi Zero keep the scalar backend.

Measured on an AMD Ryzen 5 5600, single-threaded, same machine before and after:

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DFERRITE_SANITIZE=OFF
cmake --build build-release --target bench_avx2 bench_model
./build-release/bench_avx2 && ./build-release/bench_model
```

| | before | after |
|---|---|---|
| MatMul 256x256x256 | 1.23 ms (27 GFLOPS) | 0.34 ms (100 GFLOPS) |
| AcousticLeakNet inference | 2.67 ms | 2.32 ms |

**Threads, off by default**

`fe_set_num_threads(n)` (`ops/threads.c`) starts a small worker pool; until it is called
everything stays on the calling thread, as before. GEMM splits its output columns across
the pool, convolutions split im2col and depthwise work by channel, and resize and pooling
split by channel plane. Each element is computed the same way whichever thread computes
it, so results are bit-identical at every thread count (`test_threads_are_bit_identical`).
Two callers on different threads don't share the pool; the second simply runs serially.
Builds without threads (`FERRITE_NO_PARALLEL`, as on ESP32) get a plain loop.

**Convolution without im2col**

On a vector backend a convolution never builds its im2col matrix. The GEMM driver asks a
packing callback for one 16-column panel of B at a time, and the convolution fills it
straight from the input image (`conv_pack` in `ops/conv2d.c`); the driver blocks N in
128-column chunks so each block of the output stays in cache while K is walked. For
UVDoc's dilated 5x5 layers the stored matrix would have been close to 300 MB. Scalar
builds keep the im2col path.

**Other speed-ups**

- Conv followed by Relu is fused at load time into a conv that clamps as it writes
  (`fe_pass_fuse_conv_relu`): one fewer full pass over memory per pair, and 49 fewer
  nodes in DocAligner, 28 in UVDoc.
- Resize works plane by plane in memory order instead of visiting every channel for each
  output pixel; pooling skips bounds checks for windows inside the image.

**The scanner's models**

`tools/prepare_model.py` rewrites a model into what Ferrite loads, without changing what
it computes (it checks this against the original before writing): ONNX Runtime's basic
optimisation folds constants and Conv+BatchNorm, and DocAligner's weighted sums
(`Unsqueeze` + `Concat` + `Einsum`) become `Mul` and `Add`. `tools/vision_compare.py`
then runs a model in Ferrite and in ONNX Runtime on the same synthetic photo:

```sh
python tools/prepare_model.py docaligner_lcnet100.onnx prep/docaligner_lcnet100.onnx
python tools/prepare_model.py uvdoc.onnx prep/uvdoc.onnx
cmake --build build-release --target run_vision
python tools/vision_compare.py --run-vision build-release/run_vision --threads 1 prep/*.onnx
python tools/vision_compare.py --run-vision build-release/run_vision --threads 6 prep/*.onnx
FERRITE_PROFILE=1 build-release/run_vision ...   # time per operator type
```

Ryzen 5 5600, both runtimes given the same number of threads:

| Model | Max difference from ONNX Runtime | Ferrite, 1 thread | ONNX Runtime 1.30, 1 thread | Ferrite, 6 threads | ONNX Runtime, 6 threads |
|---|---|---|---|---|---|
| DocAligner LCNet-100, 256x256 | 5.5e-6 | 51 ms | 26 ms | 17 ms | 7 ms |
| UVDoc, 712x488 | 1.9e-6 | 505 ms | 326 ms | 117 ms | 94 ms |

On GitHub's arm64 runner (NEON), from the `scanner models vs ONNX Runtime (arm64)` CI job:

| Model | Max difference | Ferrite, 1 thread | ONNX Runtime, 1 thread | Ferrite, 4 threads | ONNX Runtime, 4 threads |
|---|---|---|---|---|---|
| DocAligner LCNet-100 | 4.6e-6 | 78 ms | 50 ms | 29 ms | 16 ms |
| UVDoc | 1.8e-6 | 1052 ms | 843 ms | 284 ms | 211 ms |

At the start of this work Ferrite could not load either model, and with the first
operators in place it took 90 ms and 1464 ms single-threaded. It is still 1.3 to 2 times
slower than ONNX Runtime single-threaded, and 1.2 to 2.4 times with threads. CI runs the same comparison on x86-64 and on a native arm64
runner (NEON), and the full test suite on arm64 under ASan/UBSan.

**In the app**

FlatDocScanner's `ferrite` build runs both models on this runtime (it is a submodule there,
built with the NDK; see `app/src/ferrite/cpp`). Two additions serve it:
`fe_onnx_load_buffer` loads a model already in memory (an APK asset), and
`fe_runtime_required_bytes` reports the activation buffer an input needs, so the app
allocates exactly that (DocAligner 28 MB, UVDoc 23 MB). `prepare_model.py --fp16-weights`
stores every weight that float16 holds exactly as float16, which the importer widens on
load: the app's model files stay at 2.4 MB and 15.8 MB with no change to the results.

`tests/test_vision.c` checks every new kernel against a direct reference, the vector
GEMM against the scalar one at ragged sizes, fused Conv+Relu against Conv then Relu, and
thread-count independence.

---

## Where to start reading

- [`docs/guide.md`](docs/guide.md) — how every subsystem works and connects
- [`docs/deep-dive.md`](docs/deep-dive.md) — long-form internals, down to byte layouts
- [`docs/memory-planning.md`](docs/memory-planning.md) — the memory planner against TFLM's and the
  exact minimum, on the scanner's two models
- [`tests/test_engine.c`](tests/test_engine.c) — the best end-to-end example
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — build, test, and commit conventions
- [ferrite-c11.github.io/FerriteWebsite](https://ferrite-c11.github.io/FerriteWebsite/) — the same
  material as a page, if you would rather scroll than read source

## License

MIT — see [LICENSE](LICENSE).
