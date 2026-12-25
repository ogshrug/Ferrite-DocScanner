# Activation-Memory Planning on the Scanner Models

## Bottom Line Up Front

On the same buffers, Ferrite's planner needs **91% more activation memory than the minimum on
DocAligner and 71% more on UVDoc**. TensorFlow Lite Micro's greedy planner reaches the minimum
on both. This compares where the two planners *place buffers*. It does not compare the two
runtimes: TFLM never runs these models here.

## Results

Bytes, buffers aligned to 64. "Excluded" is what Ferrite does today: the graph input stays in
the caller's buffer. "Included" gives the input a planned lifetime too.

| Model | Graph input | Buffers | Ferrite | TFLM greedy | Lower bound = minimum | Ferrite excess |
|---|---|---|---|---|---|---|
| DocAligner | excluded | 199 | 29,377,536 | 15,351,808 | 15,351,808 | 91.4% |
| DocAligner | included | 200 | 29,639,680 | 15,351,808 | 15,351,808 | 93.1% |
| UVDoc | excluded | 75 | 23,820,288 | 13,898,240 | 13,898,240 | 71.4% |
| UVDoc | included | 76 | 25,210,112 | 15,288,064 | 15,288,064 | 64.9% |

The two rows of a model count different things. With the input excluded, the caller still holds
it: 786,432 bytes for DocAligner, 4,169,472 for UVDoc.

The likely reason for the gap, from reading `fe_plan_memory` (not measured separately): a freed
slot is reused whole. A small tensor in a large slot shrinks that slot for good, and neighbouring
free slots are never merged.

## Reproduce

```sh
python tools/plan_compare.py             # standard library only; about 90 s from a clean checkout
python tools/plan_compare.py --exact     # also solve each set with CP-SAT (pip install ortools)
python tools/plan_compare.py --control   # also run placements built from wrong lifetimes
python tools/plan_compare.py --baseline  # also compare with ONNX Runtime (numpy, onnxruntime)
```

Needs Python 3, cmake, a C compiler and a C++17 compiler (`CXX`, default `g++`), GNU ld or lld,
and network access. It downloads the inputs below, stops if a SHA-256 differs or any check fails,
and writes `build-plan/results.json`.

CI runs `--control` on x86-64 on every push and pull request (`memory-planning` job). It fails if
a check fails, not if a planner's total changes, so the tables here must be updated by hand after
a planner change. `--exact` and `--baseline` stay manual: they need extra packages.

| Part | File |
|---|---|
| Ferrite's planner, unmodified | `planner/memory_planner.c` at `233a02f` |
| Dump of plan and graph, audited runs | `tools/plan_audit.c` |
| TFLM's `GreedyMemoryPlanner`, unmodified | tflite-micro `585369ad71c31e7cebbee836a058d36f05cfa22b`, via `tools/tflm_plan.cc` |
| Checks, bound, comparison | `tools/plan_compare.py` |

## Models

Both come from [FlatDocScanner](https://github.com/ogshrug/FlatDocScanner), commit
`1b0e9d177af99e087983fee4528edb776bcd803b`, `app/src/ferrite/assets/`.

| | DocAligner LCNet-100 | UVDoc |
|---|---|---|
| File | `docaligner_lcnet100.onnx`, 2,364,823 bytes | `uvdoc.onnx`, 15,803,172 bytes |
| SHA-256 | `a4ad56f00ca7171b91a748232193a8adac4e0c34bfa5710a0fddf41ddfac91c4` | `a4d63fcc2ec889e34eb80bb5c8485d8b684ffabae69043e19ade10ca2f391275` |
| Input, output | 1x3x256x256, 1x4x128x128 | 1x3x712x488, 1x2x45x31 |
| Original's SHA-256 | `28527def77a51c74218cece03ab6562cc97645ebfecbea4a763bba423269058c` | `522141b463f18fcf63a8b0a7cdb1c4c268b8ee99722a922b167a3007827438eb` |
| Weights as stored | 1,164,624 float16, 2,794 float32 | 7,887,776 float16, 4,195 float32, 8 int64 |
| Steps after load-time fusion | 199 | 75 |
| Licence of the original | Apache-2.0 | MIT |

- **Precision.** Float16 is storage only. The importer widens weights to float32, and every
  activation is float32. Weights are not part of any number here.
- **Provenance.** The originals are in FlatDocScanner's `v1.2.0` tag (commit
  `592c2090ea44a272485732db22491e19ca68978e`, `app/src/main/assets/`). Running this repository's
  `tools/prepare_model.py --fp16-weights` on them reproduced both files byte for byte
  (onnx 1.24.0, ONNX Runtime 1.32.0). This was a one-off check; `plan_compare.py` does not repeat it.

## Why the bound is the minimum here

The lower bound is the most bytes live at any one step. Matching it proves optimality only under
these assumptions, so each is checked before the claim is made:

| Assumption | How it is checked |
|---|---|
| Sizes and lifetimes are right | Recomputed from the executed graph, without the planner's code; must equal the planner's |
| Nothing is read before it is produced, or produced twice; the output lives to the end | Checked on the same graph |
| Buffers live together never share bytes | Every pair, for both planners' placements |
| Sizes and offsets are multiples of 64, and the total is the highest end | Every buffer |
| The bound itself | Computed two ways, which must agree |

Alignment padding does not raise the bound: it is the same for unpadded sizes. CP-SAT (OR-Tools
9.15), not told the bound, also proved each of the four minimums optimal. As a one-off review
check, the bounds were recomputed from the ONNX files with ONNX's own shape inference, without
`plan_audit`, and matched.

"Minimum" means for **this set of buffers in this execution order**, each buffer at one address
for its whole life. Reordering steps, or letting an operator overwrite its input, could go lower.
Neither is explored.

## What the runs show

Optimality above is a property of the plan and needs no run. The runs answer a different question:
does Ferrite work correctly at these offsets, and which bytes does it touch?

Two runs per placement plus one checked pass, one thread, AVX2 kernels, Release build, fixed noise
as input. Both the planner's offsets and TFLM's were executed *by Ferrite* (input excluded).

| Model | Offsets from | Data reserved | Headers | Arena peak | Data bytes written | Bad reads | Heap calls |
|---|---|---|---|---|---|---|---|
| DocAligner | Ferrite | 29,377,536 | 19,104 | 29,396,640 | 29,377,536 | 0 of 227 | 0 |
| DocAligner | TFLM | 15,351,808 | 19,104 | 15,370,912 | 15,351,808 | 0 of 227 | 0 |
| UVDoc | Ferrite | 23,820,288 | 7,200 | 23,827,488 | 23,820,288 | 0 of 93 | 0 |
| UVDoc | TFLM | 13,898,240 | 7,200 | 13,905,440 | 13,898,240 | 0 of 93 | 0 |

- **Arena peak is not validation.** `fe_plan_apply` reserves the whole region before the first
  kernel runs, so the peak equals data plus headers by construction.
- **Bytes written is a real measurement.** Runs over two fill patterns show which bytes were
  stored to. Every reserved data byte was, and none in the 4 KiB guard after the buffer. That
  shows the plan was used and not overrun, not that so much was needed: the TFLM rows do the same
  work in 52% and 58% of the space.
- **Bad reads test the lifetimes.** For every read of a planned activation, two checks run before
  and after the step. *Reused*: another tensor's output has been given any of its storage. This
  depends on addresses only. *Changed*: its bytes no longer hash to what was produced. Both were
  zero throughout. The caller's input and the weights are outside the arena and are not checked.
- **Outputs match a separate runtime.** At TFLM's offsets, the output differed from ONNX Runtime
  1.32.0 on the original models by at most 4.2e-7 (DocAligner) and 1.8e-6 (UVDoc), and was
  bit-identical to Ferrite's at its own offsets (`--baseline`).

**The checks can fail** (`--control`). Ending one DocAligner buffer's life a step early, 24 times,
made 7 placements overlap:

| Check | Overlaps flagged | False alarms |
|---|---|---|
| Storage reused | 7 of 7 | 0 of 17 |
| Bytes changed | 6 of 7 | 0 of 17 |
| Output differs | 1 of 7 | 0 of 17 |

The one that changed no bytes is a Relu (`Relu_210`) writing over its own input. That input is a
sum of Relu outputs with positive weights, so it is never negative and the Relu stores back what
it read. The overlap is harmless on any input, but the hash check alone could not have known: it
depends on the data. The storage check does not, which is why it is there. Identical output is the
weakest evidence of the three.

## Limits

- **Two models, one input each.** Nothing here generalises to other networks.
- **Two runs show repeatability, not a distribution.** Byte counts were identical in both, and
  between Windows and Linux (both GCC 15.2, x86-64 with AVX2). No latency was measured.
  NEON and multi-threaded runs were not audited.
- **Zero heap calls holds for AVX2 only.** The scalar build gave the same plan but made 2 heap
  calls per DocAligner run and 44 per UVDoc run, for im2col scratch the planner does not cover.
  Their size was not measured.
- **Stack use is not measured**, nor are allocations inside the C library.
- **TFLM's numbers are placement only.** A real TFLM arena also holds kernel scratch, tensor and
  operator structures, at 16-byte alignment, and TFLM would need these models converted.
- **"Included" is planned, not run.** Ferrite has no such mode. Its unmodified planner is given
  the graph with an INPUT node in front.
