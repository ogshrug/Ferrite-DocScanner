#!/usr/bin/env python3
"""Compares Ferrite's activation-memory planner with TFLM's and with the exact minimum.

    python tools/plan_compare.py [--work build-plan] [--exact] [--control] [--baseline]

From a clean checkout: downloads the two scanner models and TFLM's planner source at pinned
commits (checked by SHA-256), builds tools/plan_audit.c and tools/tflm_plan.cc, places the
same buffers with both planners, and checks everything it reports. Writes
<work>/results.json and prints a summary; exits non-zero if any check fails.

The lower bound is the most bytes live at any one step. It holds for every placement of a
fixed set of buffers in a fixed execution order, each buffer staying at one address for its
whole lifetime. A valid placement that reaches it is therefore a smallest one. Before it is
used that way, sizes and lifetimes are recomputed here from the executed graph, and the
placement is checked pair by pair.

Only the standard library is needed, plus cmake, a C compiler and a C++17 compiler (CXX,
default g++). Three optional checks:

  --exact     solve every set with OR-Tools CP-SAT, without giving it the bound (ortools)
  --control   shorten 24 lifetimes on purpose and require the run-time read check to flag
              exactly the placements that really overlap
  --baseline  compare the output of the run at TFLM's offsets with ONNX Runtime on the
              original, unprepared model (numpy, onnxruntime)

Results and caveats: docs/memory-planning.md.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ALIGN = 64
EXE = ".exe" if os.name == "nt" else ""

MODEL_COMMIT = "1b0e9d177af99e087983fee4528edb776bcd803b"
MODEL_URL = ("https://raw.githubusercontent.com/ogshrug/FlatDocScanner/"
             f"{MODEL_COMMIT}/app/src/ferrite/assets/")
MODELS = {
    "docaligner_lcnet100": "a4ad56f00ca7171b91a748232193a8adac4e0c34bfa5710a0fddf41ddfac91c4",
    "uvdoc": "a4d63fcc2ec889e34eb80bb5c8485d8b684ffabae69043e19ade10ca2f391275",
}

# The same models before prepare_model.py: FlatDocScanner's v1.2.0 tag. For --baseline.
ORIGINAL_URL = ("https://raw.githubusercontent.com/ogshrug/FlatDocScanner/"
                "592c2090ea44a272485732db22491e19ca68978e/app/src/main/assets/")
ORIGINALS = {
    "docaligner_lcnet100": "28527def77a51c74218cece03ab6562cc97645ebfecbea4a763bba423269058c",
    "uvdoc": "522141b463f18fcf63a8b0a7cdb1c4c268b8ee99722a922b167a3007827438eb",
}
BASELINE_ATOL = 1e-4

TFLM_COMMIT = "585369ad71c31e7cebbee836a058d36f05cfa22b"
TFLM_URL = f"https://raw.githubusercontent.com/tensorflow/tflite-micro/{TFLM_COMMIT}/"
TFLM = {
    "tensorflow/compiler/mlir/lite/core/c/tflite_types.h":
        "af1f579621406bdc5d98caea5c4e35bc798b5f248c150b561aa656d951be0d9f",
    "tensorflow/lite/c/common.h":
        "d4f74e60f635753bf5dc8ea1200cc5b2a196c8b6004372b2106a4a3f518d18ac",
    "tensorflow/lite/core/c/c_api_types.h":
        "07b114901685808313247f84c5d37e6b29c95fb6ff5b2a8a950eb564844c45b0",
    "tensorflow/lite/core/c/common.h":
        "c3b754ad7599bd309ed5b88e5bf7c640e88f754d0664cdf722fd03fcd54a723a",
    "tensorflow/lite/micro/compatibility.h":
        "2c92f42f6ebe307eb64d6763ccf7fb3027456474f58bc9d135038c26888fb779",
    "tensorflow/lite/micro/debug_log.cc":
        "6ba2aa86d98ba5a39f416685ff34dd76ad25933142bd126c04165140f290b2bb",
    "tensorflow/lite/micro/debug_log.h":
        "59276961c65a64bc18ab5b1e7fdfcc28726ea75605d7eb067ce6fbf7d8e50566",
    "tensorflow/lite/micro/memory_planner/greedy_memory_planner.cc":
        "b38b674d807cde7837b907b9fe3b87e3904396373de3df0f8c290f807da21553",
    "tensorflow/lite/micro/memory_planner/greedy_memory_planner.h":
        "f2ec00aaed7d100680de44547ac1c3f020647658cbb2b909e54a272905428533",
    "tensorflow/lite/micro/memory_planner/micro_memory_planner.h":
        "af02aff633f44ceffe902c8eedf9222571075cb988a02de18603cb37928ecb45",
    "tensorflow/lite/micro/micro_log.cc":
        "9fd5a69c07777ec6256f0fcb43f4dca984538c5ebf95d6533f62e3c538d43743",
    "tensorflow/lite/micro/micro_log.h":
        "a6c3720f1242555d62db00d745f94c2b73dfdffa8e5ce1e9f13a8dd14df21c00",
}


def need(ok, what):
    if not ok:
        raise SystemExit(f"plan_compare: CHECK FAILED: {what}")


def run(cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"plan_compare: {cmd[0]} failed ({r.returncode})\n{r.stdout}{r.stderr}")
    return r.stdout


# ---- pinned inputs and builds ----

def fetch(url, sha256, dst):
    if not dst.exists() or hashlib.sha256(dst.read_bytes()).hexdigest() != sha256:
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                break
            except OSError as e:                        # includes HTTP errors and time-outs
                if attempt == 3:
                    raise SystemExit(f"plan_compare: cannot download {url}: {e}")
                time.sleep(2 ** attempt)
        need(hashlib.sha256(data).hexdigest() == sha256, f"SHA-256 of {url}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    return dst


def build_audit(work):
    tree = work / "ferrite"
    ninja = ["-G", "Ninja"] if shutil.which("ninja") else []
    run(["cmake", "-S", REPO, "-B", tree, *ninja, "-DCMAKE_BUILD_TYPE=Release",
         "-DFERRITE_SANITIZE=OFF"])
    run(["cmake", "--build", tree, "--target", "plan_audit", "-j", "3"])
    return tree / f"plan_audit{EXE}"


def build_tflm(work):
    src = work / "tflm"
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda f: fetch(TFLM_URL + f[0], f[1], src / f[0]), TFLM.items()))
        cxx = [os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-DTF_LITE_STATIC_MEMORY",
               f"-I{src}"]
        units = [REPO / "tools/tflm_plan.cc", *[src / p for p in TFLM if p.endswith(".cc")]]
        objs = [work / f"{u.stem}.o" for u in units]
        list(pool.map(lambda u, o: run([*cxx, "-c", u, "-o", o]), units, objs))
    planner = work / f"tflm_plan{EXE}"
    run([cxx[0], *objs, "-o", planner])
    return planner


# ---- independent checks: none of this uses either planner's code ----

def align_up(n):
    return -(-n // ALIGN) * ALIGN


def derive_buffers(report, with_input):
    """{tensor: (bytes, first, last)} from the executed graph alone."""
    produced, touched = {}, {}
    shift = 1 if with_input else 0
    if with_input:
        produced[report["input"]] = 0
        touched[report["input"]] = [0]
    for step, node in enumerate(report["steps"], shift):
        for t in node["in"]:
            if t in produced:
                touched[t].append(step)
            else:
                need(report["tensors"][t]["weight"] or (t == report["input"] and not with_input),
                     f"tensor {t} is read at step {step} before anything produces it")
        for t in node["out"]:
            need(t not in produced and not report["tensors"][t]["weight"],
                 f"tensor {t} is produced twice")
            produced[t] = step
            touched[t] = [step]
    out = {}
    for t, steps in touched.items():
        e = report["tensors"][t]
        out[t] = (e["elem_bytes"] * math.prod(e["shape"]), min(steps), max(steps))
    need(out[report["output"]][2] == len(report["steps"]) - 1 + shift,
         "the graph output is live to the last step (it is copied out after it)")
    return out


def lower_bound(bufs):
    """(bytes, step): the most bytes live at one step, computed two ways."""
    steps = range(max(l for _, _, l in bufs) + 1)
    live = [sum(s for s, f, l in bufs if f <= t <= l) for t in steps]
    delta = [0] * (len(steps) + 1)
    for s, f, l in bufs:
        delta[f] += s
        delta[l + 1] -= s
    total = best = 0
    for d in delta:
        total += d
        best = max(best, total)
    need(best == max(live), "the two lower-bound computations agree")
    return best, live.index(best)


def placement_error(bufs, offsets, total):
    """None if the placement is valid and needs exactly `total` bytes, else why not."""
    if len(bufs) != len(offsets):
        return "wrong number of offsets"
    for (s, f, l), o in zip(bufs, offsets):
        if s <= 0 or s % ALIGN or o < 0 or o % ALIGN or f > l:
            return "bad size, offset or lifetime"
    for i, (si, fi, li) in enumerate(bufs):
        for j in range(i):
            sj, fj, lj = bufs[j]
            if fi <= lj and fj <= li and offsets[i] < offsets[j] + sj \
                    and offsets[j] < offsets[i] + si:
                return f"buffers {j} and {i} are live together and overlap"
    if max(o + s for (s, _, _), o in zip(bufs, offsets)) != total:
        return "the stated total is not the highest end"
    return None


def self_test():
    """The checks must reject what they exist to reject."""
    bufs = [(64, 0, 1), (128, 1, 2), (64, 2, 3)]
    need(lower_bound(bufs) == (192, 1), "self-test: lower bound")
    need(placement_error(bufs, [128, 0, 128], 192) is None, "self-test: valid placement")
    for offsets, total in (([64, 0, 128], 192),     # 0 and 1 overlap at step 1 only
                           ([128, 0, 130], 194), ([128, 0, 128], 256), ([128, 0], 192)):
        need(placement_error(bufs, offsets, total), f"self-test: {offsets} must be rejected")


# ---- placements ----

def tflm_place(planner, bufs):
    text = "".join(f"{s} {f} {l}\n" for s, f, l in bufs)
    out = [int(v) for v in run([planner], input=text).split()]
    return out[0], out[1:]


def solve_exact(bufs, limit, seconds=60):
    """Smallest arena by CP-SAT. It is told an achievable size, never the lower bound."""
    from ortools.sat.python import cp_model
    m = cp_model.CpModel()
    top = m.new_int_var(0, limit // ALIGN, "top")
    space, time, xs = [], [], []
    for i, (s, f, l) in enumerate(bufs):
        x = m.new_int_var(0, (limit - s) // ALIGN, f"x{i}")
        xs.append(x)
        space.append(m.new_fixed_size_interval_var(x, s // ALIGN, f"s{i}"))
        time.append(m.new_fixed_size_interval_var(f, l - f + 1, f"t{i}"))
        m.add(top >= x + s // ALIGN)
    m.add_no_overlap_2d(space, time)
    m.add_cumulative(time, [s // ALIGN for s, _, _ in bufs], top)
    m.minimize(top)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 4
    status = solver.status_name(solver.solve(m))
    if status != "OPTIMAL":
        return {"status": status}
    total = solver.value(top) * ALIGN
    need(placement_error(bufs, [solver.value(x) * ALIGN for x in xs], total) is None,
         "the solver's placement is valid")
    return {"status": status, "total": total}


# ---- per model ----

def varint(b, i):
    """(value, next index) of the protobuf varint at b[i]."""
    v = shift = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 127) << shift
        shift += 7
        if c < 128:
            return v, i


def proto_fields(b):
    """(field number, value) for each field of a protobuf message."""
    i = 0
    while i < len(b):
        key, i = varint(b, i)
        if key & 7 == 0:
            v, i = varint(b, i)
        else:
            n = {1: 8, 5: 4}.get(key & 7)
            if n is None:
                n, i = varint(b, i)
            v = b[i:i + n]
            i += n
        yield key >> 3, v


def weight_types(path):
    """Elements stored per initializer data type, read from the ONNX file itself."""
    counts = {}
    for num, graph in proto_fields(memoryview(path.read_bytes())):
        if num != 7:                                    # ModelProto.graph
            continue
        for num, tensor in proto_fields(graph):
            if num != 5:                                # GraphProto.initializer
                continue
            dtype, elems = None, 1
            for num, v in proto_fields(tensor):
                if num == 2:                            # TensorProto.data_type
                    dtype = v
                elif num == 1 and isinstance(v, int):   # TensorProto.dims
                    elems *= v
                elif num == 1:                          # the same, packed
                    i = 0
                    while i < len(v):
                        d, i = varint(v, i)
                        elems *= d
            kind = {1: "float32", 7: "int64", 10: "float16"}.get(dtype, str(dtype))
            counts[kind] = counts.get(kind, 0) + elems
    return counts


def compare(name, model, audit, planner, work, exact):
    report_path = work / f"{name}.json"
    placement = work / f"{name}.placement.txt"
    run([audit, model, report_path])
    report = json.loads(report_path.read_text())
    need(report["align"] == ALIGN, "the build aligns buffers to 64 bytes")

    row = {"model": name, "steps": len(report["steps"]),
           "input": report["tensors"][report["input"]]["shape"],
           "output": report["tensors"][report["output"]]["shape"],
           "input_bytes": report["input_bytes"], "output_bytes": report["output_bytes"],
           "weight_elements": weight_types(model), "sets": {}}
    for key in ("excluded", "included"):
        planned = report["sets"][key]
        derived = derive_buffers(report, key == "included")
        need(all(report["tensors"][t]["float32"] for t in derived), "activations are float32")
        need(derived == {b["tensor"]: (b["bytes"], b["first"], b["last"])
                         for b in planned["buffers"]} and len(derived) == len(planned["buffers"]),
             f"{name}/{key}: the planner's sizes and lifetimes match the executed graph")

        raw = [(b["bytes"], b["first"], b["last"]) for b in planned["buffers"]]
        bufs = [(align_up(s), f, l) for s, f, l in raw]
        offsets = [b["offset"] for b in planned["buffers"]]
        err = placement_error(bufs, offsets, planned["total"])
        need(err is None, f"{name}/{key}: Ferrite's placement: {err}")
        tflm, tflm_offsets = tflm_place(planner, bufs)
        err = placement_error(bufs, tflm_offsets, tflm)
        need(err is None, f"{name}/{key}: TFLM's placement: {err}")

        bound, step = lower_bound(bufs)
        names = ["INPUT"] * (key == "included") + [n["node"] for n in report["steps"]]
        best = min(planned["total"], tflm)
        need(best >= bound, "no valid placement is below the bound")
        res = {"buffers": len(bufs), "sum_of_sizes": sum(s for s, _, _ in bufs),
               "ferrite": planned["total"], "tflm": tflm, "lower_bound": bound,
               "lower_bound_unaligned": lower_bound(raw)[0],
               "bound_step": step,
               "bound_node": names[step],
               "minimum": bound if best == bound else None}
        if exact or best != bound:
            try:
                res["cp_sat"] = solve_exact(bufs, best)
            except ImportError:
                need(not exact, "--exact needs ortools")
                res["cp_sat"] = {"status": "NOT RUN (ortools missing)"}
            if "total" in res["cp_sat"]:
                need(res["minimum"] in (None, res["cp_sat"]["total"]),
                     "CP-SAT agrees with the bound argument")
                res["minimum"] = res["cp_sat"]["total"]
        if res["minimum"]:
            for who in ("ferrite", "tflm"):
                res[f"{who}_excess_pct"] = round(100 * (res[who] / res["minimum"] - 1), 1)
        row["sets"][key] = res
        if key == "excluded":
            placement.write_text("\n".join(map(str, [tflm, *tflm_offsets])) + "\n")

    run([audit, model, report_path, placement, work / name])
    measured = json.loads(report_path.read_text())
    need(measured["sets"] == report["sets"], "planning is deterministic")
    row["simd"], row["threads"] = measured["simd"], measured["threads"]
    row["required_bytes"] = measured["required_bytes"]
    row["runs"] = measured["runs"]
    row["runs"][1]["placement"] = "tflm"
    for r in row["runs"]:
        who = f"{name}: run at {r['placement']}'s offsets"
        need(r["data_reserved"] == row["sets"]["excluded"][r["placement"]], f"{who}: size")
        need(r["guard_ok"], f"{who}: nothing written past the buffer")
        need(r["reads"] and not r["reads_reused"], f"{who}: no buffer reused before its last read")
        need(not r["reads_changed"], f"{who}: every read saw the bytes that were produced")
        need(r["output_identical"], f"{who}: output identical to the ordinary run")
        need(r["highest_written"] <= r["data_reserved"], f"{who}: writes stay in the plan")
    return row


def control(name, model, audit, planner, work, cases=24):
    """Ends one buffer's life a step early, re-places with TFLM's planner, and runs that."""
    report = json.loads((work / f"{name}.json").read_text())
    bufs = [(align_up(b["bytes"]), b["first"], b["last"])
            for b in report["sets"]["excluded"]["buffers"]]
    picks = [i for i, (_, f, l) in enumerate(bufs) if l > f]
    random.Random(1).shuffle(picks)
    folder = work / "control"
    folder.mkdir(exist_ok=True)

    def one(i):
        size, first, last = bufs[i]
        total, offsets = tflm_place(planner, bufs[:i] + [(size, first, last - 1)] + bufs[i + 1:])
        overlap = placement_error(bufs, offsets, total) is not None
        txt, out = folder / f"{i}.txt", folder / f"{i}.json"
        txt.write_text("\n".join(map(str, [total, *offsets])) + "\n")
        run([audit, model, out, txt])
        r = json.loads(out.read_text())["runs"][1]
        need((r["reads_reused"] > 0) == overlap,
             f"control {i}: overlap {overlap}, but {r['reads_reused']} reused reads")
        need(overlap or (not r["reads_changed"] and r["output_identical"]),
             f"control {i}: a valid placement must run clean")
        return overlap, r["reads_reused"] > 0, r["reads_changed"] > 0, not r["output_identical"]

    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(one, picks[:cases]))
    overlaps, reused, changed, output = (sum(col) for col in zip(*got))
    need(overlaps, "the control must produce some overlaps")
    return {"model": name, "cases": len(got), "overlaps": overlaps, "flagged_reused": reused,
            "flagged_changed": changed, "flagged_output": output}


def baseline(name, original, work, shape):
    """Largest difference between the run at TFLM's offsets and ONNX Runtime."""
    import numpy as np
    import onnxruntime as ort
    x = np.fromfile(work / f"{name}.in.f32", "<f4").reshape(shape)
    got = np.fromfile(work / f"{name}.out.f32", "<f4")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(original), opts, providers=["CPUExecutionProvider"])
    ref = sess.run(None, {sess.get_inputs()[0].name: x})[0].ravel()
    need(got.shape == ref.shape and np.isfinite(got).all(), f"{name}: output shape and values")
    diff = float(np.abs(got.astype(np.float64) - ref).max())
    need(diff <= BASELINE_ATOL, f"{name}: differs from ONNX Runtime by {diff}")
    return {"onnxruntime": ort.__version__, "max_abs_diff": diff,
            "max_abs_output": float(np.abs(ref).max())}


def show(rows):
    for r in rows:
        print(f"\n{r['model']}: {r['steps']} steps, input {r['input']}, weights "
              f"{r['weight_elements']}, {r['simd']}, {r['threads']} thread")
        for key, s in r["sets"].items():
            print(f"  graph input {key}: {s['buffers']} buffers, all checks passed\n"
                  f"    ferrite {s['ferrite']:>11,}  (+{s.get('ferrite_excess_pct', '?')}%)\n"
                  f"    tflm    {s['tflm']:>11,}  (+{s.get('tflm_excess_pct', '?')}%)\n"
                  f"    bound   {s['lower_bound']:>11,}  at step {s['bound_step']} "
                  f"({s['bound_node']}); without alignment {s['lower_bound_unaligned']:,}\n"
                  f"    minimum {s['minimum'] or 'not established'}"
                  + (f"  CP-SAT {s['cp_sat']}" if "cp_sat" in s else ""))
        for m in r["runs"]:
            print(f"  run at {m['placement']}'s offsets: reserved {m['data_reserved']:,} + "
                  f"{m['headers']:,} headers, arena peak {m['arena_peak']}\n"
                  f"    data bytes written {m['data_written']:,}, highest {m['highest_written']:,}"
                  f", heap calls {m['heap_calls']}\n    of {m['reads']} reads, {m['reads_reused']} "
                  f"reused and {m['reads_changed']} changed; output identical {m['output_identical']}")


def show_checks(doc):
    c = doc.get("control")
    if c:
        print(f"\ncontrol on {c['model']}: {c['cases']} shortened lifetimes, {c['overlaps']} real "
              f"overlaps; flagged by storage {c['flagged_reused']}, by changed bytes "
              f"{c['flagged_changed']}, by the output {c['flagged_output']}")
    for name, b in doc.get("baseline", {}).items():
        print(f"{name} at TFLM's offsets vs ONNX Runtime {b['onnxruntime']}: max difference "
              f"{b['max_abs_diff']:.1e} (largest output {b['max_abs_output']:.3g})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, default=REPO / "build-plan")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    self_test()
    # Independent steps run side by side. Nothing here is timed: every result is a byte count.
    with ThreadPoolExecutor(4) as pool:
        audit = pool.submit(build_audit, work)
        planner = pool.submit(build_tflm, work)
        models = {name: pool.submit(fetch, f"{MODEL_URL}{name}.onnx", sha,
                                    work / "models" / f"{name}.onnx")
                  for name, sha in MODELS.items()}
        audit, planner = audit.result(), planner.result()
        jobs = [pool.submit(compare, name, m.result(), audit, planner, work, a.exact)
                for name, m in models.items()]
        rows = [j.result() for j in jobs]
        extra = {}
        if a.baseline:
            files = {n: pool.submit(fetch, f"{ORIGINAL_URL}{n}.onnx", sha,
                                    work / "originals" / f"{n}.onnx")
                     for n, sha in ORIGINALS.items()}
            extra["baseline"] = {r["model"]: baseline(r["model"], files[r["model"]].result(),
                                                      work, r["input"]) for r in rows}
        if a.control:
            name = "docaligner_lcnet100"
            extra["control"] = control(name, models[name].result(), audit, planner, work)
    doc = {"model_commit": MODEL_COMMIT, "model_sha256": MODELS, "tflm_commit": TFLM_COMMIT,
           "ferrite_commit": run(["git", "-C", REPO, "rev-parse", "HEAD"]).strip(),
           "planner_sha256": hashlib.sha256((REPO / "planner/memory_planner.c").read_bytes()
                                            .replace(b"\r\n", b"\n")).hexdigest(),
           "system": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor(), "models": rows, **extra}
    (work / "results.json").write_text(json.dumps(doc, indent=1) + "\n")
    show(rows)
    show_checks(doc)
    print(f"\nwrote {work / 'results.json'}")


if __name__ == "__main__":
    sys.exit(main())
