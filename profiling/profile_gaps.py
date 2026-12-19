"""Where do the ~19 ms of a graphed decode step go?  GPU idle time vs. real kernel time.

Decides two things with numbers instead of guesses:
  * Is overlapped / asynchronous execution worth building?  (idle GPU per step, from the profiler timeline)
  * What fills the busy time?  (GEMM weight streaming vs attention vs KV-cache concat copies vs small kernels)
    -> this is the roofline paragraph of the report: floor = weights / bandwidth ~ 3.09 GB / 320 GB/s ~ 9.7 ms.

Run on the Colab T4 from the folder with submission.py + benchmark_driver.py:

    python profile_gaps.py                       # cache lengths 64 and 700, 32 profiled steps each, ~2 min
    python profile_gaps.py --lens 64,300,760 --steps 48

Method per cache length L (one request, prompt length L, 64 outputs, the 'optimized' engine):
  pass 1  no profiler: wall time of each engine.step() that ran one decode forward (the engine syncs on the
          argmax every step, exactly as in the benchmark), median in ms.
  pass 2  torch.profiler over --steps decode steps, chrome trace exported and parsed: the union of all GPU
          kernel / memcpy / memset intervals = busy time; window length minus busy = idle (launch gaps,
          argmax sync, python between steps). Profiler overhead changes WALL time, not kernel durations,
          so idle is reported against the pass-1 wall time:  idle ~= wall(pass 1) - busy(pass 2).

Reading the result:
  idle < ~1 ms/step  -> overlapping CPU work with the GPU can gain < 1 ms; skip it and say so in the report.
  idle >= ~3 ms/step -> async token feedback (keep the next token on the GPU, read back lazily) is worth a gate.
  'cat/copy' share growing with L -> DynamicCache's torch.cat is a real cost; a preallocated KV buffer
  (bit-identical values, just no re-copy) would be the next idea.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")


# ----------------------------------------------------------------------------- trace analysis (pure python)
def merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def bucket(name: str, cat: str) -> str:
    n = name.lower()
    if cat != "kernel" or "memcpy" in n:
        return "copy/memcpy"
    if any(k in n for k in ("gemm", "gemv", "cutlass", "cublas", "sm75", "sm80", "xmma", "ampere", "turing", "splitk")):
        return "gemm/gemv"
    if any(k in n for k in ("sdpa", "flash", "attention", "mem_eff", "softmax", "efficient")):
        return "attention"
    if any(k in n for k in ("cat", "copy", "catarray", "index_put", "slice")):
        return "cat/copy kernels"
    return "elementwise/other"


def analyze_trace(events: list[dict[str, Any]], steps: int) -> dict[str, Any]:
    gpu = [e for e in events if e.get("ph") == "X" and e.get("cat") in GPU_CATS and e.get("dur") is not None]
    if not gpu:
        raise RuntimeError("no GPU events in the trace (is CUPTI available in this runtime?)")
    iv = [(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in gpu]
    merged = merge(iv)
    t0, t1 = merged[0][0], merged[-1][1]
    busy = sum(e - s for s, e in merged)
    gaps = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]

    per_name: dict[str, float] = {}
    per_bucket: dict[str, float] = {}
    for e in gpu:
        d = float(e["dur"])
        per_name[e["name"]] = per_name.get(e["name"], 0.0) + d
        b = bucket(e["name"], e["cat"])
        per_bucket[b] = per_bucket.get(b, 0.0) + d
    top = sorted(per_name.items(), key=lambda kv: -kv[1])[:8]

    hist = {"<10us": 0.0, "10-100us": 0.0, "0.1-1ms": 0.0, ">=1ms": 0.0}
    cnt = {k: 0 for k in hist}
    for g in gaps:
        k = "<10us" if g < 10 else "10-100us" if g < 100 else "0.1-1ms" if g < 1000 else ">=1ms"
        hist[k] += g
        cnt[k] += 1
    return {
        "steps": steps,
        "window_ms_per_step": (t1 - t0) / 1000 / steps,
        "busy_ms_per_step": busy / 1000 / steps,
        "gpu_ops_per_step": len(gpu) / steps,
        "kernel_sum_ms_per_step": sum(float(e["dur"]) for e in gpu) / 1000 / steps,
        "gap_ms_per_step": {k: v / 1000 / steps for k, v in hist.items()},
        "gap_count_per_step": {k: v / steps for k, v in cnt.items()},
        "bucket_ms_per_step": {k: v / 1000 / steps for k, v in sorted(per_bucket.items(), key=lambda kv: -kv[1])},
        "top_kernels_ms_per_step": [(n[:70], d / 1000 / steps) for n, d in top],
    }


# ----------------------------------------------------------------------------- engine driving
def new_engine(context):
    from submission import make_engine

    return make_engine(context, "optimized")


def start_request(engine, length: int, seed: int) -> None:
    rng = random.Random(seed)
    ids = [rng.randrange(1000, 150000) for _ in range(length)]
    req = {"request_id": f"prof{length}", "arrival_ms": 0.0, "prompt_ids": ids, "output_tokens": 64}
    engine.step([req], lambda rid, tok: None)


def run_to_decode(engine, extra: int = 3) -> None:
    """Step until prefill is over and `extra` decode forwards have run (graph/cache warm)."""
    guard = 0
    while engine.stats["decode_forwards"] < extra:
        engine.step([], lambda rid, tok: None)
        guard += 1
        if guard > 400:
            raise RuntimeError("engine never reached decode")


def wall_per_decode_step(engine, steps: int) -> list[float]:
    times = []
    while len(times) < steps:
        before = engine.stats["decode_forwards"]
        t = time.perf_counter()
        engine.step([], lambda rid, tok: None)
        dt = (time.perf_counter() - t) * 1000
        if engine.stats["decode_forwards"] == before + 1:
            times.append(dt)
        if engine.stats["decode_forwards"] >= 60:
            break
    return times


def profile_length(context, length: int, steps: int) -> dict[str, Any]:
    # pass 1: unprofiled wall time
    eng = new_engine(context)
    start_request(eng, length, seed=length)
    run_to_decode(eng)
    walls = wall_per_decode_step(eng, steps)
    del eng
    gc.collect()
    torch.cuda.synchronize()

    # pass 2: profiled
    eng = new_engine(context)
    start_request(eng, length, seed=length)
    run_to_decode(eng)
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile

    done = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "trace.json")
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        prof.start()
        while done < steps:
            before = eng.stats["decode_forwards"]
            eng.step([], lambda rid, tok: None)
            done += eng.stats["decode_forwards"] - before
        torch.cuda.synchronize()
        prof.stop()
        prof.export_chrome_trace(path)
        events = json.loads(Path(path).read_text())["traceEvents"]
    res = analyze_trace(events, done)
    res["length"] = length
    res["wall_ms_per_step_median"] = statistics.median(walls)
    res["idle_ms_per_step"] = res["wall_ms_per_step_median"] - res["busy_ms_per_step"]
    del eng
    gc.collect()
    return res


def report(r: dict[str, Any], floor_ms: float) -> None:
    print(f"\n=== cache length {r['length']} ({r['steps']} profiled decode steps) ===")
    print(f"wall per decode step (no profiler, median) : {r['wall_ms_per_step_median']:7.2f} ms")
    print(f"GPU busy per step (union of intervals)     : {r['busy_ms_per_step']:7.2f} ms   ({r['gpu_ops_per_step']:.0f} GPU ops)")
    print(f"=> idle per step (wall - busy)             : {r['idle_ms_per_step']:7.2f} ms   "
          f"({100 * r['idle_ms_per_step'] / r['wall_ms_per_step_median']:.0f} % of the step)")
    print(f"bandwidth floor (3.09 GB / 320 GB/s)       : {floor_ms:7.2f} ms   -> busy time is {r['busy_ms_per_step'] / floor_ms:.2f}x the floor")
    print("gaps between GPU ops, per step: " + ", ".join(
        f"{k} {r['gap_ms_per_step'][k]:.2f} ms ({r['gap_count_per_step'][k]:.0f}x)" for k in r["gap_ms_per_step"]))
    print("busy time by kind (ms/step): " + ", ".join(f"{k} {v:.2f}" for k, v in r["bucket_ms_per_step"].items()))
    print("top kernels (ms/step):")
    for n, d in r["top_kernels_ms_per_step"]:
        print(f"   {d:6.2f}  {n}")
    if r["idle_ms_per_step"] < 1.0:
        print("VERDICT: idle < 1 ms/step -> overlapped execution cannot gain more than that. Skip it; report the measurement.")
    elif r["idle_ms_per_step"] < 3.0:
        print("VERDICT: 1-3 ms/step idle -> marginal. Only worth it if it is cheap to try.")
    else:
        print("VERDICT: >= 3 ms/step idle -> async token feedback is worth a bitwise gate.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", default="64,700")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--floor-ms", type=float, default=9.7)
    ap.add_argument("--out", type=Path, default=Path("results/profile_gaps.json"))
    args = ap.parse_args()

    import benchmark_driver as bd

    model, tok = bd.load_model()
    context = bd.create_context(model, tok)
    w = new_engine(context)
    bd.run_warmup(w)
    del w
    gc.collect()

    out = []
    for L in [int(x) for x in args.lens.split(",")]:
        r = profile_length(context, L, args.steps)
        report(r, args.floor_ms)
        out.append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
