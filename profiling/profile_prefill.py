"""Is a 128-token prefill chunk (~45 ms) launch-bound or GPU-bound?  Decides whether graphing prefill chunks is worth a gate.

Run on the Colab T4 next to submission.py, benchmark_driver.py and profile_gaps.py:

    python profile_prefill.py                  # 5 full non-final chunks, cache growing 0 -> 512 tokens

Per full 128-token chunk it reports
  cpu_enqueue : time for engine.step() to RETURN (non-final chunks have no argmax, so the step returns as soon as
                the kernels are queued; this is the CPU/launch cost)
  total       : time until the GPU has finished (step + torch.cuda.synchronize())
  gpu_busy    : union of GPU kernel intervals from torch.profiler (the real GPU work)
How to read it:
  cpu_enqueue ~ total and gpu_busy << total  -> the chunk is LAUNCH-BOUND: the GPU waits for Python. A CUDA-graphed
                                               chunk (same trick as decode) could drop it toward gpu_busy.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import gc
import json
import random
import statistics
import tempfile
import time
from pathlib import Path

import torch

from profile_gaps import analyze_trace


VARIANT = "ablation"


def make(context):
    from submission import make_engine

    return make_engine(context, VARIANT)  # ablation variants have no prefix store, so no chunk is skipped by reuse


def prompt(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 150000) for _ in range(n)]


def run(engine, ids, chunks, profiler=None):
    """Enqueue `chunks` full prefill chunks; return per-chunk (cpu_enqueue_ms, total_ms)."""
    req = {"request_id": "pf", "arrival_ms": 0.0, "prompt_ids": ids, "output_tokens": 8}
    out = []
    arrivals = [req]
    while engine.stats["prefill_forwards"] < chunks:
        before = engine.stats["prefill_forwards"]
        torch.cuda.synchronize()
        t = time.perf_counter()
        engine.step(arrivals, lambda rid, tok: None)
        arrivals = []
        enq = (time.perf_counter() - t) * 1000
        torch.cuda.synchronize()
        tot = (time.perf_counter() - t) * 1000
        if engine.stats["prefill_forwards"] == before + 1:
            out.append((enq, tot))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--variant", default="ablation", help="ablation (eager chunks) or chunkgraph_ablation (graphed full chunks)")
    ap.add_argument("--out", type=Path, default=Path("results/profile_prefill.json"))
    args = ap.parse_args()
    global VARIANT
    VARIANT = args.variant

    import benchmark_driver as bd

    model, tok = bd.load_model()
    context = bd.create_context(model, tok)
    w = make(context)
    bd.run_warmup(w)
    del w
    gc.collect()

    ids = prompt(128 * args.chunks + 37, 11)  # last chunk is partial, never timed

    # pass 1: wall without the profiler (median over three fresh engines)
    rows = []
    for _ in range(3):
        eng = make(context)
        rows.append(run(eng, ids, args.chunks))
        del eng
        gc.collect()
    enq = [statistics.median(r[i][0] for r in rows) for i in range(args.chunks)]
    tot = [statistics.median(r[i][1] for r in rows) for i in range(args.chunks)]

    # pass 2: profiler over the same chunks
    from torch.profiler import ProfilerActivity, profile

    eng = make(context)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "t.json")
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        prof.start()
        run(eng, ids, args.chunks)
        torch.cuda.synchronize()
        prof.stop()
        prof.export_chrome_trace(path)
        events = json.loads(Path(path).read_text())["traceEvents"]
    res = analyze_trace(events, args.chunks)

    print(f"\nvariant={VARIANT}; per full 128-token chunk (cache 0..{128 * (args.chunks - 1)} tokens before the chunk):")
    for i in range(args.chunks):
        print(f"  chunk {i}: cpu_enqueue {enq[i]:6.1f} ms   total {tot[i]:6.1f} ms")
    mean_enq, mean_tot = statistics.mean(enq), statistics.mean(tot)
    print(f"\nmean cpu_enqueue {mean_enq:.1f} ms | mean total {mean_tot:.1f} ms | GPU busy {res['busy_ms_per_step']:.1f} ms "
          f"({res['gpu_ops_per_step']:.0f} GPU ops per chunk)")
    print("busy by kind (ms/chunk): " + ", ".join(f"{k} {v:.1f}" for k, v in res["bucket_ms_per_step"].items()))
    for n, d in res["top_kernels_ms_per_step"][:5]:
        print(f"   {d:6.2f}  {n}")
    gap = mean_tot - res["busy_ms_per_step"]
    if mean_enq > 0.8 * mean_tot and res["busy_ms_per_step"] < 0.7 * mean_tot:
        print(f"VERDICT: LAUNCH-BOUND (GPU idle ~{gap:.0f} ms of {mean_tot:.0f} ms per chunk). A graphed chunk could approach "
              f"{res['busy_ms_per_step']:.0f} ms. Worth a bitwise gate.")
    else:
        print(f"VERDICT: mostly GPU-bound (idle ~{gap:.0f} ms of {mean_tot:.0f} ms). Graphing the chunk would gain little.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"cpu_enqueue_ms": enq, "total_ms": tot, "profile": res}, indent=1))


if __name__ == "__main__":
    main()
