#!/usr/bin/env python
"""Where does the time go in one forward?  (Drafts on Two Clocks, Colab T4)

Run from the repo root (the folder that contains public-inputs.json):

    python profiling/microbench.py --profile --out results/microbench.json

It loads the pinned Qwen2.5-1.5B in FP16 (sdpa attention), then times:

  chunk_full_128 / chunk_base_128   128-token prefill chunk with / without the LM head
  chunk_full_64                     64-token chunk with the LM head
  decode_forward                    one-token forward (model call only)
  decode_engine_style               tensor creation + forward + argmax + .item()
  decode4_sync_each / _sync_once    4 streams, one host sync per stream vs one sync total

Per scenario it reports (median / min / max over --reps timed runs, ms):
  wall_ms         host clock around the call, including a final cuda synchronize
  cpu_enqueue_ms  host time until the call RETURNS (before the final synchronize)
  gpu_span_ms     CUDA-event time from before the first kernel to after the last one

With --profile it also reports, for decode and chunk calls:
  cuda_events     number of GPU kernels/memcpys launched
  kernel_busy_ms  sum of GPU kernel durations (pure GPU work, excluding idle gaps)

Nothing here changes any engine code; it only measures.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import copy
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

TARGET = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
CHUNK = 128


def load_model():
    kw = dict(revision=REVISION, attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.float16, **kw)
    except TypeError:  # older Transformers spelling
        model = AutoModelForCausalLM.from_pretrained(TARGET, torch_dtype=torch.float16, **kw)
    return model.to("cuda").eval()


def load_prompt(path: Path, need: int = 768) -> list[int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    longest = max((r["prompt_ids"] for r in data["pressure"]), key=len)
    ids = list(longest)
    while len(ids) < need:
        ids += longest
    return ids[:need]


def summarize(values):
    return dict(median=statistics.median(values), min=min(values), max=max(values))


def timed(fn, setup, reps, warmup):
    """setup() -> state (untimed). fn(state) is the timed region."""
    rows = []
    for i in range(warmup + reps):
        state = setup()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        fn(state)
        end.record()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= warmup:
            rows.append(
                dict(
                    wall_ms=(t2 - t0) * 1e3,
                    cpu_enqueue_ms=(t1 - t0) * 1e3,
                    gpu_span_ms=start.elapsed_time(end),
                )
            )
    return {k: summarize([r[k] for r in rows]) for k in rows[0]}


def kernel_stats(fn, setup):
    """Count GPU events and sum their durations for one call (optional)."""
    try:
        from torch.profiler import ProfilerActivity, profile

        state = setup()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            fn(state)
            torch.cuda.synchronize()
        count, busy_us = 0, 0.0
        for ev in prof.events():
            if ev.device_type == torch.autograd.DeviceType.CUDA:
                count += 1
                busy_us += getattr(ev, "device_time", None) or getattr(ev, "cuda_time", 0.0) or 0.0
        return dict(cuda_events=count, kernel_busy_ms=busy_us / 1e3)
    except Exception as exc:  # profiler API differs across versions
        return dict(error=repr(exc))


def build_cache(model, ids, n):
    """Prefill the first n prompt tokens in 128-token chunks, no LM head."""
    cache = None
    for a in range(0, n, CHUNK):
        b = min(a + CHUNK, n)
        chunk = torch.tensor([ids[a:b]], dtype=torch.long, device="cuda")
        cache = model.model(input_ids=chunk, past_key_values=cache, use_cache=True).past_key_values
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/microbench.json"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "Run this on the Colab T4."
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    model = load_model()
    ids = load_prompt(args.inputs)
    tok = torch.tensor([[ids[0]]], dtype=torch.long, device="cuda")

    import transformers
    results = {"environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                               "transformers": transformers.__version__, "target_revision": REVISION,
                               "reps": args.reps, "warmup": args.warmup}}

    with torch.inference_mode():
        # ---- prefill chunks at two cache depths -----------------------------
        for start in (0, 512):
            base = build_cache(model, ids, start)
            for size, head, name in ((128, True, "chunk_full_128"), (128, False, "chunk_base_128"), (64, True, "chunk_full_64")):
                chunk = torch.tensor([ids[start:start + size]], dtype=torch.long, device="cuda")
                callee = model if head else model.model

                def setup(base=base):
                    return copy.deepcopy(base)

                def fn(cache, chunk=chunk, callee=callee):
                    callee(input_ids=chunk, past_key_values=cache, use_cache=True)

                key = f"{name}@cache{start}"
                results[key] = timed(fn, setup, args.reps, args.warmup)
                if args.profile:
                    results[key]["profile"] = kernel_stats(fn, setup)
                print("done", key)

        # ---- single decode forward at two cache depths ----------------------
        for depth in (128, 768):
            base = build_cache(model, ids, depth)

            def setup(base=base):
                return copy.deepcopy(base)

            def fwd(cache):
                model(input_ids=tok, past_key_values=cache, use_cache=True)

            def engine_style(cache):
                t = torch.tensor([[ids[0]]], dtype=torch.long, device="cuda")
                out = model(input_ids=t, past_key_values=cache, use_cache=True)
                int(torch.argmax(out.logits[0, -1, :], dim=-1).item())

            results[f"decode_forward@cache{depth}"] = timed(fwd, setup, args.reps, args.warmup)
            results[f"decode_engine_style@cache{depth}"] = timed(engine_style, setup, args.reps, args.warmup)
            if args.profile:
                results[f"decode_forward@cache{depth}"]["profile"] = kernel_stats(fwd, setup)
            print("done decode @", depth)

        # ---- four streams: sync per stream vs one sync ----------------------
        base = build_cache(model, ids, 256)

        def setup4():
            return [copy.deepcopy(base) for _ in range(4)]

        def sync_each(caches):
            return [
                int(torch.argmax(model(input_ids=tok, past_key_values=c, use_cache=True).logits[0, -1, :], dim=-1).item())
                for c in caches
            ]

        def sync_once(caches):
            nxt = [
                torch.argmax(model(input_ids=tok, past_key_values=c, use_cache=True).logits[0, -1, :], dim=-1)
                for c in caches
            ]
            return torch.stack(nxt).tolist()

        same = sync_each(setup4()) == sync_once(setup4())
        print("decode4 tokens identical between the two sync patterns:", same)
        results["decode4_sync_each"] = timed(sync_each, setup4, args.reps, args.warmup)
        results["decode4_sync_once"] = timed(sync_once, setup4, args.reps, args.warmup)
        results["decode4_tokens_identical"] = same

    # ---- print --------------------------------------------------------------
    print("\n=== medians (ms) ===")
    print(f"{'scenario':34s} {'wall':>9s} {'cpu_enq':>9s} {'gpu_span':>9s}  profile")
    for name, r in results.items():
        if not isinstance(r, dict) or "wall_ms" not in r:
            continue
        prof = r.get("profile")
        ptxt = ""
        if prof and "error" not in prof:
            ptxt = f"events={prof['cuda_events']} kernel_busy={prof['kernel_busy_ms']:.1f}"
        elif prof:
            ptxt = prof["error"][:60]
        print(f"{name:34s} {r['wall_ms']['median']:9.2f} {r['cpu_enqueue_ms']['median']:9.2f} {r['gpu_span_ms']['median']:9.2f}  {ptxt}")

    print("\n=== derived ===")
    for start in (0, 512):
        full = results[f"chunk_full_128@cache{start}"]["wall_ms"]["median"]
        base_ = results[f"chunk_base_128@cache{start}"]["wall_ms"]["median"]
        print(f"LM-head cost per 128-chunk @cache{start}: {full - base_:.2f} ms ({100 * (full - base_) / full:.1f}% of the chunk)")
    each = results["decode4_sync_each"]["wall_ms"]["median"]
    once = results["decode4_sync_once"]["wall_ms"]["median"]
    print(f"4 decodes: sync-each {each:.1f} ms vs sync-once {once:.1f} ms (saving {each - once:.1f} ms)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()