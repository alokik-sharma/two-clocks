"""Stress test: random traces from the hidden-suite ENVELOPE, scored with the official formulas.

Why: the practice file is ONE Burst and ONE Pressure trace; the hidden suite is 4 of each, and a
callback violation / inexact output / failed guard zeroes a whole trace. This script answers
"how much margin do we really have?" instead of "does the practice trace pass?".

Run on the Colab T4 from the folder with submission.py + benchmark_driver.py (public-inputs.json is optional):

    python stress_t4.py --n-traces 6                       # ~20-30 min: 6 Burst + 6 Pressure traces
    python stress_t4.py --n-traces 3 --family burst        # quick look
    python stress_t4.py --n-traces 6 --trials 3            # medians of 3 runs, like the judges (3x slower)
    python stress_t4.py --seed 7 --n-traces 6              # a different set of traces (same seed = same traces)
    python stress_t4.py --variant optimized,chunkgraph     # A/B two variants in ONE session on the same traces (the fair way)

Envelope used (from the problem statement): 1-24 requests, prompts 1-768 tokens, outputs 1-64
(Pressure steady streams 12-64), releases 0-5000 ms, repeated prompts and shared prefixes allowed,
<= 8 active, 90 s replay deadline. Prompts are random token ids (plus repeats / shared prefixes), so
lengths are NOT multiples of 128 and logit ties/near-ties are exercised, which real text rarely does.

Per trace and variant it reports: exact?, guards, and the estimated latency points
    20 * min(1, B / (2 * max(0.001, T)))      B = baseline, T = optimized, same trace, same session
Burst: T = p95 TTFT, guard makespan <= 1.25 B. Pressure: T = p95 worst steady-stream gap,
guards p95 TTFT and makespan <= 1.25 B. Inexact or a failed guard -> 0 for that trace.
Baseline is run once per trace per trial too (a baseline that times out at 90 s skips the trace).

Read the output like this:
  * exact: must be ALL traces. One inexact trace is the most important thing this script can find.
  * est points: 20.0 means at the cap. The 'cap margin' column is B/(2T): 1.0 is exactly at the cap,
    1.3 means T could be 30 % worse and still score 20. Pressure margins near 1.0 are the risk.
  * guard headroom: 1.25*B_makespan / makespan (and the same for TTFT in Pressure); < 1 means FAIL.
Results (including the traces themselves, so any failure can be replayed) -> results/stress.json.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import gc
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch

import benchmark_driver as bd
from submission import make_baseline_engine, make_engine

GUARD = 1.25
VOCAB_LO, VOCAB_HI = 1000, 150000  # Qwen2.5 vocab is 151,936; stay clear of special tokens


# --------------------------------------------------------------------------- trace generation
def _fresh(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(n)]


def _prompt(rng: random.Random, pool: list[list[int]], length: int) -> tuple[list[int], str]:
    """A prompt of exactly `length` tokens: fresh, an exact repeat, or a shared prefix + fresh tail."""
    roll = rng.random()
    if pool and roll < 0.25:  # repeat of an earlier prompt (truncated/extended to `length`)
        base = rng.choice(pool)
        if len(base) >= length:
            return base[:length], "repeat"
        return base + _fresh(rng, length - len(base)), "repeat+tail"
    if pool and roll < 0.55:  # shared prefix, deliberately often NOT chunk aligned
        base = rng.choice(pool)
        k = min(len(base), length, rng.choice([64, 100, 128, 200, 256, 300, 384, 500, 512]))
        return base[:k] + _fresh(rng, length - k), f"shared{k}"
    return _fresh(rng, length), "fresh"


def _length(rng: random.Random) -> int:
    roll = rng.random()
    if roll < 0.15:
        return rng.randint(1, 20)
    if roll < 0.30:
        return rng.choice([127, 128, 129, 255, 256, 257, 383, 384, 385, 767, 768])  # chunk edges
    return rng.randint(1, 768)


def gen_burst(rng: random.Random, max_requests: int) -> list[dict[str, Any]]:
    n = rng.randint(1, max_requests)
    pattern = rng.choice(["all_at_0", "spread", "two_waves", "ramp"])
    pool: list[list[int]] = []
    reqs = []
    for i in range(n):
        if pattern == "all_at_0":
            t = 0.0
        elif pattern == "spread":
            t = round(rng.uniform(0, 5000), 1)
        elif pattern == "two_waves":
            t = rng.choice([0.0, round(rng.uniform(1500, 5000), 1)])
        else:
            t = round(5000.0 * i / max(1, n - 1), 1)
        ids, kind = _prompt(rng, pool, _length(rng))
        pool.append(ids)
        reqs.append({"request_id": f"b{i}", "arrival_ms": t, "prompt_ids": ids,
                     "output_tokens": rng.randint(1, 64), "_kind": kind, "_pattern": pattern})
    return reqs


def gen_pressure(rng: random.Random, max_requests: int) -> list[dict[str, Any]]:
    n_delayed = rng.randint(1, max(1, max_requests - 4))
    pool: list[list[int]] = []
    reqs = []
    for i in range(4):  # the 4 steady streams, released at 0, long outputs
        ids, kind = _prompt(rng, pool, rng.randint(8, 300))
        pool.append(ids)
        reqs.append({"request_id": f"s{i}", "arrival_ms": 0.0, "prompt_ids": ids,
                     "output_tokens": rng.randint(12, 64), "steady": True, "_kind": kind})
    pattern = rng.choice(["all_at_0", "spread", "two_waves"])
    for i in range(n_delayed):  # arrival_ms = offset from the 4th steady token
        if i == 0 or pattern == "all_at_0":
            t = 0.0
        elif pattern == "spread":
            t = round(rng.uniform(0, 5000), 1)
        else:
            t = rng.choice([0.0, round(rng.uniform(1500, 5000), 1)])
        ids, kind = _prompt(rng, pool, _length(rng))
        pool.append(ids)
        reqs.append({"request_id": f"p{i}", "arrival_ms": t, "prompt_ids": ids,
                     "output_tokens": rng.randint(1, 64), "_kind": kind, "_pattern": pattern})
    return reqs


def check_envelope(workload: str, reqs: list[dict[str, Any]]) -> None:
    assert 1 <= len(reqs) <= 24, len(reqs)
    for r in reqs:
        assert 1 <= len(r["prompt_ids"]) <= 768
        assert 1 <= r["output_tokens"] <= 64
        assert 0 <= r["arrival_ms"] <= 5000
        if r.get("steady"):
            assert 12 <= r["output_tokens"] <= 64
    if workload == "pressure":
        assert sum(1 for r in reqs if r.get("steady")) == 4
        assert any(r["arrival_ms"] == 0 for r in reqs if not r.get("steady"))


# --------------------------------------------------------------------------- oracle (cached across traces)
class OracleCache:
    """Greedy outputs are prefixes of each other for the same prompt, so keep the longest per prompt."""

    def __init__(self, model, device: str) -> None:
        self.model, self.device = model, device
        self.store: dict[tuple[int, ...], list[int]] = {}

    def get(self, prompt: list[int], n: int) -> list[int]:
        key = tuple(prompt)
        have = self.store.get(key)
        if have is None or len(have) < n:
            have = bd.greedy_oracle_one(self.model, self.device, prompt, n)
            self.store[key] = have
        return have[:n]

    def for_requests(self, reqs: list[dict[str, Any]]) -> dict[str, list[int]]:
        out = {str(r["request_id"]): self.get(r["prompt_ids"], int(r["output_tokens"])) for r in reqs}
        torch.cuda.synchronize()
        return out


# --------------------------------------------------------------------------- running
def clean(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip the private _-keys before handing requests to the driver."""
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in reqs]


def run_once(context, factory, workload: str, reqs, oracle) -> dict[str, Any]:
    engine = factory()
    torch.cuda.reset_peak_memory_stats()
    if workload == "burst":
        payload, makespan = bd.run_burst(engine, reqs)
    else:
        payload, makespan = bd.run_pressure(engine, reqs)
    torch.cuda.synchronize()
    metrics = bd.analyze_trial(workload, reqs, payload, oracle, makespan)
    metrics["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    stats = dict(getattr(engine, "stats", {}) or {})
    del engine
    gc.collect()
    return {"metrics": metrics, "engine_stats": stats}


def med(trials: list[dict[str, Any]], key: str) -> float:
    return statistics.median(t["metrics"][key] for t in trials)


def score(workload: str, base: list[dict], opt: list[dict]) -> dict[str, Any]:
    prim = "p95_ttft_ms" if workload == "burst" else "p95_worst_inter_token_gap_ms"
    B, T = med(base, prim), med(opt, prim)
    Bm, Tm = med(base, "makespan_ms"), med(opt, "makespan_ms")
    exact = all(t["metrics"]["exact_request_fraction"] == 1.0 for t in opt)
    make_head = GUARD * Bm / max(1e-9, Tm)
    ttft_head = GUARD * med(base, "p95_ttft_ms") / max(1e-9, med(opt, "p95_ttft_ms")) if workload == "pressure" else float("inf")
    guards = make_head >= 1.0 and ttft_head >= 1.0
    cap_margin = B / (2 * max(0.001, T))
    pts = 20 * min(1.0, cap_margin) if (exact and guards) else 0.0
    return {"exact": exact, "guards_ok": guards, "points": pts, "cap_margin": cap_margin,
            "make_headroom": make_head, "ttft_headroom": ttft_head,
            "base_primary_ms": B, "opt_primary_ms": T, "base_makespan_ms": Bm, "opt_makespan_ms": Tm}


def describe(reqs: list[dict[str, Any]]) -> str:
    kinds: dict[str, int] = {}
    for r in reqs:
        kinds[r.get("_kind", "?").rstrip("0123456789")] = kinds.get(r.get("_kind", "?").rstrip("0123456789"), 0) + 1
    lens = [len(r["prompt_ids"]) for r in reqs]
    outs = [r["output_tokens"] for r in reqs]
    return (f"n={len(reqs)} prompt {min(lens)}-{max(lens)} out {min(outs)}-{max(outs)} "
            f"pattern={reqs[-1].get('_pattern', '-')} kinds={kinds}")


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-traces", type=int, default=6, help="traces PER family")
    ap.add_argument("--family", choices=("both", "burst", "pressure"), default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=1, help="runs per trace and variant (judges use 3)")
    ap.add_argument("--max-requests", type=int, default=24)
    ap.add_argument("--variant", default="optimized",
                    help="one variant or a comma list to A/B in the SAME session, e.g. optimized,chunkgraph")
    ap.add_argument("--out", type=Path, default=Path("results/stress.json"))
    args = ap.parse_args()
    names = [v.strip() for v in args.variant.split(",") if v.strip()]

    model, tokenizer = bd.load_model()
    context = bd.create_context(model, tokenizer)
    oracle = OracleCache(model, context.device)

    base_factory = lambda: make_baseline_engine(context)
    factories = {n: (lambda n=n: make_engine(context, n)) for n in names}
    for f in [base_factory, *factories.values()]:  # one warmup per variant per process, like the driver does per trial
        w = f()
        bd.run_warmup(w)
        del w
    gc.collect()
    torch.cuda.synchronize()

    families = ("burst", "pressure") if args.family == "both" else (args.family,)
    out: dict[str, Any] = {
        "environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__},
        "seed": args.seed, "variants": names, "trials": args.trials, "families": {},
    }

    for fam in families:
        rng = random.Random(f"{args.seed}-{fam}")
        rows = []
        print(f"\n===== {fam.upper()}: {args.n_traces} traces, {args.trials} trial(s) each, variants={names} =====")
        for k in range(args.n_traces):
            reqs = gen_burst(rng, args.max_requests) if fam == "burst" else gen_pressure(rng, args.max_requests)
            check_envelope(fam, reqs)
            plain = clean(reqs)
            print(f"\n[{fam} {k}] {describe(reqs)}", flush=True)
            t0 = time.time()
            orc = oracle.for_requests(plain)
            base_trials: list = []
            opt_trials: dict[str, list] = {n: [] for n in names}
            try:
                for _ in range(args.trials):  # interleave so clock drift hits every variant alike
                    base_trials.append(run_once(context, base_factory, fam, plain, orc))
                    for n in names:
                        opt_trials[n].append(run_once(context, factories[n], fam, plain, orc))
            except TimeoutError as exc:
                print(f"   skipped (replay deadline hit, probably the BASELINE): {exc}")
                rows.append({"index": k, "skipped": str(exc), "requests": reqs})
                continue
            scores = {}
            for n in names:
                s = score(fam, base_trials, opt_trials[n])
                scores[n] = s
                bad = [t["metrics"]["first_mismatches"] for t in opt_trials[n] if t["metrics"]["first_mismatches"]]
                print(f"   {n:>12}: exact={'yes' if s['exact'] else 'NO !!!'} guards={'ok' if s['guards_ok'] else 'FAIL'} "
                      f"points={s['points']:.2f}/20 cap_margin={s['cap_margin']:.2f} "
                      f"make_headroom={s['make_headroom']:.2f} ttft_headroom={s['ttft_headroom']:.2f} "
                      f"(B={s['base_primary_ms']:.0f}ms T={s['opt_primary_ms']:.0f}ms)")
                if bad:
                    print("   MISMATCH:", bad[0])
            print(f"   ({time.time() - t0:.0f}s)")
            rows.append({"index": k, "scores": scores, "requests": reqs, "opt_trials": opt_trials, "base_trials": base_trials})

        done = [r for r in rows if "scores" in r]
        if done:
            print(f"\n--- {fam} summary over {len(done)} traces ---")
            for n in names:
                pts = [r["scores"][n]["points"] for r in done]
                margins = [r["scores"][n]["cap_margin"] for r in done]
                heads = [min(r["scores"][n]["make_headroom"], r["scores"][n]["ttft_headroom"]) for r in done]
                worst = min(done, key=lambda r: r["scores"][n]["cap_margin"])
                print(f"[{n}] exact in all traces: {all(r['scores'][n]['exact'] for r in done)} | "
                      f"guard failures: {sum(1 for r in done if not r['scores'][n]['guards_ok'])} | "
                      f"points min/median/mean {min(pts):.2f}/{statistics.median(pts):.2f}/{statistics.mean(pts):.2f} | "
                      f"cap margin min/median {min(margins):.2f}/{statistics.median(margins):.2f} | "
                      f"guard headroom min {min(heads):.2f} | weakest trace {worst['index']}")
            if len(names) > 1:
                print("per-trace points, same session (A/B):")
                print("  trace " + " ".join(f"{n:>12}" for n in names))
                for r in done:
                    print(f"  {r['index']:>5} " + " ".join(f"{r['scores'][n]['points']:12.2f}" for n in names))
        out["families"][fam] = rows

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nSaved {args.out}  (contains every trace, so a failure can be replayed exactly)")


if __name__ == "__main__":
    main()
