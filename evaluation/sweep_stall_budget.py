"""Sweep stall budgets against the reference baseline on the practice traces.

Run on the Colab T4 from the folder holding submission.py, benchmark_driver.py
and public-inputs.json:

    python sweep_stall_budget.py --trials 1 --budgets 2.2,3.3,5.5,8.9,15.6,inf   # quick scan
    python sweep_stall_budget.py --trials 3 --budgets 5.5,ms:250                  # forwards vs wall clock

Budgets are in FORWARDS (5.5 forwards ~ 250 ms at 45 ms/forward); stream age is the
number of forwards since its last token, so no clock enters the decision. Prefix with
ms: for the old wall-clock policy, e.g. ms:250. gapF is the engine-side largest gap
between a request's tokens, in forwards.

Trials run round-robin (trial 1 of every config, then trial 2, ...) so slow
drift of the T4 clocks hits every config equally. Each config gets the same
warmup + fresh-engine + reset_peak_memory_stats protocol as benchmark_driver.

The "est" columns apply the official formula to the practice trace only:
    20 * min(1, B / (2 * T))   if exact in all trials and the guards hold, else 0
Burst:    B, T = p95 TTFT;               guard: makespan <= 1.25 x baseline.
Pressure: B, T = p95 worst steady gap;   guards: p95 TTFT and makespan <= 1.25 x baseline.
One practice trace is not the hidden suite: use it to see the shape of the
trade-off, not to squeeze the last millisecond out of one budget.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import gc
import json
import statistics
from pathlib import Path
from typing import Any

import torch

import benchmark_driver as bd
from submission import make_baseline_engine, make_engine

GUARD = 1.25


def parse_budgets(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def factory_for(context: Any, name: str):
    if name == "baseline":
        return lambda: make_baseline_engine(context)
    if name.startswith("ms:"):  # legacy fixed-millisecond budget, no adaptation
        return lambda: make_engine(context, f"stallms:{name[3:]}")
    return lambda: make_engine(context, f"stall:{name}")


def run_trial(context, name, workload, requests, oracle, save_raw, save_trace):
    factory = factory_for(context, name)

    warm = factory()
    bd.run_warmup(warm)
    del warm
    gc.collect()
    torch.cuda.synchronize()

    engine = factory()
    if save_trace and hasattr(engine, "record_trace"):
        engine.record_trace = True
    torch.cuda.reset_peak_memory_stats()

    if workload == "burst":
        payload, makespan = bd.run_burst(engine, requests)
    else:
        payload, makespan = bd.run_pressure(engine, requests)

    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**20
    metrics = bd.analyze_trial(workload, requests, payload, oracle, makespan)
    trial = {"peak_allocated_mib": peak, "metrics": metrics, "engine_stats": dict(engine.stats)}
    if workload == "pressure":
        # When did the LAST steady stream get its first token? A stream that has not
        # started has no inter-token gap, so a late start flatters the gap metric.
        trial["steady_start_ms"] = max(
            payload["commit_ms"][str(r["request_id"])][0] for r in requests if r.get("steady")
        )
    if save_raw:
        trial.update(payload)
    if save_trace and getattr(engine, "trace", None):
        trial["trace"] = engine.trace
    del engine
    gc.collect()
    return trial


def med(trials, getter):
    return statistics.median(getter(t) for t in trials)


def summarize(workload, results):
    """results: {name: [trial, ...]} -> printed table and summary dict."""
    base = results["baseline"]
    primary = (lambda t: t["metrics"]["p95_ttft_ms"]) if workload == "burst" else (
        lambda t: t["metrics"]["p95_worst_inter_token_gap_ms"]
    )
    B = med(base, primary)
    B_ttft = med(base, lambda t: t["metrics"]["p95_ttft_ms"])
    B_make = med(base, lambda t: t["metrics"]["makespan_ms"])

    header = f"{'config':>10} {'exact':>5} {'ttft_p95':>9} {'makespan':>9}"
    if workload == "pressure":
        header += f" {'gap_p95':>8} {'steady4th':>9}"
    header += f" {'urgent':>6} {'prefill':>7} {'srpt':>5} {'eng_gap':>8} {'F_ms':>5} {'guards':>6} {'est/20':>6}"
    print(f"\n=== {workload.upper()}  (baseline primary = {B:.1f} ms) ===")
    print(header)

    summary = {}
    for name, trials in results.items():
        exact_all = all(t["metrics"]["exact_request_fraction"] == 1.0 for t in trials)
        ttft = med(trials, lambda t: t["metrics"]["p95_ttft_ms"])
        make = med(trials, lambda t: t["metrics"]["makespan_ms"])
        T = med(trials, primary)

        guards = make <= GUARD * B_make
        if workload == "pressure":
            guards = guards and ttft <= GUARD * B_ttft
        eligible = exact_all and guards
        est = 20 * min(1.0, B / (2 * max(0.001, T))) if eligible else 0.0

        st = lambda key: med(trials, lambda t: t["engine_stats"][key])
        row = f"{name:>10} {'yes' if exact_all else 'NO':>5} {ttft:9.0f} {make:9.0f}"
        if workload == "pressure":
            row += f" {T:8.0f} {med(trials, lambda t: t['steady_start_ms']):9.0f}"
        row += (
            f" {st('urgent_decodes'):6.0f} {st('prefills_over_decoders'):7.0f}"
            f" {st('srpt_decodes'):5.0f} {st('max_token_gap_ms'):8.0f}"
            f" {st('max_gap_forwards'):5.0f}"
            f" {'ok' if guards else 'FAIL':>6} {est:6.2f}"
        )
        print(row)
        summary[name] = {
            "exact_all_trials": exact_all,
            "median_p95_ttft_ms": ttft,
            "median_makespan_ms": make,
            "median_primary_ms": T,
            "guards_ok": guards,
            "estimated_points_out_of_20": est,
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--budgets", default="2.2,3.3,5.5,8.9,15.6,inf", help="stall budgets in forwards (or ms:<N>), comma separated")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--workload", choices=("all", "burst", "pressure"), default="all")
    ap.add_argument("--out", type=Path, default=Path("results/stall_sweep.json"))
    ap.add_argument("--save-raw", action="store_true", help="keep token_ids and commit_ms per trial")
    ap.add_argument("--save-trace", action="store_true", help="keep the per-forward scheduler trace")
    args = ap.parse_args()

    data = bd.load_inputs(args.inputs)
    model, tokenizer = bd.load_model()
    context = bd.create_context(model, tokenizer)

    names = ["baseline"] + parse_budgets(args.budgets)
    workloads = ("burst", "pressure") if args.workload == "all" else (args.workload,)

    out: dict[str, Any] = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "target_revision": bd.MODEL_REVISION,
        },
        "budgets": names,
        "workloads": {},
    }

    totals: dict[str, float] = {}
    for workload in workloads:
        requests = data[workload]
        print(f"\nOracle for {workload} ({len(requests)} requests)...")
        oracle = bd.build_oracle(model, context.device, requests)

        results: dict[str, list] = {name: [] for name in names}
        for trial_index in range(args.trials):
            for name in names:
                print(f"  {workload} trial {trial_index + 1}/{args.trials} config={name}", flush=True)
                results[name].append(
                    run_trial(context, name, workload, requests, oracle, args.save_raw, args.save_trace)
                )

        summary = summarize(workload, results)
        out["workloads"][workload] = {"summary": summary, "trials": results}
        for name, row in summary.items():
            totals[name] = totals.get(name, 0.0) + row["estimated_points_out_of_20"]

    if len(workloads) == 2:
        print("\n=== COMBINED estimate (Burst + Pressure, /40) ===")
        for name, pts in sorted(totals.items(), key=lambda kv: -kv[1]):
            print(f"{name:>10} {pts:6.2f}")
        out["combined_estimate_out_of_40"] = totals

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out.resolve()}")


if __name__ == "__main__":
    main()