"""Print the report's measurement table from results/practice.json (medians over the three trials).

    python summarize_results.py [results/practice.json]

Columns follow the report outline: exact-request fraction (lowest over trials), makespan, Burst p95 TTFT,
Pressure p95 TTFT and p95 worst gap, peak allocated MiB. If the trials carry ``engine_stats`` (see README),
the main scheduler / cache counters are printed too.
"""
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import json
import statistics as st
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/practice.json")
data = json.loads(path.read_text(encoding="utf-8"))
print("environment:", {k: data["environment"].get(k) for k in ("gpu", "torch", "transformers", "target_revision")})
COUNTERS = ("urgent_decodes", "slot_decodes", "srpt_decodes", "prefills_over_decoders", "max_gap_forwards",
            "prefix_hit_chunks", "graph_decodes", "prefill_forwards", "decode_forwards")

for wl in ("burst", "pressure"):
    block = data["workloads"].get(wl)
    if not block:
        continue
    print(f"\n=== {wl} (medians of {len(next(iter(block.values()))['trials'])} trials) ===")
    base = {}
    for variant, rec in block.items():
        m = [t["metrics"] for t in rec["trials"]]
        row = {
            "exact(min)": min(x["exact_request_fraction"] for x in m),
            "makespan_ms": st.median(x["makespan_ms"] for x in m),
            "p95_ttft_ms": st.median(x["p95_ttft_ms"] for x in m),
            "peak_MiB": st.median(t["peak_allocated_mib"] for t in rec["trials"]),
        }
        if wl == "pressure":
            row["p95_gap_ms"] = st.median(x["p95_worst_inter_token_gap_ms"] for x in m)
        base.setdefault("baseline", row) if variant == "baseline" else None
        print(f"{variant:10s} " + "  ".join(f"{k}={v:.3f}" if k == "exact(min)" else f"{k}={v:.1f}" for k, v in row.items()))
        if variant != "baseline" and "baseline" in base:
            b = base["baseline"]
            key = "p95_ttft_ms" if wl == "burst" else "p95_gap_ms"
            print(f"{'':10s} vs baseline: primary metric {100 * (row[key] / b[key] - 1):+.1f}%, makespan {100 * (row['makespan_ms'] / b['makespan_ms'] - 1):+.1f}%"
                  + (f", p95 TTFT {100 * (row['p95_ttft_ms'] / b['p95_ttft_ms'] - 1):+.1f}%" if wl == "pressure" else "")
                  + f"  | points ~ {20 * min(1, b[key] / (2 * max(0.001, row[key]))):.1f}/20")
        stats = [t.get("engine_stats") for t in rec["trials"] if t.get("engine_stats")]
        if stats:
            print(f"{'':10s} counters (median): " + ", ".join(f"{c}={st.median(s.get(c, 0) for s in stats):g}" for c in COUNTERS if any(c in s for s in stats)))
