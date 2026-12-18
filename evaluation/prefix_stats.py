"""How much 128-aligned prefix sharing do the practice workloads contain?

    python prefix_stats.py                       # reads public-inputs.json
    python prefix_stats.py --inputs public-inputs.json --forward-ms 45

Pure Python, no torch. Requests are taken in arrival order (Burst: arrival_ms then file order;
Pressure: the steady streams first, then the long prompts by offset), and a request may reuse the
longest 128-aligned prefix shared with any EARLIER request, capped by the engine's own rule: the
chunk that holds the prompt's last token is always recomputed, i.e. at most (len - 1) // 128
chunks. Because prefill runs oldest-first, an earlier request has finished prefilling before a
later one starts, so this is what the engine's store can actually serve (unless the store evicts).
The "hit chunks" printed here should equal stats['prefix_hit_chunks'] in a run.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

CHUNK = 128


def common_chunks(a: list[int], b: list[int]) -> int:
    """Number of leading whole 128-token chunks that a and b share."""
    n = min(len(a), len(b)) // CHUNK
    for i in range(n):
        if a[i * CHUNK:(i + 1) * CHUNK] != b[i * CHUNK:(i + 1) * CHUNK]:
            return i
    return n


def analyse(name: str, reqs: list[dict], forward_ms: float) -> dict:
    order = sorted(range(len(reqs)), key=lambda i: (reqs[i]["arrival_ms"], i))
    seen: list[list[int]] = []
    rows, tot_chunks, tot_hit, tot_decode = [], 0, 0, 0
    cross_first = 0
    for rank, i in enumerate(order):
        r = reqs[i]
        p = r["prompt_ids"]
        chunks = -(-len(p) // CHUNK)
        cap = (len(p) - 1) // CHUNK
        best = max((min(common_chunks(p, q), cap) for q in seen), default=0)
        if seen and len(p) >= CHUNK and any(common_chunks(p, q) >= 1 for q in seen) and best == 0:
            cross_first += 1  # shares chunk 0 but the cap forbids reuse (single-chunk prompt)
        rows.append((r["request_id"], r["arrival_ms"], len(p), chunks, best))
        tot_chunks += chunks
        tot_hit += best
        tot_decode += r["output_tokens"] - 1
        seen.append(p)
    total_fwd = tot_chunks + tot_decode
    print(f"\n=== {name}: {len(reqs)} requests ===")
    print(f"{'request':>10} {'arrival':>8} {'tokens':>7} {'chunks':>6} {'reusable':>8}")
    for rid, arr, n, ch, hit in rows:
        print(f"{rid:>10} {arr:8.0f} {n:7d} {ch:6d} {hit:8d}")
    print(f"prefill chunk forwards: {tot_chunks}, reusable: {tot_hit} ({100 * tot_hit / max(1, tot_chunks):.0f}% of prefill)")
    print(f"decode forwards: {tot_decode}; reusable chunks are {100 * tot_hit / max(1, total_fwd):.1f}% of all forwards"
          f" (~{tot_hit * forward_ms / 1000:.2f} s of work at {forward_ms:.0f} ms/forward)")
    distinct = len({tuple(r['prompt_ids'][:CHUNK]) for r in reqs if len(r["prompt_ids"]) >= CHUNK})
    print(f"distinct first chunks among prompts of >=128 tokens: {distinct}")
    return {"chunks": tot_chunks, "reusable": tot_hit, "decode": tot_decode}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--forward-ms", type=float, default=45.0)
    args = ap.parse_args()
    data = json.loads(args.inputs.read_text(encoding="utf-8"))
    for name in ("burst", "pressure"):
        analyse(name, data[name], args.forward_ms)


if __name__ == "__main__":
    main()
