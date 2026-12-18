"""CPU check of make_engine variants (incl. the dyn/slot defaults): every output token must equal the
single-request oracle, and the new rules must actually fire. Tiny random Qwen2, fake 45 ms/forward clock.

    python test_variants_cpu.py
"""
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import sys
import test_stall_budget_cpu as T
from submission import make_engine, make_baseline_engine

VARIANTS = ["optimized", "ablation", "stall:6.5:dyn1:slot", "stall:4.5:dyn1:slot", "stall:6.5", "prefix_only", "sched_ablation",
            "no_graph", "stall:6.5:dyn1:slot:graph", "chunkgraph", "chunkgraph_ablation", "stall:4.5:dyn1:slot:chunk"]  # graph flags are no-ops on CPU: parsing + fallback path


def shared_prefix(reqs):
    """Make some prompts repeat / share leading 128-token chunks so prefix reuse and eviction paths run."""
    base = T.prompt(640, 999)
    out = []
    for i, r in enumerate(reqs):
        r = dict(r)
        if i % 3 == 0 and len(r["prompt_ids"]) >= 256:
            n = len(r["prompt_ids"])
            r["prompt_ids"] = (base[: (n // 128) * 128 - 5] + r["prompt_ids"][-5:])[:n] if n <= 640 else base + r["prompt_ids"][640:]
        out.append(r)
    return out


def run(variant, requests, pressure, model):
    clock = T.FakeClock()
    ctx = T.Ctx(model)
    eng = make_baseline_engine(ctx) if variant == "baseline" else make_engine(ctx, variant)
    eng.model, eng.base_model = T.Timed(eng.model, clock), T.Timed(eng.base_model, clock)  # each forward = 45 ms
    commits, sched = T.replay(eng, clock, requests, pressure)
    return eng, commits, sched


def main():
    model = T.tiny_model()
    bad = 0
    for name, reqs, pressure in (("burst", T.burst_requests(), False), ("pressure", T.pressure_requests(), True),
                                 ("burst+shared", shared_prefix(T.burst_requests()), False),
                                 ("pressure+shared", shared_prefix(T.pressure_requests()), True)):
        want = {r["request_id"]: T.oracle_one(model, r["prompt_ids"], r["output_tokens"]) for r in reqs}
        for v in VARIANTS:
            eng, commits, sched = run(v, reqs, pressure, model)
            ok = all([t for t, _ in commits[rid]] == want[rid] for rid in want)
            m = T.metrics(reqs, commits, sched, pressure)
            st = eng.stats
            print(f"{name:16s} {v:22s} exact={ok!s:5s} ttft={m['ttft']:7.0f} mk={m['makespan']:7.0f}"
                  + (f" gap={m['gap']:5.0f}" if pressure else "         ")
                  + f" urgent={st['urgent_decodes']:3.0f} slot={st['slot_decodes']:3.0f} prefix_chunks={st['prefix_hit_chunks']:3.0f}")
            bad += not ok
    # the new defaults must be what make_engine returns, and the slot rule must have fired somewhere
    eng, *_ = run("optimized", T.burst_requests(), False, model)
    assert eng.stall_budget_forwards == 4.5 and eng.decoder_floor == 1.0 and eng.slot_pressure and eng.prefix_store is not None
    eng, *_ = run("ablation", T.burst_requests(), False, model)
    assert eng.prefix_store is None and eng.slot_pressure
    assert eng.stats["slot_decodes"] > 0, "slot rule never fired on the Burst trace"
    # the graphed-chunk path (manual layer loop, no graphs on CPU) must have run, and the default stays off
    eng, *_ = run("chunkgraph", T.burst_requests(), False, model)
    assert eng.graph_chunk is not None and eng.stats["graph_prefills"] > 0, "chunk path never ran"
    eng, *_ = run("optimized", T.burst_requests(), False, model)
    assert eng.graph_chunk is None and eng.stats["graph_prefills"] == 0, "graphed chunks must be off by default"
    print("\nALL EXACT" if not bad else f"\n{bad} MISMATCHES")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()