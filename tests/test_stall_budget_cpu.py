"""CPU check of the stall-budget engine: exactness + scheduling under a fake clock.

Uses a tiny random Qwen2 (fp32, CPU). Every model forward advances a fake clock by
45 ms, so the table below is an idealised "every forward costs 45 ms" simulation of
the practice traces, not a T4 measurement.

    python test_stall_budget_cpu.py
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import math
import sys
from dataclasses import dataclass

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from submission import InferenceEngine, StallBudgetEngine

F = 0.045  # seconds per forward; main() changes it to test host-speed scaling


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t


class Timed:
    """Wrap a callable model so each forward advances the fake clock."""

    def __init__(self, fn, clock):
        self.fn, self.clock = fn, clock

    def __call__(self, **kw):
        out = self.fn(**kw)
        self.clock.t += F  # module-level F, read at call time
        return out


@dataclass
class Ctx:
    target: object
    device: str = "cpu"
    eos_id: int = 0
    max_active: int = 8


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=300, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    return Qwen2ForCausalLM(cfg).eval()


def oracle_one(model, prompt, n, chunk=128):
    cache, logits = None, None
    with torch.inference_mode():
        for s in range(0, len(prompt), chunk):
            out = model(input_ids=torch.tensor([prompt[s:s + chunk]]), past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[:, -1, :]
        toks = [int(logits.argmax(-1))]
        while len(toks) < n:
            out = model(input_ids=torch.tensor([[toks[-1]]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            toks.append(int(out.logits[:, -1, :].argmax(-1)))
    return toks


def prompt(length, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, 300, (length,), generator=g).tolist()


def burst_requests():
    rows = [(0, [128, 512, 512, 256]), (80, [128, 512, 256]), (160, [512, 128, 256]), (240, [512, 128])]
    reqs, i = [], 0
    for t, lens in rows:
        for L in lens:
            reqs.append(dict(request_id=f"b{i}", arrival_ms=float(t), prompt_ids=prompt(L, i), output_tokens=24))
            i += 1
    return reqs


def pressure_requests():
    reqs = [dict(request_id=f"s{i}", arrival_ms=0.0, prompt_ids=prompt(128, 100 + i), output_tokens=48, steady=True)
            for i in range(4)]
    for j, off in enumerate([0, 0, 40, 40, 100, 100, 160, 160]):
        reqs.append(dict(request_id=f"l{j}", arrival_ms=float(off), prompt_ids=prompt(768, 200 + j), output_tokens=16))
    return reqs


def replay(engine, clock, requests, pressure):
    steady = {r["request_id"] for r in requests if r.get("steady")}
    pending = sorted([r for r in requests if not r.get("steady")], key=lambda r: r["arrival_ms"])
    initial = [r for r in requests if r.get("steady")] if pressure else []
    if not pressure:
        initial = []
    commits, sched, trigger = {}, {}, [None]
    budgets = {r["request_id"]: r["output_tokens"] for r in requests}

    def emit(rid, tok):
        commits.setdefault(rid, []).append((tok, clock.t * 1e3))
        if rid in steady and len(commits[rid]) == 4 and trigger[0] is None:
            trigger[0] = clock.t * 1e3

    released = set()
    first = True
    for _ in range(200000):
        now_ms = clock.t * 1e3
        arrivals = []
        if pressure:
            if first:
                for r in initial:
                    arrivals.append(dict(r, arrival_ms=0.0)); sched[r["request_id"]] = 0.0
                first = False
            if trigger[0] is not None:
                for r in list(pending):
                    t = trigger[0] + r["arrival_ms"]
                    if t <= now_ms:
                        arrivals.append(dict(r, arrival_ms=t)); sched[r["request_id"]] = t; pending.remove(r)
        else:
            for r in list(pending):
                if r["arrival_ms"] <= now_ms:
                    arrivals.append(r); sched[r["request_id"]] = r["arrival_ms"]; pending.remove(r)
        before = clock.t
        engine.step(arrivals, emit)
        done = all(len(commits.get(rid, [])) == budgets[rid] for rid in budgets)
        if done:
            break
        if clock.t == before and not arrivals:  # idle: jump to the next release
            if pressure and trigger[0] is not None and pending:
                clock.t = (trigger[0] + pending[0]["arrival_ms"]) / 1e3
            elif not pressure and pending:
                clock.t = pending[0]["arrival_ms"] / 1e3
            else:
                clock.t += 0.001
    else:
        raise RuntimeError("replay did not finish")
    return commits, sched


def nearest_rank_p95(v):
    v = sorted(v)
    return v[math.ceil(0.95 * len(v)) - 1]


def metrics(requests, commits, sched, pressure):
    ttft = [commits[r["request_id"]][0][1] - sched[r["request_id"]] for r in requests]
    makespan = max(c[-1][1] for c in commits.values()) - min(sched.values())
    out = dict(ttft=nearest_rank_p95(ttft), makespan=makespan)
    if pressure:
        gaps = []
        for r in requests:
            if r.get("steady"):
                t = [c[1] for c in commits[r["request_id"]]]
                gaps.append(max(b - a for a, b in zip(t, t[1:])))
        out["gap"] = nearest_rank_p95(gaps)
        out["steady_start"] = max(commits[r["request_id"]][0][1] for r in requests if r.get("steady"))
    return out


def run_config(model, requests, pressure, label, oracle):
    clock = FakeClock()
    ctx = Ctx(model)
    if label == "reference":
        eng = InferenceEngine(ctx, skip_lm_head_nonfinal=True, clock=clock.now)
    else:
        wall = label.startswith("ms:")  # legacy wall-clock policy, ms converted at 45 ms/forward
        budget = float(label[3:]) / 45.0 if wall else float(label)
        eng = StallBudgetEngine(ctx, stall_budget_forwards=budget, wall_clock=wall, clock=clock.now, record_trace=True)
    eng.model = Timed(eng.model, clock)
    eng.base_model = Timed(eng.base_model, clock)
    commits, sched = replay(eng, clock, requests, pressure)
    exact = all([t for t, _ in commits[r["request_id"]]] == oracle[r["request_id"]] for r in requests)
    return eng, exact, metrics(requests, commits, sched, pressure)


def main():
    model = tiny_model()
    ok = True
    for name, reqs, pressure in (("burst", burst_requests(), False), ("pressure", pressure_requests(), True)):
        oracle = {r["request_id"]: oracle_one(model, r["prompt_ids"], r["output_tokens"]) for r in reqs}
        print(f"\n== {name} (fake clock, 45 ms/forward) ==")
        print(f"{'config':>10} {'exact':>5} {'ttft_p95':>9} {'makespan':>9}" + (f" {'gap_p95':>8} {'lastSteady1st':>13}" if pressure else "")
              + f" {'urgent':>6} {'prefOverDec':>11} {'srpt':>5}")
        for label in ("reference", "3.5", "4.5", "5.5", "6.5", "7.5", "8.5", "inf"):
            eng, exact, m = run_config(model, reqs, pressure, label, oracle)
            ok &= exact
            s = eng.stats
            print(f"{label:>10} {'yes' if exact else 'NO':>5} {m['ttft']:9.0f} {m['makespan']:9.0f}"
                  + (f" {m['gap']:8.0f} {m['steady_start']:13.0f}" if pressure else "")
                  + f" {s['urgent_decodes']:6d} {s['prefills_over_decoders']:11d} {s['srpt_decodes']:5d}")

    # Hand-checkable decision test: 2 decoders, one prefill waiting, budget 150 ms.
    clock = FakeClock()
    eng = StallBudgetEngine(Ctx(model), stall_budget_forwards=150.0 / 45.0, clock=clock.now, record_trace=True)
    eng.model, eng.base_model = Timed(eng.model, clock), Timed(eng.base_model, clock)
    reqs = [dict(request_id="a", arrival_ms=0.0, prompt_ids=prompt(10, 1), output_tokens=6),
            dict(request_id="b", arrival_ms=0.0, prompt_ids=prompt(10, 2), output_tokens=6),
            dict(request_id="c", arrival_ms=0.0, prompt_ids=prompt(300, 3), output_tokens=3)]
    eng.step(reqs, lambda *_: None)
    for _ in range(14):
        eng.step([], lambda *_: None)
    seq = [(a, r) for _, a, r, *_ in eng.trace]
    print("\ndecision trace (budget 150 ms):", seq)
    # a, b prefill; at t=90 ms a's age is 45 ms (45 + 2*45 = 135 <= 150) so c's first chunk runs;
    # at t=135 ms a's age is 90 ms (180 > 150) so a, then b, are decoded before c's next chunk.
    expected = [("prefill", "a"), ("prefill", "b"), ("prefill", "c"), ("decode_urgent", "a"),
                ("decode_urgent", "b"), ("prefill", "c")]
    assert seq[:6] == expected, seq[:6]

    # Host-speed scaling: same budget in forwards, a 45 ms host and a 70 ms host.
    global F
    reqs = pressure_requests()
    oracle = {r["request_id"]: oracle_one(model, r["prompt_ids"], r["output_tokens"]) for r in reqs}
    print("\n== host-speed scaling, pressure, budget 5.5 forwards (gap in units of one forward) ==")
    print(f"{'host F':>7} {'policy':>14} {'exact':>5} {'gap_p95':>8} {'gap/F':>6} {'lastSteady1st/F':>15} {'gapF':>8}")
    for F in (0.045, 0.070):
        for label, name in (("5.5", "forwards 5.5"), ("ms:250", "wall 250 ms")):
            eng, exact, m = run_config(model, reqs, True, label, oracle)
            ok &= exact
            print(f"{F*1e3:7.0f} {name:>14} {'yes' if exact else 'NO':>5} {m['gap']:8.0f} {m['gap']/(F*1e3):6.2f}"
                  f" {m['steady_start']/(F*1e3):15.1f} {eng.stats['max_gap_forwards']:8.0f}")
    F = 0.045

    print("\nALL EXACT" if ok else "\nFAILURE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()