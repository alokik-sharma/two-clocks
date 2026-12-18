"""Policy search for the stall-budget scheduler on a pure-Python simulator (no torch, no GPU).

Every forward costs F=45 ms, one request per forward, 8 slots, 128-token chunks. The simulator reproduces
test_stall_budget_cpu.py and check_policy_vs_sim.py exactly. Traces are drawn at random from the official
envelope; scores use the real formula and guards (a guard failure scores 0).

    python policy_search.py screen 400 40     # sample 400 random policies, score on 40 traces/family
    python policy_search.py validate 250      # re-score the best on 250 fresh traces + ablate each ingredient

Policy keys: B (budget in forwards), dyn (budget floor = #decoders + dyn), slotpref (when requests wait for a
slot and all slots are busy, decode the stream with the fewest tokens left), wp (max forwards the oldest prefill
may wait), pforder ('fifo'|'short' = fewest chunks left first), upick ('overdue'|'short' among overdue streams).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import math, random, itertools, statistics, sys, json, time
from collections import deque


CH = 128
def nchunks(n): return -(-n // CH)

class R:
    __slots__ = ("id","arr","plen","chunks","out","steady","done_chunks","gen","last_fwd","phase","commits","sched","hit","enq_fwd")
    def __init__(s, id, arr, plen, out, steady=False):
        s.id, s.arr, s.plen, s.out, s.steady = id, arr, plen, out, steady
        s.chunks = nchunks(plen); s.done_chunks = 0; s.gen = 0; s.last_fwd = 0
        s.phase = "prefill"; s.commits = []; s.sched = arr; s.hit = 0; s.enq_fwd = 0

def p95(v):
    v = sorted(v); return v[math.ceil(0.95*len(v))-1]

def simulate(trace, kind, policy, F=45.0, max_active=8):
    """trace: list of (arrival_ms, plen, out, steady). policy: None = reference order, else dict."""
    reqs = [R(f"r{i}", a, p, o, s) for i, (a, p, o, s) in enumerate(trace)]
    if kind == "pressure":
        pending = [r for r in reqs if not r.steady]; initial = [r for r in reqs if r.steady]
    else:
        pending = list(reqs); initial = []
    pending.sort(key=lambda r: r.arr)
    waiting, active = deque(), []
    t, fwd, trigger = 0.0, 0, None
    first = True
    consec = 0

    def commit(r):
        nonlocal trigger
        r.gen += 1; r.commits.append(t); r.last_fwd = fwd
        r.phase = "done" if r.gen == r.out else "decode"
        if kind == "pressure" and r.steady and r.gen == 4 and trigger is None:
            trigger = t
    for _ in range(500000):
        arrivals = []
        if kind == "pressure":
            if first:
                for r in initial: r.sched = 0.0; arrivals.append(r)
                first = False
            if trigger is not None:
                for r in list(pending):
                    if trigger + r.arr <= t:
                        r.sched = trigger + r.arr; arrivals.append(r); pending.remove(r)
        else:
            for r in list(pending):
                if r.arr <= t: arrivals.append(r); pending.remove(r)
        for r in arrivals: r.enq_fwd = fwd
        waiting.extend(arrivals)
        while len(active) < max_active and waiting: active.append(waiting.popleft())
        t_before = t
        if policy is None:  # reference order
            dec = [r for r in active if r.phase == "decode"]
            for r in dec:
                t += F; fwd += 1; commit(r)
            active = [r for r in active if r.phase != "done"]
            while len(active) < max_active and waiting: active.append(waiting.popleft())
            pre = [r for r in active if r.phase == "prefill"]
            if pre:
                r = pre[0]; t += F; fwd += 1; r.done_chunks += 1
                if r.done_chunks == r.chunks: commit(r)
            active = [r for r in active if r.phase != "done"]
        else:
            dec = [r for r in active if r.phase == "decode"]
            pre = [r for r in active if r.phase == "prefill"]
            act = None; req = None
            B, tier, cap = policy["B"], policy.get("tier", 0.0), policy.get("cap", None)
            if policy.get("dyn") is not None: B = max(B, len(dec) + policy["dyn"])
            wp, slotpref = policy.get("wp"), policy.get("slotpref", False)
            pforder, upick = policy.get("pforder", "fifo"), policy.get("upick", "overdue")
            if cap is not None and pre and dec and consec >= cap:
                act, req = "prefill", pre[0]
            if act is None and wp is not None and pre and dec and (fwd - pre[0].enq_fwd) > wp:
                act, req = "prefill", pre[0]   # max-wait guarantee for the oldest prefill
            if act is None and dec:
                urgent = []
                for rank, r in enumerate(dec):
                    slack = (fwd - r.last_fwd) + 2.0 - (B + tier * rank)
                    if slack > 0: urgent.append((slack, r))
                if urgent:
                    if upick == "short":   # among overdue streams finish the one with the fewest tokens left
                        req = min(urgent, key=lambda x: (x[1].out - x[1].gen, -x[0]))[1]
                    else:
                        req = max(urgent, key=lambda x: x[0])[1]
                    act = "dec"
            if act is None and slotpref and dec and waiting and len(active) >= max_active:
                act, req = "dec", min(dec, key=lambda r: (r.out - r.gen, r.last_fwd))   # free a slot sooner
            if act is None and pre:
                act = "prefill"
                req = min(pre, key=lambda r: (r.chunks - r.done_chunks, r.enq_fwd)) if pforder == "short" else pre[0]
            if act is None and dec: act, req = "dec", min(dec, key=lambda r: (r.out - r.gen, r.last_fwd))
            if req is not None:
                t += F; fwd += 1
                if act == "prefill":
                    req.done_chunks += 1; consec = 0
                    if req.done_chunks == req.chunks: commit(req)
                else:
                    consec += 1; commit(req)
                active = [r for r in active if r.phase != "done"]
        if all(r.gen == r.out for r in reqs): break
        if t == t_before and not arrivals:
            nxt = [ (trigger + r.arr) if kind == "pressure" else r.arr for r in pending ] if (kind != "pressure" or trigger is not None) else []
            if nxt: t = min(nxt)
            else: t += 1.0
    else: raise RuntimeError("no finish")
    ttft = [r.commits[0] - r.sched for r in reqs]
    out = dict(ttft=p95(ttft), make=max(r.commits[-1] for r in reqs) - min(r.sched for r in reqs))
    if kind == "pressure":
        gaps = [max(b - a for a, b in zip(r.commits, r.commits[1:])) for r in reqs if r.steady]
        out["gap"] = p95(gaps); out["steady_start"] = max(r.commits[0] for r in reqs if r.steady)
    return out

def public_burst():
    rows = [(0,[128,512,512,256]),(80,[128,512,256]),(160,[512,128,256]),(240,[512,128])]
    return [(t, L, 24, False) for t, lens in rows for L in lens]
def public_pressure():
    tr = [(0, 128, 48, True) for _ in range(4)]
    tr += [(off, 768, 16, False) for off in (0,0,40,40,100,100,160,160)]
    return tr



def rand_burst(rng):
    n = rng.randint(4, 24)
    mode = rng.choice(["rows", "uniform", "zero"])
    if mode == "rows":
        k = rng.randint(2, 5); arr = [80 * (i % k) for i in range(n)]
    elif mode == "uniform": arr = [rng.randint(0, 2000) for _ in range(n)]
    else: arr = [0] * n
    lens = rng.choice(["mix", "pow"])
    out = rng.choice([24, None])
    tr = []
    for a in arr:
        p = rng.randint(1, 768) if lens == "mix" else rng.choice([128, 256, 512, 768])
        tr.append((a, p, out or rng.randint(8, 64), False))
    return sorted(tr, key=lambda x: x[0])

def rand_pressure(rng):
    steady = [(0, rng.choice([128, rng.randint(16, 256)]), rng.randint(12, 64), True) for _ in range(4)]
    m = rng.randint(1, 20)
    offs = [0] + [rng.randint(0, 300) for _ in range(m - 1)]
    lens = rng.choice(["long", "mix"])
    others = [(o, rng.choice([512, 768]) if lens == "long" else rng.randint(1, 768), rng.randint(1, 32), False) for o in offs]
    return steady + others

def score(kind, ref, got):
    guards = got["make"] <= 1.25 * ref["make"]
    if kind == "pressure":
        guards = guards and got["ttft"] <= 1.25 * ref["ttft"]
        if got["steady_start"] > 2 * max(ref["steady_start"], 200): return 0.0  # starved steady streams: artifact, reject
        B, T = ref["gap"], got["gap"]
    else:
        B, T = ref["ttft"], got["ttft"]
    return 20 * min(1.0, B / (2 * max(0.001, T))) if guards else 0.0

def make_set(n, seed):
    rng = random.Random(seed)
    tr = {"burst": [rand_burst(rng) for _ in range(n)], "pressure": [rand_pressure(rng) for _ in range(n)]}
    ref = {k: [simulate(t, k, None) for t in v] for k, v in tr.items()}
    return tr, ref

def evaluate(pol, tr, ref):
    out = {}
    for k in ("burst", "pressure"):
        s = [score(k, r, simulate(t, k, pol)) for t, r in zip(tr[k], ref[k])]
        out[k] = (statistics.mean(s), sum(1 for x in s if x == 0) / len(s))
    return out

def objective(o):  # mean sum, minus a risk penalty for guard failures (a zero costs a whole trace)
    return o["burst"][0] + o["pressure"][0] - 10 * (o["pressure"][1] + o["burst"][1])

SPACE = dict(B=[4.5, 5.5, 6.5, 7.5, 8.5, 9.5], wp=[None, 6, 10, 16, 30], slotpref=[False, True],
             pforder=["fifo", "short"], upick=["overdue", "short"], dyn=[None, 0, 1])
def sample(rng): return {k: rng.choice(v) for k, v in SPACE.items()}
def has_length_features(p): return p["slotpref"] or p["pforder"] == "short" or p["upick"] == "short"



def validate(n):
    rows = json.load(open("screen.json"))
    top = [p for _, p in rows[:20]]
    best_nolen = next(p for _, p in rows if not has_length_features(p))
    win = dict(top[0])
    cands = [("fixed B=6.5", {"B": 6.5}), ("fixed B=7.5", {"B": 7.5}), ("WINNER", win),
             ("winner - slotpref", {**win, "slotpref": False}), ("winner - dyn", {**win, "dyn": None}),
             ("winner, B=6.5", {**win, "B": 6.5}), ("winner, B=7.5", {**win, "B": 7.5}),
             ("best WITHOUT length features", best_nolen)]
    tr, ref = make_set(n, 202)
    pub_ref = {"burst": simulate(public_burst(), "burst", None), "pressure": simulate(public_pressure(), "pressure", None)}
    print(f"held-out: {n} random traces per family")
    print(f"{'policy':30s} {'burst':>6} {'press':>6} {'sum':>6} {'zero%':>5} | public B/P")
    for name, p in cands:
        o = evaluate(p, tr, ref)
        pb = score("burst", pub_ref["burst"], simulate(public_burst(), "burst", p))
        pp = score("pressure", pub_ref["pressure"], simulate(public_pressure(), "pressure", p))
        print(f"{name:30s} {o['burst'][0]:6.2f} {o['pressure'][0]:6.2f} {o['burst'][0]+o['pressure'][0]:6.2f} "
              f"{(o['pressure'][1]+o['burst'][1])*50:5.1f} | {pb:4.1f} {pp:4.1f}")


if __name__ == "__main__":
    stage = sys.argv[1]
    t0 = time.time()
    if stage == "screen":
        n_cfg, n_tr = int(sys.argv[2]), int(sys.argv[3])
        tr, ref = make_set(n_tr, 101)
        rng = random.Random(7); seen, rows = set(), []
        while len(rows) < n_cfg:
            p = sample(rng); key = json.dumps(p, sort_keys=True)
            if key in seen: continue
            seen.add(key); o = evaluate(p, tr, ref); rows.append((objective(o), p, o))
            if time.time() - t0 > 240: break
        rows.sort(key=lambda r: -r[0])
        json.dump([(r[0], r[1]) for r in rows], open("screen.json", "w"))
        print(f"screened {len(rows)} configs in {time.time()-t0:.0f}s")
        for obj, p, o in rows[:8]:
            print(f"{obj:6.2f} b={o['burst'][0]:5.2f} p={o['pressure'][0]:5.2f} z={o['pressure'][1]*100:3.0f}% {p}")
    elif stage == "validate":
        validate(int(sys.argv[2]))
