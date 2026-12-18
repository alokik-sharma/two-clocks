"""Pure-Python replica of the engine's scheduling decisions, every forward costing F ms."""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
import math, random, statistics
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

if __name__ == "__main__":
    for kind, tr in (("burst", public_burst()), ("pressure", public_pressure())):
        print(kind, "reference", simulate(tr, kind, None))
        for B in (3.5, 4.5, 5.5, 6.5, 7.5, 8.5, math.inf):
            print(kind, B, simulate(tr, kind, {"B": B}))
