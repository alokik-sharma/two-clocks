"""GATE 3 - full-forward CUDA-graph decode: bit-identical to the model's own 1-token forward, and faster?

Run on the Colab T4 from the folder with public-inputs.json and graph_decode.py:

    python gate_cudagraph_full.py                 # full gate
    python gate_cudagraph_full.py --tiny          # CPU plumbing check (graphs OFF, tiny random model)

Tests (all comparisons are torch.equal on the FULL logits vector, not just the argmax):
  A. sequential  : prefill like the engine (128-token chunks), then decode --steps tokens with the model's own forward
                   (eager oracle) and with GraphedDecoder from a deep copy of the same cache; logits equal at every
                   step, and the final KV cache equal bit for bit in every layer.
  B. interleaved : --interleave requests decoded round robin, in a shuffled order, through ONE GraphedDecoder, so its
                   static buffers are reused by requests at different positions; every step compared with the oracle.
  C. rotary table: the precomputed cos/sin rows equal what rotary_emb returns for that single position.
  D. timing      : ms per decode step (with the argmax sync the engine does) eager vs graphed, and CPU enqueue time.
PASS = zero mismatches in A, B, C and a saving of at least --min-saving-ms per step. Any mismatch means: do not use it.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import copy
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from gate_cudagraph import load
from graph_decode import GraphedDecoder

CHUNK = 128


def kv_of(cache):
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return [(l.keys, l.values) for l in layers]
    return list(zip(cache.key_cache, cache.value_cache))


def prefill(model, device, prompt):
    cache, logits = None, None
    with torch.inference_mode():
        for s in range(0, len(prompt), CHUNK):
            ids = torch.tensor([prompt[s:s + CHUNK]], dtype=torch.long, device=device)
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[0, -1, :]
    return cache, int(torch.argmax(logits, dim=-1).item())


def eager_step(model, device, cache, tok):
    ids = torch.tensor([[tok]], dtype=torch.long, device=device)
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    return out.past_key_values, out.logits[0, -1, :]


def load_prompts(path: Path, n: int, vocab: int, tiny: bool):
    if path.is_file() and not tiny:
        data = json.loads(path.read_text(encoding="utf-8"))
        seen, prompts = set(), []
        for r in data["burst"] + data["pressure"]:
            key = tuple(r["prompt_ids"])
            if key not in seen:
                seen.add(key)
                prompts.append(list(r["prompt_ids"]))
        return prompts[:n]
    g = torch.Generator().manual_seed(5)
    return [torch.randint(1, vocab, (40 + 53 * i % 400,), generator=g).tolist() for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--interleave", type=int, default=4)
    ap.add_argument("--timing-steps", type=int, default=60)
    ap.add_argument("--min-saving-ms", type=float, default=8.0)
    args = ap.parse_args()

    model, device = load(args.tiny)
    cuda = device == "cuda"
    use_graph = cuda and not args.tiny
    vocab = model.config.vocab_size
    prompts = load_prompts(args.inputs, args.n_prompts, vocab, args.tiny)
    print(f"device={device} graphs={'on' if use_graph else 'OFF (plumbing check)'} prompts={len(prompts)} "
          f"steps={args.steps} attn_impl={getattr(model.config, '_attn_implementation', None)}")

    t0 = time.perf_counter()
    dec = GraphedDecoder(model, use_graph, max_pos=2048)
    if cuda:
        torch.cuda.synchronize()
    print(f"built decoder (capture {'incl.' if use_graph else 'n/a'}) in {time.perf_counter() - t0:.1f}s")
    bad = {"A_logits": 0, "A_kv": 0, "A_token": 0, "B_logits": 0, "C_rot": 0}
    checked = {"A": 0, "B": 0, "C": 0}

    with torch.inference_mode():
        # ---- C: rotary table vs direct
        for p in sorted(set([0, 1, 5, 127, 128, 300, 767, 800, 1023, 2047] + random.Random(0).sample(range(2048), 60))):
            c, s = model.model.rotary_emb(dec.H, torch.tensor([[p]], device=device))
            checked["C"] += 1
            if not (torch.equal(c, dec.cos_tab[:, p:p + 1]) and torch.equal(s, dec.sin_tab[:, p:p + 1])):
                bad["C_rot"] += 1

        # ---- A: sequential
        for pi, prompt in enumerate(prompts):
            cache_e, t1 = prefill(model, device, prompt)
            cache_g = copy.deepcopy(cache_e)
            tok_e = tok_g = t1
            for step in range(args.steps):
                cache_e, le = eager_step(model, device, cache_e, tok_e)
                le = le.clone()
                lg = dec(cache_g, tok_g).clone()
                checked["A"] += 1
                if not torch.equal(le, lg):
                    bad["A_logits"] += 1
                    if bad["A_logits"] == 1:
                        d = float((le.float() - lg.float()).abs().max())
                        print(f"  MISMATCH prompt {pi} (len {len(prompt)}) step {step}: max|dlogit|={d:.3e}")
                tok_e, tok_g = int(le.argmax()), int(lg.argmax())
                if tok_e != tok_g:
                    bad["A_token"] += 1
                    tok_g = tok_e  # resync so one flip is counted once
            for li, ((ke, ve), (kg, vg)) in enumerate(zip(kv_of(cache_e), kv_of(cache_g))):
                if not (torch.equal(ke, kg) and torch.equal(ve, vg)):
                    bad["A_kv"] += 1
            print(f"A prompt {pi + 1}/{len(prompts)} (len {len(prompt)}): logits bad {bad['A_logits']}, kv bad {bad['A_kv']}", flush=True)

        # ---- B: interleaved requests through one decoder
        rng = random.Random(1)
        R = min(args.interleave, len(prompts))
        reqs = []
        for prompt in prompts[:R]:
            cache, t1 = prefill(model, device, prompt)
            ref_cache, toks, logits = copy.deepcopy(cache), [t1], []
            for _ in range(args.steps):
                ref_cache, l = eager_step(model, device, ref_cache, toks[-1])
                logits.append(l.clone())
                toks.append(int(l.argmax()))
            reqs.append({"cache": cache, "toks": toks, "logits": logits, "i": 0})
        live = list(reqs)
        while live:
            rng.shuffle(live)
            for r in list(live):
                lg = dec(r["cache"], r["toks"][r["i"]])
                checked["B"] += 1
                if not torch.equal(lg, r["logits"][r["i"]]):
                    bad["B_logits"] += 1
                r["i"] += 1
                if r["i"] == args.steps:
                    live.remove(r)
        print(f"B interleaved: {checked['B']} steps over {R} requests, logits bad {bad['B_logits']}")

        # ---- D: timing
        cache0, t1 = prefill(model, device, prompts[0])
        n = args.timing_steps
        ce, cg = copy.deepcopy(cache0), copy.deepcopy(cache0)
        def timed(fn):
            wall, enq = [], []
            for _ in range(n + 10):
                if cuda:
                    torch.cuda.synchronize()
                a = time.perf_counter()
                tok = fn()
                b = time.perf_counter()
                tok = int(tok)  # the engine's argmax(...).item() sync
                c = time.perf_counter()
                wall.append((c - a) * 1e3)
                enq.append((b - a) * 1e3)
            return statistics.median(wall[10:]), statistics.median(enq[10:])
        st = {"e": ce, "g": cg, "te": t1, "tg": t1}
        def f_graph():
            l = dec(st["g"], int(st["tg"]))
            st["tg"] = l.argmax()
            return st["tg"]
        def f_eager2():
            st["e"], l = eager_step(model, device, st["e"], int(st["te"]))
            st["te"] = l.argmax()
            return st["te"]
        ew, ee = timed(f_eager2)
        gw, ge = timed(f_graph)
    saving = ew - gw
    print(f"\n=== D. timing, ms per decode step (median of {n}) ===")
    print(f"eager : wall {ew:.2f}  (CPU enqueue {ee:.2f})")
    print(f"graph : wall {gw:.2f}  (CPU enqueue {ge:.2f})")
    print(f"saving: {saving:.2f} ms per step ({100 * saving / ew:.0f}%), speedup x{ew / gw:.2f}")

    total_bad = sum(bad.values())
    print(f"\nchecked: A {checked['A']} steps (logits bad {bad['A_logits']}, token flips {bad['A_token']}, kv layers bad {bad['A_kv']}), "
          f"B {checked['B']} steps (bad {bad['B_logits']}), C {checked['C']} rotary rows (bad {bad['C_rot']})")
    ok = total_bad == 0 and (not use_graph or saving >= args.min_saving_ms)
    print("GATE 3:", "PASS" if ok else "FAIL", "(plumbing check only)" if not use_graph else f"(mismatches={total_bad}, saving={saving:.1f} ms)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
