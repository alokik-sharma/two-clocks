"""GATE 2 - speculative decoding with token-lookup drafts: is it exact, and is it worth it?

Run on the Colab T4 from the folder that has public-inputs.json:

    python gate_specdec.py                       # real model, public prompts, a few minutes
    python gate_specdec.py --tiny                # CPU plumbing check with a tiny random model

Idea: a forward costs ~45 ms whatever its shape, so verifying k drafted tokens in one forward costs
the same as decoding 1. Drafts come from prompt lookup (copy what followed the last n-gram earlier in
the context); no draft model. The catch is exactness: a multi-token forward uses different kernels
than the oracle's 1-token forward, so its logits and the KV it writes can differ in the last bits.

Three measurements, all against the single-request oracle (128-token chunked prefill, greedy 1-token decode):
  A. POTENTIAL  tokens per forward that lookup drafting would reach (accept/reject uses the true argmax).
  B. NUMERIC    teacher-forced: feed the oracle's own next tokens as a w-token window and compare
                (1) per-row argmax with the oracle's tokens and (2) the KV written with the KV the
                1-token path wrote, bit for bit.
  C. END TO END run real speculative decode (verify, accept, roll back rejected KV) and compare every
                emitted sequence with the oracle.
PASS = zero mismatching sequences in C for every window (B explains why, if not). Only a clean PASS on
many sequences makes this safe to build; a single flip on a hidden trace zeroes that trace's latency points.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

TARGET = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
CHUNK = 128


def load(tiny: bool):
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

    if tiny:
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
        return Qwen2ForCausalLM(cfg).eval(), "cpu"
    kw = dict(revision=REVISION, attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.float16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(TARGET, torch_dtype=torch.float16, **kw)
    return model.to("cuda").eval(), "cuda"


def kv_of(cache):
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return [(l.keys, l.values) for l in layers]
    return list(zip(cache.key_cache, cache.value_cache))


def truncate_cache(cache, n):
    """Keep the first n positions (does not rely on Cache.crop, whose meaning changed across versions)."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for l in layers:
            l.keys = l.keys[:, :, :n, :].contiguous()
            l.values = l.values[:, :, :n, :].contiguous()
    else:
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i][:, :, :n, :].contiguous()
            cache.value_cache[i] = cache.value_cache[i][:, :, :n, :].contiguous()
    assert cache.get_seq_length() == n, (cache.get_seq_length(), n)


def prefill(model, device, prompt):
    cache, logits = None, None
    for s in range(0, len(prompt), CHUNK):
        ids = torch.tensor([prompt[s:s + CHUNK]], dtype=torch.long, device=device)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache, logits = out.past_key_values, out.logits[0, -1, :]
    return cache, int(torch.argmax(logits, dim=-1).item())


def oracle(model, device, prompt, n):
    """Single-request oracle. Returns tokens t_1..t_n, snapshots of the cache before feeding t_s
    (every 4 steps), the 1-token KV written when t_s was fed, and the top-1 minus top-2 logit margins."""
    cache, t1 = prefill(model, device, prompt)
    base = copy.deepcopy(cache)
    toks, snaps, step_kv, margins = [t1], {}, {}, {}
    for s in range(1, n):
        if s % 4 == 1:
            snaps[s] = copy.deepcopy(cache)
        ids = torch.tensor([[toks[-1]]], dtype=torch.long, device=device)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        step_kv[s] = [(k[:, :, -1:, :].clone(), v[:, :, -1:, :].clone()) for k, v in kv_of(cache)]
        row = out.logits[0, -1, :]
        top2 = torch.topk(row.float(), 2).values
        margins[s + 1] = float(top2[0] - top2[1])
        toks.append(int(torch.argmax(row, dim=-1).item()))
    return toks, base, snaps, step_kv, margins


def lookup_draft(ctx, max_len, max_ngram=3):
    for n in range(min(max_ngram, len(ctx) - 1), 0, -1):
        tail = ctx[-n:]
        for i in range(len(ctx) - n - 1, -1, -1):
            if ctx[i:i + n] == tail:
                cont = ctx[i + n:i + n + max_len]
                if cont:
                    return cont
    return []


def spec_decode(model, device, prompt, base_cache, t1, n, wmax):
    cache = copy.deepcopy(base_cache)
    gen, forwards, drafted, accepted = [t1], 0, 0, 0
    while len(gen) < n:
        remaining = n - len(gen)
        draft = lookup_draft(prompt + gen, min(wmax - 1, remaining - 1)) if wmax > 1 else []
        base_len = cache.get_seq_length()
        ids = torch.tensor([[gen[-1]] + draft], dtype=torch.long, device=device)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True)
        forwards += 1
        cache = out.past_key_values
        preds = torch.argmax(out.logits[0], dim=-1).tolist()
        acc = 0
        while acc < len(draft) and preds[acc] == draft[acc]:
            acc += 1
        drafted += len(draft)
        accepted += acc
        gen += draft[:acc] + [preds[acc]]
        if acc < len(draft):
            truncate_cache(cache, base_len + 1 + acc)
    return gen, forwards, drafted, accepted


def potential(prompt, toks, wmax):
    """Tokens per forward if drafts are verified against the oracle's own tokens (no numerics involved)."""
    gen, forwards = [toks[0]], 0
    while len(gen) < len(toks):
        remaining = len(toks) - len(gen)
        draft = lookup_draft(prompt + gen, min(wmax - 1, remaining - 1)) if wmax > 1 else []
        acc = 0
        while acc < len(draft) and toks[len(gen) + acc] == draft[acc]:
            acc += 1
        gen += toks[len(gen):len(gen) + acc + 1]
        forwards += 1
    return (len(toks) - 1) / forwards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--n-requests", type=int, default=24)
    ap.add_argument("--out-tokens", type=int, default=64)
    ap.add_argument("--windows", default="2,3,4,6")
    args = ap.parse_args()

    model, device = load(args.tiny)
    windows = [int(w) for w in args.windows.split(",")]
    n = args.out_tokens
    if args.inputs.is_file() and not args.tiny:
        data = json.loads(args.inputs.read_text(encoding="utf-8"))
        seen, prompts = set(), []
        for r in data["burst"] + data["pressure"]:
            key = tuple(r["prompt_ids"])
            if key not in seen:
                seen.add(key)
                prompts.append(list(r["prompt_ids"]))
        prompts = prompts[:args.n_requests]
    else:
        g = torch.Generator().manual_seed(2)
        prompts = []
        for i in range(args.n_requests):
            cyc = torch.randint(1, model.config.vocab_size, (20 + i,), generator=g).tolist()
            prompts.append((cyc * 30)[:60 + 37 * i % 300])
    print(f"device={device} prompts={len(prompts)} out_tokens={n} windows={windows}")

    A = {w: [] for w in windows}
    B = {w: {"rows": 0, "argmax_bad": 0, "windows": 0, "kv_bad_windows": 0} for w in windows}
    C = {w: {"seqs": 0, "bad": 0, "fwd": 0, "tok": 0, "drafted": 0, "accepted": 0, "first_bad": []} for w in windows}
    margins_all = []
    with torch.inference_mode():
        for pi, prompt in enumerate(prompts):
            toks, base, snaps, step_kv, margins = oracle(model, device, prompt, n)
            margins_all += list(margins.values())
            for w in windows:
                A[w].append(potential(prompt, toks, w))
                # ---- B: teacher-forced windows
                for s, snap in snaps.items():
                    if s + w > n:
                        continue
                    cache = copy.deepcopy(snap)
                    ids = torch.tensor([toks[s - 1:s - 1 + w]], dtype=torch.long, device=device)
                    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
                    preds = torch.argmax(out.logits[0], dim=-1).tolist()
                    want = toks[s:s + w]
                    B[w]["rows"] += w
                    B[w]["argmax_bad"] += sum(p != t for p, t in zip(preds, want))
                    B[w]["windows"] += 1
                    kv_bad = False
                    for j in range(w):
                        ref = step_kv.get(s + j)
                        if ref is None:
                            continue
                        for (k, v), (rk, rv) in zip(kv_of(out.past_key_values), ref):
                            pos = k.shape[2] - w + j
                            if not (torch.equal(k[:, :, pos:pos + 1, :], rk) and torch.equal(v[:, :, pos:pos + 1, :], rv)):
                                kv_bad = True
                    B[w]["kv_bad_windows"] += int(kv_bad)
                # ---- C: end to end
                gen, fwd, drafted, accepted = spec_decode(model, device, prompt, base, toks[0], n, w)
                C[w]["seqs"] += 1
                C[w]["fwd"] += fwd
                C[w]["tok"] += n - 1
                C[w]["drafted"] += drafted
                C[w]["accepted"] += accepted
                if gen != toks:
                    C[w]["bad"] += 1
                    C[w]["first_bad"].append(next(i for i, (a, b) in enumerate(zip(gen, toks)) if a != b))
            print(f"prompt {pi + 1}/{len(prompts)} done (len {len(prompt)})", flush=True)

    ms = sorted(margins_all)
    q = lambda f: ms[int(f * (len(ms) - 1))]
    print(f"\noracle top1-top2 logit margin: min {ms[0]:.4f}, p1 {q(0.01):.3f}, p5 {q(0.05):.3f}, median {q(0.5):.2f}")
    print("\n=== A. potential (lookup drafts verified against oracle tokens, no numerics) ===")
    for w in windows:
        print(f"w={w}: tokens per forward {sum(A[w]) / len(A[w]):.2f} (1.00 = no gain)")
    print("\n=== B. teacher-forced numerics: window of w oracle tokens through ONE forward ===")
    for w in windows:
        b = B[w]
        print(f"w={w}: argmax mismatches {b['argmax_bad']}/{b['rows']} rows; windows whose KV differs bitwise from the "
              f"1-token path: {b['kv_bad_windows']}/{b['windows']}")
    print("\n=== C. end to end: speculative decode vs oracle ===")
    ok = True
    for w in windows:
        c = C[w]
        acc = c["accepted"] / max(1, c["drafted"])
        print(f"w={w}: sequences differing from oracle {c['bad']}/{c['seqs']}; tokens/forward {c['tok'] / c['fwd']:.2f}; "
              f"draft acceptance {100 * acc:.0f}%" + (f"; first differing index per bad seq {c['first_bad'][:6]}" if c["bad"] else ""))
        ok &= c["bad"] == 0
    print("\nGATE 2:", "PASS" if ok else "FAIL", "(plumbing check only)" if args.tiny else "")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
