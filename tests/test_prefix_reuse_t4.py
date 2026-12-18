"""Exactness check of prefix reuse with the REAL target in FP16 on the T4.

    python test_prefix_reuse_t4.py            # from the folder with submission.py, benchmark_driver.py,
                                              # public-inputs.json

1. Bitwise: logits after rebuilding a cache from a KVSnapshot are torch.equal to logits from scratch.
2. End to end: optimized / ablation / prefix_only emit exactly the single-request oracle's tokens on
   prompts derived from the public inputs: exact repeat, shared prefix, near match, non-aligned lengths.
The public traces may contain little sharing, so this is what exercises the reuse path on real hardware.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import sys
from pathlib import Path

import torch

import benchmark_driver as bd
from submission import KVSnapshot, make_engine

CHUNK = 128


def oracle_one(model, device, prompt, n):
    cache, logits = None, None
    with torch.inference_mode():
        for s in range(0, len(prompt), CHUNK):
            ids = torch.tensor([prompt[s:s + CHUNK]], dtype=torch.long, device=device)
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[0, -1, :]
        toks = [int(torch.argmax(logits, dim=-1).item())]
        while len(toks) < n:
            ids = torch.tensor([[toks[-1]]], dtype=torch.long, device=device)
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            toks.append(int(torch.argmax(out.logits[0, -1, :], dim=-1).item()))
    return toks


def run_engine(engine, reqs):
    out = {r["request_id"]: [] for r in reqs}
    emit = lambda rid, tok: out[rid].append(tok)
    engine.step(list(reqs), emit)
    for _ in range(200000):
        if all(len(out[r["request_id"]]) == r["output_tokens"] for r in reqs):
            return out
        engine.step([], emit)
    raise RuntimeError("engine did not finish")


def main() -> None:
    data = bd.load_inputs(Path("public-inputs.json"))
    model, tokenizer = bd.load_model()
    context = bd.create_context(model, tokenizer)
    device = context.device
    pool = [r["prompt_ids"] for r in data["burst"] + data["pressure"]]
    P = max(pool, key=len)
    other = max((p for p in pool if p[:CHUNK] != P[:CHUNK]), key=len, default=P[::-1])
    vocab = model.config.vocab_size

    # 1. bitwise roundtrip on the real model
    prompt = P[:700]
    with torch.inference_mode():
        cache = None
        for s in range(0, len(prompt), CHUNK):
            ids = torch.tensor([prompt[s:s + CHUNK]], dtype=torch.long, device=device)
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        scratch = out.logits.clone()
        snap = KVSnapshot(cache, 512)
        for k in (1, 2, 3, 4):
            c2 = snap.to_cache(k * CHUNK)
            for s in range(k * CHUNK, len(prompt), CHUNK):
                ids = torch.tensor([prompt[s:s + CHUNK]], dtype=torch.long, device=device)
                o = model(input_ids=ids, past_key_values=c2, use_cache=True)
                c2 = o.past_key_values
            assert torch.equal(o.logits, scratch), f"logits differ after reusing {k} chunk(s)"
    print("bitwise roundtrip on the real FP16 model: ok")

    # 2. end to end
    near = list(P[:700]); near[300] = (near[300] + 1) % vocab
    specs = [
        ("a", P[:700], 12), ("b", P[:512] + other[:128], 8), ("c", list(P[:700]), 10), ("d", P[:256], 6),
        ("e", near, 9), ("f", other[:333], 7), ("g", P[:129], 5), ("h", P[:128], 4), ("i", [17], 3),
        ("j", P[:640] + [5] * 20, 6),
    ]
    reqs = [dict(request_id=i, arrival_ms=0.0, prompt_ids=p, output_tokens=n) for i, p, n in specs]
    oracle = {r["request_id"]: oracle_one(model, device, r["prompt_ids"], r["output_tokens"]) for r in reqs}
    ok = True
    for variant in ("optimized", "ablation", "prefix_only"):
        eng = make_engine(context, variant)
        got = run_engine(eng, reqs)
        bad = [rid for rid in oracle if got[rid] != oracle[rid]]
        s = eng.stats
        print(f"{variant:>12}: {'exact' if not bad else 'MISMATCH ' + str(bad)}; reused chunks {s['prefix_hit_chunks']}, "
              f"prefill forwards {s['prefill_forwards']}, hits {getattr(eng, 'prefix_hits_by_request', {})}")
        ok &= not bad
    print("\nALL EXACT" if ok else "\nFAILURE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
