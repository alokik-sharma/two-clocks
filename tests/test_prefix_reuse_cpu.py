"""CPU tests for chunk-aligned prefix reuse (tiny random Qwen2, fp32).

    python -m pytest tests/test_prefix_reuse_cpu.py

Checks, in order:
  1. PrefixStore logic (hash chain, last-chunk rule, collisions, dominated entries, LRU).
  2. Bitwise: KV rebuilt from a snapshot gives bit-identical logits to computing from scratch.
  3. End to end: engines with prefix reuse emit exactly the single-request oracle's tokens on
     repeated prompts, shared prefixes, near matches, 1-token and non-aligned prompts,
     more requests than slots, and a store small enough to force eviction.
  4. Hit counts equal an independent pure-Python prediction.
  5. No state is shared between engine objects.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import sys
from dataclasses import dataclass

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import submission as S
from submission import InferenceEngine, KVSnapshot, PrefixStore, StallBudgetEngine

CHUNK = 128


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


def rand_tokens(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, 300, (n,), generator=g).tolist()


def oracle_one(model, prompt, n):
    cache, logits = None, None
    with torch.inference_mode():
        for s in range(0, len(prompt), CHUNK):
            out = model(input_ids=torch.tensor([prompt[s:s + CHUNK]]), past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[:, -1, :]
        toks = [int(logits.argmax(-1))]
        while len(toks) < n:
            out = model(input_ids=torch.tensor([[toks[-1]]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            toks.append(int(out.logits[:, -1, :].argmax(-1)))
    return toks


def run_engine(engine, reqs):
    out = {r["request_id"]: [] for r in reqs}

    def emit(rid, tok):
        out[rid].append(tok)

    engine.step(list(reqs), emit)
    for _ in range(200000):
        if all(len(out[r["request_id"]]) == r["output_tokens"] for r in reqs):
            return out
        engine.step([], emit)
    raise RuntimeError("engine did not finish")


# ---------------------------------------------------------------- 1. store logic
def test_store_logic():
    c = 4
    store = PrefixStore(chunk_size=c, max_tokens=10**6)
    a = list(range(1, 13))  # 3 chunks
    assert store.lookup(a, 2) is None
    e = store.add(a, "A")
    assert e is not None and e.n_chunks == 3
    # exact repeat: capped by max_chunks, which the engine sets to (len-1)//chunk
    hit = store.lookup(a, (len(a) - 1) // c)
    assert hit is not None and hit[1] == 2, hit
    # shares 2 chunks then diverges
    b = a[:8] + [99, 98, 97, 96, 95]
    hit = store.lookup(b, 10)
    assert hit is not None and hit[1] == 2
    # diverges inside the first chunk
    assert store.lookup([1, 2, 3, 77] + a[4:], 10) is None
    # prompt shorter than one chunk can never hit
    assert store.lookup(a[:3], 10) is None
    # a prefix of something stored adds nothing; a longer extension replaces the shorter entry
    assert store.add(a[:8], "A8") is None
    longer = a + [50, 51, 52, 53]
    store.add(longer, "L")
    assert len(store._entries) == 1 and store._entries[0].payload == "L"
    assert store.stats["dominated_removed"] == 1
    # collision guard: a hash function that maps everything to 0 must never give a wrong hit
    bad = PrefixStore(chunk_size=c, max_tokens=10**6, hash_fn=lambda parent, toks: 0)
    bad.add(a, "A")
    assert bad.lookup([9, 9, 9, 9] + a[4:], 10) is None and bad.stats["collisions"] == 1
    # LRU eviction keeps the most recently used entry
    small = PrefixStore(chunk_size=c, max_tokens=8)
    x, y, z = [1] * 4, [2] * 4, [3] * 4
    small.add(x, "x"); small.add(y, "y")
    small.lookup(x, 1)  # x becomes most recent
    small.add(z, "z")
    assert small.lookup(y, 1) is None and small.lookup(x, 1) is not None and small.lookup(z, 1) is not None
    print("store logic: ok")


# ---------------------------------------------------------------- 2. bitwise roundtrip
def test_bitwise_roundtrip(model):
    prompt = rand_tokens(300, 7)
    with torch.inference_mode():
        cache = None
        for s in range(0, 300, CHUNK):
            out = model(input_ids=torch.tensor([prompt[s:s + CHUNK]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        scratch_logits = out.logits.clone()
        snap = KVSnapshot(cache, 256)
        for reuse_chunks in (1, 2):
            c2 = snap.to_cache(reuse_chunks * CHUNK)
            assert c2.get_seq_length() == reuse_chunks * CHUNK
            logits = None
            for s in range(reuse_chunks * CHUNK, 300, CHUNK):
                o = model(input_ids=torch.tensor([prompt[s:s + CHUNK]]), past_key_values=c2, use_cache=True)
                c2, logits = o.past_key_values, o.logits
            assert torch.equal(logits, scratch_logits), f"reuse of {reuse_chunks} chunk(s) changed the logits"
        # a snapshot is a private copy: growing the source cache afterwards cannot change it
        before = [(k.clone(), v.clone()) for k, v in snap.layers]
        model(input_ids=torch.tensor([[5]]), past_key_values=cache, use_cache=True)
        assert all(torch.equal(k, k0) and torch.equal(v, v0) for (k, v), (k0, v0) in zip(snap.layers, before))
    print("bitwise roundtrip: ok")


# ---------------------------------------------------------------- 3 + 4. end to end
def scenario():
    A = rand_tokens(300, 1)
    near130 = list(A); near130[130] = (A[130] % 299) + 1
    near5 = list(A); near5[5] = (A[5] % 299) + 1
    specs = [  # (id, prompt, output_tokens, expected reused chunks)
        ("A", A, 5, 0),
        ("B", A[:256] + rand_tokens(44, 2), 4, 2),  # shares 2 chunks
        ("C", list(A), 6, 2),  # exact repeat: last chunk still computed
        ("D", A[:128] + rand_tokens(72, 3), 3, 1),
        ("E", A[:128], 4, 0),  # one chunk exactly: it holds the last token
        ("F", A[:256], 5, 1),  # two chunks exactly: reuse 1, compute the last
        ("G", rand_tokens(500, 4), 4, 0),
        ("H", near130, 5, 1),  # near match: first chunk only
        ("I", near5, 4, 0),  # diverges inside chunk 0
        ("J", [17], 3, 0),  # 1-token prompt
        ("K", A[:129], 4, 1),  # reuse 1 chunk, then a 1-token chunk
        ("L", rand_tokens(127, 5), 2, 0),
        ("M", rand_tokens(500, 4), 3, 3),  # exact repeat of G (500 tokens): (499)//128 = 3
    ]
    return [dict(request_id=i, arrival_ms=0.0, prompt_ids=p, output_tokens=n) for i, p, n, _ in specs], {i: e for i, _, _, e in specs}


def test_end_to_end(model):
    reqs, expected_hits = scenario()
    oracle = {r["request_id"]: oracle_one(model, r["prompt_ids"], r["output_tokens"]) for r in reqs}
    configs = {
        "stall 5.5 + prefix": lambda: StallBudgetEngine(Ctx(model), stall_budget_forwards=5.5, prefix_reuse=True),
        "stall 6.5 + prefix": lambda: StallBudgetEngine(Ctx(model), stall_budget_forwards=6.5, prefix_reuse=True),
        "stall inf + prefix": lambda: StallBudgetEngine(Ctx(model), stall_budget_forwards=float("inf"), prefix_reuse=True),
        "reference + prefix": lambda: InferenceEngine(Ctx(model), skip_lm_head_nonfinal=True, prefix_reuse=True),
        "tiny store (evicts)": lambda: StallBudgetEngine(Ctx(model), stall_budget_forwards=5.5, prefix_reuse=True,
                                                         prefix_max_tokens=256),
    }
    for name, make in configs.items():
        eng = make()
        got = run_engine(eng, reqs)
        bad = [rid for rid in oracle if got[rid] != oracle[rid]]
        assert not bad, f"{name}: tokens differ from the oracle for {bad}"
        hits = {r["request_id"]: eng.prefix_hits_by_request.get(r["request_id"], 0) for r in reqs}
        if name != "tiny store (evicts)":
            wrong = {k: (hits[k], v) for k, v in expected_hits.items() if hits[k] != v}
            assert not wrong, f"{name}: (got, expected) reused chunks differ: {wrong}"
        s = eng.stats
        print(f"{name:>20}: exact; reused chunks {s['prefix_hit_chunks']:2d} in {s['prefix_hit_requests']} requests, "
              f"stored {s['prefix_registered']}, prefill forwards {s['prefill_forwards']}")
    # no-reuse engine: same tokens, more prefill forwards
    plain = StallBudgetEngine(Ctx(model), stall_budget_forwards=5.5, prefix_reuse=False)
    got = run_engine(plain, reqs)
    assert all(got[r] == oracle[r] for r in oracle)
    with_reuse = StallBudgetEngine(Ctx(model), stall_budget_forwards=5.5, prefix_reuse=True)
    run_engine(with_reuse, reqs)
    saved = plain.stats["prefill_forwards"] - with_reuse.stats["prefill_forwards"]
    assert saved == with_reuse.stats["prefix_hit_chunks"], (saved, with_reuse.stats["prefix_hit_chunks"])
    print(f"prefill forwards without reuse {plain.stats['prefill_forwards']}, with reuse "
          f"{with_reuse.stats['prefill_forwards']} (saved {saved} = reused chunks)")


# ---------------------------------------------------------------- 5. isolation
def test_isolation(model):
    class FakeCtx(Ctx):
        pass

    e1 = S.make_engine(FakeCtx(model), "optimized")
    e2 = S.make_engine(FakeCtx(model), "optimized")
    assert e1.prefix_store is not e2.prefix_store and e1.prefix_store.total_tokens == 0
    reqs = [dict(request_id="x", arrival_ms=0.0, prompt_ids=rand_tokens(300, 9), output_tokens=2)]
    run_engine(e1, reqs)
    assert e1.prefix_store.total_tokens > 0 and e2.prefix_store.total_tokens == 0
    e3 = S.make_engine(FakeCtx(model), "optimized")
    assert e3.prefix_store.total_tokens == 0
    assert S.make_engine(FakeCtx(model), "ablation").prefix_store is None
    assert S.make_engine(FakeCtx(model), "stall:6.5:noprefix").prefix_store is None
    assert S.make_engine(FakeCtx(model), "stall:6.5").prefix_store is not None
    print("isolation and variant parsing: ok")


def main():
    model = tiny_model()
    test_store_logic()
    test_bitwise_roundtrip(model)
    test_end_to_end(model)
    test_isolation(model)
    print("\nALL PREFIX-REUSE TESTS PASSED")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print("\nFAILED:", exc)
        sys.exit(1)
