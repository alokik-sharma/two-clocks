"""GATE 5 - CUDA-graphed full prefill chunk: bit-identical to the model's own chunk forward, and faster?

Run on the Colab T4 next to the NEW submission.py (it contains GraphedChunk) and gate_cudagraph.py:

    python gate_prefill_graph.py                 # full gate, a few minutes
    python gate_prefill_graph.py --tiny          # CPU plumbing check (graphs OFF, tiny random model)

What is graphed: every FULL 128-token chunk that follows a non-empty cache (per layer a QKV+rotary graph and an
MLP graph over static [1,128,H] buffers; attention, cache update, o_proj and the residual add stay eager; a final
full chunk also graphs final-norm + lm_head over all 128 rows, as the model's own forward computes them).
The first chunk of a prompt and partial chunks run through the model itself, exactly as before.

Tests (torch.equal, never allclose):
  A. sequential   : prompts of many lengths (multiples of 128, partial tails, 128..768); the engine's chunking with the model's
                    forward (reference) vs the same chunking with graphed full chunks; after EVERY chunk the KV cache of all 28
                    layers must be equal; the final chunk's logits equal (all 128 rows when the final chunk is full); then
                    DECODE_STEPS tokens decoded from both caches (reference: model forward, graphed: GraphedDecoder) must give
                    equal logits (this also proves the cache the graphed path leaves behind is a valid, equal cache).
  B. interleaved  : chunks of several requests AND decode steps of an older request alternate (shuffled) through one
                    GraphedChunk + one GraphedDecoder: static buffers reused across requests and positions.
  C. rotary       : the table slice cos/sin[p:p+128] equals rotary_emb for those positions, p over many values.
  D. timing       : ms per full chunk, eager (model.model forward, no lm_head) vs graphed, with a GPU sync after each.
PASS = zero mismatches in A, B, C and a saving of at least --min-saving-ms per chunk.
Also prints the extra GPU memory the 57 captured graphs cost and the capture time.
Any mismatch means: do not enable graphed prefill (DEFAULT_GRAPH_PREFILL stays False).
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
from submission import GraphedChunk, GraphedDecoder

CHUNK = 128


def kv_of(cache):
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return [(l.keys, l.values) for l in layers]
    return list(zip(cache.key_cache, cache.value_cache))


def kv_equal(a, b) -> int:
    return sum(0 if (torch.equal(ka, kb) and torch.equal(va, vb)) else 1 for (ka, va), (kb, vb) in zip(kv_of(a), kv_of(b)))


def eager_chunk(model, device, cache, ids, final):
    t = torch.tensor([ids], dtype=torch.long, device=device)
    if final:
        out = model(input_ids=t, past_key_values=cache, use_cache=True)
        return out.past_key_values, out.logits
    out = model.model(input_ids=t, past_key_values=cache, use_cache=True)
    return out.past_key_values, None


def graph_chunk(model, gc, device, cache, ids, final):
    ok = (cache is not None and len(ids) == CHUNK and (not final or gc.tail is not None)
          and cache.get_seq_length() + CHUNK <= gc.max_pos)
    if not ok:
        return eager_chunk(model, device, cache, ids, final) + (False,)
    t = torch.tensor([ids], dtype=torch.long, device=device)
    logits = gc(cache, t, final)
    return cache, (logits.clone() if final else None), True


def chunks_of(prompt):
    return [prompt[s:s + CHUNK] for s in range(0, len(prompt), CHUNK)]


def make_prompts(path: Path, vocab: int, tiny: bool, extra: int):
    rng = random.Random(7)
    lens = [128, 129, 256, 257, 300, 384, 500, 640, 700, 768, 767, 512]
    prompts = []
    if path.is_file() and not tiny:
        data = json.loads(path.read_text(encoding="utf-8"))
        seen = set()
        for r in data["burst"] + data["pressure"]:
            k = tuple(r["prompt_ids"])
            if k not in seen:
                seen.add(k)
                prompts.append(list(r["prompt_ids"]))
    lens = lens + [rng.randint(130, 768) for _ in range(extra)]
    for n in lens:
        prompts.append([rng.randrange(1, vocab) for _ in range(n)])
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--extra-prompts", type=int, default=8)
    ap.add_argument("--decode-steps", type=int, default=8)
    ap.add_argument("--timing-reps", type=int, default=25)
    ap.add_argument("--min-saving-ms", type=float, default=4.0)
    args = ap.parse_args()

    model, device = load(args.tiny)
    cuda = device == "cuda"
    use_graph = cuda and not args.tiny
    vocab = model.config.vocab_size
    prompts = make_prompts(args.inputs, vocab, args.tiny, args.extra_prompts if not args.tiny else 3)
    if args.tiny:
        prompts = [p for p in prompts if len(p) <= 400][:8]
    print(f"device={device} graphs={'on' if use_graph else 'OFF (plumbing check)'} prompts={len(prompts)} "
          f"attn_impl={getattr(model.config, '_attn_implementation', None)}")

    if cuda:
        torch.cuda.synchronize()
        mem0 = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    gc = GraphedChunk(model, use_graph, rows=CHUNK, max_pos=2048, with_tail=True)
    dec = GraphedDecoder(model, use_graph, max_pos=2048)
    if cuda:
        torch.cuda.synchronize()
        print(f"built chunk + decode graphs in {time.perf_counter() - t0:.1f}s, extra GPU memory "
              f"{(torch.cuda.memory_allocated() - mem0) / 2**20:.0f} MiB (chunk+decode graphs together)")

    bad = {"A_kv": 0, "A_logits": 0, "A_dec": 0, "B_kv": 0, "B_dec": 0, "C_rot": 0}
    seen = {"A_chunks": 0, "A_graphed": 0, "A_dec": 0, "B_chunks": 0, "B_dec": 0, "C": 0}

    with torch.inference_mode():
        # ---- C: rotary table slices
        for p in sorted(set(list(range(0, 2048 - CHUNK + 1, CHUNK)) + [1, 5, 127, 129, 300, 769, 1000, 1919]
                            + random.Random(0).sample(range(0, 2048 - CHUNK + 1), 40))):
            c, s = model.model.rotary_emb(gc.H, torch.arange(p, p + CHUNK, device=device)[None])
            seen["C"] += 1
            if not (torch.equal(c, gc.cos_tab[:, p:p + CHUNK]) and torch.equal(s, gc.sin_tab[:, p:p + CHUNK])):
                bad["C_rot"] += 1

        # ---- A: sequential, engine chunking, graphed full chunks vs the model's own forward
        for pi, prompt in enumerate(prompts):
            ch = chunks_of(prompt)
            ce = cg = None
            last_e = last_g = None
            for k, ids in enumerate(ch):
                final = k == len(ch) - 1
                ce, le = eager_chunk(model, device, ce, ids, final)
                cg, lg, used = graph_chunk(model, gc, device, cg, ids, final)
                seen["A_chunks"] += 1
                seen["A_graphed"] += int(used)
                nb = kv_equal(ce, cg)
                if nb:
                    bad["A_kv"] += 1
                    print(f"  MISMATCH KV: prompt {pi} (len {len(prompt)}) chunk {k} layers differing={nb} graphed={used}")
                if final:
                    last_e, last_g = le, lg
                    same = torch.equal(le, lg)  # all rows: full final chunk -> [1,128,V]; partial -> [1,n,V]
                    if not same:
                        bad["A_logits"] += 1
                        d = float((le.float() - lg.float()).abs().max())
                        print(f"  MISMATCH logits: prompt {pi} (len {len(prompt)}) max|d|={d:.3e}")
            tok_e = int(last_e[0, -1].argmax())
            tok_g = int(last_g[0, -1].argmax())
            for _ in range(args.decode_steps):
                out = model(input_ids=torch.tensor([[tok_e]], device=device), past_key_values=ce, use_cache=True)
                ce, l_e = out.past_key_values, out.logits[0, -1]
                l_g = dec(cg, tok_g)
                seen["A_dec"] += 1
                if not torch.equal(l_e, l_g):
                    bad["A_dec"] += 1
                tok_e, tok_g = int(l_e.argmax()), int(l_e.argmax())  # follow the reference token so one flip counts once
            print(f"A prompt {pi + 1}/{len(prompts)} len {len(prompt):4d}: chunks {len(ch)}, "
                  f"bad so far kv {bad['A_kv']} logits {bad['A_logits']} dec {bad['A_dec']}", flush=True)

        # ---- B: interleave chunk steps of several requests + decode steps of an older request, shuffled
        rng = random.Random(3)
        pool = [p for p in prompts if len(p) >= 2 * CHUNK][:4]
        reqs = []
        for ids in pool:
            ch = chunks_of(ids)
            reqs.append({"ch": ch, "k": 0, "ce": None, "cg": None, "le": None, "lg": None})
        old_ids = prompts[0] if len(prompts[0]) >= 2 else pool[0]
        oe = ocg = None
        for k, ids in enumerate(chunks_of(old_ids)):
            final = k == len(chunks_of(old_ids)) - 1
            oe, le = eager_chunk(model, device, oe, ids, final)
            ocg, lg, _ = graph_chunk(model, gc, device, ocg, ids, final)
        tok = int(le[0, -1].argmax())
        old = {"ce": oe, "cg": ocg, "tok": tok, "n": 0}
        live = list(reqs)
        while live or old["n"] < 24:
            actions = [("chunk", r) for r in live] + ([("dec", old)] * 2 if old["n"] < 24 else [])
            kind, r = rng.choice(actions)
            if kind == "chunk":
                k, final = r["k"], r["k"] == len(r["ch"]) - 1
                r["ce"], le = eager_chunk(model, device, r["ce"], r["ch"][k], final)
                r["cg"], lg, _ = graph_chunk(model, gc, device, r["cg"], r["ch"][k], final)
                seen["B_chunks"] += 1
                if final and not torch.equal(le, lg):
                    bad["B_kv"] += 1
                r["k"] += 1
                if r["k"] == len(r["ch"]):
                    bad["B_kv"] += kv_equal(r["ce"], r["cg"]) > 0
                    live.remove(r)
            else:
                out = model(input_ids=torch.tensor([[old["tok"]]], device=device), past_key_values=old["ce"], use_cache=True)
                old["ce"], l_e = out.past_key_values, out.logits[0, -1]
                l_g = dec(old["cg"], old["tok"])
                seen["B_dec"] += 1
                bad["B_dec"] += int(not torch.equal(l_e, l_g))
                old["tok"] = int(l_e.argmax())
                old["n"] += 1
        print(f"B interleaved: {seen['B_chunks']} chunks + {seen['B_dec']} decode steps, bad kv/logits {bad['B_kv']}, bad decode {bad['B_dec']}")

        # ---- D: timing, one full non-final chunk after a 256-token cache (position 256..383), sync after each
        base = None
        ids0 = prompts[0][:256] if len(prompts[0]) >= 256 else [p for p in prompts if len(p) >= 256][0][:256]
        for k, ids in enumerate(chunks_of(ids0)):
            base, _ = eager_chunk(model, device, base, ids, False)
        chunk_ids = [random.Random(9).randrange(1, vocab) for _ in range(CHUNK)]
        t_ids = torch.tensor([chunk_ids], dtype=torch.long, device=device)
        ew, gw, ee, ge = [], [], [], []
        for rep in range(args.timing_reps + 5):
            for which in ("e", "g"):
                c = copy.deepcopy(base)
                if cuda:
                    torch.cuda.synchronize()
                a = time.perf_counter()
                if which == "e":
                    model.model(input_ids=t_ids, past_key_values=c, use_cache=True)
                else:
                    gc(c, t_ids, False)
                b = time.perf_counter()
                if cuda:
                    torch.cuda.synchronize()
                d = time.perf_counter()
                if rep >= 5:
                    (ew if which == "e" else gw).append((d - a) * 1e3)
                    (ee if which == "e" else ge).append((b - a) * 1e3)
    em, gm = statistics.median(ew), statistics.median(gw)
    saving = em - gm
    print(f"\n=== D. timing, ms per full non-final chunk (median of {args.timing_reps}) ===")
    print(f"eager : wall {em:.2f}  (CPU enqueue {statistics.median(ee):.2f})")
    print(f"graph : wall {gm:.2f}  (CPU enqueue {statistics.median(ge):.2f})")
    print(f"saving: {saving:.2f} ms per chunk ({100 * saving / em:.0f}%), speedup x{em / gm:.2f}")

    total_bad = sum(bad.values())
    print(f"\nchecked: A {seen['A_chunks']} chunks ({seen['A_graphed']} through graphs; kv bad {bad['A_kv']}, logits bad {bad['A_logits']}), "
          f"{seen['A_dec']} decode steps after (bad {bad['A_dec']}); B {seen['B_chunks']}+{seen['B_dec']} steps "
          f"(bad {bad['B_kv'] + bad['B_dec']}); C {seen['C']} rotary slices (bad {bad['C_rot']})")
    ok = total_bad == 0 and (not use_graph or saving >= args.min_saving_ms)
    print("GATE 5:", "PASS" if ok else "FAIL",
          "(plumbing check only)" if not use_graph else f"(mismatches={total_bad}, saving={saving:.1f} ms)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
