"""GATE 4 - graphed decode vs the model's own 1-token forward at EVERY cache length, bit for bit.

    python gate_graph_lengths.py                 # T4: cache lengths 1..832 (768-token prompt + 64 outputs), 2 tokens each
    python gate_graph_lengths.py --max-len 400   # shorter
    python gate_graph_lengths.py --tiny          # CPU plumbing check (graphs OFF, tiny random model)

The graphed segments have fixed shapes and attention stays on the model's own sdpa path, so cache length
should not matter; this proves it for every length a valid trace can reach, including every alignment
(multiples of 8, 128 and the odd lengths in between). Each length: deep-copy one cache, run the model's
forward on one copy and GraphedDecoder on the other, compare the FULL logits and the whole KV cache.
PASS = zero mismatches. Any mismatch means do not ship the graphed decode.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl  # repo root on sys.path: run from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

from submission import GraphedDecoder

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
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for l in layers:
            l.keys = l.keys[:, :, :n, :].contiguous()
            l.values = l.values[:, :, :n, :].contiguous()
    else:
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = cache.key_cache[i][:, :, :n, :].contiguous()
            cache.value_cache[i] = cache.value_cache[i][:, :, :n, :].contiguous()
    assert cache.get_seq_length() == n


def source_tokens(path: Path, vocab: int, n: int) -> list[int]:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        pool = [t for r in data["pressure"] + data["burst"] for t in r["prompt_ids"]]
        ids = [t % vocab for t in pool]
    else:
        g = torch.Generator().manual_seed(5)
        ids = torch.randint(1, vocab, (n,), generator=g).tolist()
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--tokens-per-length", type=int, default=2)
    args = ap.parse_args()

    model, device = load(args.tiny)
    use_graph = device == "cuda"
    vocab = model.config.vocab_size
    max_len = args.max_len or (160 if args.tiny else 832)
    toks = source_tokens(args.inputs, vocab, max_len + 8)
    print(f"device={device} graphs={'on' if use_graph else 'OFF (plumbing check)'} lengths 1..{max_len}")

    bad, checked = [], 0
    with torch.inference_mode():
        gd = GraphedDecoder(model, use_graph, max_pos=2048)
        full = None
        for s in range(0, max_len, CHUNK):
            ids = torch.tensor([toks[s:min(s + CHUNK, max_len)]], dtype=torch.long, device=device)
            full = model(input_ids=ids, past_key_values=full, use_cache=True).past_key_values
        for p in range(1, max_len + 1):
            base = copy.deepcopy(full)
            truncate_cache(base, p)
            for j in range(args.tokens_per_length):
                tok = toks[(p * 7 + j * 131) % len(toks)]
                c_ref, c_gr = copy.deepcopy(base), copy.deepcopy(base)
                out = model(input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                            past_key_values=c_ref, use_cache=True)
                ref = out.logits[0, -1, :].clone()
                got = gd(c_gr, tok).clone()
                ok = torch.equal(ref, got) and all(
                    torch.equal(a, c) and torch.equal(b, d)
                    for (a, b), (c, d) in zip(kv_of(out.past_key_values), kv_of(c_gr)))
                checked += 1
                if not ok:
                    bad.append((p, tok))
            if p % 100 == 0 or p == max_len:
                print(f"  length {p}: checked {checked}, mismatches {len(bad)}", flush=True)
    print(f"\nchecked {checked} (length, token) cases; mismatches {len(bad)}" + (f"; first {bad[:10]}" if bad else ""))
    print("GATE 4:", "PASS" if not bad else "FAIL", "(plumbing check only)" if not use_graph else "")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
