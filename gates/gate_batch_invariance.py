"""GATE 4 - batch-invariance probe: does a multi-row matmul reproduce the 1-row result bit for bit?

Question: could ONE forward decode several streams (amortizing the weight reads that dominate a decode
step) while every stream still gets EXACTLY the logits the single-request oracle computes?
That needs, for every linear layer, row i of an M-row GEMM == the same row computed alone (M=1).
(RMSNorm, rotary, residual adds are row-wise and attention is per request, so the GEMMs are the question.)
Background: "Defeating Nondeterminism in LLM Inference" (Thinking Machines) - kernels that are not
batch-invariant give a row different numerics depending on how many other rows share the call.

Run on the Colab T4 from the folder with benchmark_driver.py (public-inputs.json is optional):

    python gate_batch_invariance.py                # real model on the T4, ~2-3 min
    python gate_batch_invariance.py --tiny         # CPU plumbing check with a tiny random model

What it does:
  1. Prefills a few prompts and records the REAL decode-time inputs of every linear type
     (q/k/v/o/gate/up/down in layers 0, middle, last; plus lm_head) with forward hooks.
  2. For each module and each M in --ms, stacks M different real decode rows into one [M,1,H] call and
     compares every row with the same row computed alone as [1,1,H] using torch.equal (bitwise).
  3. Prints, per op and M, the percentage of rows that are NOT bit-identical. 0.0 everywhere for some M
     means "an exact M-stream decode GEMM exists for that M" and the next gate (a full batched forward) is
     worth writing. Anything else is the evidence, with numbers, for the report's limits section.
Also prints the max |difference| of the mismatching rows (fp16 ULP-level differences are what flip an argmax
only when the top-2 margin is tiny; the oracle's min margin was 0.0000, so even 1 ULP can matter).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import json
import random
from pathlib import Path

import torch


def load(tiny: bool):
    if tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=192, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
        torch.manual_seed(0)
        m = Qwen2ForCausalLM(cfg).eval()
        return m, "cpu", 300
    import benchmark_driver as bd

    m, _ = bd.load_model()
    return m, "cuda", m.config.vocab_size


def prompts(path: Path, n: int, vocab: int, tiny: bool):
    if path.is_file() and not tiny:
        data = json.loads(path.read_text(encoding="utf-8"))
        seen, out = set(), []
        for r in data["burst"] + data["pressure"]:
            key = tuple(r["prompt_ids"])
            if key not in seen:
                seen.add(key)
                out.append(list(r["prompt_ids"]))
        if len(out) >= n:
            return out[:n]
    rng = random.Random(3)
    return [[rng.randrange(1, vocab) for _ in range(60 + 37 * i)] for i in range(n)]


def target_modules(model):
    layers = model.model.layers
    picks = sorted({0, len(layers) // 2, len(layers) - 1})
    mods = {}
    for li in picks:
        L = layers[li]
        for name, mod in (("q_proj", L.self_attn.q_proj), ("k_proj", L.self_attn.k_proj),
                          ("v_proj", L.self_attn.v_proj), ("o_proj", L.self_attn.o_proj),
                          ("gate_proj", L.mlp.gate_proj), ("up_proj", L.mlp.up_proj),
                          ("down_proj", L.mlp.down_proj)):
            mods[f"L{li}.{name}"] = mod
    mods["lm_head"] = model.lm_head
    return mods


@torch.inference_mode()
def collect_inputs(model, device, prompt_list, decode_steps, mods):
    """Real decode-time inputs: list of [1,1,H] tensors per module, from several requests and steps."""
    rows = {k: [] for k in mods}
    state = {"on": False}
    hooks = []
    for k, mod in mods.items():
        def hook(_m, args, key=k):
            if state["on"]:
                rows[key].append(args[0].detach().clone())  # [1,1,H] during a 1-token decode

        hooks.append(mod.register_forward_pre_hook(hook))
    try:
        for ids in prompt_list:
            cache, logits = None, None
            for s in range(0, len(ids), 128):
                out = model(input_ids=torch.tensor([ids[s:s + 128]], device=device), past_key_values=cache, use_cache=True)
                cache, logits = out.past_key_values, out.logits[0, -1]
            tok = int(torch.argmax(logits))
            state["on"] = True
            for _ in range(decode_steps):
                out = model(input_ids=torch.tensor([[tok]], device=device), past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                tok = int(torch.argmax(out.logits[0, -1]))
            state["on"] = False
    finally:
        for h in hooks:
            h.remove()
    return rows


@torch.inference_mode()
def probe(mods, rows, ms):
    table = {}
    for key, mod in mods.items():
        xs = rows[key]
        single = [mod(x) for x in xs]  # M=1 reference: exactly what the oracle path computes
        for M in ms:
            bad = tot = 0
            worst = 0.0
            for start in range(0, len(xs) - M + 1, M):
                batch = torch.cat(xs[start:start + M], dim=0)  # [M,1,H]
                y = mod(batch)
                for i in range(M):
                    ref = single[start + i]
                    tot += 1
                    if not torch.equal(y[i:i + 1], ref):
                        bad += 1
                        worst = max(worst, float((y[i:i + 1].float() - ref.float()).abs().max()))
            table[(key, M)] = (bad, tot, worst)
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--n-prompts", type=int, default=6)
    ap.add_argument("--decode-steps", type=int, default=24)
    ap.add_argument("--ms", default="1,2,3,4,5,6,7,8", help="M=1 is a control: must show 0.0 or the harness is broken")
    args = ap.parse_args()
    ms = [int(x) for x in args.ms.split(",")]

    model, device, vocab = load(args.tiny)
    mods = target_modules(model)
    plist = prompts(args.inputs, args.n_prompts, vocab, args.tiny)
    print(f"device={device} dtype={next(model.parameters()).dtype} prompts={len(plist)} decode_steps={args.decode_steps}")
    rows = collect_inputs(model, device, plist, args.decode_steps, mods)
    n_rows = len(next(iter(rows.values())))
    print(f"collected {n_rows} real decode rows per module; M values {ms}\n")
    table = probe(mods, rows, ms)

    print("% of rows NOT bit-identical to the same row computed alone (0.0 = exact):")
    print(f"{'module':>16} " + " ".join(f"M={M:<4}" for M in ms))
    ctrl = [k for k in mods if table[(k, 1)][0]] if 1 in ms else []
    if ctrl:
        print(f"HARNESS BROKEN: M=1 control not bit-identical for {ctrl}; ignore the table.")
        return
    all_zero_for = {M: True for M in ms if M != 1}
    for key in mods:
        cells = []
        for M in ms:
            bad, tot, _ = table[(key, M)]
            cells.append(f"{100.0 * bad / max(1, tot):6.1f}")
            if bad and M != 1:
                all_zero_for[M] = False
        print(f"{key:>16} " + " ".join(f"{c:>6}" for c in cells))

    worst = max((v[2] for v in table.values()), default=0.0)
    print(f"\nlargest |difference| in any mismatching row: {worst:.4g}")
    print()
    exact_ms = [M for M in ms if M != 1 and all_zero_for[M]]
    if exact_ms:
        print(f"RESULT: every probed linear is bit-identical to M=1 for M in {exact_ms}.")
        print("        Next gate: a full batched decode forward (per-request attention) vs the 1-token oracle path.")
    else:
        print("RESULT: no M in the probe is bit-identical across all linears -> a stock batched GEMM cannot reproduce")
        print("        the M=1 oracle numerics. Exact multi-stream decode would need custom kernels that match")
        print("        cuBLAS's M=1 reduction order, not just be self-consistent. Report this with the table above.")


if __name__ == "__main__":
    main()
