"""GATE 1 - can decoder-layer segments run as CUDA graphs with bit-identical results?

Run on the Colab T4 from the folder that has public-inputs.json:

    python gate_cudagraph.py                  # full gate, a few minutes
    python gate_cudagraph.py --tiny           # CPU plumbing check only (no graphs, tiny random model)

Why segments: attention's shape changes every decode step (the KV length grows), so the
whole forward cannot be one graph. Everything else in a 1-token decode step has a fixed
shape, so it can be:
    segment QKV : input_layernorm -> q/k/v projections -> reshape -> rotary (cos/sin come in
                  as static buffers that are refreshed every step)
    segment MLP : post_attention_layernorm -> MLP -> residual add
and only the cache update, attention (sdpa), o_proj and one residual add stay eager.

The gate measures, for all 28 layers:
  1. Is the eager segment repeatable run to run?            (otherwise bitwise tests mean nothing)
  2. Is graph replay torch.equal to eager on real activations (taken from public prompts) plus
     random vectors, at several rotary positions?
  3. How much CPU/launch time does a graph replay save per segment, projected over 28 layers?
PASS = zero mismatches AND a projected saving of at least --min-saving-ms per decode step.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repo root on sys.path: run scripts from the repo root
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

TARGET = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def load(tiny: bool):
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

    if tiny:
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
        return Qwen2ForCausalLM(cfg).eval(), "cpu"
    kw = dict(revision=REVISION, attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.float16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(TARGET, torch_dtype=torch.float16, **kw)
    return model.to("cuda").eval(), "cuda"


def prompt_ids(path: Path, vocab: int) -> list[int]:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        longest = max((r["prompt_ids"] for r in data["pressure"] + data["burst"]), key=len)
        return longest[:128]
    g = torch.Generator().manual_seed(1)
    return torch.randint(1, vocab, (128,), generator=g).tolist()


# ----------------------------------------------------------------------------- segments
def make_segments(model, layer_idx, cos, sin):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    layer = model.model.layers[layer_idx]
    attn = layer.self_attn

    def seg_mlp(h):
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def seg_qkv(h, cos_, sin_):
        x = layer.input_layernorm(h)
        shape = (*h.shape[:-1], -1, attn.head_dim)
        q = attn.q_proj(x).view(shape).transpose(1, 2)
        k = attn.k_proj(x).view(shape).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos_, sin_)
        return q, k, v

    return seg_mlp, seg_qkv


class Graphed:
    """A function captured once on static inputs; calling it copies inputs in and replays."""

    def __init__(self, fn, example_inputs, use_graph: bool):
        self.fn, self.use_graph = fn, use_graph
        self.static_in = [x.clone() for x in example_inputs]
        if not use_graph:
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(*self.static_in)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = fn(*self.static_in)

    def __call__(self, *inputs):
        if not self.use_graph:
            return self.fn(*inputs)
        for dst, src in zip(self.static_in, inputs):
            dst.copy_(src)
        self.graph.replay()
        return self.static_out


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    return all(torch.equal(x, y) for x, y in zip(a, b))


def snapshot(out):
    return out.clone() if isinstance(out, torch.Tensor) else tuple(t.clone() for t in out)


def max_diff(a, b) -> float:
    if isinstance(a, torch.Tensor):
        return float((a.float() - b.float()).abs().max())
    return max(float((x.float() - y.float()).abs().max()) for x, y in zip(a, b))


def timeit(fn, args, reps, cuda):
    wall, enq = [], []
    for _ in range(reps + 20):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(*args)
        t1 = time.perf_counter()
        if cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        wall.append((t2 - t0) * 1e3)
        enq.append((t1 - t0) * 1e3)
    return statistics.median(wall[20:]), statistics.median(enq[20:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true", help="CPU plumbing check: tiny model, eager vs eager")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--random-vectors", type=int, default=64)
    ap.add_argument("--positions", default="5,131,300,640")
    ap.add_argument("--min-saving-ms", type=float, default=8.0)
    ap.add_argument("--time-layers", default="0,13,27")
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    model, device = load(args.tiny)
    use_graph = (device == "cuda") and not args.tiny
    cuda = device == "cuda"
    n_layers = len(model.model.layers)
    dtype = next(model.parameters()).dtype
    print(f"device={device} graphs={'on' if use_graph else 'OFF (plumbing check)'} layers={n_layers} dtype={dtype}")

    results = {"mismatch": {}, "eager_nonrepeatable": 0, "checked": 0}
    with torch.inference_mode():
        # real activations: pre-hooks on the two norms, one 1-token vector per prompt position
        ids = torch.tensor([prompt_ids(args.inputs, model.config.vocab_size)], device=device)
        acts = {"qkv": [None] * n_layers, "mlp": [None] * n_layers}
        hooks = []
        for i, layer in enumerate(model.model.layers):
            hooks.append(layer.input_layernorm.register_forward_pre_hook(
                lambda m, a, i=i: acts["qkv"].__setitem__(i, a[0].detach().clone())))
            hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(
                lambda m, a, i=i: acts["mlp"].__setitem__(i, a[0].detach().clone())))
        model(input_ids=ids, use_cache=False)
        for h in hooks:
            h.remove()

        positions = [int(p) for p in args.positions.split(",")]
        rot = model.model.rotary_emb
        cos_sin = {}
        for p in positions:
            x_dummy = torch.zeros(1, 1, model.config.hidden_size, dtype=dtype, device=device)
            cos_sin[p] = tuple(t.clone() for t in rot(x_dummy, torch.tensor([[p]], device=device)))

        gen = torch.Generator(device="cpu").manual_seed(3)
        totals = {"qkv": [0, 0], "mlp": [0, 0]}  # [checked, mismatched]
        graphs = {}
        for li in range(n_layers):
            seg_mlp, seg_qkv = make_segments(model, li, None, None)
            p0 = positions[0]
            for name, fn, builder in (
                ("mlp", seg_mlp, lambda x: (x,)),
                ("qkv", seg_qkv, lambda x: (x, *cos_sin[p0])),
            ):
                real = acts[name][li]  # [1, T, H]
                vecs = [real[:, t:t + 1, :] for t in range(real.shape[1])]
                scale = float(real.float().std())
                for _ in range(args.random_vectors):
                    r = torch.randn(1, 1, real.shape[-1], generator=gen) * scale
                    vecs.append(r.to(device=device, dtype=dtype))
                graphed = Graphed(fn, builder(vecs[0]), use_graph)
                graphs[(name, li)] = (fn, graphed)
                bad = 0
                for vi, x in enumerate(vecs):
                    plist = positions if name == "qkv" else [positions[0]]
                    for p in plist:
                        inputs = (x,) if name == "mlp" else (x, *cos_sin[p])
                        e1 = snapshot(fn(*inputs))
                        e2 = fn(*inputs)
                        if not same(e1, e2):
                            results["eager_nonrepeatable"] += 1
                        g = snapshot(graphed(*inputs))
                        totals[name][0] += 1
                        if not same(e1, g):
                            bad += 1
                            totals[name][1] += 1
                            if bad == 1:
                                print(f"  MISMATCH layer {li} {name} vec {vi} pos {p}: max|diff|={max_diff(e1, g):.3e}")
                results["mismatch"][f"{name}@{li}"] = bad
            print(f"layer {li:2d}: qkv mismatches {results['mismatch'][f'qkv@{li}']}, mlp mismatches {results['mismatch'][f'mlp@{li}']}")

        # timing (layers sampled)
        print("\n=== timing, ms per call (median): wall = incl. final sync, enq = CPU time to launch ===")
        saving = 0.0
        layers_t = [int(x) for x in args.time_layers.split(",") if int(x) < n_layers]
        per_seg = {"qkv": [], "mlp": []}
        for li in layers_t:
            for name in ("qkv", "mlp"):
                fn, graphed = graphs[(name, li)]
                x = acts[name][li][:, :1, :]
                inputs = (x,) if name == "mlp" else (x, *cos_sin[positions[0]])
                ew, ee = timeit(fn, inputs, args.reps, cuda)
                gw, ge = timeit(graphed, inputs, args.reps, cuda)
                per_seg[name].append((ew, gw))
                print(f"layer {li:2d} {name}: eager wall {ew:.3f} enq {ee:.3f} | graph wall {gw:.3f} enq {ge:.3f}")
        for name in ("qkv", "mlp"):
            d = statistics.median(e - g for e, g in per_seg[name])
            saving += d * n_layers
        print(f"\nprojected saving per decode step over {n_layers} layers: {saving:.1f} ms "
              f"(decode forward measured earlier: about 45 ms)")

    total_mis = sum(v[1] for v in totals.values())
    print(f"\nchecked: qkv {totals['qkv'][0]} (bad {totals['qkv'][1]}), mlp {totals['mlp'][0]} (bad {totals['mlp'][1]}); "
          f"eager non-repeatable cases: {results['eager_nonrepeatable']}")
    if results["eager_nonrepeatable"]:
        print("WARNING: eager is not repeatable, so bitwise comparisons are unreliable.")
    ok = total_mis == 0 and results["eager_nonrepeatable"] == 0 and (not use_graph or saving >= args.min_saving_ms)
    print("GATE 1:", "PASS" if ok else "FAIL",
          "(plumbing check only)" if not use_graph else f"(mismatches={total_mis}, saving={saving:.1f} ms)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
