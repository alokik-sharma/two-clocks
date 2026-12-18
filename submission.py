"""Inference-engine adapter for the Drafts on Two Clocks challenge.

The official judge imports ``make_engine(context, variant)``.

Every engine here runs ONE request per model forward, so outputs are bit-for-bit
what the single-request oracle computes (same 128-token prefill chunking, same
per-request KV cache, greedy argmax). Scheduling can only change *when* a token
is produced, never *which* token.

Variants
  baseline   (practice-only, ``make_baseline_engine``)
             reference order: decode every decoder, then one 128-token chunk;
             full causal-LM call on every chunk.
  optimized  stall-budget scheduler (``StallBudgetEngine``, 4.5 forwards, decoder
             floor 1, slot-pressure rule) + LM-head skip + chunk-aligned prefix reuse
             + CUDA-graphed decode (falls back to the eager forward if capture fails).
  ablation   ``optimized`` with prefix reuse switched OFF (scheduler, LM-head
             skip and graphed decode kept), so optimized vs ablation isolates prefix reuse.
  no_graph   (sweep/report) ``optimized`` with the eager decode forward, so optimized vs
             no_graph isolates the CUDA-graphed decode.
  chunkgraph, chunkgraph_ablation   (report only) ``optimized`` / ``ablation`` plus CUDA-graphed full
             128-token prefill chunks (``GraphedChunk``). Bit-exact (gate_prefill_graph.py) but it did not
             improve the stress-test score in a same-session A/B, so the default engine leaves it off.
  stall:<n>[:flags]  sweep-only spelling of ``optimized`` with a budget of n forwards; flags are
             ``noprefix``, ``dyn<d>`` (budget floor of #decoders + d), ``slot`` (slot-pressure rule),
             ``graph`` (CUDA-graphed decode) and ``chunk`` (CUDA-graphed prefill chunks), the last two
             off unless given, e.g. ``stall:6.5``, ``stall:6.5:noprefix``, ``stall:4.5:dyn1:slot:graph``,
             ``stall:inf``.
  stallms:<ms>  sweep-only: the old wall-clock policy (no prefix reuse), a budget in
             milliseconds converted at a fixed 45 ms per forward.
  sched_ablation  sweep-only: the previous ablation (reference order + LM-head skip,
             no prefix reuse).
  prefix_only  sweep-only: reference order + LM-head skip + prefix reuse.

CUDA-graphed decode (``GraphedDecoder``)
  An eager 1-token decode step is ~1,500 tiny kernel launches and is CPU/launch bound (~19 ms of GPU
  work in ~34-43 ms of wall time, depending on the host). Per layer the fixed-shape parts (norm, q/k/v
  projections, rotary; norm, MLP) are captured as CUDA graphs and only the shape-changing parts (cache
  update, attention, o_proj) stay eager. The ops, shapes and dtypes are the ones transformers runs, and
  gate_cudagraph_full.py compares full logits and the whole KV cache bit for bit.

Prefix reuse (vLLM-style automatic prefix caching, at 128-token chunk granularity)
  Every request is prefilled in 128-token chunks. A finished prefill leaves the KV
  of its whole chunks in a per-engine ``PrefixStore`` keyed by a hash chain
  (hash of parent chunk hash + chunk tokens), exactly like vLLM's block hash. A
  later request whose first k chunks match copies that KV instead of running k
  forwards. This is exact: reused chunks were produced by the same ops, on the
  same tokens, with the same chunk boundaries the request would have used itself
  (the KV at a position depends only on tokens at or before it), and the chunk
  holding the prompt's last token is always recomputed because its logits give
  token 1 (vLLM likewise always recomputes the last token). The store is created
  empty by every ``make_engine`` call and holds no module-level state, so nothing
  survives between replays. Hashes are only an index: a hit is confirmed by
  comparing the actual token IDs.

Stall-budget scheduler (one forward per step() call)
  Measured: a forward costs ~45 ms whatever its shape (1-token decode and a
  128-token chunk alike), so each step is a binary choice: decode or prefill.
  Stream age is counted in FORWARDS executed since its last token, not in
  milliseconds, so the policy does not depend on host speed or timing noise.
    1. If the most overdue decoding stream would exceed the stall budget were
       we to spend one forward elsewhere first, decode that stream now. The
       budget is max(stall_budget, #decoders + 1).
    2. Otherwise, if requests are waiting for a slot and all slots are busy,
       decode the stream closest to finishing, to free a slot sooner.
    3. Otherwise, if any admitted request is still prefilling, run one chunk
       for the oldest of them.
    4. Otherwise decode the request closest to finishing.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Literal, Optional, Protocol, TypedDict

import torch

# Budget in FORWARDS, not milliseconds, so the policy does not depend on host speed.
# Chosen together with the two add-ons below and the CUDA-graphed decode. On the practice traces both
# 6.5 and 4.5 (dyn1:slot:graph) hit the 20-point cap in each family; 4.5 leaves the more balanced
# margin to the cap (Burst TTFT 2932 ms vs 3738 ms cap, Pressure gap 152 ms vs 195 ms cap), so it is
# the default. Without the add-ons (plain stall budget) the same traces score only ~22/40.
DEFAULT_STALL_BUDGET_FORWARDS = 4.5
# dyn: the effective budget is max(budget, #decoders + DEFAULT_DECODER_FLOOR), so a crowd of
# decoders can never starve prefill (a round robin over n decoders needs a budget of about n + 1).
DEFAULT_DECODER_FLOOR = 1.0
# slot: when requests wait for a free slot and every slot is busy, decode the stream with the
# fewest tokens left to free a slot sooner (slot blocking dominates Burst p95 TTFT).
DEFAULT_SLOT_PRESSURE = True
# Only the legacy wall-clock mode (``stallms:``) uses this, to turn ms into forwards:
# microbench.py measured ~45 ms for a decode and for a 128-token chunk on the T4.
FORWARD_COST_MS = 45.0
PREFILL_CHUNK = 128
# Prefix store capacity in cached prompt tokens (~28 KiB of FP16 KV per token for the
# 1.5B target). 24 requests x 768 tokens is the largest valid trace, so eviction is a
# safety net, not a working policy.
PREFIX_MAX_TOKENS = 24 * 768
# Rotary table length of the CUDA-graph decoder; longer caches silently use the eager forward.
GRAPH_MAX_POS = 2048
# CUDA-graphed full 128-token prefill chunks (see GraphedChunk). Exact (gate_prefill_graph.py: 0 mismatches), but the saving per
# chunk varied from 1.6 to 6.4 ms between Colab sessions, and a same-session A/B on random traces showed no net gain (Burst slightly up, Pressure down), so it stays OFF.
DEFAULT_GRAPH_PREFILL = False

class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        """Accept newly arrived requests and advance all unfinished work."""
        ...


class Context(Protocol):
    target: Any
    device: str
    eos_id: int
    max_active: int


def _cache_kv(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per-layer (keys, values) tensors of a DynamicCache, across Transformers versions."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return [(layer.keys, layer.values) for layer in layers]
    return list(zip(cache.key_cache, cache.value_cache))


# ---- CUDA-graphed 1-token decode (bit-identical to the model's own forward; see gate_cudagraph_full.py) ----
class _Seg:
    """A zero-argument function over static buffers, captured once as a CUDA graph (or just called, if graphs are off)."""

    def __init__(self, fn, use_graph: bool, pool: Any = None) -> None:
        self.fn, self.use_graph = fn, use_graph
        if not use_graph:
            return
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):  # warm up cuBLAS handles / allocator outside the capture
                fn()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.out = fn()

    def __call__(self):
        if not self.use_graph:
            return self.fn()
        self.graph.replay()
        return self.out


class GraphedDecoder:
    def __init__(self, model, use_graph: bool, max_pos: int = 2048) -> None:
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        self.model, self.base = model, model.model
        self.use_graph = use_graph
        self._sdpa = sdpa_attention_forward
        self.attn_impl = getattr(model.config, "_attn_implementation", None)
        p = next(model.parameters())
        dev, dt = p.device, p.dtype
        self.device = dev
        cfg = model.config
        n_layers = len(self.base.layers)

        with torch.inference_mode():
            self.H = torch.zeros(1, 1, cfg.hidden_size, dtype=dt, device=dev)
            cos, sin = self.base.rotary_emb(self.H, torch.arange(max_pos, device=dev)[None])
            self.cos_tab, self.sin_tab = cos, sin  # [1, max_pos, head_dim]
            self.max_pos = max_pos
            self.cos = torch.zeros(1, 1, cos.shape[-1], dtype=cos.dtype, device=dev)
            self.sin = torch.zeros_like(self.cos)

            H, cs, sn = self.H, self.cos, self.sin
            self.qkv, self.mlp = [], []
            for i in range(n_layers):
                layer = self.base.layers[i]
                attn = layer.self_attn

                def qkv(layer=layer, attn=attn):
                    x = layer.input_layernorm(H)
                    shape = (1, 1, -1, attn.head_dim)
                    q = attn.q_proj(x).view(shape).transpose(1, 2)
                    k = attn.k_proj(x).view(shape).transpose(1, 2)
                    v = attn.v_proj(x).view(shape).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cs, sn)
                    return q, k, v

                def mlp(layer=layer):
                    out = H + layer.mlp(layer.post_attention_layernorm(H))
                    H.copy_(out)

                self.qkv.append(_Seg(qkv, use_graph))
                self.mlp.append(_Seg(mlp, use_graph))

            def tail():
                return self.model.lm_head(self.base.norm(H))

            self.tail = _Seg(tail, use_graph)

    @torch.inference_mode()
    def __call__(self, cache, token_id: int) -> torch.Tensor:
        """One decode step for a request whose prompt is already in ``cache``. Returns the logits row [vocab].

        The returned tensor is a static buffer: read it (argmax) before the next call.
        """
        p = cache.get_seq_length()
        if p <= 0 or p >= self.max_pos:
            raise ValueError(f"cache length {p} outside 1..{self.max_pos - 1}")
        ids = torch.tensor([[int(token_id)]], dtype=torch.long, device=self.device)
        self.H.copy_(self.base.embed_tokens(ids))
        self.cos.copy_(self.cos_tab[:, p:p + 1])
        self.sin.copy_(self.sin_tab[:, p:p + 1])
        for i, layer in enumerate(self.base.layers):
            attn = layer.self_attn
            q, k, v = self.qkv[i]()
            k, v = cache.update(k, v, i)  # concatenates, so it never aliases the static k/v
            out, _ = self._sdpa(attn, q, k, v, None, dropout=0.0, scaling=attn.scaling,
                                sliding_window=getattr(attn, "sliding_window", None))
            out = out.reshape(1, 1, -1).contiguous()
            torch.add(self.H, attn.o_proj(out), out=self.H)
            self.mlp[i]()
        return self.tail()[0, -1, :]


class GraphedChunk:
    """CUDA-graphed FULL prefill chunk (``rows`` tokens appended to a non-empty cache), same recipe as GraphedDecoder.

    Per layer a QKV+rotary graph and an in-place MLP graph over static [1, rows, H] buffers; cache.update, the
    sdpa attention (with the same boolean causal mask the model builds for a chunk that follows a cache), o_proj
    and the residual add stay eager. ``with_tail`` also graphs final-norm + lm_head over all ``rows`` rows, which is
    exactly what the model's own forward computes for a final chunk. The first chunk of a prompt (empty cache) and
    partial chunks are not handled here: the engine runs them through the model itself.
    All segments share one memory pool (they replay strictly in capture order).
    """

    def __init__(self, model, use_graph: bool, rows: int = 128, max_pos: int = 2048, with_tail: bool = True) -> None:
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        self.model, self.base = model, model.model
        self.use_graph, self.rows, self.with_tail = use_graph, int(rows), bool(with_tail)
        self._sdpa = sdpa_attention_forward
        p = next(model.parameters())
        dev, dt = p.device, p.dtype
        self.device = dev
        cfg = model.config
        n_layers = len(self.base.layers)
        rows = self.rows

        with torch.inference_mode():
            self.H = torch.zeros(1, rows, cfg.hidden_size, dtype=dt, device=dev)
            cos, sin = self.base.rotary_emb(self.H, torch.arange(max_pos, device=dev)[None])
            self.cos_tab, self.sin_tab = cos, sin  # [1, max_pos, head_dim]
            self.max_pos = max_pos
            self.cos = torch.zeros(1, rows, cos.shape[-1], dtype=cos.dtype, device=dev)
            self.sin = torch.zeros_like(self.cos)
            self._ar = torch.arange(max_pos + rows, device=dev)
            pool = torch.cuda.graph_pool_handle() if use_graph else None

            H, cs, sn = self.H, self.cos, self.sin
            self.qkv, self.mlp = [], []
            for i in range(n_layers):
                layer = self.base.layers[i]
                attn = layer.self_attn

                def qkv(layer=layer, attn=attn):
                    x = layer.input_layernorm(H)
                    shape = (1, rows, -1, attn.head_dim)
                    q = attn.q_proj(x).view(shape).transpose(1, 2)
                    k = attn.k_proj(x).view(shape).transpose(1, 2)
                    v = attn.v_proj(x).view(shape).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cs, sn)
                    return q, k, v

                def mlp(layer=layer):
                    out = H + layer.mlp(layer.post_attention_layernorm(H))
                    H.copy_(out)

                self.qkv.append(_Seg(qkv, use_graph, pool))
                self.mlp.append(_Seg(mlp, use_graph, pool))

            self.tail = None
            if self.with_tail:
                def tail():
                    return self.model.lm_head(self.base.norm(H))

                self.tail = _Seg(tail, use_graph, pool)

    @torch.inference_mode()
    def __call__(self, cache, chunk_ids: torch.Tensor, final: bool):
        """Append one full chunk to a NON-EMPTY ``cache`` (extended in place). Returns the logits [1, rows, vocab] for a
        final chunk (a static buffer: read it before the next call) and None otherwise."""
        rows = self.rows
        p = cache.get_seq_length()
        if p <= 0 or p + rows > self.max_pos or tuple(chunk_ids.shape) != (1, rows):
            raise ValueError(f"unsupported chunk: cache length {p}, ids {tuple(chunk_ids.shape)}")
        if final and self.tail is None:
            raise ValueError("final chunk requested but the tail graph is off")
        kv = p + rows
        self.H.copy_(self.base.embed_tokens(chunk_ids))
        self.cos.copy_(self.cos_tab[:, p:p + rows])
        self.sin.copy_(self.sin_tab[:, p:p + rows])
        mask = (self._ar[:kv][None, :] <= (self._ar[:rows] + p)[:, None]).view(1, 1, rows, kv)
        for i, layer in enumerate(self.base.layers):
            attn = layer.self_attn
            q, k, v = self.qkv[i]()
            k, v = cache.update(k, v, i)  # non-empty cache: concatenates, so it never aliases the static k/v
            out, _ = self._sdpa(attn, q, k, v, mask, dropout=0.0, scaling=attn.scaling,
                                sliding_window=getattr(attn, "sliding_window", None))
            out = out.reshape(1, rows, -1).contiguous()
            torch.add(self.H, attn.o_proj(out), out=self.H)
            self.mlp[i]()
        return self.tail() if final else None


class KVSnapshot:
    """Private copy of the first ``n_tokens`` KV positions of a request's cache.

    Copies (not views), so later growth of the source request's cache can never
    change what is stored, and every cache built from it owns its tensors.
    """

    __slots__ = ("layers", "cache_cls")

    def __init__(self, cache: Any, n_tokens: int) -> None:
        self.cache_cls = type(cache)
        self.layers = [
            (k[:, :, :n_tokens, :].clone(), v[:, :, :n_tokens, :].clone()) for k, v in _cache_kv(cache)
        ]

    def to_cache(self, n_tokens: int) -> Any:
        cache = self.cache_cls()
        for layer_idx, (k, v) in enumerate(self.layers):
            cache.update(k[:, :, :n_tokens, :].clone(), v[:, :, :n_tokens, :].clone(), layer_idx)
        return cache


@dataclass(eq=False)
class PrefixEntry:
    tokens: list[int]  # whole chunks only
    payload: Any  # KVSnapshot (any object works for tests)
    n_chunks: int
    hashes: list[int]  # hash-chain value after each chunk
    last_used: int = 0


class PrefixStore:
    """Content-addressed store of chunk-aligned prompt prefixes (torch-free logic).

    Mirrors vLLM's automatic prefix caching: a chunk is identified by
    hash(parent chunk hash, chunk tokens), lookup walks that chain until the first
    miss, eviction is LRU. Differences: chunks are 128 tokens (the engine's prefill
    chunk), entries hold whole prompts' worth of chunks, and a hit is confirmed
    against the real token IDs so a hash collision can only cost a missed reuse.
    """

    def __init__(self, chunk_size: int, max_tokens: int, hash_fn: Optional[Callable[[int, Any], int]] = None) -> None:
        self.chunk_size = int(chunk_size)
        self.max_tokens = int(max_tokens)
        self._hash = hash_fn if hash_fn is not None else (lambda parent, toks: hash((parent, tuple(toks))))
        self._entries: list[PrefixEntry] = []
        self._index: dict[int, PrefixEntry] = {}
        self._tick = 0
        self.total_tokens = 0
        self.stats = {"lookups": 0, "hits": 0, "hit_chunks": 0, "added": 0,
                      "dominated_removed": 0, "evicted": 0, "collisions": 0}

    def _touch(self, entry: PrefixEntry) -> None:
        self._tick += 1
        entry.last_used = self._tick

    def _chain(self, tokens: list[int], n_chunks: int) -> list[int]:
        c, parent, out = self.chunk_size, 0, []
        for i in range(n_chunks):
            parent = self._hash(parent, tokens[i * c:(i + 1) * c])
            out.append(parent)
        return out

    def _probe(self, prompt_ids: list[int], max_chunks: int) -> Optional[tuple[PrefixEntry, int]]:
        """Longest verified cached prefix of at most max_chunks chunks (no side effects)."""
        c = self.chunk_size
        limit = min(int(max_chunks), len(prompt_ids) // c)
        parent, best, best_n = 0, None, 0
        for i in range(limit):
            parent = self._hash(parent, prompt_ids[i * c:(i + 1) * c])
            entry = self._index.get(parent)
            if entry is None:
                break
            best, best_n = entry, i + 1
        if best is None:
            return None
        span = best_n * c
        if best.tokens[:span] != prompt_ids[:span]:  # collision guard: never trust the hash alone
            self.stats["collisions"] += 1
            return None
        return best, best_n

    def lookup(self, prompt_ids: list[int], max_chunks: int) -> Optional[tuple[PrefixEntry, int]]:
        self.stats["lookups"] += 1
        hit = self._probe(prompt_ids, max_chunks)
        if hit is None:
            return None
        self._touch(hit[0])
        self.stats["hits"] += 1
        self.stats["hit_chunks"] += hit[1]
        return hit

    def covers(self, tokens: list[int]) -> bool:
        """True if every chunk of ``tokens`` is already stored (and refreshes its LRU time)."""
        n = len(tokens) // self.chunk_size
        hit = self._probe(tokens, n)
        if hit is not None and hit[1] >= n:
            self._touch(hit[0])
            return True
        return False

    def add(self, tokens: list[int], payload: Any) -> Optional[PrefixEntry]:
        c = self.chunk_size
        n = len(tokens) // c
        if n == 0 or len(tokens) != n * c:
            raise ValueError("tokens must be a non-empty whole number of chunks")
        if self.covers(tokens):
            return None
        keep = []
        for e in self._entries:  # an entry that is a prefix of the new one adds nothing
            if len(e.tokens) <= len(tokens) and tokens[:len(e.tokens)] == e.tokens:
                self.total_tokens -= len(e.tokens)
                self.stats["dominated_removed"] += 1
            else:
                keep.append(e)
        self._entries = keep
        entry = PrefixEntry(list(tokens), payload, n, self._chain(tokens, n))
        self._touch(entry)
        self._entries.append(entry)
        self.total_tokens += len(tokens)
        self.stats["added"] += 1
        while self.total_tokens > self.max_tokens and len(self._entries) > 1:
            victim = min((e for e in self._entries if e is not entry), key=lambda e: e.last_used)
            self._entries.remove(victim)
            self.total_tokens -= len(victim.tokens)
            self.stats["evicted"] += 1
        self._index = {}
        for e in sorted(self._entries, key=lambda e: e.last_used):  # newest wins on shared hashes
            for h in e.hashes:
                self._index[h] = e
        return entry


@dataclass
class RequestState:
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_budget: int
    prefill_position: int = 0
    cache: Any = None
    generated_tokens: list[int] = field(default_factory=list)
    phase: Literal["prefill", "decode", "done"] = "prefill"
    last_token_time: Optional[float] = None  # engine clock, seconds
    last_token_fwd: int = 0  # value of the engine's forward counter at its last token
    prefix_checked: bool = False  # prefix store consulted (once, before the first chunk)
    prefix_hit_chunks: int = 0

    @property
    def generated_count(self) -> int:
        return len(self.generated_tokens)

    @property
    def remaining(self) -> int:
        return self.output_budget - len(self.generated_tokens)


def _new_stats() -> dict[str, float]:
    return {
        "decode_forwards": 0,
        "prefill_forwards": 0,
        "urgent_decodes": 0,  # decode forced by the stall budget
        "srpt_decodes": 0,  # decode chosen because nothing else was runnable
        "prefills_over_decoders": 0,  # prefill run while >=1 stream was decoding
        "max_token_gap_ms": 0.0,  # engine-side largest gap between a request's tokens
        "max_gap_forwards": 0,  # same, counted in forwards executed in between
        "slot_decodes": 0,  # decodes chosen because requests wait for a free slot
        "prefix_lookups": 0,  # requests that consulted the prefix store
        "prefix_hit_requests": 0,  # ... and reused at least one chunk
        "prefix_hit_chunks": 0,  # prefill forwards skipped by reuse
        "prefix_registered": 0,  # prompts whose KV was added to the store
        "prefix_register_ms": 0.0,  # engine time spent copying KV into the store
        "graph_decodes": 0,  # decode forwards run through the CUDA-graphed path
        "graph_prefills": 0,  # prefill chunks run through the CUDA-graphed path
    }


class InferenceEngine:
    """Single-GPU, one-request-per-forward engine in the reference step order."""

    def __init__(
        self,
        context: Context,
        *,
        skip_lm_head_nonfinal: bool = False,
        chunk_size: int = PREFILL_CHUNK,
        clock: Callable[[], float] = time.perf_counter,
        prefix_reuse: bool = False,
        prefix_max_tokens: int = PREFIX_MAX_TOKENS,
        graph_decode: bool = False,
        graph_prefill: bool = False,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        self.model = context.target
        self.skip_lm_head_nonfinal = bool(skip_lm_head_nonfinal)
        self.base_model = getattr(self.model, "model", None)
        if self.skip_lm_head_nonfinal and not callable(self.base_model):
            raise AttributeError(
                "skip_lm_head_nonfinal requires a causal-LM model exposing "
                "its base transformer as a callable .model attribute"
            )
        self.device = torch.device(context.device)
        self.eos_id = int(context.eos_id)
        self.max_active = int(context.max_active)
        self.chunk_size = int(chunk_size)
        self._clock = clock

        self.waiting_queue: Deque[RequestState] = deque()
        # Admission order is preserved; the reference policy relies on it.
        self.active_requests: list[RequestState] = []
        self._known_request_ids: set[str] = set()
        self.stats = _new_stats()
        self._fwd_count = 0  # model forwards executed so far
        # Fresh, empty and private to this engine object: nothing survives between replays.
        self.prefix_store: Optional[PrefixStore] = (
            PrefixStore(self.chunk_size, int(prefix_max_tokens)) if prefix_reuse else None
        )
        self.prefix_hits_by_request: dict[str, int] = {}
        # CUDA-graphed decode: captured here, before any timed step. Any failure falls back to the eager forward.
        self.graph_decoder: Optional[GraphedDecoder] = None
        self.graph_error: Optional[str] = None
        if graph_decode and self.device.type == "cuda":
            try:
                self.graph_decoder = GraphedDecoder(self.model, True, max_pos=GRAPH_MAX_POS)
                torch.cuda.synchronize()
            except Exception as exc:  # pragma: no cover - GPU only
                self.graph_decoder, self.graph_error = None, repr(exc)
        # CUDA-graphed full prefill chunks. Off the GPU (CPU tests) the same manual path runs without graphs, so the
        # hand-written layer loop is exercised against the model's own forward.
        self.graph_chunk: Optional[GraphedChunk] = None
        self.graph_chunk_error: Optional[str] = None
        if graph_prefill and callable(getattr(self.model, "model", None)):
            try:
                self.graph_chunk = GraphedChunk(self.model, self.device.type == "cuda", rows=self.chunk_size,
                                                max_pos=GRAPH_MAX_POS)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
            except Exception as exc:  # pragma: no cover - GPU only
                self.graph_chunk, self.graph_chunk_error = None, repr(exc)

    # ---- shared plumbing -------------------------------------------------

    def _enqueue_arrivals(self, arrivals: list[Request]) -> None:
        for incoming in arrivals:
            request_id = str(incoming["request_id"])
            if request_id in self._known_request_ids:
                raise ValueError(f"Duplicate request_id in replay: {request_id}")

            prompt_ids = [int(token) for token in incoming["prompt_ids"]]
            output_budget = int(incoming["output_tokens"])
            if not prompt_ids:
                raise ValueError(f"Request {request_id} has an empty prompt")
            if output_budget < 1:
                raise ValueError(f"Request {request_id} has invalid output budget")

            self._known_request_ids.add(request_id)
            self.waiting_queue.append(
                RequestState(
                    request_id=request_id,
                    arrival_ms=float(incoming["arrival_ms"]),
                    prompt_ids=prompt_ids,
                    output_budget=output_budget,
                )
            )

    def _admit_requests(self) -> None:
        while len(self.active_requests) < self.max_active and self.waiting_queue:
            self.active_requests.append(self.waiting_queue.popleft())

    def _retire_done(self) -> None:
        self.active_requests = [r for r in self.active_requests if r.phase != "done"]

    @staticmethod
    def _greedy_token(logits: torch.Tensor) -> int:
        # torch.argmax returns the first maximum, i.e. the lowest token ID on ties.
        return int(torch.argmax(logits, dim=-1).item())

    def _commit(
        self,
        request: RequestState,
        token_id: int,
        emit: Callable[[str, int], None],
        commits_this_step: dict[str, int],
    ) -> None:
        if commits_this_step.get(request.request_id, 0) >= 8:
            raise RuntimeError(f"More than 8 commits for {request.request_id} in one step()")
        if request.generated_count >= request.output_budget:
            raise RuntimeError(f"Request {request.request_id} emitted beyond its output budget")

        token_id = int(token_id)
        now = self._clock()
        if request.last_token_time is not None:
            gap_ms = (now - request.last_token_time) * 1e3
            if gap_ms > self.stats["max_token_gap_ms"]:
                self.stats["max_token_gap_ms"] = gap_ms
            gap_f = self._fwd_count - request.last_token_fwd
            if gap_f > self.stats["max_gap_forwards"]:
                self.stats["max_gap_forwards"] = gap_f
        request.last_token_time = now
        request.last_token_fwd = self._fwd_count

        request.generated_tokens.append(token_id)
        commits_this_step[request.request_id] = commits_this_step.get(request.request_id, 0) + 1
        emit(request.request_id, token_id)

        # EOS is intentionally NOT a stopping condition for this benchmark.
        request.phase = "done" if request.generated_count == request.output_budget else "decode"

    def _decode_one(
        self,
        request: RequestState,
        emit: Callable[[str, int], None],
        commits_this_step: dict[str, int],
    ) -> None:
        if not request.generated_tokens:
            raise RuntimeError(f"Decoding request {request.request_id} has no previous token")

        gd = self.graph_decoder
        if gd is not None and 0 < request.cache.get_seq_length() < gd.max_pos:
            logits = gd(request.cache, request.generated_tokens[-1])  # extends request.cache in place
            self._fwd_count += 1
            self.stats["decode_forwards"] += 1
            self.stats["graph_decodes"] += 1
            self._commit(request, self._greedy_token(logits), emit, commits_this_step)
            return

        input_ids = torch.tensor([[request.generated_tokens[-1]]], dtype=torch.long, device=self.device)
        output = self.model(input_ids=input_ids, past_key_values=request.cache, use_cache=True)
        request.cache = output.past_key_values
        self._fwd_count += 1
        self.stats["decode_forwards"] += 1
        self._commit(request, self._greedy_token(output.logits[0, -1, :]), emit, commits_this_step)

    def _try_prefix_hit(self, request: RequestState) -> None:
        """Seed the request's cache from the store; skips whole chunks, never the last one."""
        request.prefix_checked = True
        # The chunk holding the prompt's final token is always computed (its logits give token 1).
        max_chunks = (len(request.prompt_ids) - 1) // self.chunk_size
        if max_chunks <= 0:
            return
        self.stats["prefix_lookups"] += 1
        hit = self.prefix_store.lookup(request.prompt_ids, max_chunks)
        if hit is None:
            return
        entry, n_chunks = hit
        n_tokens = n_chunks * self.chunk_size
        request.cache = entry.payload.to_cache(n_tokens)
        request.prefill_position = n_tokens
        request.prefix_hit_chunks = n_chunks
        self.prefix_hits_by_request[request.request_id] = n_chunks
        self.stats["prefix_hit_requests"] += 1
        self.stats["prefix_hit_chunks"] += n_chunks

    def _register_prefix(self, request: RequestState) -> None:
        """Store the KV of this prompt's whole chunks (called after token 1 was emitted)."""
        n_full = len(request.prompt_ids) // self.chunk_size
        if n_full == 0:
            return
        tokens = request.prompt_ids[: n_full * self.chunk_size]
        if self.prefix_store.covers(tokens):
            return
        t0 = self._clock()
        self.prefix_store.add(tokens, KVSnapshot(request.cache, len(tokens)))
        self.stats["prefix_registered"] += 1
        self.stats["prefix_register_ms"] += (self._clock() - t0) * 1e3

    def _prefill_one_chunk(
        self,
        request: RequestState,
        emit: Callable[[str, int], None],
        commits_this_step: dict[str, int],
    ) -> None:
        if self.prefix_store is not None and not request.prefix_checked and request.prefill_position == 0:
            self._try_prefix_hit(request)
        start = request.prefill_position
        end = min(start + self.chunk_size, len(request.prompt_ids))
        if start >= end:
            raise RuntimeError(f"Invalid prefill cursor for {request.request_id}")

        chunk_ids = torch.tensor([request.prompt_ids[start:end]], dtype=torch.long, device=self.device)
        is_final_chunk = end == len(request.prompt_ids)

        gc_ = self.graph_chunk
        if (
            gc_ is not None
            and request.cache is not None
            and end - start == gc_.rows
            and request.cache.get_seq_length() == start
            and start + gc_.rows <= gc_.max_pos
            and (not is_final_chunk or gc_.tail is not None)
            and (self.skip_lm_head_nonfinal or is_final_chunk)
        ):
            logits = gc_(request.cache, chunk_ids, is_final_chunk)  # extends request.cache in place
            self.stats["graph_prefills"] += 1
            final_logits = logits[0, -1, :] if is_final_chunk else None
        else:
            if self.skip_lm_head_nonfinal and not is_final_chunk:
                # Intermediate chunks only need KV state; skip the vocab projection.
                output = self.base_model(input_ids=chunk_ids, past_key_values=request.cache, use_cache=True)
            else:
                # Final chunk: its last-position logits select the first output token.
                output = self.model(input_ids=chunk_ids, past_key_values=request.cache, use_cache=True)
            request.cache = output.past_key_values
            final_logits = output.logits[0, -1, :] if is_final_chunk else None

        request.prefill_position = end
        self._fwd_count += 1
        self.stats["prefill_forwards"] += 1

        if is_final_chunk:
            self._commit(request, self._greedy_token(final_logits), emit, commits_this_step)
            if self.prefix_store is not None:  # after emit, so token 1 is never delayed by the copy
                self._register_prefix(request)

    # ---- reference step order -------------------------------------------

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        """Reference order: decode every existing decoder, then one prefill chunk."""
        commits_this_step: dict[str, int] = {}
        self._enqueue_arrivals(arrivals)
        self._admit_requests()

        with torch.inference_mode():
            decoding_at_start = [r for r in self.active_requests if r.phase == "decode"]
            for request in decoding_at_start:
                self._decode_one(request, emit, commits_this_step)

            self._retire_done()
            self._admit_requests()

            prefill_requests = [r for r in self.active_requests if r.phase == "prefill"]
            if prefill_requests:
                if decoding_at_start:
                    self.stats["prefills_over_decoders"] += 1
                self._prefill_one_chunk(prefill_requests[0], emit, commits_this_step)

            self._retire_done()


class StallBudgetEngine(InferenceEngine):
    """One forward per step(); decode-vs-prefill decided by a per-stream stall budget.

    A stream's age is the number of forwards executed since its last token. If the
    most overdue decoder were to wait for one prefill forward first, its next token
    would land ``age + 2`` forwards after its previous one (the prefill, then its own
    decode). If that exceeds ``stall_budget_forwards``, decode it now.

    Counting forwards instead of milliseconds makes the policy independent of how
    fast the host is and removes wall-clock noise from the decisions. The legacy
    ``wall_clock=True`` mode measures age in time and converts it with a fixed
    ``forward_cost_ms``; it exists only for the ms-vs-forwards comparison.
    """

    def __init__(
        self,
        context: Context,
        *,
        stall_budget_forwards: float,
        wall_clock: bool = False,
        forward_cost_ms: float = FORWARD_COST_MS,
        clock: Callable[[], float] = time.perf_counter,
        record_trace: bool = False,
        prefix_reuse: bool = True,
        prefix_max_tokens: int = PREFIX_MAX_TOKENS,
        decoder_floor: Optional[float] = None,
        slot_pressure: bool = False,
        graph_decode: bool = False,
        graph_prefill: bool = False,
    ) -> None:
        super().__init__(
            context,
            skip_lm_head_nonfinal=True,
            clock=clock,
            prefix_reuse=prefix_reuse,
            prefix_max_tokens=prefix_max_tokens,
            graph_decode=graph_decode,
            graph_prefill=graph_prefill,
        )
        if stall_budget_forwards <= 0:
            raise ValueError("stall_budget_forwards must be positive")
        self.stall_budget_forwards = float(stall_budget_forwards)
        # decoder_floor=d: the effective budget is max(budget, #decoders + d), so a crowd of decoders
        # can never starve prefill (a round robin over n decoders needs a budget of about n + 1).
        self.decoder_floor = None if decoder_floor is None else float(decoder_floor)
        # slot_pressure: when requests wait for a free slot and all slots are busy, decode the stream
        # with the fewest tokens left (its output budget is a request field) to free a slot sooner.
        self.slot_pressure = bool(slot_pressure)
        self.wall_clock = bool(wall_clock)
        self.forward_cost_s = float(forward_cost_ms) / 1e3
        self.record_trace = bool(record_trace)
        # (t_ms since first step, action, request_id, n_decoding, n_prefilling, oldest_age_forwards)
        self.trace: list[tuple[float, str, str, int, int, float]] = []
        self._t0: Optional[float] = None

    def _age_forwards(self, request: RequestState, now: float) -> float:
        if self.wall_clock:
            return (now - request.last_token_time) / self.forward_cost_s
        return float(self._fwd_count - request.last_token_fwd)

    def _choose_action(
        self, now: float
    ) -> tuple[Optional[str], Optional[RequestState], int, int, float]:
        decoders = [r for r in self.active_requests if r.phase == "decode"]
        prefillers = [r for r in self.active_requests if r.phase == "prefill"]

        oldest_age = 0.0
        if decoders:
            budget = self.stall_budget_forwards
            if self.decoder_floor is not None:
                budget = max(budget, len(decoders) + self.decoder_floor)
            # max() keeps the first (admission-order) request among exact ties.
            most_overdue = max(decoders, key=lambda r: self._age_forwards(r, now))
            oldest_age = self._age_forwards(most_overdue, now)
            if oldest_age + 2.0 > budget:
                return "decode_urgent", most_overdue, len(decoders), len(prefillers), oldest_age
            if self.slot_pressure and self.waiting_queue and len(self.active_requests) >= self.max_active:
                nearest = min(decoders, key=lambda r: (r.remaining, r.last_token_fwd))
                return "decode_slot", nearest, len(decoders), len(prefillers), oldest_age

        if prefillers:
            return "prefill", prefillers[0], len(decoders), len(prefillers), oldest_age

        if decoders:
            nearest = min(decoders, key=lambda r: (r.remaining, r.last_token_fwd))
            return "decode_srpt", nearest, len(decoders), 0, oldest_age

        return None, None, 0, 0, 0.0

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        commits_this_step: dict[str, int] = {}
        self._enqueue_arrivals(arrivals)
        self._admit_requests()

        now = self._clock()
        if self._t0 is None:
            self._t0 = now
        action, request, n_dec, n_pre, oldest_age = self._choose_action(now)
        if request is None:
            return

        if self.record_trace:
            self.trace.append(
                ((now - self._t0) * 1e3, action, request.request_id, n_dec, n_pre, oldest_age)
            )

        with torch.inference_mode():
            if action == "prefill":
                if n_dec:
                    self.stats["prefills_over_decoders"] += 1
                self._prefill_one_chunk(request, emit, commits_this_step)
            else:
                key = {"decode_urgent": "urgent_decodes", "decode_slot": "slot_decodes"}.get(action, "srpt_decodes")
                self.stats[key] += 1
                self._decode_one(request, emit, commits_this_step)

        self._retire_done()


def _parse_budget(text: str) -> float:
    return math.inf if text.strip().lower() in ("inf", "infinity", "none") else float(text)


def _parse_stall_spec(spec: str) -> dict:
    """'6.5' | '6.5:noprefix' | '4.5:dyn1:slot' -> StallBudgetEngine keyword arguments.

    flags: noprefix (no prefix reuse), dyn<d> (budget floor of #decoders + d), slot (slot-pressure rule),
    graph (CUDA-graphed decode; off by default in this sweep spelling), chunk (CUDA-graphed full prefill chunks).
    """
    budget, *flags = spec.split(":")
    kw: dict = {"stall_budget_forwards": _parse_budget(budget), "prefix_reuse": True,
                "decoder_floor": None, "slot_pressure": False, "graph_decode": False,
                "graph_prefill": False}
    for flag in flags:
        if flag == "noprefix":
            kw["prefix_reuse"] = False
        elif flag == "slot":
            kw["slot_pressure"] = True
        elif flag == "graph":
            kw["graph_decode"] = True
        elif flag == "chunk":
            kw["graph_prefill"] = True
        elif flag.startswith("dyn") and flag[3:].replace(".", "", 1).isdigit():
            kw["decoder_floor"] = float(flag[3:])
        else:
            raise ValueError(f"Unknown stall flag: {flag!r}")
    return kw


def make_engine(context: Context, variant: str) -> Engine:
    if variant in ("optimized", "ablation"):
        # ablation = optimized with prefix reuse off; scheduler and LM-head skip kept.
        return StallBudgetEngine(
            context,
            stall_budget_forwards=DEFAULT_STALL_BUDGET_FORWARDS,
            decoder_floor=DEFAULT_DECODER_FLOOR,
            slot_pressure=DEFAULT_SLOT_PRESSURE,
            prefix_reuse=(variant == "optimized"),
            graph_decode=True,
            graph_prefill=DEFAULT_GRAPH_PREFILL,
        )
    if variant in ("chunkgraph", "chunkgraph_ablation"):  # optimized/ablation + graphed prefill chunks (gate first)
        return StallBudgetEngine(
            context,
            stall_budget_forwards=DEFAULT_STALL_BUDGET_FORWARDS,
            decoder_floor=DEFAULT_DECODER_FLOOR,
            slot_pressure=DEFAULT_SLOT_PRESSURE,
            prefix_reuse=(variant == "chunkgraph"),
            graph_decode=True,
            graph_prefill=True,
        )
    if variant == "no_graph":  # sweep/report-only: optimized without the CUDA-graphed decode
        return StallBudgetEngine(
            context,
            stall_budget_forwards=DEFAULT_STALL_BUDGET_FORWARDS,
            decoder_floor=DEFAULT_DECODER_FLOOR,
            slot_pressure=DEFAULT_SLOT_PRESSURE,
            prefix_reuse=True,
            graph_decode=False,
        )
    if variant == "sched_ablation":  # sweep-only: scheduler off, reference order, LM-head skip
        return InferenceEngine(context, skip_lm_head_nonfinal=True)
    if variant == "prefix_only":  # sweep-only: reference order + LM-head skip + prefix reuse
        return InferenceEngine(context, skip_lm_head_nonfinal=True, prefix_reuse=True)
    if variant.startswith("stall:"):  # sweep spelling (forwards), never used by the judge
        return StallBudgetEngine(context, **_parse_stall_spec(variant.split(":", 1)[1]))
    if variant.startswith("stallms:"):  # sweep spelling: legacy wall-clock policy
        ms = _parse_budget(variant.split(":", 1)[1])
        return StallBudgetEngine(
            context, stall_budget_forwards=ms / FORWARD_COST_MS, wall_clock=True, prefix_reuse=False
        )
    raise ValueError(f"Unsupported variant: {variant!r}")


def make_baseline_engine(context: Context) -> Engine:
    """Practice-only reference baseline: fixed 128 chunks, full model call."""
    return InferenceEngine(context, skip_lm_head_nonfinal=False)