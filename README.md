# Drafts on Two Clocks: stall-budget scheduling, prefix reuse, CUDA-graphed decode

One-request-per-forward engine for Qwen2.5-1.5B (FP16) on a Colab T4. Outputs are bit-identical to
the single-request greedy oracle: every forward contains exactly one request, with the reference
128-token prefill chunking and a per-request KV cache. Scheduling only changes *when* a token is
produced, prefix reuse only skips chunks whose KV it already holds, and the CUDA-graphed decode
runs the same ops on the same shapes (checked bitwise, see Tests).

## Reproduce `results/practice.json`

Select a **T4 GPU** runtime, extract the participant kit next to these files, then run:

```bash
python benchmark/setup_t4.py                              # pinned torch / transformers check
python benchmark/prepare_inputs.py --out public-inputs.json
python benchmark_driver.py --trials 3                     # writes results/practice.json
```

`benchmark_driver.py` is the practice driver (baseline, optimized, ablation; three trials each on
Burst and Streaming Pressure; every request is checked against a single-request oracle).

## Entry points

| File | What it is |
| --- | --- |
| `submission.py` | Judge adapter, the only file the judge needs. `make_engine(context, "optimized" \| "ablation")`. |
| `benchmark_driver.py` | Practice driver and oracle; produces `results/practice.json`. |
| `sweep_stall_budget.py` | Policy sweep on the practice traces, e.g. `--budgets 4.5:dyn1:slot:graph`. |
| `microbench.py` | Per-forward cost breakdown (decode, chunk, LM head) on the T4. |
| `gate_cudagraph.py`, `gate_cudagraph_full.py` | Bitwise exactness and timing of CUDA-graph segments / the full graphed decode (`graph_decode.py` re-exports `GraphedDecoder`). |
| `gate_specdec.py` | Speculative decoding with lookup drafts: **rejected** (see Negative result). |
| `prefix_stats.py` | How much 128-aligned prefix sharing the practice inputs contain. |
| `policy_search.py`, `sim_replica.py` | Pure-Python simulator used to compare policies on random traces. |
| `test_*.py` | CPU and T4 tests, see Tests. |
| `report.pdf` | Project report. |

## Design

Each `step()` runs **one** forward, so each step is a choice of which request to advance and how
(`StallBudgetEngine._choose_action`):

1. **Stall budget.** Age = forwards executed since a stream's last token (not milliseconds, so the
   policy does not depend on host speed). If the most overdue decoding stream would exceed the
   budget after one other forward (`age + 2 > budget`), decode it. The budget is
   `max(4.5, #decoders + 1)` (`DEFAULT_STALL_BUDGET_FORWARDS`, `DEFAULT_DECODER_FLOOR`): the floor
   stops a crowd of decoders from starving prefill.
2. **Slot pressure.** If requests wait for a slot and all slots are busy, decode the stream with
   the fewest tokens left, so a slot frees sooner (slot blocking dominates Burst p95 TTFT).
3. Otherwise run one prefill chunk for the oldest prefilling request.
4. Otherwise decode the request closest to finishing.

Other mechanisms (all in `submission.py`):

* **LM-head skip.** Intermediate prefill chunks only need KV state, so they skip the vocabulary projection.
* **Prefix reuse.** vLLM-style automatic prefix caching at 128-token granularity: hash chain of
  chunk tokens, hit confirmed against the real token IDs, LRU eviction, the chunk holding the last
  prompt token is always recomputed. The store is per engine object and starts empty.
* **CUDA-graphed decode (`GraphedDecoder`).** A decode step is ~1,500 tiny launches and is
  launch-bound (~19 ms of GPU work in ~37-43 ms). Per layer, the fixed-shape QKV+rotary and MLP
  blocks are CUDA graphs; cache update, attention and `o_proj` stay eager. Captured in the
  constructor, falls back to the eager forward if capture fails or a cache exceeds 2048 positions.

Variants: `optimized` = all of the above. `ablation` = `optimized` with prefix reuse off.
`no_graph` = `optimized` with the eager decode (report only). Sweep spellings:
`stall:<budget>[:noprefix][:dyn<d>][:slot][:graph]`.

## Tests

```bash
python test_stall_budget_cpu.py      # exactness vs oracle, decision trace, host-speed scaling (CPU, tiny model)
python test_variants_cpu.py          # every make_engine variant is exact, incl. shared-prefix traces (CPU)
python test_prefix_reuse_cpu.py      # prefix store logic, bitwise KV roundtrip, eviction, isolation (CPU)
python test_prefix_reuse_t4.py       # prefix reuse exactness on the real FP16 model (T4)
python gate_cudagraph_full.py --n-prompts 24 --steps 64   # graphed decode vs the model's own forward, bitwise (T4)
```

## Negative result

Speculative decoding with prompt-lookup drafts (`gate_specdec.py`) reaches 2-3.9 tokens per forward in
the best case, but a multi-token forward writes KV that differs bitwise from the 1-token path in
every window, and 1 of 20 sequences at each of w=2 and w=3 differed from the oracle
(first difference at index 15). It is not used.
