# Drafts on Two Clocks: stall-budget scheduling, prefix reuse, CUDA-graphed decode

One-request-per-forward engine for Qwen2.5-1.5B (FP16) on a Colab T4. Outputs are bit-identical to
the single-request greedy oracle: every forward contains exactly one request, with the reference
128-token prefill chunking and a per-request KV cache. Scheduling only changes *when* a token is
produced, prefix reuse only skips chunks whose KV it already holds, and the CUDA-graphed decode
runs the same ops on the same shapes (checked bitwise, see Tests).

## Reproduce `results/practice.json`

Select a **T4 GPU** runtime, extract the participant kit next to these files, then run this one command:

```bash
python benchmark/setup_t4.py && python benchmark/prepare_inputs.py --out public-inputs.json && python benchmark_driver.py --trials 3
```

It checks the pinned environment, builds `public-inputs.json`, and writes `results/practice.json`.
`python evaluation/summarize_results.py` prints the measurement table from that file.

`benchmark_driver.py` is the practice driver (baseline, optimized, ablation; three trials each on
Burst and Streaming Pressure; every request is checked against a single-request oracle).

## Layout

Run every script **from the repo root** (they add the root to `sys.path`).

| Path | What it is |
| --- | --- |
| `submission.py` | Judge adapter, the only file the judge needs. `make_engine(context, "optimized" \| "ablation")`. |
| `benchmark_driver.py` | Practice driver and oracle; produces `results/practice.json`. |
| `benchmark/` | Participant-kit scripts: `setup_t4.py`, `prepare_inputs.py`, requirements. |
| `evaluation/` | `stress_t4.py` (random traces in the hidden envelope, official scoring, `--variant a,b` for a same-session A/B), `sweep_stall_budget.py` (policy sweep), `summarize_results.py` (report table from `practice.json`), `prefix_stats.py` (prefix sharing in the practice inputs). |
| `profiling/` | `microbench.py` (per-forward costs), `profile_gaps.py` (graphed-decode profile), `profile_prefill.py` (128-token chunk profile; `--variant ablation` or `chunkgraph_ablation`). |
| `gates/` | Bitwise exactness and timing checks: `gate_cudagraph.py`, `gate_cudagraph_full.py` (graphed decode), `gate_prefill_graph.py` (graphed chunks), `gate_batch_invariance.py` (batched linears vs M=1), `gate_specdec.py` (speculative decoding, rejected). `graph_decode.py` re-exports `GraphedDecoder`. |
| `tests/` | CPU and T4 tests, see Tests. |
| `sim/` | `sim_replica.py`, `policy_search.py`: pure-Python simulator (every forward = 45 ms) used to shortlist policies; the final default was chosen on the T4 sweep. |
| `results/` | Saved outputs of the runs above. |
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
* **CUDA-graphed decode (`GraphedDecoder`).** An eager decode step is launch-bound (~37-43 ms of wall
  time for ~19 ms of GPU work). Per layer, the fixed-shape QKV+rotary and MLP blocks are CUDA graphs;
  cache update, attention and `o_proj` stay eager. Captured in the constructor, falls back to the
  eager forward if capture fails or a cache exceeds 2048 positions.
* **Graphed prefill chunk (`GraphedChunk`), OFF by default** (`DEFAULT_GRAPH_PREFILL = False`).
  Full 128-token chunks that follow a non-empty cache run as CUDA graphs. Bit-exact, but it did not
  improve the score in a same-session A/B (see Results), so the default engine does not use it.

Variants: `optimized` = scheduler + LM-head skip + prefix reuse + graphed decode. `ablation` =
`optimized` with prefix reuse off. `no_graph` = `optimized` with the eager decode (report only).
`chunkgraph` / `chunkgraph_ablation` = the same with graphed prefill chunks on (report only).
Sweep spellings: `stall:<budget>[:noprefix][:dyn<d>][:slot][:graph][:chunk]`.

## Tests

```bash
python tests/test_stall_budget_cpu.py      # exactness vs oracle, decision trace, host-speed scaling (CPU, tiny model)
python tests/test_variants_cpu.py          # every make_engine variant is exact, incl. shared-prefix traces (CPU)
python tests/test_prefix_reuse_cpu.py      # prefix store logic, bitwise KV roundtrip, eviction, isolation (CPU)
python tests/test_prefix_reuse_t4.py       # prefix reuse exactness on the real FP16 model (T4)
python gates/gate_cudagraph_full.py --n-prompts 24 --steps 64   # graphed decode vs the model's own forward, bitwise (T4)
python gates/gate_prefill_graph.py         # graphed prefill chunks vs the model's own forward, bitwise (T4)
```

## Results beyond the practice trace

Saved outputs are in `results/` (names are the ones used when the runs were saved).

* **Stress test** (`evaluation/stress_t4.py`, random traces inside the hidden envelope, official scoring):
  all traces exact, no guard failures. Latency points are *not* at the cap on every trace; the weakest
  Pressure traces score well below 20 (see `results/stress*.txt`).
* **Decode profile** (`profiling/profile_gaps.py`): with graphed decode the GPU is busy ~17-18 ms of a ~18-19 ms
  step (idle ~4-5%), so asynchronous overlap would gain under 1 ms per step.
* **Graphed prefill chunks** (`gates/gate_prefill_graph.py`, `profiling/profile_prefill.py`, `evaluation/stress_t4.py --variant optimized,chunkgraph`):
  0 mismatches in KV and logits; CPU enqueue per chunk drops from ~40 ms to ~10 ms and the chunk becomes
  GPU-bound. In a same-session A/B on 6 + 6 random traces (1 trial) it scored +0.57 points on Burst and
  -1.21 on Pressure on average, so it stays off. We did not identify why Pressure got worse.
* **Speculative decoding rejected** (`gates/gate_specdec.py`): lookup drafts reach 2-3.9 tokens per forward in
  the best case, but a multi-token forward writes KV that differs bitwise from the 1-token path, and 1 of
  20 sequences at each of w=2 and w=3 differed from the oracle (first difference at index 15).
* **Batched decode rejected** (`gates/gate_batch_invariance.py`): for M = 2..8 rows, 80-100% of rows from the
  stock cuBLAS linears are not bit-identical to the M=1 result (M=1 control: 0%), so exact multi-stream
  batching is not possible with stock kernels.
