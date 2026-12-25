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
Burst and Streaming Pressure; every request is checked against a single-request oracle). It is the
provided driver with two logging additions: each trial also stores the engine's counters
(`engine_stats`: urgent/slot decodes, prefix hits, graphed decodes, max gaps) and the environment block
stores the git commit and whether the tree was dirty. Measurement and scoring code are unchanged.
All numbers in `results/` marked "pinned" were produced on torch 2.12.0+cu126 / transformers 5.15.1.

## Layout

Run every script **from the repo root** (they add the root to `sys.path`).

| Path | What it is |
| --- | --- |
| `submission.py` | Judge adapter, the only file the judge needs. `make_engine(context, "optimized" \| "ablation")`. |
| `benchmark_driver.py` | Practice driver and oracle; produces `results/practice.json`. |
| `benchmark/` | Participant-kit scripts: `setup_t4.py`, `prepare_inputs.py`, requirements. |
| `evaluation/` | `stress_t4.py` (random traces in the hidden envelope, official scoring, `--variant a,b` for a same-session A/B), `sweep_stall_budget.py` (policy sweep), `summarize_results.py` (report table from `practice.json`), `prefix_stats.py` (prefix sharing in the practice inputs). |
| `profiling/` | `microbench.py` (per-forward costs, writes `results/microbench.json`), `profile_gaps.py` (graphed-decode profile), `profile_prefill.py` (128-token chunk profile; `--variant ablation` or `chunkgraph_ablation`). |
| `gates/` | Bitwise exactness and timing checks: `gate_cudagraph.py`, `gate_cudagraph_full.py` (graphed decode), `gate_graph_lengths.py` (graphed decode at every cache length 1-832), `gate_prefill_graph.py` (graphed chunks), `gate_batch_invariance.py` (batched linears vs M=1), `gate_specdec.py` (speculative decoding, rejected). `graph_decode.py` re-exports `GraphedDecoder`. |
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
* **CUDA-graphed decode (`GraphedDecoder`).** An eager decode step is launch-bound (~40 ms of wall
  time for ~17-20 ms of GPU work, `results/microbench.json`). Per layer, the fixed-shape QKV+rotary and MLP blocks are CUDA graphs;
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
python gates/gate_graph_lengths.py         # graphed decode vs the model's forward at every cache length 1..832, bitwise (T4)
python gates/gate_prefill_graph.py         # graphed prefill chunks vs the model's own forward, bitwise (T4)
```

## Results beyond the practice trace

Saved outputs are in `results/`. "Pinned" = torch 2.12.0+cu126 (the judge stack); other runs say so.

* **Practice trace** (`practice.json`, `practice_log.txt`, pinned, median of 3, all runs exact): Burst p95 TTFT
  8052 ms (baseline) -> 2782 (optimized) / 3343 (ablation); Pressure p95 worst gap 357 -> 146 / 138 ms.
* **Stress test** (`evaluation/stress_t4.py`, random traces inside the hidden envelope, official scoring;
  `stress_final.json/.txt`, pinned, 6 + 6 traces, 3 trials, seed 0): all 12 traces exact, no guard failures.
  Mean latency points 19.63 (Burst) and 17.62 (Pressure) out of 20. Points are *not* at the cap on every trace
  (weakest: Burst 18.4, Pressure 12.3). Identical code varies by up to ~3 points on a single trace between
  sessions, so small differences are not significant.
* **Decode profile** (`profiling/profile_gaps.py`, `profile_gaps.json`, pinned): with graphed decode a step is
  19.8 ms (cache 64) to 23.0 ms (cache 700) with the GPU busy 17.8-21.5 ms, so idle time is only 1.5-2.0 ms and
  CPU/GPU overlap is not worth building. The `cat`/copy cost doubles with cache length (1.3 -> 2.6 ms), which
  points at a preallocated KV buffer as the next target.
* **Per-forward costs** (`profiling/microbench.py`, `microbench.json`, pinned): a decode forward and a full
  128-token chunk both cost ~40 ms; eager decode keeps the GPU busy only 17-20 ms of that.
* **Exactness gates** (T4, pinned): graphed decode 0 mismatches over 1,280 steps (`gate_cudagraph_full.txt`, saves
  13.8 ms/step) and at every cache length 1..832 (`gate_graph_lengths.txt`, 1,664 cases); CPU variant tests all
  exact (`test_variants_cpu.txt`).
* **Graphed prefill chunks** (`gates/gate_prefill_graph.py`, `profiling/profile_prefill.py`): 0 mismatches in KV
  and logits, and CPU enqueue per chunk falls from ~31 ms to ~9 ms, but the wall-time saving varied between
  sessions (6.4 ms in one run, 1.6 ms in another; `gate_prefill_graph.txt` records the latter as GATE 5: FAIL at its
  4.0 ms threshold, which we lowered from 8.0 after seeing the first result). Same-session A/B of `optimized` vs
  `chunkgraph`, 6 + 6 traces, 1 trial: torch 2.14.1 (`stress_ab_torch214.json`) +0.57 Burst / -1.21 Pressure;
  pinned stack (`stress_ab.json`) +0.53 Burst / +0.75 Pressure. The sign for Pressure flipped and both are within the
  session noise above, so we call it inconclusive and left it off.
* **Speculative decoding rejected** (`gates/gate_specdec.py, results/gate_specdec.txt`): lookup
  drafts reach 1.8-3.9 tokens per forward end to end, but a multi-token forward writes KV that differs bitwise from the 1-token path in every window tested. 1 of 20 sequences differed from the oracle at each of w=2 and w=3 (first difference at token 15); w=4 and w=6 happened not to diverge on these 20 prompts.
* **Batched decode rejected** (`gates/gate_batch_invariance.py`): for M = 2..8 rows, 80-100% of rows from the
  stock cuBLAS linears are not bit-identical to the M=1 result (M=1 control: 0%), so exact multi-stream
  batching is not possible with stock kernels.