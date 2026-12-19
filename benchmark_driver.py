"""Practice benchmark driver for Drafts on Two Clocks.

Run on the required Colab NVIDIA T4 after preparing public-inputs.json and
installing benchmark/requirements-t4.txt:

    python benchmark_driver.py --trials 3

The script runs Burst and Streaming Pressure for baseline, optimized and
ablation variants. It computes a single-request target-only oracle once per
workload, validates every measured request against it, and writes
results/practice.json.

This is a practice driver authored for the participant kit, not the official
private judge driver.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

from submission import Engine, make_baseline_engine, make_engine


MODEL_ID = "Qwen/Qwen2.5-1.5B"
MODEL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
MAX_ACTIVE = 8
BASELINE_CHUNK_SIZE = 128
REPLAY_DEADLINE_SECONDS = 90.0
VARIANTS = ("baseline", "optimized", "ablation")


@dataclass
class EngineContext:
    target: Any
    device: str
    eos_id: int
    max_active: int


def load_inputs(path: Path) -> dict[str, list[dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}. Run benchmark/prepare_inputs.py first.")
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if "burst" not in data or "pressure" not in data:
        raise ValueError("public-inputs.json must contain 'burst' and 'pressure'")
    return data


def load_model() -> tuple[Qwen2ForCausalLM, Any]:
    """Load the pinned target model and its tokenizer onto the required T4."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a Colab T4 GPU.")

    gpu_name = torch.cuda.get_device_name(0)
    if "T4" not in gpu_name:
        raise RuntimeError(f"This challenge requires an NVIDIA T4; detected {gpu_name!r}.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly one GPU, found {torch.cuda.device_count()}.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID,revision=MODEL_REVISION)
    model = Qwen2ForCausalLM.from_pretrained(MODEL_ID,revision=MODEL_REVISION,dtype=torch.float16,attn_implementation="sdpa")
    model = model.to("cuda")
    model.eval()
    model.config.use_cache = True

    if tokenizer.eos_token_id is None:
        raise RuntimeError("The target tokenizer has no EOS token ID.")

    return model, tokenizer


def create_context(model: Qwen2ForCausalLM,tokenizer: Any,) -> EngineContext:
    """Package the already-loaded target and judge-provided settings."""
    return EngineContext(target=model,device=str(model.device),eos_id=int(tokenizer.eos_token_id),max_active=MAX_ACTIVE)


def make_factory(context: EngineContext, variant: str) -> Callable[[], Engine]:
    if variant == "baseline":
        return lambda: make_baseline_engine(context)
    if variant in ("optimized", "ablation"):
        return lambda: make_engine(context, variant)  
    raise ValueError(f"Unknown variant: {variant}")


def model_forward(model: Qwen2ForCausalLM,input_ids: torch.Tensor,cache: Any = None) -> Any:
    """One Qwen forward; the prompt contains no padding tokens."""
    return model(input_ids=input_ids, past_key_values=cache, use_cache=True)


def greedy_oracle_one(model: Qwen2ForCausalLM,device: str,prompt_ids: list[int],output_tokens: int,chunk_size: int = BASELINE_CHUNK_SIZE) -> list[int]:
    """Generate one request alone using target-only greedy decoding.
    The oracle uses the reference 128-token prefill chunk size. It produces
    expected IDs independently of the multi-request scheduler.
    """
    cache = None
    final_logits = None

    with torch.inference_mode():
        for start in range(0, len(prompt_ids), chunk_size):
            chunk = prompt_ids[start : start + chunk_size]
            input_ids = torch.tensor([chunk], dtype=torch.long, device=device)
            output = model_forward(model, input_ids, cache)
            cache = output.past_key_values
            final_logits = output.logits[:, -1, :]

        if final_logits is None:
            raise ValueError("Oracle received an empty prompt")

        # Token 1 comes from the final prefill chunk's logits.
        token = int(torch.argmax(final_logits, dim=-1).item())
        generated = [token]

        while len(generated) < output_tokens:
            input_ids = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)
            output = model_forward(model, input_ids, cache)
            cache = output.past_key_values
            token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
            generated.append(token)

    return generated


def build_oracle(model: Qwen2ForCausalLM,device: str,requests: list[dict[str, Any]],) -> dict[str, list[int]]:
    oracle: dict[str, list[int]] = {}

    for index, request in enumerate(requests, start=1):
        rid = str(request["request_id"])
        oracle[rid] = greedy_oracle_one(
            model=model,
            device=device,
            prompt_ids=[int(x) for x in request["prompt_ids"]],
            output_tokens=int(request["output_tokens"]),
        )
    torch.cuda.synchronize()
    return oracle


class ReplayRecorder:
    """Records callbacks and enforces the driver-visible emit contract."""

    def __init__(self, start_time: float) -> None:
        self.start_time = start_time
        self.scheduled_arrival_ms: dict[str, float] = {}
        self.output_budgets: dict[str, int] = {}
        self.token_ids: dict[str, list[int]] = {}
        self.commit_ms: dict[str, list[float]] = {}
        self.step_commits: dict[str, int] = {}
        self.on_commit: Callable[[str, int, float], None] | None = None

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start_time) * 1000.0

    def register(self, request: dict[str, Any], scheduled_arrival_ms: float) -> dict[str, Any]:
        rid = str(request["request_id"])
        if rid in self.scheduled_arrival_ms:
            raise ValueError(f"Request {rid} was released more than once")

        self.scheduled_arrival_ms[rid] = float(scheduled_arrival_ms)
        self.output_budgets[rid] = int(request["output_tokens"])
        self.token_ids[rid] = []
        self.commit_ms[rid] = []

        return {
            "request_id": rid,
            "arrival_ms": float(scheduled_arrival_ms),
            "prompt_ids": [int(x) for x in request["prompt_ids"]],
            "output_tokens": int(request["output_tokens"]),
        }

    def begin_step(self) -> None:
        self.step_commits = {}

    def emit(self, request_id: str, token_id: int) -> None:
        rid = str(request_id)
        if rid not in self.token_ids:
            raise RuntimeError(f"Engine emitted for unreleased request {rid}")
        if not isinstance(token_id, int):
            raise TypeError(f"emit token_id must be a Python int, got {type(token_id).__name__}")
        if self.step_commits.get(rid, 0) >= 8:
            raise RuntimeError(f"Driver detected >8 commits for {rid} in one step")
        if len(self.token_ids[rid]) >= self.output_budgets[rid]:
            raise RuntimeError(f"Engine emitted too many tokens for {rid}")

        # Timestamp inside the callback, as required by the participant brief.
        timestamp_ms = self.elapsed_ms()
        self.token_ids[rid].append(int(token_id))
        self.commit_ms[rid].append(timestamp_ms)
        self.step_commits[rid] = self.step_commits.get(rid, 0) + 1

        if self.on_commit is not None:
            self.on_commit(rid, len(self.token_ids[rid]), timestamp_ms)

    def pending_released(self) -> bool:
        return any(len(self.token_ids[rid]) < self.output_budgets[rid]for rid in self.token_ids)

    def all_registered_complete(self, total_request_count: int) -> bool:
        return (len(self.token_ids) == total_request_count and not self.pending_released())

    def output_payload(self) -> dict[str, Any]:
        return {"token_ids": self.token_ids,"scheduled_arrival_ms": self.scheduled_arrival_ms,"commit_ms": self.commit_ms}


def wait_until_release(recorder: ReplayRecorder, next_release_ms: float) -> None:
    remaining_ms = next_release_ms - recorder.elapsed_ms()
    if remaining_ms > 0:
        time.sleep(remaining_ms / 1000.0)


def run_burst(engine: Engine,requests: list[dict[str, Any]],*,timeout_seconds: float = REPLAY_DEADLINE_SECONDS) -> tuple[dict[str, Any], float]:
    """Replay Burst: release all requests at their absolute scheduled times."""
    ordered = sorted(requests, key=lambda r: float(r["arrival_ms"]))
    start_time = time.perf_counter()
    recorder = ReplayRecorder(start_time)
    next_index = 0
    steps = 0

    while not recorder.all_registered_complete(len(ordered)):
        elapsed = recorder.elapsed_ms()
        arrivals: list[dict[str, Any]] = []

        # Stable sorting preserves fixture order for equal arrival timestamps.
        while next_index < len(ordered):
            request = ordered[next_index]
            scheduled = float(request["arrival_ms"])
            if scheduled > elapsed:
                break
            arrivals.append(recorder.register(request, scheduled))
            next_index += 1

        recorder.begin_step()
        engine.step(arrivals, recorder.emit)
        steps += 1

        if recorder.elapsed_ms() > timeout_seconds * 1000.0:
            raise TimeoutError("Burst replay exceeded the 90-second deadline")
        if steps > 1_000_000:
            raise RuntimeError("Burst replay exceeded the step watchdog")

        if not recorder.pending_released() and next_index < len(ordered):
            wait_until_release(recorder,float(ordered[next_index]["arrival_ms"]))
        elif not recorder.pending_released() and next_index >= len(ordered):
            break

    torch.cuda.synchronize()
    makespan_ms = max(
        (times[-1] for times in recorder.commit_ms.values() if times),
        default=0.0,
    ) - min(recorder.scheduled_arrival_ms.values(), default=0.0)
    return recorder.output_payload(), makespan_ms


def run_pressure(engine: Engine,requests: list[dict[str, Any]],*,timeout_seconds: float = REPLAY_DEADLINE_SECONDS,) -> tuple[dict[str, Any], float]:
    """Replay Pressure using the first steady stream's fourth commit as trigger."""
    steady = [request for request in requests if bool(request.get("steady", False))]
    delayed = [request for request in requests if not bool(request.get("steady", False))]
    if len(steady) != 4:
        raise ValueError(f"Expected four steady streams, found {len(steady)}")
    delayed = sorted(delayed, key=lambda r: float(r["arrival_ms"]))
    if not delayed or not any(float(r["arrival_ms"]) == 0.0 for r in delayed):
        raise ValueError("Pressure fixture must include a delayed request at offset 0")

    steady_ids = {str(request["request_id"]) for request in steady}
    trigger: dict[str, float | None] = {"time_ms": None}

    start_time = time.perf_counter()
    recorder = ReplayRecorder(start_time)

    def detect_trigger(rid: str, token_count: int, timestamp_ms: float) -> None:
        if rid in steady_ids and token_count == 4 and trigger["time_ms"] is None:
            trigger["time_ms"] = timestamp_ms
            print(f"  Pressure trigger at {timestamp_ms:.3f} ms (fourth steady token)")

    recorder.on_commit = detect_trigger

    initial_released = False
    delayed_index = 0
    total_count = len(requests)
    steps = 0

    while not recorder.all_registered_complete(total_count):
        elapsed = recorder.elapsed_ms()
        arrivals: list[dict[str, Any]] = []

        # At t=0, release ONLY the four designated steady streams.
        if not initial_released:
            for request in steady:  # fixture order is preserved
                arrivals.append(recorder.register(request, 0.0))
            initial_released = True

        trigger_ms = trigger["time_ms"]
        if trigger_ms is not None:
            # Fixture arrival_ms values for non-steady requests are offsets
            # from the trigger, not absolute replay times.
            while delayed_index < len(delayed):
                request = delayed[delayed_index]
                scheduled = float(trigger_ms) + float(request["arrival_ms"])
                if scheduled > elapsed:
                    break
                arrivals.append(recorder.register(request, scheduled))
                delayed_index += 1

        recorder.begin_step()
        engine.step(arrivals, recorder.emit)
        steps += 1

        if recorder.elapsed_ms() > timeout_seconds * 1000.0:
            raise TimeoutError("Streaming Pressure replay exceeded 90 seconds")
        if steps > 1_000_000:
            raise RuntimeError("Pressure replay exceeded the step watchdog")

        if not recorder.pending_released():
            trigger_ms = trigger["time_ms"]
            if trigger_ms is None:
                raise RuntimeError(
                    "All released steady requests completed before a fourth-token trigger"
                )
            if delayed_index < len(delayed):
                next_release = (
                    float(trigger_ms) + float(delayed[delayed_index]["arrival_ms"])
                )
                wait_until_release(recorder, next_release)
            elif len(recorder.token_ids) < total_count:
                raise RuntimeError("Pressure replay has unreleased requests but no next release")

    torch.cuda.synchronize()
    makespan_ms = max(
        (times[-1] for times in recorder.commit_ms.values() if times),
        default=0.0,
    ) - min(recorder.scheduled_arrival_ms.values(), default=0.0)
    return recorder.output_payload(), makespan_ms


def run_warmup(engine: Engine) -> None:
    """Run the two fixed warmup requests required by the participant brief."""
    warmup_requests = [
        {
            "request_id": "__warmup_17",
            "arrival_ms": 0.0,
            "prompt_ids": [17] * 32,
            "output_tokens": 3,
        },
        {
            "request_id": "__warmup_21",
            "arrival_ms": 0.0,
            "prompt_ids": [21] * 160,
            "output_tokens": 3,
        },
    ]
    counts = {request["request_id"]: 0 for request in warmup_requests}

    def warm_emit(request_id: str, token_id: int) -> None:
        if request_id not in counts:
            raise RuntimeError(f"Unexpected warmup request ID: {request_id}")
        counts[request_id] += 1
        if counts[request_id] > 3:
            raise RuntimeError("Warmup emitted more than three tokens")

    engine.step(warmup_requests, warm_emit)
    for _ in range(100):
        if all(count == 3 for count in counts.values()):
            torch.cuda.synchronize()
            return
        engine.step([], warm_emit)

    raise RuntimeError(f"Warmup did not complete: {counts}")


def nearest_rank_p95(values: list[float]) -> float:
    if not values:
        return float("nan")
    ordered = sorted(float(value) for value in values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def analyze_trial(workload_name: str,requests: list[dict[str, Any]],payload: dict[str, Any],oracle: dict[str, list[int]],makespan_ms: float) -> dict[str, Any]:
    token_ids = payload["token_ids"]
    scheduled = payload["scheduled_arrival_ms"]
    commit_ms = payload["commit_ms"]

    exact = 0
    first_mismatch: dict[str, Any] = {}
    ttft_values: list[float] = []

    for request in requests:
        rid = str(request["request_id"])
        actual = token_ids.get(rid, [])
        expected = oracle[rid]
        if actual == expected and len(actual) == int(request["output_tokens"]):
            exact += 1
        else:
            mismatch_index = next(
                (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                min(len(actual), len(expected)),
            )
            first_mismatch[rid] = {
                "first_different_position_zero_based": mismatch_index,
                "actual_length": len(actual),
                "expected_length": len(expected),
                "actual_token": actual[mismatch_index] if mismatch_index < len(actual) else None,
                "expected_token": expected[mismatch_index] if mismatch_index < len(expected) else None,
            }

        times = commit_ms.get(rid, [])
        if times:
            ttft_values.append(times[0] - float(scheduled[rid]))

    result: dict[str, Any] = {
        "exact_request_fraction": exact / len(requests) if requests else 1.0,
        "exact_requests": exact,
        "total_requests": len(requests),
        "makespan_ms": makespan_ms,
        "p95_ttft_ms": nearest_rank_p95(ttft_values),
        "first_mismatches": first_mismatch,
    }

    if workload_name == "pressure":
        steady_ids = [
            str(request["request_id"])
            for request in requests
            if bool(request.get("steady", False))
        ]
        max_gaps: list[float] = []
        for rid in steady_ids:
            times = commit_ms.get(rid, [])
            gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
            max_gaps.append(max(gaps) if gaps else float("nan"))
        result["steady_stream_max_gaps_ms"] = dict(zip(steady_ids, max_gaps))
        result["p95_worst_inter_token_gap_ms"] = nearest_rank_p95(max_gaps)

    return result


def _git_state() -> dict[str, Any]:
    """Commit the results were produced from, and whether the working tree had uncommitted changes."""
    import subprocess

    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": None, "git_dirty": None}


def run_variant_trial(
    *,
    context: EngineContext,
    variant: str,
    workload_name: str,
    requests: list[dict[str, Any]],
    oracle: dict[str, list[int]],
) -> dict[str, Any]:
    factory = make_factory(context, variant)

    # A new engine is used for warmup; measured replay gets a fresh instance.
    warmup_engine = factory()
    run_warmup(warmup_engine)
    del warmup_engine
    gc.collect()
    torch.cuda.synchronize()

    engine = factory()
    torch.cuda.reset_peak_memory_stats()

    if workload_name == "burst":
        payload, makespan_ms = run_burst(engine, requests)
    elif workload_name == "pressure":
        payload, makespan_ms = run_pressure(engine, requests)
    else:
        raise ValueError(workload_name)

    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    analysis = analyze_trial(workload_name, requests, payload, oracle, makespan_ms)

    trial = {
        "peak_allocated_mib": peak_mib,
        **payload,
        "metrics": analysis,
        # scheduler / cache counters of the engine that produced this trial (report evidence)
        "engine_stats": {k: v for k, v in getattr(engine, "stats", {}).items()},
    }

    print(
        f"  {workload_name}/{variant}: exact="
        f"{analysis['exact_request_fraction']:.3f}, "
        f"TTFT-p95={analysis['p95_ttft_ms']:.3f} ms, "
        f"makespan={makespan_ms:.3f} ms, peak={peak_mib:.1f} MiB"
    )
    if workload_name == "pressure":
        print(
            "    Pressure p95 worst gap: "
            f"{analysis['p95_worst_inter_token_gap_ms']:.3f} ms"
        )
    if analysis["first_mismatches"]:
        print("    WARNING: token mismatch(s):", analysis["first_mismatches"])

    del engine
    gc.collect()
    return trial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path("public-inputs.json"),
        help="Path to prepared public-inputs.json",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Measured trials per workload and variant (challenge requires 3)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/practice.json"),
    )
    parser.add_argument(
        "--workload",
        choices=("all", "burst", "pressure"),
        default="all",
    )
    parser.add_argument(
        "--variant",
        choices=("all", "baseline", "optimized", "ablation"),
        default="all",
    )
    args = parser.parse_args()

    if args.trials < 1:
        raise ValueError("--trials must be at least 1")

    data = load_inputs(args.inputs)
    model, tokenizer = load_model()
    context = create_context(model, tokenizer)

    selected_workloads = (("burst", "pressure") if args.workload == "all" else (args.workload,))
    selected_variants = (VARIANTS if args.variant == "all" else (args.variant,))

    all_results: dict[str, Any] = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "target": MODEL_ID,
            "target_revision": MODEL_REVISION,
            "dtype": "float16",
            "attention_implementation": "sdpa",
            **_git_state(),
        },
        "workloads": {},
    }

    for workload_name in selected_workloads:
        requests = data[workload_name]
        print(f"\nPreparing {workload_name}: {len(requests)} requests")
        oracle = build_oracle(model, context.device, requests)
        workload_results: dict[str, Any] = {}

        for variant in selected_variants:
            print(f"\nRunning {workload_name}/{variant}")
            trials: list[dict[str, Any]] = []
            for trial_index in range(args.trials):
                print(f" Trial {trial_index + 1}/{args.trials}")
                trial = run_variant_trial(
                    context=context,
                    variant=variant,
                    workload_name=workload_name,
                    requests=requests,
                    oracle=oracle,
                )
                trials.append(trial)
            workload_results[variant] = {"trials": trials}

        all_results["workloads"][workload_name] = workload_results

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=2)
        file.write("\n")

    print(f"\nSaved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()