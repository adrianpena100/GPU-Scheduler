from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List
import json
import logging
import random
import statistics
import time

from .config import SimulationConfig
from .heuristics import HeuristicFunc


@dataclass
class IterationRecord:
    """Detailed trace for one simulated training iteration."""

    iteration: int
    order: List[int]
    compute_ms: List[float]
    communication_ms: List[float]
    idle_ms: List[float]
    iteration_time_ms: float


@dataclass
class SimulationResult:
    """Aggregated metrics plus per-iteration traces for a heuristic run."""

    heuristic_name: str
    avg_iteration_time_ms: float
    avg_idle_time_ms: float
    avg_utilization: float
    iterations: List[IterationRecord]

    def to_dict(self) -> Dict:
        """Convert dataclass (including nested records) into JSON-friendly dict."""
        payload = asdict(self)
        payload["iterations"] = [asdict(it) for it in self.iterations]
        return payload


def _sample_durations(rng: random.Random, low_high: tuple[int, int], n: int) -> List[float]:
    """Draw n uniform samples in milliseconds for compute or communication time."""
    low, high = low_high
    return [rng.uniform(low, high) for _ in range(n)]


def run_simulation(config: SimulationConfig, heuristic_name: str, heuristic: HeuristicFunc, log_dir: Path) -> SimulationResult:
    """Run one heuristic across all iterations and persist detailed traces.

    Supports two comm models:
      - sequential: single-channel, no overlap (original)
      - overlap: multiple concurrent streams; compute can overlap comm; optional bucketed comm
    """
    rng = random.Random(f"{config.seed}-{heuristic_name}")
    records: List[IterationRecord] = []

    for iteration in range(config.num_iterations):
        compute_ms = _sample_durations(rng, config.compute_time_ms, config.num_gpus)
        comm_ms = _sample_durations(rng, config.communication_time_ms, config.num_gpus)
        order = heuristic(iteration, compute_ms, comm_ms, rng)

        idle_ms = [0.0 for _ in range(config.num_gpus)]

        if config.comm_model == "sequential" or config.max_concurrent_streams <= 1:
            channel_clock = 0.0
            for gpu_id in order:
                ready_time = compute_ms[gpu_id]
                start_time = max(channel_clock, ready_time)
                idle_ms[gpu_id] += max(0.0, channel_clock - ready_time)
                channel_clock = start_time + comm_ms[gpu_id]
            iteration_time = channel_clock
        else:
            # Overlap model with optional gradient bucketing and bandwidth sharing
            streams_free_at = [0.0 for _ in range(config.max_concurrent_streams)]
            # Split each GPU's communication into buckets to allow finer overlap
            bucket_comm: List[List[float]] = []
            if config.num_buckets > 1:
                for c in comm_ms:
                    # equally split comm across buckets
                    bucket = [c / config.num_buckets for _ in range(config.num_buckets)]
                    bucket_comm.append(bucket)
            else:
                bucket_comm = [[c] for c in comm_ms]

            # Schedule buckets per GPU in heuristic order
            # A GPU can start its first bucket when ready; subsequent buckets enqueue after prior bucket
            gpu_bucket_ready: List[float] = compute_ms[:]

            for gpu_id in order:
                for bdur in bucket_comm[gpu_id]:
                    # next bucket cannot start until previous bucket completes for that GPU
                    ready_time = gpu_bucket_ready[gpu_id]
                    # pick earliest-free stream
                    s_idx = min(range(config.max_concurrent_streams), key=lambda i: streams_free_at[i])
                    free_at = streams_free_at[s_idx]
                    start_time = max(free_at, ready_time)
                    idle_ms[gpu_id] += max(0.0, free_at - ready_time)

                    # Determine current active streams at start_time (excluding this one)
                    active = sum(1 for t in streams_free_at if t > start_time)
                    # When we start using a new stream while others are active, pay a startup overhead
                    new_stream_overhead_ms = 5.0 if active > 0 and free_at <= ready_time else 0.0
                    start_time += new_stream_overhead_ms

                    # Superlinear bandwidth sharing penalty to magnify ordering impact
                    alpha = 2.5  # exponent
                    contention = (active + 1) ** alpha
                    end_time = start_time + bdur * contention / max(config.bandwidth_ref, 1e-6)
                    streams_free_at[s_idx] = end_time
                    gpu_bucket_ready[gpu_id] = end_time

            iteration_time = max(streams_free_at)

        record = IterationRecord(
            iteration=iteration,
            order=order,
            compute_ms=compute_ms,
            communication_ms=comm_ms,
            idle_ms=idle_ms,
            iteration_time_ms=iteration_time,
        )
        records.append(record)

    avg_iter_time = statistics.mean(record.iteration_time_ms for record in records)
    avg_idle = statistics.mean(sum(record.idle_ms) / config.num_gpus for record in records)
    # Utilization is approximated as (compute time) / (compute + idle) averaged across GPUs.
    utilization_values: List[float] = []
    for record in records:
        per_gpu = []
        for gpu_id in range(config.num_gpus):
            total_time = record.iteration_time_ms
            per_gpu.append(record.compute_ms[gpu_id] / total_time)
        utilization_values.append(statistics.mean(per_gpu))
    avg_utilization = statistics.mean(utilization_values)

    result = SimulationResult(
        heuristic_name=heuristic_name,
        avg_iteration_time_ms=avg_iter_time,
        avg_idle_time_ms=avg_idle,
        avg_utilization=avg_utilization,
        iterations=records,
    )

    summary_path = log_dir / f"{heuristic_name}_iterations.json"
    summary_path.write_text(json.dumps(result.to_dict(), indent=2))

    logging.info(
        "Heuristic %s | avg_iter=%.2f ms | avg_idle=%.2f ms | util=%.2f",
        heuristic_name,
        avg_iter_time,
        avg_idle,
        avg_utilization,
    )

    return result


def run_all(config: SimulationConfig, heuristics: Dict[str, HeuristicFunc]) -> List[SimulationResult]:
    """Run every heuristic back-to-back and capture their metrics/logs."""
    timestamp = time.strftime("week1_run_%Y%m%d-%H%M%S")
    log_dir = config.log_dir / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "run.log"),
            logging.StreamHandler(),
        ],
        force=True,
    )

    logging.info("Starting simulation run: %s", timestamp)

    results = []
    for name, heuristic in heuristics.items():
        logging.info("Running heuristic: %s", name)
        results.append(run_simulation(config, name, heuristic, log_dir))

    summary = {
        "config": {
            "num_gpus": config.num_gpus,
            "num_iterations": config.num_iterations,
            "compute_time_ms": config.compute_time_ms,
            "communication_time_ms": config.communication_time_ms,
            "seed": config.seed,
        },
        "results": [
            {
                "heuristic": r.heuristic_name,
                "avg_iteration_time_ms": r.avg_iteration_time_ms,
                "avg_idle_time_ms": r.avg_idle_time_ms,
                "avg_utilization": r.avg_utilization,
            }
            for r in results
        ],
    }

    # Keep a lightweight summary at the root for quick inspection.
    (config.log_dir / "latest_run.json").write_text(json.dumps(summary, indent=2))
    logging.info("Saved summary to %s", config.log_dir / "latest_run.json")

    return results
