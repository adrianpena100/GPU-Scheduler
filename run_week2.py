#!/usr/bin/env python3
"""
run_week2.py

Week 2 deliverable runner that:
1. Spawns a local DDP training job using train_ddp.py to collect real compute/communication traces.
2. Organizes outputs into a timestamped logs/week2_run_<timestamp>/ folder.
3. Aggregates per-rank traces and computes summary statistics matching Week 1 format.

This script is the single entry point for the Week 2 milestone—no SLURM or HPC needed.

Usage:
    python run_week2.py [--world-size N] [--num-iterations M]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpu_scheduler.config import SimulationConfig  # type: ignore  # noqa: E402


def run_ddp_training(world_size: int, num_iterations: int, temp_outdir: Path) -> None:
    """
    Execute train_ddp.py with specified world size and iterations.
    Outputs per-rank traces to temp_outdir.
    """
    train_script = SRC_DIR / "gpu_scheduler" / "train_ddp.py"
    cmd = [
        sys.executable,
        str(train_script),
        "--world-size", str(world_size),
        "--backend", "gloo",  # safer default for CPU/local testing
        "--num-iterations", str(num_iterations),
        "--outdir", str(temp_outdir),
    ]
    logging.info(f"Running DDP training: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def aggregate_traces(temp_outdir: Path, world_size: int) -> dict:
    """
    Load per-rank JSON traces and compute aggregated metrics.
    Returns a summary dict with per-rank and overall statistics.
    """
    all_traces = []
    for rank in range(world_size):
        trace_path = temp_outdir / f"ddp_trace_rank{rank}.json"
        if not trace_path.exists():
            logging.warning(f"Missing trace for rank {rank}")
            continue
        with open(trace_path, "r") as f:
            trace = json.load(f)
        all_traces.extend(trace)

    if not all_traces:
        logging.error("No traces collected!")
        return {}

    # Compute overall averages
    avg_compute = statistics.mean(rec["compute_ms"] for rec in all_traces)
    avg_comm = statistics.mean(rec["comm_ms"] for rec in all_traces)
    total_iter_time = avg_compute + avg_comm  # simplified: assumes sequential

    # Per-rank breakdown
    per_rank = {}
    for rank in range(world_size):
        rank_traces = [r for r in all_traces if r["rank"] == rank]
        if rank_traces:
            per_rank[rank] = {
                "avg_compute_ms": statistics.mean(r["compute_ms"] for r in rank_traces),
                "avg_comm_ms": statistics.mean(r["comm_ms"] for r in rank_traces),
                "iterations": len(rank_traces),
            }

    summary = {
        "world_size": world_size,
        "total_iterations": len(all_traces) // world_size if world_size > 0 else 0,
        "avg_compute_ms": avg_compute,
        "avg_comm_ms": avg_comm,
        "avg_iteration_time_ms": total_iter_time,
        "per_rank": per_rank,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Week 2: Run DDP training and collect real traces.")
    parser.add_argument("--world-size", type=int, default=2, help="Number of processes (GPUs/CPUs).")
    parser.add_argument("--num-iterations", type=int, default=10, help="Iterations per rank.")
    args = parser.parse_args()

    # Setup logging
    timestamp = time.strftime("week2_run_%Y%m%d-%H%M%S")
    config = SimulationConfig()  # reuse log_dir from config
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

    logging.info(f"Week 2 DDP trace collection: world_size={args.world_size}, iterations={args.num_iterations}")

    # Step 1: Run DDP training to a temporary subdirectory
    temp_outdir = log_dir / "ddp_traces"
    run_ddp_training(args.world_size, args.num_iterations, temp_outdir)

    # Step 2: Aggregate traces
    summary = aggregate_traces(temp_outdir, args.world_size)
    if not summary:
        logging.error("Failed to aggregate traces. Exiting.")
        return

    # Step 3: Write summary
    summary_path = log_dir / "week2_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logging.info(f"Saved Week 2 summary to {summary_path}")

    # Step 4: Update latest_run pointer
    latest_path = config.log_dir / "latest_week2_run.json"
    latest_path.write_text(json.dumps(summary, indent=2))
    logging.info(f"Updated latest pointer: {latest_path}")

    # Step 5: Print console summary
    print("\nWeek 2 DDP Training Summary")
    print("===========================")
    print(f"World size: {summary['world_size']}")
    print(f"Iterations per rank: {summary['total_iterations']}")
    print(f"Avg compute: {summary['avg_compute_ms']:.2f} ms")
    print(f"Avg communication: {summary['avg_comm_ms']:.2f} ms")
    print(f"Avg iteration time: {summary['avg_iteration_time_ms']:.2f} ms")
    print("\nPer-rank breakdown:")
    for rank, stats in summary.get("per_rank", {}).items():
        print(f"  Rank {rank}: compute={stats['avg_compute_ms']:.2f}ms, comm={stats['avg_comm_ms']:.2f}ms")

    logging.info("Week 2 run complete.")


if __name__ == "__main__":
    main()
