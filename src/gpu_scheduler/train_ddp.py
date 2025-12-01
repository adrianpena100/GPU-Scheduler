#!/usr/bin/env python3
"""
train_ddp.py

Minimal PyTorch DistributedDataParallel training script that:
- Works locally (multiprocessing spawn) and on an HPC cluster (env-provided RANK/WORLD_SIZE).
- Uses a tiny CNN on MNIST (downloaded automatically).
- Measures per-iteration compute time and explicit communication time (ms).
- Writes per-rank JSON trace files (ddp_trace_rank{rank}.json).

How to run locally (CPU or single-machine multi-GPU):
    python train_ddp.py --world-size 2

How to run on a cluster (SLURM with srun or sbatch):
    # ensure MASTER_ADDR and MASTER_PORT are set or provided by the scheduler, and RANK/WORLD_SIZE are exported
    srun python train_ddp.py

Note: On Linux cluster with GPUs, backend="nccl" is preferred. On Windows/macOS without GPUs, use "gloo".
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms


# ----------------------------
# Model (small, fast)
# ----------------------------
class SmallCNN(nn.Module):
    """Tiny CNN for MNIST to keep training fast."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------
# Utilities
# ----------------------------
def cuda_sync(device):
    """Synchronize CUDA if needed (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_trace_file(rank: int, trace: List[Dict], outdir: Path):
    """Persist per-rank timing trace as JSON."""
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"ddp_trace_rank{rank}.json"
    with open(path, "w") as f:
        json.dump(trace, f, indent=2)
    print(f"[rank {rank}] wrote trace to {path}")


# ----------------------------
# Training worker
# ----------------------------
def ddp_worker(rank: int, world_size: int, args):
    """Per-rank training loop that measures compute and communication separately."""
    # ---------- init process group ----------
    # If env vars exist (MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE), prefer them.
    # If running with mp.spawn locally, we initialize with localhost tcp init_method.
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank_env = int(os.environ["RANK"])
        world_size_env = int(os.environ["WORLD_SIZE"])
        rank = rank_env
        world_size = world_size_env

    backend = args.backend
    if backend == "nccl" and not torch.cuda.is_available():
        print(f"[rank {rank}] Warning: nccl requested but CUDA not available. Falling back to gloo.")
        backend = "gloo"

    if "MASTER_ADDR" not in os.environ:
        os.environ["MASTER_ADDR"] = args.master_addr
    if "MASTER_PORT" not in os.environ:
        os.environ["MASTER_PORT"] = str(args.master_port)

    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    print(f"[rank {rank}] initialized process group with backend={backend}, world_size={world_size}")

    # ---------- device ----------
    if torch.cuda.is_available() and args.use_cuda:
        # prefer mapping rank -> GPU index on a single node
        device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    else:
        device = torch.device("cpu")
    torch.manual_seed(0 + rank)

    # ---------- data ----------
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    dataset = datasets.MNIST(root="mnist_data", train=True, download=True, transform=transform)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=(device.type == "cuda")
    )

    # ---------- model / optimizer ----------
    model = SmallCNN(in_channels=1, num_classes=10).to(device)
    ddp_model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)

    optimizer = optim.SGD(ddp_model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # ---------- training loop and tracing ----------
    trace: List[Dict] = []
    num_iters = min(args.num_iterations, len(dataloader))

    for it, (data, target) in enumerate(dataloader):
        if it >= num_iters:
            break

        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # Compute timing: forward + backward (without reduction).
        # Using ddp_model.no_sync() to prevent automatic gradient reduction,
        # so we can explicitly all_reduce and measure communication time separately.
        cuda_sync(device)
        compute_start = time.perf_counter()

        # Backward inside no_sync to avoid automatic all_reduce
        with ddp_model.no_sync():
            output = ddp_model(data)
            loss = criterion(output, target)
            loss.backward()

        cuda_sync(device)
        compute_end = time.perf_counter()
        compute_ms = (compute_end - compute_start) * 1000.0

        # Communication timing: explicit all_reduce over gradients
        comm_start = time.perf_counter()
        if world_size > 1:
            for p in ddp_model.parameters():
                if p.grad is None:
                    continue
                # all_reduce sums gradients across ranks; we'll average
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= world_size
        # barrier to ensure all ranks finished all their all_reduce before measuring stop time
        dist.barrier()
        cuda_sync(device)
        comm_end = time.perf_counter()
        comm_ms = (comm_end - comm_start) * 1000.0

        # optimizer step
        optimizer.step()
        optimizer.zero_grad()

        # record
        rec = {
            "rank": rank,
            "iteration": it,
            "compute_ms": compute_ms,
            "comm_ms": comm_ms,
            "device": str(device),
        }
        trace.append(rec)

        if rank == 0:
            print(f"[rank {rank}] iter {it} compute={compute_ms:.2f}ms comm={comm_ms:.2f}ms")

    # write per-rank trace
    outdir = Path(args.outdir)
    write_trace_file(rank, trace, outdir)

    # Let rank 0 aggregate small summary
    dist.barrier()
    if rank == 0:
        # collect all per-rank files and print a tiny summary
        all_traces = []
        for r in range(world_size):
            path = outdir / f"ddp_trace_rank{r}.json"
            if path.exists():
                with open(path, "r") as f:
                    d = json.load(f)
                all_traces.append({"rank": r, "entries": len(d)})
        summary = {"world_size": world_size, "per_rank_counts": all_traces}
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[rank 0] wrote summary to {outdir / 'summary.json'}")

    dist.destroy_process_group()


# ----------------------------
# Entry point
# ----------------------------
def parse_args():
    """Parse command-line arguments for local or cluster execution."""
    p = argparse.ArgumentParser()
    p.add_argument("--world-size", type=int, default=2, help="Number of processes / GPUs to spawn locally (if env not set).")
    p.add_argument("--backend", type=str, default="gloo", choices=["nccl", "gloo"], help="Distributed backend.")
    p.add_argument("--master-addr", type=str, default="127.0.0.1", help="Master address (for local testing).")
    p.add_argument("--master-port", type=int, default=29500, help="Master port.")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size per rank.")
    p.add_argument("--num-iterations", type=int, default=10, help="Number of iterations to run (per-rank).")
    p.add_argument("--outdir", type=str, default="logs/ddp_trace", help="Output directory for per-rank traces.")
    p.add_argument("--use-cuda", action="store_true", help="Force use of CUDA if available.")
    return p.parse_args()


def main():
    """Main entry: spawn workers locally or run directly if cluster env vars are set."""
    args = parse_args()

    # If the environment already defines RANK/WORLD_SIZE (cluster / srun),
    # we call ddp_worker directly in the current process: the cluster has spawned processes already.
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        ddp_worker(rank, world_size, args)
        return

    # Otherwise, we spawn locally using multiprocessing.
    world_size = args.world_size
    if world_size <= 1:
        print("Running in single-process mode; world_size=1 (no communication).")
        # Still run the worker to produce a trace file
        ddp_worker(0, 1, args)
    else:
        print(f"Spawning {world_size} processes (local test).")
        mp.spawn(ddp_worker, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
