# Week 1 Progress – Communication-Aware GPU Scheduling

Team: **Adrian Pena, Izabella Valero, Brandon Cavazos**  
Reference: _Crux: GPU-Efficient Communication Scheduling for Deep Learning Training_ (SIGCOMM’24)

This repository holds the **Week 1 deliverable** for our scaled-down Crux replication project. Our objective this week was to stand up a deterministic simulator that captures Crux’s compute-versus-communication tradeoff so we can validate heuristics before running heavier PyTorch jobs.

## ✅ What we built this week

- **Discrete-event simulator**: models each GPU finishing compute, contending for a shared all-reduce channel, and waiting until a scheduler grants access.
- **Five heuristics**: baseline FIFO, round-robin, greedy earliest-ready, Crux-inspired “longest compute first,” and random shuffle—each one is a policy for ordering communication windows.
- **Reproducible configuration**: 4 GPUs, 10 iterations, compute range 40–120 ms, communication range 20–60 ms, seed=42. These bounds match small CNN workloads (MNIST/CIFAR) and create realistic contention without needing a 96-GPU cluster.
- **Structured logging & metrics**: every iteration records compute, communication, idle, and iteration duration. We summarize the run with average iteration time, average per-GPU idle, and a utilization proxy.

Although the simulator uses synthetic durations today, the exact harness, logging, and metrics will ingest real traces in Week 2.

## � Week 1 experiment results

Command executed:

```bash
python3 run_week1.py
```

Console + log output (stored under `logs/`):

| heuristic    | avg iteration (ms) | avg idle (ms) | utilization |
|--------------|-------------------:|--------------:|------------:|
| baseline     | 252.5              | 76.9          | 0.31        |
| round_robin  | 238.8              | 57.1          | 0.33        |
| greedy       | 236.2              | 46.0          | 0.35        |
| crux_like    | 255.6              | 75.4          | 0.32        |
| random       | 242.1              | 55.1          | 0.34        |

Interpretation: greedy earliest-ready keeps the shared link busiest (lowest idle, highest utilization), while the Crux-like longest-first policy underperforms in this light workload—hinting that its advantages may appear only when communication dominates. Every heuristic still beats baseline FIFO, demonstrating that the simulator differentiates meaningful scheduling choices.

## 🧠 Simulator anatomy

1. Sample compute/communication durations per GPU using the ranges above.
2. Apply the selected heuristic to determine the communication order.
3. Walk the order to accumulate idle time (waiting for the channel) and total iteration duration.
4. Persist per-iteration traces as JSON for plotting and compute per-heuristic summaries.

Per run we create `logs/<timestamp>/run.log`, `<heuristic>_iterations.json`, and refresh `logs/latest_run.json` for quick comparisons.

## 📁 Repo layout

```
src/gpu_scheduler/
  config.py        # Simulation parameters and validation
  heuristics.py    # Heuristic definitions
  simulator.py     # Core discrete-event logic + logging helpers
run_week1.py       # Entry point for executing all heuristics
logs/              # Auto-created timestamped outputs
```

## ⏭️ Next steps (Weeks 2–3)

- Capture real PyTorch DistributedDataParallel traces on 2–4 GPUs and feed them into the simulator.
- Log actual utilization via PyTorch profiler or `nvidia-smi` to validate the utilization proxy.
- Add visualization notebooks comparing heuristics on measured workloads and investigate when the Crux-inspired ordering provides gains.

This repository documents the Week 1 milestone end-to-end: configuration rationale, simulator implementation, logged outputs, and the plan for scaling toward the full Crux replication.
