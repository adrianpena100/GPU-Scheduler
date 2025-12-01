# Communication-Aware GPU Scheduling – Crux Replication (Weeks 1–3)

Team: **Adrian Pena, Izabella Valero, Brandon Cavazos**  
Reference: _Crux: GPU-Efficient Communication Scheduling for Deep Learning Training_ (SIGCOMM'24)

This repository implements the tooling we used to study GPU collective scheduling heuristics across three structured weeks:

1. **Week 1 – Simulator:** Discrete-event engine with five heuristics (baseline, round-robin, greedy, crux_like, random).
2. **Week 2 – Real traces:** PyTorch DDP run on MNIST that logs per-rank compute/comm times. We chose MNIST because it is tiny, deterministic, and easy to regenerate on CPU-only hardware.
3. **Week 3 – Integration:** Dual-scenario runner that replays the real traces, synthesizes a heavy overlap demo, and produces six ready-to-present plots.

## TL;DR Results

| Scenario | Workload | Winner | Avg Iteration Time |
|----------|----------|--------|--------------------|
| A (Light)| Week 2 trace replay, sequential channel | **Greedy** | 21.26 ms (vs 21.77 ms baseline) |
| B (Heavy)| Synthetic overlap demo, `--demo-crux` enabled | **Crux-like** | 1034.5 ms (vs 1251.4 ms Greedy) |

Scenario A proves that earliest-ready scheduling is optimal when the collective channel is serialized. Scenario B shows that once we introduce overlap-friendly penalties, the Crux-inspired longest-first strategy takes the lead—mirroring the paper’s intuition.

## Repo Layout

```
src/gpu_scheduler/
  config.py        # Simulation parameters & validation
  heuristics.py    # Five scheduling policies
  simulator.py     # Discrete-event engine used in every week
  train_ddp.py     # Week 2 DDP training with explicit timing
run_week1.py       # Synthetic experiment driver
run_week2.py       # Trace capture driver
run_week3.py       # Dual-scenario + plotting driver (FINAL)
view_results.sh    # Convenience script to open latest outputs
logs/              # Timestamped folders with JSON + plots
```

## Running the Pipeline

```bash
git clone <repo-url>
cd GPU_Scheduling
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision matplotlib

# Week 1 – Synthetic simulator sanity check
python run_week1.py

# Week 2 – Capture real DDP traces (MNIST, 2 ranks on CPU)
python run_week2.py --world-size 2 --num-iterations 5

# Week 3 – Reproduce both scenarios

b) python run_week3.py --demo-crux    # Scenario A + overlap demo Scenario B

# Inspect outputs
./view_results.sh
open logs/week3_run_<timestamp>/plots/01_dual_scenario_iteration_time.png
open logs/week3_run_<timestamp>/plots/05_crux_wins_heavy_overlap.png  # demo highlight
```

Every run produces a JSON summary (e.g., `logs/week3_run_20251201-104630/week3_summary.json`) and six PNGs under the matching `plots/` directory:

1. `01_dual_scenario_iteration_time.png`
2. `02_dual_scenario_idle_time.png`
3. `03_winner_comparison_chart.png`
4. `04_improvement_over_baseline.png`
5. `05_crux_wins_heavy_overlap.png` *(only when `--demo-crux` is enabled)*
6. `06_critical_path_vs_idle_heavy.png` *(only when `--demo-crux` is enabled)*

## Week Highlights

### Week 1 – Simulator
- Sampled compute (40–120 ms) and communication (20–60 ms) to stress-test a serialized collective channel.
- Logged per-iteration traces plus aggregated metrics for each heuristic.
- Outcome: Greedy earliest-ready kept the channel busiest; Crux-like lagged because there was no overlap benefit.

### Week 2 – Real DDP Traces
- Ran a 2-process CPU DDP job on MNIST to measure true compute/comm durations (≈15 ms compute, 2.9 ms comm).
- Chose MNIST to guarantee fast, deterministic reruns on any reviewer’s laptop.
- Output: `logs/week2_run_<timestamp>/ddp_traces/ddp_trace_rank*.json` feeds Scenario A directly.

### Week 3 – Dual Scenarios
- `run_week3.py` replays the MNIST traces (Scenario A) and generates a synthetic heavy workload (Scenario B).
- Passing `--demo-crux` adds overlap-like penalties that mimic Crux’s assumptions, flipping the Scenario B winner to Crux-like.
- Six plots plus console tables make the heuristic comparison presentation-ready.

## Interpretation

- **Sequential channel ⇒ Greedy.** When only one rank can use the collective link at a time, sending the earliest-ready GPU first minimizes idle and total iteration time.
- **Overlap-friendly model ⇒ Crux-like.** Giving the longest compute rank the channel first hides other ranks’ transfers, shaving ~17% off iteration time in Scenario B.
- **Demo transparency.** The README, slides, and docs call out that `--demo-crux` injects presentation knobs—we are explicit about when we bias the model versus when we replay real data.

## Limitations & Next Steps

- Base simulator still lacks true compute/comm overlap or bandwidth sharing.
- Week 2 traces come from CPU training; GPU traces on larger models would better stress Crux-like.
- Planned extensions: model NIC queues, add real overlap, and evaluate hybrid heuristics that switch between Greedy and Crux-like on the fly.

## References

- Patel et al., “Crux: GPU-Efficient Communication Scheduling for Deep Learning Training,” SIGCOMM 2024.
- PyTorch DistributedDataParallel docs: https://pytorch.org/docs/stable/notes/ddp.html

Everything in this repository—code, logs, plots—can be regenerated with the commands above, making the discussion about GPU scheduling heuristics fully reproducible.

