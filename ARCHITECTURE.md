# GPU Scheduling Project - File Relationships

## Execution Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                         Week 3: run_week3.py                     │
│                    (FINAL - Dual Scenario Analysis)               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ imports
                              ├──────────────┬──────────────┬──────────────┐
                              ▼              ▼              ▼              ▼
                    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
                    │ config.py   │  │heuristics.py│  │simulator.py │  │matplotlib   │
                    │             │  │             │  │             │  │numpy        │
                    │ Parameters  │  │ 5 policies  │  │ Event loop  │  │             │
                    └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘
                              │
                   ┌──────────┴──────────┐
                   │                     │
                   ▼                     ▼
         ┌──────────────────┐  ┌──────────────────┐
         │  SCENARIO A      │  │  SCENARIO B      │
         │  (Light)         │  │  (Heavy)         │
         │                  │  │                  │
         │ Loads Week 2     │  │ Generates        │
         │ DDP traces       │  │ synthetic traces │
         │ (real data)      │  │ (4 GPUs)         │
         └──────────────────┘  └──────────────────┘
                   │                     │
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │  Replay with all    │
                   │  5 heuristics:      │
                   │  - baseline         │
                   │  - round_robin      │
                   │  - greedy           │
                   │  - crux_like        │
                   │  - random           │
                   └─────────────────────┘
                              │
                   ┌──────────┴──────────┐
                   │                     │
                   ▼                     ▼
         ┌──────────────────┐  ┌──────────────────┐
         │  Compute Metrics │  │  Generate Plots  │
         │  - avg iter time │  │  - 01: iter time │
         │  - avg idle time │  │  - 02: idle time │
         │  - utilization   │  │  - 03: combined  │
         └──────────────────┘  │  - 04: improve%  │
                                │  - 05: Crux win highlight │
                                │  - 06: Critical path vs idle │
                   │            └──────────────────┘
                   │                     │
                   └──────────┬──────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │  Save Results:      │
                   │  - JSON summaries   │
                   │  - PNG plots        │
                   │  - Detailed logs    │
                   └─────────────────────┘
```

## Week Dependencies

```
Week 1 (Synthetic)
    ├── src/gpu_scheduler/config.py
    ├── src/gpu_scheduler/heuristics.py
    └── src/gpu_scheduler/simulator.py
    └── run_week1.py
         │
         └─> logs/week1_run_*/
                ├── run.log
                ├── baseline_iterations.json
                ├── greedy_iterations.json
                └── ...

Week 2 (Real Traces)
    ├── src/gpu_scheduler/train_ddp.py
    └── run_week2.py
         │
         └─> logs/week2_run_*/
                ├── run.log
                ├── week2_summary.json
                └── ddp_traces/
                     ├── ddp_trace_rank0.json
                     └── ddp_trace_rank1.json

Week 3 (Integration)
    ├── run_week3.py  <-- uses Week 1 simulator + Week 2 traces
    │   │
    │   ├── Loads: logs/week2_run_*/ddp_traces/*.json
    │   ├── Uses:  src/gpu_scheduler/{config,heuristics,simulator}.py
    │   ├── Optional: `--demo-crux` enables overlap demo knobs for Scenario B
    │   │
    │   └─> logs/week3_run_*/
    │          ├── run.log
    │          ├── week3_summary.json
    │          └── plots/
    │               ├── 01_dual_scenario_iteration_time.png
    │               ├── 02_dual_scenario_idle_time.png
    │               ├── 03_winner_comparison_chart.png
    │               ├── 04_improvement_over_baseline.png
    │               ├── 05_crux_wins_heavy_overlap.png
    │               └── 06_critical_path_vs_idle_heavy.png
    │
    └── view_results.sh  <-- helper script to view latest results
```

## Data Flow

```
┌──────────────────┐
│  Week 2 DDP      │
│  Training Run    │
│                  │
│  train_ddp.py    │
│  spawns 2 procs  │
└────────┬─────────┘
         │
         │ per-iteration timing
         ▼
┌─────────────────────────────────┐
│  DDP Traces (JSON)              │
│  {                              │
│    "rank": 0,                   │
│    "iteration": 0,              │
│    "compute_ms": 16.01,         │
│    "comm_ms": 2.86,             │
│    ...                          │
│  }                              │
└────────┬────────────────────────┘
         │
         │ loaded by run_week3.py
         ▼
┌─────────────────────────────────┐
│  Scenario A Data Structure      │
│  compute_per_iter = [           │
│    [16.01, 14.16],  # iter 0    │
│    [15.92, 13.88],  # iter 1    │
│    ...                          │
│  ]                              │
│  comm_per_iter = [              │
│    [2.86, 2.90],                │
│    ...                          │
│  ]                              │
└────────┬────────────────────────┘
         │
         │ replayed with each heuristic
         ▼
┌─────────────────────────────────┐
│  Simulator (Week 1)             │
│  for gpu in heuristic_order:    │
│    ready = compute[gpu]         │
│    start = max(channel, ready)  │
│    idle += max(0, channel-ready)│
│    channel = start + comm[gpu]  │
└────────┬────────────────────────┘
         │
         │ accumulate metrics
         ▼
┌─────────────────────────────────┐
│  Results                        │
│  {                              │
│    "heuristic": "greedy",       │
│    "avg_iteration_time_ms": ...,│
│    "avg_idle_time_ms": ...,     │
│    "avg_utilization": ...,      │
│    "iterations": [...]          │
│  }                              │
└────────┬────────────────────────┘
         │
         │ visualize
         ▼
┌─────────────────────────────────┐
│  Plots (PNG)                    │
│  - Side-by-side bar charts      │
│  - Color-coded heuristics       │
│  - Scenario A vs Scenario B     │
└─────────────────────────────────┘
```

## Documentation Hierarchy

```
README.md (Main Entry Point)
    ├── Project overview
    ├── Week 1 summary
    ├── Week 2 summary
    ├── Week 3 summary (dual-scenario)
    ├── Repo layout
    └── Quick start guide

WEEK3_ANALYSIS.md (Technical Deep Dive)
    ├── Methodology (dual scenarios)
    ├── Full results tables
    ├── Why greedy wins analysis
    ├── Crux paper's different model
    ├── Limitations & future work
    └── Reproducibility instructions

PROJECT_SUMMARY.md (Complete Overview)
    ├── Week-by-week summary
    ├── Final results comparison
    ├── Repository structure
    ├── Key insights & lessons
    ├── Academic contributions
    └── Citations

week3.txt (Original Narrative)
    ├── Initial single-scenario approach
    ├── Detailed implementation notes
    └── Kept for historical reference

CHECKLIST.md (Completion Status)
    ├── Core deliverables
    ├── Technical requirements
    ├── Results validation
    ├── User experience
    └── Success criteria
```

## Key Functions in run_week3.py

```python
# Scenario A: Real traces
find_latest_week2_run()          # Locate Week 2 output
load_ddp_traces()                # Read per-rank JSON files
extract_per_iteration_timings()  # Convert to compute/comm arrays

# Scenario B: Synthetic
generate_heavy_workload_traces() # Generate comm-bound workload
                                 # (20-40ms compute, 80-120ms comm)

# Core simulation (used for BOTH scenarios)
replay_with_heuristic()          # Replay traces through simulator
                                 # - Ask heuristic for order
                                 # - Simulate channel contention
                                 # - Track idle time
                                 # - Return SimulationResult

# Visualization
generate_dual_scenario_plots()   # Create 6 side-by-side plots
                                 # - Scenario A (left)
                                 # - Scenario B (right)
                                 # - Color-coded heuristics + demo overlays

# Orchestration
main()                           # Run both scenarios
                                 # Generate all plots
                                 # Print summary tables
```

## Output Structure

```
logs/week3_run_20251201-100117/
    ├── run.log                          # Full execution log
    ├── week3_summary.json               # Structured results
    └── plots/
         ├── 01_dual_scenario_iteration_time.png
         ├── 02_dual_scenario_idle_time.png
         ├── 03_winner_comparison_chart.png
         ├── 04_improvement_over_baseline.png
         ├── 05_crux_wins_heavy_overlap.png
         └── 06_critical_path_vs_idle_heavy.png

logs/latest_week3_run.json       # Pointer to most recent run
```

---

*This diagram shows how all components connect and data flows through the system.*
