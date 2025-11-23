from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # Allow `python run_week1.py` to import the local package without installing it.
    sys.path.insert(0, str(SRC_DIR))

from gpu_scheduler import HEURISTICS, SimulationConfig  # type: ignore  # noqa: E402
from gpu_scheduler.simulator import run_all  # type: ignore  # noqa: E402


def main() -> None:
    """Instantiate the Week 1 configuration, run all heuristics, and print a table."""

    # Uses default values from SimulationConfig; edit config.py to tweak ranges or counts.
    config = SimulationConfig()
    # Execute every heuristic sequentially and collect per-heuristic aggregates.
    results = run_all(config, HEURISTICS)

    print("\nWeek 1 Simulation Summary")
    print("==========================")
    for result in results:
        # Provide a terse CLI view so we can sanity-check improvements quickly.
        print(
            f"{result.heuristic_name:>12} | avg_iter={result.avg_iteration_time_ms:6.1f} ms "
            f"| avg_idle={result.avg_idle_time_ms:6.1f} ms | util={result.avg_utilization:4.2f}"
        )


if __name__ == "__main__":
    main()
