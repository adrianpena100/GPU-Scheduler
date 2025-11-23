from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass
class SimulationConfig:
    """Configuration for a synthetic communication/computation schedule."""

    # Number of GPUs we pretend to schedule; must be >= 2 so ordering matters.
    num_gpus: int = 4
    # How many iterations to simulate for each heuristic.
    num_iterations: int = 10
    # Range of possible compute times (ms) sampled per GPU each iteration.
    compute_time_ms: Tuple[int, int] = (40, 120)
    # Range of possible communication times (ms) when a GPU owns the channel.
    communication_time_ms: Tuple[int, int] = (20, 60)
    # Random seed so different heuristics get the same synthetic timings.
    seed: int = 42
    # Root folder where timestamped log directories will be created.
    log_root: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "logs"
    )

    def __post_init__(self) -> None:
        # Guardrail: comparisons are meaningless with fewer than two GPUs.
        if self.num_gpus < 2:
            raise ValueError("At least two GPUs are required for scheduling comparisons.")
        # Durations need to be strictly positive to avoid zero/negative samples.
        if self.compute_time_ms[0] <= 0 or self.communication_time_ms[0] <= 0:
            raise ValueError("Durations must be positive.")
        if self.compute_time_ms[0] > self.compute_time_ms[1]:
            raise ValueError("Compute min duration must not exceed max duration.")
        if self.communication_time_ms[0] > self.communication_time_ms[1]:
            raise ValueError("Communication min duration must not exceed max duration.")

    @property
    def log_dir(self) -> Path:
        """Expose the resolved log directory (useful for tests / callers)."""
        return self.log_root
