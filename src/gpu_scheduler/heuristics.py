from __future__ import annotations

from typing import Callable, List, Sequence
import random

HeuristicFunc = Callable[
    [int, Sequence[float], Sequence[float], random.Random], List[int]
]
# Signature shared by all heuristics:
#   iteration -> which loop we are in (some heuristics care about it)
#   compute   -> per-GPU compute durations sampled for this iteration
#   communication -> per-GPU communication durations (unused today but provided for extensibility)
#   rng -> deterministic random generator
# Return value is the order in which GPUs should access the communication channel.


def baseline_order(iteration: int, compute: Sequence[float], _: Sequence[float], rng: random.Random) -> List[int]:
    """Always communicate in GPU index order (acts as our FIFO baseline)."""
    return list(range(len(compute)))


def round_robin_order(iteration: int, compute: Sequence[float], _: Sequence[float], rng: random.Random) -> List[int]:
    """Rotate the starting GPU each iteration so everyone gets first dibs eventually."""
    start = iteration % len(compute)
    order = list(range(len(compute)))
    return order[start:] + order[:start]


def greedy_earliest_ready(iteration: int, compute: Sequence[float], _: Sequence[float], rng: random.Random) -> List[int]:
    """Let the GPU with the smallest compute time communicate first (earliest ready wins)."""
    return sorted(range(len(compute)), key=lambda idx: compute[idx])


def crux_like(iteration: int, compute: Sequence[float], _: Sequence[float], rng: random.Random) -> List[int]:
    """Crux-inspired: prioritize longer compute windows so they overlap with upcoming communication."""
    return sorted(range(len(compute)), key=lambda idx: compute[idx], reverse=True)


def random_order(iteration: int, compute: Sequence[float], _: Sequence[float], rng: random.Random) -> List[int]:
    """Shuffle the GPUs each iteration to provide a stochastic baseline."""
    order = list(range(len(compute)))
    rng.shuffle(order)
    return order


# Lookup used by the simulator/CLI when running every heuristic.
HEURISTICS: dict[str, HeuristicFunc] = {
    "baseline": baseline_order,
    "round_robin": round_robin_order,
    "greedy": greedy_earliest_ready,
    "crux_like": crux_like,
    "random": random_order,
}
