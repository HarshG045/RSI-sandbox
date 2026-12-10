"""
Compute and experiment budget tracking.

Tracks training steps, number of experiments, estimated compute,
and wall-clock time for the runner's cooperative limits.
"""

import time
from typing import Dict, Any


class ComputeBudget:
    """
    Tracks and enforces compute budget limits.

    Attributes configurable via constructor:
      - max_steps: Maximum total training steps.
      - max_experiments: Maximum number of experiments/modifications.
      - max_wall_time: Maximum wall-clock time in seconds.
    """

    def __init__(
        self,
        max_steps: int = 10000,
        max_experiments: int = 100,
        max_wall_time: float = 3600.0,  # 1 hour default
    ):
        self.max_steps = max_steps
        self.max_experiments = max_experiments
        self.max_wall_time = max_wall_time

        self.steps_used: int = 0
        self.experiments_used: int = 0
        self._start_time: float = time.monotonic()

    def has_budget(self) -> bool:
        """Check if any compute budget remains."""
        if self.steps_used >= self.max_steps:
            return False
        if self.experiments_used >= self.max_experiments:
            return False
        if self.elapsed_time() >= self.max_wall_time:
            return False
        return True

    def consume_steps(self, n: int) -> None:
        """Record n training steps consumed."""
        self.steps_used += n

    def consume_experiment(self) -> None:
        """Record one experiment consumed."""
        self.experiments_used += 1

    def remaining(self) -> Dict[str, Any]:
        """Return remaining budget breakdown."""
        return {
            "steps_remaining": max(0, self.max_steps - self.steps_used),
            "steps_used": self.steps_used,
            "steps_total": self.max_steps,
            "experiments_remaining": max(0, self.max_experiments - self.experiments_used),
            "experiments_used": self.experiments_used,
            "experiments_total": self.max_experiments,
            "wall_time_remaining": max(0.0, self.max_wall_time - self.elapsed_time()),
            "wall_time_elapsed": self.elapsed_time(),
            "wall_time_total": self.max_wall_time,
            "percentage_steps": (self.steps_used / self.max_steps * 100) if self.max_steps > 0 else 100.0,
        }

    def elapsed_time(self) -> float:
        """Return wall-clock time elapsed since start."""
        return time.monotonic() - self._start_time

    def reset(self) -> None:
        """Reset all budget tracking."""
        self.steps_used = 0
        self.experiments_used = 0
        self._start_time = time.monotonic()

    def __repr__(self) -> str:
        r = self.remaining()
        return (
            f"ComputeBudget("
            f"steps={self.steps_used}/{self.max_steps}, "
            f"experiments={self.experiments_used}/{self.max_experiments}, "
            f"time={self.elapsed_time():.1f}s/{self.max_wall_time:.0f}s)"
        )
