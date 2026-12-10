"""
Rolling statistics tracker.

Maintains a sliding window of observations and computes:
  - Rolling mean
  - Rolling variance / standard deviation
  - Percentage change from previous value
  - Min / Max over the window

Used alongside CUSUM and Page-Hinkley for comprehensive
stability monitoring.
"""

import collections
import math
from typing import Dict, Any, Optional


class RollingStatistics:
    """
    Rolling window statistics tracker.

    Args:
        window_size: Number of recent observations to track.
    """

    def __init__(self, window_size: int = 20):
        if window_size < 2:
            raise ValueError(f"Window size must be >= 2, got {window_size}")

        self.window_size = window_size
        self._window: collections.deque = collections.deque(maxlen=window_size)
        self._previous: Optional[float] = None

    def update(self, value: float) -> None:
        """Add a new observation."""
        self._previous = self._window[-1] if self._window else None
        self._window.append(value)

    @property
    def mean(self) -> float:
        """Current rolling mean."""
        if not self._window:
            return 0.0
        return sum(self._window) / len(self._window)

    @property
    def variance(self) -> float:
        """Current rolling variance (sample variance)."""
        if len(self._window) < 2:
            return 0.0
        m = self.mean
        return sum((x - m) ** 2 for x in self._window) / (len(self._window) - 1)

    @property
    def std(self) -> float:
        """Current rolling standard deviation."""
        return math.sqrt(self.variance)

    @property
    def percentage_change(self) -> Optional[float]:
        """Percentage change from previous value."""
        if self._previous is None or len(self._window) == 0:
            return None
        current = self._window[-1]
        if abs(self._previous) < 1e-10:
            return None
        return (current - self._previous) / abs(self._previous) * 100.0

    @property
    def min_value(self) -> Optional[float]:
        """Minimum value in the window."""
        return min(self._window) if self._window else None

    @property
    def max_value(self) -> Optional[float]:
        """Maximum value in the window."""
        return max(self._window) if self._window else None

    @property
    def count(self) -> int:
        """Number of observations in the window."""
        return len(self._window)

    @property
    def latest(self) -> Optional[float]:
        """Most recent observation."""
        return self._window[-1] if self._window else None

    def get_stats(self) -> Dict[str, Any]:
        """Return all statistics as a dictionary."""
        return {
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "percentage_change": self.percentage_change,
            "min": self.min_value,
            "max": self.max_value,
            "count": self.count,
            "latest": self.latest,
            "window_size": self.window_size,
        }

    def reset(self) -> None:
        """Clear all observations."""
        self._window.clear()
        self._previous = None
