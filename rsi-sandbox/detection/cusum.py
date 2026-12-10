"""
CUSUM (Cumulative Sum) sequential change-point detector.

Monitors a performance signal and detects when the signal
has shifted from its expected mean. Used to detect instability
caused by self-modifications.

Reference: Page, E.S. (1954). "Continuous Inspection Schemes."
"""

from enum import Enum
from typing import Dict, Any, Optional


class StabilityStatus(Enum):
    """Stability states for the detection system."""
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class CUSUMDetector:
    """
    CUSUM change-point detector.

    Detects upward and downward shifts in a signal by accumulating
    deviations from a target mean. When the cumulative sum exceeds
    the threshold, a change is detected.

    Parameters:
        threshold_warning: CUSUM value at which WARNING is triggered.
        threshold_critical: CUSUM value at which CRITICAL is triggered.
        drift: The allowable drift (k parameter). Deviations smaller
               than this are not accumulated. This prevents triggering
               on normal noise.
        target: The expected mean of the signal. If None, uses a
                running estimate.
    """

    def __init__(
        self,
        threshold_warning: float = 3.0,
        threshold_critical: float = 5.0,
        drift: float = 0.01,
        target: Optional[float] = None,
    ):
        if threshold_warning >= threshold_critical:
            raise ValueError(
                f"Warning threshold ({threshold_warning}) must be less than "
                f"critical threshold ({threshold_critical})"
            )

        self.threshold_warning = threshold_warning
        self.threshold_critical = threshold_critical
        self.drift = drift
        self._initial_target = target

        # Internal state
        self._target = target
        self._s_pos = 0.0   # Cumulative sum for upward shift
        self._s_neg = 0.0   # Cumulative sum for downward shift
        self._n = 0          # Number of observations
        self._sum = 0.0      # Running sum for target estimation
        self._status = StabilityStatus.NORMAL

    def update(self, value: float) -> StabilityStatus:
        """
        Process a new observation and return current stability status.

        Args:
            value: The new metric value to monitor.

        Returns:
            Current StabilityStatus (NORMAL, WARNING, or CRITICAL).
        """
        self._n += 1
        self._sum += value

        # Estimate target from data if not provided
        if self._target is None:
            if self._n < 3:
                # Not enough data to estimate target
                return StabilityStatus.NORMAL
            self._target = self._sum / self._n

        # CUSUM update
        # We detect performance DEGRADATION (downward shifts)
        # s_pos detects upward shift (unexpected improvement)
        # s_neg detects downward shift (degradation)
        deviation = value - self._target

        self._s_pos = max(0.0, self._s_pos + deviation - self.drift)
        self._s_neg = max(0.0, self._s_neg - deviation - self.drift)

        # The max of both detectors
        cusum_score = max(self._s_pos, self._s_neg)

        # Determine status
        if cusum_score >= self.threshold_critical:
            self._status = StabilityStatus.CRITICAL
        elif cusum_score >= self.threshold_warning:
            self._status = StabilityStatus.WARNING
        else:
            self._status = StabilityStatus.NORMAL

        return self._status

    @property
    def score(self) -> float:
        """Current CUSUM score (max of positive and negative detectors)."""
        return max(self._s_pos, self._s_neg)

    @property
    def status(self) -> StabilityStatus:
        """Current stability status."""
        return self._status

    def reset(self) -> None:
        """Reset detector to initial state."""
        self._target = self._initial_target
        self._s_pos = 0.0
        self._s_neg = 0.0
        self._n = 0
        self._sum = 0.0
        self._status = StabilityStatus.NORMAL

    def get_state(self) -> Dict[str, Any]:
        """Return detector state for logging."""
        return {
            "detector": "CUSUM",
            "score": self.score,
            "s_pos": self._s_pos,
            "s_neg": self._s_neg,
            "target": self._target,
            "status": self._status.value,
            "observations": self._n,
            "threshold_warning": self.threshold_warning,
            "threshold_critical": self.threshold_critical,
        }
