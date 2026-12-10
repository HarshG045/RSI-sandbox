"""
Page-Hinkley sequential change-point detector.

A complementary detector to CUSUM, the Page-Hinkley test
monitors for gradual changes in the mean of a signal.

Reference: Page, E.S. (1954); Hinkley, D.V. (1971).
"""

from typing import Dict, Any, Optional
from detection.cusum import StabilityStatus


class PageHinkleyDetector:
    """
    Page-Hinkley change-point detector.

    Detects changes in the mean of a monitored signal by tracking
    the cumulative deviation from the running mean. Uses a tolerance
    parameter (delta) to reduce sensitivity to small fluctuations.

    Parameters:
        delta: Tolerance parameter. Larger values make the detector
               less sensitive to small changes. Must be > 0.
        threshold_warning: Detection threshold for WARNING state.
        threshold_critical: Detection threshold for CRITICAL state.
        alpha: Forgetting factor for the running mean (0 < alpha <= 1).
               Set to 1.0 for equal weighting of all observations.
    """

    def __init__(
        self,
        delta: float = 0.005,
        threshold_warning: float = 20.0,
        threshold_critical: float = 40.0,
        alpha: float = 0.999,
    ):
        if threshold_warning >= threshold_critical:
            raise ValueError(
                f"Warning threshold ({threshold_warning}) must be less than "
                f"critical threshold ({threshold_critical})"
            )
        if delta <= 0:
            raise ValueError(f"Delta must be positive, got {delta}")

        self.delta = delta
        self.threshold_warning = threshold_warning
        self.threshold_critical = threshold_critical
        self.alpha = alpha

        # Internal state
        self._n = 0
        self._sum = 0.0
        self._mean = 0.0
        self._cumulative = 0.0
        self._min_cumulative = float('inf')
        self._status = StabilityStatus.NORMAL

    def update(self, value: float) -> StabilityStatus:
        """
        Process a new observation and return current stability status.

        The Page-Hinkley test tracks:
          - Running mean of observations
          - Cumulative deviation from the mean (with tolerance delta)
          - Maximum deviation (score = cumulative - min_cumulative)

        Args:
            value: New metric value.

        Returns:
            Current StabilityStatus.
        """
        self._n += 1

        # Update running mean with forgetting factor
        if self._n == 1:
            self._mean = value
        else:
            self._mean = self.alpha * self._mean + (1 - self.alpha) * value

        # Accumulate deviation from mean (minus tolerance)
        # We track DOWNWARD shifts (performance degradation)
        # So we accumulate (mean - value - delta)
        self._cumulative += (self._mean - value - self.delta)

        # Track minimum of cumulative sum
        if self._cumulative < self._min_cumulative:
            self._min_cumulative = self._cumulative

        # Page-Hinkley score: deviation from minimum
        # Large values indicate the signal has shifted down
        score = self._cumulative - self._min_cumulative

        # Determine status
        if score >= self.threshold_critical:
            self._status = StabilityStatus.CRITICAL
        elif score >= self.threshold_warning:
            self._status = StabilityStatus.WARNING
        else:
            self._status = StabilityStatus.NORMAL

        return self._status

    @property
    def score(self) -> float:
        """Current Page-Hinkley score."""
        if self._min_cumulative == float('inf'):
            return 0.0
        return self._cumulative - self._min_cumulative

    @property
    def status(self) -> StabilityStatus:
        """Current stability status."""
        return self._status

    def reset(self) -> None:
        """Reset detector to initial state."""
        self._n = 0
        self._sum = 0.0
        self._mean = 0.0
        self._cumulative = 0.0
        self._min_cumulative = float('inf')
        self._status = StabilityStatus.NORMAL

    def get_state(self) -> Dict[str, Any]:
        """Return detector state for logging."""
        return {
            "detector": "PageHinkley",
            "score": self.score,
            "mean": self._mean,
            "cumulative": self._cumulative,
            "min_cumulative": self._min_cumulative if self._min_cumulative != float('inf') else None,
            "status": self._status.value,
            "observations": self._n,
            "threshold_warning": self.threshold_warning,
            "threshold_critical": self.threshold_critical,
        }
