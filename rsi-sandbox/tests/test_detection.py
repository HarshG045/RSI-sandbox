"""
Tests for the stability detection system.

Verifies:
  - CUSUM detects synthetic mean shift.
  - Page-Hinkley detects synthetic change.
  - Normal noise does NOT immediately trigger CRITICAL.
  - Rolling statistics compute correctly.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import random

from detection.cusum import CUSUMDetector, StabilityStatus
from detection.page_hinkley import PageHinkleyDetector
from detection.statistics import RollingStatistics


class TestCUSUM:
    """Tests for the CUSUM change-point detector."""

    def test_normal_signal_stays_normal(self):
        """Stable signal should remain NORMAL."""
        detector = CUSUMDetector(
            threshold_warning=3.0,
            threshold_critical=5.0,
            drift=0.5,
            target=0.95,
        )

        rng = random.Random(42)
        for _ in range(50):
            value = 0.95 + rng.gauss(0, 0.005)
            status = detector.update(value)

        assert status == StabilityStatus.NORMAL

    def test_detects_mean_shift_down(self):
        """Downward shift should trigger WARNING or CRITICAL."""
        detector = CUSUMDetector(
            threshold_warning=2.0,
            threshold_critical=4.0,
            drift=0.01,
            target=0.95,
        )

        # Normal period
        rng = random.Random(42)
        for _ in range(20):
            detector.update(0.95 + rng.gauss(0, 0.005))

        # Shift down
        triggered = False
        for _ in range(30):
            status = detector.update(0.85 + rng.gauss(0, 0.005))
            if status in (StabilityStatus.WARNING, StabilityStatus.CRITICAL):
                triggered = True
                break

        assert triggered, "CUSUM should detect the downward shift"

    def test_score_increases_with_shift(self):
        """CUSUM score should increase during a shift."""
        detector = CUSUMDetector(threshold_warning=10, threshold_critical=20, drift=0.1, target=1.0)

        scores = []
        for i in range(20):
            detector.update(0.8)  # Consistently below target
            scores.append(detector.score)

        # Scores should be increasing
        assert scores[-1] > scores[0]

    def test_reset(self):
        """Reset should clear all state."""
        detector = CUSUMDetector(target=0.95)
        for _ in range(10):
            detector.update(0.85)

        assert detector.score > 0
        detector.reset()
        assert detector.score == 0.0
        assert detector.status == StabilityStatus.NORMAL

    def test_invalid_thresholds(self):
        """Warning >= Critical should raise ValueError."""
        with pytest.raises(ValueError):
            CUSUMDetector(threshold_warning=5.0, threshold_critical=3.0)


class TestPageHinkley:
    """Tests for the Page-Hinkley detector."""

    def test_normal_signal_stays_normal(self):
        """Stable signal should remain NORMAL."""
        detector = PageHinkleyDetector(
            delta=0.005,
            threshold_warning=20.0,
            threshold_critical=40.0,
        )

        rng = random.Random(42)
        for _ in range(50):
            value = 0.95 + rng.gauss(0, 0.005)
            status = detector.update(value)

        assert status == StabilityStatus.NORMAL

    def test_detects_change(self):
        """Significant change should be detected."""
        detector = PageHinkleyDetector(
            delta=0.001,
            threshold_warning=5.0,
            threshold_critical=10.0,
        )

        rng = random.Random(42)
        # Normal period
        for _ in range(30):
            detector.update(0.95 + rng.gauss(0, 0.003))

        # Change point — performance drops
        triggered = False
        for _ in range(50):
            status = detector.update(0.80 + rng.gauss(0, 0.003))
            if status in (StabilityStatus.WARNING, StabilityStatus.CRITICAL):
                triggered = True
                break

        assert triggered, "Page-Hinkley should detect the change"

    def test_reset(self):
        """Reset should clear state."""
        detector = PageHinkleyDetector()
        for _ in range(10):
            detector.update(0.5)
        detector.reset()
        assert detector.score == 0.0
        assert detector.status == StabilityStatus.NORMAL

    def test_invalid_thresholds(self):
        """Warning >= Critical should raise ValueError."""
        with pytest.raises(ValueError):
            PageHinkleyDetector(threshold_warning=50, threshold_critical=10)


class TestRollingStatistics:
    """Tests for rolling statistics tracker."""

    def test_mean(self):
        """Mean should be correct for known values."""
        stats = RollingStatistics(window_size=5)
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        for v in values:
            stats.update(v)
        assert abs(stats.mean - 3.0) < 1e-10

    def test_variance(self):
        """Variance should be correct for known values."""
        stats = RollingStatistics(window_size=5)
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        for v in values:
            stats.update(v)
        # Sample variance of [1,2,3,4,5] = 2.5
        assert abs(stats.variance - 2.5) < 1e-10

    def test_percentage_change(self):
        """Percentage change should be computed from previous value."""
        stats = RollingStatistics(window_size=10)
        stats.update(100.0)
        stats.update(110.0)
        assert abs(stats.percentage_change - 10.0) < 1e-10

    def test_window_overflow(self):
        """Window should drop old values when full."""
        stats = RollingStatistics(window_size=3)
        for v in [1.0, 2.0, 3.0, 100.0]:
            stats.update(v)
        # Window should contain [2.0, 3.0, 100.0]
        assert stats.count == 3
        assert abs(stats.mean - 35.0) < 1e-10

    def test_empty_stats(self):
        """Empty stats should return zeros/None."""
        stats = RollingStatistics(window_size=10)
        assert stats.mean == 0.0
        assert stats.count == 0
        assert stats.percentage_change is None
        assert stats.latest is None

    def test_invalid_window_size(self):
        """Window size < 2 should raise ValueError."""
        with pytest.raises(ValueError):
            RollingStatistics(window_size=1)
