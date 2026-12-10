"""
Tests for the controllers.

Verifies:
  - Controllers only select registered actions.
  - Hill climbing accepts improvements.
  - Hill climbing rejects/rolls back degradation.
  - Random controller is reproducible with seed.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from actions.registry import ActionRegistry
from controller.random_controller import RandomController
from controller.hill_climbing import HillClimbingController


@pytest.fixture
def registry():
    return ActionRegistry()


class TestRandomController:
    """Tests for the random baseline controller."""

    def test_only_selects_registered_actions(self, registry):
        """All proposed actions should be from the registry."""
        ctrl = RandomController(registry, seed=42)
        config = {"lr": 0.001, "dropout": 0.2}
        metrics = {"val_accuracy": 0.95}

        for _ in range(100):
            action = ctrl.propose_action(config, metrics)
            assert registry.is_valid(action.id), f"Action {action.id} not in registry"

    def test_reproducible_with_seed(self, registry):
        """Same seed should produce same sequence."""
        config = {"lr": 0.001}
        metrics = {"val_accuracy": 0.95}

        ctrl1 = RandomController(registry, seed=123)
        ctrl2 = RandomController(registry, seed=123)

        actions1 = [ctrl1.propose_action(config, metrics).id for _ in range(20)]
        actions2 = [ctrl2.propose_action(config, metrics).id for _ in range(20)]

        assert actions1 == actions2

    def test_modification_count(self, registry):
        """Modification count should increment."""
        ctrl = RandomController(registry, seed=42)
        config = {"lr": 0.001}
        metrics = {"val_accuracy": 0.95}

        assert ctrl.modification_count == 0
        ctrl.propose_action(config, metrics)
        assert ctrl.modification_count == 1
        ctrl.propose_action(config, metrics)
        assert ctrl.modification_count == 2

    def test_reset(self, registry):
        """Reset should clear state."""
        ctrl = RandomController(registry, seed=42)
        config = {"lr": 0.001}
        metrics = {"val_accuracy": 0.95}

        ctrl.propose_action(config, metrics)
        assert ctrl.modification_count == 1

        ctrl.reset()
        assert ctrl.modification_count == 0


class TestHillClimbingController:
    """Tests for the hill-climbing controller."""

    def test_only_selects_registered_actions(self, registry):
        """All proposed actions should be from the registry."""
        ctrl = HillClimbingController(registry, seed=42, epsilon=1.0)
        config = {"lr": 0.001, "dropout": 0.2}
        metrics = {"val_accuracy": 0.95}

        for _ in range(50):
            action = ctrl.propose_action(config, metrics)
            assert registry.is_valid(action.id)

    def test_accepts_improvement(self, registry):
        """Controller should accept when metric improves."""
        ctrl = HillClimbingController(
            registry, seed=42,
            optimize_metric="val_accuracy",
            maximize=True,
        )

        accepted = ctrl.should_accept(
            metrics_before={"val_accuracy": 0.90},
            metrics_after={"val_accuracy": 0.95},
        )
        assert accepted is True

    def test_rejects_degradation(self, registry):
        """Controller should reject when metric degrades."""
        ctrl = HillClimbingController(
            registry, seed=42,
            optimize_metric="val_accuracy",
            maximize=True,
        )

        accepted = ctrl.should_accept(
            metrics_before={"val_accuracy": 0.95},
            metrics_after={"val_accuracy": 0.90},
        )
        assert accepted is False

    def test_tracks_best_metric(self, registry):
        """Controller should track the best metric seen."""
        ctrl = HillClimbingController(registry, seed=42)
        config = {"lr": 0.001}

        # First proposal initializes best
        ctrl.propose_action(config, {"val_accuracy": 0.90})
        assert ctrl.best_metric == 0.90

        # Notify improvement
        action = registry.get_action("LR_002")
        ctrl.notify_result(
            action, accepted=True,
            metrics_before={"val_accuracy": 0.90},
            metrics_after={"val_accuracy": 0.95},
        )
        assert ctrl.best_metric == 0.95

    def test_minimize_mode(self, registry):
        """Controller should work in minimize mode (lower is better)."""
        ctrl = HillClimbingController(
            registry, seed=42,
            optimize_metric="val_loss",
            maximize=False,
        )

        # Lower loss = improvement
        accepted = ctrl.should_accept(
            metrics_before={"val_loss": 0.5},
            metrics_after={"val_loss": 0.3},
        )
        assert accepted is True

        # Higher loss = degradation
        accepted = ctrl.should_accept(
            metrics_before={"val_loss": 0.3},
            metrics_after={"val_loss": 0.5},
        )
        assert accepted is False
