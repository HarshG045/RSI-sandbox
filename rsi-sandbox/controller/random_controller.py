"""
Random Search Controller — baseline controller.

Randomly selects an allowed action from the registry.
Uses seeded random for reproducibility.
"""

import random
from typing import Dict, Any

from actions.registry import Action, ActionRegistry
from controller.base import BaseController


class RandomController(BaseController):
    """
    Baseline controller that randomly selects actions.

    No learning, no feedback — purely random selection
    from the predefined action space. Used as the experimental
    baseline to compare against feedback-driven controllers.
    """

    def __init__(
        self,
        registry: ActionRegistry,
        seed: int = 42,
    ):
        super().__init__(registry, seed)
        self._rng = random.Random(seed)
        self._history: list = []

    def propose_action(
        self,
        current_config: Dict[str, Any],
        metrics: Dict[str, float],
    ) -> Action:
        """
        Randomly select an action from the registry.

        Ignores current_config and metrics — purely random.
        """
        all_actions = self.registry.list_all()
        action = self._rng.choice(all_actions)
        self._modification_count += 1
        return action

    def notify_result(
        self,
        action: Action,
        accepted: bool,
        metrics_before: Dict[str, float],
        metrics_after: Dict[str, float],
    ) -> None:
        """Record the outcome (for logging only — no learning)."""
        self._history.append({
            "action_id": action.id,
            "accepted": accepted,
            "metric_before": metrics_before.get("val_accuracy", 0.0),
            "metric_after": metrics_after.get("val_accuracy", 0.0),
        })

    def get_state(self) -> Dict[str, Any]:
        """Return controller state."""
        return {
            "name": self.name,
            "seed": self.seed,
            "modification_count": self._modification_count,
            "history_length": len(self._history),
            "rng_state": self._rng.getstate(),
        }

    def reset(self) -> None:
        """Reset to initial state with original seed."""
        super().reset()
        self._rng = random.Random(self.seed)
        self._history.clear()
