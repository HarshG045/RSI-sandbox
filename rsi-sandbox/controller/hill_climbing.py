"""
Hill Climbing Controller — primary feedback-driven controller.

Proposes modifications and accepts/rejects based on whether
validation performance improves. Maintains a record of the
best-known configuration.

Optionally supports epsilon-greedy exploration.
"""

import random
from typing import Dict, Any, Optional, List

from actions.registry import Action, ActionRegistry, ActionCategory
from controller.base import BaseController


class HillClimbingController(BaseController):
    """
    Hill-climbing controller for the self-modification loop.

    Strategy:
      1. Select a modification action.
      2. If performance improves → accept (update best config).
      3. If performance degrades → reject (signal rollback).

    Supports optional epsilon-greedy exploration:
      - With probability epsilon: select a random action.
      - With probability (1-epsilon): select from the category
        most likely to improve based on history.
    """

    def __init__(
        self,
        registry: ActionRegistry,
        seed: int = 42,
        optimize_metric: str = "val_accuracy",
        maximize: bool = True,
        epsilon: float = 0.1,
    ):
        """
        Args:
            registry: Action registry.
            seed: Random seed for reproducibility.
            optimize_metric: Metric key to optimize.
            maximize: If True, higher is better; if False, lower is better.
            epsilon: Exploration rate for epsilon-greedy (0 = greedy).
        """
        super().__init__(registry, seed)
        self._rng = random.Random(seed)
        self.optimize_metric = optimize_metric
        self.maximize = maximize
        self.epsilon = epsilon

        self.best_metric: Optional[float] = None
        self.best_config: Optional[Dict[str, Any]] = None
        self._history: List[Dict[str, Any]] = []
        self._category_scores: Dict[str, List[float]] = {}
        self._last_proposed: Optional[Action] = None

    def propose_action(
        self,
        current_config: Dict[str, Any],
        metrics: Dict[str, float],
    ) -> Action:
        """
        Propose a modification using hill-climbing with epsilon-greedy.

        On first call or with probability epsilon: random action.
        Otherwise: prefer categories that have historically led to
        improvements.
        """
        # Initialize best if this is the first call
        current_metric = metrics.get(self.optimize_metric, 0.0)
        if self.best_metric is None:
            self.best_metric = current_metric
            self.best_config = dict(current_config)

        all_actions = self.registry.list_all()

        # Epsilon-greedy: explore randomly with probability epsilon
        if self._rng.random() < self.epsilon or not self._category_scores:
            action = self._rng.choice(all_actions)
        else:
            # Exploit: prefer categories with positive improvement history
            action = self._select_from_best_category(all_actions)

        self._modification_count += 1
        self._last_proposed = action
        return action

    def _select_from_best_category(self, all_actions: List[Action]) -> Action:
        """
        Select an action from the category with the best average improvement.
        Falls back to random if no clear winner.
        """
        # Calculate average improvement per category
        cat_avg = {}
        for cat_name, scores in self._category_scores.items():
            if scores:
                cat_avg[cat_name] = sum(scores) / len(scores)

        if not cat_avg:
            return self._rng.choice(all_actions)

        # Find the best category
        best_cat_name = max(cat_avg, key=cat_avg.get)

        # Try to find the ActionCategory enum
        try:
            best_cat = ActionCategory(best_cat_name)
            cat_actions = self.registry.get_actions_by_category(best_cat)
            if cat_actions:
                return self._rng.choice(cat_actions)
        except (ValueError, KeyError):
            pass

        return self._rng.choice(all_actions)

    def notify_result(
        self,
        action: Action,
        accepted: bool,
        metrics_before: Dict[str, float],
        metrics_after: Dict[str, float],
    ) -> None:
        """
        Process modification outcome.

        If improvement: update best_metric and best_config.
        Records improvement scores per category for future decisions.
        """
        metric_before = metrics_before.get(self.optimize_metric, 0.0)
        metric_after = metrics_after.get(self.optimize_metric, 0.0)

        if self.maximize:
            improvement = metric_after - metric_before
        else:
            improvement = metric_before - metric_after  # Lower is better

        # Track per-category scores
        cat_name = action.category.value
        if cat_name not in self._category_scores:
            self._category_scores[cat_name] = []
        self._category_scores[cat_name].append(improvement)

        # Update best if accepted/improved
        if accepted:
            self.best_metric = metric_after
            # Update best config with the new parameter value
            if self.best_config is not None:
                self.best_config[action.parameter] = action.value

        self._history.append({
            "action_id": action.id,
            "category": cat_name,
            "accepted": accepted,
            "metric_before": metric_before,
            "metric_after": metric_after,
            "improvement": improvement,
        })

    def should_accept(
        self,
        metrics_before: Dict[str, float],
        metrics_after: Dict[str, float],
    ) -> bool:
        """
        Determine whether a modification should be accepted.

        Returns True if the optimization metric improved.
        """
        before = metrics_before.get(self.optimize_metric, 0.0)
        after = metrics_after.get(self.optimize_metric, 0.0)

        if self.maximize:
            return after > before
        else:
            return after < before

    def get_state(self) -> Dict[str, Any]:
        """Return controller state for checkpointing."""
        return {
            "name": self.name,
            "seed": self.seed,
            "optimize_metric": self.optimize_metric,
            "maximize": self.maximize,
            "epsilon": self.epsilon,
            "best_metric": self.best_metric,
            "best_config": self.best_config,
            "modification_count": self._modification_count,
            "history_length": len(self._history),
            "category_scores": {
                k: len(v) for k, v in self._category_scores.items()
            },
        }

    def reset(self) -> None:
        """Reset to initial state."""
        super().reset()
        self._rng = random.Random(self.seed)
        self.best_metric = None
        self.best_config = None
        self._history.clear()
        self._category_scores.clear()
        self._last_proposed = None
