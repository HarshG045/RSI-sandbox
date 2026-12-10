"""
Simulated Annealing Controller for RSI Sandbox.

Implements a stochastic self-modification controller using a simulated annealing
cooling schedule to escape local optima during self-improvement searches.
"""

import math
import random
from typing import Dict, Any, Optional, List

from actions.registry import Action, ActionRegistry, ActionCategory
from controller.base import BaseController


class SimulatedAnnealingController(BaseController):
    """
    Simulated Annealing controller that accepts metric improvements deterministically
    and degrades probabilistically based on temperature T:
        P(accept) = exp(delta / T)
    where delta = new_metric - current_metric (for maximization).
    """

    def __init__(
        self,
        registry: ActionRegistry,
        seed: int = 42,
        optimize_metric: str = "val_accuracy",
        maximize: bool = True,
        initial_temperature: float = 0.05,
        cooling_rate: float = 0.95,
        min_temperature: float = 0.001,
    ):
        super().__init__(registry, seed)
        self._rng = random.Random(seed)
        self.optimize_metric = optimize_metric
        self.maximize = maximize
        self.initial_temperature = initial_temperature
        self.temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.min_temperature = min_temperature

        self.best_metric: Optional[float] = None
        self.best_config: Optional[Dict[str, Any]] = None
        self._history: List[Dict[str, Any]] = []

    def propose_action(
        self,
        current_config: Dict[str, Any],
        metrics: Dict[str, float],
    ) -> Action:
        """Propose a modification action from registry."""
        current_metric = metrics.get(self.optimize_metric, 0.0)
        if self.best_metric is None:
            self.best_metric = current_metric
            self.best_config = dict(current_config)

        all_actions = self.registry.list_all()
        action = self._rng.choice(all_actions)
        self._modification_count += 1
        return action

    def should_accept(
        self,
        metrics_before: Dict[str, float],
        metrics_after: Dict[str, float],
    ) -> bool:
        """
        Determine acceptance using Boltzmann probability distribution.
        """
        before = metrics_before.get(self.optimize_metric, 0.0)
        after = metrics_after.get(self.optimize_metric, 0.0)

        delta = (after - before) if self.maximize else (before - after)

        if delta > 0:
            accepted = True
        else:
            if self.temperature <= 0:
                prob = 0.0
            else:
                prob = math.exp(delta / self.temperature)
            accepted = self._rng.random() < prob

        # Cool down temperature schedule
        self.temperature = max(self.min_temperature, self.temperature * self.cooling_rate)
        return accepted

    def notify_result(
        self,
        action: Action,
        accepted: bool,
        metrics_before: Dict[str, float],
        metrics_after: Dict[str, float],
    ) -> None:
        """Record result and update best metric if accepted."""
        metric_after = metrics_after.get(self.optimize_metric, 0.0)
        if accepted:
            self.best_metric = metric_after

        self._history.append({
            "action_id": action.id,
            "accepted": accepted,
            "temperature": self.temperature,
            "metric_after": metric_after,
        })

    def get_state(self) -> Dict[str, Any]:
        """Return controller diagnostics."""
        return {
            "name": self.name,
            "seed": self.seed,
            "optimize_metric": self.optimize_metric,
            "maximize": self.maximize,
            "temperature": self.temperature,
            "initial_temperature": self.initial_temperature,
            "cooling_rate": self.cooling_rate,
            "best_metric": self.best_metric,
            "modification_count": self._modification_count,
        }

    def reset(self) -> None:
        """Reset temperature and history."""
        super().reset()
        self._rng = random.Random(self.seed)
        self.temperature = self.initial_temperature
        self.best_metric = None
        self.best_config = None
        self._history.clear()
