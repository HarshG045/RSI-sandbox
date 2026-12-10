"""
Abstract base class for self-modification controllers.

All controllers must implement this interface. This ensures
pluggability — new controller algorithms can be added without
modifying the experiment runner.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from actions.registry import Action, ActionRegistry


class BaseController(ABC):
    """
    Abstract base controller for the self-modification loop.

    The controller proposes modifications from the predefined action
    registry. It must NOT generate arbitrary parameter values.

    Subclasses must implement:
      - propose_action: Select a modification action.
      - notify_result: Process the outcome of the last action.
    """

    def __init__(
        self,
        registry: ActionRegistry,
        seed: int = 42,
    ):
        """
        Args:
            registry: The action registry to select from.
            seed: Random seed for reproducibility.
        """
        self.registry = registry
        self.seed = seed
        self._modification_count = 0

    @abstractmethod
    def propose_action(
        self,
        current_config: Dict[str, Any],
        metrics: Dict[str, float],
    ) -> Action:
        """
        Propose a modification action.

        Args:
            current_config: Current training configuration
                (lr, dropout, weight_decay, batch_size, class_weights).
            metrics: Current performance metrics
                (val_accuracy, val_loss, etc.).

        Returns:
            An Action from the registry.
        """
        ...

    @abstractmethod
    def notify_result(
        self,
        action: Action,
        accepted: bool,
        metrics_before: Dict[str, float],
        metrics_after: Dict[str, float],
    ) -> None:
        """
        Notify the controller of the outcome of its proposed action.

        Args:
            action: The action that was applied.
            accepted: Whether the modification was accepted (improved).
            metrics_before: Metrics before the modification.
            metrics_after: Metrics after the modification.
        """
        ...

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """
        Return the controller's internal state for logging/checkpointing.

        Returns:
            Dictionary of controller state.
        """
        ...

    def reset(self) -> None:
        """Reset the controller to its initial state."""
        self._modification_count = 0

    @property
    def modification_count(self) -> int:
        """Number of modifications proposed so far."""
        return self._modification_count

    @property
    def name(self) -> str:
        """Human-readable controller name."""
        return self.__class__.__name__
