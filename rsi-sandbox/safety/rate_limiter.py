"""
Modification rate limiter.

Enforces minimum N training steps between consecutive modifications.
Prevents the controller from modifying the system too rapidly.
"""

from typing import Optional


class RateLimiter:
    """
    Enforces a minimum interval between modifications.

    Args:
        min_steps_between: Minimum training steps required between
            consecutive modifications. Configurable.
    """

    def __init__(self, min_steps_between: int = 100):
        self.min_steps_between = min_steps_between
        self._last_modification_step: Optional[int] = None

    def is_allowed(self, current_step: int) -> bool:
        """
        Check if a modification is allowed at the current step.

        Returns True if:
          - No previous modification has been made, OR
          - Enough steps have passed since the last modification.
        """
        if self._last_modification_step is None:
            return True
        return (current_step - self._last_modification_step) >= self.min_steps_between

    def record_modification(self, step: int) -> None:
        """Record that a modification was applied at this step."""
        self._last_modification_step = step

    def steps_until_allowed(self, current_step: int) -> int:
        """Return how many more steps before next modification is allowed."""
        if self._last_modification_step is None:
            return 0
        remaining = self.min_steps_between - (current_step - self._last_modification_step)
        return max(0, remaining)

    def reset(self) -> None:
        """Reset the rate limiter."""
        self._last_modification_step = None

    def __repr__(self) -> str:
        return (
            f"RateLimiter(min_steps={self.min_steps_between}, "
            f"last_mod_step={self._last_modification_step})"
        )
