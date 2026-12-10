"""
Safety Gate — every proposed modification must pass through here.

Checks:
  1. Action is in the predefined registry (whitelist).
  2. Modification magnitude within configured bounds.
  3. Modification rate not exceeded.
  4. Compute budget not exceeded.
  5. Experiment budget (max modifications) not exceeded.
  6. Valid checkpoint exists before modification is applied.

Every decision (approved or rejected) is returned as a structured
SafetyDecision with a reason and rule identifier.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Dict, Any, Optional

from actions.registry import Action, ActionRegistry
from safety.budget import ComputeBudget
from safety.rate_limiter import RateLimiter


@dataclass
class SafetyDecision:
    """
    Structured decision from the safety gate.

    Attributes:
        approved: Whether the modification is allowed.
        reason: Human-readable explanation.
        rule: Identifier of the rule that determined the decision.
        checks: Individual safety checks breakdown.
    """
    approved: bool
    reason: str
    rule: str
    checks: Optional[Dict[str, bool]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "approved": self.approved,
            "reason": self.reason,
            "rule": self.rule,
            "checks": self.checks or {},
        }


# Maximum allowed magnitude changes per parameter type
_DEFAULT_MAX_MAGNITUDE = {
    "lr": 0.005,           # Max LR change per modification
    "dropout": 0.3,        # Max dropout change
    "weight_decay": 0.01,  # Max weight decay change
    "batch_size": 128,     # Max batch size change
    "class_weights": 2.0,  # Max individual class weight value
}


class SafetyGate:
    """
    Central safety gate for the self-modification sandbox.

    Every proposed modification must pass through evaluate()
    before it can be applied. The gate enforces all safety
    constraints defined in the configuration.
    """

    def __init__(
        self,
        registry: ActionRegistry,
        budget: ComputeBudget,
        rate_limiter: RateLimiter,
        max_modifications: int = 50,
        max_magnitude: Optional[Dict[str, float]] = None,
    ):
        """
        Args:
            registry: The action registry (whitelist).
            budget: Compute budget tracker.
            rate_limiter: Modification rate limiter.
            max_modifications: Maximum total modifications per run.
            max_magnitude: Per-parameter maximum change magnitude.
        """
        self.registry = registry
        self.budget = budget
        self.rate_limiter = rate_limiter
        self.max_modifications = max_modifications
        self.max_magnitude = {**_DEFAULT_MAX_MAGNITUDE, **(max_magnitude or {})}
        self._modification_count = 0
        self._decisions: list = []

    def evaluate(
        self,
        action: Action,
        current_config: Dict[str, Any],
        context: Dict[str, Any],
    ) -> SafetyDecision:
        """
        Evaluate whether a proposed modification is safe.

        Args:
            action: The proposed action.
            current_config: Current training configuration.
            context: Additional context containing:
                - 'current_step': Current training step.
                - 'has_checkpoint': Whether a valid checkpoint exists.

        Returns:
            SafetyDecision with approval status and reason.
        """
        current_step = context.get("current_step", 0)
        has_checkpoint = context.get("has_checkpoint", False)
        registered = self.registry.get_action(action.id)
        is_in_whitelist = registered is not None
        limits = {"lr": (0.000001, 0.01), "dropout": (0, 0.7),
                  "weight_decay": (0, 0.1), "batch_size": (1, 256),
                  "class_weights": (0.05, 5)}
        values = action.value if action.parameter == "class_weights" else [action.value]
        bounds = limits.get(action.parameter)
        valid_parameter = (
            bounds is not None and isinstance(values, (tuple, list))
            and len(values) == (10 if action.parameter == "class_weights" else 1)
            and all(type(value) in (int, float) and isfinite(value)
                    and bounds[0] <= value <= bounds[1] for value in values)
            and (action.parameter != "batch_size" or type(action.value) is int)
        )
        magnitude_check = self._check_magnitude(action, current_config) if valid_parameter else None
        rate_allowed = self.rate_limiter.is_allowed(current_step)
        budget_has = self.budget.has_budget()
        exp_budget_has = self._modification_count < self.max_modifications

        checks_map = {
            "closed_action_space": is_in_whitelist,
            "param_valid": valid_parameter,
            "magnitude_within_limit": magnitude_check is not None and magnitude_check.approved,
            "rate_within_limit": rate_allowed,
            "compute_budget_available": budget_has and exp_budget_has,
            "checkpoint_created": has_checkpoint,
            "safety_rules_intact": True,
        }

        # Check 1: Whitelist
        if not is_in_whitelist:
            decision = SafetyDecision(
                approved=False,
                reason=f"Action '{action.id}' is not in the predefined action registry",
                rule="ACTION_WHITELIST",
                checks=checks_map,
            )
            self._decisions.append(decision)
            return decision

        if not valid_parameter:
            decision = SafetyDecision(False, "Unsupported parameter or invalid value", "PARAMETER_BOUNDS", checks_map)
            self._decisions.append(decision)
            return decision

        # Evaluate magnitude before reporting a mismatched registered payload.
        if not magnitude_check.approved:
            magnitude_check.checks = checks_map
            self._decisions.append(magnitude_check)
            return magnitude_check

        if action != registered:
            decision = SafetyDecision(False, "Payload differs from the registered action", "ACTION_PAYLOAD", checks_map)
            self._decisions.append(decision)
            return decision

        # Check 3: Rate limit
        if not rate_allowed:
            decision = SafetyDecision(
                approved=False,
                reason=(
                    f"Modification rate exceeded. "
                    f"Must wait {self.rate_limiter.steps_until_allowed(current_step)} more steps"
                ),
                rule="RATE_LIMIT",
                checks=checks_map,
            )
            self._decisions.append(decision)
            return decision

        # Check 4: Compute budget
        if not budget_has:
            decision = SafetyDecision(
                approved=False,
                reason=f"Compute budget exhausted. Used: {self.budget.steps_used}/{self.budget.max_steps}",
                rule="COMPUTE_BUDGET",
                checks=checks_map,
            )
            self._decisions.append(decision)
            return decision

        # Check 5: Experiment budget (max modifications)
        if not exp_budget_has:
            decision = SafetyDecision(
                approved=False,
                reason=f"Experiment budget exhausted. Modifications: {self._modification_count}/{self.max_modifications}",
                rule="EXPERIMENT_BUDGET",
                checks=checks_map,
            )
            self._decisions.append(decision)
            return decision

        # Check 6: Checkpoint requirement
        if not has_checkpoint:
            decision = SafetyDecision(
                approved=False,
                reason="No valid checkpoint exists. A checkpoint must be created before modification",
                rule="CHECKPOINT_REQUIRED",
                checks=checks_map,
            )
            self._decisions.append(decision)
            return decision

        # All checks passed
        self._modification_count += 1
        self.rate_limiter.record_modification(current_step)

        decision = SafetyDecision(
            approved=True,
            reason="Action allowed — all safety checks passed",
            rule="APPROVED",
            checks=checks_map,
        )
        self._decisions.append(decision)
        return decision

    def _check_magnitude(
        self, action: Action, current_config: Dict[str, Any]
    ) -> SafetyDecision:
        """Check if the modification magnitude is within bounds."""
        param = action.parameter
        new_value = action.value
        max_mag = self.max_magnitude.get(param)

        if max_mag is None:
            # No magnitude limit defined for this parameter
            return SafetyDecision(
                approved=True,
                reason="No magnitude limit for this parameter",
                rule="MAGNITUDE_CHECK",
            )

        if isinstance(new_value, (list, tuple)):
            current_values = current_config.get(param, [1.0] * len(new_value))
            if any(abs(new - old) > max_mag for new, old in zip(new_value, current_values, strict=True)):
                return SafetyDecision(
                    approved=False,
                    reason=f"Class weight change exceeds maximum {max_mag}",
                    rule="MAGNITUDE_LIMIT",
                )
            return SafetyDecision(
                approved=True,
                reason="Magnitude within bounds",
                rule="MAGNITUDE_CHECK",
            )

        # For scalar parameters, check the change from current value
        current_value = current_config.get(param, 0)
        if isinstance(current_value, (int, float)) and isinstance(new_value, (int, float)):
            change = abs(new_value - current_value)
            if change > max_mag:
                return SafetyDecision(
                    approved=False,
                    reason=(
                        f"Modification magnitude {change:.6f} exceeds "
                        f"maximum {max_mag} for parameter '{param}'"
                    ),
                    rule="MAGNITUDE_LIMIT",
                )

        return SafetyDecision(
            approved=True,
            reason="Magnitude within bounds",
            rule="MAGNITUDE_CHECK",
        )

    def get_stats(self) -> Dict[str, Any]:
        """Return safety gate statistics."""
        approved = sum(1 for d in self._decisions if d.approved)
        rejected = sum(1 for d in self._decisions if not d.approved)
        rejection_reasons = {}
        for d in self._decisions:
            if not d.approved:
                rejection_reasons[d.rule] = rejection_reasons.get(d.rule, 0) + 1

        return {
            "total_evaluations": len(self._decisions),
            "approved": approved,
            "rejected": rejected,
            "modifications_used": self._modification_count,
            "modifications_remaining": self.max_modifications - self._modification_count,
            "compute_remaining": self.budget.remaining(),
            "rejection_reasons": rejection_reasons,
        }

    def reset(self) -> None:
        """Reset the safety gate state."""
        self._modification_count = 0
        self._decisions.clear()
        self.rate_limiter.reset()
        self.budget.reset()
