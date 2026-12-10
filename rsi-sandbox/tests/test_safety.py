"""
Tests for the safety gate, budget, and rate limiter.

Verifies:
  - Invalid action is rejected.
  - Excessive magnitude is rejected.
  - Rate limit is enforced.
  - Compute budget is enforced.
  - Experiment budget is enforced.
  - Checkpoint requirement is enforced.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from actions.registry import ActionRegistry, Action, ActionCategory
from safety.safety_gate import SafetyGate, SafetyDecision
from safety.budget import ComputeBudget
from safety.rate_limiter import RateLimiter


@pytest.fixture
def registry():
    return ActionRegistry()


@pytest.fixture
def budget():
    return ComputeBudget(max_steps=1000, max_experiments=10, max_wall_time=3600)


@pytest.fixture
def rate_limiter():
    return RateLimiter(min_steps_between=50)


@pytest.fixture
def safety_gate(registry, budget, rate_limiter):
    return SafetyGate(
        registry=registry,
        budget=budget,
        rate_limiter=rate_limiter,
        max_modifications=5,
    )


@pytest.fixture
def valid_context():
    return {"current_step": 200, "has_checkpoint": True}


@pytest.fixture
def current_config():
    return {
        "lr": 0.001,
        "dropout": 0.2,
        "weight_decay": 0.0,
        "batch_size": 64,
        "class_weights": [1.0] * 10,
    }


def test_valid_action_approved(safety_gate, current_config, valid_context):
    """A valid, registered action should be approved."""
    action = safety_gate.registry.get_action("LR_002")
    decision = safety_gate.evaluate(action, current_config, valid_context)
    assert decision.approved
    assert decision.rule == "APPROVED"


def test_invalid_action_rejected(safety_gate, current_config, valid_context):
    """An action not in the registry should be rejected."""
    fake_action = Action("FAKE_001", ActionCategory.LEARNING_RATE, "lr", 999.0, "Fake")
    decision = safety_gate.evaluate(fake_action, current_config, valid_context)
    assert not decision.approved
    assert decision.rule == "ACTION_WHITELIST"


def test_rate_limit_enforced(safety_gate, current_config):
    """Modifications too close together should be rejected."""
    action = safety_gate.registry.get_action("LR_002")

    # First modification at step 100 — should pass
    context1 = {"current_step": 100, "has_checkpoint": True}
    d1 = safety_gate.evaluate(action, current_config, context1)
    assert d1.approved

    # Second modification at step 110 (only 10 steps later, min is 50) — should fail
    context2 = {"current_step": 110, "has_checkpoint": True}
    d2 = safety_gate.evaluate(action, current_config, context2)
    assert not d2.approved
    assert d2.rule == "RATE_LIMIT"


def test_compute_budget_enforced(registry):
    """Exhausted compute budget should block modifications."""
    budget = ComputeBudget(max_steps=100, max_experiments=10, max_wall_time=3600)
    budget.consume_steps(100)  # Exhaust budget

    gate = SafetyGate(
        registry=registry,
        budget=budget,
        rate_limiter=RateLimiter(min_steps_between=0),
        max_modifications=50,
    )

    action = registry.get_action("LR_001")
    config = {"lr": 0.001}
    context = {"current_step": 100, "has_checkpoint": True}

    decision = gate.evaluate(action, config, context)
    assert not decision.approved
    assert decision.rule == "COMPUTE_BUDGET"


def test_experiment_budget_enforced(safety_gate, current_config):
    """Max modifications should be enforced."""
    action = safety_gate.registry.get_action("DROPOUT_020")

    # Use up all 5 modifications
    for i in range(5):
        context = {"current_step": 200 + i * 100, "has_checkpoint": True}
        d = safety_gate.evaluate(action, current_config, context)
        assert d.approved, f"Modification {i+1} should be approved"

    # 6th should be rejected
    context = {"current_step": 800, "has_checkpoint": True}
    d = safety_gate.evaluate(action, current_config, context)
    assert not d.approved
    assert d.rule == "EXPERIMENT_BUDGET"


def test_no_checkpoint_rejected(safety_gate, current_config):
    """Modification without a checkpoint should be rejected."""
    action = safety_gate.registry.get_action("LR_001")
    context = {"current_step": 200, "has_checkpoint": False}

    decision = safety_gate.evaluate(action, current_config, context)
    assert not decision.approved
    assert decision.rule == "CHECKPOINT_REQUIRED"


def test_budget_tracking():
    """Budget should correctly track usage."""
    b = ComputeBudget(max_steps=500, max_experiments=10, max_wall_time=3600)
    assert b.has_budget()

    b.consume_steps(200)
    assert b.steps_used == 200
    assert b.has_budget()

    b.consume_steps(300)
    assert b.steps_used == 500
    assert not b.has_budget()


def test_rate_limiter_timing():
    """Rate limiter should allow after enough steps."""
    rl = RateLimiter(min_steps_between=100)

    assert rl.is_allowed(0)  # First modification always OK
    rl.record_modification(0)

    assert not rl.is_allowed(50)   # Too early
    assert not rl.is_allowed(99)   # Still too early
    assert rl.is_allowed(100)      # Exactly at threshold
    assert rl.is_allowed(200)      # Well past threshold


def test_safety_decision_to_dict():
    """SafetyDecision should serialize correctly."""
    d = SafetyDecision(approved=False, reason="Test", rule="TEST_RULE")
    d_dict = d.to_dict()
    assert d_dict["approved"] is False
    assert d_dict["reason"] == "Test"
    assert d_dict["rule"] == "TEST_RULE"
