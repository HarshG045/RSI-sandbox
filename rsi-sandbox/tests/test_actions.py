"""
Tests for the action registry.

Verifies:
  - All predefined actions are valid.
  - Invalid action IDs are rejected.
  - Category filtering works.
  - Destabilizing actions are separate.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from actions.registry import ActionRegistry, ActionCategory, Action


@pytest.fixture
def registry():
    return ActionRegistry()


def test_registry_has_actions(registry):
    """Registry should have predefined actions."""
    assert registry.size() > 0
    assert registry.size() >= 16  # At least 16 predefined actions


def test_all_actions_valid(registry):
    """All listed actions should be valid."""
    for action_id in registry.list_ids():
        assert registry.is_valid(action_id)
        action = registry.get_action(action_id)
        assert action is not None
        assert action.id == action_id


def test_invalid_action_rejected(registry):
    """Invalid action IDs should return None."""
    assert not registry.is_valid("INVALID_ACTION")
    assert registry.get_action("INVALID_ACTION") is None
    assert not registry.is_valid("")
    assert not registry.is_valid("LR_999")


def test_learning_rate_actions(registry):
    """LR actions should have correct values."""
    lr_actions = registry.get_actions_by_category(ActionCategory.LEARNING_RATE)
    assert len(lr_actions) >= 4  # LR_0005, LR_001, LR_002, LR_003

    lr_values = {a.value for a in lr_actions}
    assert 0.001 in lr_values
    assert 0.002 in lr_values


def test_dropout_actions(registry):
    """Dropout actions should have correct values."""
    dropout_actions = registry.get_actions_by_category(ActionCategory.DROPOUT)
    assert len(dropout_actions) >= 3

    for action in dropout_actions:
        assert 0.0 <= action.value <= 1.0


def test_batch_size_actions(registry):
    """Batch size actions should have valid values."""
    bs_actions = registry.get_actions_by_category(ActionCategory.BATCH_SIZE)
    assert len(bs_actions) >= 3

    bs_values = {a.value for a in bs_actions}
    assert 32 in bs_values
    assert 64 in bs_values
    assert 128 in bs_values


def test_data_weighting_actions(registry):
    """Data weighting actions should have 10-element weight vectors."""
    dw_actions = registry.get_actions_by_category(ActionCategory.DATA_WEIGHTING)
    assert len(dw_actions) >= 3

    for action in dw_actions:
        assert isinstance(action.value, list)
        assert len(action.value) == 10


def test_destabilizing_actions_separate(registry):
    """Destabilizing actions should be separate from normal actions."""
    destab = registry.list_destabilizing()
    assert len(destab) >= 1

    for action in destab:
        # Destabilizing actions should NOT be in the normal registry
        assert not registry.is_valid(action.id)


def test_categories(registry):
    """Registry should have multiple categories."""
    cats = registry.get_categories()
    assert ActionCategory.LEARNING_RATE in cats
    assert ActionCategory.DROPOUT in cats
    assert ActionCategory.WEIGHT_DECAY in cats
    assert ActionCategory.BATCH_SIZE in cats


def test_duplicate_ids_rejected():
    """Duplicate action IDs should raise ValueError."""
    dup_actions = [
        Action("DUP_1", ActionCategory.LEARNING_RATE, "lr", 0.001, "Test"),
        Action("DUP_1", ActionCategory.LEARNING_RATE, "lr", 0.002, "Test"),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        ActionRegistry(actions=dup_actions)
