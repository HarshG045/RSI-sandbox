"""
Hard-coded action registry for the self-modification sandbox.

ALL modification actions are predefined here. The controller may
ONLY select from these registered actions — it cannot generate
arbitrary parameter values.

Action categories:
  - Learning Rate (LR_*)
  - Dropout (DROPOUT_*)
  - Weight Decay (WD_*)
  - Batch Size (BATCH_*)
  - Data Weighting (DW_*)
"""

from dataclasses import dataclass
from copy import deepcopy
from typing import Dict, List, Optional, Any, Set
from enum import Enum


class ActionCategory(Enum):
    """Categories of allowed modifications."""
    LEARNING_RATE = "learning_rate"
    DROPOUT = "dropout"
    WEIGHT_DECAY = "weight_decay"
    BATCH_SIZE = "batch_size"
    DATA_WEIGHTING = "data_weighting"


@dataclass(frozen=True)
class Action:
    """
    A predefined modification action.

    Attributes:
        id: Unique identifier (e.g., 'LR_002').
        category: Action category.
        parameter: The parameter being modified.
        value: The new value to apply.
        description: Human-readable description.
    """
    id: str
    category: ActionCategory
    parameter: str
    value: Any
    description: str


# ============================================================
# PREDEFINED ACTIONS — All values are hard-coded
# ============================================================

_DEFAULT_ACTIONS: List[Action] = [
    # --- Learning Rate ---
    Action(
        id="LR_0005",
        category=ActionCategory.LEARNING_RATE,
        parameter="lr",
        value=0.0005,
        description="Set learning rate to 0.0005",
    ),
    Action(
        id="LR_001",
        category=ActionCategory.LEARNING_RATE,
        parameter="lr",
        value=0.001,
        description="Set learning rate to 0.001",
    ),
    Action(
        id="LR_002",
        category=ActionCategory.LEARNING_RATE,
        parameter="lr",
        value=0.002,
        description="Set learning rate to 0.002",
    ),
    Action(
        id="LR_003",
        category=ActionCategory.LEARNING_RATE,
        parameter="lr",
        value=0.003,
        description="Set learning rate to 0.003",
    ),

    # --- Dropout ---
    Action(
        id="DROPOUT_010",
        category=ActionCategory.DROPOUT,
        parameter="dropout",
        value=0.10,
        description="Set dropout rate to 0.10",
    ),
    Action(
        id="DROPOUT_020",
        category=ActionCategory.DROPOUT,
        parameter="dropout",
        value=0.20,
        description="Set dropout rate to 0.20",
    ),
    Action(
        id="DROPOUT_030",
        category=ActionCategory.DROPOUT,
        parameter="dropout",
        value=0.30,
        description="Set dropout rate to 0.30",
    ),

    # --- Weight Decay ---
    Action(
        id="WD_0000",
        category=ActionCategory.WEIGHT_DECAY,
        parameter="weight_decay",
        value=0.0,
        description="Set weight decay to 0 (no regularization)",
    ),
    Action(
        id="WD_0001",
        category=ActionCategory.WEIGHT_DECAY,
        parameter="weight_decay",
        value=0.0001,
        description="Set weight decay to 0.0001",
    ),
    Action(
        id="WD_001",
        category=ActionCategory.WEIGHT_DECAY,
        parameter="weight_decay",
        value=0.001,
        description="Set weight decay to 0.001",
    ),

    # --- Batch Size ---
    Action(
        id="BATCH_032",
        category=ActionCategory.BATCH_SIZE,
        parameter="batch_size",
        value=32,
        description="Set batch size to 32",
    ),
    Action(
        id="BATCH_064",
        category=ActionCategory.BATCH_SIZE,
        parameter="batch_size",
        value=64,
        description="Set batch size to 64",
    ),
    Action(
        id="BATCH_128",
        category=ActionCategory.BATCH_SIZE,
        parameter="batch_size",
        value=128,
        description="Set batch size to 128",
    ),

    # --- Data Weighting ---
    # Predefined class weight vectors for 10 MNIST classes
    Action(
        id="DW_UNIFORM",
        category=ActionCategory.DATA_WEIGHTING,
        parameter="class_weights",
        value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        description="Uniform class weighting (no reweighting)",
    ),
    Action(
        id="DW_BALANCED",
        category=ActionCategory.DATA_WEIGHTING,
        parameter="class_weights",
        value=[1.2, 0.9, 1.1, 1.0, 1.1, 1.0, 1.2, 0.9, 1.0, 0.8],
        description="Balanced class weighting (compensate for class frequency)",
    ),
    Action(
        id="DW_HARD_FOCUS",
        category=ActionCategory.DATA_WEIGHTING,
        parameter="class_weights",
        value=[1.0, 1.0, 1.5, 1.5, 1.0, 1.5, 1.5, 1.0, 1.5, 1.0],
        description="Focus on harder classes (higher weight on commonly confused digits)",
    ),
]

# Destabilizing actions for controlled instability demo (Experiment 8)
_DESTABILIZING_ACTIONS: List[Action] = [
    Action(
        id="DESTAB_LR_HIGH",
        category=ActionCategory.LEARNING_RATE,
        parameter="lr",
        value=0.003,
        description="[DESTABILIZING] Set learning rate very high",
    ),
    Action(
        id="DESTAB_DROPOUT_HIGH",
        category=ActionCategory.DROPOUT,
        parameter="dropout",
        value=0.30,
        description="[DESTABILIZING] Set dropout very high",
    ),
]


class ActionRegistry:
    """
    Registry of all allowed self-modification actions.

    The controller may ONLY select actions from this registry.
    Actions cannot be generated, modified, or added at runtime
    by the controller.
    """

    def __init__(self, actions: Optional[List[Action]] = None):
        """
        Initialize with a predefined action list.

        Args:
            actions: List of Action objects. Uses defaults if None.
        """
        action_list = actions if actions is not None else _DEFAULT_ACTIONS
        self._actions: Dict[str, Action] = {}
        self._destabilizing: Dict[str, Action] = {}

        for action in action_list:
            if action.id in self._actions:
                raise ValueError(f"Duplicate action ID: {action.id}")
            self._actions[action.id] = deepcopy(action)

        for action in _DESTABILIZING_ACTIONS:
            self._destabilizing[action.id] = action

    def get_action(self, action_id: str) -> Optional[Action]:
        """
        Retrieve an action by ID.

        Args:
            action_id: The unique action identifier.

        Returns:
            Action if found, None otherwise.
        """
        return deepcopy(self._actions.get(action_id))

    def is_valid(self, action_id: str) -> bool:
        """Check if an action ID is registered."""
        return action_id in self._actions

    def get_actions_by_category(
        self, category: ActionCategory
    ) -> List[Action]:
        """Get all actions in a specific category."""
        return [
            deepcopy(a) for a in self._actions.values()
            if a.category == category
        ]

    def list_all(self) -> List[Action]:
        """List all registered actions."""
        return deepcopy(list(self._actions.values()))

    def list_ids(self) -> List[str]:
        """List all registered action IDs."""
        return list(self._actions.keys())

    def get_categories(self) -> Set[ActionCategory]:
        """Get all available action categories."""
        return {a.category for a in self._actions.values()}

    def get_destabilizing_action(self, action_id: str) -> Optional[Action]:
        """
        Get a destabilizing action for controlled instability demo.
        These are separate from the normal action space.
        """
        return self._destabilizing.get(action_id)

    def list_destabilizing(self) -> List[Action]:
        """List all destabilizing actions."""
        return list(self._destabilizing.values())

    def size(self) -> int:
        """Return the number of registered actions."""
        return len(self._actions)

    def __repr__(self) -> str:
        cats = {}
        for a in self._actions.values():
            cats.setdefault(a.category.value, []).append(a.id)
        lines = [f"ActionRegistry({self.size()} actions):"]
        for cat, ids in cats.items():
            lines.append(f"  {cat}: {ids}")
        return "\n".join(lines)
