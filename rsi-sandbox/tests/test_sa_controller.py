"""
Unit tests for SimulatedAnnealingController and SandboxCNN.
"""

import pytest
import torch
from actions.registry import ActionRegistry, ActionCategory
from controller.simulated_annealing import SimulatedAnnealingController
from substrate.cnn_model import SandboxCNN
from substrate.model import create_model


def test_simulated_annealing_init():
    registry = ActionRegistry()
    controller = SimulatedAnnealingController(
        registry=registry,
        seed=42,
        optimize_metric="val_accuracy",
        initial_temperature=0.1,
        cooling_rate=0.9,
    )

    assert controller.name == "SimulatedAnnealingController"
    assert controller.temperature == 0.1
    assert controller.cooling_rate == 0.9
    assert controller.best_metric is None


def test_simulated_annealing_propose_and_accept():
    registry = ActionRegistry()
    controller = SimulatedAnnealingController(
        registry=registry,
        seed=42,
        initial_temperature=0.1,
        cooling_rate=0.9,
    )

    config = {"lr": 0.001, "dropout": 0.2}
    metrics_before = {"val_accuracy": 0.80}

    action = controller.propose_action(config, metrics_before)
    assert action is not None
    assert action.id in [a.id for a in registry.list_all()]

    # Improvement -> should accept deterministically
    metrics_after = {"val_accuracy": 0.85}
    accepted = controller.should_accept(metrics_before, metrics_after)
    assert accepted is True
    assert controller.temperature < 0.1  # Cooled down


def test_simulated_annealing_probabilistic_degradation():
    registry = ActionRegistry()
    controller = SimulatedAnnealingController(
        registry=registry,
        seed=42,
        initial_temperature=0.0001,  # Very low temp -> low acceptance prob
        cooling_rate=0.9,
    )

    config = {"lr": 0.001, "dropout": 0.2}
    metrics_before = {"val_accuracy": 0.90}
    controller.propose_action(config, metrics_before)

    # Big drop with low temperature -> should reject
    metrics_after = {"val_accuracy": 0.50}
    accepted = controller.should_accept(metrics_before, metrics_after)
    assert accepted is False


def test_sandbox_cnn_creation_and_forward():
    model = SandboxCNN(in_channels=1, num_classes=10, out_channels_1=8, out_channels_2=16)
    assert model.param_count() > 0

    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 10)

    # Test flat input (4, 784)
    x_flat = torch.randn(4, 784)
    out_flat = model(x_flat)
    assert out_flat.shape == (4, 10)


def test_create_model_factory_cnn():
    config = {
        "model_type": "cnn",
        "in_channels": 1,
        "out_channels_1": 8,
        "out_channels_2": 16,
        "fc_hidden": 64,
        "dropout": 0.3,
    }
    model = create_model(config)
    assert isinstance(model, SandboxCNN)
    assert model.dropout_rate == 0.3
