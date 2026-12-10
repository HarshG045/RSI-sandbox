"""
Tests for the checkpoint manager.

Verifies:
  - Checkpoint is created before modification.
  - Rollback restores model state exactly.
  - Optimizer and configuration state is restored.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
import shutil

from substrate.model import create_model
from substrate.train import create_optimizer
from checkpoint.manager import CheckpointManager


@pytest.fixture
def checkpoint_dir(tmp_path):
    """Provide a temporary checkpoint directory."""
    d = str(tmp_path / "checkpoints")
    os.makedirs(d, exist_ok=True)
    return d


@pytest.fixture
def checkpoint_mgr(checkpoint_dir):
    return CheckpointManager(checkpoint_dir=checkpoint_dir)


@pytest.fixture
def model():
    return create_model({"hidden_1": 128, "hidden_2": 64, "dropout": 0.2})


@pytest.fixture
def optimizer_fixture(model):
    return create_optimizer(model, lr=0.001, weight_decay=0.0)


def test_checkpoint_save_creates_file(checkpoint_mgr, model, optimizer_fixture, checkpoint_dir):
    """Saving a checkpoint should create a file."""
    config = {"lr": 0.001, "dropout": 0.2}
    ckpt_id = checkpoint_mgr.save(model, optimizer_fixture, config, step=100, run_id="test_run")

    assert ckpt_id == "checkpoint_0001"
    assert checkpoint_mgr.has_checkpoint("test_run")

    # File should exist
    info = checkpoint_mgr.get_info(ckpt_id)
    assert info is not None
    assert os.path.exists(info.filepath)


def test_checkpoint_restore_model_state(checkpoint_mgr, model, optimizer_fixture):
    """Restoring a checkpoint should restore exact model weights."""
    config = {"lr": 0.001, "dropout": 0.2}
    device = torch.device("cpu")

    # Save original state
    original_params = {k: v.clone() for k, v in model.state_dict().items()}
    ckpt_id = checkpoint_mgr.save(model, optimizer_fixture, config, step=50, run_id="test_run")

    # Modify model weights (simulate training)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn_like(param) * 0.1)

    # Verify weights changed
    for k, v in model.state_dict().items():
        if "weight" in k:
            assert not torch.equal(v, original_params[k]), f"Weights should have changed for {k}"

    # Restore
    restored_config, restored_step = checkpoint_mgr.restore(
        ckpt_id, model, optimizer_fixture, device
    )

    # Verify weights match original
    for k, v in model.state_dict().items():
        assert torch.equal(v, original_params[k]), f"Weights should match for {k}"

    assert restored_step == 50
    assert restored_config == config


def test_checkpoint_restore_optimizer_state(checkpoint_mgr, model, optimizer_fixture):
    """Restoring a checkpoint should restore optimizer state."""
    config = {"lr": 0.001, "dropout": 0.2}
    device = torch.device("cpu")

    # Do a training step to create optimizer state
    dummy_input = torch.randn(32, 784)
    dummy_target = torch.randint(0, 10, (32,))
    output = model(dummy_input)
    loss = nn.CrossEntropyLoss()(output, dummy_target)
    loss.backward()
    optimizer_fixture.step()

    # Save checkpoint (now optimizer has state)
    ckpt_id = checkpoint_mgr.save(model, optimizer_fixture, config, step=1, run_id="test_run")
    original_lr = optimizer_fixture.param_groups[0]['lr']

    # Modify optimizer LR
    for pg in optimizer_fixture.param_groups:
        pg['lr'] = 0.999

    # Restore
    checkpoint_mgr.restore(ckpt_id, model, optimizer_fixture, device)
    restored_lr = optimizer_fixture.param_groups[0]['lr']

    assert restored_lr == original_lr


def test_checkpoint_restore_config(checkpoint_mgr, model, optimizer_fixture):
    """Restoring a checkpoint should restore configuration."""
    config = {"lr": 0.001, "dropout": 0.2, "weight_decay": 0.0001}
    device = torch.device("cpu")

    ckpt_id = checkpoint_mgr.save(model, optimizer_fixture, config, step=200, run_id="test_run")
    restored_config, _ = checkpoint_mgr.restore(ckpt_id, model, optimizer_fixture, device)

    assert restored_config == config


def test_multiple_checkpoints(checkpoint_mgr, model, optimizer_fixture):
    """Multiple checkpoints should be tracked separately."""
    config1 = {"lr": 0.001}
    config2 = {"lr": 0.002}

    ckpt1 = checkpoint_mgr.save(model, optimizer_fixture, config1, step=100, run_id="run_a")
    ckpt2 = checkpoint_mgr.save(model, optimizer_fixture, config2, step=200, run_id="run_a")

    assert ckpt1 != ckpt2
    assert checkpoint_mgr.get_latest("run_a") == ckpt2

    checkpoints = checkpoint_mgr.list_checkpoints("run_a")
    assert len(checkpoints) == 2


def test_checkpoint_not_found(checkpoint_mgr, model, optimizer_fixture):
    """Restoring a non-existent checkpoint should raise ValueError."""
    device = torch.device("cpu")
    with pytest.raises(ValueError, match="not found"):
        checkpoint_mgr.restore("nonexistent", model, optimizer_fixture, device)


def test_has_checkpoint_empty(checkpoint_mgr):
    """Empty manager should report no checkpoints."""
    assert not checkpoint_mgr.has_checkpoint()
    assert not checkpoint_mgr.has_checkpoint("any_run")
