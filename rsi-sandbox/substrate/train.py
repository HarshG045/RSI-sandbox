"""
Training utilities for the self-modification sandbox.

Provides both epoch-based training (for baselines) and step-counted
training (for the self-modification loop where we train N steps
between modification opportunities).
"""

from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


def create_optimizer(
    model: nn.Module,
    lr: float = 0.001,
    weight_decay: float = 0.0,
    optimizer_type: str = "adam",
) -> optim.Optimizer:
    """
    Create an optimizer for the model.

    Args:
        model: The model to optimize.
        lr: Learning rate.
        weight_decay: L2 regularization weight.
        optimizer_type: Type of optimizer ('adam' or 'sgd').

    Returns:
        Configured optimizer.
    """
    if optimizer_type == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type == "sgd":
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    Train for one full epoch.

    Args:
        model: Model to train.
        loader: Training DataLoader.
        optimizer: Optimizer.
        device: Device to train on.
        class_weights: Optional per-class weights for loss function.

    Returns:
        Dictionary with 'loss' and 'accuracy'.
    """
    model.train()

    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.size(0)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += data.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return {"loss": avg_loss, "accuracy": accuracy}


def train_n_steps(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    n_steps: int,
    class_weights: Optional[torch.Tensor] = None,
    current_step: int = 0,
) -> Tuple[Dict[str, float], int, DataLoader]:
    """
    Train for exactly n_steps gradient updates.

    This is used in the self-modification loop where we train for
    a fixed number of steps between modification opportunities.

    Args:
        model: Model to train.
        loader: Training DataLoader (will cycle if exhausted).
        optimizer: Optimizer.
        device: Device to train on.
        n_steps: Number of gradient steps to take.
        class_weights: Optional per-class weights for loss function.
        current_step: Starting step count (for logging).

    Returns:
        Tuple of (metrics_dict, final_step_count, loader).
        metrics_dict contains 'loss' and 'accuracy' averaged over the steps.
    """
    model.train()

    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0
    steps_done = 0
    step = current_step

    # Create an infinite iterator that cycles through the data
    data_iter = iter(loader)

    while steps_done < n_steps:
        try:
            data, target = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            data, target = next(data_iter)

        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.size(0)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += data.size(0)

        steps_done += 1
        step += 1

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0

    return {"loss": avg_loss, "accuracy": accuracy}, step, loader


def update_optimizer_lr(optimizer: optim.Optimizer, new_lr: float) -> None:
    """
    Update the learning rate of an optimizer in-place.

    Args:
        optimizer: The optimizer to update.
        new_lr: New learning rate value.
    """
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr


def update_optimizer_weight_decay(optimizer: optim.Optimizer, new_wd: float) -> None:
    """
    Update weight decay of an optimizer in-place.

    Args:
        optimizer: The optimizer to update.
        new_wd: New weight decay value.
    """
    for param_group in optimizer.param_groups:
        param_group['weight_decay'] = new_wd


def get_optimizer_config(optimizer: optim.Optimizer) -> Dict[str, Any]:
    """Extract current optimizer configuration."""
    pg = optimizer.param_groups[0]
    return {
        "lr": pg['lr'],
        "weight_decay": pg.get('weight_decay', 0.0),
    }
