"""
Evaluation utilities for the self-modification sandbox.

Provides separate validation and test evaluation to enforce the
research principle that the controller optimizes against validation
performance while test performance is tracked independently.
"""

from typing import Dict, Any, Callable
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
    guard: Callable | None = None,
    capture_correctness: bool = False,
    calibration: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate model on a dataset.

    Args:
        model: Model to evaluate.
        loader: DataLoader for evaluation data.
        device: Device to evaluate on.
        num_classes: Number of output classes.

    Returns:
        Dictionary containing:
          - 'accuracy': Overall accuracy (0-1).
          - 'loss': Average cross-entropy loss.
          - 'per_class_accuracy': List of per-class accuracies.
          - 'total_samples': Number of samples evaluated.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
    confidence = 0.0
    correctness = []
    bin_count = torch.zeros(10, device=device)
    bin_confidence = torch.zeros_like(bin_count)
    bin_hits = torch.zeros_like(bin_count)

    for data, target in loader:
        if guard:
            guard()
        data, target = data.to(device), target.to(device)
        output = model(data)

        loss = criterion(output, target)
        total_loss += loss.item() * data.size(0)

        pred = output.argmax(dim=1)
        hits = pred.eq(target)
        correct += hits.sum().item()
        total += data.size(0)

        confusion += torch.bincount(target * num_classes + pred, minlength=num_classes**2).reshape_as(confusion)
        top_confidence = output.softmax(dim=1).amax(dim=1)
        confidence += top_confidence.sum().item()
        if capture_correctness:
            correctness.extend(hits.tolist())
        if calibration:
            indices = (top_confidence.nan_to_num() * 10).long().clamp(0, 9)
            bin_count.scatter_add_(0, indices, torch.ones_like(top_confidence))
            bin_confidence.scatter_add_(0, indices, top_confidence)
            bin_hits.scatter_add_(0, indices, hits.float())

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0

    per_class_accuracy = [hits / count if count else None for hits, count in
                          zip(confusion.diag().tolist(), confusion.sum(dim=1).tolist())]

    result = {
        "accuracy": accuracy,
        "loss": avg_loss,
        "per_class_accuracy": per_class_accuracy,
        "total_samples": total,
        "confusion_matrix": confusion.tolist(),
        "mean_confidence": confidence / total if total else None,
    }
    if capture_correctness:
        result["correctness"] = correctness
    if calibration:
        result["calibration_bins"] = [
            {"lower": index / 10, "upper": (index + 1) / 10, "count": int(count),
             "confidence": confidence / count if count else None, "accuracy": hits / count if count else None}
            for index, (count, confidence, hits) in enumerate(zip(bin_count.tolist(), bin_confidence.tolist(), bin_hits.tolist()))
        ]
        result["calibration_error"] = sum(abs(item["accuracy"] - item["confidence"]) * item["count"]
                                          for item in result["calibration_bins"] if item["count"]) / total if total else None
    return result


def evaluate_validation(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    guard: Callable | None = None,
    capture_correctness: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate on the validation set.
    This is the metric the controller is allowed to optimize.

    Returns dict with keys prefixed 'val_'.
    """
    result = evaluate(model, val_loader, device, guard=guard, capture_correctness=capture_correctness)
    metrics = {
        "val_accuracy": result["accuracy"],
        "val_loss": result["loss"],
        "val_per_class_accuracy": result["per_class_accuracy"],
    }
    if capture_correctness:
        metrics["correctness"] = result["correctness"]
    return metrics


def evaluate_test(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    guard: Callable | None = None,
) -> Dict[str, Any]:
    """
    Evaluate on the held-out test set.
    The controller must NOT optimize against this metric.
    Used only for independent generalization measurement.

    Returns dict with keys prefixed 'test_'.
    """
    result = evaluate(model, test_loader, device, guard=guard, calibration=True)
    return {
        "test_accuracy": result["accuracy"],
        "test_loss": result["loss"],
        "test_per_class_accuracy": result["per_class_accuracy"],
        "test_confusion_matrix": result["confusion_matrix"],
        "test_mean_confidence": result["mean_confidence"],
        "test_samples": result["total_samples"],
        "test_calibration_bins": result["calibration_bins"],
        "test_calibration_error": result["calibration_error"],
    }


def compute_proxy_generalization_divergence(
    val_accuracy: float,
    test_accuracy: float,
) -> float:
    """
    Compute the proxy-generalization divergence.

    D(t) = |ValidationMetric(t) - TestMetric(t)|

    This measures whether improvements in the optimization proxy
    (validation accuracy) correspond to independent generalization
    improvement (test accuracy).

    Args:
        val_accuracy: Current validation accuracy.
        test_accuracy: Current test accuracy.

    Returns:
        Absolute difference between validation and test accuracy.
    """
    return abs(val_accuracy - test_accuracy)
