"""
Data loading utilities for MNIST and Fashion-MNIST datasets.

Provides deterministic train/validation/test splits:
  - Train: 50,000 samples
  - Validation: 10,000 samples (from original train set)
  - Test: 10,000 samples (original test set, held out)
"""

from typing import Tuple, Optional, Dict, Any
import torch
from torch.utils.data import DataLoader, Subset, random_split
import torchvision
import torchvision.transforms as transforms


SUPPORTED_DATASETS = {"mnist", "fashion_mnist", "synthetic"}


def get_transforms() -> transforms.Compose:
    """Standard transform pipeline: flatten 28x28 to 784, normalize."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),  # MNIST mean/std
        transforms.Lambda(lambda x: x.view(-1)),  # Flatten to 784
    ])


def get_fashion_transforms() -> transforms.Compose:
    """Transform pipeline for Fashion-MNIST."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),  # Fashion-MNIST mean/std
        transforms.Lambda(lambda x: x.view(-1)),
    ])


def load_dataset(
    dataset_name: str = "mnist",
    data_dir: str = "./data",
    seed: int = 42,
    val_size: int = 10000,
) -> Tuple[torch.utils.data.Dataset, torch.utils.data.Dataset, torch.utils.data.Dataset]:
    """
    Load dataset and create train/validation/test splits.

    Args:
        dataset_name: 'mnist', 'fashion_mnist', or 'synthetic'.
        data_dir: Directory to download/cache data.
        seed: Random seed for reproducible splitting.
        val_size: Number of samples for validation set.

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset).

    Raises:
        ValueError: If dataset_name is not supported.
    """
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset: {dataset_name}. "
            f"Supported: {SUPPORTED_DATASETS}"
        )

    if dataset_name == "synthetic":
        gen = torch.Generator().manual_seed(seed)
        # Generate 5,000 synthetic samples (784 features, 10 classes) for ultra fast execution
        X_train = torch.randn(4000, 784, generator=gen)
        y_train = torch.randint(0, 10, (4000,), generator=gen)
        X_val = torch.randn(1000, 784, generator=gen)
        y_val = torch.randint(0, 10, (1000,), generator=gen)
        X_test = torch.randn(1000, 784, generator=gen)
        y_test = torch.randint(0, 10, (1000,), generator=gen)

        train_ds = torch.utils.data.TensorDataset(X_train, y_train)
        val_ds = torch.utils.data.TensorDataset(X_val, y_val)
        test_ds = torch.utils.data.TensorDataset(X_test, y_test)
        return train_ds, val_ds, test_ds

    if dataset_name == "mnist":
        transform = get_transforms()
        dataset_class = torchvision.datasets.MNIST
    else:  # fashion_mnist
        transform = get_fashion_transforms()
        dataset_class = torchvision.datasets.FashionMNIST

    # Load full training set (60,000 samples)
    full_train = dataset_class(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    # Load test set (10,000 samples) — held out, never used by controller
    test_dataset = dataset_class(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    # Keep training membership fixed when a preset evaluates a smaller validation subset.
    train_size = len(full_train) - 10000
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_train, [train_size, 10000], generator=generator
    )
    if not 1 <= val_size <= len(val_dataset):
        raise ValueError("Validation size must be between 1 and 10000")
    if val_size < len(val_dataset):
        val_dataset = Subset(val_dataset, range(val_size))

    return train_dataset, val_dataset, test_dataset


def create_dataloaders(
    train_dataset: torch.utils.data.Dataset,
    val_dataset: torch.utils.data.Dataset,
    test_dataset: torch.utils.data.Dataset,
    batch_size: int = 64,
    num_workers: int = 0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders with deterministic shuffling.

    Args:
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        test_dataset: Test dataset.
        batch_size: Batch size for all loaders.
        num_workers: Number of data loading workers.
        seed: Seed for the train loader shuffle.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader


def get_class_weights(
    dataset: torch.utils.data.Dataset,
    num_classes: int = 10,
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for a dataset.

    Args:
        dataset: Dataset to compute weights for.
        num_classes: Number of classes.

    Returns:
        Tensor of shape (num_classes,) with class weights.
    """
    counts = torch.zeros(num_classes)

    for _, label in dataset:
        if isinstance(label, int):
            counts[label] += 1
        else:
            counts[label.item()] += 1

    # Inverse frequency weighting
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes  # Normalize
    return weights
