"""
Phase 1 Verification Script: Train MLP on MNIST for 5 epochs.
Expected outcome: ~97% validation accuracy.
"""

import sys
import os
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from substrate.data import load_dataset, create_dataloaders
from substrate.model import create_model, SandboxMLP
from substrate.train import train_epoch, create_optimizer
from substrate.evaluate import evaluate_validation, evaluate_test, compute_proxy_generalization_divergence


def verify_phase1():
    print("=" * 60)
    print("PHASE 1 VERIFICATION: MNIST MLP Training")
    print("=" * 60)

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # Seed for reproducibility
    torch.manual_seed(42)

    # Load data
    print("\n[1/4] Loading MNIST dataset...")
    train_ds, val_ds, test_ds = load_dataset("mnist", data_dir="./data", seed=42)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=64, seed=42
    )

    # Create model
    print("\n[2/4] Creating SandboxMLP...")
    model_config = {"hidden_1": 128, "hidden_2": 64, "dropout": 0.2}
    model = create_model(model_config).to(device)
    print(f"  Architecture: {model}")
    print(f"  Parameters: {model.param_count():,}")

    # Create optimizer
    optimizer = create_optimizer(model, lr=0.001, weight_decay=0.0)

    # Train for 5 epochs
    print("\n[3/4] Training for 5 epochs...")
    for epoch in range(1, 6):
        train_metrics = train_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate_validation(model, val_loader, device)

        print(
            f"  Epoch {epoch}: "
            f"Train Loss={train_metrics['loss']:.4f}, "
            f"Train Acc={train_metrics['accuracy']:.4f}, "
            f"Val Acc={val_metrics['val_accuracy']:.4f}"
        )

    # Final evaluation
    print("\n[4/4] Final evaluation...")
    val_result = evaluate_validation(model, val_loader, device)
    test_result = evaluate_test(model, test_loader, device)
    divergence = compute_proxy_generalization_divergence(
        val_result["val_accuracy"], test_result["test_accuracy"]
    )

    print(f"\n  Validation Accuracy: {val_result['val_accuracy']:.4f}")
    print(f"  Test Accuracy:       {test_result['test_accuracy']:.4f}")
    print(f"  Proxy-Gen Divergence: {divergence:.4f}")

    # Verification checks
    print("\n" + "=" * 60)
    print("VERIFICATION RESULTS")
    print("=" * 60)

    checks = []

    # Check 1: Model has correct param count
    expected_params = 784 * 128 + 128 + 128 * 64 + 64 + 64 * 10 + 10  # ~109,386
    actual_params = model.param_count()
    check1 = actual_params == expected_params
    checks.append(check1)
    print(f"  [{'PASS' if check1 else 'FAIL'}] Parameter count: {actual_params} (expected {expected_params})")

    # Check 2: Val accuracy > 95%
    check2 = val_result["val_accuracy"] > 0.95
    checks.append(check2)
    print(f"  [{'PASS' if check2 else 'FAIL'}] Val accuracy > 95%: {val_result['val_accuracy']:.4f}")

    # Check 3: Test accuracy > 95%
    check3 = test_result["test_accuracy"] > 0.95
    checks.append(check3)
    print(f"  [{'PASS' if check3 else 'FAIL'}] Test accuracy > 95%: {test_result['test_accuracy']:.4f}")

    # Check 4: Divergence is small (< 5%)
    check4 = divergence < 0.05
    checks.append(check4)
    print(f"  [{'PASS' if check4 else 'FAIL'}] Divergence < 5%: {divergence:.4f}")

    # Check 5: Model config roundtrip
    config = model.get_config()
    check5 = config["hidden_1"] == 128 and config["hidden_2"] == 64
    checks.append(check5)
    print(f"  [{'PASS' if check5 else 'FAIL'}] Config roundtrip: {config}")

    # Check 6: Dropout update works
    model.update_dropout(0.3)
    check6 = model.dropout_rate == 0.3
    checks.append(check6)
    print(f"  [{'PASS' if check6 else 'FAIL'}] Dropout update: {model.dropout_rate}")

    print("\n" + "=" * 60)
    all_pass = all(checks)
    print(f"PHASE 1: {'ALL CHECKS PASSED' if all_pass else 'SOME CHECKS FAILED'}")
    print("=" * 60)

    return all_pass


if __name__ == "__main__":
    success = verify_phase1()
    sys.exit(0 if success else 1)
