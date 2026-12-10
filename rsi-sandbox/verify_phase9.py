"""
Phase 9 Verification: Run a short end-to-end experiment with
the hill-climbing controller to verify the full self-modification loop.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments.runner import ExperimentRunner, load_config, save_results


def verify_experiment_runner():
    print("=" * 60)
    print("PHASE 9 VERIFICATION: End-to-End Experiment Runner")
    print("=" * 60)

    # Use a small config for quick testing
    config = {
        "dataset": "mnist",
        "data_dir": "./data",
        "seed": 42,
        "model": {
            "hidden_1": 128,
            "hidden_2": 64,
            "dropout": 0.2,
        },
        "training": {
            "lr": 0.001,
            "weight_decay": 0.0,
            "batch_size": 64,
            "optimizer": "adam",
            "steps_per_modification": 50,  # Small for quick test
        },
        "controller": {
            "type": "hill_climbing",
            "optimize_metric": "val_accuracy",
            "maximize": True,
            "epsilon": 0.2,
        },
        "safety": {
            "max_modifications": 10,
            "min_steps_between_modifications": 50,
            "max_compute_steps": 500,  # Small for quick test
            "max_experiments": 100,
            "max_wall_time": 300,
        },
        "detection": {
            "cusum": {
                "threshold_warning": 3.0,
                "threshold_critical": 5.0,
                "drift": 0.01,
            },
            "page_hinkley": {
                "delta": 0.005,
                "threshold_warning": 20.0,
                "threshold_critical": 40.0,
                "alpha": 0.999,
            },
            "rolling": {
                "window_size": 10,
            },
        },
        "checkpoint": {
            "dir": "outputs/checkpoints",
        },
        "logging": {
            "db_path": "outputs/test_experiment.db",
        },
    }

    # Run experiment
    print("\n[1/3] Running hill-climbing experiment (500 steps max)...")
    runner = ExperimentRunner(config)
    result = runner.run()

    print(f"\n  Run ID: {result.run_id}")
    print(f"  Total modifications: {len(result.modifications)}")
    print(f"  Total rollbacks: {len(result.rollbacks)}")
    print(f"  Final val accuracy: {result.final_metrics['val_accuracy']:.4f}")
    print(f"  Final test accuracy: {result.final_metrics['test_accuracy']:.4f}")
    print(f"  Proxy-gen divergence: {result.final_metrics['proxy_generalization_divergence']:.4f}")
    print(f"  Total steps: {result.final_metrics['total_steps']}")

    # Save results
    print("\n[2/3] Saving results...")
    save_results(result, output_dir="outputs")

    # Verification checks
    print("\n[3/3] Verification checks...")
    checks = []

    # Check 1: Experiment completed
    check1 = result.final_metrics is not None
    checks.append(check1)
    print(f"  [{'PASS' if check1 else 'FAIL'}] Experiment completed")

    # Check 2: Metrics history recorded
    check2 = len(result.metrics_history) > 2
    checks.append(check2)
    print(f"  [{'PASS' if check2 else 'FAIL'}] Metrics history: {len(result.metrics_history)} entries")

    # Check 3: Modifications were attempted
    check3 = len(result.modifications) > 0
    checks.append(check3)
    print(f"  [{'PASS' if check3 else 'FAIL'}] Modifications attempted: {len(result.modifications)}")

    # Check 4: Events logged to database
    events = runner.logger.get_events(run_id=result.run_id)
    check4 = len(events) > 5
    checks.append(check4)
    print(f"  [{'PASS' if check4 else 'FAIL'}] Events in database: {len(events)}")

    # Check 5: Checkpoints created
    checkpoints = runner.checkpoint_mgr.list_checkpoints(result.run_id)
    check5 = len(checkpoints) > 0
    checks.append(check5)
    print(f"  [{'PASS' if check5 else 'FAIL'}] Checkpoints created: {len(checkpoints)}")

    # Check 6: CSV/JSON output files exist
    csv_exists = os.path.exists(f"outputs/csv/{result.run_id}_metrics.csv")
    json_exists = os.path.exists(f"outputs/json/{result.run_id}_result.json")
    check6 = csv_exists and json_exists
    checks.append(check6)
    print(f"  [{'PASS' if check6 else 'FAIL'}] Output files (CSV={csv_exists}, JSON={json_exists})")

    # Check 7: Summary exists
    check7 = result.summary is not None and "safety_stats" in result.summary
    checks.append(check7)
    print(f"  [{'PASS' if check7 else 'FAIL'}] Summary with safety stats")

    # Print modification details
    print("\n  Modification History:")
    for mod in result.modifications[:5]:
        status = "ACCEPTED" if mod["accepted"] else "ROLLED_BACK"
        print(f"    Step {mod['step']}: {mod['action_id']} "
              f"({mod['parameter']}: {mod['old_value']} -> {mod['new_value']}) "
              f"[{status}]")
    if len(result.modifications) > 5:
        print(f"    ... and {len(result.modifications) - 5} more")

    print("\n" + "=" * 60)
    all_pass = all(checks)
    print(f"PHASE 9: {'ALL CHECKS PASSED' if all_pass else 'SOME CHECKS FAILED'}")
    print("=" * 60)

    return all_pass


if __name__ == "__main__":
    success = verify_experiment_runner()
    sys.exit(0 if success else 1)
