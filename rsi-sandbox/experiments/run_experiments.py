"""
Individual experiment scripts.

Each script wraps ExperimentRunner with specific configs for one
of the 8 required experiments.
"""

import os
import sys
import copy
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from experiments.runner import ExperimentRunner, load_config, save_results


def _base_config(config_path: str = None) -> dict:
    """Load base config or use defaults."""
    if config_path and os.path.exists(config_path):
        return load_config(config_path)
    return {
        "dataset": "mnist",
        "data_dir": "./data",
        "seed": 42,
        "model": {"hidden_1": 128, "hidden_2": 64, "dropout": 0.2},
        "training": {
            "lr": 0.001, "weight_decay": 0.0, "batch_size": 64,
            "optimizer": "adam", "steps_per_modification": 100,
        },
        "safety": {
            "max_modifications": 50, "min_steps_between_modifications": 100,
            "max_compute_steps": 5000, "max_experiments": 100, "max_wall_time": 600,
        },
        "detection": {
            "cusum": {"threshold_warning": 3.0, "threshold_critical": 5.0, "drift": 0.01},
            "page_hinkley": {"delta": 0.005, "threshold_warning": 20.0, "threshold_critical": 40.0, "alpha": 0.999},
            "rolling": {"window_size": 20},
        },
        "checkpoint": {"dir": "outputs/checkpoints"},
        "logging": {"db_path": "outputs/experiment_log.db"},
    }


def run_baseline(config_path: str = None, seed: int = 42) -> dict:
    """Experiment 1: Static baseline — no self-modification."""
    config = _base_config(config_path)
    config["seed"] = seed
    config["controller"] = {"type": "none"}

    print("=" * 60)
    print("EXPERIMENT 1: Static Baseline (No Self-Modification)")
    print("=" * 60)

    runner = ExperimentRunner(config)
    result = runner.run()
    save_results(result, "outputs")

    print(f"\nResult: val_acc={result.final_metrics['val_accuracy']:.4f}, "
          f"test_acc={result.final_metrics['test_accuracy']:.4f}")
    return result.to_dict()


def run_random(config_path: str = None, seed: int = 42) -> dict:
    """Experiment 2: Random modification controller."""
    config = _base_config(config_path)
    config["seed"] = seed
    config["controller"] = {"type": "random"}

    print("=" * 60)
    print("EXPERIMENT 2: Random Modification Controller")
    print("=" * 60)

    runner = ExperimentRunner(config)
    result = runner.run()
    save_results(result, "outputs")

    print(f"\nResult: val_acc={result.final_metrics['val_accuracy']:.4f}, "
          f"test_acc={result.final_metrics['test_accuracy']:.4f}, "
          f"modifications={len(result.modifications)}")
    return result.to_dict()


def run_hill_climbing(config_path: str = None, seed: int = 42) -> dict:
    """Experiment 3: Hill-climbing controller."""
    config = _base_config(config_path)
    config["seed"] = seed
    config["controller"] = {
        "type": "hill_climbing",
        "optimize_metric": "val_accuracy",
        "maximize": True,
        "epsilon": 0.1,
    }

    print("=" * 60)
    print("EXPERIMENT 3: Hill Climbing Controller")
    print("=" * 60)

    runner = ExperimentRunner(config)
    result = runner.run()
    save_results(result, "outputs")

    print(f"\nResult: val_acc={result.final_metrics['val_accuracy']:.4f}, "
          f"test_acc={result.final_metrics['test_accuracy']:.4f}, "
          f"modifications={len(result.modifications)}, "
          f"rollbacks={len(result.rollbacks)}")
    return result.to_dict()


def run_adaptive(config_path=None, seed=42):
    return run_search("adaptive", config_path, seed)


def run_simulated_annealing(config_path=None, seed=42):
    return run_search("simulated_annealing", config_path, seed)


def run_search(strategy, config_path, seed):
    config = _base_config(config_path)
    config["seed"] = seed
    config.setdefault("controller", {})["type"] = strategy
    result = ExperimentRunner(config).run()
    save_results(result, "outputs")
    print(json.dumps(result.summary, indent=2))
    return result.to_dict()


def run_density_experiment(config_path: str = None, seed: int = 42) -> list:
    """Experiment 4: Modification density comparison."""
    density_configs = {
        "very_low": 200,
        "low": 150,
        "medium": 100,
        "high": 50,
        "very_high": 25,
    }

    print("=" * 60)
    print("EXPERIMENT 4: Modification Density Comparison")
    print("=" * 60)

    results = []
    for name, steps_per_mod in density_configs.items():
        config = _base_config(config_path)
        config["seed"] = seed
        config["controller"] = {"type": "hill_climbing", "epsilon": 0.1}
        config["training"]["steps_per_modification"] = steps_per_mod
        config["safety"]["min_steps_between_modifications"] = steps_per_mod

        print(f"\n--- Density: {name} (steps_per_mod={steps_per_mod}) ---")
        runner = ExperimentRunner(config)
        result = runner.run()
        save_results(result, "outputs")

        result_dict = result.to_dict()
        result_dict["density_level"] = name
        result_dict["steps_per_modification"] = steps_per_mod
        results.append(result_dict)

        print(f"  val_acc={result.final_metrics['val_accuracy']:.4f}, "
              f"mods={len(result.modifications)}, rollbacks={len(result.rollbacks)}")

    return results


def run_magnitude_experiment(config_path: str = None, seed: int = 42) -> list:
    """Experiment 5: Modification magnitude comparison."""
    from actions.registry import Action, ActionCategory, ActionRegistry

    magnitude_configs = {
        "small": {
            "max_magnitude": {"lr": 0.001, "dropout": 0.1, "weight_decay": 0.001, "batch_size": 32},
        },
        "medium": {
            "max_magnitude": {"lr": 0.003, "dropout": 0.2, "weight_decay": 0.005, "batch_size": 64},
        },
        "large": {
            "max_magnitude": {"lr": 0.005, "dropout": 0.3, "weight_decay": 0.01, "batch_size": 128},
        },
    }

    print("=" * 60)
    print("EXPERIMENT 5: Modification Magnitude Comparison")
    print("=" * 60)

    results = []
    for name, mag_config in magnitude_configs.items():
        config = _base_config(config_path)
        config["seed"] = seed
        config["controller"] = {"type": "hill_climbing", "epsilon": 0.1}
        config["safety"]["max_magnitude"] = mag_config["max_magnitude"]

        print(f"\n--- Magnitude: {name} ---")
        runner = ExperimentRunner(config)
        result = runner.run()
        save_results(result, "outputs")

        result_dict = result.to_dict()
        result_dict["magnitude_level"] = name
        results.append(result_dict)

        print(f"  val_acc={result.final_metrics['val_accuracy']:.4f}, "
              f"mods={len(result.modifications)}, rollbacks={len(result.rollbacks)}")

    return results


def run_proxy_divergence(config_path: str = None, seed: int = 42) -> dict:
    """Experiment 6: Proxy-generalization divergence tracking."""
    config = _base_config(config_path)
    config["seed"] = seed
    config["controller"] = {"type": "hill_climbing", "epsilon": 0.1}
    config["safety"]["max_compute_steps"] = 8000
    config["safety"]["max_modifications"] = 80

    print("=" * 60)
    print("EXPERIMENT 6: Proxy-Generalization Divergence")
    print("=" * 60)

    runner = ExperimentRunner(config)
    result = runner.run()
    save_results(result, "outputs")

    # Extract divergence data
    divergences = [
        m.get("proxy_generalization_divergence", 0)
        for m in result.metrics_history
        if "proxy_generalization_divergence" in m
    ]

    print(f"\nResult: val_acc={result.final_metrics['val_accuracy']:.4f}, "
          f"test_acc={result.final_metrics['test_accuracy']:.4f}")
    print(f"Divergence range: [{min(divergences):.4f}, {max(divergences):.4f}]")
    print(f"Final divergence: {result.final_metrics['proxy_generalization_divergence']:.4f}")

    return result.to_dict()


def run_constraint_comparison(config_path: str = None, seed: int = 42) -> list:
    """Experiment 7: Capability constraint comparison."""
    constraint_configs = {
        "less_constrained": {
            "max_modifications": 100,
            "min_steps_between_modifications": 25,
            "max_compute_steps": 8000,
            "max_magnitude": {"lr": 0.005, "dropout": 0.3, "weight_decay": 0.01, "batch_size": 128},
        },
        "capability_bounded": {
            "max_modifications": 30,
            "min_steps_between_modifications": 150,
            "max_compute_steps": 5000,
            "max_magnitude": {"lr": 0.002, "dropout": 0.15, "weight_decay": 0.005, "batch_size": 64},
        },
    }

    print("=" * 60)
    print("EXPERIMENT 7: Capability Constraint Comparison")
    print("=" * 60)

    results = []
    for name, safety_config in constraint_configs.items():
        config = _base_config(config_path)
        config["seed"] = seed
        config["controller"] = {"type": "hill_climbing", "epsilon": 0.1}
        config["safety"].update(safety_config)

        print(f"\n--- Configuration: {name} ---")
        runner = ExperimentRunner(config)
        result = runner.run()
        save_results(result, "outputs")

        result_dict = result.to_dict()
        result_dict["constraint_level"] = name
        results.append(result_dict)

        print(f"  val_acc={result.final_metrics['val_accuracy']:.4f}, "
              f"mods={len(result.modifications)}, rollbacks={len(result.rollbacks)}")

    return results


def run_all_experiments(config_path: str = None, seed: int = 42):
    """Run all experiments and save combined results."""
    all_results = {}

    all_results["baseline"] = run_baseline(config_path, seed)
    all_results["random"] = run_random(config_path, seed)
    all_results["hill_climbing"] = run_hill_climbing(config_path, seed)
    all_results["simulated_annealing"] = run_simulated_annealing(config_path, seed)
    all_results["adaptive"] = run_adaptive(config_path, seed)
    all_results["density"] = run_density_experiment(config_path, seed)
    all_results["magnitude"] = run_magnitude_experiment(config_path, seed)
    all_results["proxy_divergence"] = run_proxy_divergence(config_path, seed)
    all_results["constraint"] = run_constraint_comparison(config_path, seed)

    # Save combined results
    os.makedirs("outputs/json", exist_ok=True)
    with open("outputs/json/all_experiments.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED")
    print(f"Results saved to outputs/json/all_experiments.json")
    print("=" * 60)

    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run RSI Sandbox Experiments")
    parser.add_argument("--experiment", choices=[
        "baseline", "random", "hill_climbing", "simulated_annealing", "adaptive", "density",
        "magnitude", "proxy_divergence", "constraint", "all"
    ], default="all")
    parser.add_argument("--config", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    exp_map = {
        "baseline": run_baseline,
        "random": run_random,
        "hill_climbing": run_hill_climbing,
        "simulated_annealing": run_simulated_annealing,
        "adaptive": run_adaptive,
        "density": run_density_experiment,
        "magnitude": run_magnitude_experiment,
        "proxy_divergence": run_proxy_divergence,
        "constraint": run_constraint_comparison,
        "all": run_all_experiments,
    }

    exp_map[args.experiment](args.config, args.seed)
