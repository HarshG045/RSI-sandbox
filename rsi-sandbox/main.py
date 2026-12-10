"""
RSI Sandbox — CLI Entry Point

Usage:
  python main.py train                        # Train baseline model
  python main.py experiment baseline          # Run baseline experiment
  python main.py experiment random            # Run random controller experiment
  python main.py experiment hill_climbing     # Run hill-climbing experiment
  python main.py experiment all               # Run all experiments
  python main.py server                       # Start FastAPI server
  python main.py plots                        # Generate research plots
  python main.py test                         # Run test suite
"""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cmd_train(args):
    """Train the baseline MLP model."""
    import torch
    from substrate.data import load_dataset, create_dataloaders
    from substrate.model import create_model
    from substrate.train import create_optimizer, train_epoch
    from substrate.evaluate import evaluate_validation, evaluate_test

    print("Training baseline MLP on MNIST...")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds = load_dataset("mnist", seed=args.seed)
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=64, seed=args.seed
    )

    model = create_model({"hidden_1": 128, "hidden_2": 64, "dropout": 0.2}).to(device)
    optimizer = create_optimizer(model, lr=0.001)

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate_validation(model, val_loader, device)
        print(f"Epoch {epoch}: train_loss={train_metrics['loss']:.4f}, "
              f"train_acc={train_metrics['accuracy']:.4f}, "
              f"val_acc={val_metrics['val_accuracy']:.4f}")

    test_metrics = evaluate_test(model, test_loader, device)
    print(f"\nFinal test accuracy: {test_metrics['test_accuracy']:.4f}")


def cmd_experiment(args):
    """Run an experiment."""
    import torch

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    from experiments.run_experiments import (
        run_baseline, run_random, run_hill_climbing,
        run_adaptive, run_simulated_annealing,
        run_density_experiment, run_magnitude_experiment,
        run_proxy_divergence, run_constraint_comparison,
        run_all_experiments,
    )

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

    if args.name not in exp_map:
        print(f"Unknown experiment: {args.name}")
        print(f"Available: {list(exp_map.keys())}")
        sys.exit(1)

    exp_map[args.name](args.config, args.seed)


def cmd_server(args):
    """Start the FastAPI server."""
    import uvicorn
    print(f"Starting RSI LAB at http://127.0.0.1:{args.port}")
    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=args.port,
        reload=args.reload,
    )


def cmd_plots(args):
    """Generate research plots."""
    from experiments.plots import generate_all_plots
    generate_all_plots(
        db_path=args.db_path,
        output_dir=args.output_dir,
    )


def cmd_test(args):
    """Run the test suite."""
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="RSI Sandbox — Capability-Bounded Self-Modification Experimental Framework",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # train
    train_parser = subparsers.add_parser("train", help="Train baseline model")
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--seed", type=int, default=42)

    # experiment
    exp_parser = subparsers.add_parser("experiment", help="Run experiments")
    exp_parser.add_argument("name", choices=[
        "baseline", "random", "hill_climbing", "simulated_annealing", "adaptive", "density",
        "magnitude", "proxy_divergence", "constraint", "all",
    ])
    exp_parser.add_argument("--config", default=None, help="Config YAML path")
    exp_parser.add_argument("--seed", type=int, default=42)

    # server
    server_parser = subparsers.add_parser("server", help="Start API server")
    server_parser.add_argument("--port", type=int, default=8000)
    server_parser.add_argument("--reload", action="store_true")

    # plots
    plots_parser = subparsers.add_parser("plots", help="Generate research plots")
    plots_parser.add_argument("--db-path", default="outputs/experiment_log.db")
    plots_parser.add_argument("--output-dir", default="outputs/plots")

    # test
    subparsers.add_parser("test", help="Run test suite")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    cmd_map = {
        "train": cmd_train,
        "experiment": cmd_experiment,
        "server": cmd_server,
        "plots": cmd_plots,
        "test": cmd_test,
    }

    cmd_map[args.command](args)


if __name__ == "__main__":
    main()
