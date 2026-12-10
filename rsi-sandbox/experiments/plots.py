"""
Research plot generation.

Plots recorded validation, final evaluation, modifications, and stability from SQLite.
"""

import os
import sys
import json
from typing import Dict, Any, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from logging_db.event_logger import EventLogger


def _plot_metric(ax, records, key, **style):
    points = [(row["training_step"], row[key]) for row in records
              if row["training_step"] is not None and row.get(key) is not None]
    if points:
        steps, values = zip(*points)
        ax.plot(steps, values, marker="." if len(points) == 1 else None, **style)


def _setup_plot_style():
    """Set a clean, publication-ready plot style."""
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
    })


def plot_performance_curve(
    run_ids: List[str],
    labels: List[str],
    logger: EventLogger,
    output_path: str,
    title: str = "Performance vs Training Step",
):
    """Plot 1: Performance (accuracy) vs training step for multiple runs."""
    _setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for run_id, label in zip(run_ids, labels):
        metrics = logger.get_metrics(run_id)
        if not metrics:
            continue

        _plot_metric(ax1, metrics, "validation_accuracy", label=label, linewidth=1.5)
        _plot_metric(ax2, metrics, "validation_loss", label=label, linewidth=1.5)

    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Validation Accuracy")
    ax1.set_title("Accuracy vs Step")
    ax1.legend()

    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Validation Loss")
    ax2.set_title("Loss vs Step")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_modification_events(
    run_id: str,
    logger: EventLogger,
    output_path: str,
    title: str = "Performance with Modification Events",
):
    """Plot 2: Modification events overlaid on performance curve."""
    _setup_plot_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics = logger.get_metrics(run_id)
    events = logger.get_events(run_id=run_id)

    if not metrics:
        return

    _plot_metric(ax, metrics, "validation_accuracy", color="blue", linewidth=1.5, label="Validation Accuracy")

    # Mark modifications
    mod_steps = [e["training_step"] for e in events
                 if e["event_type"] == "MODIFICATION_APPROVED" and e["training_step"]]
    reject_steps = [e["training_step"] for e in events
                    if e["event_type"] == "MODIFICATION_REJECTED" and e["training_step"]]
    rollback_steps = [e["training_step"] for e in events
                      if e["event_type"] == "ROLLBACK" and e["training_step"]]

    for s in mod_steps:
        ax.axvline(x=s, color='green', alpha=0.3, linestyle='--', linewidth=0.8)
    for s in reject_steps:
        ax.axvline(x=s, color='orange', alpha=0.3, linestyle=':', linewidth=0.8)
    for s in rollback_steps:
        ax.axvline(x=s, color='red', alpha=0.5, linestyle='-', linewidth=1.2)

    # Legend markers
    ax.axvline(x=-1, color='green', alpha=0.3, linestyle='--', label='Modification Accepted')
    ax.axvline(x=-1, color='red', alpha=0.5, linestyle='-', label='Rollback')

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title(title)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_proxy_divergence(
    run_id: str,
    logger: EventLogger,
    output_path: str,
):
    """Plot 5/6: Validation vs test performance and divergence."""
    _setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    metrics = logger.get_metrics(run_id)
    if not metrics:
        return

    _plot_metric(ax1, metrics, "validation_accuracy", label="Validation Accuracy", linewidth=1.5)
    _plot_metric(ax1, metrics, "test_accuracy", label="Held-out Accuracy", linewidth=1.5, linestyle="--")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Validation vs Test Performance")
    ax1.legend()

    # Divergence
    pairs = [{**row, "gap": abs(row["validation_accuracy"] - row["test_accuracy"])} for row in metrics
             if row["validation_accuracy"] is not None and row["test_accuracy"] is not None]
    _plot_metric(ax2, pairs, "gap", color="purple", linewidth=1.5)
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Proxy-Generalization Divergence")
    ax2.set_title("D(t) = |Validation - Test| Accuracy")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_stability_signals(
    run_id: str,
    logger: EventLogger,
    output_path: str,
):
    """Plot 7: CUSUM and Page-Hinkley signals."""
    _setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    stability = logger.get_stability(run_id)
    if not stability:
        return

    detectors = [json.loads(item["extra_data"]) for item in stability
                 if item["event_type"] == "DETECTOR_UPDATE" and item["extra_data"]]
    for ax, key, name, color in ((ax1, "cusum", "CUSUM", "orange"),
                                 (ax2, "page_hinkley", "Page-Hinkley", "teal")):
        _plot_metric(ax, stability, f"{key}_score", color=color, linewidth=1.5)
        ax.set_xlabel("Training Step")
        ax.set_ylabel(f"{name} Score")
        if detectors:
            ax.axhline(detectors[-1][key]["threshold_warning"], color="orange", linestyle="--", label="Warning")
            ax.axhline(detectors[-1][key]["threshold_critical"], color="red", linestyle="--", label="Critical")
            ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def generate_all_plots(
    db_path: str = "outputs/experiment_log.db",
    output_dir: str = "outputs/plots",
):
    """Generate all research plots from the experiment database."""
    os.makedirs(output_dir, exist_ok=True)
    logger = EventLogger(db_path=db_path)
    runs = logger.get_runs()

    if not runs:
        print("No experiment data found in database. Run experiments first.")
        return

    print(f"Found {len(runs)} runs in database.")
    print(f"Generating plots to {output_dir}/\n")

    run_ids = [r["run_id"] for r in runs]
    labels = [r["run_id"][:12] for r in runs]

    # Plot 1: Performance curves comparison
    plot_performance_curve(
        run_ids, labels, logger,
        os.path.join(output_dir, "01_performance_curves.png"),
    )

    # Generate per-run plots for the most recent runs
    for run in runs[:5]:  # Top 5 most recent
        rid = run["run_id"]
        short = rid[:12]

        # Plot 2: Modification events
        plot_modification_events(
            rid, logger,
            os.path.join(output_dir, f"02_modifications_{short}.png"),
        )

        # Plot 5-6: Proxy divergence
        plot_proxy_divergence(
            rid, logger,
            os.path.join(output_dir, f"06_proxy_divergence_{short}.png"),
        )

        # Plot 7: Stability signals
        plot_stability_signals(
            rid, logger,
            os.path.join(output_dir, f"07_stability_{short}.png"),
        )

    print(f"\nAll plots generated in {output_dir}/")


if __name__ == "__main__":
    generate_all_plots()
