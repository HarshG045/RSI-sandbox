"""Run a matched CPU experiment suite and export the measured comparison."""

import argparse
import json
import os
from pathlib import Path

import torch

from backend.main import ExperimentConfig, group_runs
from experiments.runner import ExperimentRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 271])
    parser.add_argument("--steps", type=int, default=144)
    parser.add_argument("--dataset", choices=["mnist", "fashion_mnist"], default="mnist")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="mlp")
    parser.add_argument("--export", type=Path, default=Path("experiments/cpu_reference.json"))
    args = parser.parse_args()
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    runs = []
    strategies = ("none", "random", "hill_climbing", "simulated_annealing", "adaptive")
    for seed in dict.fromkeys(args.seeds):
        for strategy in strategies:
            cfg = ExperimentConfig(dataset=args.dataset, model_type=args.model, seed=seed,
                                   controller_type=strategy, max_compute_steps=args.steps)
            timeline = []
            runner = ExperimentRunner(cfg.runner_config(), event_callback=timeline.append)
            result = runner.run()
            if result.summary["status"] != "completed":
                raise RuntimeError(f"{runner.run_id}: {result.summary['reason']}")
            summary = result.summary
            print(f"{strategy:20} seed={seed:4} steps={summary['total_steps']:4} "
                  f"held-out={summary['final_test_accuracy']:.4f}", flush=True)
            audit_types = {"EVALUATION", "MODIFICATION_APPROVED", "MODIFICATION_REJECTED",
                           "INSTABILITY_DETECTED", "ROLLBACK"}
            runs.append({"run_id": runner.run_id, "status": summary["status"], "config": cfg.model_dump(),
                         "summary": summary, "events": [event for event in timeline if event["type"] in audit_types]})
    report = group_runs(runs)
    report["recorded"] = True
    report["environment"] = {"torch": str(torch.__version__), "device": "CPU", "threads": torch.get_num_threads()}
    args.export.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.export.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    temporary.replace(args.export)


if __name__ == "__main__":
    main()
