"""Serialize controlled research cohorts through the existing training worker."""

import hashlib
import json
import platform
import random
import re
import uuid
from collections import defaultdict
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from threading import Event, Thread
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch

from experiments.runner import ExperimentRunner


ARMS = {
    "static": ("none", "standard"),
    "scheduled": ("none", "scheduled"),
    "shadow": ("none", "shadow"),
    "adaptive": ("adaptive", "standard"),
    "hill_climbing": ("hill_climbing", "standard"),
    "random": ("random", "standard"),
    "simulated_annealing": ("simulated_annealing", "standard"),
}
FAULT_ARMS = {
    "clean": ("clean", 0.0), "labels_10": ("labels", 0.1), "labels_30": ("labels", 0.3),
    "labels_60": ("labels", 0.6), "lr_spike": ("lr", 5.0),
}
DETECTORS = ("direct", "cusum", "page_hinkley", "combined")
STUDY_ID = re.compile(r"study_[a-f0-9]{12}")


def environment_manifest():
    root = Path(__file__).resolve().parents[1]
    files = sorted(path for directory in ("experiments", "controller", "actions", "safety", "detection", "substrate", "checkpoint", "backend")
                   for path in (root / directory).glob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    dependencies = {name: version(name) for name in ("torch", "torchvision", "fastapi", "pydantic")}
    return {"source_sha256": digest.hexdigest(), "dependencies": dependencies, "python": platform.python_version(),
            "platform": platform.platform(), "cpu_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def paired_interval(deltas):
    """Describe between-seed uncertainty with a paired percentile bootstrap."""
    if len(deltas) < 5:
        return None
    rng = random.Random(1729)
    averages = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
    return [averages[49], averages[1949]]


class StudyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["benchmark", "faults"] = "benchmark"
    datasets: list[Literal["mnist", "fashion_mnist"]] = Field(default=["mnist"], min_length=1, max_length=2)
    models: list[Literal["mlp", "cnn"]] = Field(default=["mlp"], min_length=1, max_length=2)
    arms: list[str] = Field(default_factory=list, max_length=7)
    seeds: list[int] = Field(default=[42, 137], min_length=1, max_length=12)
    split_seed: int = Field(1729, ge=0, le=2**31 - 1)
    budget_unit: Literal["steps", "examples", "seconds"] = "steps"
    budget: float = Field(144, gt=0)
    trial_steps: int = Field(16, ge=2, le=128)
    validation_samples: int = Field(1024, ge=64, le=10000)
    confirmation_samples: int = Field(0, ge=0, le=9936)
    fixed_batch: bool = True
    sensitivity: Literal["low", "standard", "high"] = "standard"
    minimum_gain: float = Field(0, ge=0, le=0.25)

    @model_validator(mode="after")
    def supported_design(self):
        supported = ARMS if self.mode == "benchmark" else FAULT_ARMS
        self.arms = self.arms or (["static", "scheduled", "shadow", "adaptive"] if self.mode == "benchmark" else list(FAULT_ARMS))
        if set(self.arms) - supported.keys():
            raise ValueError("Study contains an unsupported arm")
        for values in (self.arms, self.datasets, self.models, self.seeds):
            if len(set(values)) != len(values):
                raise ValueError("Study dimensions must not repeat")
        if any(not 0 <= seed <= 2**31 - 1 for seed in self.seeds):
            raise ValueError("Seeds must be between 0 and 2147483647")
        min_steps = self.trial_steps + 2 if self.mode == "benchmark" else 3 * self.trial_steps + 2
        lower, upper = {"steps": (min_steps, 10000),
                        "examples": (64 * min_steps, 640000),
                        "seconds": (0.25, 90)}[self.budget_unit]
        if not lower <= self.budget <= upper:
            raise ValueError(f"{self.budget_unit} budget must be between {lower} and {upper}")
        if self.budget_unit != "seconds" and not float(self.budget).is_integer():
            raise ValueError("Update and example budgets must be whole numbers")
        if len(self.arms) * len(self.datasets) * len(self.models) * len(self.seeds) > 96:
            raise ValueError("A study can contain at most 96 runs")
        if self.validation_samples + self.confirmation_samples > 10000:
            raise ValueError("Validation and confirmation must fit within the reserved 10,000 examples")
        if self.mode == "faults" and self.confirmation_samples:
            raise ValueError("Confirmation is used for promotion decisions in controller studies")
        return self

    def design(self):
        return [{"dataset": dataset, "model": model, "seed": seed, "arm": arm}
                for dataset in self.datasets for model in self.models for seed in self.seeds for arm in self.arms]


def summarize(rows, mode):
    blocks = defaultdict(list)
    for row in rows:
        blocks[(row["dataset"], row["model"], row["arm"])].append(row)
    baselines = {(row["dataset"], row["model"], row["seed"]): row["summary"]["final_test_accuracy"]
                 for row in rows if row["arm"] == "static" and row["status"] == "completed"}
    result = []
    for (dataset, model, arm), trials in blocks.items():
        done = [item for item in trials if item["status"] == "completed"]
        scores = [item["summary"]["final_test_accuracy"] for item in done]
        deltas = [item["summary"]["final_test_accuracy"] - base for item in done
                  if (base := baselines.get((dataset, model, item["seed"]))) is not None]
        counts = {status: sum(item["status"] == status for item in trials)
                  for status in ("pending", "running", "completed", "early_stop", "cancelled", "terminated", "failed", "interrupted")}
        item = {"dataset": dataset, "model": model, "arm": arm, "planned": len(trials), "counts": counts,
                "accuracy": mean(scores) if scores else None, "accuracy_sd": stdev(scores) if len(scores) > 1 else None,
                "paired_delta": mean(deltas) if deltas else None, "paired_interval": paired_interval(deltas),
                "pairs": len(deltas)}
        for metric in ("retained_examples", "discarded_examples", "examples_seen", "total_steps", "training_seconds"):
            item[metric] = mean([row["summary"][metric] for row in done]) if done else None
        if mode == "faults":
            measurements = [row["summary"]["fault_measurement"] for row in done
                            if "fault_measurement" in row["summary"]]
            eligible = [entry for entry in measurements if entry.get("clean_observations" if arm == "clean" else "fault_observations")]
            item["measured_runs"] = len(eligible)
            item["observations"] = sum(entry["observations"] for entry in eligible)
            item["clean_observations"] = sum(entry["clean_observations"] for entry in eligible)
            item["fault_observations"] = sum(entry["fault_observations"] for entry in eligible)
            item["detectors"] = {}
            for detector in DETECTORS:
                alarms = [entry["first_alarm"][detector] for entry in eligible if detector in entry["first_alarm"]]
                item["detectors"][detector] = {
                    "runs_with_alarm": len(alarms) if arm != "clean" else sum(
                        entry["clean_alarm_counts"].get(detector, 0) > 0 for entry in eligible),
                    "missed_runs": len(eligible) - len(alarms) if arm != "clean" else 0,
                    "false_alarms": sum(entry["clean_alarm_counts"].get(detector, 0) for entry in eligible),
                    "alarm_observations": sum(entry["alarm_counts"].get(detector, 0) for entry in eligible),
                    "delay_steps": mean([alarm["delay_steps"] for alarm in alarms]) if alarms and arm != "clean" else None,
                    "delay_seconds": mean([alarm["delay_seconds"] for alarm in alarms]) if alarms and arm != "clean" else None,
                }
        result.append(item)
    return result


class StudyService:
    def __init__(self, lab, config_factory):
        self.lab = lab
        self.config_factory = config_factory
        self.active = None
        self.cancel_requested = Event()

    def start(self, config):
        with self.lab.lock:
            if self.lab.worker and self.lab.worker.is_alive():
                raise HTTPException(409, "A training worker is already active")
            study_id = "study_" + uuid.uuid4().hex[:12]
            self.lab.append(study_id, "STUDY_CREATED", {"config": config.model_dump(), "design": config.design(),
                                                         "manifest": environment_manifest()})
            self.active = study_id
            self.cancel_requested.clear()
            self.lab.worker = Thread(target=self._run, args=(study_id, config), name=study_id, daemon=True)
            self.lab.worker.start()
        return self.read(study_id)

    def _run(self, study_id, config):
        try:
            for index, cell in enumerate(config.design()):
                with self.lab.lock:
                    if self.cancel_requested.is_set():
                        break
                    arm = cell["arm"]
                    controller, variant = ARMS[arm] if config.mode == "benchmark" else ("none", "stress")
                    profile, severity = FAULT_ARMS[arm] if config.mode == "faults" else (None, 0)
                    experiment = self.config_factory(
                        dataset=cell["dataset"], model_type=cell["model"], seed=cell["seed"], split_seed=config.split_seed,
                        controller_type=controller, validation_samples=config.validation_samples,
                        steps_per_modification=config.trial_steps, min_steps_between_modifications=config.trial_steps,
                        max_compute_steps=int(config.budget) if config.budget_unit == "steps" else 10000,
                        max_wall_time=600, max_modifications=100, sensitivity=config.sensitivity,
                        minimum_gain=config.minimum_gain, confirmation_samples=config.confirmation_samples,
                    )
                    run_id = self.lab.create(experiment)["run_id"]
                    self.lab.append(run_id, "STUDY_MEMBER", {"study_id": study_id, "arm": arm})
                    self.lab.append(study_id, "STUDY_MEMBER", {"index": index, "member_run_id": run_id})
                    settings = experiment.runner_config()
                    settings["study"] = {"arm": variant, "unit": config.budget_unit, "limit": config.budget,
                                         "fixed_batch": config.fixed_batch, "fault_profile": profile, "severity": severity}
                    self.lab.runner = ExperimentRunner(settings, run_id=run_id)
                    self.lab.append(run_id, "QUEUED")
                self.lab._run(self.lab.runner)
            status = "cancelled" if self.cancel_requested.is_set() else "completed"
            self.lab.append(study_id, "STUDY_ENDED", {"status": status})
        except Exception:
            self.lab.append(study_id, "STUDY_ENDED", {"status": "failed"})
            raise
        finally:
            with self.lab.lock:
                self.active = None

    def read(self, study_id):
        if not STUDY_ID.fullmatch(study_id):
            raise HTTPException(404, "Study not found")
        events = self.lab.events(study_id, limit=-1)
        if not events:
            raise HTTPException(404, "Study not found")
        created = events[0]
        status = next((event["status"] for event in events if event["type"] == "STUDY_ENDED"),
                      "running" if self.active == study_id else "interrupted")
        members = {event["index"]: event["member_run_id"] for event in events if event["type"] == "STUDY_MEMBER"}
        rows = []
        for index, cell in enumerate(created["design"]):
            run = self.lab.state(members[index]) if index in members else None
            summary = run.get("summary", {}) if run else {}
            status_label = run["status"] if run else "pending"
            if status_label == "completed" and not summary.get("study_budget_reached"):
                status_label = "early_stop"
            rows.append({**cell, "run_id": run["run_id"] if run else None,
                         "status": status_label, "summary": summary})
        return {"id": study_id, "config": created["config"], "manifest": created.get("manifest"), "status": status, "runs": rows,
                "statistics": summarize(rows, created["config"]["mode"])}

    def history(self):
        with closing(self.lab.logger._get_connection()) as db:
            rows = db.execute("SELECT run_id, extra_data FROM events WHERE event_type='STUDY_CREATED' "
                              "ORDER BY rowid DESC LIMIT 100").fetchall()
        return [{"id": row["run_id"], "config": json.loads(row["extra_data"])["config"]} for row in rows]

    def cancel(self, study_id):
        with self.lab.lock:
            if self.active != study_id:
                raise HTTPException(409, "Only an active study can be cancelled")
            self.cancel_requested.set()
            if self.lab.runner:
                self.lab.runner.stop()
        return self.read(study_id)

